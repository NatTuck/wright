//! A runner that returns NO prompt scores for a plan that asked for them: the engine fails that
//! request and keeps serving (`Error::rejected`), instead of quarantining itself.
//!
//! This is the live failure behind `runner did not return requested prompt logprobs`: on a four-rank
//! DSv4.1 process the CP4 prefill computes logits for the sampled column only, so it never scores
//! the prompt. A request for `prompt_logprobs` reached the engine, the step ran, the contract check
//! found nothing, and `quarantine` poisoned the engine -- which the distributed HTTP actor treats as
//! fatal, so every worker exited. A runner that has *finished* its step and merely omitted a
//! requested score has changed no unknown state: the request fails, the engine lives.

use resin_core::engine::{
    EngineCore, ExecutionPlan, OwnedTokenRows, Runner, RunnerConfig, SchedulerConfig, Submission,
};
use resin_core::logprobs::LogprobView;

fn engine() -> EngineCore<()> {
    EngineCore::new(
        RunnerConfig {
            continuation_prefill: true,
            ..Default::default()
        },
        4,
        64,
        SchedulerConfig::default(),
        false,
    )
    .unwrap()
}

/// One token row per sequence, each holding one sampled id (`id`): what a real runner returns.
fn owned_rows(rows: usize, id: u32) -> OwnedTokenRows {
    OwnedTokenRows::new(vec![id; rows], (0..=rows as u32).collect()).unwrap()
}

/// A model that NEVER returns prompt scores, whatever the plan asked for, and whose
/// `forwards` count says whether a later request still reached it.
#[derive(Default)]
struct NoScores {
    forwards: usize,
}
impl Runner<()> for NoScores {
    fn forward(&mut self, plan: ExecutionPlan<()>) -> resin_core::engine::Result<OwnedTokenRows> {
        self.forwards += 1;
        Ok(owned_rows(plan.sequence_ids.len(), 99))
    }
    fn prompt_logprobs(&self) -> Option<LogprobView<'_>> {
        None
    }
}

#[test]
fn a_missing_score_fails_only_the_rows_that_asked() {
    // two requests share one prefill step; only the first asked for prompt scores
    let mut engine = engine();
    let mut scored = Submission::new(vec![1, 2, 3], ());
    scored.max_output_tokens = Some(0);
    scored.prompt_logprobs = true;
    let failed = engine.submit(scored).unwrap();
    let mut plain = Submission::new(vec![4, 5, 6], ());
    plain.max_output_tokens = Some(2);
    let served = engine.submit(plain).unwrap();
    let mut model = NoScores::default();
    // the first step is the shared prefill: the scored row fails there (its lease is done with
    // no tokens and the reason), the plain row's tokens from the same step are delivered
    engine.step(&mut model).unwrap();
    assert!(!engine.poisoned());
    assert!(failed.done());
    assert!(failed.failure().unwrap().contains("prompt logprobs"));
    assert!(failed.take_result().unwrap().is_empty());
    assert!(!served.done(), "the surviving row was failed with the refused one");
    while engine.has_work() {
        engine.step(&mut model).unwrap();
    }
    assert!(served.done() && served.failure().is_none());
    assert_eq!(served.take_result().unwrap(), vec![99, 99]);
    assert!(engine.submit(Submission::new(vec![7], ())).is_ok());
}

#[test]
fn missing_prompt_scores_fail_the_request_and_keep_the_engine_alive() {
    let mut engine = engine();
    let mut input = Submission::new(vec![1, 2, 3], ());
    input.max_output_tokens = Some(0);
    input.prompt_logprobs = true;
    let request = engine.submit(input).unwrap();
    let mut model = NoScores::default();
    // the step completes; the miss is the REQUEST's failure, not the engine's
    engine.step(&mut model).unwrap();
    assert!(!engine.poisoned(), "a missing score quarantined the engine");
    assert!(request.done());
    let failure = request.failure().unwrap();
    assert!(
        failure.contains("did not return requested prompt logprobs"),
        "{failure}"
    );
    assert!(request.take_result().unwrap().is_empty());
    // and the engine still serves the next request, after the refused one is gone
    let mut next = Submission::new(vec![4, 5, 6], ());
    next.max_output_tokens = Some(1);
    let request = engine.submit(next).unwrap();
    while engine.has_work() {
        engine.step(&mut model).unwrap();
    }
    assert!(request.done() && request.failure().is_none());
    assert_eq!(request.take_result().unwrap(), vec![99]);
    assert_eq!(model.forwards, 2);
    assert!(engine.submit(Submission::new(vec![7], ())).is_ok());
}
