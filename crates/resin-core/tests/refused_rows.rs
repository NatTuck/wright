//! A runner that refuses rows of a plan: the engine fails exactly those requests and keeps
//! serving the rest (`Error::rejected_rows`), so one bad row costs one request, not the batch
//! and not the serving process.

use resin_core::Phase;
use resin_core::engine::{
    EngineCore, Error, ExecutionPlan, OwnedTokenRows, Runner, RunnerConfig, SchedulerConfig,
    Submission,
};
use resin_core::resources::kv::{KvGroupLayout, KvLayout, KvRetention};
use std::collections::VecDeque;

/// A model whose outputs a test scripts: each `outputs` entry is one step's result.
#[derive(Default)]
struct Model {
    plans: Vec<ExecutionPlan<&'static str>>,
    outputs: VecDeque<Result<Vec<Vec<u32>>, Error>>,
    released: Vec<u64>,
}
impl Runner<&'static str> for Model {
    fn forward(&mut self, plan: ExecutionPlan<&'static str>) -> Result<OwnedTokenRows, Error> {
        let fallback = plan
            .token_indptr
            .windows(2)
            .map(|range| vec![plan.token_ids[range[1] as usize - 1] + 1])
            .collect();
        self.plans.push(plan);
        self.outputs
            .pop_front()
            .unwrap_or(Ok(fallback))
            .map(owned_rows)
    }
    fn release(&mut self, ids: &[u64]) -> Result<(), Error> {
        self.released.extend(ids);
        Ok(())
    }
}
fn owned_rows(rows: Vec<Vec<u32>>) -> OwnedTokenRows {
    let mut ids = Vec::new();
    let mut offsets = vec![0];
    for row in rows {
        ids.extend(row);
        offsets.push(u32::try_from(ids.len()).unwrap());
    }
    OwnedTokenRows::new(ids, offsets).unwrap()
}
fn engine() -> EngineCore<&'static str> {
    EngineCore::new(
        RunnerConfig {
            cache_layout: Some(
                KvLayout::new(
                    16,
                    vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
                )
                .unwrap(),
            ),
            continuation_prefill: true,
            ..Default::default()
        },
        4,
        128,
        SchedulerConfig::default(),
        false,
    )
    .unwrap()
}
fn input(tokens: Vec<u32>, limit: usize) -> Submission<&'static str> {
    let mut input = Submission::new(tokens, "opaque model metadata");
    input.max_output_tokens = Some(limit);
    input
}

/// A refusal that names rows fails exactly those requests, re-queues the others, releases the
/// failed rows' sequences, and leaves the engine healthy.
#[test]
fn refused_rows_fail_their_requests_and_the_engine_keeps_serving() {
    let mut engine = engine();
    let mut model = Model::default();
    let a = engine.submit(input(vec![1], 4)).unwrap();
    let b = engine.submit(input(vec![2], 4)).unwrap();
    let c = engine.submit(input(vec![3], 4)).unwrap();
    // the prefill step of every row succeeds
    engine.step(&mut model).unwrap();
    // the decode step: row 1 (b) samples a token outside the vocabulary
    model
        .outputs
        .push_back(Err(Error::rejected_rows("row 1: bad token", vec![1])));
    let events = engine.step(&mut model).unwrap();
    assert!(events.is_empty(), "no request finishes well: {events:?}");
    assert!(!engine.poisoned());
    assert!(b.done());
    assert_eq!(b.failure().as_deref(), Some("row 1: bad token"));
    assert!(b.cancelled());
    assert_eq!(b.take_result().unwrap(), Vec::<u32>::new());
    assert!(!a.done(), "a was not refused and runs on");
    assert!(!c.done(), "c was not refused and runs on");
    assert_eq!(engine.ready_request_count(), 2);
    assert_eq!(model.released, [b.id()]);
    // the survivors decode on to their length
    while engine.has_work() {
        let events = engine.step(&mut model).unwrap();
        for event in &events {
            assert_ne!(event.request_id, b.id(), "a refused request emits nothing");
        }
    }
    assert!(a.done());
    assert!(c.done());
    assert_eq!(a.take_result().unwrap(), [2, 3, 4, 5]);
    assert_eq!(c.take_result().unwrap(), [4, 5, 6, 7]);
    assert_eq!(model.released, [b.id(), a.id(), c.id()]);
}

/// A refusal naming no row is the old whole-batch rejection: every request is restored.
#[test]
fn a_rejection_without_rows_restores_every_request() {
    let mut engine = engine();
    let mut model = Model::default();
    let a = engine.submit(input(vec![1], 4)).unwrap();
    engine.step(&mut model).unwrap();
    model
        .outputs
        .push_back(Err(Error::rejected("the plan is not runnable")));
    let error = engine.step(&mut model).unwrap_err();
    assert_eq!(error.kind, resin_core::engine::ErrorKind::Rejected);
    assert!(!engine.poisoned());
    assert!(!a.done());
    assert_eq!(engine.ready_request_count(), 1);
    assert!(model.released.is_empty());
    assert!(a.failure().is_none());
    // and it runs again, to its length
    while engine.has_work() {
        engine.step(&mut model).unwrap();
    }
    assert!(a.done());
    assert_eq!(a.take_result().unwrap(), [2, 3, 4, 5]);
}

/// The engine's own harvest of an enqueued step reports a refusal the same way: the rows are
/// failed and the rest re-queued, with no in-flight step left open.
#[test]
fn a_refused_enqueued_step_fails_its_rows_and_leaves_no_step_open() {
    let mut engine = engine();
    let mut model = Model::default();
    let a = engine.submit(input(vec![1], 4)).unwrap();
    let b = engine.submit(input(vec![2], 4)).unwrap();
    engine.step(&mut model).unwrap(); // both prefill
    let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
    assert_eq!(plan.phase, Phase::Decode);
    // the enqueued step's result comes back with row 1 refused: the step commits no events
    let events = engine
        .complete_step_with(&mut model, Err(Error::rejected_rows("row 1: bad token", vec![1])), Ok)
        .unwrap();
    assert!(events.is_empty());
    assert!(!engine.poisoned());
    assert!(!engine.has_in_flight_step());
    assert!(b.done());
    assert_eq!(b.failure().as_deref(), Some("row 1: bad token"));
    assert!(!a.done());
    assert_eq!(model.released, [b.id()]);
    while engine.has_work() {
        engine.step(&mut model).unwrap();
    }
    assert_eq!(a.take_result().unwrap(), [2, 3, 4, 5]);
}

/// `Error::rows` is the refused rows of a `rejected_rows` error and empty otherwise.
#[test]
fn an_error_names_its_rows_only_when_it_has_them() {
    assert!(Error::rejected("x").rows().is_empty());
    assert!(Error::execution("x").rows().is_empty());
    assert_eq!(Error::rejected_rows("x", vec![2, 0]).rows(), &[2, 0]);
}
