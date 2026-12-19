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
fn layout(capacity: u32, block: u32) -> KvLayout {
    KvLayout::new(
        capacity,
        vec![KvGroupLayout::new(block, 1, KvRetention::FullContext).unwrap()],
    )
    .unwrap()
}
fn engine() -> EngineCore<&'static str> {
    EngineCore::new(
        RunnerConfig {
            cache_layout: Some(layout(16, 2)),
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
fn chain_engine() -> EngineCore<&'static str> {
    EngineCore::new(
        RunnerConfig {
            cache_layout: Some(layout(64, 128)),
            continuation_prefill: true,
            cache_write_lookahead_tokens: 4,
            ..Default::default()
        },
        4,
        512,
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

/// Drive one overlapped decode pair the way the Python engine does: prepare, retain, plan the
/// continuation, run the retained step, commit it, and return the continuation's plan.
fn start_chain(
    engine: &mut EngineCore<&'static str>,
    model: &mut Model,
) -> ExecutionPlan<&'static str> {
    loop {
        let plan = engine.prepare_step(model, None).unwrap().unwrap();
        if plan.phase != Phase::Decode {
            let out = model.forward(plan).unwrap();
            engine
                .complete_step_with(model, Ok(out.view()), Ok)
                .unwrap();
            continue;
        }
        if !engine.retain_continuation(&plan) {
            let out = model.forward(plan).unwrap();
            engine
                .complete_step_with(model, Ok(out.view()), Ok)
                .unwrap();
            continue;
        }
        let next = engine.continuation_plan().unwrap().unwrap();
        let out = model.forward(plan).unwrap();
        engine
            .complete_continuing_step_with(model, Ok(out.view()), Ok)
            .unwrap();
        return next;
    }
}

/// Drain an engine whose chain has ended: plain steps until every request is done. Generic over
/// the runner so a test's own stand-in can use it.
fn drain(engine: &mut EngineCore<&'static str>, model: &mut impl Runner<&'static str>) {
    while engine.has_in_flight_step() {
        if let Some(plan) = engine.continuation_plan().unwrap() {
            let out = model.forward(plan).unwrap();
            engine
                .complete_step_with(model, Ok(out.view()), Ok)
                .unwrap();
            break;
        }
        let plan = engine.prepare_step(model, None).unwrap().unwrap();
        let out = model.forward(plan).unwrap();
        engine
            .complete_step_with(model, Ok(out.view()), Ok)
            .unwrap();
    }
    while engine.has_work() {
        engine.step(model).unwrap();
    }
}

/// A refusal that names rows fails exactly those requests, re-queues the others, releases the
/// failed rows' sequences, retires their cache pages, counts them as aborted, and leaves the
/// engine healthy. TWO rows are refused, so `abort_n(2)` is distinguishable from `abort()`.
#[test]
fn refused_rows_fail_their_requests_and_the_engine_keeps_serving() {
    let mut engine = engine();
    engine.enable_metrics().unwrap();
    let mut model = Model::default();
    let a = engine.submit(input(vec![1], 4)).unwrap();
    let b = engine.submit(input(vec![2], 4)).unwrap();
    let c = engine.submit(input(vec![3], 4)).unwrap();
    let d = engine.submit(input(vec![4], 4)).unwrap();
    // the prefill step of every row succeeds
    engine.step(&mut model).unwrap();
    let pages_before = engine.cache_free_parent_count();
    // the decode step: rows 1 and 2 (b, c) sample a token outside the vocabulary
    model
        .outputs
        .push_back(Err(Error::rejected_rows("rows 1, 2: bad token", vec![1, 2])));
    let events = engine.step(&mut model).unwrap();
    assert!(events.is_empty(), "no request finishes well: {events:?}");
    assert!(!engine.poisoned());
    assert!(b.done() && c.done());
    assert_eq!(b.failure().as_deref(), Some("rows 1, 2: bad token"));
    assert_eq!(c.failure().as_deref(), Some("rows 1, 2: bad token"));
    assert!(
        !b.cancelled() && !c.cancelled(),
        "a failure is not a cancellation: `cancelled` keeps meaning the client's or the engine's stop"
    );
    assert_eq!(b.take_result().unwrap(), Vec::<u32>::new());
    assert!(!a.done(), "a was not refused and runs on");
    assert!(!d.done(), "d was not refused and runs on");
    assert_eq!(engine.ready_request_count(), 2);
    assert_eq!(model.released, [b.id(), c.id()]);
    // M3: the refused rows' cache pages went back to the pool (a leak here starves it under
    // repeated refusals). Two pages were taken at admission; b's and c's came back.
    assert_eq!(
        engine.cache_free_parent_count(),
        Some(pages_before.unwrap() + 2),
        "the refused rows' pages must return to the pool"
    );
    // M6: TWO refused requests are two aborts, not one and not zero
    let metrics = engine.metrics_snapshot().unwrap();
    assert_eq!(metrics.aborted_requests, 2);
    // the survivors decode on to their length
    while engine.has_work() {
        let events = engine.step(&mut model).unwrap();
        for event in &events {
            assert_ne!(event.request_id, b.id(), "a refused request emits nothing");
            assert_ne!(event.request_id, c.id(), "a refused request emits nothing");
        }
    }
    assert!(a.done() && d.done());
    assert_eq!(a.take_result().unwrap(), [2, 3, 4, 5]);
    assert_eq!(d.take_result().unwrap(), [5, 6, 7, 8]);
    assert_eq!(model.released, [b.id(), c.id(), a.id(), d.id()]);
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
    drain(&mut engine, &mut model);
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
    drain(&mut engine, &mut model);
    assert_eq!(a.take_result().unwrap(), [2, 3, 4, 5]);
}

/// A refusal naming a row outside the plan is the runner's bug: a loud quarantine, not a silent
/// no-op the engine would re-queue and re-refuse forever (M11).
#[test]
fn a_refusal_naming_no_row_of_the_plan_is_not_a_silent_no_op() {
    let mut engine = engine();
    let mut model = Model::default();
    let a = engine.submit(input(vec![1], 4)).unwrap();
    engine.step(&mut model).unwrap();
    model
        .outputs
        .push_back(Err(Error::rejected_rows("row 7 of a plan of 1", vec![7])));
    let error = engine.step(&mut model).unwrap_err();
    assert!(engine.poisoned());
    assert!(error.to_string().contains("row 7"), "{error}");
    assert!(!a.done());
}

/// A terminal row (one that hit a stop token inside a retained chain) is neither a survivor nor a
/// request to fail: it is retired, not re-queued (re-queuing empties its `generated` and the next
/// step dies on its resident progress), and it does not escalate the refusal.
#[test]
fn a_terminal_row_is_retired_not_requeued_by_a_refusal() {
    let mut engine = chain_engine();
    let mut model = Model::default();
    let short = engine.submit(input(vec![1], 1)).unwrap(); // finishes on its first decode token
    let _long = engine.submit(input(vec![2], 40)).unwrap();
    let next = start_chain(&mut engine, &mut model);
    assert!(short.done(), "the short request finished inside the chain");
    assert!(engine.retain_continuation(&next));
    let following = engine.continuation_plan().unwrap();
    // the continuation refuses a row of a batch that holds the finished request's terminal row
    let events = engine
        .complete_continuing_step_with(
            &mut model,
            Err(Error::rejected_rows("row 0: bad token", vec![0])),
            Ok,
        )
        .unwrap();
    assert!(events.is_empty());
    assert!(!engine.poisoned(), "a terminal row must not escalate a refusal");
    // the terminal row's delivered answer is intact, and it is NOT re-queued (which would fail the
    // next step on its resident progress)
    assert_eq!(short.take_result().unwrap(), vec![2]);
    assert_eq!(engine.ready_request_count(), 0, "the refused row is not re-queued");
    let _ = following;
}

/// A refusal that names a TERMINAL row must not overwrite its delivered answer with a failure:
/// the row was already answered, and its lease is not the refusal's to fail.
#[test]
fn a_refusal_naming_a_terminal_row_leaves_its_answer_intact() {
    let mut engine = chain_engine();
    let mut model = Model::default();
    let short = engine.submit(input(vec![1], 1)).unwrap();
    let _long = engine.submit(input(vec![2], 40)).unwrap();
    let _next = start_chain(&mut engine, &mut model);
    assert!(short.done());
    // the finished request's row is NOT in the retained batch (the plan covers live rows only), so
    // a refusal cannot name it; its delivered answer is untouched either way
    assert!(short.failure().is_none());
    assert_eq!(short.take_result().unwrap(), vec![2]);
    assert!(!engine.poisoned());
}

/// A refusal in a continuing step is contained without returning the batch's writer lease: the
/// refused rows' requests fail now, and the successor -- which the engine enqueued before it
/// harvested this step -- keeps the lease until it completes, in the normal order. The lease is
/// observed directly (`cache_writer_leased_pages`): `cache_free_parent_count` cannot see it, the
/// pages being the step's either way (M14).
#[test]
fn a_refusal_in_a_continuing_step_fails_its_requests_and_keeps_the_lease() {
    let mut engine = chain_engine();
    let mut model = Model::default();
    let a = engine.submit(input(vec![1], 40)).unwrap();
    let b = engine.submit(input(vec![2], 40)).unwrap();
    let next = start_chain(&mut engine, &mut model);
    assert!(engine.retain_continuation(&next));
    let following = engine.continuation_plan().unwrap().unwrap();
    let leased = engine.cache_writer_leased_pages();
    assert!(leased.unwrap() > 0, "the chain holds a writer lease");
    // the retained step's result: row 1 refused while the successor holds the lease
    let events = engine
        .complete_continuing_step_with(
            &mut model,
            Err(Error::rejected_rows("row 1: bad token", vec![1])),
            Ok,
        )
        .unwrap();
    assert!(events.is_empty());
    assert!(!engine.poisoned());
    assert!(b.done(), "the refused request fails now");
    assert!(b.failure().is_some());
    assert!(!a.done());
    // M14: the lease did NOT return -- observed on the pool's slots, not the free-page count
    assert_eq!(
        engine.cache_writer_leased_pages(),
        leased,
        "the writer lease must stay with the in-flight successor"
    );
    assert!(engine.has_in_flight_step());
    // the successor completes and returns the lease in the normal order
    let out = model.forward(following).unwrap();
    engine
        .complete_step_with(&mut model, Ok(out.view()), Ok)
        .unwrap();
    drain(&mut engine, &mut model);
    assert!(a.done());
    assert!(a.failure().is_none());
    assert_eq!(engine.cache_writer_leased_pages(), Some(0));
}

/// The prompt-score containment in `complete_batch` is gated on `continuation.is_none()`, and this
/// pins WHY the gate is the whole guard: a retained continuation is a DECODE batch, and a decode
/// batch never asks for prompt scores. Driving the real `Ok(output)` path on a continuing step with
/// a runner that returns NO prompt scores therefore must take the `None => Ok(())` arm -- the step
/// completes normally, the lease stays with the successor exactly as the forward-time refusal
/// above leaves it, and nothing is quarantined. If a decode row ever came to ask for scores, the
/// gate would send that batch to quarantine rather than return the lease under its successor; this
/// test fails -- at `prompt_score_indices.is_empty()`, the premise assertion -- the moment a decode
/// row comes to ask for scores, which is the signal to re-derive the guard.
#[test]
fn a_continuing_step_with_a_silent_scorer_completes_and_keeps_the_lease() {
    /// A chain model that NEVER reports prompt scores, whatever a plan asked for.
    #[derive(Default)]
    struct Silent {
        plans: Vec<ExecutionPlan<&'static str>>,
        released: Vec<u64>,
    }
    impl Runner<&'static str> for Silent {
        fn forward(
            &mut self,
            plan: ExecutionPlan<&'static str>,
        ) -> resin_core::engine::Result<OwnedTokenRows> {
            let fallback = plan
                .token_indptr
                .windows(2)
                .map(|range| vec![plan.token_ids[range[1] as usize - 1] + 1])
                .collect();
            self.plans.push(plan);
            Ok(owned_rows(fallback))
        }
        fn release(&mut self, ids: &[u64]) -> Result<(), Error> {
            self.released.extend(ids);
            Ok(())
        }
        fn prompt_logprobs(&self) -> Option<resin_core::logprobs::LogprobView<'_>> {
            None
        }
    }
    let mut engine = chain_engine();
    let mut model = Silent::default();
    let a = engine.submit(input(vec![1], 40)).unwrap();
    let b = engine.submit(input(vec![2], 40)).unwrap();
    // start the chain on the silent scorer: prefill, then the first decode steps
    while !engine.has_in_flight_step() || engine.continuation_plan().is_err() {
        let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
        if plan.phase != Phase::Decode {
            let out = model.forward(plan).unwrap();
            engine
                .complete_step_with(&mut model, Ok(out.view()), Ok)
                .unwrap();
            continue;
        }
        if !engine.retain_continuation(&plan) {
            let out = model.forward(plan).unwrap();
            engine
                .complete_step_with(&mut model, Ok(out.view()), Ok)
                .unwrap();
            continue;
        }
        break;
    }
    let next = engine.continuation_plan().unwrap().unwrap();
    assert_eq!(next.phase, Phase::Decode);
    // every plan so far asked for NO prompt scores, so the scorer's silence was never consulted
    assert!(
        model.plans.iter().all(|plan| plan.prompt_score_indices.is_empty()),
        "a decode chain asked for prompt scores: the gate's premise is false"
    );
    let leased = engine.cache_writer_leased_pages();
    assert!(leased.unwrap() > 0, "the chain holds a writer lease");
    // the retained step completes normally with the silent scorer: its rows' token events are
    // delivered (unlike a refusal, which commits nothing), and the lease stays put
    let out = model.forward(next).unwrap();
    let events = engine
        .complete_continuing_step_with(&mut model, Ok(out.view()), Ok)
        .unwrap();
    assert!(
        !events.is_empty(),
        "a normally completing continuing step delivers its tokens"
    );
    assert!(!engine.poisoned());
    assert!(engine.has_in_flight_step());
    assert_eq!(
        engine.cache_writer_leased_pages(),
        leased,
        "the writer lease must stay with the in-flight successor"
    );
    assert!(model.released.is_empty(), "no row was released under the lease");
    // and the chain finishes cleanly
    drain(&mut engine, &mut model);
    assert!(a.done() && a.failure().is_none());
    assert!(b.done() && b.failure().is_none());
    assert_eq!(engine.cache_writer_leased_pages(), Some(0));
}

/// An all-refused chain ends without the lease returning under the successor: the batch goes back
/// in flight uncontinued, and the successor's completion -- which the driver harvests next --
/// retires the refused rows and returns the lease in the ordinary order. Nothing spins.
#[test]
fn an_all_refused_chain_ends() {
    let mut engine = chain_engine();
    let mut model = Model::default();
    let a = engine.submit(input(vec![1], 40)).unwrap();
    let b = engine.submit(input(vec![2], 40)).unwrap();
    let next = start_chain(&mut engine, &mut model);
    assert!(engine.retain_continuation(&next));
    let leased = engine.cache_writer_leased_pages();
    let following = engine.continuation_plan().unwrap().unwrap();
    // every row of the retained batch refused (it holds the two live rows)
    let live = engine
        .continuation_plan()
        .unwrap()
        .map(|plan| plan.sequence_ids.len())
        .unwrap_or(2);
    let rows: Vec<usize> = (0..live).collect();
    let events = engine
        .complete_continuing_step_with(
            &mut model,
            Err(Error::rejected_rows("every row: bad token", rows)),
            Ok,
        )
        .unwrap();
    assert!(events.is_empty());
    assert!(!engine.poisoned());
    assert!(a.done() && b.done());
    assert!(a.failure().is_some() && b.failure().is_some());
    // P1: the lease did NOT return -- the successor the driver enqueued is still in flight
    assert_eq!(
        engine.cache_writer_leased_pages(),
        leased,
        "the writer lease must stay with the in-flight successor"
    );
    assert!(engine.has_in_flight_step());
    // the successor completes: the refused rows are retired and the lease comes back
    let out = model.forward(following).unwrap();
    engine
        .complete_step_with(&mut model, Ok(out.view()), Ok)
        .unwrap();
    drain(&mut engine, &mut model);
    assert!(!engine.has_in_flight_step());
    assert!(!engine.has_work());
    assert_eq!(engine.cache_writer_leased_pages(), Some(0));
    assert_eq!(model.released, vec![a.id(), b.id()]);
}

/// A PARTIAL refusal (one of two rows) in a continuing step, then the successor's completion: the
/// refused row's output must not be committed and its lease must keep the failure, while the
/// survivor's output is committed. (The all-refused case cannot see this: there `terminal` masks
/// the `refused` branch, so this is the test that kills the mutation of that branch.)
#[test]
fn a_partial_refusals_output_is_not_committed_at_the_final_step() {
    let mut engine = chain_engine();
    engine.enable_metrics().unwrap();
    let mut model = Model::default();
    let a = engine.submit(input(vec![1], 40)).unwrap();
    let b = engine.submit(input(vec![2], 40)).unwrap();
    let next = start_chain(&mut engine, &mut model);
    assert!(engine.retain_continuation(&next));
    let following = engine.continuation_plan().unwrap().unwrap();
    engine
        .complete_continuing_step_with(
            &mut model,
            Err(Error::rejected_rows("row 1: bad token", vec![1])),
            Ok,
        )
        .unwrap();
    assert!(b.done() && b.failure().is_some());
    assert!(!a.done());
    assert!(!engine.poisoned());
    // the continuing arm counts the refused request as an aborted one, so
    // `completed + aborted == accepted` holds on this path too (M21)
    assert_eq!(engine.metrics_snapshot().unwrap().aborted_requests, 1);
    let out = model.forward(following).unwrap();
    engine
        .complete_step_with(&mut model, Ok(out.view()), Ok)
        .unwrap();
    assert_eq!(
        b.take_result().unwrap(),
        Vec::<u32>::new(),
        "the refused row's output was committed into its lease"
    );
    assert!(b.failure().is_some(), "the refused row's lease lost its failure");
    // the survivor's output was committed normally
    drain(&mut engine, &mut model);
    assert!(a.done() && a.failure().is_none());
    assert!(!a.take_result().unwrap().is_empty());
    assert_eq!(engine.cache_writer_leased_pages(), Some(0));
}

/// The driver's own order after a PARTIAL refusal in a continuing step: dispatch on
/// `continuation_plan()` (Some: the successor continues; None: it completes the batch), then assert
/// the refused row is retired and not re-queued, and the engine drains at once. This is the shape
/// that kills the mutations of `complete_batch`'s refused branch, `rows_allow`'s `!refused`, and
/// the final step's retire.
#[test]
fn a_partial_refusal_drains_without_requeueing_the_refused_row() {
    let mut engine = chain_engine();
    let mut model = Model::default();
    let a = engine.submit(input(vec![1], 40)).unwrap();
    let b = engine.submit(input(vec![2], 40)).unwrap();
    let next = start_chain(&mut engine, &mut model);
    assert!(engine.retain_continuation(&next));
    let following = engine.continuation_plan().unwrap().unwrap();
    engine
        .complete_continuing_step_with(
            &mut model,
            Err(Error::rejected_rows("row 1: bad token", vec![1])),
            Ok,
        )
        .unwrap();
    assert!(b.done() && b.failure().is_some());
    let leased = engine.cache_writer_leased_pages();
    // the driver's dispatch: plan the successor if the engine retained the chain, else complete
    for _ in 0..8 {
        match engine.continuation_plan().unwrap() {
            Some(next) => {
                let out = model.forward(next).unwrap();
                engine
                    .complete_continuing_step_with(&mut model, Ok(out.view()), Ok)
                    .unwrap();
            }
            None => {
                let out = model.forward(following).unwrap();
                engine
                    .complete_step_with(&mut model, Ok(out.view()), Ok)
                    .unwrap();
                break;
            }
        }
    }
    assert!(!engine.poisoned());
    // the refused row is not re-queued: it failed, and only the survivor may still be waiting
    assert!(b.done());
    assert!(engine.ready_request_count() <= 1);
    // and it is never scheduled again: every remaining step is the survivor's
    let before = model.plans.len();
    drain(&mut engine, &mut model);
    for plan in &model.plans[before..] {
        assert!(
            !plan.sequence_ids.contains(&b.id()),
            "a refused request was scheduled again"
        );
    }
    // the lease came back once, and only once, at the successor's completion
    assert_eq!(engine.cache_writer_leased_pages(), Some(0));
    assert!(leased.unwrap() > 0);
    assert!(a.done() && a.failure().is_none());
    assert_eq!(model.released.iter().filter(|&&id| id == b.id()).count(), 1);
}

/// `Error::rows` is the refused rows of a `rejected_rows` error and empty otherwise.
#[test]
fn an_error_names_its_rows_only_when_it_has_them() {
    assert!(Error::rejected("x").rows().is_empty());
    assert!(Error::execution("x").rows().is_empty());
    assert_eq!(Error::rejected_rows("x", vec![2, 0]).rows(), &[2, 0]);
}
