use resin_core::Phase;
use resin_core::engine::{
    EngineCore, Error, ErrorKind, ExecutionPlan, OwnedTokenRows, Runner, RunnerConfig,
    SchedulerConfig, Submission, TokenRows,
};
use resin_core::resources::kv::{KvGroupFamily, KvGroupLayout, KvLayout, KvRetention};
use std::collections::VecDeque;
use std::num::NonZeroU32;

#[derive(Default)]
struct Model {
    plans: Vec<ExecutionPlan<&'static str>>,
    outputs: VecDeque<Result<Vec<Vec<u32>>, Error>>,
    released: Vec<u64>,
    release_fails: bool,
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
        if self.release_fails {
            return Err(Error::execution("release failed"));
        }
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
fn engine(lookahead: u32, chunk: u32) -> EngineCore<&'static str> {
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
            cache_write_lookahead_tokens: lookahead,
            ..Default::default()
        },
        4,
        128,
        SchedulerConfig {
            prefill_chunk_size: NonZeroU32::new(chunk).unwrap(),
            ..Default::default()
        },
        false,
    )
    .unwrap()
}
fn input(tokens: Vec<u32>, limit: usize) -> Submission<&'static str> {
    let mut input = Submission::new(tokens, "opaque model metadata");
    input.max_output_tokens = Some(limit);
    input
}

#[test]
fn admission_credits_restored_physical_prefix_pages_only() {
    for cache_hit in [true, false] {
        let mut engine = EngineCore::new(
            RunnerConfig {
                cache_layout: Some(
                    KvLayout::new(
                        8,
                        vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
                    )
                    .unwrap(),
                ),
                continuation_prefill: true,
                ..Default::default()
            },
            4,
            32,
            SchedulerConfig {
                max_batch_tokens: NonZeroU32::new(32),
                prefill_chunk_size: NonZeroU32::new(32).unwrap(),
                ..Default::default()
            },
            true,
        )
        .unwrap();
        engine.enable_metrics().unwrap();
        let mut model = Model::default();
        let prefix: Vec<u32> = (0..8).collect();
        let seed = engine.submit(input(prefix.clone(), 1)).unwrap();
        while engine.has_work() {
            engine.step(&mut model).unwrap();
        }
        seed.take_result().unwrap();
        let requests: Vec<_> = (0..4)
            .map(|index| {
                let mut prompt = prefix.clone();
                if !cache_hit {
                    prompt[0] = 90;
                }
                prompt.extend([100 + index, 200]);
                engine.submit(input(prompt, 1)).unwrap()
            })
            .collect();
        let events = engine.step(&mut model).unwrap();
        let plan = model.plans.last().unwrap();
        assert_eq!(plan.sequence_ids.len(), if cache_hit { 4 } else { 1 });
        if cache_hit {
            assert_eq!(events.len(), 4);
            assert_eq!(plan.context_lengths, [8; 4]);
            assert_eq!(plan.token_ids.len(), 8);
            let tables: Vec<_> = plan.cache_groups[0]
                .block_slab_ids
                .as_chunks::<5>()
                .0
                .iter()
                .collect();
            assert_eq!(tables.len(), 4);
            for table in &tables[1..] {
                assert_eq!(&table[..4], &tables[0][..4]);
            }
            assert_eq!(
                tables
                    .iter()
                    .map(|table| table[4])
                    .collect::<std::collections::HashSet<_>>()
                    .len(),
                4
            );
            for request in requests {
                request.take_result().unwrap();
            }
            let metrics = engine.metrics_snapshot().unwrap();
            assert_eq!(metrics.cached_tokens, 32);
            assert_eq!(metrics.prefill_cache_tokens, 32);
            assert_eq!(metrics.prefill_compute_tokens, 16);
        }
        engine.close(&mut model).unwrap();
    }
}

fn check_stopped_speculative_prefix(stop_token: bool) {
    for family in [KvGroupFamily::State, KvGroupFamily::History] {
        for truncated in [true, false] {
            let mut groups = vec![
                KvGroupLayout::new_with_family(4, 1, KvRetention::FullContext, family).unwrap(),
            ];
            if family == KvGroupFamily::State {
                // Hybrid attention: the STATE group need not be the first.
                groups.insert(
                    0,
                    KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap(),
                );
            }
            let mut engine = EngineCore::new(
                RunnerConfig {
                    cache_layout: Some(KvLayout::new(16, groups).unwrap()),
                    continuation_prefill: true,
                    cache_write_lookahead_tokens: 3,
                    ..Default::default()
                },
                1,
                32,
                SchedulerConfig::default(),
                true,
            )
            .unwrap();
            let mut model = Model::default();
            let mut submission = input(vec![10, 11, 12], if stop_token { 8 } else { 2 });
            if stop_token {
                submission.stop_token_ids = vec![14];
            }
            let request = engine.submit(submission).unwrap();
            engine.step(&mut model).unwrap(); // Prompt state at 3, sampled anchor 13.
            model.outputs.push_back(Ok(vec![if truncated {
                vec![14, 15, 16]
            } else {
                vec![14]
            }]));
            engine.step(&mut model).unwrap();
            assert_eq!(request.take_result().unwrap(), [13, 14]);
            assert!(!engine.has_work());

            // The logical history ends at resident token 4, but a truncated
            // physical block committed state at 6. A token-addressed cache can
            // reuse its first four entries; a final-only recurrent checkpoint
            // cannot supply state at that intermediate boundary.
            let resumed = engine.submit(input(vec![10, 11, 12, 13, 99], 1)).unwrap();
            let expected = if family == KvGroupFamily::State && truncated {
                0
            } else {
                4
            };
            assert_eq!(
                resumed.cached_tokens(),
                expected,
                "family={family:?}, truncated={truncated}, stop_token={stop_token}"
            );
            engine.step(&mut model).unwrap();
            assert_eq!(model.plans.last().unwrap().context_lengths, [expected]);
            while engine.has_work() {
                engine.step(&mut model).unwrap();
            }
            resumed.take_result().unwrap();
            engine.close(&mut model).unwrap();
        }
    }
}

#[test]
fn eos_inside_speculative_block_does_not_publish_intermediate_state() {
    check_stopped_speculative_prefix(true);
}

#[test]
fn output_limit_inside_speculative_block_does_not_publish_intermediate_state() {
    check_stopped_speculative_prefix(false);
}

#[test]
fn a_native_model_uses_the_complete_lifecycle_without_python() {
    let mut engine = engine(0, 2);
    let mut model = Model::default();
    let request = engine.submit(input(vec![1, 2, 3, 4, 5], 3)).unwrap();
    assert!(engine.step(&mut model).unwrap().is_empty());
    assert!(engine.step(&mut model).unwrap().is_empty());
    let mut events = Vec::new();
    while engine.has_work() {
        events.extend(engine.step(&mut model).unwrap());
    }
    assert_eq!(
        events
            .iter()
            .map(|event| event.token_id)
            .collect::<Vec<_>>(),
        [6, 7, 8]
    );
    assert_eq!(
        model
            .plans
            .iter()
            .map(|plan| plan.context_lengths[0])
            .collect::<Vec<_>>(),
        [0, 2, 4, 5, 6]
    );
    assert!(
        model
            .plans
            .iter()
            .all(|plan| plan.payloads == ["opaque model metadata"])
    );
    assert_eq!(request.take_result().unwrap(), [6, 7, 8]);
    assert!(request.take_result().is_err());
    assert_eq!(model.released, [request.id()]);
    assert_eq!(engine.cache_free_parent_count(), Some(16));
    engine.close(&mut model).unwrap();
    assert!(engine.closed());
}

#[test]
fn rejected_execution_restores_requests_and_releases_batch_access() {
    let mut engine = engine(0, 8);
    let mut model = Model::default();
    model
        .outputs
        .push_back(Err(Error::rejected("no state changed")));
    let first = engine.submit(input(vec![1, 2], 1)).unwrap();
    let second = engine.submit(input(vec![3, 4], 1)).unwrap();
    assert_eq!(
        engine.step(&mut model).unwrap_err().kind,
        ErrorKind::Rejected
    );
    assert!(!engine.poisoned());
    assert_eq!(engine.ready_request_count(), 2);
    engine.step(&mut model).unwrap();
    assert_eq!(model.plans[0].sequence_ids, model.plans[1].sequence_ids);
    assert!(model.plans[1].batch_id > model.plans[0].batch_id);
    assert_eq!(model.plans[0].cache_groups, model.plans[1].cache_groups);
    assert_eq!(first.take_result().unwrap(), [3]);
    assert_eq!(second.take_result().unwrap(), [5]);
}

#[test]
fn stop_tokens_are_request_local_and_empty_stops_generate_to_the_limit() {
    let mut engine = engine(0, 8);
    let mut model = Model::default();
    let unbounded = engine.submit(input(vec![1], 3)).unwrap();
    let mut stopping_input = input(vec![1], 3);
    stopping_input.stop_token_ids = vec![99, 2, 99];
    let stopping = engine.submit(stopping_input).unwrap();
    let first = engine.step(&mut model).unwrap();
    let stopped = first
        .iter()
        .find(|event| event.request_id == stopping.id())
        .unwrap();
    assert_eq!(
        stopped.finish_reason,
        Some(resin_core::engine::CompletionReason::Stop)
    );
    assert!(!unbounded.done());
    assert_eq!(stopping.take_result().unwrap(), [2]);

    engine.step(&mut model).unwrap();
    let last = engine.step(&mut model).unwrap();
    assert_eq!(
        last[0].finish_reason,
        Some(resin_core::engine::CompletionReason::Length)
    );
    assert_eq!(unbounded.take_result().unwrap(), [2, 3, 4]);
    assert!(!engine.has_work());
}

#[test]
fn terminal_limits_do_not_hide_unleased_runner_output() {
    for stops in [vec![], vec![3]] {
        let mut engine = engine(0, 8);
        let mut model = Model::default();
        let mut request_input = input(vec![1], 2);
        request_input.stop_token_ids = stops;
        let request = engine.submit(request_input).unwrap();
        engine.step(&mut model).unwrap();
        model.outputs.push_back(Ok(vec![vec![3, 4, 5]]));
        assert!(
            engine
                .step(&mut model)
                .unwrap_err()
                .to_string()
                .contains("leased cache space")
        );
        assert!(engine.poisoned());
        assert!(!request.done());
        assert!(model.released.is_empty());
        assert!(engine.close(&mut model).is_err());
    }
}

#[test]
fn frontend_event_failure_quarantines_before_native_commit() {
    let mut engine = engine(0, 8);
    engine.enable_metrics().unwrap();
    let mut model = Model::default();
    let request = engine.submit(input(vec![1, 2], 1)).unwrap();
    let error = engine
        .step_with::<()>(&mut model, |_| {
            Err(Error::memory("event allocation failed"))
        })
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Memory);
    assert!(engine.poisoned());
    assert!(!request.done());
    assert!(model.released.is_empty());
    assert_eq!(engine.cache_occupied_block_count(), Some(1));
    let metrics = engine.metrics_snapshot().unwrap();
    assert_eq!(metrics.running_requests, 1);
    assert_eq!(metrics.completed_requests, 0);
    assert_eq!(metrics.prefill_compute_tokens, 0);
    assert_eq!(metrics.time_to_first_token_seconds.count, 0);
}

#[test]
fn failed_release_keeps_request_ownership_quarantined() {
    let mut engine = engine(0, 8);
    let mut model = Model {
        release_fails: true,
        ..Default::default()
    };
    let request = engine.submit(input(vec![1], 1)).unwrap();
    assert!(engine.step(&mut model).is_err());
    assert!(engine.poisoned());
    assert!(!request.done());
    assert_eq!(engine.cache_occupied_block_count(), Some(1));
}

#[test]
fn handle_allocation_failure_does_not_submit_a_request() {
    let mut engine = engine(0, 8);
    assert!(
        engine
            .submit_with::<()>(input(vec![1], 1), |_| Err(Error::memory(
                "handle allocation failed"
            )))
            .is_err()
    );
    assert!(!engine.has_work());
    assert_eq!(engine.next_request_id(), 1);
    assert_eq!(engine.cache_free_parent_count(), Some(16));
}

#[test]
fn cancellation_checks_engine_identity_and_returns_native_cache() {
    let mut first = engine(0, 8);
    let mut second = engine(0, 8);
    let mut model = Model::default();
    let request = first.submit(input(vec![1], 3)).unwrap();
    assert_eq!(
        second.cancel(&mut model, &request).unwrap_err().kind,
        ErrorKind::InvalidInput
    );
    first.step(&mut model).unwrap();
    assert!(first.cancel(&mut model, &request).unwrap());
    assert!(request.cancelled());
    assert_eq!(request.take_result().unwrap(), [2]);
    assert_eq!(first.cache_free_parent_count(), Some(16));
}

#[test]
fn a_panicking_native_runner_cannot_leave_a_healthy_engine() {
    struct PanickingRunner {
        score_access: bool,
    }
    impl Runner<&'static str> for PanickingRunner {
        fn forward(&mut self, _plan: ExecutionPlan<&'static str>) -> Result<OwnedTokenRows, Error> {
            assert!(self.score_access, "model state may already have changed");
            OwnedTokenRows::new(vec![2], vec![0, 1])
        }
        fn logprobs(&self) -> Option<resin_core::logprobs::LogprobView<'_>> {
            panic!("score storage access failed after model execution");
        }
    }
    for score_access in [false, true] {
        let mut engine = engine(0, 8);
        let request = engine.submit(input(vec![1], 1)).unwrap();
        let error = engine
            .step(&mut PanickingRunner { score_access })
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Execution);
        assert!(engine.poisoned());
        assert!(!request.done());
        assert_eq!(engine.cache_occupied_block_count(), Some(1));
    }
}

#[test]
fn a_panicking_payload_clone_restores_the_cohort_and_releases_its_cache_access() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Payload {
        token: u32,
        fail_clone: Arc<AtomicBool>,
    }
    impl Clone for Payload {
        fn clone(&self) -> Self {
            assert!(
                !self.fail_clone.swap(false, Ordering::SeqCst),
                "payload clone failed"
            );
            Self {
                token: self.token,
                fail_clone: Arc::clone(&self.fail_clone),
            }
        }
    }
    #[derive(Default)]
    struct NativeModel {
        calls: usize,
        ids: Vec<u64>,
    }
    impl Runner<Payload> for NativeModel {
        fn forward(&mut self, plan: ExecutionPlan<Payload>) -> Result<OwnedTokenRows, Error> {
            self.calls += 1;
            self.ids = plan.sequence_ids;
            let indptr = (0..=plan.payloads.len() as u32).collect();
            OwnedTokenRows::new(
                plan.payloads
                    .into_iter()
                    .map(|payload| payload.token)
                    .collect(),
                indptr,
            )
        }
    }

    let mut engine = EngineCore::new(
        RunnerConfig {
            cache_layout: Some(
                KvLayout::new(
                    8,
                    vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
                )
                .unwrap(),
            ),
            ..Default::default()
        },
        4,
        128,
        SchedulerConfig::default(),
        false,
    )
    .unwrap();
    let mut handles = Vec::new();
    for (token, fail_clone) in [(11, false), (21, true)] {
        let mut submission = Submission::new(
            vec![1, 2],
            Payload {
                token,
                fail_clone: Arc::new(AtomicBool::new(fail_clone)),
            },
        );
        submission.max_output_tokens = Some(1);
        handles.push(engine.submit(submission).unwrap());
    }
    let mut model = NativeModel::default();
    let error = engine.step(&mut model).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Rejected);
    assert!(error.to_string().contains("payload cloning"));
    assert!(!engine.poisoned());
    assert_eq!(engine.ready_request_count(), 2);
    assert_eq!(model.calls, 0);
    assert!(handles.iter().all(|handle| !handle.done()));

    engine.step(&mut model).unwrap();
    assert_eq!(model.calls, 1);
    assert_eq!(
        model.ids,
        handles.iter().map(|handle| handle.id()).collect::<Vec<_>>()
    );
    assert_eq!(handles[0].take_result().unwrap(), [11]);
    assert_eq!(handles[1].take_result().unwrap(), [21]);
    assert_eq!(engine.cache_free_parent_count(), Some(8));
}

#[test]
fn enqueued_transaction_retains_requests_and_pages_until_harvest() {
    let mut engine = engine(0, 128);
    let mut model = Model::default();
    let request = engine.submit(input(vec![10], 2)).unwrap();
    let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
    assert!(model.plans.is_empty());
    assert!(engine.has_in_flight_step());
    assert!(engine.has_work());
    assert_eq!(engine.ready_request_count(), 0);
    assert_eq!(engine.active_request_count(), 1);
    assert_eq!(engine.cache_free_parent_count(), Some(15));
    assert_eq!(
        engine.next_phase().unwrap(),
        Some(resin_core::Phase::Prefill)
    );
    assert!(!request.done());
    assert!(engine.prepare_step(&mut model, None).is_err());
    assert!(engine.cancel(&mut model, &request).is_err());
    assert!(engine.close(&mut model).is_err());
    assert!(!engine.poisoned());

    let output = model.forward(plan);
    let output = output
        .as_ref()
        .map(OwnedTokenRows::view)
        .map_err(Clone::clone);
    let events = engine.complete_step_with(&mut model, output, Ok).unwrap();
    assert_eq!(events[0].token_id, 11);
    assert!(!engine.has_in_flight_step());
    assert_eq!(engine.ready_request_count(), 1);
    assert!(engine.cancel(&mut model, &request).unwrap());
    assert_eq!(engine.cache_free_parent_count(), Some(16));
}

#[test]
fn borrowed_output_storage_is_reusable_after_atomic_commit() {
    let mut engine = engine(0, 128);
    let mut model = Model::default();
    let request = engine.submit(input(vec![10], 1)).unwrap();
    engine.prepare_step(&mut model, None).unwrap().unwrap();
    let mut ids = [u32::MAX];
    let mut offsets = [0, 1];
    let events = engine
        .complete_step_with(&mut model, TokenRows::new(&ids, &offsets), Ok)
        .unwrap();
    ids.fill(0);
    offsets.fill(0);
    assert_eq!(events[0].token_id, u32::MAX);
    assert_eq!(request.take_result().unwrap(), [u32::MAX]);
    assert_eq!(engine.cache_free_parent_count(), Some(16));
    assert!(!engine.poisoned());
}

#[test]
fn malformed_csr_output_quarantines_the_accepted_transaction() {
    let mut engine = engine(0, 128);
    let mut model = Model::default();
    let request = engine.submit(input(vec![10], 1)).unwrap();
    engine.prepare_step(&mut model, None).unwrap().unwrap();
    let error = engine
        .complete_step_with(&mut model, TokenRows::new(&[11], &[0, 2]), Ok)
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Execution);
    assert!(engine.poisoned());
    assert_eq!(engine.cache_free_parent_count(), Some(15));
    assert!(model.released.is_empty());
    assert!(!request.done());
}

#[test]
fn rejected_enqueued_transaction_restores_exact_cohort_but_failure_quarantines() {
    let mut engine = engine(0, 128);
    let mut model = Model::default();
    let request = engine.submit(input(vec![10], 2)).unwrap();
    engine.prepare_step(&mut model, None).unwrap().unwrap();
    let rejected = engine.complete_step_with(&mut model, Err(Error::rejected("not launched")), Ok);
    assert_eq!(rejected.unwrap_err().kind, ErrorKind::Rejected);
    assert!(!engine.poisoned());
    assert!(!engine.has_in_flight_step());
    assert_eq!(engine.ready_request_count(), 1);
    let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
    assert_eq!(plan.sequence_ids, [request.id()]);
    let failed = engine.complete_step_with(&mut model, Err(Error::execution("device failed")), Ok);
    assert_eq!(failed.unwrap_err().kind, ErrorKind::Execution);
    assert!(engine.poisoned());
    assert_eq!(engine.cache_free_parent_count(), Some(15));
    assert!(model.released.is_empty());
    assert!(!request.done());
}

#[test]
fn decode_continuation_transfers_writer_lease_and_commits_exact_feedback_depth() {
    let mut engine = EngineCore::new(
        RunnerConfig {
            cache_layout: Some(
                KvLayout::new(
                    4,
                    vec![KvGroupLayout::new(128, 1, KvRetention::FullContext).unwrap()],
                )
                .unwrap(),
            ),
            cache_write_lookahead_tokens: 3,
            ..Default::default()
        },
        4,
        512,
        SchedulerConfig::default(),
        true,
    )
    .unwrap();
    let mut model = Model::default();
    let request = engine.submit(input(vec![1], 40)).unwrap();
    engine.step(&mut model).unwrap();
    let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
    assert_eq!(plan.context_lengths, [1]);
    assert!(engine.retain_continuation(&plan));
    let next = engine.continuation_plan().unwrap().unwrap();
    assert_eq!(next.context_lengths, [5]); // GPU corrects conservative host length.
    assert_eq!(next.cache_groups[0].append_block_offsets, [5]);
    let leased = engine.cache_free_parent_count();
    let events = engine
        .complete_continuing_step_with(&mut model, TokenRows::new(&[3, 4], &[0, 2]), Ok)
        .unwrap();
    assert_eq!(
        events
            .iter()
            .map(|event| event.token_id)
            .collect::<Vec<_>>(),
        [3, 4]
    );
    assert!(engine.has_in_flight_step());
    assert_eq!(engine.cache_free_parent_count(), leased);
    let following = engine.continuation_plan().unwrap().unwrap();
    assert_eq!(following.context_lengths, [7]); // Actual 1 + 2, then maximum 4.
    assert_eq!(following.token_ids, [4]);
    engine
        .complete_step_with(&mut model, TokenRows::new(&[5], &[0, 1]), Ok)
        .unwrap();
    assert!(!engine.has_in_flight_step());
    let next = engine.prepare_step(&mut model, None).unwrap().unwrap();
    assert_eq!(next.context_lengths, [4]);
    assert_eq!(next.token_ids, [5]);
    engine
        .complete_step_with(&mut model, Err(Error::rejected("not launched")), Ok)
        .unwrap_err();
    engine.close(&mut model).unwrap();
    assert_eq!(request.take_result().unwrap(), [2, 3, 4, 5]);
    assert_eq!(engine.cache_free_parent_count(), Some(4));
}

#[test]
fn unsafe_decode_boundaries_fall_back_before_enqueuing_a_continuation() {
    for (prompt, limit) in [(vec![1; 127], 40), (vec![1], 4)] {
        let mut engine = EngineCore::new(
            RunnerConfig {
                cache_layout: Some(
                    KvLayout::new(
                        8,
                        vec![KvGroupLayout::new(128, 1, KvRetention::FullContext).unwrap()],
                    )
                    .unwrap(),
                ),
                cache_write_lookahead_tokens: 3,
                ..Default::default()
            },
            4,
            512,
            SchedulerConfig::default(),
            false,
        )
        .unwrap();
        let mut model = Model::default();
        engine.submit(input(prompt, limit)).unwrap();
        engine.step(&mut model).unwrap();
        let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
        assert!(!engine.retain_continuation(&plan));
        assert!(engine.continuation_plan().unwrap().is_none());
        let output = model.forward(plan);
        let output = output
            .as_ref()
            .map(OwnedTokenRows::view)
            .map_err(Clone::clone);
        engine.complete_step_with(&mut model, output, Ok).unwrap();
        engine.close(&mut model).unwrap();
    }
}

#[test]
fn decode_rows_past_max_speculative_rows_continue_closer_to_a_block_end() {
    // Lookahead 3 and two rows at position 124 of 128-token blocks. A step that may speculate writes up to four
    // tokens a row, so a second step could cross the block; past max_speculative_rows each row writes one token
    // and leases no lookahead.
    for (speculative, retained) in [(None, false), (Some(1), true), (Some(2), false)] {
        let mut engine = EngineCore::new(
            RunnerConfig {
                cache_layout: Some(
                    KvLayout::new(
                        8,
                        vec![KvGroupLayout::new(128, 1, KvRetention::FullContext).unwrap()],
                    )
                    .unwrap(),
                ),
                cache_write_lookahead_tokens: 3,
                max_speculative_rows: speculative,
                ..Default::default()
            },
            4,
            512,
            SchedulerConfig::default(),
            true,
        )
        .unwrap();
        let mut model = Model::default();
        engine.submit(input(vec![1; 124], 40)).unwrap();
        engine.submit(input(vec![2; 124], 40)).unwrap();
        let plan = loop {
            let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
            if plan.phase == Phase::Decode && plan.sequence_ids.len() == 2 {
                break plan;
            }
            let output = model.forward(plan);
            let output = output
                .as_ref()
                .map(OwnedTokenRows::view)
                .map_err(Clone::clone);
            engine.complete_step_with(&mut model, output, Ok).unwrap();
        };
        assert_eq!(plan.context_lengths, [124, 124]);
        assert_eq!(
            engine.retain_continuation(&plan),
            retained,
            "{speculative:?}"
        );
        if retained {
            let next = engine.continuation_plan().unwrap().unwrap();
            assert_eq!(next.context_lengths, [125, 125]); // one token a row, not four
            engine
                .complete_continuing_step_with(&mut model, TokenRows::new(&[3, 3], &[0, 1, 2]), Ok)
                .unwrap();
            // a row past max_speculative_rows may not return more than one token
            let error = engine
                .complete_step_with(&mut model, TokenRows::new(&[4, 5, 4], &[0, 2, 3]), Ok)
                .unwrap_err();
            assert_eq!(error.kind, ErrorKind::Internal);
        } else {
            assert!(engine.continuation_plan().unwrap().is_none());
            let output = model.forward(plan);
            let output = output
                .as_ref()
                .map(OwnedTokenRows::view)
                .map_err(Clone::clone);
            engine.complete_step_with(&mut model, output, Ok).unwrap();
            engine.close(&mut model).unwrap();
        }
    }
}

#[test]
fn lookahead_drop_near_a_block_end_keeps_grown_pages() {
    // Two rows at 125 may speculate, so their step leases lookahead 3 into the next 128-token block. A third row
    // then takes the batch past max_speculative_rows: no lookahead, so the two rows need one block less than they
    // hold. That must keep the grown pages, not fail the step.
    let mut engine = EngineCore::new(
        RunnerConfig {
            cache_layout: Some(
                KvLayout::new(
                    8,
                    vec![KvGroupLayout::new(128, 1, KvRetention::FullContext).unwrap()],
                )
                .unwrap(),
            ),
            cache_write_lookahead_tokens: 3,
            max_speculative_rows: Some(2),
            ..Default::default()
        },
        4,
        512,
        SchedulerConfig::default(),
        false,
    )
    .unwrap();
    let mut model = Model::default();
    engine.submit(input(vec![1; 125], 40)).unwrap();
    engine.submit(input(vec![2; 125], 40)).unwrap();
    let mut decoded = [0usize; 4];
    let mut joined = false;
    while decoded[3] < 2 {
        let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
        if plan.phase == Phase::Decode {
            decoded[plan.sequence_ids.len()] += 1;
        }
        let output = model.forward(plan);
        let output = output
            .as_ref()
            .map(OwnedTokenRows::view)
            .map_err(Clone::clone);
        engine.complete_step_with(&mut model, output, Ok).unwrap();
        if decoded[2] > 0 && !joined {
            engine.submit(input(vec![3; 8], 40)).unwrap();
            joined = true;
        }
    }
    engine.close(&mut model).unwrap();
}

#[test]
fn continuation_outcomes_are_counted() {
    // 128-token blocks, lookahead 3: a step at 1 continues; one at 124 would lease past its block; queued work
    // asks for a fresh plan.
    for (prompt, queued, expected) in [
        (1, false, "retained"),
        (124, false, "block"),
        (1, true, "queue"),
    ] {
        let mut engine = stop_overlap_engine();
        engine.enable_metrics().unwrap();
        let mut model = Model::default();
        engine.submit(input(vec![1; prompt], 40)).unwrap();
        engine.step(&mut model).unwrap();
        let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
        if queued {
            engine.submit(input(vec![2; 4], 40)).unwrap();
        }
        let retained = engine.retain_continuation(&plan);
        let counts = engine.metrics_snapshot().unwrap().continuations;
        let got = [
            ("retained", counts.retained),
            ("queue", counts.queue),
            ("row", counts.row),
            ("block", counts.block),
        ];
        for (outcome, count) in got {
            assert_eq!(
                count,
                u64::from(outcome == expected),
                "{prompt} {queued}: {got:?}"
            );
        }
        assert_eq!(retained, expected == "retained");
        if retained {
            engine.continuation_plan().unwrap().unwrap();
            engine
                .complete_continuing_step_with(&mut model, TokenRows::new(&[3], &[0, 1]), Ok)
                .unwrap();
            engine
                .complete_step_with(&mut model, TokenRows::new(&[4], &[0, 1]), Ok)
                .unwrap();
        } else {
            let output = model.forward(plan);
            let output = output
                .as_ref()
                .map(OwnedTokenRows::view)
                .map_err(Clone::clone);
            engine.complete_step_with(&mut model, output, Ok).unwrap();
        }
        engine.close(&mut model).unwrap();
    }
}

fn stop_overlap_engine() -> EngineCore<&'static str> {
    EngineCore::new(
        RunnerConfig {
            cache_layout: Some(
                KvLayout::new(
                    8,
                    vec![KvGroupLayout::new(128, 1, KvRetention::FullContext).unwrap()],
                )
                .unwrap(),
            ),
            cache_write_lookahead_tokens: 3,
            ..Default::default()
        },
        4,
        512,
        SchedulerConfig::default(),
        true,
    )
    .unwrap()
}

#[test]
fn stopped_continuation_publishes_result_but_keeps_pages_until_successor_finishes() {
    for stop in [3, 4, 5] {
        let mut engine = stop_overlap_engine();
        engine.enable_metrics().unwrap();
        let mut model = Model::default();
        let mut submission = input(vec![1], 40);
        submission.stop_token_ids = vec![stop];
        let request = engine.submit(submission).unwrap();
        engine.step(&mut model).unwrap();
        let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
        assert!(engine.retain_continuation(&plan));
        engine.continuation_plan().unwrap().unwrap(); // Successor accepted on device.
        let leased = engine.cache_free_parent_count();
        let idle_before = engine.metrics_snapshot().unwrap().scheduler_idle_seconds;

        let events = engine
            .complete_continuing_step_with(&mut model, TokenRows::new(&[3, 4, 5], &[0, 3]), Ok)
            .unwrap();
        assert_eq!(
            events
                .iter()
                .map(|event| event.token_id)
                .collect::<Vec<_>>(),
            (3..=stop).collect::<Vec<_>>()
        );
        assert!(events.last().unwrap().finished);
        assert_eq!(
            events.last().unwrap().finish_reason,
            Some(resin_core::engine::CompletionReason::Stop)
        );
        assert!(request.done());
        assert_eq!(
            request.take_result().unwrap(),
            (2..=stop).collect::<Vec<_>>()
        );
        assert_eq!(engine.active_request_count(), 0);
        let metrics = engine.metrics_snapshot().unwrap();
        assert_eq!(metrics.scheduler_idle_seconds, idle_before);
        assert_eq!(metrics.completed_requests, 1);
        assert_eq!(metrics.generation_tokens, u64::from(stop - 1));
        assert_eq!(
            metrics.inter_token_latency_seconds.count,
            u64::from(stop - 2)
        );
        assert_eq!(engine.ready_request_count(), 0);
        assert!(engine.has_work() && engine.has_in_flight_step());
        assert!(engine.continuation_plan().unwrap().is_none());
        assert_eq!(engine.cache_free_parent_count(), leased);
        assert!(model.released.is_empty());
        assert!(engine.cancel(&mut model, &request).is_err());

        // The device used the untruncated accepted block for feedback. Neither
        // its extra positions nor its sampled output belong to this request.
        let discarded = engine
            .complete_step_with(
                &mut model,
                TokenRows::new(&[100, 101, 102, 103], &[0, 4]),
                Ok,
            )
            .unwrap();
        assert!(discarded.is_empty());
        assert_eq!(model.released, [request.id()]);
        assert_eq!(engine.cache_free_parent_count(), Some(8));
        assert!(!engine.has_work());
        assert!(!engine.cancel(&mut model, &request).unwrap());
        assert!(request.take_result().is_err()); // Never refill a consumed result.
        engine.close(&mut model).unwrap();
        assert_eq!(model.released, [request.id()]);
        let metrics = engine.metrics_snapshot().unwrap();
        assert_eq!(metrics.aborted_requests, 0);
        assert_eq!(metrics.decode_tokens, u64::from(stop - 1));
    }
}

#[test]
fn metrics_distinguish_waiting_running_rejection_cancellation_and_completion() {
    let mut engine = engine(0, 2);
    engine.enable_metrics().unwrap();
    let request = engine.submit(input(vec![1, 2, 3, 4], 2)).unwrap();
    let cancelled = engine.submit(input(vec![5, 6], 2)).unwrap();
    let mut model = Model::default();
    assert_eq!(engine.metrics_snapshot().unwrap().waiting_requests, 2);
    engine.cancel(&mut model, &cancelled).unwrap();
    model.outputs.push_back(Err(Error::rejected("retry")));
    assert!(engine.step(&mut model).is_err());
    let metrics = engine.metrics_snapshot().unwrap();
    assert_eq!(metrics.waiting_requests, 1);
    assert_eq!(metrics.running_requests, 0);
    assert_eq!(metrics.prefill_compute_tokens, 0);
    assert_eq!(metrics.queue_time_seconds.count, 0);

    engine.step(&mut model).unwrap();
    let metrics = engine.metrics_snapshot().unwrap();
    assert_eq!(metrics.running_requests, 1);
    assert_eq!(metrics.prefill_compute_tokens, 2);
    assert_eq!(metrics.decode_tokens, 0);
    assert_eq!(metrics.time_to_first_token_seconds.count, 0);
    while engine.has_work() {
        engine.step(&mut model).unwrap();
    }
    assert!(request.done());
    let metrics = engine.metrics_snapshot().unwrap();
    assert_eq!(metrics.accepted_requests, 2);
    assert_eq!(metrics.aborted_requests, 1);
    assert_eq!(metrics.completed_requests, 1);
    assert_eq!(metrics.waiting_requests + metrics.running_requests, 0);
    assert_eq!(metrics.prompt_tokens, 4);
    assert_eq!(metrics.prefill_compute_tokens, 4);
    assert_eq!(metrics.generation_tokens, 2);
    assert_eq!(metrics.queue_time_seconds.count, 1);
    assert_eq!(metrics.time_to_first_token_seconds.count, 1);
}

#[test]
fn retraction_counts_compute_replay_without_duplicating_logical_tokens() {
    let mut engine = EngineCore::new(
        RunnerConfig {
            cache_layout: Some(
                KvLayout::new(
                    3,
                    vec![KvGroupLayout::new(1, 1, KvRetention::FullContext).unwrap()],
                )
                .unwrap(),
            ),
            continuation_prefill: true,
            ..Default::default()
        },
        2,
        3,
        SchedulerConfig {
            schedule_conservativeness: 0.0,
            ..Default::default()
        },
        false,
    )
    .unwrap();
    engine.enable_metrics().unwrap();
    engine.submit(input(vec![1], 3)).unwrap();
    engine.submit(input(vec![10], 3)).unwrap();
    let mut model = Model::default();
    while engine.has_work() {
        engine.step(&mut model).unwrap();
    }
    let metrics = engine.metrics_snapshot().unwrap();
    assert_eq!(metrics.retracted_requests, 1);
    assert_eq!(metrics.prompt_tokens, 2);
    assert_eq!(metrics.prefill_compute_tokens, 3);
    assert_eq!(metrics.generation_tokens, 6);
    assert_eq!(metrics.queue_time_seconds.count, 2);
}

#[test]
fn stopped_middle_row_retains_dense_successor_slots_and_variable_acceptance() {
    let mut engine = stop_overlap_engine();
    let mut model = Model::default();
    let requests: Vec<_> = [1, 10, 20]
        .into_iter()
        .map(|token| {
            let mut submission = input(vec![token], 40);
            submission.stop_token_ids = vec![99];
            engine.submit(submission).unwrap()
        })
        .collect();
    engine.step(&mut model).unwrap();
    let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
    assert!(engine.retain_continuation(&plan));
    engine.continuation_plan().unwrap().unwrap();
    let events = engine
        .complete_continuing_step_with(
            &mut model,
            TokenRows::new(&[3, 4, 99, 100, 101, 22], &[0, 2, 5, 6]),
            Ok,
        )
        .unwrap();
    assert_eq!(events.len(), 4);
    assert_eq!(requests[1].take_result().unwrap(), [11, 99]);
    assert_eq!(engine.active_request_count(), 2);
    assert_eq!(engine.cache_free_parent_count(), Some(5));
    assert!(model.released.is_empty());
    assert!(!engine.has_continuation());

    let events = engine
        .complete_step_with(
            &mut model,
            TokenRows::new(&[5, 900, 901, 23, 24, 25, 26], &[0, 1, 3, 7]),
            Ok,
        )
        .unwrap();
    assert_eq!(
        events
            .iter()
            .map(|event| (event.request_id, event.token_id))
            .collect::<Vec<_>>(),
        [
            (requests[0].id(), 5),
            (requests[2].id(), 23),
            (requests[2].id(), 24),
            (requests[2].id(), 25),
            (requests[2].id(), 26),
        ]
    );
    assert_eq!(model.released, [requests[1].id()]);
    assert_eq!(engine.cache_free_parent_count(), Some(6));
    let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
    assert_eq!(plan.sequence_ids, [requests[0].id(), requests[2].id()]);
    assert_eq!(plan.context_lengths, [4, 6]);
    assert_eq!(plan.token_ids, [5, 26]);
    engine
        .complete_step_with(&mut model, Err(Error::rejected("not launched")), Ok)
        .unwrap_err();
    assert!(engine.cancel(&mut model, &requests[0]).unwrap());
    assert!(requests[0].cancelled());
    engine.close(&mut model).unwrap();
    assert_eq!(engine.cache_free_parent_count(), Some(8));
    assert_eq!(requests[0].take_result().unwrap(), [2, 3, 4, 5]);
    assert_eq!(requests[2].take_result().unwrap(), [21, 22, 23, 24, 25, 26]);
}

#[test]
fn failed_successor_quarantines_terminal_rows_without_resurrection() {
    for failure in 0..3 {
        let mut engine = stop_overlap_engine();
        let mut model = Model::default();
        let mut submission = input(vec![1], 40);
        submission.stop_token_ids = vec![3];
        let request = engine.submit(submission).unwrap();
        engine.step(&mut model).unwrap();
        let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
        assert!(engine.retain_continuation(&plan));
        engine.continuation_plan().unwrap().unwrap();
        engine
            .complete_continuing_step_with(&mut model, TokenRows::new(&[3, 4], &[0, 2]), Ok)
            .unwrap();
        assert_eq!(request.take_result().unwrap(), [2, 3]);
        let output = match failure {
            0 => Err(Error::rejected("accepted successor unavailable")),
            1 => TokenRows::new(&[], &[0, 0]),
            _ => {
                model.release_fails = true;
                TokenRows::new(&[5], &[0, 1])
            }
        };
        engine
            .complete_step_with(&mut model, output, Ok)
            .unwrap_err();
        assert!(engine.poisoned());
        assert!(request.done() && !request.cancelled());
        assert!(request.take_result().is_err());
        assert_eq!(engine.ready_request_count(), 0);
        assert_eq!(engine.cache_free_parent_count(), Some(7));
        assert!(model.released.is_empty());
        assert!(engine.close(&mut model).is_err());
    }
}

#[test]
fn failure_after_next_enqueue_keeps_transferred_lease_quarantined() {
    for output in [
        Err(Error::rejected("prior result unavailable")),
        TokenRows::new(&[], &[0, 0]),
    ] {
        let mut engine = EngineCore::new(
            RunnerConfig {
                cache_layout: Some(
                    KvLayout::new(
                        4,
                        vec![KvGroupLayout::new(128, 1, KvRetention::FullContext).unwrap()],
                    )
                    .unwrap(),
                ),
                cache_write_lookahead_tokens: 3,
                ..Default::default()
            },
            4,
            512,
            SchedulerConfig::default(),
            false,
        )
        .unwrap();
        let mut model = Model::default();
        let request = engine.submit(input(vec![1], 40)).unwrap();
        engine.step(&mut model).unwrap();
        let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
        assert!(engine.retain_continuation(&plan));
        engine.continuation_plan().unwrap().unwrap(); // Next GPU work is accepted.
        engine
            .complete_continuing_step_with(&mut model, output, Ok)
            .unwrap_err();
        assert!(engine.poisoned());
        assert_eq!(engine.ready_request_count(), 0);
        assert_eq!(engine.cache_free_parent_count(), Some(3));
        assert!(model.released.is_empty());
        assert!(!request.done());
        assert!(engine.close(&mut model).is_err());
    }
}

/// Pausing a stream is the frontend's answer to a client that stopped reading: it must stop
/// producing tokens without giving up its place, and it must not lose or repeat a token.
#[test]
fn a_paused_request_is_not_scheduled_and_resumes_where_it_stopped() {
    let mut engine = engine(0, 8);
    let mut model = Model::default();
    let request = engine.submit(input(vec![1], 8)).unwrap();

    // Run until it is decoding.
    let mut seen = Vec::new();
    for _ in 0..3 {
        seen.extend(
            engine
                .step(&mut model)
                .unwrap()
                .into_iter()
                .map(|event| event.token_id),
        );
    }
    assert!(!seen.is_empty(), "the request decodes before it is paused");

    // Paused: no tokens, and the engine reports nothing to do.
    assert!(engine.set_paused(request.id(), true));
    assert!(
        engine.step(&mut model).unwrap().is_empty(),
        "a paused request produces no tokens"
    );
    assert!(!engine.has_work(), "a paused request is not work");

    // Resumed: it continues from where it stopped.
    assert!(engine.set_paused(request.id(), false));
    assert!(
        !engine.step(&mut model).unwrap().is_empty(),
        "a resumed request produces tokens again"
    );

    // Finish it, then check the whole sequence arrived in order, nothing lost or repeated.
    for _ in 0..16 {
        if request.done() {
            break;
        }
        engine.step(&mut model).unwrap();
    }
    assert!(request.done(), "the resumed request reaches its limit");
    let result = request.take_result().unwrap();
    assert_eq!(
        result,
        (0..result.len() as u32)
            .map(|step| 2 + step)
            .collect::<Vec<_>>()
    );
}

/// A pause that arrives while a stream's step is in flight is the case that matters: an
/// overlapped step keeps the dispatched cohort out of the scheduler across the round boundary,
/// so a pause that only searched the scheduler would be dropped. Two streams prove it: pausing
/// one must not disturb the other's tokens by a single one, and the paused one must produce
/// nothing until it is resumed.
#[test]
fn pausing_one_decode_stream_leaves_another_undisturbed() {
    /// Drive one step, pausing `pause` while the step is in flight.
    fn step(
        engine: &mut EngineCore<&'static str>,
        model: &mut Model,
        pause: Option<(u64, bool)>,
    ) -> Vec<(u64, u32)> {
        let Some(plan) = engine.prepare_step(model, None).unwrap() else {
            return Vec::new();
        };
        if let Some((id, paused)) = pause {
            assert!(
                engine.set_paused(id, paused),
                "a pause must reach the cohort that is in flight"
            );
        }
        let output = model.forward(plan);
        let rows = output.as_ref().map(OwnedTokenRows::view).map_err(Clone::clone);
        engine
            .complete_step_with(model, rows, Ok)
            .unwrap()
            .into_iter()
            .map(|event| (event.request_id, event.token_id))
            .collect()
    }

    // The reference: two streams decoding together, nothing paused.
    let mut reference = engine(0, 8);
    let mut model = Model::default();
    let first = reference.submit(input(vec![1], 6)).unwrap();
    let _second = reference.submit(input(vec![2], 6)).unwrap();
    let mut expected: Vec<(u64, u32)> = Vec::new();
    // As many steps as the paused arm runs, so the two sequences are comparable step for step.
    for _ in 0..8 {
        expected.extend(step(&mut reference, &mut model, None));
    }
    let expected_first: Vec<u32> = expected
        .iter()
        .filter(|(id, _)| *id == first.id())
        .map(|(_, token)| *token)
        .collect();
    assert!(expected_first.len() >= 3, "the reference decodes: {expected:?}");

    // The same two streams, with `second` paused while a step is in flight, then resumed.
    let mut engine = engine(0, 8);
    let mut model = Model::default();
    let first = engine.submit(input(vec![1], 6)).unwrap();
    let second = engine.submit(input(vec![2], 6)).unwrap();
    let mut seen: Vec<(u64, u32)> = Vec::new();
    for _ in 0..2 {
        seen.extend(step(&mut engine, &mut model, None));
    }
    assert!(
        seen.iter().any(|(id, _)| *id == second.id()),
        "the stream to be paused decodes first"
    );
    // Paused while in flight: it produces nothing more, and the other stream is unaffected.
    let mut paused_tokens = 0;
    for round in 0..3 {
        let produced = step(&mut engine, &mut model, Some((second.id(), true)));
        let from_second = produced.iter().filter(|(id, _)| *id == second.id()).count();
        if round > 0 {
            assert_eq!(
                from_second, 0,
                "a paused stream produces nothing: {produced:?}"
            );
        }
        paused_tokens += from_second;
        seen.extend(produced);
    }
    assert!(
        paused_tokens <= 1,
        "only the token already in flight when the pause landed may arrive: {paused_tokens}"
    );

    let paused_seen: Vec<(u64, u32)> = seen[..].to_vec();
    let first_while_paused: Vec<u32> = paused_seen
        .iter()
        .filter(|(id, _)| *id == first.id())
        .map(|(_, token)| *token)
        .collect();
    assert_eq!(
        first_while_paused,
        expected_first[..first_while_paused.len()],
        "the other stream's tokens are identical to the reference's"
    );
    // Resumed: the next selection admits it again, and it continues where it stopped.
    let resumed_at = step(&mut engine, &mut model, Some((second.id(), false)));
    assert!(
        !resumed_at.iter().any(|(id, _)| *id == second.id()),
        "a resume lands after this step's cohort was chosen: {resumed_at:?}"
    );
    let resumed = step(&mut engine, &mut model, None);
    assert!(
        resumed.iter().any(|(id, _)| *id == second.id()),
        "a resumed stream is scheduled again while the other one runs: {resumed:?}"
    );
}

/// A paused stream must stop holding one of the `max_running_requests` slots, or a slow
/// client would starve the batch it is no longer contributing to.
#[test]
fn a_paused_request_gives_up_its_running_slot() {
    let mut engine = EngineCore::new(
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
        1,
        128,
        SchedulerConfig::default(),
        false,
    )
    .unwrap();
    let mut model = Model::default();
    let first = engine.submit(input(vec![1], 8)).unwrap();
    let second = engine.submit(input(vec![2], 8)).unwrap();

    // With one slot, only `first` runs.
    let running: Vec<u64> = engine
        .step(&mut model)
        .unwrap()
        .into_iter()
        .map(|event| event.request_id)
        .collect();
    assert!(!running.is_empty());
    assert!(running.iter().all(|id| *id == first.id()));

    // Pausing it frees the slot for `second`, and produces nothing for `first`.
    assert!(engine.set_paused(first.id(), true));
    let after: Vec<u64> = engine
        .step(&mut model)
        .unwrap()
        .into_iter()
        .map(|event| event.request_id)
        .collect();
    assert!(!after.is_empty(), "the freed slot admits the waiting request");
    assert!(
        after.iter().all(|id| *id == second.id()),
        "the paused request takes no step"
    );
}

/// A runner that serves a prefill row as a unit it cannot share declares `prefill_rows_per_step`. The
/// DeepSeek-V4.1 CP4 runner is the live case: a round is ONE row, so a step carrying two rows cannot be a
/// round -- and the only other answer the executor has is the ordinary full-layer path, i.e. a silent
/// substitution of a different implementation. The engine must therefore never hand such a runner a prefill
/// step with two rows, and the rows it does not select must stay ready (dispatched next step, in order)
/// rather than being failed or backfilled.
#[test]
fn a_runner_that_cannot_carry_two_prefill_rows_is_never_handed_two() {
    for cap in [None, Some(1u32)] {
        let mut engine = EngineCore::new(
            RunnerConfig {
                cache_layout: Some(
                    KvLayout::new(
                        32,
                        vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
                    )
                    .unwrap(),
                ),
                continuation_prefill: true,
                prefill_rows_per_step: cap.map(|cap| NonZeroU32::new(cap).unwrap()),
                ..Default::default()
            },
            4,
            128,
            SchedulerConfig {
                prefill_chunk_size: NonZeroU32::new(4).unwrap(),
                ..Default::default()
            },
            false,
        )
        .unwrap();
        let mut model = Model::default();
        let first = engine.submit(input(vec![1, 2, 3, 4, 5, 6], 1)).unwrap();
        let second = engine
            .submit(input(vec![11, 12, 13, 14, 15, 16], 1))
            .unwrap();
        while engine.has_work() {
            engine.step(&mut model).unwrap();
        }
        let prefill: Vec<usize> = model
            .plans
            .iter()
            .filter(|plan| plan.phase == Phase::Prefill)
            .map(|plan| plan.context_lengths.len())
            .collect();
        let widest = prefill.iter().copied().max().unwrap_or(0);
        match cap {
            // the control: without a cap the two ready rows share one prefill step, which is the input the
            // CP4 runner used to answer by delegating
            None => assert_eq!(widest, 2, "the control did not pack two rows: {prefill:?}"),
            Some(_) => assert_eq!(
                widest, 1,
                "a capped runner was handed {widest} rows: {prefill:?}"
            ),
        }
        // and both requests still complete, so the cap reorders nothing away
        assert_eq!(first.take_result().unwrap().len(), 1);
        assert_eq!(second.take_result().unwrap().len(), 1);
        engine.close(&mut model).unwrap();
    }
}
