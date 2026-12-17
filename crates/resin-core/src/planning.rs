use std::fmt;
use std::num::NonZeroU32;

use crate::{Phase, SequenceStep, TokenRange};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanningConfig {
    pub max_batch_tokens: Option<NonZeroU32>,
    pub prefill_chunk_size: NonZeroU32,
    pub checkpoint_alignment: Option<NonZeroU32>,
    /// The cache layout's `replay_suffix_tokens`: a prefix hit leaves at
    /// least this many final prefill tokens to compute.
    pub replay_suffix_tokens: u32,
    /// Keep a prompt that fits ONE chunk at its whole length instead of rounding
    /// the row down to a checkpoint. The DeepSeek-V4.1 CP4 runner sets it: a
    /// round's row is the prompt end (a 2048-token prompt at start 0 is one
    /// padded round), and rounding it down to 1792 would leave a 256-token tail
    /// row. Default false: the ordinary path keeps the rounding so a repeat can
    /// hit the single-row prompt's checkpoint.
    pub unrounded_single_chunk: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RequestProgress {
    pub phase: Phase,
    pub prefill_length: u32,
    pub logical_context: u32,
    pub sample_at_prefill_end: bool,
    /// Half-open token ranges which must be processed in one prefill row.
    pub atomic_prefill_spans: Vec<(u32, u32)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanningError {
    MixedPhases,
    InvalidPrefillProgress,
    AtomicPrefillSpanExceedsBudget,
    TokenRangeOverflow,
}

impl fmt::Display for PlanningError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MixedPhases => {
                formatter.write_str("scheduler selected requests from different phases")
            }
            Self::InvalidPrefillProgress => {
                formatter.write_str("prefill cursor must be before prompt length")
            }
            Self::AtomicPrefillSpanExceedsBudget => {
                formatter.write_str("an atomic prefill span exceeds the current row token budget")
            }
            Self::TokenRangeOverflow => formatter.write_str("scheduled token range overflows u32"),
        }
    }
}

impl std::error::Error for PlanningError {}

/// Choose the token range for each request in the current dispatch.
///
pub fn schedule_ready_prefix(
    requests: &[RequestProgress],
    config: PlanningConfig,
) -> Result<Vec<SequenceStep>, PlanningError> {
    let Some(first) = requests.first() else {
        return Ok(Vec::new());
    };
    if requests.iter().any(|request| request.phase != first.phase) {
        return Err(PlanningError::MixedPhases);
    }

    let mut remaining_batch_tokens = config.max_batch_tokens.map(NonZeroU32::get);
    let mut steps = Vec::with_capacity(requests.len());
    for request in requests {
        if remaining_batch_tokens == Some(0) {
            break;
        }
        let desired = match request.phase {
            Phase::Prefill => request
                .prefill_length
                .checked_sub(request.logical_context)
                .filter(|remaining| *remaining != 0)
                .ok_or(PlanningError::InvalidPrefillProgress)?
                .min(config.prefill_chunk_size.get()),
            Phase::Decode => 1,
        };
        let mut count = remaining_batch_tokens.map_or(desired, |budget| desired.min(budget));
        if request.phase == Phase::Prefill
            && let Some(alignment) = config.checkpoint_alignment
        {
            let proposed_end = request
                .logical_context
                .checked_add(count)
                .ok_or(PlanningError::TokenRangeOverflow)?;
            // A cached request must replay at least one token to recover its
            // logits, and at least `replay_suffix_tokens` when the layout says
            // so. A prefix hit therefore ends at or before `restorable`. A
            // chunk that passes it stops at the final checkpoint at or before
            // it, so that a later request can restore that checkpoint.
            // Intermediate chunks merely round down to a checkpoint without
            // forcing tiny per-block calls.
            let restorable = request
                .prefill_length
                .saturating_sub(config.replay_suffix_tokens.max(1));
            let checkpoint_limit = proposed_end.min(restorable);
            let checkpoint_end = checkpoint_limit / alignment.get() * alignment.get();
            // A FINISHING ROW THAT IS NOT THE FIRST ROW IS NOT ROUNDED DOWN. The checkpoint rounding leaves
            // the last row as the ragged remainder of `prefill_length` (a <=256-token tail on every aligned
            // prompt), which is a row of its own -- an ordinary row at ~1.1 s on a CP4 build, or a padded
            // round -- for at most 256 tokens of work. When such a row can carry the whole remainder within
            // the chunk budget it does: 20,480 -> [4096 x 5], 14,336 -> [4096 x 3, 2048], 200,000 ->
            // [48 x 4096, 3392].
            //
            // A PROMPT THAT FITS ONE CHUNK KEEPS THE ROUNDING (`logical_context == 0` is the disjunction's
            // second arm, NOT a conjunct: a single-chunk prompt's row is the finishing row, so a conjunct
            // would drop the rounding instead of the merge). The published checkpoints are the row ends, and
            // `find` never matches the whole prompt (it leaves `alignment` tokens unmatched), so a single-row
            // prompt's rounded row end is the ONLY checkpoint a repeat can hit. Merging it makes every repeat
            // of a short prompt a full miss. After a previous row the merge only coarsens the hit to the
            // previous row's end (a chunk, which on the CP4 build is one round at ~0.9 s against the ~1.1 s
            // ordinary tail row it replaces).
            //
            // `unrounded_single_chunk` (the CP4 runner's setting) drops that single-chunk rounding: a
            // 2048-token prompt becomes ONE padded round instead of a 1792-token round plus a 256-token tail
            // row, at the cost of the exact repeat's checkpoint (a repeat of the same prompt misses; a longer
            // prompt sharing the 2048-token prefix still hits the 2048 checkpoint).
            if checkpoint_end > request.logical_context
                && checkpoint_end < proposed_end
                && (proposed_end < request.prefill_length
                    || (request.logical_context == 0 && !config.unrounded_single_chunk))
            {
                count = checkpoint_end - request.logical_context;
            }
        }
        let mut end = request
            .logical_context
            .checked_add(count)
            .ok_or(PlanningError::TokenRangeOverflow)?;
        if request.phase == Phase::Prefill {
            for &(span_start, span_end) in &request.atomic_prefill_spans {
                if span_start < end && end < span_end {
                    let hard_end = request
                        .logical_context
                        .checked_add(desired.min(remaining_batch_tokens.unwrap_or(desired)))
                        .ok_or(PlanningError::TokenRangeOverflow)?;
                    if span_end <= hard_end {
                        end = span_end;
                    } else if span_start > request.logical_context {
                        end = span_start;
                    } else if steps.is_empty() {
                        return Err(PlanningError::AtomicPrefillSpanExceedsBudget);
                    } else {
                        return Ok(steps);
                    }
                    break;
                }
            }
        }
        let count = NonZeroU32::new(end - request.logical_context)
            .expect("atomic spans preserve positive request work");
        steps.push(SequenceStep {
            phase: request.phase,
            tokens: TokenRange {
                start: request.logical_context,
                count,
            },
            sample: match request.phase {
                Phase::Prefill => request.sample_at_prefill_end && end == request.prefill_length,
                Phase::Decode => true,
            },
        });
        if let Some(remaining) = &mut remaining_batch_tokens {
            *remaining -= count.get();
        }
    }
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefill(prefill_length: u32, logical_context: u32) -> RequestProgress {
        RequestProgress {
            phase: Phase::Prefill,
            prefill_length,
            logical_context,
            sample_at_prefill_end: true,
            atomic_prefill_spans: Vec::new(),
        }
    }

    #[test]
    fn token_budget_and_chunk_limit_compose() {
        let steps = schedule_ready_prefix(
            &[prefill(4, 0), prefill(4, 0)],
            PlanningConfig {
                max_batch_tokens: NonZeroU32::new(3),
                prefill_chunk_size: NonZeroU32::new(2).unwrap(),
                checkpoint_alignment: None,
                replay_suffix_tokens: 0,
                unrounded_single_chunk: false,
            },
        )
        .unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].tokens.count.get(), 2);
        assert_eq!(steps[1].tokens.count.get(), 1);
        assert!(!steps[0].sample);
        assert!(!steps[1].sample);
    }

    #[test]
    fn token_budget_is_consumed_in_request_order() {
        let steps = schedule_ready_prefix(
            &[prefill(4, 0), prefill(4, 0)],
            PlanningConfig {
                max_batch_tokens: NonZeroU32::new(4),
                prefill_chunk_size: NonZeroU32::new(8).unwrap(),
                checkpoint_alignment: None,
                replay_suffix_tokens: 0,
                unrounded_single_chunk: false,
            },
        )
        .unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].tokens.count.get(), 4);
        assert!(steps[0].sample);
    }

    #[test]
    fn prefills_are_not_limited_by_cache_page_boundaries() {
        let steps = schedule_ready_prefix(
            &[prefill(100, 30)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(50).unwrap(),
                checkpoint_alignment: None,
                replay_suffix_tokens: 0,
                unrounded_single_chunk: false,
            },
        )
        .unwrap();
        assert_eq!(steps[0].tokens.count.get(), 50);
    }

    #[test]
    fn recurrent_prefill_stops_once_at_the_last_checkpoint_before_prompt_end() {
        // A PROMPT THAT FITS ONE CHUNK KEEPS ITS ROUNDED CHECKPOINT: a single-row prompt's row end is the only
        // checkpoint a repeat can hit (`find` leaves `alignment` tokens unmatched), so it is not merged.
        let first = schedule_ready_prefix(
            &[prefill(10, 0)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(32).unwrap(),
                checkpoint_alignment: NonZeroU32::new(4),
                replay_suffix_tokens: 0,
                unrounded_single_chunk: false,
            },
        )
        .unwrap();
        assert_eq!(first[0].token_end(), Some(8));
        assert!(!first[0].sample);

        let suffix = schedule_ready_prefix(
            &[prefill(10, 8)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(32).unwrap(),
                checkpoint_alignment: NonZeroU32::new(4),
                replay_suffix_tokens: 0,
                unrounded_single_chunk: false,
            },
        )
        .unwrap();
        assert_eq!(suffix[0].token_end(), Some(10));
        assert!(suffix[0].sample);

        let exact = schedule_ready_prefix(
            &[prefill(8, 0)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(32).unwrap(),
                checkpoint_alignment: NonZeroU32::new(4),
                replay_suffix_tokens: 0,
                unrounded_single_chunk: false,
            },
        )
        .unwrap();
        assert_eq!(exact[0].token_end(), Some(4));
        assert!(!exact[0].sample);
    }

    #[test]
    fn a_finishing_row_after_a_previous_row_takes_the_whole_remainder() {
        // A FINISHING ROW THAT IS NOT THE FIRST ROW IS NOT ROUNDED DOWN: 16 tokens in 8-token chunks is
        // [8, 8], not [8, 4, 4] (the ragged <=alignment tail is a row of its own at ~1.1 s on a CP4 build).
        let config = PlanningConfig {
            max_batch_tokens: None,
            prefill_chunk_size: NonZeroU32::new(8).unwrap(),
            checkpoint_alignment: NonZeroU32::new(4),
            replay_suffix_tokens: 0,
                unrounded_single_chunk: false,
        };
        let first = schedule_ready_prefix(&[prefill(16, 0)], config).unwrap();
        assert_eq!(first[0].token_end(), Some(8));
        assert!(!first[0].sample);
        let second = schedule_ready_prefix(&[prefill(16, 8)], config).unwrap();
        assert_eq!(second[0].token_end(), Some(16));
        assert!(second[0].sample);
        // and a remainder smaller than a chunk is one row too: 20 -> [8, 8, 4]
        let third = schedule_ready_prefix(&[prefill(20, 16)], config).unwrap();
        assert_eq!(third[0].token_end(), Some(20));
        assert!(third[0].sample);
    }

    #[test]
    fn replay_prefill_stops_at_the_last_checkpoint_a_hit_may_restore() {
        let config = PlanningConfig {
            max_batch_tokens: None,
            prefill_chunk_size: NonZeroU32::new(2048).unwrap(),
            checkpoint_alignment: NonZeroU32::new(256),
            replay_suffix_tokens: 256,
                unrounded_single_chunk: false,
        };
        // A hit on 1051 tokens ends at or before 795: the chunk stops at 768, not 1024. (One chunk, so the
        // first-row checkpoint is kept -- see `a_finishing_row_after_a_previous_row_takes_the_whole_remainder`.)
        let first = schedule_ready_prefix(&[prefill(1051, 0)], config).unwrap();
        assert_eq!(first[0].token_end(), Some(768));
        assert!(!first[0].sample);
        let suffix = schedule_ready_prefix(&[prefill(1051, 768)], config).unwrap();
        assert_eq!(suffix[0].token_end(), Some(1051));
        assert!(suffix[0].sample);
        // An intermediate chunk that passes the restorable end stops there too.
        let budget = PlanningConfig {
            prefill_chunk_size: NonZeroU32::new(512).unwrap(),
            ..config
        };
        let middle = schedule_ready_prefix(&[prefill(1051, 512)], budget).unwrap();
        assert_eq!(middle[0].token_end(), Some(768));
        // A prompt no longer than the suffix has no restorable checkpoint.
        let short = schedule_ready_prefix(&[prefill(300, 0)], config).unwrap();
        assert_eq!(short[0].token_end(), Some(300));
    }

    #[test]
    fn checkpoint_rounding_never_splits_an_atomic_prefill_span() {
        let mut request = prefill(284, 0);
        request.atomic_prefill_spans = vec![(14, 280)];
        let wide = PlanningConfig {
            max_batch_tokens: NonZeroU32::new(4096),
            prefill_chunk_size: NonZeroU32::new(4096).unwrap(),
            checkpoint_alignment: NonZeroU32::new(64),
            replay_suffix_tokens: 0,
                unrounded_single_chunk: false,
        };
        // one chunk: the checkpoint rounds the row to 256, which is INSIDE the span, so the span moves the
        // row's end to the span's own end (280) -- never to the alignment boundary
        let first = schedule_ready_prefix(&[request.clone()], wide).unwrap();
        assert_eq!(first[0].tokens.start, 0);
        assert_eq!(first[0].token_end(), Some(280));
        assert!(!first[0].sample);
        // a chunk that would end INSIDE the span stops BEFORE it: the row ends at 14, never at 192
        let narrow = PlanningConfig {
            prefill_chunk_size: NonZeroU32::new(200).unwrap(),
            ..wide
        };
        let before = schedule_ready_prefix(&[request], narrow).unwrap();
        assert_eq!(before[0].tokens.start, 0);
        assert_eq!(before[0].token_end(), Some(14));
        assert!(!before[0].sample);
    }

    #[test]
    fn replay_prefill_does_not_sample_an_already_generated_token() {
        let steps = schedule_ready_prefix(
            &[RequestProgress {
                phase: Phase::Prefill,
                prefill_length: 6,
                logical_context: 0,
                sample_at_prefill_end: false,
                atomic_prefill_spans: Vec::new(),
            }],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(8).unwrap(),
                checkpoint_alignment: None,
                replay_suffix_tokens: 0,
                unrounded_single_chunk: false,
            },
        )
        .unwrap();
        assert_eq!(steps[0].token_end(), Some(6));
        assert!(!steps[0].sample);
    }

    #[test]
    fn phases_must_be_homogeneous() {
        let decode = RequestProgress {
            phase: Phase::Decode,
            prefill_length: 4,
            logical_context: 4,
            sample_at_prefill_end: false,
            atomic_prefill_spans: Vec::new(),
        };
        assert_eq!(
            schedule_ready_prefix(
                &[prefill(4, 0), decode],
                PlanningConfig {
                    max_batch_tokens: None,
                    prefill_chunk_size: NonZeroU32::new(4).unwrap(),
                    checkpoint_alignment: None,
                    replay_suffix_tokens: 0,
                unrounded_single_chunk: false,
                },
            ),
            Err(PlanningError::MixedPhases)
        );
    }

    #[test]
    fn a_single_chunk_prompt_is_not_rounded_when_the_round_rule_asks() {
        // `unrounded_single_chunk` (the CP4 runner's setting): a prompt that fits ONE chunk keeps its whole
        // length as the row. 2048 at the CP4 geometry (chunk 4096, alignment 256, replay suffix 256) is ONE
        // padded round instead of [1792, 256]; 4096 is one full round instead of [3840, 256].  A prompt that
        // spans more than one chunk keeps the rounding on its first chunks (the flag only drops the
        // single-chunk arm).
        let round = PlanningConfig {
            max_batch_tokens: None,
            prefill_chunk_size: NonZeroU32::new(4096).unwrap(),
            checkpoint_alignment: NonZeroU32::new(256),
            replay_suffix_tokens: 256,
            unrounded_single_chunk: true,
        };
        for (len, want) in [(2048, 2048), (2049, 2049), (4096, 4096), (1536, 1536)] {
            let first = schedule_ready_prefix(&[prefill(len, 0)], round).unwrap();
            assert_eq!(first[0].token_end(), Some(want), "L={len}");
            assert!(first[0].sample, "L={len}: a single row samples at the prompt end");
        }
        // multi-chunk prompts are unchanged: 8192 is [4096, 4096] and 14336's first row is 4096
        let first = schedule_ready_prefix(&[prefill(8192, 0)], round).unwrap();
        assert_eq!(first[0].token_end(), Some(4096));
        assert!(!first[0].sample);
        let second = schedule_ready_prefix(&[prefill(8192, 4096)], round).unwrap();
        assert_eq!(second[0].token_end(), Some(8192));
        assert!(second[0].sample);
        // the default (ordinary path) keeps the single-chunk rounding
        let ordinary = PlanningConfig {
            unrounded_single_chunk: false,
            ..round
        };
        let first = schedule_ready_prefix(&[prefill(2048, 0)], ordinary).unwrap();
        assert_eq!(first[0].token_end(), Some(1792));
        assert!(!first[0].sample);
    }
}
