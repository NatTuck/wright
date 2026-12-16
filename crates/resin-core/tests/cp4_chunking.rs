//! The prefill row split a CP4 prompt actually takes, and what it costs in round padding.
//!
//! CP4's rate is a SAWTOOTH: a round is always `4 * Tp` tokens, so a row that does not fill one pays for the
//! padding. Whether that is a live cost depends entirely on how `schedule_ready_prefix` splits a prompt that
//! is not a whole number of rounds, and the answer is not obvious from the code -- the checkpoint rounding
//! interacts with the chunk size. So this file MEASURES it and pins it, rather than asserting what the
//! chunker "should" do.
//!
//! The measured answer, at the CP4 geometry (chunk 4096, alignment 256, replay 256): the chunker does NOT
//! prefer even splits, but a FINISHING ROW AFTER A PREVIOUS ROW no longer leaves a ragged tail: it is not
//! rounded down to a checkpoint, so the last row is the whole remainder -- 20,480 -> [4096 x 5] (one row per
//! round, no tail), 14,336 -> [4096, 4096, 4096, 2048], 200,000 -> [48 x 4096, 3392]. Before that rule
//! 14,336 was [4096, 4096, 4096, 1792, 256]: 14,336 real tokens in 5 rounds = 20,480 round-token slots,
//! 42.9% overhead, and the 256-token tail was a row of its own (an ordinary row at ~1.1 s of step wall, or a
//! padded round at ~1.6 s) for 1.25% of the tokens.
//!
//! A PROMPT THAT FITS ONE CHUNK KEEPS THE ROUNDING (the `logical_context == 0` arm of `planning.rs`'s
//! condition): its rounded row end is the only checkpoint a repeat can hit, so 4,096 is still [3840, 256] and
//! 8,192 is [4096, 4096].
//!
//! A remainder below `cp4.CP4_MIN_ROUND_TOKENS` (2,048) is an allowed tail -- the ordinary path serves it
//! rather than a padded 4,096-token round. With the prefix cache OFF there is no alignment, so a tail is the
//! raw remainder and can be below the window ring as well.
//!
//! THE CP4 RUNNER SETS `unrounded_single_chunk` (a PlanningConfig field), which drops the single-chunk
//! rounding: a prompt that fits one chunk keeps its whole length, so a 2,048-token prompt is ONE padded
//! round (the policy threshold admits it) instead of [1792, 256]. The ordinary path keeps the rounding.
//!
//! The split itself is the CHUNKER's and these tests pin it; which arm serves each row is `cp4.plan_route`'s
//! (a row is a round when its prompt is at least `CP4_MIN_TOKENS` long and its length is at least
//! `CP4_MIN_ROUND_TOKENS`). At this geometry (both 2,048) the 2048-token row of the 14,336 split is a
//! padded round.

use std::num::NonZeroU32;

use resin_core::{Phase, PlanningConfig, RequestProgress, schedule_ready_prefix};

/// The rows `len` tokens split into, driven to completion one request at a time as the Engine does.
fn split(len: u32, chunk: u32, alignment: Option<u32>) -> Vec<u32> {
    split_with(len, chunk, alignment, false)
}

/// The CP4 runner's split: `unrounded_single_chunk` drops the single-chunk checkpoint rounding.
fn split_round(len: u32, chunk: u32, alignment: Option<u32>) -> Vec<u32> {
    split_with(len, chunk, alignment, true)
}

fn split_with(len: u32, chunk: u32, alignment: Option<u32>, unrounded_single_chunk: bool) -> Vec<u32> {
    let config = PlanningConfig {
        max_batch_tokens: None,
        prefill_chunk_size: NonZeroU32::new(chunk).unwrap(),
        checkpoint_alignment: alignment.and_then(NonZeroU32::new),
        replay_suffix_tokens: if alignment.is_some() { 256 } else { 0 },
        unrounded_single_chunk,
    };
    let mut cursor = 0u32;
    let mut rows = Vec::new();
    while cursor < len {
        let steps = schedule_ready_prefix(
            &[RequestProgress {
                phase: Phase::Prefill,
                prefill_length: len,
                logical_context: cursor,
                sample_at_prefill_end: true,
                atomic_prefill_spans: Vec::new(),
            }],
            config,
        )
        .unwrap();
        let count = steps[0].tokens.count.get();
        assert!(
            count > 0,
            "the chunker made no progress at {cursor} of {len}"
        );
        rows.push(count);
        cursor += count;
    }
    rows
}

/// The round-token slots a split spends, as a fraction of the real tokens: 1.0 is a perfect fit.
fn padding(split: &[u32], round: u32) -> f64 {
    let real: u32 = split.iter().sum();
    let slots: u32 = split.iter().map(|row| row.div_ceil(round) * round).sum();
    slots as f64 / real as f64
}

#[test]
fn the_cp4_split_is_full_chunks_then_the_remainder_not_even_rows() {
    // the measured split, at the CP4 geometry the deployment uses: full chunks, then the whole remainder in
    // ONE row (the ragged <=256-token tail is merged into the row that can carry it)
    for (len, want) in [
        (4096, vec![3840, 256]),
        (4100, vec![3840, 260]),
        (8192, vec![4096, 4096]),
        (8193, vec![4096, 3840, 257]),
        (12288, vec![4096, 4096, 4096]),
        (14336, vec![4096, 4096, 4096, 2048]),
        (16384, vec![4096, 4096, 4096, 4096]),
        (20000, vec![4096, 4096, 4096, 4096, 3616]),
        (20480, vec![4096, 4096, 4096, 4096, 4096]),
        (200000, {
            let mut v = vec![4096u32; 48];
            v.push(3392);
            v
        }),
        (32768, vec![4096; 8]),
    ] {
        assert_eq!(split(len, 4096, Some(256)), want, "L={len}");
        assert_eq!(
            want.iter().sum::<u32>(),
            len,
            "the split must cover the prompt"
        );
    }
}

#[test]
fn the_tail_is_merged_so_the_padding_is_one_partial_row_not_a_round_plus_a_tail() {
    // 14,336 real tokens: three full chunks and a 2,048-token remainder. As round slots that is 4 x 4,096 =
    // 16,384 for 14,336 real (1.143), and the 2,048 row is a padded round at the current policy floor
    // (`cp4.CP4_MIN_ROUND_TOKENS` = 2,048; a padded round at depth ~0.78 s against the ordinary 2048 row
    // ~1.0 s). Before the merge it was [4096, 4096, 4096, 1792, 256] = 5 rounds = 20,480 slots (1.429),
    // with the 256-token tail as a row of its own.
    let rows = split(14_336, 4096, Some(256));
    assert_eq!(rows, [4096, 4096, 4096, 2048]);
    let ratio = padding(&rows, 4096);
    assert!(
        ratio < 1.20,
        "the padding ratio moved to {ratio:.3}: the split changed and the note in cp4.CP4_MIN_TOKENS \
         (and any optimisation built on it) needs re-deriving"
    );
    assert!(rows[..3].iter().all(|&row| row == 4096));
    // a prompt that divides the chunk has no tail once it spans more than one chunk
    for len in [8192u32, 20480, 32768] {
        assert!(split(len, 4096, Some(256)).iter().all(|&row| row == 4096), "L={len}");
    }
    // ... while a prompt that fits ONE chunk keeps its rounded checkpoint (a repeat's only hit)
    assert_eq!(split(4096, 4096, Some(256)), [3840, 256]);
}

#[test]
fn every_row_a_cp4_prompt_splits_into_clears_the_window_ring() {
    // GEOMETRICALLY every row clears the ring: the ragged tail is merged, so the last row of an aligned
    // split is the remainder (>= 257 for a length that does not divide the chunk) and 8193's 257 >=
    // MIN_ROUND_TOKENS (176). A remainder below `CP4_MIN_ROUND_TOKENS` (2,048) is still an allowed tail --
    // by the POLICY floor, not by the ring.
    for len in [8193u32, 12288, 14336, 32768] {
        for row in split(len, 4096, Some(256)) {
            assert!(
                row >= 176,
                "L={len} has a {row}-token row, which is below the round's window ring"
            );
        }
    }
    // without the cache there is no alignment and no replay suffix, so the tail is the raw remainder -- and
    // a 4,100-token prompt leaves a 4-token tail, which is exactly CP4's allowed-tail case
    assert_eq!(split(4100, 4096, None), [4096, 4]);
    assert_eq!(split(4096, 4096, None), [4096]);
}

#[test]
fn the_cp4_runner_takes_a_one_chunk_prompt_as_one_row() {
    // `unrounded_single_chunk` (the CP4 runner's setting): a prompt that fits ONE chunk keeps its whole
    // length, so a 2,048-token prompt is ONE padded round instead of [1792, 256] (a padded round plus a
    // 256-token ordinary tail row). A prompt longer than one chunk keeps the rounding on its first chunks.
    for (len, want) in [
        (2048, vec![2048]),
        (2049, vec![2049]),
        (4096, vec![4096]),
        (4097, vec![3840, 257]),
        (8192, vec![4096, 4096]),
        (14336, vec![4096, 4096, 4096, 2048]),
        (20480, vec![4096, 4096, 4096, 4096, 4096]),
    ] {
        assert_eq!(split_round(len, 4096, Some(256)), want, "L={len}");
    }
    // the ordinary path keeps the single-chunk rounding: the same prompts round their one-chunk row down
    assert_eq!(split(2048, 4096, Some(256)), [1792, 256]);
    assert_eq!(split(4096, 4096, Some(256)), [3840, 256]);
}
