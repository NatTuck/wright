//! The prefill row split a CP4 prompt actually takes, and what it costs in round padding.
//!
//! CP4's rate is a SAWTOOTH: a round is always `4 * Tp` tokens, so a row that does not fill one pays for the
//! padding. Whether that is a live cost depends entirely on how `schedule_ready_prefix` splits a prompt that
//! is not a whole number of rounds, and the answer is not obvious from the code -- the checkpoint rounding
//! interacts with the chunk size. So this file MEASURES it and pins it, rather than asserting what the
//! chunker "should" do.
//!
//! The measured answer, at the CP4 geometry (chunk 4096, alignment 256, replay 256): the chunker does NOT
//! prefer even splits. It emits full chunks and then a ragged tail rounded down to the checkpoint, e.g.
//! 14,336 -> [4096, 4096, 4096, 1792, 256]. That is 14,336 real tokens in 5 rounds = 20,480 round-token
//! slots, i.e. 42.9% overhead at that length. So the sawtooth is NOT handled, and
//! chunker alignment is a real optimisation -- a bigger one than `CP4_MIN_TOKENS` for lengths that do not
//! divide the round. `cp4.CP4_MIN_TOKENS`'s note records this.
//!
//! The tail is 256 (or 256 + r) whenever the prefix cache is on, because the checkpoint rounding stops at
//! `prefill_length - replay_suffix_tokens`; it is never below `MIN_ROUND_TOKENS` (the 176-row window ring).
//! It IS below `cp4.CP4_MIN_ROUND_TOKENS` (2,560), the POLICY floor on a round's row, so that tail is an
//! allowed tail: the ordinary path serves it (~0.1 s) rather than a padded 4,096-token round (~1.6 s, and the
//! tail is the prompt's end so it is the row that samples). With the prefix cache OFF there is no alignment
//! and no replay suffix, so a tail is the raw remainder and can be below the ring as well.
//!
//! The split itself is the CHUNKER's and these tests pin it; which arm serves each row is `cp4.plan_route`'s
//! (a row is a round when its end is above `CP4_MIN_TOKENS` and its length is at least
//! `CP4_MIN_ROUND_TOKENS`). At this geometry that makes rows 1792 and 256 of the 14,336 split ordinary.

use std::num::NonZeroU32;

use resin_core::{Phase, PlanningConfig, RequestProgress, schedule_ready_prefix};

/// The rows `len` tokens split into, driven to completion one request at a time as the Engine does.
fn split(len: u32, chunk: u32, alignment: Option<u32>) -> Vec<u32> {
    let config = PlanningConfig {
        max_batch_tokens: None,
        prefill_chunk_size: NonZeroU32::new(chunk).unwrap(),
        checkpoint_alignment: alignment.and_then(NonZeroU32::new),
        replay_suffix_tokens: if alignment.is_some() { 256 } else { 0 },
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
fn the_cp4_split_is_full_chunks_then_a_ragged_tail_not_even_rows() {
    // the measured split, at the CP4 geometry the deployment uses
    for (len, want) in [
        (4096u32, vec![3840, 256]),
        (4100, vec![3840, 260]),
        (8192, vec![4096, 3840, 256]),
        (8193, vec![4096, 3840, 257]),
        (12288, vec![4096, 4096, 3840, 256]),
        (14336, vec![4096, 4096, 4096, 1792, 256]),
        (16384, vec![4096, 4096, 4096, 3840, 256]),
        (
            32768,
            vec![4096, 4096, 4096, 4096, 4096, 4096, 4096, 3840, 256],
        ),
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
fn the_sawtooth_is_real_and_chunker_alignment_is_the_lever() {
    // 14,336 real tokens occupy 5 rounds = 20,480 slots: 42.9% overhead, and the last two rows are 1,792
    // and 256 real tokens in 4,096-token rounds. This is the number that says chunker alignment is worth
    // more than the threshold at lengths that do not divide the round.
    let rows = split(14_336, 4096, Some(256));
    assert_eq!(rows, [4096, 4096, 4096, 1792, 256]);
    let ratio = padding(&rows, 4096);
    assert!(
        ratio > 1.40,
        "the padding ratio moved to {ratio:.3}: the sawtooth changed and the note in cp4.CP4_MIN_TOKENS \
         (and any optimisation built on it) needs re-deriving"
    );
    // and it is the TAIL, not the full chunks: the first three rows are exact rounds
    assert!(rows[..3].iter().all(|&row| row == 4096));
}

#[test]
fn every_row_a_cp4_prompt_splits_into_clears_the_window_ring() {
    // GEOMETRICALLY every row clears the ring: with the prefix cache on, the checkpoint rounding stops the
    // last row at `prefill_length - replay_suffix_tokens` = 256 tokens of real work, and 256 >=
    // MIN_ROUND_TOKENS (176), so no row of an aligned split is a row CP4 cannot pad. (That 256-token tail is
    // still an allowed tail -- by the POLICY floor `CP4_MIN_ROUND_TOKENS` = 2,560, not by the ring.)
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
