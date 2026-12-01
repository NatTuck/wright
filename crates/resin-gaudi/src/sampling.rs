//! The host side of the device sampler, shared by every model: each row's sampler inputs
//! (`resin_models_gaudi/common/sampling.py`: `philox_uniform`, `row_params` with `plan_params`' semantics).

use std::fmt;

/// sampler inputs per row: temperature, top-p, top-k, uniform, mode, top logprobs, scored, (unused)
pub const PARAMS: usize = 8;
/// the longest top list the sampler returns
pub const TOP_MAX: usize = 64;
/// Philox offsets per position (`resin.backend.sampling.SAMPLING_OFFSET_STRIDE`)
pub const OFFSET_STRIDE: u64 = 32;

/// f64 uniform (r + 0.5) * 2^-32 of Philox4x32-10, key = seed, counter = (0, 0, offset).
pub fn philox_uniform(seed: u64, offset: u64) -> f64 {
    const MASK: u64 = 0xFFFF_FFFF;
    let (mut c0, mut c1, mut c2, mut c3) = (0u64, 0u64, offset & MASK, offset >> 32);
    let (mut k0, mut k1) = (seed & MASK, seed >> 32);
    for _ in 0..10 {
        let a = 0xD251_1F53u64 * c0;
        let b = 0xCD9E_8D57u64 * c2;
        (c0, c1, c2, c3) = ((b >> 32) ^ c1 ^ k0, b & MASK, (a >> 32) ^ c3 ^ k1, a & MASK);
        k0 = (k0 + 0x9E37_79B9) & MASK;
        k1 = (k1 + 0xBB67_AE85) & MASK;
    }
    (c0 as f64 + 0.5) * 2f64.powi(-32)
}

/// One row's sampling request (`resin` `SamplingParams` with its effective seed).
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub temperature: f64,
    pub top_p: f64,
    /// None: the whole vocabulary
    pub top_k: Option<u64>,
    pub seed: u64,
    /// the row samples (the plan's sampling mask)
    pub sample: bool,
    pub logprobs: bool,
    pub top_logprobs: u64,
}

/// A row's PARAMS sampler inputs (`row_params` with `plan_params`' semantics) at Philox offset `offset`.
pub fn row_params(sample: &Sample, vocab: u64, offset: u64) -> [f32; PARAMS] {
    let mut out = [0f32; PARAMS];
    let t = sample.temperature;
    out[0] = t as f32;
    out[1] = sample.top_p as f32;
    let k = sample.top_k.unwrap_or(vocab).min(vocab);
    out[2] = if k >= vocab { 0.0 } else { k as f32 };
    let mode = sample.sample && t > 0.0 && t.is_finite();
    if mode {
        out[3] = philox_uniform(sample.seed, offset) as f32;
    }
    out[4] = mode as u8 as f32;
    let scored = sample.sample && sample.logprobs;
    if scored {
        out[5] = sample.top_logprobs.min(vocab).min(TOP_MAX as u64) as f32;
        out[6] = 1.0;
    }
    out
}

/// The PARAMS of the `width` columns of a verify row whose first column is at position `start`: column j samples the
/// token at position start + 1 + j with that position's uniform (offset (start + 1 + j) x OFFSET_STRIDE), as a plain
/// decode step at position start + j does. So seeded output with drafts is the seeded output without drafts, and the
/// tokens a step emits are sampled with independent uniforms. With width 1 this is a plain decode row at `start`.
pub fn column_params(sample: &Sample, vocab: u64, start: i64, width: usize) -> Vec<[f32; PARAMS]> {
    (0..width as i64)
        .map(|j| {
            let position = u64::try_from(start + 1 + j).expect("positions are not negative");
            row_params(sample, vocab, position * OFFSET_STRIDE)
        })
        .collect()
}

/// One sampled token outside the vocabulary: which row, at what position, its value, and where it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BadToken {
    pub row: usize,
    pub position: i64,
    pub token: i64,
    pub source: &'static str,
    pub vocab: u64,
}

impl fmt::Display for BadToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "row {} at position {}: token {} is outside the vocabulary of {} tokens (from the {}); the \
             sampler's output is not a token the model can embed, so the request cannot continue",
            self.row, self.position, self.token, self.vocab, self.source
        )
    }
}

/// The boundary of a step's tokens: every token must be in `0 .. vocab` before it enters a plan, because the
/// embedding gather of the next step consumes it with no check (an out-of-vocabulary token there is a garbage
/// embedding row at best, and at worst `i32::MAX` reaching the Engram hash: the production failure, which took
/// the serving process down). `sources[c]` names where token `c` came from (for the report: a sample, a
/// drafter's token, a plan's), `rows[c]` the plan row it belongs to and `positions[c]` its position.
///
/// Returns the first bad token (the report) and every row with one (the requests to fail). A row's failure is
/// the request's, not the step's: the caller fails those requests and keeps serving the others.
pub fn outside_vocabulary(
    tokens: &[i64],
    sources: &[&'static str],
    rows: &[usize],
    positions: &[i64],
    vocab: u64,
) -> Option<(BadToken, Vec<usize>)> {
    let mut first = None;
    let mut bad = Vec::new();
    for ((&token, source), (&row, position)) in tokens
        .iter()
        .zip(sources.iter().copied())
        .zip(rows.iter().zip(positions.iter().copied()))
    {
        if (0..vocab as i64).contains(&token) {
            continue;
        }
        if first.is_none() {
            first = Some(BadToken {
                row,
                position,
                token,
                source,
                vocab,
            });
        }
        if !bad.contains(&row) {
            bad.push(row);
        }
    }
    first.map(|first| (first, bad))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_boundary_names_the_first_bad_token_and_every_bad_row() {
        let vocab = 129_280u64;
        // a decode step of three rows; row 1 sampled i32::MAX (the production failure's value)
        let tokens = [5i64, i64::from(i32::MAX), 70_000];
        let sources = ["sampled"; 3];
        let rows = [0, 1, 2];
        let positions = [122_140, 122_141, 122_142];
        let (first, bad) = outside_vocabulary(&tokens, &sources, &rows, &positions, vocab).unwrap();
        assert_eq!(first.row, 1);
        assert_eq!(first.position, 122_141);
        assert_eq!(first.token, i64::from(i32::MAX));
        assert_eq!(first.source, "sampled");
        assert_eq!(bad, [1]);
        let report = first.to_string();
        assert!(report.contains("row 1 at position 122141"), "{report}");
        assert!(report.contains("token 2147483647"), "{report}");
        assert!(report.contains("from the sampled"), "{report}");
        // the model's vocabulary, not the sampler's index space
        assert!(report.contains("129280"), "{report}");
    }

    #[test]
    fn the_boundary_reports_a_draft_as_a_draft() {
        let vocab = 1_000u64;
        let tokens = [7i64, 1_005];
        let sources = ["draft", "draft"];
        let rows = [2, 2];
        let positions = [10, 11];
        let (first, bad) = outside_vocabulary(&tokens, &sources, &rows, &positions, vocab).unwrap();
        assert_eq!(first.source, "draft");
        assert_eq!(first.position, 11);
        assert_eq!(bad, [2]);
    }

    #[test]
    fn every_token_in_the_vocabulary_crosses_the_boundary() {
        let vocab = 129_280u64;
        let tokens = [0i64, 1, 129_279];
        let sources = ["sampled"; 3];
        let rows = [0, 0, 0];
        let positions = [0, 1, 2];
        assert!(outside_vocabulary(&tokens, &sources, &rows, &positions, vocab).is_none());
        // and a negative token is outside it too
        let (first, _) = outside_vocabulary(&[-1i64], &["sampled"], &[0], &[0], vocab).unwrap();
        assert_eq!(first.token, -1);
    }

    #[test]
    fn a_bad_token_in_two_rows_fails_both() {
        let vocab = 10u64;
        let tokens = [3i64, 11, 12];
        let sources = ["sampled"; 3];
        let rows = [0, 1, 2];
        let positions = [0, 1, 2];
        let (first, bad) = outside_vocabulary(&tokens, &sources, &rows, &positions, vocab).unwrap();
        assert_eq!(first.row, 1);
        assert_eq!(bad, [1, 2]);
        // the same row twice is one request
        let tokens = [11i64, 12];
        let rows = [4, 4];
        let (_, bad) = outside_vocabulary(&tokens, &["draft", "draft"], &rows, &[0, 1], vocab).unwrap();
        assert_eq!(bad, [4]);
    }

    #[test]
    fn philox_matches_the_reference_values() {
        // common.sampling.philox_uniform of the same seeds and offsets
        assert_eq!(philox_uniform(1234, 160), 0.44745189289096743);
        assert_eq!(
            philox_uniform((1 << 40) + 7, (1 << 33) + 5),
            0.005502560990862548
        );
        assert_eq!(philox_uniform(0, 0), 0.3990464707603678);
    }

    #[test]
    fn a_verify_column_samples_as_the_plain_step_at_its_position() {
        let sample = Sample {
            temperature: 0.8,
            top_p: 0.95,
            top_k: Some(20),
            seed: 1234,
            sample: true,
            logprobs: false,
            top_logprobs: 0,
        };
        let columns = column_params(&sample, 1000, 100, 4);
        assert_eq!(columns.len(), 4);
        for (j, column) in columns.iter().enumerate() {
            // the plain decode step at position 100 + j: its uniform at offset (100 + j + 1) x 32
            assert_eq!(column, &column_params(&sample, 1000, 100 + j as i64, 1)[0]);
            assert_eq!(
                column,
                &row_params(&sample, 1000, (101 + j as u64) * OFFSET_STRIDE)
            );
        }
        // each emitted token has its own uniform
        let uniforms: Vec<f32> = columns.iter().map(|c| c[3]).collect();
        for a in 0..4 {
            for b in a + 1..4 {
                assert_ne!(uniforms[a], uniforms[b]);
            }
        }
        // greedy rows have no uniform
        let greedy = Sample {
            temperature: 0.0,
            ..sample
        };
        assert!(
            column_params(&greedy, 1000, 100, 4)
                .iter()
                .all(|c| c[3] == 0.0 && c[4] == 0.0)
        );
    }
}
