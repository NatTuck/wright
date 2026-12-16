//! The native step executor of DeepSeek-V4.1 on Gaudi (cargo feature `gaudi`).
//!
//! Python builds the model at startup: it loads the weights, compiles the recipes and builds, per step shape,
//! the step program (`DeepSeekV41Gaudi._step_program`: embedding, layers, injection, head) and an
//! I/O program (`deepseek_v41.native`: the table image's upload, the device tokens' copy, the sampler, the
//! outputs' download). Each step then runs here without Python: the tables go into
//! a pinned host copy of the table image (`resin_gaudi::ds41`), one copy uploads them, the programs make the
//! launches, and the samples come back through pinned staging buffers behind events. The runner hands the Engine
//! this executor's `forward`, `enqueue` and `release`.
//!
//! Steps: prefill chunks (each row's in order, every layer over every column, prompt logprobs scored on the
//! host), plain decode steps (synchronous, or enqueued: a continuation reads its tokens from the previous step's
//! samples on the device) and DSpark steps (drafts, then a verify step; acceptance on the host). Each step
//! records its committed tokens in the Engram context (`Ds41Context`), which the next steps' tables read. With a
//! rank group, rank 0 sends each runner call to the other ranks (`gaudi_ranks::serve`).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use numpy::{PyArray2, PyArrayMethods, PyReadwriteArray1};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use resin_gaudi::draft_choice::{DraftChoice, Kind, Mode, Pending, StepCosts};
use resin_gaudi::sampling::{self, PARAMS, TOP_MAX as TOP};
use resin_gaudi::{ds41, speculative, step};

use crate::cache::CacheLayout;
use crate::gaudi::{
    Ds41Context, Ds41Fill, GaudiGlue, GaudiProgram, SectionArg, engram_host_guards, engram_host_slices,
    item, section_of,
};
use crate::gaudi_exec::{
    Images, Pinned, ScoreRequest, Scored, Timings, bounded_wait, check_paged_plan, post_accept,
    prompt_columns, score_columns, score_position, score_requests, since,
};
use crate::gaudi_gate::CardGate;
use crate::gaudi_ranks::{
    GaudiRanks, OP_CLOSE, OP_ENQUEUE, OP_FORWARD, OP_RELEASE, Ranked, Replay,
};
use crate::output::ForwardOutput;
use crate::{BatchPhase, BatchPlan};

/// A plan error the engine can contain: the runner refused these rows (and no row's persistent
/// state changed), so the engine fails exactly those requests and keeps serving the rest.
fn failed_rows(message: String, rows: Vec<usize>) -> PyErr {
    let error = PyValueError::new_err(message);
    Python::attach(|py| {
        let _ = error.value(py).setattr("_resin_failed_rows", rows);
    });
    error
}

// the registers of a step's programs: the step program's (`model._R_*`), then the I/O program's
const R_SPARSE: usize = 0;
const R_CAND: usize = 1;
const R_IXC: usize = 2;
// the prefilter choice per ratio (was the dead radix flag: nothing ever wrote it, and the step program never
// read it -- the candidate-pruned selection takes it, `Counts::pfsel`)
const R_PFSEL: [usize; 2] = [3, 4];
const R_IX: [usize; 2] = [5, 6];
const R_COLUMN: usize = 7;
/// 1 when this step's prompt carries an image span: the step program's embed section selects the
/// splicing graph on it, so a text step launches exactly what it launched before. 20 is a new slot:
/// 0..19 were all taken (13 is `R_BYTES`, the table image's size).
const R_MEDIA: usize = 20;
const R_DENSE: [usize; 2] = [8, 9];
const R_PF: [usize; 2] = [10, 11];
/// which host copy of the table image the upload reads (0 or 1)
pub(crate) const R_IMAGE: usize = 12;
/// bytes of the table image to upload
pub(crate) const R_BYTES: usize = 13;
/// which staging set the samples go to (0 or 1)
pub(crate) const R_STAGE: usize = 14;
/// bytes of the previous step's sampled tokens that a continuation copies into its tokens
pub(crate) const R_TOKBYTES: usize = 15;
/// prompt logprobs: the first scored column of a download, and its bytes per rank
pub(crate) const R_SCORE_COL: usize = 18;
pub(crate) const R_SCORE_BYTES: usize = 19;
/// prompt logprobs: the scored run's elements per rank (the compact gather's count)
pub(crate) const R_SCORE_ELEMS: usize = 20;
pub(crate) const REGISTERS: usize = 22;
/// The CP4 round program's own register file: the round's per-round values (arena window rows, owner column,
/// visible index groups, history block rows, ...) are marked as operands and written here before `cp4_pass`,
/// so the round's program is built once per geometry/rank rather than once per round.
pub(crate) const CP4_REGISTERS: usize = 64;

/// The I/O program's sections.
const IO_SECTIONS: [&str; 11] = [
    "upload",
    "tokens",
    "sample",
    "sample_last",
    "out",
    "draft_out",
    "sample_at",
    "scores",
    "gather_scores",
    "upload_pre",
    "upload_eg",
];
const IO_UPLOAD: usize = 0;
/// a decode continuation with the host Engram: the image's position-only tables (`_Tables.host_written_pre`),
/// before the feeding step's samples are read, then the step's head; and the token tables (`_Tables.late`:
/// `tok` and the gathered `eg.{layer}` rows) after them, on the same stream and so ordered before the first
/// layer that reads them
const IO_UPLOAD_PRE: usize = 9;
const IO_UPLOAD_EG: usize = 10;
const IO_TOKENS: usize = 1;
const IO_SAMPLE: usize = 2;
const IO_SAMPLE_LAST: usize = 3;
const IO_OUT: usize = 4;
/// a draft shape's drafts (`R_TOKBYTES` bytes of them) to the pinned drafts buffer, then the draft event
const IO_DRAFT_OUT: usize = 5;
/// a prefill chunk's sampler over its column `last` of every column's logits (a head of every column)
const IO_SAMPLE_AT: usize = 6;
/// prompt logprobs: `R_SCORE_BYTES` of each rank's logits from column `R_SCORE_COL` to the pinned score buffer,
/// then the score event
const IO_SCORES: usize = 7;
/// prompt logprobs: gather the current run of scored columns from the full head scratch into the compact
/// rank-major logits buffer (a copy when one rank)
const IO_GATHER_SCORES: usize = 8;

/// (pinned staging sets, stride, first event slot, (tok, lp, top_idx, top_lp, bytes) offsets)
type StagingArgs<'py> = (
    PyReadwriteArray1<'py, u8>,
    usize,
    i32,
    (usize, usize, usize, usize, usize),
);

/// One step shape's programs and their sections.
struct Shaped {
    step: Arc<step::Program>,
    io: Arc<step::Program>,
    io_sections: [Option<usize>; IO_SECTIONS.len()],
}

/// Prompt logprobs: the pinned buffer the scored columns' logits come back to (each rank's part `stride` bytes
/// apart, `columns` columns of `vocab` logits), and its event.
struct ScoreSide {
    host: Pinned,
    stride: usize,
    columns: usize,
    vocab: usize,
    ranks: usize,
    event: i32,
}

/// DSpark: the draft programs (by draft step bucket), the pinned buffer the drafts come back to, its event, the
/// block's settings and the acceptance counters.
struct DraftSide {
    programs: HashMap<usize, Arc<step::Program>>,
    host: Pinned,
    event: i32,
    settings: ds41::Draft,
    stats: speculative::Stats,
}

/// The cache geometry of the rows' block addresses (`CacheGeometry`).
#[derive(Clone, Copy)]
struct Geometry {
    slab_rows: i64,
    window_block_rows: i64,
    history_block_rows: i64,
    window_per_slab: i64,
}

/// The sampler's outputs in a staging set: byte offsets of the tokens, logprobs, top ids and top logprobs.
#[derive(Clone, Copy)]
struct Sampled {
    tok: usize,
    lp: usize,
    top_idx: usize,
    top_lp: usize,
}

/// A step's rows, flat (`ds41::Rows` borrows them).
#[derive(Default)]
struct StepRows {
    column: Vec<i64>,
    pos0: Vec<i64>,
    real: Vec<i64>,
    window_first: Vec<i64>,
    window_indptr: Vec<i64>,
    window: Vec<i64>,
    window_ids: Vec<i64>,
    history_indptr: Vec<i64>,
    history: Vec<i64>,
    before_indptr: Vec<i64>,
    before: Vec<i64>,
}

impl StepRows {
    fn new() -> Self {
        Self {
            window_indptr: vec![0],
            history_indptr: vec![0],
            before_indptr: vec![0],
            ..Self::default()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        column: i64,
        pos0: i64,
        real: i64,
        first: i64,
        window: &[i64],
        ids: &[i64],
        history: &[i64],
        before: &[i64],
    ) {
        self.column.push(column);
        self.pos0.push(pos0);
        self.real.push(real);
        self.window_first.push(first);
        self.window.extend_from_slice(window);
        self.window_ids.extend_from_slice(ids);
        self.window_indptr.push(self.window.len() as i64);
        self.history.extend_from_slice(history);
        self.history_indptr.push(self.history.len() as i64);
        self.before.extend_from_slice(before);
        self.before_indptr.push(self.before.len() as i64);
    }

    fn view(&self) -> ds41::Rows<'_> {
        ds41::Rows {
            column: &self.column,
            pos0: &self.pos0,
            real: &self.real,
            window_first: &self.window_first,
            window_indptr: &self.window_indptr,
            window: &self.window,
            window_ids: &self.window_ids,
            history_indptr: &self.history_indptr,
            history: &self.history,
            before_indptr: &self.before_indptr,
            before: &self.before,
        }
    }
}

/// One row's cache blocks from the plan: WINDOW rows and ids (from logical block `first`), HISTORY rows.
struct Blocks {
    first: i64,
    window: Vec<i64>,
    ids: Vec<i64>,
    history: Vec<i64>,
}

/// A decode pass between its halves (`decode_head`): the host copy, the bucket, the rows and their tables,
/// for `tail` to submit once the tokens are known.
struct SplitDecode {
    k: usize,
    t: usize,
    n: usize,
    /// the first Engram layer when the head was submitted (`decode_head`'s `split`), None otherwise
    split: Option<usize>,
    rows: StepRows,
}

impl SplitDecode {
    /// The second half of a decode pass (`decode_head`): with host `tokens`, their tables into copy `k`
    /// (`fill_tokens_into`) and the rest of the step -- `[upload_eg]`, layers `first_eg ..`, inject, head --
    /// then `after` (the sampler and its outputs for an enqueued step; nothing for a synchronous one), and
    /// the tokens recorded in the context. With `split` None (no head submitted) the whole pass runs here
    /// as one program, `upload` and `IO_TOKENS` included, exactly as `decode_pass` did.
    #[allow(clippy::too_many_arguments)]
    fn tail(
        self,
        this: &mut Ds41Executor,
        py: Python<'_>,
        plan: &BatchPlan,
        tokens: Option<&[i64]>,
        after: &[(Arc<step::Program>, usize)],
    ) -> PyResult<()> {
        let split = self.split;
        let (k, t, n) = (self.k, self.t, self.n);
        let device = usize::from(tokens.is_none() && split.is_none()) * n;
        let (sections, upload) = match split {
            // the head is already on the stream: the rest of the layers, from the first Engram layer
            Some(first_eg) => {
                this.fill_tokens_into(py, k, (t, false), &self.rows, n, tokens.expect("checked by the caller"), None)?;
                (this.sections(first_eg, this.n_layers, Some(None), false), IO_UPLOAD_EG)
            }
            None => (this.sections(0, this.n_layers, Some(None), false), IO_UPLOAD),
        };
        let (step_program, nbytes) = {
            let shaped = &this.shapes[&(t, false)];
            (Arc::clone(&shaped.step), this.tables[&(t, false)].nbytes)
        };
        this.registers[R_IMAGE] = k as u64;
        this.registers[R_BYTES] = nbytes as u64;
        this.registers[R_TOKBYTES] = 4 * device as u64;
        let mut steps = vec![this.io((t, false), upload)?];
        if device > 0 {
            steps.push(this.io((t, false), IO_TOKENS)?);
        }
        steps.extend(sections.iter().map(|&s| (Arc::clone(&step_program), s)));
        steps.extend(after.iter().map(|(p, s)| (Arc::clone(p), *s)));
        this.image.used[k] = true;
        this.submit(py, &steps, if split.is_some() { "decode_tail" } else { "decode" })?;
        if let Some(tokens) = tokens {
            for r in 0..n {
                this.seen(py, plan.sequence_ids[r], self.rows.pos0[r], &tokens[r..r + 1])?;
            }
        }
        Ok(())
    }
}

/// A step's outputs read from a staging set: per column its token, logprob and top list.
struct Outputs {
    tokens: Vec<i32>,
    lp: Vec<f32>,
    top_ids: Vec<i32>,
    top_lp: Vec<f32>,
}

impl Outputs {
    fn empty() -> Self {
        Self {
            tokens: Vec::new(),
            lp: Vec::new(),
            top_ids: Vec::new(),
            top_lp: Vec::new(),
        }
    }

    fn extend(&mut self, other: Outputs) {
        self.tokens.extend(other.tokens);
        self.lp.extend(other.lp);
        self.top_ids.extend(other.top_ids);
        self.top_lp.extend(other.top_lp);
    }
}

/// A cross-chunk Engram prefetch in flight (or ready): a background worker gathers the next prefill
/// chunk's `eg_emb` into the executor's ring buffer while the current chunk's device submit blocks.
/// The key (pos0, n, t) plus the exact `before`/`tokens` it gathered let the consuming fill verify the
/// bytes are the ones it would have gathered itself, then copy them in and skip its own gather.
struct EgPrefetch {
    pos0: i64,
    n: usize,
    t: usize,
    before: Vec<i64>,
    tokens: Vec<i64>,
    handle: Option<std::thread::JoinHandle<Result<(), String>>>,
}

/// The next prefill chunk a prefetch should gather: its position, real token count and bucket, plus the
/// newest tokens before it and its own tokens (all the Engram hash reads).
struct PrefetchSpec {
    pos0: i64,
    n: usize,
    t: usize,
    before: Vec<i64>,
    tokens: Vec<i64>,
}

/// The next prefill chunk's position-only tables (zero, meta, rope), written ahead into the host copy
/// that chunk's fill will take (`fill_prep`), so its `fill` skips them. Keyed (sequence, pos0, n, t).
///
/// Not yet wired to a caller: `RESIN_DS41_PREP` scaffolding, landed inert so the `fill`/`fill_prep` split is
/// in place for the next prefill step. Upstream CI runs `clippy -D warnings`, so the dead code is allowed
/// here by name rather than left to fail the build; remove this attribute when `launch_prep` is called.
#[allow(dead_code)]
struct PrepFill {
    k: usize,
    sequence: u64,
    pos0: i64,
    n: usize,
    t: usize,
    handle: Option<std::thread::JoinHandle<Result<(), String>>>,
}

/// Greatest common divisor (the cache checkpoint alignment is the groups' block-token LCM).
fn gcd32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `RESIN_DS41_PF_DEBUG=1`: report every cross-chunk Engram prefetch launch and every consuming fill's
/// key check, so a prefetch that never fires names the field that failed.
fn pf_debug() -> bool {
    static DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var("RESIN_DS41_PF_DEBUG").is_ok_and(|v| v == "1"))
}

/// A verify step's rows, their anchors and the drafts each row verified (`Ds41Executor::last_verify`).
type LastVerify = (Vec<u64>, Vec<i64>, Vec<Vec<i64>>);

/// `RESIN_DS41_SECTION_DEBUG` is set: `submit` runs one section at a time and reads the layer's `x_ffn` residual
/// back after each (see `section_debug`). Off by default: the per-section sync changes step timing by design, so
/// the production path must not take it. Only consulted when the constructor was given a slot.
fn section_debug_on() -> bool {
    static DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var_os("RESIN_DS41_SECTION_DEBUG").is_some())
}

/// The address a section's launches of `recipe` bind `slot` to, or `None`: the LAST binding wins, as it does on
/// the stream (bindings stay on the recipe between launches, so a section may bind a slot more than once and the
/// last one is what the section leaves there). A dynamic binding is resolved only when it is a constant.
///
/// `recipe` is not decoration. Slots are numbered per RECIPE, so a section's other launches (attention, the index
/// graphs, the tiles) reuse the same small integers for entirely different tensors: matching on the slot alone
/// picks whichever launch comes last, and the address that comes back is another recipe's slot 3 - which is how
/// the first version of this read failed with `MMU Mapping for given address is missing` on a device address that
/// nothing had mapped.
fn slot_address(ops: &[step::Op], recipes: &[i32], slot: i32) -> Option<u64> {
    let mut found = None;
    for op in ops {
        if let step::Op::Launch(launch) = op {
            if !recipes.contains(&launch.recipe) {
                continue;
            }
            for (bound, address) in launch.slots.iter().zip(launch.addresses.iter()) {
                if *bound == slot {
                    found = Some(*address);
                }
            }
            for (bound, operand) in launch.dynamic.iter() {
                if *bound == slot {
                    found = match operand {
                        step::Operand::Const(value) => Some(*value),
                        step::Operand::Scaled { .. } => None,
                    };
                }
            }
        }
    }
    found
}

/// Whether a section launches `recipe` at all: a section that does not is another graph's (a decode shape's ffn,
/// a draft step's) and this read has nothing to say about it.
fn launches(ops: &[step::Op], recipes: &[i32]) -> bool {
    ops.iter()
        .any(|op| matches!(op, step::Op::Launch(launch) if recipes.contains(&launch.recipe)))
}

/// Run `steps` one section at a time, and after every `layer N` section read back that section's `x_ffn` residual
/// (`slot`, a `(4, hidden)` f32 column) and print its four streams' norms. The first layer whose norms jump or go
/// non-finite is the locus: every layer before it saw sane input, so the fault is in that layer's own graphs, not
/// in the prompt's magnitude. A section that binds no such slot says so instead of reusing a stale address.
fn section_debug(
    glue: &resin_gaudi::glue::Glue,
    steps: &[(&step::Program, usize)],
    registers: &[u64],
    stream: &mut step::CardStream<'_>,
    recipes: &[i32],
    addresses: &[u64],
    bytes: usize,
    column: usize,
    parts: &[(String, u64, u64, usize)],
) -> Result<usize, step::RunError> {
    let mut floats = vec![0f32; bytes / 4];
    let hidden = floats.len() / 4;
    let mut issued = 0;
    for &(program, section) in steps {
        let one = [(program, section)];
        issued += step::run_sequence(&one, registers, stream).map_err(|mut error| {
            error.message = format!("{}: {}", program.sections()[section].name, error.message);
            error
        })?;
        let named = &program.sections()[section];
        if !named.name.starts_with("layer ") {
            continue;
        }
        if !launches(&named.ops, recipes) {
            continue;
        }
        // The address comes from the model's own per-layer `x_ffn` list, not from the section's bindings: the
        // binding search named the SAME address for all 40 layers, which no ping-pong buffer can be, so it was
        // reading another tensor that happens to share the slot number. This is the address the model itself
        // passes as the ffn graph's `X_out`.
        let Some(layer) = named.name["layer ".len()..].parse::<usize>().ok() else {
            println!("[sections] {}: not a layer name", named.name);
            continue;
        };
        let Some(&address) = addresses.get(layer) else {
            println!("[sections] {}: no address ({} layers known)", named.name, addresses.len());
            continue;
        };
        // The read is only meaningful once the section's work has landed, and the section's own events are the
        // step's, not ours: sync the context. A failed read is printed and skipped: an instrument must never be
        // the reason a run dies, and a wrong address has to look like a wrong address, not like the model's fault.
        if let Err(error) = glue.sync() {
            println!("[sections] {}: sync failed: {error}", named.name);
            continue;
        }
        if std::env::var_os("RESIN_DS41_SECTION_DEBUG_BIND").is_some() {
            println!(
                "[sections] {}: bound {:x?} vs model {address:#x}",
                named.name,
                slot_address(&named.ops, recipes, 3)
            );
        }
        // Through `rg_d2h`, not the stream's `rg_d2h_async`: the async copy needs a Synapse-mapped host buffer,
        // and a diagnostic's own `Vec` is not one (`MMU Mapping for given address is missing`). `rg_d2h` stages
        // the copy through the runtime's buffer and syncs it, which is how the Python dump reads the same address.
        // SAFETY: `address` is the model's own `x_ffn` for this layer, an allocation of the loaded runtime, and
        // the host buffer holds `bytes` of it.
        // `column` names the absolute position explicitly so runs are comparable; the retired replay harness
        // demonstrated how implicit column zero could denote different absolute tokens.
        let at = address + column as u64 * bytes as u64;
        let read = unsafe { glue.read_back(floats.as_mut_ptr() as u64, at, bytes as u64) };
        if let Err(error) = read {
            println!(
                "[sections] {}: read at {address:#x} failed: {error}",
                named.name
            );
            continue;
        }
        // THE FILE DUMP, because a comparison needs a TENSOR and not a summary. Without it this instrument
        // prints forty correct-looking lines with a monotone norm progression and a finite check on every
        // layer -- and none of it can be compared to anything. That is the trap: an instrument that prints a
        // summary where a comparison needs a tensor looks exactly like an instrument that worked.
        //
        // `RESIN_DS41_SECTION_DEBUG_DUMP=<dir>` writes each layer's full residual as raw little-endian f32
        // plus a manifest line, which is what an offline comparison (shape, dtype and axes in the manifest)
        // can read. The summary below is still printed: the two answer different questions, and a dump with no
        // summary loses the finite/monotone check that makes a silent corruption visible.
        if let Some(dir) = std::env::var_os("RESIN_DS41_SECTION_DEBUG_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            // CREATE THE DIRECTORY. The first boot of this instrument wrote nothing because the directory did
            // not exist and this code did not create it -- and the failure was printed per layer, forty times,
            // as `dump failed: No such file or directory`, which is the instrument working as designed: a
            // failed write has to look like a failed write rather than like the model's fault. The run also
            // still printed 324 section lines and a healthy norm progression, so without the loud message the
            // boot would have looked like a success.
            if let Err(error) = std::fs::create_dir_all(&dir) {
                println!("[sections] {}: dump dir {dir:?}: {error}", named.name);
            }
            let path = dir.join(format!("x_ffn_L{layer}.bin"));
            let mut raw = Vec::with_capacity(floats.len() * 4);
            for value in &floats {
                raw.extend_from_slice(&value.to_le_bytes());
            }
            match std::fs::write(&path, &raw) {
                Ok(()) => {
                    use std::io::Write as _;
                    if let Ok(mut manifest) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(dir.join("manifest.txt"))
                    {
                        // SHAPE WITH THE STREAM COUNT, not a flat length: the residual is stream-major
                        // (`floats[s * hidden + i]`), so `(4, 5120)` says what a comparison needs. A flat
                        // `(20480,)` tells a reader the layout but not the stream count, and a tool that falls
                        // back to comparing flat element sequences would then compare a 4-stream residual
                        // against `l_out [5120, 4, 64]` in the wrong order and produce a large delta that looks
                        // like a finding. This is the fourth axis trap in the project and the first three all
                        // cost time.
                        let _ = writeln!(
                            manifest,
                            "x_ffn_L{layer}.bin name=x_ffn layer={layer} dtype=float32le \
shape=(4, {hidden}) axes=(stream, embd) column={column}"
                        );
                    }
                }
                // An instrument must never be the reason a run dies, and a failed write has to look like a
                // failed write rather than like the model's fault.
                Err(error) => println!("[sections] {}: dump failed: {error}", named.name),
            }
        }
        let streams: Vec<f64> = floats
            .chunks_exact(hidden)
            .map(|stream| {
                stream
                    .iter()
                    .map(|&value| f64::from(value) * f64::from(value))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let mean: Vec<f32> = (0..hidden)
            .map(|i| (0..4).map(|s| floats[s * hidden + i]).sum::<f32>() / 4.0)
            .collect();
        let norm = mean
            .iter()
            .map(|&value| f64::from(value) * f64::from(value))
            .sum::<f64>()
            .sqrt();
        let max = floats.iter().fold(0f64, |m, &v| m.max(f64::from(v).abs()));
        let finite = floats.iter().all(|value| value.is_finite());
        // The first 32 components as well as the norm: a norm is a scalar and two residuals can agree on it
        // while pointing elsewhere, which is exactly what a full logit-scale disagreement out of a 5% norm
        // difference looks like. cos over the leading components (plus the stream norms) is enough to tell a
        // rotated vector from a merely rescaled one across two runs.
        let head: Vec<String> = floats
            .iter()
            .take(32)
            .map(|value| format!("{value:.5}"))
            .collect();
        // The carried inputs at THIS section: X (column-contiguous), p (column-contiguous) and c (whose lanes
        // are PLANES, so lane j is at j*plane_bytes + column*4). Read here rather than in dump_step, because
        // dump_step runs after the last step and a coefficient state read there is layer 39's, not layer 20's.
        // a comma-separated list, so one run can read several sections (layer 0, layer 1, ...)
        let parts_layers = std::env::var("RESIN_DS41_PARTS_LAYER").unwrap_or_else(|_| "layer 20".to_owned());
        if parts_layers.split(',').any(|name| name.trim() == named.name) {
            for (label, base, plane_bytes, width) in parts {
                let plane = (*plane_bytes as usize) / 4;
                let floats = if plane > 0 { plane * width } else { *width };
                let at = if plane > 0 { *base } else { *base + column as u64 * (*width as u64) * 4 };
                let mut buf = vec![0f32; floats];
                // SAFETY: the buffer is a live device allocation of the loaded runtime of at least `floats`
                // floats from `at` (c is 24 planes of T, X and p are columns of their own width).
                if unsafe { glue.read_back(buf.as_mut_ptr() as u64, at, (floats * 4) as u64) }.is_ok() {
                    let v: Vec<f32> = (0..*width)
                        .map(|j| if plane > 0 { buf[j * plane + column] } else { buf[j] })
                        .collect();
                    let head: Vec<String> = v.iter().take(32).map(|x| format!("{x:.5}")).collect();
                    let n2 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
                    println!(
                        "[parts {}] {label} norm {n2:.5} first{} [{}]",
                        named.name,
                        v.len().min(32),
                        head.join(" ")
                    );
                }
            }
        }
        println!(
            "[sections] {}: |x_ffn| {norm:.4} streams [{}] max {max:.4} finite {finite} at {address:#x} \
             head [{}]",
            named.name,
            streams
                .iter()
                .map(|value| format!("{value:.2}"))
                .collect::<Vec<_>>()
                .join(" "),
            head.join(" ")
        );
    }
    Ok(issued)
}

#[pyclass(module = "resin._resin")]
pub(crate) struct Ds41Executor {
    glue: Py<GaudiGlue>,
    model: ds41::Model,
    tables: HashMap<(usize, bool), ds41::Tables>,
    cs: [Py<PyArray2<f32>>; 2],
    /// host Engram lookup tables (per layer: weight/scale mmap views), empty in card mode
    engram_host: Vec<(Py<PyArray2<u8>>, Py<PyArray2<u8>>)>,
    /// host-Engram mode: the gather needs each step's newest token on the host, so a continuation
    /// must harvest its feeding step's sample first (no device-feedback tokens), and decode is serial
    engram_host_mode: bool,
    /// cross-chunk Engram prefetch (host mode, prefill only): the in-flight/ready next-chunk gather,
    /// its reusable layer-major ring buffer, and the runner's switch (`RESIN_DS41_PREFETCH=0` disables)
    eg_prefetch: Option<EgPrefetch>,
    eg_ring: Vec<u32>,
    eg_prefetch_on: bool,
    /// the next prefill chunk's prepared position tables (`fill_prep`), in flight into its host copy
    /// (`RESIN_DS41_PREP=1` enables). Inert until wired; see `PrepFill`.
    #[allow(dead_code)]
    pf_prep: Option<PrepFill>,
    #[allow(dead_code)]
    pf_prep_on: bool,
    context: Py<Ds41Context>,
    /// The image spans the runner prepared for the next step: `(plan row, first, last)` in
    /// absolute prompt positions, every image of every row's prompt. They are what masks the
    /// Engram hash (an image takes no part in an n-gram). The row is part of the key: the mask is
    /// applied by position and two rows of a batched step share the position axis.
    media_spans: Vec<(usize, i64, i64)>,
    /// Whether the row being run splices - which is what selects the splicing embed graph, **not**
    /// the mask. The mask is on for every step of a prompt that has an image, including the
    /// chunks that hold none of it; those must take the plain graph, or the kernel re-splices the
    /// previous chunk's features into this one's columns. Zeroed at allocation too, so a mistaken
    /// selection copies rather than reads a garbage table. Per row: a prefill row is its own pass
    /// at step column 0, so `prefill_row` sets it from the row's own table.
    media_splice: bool,
    /// This step's splices by plan row: the row's span table (i32, in the **row's own** columns,
    /// `off` into the packed feature block the runner uploaded) and a one-op program that writes
    /// it to `img_span` through the ring. The runner uploads the features of every splicing row
    /// once and cannot reach between the rows of one `forward` call, so the executor uploads
    /// each row's table itself, right before that row's passes.
    media_splices: Vec<(usize, Arc<step::Program>)>,
    media_ok: bool,
    shapes: HashMap<(usize, bool), Shaped>,
    layout: Py<CacheLayout>,
    geometry: Geometry,
    image: Images,
    staging: Pinned,
    staging_stride: usize,
    stage_events: i32,
    stage_next: usize,
    /// the completion whose samples each staging set holds, until they are read
    stage_owner: [Option<u64>; 2],
    sample_host: Pinned,
    /// the sampler table's `last` field (byte offset in it)
    sample_last: usize,
    sampled: Sampled,
    vocab: u64,
    n_layers: usize,
    prefill_buckets: Vec<usize>,
    decode_buckets: Vec<usize>,
    /// a prefill chunk's most tokens
    tmax: usize,
    /// tensor parallel: a head of one column all-gathers that column alone
    one_column: bool,
    max_batch_size: usize,
    max_seq_len: i64,
    /// DSpark: the drafts a speculative step verifies, and the most rows it takes
    draft_tokens: i64,
    dspark_rows: usize,
    /// which decode steps draft: the runner's switch (`drafting`), and on a follower the driver's decision
    drafting: ds41::Drafting,
    /// the Engram hash's tokens before a position (max n-gram - 1)
    engram_n: usize,
    /// the model's first Engram layer (0 when it has none): where a host-Engram decode continuation splits
    /// its step (`decode_head`) -- the layers before it read no token table, so they run before the samples
    first_engram: usize,
    spin_ns: i64,
    registers: [u64; REGISTERS],
    /// enqueued steps whose samples are not yet recorded in the context, oldest first
    inflight: Vec<Py<Ds41Completion>>,
    next_id: u64,
    timings: Timings,
    native_steps: u64,
    /// `RESIN_DS41_SECTION_DEBUG`: `(recipe, slot, bytes)` of the step program's `x_ffn` residual - the prefill
    /// ffn graph's handle, the slot of its `X_out` in that recipe, and the bytes of its `(4, hidden)` column - or
    /// `None` (off). The handle is needed with the slot: slots are numbered per recipe.
    /// `submit` then runs one section at a time and reads that section's `x_ffn` back after each, which is how a
    /// divergence is localised to its first layer. The slot is a constructor argument because a `Program` holds
    /// addresses, not tensor names: without the slot there is nothing to look for but "the first binding",
    /// which is how the earlier per-layer dump printed the same number 40 times and named a fake locus.
    debug_x_ffn: Option<(Vec<i32>, Vec<u64>, usize, usize, Vec<(String, u64, u64, usize)>)>,
    draft: Option<DraftSide>,
    /// the last speculative step, until its samples are read
    verification: Option<Py<Ds41Verification>>,
    /// enqueued steps that continued the previous one (`DeepSeekV41GaudiRunner.continuations`)
    continuations: u64,
    /// the run of consecutive verify steps at which every row accepted no draft, by rows: the
    /// signature of a drafter column with no finite logit (an all-NaN Markov column), which drafts
    /// token 0 and is always rejected. Kept per batch size, so a b=1 run and a b>1 run cannot reset or
    /// suppress each other's warning; a run is logged when it starts (b>1) or once it outlasts any
    /// plausible run of hard tokens (b=1), never per step.
    zero_accept: std::collections::BTreeMap<usize, u64>,
    /// the host counters at the last verify step's read (`host_delta`).
    last_timings: Timings,
    /// whether a decode step verifies drafts (`resin_gaudi::draft_choice`, unchanged): from each
    /// row's recent acceptance and this rank's measured step times. Decided once a step on the
    /// deciding rank and shipped to the followers (`Drafting::decided`), never by a follower.
    choice: DraftChoice,
    /// Verify steps that have settled but whose accepted-draft counts are not yet in the policy's acceptance.
    /// `settle` QUEUES them and `decide` drains them, so the EMA advances at the decision and nowhere else -- the
    /// read point and the mutation point are one event instead of two with an ordering between them. See
    /// `draft_choice.rs`'s module doc for why that ordering was the second deadlock.
    pending_acceptance: Pending,
    /// this call's decision: the policy's on the deciding rank, the driver's on a follower
    decided_here: Option<bool>,
    /// when this call's decode step was submitted (`decide`), and its rows: the span a completion or a
    /// verification measures its own cost over
    step_started: Option<(Instant, usize)>,
    /// a follower's lease, from the driver's step frame (`Replay::set_frame`): the KV the plan was
    /// built with. None on the deciding rank, whose own switch is the lease.
    frame_lease: Option<i64>,
    /// the last verify step's rows, its anchors and the drafts each row verified: what the
    /// measurement harness prints beside the step's time (issue #11)
    last_verify: Option<LastVerify>,
    /// a tensor-parallel model's rank group (`attach_ranks`)
    ranks: Option<Ranked>,
    scoring: Option<ScoreSide>,
    /// a layout's card gate, which a replica on this rank's card shares (`attach_gate`)
    card_gate: Option<Py<CardGate>>,
}

/// The draft policy's step-cost prior (ms) for DSv4.1 on four cards: a plain step is
/// `plain_0 + plain_row * rows`, and a verify step is `scale * launches * (launch_0 + launch_row * min(rows,
/// group))` in `launches = ceil(rows / group)` launches of up to `group` rows. `group` is the model's
/// `max_batch_size` (8 in the production preset, so a step of up to that many rows is one launch).
///
/// THE FIT IS ANCHORED IN THE MEASURED PLAIN AND VERIFY STEP PERIODS AT ROWS 1 AND 4, production config
/// (`draft_tokens = 3`, four cards, launch-log step periods):
///
/// | | plain | verify round | ratio |
/// |---|---|---|---|
/// | 2k, bs 1 | 14.23 | 28.41 | 1.996 |
/// | 20k, bs 1 | 15.13 | 31.03 | 2.051 |
/// | 2k, bs 4 | 26.37 | 76.24 | 2.891 |
/// | 20k, bs 4 | 30.23 | 86.47 | 2.860 |
///
/// `plain_0 = 10.2` and `plain_row = 4.57` fit the plain periods (14.77 at 1 row, 28.48 at 4); `launch_0 = 12.5`
/// and `launch_row = 17.2` fit the verify rounds (29.70 at 1 row, 81.30 at 4). The fitted ratios are 2.011 at
/// bs 1 and 2.855 at bs 4, against the measured 1.996-2.051 and 2.860-2.891 -- within 1 % at bs 1 and 1.3 % at
/// bs 4, where the previous anchors (16.5/63.8) were 12-14 % high (2.229 at bs 1, 3.206 at bs 4). The fit is at
/// production `k = 3`; `_k` stays in the signature for the caller's shape, not because the fit varies with it.
///
/// WHAT IT IS FOR -- EVERYTHING THE DRAFT DECISION READS. It is the only cost model on the decision path, so
/// `rates`, `speculate` and `probe_after` all consult it on EVERY step, not only a bucket's first:
///  * `DraftChoice::rates` divides tokens by `verify(rows)` and rows by `plain(rows)`, and `speculate` compares
///    the two rates, so the decision is `tokens * MARGIN / rows >= verify(rows) / plain(rows)`: this fit's
///    verify/plain RATIO, and nothing about its scale;
///  * `probe_after` takes the same ratio, which sets both the interval and the `1 + k <= ratio` guard that says
///    a bucket cannot probe at all;
///  * `StepTimes`/`measured` are still recorded and still reported (`draft_step_times`), and NOTHING HERE IS
///    REPLACED BY THEM. That is deliberate and it is the fix for a deadlock: a measured step time is this
///    rank's own, so a policy that decided with one decided differently on each rank of a tensor-parallel
///    replica, and the ranks issued different numbers of collectives. Read `draft_choice.rs`'s module doc.
///
/// THE UNIT IS NOW A RATIO QUESTION, WHICH IS WHY THE TABLE ABOVE IS BOTH THE ANCHOR AND THE CHECK. The fit was
/// once anchored in bench STEP times while the policy compared measured SPANS, so the unit gap mattered when a
/// measurement replaced the fit. It cannot any more: only the ratio reaches a decision, so a fit in the wrong
/// unit is wrong exactly to the extent that its RATIO is wrong. The old anchors' ratios were 2.229 (bs 1) and
/// 3.206 (bs 4), 12-14 % above the measured 1.99-2.05 and 2.86-2.89; this fit's 2.011 and 2.855 are inside those
/// measured ranges. The table above is the measurement the fit is judged against, and it is now also where the
/// fit comes from.
///
/// A NUMBER THAT WAS WRONG HERE, since this note is the place to check it: an earlier report said the prior
/// overstates a bs1 plain step by 2x. It does not -- that compared the fit against the INTERCEPT of a 16k fit
/// (8.8 ms) rather than against a step (13.80), and an intercept is not a step. The prior was in the wrong UNIT,
/// not the wrong size, and the measured table above is the correction.
///
/// WHAT THE GAP COST, AND WHY IT NO LONGER CAN. `rates` divides tokens -- `1 + the row's expected accepted
/// drafts` -- by the fit, so a row drafts iff `(1 + accepted) * MARGIN >= verify/plain`. With `MARGIN` 1.1 and
/// the old fit, a bs1 row had to average `2.229 / 1.1 - 1 = 1.03` accepted drafts (bs4: `3.206 / 1.1 - 1 = 1.91`)
/// against a true break-even of 1.0 / 1.8, so drafting ran on low-acceptance prompts where it measured 1-3 %
/// slower than drafts off (67 vs 69.3 tok/s at 2k bs1; 148 vs 150.1 at 2k bs4, accept rate 0.24-0.30 =
/// 0.72-0.9 accepted drafts a row), and a fresh bucket drafted on faith from the `0.4 * k = 1.2` prior for its
/// first 1.2 accepted drafts. `MARGIN` is now 1.0 and the prior is 0.0, so a bucket drafts at the
/// expected-tokens/ms break-even (`1 + accepted >= ratio`, i.e. 1.01 accepted drafts at bs1 and 1.85 at bs4 --
/// the measured 1.00-1.05 and 1.86-1.89), a fresh bucket decodes plainly and probes after `PROBE_FIRST = 8`
/// plain steps (2 verify steps) to measure its first acceptance, and the probe run is sized so probes cost at
/// most `PROBE_SHARE = 2 %` of a plain run's tokens. On high-acceptance prompts drafting wins 22-50 %.
/// Do not read the old gap as a live mechanism; read it as the record of one.
///
/// `tests/test_ds41_draft_prior.py` pins the numbers in the table above and the ratio's role, so neither can
/// drift silently.
fn draft_step_costs(_k: usize, group: usize) -> StepCosts {
    StepCosts {
        plain_0: 10.2,
        plain_row: 4.57,
        launch_0: 12.5,
        launch_row: 17.2,
        scale: 1.0,
        group: group.max(1),
    }
}

/// What a decode or prefill pass of a shape runs after its upload.
struct Pass {
    shape: (usize, bool),
    /// the step program's sections (`DeepSeekV41Gaudi._sections`)
    sections: Vec<usize>,
}

/// `RESIN_DRAFT_TRACE=<dir>`: one line per draft decision, per rank, into `<dir>/drafttrace.<pid>.tsv`.
///
/// WHY A FILE AND NOT stderr. The question this answers is "do the four ranks agree about THIS call", and the
/// four ranks' stderr is not reliably one stream -- a worker leaves through `os._exit`, which skips `atexit` and
/// any buffered dump, which is why the skew log and the launch log are files written as they go. Four files
/// written per call compare directly; four interleaved lines in one log do not.
///
/// WHY IT EXISTS. A boot on 2026-12-14 wedged with the ranks' last collective ordinals at 33,329 / 33,403 /
/// 33,403 / 33,403 -- a gap of 74, which is exactly one plain decode step (82 collectives) minus one draft run
/// (8). That is the arithmetic of "the driver drafted and the followers ran plain", and `speculating()` is the
/// one boolean that decides it. This prints the inputs and the answer, so a divergence names itself instead of
/// being inferred from counts.
///
/// THE COLUMNS, and what each one settles. Tab separated, one header-free line per call:
///  `at` `run` `decided_here` `frame` `result` -- the two inputs to `speculating()` and its answer. `frame` is
///    None on every rank of a configuration that attaches no native rank group, which is what the 2026-12-14
///    trace showed and what first pointed at the decision being computed four times.
///  `rows` -- the step's rows, i.e. which bucket.
///  `ratio` -- THE FIT'S verify/plain for those rows. This is one of the decision's two inputs, and it must be
///    the same number on every rank at a given `run`. A difference here means something rank-local is back on
///    the decision path.
///  `tokens` -- the sum of `1 + the row's expected accepted drafts`: the decision's other input. It must also
///    agree across ranks; a difference means the ranks' ACCEPTANCE has diverged, which is a correctness problem
///    upstream of the policy (their samples would differ, so their KV caches would too).
///  `p_ms` `v_ms` -- this rank's own measured plain and verify step time for the bucket, or `-` for none. These
///    are EXPECTED to differ across ranks, and they must change no decision. A boot whose `p_ms`/`v_ms` differ
///    while `ratio`, `tokens` and `result` agree on every run is the proof that the fix works; the 2026-12-14
///    trace is the same columns before it, where `result` split instead.
///  `probe` -- verify steps left in this rank's probe. A `probe` that differs while `result` agrees is harmless
///    for one step and is a divergence one step later, so read it beside `result`.
///  `records` -- how many acceptance records this rank has APPLIED, i.e. how many verify steps it has drained.
///    Because the drain happens at a decision, a verification that settles after the run's last decision is never
///    drained, so this ends one BELOW the run's verify-step count (boot 8: `records` 1208 against 1209 verify
///    steps). That is a reporting fact about the last step, not a lost record -- do not read the off-by-one as
///    one. THIS IS THE COLUMN THAT TELLS
///    A PHASE FROM A DISAGREEMENT: two ranks one record apart with the same values one step apart are reading the
///    same data at different points (an ordering defect), while two ranks with the SAME count and different
///    `tokens` have different data (a correctness defect upstream). Boot 4 showed the first kind -- rank 0 applied
///    a record at run 728 whose value the other three reached at run 731 -- and this column is what proves it
///    instead of inferring it.
///
/// `scripts/draft_trace_agree.py` reads a directory of these and reports every `run` at which the ranks
/// disagree about `ratio`, `tokens` or `result` -- that is the check to run on a boot, and it is a check on the
/// artifacts rather than on the run because a rank that disagrees cannot compare itself with the others without
/// a collective, and an extra collective is the very thing this bug was about.
fn draft_trace(at: &str, run: u64, decided_here: Option<bool>, frame: Option<bool>, result: bool, extra: &str) {
    use std::io::Write;
    let Some(dir) = draft_trace_dir() else { return };
    let path = dir.join(format!("drafttrace.{}.tsv", std::process::id()));
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{at}\t{run}\t{decided_here:?}\t{frame:?}\t{result}{extra}");
    }
}

/// The trace's directory (`RESIN_DRAFT_TRACE`), made once. `None` when it is unset, which is the cheap check a
/// caller makes before it builds a line's extra columns.
fn draft_trace_dir() -> Option<&'static std::path::PathBuf> {
    use std::sync::OnceLock;
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::path::PathBuf::from(std::env::var_os("RESIN_DRAFT_TRACE")?);
        std::fs::create_dir_all(&dir).ok()?;
        Some(dir)
    })
    .as_ref()
}

/// Whether a draft trace is being written. A caller checks this BEFORE it computes `draft_trace`'s extra
/// columns: an unset boot must not pay for a diagnostic it will not print.
fn draft_trace_on() -> bool {
    draft_trace_dir().is_some()
}

impl Ds41Executor {
    fn bucket(&self, n: usize, prefill: bool) -> PyResult<usize> {
        let buckets = if prefill {
            &self.prefill_buckets
        } else {
            &self.decode_buckets
        };
        buckets.iter().copied().find(|&b| n <= b).ok_or_else(|| {
            let kind = if prefill { "prefill" } else { "decode" };
            PyValueError::new_err(format!("{n} columns exceed the {kind} buckets"))
        })
    }

    fn shape(&self, t: usize, prefill: bool) -> PyResult<(&Shaped, &ds41::Tables)> {
        match (
            self.shapes.get(&(t, prefill)),
            self.tables.get(&(t, prefill)),
        ) {
            (Some(shaped), Some(tables)) => Ok((shaped, tables)),
            _ => Err(PyValueError::new_err(format!(
                "no step shape of {t} columns (prefill {prefill})"
            ))),
        }
    }

    fn sample(&self, plan: &BatchPlan, r: usize) -> PyResult<sampling::Sample> {
        let p = &plan.sampling_params[r];
        let seed = p
            .seed
            .ok_or_else(|| PyValueError::new_err("sampling params must contain effective seeds"))?;
        Ok(sampling::Sample {
            temperature: p.temperature,
            top_p: p.top_p,
            top_k: p.top_k.map(u64::from),
            seed: seed as u64,
            sample: plan.sampling_mask[r],
            logprobs: p.logprobs,
            top_logprobs: p.top_logprobs as u64,
        })
    }

    /// `plan_params`: each row's sampler inputs, its uniform at offset (context + query length) x 32.
    fn params(&self, plan: &BatchPlan) -> PyResult<Vec<[f32; PARAMS]>> {
        (0..plan.sequence_ids.len())
            .map(|r| {
                let query = u64::from(plan.token_indptr[r + 1] - plan.token_indptr[r]);
                let offset = (u64::from(plan.context_lengths[r]) + query) * sampling::OFFSET_STRIDE;
                Ok(sampling::row_params(
                    &self.sample(plan, r)?,
                    self.vocab,
                    offset,
                ))
            })
            .collect()
    }

    /// The sampler inputs of the `width` columns of each row, row r's first column at position `starts[r]`
    /// (`sampling::column_params`): from the executor's positions, not the plan's context lengths, which a
    /// continuation's plan only bounds.
    fn params_at(
        &self,
        plan: &BatchPlan,
        starts: &[i64],
        width: usize,
    ) -> PyResult<Vec<[f32; PARAMS]>> {
        let mut out = Vec::with_capacity(starts.len() * width);
        for (r, &start) in starts.iter().enumerate() {
            out.extend(sampling::column_params(
                &self.sample(plan, r)?,
                self.vocab,
                start,
                width,
            ));
        }
        Ok(out)
    }

    /// Row `r`'s cache blocks (`DeepSeekV41GaudiRunner._row`).
    fn blocks(&self, plan: &BatchPlan, r: usize) -> PyResult<Blocks> {
        let group = |index: usize| {
            plan.cache_groups
                .get(index)
                .map(|group| group.inner_native())
                .ok_or_else(|| {
                    PyValueError::new_err(format!("the plan has no cache group {index}"))
                })
        };
        let (win, hist) = (group(0)?, group(1)?);
        let g = self.geometry;
        let (lo, hi) = (
            win.block_indptr[r] as usize,
            win.block_indptr[r + 1] as usize,
        );
        let mut window = Vec::with_capacity(hi - lo);
        let mut ids = Vec::with_capacity(hi - lo);
        for i in lo..hi {
            let (slab, slot) = (
                i64::from(win.block_slab_ids[i]),
                i64::from(win.block_slotnums[i]),
            );
            window.push(slab * g.slab_rows + slot * g.window_block_rows);
            ids.push(slab * g.window_per_slab + slot);
        }
        let (lo, hi) = (
            hist.block_indptr[r] as usize,
            hist.block_indptr[r + 1] as usize,
        );
        let history = (lo..hi)
            .map(|i| {
                i64::from(hist.block_slab_ids[i]) * g.slab_rows
                    + i64::from(hist.block_slotnums[i]) * g.history_block_rows
            })
            .collect();
        Ok(Blocks {
            first: i64::from(win.block_table_start_indices[r]),
            window,
            ids,
            history,
        })
    }

    /// `site` names the caller for the trace (`RESIN_DS41_ENGRAM_LOG`): the three call sites are the
    /// decode pass, the draft/verify step and the prefill chunk, and the whole reason this failure has been
    /// called a "wedge" for a week is that the captures cannot say which of them supplied the position.
    fn before(
        &self,
        py: Python<'_>,
        sequence: u64,
        pos0: i64,
        blocks: &Blocks,
        site: &'static str,
    ) -> PyResult<Vec<i64>> {
        let mut out = self.befores(py, &[(sequence, pos0, blocks)], site)?;
        Ok(out.pop().expect("one row"))
    }

    /// `before` for several rows under ONE borrow of the Engram context: the rows of a batched speculative step
    /// are independent, and borrowing the context once per row serialized them behind the Python borrow and the
    /// trace check. Returns each row's tokens, in the input order.
    fn befores(
        &self,
        py: Python<'_>,
        rows: &[(u64, i64, &Blocks)],
        site: &'static str,
    ) -> PyResult<Vec<Vec<i64>>> {
        let mut context = self.context.borrow_mut(py);
        let mut out = Vec::with_capacity(rows.len());
        let mut answers = Vec::with_capacity(rows.len());
        for &(sequence, pos0, blocks) in rows {
            let result = context
                .context
                .before(sequence, pos0, blocks.first, &blocks.ids);
            answers.push((
                sequence,
                pos0,
                blocks,
                context.context.answer(),
                result.is_ok(),
            ));
            out.push(result);
        }
        drop(context);
        if trace_on() {
            for (sequence, pos0, blocks, answer, ok) in answers {
                self.trace_before(site, sequence, pos0, blocks, answer, ok);
            }
        }
        out.into_iter()
            .map(|result| result.map_err(PyRuntimeError::new_err))
            .collect()
    }

    /// One `before` line of the Engram trace (`RESIN_DS41_ENGRAM_LOG`), when the trace is on.
    fn trace_before(
        &self,
        site: &'static str,
        sequence: u64,
        pos0: i64,
        blocks: &Blocks,
        answer: ds41::context::Answer,
        ok: bool,
    ) {
        trace(format_args!(
            "before site={site} seq={sequence} pos0={pos0} from={} rec_start={} rec_end={} \
             served={} after_start={} after_end={} n={} first={} blocks={} ok={}",
            answer.from,
            opt(answer.start),
            opt(answer.end),
            if answer.restored { "restore" } else { "record" },
            opt(answer.after.map(|(start, _)| start)),
            opt(answer.after.map(|(_, end)| end)),
            self.engram_n,
            blocks.first,
            blocks.ids.len(),
            ok,
        ));
    }

    /// Record a step's committed tokens. The record's own invariant holds what may be recorded (a token the
    /// Engram's map does not hold is the pad token), so this is the whole adapter: there is no check here for a
    /// caller to skip, and every path into `Context::seen` -- this one, the completion's samples and the draft
    /// verification's -- is covered by the same rule.
    fn seen(&self, py: Python<'_>, sequence: u64, pos0: i64, tokens: &[i64]) -> PyResult<()> {
        let mut context = self.context.borrow_mut(py);
        let out = context.context.seen(sequence, pos0, tokens);
        let answer = context.context.answer();
        drop(context);
        if trace_on() {
            trace(format_args!(
                "seen seq={sequence} pos0={pos0} len={} rec_start={} rec_end={} ok={}",
                tokens.len(),
                opt(answer.after.map(|(start, _)| start)),
                opt(answer.after.map(|(_, end)| end)),
                out.is_ok(),
            ));
        }
        out.map_err(PyRuntimeError::new_err)
    }

    /// The next prefill chunk's prefetch spec, predicted by replicating the engine's chunk-end rule
    /// (`planning.rs::schedule_ready_prefix`): a continuation chunk runs up to `tmax` tokens, but its end
    /// rounds down to the cache checkpoint alignment (LCM of the groups' block tokens), capped at the
    /// restorable end (`prefill_length - replay_suffix_tokens`). This matches chunks a layout's replay suffix
    /// shortens as well as whole chunks. The consuming fill still verifies the exact tokens before using the
    /// bytes, so any residual mismatch only costs a fallback gather.
    #[allow(clippy::manual_checked_ops)] // the alignment division is guarded by `alignment > 0`
    fn prefetch_spec(
        &self,
        py: Python<'_>,
        plan: &BatchPlan,
        r: usize,
        pos0_next: i64,
    ) -> Option<PrefetchSpec> {
        if !self.eg_prefetch_on || plan.phase != BatchPhase::Prefill {
            return None;
        }
        self.model.engram.as_ref()?;
        let prompt = &plan.prefill_prompt;
        let p0 = usize::try_from(pos0_next).ok()?;
        if prompt.is_empty() || p0 >= prompt.len() {
            return None;
        }
        let prefill_len = plan.prefill_lengths[r] as usize;
        let desired = self.tmax.min(prefill_len.saturating_sub(p0));
        let mut end = p0 + desired;
        let layout = self.layout.borrow(py);
        let kv = layout.inner_native();
        let alignment = kv.groups().iter().fold(1u32, |a, g| {
            let b = g.block_tokens().get();
            a / gcd32(a, b) * b
        }) as usize;
        let replay_suffix = kv.replay_suffix_tokens() as usize;
        let mut restorable = prefill_len;
        if alignment > 0 {
            restorable = prefill_len.saturating_sub(replay_suffix.max(1));
            let checkpoint_end = end.min(restorable) / alignment * alignment;
            if checkpoint_end > p0 && checkpoint_end < end {
                end = checkpoint_end;
            }
        }
        let n = end.min(prompt.len()).saturating_sub(p0);
        if pf_debug() {
            eprintln!(
                "[pf] launch-spec: next pos0={pos0_next} p0={p0} desired={desired} end={end} restorable={restorable} alignment={alignment} n={n} prompt_len={}",
                prompt.len()
            );
        }
        if n == 0 {
            return None;
        }
        let t = self.bucket(n, true).ok()?;
        let keep = self.engram_n.min(p0);
        let before = prompt[p0 - keep..p0].iter().map(|&x| i64::from(x)).collect();
        let tokens = prompt[p0..p0 + n].iter().map(|&x| i64::from(x)).collect();
        Some(PrefetchSpec { pos0: pos0_next, n, t, before, tokens })
    }

    /// Spawn the background gather of a predicted next chunk into the ring buffer, to overlap the
    /// current chunk's blocking device submit. Any prior slot is joined first (its chunk was consumed
    /// or abandoned), so the ring is free before the worker writes it.
    fn launch_prefetch(&mut self, py: Python<'_>, spec: PrefetchSpec) -> PyResult<()> {
        if let Some(prev) = self.eg_prefetch.take()
            && let Some(handle) = prev.handle
        {
            let _ = handle.join();
        }
        let engram = match self.model.engram.as_ref() {
            Some(e) => e.clone(),
            None => return Ok(()),
        };
        let stride = 256 * (engram.n - 1) * engram.heads;
        let words = engram.layers * self.tmax * stride;
        if self.eg_ring.len() < words {
            self.eg_ring = vec![0u32; words];
        }
        let per = spec.t * stride * 4;
        let ring_bytes = engram.layers * per;
        let ring_addr = self.eg_ring.as_mut_ptr() as usize;
        // The mmap views are pinned for the runner's lifetime (self.engram_host) and read-only; their
        // addresses stay valid after the guards drop and outlive the worker (joined before drop/reuse).
        let guards = engram_host_guards(py, &self.engram_host);
        let slices = engram_host_slices(&guards)?;
        let ptrs: Vec<(usize, usize, usize, usize)> = slices
            .iter()
            .map(|ht| {
                (
                    ht.weight.as_ptr() as usize,
                    ht.weight.len(),
                    ht.scale.as_ptr() as usize,
                    ht.scale.len(),
                )
            })
            .collect();
        drop(guards);
        let before = spec.before.clone();
        let tokens = spec.tokens.clone();
        let (pos0, t) = (spec.pos0, spec.t);
        if pf_debug() {
            eprintln!(
                "[pf] spawn: pos0={pos0} n={} t={} tmax={}",
                spec.n, t, self.tmax
            );
        }
        let handle = std::thread::spawn(move || {
            // SAFETY: the mmap tables (ptrs) are pinned read-only for the runner's lifetime; the ring
            // (ring_addr) is the executor's own buffer, untouched until this handle is joined. Both
            // outlive the worker. Only Send addresses cross the boundary; the slices are rebuilt here.
            let hts: Vec<ds41::HostTable> = ptrs
                .iter()
                .map(|&(w, wl, s, sl)| ds41::HostTable {
                    weight: unsafe { std::slice::from_raw_parts(w as *const u8, wl) },
                    scale: unsafe { std::slice::from_raw_parts(s as *const u8, sl) },
                })
                .collect();
            let out =
                unsafe { std::slice::from_raw_parts_mut(ring_addr as *mut u8, ring_bytes) };
            ds41::engram_prefetch_gather(&engram, &hts, &before, &tokens, pos0, t, out)
        });
        self.eg_prefetch = Some(EgPrefetch {
            pos0: spec.pos0,
            n: spec.n,
            t: spec.t,
            before: spec.before,
            tokens: spec.tokens,
            handle: Some(handle),
        });
        Ok(())
    }

    /// Join and validate the in-flight prefetch against this step. Returns the per-layer byte count to
    /// copy when the ring holds exactly this step's embeddings (same pos0/n/bucket, same `before` and
    /// tokens, worker succeeded). On a key mismatch the slot is LEFT in place (a fill that misses the slot
    /// must not discard the next chunk's prefetch); only a matching slot is taken and joined.
    fn take_ready_prefetch(
        &mut self,
        rows: &ds41::Rows<'_>,
        positions: &[i64],
        tokens: Option<&[i64]>,
        shape: (usize, bool),
    ) -> Option<usize> {
        let engram = self.model.engram.as_ref()?;
        let width = (engram.n - 1) * engram.heads;
        let cur_pos0 = rows.pos0.first().copied().unwrap_or(-1);
        let debug = pf_debug();
        let slot = match self.eg_prefetch.as_ref() {
            Some(slot) => slot,
            None => {
                if debug {
                    eprintln!(
                        "[pf] miss: no slot in flight (step pos0={cur_pos0} n={} t={} prefill={})",
                        positions.len(),
                        shape.0,
                        shape.1
                    );
                }
                return None;
            }
        };
        let before_ok = rows.before_indptr.len() >= 2 && {
            let (lo, hi) = (
                rows.before_indptr[0] as usize,
                rows.before_indptr[1] as usize,
            );
            hi <= rows.before.len() && rows.before[lo..hi] == slot.before[..]
        };
        let tokens_ok = tokens
            .map(|tk| tk.len() >= slot.n && tk[..slot.n] == slot.tokens[..])
            .unwrap_or(false);
        let key_ok = shape.1
            && slot.pos0 == cur_pos0
            && slot.n == positions.len()
            && slot.t == shape.0
            && before_ok
            && tokens_ok;
        if !key_ok {
            if debug {
                eprintln!(
                    "[pf] miss: step pos0={cur_pos0} n={} t={} prefill={} | slot pos0={} n={} t={} | prefill_ok={} pos0_ok={} n_ok={} t_ok={} before_ok={} tokens_ok={}",
                    positions.len(),
                    shape.0,
                    shape.1,
                    slot.pos0,
                    slot.n,
                    slot.t,
                    shape.1,
                    slot.pos0 == cur_pos0,
                    slot.n == positions.len(),
                    slot.t == shape.0,
                    before_ok,
                    tokens_ok
                );
            }
            return None;
        }
        if debug {
            eprintln!(
                "[pf] HIT: pos0={cur_pos0} n={} t={}",
                positions.len(),
                shape.0
            );
        }
        // A match: take the slot and join its worker (blocking only for any gather residual).
        let slot = self.eg_prefetch.take()?;
        let joined = slot.handle.map(|h| {
            h.join()
                .unwrap_or_else(|_| Err("an Engram prefetch worker panicked".into()))
        });
        if matches!(joined, Some(Ok(()))) {
            Some(slot.t * 256 * width * 4)
        } else {
            None
        }
    }

    /// The host copy for this chunk: the one `launch_prep` prepared, or the next free one. A prepared copy
    /// that is not the one the alternation expects is dropped (the chunking changed) and the fill runs inline.
    fn image_for(&mut self, py: Python<'_>, prepared: Option<usize>) -> PyResult<usize> {
        match prepared {
            Some(k) if k == self.image.next => {
                self.image.next ^= 1;
                Ok(k)
            }
            Some(k) => {
                self.image.used[k] = false;
                self.take_image(py)
            }
            None => self.take_image(py),
        }
    }

    /// The next prefill chunk's position-only spec, when `RESIN_DS41_PREP=1` and there is a next chunk.
    /// `launch_prep` reads only `pos0`/`n`/`t`; the Engram fields belong to `launch_prefetch`.
    fn prep_spec(&self, ids: &[i64], s: usize, n: usize, p: i64) -> PyResult<Option<PrefetchSpec>> {
        if !self.pf_prep_on || s + n >= ids.len() {
            return Ok(None);
        }
        let n2 = (ids.len() - (s + n)).min(self.tmax);
        Ok(Some(PrefetchSpec {
            pos0: p + n as i64,
            n: n2,
            t: self.bucket(n2, true)?,
            before: Vec::new(),
            tokens: Vec::new(),
        }))
    }

    /// The next host copy of the table image, once its last upload is done. `draft`: the wait belongs to a
    /// speculative step's draft cycle and is counted in `draft_wait` rather than `image_wait`.
    fn take_image_in(&mut self, py: Python<'_>, draft: bool) -> PyResult<usize> {
        let k = self.image.next;
        self.image.next ^= 1;
        if self.image.used[k] {
            let glue = self.glue.get();
            let (event, spin) = (self.image.events + k as i32, self.spin_ns);
            let start = Instant::now();
            // "the table image", not "an image": this is the host staging copy of the position
            // and rope tables, and a serving log that says "image upload" reads as vision input.
            bounded_wait(
                py,
                &glue.glue,
                event,
                spin,
                "table image upload",
                self.native_steps,
            )?;
            let waited = since(start);
            if draft {
                self.timings.draft_wait += waited;
            } else {
                self.timings.image_wait += waited;
            }
        }
        Ok(k)
    }

    /// The next host copy of the table image, once its last upload is done.
    fn take_image(&mut self, py: Python<'_>) -> PyResult<usize> {
        self.take_image_in(py, false)
    }

    /// Spawn the worker writing the next prefill chunk's position-only tables (zero, meta, rope) into
    /// host copy `k` -- the copy that chunk's fill will take -- so its `fill` skips them
    /// (`fill_prepped`). The copy's last upload is waited for here (it is the full-chunk pass of the chunk
    /// before last, done long ago), never by the worker: the worker only touches host memory.
    fn launch_prep(
        &mut self,
        py: Python<'_>,
        k: usize,
        spec: &PrefetchSpec,
        sequence: u64,
    ) -> PyResult<()> {
        if self.image.used[k] {
            let glue = self.glue.get();
            let (event, spin) = (self.image.events + k as i32, self.spin_ns);
            let start = Instant::now();
            bounded_wait(
                py,
                &glue.glue,
                event,
                spin,
                "prefill table upload",
                self.native_steps,
            )?;
            self.timings.image_wait += since(start);
        }
        let positions: Vec<i64> = (0..spec.n as i64).map(|j| spec.pos0 + j).collect();
        let shape = (spec.t, true);
        let tables = self
            .tables
            .get(&shape)
            .ok_or_else(|| PyValueError::new_err(format!("no tables of shape {shape:?}")))?
            .clone();
        let cs: [(usize, usize); 2] = std::array::from_fn(|r| {
            let ro = self.cs[r].bind(py).readonly();
            let slice = ro.as_slice().expect("cs is contiguous");
            (slice.as_ptr() as usize, slice.len())
        });
        let host = self.image.host.address + k * self.image.stride;
        let nbytes = tables.nbytes;
        let handle = std::thread::spawn(move || {
            // SAFETY: every address below is pinned for the executor's lifetime (the numpy `cs` tables held
            // by the executor; the host copy, whose upload is waited for above and whose next use -- the
            // fill that takes it -- waits for this handle). Only Send addresses crossed; slices are rebuilt.
            let cs: [&[f32]; 2] = std::array::from_fn(|r| {
                let (ptr, len) = cs[r];
                unsafe { std::slice::from_raw_parts(ptr as *const f32, len) }
            });
            let host = unsafe { std::slice::from_raw_parts_mut(host as *mut u8, nbytes) };
            ds41::fill_prep(&tables, host, &positions, [&cs[0], &cs[1]])
        });
        self.pf_prep = Some(PrepFill {
            k,
            sequence,
            pos0: spec.pos0,
            n: spec.n,
            t: spec.t,
            handle: Some(handle),
        });
        Ok(())
    }

    /// Take the prepared tables of this step when they are its own (same sequence, pos0, n and bucket):
    /// joins the worker; the step's `fill` then skips the prepared sections (into the same copy `k`).
    /// Any other slot is joined and dropped (the chunking changed): the step fills inline.
    fn take_prep(&mut self, sequence: u64, pos0: i64, n: usize, t: usize) -> PyResult<Option<usize>> {
        let prep = match self.pf_prep.take() {
            Some(prep) => prep,
            None => return Ok(None),
        };
        let mine = prep.sequence == sequence && prep.pos0 == pos0 && prep.n == n && prep.t == t;
        let joined = prep
            .handle
            .map(|h| h.join().unwrap_or_else(|_| Err("a prefill prep worker panicked".into())))
            .unwrap_or(Err("a prefill prep worker was not launched".into()));
        if !mine {
            self.image.used[prep.k] = false;
            return Ok(None);
        }
        match joined {
            Ok(()) => Ok(Some(prep.k)),
            Err(error) => {
                self.image.used[prep.k] = false;
                Err(PyValueError::new_err(error))
            }
        }
    }

    /// Fill host copy `k` with a step's tables (`with_tokens`: its tokens too, None: the device's); returns the
    /// fill's counts.
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &mut self,
        py: Python<'_>,
        k: usize,
        shape: (usize, bool),
        rows: &StepRows,
        positions: &[i64],
        tokens: Option<&[i64]>,
        media_row: Option<usize>,
    ) -> PyResult<ds41::Counts> {
        self.fill_with(py, k, shape, rows, positions, tokens, true, false, media_row)
    }

    /// `fill` (`with_tokens`) or the positions' tables only (`prepare`). `prepped`: host copy `k` already
    /// holds the step's position-only tables (`fill_prep`, taken by `take_prep`), so the fill skips them.
    ///
    /// `media_row` is the **plan row** this fill is for, and every caller names it. `fill_tokens` keys
    /// the Engram mask by the row of the step it is filling; a prefill pass holds exactly one row
    /// (`Rows` index 0) while `media_spans` is keyed by plan row, so a prefill fill must rebase that
    /// row's spans onto 0, and a decode or speculative fill must not (there the `Rows` index *is* the
    /// plan row, and the verify rows of a speculative step are concatenated). It is an argument
    /// rather than a field because a field can be left set: it was, three times - every prefill row
    /// used plan row 0's mask, and the speculative path inherited the last prefill row's.
    #[allow(clippy::too_many_arguments)]
    fn fill_with(
        &mut self,
        py: Python<'_>,
        k: usize,
        shape: (usize, bool),
        rows: &StepRows,
        positions: &[i64],
        tokens: Option<&[i64]>,
        with_tokens: bool,
        prepped: bool,
        media_row: Option<usize>,
    ) -> PyResult<ds41::Counts> {
        let start = Instant::now();
        let rows = rows.view();
        // Cross-chunk prefetch: when a ready ring matches this prefill step exactly, the fill skips its
        // own gather (the cloned tables carry no engram_emb) and the ring is copied in afterwards. This
        // takes &mut self, so it runs before the immutable borrows of the tables and rotation guards.
        let ring_per = if shape.1 && self.eg_prefetch_on {
            self.take_ready_prefetch(&rows, positions, tokens, shape)
        } else {
            None
        };
        let tables = self
            .tables
            .get(&shape)
            .ok_or_else(|| PyValueError::new_err(format!("no tables of shape {shape:?}")))?;
        let cs0 = self.cs[0].bind(py).readonly();
        let cs1 = self.cs[1].bind(py).readonly();
        let cs_all = [cs0.as_slice()?, cs1.as_slice()?];
        let mut skip_tables;
        let fill_tables: &ds41::Tables = if let Some(_per) = ring_per {
            skip_tables = tables.clone();
            skip_tables.engram_emb.clear();
            &skip_tables
        } else {
            tables
        };
        // SAFETY: host copy k's last upload is done (take_image), and no device copy reads it until this step's.
        let host = unsafe {
            self.image
                .host
                .bytes_mut(k * self.image.stride, tables.nbytes)
        };
        let model = &self.model;
        let host_guards = engram_host_guards(py, &self.engram_host);
        let host_tables = engram_host_slices(&host_guards)?;
        // the mask keyed by THIS pass's row: a prefill pass holds one row (index 0), so its plan
        // row's spans are rebased to 0; decode's `Rows` index already is the plan row
        let media = ds41::rebase_media(&self.media_spans, media_row);
        let fill = |host: &mut [u8], tables: &ds41::Tables| {
            if prepped {
                ds41::fill_prepped(
                    model,
                    tables,
                    host,
                    &rows,
                    positions,
                    tokens,
                    with_tokens,
                    cs_all,
                    &host_tables,
                    &media,
                )
            } else {
                ds41::fill(
                    model,
                    tables,
                    host,
                    &rows,
                    positions,
                    tokens,
                    with_tokens,
                    cs_all,
                    &host_tables,
                    &media,
                )
            }
        };
        let counts = py
            .detach(|| fill(host, fill_tables))
            .map_err(PyValueError::new_err)?;
        if let Some(per) = ring_per {
            // Copy the prefetched layer regions into the image at their OWN offsets (the ring is
            // layer-major and contiguous; the image's engram_emb offsets need not be). This runs after
            // the fill's zeroing, so the copied embeddings survive; no other table touches these ranges.
            // SAFETY: the ring is the executor's own buffer, its worker joined (take_ready_prefetch),
            // and it stays allocated and untouched until the next launch.
            let ring = unsafe {
                std::slice::from_raw_parts(self.eg_ring.as_ptr() as *const u8, self.eg_ring.len() * 4)
            };
            for &(offset, e) in &tables.engram_emb {
                host[offset..offset + per].copy_from_slice(&ring[e * per..e * per + per]);
            }
        }
        self.timings.fill += since(start);
        Ok(counts)
    }

    /// The token-dependent half of a fill into host copy `k` (`fill_tokens`): `tok` and the Engram rows.
    /// Runs after `fill_with(.., with_tokens: false ..)` wrote the position-only tables into the same copy --
    /// the two sum to `fill` byte for byte. This is the half a host-Engram decode continuation can write only
    /// once the feeding step's samples are read, so it is what the split step defers (`enqueue_call`).
    #[allow(clippy::too_many_arguments)]
    fn fill_tokens_into(
        &mut self,
        py: Python<'_>,
        k: usize,
        shape: (usize, bool),
        rows: &StepRows,
        n: usize,
        tokens: &[i64],
        media_row: Option<usize>,
    ) -> PyResult<()> {
        let start = Instant::now();
        let tables = self
            .tables
            .get(&shape)
            .ok_or_else(|| PyValueError::new_err(format!("no tables of shape {shape:?}")))?;
        // SAFETY: the copy's earlier upload (`upload_pre`) reads it asynchronously; the pinned image is the
        // executor's and is not written again until this step's `upload_eg` is long done (`take_image`).
        let host = unsafe {
            self.image
                .host
                .bytes_mut(k * self.image.stride, tables.nbytes)
        };
        let model = &self.model;
        let rows = rows.view();
        let host_guards = engram_host_guards(py, &self.engram_host);
        let host_tables = engram_host_slices(&host_guards)?;
        let media = ds41::rebase_media(&self.media_spans, media_row);
        py.detach(|| ds41::fill_tokens(model, tables, host, &rows, n, Some(tokens), &host_tables, &media))
            .map_err(PyValueError::new_err)?;
        self.timings.fill += since(start);
        Ok(())
    }

    /// The step program's registers of a fill's counts (`_step_registers`), and the I/O registers.
    fn set_counts(&mut self, counts: &ds41::Counts) {
        let r = &mut self.registers;
        r[R_SPARSE] = u64::from(counts.sparse);
        r[R_CAND] = u64::from(counts.cand);
        r[R_IXC] = if counts.sparse { counts.ixc as u64 } else { 0 };
        for ratio in 0..2 {
            r[R_PFSEL[ratio]] = u64::from(counts.pfsel[ratio]);
            r[R_IX[ratio]] = counts.ix[ratio] as u64;
            r[R_PF[ratio]] = counts.pf[ratio] as u64;
            r[R_DENSE[ratio]] = u64::from(counts.dense[ratio]);
        }
        if std::env::var("RESIN_DS41_DEBUG_COUNTS").is_ok() {
            eprintln!(
                "[counts] sparse={} cand={} ixc={} ix=[{},{}] pf=[{},{}] radix={:?} dense={:?} | regs SPARSE={} CAND={} IXC={} IX0={} IX1={} PF0={} PF1={}",
                counts.sparse, counts.cand, counts.ixc, counts.ix[0], counts.ix[1],
                counts.pf[0], counts.pf[1], counts.pfsel, counts.dense,
                r[R_SPARSE], r[R_CAND], r[R_IXC], r[R_IX[0]], r[R_IX[1]], r[R_PF[0]], r[R_PF[1]]
            );
        }
    }

    /// The sampler's table: the rows' parameters, then `last` (`_sample_launch`).
    fn write_sample_table(&mut self, params: &[[f32; PARAMS]], last: i64) {
        // SAFETY: the pinned table is only read by a submit's upload_ring, which copies it at once; no submit runs
        // while the executor writes.
        let table = unsafe { self.sample_host.bytes_mut(0, self.sample_host.bytes) };
        table.fill(0);
        for (r, row) in params.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                let at = 4 * (r * PARAMS + j);
                table[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        let at = self.sample_last;
        table[at..at + 4].copy_from_slice(&(last as i32).to_le_bytes());
    }

    fn submit(
        &mut self,
        py: Python<'_>,
        steps: &[(Arc<step::Program>, usize)],
        name: &str,
    ) -> PyResult<()> {
        let registers = self.registers;
        self.submit_regs(py, steps, name, &registers)
    }

    /// `submit` with an explicit register file: the CP4 round's program carries its per-round values in a
    /// register array of its own (`CP4_REGISTERS`), written by the runner before the call, so the round's
    /// program is built once per geometry instead of once per round.
    fn submit_regs(
        &mut self,
        py: Python<'_>,
        steps: &[(Arc<step::Program>, usize)],
        name: &str,
        registers: &[u64],
    ) -> PyResult<()> {
        let glue = self.glue.get();
        let start = Instant::now();
        // Which program run this is: the count of native program runs so far, the same on every
        // rank that kept up with the driver. NOT the engine's step id (which the frontend logs as
        // `step N`): a prefill step is many program runs. Named on a bounded event wait that
        // expires (the runtime's thread-local wait context), so the error says what it was waiting
        // for rather than which slot. The context is thread-local and nothing clears it, so a wait
        // not preceded by a submit on this thread (an image upload taken early, the settle of the
        // previous call's verification) names the last program that ran -- at worst one program
        // off, and `?` before the first.
        let run = self.native_steps;
        let debug = self
            .debug_x_ffn
            .as_ref()
            .filter(|_| section_debug_on());
        if section_debug_on() {
            // Which sections this submit runs, and the registers that decide WHICH COLUMN the head gathers and the
            // sampler picks. The head's logits are all zeros after the 20k prefill and not after the 2k one, and
            // these are the three facts that separate the ways that can happen: a submit with no head section at
            // all (the runner's chunk plan said "not last"), a head_column whose R_COLUMN is a padding column, or
            // a head that wrote a different buffer.
            let names: Vec<&str> = steps
                .iter()
                .map(|(program, section)| program.sections()[*section].name.as_str())
                .collect();
            println!(
                "[submit {run} {name}] column {} sections [{}]",
                registers[R_COLUMN],
                names.join(" ")
            );
        }
        py.detach(|| {
            let steps: Vec<(&step::Program, usize)> = steps
                .iter()
                .map(|(program, section)| (program.as_ref(), *section))
                .collect();
            // SAFETY: the Python builder bound device allocations, the pinned host images, staging buffers and
            // sampler table that this executor keeps, and recipes and event slots of the loaded runtime.
            let mut stream = unsafe { step::CardStream::with_context(&glue.glue, name, run) };
            match debug {
                // A debug execution path: it changes step timing by design (a sync per section). Unset, the
                // production path below is byte-identical to what it was before this existed.
                Some((recipes, addresses, bytes, column, parts)) => section_debug(
                    &glue.glue,
                    &steps,
                    registers,
                    &mut stream,
                    recipes,
                    addresses,
                    *bytes,
                    *column,
                    parts,
                ),
                None => step::run_sequence(&steps, registers, &mut stream),
            }
        })
        .map_err(|error| post_accept(py, format!("DeepSeek step {name}: {}", error.message)))?;
        self.timings.submit += since(start);
        self.native_steps += 1;
        Ok(())
    }

    /// Record the finished step in the runtime's step ring, on EVERY rank (followers replay
    /// through `forward_step` / `enqueue_step` too). No log, at any level: ~36 steps/s is
    /// ~12 M lines a day per rank, and the log is not a database -- a per-step line was
    /// rejected for that. The ring is a few stores on the step path (no allocation, no lock,
    /// no formatting) and is read ON DEMAND only: the bounded wait's failure path puts its
    /// tail in the Error message, and `step_ring()` on the glue lets a diagnostic ask any rank
    /// for its last steps' collective counts without a restart.
    ///
    /// That read is the cross-rank hang discriminator. Two device hangs today had a ten-minute
    /// blind window, and the fact that separates "rank divergence" from "device fault" is
    /// whether the peers' collective index at the stall matches rank 1's. Every rank of a group
    /// issues the same collectives in the same order when they agree, so the ranks' last entries
    /// must carry equal counts: equal -> the device wedged; different -> the ranks diverged.
    ///
    /// `programs` is this executor's count of native program runs, NOT the engine's step id the
    /// frontend logs as `step N`: a prefill step is many program runs (one per chunk per row).
    /// The run count is the same on every rank that kept up with the driver. (The count
    /// advances only after a collective was *issued* successfully: a rank whose HCCL call failed
    /// shows a lower count, and its error is on its own line.)
    fn record_step(slf: &Bound<'_, Self>, kind: i32) {
        let this = slf.borrow();
        let glue = this.glue.get();
        glue.glue.step_ring_push(this.native_steps, kind);
    }
    fn io(&self, shape: (usize, bool), section: usize) -> PyResult<(Arc<step::Program>, usize)> {
        let shaped = &self.shapes[&shape];
        let at = shaped.io_sections[section].ok_or_else(|| {
            PyValueError::new_err(format!(
                "shape {shape:?} has no {} section",
                IO_SECTIONS[section]
            ))
        })?;
        Ok((Arc::clone(&shaped.io), at))
    }

    /// The step program's sections of layers `first` .. `last` - 1, with the embedding when `first` is 0 and the
    /// injection and head after them when `last` is the end (`_sections`); `logits`: None (no head), Some(None)
    /// (every column), Some(Some(c)) (column c, all-gathered alone with ranks).
    fn sections(
        &self,
        first: usize,
        last: usize,
        logits: Option<Option<usize>>,
        prefill: bool,
    ) -> Vec<usize> {
        let n = self.n_layers;
        let mut out = Vec::new();
        if first == 0 {
            out.push(0);
        }
        out.extend(1 + first..1 + last);
        if last == n {
            out.push(n + 1);
            match logits {
                None => {}
                Some(None) if prefill => out.push(n + 3),
                Some(_) => out.push(n + 2),
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    /// Queue a pass: the image upload (host copy `k`, `bytes`), the device tokens' copy (`device_tokens` of
    /// them), the step program's `sections`, and after them `then` (sampler, outputs).
    fn pass(
        &mut self,
        py: Python<'_>,
        k: usize,
        pass: &Pass,
        device_tokens: usize,
        before: &[(Arc<step::Program>, usize)],
        then: &[(Arc<step::Program>, usize)],
        name: &str,
    ) -> PyResult<()> {
        let (shaped, tables) = self.shape(pass.shape.0, pass.shape.1)?;
        let (step_program, nbytes) = (Arc::clone(&shaped.step), tables.nbytes);
        self.registers[R_IMAGE] = k as u64;
        self.registers[R_BYTES] = nbytes as u64;
        self.registers[R_TOKBYTES] = 4 * device_tokens as u64;
        let mut steps = vec![self.io(pass.shape, IO_UPLOAD)?];
        if device_tokens > 0 {
            steps.push(self.io(pass.shape, IO_TOKENS)?);
        }
        steps.extend(before.iter().map(|(p, s)| (Arc::clone(p), *s)));
        steps.extend(
            pass.sections
                .iter()
                .map(|&s| (Arc::clone(&step_program), s)),
        );
        steps.extend(then.iter().map(|(p, s)| (Arc::clone(p), *s)));
        self.image.used[k] = true;
        self.submit(py, &steps, name)
    }

    /// The next staging set, once the completion that holds its samples has read them.
    fn take_stage(&mut self, py: Python<'_>) -> PyResult<usize> {
        let k = self.stage_next;
        self.stage_next ^= 1;
        if let Some(owner) = self.stage_owner[k].take() {
            let open: Vec<Py<Ds41Completion>> = self
                .inflight
                .iter()
                .filter(|c| c.borrow(py).id == owner)
                .map(|c| c.clone_ref(py))
                .collect();
            for completion in open {
                Ds41Completion::finish(&completion.bind(py).clone(), py, self)?;
            }
            if let Some(verification) = self.verification.as_ref().map(|v| v.clone_ref(py))
                && verification.borrow(py).id == owner
            {
                Ds41Verification::settle(verification.bind(py), py, self)?;
            }
        }
        Ok(k)
    }

    /// Wait for a staging set's sample event. This is the sample/stage drain and counts in `output_wait`;
    /// a speculative step's draft cycle's waits count in `draft_wait` (`take_image_in`, the draft D2H).
    fn wait_stage(&mut self, py: Python<'_>, k: usize) -> PyResult<()> {
        let glue = self.glue.get();
        let (event, spin) = (self.stage_events + k as i32, self.spin_ns);
        let start = Instant::now();
        bounded_wait(
            py,
            &glue.glue,
            event,
            spin,
            "step samples",
            self.native_steps,
        )?;
        self.timings.output_wait += since(start);
        Ok(())
    }

    /// The first `n` columns' samples in staging set `k` (once its event is done).
    fn staged(&self, k: usize, n: usize) -> Outputs {
        let base = k * self.staging_stride;
        let s = self.sampled;
        Outputs {
            tokens: self.staging.words(base + s.tok, n),
            lp: self.staging.words(base + s.lp, n),
            top_ids: self.staging.words(base + s.top_idx, n * TOP),
            top_lp: self.staging.words(base + s.top_lp, n * TOP),
        }
    }

    /// The boundary of every sampled token: a row's token must be a token of the vocabulary before
    /// it enters a plan (the embedding gather of the next step consumes it without a check, and an
    /// out-of-vocabulary token there is a garbage embedding row at best and a crash at worst -- the
    /// production failure reached `hash_token` as `i32::MAX` at position 122141 of a decode row).
    /// See `sampling::outside_vocabulary`.
    ///
    /// A failed row is the request's failure, not the process's: this returns a plan error naming
    /// the rows (`_resin_failed_rows`), so the engine fails those requests and keeps serving.
    fn check_sampled(
        &self,
        tokens: &[i32],
        sources: &[&'static str],
        rows: &[usize],
        positions: &[i64],
    ) -> PyResult<()> {
        let tokens: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
        match sampling::outside_vocabulary(&tokens, sources, rows, positions, self.vocab) {
            None => Ok(()),
            Some((bad, rows)) => {
                log::error!(target: "resin::ds41", "a token outside the vocabulary: {bad}");
                Err(failed_rows(bad.to_string(), rows))
            }
        }
    }

    /// The sampler over a pass just queued (`sample_launched`): every column (`last` None) or column `last`, into
    /// a staging set; waits for it and reads the first `n` columns.
    fn sample_now(
        &mut self,
        py: Python<'_>,
        shape: (usize, bool),
        params: &[[f32; PARAMS]],
        last: Option<usize>,
        one_column: bool,
    ) -> PyResult<Outputs> {
        let k = self.take_stage(py)?;
        // the step gathered only column `last`: its sampler reads a one-column step's logits
        let table_last = if one_column {
            0
        } else {
            last.map_or(0, |c| c as i64)
        };
        self.write_sample_table(params, table_last);
        self.registers[R_STAGE] = k as u64;
        let section = match last {
            None => IO_SAMPLE,
            Some(_) if one_column => IO_SAMPLE_LAST,
            Some(_) => IO_SAMPLE_AT,
        };
        let steps = [self.io(shape, section)?, self.io(shape, IO_OUT)?];
        self.submit(py, &steps, "sample")?;
        self.wait_stage(py, k)?;
        Ok(self.staged(k, params.len()))
    }

    /// Record the samples of all but the newest `keep` enqueued steps in the context (`_harvest`); with `keep`
    /// 0, also the open speculative step's.
    fn harvest(&mut self, py: Python<'_>, keep: usize) -> PyResult<()> {
        while self.inflight.len() > keep {
            let completion = self.inflight[0].clone_ref(py);
            Ds41Completion::finish(&completion.bind(py).clone(), py, self)?;
        }
        if keep == 0
            && let Some(open) = self.verification.as_ref().map(|v| v.clone_ref(py))
        {
            Ds41Verification::settle(open.bind(py), py, self)?;
        }
        Ok(())
    }

    /// Settle every open step (the driver's Engine took their results before it released rows), then forget
    /// the sequences' Engram records.
    fn release_ids(&mut self, py: Python<'_>, ids: &[u64]) -> PyResult<()> {
        self.harvest(py, 0)?;
        self.context.borrow_mut(py).context.release(ids);
        Ok(())
    }

    /// `PagedCachePlan.from_plan`'s checks, and the top lists' length (`enqueue`'s checks).
    fn check_cache(&self, plan: &BatchPlan) -> PyResult<()> {
        let lookahead = self.decode_lookahead(plan.sequence_ids.len());
        check_paged_plan(plan, self.layout.get().inner_native(), lookahead as u64)
            .map_err(PyValueError::new_err)?;
        if plan
            .sampling_params
            .iter()
            .any(|p| p.logprobs && p.top_logprobs > TOP)
        {
            return Err(PyNotImplementedError::new_err(format!(
                "top_logprobs above {TOP}"
            )));
        }
        Ok(())
    }

    /// `forward`'s checks.
    fn check_plan(&self, plan: &BatchPlan) -> PyResult<()> {
        if plan.media.iter().any(Option::is_some) && !self.media_ok {
            return Err(PyNotImplementedError::new_err(
                "this runner has no vision tower; text prompts only",
            ));
        }
        if plan.needs_prompt_logprobs() && plan.phase != BatchPhase::Prefill {
            return Err(PyValueError::new_err(
                "prompt logprobs are scored by prefill plans",
            ));
        }
        self.check_cache(plan)?;
        let rows = plan.sequence_ids.len();
        if rows > self.max_batch_size {
            return Err(PyValueError::new_err(format!(
                "{rows} rows exceed {}",
                self.max_batch_size
            )));
        }
        let longest = (0..rows)
            .map(|r| {
                i64::from(plan.context_lengths[r] + plan.token_indptr[r + 1] - plan.token_indptr[r])
            })
            .max()
            .unwrap_or(0);
        // the lease, not the switch: after a runtime switch-off a row still sits under the KV the
        // Engine leased for the plan it was admitted with
        if longest + self.decode_lookahead(rows) > self.max_seq_len {
            return Err(PyValueError::new_err(format!(
                "a row exceeds {} positions",
                self.max_seq_len
            )));
        }
        Ok(())
    }

    /// `_decode_lookahead`: the positions the Engine leases past a decode row's token (none for steps of more
    /// than DSPARK_ROWS rows, and none while drafting is off).
    fn decode_lookahead(&self, rows: usize) -> i64 {
        // A follower takes the driver's lease from the step frame: its own switch is not the driver's
        // (`set_drafting` refuses on a follower), and the Engine's cache check requires a plan's block
        // table to be exactly the range the driver leased.
        self.frame_lease
            .unwrap_or_else(|| self.drafting.lease(rows))
    }

    /// `_speculating`: whether this decode step verifies drafts. The decision was made once for this
    /// call (`decide`): the policy's on the deciding rank, or the driver's replayed by a follower --
    /// a follower runs the step from the frame and never calls `decide`, so its decision arrives
    /// through `Drafting::decided`.
    fn speculating(&self, plan: &BatchPlan) -> bool {
        let decided = plan.phase == BatchPhase::Decode
            && !plan.needs_prompt_logprobs()
            && self.decided_here.or(self.drafting.decided).unwrap_or(false);
        if draft_trace_on() {
            let extra = self.draft_facts(&plan.sequence_ids);
            draft_trace(
                "speculating",
                self.native_steps,
                self.decided_here,
                self.drafting.decided,
                decided,
                &extra,
            );
        }
        decided
    }

    /// The decision line's columns beyond the two inputs and the answer -- `rows`, the fit's `ratio`, the
    /// acceptance's `tokens`, this rank's measured `p_ms`/`v_ms`, and the `probe` counter. `draft_trace` says
    /// what each one settles; this only formats them, and only a caller that already knows the trace is on
    /// calls it.
    fn draft_facts(&self, sequences: &[u64]) -> String {
        let rows = sequences.len();
        if rows == 0 {
            return "\t0\t-\t-\t-\t-\t-\t-".to_owned();
        }
        let costs = &self.choice.costs;
        let ratio = costs.verify(rows) / costs.plain(rows);
        let k = self.choice.k as f64;
        let tokens: f64 = sequences
            .iter()
            .map(|&s| 1.0 + self.choice.acceptance().expected(s).min(k))
            .sum();
        let table = self.choice.times.table();
        let bucket = self.choice.bucket(rows);
        let ms = |kind: Kind| {
            table
                .get(&(kind, bucket))
                .map_or_else(|| "-".to_owned(), |ms| format!("{ms:.3}"))
        };
        format!(
            "\t{rows}\t{ratio:.6}\t{tokens:.6}\t{}\t{}\t{}\t{}",
            ms(Kind::Plain),
            ms(Kind::Verify),
            self.choice.probe_left(),
            self.choice.recorded()
        )
    }

    /// The draft decision for this call: the policy's `speculate`, once a decode step, on the rank that
    /// decides. A follower takes the driver's decision with the call (`Replay::set_speculating`), so the
    /// ranks cannot draft different rows, and a step that scores prompt logprobs never drafts.
    ///
    /// THE PREVIOUS STEP IS SETTLED FIRST, AND THAT IS LOAD-BEARING. The policy reads the acceptance, which
    /// `verified` fills when a verify step settles -- and the settle is reached from three places with three
    /// different positions relative to this call: the step's own `harvest(0)` (after it), `Ds41Verification::result`
    /// when the caller reads its tokens between steps (before it), and `enqueue_call`'s explicit settle of a
    /// `Previous::Verify` (after it). Whichever happens is a property of the HOST's interleaving, not of the plan,
    /// so two ranks running the same plan could read the acceptance one record apart -- and did: a four-card boot
    /// showed rank 0 holding at run 728 exactly the value the other three reached at run 731, five times, in two
    /// independent boots, with the Engram trace proving the accepted-draft data agreed on all 1436 verify steps.
    /// A one-record phase difference is worth up to 0.26 tokens a row against a 2.026 threshold, and 23 % of steps
    /// sit inside that spread, so it could flip one rank's decision -- the same deadlock, rarer.
    ///
    /// SETTLE THE VERIFICATION, AND ONLY THE VERIFICATION. `harvest(py, 0)` would also finish every inflight
    /// completion, and that is not a detail: the host-Engram gather keeps a plain completion ALIVE with
    /// `harvest(1)` so it can read the feeding step's sample, and finishing it here took the run down with "a
    /// host-Engram continuation needs a feeding step's sample" after 28 steps -- with the per-step `wall` at
    /// 1802 ms against 13 ms, because the continuation path had degraded rather than settled. The acceptance comes
    /// from `verified`, which `settle` calls, so settling the open verification is exactly the work the read point
    /// needs and nothing else.
    ///
    /// `settle` is idempotent through `done`, so a verification the caller already read between steps costs
    /// nothing here, and one it did not is settled now -- which is the point: one defined read point on every rank
    /// instead of whatever the host's interleaving produced.
    ///
    /// TWO SIDE EFFECTS OF MOVING IT HERE, stated because neither is measured by a test. The settle now runs
    /// OUTSIDE the card gate (`on_card`), where it used to run inside a step's `gated` section. It launches
    /// nothing -- it waits on a stage event and reads a staging buffer -- so there is no correctness exposure, and
    /// it frees the gate for the duration of the wait, which should be neutral or better for the multi-model
    /// throughput mode; that mode has no test and no boot, so this is reasoning and not a measurement. And the
    /// VERIFY span that `measured_step` records is shorter by the `lead`+`gated` gap between this call and the old
    /// settle point -- tens to hundreds of microseconds against a ~30 ms verify step, and report-only now that no
    /// measurement decides anything. The plain span is unchanged: its `harvest(0)` was already after this point.
    fn decide(&mut self, py: Python<'_>, plan: &BatchPlan) -> PyResult<()> {
        self.decided_here = None;
        self.step_started = None;
        if plan.phase != BatchPhase::Decode {
            return Ok(());
        }
        if let Some(open) = self.verification.as_ref().map(|v| v.clone_ref(py)) {
            Ds41Verification::settle(open.bind(py), py, self)?;
        }
        // DRAIN, THEN DECIDE. `settle` queued the counts of every verify step that has finished; `apply` records
        // them and hands back the snapshot the decision is allowed to use -- one call, so the mutation point and
        // the read point are the same event and there is no ordering left to get wrong. A `Settled` has no public
        // constructor and no `Clone`, so a rank cannot decide on an acceptance that is missing a finished step.
        let rows = plan.sequence_ids.len();
        let mut decision = None;
        if !plan.needs_prompt_logprobs() {
            decision = self.drafting.deciding(rows);
            if decision.is_none() {
                let settled = self
                    .choice
                    .apply(&mut self.pending_acceptance, &plan.sequence_ids);
                decision = Some(self.choice.speculate(&settled));
            }
        }
        self.decided_here = decision;
        // The step's span does NOT start here: `start_step` starts it after this call, in each path that runs a
        // decode step, so a span is this step's own cost. The harvest above settles the PREVIOUS step, which is
        // the same wait `start_step` was placed after -- so the two do not double count.
        Ok(())
    }

    /// Start the span `measured_step` records: the step's own cost, from here (the previous step is settled)
    /// to the read of this step's samples. Called after the last `harvest`/`settle` of the previous step in
    /// every path that runs a decode step -- `forward_native`, `forward_call`'s speculative branch, and both
    /// branches of `enqueue_call` -- so the span is this step's and nothing else. `decide` only clears it.
    ///
    /// A step that does not measure (a prefill, a follower replaying the driver's decision) leaves it None,
    /// and `measured_step` is skipped for it.
    fn start_step(&mut self, plan: &BatchPlan) {
        if plan.phase != BatchPhase::Decode || self.drafting.decided.is_some() {
            return;
        }
        self.step_started = Some((Instant::now(), plan.sequence_ids.len()));
    }

    /// The draft policy's `measured` for one step: the span from `start_step` (after the previous step is
    /// settled) to the read of this step's samples, which is what waits for the device. That is the step's
    /// own cost: the previous step's device wait is behind the start and this step's is inside the span. The
    /// end still lands in the NEXT call (the read is the next `harvest`/`settle`), so the span also carries
    /// the engine's work between the two calls -- small, and it was the double count, not this, that made a
    /// span 1.7-2x the step it measures.
    ///
    /// The lag is NOT identical for the two kinds, and the condition matters: a verification is settled
    /// by the next call's `harvest(0)`, while a plain completion is kept alive (`harvest(1)`) when the
    /// host Engram gather needs its sample -- so with `engram="card"` a plain step's span covers two
    /// calls and its rate reads about half. THAT WOULD BIAS A POLICY THAT DECIDED FROM IT, and this one
    /// cannot: `rates` and `probe_after` read the fitted costs, not `times` (`draft_choice.rs`'s module
    /// doc). Read the bias as a property of this number, not of the decision. With `engram="host"` (the
    /// deployment shape) a plain continuation harvests at 0 as well, and the two kinds are alike. Only
    /// the rank that decides records a measurement.
    fn measured_step(&mut self, kind: Kind, rows: usize, started: Instant) {
        if self.drafting.decided.is_some() {
            return;
        }
        self.choice
            .measured(kind, rows, started.elapsed().as_secs_f64() * 1e3);
    }

    /// When this call's step was submitted (`decide`): what a completion or a verification records
    /// its own cost from.
    fn step_submitted(&self) -> Instant {
        self.step_started.map_or_else(Instant::now, |(at, _)| at)
    }

    /// The drafting and verify rows of one speculative step: every row's cache blocks, its Engram `before`
    /// (under one context borrow, `befores`), then both `StepRows` pushes. `starts` is each row's anchor
    /// position. A verification continuation must call this AFTER its `settle` (whose `seen` commits the
    /// accepted drafts `before` reads); a fresh plan's or a plain continuation's rows may run BEFORE the wait
    /// for the previous step's samples, since `before` reads tokens the context already holds -- so the host
    /// scan overlaps that wait instead of following it.
    fn speculate_rows(
        &self,
        py: Python<'_>,
        plan: &BatchPlan,
        starts: &[i64],
        width: usize,
    ) -> PyResult<(StepRows, StepRows)> {
        let b = plan.sequence_ids.len();
        let blocks: Vec<Blocks> = (0..b)
            .map(|r| self.blocks(plan, r))
            .collect::<PyResult<_>>()?;
        let rows: Vec<(u64, i64, &Blocks)> = plan
            .sequence_ids
            .iter()
            .enumerate()
            .map(|(r, &sequence)| (sequence, starts[r], &blocks[r]))
            .collect();
        let befores = self.befores(py, &rows, "speculate")?;
        let (mut drafting, mut verify) = (StepRows::new(), StepRows::new());
        for r in 0..b {
            let blocks = &blocks[r];
            for (rows, column, real) in [
                (&mut drafting, 0, 1),
                (&mut verify, (r * width) as i64, width as i64),
            ] {
                rows.push(
                    column,
                    starts[r],
                    real,
                    blocks.first,
                    &blocks.window,
                    &blocks.ids,
                    &blocks.history,
                    &befores[r],
                );
            }
        }
        Ok((drafting, verify))
    }

    #[allow(clippy::needless_range_loop)] // rows index several parallel tables
    /// `_speculate`: one speculative decode step. DSpark drafts from each row's anchor (at position `starts`, not
    /// yet processed); the target step's position tables are written while the device drafts; then one target
    /// step over [anchor, drafts] at starts .. starts + K, every column sampled.
    ///
    /// THE ORDER, AND WHY IT IS THIS ONE. The draft's anchors come from the previous verification's samples
    /// (when this step continues one), so the draft cannot be submitted before `settle`; its `before` must also
    /// follow the settle, whose `seen` commits the accepted drafts the next Engram window hashes. The VERIFY
    /// step's position tables depend on nothing the draft produces, so they are filled and their host copy
    /// taken BEFORE the draft is submitted: the draft's device work then runs under that fill and the verify
    /// upload, and the draft D2H lands on a device that has been busy longer.
    fn speculate(
        &mut self,
        py: Python<'_>,
        slf: &Py<Self>,
        plan: &BatchPlan,
        starts: Vec<i64>,
        anchors: Vec<i64>,
        rows: (StepRows, StepRows),
    ) -> PyResult<Py<Ds41Verification>> {
        let b = plan.sequence_ids.len();
        let k_drafts = self.draft_tokens.max(0) as usize;
        let width = k_drafts + 1;
        let block = self
            .draft
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("speculative steps need DSpark"))?
            .settings
            .block;
        if b == 0 || b > self.dspark_rows {
            return Err(PyValueError::new_err(format!(
                "drafts need 1 to {} rows",
                self.dspark_rows
            )));
        }
        // Both fills below are decode-shaped: the verify rows are concatenated (`column = r *
        // width`), so a `Rows` index *is* the plan row and the mask must not be rebased - hence
        // the `None` at the verify fill. (A prefill row's `Some(r)` cannot leak here: the mask row
        // is an argument to every fill, not a field that the last pass leaves set.) The drafting
        // fill takes no media at all - `ds41::fill_draft` has no mask - which is recorded, not
        // fixed: it is the one fill that still does not know about images.
        let (drafting, verify) = rows;
        let positions: Vec<i64> = starts
            .iter()
            .flat_map(|&p| (0..width as i64).map(move |j| p + j))
            .collect();
        // the boundary: each row's anchor is a token of the vocabulary (it becomes the draft step's
        // first token and the Markov head's `prev`, and the verify commits it as the row's own)
        {
            let flat: Vec<i32> = anchors.iter().map(|&a| a as i32).collect();
            let which: Vec<&'static str> = vec!["anchor"; anchors.len()];
            let rows: Vec<usize> = (0..b).collect();
            self.check_sampled(&flat, &which, &rows, &starts)?;
        }
        // THE TARGET STEP'S POSITION TABLES FIRST: they depend on nothing the draft produces (the positions
        // and the cache blocks), so filling them and taking their host copy ahead of the draft submit gives
        // the device the draft to run while the host fills and uploads them. The draft's own fill and submit
        // follow; the verify tokens and the verify pass still wait for the drafts.
        let tv = self.bucket(b * width, false)?;
        let k2 = self.take_image_in(py, true)?;
        let counts = self.fill_with(py, k2, (tv, false), &verify, &positions, None, false, false, None)?;
        // the drafts
        let td = self.bucket(b * block, false)?;
        let k = self.take_image_in(py, true)?;
        {
            let draft = self.draft.as_ref().expect("checked above");
            let tables = &self.tables[&(td, false)];
            let cs0 = self.cs[0].bind(py).readonly();
            let cs1 = self.cs[1].bind(py).readonly();
            let cs_all = [cs0.as_slice()?, cs1.as_slice()?];
            // SAFETY: host copy k's last upload is done (take_image_in), and no device copy reads it until this step's.
            let host = unsafe {
                self.image
                    .host
                    .bytes_mut(k * self.image.stride, tables.nbytes)
            };
            let start = Instant::now();
            let (model, rows, settings) = (&self.model, drafting.view(), draft.settings);
            py.detach(|| {
                ds41::fill_draft(
                    model, tables, host, &rows, &anchors, settings, cs_all, &self.media_spans,
                )
            })
                .map_err(PyValueError::new_err)?;
            self.timings.fill += since(start);
        }
        let program = Arc::clone(&self.draft.as_ref().expect("checked above").programs[&td]);
        self.registers[R_IMAGE] = k as u64;
        self.registers[R_BYTES] = self.tables[&(td, false)].nbytes as u64;
        self.registers[0] = b as u64; // the draft program's register: its rows
        self.registers[R_TOKBYTES] = (4 * block * b) as u64;
        let steps = [
            self.io((td, false), IO_UPLOAD)?,
            (program, 0),
            self.io((td, false), IO_DRAFT_OUT)?,
        ];
        self.image.used[k] = true;
        self.submit(py, &steps, "draft")?;
        let drafts = {
            let draft = self.draft.as_ref().expect("checked above");
            let glue = self.glue.get();
            let (event, spin) = (draft.event, self.spin_ns);
            let start = Instant::now();
            bounded_wait(
                py,
                &glue.glue,
                event,
                spin,
                "draft block",
                self.native_steps,
            )?;
            self.timings.draft_wait += since(start);
            // (block, rows): the rows' drafts interleaved
            let out: Vec<i32> = draft.host.words(0, block * b);
            (0..b)
                .map(|r| {
                    (0..k_drafts)
                        .map(|i| i64::from(out[i * b + r]))
                        .collect::<Vec<i64>>()
                })
                .collect::<Vec<_>>()
        };
        let tokens: Vec<i64> = (0..b)
            .flat_map(|r| std::iter::once(anchors[r]).chain(drafts[r].iter().copied()))
            .collect();
        {
            let tables = &self.tables[&(tv, false)];
            // SAFETY: as for the positions' fill: host copy k2 is this step's, not uploaded yet.
            let host = unsafe {
                self.image
                    .host
                    .bytes_mut(k2 * self.image.stride, tables.nbytes)
            };
            let start = Instant::now();
            let (model, rows) = (&self.model, verify.view());
            let host_guards = engram_host_guards(py, &self.engram_host);
            let host_tables = engram_host_slices(&host_guards)?;
            py.detach(|| {
                ds41::fill_tokens(model, tables, host, &rows, b * width, Some(&tokens), &host_tables, &self.media_spans)
            })
            .map_err(|error| post_accept(py, error))?;
            self.timings.fill += since(start);
        }
        self.set_counts(&counts);
        self.registers[R_COLUMN] = 0;
        self.registers[R_MEDIA] = u64::from(self.media_splice);
        let pass = Pass {
            shape: (tv, false),
            sections: self.sections(0, self.n_layers, Some(None), false),
        };
        self.pass(py, k2, &pass, 0, &[], &[], "verify")?;
        // each column samples with its own position's uniform; `params` (column 0 of each row) scores the rows
        let columns = self.params_at(plan, &starts, width)?;
        let params: Vec<[f32; PARAMS]> = columns.iter().step_by(width).copied().collect();
        let stage = self.take_stage(py)?;
        self.write_sample_table(&columns, 0);
        self.registers[R_STAGE] = stage as u64;
        let steps = [
            self.io((tv, false), IO_SAMPLE)?,
            self.io((tv, false), IO_OUT)?,
        ];
        self.submit(py, &steps, "verify sample")?;
        let id = self.next_id;
        self.next_id += 1;
        self.stage_owner[stage] = Some(id);
        let verification = Py::new(
            py,
            Ds41Verification {
                executor: slf.clone_ref(py),
                id,
                stage,
                params,
                scores: plan.needs_logprobs(),
                sequences: plan.sequence_ids.clone(),
                starts,
                anchors,
                drafts,
                started: self.step_submitted(),
                done: None,
            },
        )?;
        self.verification = Some(verification.clone_ref(py));
        Ok(verification)
    }

    fn output(
        &self,
        py: Python<'_>,
        plan: &BatchPlan,
        params: &[[f32; PARAMS]],
        out: &Outputs,
        prompt: Option<crate::output::PromptColumns>,
    ) -> PyResult<Py<ForwardOutput>> {
        let n = out.tokens.len();
        let token_ids = out.tokens.iter().map(|&t| t as u32).collect();
        let indptr = (0..=n as u32).collect();
        let (scores, top) = if plan.needs_logprobs() {
            let (s, t) = score_columns(params, &vec![1; n], &out.lp, &out.top_ids, &out.top_lp);
            (Some(s), t)
        } else {
            (None, None)
        };
        Py::new(
            py,
            ForwardOutput::native_with_prompt(py, token_ids, indptr, scores, top, prompt)?,
        )
    }

    /// Score positions `which` of `request` (columns `which - start` of the chunk just queued, whose head made
    /// every column's logits) into `out` (`_Scorer.add`): their logits come back in batches of up to the score
    /// buffer's columns, each a run of consecutive columns, and are scored on the host.
    #[allow(clippy::too_many_arguments)]
    fn score_chunk(
        &mut self,
        py: Python<'_>,
        shape: (usize, bool),
        request: &ScoreRequest,
        which: &[usize],
        start: usize,
        out: &mut [Scored],
    ) -> PyResult<()> {
        let side = self.scoring.as_ref().ok_or_else(|| {
            PyNotImplementedError::new_err("prompt logprobs need the score buffer")
        })?;
        let (cap, vocab, ranks, stride, event) = (
            side.columns,
            side.vocab,
            side.ranks,
            side.stride,
            side.event,
        );
        // the scored columns of the chunk, in order, each with the request positions it scores
        let mut columns: Vec<(usize, Vec<usize>)> = Vec::new();
        for &k in which {
            let c = request.positions[k] - start;
            match columns.iter_mut().find(|(col, _)| *col == c) {
                Some((_, ks)) => ks.push(k),
                None => columns.push((c, vec![k])),
            }
        }
        columns.sort_by_key(|(c, _)| *c);
        let mut at = 0;
        while at < columns.len() {
            // a run of consecutive columns, at most `cap` of them
            let first = columns[at].0;
            let mut end = at + 1;
            while end < columns.len() && end - at < cap && columns[end].0 == columns[end - 1].0 + 1
            {
                end += 1;
            }
            let n = end - at;
            self.registers[R_SCORE_COL] = first as u64;
            self.registers[R_SCORE_BYTES] = (4 * n * vocab) as u64;
            self.registers[R_SCORE_ELEMS] = (n * vocab) as u64;
            let steps = [
                self.io(shape, IO_GATHER_SCORES)?,
                self.io(shape, IO_SCORES)?,
            ];
            self.submit(py, &steps, "scores")?;
            let glue = self.glue.get();
            let spin = self.spin_ns;
            let start_wait = Instant::now();
            bounded_wait(
                py,
                &glue.glue,
                event,
                spin,
                "score columns",
                self.native_steps,
            )?;
            self.timings.output_wait += since(start_wait);
            let side = self.scoring.as_ref().expect("checked above");
            for (i, (_, ks)) in columns[at..end].iter().enumerate() {
                // the column's logits over the whole vocabulary: each rank's part in rank order
                let mut z = Vec::with_capacity(ranks * vocab);
                for r in 0..ranks {
                    z.extend(side.host.words::<f32>(r * stride + 4 * i * vocab, vocab));
                }
                for &k in ks {
                    out[k] = score_position(&z, &request.targets[k], request.tops[k]);
                }
            }
            at = end;
        }
        Ok(())
    }

    /// A synchronous step: every prefill row in order, or one decode step.
    fn forward_native(&mut self, py: Python<'_>, plan: &BatchPlan) -> PyResult<Py<ForwardOutput>> {
        let checked = self.check_plan(plan);
        self.gated(py, checked)?;
        self.harvest(py, 0)?;
        self.start_step(plan);
        let params = self.params(plan)?;
        let mut out = Outputs::empty();
        let mut prompt = None;
        if plan.phase == BatchPhase::Prefill {
            let requests = if plan.needs_prompt_logprobs() {
                score_requests(plan, self.vocab)
            } else {
                (0..plan.sequence_ids.len()).map(|_| None).collect()
            };
            let mut scored = Vec::new();
            for r in 0..plan.sequence_ids.len() {
                let mut row = requests[r]
                    .as_ref()
                    .map(|request| vec![Scored::default(); request.positions.len()]);
                out.extend(self.prefill_row(
                    py,
                    plan,
                    r,
                    &params[r..r + 1],
                    requests[r].as_ref(),
                    row.as_deref_mut(),
                )?);
                scored.extend(row);
            }
            prompt = plan
                .needs_prompt_logprobs()
                .then(|| prompt_columns(plan, &scored));
        } else {
            let n = plan.sequence_ids.len();
            let positions: Vec<i64> = plan.context_lengths.iter().map(|&c| i64::from(c)).collect();
            let tokens: Vec<i64> = plan.token_ids.iter().map(|&t| i64::from(t)).collect();
            let (_, t) = self.decode_pass(py, plan, &positions, Some(&tokens))?;
            out = self.sample_now(py, (t, false), &params, None, false)?;
            debug_assert_eq!(out.tokens.len(), n);
            // the boundary: each row's sampled token is a token of the vocabulary
            let rows: Vec<usize> = (0..n).collect();
            let which: Vec<&'static str> = vec!["sampled"; out.tokens.len()];
            self.check_sampled(&out.tokens, &which, &rows, &positions)?;
            // the synchronous plain step's cost, for the draft policy: this call's span, to here
            if let Some((started, rows)) = self.step_started {
                self.measured_step(Kind::Plain, rows, started);
            }
        }
        self.output(py, plan, &params, &out, prompt)
    }

    #[allow(clippy::needless_range_loop)] // rows index several parallel tables
    /// Fill and queue a decode pass of every row of `plan` at `positions` (`tokens` None: the device's, the
    /// previous step's samples); records host tokens in the context. Returns (host copy, bucket).
    fn decode_pass(
        &mut self,
        py: Python<'_>,
        plan: &BatchPlan,
        positions: &[i64],
        tokens: Option<&[i64]>,
    ) -> PyResult<(usize, usize)> {
        let split = self.decode_head(py, plan, positions, tokens, None)?;
        let (k, t) = (split.k, split.t);
        split.tail(self, py, plan, tokens.as_deref(), &[])?;
        Ok((k, t))
    }

    /// The first half of a decode pass: the checks, the rows, host copy `k` and its fill. With `split` None
    /// the fill is whole (`with_tokens` when the host has the tokens) and nothing is submitted -- the caller's
    /// `tail` runs the one pass every decode path ran before, so the unsplit path is byte for byte what
    /// `decode_pass` was. With `split = Some(first_eg)` (`first_eg > 0`) the fill is POSITION-ONLY and the
    /// step's head is submitted here: `[upload_pre, IO_TOKENS, embed, layers 0 .. first_eg)`, the last launch
    /// being the layer before the first one that reads the Engram rows. `IO_TOKENS` copies the device's own
    /// sampled token (`tok_out`, written by the feeding step's sampler) into `tok` before the embed reads it,
    /// because `tok` belongs to the tail's `upload_eg` in a host-token step. The token tables (`tok`, the
    /// `eg.{layer}` rows) are written into copy `k` by `tail` once the tokens are known, and uploaded there
    /// (`upload_eg`) on the same stream -- a `synMemCopyAsync` on the context's one stream, ahead of the first
    /// launch that reads them (rewriting `tok` with the identical staged token).
    ///
    /// WHO USES THE SPLIT, AND WHY IT IS SAFE ACROSS RANKS. One caller: a decode continuation with the host
    /// Engram (`enqueue_call`), whose fill needs the feeding step's sampled token and so waited for it before
    /// any of the step was issued -- the device idle through the fill (0.9 ms at bs1) and the completion's
    /// bookkeeping. The split point is a CONSTANT of the model (its first Engram layer), not a value the step
    /// decides, so every rank of a tensor-parallel replica walks the same two programs and issues the same
    /// collectives in the same order; the split adds one `tail_all_reduce` (the end-of-burst marker of the
    /// first program, `step.rs`'s `walk_sequence`), which every rank issues alike. The gate (`gated`) still
    /// precedes the first submit, so no rank enters the head's collectives before every rank is ready.
    #[allow(clippy::needless_range_loop)] // rows index several parallel tables
    fn decode_head(
        &mut self,
        py: Python<'_>,
        plan: &BatchPlan,
        positions: &[i64],
        tokens: Option<&[i64]>,
        split: Option<usize>,
    ) -> PyResult<SplitDecode> {
        let n = plan.sequence_ids.len();
        if positions.iter().any(|&p| p + 1 > self.max_seq_len) {
            return Err(PyValueError::new_err(format!(
                "a row exceeds {} positions",
                self.max_seq_len
            )));
        }
        let t = self.bucket(n, false)?;
        let mut rows = StepRows::new();
        // the boundary of the step's input tokens: a row's token goes into the embed gather unchecked
        if let Some(tokens) = tokens {
            let which: Vec<&str> = vec!["the plan"; tokens.len()];
            let rows: Vec<usize> = (0..n).collect();
            self.check_sampled(
                &tokens.iter().map(|&t| t as i32).collect::<Vec<_>>(),
                &which,
                &rows,
                positions,
            )?;
        }
        for r in 0..n {
            let blocks = self.blocks(plan, r)?;
            let before = self.before(py, plan.sequence_ids[r], positions[r], &blocks, "decode")?;
            rows.push(
                r as i64,
                positions[r],
                1,
                blocks.first,
                &blocks.window,
                &blocks.ids,
                &blocks.history,
                &before,
            );
        }
        let k = self.take_image(py)?;
        let counts = match split {
            None => self.fill(py, k, (t, false), &rows, positions, tokens, None)?,
            // position-only: the token tables are `tail`'s, once the tokens are known
            Some(_) => self.fill_with(py, k, (t, false), &rows, positions, None, false, false, None)?,
        };
        self.set_counts(&counts);
        self.registers[R_COLUMN] = 0;
        self.registers[R_MEDIA] = u64::from(self.media_splice);
        if let Some(first_eg) = split {
            // the step's head: the position-only upload, then the embedding and the layers before the first
            // Engram layer (the one whose `eg` launch reads `eg.{layer}`). `sections(0, first_eg)` is the embed
            // plus layers 0 .. first_eg - 1.
            let (step_program, nbytes) = {
                let shaped = &self.shapes[&(t, false)];
                (Arc::clone(&shaped.step), self.tables[&(t, false)].nbytes)
            };
            self.registers[R_IMAGE] = k as u64;
            self.registers[R_BYTES] = nbytes as u64;
            // THE EMBED READS `tok`, AND IN A HOST-TOKEN STEP `tok` IS `upload_eg`'S (THE TAIL'S): the head
            // copies the DEVICE's sampled token into `tok` first (`IO_TOKENS`, the copy the device-token path
            // runs), so the embed embeds THIS step's token rather than the previous step's -- which is what
            // made the split's logits wrong (tokens diverged at index 2 in plain steps and stuttered).
            self.registers[R_TOKBYTES] = (4 * n) as u64;
            let head = Pass {
                shape: (t, false),
                sections: self.sections(0, first_eg, None, false),
            };
            let mut steps = vec![
                self.io(head.shape, IO_UPLOAD_PRE)?,
                self.io(head.shape, IO_TOKENS)?,
            ];
            steps.extend(
                head.sections
                    .iter()
                    .map(|&s| (Arc::clone(&step_program), s)),
            );
            self.image.used[k] = true;
            self.submit(py, &steps, "decode_head")?;
        }
        Ok(SplitDecode {
            k,
            t,
            n,
            split,
            rows,
        })
    }

    /// One prefill row in chunks of up to `tmax` tokens, every layer over every column; returns its last
    /// chunk's sample.
    fn prefill_row(
        &mut self,
        py: Python<'_>,
        plan: &BatchPlan,
        r: usize,
        params: &[[f32; PARAMS]],
        request: Option<&ScoreRequest>,
        mut scored: Option<&mut [Scored]>,
    ) -> PyResult<Outputs> {
        let sequence = plan.sequence_ids[r];
        let ids: Vec<i64> = plan.token_ids
            [plan.token_indptr[r] as usize..plan.token_indptr[r + 1] as usize]
            .iter()
            .map(|&t| i64::from(t))
            .collect();
        let pos0 = i64::from(plan.context_lengths[r]);
        // this row's splice, if the runner prepared one for it. Its uploads go into the row's
        // OWN pass, ahead of the step program in the same `run_sequence` - never a submit of
        // their own: the runtime's stream is thread-local and the server submits steps from more
        // than one thread, so a separate submit is unordered against the pass and a row of a
        // multi-row step read the previous row's features (measured: cross-row colour bleed).
        let splice = self.media_splices.iter().find(|(row, _)| *row == r)
            .map(|(_, program)| Arc::clone(program));
        self.media_splice = splice.is_some();
        let splices: Vec<(Arc<step::Program>, usize)> = splice
            .map(|program| vec![(program, 0usize)])
            .unwrap_or_default();
        let blocks = self.blocks(plan, r)?;
        let mut sampled = None;
        let mut s = 0;
        while s < ids.len() {
            let chunk = &ids[s..(s + self.tmax).min(ids.len())];
            let p = pos0 + s as i64;
            let last = s + chunk.len() >= ids.len();
            let n = chunk.len();
            let before = self.before(py, sequence, p, &blocks, "prefill")?;
            let mut rows = StepRows::new();
            rows.push(
                0,
                p,
                n as i64,
                blocks.first,
                &blocks.window,
                &blocks.ids,
                &blocks.history,
                &before,
            );
            let positions: Vec<i64> = (0..n as i64).map(|j| p + j).collect();
            // Predict the next chunk's Engram gather so it can overlap this chunk's device submit.
            let next_spec = self.prefetch_spec(py, plan, r, p + n as i64);
            // and its position-only tables (RESIN_DS41_PREP=1), into the copy that chunk will take
            let mut prep_spec = self.prep_spec(&ids, s, n, p)?;
            let t = self.bucket(n, true)?;
            let prepared = self.take_prep(sequence, p, n, t)?;
            let k = self.image_for(py, prepared)?;
            let counts = self.fill_with(
                py, k, (t, true), &rows, &positions, Some(chunk), true,
                prepared.is_some(), Some(r),
            )?;
            self.set_counts(&counts);
            // Launch the next chunk's gather now so it runs under this chunk's blocking submit.
            if let Some(spec) = next_spec {
                self.launch_prefetch(py, spec)?;
            }
            // and the next chunk's position-only tables, into the copy it will take
            if let Some(spec) = prep_spec.take() {
                self.launch_prep(py, self.image.next, &spec, sequence)?;
            }
            // the chunk's scored positions (`_Scorer.columns`): their columns need every column's logits
            let which: Vec<usize> = request.map_or(Vec::new(), |req| {
                (0..req.positions.len())
                    .filter(|&k| req.positions[k] >= s && req.positions[k] < s + n)
                    .collect()
            });
            let all = !which.is_empty();
            let logits = if all {
                Some(None)
            } else {
                last.then_some(Some(n - 1))
            };
            let column = last && !all && self.one_column;
            if section_debug_on() {
                // The chunk plan, per chunk: the three inputs to the sampled column. `n` real columns in a `t`
                // bucket, `last` whether this is the prompt's final chunk, `all` whether scored columns forced
                // every column's logits, `one_column` whether this rank group gathers a single column. The
                // sampled column is `n-1` only when all four line up; every other combination samples 0.
                println!(
                    "[prefill] n {n} bucket {t} last {last} all {all} one_column {} column {column}                          logits {logits:?}",
                    self.one_column
                );
            }
            self.registers[R_COLUMN] = (n - 1) as u64;
            self.registers[R_MEDIA] = u64::from(self.media_splice);
            let sections = self.sections(0, self.n_layers, logits, true);
            let pass = Pass {
                shape: (t, true),
                sections,
            };
            self.pass(py, k, &pass, 0, &splices, &[], "prefill")?;
            self.seen(py, sequence, p, chunk)?;
            if let (Some(req), Some(out)) = (request, scored.as_deref_mut())
                && all
            {
                self.score_chunk(py, (t, true), req, &which, s, out)?;
            }
            if last {
                let out = self.sample_now(py, (t, true), params, Some(n - 1), true)?;
                self.check_prefill_sample(&out, r, p + n as i64)?;
                sampled = Some(out);
            }
            s += n;
        }
        sampled.ok_or_else(|| PyValueError::new_err("a prefill row without tokens"))
    }

    /// The boundary check of a prefill row's first generated token, at the position it lands (the
    /// chunk's last column is `p + n - 1`; its sample is the token at `p + n`). Without this the
    /// token is only checked at the next decode step, as `the plan`, and the report names the wrong
    /// source and the wrong position.
    fn check_prefill_sample(&self, out: &Outputs, r: usize, position: i64) -> PyResult<()> {
        let sources: Vec<&'static str> = vec!["sampled"; out.tokens.len()];
        let rows: Vec<usize> = vec![r; out.tokens.len()];
        let positions = [position];
        self.check_sampled(&out.tokens, &sources, &rows, &positions)
    }
}

impl Drop for Ds41Executor {
    fn drop(&mut self) {
        // Join any in-flight prefetch worker before the ring buffer and mmap views it reads are freed.
        if let Some(slot) = self.eg_prefetch.take()
            && let Some(handle) = slot.handle
        {
            let _ = handle.join();
        }
        if let Some(prep) = self.pf_prep.take()
            && let Some(handle) = prep.handle
        {
            let _ = handle.join();
        }
    }
}

#[pymethods]
impl Ds41Executor {
    /// Queue one CP4 prefill round: its table upload, then the round program's sections in the order the
    /// plan gives them (``deepseek_v41/cp4.py::round_sections``). The round's collectives are inside the
    /// program, so their order is the program's -- one submission, no host round trips between the seam and
    /// the attention that reads it.
    /// The sampler over a CP4 round's compact logits: one column a row, read from the buffer the round's
    /// selected head filled (`HEAD_COLS` columns a rank, the sampled column in every lane). Returns the rows'
    /// sampled tokens and their logprobs, then the sampler's OWN top-k ids and logprobs -- all four from the same
    /// `staged()` host buffer, read after `wait_stage`, so the top arrays cost no extra transfer.
    fn cp4_sample(
        &mut self,
        py: Python<'_>,
        params: Vec<Vec<f32>>,
        rows: usize,
    ) -> PyResult<(Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>)> {
        let mut table = Vec::with_capacity(params.len());
        for row in &params {
            if row.len() != PARAMS {
                return Err(PyValueError::new_err(format!(
                    "a sampler row of {} parameters, not {PARAMS}",
                    row.len()
                )));
            }
            let mut fixed = [0.0f32; PARAMS];
            fixed.copy_from_slice(row);
            table.push(fixed);
        }
        if table.len() != rows {
            return Err(PyValueError::new_err(format!(
                "{} sampler rows for {rows} rows",
                table.len()
            )));
        }
        // the ONE-COLUMN sampler: its logits_all is declared (V_r, 1, ranks), so rank r's block is at
        // r * V_r -- which is exactly where a one-column all-gather writes it. The compact (HEAD_COLS)
        // sampler declares (V_r, HEAD_COLS, ranks), whose column 0 is at r * V_r * HEAD_COLS, so it would read
        // uninitialised memory for every rank but the first (that was the NaN).
        let out = self.sample_now(py, (1, false), &table, Some(0), true)?;
        // THE TOP ARRAYS COME FROM THE SAME `staged()` HOST BUFFER the tokens and logprobs do, read after
        // `wait_stage` -- so returning them costs NO transfer. Discarding them here (the old `Ok((out.tokens,
        // out.lp))`) is what made a `top_logprobs > 0` request fail validation above 8,192 tokens.
        Ok((out.tokens, out.lp, out.top_ids, out.top_lp))
    }

    fn cp4_pass(
        &mut self,
        py: Python<'_>,
        program: Bound<'_, GaudiProgram>,
        upload: Bound<'_, GaudiProgram>,
        sections: Vec<SectionArg>,
        name: &str,
        registers: Vec<u64>,
    ) -> PyResult<()> {
        let program = program.borrow().built()?;
        let upload = upload.borrow().built()?;
        let need = program.registers().max(upload.registers());
        if registers.len() < need {
            return Err(PyValueError::new_err(format!(
                "cp4_pass: {} registers for a program of {need}",
                registers.len()
            )));
        }
        let mut steps = vec![(Arc::clone(&upload), 0usize)];
        for section in &sections {
            steps.push((Arc::clone(&program), section_of(&program, section)?));
        }
        self.submit_regs(py, &steps, name, &registers)
    }

    #[classattr]
    const REGISTERS: usize = REGISTERS;
    #[classattr]
    const CP4_REGISTERS: usize = CP4_REGISTERS;
    #[classattr]
    const R_IMAGE: usize = R_IMAGE;
    #[classattr]
    const R_BYTES: usize = R_BYTES;
    #[classattr]
    const R_STAGE: usize = R_STAGE;
    #[classattr]
    const R_TOKBYTES: usize = R_TOKBYTES;
    #[classattr]
    const R_SCORE_COL: usize = R_SCORE_COL;
    #[classattr]
    const R_SCORE_BYTES: usize = R_SCORE_BYTES;
    #[classattr]
    const R_SCORE_ELEMS: usize = R_SCORE_ELEMS;

    /// `shapes`: per (columns, prefill) a dict of `step` and `io` (`GaudiProgram`s). `image`: (device table,
    /// pinned host copies, stride, first event slot); `staging`: (pinned
    /// sets, stride, first event slot, (tok, lp, top_idx, top_lp, bytes) offsets); `sample`: (pinned sampler
    /// table, offset of its `last`); `geometry`: (slab rows, WINDOW block rows, HISTORY block rows, WINDOW blocks
    /// per slab); `model`: a dict of the model's numbers.
    #[new]
    #[pyo3(signature = (*, glue, fill, context, layout, shapes, image, staging, sample, geometry, model, draft=None, scoring=None, media=false, debug_x_ffn=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        glue: Py<GaudiGlue>,
        fill: PyRef<'_, Ds41Fill>,
        context: Py<Ds41Context>,
        layout: Py<CacheLayout>,
        shapes: HashMap<(usize, bool), Bound<'_, PyDict>>,
        image: (u64, PyReadwriteArray1<'_, u8>, usize, i32),
        staging: StagingArgs<'_>,
        sample: (PyReadwriteArray1<'_, u8>, usize),
        geometry: (i64, i64, i64, i64),
        model: Bound<'_, PyDict>,
        draft: Option<Bound<'_, PyDict>>,
        scoring: Option<Bound<'_, PyDict>>,
        media: bool,
        // `(recipes, slot, bytes)`: `RESIN_DS41_SECTION_DEBUG`'s per-section `x_ffn` read (the field's comment)
        debug_x_ffn: Option<(Vec<i32>, Vec<u64>, usize, usize, Vec<(String, u64, u64, usize)>)>,
    ) -> PyResult<Self> {
        let scoring = match scoring {
            Some(d) => {
                let host = d
                    .get_item("host")?
                    .ok_or_else(|| PyValueError::new_err("scoring has no host"))?;
                let host = Pinned::new("scores", host.extract::<PyReadwriteArray1<'_, u8>>()?)?;
                let side = ScoreSide {
                    host,
                    stride: item(&d, "stride")?,
                    columns: item(&d, "columns")?,
                    vocab: item(&d, "vocab")?,
                    ranks: item(&d, "ranks")?,
                    event: item(&d, "event")?,
                };
                if side.ranks * side.stride > side.host.bytes
                    || 4 * side.columns * side.vocab > side.stride
                {
                    return Err(PyValueError::new_err("the score buffer is too small"));
                }
                Some(side)
            }
            None => None,
        };
        let draft = match draft {
            Some(d) => {
                let listed = d
                    .get_item("programs")?
                    .ok_or_else(|| PyValueError::new_err("draft has no programs"))?;
                let mut programs = HashMap::new();
                for (t, program) in listed.cast::<PyDict>()?.iter() {
                    let program = program.extract::<PyRef<'_, GaudiProgram>>()?.program()?;
                    programs.insert(t.extract::<usize>()?, program);
                }
                let host = d
                    .get_item("host")?
                    .ok_or_else(|| PyValueError::new_err("draft has no host"))?;
                let host = Pinned::new("drafts", host.extract::<PyReadwriteArray1<'_, u8>>()?)?;
                Some(DraftSide {
                    programs,
                    host,
                    event: item(&d, "event")?,
                    settings: ds41::Draft {
                        block: item(&d, "block")?,
                        noise: item(&d, "noise")?,
                        stages: item(&d, "stages")?,
                    },
                    stats: speculative::Stats::default(),
                })
            }
            None => None,
        };
        let (fill_model, fill_tables, cs, engram_host) = fill.parts(py);
        let mut built = HashMap::new();
        for (key, d) in &shapes {
            let program = |name: &str| -> PyResult<Arc<step::Program>> {
                let p: PyRef<'_, GaudiProgram> = d
                    .get_item(name)?
                    .ok_or_else(|| PyValueError::new_err(format!("shape {key:?} has no {name}")))?
                    .extract()?;
                p.program()
            };
            let (step_program, io) = (program("step")?, program("io")?);
            if io.registers() != REGISTERS || step_program.registers() > REGISTERS {
                return Err(PyValueError::new_err(format!(
                    "shape {key:?}'s programs take more than {REGISTERS} registers"
                )));
            }
            let tables = fill_tables
                .get(key)
                .ok_or_else(|| PyValueError::new_err(format!("the fill has no shape {key:?}")))?;
            if tables.nbytes > image.2 {
                return Err(PyValueError::new_err(format!(
                    "shape {key:?}'s tables of {} bytes exceed the host images",
                    tables.nbytes
                )));
            }
            let mut io_sections = [None; IO_SECTIONS.len()];
            for (k, name) in IO_SECTIONS.iter().enumerate() {
                io_sections[k] = io.sections().iter().position(|s| s.name == *name);
            }
            if io_sections[IO_UPLOAD].is_none() || io_sections[IO_OUT].is_none() {
                return Err(PyValueError::new_err(format!(
                    "shape {key:?}'s io program lacks upload or out"
                )));
            }
            built.insert(
                *key,
                Shaped {
                    step: step_program,
                    io,
                    io_sections,
                },
            );
        }
        let (device, host, stride, events) = image;
        let host = Pinned::at_least("image host copies", host, 2 * stride)?;
        let (staging_host, staging_stride, stage_events, (tok, lp, top_idx, top_lp, bytes)) =
            staging;
        let staging_host = Pinned::at_least("staging", staging_host, 2 * staging_stride)?;
        if bytes > staging_stride {
            return Err(PyValueError::new_err(
                "the sampler's outputs exceed a staging set",
            ));
        }
        let (sample_host, sample_last) = sample;
        let sample_host = Pinned::new("sampler table", sample_host)?;
        if sample_last + 4 > sample_host.bytes
            || 4 * PARAMS * item::<usize>(&model, "max_batch_size")? > sample_last
        {
            return Err(PyValueError::new_err("the sampler table is too small"));
        }
        let (slab_rows, window_block_rows, history_block_rows, window_per_slab) = geometry;
        let draft_tokens: i64 = item(&model, "draft_tokens")?;
        let dspark_rows: usize = item(&model, "dspark_rows")?;
        let max_batch_size: usize = item(&model, "max_batch_size")?;
        let decode_buckets: Vec<usize> = item(&model, "decode_buckets")?;
        // the policy buckets rows by the compiled decode shapes; a model that names none still needs one
        let decode_buckets = if decode_buckets.is_empty() {
            vec![max_batch_size.max(1)]
        } else {
            decode_buckets
        };
        // The draft policy: the module the qwen and glm paths use, unchanged. IT READS NO MEASUREMENT (see
        // `draft_choice.rs`'s module doc), so every rank of a tensor-parallel replica computes the same decision
        // from the same rows, acceptance and fit -- which is what keeps the ranks' collective counts equal. That
        // is now the ONLY thing that aligns them: `Drafting::decided` carries a decision to a follower only when
        // a native rank group is attached (`attach_ranks`), and this configuration does not attach one, so a
        // policy that read a rank-local time would diverge here with nothing to catch it. It did, on
        // 2026-12-14, and wedged the group.
        let choice = DraftChoice::new(
            draft_tokens.max(0) as usize,
            draft_step_costs(draft_tokens.max(0) as usize, max_batch_size),
            dspark_rows,
            0.0,
            &decode_buckets,
            Mode::Auto,
        );
        let engram_host_mode = item::<bool>(&model, "engram_host").unwrap_or(false);
        if engram_host_mode != !engram_host.is_empty() {
            return Err(PyValueError::new_err(
                "the engram_host flag and the host Engram tables must agree",
            ));
        }
        let prefill_buckets: Vec<usize> = item(&model, "prefill_buckets")?;
        Ok(Self {
            glue,
            model: fill_model,
            tables: fill_tables,
            cs,
            engram_host,
            engram_host_mode,
            eg_prefetch: None,
            eg_ring: Vec::new(),
            eg_prefetch_on: engram_host_mode
                && std::env::var("RESIN_DS41_PREFETCH").map(|v| v != "0").unwrap_or(true),
            pf_prep: None,
            pf_prep_on: std::env::var("RESIN_DS41_PREP").map(|v| v == "1").unwrap_or(false),
            context,
            media_spans: Vec::new(),
            media_splice: false,
            media_splices: Vec::new(),
            media_ok: media,
            shapes: built,
            layout,
            geometry: Geometry {
                slab_rows,
                window_block_rows,
                history_block_rows,
                window_per_slab,
            },
            image: Images::new(device, host, stride, events)?,
            staging: staging_host,
            staging_stride,
            stage_events,
            stage_next: 0,
            stage_owner: [None, None],
            sample_host,
            sample_last,
            sampled: Sampled {
                tok,
                lp,
                top_idx,
                top_lp,
            },
            vocab: item(&model, "vocab")?,
            n_layers: item(&model, "layers")?,
            prefill_buckets,
            decode_buckets,
            tmax: item(&model, "tmax")?,
            one_column: item(&model, "one_column")?,
            max_batch_size,
            max_seq_len: item(&model, "max_seq_len")?,
            draft_tokens,
            dspark_rows,
            drafting: ds41::Drafting {
                tokens: draft_tokens,
                rows: dspark_rows,
                on: true,
                decided: None,
            },
            engram_n: item(&model, "engram_n")?,
            first_engram: item(&model, "engram_first")?,
            spin_ns: item(&model, "spin_ns")?,
            registers: [0; REGISTERS],
            inflight: Vec::new(),
            next_id: 0,
            timings: Timings::default(),
            native_steps: 0,
            debug_x_ffn,
            draft,
            verification: None,
            continuations: 0,
            zero_accept: std::collections::BTreeMap::new(),
            last_timings: Timings::default(),
            choice,
            pending_acceptance: Vec::new(),
            decided_here: None,
            step_started: None,
            frame_lease: None,
            last_verify: None,
            ranks: None,
            scoring,
            card_gate: None,
        })
    }

    /// The Engram mask: ``spans`` is ``[(row, first, count)]``, the plan's row and the span's
    /// absolute prompt positions, one per image of **every** row's prompt - not only the images
    /// this chunk splices, because a later chunk's look-back reaches the earlier ones through the
    /// cache. The same list must be handed to every step of the prompt. This does **not** select
    /// the splicing embed graph; `set_splice` does.
    fn set_media(&mut self, spans: Vec<(usize, usize, usize)>) {
        self.media_spans = spans
            .into_iter()
            .filter(|(_, _, count)| *count > 0)
            .map(|(row, first, count)| (row, first as i64, (first + count) as i64))
            .collect();
    }

    /// No splice for any row of this step: a step that holds no part of an image (or a decode
    /// step) takes the plain embed graph, which is a copy. The mask may still be on - it is a
    /// separate thing - and without this the row would splice the previous row's features into
    /// its own columns.
    fn clear_splices(&mut self) {
        self.media_splices.clear();
        self.media_splice = false;
    }

    /// This step's splices by plan row. ``tables`` maps a plan row to ``(img_span, pinned host
    /// address, bytes)`` of its span table - the flat ``(3 * (MAX_SPANS + 1),)`` i32 array
    /// `rg_splice_f32` reads, in the **row's own** columns (a prefill row runs as its own pass
    /// at step column 0) with `off` into the packed feature block - and ``features`` maps it to
    /// ``(img, pinned host address, bytes)`` of its features, in the same order. For each row a
    /// two-op program uploads both from pinned memory; `prefill_row` runs it **inside the row's
    /// own pass**, ahead of the step program in the same `run_sequence`.
    fn set_media_splices(
        &mut self,
        tables: HashMap<usize, (u64, u64, u64)>,
        features: HashMap<usize, (u64, u64, u64)>,
    ) -> PyResult<()> {
        // One program per splicing row: its span table and its features, each uploaded from
        // PINNED host memory the runner keeps alive for the step (so the async copies have a
        // stable source), into `img_span` / `img`. `prefill_row` runs it inside the row's pass -
        // never as a submit of its own, because the runtime's stream is thread-local and the
        // server submits from more than one thread, so a separate submit is unordered against
        // the pass (measured: a row of a 4-row step read the previous row's features).
        let mut splices = Vec::with_capacity(tables.len());
        for (row, (span_dst, span_host, span_bytes)) in tables {
            let mut builder = step::Builder::new(REGISTERS);
            builder.section("splice").map_err(PyValueError::new_err)?;
            if let Some(&(dst, host, bytes)) = features.get(&row) {
                builder.push(step::Op::Upload {
                    dst: dst.into(),
                    host: host.into(),
                    bytes: bytes.into(),
                }).map_err(PyValueError::new_err)?;
            }
            builder.push(step::Op::Upload {
                dst: span_dst.into(),
                host: span_host.into(),
                bytes: span_bytes.into(),
            }).map_err(PyValueError::new_err)?;
            let program = builder.finish().map_err(PyValueError::new_err)?;
            splices.push((row, Arc::new(program)));
        }
        splices.sort_by_key(|(row, _)| *row);
        self.media_splices = splices;
        Ok(())
    }

    fn clear_media(&mut self) {
        self.media_spans.clear();
        self.clear_splices();
    }

    /// Runs of the native step programs so far.
    #[getter]
    fn native_steps(&self) -> u64 {
        self.native_steps
    }

    /// Host nanoseconds so far: fill, submit, image_wait, output_wait (the sample/stage drain), gate,
    /// announce, and draft_wait (a speculative step's table-image waits and draft D2H). Returned in that
    /// order with the new key last, so the TIMINGS line's existing key order is unchanged.
    #[getter]
    fn timings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self.timings;
        let out = PyDict::new(py);
        for (name, value) in [
            ("fill", t.fill),
            ("submit", t.submit),
            ("image_wait", t.image_wait),
            ("output_wait", t.output_wait),
            ("gate", t.gate),
            ("announce", t.announce),
            ("draft_wait", t.draft_wait),
        ] {
            out.set_item(name, value)?;
        }
        Ok(out)
    }

    /// The last verify step's rows, anchors and the drafts each row verified. The measurement
    /// harness prints these beside the step's time: issue #11 is a step that is too slow *and* a
    /// drafter that drafts token 0, and neither is visible from the outside without both.
    #[getter]
    fn last_verify(&self) -> Option<LastVerify> {
        self.last_verify.clone()
    }

    /// The run of consecutive verify steps at which every row accepted no draft, by rows
    /// (`zero_accept`). A dead drafter at b=1 raises no warning -- one row accepting nothing is
    /// routine -- so the run is where it shows.
    #[getter]
    fn zero_accept(&self) -> std::collections::BTreeMap<usize, u64> {
        self.zero_accept.clone()
    }

    /// The host time since the last verify step read its samples, per counter (ns). Every verify step
    /// reads its samples at one point (`Ds41Verification::settle`), so two consecutive reads bracket
    /// exactly one step's fills, submits and waits -- the terms a step's elapsed does not separate.
    fn host_delta(&mut self) -> [(&'static str, u64); 7] {
        let now = self.timings;
        let prev = std::mem::replace(&mut self.last_timings, now);
        [
            ("fill", now.fill.saturating_sub(prev.fill)),
            ("submit", now.submit.saturating_sub(prev.submit)),
            ("image_wait", now.image_wait.saturating_sub(prev.image_wait)),
            ("output_wait", now.output_wait.saturating_sub(prev.output_wait)),
            ("gate", now.gate.saturating_sub(prev.gate)),
            ("announce", now.announce.saturating_sub(prev.announce)),
            ("draft_wait", now.draft_wait.saturating_sub(prev.draft_wait)),
        ]
    }

    /// The verify steps' acceptance counters: (blocks, drafts, accepted, emitted).
    #[getter]
    fn speculation(&self) -> (u64, u64, u64, u64) {
        self.draft
            .as_ref()
            .map_or((0, 0, 0, 0), |d| d.stats.counts())
    }

    /// The runner's `metrics_snapshot` (the speculation counters), with no Python: the runner binds it.
    fn metrics_snapshot(&self) -> crate::metrics::RunnerMetrics {
        let (blocks, drafts, accepted, _) = self.speculation();
        crate::metrics::RunnerMetrics::speculation(drafts, accepted, blocks)
    }

    /// The draft policy's own view of the steps it measured: `(kind, bucket) -> (ms, samples)`, this rank's
    /// measurements (`DraftChoice::times`), which `measured_step` fills. It is NOT a benchmark, and it is NOT a
    /// decision input either: `DraftChoice::rates` and `probe_after` read the fitted `StepCosts` and never these,
    /// because a measurement is this rank's own and a rank-local input to the rank-global decision deadlocked a
    /// four-card boot (`draft_choice.rs`'s module doc). Read it to explain a run's drafting, and read it against
    /// the fit: a bucket whose measurement disagrees with the fit by more than the fit's ratio error is where a
    /// refit would come from.
    ///
    /// A step's span is its submission to the read of its samples -- what waits for the device -- and `ms`
    /// is the average the policy keeps (the first steps of a bucket equally, then the latest by `BETA`),
    /// with `samples` the steps that counted: a bucket's first step and its thousandth are both one row
    /// here, and only the count tells them apart. A spike run shorter than `SPIKE_RUN` is not counted at
    /// all, so a run of periodic spikes reports low.
    ///
    /// THE SPAN IS THE STEP'S OWN COST. `start_step` starts it after the previous step is settled,
    /// so the previous step's device wait is behind it and this step's is inside it
    /// (`measured_step`); the end still lands in the next call, so the span also carries the
    /// engine's work between the two calls. The one exception is `engram="card"`, where a plain
    /// completion is kept alive to `harvest(1)` and its span covers two calls. THE NUMBERS THIS
    /// ACCESSOR WAS FIRST READ WITH ARE THE BEFORE SIDE: one 16k bs1 DSpark run read 21.45 ms for a
    /// plain step and 54.11 ms for a verify -- 2.52x -- while its own steps were 12.9 and 27.6 ms
    /// (225 plain, 81 verify, from the same run's TIMINGS lines), 2.14x, because the span then
    /// started at the top of a call and carried the previous step's device wait as well. That
    /// double count made the ratio the policy compares about a fifth too high, which suppressed
    /// drafting; a run after the fix should read a ratio near the steps'. Read a bucket's number
    /// against the bucket of the same COLUMNS (see below), and against the same build's
    /// `step_seconds` or TIMINGS `wall` + `output_wait`.
    ///
    /// A `verify` bucket is keyed by its ROWS and its columns are `rows * (draft_tokens + 1)`, so the
    /// number to compare a `plain` bucket against is the plain bucket of that many columns, not of that
    /// many rows. Only the rank that decides records a measurement (a follower replays the driver's
    /// decision), and a run with drafting off still fills the `plain` buckets -- which is where a plain
    /// baseline for the same boot comes from.
    #[getter]
    fn draft_step_times(&self) -> std::collections::BTreeMap<(&'static str, usize), (f64, u64)> {
        self.choice
            .times
            .measured_steps()
            .into_iter()
            .map(|((kind, bucket), (ms, samples))| ((kind.name(), bucket), (ms, samples)))
            .collect()
    }

    /// The benchmark's fixed acceptance (`SpeculativeStats.benchmark_accepted_drafts`): every row accepts this
    /// many drafts (None: the samples decide).
    #[getter]
    fn fixed_acceptance(&self) -> Option<usize> {
        self.draft.as_ref().and_then(|d| d.stats.fixed)
    }

    #[setter]
    fn set_fixed_acceptance(&mut self, fixed: Option<usize>) -> PyResult<()> {
        if fixed.is_some_and(|f| f as i64 > self.draft_tokens) {
            return Err(PyValueError::new_err(
                "fixed acceptance must fit the drafts",
            ));
        }
        if let Some(draft) = self.draft.as_mut() {
            draft.stats.fixed = fixed;
        }
        if let Some(ranks) = self.ranks.as_mut() {
            ranks.fixed = fixed; // the followers take it from each call's frame
        }
        Ok(())
    }

    /// DSpark's switch: while it is on, a decode step of up to DSPARK_ROWS rows drafts and verifies; while it is
    /// off, every decode step decodes one token a row and expects no lookahead lease (the Engine's
    /// `max_speculative_rows` must change with it). Plain steps keep the drafter's state current, so drafts are
    /// good again right after the switch goes back on. Switch it only between steps.
    #[getter]
    fn drafting(&self) -> bool {
        self.drafting.on && self.drafting.tokens > 0
    }

    #[setter]
    fn set_drafting(&mut self, on: bool) -> PyResult<()> {
        if on && self.draft.is_none() {
            return Err(PyValueError::new_err(
                "drafting needs DSpark (a runner with draft_tokens)",
            ));
        }
        if !self.inflight.is_empty() || self.verification.is_some() {
            return Err(PyValueError::new_err(
                "switch drafting between steps: a step is still open",
            ));
        }
        self.drafting.on = on;
        Ok(())
    }

    /// Enqueued steps that continued the previous one.
    #[getter]
    fn continuations(&self) -> u64 {
        self.continuations
    }

    /// Forget released sequences (their Engram records; their blocks' records stay).
    fn release(&mut self, py: Python<'_>, sequence_ids: Vec<u64>) -> PyResult<()> {
        if let Some(ranks) = self.ranks.as_ref() {
            self.timings.announce +=
                ranks.announce(py, OP_RELEASE, None, false, false, 0, &sequence_ids)?;
        }
        self.release_ids(py, &sequence_ids)
    }

    /// The Engine's synchronous step: prefill chunks, a decode step or a speculative step. With ranks, the driver
    /// sends the call to the followers first.
    fn forward(
        slf: Bound<'_, Self>,
        py: Python<'_>,
        plan: Bound<'_, BatchPlan>,
    ) -> PyResult<Py<PyAny>> {
        // the draft decision, once a step, before the driver announces it to the followers
        slf.borrow_mut().decide(py, plan.get())?;
        slf.borrow_mut().lead(py, OP_FORWARD, plan.get(), None)?;
        let out = Self::forward_step(&slf, py, plan);
        if let Some(ranks) = slf.borrow_mut().ranks.as_mut() {
            ranks.led(py, &out);
        }
        out
    }

    /// Submit a decode step and return without waiting for it: a continuation (`feedback`) reads its tokens from
    /// the previous step's samples on the device, or continues its verification. Other plans run synchronously.
    #[pyo3(signature = (plan, *, feedback=None))]
    fn enqueue(
        slf: Bound<'_, Self>,
        py: Python<'_>,
        plan: Bound<'_, BatchPlan>,
        feedback: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        // the draft decision, once a step, before the driver announces it to the followers
        slf.borrow_mut().decide(py, plan.get())?;
        slf.borrow_mut()
            .lead(py, OP_ENQUEUE, plan.get(), feedback.as_ref())?;
        let out = Self::enqueue_step(&slf, py, plan, feedback);
        if let Some(ranks) = slf.borrow_mut().ranks.as_mut() {
            ranks.led(py, &out);
        }
        out
    }

    /// Join a tensor-parallel model's rank group: rank 0 drives (it sends each runner call to the others), and
    /// every other rank replays the calls (`serve`).
    fn attach_ranks(&mut self, py: Python<'_>, ranks: Py<GaudiRanks>) {
        self.ranks = Ranked::of(py, ranks);
        let fixed = self.draft.as_ref().and_then(|d| d.stats.fixed);
        if let Some(ranks) = self.ranks.as_mut() {
            ranks.fixed = fixed;
        }
    }

    /// A layout's card gate: every runner call is a TP step on this card, which a replica on it waits for.
    fn attach_gate(&mut self, gate: Py<CardGate>) {
        self.card_gate = Some(gate);
    }

    /// The driver: tell the followers to stop serving.
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(ranks) = self.ranks.take() {
            self.timings.announce += ranks.announce(py, OP_CLOSE, None, false, false, 0, &[])?;
        }
        Ok(())
    }

    /// A follower: replay the driver's runner calls until it closes the group. Returns the calls replayed.
    fn serve(slf: Bound<'_, Self>, py: Python<'_>) -> PyResult<u64> {
        crate::gaudi_ranks::serve(&slf, py)
    }
}

/// The Engram trace: one line a `before`, `seen` or verify step, appended to the file
/// `RESIN_DS41_ENGRAM_LOG` names. **Off unless that variable holds a non-empty path other than `0`.**
///
/// WHY A FILE AND NOT A LOG LINE. A four-rank boot's stderr is interleaved, so a line cannot be
/// attributed to a rank and two ranks' positions cannot be compared. The Python runner appends
/// `.rank<R>` to the path before the executor is built, so a boot leaves **one file a rank** and
/// `scripts/engram_trace.py` answers the two questions this exists for in one line each: do the ranks
/// agree on every verify step's positions, and was any `before` answered by `restore` for a sequence
/// that already had a record (which is the desynchronisation, and the only legitimate `restore` is a
/// sequence with no record at all).
///
/// WHAT IT COSTS. Two lines a row a step (`before`, `seen`) plus one a verify step, ~200 B each: at
/// bs1 that is ~450 B and ~3 `write`+`flush` calls per 13.5 ms step, i.e. **~6 us a step, under 0.05 %**,
/// and ~1.1 MB for a 2,500-step run. Each line is flushed as it is written on purpose: the failure this
/// traces is a rank that stops inside a step, so a buffer that is only flushed on drop would lose
/// exactly the lines that matter. A global is used rather than a field so `Context` keeps `Clone` and
/// the trace stays out of every type that carries state; nothing reads it when the variable is unset.
static TRACE: std::sync::Mutex<Option<std::fs::File>> = std::sync::Mutex::new(None);
static TRACE_OPEN: std::sync::Once = std::sync::Once::new();

/// Whether the trace is on (a cached read of `RESIN_DS41_ENGRAM_LOG`).
fn trace_on() -> bool {
    TRACE_OPEN.call_once(|| {
        let path = std::env::var("RESIN_DS41_ENGRAM_LOG").unwrap_or_default();
        if path.is_empty() || path == "0" {
            return;
        }
        match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            Ok(file) => {
                let mut slot = TRACE.lock().unwrap_or_else(|p| p.into_inner());
                *slot = Some(file);
            }
            Err(error) => log::warn!(
                target: "resin::engram",
                "RESIN_DS41_ENGRAM_LOG={path}: {error}; the Engram trace is off"
            ),
        }
    });
    TRACE.lock().unwrap_or_else(|p| p.into_inner()).is_some()
}

/// Append one trace line, and flush it: see `trace_on`.
fn trace(args: std::fmt::Arguments<'_>) {
    let mut slot = TRACE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(file) = slot.as_mut() {
        use std::io::Write;
        let _ = writeln!(file, "{args}");
        let _ = file.flush();
    }
}

/// `Some(x)` as a trace field, `-` when absent.
fn opt(value: Option<i64>) -> String {
    value.map_or_else(|| "-".to_owned(), |value| value.to_string())
}

/// One enqueued decode step: `result` waits for its staged samples once and records each row's sampled token
/// (the token at its position + 1) as the sequence's newest in the context.
#[pyclass(module = "resin._resin")]
pub(crate) struct Ds41Completion {
    executor: Py<Ds41Executor>,
    id: u64,
    stage: usize,
    params: Vec<[f32; PARAMS]>,
    scores: bool,
    sequences: Vec<u64>,
    positions: Vec<i64>,
    /// when the step was submitted: its cost for the draft policy, up to the read of its samples
    started: Instant,
    output: Option<Py<ForwardOutput>>,
}

impl Ds41Completion {
    /// Read the step's samples (once), record them in the context, and leave the executor's open steps.
    fn finish(
        this: &Bound<'_, Self>,
        py: Python<'_>,
        executor: &mut Ds41Executor,
    ) -> PyResult<Py<ForwardOutput>> {
        if let Some(output) = &this.borrow().output {
            return Ok(output.clone_ref(py));
        }
        let (id, stage, rows) = {
            let c = this.borrow();
            (c.id, c.stage, c.sequences.len())
        };
        executor.wait_stage(py, stage)?;
        let out = executor.staged(stage, rows);
        // the boundary: each row's sampled token is a token of the vocabulary (the continuation's
        // plan will carry it to the next step's embed gather unchecked)
        {
            let c = this.borrow();
            let which: Vec<&'static str> = vec!["sampled"; out.tokens.len()];
            let indices: Vec<usize> = (0..rows).collect();
            executor.check_sampled(&out.tokens, &which, &indices, &c.positions)?;
        }
        let output = {
            let c = this.borrow();
            let n = out.tokens.len();
            let token_ids = out.tokens.iter().map(|&t| t as u32).collect();
            let indptr = (0..=n as u32).collect();
            let (scores, top) = if c.scores {
                let (s, t) =
                    score_columns(&c.params, &vec![1; n], &out.lp, &out.top_ids, &out.top_lp);
                (Some(s), t)
            } else {
                (None, None)
            };
            Py::new(
                py,
                ForwardOutput::native(py, token_ids, indptr, scores, top)?,
            )?
        };
        {
            let c = this.borrow();
            let mut context = executor.context.borrow_mut(py);
            for (r, &sequence) in c.sequences.iter().enumerate() {
                if context.context.has(sequence) {
                    // not released meanwhile
                    context
                        .context
                        .seen(sequence, c.positions[r] + 1, &[i64::from(out.tokens[r])])
                        .map_err(PyRuntimeError::new_err)?;
                }
            }
        }
        executor.inflight.retain(|c| c.borrow(py).id != id);
        if executor.stage_owner[stage] == Some(id) {
            executor.stage_owner[stage] = None;
        }
        let started = this.borrow().started;
        executor.measured_step(Kind::Plain, rows, started);
        this.borrow_mut().output = Some(output.clone_ref(py));
        Ok(output)
    }
}

#[pymethods]
impl Ds41Completion {
    fn result(slf: Bound<'_, Self>, py: Python<'_>) -> PyResult<Py<ForwardOutput>> {
        if let Some(output) = &slf.borrow().output {
            return Ok(output.clone_ref(py));
        }
        let executor = slf.borrow().executor.clone_ref(py);
        let mut executor = executor.borrow_mut(py);
        Self::finish(&slf, py, &mut executor)
    }

    #[getter]
    fn feedback(slf: Bound<'_, Self>) -> PyResult<Ds41Feedback> {
        let positions = slf.borrow().positions.iter().map(|&p| p + 1).collect();
        Ok(Ds41Feedback {
            positions,
            completion: slf.unbind(),
        })
    }
}

/// The step a call continues, when it continues one (`enqueue`'s feedback): a verification, a plain
/// completion, or nothing (the plan's own rows). One value, so the kinds cannot disagree.
enum Previous {
    None,
    /// a plain step's rows' next positions, and the completion whose samples are the next anchors
    Plain(Vec<i64>, Py<Ds41Completion>),
    Verify(Py<Ds41Verification>),
}

/// A plain decode step's continuation: each row's next position; its tokens stay on the device.
#[pyclass(module = "resin._resin", frozen)]
pub(crate) struct Ds41Feedback {
    positions: Vec<i64>,
    #[allow(dead_code)] // keeps the step it continues alive
    completion: Py<Ds41Completion>,
}

#[pymethods]
impl Ds41Feedback {
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<i64>> {
        numpy::PyArray1::from_slice(py, &self.positions)
    }
}

/// A finished verification: each row's next anchor position and anchor.
struct Verified {
    positions: Vec<i64>,
    anchors: Vec<i64>,
    output: Py<ForwardOutput>,
}

/// An enqueued speculative step and its continuation's feedback (`deepseek_v41.runner._Verification`): `finish`
/// waits for its samples, accepts each row's longest draft prefix that the target's samples confirm, records the
/// processed tokens it commits (anchor and accepted drafts), and leaves each row's next anchor.
#[pyclass(module = "resin._resin")]
pub(crate) struct Ds41Verification {
    executor: Py<Ds41Executor>,
    id: u64,
    stage: usize,
    params: Vec<[f32; PARAMS]>,
    scores: bool,
    sequences: Vec<u64>,
    starts: Vec<i64>,
    anchors: Vec<i64>,
    drafts: Vec<Vec<i64>>,
    /// when the step was submitted: its cost for the draft policy, up to the read of its samples
    started: Instant,
    done: Option<Verified>,
}

impl Ds41Verification {
    fn settle(
        this: &Bound<'_, Self>,
        py: Python<'_>,
        executor: &mut Ds41Executor,
    ) -> PyResult<Verified> {
        if let Some(done) = &this.borrow().done {
            return Ok(Verified {
                positions: done.positions.clone(),
                anchors: done.anchors.clone(),
                output: done.output.clone_ref(py),
            });
        }
        let (id, stage, b, width) = {
            let v = this.borrow();
            (
                v.id,
                v.stage,
                v.sequences.len(),
                v.drafts.first().map_or(1, |d| d.len() + 1),
            )
        };
        executor.wait_stage(py, stage)?;
        let out = executor.staged(stage, b * width);
        // What this step cost on the host, since the previous verify step read its samples: the fills,
        // the submits and the two waits, in the executor's own counters. Logged at debug below -- the
        // info line carries the step's elapsed, and this is the part of it that the elapsed hides.
        let host = executor.host_delta();
        let samples: Vec<i64> = out.tokens.iter().map(|&t| i64::from(t)).collect();
        // the boundary: every sampled token of the verify is a token of the vocabulary. The row's
        // next anchor is one of them (the sample after its accepted drafts), and an accepted draft
        // is committed as the row's own token: so the drafts are checked too, as what they are.
        {
            let v = this.borrow();
            let which: Vec<&'static str> = vec!["sampled"; samples.len()];
            let rows: Vec<usize> = (0..b).flat_map(|r| std::iter::repeat_n(r, width)).collect();
            let starts = v.starts.clone();
            let positions: Vec<i64> = (0..b)
                .flat_map(|r| {
                    let start = starts[r];
                    (0..width as i64).map(move |j| start + j)
                })
                .collect();
            executor.check_sampled(&out.tokens, &which, &rows, &positions)?;
            for (r, drafts) in v.drafts.iter().enumerate() {
                let which: Vec<&'static str> = vec!["draft"; drafts.len()];
                let flat: Vec<i32> = drafts.iter().map(|&d| d as i32).collect();
                let rows: Vec<usize> = vec![r; drafts.len()];
                let positions: Vec<i64> = (0..drafts.len() as i64)
                    .map(|i| starts[r] + 1 + i)
                    .collect();
                executor.check_sampled(&flat, &which, &rows, &positions)?;
            }
        }
        let verified = {
            let v = this.borrow();
            let flat: Vec<i64> = v.drafts.iter().flatten().copied().collect();
            let stats = &mut executor
                .draft
                .as_mut()
                .ok_or_else(|| PyValueError::new_err("speculative steps need DSpark"))?
                .stats;
            let (accepted, rows) = stats.accept(&flat, &samples, b, width);
            let counts: Vec<usize> = accepted.iter().map(|&a| a as usize + 1).collect();
            // THE TRACE'S ONE CROSS-RANK LINE (`RESIN_DS41_ENGRAM_LOG`). A rank's committed positions are
            // `starts + counts`, and they are computed here from THIS rank's own samples and drafts. Two ranks
            // that disagree here have diverged, and on the next step whose positions come from the plan
            // rather than the feedback, the follower's Engram record does not reach the driver's position --
            // which is the surviving explanation of the run-1660 assertion. The reader
            // (`scripts/engram_trace.py`) compares this line across the ranks' files; one disagreement names
            // the step, both ranks and both position lists.
            if trace_on() {
                let list = |values: &[i64]| {
                    values
                        .iter()
                        .map(i64::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                };
                let committed: Vec<i64> = v
                    .starts
                    .iter()
                    .zip(&counts)
                    .map(|(&start, &count)| start + count as i64)
                    .collect();
                trace(format_args!(
                    "verify seq={} starts={} counts={} accepted={} committed={}",
                    list(&v.sequences.iter().map(|&s| s as i64).collect::<Vec<_>>()),
                    list(&v.starts),
                    list(&counts.iter().map(|&c| c as i64).collect::<Vec<_>>()),
                    list(&accepted),
                    list(&committed),
                ));
            }
            // The policy's acceptance: each row's accepted drafts, QUEUED -- not recorded. `decide` drains the
            // queue immediately before it decides, so the acceptance can only advance at the decision, on every
            // rank, whatever the host's interleaving did with this settle. Recording here was the defect: the
            // settle is reached from six places at six different positions relative to `decide`, so the ranks
            // applied different numbers of records before deciding (`draft_choice.rs`'s module doc).
            if executor.drafting.decided.is_none() {
                executor.pending_acceptance.push((
                    v.sequences.clone(),
                    accepted.clone(),
                    None,
                ));
            }
            let started = v.started;
            executor.measured_step(Kind::Verify, b, started);
            executor.last_verify = Some((v.sequences.clone(), v.anchors.clone(), v.drafts.clone()));
            // What the step cost on the host, and what the drafter produced: the two facts a step that
            // is too slow, or that drafts nothing, has to be read together with. Debug only -- the info
            // line carries the step's elapsed, and this is the part of it the elapsed hides.
            if log::log_enabled!(log::Level::Debug) {
                let host: Vec<String> = host
                    .iter()
                    .map(|(name, ns)| format!("{name}={:.2}ms", *ns as f64 / 1e6))
                    .collect();
                let drafts: Vec<String> = v.drafts.iter().map(|d| format!("{d:?}")).collect();
                log::debug!(
                    target: "resin::ds41",
                    "verify step: {b} rows x {width} columns [{}] host {} | starts {:?} anchors {:?} \
                     drafts {} accepted {:?}",
                    v.sequences
                        .iter()
                        .map(u64::to_string)
                        .collect::<Vec<_>>()
                        .join(", "),
                    host.join(" "),
                    v.starts,
                    v.anchors,
                    drafts.join(" "),
                    accepted,
                );
            }
            // A step where EVERY row accepted nothing is the signature of a drafter with nothing
            // to draft from: the all-NaN Markov column an out-of-bounds anchor gather or an
            // unwritten rank slice produces drafts token 0 (ds_argmax's clamp), which the target
            // never confirms. One row accepting nothing is routine (a hard token), so the signal is
            // the whole batch, and it is logged when such a RUN starts -- not per step, which would
            // drown the diagnostics that matter. The rows' anchors and the drafts the drafter produced
            // are on the host already, so the warning shows the column it is about instead of asking
            // the reader to believe the diagnosis.
            // The run of zero-accept steps is kept per batch size (`zero_accept`), not in one counter:
            // at b=1 a single row accepting nothing is routine (a hard token), so that run is warned
            // about only once it outlasts any plausible run of hard tokens -- and the two batch sizes
            // must not reset or suppress each other's warning.
            const ONE_ROW_RUN: u64 = 32;
            let zero = accepted.iter().all(|&a| a == 0);
            let run = if zero {
                let run = executor.zero_accept.entry(b).or_default();
                *run = run.saturating_add(1);
                *run
            } else {
                executor.zero_accept.insert(b, 0);
                0
            };
            let warn = zero && if b > 1 { run == 1 } else { run == ONE_ROW_RUN };
            if warn {
                let by_rows: Vec<(usize, u64)> = executor
                    .zero_accept
                    .iter()
                    .map(|(&rows, &steps)| (rows, steps))
                    .collect();
                log::warn!(
                    target: "resin::ds41",
                    "drafts: {} accepted nothing for {run} consecutive verify steps; a drafter column \
                     with no finite logit drafts token 0, which the target always rejects -- an anchor \
                     the Markov embedding cannot gather, or a rank slice nobody wrote. rows={b} \
                     columns={width} starts={:?} anchors={:?} drafts={:?} zero-accept runs by rows=\
                     {by_rows:?} (Logged once per run.)",
                    if b > 1 {
                        format!("every row of a {b}-row verify")
                    } else {
                        "the one row of a verify".to_owned()
                    },
                    v.starts,
                    v.anchors,
                    v.drafts,
                );
            }
            {
                let mut context = executor.context.borrow_mut(py);
                for (r, &sequence) in v.sequences.iter().enumerate() {
                    let mut committed = vec![v.anchors[r]];
                    committed.extend_from_slice(&rows[r][..rows[r].len() - 1]);
                    context
                        .context
                        .seen(sequence, v.starts[r], &committed)
                        .map_err(PyRuntimeError::new_err)?;
                }
            }
            let positions: Vec<i64> = (0..b).map(|r| v.starts[r] + counts[r] as i64).collect();
            let anchors: Vec<i64> = rows
                .iter()
                .map(|row| *row.last().expect("a sample"))
                .collect();
            let token_ids: Vec<u32> = rows.iter().flatten().map(|&t| t as u32).collect();
            let mut indptr = vec![0u32];
            for &count in &counts {
                indptr.push(indptr.last().copied().unwrap_or(0) + count as u32);
            }
            let (scores, top) = if v.scores {
                let picked: Vec<usize> = (0..b)
                    .flat_map(|r| (0..counts[r]).map(move |j| r * width + j))
                    .collect();
                let lp: Vec<f32> = picked.iter().map(|&c| out.lp[c]).collect();
                let ids: Vec<i32> = picked
                    .iter()
                    .flat_map(|&c| out.top_ids[c * TOP..(c + 1) * TOP].iter().copied())
                    .collect();
                let values: Vec<f32> = picked
                    .iter()
                    .flat_map(|&c| out.top_lp[c * TOP..(c + 1) * TOP].iter().copied())
                    .collect();
                let (s, t) = score_columns(&v.params, &counts, &lp, &ids, &values);
                (Some(s), t)
            } else {
                (None, None)
            };
            let output = Py::new(
                py,
                ForwardOutput::native(py, token_ids, indptr, scores, top)?,
            )?;
            Verified {
                positions,
                anchors,
                output,
            }
        };
        if executor.stage_owner[stage] == Some(id) {
            executor.stage_owner[stage] = None;
        }
        if executor
            .verification
            .as_ref()
            .is_some_and(|open| open.borrow(py).id == id)
        {
            executor.verification = None;
        }
        let result = Verified {
            positions: verified.positions.clone(),
            anchors: verified.anchors.clone(),
            output: verified.output.clone_ref(py),
        };
        this.borrow_mut().done = Some(verified);
        Ok(result)
    }
}

#[pymethods]
impl Ds41Verification {
    fn result(slf: Bound<'_, Self>, py: Python<'_>) -> PyResult<Py<ForwardOutput>> {
        if let Some(done) = &slf.borrow().done {
            return Ok(done.output.clone_ref(py));
        }
        let executor = slf.borrow().executor.clone_ref(py);
        let mut executor = executor.borrow_mut(py);
        Ok(Self::settle(&slf, py, &mut executor)?.output)
    }

    fn finish(slf: Bound<'_, Self>, py: Python<'_>) -> PyResult<()> {
        Self::result(slf, py).map(drop)
    }

    #[getter]
    fn feedback(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    /// Each row's next anchor position (after `finish`).
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<i64>>> {
        let done = self
            .done
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("not finished"))?;
        Ok(numpy::PyArray1::from_slice(py, &done.positions))
    }

    /// Each row's next anchor (after `finish`).
    #[getter]
    fn anchors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<i64>>> {
        let done = self
            .done
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("not finished"))?;
        Ok(numpy::PyArray1::from_slice(py, &done.anchors))
    }
}

impl Ds41Executor {
    /// `step` as one TP step on a layout's card gate (`GatedTransport`'s begin and end around a forward command).
    fn on_card<T>(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        step: impl FnOnce() -> PyResult<T>,
    ) -> PyResult<T> {
        let gate = slf.borrow().card_gate.as_ref().map(|g| g.clone_ref(py));
        let Some(gate) = gate else {
            return step();
        };
        gate.get().begin(py)?;
        let out = step();
        let ended = gate.get().end(py);
        let out = out?;
        ended?;
        Ok(out)
    }

    fn forward_step(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        plan: Bound<'_, BatchPlan>,
    ) -> PyResult<Py<PyAny>> {
        let out = Self::on_card(slf, py, || Self::forward_call(slf, py, plan));
        if out.is_ok() {
            Self::record_step(slf, 0);
        }
        out
    }

    fn enqueue_step(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        plan: Bound<'_, BatchPlan>,
        feedback: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let out = Self::on_card(slf, py, || Self::enqueue_call(slf, py, plan, feedback));
        if out.is_ok() {
            Self::record_step(slf, 1);
        }
        out
    }

    fn forward_call(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        plan: Bound<'_, BatchPlan>,
    ) -> PyResult<Py<PyAny>> {
        let speculating = slf.borrow().speculating(plan.get());
        if speculating {
            let p = plan.get();
            let mut this = slf.borrow_mut();
            let checked = this.check_plan(p);
            this.gated(py, checked)?;
            this.harvest(py, 0)?;
            this.start_step(p);
            let starts: Vec<i64> = p.context_lengths.iter().map(|&c| i64::from(c)).collect();
            let anchors = p.token_ids.iter().map(|&t| i64::from(t)).collect();
            let width = this.draft_tokens.max(0) as usize + 1;
            let rows = this.speculate_rows(py, p, &starts, width)?;
            let verification = this.speculate(py, &slf.clone().unbind(), p, starts, anchors, rows)?;
            drop(this);
            return Ok(Ds41Verification::result(verification.bind(py).clone(), py)?.into_any());
        }
        let out = slf.borrow_mut().forward_native(py, plan.get())?;
        Ok(out.into_any())
    }

    fn enqueue_call(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        plan: Bound<'_, BatchPlan>,
        feedback: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let p = plan.get();
        // The step this call continues, if any: one cast, so the two cannot disagree about what the
        // feedback is (a plain step's positions/tokens, a verification, or nothing).
        let previous = match feedback.as_ref() {
            None => Previous::None,
            Some(f) => match f.cast::<Ds41Feedback>() {
                Ok(plain) => {
                    let plain = plain.get();
                    Previous::Plain(plain.positions.clone(), plain.completion.clone_ref(py))
                }
                Err(_) => match f.cast::<Ds41Verification>() {
                    Ok(verified) => Previous::Verify(verified.clone().unbind()),
                    Err(_) => {
                        return Err(PyValueError::new_err(
                            "a continuation of a step this executor did not make",
                        ));
                    }
                },
            },
        };
        // a plain continuation's positions: the rows' next positions, whose tokens are on the device
        let native_feedback = match &previous {
            Previous::Plain(positions, _) => Some(positions.clone()),
            _ => None,
        };
        let speculating = slf.borrow().speculating(p);
        if speculating {
            // A speculative step: from the plan's own rows, continuing the previous step's verification,
            // or continuing a PLAIN step. The last is how the draft policy turns drafting back on in the
            // middle of a batch -- the probe -- so it cannot be gated on the feedback's kind: a plain
            // step's samples are this step's anchors, and the host waits for them.
            let mut this = slf.borrow_mut();
            let checked = this.check_cache(p);
            this.gated(py, checked)?;
            let rows = p.sequence_ids.len();
            let width = this.draft_tokens.max(0) as usize + 1;
            // THE PER-ROW HOST WORK OF A FRESH STEP, BEFORE THE HARVEST. A `Previous::None` step's starts
            // and anchors come from the plan itself, and its `before` reads tokens the context already holds
            // (the plan's own token at pos0 is not one of them); `harvest(0)` here settles only an unrelated
            // open completion (and the previous verification, which `decide` already settled), so the scan
            // cannot depend on it and overlaps whatever wait it does. A `Previous::Plain` step waits here for
            // the feeding completion's samples and records its `seen`, so its rows are built AFTER that wait:
            // a completion that fails `check_sampled` or whose rows were released must fail before this
            // step's `before` inserts its window record. A `Previous::Verify` continuation's rows must follow
            // its settle, whose `seen` commits the accepted drafts the next Engram window hashes.
            let early_starts: Option<Vec<i64>> = match &previous {
                Previous::None => Some(p.context_lengths.iter().map(|&c| i64::from(c)).collect()),
                Previous::Plain(_, _) | Previous::Verify(_) => None,
            };
            let early_rows = match &early_starts {
                Some(starts) => Some(this.speculate_rows(py, p, starts, width)?),
                None => None,
            };
            this.harvest(py, 0)?;
            let (starts, anchors, rows) = match &previous {
                Previous::Verify(verification) => {
                    let done = Ds41Verification::settle(verification.bind(py), py, &mut this)?;
                    this.continuations += 1;
                    let rows = this.speculate_rows(py, p, &done.positions, width)?;
                    (done.positions, done.anchors, rows)
                }
                Previous::Plain(positions, completion) => {
                    let (positions, completion) = (positions.clone(), completion.clone_ref(py));
                    // the borrow has to go: reading the completion takes the executor it belongs to
                    drop(this);
                    let output = Ds41Completion::result(completion.bind(py).clone(), py)?;
                    this = slf.borrow_mut();
                    let ids = output.bind(py).getattr("token_ids")?;
                    let ids = ids.cast::<numpy::PyArray1<u32>>()?.readonly();
                    let anchors: Vec<i64> = ids.as_slice()?.iter().map(|&t| i64::from(t)).collect();
                    // a feedback that is not this plan's rows cannot be drafted from: `speculate`
                    // would index `starts[r]` past the end
                    if positions.len() != rows || anchors.len() != rows {
                        return Err(PyValueError::new_err(format!(
                            "a continuation of {rows} rows has {} positions and {} tokens",
                            positions.len(),
                            anchors.len()
                        )));
                    }
                    this.continuations += 1;
                    let rows = this.speculate_rows(py, p, &positions, width)?;
                    (positions, anchors, rows)
                }
                Previous::None => {
                    let starts = early_starts.expect("a fresh step's starts come from the plan");
                    let rows = early_rows.expect("a fresh step's rows were computed early");
                    let anchors = p.token_ids.iter().map(|&t| i64::from(t)).collect();
                    (starts, anchors, rows)
                }
            };
            this.start_step(p);
            let verification = this.speculate(py, &slf.clone().unbind(), p, starts, anchors, rows)?;
            return Ok(verification.into_any());
        }
        // A verify step the engine has not read continues into this one, and the draft policy chose a
        // plain step: that is how drafting turns off mid-run, and it is the only way it can (a verify
        // leaves its verification as the next call's feedback). The verification is settled for the
        // rows' next positions and the tokens they committed; the plan's own token for those positions
        // is the one the verify has not committed yet.
        let settled = match &previous {
            Previous::Verify(verification) => {
                let mut this = slf.borrow_mut();
                Some(Ds41Verification::settle(verification.bind(py), py, &mut this)?)
            }
            _ => None,
        };
        let n = p.sequence_ids.len();
        let sync = {
            let this = slf.borrow();
            p.phase != BatchPhase::Decode
                || p.needs_prompt_logprobs()
                || n > *this.decode_buckets.last().unwrap_or(&0)
                || p.media.iter().any(Option::is_some)
        };
        if sync {
            let out = slf.borrow_mut().forward_native(py, p)?;
            return Ok(out.into_any());
        }
        let mut this = slf.borrow_mut();
        let checked = this.check_cache(p);
        this.gated(py, checked)?;
        // the tokens before each row's position are known once every step but the one feeding this is recorded.
        // host-Engram: the gather needs the newest token on the host, so a continuation harvests its feeding
        // step's REAL sample first (host decode is serial by design). The plan's one-position-stale bound token
        // must NEVER reach the host hash or the Engram context — it would poison every later Row.before.
        let host_continuation = this.engram_host_mode && native_feedback.is_some() && settled.is_none();
        let feeding = if host_continuation {
            this.inflight.last().map(|c| {
                let b = c.bind(py).borrow();
                (b.stage, b.sequences.len())
            })
        } else {
            None
        };
        // A host-Engram continuation SPLITS its step around the wait (`decode_head`): the position-only
        // tables and the step's head are submitted before the feeding step's samples are waited for, so the
        // device runs them while the host reads the sample and the completion's bookkeeping runs. The wait
        // is the completion's own (`Ds41Completion::finish` through `harvest(0)`, as before): it waits the
        // feeding step's stage event, checks the boundary and records its tokens, and raises a plan error
        // naming the rows BEFORE this step's tail is submitted if a sample is outside the vocabulary -- so a
        // refused row's head ran (position-indexed KV, window slots and compressor slots the engine's re-run of
        // the row overwrites at the same positions) and its tail did not. Every other path harvests first
        // and submits whole, as it did.
        if !host_continuation {
            this.harvest(py, usize::from(native_feedback.is_some()))?;
        }
        this.start_step(p);
        let (positions, tokens) = match (&native_feedback, &settled) {
            // the settled verification's rows: their next positions and the tokens they committed
            (_, Some(done)) => (done.positions.clone(), Some(done.anchors.clone())),
            (Some(positions), None) if host_continuation => (positions.clone(), None),
            (Some(positions), None) => (positions.clone(), None),
            (None, None) => (
                p.context_lengths
                    .iter()
                    .map(|&c| i64::from(c))
                    .collect::<Vec<_>>(),
                Some(
                    p.token_ids
                        .iter()
                        .map(|&t| i64::from(t))
                        .collect::<Vec<_>>(),
                ),
            ),
        };
        let params = this.params_at(p, &positions, 1)?;
        let k;
        if let Some(positions) = native_feedback.as_ref().filter(|_| host_continuation) {
            // THE SPLIT (host Engram): the step's head goes on the stream before the feeding step's samples
            // are waited for (`decode_head`). The sampler rides in the TAIL's program, so an enqueued step
            // is two submits where it was two (decode, sample) -- not three.
            // the feeding step's samples must exist before anything of this step is issued (the host drained
            // the pipeline between the two calls: a control command, a metrics read is exempt but a release
            // is not), or the head would be on the stream with no token to finish it
            let (stage, rows) = feeding.ok_or_else(|| {
                PyValueError::new_err("a host-Engram continuation needs a feeding step's sample")
            })?;
            // a host-Engram model with ZERO Engram layers has no split point: split=None runs the whole pass
            // once in `tail` rather than embedding in the head and embedding again in `tail`.
            let first_eg = (this.first_engram > 0).then_some(this.first_engram);
            let head = this.decode_head(py, p, positions, None, first_eg)?;
            this.harvest(py, 0)?; // waits the feeding step's stage event, checks its boundary, records it
            // the feeding step's actual samples (not the plan's stale bound token), for the Engram rows
            let sampled: Vec<i64> = this.staged(stage, rows).tokens.iter().map(|&t| i64::from(t)).collect();
            k = this.take_stage(py)?;
            this.write_sample_table(&params, 0);
            this.registers[R_STAGE] = k as u64;
            let steps = [
                this.io((head.t, false), IO_SAMPLE)?,
                this.io((head.t, false), IO_OUT)?,
            ];
            head.tail(&mut this, py, p, Some(&sampled), &steps)?;
        } else {
            let head = this.decode_head(py, p, &positions, tokens.as_deref(), None)?;
            k = this.take_stage(py)?;
            this.write_sample_table(&params, 0);
            this.registers[R_STAGE] = k as u64;
            let steps = [
                this.io((head.t, false), IO_SAMPLE)?,
                this.io((head.t, false), IO_OUT)?,
            ];
            head.tail(&mut this, py, p, tokens.as_deref(), &steps)?;
        }
        let id = this.next_id;
        this.next_id += 1;
        this.stage_owner[k] = Some(id);
        let completion = Py::new(
            py,
            Ds41Completion {
                executor: slf.clone().unbind(),
                id,
                stage: k,
                params,
                scores: p.needs_logprobs(),
                sequences: p.sequence_ids.clone(),
                positions,
                started: this.step_submitted(),
                output: None,
            },
        )?;
        this.inflight.push(completion.clone_ref(py));
        Ok(completion.into_any())
    }

    /// The driver: check the call's plan (a plan that no rank can run fails here, before the followers see it),
    /// that a continuation continues the last enqueued step, and send the call to the followers with this rank's
    /// draft decision (a follower does not know the driver's `drafting` switch).
    fn lead(
        &mut self,
        py: Python<'_>,
        op: u8,
        plan: &BatchPlan,
        feedback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let Some(ranks) = self.ranks.as_ref().filter(|r| r.driver) else {
            return Ok(());
        };
        if op == OP_FORWARD {
            self.check_plan(plan)?;
        } else {
            self.check_cache(plan)?;
        }
        if let Some(feedback) = feedback {
            let step = match feedback.cast::<Ds41Feedback>() {
                Ok(plain) => plain.get().completion.bind(py).clone().into_any(),
                Err(_) => feedback.clone(),
            };
            if !ranks.continues_last(py, &step) {
                return Err(PyValueError::new_err(
                    "tensor-parallel ranks continue only the last enqueued step",
                ));
            }
        }
        let speculating = self.speculating(plan);
        let lease = self.decode_lookahead(plan.sequence_ids.len());
        self.timings.announce +=
            ranks.announce(py, op, Some(plan), feedback.is_some(), speculating, lease, &[])?;
        Ok(())
    }

    /// With ranks: go ahead with this call's device work only when every rank is ready (one gate a call, after
    /// the plan's checks and before the wait for the previous step). Without: `prepared`.
    fn gated<T>(&mut self, py: Python<'_>, prepared: PyResult<T>) -> PyResult<T> {
        match &self.ranks {
            Some(ranks) => ranks.gate(py, prepared, &mut self.timings.gate),
            None => prepared,
        }
    }
}

impl Replay for Ds41Executor {
    const HARVESTS: bool = true;

    fn set_frame(&mut self, decision: Option<bool>, lease: Option<i64>) {
        // WHAT ARRIVED ON THE WIRE. Paired with the `speculating` line above, this says whether the driver sent
        // what it decided, and whether the follower used what it received. The decision columns are the
        // `speculating` line's job -- a follower has no policy state of its own to report here.
        if draft_trace_on() {
            draft_trace(
                "frame",
                self.native_steps,
                None,
                decision,
                decision.unwrap_or(false),
                "",
            );
        }
        self.drafting.decided = decision;
        self.frame_lease = lease;
    }

    fn set_fixed(&mut self, fixed: Option<usize>) {
        if let Some(draft) = self.draft.as_mut() {
            draft.stats.fixed = fixed;
        }
    }

    fn follower_group(&self, py: Python<'_>) -> Option<Py<GaudiRanks>> {
        self.ranks
            .as_ref()
            .filter(|r| !r.driver)
            .map(|r| r.group.clone_ref(py))
    }

    fn replay_forward(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        plan: Bound<'_, BatchPlan>,
    ) -> PyResult<Py<PyAny>> {
        Self::forward_step(slf, py, plan)
    }

    fn replay_enqueue(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        plan: Bound<'_, BatchPlan>,
        feedback: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        Self::enqueue_step(slf, py, plan, feedback)
    }

    fn replay_release(slf: &Bound<'_, Self>, py: Python<'_>, ids: &[u64]) -> PyResult<()> {
        slf.borrow_mut().release_ids(py, ids)
    }
}
