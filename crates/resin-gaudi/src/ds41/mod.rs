//! DeepSeek-V4.1's step tables, written into one host copy of the device table buffer: the port of `_fill_positions`
//! and `_fill_tokens` (`resin_models_gaudi/deepseek_v41/model.py`) for decode and prefill shapes, byte for byte
//! (the numpy code is the reference while it exists).

// Index loops over columns and rows keep the code parallel to the numpy reference it must match.
#![allow(clippy::needless_range_loop)]

pub mod context;

use crate::tables::{Words, words};

pub const PAGE_TOKENS: i64 = 128;
pub const HISTORY_TOKENS: i64 = 256;
pub const PAGE_ROWS: i64 = 80; // fp4 compressed latent page rows (window pages stay 129, via layer_rows)
pub const INDEX_ROWS: i64 = 17; // fp4 index page rows
pub const PAIR_ROWS: i64 = PAGE_ROWS + INDEX_ROWS;
pub const INDEX_KEYS: i64 = 2048;
/// the rows of a merge group's running candidates (the top index entries; `INDEX_TOP` of the Python side)
pub const INDEX_RUN: i64 = 512;
/// pending-state rows per (WINDOW block, ratio-2 owner): slot (position / 2) % PENDING_SLOTS (cache.PENDING_SLOTS)
pub const PENDING_SLOTS: i64 = 4;
const ROPE: usize = 128;

/// `RESIN_DS41_HOST_ZERO=1`: the fill zeroes the host copy's not-written-whole ranges itself (the old
/// behaviour). Default off: the io program clears them on the device after the upload, so the zeroing is not
/// on the host critical path.
fn host_zero() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RESIN_DS41_HOST_ZERO").map(|v| v == "1").unwrap_or(false))
}

/// Env-gated (`RESIN_DS41_FILL_PROF=1`) per-section fill timers (stderr, once per fill). Off: one branch.
struct FillProf {
    on: bool,
    last: std::time::Instant,
    acc: Vec<(&'static str, u64)>,
}
impl FillProf {
    fn new() -> Self {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("RESIN_DS41_FILL_PROF").map(|v| v == "1").unwrap_or(false));
        Self { on, last: std::time::Instant::now(), acc: Vec::new() }
    }
    fn mark(&mut self, name: &'static str) {
        if self.on {
            let now = std::time::Instant::now();
            self.acc.push((name, (now - self.last).as_nanos() as u64));
            self.last = now;
        }
    }
    fn report(&self, t: usize, prefill: bool) {
        if !self.on { return; }
        let mut order: Vec<&'static str> = Vec::new();
        let mut sums: Vec<u64> = Vec::new();
        for &(name, ns) in &self.acc {
            match order.iter().position(|&n| n == name) {
                Some(i) => sums[i] += ns,
                None => { order.push(name); sums.push(ns); }
            }
        }
        let total: u64 = sums.iter().sum();
        let parts: Vec<String> = order.iter().zip(&sums).map(|(n, ns)| format!("{n}={:.1}", *ns as f64 / 1e6)).collect();
        eprintln!("FILL_PROF t={t} prefill={prefill} total={:.1}ms {}", total as f64 / 1e6, parts.join(" "));
    }
}

/// A layer that owns a compressed cache: its ratio, its pages per HISTORY block and its row offset in a block.
#[derive(Clone, Debug)]
pub struct Owner {
    pub ratio: i64,
    pub pages: i64,
    pub offset: i64,
}

/// The host side of the Engram hash: compressed ids and the per-layer multipliers (layers x n).
#[derive(Clone, Debug)]
pub struct Engram {
    pub token_map: Vec<i64>,
    /// the compressed id of the pad token: what the hash multiplies in for a position with no history
    pub pad_id: i64,
    /// the raw pad token id, whose compressed id is `pad_id`: a position that takes no part in an
    /// n-gram (an image span) hashes as this token, which is what the reference does; and it is in
    /// the vocabulary, so a record can hold it in place of a bad token
    pub pad_token: i64,
    pub multipliers: Vec<i64>,
    pub n: usize,
    pub heads: usize,
    pub layers: usize,
    /// (layers, n - 1, heads): the moduli of each layer's hash columns
    pub primes: Vec<i64>,
    /// (layers, (n - 1) heads): each column's first row in its layer's table
    pub offsets: Vec<i64>,
}

impl Engram {
    /// What a record may hold: the map's token count, and the pad token a token outside it is recorded as. The
    /// record's vocabulary, not the hash's -- a record holds the model's own tokens, and this is the map they
    /// have to be in.
    pub fn vocabulary(&self) -> context::Vocabulary {
        context::Vocabulary::engram(self.token_map.len(), self.pad_token)
    }
}

/// One Engram layer's host-resident lookup table, in checkpoint format: `weight` is `rows x 256`
/// E4M3 codes and `scale` is `rows x 8` E8M0 bytes (one scale per 32 codes). Borrowed from the mmap
/// numpy views the fill holds for the step; never owned by the (cloned) `Model`, which would copy
/// the 188.8 GiB table. An empty slice means card mode (the device gathers from its own shard).
#[derive(Clone, Copy)]
pub struct HostTable<'a> {
    pub weight: &'a [u8],
    pub scale: &'a [u8],
}

/// The OCP E4M3 (bias 7) value of a code, as f64, exactly as the host oracle (`weights.py:OCP`):
/// `0x7F` / `0xFF` read as 0; the magnitudes reach 448 on the host (the device's 240 saturation is a
/// separate contract — the gather reproduces the host oracle, not the device decode).
fn ocp_e4m3(code: u8) -> f64 {
    let e = i32::from((code >> 3) & 15);
    let m = f64::from(code & 7);
    let mut mag = if e > 0 {
        (8.0 + m) * 2f64.powi(e - 10)
    } else {
        m * 2f64.powi(-9)
    };
    if (code & 0x7F) == 0x7F {
        mag = 0.0;
    }
    if code & 0x80 != 0 { -mag } else { mag }
}

/// `2^(s - 127)` formed in f32, exactly as the host oracle forms it
/// (`np.exp2(np.arange(256, f32) - 127)`): exact powers of two, the subnormal `2^-127` at s=0, and
/// overflow to inf at s=255. One documented deviation: numpy's f32 `exp2` ufunc rounds `2^127`
/// (s=254) UP by one ulp to `0x7F000001` (libc `exp2f` and the exact power give `0x7F000000`); the
/// oracle uses `np.exp2`, so the LUT reproduces that to be bit-identical at all 65536 pairs. Scale
/// 254 never occurs in a valid checkpoint (its ~2^127 block magnitude is rejected at load).
fn engram_scale_f32(s: usize) -> f32 {
    let e = s as i32 - 127;
    if e == 128 {
        f32::INFINITY
    } else if e == 127 {
        f32::from_bits(0x7F00_0001) // numpy exp2(f32(127)) = 2^127 + 1 ulp
    } else if e == -127 {
        f32::from_bits(0x0040_0000) // 2^-127, the smallest normal's half (subnormal)
    } else {
        f32::from_bits(((e + 127) as u32) << 23)
    }
}

fn build_engram_lut() -> [[f32; 256]; 256] {
    let mut ocp = [0f64; 256];
    for (c, value) in ocp.iter_mut().enumerate() {
        *value = ocp_e4m3(c as u8);
    }
    let mut lut = [[0f32; 256]; 256];
    for (s, row) in lut.iter_mut().enumerate() {
        // OCP (f64) times the f32 exponent promoted to f64, rounded once to f32 — the oracle's
        // `(OCP[None, :] * exp2_f32[:, None]).astype(f32)`.
        let scale = f64::from(engram_scale_f32(s));
        for (c, value) in row.iter_mut().enumerate() {
            *value = (ocp[c] * scale) as f32;
        }
    }
    lut
}

/// `LUT[scale][code] = OCP_E4M3[code] * 2^(scale - 127)` (f32), built once. Bit-identical to the host
/// gather oracle at all 65536 (scale, code) pairs; f32 output scope (scale 255 overflows to inf/NaN,
/// which a valid checkpoint never carries — E8M0 255 is NaN, rejected at load).
pub fn engram_lut() -> &'static [[f32; 256]; 256] {
    static LUT: std::sync::OnceLock<[[f32; 256]; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(build_engram_lut)
}

/// What every step's tables depend on besides the step itself.
#[derive(Clone, Debug)]
pub struct Model {
    pub heads: i64,
    pub index_heads: i64,
    pub sliding_window: i64,
    pub layer_rows: Vec<i64>,
    pub owners: Vec<Owner>,
    /// indices into `owners` of the ratio-2 owners (with pending tokens), in that order
    pub pending: Vec<usize>,
    /// HISTORY table width of a column (latent pages of a ratio-1 owner)
    pub pages: usize,
    pub kmax: i64,
    pub kc: i64,
    /// (ratio of the candidate source layer, candidate_topk_blocks), if there is one
    pub candidate: Option<(i64, i64)>,
    pub engram: Option<Engram>,
    /// decode steps whose columns see more index keys select by radix passes (`RADIX_MIN`)
    pub radix_min: i64,
    /// a prefill step whose every column sees more entries than `prefilter_min` (and 8 x the blocks) selects from
    /// its `prefilter_blocks` best blocks of 8 (`PREFILTER_BLOCKS`, `PREFILTER_MIN`; 0 blocks: never)
    pub prefilter_blocks: i64,
    pub prefilter_min: i64,
    /// a prefill step whose columns see at most this many compressed entries attends densely (`DENSE_KEYS`)
    pub dense_keys: i64,
}

/// Byte offsets of one shape's tables in a host copy.
#[derive(Clone, Debug, Default)]
pub struct Tables {
    pub t: usize,
    pub prefill: bool,
    /// columns per window and index slot (`Shape.qb`)
    pub qb: usize,
    pub win_slots: usize,
    /// window pages per slot (`Shape.win_keys` / PAGE_TOKENS)
    pub win_pages: usize,
    /// ratio-2 groups a step can complete (`Shape.groups2`)
    pub groups2: usize,
    pub ix_slots: usize,
    /// tiles of `INDEX_KEYS` index keys per merge group, launches per group, the group's score rows, and the
    /// groups a step may need per ratio
    pub ix_tp: usize,
    pub ix_lpg: usize,
    /// tiles per bucketed index-chain recipe (the plain/candidate arms take ceil(chunks / ix_chain_g) launches)
    pub ix_chain_g: usize,
    pub ix_rows: usize,
    /// per ratio (2, T): per query block its first column's position and the entries its last column sees. The
    /// merge, the block kernels and `ds_ix_gslot` derive every per-group value from this and `ix_vis` on the
    /// device. One table PER RATIO: ratio-1 and ratio-2 `seen` differ, and each ratio's gslot launch reads its
    /// own (a shared table left ratio-1 records with ratio-2 seen/klen, corrupting ratio-1 top-512 at vis>512).
    pub blk: [usize; 2],
    /// per ratio: every merge group's slot records (8, groups * lpg * ix_slots) and the groups' first keys
    /// (groups,), both written on the device by `ds_ix_gslot`
    pub ix_rec: [usize; 2],
    pub ix_gb: [usize; 2],
    pub nbytes: usize,
    /// byte ranges zeroed before a fill (all but the tables written whole)
    pub zero: Vec<(usize, usize)>,
    pub tok: usize,
    pub meta: usize,
    pub cs: [usize; 2],
    pub cs_inv: [usize; 2],
    pub cs_g2: usize,
    pub cs_g1: usize,
    /// per owner
    pub cmp_store: Vec<usize>,
    /// per pending owner
    pub cmp_groups: Vec<usize>,
    pub cmp_rows: Vec<usize>,
    pub slots: usize,
    /// per layer (and DSpark stage)
    pub rows: Vec<usize>,
    pub lat: Vec<usize>,
    /// the bounded attention stream's window gather: per-column visible key count (8, T) field 4 = klen,
    /// and per layer the GLOBAL positional window page table (WP,) (win_pos[pos>>7] = first latent arena row)
    pub wslots: usize,
    pub win_pos: Vec<usize>,
    pub ix_visb: usize,
    /// the padded block counts of the ratio that is not the candidate source's (`_visb`)
    pub ix_visb2: usize,
    pub ix_visc: usize,
    /// the sparse arm's flat per-batch slot records (relative columns within each query-block batch)
    pub ixsc_rec: usize,
    pub sparse_batch: usize,
    pub ixsc_batches: usize,
    pub ixc_per_batch: usize,
    pub ix_vis: [usize; 2],
    pub cmp_blocks: [usize; 2],
    /// per Engram layer of a step that hashes on the device: (hi table, lo table, its index among the
    /// checkpoint's Engram layers)
    pub engram: Vec<(usize, usize, usize)>,
    /// per Engram layer of a step whose hash ids come from the host: (ids table, its Engram index)
    pub engram_ids: Vec<(usize, usize)>,
    /// per Engram layer of a step that gathers on the host: (f32 embedding table, its Engram index).
    /// The host reads the row from its mmap table, dequantizes it, and writes `eg_emb[256*j+i, c]`
    /// here; the device's `engram_graph` reads the embedding directly (no gather/hash kernel).
    pub engram_emb: Vec<(usize, usize)>,
    /// a prefill shape with the dense compressed attention: per ratio its slots, and per owner its latent pages
    pub cslots: Option<[usize; 2]>,
    pub cmp_lat: Vec<usize>,
    /// a decode shape with DSpark: its draft step's (block indices, block slots, anchors)
    pub draft: Option<(usize, usize, usize)>,
}

/// One step's rows (sequences), flat: per row its first column, first position and token count, its WINDOW
/// block rows and ids from logical block `window_first`, its HISTORY block rows from block 0, and its tokens
/// before pos0 (`*_indptr` delimit each row's part).
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub column: &'a [i64],
    pub pos0: &'a [i64],
    pub real: &'a [i64],
    pub window_first: &'a [i64],
    pub window_indptr: &'a [i64],
    pub window: &'a [i64],
    pub window_ids: &'a [i64],
    pub history_indptr: &'a [i64],
    pub history: &'a [i64],
    pub before_indptr: &'a [i64],
    pub before: &'a [i64],
}

impl Rows<'_> {
    fn len(&self) -> usize {
        self.column.len()
    }

    fn part<'b>(values: &'b [i64], indptr: &[i64], row: usize) -> &'b [i64] {
        &values[indptr[row] as usize..indptr[row + 1] as usize]
    }

    fn validate(&self) -> Result<(), String> {
        let rows = self.len();
        if rows == 0 {
            return Err("a step needs at least one row".into());
        }
        for (name, len) in [
            ("pos0", self.pos0.len()),
            ("real", self.real.len()),
            ("window_first", self.window_first.len()),
        ] {
            if len != rows {
                return Err(format!("{name} has {len} entries for {rows} rows"));
            }
        }
        for (name, indptr, values) in [
            ("window", self.window_indptr, self.window.len()),
            ("history", self.history_indptr, self.history.len()),
            ("before", self.before_indptr, self.before.len()),
        ] {
            if indptr.len() != rows + 1
                || indptr[0] != 0
                || indptr.windows(2).any(|pair| pair[0] > pair[1])
                || indptr[rows] as usize != values
            {
                return Err(format!("{name}_indptr does not delimit {rows} rows"));
            }
        }
        if self.window_ids.len() != self.window.len() {
            return Err("window_ids and window differ in length".into());
        }
        Ok(())
    }
}

/// visible index-key tiles from which the candidate-pruned selection is cheaper than the plain one-pass
/// selection (16 x INDEX_KEYS = 32768 keys; measured, see `test_ds41_prefilter.py`).
pub const PREFILTER_MIN_CHUNKS: i64 = 16;

/// Which op variants a step needs (`counts` in the Python fill).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub sparse: bool,
    pub cand: bool,
    pub ixc: usize,
    /// per ratio: this step's top-512 selection is the candidate-pruned (prefilter) one. It pays from ~32k
    /// visible index keys up (measured: 0.48x at 4k, 0.85x at 16k, 2.64x at 64k, 4.67x at 400k), so a short
    /// step keeps the plain one-pass selection and a long one takes the prefilter.
    pub pfsel: [bool; 2],
    /// per ratio: the ops a step's plain and candidate index arms take (their groups' launches and merges)
    pub ix: [usize; 2],
    pub pf: [usize; 2],
    /// per ratio: a prefill step's dense attention
    pub dense: [bool; 2],
}

/// NumPy indexing of a padded row: negative indices count from the end of the padded width; past a row's own
/// values, the padding.
fn padded(values: &[i64], width: usize, index: i64, pad: i64) -> Result<i64, String> {
    let index = if index < 0 {
        index + width as i64
    } else {
        index
    };
    if index < 0 || index as usize >= width {
        return Err(format!("index {index} is outside a row of {width}"));
    }
    Ok(values.get(index as usize).copied().unwrap_or(pad))
}

/// NumPy indexing of a row's own values (negative indices count from its end).
fn own(values: &[i64], index: i64) -> Result<i64, String> {
    let len = values.len() as i64;
    let at = if index < 0 { index + len } else { index };
    if at < 0 || at >= len {
        return Err(format!("index {index} is outside a row of {len}"));
    }
    Ok(values[at as usize])
}

fn rope(table: &[f32], position: i64) -> Result<&[f32], String> {
    let start = usize::try_from(position)
        .ok()
        .and_then(|row| row.checked_mul(ROPE))
        .filter(|&start| start + ROPE <= table.len())
        .ok_or_else(|| format!("position {position} has no rotation table row"))?;
    Ok(&table[start..start + ROPE])
}

/// Write a step's tables into `host` (a host copy of at least `tables.nbytes` bytes, 4-byte aligned).
/// `cs_all[r]` holds every position's rotation table for rope config r (positions x 128). Without `with_tokens`
/// this is `_fill_positions` (all but the tokens and their Engram rows); with it, `_fill`. `tokens` (None: the
/// device's) are the step's tokens, needed with them for rows of several columns. `floor`: no window reaches
/// before that position (`_stage`'s floor, slot lane 6).
#[allow(clippy::too_many_arguments)]
pub fn fill(
    model: &Model,
    tables: &Tables,
    host: &mut [u8],
    rows: &Rows<'_>,
    positions: &[i64],
    tokens: Option<&[i64]>,
    with_tokens: bool,
    floor: Option<i64>,
    cs_all: [&[f32]; 2],
    host_tables: &[HostTable],
    media: &[(usize, i64, i64)],
) -> Result<Counts, String> {
    fill_impl(
        model,
        tables,
        host,
        rows,
        positions,
        tokens,
        with_tokens,
        floor,
        cs_all,
        host_tables,
        false,
        media,
    )
}

/// The position-only tables of a step (its zeroed ranges, the rope tables `cs`/`cs_inv`, the window
/// slots' visible key counts and the compressor's rope `cs_g2`/`cs_g1`), written into `host` from the
/// step's `positions` alone: nothing here reads the rows' block tables, so a worker can write them while
/// the device runs the previous chunk, into the host copy this step will take. `fill_prepped` then writes
/// the rest. These are `fill`'s own writes to the same tables, so the two halves sum to `fill` byte for
/// byte.
pub fn fill_prep(
    tables: &Tables,
    host: &mut [u8],
    positions: &[i64],
    cs_all: [&[f32]; 2],
) -> Result<(), String> {
    let t = tables.t;
    let n = positions.len();
    if n == 0 || n > t {
        return Err(format!("{n} positions for a step of {t} columns"));
    }
    if !tables.prefill {
        return Err("a prepared step is a prefill step".into());
    }
    if positions
        .iter()
        .enumerate()
        .any(|(j, &p)| p != positions[0] + j as i64)
    {
        return Err("a prepared step's positions run from its first".into());
    }
    if host.len() < tables.nbytes || !tables.nbytes.is_multiple_of(4) {
        return Err("the host copy is too small or misaligned".into());
    }
    let mut pos = vec![0i64; t];
    pos[..n].copy_from_slice(positions);
    let mut prof = FillProf::new();
    prep_tables(tables, host, &pos, n, cs_all, &mut prof)
}

/// `fill` over a host copy whose position-only tables were written by `fill_prep` (same `positions`).
#[allow(clippy::too_many_arguments)]
pub fn fill_prepped(
    model: &Model,
    tables: &Tables,
    host: &mut [u8],
    rows: &Rows<'_>,
    positions: &[i64],
    tokens: Option<&[i64]>,
    with_tokens: bool,
    floor: Option<i64>,
    cs_all: [&[f32]; 2],
    host_tables: &[HostTable],
    media: &[(usize, i64, i64)],
) -> Result<Counts, String> {
    fill_impl(
        model,
        tables,
        host,
        rows,
        positions,
        tokens,
        with_tokens,
        floor,
        cs_all,
        host_tables,
        true,
        media,
    )
}

/// The position-only tables (`fill_prep`): `fill`'s zero, meta and rope writes, verbatim. (The window
/// slots' key counts and the compressor rope stay in `fill`: they interleave with block-table work.)
fn prep_tables(
    tables: &Tables,
    host: &mut [u8],
    pos: &[i64],
    n_real: usize,
    cs_all: [&[f32]; 2],
    prof: &mut FillProf,
) -> Result<(), String> {
    // The not-written-whole ranges. Cleared on the device by default (the io program's memsets after the
    // upload, `deepseek_v41/native.py`), which takes the zeroing off the host critical path: a host zeroing
    // pass was 40-49 ms of every prefill chunk with the device idle (FILL_PROF `prep`). `RESIN_DS41_HOST_ZERO=1`
    // keeps the old host zeroing for an A/B.
    if host_zero() {
        for &(lo, hi) in &tables.zero {
            host[lo..hi].fill(0);
        }
    }
    let mut w = words(host, tables.nbytes)?;
    w.set(tables.meta, 0, pos[0]);
    // n_real, not pos.len(): `pos` is the PADDED bucket vector, and every consumer masks columns at or past
    // meta[1] as a bucket-tail padding token (moe_route.c:5, moe_cnt.c:24, moe_asg.c:71) or counts its
    // 256-position groups from it (gx_mask.c:29). The bucket here is what e918842 introduced.
    w.set(tables.meta, 1, n_real as i64);
    w.set(tables.meta, 2, 0);
    w.set(tables.meta, 3, 0);
    for r in 0..2 {
        for (column, &position) in pos.iter().enumerate() {
            let cs = rope(cs_all[r], position)?;
            w.set_many_f32(tables.cs[r], column * ROPE, cs);
            // cs_inv is cs with its last 64 lanes negated: copy the row, then flip the tail's signs
            w.set_many_f32(tables.cs_inv[r], column * ROPE, cs);
            let inv_start = tables.cs_inv[r] / 4 + column * ROPE;
            for d in w.0[inv_start + 64..inv_start + ROPE].iter_mut() {
                *d = (-f32::from_bits(*d as u32)).to_bits() as i32;
            }
        }
    }
    prof.mark("prep");
    Ok(())
}

/// Whether a position takes no part in an Engram n-gram: it is inside an image span.
///
/// `media` is the image spans as `(row, first, last)`: the plan's row, and absolute prompt
/// positions `[first, last)` - every image of every row's prompt, not only this chunk's. The
/// reference marks these positions DEAD, which both gives them an all-pad n-gram and stops any
/// later position's look-back at them; `fill_tokens` does the same thing with the pad token.
///
/// The row is part of the key because the mask is applied by position, and in a batched step two
/// rows share the position axis: a span of row 1 must not blank row 0's same positions. (It did,
/// and a text row's tokens hashed as pad.) Several spans, because a prompt can carry several
/// images; a step with none passes `&[]`. The scan is over the step's own spans, one or two in
/// practice and empty on every text step - so it costs what the one-span `Option` did.
/// The mask a **prefill pass** should use: the spans of the plan row it is running, rebased to
/// the row index `0` (a prefill pass holds exactly one row).
///
/// `dead_at` keys the mask by the row of the step being filled, and `set_media`'s spans are keyed
/// by **plan** row. For decode those are the same thing (`decode_pass` pushes `r` as the column),
/// but a prefill pass holds one row whose index is always `0` - so without this rebasing every
/// prefill row used **plan row 0's** mask. With an image in row 0 and a text row after it, the
/// text row's image-span positions were marked DEAD and hashed as pad (measured: the text request
/// answered "2.0." to "the capital of France", 4-6 times in 10); with the image in row 1 its own
/// tokens were never masked.
pub fn rebase_media(media: &[(usize, i64, i64)], row: Option<usize>) -> Vec<(usize, i64, i64)> {
    match row {
        Some(r) => media
            .iter()
            .filter(|(plan_row, _, _)| *plan_row == r)
            .map(|&(_, first, last)| (0, first, last))
            .collect(),
        None => media.to_vec(),
    }
}

pub fn dead_at(media: &[(usize, i64, i64)], row: usize, position: i64) -> bool {
    media
        .iter()
        .any(|&(r, first, last)| r == row && position >= first && position < last)
}

#[allow(clippy::too_many_arguments)]
fn fill_impl(
    model: &Model,
    tables: &Tables,
    host: &mut [u8],
    rows: &Rows<'_>,
    positions: &[i64],
    tokens: Option<&[i64]>,
    with_tokens: bool,
    floor: Option<i64>,
    cs_all: [&[f32]; 2],
    host_tables: &[HostTable],
    prepped: bool,
    media: &[(usize, i64, i64)],
) -> Result<Counts, String> {
    rows.validate()?;
    let t = tables.t;
    let n = positions.len();
    if n == 0 || n > t {
        return Err(format!("{n} positions for a step of {t} columns"));
    }
    if tables.prefill && rows.len() != 1 {
        return Err("a prefill step runs one row".into());
    }
    if host.len() < tables.nbytes || !tables.nbytes.is_multiple_of(4) {
        return Err("the host copy is too small or misaligned".into());
    }
    let mut prof = FillProf::new();
    if prepped {
        // the position-only tables (zero, meta, rope) are already in the host copy (`fill_prep`)
        prof.mark("zero");
        prof.mark("rope");
    } else {
        let mut pos = vec![0i64; t];
        pos[..n].copy_from_slice(positions);
        prep_tables(tables, host, &pos, n, cs_all, &mut prof)?;
    }
    let mut w = words(host, tables.nbytes)?;
    let qb = tables.qb.max(1);
    let r_count = rows.len();
    let page = PAGE_TOKENS;

    let mut pos = vec![0i64; t];
    pos[..n].copy_from_slice(positions);
    // each row's blocks: WINDOW rows and ids from logical block window_first (padded with 0), HISTORY rows from
    // block 0 (padded with -1 to at least the model's page count)
    let window_width = (0..r_count)
        .map(|k| Rows::part(rows.window, rows.window_indptr, k).len())
        .max()
        .unwrap_or(0);
    let history_width = (0..r_count)
        .map(|k| Rows::part(rows.history, rows.history_indptr, k).len())
        .max()
        .unwrap_or(0)
        .max(model.pages);
    let window = |k: usize| Rows::part(rows.window, rows.window_indptr, k);
    let window_ids = |k: usize| Rows::part(rows.window_ids, rows.window_indptr, k);
    let history = |k: usize| Rows::part(rows.history, rows.history_indptr, k);
    let mut prev_id = vec![0i64; r_count];
    let mut col_row = vec![-1i64; t];
    let mut slot_rows: Vec<(usize, i64)> = Vec::new();
    for k in 0..r_count {
        let (column, pos0, real) = (rows.column[k], rows.pos0[k], rows.real[k]);
        if real < 1 || column < 0 || (column + real) as usize > t {
            return Err(format!(
                "row {k} spans columns {column}..{} of {t}",
                column + real
            ));
        }
        if pos0 > 0 {
            prev_id[k] = own(window_ids(k), (pos0 - 1) / page - rows.window_first[k])?;
        }
        for c in column..column + real {
            col_row[c as usize] = k as i64;
        }
        for b0 in (0..real).step_by(qb) {
            slot_rows.push((k, b0));
        }
    }
    let cols: Vec<usize> = (0..t).filter(|&c| col_row[c] >= 0).collect();
    let live = |c: usize| col_row[c] >= 0;
    let mut win = vec![0i64; t];
    let mut win_id = vec![0i64; t];
    for &c in &cols {
        let k = col_row[c] as usize;
        let block = pos[c] / page - rows.window_first[k];
        win[c] = padded(window(k), window_width, block, 0)?;
        win_id[c] = padded(window_ids(k), window_width, block, 0)?;
    }
    let last: Vec<i64> = (0..r_count)
        .map(|k| rows.pos0[k] + rows.real[k] - 1)
        .collect();

    prof.mark("blocks_setup");
    // window slots, and every layer's window pages and store rows
    let sliding = model.sliding_window;
    let (win_slots, pages) = (tables.win_slots, tables.win_pages);
    if slot_rows.len() > win_slots {
        return Err(format!(
            "{} window slots for a step of {win_slots}",
            slot_rows.len()
        ));
    }
    for s in 0..win_slots {
        w.set(tables.slots, s * 8, -1);
    }
    let mut lat0 = vec![-1i64; win_slots * pages];
    // per slot: its row, first query position and first column
    let mut slot_q0 = Vec::with_capacity(slot_rows.len());
    for (s, &(k, b0)) in slot_rows.iter().enumerate() {
        let q0 = rows.pos0[k] + b0;
        let key0 = (q0 - (sliding - 1)).max(0) / page * page;
        let col0 = rows.column[k] + b0;
        slot_q0.push((k, q0, col0));
        let values = [
            0,
            model.heads * col0,
            q0,
            key0,
            last[k] + 1,
            0,
            floor.unwrap_or(0),
            sliding,
        ];
        for (lane, value) in values.into_iter().enumerate() {
            w.set(tables.slots, s * 8 + lane, value);
        }
        // THE MASK: `lat_pages` is what the window gather reads (`ds_gather_win_blk.c`, tensor 1), and a page
        // left at -1 makes it emit idx = -1, which the attention masks. A bounded replay's floor is the first
        // column pass 2 does NOT compute, so every page below it is left non-resident: the columns whose
        // windows reach into the skipped span then get a SHORT window instead of reading the zeroed rows that
        // `zero_win` writes - a zero row dequantises to a VALID key and enters the softmax at exp(0) = 1,
        // diluting every such column. `zero_win` still runs: it is issue #8's poison guard for recycled pages,
        // and this mask is additive to it, not a replacement.
        let masked = floor.map_or(0, |floor| floor.max(0) / page);
        for p in 0..pages {
            let pg = key0 / page + p as i64;
            if pg < masked {
                continue;
            }
            if pg <= last[k] / page {
                lat0[s * pages + p] =
                    padded(window(k), window_width, pg - rows.window_first[k], 0)?;
            }
        }
    }
    let mut lat_buf: Vec<i32> = Vec::with_capacity(lat0.len());
    prof.mark("slots_lat0");
    for (&lat, &offset) in tables.lat.iter().zip(&model.layer_rows) {
        lat_buf.clear();
        lat_buf.extend(lat0.iter().map(|&v| if v >= 0 { (v + offset) as i32 } else { -1 }));
        w.copy_words(lat, 0, &lat_buf);
    }
    prof.mark("lat");
    for (&table, &offset) in tables.rows.iter().zip(&model.layer_rows) {
        w.fill(table, t * 8, -1);
        for &c in &cols {
            let slot = pos[c] % page;
            w.set(table, c * 8, win[c] + slot + offset);
            w.set(table, c * 8 + 3, win[c] + page + offset);
            w.set(table, c * 8 + 4, slot);
        }
    }

    prof.mark("rows");
    // the bounded attention stream's window gather tables. wslots (8, T): field 4 = each column's visible
    // key count klen = pos+1 (the causal window includes the column's own position). win_pos.{layer} (WP,):
    // the GLOBAL positional window page table, win_pos[pp] = first latent arena row of this layer's 129-row
    // page holding absolute positions [128*pp .. +127], -1 non-resident. The window gather reads pos>>7 for
    // pos in [pos0-127, pos0+T-1] (NVIDIA get_window_topk_idxs: window [t-127, t]); prefix pages point at the
    // cached window blocks. Prefill only (the stream is prefill); decode keeps the small single-launch path.
    w.fill(tables.wslots, t * 8, 0);
    for &c in &cols {
        w.set(tables.wslots, c * 8 + 4, pos[c] + 1);
    }
    if tables.prefill {
        let wp = model.pages;
        let wf = rows.window_first[0];
        let win0 = window(0);
        let pg_lo = (positions[0] - (sliding - 1)).max(0) / page;
        let pg_hi = last[0] / page;
        // A bounded replay's floor: every page that lies WHOLLY below it is left non-resident (-1) so the
        // window gather emits `idx = -1` and masks it, instead of reading the zeroed rows `zero_win` writes.
        // A zero row dequantises to a VALID key and enters the softmax at exp(0) = 1, which dilutes every
        // column whose window reaches into the skipped span; a masked page gives that column a short window
        // instead. `zero_win` still runs - the mask is additive, and the zeroing is issue #8's poison guard
        // for recycled pages, which the mask does not replace.
        for (&table, &offset) in tables.win_pos.iter().zip(&model.layer_rows) {
            w.fill(table, wp, -1);
            for pg in pg_lo..=pg_hi {
                let block = pg - wf;
                if block >= 0 && (block as usize) < window_width && (pg as usize) < wp {
                    let base = padded(win0, window_width, block, 0)?;
                    w.set(table, pg as usize, base + offset);
                }
            }
        }
    }
    prof.mark("win_pos");
    // compressor: ratio-2 groups (completed at odd positions) and pending tokens, ratio-1 entries
    let odd: Vec<usize> = cols.iter().copied().filter(|&c| pos[c] % 2 == 1).collect();
    let groups2 = tables.groups2;
    if odd.len() > groups2 {
        return Err(format!(
            "{} ratio-2 groups for a step of {groups2}",
            odd.len()
        ));
    }
    let mut entries2 = vec![-1i64; groups2];
    for (g, &c) in odd.iter().enumerate() {
        entries2[g] = pos[c] / 2;
    }
    if !model.pending.is_empty() {
        for (g, &entry) in entries2.iter().enumerate() {
            let cs = rope(cs_all[1], if entry >= 0 { 2 * entry } else { 0 })?;
            for (lane, &value) in cs.iter().enumerate() {
                w.set_f32(tables.cs_g2, g * ROPE + lane, value);
            }
        }
    }
    let npend = model.pending.len() as i64;
    // the pending-state row of owner i for the token at `position` in WINDOW block `block`
    let pending_row = |block: i64, i: usize, position: i64| {
        (block * npend + i as i64) * PENDING_SLOTS + position / 2 % PENDING_SLOTS
    };
    for (i, (&groups, &pend)) in tables.cmp_groups.iter().zip(&tables.cmp_rows).enumerate() {
        for (g, &c) in odd.iter().enumerate() {
            let k = col_row[c] as usize;
            let inside = pos[c] > rows.pos0[k];
            w.set(groups, g * 4, if inside { c as i64 - 1 } else { -1 });
            w.set(groups, g * 4 + 1, c as i64);
            w.set(
                groups,
                g * 4 + 2,
                if inside {
                    0
                } else {
                    pending_row(prev_id[k], i, pos[c] - 1)
                },
            );
        }
        // the columns whose pending state is stored: a prefill row's last column when its position is even (the
        // next chunk or step completes the group); every even column of a decode or verify row, since a
        // rejected draft can end the committed range at any of them, each in the slot of its position
        w.fill(pend, t, -1);
        for &c in &cols {
            let k = col_row[c] as usize;
            let stored = if tables.prefill {
                c as i64 == rows.column[k] + rows.real[k] - 1 && last[k] % 2 == 0
            } else {
                pos[c] % 2 == 0
            };
            if stored {
                w.set(pend, c, pending_row(win_id[c], i, pos[c]));
            }
        }
    }
    if model.pending.len() < model.owners.len() {
        for (c, &position) in pos.iter().enumerate() {
            let cs = rope(cs_all[1], if live(c) { position } else { 0 })?;
            for (lane, &value) in cs.iter().enumerate() {
                w.set_f32(tables.cs_g1, c * ROPE + lane, value);
            }
        }
    }
    for (owner, &store) in model.owners.iter().zip(&tables.cmp_store) {
        let entries: Vec<(usize, i64, usize)> = if owner.ratio > 1 {
            w.fill(store, groups2 * 8, -1);
            odd.iter()
                .enumerate()
                .map(|(g, &c)| (g, entries2[g], col_row[c] as usize))
                .collect()
        } else {
            w.fill(store, t * 8, -1);
            cols.iter()
                .map(|&c| (c, pos[c], col_row[c] as usize))
                .collect()
        };
        for (g, j, k) in entries {
            let p = j / page;
            let lat0 = padded(history(k), history_width, p / owner.pages, -1)?
                + owner.offset
                + PAIR_ROWS * (p % owner.pages);
            let e = j % page;
            // fp4 store (ds_store_f4): lane 0 = the latent page's first row, lane 1 = the entry index;
            // the kernel derives the code/scale rows for the latent and the index page (lat0 + PAGE_ROWS).
            w.set(store, g * 8, lat0);
            w.set(store, g * 8 + 1, e);
        }
    }

    prof.mark("compressor");
    // indexer: the tiled chain's *group* tables are built on the device (``ds_ix_gslot``), not here: the fill
    // publishes only what the step itself fixes, each O(T) -- the columns' visible entries, each query block's
    // position and seen count, and the group count -- so its index work no longer grows with the number of
    // groups (it was groups x T entries per ratio, per layer).
    let mut counts = Counts {
        sparse: false,
        cand: false,
        ..Counts::default()
    };
    for (ri, ratio) in [(0usize, 1i64), (1usize, 2i64)] {
        let vis: Vec<i64> = (0..t)
            .map(|c| if live(c) { (pos[c] + 1) / ratio } else { 0 })
            .collect();
        if std::env::var("RESIN_DS41_DUMP").is_ok() && ri == 1 {
            let g = |c: usize| if c < t { vis[c] } else { -999 };
            let p = |c: usize| if c < t { pos[c] } else { -999 };
            eprintln!("[filldbg] t={t} n={n} pos0={} real={} vis[0,500,512,1535,1536,1746]=[{},{},{},{},{},{}] pos[500,1746]=[{},{}] live[500,1536,1746]=[{},{},{}]",
                rows.pos0[0], rows.real[0], g(0), g(500), g(512), g(1535), g(1536), g(1746), p(500), p(1746),
                live(500.min(t-1)), live(1536.min(t-1)), live(1746.min(t-1)));
        }
        for (c, &value) in vis.iter().enumerate() {
            w.set(tables.ix_vis[ri], c, value);
        }
        let most = vis.iter().copied().max().unwrap_or(0);
        // each query block: its first column's position and the entries its last column sees. ds_ix_gslot turns
        // these into every group's slot records on the device.
        let mut chunks = 0i64;
        for k in 0..r_count {
            let (pos0, real) = (rows.pos0[k], rows.real[k]);
            let seen_all = (pos0 + real) / ratio;
            for b0 in (0..real).step_by(qb) {
                let q = pos0 + b0;
                let seen = ((q + qb as i64) / ratio).min(seen_all);
                // the block is the one its columns fall in: b0 / qb inside a prefill chunk's single row, and
                // the column itself in a decode step (where every row is one column)
                let b = ((rows.column[k] + b0) / qb as i64) as usize;
                w.set(tables.blk[ri], 2 * b, q);
                w.set(tables.blk[ri], 2 * b + 1, seen);
                chunks = chunks.max((seen + INDEX_KEYS - 1) / INDEX_KEYS);
            }
        }
        let candidate_ratio = model.candidate.is_none_or(|(r, _)| r == ratio);
        for (c, &value) in vis.iter().enumerate() {
            let blocks_of = (value + 7) / 8;
            w.set(
                if candidate_ratio {
                    tables.ix_visb
                } else {
                    tables.ix_visb2
                },
                c,
                ((blocks_of + 63) / 64 * 64).min(model.kmax / 8),
            );
        }
        // a prefill step whose columns see few entries: a slot per query block over entries 0 .. klen - 1 (what
        // its last column sees), and the owners' latent pages of those entries
        counts.dense[ri] = tables.cslots.is_some()
            && model.dense_keys > 0
            && cols.iter().all(|&c| vis[c] <= model.dense_keys);
        if let Some(cslots) = tables.cslots.filter(|_| counts.dense[ri]) {
            let table = cslots[ri];
            w.fill(table, win_slots * 8, 0);
            for s in 0..win_slots {
                w.set(table, s * 8, -1);
            }
            let dense_pages = (model.dense_keys / page) as usize;
            let owners: Vec<(usize, &Owner)> = model
                .owners
                .iter()
                .enumerate()
                .filter(|(_, o)| o.ratio == ratio)
                .collect();
            for &(o, _) in &owners {
                w.fill(tables.cmp_lat[o], win_slots * dense_pages, -1);
            }
            for (s, &(k, q0, col0)) in slot_q0.iter().enumerate() {
                let klen = (q0 + qb as i64).min(last[k] + 1) / ratio;
                for (lane, value) in [0, model.heads * col0, q0, 0, klen, col0, ratio, 0]
                    .into_iter()
                    .enumerate()
                {
                    w.set(table, s * 8 + lane, value);
                }
                for &(o, owner) in &owners {
                    for pg in 0..dense_pages as i64 {
                        if pg * page < klen {
                            let value = padded(history(k), history_width, pg / owner.pages, -1)?
                                + owner.offset
                                + PAIR_ROWS * (pg % owner.pages);
                            w.set(tables.cmp_lat[o], s * dense_pages + pg as usize, value);
                        }
                    }
                }
            }
        }
        // The candidate prefilter and the sparse reindex arm belong to the candidate source's ratio only
        // (its top-2048 blocks gate the later layers of that same ratio). Drive them from that ratio's
        // visibility, not the last ratio's, and for prefill as well as decode.
        if candidate_ratio {
            counts.cand = model.candidate.is_some_and(|(_, topk)| most > topk * 8);
            counts.sparse =
                tables.ixsc_batches > 0 && cols.iter().all(|&c| vis[c] > model.kc);
            if counts.sparse {
                for (c, _) in vis.iter().enumerate() {
                    w.set(tables.ix_visc, c, if live(c) { model.kc } else { 0 });
                }
                // query-block batches: batch b scores its own columns (relative rc) into the bounded staging.
                // Each batch's records are rc*chunks+chunk packed into ixc_per_batch launches of ix_slots; the
                // step's native program runs batches*(per+1) ops (the per-batch selection follows its scores).
                let chunks = (model.kc / INDEX_KEYS) as usize;
                let (sb, batches, per) =
                    (tables.sparse_batch, tables.ixsc_batches, tables.ixc_per_batch);
                let total = batches * per * tables.ix_slots;
                let mut table = vec![[0i64; 8]; total];
                for row in &mut table {
                    row[0] = -1;
                }
                for b in 0..batches {
                    for rc in 0..sb {
                        let c = b * sb + rc;
                        if c >= t || !live(c) {
                            continue;
                        }
                        for chunk in 0..chunks {
                            let ri = rc * chunks + chunk;
                            let flat = (b * per + ri / tables.ix_slots) * tables.ix_slots
                                + ri % tables.ix_slots;
                            table[flat] = [
                                0,
                                model.index_heads * rc as i64,
                                model.kc - 1,
                                INDEX_KEYS * chunk as i64,
                                model.kc,
                                rc as i64,
                                1,
                                0,
                            ];
                        }
                    }
                }
                counts.ixc = batches * (per + 1);
                for (i, row) in table.iter().enumerate() {
                    for (lane, &value) in row.iter().enumerate() {
                        w.set(tables.ixsc_rec, i * 8 + lane, value);
                    }
                }
            }
        }
        // each live column's HISTORY rows, per page of this ratio. A column's row depends only on its
        // sequence's HISTORY (not the column): compute each row's page buffer once, copy to its columns.
        let per = (HISTORY_TOKENS / ratio / page) as usize;
        let blocks = tables.cmp_blocks[ri];
        let pages_n = model.pages;
        let mut row_bufs: Vec<Vec<i32>> = Vec::with_capacity(r_count);
        for k in 0..r_count {
            let hist = history(k);
            let mut buf = vec![0i32; pages_n];
            for (i, b) in buf.iter_mut().enumerate() {
                let value = padded(hist, history_width, (i / per) as i64, -1)?;
                *b = if value >= 0 {
                    (value + PAIR_ROWS * (i % per) as i64) as i32
                } else {
                    -1
                };
            }
            row_bufs.push(buf);
        }
        for c in 0..t {
            if !live(c) {
                w.fill(blocks + c * pages_n * 4, pages_n, -1);
                continue;
            }
            let k = col_row[c] as usize;
            w.copy_words(blocks, c * pages_n, &row_bufs[k]);
        }
        // the bucketed G-tile chain: each arm takes ceil(chunks / ix_chain_g) recipe launches (each ONE launch
        // carrying the device-resident running top-512; the candidate's block-max/mask is inside the recipe, and
        // the source's block-publish tail runs after the take). O(tiles/G) launches, O(1) host metadata.
        let g = tables.ix_chain_g.max(1) as i64;
        let used = ((chunks + g - 1) / g) as usize;
        counts.ix[ri] = used;
        counts.pf[ri] = used;
        // the prefilter's break-even, measured on one card at T=2048 columns (test_ds41_prefilter.py):
        // 4096 keys 0.48x, 16384 0.85x, 65536 2.64x, 93184 3.20x, 400000 4.67x. Sixteen tiles (32768 keys) is
        // the first rung that is a win; below it the plain selection is cheaper and the prefilter is skipped.
        counts.pfsel[ri] = chunks >= PREFILTER_MIN_CHUNKS;
        if std::env::var("RESIN_DS41_DEBUG_COUNTS").is_ok() {
            eprintln!(
                "[fill ri={}] chunks={} chain_g={} used={} => counts.ix={} counts.pf={}",
                ri, chunks, g, used, counts.ix[ri], counts.pf[ri]
            );
        }
    }

    prof.mark("index");
    if with_tokens {
        fill_tokens(model, tables, host, rows, n, tokens, host_tables, media)?;
    }
    prof.mark("tokens");
    prof.report(t, tables.prefill);
    Ok(counts)
}

/// `_fill_tokens`: the tables of a host copy that need the step's `n` tokens (None: the device copies the
/// previous step's samples), the tokens and their Engram rows.
#[allow(clippy::too_many_arguments)]
pub fn fill_tokens(
    model: &Model,
    tables: &Tables,
    host: &mut [u8],
    rows: &Rows<'_>,
    n: usize,
    tokens: Option<&[i64]>,
    host_tables: &[HostTable],
    media: &[(usize, i64, i64)],
) -> Result<(), String> {
    rows.validate()?;
    let t = tables.t;
    if n == 0 || n > t {
        return Err(format!("{n} tokens for a step of {t} columns"));
    }
    let mut w = words(host, tables.nbytes)?;
    let r_count = rows.len();
    // each column's absolute prompt position, from its row: the Engram mask is stated in prompt
    // positions and this function only gets the step's token columns
    let mut pos_of_column = vec![0i64; n];
    // the plan row each column belongs to; usize::MAX for a column no row holds
    let mut row_of_column = vec![usize::MAX; n];
    for k in 0..r_count {
        let (column, real) = (rows.column[k] as usize, rows.real[k] as usize);
        for j in 0..real {
            if column + j < n {
                pos_of_column[column + j] = rows.pos0[k] + j as i64;
                row_of_column[column + j] = k;
            }
        }
    }
    if let Some(tokens) = tokens {
        if tokens.len() < n {
            return Err(format!("{} tokens for {n} positions", tokens.len()));
        }
        for (c, &token) in tokens[..n].iter().enumerate() {
            // an image span's positions hash as the pad token: the device's `eg_hash` multiplies
            // `A0[tok]`, and `A0[pad_token]` is `pad_id * multiplier_0`, which is the reference's
            // own `tokens[0] = pad_id`
            let pad = model.engram.as_ref().map_or(token, |e| e.pad_token);
            w.set(
                tables.tok,
                c,
                if dead_at(media, row_of_column[c], pos_of_column[c]) {
                    pad
                } else {
                    token
                },
            );
        }
    }
    if let Some(engram) = &model.engram
        && !tables.engram.is_empty()
    {
        let older_n = engram.n - 1;
        let mut older = vec![engram.pad_id; t * older_n];
        for k in 0..r_count {
            let (column, real) = (rows.column[k] as usize, rows.real[k] as usize);
            if real != 1 && tokens.is_none() {
                return Err(
                    "a step with several columns per row needs its tokens on the host".into(),
                );
            }
            let mut seen: Vec<i64> = Rows::part(rows.before, rows.before_indptr, k).to_vec();
            let pos0 = rows.pos0[k];
            let before_len = seen.len();
            for j in 0..real {
                if j > 0 {
                    seen.push(tokens.expect("checked above")[column + j - 1]);
                }
                // the reference blocks the look-back at a dead token and keeps it blocked for every
                // older slot (`blocked = blocked | (source == DEAD)`), so an n-gram never spans an
                // image, and a dead position's own n-gram is all pad
                let mut blocked = dead_at(media, k, pos0 + j as i64);
                for (i, &token) in seen.iter().rev().take(older_n).enumerate() {
                    blocked |= dead_at(media, k, pos0 + j as i64 - 1 - i as i64);
                    let at = seen.len() - 1 - i;
                    older[(column + j) * older_n + i] = if blocked {
                        engram.pad_id
                    } else {
                        hash_token(
                            engram,
                            token,
                            column + j,
                            pos0 + j as i64 - 1 - i as i64,
                            at < before_len,
                        )?
                    };
                }
            }
        }
        let width = older_n * engram.heads;
        for &(hi, lo, e) in &tables.engram {
            let multipliers = &engram.multipliers[e * engram.n..(e + 1) * engram.n];
            for c in 0..t {
                let mut acc = 0i64;
                for i in 0..older_n {
                    acc ^= older[c * older_n + i].wrapping_mul(multipliers[i + 1]);
                    let bits = acc as u64;
                    for head in 0..engram.heads {
                        let lane = i * engram.heads + head;
                        debug_assert!(lane < width);
                        w.set(hi, c * 64 + lane, (bits >> 32) as u32 as i32 as i64);
                        w.set(lo, c * 64 + lane, (bits & 0xFFFF_FFFF) as u32 as i32 as i64);
                    }
                }
            }
        }
    }
    if let Some(engram) = &model.engram
        && !tables.engram_ids.is_empty()
    {
        let tokens = tokens.ok_or("a step that hashes on the host needs its tokens")?;
        let ids = engram_ids(engram, rows, tokens, t)?;
        let width = (engram.n - 1) * engram.heads;
        for &(table, e) in &tables.engram_ids {
            for c in 0..t {
                for j in 0..width {
                    w.set(
                        table,
                        c * width + j,
                        ids[(c * engram.layers + e) * width + j],
                    );
                }
            }
        }
    }
    if let Some(engram) = &model.engram
        && !tables.engram_emb.is_empty()
    {
        let tokens = tokens.ok_or("a step that gathers Engram on the host needs its tokens")?;
        let ids = engram_ids(engram, rows, tokens, t)?;
        engram_gather_host(engram, tables, &mut w, &ids, host_tables, t)?;
    }
    Ok(())
}

/// The shared host-gather core: dequantize `ids.len()` global rows of one host Engram table into
/// `out` (row-major `(n, 256)` f32): `out[r*256+i] = LUT[scale[row][i/32]][weight[row][i]]`. Both the
/// step fill (`engram_gather_host`) and the oracle gate call this, so they dequantize identically.
pub fn engram_gather_into(
    weight: &[u8],
    scale: &[u8],
    ids: &[i64],
    out: &mut [f32],
) -> Result<(), String> {
    let rows = weight.len() / 256;
    if !weight.len().is_multiple_of(256) || scale.len() != rows * 8 {
        return Err("host Engram table is not (rows, 256) codes + (rows, 8) scales".into());
    }
    if out.len() != ids.len() * 256 {
        return Err("the gather output is not ids.len() x 256".into());
    }
    let lut = engram_lut();
    for (r, &id) in ids.iter().enumerate() {
        let row = usize::try_from(id)
            .ok()
            .filter(|&x| x < rows)
            .ok_or_else(|| format!("Engram row {id} is outside the host table"))?;
        let codes = &weight[row * 256..row * 256 + 256];
        let scales = &scale[row * 8..row * 8 + 8];
        // e8m0 byte 255 is NaN by the format (manual ch3): reject, never substitute. The card path
        // (`engram_table`) and the numpy oracle (`engram_rows`) already check their own rows; this HOST
        // gather -- the production path for `--engram host` -- had no check at all. DEFENSIVE, not a live
        // bug: the shipped checkpoint's 6.1e9 scale bytes are all in 116..123, zero 255s (scanned). A 255
        // is a corrupt or hand-built `.scale` tensor.
        if scales.contains(&0xFF) {
            return Err(format!(
                "Engram row {row} has an e8m0 0xFF (NaN) scale; reject at load, never substitute"
            ));
        }
        let out_row = &mut out[r * 256..r * 256 + 256];
        // hoist the LUT row per 32-code block (one scale lookup, not one per code)
        for (blk, &sc) in scales.iter().enumerate() {
            let l = &lut[usize::from(sc)];
            let src = &codes[blk * 32..blk * 32 + 32];
            let dst = &mut out_row[blk * 32..blk * 32 + 32];
            for (d, &c) in dst.iter_mut().zip(src) {
                *d = l[usize::from(c)];
            }
        }
    }
    Ok(())
}

/// The host Engram gather: for each `(offset, e)` embedding table, every column `c` and lane `j`,
/// read global row `ids[(c*layers+e)*width+j]` from the layer's mmap table, dequantize its 256 codes
/// with the LUT (one E8M0 scale per 32 codes), and write `eg_emb[256*j+i, c]` — the f32 layout the
/// device's `engram_graph` reads. Runs inside the fill under `py.detach` (no GIL, no per-step Python).
///
/// Prefill shapes gather on scoped worker threads (columns are independent, the ids are a pure hash
/// of host-known prompt tokens, the LUT and the mmap tables are shared read-only); decode shapes
/// stay serial — their gather is a few dozen rows and the decode floor is not to be perturbed.
fn engram_gather_host(
    engram: &Engram,
    tables: &Tables,
    w: &mut Words<'_>,
    ids: &[i64],
    host_tables: &[HostTable],
    t: usize,
) -> Result<(), String> {
    let threads = gather_threads(tables.prefill, t);
    if threads <= 1 {
        engram_gather_serial(engram, tables, w, ids, host_tables, t)
    } else {
        engram_gather_threaded(engram, tables, w, ids, host_tables, t, threads)
    }
}

/// The gather's worker count: `RESIN_DS41_GATHER_THREADS` (default 8, 0/1: serial), capped by the
/// column count and the box's cores. Prefill only — a decode shape always returns 1.
fn gather_threads(prefill: bool, t: usize) -> usize {
    if !prefill {
        return 1;
    }
    static CFG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cfg = *CFG.get_or_init(|| {
        std::env::var("RESIN_DS41_GATHER_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8)
    });
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    cfg.min(t).min(cores).max(1)
}

/// The serial gather: one column at a time through a scratch row buffer, then a bulk write.
fn engram_gather_serial(
    engram: &Engram,
    tables: &Tables,
    w: &mut Words<'_>,
    ids: &[i64],
    host_tables: &[HostTable],
    t: usize,
) -> Result<(), String> {
    let width = (engram.n - 1) * engram.heads;
    let mut col_ids = vec![0i64; width];
    let mut scratch = vec![0f32; width * 256];
    for &(offset, e) in &tables.engram_emb {
        let ht = host_tables
            .get(e)
            .ok_or_else(|| format!("no host Engram table for layer index {e}"))?;
        for c in 0..t {
            for j in 0..width {
                col_ids[j] = ids[(c * engram.layers + e) * width + j];
            }
            engram_gather_into(ht.weight, ht.scale, &col_ids, &mut scratch)?;
            let base = c * (256 * width);
            w.set_many_f32(offset, base, &scratch);
        }
    }
    Ok(())
}

/// The threaded gather: each layer's embedding region is split into contiguous column ranges, one
/// per scoped worker, and every worker dequantizes its columns straight into its own disjoint slice
/// of the host image (no scratch, no second copy). The mmap tables and the LUT are shared read-only;
/// the workers touch no Python and no device state, so this is safe under the fill's `py.detach`.
/// A worker's error (or panic) fails the fill; partial writes are harmless — an errored fill is
/// never uploaded.
fn engram_gather_threaded(
    engram: &Engram,
    tables: &Tables,
    w: &mut Words<'_>,
    ids: &[i64],
    host_tables: &[HostTable],
    t: usize,
    threads: usize,
) -> Result<(), String> {
    let width = (engram.n - 1) * engram.heads;
    let stride = 256 * width; // f32 words one column occupies in an embedding table
    let per = t.div_ceil(threads);
    let ranges: Vec<(usize, usize)> = (0..threads)
        .map(|k| (k * per, ((k + 1) * per).min(t)))
        .filter(|&(a, b)| a < b)
        .collect();
    let all: &mut [i32] = w.0;
    for &(offset, e) in &tables.engram_emb {
        let ht = host_tables
            .get(e)
            .ok_or_else(|| format!("no host Engram table for layer index {e}"))?;
        let layer = &mut all[offset / 4..offset / 4 + t * stride];
        // the workers' disjoint column slices of this layer's region
        let mut rest = layer;
        let mut slices = Vec::with_capacity(ranges.len());
        for &(c0, c1) in &ranges {
            let (mine, tail) = rest.split_at_mut((c1 - c0) * stride);
            slices.push(mine);
            rest = tail;
        }
        let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(ranges.len());
            for (&(c0, c1), slice) in ranges.iter().zip(slices) {
                handles.push(scope.spawn(move || -> Result<(), String> {
                    for c in c0..c1 {
                        let col = &ids[(c * engram.layers + e) * width..][..width];
                        let dst = &mut slice[(c - c0) * stride..][..stride];
                        // SAFETY: i32 and f32 have identical size and alignment; the host image is
                        // 4-byte aligned (words()) and every table offset is a multiple of 4; this
                        // worker exclusively owns its column range's slice for the whole gather.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f32>(), stride)
                        };
                        engram_gather_into(ht.weight, ht.scale, col, out)?;
                    }
                    Ok(())
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("an Engram gather worker panicked".into()))
                })
                .collect()
        });
        for r in results {
            r?;
        }
    }
    Ok(())
}

/// Cross-chunk Engram prefetch: gather one prefill chunk's `eg_emb` into a caller-owned host buffer,
/// ahead of the step that will consume it, so the gather overlaps the previous chunk's device submit.
///
/// `before` are the `engram.n - 1` (or fewer) tokens immediately before `pos0` and `tokens` the chunk's
/// own `n` tokens — exactly what the consuming step's `Rows` carries (the context keeps only the newest
/// tokens, and `engram_ids` reads no further back). The buffer is layer-major: layer `e`'s `t` columns
/// of `256 * width` f32 at byte `e * t * 256 * width * 4`, the layout `engram_gather_host` writes. This
/// calls the SAME `engram_ids` + `engram_gather_host` as the step fill, so a matching chunk's bytes are
/// bit-identical to gathering in place; the caller copies them into the image and skips the fill's gather.
pub fn engram_prefetch_gather(
    engram: &Engram,
    host_tables: &[HostTable],
    before: &[i64],
    tokens: &[i64],
    pos0: i64,
    t: usize,
    out: &mut [u8],
) -> Result<(), String> {
    let n = tokens.len();
    let width = (engram.n - 1) * engram.heads;
    let per = t * 256 * width * 4;
    let column = [0i64];
    let pos = [pos0];
    let real = [n as i64];
    let before_indptr = [0i64, before.len() as i64];
    // engram_ids reads only column/pos0/real/before; the window and history parts are unused here.
    let empty = [0i64, 0];
    let rows = Rows {
        column: &column,
        pos0: &pos,
        real: &real,
        window_first: &column,
        window_indptr: &empty,
        window: &[],
        window_ids: &[],
        history_indptr: &empty,
        history: &[],
        before_indptr: &before_indptr,
        before,
    };
    let ids = engram_ids(engram, &rows, tokens, t)?;
    let tables = Tables {
        t,
        prefill: true,
        engram_emb: (0..engram.layers).map(|e| (e * per, e)).collect(),
        nbytes: engram.layers * per,
        ..Tables::default()
    };
    let mut w = words(out, tables.nbytes)?;
    engram_gather_host(engram, &tables, &mut w, &ids, host_tables, t)
}

/// A DSpark draft step's settings: the drafted block, its noise token, and the drafter's stages (the last layers
/// of `layer_rows`).
#[derive(Clone, Copy, Debug)]
pub struct Draft {
    pub block: usize,
    pub noise: i64,
    pub stages: usize,
}

/// Which decode steps draft (DSpark): with drafting on, a step of up to `rows` rows verifies each row's anchor
/// and `tokens` drafts, and the Engine leases `tokens` positions past each row's token. Other steps, and every
/// step while drafting is off, decode one token a row and lease no lookahead.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Drafting {
    /// the drafts a speculative step verifies (0: no DSpark)
    pub tokens: i64,
    /// the most rows a speculative step takes
    pub rows: usize,
    /// the runner's switch
    pub on: bool,
    /// a follower rank: the driver's decision for the call it replays (it decides for every rank)
    pub decided: Option<bool>,
}

impl Drafting {
    /// The KV lease: the positions the Engine leases past a decode row's token in a step of `rows` rows.
    /// This is the runner's switch, NOT this step's decision.
    ///
    /// The Engine sizes every decode plan's lease from the runner's switch (`cache_write_lookahead_tokens`,
    /// gated by `max_speculative_rows`), and its cache check requires a plan's block table to be exactly the
    /// leased range. So this must not follow `decided`: a step the draft policy runs plain still sits under
    /// the lease a later verify step writes into -- that is what makes the probe possible -- and a lease that
    /// shrank with the decision would make the plan's own table too long for its check. On a follower the
    /// driver's lease arrives in the step frame and wins (`Ds41Executor::decode_lookahead`), because a
    /// follower's own switch is not the driver's.
    pub fn lease(&self, rows: usize) -> i64 {
        if self.on && self.tokens > 0 && rows <= self.rows {
            self.tokens
        } else {
            0
        }
    }

    /// Who decides this step: `Some` when this rank must not ask a policy -- a follower replays the
    /// driver's decision, and a rank that cannot draft at all has nothing to decide. `None` means the
    /// deciding rank asks the policy, once a decode step.
    pub fn deciding(&self, rows: usize) -> Option<bool> {
        if let Some(decision) = self.decided {
            return Some(decision);
        }
        (!self.on || self.tokens <= 0 || rows > self.rows).then_some(false)
    }
}

/// `_fill_draft`: a draft step's tables. Row b's block is in columns b block .. b block + block - 1 at positions
/// pos0 .. (their RoPE), each column's window slot over the stages' pages of the target's last positions before
/// pos0 (the block's own keys are not stored), and the block keys' columns and slots. `anchors`: each row's
/// anchor token (at its pos0).
pub fn fill_draft(
    model: &Model,
    tables: &Tables,
    host: &mut [u8],
    rows: &Rows<'_>,
    anchors: &[i64],
    draft: Draft,
    cs_all: [&[f32]; 2],
) -> Result<(), String> {
    rows.validate()?;
    let (bidx, lslots, anchor) = tables.draft.ok_or("this shape has no draft tables")?;
    let (t, k, b) = (tables.t, draft.block, rows.len());
    let n = b * k;
    if n > t || anchors.len() != b || draft.stages > tables.lat.len() {
        return Err(format!("{b} rows of {k} drafts for a step of {t} columns"));
    }
    if host.len() < tables.nbytes || !tables.nbytes.is_multiple_of(4) {
        return Err("the host copy is too small or misaligned".into());
    }
    host[..tables.nbytes].fill(0);
    let mut w = words(host, tables.nbytes)?;
    let page = PAGE_TOKENS;
    let sliding = model.sliding_window;
    let mut pos = vec![0i64; t];
    for c in 0..n {
        let (r, i) = (c / k, c % k);
        w.set(tables.tok, c, if i == 0 { anchors[r] } else { draft.noise });
        pos[c] = rows.pos0[r] + i as i64;
    }
    w.set(tables.meta, 0, rows.pos0[0]);
    w.set(tables.meta, 1, n as i64);
    for r in 0..2 {
        for (column, &position) in pos.iter().enumerate() {
            let cs = rope(cs_all[r], position)?;
            w.set_many_f32(tables.cs[r], column * ROPE, cs);
            // cs_inv is cs with its last 64 lanes negated: copy the row, then flip the tail's signs
            w.set_many_f32(tables.cs_inv[r], column * ROPE, cs);
            let inv_start = tables.cs_inv[r] / 4 + column * ROPE;
            for d in w.0[inv_start + 64..inv_start + ROPE].iter_mut() {
                *d = (-f32::from_bits(*d as u32)).to_bits() as i32;
            }
        }
    }
    let pages = tables.win_pages;
    for s in 0..tables.win_slots {
        w.set(tables.slots, s * 8, -1);
    }
    let mut lat0 = vec![-1i64; tables.win_slots * pages];
    for c in 0..n {
        let r = c / k;
        let start = rows.pos0[r];
        // every column's window ends at the position before its anchor
        let q = start - 1;
        let key0 = (q - (sliding - 1)).max(0) / page * page;
        let values = [0, model.heads * c as i64, q, key0, start, 0, 0, sliding];
        for (lane, value) in values.into_iter().enumerate() {
            w.set(tables.slots, c * 8 + lane, value);
        }
        let window = Rows::part(rows.window, rows.window_indptr, r);
        let first = rows.window_first[r];
        for p in 0..pages {
            let idx = key0 / page + p as i64 - first;
            if q >= 0 && idx >= 0 && (idx as usize) < window.len() && idx + first <= q / page {
                lat0[c * pages + p] = window[idx as usize];
            }
        }
    }
    for &table in &tables.lat {
        w.fill(table, tables.win_slots * pages, -1);
    }
    for &table in &tables.rows {
        w.fill(table, t * 8, -1); // nothing stored
    }
    let layers = tables.lat.len();
    for (&table, &offset) in tables.lat[layers - draft.stages..]
        .iter()
        .zip(&model.layer_rows[layers - draft.stages..])
    {
        for (index, &value) in lat0.iter().enumerate() {
            w.set(table, index, if value >= 0 { value + offset } else { -1 });
        }
    }
    for c in 0..n {
        for j in 0..k {
            w.set(bidx, c * k + j, ((c / k) * k + j) as i64);
        }
    }
    for s in 0..t {
        w.set(lslots, s * 8, -1);
    }
    for c in 0..n {
        let values = [
            0,
            model.heads * c as i64,
            k as i64,
            0,
            k as i64,
            c as i64,
            0,
            0,
        ];
        for (lane, value) in values.into_iter().enumerate() {
            w.set(lslots, c * 8 + lane, value);
        }
    }
    for (r, &token) in anchors.iter().enumerate() {
        w.set(anchor, r, token);
    }
    Ok(())
}

/// The Engram map's compressed id for `token`, or `None` when the token is not in the vocabulary.
fn compressed(engram: &Engram, token: i64) -> Option<i64> {
    usize::try_from(token)
        .ok()
        .and_then(|token| engram.token_map.get(token))
        .copied()
}

/// What the hash uses for `token`, or the error a token in the model's own stream must keep.
///
/// A token outside the vocabulary that came from a row's *recorded* tokens is hashed as the pad id. The
/// record is the runner's own memory of committed tokens and the hash is its only reader, so a stale value
/// there should cost one position its history rather than the whole step -- which is what the production
/// failure cost, all the way up to the server process. Note what that buys: the position hashes as if its
/// history were pad, which is a definite, lane-dependent id (a real table row) and not "no contribution".
/// That is the convention the reference uses for a blocked position, and for a token it cannot compress the
/// reference has no value at all.
///
/// A token outside the vocabulary that came from the chunk itself is different: it is in the model's token
/// stream and the embed gather consumes it, so it keeps the hard error. Clamping that one would turn a loud
/// crash into a silent garbage embedding row.
fn hash_token(
    engram: &Engram,
    token: i64,
    column: usize,
    position: i64,
    from_record: bool,
) -> Result<i64, String> {
    if let Some(id) = compressed(engram, token) {
        return Ok(id);
    }
    if from_record {
        log::warn!(
            target: "resin::engram",
            "engram: token {token} is outside the vocabulary of {} tokens: reached from column {column} at \
             position {position}, in the row's recorded tokens; hashed as the pad token, so that position hashes as \
             if its history were pad. The Engram hash is the only reader of the record, so this is a stale \
             value in the record rather than a token the model emitted.",
            engram.token_map.len()
        );
        Ok(engram.pad_id)
    } else {
        Err(format!(
            "token {token} is outside the vocabulary of {} tokens: reached from column {column} at position \
             {position}, in the chunk's own tokens",
            engram.token_map.len()
        ))
    }
}

/// `_engram_ids`: every column's hash ids, (t, layers, (n - 1) heads) (padding columns: row 0). Each column hashes
/// its token and the n - 1 before it (a row's `before`, then its own tokens), newest first, `pad_id` before
/// the sequence's start.
fn engram_ids(
    engram: &Engram,
    rows: &Rows<'_>,
    tokens: &[i64],
    t: usize,
) -> Result<Vec<i64>, String> {
    let (n, heads, layers) = (engram.n, engram.heads, engram.layers);
    let width = (n - 1) * heads;
    let mut out = vec![0i64; t * layers * width];
    let mut window = vec![0i64; n];
    for k in 0..rows.len() {
        let (column, pos0, real) = (rows.column[k] as usize, rows.pos0[k], rows.real[k] as usize);
        if tokens.len() < column + real {
            return Err(format!(
                "{} tokens for columns up to {}",
                tokens.len(),
                column + real
            ));
        }
        let before = Rows::part(rows.before, rows.before_indptr, k);
        let seq = |at: i64| -> i64 {
            let at = at.max(0) as usize;
            if at < before.len() {
                before[at]
            } else {
                tokens[column + at - before.len()]
            }
        };
        for j in 0..real {
            for (back, slot) in window.iter_mut().enumerate() {
                let at = before.len() as i64 + j as i64 - back as i64;
                *slot = if pos0 + (j as i64) < back as i64 {
                    engram.pad_id
                } else {
                    hash_token(
                        engram,
                        seq(at),
                        column + j,
                        pos0 + j as i64 - back as i64,
                        at < before.len() as i64,
                    )?
                };
            }
            let c = column + j;
            for e in 0..layers {
                let multipliers = &engram.multipliers[e * n..(e + 1) * n];
                let mut rolling = window[0].wrapping_mul(multipliers[0]);
                for i in 1..n {
                    rolling ^= window[i].wrapping_mul(multipliers[i]);
                    for head in 0..heads {
                        let prime = engram.primes[(e * (n - 1) + i - 1) * heads + head];
                        let lane = (i - 1) * heads + head;
                        out[(c * layers + e) * width + lane] =
                            rolling.rem_euclid(prime) + engram.offsets[e * width + lane];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Whether a prefill row runs with bounded replay, the layers after the cut only on the prompt's positions from
/// `floor` on: with a cut and a replay span, when the prompt is longer than the span, and when the row scores no prompt
/// logprobs (a scored row needs every layer at every position, so it runs whole). The choice is the row's own, not its
/// step's: every chunk of a prompt must make the same one, because a chunk that runs whole after replayed chunks reads
/// windows of the layers after the cut that those chunks did not write.
pub fn replays(cut: bool, replay: i64, floor: i64, scored: bool) -> bool {
    cut && replay > 0 && floor > 0 && !scored
}

/// A run of 32-bit words of the arena to set to zero: from arena row `row`, byte `4 * word` into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroRun {
    pub row: i64,
    /// the first 32-bit word of the run, within the row (0..128)
    pub word: i64,
    pub words: u32,
}

/// The arena rows a replayed chunk must zero: the WINDOW latent pages of the layers at and after the cut,
/// for the positions before `floor` that the chunk skips (``replays``).
///
/// A replayed chunk runs the layers after the cut over its KEPT columns only, so the upper layers' window KV
/// of the skipped positions ``[positions[0], floor)`` is never written -- while every kept column's sliding
/// window reaches back 127 positions and reads them (``ds_gather_win_blk`` trusts the arena: a page's first
/// row comes from ``win_pos[pos >> 7]``, and the token's 512 fp8 codes are page row ``pos & 127`` with its f32
/// scale in the page's 129th row at byte ``4 * (pos & 127)``). A cold run is benign only because the arena is
/// zeroed once at startup; after the first block reuse those rows hold a previous owner's bytes, and one
/// reused row holding e4m3 NaN codes poisons the first layer after the cut (issue #8: every logit NaN, the
/// sampler's token 0, a BOS storm). So every replayed chunk restores the cold invariant for the span it skips:
/// both the code rows AND their scale words, because ``0.0 * NaN`` is NaN.
///
/// The rows come from the row's own block table (``rows.window`` from ``window_first``), by the same
/// arithmetic the fill's ``win_pos`` uses. A page the row does not hold (a non-resident block) is skipped
/// exactly as the gather skips it (``win_pos`` is -1 there: an invalid key) -- this never names a -1 row.
/// Runs are per page: a span crossing a page boundary is two runs, since the scale row is per page.
pub fn skipped_window_zeroes(
    model: &Model,
    rows: &Rows<'_>,
    positions: &[i64],
    floor: i64,
    cut: usize,
    arena_rows: i64,
) -> Result<Vec<ZeroRun>, String> {
    if cut >= model.layer_rows.len() {
        return Err(format!("cut layer {cut} has no window page"));
    }
    let mut out = Vec::new();
    if positions.is_empty() {
        return Ok(out);
    }
    let pos0 = positions[0];
    if floor <= pos0 {
        return Ok(out);
    }
    let page = PAGE_TOKENS;
    let r_count = rows.len();
    if r_count == 0 {
        return Err("a replayed chunk needs a row".into());
    }
    let window_width = (0..r_count)
        .map(|k| Rows::part(rows.window, rows.window_indptr, k).len())
        .max()
        .unwrap_or(0);
    let window = |k: usize| Rows::part(rows.window, rows.window_indptr, k);
    for pg in pos0.div_euclid(page)..=(floor - 1).div_euclid(page) {
        // the positions of this page that the chunk skips
        let lo = pg * page;
        let r_first = (pos0 - lo).max(0);
        let r_last = (floor - 1 - lo).min(page - 1);
        if r_first > r_last {
            continue;
        }
        // The fill's own `win_pos` arithmetic (`padded(win0, window_width, block, 0)`), with two differences
        // that cannot change an answer here. It omits the fill's `(pg as usize) < wp` guard: a page past the
        // table is one the gather reads as -1, so zeroing it changes nothing. And the pad value is 0, so a
        // block inside `window_width` but past row 0's own list reads as "page at arena row 0" (the null
        // slab) rather than non-resident -- pre-existing and shared with the fill, and it does not fire here
        // because every column of a chunk has the same window width, so row 0's list is the whole width.
        let block = pg - rows.window_first[0];
        if block < 0 || block as usize >= window_width {
            continue; // not the row's page: the gather reads -1 here, nothing to zero
        }
        let base = padded(window(0), window_width, block, 0)?;
        if base < 0 {
            continue; // a null page: an invalid key to the gather, as above
        }
        for &offset in &model.layer_rows[cut..] {
            let first = base + offset;
            // the token rows r_first ..= r_last, 128 words each
            for r in r_first..=r_last {
                out.push(ZeroRun {
                    row: first + r,
                    word: 0,
                    words: 128,
                });
            }
            // their scales: f32 at byte 4*r of the page's 129th row
            out.push(ZeroRun {
                row: first + 128,
                word: r_first,
                words: u32::try_from(r_last - r_first + 1).map_err(|_| "a page of 128 tokens")?,
            });
        }
    }
    for run in &out {
        if run.row < 0 || run.row >= arena_rows || run.word < 0 || run.word + run.words as i64 > 128 {
            return Err(format!(
                "a zero run outside the arena: row {} word {} + {} of {arena_rows} rows",
                run.row, run.word, run.words
            ));
        }
    }
    Ok(out)
}

/// The `zero_win` program of a replayed chunk: one section of a `Take` of the first ``registers[register]``
/// of its memsets (``skipped_window_zeroes``, each a 32-bit-word memset at the arena address of its run), so
/// a step that takes 0 runs makes no call. The executor runs it ahead of the kept pass's sections, after
/// pass 1 and before any kept column's window gather reads a skipped row. None: no runs.
// The arguments are the chunk's own: its rows, its positions, its floor, the cut, the arena the runs address
// and the register that takes them -- the same set `Ds41Fill::zero_win` and the executor both pass through.
#[allow(clippy::too_many_arguments)]
pub fn zero_win_program(
    model: &Model,
    rows: &Rows<'_>,
    positions: &[i64],
    floor: i64,
    cut: usize,
    arena: u64,
    arena_rows: i64,
    registers: usize,
    register: crate::step::Register,
) -> Result<Option<(crate::step::Program, usize, usize)>, String> {
    let runs = skipped_window_zeroes(model, rows, positions, floor, cut, arena_rows)?;
    if runs.is_empty() {
        return Ok(None);
    }
    let mut builder = crate::step::Builder::new(registers);
    builder.section("zero_win")?;
    builder.take(register)?;
    for run in &runs {
        let offset = run
            .row
            .checked_mul(512)
            .and_then(|bytes| bytes.checked_add(4 * run.word))
            .ok_or_else(|| format!("a zero run overflows: row {} word {}", run.row, run.word))?;
        let dst = arena
            .checked_add(offset as u64)
            .ok_or_else(|| format!("the arena address {arena:#x} + {offset} overflows"))?;
        builder.push(crate::step::Op::Memset {
            dst: dst.into(),
            value: 0,
            count: u64::from(run.words).into(),
        })?;
    }
    builder.end()?;
    let program = builder.finish()?;
    let section = program
        .section("zero_win")
        .ok_or_else(|| "the zero_win program has no zero_win section".to_owned())?;
    Ok(Some((program, section, runs.len())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexing_follows_numpy() {
        // a padded row: negative indices count from the padded end; past the row's values, the padding
        assert_eq!(padded(&[5, 6], 4, 1, -1), Ok(6));
        assert_eq!(padded(&[5, 6], 4, 3, -1), Ok(-1));
        assert_eq!(padded(&[5, 6], 4, -3, -1), Ok(6));
        assert!(padded(&[5, 6], 4, 4, -1).is_err());
        // a row's own values: negative indices count from its own end
        assert_eq!(own(&[5, 6, 7], -1), Ok(7));
        assert!(own(&[5, 6, 7], 3).is_err());
    }

    #[test]
    fn rows_must_delimit_their_parts() {
        let one = [0i64];
        let indptr = [0i64, 1];
        let values = [9i64];
        let rows = Rows {
            column: &one,
            pos0: &one,
            real: &[1],
            window_first: &one,
            window_indptr: &indptr,
            window: &values,
            window_ids: &values,
            history_indptr: &indptr,
            history: &values,
            before_indptr: &[0, 0],
            before: &[],
        };
        assert!(rows.validate().is_ok());
        let short = Rows {
            history_indptr: &[0, 2],
            ..rows
        };
        assert!(short.validate().is_err());
    }

    #[test]
    fn a_misaligned_or_short_host_copy_is_rejected() {
        let model = Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows: vec![],
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: None,
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,
        };
        let tables = Tables {
            t: 1,
            ix_slots: 16,
            nbytes: 1024,
            ..Tables::default()
        };
        let one = [0i64];
        let rows = Rows {
            column: &one,
            pos0: &one,
            real: &[1],
            window_first: &one,
            window_indptr: &[0, 1],
            window: &[1],
            window_ids: &[1],
            history_indptr: &[0, 1],
            history: &[1],
            before_indptr: &[0, 0],
            before: &[],
        };
        let cs = vec![0f32; 128];
        let mut host = vec![0u8; 512];
        let error = fill(
            &model,
            &tables,
            &mut host,
            &rows,
            &[0],
            None,
            true,
            None,
            [&cs, &cs],
            &[],
            &[],
        );
        assert!(error.is_err());
    }

    #[test]
    fn the_fill_leaves_the_zero_ranges_to_the_device_by_default() {
        // The io program clears the not-written-whole ranges on the device (native._device_zero), so `fill`
        // must NOT touch them: a poisoned range survives the fill. With `RESIN_DS41_HOST_ZERO=1` the old
        // host pass is restored and the same range is cleared — so this gate is RED on that arm, by design:
        // it pins the default, and the env is the A/B control.
        let host_zeroing = std::env::var("RESIN_DS41_HOST_ZERO").is_ok_and(|v| v == "1");
        let model = Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows: vec![],
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: None,
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,
        };
        // the `blk_is_per_ratio` fixture (a valid 32-column prefill step) plus a poisoned zero range in a
        // byte region no table of this fixture touches
        let tables = Tables {
            t: 32,
            prefill: true,
            qb: 32,
            win_slots: 1,
            win_pages: 3,
            groups2: 17,
            ix_slots: 8,
            ix_tp: 1,
            ix_lpg: 1,
            ix_chain_g: 8,
            ix_rows: 2048,
            nbytes: 200000,
            meta: 0,
            cs: [1000, 20000],
            cs_inv: [40000, 60000],
            slots: 80000,
            ix_vis: [81000, 82000],
            ix_visb: 83000,
            ix_visb2: 84000,
            cmp_blocks: [85000, 86000],
            blk: [90000, 91000],
            zero: vec![(150000, 160000)],
            ..Tables::default()
        };
        let zero = [0i64];
        let real = [32i64];
        let rows = Rows {
            column: &zero,
            pos0: &zero,
            real: &real,
            window_first: &zero,
            window_indptr: &[0, 1],
            window: &[0],
            window_ids: &[0],
            history_indptr: &[0, 1],
            history: &[0],
            before_indptr: &[0, 0],
            before: &[],
        };
        let cs = vec![0f32; 32 * 128];
        let mut host = vec![0xABu8; 200000];
        fill(&model, &tables, &mut host, &rows, &(0..32).collect::<Vec<i64>>(), None, false, None,
             [&cs, &cs], &[], &[]).unwrap();
        // the range the device clears is left exactly as it was (or cleared, on the host-zero arm)
        if host_zeroing {
            assert!(host[150000..160000].iter().all(|&b| b == 0));
        } else {
            assert!(host[150000..160000].iter().all(|&b| b == 0xAB));
        }
        // and the fill still wrote its own tables (so this is a moved zero, not a missing one)
        let word = |off: usize| i32::from_le_bytes(host[off..off + 4].try_into().unwrap());
        assert_eq!(word(tables.blk[0] + 4), 32);
    }

    /// DEV-ONLY (the regression this pins is not on main: `e918842` is not an ancestor of `953a08b`).
    /// The fill must publish the REAL column count in `meta[1]`, not the bucket. `moe_route` masks every
    /// column at or past `meta[1]` as a bucket-tail padding token ("Padding tokens (t >= meta[1], a prefill
    /// chunk's bucket tail) get ids -1 and weights 0", `moe_route.c:5`), `moe_cnt` and `moe_asg` clamp their
    /// token ranges to it, and `gx_mask` derives its 256-position group count from it. With the bucket there
    /// the masking is dead and up to T - n_real phantom columns are routed, counted and packed on every
    /// prefill chunk. A partial bucket is the case that fires: 28 real columns in a 32-column bucket.
    #[test]
    fn a_partial_buckets_meta_is_the_real_column_count_not_the_bucket() {
        let model = Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows: vec![],
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: None,
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,
        };
        // the `blk_is_per_ratio` fixture: a valid prefill step of 32 columns
        let tables = Tables {
            t: 32,
            prefill: true,
            qb: 32,
            win_slots: 1,
            win_pages: 3,
            groups2: 17,
            ix_slots: 8,
            ix_tp: 1,
            ix_lpg: 1,
            ix_chain_g: 8,
            ix_rows: 2048,
            nbytes: 200000,
            // the real table image puts meta at 256 (the probe on the checkpoint's geometry); at 0
            // it collides with this fixture's other default-offset tables, which clobber it
            meta: 256,
            cs: [1000, 20000],
            cs_inv: [40000, 60000],
            slots: 80000,
            ix_vis: [81000, 82000],
            ix_visb: 83000,
            ix_visb2: 84000,
            cmp_blocks: [85000, 86000],
            blk: [90000, 91000],
            // the fill writes 8*T words of `wslots`; at this fixture's default 0 that would run over meta
            wslots: 140000,
            zero: vec![(150000, 160000)],
            ..Tables::default()
        };
        let zero = [0i64];
        let real = [28i64];
        let rows = Rows {
            column: &zero,
            pos0: &zero,
            real: &real,
            window_first: &zero,
            window_indptr: &[0, 1],
            window: &[0],
            window_ids: &[0],
            history_indptr: &[0, 1],
            history: &[0],
            before_indptr: &[0, 0],
            before: &[],
        };
        let cs = vec![0f32; 32 * 128];
        let mut host = vec![0u8; 200000];
        // 28 real columns in a 32-column bucket, from position 0
        fill(
            &model,
            &tables,
            &mut host,
            &rows,
            &(0..28).collect::<Vec<i64>>(),
            None,
            false,
            None,
            [&cs, &cs],
            &[],
            &[],
        )
        .unwrap();
        let word = |off: usize| i32::from_le_bytes(host[off..off + 4].try_into().unwrap());
        assert_eq!(word(tables.meta), 0, "meta[0] is the step's first position");
        assert_eq!(
            word(tables.meta + 4),
            28,
            "meta[1] is n_real: moe_route/moe_cnt/moe_asg mask t >= meta[1] as bucket-tail padding, and \
             gx_mask counts its 256-position groups from it; the bucket here is 32"
        );
        assert_eq!(word(tables.meta + 8), 0, "meta[2]");
        assert_eq!(word(tables.meta + 12), 0, "meta[3]");
    }

    #[test]
    fn blk_is_per_ratio() {
        // The host fill must write each ratio's query-block `seen` to its OWN blk table: ratio-1 gslot reads
        // blk1, ratio-2 gslot reads blk2. A shared table (ratio-2 written last) left ratio-1 records with
        // ratio-2 seen/klen, corrupting ratio-1 top-512 selection at vis>512 (the 512k context goal).
        let model = Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows: vec![],
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: None,
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,
        };
        let tables = Tables {
            t: 32,
            prefill: true,
            qb: 32,
            win_slots: 1,
            win_pages: 3,
            groups2: 17,
            ix_slots: 8,
            ix_tp: 1,
            ix_lpg: 1,
            ix_chain_g: 8,
            ix_rows: 2048,
            nbytes: 200000,
            meta: 0,
            cs: [1000, 20000],
            cs_inv: [40000, 60000],
            slots: 80000,
            ix_vis: [81000, 82000],
            ix_visb: 83000,
            ix_visb2: 84000,
            cmp_blocks: [85000, 86000],
            blk: [90000, 91000],
            ..Tables::default()
        };
        let zero = [0i64];
        let real = [32i64];
        let rows = Rows {
            column: &zero,
            pos0: &zero,
            real: &real,
            window_first: &zero,
            window_indptr: &[0, 1],
            window: &[0],
            window_ids: &[0],
            history_indptr: &[0, 1],
            history: &[0],
            before_indptr: &[0, 0],
            before: &[],
        };
        let cs = vec![0f32; 32 * 128];
        let mut host = vec![0u8; 200000];
        fill(&model, &tables, &mut host, &rows, &(0..32).collect::<Vec<i64>>(), None, false, None,
             [&cs, &cs], &[], &[]).unwrap();
        let word = |off: usize| i32::from_le_bytes(host[off..off + 4].try_into().unwrap());
        // block 0: lane 0 the first position (0), lane 1 the entries its last column sees
        assert_eq!(word(tables.blk[0]), 0);
        assert_eq!(word(tables.blk[0] + 4), 32); // ratio 1: (0 + 32) / 1
        assert_eq!(word(tables.blk[1]), 0);
        assert_eq!(word(tables.blk[1] + 4), 16); // ratio 2: (0 + 32) / 2
    }

    #[test]
    fn the_lease_is_the_switch_and_the_decision_is_the_drivers() {
        let on = Drafting {
            tokens: 3,
            rows: 2,
            on: true,
            decided: None,
        };
        // the lease: the runner's switch, by rows
        assert_eq!(
            (1..=4).map(|rows| on.lease(rows)).collect::<Vec<_>>(),
            [3, 3, 0, 0]
        );
        let off = Drafting { on: false, ..on };
        assert!((1..=64).all(|rows| off.lease(rows) == 0));
        // a runner without DSpark leases nothing
        let none = Drafting { tokens: 0, ..on };
        assert_eq!(none.lease(1), 0);
        // the decision: a follower takes the driver's, whatever its own switch says
        assert_eq!(
            Drafting {
                decided: Some(false),
                ..on
            }
            .deciding(1),
            Some(false)
        );
        assert_eq!(
            Drafting {
                decided: Some(true),
                on: false,
                ..on
            }
            .deciding(1),
            Some(true)
        );
        // but the LEASE does not follow the decision: the plan's block table is sized by the switch, and
        // a plain step still sits under the lease a verify step writes into
        let plain = Drafting {
            decided: Some(false),
            ..on
        };
        assert_eq!(plain.lease(1), 3);
    }

    #[test]
    fn only_the_deciding_rank_asks_the_policy() {
        let on = Drafting {
            tokens: 3,
            rows: 2,
            on: true,
            decided: None,
        };
        // the deciding rank: `None` means ask the policy, once a decode step
        assert_eq!(on.deciding(1), None);
        assert_eq!(on.deciding(2), None);
        // a step that cannot draft needs no decision, and must not advance the policy
        assert_eq!(on.deciding(3), Some(false));
        assert_eq!(Drafting { on: false, ..on }.deciding(1), Some(false));
        assert_eq!(Drafting { tokens: 0, ..on }.deciding(1), Some(false));
        // a follower replays the driver's decision and never asks, whatever its own switch says --
        // including a decision the follower's own row cap would have refused
        for decided in [false, true] {
            let follower = Drafting {
                on: !decided,
                decided: Some(decided),
                ..on
            };
            assert_eq!(follower.deciding(1), Some(decided));
            assert_eq!(follower.deciding(3), Some(decided));
        }
    }

    #[test]
    fn replay_is_the_rows_own_choice() {
        assert!(replays(true, 256, 2044, false));
        assert!(
            !replays(true, 256, 2044, true),
            "a row that scores prompt logprobs runs whole"
        );
        assert!(
            !replays(true, 256, 0, false),
            "a prompt within the replay span runs whole"
        );
        assert!(!replays(false, 256, 2044, false), "no cut");
        assert!(!replays(true, 0, 2044, false), "no replay span");
    }

    /// A three-layer model's window geometry for the zero tests: layer pages at 0, 129, 258 rows of a block;
    /// one WINDOW block of 129 * 3 = 387 rows per 1024-row arena block (the real geometry rounds it up, which
    /// does not matter to the arithmetic under test).
    fn zero_model(layer_rows: Vec<i64>) -> Model {
        Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows,
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: None,
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,
        }
    }

    /// A one-row `Rows` borrowing its owner: `one(&column, &indptr, window, window_first)`.
    fn one<'a>(
        column: &'a [i64],
        indptr: &'a [i64],
        window: &'a [i64],
        window_first: &'a [i64],
    ) -> Rows<'a> {
        Rows {
            column,
            pos0: &[0],
            real: &[1],
            window_first,
            window_indptr: indptr,
            window,
            window_ids: window,
            history_indptr: &[0, 0],
            history: &[],
            before_indptr: &[0, 0],
            before: &[],
        }
    }

    /// #8: the issue's own chunk. A 296-column chunk from 1,536 with the floor at 1,576 skips positions
    /// 1,536..1,575 (page 12, rows 0..39 of the page); the cut is layer 20. Every layer from the cut on
    /// gets its 40 code rows zeroed and its 40 scale words (bytes 0..160 of the page's 129th row) -- and
    /// NOT the 88 scales of the page's other tokens, whose rows a kept column's window still reads.
    #[test]
    fn a_replayed_chunk_zeroes_the_skipped_spans_window_rows_and_their_scales() {
        let layers = 40;
        let model = zero_model((0..layers).map(|l| l * 129).collect());
        // logical page 12 is the row's first window block, at arena row 5_000
        let (column, indptr, window, first) = ([0i64], [0, 2], [5_000i64, 5_387], [12i64]);
        let rows = one(&column, &indptr, &window, &first);
        let positions: Vec<i64> = (1536..1832).collect();
        let runs = skipped_window_zeroes(&model, &rows, &positions, 1576, 20, 1024 * 64).unwrap();
        // per layer >= 20: 40 code rows + 1 scale run
        assert_eq!(runs.len(), 20 * 41, "20 layers x (40 rows + 1 scale run)");
        for (l, layer) in (20..layers).enumerate() {
            let base = 5_000 + layer * 129;
            let mine = &runs[l * 41..(l + 1) * 41];
            for (r, run) in mine[..40].iter().enumerate() {
                assert_eq!(
                    *run,
                    ZeroRun {
                        row: base + r as i64,
                        word: 0,
                        words: 128
                    },
                    "layer {layer} row {r}"
                );
            }
            assert_eq!(
                mine[40],
                ZeroRun {
                    row: base + 128,
                    word: 0,
                    words: 40
                },
                "layer {layer}: scales 0..40 of the 129th row, the 88 others untouched"
            );
        }
        // nothing below the cut is touched
        assert!(runs.iter().all(|run| run.row >= 5_000 + 20 * 129));
    }

    /// A span that crosses a page boundary is two runs per layer, since each page has its own scale row.
    #[test]
    fn a_skipped_span_across_a_page_boundary_is_two_runs_per_layer() {
        let model = zero_model(vec![0, 129]);
        // logical pages 3 and 4 are the row's blocks 0 and 1
        let (column, indptr, window, first) = ([0i64], [0, 2], [2_000i64, 2_387], [3i64]);
        let rows = one(&column, &indptr, &window, &first);
        // positions 380..640 with the floor at 520: skips 380..519 = page 2's rows 124..127 (not the row's:
        // skipped as the gather skips it, never a -1 address), page 3 whole, and page 4's rows 0..7
        let positions: Vec<i64> = (380..640).collect();
        let runs = skipped_window_zeroes(&model, &rows, &positions, 520, 1, 1024 * 64).unwrap();
        // the cut is layer 1, whose page is 129 rows into the block
        let page3: Vec<_> = runs
            .iter()
            .filter(|run| (2_129..2_258).contains(&run.row))
            .collect();
        let page4: Vec<_> = runs
            .iter()
            .filter(|run| (2_516..2_645).contains(&run.row))
            .collect();
        assert_eq!(page3.len(), 129, "page 3: 128 code rows + 1 scale run for layer 1");
        assert_eq!(
            page3[128],
            &ZeroRun {
                row: 2_129 + 128,
                word: 0,
                words: 128
            }
        );
        assert!(
            page3[..128]
                .iter()
                .enumerate()
                .all(|(r, run)| run.row == 2_129 + r as i64)
        );
        assert_eq!(page4.len(), 9, "page 4: 8 code rows + 1 scale run");
        assert_eq!(
            page4[8],
            &ZeroRun {
                row: 2_516 + 128,
                word: 0,
                words: 8
            }
        );
        assert!(
            page4[..8]
                .iter()
                .enumerate()
                .all(|(r, run)| run.row == 2_516 + r as i64)
        );
        assert_eq!(runs.len(), 129 + 9, "nothing for page 2, which the row does not hold");
    }

    /// A page the row does not hold is skipped, never named: a -1 row would be a memset of the void. A
    /// block row of 0 is the null slab, a valid all-zero page to the gather (``lat0 = offset``), and is
    /// named like any other -- zeroing it changes nothing and costs the same as any other page.
    #[test]
    fn a_page_the_row_does_not_hold_is_skipped_never_a_null_row() {
        let model = zero_model(vec![0, 129]);
        let positions: Vec<i64> = (1508..1700).collect();
        // the row's blocks start at page 12, but the chunk starts at page 11's row 100
        let (column, indptr, window, first) = ([0i64], [0, 2], [5_000i64, 5_258], [12i64]);
        let rows = one(&column, &indptr, &window, &first);
        let runs = skipped_window_zeroes(&model, &rows, &positions, 1600, 1, 1024 * 64).unwrap();
        // 1508..1599: page 11 (rows 100..127) is not the row's, page 12 (rows 0..63) is
        assert_eq!(runs.len(), 64 + 1);
        assert!(
            runs[..64]
                .iter()
                .enumerate()
                .all(|(r, run)| run.row == 5_129 + r as i64)
        );
        assert_eq!(
            runs[64],
            ZeroRun {
                row: 5_000 + 129 + 128,
                word: 0,
                words: 64
            }
        );
        // and a page before the row's first block is not the row's either
        let (window, first) = ([5_000i64, 5_258], [13i64]);
        let rows = one(&column, &indptr, &window, &first);
        let runs = skipped_window_zeroes(&model, &rows, &positions, 1600, 1, 1024 * 64).unwrap();
        assert!(runs.is_empty(), "a page before window_first is nobody's to zero");
    }

    /// Nothing to skip (the floor at or below the chunk's start, or no positions): no runs, so the
    /// kept pass takes nothing.
    #[test]
    fn no_skipped_span_no_runs() {
        let model = zero_model(vec![0, 129]);
        let (column, indptr, window, first) = ([0i64], [0, 1], [5_000i64], [12i64]);
        let rows = one(&column, &indptr, &window, &first);
        assert!(
            skipped_window_zeroes(&model, &rows, &[1536, 1537], 1536, 1, 1024)
                .unwrap()
                .is_empty()
        );
        assert!(skipped_window_zeroes(&model, &rows, &[], 1576, 1, 1024)
            .unwrap()
            .is_empty());
    }

    /// The program the executor runs: one section whose calls are the runs' memsets, in order, each of
    /// 32-bit words at its run's byte address; and the register takes them as a prefix, so 0 takes none.
    #[test]
    fn the_zero_win_programs_calls_are_the_runs_and_a_zero_count_takes_none() {
        use crate::step::Call;
        const N: usize = 22; // the registers the executor's programs take
        let model = zero_model(vec![0, 129, 258]);
        let (column, indptr, window, first) = ([0i64], [0, 1], [5_000i64], [12i64]);
        let rows = one(&column, &indptr, &window, &first);
        let positions: Vec<i64> = (1536..1832).collect();
        let arena = 0x1_0000_0000u64;
        let (program, section, count) =
            zero_win_program(&model, &rows, &positions, 1576, 1, arena, 1 << 20, N, 21)
                .unwrap()
                .expect("runs");
        assert_eq!(count, 82, "2 layers x (40 rows + 1 scale run)");
        let registers = [0u64; N];
        let none = program.calls(&[section], &registers).unwrap();
        assert!(none.is_empty(), "a chunk that takes no runs makes no call");
        let mut registers = [0u64; N];
        registers[21] = count as u64;
        let calls = program.calls(&[section], &registers).unwrap();
        let memsets: Vec<_> = calls
            .iter()
            .map(|call| match call {
                Call::Memset { dst, value, count } => (*dst, *value, *count),
                other => panic!("not a memset: {other:?}"),
            })
            .collect();
        let runs = skipped_window_zeroes(&model, &rows, &positions, 1576, 1, 1 << 20).unwrap();
        let want: Vec<_> = runs
            .iter()
            .map(|run| (arena + (run.row * 512 + 4 * run.word) as u64, 0, u64::from(run.words)))
            .collect();
        assert_eq!(memsets, want, "each run: its address, value 0, its words");
        // a partial take is a prefix: the first 41 (layer 1's) only
        registers[21] = 41;
        assert_eq!(program.calls(&[section], &registers).unwrap().len(), 41);
    }

    /// A run is checked against the arena: a row past its end is an error, never a memset of the void.
    #[test]
    fn a_run_past_the_arena_is_an_error() {
        let model = zero_model(vec![0, 129]);
        let (column, indptr, window, first) = ([0i64], [0, 1], [5_000i64], [12i64]);
        let rows = one(&column, &indptr, &window, &first);
        let positions: Vec<i64> = (1536..1600).collect();
        assert!(skipped_window_zeroes(&model, &rows, &positions, 1576, 1, 1024).is_err());
    }

    /// #8: the DEVICE gate's own scenario in host arithmetic -- the runs applied to a host arena poisoned
    /// exactly as `models/gaudi/tests/test_ds41_replay_zero.py` poisons it, in the same order, with the same
    /// assertions. The gate fails on the card at layer 21's first KEPT row (``base + 21 * 129 + 40``); this
    /// test says whether the runs themselves do it or whether the card does.
    #[test]
    fn the_device_gates_scenario_in_host_arithmetic() {
        const BASE: i64 = 5_632; // one WINDOW block: 43 x 129 rows, rounded up to 128-row blocks
        const ROW_WORDS: usize = 128;
        const SENTINEL: u32 = 0xDEAD_BEEF;
        const KEPT: u32 = 0x5A5A_5A5A;
        const TAIL: u32 = 0xA5A5_A5A5;
        let layers = 43usize; // 40 layers + 3 DSpark stages
        let cut = 20usize;
        let model = zero_model((0..layers as i64).map(|l| l * 129).collect());
        let arena_rows = BASE * 4;
        // logical page 12 is the row's window block, at arena row 5_632
        let (column, indptr, window, first) = ([0i64], [0, 1], [BASE], [12i64]);
        let rows = one(&column, &indptr, &window, &first);
        let positions: Vec<i64> = (1536..1832).collect();
        let runs = skipped_window_zeroes(&model, &rows, &positions, 1576, cut, arena_rows).unwrap();
        // the issue's own numbers, ASSERTED rather than narrated: 23 layers x (40 code rows + 1 scale run)
        assert_eq!(runs.len(), 943, "23 layers x (40 rows + 1 scale run)");
        let mut want = Vec::with_capacity(runs.len());
        for &off in &model.layer_rows[cut..] {
            for r in 0..40 {
                want.push(ZeroRun {
                    row: BASE + off + r,
                    word: 0,
                    words: 128,
                });
            }
            want.push(ZeroRun {
                row: BASE + off + 128,
                word: 0,
                words: 40,
            });
        }
        assert_eq!(runs, want, "every skipped code row and its page's skipped scale words, in order");
        // the rows no run may ever name: each layer's first KEPT row, layer 21's being 8381
        assert_eq!(BASE + 21 * 129 + 40, 8381);
        for &layer in &[20i64, 21, 22, 42] {
            let kept = BASE + layer * 129 + 40;
            assert!(
                !runs.iter().any(|run| run.row == kept),
                "a run names layer {layer}'s first kept row ({kept})"
            );
        }
        assert!(
            !runs.iter().any(|run| run.row == 8381),
            "a run names row 8381, layer 21's first kept row"
        );
        // and a scale run stops at the skipped tokens: word 40 on belongs to the KEPT columns
        for &off in &model.layer_rows[cut..] {
            let scale = runs
                .iter()
                .find(|run| run.row == BASE + off + 128)
                .expect("a scale run per layer");
            assert_eq!(
                (scale.word, scale.words),
                (0, 40),
                "layer {off}: only the 40 skipped scale words, never a kept column's"
            );
        }
        println!("{} runs, none of them row 8381", runs.len());
        let mut arena = vec![0u32; (arena_rows as usize) * ROW_WORDS];
        let put = |arena: &mut Vec<u32>, row: i64, word: usize, value: u32, words: usize| {
            let at = (row as usize) * ROW_WORDS + word;
            arena[at..at + words].fill(value);
        };
        // the skipped rows and scale words carry the previous owner's bytes
        for &off in &model.layer_rows[cut..] {
            for r in 0..40 {
                put(&mut arena, BASE + off + r, 0, SENTINEL, ROW_WORDS);
            }
            put(&mut arena, BASE + off + 128, 0, SENTINEL, 40);
        }
        // the first kept row and the page's tail carry another owner's live bytes
        for &off in &model.layer_rows[cut..] {
            put(&mut arena, BASE + off + 40, 0, KEPT, ROW_WORDS);
            put(&mut arena, BASE + off + 100, 0, TAIL, ROW_WORDS);
        }
        // the program's memsets, in order
        for run in &runs {
            let at = (run.row as usize) * ROW_WORDS + run.word as usize;
            arena[at..at + run.words as usize].fill(0);
        }
        // the gate's own assertions
        for &off in &model.layer_rows[cut..] {
            let page = (BASE + off) as usize;
            for r in 0..40 {
                let row = &arena[(page + r) * ROW_WORDS..(page + r + 1) * ROW_WORDS];
                assert!(
                    row.iter().all(|&w| w == 0),
                    "layer {off}: skipped row {r} survived: {:?}",
                    &row[..4]
                );
            }
            let scales = &arena[(page + 128) * ROW_WORDS..(page + 129) * ROW_WORDS];
            assert!(
                scales[..40].iter().all(|&w| w == 0),
                "layer {off}: skipped scales survived"
            );
            assert!(
                scales[40..].iter().all(|&w| w == 0),
                "layer {off}: a neighbour's scale was touched"
            );
            let kept = &arena[(page + 40) * ROW_WORDS..(page + 41) * ROW_WORDS];
            assert!(
                kept.iter().all(|&w| w == KEPT),
                "layer {off}: the first kept row was overwritten: {:?}",
                &kept[..8]
            );
            let tail = &arena[(page + 100) * ROW_WORDS..(page + 101) * ROW_WORDS];
            assert!(
                tail.iter().all(|&w| w == TAIL),
                "layer {off}: the page's tail was overwritten"
            );
        }
    }


    /// The HOST Engram gather must reject an e8m0 0xFF (NaN) scale, as the card path (`engram_table`) and
    /// the numpy oracle (`engram_rows`) already do. This is the production path for `--engram host`.
    /// DEFENSIVE, not a live bug: the shipped checkpoint's 6.1e9 scale bytes are all in 116..123, zero
    /// 255s (scanned). A 255 is a corrupt or hand-built `.scale` tensor, and substituting a value for it
    /// would be the landmine the manual warns about.
    #[test]
    fn the_host_engram_gather_rejects_a_nan_scale_byte() {
        let weight = vec![0u8; 256]; // one row of codes
        let mut scale = vec![120u8; 8]; // a valid e8m0 row
        let mut out = vec![0f32; 256];
        // a valid row gathers
        engram_gather_into(&weight, &scale, &[0], &mut out).expect("a valid row gathers");
        // one 0xFF scale byte is e8m0 NaN: reject, never substitute
        scale[3] = 0xFF;
        let err = engram_gather_into(&weight, &scale, &[0], &mut out)
            .expect_err("a 0xFF scale byte must be rejected");
        assert!(
            err.contains("0xFF"),
            "the error must name the NaN scale byte: {err}"
        );
    }
    /// An independent transcription of the OCP E4M3 (bias 7) decode, for the LUT oracle (not the
    /// production helper): sign first, 0x7F/0xFF read as 0, subnormal exponent 0, magnitude to 448.
    fn ref_ocp(code: u8) -> f64 {
        let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((code >> 3) & 0xF);
        let mant = f64::from(code & 0x7);
        let mag = if (code & 0x7F) == 0x7F {
            0.0
        } else if exp == 0 {
            mant * 2f64.powi(-9)
        } else {
            (8.0 + mant) * 2f64.powi(exp - 10)
        };
        // sign * mag (not an early return): numpy zeros 0x7F/0xFF then negates, so OCP[0xFF] = -0.0
        sign * mag
    }

    /// The oracle the LUT must match: `OCP[code] * 2^(scale-127)`, the exponent formed in f32 (as
    /// `np.exp2(np.arange(256, f32) - 127)`), the product in f64, rounded once to f32.
    fn ref_lut(scale: usize, code: u8) -> f32 {
        let e = scale as i32 - 127;
        // numpy's f32 exp2 ufunc rounds 2^127 up by 1 ulp (the oracle's np.exp2(f32)); match it
        let exp = if e == 127 {
            f32::from_bits(0x7F00_0001)
        } else {
            2f32.powi(e)
        };
        (ref_ocp(code) * f64::from(exp)) as f32
    }

    #[test]
    fn engram_lut_matches_ocp_times_pow2_at_every_pair() {
        let lut = engram_lut();
        for s in 0..256 {
            for c in 0..256u16 {
                let got = lut[s][c as usize];
                let want = ref_lut(s, c as u8);
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "LUT[{s}][{c:#04x}] = {got} ({:#010x}), oracle {want} ({:#010x})",
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }
        // the f32 output scope: scale 255 overflows (inf, or NaN where OCP is 0), never a finite repair
        assert!(lut[255][1].is_infinite());
        assert!(lut[255][0x7F].is_nan());
        assert!(lut[254][0x7E].is_infinite()); // OCP[0x7E]=448, 448*2^127 overflows f32
    }

    /// A small synthetic host table and a naive reference gather, to check the production gather on
    /// the required case class: same shape, DIFFERENT data (different ids AND different table bytes).
    fn synthetic_table(rows: usize, seed: u8) -> (Vec<u8>, Vec<u8>) {
        let mut weight = vec![0u8; rows * 256];
        let mut scale = vec![0u8; rows * 8];
        for (i, b) in weight.iter_mut().enumerate() {
            *b = ((i as u32 * 31 + u32::from(seed) * 17 + 7) % 256) as u8;
        }
        for (i, b) in scale.iter_mut().enumerate() {
            // keep scales in a real range (no 254/255), varied per row/block
            *b = (100 + ((i as u32 * 13 + u32::from(seed) * 5) % 40)) as u8;
        }
        (weight, scale)
    }

    fn ref_gather(
        weight: &[u8],
        scale: &[u8],
        ids: &[i64],
        t: usize,
        layers: usize,
        width: usize,
        e: usize,
    ) -> Vec<u32> {
        let mut out = vec![0u32; t * 256 * width];
        for c in 0..t {
            for j in 0..width {
                let row = ids[(c * layers + e) * width + j] as usize;
                for i in 0..256 {
                    let code = weight[row * 256 + i];
                    let s = scale[row * 8 + i / 32];
                    let val = ref_lut(usize::from(s), code);
                    out[c * 256 * width + j * 256 + i] = val.to_bits();
                }
            }
        }
        out
    }

    #[test]
    fn engram_gather_same_shape_different_data() {
        let (n, heads, layers) = (4usize, 8usize, 1usize);
        let width = (n - 1) * heads; // 24
        let engram = Engram {
            token_map: vec![],
            pad_id: 0,
            pad_token: 2,
            multipliers: vec![],
            n,
            heads,
            layers,
            primes: vec![],
            offsets: vec![],
        };
        let rows = 64usize;
        for seed in [0u8, 9, 200] {
            let (weight, scale) = synthetic_table(rows, seed);
            let ht = HostTable {
                weight: &weight,
                scale: &scale,
            };
            for t in [1usize, 3, 8] {
                // three different id sets of the same shape (the required case class)
                for variant in 0..3 {
                    let ids: Vec<i64> = (0..t * layers * width)
                        .map(|k| ((k as u64 * 7 + variant * 11 + u64::from(seed)) % rows as u64) as i64)
                        .collect();
                    let nbytes = t * 256 * width * 4;
                    let mut buf = vec![0u8; nbytes];
                    let tables = Tables {
                        t,
                        engram_emb: vec![(0, 0)],
                        nbytes,
                        ..Tables::default()
                    };
                    {
                        let mut w = words(&mut buf, nbytes).unwrap();
                        engram_gather_host(&engram, &tables, &mut w, &ids, &[ht], t).unwrap();
                    }
                    let got: Vec<u32> = buf
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| u32::from_le_bytes(*b))
                        .collect();
                    let want = ref_gather(&weight, &scale, &ids, t, layers, width, 0);
                    assert_eq!(got, want, "seed {seed}, t {t}, variant {variant}");
                }
            }
        }
    }

    #[test]
    fn engram_gather_rejects_an_out_of_range_row() {
        let engram = Engram {
            token_map: vec![],
            pad_id: 0,
            pad_token: 2,
            multipliers: vec![],
            n: 4,
            heads: 8,
            layers: 1,
            primes: vec![],
            offsets: vec![],
        };
        let (weight, scale) = synthetic_table(8, 0);
        let ht = HostTable { weight: &weight, scale: &scale };
        let width = 24;
        let nbytes = 256 * width * 4;
        let mut buf = vec![0u8; nbytes];
        let tables = Tables { t: 1, engram_emb: vec![(0, 0)], nbytes, ..Tables::default() };
        let mut ids = vec![0i64; width];
        ids[5] = 8; // one past the last row
        let mut w = words(&mut buf, nbytes).unwrap();
        assert!(engram_gather_host(&engram, &tables, &mut w, &ids, &[ht], 1).is_err());
        // a missing host table for the layer index is an error too
        let mut w = words(&mut buf, nbytes).unwrap();
        assert!(engram_gather_host(&engram, &tables, &mut w, &vec![0i64; width], &[], 1).is_err());
    }

    /// The independent oracle LUT at all 65536 pairs, built once (the large-shape gates below do
    /// millions of lookups; `ref_lut` per element would be needlessly slow). Still shares no code
    /// with the production LUT: it is the `ref_ocp`/`ref_lut` transcription.
    fn ref_lut_table() -> Vec<[f32; 256]> {
        (0..256)
            .map(|s| {
                let mut row = [0f32; 256];
                for (c, v) in row.iter_mut().enumerate() {
                    *v = ref_lut(s, c as u8);
                }
                row
            })
            .collect()
    }

    /// One layer's oracle output with a prebuilt independent LUT: same indexing as `ref_gather`.
    #[allow(clippy::too_many_arguments)]
    fn ref_gather_lut(
        lut: &[[f32; 256]],
        weight: &[u8],
        scale: &[u8],
        ids: &[i64],
        t: usize,
        layers: usize,
        width: usize,
        e: usize,
    ) -> Vec<u32> {
        let mut out = vec![0u32; t * 256 * width];
        for c in 0..t {
            for j in 0..width {
                let row = ids[(c * layers + e) * width + j] as usize;
                for i in 0..256 {
                    let code = weight[row * 256 + i];
                    let s = scale[row * 8 + i / 32];
                    out[c * 256 * width + j * 256 + i] = lut[usize::from(s)][usize::from(code)].to_bits();
                }
            }
        }
        out
    }

    /// A multi-layer Engram and its per-layer host tables with DIFFERENT bytes per layer (a layer
    /// swap or a wrong `e` must be visible), `layers` embedding tables laid out back to back.
    #[allow(clippy::type_complexity)]
    fn threaded_fixture(
        layers: usize,
        rows: usize,
        seed: u8,
        t: usize,
    ) -> (Engram, Vec<(Vec<u8>, Vec<u8>)>, Tables, usize) {
        let (n, heads) = (4usize, 8usize);
        let engram = Engram {
            token_map: vec![],
            pad_id: 0,
            pad_token: 2,
            multipliers: vec![],
            n,
            heads,
            layers,
            primes: vec![],
            offsets: vec![],
        };
        let data: Vec<(Vec<u8>, Vec<u8>)> = (0..layers)
            .map(|e| synthetic_table(rows, seed.wrapping_add(e as u8 * 31)))
            .collect();
        let width = (n - 1) * heads;
        let per = t * 256 * width * 4;
        let tables = Tables {
            t,
            prefill: true,
            engram_emb: (0..layers).map(|e| (e * per, e)).collect(),
            nbytes: layers * per,
            ..Tables::default()
        };
        (engram, data, tables, width)
    }

    fn ids_of(t: usize, layers: usize, width: usize, rows: usize, seed: u8, variant: u64) -> Vec<i64> {
        (0..t * layers * width)
            .map(|k| ((k as u64 * 7 + variant * 11 + u64::from(seed)) % rows as u64) as i64)
            .collect()
    }

    fn buf_words(buf: &[u8]) -> Vec<u32> {
        buf.as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    }

    /// Bit-compare two word vectors; on mismatch report the FIRST differing word (a full `assert_eq`
    /// dump of a 12.6M-word vector is an 18 MB log line).
    fn assert_words_eq(got: &[u32], want: &[u32], ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: length");
        if let Some(at) = got.iter().zip(want).position(|(a, b)| a != b) {
            panic!(
                "{ctx}: first mismatch at word {at}: got {:#010x}, want {:#010x}",
                got[at], want[at]
            );
        }
    }

    /// The THREADED gather on the required case class — same shape, DIFFERENT data (different ids,
    /// different table bytes, different bytes per layer) — at shapes where every worker owns several
    /// columns (the small-t oracle above gives each worker one column at most, so a within-range
    /// lane/order bug is invisible there). Includes the production 2048-column chunk and an odd
    /// column count (uneven ranges), one and two layers.
    #[test]
    fn engram_gather_threaded_same_shape_different_data() {
        let lut = ref_lut_table();
        let rows = 4096usize;
        for layers in [1usize, 2] {
            for seed in [0u8, 200] {
                for t in [64usize, 257, 2048] {
                    let (engram, data, tables, width) = threaded_fixture(layers, rows, seed, t);
                    let hts: Vec<HostTable> = data
                        .iter()
                        .map(|(w, s)| HostTable { weight: w, scale: s })
                        .collect();
                    for variant in 0..2u64 {
                        let ids = ids_of(t, layers, width, rows, seed, variant);
                        let mut buf = vec![0u8; tables.nbytes];
                        {
                            let mut w = words(&mut buf, tables.nbytes).unwrap();
                            engram_gather_host(&engram, &tables, &mut w, &ids, &hts, t).unwrap();
                        }
                        let got = buf_words(&buf);
                        let mut want = Vec::with_capacity(got.len());
                        for (e, (weight, scale)) in data.iter().enumerate() {
                            want.extend(ref_gather_lut(&lut, weight, scale, &ids, t, layers, width, e));
                        }
                        assert_words_eq(
                            &got,
                            &want,
                            &format!("layers {layers}, seed {seed}, t {t}, variant {variant}"),
                        );
                    }
                }
            }
        }
    }

    /// The threaded gather is bit-exact against the serial gather on the same inputs (both paths
    /// called directly, so the comparison does not depend on the dispatch or the environment).
    #[test]
    fn engram_gather_threaded_bit_exact_vs_serial() {
        let rows = 4096usize;
        for layers in [1usize, 2] {
            for t in [64usize, 257, 2048] {
                let (engram, data, tables, width) = threaded_fixture(layers, rows, 9, t);
                let hts: Vec<HostTable> = data
                    .iter()
                    .map(|(w, s)| HostTable { weight: w, scale: s })
                    .collect();
                for variant in 0..2u64 {
                    let ids = ids_of(t, layers, width, rows, 9, variant);
                    let mut serial = vec![0u8; tables.nbytes];
                    let mut threaded = vec![0u8; tables.nbytes];
                    {
                        let mut w = words(&mut serial, tables.nbytes).unwrap();
                        engram_gather_serial(&engram, &tables, &mut w, &ids, &hts, t).unwrap();
                    }
                    {
                        let mut w = words(&mut threaded, tables.nbytes).unwrap();
                        engram_gather_threaded(&engram, &tables, &mut w, &ids, &hts, t, 8).unwrap();
                    }
                    assert_words_eq(
                        &buf_words(&serial),
                        &buf_words(&threaded),
                        &format!("layers {layers}, t {t}, variant {variant}"),
                    );
                }
            }
        }
    }

    /// The threaded path keeps the serial path's error contract: an out-of-range row and a missing
    /// host table both fail the fill (here in a worker's late column, not the first).
    #[test]
    fn engram_gather_threaded_rejects_bad_rows_and_missing_tables() {
        let rows = 64usize;
        let t = 64usize;
        let (engram, data, tables, width) = threaded_fixture(1, rows, 0, t);
        let hts: Vec<HostTable> = data
            .iter()
            .map(|(w, s)| HostTable { weight: w, scale: s })
            .collect();
        let mut ids = ids_of(t, 1, width, rows, 0, 0);
        ids[40 * width + 5] = rows as i64; // one past the last row, in a late worker's range
        let mut buf = vec![0u8; tables.nbytes];
        let mut w = words(&mut buf, tables.nbytes).unwrap();
        assert!(engram_gather_threaded(&engram, &tables, &mut w, &ids, &hts, t, 8).is_err());
        // a missing host table for the layer index is an error too
        let ids = ids_of(t, 1, width, rows, 0, 0);
        let mut w = words(&mut buf, tables.nbytes).unwrap();
        assert!(engram_gather_threaded(&engram, &tables, &mut w, &ids, &[], t, 8).is_err());
    }

    /// Decode shapes never thread (the decode floor is not to be perturbed), and a one-column
    /// prefill has nothing to split.
    #[test]
    fn gather_threads_is_prefill_only() {
        assert_eq!(gather_threads(false, 2048), 1);
        assert_eq!(gather_threads(false, 64), 1);
        assert_eq!(gather_threads(true, 1), 1);
        let n = gather_threads(true, 2048);
        assert!((1..=8).contains(&n));
    }

    /// A HASHING Engram (real token_map / multipliers / primes / offsets, so `engram_ids` actually
    /// hashes), per-layer host tables with DIFFERENT bytes, and a prompt of in-map tokens. `rows` is
    /// large enough that every hashed id (prime modulus + offset) lands inside the table.
    #[allow(clippy::type_complexity)]
    fn hashing_fixture(
        layers: usize,
        rows: usize,
        seed: u8,
    ) -> (Engram, Vec<(Vec<u8>, Vec<u8>)>, Vec<i64>) {
        let (n, heads) = (4usize, 8usize);
        let width = (n - 1) * heads;
        let vocab = 4096i64;
        let token_map: Vec<i64> = (0..vocab).collect();
        // distinct non-zero multipliers per (layer, n-gram lane)
        let multipliers: Vec<i64> = (0..layers * n)
            .map(|k| (0x9E37_79B9u64.wrapping_mul(k as u64 + 1) ^ u64::from(seed)) as i64 | 1)
            .collect();
        // positive moduli, one per (layer, n-1, head); kept small so ids stay inside `rows`
        let primes: Vec<i64> = (0..layers * (n - 1) * heads)
            .map(|k| 1009 + (k as i64 * 7) % 512)
            .collect();
        let offsets: Vec<i64> = (0..layers * width).map(|k| (k as i64 * 3) % 256).collect();
        let engram = Engram {
            token_map,
            pad_id: 0,
            pad_token: 2,
            multipliers,
            n,
            heads,
            layers,
            primes,
            offsets,
        };
        let data: Vec<(Vec<u8>, Vec<u8>)> = (0..layers)
            .map(|e| synthetic_table(rows, seed.wrapping_add(e as u8 * 31)))
            .collect();
        // a prompt of in-map tokens (varied by seed): the prefetch reconstructs ids from these
        let mut state = 0x1234_5678_9abc_def0u64 ^ u64::from(seed);
        let prompt: Vec<i64> = (0..8192)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) % vocab as u64) as i64
            })
            .collect();
        (engram, data, prompt)
    }

    /// A token outside the vocabulary is tolerated only when it came from the row's *record*, whose only
    /// reader is this hash. From the chunk it is in the model's token stream, the embed gather will consume
    /// it, and the step must still fail.
    #[test]
    fn a_record_token_outside_the_vocabulary_hashes_as_pad_and_a_chunk_token_does_not() {
        let (mut engram, _data, prompt) = hashing_fixture(1, 64, 3);
        engram.pad_id = 5;
        engram.pad_token = 5;
        assert_eq!(hash_token(&engram, prompt[0], 0, 0, false), Ok(prompt[0]));
        assert_eq!(hash_token(&engram, i64::from(i32::MAX), 2, 7, true), Ok(5));
        let error = hash_token(&engram, i64::from(i32::MAX), 2, 7, false).unwrap_err();
        assert!(error.contains("chunk's own tokens"), "{error}");
        assert!(error.contains("position 7"), "{error}");
    }

    /// The record's vocabulary is the map's: every token the map holds, and the pad token -- which is a token the
    /// map holds -- as the substitute for one it does not.
    #[test]
    fn an_engram_s_vocabulary_is_its_map_and_its_pad_token() {
        let (mut engram, _data, _prompt) = hashing_fixture(1, 64, 3);
        engram.pad_token = 7;
        let vocabulary = engram.vocabulary();
        assert!(matches!(vocabulary, context::Vocabulary::Engram { .. }));
        assert!(vocabulary.holds(0));
        assert!(vocabulary.holds(engram.token_map.len() as i64 - 1));
        assert!(!vocabulary.holds(engram.token_map.len() as i64));
        assert!(!vocabulary.holds(-1));
        assert!(!vocabulary.holds(i64::from(i32::MAX)));
        // the pad token is one the map holds, so the substitute is a token the model could have emitted
        assert!(vocabulary.holds(engram.pad_token));
        // and a model with no Engram records anything
        assert!(context::Vocabulary::Unhashed.holds(i64::from(i32::MAX)));
    }

    /// The production failure was `token 2147483647 is outside the Engram map`, which failed the step and
    /// took the whole server down. With a pad id that is not zero, so that a clamp to 0 would be visible.
    #[test]
    fn an_out_of_vocabulary_recorded_token_hashes_as_pad_and_the_step_continues() {
        let (mut engram, _data, prompt) = hashing_fixture(1, 64, 3);
        engram.pad_id = 5;
        engram.pad_token = 5;
        let (n, t) = (engram.n, 2usize);
        let tokens = &prompt[..t];
        let good: Vec<i64> = prompt[..n - 1].to_vec();
        let mut bad = good.clone();
        bad.push(i64::from(i32::MAX));
        let mut padded = good.clone();
        padded.push(engram.pad_token);

        let ids_for = |before: &[i64]| {
            let column = [0i64];
            let pos = [before.len() as i64];
            let real = [t as i64];
            let indptr = [0i64, before.len() as i64];
            let empty = [0i64, 0];
            let rows = Rows {
                column: &column,
                pos0: &pos,
                real: &real,
                window_first: &column,
                window_indptr: &empty,
                window: &[],
                window_ids: &[],
                history_indptr: &empty,
                history: &[],
                before_indptr: &indptr,
                before,
            };
            engram_ids(&engram, &rows, tokens, t)
        };

        // the bad token is in the second position's window, so it must hash exactly as pad would
        let got = ids_for(&bad).expect("an out-of-vocabulary token must not fail the step");
        let want = ids_for(&padded).expect("the pad run");
        assert_eq!(got, want);
    }

    /// Capture the `resin::engram` warnings a closure logs. A clamped record token's whole observable is its
    /// warning: the hash returns a value either way, so only the message can say which token and position it
    /// was clamped at. `pub(super)`: `context.rs`'s tests use it too.
    ///
    /// `log`'s logger is process-global, so it records only what the CALLING thread logs inside
    /// `capture_warnings` (another test's warning is not this test's evidence), and the tests that capture run
    /// one at a time so the buffer is the closure's own.
    pub(super) struct Capture;

    pub(super) static WARNINGS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    static ONE_CAPTURE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    pub(super) static CAPTURE: Capture = Capture;

    thread_local! {
        static CAPTURING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    impl log::Log for Capture {
        fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
            metadata.target().starts_with("resin::engram")
        }

        fn log(&self, record: &log::Record<'_>) {
            if self.enabled(record.metadata()) && CAPTURING.with(|capturing| capturing.get()) {
                WARNINGS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(record.args().to_string());
            }
        }

        fn flush(&self) {}
    }

    pub(super) fn capture_warnings<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let _ = log::set_logger(&CAPTURE);
            log::set_max_level(log::LevelFilter::Warn);
        });
        let _one_at_a_time = ONE_CAPTURE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        CAPTURING.with(|capturing| capturing.set(true));
        WARNINGS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let out = f();
        let warnings = std::mem::take(&mut *WARNINGS.lock().unwrap_or_else(|e| e.into_inner()));
        CAPTURING.with(|capturing| capturing.set(false));
        (out, warnings)
    }

    /// A model whose only Engram is `engram`: `fill_tokens` reads nothing else of it.
    fn engram_model(engram: Engram) -> Model {
        Model {
            heads: 8,
            index_heads: 32,
            sliding_window: 128,
            layer_rows: vec![],
            owners: vec![],
            pending: vec![],
            pages: 1,
            kmax: 4096,
            kc: 0,
            candidate: None,
            engram: Some(engram),
            radix_min: 20480,
            prefilter_blocks: 0,
            prefilter_min: 0,
            dense_keys: 0,
        }
    }

    /// The tables of a hashing step's host copy with ONE Engram layer: the step's tokens first, then the
    /// layer's (hi, lo) hash tables. Returns the tables and the two tables' byte offsets.
    fn engram_tables(t: usize) -> (Tables, usize, usize) {
        let (tok, hi) = (0usize, 256usize);
        let lo = hi + t * 64 * 4;
        let nbytes = lo + t * 64 * 4;
        let tables = Tables {
            t,
            tok,
            engram: vec![(hi, lo, 0)],
            nbytes,
            ..Tables::default()
        };
        (tables, hi, lo)
    }

    /// The 64-bit accumulator a hashing step wrote for column `c`, lane `lane`: the high word from the `hi`
    /// table and the low word from the `lo` table.
    fn acc_at(host: &[u8], hi: usize, lo: usize, c: usize, lane: usize) -> u64 {
        let word = |table: usize| -> u64 {
            let at = table + 4 * (c * 64 + lane);
            u64::from(u32::from_le_bytes(host[at..at + 4].try_into().unwrap()))
        };
        (word(hi) << 32) | word(lo)
    }

    /// A token's id in the fixtures' map, which is the identity (`hashing_fixture`): the token itself, and
    /// `pad_id` for a token the map does not hold. Written from the map's shape, not through `compressed`, so
    /// the oracle does not share the decision it is checking.
    fn fixture_id(engram: &Engram, token: i64) -> i64 {
        if token >= 0 && (token as usize) < engram.token_map.len() {
            token
        } else {
            engram.pad_id
        }
    }

    /// The `older` ids `fill_tokens` must hash for one row, per column: the newest `n - 1` tokens of the
    /// column's window (the record, then the row's earlier columns of the step), newest first, `pad_id` where
    /// the window is shorter than that. Transcribed from `_engram_older` (`tests/ds41_reference.py`).
    fn older_ids(
        engram: &Engram,
        before: &[i64],
        tokens: &[i64],
        column: usize,
        real: usize,
    ) -> Vec<Vec<i64>> {
        let older_n = engram.n - 1;
        let mut seen: Vec<i64> = before.to_vec();
        (0..real)
            .map(|j| {
                if j > 0 {
                    seen.push(tokens[column + j - 1]);
                }
                let mut ids = vec![engram.pad_id; older_n];
                for (i, &token) in seen.iter().rev().take(older_n).enumerate() {
                    ids[i] = fixture_id(engram, token);
                }
                ids
            })
            .collect()
    }

    /// The accumulator chain the recipe writes per column and lane: `acc_i = acc_{i-1} ^ id_i * m[i + 1]`,
    /// the reference's `EngramHash.older`.
    fn older_accs(engram: &Engram, ids: &[i64]) -> Vec<u64> {
        let mut acc = 0u64;
        ids.iter()
            .enumerate()
            .map(|(i, &id)| {
                acc ^= (id as u64).wrapping_mul(engram.multipliers[i + 1] as u64);
                acc
            })
            .collect()
    }

    /// `_engram_ids` (`tests/ds41_reference.py`) transcribed: every column's window (its own token and the
    /// `n - 1` before it, newest first, from the record then the chunk), `pad_id` before the sequence's
    /// start, hashed per layer and lane as `rolling.rem_euclid(prime) + offset`.
    #[allow(clippy::too_many_arguments)]
    fn reference_ids(
        engram: &Engram,
        before: &[i64],
        tokens: &[i64],
        column: usize,
        pos0: i64,
        real: usize,
        t: usize,
    ) -> Vec<i64> {
        let (n, heads, layers) = (engram.n, engram.heads, engram.layers);
        let width = (n - 1) * heads;
        let mut out = vec![0i64; t * layers * width];
        for j in 0..real {
            let c = column + j;
            let mut window = vec![engram.pad_id; n];
            for (back, slot) in window.iter_mut().enumerate() {
                if pos0 + j as i64 >= back as i64 {
                    let at = (before.len() as i64 + j as i64 - back as i64).max(0) as usize;
                    let token = if at < before.len() {
                        before[at]
                    } else {
                        tokens[column + at - before.len()]
                    };
                    *slot = fixture_id(engram, token);
                }
            }
            for e in 0..layers {
                let multipliers = &engram.multipliers[e * n..(e + 1) * n];
                let mut rolling = window[0].wrapping_mul(multipliers[0]);
                for i in 1..n {
                    rolling ^= window[i].wrapping_mul(multipliers[i]);
                    for head in 0..heads {
                        let prime = engram.primes[(e * (n - 1) + i - 1) * heads + head];
                        let lane = (i - 1) * heads + head;
                        out[(c * layers + e) * width + lane] =
                            rolling.rem_euclid(prime) + engram.offsets[e * width + lane];
                    }
                }
            }
        }
        out
    }

    /// The `older` site (`fill_tokens`) hashes a row's recorded tokens and its own chunk's tokens through one
    /// call. A recorded token outside the vocabulary is clamped to the pad id -- the record is the runner's
    /// memory and this hash is its only reader -- while one of the chunk's own tokens keeps the hard error,
    /// because it is in the model's token stream. The accumulators are checked against `_engram_older`, so
    /// which token goes in which lane, in which order, is pinned as well as the clamp.
    #[test]
    fn fill_tokens_hashes_the_older_window_from_the_record_then_the_chunk() {
        let (mut engram, _data, prompt) = hashing_fixture(1, 64, 3);
        engram.pad_id = 5;
        engram.pad_token = 7;
        let (t, heads) = (4usize, engram.heads);
        let (tables, hi, lo) = engram_tables(t);
        let model = engram_model(engram.clone());
        let before = [prompt[0], prompt[1]];
        let tokens = [prompt[2], prompt[3], prompt[4], prompt[5]];
        let fill = |tokens: &[i64], before: &[i64]| -> Result<Vec<u8>, String> {
            let column = [0i64];
            let pos = [100i64];
            let real = [t as i64];
            let indptr = [0i64, before.len() as i64];
            let empty = [0i64, 0];
            let rows = Rows {
                column: &column,
                pos0: &pos,
                real: &real,
                window_first: &column,
                window_indptr: &empty,
                window: &[],
                window_ids: &[],
                history_indptr: &empty,
                history: &[],
                before_indptr: &indptr,
                before,
            };
            let mut host = vec![0u8; tables.nbytes];
            fill_tokens(&model, &tables, &mut host, &rows, t, Some(tokens), &[], &[])?;
            Ok(host)
        };
        let check = |host: &[u8], before: &[i64], tokens: &[i64], case: &str| {
            for (c, ids) in older_ids(&engram, before, tokens, 0, t).iter().enumerate() {
                for (i, &acc) in older_accs(&engram, ids).iter().enumerate() {
                    // every head of a lane reads the same accumulator
                    for head in 0..heads {
                        assert_eq!(
                            acc_at(host, hi, lo, c, i * heads + head),
                            acc,
                            "{case}: column {c} lane {i} head {head}"
                        );
                    }
                }
            }
        };
        // the window spans both sources from column 1 on: the record's tokens, then the chunk's
        let host = fill(&tokens, &before).expect("the fill");
        check(&host, &before, &tokens, "in vocabulary");
        // a recorded token outside the vocabulary is clamped to the pad id, and the step continues
        let mut bad_before = before.to_vec();
        bad_before.push(i64::from(i32::MAX));
        let host = fill(&tokens, &bad_before).expect("a recorded token must not fail the step");
        check(&host, &bad_before, &tokens, "clamped");
        // one of the chunk's own tokens: in the model's token stream, so it keeps the hard error
        let mut bad_tokens = tokens;
        bad_tokens[1] = i64::from(i32::MAX);
        let error = fill(&bad_tokens, &before).expect_err("a chunk token must fail the step");
        assert!(error.contains("chunk's own tokens"), "{error}");
        // the column that hashes it, and the token's own position (pos0 + 1)
        assert!(
            error.contains("reached from column 2 at position 101"),
            "{error}"
        );
    }

    /// A clamped token's warning must name the token's OWN position. The older site hashes one token at up to
    /// `n - 1` distances back (`i`), and the position is `pos0 + j - 1 - i` for every one of them, so dropping
    /// the `- i` makes every column but the first report a position the token never occupied.
    #[test]
    fn a_clamped_record_token_is_reported_at_its_own_position() {
        let (mut engram, _data, prompt) = hashing_fixture(1, 64, 3);
        engram.pad_id = 5;
        engram.pad_token = 7;
        let (t, older_n) = (4usize, engram.n - 1);
        let (tables, _hi, _lo) = engram_tables(t);
        let model = engram_model(engram.clone());
        // the newest of the record's tokens, so every column that reaches back to it hashes it: at i = j
        let before = [prompt[0], prompt[1], i64::from(i32::MAX)];
        let tokens = [prompt[2], prompt[3], prompt[4], prompt[5]];
        let column = [0i64];
        let pos = [100i64];
        let real = [t as i64];
        let indptr = [0i64, before.len() as i64];
        let empty = [0i64, 0];
        let rows = Rows {
            column: &column,
            pos0: &pos,
            real: &real,
            window_first: &column,
            window_indptr: &empty,
            window: &[],
            window_ids: &[],
            history_indptr: &empty,
            history: &[],
            before_indptr: &indptr,
            before: &before,
        };
        let (result, warnings) = capture_warnings(|| {
            let mut host = vec![0u8; tables.nbytes];
            fill_tokens(&model, &tables, &mut host, &rows, t, Some(&tokens), &[], &[])
        });
        result.expect("a recorded token must not fail the step");
        assert_eq!(warnings.len(), older_n, "{warnings:?}");
        for (j, warning) in warnings.iter().enumerate() {
            assert!(
                warning.contains(&format!("reached from column {j} at position 99")),
                "{warning}"
            );
        }
    }

    /// `engram_ids` takes a column's window from the row's record and then from the chunk, switching source at
    /// exactly `at == before.len()`. The ids are checked against `_engram_ids`, so the switch, the order the
    /// window is read in and the padding before the sequence's start are pinned; the token AT the boundary is
    /// then made out of vocabulary, and it must still be the chunk's -- the clamp is for the record only.
    #[test]
    fn engram_ids_reads_the_record_then_the_chunk_at_the_boundary() {
        let (mut engram, _data, prompt) = hashing_fixture(1, 64, 3);
        engram.pad_id = 5;
        engram.pad_token = 7;
        let (t, pos0) = (4usize, 100i64);
        let before = [prompt[0], prompt[1], prompt[2]];
        let tokens = [prompt[3], prompt[4], prompt[5], prompt[6]];
        let ids_for = |tokens: &[i64]| {
            let column = [0i64];
            let pos = [pos0];
            let real = [t as i64];
            let indptr = [0i64, before.len() as i64];
            let empty = [0i64, 0];
            let rows = Rows {
                column: &column,
                pos0: &pos,
                real: &real,
                window_first: &column,
                window_indptr: &empty,
                window: &[],
                window_ids: &[],
                history_indptr: &empty,
                history: &[],
                before_indptr: &indptr,
                before: &before,
            };
            engram_ids(&engram, &rows, tokens, t)
        };
        let want = reference_ids(&engram, &before, &tokens, 0, pos0, t, t);
        assert_eq!(ids_for(&tokens).expect("the ids"), want);
        // the first token of the chunk is at `at == before.len()`: the chunk's, not the record's
        let mut bad = tokens;
        bad[0] = i64::from(i32::MAX);
        let error = ids_for(&bad).expect_err("a chunk token must fail the step");
        assert!(error.contains("chunk's own tokens"), "{error}");
        assert!(
            error.contains("reached from column 0 at position 100"),
            "{error}"
        );
    }

    /// A clamped token's warning from `engram_ids` must name its own position too: the window is read newest
    /// first (`back` back), and the position is `pos0 + j - back`. Dropping the `- back` makes every column but
    /// the first report a position the token never occupied.
    #[test]
    fn engram_ids_reports_a_clamped_token_at_its_own_position() {
        let (mut engram, _data, prompt) = hashing_fixture(1, 64, 3);
        engram.pad_id = 5;
        engram.pad_token = 7;
        let (t, pos0) = (4usize, 100i64);
        // the newest of the record's tokens, so each column reaches it at `back = j + 1`
        let before = [prompt[0], prompt[1], i64::from(i32::MAX)];
        let tokens = [prompt[2], prompt[3], prompt[4], prompt[5]];
        let column = [0i64];
        let pos = [pos0];
        let real = [t as i64];
        let indptr = [0i64, before.len() as i64];
        let empty = [0i64, 0];
        let rows = Rows {
            column: &column,
            pos0: &pos,
            real: &real,
            window_first: &column,
            window_indptr: &empty,
            window: &[],
            window_ids: &[],
            history_indptr: &empty,
            history: &[],
            before_indptr: &indptr,
            before: &before,
        };
        let (result, warnings) = capture_warnings(|| engram_ids(&engram, &rows, &tokens, t));
        result.expect("a recorded token must not fail the step");
        assert_eq!(warnings.len(), engram.n - 1, "{warnings:?}");
        for (j, warning) in warnings.iter().enumerate() {
            assert!(
                warning.contains(&format!("reached from column {j} at position 99")),
                "{warning}"
            );
        }
    }

    /// The prefetch gather is bit-identical to the production step gather on the required case class —
    /// same shape, DIFFERENT data (different prompts, pos0, chunk sizes, buckets, per-layer bytes). The
    /// production path uses the FULL prefix as `before` (what a naive reconstruction would pass); the
    /// prefetch uses only the newest `n - 1` tokens (what the context actually keeps). `engram_ids`
    /// reads no further back, so the two must agree byte for byte; a wrong `before` window or padding
    /// in the prefetch reconstruction shows up here.
    #[test]
    fn engram_prefetch_matches_step_gather_same_shape_different_data() {
        let rows = 4096usize;
        for layers in [1usize, 2] {
            for seed in [0u8, 200] {
                let (engram, data, prompt) = hashing_fixture(layers, rows, seed);
                let hts: Vec<HostTable> = data
                    .iter()
                    .map(|(w, s)| HostTable { weight: w, scale: s })
                    .collect();
                let width = (engram.n - 1) * engram.heads;
                // (pos0, n, t): a mid-prompt full chunk, an odd chunk, the small last-chunk bucket,
                // and a chunk right at the sequence start (padding before the first tokens)
                for &(pos0, n, t) in &[
                    (2048i64, 2048usize, 2048usize),
                    (4096, 93, 128),
                    (2048, 257, 512),
                    (0, 64, 128),
                    (3, 5, 32),
                ] {
                    let tokens = &prompt[pos0 as usize..pos0 as usize + n];
                    let per = t * 256 * width * 4;
                    // production: full-prefix before, the step's own ids + gather
                    let full_before = &prompt[..pos0 as usize];
                    let column = [0i64];
                    let pos = [pos0];
                    let real = [n as i64];
                    let bindptr = [0i64, full_before.len() as i64];
                    let empty = [0i64, 0];
                    let rows_full = Rows {
                        column: &column,
                        pos0: &pos,
                        real: &real,
                        window_first: &column,
                        window_indptr: &empty,
                        window: &[],
                        window_ids: &[],
                        history_indptr: &empty,
                        history: &[],
                        before_indptr: &bindptr,
                        before: full_before,
                    };
                    let ids = engram_ids(&engram, &rows_full, tokens, t).unwrap();
                    let tables = Tables {
                        t,
                        prefill: true,
                        engram_emb: (0..layers).map(|e| (e * per, e)).collect(),
                        nbytes: layers * per,
                        ..Tables::default()
                    };
                    let mut step = vec![0u8; tables.nbytes];
                    {
                        let mut w = words(&mut step, tables.nbytes).unwrap();
                        engram_gather_host(&engram, &tables, &mut w, &ids, &hts, t).unwrap();
                    }
                    // prefetch: only the newest n-1 tokens before pos0 (the context's window)
                    let keep = (engram.n - 1).min(pos0 as usize);
                    let short_before = &prompt[pos0 as usize - keep..pos0 as usize];
                    let mut pref = vec![0u8; tables.nbytes];
                    engram_prefetch_gather(
                        &engram, &hts, short_before, tokens, pos0, t, &mut pref,
                    )
                    .unwrap();
                    assert_words_eq(
                        &buf_words(&step),
                        &buf_words(&pref),
                        &format!("layers {layers}, seed {seed}, pos0 {pos0}, n {n}, t {t}"),
                    );
                }
            }
        }
    }

    /// The consume path: prefetch into a layer-major ring, then copy each layer's region into the image
    /// at its OWN (non-contiguous) `engram_emb` offset, must equal gathering straight into the image.
    /// Different per-layer bytes and a gap between the layers' regions make a swapped offset or a wrong
    /// per-layer stride visible. This is the copy/layout gate the fill's skip-gather path relies on.
    #[test]
    fn engram_prefetch_ring_copy_matches_in_place_gather() {
        let rows = 4096usize;
        let layers = 2usize;
        let (engram, data, prompt) = hashing_fixture(layers, rows, 9);
        let hts: Vec<HostTable> = data
            .iter()
            .map(|(w, s)| HostTable { weight: w, scale: s })
            .collect();
        let width = (engram.n - 1) * engram.heads;
        let (pos0, n, t) = (2048i64, 2048usize, 2048usize);
        let per = t * 256 * width * 4;
        let tokens = &prompt[pos0 as usize..pos0 as usize + n];
        // image: layer 0 at 1024, layer 1 after a 4096-byte gap (non-contiguous, distinct offsets)
        let off0 = 1024usize;
        let off1 = off0 + per + 4096;
        let nbytes = off1 + per + 1024;
        let image_tables = Tables {
            t,
            prefill: true,
            engram_emb: vec![(off0, 0), (off1, 1)],
            nbytes,
            ..Tables::default()
        };
        // in-place production gather into the image offsets
        let full_before = &prompt[..pos0 as usize];
        let column = [0i64];
        let pos = [pos0];
        let real = [n as i64];
        let bindptr = [0i64, full_before.len() as i64];
        let empty = [0i64, 0];
        let rows_full = Rows {
            column: &column,
            pos0: &pos,
            real: &real,
            window_first: &column,
            window_indptr: &empty,
            window: &[],
            window_ids: &[],
            history_indptr: &empty,
            history: &[],
            before_indptr: &bindptr,
            before: full_before,
        };
        let ids = engram_ids(&engram, &rows_full, tokens, t).unwrap();
        let mut in_place = vec![0u8; nbytes];
        {
            let mut w = words(&mut in_place, nbytes).unwrap();
            engram_gather_host(&engram, &image_tables, &mut w, &ids, &hts, t).unwrap();
        }
        // prefetch into a contiguous layer-major ring, then copy to the image offsets
        let keep = (engram.n - 1).min(pos0 as usize);
        let short_before = &prompt[pos0 as usize - keep..pos0 as usize];
        let mut ring = vec![0u8; layers * per];
        engram_prefetch_gather(&engram, &hts, short_before, tokens, pos0, t, &mut ring).unwrap();
        let mut copied = vec![0u8; nbytes];
        for &(offset, e) in &image_tables.engram_emb {
            copied[offset..offset + per].copy_from_slice(&ring[e * per..e * per + per]);
        }
        assert_words_eq(&buf_words(&in_place), &buf_words(&copied), "ring copy vs in-place");
    }

    /// Isolated gather timing against the REAL checkpoint mmap tables (no device, no boot): the
    /// production 2048-column chunk, random rows (a fresh prompt's case), serial vs threaded, with
    /// a bit-exact check of every arm against the serial output on the real bytes. Ignored by
    /// default; run with `cargo test -p resin-gaudi -- --ignored engram_gather_real_table_bench`.
    #[test]
    #[ignore]
    fn engram_gather_real_table_bench() {
        let ckpt = std::env::var("DS41_CHECKPOINT").unwrap_or_else(|_| {
            "/home/nat/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017\
             /snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
                .into()
        });
        let index = std::fs::read_to_string(format!("{ckpt}/model.safetensors.index.json"))
            .expect("checkpoint index");
        // the two Engram layers' shards, out of the weight map
        let shard_of = |layer: usize| -> String {
            let key = format!("\"layers.{layer}.engram.embed.weight\": \"");
            let at = index.find(&key).expect("engram weight map entry") + key.len();
            index[at..index[at..].find('"').unwrap() + at].to_string()
        };
        // a safetensors tensor's (rows, data start, data end) out of the shard header
        let tensor = |header: &str, name: &str| -> (usize, usize, usize) {
            let at = header.find(&format!("\"{name}\"")).expect(name);
            let rest = &header[at..];
            let int_after = |key: &str| -> usize {
                let s = &rest[rest.find(key).unwrap() + key.len()..];
                let end = s.find(|c: char| !c.is_ascii_digit()).unwrap();
                s[..end].parse().unwrap()
            };
            let rows = int_after("\"shape\":[");
            let key = "\"data_offsets\":[";
            let lo = int_after(key);
            let hi = {
                let s = &rest[rest.find(key).unwrap() + key.len()..];
                let comma = s.find(',').unwrap();
                let s = &s[comma + 1..];
                let end = s.find(|c: char| !c.is_ascii_digit()).unwrap();
                s[..end].parse::<usize>().unwrap()
            };
            (rows, lo, hi)
        };
        let mut maps = Vec::new();
        let mut hts: Vec<HostTable> = Vec::new();
        let mut rows_n = Vec::new();
        for layer in [1usize, 14] {
            let path = format!("{ckpt}/{}", shard_of(layer));
            let len = std::fs::metadata(&path).unwrap().len() as usize;
            let cpath = std::ffi::CString::new(path.clone()).unwrap();
            // SAFETY: a read-only shared mapping of the whole shard, kept alive in `maps` until the
            // test ends; the HostTable slices borrow it exactly as the runner's numpy views do.
            let (ptr, fd) = unsafe {
                let fd = libc::open(cpath.as_ptr(), libc::O_RDONLY);
                assert!(fd >= 0, "open {path}");
                let ptr = libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    fd,
                    0,
                );
                assert_ne!(ptr, libc::MAP_FAILED, "mmap {path}");
                (ptr as *const u8, fd)
            };
            let raw = unsafe { std::slice::from_raw_parts(ptr, len) };
            let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
            let header = std::str::from_utf8(&raw[8..8 + hlen]).unwrap();
            let base = 8 + hlen;
            let name = format!("layers.{layer}.engram.embed");
            let (rows, wlo, whi) = tensor(header, &format!("{name}.weight"));
            let (_, slo, shi) = tensor(header, &format!("{name}.scale"));
            assert_eq!(whi - wlo, rows * 256);
            assert_eq!(shi - slo, rows * 8);
            // residency of the table's own pages (the gather's read term depends on it); mincore
            // needs a page-aligned range
            let page = 4096usize;
            let lo = (base + wlo.min(slo)) & !(page - 1);
            let hi = (base + whi.max(shi) + page - 1) & !(page - 1);
            let pages = (hi - lo) / page;
            let mut vec = vec![0u8; pages];
            let rc = unsafe {
                libc::mincore(
                    ptr.add(lo) as *mut libc::c_void,
                    hi - lo,
                    vec.as_mut_ptr(),
                )
            };
            let resident = if rc == 0 {
                vec.iter().filter(|&&v| v & 1 == 1).count() as f64 / pages as f64
            } else {
                -1.0
            };
            eprintln!(
                "layer {layer}: {rows} rows from {}, table pages {resident:.1}% resident",
                path.rsplit('/').next().unwrap()
            );
            hts.push(HostTable {
                weight: &raw[base + wlo..base + whi],
                scale: &raw[base + slo..base + shi],
            });
            rows_n.push(rows);
            maps.push((ptr, len, fd));
        }
        let (t, layers, width) = (2048usize, 2usize, 24usize);
        let per = t * 256 * width * 4;
        let tables = Tables {
            t,
            prefill: true,
            engram_emb: vec![(0, 0), (per, 1)],
            nbytes: 2 * per,
            ..Tables::default()
        };
        let engram = Engram {
            token_map: vec![],
            pad_id: 0,
            pad_token: 2,
            multipliers: vec![],
            n: 4,
            heads: 8,
            layers,
            primes: vec![],
            offsets: vec![],
        };
        // random rows: a fresh prompt's scattered ids (no n-gram repetition)
        let mut state = 0x1234_5678_9abc_def0u64;
        let ids: Vec<i64> = (0..t * layers * width)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) % rows_n[0] as u64) as i64
            })
            .collect();
        let mut serial = vec![0u8; tables.nbytes];
        let mut arm = vec![0u8; tables.nbytes];
        let time = |buf: &mut [u8], f: &dyn Fn(&mut Words<'_>) -> Result<(), String>| -> f64 {
            let start = std::time::Instant::now();
            let mut w = words(buf, tables.nbytes).unwrap();
            f(&mut w).unwrap();
            start.elapsed().as_secs_f64() * 1e3
        };
        for rep in 0..3 {
            let ms = time(&mut serial, &|w| {
                engram_gather_serial(&engram, &tables, w, &ids, &hts, t)
            });
            eprintln!("BENCH serial rep {rep}: {ms:.1} ms");
        }
        for threads in [2usize, 4, 8, 16] {
            for rep in 0..3 {
                let ms = time(&mut arm, &|w| {
                    engram_gather_threaded(&engram, &tables, w, &ids, &hts, t, threads)
                });
                eprintln!("BENCH threaded-{threads} rep {rep}: {ms:.1} ms");
            }
            assert_words_eq(
                &buf_words(&serial),
                &buf_words(&arm),
                &format!("real tables, threaded-{threads}"),
            );
        }
        for (ptr, len, fd) in maps {
            unsafe {
                libc::munmap(ptr as *mut libc::c_void, len);
                libc::close(fd);
            }
        }
    }
}
