"""DeepSeek-V4.1-Flash forward steps on one Gaudi card: one tensor-parallel rank of ``nranks``.

A step runs T columns: one sequence's prefill chunk, or one decode token for each of up to MAX_T sequences. The
host fills the step's tables and uploads them in one copy, then launches the embedding, every layer, and the
head. A layer is an Engram lookup (layers in ``engram_layer_ids``), the attention launches, and the MoE. Each
sub-layer's partial is summed over the ranks between launches, as are the Engram rows; the logits slices are
all-gathered.

Attention stores the step's keys before it reads them:

- every layer stores each column's key in its WINDOW page and attends over the 128 positions up to the
  column's own, in slots of ``query_block`` columns (decode: one column per slot);
- a KV owner (ratio r) also compresses: each group of r tokens that the step completes becomes one entry of
  the owner's HISTORY pages, with its index key. A ratio-2 group whose first token ran in an earlier step reads
  that token from the pending state, and a step that ends inside a group leaves its token there;
- an index source scores the owner's index keys for every column (launches of up to 2048 keys per slot) and
  lists the column's top 512 entries; a compressed layer attends over its window and the listed entries of its
  owner in one softmax with the attention sink.

Engram hash ids are computed on the host from each row's last tokens (``Row.before``).
"""

from __future__ import annotations

import bisect
import hashlib as _hashlib
import os
import os as _os
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from resin.models.deepseek_v41 import DeepSeekV41Config
from resin_models_gaudi.common.sampling import PARAMS, TOP_MAX
from resin_models_gaudi.deepseek_v41 import cp4 as C4
from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.deepseek_v41.cache import (
    CMP_PAGE_ROWS,
    HISTORY_TOKENS,
    INDEX_ROWS,
    PAGE_ROWS,
    PAGE_TOKENS,
    PENDING_SLOTS,
    STATE_FLOATS,
    CacheGeometry,
)
from resin_models_gaudi.deepseek_v41.rope import cs_table, layer_frequencies
from resin_models_gaudi.deepseek_v41.weights import (
    RankSlices,
    engram_hash_tables,
    engram_table,
    prepare_compressed,
    prepare_draft_stage,
    prepare_engram,
    prepare_layer,
    reader,
    table_rows,
)
from resin_models_gaudi.glm5_3_flash.layers import sample_graph
from resin_models_gaudi.glm5_3_flash.model import (
    _Op,
)
from resin_models_gaudi.loading.convert import bf16_to_f32, kperm
from resin_models_gaudi.loading.progress import info, progress, weight_file_bytes
from resin_models_gaudi.loading.upload import WeightLoader
from resin_models_gaudi.synapse.graph import Recipe, RecipeCache
from resin_models_gaudi.synapse.runtime import Device

DECODE_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
PREFILL_BUCKETS = (32, 128, 512, 1024, 2048)
PAGED_T = 128  # prefill launches this wide decode each routed expert once per page of its rows
MAX_T = DECODE_BUCKETS[-1]
# THE DECODE STEP'S PER-LAYER PARTIAL IS ALL-REDUCED, NOT ALL-GATHERED. This was 16: steps of up to 16 columns
# all-gathered the ranks' partials and summed them in the next graph (one collective that moves T x nranks
# columns, and the sum fused into `rg_mhc_res_f32`), on the theory that for a narrow step one gather plus a free
# sum beats a reduce. The arithmetic was the same either way -- the same kernel sums the rank dimension, with
# `ranks` values in the gathered arm and 1 in the reduced one -- but the COLLECTIVE was not: a bs1 decode step
# issued 80 `hcclAllGather`s of 5,120 f32 (20 KB) a step, and on 2026-12-13 one of them lost its completion on
# rank 1 (`hccl.log`: `ArchStream 0 is stuck on Long So value 0x1a51d`, 18 signals missing; the 9 compute
# completions behind it queued and undispatched; the same two network queues stuck in an earlier boot at
# 02:00:38). 0 makes every shape take the all-reduce arm, which is the arm every step wider than 16 columns and
# every CP4 round already ran, and which `refs/Gaudi2-dsv41` uses for decode (`all_reduce_bf16/f32`, its host FAR
# only for R <= 6 rows). A decode step now issues 80 `hcclAllReduce`s of the same 5,120 f32 IN PLACE plus the
# head's ONE `hcclAllGather` (which gathers disjoint vocabulary slices, so a sum there would be wrong and it is
# left alone). What changes besides the collective: the graphs lose their `_g{ranks}` form (the `p` input is
# (H, T, 1) instead of (H, T, ranks)), the T <= 16 shapes compile as the non-gathered graphs, and the
# Engram-on-card decode path stops sharding its wkv product (`eg_sharded` is gated on `gathered`; the production
# preset is `engram="host"`, so it is inert there). The sum is the same 4-way f32 sum in a different association
# order, which is not bit-exact across arms: the parity arm of the boot is the check, not this comment.
# `tests/test_ds41_allreduce_partials.py` pins both arms call for call.
GATHER_T = 0
TMAX = PREFILL_BUCKETS[-1]
# A prefill head computes only the columns the sampler/scorer asks for. The compact all-gather and
# sampler use this window; a prompt-logprob chunk still runs the full head (scoring needs arbitrary
# columns), while an ordinary prefill chunk runs only the last column of each row.
HEAD_COLS = 64
COEF_LANES = 24
CP4_PROBE = 256
def pfcap_bytes(hidden: int, layers: int) -> int:
    """The per-layer capture's buffer: one `4 * hidden` f32 column a layer, at the stride its copy writes
    (`4 * column` bytes, i.e. the copy's own size -- a `column`-byte slot made the layers overlap four ways
    and ran the last ones past the end of the buffer)."""
    return 4 * (4 * hidden) * layers


PF_EMB_COLS = 64
"""columns of the embed's own output the CP4_DEBUG probe copies: a token's `4 * H` values are one contiguous
run, so the first `PF_EMB_COLS` of them are a contiguous block (the old `256 * T` byte copy was a prefix of
the buffer, i.e. only its first `256 * T / (4 * H)` columns, read as if it were a column map)"""
PF_CAPTURE_COL = 1023
"""the column the ordinary prefill's per-layer probe reads: the CP4 round's owner column is (slice 1, row 511),
so this is token 1023 of a rank -- the only column the two arms can compare token for token"""
"""feature rows the CP4_DEBUG per-layer probe copies: a token is a column of a (features, tokens) tensor, so a
column is strided and only a row block is contiguous"""
"""lanes of the mHC coefficient table (T, 24): the pre-mix, the post and the comb matrix share them"""
QUERY_BLOCK = 128  # prefill columns per window slot
INDEX_KEYS = 2048  # index keys per index slot
# The selection arm: "tiled" is the key-tiled chain with its running set and per-tile merge (today's path);
# "rows" is the row-chunked one-pass selection -- the same key-tiled SCORE, each tile writing its slice of a
# (K_vis, R) f32 slab, then ONE ix_thr/ix_bcnt/ix_list over the slab. No running set, no assemble, no merge:
# each row's top-k is an independent problem, so the workspace is K_vis x R x 4 and the selection is one launch
# instead of one merge per key tile. MEASURED at the production width: tiled whole index path 7.61 us/col
# (merge 7.58, every other stage 0.02), rows one-pass selection 3.68 us/col at R=512 / 4.31 at R=128.
#
# "rows" is the DEFAULT and the only arm production runs. The slow arm is reachable only by naming it
# explicitly, and a wrong value is a startup error rather than a silent fall back to it:
#   unset, empty          -> rows
#   RESIN_IX_SELECT=tiled-is-slow -> the tiled chain, kept for bisection
#   anything else         -> raise (including "rows": it is the default, so naming it is a mistake)
_ROWS, _SLOW = "rows", "tiled-is-slow"
_selected = os.environ.get("RESIN_IX_SELECT")
if _selected in (None, ""):
    _selected = _ROWS
elif _selected != _SLOW:
    raise RuntimeError(
        f"RESIN_IX_SELECT={_selected!r} is not a valid selection arm: leave it unset for the default "
        f"({_ROWS}), or set {_SLOW!r} to run the slow tiled chain (bisection only)"
    )
IX_ROWS = _selected == _ROWS
IX_SELECT = _selected  # the arm's name, for logging

# the candidate-pruned selection is gated per step by the fill (Counts::pfsel, above 32768 visible keys);
# RESIN_IX_PREFILTER=0 forces the plain one-pass selection everywhere (measured a wash end to end)
IX_PREFILTER = os.environ.get("RESIN_IX_PREFILTER", "1") != "0"


def ix_row_chunk(keys: int, budget_mb: int | None = None) -> int:
    """R for the row-chunked selection: ``clamp(budget / (4*keys), 128, 2048)`` -- the reference's
    ``M*N*4 <= cap`` rule, so the slab stays inside the budget at every context (256 MB default: R=128 at 512k,
    R=512 at 93k)."""
    mb = int(os.environ.get("RESIN_IX_ROW_BUDGET_MB", "256")) if budget_mb is None else budget_mb
    r = (mb * 2**20) // (4 * max(1, keys))
    r = (r // 64) * 64  # a multiple of 64: the slot records are (8, S) and the column bases must be 256B aligned
    return max(64, min(2048, r))

def ix_slab_cols_for(kmax: int) -> int:
    """Columns the rows arm's score slab holds: the budgeted row-chunk width in whole query blocks.

    A chunk is an integral number of the fill's per-block slot records (``ds_ix_gslot.c`` writes one per query
    block, lane 5 = the block's first column, which ``ix_tile_place`` reads), so the width is a multiple of
    ``QUERY_BLOCK``.

    The score recipe binds that table at ``rec + 4*IX_SLOT_STRIDE*(stride*tt + b0)`` for the chunk's first
    block ``b0``, and a persistent tensor's section base must be 256-byte aligned. With the old 8-i32 = 32 B
    slot record that held only when ``b0 % 8 == 0``, which forced 1024-column chunks (1.97 GiB). The record is
    now ``IX_SLOT_STRIDE`` = 64 i32 = 256 B, so ``256*b0`` is aligned for EVERY block and a chunk is one query
    block: ``4*kmax*128 = 0.24609375 GiB`` at 512k, against the ``4*kmax*TMAX = 3.9375 GiB`` the slab used to
    be. The cost is the slot table itself, which grows from 32 B to 256 B a block.
    """
    return max(QUERY_BLOCK, -(-ix_row_chunk(kmax) // QUERY_BLOCK) * QUERY_BLOCK)


SPARSE_BATCH = 64  # columns per sparse query-block batch: the compact (kc, batch) staging bounds the OOM term
IX_CHAIN_G = 8  # tiles per bucketed index-chain recipe: ceil(tiles/G) launches carry one device-resident top-512
# The staging budget for tiles whose SCORING is in flight at once inside one chain recipe (`ix_chain_window`):
# `index_chain_graph`'s window. At window 1 the tiles serialise on one staging set; a window of K lets K tiles'
# gather -> dequant -> GEMM -> acc overlap the sequential merge chains, at K staging sets of workspace.
IX_CHAIN_WINDOW = 16 << 20
PREFILL_IX_SLOTS = 16
PREFILL_IX_PARTS = 4  # a prefill index launch's slots in parts (index_score_graph)
# a prefill step whose every column sees more than PREFILTER_MIN entries picks each column's top 512 from the
# entries of its PREFILTER_BLOCKS blocks of 8 with the largest maxima (index_select_graph)
PREFILTER_BLOCKS = (
    576  # 512, the newest block (ix_bmax keeps it), in whole groups of 64
)
PREFILTER_MIN = 10240
# the same gate in the fill's units: the prefilter pays only from PREFILTER_MIN_CHUNKS visible key tiles up --
# `Counts::pfsel` (crates/resin-gaudi/src/ds41/mod.rs: `chunks >= PREFILTER_MIN_CHUNKS`, chunks = ceil(vis /
# INDEX_KEYS), so the first trigger seen is vis >= 15 * INDEX_KEYS + 1 = 30721 keys).  The step program's
# `_R_PFSEL` register selects with it: prefill between the plain and the candidate-pruned selection, decode
# between the plain and the RADIX selection (`ixr_selr`, the same 512th-largest threshold across all cores).
PREFILTER_MIN_CHUNKS = 16
# a prefill step whose columns see at most DENSE_KEYS compressed entries attends over every visible entry of each
# query block, with the lists as masks (attention_out_graph's dense part), instead of gathering each column's list
# The dense prefill compressed attention (`attention_out_graph(dense=...)`, one launch per layer over every
# visible entry of a query block) is DISABLED: its mask is computed from `ix_tile` and `ix_thr`, and neither is
# written by any arm -- `ix_tile`'s only binder (`_ix_group_names`, kind "b") has no callers, and `ix_thr` is 0
# in both the tiled and the rows arm (dumped from two capture boots). The kernel's KEPT rule is "visible AND
# index score above the column's threshold", so the mask has been inert (a zero tile admits every entry) and
# the arm has been attending over every visible entry -- which is what the design wants, but by accident. The
# sparse/tiled path is the one every gate verifies, so prefill takes it unconditionally until the dense arm has
# real inputs (see GOAL-STATUS.md). This also removes the 8.7 % of a 4k chunk the index path spent computing a
# list and a threshold that the inert mask never used.
DENSE_KEYS = 2048
DSPARK_ROWS = (
    8  # rows per speculative step: (block + 1) columns each fit the decode buckets
)
# VESTIGIAL (passed to the Rust engine's config and unused there since the radix selection's gate became
# `Counts::pfsel` / `_R_PFSEL`, i.e. PREFILTER_MIN_CHUNKS visible key tiles): decode's radix selection is
# chosen by that register, not by this number.
RADIX_MIN = 20480
J = 24  # Engram rows per column: (max n-gram - 1) x heads
# the registers of a decode step's native program: sparse, cand, candidate launches, and per index ratio
# (1, 2) the second selection arm and the index launches
_R_SPARSE, _R_CAND, _R_IXC = 0, 1, 2
_R_PFSEL = {1: 3, 2: 4}  # was _R_RADIX: the fill never wrote it and the step program never read it. It now
# carries the step's selection choice -- 0 plain one-pass, 1 the second arm -- set by the fill from the step's
# visible key tiles (`Counts::pfsel`, chunks >= PREFILTER_MIN_CHUNKS): prefill's second arm is the
# candidate-pruned prefilter, decode's is the radix threshold.
_R_IX = {1: 5, 2: 6}
_R_COLUMN = 7  # the column whose logits a one-column head gathers
# 1 when the step's prompt carries an image span: the embed section launches the splicing graph.
# 20 is a new slot, past the executor's own 0..19 (13 is `R_BYTES`, the table image's size).
_R_MEDIA = 20
# per index ratio, a prefill step's dense attention and its prefiltered selection
_R_DENSE = {1: 8, 2: 9}
_R_PF = {1: 10, 2: 11}
_REGISTERS = 22
# Bytes kept out of the arena for the step tables and the recipes' workspaces. A recipe compiles with its own
# workspace on the card and keeps it: after the 281 graphs of this model compile, 6.3 GiB of a card's free memory
# is gone (measured: 20.2 GiB free at attach, 13.9 GiB left after the compile), and it stays gone for the process.
# So the reserve has to cover that 6.3 GiB as well as the step's own scratch; at 5 GiB a cold recipe cache sizes
# the arena into memory the compile is holding and the arena allocation fails. 7 GiB leaves ~1.3 GiB of slack.
WORKSPACE_RESERVE = 7 << 30
# the tower's span budget, from the checkpoint's `vision_config.max_image_tokens`
VISION_MAX_IMAGE_TOKENS = 1024
# The CP4 prefill (deepseek_v41/cp4.py): a chunk-parallel prefill where rank r owns a contiguous slice of a
# round's 4 * Tp global tokens, attention runs the full 64 heads locally with no collective, and the routed
# MoE runs once per layer over the whole round. It is the DEFAULT prefill of the shipping four-rank shape,
# so there is no positive environment variable to set: `DEBUG_DISABLE_RESIN_DS41_CP4` (see `_cp4_enabled`)
# is the debug-only A/B escape hatch that runs the ordinary full-layer path instead.
# The round's tokens per rank is a FIXED SHIPPED NUMBER (`cp4.TP`, 1,024), not an environment knob: the round's
# span is the Engine's prefill row and every collective's shape, so an override is a way to boot a geometry
# nothing was measured on.
def _cp4_enabled(nranks: int) -> bool:
    """Whether this process runs the CP4 prefill: it is the DEFAULT on a four-rank DSv4.1 process (the shipping
    shape) and `DEBUG_DISABLE_RESIN_DS41_CP4` is the debug-only A/B escape hatch that turns it off.

    The environment is read here, at the moment of the question, rather than at import: a launcher that sets the
    debug switch has no line to forget, and nothing depends on the order of two imports for the answer. The
    legacy `RESIN_DS41_CP4` is still consulted, and its off spellings RAISE -- see `cp4.check_legacy_switch`.
    """
    return C4.enabled(
        nranks,
        os.environ.get(C4.DISABLE_ENV),
        os.environ.get("RESIN_DS41_CP4"),
    )


def _cp4_write(nranks: int) -> int:
    """The Engine's prefill-row span: a whole CP4 round on a four-rank DSv4.1 process, else the ordinary bucket.

    A round is `ranks * Tp` tokens and the Engine caps a row at the cache layout's window-group
    ``max_write_tokens``, so the CP4 build declares the widest round's whole span -- otherwise the planner splits
    every round into two 2,048-token rows that are not rounds. Off (or not four ranks), it stays the largest
    ordinary prefill bucket.
    """
    return C4.row_tokens(CP4_TP) if _cp4_enabled(nranks) else TMAX


CP4_TP = C4.TP
# The round geometries this process BUILDS: the shipped round (4 * 1,024 = 4,096 tokens) and the short round
# (4 * 512 = 2,048 tokens). `plan_route` picks per ROW the smallest one whose round holds it, so a 2,048-token
# prompt is one unpadded 2,048-token round and a longer prompt's rows keep the 4,096-token round. Both
# geometries' graphs, templates and per-round constants live in one process; the BUFFERS are sized for the
# widest (`CP4_TP`) and a short round binds their first half.
CP4_ROUND_TPS = tuple(t for t in C4.ROUND_TPS if t <= CP4_TP)
# The tokens one Engine prefill row may write: a CP4 round is ranks * Tp tokens and the Engine caps a row at
# the cache layout's window-group max_write_tokens, so a CP4 build declares the widest round's whole span
# (otherwise the planner splits every round into 2048-token rows that are not rounds). Off -- the debug
# switch, or a process that is not the four-rank shipping shape -- it stays the largest ordinary bucket.
CP4_WRITE = C4.row_tokens(CP4_TP)
# RESIN_DS41_CP4_VERIFY=0 skips the startup byte-for-byte gate on the replicated arena (it reads every
# replicated shard back and compares it with the TP4 weight it came from, ~2.8 GiB of device reads a rank)
CP4_VERIFY = os.environ.get("RESIN_DS41_CP4_VERIFY", "1") != "0"
# Diagnostic: RESIN_DS41_WINDOW_ONLY=1 makes every layer a window-only layer -- no compressed KV, no index
# chain, no compressor -- which splits "the answer is garbage" into "the compressed path" vs "everything
# else" in one boot.  It is a probe, never a serving configuration.
WINDOW_ONLY = bool(os.environ.get("RESIN_DS41_WINDOW_ONLY"))
# the sampler's outputs for up to MAX_T columns: tokens, logprobs, top ids, top logprobs (256-byte aligned)
_SAMPLED = {
    "tok_out": 0,
    "lp_out": 4 * MAX_T,
    "top_idx": 8 * MAX_T,
    "top_lp": 8 * MAX_T + 4 * TOP_MAX * MAX_T,
}
_SAMPLED_BYTES = 8 * MAX_T + 8 * TOP_MAX * MAX_T
_SAMPLE_TABLE = 4 * PARAMS * MAX_T + 256  # the rows' parameters, then ``last``
_SAMPLE_LAST = 4 * PARAMS * MAX_T


def _win_dbg() -> bool:
    """Whether the ordinary path keeps its window attention's softmax statistics (`RESIN_DS41_CP4_DEBUG`).

    The stats are anonymous unless the graph asks for them (`attention_window_graph`'s `dbg`), so the ordinary
    arm needs this switch as well as the CP4 round: it is the only way to compare the two arms' window
    attention head-for-head at one token."""
    return _os.environ.get("RESIN_DS41_CP4_DEBUG") not in (None, "", "0")


def _evidence(line: str) -> None:
    """A startup fact that must be READ, not filtered: the ledger and the replication gate. Every rank prints
    it, to stderr, regardless of the model's `log` sink -- the model's log is for per-layer progress, which
    three of four ranks suppress."""
    import sys as _sys

    print(line, file=_sys.stderr, flush=True)


def bucket(n: int, prefill: bool) -> int:
    for b in PREFILL_BUCKETS if prefill else DECODE_BUCKETS:
        if n <= b:
            return b
    raise ValueError(
        f"{n} columns exceed the {'prefill' if prefill else 'decode'} buckets"
    )


def _native_rows(rows) -> tuple[np.ndarray, ...]:
    """``Ds41Fill``'s row arguments: per row its column, pos0, real tokens and first window block, then the
    WINDOW rows and ids, the HISTORY rows and the tokens before pos0 of every row, flat with their offsets.

    Every ds41 row passes through here, so this is where the row-level preconditions the fill relies on are
    checked. The load-bearing one is the compressor's: a ratio-2 group whose first token is at an ODD
    position reads the pending record of the position BEFORE it (`cache.pending_row`), and that record was
    written by an earlier step of the SAME sequence. A row that starts a sequence at an odd position
    therefore reads whatever the slab last held -- another request's record. ONE thing is checkable from a
    row and is checked here: the row's WINDOW table must cover its own first position
    (``window_first <= pos0 // PAGE_TOKENS``). Every block the row names, and every pending read the fill
    makes from it, is inside that span.

    What is NOT checkable from a row is whether it starts a sequence: a fresh row at an odd ``pos0`` would
    carry a table covering ``pos0 - 1`` exactly like a continuation, so the parity itself cannot be asserted
    here. (An earlier version of this check also tested `window_first > (pos0 - 1) // PAGE_TOKENS` for odd
    `pos0`; that branch is UNREACHABLE -- for odd `pos0`, `pos0 // page == (pos0 - 1) // page` always, so the
    check above already implies it -- and it was deleted rather than left as a test that cannot fire.) The
    parity holds in the shipped configuration because a fresh prompt starts at 0, a prefix-cache hit starts
    at a ``HISTORY_TOKENS`` (256) multiple, and a CP4 round starts at ``start_pos + first`` with both terms
    even; the check above is the tripwire for a planner change that starts a row outside the table it names.
    """
    page = PAGE_TOKENS
    for r in rows:
        if r.window_first > r.pos0 // page:
            raise ValueError(
                f"row at column {r.column}, pos0 {r.pos0}: its WINDOW table starts at logical block "
                f"{r.window_first}, past the row's own first block {r.pos0 // page}; the row would "
                f"store its keys in a block it does not name"
            )

    def flat(parts):
        lens = [len(p) for p in parts]
        indptr = np.zeros(len(parts) + 1, np.int64)
        np.cumsum(lens, out=indptr[1:])
        values = (
            np.concatenate([np.asarray(p, np.int64) for p in parts])
            if indptr[-1]
            else np.zeros(0, np.int64)
        )
        return indptr, values

    window_indptr, window = flat([r.window for r in rows])
    _, window_ids = flat([r.window_ids for r in rows])
    history_indptr, history = flat([r.history for r in rows])
    before_indptr, before = flat([r.before for r in rows])
    return (
        np.array([r.column for r in rows], np.int64),
        np.array([r.pos0 for r in rows], np.int64),
        np.array([r.real for r in rows], np.int64),
        np.array([r.window_first for r in rows], np.int64),
        window_indptr, window, window_ids, history_indptr, history, before_indptr, before,
    )  # fmt: skip


@dataclass(frozen=True, slots=True)
class Shape:
    """A step's graph shape: T columns, prefill (one row) or decode (one column per row)."""

    T: int
    prefill: bool

    @property
    def qb(self) -> int:
        """columns per window and index slot"""
        return min(self.T, QUERY_BLOCK) if self.prefill else 1

    @property
    def win_slots(self) -> int:
        return self.T // self.qb

    @property
    def win_keys(self) -> int:
        """a slot's window keys: up to qb + 127 positions from a page start"""
        return 384 if self.prefill else 256

    @property
    def blocks(self) -> int:
        """query blocks of the step: one per row when decoding, ``qb`` columns each when prefilling"""
        return self.T // self.qb

    @property
    def ix_slots(self) -> int:
        """index slots per launch (decode: fewer launches for wider steps); at most eight blocks' worth, so a
        launch covers whole tiles of a merge group and the group stays inside ix_thr's vector window"""
        slots = PREFILL_IX_SLOTS if self.prefill else 32 if self.T >= 4 else 16
        return min(slots, 8 * self.blocks)

    @property
    def groups2(self) -> int:
        """ratio-2 groups a step can complete"""
        return self.T // 2 + 1 if self.prefill else self.T


def ix_band_bytes(tmax: int, cp4_tp: int | None = None) -> dict[str, int]:
    """The bytes of the four per-column index tables a step and a CP4 round BAND, by table name.

    ``_ix_ops``'s ``io()`` gives slice ``sl`` of a round its own band of ``ix_list``/``ix_lslots``/``ix_thr``
    (``ix_thr2`` shares the threshold's band): the chain writes each slice's RELATIVE columns, so slice ``sl``
    starts at ``sl * 4*{INDEX_TOP, 8, 64} * R`` bytes. A round of ``nsl = cp4_tp // R`` slices therefore needs
    ``nsl * R`` columns of table, and the step's ``TMAX`` alone is not it: at ``cp4_tp = 4096`` (8 slices) the
    listing needed 8 MB of a 4 MB buffer and the threshold 1 MB of 512 KB, so the round refused by name
    (``_cp4_check_binds``) instead of running -- loud, but ``TP_CHOICES`` advertises 4096. ``cp4_tp = 2048``
    fits exactly and 1024 has 2x headroom.

    ``max(tmax, nsl * R)`` is ``tmax`` for every ordinary step and for ``cp4_tp <= TMAX``, so no ordinary
    binding moves: the tables are only ever bound at offsets a whole step's worth in.
    """
    cols = max(tmax, (cp4_tp // C4.R) * C4.R if cp4_tp else 0)
    return {
        "ix_list": 4 * L.INDEX_TOP * cols,
        "ix_lslots": 4 * 8 * cols,
        "ix_thr": 4 * 64 * cols,
        "ix_thr2": 4 * 64 * cols,
    }


def cp4_route_input(layer: int, engram_layers) -> str:
    """The residual buffer a layer's ffn sub-layer reads: ``x2`` (the post-Engram stream) on an Engram layer,
    ``x1`` (the attention's own residual) on every other layer.

    An Engram layer's attention takes ``residual=False``: it READS ``X_eg`` (``x2``, which the Engram graph
    wrote) instead of computing the mHC post, so it never writes ``X_out`` and ``x1`` keeps the Engram graph's
    pre-gate residual. The ordinary path tracks exactly this with its ``cur``: on an Engram layer it sets
    ``cur = 2`` and the ffn sub-layer reads ``x[2]``; otherwise the attention wrote ``x[cur]`` and the ffn
    reads that one.

    Reading ``x1`` on an Engram layer therefore drops the Engram's gated contribution from the ffn's input, and
    the residual stops growing at the ordinary path's rate. Measured at 4k, rank 0, token 1023 (the only column
    the two arms can compare token for token): L1's residual increment is **2.227 against the ordinary arm's
    4.883**, and the deficit propagates -- L2's ``|p_attn|`` 37.5237 against 32.4680, which was being read as a
    compressed-attention fault. The partials stay close (L1 ``|p_attn|`` 1.0028 x, ``|p_ffn|`` 1.0509 x of the
    ordinary's) because the collapse's RMSNorm makes them insensitive to the residual's MAGNITUDE, which is
    exactly the signature: the residuals are 0.72-0.80 x while the partials are ~1.00 x, from the first Engram
    layer onward, with L0 (identity coefficients, no Engram) exact.
    """
    return "x2" if layer in engram_layers else "x1"


def cp4_attention_input(layer: int, engram_layers) -> str:
    """The residual buffer a compressed layer's sub-layer COLLAPSES: ``x2`` on an Engram layer, ``x0`` otherwise.

    Distinct from `cp4_route_input`, which is the FFN's input (the attention's OUTPUT, ``x1``, on a plain
    layer): this one is what the attention's own collapse reads, and the COMPRESSOR must read the same buffer
    because it collapses the same ``X``. The ordinary path cannot drift here -- `attention_pre_graph` collapses
    X once and `_compress_store` consumes that ``h32``, with ``residual=False`` making X the ``x2`` input on an
    Engram layer -- so this helper exists only because a round splits the compressor into its own graph.
    """
    return "x2" if layer in engram_layers else "x0"


def rows_arm_query_block(shape: Shape) -> int:
    """The query block the rows arm's index-score family is built with for ``shape``: the STEP's own
    ``Shape.qb``, and the only value that covers its chunk.

    ``index_score_g_graph``'s ``query_block`` is the COLUMN COUNT OF ONE SLOT, not a tile width: the kernel
    documents its index space as ``[C/1024, Q/8, S]`` and its accumulator reads ``sq[h + NH*t]`` for ``t < Q``,
    writing each score at the token's absolute column ``qtok0 + t``. So ``S`` slots of ``Q`` columns cover
    ``S*Q`` columns of the recipe's ``T``, and the rows arm binds ``S = ix_arm_slots(shape) = ix_cols//qb``
    slots whose records the gslot built at ``Shape.qb``-wide blocks: ``S*Q`` must be exactly the chunk's
    ``ix_cols`` or the tail of every block is scored by nobody while `ix_tile_place` copies it into the slab
    anyway (which is what a CP4 round did with the window staging's 64-column slot width -- half of every
    compressed layer's columns selected their keys out of the previous recipe's bytes).

    ``rows_arm_graphs`` refuses a value that does not cover the chunk, so a caller cannot reintroduce it.
    """
    return shape.qb


@dataclass(frozen=True, slots=True)
class Row:
    """One sequence of a step: its first column, first position, real tokens, and its cache blocks: WINDOW block
    rows and ids from logical block ``window_first``, HISTORY block rows from block 0; ``before`` holds the
    sequence's token ids at the (Engram max n-gram - 1) positions before pos0 (those that exist) and ``tokens`` the step's."""

    column: int
    pos0: int
    real: int
    window: np.ndarray
    window_ids: np.ndarray
    window_first: int
    history: np.ndarray
    before: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    def window_row(self, position):
        return self.window[np.asarray(position) // PAGE_TOKENS - self.window_first]

    def window_id(self, position):
        return self.window_ids[np.asarray(position) // PAGE_TOKENS - self.window_first]


def subtract(ranges: list[tuple[int, int]], cut: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """``ranges`` less ``cut``: the pieces of each range outside every cut range, in order and disjoint."""
    out: list[tuple[int, int]] = []
    for lo, hi in ranges:
        pieces = [(lo, hi)]
        for clo, chi in cut:
            pieces = [
                piece
                for a, b in pieces
                for piece in ((a, min(b, clo)), (max(a, chi), b))
                if piece[0] < piece[1]
            ]
        out.extend(pieces)
    return out


class _Tables:
    """Byte offsets of a step's tables (one shape) in the device table buffer, and views of each in the pinned
    host copies (``v[k]``; ``rows`` and ``lat`` stack every layer's table)."""

    def __init__(self, shape: Shape, model: DeepSeekV41Gaudi) -> None:
        T, geo, i32, f32 = shape.T, model.geo, np.int32, np.float32
        self.shape = shape
        self.off: dict[str, int] = {}
        self.spec: dict[str, tuple] = {}
        self.nbytes = 0

        def add(name: str, dtype, *dims: int) -> None:
            self.off[name], self.spec[name] = self.nbytes, (dtype, dims)
            self.nbytes += -(-4 * int(np.prod(dims)) // 256) * 256

        add("tok", i32, T)
        add("meta", i32, 4)
        # the columns a compact prefill head computes (all equal to the row's last column for an ordinary
        # chunk); a prompt-logprob chunk runs the full head instead and does not read this table
        add("head_cols", i32, HEAD_COLS)
        for k in ("cs0", "cs0_inv", "cs1", "cs1_inv"):
            add(k, f32, T, 128)
        add("cs_g2", f32, shape.groups2, 128)
        add("cs_g1", f32, T, 128)
        for o in geo.owners:
            G = shape.groups2 if model.cfg.compress_ratios[o] > 1 else T
            add(f"cmp_store.{o}", i32, G, 8)
        for o in geo.pending_owners:
            add(f"cmp_groups.{o}", i32, shape.groups2, 4)
            add(f"cmp_rows.{o}", i32, T)
        add("slots", i32, shape.win_slots, 8)
        layers = model.n_layers + model.stages  # (DSpark stages: their window pages)
        for layer in range(layers):
            add(f"rows.{layer}", i32, T, 8)
        for layer in range(layers):
            add(f"lat.{layer}", i32, shape.win_slots, shape.win_keys // PAGE_TOKENS)
        # the bounded attention stream's window gather tables: per-column visible key count (field 4 = klen)
        # and each layer's GLOBAL positional window page table (win_pos[pos>>7] = first latent arena row)
        add("wslots", i32, T, 8)
        for layer in range(layers):
            add(f"win_pos.{layer}", i32, model.pages)
        if (
            model.stages and not shape.prefill
        ):  # a draft step's block keys, their slots, the anchors
            add("dsp_bidx", i32, model.block * T)
            add("dsp_lslots", i32, T, 8)
            add("dsp_anchor", i32, 16)
        if model.dense(
            shape
        ):  # the dense compressed attention's slots and each owner's latent pages
            for r in (1, 2):
                add(f"cslots{r}", i32, shape.win_slots, 8)
            for o in geo.owners:
                add(f"cmp_lat.{o}", i32, shape.win_slots, DENSE_KEYS // PAGE_TOKENS)
        if model.cp4_requested:
            # the CP4 round's linear-window store rows and its compressor store rows: one slice's (8, R)
            # table after another. Only when CP4 is asked for, so the ordinary path's tables are
            # byte-identical to what they were.
            add("cp4_rows", i32, 8, 512 * 8)
            # the compressor store's rows: ONE TABLE A RATIO, because a ratio-1 slice stores 512 entries and a
            # ratio-2 slice 256, and the two shapes' lane tables are not the same table
            add("cp4_comp_store1", i32, 8, 512 * 8)
            add("cp4_comp_store2", i32, 8, 512 * 8)
            # (the round's masks/positions are NOT step tables: no CP4 recipe declares `win_mask`,
            # `comp_mask_r{1,2}`, `comp_pos`, `rope_pos` or `comp_gpos_r2` -- see `Cp4.slots`)
        add("ix_visb", i32, T)
        add("ix_visb2", i32, T)
        add("ix_visc", i32, T)
        # the sparse arm's per-batch slot records (relative columns within each query-block batch), flat:
        # batch b, launch j is at record (b*ixc_launches + j)*ix_slots
        add("ixsc.rec", i32, model.ixsc_batches(shape) * model.ixc_launches(shape) * shape.ix_slots, L.IX_SLOT_STRIDE)
        # (T, 2): each query block's first position and the entries its last column sees (the graph tensor is
        # (2, T): lane 0 the position, lane 1 the count). Everything the tiled index chain needs per *group* is
        # derived from this and ix_vis on the device (ds_ix_gslot, ix_gvis, ds_ix_bmax, ix_cmask, ds_ix_merge),
        # so the fill's index work is O(T) rather than groups x T.
        add("blk1", i32, T, 2)
        add("blk2", i32, T, 2)
        for r in (1, 2):
            add(f"ix_vis{r}", i32, T)
            add(f"cmp_blocks{r}", i32, T, model.pages)
            # the bucketed chain's per-TILE slot records (one slot per query block, lane 7: the tile's first
            # index page) and per-tile first keys: ix_tiles_padded tiles so every G-tile recipe binds whole ranges
            # a slot record is L.IX_SLOT_STRIDE = 64 i32 = 256 B, so every record's byte offset is 256-aligned
            add(f"ix{r}.rec", i32, model.ix_rec_stride(shape) * model.ix_tiles_padded(r), L.IX_SLOT_STRIDE)
            # per-tile first key, each tile in its own 256-byte (64 i32) slot so the chain's ix_gb{i} section
            # base (base + 256*t) is 256-aligned for every tile (sections validate at 256).
            add(f"ix{r}.gb", i32, model.ix_tiles_padded(r), 64)
        for layer in model.engram_layers:
            if model.engram == "host":
                add(f"eg.{layer}", f32, T, 256 * J)
            elif model.hashed(shape):  # the older tokens' XORs, as (hi, lo) per lane
                add(f"eg_xh.{layer}", i32, T, 64)
                add(f"eg_xl.{layer}", i32, T, 64)
            else:
                add(f"eg.{layer}", i32, T, J)
        self.layers = layers
        self.v: list[dict[str, np.ndarray]] = []
        # Byte ranges a step's table image must have ZEROS in before the step reads it. There are none.
        #
        # `_fill` writes every byte the device reads: the rope tables and their inverses, the row tables, the
        # Engram embeddings (the threaded host gather), the compressor's slots and latches, the query-block
        # records, the pending groups, and the tokens. The tables it writes only for some steps (`ixsc.rec`
        # for the sparse arm, `eg_xh`/`eg_xl` for a hashing Engram, the DSpark tables) are read only by the
        # steps that write them. The rest of the image is the device's own (`cmp_blocks*`, the index chain's
        # per-group records and bases, `win_pos.*`: `ds_ix_gslot` writes every group of both).
        #
        # This used to be the complement of the wholly-written table families, i.e. most of the image, and
        # `f07d5dc` moved that clear onto the device — as memsets that land AFTER the upload that carries the
        # fill's writes, so every step erased its own `meta`, rope tables, row tables and query-block records
        # and every prompt answered 'cccccccc'. Measured with no zeroing on either side: correct answers at 4k,
        # 16k and 186k, a needle retrieved from a 4189-token prompt and from a 128 640-token one, and correct
        # batched decode — and rates identical to zeroing the ~0.8 MB of conditionally-written tables.
        #
        # `test_the_zero_ranges_are_never_written` pins the invariant any future range must satisfy: no byte
        # of `zero` may be one the fill writes, because the device clear cannot tell them apart.
        #
        # `zero` is the DEVICE-CLEAR list (currently empty) and `host_written` below is the UPLOAD list. They
        # are different questions and neither implies the other: a range can be written by neither (the
        # device writes it itself), which is exactly the case the upload had been ignoring.
        self.zero: list[tuple[int, int]] = []

        # WHICH RANGES OF THE IMAGE THE HOST WRITES — the io program's upload extent. The image is one
        # contiguous pinned host copy, and the upload used to copy ALL of it every step. MEASURED on the
        # checkpoint-free fixture (decode T=1): 195,840 B of image, 37,632 B host-written — 19.2 %; and
        # arithmetically at the shipped capacity (kmax 516,096, pages 4,032): 1,692,672 B and 114,432 B —
        # 6.8 %. Two families have no host writer:
        #
        #   DEVICE-WRITTEN, on every shape: `ix{r}.rec` and `ix{r}.gb`. `ds_ix_gslot` publishes every merge
        #   group's slot records and its first keys on the device; the fill never touches them. That is the
        #   same fact `tests/test_ds41_table_coverage.py`'s `UNTOUCHED_OK` records, which lists all four as
        #   DEVICE-WRITTEN with that kernel named.
        #
        #   STEP-CLASS, decode shapes only: `win_pos.{layer}`. The fill writes it only `if tables.prefill`
        #   (`crates/resin-gaudi/src/ds41/mod.rs`: "Prefill only ... decode keeps the small single-launch
        #   path"), and the only graph that binds it is the prefill tiled attention stream — `_attn_tile_ops`
        #   binds `win_pages`, it is reached `if s.prefill`, and the `out_tile` recipe it launches is built
        #   `if s.prefill` too. So a decode shape neither writes nor reads it, and uploading it ships 43 full
        #   page tables a step for nothing.
        #
        # Everything else stays host-written, INCLUDING the conditionally-written families (`ixsc.rec`,
        # `eg_xh`/`eg_xl`, the DSpark tables, `cmp_lat`, the dense `cslots`). They are read only by the step
        # that writes them, so shipping them is bytes and not a correctness risk — while a wrong EXCLUSION
        # would be a wrong answer. The bias is deliberate and one-directional.
        device_written = ["ix1.rec", "ix2.rec", "ix1.gb", "ix2.gb"]
        if not shape.prefill:
            device_written += [f"win_pos.{layer}" for layer in range(layers)]
        # a table's extent in the image is [its offset, the next table's): `add` rounds every table up to
        # 256 B, so the rounded end IS the next offset and the ranges below tile the image exactly
        order = list(self.spec)
        end_of = {
            name: (self.off[order[i + 1]] if i + 1 < len(order) else self.nbytes)
            for i, name in enumerate(order)
        }
        self.device_written: list[tuple[int, int]] = []
        # The TOKEN-DEPENDENT ranges: the tables ``fill_tokens`` writes -- ``tok`` (when the host gives the
        # step its tokens) and, with the host Engram, every ``eg.{layer}`` (the gathered rows of the step's
        # n-gram hashes). A decode continuation with the host Engram writes these only after the feeding
        # step's samples are read, so the executor uploads the rest of the image first (``upload_pre``), runs
        # the step's head, then uploads these (``upload_eg``) before the first layer that reads them.
        late = ["tok"] + [
            f"eg.{layer}"
            for layer in model.engram_layers
            if model.engram == "host" and f"eg.{layer}" in self.off
        ]
        self.late: list[tuple[int, int]] = [
            (self.off[name], end_of[name])
            for name in sorted(late, key=lambda n: self.off[n])
        ]
        for name in sorted(device_written, key=lambda n: self.off.get(n, self.nbytes)):
            if name not in self.off:
                continue
            lo, hi = self.off[name], end_of[name]
            if self.device_written and lo <= self.device_written[-1][1]:
                prev = self.device_written[-1]
                self.device_written[-1] = (prev[0], max(hi, prev[1]))
            else:
                self.device_written.append((lo, hi))
        self.host_written: list[tuple[int, int]] = []
        at = 0
        for lo, hi in self.device_written:
            if lo > at:
                self.host_written.append((at, lo))
            at = max(at, hi)
        if at < self.nbytes:
            self.host_written.append((at, self.nbytes))
        # the upload before the step's tokens are known: `host_written` less the token-dependent ranges
        self.host_written_pre = subtract(self.host_written, self.late)

    def bind(self, host: np.ndarray) -> None:
        """Add views of every table in ``host`` (a host copy, at least ``nbytes``)."""
        v: dict[str, np.ndarray] = {}
        self.v.append(v)
        for name, (dtype, dims) in self.spec.items():
            a = self.off[name]
            v[name] = host[a : a + 4 * int(np.prod(dims))].view(dtype).reshape(dims)
        for kind in ("rows", "lat"):
            first, (_, dims) = self.off[f"{kind}.0"], self.spec[f"{kind}.0"]
            stride = (
                (self.off[f"{kind}.1"] - first) // 4
                if self.layers > 1
                else int(np.prod(dims))
            )
            block = (
                host[first : first + 4 * stride * self.layers]
                .view(np.int32)
                .reshape(self.layers, stride)
            )
            v[kind] = block[:, : int(np.prod(dims))].reshape(self.layers, *dims)


class _IxMergeOp(_Op):
    """A merge launch, preceded by the copies that place the group's own scores at their rows of the merge buffer.

    The score launches write a (rows, T) tile, whose column stride is ``rows``; the merge buffer's is
    ``run + rows`` and its rows 0 .. run - 1 are the running candidates. So the tile goes in per column, at rows
    run .. (rows 0 .. for the first group): T copies of ``rows`` floats, one batched copy on the launch stream,
    ordered before the merge without a submission of its own."""

    __slots__ = ("copy",)

    def __init__(self, recipe, names, copy) -> None:
        super().__init__(recipe, names)
        self.copy = tuple(np.asarray(a, np.uint64) for a in copy)


class _Program:
    """Every launch of one step shape, bound once."""

    def __init__(self) -> None:
        self.embed: _Op | None = None
        # the embed graph that splices an image span in, launched instead of `embed` when the
        # step's register says its prompt has one; None on a model without media support
        self.embed_img: _Op | None = None
        # the tiled index chain's group tables, one launch per ratio, run once per step before the layers
        self.ixg: list[_Op] = []
        self.layers: list[dict] = []
        self.head: _Op | None = None
        self.head_sel: _Op | None = None
        self.inject: _Op | None = None


class DeepSeekV41Gaudi:
    def __init__(
        self,
        device: Device,
        checkpoint: str | Path,
        cfg: DeepSeekV41Config,
        *,
        capacity: int | Callable[[int], int],
        max_seq_len: int,
        rank: int = 0,
        nranks: int = 1,
        layers: int | None = None,
        recipes: RecipeCache | None = None,
        engram: str = "card",
        media: bool = False,
        max_batch_size: int = 1,
        engram_prewarm: bool = True,
        gather: bool = True,
        weights: dict[str, int] | None = None,
        barrier: Callable[[], None] | None = None,
        log: Callable[[str], None] = info,
        dspark: bool = False,
        defer_cache: bool = False,
    ) -> None:
        """``defer_cache``: stop after the weights and the buffers; :meth:`attach` then makes the cache arena,
        the step tables and the recipes, which depend on its capacity."""
        if engram not in ("card", "host"):
            raise ValueError(f"engram {engram!r}: 'card' or 'host'")
        self.device, self.cfg, self.log = device, cfg, log
        self.rank, self.nranks = rank, nranks
        self.n_layers = cfg.num_hidden_layers if layers is None else layers
        self.engram = engram
        # whether this model builds the image-splicing embed graph and accepts a span. A model
        # without it has no `embed_img` program and the executor refuses plan.media.
        self.media = media
        self.max_batch_size = max_batch_size
        self.engram_prewarm = engram_prewarm
        self.checkpoint = Path(checkpoint)
        self.sl = RankSlices.of(cfg, rank, nranks)
        # DSpark: its stages after the full backbone, drafting blocks of ``block`` tokens
        self.stages = (
            cfg.num_nextn_predict_layers
            if dspark
            and cfg.dspark_block_size
            and self.n_layers == cfg.num_hidden_layers
            else 0
        )
        self.block = cfg.dspark_block_size
        self.geo = CacheGeometry.from_config(
            cfg, layers=self.n_layers, max_write=_cp4_write(self.nranks), draft_layers=self.stages
        )
        # narrow decode steps all-gather the ranks' partials and sum them in the next graph
        # DIAGNOSTIC: RESIN_DS41_NO_ROUTED_DEBUG=1 zeroes the router's scaling factor, so every route weight is zero
        # and the routed experts contribute nothing. It is SYMMETRIC -- `rg_moe_route_ssp_f32` takes
        # `route_scale` as a parameter on both arms -- so it disables the routed term identically on the
        # ordinary path and on a CP4 round while leaving the shared expert, the window attention and the
        # combine's arithmetic untouched. It is a probe, never a serving configuration.
        #
        # UNSET IT MUST NOT TOUCH `route_scale` AT ALL: `Dims.of` already carries the checkpoint's
        # `routed_scaling_factor`, and passing `None` through `replace` put `None` into
        # `struct.pack("iif", K, E, d.route_scale)` and made every boot raise `struct.error`.
        self.d = replace(
            L.Dims.of(cfg, nranks, self.sl.vocab.stop - self.sl.vocab.start),
            gather_tokens=GATHER_T if nranks > 1 and gather else 0,
            **({"route_scale": 0.0} if os.environ.get("RESIN_DS41_NO_ROUTED_DEBUG") else {}),
        )
        self.d_draft = replace(
            self.d,
            experts=cfg.dspark_n_routed_experts,
            top=cfg.dspark_num_experts_per_tok,
        )
        self.max_seq_len = max_seq_len
        self.cp4 = None
        self.cp4_tp = CP4_TP
        self.cp4_arena = 0
        self.cp4_bytes = 0
        # RESIN_DS41_CP4_DEBUG: the ordinary prefill's per-layer capture (two buffers, or None). The residual
        # stream is a two-buffer ping-pong, so a post-step dump reads the LAST layer's numbers forty times; the
        # capture copies each layer's column out inside the step instead, which is the series the CP4 round
        # captures at its owner column. None unless the flag is set: with it unset the step program gains no
        # call and no buffer (see ``_pf_capture``).
        self._pfcap = None
        # RESIN_DS41_CP4_DEBUG: the CP4 round's per-layer capture (and the graph-side debug outputs). Read here
        # because the CP4 GRAPHS are built before the arena (and its buffers) exist.
        self._cp4_capture = os.environ.get("RESIN_DS41_CP4_DEBUG") not in (None, "", "0")
        # the dynamic (register) bindings collected while a CP4 round program is built (model._cp4_program)
        self._cp4_dyn: list | None = None
        self.ledger = None
        self.recipes = recipes or RecipeCache(device)
        self.src = reader(checkpoint)
        self.engram_layers = tuple(e for e in cfg.engram_layer_ids if e < self.n_layers)
        self.freqs = {r: layer_frequencies(cfg, r) for r in (0, 1)}
        # index score rows: every compressed entry a ratio-1 owner can hold, in whole 4096-key groups
        self.kmax = -(-(max_seq_len + TMAX) // 4096) * 4096
        # every position's rotation table (cs_table), read by prefill steps
        self._cs_all = {
            r: cs_table(np.arange(self.kmax), self.freqs[r]) for r in (0, 1)
        }
        self.pages = self.kmax // PAGE_TOKENS  # latent pages per column (ratio 1)
        # candidate blocks: block maxima rows (whole 4096-row groups), and the entries of a column's blocks
        self.kb = -(-self.kmax // 8 // 4096) * 4096
        self.kc = (
            cfg.candidate_topk_blocks * 8 if cfg.candidate_source_layer >= 0 else 0
        )
        self._hash = None
        self._allocs: list[int] = []
        # the allocations that hold CONSTANTS (uploaded once at attach and never rewritten): the
        # diagnostic poison below must not touch them, and nothing else needs the distinction
        self._constants: set[int] = set()
        self.loader: WeightLoader | None = None  # None: ``weights`` given
        t0 = time.time()
        self.w = weights if weights is not None else self._load(barrier)
        log(f"ds41 rank {rank}/{nranks}: weights in {time.time() - t0:.0f} s")
        self.eg_vocab = 0
        self.eg_host = {}  # host-Engram: layer -> (weight (rows,256) u8, scale (rows,8) u8) mmap views
        self._eg_host_maps = []  # holds the mappings + views alive for the model's lifetime
        if self.engram_layers and engram == "card":
            self._hash_tables()
            for layer in (
                self.engram_layers
            ):  # this rank's rows of wkv: offsets into the whole weight
                key = f"l{layer}.eg_wkv"
                if key in self.w and f"{key}_r" not in self.w:
                    rows = self.eg_rows_r
                    self.w[f"{key}_r"] = self.w[key] + rank * rows * 6144
                    self.w[f"{key}_r.s"] = self.w[f"{key}.s"] + 4 * rank * rows
        if self.engram_layers and engram == "host":
            self._load_host_tables()
        self._buffers()
        self.capacity: int | None = None
        if not defer_cache:
            self.attach(capacity)

    def attach(
        self,
        capacity: int | Callable[[int], int],
        *,
        slab_rows: int | None = None,
        arena: int | None = None,
    ) -> None:
        """The cache arena of ``capacity`` slabs (a callable gets the free card memory less the workspace
        reserve), its pending state, the step tables and the recipes: every part that depends on the capacity.
        ``slab_rows``: slabs of that many rows (another model's slab size), each with as many blocks as fit.
        ``arena``: the address of a cleared arena of ``capacity`` such slabs plus the null slab, which other
        models of the card share (the caller allocates and frees it); else the model allocates its own."""
        if self.capacity is not None:
            raise RuntimeError("the cache arena is attached already")
        if slab_rows is not None:
            self.geo = self.geo.with_slab_rows(slab_rows)
        device, log = self.device, self.log
        free = device.memory_info()[0]
        # the ledger exists before anything is compiled, so its four points record in the order they happen
        self.ledger = C4.Ledger()
        self.ledger.record(C4.Reading("attach", free))
        if callable(capacity):
            capacity = capacity(free - self.workspace_reserve)
        self.capacity = capacity
        self.arena_blocks = self.geo.arena_blocks(capacity)
        # the pending state's size and rows are graph shapes too; only its memory is allocated below
        state = self.geo.state_bytes(capacity)
        self.state_rows = state // (4 * STATE_FLOATS)
        # The arena's block count is a graph shape, so the capacity is fixed here -- but the arena itself is
        # allocated *after* the recipes compile. A recipe's workspace is ONE allocation per context, grown by
        # freeing the old one first (``runtime.cpp``:410-417), and on a cold recipe cache those compiles need
        # room: with the arena already resident one has nowhere to put its workspace and dies with
        # ``synDeviceMalloc ... status=26``. Compiling first gives every compile the card's free memory, and
        # the arena is then sized from what is actually left. (This comment used to justify the reserve floor
        # with "a recipe compiles with its own workspace on the card (the largest is 6.6 GiB)". Measured: the
        # grown workspace is 4.1 GiB after all 612 LM recipes compile, and the tower is not compiled at boot at
        # all -- so that sentence was wrong twice over. See ``workspace_reserve`` for the slot's real shape.)
        self.tables = {s: _Tables(s, self) for s in self.shapes}
        size = max(t.nbytes for t in self.tables.values())
        self.table = self._malloc(size)
        self._layer_rows = np.array(
            [self.geo.layer_offset(k) for k in range(self.n_layers + self.stages)],
            np.int64,
        )
        # the native executor (deepseek_v41.native) fills every step's tables and runs its programs
        self._native = self._native_fill()
        self._glue = device.glue
        if self._glue is None:
            raise RuntimeError(
                "DeepSeek-V4.1 steps run in the native executor: it needs the runtime library's glue (Device.glue)"
            )
        self._native_programs: dict[Shape, object] = {}
        self._programs: dict[Shape, _Program] = {}
        self._draft_programs: dict[Shape, dict] = {}
        self._draft_natives: dict[Shape, object] = {}  # the draft programs as native programs (_draft_native)
        self._sample_ops: dict[tuple, _Op] = {}
        # device event slots: the sampler's staging copies, and the pinned tables' uploads
        self._stage_event, self._host_event = device.event_slots(2), device.event_slots(2)
        self._compile()
        if self.cp4_requested:
            # the CP4 family compiles BEFORE the arena is allocated, like the ordinary recipes: a compile
            # grows the one workspace slot and needs the card's free memory to do it
            self._cp4_compile()
        # the arena and its pending state, from the memory the compiles left
        arena_bytes = self.arena_blocks * 1024 * 512
        left = device.memory_info()[0]
        if arena is None and left < arena_bytes + state:
            raise RuntimeError(
                f"ds41: the cache arena of {capacity} slabs needs {arena_bytes / 2**30:.1f} GiB and its "
                f"state {state / 2**30:.1f} GiB, but {left / 2**30:.1f} GiB is left after the recipes "
                f"compiled ({free / 2**30:.1f} GiB free at attach): lower the cache or warm the recipe cache"
            )
        if arena is None:
            self.arena = self._malloc(arena_bytes)
            device.memset32(self.arena, 0, self.arena_blocks * 1024 * 128)
        else:
            self.arena = arena
        self.state = self._malloc(state)
        device.memset32(self.state, 0, state // 4)
        log(
            f"ds41: cache {capacity} slabs, {self.arena_blocks / 1024 * 0.5:.1f} GiB per card "
            f"({free / 2**30:.1f} GiB free at attach, {left / 2**30:.1f} GiB after the recipes compiled)"
        )
        # the second point: what the ordinary recipes left (their compile is what consumes the difference --
        # the grown workspace slot plus the step tables)
        self.ledger.record(
            C4.Reading(
                "recipes",
                left,
                workspace=max(0, free - left),
                arena=arena_bytes,
                state=state,
            )
        )
        log(self.ledger.lines()[-1])
        if self.cp4_requested:
            self._cp4_attach(left_after_arena=device.memory_info()[0])

    # ------------------------------------------------------------------ CP4 prefill
    @property
    def cp4_requested(self) -> bool:
        """Whether this process runs the CP4 prefill: the DEFAULT on four ranks, off under the debug switch."""
        return _cp4_enabled(getattr(self, "nranks", 0))

    @property
    def cp4_round_tps(self) -> tuple[int, ...]:
        """The round geometries this process built: `CP4_ROUND_TPS` (512 and 1024 at the shipped width).

        ONE SOURCE for the runner, the gate scripts and `cp4_round`: `C4.round_tps(model)` reads this, so the
        route a diagnostic reports is the route the runner takes.
        """
        return CP4_ROUND_TPS

    def cp4_round(self, prompt_tokens: int, start_pos: int = 0) -> C4.Round | None:
        """The CP4 round this prefill takes, or None when the ordinary full-layer path serves it.

        The policy threshold ``CP4_MIN_TOKENS`` decides: a prompt of at least that many tokens is CP4's, and a
        shorter prompt keeps the ordinary path -- which is what keeps the Engine from planning a row wider
        than either path can carry. The round's GEOMETRY is `C4.route_tp`'s: the smallest round that holds the
        row, so a 2,048-token prompt is one unpadded `tp = 512` round.
        """
        if not C4.selected(self.cp4_requested, self.cp4_tp, prompt_tokens, self.nranks, TMAX):
            return None
        tp = C4.route_tp(prompt_tokens - start_pos, self.cp4_round_tps, self.nranks)
        return C4.plan_round(tp, start_pos, prompt_tokens, self.nranks)

    def _cp4_attach(self, *, left_after_arena: int) -> None:
        """Replicate the unsharded attention and shared-expert weights onto every rank, gate the gather
        byte-for-byte, and admit CP4 by name if the card cannot hold it.

        The TP4 copies stay where they are: decode runs on them, so this is additive persistent memory (the
        reference keeps a separate prefill-only arena for the same reason). Nothing is dequantized,
        requantized or repacked -- each gather moves a shard the load already produced.
        """
        device, cfg = self.device, self.cfg
        if self.nranks != C4.RANKS:
            raise RuntimeError(
                f"the CP4 prefill is a {C4.RANKS}-rank design: this process has {self.nranks} ranks"
            )
        if self.cp4_tp not in C4.TP_CHOICES:
            raise RuntimeError(
                f"the CP4 round's tokens per rank is {self.cp4_tp}, not one of {C4.TP_CHOICES}"
            )
        want = C4.admission(
            free=left_after_arena,
            # NO RECLAIM CREDIT HERE. `left_after_arena` is `memory_info()` read at THIS point, i.e. AFTER the
            # KV pool, the state and the ordinary recipes' workspace are allocated -- so the bounded index slab
            # and the compact head, which are allocations rather than KV, are already reflected in it. Passing
            # `C4.reclaimed(...)` on top double-counted 4.6469 GiB: the true 8.35 GiB of headroom was presented
            # as 12.99 GiB, so media-on (9.40 needed) and TP=4096 text (8.87 needed) were ADMITTED by the guard
            # and would then have failed at allocation instead of being refused by name. `reclaimed` stays a
            # term of the HYPOTHETICAL planning arithmetic (tests plan from the old pre-reclaim 3.70 baseline).
            reclaimed=0,
            cfg=cfg,
            layers=self.n_layers,
            tp=self.cp4_tp,
            workspace=self._ledger_field("recipes", "workspace"),
            vision_grid=self.vision_grid_reserve() if self.media else 0,
            # THE TERM THAT SCALES WITH `kmax`, and it was missing: 0.7480 GiB at the 512k geometry, larger
            # than any ledger term except the weights. Derived from the same helper the allocation uses, so a
            # buffer that exists is a buffer that is counted.
            pool=C4.comp_pool_bytes(self.kmax, len(self.geo.owners)),
        )
        if not want.fits:
            # refuse BY NAME rather than OOM: the KV pool, the context and the batch are not reduced
            raise RuntimeError(want.refusal())
        _evidence(f"ds41 CP4 rank {self.rank}: {want.line()}")
        self.cp4_bytes = want.weights + want.activations + want.slice_state
        try:
            self.cp4_arena = self._malloc(want.weights)
        except Exception as error:  # the allocator can refuse a contiguous block the free count promised
            raise RuntimeError(
                want.refusal()
                + f" The allocator refused the arena itself ({want.weights / 2**30:.2f} GiB): {error}"
            ) from error
        self.cp4 = C4.Cp4(
            tp=self.cp4_tp,
            arena=self.cp4_arena,
            layers=self.n_layers,
            bytes=want.weights,
            bindings=C4.layer_layout(cfg, 0, self.nranks),
        )
        self.cp4.compiles_at_start = getattr(self, "_cp4_compiles_at_start", 0)
        self._cp4_buffers()
        self._cp4_replicate()
        self.ledger.record(
            C4.Reading(
                "cp4 weights",
                device.memory_info()[0],
                workspace=self._ledger_field("recipes", "workspace"),
                arena=self._ledger_field("recipes", "arena"),
                state=self._ledger_field("recipes", "state"),
                cp4=want.weights,
            )
        )
        for line in self.ledger.lines():
            _evidence(f"ds41 CP4 rank {self.rank}: ledger {line}")
        self._cp4_warm_template()

    def _cp4_replicate(self) -> None:
        """Issue the replication gathers and, unless it is switched off, verify every shard byte-for-byte.

        A gather's destination is ``arena + layer * layer_bytes + slot.dst``; ``hcclAllGather`` writes rank
        ``r``'s ``count`` values at ``dst + r * count``, so each of the four blocks holds one rank's shard and
        the graph reads them as the unsharded tensor. The count is in f32 elements (a quarter of the bytes):
        an all-gather is a concatenation with no arithmetic, so the bytes move unchanged whatever the
        declared element type, and every shard here is a multiple of four bytes.
        """
        device = self.device
        lay = self.cp4.bindings
        bad: list[str] = []
        for layer in range(self.n_layers):
            base = self.cp4_arena + layer * lay.layer_bytes
            for slot in C4.arena_slots(self.cfg, layer, self.nranks):
                if not slot.gather:
                    continue  # uploaded directly below (`sh_w2`)
                source = self.w.get(slot.src)
                if source is None:
                    raise RuntimeError(f"CP4 replication: layer {layer} has no {slot.src}")
                device.allgather(
                    source + slot.src_off, base + slot.dst, slot.shard_bytes // 4
                )
                if not CP4_VERIFY:
                    continue
                got = device.d2h(
                    base + slot.dst + self.rank * slot.shard_bytes,
                    (slot.shard_bytes,),
                    np.uint8,
                )
                want = device.d2h(source + slot.src_off, (slot.shard_bytes,), np.uint8)
                if got.tobytes() != want.tobytes():
                    first = next(
                        i for i in range(slot.shard_bytes) if got[i] != want[i]
                    )
                    bad.append(
                        f"L{layer} {slot.name}: {slot.shard_bytes} B differ at byte {first} "
                        f"({int(got[first])} vs {int(want[first])})"
                    )
        # THE UNGATHERED TENSORS: `sh_w2` cannot be replicated by all-gathering the TP4 shards (see
        # `cp4.arena_slots`), so every rank quantizes the UNSHARDED weight itself and uploads it. 11.8 MB and
        # 20 KB a layer, once, at attach.
        if C4.NEEDS_DIRECT_UPLOAD:
            from resin_models_gaudi.deepseek_v41 import weights as _W

            for layer in range(self.n_layers):
                name = f"layers.{layer}.ffn.shared_experts.w2"
                m = _W._mx8(
                    self.src, name,
                    cols=slice(0, self.cfg.moe_intermediate_size),
                    full_row_scale=True,
                )
                order = _W.even_odd_rows(self.cfg.hidden_size)
                payload = np.ascontiguousarray(m.bytes[order])
                scales = np.ascontiguousarray(m.row_scales[order])
                base = self.cp4_arena + layer * lay.layer_bytes
                device.h2d(base + lay.offsets["sh_w2"], payload)
                device.h2d(base + lay.offsets["sh_w2.s"], scales)
                if CP4_VERIFY:
                    got = device.d2h(base + lay.offsets["sh_w2"], (payload.nbytes,), np.uint8)
                    if got.tobytes() != payload.tobytes():
                        bad.append(f"L{layer} sh_w2: upload is not byte-for-byte")
                    got_s = device.d2h(base + lay.offsets["sh_w2.s"], (scales.nbytes,), np.uint8)
                    if got_s.tobytes() != scales.tobytes():
                        bad.append(f"L{layer} sh_w2.s: upload is not byte-for-byte")
        if bad:
            _evidence(
                f"ds41 CP4 rank {self.rank}: GATE FAIL " + "; ".join(bad[:8])
                + (f" (+{len(bad) - 8} more)" if len(bad) > 8 else "")
            )
            raise RuntimeError(
                "CP4 replication is not byte-for-byte: " + "; ".join(bad[:8])
                + (f" (+{len(bad) - 8} more)" if len(bad) > 8 else "")
            )
        if CP4_VERIFY:
            _evidence(
                f"ds41 CP4 rank {self.rank}: GATE PASS {self.n_layers} layers replicated byte-for-byte, "
                f"{self.cp4_bytes / 2**30:.2f} GiB per card, "
                f"arena {self.cp4.bindings.layer_bytes * self.n_layers / 2**30:.4f} GiB"
            )

    def _cp4_dims(self):
        """The three ``Dims`` the CP4 graphs are built with: the full 64 heads, the full shared width, and the
        routed experts' TP4 shard. A sub-layer's arithmetic does not depend on how many ranks hold its
        weights, only on how wide the tensors are -- so these are the same builders with a different width."""
        cfg = self.cfg
        # `gather_tokens=0`: the round does NOT shard the residual, so a sub-layer's partial is COMPLETE on
        # every rank and `p` is (H, T), not (H, T, ranks). Left at the TP4 value the mhc post summed FOUR
        # phantom rank partials -- reading 3/4 of the band past each slice's own -- which made the residual
        # ~4x too large (measured: |x1| 526 at layer 0 against the ordinary path's 11.3) and, before the
        # combine's f32->bf16 cast, fed it non-finite garbage. The head already took this arm
        # (`cp4/head`'s own `gather_tokens=0`); the attention and the route need it too.
        attn = replace(
            self.d,
            heads=cfg.num_attention_heads,
            groups=cfg.o_groups,
            gather_tokens=0,
        )
        shared = replace(
            attn, expert=cfg.n_shared_experts * cfg.moe_intermediate_size
        )
        return attn, shared, self.d

    def _cp4_buffers(self) -> None:
        """The round's activation, seam and global-MoE buffers (``cp4.ACTIVATIONS``), by name.

        SIZED FOR THE WIDEST GEOMETRY (``self.cp4_tp``, 1,024 tokens a rank): a short round (``tp = 512``, one
        slice a rank) binds the first half of every one of these buffers, which is what lets one allocation
        serve both round widths. Only the per-geometry constants whose VALUE depends on the round's token
        count are separate allocations (``_cp4_moe_meta``).
        """
        cfg, tp = self.cfg, self.cp4_tp
        H, D, hc = cfg.hidden_size, cfg.head_dim, cfg.hc_mult
        heads = cfg.num_attention_heads
        G = self.nranks * tp
        b = self.cp4.buf
        self._cp4_buf_sizes: dict[int, int] = {}

        def buf(n: int) -> int:
            address = self._malloc(max(256, -(-n // 256) * 256))
            self._cp4_buf_sizes[address] = max(256, -(-n // 256) * 256)
            return address

        for k in range(3):
            b[f"x{k}"] = buf(4 * tp * hc * H)
        # TWO coefficient buffers a slice: a sub-layer reads one and writes the other, so the attention always
        # reads pre_mix1 and writes pre_mix0 and the route the other way round (the embed seeds pre_mix1).
        # A coefficient table is (T, 24) -- 24 LANES, not `hc_mult` streams: the pre-mix, the post and the comb
        # matrix share those 24 lanes (the ordinary path's cbuf is 4*24*T for the same reason).
        for k in range(2):
            b[f"pre_mix{k}"] = buf(4 * COEF_LANES * tp)
        for name in ("attn_hc_pre", "attn_hc_post", "attn_hc_comb"):
            b[name] = buf(4 * COEF_LANES * tp)
        for k in range(2):
            b[f"p_attn{k}"] = buf(4 * H * tp)
            b[f"p_ffn{k}"] = buf(4 * H * tp)
        # layer 0's incoming partial is zero, and the window-tail launch's side outputs are scratch: the tail
        # exists to store the last slice's keys before the gather, not to produce a partial
        b["p_zero"] = buf(4 * H * tp)
        # RESIN_DS41_CP4_DEBUG: the owner column of x0 and x1 after every layer, so the first layer whose
        # X_out is not written at the owner's column names itself. Nothing is captured without the flag.
        if self._cp4_capture:
            # the OWNER'S COLUMN of each tensor, a layer: Wright's (features, tokens) tensors are token-major
            # (dim0 is the contiguous one), so a token's features are one contiguous run.
            column = 4 * 4 * H * self.n_layers
            b["cap_x0"] = buf(column)
            b["cap_x1"] = buf(column)
            # the two partials the chain feeds forward: a residual that does not move is a partial that is
            # zero, and this names which one
            b["cap_pa"] = buf(4 * H * self.n_layers)
            b["cap_pf"] = buf(4 * H * self.n_layers)
            # the attention's own output, and slice 0's partial for comparison in the same boot
            b["cap_o"] = buf(4 * H * self.n_layers)
            b["cap_p0"] = buf(4 * H * self.n_layers)
            # the softmax's max and sum, one slice's block: the instrument that splits "no visible keys" from
            # "the output stage is dead"
            # mx/ls are (M, S) with M = heads * query_block = 4096 and S = 8 slots
            b["cap_ls"] = buf(4 * cfg.num_attention_heads * (C4.R // C4.WIN_STAGE_SLOTS) * C4.WIN_STAGE_SLOTS)
            b["cap_mx"] = buf(4 * cfg.num_attention_heads * (C4.R // C4.WIN_STAGE_SLOTS) * C4.WIN_STAGE_SLOTS)
            b["cap_k"] = buf(4 * 128 * 512 * self.n_layers)  # the staging's first page, a layer
            # the collapse's downstream: the query projection (bf16) and the token quantization (fp8) are both
            # computed from the collapse's h8, so if all of them are zero the collapse is where it starts
            # the slot graph's raw attention output (its `o`), the fused path's `o1` counterpart: one slice,
            # (D, heads * R) with D contiguous
            b["cap_slot_o"] = buf(4 * cfg.num_attention_heads * cfg.head_dim * C4.R)
            # THE RAW ATTENTION OUTPUT `o` AT THE OWNER'S COLUMN, PER LAYER: `cap_slot_o` is one slot that
            # every window layer's graph overwrites, so a post-step read of it is the LAST window layer's `o`
            # -- the same trap as `win_dbg_mx`. `o` is (head_dim, heads * R) with a column's `head_dim` values
            # contiguous, and it is the last quantity the two arms compute identically (it precedes wo_a,
            # which IS sharded on the ordinary arm), so this is where "the output stage" stops being a guess.
            b["cap_o_l"] = buf(4 * cfg.head_dim * self.n_layers)
            # group 0's wo_a product, (o_lora, R) f32, and its owner column a layer
            b["cap_ola0_full"] = buf(4 * cfg.o_lora_rank * C4.R)
            b["cap_ola0_l"] = buf(4 * cfg.o_lora_rank * self.n_layers)
            # the whole concatenation (o_lora * o_groups, R) f32 and its owner column a layer
            b["cap_cat_full"] = buf(4 * cfg.o_lora_rank * cfg.o_groups * C4.R)
            b["cap_cat_l"] = buf(4 * cfg.o_lora_rank * cfg.o_groups * self.n_layers)
            # the fp8 activation the wo_b GEMM consumes, (Kp, R), and its per-token scale; the owner column a
            # layer (Kp bytes) so the host can run the very product the card ran
            _kp = -(-(cfg.o_lora_rank * cfg.o_groups) // 256) * 256
            b["cap_q8_full"] = buf(_kp * C4.R)
            b["cap_q8_l"] = buf(_kp * self.n_layers)
            b["cap_qs_l"] = buf(4 * C4.R * self.n_layers)
            # THE COMBINE'S THREE TERMS at this rank's own capture column (slice 1, row 511 = global
            # r*1024 + 1023), per layer: `moe_recv`, `sh` and `sh_s` are ONE buffer each, overwritten by every
            # layer, so a post-round read of them is the last layer's -- the trap that has cost this session
            # more than any other.
            b["cap_moe_l"] = buf(4 * cfg.hidden_size * self.n_layers)
            # `sh` is BF16: two bytes a value, so its per-layer slot is 2 * hidden bytes and the reader must
            # widen it. The first version of this probe used the f32 stride (4 * H) on a bf16 buffer and read
            # a shifted window of the NEXT slice's product -- which is why |sh| came out 63.0048 at every layer
            # and in every boot.
            b["cap_sh_l"] = buf(8 * cfg.hidden_size * self.n_layers)
            b["cap_shs_l"] = buf(16 * self.n_layers)
            b["cap_hq"] = buf((cfg.moe_intermediate_size // self.nranks) * (73728))
            # the slot softmax's per-layer statistics at the owner's column: `heads` f32 a layer
            b["cap_mx_l"] = buf(4 * cfg.num_attention_heads * self.n_layers)
            b["cap_ls_l"] = buf(4 * cfg.num_attention_heads * self.n_layers)
            # the staging page the owner's window lives in, a layer: 129 rows of 512 bytes
            b["cap_p4_l"] = buf(129 * 512 * self.n_layers)
            b["cap_p3_l"] = buf(129 * 512 * self.n_layers)
            b["cap_q"] = buf(2 * cfg.num_attention_heads * cfg.head_dim * self.n_layers)
            # the window graph's own q, (head_dim, heads * R) bf16 = 33.5 MB: the per-layer `cap_q` copy
            # reads the owner's column out of it, because `q_all` is written by the COMPRESSED graph only
            b["cap_q_full"] = buf(2 * cfg.head_dim * cfg.num_attention_heads * C4.R)
            b["cap_xq"] = buf(cfg.hidden_size * self.n_layers)
            # the discriminator: x0 and the coefficient table IMMEDIATELY after the embed launch, at the
            # OWNER's column (the column the ordinary arm's capture reads, so the two embeds compare)
            b["cap_emb_x"] = buf(4 * 4 * H)
            b["cap_emb0"] = buf(4 * 4 * H)  # the embed's output at column 0 of slice 0
            b["cap_c0"] = buf(4 * 4 * H)  # layer 0's attention output at the same column
            # THE COLUMN-0 PROBES, a layer: the two residuals at the first column of each slice (the columns
            # that go non-finite) and the combine's output at the same two columns, so the first layer AND the
            # first sub-layer that produces a NaN at a known column name themselves
            # ONE SLOT A LAYER (a shared slot printed the last layer's numbers 40 times)
            for _n in ("cap_x0c0", "cap_x1c0", "cap_pac0", "cap_pfc0"):
                b[_n] = buf(4 * 4 * H * self.n_layers)
            # THE COEFFICIENT TABLES, PER LAYER, the owner's slice: a (T, 24) table is lane-major so one token's
            # 24 lanes cannot be copied out, and the table is the ONE quantity neither arm has ever compared --
            # the seam bug that cost a session was a coefficient binding, and every post-mix in the round reads
            # one. A whole slice's table a layer (24 * R floats) is 49 KiB, so both ping-pong buffers are 4 MB
            # over 40 layers and the dump can index any lane of any column.
            b["cap_c0_l"] = buf(4 * COEF_LANES * C4.R * self.n_layers)
            b["cap_c1_l"] = buf(4 * COEF_LANES * C4.R * self.n_layers)
        # the window-tail launch's side outputs, sized as the graph declares them: X_out is (4H, T) f32 and
        # p_out (H, T) f32 at T = R, c_out (T, 24) -- not one column. A short buffer here overruns its
        # neighbour and Synapse refuses the launch as two overlapping sections (status 30).
        b["tail_x"] = buf(4 * hc * H * C4.R)
        b["tail_c"] = buf(4 * COEF_LANES * C4.R)
        b["tail_p"] = buf(4 * H * C4.R)
        self.device.memset32(b["p_zero"], 0, H * tp)
        b["rt"] = buf(4 * 64 * tp)
        b["q_all"] = buf(2 * tp * heads * D)
        b["o_out"] = buf(4 * tp * heads * D)
        b["win_src"] = buf(C4.RANKS * C4.SEAM_ROWS * C4.KV_ROW_BYTES)
        # the graph declares the staging as WHOLE arena blocks (512 x 1024 rows u8), so the buffer is one block
        # even though the linear window uses 645 of its 1024 rows
        b["win_lin"] = buf(C4.ARENA_BLOCK_ROWS * C4.KV_ROW_BYTES)
        # the window seam sends the last two pages of the staging buffer
        b["win_tail_send"] = b["win_lin"] + (C4.WIN_STAGE_PAGES - C4.SEAM_PAGES) * 129 * C4.KV_ROW_BYTES
        # the replicated compressed/index owner pools: the whole context, at ratio 1 and 2, per KV source
        rows = self.kmax
        # the replicated owner pool: the arena's history-block interleaving (PAIR_ROWS a 128-entry page). The
        # size comes from `C4.comp_pool_bytes`, which the admission ledger ALSO calls -- one source of truth,
        # because this buffer was allocated but not counted for as long as the two were computed separately.
        _pool_rows = (rows // 128 + 2) * C4.PAIR_ROWS
        b["comp_pool_blocks"] = -(-_pool_rows // C4.ARENA_BLOCK_ROWS)
        # ONE POOL A KV OWNER, exactly as the reference keeps `global_comp_kv_hbm_[0..3]`. A single pool is
        # only correct inside ONE round (each layer's attention runs before the next layer's seam overwrites
        # the same rows); a continuation round needs every owner's history for the earlier positions, and
        # L8/L14/L20 would otherwise overwrite L2's.
        b["comp_pool_bytes"] = b["comp_pool_blocks"] * C4.ARENA_BLOCK_ROWS * C4.KV_ROW_BYTES
        b["comp_pool"] = buf(b["comp_pool_bytes"] * len(self.geo.owners))
        # ZERO the pool once: a page the round has not written holds allocator garbage, and an e8m0 scale byte
        # of 255 decodes to NaN -- so an un-written page poisons every column that lists it. Zeroed, such a
        # page reads as zeros (the manual's "never substitute a value" applies to real scales, not to memory a
        # gather has not reached).
        self.device.memset32(
            b["comp_pool"], 0, b["comp_pool_bytes"] * len(self.geo.owners) // 4
        )
        # the send staging: the arena's own page layout, so the store writes what the gather moves
        stage_rows = C4.comp_seam(C4.Round(tp, 0, 4 * tp, self.nranks), 2, 1).stage_rows(tp)
        b["comp_stage_rows"] = stage_rows
        b["comp_stage_blocks"] = -(-stage_rows // C4.ARENA_BLOCK_ROWS)
        b["comp_stage"] = buf(
            C4.ARENA_BLOCK_ROWS * b["comp_stage_blocks"] * C4.KV_ROW_BYTES
        )
        b["comp_state"] = self.state
        b["comp_send"] = buf(tp * C4.KV_ROW_BYTES)
        b["idxk_send"] = buf(tp * C4.INDEX_ROW_BYTES)
        b["comp_slots"] = buf(4 * tp * 2 * 2)
        for name in ("win_prev_src", "win_prev_dst", "win_shift_src", "win_shift_dst",
                     "win_ring_src", "win_ring_dst"):  # fmt: skip
            b[name] = buf(4 * 256)
        # this rank's own token quantization, the routes, and the shared expert's product: the route graph
        # writes them, the global gathers read them
        b["cp4_xq"] = buf(tp * H)
        b["cp4_xs"] = buf(4 * tp)
        # the route table is (64, T): 64 lanes a column, not `top` -- the router writes its K routes into the
        # first lanes and the kernels take K as a parameter
        b["cp4_ids"] = buf(4 * 64 * tp)
        b["cp4_wts"] = buf(4 * 64 * tp)
        b["moe_x"] = buf(G * H)
        b["moe_xs"] = buf(4 * G)
        b["moe_ids"] = buf(4 * 64 * G)
        b["moe_wts"] = buf(4 * 64 * G)
        # bf16: the routed product goes straight into the bf16 reduce-scatter (the reference's arithmetic)
        b["moe_acc"] = buf(2 * G * H)
        b["moe_send"] = buf(2 * G * H)
        # THE PACKED GLOBAL-MoE ALL-GATHER: one payload a rank (the token quantization, its scales and the two
        # route tables) and its rank-major receive buffer (4 x the payload). One collective a layer instead of
        # four: 160 -> 40 all-gathers a round, and the unpack writes the SAME four buffers at the same
        # rank-major offsets the four separate gathers wrote (`moe_ag_plan`).
        b["moe_pack"] = buf(C4.MOE_AG_PACK_BYTES(tp, H))
        b["moe_gather"] = buf(self.nranks * C4.MOE_AG_PACK_BYTES(tp, H))
        # the routed graph's assignment, made readable: which page row each (token, route) got, and the row
        # of no token. Sizes are the graph's own `paged_shape(G, top, experts, min_ps=128)` -- the CP4 routed
        # graphs are built with `min_page=128` (see `_cp4_graphs`), so the widest geometry's sizes are the
        # largest any geometry binds.
        from resin_models_gaudi.glm5_3_flash.layers import paged_shape as _ps

        _psh, _P, _S = _ps(self.nranks * tp, self.cfg.num_experts_per_token,
                           self.cfg.num_routed_experts, min_ps=128)
        b["dbg_gidx"] = buf(4 * _S)
        b["dbg_cntm"] = buf(4 * 24 * self.cfg.num_routed_experts)
        b["dbg_po"] = buf(4 * self.cfg.num_routed_experts)
        b["dbg_pe"] = buf(4 * _P)
        # the SwiGLU'd activation the w2 GEMM consumes: (w, 1, S) fp8 and (1, S) f32, w the sharded expert width
        _wq = self.cfg.moe_intermediate_size // self.nranks
        b["dbg_hq"] = buf(_wq * _S)
        b["dbg_hsl"] = buf(4 * _S)
        b["cap_hq"] = buf(_wq * _S)
        b["cap_hsl"] = buf(4 * _S)
        b["cap_bm0"] = buf(4 * 64 * (self.nranks * tp))
        b["cap_gidx0"] = buf(4 * _S)
        # THE ROUTED GRAPH'S OWN INPUTS AND ACCUMULATOR, layer 0's: `moe_x`/`moe_xs`/`moe_ids`/`moe_wts`/
        # `moe_acc` are one buffer each, overwritten by every layer, so reading them at the end of the round
        # (which the `RESIN_DS41_CP4_SAVE` dump used to do) compares layer 39's activations and routes against
        # layer 0's weights and `hq` -- the reason that oracle reported cos ~ 0 everywhere.
        b["cap_moe_x"] = buf(cfg.hidden_size * self.nranks * self.cp4_tp)
        b["cap_moe_xs"] = buf(4 * self.nranks * self.cp4_tp)
        b["cap_moe_ids"] = buf(4 * 64 * self.nranks * self.cp4_tp)
        b["cap_moe_wts"] = buf(4 * 64 * self.nranks * self.cp4_tp)
        b["cap_moe_acc"] = buf(4 * cfg.hidden_size * self.nranks * self.cp4_tp)
        # the SwiGLU'd activation the w2 GEMM consumes: (w, 1, S) fp8 and (1, S) f32, w the sharded expert width
        _wq = self.cfg.moe_intermediate_size // self.nranks
        b["dbg_hq"] = buf(_wq * _S)
        b["dbg_hsl"] = buf(4 * _S)
        b["dbg_bm"] = buf(4 * 64 * (self.nranks * tp))
        b["moe_recv"] = buf(2 * tp * H)  # bf16: the reduce-scatter moves the MoE accumulation as bf16
        b["sh"] = buf(2 * tp * H)
        b["sh_s"] = buf(4 * tp)
        # NO TILE TABLES. `moe_tile_idx`/`moe_tile_wt`/`moe_tile_e` (and `max_tiles`) were allocated here and
        # listed in `cp4.ACTIVATIONS`, but the routed MoE's tiling is device-side inside `cp4_routed_graph`:
        # no recipe ever bound them and nothing ever wrote them. Leftovers of an earlier host-tiled design;
        # `tests/test_ds41_cp4_buffers_bound.py` is the gate that keeps this from coming back.
        # the linear window's staging table: eight query slots of 64 columns, every one of them over the SAME
        # five 129-row pages (slot j's keys are the whole 640-key linear window; the tile's column offset is
        # the graph's, not the table's). `cp4.win_lat_pages` is the one implementation of that arithmetic.
        #
        # THIS IS NOT `win_pages`. That name is the TILED STREAM's argument: 1-D and GLOBAL, indexed by the
        # ABSOLUTE page (win_pages[pos >> 7]) on rg_ds_gather_win_blk_f32. This buffer is bound as
        # `lat_pages` on rg_mla_gather_f32 and indexed by the page of the WINDOW, per slot. It was named
        # `win_pages`, and the name alone produced a night of work on a defect that did not exist -- a RED
        # gate built on a binding that no CP4 recipe makes. See `cp4.win_lat_pages`'s docstring.
        #
        # IF THE ROUND IS EVER MIGRATED to the tiled stream (`attention_out_tile_graph`), the GLOBAL shape
        # becomes the right one -- but as a PER-SLICE RUNTIME table (start_page + p -> p * 129, -1 elsewhere;
        # `bench_ds41_cp4_round.staging_page_table` is that arithmetic), not as this constant, and there the
        # `-1` sentinel is load-bearing. A design note for whoever does the migration, not this buffer.
        b["win_lat"] = self._cp4_const(np.asarray(C4.win_lat_pages(), np.int32))
        # the slot tables are PER ROUND and PER SLICE (qpos0, klen and kmin depend on the round's start and
        # its real length), so they are a buffer the round uploads, not a constant: 64 i32 a slice
        b["win_slots"] = buf(4 * 64 * (tp // C4.R))
        # the bounded attention stream's window tables (`cp4/out_tile`), a slice a band: the GLOBAL positional
        # page table (self.pages i32 a slice) and the per-column visible key counts (8 x R i32 a slice)
        b["cp4_win_pages"] = buf(4 * self.pages * (tp // C4.R))
        b["cp4_wslots"] = buf(4 * 8 * C4.R * (tp // C4.R))
        # the round's per-slice STEP tables: the tokens, the rotary tables (both ratios and their inverses) and
        # meta. The ordinary fill writes these for a plan row and its tables are TMAX wide, while a round is
        # 4*Tp tokens, so the round carries its own -- one slice each -- and binds them per slice.
        nsl = tp // C4.R
        b["cp4_tok"] = buf(4 * C4.R * nsl)
        for name in ("cs0", "cs1", "cs0_inv", "cs1_inv"):
            b["cp4_" + name] = buf(4 * 128 * C4.R * nsl)
        # a section's BASE must be 256-aligned (Synapse validates at 256), so meta takes a 256-byte slot a
        # slice and the head's gather buffers are whole sections, not 4-byte and 96-byte runs
        b["cp4_meta"] = buf(256 * nsl)
        # the compressor's own per-round tables: the group rotary (cs_g1 per column, cs_g2 per ratio-2 group),
        # the group records and the pending rows. The fill writes these for a plan row and a round never runs
        # it, so every compressed layer rotated its keys at the PREVIOUS step's positions.
        b["cp4_cs_g1"] = buf(4 * 128 * C4.R * nsl)
        b["cp4_cs_g2"] = buf(4 * 128 * (C4.R // 2) * nsl)
        b["cp4_cmp_groups"] = buf(4 * 4 * (C4.R // 2) * nsl)
        # PER OWNER, because the pending-state ROW differs per ratio-2 owner: `state_row(block, owner, pos)` has
        # the owner's index among the pending owners in it, so one shared table would make all three owners
        # write the same record. That was harmless while every entry was -1 (`ds_cstate` skips a negative row)
        # and stops being harmless the moment a row is named.
        b["cp4_cmp_rows"] = buf(4 * C4.R * nsl * len(self.geo.pending_owners))
        # The round's host-Engram embeddings: one (256 * J, R) f32 table a (slice, layer) pair, the layout the
        # ordinary fill writes (`eg_emb[256*j + i, c]`, a column contiguous). The step tables are TMAX wide and
        # hold ONE slice's rows, so binding `t(f"eg.{layer}")` from every slice made slice 1 read slice 0's
        # rows -- and nothing gathered either of them, because a round never runs `Ds41Fill`. Every rank maps
        # the WHOLE table (a shard file a layer, `eg_host`), so each gathers the full rows: no allreduce.
        self._cp4_eg_layers = (
            list(self.engram_layers) if self.engram == "host" else []
        )
        if self._cp4_eg_layers:
            b["cp4_eg_emb"] = buf(4 * 256 * J * C4.R * nsl * len(self._cp4_eg_layers))
        # the listed gather's `cmp_loff` for a round: ZERO. The round's `cmp_blocks` rows are ABSOLUTE pool rows
        # (`i * PAIR_ROWS`, and the gather writes at `dst_page * PAIR_ROWS`), and `ds_gather_list_f4.c` ADDS
        # `lat_off` -- so the arena's per-owner page offset shifted every listed read 1/2/3 pages on owners
        # 8/14/20, a silent wrong-key read on 38 of 40 layers.
        # the cross-slice tail's pad: the slice before the owner's last rows (latents, then their scales),
        # saved while they are still in the staging -- the owner's own store overwrites them. ONE buffer, filled
        # and consumed inside each layer, exactly as the reference's `win_pad_tail` is
        # (`dsv41_cp4_prefill.cpp:3055-3078` fills it, :3084-3098 gathers it, same layer block).
        b["win_pad_tail"] = buf((C4.WINDOW + 1) * C4.KV_ROW_BYTES)
        b["cp4_loff0"] = self._cp4_const(
            np.array([0, -1] + [0] * 62, np.int32)
        )
        self._cp4_loff0 = b["cp4_loff0"]
        # the routed MoE's meta: one round-global entry (pos0 0, the round's G tokens). PER GEOMETRY, because
        # word 1 IS the round's token count and the routed graph reads it as T: a tp=512 round hands the graph
        # 2,048 and a tp=1024 round 4,096. The other constants the routed/combine graphs bind are reusable
        # as they are -- `moe_identity`/`moe_one_w`/`moe_one_s` are the same values over their first tp
        # entries and `cp4_zero_b`/`cp4_zero` are zeros, so the widest geometry's buffers hold both.
        self._cp4_moe_meta = {
            t: self._cp4_const(
                np.array([0, self.nranks * t, 0, 0, 0, 0, 0, 0], np.int32)
            )
            for t in self.cp4_round_tps
        }
        b["moe_meta"] = self._cp4_moe_meta[self.cp4_tp]
        # the round's own INDEX tables (the fill writes these for a plan row; a round is 4*Tp tokens, so
        # without them every compressed layer selected its keys out of the previous ordinary step's tables)
        for r in (1, 2):
            b[f"cp4_ix_vis{r}"] = buf(4 * C4.R * nsl)
            b[f"cp4_blk{r}"] = buf(4 * 2 * C4.R * nsl)
            b[f"cp4_ix_visb{r}"] = buf(4 * C4.R * nsl)
            b[f"cp4_ix_visc{r}"] = buf(4 * C4.R * nsl)
            b[f"cp4_cmp_blocks{r}"] = buf(4 * self.pages * C4.R * nsl)
            # the device builds these two from blk/ix_vis (the `ixg` launch): records and per-tile bases
            b[f"cp4_ix{r}_rec"] = buf(
                4 * 64 * self.ix_rec_stride(Shape(C4.R, True)) * self.ix_tiles_padded(r) * nsl
            )
            b[f"cp4_ix{r}_gb"] = buf(4 * 64 * self.ix_tiles_padded(r) * nsl)
        # the owner's coefficient row (gathered: a (T, 24) table's lanes are strided) and its index
        b["col_c"] = buf(256)
        b["owner_col"] = buf(256)
        # the owner's last column, broadcast to every rank for the one-column head
        b["head_x"] = buf(4 * hc * H)
        b["head_p"] = buf(4 * H)
        b["head_c"] = buf(4 * hc)
        # the combine's trivial route table: route 0 of column t is row t with weight 1
        # TOKEN-major: the kernel reads route k of column t at `k + t * 64` (the runtime's dim0 is the
        # contiguous one), so the table is (tp, 64) in numpy and route 0 is lane 0 of every token -- built as
        # (64, tp) with `ident[0] = arange`, every column read a different token's row (0, 64, 128, ...), i.e.
        # the route paired a wrong row with a weight of 1 and the combine wrote 1e34-scale garbage from sane
        # inputs.
        ident = np.zeros((tp, 64), np.int32)
        ident[:, 0] = np.arange(tp, dtype=np.int32)
        ones_w = np.zeros((tp, 64), np.float32)
        ones_w[:, 0] = 1.0
        # the guard's spans come from the ALLOCATIONS, not from the named addresses: `win_tail_send` is an
        # interior pointer into the staging, and a span keyed by name would miss it
        self._cp4_spans = sorted(
            (address, address + size) for address, size in self._cp4_buf_sizes.items()
        )
        self.cp4.buf_size = {
            name: self._cp4_buf_sizes[address]
            for name, address in b.items()
            if address in self._cp4_buf_sizes
        }
        b["moe_identity"] = self._cp4_const(ident)
        b["moe_one_w"] = self._cp4_const(ones_w)
        b["moe_one_c"] = self._cp4_const(np.ones((H, cfg.num_routed_experts), np.float32))
        b["moe_one_s"] = self._cp4_const(np.ones(tp, np.float32))
        b["cp4_zero_b"] = self._cp4_const(np.zeros((H, G), np.uint16))
        b["cp4_zero"] = self._cp4_const(np.zeros(G, np.float32))
        # the seam's constant index tables, uploaded once (the copies themselves are issued from the plan's
        # own `IndexCopy` lists, so these are the tables the reference's gather kernels would read)
        for name, table in (
            ("win_prev_src", C4.window_prev()),
            ("win_shift_src", C4.window_shift()),
        ):
            a = np.full(256, -1, np.int32)
            a[: len(table.src)] = table.src
            self.device.h2d(b[name], a)
            a = np.full(256, -1, np.int32)
            a[: len(table.dst)] = table.dst
            self.device.h2d(b[name.replace("_src", "_dst")], a)

    def cp4_pool(self, layer: int) -> int:
        """The replicated compressed pool of ``layer``'s KV owner (``cp4.pool_of``)."""
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        return C4.pool_of(self, layer)

    def _cp4_eg_table(self, layer: int, slice_: int) -> int:
        """Slice ``slice_``'s ``(256 * J, R)`` host-Engram embedding table for Engram ``layer``."""
        if self.engram == "card":
            raise NotImplementedError(
                "a CP4 round has no card-Engram gather: its `eg_idx` tables are TMAX wide and per step, and "
                "the round runs no fill -- serve Engram with engram='host' (the -tp4-text preset's setting)"
            )
        e = self._cp4_eg_layers.index(layer)
        return self.cp4.buf["cp4_eg_emb"] + 4 * 256 * J * C4.R * (slice_ * len(self._cp4_eg_layers) + e)

    def _cp4_warm_template(self) -> None:
        """Build the round's op-list TEMPLATES at load, not on the first round's critical path.

        `_cp4_program_template` is geometry-independent (one a ``tp``) and costs 535-547 ms once a process; it
        used to be built inside the FIRST round's `_cp4_program`, i.e. after the prompt arrived and on the
        prefill's wall. Every address it reads -- the step tables, the CP4 buffers, the arena and its state --
        exists by the end of `_cp4_attach`, so it is built here and parked in the SAME cache `_cp4_program`
        reads, under the SAME key, so the first round re-lists it and nothing is built twice.

        ONE TEMPLATE A ROUND GEOMETRY: a 2,048-token prompt is a `tp = 512` round and must not pay for its
        template on the request's wall any more than a 4,096-token one does, so every geometry in
        `cp4_round_tps` is warmed here.
        """
        if self._cp4_capture:
            # the capture key is the round's OWNER, a property of the prompt rather than the model: a prebuild
            # under `None` would be paid for and never hit. Capture is a debug mode; it builds on its first
            # round as it always did.
            return
        templates = self.__dict__.setdefault("_cp4_templates", {})
        for tp in self.cp4_round_tps:
            key = (tp, None)
            if key in templates:
                continue
            _t0 = time.perf_counter()
            templates[key] = self._cp4_program_template(tp, None)
            _evidence(
                f"ds41 CP4 rank {self.rank}: program template built at load "
                f"({1e3 * (time.perf_counter() - _t0):.0f} ms, tp {tp})"
            )

    def _cp4_program(self, rnd: C4.Round) -> dict:
        """The CP4 round's launches, by section: what ``native.cp4_program`` walks.

        Every collective shape is fixed at ``tp`` (or at ``R``): the round's real length only decides which
        rows are masked and which tiles are taken, never a shape. The tables the fill writes are per round
        (``cp4.Cp4.slots``) and are uploaded by the executor's ``upload`` section.

        THE OP LIST IS GEOMETRY-INDEPENDENT, so it is built ONCE (`_cp4_program_template`) and only RE-LISTED
        per round: every address in it is either a fixed buffer offset or a `Scaled` operand over the round's
        register file (`cp4.R_*`), so what actually varies with the round is the handful of fields
        `_cp4_geometry` fills -- the window copies, the tail pad, the publication and history copies, the seam
        collectives' payloads and the head's broadcast roots. Building it was ~500 ms of host time per distinct
        (tp, n_real, start_pos, owner), and a 20k request visits three of those; a rebuild now costs the re-list.
        It is warmed AT LOAD (`_cp4_warm_template`, the end of `_cp4_attach`) under this same key, so the first
        round re-lists it too: `built` is False on every round of a serving process, and the 535-547 ms is paid
        before the first prompt rather than inside it.
        """
        key = (rnd.tp, rnd.owner if self._cp4_capture else None)
        templates = self.__dict__.setdefault("_cp4_templates", {})
        tmpl = templates.get(key)
        built = tmpl is None
        if built:
            tmpl = self._cp4_program_template(rnd.tp, rnd.owner if self._cp4_capture else None)
            templates[key] = tmpl
        _t0 = None
        if os.environ.get("RESIN_DS41_CP4_HOST_PROF") not in (None, "", "0"):
            import time as _time

            _t0 = _time.perf_counter()
        prog = self._cp4_geometry(tmpl, rnd)
        self._cp4_last = (rnd, prog)
        if _t0 is not None:
            import sys as _sys
            import time as _time

            print(
                f"[cp4prog] start {rnd.start_pos} geometry {1e3 * (_time.perf_counter() - _t0):7.1f} ms "
                f"{'BUILT' if built else 'relisted'}  slices {rnd.n_slices}",
                file=_sys.stderr,
                flush=True,
            )
        return prog

    def _cp4_program_template(self, tp: int, _owner=None) -> dict:
        """The CP4 round's op list, built once per ``tp``: every op whose bindings do not depend on the round.

        ``_owner`` is the round's owner when the debug capture is on (the capture addresses name the owner's
        column, so a capture build is keyed by it); ``None`` otherwise. It is underscored because `owner` is
        this function's own per-layer flag (is the layer a KV source). The geometry-dependent fields are left as
        placeholders for `_cp4_geometry`: the round itself, the window copies, the tail pad, the publication and
        history copies, the seam collectives and the head's broadcast roots.
        """
        R = C4.R
        n_slices = tp // R
        G = self.nranks * tp
        cfg = self.cfg
        s = Shape(R, True)
        tb, base = self.tables[s], self.table
        b = self.cp4.buf
        # the round's varying bindings are `Scaled` operands over the CP4 register file (cp4.R_*), collected
        # here so the runner can check every resolved address per round (`_cp4_programs`)
        self._cp4_dyn = []
        # WHERE THE BUILD'S TIME GOES, because at 512k it is 640-970 ms a round against 175-203 ms at 4k and
        # it tracks `pages = kmax/128`: something here is linear in CONTEXT. Naming it beats guessing at it --
        # the last four guesses in this area were all wrong. Reported with the round's host phases.
        _pp = [0.0, 0.0, 0.0]
        if os.environ.get("RESIN_DS41_CP4_HOST_PROF") not in (None, "", "0"):
            import time as _time

            _pp[0] = _time.perf_counter()

        def t(name: str) -> int:
            return base + tb.off[name]

        def sl(name: str, sl: int, lanes: int, width: int = 4) -> int:
            """slice ``sl``'s part of a (lanes, tp) buffer"""
            return b[name] + width * lanes * R * sl

        head = {
            "tok": t("tok"),
            "meta": t("meta"),
            "arena": self.arena,
            "cmp_arena": b["comp_pool"],
            "cmp_state": self.state,
        }

        def sl_tok(sl: int) -> int:
            return b["cp4_tok"] + 4 * C4.R * sl

        def sl_cs(sl: int, ratio: int, inverse: bool = False) -> int:
            return b[f"cp4_cs{1 if ratio else 0}" + ("_inv" if inverse else "")] + 4 * 128 * C4.R * sl

        def sl_meta(sl: int) -> int:
            return b["cp4_meta"] + 256 * sl

        def sl_ix(name: str, sl: int) -> int:
            """The round's own index table ``name`` of slice ``sl`` (the fill's step tables are TMAX-wide)."""
            if name.startswith("ix_vis") and not name.startswith("ix_visb"):
                per = 4 * C4.R
            elif name.startswith("ix_visb") or name.startswith("ix_visc"):
                per = 4 * C4.R
            elif name.startswith("blk"):
                per = 4 * 2 * C4.R
            elif name.startswith("cmp_blocks"):
                per = 4 * self.pages * C4.R
            elif name.endswith(".rec"):
                r = int(name[2])
                per = 4 * 64 * self.ix_rec_stride(Shape(C4.R, True)) * self.ix_tiles_padded(r)
            elif name.endswith(".gb"):
                r = int(name[2])
                per = 4 * 64 * self.ix_tiles_padded(r)
            else:
                raise KeyError(f"the round has no index table {name!r}")
            return b["cp4_" + name.replace(".", "_")] + per * sl

        prog: dict = {
            # THE GEOMETRY-DEPENDENT FIELDS ARE `None` HERE and filled by `_cp4_geometry` (see the docstring):
            # the round, the window copies, the publication, the history scatter and the tail pad. The seam
            # collectives are filled there too, one layer's list a round.
            "rnd": None,
            "publish": None,
            "win_publish": None,
            "hist_publish": None,  # the compressed-history scatter, after the last KV source's seam
            "embed": [],
            "engram": {},
            "seam": {},
            "win_copy": None,
            "attn": {},
            "route": {},
            "moe_ag": {},
            "moe": {},
            "moe_rs": {},
            "combine": {},
            "head": None,
        }
        # 1. embedding for this rank's own tokens, once, before layer 0
        for slice_ in range(n_slices):
            prog["embed"].append(
                self._op(
                    self.r["embed", s], None,
                    {**head, "tok": sl_tok(slice_),
                     "X": sl("x1", slice_, 4 * cfg.hidden_size),
                     "c": self.c_identity[R],
                     "X_out": sl("x0", slice_, 4 * cfg.hidden_size)},
                )
            )  # fmt: skip
        # the embed capture: the first thing that should write the residual stream, and the coefficient
        # table it seeds (lanes 8..23 are the comb matrix's diagonal)
        if self._cp4_capture:
            _own = _owner
            _ocol = (
                sl("x0", _own.slice, 4 * cfg.hidden_size)
                + 4 * 4 * cfg.hidden_size * (_own.local % C4.R)
            )
            # x0's owner column only: a (T, 24) coefficient table's lanes are strided by T, so a 24-float copy
            # of it reads lane 0's tokens (the head's `cp4_col_graph` gather is the honest reader).
            # The count is BYTES, like every entry in the per-layer list below: one column of the residual is
            # four streams of H f32, so 4 * 4 * H bytes. It used to be 4 * H, which only worked because the
            # program multiplied every count by four -- the same factor that made the per-layer copies write
            # four times their slot.
            prog["embed_capture"] = [
                (_ocol, 4 * 4 * cfg.hidden_size, b["cap_emb_x"]),
                # and COLUMN 0 of slice 0, the round's first token: a second column at a known index, so a
                # graph that writes one column and not another is visible in one boot
                (sl("x0", 0, 4 * cfg.hidden_size), 4 * 4 * cfg.hidden_size, b["cap_emb0"]),
            ]
        # 1b. the round's index GROUP tables: the device builds each tile's slot records and first key from
        # `blk` and `ix_vis` (`ds_ix_gslot`), exactly as the ordinary program's `ixg` launch does -- without it
        # the chain read the previous ordinary step's records.
        prog["ixg"] = [
            self._op(
                self.r["ixg", s, r], None,
                {"blk": sl_ix(f"blk{r}", slice_), "ix_rec": sl_ix(f"ix{r}.rec", slice_),
                 "ix_gbase": sl_ix(f"ix{r}.gb", slice_)},
            )
            for slice_ in range(n_slices)
            for r in (1, 2)
            if ("ixg", s, r) in self.r
        ]
        # 2. the layers
        if _pp[0]:
            import time as _time

            _pp[1] = _time.perf_counter()
        for layer in range(self.n_layers):
            ratio = self._ratio(layer)
            owner = layer in cfg.kv_source_layers
            # the owner's index among the ratio-2 owners: the pending-state row is per owner, so the table is.
            # GUARDED ON `owner` AS WELL AS `ratio > 1`: `_ratio` is > 1 for many layers that are not KV
            # sources, and only a KV source is in `pending_owners` -- `pending_owners.index(layer)` raised
            # `tuple.index(x): x not in tuple` on the first layer after L2. The host suite cannot see this
            # (it needs the real geometry) and the boot did, which is why the boot exists.
            oi = (
                self.geo.pending_owners.index(layer)
                if (owner and ratio > 1)
                else 0
            )
            source = layer in cfg.index_source_layers
            cs = "cs1" if ratio else "cs0"
            common = {
                **head,
                "cs": t(cs),
                "cs_inv": t(cs + "_inv"),
                "rows": t(f"rows.{layer}"),
                "slots": t("slots"),
                "lat_pages": t(f"lat.{layer}"),
            }
            # the linear window staging is this layer's arena, with one slot over all 640 keys, and its store
            # rows are the staging's own pages (cp4.stage_rows), one table a slice
            rows_base = t("cp4_rows")
            common["arena"] = b["win_lin"]
            common["slots"] = b["win_slots"]
            common["lat_pages"] = b["win_lat"]
            # the LISTED gathers read this layer's OWNER's compressed pool (one a KV source), never a shared one
            common["cmp_arena"] = C4.pool_of(self, layer)
            if self._cp4_capture:
                # the slot graph's raw attention output (its `o`); the TAIL launch runs the same recipe, so it
                # must bind this too or the recipe is unbound
                common["cp4_dbg_o"] = b["cap_slot_o"]
            key = ("cp4/attn", layer)
            # 2a. the seam: the compressed rows of every slice, the window tail of the last one, then the
            #     gathers. The tail must be stored before the gather reads it, which is why it runs here and
            #     not only inside the per-slice attention.
            seam: dict = {"kv": [], "tail": None, "collectives": []}
            if owner:
                # one compressor launch a slice, writing the arena's page layout into the send staging
                for slice_ in range(n_slices):
                    seam["kv"].append(
                        self._op(
                            self.r["cp4/cmp", R, ratio], layer,
                            # THE COMPRESSOR COLLAPSES THE SAME X THE ATTENTION DOES: on an Engram layer that is
                            # the POST-Engram stream (`x2`), not the pre-Engram residual. L14 is the one layer
                            # that is both an Engram layer and a KV source, so it wrote its compressed keys from
                            # pre-Engram state and every layer reading owner 14 (L14..L19) gathered them. The
                            # ordinary path cannot make this mistake: `attention_pre_graph` collapses its X once
                            # and the compressor consumes that h32, and on an Engram layer `residual=False` makes
                            # X the `x2` input. `attn_in` below already had the rule; the compressor did not.
                            {"X": sl(cp4_attention_input(layer, self.engram_layers), slice_,
                                     4 * cfg.hidden_size),
                             "c": sl("pre_mix1", slice_, COEF_LANES),
                             "attn_norm": self.w[f"l{layer}.attn_norm"],
                             "cmp_wkv": self.w[f"l{layer}.cmp_wkv"],
                             "cmp_wgate": self.w[f"l{layer}.cmp_wgate"] if ratio > 1 else 0,
                             "cmp_norm": self.w[f"l{layer}.cmp_norm"],
                             "ix_wk": self.w[f"l{layer}.ix_wk"],
                             "ix_knorm": self.w[f"l{layer}.ix_knorm"],
                             # the round's own group rotary: (R, 128) a slice for ratio 1, (R/2, 128) for the
                             # ratio-2 groups, so the per-slice strides differ from `sl`'s (lanes, tp) rule
                             "cs_g": (
                                 b["cp4_cs_g2"] + 4 * 128 * (C4.R // 2) * slice_
                                 if ratio > 1
                                 else b["cp4_cs_g1"] + 4 * 128 * C4.R * slice_
                             ),
                             "cp4_comp_stage": b["comp_stage"],
                             "cmp_store": t(f"cp4_comp_store{ratio}") + 4 * 8 * R * slice_,
                             "cmp_sink": self.io["cmp_sink"], "cmp_stored": self.io["cmp_stored"],
                             **({"cmp_groups": b["cp4_cmp_groups"] + 4 * 4 * (C4.R // 2) * slice_,
                                 "cmp_rows": b["cp4_cmp_rows"]
                                 + 4 * C4.R * (len(self.geo.pending_owners) * slice_ + oi),
                                 "cmp_state": self.state} if ratio > 1 else {})},
                        )
                    )  # fmt: skip
            # `layer` is BOUND AS A DEFAULT, not read from the enclosing scope: this closure is defined
            # inside `for layer in range(self.n_layers)`, so an unbound reference would silently make
            # every layer the last one the moment a call site moved out of the iteration -- which the
            # seam's `collectives` list already does with its own closures. B023.
            def attn_in(slice_: int, layer: int = layer) -> dict[str, int]:
                """The attention's INPUT bindings for a slice -- one definition, because the seam's tail launch
                and the per-slice attention must read the SAME inputs or the tail launch stores different keys
                than the slice's own store.

                That drift was real and cost a session: the tail launch bound `c` to `pre_mix1` for every
                layer, but at layer 0 NOTHING writes `pre_mix1` (the embed graph writes x0 and takes the
                identity coefficients as an INPUT), so the tail launch normalised layer 0's key projection
                with zero coefficients and stored a page of ZERO keys -- and the window seam gathered them,
                and the round's window publication published them. In the first round of a process the buffer
                was fresh (zeros); in later rounds it held the previous round's last-layer value, which is why
                the page looked plausible and the fault hid.
                """
                def sl_slice(name: str, lanes: int, width: int = 4):
                    """``sl`` for a constant slice, or the tail register when ``slice_`` is None."""
                    if slice_ is None:
                        return C4.scaled(b[name], C4.R_TAIL_SL, width * lanes * R)
                    return sl(name, slice_, lanes, width)

                return {
                    # an engram layer's graph is `residual=False`: it starts from the post-engram residual
                    # (x2), so the cross-rank window handoff on layers 1/14 must carry x2 and not pre-engram
                    # keys
                    "X": sl_slice(cp4_attention_input(layer, self.engram_layers), 4 * cfg.hidden_size),
                    # LAYER 0's coefficients are the IDENTITY constant, exactly as the ordinary path binds
                    # `c_identity[T]` there: the embed graph does not write `c`
                    "c": sl_slice("pre_mix1", COEF_LANES) if layer else self.c_identity[R],
                    # and layer 0 has no previous ffn partial
                    "p": sl_slice(f"p_ffn{layer % 2}", cfg.hidden_size) if layer
                    else sl_slice("p_zero", cfg.hidden_size),
                    "rt": sl_slice("rt", 64),
                    "q_all": sl_slice("q_all", cfg.num_attention_heads * cfg.head_dim, 2),
                }

            # the tail stores the LAST slice's keys before the window gather. It is the same attention graph,
            # so its side outputs go to scratch: writing them to the real coefficient/partial buffers would
            # clobber what the per-slice attention is about to produce.
            attn_io = {
                **attn_in(None),
                "X_out": b["tail_x"],
                "c_out": b["tail_c"],
                "p_out": b["tail_p"],
            }
            if layer in self.engram_layers:
                # PER SLICE, and the slice's own band: the engram sub-layer reads this slice's residual and
                # writes its output into x2, which is what the layer's attention reads (the ordinary path's
                # `_attention_key` marks an engram layer `residual=False`, so its graph starts from X as it
                # is). One launch a layer left slice 1 with no engram at all and dropped slice 0's output.
                for slice_ in range(n_slices):
                    seam.setdefault("engram_slices", {})[slice_] = self._op(
                        self.r["eg", s], layer,
                        {"X": sl("x0", slice_, 4 * cfg.hidden_size),
                         "c": sl("pre_mix1", slice_, COEF_LANES),
                         # the partial the PREVIOUS layer's combine wrote, which is what this layer's
                         # attention would apply: `p_ffn{layer % 2}`. Bound to `p_ffn0`, an engram layer at an
                         # odd index applied the other ping-pong buffer -- the round before's partial
                         "p": sl(f"p_ffn{layer % 2}", slice_, cfg.hidden_size),
                         # X_out and X_eg must be DIFFERENT buffers: the eg graph writes the residual to
                         # X_out and its combined (post-engram) stream to X_eg, which is what the layer's
                         # attention reads -- binding both to x2 aliased one launch's two sections (status 30)
                         "X_out": sl("x1", slice_, 4 * cfg.hidden_size),
                         "X_eg": sl("x2", slice_, 4 * cfg.hidden_size),
                         # a (slice, layer) table of the round's own: the step table holds one slice and no
                         # fill runs, so the round gathers these host-side (`_cp4_upload_engram`)
                         "eg_emb": self._cp4_eg_table(layer, slice_)},
                    )  # fmt: skip
            # THE TAIL IS `cp4/pre` FOR A COMPRESSED LAYER: it only has to STORE the tail slice's window
            # keys (its side outputs go to scratch), and `pre` is the half of the split that stores them.
            # `cp4/out_tile` would gather and run the listed part for a product nobody reads.
            seam["tail"] = self._op(
                self.r["cp4/pre", layer] if ratio else self.r[key], layer,
                {**common, **attn_io, **self._cp4_weights(layer),
                 # the TAIL SLICE's own slot table: `common["slots"]` is slice 0's, and a padded round's tail
                 # slice has its own `klen` (WINDOW + its real rows). The store is driven by `rows`, but the
                 # attention half of this launch reads `slots`, and a wrong `klen` made it read past the real
                 # rows -- harmless (its outputs go to scratch) and not a reason to leave it wrong.
                 "slots": C4.scaled(b["win_slots"], C4.R_TAIL_SL, 4 * 64),
                 "tok": C4.scaled(b["cp4_tok"], C4.R_TAIL_SL, 4 * R),
                 "cs": C4.scaled(b[f"cp4_cs{1 if ratio else 0}"], C4.R_TAIL_SL, 4 * 128 * R),
                 "cs_inv": C4.scaled(
                     b[f"cp4_cs{1 if ratio else 0}_inv"], C4.R_TAIL_SL, 4 * 128 * R
                 ),
                 "meta": C4.scaled(b["cp4_meta"], C4.R_TAIL_SL, 256),
                 **({"cp4_dbg_mx": b["cap_mx"], "cp4_dbg_ls": b["cap_ls"],
                    "cp4_dbg_q": b["cap_q_full"], "cp4_dbg_ola0": b["cap_ola0_full"],
                    "cp4_dbg_cat": b["cap_cat_full"], "cp4_dbg_q8": b["cap_q8_full"],
                    "cp4_dbg_qs": b["cap_qs_l"] + 4 * C4.R * layer}
                    if self._cp4_capture else {}),
                 "rows": C4.scaled(rows_base, C4.R_TAIL_SL, 4 * 8 * C4.R),
                 "cmp_blocks": t(f"cmp_blocks{ratio}") if ratio else t("cmp_blocks1"),
                 "cmp_loff": b["cp4_loff0"] if ratio else 0},
            )  # fmt: skip
            # THE SEAM'S COLLECTIVES ARE THE ROUND'S, not the geometry's: their payloads (a compressed seam's
            # dst page, the window seam's copies and slots, the pending record's root) come from the round, so
            # `_cp4_geometry` builds each layer's list. What the template records is the OP side of the seam:
            #   * one `allgather:compressed` per KV source (its payload is `C4.comp_seam(rnd, layer, ratio)`);
            #   * ONE PENDING RECORD for an odd round only -- the record is written ONLY on the rank that owns
            #     the last real position while the DECODE that completes the group runs on every rank, so it
            #     has to be carried across. One record, not the whole tensor: a record is dim0 of `cmp_state`
            #     (1024 f32, 4096 bytes) and dim0 is the contiguous axis, so `comp_state + 4096*row` names it
            #     exactly (the whole tensor is ~13.3 GiB at a 512k geometry, and broadcasting it would clobber
            #     every other row). Safe because `cache.pending_row` is
            #     `(block_id * n_owners + owner_index) * PENDING_SLOTS + slot`, so no two owners' records share
            #     a row. The compressor's launches (`seam["kv"]`) are submitted before `seam["collectives"]` in
            #     the walk, so the owner has written the record by the time this runs. Its state row is the
            #     round's register `cp4.R_PENDING + oi`, so the program bakes nothing;
            #   * one `allgather:window` per layer (`C4.window_seam(rnd, self.rank)`);
            #   * and the compressed-history scatter AFTER the last KV source's seam, when every owner's pool
            #     holds this round's pages: what an ordinary tail row, a decode after the round and a
            #     prefix-cache hit read. Register-relative (start_pos, history block rows), so the program
            #     does not bake this round's block table.
            if layer == max(C4.kv_source_layers(self.cfg, self.n_layers)):
                prog["hist_publish_layer"] = layer
            prog["seam"][layer] = seam
            # 2b. per slice: the pre-slice window copy, the attention, the route
            for slice_ in range(n_slices):
                # the copy carries its own SOURCE (`IndexCopy.base`): slice > 0 shifts the local previous
                # slice's last page out of the staging; rank r > 0's slice 0 takes its predecessor's page out
                # of the window gather's receive block (`win_src`); rank 0's slice 0 of a continuation round
                # takes the previous round's 128 positions out of the ARENA page the ring publication writes
                # (`win_arena`). Reading the staging for that last case gave the round's first 128 queries
                # another layer's keys, with `kmin` 0 so nothing masked them.
                # (`prog["win_copy"]` itself is filled by `_cp4_geometry`, one copy per (layer, slice).)
                # the attention reads the coefficients the embed (layer 0) or the previous route (later
                # layers) wrote and writes the other buffer; its incoming partial is the previous ffn's, or
                # zero at layer 0
                io = {
                    # the same INPUTS as the seam's tail launch (`attn_in`), so the two stores are the same
                    # keys, and this slice's own outputs
                    **attn_in(slice_),
                    "X_out": sl("x1", slice_, 4 * cfg.hidden_size),
                    "c_out": sl("pre_mix0", slice_, COEF_LANES),
                    "p_out": sl("p_attn0", slice_, cfg.hidden_size),
                    "o_out": sl("o_out", slice_, cfg.num_attention_heads * cfg.head_dim),
                }
                # ONE BINDING DICT FOR BOTH HALVES OF A COMPRESSED LAYER: `_op` binds every persistent name
                # from this dict, then `self.w`/`self.io`/`self.consts`, so `pre` and `out` each take what they
                # need (`q_all`/`o1`/`m1`/`l1`/`ix_q8`/`ix_qs`/`ix_w` come from `self.io`, the weights from
                # `self.w`) and ignore the rest.
                names = {**common, **io, **self._cp4_weights(layer),
                         # THE INDEX QUERY WEIGHTS ARE THIS RANK'S TP4 SHARDS, not the replicated arena: the
                         # round's index chain runs the ordinary rows arm's own recipes at `T = R` so that its
                         # listing carries the ordinary `Dims` (the docstring of `_cp4_ix_ops`), and those
                         # recipes read `ix_wq_b`/`ix_wproj` the way every ordinary index gate binds them. They
                         # were never needed before, because the fused graph the round used to run computed the
                         # index queries not at all (`source=False`).
                         **{n: self.w[f"l{layer}.{n}"] for n in ("ix_wq_b", "ix_wproj")
                            if f"l{layer}.{n}" in self.w},
                         "rows": rows_base + 4 * 8 * C4.R * slice_,
                         # the slot table of THIS slice (8 fields x 8 slots, 64 i32)
                         "slots": b["win_slots"] + 4 * 64 * slice_,
                         # this slice's step tables: the rotary tables are at its own positions and meta
                         # names its first position and its real rows
                         "tok": sl_tok(slice_), "cs": sl_cs(slice_, ratio),
                         "cs_inv": sl_cs(slice_, ratio, True), "meta": sl_meta(slice_),
                         **({"cp4_dbg_mx": b["cap_mx"], "cp4_dbg_ls": b["cap_ls"],
                            "cp4_dbg_q": b["cap_q_full"], "cp4_dbg_ola0": b["cap_ola0_full"],
                            "cp4_dbg_cat": b["cap_cat_full"], "cp4_dbg_q8": b["cap_q8_full"],
                            "cp4_dbg_qs": b["cap_qs_l"] + 4 * C4.R * layer}
                            if self._cp4_capture else {}),
                         # THE LISTED GATHER'S BLOCK TABLE IS THE ROUND'S OWN, a slice a band. It used to be
                         # the STEP table (`t(f"cmp_blocks{ratio}")`), which a round never fills -- `Ds41Fill`
                         # writes it for a plan row -- so the stream's listed gather read the last ordinary step's
                         # page map: the right count of entries at the wrong pool rows. `_cp4_ix_ops` already
                         # bound the round's own table (through `sl_ix`); this half did not.
                         "cmp_blocks": sl_ix(f"cmp_blocks{ratio}", slice_) if ratio
                         else t("cmp_blocks1"),
                         "cmp_loff": b["cp4_loff0"] if ratio else 0,
                         # this slice's band of the listing (the chain writes relative columns)
                         "ix_list": self.io["ix_list"] + 4 * L.INDEX_TOP * C4.R * slice_,
                         "ix_lslots": self.io["ix_lslots"] + 4 * 8 * C4.R * slice_}  # fmt: skip
                if ratio:
                    # PRE, THEN THE INDEX CHAIN, THEN OUT. The fused `cp4/attn` gathered its listed rows
                    # inside the same launch, i.e. before this chain had written them, and never wrote
                    # `ix_q8`/`ix_qs`/`ix_w` at all (`attention_graph` passes `source=False`): every
                    # compressed layer scored the pool with the previous step's index queries and attended the
                    # previous LAYER's listing.
                    ops = [self._op(self.r["cp4/pre", layer], layer, names)]
                    if source:
                        ops.extend(
                            self._cp4_ix_ops(
                                s, ratio, layer, cfg.kv_owner(layer), head, slice_,
                                # `_visb` names the prefilter's block-count table after the CANDIDATE's
                                # ratio, not after this layer's, so normalize it to this round's own table
                                lambda n, sl=slice_, r=ratio: sl_ix(
                                    f"ix_visb{r}" if n.startswith("ix_visb") else n, sl
                                ),
                            )
                        )
                    # THE BOUNDED STREAM (`attention_out_tile_graph` + `attention_out_wo_graph`): T/Q tile
                    # launches then one wo, the ordinary prefill's own arm. The fused `cp4/out` scored 640
                    # window keys a 64-column slot plus the 512 listed keys and materialised a 268 MB `ks`
                    # (3.76 ms a launch, 286 ms a round); the stream gathers only the 128-key window block a
                    # column sees and one 512-key listed block (2.03 + 0.37 ms a launch, 182 ms a round,
                    # workspace 472 -> 319 MiB -- measured 1-card). `q_all` / `cs_inv` / `o_tile` are bound at
                    # each tile's column band, and `tile_off` is the tile's first step-column: the same
                    # constant table the step program binds (`self.attn_tile_off[Shape(R, True)]`, 256 bytes
                    # a tile).
                    # ONE TILE A SLICE (Q = R = 512, not ATTN_TILE_Q = 256): the two tiles of a slice run
                    # the same gather -> dequant -> QK -> softmax -> PV chain twice, so the tile count is
                    # pure launch/recipe-boundary overhead (152 launches a round at Q=256, 76 at Q=512).
                    _qt = R
                    _nhd = cfg.num_attention_heads * cfg.head_dim
                    for _tile in range(R // _qt):
                        _co = _tile * _qt
                        ops.append(
                            self._op(
                                self.r["cp4/out_tile", layer], layer,
                                {**names,
                                 "q_all": sl("q_all", slice_, _nhd, 2) + 2 * _nhd * _co,
                                 "cs_inv": sl_cs(slice_, ratio, True) + 4 * 128 * _co,
                                 "o_tile": sl("o_out", slice_, _nhd) + 4 * _nhd * _co,
                                 "tile_off": self.attn_tile_off[s] + 256 * _tile,
                                 "win_pages": b["cp4_win_pages"] + 4 * self.pages * slice_,
                                 "wslots": b["cp4_wslots"] + 4 * 8 * R * slice_},
                            )
                        )
                    ops.append(self._op(self.r["cp4/out_wo", layer], layer, names))
                else:
                    ops = [self._op(self.r[key], layer, names)]
                prog["attn"][(layer, slice_)] = ops
                # (`prog["pad"]`, the tail pad's copies, is filled by `_cp4_geometry`: it is empty unless the
                # round's last page spans the owner's slice boundary, which `Round.tail_spans_slices` holds
                # never happens -- the path is fenced, not wired)
                prog["route"][(layer, slice_)] = self._op(
                    self.r["cp4/route", R], layer,
                    {**self._cp4_weights(layer), "meta": sl_meta(slice_),
                     # EVERY output is this slice's band: bound without the offset, each slice overwrote band 0
                     # and the combine read bands that were never written (widths: 1, 4, 4, 4, 2, 1 bytes)
                     "cp4_xq": sl("cp4_xq", slice_, cfg.hidden_size, 1),
                     "cp4_xs": sl("cp4_xs", slice_, 1),
                     "cp4_ids": sl("cp4_ids", slice_, 64),
                     "cp4_wts": sl("cp4_wts", slice_, 64),
                     "cp4_sh": sl("sh", slice_, cfg.hidden_size, 2),
                     "cp4_sh_s": sl("sh_s", slice_, 1),
                     # THE FFN'S INPUT IS x2 ON AN ENGRAM LAYER, NOT x1: that layer's attention is
                     # `residual=False`, so it reads x2 and writes no X_out, and x1 is the ENGRAM graph's
                     # pre-gate residual -- reading it dropped the Engram's gated contribution entirely
                     # (`cp4_route_input`; the ordinary path's own `cur = 2` rule)
                     "X": sl(cp4_route_input(layer, self.engram_layers), slice_, 4 * cfg.hidden_size),
                     "c": sl("pre_mix0", slice_, COEF_LANES), "p": sl("p_attn0", slice_, cfg.hidden_size),
                     "X_out": sl("x0", slice_, 4 * cfg.hidden_size),
                     "c_out": sl("pre_mix1", slice_, COEF_LANES)},
                )  # fmt: skip
            # the per-layer capture: the owner's column of x0 (this layer's route's X_out) and of x1 (its
            # attention's), one 4H-float copy a layer
            if self._cp4_capture:
                owner = _owner
                orow = owner.local % C4.R
                # the owner's column of each tensor (a token's features are contiguous)
                xcol = sl("x0", owner.slice, 4 * cfg.hidden_size) + 4 * 4 * cfg.hidden_size * orow
                xcol1 = sl("x1", owner.slice, 4 * cfg.hidden_size) + 4 * 4 * cfg.hidden_size * orow
                pcol = sl("p_attn0", owner.slice, cfg.hidden_size) + 4 * cfg.hidden_size * orow
                # the route writes `p_ffn{(layer + 1) % 2}` (`[cp4add]`: layer 0's p_out IS p_ffn1), so a
                # capture of `p_ffn{layer % 2}` reads the buffer this layer did NOT write -- layer 0's |p_ffn|
                # came out 0.0000 against a real 1.5854 for exactly that reason
                pcolf = (
                    sl(f"p_ffn{(layer + 1) % 2}", owner.slice, cfg.hidden_size)
                    + 4 * cfg.hidden_size * orow
                )
                ocol = sl("o_out", owner.slice, cfg.num_attention_heads * cfg.head_dim) + 4 * (
                    cfg.num_attention_heads * cfg.head_dim
                ) * orow
                # THE WINDOW GRAPH'S OWN q, not `q_all`: only `attention_pre_graph` writes `q_all`, so a
                # ratio-0 layer's `q_all` read here is the last COMPRESSED layer's queries -- a probe that
                # looks alive and answers for a different layer. The window graph keeps its q as
                # `cp4_dbg_q`, (head_dim, heads * R) bf16 with a token's `heads * head_dim` contiguous at
                # `row * heads * head_dim`.
                qcol = (
                    b["cap_q_full"]
                    + 2 * cfg.num_attention_heads * cfg.head_dim * orow
                )
                # cp4_xq is FP8: a byte a value, so the slice and column strides are 1-byte ones
                xqcol = sl("cp4_xq", owner.slice, cfg.hidden_size, 1) + cfg.hidden_size * orow
                # EVERY count here is BYTES and every destination stride is that same count, so each copy
                # exactly fills its slot. The units are stated because they used to be mixed: the counts were
                # 4-byte WORDS (so the program multiplied by four) while the strides were bytes, which made
                # the `q` probe write 2 * heads * head_dim bytes into a heads * head_dim * 2-byte slot and run
                # into the next allocation. A copy's size IS bytes (`synMemCopyAsyncMultiple`, runtime.cpp).
                probe = 4 * 4 * cfg.hidden_size  # one column of the residual: four streams of H f32
                part = 4 * cfg.hidden_size  # one partial column: H f32
                page = 128 * 512  # one staging page: 128 rows of 512 bytes
                qcol_bytes = 2 * cfg.num_attention_heads * cfg.head_dim  # q at the column: bf16
                xq_bytes = cfg.hidden_size  # the token quantization: fp8, a byte a value
                prog.setdefault("capture", []).append(
                    (
                        layer,
                        [
                            # the OWNER'S COLUMN of each tensor: a token's features are contiguous (dim0 is
                            # the contiguous dim), so each of these is one copy
                            ("x0", xcol, probe),
                            ("x1", xcol1, probe),
                            # NO coefficient probe: a (T, 24) table's lanes are strided by T, so a 24-float
                            # copy reads lane 0's tokens and can report live-looking values from a dead path.
                            # The head's `cp4_col_graph` gather is the only honest reader of one token's lanes.
                            # the attention's partial (what the route applies) and the ffn's (what the NEXT
                            # layer's attention applies)
                            ("pa", pcol, part),
                            ("pf", pcolf, part),
                            # the attention's raw output at the same column
                            ("o", ocol, part),
                            # slice 0's attention partial, so the owner's slice has a reference in one boot
                            ("p0", sl("p_attn0", 0, cfg.hidden_size) + 4 * cfg.hidden_size * orow, part),
                            # the staging's FIRST STORED page (page 1: the store writes pages 1..4, page 0
                            # holds the seam's 128 positions), so this is the keys the gather reads
                            ("k", b["win_lin"] + 129 * C4.KV_ROW_BYTES, page),
                            # the collapse's downstream, at the owner's column: q (bf16) and the token
                            # quantization (fp8)
                            ("q", qcol, qcol_bytes),
                            ("xq", xqcol, xq_bytes),
                            # COLUMN 0 of slice 0 through this layer's chain: the residual entering the
                            # attention, the attention's own residual, its partial, and the combine's output
                            ("x0c0", sl("x0", 0, 4 * cfg.hidden_size), probe),
                            ("x1c0", sl("x1", 0, 4 * cfg.hidden_size), probe),
                            ("pac0", sl("p_attn0", 0, cfg.hidden_size), part),
                            ("pfc0", sl(f"p_ffn{layer % 2}", 0, cfg.hidden_size), part),
                        ],
                        
                        [
                            # ONE destination a source, in order: the coefficient probe is gone, so its
                            # destination must go too (9 sources and 10 destinations shifted every probe from
                            # index 2 on and dropped the last)
                            b["cap_x0"] + probe * layer,
                            b["cap_x1"] + probe * layer,
                            b["cap_pa"] + part * layer,
                            b["cap_pf"] + part * layer,
                            b["cap_o"] + part * layer,
                            b["cap_p0"] + part * layer,
                            b["cap_k"] + page * layer,
                            b["cap_q"] + qcol_bytes * layer,
                            b["cap_xq"] + xq_bytes * layer,
                            b["cap_x0c0"] + probe * layer,
                            b["cap_x1c0"] + probe * layer,
                            b["cap_pac0"] + part * layer,
                            b["cap_pfc0"] + part * layer,
                        ],
                    )
                )
                # THE SLOT SOFTMAX'S OWN STATISTICS, a layer a slot: `cap_mx`/`cap_ls` are the (Mp, S) max and
                # sum the slot graph writes, and the shared buffers hold only the LAST layer's, so a per-layer
                # copy is the only way to compare layer 0's attention against the ordinary arm's. The token at
                # the owner's column sits in slot `row // 64` at lane `(row % 64) * heads`, `heads` lanes.
                # THE STAGING PAGE THE OWNER'S WINDOW LIVES IN, a layer a slot: columns 384..511 are page 4,
                # rows 516..643, plus its scale row 644 (`stage_rows`' own arithmetic). A per-layer copy is the
                # only way to compare LAYER 0's keys -- later layers overwrite the page.
                for _pg, _nm in ((3, "cap_p3_l"), (4, "cap_p4_l")):
                    prog.setdefault("capture", []).append(
                        (
                            layer,
                            [(_nm, b["win_lin"] + _pg * 129 * C4.KV_ROW_BYTES,
                              129 * C4.KV_ROW_BYTES)],
                            [b[_nm] + 129 * C4.KV_ROW_BYTES * layer],
                        )
                    )
                _s = _owner.local % C4.R
                _lane = 4 * ((_s // 64) * (cfg.num_attention_heads * 64) + (_s % 64) * cfg.num_attention_heads)
                prog.setdefault("capture", []).append(
                    (
                        layer,
                        [("o_l", b["cap_slot_o"] + 4 * cfg.head_dim * cfg.num_attention_heads * orow,
                          4 * cfg.head_dim),
                         ("ola0_l", b["cap_ola0_full"] + 4 * cfg.o_lora_rank * orow,
                          4 * cfg.o_lora_rank),
                         ("cat_l", b["cap_cat_full"] + 4 * cfg.o_lora_rank * cfg.o_groups * orow,
                          4 * cfg.o_lora_rank * cfg.o_groups),
                         ("q8_l", b["cap_q8_full"]
                          + (-(-(cfg.o_lora_rank * cfg.o_groups) // 256) * 256) * orow,
                          -(-(cfg.o_lora_rank * cfg.o_groups) // 256) * 256)],
                        [b["cap_o_l"] + 4 * cfg.head_dim * layer,
                         b["cap_ola0_l"] + 4 * cfg.o_lora_rank * layer,
                         b["cap_cat_l"] + 4 * cfg.o_lora_rank * cfg.o_groups * layer,
                         b["cap_q8_l"]
                         + (-(-(cfg.o_lora_rank * cfg.o_groups) // 256) * 256) * layer],
                    )
                )
                _cc = owner.local % C4.R + C4.R  # this rank's slice 1, row 511
                # THE COMBINE'S OUTPUTS ARE NOT READY AT THE ATTENTION SECTION. The per-layer captures ride
                # the last slice's `attn` section, which is BEFORE this layer's route, MoE and combine -- so a
                # capture of `moe_recv`/`sh`/`sh_s`/`p_ffn` there reads the PREVIOUS layer's (measured: the
                # same |sh| 63.0048 in two boots that changed the shared expert's scaling, i.e. a value no
                # layer of this round produced). These ride the `combine` section instead.
                prog.setdefault("combine_capture", []).append(
                    (
                        layer,
                        [("moe_l", b["moe_recv"] + 4 * cfg.hidden_size * _cc, 4 * cfg.hidden_size),
                         ("sh_l", b["sh"] + 2 * cfg.hidden_size * _cc, 8 * cfg.hidden_size),
                         ("shs_l", b["sh_s"] + 4 * _cc, 16),
                         ("pf_l", sl(f"p_ffn{(layer + 1) % 2}", owner.slice, cfg.hidden_size)
                          + 4 * cfg.hidden_size * orow, 4 * cfg.hidden_size)],
                        [b["cap_moe_l"] + 4 * cfg.hidden_size * layer,
                         b["cap_sh_l"] + 8 * cfg.hidden_size * layer,
                         b["cap_shs_l"] + 16 * layer,
                         b["cap_pf"] + 4 * cfg.hidden_size * layer],
                    )
                )
                if layer == 0 and self._cp4_capture:
                    # ONE layer's SwiGLU'd activation and its per-slot scales, whole: the probe indexes the
                    # capture token's six slots out of it with `bm`. Sizes from the graph's own paged shape.
                    from resin_models_gaudi.glm5_3_flash.layers import (
                        paged_shape as _psq,
                    )

                    _hq_w = cfg.moe_intermediate_size // self.nranks
                    _hq_S = _psq(G, cfg.num_experts_per_token,
                                 cfg.num_routed_experts, min_ps=128)[2]
                    prog.setdefault("combine_capture", []).append(
                        (
                            layer,
                            # `bm` with them: the assignment changes per layer, so the slots read at the end
                            # of the round belong to the LAST layer and index the wrong rows of layer 0's
                            # capture (three of six were empty, which is what a layer mismatch looks like)
                            [("hq", b["dbg_hq"], _hq_w * _hq_S), ("hsl", b["dbg_hsl"], 4 * _hq_S),
                             ("bm0", b["dbg_bm"], 4 * 64 * G),
                             ("gidx0", b["dbg_gidx"], 4 * _hq_S),
                             ("moe_x0", b["moe_x"], cfg.hidden_size * G),
                             ("moe_xs0", b["moe_xs"], 4 * G),
                             ("moe_ids0", b["moe_ids"], 4 * 64 * G),
                             ("moe_wts0", b["moe_wts"], 4 * 64 * G),
                             ("moe_acc0", b["moe_acc"], 2 * cfg.hidden_size * G)],
                            [b["cap_hq"], b["cap_hsl"], b["cap_bm0"], b["cap_gidx0"],
                             b["cap_moe_x"], b["cap_moe_xs"], b["cap_moe_ids"], b["cap_moe_wts"],
                             b["cap_moe_acc"]],
                        )
                    )
                # the two coefficient tables the layer produced, whole (lane-major, so a column is strided):
                # pre_mix0 is the ATTENTION's c_out (what the route's post-mix reads) and pre_mix1 the
                # ROUTE's (what the next layer's attention and engram read)
                for _nm, _dst in (("c0_l", b["cap_c0_l"]), ("c1_l", b["cap_c1_l"])):
                    prog.setdefault("capture", []).append(
                        (
                            layer,
                            [(_nm, b["pre_mix" + _nm[1]] + 4 * COEF_LANES * C4.R * owner.slice,
                              4 * COEF_LANES * C4.R)],
                            [_dst + 4 * COEF_LANES * C4.R * layer],
                        )
                    )
                for _which, _src, _dst in (
                    ("mx", b["cap_mx"], b["cap_mx_l"]),
                    ("ls", b["cap_ls"], b["cap_ls_l"]),
                ):
                    prog.setdefault("capture", []).append(
                        (
                            layer,
                            [(_which, _src + _lane, 4 * cfg.num_attention_heads)],
                            [_dst + 4 * cfg.num_attention_heads * layer],
                        )
                    )
                # the invariant, at build time: every capture copy fills exactly one slot of its buffer, so a
                # count and a stride that disagree (or a slot that does not fit) is named here and not on the
                # card as an overrun into the next allocation.
                sizes = {
                    "x0": (probe, "cap_x0"), "x1": (probe, "cap_x1"),
                    "pa": (part, "cap_pa"), "pf": (part, "cap_pf"), "o": (part, "cap_o"),
                    "p0": (part, "cap_p0"), "k": (page, "cap_k"), "q": (qcol_bytes, "cap_q"),
                    "xq": (xq_bytes, "cap_xq"),
                    # the column-0 probes: a second column of the residual and the two partials there
                    "x0c0": (probe, "cap_x0c0"), "x1c0": (probe, "cap_x1c0"),
                    "pac0": (part, "cap_pac0"), "pfc0": (part, "cap_pfc0"),
                    # the slot softmax's per-layer statistics at the owner's column
                    "mx": (4 * cfg.num_attention_heads, "cap_mx_l"),
                    "ls": (4 * cfg.num_attention_heads, "cap_ls_l"),
                    "o_l": (4 * cfg.head_dim, "cap_o_l"),
                    "ola0_l": (4 * cfg.o_lora_rank, "cap_ola0_l"),
                    "cat_l": (4 * cfg.o_lora_rank * cfg.o_groups, "cap_cat_l"),
                    "q8_l": (-(-(cfg.o_lora_rank * cfg.o_groups) // 256) * 256, "cap_q8_l"),
                    "moe_l": (4 * cfg.hidden_size, "cap_moe_l"),
                    "sh_l": (8 * cfg.hidden_size, "cap_sh_l"),
                    "shs_l": (16, "cap_shs_l"),
                    "pf_l": (4 * cfg.hidden_size, "cap_pf"),
                    "c0_l": (4 * COEF_LANES * C4.R, "cap_c0_l"),
                    "c1_l": (4 * COEF_LANES * C4.R, "cap_c1_l"),
                    "p4": (129 * 512, "cap_p4_l"),
                    "p3": (129 * 512, "cap_p3_l"),
                }  # fmt: skip
                for which, _src, count in prog["capture"][-1][1]:
                    stride, name = sizes[which]
                    if count != stride:
                        raise RuntimeError(
                            f"CP4 capture probe {which!r} copies {count} bytes into a {stride}-byte slot"
                        )
                    if stride * self.n_layers > self.cp4.buf_size.get(name, 0):
                        raise RuntimeError(
                            f"CP4 capture buffer {name!r} holds {self.cp4.buf_size.get(name, 0)} bytes but "
                            f"{self.n_layers} slots of {stride} need {stride * self.n_layers}"
                        )
            # 2b-bis. the ring publication for this layer: after its slices have stored their keys, copy the
            # round's tail page out of the staging into this LAYER's arena window page (`win_page_row`).
            # `prog["publish"]` is filled by `_cp4_geometry` -- the copies are the round's (its tail's page and
            # row count), and whether they exist at all is the round's block table (nothing is published when
            # no window page is bound, and then a continuation round refuses at its prior copy).
            # 2c. the global routed MoE: ONE packed gather (pack -> allgather -> unpack), the tiles, one
            # reduce-scatter. The four tables were four all-gathers (160 a round, 79 % of the round's
            # collectives); packed they are one (40 a round, ~78 ms saved). The unpack writes the SAME four
            # buffers at the SAME rank-major offsets the four gathers wrote, so the routed launch reads
            # byte-identical inputs. The gather's count is in f32 ELEMENTS (the runtime's allgather is f32):
            # the packed payload's bytes / 4. `moe_ag_plan` is the one implementation of the offsets.
            _pack, _psizes, _offs = C4.moe_ag_plan(tp, cfg.hidden_size, self.nranks)
            _srcs, _sizes, _dsts = [], [], []
            for _k, _src in enumerate((b["cp4_xq"], b["cp4_xs"], b["cp4_ids"], b["cp4_wts"])):
                _srcs.append(_src)
                _sizes.append(_psizes[_k])
                _dsts.append(b["moe_pack"] + _offs[_k])
            _usrc, _usize, _udst = [], [], []
            for _r in range(self.nranks):
                for _k, _dst in enumerate((b["moe_x"], b["moe_xs"], b["moe_ids"], b["moe_wts"])):
                    _usrc.append(b["moe_gather"] + _r * _pack + _offs[_k])
                    _usize.append(_psizes[_k])
                    _udst.append(_dst + _r * _psizes[_k])
            prog["moe_ag"][layer] = [
                ("copy_multi", "moe_ag_pack", (_srcs, _sizes, _dsts)),
                ("allgather:moe_all", (b["moe_pack"], b["moe_gather"], _pack // 4)),
                ("copy_multi", "moe_ag_unpack", (_usrc, _usize, _udst)),
            ]
            prog["moe"][layer] = self._op(
                self.r["cp4/routed", G], layer,
                {"meta": self._cp4_moe_meta[tp], "cp4_xq": b["moe_x"], "cp4_xs": b["moe_xs"],
                 "cp4_ids": b["moe_ids"], "cp4_wts": b["moe_wts"], "cp4_moe_acc": b["moe_acc"],
                 "cp4_zero_b": b["cp4_zero_b"], "cp4_zero": b["cp4_zero"],
                 "cp4_dbg_gidx": b["dbg_gidx"], "cp4_dbg_bm": b["dbg_bm"],
                 "cp4_dbg_cntm": b["dbg_cntm"], "cp4_dbg_po": b["dbg_po"], "cp4_dbg_pe": b["dbg_pe"],
                 "cp4_dbg_hq": b["dbg_hq"], "cp4_dbg_hsl": b["dbg_hsl"]},
            )  # fmt: skip
            # ONE reduce-scatter of the round's whole accumulator: Wright's (features, tokens) tensors are
            # TOKEN-major (dim0 is the contiguous one -- `mhc_pre.c` reads 64 consecutive features at {s*H+i, t},
            # and the reference's own pf_t2(H, R_glob) declares the same layout), so the scatter's chunks ARE
            # the ranks' token ranges and each rank keeps its own slice of the MoE output
            prog["moe_rs"][layer] = ("reduce_scatter:moe_out", (b["moe_acc"], b["moe_recv"], tp * cfg.hidden_size))
            for slice_ in range(n_slices):
                if self._cp4_capture:
                    print(
                        f"[cp4add] rank {self.rank} layer {layer} slice {slice_} "
                        f"p_out {sl(f'p_ffn{(layer + 1) % 2}', slice_, cfg.hidden_size):#x} "
                        f"p_ffn0 {b['p_ffn0']:#x} p_ffn1 {b['p_ffn1']:#x} "
                        f"moe_recv {sl('moe_recv', slice_, cfg.hidden_size):#x}",
                        flush=True,
                    )
                if slice_ == 0:
                    # ONE combine a layer over both slices' contiguous columns (T = tp): see `_cp4_graphs`
                    prog["combine"][(layer, 0)] = self._op(
                        self.r["cp4/add", tp], layer,
                        {"cp4_moe_recv": sl("moe_recv", 0, cfg.hidden_size, 2),
                         "cp4_one_c": b["moe_one_c"], "cp4_one_s": b["moe_one_s"],
                         "cp4_identity": b["moe_identity"], "cp4_one_w": b["moe_one_w"],
                         "cp4_sh": sl("sh", 0, cfg.hidden_size, 2), "cp4_sh_s": sl("sh_s", 0, 1),
                         "p_out": sl(f"p_ffn{(layer + 1) % 2}", 0, cfg.hidden_size)},
                    )  # fmt: skip
                else:
                    prog["combine"][(layer, slice_)] = None
        # 3. the head for the OWNER's last real column: the owner's column is broadcast to every rank into a
        # one-column buffer, the head runs on it, and its logits slice is all-gathered into the compact buffer
        # the sampler reads. The owner's column is a host-computed address: every rank knows which rank, which
        # slice and which row holds the round's last real token.
        owner = _owner
        # a token's features ARE contiguous (dim0 is the contiguous dim), so the owner's column is a copy;
        # both addresses are affine in R_OWNER_COL = owner.slice * R + owner.local % R
        owner_x = C4.scaled(b["x0"], C4.R_OWNER_COL, 4 * 4 * cfg.hidden_size)
        owner_p = C4.scaled(b[f"p_ffn{self.n_layers % 2}"], C4.R_OWNER_COL, 4 * cfg.hidden_size)
        # a coefficient table is lane-major, so the owner's 24 lanes are strided: gather the row
        prog["head_col"] = self._op(
            self.r["cp4/col"], None,
            {"c": C4.scaled(b["pre_mix1"], C4.R_OWNER_SLICE, 4 * COEF_LANES * R),
             "cols": b["owner_col"], "c_out": b["col_c"]},
        )  # fmt: skip
        # THE BROADCAST ROOTS ARE THE ROUND'S OWNER RANK: `_cp4_geometry` writes them. The template carries 0,
        # and the payloads are `(send, recv, count, root)` so the root is the last field.
        prog["head_bcast"] = [
            ("broadcast:last_x", (owner_x, b["head_x"], 4 * cfg.hidden_size, 0)),
            ("broadcast:last_p", (owner_p, b["head_p"], cfg.hidden_size, 0)),
            ("broadcast:last_c", (b["col_c"], b["head_c"], COEF_LANES, 0)),
        ]
        prog["head"] = self._op(
            self.r["cp4/head"], None,
            {"X": b["head_x"], "c": b["head_c"], "p": b["head_p"],
             "X_out": b["x1"], "logits": self.logits},
        )
        prog["head_gather"] = (
            "allgather:logits",
            (self.logits, self.logits_all, self.d.vocab),
        )
        # the dynamic (register) bindings of the whole op list: the round's register file resolves them, so
        # they are the template's and not the round's (`_cp4_geometry` hands the list on)
        prog["dyn"] = self._cp4_dyn or []
        self._cp4_dyn = None
        if _pp[0]:
            import sys as _sys
            import time as _time

            _pp[2] = _time.perf_counter()
            print(
                f"[cp4prog] tp {tp} TEMPLATE setup {1e3 * (_pp[1] - _pp[0]):7.1f} ms  "
                f"layers {1e3 * (_pp[2] - _pp[1]):7.1f} ms  slices {n_slices}",
                file=_sys.stderr,
                flush=True,
            )
        return prog

    def _cp4_geometry(self, tmpl: dict, rnd: C4.Round) -> dict:
        """One round's program from the geometry-independent template: a shallow copy with the round's fields.

        WHAT IS THE ROUND'S, and nothing else: the round itself; the window copies (rank 0's slice 0 has none at
        ``start_pos`` 0, and a continuation's prior copy is the round's own start); the tail pad (a round whose
        last page spans the owner's slice, which never happens); the publication (the round's tail page's row
        count) and the compressed-history scatter (the round's page count); the seam collectives' payloads (a
        compressed seam's destination page, the window seam, the pending record's root and whether an odd round
        leaves one); and the head's broadcast roots (the owner's rank). Everything else -- every op, its recipe
        and every address in it -- is the template's.
        """
        prog = dict(tmpl)
        prog["rnd"] = rnd
        # the window seam of the round: one copy a (layer, slice), and the gather's payload
        seam_ = C4.window_seam(rnd, self.rank)
        prog["win_copy"] = {
            (layer, slice_): seam_.copies[slice_]
            for layer in range(self.n_layers)
            for slice_ in range(rnd.n_slices)
        }
        # the tail pad: empty unless the round's last page spans the owner's slice boundary (never, see
        # `Round.tail_spans_slices`), so it is computed once per slice and only kept when non-empty
        pads = {
            slice_: C4.tail_pad_copies(rnd, slice_, rnd.slice_real(self.rank, slice_))
            for slice_ in range(rnd.n_slices)
        }
        if any(pads.values()):
            prog["pad"] = {
                (layer, slice_): pads[slice_]
                for layer in range(self.n_layers)
                for slice_ in range(rnd.n_slices)
                if pads[slice_]
            }
        # the seam collectives, one list a layer
        kv_sources = C4.kv_source_layers(self.cfg, self.n_layers)
        seam: dict = {}
        for layer in range(self.n_layers):
            base = tmpl["seam"][layer]
            owner = layer in kv_sources
            ratio = self._ratio(layer)
            cols: list = []
            if owner:
                cols.append(("allgather:compressed", C4.comp_seam(rnd, layer, ratio)))
                if ratio > 1 and self.cp4.pending_block is not None:
                    cols.append(
                        (
                            "broadcast:compressor_state",
                            (rnd.owner.rank, self.geo.pending_owners.index(layer)),
                        )
                    )
            cols.append(("allgather:window", seam_))
            seam[layer] = {**base, "collectives": cols}
        prog["seam"] = seam
        # the compressed-history scatter, after the last KV source's seam
        prog["hist_publish"] = (
            C4.history_copies(rnd, self.geo, self.cp4.buf["comp_pool_bytes"])
            if getattr(self.cp4, "hist_block_rows", None) is not None
            else []
        )
        # THE POOL'S PREFIX IS SEEDED PER ROUND BY THE RUNNER, NOT HERE: the seed's descriptors name the round's
        # own start_pos and its own plan's history blocks, and this dict is built once per GEOMETRY key
        # `(tp, n_real, min(start_pos, 128), owner.rank)` -- a seed baked here would be reused by a later round
        # or a later request with a different prefix (the exact bug it exists to fix). See
        # `DeepSeekV41GaudiRunner._cp4_seed_pool`.
        # Each slice's OWN full pages before the round's final page, published right after THAT slice's
        # attention (before the next slice's store overwrites `win_lin`). The owner's final page stays in
        # `prog["publish"]` below, read from the seam's gathered block (`win_src`).
        win_bound = getattr(self.cp4, "win_page_rows", None) is not None
        prog["win_publish"] = {
            (layer, sl): (C4.window_page_copies(rnd, self.rank, sl) if win_bound else [])
            for layer in range(self.n_layers)
            for sl in range(rnd.n_slices)
        }
        # the ring publication, one list a layer (the copies are the same for every layer: the destination's
        # layer row is the `R_WIN_PUB` register's, and `win_page_row` is what says whether one exists at all)
        copies = C4.publish_copies(rnd)
        prog["publish"] = {}
        for layer in range(self.n_layers):
            page = (
                self.cp4.win_page_row(layer, publish=True)
                if hasattr(self.cp4, "win_page_row")
                else None
            )
            prog["publish"][layer] = copies if page is not None else []
            if self._cp4_capture and layer < 2:
                # WHICH rows this round publishes: the round's own tail page, its rows 0 .. n-1 (the page is
                # LEFT-aligned by position) and the page's scale row
                print(
                    f"[cp4pub] rank {self.rank} L{layer} start {rnd.start_pos} real_end {rnd.real_end} "
                    f"page_row {page} copies "
                    + " ".join(
                        f"({k},{src // C4.KV_ROW_BYTES}r->{dst // C4.KV_ROW_BYTES}r,{nb}B)"
                        for k, src, dst, nb in copies
                    ),
                    file=__import__("sys").stderr,
                    flush=True,
                )
        # the head's broadcast roots: the round's owner rank
        prog["head_bcast"] = [
            (name, (payload[0], payload[1], payload[2], rnd.owner.rank))
            for name, payload in tmpl["head_bcast"]
        ]
        prog["dyn"] = tmpl["dyn"]
        return prog

    def _cp4_weights(self, layer: int) -> dict[str, int]:
        """The CP4 graphs' weight bindings: the REPLICATED arena, not this rank's TP4 shards.

        Every full-width graph binds these by address, because `_op` would otherwise find this rank's
        `l{layer}.wo_a.{g}` (its own two groups) and leave the other six unbound -- the full-width
        attention wants all eight.
        """
        cp4 = self.cp4
        here = cp4.bindings.offsets["wo_a.groups_here"]
        wo_b = cp4.weight(layer, "wo_b")
        # BYTES: the shard's rows (o_lora per group, two groups a rank) times the output width, one byte an
        # FP8 value. (It was the row count alone, so the four blocks were bound 2048 BYTES apart and Synapse
        # refused the launch with status 30 -- overlapping sections.)
        wo_b_block = (
            self.cfg.o_lora_rank
            * (self.cfg.o_groups // self.nranks)
            * self.cfg.hidden_size
        )
        out = {
            # wo_b as its four TP4 shards, so the graph can take the product in K = 2048 blocks. The row
            # scale is one vector for the WHOLE o_lora (the loader derives it from the full row), so every
            # block binds the same `wo_b.s`.
            **{f"wo_b.{r}": wo_b + r * wo_b_block for r in range(self.nranks)},
            # each block gets its OWN address for the row scales: the four are identical (the loader derives
            # the scale from the full row, and the gather put one copy a rank), and binding four names to one
            # address makes Synapse refuse the launch as two overlapping sections (status 30)
            **{
                f"wo_b.{r}.s": cp4.weight(layer, "wo_b.s") + r * 4 * self.cfg.hidden_size
                for r in range(self.nranks)
            },
            "wq_b": cp4.weight(layer, "wq_b"),
            "wq_b.s": cp4.weight(layer, "wq_b.s"),
            "wo_b": cp4.weight(layer, "wo_b"),
            "wo_b.s": cp4.weight(layer, "wo_b.s"),
            "attn_sink": cp4.weight(layer, "attn_sink"),
            "sh_w13": cp4.weight(layer, "sh_w13"),
            "sh_w13.s": cp4.weight(layer, "sh_w13.s"),
            "sh_w2": cp4.weight(layer, "sh_w2"),
            "sh_w2.s": cp4.weight(layer, "sh_w2.s"),
        }
        for g in range(self.cfg.o_groups):
            out[f"wo_a.{g}"] = cp4.wo_a(layer, g)
            out[f"wo_a.{g}.s"] = (
                cp4.layer(layer)
                + cp4.bindings.offsets[f"wo_a.{g % here}.s"]
                + (g // here) * self.cfg.o_lora_rank * 4
            )
        return out

    def _cp4_ix_ops(
        self, s: Shape, ratio: int, layer: int, owner: int, head: dict, slice_: int = 0, tbl=None
    ) -> list:
        """The index chain of one CP4 slice: the ORDINARY rows arm's score launches and its selections at
        ``T = R``, which the ordinary path already builds and every index gate already covers.

        The rows arm runs one *column chunk* at a time (its slab is one chunk wide), so the launches are every
        chunk's scores followed by that chunk's selection -- the order the ordinary program walks. The index
        math does not depend on how many heads this rank holds, and its listing record carries ``d.heads``;
        the CP4 attention runs 64 heads locally but the index chain must keep the ordinary ``Dims`` or the
        record would carry the wrong column. So there is no CP4-specific index recipe at all.
        """
        tb, base = self.tables[s], self.table
        addr = tbl if tbl is not None else (lambda n: base + tb.off[n])
        # the round's listed rows are absolute pool rows, so the owner's arena offset must NOT be added
        tail = {"cmp_blocks": addr(f"cmp_blocks{ratio}"), "cmp_loff": self._cp4_loff0}
        # the score body reads its keys from the ARENA input, which for a round is the replicated pool
        ops = self._ix_ops(
            s, ratio, layer, owner,
            {**head, "arena": C4.pool_of(self, layer)},
            tail, addr, tbl, slice_, self._cp4_loff0,
            lambda key: self.r[("cp4/", *key)],
        )
        # EVERY column chunk, in order. The rows arm's slab holds ONE chunk (`ix_slab_cols`), so a slice of R
        # columns runs `ix_col_chunks(R)` chunks that SHARE the slab: chunk c's selection must run before
        # chunk c+1's first score launch, exactly the order the ordinary program walks (`_step_program`'s
        # `ixchunks` branch). Taking only `ops["ixp"]`/`ops["ixsel"]` took the LAST chunk -- at R=512 and
        # `ix_slab_cols`=128 that is columns 384..511 alone, so columns 0..383 of every compressed layer kept
        # the previous layer's listing and selected the wrong keys.
        # THE SCORE GROUPS ARE TAKEN, NOT UNROLLED: the chain is built for the whole capacity (32 ratio-1
        # groups, 16 ratio-2), and the round's last column sees only `visible_groups` of them (the register
        # `C4.R_IX1`/`R_IX2`, set per round). Emitting them as a `take` group -- the same control the ordinary
        # step program uses (`native.take(_R_IX[ratio])`) -- keeps the program shape constant across depths
        # and launches only the visible tiles: 1664 score launches/round became 104 at 20k, 688 at 200k.
        # THE SELECTION IS A TWO-ARM `select` (plain / candidate-pruned), the ordinary program's own control
        # (`_step_program`'s `ixchunks` branch): the round's `C4.R_PFSEL[ratio]` register, written per round
        # from the visible tiles (``C4.prefilter_flag``: 0 below 16 tiles, 1 from 32768 visible keys), picks
        # the arm at run time. The program shape stays constant across depths; at 20k every round's flag is 0,
        # so the plain launch runs and the path is bit-identical to before.
        reg = C4.R_IX1 if ratio == 1 else C4.R_IX2
        out: list = []
        chunks = ops.get("ixchunks")
        if chunks:
            for scores, plain_sel, pf_sel in chunks:
                out.append(("take", reg, list(scores)))
                if plain_sel is not None:
                    if pf_sel is not None and ratio in C4.R_PFSEL:
                        out.append(
                            ("select", [(C4.R_PFSEL[ratio], 2)], [0, 1], [[plain_sel], [pf_sel]])
                        )
                    else:
                        out.append(plain_sel)
            if os.environ.get("RESIN_DS41_CP4_DEBUG"):
                # WHERE the chain writes, and how many launches it takes: the round's listing came back empty
                # for four boots and every reader I wrote for it was wrong, so print the writer's own binding.
                _sel = chunks[0][1]

                def _launches(item) -> int:
                    if not isinstance(item, tuple):
                        return 1
                    if item[0] == "take":
                        return len(item[2]) + 1
                    return sum(len(arm) for arm in item[3]) + 1

                print(
                    f"[cp4ix] rank {self.rank} L{layer} slice {slice_} ratio {ratio}: "
                    f"{sum(_launches(x) for x in out)} launches, {len(chunks)} chunks; "
                    f"sel ix_list {_sel.addresses[_sel.index('ix_list')]:#x} "
                    f"ix_lslots {_sel.addresses[_sel.index('ix_lslots')]:#x} "
                    f"ix_vis {_sel.addresses[_sel.index('ix_vis')]:#x} "
                    f"| io ix_list {self.io['ix_list']:#x} ix_lslots {self.io['ix_lslots']:#x} "
                    f"| score {chunks[0][0][0].addresses[chunks[0][0][0].index('ix_score')]:#x} "
                    f"| recipe {_sel.recipe.name} ix_list {_sel.recipe.persistent['ix_list'].nbytes}B "
                    f"ix_score {_sel.recipe.persistent['ix_score'].nbytes}B "
                    f"| score recipe {chunks[0][0][0].recipe.name} "
                    f"{chunks[0][0][0].recipe.persistent['ix_score'].nbytes}B",
                    file=__import__("sys").stderr,
                    flush=True,
                )
            return out
        return [("take", reg, list(ops.get("ixp") or []))] + (
            [ops["ixsel"]] if ops.get("ixsel") else []
        )

    def _refresh_consts(self) -> None:
        """Allocate the constant inputs any recipe needs that is not there yet.

        ``_compile`` sizes them from the ordinary recipes; the CP4 family uses constants the ordinary path
        never does (the window attention's ``rope_s64``/``rope_b64`` for 64 heads), so it runs again after the
        CP4 compile. Every one is a ones or a zeros buffer of its largest use.
        """
        sizes: dict[str, int] = {}
        for recipe in self.r.values():
            for n, t in recipe.persistent.items():
                if n.startswith(("rope_b", "rope_s", "rope_lp")) or n in (
                    "one",
                    "dep",
                    "ix_none",
                    "rope_pages",
                ):
                    sizes[n] = max(sizes.get(n, 0), t.nbytes)
        for n, nbytes in sizes.items():
            if n in self.consts:
                continue
            a = np.ones if n.startswith("rope_b") or n == "one" else np.zeros
            self.consts[n] = self._malloc(max(256, nbytes))
            self.device.h2d(self.consts[n], a(max(256, nbytes) // 4, np.float32))

    def _cp4_check_binds(self, recipe, bound: dict[str, int]) -> None:
        """Refuse a binding whose recipe-declared tensor does not fit inside the CP4 buffer it lands in.

        A section's byte size is its tensor's declared shape, and Synapse only checks that the section's range
        is on the card -- not that it fits the buffer the host meant. A buffer sized for one column where the
        graph declares T of them therefore overruns its neighbour and surfaces as "two sections overlap"
        (status 30) at a recipe whose name says nothing about the cause. This names it instead.
        """
        # BOTH span sets: the CP4 buffers (`_cp4_buf_sizes`) and EVERY allocation (`_spans`, which
        # `_malloc` records). The CP4 set alone misses the `_cp4_const` buffers (the identity route table, the
        # ones factors, `cp4_loff0`, `moe_meta`) and every ordinary buffer the round also binds -- `logits`,
        # `logits_all`, the `io[...]` tables, `state`, the step image -- so a section overrunning one of those
        # was silently unchecked. A duplicate span is harmless: the first match wins.
        if not self._span_table():
            return
        for name, address in bound.items():
            tensor = recipe.persistent.get(name)
            if tensor is None:
                continue
            hit = self._span_of(address)
            if hit is not None:
                start, stop = hit
                if address + tensor.nbytes > stop:
                    named = self.cp4.buf if self.cp4 is not None else {}
                    owner = next(
                        (n for n, a in named.items() if a == start), f"{start:#x}"
                    )
                    raise RuntimeError(
                        f"{recipe.name}: {name} declares {tensor.nbytes} bytes "
                        f"({tensor.shape} dtype {tensor.dtype}) but is bound {address - start} bytes into the "
                        f"buffer '{owner}', which is only {stop - start} -- {tensor.nbytes} "
                        "do not fit. A section that runs past its buffer overlaps its neighbour, which "
                        "Synapse reports as two overlapping sections (status 30)."
                    )

    def _ledger_field(self, reading: str, field: str) -> int:
        """A ledger reading's field, or 0 when that point has not been recorded yet (the CP4 compile records
        its point before the arena's readings exist)."""
        found = self.ledger.by_name(reading)
        return 0 if found is None else int(getattr(found, field) or 0)

    def _span_table(self):
        """The allocation spans, sorted by start, cached until the allocation count changes.

        `_cp4_check_binds` used to scan every span for every binding of every op: ~25-35 M Python iterations
        per CP4 round program (measured `[cp4prog] layers` 920 ms). The spans are disjoint allocations, so a
        bisect on the starts is exact and O(log n)."""
        spans_obj = getattr(self, "_spans", ()) or ()
        cp4_obj = getattr(self, "_cp4_spans", ()) or ()
        key = (id(spans_obj), len(spans_obj), id(cp4_obj), len(cp4_obj))
        cached = getattr(self, "_span_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        merged = list(getattr(self, "_cp4_spans", None) or ()) + list(
            getattr(self, "_spans", None) or ()
        )
        merged.sort()
        starts = [s for s, _ in merged]
        self._span_cache = (key, merged, starts)
        return merged

    def _span_of(self, address: int):
        """The allocation span holding ``address`` (bisect over sorted starts), or None."""
        table = self._span_table()
        if not table:
            return None
        _, merged, starts = self._span_cache
        i = bisect.bisect_right(starts, address) - 1
        if i >= 0 and address < merged[i][1]:
            return merged[i]
        return None

    def _cp4_const(self, array: np.ndarray) -> int:
        a = np.ascontiguousarray(array)
        address = self._malloc(max(256, -(-a.nbytes // 256) * 256))
        self.device.h2d(address, a)
        return address

    def _cp4_graphs(self) -> dict[tuple, object]:
        """The CP4 prefill's OWN recipes, keyed with a ``cp4/`` prefix so nothing collides with the ordinary
        prefill's.

        Only four families are new: the full-64-head attention of a slice, the per-slice compressor into the
        send staging, the ffn sub-layer's route half and its combine, and the routed MoE over the round's
        global tokens. Everything else is REUSED from the ordinary path at ``T = R``: the embed, the engram,
        the head, and the whole index chain -- the index math does not depend on how many heads this rank
        holds, and its listing record carries ``d.heads``, so it must keep the ordinary ``Dims`` or the
        consumer would index the wrong column.
        """
        dev, cfg = self.device, self.cfg
        attn, shared, routed = self._cp4_dims()
        R = C4.R
        s = Shape(R, True)
        graphs: dict[tuple, object] = {}
        # the round's head runs on ONE column, and that column's ffn partial is COMPLETE on the owner (CP4 does
        # not shard the residual), so the head must not take the gathered arm -- `gather_tokens=0` makes its `p`
        # (H, 1) instead of (H, 1, ranks), which is what the broadcast fills
        graphs["cp4/head"] = L.head_graph(dev, replace(attn, gather_tokens=0), 1)
        graphs["cp4/route", R] = L.cp4_route_graph(dev, shared, R)
        # the round's INDEX SCORE family: the ordinary rows-arm builders at the replicated pool's block count.
        # The ordinary recipes declare the arena's count, so the pool cannot be bound to them (a section-size
        # mismatch), and their score body reads keys from that arena -- the round's scores must read its own
        # pool or the top-512 selects rows from the wrong KV even with the listed gather fixed.
        # The query block is the STEP's (`Shape.qb` = 128), NOT the window staging's 64-column slot: the score
        # launch's slots are the chunk's query blocks and its `Q` is one slot's column count, so a 64-column
        # block scored half of every block and `ix_tile_place` placed the other half out of unwritten memory.
        _pool_blocks = -(-((self.kmax // 128 + 2) * C4.PAIR_ROWS) // C4.ARENA_BLOCK_ROWS)
        for _r in (1, 2):
            for _key, _g in self.rows_arm_graphs(
                dev, attn, s, _r, _pool_blocks, rows_arm_query_block(s)
            ).items():
                graphs[("cp4/", *_key)] = _g
        # the owner's coefficient row, gathered (a (T, 24) table's lanes are strided)
        graphs["cp4/col"] = L.cp4_col_graph(dev, attn, R)
        # ONE combine a layer over the whole per-rank width (both slices, T = tp): the two slice launches ran
        # the same kernel twice on half the columns each (80 launches a round, 28 ms isolated at 20k); the
        # slices are contiguous columns in every buffer it reads, and `moe_identity`/`moe_one_w`/`moe_one_s`
        # are already sized `tp`. ONE GRAPH A ROUND GEOMETRY: a 2,048-token round combines 512 columns a rank,
        # not 1,024, and the graph declares its T (a 1,024-column graph over a 512-token round would read the
        # next slice's columns -- stale data -- and write them back into `p_ffn`, so the geometry's own graph
        # is the only honest one).
        for _tp in self.cp4_round_tps:
            graphs["cp4/add", _tp] = L.cp4_moe_add_graph(dev, attn, _tp)
        # THE ROUTED MoE, ONE GRAPH A ROUND GEOMETRY (`G = 4 * tp`): the global token set is the round's, so a
        # 2,048-token round routes 2,048 tokens, not 4,096. `min_page=128` (not the 64 default): at G = 2,048
        # the default's `2 * G * top / experts` = 64 picks PS = 64, which `paged_shape`'s own measurement
        # refuses for this expert geometry (PS 64 materialises the decoded weights in DRAM workspace, 4.6 GiB
        # and 5.17 ms a launch against 4.30 ms at PS 128); `min_page=128` keeps PS = 128 at BOTH widths (at
        # G = 4,096 it is what the default already chose, so the shipped graph is unchanged).
        for _tp in self.cp4_round_tps:
            graphs["cp4/routed", self.nranks * _tp] = L.cp4_routed_graph(
                dev, routed, self.nranks * _tp, min_page=128, capture=self._cp4_capture
            )
        # the compressor's send staging declares its block count (`ceil(stage_rows / ARENA_BLOCK_ROWS)`), and
        # the blocks are ONE at every round geometry (776 rows at tp=1024, 388 at tp=512), so the one graph
        # `cp4/cmp` serves both. Asserted rather than assumed: a geometry whose stage crosses a block boundary
        # would silently bind a stage one block short.
        _stage_blocks = {}
        for _tp in self.cp4_round_tps:
            _sr = C4.comp_seam(
                C4.Round(_tp, 0, self.nranks * _tp, self.nranks), 2, 1
            ).stage_rows(_tp)
            _stage_blocks[_tp] = -(-_sr // C4.ARENA_BLOCK_ROWS)
        if len(set(_stage_blocks.values())) != 1:
            raise RuntimeError(
                f"the CP4 compressor's send staging needs different arena block counts a round geometry "
                f"({_stage_blocks}): one `cp4/cmp` graph cannot serve them"
            )
        stage_rows = C4.comp_seam(
            C4.Round(self.cp4_tp, 0, self.nranks * self.cp4_tp, self.nranks), 2, 1
        ).stage_rows(self.cp4_tp)
        for ratio in (1, 2):
            graphs["cp4/cmp", R, ratio] = L.cp4_compress_graph(
                dev, attn, R, ratio=ratio, groups=R // ratio,
                state_rows=self.state_rows, stage_rows=stage_rows,
            )  # fmt: skip
        # The ratio-0 layers keep the SLOT-based graph (`cp4/attn`), one launch a slice: `slots` query slots
        # of `qb = 64` columns over a 640-key window, every slot reading the SAME five staging pages. The
        # compressed layers take the bounded stream (`cp4/out_tile` + `cp4/out_wo`, below), which gathers its
        # window block through the round's per-slice `win_pages` table (`cp4.stream_tables`): the round's
        # window IS the linear staging, and that table is what names its pages in absolute terms.
        slots, qb = R // 64, 64
        # the staging buffer's OWN block count, not the KV pool's: `arena` is a graph shape, and declaring the
        # pool's blocks made the section 7.7 GiB at an address 330 KiB long -- Synapse's out-of-range check
        # refused the launch (status 30)
        stage_blocks = -(-C4.WIN_STAGE_ROWS // C4.ARENA_BLOCK_ROWS)
        for layer in range(self.n_layers):
            ratio = self._ratio(layer)
            residual = self._attention_key(layer, s)[5]
            if not ratio:
                graphs["cp4/attn", layer] = L.attention_window_graph(
                    dev, attn, R, slots, C4.WIN_STAGE_KEYS, stage_blocks, residual=residual,
                    query_block=qb, dbg="cp4_dbg" if self._cp4_capture else "",
                    # the round's wo_b spans all eight groups (K = 8192) and that single fp8 GEMM does not
                    # execute on the card; four K = 2048 blocks, summed, is the same arithmetic on the width
                    # the ordinary arm has always run
                    kblocks=self.nranks,
                )  # fmt: skip
                continue
            # THE ROUND'S COMPRESSED LAYER IS TWO LAUNCHES, NOT ONE, BECAUSE THE INDEX CHAIN HAS TO RUN
            # BETWEEN THEM. The fused `attention_graph` passes `source=False`, so it never writes
            # `ix_q8`/`ix_qs`/`ix_w` -- and it gathers its LISTED compressed rows inside `after_collapse`, i.e.
            # BEFORE the round's index chain had run. So every compressed layer scored the pool with the
            # PREVIOUS step's index queries and attended a listing the PREVIOUS layer had produced: measured at
            # 4K, L2's `|p_attn|` was 46.7624 against the ordinary arm's 32.4680, and the error is invisible at
            # short context (the 640-key staging window and the sinks carry the answer, and top-512 covers
            # 12-100% of the compressed entries) while at 40K random scores drop the needle completely (0/8,
            # key never named, against 4/8 at 4K, 4/4 at 8K and 4/4 at 16K).
            #
            # `pre` with `source=True` is the ordinary path's own first launch: it computes the index queries
            # and writes the listing's inputs, plus this slice's `q_all` and the window store.
            # `window_attn=False`: `out` is the fused listed path (`_listed_fused`, which gathers its own
            # window blocks from the arena), so the pre-graph's window attention part (o1/m1/l1) is dead work
            # here exactly as it is on the ordinary path (model.py:3971) -- win_stored, a persistent output,
            # keeps the window store alive without a consumer.
            # `out` is the ordinary path's last launch: it gathers THIS slice's fresh `ix_list`/`ix_lslots`,
            # merges them with the window part and the sink, and runs wo_a and the four-block wo_b.
            graphs["cp4/pre", layer] = L.attention_pre_graph(
                dev, attn, R, slots, C4.WIN_STAGE_KEYS, stage_blocks, ratio=ratio,
                # `source` is the LAYER's, exactly as the ordinary path sets it: only an index-source layer
                # has `ix_wq_b`/`ix_wproj` in its weights, and only its listing is written; a compressed layer
                # that merely consumes a listing must not try to compute one.
                owner=False, source=layer in cfg.index_source_layers, groups=R, residual=residual,
                query_block=qb, window_attn=False,
                # NO `capture=`: the fused graph the round used to run did not pass it either, and it makes
                # `pre` write `dsp_main`, which the round's program does not bind
            )  # fmt: skip
            # THE BOUNDED STREAM, not the fused slot launch: T/Q tile launches then one wo (route (b) of the
            # batch-4 design). It gathers only the 128-key window block a column sees -- through the
            # per-slice `win_pages`/`wslots` tables the round uploads (`cp4.stream_tables`) -- and one
            # 512-key listed block out of the replicated pool (`cmp_arena_blocks`, its own arena input; the
            # window keys are the staging). Measured 1-card: 2.028 + 0.371 ms a slice against 3.760 fused,
            # 182 ms a round against 314, workspace 472 -> 319 MiB.
            graphs["cp4/out_tile", layer] = L.attention_out_tile_graph(
                dev, attn, R, stage_blocks, self.pages, win_slots=slots, win_keys=C4.WIN_STAGE_KEYS,
                win_pages=self.pages, cmp_arena_blocks=_pool_blocks, tile_q=R,
            )  # fmt: skip
            # the same four-block wo_b product the ratio-0 layers take: a round's wo_b spans all eight groups
            # (K = 8192) and that ONE fp8 GEMM does not execute on the card
            graphs["cp4/out_wo", layer] = L.attention_out_wo_graph(
                dev, attn, R, kblocks=self.nranks
            )
        return graphs

    def _cp4_compile(self) -> None:
        """Compile the CP4 graph family and record the ledger's fourth point."""
        progress.building_graphs()
        graphs = self._cp4_graphs()
        recipes = self.recipes.compile_many(list(graphs.values()), workers=1)
        self.r.update(dict(zip(graphs.keys(), recipes, strict=True)))
        if os.environ.get("RESIN_STEP_PROF"):
            # THE CP4 FAMILY'S `PROF` NAMES. `RESIN_STEP_PROF` prints `PROF<TAB><recipe handle><TAB><us>` a
            # launch (crates/resin-gaudi/src/step.rs), and `_compile` maps a handle to a graph key by its
            # position in the compile order. The CP4 family compiles LATER, from this method, so without these
            # lines every one of a round's 527 launches reported a handle no reader could name -- which is
            # exactly the CP4 decomposition the perf work needs. The handle is printed from the recipe itself
            # rather than from an index, so the mapping cannot drift.
            for key, recipe in zip(graphs.keys(), recipes, strict=True):
                print(f"PROFNAME\t{recipe.handle}\tcp4:{key}", flush=True)
        for g in graphs.values():
            g.destroy()
        # the attached runtime does not exist yet (it is made once the arena is), so the count is kept here
        # and handed to it
        self._cp4_compiles_at_start = self.device.compile_count
        self.ledger.record(
            C4.Reading(
                "cp4 recipes",
                self.device.memory_info()[0],
                workspace=self._ledger_field("recipes", "workspace"),
                arena=self._ledger_field("recipes", "arena"),
                state=self._ledger_field("recipes", "state"),
                cp4=self.cp4_reserve() - C4.SAFETY_MARGIN,
            )
        )
        self._refresh_consts()
        for line in self.ledger.lines()[-1:]:
            _evidence(f"ds41 CP4 rank {self.rank}: ledger {line}")
        _evidence(
            f"ds41 CP4 rank {self.rank}: CP4 recipes compiled ({len(graphs)} graphs)"
        )

    def cp4_reserve(self) -> int:
        """The bytes the CP4 prefill's persistent arena and its round's buffers need, kept OUT of the KV pool.

        The pool is sized from the free memory at attach, so without this term it grows into the headroom the
        two reclaims freed and the CP4 arena's 5.71 GiB allocation then fails with ``status=26`` -- which is
        exactly what the first boot did. Reserving is not shrinking the pool below its configured need: the
        server's ``-np``/capacity cap still decides the pool (8 x 512k is 1599 slabs, 4.3 GiB), and what the
        reclaims free beyond that is what CP4 spends.
        """
        if not self.cp4_requested:
            return 0
        cfg = self.cfg
        return (
            C4.arena_bytes(cfg, self.n_layers, self.nranks)
            + C4.activations_bytes(cfg, self.cp4_tp, self.nranks)
            + C4.slice_state_bytes(cfg, self.cp4_tp)
            + C4.SAFETY_MARGIN
        )

    @property
    def workspace_reserve(self) -> int:
        """Bytes kept out of the arena for the step tables and the shared workspace. The indexer's scores AND
        block maxima are tiled (the chain keeps a device-resident running top-512 / top-2048), so no term grows
        with the context as a published (kb, TMAX) array — the candidate block list is bounded (INDEX_BLOCKS, T).

        **A recipe's workspace is ONE allocation per context, and growing it frees the old one first**
        (``runtime.cpp``:410-417 — ``synDeviceFree`` then ``synDeviceMalloc``; ``rg_register_recipe`` grows it to
        each recipe's ``synWorkspaceGetSize``). So the recipe-workspace peak is a SINGLE SLOT — the largest
        workspace of any recipe ever compiled on the context — not a sum over recipes, and the floor below and a
        vision model's tower scratch are the SAME slot. The reserve's other term is the step TABLES, and those
        are ordinary device buffers, additive to whatever occupies the slot: ``computed`` below is the tables,
        not a workspace, which is why it sits inside the sum while the floor does not. Measured on a 4-card 512k
        boot: the grown workspace is 4.1 GiB after all 612 LM recipes compile, and the tower is not compiled at
        boot at all (``runner.py``: "built on the first image, so a text server never loads it"), so the tower's
        ~6.7 GiB grid is the larger occupant of that one slot, not an addition to it. (An earlier version of
        this comment justified the floor with "the largest [recipe workspace] is 6.6 GiB" — the measurement
        refutes that twice over, and summing the two cost the KV pool 6.69 GiB, which is what kept a 512k config
        from holding 8 sequences.)

        Hence ``max(WORKSPACE_RESERVE, computed + vision)`` and not ``max(...) + vision``: the floor is a
        conservative bound on that single slot, and the tower's scratch joins the COMPUTED tables inside the max
        because it supersedes the floor rather than adding to it. It must not be ``max(WORKSPACE_RESERVE,
        computed, vision)`` either: that drops the reserve below the arena's own need (the arena scales with the
        pool the reserve leaves) and re-breaks a 1280x1280 image, which is the case this term exists for.

        THE MARGIN IS TIGHT, and that is a known fragility rather than a comfortable pass: on that same 4-card
        512k boot the reserve leaves ~2.84 GiB free after the arena, and the tower's 93x93 grid (6.69 GiB) fits
        only because growing its workspace frees the LM's 4.1 GiB first — 6.94 GiB available against 6.69 GiB
        needed, 0.25 GiB, about 4 %. Any future term that grows the arena or the step tables by more than
        ~0.25 GiB at that config re-breaks a 1280x1280 image, so re-check this arithmetic before adding one."""
        pairs = max((L.INDEX_RUN + self.ix_rows(s)) * s.T for s in self.shapes)
        decode = [s for s in self.shapes if not s.prefill]
        bpairs = max((L.INDEX_BLOCKS + self.ix_tp(s) * L.BLOCK_TILE) * s.T for s in decode)
        computed = 8 * pairs + 8 * L.INDEX_RUN * TMAX + 4 * bpairs + (1 << 30)
        # The vision tower's grid is the larger occupant of the SAME single workspace slot (see above), so it
        # joins the computed tables inside the max. Summing it to the max double-counted the slot by 6.69 GiB.
        reserve = (
            max(WORKSPACE_RESERVE, computed + self.vision_grid_reserve())
            if self.media
            else max(WORKSPACE_RESERVE, computed)
        )
        # the CP4 prefill's arena is additive persistent memory, so it is reserved out of the pool the same
        # way the step tables and the recipe workspace slot are
        return reserve + self.cp4_reserve()

    def vision_grid_reserve(self) -> int:
        """The tower's attention scratch for the largest grid the checkpoint's processor can plan.

        `max_image_tokens` bounds a span at 1024 LLM tokens, which is at most 31x31 aligner cells
        (`31 * 32 + 2 = 994`) = a 93x93 patch grid; the square grid is the worst case, since the
        scratch is `patches ** 2` and an extreme aspect ratio has fewer patches for the same token
        count. 96 bytes a pair (f32 scores + bf16 softmax, 16 heads)."""
        import math

        cells = math.isqrt(VISION_MAX_IMAGE_TOKENS)
        while cells * (cells + 1) + 2 > VISION_MAX_IMAGE_TOKENS:
            cells -= 1
        patches = (cells * 3) ** 2
        return patches * patches * 96

    def _malloc(self, nbytes: int) -> int:
        address = self.device.malloc(nbytes)
        self._allocs.append(address)
        # EVERY allocation's span, so a binding can be checked against the buffer it lands in -- the
        # ordinary path had no equivalent of the CP4 spans, which is why a section overrunning its buffer
        # (ix_score (kvis, T) = 1.06 GB into a 264 MB slab at 512k) surfaced only as status 30 on the card
        self.__dict__.setdefault("_spans", []).append((address, address + nbytes))
        return address

    def span_hashes(self) -> list:
        """One digest per device allocation, with the group each belongs to.

        THE BOUNDARY PROBE'S PRIMITIVE. The residue a request inherits is, by definition, whatever is present
        before it starts that was not present before request 0 -- so hash every allocation at the request
        boundary and diff the snapshots. Three groups, and they must be reported separately because only one
        of them is a finding:

          scratch   -- the step program's buffers. A span here that differs between turn 0 and turn 1 is
                       holding request 0's bytes when request 1 starts, which IS the question.
          arena     -- the KV arena. It will ALWAYS differ: it is per-block and reused by design, and its
                       reader is guarded by the block table. Expected, not a finding.
          state     -- the pending compressor state. Also block-keyed and expected to differ.
          constant  -- attach-time constants. Reported so a dirty one (allocation-time garbage, before
                       anything has run) is visible as its own mechanism.

        Hashing rather than retaining the bytes keeps the probe's own memory flat: 16 turns x ~2 GiB of
        scratch would not fit, 16 x ~100 digests does.
        """
        import blake3 as _b3

        skip = {getattr(self, "arena", None), getattr(self, "state", None)}
        skip.discard(None)
        constants = set(self._constants) | set(getattr(self, "consts", {}).values())
        out = []
        for index, (lo, hi) in enumerate(getattr(self, "_spans", ())):
            nbytes = hi - lo
            if nbytes <= 0:
                continue
            if lo == getattr(self, "arena", None):
                group = "arena"
            elif lo == getattr(self, "state", None):
                group = "state"
            elif lo in constants:
                group = "constant"
            else:
                group = "scratch"
            # SAMPLE, DO NOT HASH WHOLE. The arena is ~20 GiB and hashing it twice a turn made a run designed
            # to answer a question about the SCRATCH crawl through 6 of 16 turns -- and a partial census
            # nearly read as a null. An instrument whose cost is proportional to a quantity the system also
            # contains will report that quantity's absence when it runs out of budget. The arena and the
            # pending state are expected to differ anyway (per-block, reused by design), so a bounded
            # head-and-tail sample answers "did it change" at a fraction of the cost; the scratch spans are
            # small and are hashed whole.
            sample = 1 << 18  # 256 KiB each end, 512 KiB a span
            words = nbytes // 4
            if nbytes > 2 * sample:
                head = self.device.d2h(lo, (sample // 4,), __import__("numpy").uint32)
                tail = self.device.d2h(hi - sample, (sample // 4,), __import__("numpy").uint32)
                payload = head.tobytes() + tail.tobytes()
                sampled = True
            else:
                payload = self.device.d2h(lo, (words,), __import__("numpy").uint32).tobytes()
                sampled = False
            digest = _b3.blake3(payload).hexdigest()
            out.append(
                {"span": index, "group": group, "nbytes": nbytes, "hash": digest, "sampled": sampled}
            )
        return out

    def scratch_poison(self, pattern: int, spans: int | None = None) -> int:
        """DIAGNOSTIC, NOT A FIX: overwrite every device scratch allocation with ``pattern``.

        Why it exists. A prefill row of ``n`` columns runs in a ``T``-column bucket, and every table and
        every device buffer is sized for ``T``: the columns ``n..T`` are read-and-masked by some kernels and
        simply not read by others. The claim the engine runs on -- never written down, and until now not
        gated -- is that a graph writes every byte it reads, so a bucket's unwritten tail can hold anything.
        If that claim is false anywhere on the ordinary full-layer path, a request reads the PREVIOUS
        request's bytes there, which is exactly the measured symptom: a fresh process is deterministic (its
        arena and buffers are zero) and requests in a long-lived process are not.

        So this writes a pattern over every allocation except three classes, and the experiment is a
        comparison: if the output is invariant under the pattern, the claim holds; if it changes with the
        pattern, the graph reads bytes it did not write and the mechanism is named.

        Excluded, and the exclusions are the whole design:
          * the KV arena and the pending-state buffer -- poisoning them destroys every request's history,
            and they are covered by their own argument (the block table and the position bounds);
          * ``_constants`` -- uploaded once at attach and never rewritten (``pzero``, the mHC identity
            tables, the 1/rms values), so poisoning them breaks the model rather than testing it;
          * the weights -- they are not in ``_allocs`` at all (``device.malloc`` directly), so they are
            excluded by construction.

        ``spans`` limits the write to the FIRST n allocations, so a bisection costs log2(n) runs instead of
        one run a buffer: the allocations are made in a fixed order, so "the first half" is a stable region.

        Returns the bytes written, so the caller can log what it actually did.
        """
        skip = {getattr(self, "arena", None), getattr(self, "state", None)}
        skip |= self._constants
        # `self.consts` is the OTHER family of attach-time constants: the rope tables, `one`, `ix_none`,
        # `rope_pages` -- allocated through `_malloc` and uploaded once (`_constants` above only catches the
        # ones `_buffers`' own `const()` helper made). Poisoning these was the first version of this
        # instrument, and it produced a beautiful, completely wrong result: 16 identical continuations that
        # matched none of the unpoisoned run's, because the rope tables were all 0.5f. A diagnostic whose
        # control arm is "the model is broken" measures nothing -- so the exclusion is the instrument.
        skip |= set(getattr(self, "consts", {}).values())
        skip.discard(None)
        total = 0
        spans = getattr(self, "_spans", ()) if spans is None else list(getattr(self, "_spans", ()))[:spans]
        for lo, hi in spans:
            if lo in skip:
                continue
            words = (hi - lo) // 4
            if words <= 0:
                continue
            self.device.memset32(lo, pattern, words)
            total += words * 4
        return total

    def release(self) -> None:
        """Free the cache and buffers (not the weights)."""
        for address in self._allocs:
            self.device.free(address)
        self._allocs = []

    @property
    def shapes(self) -> list[Shape]:
        return [Shape(t, False) for t in DECODE_BUCKETS] + [
            Shape(t, True) for t in PREFILL_BUCKETS
        ]

    def ixc_launches(self, shape: Shape) -> int:
        """index launches over candidate entries ONE query-block batch of ``shape`` may need (the sparse arm: one
        slot per column per 2048-entry chunk of its candidate blocks). The step runs ixsc_batches such batches, each
        scoring only its own columns into the bounded (kc, sparse_batch) staging — never the full (kc, T)."""
        if not self.kc:
            return 0
        return -(-self.sparse_batch(shape) * (self.kc // INDEX_KEYS) // shape.ix_slots)

    def sparse_batch(self, shape: Shape) -> int:
        """columns per sparse query-block batch (the bounded staging width); 256-byte-aligned column slices"""
        return min(shape.T, SPARSE_BATCH)

    def ixsc_batches(self, shape: Shape) -> int:
        """sparse query-block batches a step of ``shape`` runs"""
        if not self.kc:
            return 0
        return -(-shape.T // self.sparse_batch(shape))

    def dense(self, s: Shape) -> bool:
        """whether prefill steps of ``s`` have the dense compressed attention (query blocks of 128)"""
        return bool(DENSE_KEYS) and s.prefill and s.qb == L.QUERY_BLOCK_DENSE

    def _visb(self, ratio: int) -> str:
        """the table of padded block counts for ``ratio``: ix_visb is the candidate source's ratio"""
        cs = self.cfg.candidate_source_layer
        cand = cs < 0 or ratio == self.cfg.compress_ratios[cs]
        return "ix_visb" if cand else "ix_visb2"

    def _ix_names(
        self, s: Shape, ratio: int, j: int, owner: int, head: dict, scratch: bool = False
    ) -> dict[str, int]:
        """an index launch's tables: its slots and pages, or each part's rows of them. Its scores always go to the
        tile buffer (a (rows, T) tensor, which is what a score launch writes); the merge op's copy places
        copies each column's rows to their own rows of the group's merge buffer, and a candidate layer's mask
        writes the group's rows there in place."""
        base = (
            self.table
            + self.tables[s].off[f"ix{ratio}.rec"]
            + 4 * L.IX_SLOT_STRIDE * s.ix_slots * j
        )
        pages = self.table + self.tables[s].off[f"cmp_blocks{ratio}"]
        tile = self.ix_tile
        recipe = self.r["ix", s]
        off = {"cmp_blocks": pages, "cmp_loff": self.loff[owner]}
        if "ix_slots" in recipe.persistent:
            return {**head, **off, "ix_slots": base, "ix_pages": pages, "ix_score": tile}
        names = dict(head, **off, ix_score=tile)
        P = sum(n.startswith("ix_slots.p") for n in recipe.persistent)
        Sp = s.ix_slots // P
        for p in range(P):
            names[f"ix_slots.p{p}"] = base + 4 * L.IX_SLOT_STRIDE * Sp * p
            names[f"ix_pages.p{p}"] = pages
            names[f"ix_sink.p{p}"] = self.io["ix_sink"] + 256 * p
        return names

    def ix_tp(self, shape: Shape) -> int:
        """tiles (of ``INDEX_KEYS`` index keys) one merge group covers: a whole number of launches, at most eight,
        and at most 4 M score floats (the group's merge buffer stays small and its threshold inside ix_thr's
        vector window)"""
        q = max(1, shape.ix_slots // max(1, shape.blocks))
        tp = q
        while tp * 2 <= 8 and (tp * 2) * INDEX_KEYS * shape.T <= 4 << 20:
            tp *= 2
        return tp

    def ix_rows(self, shape: Shape) -> int:
        """the score rows of one merge group (its tiles)"""
        return self.ix_tp(shape) * INDEX_KEYS

    def ix_parts(self, shape: Shape) -> int:
        """Parts of a prefill index launch. Each part's slots table is bound at its own address (``_ix_names``),
        and a recipe's section base must be 128-byte aligned: a part's table is (8, ix_slots / P) i32, i.e.
        32 (ix_slots / P) bytes, so P is the largest of PREFILL_IX_PARTS, 2, 1 that leaves a multiple of four
        slots per part (8 slots per launch with 4 parts is 64 bytes and fails the launch: status=30, "Section is
        not aligned")."""
        if not shape.prefill:
            return 1
        for p in (PREFILL_IX_PARTS, 2, 1):
            if shape.ix_slots % p == 0 and (shape.ix_slots // p) % 4 == 0:
                return p
        return 1

    def ix_lpg(self, shape: Shape) -> int:
        """index launches per merge group"""
        per_tile = max(1, -(-shape.blocks // shape.ix_slots))
        return max(1, self.ix_tp(shape) * per_tile // max(1, shape.ix_slots // max(1, shape.blocks)))

    def ix_groups(self, shape: Shape, ratio: int) -> int:
        """merge groups a step of ``shape`` may need for ratio-``ratio`` keys"""
        chunks = -(-self.kmax // ratio // INDEX_KEYS)
        return -(-chunks // self.ix_tp(shape))

    def ix_launches(self, shape: Shape, ratio: int) -> int:
        """index launches a step of ``shape`` may need for ratio-``ratio`` keys"""
        return self.ix_groups(shape, ratio) * self.ix_lpg(shape)

    def ix_chunks(self, ratio: int) -> int:
        """index-key tiles (of ``INDEX_KEYS``) the whole context spans at ratio-``ratio``"""
        return -(-self.kmax // ratio // INDEX_KEYS)

    def ix_arm_slots(self, shape: Shape) -> int:
        """The slots the rows arm's score recipe declares per key tile: ONE PER QUERY BLOCK.

        A tile's slot-record region in ``ix{r}.rec`` is ``ix_rec_stride(shape)`` slots wide (8 records per
        slot), and ``row_ops`` binds tile ``tt``'s table at ``rec + 32*stride*tt``. A recipe that declares more
        slots than that region holds makes tile tt's persistent section overlap tile tt+1's -- two sections at
        one address range is ``status=30`` ("Sections' validation failure"), so the launch never happens. That
        is exactly what the rows arm did by passing ``shape.ix_slots`` (16) at T=512/1024, where ``blocks`` is
        4/8: every prefill with a 512- or 1024-column chunk died at the first index layer, while T=2048
        (blocks=16=stride) and T=32/128 (blocks=1, section 256 B = the stride's own spacing) launched.
        The fill (``ixg``, ``index_gslot_graph``) writes one slot per block too, so the extra declared slots
        also read unwritten padding."""
        return self.ix_cols(shape) // shape.qb

    def ix_cols(self, shape: Shape) -> int:
        """Columns per score/select chunk of the rows arm: a whole number of query blocks, at most the step's T.

        The chunk is what makes ``ix_slab`` a bounded allocation instead of ``4*kmax*TMAX``: the slab holds
        ``(kvis, ix_slab_cols)`` scores, the step runs ``ix_col_chunks`` chunks, and each chunk scores every key
        tile once and selects it once. A column's top-k is independent of every other column's (the threshold,
        the counts and the listing are all per column), so chunking changes no result -- only the launch count
        and the resident bytes.
        """
        nblk = max(1, self.ix_slab_cols // shape.qb)
        # the chunk must also DIVIDE the step's T: the per-chunk bindings offset by the chunk's absolute
        # column (`+ 4*INDEX_TOP*co`, `+ 4*8*co`), so a last chunk that runs past T overruns the (TMAX-wide)
        # buffers -- at T=2048 with a 640-column slab width the last chunk began at 1920 and needed 2560.
        width = min(shape.T, nblk * shape.qb)
        while width > shape.qb and shape.T % width:
            width -= shape.qb
        return width

    def ix_col_chunks(self, shape: Shape) -> int:
        """score/select chunks a step of ``shape`` runs"""
        return -(-shape.T // self.ix_cols(shape))

    def rows_arm_graphs(self, dev, d, s: Shape, r: int, nb: int, qb: int) -> dict:
        """The rows arm's recipes for shape ``s`` at ratio ``r``, keyed exactly as ``row_ops`` asks for them.
        ONE function both the program build and the test tools call: registration once used a stale outer
        ``ratio`` inside the ``for r in (1, 2)`` loop, so its plan (and kvis) disagreed with row_ops' at one
        ratio -- a recipe with g=8 at tile0=120 against row_ops' g=7 (unbound ix_s6.p0, six boots)."""
        T = s.T
        # the slab is ONE COLUMN CHUNK wide, so the slab-bound recipes are built at `cols` columns; the score
        # body still runs over all T (its qacc writes the token's ABSOLUTE column and `ix_tile_place` takes the
        # chunk's first column from the slot table), so `row_ops` can reuse ONE recipe for every chunk.
        cols = self.ix_cols(s)
        slots = self.ix_arm_slots(s)
        if slots * qb != cols:
            # `query_block` is ONE SLOT's column count (the kernels' `Q`: the accumulator reads `sq[h + NH*t]`
            # for t < Q and writes the score at the token's absolute column), so the family covers
            # `slots * Q` of the recipe's T columns -- and `ix_tile_place` copies the CHUNK's `cols` of them
            # into the slab whatever they hold. A narrower block leaves the tail of every block unscored and
            # placed from unwritten memory: the listing is then the previous recipe's bytes.
            raise ValueError(
                f"the rows arm's score family for T={T} is built with a {qb}-column query block over "
                f"{slots} slot(s), i.e. {slots * qb} of its {cols} columns: the other {cols - slots * qb} "
                f"would be scored by nothing and placed into the slab from unwritten memory. The rows arm's "
                f"query block is the step's own `Shape.qb` ({s.qb}), not a slot width from another graph."
            )
        kvis = self.ix_chunks(r) * INDEX_KEYS
        out = {}
        # ONE recipe per group SIZE g, shared by every group of that size: the tile's slab row offset is the
        # runtime binding ix_gb{j} (the step's per-tile ix{r}.gb table), not a recipe parameter. A decode shape
        # therefore needs 4 score recipes (g = 8 and the tail, per ratio) instead of one per tile group.
        for k, g in self.score_groups(r):
            if ("ixr_score", s, r, g) in out:
                continue
            out["ixr_score", s, r, g] = L.index_score_g_graph(
                dev, d, T, self.ix_arm_slots(s), INDEX_KEYS, nb, g, kvis=kvis,
                query_block=qb, cpages=self.pages, cols=cols,
            )  # fmt: skip
        # the PLAIN one-pass selection: the chain's own production code, exact by construction. The
        # prefilter's 4.9x is a later optimisation gated by the tool, not a blocker on the number.
        # index_select_graph READS ix_thr as an input, so the rows arm computes it here (the prefilter path
        # got its cut for free as cand_thr; the plain path does not)
        # the threshold is computed INSIDE this graph: index_select_graph reads ix_thr as an input, and across
        # a recipe boundary nothing guarantees it was written
        # THE SLAB IS ONE COLUMN CHUNK WIDE (`ix_cols`), so both SELECTION graphs must be built at `cols`
        # columns exactly as the score graph is: built at T they declared `ix_score` as (kvis, T) f32 --
        # 1.06 GB at 512k -- and bound it into the 264 MB slab, a 4x overrun the bind guard cannot see (it
        # validates against the CP4 buffers, not the step image). That overrun is the 512k serving blocker:
        # RG_LAUNCH_FAIL status 30 at the first compressed layer. At 32k the same declaration is 71 MB and fits.
        out["ixr_sel", s, r] = L.index_select_plain_graph(dev, d, cols, kvis)
        # the candidate-pruned selection over the same slab: block maxima, the top PREFILTER_BLOCKS blocks by
        # max, their entries packed, then the same threshold/list. PROVABLY a superset of the plain list above
        # the cut (NBL >= INDEX_TOP: a dropped block carrying an above-cut key would need 513 keys above the
        # 512th), and measured 4.67x at 400k / 0.48x at 4k -- the fill picks per step (Counts::pfsel).
        # the prefilter is PREFILL only for now (row_ops passes pf_sel=None at decode): its 576-block
        # superset proof covers keys strictly above the cut, and a decode slab can have many equal scores at
        # the cut. Registering it only for prefill keeps the decode shapes' recipe set smaller.
        if s.prefill:
            out["ixr_selpf", s, r] = L.index_select_graph(dev, d, cols, kvis, prefilter=PREFILTER_BLOCKS)
        else:
            # DECODE's long-context selection. `index_select_plain_graph`'s ix_thr bisects the 512th-largest
            # key in 32 passes over the column's visible keys on ONE member per column, and it holds the keys
            # in VLM only up to NV * 64 = 20480 (a decode column at 200k sees 200,000 ratio-1 keys = 32 passes
            # over 800 KB on one TPC, ~0.4 ms a layer). The radix selection (ix_rcnt/ix_rsel: 8 passes,
            # 24 // T members a column, all TPCs) computes the same 512th-largest threshold. The fill's
            # Counts::pfsel register (visible key tiles >= PREFILTER_MIN_CHUNKS = 16 = 32768 keys -- the same
            # gate the prefilter uses) selects it: plain below, radix above. Both list the same top 512
            # (the threshold is the same key, then ix_bcnt/ix_list are identical).
            out["ixr_selr", s, r] = L.index_select_graph(dev, d, cols, kvis, radix=True)
            # THE CANDIDATE SOURCE'S BLOCK PUBLICATION over the slab: the user layers keep the chain's
            # sparse candidate arm at decode (it scores only the candidate source's top-candidate_topk_blocks
            # blocks of 8 instead of every key -- 16384 keys vs 200,000 at 200k), and that arm reads
            # cand_list/cand_slots. Four nodes over the slab: ds_ix_bmax_nat (natural block maxima), ix_thr
            # (KS = the candidate block count), ix_bcnt, ix_list.
            out["ixr_cand", s, r] = L.index_cand_src_graph(
                dev, d, cols, kvis, self.cfg.candidate_topk_blocks
            )
        # THE DENSE ARM'S MASK, for real. `attention_out_graph(dense=...)` masks on `ix_tile` (the visible
        # range's scores), `ix_thr` and `ix_lslots`; nothing ever wrote the first two, so the mask was inert and
        # the arm attended over ~4x the keys the reference specifies -- measured: disabling it costs 23% at 4k,
        # so it is worth keeping, with real inputs. A dense step's columns see at most DENSE_KEYS = 2048 entries,
        # i.e. exactly one tile, so one score launch at kvis = INDEX_KEYS fills `ix_tile` and `index_thr_graph`
        # over that tile fills `ix_thr`.
        if s.prefill:
            out["ixr_dscore", s, r] = L.index_score_g_graph(
                dev, d, T, self.ix_arm_slots(s), INDEX_KEYS, nb, 1, kvis=INDEX_KEYS,
                query_block=qb, cpages=self.pages,
            )  # fmt: skip
            out["ixr_dthr", s, r] = L.index_thr_graph(dev, d, T, INDEX_KEYS)
        return out

    def score_groups(self, ratio: int) -> list[tuple[int, int]]:
        """The rows arm's score launches for a full-context step at ``ratio``: [(group k, tiles g), ...] with
        g = IX_CHAIN_G except the last. ONE source of truth for the graph construction and row_ops -- the two
        computed it independently and a shape whose tile count is not a multiple of G bound fewer records than
        the recipe declared (unbound ix_s6.p0 at T32)."""
        nt = self.ix_chunks(ratio)
        return [(k, min(IX_CHAIN_G, nt - k * IX_CHAIN_G)) for k in range(-(-nt // IX_CHAIN_G))]

    def ix_chain_window(self, shape: Shape) -> int:
        """Tiles of one chain recipe whose scoring may run concurrently (``index_chain_graph``'s ``window``),
        bounded by the staging workspace (``IX_CHAIN_WINDOW``). A prefill tile's staging is the (C, M, Sp) bf16
        score slab -- 256 MB at T=2048 -- so prefill stays serial (window 1); a decode tile's is ~0.7 MB at T=1
        (the fp8 keys, the decode fp32 score slab and the per-key tables) and scales with the chain's slots
        (one a query block), so the recipe's window is 8 at T=1, 7 at T=2, 3 at T=4 and 1 at T=8."""
        if shape.prefill:
            return 1
        sp = shape.blocks  # the chain's slots: one per query block (the recipe's S = s.blocks, P = 1)
        c, m = INDEX_KEYS, L.INDEX_HEADS * shape.qb
        # per tile: qs, sq, codes, scales, sk, ktab, ids, the four reshaped copies, dec/ks2, sc; plus the
        # per-column (T) merge buffers (tile, m, rnext, pnext, the block-merge pair, the small control ones)
        per_tile = sp * (
            c * (64 + 4 + 4 + 4 + 4 + 64 + 4 + 4 + 4 + 128 + 128) + 4 * c * m + 128 * m + 4 * m
        ) + shape.T * 40960
        return max(1, min(IX_CHAIN_G, IX_CHAIN_WINDOW // per_tile))

    def ix_chain_recipes(self, ratio: int) -> int:
        """G-tile bucketed chain recipes a full-context step takes: ceil(tiles / IX_CHAIN_G). Each recipe is one
        launch carrying the device-resident running top-512, so the plain/candidate arms are O(tiles/G) launches
        (not one merge per tile) with O(1) host metadata."""
        return -(-self.ix_chunks(ratio) // IX_CHAIN_G)

    def ix_tiles_padded(self, ratio: int) -> int:
        """tiles the per-tile gslot builds records for: the recipe count times G (the last recipe's tail tiles
        are padding the merge masks by ix_vis), so every recipe binds whole G-tile record/gbase ranges"""
        return self.ix_chain_recipes(ratio) * IX_CHAIN_G

    def ix_rec_stride(self, shape: Shape) -> int:
        """record columns per tile in the per-tile gslot's table: the query-block count rounded up to a multiple
        of 8 so each tile's slot-table section base (rec + 32*stride*t) is 256-aligned (sections validate at 256).
        The chain reads only ``shape.blocks`` slots of it; the gslot's tail columns are padding it never reads."""
        return -(-shape.blocks // 8) * 8

    def _ix_group_names(
        self, s: Shape, ratio: int, g: int, head: dict, kind: str
    ) -> dict:
        """A merge group's tables: kind "m" the group's merge (its visible rows, the column's visible entries,
        the group's first key, the running positions and the buffers it reads and writes), "b" its block maxima
        (at its slice of the published array) with its pin, or "k" its candidate mask."""
        tb, T, _run = self.tables[s], s.T, L.INDEX_RUN
        first = g * self.ix_tp(s) * L.BLOCK_TILE
        names = dict(head)
        # the group's first key and the column's visible entries: the kernels derive the group's visible rows,
        # counts and pin from these (the fill writes neither)
        base = {
            "ix_vis": self.table + tb.off[f"ix_vis{ratio}"],
            "ix_gbase": self.table + tb.off[f"ix{ratio}.gb"] + 256 * g,
        }
        if kind == "b":
            names.update(
                base,
                ix_tile=self.ix_tile,
                ix_bmax=self.io["cand_bmax"] + 4 * T * first,
            )
        elif kind == "k":  # the mask reads the score launches' tile and writes the group's rows in place
            names.update(
                base,
                ix_tile=self.ix_tile,
                ix_tile_out=self.ix_tile,
                ix_bmax=self.io["cand_bmax"] + 4 * T * first,
                cand_thr=self.io["cand_thr"],
            )
        else:
            names.update(
                base,
                ix_merge=self.ix_merge[g % 2],
                ix_pos=self.ix_pos[g % 2],
                ix_pos_out=self.ix_pos[1 - g % 2],
                ix_thr=self.io["ix_thr"] if g == 0 else self.io["ix_thr2"],
                ix_lslots=self.io["ix_lslots"],
                ix_list=self.io["ix_list"],
                ix_sout=self.ix_merge[1 - g % 2],
            )
        return names

    def _ix_ops(
        self,
        s: Shape,
        ratio: int,
        layer: int,
        owner: int,
        head: dict,
        tail: dict,
        t,
        tbl=None,
        slice_: int = 0,
        loff=None,
        rcp=None,
    ) -> dict:
        """The tiled index chain's launches of one index source layer: the plain arm (each group's score launches
        and its merge), the candidate arm (with the group's block maxima, or its candidate mask, and the tail that
        publishes the blocks), and the sparse reindex path's launches and selection."""
        cfg = self.cfg
        cs = cfg.candidate_source_layer
        cand = "" if cs < 0 or layer < cs else "source" if layer == cs else "user"
        # the bucketed G-tile chain: ceil(tiles/G) recipes, each ONE launch carrying the device-resident running
        # top-512 (recipe k reads ix_rbuf[k%2], writes ix_rbuf[(k+1)%2]). The plain arm scans every tile; the
        # candidate arm adds the source's per-tile block maxima ("bmax") or the consumer's candidate mask ("mask").
        nrec, stride, _T = self.ix_chain_recipes(ratio), self.ix_rec_stride(s), s.T
        tb = self.tables[s]

        # The chain writes each slice's RELATIVE columns (0 .. R-1), so a round's listing lives in this
        # slice's band of the shared io buffers -- otherwise slice 1's attention reads slice 0's listing.
        off_list = 4 * L.INDEX_TOP * s.T * slice_
        off_lslots = 4 * 8 * s.T * slice_
        off_thr = 4 * 64 * s.T * slice_

        lof = loff if loff is not None else self.loff[owner]

        def RC(key):
            """A recipe by key: the ordinary family, or the round's own (same builders, the pool's blocks)."""
            return self.r[key] if rcp is None else rcp(key)

        def io(name: str) -> int:
            base = self.io[name]
            if slice_ == 0:
                return base
            return base + {
                "ix_list": off_list,
                "ix_lslots": off_lslots,
                "ix_thr": off_thr,
                "ix_thr2": off_thr,
            }.get(name, 0)

        def T(name: str) -> int:
            """A step table's address: the ordinary path's step image, or the CP4 round's own per-slice one."""
            if tbl is not None:
                return tbl(name)
            return self.table + tb.off[name]

        def chain_ops(kind: str) -> list:
            out: list = []
            for k in range(nrec):
                names = {
                    **head,
                    "ix_vis": T(f"ix_vis{ratio}"),
                    "cmp_blocks": T(f"cmp_blocks{ratio}"),
                    "cmp_loff": lof,
                    "ix_rinit": self.ix_rbuf[k % 2],
                    "ix_pinit": self.ix_pbuf[k % 2],
                    "ix_rout": self.ix_rbuf[(k + 1) % 2],
                    "ix_pout": self.ix_pbuf[(k + 1) % 2],
                    "ix_list": io("ix_list"),
                    "ix_lslots": io("ix_lslots"),
                }
                if kind == "bmax":
                    # running top-INDEX_BLOCKS BLOCK list carried across recipes (ix_brbuf/ix_bpbuf); the last
                    # tile lists cand_list/cand_slots/cand_thr directly — no full (kb, T) cand_bmax published.
                    names.update(
                        ix_visb=T(self._visb(ratio)),
                        cand_list=self.io["cand_list"],
                        cand_slots=self.io["cand_slots"],
                        cand_thr=self.io["cand_thr"],
                        ix_brinit=self.ix_brbuf[k % 2],
                        ix_bpinit=self.ix_bpbuf[k % 2],
                        ix_brout=self.ix_brbuf[(k + 1) % 2],
                        ix_bpout=self.ix_bpbuf[(k + 1) % 2],
                    )
                elif kind == "mask":
                    names.update(
                        cand_list=self.io["cand_list"],
                        cand_slots=self.io["cand_slots"],
                    )
                for i in range(IX_CHAIN_G):
                    tt = k * IX_CHAIN_G + i
                    names[f"ix_gb{i}"] = T(f"ix{ratio}.gb") + 256 * tt
                    names[f"ix_s{i}.p0"] = (
                        T(f"ix{ratio}.rec") + 4 * L.IX_SLOT_STRIDE * stride * tt
                    )
                    if kind == "bmax":
                        names[f"ix_gbb{i}"] = self.ix_bbase + 256 * tt
                out.append(self._op(self.r["ixchain", s, kind, k > 0], layer, names))
            return out

        def row_ops():
            """The rows arm (the default; `tiled-is-slow` selects the slow chain): (1) every key tile
            scored ONCE per step by the chain's own score recipe into its slice of the full (kvis, T)
            slab -- gather+dequant+GEMM+head-reduce per tile, the chain's launch count; (2) ONE
            candidate-pruned selection over the slab (prefilter=512, a proven superset of the top-512's
            blocks). No running set, no assemble, no merge, no chunks."""
            stride = self.ix_rec_stride(s)
            vis_b = T(f"ix_vis{ratio}")
            cols = self.ix_cols(s)
            nblk = cols // s.qb
            out = []
            chunks = []
            for ci in range(self.ix_col_chunks(s)):
                co = ci * cols
                b0 = ci * nblk
                # EVERYTHING the score body reads by column is read at the ABSOLUTE column, so NONE of it is
                # column-sliced here: `ds_ix_gather_tile.c` takes the column from the slot record's lane 5, and
                # the qacc takes it from lane 5 too (`col = qtok0 + t`). Offsetting `cmp_blocks` by
                # `4*pages*co` as well would read column `co + qtok0` (2*co for a one-block chunk) and, past the
                # last chunk, out of the region. The selection is the opposite: its slab is per chunk, so its
                # columns ARE relative and its outputs go to the chunk's absolute column.
                scores = []
                for k, g in self.score_groups(ratio):
                    names = {**head,
                             "ix_score": self.ix_slab,
                             "ix_vis": vis_b,
                             "cmp_blocks": T(f"cmp_blocks{ratio}"),
                             "cmp_loff": lof,
                             "ix_q8": self.io["ix_q8"], "ix_qs": self.io["ix_qs"], "ix_w": self.io["ix_w"]}
                    for j in range(g):
                        tt = k * IX_CHAIN_G + j
                        # slot record b0 of this tile's region: its lane-5 qtok0 is the chunk's first column
                        names[f"ix_s{j}.p0"] = (
                            T(f"ix{ratio}.rec")
                            + 4 * L.IX_SLOT_STRIDE * stride * tt + 4 * L.IX_SLOT_STRIDE * b0
                        )
                        # the tile's slab row offset: lane 0 of its per-tile gb table = tile * INDEX_KEYS
                        names[f"ix_gb{j}"] = T(f"ix{ratio}.gb") + 256 * tt
                        names[f"ix_sink{j}"] = self.io["ix_sink"] + 256 * (2 * tt)
                        names[f"ix_psink{j}"] = self.io["ix_sink"] + 256 * (2 * tt + 1)
                    scores.append(self._op(RC(("ixr_score", s, ratio, g)), layer, names))
                out.extend(scores)
                # the selection over THIS chunk's slab: its columns are relative, its outputs go to the chunk's
                # absolute column, and `ix_cbase` carries the chunk's first block so the listing's record is
                # absolute
                sel = {**head, "ix_score": self.ix_slab, "ix_vis": vis_b + 4 * co,
                       "ix_list": io("ix_list") + 4 * L.INDEX_TOP * co,
                       "ix_lslots": io("ix_lslots") + 4 * 8 * co,
                       # the threshold is consumed by THIS chunk's selection, so it needs no column offset --
                       # and `ix_thr` is (64, TMAX), so an offset by the chunk's absolute column overran it
                       # (the last chunk of a 2048-token step: 491,520 + 163,840 into a 524,288-byte buffer)
                       "ix_thr_out": io("ix_thr"),
                       "ix_cbase": T(f"ix{ratio}.rec") + 4 * L.IX_SLOT_STRIDE * b0}
                plain_sel = self._op(RC(("ixr_sel", s, ratio)), layer, sel)
                pf = {**sel, "ix_visb": T(self._visb(ratio)) + 4 * co,
                      # the per-column packed-entry count (min(8 * blocks_of, 8 * PREFILTER_BLOCKS)): the
                      # fill writes it for the ordinary path, `cp4.index_tables` for the round
                      "ix_visc": (tbl(f"ix_visc{ratio}") if tbl is not None else T("ix_visc")) + 4 * co}
                # the prefiltered selection is PREFILL only for now: its superset proof covers keys strictly
                # above the cut, and the tie set at the cut can span more than its 576 blocks on a decode
                # slab with many equal scores. Decode selects with the plain one-pass selection.
                # the second selection arm, launched by the fill's Counts::pfsel register (`_R_PFSEL`):
                # prefill's candidate-pruned prefilter, decode's radix threshold (both above 32768 visible
                # keys; below it the plain one-pass selection runs)
                if s.prefill:
                    pf_sel = self._op(RC(("ixr_selpf", s, ratio)), layer, pf)
                else:
                    pf_sel = self._op(RC(("ixr_selr", s, ratio)), layer, sel)
                chunks.append((scores, plain_sel, pf_sel))
            # the dense arm's mask inputs: tile 0's scores into ix_tile, their threshold into ix_thr. Only a
            # dense step launches them (the step program selects on the fill's Counts::dense register), so a
            # long-context step pays nothing for them.
            dsc = {**head, "ix_score": self.ix_tile, "ix_vis": vis_b,
                   "cmp_blocks": T(f"cmp_blocks{ratio}"),
                   "cmp_loff": lof, "ix_q8": self.io["ix_q8"],
                   "ix_qs": self.io["ix_qs"], "ix_w": self.io["ix_w"],
                   "ix_s0.p0": T(f"ix{ratio}.rec"),
                   "ix_gb0": T(f"ix{ratio}.gb"),
                   "ix_sink0": self.io["ix_sink"], "ix_psink0": self.io["ix_sink"] + 256}
            ops_dense = (
                [self._op(RC(("ixr_dscore", s, ratio)), layer, dsc),
                 self._op(RC(("ixr_dthr", s, ratio)), layer,
                          {"ix_score": self.ix_tile, "ix_vis": vis_b,
                           "ix_thr": io("ix_thr")})]
                if s.prefill
                else []
            )  # fmt: skip
            return out, plain_sel, pf_sel, ops_dense, chunks

        # BOTH shapes and BOTH ratios take the rows arm. Decode used to keep the tiled chain: the "rows arm
        # lost the needle at T=1" note was the slot-record-width bug (4fe10fa found it, 6d482dd fixed it --
        # ratio-independent), not a decode defect, and the chain's per-tile running merge is the 200k decode
        # context term (245 tiles/step at 200k, each a serial selection chain). The ratio extents are
        # consistent by construction: rows_arm_graphs and row_ops both use
        # kvis = ix_chunks(r)*INDEX_KEYS (the score recipe and the selection declare the same (kvis, cols) view
        # of the one (kmax, TMAX) slab), and each layer's score launches rewrite [0, kvis) before its selection
        # reads it.
        # THE ROWS ARM REPLACES THE TILED INDEX PATH, so it emits ONLY its own ops. It scores every visible
        # key into the slab and selects once; the candidate chain's merge and running set are exactly what it
        # removes, and the sparse reindex (`ixsp`) is a speed path for the chain's own selection. Emitting them
        # anyway was not harmless: the step program's arm select maps (sparse, cand) to ONE arm, and the fill
        # sets `cand` for every step whose visibility exceeds `candidate_topk_blocks * 8` = 16384 keys -- so at
        # 64k and above the program took arm 1 (the chain) and the rows score never ran, then the selection ran
        # anyway (it sits outside the arm select) on a slab the rows arm had not written, overwriting the
        # chain's correct list with one computed from stale scores. Measured: 848 fills with cand=true, the
        # chain at 43% of device time and one launch per index layer, and `ixr_score` at 0.2% over a whole 93k
        # rung (measurements/prefill-pipeline/rows-ladder-f20406e.md has the inventory). Nothing else in the
        # rows arm consumes `cand_list`: with `ixsp` gone its only consumer is gone too.
        # THE ROWS ARM AT DECODE IS FOR THE SOURCE LAYERS ONLY. A user layer (after the candidate source) at
        # decode keeps the chain's sparse candidate arm: it scores only the candidate source's top
        # candidate_topk_blocks blocks of 8 (16384 keys) instead of every key -- at 200k a user layer scores
        # 8 tiles on the sparse arm against 98 on the rows arm, and there are 4 user layers (24/28/32/36).
        # The rows arm scores every key into the slab and selects once (no running merge); the source
        # layers have no candidate prefilter in the reference, so they take it. The candidate source layer
        # itself (cand == "source") takes the rows arm AND publishes cand_list/cand_slots from the slab
        # (`ixcand`) for the user layers' sparse arm. Prefill takes the rows arm for every layer (the
        # production prefill path).
        rows_arm = IX_ROWS and (s.prefill or cand != "user")
        if rows_arm:
            scores, plain_sel, pf_sel, ops_dense, chunks = row_ops()
            cand_ops: list = []
            if not s.prefill and cand == "source":
                # the zeroed const table (sized by the radix selection's ix_none): the slab's first block is
                # 0 and the listing's cbase record is all zeros (the candidate arm's records need no offset)
                zero_tbl = self.consts["ix_none"] if "ix_none" in self.consts else self.ix_czero
                cand_ops = [
                    self._op(
                        RC(("ixr_cand", s, ratio)),
                        layer,
                        {
                            **head,
                            "ix_score": self.ix_slab,
                            "ix_vis": T(f"ix_vis{ratio}"),
                            "ix_visb": T(self._visb(ratio)),
                            # the zeroed const table: the slab's first block is 0 and the listing's cbase
                            # record is all zeros (no column offset; the candidate arm's records need none)
                            "ix_none": zero_tbl,
                            "ix_cbase": self.ix_cand_cbase,
                            "cand_bmax": self.ix_cand_bmax,
                            "cand_thr": self.io["cand_thr"],
                            "cand_list": self.io["cand_list"],
                            "cand_slots": self.io["cand_slots"],
                        },
                    )
                ]
            # THREE lists, not two: `ixp` is the score launches and ONLY those, because the step program TAKES
            # `counts.ix[ratio]` of them (the step's visible tile groups) and a take is a prefix -- with the
            # selection appended to that list it was truncated away whenever the take was smaller than the
            # score count, which is every step of more than one tile group. `ixsel` is the plain one-pass
            # selection, `ixpf` the candidate-pruned one; the program launches one of them by `Counts::pfsel`.
            ops: dict = {"ixp": scores, "ixsel": plain_sel,
                         "ixpf": pf_sel if IX_PREFILTER else None,
                         "ixdense": ops_dense,
                         # the rows arm's launch order as DATA, one entry a column chunk: the chunks share the
                         # one slab, so chunk c's selection must run before chunk c+1's first score launch
                         "ixchunks": chunks,
                         # the candidate source's block publication over the slab (decode), after the selection
                         "ixcand": cand_ops}
            return ops
        ixp, ixpf = chain_ops("plain"), []
        ops: dict = {"ixp": ixp, "ixpf": ixpf}
        if cand:
            # the CANDIDATE arm belongs to the candidate source (kind "bmax": it publishes cand_list /
            # cand_slots / cand_thr) and the consumer layers after it (kind "mask": they mask to the
            # published blocks). A layer BEFORE the source (`cand == ""`, the ratio-2 sources) has no
            # candidate to consume and nothing reads its block maxima -- the source's own bmax overwrites
            # cand_list later in the same step. Running the bmax arm there paid the block-merge chain (6
            # nodes a tile, a second sequential chain beside the score merge) for outputs that were
            # thrown away. With no `ixc2` the step program's arm select falls back to the PLAIN arm (arm
            # 0) for every register state (`_step_program`'s `index()`), so those layers run the plain
            # chain: the same listing (the bmax arm's listing is its unmasked score merge), fewer nodes.
            ops["ixc2"] = chain_ops("mask" if cand == "user" else "bmax")
        # the running block merge lists cand_list itself (last tile), so no separate ixbl selection tail.
        ops["ixc_tail"] = []
        if cand == "user" and self.ixc_launches(s):
            # query-block batches: each scores only its own columns into the bounded (kc, sparse_batch) staging,
            # then selects; the column slices keep every bound section 256-byte aligned (sparse_batch a mult of 64)
            sb, per = self.sparse_batch(s), self.ixc_launches(s)
            ct = self.cfg.candidate_topk_blocks
            ops["ixsp"] = []
            for b in range(self.ixsc_batches(s)):
                co = b * sb
                q8o, wo = L.INDEX_DIM * L.INDEX_HEADS * co, 4 * L.INDEX_HEADS * co
                for j in range(per):
                    ops["ixsp"].append(
                        self._op(
                            self.r["ixc", s],
                            layer,
                            {
                                **head,
                                "ix_slots": t("ixsc.rec") + 4 * L.IX_SLOT_STRIDE * s.ix_slots * (b * per + j),
                                "ix_score": self.io["ix_score_sparse"],
                                "ix_cpos": self.io["ix_cpos"],
                                "cmp_loff": lof,
                                "cmp_blocks": t(f"cmp_blocks{ratio}") + 4 * self.pages * co,
                                "ix_q8": self.io["ix_q8"] + q8o,
                                "ix_qs": self.io["ix_qs"] + wo,
                                "ix_w": self.io["ix_w"] + wo,
                                "cand_list": self.io["cand_list"] + 4 * ct * co,
                                "cand_slots": self.io["cand_slots"] + 4 * 8 * co,
                            },
                        )
                    )
                ops["ixsp"].append(
                    self._op(
                        self.r["sel", s, "user", "sparse"],
                        layer,
                        {
                            "ix_cbase": self.ix_czero,
                            "ix_score": self.io["ix_score_sparse"],
                            "ix_cpos": self.io["ix_cpos"],
                            "ix_vis": t(f"ix_vis{ratio}") + 4 * co,
                            "ix_visc": t("ix_visc") + 4 * co,
                            "ix_list": io("ix_list") + 4 * L.INDEX_RUN * co,
                            "ix_lslots": io("ix_lslots") + 4 * 8 * co,
                        },
                    )
                )
            ops["ixsp_tail"] = []
        return ops

    def _attn_tile_ops(self, s: Shape, layer: int, common: dict, tail: dict, t) -> list:
        """The bounded attention stream's per-query-tile launches: T/Q tiles, each binding tile_off + its
        q_all / cs_inv / o_out column slice (mirrors ixsc_batches). The listed gather reads the FULL ix_list /
        ix_lslots / cmp_blocks at column tile_off+q; the window gather reads the global positional win_pages
        table + the per-column wslots klen + meta (pos0). The tiles write o_out's columns, then out_wo projects
        the full T output."""
        d, T = self.d, s.T
        D, nh = d.head_dim, d.heads
        Q = min(L.ATTN_TILE_Q, T)
        cs = "cs1" if self._ratio(layer) else "cs0"
        ops = []
        for tile in range(T // Q):
            co = tile * Q
            ops.append(
                self._op(
                    self.r["out_tile", s],
                    layer,
                    {
                        **common,
                        **tail,
                        "q_all": self.io["q_all"] + 2 * D * nh * co,
                        "ix_list": self.io["ix_list"],
                        "ix_lslots": self.io["ix_lslots"],
                        "tile_off": self.attn_tile_off[s] + 256 * tile,
                        "cs_inv": t(cs + "_inv") + 4 * 128 * co,
                        "o_tile": self.io["o_out"] + 4 * D * nh * co,
                        "win_pages": t(f"win_pos.{layer}"),
                        "wslots": t("wslots"),
                    },
                )
            )
        return ops

    # ------------------------------------------------------------------ weights
    def _load(self, barrier) -> dict[str, int]:
        cfg, src, sl = self.cfg, self.src, self.sl
        self.loader = loader = WeightLoader(self.device, self.recipes)
        files = weight_file_bytes(self.checkpoint, "*.safetensors")
        self.device.begin_load(files // self.nranks)

        def put(prefix: str, parts: dict[str, np.ndarray]) -> None:
            loader.load((prefix + name, a, "plain") for name, a in parts.items())

        put(
            "",
            {
                "emb": src.read("embed.weight"),
                "head": kperm(src.read("head.weight", sl.vocab)),
                "norm": (src.read("norm.weight").astype(np.uint32) << 16).view(
                    np.float32
                ),
            },
        )
        for layer in range(self.n_layers):
            if barrier is not None:
                barrier()  # the ranks read each layer's shards together
            t0 = time.time()
            progress.note(f"layer {layer + 1} of {self.n_layers}")
            parts = prepare_layer(src, cfg, layer, sl)
            if cfg.compress_ratios[layer]:
                parts.update(prepare_compressed(src, cfg, layer))
            if layer in self.engram_layers:
                parts.update(prepare_engram(src, layer))
            put(f"l{layer}.", parts)
            del parts
            if layer in self.engram_layers and self.engram == "card":
                self._load_table(loader, layer)
            self.log(f"layer {layer} in {time.time() - t0:.0f} s")
        for k in range(self.stages):
            t0 = time.time()
            put(f"l{self.n_layers + k}.", prepare_draft_stage(src, cfg, k, sl))
            self.log(f"DSpark stage {k} in {time.time() - t0:.0f} s")
        self.device.end_load()
        self._draft_names(loader.w)
        return loader.w

    def _draft_names(self, w: dict[str, int]) -> None:
        """The DSpark tensors the inject and Markov graphs read by plain names (their stage's copies)."""
        if not self.stages:
            return
        first, last = self.n_layers, self.n_layers + self.stages - 1
        for name in ("main_proj", "main_proj.s", "main_norm"):
            w[name] = w[f"l{first}.{name}"]
        for name in ("mk_embed", "mk_head"):
            w[name] = w[f"l{last}.{name}"]
        for k in range(self.stages):
            for name in ("wkv", "wkv.s", "kv_norm"):
                w[name.replace("wkv", f"wkv{k}").replace("kv_norm", f"kv_norm{k}")] = w[
                    f"l{self.n_layers + k}.{name}"
                ]

    @property
    def eg_rows_r(self) -> int:
        """rows of the Engram wkv product each rank computes in a sharded decode step"""
        return (L.NS + 1) * self.d.hidden // self.d.ranks

    def eg_sharded(self, s: Shape) -> bool:
        """whether a step of shape ``s`` computes the Engram wkv product in rank slices and all-gathers it"""
        return self.engram == "card" and self.d.ranks > 1 and self.d.gathered(s.T)

    def hashed(self, s: Shape) -> bool:
        """whether a step of shape ``s`` hashes its Engram rows on the device (decode, tables on the cards)"""
        return self.engram == "card" and not s.prefill

    def _engram_hash(self):
        if self._hash is None:
            from tokenizers import Tokenizer

            from resin.models.deepseek_v41.engram import EngramHash

            self._hash = EngramHash.build(
                self.cfg, Tokenizer.from_file(str(self.checkpoint / "tokenizer.json"))
            )
        return self._hash

    def engram_record_vocabulary(self) -> tuple[int, int] | None:
        """(the Engram map's token count, its pad token): what the runner's token record may hold, or None when the
        model has no Engram layers -- nothing hashes a record then, so it holds the tokens it is given.

        The count is the map's own length, which is the tokenizer's vocabulary WITH its added tokens (129283 for
        this checkpoint): not ``cfg.vocab_size`` (129280, three short) and not
        ``cfg.engram_compressed_vocab_size`` (99092, the compressed id space the map's VALUES live in). It is the
        same map ``_native_fill`` hands the native ``Engram``, so the record and the hash agree on it."""
        if not self.engram_layers:
            return None
        h = self._engram_hash()
        return (len(h.token_map), int(h.pad_token))

    def _hash_tables(self) -> None:
        """Each Engram layer's ``eg_hash`` tables (``eg_a0``, ``eg_hp``), uploaded once."""
        h = self._engram_hash()
        self.eg_vocab = len(h.token_map)
        for layer in self.engram_layers:
            if f"l{layer}.eg_a0" in self.w:
                continue
            for name, a in engram_hash_tables(
                h, self.cfg.engram_layer_ids.index(layer)
            ).items():
                self.w[f"l{layer}.{name}"] = address = self.device.malloc(
                    max(256, a.nbytes)
                )
                self.device.h2d(address, np.ascontiguousarray(a))

    def _load_table(self, loader: WeightLoader, layer: int) -> None:
        """This rank's rows of an Engram table, converted in chunks."""
        dev, w = self.device, loader.w
        total = self.src.info(f"layers.{layer}.engram.embed.weight")[1][0]
        rows = table_rows(total, self.rank, self.nranks)
        n = rows.stop - rows.start
        w[f"l{layer}.eg_table"] = table = loader.malloc(256 * n)
        w[f"l{layer}.eg_rs"] = scales = loader.malloc(4 * n)
        w[f"l{layer}.eg_row0"] = rows.start
        w[f"l{layer}.eg_rows"] = n
        for first, data, rs in engram_table(self.src, layer, rows):
            dev.h2d(table + 256 * first, data)
            dev.h2d(scales + 4 * first, rs)

    # ------------------------------------------------------------------ host-Engram tables
    def _load_host_tables(self) -> None:
        """Host-Engram: hold the lookup tables in host RAM as a file-backed MAP_SHARED mmap of the
        checkpoint shards (one physical copy shared by the ranks through the page cache), in FILE
        format (256 OCP E4M3 codes + 8 E8M0 scale bytes per row). Prewarm them resident, check
        residency with mincore and log it (report if low — never silently fall back), reject e8m0
        0xFF scales at load, and keep numpy views of each layer's weight (rows,256) u8 and scale
        (rows,8) u8. The Rust fill gathers and dequantizes these per step; nothing is uploaded here."""
        import ctypes
        import json
        import mmap
        import os
        import struct

        from resin_models_gaudi.deepseek_v41.weights import (
            _reject_nan_engram_scales,
            reader,
        )

        src = reader(self.checkpoint)
        shards = {
            layer: src.weight_map[f"layers.{layer}.engram.embed.weight"]
            for layer in self.engram_layers
        }
        # prewarm each distinct shard once (a sequential read pulls it into the page cache)
        if self.engram_prewarm:
            for shard in sorted(set(shards.values())):
                self._prewarm_shard(self.checkpoint / shard)
        page = os.sysconf("SC_PAGE_SIZE")
        libc = ctypes.CDLL(None, use_errno=True)
        for layer, shard in shards.items():
            path = self.checkpoint / shard
            fd = os.open(path, os.O_RDONLY)
            try:
                header_bytes = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                header = json.loads(os.pread(fd, header_bytes, 8))
                base = 8 + header_bytes
                name = f"layers.{layer}.engram.embed"
                # Python's mmap defaults to MAP_SHARED: the ranks share one physical copy
                mapping = mmap.mmap(fd, path.stat().st_size, prot=mmap.PROT_READ)
            finally:
                os.close(fd)
            raw = np.frombuffer(mapping, np.uint8)
            woff = base + header[f"{name}.weight"]["data_offsets"][0]
            soff = base + header[f"{name}.scale"]["data_offsets"][0]
            rows = header[f"{name}.weight"]["shape"][0]
            weight = raw[woff : woff + rows * 256].reshape(rows, 256)
            scale = raw[soff : soff + rows * 8].reshape(rows, 8)
            _reject_nan_engram_scales(scale)
            # mincore over the whole mapping (raw starts at the page-aligned mmap base)
            pages = (raw.nbytes + page - 1) // page
            vec = (ctypes.c_ubyte * pages)()
            if libc.mincore(ctypes.c_void_p(raw.ctypes.data), ctypes.c_size_t(raw.nbytes), vec) != 0:
                raise OSError(ctypes.get_errno(), f"mincore {shard}")
            resident = sum(1 for v in vec if v & 1) / pages
            self.log(
                f"ds41 host-Engram layer {layer}: {rows} rows from {shard}, {resident:.1%} resident"
            )
            if resident < 0.95:
                self.log(
                    f"WARNING: host-Engram layer {layer} ({shard}) is only {resident:.1%} resident "
                    "after prewarm; the per-step gather will fault pages (no fallback is taken)"
                )
            self.eg_host[layer] = (weight, scale)
            # hold the mapping and its views alive for the model's lifetime (the views export buffers)
            self._eg_host_maps.append((mapping, raw, weight, scale))

    @staticmethod
    def _prewarm_shard(path) -> None:
        """Read a shard once, sequentially, into the page cache so the mmap gather is RAM-resident."""
        import os

        fd = os.open(path, os.O_RDONLY)
        try:
            view = memoryview(bytearray(1 << 30))
            offset, size = 0, path.stat().st_size
            while offset < size:
                read = os.preadv(fd, [view], offset)
                if read <= 0:
                    break
                offset += read
        finally:
            os.close(fd)

    # ------------------------------------------------------------------ buffers and graphs
    @property
    def img_columns(self) -> int:
        """The `img` buffer's width: the batch's full-size image spans, at least one bucket.

        The graph declares `img` at exactly this width (`_graphs` passes `img_tokens`), and the
        allocation and the declaration must be the same number - a declaration wider than the
        allocation is the `img`-width bug mirrored."""
        return max(TMAX, self.max_batch_size * VISION_MAX_IMAGE_TOKENS)

    def _buffers(self) -> None:
        d, dev, T = self.d, self.device, TMAX
        H, D, nh = d.hidden, d.head_dim, d.heads
        # a CP4 round bands four of the index tables per slice (`ix_band_bytes`), so at `cp4_tp = 4096` they
        # must hold `nsl * R` columns; the step's TMAX alone refused the round by name at that width
        _ix_band = ix_band_bytes(T, self.cp4_tp if self.cp4_requested else None)

        def buf(nbytes: int) -> int:
            return self._malloc(max(256, -(-nbytes // 256) * 256))

        def const(array: np.ndarray) -> int:
            a = np.ascontiguousarray(array)
            address = buf(a.nbytes)
            dev.h2d(address, a)
            # a constant: uploaded once here, never rewritten, so the scratch poison must skip it
            self._constants.add(address)
            return address

        f = np.float32
        self.pzero = const(np.zeros((max(TMAX, GATHER_T * self.nranks), H), f))

        def identity(t: int) -> np.ndarray:
            """(24, t) in numpy: pre one-hot(0), post 0, comb I"""
            c = np.zeros((24, t), f)
            c[0] = 1.0
            c[8 + np.arange(4) * 5] = 1.0
            return c

        self.c_identity = {
            t: const(identity(t)) for t in (*DECODE_BUCKETS, *PREFILL_BUCKETS)
        }
        # the bounded attention stream's per-tile step-column offset (tile*Q), each tile in its own 256-byte
        # (64 i32) slot so the tile_off section base is 256-aligned for every tile (sections validate at 256)
        self.attn_tile_off = {}
        for s in self.shapes:
            if s.prefill:
                Q = min(L.ATTN_TILE_Q, s.T)
                nt = s.T // Q
                a = np.zeros((nt, 64), np.int32)
                for tile in range(nt):
                    a[tile, 0] = tile * Q
                self.attn_tile_off[s] = const(a)
        self.loff = {
            o: const(np.array([self.geo.owner_offset(o), -1] + [0] * 62, np.int32))
            for o in self.geo.owners
        }
        self.x = [buf(4 * 4 * H * T) for _ in range(3)]
        self.cbuf = [buf(4 * 24 * T), buf(4 * 24 * T)]
        # the mHC site's r (1/rms of a token's flattened streams), (64, T) f32, one bound buffer so every graph
        # reads the same values.
        self.rt = buf(4 * 64 * T)
        self.pbuf = [buf(4 * H * T), buf(4 * H * T)]
        self.pall = [
            buf(4 * H * GATHER_T * self.nranks) for _ in range(2)
        ]  # the partials all-gathered
        W = nh * T
        self.io = {
            "rt": self.rt,
            # the image spans' features, (H, T) f32 in the card's layout (dim 0 contiguous),
            # packed in span order, and the flat (3 * (MAX_SPANS + 1),) i32 table `rg_splice_f32`
            # reads: [nspans, 0, 0], then [first, count, off] per span with `off` into the packed
            # block. The runner fills them before a step whose prompt has an image; a
            # text step never launches the graph that reads them. One table, any count: the
            # kernel reads its count at run time, so one compiled graph serves any number of
            # images.
            # only when this runner serves images, and sized for the **batch**, not one bucket: a
            # batched step packs every splicing row's features into this one buffer, so `TMAX`
            # columns (2048) held only three full-size images - a 1024x1024 span is 652 - and the
            # fourth raised the runner's refusal and failed the whole step, text rows included.
            # `max_batch_size` full-size spans is what the batch target needs.
            **(
                {
                    "img": buf(4 * H * self.img_columns),
                    "img_span": buf(12 * (L.MAX_SPANS + 1)),
                    "img_shape": (H, self.img_columns),
                    "img_span_len": 3 * (L.MAX_SPANS + 1),
                }
                if self.media
                else {}
            ),
            "q_all": buf(2 * D * W),
            "o_out": buf(4 * D * W),
            "win_stored": buf(256),  # window store marker (a persistent output keeps the store alive when the
            # fused gather reads the keys after the pre-graph has written them; else Synapse DCE removes the store)
            "o1": buf(4 * D * W),
            "m1": buf(4 * W),
            "l1": buf(4 * W),
            "ix_q8": buf(L.INDEX_DIM * L.INDEX_HEADS * T),
            "ix_qs": buf(4 * L.INDEX_HEADS * T),
            "ix_w": buf(4 * L.INDEX_HEADS * T),
            # the per-column tables a CP4 round bands PER SLICE, so their width is the step's TMAX or the
            # round's `nsl * R` columns, whichever is wider (`ix_band_bytes`; TMAX for every ordinary step)
            "ix_thr2": buf(_ix_band["ix_thr2"]),
            # the ordinary window attention's softmax statistics (Mp, S) for the debug comparison; sized for the
            # widest window shape (heads*qb rounded up, times the window's slots)
            # the window attention's softmax statistics and raw output, for the head-for-head comparison with
            # the CP4 round. `o` is (head_dim, heads*T) and the widest shape the bind guard has seen declares
            # (512, 16*T, 1), so it is sized from that: 512 lanes * heads * the largest prefill bucket.
            "win_dbg_mx": buf(4 * 2048 * 64),
            "win_dbg_ls": buf(4 * 2048 * 64),
            "win_dbg_o": buf(4 * 512 * 16 * 2048),
            # the window graph's own q, (head_dim, heads * T) bf16: `heads * T` is 32768 on BOTH arms
            # (16 * 2048 ordinary, 64 * 512 for a round), so one width serves the pair
            "win_dbg_q": buf(2 * D * 32768),
            # group 0's wo_a product, (o_lora, T) f32: 8 MB at the widest prefill bucket
            "win_dbg_ola0": buf(4 * d.o_lora * T),
            # the whole concatenation, (o_lora * groups, T) f32
            "win_dbg_cat": buf(4 * d.o_lora * d.groups * T),
            # the fp8 activation the wo_b GEMM consumes and its per-token scale
            "win_dbg_q8": buf(-(-(d.o_lora * d.groups) // 256) * 256 * T),
            "win_dbg_qs": buf(4 * T),
            "ix_list": buf(_ix_band["ix_list"]),
            "ix_lslots": buf(_ix_band["ix_lslots"]),
            # the sparse arm's compact scores and positions, bounded to ONE query-block batch (kc, SPARSE_BATCH):
            # each batch scores only its own columns, so the staging never grows with the step's T (the OOM fix)
            "ix_score_sparse": buf(4 * max(1, self.kc) * SPARSE_BATCH),
            "cand_thr": buf(4 * 64 * T),
            "cand_list": buf(4 * max(1, self.cfg.candidate_topk_blocks) * T),
            "cand_slots": buf(4 * 8 * T),
            "ix_cpos": buf(4 * max(1, self.kc) * SPARSE_BATCH),
            "cmp_sink": buf(256),
            "cmp_stored": buf(256),
            # a part's sink each (prefill index launches); the rows arm needs two per key tile (qacc + place)
            "ix_sink": buf(256 * max(8, 2 * (-(-self.kmax // INDEX_KEYS))) if IX_ROWS else 256 * 8),
            "ix_thr": buf(4 * 64 * T),
            # decode: each rank's rows of the Engram wkv product, and all of them gathered
            "eg_kv": buf(4 * self.eg_rows_r * MAX_T),
            "eg_kv_all": buf(4 * self.eg_rows_r * MAX_T * d.ranks),
        }
        # the span table is zeroed: `rg_splice_f32` reads its span count out of the buffer, and
        # `synDeviceMalloc` does not zero (the arena and the state are memset for the same reason).
        # With the count at 0 the kernel is a plain copy, so a splice arm that is selected by
        # mistake copies rather than reading whatever the allocation held.
        if self.media:
            dev.memset32(self.io["img_span"], 0, self.io["img_span_len"] // 4)
        # eg_emb is the card-engram embedding scratch; host-engram keeps embeddings in the step table, so the
        # (256*J, T) f32 buffer is unused there — drop it (design §3.2).
        if self.engram == "card":
            self.io["eg_emb"] = buf(4 * 256 * J * T)
        if self.stages:  # DSpark: the target layers' stream means, the draft tokens, the inject stores' sinks
            for k in range(len(self.cfg.dspark_target_layer_ids)):
                self.io[f"dsp_main{k}"] = buf(4 * H * TMAX)
            self.io["dsp_out"] = buf(4 * self.block * MAX_T)
            for k in range(self.stages):
                self.io[f"dsp_sink{k}"] = buf(256)
        # the tiled indexer: a merge group's running candidates and its own keys, alternating between the group
        # that reads and the group that writes, and the running candidates' positions
        pairs = max((L.INDEX_RUN + self.ix_rows(s)) * s.T for s in self.shapes)
        self.ix_merge = [buf(4 * pairs), buf(4 * pairs)]
        self.ix_pos = [buf(4 * L.INDEX_RUN * T) for _ in range(2)]
        # the bucketed chain's device-resident running top-512 carried ACROSS G-tile recipes: recipe k reads
        # ix_rbuf[k%2]/ix_pbuf[k%2] (the previous recipe's ix_rout/ix_pout) and writes ix_rbuf[(k+1)%2]. Constant
        # in the context (run rows, not kmax) — the hierarchical merge's running set never leaves the device.
        self.ix_rbuf = [buf(4 * L.INDEX_RUN * T) for _ in range(2)]
        self.ix_pbuf = [buf(4 * L.INDEX_RUN * T) for _ in range(2)]
        # the row-chunked selection's score slab, (kmax, R) f32: R from the budget so kmax*R*4 <= budget.
        # ONLY allocated for the rows arm -- on the tiled path it is 268 MB per rank of dead memory, taken out
        # of the KV pool's budget for nothing.
        self.ix_row_R = ix_row_chunk(self.kmax)
        self.ix_slab_cols = ix_slab_cols_for(self.kmax)
        # (kvis, ix_slab_cols) f32: one COLUMN CHUNK, so 4*kmax*128 = 0.24609375 GiB at 512k instead of
        # 4*kmax*TMAX = 3.9375 GiB. The step runs ix_col_chunks chunks over this one allocation.
        # the slab holds (kvis, cols) scores and kvis is kmax ROUNDED UP to whole INDEX_KEYS tiles, so sizing
        # it at kmax under-runs the selection graph's declaration by up to one tile (2047 * cols * 4 bytes);
        # size it at the ratio-1 tile count, which is the largest of the two ratios.
        self.ix_slab_kvis = self.ix_chunks(1) * INDEX_KEYS
        self.ix_slab = buf(4 * self.ix_slab_kvis * self.ix_slab_cols) if IX_ROWS else 0
        # `ix_cbase` for a launch that covers a WHOLE step (the tiled chain, the sparse arm): a slot record whose
        # lane 5 is 0, so the listing's columns are unchanged there
        self.ix_czero = buf(4 * L.IX_SLOT_STRIDE) if IX_ROWS else 0
        # the rows arm's candidate-block maxima over the slab (index_cand_src_graph's ds_ix_bmax_nat output):
        # one (kmax / 8, cols) block-max array, cols <= MAX_T (decode shapes only -- the candidate source's
        # block publication for the sparse user layers), so 4 * kb * MAX_T bytes
        self.ix_cand_bmax = buf(4 * self.kb * MAX_T) if IX_ROWS else 0
        # its zeroed slot-record table for ix_list (ix_cbase): a SEPARATE section from the ix_none const --
        # two sections at one address is a launch-time "Sections' validation failure" (status 30)
        self.ix_cand_cbase = const(np.zeros((L.IX_SLOT_STRIDE, 1), np.int32)) if IX_ROWS else 0
        # the prefilter selection's packed-entry count per column (8*512 = 4096, constant): a const upload.
        # ix_visb (the block count per column) is the table's own, written by the fill for the bmax arm.
        self.ix_visc = buf(4 * TMAX) if IX_ROWS else 0
        if IX_ROWS:
            # the packed-entry count a prefiltered selection scans: 8 entries per kept block. A stale 8*512 here
            # would stop the second pass 64 blocks short of the 576 blocks the prefilter keeps.
            self.device.h2d(self.ix_visc, np.full(TMAX, 8 * PREFILTER_BLOCKS, np.int32))
            # A CONSTANT, so the scratch poison must skip it -- and it was the ONE attach-time upload out of
            # 24 that was not in `_constants` (it is a bare `h2d`, not a `const()` call), so the poison DID
            # write it. Poisoned, its packed-entry count reads as 1.5e9 and the prefilter's second pass runs
            # past its buffer, which is a false positive of exactly the kind the rope tables already caused.
            # It needs > 32768 visible keys to matter, so it is inert at the 4096-token arms and those results
            # stand -- which is precisely why it was missed: it is invisible in the configuration in use.
            #
            # NOTE the name collision that hid it from an audit: there are TWO `ix_visc`. The HOST table
            # (`_Tables`, written by the fill every step at `ds41/mod.rs`) is correct and is what the sparse
            # arm reads; this is a separate DEVICE buffer. Anyone asking "who writes ix_visc" finds the fill
            # and concludes it is fine.
            self._constants.add(self.ix_visc)
        # per-row-chunk first column (a 1-element i32 per chunk), for the rows arm's q8 re-layout
        # the candidate source's running top-INDEX_BLOCKS BLOCK list, carried across G-tile recipes exactly like
        # ix_rbuf/ix_pbuf (recipe k reads [k%2], writes [(k+1)%2]). Bounded (INDEX_BLOCKS, T), not (kb, TMAX): the
        # full block-maxima array is never published. ix_bbase[tt] = tt*BLOCK_TILE (the tile's first block index).
        self.ix_brbuf = [buf(4 * L.INDEX_BLOCKS * T) for _ in range(2)]
        self.ix_bpbuf = [buf(4 * L.INDEX_BLOCKS * T) for _ in range(2)]
        _ntiles = max(self.ix_chain_recipes(r) * IX_CHAIN_G for r in (1, 2))
        _bb = np.zeros((_ntiles, 64), np.int32)
        for _tt in range(_ntiles):
            _bb[_tt, 0] = _tt * L.BLOCK_TILE
        self.ix_bbase = const(_bb)
        self.ix_tile = buf(4 * max(self.ix_rows(s) * s.T for s in self.shapes))
        self.ixcap = {}
        if _os.environ.get("RESIN_DS41_IXCAP"):
            _rows = max(self.ix_rows(s) for s in self.shapes if not s.prefill)
            for _l in self.cfg.index_source_layers:
                self.ixcap[_l] = buf(4 * _rows * MAX_T)
            self.ixcap_list = buf(4 * L.INDEX_TOP * TMAX)
            self.ixcap_tile = buf(4 * max(self.ix_rows(s) * s.T for s in self.shapes if s.prefill))
            _mg = max(self.ix_groups(s, r) for s in self.shapes if s.prefill for r in (1, 2))
            self.ixcap_pos = buf(4 * _mg * L.INDEX_RUN)
            self.ixcap_score = buf(4 * _mg * L.INDEX_RUN)
            self.ixcap_groups = _mg
            # per-layer DECODE selection (ix_list col0) and score tile, captured after each layer's index ops
            self.ixcap_dl = {_l: buf(4 * L.INDEX_TOP * MAX_T) for _l in self.cfg.index_source_layers}
            self.ixcap_dt = {_l: buf(4 * _rows * MAX_T) for _l in self.cfg.index_source_layers}
            # COMPREHENSIVE per-layer capture: decode step0 col0 (d) and prefill last-real-col reg7 (p)
            _prows = max(self.ix_rows(s) for s in self.shapes if s.prefill)
            _H4 = 4 * self.d.hidden
            self.cap = {}
            for _l in self.cfg.index_source_layers:
                self.cap[_l] = {
                    "d_q8": buf(L.INDEX_DIM * L.INDEX_HEADS), "d_qs": buf(4 * L.INDEX_HEADS),
                    "d_w": buf(4 * L.INDEX_HEADS), "d_list": buf(4 * L.INDEX_TOP),
                    "d_lslots": buf(4 * 8), "d_tile": buf(4 * _rows), "d_x": buf(_H4 * 4),
                    "p_q8": buf(L.INDEX_DIM * L.INDEX_HEADS), "p_qs": buf(4 * L.INDEX_HEADS),
                    "p_w": buf(4 * L.INDEX_HEADS), "p_list": buf(4 * L.INDEX_TOP),
                    "p_lslots": buf(4 * 8), "p_tile": buf(4 * _prows), "p_x": buf(_H4 * 4),
                }
        # RESIN_DS41_PFLIST: capture every index source layer's full prefill top-512 list (512, T) after its
        # index ops, for the differential fidelity gate against the checkpoint reference (default off)
        self.pf_list = {}
        self.pf_lslots = {}
        self.pf_meta = None
        if _os.environ.get("RESIN_DS41_PFLIST"):
            for _l in self.cfg.index_source_layers:
                if _l < self.n_layers:
                    self.pf_list[_l] = buf(4 * L.INDEX_TOP * TMAX)
                    self.pf_lslots[_l] = buf(4 * 8 * TMAX)
            self.pf_meta = buf(8)  # the last prefill chunk's (pos0, n) from meta
            self.pf_cand = buf(4 * max(1, self.cfg.candidate_topk_blocks) * TMAX)  # L20's candidate block list
        self.logits = buf(4 * d.vocab * TMAX)
        # The compact, all-gathered vocabulary slices: a prefill head writes at most HEAD_COLS columns
        # (or the full head for prompt logprobs, whose scorer gathers one run at a time from `logits`),
        # and decode has at most MAX_T <= HEAD_COLS. The full per-rank scratch above is retained for the
        # arbitrary-column prompt-logprob path; this buffer is what the sampler and score download read.
        self.logits_all = buf(4 * d.vocab * HEAD_COLS * self.nranks)
        self.sampled_buf = buf(_SAMPLED_BYTES)
        self.sampled = {n: self.sampled_buf + off for n, off in _SAMPLED.items()}
        self.sample_table = buf(_SAMPLE_TABLE)

    def _graphs(self) -> dict[tuple, object]:
        dev, d, cfg, nb = self.device, self.d, self.cfg, self.arena_blocks
        graphs: dict[tuple, object] = {}
        R = self.state_rows
        for s in self.shapes:
            T, qb = s.T, s.qb
            graphs["embed", s] = L.embed_graph(dev, d, T, cfg.vocab_size)
            if self.media:
                graphs["embed_img", s] = L.embed_graph(
                    dev, d, T, cfg.vocab_size, media=True,
                    img_tokens=self.img_columns,  # exactly the `img` buffer's width
                )
            graphs["ffn", s] = L.ffn_graph(dev, d, T, paged=s.prefill and T >= PAGED_T)
            graphs["head", s] = L.head_graph(dev, d, T)
            if s.prefill:
                graphs["head_sel", s] = L.head_columns_graph(dev, d, T, HEAD_COLS)
            if self.stages:
                taps = len(cfg.dspark_target_layer_ids)
                graphs["inject", s] = L.inject_graph(dev, d, T, self.stages, nb, taps)
                rows = [
                    b
                    for b in range(1, DSPARK_ROWS + 1)
                    if not s.prefill and bucket(b * self.block, False) == T
                ]
                if rows:  # a draft step's shape
                    graphs["dsp_attn", s] = L.draft_attention_graph(
                        dev, d, T, s.win_slots, s.win_keys, nb, self.block
                    )
                    graphs["dsp_ffn", s] = L.ffn_graph(dev, self.d_draft, T)
                    for b in rows:
                        graphs["dsp_markov", s, b] = L.markov_graph(
                            dev, d, T, b, self.block, self.nranks, cfg.vocab_size
                        )
            for layer in range(self.n_layers):
                key = self._attention_key(layer, s)
                if key in graphs:
                    continue
                kind, ratio, owner, source, residual, capture = (
                    key[0],
                    key[2],
                    key[3],
                    key[4],
                    key[5],
                    key[6],
                )
                if capture and kind == "win":
                    raise NotImplementedError(
                        "a DSpark target layer without compression"
                    )
                if kind == "win":
                    graphs[key] = L.attention_window_graph(
                        dev,
                        d,
                        T,
                        s.win_slots,
                        s.win_keys,
                        nb,
                        residual=residual,
                        query_block=qb,
                        # the ordinary arm's window softmax statistics, for the head-for-head comparison
                        dbg="win_dbg" if _win_dbg() else "",
                    )
                elif kind == "attn":
                    graphs[key] = L.attention_graph(
                        dev, d, T, s.win_slots, s.win_keys, nb, self.pages, ratio=ratio, residual=residual,
                        query_block=qb, capture=capture,
                    )  # fmt: skip
                    if self.dense(s):
                        graphs[key + ("dense",)] = L.attention_graph(
                            dev, d, T, s.win_slots, s.win_keys, nb, self.pages, ratio=ratio, residual=residual,
                            query_block=qb, capture=capture, dense=DENSE_KEYS, scores=self.ix_rows(s),
                        )  # fmt: skip
                else:
                    # window_attn=False for EVERY shape: prefill's fused listed path and decode's fused listed
                    # path both gather their own window blocks from the arena, so the pre-graph window
                    # attention part (o1/m1/l1) is dead work (decode used to compute it twice); win_stored,
                    # a persistent output, keeps the window STORE alive without a consumer.
                    graphs[key] = L.attention_pre_graph(
                        dev, d, T, s.win_slots, s.win_keys, nb, ratio=ratio, owner=owner, source=source,
                        groups=s.groups2 if ratio > 1 else T, state_rows=R, residual=residual, query_block=qb,
                        capture=capture, window_attn=False,
                    )  # fmt: skip
            if not WINDOW_ONLY and any(cfg.compress_ratios[i] for i in range(self.n_layers)):
                rows, top = self.ix_rows(s), cfg.candidate_topk_blocks
                graphs["ix", s] = L.index_score_graph(
                    dev, d, T, s.ix_slots, INDEX_KEYS, nb, rows, query_block=qb,
                    parts=self.ix_parts(s), cpages=self.pages,
                )  # fmt: skip
                for r in (1, 2):
                    graphs["ixg", s, r] = L.index_gslot_graph(
                        dev, d, T, self.ix_rec_stride(s), 1, 1,
                        s.blocks, s.qb, r, self.ix_tiles_padded(r), INDEX_KEYS,
                        L.INDEX_RUN, PAGE_TOKENS,
                    )  # fmt: skip
                # the bucketed G-tile index chain (plain / candidate-bmax / consumer-mask): each recipe unrolls
                # IX_CHAIN_G tiles into ONE launch carrying the running top-512 device-resident; recipe 0 starts
                # fresh (carry=False), later recipes fold the incoming running set (carry=True). One slot per
                # query block (s.blocks); the record stride is ix_rec_stride for 256-aligned section bases.
                    if IX_ROWS:
                        # the rows arm: the chain's own per-tile score body, G=IX_CHAIN_G tiles per recipe (dep-
                        # chained, each tile's qacc_o writing a graph-local (C, T) that ix_tile_place copies into
                        # its row range of the full (kvis, T) slab), then ONE selection over the slab (the
                        # candidate-pruned prefilter on prefill; the plain one-pass selection on decode until a
                        # tie differential proves the prefilter's 576-block superset identical there). Launches
                        # per layer: ceil(ntiles/G) + 1 -- the chain's count. No running set, no merge, no
                        # row chunks. BOTH shapes and BOTH ratios take it: decode used to keep the tiled chain
                        # (whose per-tile running merge is the 200k context term), and the "rows arm lost the
                        # needle at T=1" note was the slot-record-width bug fixed in 6d482dd.
                        graphs.update(self.rows_arm_graphs(dev, d, s, r, nb, rows_arm_query_block(s)))
                for kind in ("plain", "bmax", "mask"):
                    for carry in (False, True):
                        graphs["ixchain", s, kind, carry] = L.index_chain_graph(
                            dev, d, T, s.blocks, INDEX_KEYS, nb, L.INDEX_RUN, IX_CHAIN_G,
                            query_block=qb, parts=1, cpages=self.pages, carry=carry, kind=kind,
                            window=self.ix_chain_window(s),
                        )  # fmt: skip
                # (the old index_merge / index_blocks / index_mask / index_block_select graphs were dead — built
                # and compiled but never launched; the bucketed chain above publishes the candidate blocks and
                # the sparse arm selects from them, so they are removed to drop ~5x12 dead compiled recipes.)
                if self.ixc_launches(s):
                    # the sparse arm scores one column's candidate entries per slot (query_block=1) over ONE
                    # query-block batch of sparse_batch columns; the step runs ixsc_batches batches, each binding
                    # its column slice, so the compact staging stays (kc, sparse_batch) — the OOM fix
                    sb = self.sparse_batch(s)
                    graphs["ixc", s] = L.index_score_graph(
                        dev, d, sb, s.ix_slots, INDEX_KEYS, nb, self.kc, query_block=1,
                        cand_top=top, pages=self.pages,
                    )  # fmt: skip
                    graphs["sel", s, "user", "sparse"] = L.index_select_graph(
                        dev, d, sb, self.kc, "user", top, sparse=True
                    )
                if s.prefill:
                    # the bounded online attention stream: one query-tile recipe (10 key-blocks unrolled,
                    # loop-carried acc_o/max/sum) launched T/Q times per layer, then one wo_a/wo_b recipe
                    graphs["out_tile", s] = L.attention_out_tile_graph(
                        dev, d, T, nb, self.pages, win_slots=s.win_slots, win_keys=s.win_keys,
                        win_pages=self.pages,
                    )  # fmt: skip
                    graphs["out_wo", s] = L.attention_out_wo_graph(dev, d, T)
                else:
                    graphs["out", s] = L.attention_out_graph(
                        dev, d, T, nb, self.pages, win_slots=s.win_slots, win_keys=s.win_keys
                    )
                if self.dense(s):
                    graphs["out", s, "dense"] = L.attention_out_graph(
                        dev, d, T, nb, self.pages, dense=DENSE_KEYS, scores=self.ix_rows(s),
                        win_slots=s.win_slots, win_keys=s.win_keys,
                    )
            for layer in self.engram_layers:
                if self.eg_sharded(s):
                    graphs["eg", s] = L.engram_graph(dev, d, T, part="kv")
                    graphs["eg_gate", s] = L.engram_graph(dev, d, T, part="gate")
                else:
                    graphs["eg", s] = L.engram_graph(dev, d, T)
                if self.engram == "card":
                    rows, row0 = (
                        self.w[f"l{layer}.eg_rows"],
                        self.w[f"l{layer}.eg_row0"],
                    )
                    graphs["eg_gather", s, rows, row0] = L.engram_gather_graph(
                        dev, d, T, rows, row0, self.eg_vocab if self.hashed(s) else 0
                    )
            for R_ in (
                (1,) if s.prefill else (1, T)
            ):  # a prefill chunk samples its compact last column
                graphs["sample", s, R_] = sample_graph(dev, d, T, R_, self.nranks)  # type: ignore[arg-type]
        # A prefill sampler reads the compact (V_r, HEAD_COLS, ranks) buffer, never the full scratch.
        compact = Shape(HEAD_COLS, False)
        if compact not in self.shapes:
            graphs["sample", compact, 1] = sample_graph(dev, d, HEAD_COLS, 1, self.nranks)
        return graphs

    def _ratio(self, layer: int) -> int:
        """A layer's compress ratio; 0 for every layer under the window-only diagnostic."""
        return 0 if WINDOW_ONLY else self.cfg.compress_ratios[layer]

    def _attention_key(self, layer: int, s: Shape) -> tuple:
        cfg = self.cfg
        ratio = self._ratio(layer)
        residual = layer not in self.engram_layers
        capture = (
            bool(self.stages) and layer in cfg.dspark_target_layer_ids
        )  # (a DSpark input)
        if not ratio:
            return ("win", s, 0, False, False, residual, capture)
        owner = layer in cfg.kv_source_layers
        source = layer in cfg.index_source_layers
        if (
            not owner and not source and not s.prefill
        ):  # decode: one launch (no index launches between its two parts); prefill streams the out part
            return ("attn", s, ratio, owner, source, residual, capture)
        return ("pre", s, ratio, owner, source, residual, capture)

    def _compile(self) -> None:
        progress.building_graphs()
        graphs = self._graphs()
        # Each compile thread gets its own device context, and a context grows to its recipe's workspace — the
        # largest here is 6.6 GiB (ds41_ffn_paged_T128, 0x1881d0c00) — so two at once already exceed a card's
        # free memory on a cold recipe cache (synDeviceMalloc ... status=26). One at a time fits; the disk cache
        # makes this a first-boot cost only.
        recipes = self.recipes.compile_many(list(graphs.values()), workers=1)
        self.r: dict[tuple, Recipe] = dict(zip(graphs.keys(), recipes, strict=True))
        if __import__("os").environ.get("RESIN_STEP_PROF"):
            # THE HANDLE, NOT THE POSITION IN THE COMPILE ORDER. A `PROF` line carries the recipe HANDLE
            # (`crates/resin-gaudi/src/step.rs`, `prof_line`), so a map keyed by compile position has to be
            # trusted to agree with it -- and the CP4 map's own comment says that can drift. The decode profile
            # is exactly these recipes, so a drifted map would misattribute the very kernels the profile exists
            # to rank. Printed from the recipe itself, as `_cp4_compile` does, so it cannot drift.
            for _k, _recipe in zip(graphs.keys(), recipes, strict=True):
                print(f"PROFNAME\t{_recipe.handle}\t{_k}", flush=True)
        for g in graphs.values():
            g.destroy()
        self.compiles_at_start = self.device.compile_count
        # constant inputs, one buffer per name: ones for rope_b* and one, zeros for the rest, each as large as
        # its largest use
        sizes: dict[str, int] = {}
        for recipe in self.r.values():
            for n, t in recipe.persistent.items():
                if n.startswith(("rope_b", "rope_s", "rope_lp")) or n in (
                    "one",
                    "dep",
                    "ix_none",
                    "rope_pages",
                ):
                    sizes[n] = max(sizes.get(n, 0), t.nbytes)
        self.consts = {}
        for n, nbytes in sizes.items():
            a = np.ones if n.startswith("rope_b") or n == "one" else np.zeros
            self.consts[n] = self._malloc(max(256, nbytes))
            self.device.h2d(self.consts[n], a(max(256, nbytes) // 4, np.float32))

    @property
    def compiles_after_start(self) -> int:
        return self.device.compile_count - self.compiles_at_start

    # ------------------------------------------------------------------ diagnostics
    def dump_full(self, tag: str = "full") -> None:
        """Comprehensive offline-debug dump: per-layer decode-step0 (d_) and prefill-last-real-col (p_)
        q8/qs/w/list/lslots/tile/residual, the candidate arm, arena index pages + page tables + loff,
        with a manifest. Each tensor saved independently so one failure cannot drop the rest."""
        import json as _json
        import os as _os

        import numpy as _np
        dev = self.device
        D = "/tmp/index-merge-fix"
        K = "/tmp/kv-quant-fix/cap"
        _os.makedirs(D, exist_ok=True)
        _os.makedirs(K, exist_ok=True)
        man = {"tag": tag, "rank": self.rank, "tensors": [], "errors": []}
        def save(path, arr):
            _np.save(path, arr)
            man["tensors"].append(_os.path.basename(path))
        H4 = 4 * self.d.hidden
        _drows = max(self.ix_rows(s) for s in self.shapes if not s.prefill)
        _prows = max(self.ix_rows(s) for s in self.shapes if s.prefill)
        specs = [("q8", (L.INDEX_DIM * L.INDEX_HEADS,), _np.uint8), ("qs", (L.INDEX_HEADS,), _np.float32),
                 ("w", (L.INDEX_HEADS,), _np.float32), ("list", (L.INDEX_TOP,), _np.int32),
                 ("lslots", (8,), _np.int32), ("x", (H4,), _np.float32)]
        for layer, cp in getattr(self, "cap", {}).items():
            for pre, shp, dt in specs:
                for ph in ("d", "p"):
                    try:
                        save(f"{D}/cap_{ph}_{pre}_L{layer}_{tag}_r{self.rank}.npy", dev.d2h(cp[f"{ph}_{pre}"], shp, dt))
                    except Exception as e:
                        man["errors"].append(f"{ph}_{pre}_L{layer}: {e}")
            for ph, rows in (("d", _drows), ("p", _prows)):
                try:
                    save(f"{D}/cap_{ph}_tile_L{layer}_{tag}_r{self.rank}.npy", dev.d2h(cp[f"{ph}_tile"], (rows,), _np.float32))
                except Exception as e:
                    man["errors"].append(f"{ph}_tile_L{layer}: {e}")
        for nm, n, dt in [("cand_bmax", self.kb, _np.float32), ("cand_thr", 64, _np.int32),
                          ("cand_list", max(1, self.cfg.candidate_topk_blocks), _np.int32)]:
            try:
                save(f"{D}/{nm}_{tag}_r{self.rank}.npy", dev.d2h(self.io[nm], (n,), dt))
            except Exception as e:
                man["errors"].append(f"{nm}: {e}")
        # arena index pages around the needle + page tables + owner offsets
        try:
            npos = int(_os.environ.get("RESIN_DS41_NEEDLE_POS", "16214"))
            if _os.path.exists("/tmp/other-stingray/needle_pos"):
                npos = int(open("/tmp/other-stingray/needle_pos").read().strip())
            cb1 = dev.d2h(self.table + self.tables[Shape(1, False)].off["cmp_blocks1"], (self.pages,), _np.int32)
            blk = int(cb1[npos // PAGE_TOKENS]) // 1024
            c0, c1 = max(0, blk - 5), min(self.arena_blocks, blk + 15)
            save(f"{K}/arena2_{tag}_r{self.rank}.npy", dev.d2h(self.arena + c0 * 1024 * 512, ((c1 - c0) * 1024 * 512,), _np.uint8))
            save(f"{K}/arenab02_{tag}_r{self.rank}.npy", _np.array(c0, _np.int64))
        except Exception as e:
            man["errors"].append(f"arena2: {e}")
        for r in (1, 2):
            for Tk, tb in self.tables.items():
                if f"cmp_blocks{r}" not in tb.off:
                    continue
                try:
                    cb = dev.d2h(self.table + tb.off[f"cmp_blocks{r}"], (Tk.T * self.pages,), _np.int32).reshape(Tk.T, -1)
                    save(f"{K}/cmpblocks{r}_T{Tk.T}_{tag}_r{self.rank}.npy", cb)
                except Exception as e:
                    man["errors"].append(f"cmpblocks{r}_T{Tk.T}: {e}")
        for o in self.geo.owners:
            try:
                save(f"{K}/loff{o}_{tag}_r{self.rank}.npy", dev.d2h(self.loff[o], (64,), _np.int32))
            except Exception as e:
                man["errors"].append(f"loff{o}: {e}")
        # WINDOW host tables: slots (key0/klen) + per-layer window latent pages (lat.{layer})
        for Tk, tb in self.tables.items():
            if "slots" not in tb.off:
                continue
            try:
                save(f"{K}/wslots_T{Tk.T}_{tag}_r{self.rank}.npy", dev.d2h(self.table + tb.off["slots"], (Tk.win_slots * 8,), _np.int32).reshape(Tk.win_slots, 8))
            except Exception as e:
                man["errors"].append(f"wslots_T{Tk.T}: {e}")
            for layer in range(self.n_layers):
                if f"lat.{layer}" not in tb.off:
                    continue
                try:
                    save(f"{K}/wlat_L{layer}_T{Tk.T}_{tag}_r{self.rank}.npy", dev.d2h(self.table + tb.off[f"lat.{layer}"], (Tk.win_slots * (Tk.win_keys // PAGE_TOKENS),), _np.int32).reshape(Tk.win_slots, -1))
                except Exception as e:
                    man["errors"].append(f"wlat_L{layer}_T{Tk.T}: {e}")
        # WINDOW arena KV: the physical rows the decode (T=1) window lat.0 points at (recent tokens near pt,
        # NOT the needle region). Capture [min_row .. max_row+PAGE_ROWS) so the harness can gather window keys.
        try:
            Tkd = Shape(1, False)
            tbd = self.tables[Tkd]
            if "lat.0" in tbd.off:
                npg = Tkd.win_keys // PAGE_TOKENS
                lat0 = dev.d2h(self.table + tbd.off["lat.0"], (Tkd.win_slots * npg,), _np.int32)
                rows = lat0[lat0 >= 0]
                amax = self.arena_blocks * 1024
                if rows.size and int(rows.min()) >= 0 and int(rows.max()) + PAGE_ROWS <= amax:
                    r0 = int(rows.min())
                    r1 = int(rows.max()) + PAGE_ROWS
                    save(f"{K}/warena_{tag}_r{self.rank}.npy", dev.d2h(self.arena + r0 * 512, ((r1 - r0) * 512,), _np.uint8))
                    save(f"{K}/warena_b0_{tag}_r{self.rank}.npy", _np.array(r0, _np.int64))
                else:
                    man["errors"].append(f"warena: lat0 out of arena range (min={int(rows.min()) if rows.size else -1} max={int(rows.max()) if rows.size else -1} amax={amax})")
        except Exception as e:
            man["errors"].append(f"warena: {e}")
        _json.dump(man, open(f"{D}/manifest_{tag}_r{self.rank}.json", "w"), indent=0)
        print(f"[dump_full {tag}] {len(man['tensors'])} tensors, {len(man['errors'])} errors", flush=True)

    def dump_step(self, tag: str = "", columns: int | None = None) -> None:
        """RESIN_DS41_DUMP: after a step, print what the residual stream and the head actually hold.

        The end-to-end symptom is one token repeated, which is what a hidden state dominated by the current
        token's embedding looks like.  These numbers separate that from a broken head/sampler without any
        reference: the two residual buffers' magnitudes, whether they are distinct (i.e. the layers are
        adding something), each column's cosine against the embedding rows, and the logits' shape.
        """
        d, dev = self.d, self.device
        H, nh = d.hidden, d.heads
        n = 4 * H * 4  # one column of a (4H, T) residual: 4 streams, f32
        out = {}
        # per-layer partials/residual of the last step (localize the first diverging layer)
        import os as _os
        _df = None
        if _os.environ.get("RESIN_DS41_DUMP_FILE"):
            _df = open(_os.environ["RESIN_DS41_DUMP_FILE"], "a")
        _cp4_ran = self.cp4_requested and getattr(self, "_cp4_last", None) is not None
        for s, prog in self._programs.items():
            # a CP4 round's row (4*Tp) is wider than every prefill bucket, so the width is clamped here: the
            # round's own block below prints that arm's series and the ordinary programs did not run
            if columns is not None and s.T != bucket(min(columns, TMAX), True):
                # the bucket that RAN, not the first prefill shape in the dict: the smallest bucket's buffers
                # are never written by a wider step, so reading them compares stale bytes
                continue
            if _cp4_ran:
                # CP4 handled this prompt, so the ordinary prefill programs did NOT run: their partials are
                # stale, and printing them would compare this arm's CP4 numbers against the other arm's
                # ordinary ones under the same field names. The CP4 block below prints the same series.
                break
            if s.prefill and getattr(prog, "layers", None):
                print(f"[dump {tag}] per-layer column 0 (T={s.T}):")
                for i, ops in enumerate(prog.layers):
                    pa = dev.d2h(ops["p_attn"], (H,), np.float32)
                    pf = dev.d2h(ops["p_ffn"], (H,), np.float32)
                    xf = dev.d2h(ops["x_ffn"], (4 * H,), np.float32)
                    line = (f"[dump {tag}]   L{i}: |p_attn| {np.linalg.norm(pa):.4f} "
                            f"|p_ffn| {np.linalg.norm(pf):.4f} |x_ffn| {np.linalg.norm(xf):.4f} "
                            f"finite {np.isfinite(xf).all()}")
                    print(line)
                    if _df:
                        _df.write(line + "\n")
                break
        # the ordinary prefill's per-layer capture (RESIN_DS41_CP4_DEBUG): the residual's LAST column after
        # each layer's attention and ffn, captured inside the step because the ping-pong buffers keep only the
        # last layer's. The CP4 arm prints the same line from its own capture at the round's owner column, so a
        # paired run reads one series from either arm.
        # not when the CP4 round served this prompt: the ordinary prefill programs never ran, so the capture
        # buffers hold zeros, and printing them would compare this arm's CP4 series against the other arm's
        # ordinary one under the same field names (last-wins would even pick them)
        if self._pfcap is not None and not _cp4_ran:
            # the ordinary arm's own embed check: its captured x1 at L0 (column 1023) beside the embedding
            # table's row for the token the `tok` table names at that column, so 491.8 can be attributed
            # the bucket that RAN (a 512-token row's table is the 512 one; the 2048 table is stale there)
            sh = Shape(bucket(columns, True) if columns else 2048, True)
            toks = np.asarray(dev.d2h(self.table + self.tables[sh].off["tok"] + 4 * PF_CAPTURE_COL, (1,), np.int32))
            tok = int(toks[0])
            # The table is the FULL vocabulary on every rank -- the fill writes the raw global token id and
            # the graph indexes by it -- so the row is column `tok`. This instrument used to subtract
            # `vocab.start` (claiming a shard), which read the wrong row on every rank past 0.
            col = min(max(tok, 0), self.cfg.vocab_size - 1)
            e = bf16_to_f32(
                np.asarray(dev.d2h(self.w["emb"] + 2 * d.hidden * col, (d.hidden,), np.uint16))
            )
            x1 = np.asarray(dev.d2h(self._pfcap[1], (4 * d.hidden,), np.float32))
            # the capture-slot check: L0's slot must differ from L1's if the capture writes distinct layers
            cp4_page = 128
            _slots = [
                float(np.linalg.norm(np.asarray(dev.d2h(self._pfcap[1] + 4 * 4 * d.hidden * k, (4 * d.hidden,), np.float32))))
                for k in (0, 1, 2)
            ]
            # the device table's first row: bf16 bits and their f32 values
            dev0 = np.asarray(dev.d2h(self.w["emb"], (8,), np.uint16))
            print(
                f"[embrow] rank {self.rank} device emb row0 head {dev0.tolist()} "
                f"(as f32 {np.round(bf16_to_f32(dev0), 6).tolist()})",
                flush=True,
            )
            # WHICH features carry the large entries in the embed's output at the probe column
            mag = np.abs(x1)
            big = np.argsort(mag)[-8:][::-1]
            print(
                f"[embidx] rank {self.rank} L0 x1 largest feature indices {big.tolist()} "
                f"values {np.round(x1[big], 4).tolist()}",
                flush=True,
            )
            # the tok table's first 64 entries: stale/garbage ids would put the defect upstream of the gather
            _toks = np.asarray(
                dev.d2h(self.table + self.tables[sh].off["tok"], (64,), np.int32)
            )
            print(
                f"[embtok] rank {self.rank} tok[0:64] {_toks.tolist()}",
                flush=True,
            )
            print(f"[pfemb] rank {self.rank} cap[1] slot norms L0..L2 {np.round(_slots, 4).tolist()}", flush=True)
            # THE WINDOW KEY BYTES for one known position: the CP4 arm prints its staging page's head, and the
            # round's staging row `WINDOW + r` is local column r of its slice, so the comparable column here is
            # position 2560 -- column 512 of this last chunk (2048 + 512). A key that matches means the two
            # arms' attention differs only in its implementation; a key that does not means the store or the
            # rows table differs, and the attention is not the place to look.
            # the table is per LAYER (`rows.{layer}`), and the comparison has to be at an EARLY layer: by layer
            # 39 the two arms' residuals have already diverged, so their keys differ for that reason alone. Layer
            # 0 is the layer where the residual still agrees to 4%, and the CP4 arm prints its staging page's
            # head per layer (`stage_head`) at the same absolute position (2560 = column 512 of this chunk).
            for _l in (0, self.n_layers - 1):
                # the LAST column of the last chunk: for an 8192 prompt that is position 8191, the round's last
                # position, so the two arms' pages are compared for the same key
                _col = 2047  # the LAST column of the last chunk: the same position the CP4 round publishes
                _row = int(
                    np.asarray(
                        dev.d2h(
                            self.table + self.tables[sh].off[f"rows.{_l}"] + 4 * 8 * _col,
                            (1,),
                            np.int32,
                        )
                    )[0]
                )
                if _row < 0:
                    continue
                _lat = np.asarray(dev.d2h(self.arena + _row * 512, (16,), np.uint8))
                _sc = np.asarray(dev.d2h(self.arena + (_row + cp4_page) * 512, (4,), np.float32))
                print(
                    f"[pfkey] rank {self.rank} L{_l} col {_col} (position 2560) arena row {_row}: "
                    f"latent head {_lat.tolist()} scale {float(_sc[0]):.8g}",
                    flush=True,
                )
            print(
                f"[pfemb] rank {self.rank} L0 x1 |x1| {float(np.linalg.norm(x1)):.4f} "
                f"head {np.round(x1[:4], 6).tolist()} | tok@1023 {tok} table row |e| "
                f"{float(np.linalg.norm(e)):.4f} head {np.round(e[:4], 6).tolist()}",
                flush=True,
            )
            # THE PER-LAYER SERIES, the ordinary arm's counterpart of the CP4 arm's `[cap]`: `_pf_capture`
            # copies each layer's two residuals out of the ping-pong buffers at column PF_CAPTURE_COL, and
            # this reads them back. The `dump.L{n}` block above cannot serve as the reference -- every layer
            # prints the SAME ping-pong buffer, i.e. the last layer's numbers 40 times.
            for _k in range(self.n_layers):
                _at = 4 * 4 * d.hidden * _k
                _a0 = np.asarray(dev.d2h(self._pfcap[0] + _at, (4 * d.hidden,), np.float32))
                _a1 = np.asarray(dev.d2h(self._pfcap[1] + _at, (4 * d.hidden,), np.float32))
                _pa = np.asarray(dev.d2h(self._pfcap[2] + 4 * d.hidden * _k, (d.hidden,), np.float32))
                _pf = np.asarray(dev.d2h(self._pfcap[3] + 4 * d.hidden * _k, (d.hidden,), np.float32))
                if _k == 0 and "p_attn" in ops:
                    # THE FULL PARTIAL, from the all-gather's four blocks: `pall` is [r0 (H,T) | r1 | r2 | r3]
                    # (an all-gather, not a sum), so the quantity comparable with the CP4 round's full partial
                    # is the SUM of the four. Printed at L0 -- the one layer where the two arms differ ONLY in
                    # the attention implementation (the CP4's ratio-0 layers run the slot graph).
                    _pall = self.pall[self.pbuf.index(ops["p_attn"])]
                    _each, _acc = [], np.zeros(d.hidden, np.float64)
                    for _r in range(self.nranks):
                        _v = np.asarray(
                            dev.d2h(
                                _pall + 4 * (_r * d.hidden * 2048 + d.hidden * col),
                                (d.hidden,),
                                np.float32,
                            )
                        )
                        _each.append(float(np.linalg.norm(_v)))
                        _acc += _v
                    print(
                        f"[pfull] rank {self.rank} L0: shard norms {np.round(_each, 3).tolist()} "
                        f"sum |{float(np.linalg.norm(_acc)):.4f}|",
                        flush=True,
                    )
                print(
                    f"[pfcap] rank {self.rank} L{_k}: |x0| {float(np.linalg.norm(_a0)):.4f} "
                    f"|x1| {float(np.linalg.norm(_a1)):.4f} "
                    f"|p_attn| {float(np.linalg.norm(_pa)):.4f} "
                    f"|p_ffn| {float(np.linalg.norm(_pf)):.4f} tok {tok} "
                    f"finite {bool(np.isfinite(_a0).all() and np.isfinite(_a1).all())}",
                    flush=True,
                )
        if getattr(self, "_pfemb", None) is not None and not _cp4_ran:
            H = d.hidden
            # The embed's own output over whole COLUMNS: the residual is (features, tokens) with the feature
            # dim contiguous, so column t is the contiguous run [t*4H, (t+1)*4H) and the first PF_EMB_COLS
            # columns are one contiguous block. One column's 4 streams each hold the same embedding row
            # (mhc_post mode 1: Xo_j = y), so |column| = 2|e| for the token the `tok` table names there.
            C = PF_EMB_COLS
            blk = np.asarray(dev.d2h(self._pfemb, (C * 4 * H,), np.float32)).reshape(C, 4, H)
            percol = np.linalg.norm(blk.reshape(C, 4 * H), axis=1)
            # the same 12.0 the committed map used, now on the quantity it claimed to measure: a column's
            # 256-feature block, so a column is "over" when ANY of its blocks is (a healthy one is ~1.5)
            blocks = np.linalg.norm(blk.reshape(C, -1, 256), axis=2)
            over = blocks.max(1)
            big = int((over > 12.0).sum())
            idx = np.flatnonzero(over > 12.0)[:12].tolist()
            print(
                f"[embcol] rank {self.rank} columns over 12.0: {big}/{C} first {idx} "
                f"median {float(np.median(over)):.3f} max {float(over.max()):.3f} "
                f"|col| median {float(np.median(percol)):.3f}",
                flush=True,
            )
            # THE ORACLE: the token each column's `tok` entry names, its table row, and what the embed wrote.
            # mhc_post mode 1 puts the row in all four streams, so the ratio |column| / (2|e|) is 1.000000
            # when the gather and the post are right -- no reference tensor, no second instrument.
            # the bucket that RAN, so the oracle reads the same step's token table at either width
            sh = Shape(bucket(columns, True) if columns else 2048, True)
            toks = np.asarray(
                dev.d2h(self.table + self.tables[sh].off["tok"], (min(C, 8),), np.int32)
            )
            rows = np.stack([
                bf16_to_f32(np.asarray(dev.d2h(
                    self.w["emb"] + 2 * H * min(max(int(t), 0), self.cfg.vocab_size - 1), (H,), np.uint16)))
                for t in toks
            ])
            got = percol[: len(toks)] / 2.0
            want = np.linalg.norm(rows, axis=1)
            ratio = got / np.maximum(want, 1e-30)
            # and column by column against its own row: the max |difference| in the stream that should equal it
            diff = np.abs(blk[: len(toks), 0, :] - rows).max()
            print(
                f"[emborc] rank {self.rank} columns 0..{len(toks) - 1}: tokens {toks.tolist()} "
                f"|col|/2 vs |table row| {np.round(ratio, 6).tolist()} "
                f"max|stream0 - row| {float(diff):.3e}",
                flush=True,
            )
            emb = blk[0].reshape(4 * H)
            print(
                f"[emb] rank {self.rank} after embed (column 0): |x0| "
                f"{float(np.linalg.norm(emb)):.4f} head {np.round(emb[:4], 6).tolist()} "
                f"finite {bool(np.isfinite(emb).all())}",
                flush=True,
            )
        if self._pfcap is not None and not _cp4_ran:
            H = d.hidden
            for layer in range(self.n_layers):
                # the slot stride the writer uses: a column is `4 * H` f32, so a layer is `4 * (4 * H)` BYTES
                x0 = np.asarray(dev.d2h(self._pfcap[0] + 4 * 4 * H * layer, (4 * H,), np.float32))
                x1 = np.asarray(dev.d2h(self._pfcap[1] + 4 * 4 * H * layer, (4 * H,), np.float32))
                # THE TWO PARTIALS at the same column, per layer: |p_attn| is what the ffn's post-mix
                # applies and |p_ffn| is what the NEXT layer's attention applies, and both are AFTER the
                # collective at a 2048-column step (no step gathers: GATHER_T is 0), so each is the complete sum -- directly
                # comparable to the round's per-layer `cap_pa`/`cap_pf`.
                _pa = np.asarray(dev.d2h(self._pfcap[2] + 4 * H * layer, (H,), np.float32))
                _pf = np.asarray(dev.d2h(self._pfcap[3] + 4 * H * layer, (H,), np.float32))
                print(
                    f"[cap] rank {self.rank} L{layer}: |x0| {float(np.linalg.norm(x0)):.4f} "
                    f"|x1| {float(np.linalg.norm(x1)):.4f} "
                    f"|p_attn| {float(np.linalg.norm(_pa)):.4f} "
                    f"pa_head {np.round(_pa[:8], 6).tolist()} "
                    f"|p_ffn| {float(np.linalg.norm(_pf)):.4f} "
                    f"pf_head {np.round(_pf[:8], 6).tolist()} "
                    f"finite {bool(np.isfinite(x0).all() and np.isfinite(x1).all())}",
                    flush=True,
                )
        # the CP4 round's per-layer partials, at the same column the ordinary dump uses, so the two paths'
        # layer-by-layer numbers line up: |p_attn|, |p_ffn| and the ffn residual's norm of the round's first
        # column of the last slice
        _last = getattr(self, "_cp4_last", None)
        if _last is not None and _os.environ.get("RESIN_DS41_DUMP_STEP") is not None:
            _rnd, _cprog = _last
            _b = self.cp4.buf
            _H = d.hidden
            print(
                f"[cp4 {tag}] round tp={_rnd.tp} start={_rnd.start_pos} real={_rnd.n_real} "
                f"owner=rank{_rnd.owner.rank} slices={_rnd.n_slices}"
            )
            # the SAME field names and line shape the ordinary block prints, so one comparison reads either
            # arm: `dump.L{n} |p_attn|` is this arm's attention partial at column 0 of the round's last slice
            print(f"[dump {tag}] per-layer column 0 (cp4 T={_rnd.tp} slices={_rnd.n_slices}):")
            for _l in range(self.n_layers):
                # the round's attention writes p_attn0 (one partial buffer, not the ordinary path's pair)
                _pa = dev.d2h(_b["p_attn0"], (_H,), np.float32)
                _pf = dev.d2h(_b["p_ffn0"], (_H,), np.float32)
                _xf = dev.d2h(_b["x0"], (4 * _H,), np.float32)
                print(
                    f"[dump {tag}]   L{_l}: |p_attn| {np.linalg.norm(_pa):.4f} "
                    f"|p_ffn| {np.linalg.norm(_pf):.4f} |x_ffn| {np.linalg.norm(_xf):.4f} "
                    f"finite {np.isfinite(_xf).all()}"
                )
            _rc = np.asarray(dev.d2h(_b["moe_recv"], (2 * _H,), np.uint16))
            _rv = (np.asarray(_rc, np.uint32) << 16).view(np.float32)
            print(f"[cp4 {tag}] combine: sh|{np.linalg.norm(dev.d2h(_b['sh'], (2 * _H,), np.float32)):.4f}| "
                  f"routed|{np.linalg.norm(_rv):.4f}|")
        if "ix_list" in self.io:
            _os.makedirs("/tmp/moe-oracle", exist_ok=True)
            T2 = 2048
            il = dev.d2h(self.io["ix_list"], (512 * T2,), np.int32).reshape(T2, 512)
            np.save(f"/tmp/moe-oracle/ixlist_{tag}_r{self.rank}.npy", il)
            ils = dev.d2h(self.io["ix_lslots"], (8 * T2,), np.int32).reshape(T2, 8)
            np.save(f"/tmp/moe-oracle/ixls_{tag}_r{self.rank}.npy", ils)
            print(f"[dump {tag}] ix_list col1746 first16 {il[1746,:16].tolist()} lslots {ils[1746].tolist()}", flush=True)
            if hasattr(self, "_trace_ixvis"):
                for r in (1, 2):
                    iv = dev.d2h(self._trace_ixvis[r - 1], (2048,), np.int32)
                    np.save(f"/tmp/moe-oracle/ixvis{r}_{tag}_r{self.rank}.npy", iv)
                    print(f"[dump {tag}] PREFILL ix_vis{r} c500/1000/1535/1536/1746/2047 = "
                          f"{[int(iv[c]) for c in (500,1000,1535,1536,1746,2047)]}", flush=True)
        if _os.environ.get("RESIN_DS41_IXCAP"):
          try:
            import numpy as _np
            # RESIN_DS41_DUMP_DIR=<dir> gives each step its own subdirectory (the per-step hook in
            # resin/bench.py passes the step in `tag`); unset keeps the original flat path.
            _base = _os.environ.get("RESIN_DS41_DUMP_DIR")
            _td2 = (
                _os.path.join(_base, tag.replace(" ", "_"))
                if _base
                else "/tmp/index-merge-fix"
            )
            _os.makedirs(_td2, exist_ok=True)
            _rows = max(self.ix_rows(s) for s in self.shapes if not s.prefill)
            for _l, _cap in self.ixcap.items():
                _a = dev.d2h(_cap, (_rows * MAX_T,), np.float32).reshape(MAX_T, _rows)
                _np.save(f"{_td2}/ixcap_L{_l}_{tag}_r{self.rank}.npy", _a[0])
            for _l, _cap in getattr(self, "ixcap_dl", {}).items():
                _np.save(f"{_td2}/ixdl_L{_l}_{tag}_r{self.rank}.npy", dev.d2h(_cap, (L.INDEX_TOP * MAX_T,), np.int32).reshape(MAX_T, L.INDEX_TOP)[0])
                _np.save(f"{_td2}/ixdt_L{_l}_{tag}_r{self.rank}.npy", dev.d2h(self.ixcap_dt[_l], (_rows * MAX_T,), np.float32).reshape(MAX_T, _rows)[0])
            for _nm in ("cand_bmax", "cand_thr", "cand_list", "ix_thr", "ix_thr2"):
                if _nm in self.io:
                    _n = {"cand_bmax": self.kb, "cand_thr": 64, "cand_list": max(1, self.cfg.candidate_topk_blocks), "ix_thr": 64, "ix_thr2": 64}[_nm]
                    _dt = np.int32 if _nm in ("cand_thr", "cand_list", "ix_thr", "ix_thr2") else np.float32
                    _np.save(f"{_td2}/{_nm}_{tag}_r{self.rank}.npy", dev.d2h(self.io[_nm], (_n * MAX_T,), _dt).reshape(MAX_T, _n)[0])
            _kc = max(1, self.kc)
            _np.save(f"{_td2}/ix_score_sparse_{tag}_r{self.rank}.npy", dev.d2h(self.io["ix_score_sparse"], (_kc * SPARSE_BATCH,), np.float32).reshape(SPARSE_BATCH, _kc)[0])
            _np.save(f"{_td2}/ix_cpos_{tag}_r{self.rank}.npy", dev.d2h(self.io["ix_cpos"], (_kc * SPARSE_BATCH,), np.int32).reshape(SPARSE_BATCH, _kc)[0])
            _np.save(f"{_td2}/ixlist2_{tag}_r{self.rank}.npy", dev.d2h(self.io["ix_list"], (L.INDEX_TOP * MAX_T,), np.int32).reshape(MAX_T, L.INDEX_TOP)[0])
            # the per-column list COUNTS: a divergence in lslots with an identical list is the emit, and one in
            # the list with identical scores is the threshold -- the classification needs both
            _np.save(
                f"{_td2}/ixlslots_{tag}_r{self.rank}.npy",
                dev.d2h(self.io["ix_lslots"], (8 * MAX_T,), np.int32).reshape(MAX_T, 8)[0],
            )
            _np.save(f"{_td2}/ixlistfull_{tag}_r{self.rank}.npy", dev.d2h(self.io["ix_list"], (L.INDEX_TOP * TMAX,), np.int32).reshape(TMAX, L.INDEX_TOP))
            if IX_ROWS:
                # the selection's INPUT: the slab the score wrote. A column's rows are contiguous (the slab is
                # (kmax, ix_slab_cols) FCD-first), so this is one copy per column -- the cheapest way to tell "the
                # score never wrote it" from "the selection read nothing". The slab holds ONE COLUMN CHUNK now,
                # so only its own columns exist: sampling a column past it would read whatever buffer follows.
                _n = min(self.kmax, 131072)
                for _c in (0, 1, 700, 1000, 1441, 1746, 2047):
                    if _c >= self.ix_slab_cols:
                        continue
                    _np.save(f"{_td2}/ixslab_c{_c}_{tag}_r{self.rank}.npy",
                             dev.d2h(self.ix_slab + 4 * self.kmax * _c, (_n,), np.float32))
            _np.save(f"{_td2}/ixvisb_{tag}_r{self.rank}.npy", dev.d2h(self.table + self.tables[Shape(1, False)].off["ix_visb"], (MAX_T,), np.int32))
            if hasattr(self, "ixcap_list"):
                _np.save(f"{_td2}/ixlistpf_{tag}_r{self.rank}.npy", dev.d2h(self.ixcap_list, (L.INDEX_TOP * TMAX,), np.int32).reshape(TMAX, L.INDEX_TOP))
                _prows = max(self.ix_rows(s) * s.T for s in self.shapes if s.prefill)
                _np.save(f"{_td2}/ixtilepf_{tag}_r{self.rank}.npy", dev.d2h(self.ixcap_tile, (_prows,), np.float32))
                if hasattr(self, "ixcap_pos"):
                    _np.save(f"{_td2}/ixcappos_{tag}_r{self.rank}.npy", dev.d2h(self.ixcap_pos, (self.ixcap_groups * L.INDEX_RUN,), np.int32).reshape(self.ixcap_groups, L.INDEX_RUN))
                    _np.save(f"{_td2}/ixcapscore_{tag}_r{self.rank}.npy", dev.d2h(self.ixcap_score, (self.ixcap_groups * L.INDEX_RUN,), np.float32).reshape(self.ixcap_groups, L.INDEX_RUN))
            _rows = max(self.ix_rows(s) for s in self.shapes if not s.prefill)
            for _bi in (0, 1):
                _np.save(f"{_td2}/ixmerge{_bi}_{tag}_r{self.rank}.npy", dev.d2h(self.ix_merge[_bi], ((_rows + L.INDEX_RUN) * MAX_T,), np.float32).reshape(MAX_T, _rows + L.INDEX_RUN)[0, :L.INDEX_RUN + 64])
                _np.save(f"{_td2}/ixpos{_bi}_{tag}_r{self.rank}.npy", dev.d2h(self.ix_pos[_bi], (L.INDEX_RUN * MAX_T,), np.int32).reshape(MAX_T, L.INDEX_RUN)[0])
            _np.save(f"{_td2}/ixtile_{tag}_r{self.rank}.npy", dev.d2h(self.ix_tile, (_rows * MAX_T,), np.float32).reshape(MAX_T, _rows)[0])
            _np.save(f"{_td2}/ixq8_{tag}_r{self.rank}.npy", dev.d2h(self.io["ix_q8"], (L.INDEX_DIM * L.INDEX_HEADS * MAX_T,), np.uint8).reshape(MAX_T, L.INDEX_DIM * L.INDEX_HEADS)[0])
            _np.save(f"{_td2}/ixqs_{tag}_r{self.rank}.npy", dev.d2h(self.io["ix_qs"], (L.INDEX_HEADS * MAX_T,), np.float32).reshape(MAX_T, L.INDEX_HEADS)[0])
            _np.save(f"{_td2}/ixw_{tag}_r{self.rank}.npy", dev.d2h(self.io["ix_w"], (L.INDEX_HEADS * MAX_T,), np.float32).reshape(MAX_T, L.INDEX_HEADS)[0])
            _tb = self.tables[Shape(1, False)] if Shape(1, False) in self.tables else None
            if _tb is not None:
                _rec = dev.d2h(self.table + _tb.off["ix1.rec"], (8 * 64,), np.int32).reshape(64, 8)
                _np.save(f"{_td2}/ixrec1_{tag}_r{self.rank}.npy", _rec)
                _gb = dev.d2h(self.table + _tb.off["ix1.gb"], (64 * 64,), np.int32).reshape(64, 64)
                _np.save(f"{_td2}/ixgb1_{tag}_r{self.rank}.npy", _gb)
            print(f"[ixcap {tag}] saved group0 tiles L{sorted(self.ixcap)} + cand + sparse + list", flush=True)
          except Exception as _e:
            print(f"[ixcap {tag}] skipped: {_e}", flush=True)
        if _os.environ.get("RESIN_DS41_KVCAP"):
          try:
            import numpy as _np
            td = "/tmp/kv-quant-fix/cap"
            _os.makedirs(td, exist_ok=True)
            nb = 16  # arena blocks to capture (16384 rows covers needle pages for all owners)
            b0, b1 = 90, min(self.arena_blocks, 330)
            ar = dev.d2h(self.arena + b0 * 1024 * 512, ((b1 - b0) * 1024 * 512,), np.uint8)
            _np.save(f"{td}/arena_{tag}_r{self.rank}.npy", ar)
            _np.save(f"{td}/arenab0_{tag}_r{self.rank}.npy", np.array(b0, np.int64))
            # second range covering the >=31k needle pages: dynamic around the ratio1 needle page's block
            try:
                _np_pos = int(_os.environ.get("RESIN_DS41_NEEDLE_POS", "16214"))
                _cb1 = dev.d2h(self.table + self.tables[Shape(1, False)].off["cmp_blocks1"], (self.pages,), np.int32)
                _pg = _np_pos // PAGE_TOKENS
                _blk = int(_cb1[_pg]) // 1024
                c0, c1 = max(0, _blk - 5), min(self.arena_blocks, _blk + 15)
            except Exception:
                c0, c1 = 1400, min(self.arena_blocks, 1560)
            if c1 > c0:
                ar2 = dev.d2h(self.arena + c0 * 1024 * 512, ((c1 - c0) * 1024 * 512,), np.uint8)
                _np.save(f"{td}/arena2_{tag}_r{self.rank}.npy", ar2)
                _np.save(f"{td}/arenab02_{tag}_r{self.rank}.npy", np.array(c0, np.int64))
            for o in self.geo.owners:
                lv = dev.d2h(self.loff[o], (64,), np.int32)
                _np.save(f"{td}/loff{o}_{tag}_r{self.rank}.npy", lv)
            for nm in ("ix_list", "ix_lslots", "q_all"):
                pass
            il = dev.d2h(self.io["ix_list"], (512 * TMAX,), np.int32).reshape(TMAX, 512)
            _np.save(f"{td}/ixlist_{tag}_r{self.rank}.npy", il)
            ils = dev.d2h(self.io["ix_lslots"], (8 * TMAX,), np.int32).reshape(TMAX, 8)
            _np.save(f"{td}/ixls_{tag}_r{self.rank}.npy", ils)
            for r in (1, 2):
                key = f"cmp_blocks{r}"
                for _Tk, _tb in self.tables.items():
                    _T = _Tk.T
                    if _T > MAX_T or key not in _tb.off:
                        continue
                    off = _tb.off[key]
                    cb = dev.d2h(self.table + off, (_T * self.pages,), np.int32)
                    cb = cb.reshape(_T, -1)
                    _np.save(f"{td}/cmpblocks{r}_T{_T}_{tag}_r{self.rank}.npy", cb)
            D, nh = self.d.head_dim, self.d.heads
            try:
                kc = max(1, self.kc)
                idx_caps = [("ix_score_sparse", np.float32, kc), ("ix_cpos", np.int32, kc),
                            ("ix_thr", np.int32, 64), ("cand_thr", np.int32, 64),
                            ("cand_bmax", np.float32, self.kb),
                            ("cand_list", np.int32, max(1, self.cfg.candidate_topk_blocks)),
                            ("ix_w", np.float32, L.INDEX_HEADS)]
                for nm, dt, n in idx_caps:
                    if nm in self.io:
                        a = dev.d2h(self.io[nm], (n,), dt)
                        _np.save(f"{td}/{nm}_{tag}_r{self.rank}.npy", a)
                print(f"[kvcap {tag}] cfg cand_topk_blocks={self.cfg.candidate_topk_blocks} "
                      f"cand_src={self.cfg.candidate_source_layer} index_topk={self.cfg.index_topk} "
                      f"kc={self.kc} kb={self.kb}", flush=True)
            except Exception as _ie:
                print(f"[kvcap {tag}] idxcap skipped: {_ie}", flush=True)
            try:
                qa = dev.d2h(self.io["q_all"], (2 * D * nh * TMAX,), np.uint16).reshape(TMAX, nh * D)
                _np.save(f"{td}/qall_{tag}_r{self.rank}.npy", qa)
            except Exception as _qe:
                print(f"[kvcap {tag}] qall skipped: {_qe}", flush=True)
            print(f"[kvcap {tag}] saved arena{nb}blk ixlist qall cmpblocks loff to {td}", flush=True)
          except Exception as _e:
            print(f"[kvcap {tag}] capture skipped: {_e}", flush=True)
        if _df:
            _df.close()
        for k in (0, 1):
            a = dev.d2h(self.x[k], (4 * H,), np.float32)
            out[f"x{k}"] = a
            print(f"[dump {tag}] x[{k}] column 0: norm {np.linalg.norm(a):.4f} "
                  f"absmax {np.abs(a).max():.4f} finite {np.isfinite(a).all()}")
        a, b = out["x0"], out["x1"]
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        print(f"[dump {tag}] cos(x[0], x[1]) = {cos:.6f}  (1.0 means the layers changed nothing)")
        # THE HEAD BOUNDARY: what the head wrote (`self.logits`, a [V_r][T] column-major block) against what the
        # sampler actually reads (`self.logits_all`, the ranks' all-gathered slices, rank-major [R][V_r][T]), and
        # the token the sampler emitted (`self.sampled_buf`). The whole corruption question is whether these three
        # agree: the head's own column, the gathered copy, and the sampled token. The old dump read `self.logits`
        # as one contiguous (V_r,) block, which is row 0's first T values and then row 1's -- a layout mistake, not
        # a zero buffer; that is what "logits norm 0.000" was.
        if _os.environ.get("RESIN_DS41_HEAD_DEBUG"):
            V, C, R = d.vocab, HEAD_COLS, max(1, self.nranks)
            lg = dev.d2h(self.logits, (V * TMAX,), np.float32)
            la = dev.d2h(self.logits_all, (V * C * R,), np.float32)
            print(f"[head {tag}] logits: norm {np.linalg.norm(lg):.4f} nonzero {int((lg != 0).sum())} "
                  f"absmax {np.abs(lg).max():.4f}")
            print(f"[head {tag}] logits_all: norm {np.linalg.norm(la):.4f} nonzero {int((la != 0).sum())} "
                  f"absmax {np.abs(la).max():.4f}")
            # BOTH orders of the same buffer, because the two consumers disagree about it: the all-gather writes
            # rank r's V_r*T block contiguously (rank SLOWEST, `g = r*V_r + v`), while sample_graph declares the
            # input (V_r, T, nranks) and permutes it to (V_r, nranks, T) (rank FASTEST, `g = v*nranks + r`).
            # Whichever order reproduces the token the sampler actually emitted is the buffer's real layout.
            # THE LAYOUT IS DIM-0-CONTIGUOUS (the card's layout: element (v, t) at t*V_r + v, so a COLUMN is a
            # contiguous V_r block at offset t*V_r). That is what makes the one-column gather's source
            # `(self.logits, R_COLUMN, 4*vocab)` correct: it is the column, not a strided slice of one.
            # The compact buffer's rank blocks are (V_r, C) column-major. Read them in both orders the two
            # consumers could use; the sampler's own token decides which is real.
            blocks = [la[r * V * C: (r + 1) * V * C].reshape(C, V) for r in range(R)]
            slow = np.stack([np.concatenate([blocks[r][c, :] for r in range(R)]) for c in range(C)])
            fast = np.stack([la.reshape(C, V * R)[c, :].reshape(R, V).T.reshape(-1) for c in range(C)])
            for name, cols in (("rank-slowest r*V+v", slow), ("rank-fastest v*R+r", fast)):
                live = np.flatnonzero(np.abs(cols).sum(1) > 0)
                where = int(live[0]) if len(live) else -1
                top = np.argsort(cols[where])[::-1][:5] if where >= 0 else np.array([-1])
                print(f"[head {tag}] {name}: columns with data {live[:4].tolist()}"
                      f"{'...' if len(live) > 4 else ''} ({len(live)} of {C}); at col {where} "
                      f"argmax {int(top[0])} top5 {top.tolist()}")
            cols = slow
            arg = cols.argmax(1)
            hit = np.flatnonzero(arg == 100138)
            print(f"[head {tag}] logits_all rank-major: |col| min {np.linalg.norm(cols, axis=1).min():.4f} "
                  f"max {np.linalg.norm(cols, axis=1).max():.4f}; columns whose argmax is 100138 (PPPP): "
                  f"{hit[:12].tolist()}{'...' if len(hit) > 12 else ''} ({len(hit)} of {C})")
            for c in sorted({0, C - 1, int(hit[0]) if len(hit) else C - 1}):
                col = cols[c]
                top = np.argsort(col)[::-1][:5]
                print(f"[head {tag}]   col {c}: argmax {int(top[0])} top5 {top.tolist()} "
                      f"values {np.round(col[top], 3).tolist()}")
            toks = dev.d2h(self.sampled_buf, (16,), np.int32)
            # the sampler's OWN column selector: `last`, the int32 the sampler's gather reads (sample_graph,
            # gather_fwd_f32(full, last)) -- so "which column the sampler read" is measured, not inferred
            last = int(dev.d2h(self.sample_table + _SAMPLE_LAST, (1,), np.int32)[0])
            seqs = getattr(self, "_last_seqs", None)
            starts = getattr(self, "_last_starts", None)
            print(
                f"[head {tag}] sampled tok_out {toks.tolist()} sampler last {last} "
                f"rows {getattr(self, '_last_rows', '?')} seqs {seqs} starts {starts}"
            )
            # THE COLUMN THE SAMPLER ACTUALLY READ, both orders, against the token it emitted. The earlier
            # comparison used column 0 and assumed it was the sampled column; when it is not, "neither order
            # reproduces the token" is a statement about the comparison, not about the layout. `last` is the
            # sampler's own gather selector, so this closes the loop between the selector, the column and the
            # token instead of inferring one from another.
            if 0 <= last < C:
                for name, cols in (("rank-slowest", slow), ("rank-fastest", fast)):
                    col = cols[last]
                    top = np.argsort(col)[::-1][:5]
                    print(
                        f"[head {tag}] at sampler last {last} ({name}): argmax {int(top[0])} "
                        f"top5 {top.tolist()} values {np.round(col[top], 4).tolist()} "
                        f"emitted {int(toks[0])} match {int(top[0]) == int(toks[0])}"
                    )
                # THE SAMPLER'S OWN TOP-K, which it ALREADY WRITES (`_SAMPLED["top_idx"]`/["top_lp"], the
                # staging buffer `native.py:222-228` hands to Ds41Executor). If `top_idx[0]` is the emitted token,
                # then (a) the sampler is returning its own argmax and the logits/column comparison was measuring
                # a different buffer, and (b) the CP4 top-k needs no host computation from `logits_all` at all --
                # it is a d2h of what the sampler already produced. That would retire the whole layout question.
                tops = dev.d2h(self.sampled["top_idx"], (TOP_MAX,), np.int32)
                toplp = dev.d2h(self.sampled["top_lp"], (TOP_MAX,), np.float32)
                prm = dev.d2h(self.sample_table, (PARAMS,), np.float32)
                print(
                    f"[head {tag}] sampler top_idx {tops[:8].tolist()} "
                    f"top_lp {np.round(toplp[:8], 4).tolist()} "
                    f"top1_is_emitted {bool(int(tops[0]) == int(toks[0]))} "
                    f"params {np.round(prm, 4).tolist()}"
                )
                live_cols = [c for c in range(C) if np.abs(slow[c]).sum() > 0]
                print(
                    f"[head {tag}] columns with data: first {live_cols[:3]} last {live_cols[-3:] if live_cols else []} "
                    f"({len(live_cols)} of {C}); sampler last {last} is live {last in live_cols}"
                )
        # RESIN_DS41_DUMP_ARENA: verify that window keys of an ordinary full-layer prefill are actually IN the
        # arena. This retains the original fixed 512-column shape and absolute capture positions so captures from
        # before and after replay retirement remain comparable. It reads the page table and then the arena rows
        # themselves, per page, so "stored" is a byte count and not an assumption.
        if _os.environ.get("RESIN_DS41_DUMP_ARENA"):
            # Three cases this separates: not stored (the DCE hazard layers.py warns about), stored but not read
            # (lat_pages/klen elsewhere), stored and read but computed from a wrong input. The arena is
            # (512, PR, NB) u8, so row r is at ((r >> 10) * 1024 + (r & 1023)) * 512 bytes
            # (arena_bytes = arena_blocks * 1024 * 512). The capture names preserve the retired harness's
            # positions without claiming that a current full-layer pass has donor or skipped columns.
            source_layer = next(
                i for i, r in enumerate(self.cfg.compress_ratios[: self.n_layers]) if r == 1
            )
            tb2 = self.tables[Shape(512, True)]  # the original capture shape, now an ordinary full-layer pass

            def row_bytes(row, n=512):
                at = ((row >> 10) * 1024 + (row & 1023)) * 512
                return dev.d2h(self.arena + at, (n,), np.uint8)

            spots = [("former-donors", (374, 400, 450, 500, 511)),
                     ("former-stale", (247, 300, 373)),
                     ("early", (0, 100, 255))]
            for layer in (source_layer, self.n_layers - 1):
                wp = dev.d2h(self.table + tb2.off[f"win_pos.{layer}"], (self.pages,), np.int32)
                print(f"[arena {tag}] L{layer}: resident pages {int((wp >= 0).sum())}/{self.pages}, "
                      f"lat0 {wp[:8].tolist()}")
                for label, positions in spots:
                    out = []
                    for pos in positions:
                        lat0 = int(wp[pos >> 7])
                        if lat0 < 0:
                            out.append(f"p{pos}:page-not-resident")
                            continue
                        raw = row_bytes(lat0 + (pos & 127))
                        out.append(f"p{pos}:nz{int((raw != 0).sum())}/512 "
                                   f"s{int(raw.astype(np.int64).sum())} "
                                   f"h{raw[:6].tobytes().hex()}")
                    print(f"[arena {tag}]   {label}: " + "  ".join(out))
        # RESIN_DS41_DUMP_COL: the residual at a CHOSEN column. The x buffers are (4H, T) f32 with T
        # contiguous (the card's dim-0-contiguous layout), so column c is a contiguous 4H block at c*16*H bytes.
        # Naming the absolute column explicitly is what makes two runs comparable; the retired replay harness
        # demonstrated how comparing implicit column zero could compare different absolute tokens.
        if _os.environ.get("RESIN_DS41_DUMP_COL"):
            c = int(_os.environ["RESIN_DS41_DUMP_COL"])
            # the head's own output at that column: logits is (V_r, T) dim-0-contiguous, so column c of this
            # rank's slice is a contiguous V_r block at c * V_r. This is what the emitted token comes from, and
            # it is the only thing that distinguishes "the residual differs by 5% in norm" (a scalar summary)
            # from "the residual points somewhere else" (which is what would flip a 3-nat margin).
            lg = dev.d2h(self.logits + c * 4 * d.vocab, (d.vocab,), np.float32)
            top = np.argsort(lg)[::-1][:5]
            print(f"[head-col {tag}] logits col {c}: norm {np.linalg.norm(lg):.4f} "
                  f"argmax {int(top[0])} top5 {top.tolist()} "
                  f"values {np.round(lg[top], 3).tolist()}")
            # THE PER-COMPONENT COSINES at this column: X (the 4 residual streams), p (the carried partial) and
            # c's 24 lanes. X and p are column-contiguous (dim 0 contiguous, so column c starts at c*width); c's
            # lanes are PLANES, so lane j of column c is at j*T + c with T = the shape's T (for example 512 or
            # 2048 for an ordinary full-layer chunk) - passed in, because guessing it is how earlier reads went wrong.
            T = int(_os.environ.get("RESIN_DS41_DUMP_T", "2048"))
            # THE ENGRAM GATHER at the same column: `eg_emb` is the fill's layout (a column's
            # `256 * width` f32 contiguous at `c * 256 * width`), and the CP4 arm's `[cp4eg]` prints the same
            # quantity at its owner's row -- the one comparison of the engram between the two arms.
            if "eg_emb" in self.io and _os.environ.get("RESIN_DS41_DUMP_EG"):
                _w = (self.cfg.engram_max_ngram_size - 1) * self.cfg.engram_n_heads
                _eg = dev.d2h(self.io["eg_emb"] + 4 * 256 * _w * c, (256 * _w,), np.float32)
                print(f"[pseg {tag}] eg column {c}: |eg| {float(np.linalg.norm(_eg)):.4f} "
                      f"head8 {np.round(_eg[:8], 6).tolist()}")
            # THE ORDINARY WINDOW ATTENTION'S SOFTMAX STATISTICS at this column, in the layout the graph
            # declares: `mx`/`ls` are (Mp, S) with `Mp = ceil(nh*qb/64)*64`, and attn_slot_p.c's own comment
            # says lane `r` of stats block `b` is column `64*b + r`, so a token's 16 heads are the `nh`
            # consecutive lanes starting at `(c % qb) * nh` of block `c // qb`.
            # THE PER-LAYER WINDOW STATISTICS AND q at this column, out of the program's per-layer copies. The
            # CP4 arm's `[cp4mx]`/`[cp4q]` are the same two quantities at the same token, so this is the
            # head-for-head comparison; the shared `win_dbg_mx` read below is the LAST window layer's, and
            # `[winmx]` is kept only for continuity with earlier logs.
            if getattr(self, "_pfmx", None) is not None:
                _nh = self.d.heads
                for _l in range(min(3, self.n_layers)):
                    _mx = np.asarray(dev.d2h(self._pfmx + 4 * _nh * _l, (_nh,), np.float32))
                    _ls = np.asarray(dev.d2h(self._pfls + 4 * _nh * _l, (_nh,), np.float32))
                    _qq = np.asarray(
                        dev.d2h(self._pfq + 2 * _nh * self.d.head_dim * _l,
                                (_nh * self.d.head_dim,), np.uint16)
                    )
                    _qq = (_qq.astype(np.uint32) << 16).view(np.float32)
                    print(f"[winmxL {tag}] L{_l} col {c}: mx {np.round(_mx, 4).tolist()} "
                          f"min/max {float(_mx.min()):.4f}/{float(_mx.max()):.4f} | "
                          f"ls {np.round(_ls, 4).tolist()} "
                          f"min/max {float(_ls.min()):.4f}/{float(_ls.max()):.4f}")
                    _oo = np.asarray(
                        dev.d2h(self._pfo + 4 * self.d.head_dim * _l,
                                (self.d.head_dim,), np.float32)
                    )
                    for _cb in (0, 1):
                        _ct = np.asarray(
                            dev.d2h(self._pfc[_cb] + 4 * COEF_LANES * T * _l,
                                    (COEF_LANES * T,), np.float32)
                        ).reshape(COEF_LANES, T)
                        _cc = _ct[:, c]
                        print(f"[wincoef {tag}] L{_l} c[{_cb}] col {c}: |c| "
                              f"{float(np.linalg.norm(_cc)):.6f} lanes "
                              f"{np.round(_cc, 6).tolist()}")
                    _pa = np.asarray(
                        dev.d2h(self._pfpa + 4 * self.d.hidden * _l,
                                (self.d.hidden,), np.float32)
                    )
                    _oa = np.asarray(
                        dev.d2h(self._pfoa + 4 * self.d.o_lora * _l,
                                (self.d.o_lora,), np.float32)
                    )
                    _ct2 = np.asarray(
                        dev.d2h(self._pfcat + 4 * self.d.o_lora * self.d.groups * _l,
                                (self.d.o_lora * self.d.groups,), np.float32)
                    ).reshape(self.d.groups, self.d.o_lora)
                    print(f"[wincat {tag}] L{_l} col {c}: group norms "
                          f"{[round(float(np.linalg.norm(_ct2[_g])), 6) for _g in range(self.d.groups)]}")
                    print(f"[winola {tag}] L{_l} col {c}: |ola0| "
                          f"{float(np.linalg.norm(_oa)):.6f} absmax "
                          f"{float(np.abs(_oa).max()):.6f} head "
                          f"{np.round(_oa[:6], 6).tolist()} "
                          f"sha1 {_hashlib.sha1(_oa.tobytes()).hexdigest()[:16]}")
                    print(f"[winpa {tag}] L{_l} col {c}: |p_attn| "
                          f"{float(np.linalg.norm(_pa)):.4f} absmax "
                          f"{float(np.abs(_pa).max()):.4f} head "
                          f"{np.round(_pa[:6], 6).tolist()} "
                          f"sha1 {_hashlib.sha1(_pa.tobytes()).hexdigest()[:16]}")
                    print(f"[wino {tag}] L{_l} col {c}: |o| {float(np.linalg.norm(_oo)):.4f} "
                          f"absmax {float(np.abs(_oo).max()):.4f} "
                          f"head {np.round(_oo[:6], 6).tolist()} "
                          f"sha1 {_hashlib.sha1(_oo.tobytes()).hexdigest()[:16]}")
                    print(f"[winq {tag}] L{_l} col {c}: nz {int((_qq != 0).sum())}/{_qq.size} "
                          f"absmax {float(np.abs(_qq).max()):.6f} "
                          f"head0[0:8] {np.round(_qq[:8], 6).tolist()} "
                          f"head0[448:456] {np.round(_qq[448:456], 6).tolist()} "
                          f"sha1 {_hashlib.sha1(_qq.tobytes()).hexdigest()[:16]}")
            # THE ARENA WINDOW PAGE holding THIS column's 128 keys: `win_pos.{layer}[pos >> 7]` is the first
            # latent row of the 129-row page holding positions [128*pg, +127] -- the page the window store
            # wrote (`win[c] + pos % 128`, `ds41/mod.rs`) and the page the CP4 round's staging page 4 holds
            # for the same positions. sha1 over the whole page is the byte-identity test; a nonzero count and
            # a byte sum are the coarse controls.
            if "win_dbg_mx" in self.io:
                try:
                    _tbw = self.tables[Shape(T, True)]
                    for _l in (0, 1):
                        if f"win_pos.{_l}" not in _tbw.off:
                            continue
                        _wp = np.asarray(
                            dev.d2h(self.table + _tbw.off[f"win_pos.{_l}"],
                                    (self.pages,), np.int32)
                        )
                        _pgi = c >> 7
                        _row = int(_wp[_pgi]) if _pgi < len(_wp) else -1
                        if _row < 0:
                            print(f"[winpg {tag}] L{_l}: position page {_pgi} not resident")
                            continue
                        _raw = dev.d2h(self.arena + _row * 512, (129 * 512,), np.uint8)
                        _lat = _raw[: 128 * 512]
                        print(f"[winpg {tag}] L{_l}: page {_pgi} row {_row} lat nonzero "
                              f"{int((_lat != 0).sum())}/{_lat.size} "
                              f"sum {int(_lat.astype(np.int64).sum())} "
                              f"sha1 {_hashlib.sha1(_raw.tobytes()).hexdigest()[:16]} "
                              f"head {_lat[:8].tolist()} last {_lat[-8:].tolist()}")
                    # THE SLOT RECORD this column's attention was masked by: [group, qcol0, qpos0, key0,
                    # klen, 0, kmin, W] (attn_slot_p.c). The visible key set is derived from these, so the
                    # CP4 round's `[cp4tab] win_slots` record and this one have to describe the same 128
                    # positions -- in each arm's own frame.
                    _shp = Shape(T, True)
                    _sl = np.asarray(
                        dev.d2h(self.table + _tbw.off["slots"], (_shp.win_slots * 8,), np.int32)
                    ).reshape(-1, 8)
                    _qi = c // max(1, _shp.qb)
                    if _qi < len(_sl):
                        print(f"[winslot {tag}] slot {_qi} (qb {_shp.qb}, "
                              f"win_keys {_shp.win_keys}): {_sl[_qi].tolist()}")
                except Exception as _e:  # a missing table must not drop the rest of the dump
                    print(f"[winpg {tag}] error {_e!r}")
            if "win_dbg_mx" in self.io:
                _nh, _qb = d.heads, 64
                _Mp = -(-(_nh * _qb) // 64) * 64
                _at = (c // _qb) * _Mp + (c % _qb) * _nh
                _mxv = dev.d2h(self.io["win_dbg_mx"] + 4 * _at, (_nh,), np.float32)
                _lsv = dev.d2h(self.io["win_dbg_ls"] + 4 * _at, (_nh,), np.float32)
                print(f"[winmx {tag}] col {c} block {c // _qb} lane {_at} nh {_nh}: "
                      f"mx {np.round(_mxv, 4).tolist()} ls {np.round(_lsv, 4).tolist()}")
            xa = dev.d2h(self.x[0] + c * 16 * H, (4 * H,), np.float32).reshape(4, H)
            print(f"[parts {tag}] X col {c}: norms {[round(float(np.linalg.norm(xa[i])), 5) for i in range(4)]} "
                  f"head16 " + " ".join(" ".join(f"{v:.5f}" for v in xa[i][:16]) for i in range(4)))
            for k in (0, 1):
                pa = dev.d2h(self.pbuf[k] + c * 4 * H, (H,), np.float32)
                print(f"[parts {tag}] p[{k}] col {c}: norm {np.linalg.norm(pa):.5f} head32 "
                      + " ".join(f"{v:.5f}" for v in pa[:32]))
            # BOTH ping-pong buffers: which one holds the last write depends on the step's flip parity, so
            # reading only cbuf[0] would report "the coefficients are zero" when it is simply the other buffer.
            for cb in (0, 1):
                cc = dev.d2h(self.cbuf[cb], (24 * T,), np.float32).reshape(24, T)[:, c]
                print(f"[parts {tag}] c[{cb}] col {c} T {T} nz {int((cc != 0).sum())}/24: all24 "
                      + " ".join(f"{v:.6f}" for v in cc))
            for k in (0, 1):
                a = dev.d2h(self.x[k] + c * 16 * H, (4 * H,), np.float32)
                st = a.reshape(4, H)
                print(f"[head-col {tag}] x[{k}] col {c}: norm {np.linalg.norm(a):.6f} "
                      f"streams {[round(float(np.linalg.norm(st[i])), 4) for i in range(4)]} "
                      f"first8 {np.round(a[:8], 5).tolist()}")
        logits = dev.d2h(self.logits, (d.vocab,), np.float32)
        srt = np.sort(logits)[::-1]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        ent = float(-(p * np.log(p + 1e-30)).sum())
        print(f"[dump {tag}] logits: norm {np.linalg.norm(logits):.3f} top1 {srt[0]:.3f} "
              f"top2 {srt[1]:.3f} margin {srt[0] - srt[1]:.3f} entropy {ent:.3f} "
              f"top1 p {p.max():.4f} top5 ids {np.argsort(logits)[::-1][:5].tolist()}")
        # is the residual (or its mean over the 4 streams) an embedding row?
        # the whole embedding matrix is 1.2 GiB of d2h: skip it when only the arena read is wanted
        # (`emb` is bf16 and the row order of a (vocab, H) read IS the layout -- element [v][h] at v*H + h
        # -- so the read is `d.vocab * H` uint16 and the conversion follows; reading it as f32, as this did,
        # took 2 bytes for a 4-byte value and compared the residual against garbage)
        emb = (np.zeros((d.vocab, H), np.float32) if _os.environ.get("RESIN_DS41_DUMP_ARENA")
               else bf16_to_f32(np.asarray(dev.d2h(self.w["emb"], (d.vocab, H), np.uint16))))
        h = a.reshape(4, H).mean(0)
        en = np.linalg.norm(emb, axis=1)
        num = emb @ h
        cosr = num / (en * np.linalg.norm(h) + 1e-30)
        best = int(np.argmax(cosr))
        print(f"[dump {tag}] |hidden| {np.linalg.norm(h):.4f} vs |emb| median {np.median(en):.4f}: "
              f"best cosine to any embedding row {cosr[best]:.6f} (row {best})")
        for k in (0, 1):
            hk = out[f"x{k}"].reshape(4, H).mean(0)
            c = emb @ hk / (en * np.linalg.norm(hk) + 1e-30)
            print(f"[dump {tag}] x[{k}] mean-stream: best embedding cosine {float(c.max()):.6f}")
        # (a) the four streams the head's collapse mixes: sane individually, or is one of them dead?
        for k in (0, 1):
            st = out[f"x{k}"].reshape(4, H)
            norms = [float(np.linalg.norm(st[i])) for i in range(4)]
            cs = [(float(st[i] @ st[j] / (norms[i] * norms[j] + 1e-30)), i, j)
                  for i in range(4) for j in range(i + 1, 4)]
            print(f"[dump {tag}] x[{k}] stream norms {['%.2f' % n for n in norms]} "
                  f"pairwise cos max {max(cs)[0]:.4f} min {min(cs)[0]:.4f}")
        # (b) the final norm's weight, and the residual's RMS (what the head's norm sees)
        nw = dev.d2h(self.w["norm"], (H,), np.float32)
        print(f"[dump {tag}] norm weight: mean {nw.mean():.5f} rms {np.sqrt((nw**2).mean()):.5f} "
              f"min {nw.min():.5f} max {nw.max():.5f}")
        for k in (0, 1):
            print(f"[dump {tag}] x[{k}] rms {np.sqrt((out[f'x{k}']**2).mean()):.4f} "
                  f"rms after norm {np.sqrt(((out[f'x{k}'] * np.tile(nw, 4))**2).mean()):.4f}")
        # (c) the top-1 GLOBAL token id (the head's output is this rank's vocabulary slice)
        start = self.sl.vocab.start
        top = np.argsort(logits)[::-1][:5]
        from tokenizers import Tokenizer as _Tk

        _tk = _Tk.from_file(str(self.checkpoint / "tokenizer.json"))
        print(f"[dump {tag}] top-5 global ids {[int(start + t) for t in top]} (slice start {start}) "
              f"as text {[_tk.decode([int(start + t)]) for t in top]}")
        # (e) the collapse coefficients the head actually uses, against c_identity
        for k in (0, 1):
            cc = dev.d2h(self.cbuf[k], (24,), np.float32)
            print(f"[dump {tag}] c[{k}] lanes 0..11 {np.round(cc[:12], 4).tolist()}")
        ident = np.zeros(24, np.float32)
        ident[0] = 1.0
        ident[8 + np.arange(4) * 5] = 1.0
        print(f"[dump {tag}] c_identity lanes 0..11 {np.round(ident[:12], 4).tolist()}")
        # (d) the head ALONE, on an embedding row: does it produce a sane token from a known input?
        s1 = Shape(1, False)
        prog1 = self._programs.get(s1)
        if prog1 is not None and prog1.head is not None:
            from tokenizers import Tokenizer

            tk = Tokenizer.from_file(str(self.checkpoint / "tokenizer.json"))
            xb = dev.malloc(max(256, 16 * H))
            ob = dev.malloc(max(256, 16 * H))  # the head's X_out, which it also writes
            lb = dev.malloc(4 * d.vocab)
            try:
                for word in ("1", " Paris", " the"):
                    ids = tk.encode(word).ids
                    if not ids:
                        continue
                    row = bf16_to_f32(np.asarray(dev.d2h(self.w["emb"] + 2 * H * ids[0], (H,), np.uint16)))
                    x = np.zeros((4 * H, 1), np.float32)
                    x[:H, 0] = row
                    dev.h2d(xb, x)
                    op = prog1.head
                    # the program's own bindings first (weights, consts), then the inputs we replace
                    op.recipe.bind_slots(op.slots, op.addresses)
                    op.recipe.bind("X", xb)
                    op.recipe.bind("c", self.c_identity[1])
                    op.recipe.bind("p", self.pzero)
                    op.recipe.bind("logits", lb)
                    op.recipe.bind("X_out", ob)
                    op.recipe.launch()
                    dev.sync()
                    lo = dev.d2h(lb, (d.vocab,), np.float32)
                    t5 = np.argsort(lo)[::-1][:5]
                    print(f"[dump {tag}] head alone on emb[{word!r}]: top-5 global "
                          f"{[int(start + t) for t in t5]} "
                          f"as text {[tk.decode([int(start + t)]) for t in t5]}")
            finally:
                dev.free(xb)
                dev.free(ob)
                dev.free(lb)

    # ------------------------------------------------------------------ programs
    def _op(
        self, recipe: Recipe, layer: int | None, names: dict[str, int], copy=None
    ) -> _Op:
        bound: dict[str, int] = {}
        dynamic: list[tuple[int, tuple[int, int, int]]] = []
        missing: dict[str, list[str]] = {}
        for n in recipe.persistent:
            if n in names:
                value = names[n]
                if isinstance(value, tuple):
                    # a `Scaled` operand: the step's register file decides the address (CP4 round)
                    dynamic.append((recipe.slot(n), value))
                    if self._cp4_dyn is not None:
                        self._cp4_dyn.append((recipe.name, n, value))
                    continue
                bound[n] = value
            elif layer is not None and f"l{layer}.{n}" in self.w:
                bound[n] = self.w[f"l{layer}.{n}"]
            elif n in self.w:
                bound[n] = self.w[n]
            elif n in self.io:
                bound[n] = self.io[n]
            elif n in self.consts:
                bound[n] = self.consts[n]
            else:
                if os.environ.get("RESIN_IX_BIND_REPORT"):
                    # diagnostics: collect EVERY unbound name of a recipe instead of raising on the first, so
                    # one program build enumerates them all (each boot otherwise reveals one name)
                    missing.setdefault(recipe.name, []).append(n)
                    continue
                raise ValueError(f"{recipe.name}: unbound {n}")
        if missing:
            for name, unbound in missing.items():
                print(f"[unbound] {name}: {sorted(unbound)}", flush=True)
            raise ValueError(f"{len(missing)} recipe(s) with unbound names; see [unbound] above")
        if (self.cp4 is not None and self.cp4.buf) or os.environ.get("RESIN_DS41_BIND_CHECK"):
            # the CP4 buffers' guard, generalised to every allocation: a bound span must fit the buffer it
            # lands in, named at build time (RESIN_DS41_BIND_CHECK turns it on for the ordinary path)
            self._cp4_check_binds(recipe, bound)
        want = os.environ.get("RESIN_DS41_BIND_DUMP")
        if want and want in recipe.name:
            # name -> address, and any address two names share: Synapse refuses two sections at one range
            seen: dict[int, str] = {}
            for name, address in sorted(bound.items()):
                other = seen.get(address)
                print(
                    f"[bind] {recipe.name} {name} -> {address:#x}"
                    + (f"   ALIASES {other}" if other else ""),
                    file=__import__("sys").stderr,
                    flush=True,
                )
                seen.setdefault(address, name)
        if copy:
            return _IxMergeOp(recipe, bound, copy)
        return _Op(recipe, bound, dynamic)

    def _ix_tile_copy(self, s: Shape, g: int, layer: int = -1) -> tuple[list, list, list]:
        """(src, size, dst) of the per-column copies that place a group's own scores (a (rows, T) tile at
        ``ix_tile``) at rows ``run`` .. of its merge buffer (a (run + rows, T) tensor), or at rows 0 .. for the
        first group, which has no running candidates."""
        T, run = s.T, L.INDEX_RUN
        rows = self.ix_rows(s)
        K = run + rows
        row0 = 0 if g == 0 else run
        src = [self.ix_tile + 4 * rows * t for t in range(T)]
        dst = [self.ix_merge[g % 2] + 4 * (K * t + row0) for t in range(T)]
        sizes = [4 * rows] * T
        if (g == 0 and not s.prefill and layer in self.ixcap
                and _os.environ.get("RESIN_DS41_IXCAP")):
            cap = self.ixcap[layer]
            src += [self.ix_tile + 4 * rows * t for t in range(T)]
            dst += [cap + 4 * rows * t for t in range(T)]
            sizes += [4 * rows] * T
        if (s.prefill and _os.environ.get("RESIN_DS41_IXCAP") and hasattr(self, "ixcap_pos")
                and layer == max(self.cfg.index_source_layers)):
            # running set ENTERING group g (last column): positions + scores, before g's merge
            src += [self.ix_pos[g % 2] + 4 * run * (T - 1), self.ix_merge[g % 2] + 4 * K * (T - 1)]
            dst += [self.ixcap_pos + 4 * run * g, self.ixcap_score + 4 * run * g]
            sizes += [4 * run, 4 * run]
        return src, sizes, dst

    # ------------------------------------------------------------------ the ordinary prefill's per-layer capture
    def _pf_capture(self, native, ops: dict, T: int, layer: int) -> None:
        """RESIN_DS41_CP4_DEBUG: copy layer ``layer``'s two residuals out of the ping-pong buffers.

        The residual stream is two buffers that every layer writes in turn, so a post-step dump reads the last
        layer's numbers forty times -- a vacuous "every layer agrees". This copies each layer's column out
        *inside* the step, into a per-layer slot: the attention's X_out and the ffn's, the same two series the
        CP4 round captures at its owner column, so a paired run localises a divergence to a layer on both paths.

        The column is the step's LAST one. A prefill row whose token count is the shape's bucket fills it, which
        is the case the gate compares (2048-token rows at a 4096-token prompt); a padded row's last column is
        padding, so the reader must check the row length. Nothing is called and no buffer exists unless the
        flag is set (``self._pfcap`` is None), so the unset path adds no node to the program.
        """
        cap = self._pfcap
        if cap is None:
            return
        column = 4 * self.d.hidden
        # The SAME token the CP4 arm's probe reads: the round's owner column is (slice 1, row 511), i.e. token
        # 1023 of this rank, so the ordinary arm must read column 1023 of its first row -- not the row's last
        # column, which is a different token and cannot be compared.
        col = PF_CAPTURE_COL if T > PF_CAPTURE_COL else T - 1
        last = column * 4 * col  # a token is four streams of H, so a column is four of them
        # the CP4 round's own names: x0 is the layer's output residual (the route's X_out, after the ffn's
        # counterpart) and x1 the attention's. A copy's count is BYTES, and a column is `column` f32s.
        #
        # THE SLOT STRIDE IS 4 * column BYTES, not `column`: the copy writes `4 * column` bytes, so a
        # `column`-byte stride made every slot overlap the next three and ran the last layers PAST the end of
        # the buffer -- layer 39 wrote 61,440 bytes into whatever followed it, which is `_pfemb`, i.e. the
        # embed's own map. That overrun, not the embed, is what the map's first 59/60 "columns" were: 61,440
        # bytes is exactly 60 rows of 256 f32, and it is why the number did not move with the width or with
        # the gather. Measured, then fixed here.
        native.copy(cap[0] + 4 * column * layer, ops["x_ffn"] + last, 4 * column)
        native.copy(cap[1] + 4 * column * layer, ops["x_attn"] + last, 4 * column)
        # the partials are H f32 (4H bytes) a column, so their slots are 4H bytes wide (a two-buffer capture
        # has no room for them: it was built for the two residuals alone)
        if len(cap) > 3:
            native.copy(
                cap[2] + 4 * self.d.hidden * layer,
                ops["p_attn"] + 4 * self.d.hidden * col,
                4 * self.d.hidden,
            )
            native.copy(
                cap[3] + 4 * self.d.hidden * layer,
                ops["p_ffn"] + 4 * self.d.hidden * col,
                4 * self.d.hidden,
            )

    def _program(self, s: Shape) -> _Program:
        if (prog := self._programs.get(s)) is not None:
            return prog
        cfg, tb, base = self.cfg, self.tables[s], self.table
        gathered = self.d.gathered(s.T)

        def t(name: str) -> int:
            return base + tb.off[name]

        def rd(partial: int) -> int:
            """where a graph reads a partial: its all-gathered copy in a gathered step"""
            return (
                self.pall[self.pbuf.index(partial)]
                if gathered and partial in self.pbuf
                else partial
            )

        prog = _Program()
        x, c, p = self.x, self.cbuf, self.pbuf
        head = {
            "tok": t("tok"),
            "meta": t("meta"),
            "arena": self.arena,
            # the LISTED (compressed) gathers read their own arena: the same pool on this path, a separate
            # replicated pool for a CP4 round (whose window keys live in the linear staging)
            "cmp_arena": self.arena,
            "cmp_state": self.state,
        }
        prog.embed = self._op(
            self.r["embed", s], None, {**head, "X": x[1], "c": c[1], "X_out": x[0]}
        )
        if os.environ.get("RESIN_DS41_CP4_DEBUG") and s.T == 2048:
            # which tensor the embed gathers: the bound `emb` address beside `self.w["emb"]`'s
            # `_Op` keeps the recipe and the address array in persistent order
            _b = dict(zip(prog.embed.recipe.persistent, prog.embed.addresses.tolist()))
            print(
                f"[embaddr] rank {self.rank} T{s.T} bound emb {_b.get('emb', -1):#x} "
                f"self.w[emb] {self.w.get('emb', -1):#x} "
                f"match {_b.get('emb') == self.w.get('emb')}",
                flush=True,
            )
        if ("embed_img", s) in self.r:
            prog.embed_img = self._op(
                self.r["embed_img", s],
                None,
                {
                    **head,
                    "X": x[1],
                    "c": c[1],
                    "X_out": x[0],
                    "img": self.io["img"],
                    "img_span": self.io["img_span"],
                },
            )
        if ("ixg", s, 1) in self.r:
            prog.ixg = [
                self._op(
                    self.r["ixg", s, r],
                    None,
                    {
                        "blk": t(f"blk{r}"),
                        "ix_rec": t(f"ix{r}.rec"),
                        "ix_gbase": t(f"ix{r}.gb"),
                    },
                )
                for r in (1, 2)
            ]
        cur, cin, pin = (
            0,
            self.c_identity[s.T],
            self.pzero,
        )  # the streams, the incoming coefficients and partial
        cnext, pnext = 0, 0
        for layer in range(self.n_layers):
            ratio = self._ratio(layer)
            cs = "cs1" if ratio else "cs0"
            ops: dict = {}
            common = {
                **head,
                "cs": t(cs),
                "cs_inv": t(cs + "_inv"),
                "rows": t(f"rows.{layer}"),
                "slots": t("slots"),
                "lat_pages": t(f"lat.{layer}"),
            }
            if layer in self.engram_layers:
                other = next(k for k in (0, 1) if k != cur)
                eg = {
                    "eg_emb": self.io["eg_emb"]
                    if self.engram == "card"
                    else t(f"eg.{layer}")
                }
                if self.engram == "card":
                    rows, row0 = (
                        self.w[f"l{layer}.eg_rows"],
                        self.w[f"l{layer}.eg_row0"],
                    )
                    idx = (
                        {
                            "tok": t("tok"),
                            "eg_xh": t(f"eg_xh.{layer}"),
                            "eg_xl": t(f"eg_xl.{layer}"),
                        }
                        if self.hashed(s)
                        else {"eg_idx": t(f"eg.{layer}")}
                    )
                    ops["eg_gather"] = self._op(
                        self.r["eg_gather", s, rows, row0], layer, {**idx, **eg}
                    )
                ops["eg"] = self._op(
                    self.r["eg", s],
                    layer,
                    {
                        **eg,
                        "X": x[cur],
                        "c": cin,
                        "p": rd(pin),
                        "X_out": x[other],
                        "X_eg": x[2],
                        "eg_kv": self.io["eg_kv"],
                    },
                )
                if self.eg_sharded(s):
                    ops["eg_gate"] = self._op(
                        self.r["eg_gate", s], layer,
                        {"X": x[other], "X_eg": x[2], "eg_kv_all": self.io["eg_kv_all"]},
                    )  # fmt: skip
                cur = 2
                attn_io = {"X": x[cur], "c": cin}
            else:
                other = next(k for k in (0, 1) if k != cur)
                attn_io = {"X": x[cur], "c": cin, "p": rd(pin), "X_out": x[other]}
                cur = other
            attn_io.update(c_out=c[cnext], p_out=p[pnext])
            key = self._attention_key(layer, s)
            if key[6]:  # a DSpark target layer: its stream mean
                tap = cfg.dspark_target_layer_ids.index(layer)
                common["dsp_main"] = self.io[f"dsp_main{tap}"]
            if not ratio:
                # the window graph's softmax statistics, when the debug flag asked the graph for them
                dbg_io = (
                    {"win_dbg_mx": self.io["win_dbg_mx"], "win_dbg_ls": self.io["win_dbg_ls"],
                     "win_dbg_o": self.io["win_dbg_o"], "win_dbg_q": self.io["win_dbg_q"],
                     "win_dbg_ola0": self.io["win_dbg_ola0"],
                     "win_dbg_cat": self.io["win_dbg_cat"],
                     "win_dbg_q8": self.io["win_dbg_q8"],
                     "win_dbg_qs": self.io["win_dbg_qs"]}
                    if _win_dbg()
                    else {}
                )  # fmt: skip
                ops["attn"] = self._op(self.r[key], layer, {**common, **attn_io, **dbg_io})
            else:
                owner = cfg.kv_owner(layer)
                if layer in cfg.kv_source_layers:
                    common.update(
                        {
                            "cs_g": t("cs_g2" if ratio > 1 else "cs_g1"),
                            "cmp_store": t(f"cmp_store.{layer}"),
                        }
                    )
                    if ratio > 1:
                        common.update(
                            cmp_groups=t(f"cmp_groups.{layer}"),
                            cmp_rows=t(f"cmp_rows.{layer}"),
                        )
                tail = {
                    "cmp_blocks": t(f"cmp_blocks{ratio}"),
                    "cmp_loff": self.loff[owner],
                }
                dense = (
                    {"cslots": t(f"cslots{ratio}"), "cmp_lat": t(f"cmp_lat.{owner}")}
                    if self.dense(s)
                    else {}
                )
                if key[0] == "attn":  # both parts in one launch
                    ops["attn"] = self._op(
                        self.r[key], layer, {**common, **attn_io, **tail}
                    )
                    if (*key, "dense") in self.r:
                        ops["attn_dense"] = self._op(
                            self.r[(*key, "dense")],
                            layer,
                            {
                                **common,
                                **attn_io,
                                **dense,
                                "ix_score": self.ix_tile,
                                "ix_thr": self.io["ix_thr"],
                            },
                        )
                else:
                    ops["attn"] = self._op(self.r[key], layer, {**common, **attn_io})
                    if layer in cfg.index_source_layers:
                        ops.update(
                            self._ix_ops(s, ratio, layer, owner, head, tail, t)
                        )
                    if s.prefill:
                        ops["out_tiles"] = self._attn_tile_ops(s, layer, common, tail, t)
                        ops["out_wo"] = self._op(
                            self.r["out_wo", s], layer,
                            {"o_out": self.io["o_out"], "p_out": p[pnext]},
                        )
                    else:
                        ops["out"] = self._op(
                            self.r["out", s], layer, {**common, **tail, "p_out": p[pnext]}
                        )
                    if ("out", s, "dense") in self.r:
                        ops["out_dense"] = self._op(
                            self.r["out", s, "dense"],
                            layer,
                            {
                                **common,
                                **dense,
                                "p_out": p[pnext],
                                "ix_score": self.ix_tile,
                                "ix_thr": self.io["ix_thr"],
                            },
                        )
            # the buffer the attention wrote its residual into: it is where the ffn reads X, so the per-layer
            # capture can name it without repeating the ping-pong's own arithmetic
            ops["x_attn"] = x[cur]
            cin, pin = c[cnext], p[pnext]
            cnext, pnext = 1 - cnext, 1 - pnext
            other = next(k for k in (0, 1) if k != cur)
            ops["ffn"] = self._op(
                self.r["ffn", s], layer,
                {"meta": t("meta"), "X": x[cur], "c": cin, "p": rd(pin), "X_out": x[other], "c_out": c[cnext],
                 "p_out": p[pnext]},
            )  # fmt: skip
            ops["p_attn"], ops["p_ffn"], ops["x_ffn"] = pin, p[pnext], x[other]
            cur = other
            cin, pin = c[cnext], p[pnext]
            cnext, pnext = 1 - cnext, 1 - pnext
            prog.layers.append(ops)
        prog.head = self._op(
            self.r["head", s], None,
            {"X": x[cur], "c": cin, "p": rd(pin), "X_out": x[next(k for k in (0, 1) if k != cur)], "logits": self.logits},
        )  # fmt: skip
        if s.prefill:
            prog.head_sel = self._op(
                self.r["head_sel", s], None,
                {"X": x[cur], "c": cin, "p": rd(pin), "X_out": x[next(k for k in (0, 1) if k != cur)],
                 "logits": self.logits, "cols": t("head_cols")},
            )  # fmt: skip
        if self.stages:
            prog.inject = self._op(
                self.r["inject", s], None,
                {"cs": t("cs0"), "arena": self.arena,
                 **{f"rows{k}": t(f"rows.{self.n_layers + k}") for k in range(self.stages)}},
            )  # fmt: skip
        self._programs[s] = prog
        return prog

    # ------------------------------------------------------------------ the step

    # ------------------------------------------------------------------ DSpark

    def _draft_native(self, s: Shape, prog: dict):
        """``_draft_launches`` as one native program: the Markov launch of ``registers[0]`` rows a select."""
        from resin._resin import GaudiProgram

        T, ccl = s.T, self.nranks > 1
        native = GaudiProgram(1)
        native.section("draft")

        def launch(op) -> None:
            if isinstance(op, _IxMergeOp):  # the group's own scores, at their rows of the merge buffer
                self.device.d2d_multi(*op.copy)
            native.launch(op.recipe.handle, op.slots.tolist(), op.addresses.tolist())

        def reduce(partial: int) -> None:
            count = self.d.hidden * T
            if self.d.gathered(T):
                native.allgather(partial, self.pall[self.pbuf.index(partial)], count)
            else:
                native.allreduce(partial, count)

        launch(prog["embed"])
        for ops in prog["stages"]:
            launch(ops["attn"])
            if ccl:
                reduce(ops["p_attn"])
            launch(ops["ffn"])
            if ccl:
                reduce(ops["p_ffn"])
        launch(prog["head"])
        if ccl:
            native.allgather(self.logits, self.logits_all, self.d.vocab * T)
        else:
            native.copy(self.logits_all, self.logits, 4 * self.d.vocab * T)
        rows = sorted(prog["markov"])  # the Markov launch of each row count, the arms in this order
        table = [rows.index(b) if b in prog["markov"] else -1 for b in range(rows[-1] + 1)]
        native.select([(0, rows[-1] + 1)], table)
        for b in rows:
            native.arm()
            launch(prog["markov"][b])
        native.end()
        native.finish()
        self._draft_natives[s] = native
        return native

    def _draft_program(self, s: Shape) -> dict:
        if (prog := self._draft_programs.get(s)) is not None:
            return prog
        tb, base = self.tables[s], self.table
        gathered = self.d.gathered(s.T)

        def t(name: str) -> int:
            return base + tb.off[name]

        def rd(partial: int) -> int:
            return (
                self.pall[self.pbuf.index(partial)]
                if gathered and partial in self.pbuf
                else partial
            )

        x, c, p = self.x, self.cbuf, self.pbuf
        head = {
            "tok": t("tok"),
            "meta": t("meta"),
            "arena": self.arena,
            # the LISTED (compressed) gathers read their own arena: the same pool on this path, a separate
            # replicated pool for a CP4 round (whose window keys live in the linear staging)
            "cmp_arena": self.arena,
            "cmp_state": self.state,
        }
        prog: dict = {
            "embed": self._op(self.r["embed", s], None, {**head, "X": x[1], "c": c[1], "X_out": x[0]}),
            "stages": [],
        }  # fmt: skip
        # the first stage starts as layer 0 does: identity coefficients, a zero partial
        cur, cin, pin, cnext, pnext = 0, self.c_identity[s.T], self.pzero, 0, 0
        for k in range(self.stages):
            layer = self.n_layers + k
            io = {
                **head, "cs": t("cs0"), "cs_inv": t("cs0_inv"), "rows": t(f"rows.{layer}"), "slots": t("slots"),
                "lat_pages": t(f"lat.{layer}"), "ix_lslots": t("dsp_lslots"), "dsp_bidx": t("dsp_bidx"),
                "X": x[cur], "c": cin, "p": rd(pin), "X_out": x[1 - cur], "c_out": c[cnext], "p_out": p[pnext],
            }  # fmt: skip
            ops = {"attn": self._op(self.r["dsp_attn", s], layer, io)}
            cur, cin, pin = 1 - cur, c[cnext], p[pnext]
            cnext, pnext = 1 - cnext, 1 - pnext
            ops["ffn"] = self._op(
                self.r["dsp_ffn", s], layer,
                {"meta": t("meta"), "X": x[cur], "c": cin, "p": rd(pin), "X_out": x[1 - cur], "c_out": c[cnext],
                 "p_out": p[pnext]},
            )  # fmt: skip
            ops["p_attn"], ops["p_ffn"] = pin, p[pnext]
            cur, cin, pin = 1 - cur, c[cnext], p[pnext]
            cnext, pnext = 1 - cnext, 1 - pnext
            prog["stages"].append(ops)
        prog["head"] = self._op(
            self.r["head", s], self.n_layers + self.stages - 1,
            {"X": x[cur], "c": cin, "p": rd(pin), "X_out": x[1 - cur], "logits": self.logits},
        )  # fmt: skip
        prog["markov"] = {
            b: self._op(
                self.r["dsp_markov", s, b],
                None,
                {
                    "logits_all": self.logits_all,
                    "dsp_anchor": t("dsp_anchor"),
                    "dsp_out": self.io["dsp_out"],
                },
            )
            for b in range(1, DSPARK_ROWS + 1)
            if ("dsp_markov", s, b) in self.r
        }
        self._draft_programs[s] = prog
        return prog

    # ------------------------------------------------------------------ tables

    def _step_program(self, s: Shape, prog: _Program):
        """``_step_launches``' calls of a step of ``s`` as one native program (``resin._resin.GaudiProgram``) with
        a section per part (``_sections``): the embedding, each layer (in ``_run_layer``'s order: the dense or
        plain attention and output launches, and a compressed layer's index launches and selection, chosen by the
        step's counts, ``_step_registers``), the DSpark injection, and the head for every column's logits and for
        column ``registers[_R_COLUMN]`` (``_head``)."""
        native = self._native_programs.get(s)
        if native is not None:
            return native
        from resin._resin import GaudiProgram

        native = GaudiProgram(_REGISTERS)
        T, ccl = s.T, self.nranks > 1
        if s.prefill and os.environ.get("RESIN_DS41_CP4_DEBUG") not in (None, "", "0"):
            # the per-layer capture's two buffers, once per model: 40 columns of 4H floats apiece
            if self._pfcap is None:
                H = self.d.hidden
                # one `4 * H` f32 column a layer, at the stride the copy writes (`pfcap_bytes`)
                self._pfcap = [
                    self._malloc(pfcap_bytes(H, self.n_layers)),
                    self._malloc(pfcap_bytes(H, self.n_layers)),
                    # the two PARTIALS at the same column: x0/x1 alone cannot say whether a layer's gap is its
                    # attention or its MoE, and `dump.L{n}` prints one ping-pong buffer forty times
                    self._malloc(4 * H * self.n_layers),
                    self._malloc(4 * H * self.n_layers),
                ]
                # the embed's own output over whole COLUMNS: the residual is (features, tokens) with the
                # feature dim contiguous, so one token's `4 * H` values are ONE contiguous run and the first
                # `PF_EMB_COLS` columns are a contiguous block of `PF_EMB_COLS * 4 * H` f32. The map used to
                # copy `4 * 256 * T` BYTES and read it as (T, 256), which is not a column map at all: that
                # block is only the first `256 * T / (4 * H)` tokens (25.6 at T = 2048, 6.4 at T = 512), and
                # the rows it printed were 256-element slices of them.
                self._pfemb = self._malloc(4 * PF_EMB_COLS * 4 * H)
                # THE WINDOW ATTENTION'S STATISTICS AND q, PER LAYER. `win_dbg_mx`/`win_dbg_ls` are ONE buffer
                # that every ratio-0 layer's graph writes, so a post-step read of them is the LAST window
                # layer's numbers -- and comparing that against the CP4 round's per-layer `cap_mx_l` compares
                # two different layers, which is exactly the trap that made "L0's window attention differs"
                # look head-for-head while the CP4 side was reading layer 0. One copy a layer, at the same
                # column and in the graph's own lane arithmetic (a token's `heads` lanes start at `c * heads`),
                # is what makes the comparison a comparison. `q` is the other half: the slot graph's score is
                # q.k, so a score gap is either q or k, and this is the half the two arms share.
                self._pfmx = self._malloc(4 * self.d.heads * self.n_layers)
                self._pfls = self._malloc(4 * self.d.heads * self.n_layers)
                self._pfq = self._malloc(
                    2 * self.d.heads * self.d.head_dim * self.n_layers
                )
                # the window graph's raw attention output at the capture column, per layer: `win_dbg_o` is
                # shared by every ratio-0 layer, so a post-step read of it is the last window layer's
                self._pfo = self._malloc(4 * self.d.head_dim * self.n_layers)
                # group 0's wo_a product and the whole concatenation, at the capture column, per layer
                self._pfoa = self._malloc(4 * self.d.o_lora * self.n_layers)
                self._pfcat = self._malloc(
                    4 * self.d.o_lora * self.d.groups * self.n_layers
                )
                # BOTH coefficient tables, per layer, whole: a (T, 24) table is lane-major, so one column's 24
                # lanes are strided by T and no copy can extract them -- 24 * T floats a buffer a layer
                # (196 KiB at T = 2048) is what lets the dump index any lane of the capture column.
                self._pfc = [
                    self._malloc(4 * COEF_LANES * T * self.n_layers),
                    self._malloc(4 * COEF_LANES * T * self.n_layers),
                ]
                # THE ATTENTION'S PARTIAL at the capture column, per layer, AFTER the collective: at a 2048
                # column step `gathered` is false (GATHER_T is 0, so no step gathers), `reduce` all-reduces in place and the
                # buffer holds the SUM -- which is what the post-mix reads, and so what the round's complete
                # partial is directly comparable to.
                self._pfpa = self._malloc(4 * self.d.hidden * self.n_layers)

        def launch(op) -> None:
            if isinstance(op, _IxMergeOp):  # the group's own scores, at their rows of the merge buffer
                native.copy_multi(
                    op.copy[0].tolist(), op.copy[1].tolist(), op.copy[2].tolist()
                )
            native.launch(op.recipe.handle, op.slots.tolist(), op.addresses.tolist())

        def reduce(partial: int) -> None:
            count = self.d.hidden * T
            if self.d.gathered(T):
                native.allgather(partial, self.pall[self.pbuf.index(partial)], count)
            else:
                native.allreduce(partial, count)

        def dense_or(ops: dict, name: str, ratio: int) -> None:
            """``name``'s launch, or its dense form in a step whose counts say dense for ``ratio``"""
            if ratio in _R_DENSE and f"{name}_dense" in ops:
                native.select([(_R_DENSE[ratio], 2)], [0, 1])
                native.arm()
                launch(ops[name])
                native.arm()
                launch(ops[f"{name}_dense"])
                native.end()
            else:
                launch(ops[name])

        def index(ratio: int, ops: dict) -> None:
            """The tiled index chain: the plain arm (each group's score launches and its merge), the candidate
            arm (with each group's block maxima or candidate mask, and the tail that publishes the blocks), and
            the sparse reindex path (its launches over the candidate blocks and their compact selection). The
            register of each arm takes its groups' launches, so a step runs only the groups it needs."""
            plain = ops["ixp"]
            # the rows arm's selection is an ALTERNATIVE, not part of the taken list: `ixp` ends with the plain
            # one-pass selection and `ixpf` holds the candidate-pruned one. `_R_PFSEL` (the fill's per-step
            # Counts::pfsel) picks which launch runs -- the prefilter pays only from 32768 visible keys up.
            ixpf = ops.get("ixpf") or []
            ixsel = ops.get("ixsel")
            ixd = ops.get("ixdense") or []
            chunks = ops.get("ixchunks")
            if chunks:
                # THE ROWS ARM (decode and prefill): its arm select is VACUOUS -- `ixp`, `ixc2` and `ixsp` are
                # all the same score list and the select table is all arm 0 -- so emitting the tiled chain's
                # select/arms block here launched the first chunk's first `counts.ix` score launches a SECOND
                # time (on a decode step, one column chunk, that is the whole score list twice). The chunk loop
                # is the only score launch path: each chunk's scores as a take group over the visible-group
                # register, then its selection. The chunks share ONE slab, so chunk c's selection must run
                # before chunk c+1's first score launch. `ix_thr`'s whole-buffer writer (the dense arm) goes
                # before the FIRST selection, or it would clobber that chunk's thresholds for good.  (It used
                # to be launched twice -- once here before the loop and once at ci == 0; the ci == 0 copy is
                # the one that stays, right before the first selection.)
                for ci, (scores, psel, pfsel_) in enumerate(chunks):
                    native.take(_R_IX[ratio])
                    for op in scores:
                        launch(op)
                    native.end()
                    if ci == 0 and ixd:
                        native.select([(_R_DENSE[ratio], 2)], [0, 1])
                        native.arm()
                        for op in ixd:
                            launch(op)
                        native.arm()
                        native.end()
                    if pfsel_ is not None and ratio in _R_PFSEL:
                        native.select([(_R_PFSEL[ratio], 2)], [0, 1])
                        native.arm()
                        launch(psel)
                        native.arm()
                        launch(pfsel_)
                        native.end()
                    else:
                        launch(psel)
                # the candidate source's block publication over the slab (decode): after the chunk's
                # selection, before the user layers' sparse arm reads cand_list
                for op in ops.get("ixcand") or []:
                    launch(op)
                return
            taken = plain
            arms = (
                (taken, _R_IX[ratio], []),
                (ops.get("ixc2", plain), _R_PF[ratio], ops.get("ixc_tail", [])),
                (ops.get("ixsp", plain), _R_IXC, ops.get("ixsp_tail", [])),
            )
            # A step that needs an arm the layer does not have falls back to the PLAIN arm, which is the only
            # arm the rows arm emits -- so every (sparse, cand) combination resolves to 0 there, and the rows
            # score is what runs whatever the fill's flags say. (It used to map (0,1) to arm 1 whenever `ixc2`
            # was present, and the rows arm emitted `ixc2`, so `cand` -- which the fill sets above 16384 visible
            # keys -- silently swapped the chain in for the rows score above 16k.)
            native.select(
                [(_R_SPARSE, 2), (_R_CAND, 2)],
                [
                    0,
                    1 if "ixc2" in ops else 0,
                    2 if "ixsp" in ops else 0,
                    2 if "ixsp" in ops else (1 if "ixc2" in ops else 0),
                ],
            )
            for arm, register, tail in arms:
                native.arm()
                native.take(register)
                for op in arm:
                    launch(op)
                native.end()
                for op in tail:
                    launch(op)
            native.end()
            # the dense arm's mask inputs, when this step is dense (the fill's `Counts::dense`: every column of
            # the chunk sees at most DENSE_KEYS entries). Arm 0 is empty for a sparse step, so long context pays
            # nothing.
            if ixd and ratio in _R_DENSE:
                native.select([(_R_DENSE[ratio], 2)], [0, 1])
                native.arm()
                for op in ixd:
                    launch(op)
                native.arm()
                native.end()
            if ixsel is not None and ixpf:
                native.select([(_R_PFSEL[ratio], 2)], [0, 1])
                native.arm()
                launch(ixsel)
                native.arm()
                launch(ixpf)
                native.end()
            elif ixsel is not None:
                launch(ixsel)


        native.section("embed")
        if prog.embed_img is not None and s.prefill:
            # a text prefill takes arm 0 and launches exactly what it launched before: the splicing
            # graph is a separate arm, not a no-op splice on every prompt.
            #
            # PREFILL ONLY, and that is a measured decision: the select costs a submission on every
            # step it appears in, and at decode w1 - the width where the host is the bottleneck -
            # that was 12.56 -> 16.34 ms a step (23%) against the same build without media. An image
            # span can only ever be in a prefill chunk (the reference asserts start_pos == 0, and the
            # Engine keeps a span inside one prefill row), so a decode step's embed section keeps the
            # single launch it always had and pays nothing.
            native.select([(_R_MEDIA, 2)], [0, 1])
            native.arm()
            launch(prog.embed)
            native.arm()
            launch(prog.embed_img)
            native.end()
        else:
            launch(prog.embed)
        if s.prefill and self._pfcap is not None:
            # the embed's output over the first `PF_EMB_COLS` columns (whole columns: the feature dim is
            # contiguous, so a column is one run and the block is contiguous)
            native.copy(self._pfemb, self.x[0], 4 * PF_EMB_COLS * 4 * self.d.hidden)
        # the tiled index chain's group tables: one launch per ratio for the whole step, whatever the number of
        # merge groups (ds_ix_gslot derives each group's slot records from the step's positions). These share
        # the embed section: the executor's `_sections` numbering assumes embed=0, layers=1..n, inject=n+1,
        # head=n+2, head_column=n+3, so a separate index-group section would shift the head/head_column indices
        # and the sampler would read the wrong logits (prefill and decode both garbled).
        if prog.ixg:
            for op in prog.ixg:
                launch(op)
        # DIAGNOSTIC: snapshot the fill's ix_vis tables during prefill (post-step dumps are post-decode).
        if os.environ.get("RESIN_DS41_DUMP") and s.prefill:
            if not hasattr(self, "_trace_ixvis"):
                self._trace_ixvis = [self._malloc(4 * TMAX), self._malloc(4 * TMAX)]
            _tb = self.tables[s]
            native.copy(self._trace_ixvis[0], self.table + _tb.off["ix_vis1"], 4 * T)
            native.copy(self._trace_ixvis[1], self.table + _tb.off["ix_vis2"], 4 * T)
        for layer, ops in enumerate(prog.layers):
            native.section(f"layer {layer}")
            ratio = self._ratio(layer)
            if "eg" in ops:
                if "eg_gather" in ops:
                    launch(ops["eg_gather"])
                    if ccl:
                        native.allreduce(self.io["eg_emb"], 256 * J * T)
                launch(ops["eg"])
                if "eg_gate" in ops:
                    if ccl:
                        native.allgather(self.io["eg_kv"], self.io["eg_kv_all"], self.eg_rows_r * T)
                    launch(ops["eg_gate"])
            dense_or(ops, "attn", ratio)
            if self._pfcap is not None and not ratio:
                # this layer's window statistics and q at the capture column, out of the shared buffers while
                # they still hold THIS layer's attention (the next ratio-0 layer overwrites them)
                _nh, _c = self.d.heads, PF_CAPTURE_COL if T > PF_CAPTURE_COL else T - 1
                native.copy(
                    self._pfmx + 4 * _nh * layer, self.io["win_dbg_mx"] + 4 * _c * _nh, 4 * _nh
                )
                native.copy(
                    self._pfls + 4 * _nh * layer, self.io["win_dbg_ls"] + 4 * _c * _nh, 4 * _nh
                )
                native.copy(
                    self._pfq + 2 * _nh * self.d.head_dim * layer,
                    self.io["win_dbg_q"] + 2 * _nh * self.d.head_dim * _c,
                    2 * _nh * self.d.head_dim,
                )
                native.copy(
                    self._pfo + 4 * self.d.head_dim * layer,
                    self.io["win_dbg_o"] + 4 * self.d.head_dim * _nh * _c,
                    4 * self.d.head_dim,
                )
                native.copy(
                    self._pfoa + 4 * self.d.o_lora * layer,
                    self.io["win_dbg_ola0"] + 4 * self.d.o_lora * _c,
                    4 * self.d.o_lora,
                )
                native.copy(
                    self._pfcat + 4 * self.d.o_lora * self.d.groups * layer,
                    self.io["win_dbg_cat"] + 4 * self.d.o_lora * self.d.groups * _c,
                    4 * self.d.o_lora * self.d.groups,
                )
            if "ixp" in ops:
                index(ratio, ops)
                if (_os.environ.get("RESIN_DS41_PFLIST") and s.prefill
                        and layer in getattr(self, "pf_list", {})):
                    native.copy(self.pf_list[layer], self.io["ix_list"], 4 * L.INDEX_TOP * T)
                    native.copy(self.pf_lslots[layer], self.io["ix_lslots"], 4 * 8 * T)
                    native.copy(self.pf_meta, self.table + self.tables[s].off["meta"], 8)
                    if layer == self.cfg.candidate_source_layer:
                        native.copy(self.pf_cand, self.io["cand_list"],
                                    4 * max(1, self.cfg.candidate_topk_blocks) * T)
                if (_os.environ.get("RESIN_DS41_IXCAP") and s.prefill
                        and layer == max(self.cfg.index_source_layers)):
                    native.copy(self.ixcap_list, self.io["ix_list"], 4 * L.INDEX_TOP * T)
                    native.copy(self.ixcap_tile, self.ix_tile, 4 * self.ix_rows(s) * T)
                if (_os.environ.get("RESIN_DS41_IXCAP") and not s.prefill
                        and layer in getattr(self, "ixcap_dl", {})):
                    native.copy(self.ixcap_dl[layer], self.io["ix_list"], 4 * L.INDEX_TOP * T)
                    native.copy(self.ixcap_dt[layer], self.ix_tile, 4 * self.ix_rows(s) * T)
                if _os.environ.get("RESIN_DS41_IXCAP") and layer in getattr(self, "cap", {}):
                    cp = self.cap[layer]
                    q8b = L.INDEX_DIM * L.INDEX_HEADS
                    hsb = 4 * L.INDEX_HEADS
                    lb = 4 * L.INDEX_TOP
                    sb = 4 * 8
                    xb = 4 * self.d.hidden * 4
                    tb = 4 * self.ix_rows(s)
                    if not s.prefill:
                        native.copy(cp["d_q8"], self.io["ix_q8"], q8b)
                        native.copy(cp["d_qs"], self.io["ix_qs"], hsb)
                        native.copy(cp["d_w"], self.io["ix_w"], hsb)
                        native.copy(cp["d_list"], self.io["ix_list"], lb)
                        native.copy(cp["d_lslots"], self.io["ix_lslots"], sb)
                        native.copy(cp["d_tile"], self.ix_tile, tb)
                        native.copy(cp["d_x"], ops["x_ffn"], xb)
                    else:
                        native.copy(cp["p_q8"], (self.io["ix_q8"], 7, q8b), q8b)
                        native.copy(cp["p_qs"], (self.io["ix_qs"], 7, hsb), hsb)
                        native.copy(cp["p_w"], (self.io["ix_w"], 7, hsb), hsb)
                        native.copy(cp["p_list"], (self.io["ix_list"], 7, lb), lb)
                        native.copy(cp["p_lslots"], (self.io["ix_lslots"], 7, sb), sb)
                        native.copy(cp["p_tile"], (self.ix_tile, 7, tb), tb)
                        native.copy(cp["p_x"], (ops["x_ffn"], 7, xb), xb)
            if "out_tiles" in ops:
                # the bounded stream: T/Q tile launches then the wo projection; the dense arm (short context)
                # is the alternative the counts register selects
                if ratio in _R_DENSE and "out_dense" in ops:
                    native.select([(_R_DENSE[ratio], 2)], [0, 1])
                    native.arm()
                    for op in ops["out_tiles"]:
                        launch(op)
                    launch(ops["out_wo"])
                    native.arm()
                    launch(ops["out_dense"])
                    native.end()
                else:
                    for op in ops["out_tiles"]:
                        launch(op)
                    launch(ops["out_wo"])
            elif "out" in ops:
                dense_or(ops, "out", ratio)
            if ccl:
                reduce(ops["p_attn"])
            if self._pfcap is not None and s.prefill and not ratio:
                native.copy(
                    self._pfpa + 4 * self.d.hidden * layer,
                    ops["p_attn"]
                    + 4 * self.d.hidden * (PF_CAPTURE_COL if T > PF_CAPTURE_COL else T - 1),
                    4 * self.d.hidden,
                )
            launch(ops["ffn"])
            if ccl:
                reduce(ops["p_ffn"])
            if self._pfcap is not None and s.prefill:
                # this layer's two coefficient tables, whole, while they are still this layer's
                for _cb in (0, 1):
                    native.copy(
                        self._pfc[_cb] + 4 * COEF_LANES * T * layer,
                        self.cbuf[_cb],
                        4 * COEF_LANES * T,
                    )
            if s.prefill:
                # RESIN_DS41_CP4_DEBUG: this layer's two residuals, out of the ping-pong while it is still
                # this layer's (nothing happens with the flag unset). At layer 0 it also prints WHICH
                # ping-pong buffer each probe reads, so a swapped label cannot masquerade as a numerics gap.
                if layer == 0 and self._pfcap is not None:
                    print(
                        f"[pfcap] rank {self.rank} L0 x_attn {ops['x_attn']:#x} "
                        f"x_ffn {ops['x_ffn']:#x} x0 {self.x[0]:#x} x1 {self.x[1]:#x}",
                        flush=True,
                    )
                self._pf_capture(native, ops, T, layer)
        native.section("inject")
        if prog.inject is not None:
            launch(prog.inject)
        # the head (``_head``): every column's logits, or one column's (gathered as a one-column step's)
        # the head: a prefill chunk's compact selected columns (normal sampling) or the full head
        # (prompt logprobs, which needs arbitrary columns); decode's full T <= MAX_T columns
        native.section("head")
        if prog.head is not None:
            if s.prefill and getattr(prog, "head_sel", None) is not None:
                launch(prog.head_sel)
                count = self.d.vocab * HEAD_COLS
            else:
                launch(prog.head)
                count = self.d.vocab * T
            if ccl:
                native.allgather(self.logits, self.logits_all, count)
            else:
                native.copy(self.logits_all, self.logits, 4 * count)
        # A prompt-logprob chunk needs the sampled last column in the compact buffer too. Its full head
        # has just written every column, so gather only `R_COLUMN`; the scorer then gathers its own runs.
        native.section("head_column")
        if prog.head is not None and s.prefill:
            launch(prog.head)
            if ccl:
                native.allgather((self.logits, _R_COLUMN, 4 * self.d.vocab), self.logits_all, self.d.vocab)
            else:
                native.copy(self.logits_all, (self.logits, _R_COLUMN, 4 * self.d.vocab), 4 * self.d.vocab)
        native.finish()  # the program holds copies of the ops' bindings
        self._native_programs[s] = native
        return native

    def _native_fill(self):
        """The native step fill (``resin._resin.Ds41Fill``, built with the ``gaudi`` feature) of every shape's tables
        (the CPU tests keep a numpy fill of the same tables)."""
        try:
            from resin._resin import Ds41Fill
        except ImportError as error:
            raise RuntimeError(
                "DeepSeek-V4.1 steps run in the native executor: resin must be built with the gaudi feature"
            ) from error
        cfg, geo = self.cfg, self.geo
        # host-Engram: the fill gathers + dequantizes the rows from the shared mmap tables in Rust.
        # One (weight, scale) pair per Engram layer index e (a dummy empty pair for a layer this rank
        # does not run, which no shape's engram_emb descriptor references).
        engram_host = None
        if self.engram == "host" and self.engram_layers:
            engram_host = []
            for layer in cfg.engram_layer_ids:
                if layer in self.eg_host:
                    engram_host.append(self.eg_host[layer])
                else:
                    engram_host.append(
                        (np.zeros((0, 256), np.uint8), np.zeros((0, 8), np.uint8))
                    )
        engram = None
        if self.engram_layers:
            h = self._engram_hash()
            engram = (
                np.asarray(h.token_map, np.int64).tolist(),
                int(h.pad_id),
                int(cfg.engram_pad_token_id),
                np.asarray(h.multipliers, np.int64).ravel().tolist(),
                cfg.engram_max_ngram_size,
                cfg.engram_n_heads,
                len(cfg.engram_layer_ids),
                np.asarray(h.primes, np.int64).ravel().tolist(),
                np.asarray(h.offsets, np.int64).ravel().tolist(),
            )
        cs = cfg.candidate_source_layer
        native = Ds41Fill(
            heads=self.d.heads,
            index_heads=L.INDEX_HEADS,
            sliding_window=cfg.sliding_window,
            layer_rows=self._layer_rows.tolist(),
            owners=[
                (cfg.compress_ratios[o], geo.owner_pages(o), geo.owner_offset(o))
                for o in geo.owners
            ],
            pending=[geo.owners.index(o) for o in geo.pending_owners],
            pages=self.pages,
            kmax=self.kmax,
            kc=self.kc,
            candidate=(cfg.compress_ratios[cs], cfg.candidate_topk_blocks)
            if cs >= 0
            else None,
            engram=engram,
            cs0=np.ascontiguousarray(self._cs_all[0], np.float32),
            cs1=np.ascontiguousarray(self._cs_all[1], np.float32),
            radix_min=RADIX_MIN,
            prefilter=(PREFILTER_BLOCKS, PREFILTER_MIN),
            dense_keys=DENSE_KEYS,
            geometry=(PAGE_TOKENS, HISTORY_TOKENS, CMP_PAGE_ROWS, INDEX_ROWS, INDEX_KEYS, PENDING_SLOTS),
            engram_host=engram_host,
        )
        for s, tb in self.tables.items():
            off = tb.off
            layers = range(self.n_layers + self.stages)
            dense = self.dense(s)
            native.add_shape(
                {
                    "t": s.T,
                    "prefill": s.prefill,
                    "qb": s.qb,
                    "win_slots": s.win_slots,
                    "win_pages": s.win_keys // PAGE_TOKENS,
                    "groups2": s.groups2,
                    "ix_visb2": off["ix_visb2"],
                    "cslots": (off["cslots1"], off["cslots2"]) if dense else None,
                    "cmp_lat": [off[f"cmp_lat.{o}"] for o in geo.owners] if dense else [],
                    "draft": (off["dsp_bidx"], off["dsp_lslots"], off["dsp_anchor"])
                    if "dsp_bidx" in off
                    else None,
                    "engram_ids": [
                        (off[f"eg.{layer}"], cfg.engram_layer_ids.index(layer))
                        for layer in self.engram_layers
                    ]
                    if self.engram == "card" and not self.hashed(s)
                    else [],
                    "engram_emb": [
                        (off[f"eg.{layer}"], cfg.engram_layer_ids.index(layer))
                        for layer in self.engram_layers
                    ]
                    if self.engram == "host"
                    else [],
                    "ix_slots": s.ix_slots,
                    "ix_tp": self.ix_tp(s),
                    "ix_lpg": self.ix_lpg(s),
                    "ix_chain_g": IX_CHAIN_G,
                    "ix_rows": self.ix_rows(s),
                    "blk": (off["blk1"], off["blk2"]),
                    "ix_rec": (off["ix1.rec"], off["ix2.rec"]),
                    "ix_gb": (off["ix1.gb"], off["ix2.gb"]),
                    "nbytes": tb.nbytes,
                    "zero": [(int(a), int(b)) for a, b in tb.zero],
                    "tok": off["tok"],
                    "meta": off["meta"],
                    "head_cols": off["head_cols"],
                    "cs": (off["cs0"], off["cs1"]),
                    "cs_inv": (off["cs0_inv"], off["cs1_inv"]),
                    "cs_g2": off["cs_g2"],
                    "cs_g1": off["cs_g1"],
                    "cmp_store": [off[f"cmp_store.{o}"] for o in geo.owners],
                    "cmp_groups": [off[f"cmp_groups.{o}"] for o in geo.pending_owners],
                    "cmp_rows": [off[f"cmp_rows.{o}"] for o in geo.pending_owners],
                    "slots": off["slots"],
                    "rows": [off[f"rows.{layer}"] for layer in layers],
                    "lat": [off[f"lat.{layer}"] for layer in layers],
                    "wslots": off["wslots"],
                    "win_pos": [off[f"win_pos.{layer}"] for layer in layers],
                    "ix_visb": off["ix_visb"],
                    "ix_visc": off["ix_visc"],
                    "ixsc_rec": off["ixsc.rec"],
                    "sparse_batch": self.sparse_batch(s),
                    "ixsc_batches": self.ixsc_batches(s),
                    "ixc_per_batch": self.ixc_launches(s),
                    "ix_slot_stride": L.IX_SLOT_STRIDE,
                    "ix_vis": (off["ix_vis1"], off["ix_vis2"]),
                    "cmp_blocks": (off["cmp_blocks1"], off["cmp_blocks2"]),
                    "engram": [
                        (
                            off[f"eg_xh.{layer}"],
                            off[f"eg_xl.{layer}"],
                            cfg.engram_layer_ids.index(layer),
                        )
                        for layer in self.engram_layers
                    ]
                    if self.engram_layers and self.hashed(s)
                    else [],
                }
            )
        return native
