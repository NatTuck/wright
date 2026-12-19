"""Chunk-parallel (CP4) prefill for DeepSeek-V4.1-Flash on four Gaudi ranks.

This module is the *plan* of the CP4 prefill and nothing else: every number the four ranks exchange, every
table entry the host writes, and every byte of the per-card replicated weight arena, derived from the
round's geometry. It touches no device, so the whole of it is exercised by host tests
(``tests/test_deepseek_v41_cp4.py``), and the executor and the graph builders consume it instead of
re-deriving anything.

The design, from ``refs/Gaudi2-dsv41/csrc/engine/dsv41_cp4_prefill.cpp`` (structure only; every kernel is
Wright's own):

- A round carries ``4 * tp`` global tokens. Rank ``r`` owns the contiguous global range
  ``[start + r*tp, start + (r+1)*tp)`` and splits it into ``tp // R`` slices of ``R = 512`` tokens.
- Every layer runs on all four ranks at once over their own slices, layer-outer / slice-inner. Attention
  is the full 64 heads on the owned tokens, so **attention makes no collective at all**.
- The window seam is one all-gather of 176 rows per layer. Rank ``r > 0``'s slice 0 takes rank ``r-1``'s
  last 128 rows out of that gather; a later slice shifts the previous local slice; rank 0's slice 0 takes
  the previous round's ring out of its own arena. The round-ending 176 real rows go into every rank's
  per-layer window ring, so decode and the prefix cache see the same complete state.
- The compressed-KV and index-K seams exist only at the four KV-source layers (2, 8, 14, 20): each rank
  compresses its own tokens and all-gathers the rows into the replicated owner pools; the ratio-2
  compressor state is broadcast from the rank that owns the round's tail.
- The shared expert is unsharded (its weights are replicated), so it makes no collective either.
- The routed MoE runs **once per layer over all ``4 * tp`` global tokens** with the expert shards, on
  fixed-capacity tiles, and reduce-scatters back to the sequence owners.

Every collective has a shape fixed at ``tp`` (or at ``R``); real lengths and positions mask the padded
rows, and only the owner of the round's last real token produces logits and DSpark targets.

TWO ROUND WIDTHS RUN IN ONE PROCESS (``ROUND_TPS``): the shipped ``tp = 1024`` (4,096-token rounds) and the
short ``tp = 512`` (2,048-token rounds, one slice a rank). ``plan_route`` picks per ROW the smallest geometry
whose round holds it, so a 2,048-token prompt is one unpadded 2,048-token round instead of a padded 4,096 one,
and the rows of a longer prompt keep the 4,096-token round. Every derivation here takes ``tp`` as a parameter
and the buffers are sized for the widest geometry, so a 512 round binds their first half.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

R = 512
"""tokens per local slice (the reference's ``kSliceR``)"""
WINDOW = 128
"""the sliding window"""
WIN_RING = 176
"""the per-layer window ring depth: 128 + 48 (the reference's ``kWindowRingDepth``)"""
COMP_TILE_W = 512
"""compressed entries one query can see (``index_topk``)"""
WIN_BUF_CAP = 256
"""the window mask's physical stride (the reference's ``kWindowBufCap``)"""
COMP_STATE_LEN = 8
"""``KV_ROW_BYTES``-sized words in one pending-state record: a record is ``[kv 512 | score 512]`` f32, i.e.
1024 f32 = 8 x (``KV_ROW_BYTES`` / 4). It was 64, which is EIGHT RECORDS -- stale, and harmless only because
the ``broadcast:compressor_state`` handler that consumed it had never been emitted. A constant that has never
been executed has never been checked, which is why the count and the offset were both wrong in that handler
and nobody had noticed."""
CMP_PAGE_ROWS = 80
"""rows of a compressed latent page: 64 code rows (two entries a row) and 16 scale rows (eight a row)"""
INDEX_PAGE_ROWS = 17
"""rows of an index-key page: 16 code rows (eight keys a row) and one e8m0 scale row"""
PAIR_ROWS = CMP_PAGE_ROWS + INDEX_PAGE_ROWS
"""rows one 128-entry page pair takes in the arena's history block, latent page then index page"""
"""rows of the ratio-2 compressor state the seam broadcasts (the reference's ``kCompStateLen``)"""
IDX_HEAD_DIM = 128
KV_ROW_BYTES = 512
ARENA_BLOCK_ROWS = 1024
"""rows an arena block holds (the store's and the gather's addressing unit)"""
"""one window or compressed latent key row: ``head_dim`` FP8 codes"""
INDEX_ROW_BYTES = 128
"""one index key row: ``index_head_dim`` FP8 codes"""
HISTORY_TOKENS = 256
"""tokens one arena HISTORY block spans (``cache.HISTORY_TOKENS``)"""
WIN_STAGE_KEYS = 640
"""the linear window a slice's queries read: 128 positions before the slice and its own 512"""
WIN_STAGE_SLOTS = 8
"""query slots of the staging's attention: 8 slots of 64 columns cover a slice's R columns"""
WIN_SLOT_COLS = 64
QUERY_BLOCK = 128
"""the step shape's query block (``Shape.qb`` for a prefill row, ``QUERY_BLOCK`` in ``model``): the width the
index chain's ``blk`` table has one entry per, and the width a window slot's mask covers at most. NOT
``WIN_SLOT_COLS``: the staging's attention packs 8 slots of 64 columns over one slice, but ``blk`` is read
by ``ds_ix_gslot`` against ``Shape.blocks`` blocks of ``qb`` columns, so a 64-column ``blk`` makes block b
claim ``pos0 + 64 b`` and half the entries its last column can see."""
WIN_STAGE_PAGES = 5
"""the staging buffer's pages: five 128-position pages (128 rows each plus their scale row)"""
WIN_STAGE_ROWS = WIN_STAGE_PAGES * 129
SEAM_PAGES = 4
"""pages of the staging the window seam gathers: the WHOLE window staging, i.e. every column of the tail
slice (page 0 holds the 128 positions before it and is not sent).

It was 2 (the last two pages, columns 256..511), which made the round's window publication -- which copies
the tail's page out of the gathered block -- impossible for every round whose tail starts before column 256:
half the padded rounds, including the 3840-token first row the prefix-cache planner produces for a 4096-token
prompt. Sending every page costs 4 * SEAM_ROWS * 512 bytes a layer a rank (~1 MB, ~28 MB a round, ~16 us of
DMA) and makes the block hold the slice's every column, so any tail's page is in it."""
SEAM_ROWS = SEAM_PAGES * 129


def stage_row(position_offset: int) -> int:
    """The staging row holding the key of the position ``position_offset`` positions after the slice's start
    minus 128: page ``off // 128``, row ``off % 128``, each page 129 rows (128 keys and their scales)."""
    page, row = divmod(position_offset, 128)
    return page * 129 + row
NEEDS_DIRECT_UPLOAD = True
"""Whether any replicated tensor must be uploaded rather than gathered (`sh_w2`; see `arena_slots`)."""

RANKS = 4
TP_CHOICES = (512, 1024, 2048, 4096)
MAX_TP = TP_CHOICES[-1]
DISABLE_ENV = "DEBUG_DISABLE_RESIN_DS41_CP4"
"""The DEBUG switch that turns CP4 OFF. CP4 is the default prefill of a four-rank DSv4.1 process (the shipping
shape), so there is no positive environment variable to set and the launch line needs no CP4 line at all.

THE NAME SAYS WHAT IT IS: a debug-only A/B escape hatch. A process with four ranks and this unset (or empty, or
`0`) runs the production CP4 prefill; `1`/`on`/`yes`/`true` runs the ordinary full-layer path instead, which is
what an A/B run measures. Nothing else about the shape changes the default.

ONE NAME, IN ONE PLACE: the runner's CP4-off guard, every refusal message and `deploy.production` quote this
constant, so a reader of a message and a reader of a gate cannot disagree about what the environment says."""
TP = 1024
"""THE SHIPPED ROUND WIDTH: the tokens one rank owns of a round, so a round is ``RANKS * TP`` = 4,096 tokens.

A FIXED NUMBER, NOT AN ENVIRONMENT KNOB. It used to be `RESIN_DS41_CP4_TP`, and an environment override on a
geometry this load-bearing is a way to boot a configuration nothing was measured on: the round's span is also the
Engine's prefill row (`model.CP4_WRITE`), the preset's chunk, and every collective's shape. The geometry below
still takes ``tp`` as a PARAMETER -- the tests exercise 512, 2,048 and 4,096 to check the derivations -- but a
process runs exactly the geometries in ``ROUND_TPS`` and no other.
"""
TP_SMALL = 512
"""THE SHORT ROUND WIDTH: one 512-token slice a rank, so a round is ``RANKS * TP_SMALL`` = 2,048 tokens.

A SHORT PROMPT DOES NOT PAY FOR THE LONG ROUND'S PADDING. The shipped round is 4,096 tokens in SHAPE whatever
its real length, so a 2,048-token prompt (the policy threshold, and the 2,048-token tail row of a 14,336-token
prompt) ran as a PADDED 4,096 round: every layer's attention, compressor, seams and routed MoE ran over twice
the tokens it had. At ``tp = 512`` a rank owns one ``R = 512`` slice, so a 2,048-token round is EXACTLY the
prompt: no padding, half the routed MoE's global token set (``4 * tp`` = 2,048), half the compressor pages and
half the window stores. ``plan_route`` picks it per ROW: the smallest geometry in the process's ``ROUND_TPS``
whose round holds the row, so a 2,048-token row takes 512 and a longer row keeps 1,024 (the 20k/200k path is
unchanged).

``n_slices == 1`` is the only structural difference and every derivation in this module already takes ``tp`` as
a parameter (the seam's copies, the publication, the compressor pages, the history scatter, the MoE's packed
gather): a slice-0 seam takes its predecessor's page from the window gather, a rank-0 continuation round takes
the arena page the ring publication wrote, and the owner is rank 3's slice 0 column 511.
"""
ROUND_TPS = (TP_SMALL, TP)
"""The round geometries a serving process runs, smallest first: 2,048-token rounds and 4,096-token rounds.

BOTH ARE BUILT IN ONE PROCESS -- their graphs (``cp4/routed`` at G = 4 * tp, ``cp4/add`` at T = tp), their
program templates (``_cp4_templates`` keyed by ``tp``) and their per-round tables are keyed by the geometry --
because the choice is per ROW: a 2,048-token prompt is one ``tp = 512`` round and the rows of a 20k prompt stay
``tp = 1024``. The buffers are sized for the WIDEST geometry (``TP``) and a 512 round binds their first half,
which is what makes the two geometries share one allocation.
"""
MIN_ROUND_TOKENS = WIN_RING
"""the GEOMETRIC floor: the reference refuses a padded round shorter than its window ring
(``run_prefill_cp4_round``), because a padded round shorter than the ring would have its round-ending ring
reach before the round. This is a fact about the design, not a policy -- see ``CP4_MIN_ROUND_TOKENS`` for
the policy one."""

CP4_MIN_TOKENS = 2048
"""The POLICY threshold: the prompt length at or above which CP4 is cheaper than the ordinary full-layer path.

NOT the same quantity as ``TMAX`` (2048, ``model.py``), and the two must not be conflated:

* ``TMAX`` is a CAPABILITY limit -- the longest prefill row the ordinary path has a compiled graph for.
  Anything that needs the ordinary path's graph width keeps using it.
* ``CP4_MIN_TOKENS`` is a POLICY choice -- which of two working implementations is faster at this length.
  ``min_prompt``/``selected``/``plan_route`` use this one.

A PROMPT OF AT LEAST 2,048 TOKENS IS CP4's (it used to be 2,049: ``min_prompt`` added one so a prompt AT
``TMAX`` stayed ordinary; a round at start 0 costs ~0.34 s for 2048 tokens against the ordinary path's ~1.0 s,
so the boundary moved to include 2,048). A prompt shorter than it takes the ordinary path. At 2,048 the round
is ``tp = 512`` (``TP_SMALL``), so the prompt fills the round exactly: no padding.

WHY 2,048 (IT WAS 8,192). The old value was derived from a 1.63 s round against ~400 us/token ordinary,
i.e. a crossover near 9,000-10,000 tokens. BOTH SIDES MOVED: a round is now 0.82-0.96 s (batches 1 and 2 of
the round pipeline: no dead window attention, coalesced window copies, no head or sampler on an unsampled
round, asynchronous table uploads, one geometry-independent op list), which is ~210 us/token, while the
ordinary path measured 408 us/token at 4 K and 526 at 8 K on four cards. The crossover is therefore near
2,048-2,560 tokens, and 2,048 is ``TMAX``: the ordinary path's own widest bucket.

ROUTING IS PER ROW ON THE ROW'S END, and a row is ``4 * Tp`` = 4,096 tokens wide, so this threshold decides
which CHUNKS of a longer prompt are rounds. A 20,480-token prompt splits ``[4096 x 5]``
(``crates/resin-core/tests/cp4_chunking.rs``): the chunker merges a ragged tail into the row that can carry
it, so every row is a full round and there is no tail row. At 8,192 the first two chunks were ordinary and
those two cost 3.83 s of a measured 8.13 s prompt; at 2,048 all five are rounds. A prompt whose remainder is
below ``CP4_MIN_ROUND_TOKENS`` (2,560) still ends in one ordinary row (14,336 -> ``[4096 x 3, 2048]``, whose
2,048-token last row is an allowed tail).

THE SAWTOOTH IS MOSTLY GONE, what is left is one partial row: a round is always ``4 * Tp`` tokens and a row
that does not fill one pays for the padding, and the chunker does NOT split a prompt evenly -- a 14,336-token
prompt is ``[4096, 4096, 4096, 2048]``, 16,384 round-token slots for 14,336 real tokens (14.3 % overhead, and
the 2,048 row is ordinary, so CP4 pads nothing there). Before the merge the same prompt was
``[4096, 4096, 4096, 1792, 256]`` (42.9 %). Making the planner prefer even rows across the rounds a prompt
needs is still a lever for a prompt that does not divide the round.
"""

CP4_MIN_ROUND_TOKENS = 2048
"""The POLICY floor on a ROUND's row: a row shorter than this is an ALLOWED TAIL, served by the ordinary path.

``MIN_ROUND_TOKENS`` (176) is the geometric floor and stays; this is the other question -- which
implementation is FASTER for a short row. A padded round is a full ``4 * Tp``-token round in SHAPE, so it
costs ~0.82-0.96 s whatever its real length, while the ordinary path costs ~0.45 ms a token of row work. The
measured case is the prefix-cache tail: ``replay_suffix_tokens = 256`` leaves every aligned split with a
256-token last row, which as a padded round cost **1.607 s** (submit 839 ms + sample 667 ms -- the tail is
the prompt's END, so it is the row that samples) for 1.25 % of a 20k prompt's tokens. As an ordinary row that
step costs **1.088 s** of wall, not 0.15 s: the ordinary path carries its own ~0.9 s of fixed step cost, so
the tail floor saves ~0.5 s a request and not the ~1.4 s a per-token estimate suggested.

WHY 2,048 (IT WAS 2,560): a 2048-token prompt served as ONE round at start 0 costs ~0.34 s against the
ordinary path's ~1.0 s for the same prompt, and the 2048-token tail row of a longer prompt (14,336 ->
[4096 x 3, 2048]) is a ``tp = 512`` round at depth (unpadded since ``TP_SMALL``: 2,048 tokens is exactly its
round) against the ordinary 2048 row (~1.0 s). The 256-token prefix-cache tail of a long prompt is still far
below the floor and stays an ordinary row.

Applied in ``plan_route`` (a row's route), NOT in ``plan_round``: ``plan_round`` is the geometric question
"can this row be a round at all", and a padded 256-token round is perfectly expressible -- it is simply not
worth running. NOTE the floor is now the cost of a 2,048-token round (~0.4-0.5 s) and not of a 4,096-token
one: whether a row between 176 and 2,048 tokens should take a PADDED ``tp = 512`` round rather than the
ordinary path is a policy question this constant answers with "no" until it is measured.
"""

BF16_NEG_INF = 0xFF80
BF16_ZERO = 0x0000


class Cp4GeometryError(ValueError):
    """a CP4 round the design cannot express (never a silent fallback)"""


# ------------------------------------------------------------------ the round
@dataclass(frozen=True, slots=True)
class Owner:
    """The rank that owns the round's last real token: where the logits and the DSpark targets come from."""

    rank: int
    local: int
    """index of that token inside its rank's ``tp`` tokens"""
    slice: int
    """the local slice it is in"""
    slice_real: int
    """real rows of that slice"""


@dataclass(frozen=True, slots=True)
class Round:
    """One CP4 round: ``4 * tp`` global tokens from ``start_pos``, of which ``n_real`` are real."""

    tp: int
    start_pos: int
    n_real: int
    ranks: int = RANKS

    def __post_init__(self) -> None:
        if self.tp not in TP_CHOICES:
            raise Cp4GeometryError(f"CP4 tp={self.tp} is not one of {TP_CHOICES}")
        if self.tp % R:
            raise Cp4GeometryError(f"CP4 tp={self.tp} is not a whole number of {R}-token slices")
        if self.start_pos < 0 or self.start_pos % 2:
            raise Cp4GeometryError(
                f"CP4 round at start_pos={self.start_pos}: the compressor groups are pairs, so a round "
                "starts on an even position"
            )
        if not 0 < self.n_real <= self.round_tokens:
            raise Cp4GeometryError(
                f"CP4 round of {self.n_real} real tokens does not fit {self.round_tokens}"
            )
        if self.is_padded and self.n_real < MIN_ROUND_TOKENS:
            raise Cp4GeometryError(
                f"CP4 padded round of {self.n_real} real tokens is shorter than the {MIN_ROUND_TOKENS}-row "
                "window ring"
            )

    # ---- shape
    @property
    def n_slices(self) -> int:
        return self.tp // R

    @property
    def last_slice(self) -> int:
        return self.n_slices - 1

    @property
    def round_tokens(self) -> int:
        return self.ranks * self.tp

    @property
    def real_end(self) -> int:
        return self.start_pos + self.n_real

    @property
    def is_padded(self) -> bool:
        return self.n_real < self.round_tokens

    @property
    def owner(self) -> Owner:
        if self.is_padded:
            last = self.n_real - 1
            rank, local = divmod(last, self.tp)
            return Owner(rank, local, local // R, local % R + 1)
        return Owner(self.ranks - 1, self.tp - 1, self.last_slice, R)

    @property
    def tail_spans_slices(self) -> bool:
        """Whether the round's last page needs positions from the slice BEFORE the owner's -- never.

        It was ``owner.slice_real < WIN_RING`` (176 rows, the reference's ring depth), which can be true, and
        the code behind it (``tail_pad_copies``, ``win_pad_tail``, a program ``pad`` section) then looked like a
        live path with a missing section. The real predicate is ``n > owner.slice_real``, and it is CONSTANT
        FALSE: ``n = (real_end - 1) % WINDOW + 1`` and ``slice_real = (n_real - 1) % R + 1`` share the residue
        ``(n_real - 1) % WINDOW`` because ``R`` is a multiple of ``WINDOW`` and a round starts on a multiple of
        256, so ``slice_real >= n`` always. The reference reaches the same place by refusal
        (``dsv41_cp4_prefill.cpp:2640`` throws when a padded round's owner has fewer than 176 rows). A test
        holds this over every admitted geometry; the pad path is fenced rather than wired, because wiring it
        would write ``need + real = 176`` rows into a 128-row page.
        """
        return self.is_padded and (self.real_end - 1) % WINDOW + 1 > self.owner.slice_real

    @property
    def publishable(self) -> bool:
        """Whether the round's window tail can be published: its page's every column must be in the seam's
        gathered block, which holds the whole window staging (``SEAM_PAGES = 4``). That is every round -- the
        owner's slice always holds at least the tail's ``n`` real rows, because a position's offset inside a
        512-row slice is never less than its offset inside a 128-position page -- so this is an invariant a
        test holds over the admitted geometries, not a selection rule.
        """
        real = self.owner.slice_real
        if real <= 0:
            return True
        n = (self.real_end - 1) % WINDOW + 1
        return real - min(n, real) >= R - SEAM_PAGES * WINDOW

    # ---- per rank
    def my_start(self, rank: int) -> int:
        return self.start_pos + rank * self.tp

    def span(self, rank: int) -> tuple[int, int]:
        """the global token range ``[a, b)`` this rank owns"""
        a = rank * self.tp
        return a, a + self.tp

    def slice_span(self, rank: int, sl: int) -> tuple[int, int, int]:
        """``(global first index, global end index, global real end)`` of local slice ``sl``"""
        a = rank * self.tp + sl * R
        return a, a + R, min(a + R, self.n_real)

    def slice_real(self, rank: int, sl: int) -> int:
        a, b, real = self.slice_span(rank, sl)
        return max(0, real - a)

    def position(self, rank: int, sl: int, row: int) -> int:
        """the absolute position of a row of a local slice"""
        return self.my_start(rank) + sl * R + row

    def real_positions(self, rank: int) -> int:
        a, b = self.span(rank)
        return max(0, min(b, self.n_real) - a)

    def ring_tail_end(self, rank: int) -> int:
        """the last slice that has real rows on ``rank`` (the window tail is computed there)"""
        if not self.is_padded or rank < self.owner.rank:
            return self.last_slice
        if rank > self.owner.rank:
            return -1
        return self.owner.slice


def plan_round(tp: int, start_pos: int, prompt_tokens: int, ranks: int = RANKS) -> Round | None:
    """The round of ``prompt_tokens`` left at ``start_pos``, or None when this row cannot be a round.

    ``prompt_tokens`` is the row's end, not the prompt's: the runner asks per Engine row, and a row of a
    prompt is a round whenever it is at least the window ring long. A round is always a whole
    ``4 * tp`` global token range: the ranks' collective shapes are fixed, so a shorter row is *padded* and
    only its real rows produce state. A tail shorter than the window ring cannot be padded (the round-ending
    ring would reach before the round), so it goes back to the ordinary full-layer path -- which is also what
    serves a prompt shorter than one round, decided per prompt by ``selected``.

    ``MIN_ROUND_TOKENS`` is the REFERENCE's refusal rule applied at Wright's geometry, and it is more
    permissive there: the reference also refuses a padded round whose owner's slice holds fewer than its
    176-row ring (``dsv41_cp4_prefill.cpp:2640``), which at tp=1024 is 525 of the 3920 admitted real lengths
    per tp (those with ``(n_real - 1) % tp + 1 < 176``). Wright serves all of them: its publication reads the
    tail's page out of the gathered block and needs no ring, so the refusal would only lose rounds. A planner
    never produces one (a prefix-cache tail is a multiple of 256), so this is reachable only from a
    non-aligned split.
    """
    remaining = prompt_tokens - start_pos
    if remaining < MIN_ROUND_TOKENS:
        return None
    return Round(tp, start_pos, min(remaining, ranks * tp), ranks)


# ------------------------------------------------------------------ the window seam
@dataclass(frozen=True, slots=True)
class IndexCopy:
    """A gather/scatter of rows: ``count`` entries, ``src[k] -> dst[k]``, -1 meaning "no row".

    ``base`` names the buffer the ``src`` row numbers index, because the three window copies read three
    different places and only one of them is the linear staging:

    - ``win_lin``  -- the linear staging itself (a later slice shifts the previous local slice's last page);
    - ``win_src``  -- the window gather's receive block (rank ``r > 0``'s slice 0 takes its predecessor's
      page out of it);
    - ``win_arena`` -- the ARENA's per-layer window page (rank 0's slice 0 takes the previous round's 128
      positions out of the ring the round publishes). Its first row is decided by the Engine's block table
      at run time, so the row numbers are page-relative and the executor adds the page's base row.
    """

    src: tuple[int, ...]
    dst: tuple[int, ...]
    base: str = "win_lin"

    @property
    def count(self) -> int:
        return sum(1 for s in self.src if s >= 0)

    def contiguous_rows(self) -> tuple[int, int, int] | None:
        """``(src0, dst0, rows)`` when every entry is a real row and BOTH sides are one contiguous run, so the
        copy is ONE descriptor (``[src0]``, ``[rows * KV_ROW_BYTES]``, ``[dst0]``) instead of one a row.

        Every window copy is contiguous -- ``window_prior`` moves the arena page's tail (n latents and the
        page's scale row) into the staging's page 0 at the same row numbers, ``window_prev``/``window_shift``
        move a whole 129-row page to page 0 -- so the per-row form emitted 129 single-row 512-byte descriptors
        per slice (10,320 a round). Returns None for a copy with a ``-1`` entry or a non-contiguous side; the
        caller then falls back to the per-row descriptors.
        """
        if not self.src or len(self.src) != len(self.dst):
            return None
        if any(s < 0 or d < 0 for s, d in zip(self.src, self.dst, strict=True)):
            return None
        if any(b != a + 1 for a, b in zip(self.src, self.src[1:], strict=False)):
            return None
        if any(b != a + 1 for a, b in zip(self.dst, self.dst[1:], strict=False)):
            return None
        return self.src[0], self.dst[0], len(self.src)


def stage_scale_row(page: int) -> int:
    """The staging row holding ``page``'s 128 token scales: a page is 129 rows, the last one its scales."""
    return page * 129 + 128


def window_prior(start_pos: int) -> IndexCopy:
    """Rank 0's slice 0 from the previous round: the last ``min(start_pos, 128)`` positions out of the
    per-layer **arena** window page that holds them, placed at the top of the linear window.

    The source is the 129-row arena page ``window_ring_store``/``publish_rows`` writes (128 fp8 latent rows
    and their f32 scale row), addressed RELATIVE to that page's first row -- which the Engine's block table
    decides at run time, exactly as ``publish_rows``' ``arena_row`` does, so ``base`` is ``win_arena`` and the
    executor adds the base row (``Cp4.win_prior_row``).

    The scale row travels with the latents: the window gather reads every key's scale from ``lat0 + 128``
    (``ds_gather_win_blk.c``), so a copy of the 128 latent rows alone left staging page 0's scale row holding
    whatever the previous layer left there -- and ``kmin`` is 0 for every continuation round
    (``start_pos >= 128``), so nothing masked the page.

    This used to read the per-layer ring as ``position % 176`` out of the *linear staging*, which is a
    different buffer: the staging holds the current layer's slices, not the previous round's tail.
    """
    n = min(start_pos, WINDOW)
    if n == 0:
        return IndexCopy((), (), base="win_arena")  # nothing before position 0: no copy, not even scales
    src = [WINDOW - n + k for k in range(n)]
    dst = [stage_row(WINDOW - n + k) for k in range(n)]
    src.append(WINDOW)  # the page's scale row (its 129th row)
    dst.append(stage_scale_row(0))  # staging page 0's scale row
    return IndexCopy(tuple(src), tuple(dst), base="win_arena")


def window_prev() -> IndexCopy:
    """Rank ``r > 0``'s slice 0: rank ``r-1``'s **last page** out of the gathered block, into the linear
    window's first page. A page is 129 rows (128 keys and their scale row), so the copy is whole pages and
    the staging stays contiguous.

    The block's last page is the slice's columns 384..511, which are rank ``r-1``'s last 128 positions (its
    range is full: a rank before the round's owner holds ``tp`` real rows), i.e. exactly the 128 positions
    before this rank's slice 0.
    """
    return IndexCopy(
        tuple(range((SEAM_PAGES - 1) * 129, SEAM_PAGES * 129)), tuple(range(129)), base="win_src"
    )


def window_shift() -> IndexCopy:
    """Slice ``sl > 0``: the previous local slice's last page, which the linear window already holds at page
    4, shifted into page 0.

    The staging's page ``p`` holds local rows ``128 (p - 1) .. 128 p - 1`` of the slice (page 0 is the 128
    positions before it), so the slice's LAST page -- local rows 384..511 -- is page 4. Page 3 holds rows
    256..383, which is 128 positions early: the seam handed the slice's first column the keys from the wrong
    place, and every column after it inherited the shift.
    """
    return IndexCopy(tuple(range(4 * 129, 5 * 129)), tuple(range(129)))


def window_ring_store(real_end: int) -> IndexCopy:
    """The round-ending window tail, published by every rank: the owner's last 128 real positions — one whole
    arena page — into the per-layer window page for ``[real_end - 128, real_end)``. Wright's arena page is
    128 rows plus its scale row, and its window is 128 positions, so the published page is exactly the
    suffix a decode step or a later round reads."""
    return IndexCopy(tuple(range(129)), tuple(range(129)))


def window_tail_rows(rnd: Round) -> tuple[int, int]:
    """``(slice, real rows)`` of the rows the round publishes to the ring: the owner's last slice when the
    tail is whole, else the owner's slice plus what it borrows from the slice before it."""
    return rnd.owner.slice, rnd.owner.slice_real


@dataclass(frozen=True, slots=True)
class WindowSeam:
    """The 176-row window gather of one layer: what this rank sends, what it reads, and the pre-slice copy
    every slice makes before attention."""

    send_rows: int
    """rows this rank sends to the gather (the last two pages of its linear window)"""
    recv_slot: int
    """the gather slot this rank reads back (its predecessor's block)"""
    ring_slot: int
    """the gather slot whose last page the round publishes to every rank's window page"""
    copies: tuple[IndexCopy | None, ...]
    """per local slice: the copy into the linear window's bottom 128 rows, or None when the slice needs
    none (only rank 0's slice 0 of a round at position 0)"""


def window_seam(rnd: Round, rank: int, ring: int = WIN_RING) -> WindowSeam:
    """The window seam of ``rank`` for this round."""
    copies: list[IndexCopy | None] = []
    for sl in range(rnd.n_slices):
        if sl > 0:
            copies.append(window_shift())
        elif rank > 0:
            copies.append(window_prev())
        elif rnd.start_pos > 0:
            copies.append(window_prior(rnd.start_pos))
        else:
            copies.append(None)
    owner = rnd.owner
    return WindowSeam(
        send_rows=SEAM_ROWS,
        recv_slot=max(0, rank - 1),
        ring_slot=owner.rank,
        copies=tuple(copies),
    )


def stage_rows(rnd: Round, rank: int, sl: int) -> list[int]:
    """The window store's ``rows`` table for one slice of the **linear staging** buffer: ``8 * R`` i32, the
    store's own lanes (``mla_store_p2.c``).

    A store row's lanes are: ``0`` the latent's row, ``3`` the row its scales live in, ``4`` that row's byte
    offset (four bytes a token), ``1``/``2`` the rope and index-key units (``-1``: this model's window row is
    one 512-byte latent and its rotation is baked into it), the rest ``-1``. The staging is five pages of 128
    tokens, each page 128 latent rows and one scale row, so local row ``r`` of a slice sits at page
    ``1 + r // 128`` (page 0 holds the 128 positions before the slice) and row ``r % 128`` of it. A padded row
    is ``-1`` in every lane, which the store skips.
    """
    out = [-1] * (8 * R)
    for r in range(R):
        if rank * rnd.tp + sl * R + r >= rnd.n_real:
            continue
        page, within = divmod(WINDOW + r, 128)
        base = 8 * r
        out[base + 0] = page * 129 + within
        out[base + 3] = page * 129 + 128
        out[base + 4] = within
    return out


def publish_rows(rnd: Round, arena_row: int, page: int = 0) -> list[int]:
    """The window store's ``rows`` table for the round-ending **publication** into the arena: the positions of
    the round's last arena page that are real, written into that page.

    ``arena_row`` is that page's first row, which the engine's block table decides at run time, so the host
    supplies it per round (exactly as the ordinary prefill's ``rows`` table comes from the arena); everything
    else here is static. The store's lanes are the staging's, but the scale row is the page's own last row.
    """
    # the round's last page: the arena page holds 128 positions, of which the tail's are the real ones. A
    # store entry IS a column of the slice, so the table has one entry a column (`8 * R`) and the owner's rows
    # are its FIRST columns -- the owner holds the round's last tokens.
    n = (rnd.real_end - 1) % WINDOW + 1
    out = [-1] * (8 * R)
    for k in range(n):
        base = 8 * k
        out[base + 0] = arena_row + k
        out[base + 3] = arena_row + WINDOW
        out[base + 4] = k
    return out


def publish_copies(rnd: Round) -> list[tuple[str, int, int, int]]:
    """The round-ending window publication, in BYTES: ``(source, source byte, page byte, nbytes)``, both
    offsets RELATIVE to their register bases: ``src`` is relative to ``win_src + owner_rank * SEAM_ROWS``
    rows, ``dst`` relative to ``arena + layer_rows[layer]`` rows (the caller adds those as `Scaled` operands
    with the round's registers, so the program is built once per geometry).

    The page holds the 128 positions starting at ``page = (real_end - 1) // WINDOW * WINDOW``, and a position's
    row in it is ``position % 128`` -- the reader's own arithmetic (``ds_gather_win_blk.c``:
    ``lat0 + (pos & 127)``) and the ordinary writer's (``ds41/mod.rs:743-746``:
    ``win[c] + pos % page + offset``). So the round's tail of ``n = (real_end - 1) % WINDOW + 1`` positions
    starts at the page's FIRST row and occupies rows ``0 .. n-1``.

    Three places it is easy to be wrong, and this function is the one place that is right:

    - the gathered block is a copy of the STAGING's pages, and every staging page inserts a 129th scale row. A
      column ``c`` of the slice is block row ``(WINDOW + c) // WINDOW * 129 + (WINDOW + c) % WINDOW`` MINUS the
      block's first page, so a contiguous copy that crosses a page boundary copies a SCALE row in as a key and
      shifts every row after it. The tail is therefore split into runs, one a page;
    - the tail is LEFT-aligned in the page, not right-aligned; the two coincide only when ``n == 128``;
    - the block must hold the tail's every column. It does: ``SEAM_PAGES = 4`` sends the whole staging, so the
      block's first column is 0 and any round's tail is in it (the old two-page block refused every tail that
      started before column 256, which is half the padded rounds). The guard below states that invariant.
    """
    owner = rnd.owner
    real = owner.slice_real
    if real <= 0:
        return []
    n = (rnd.real_end - 1) % WINDOW + 1
    owner_rows = min(n, real)
    first = real - owner_rows  # the owner's first column in the tail
    block_first = R - SEAM_PAGES * WINDOW  # the first column the gathered block holds
    if first < block_first:  # unreachable at SEAM_PAGES = 4; the guard is the invariant, not a case
        raise Cp4GeometryError(
            f"the round's tail starts at the owner's column {first}, and the seam's gathered block holds "
            f"columns {block_first} .. {R - 1}: SEAM_PAGES is too small for the publication"
        )
    out: list[tuple[str, int, int, int]] = []
    done = 0
    while done < owner_rows:
        page, within = divmod(WINDOW + first + done, WINDOW)
        run = min(WINDOW - within, owner_rows - done)
        block = (page - (WIN_STAGE_PAGES - SEAM_PAGES)) * (WINDOW + 1)
        out.append(
            (
                "src",
                (block + within) * KV_ROW_BYTES,
                done * KV_ROW_BYTES,
                run * KV_ROW_BYTES,
            )
        )
        # the scales: the run's page's own scale row (the block's 129th row of that page), 4 bytes a position
        out.append(
            (
                "src",
                (block + WINDOW) * KV_ROW_BYTES + 4 * within,
                WINDOW * KV_ROW_BYTES + 4 * done,
                run * 4,
            )
        )
        done += run
    return out


def window_page_copies(rnd: Round, rank: int, sl: int) -> list[tuple[int, int, int, int]]:
    """The slice's OWN full window pages before the round's final page: ``(src, reg, dst, nbytes)``.

    ``win_lin`` is ONE five-page staging buffer reused by every slice on the rank, so by ``combine``
    (``rnd.last_slice``) only the LAST slice's keys are still in it -- an earlier slice's keys were
    overwritten by the next slice's store. Each slice's full pages must therefore be copied to the
    arena right after THAT slice's attention, while ``win_lin`` still holds its keys.

    Only FULL 128-row pages strictly before the round's final page are emitted here; the final page
    (full or partial) is published by ``publish_copies`` from the seam's gathered block (``win_src``).
    Every page starts at ``start_pos + rank*tp + sl*R + j*WINDOW``, a multiple of ``WINDOW`` because
    ``start_pos`` is a multiple of 256 (``comp_seam``) and ``tp`` and ``R`` are multiples of ``WINDOW``.

    The source is staging page ``1 + j`` (page 0 holds the seam's prior window). The destination is
    ``dst`` bytes past ``layer_rows[layer]`` in the arena block held by register ``reg``; the runner
    binds ``reg = R_WIN_BASE + sl * (R // WINDOW) + j`` to that page's block base row.
    """
    real = rnd.slice_real(rank, sl)
    if real <= 0:
        return []
    if (rank, sl) == (rnd.owner.rank, rnd.owner.slice):
        pages = (real - 1) // WINDOW
    else:
        pages = real // WINDOW
    per_slice = R // WINDOW
    out: list[tuple[int, int, int, int]] = []
    for j in range(pages):
        src = (1 + j) * (WINDOW + 1) * KV_ROW_BYTES
        reg = R_WIN_BASE + sl * per_slice + j
        out.append((src, reg, 0, (WINDOW + 1) * KV_ROW_BYTES))
    return out


def comp_history_copies(rnd: Round, geo, block_row, pool_bytes: int) -> list[tuple[int, int, int]]:
    """The round's compressed-history publication: ``(src byte offset in the pool, dst arena row, rows)``.

    The round's compressed entries live only in the private replicated ``comp_pool`` (the attention's
    ``cmp_arena``), while an ordinary tail row, ANY decode after the round (the needle query) and a prefix-cache
    hit read the ARENA's HISTORY blocks -- which the round never wrote. The reference has no such gap: its CP4
    gather writes ``comp_kv_slot_addr(pool, slot) + (start_pos/ratio)*KV_DIM*2`` and decode reads the same
    address (``dsv41_cp4_prefill.cpp:3092-3097``, ``dsv41_engine.cpp:7377, :7815``).

    A SCATTER, not a re-pointed gather: the arena interleaves all four owners inside each 256-token HISTORY
    block, and at ratio 2 an owner has one page pair a HISTORY block, so a rank's pages belong to different
    arena blocks and no contiguous gather can land there. ``block_row(block)`` gives a HISTORY block's first
    arena row (the plan's history group); a page lands at
    ``block_row(p * ratio * WINDOW // HISTORY_TOKENS) + owner_offset(o) + PAIR_ROWS * (p % owner_pages(o))``.

    The page count is the WHOLE round's, not this rank's quarter: the pool is replicated (the seam's all-gather
    put every rank's pages in it), and every rank's arena must hold all the entries a decode will read.

    A PADDED round publishes only the pages its REAL entries fill, not the whole ``4 * Tp`` round's. The
    compressor's staging past the real entries is padding (its store rows are ``-1``, so ``ds_cpool`` never
    wrote them) and the plan's HISTORY table has one block a 256 real tokens: publishing
    ``round_tokens // ratio // WINDOW`` pages scatters pages the plan has no block for -- a destination outside
    the row's table, which the binding refuses by name. An entry holds ``ratio`` tokens and only whole groups
    exist, so ``n_real // ratio`` entries do, and ``ceil(entries / WINDOW)`` pages hold them.
    """
    out: list[tuple[int, int, int]] = []
    for slot, owner in enumerate(geo.owners):
        ratio = geo.ratios[geo.owners.index(owner)]
        pages = -(-(rnd.n_real // ratio) // WINDOW)
        first = rnd.start_pos // ratio // WINDOW
        per_block = geo.owner_pages(owner)
        for k in range(pages):
            p = first + k
            dst = (
                int(block_row(p * ratio * WINDOW // HISTORY_TOKENS))
                + geo.owner_offset(owner)
                + PAIR_ROWS * (p % per_block)
            )
            out.append((slot * pool_bytes + p * PAIR_ROWS * KV_ROW_BYTES, dst, PAIR_ROWS))
    return out


def pool_seed_copies(rnd: Round, geo, block_row, pool_bytes: int) -> list[tuple[int, int, int]]:
    """The RESTORED PREFIX's compressed pages, arena -> pool: ``(src arena row, dst pool byte, rows)``.

    THE ROUND'S COMPRESSED ATTENTION AND ITS INDEX SELECTION READ ``comp_pool`` AT ABSOLUTE PAGE ROWS
    (``comp_tables``'s ``cmp_blocks`` ramp ``i * PAIR_ROWS``), and the round's own compression writes its pages
    there at the absolute page ``p = start_pos / ratio / WINDOW + k``. Within one request the pool therefore
    accumulates round by round and a from-scratch prefill is right.

    A ROUND THAT STARTS AT A RESTORED PREFIX HAS NONE OF THE PREFIX'S PAGES THERE. The prefix lives in the
    ARENA's HISTORY blocks -- that is what the prefix cache restored -- so the round's compressed attention and
    its top-512 selection read zeros (fresh boot) or the PREVIOUS REQUEST's compressed KV for the whole prefix.
    The 20k gate cannot see it (its two prompts share the first 20,434 tokens, so the pool's leftovers are the
    same tokens) and the ordinary arm is unaffected (it reads the arena's history blocks).

    This is ``comp_history_copies`` (pool -> arena) REVERSED for the prefix's pages: one descriptor a page an
    owner,
      src = block_row(p * ratio * WINDOW // HISTORY_TOKENS) + owner_offset(owner) + PAIR_ROWS * (p % per_block)
      dst = slot * pool_bytes + p * PAIR_ROWS * KV_ROW_BYTES
    and it is IDEMPOTENT: on a later round of the same request the arena rows it reads are the ones the earlier
    rounds published (``history_copies`` writes exactly those rows), so a caller may emit it on every round
    with ``start_pos > 0``. ``block_row`` is the plan's history-block table (``hist_block_rows``), which raises
    outside the row's own table rather than clamping onto another owner's block.
    """
    out: list[tuple[int, int, int]] = []
    if rnd.start_pos <= 0:
        return out
    for slot, owner in enumerate(geo.owners):
        ratio = geo.ratios[geo.owners.index(owner)]
        first = rnd.start_pos // ratio // WINDOW
        per_block = geo.owner_pages(owner)
        for p in range(first):
            src = (
                int(block_row(p * ratio * WINDOW // HISTORY_TOKENS))
                + geo.owner_offset(owner)
                + PAIR_ROWS * (p % per_block)
            )
            out.append((src, slot * pool_bytes + p * PAIR_ROWS * KV_ROW_BYTES, PAIR_ROWS))
    return out


def pool_verify_spots(rnd: Round, geo, block_row, pool_bytes: int) -> list[tuple[int, int, int, int, int]]:
    """The pool/arena byte spots ``_cp4_pool_verify`` compares: ``(slot, page, pool byte, arena byte, rows)``.

    The first, middle and last prefix page of EVERY owner -- so a wrong owner stride, a wrong owner offset and
    a wrong history block row each show up as differing bytes.  ``pool_verify_spots`` is
    ``pool_seed_copies``' own arithmetic read the other way round: the pool offset is the seed's destination and
    the arena offset is the seed's source, so a seed that lands anywhere else fails here by construction.
    """
    out: list[tuple[int, int, int, int, int]] = []
    if rnd.start_pos <= 0:
        return out
    for slot, owner in enumerate(geo.owners):
        ratio = geo.ratios[geo.owners.index(owner)]
        first = rnd.start_pos // ratio // WINDOW
        per_block = geo.owner_pages(owner)
        for p in sorted({0, first // 2, first - 1}):
            if not 0 <= p < first:
                continue
            src = (
                int(block_row(p * ratio * WINDOW // HISTORY_TOKENS))
                + geo.owner_offset(owner)
                + PAIR_ROWS * (p % per_block)
            )
            out.append(
                (
                    slot,
                    p,
                    slot * pool_bytes + p * PAIR_ROWS * KV_ROW_BYTES,
                    src * KV_ROW_BYTES,
                    PAIR_ROWS,
                )
            )
    return out


def _unused_page_runs(first: int, count: int, arena_row: int, dst_row: int) -> list[tuple[str, int, int, int]]:
    """The staging -> page copies for columns ``first .. first+count-1``, split at staging page boundaries.

    A run inside one staging page is contiguous in both the staging's latent rows and its scale row, so a run
    is two copies (the latents and their scales) and a 128-column tail is at most two runs.
    """
    out: list[tuple[str, int, int, int]] = []
    done = 0
    while done < count:
        c = first + done
        off = WINDOW + c
        page, within = divmod(off, WINDOW)
        run = min(WINDOW - within, count - done)
        out.append(
            (
                "lin",
                (page * (WINDOW + 1) + within) * KV_ROW_BYTES,
                (arena_row + dst_row + done) * KV_ROW_BYTES,
                run * KV_ROW_BYTES,
            )
        )
        out.append(
            (
                "lin",
                (page * (WINDOW + 1) + WINDOW) * KV_ROW_BYTES + 4 * within,
                (arena_row + WINDOW) * KV_ROW_BYTES + 4 * (dst_row + done),
                run * 4,
            )
        )
        done += run
    return out


PAD_ROW = -1
"""the pad buffer's first row, as the older row-based callers named it"""
PAD_SCALE_ROW = WINDOW
"""the pad's scale row: its latent rows 0 .. WINDOW-1, then their scales"""


def tail_pad_copies(rnd: Round, sl: int, real: int) -> list[tuple[int, int, int, int]]:
    """The slice before the owner's contribution to the round's last page: ``(src byte, pad byte, nbytes)``.

    ``real`` is that slice's real rows. Its LAST ``need = n - slice_real`` rows are the positions just before
    the owner's slice, and they must be saved into the pad while they are still in the staging -- the owner's
    own store overwrites them. Empty unless this slice is the one before a cross-slice owner.
    """
    if not rnd.tail_spans_slices or sl != rnd.owner.slice - 1:
        return []
    n = (rnd.real_end - 1) % WINDOW + 1
    need = max(0, n - rnd.owner.slice_real)
    if need <= 0:
        return []
    if need > real:
        raise Cp4GeometryError(
            f"the slice before the owner holds {real} real rows, {need} are needed for the page"
        )
    out: list[tuple[int, int, int, int]] = []
    done = 0
    first = real - need
    while done < need:
        c = first + done
        off = WINDOW + c
        page, within = divmod(off, WINDOW)
        run = min(WINDOW - within, need - done)
        out.append(
            (
                (page * (WINDOW + 1) + within) * KV_ROW_BYTES,
                done * KV_ROW_BYTES,
                run * KV_ROW_BYTES,
            )
        )
        out.append(
            (
                (page * (WINDOW + 1) + WINDOW) * KV_ROW_BYTES + 4 * within,
                PAD_SCALE_ROW * KV_ROW_BYTES + 4 * done,
                run * 4,
            )
        )
        done += run
    return out


def win_slots(rnd: Round, rank: int, heads: int = 64) -> list[int]:
    """The linear staging's slot tables, flat: ``n_slices * 64`` i32, one (8 fields, 8 slots) table a slice.

    A slot record is ``[group, qcol0, qpos0, key0, klen, 0, kmin, W]`` (``attn_slot_p.c``), and the frame is
    the STAGING's: key ``i`` of the linear window is position ``i`` (page 0 holds the 128 positions before the
    slice), so the slot's first column -- a token, its 64 heads packed in ``M`` -- sits at position
    ``WINDOW + 64 * slot``. A column then sees ``[pos - WINDOW + 1, pos]``: its own position and the 127
    before it, which is the model's sliding window. ``klen`` is ``WINDOW`` plus the slice's REAL rows, so keys
    past the round's real tokens are stale and read as zeros, and ``kmin`` is ``WINDOW - slice_start`` at the
    prompt's first slice, where the positions before 0 do not exist (their page was never stored).
    """
    out: list[int] = []
    for sl in range(rnd.n_slices):
        slice_start = rnd.my_start(rank) + sl * R
        real = min(max(0, rnd.n_real - (rank * rnd.tp + sl * R)), R)
        table = [[0] * 8 for _ in range(8)]  # [field][slot]
        for slot in range(WIN_STAGE_SLOTS):
            table[0][slot] = 0
            # field 1 is the slot's FIRST OUTPUT COLUMN, and the output is (head_dim, heads * T): a slot's
            # columns are heads * its query columns, so slot s starts at s * heads * WIN_SLOT_COLS. Leaving it
            # 0 made every slot claim the first block and the out kernel zero the other seven eighths.
            table[1][slot] = slot * heads * WIN_SLOT_COLS
            table[2][slot] = WINDOW + slot * WIN_SLOT_COLS
            table[3][slot] = 0
            table[4][slot] = WINDOW + real
            table[5][slot] = 0
            table[6][slot] = max(0, WINDOW - slice_start)
            table[7][slot] = WINDOW
        # SLOT-major: the runtime's dim0 (the field) is the contiguous one, so the flat index of (field f,
        # slot s) is s * 8 + f. Field-major read every field one slot off -- klen came out 0 and the softmax
        # saw no visible keys at all.
        out.extend(table[f][slot] for slot in range(WIN_STAGE_SLOTS) for f in range(8))
    return out


def moe_ag_plan(tp: int, hidden: int, ranks: int) -> tuple[int, list[int], list[int]]:
    """The packed global-MoE all-gather's layout: ``(payload bytes a rank, the four table sizes, their
    offsets inside the payload)``.

    The four tables one layer gathers are the token quantization ``cp4_xq`` (fp8, ``tp * hidden`` bytes), its
    scales ``cp4_xs`` (f32, ``4 * tp``) and the two route tables ``cp4_ids`` / ``cp4_wts`` (i32, ``64 * tp``
    each: 64 lanes a column, not ``top`` -- the router writes its K routes into the first lanes). Packed in
    that order into one payload, gathered once (rank-major: rank r's payload at ``r * payload``) and unpacked
    into the four buffers at ``r * size`` -- which is exactly where ``hcclAllGather`` put rank r's block of
    each table when they were four gathers, so the routed launch reads byte-identical inputs.

    Every offset and size is a multiple of 256 bytes (tp is a multiple of 128 and hidden a multiple of 256),
    which the batched D2D copy requires."""
    sizes = [tp * hidden, 4 * tp, 4 * 64 * tp, 4 * 64 * tp]
    offsets = [0, sizes[0], sizes[0] + sizes[1], sizes[0] + sizes[1] + sizes[2]]
    return sum(sizes), sizes, offsets


def MOE_AG_PACK_BYTES(tp: int, hidden: int, ranks: int = RANKS) -> int:
    """One rank's packed MoE all-gather payload, in bytes (see ``moe_ag_plan``)."""
    return moe_ag_plan(tp, hidden, ranks)[0]


def stream_tables(rnd: Round, rank: int, pages: int) -> dict[str, list[int]]:
    """The bounded attention stream's per-slice window tables (``attention_out_tile_graph``): one GLOBAL
    positional page table ``win_pages`` (``pages`` i32 a slice) and one per-column ``wslots`` (8, R) i32.

    ``win_pages[pos >> 7]`` is the first latent row of the page holding the ABSOLUTE position ``pos``
    (``-1`` = zeros) -- ``rg_ds_gather_win_blk_f32``'s contract. For a round the window is the linear staging:
    ``WIN_STAGE_PAGES`` pages of 129 rows, page ``q`` at row ``129 q``, holding absolute positions
    ``[slice_start - WINDOW + 128 q, +127]``, i.e. absolute page ``slice_start // 128 - 1 + q``.

    ``wslots[c * 8 + 4]`` is column ``c``'s visible key count ``klen``: ``slice_start + c + 1`` for a real
    column (the causal window includes its own position) and ``0`` for a padded one -- the ordinary fill's own
    rule (``ds41/mod.rs``: ``pos[c] + 1``; a padded column sees no keys).

    Both are SLICE-major in the flat table, because each slice binds its own band of the round's buffer."""
    out_pages: list[int] = []
    out_slots: list[int] = []
    for sl in range(rnd.n_slices):
        slice_start = rnd.my_start(rank) + sl * R
        real = min(max(0, rnd.n_real - (rank * rnd.tp + sl * R)), R)
        table = [-1] * pages
        page0 = slice_start // WINDOW - 1
        for q in range(WIN_STAGE_PAGES):
            p = page0 + q
            if 0 <= p < pages:
                table[p] = 129 * q
        out_pages.extend(table)
        slots = [0] * (8 * R)
        for c in range(real):
            slots[c * 8 + 4] = slice_start + c + 1
        out_slots.extend(slots)
    return {"win_pages": out_pages, "wslots": out_slots}


def win_lat_pages() -> list[int]:
    """The linear staging's ``lat_pages`` table, flat: ``WIN_STAGE_SLOTS * WIN_STAGE_PAGES`` i32, one
    (page, slot) table for every query slot.

    ``rg_mla_gather_f32`` (``mla_gather.c``) reads ``lat_pages[page, s]`` for slot ``s``'s **local** key page
    ``page = j / (128 / 32)`` and treats the entry as the first latent row of that page in the bound arena
    (``-1`` = zeros). The staging is ``WIN_STAGE_PAGES`` pages of 128 latent rows plus their scale row
    (``stage_rows``), so page ``p`` starts at row ``129 * p`` -- and it is the SAME five pages for every slot,
    because a slot differs only in its query columns (``win_slots``: ``key0 = 0``, ``klen = WINDOW + real``).
    The runtime's dim0 (the page) is the contiguous one, so the flat index of (page ``p``, slot ``s``) is
    ``s * WIN_STAGE_PAGES + p``, which is why the table is written slot-major.

    THIS IS NOT THE TILED STREAM'S ``win_pages``, and the difference is the whole point of this docstring.
    ``win_pages`` is 1-D and GLOBAL (``_stream_window_block``: ``win_pages[pos >> 7]`` = the first latent
    arena row of this layer's 129-row page, ``-1`` = zeros) and it belongs to ``rg_ds_gather_win_blk_f32``,
    which indexes by the ABSOLUTE position's page. A CP4 round never binds it: the round's window is this
    staging and the kernel that reads it indexes by the page of the WINDOW, per slot. The buffer carrying
    this table was named ``win_pages``, and that name alone produced a night of work on a defect that did not
    exist -- three agents and a commit inheriting it from each other.
    """
    return [129 * p for _ in range(WIN_STAGE_SLOTS) for p in range(WIN_STAGE_PAGES)]


def index_tables(
    rnd: Round,
    rank: int,
    *,
    heads: int,
    qb: int,
    pages: int,
    kmax: int,
    pair_rows: int,
    out: dict[str, np.ndarray] | None = None,
    visc_cap: int = 8 * 576,
) -> dict[str, np.ndarray]:
    """The round's own INDEX tables, flat per slice: the four the tiled chain reads by column.

    The ordinary path's ``Ds41Fill`` writes these for a plan row, and the round cannot use them (the step
    tables are ``TMAX`` wide and a round is ``4*Tp``), so a compressed layer selected its keys out of the
    previous ordinary step's tables -- which is why the round agreed with the ordinary arm on the ratio-0
    layers and diverged from the first KV source onward.

    - ``ix_vis{r}`` (R,) -- the compressed entries column ``c`` can see, ``(pos + 1) / ratio`` (the fill's own
      arithmetic: a ratio-r group completes at the odd position, so the count is the position over the ratio).
    - ``blk{r}`` (R, 2) -- per query block: its first position and the entries its last column sees. Everything
      the chain needs per group is derived from this and ``ix_vis`` on the device (``ds_ix_gslot``).
    - ``ix_visb{r}`` (R,) -- the same visibility in 8-entry blocks, rounded up to 64 and capped at ``kmax/8``
      (the prefilter's block count).
    - ``cmp_blocks{r}`` (R, pages) -- each column's HISTORY page rows: the round's compressed pages live
      consecutively in the replicated pool, one ``pair_rows`` block an entry page, so page ``i`` is row
      ``i * pair_rows``; a column sees the pages of the entries below its count and ``-1`` past them.

    ``qb`` is the STEP SHAPE's query block (``Shape.qb``), because ``blk`` is read by ``ds_ix_gslot`` against
    ``Shape.blocks`` blocks of ``qb`` columns; the staging's 64-column window slot is a different number and
    using it here made blocks 1..3 claim the wrong first position and half the visible entries. A slice is
    always at least one query block wide, so the only admitted value is ``QUERY_BLOCK``.

    **THE TABLES ARE BUILT WITH NUMPY AND RETURNED AS int32 ARRAYS, and that is not a micro-optimisation.**
    The scalar form of this function ran 8.26 M Python iterations a round a rank at the serving config
    (`cmp_blocks` is ``R * pages = 512 * 4032`` a slice a ratio, and `pages` is the CAPACITY page count, so it
    is the same at a 2k context and at 500k), and the runner then converted each returned LIST to an int32
    array: measured on the host, 412 ms for the builders and 233 ms for the conversions, i.e. **0.61 s of
    every 1.886 s round, with the device idle** -- and the flat-with-depth round cost the perf table shows is
    exactly that signature. The vectorised builders are 35 ms and return arrays the runner uploads as they
    are. A test pins the vectorised tables against the scalar arithmetic and the build time.
    """
    if qb != min(R, QUERY_BLOCK):
        raise Cp4GeometryError(
            f"a CP4 round's index `blk` table is {min(R, QUERY_BLOCK)} columns a block (the step shape's "
            f"`Shape.qb`, which `ds_ix_gslot` reads it at), not {qb}: a narrower block mislabels every block "
            "after the first with the wrong first position and half the entries its last column can see"
        )
    # `out` (optional): caller-owned buffers to write INTO (the round's pinned upload buffers, so the 33 MiB
    # `cmp_blocks` is built in place and never copied to the pinned set or concatenated -- the per-round
    # allocate + fill + concatenate + pinned-copy was ~30 ms of every round at 20k, `[cp4step]`).
    nsl = rnd.n_slices
    written: dict[str, np.ndarray] = {}

    def _buffer(name: str, shape: tuple[int, ...]) -> np.ndarray:
        """``out[name]`` viewed as int32 ``shape`` (filled here), or a fresh array when no buffer was given."""
        want = int(np.prod(shape))
        if out is not None and name in out:
            buf = out[name]
            return buf[: 4 * want].view(np.int32).reshape(shape)
        return np.empty(shape, np.int32)

    # a column's visible entries are `(pos + 1) // ratio`, and its `cmp_blocks` row is the pool's page ramp
    # `i * pair_rows` for the pages those entries fill and -1 past them -- a per-column prefix of ONE ramp
    ramp = (np.arange(pages, dtype=np.int64) * pair_rows).astype(np.int32)
    columns = np.arange(R, dtype=np.int64)
    for ratio in (1, 2):
        vis_all = _buffer(f"ix_vis{ratio}", (nsl, R))
        blk_all = _buffer(f"blk{ratio}", (nsl, 2 * R))
        visb_all = _buffer(f"ix_visb{ratio}", (nsl, R))
        visc_all = _buffer(f"ix_visc{ratio}", (nsl, R))
        blocks = _buffer(f"cmp_blocks{ratio}", (nsl, R, pages))
        for sl in range(nsl):
            pos0 = rnd.my_start(rank) + sl * R
            real = min(max(0, rnd.n_real - (rank * rnd.tp + sl * R)), R)
            vis = np.where(
                columns < real, (pos0 + columns + 1) // ratio, 0
            ).astype(np.int32)
            vis_all[sl] = vis
            # each query block: its first position and the entries its last column sees
            blk = np.zeros(2 * R, np.int32)
            seen_all = (pos0 + real) // ratio
            for b0 in range(0, real, qb):
                q = pos0 + b0
                seen = min((q + qb) // ratio, seen_all)
                b = b0 // qb
                blk[2 * b] = q
                blk[2 * b + 1] = seen
            blk_all[sl] = blk
            visb_all[sl] = np.minimum(
                ((vis.astype(np.int64) + 7) // 8 + 63) // 64 * 64, kmax // 8
            ).astype(np.int32)
            # the packed-entry count the prefiltered selection scans: 8 a block, clamped to the column's own
            # blocks and capped at 8 * PREFILTER_BLOCKS (the constant this replaced made every short column's
            # threshold fall to the -3e38 padding, so its list was padding positions 0)
            visc_all[sl] = np.minimum(
                ((vis.astype(np.int64) + 7) // 8) * 8, visc_cap
            ).astype(np.int32)
            # the same table, built per run of columns that see the same page count (at most 5 runs a slice)
            # instead of an int64 where() over the whole (R, pages) block: 37 ms -> ~3 ms at 512k, same values
            seen = -(-vis.astype(np.int64) // 128)
            block = blocks[sl]
            block.fill(-1)
            if real > 0:
                bounds = [0, *(np.flatnonzero(seen[1:real] != seen[: real - 1]) + 1).tolist(), real]
                for a, b in zip(bounds, bounds[1:]):
                    n = min(int(seen[a]), pages)
                    if n > 0:
                        block[a:b, :n] = ramp[:n]
        written[f"ix_vis{ratio}"] = vis_all.reshape(-1)
        written[f"blk{ratio}"] = blk_all.reshape(-1)
        written[f"ix_visb{ratio}"] = visb_all.reshape(-1)
        written[f"ix_visc{ratio}"] = visc_all.reshape(-1)
        written[f"cmp_blocks{ratio}"] = blocks.reshape(-1)
    return written


def window_linear_slots(rnd: Round, rank: int, sl: int, row: int) -> tuple[int, int]:
    """The ``win_lin_slots`` record of a real row: ``(the linear window's row, unused)``. A row's key is
    written at ``128 + row``, i.e. after the 128 previous positions the seam placed at the bottom."""
    g = rank * rnd.tp + sl * R + row
    if g >= rnd.n_real:
        return -1, -1
    return WINDOW + row, 0


# ------------------------------------------------------------------ the masks
def window_mask(rnd: Round, rank: int) -> np.ndarray:
    """The window mask of every local row: ``WIN_BUF_CAP`` bf16 words per row, ``-inf`` where a key is not
    visible and ``0`` where it is. The reference's arithmetic, exactly (``run_prefill_cp4_round``):

    row ``r`` of slice ``sl`` at position ``p`` sits in query tile ``qt = r // 64``, whose key window starts
    at ``slice_start - 128 + qt*64``; key ``c`` of the tile is visible when ``c <= dr + 128`` and the
    absolute position is non-negative. A padded row admits column 0 alone, so its softmax stays finite.

    Built per query tile with numpy (64 rows x ``WIN_BUF_CAP`` columns at a time): the scalar form was
    131 k Python steps a round and 10.5 ms of the round's host time, and this is 0.4 ms.
    """
    out = np.full((rnd.tp, WIN_BUF_CAP), np.uint16(BF16_NEG_INF), np.uint16)
    key = np.arange(WIN_BUF_CAP, dtype=np.int64)[None, :]
    dr = np.arange(64, dtype=np.int64)[:, None]
    for sl in range(rnd.n_slices):
        slice_start = rnd.my_start(rank) + sl * R
        for qt in range(R // 64):
            base_k = slice_start - WINDOW + qt * 64
            visible = (key > dr) & (key <= dr + WINDOW) & (base_k + key >= 0)
            row0 = sl * R + qt * 64
            out[row0 : row0 + 64] = np.where(
                visible, np.uint16(BF16_ZERO), np.uint16(BF16_NEG_INF)
            )
    padded = np.flatnonzero(rank * rnd.tp + np.arange(rnd.tp) >= rnd.n_real)
    if padded.size:
        out[padded] = np.uint16(BF16_NEG_INF)
        out[padded, 0] = np.uint16(BF16_ZERO)
    return out.reshape(-1)


def compressed_mask(rnd: Round, rank: int, ratio: int) -> np.ndarray:
    """The compressed mask of every local row: the entries ``0 .. (p+1)//ratio`` are visible (clamped to
    ``COMP_TILE_W``). A padded row admits nothing; the caller masks it with the window's column 0."""
    out = np.full((rnd.tp, COMP_TILE_W), np.uint16(BF16_NEG_INF), np.uint16)
    key = np.arange(COMP_TILE_W, dtype=np.int64)[None, :]
    rows = np.arange(R, dtype=np.int64)
    for sl in range(rnd.n_slices):
        position = rnd.my_start(rank) + sl * R + rows
        visible = np.minimum((position + 1) // ratio, COMP_TILE_W)
        real = rank * rnd.tp + sl * R + rows < rnd.n_real
        out[sl * R : (sl + 1) * R] = np.where(
            real[:, None] & (key < visible[:, None]),
            np.uint16(BF16_ZERO),
            np.uint16(BF16_NEG_INF),
        )
    return out.reshape(-1)


def compressed_positions(rnd: Round, rank: int) -> list[int]:
    """``comp_pos``: each row's position, or -1 for a padded row."""
    out = [-1] * rnd.tp
    for sl in range(rnd.n_slices):
        for r in range(R):
            row = sl * R + r
            if rank * rnd.tp + row < rnd.n_real:
                out[row] = rnd.position(rank, sl, r)
    return out


def rope_positions(rnd: Round, rank: int) -> list[int]:
    """``rope_pos``: each row's absolute position; a padded row keeps its own position (it is masked)."""
    return [rnd.position(rank, sl, r) for sl in range(rnd.n_slices) for r in range(R)]


def ratio2_group_positions(rnd: Round, rank: int) -> list[int]:
    """``comp_gpos_r2``: the position of each row's ratio-2 group's first token, ``max(0, p - 1)``."""
    return [max(0, p - 1) for p in rope_positions(rnd, rank)]


# ------------------------------------------------------------------ the compressed/index seams
@dataclass(frozen=True, slots=True)
class CompSeam:
    """One KV-source layer's compressed seam.

    Wright's history block interleaves a latent page and its index page (``cache.PAIR_ROWS`` a 128-entry
    page pair), so one gather moves both and the pool holds the same interleaving the arena does. The
    reference keeps two separate pools and two gathers; the rows are the same rows.
    """

    layer: int
    ratio: int
    entries_per_rank: int
    """compressed entries this rank produces"""
    pages_per_rank: int
    """128-entry pages this rank produces (whole: the round's token range is a multiple of 128 * ratio)"""
    dst_page: int
    """the pool page the gather starts at (``start_pos / ratio / 128``)"""
    state_root: int
    """the rank a ratio-2 compressor state would be broadcast from (the round's tail owner); see
    ``groups_span_ranks`` for why a CP4 round never needs it DURING the round"""
    broadcast_state: bool
    """whether this layer's state is broadcast during the round: never, and provably -- no group straddles a
    rank boundary (``groups_span_ranks``). NOT the same question as the round's TERMINAL pending record, which
    an odd ``n_real`` does need and which ``runner.py``'s delegation exists to avoid: the writer is the owner
    and the reader is the next DECODE on every rank. That broadcast is a separate item and is not this flag."""

    @property
    def rows_per_rank(self) -> int:
        return self.pages_per_rank * PAIR_ROWS

    @property
    def dst_row(self) -> int:
        return self.dst_page * PAIR_ROWS

    def stage_rows(self, tp: int) -> int:
        """rows of this rank's send staging at ``tp``: the widest ratio's page count, so one buffer serves both
        (ratio 1 produces twice the entries of ratio 2, so it is the widest)"""
        return (tp // 128) * PAIR_ROWS


def pool_of(model, layer: int) -> int:
    """The replicated compressed pool of ``layer``'s KV OWNER.

    The reference keeps four (`global_comp_kv_hbm_[0..3]`, one per KV source L2/L8/L14/L20, with
    L24/L28/L32/L36 reading L20's). One pool is only correct inside a single round -- each layer's attention
    runs before the next layer's seam overwrites the same rows -- so a continuation round needs every owner's
    history for the earlier positions. Tolerant of a model stub without `geo`/`kv_owner` (slot 0).
    """
    b = model.cp4.buf
    owners = tuple(getattr(getattr(model, "geo", None), "owners", ()) or ())
    cfg = getattr(model, "cfg", None)
    owner = cfg.kv_owner(layer) if hasattr(cfg, "kv_owner") else layer
    slot = owners.index(owner) if owner in owners else 0
    return b["comp_pool"] + slot * b.get("comp_pool_bytes", 0)


def comp_seam(rnd: Round, layer: int, ratio: int) -> CompSeam:
    if ratio <= 0:
        raise Cp4GeometryError(f"layer {layer} has no compressed stream (ratio {ratio})")
    if rnd.tp % ratio:
        raise Cp4GeometryError(
            f"CP4 tp={rnd.tp} is not a whole number of ratio-{ratio} groups"
        )
    entries = rnd.tp // ratio
    if entries % 128:
        raise Cp4GeometryError(
            f"CP4 tp={rnd.tp} at ratio {ratio} is {entries} entries, not whole 128-entry pages"
        )
    start = rnd.start_pos // ratio
    if start % 128:
        raise Cp4GeometryError(
            f"a CP4 round at {rnd.start_pos} at ratio {ratio} starts at entry {start}, not a page boundary"
        )
    return CompSeam(
        layer=layer,
        ratio=ratio,
        entries_per_rank=entries,
        pages_per_rank=entries // 128,
        dst_page=start // 128,
        state_root=rnd.owner.rank,
        broadcast_state=False,
    )


def groups_span_ranks(rnd: Round, ratio: int = 2) -> bool:
    """Whether any ratio-``ratio`` group of this round straddles a rank boundary — never, for a CP4 round.

    A group is ``ratio`` consecutive global positions starting on a multiple of ``ratio``, and a rank owns
    ``[r * tp, (r + 1) * tp)`` with ``tp`` a multiple of ``ratio`` and the round starting on an even position.
    So every rank's range begins on a group boundary and holds whole groups, and the pending state one rank
    leaves behind is its own group's first token, which the *same* rank completes. The reference broadcasts
    that state from the tail owner anyway; here the geometry excludes the case, so the round makes no such
    broadcast and a test proves it for every admitted geometry.

    THE DANGLING CASE IS NOT HARMLESS, AND THIS DOCSTRING USED TO SAY IT WAS. A round whose real length is
    odd has a last group that is half-done, and its state is left pending. This used to argue that "such a
    round is terminal -- the next round would have to start on an odd position, which ``Round`` refuses -- so
    nothing ever reads it". That is wrong, and it checked the wrong reader: the next ROUND never reads it, but
    the next DECODE does. The state is written only on the OWNER rank, while the decode that completes the
    group runs on EVERY rank, so ranks 0-2 would read their own unwritten pending rows. That is why an odd
    round delegates to the ordinary path (``runner.py``), and it is a correctness fallback, not a design choice.

    What is still true, and is what this function answers: no group straddles a rank boundary, so the round
    never needs a broadcast DURING the round. The broadcast that IS needed is the terminal pending record,
    after the last ratio-2 KV source, for the decode that follows.
    """
    if rnd.start_pos % ratio or rnd.tp % ratio:
        return True
    return False


def comp_store_rows(rnd: Round, sl: int, ratio: int, rank: int = 0) -> list[int]:
    """The compressor store's ``rows`` table for one slice: ``8 * (R // ratio)`` i32 in the store's own lanes
    (``ds_store_f4.c``): lane 0 the latent page's first row, lane 1 the entry's index within its page.

    The staging holds the round's pages in order, page ``p`` at row ``p * PAIR_ROWS`` (97: the 80-row latent
    page then the 17-row index page), so the slice's first page is ``sl * R / ratio / 128``. The index page's
    first row is ``lat0 + CMP_PAGE_ROWS`` and the store derives it, so lane 0 is the pair's first row.

    An entry past the slice's REAL token count is ``-1`` in every lane, so the store skips it. That matters:
    a padded ratio-2 group is ``cmp_groups = [-1, 0, 0, 0]``, which ``ds_cpool.c`` reads as "pool column 0
    against pending-state row 0" and so yields a garbage latent -- finite, so the store would happily write it
    into the send staging and the all-gather would carry it into the replicated pool. The reference emits exact
    zeros for a ``comp_pos = -1`` row and its RoPE scatter skips them
    (``direct_kv_compress_r2_safe_gaudi2.c``, ``direct_aux_ops_gaudi2.c`` mode 3); the ordinary fill writes
    ``-1`` here for them (``ds41/mod.rs::fill``'s ``cmp_store``).
    """
    entries = R // ratio
    first_page = sl * entries // 128
    real = min(max(0, rnd.n_real - (rank * rnd.tp + sl * R)), R)
    out = [-1] * (8 * entries)
    for e in range(entries):
        # the entry holds tokens [e*ratio, (e+1)*ratio) of the slice; it exists only if all of them are real
        if (e + 1) * ratio > real:
            continue
        page, within = divmod(e, 128)
        base = 8 * e
        out[base + 0] = (first_page + page) * PAIR_ROWS
        out[base + 1] = within
    return out


def kv_source_layers(cfg, layers: int | None = None) -> tuple[int, ...]:
    n = cfg.num_hidden_layers if layers is None else layers
    return tuple(o for o in cfg.kv_source_layers if o < n)


# ------------------------------------------------------------------ the global routed MoE
@dataclass(frozen=True, slots=True)
class MoeCaps:
    """The expert-tile capacities this configuration has templates for."""

    caps: tuple[int, ...] = (32, 64, 128, 256, 384, 512)

    @classmethod
    def all(cls) -> MoeCaps:
        return cls()

    @classmethod
    def without(cls, *missing: int) -> MoeCaps:
        return cls(tuple(c for c in cls().caps if c not in missing))

    def has(self, cap: int) -> bool:
        return cap in self.caps

    @property
    def largest(self) -> int:
        return max(self.caps)


@dataclass(frozen=True, slots=True)
class MoeTile:
    """One fixed-capacity expert tile: ``count`` of its ``cap`` rows are real; the rest are padding."""

    expert: int
    base: int
    """first row of the expert's run in the packed (token, route) order"""
    count: int
    cap: int
    pair: int = 0
    """nonzero when this tile shares its expert with a second tile in one launch (the reference's
    same-expert 2x512 pair); the pair id, not the expert id"""


SAME2_MIN = 640
"""a same-expert pair is only fused when the second tile has more than 128 real rows (the reference's
``while (cnt - pos > 640)``)"""


def moe_tiles(counts: list[int], caps: MoeCaps | None = None) -> list[MoeTile]:
    """The expert tiles of one global MoE pass, from each expert's row count.

    The reference's bucketing, exactly (``run_prefill_cp4_round``, the ``pack_tile`` loop): an expert's run
    is cut into 512-row tiles; a pair of them is fused into one launch when the second has more than 128
    rows; and the tail takes the smallest capacity that holds it. Every tile is a *fixed* capacity, so the
    tile's recipes are one set of static shapes whatever the routing.
    """
    caps = caps or MoeCaps.all()
    out: list[MoeTile] = []
    pair_id = 0
    for expert, cnt in enumerate(counts):
        if cnt < 0:
            raise Cp4GeometryError(f"expert {expert} has a negative row count")
        pos = 0
        while cnt - pos > SAME2_MIN:
            take1 = min(cnt - pos - 512, 512)
            out.append(MoeTile(expert, pos, 512 + take1, 1024, pair_id))
            pair_id += 1
            pos += 512 + take1
        while cnt - pos > 512:
            out.append(MoeTile(expert, pos, 512, 512))
            pos += 512
        if pos < cnt:
            rem = cnt - pos
            for cap in (32, 64, 128, 256, 384):
                if rem <= cap and caps.has(cap):
                    out.append(MoeTile(expert, pos, rem, cap))
                    break
            else:
                out.append(MoeTile(expert, pos, rem, 512))
    return out


def moe_launch_slots(tiles: list[MoeTile]) -> dict[int, int]:
    """How many launch slots each capacity needs: one per tile of that capacity, with a same-expert pair
    counting as one slot of its own pair pool."""
    slots: dict[int, int] = {}
    pairs = 0
    for t in tiles:
        if t.cap == 1024:
            pairs += 1
        else:
            slots[t.cap] = slots.get(t.cap, 0) + 1
    if pairs:
        slots[1024] = pairs
    return slots


def moe_tile_coverage(tiles: list[MoeTile], counts: list[int]) -> list[int]:
    """The rows each expert's tiles cover, in expert order: what the tiles *must* cover, exactly once."""
    cover = [0] * len(counts)
    for t in tiles:
        cover[t.expert] += t.count
    return cover


def moe_pack(ids: list[int], weights: list[float], experts: int, top: int, n_tokens: int):
    """The host-side packing the tiles index: each expert's run of (token, route) rows in row order.

    Returns ``(flat_tokens, flat_weights, counts)``: ``flat_tokens[e]`` is the token index of each of
    expert ``e``'s rows, in the order a tile's ``base`` indexes them. Ids outside ``[0, experts)`` are
    dropped (the router cannot produce them; the reference skips them too).
    """
    counts = [0] * experts
    runs: list[list[tuple[int, float]]] = [[] for _ in range(experts)]
    for i in range(n_tokens):
        for k in range(top):
            e = ids[i * top + k]
            if 0 <= e < experts:
                counts[e] += 1
                runs[e].append((i, weights[i * top + k]))
    flat_tokens = [[t for t, _ in run] for run in runs]
    flat_weights = [[w for _, w in run] for run in runs]
    return flat_tokens, flat_weights, counts


def moe_tile_rows(tiles: list[MoeTile], flat_tokens, flat_weights, cap_pad: int = -1):
    """The per-tile tables a launch needs: ``[(tokens, weights)]`` of length ``cap`` each, padded."""
    out = []
    for t in tiles:
        run = flat_tokens[t.expert][t.base : t.base + t.count]
        wts = flat_weights[t.expert][t.base : t.base + t.count]
        if len(run) != t.count:
            raise Cp4GeometryError(
                f"expert {t.expert} tile at {t.base} wants {t.count} rows, the pack has {len(run)}"
            )
        pad = t.cap - t.count
        out.append(
            (list(run) + [cap_pad] * pad, list(wts) + [0.0] * pad)
        )
    return out


# ------------------------------------------------------------------ the replicated weight arena
def align_up(n: int, unit: int = 4096) -> int:
    return -(-n // unit) * unit


@dataclass(frozen=True, slots=True)
class Slot:
    """One ``all_gather`` of the CP4 startup replication.

    ``dst`` is where the gather writes, relative to the layer's block: ``hcclAllGather`` puts rank ``r``'s
    ``elems`` values at ``dst + r * elems * width``, so a slot's destination is four consecutive blocks and
    every one of them is a copy of a real shard. The source is ``src``'s bytes at ``src_off`` in the TP4
    weight the load already produced, so nothing is dequantized, requantized or repacked: the gather is a
    bitwise move.

    The shared expert needs two slots rather than one because Wright's shard is ``[w1 rows | w3 rows]`` and
    the unsharded layout is ``[w1 all rows | w3 all rows]``; gathering each half into its own place gets the
    canonical layout with no copy in between. The output projection's groups likewise: two slots, one per
    group the rank holds, each landing four group-blocks that the graphs bind by address.
    """

    name: str
    """the tensor the graph binds (``wq_b``, ``wo_a.0``, ``sh_w13``, ...)"""
    dst: int
    src: str
    """the TP4 tensor name in the loaded weights (``l7.wq_b``)"""
    src_off: int
    """byte offset into that tensor"""
    elems: int
    width: int
    align: int = 4096
    gather: bool = True
    """Whether this tensor is filled by the all-gather. `sh_w2` is not: see `arena_slots`. A slot that is not
    gathered holds the whole unsharded tensor in ONE block, so its `block` is one shard, not four."""
    replicas: int = 4
    """How many rank blocks the destination holds: four for a gathered slot, ONE for a slot that already
    carries the whole unsharded tensor (`sh_w2`, uploaded directly)."""
    """the destination's alignment: 4096 for a weight block, 256 for a scale table, so the shared expert's two
    scale halves stay adjacent and a graph reads them as the one (2 * shared,) tensor it binds"""

    @property
    def shard_bytes(self) -> int:
        return self.elems * self.width

    @property
    def block(self) -> int:
        """the slot's blocks together: four rank shards, or one whole tensor"""
        return self.replicas * self.shard_bytes


def arena_slots(cfg, layer: int, ranks: int = RANKS) -> tuple[Slot, ...]:
    """One layer's replication schedule, in the order the gathers are issued -- and its LAYOUT: a slot with
    ``gather=False`` is reserved here but filled by a direct upload, so `layer_layout` (which needs every
    destination) and `gather_calls` (which needs only the gathers) both read this list.

    Every size here is the reference's own per-shard constant, because it is Wright's TP4 shard:
    ``wq_b`` 10 MiB of rows, ``wo_a`` 4 MiB a group, ``wo_b`` 10 MiB of columns, ``sh_w13`` 5.625 MiB
    (2 x 2.8125 MiB halves), ``sh_w2`` 2.8125 MiB of columns, ``attn_sink`` 64 B.
    """
    p = f"l{layer}."
    d, hidden, q_lora, o_lora = (
        cfg.head_dim,
        cfg.hidden_size,
        cfg.q_lora_rank,
        cfg.o_lora_rank,
    )
    head_rows = cfg.num_attention_heads // ranks * d
    per_group_in = cfg.num_attention_heads // cfg.o_groups * d
    group_rows = o_lora * per_group_in
    groups_here = cfg.o_groups // ranks
    wo_b_cols = groups_here * o_lora
    shared = cfg.n_shared_experts * cfg.moe_intermediate_size // ranks
    out: list[Slot] = []
    cursor = 0

    def put(name: str, src: str, elems: int, width: int, src_off: int = 0, align: int = 4096,
            gather: bool = True, replicas: int = 4) -> None:
        nonlocal cursor
        cursor = align_up(cursor, align)
        out.append(Slot(name, cursor, p + src, src_off, elems, width, align, gather, replicas))
        # `gather=False` still RESERVES the destination: the graph binds the tensor there and the tensor is
        # filled by a direct upload instead of an all-gather (see `sh_w2` below). `replicas` is how many rank
        # blocks the destination holds: four for a gathered slot, ONE for a slot that already carries the
        # whole unsharded tensor.
        cursor += replicas * elems * width

    put("wq_b", "wq_b", head_rows * q_lora, 1)
    put("wq_b.s", "wq_b.s", head_rows, 4, align=256)
    for g in range(groups_here):
        put(f"wo_a.{g}", f"wo_a.{g}", group_rows, 1)
    for g in range(groups_here):
        put(f"wo_a.{g}.s", f"wo_a.{g}.s", o_lora, 4, align=256)
    put("wo_b", "wo_b", hidden * wo_b_cols, 1)
    put("wo_b.s", "wo_b.s", hidden, 4, align=256)
    put("sh_w13.w1", "sh_w13", shared * hidden, 1, 0)
    put("sh_w13.w3", "sh_w13", shared * hidden, 1, shared * hidden)
    put("sh_w13.s1", "sh_w13.s", shared, 4, 0, align=256)
    put("sh_w13.s3", "sh_w13.s", shared, 4, 4 * shared, align=256)
    # `sh_w2` IS NOT GATHERED, AND IT CANNOT BE. A rank's TP4 `sh_w2` is `w2[:, r*576:(r+1)*576]` and 576 is
    # NOT a multiple of 256, so `mx8_rows` zero-pads it to 768 columns before permuting K into tau order (one
    # rank's shard is (5120, 768) = 3,932,160 B, not 5120*576 = 2,949,120 B -- the old `put` gathered only the
    # prefix, truncating 25% of every rank's tensor). And even with the full 768 columns, four per-rank
    # `tperm`s concatenate to (5120, 3072) while the graph binds (5120, 2304): the unsharded permutation works
    # on 256-column blocks of the WHOLE 2304 columns, and the blocks at 512..767, 1280..1535 and 2048..2303
    # straddle the 576-column shard boundaries. So the replicated tensor has to be quantized from the
    # unsharded weight, and `_cp4_replicate` uploads it directly (measured: the four shards are not the
    # unsharded tensor, and the old gather lost 983,040 B a rank).
    # ONE replica at the FULL unsharded width: the graph binds (5120, 2304), so the slot must be that size,
    # and the total the slot occupies is unchanged (one 11,796,480-byte block where four 2,949,120-byte ones
    # were) -- which is why the reference's 5.7064 GiB still holds.
    put("sh_w2", "sh_w2", hidden * shared * ranks, 1, gather=False, replicas=1)
    # the scales are the same on every rank (the full-row scale), so the block keeps its four copies and the
    # graph reads the first -- that keeps the layer block's size exactly the reference's
    put("sh_w2.s", "sh_w2.s", hidden, 4, align=256, gather=False)
    put("attn_sink", "attn_sink", cfg.num_attention_heads // ranks, 4)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class Bindings:
    """Where the CP4 graphs bind each tensor, relative to the layer's block.

    ``wq_b``, ``wo_b``, ``sh_w13`` (w1 then w3), ``sh_w2`` and ``attn_sink`` are the gathered blocks read as
    one contiguous tensor: each rank's shard is the next slice of rows (or columns) of the unsharded one, so
    four rank-major blocks ARE the full tensor. ``wo_a`` is the exception: a rank holds whole *groups*, so
    the arena's four blocks per slot are groups ``g, g+ranks, ...`` — every one of them valid, and the graph
    binds global group ``g`` at ``wo_a(g // ranks) + (g % ranks) * group_bytes``.
    """

    offsets: dict[str, int]
    layer_bytes: int

    def at(self, name: str, base: int = 0) -> int:
        return base + self.offsets[name]

    def wo_a(self, group: int, base: int = 0) -> int:
        """global output group ``group``'s weight block: rank ``group // groups_here`` holds it, in its local
        slot ``group % groups_here``"""
        here = self.offsets["wo_a.groups_here"]
        return (
            base
            + self.offsets[f"wo_a.{group % here}"]
            + (group // here) * self.offsets["wo_a.group_bytes"]
        )


def layer_layout(cfg, layer: int = 0, ranks: int = RANKS) -> Bindings:
    """The layer's block size and the graph-level offsets inside it."""
    slots = arena_slots(cfg, layer, ranks)
    offsets = {s.name: s.dst for s in slots}
    # the shared expert's canonical halves are two adjacent slots: present them as one tensor
    offsets["sh_w13"] = offsets["sh_w13.w1"]
    offsets["sh_w13.s"] = offsets["sh_w13.s1"]
    offsets["wo_a.group_bytes"] = next(s.shard_bytes for s in slots if s.name == "wo_a.0")
    offsets["wo_a.groups_here"] = cfg.o_groups // ranks
    total = max(s.dst + s.block for s in slots)
    return Bindings(offsets, total)


def arena_bytes(cfg, layers: int, ranks: int = RANKS) -> int:
    return layers * layer_layout(cfg, 0, ranks).layer_bytes


def gather_calls(cfg, layers: int, ranks: int = RANKS):
    """The replication schedule: ``[(layer, slot name, destination in the arena, shard bytes, width)]``, one
    ``all_gather`` each, in issue order."""
    out = []
    for layer in range(layers):
        lay = layer_layout(cfg, layer, ranks)
        base = layer * lay.layer_bytes
        for slot in arena_slots(cfg, layer, ranks):
            if not slot.gather:
                continue  # uploaded directly (`sh_w2`)
            out.append((layer, slot.name, base + slot.dst, slot.shard_bytes, slot.width))
    return out


# ------------------------------------------------------------------ the memory ledger
@dataclass(frozen=True, slots=True)
class Reading:
    """One point of the memory ledger, in bytes."""

    name: str
    free: int
    workspace: int = 0
    """the largest recipe workspace compiled so far (one slot per context)"""
    arena: int = 0
    state: int = 0
    cp4: int = 0
    """persistent CP4 bytes allocated at this point"""

    def line(self) -> str:
        gib = 1 << 30
        return (
            f"{self.name}: free {self.free / gib:.2f} GiB, workspace {self.workspace / gib:.2f} GiB, "
            f"arena {self.arena / gib:.2f} GiB, state {self.state / gib:.2f} GiB, "
            f"CP4 {self.cp4 / gib:.2f} GiB"
        )


@dataclass
class Ledger:
    """The four readings the design asks for: attach, after the ordinary recipes, after the CP4 weights,
    after the CP4 recipes."""

    readings: list[Reading] = field(default_factory=list)

    def record(self, reading: Reading) -> Reading:
        self.readings.append(reading)
        return reading

    def by_name(self, name: str) -> Reading | None:
        for r in self.readings:
            if r.name == name:
                return r
        return None

    def lines(self) -> list[str]:
        return [r.line() for r in self.readings]


@dataclass(frozen=True, slots=True)
class Admission:
    """What CP4 needs and what is there, in bytes: the gate that refuses CP4 *by name* instead of OOMing."""

    free: int
    reclaimed: int
    weights: int
    activations: int
    slice_state: int
    vision_over: int
    margin: int
    pool: int = 0
    """the replicated compressed/index owner pools (``comp_pool_bytes``): the one ledger term that scales with
    ``kmax``. Defaulted to 0 so the planning arithmetic that predates it still constructs."""

    @property
    def available(self) -> int:
        return self.free + self.reclaimed

    @property
    def needed(self) -> int:
        return (
            self.weights + self.activations + self.slice_state + self.vision_over + self.margin + self.pool
        )

    @property
    def fits(self) -> bool:
        return self.available >= self.needed

    def refusal(self) -> str:
        gib = 1 << 30
        return (
            f"CP4 prefill does not fit and is refused by name: it needs {self.needed / gib:.2f} GiB "
            f"({self.weights / gib:.2f} replicated weights + {self.activations / gib:.2f} activations + "
            f"{self.slice_state / gib:.2f} slice state + {self.vision_over / gib:.2f} vision workspace + "
            f"{self.pool / gib:.2f} compressed pools + {self.margin / gib:.2f} margin) and {self.available / gib:.2f} GiB is available "
            f"({self.free / gib:.2f} free + {self.reclaimed / gib:.2f} reclaimed). Set {DISABLE_ENV}=1 for the "
            "ordinary path, or fund the difference (the bounded index slab and the selected-column head are the two "
            "reclaims this design names); the KV pool, the context and the batch are not reduced."
        )

    def line(self) -> str:
        gib = 1 << 30
        return (
            f"CP4 admission: available {self.available / gib:.2f} GiB, needed {self.needed / gib:.2f} GiB "
            f"-> {'fits' if self.fits else 'REFUSED'}"
        )


RECLAIM_IX_SLAB = 3_963_617_280
"""the rows arm's index-score slab: 4*kmax*TMAX -> 4*kmax*128 at a 512k context (ix_slab_cols_for)"""
RECLAIM_LOGITS = 1_025_966_080
"""the prefill head's all-gathered logits: 4*V_r*TMAX*nranks -> 4*V_r*HEAD_COLS*nranks"""


def reclaimed(cfg, ranks: int = RANKS) -> int:
    """The bytes this branch actually frees for CP4, from the two reclaims the design names and this branch
    implements: the bounded index-score slab and the compact selected-column head."""
    return RECLAIM_IX_SLAB + RECLAIM_LOGITS


SAFETY_MARGIN = 256 << 20
"""the margin the admission check keeps free (media/workspace growth, allocator slack)"""


def activations_bytes(cfg, tp: int, ranks: int = RANKS) -> int:
    """The CP4 activation, seam and global-MoE buffers of one card, from the reference's own declarations
    (``init_cp4_prefill_runtime``, section 2), at Wright's row width ``H = hidden`` and ``hc_mult`` streams.

    Where Wright's residual is f32 and the reference's is bf16, this prices Wright's f32: the design starts
    on f32 and only a paired numeric gate buys the bf16 conversion.
    """
    H, D = cfg.hidden_size, cfg.head_dim
    heads = cfg.num_attention_heads
    m_loc = tp
    m_all = ranks * tp
    hc = cfg.hc_mult
    comp = 4 * H * 2  # a compressed latent row + its index key, bf16, rounded up
    n = 0
    # per-slice residual streams and the mHC coefficient/partial tables, addressable across layers
    n += 3 * m_loc * hc * H * 4  # X, X_out, X_prev
    n += 4 * m_loc * hc * 4  # pre-mix, attn-hc-pre, attn-hc-post
    n += m_loc * hc * hc * 4  # the comb matrix
    n += 2 * m_loc * H * 4  # the two partials
    n += 64 * m_loc * 4  # the mHC site's r
    # attention: the full 64 heads of one slice
    n += R * heads * D * 2  # q_all
    n += R * heads * D * 4  # o_out
    n += 4 * heads * D * R  # the online-softmax accumulator
    # seams
    # the window gather: four slots of the staging the seam sends (SEAM_ROWS rows a rank, a 512-byte row),
    # not the reference's 176-row ring -- this build sends whole staging pages so that any tail's page has a
    # source in the gathered block
    n += ranks * SEAM_ROWS * KV_ROW_BYTES
    n += WIN_RING * H * 2 * 3  # the DSpark target staging
    n += m_loc * comp * 2 * 2  # compressed KV and index K send buffers
    n += m_loc * 2 * 4 * 2  # the ratio-1/2 slot tables
    n += 6 * 256 * 4  # the constant index tables
    # the global routed MoE
    n += m_all * H  # x fp8
    n += m_all * 4  # x scales
    n += m_all * cfg.num_experts_per_token * 4 * 2  # topk ids and weights
    n += m_all * H * 2  # the bf16 accumulation (`moe_acc`: the combine writes bf16, the reference's path)
    n += m_all * H * 2  # the bf16 reduce-scatter send buffer (`moe_send`, allocated, bound by nothing)
    n += m_all * H * 2  # the bf16 reduce-scatter receive buffer (`moe_recv`, a quarter of the send)
    # the packed all-gather: one payload a rank and its rank-major receive buffer
    per_rank = m_loc * H + 4 * m_loc + 4 * 64 * m_loc * 2
    n += per_rank + ranks * per_rank
    # the window and compressed masks of every local row
    n += m_loc * WIN_BUF_CAP * 2
    n += m_loc * COMP_TILE_W * 2 * 2
    return align_up(n)


def slice_state_bytes(cfg, tp: int) -> int:
    """The per-slice state Wright carries that the reference does not: the pre-mix/partial/coefficient
    tables of every slice, the indexer's row-chunked slab, and the logits of the round's last column.

    X IS NOT COUNTED HERE. It is ``activations_bytes``' first term (``3 * m_loc * hc * H * 4`` is X, X_out
    and X_prev), and this function used to add a fourth ``tp * hc * H * 4`` for it under the comment "already
    counted above; named here for the report" -- the comment was right and the addition was not. It made
    ``Admission.needed`` overstate by 0.3125 GiB at tp=4096, which is the whole of the difference between
    TP=4096 being REFUSED (9.61 needed against 9.70 available, 0.09 spare) and being admitted with ~0.40
    GiB spare. An over-count on the needed side is the safe direction, so this was never a correctness bug
    -- it was a cap on the round size, and the round size is the lever on the weight stream.
    """
    return align_up(
        # X / X_out / X_prev are activations_bytes' first term; the pre-mix/attn-hc tables are its fourth
        4 * 64 * tp  # the mHC site's r, per slice
    )


def vision_over(workspace: int, vision_grid: int) -> int:
    """The vision tower's grid beyond the recipe workspace slot already counted: the tower and the largest
    recipe share ONE slot, so only the excess is additional."""
    return max(0, vision_grid - workspace)


def comp_pool_bytes(kmax: int, owners: int) -> int:
    """The replicated compressed/index owner pools: ONE POOL A KV OWNER, the whole context.

    The single source of truth for a buffer that is allocated in ``_cp4_buffers`` and was, until this existed,
    **absent from the admission ledger** -- 0.7480 GiB at the 512k geometry, and the term that scales with
    ``kmax`` while every ledger term did not. A permissive error on the available side (the double-counted
    reclaims) hid a missing term on the needed side, which is how TP=2048 came to be quoted as fitting when it
    had never been checked.
    """
    rows = (kmax // 128 + 2) * PAIR_ROWS
    blocks = -(-rows // ARENA_BLOCK_ROWS)
    return blocks * ARENA_BLOCK_ROWS * KV_ROW_BYTES * owners


def admission(
    *,
    free: int,
    reclaimed: int,
    cfg,
    layers: int,
    tp: int,
    workspace: int,
    vision_grid: int = 0,
    ranks: int = RANKS,
    pool: int = 0,
) -> Admission:
    """The CP4 admission check: every term in bytes, read from ``memory_info`` and the recipe's own
    ``synWorkspaceGetSize``, never from rounded log lines."""
    return Admission(
        free=free,
        reclaimed=reclaimed,
        weights=arena_bytes(cfg, layers, ranks),
        activations=activations_bytes(cfg, tp, ranks),
        slice_state=slice_state_bytes(cfg, tp),
        vision_over=vision_over(workspace, vision_grid),
        margin=SAFETY_MARGIN,
        pool=pool,
    )


# ------------------------------------------------------------------ the round program's register file
# The CP4 round program is built ONCE per geometry/rank (runner._cp4_programs) and the round's varying values
# are `Scaled` operands over this register array (gaudi_ds41.rs::CP4_REGISTERS = 64), written per round by
# runner._cp4_registers before `cp4_pass`. Layout:
R_START_POS = 0
"""the round's first position: the compressed-seam destination and the history scatter's source offset"""
R_WIN_PRIOR = 1
"""the arena row of the prior window page (rank 0 slice 0's window copy)"""
R_WIN_PUB = 2
"""the arena row of the page this round publishes"""
R_OWNER_RANK = 3
"""the owner rank (the seam block the window publication reads from)"""
R_OWNER_SLICE = 4
"""the owner's slice (the head's coefficient row gather)"""
R_OWNER_COL = 5
"""``owner.slice * R + owner.local % R``: the owner's column in the token-major residual buffers"""
R_TAIL_SL = 6
"""the seam tail launch's slice (``ring_tail_end`` clamped to >= 0)"""
R_IX1 = 7
"""the visible index group count for ratio 1 (the score launches' `take`)"""
R_IX2 = 8
"""the visible index group count for ratio 2"""
R_PENDING = 9
"""state rows of the round's pending record, one per ratio-2 owner (9 .. 9 + len(pending_owners) - 1)"""
R_HIST_BASE = 12
"""history block rows of the round's pages: block ``start_pos // 256 + k`` at ``R_HIST_BASE + k`` (k < 16)"""
R_PFSEL = {1: 28, 2: 29}
"""the prefilter arm of the round's index selection, per ratio (``native.select`` key: 0 plain, 1 pruned).

The ordinary step program's ``_R_PFSEL`` register does the same job for a plan row; a CP4 round runs no fill,
so the round computes it from its own depth (``prefilter_flag``: ``Counts::pfsel``'s gate, 16 visible key
tiles) and writes it into this register per round. The rows arm's selection then emits a two-arm
``native.select`` per column chunk -- the same control the ordinary program uses -- and the register picks
the plain or the candidate-pruned launch. ``R_HIST_BASE..R_HIST_BASE + 15`` ends at 27, so 28/29 are the next
two free registers (``round_registers`` guards that they stay free)."""
R_WIN_BASE = 30
"""arena block base rows of this rank's window pages: local slice ``sl``, page ``j`` at
``R_WIN_BASE + sl * (R // WINDOW) + j`` (at most 2 slices x 4 pages = 8 registers, 30..37, at TP=1024;
4 registers at TP=512). ``window_page_copies`` publishes each slice's full pages right after its own
attention, before the next slice overwrites ``win_lin``; the owner's final page stays on ``R_WIN_PUB``."""
WIN_PAGE_REGS = 2 * (R // WINDOW)
"""the register window's size: the widest round (TP=1024) has two 512-row slices of four pages each"""
PFSEL_MIN_TILES = 16
"""visible index-key tiles (of 2048) from which the round's selection takes the prefiltered arm.

Mirrors ``model.PREFILTER_MIN_CHUNKS`` and ``crates/resin-gaudi/src/ds41/mod.rs::PREFILTER_MIN_CHUNKS`` (the
ordinary fill's ``Counts::pfsel`` gate: 16 tiles = 32768 keys -- the first measured rung where the prefilter
pays; 0.48x at 4k, 0.85x at 16k, 2.64x at 64k, 4.67x at 400k). A test pins all three to one number."""
CP4_REGISTERS = 64
"""the CP4 program's register count (mirrors gaudi_ds41.rs::CP4_REGISTERS)"""


def scaled(base: int, register: int, scale: int) -> tuple[int, int, int]:
    """A `Scaled` operand: ``base + registers[register] * scale`` (gaudi.rs::OperandArg)."""
    return (int(base), int(register), int(scale))


def visible_tiles(rnd: Round, ratio: int) -> int:
    """Index-key tiles (of 2048) the round's last column sees at ``ratio``: ``ceil((real_end // ratio) / 2048)``.

    The same count the ordinary fill calls ``chunks`` (``ds41/mod.rs``: ``(seen + INDEX_KEYS - 1) / INDEX_KEYS``
    with ``seen = (pos0 + real) / ratio``), so the round's prefilter gate (``prefilter_flag``) is the ordinary
    arm's ``PREFILTER_MIN_CHUNKS`` gate on the same units.
    """
    return -(-(rnd.real_end // ratio) // 2048)


def prefilter_flag(rnd: Round, ratio: int) -> int:
    """The round's prefilter select key at ``ratio``: 0 = plain one-pass selection, 1 = candidate-pruned.

    Automatic from the round's depth (``visible_tiles >= PFSEL_MIN_TILES``, the ordinary fill's ``Counts::pfsel``
    gate: 16 tiles = 32768 keys). There is no env switch: turning the high-performance selection off is not a
    workaround (AGENTS.md), and the arm is correct (the per-column packed-entry count `ix_visc` the selection
    scans was the constant 8 * PREFILTER_BLOCKS and is now min(8 * ceil(vis/8), that cap) -- a short column's
    threshold had fallen to the -3e38 padding and its list was padding positions 0). At 20480 tokens every
    round has ``real_end <= 20480`` -> ratio-1 tiles <= 10 and ratio-2 tiles <= 5 -> 0 on every round.
    """
    return int(visible_tiles(rnd, ratio) >= PFSEL_MIN_TILES)


def visible_groups(model, rnd: Round) -> tuple[int, int]:
    """The index-chain score groups a round of this depth needs, for ratio 1 and ratio 2.

    The rows arm's chain is built for the whole capacity (`ix_chunks = ceil(kmax / ratio / 2048)` tiles, in
    groups of ``IX_CHAIN_G``), and the ordinary step program takes only the visible groups
    (`native.take(_R_IX[ratio])`). A round's last column sees ``real_end / ratio`` entries; its tiles are
    ``visible_tiles`` (``ceil(visible / 2048)``) and its groups ``ceil(tiles / G)``, clamped to what the chain
    built.
    """
    out = []
    for ratio in (1, 2):
        tiles = visible_tiles(rnd, ratio)
        groups = max(1, -(-tiles // 8))
        out.append(min(groups, len(model.score_groups(ratio))))
    return out[0], out[1]


def history_copies(rnd: Round, geo, pool_bytes: int) -> list[tuple[int, int, int, int, int]]:
    """The round's compressed-history scatter as register-relative operands.

    Per published page: ``(src_base, src_scale, dst_base, dst_reg, rows)`` where
      src = src_base + start_pos * src_scale   (``slot * pool_bytes + p * PAIR_ROWS * KV_ROW_BYTES``)
      dst = arena + dst_base + hist_row * KV_ROW_BYTES   (``hist_row`` in register ``dst_reg``)
    ``dst_reg`` is ``R_HIST_BASE + k`` for ratio 2 (block = first + k) and ``R_HIST_BASE + k // 2`` for ratio 1
    (block = first // 2 + k // 2; ``start_pos`` is a multiple of 256 so ``first = start_pos // 128`` is even).
    """
    out: list[tuple[int, int, int, int, int]] = []
    for slot, owner in enumerate(geo.owners):
        ratio = geo.ratios[geo.owners.index(owner)]
        pages = -(-(rnd.n_real // ratio) // WINDOW)
        first = rnd.start_pos // ratio // WINDOW
        per_block = geo.owner_pages(owner)
        src_scale = PAIR_ROWS * KV_ROW_BYTES // (ratio * WINDOW)
        for k in range(pages):
            p = first + k
            block = p * ratio * WINDOW // HISTORY_TOKENS
            reg = R_HIST_BASE + (block - rnd.start_pos // HISTORY_TOKENS)
            if reg >= R_HIST_BASE + 16:
                raise Cp4GeometryError(f"history block {block} needs register {reg} past the 16-block window")
            src_base = slot * pool_bytes + k * PAIR_ROWS * KV_ROW_BYTES
            dst_base = (geo.owner_offset(owner) + PAIR_ROWS * (p % per_block)) * KV_ROW_BYTES
            out.append((src_base, src_scale, dst_base, reg, PAIR_ROWS))
    return out


def round_registers(m, rnd: Round, rank: int, ix_groups: tuple[int, int]) -> list[int]:
    """The CP4 round's register values (``CP4_REGISTERS`` entries), written before `cp4_pass`.

    Only the history blocks THIS round's pages land in are looked up (`history_copies`' offsets), so a block
    past the plan's table raises its own `ValueError` here instead of being swallowed -- a silent 0 would
    scatter that page onto block 0. The 16-block window (`R_HIST_BASE .. R_HIST_BASE + 15`) is exactly
    enough at TP = 1024 (`n_real <= 4096`: ratio-1 pages <= 32 -> k // 2 <= 15; ratio-2 pages <= 16 ->
    k <= 15); a larger round is refused by `history_copies`' own bound. `R_PFSEL[1..2]` carry the round's
    prefilter arm (``prefilter_flag``: 0 at 20k, 1 from 32,768 visible keys), and the guard above refuses a
    layout where the history window or the pending owners would run into them.
    """
    regs = [0] * CP4_REGISTERS
    cp4 = m.cp4
    geo = m.geo
    if len(geo.pending_owners) > R_HIST_BASE - R_PENDING:
        raise Cp4GeometryError(
            f"{len(geo.pending_owners)} ratio-2 owners need registers {R_PENDING}..{R_PENDING + len(geo.pending_owners) - 1}, "
            f"which collide with R_HIST_BASE ({R_HIST_BASE})"
        )
    if R_HIST_BASE + 16 > min(R_PFSEL.values()) or max(R_PFSEL.values()) >= R_WIN_BASE:
        raise Cp4GeometryError(
            f"the fixed register layout collides: history blocks use {R_HIST_BASE}..{R_HIST_BASE + 15}, "
            f"R_PFSEL is {R_PFSEL}, and window pages start at {R_WIN_BASE}"
        )
    if R_WIN_BASE + WIN_PAGE_REGS > CP4_REGISTERS or rnd.n_slices * (R // WINDOW) > WIN_PAGE_REGS:
        raise Cp4GeometryError(
            f"window pages need {rnd.n_slices * (R // WINDOW)} registers from {R_WIN_BASE} "
            f"(window size {WIN_PAGE_REGS}, register file {CP4_REGISTERS})"
        )
    regs[R_START_POS] = rnd.start_pos
    regs[R_WIN_PRIOR] = int(cp4.win_prior_row or 0)
    regs[R_WIN_PUB] = int(cp4.win_pub_row or 0)
    page_rows = getattr(cp4, "win_page_rows", None)
    if page_rows is not None:
        for idx, row in enumerate(page_rows[:WIN_PAGE_REGS]):
            if row:
                regs[R_WIN_BASE + idx] = int(row)
    owner = rnd.owner
    regs[R_OWNER_RANK] = owner.rank
    regs[R_OWNER_SLICE] = owner.slice
    regs[R_OWNER_COL] = owner.slice * R + (owner.local % R)
    regs[R_TAIL_SL] = max(0, rnd.ring_tail_end(rank))
    regs[R_IX1], regs[R_IX2] = ix_groups
    regs[R_PFSEL[1]] = prefilter_flag(rnd, 1)
    regs[R_PFSEL[2]] = prefilter_flag(rnd, 2)
    if cp4.pending_block is not None:
        for i, layer in enumerate(geo.pending_owners):
            regs[R_PENDING + i] = int(geo.state_row(cp4.pending_block, layer, rnd.real_end - 1))
    rows = getattr(cp4, "hist_block_rows", None)
    if rows is not None:
        base = rnd.start_pos // HISTORY_TOKENS
        need = 0
        for o, ratio in enumerate(geo.ratios):
            pages = -(-(rnd.n_real // ratio) // WINDOW)
            need = max(need, pages if ratio == 2 else -(-pages // 2))
        for k in range(min(need, 16)):
            regs[R_HIST_BASE + k] = int(rows(base + k))
    return regs


# ------------------------------------------------------------------ the attached runtime
@dataclass
class Cp4:
    """The CP4 prefill's attached state: the replicated arena, its per-layer layout, and the activation and
    seam buffers the round's sections bind.

    ``buf`` is filled by ``DeepSeekV41Gaudi._cp4_buffers`` with the device addresses of the round's
    buffers, by the names ``cp4.activations`` lists; nothing here allocates.
    """

    tp: int
    arena: int
    layers: int
    bytes: int
    bindings: Bindings
    buf: dict[str, int] = field(default_factory=dict)
    buf_size: dict[str, int] = field(default_factory=dict)
    """each buffer's byte size, so a binding can be checked against the recipe's declared tensor"""
    win_prior_row: int | None = None
    """the block base row of the page holding ``start_pos - 1`` -- what rank 0's slice 0 reads from the PREVIOUS
    round -- from the Engine's block table (``layer_rows`` is added per layer). ``None`` until the runner binds
    it, and a prior copy refuses by name rather than reading the staging."""
    pending_block: int | None = None
    """the WINDOW block id holding the round's LAST REAL position, set only when ``n_real`` is odd.

    That position opens a ratio-2 group the round cannot close, so its pending state is left for the next
    DECODE -- which runs on every rank while the record is written only on the owner. ``None`` means the round
    left nothing pending (an even ``n_real``, whose last group is complete). A block ID, not an arena row:
    the pending state is indexed by ``window_block_id``, which is what ``cache.state_row`` takes."""
    win_pub_row: int | None = None
    """the block base row of the page holding ``real_end - 1`` -- what THIS round publishes. A different page
    from ``win_prior_row`` for every round after the first; binding one for both made each continuation round
    read the page of its own last position, which it had not written yet."""
    win_page_rows: tuple[int, ...] | None = None
    """this rank's real window-page block base rows, indexed ``sl * (R // WINDOW) + j`` (``R_WIN_BASE + idx``).
    ``None`` until `_cp4_bind_window_page` resolves them from the plan's window group; `_cp4_geometry` emits
    the per-slice ``win_publish`` copies only when bound (warmed with ``()``)."""
    layer_rows: tuple[int, ...] = ()
    """each layer's row offset inside an arena block (the fill's ``layer_rows``): the window page of layer L
    is the block's base row plus ``layer_rows[L]``"""

    def win_page_row(self, layer: int, publish: bool = False) -> int | None:
        """Layer ``layer``'s window page first row: the PRIOR page (what a continuation round reads) or, with
        ``publish``, this round's own tail page (what it writes). ``None`` when the block table is not bound."""
        row = self.win_pub_row if publish else self.win_prior_row
        if row is None or layer >= len(self.layer_rows):
            return None
        return row + self.layer_rows[layer]
    """the ARENA row of the per-layer window page a continuation round's rank-0 slice-0 seam reads: the page
    the round's own ring publication writes, whose first row the Engine's block table decides at run time.
    ``None`` until that binding exists (the open F5 item), and then a prior copy refuses by name instead of
    reading the linear staging."""

    def layer(self, index: int) -> int:
        """the address of layer ``index``'s block of the replicated arena"""
        return self.arena + index * self.bindings.layer_bytes

    def weight(self, index: int, name: str) -> int:
        return self.layer(index) + self.bindings.offsets[name]

    def wo_a(self, index: int, group: int) -> int:
        return self.bindings.wo_a(group, self.layer(index))

    @property
    def n_slices(self) -> int:
        return self.tp // R

    def slots(
        self,
        rnd: Round,
        rank: int,
        heads: int = 64,
    ) -> dict[str, list]:
        """Every host table the round's slices upload, by the name the fill writes: the linear-window slots,
        the head's owner column, the staging's store rows per slice and the compressor store's rows.

        **The four INDEX tables are NOT here.** They are the round's STEP tables -- ``cp4.index_tables`` is
        their one implementation and ``runner._cp4_upload_step_tables`` writes them into the round's own
        buffers (``cp4_ix_vis{r}``/``cp4_blk{r}``/``cp4_ix_visb{r}``/``cp4_cmp_blocks{r}``), which is where
        every graph binds them. This method used to build them too, so each round wrote the same 33 MiB twice
        from two implementations of the same arithmetic -- and the slower of the two cost 0.43 s a round."""
        # NO `win_mask` / `comp_mask_r{1,2}` / `comp_pos` / `rope_pos` / `comp_gpos_r2`: no CP4 recipe declares
        # any of those names (the round's attention reads the slot table `win_slots`, and the compressed masks
        # are the ordinary fill's). They were built and uploaded every round -- ~2.6 MB, and `window_mask` /
        # `compressed_mask` return uint16 while `_cp4_upload_tables` cast to int32, so the uploads were 2x
        # their tables and `comp_mask_r2` wrote 1 MB past `cp4_comp_gpos_r2` into the ordinary step tables.
        out = {
            # the staging's slot tables (the attention's mask and its klen), a slice each
            "win_slots": win_slots(rnd, rank, heads),
            # the head's gather reads the owner's local column
            "owner_col": [rnd.owner.local % R],
        }
        for sl in range(rnd.n_slices):
            out[f"stage_rows.{sl}"] = stage_rows(rnd, rank, sl)
            # the COMPRESSOR store's rows, one table a ratio: the fill writes these for a plan row and a round
            # runs no fill, so every compressed store wrote staging row 0 of its pair (the whole seam read one
            # entry repeated). Padded entries are -1, so a padded group's pooled garbage is never stored.
            for r in (1, 2):
                out[f"comp_store_r{r}.{sl}"] = comp_store_rows(rnd, sl, r, rank)
        return out


ACTIVATIONS = (
    "x",            # 3 x (tp, hc * hidden) f32, per-slice addressable
    "pre_mix",      # (tp, hc) f32 per slice
    "attn_hc_pre",  # (tp, hc) f32 per slice
    "attn_hc_post", # (tp, hc) f32 per slice
    "attn_hc_comb", # (tp, hc * hc) f32 per slice
    "p_attn",       # 2 x (hidden, tp) f32
    "p_ffn",        # 2 x (hidden, tp) f32
    "rt",           # (64, tp) f32
    "q_all",        # (tp, heads, head_dim) bf16 per slice
    "o_out",        # (tp, heads, head_dim) f32 per slice
    "win_src",      # 4 x WIN_RING rows of the window gather
    "win_lin",      # the linear window staging of one layer
    "comp_send",    # (tp, kv) bf16
    "idxk_send",    # (tp, index_head_dim) bf16
    "comp_slots",   # 2 x (tp, 2) i32
    "win_prev_src", "win_prev_dst", "win_shift_src", "win_shift_dst",
    "win_ring_src", "win_ring_dst",
    "moe_x",        # (4 * tp, hidden) f8
    "moe_xs",       # (4 * tp,) f32
    "moe_ids",      # (4 * tp, top) i32
    "moe_wts",      # (4 * tp, top) f32
    "moe_acc",      # (4 * tp, hidden) bf16
    "moe_send",     # (4 * tp, hidden) bf16
    "moe_pack",     # one rank's packed MoE all-gather payload (tokens + scales + ids + weights)
    "moe_gather",   # its rank-major receive buffer (4 x moe_pack)
    "moe_recv",     # (tp, hidden) bf16
    "sh",           # (tp, hidden) bf16 per slice, the shared expert's product
    "sh_s",         # (tp,) f32
    "moe_identity", # (top, tp) i32, the combine's trivial route table
    "moe_one",      # (hidden, experts) f32 ones, the combine's row factor
    "moe_one_s",    # (tp,) f32 ones, the combine's activation scale
)


# ------------------------------------------------------------------ the round's section plan
@dataclass(frozen=True, slots=True)
class Section:
    """One section of the CP4 round's native program."""

    name: str
    kind: str
    """``embed``, ``engram``, ``seam``, ``attn``, ``route``, ``moe_ag``, ``moe``, ``moe_rs``,
    ``combine``, ``head``"""
    layer: int
    slice: int
    """the local slice, or -1 for a section that spans them all"""
    collectives: tuple[str, ...] = ()
    """the collectives this section issues, in order"""


def round_sections(rnd: Round, cfg, layers: int, *, engram_layers=(), kv_sources=None,
                   index_sources=(), dense=False) -> list[Section]:
    """The CP4 round's section order, layer-outer and slice-inner.

    This is the design's spine and the only place it is written down; ``native.py`` builds the program from
    it and the tests compare the built program against it. The order is the reference's
    (``run_prefill_cp4_round``):

    1. ``embed`` for the rank's own tokens, once, before layer 0;
    2. per layer: ``engram`` (its two layers) and then ONE ``seam`` — the KV-source compressed and index
       gathers, the ratio-2 state broadcast and the 176-row window gather (the compressed rows must exist
       before any local query reads them). Then per slice: the pre-slice ``win copy``, ``attn`` with no
       collective, and ``route`` (the shared expert and the router) with no collective;
    3. per layer, once: ``moe_ag`` (ONE global all-gather of the packed route tables), ``moe`` (the global
       tiles), ``moe_rs``
       (one reduce-scatter), ``combine`` (shared expert + routed + the post-FFN residual) per slice;
    4. after the last layer: ``head`` for the owner's last real column.

    The three properties the tests pin: attention and the shared expert issue no collective; the window
    gather precedes the attention of the slice that reads it; the reduce-scatter follows every tile of the
    MoE and precedes the combine that consumes it.
    """
    kv = kv_source_layers(cfg, layers) if kv_sources is None else tuple(kv_sources)
    out: list[Section] = [Section("embed", "embed", -1, -1)]
    for li in range(layers):
        if li in engram_layers:
            out.append(Section(f"layer {li} engram", "engram", li, -1))
        seam: list[str] = []
        if li in kv:
            # one gather: Wright's history block interleaves the latent page and its index page
            seam.append("allgather:compressed")
        seam.append("allgather:window")
        out.append(Section(f"layer {li} seam", "seam", li, -1, tuple(seam)))
        for sl in range(rnd.n_slices):
            out.append(Section(f"layer {li} win copy {sl}", "win_copy", li, sl))
            out.append(Section(f"layer {li} attn {sl}", "attn", li, sl))
            out.append(Section(f"layer {li} route {sl}", "route", li, sl))
        # ONE gather, not four: the tokens (fp8), their scales (f32) and the two route tables (i32) are
        # packed into one 5,771,264-byte payload a rank, gathered once, and unpacked into the same four
        # buffers the routed MoE reads -- byte-identical destinations, 160 -> 40 all-gathers a round.
        out.append(
            Section(
                f"layer {li} moe_ag",
                "moe_ag",
                li,
                -1,
                ("allgather:moe_all",),
            )
        )
        out.append(Section(f"layer {li} moe", "moe", li, -1))
        out.append(
            Section(f"layer {li} moe_rs", "moe_rs", li, -1, ("reduce_scatter:moe_out",))
        )
        for sl in range(rnd.n_slices):
            out.append(Section(f"layer {li} combine {sl}", "combine", li, sl))
    # the head: the owner's last real column is broadcast to every rank (three tensors: the residual's
    # streams, the ffn partial and the coefficients), the head runs on that one column, and its vocabulary
    # slice is all-gathered into the compact buffer the sampler reads
    out.append(
        Section(
            "head",
            "head",
            -1,
            -1,
            (
                "broadcast:last_x",
                "broadcast:last_p",
                "broadcast:last_c",
                "allgather:logits",
            ),
        )
    )
    return out


def section_collectives(sections: list[Section]) -> list[str]:
    return [c for s in sections for c in s.collectives]


# ------------------------------------------------------------------ the CP4 selection
def debug_disabled(env: str | None) -> bool:
    """Whether the DEBUG switch turns the CP4 prefill OFF for this process.

    ``DEBUG_DISABLE_RESIN_DS41_CP4`` is the only switch: unset, empty or ``0`` runs the production CP4 prefill (a
    four-rank DSv4.1 process, the shipping shape); ``1``/``on``/``yes``/``true`` runs the ordinary full-layer TP4
    path instead, for an A/B; any other value is refused rather than guessed at.

    A STRICT SWITCH, same style as the positive one it replaces: an unreadable value is an error, never a silent
    default, because the failure mode of guessing here is a measurement of the wrong implementation labelled as
    the product's.
    """
    if env in (None, "", "0"):
        return False
    if env not in ("1", "on", "yes", "true"):
        raise Cp4GeometryError(
            f"{DISABLE_ENV}={env!r} is not a switch: unset it (or set 0) for the production CP4 prefill, "
            "or set 1 to run the ordinary path deliberately"
        )
    return True


def check_legacy_switch(value: str | None) -> None:
    """Refuse the RETIRED positive switch ``RESIN_DS41_CP4`` when it asks for the ordinary path.

    CP4 is the default on four ranks now, so ``RESIN_DS41_CP4`` is not a switch any more. Its OFF spellings are
    the dangerous ones: a launcher or environment that sets ``RESIN_DS41_CP4=0`` believes it turned CP4 off, and
    since CP4 is on by default, silently accepting that would run the prefill the caller meant to avoid. That is
    the exact shape of the trap this project hit (an arm whose enabling variable was unset by a later line
    reported the other arm's result as its own), so the off spellings raise with the replacement named.

    An ON spelling is a harmless no-op: it asks for what the process already does, so a stale script that sets it
    keeps working. Anything else is not a value this check can classify, so it is left to the caller's own
    reading of ``DEBUG_DISABLE_RESIN_DS41_CP4``.
    """
    if not value:
        return
    lowered = value.strip().lower()
    if lowered in ("0", "off", "no", "false"):
        raise Cp4GeometryError(
            f"RESIN_DS41_CP4={value!r} asks for the ordinary full-layer path, but CP4 is the default prefill on "
            f"{RANKS} ranks (the switch was retired). Set {DISABLE_ENV}=1 to run the ordinary path deliberately, "
            "or unset RESIN_DS41_CP4 for the production prefill"
        )


def enabled(
    nranks: int,
    env: str | None = None,
    legacy: str | None = None,
    *,
    env_of=None,
) -> bool:
    """Whether this process runs the CP4 prefill: it is the DEFAULT on a four-rank DSv4.1 process, and the
    debug switch turns it off.

    ``env`` is ``DEBUG_DISABLE_RESIN_DS41_CP4``'s value and ``legacy`` is the retired ``RESIN_DS41_CP4``'s; when
    either is None the caller's ``env_of`` (default: ``os.environ.get``) is asked for it, so a caller can hand
    over a mapping and a test can hand over nothing. A process that is not the four-rank shipping shape never
    runs CP4 -- the design is four ranks and the ordinary path is what every other shape does.
    """
    if env_of is None:
        import os as _os

        env_of = _os.environ.get
    if env is None:
        env = env_of(DISABLE_ENV)
    if legacy is None:
        legacy = env_of("RESIN_DS41_CP4")
    if nranks != RANKS:
        return False
    # the retired switch only misleads on the four-rank shape CP4 defaults on; an eight-rank process runs the
    # ordinary path either way, so a stale `RESIN_DS41_CP4=0` there is a harmless no-op
    check_legacy_switch(legacy)
    return not debug_disabled(env)


def row_tokens(tp: int, ranks: int = RANKS) -> int:
    """The tokens one round -- one Engine prefill row -- covers: ``ranks * tp``.

    This is also the write span the cache layout must allow: the Engine caps a prefill row at the window
    group's ``max_write_tokens``, so a layout built with a shorter span splits every round into rows the CP4
    path cannot carry as rounds (and the ordinary path carries instead, at its own bucket width).
    """
    return ranks * tp


def round_tps(model) -> tuple[int, ...]:
    """The round geometries a model's process can run: its ``cp4_round_tps``, else the one ``cp4_tp``.

    ONE SOURCE for the runner, the gate scripts and the tests: a model that names its geometries (the serving
    ``DeepSeekV41Gaudi`` names ``ROUND_TPS`` filtered to what it built) routes rows across them, and a stub
    that names only ``cp4_tp`` routes with that one -- so the single-geometry tests keep asking the question
    they were written to ask.
    """
    tps = getattr(model, "cp4_round_tps", None)
    if tps:
        return tuple(int(t) for t in tps)
    return (int(getattr(model, "cp4_tp", TP)),)


def route_tp(length: int, tps, ranks: int = RANKS) -> int:
    """The geometry a row of ``length`` tokens takes from ``tps``: the SMALLEST round that holds it.

    A row that FITS a 2,048-token round takes ``tp = 512`` (no padding at all when it is 2,048 long); a longer
    row keeps the 4,096-token round. A row longer than every round takes the widest, which ``plan_route`` then
    refuses as a chunking bug -- never a silent truncation.
    """
    choices = sorted(int(t) for t in tps)
    if not choices:
        raise Cp4GeometryError("no CP4 round geometry to route a row to")
    for t in choices:
        if row_tokens(t, ranks) >= length:
            return t
    return choices[-1]


def min_prompt(cfg, tp: int, ranks: int = RANKS, ordinary_max: int | None = None) -> int:
    """The shortest prompt CP4 serves.

    With ``ordinary_max`` (i.e. the ordinary full-layer path is available at all) the floor is
    ``CP4_MIN_TOKENS``: the policy threshold, so a prompt at or above it takes CP4 and one below it keeps the
    ordinary path. The value of ``ordinary_max`` no longer sets the floor -- it is the CAPABILITY fact (the
    ordinary path exists), and ``CP4_MIN_TOKENS`` is the POLICY one. Two quantities, two names.

    This is the PROMPT-level floor. A ROW of such a prompt is a round only if it is at least
    ``CP4_MIN_ROUND_TOKENS`` long; a shorter row is an allowed tail (``plan_route``). At the current policy
    values both floors are 2,048, so a prompt of exactly 2,048 tokens is one padded round.

    Without ``ordinary_max`` the ordinary path is not an option at all and the shortest prompt is one whole
    round (used by the harness and by tests that exercise the round in isolation).
    """
    if ordinary_max is None:
        return row_tokens(tp, ranks)
    return max(CP4_MIN_TOKENS, MIN_ROUND_TOKENS)


def selected(
    enabled: bool,
    tp: int,
    prompt_tokens: int,
    ranks: int = RANKS,
    ordinary_max: int | None = None,
) -> bool:
    """Whether a prefill of ``prompt_tokens`` takes CP4, given whether CP4 is on for this process.

    The first argument is the boolean ``cp4_enabled`` (see ``enabled``), not an environment string: CP4 is the
    DEFAULT prefill on four ranks, and a prompt shorter than ``CP4_MIN_TOKENS`` takes the ordinary path (policy:
    it is faster there)."""
    if not enabled:
        return False
    if tp not in TP_CHOICES:
        raise Cp4GeometryError(f"the CP4 round's tokens per rank is {tp}, not one of {TP_CHOICES}")
    return prompt_tokens >= min_prompt(None, tp, ranks, ordinary_max)


def plan_route(
    tp,
    ranks: int,
    ordinary_max: int | None,
    rows: int,
    starts,
    lengths,
):
    """Where a PREFILL plan goes in a CP4 process: ``(round, refusal)``.

    ``tp`` is the process's round geometry: ONE ``tp`` (the single-geometry question the tests ask) or a tuple
    of them (``ROUND_TPS``, what the runner passes), in which case each row takes ``route_tp``'s geometry --
    the smallest round that holds it, so a 2,048-token row is one unpadded ``tp = 512`` round and a longer row
    keeps ``tp = 1024``.

    ``(round, None)``   serve this round.
    ``(None, None)``    the ordinary full-layer path. Two cases, and BOTH are correct rather than a
                        fallback: SELECTION (the row's prompt ends below ``CP4_MIN_TOKENS``, so
                        the ordinary path is the cheaper one) and an ALLOWED TAIL (a row shorter than
                        ``CP4_MIN_ROUND_TOKENS``, where a padded round -- always a full round in shape --
                        costs more than the ordinary path, or shorter than the round's window ring, which
                        cannot be padded at all).
    ``(None, reason)``  refuse. This is the one case that was a silent delegation: a row that SHOULD
                        have been served by CP4 and was not.

    The invariant, stated so it can be falsified: **a prefill row of at least
    ``max(MIN_ROUND_TOKENS, CP4_MIN_ROUND_TOKENS)`` real tokens whose prompt is at least
    ``CP4_MIN_TOKENS`` long is served by CP4; if CP4 cannot serve it, the engine raises.** A row is "served by
    CP4" exactly when ``plan_round`` returns a round for it with ``n_real == its length`` -- so the refusal
    condition is ``length >= CP4_MIN_ROUND_TOKENS and not served``, never "this row is short".

    One derivation, shared with the planner: this calls ``selected`` and ``plan_round`` and returns
    ``plan_round``'s own ``Round``, so the caller does not re-derive it.
    """
    tps = (tp,) if isinstance(tp, int) else tuple(int(t) for t in tp)
    if not tps:
        raise Cp4GeometryError("no CP4 round geometry to route a row to")
    for t in tps:
        if t not in TP_CHOICES:
            raise Cp4GeometryError(f"the CP4 round's tokens per rank is {t}, not one of {TP_CHOICES}")
    starts = [int(v) for v in starts]
    lengths = [int(v) for v in lengths]
    if rows != len(starts) or rows != len(lengths):
        raise Cp4GeometryError(
            f"a plan of {rows} rows with {len(starts)} starts and {len(lengths)} lengths"
        )
    rounds = []
    for start, length in zip(starts, lengths):
        end = start + length
        if not selected(True, max(tps), end, ranks, ordinary_max):
            # SELECTION: below the policy threshold (the ordinary path's own width).
            rounds.append(None)
            continue
        if length < CP4_MIN_ROUND_TOKENS:
            # AN ALLOWED TAIL BY POLICY: `selected` said this row's prompt is above the ordinary path's
            # width, but a row this short is cheaper on the ordinary path than in a padded round, which is
            # a whole round in shape whatever its real length (`CP4_MIN_ROUND_TOKENS`). The ordinary path
            # serves it with the KV and the Engram Context the rounds before it wrote.
            rounds.append(None)
            continue
        # THE ROW'S OWN GEOMETRY: the smallest round in `tps` that holds it. With `ROUND_TPS` a 2,048-token
        # row is one unpadded tp=512 round; a longer row keeps tp=1024; a row longer than every round takes
        # the widest, whose `n_real` is then short of the row and the refusal below names it.
        rnd = plan_round(route_tp(length, tps, ranks), start, end, ranks)
        if rnd is not None and rnd.n_real != length:
            return None, (
                f"the round this row plans has n_real={rnd.n_real} but the row is {length} tokens "
                f"(start {start}, prompt end {end}, round span {max(row_tokens(t, ranks) for t in tps)}): "
                f"a row longer than one round is more than a round, and the Engine caps a prefill row at "
                f"the round's span (prefill_chunk_size). This is a chunking bug, not a short row."
            )
        # `rnd is None` here means `end - start < MIN_ROUND_TOKENS`: an ALLOWED TAIL by the GEOMETRY (the
        # row is shorter than the window ring, so it cannot be padded). The policy floor above already took
        # every row shorter than CP4_MIN_ROUND_TOKENS.
        rounds.append(rnd)
    carriers = [i for i, rnd in enumerate(rounds) if rnd is not None]
    if not carriers:
        return None, None
    if rows != 1:
        detail = ", ".join(
            f"row {i} (start {starts[i]}, {lengths[i]} tokens, n_real {rounds[i].n_real})"
            for i in carriers
        )
        return None, (
            f"a CP4 round is ONE row and this prefill plan has {rows} rows, of which {detail} "
            f"is/are whole rounds. The round's program is built from one (start_pos, n_real) pair, so "
            f"its tables, its owner and its single logit column are row 0's and every other row would "
            f"be served row 0's token. The scheduler must admit ONE row per prefill step in a CP4 "
            f"process (RunnerConfig.prefill_rows_per_step=1); this plan means it did not."
        )
    return rounds[0], None
