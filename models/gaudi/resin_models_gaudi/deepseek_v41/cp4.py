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
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
COMP_STATE_LEN = 64
"""rows of the ratio-2 compressor state the seam broadcasts (the reference's ``kCompStateLen``)"""
IDX_HEAD_DIM = 128
RANKS = 4
TP_CHOICES = (1024, 2048, 4096)
MAX_TP = TP_CHOICES[-1]
MIN_ROUND_TOKENS = WIN_RING
"""the reference refuses a padded round shorter than its window ring (``run_prefill_cp4_round``)"""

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
    def cross_slice_tail(self) -> bool:
        """the owner's slice holds fewer than 176 real rows, so its ring tail reaches into the slice before"""
        return self.is_padded and self.owner.slice_real < WIN_RING

    @property
    def need_prev_tail(self) -> int:
        return WIN_RING - self.owner.slice_real if self.cross_slice_tail else 0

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
    """The round of ``prompt_tokens`` left at ``start_pos``, or None when CP4 cannot carry it.

    A round is always a whole ``4 * tp`` global token range: the ranks' collective shapes are fixed, so the
    last round of a prompt is *padded* and only its real rows produce state. A tail shorter than the window
    ring cannot be padded (the round-ending ring would reach before the round), so it goes back to the
    ordinary full-layer path -- which is also what serves every prompt below one round.
    """
    round_tokens = ranks * tp
    if prompt_tokens < round_tokens:
        return None  # CP4 is selected per prompt, not per round: a short prompt is the ordinary path
    remaining = prompt_tokens - start_pos
    if remaining < MIN_ROUND_TOKENS:
        return None
    return Round(tp, start_pos, min(remaining, round_tokens), ranks)


# ------------------------------------------------------------------ the window seam
@dataclass(frozen=True, slots=True)
class IndexCopy:
    """A gather/scatter of rows: ``count`` entries, ``src[k] -> dst[k]``, -1 meaning "no row"."""

    src: tuple[int, ...]
    dst: tuple[int, ...]

    @property
    def count(self) -> int:
        return sum(1 for s in self.src if s >= 0)


def window_prior(start_pos: int, ring: int = WIN_RING) -> IndexCopy:
    """Rank 0's slice 0 from the previous round: the last ``min(start_pos, 128)`` positions out of its own
    per-layer window ring (``ring_row = position % 176``), placed at the top of the linear window."""
    n = min(start_pos, WINDOW)
    src, dst = [], []
    for k in range(n):
        position = start_pos - n + k
        src.append(position % ring)
        dst.append(WINDOW - n + k)
    return IndexCopy(tuple(src), tuple(dst))


def window_prev(ring: int = WIN_RING) -> IndexCopy:
    """Rank ``r > 0``'s slice 0: rank ``r-1``'s last 128 rows out of the 176-row gather, into the linear
    window's bottom. The gather slot is ``(r-1) * 176 + (176 - 128) + k``."""
    off = ring - WINDOW
    return IndexCopy(tuple(range(off, ring)), tuple(range(WINDOW)))


def window_shift(slice_tokens: int = R) -> IndexCopy:
    """Slice ``sl > 0``: the previous local slice's last 128 rows, which the linear window already holds at
    ``[slice_tokens, slice_tokens + 128)``, shifted down into the window's bottom."""
    return IndexCopy(
        tuple(range(slice_tokens, slice_tokens + WINDOW)), tuple(range(WINDOW))
    )


def window_ring_store(real_end: int, ring: int = WIN_RING) -> IndexCopy:
    """The round-ending window tail, published by every rank: the owner's last 176 real rows into the
    per-layer ring at ``position % 176``."""
    base = real_end - ring
    return IndexCopy(
        tuple(range(ring)), tuple((base + k) % ring for k in range(ring))
    )


def window_tail_rows(rnd: Round) -> tuple[int, int]:
    """``(slice, real rows)`` of the rows the round publishes to the ring: the owner's last slice when the
    tail is whole, else the owner's slice plus what it borrows from the slice before it."""
    return rnd.owner.slice, rnd.owner.slice_real


@dataclass(frozen=True, slots=True)
class WindowSeam:
    """The 176-row window gather of one layer: what this rank sends, what it reads, and the pre-slice copy
    every slice makes before attention."""

    send_rows: int
    """rows this rank sends to the gather"""
    recv_slot: int
    """the gather slot this rank reads back (its predecessor's block)"""
    ring_slot: int
    """the gather slot whose 176 rows the round publishes to every rank's ring"""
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
            copies.append(window_prev(ring))
        elif rnd.start_pos > 0:
            copies.append(window_prior(rnd.start_pos, ring))
        else:
            copies.append(None)
    owner = rnd.owner
    return WindowSeam(
        send_rows=ring,
        recv_slot=max(0, rank - 1),
        ring_slot=owner.rank,
        copies=tuple(copies),
    )


def window_linear_slots(rnd: Round, rank: int, sl: int, row: int) -> tuple[int, int]:
    """The ``win_lin_slots`` record of a real row: ``(the linear window's row, unused)``. A row's key is
    written at ``128 + row``, i.e. after the 128 previous positions the seam placed at the bottom."""
    g = rank * rnd.tp + sl * R + row
    if g >= rnd.n_real:
        return -1, -1
    return WINDOW + row, 0


# ------------------------------------------------------------------ the masks
def window_mask(rnd: Round, rank: int) -> list[int]:
    """The window mask of every local row: ``WIN_BUF_CAP`` bf16 words per row, ``-inf`` where a key is not
    visible and ``0`` where it is. The reference's arithmetic, exactly (``run_prefill_cp4_round``):

    row ``r`` of slice ``sl`` at position ``p`` sits in query tile ``qt = r // 64``, whose key window starts
    at ``slice_start - 128 + qt*64``; key ``c`` of the tile is visible when ``c <= dr + 128`` and the
    absolute position is non-negative. A padded row admits column 0 alone, so its softmax stays finite.
    """
    out = [BF16_NEG_INF] * (rnd.tp * WIN_BUF_CAP)
    for sl in range(rnd.n_slices):
        slice_start = rnd.my_start(rank) + sl * R
        for r in range(R):
            row = sl * R + r
            g = rank * rnd.tp + row
            base = row * WIN_BUF_CAP
            if g >= rnd.n_real:
                out[base] = BF16_ZERO
                continue
            qt, dr = divmod(r, 64)
            base_k = slice_start - WINDOW + qt * 64
            for c in range(dr + 1, dr + WINDOW + 1):
                if base_k + c >= 0:
                    out[base + c] = BF16_ZERO
    return out


def compressed_mask(rnd: Round, rank: int, ratio: int) -> list[int]:
    """The compressed mask of every local row: the entries ``0 .. (p+1)//ratio`` are visible (clamped to
    ``COMP_TILE_W``). A padded row admits nothing; the caller masks it with the window's column 0."""
    out = [BF16_NEG_INF] * (rnd.tp * COMP_TILE_W)
    for sl in range(rnd.n_slices):
        for r in range(R):
            row = sl * R + r
            g = rank * rnd.tp + row
            if g >= rnd.n_real:
                continue
            pos = rnd.position(rank, sl, r)
            visible = min((pos + 1) // ratio, COMP_TILE_W)
            base = row * COMP_TILE_W
            for c in range(visible):
                out[base + c] = BF16_ZERO
    return out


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
    """One KV-source layer's compressed/index seam."""

    layer: int
    ratio: int
    rows_per_rank: int
    """compressed rows this rank produces"""
    dst_row: int
    """the pool row the gather starts at (``start_pos // ratio``)"""
    state_root: int
    """the rank the ratio-2 compressor state is broadcast from (the round's tail owner)"""
    broadcast_state: bool
    """whether this layer's state is broadcast at all (ratio 2 only)"""


def comp_seam(rnd: Round, layer: int, ratio: int) -> CompSeam:
    if ratio <= 0:
        raise Cp4GeometryError(f"layer {layer} has no compressed stream (ratio {ratio})")
    if rnd.tp % ratio:
        raise Cp4GeometryError(
            f"CP4 tp={rnd.tp} is not a whole number of ratio-{ratio} groups"
        )
    return CompSeam(
        layer=layer,
        ratio=ratio,
        rows_per_rank=rnd.tp // ratio,
        dst_row=rnd.start_pos // ratio,
        state_root=rnd.owner.rank,
        broadcast_state=ratio == 2,
    )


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
@dataclass(frozen=True, slots=True)
class Gathered:
    """One tensor the CP4 arena replicates: the TP4 shard stays for decode, so this is additive."""

    name: str
    """the graph's input name (``qb.w``, ``wo_a.w``, ...)"""
    elems: int
    """elements per rank's shard"""
    width: int
    """bytes per element"""

    @property
    def shard_bytes(self) -> int:
        return self.elems * self.width


def gathered_tensors(cfg, ranks: int = RANKS) -> tuple[Gathered, ...]:
    """The reference's gather list (``init_cp4_prefill_runtime``): unsharded qb_main (+scales), wo_a
    (+scales), wo_b (+scales), attn_sink, and the shared expert's w13/w2 (+scales). The *shard* sizes are
    Wright's own TP4 layout, so the gather is a bitwise move of what the load already produced.

    Per layer, per rank:
      ``qb.w``        (heads/ranks * head_dim, q_lora)          FP8
      ``qb.s``        (heads/ranks * head_dim,)                 F32 row scales
      ``wo_a.w``      (groups/ranks * o_lora, heads/groups*d)   FP8, groups/ranks of them
      ``wo_a.s``      (groups/ranks * o_lora,)                  F32
      ``wo_b.w``      (hidden, groups/ranks * o_lora)           FP8 columns
      ``wo_b.s``      (hidden,)                                 F32
      ``sh_w13.w``    (2 * shared_I / ranks, hidden)            FP8
      ``sh_w13.s``    (2 * shared_I / ranks,)                   F32
      ``sh_w2.w``     (hidden, shared_I / ranks)                FP8 columns
      ``sh_w2.s``     (hidden,)                                 F32
      ``attn_sink``   (heads/ranks,)                            F32
    """
    d, groups = cfg.head_dim, cfg.o_groups
    head_rows = cfg.num_attention_heads // ranks * d
    per_group_in = cfg.num_attention_heads // groups * d
    wo_a_rows = groups // ranks * cfg.o_lora_rank
    wo_b_cols = groups // ranks * cfg.o_lora_rank
    shared = cfg.n_shared_experts * cfg.moe_intermediate_size // ranks
    shared2 = 2 * shared
    return (
        Gathered("qb.w", head_rows * cfg.q_lora_rank, 1),
        Gathered("qb.s", head_rows, 4),
        Gathered("wo_a.w", wo_a_rows * per_group_in, 1),
        Gathered("wo_a.s", wo_a_rows, 4),
        Gathered("wo_b.w", cfg.hidden_size * wo_b_cols, 1),
        Gathered("wo_b.s", cfg.hidden_size, 4),
        Gathered("sh_w13.w", shared2 * cfg.hidden_size, 1),
        Gathered("sh_w13.s", shared2, 4),
        Gathered("sh_w2.w", cfg.hidden_size * shared, 1),
        Gathered("sh_w2.s", cfg.hidden_size, 4),
        Gathered("attn_sink", cfg.num_attention_heads // ranks, 4),
    )


def align_up(n: int, unit: int = 4096) -> int:
    return -(-n // unit) * unit


@dataclass(frozen=True, slots=True)
class LayerLayout:
    """One layer's block of the replicated arena: a byte offset per (tensor, shard)."""

    offsets: dict[str, int]
    """tensor name -> the byte offset of its first shard's block (``4 * shard_bytes`` long)"""
    bytes: int


def layer_layout(cfg, ranks: int = RANKS) -> LayerLayout:
    """The per-layer arena layout: each tensor's four shard blocks contiguous, each tensor 4096-aligned.
    A gather writes rank ``r``'s shard at ``offsets[name] + r * shard_bytes``, which is what
    ``hcclAllGather`` does natively, so no repacking happens anywhere."""
    offsets: dict[str, int] = {}
    cursor = 0
    for g in gathered_tensors(cfg, ranks):
        offsets[g.name] = cursor
        cursor = align_up(cursor + ranks * g.shard_bytes)
    return LayerLayout(offsets, cursor)


def arena_bytes(cfg, layers: int, ranks: int = RANKS) -> int:
    return layers * layer_layout(cfg, ranks).bytes


def gather_calls(cfg, layers: int, ranks: int = RANKS):
    """The gather schedule: ``[(layer, tensor name, offset in the layer block, shard bytes, width)]``, in
    the order the reference issues them. One ``all_gather`` per entry, writing into
    ``arena + layer * layer_bytes + offset``."""
    lay = layer_layout(cfg, ranks)
    out = []
    for layer in range(layers):
        for g in gathered_tensors(cfg, ranks):
            out.append((layer, g.name, lay.offsets[g.name], g.shard_bytes, g.width))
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

    @property
    def available(self) -> int:
        return self.free + self.reclaimed

    @property
    def needed(self) -> int:
        return self.weights + self.activations + self.slice_state + self.vision_over + self.margin

    @property
    def fits(self) -> bool:
        return self.available >= self.needed

    def refusal(self) -> str:
        gib = 1 << 30
        return (
            f"CP4 prefill does not fit and is refused by name: it needs {self.needed / gib:.2f} GiB "
            f"({self.weights / gib:.2f} replicated weights + {self.activations / gib:.2f} activations + "
            f"{self.slice_state / gib:.2f} slice state + {self.vision_over / gib:.2f} vision workspace + "
            f"{self.margin / gib:.2f} margin) and {self.available / gib:.2f} GiB is available "
            f"({self.free / gib:.2f} free + {self.reclaimed / gib:.2f} reclaimed). Unset RESIN_DS41_CP4, "
            "or fund the difference (the bounded index slab and the selected-column head are the two "
            "reclaims this design names); the KV pool, the context and the batch are not reduced."
        )

    def line(self) -> str:
        gib = 1 << 30
        return (
            f"CP4 admission: available {self.available / gib:.2f} GiB, needed {self.needed / gib:.2f} GiB "
            f"-> {'fits' if self.fits else 'REFUSED'}"
        )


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
    n += ranks * WIN_RING * (D + 64) * 2  # the 176-row window gather, 4 slots
    n += WIN_RING * H * 2 * 3  # the DSpark target staging
    n += m_loc * comp * 2 * 2  # compressed KV and index K send buffers
    n += m_loc * 2 * 4 * 2  # the ratio-1/2 slot tables
    n += 6 * 256 * 4  # the constant index tables
    # the global routed MoE
    n += m_all * H  # x fp8
    n += m_all * 4  # x scales
    n += m_all * cfg.num_experts_per_token * 4 * 2  # topk ids and weights
    n += m_all * H * 4  # the f32 accumulation
    n += m_all * H * 2  # the bf16 reduce-scatter send buffer
    n += m_all * H * 2  # the reduce-scatter receive buffer
    # the window and compressed masks of every local row
    n += m_loc * WIN_BUF_CAP * 2
    n += m_loc * COMP_TILE_W * 2 * 2
    return align_up(n)


def slice_state_bytes(cfg, tp: int) -> int:
    """The per-slice state Wright carries that the reference does not: the pre-mix/partial/coefficient
    tables of every slice, the indexer's row-chunked slab, and the logits of the round's last column."""
    H = cfg.hidden_size
    return align_up(
        tp * cfg.hc_mult * H * 4  # X per slice (already counted above; named here for the report)
        + tp * cfg.hc_mult * 4 * 4
        + 4 * 64 * tp
    )


def vision_over(workspace: int, vision_grid: int) -> int:
    """The vision tower's grid beyond the recipe workspace slot already counted: the tower and the largest
    recipe share ONE slot, so only the excess is additional."""
    return max(0, vision_grid - workspace)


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
    3. per layer, once: ``moe_ag`` (the four global all-gathers), ``moe`` (the global tiles), ``moe_rs``
       (one reduce-scatter), ``combine`` (shared expert + routed + the post-FFN residual) per slice;
    4. after the last layer: ``head`` for the owner's last real column.

    The three properties the tests pin: attention and the shared expert issue no collective; the window
    gather precedes the attention of the slice that reads it; the reduce-scatter follows every tile of the
    MoE and precedes the combine that consumes it.
    """
    kv = kv_source_layers(cfg, layers) if kv_sources is None else tuple(kv_sources)
    out: list[Section] = [Section("embed", "embed", -1, -1)]
    for li in range(layers):
        ratio = cfg.compress_ratios[li] if li < len(cfg.compress_ratios) else 0
        if li in engram_layers:
            out.append(Section(f"layer {li} engram", "engram", li, -1))
        seam: list[str] = []
        if li in kv:
            seam.append("allgather:compressed")
            seam.append("allgather:index")
            if ratio == 2:
                seam.append("broadcast:compressor_state")
        seam.append("allgather:window")
        out.append(Section(f"layer {li} seam", "seam", li, -1, tuple(seam)))
        for sl in range(rnd.n_slices):
            out.append(Section(f"layer {li} win copy {sl}", "win_copy", li, sl))
            out.append(Section(f"layer {li} attn {sl}", "attn", li, sl))
            out.append(Section(f"layer {li} route {sl}", "route", li, sl))
        out.append(
            Section(
                f"layer {li} moe_ag",
                "moe_ag",
                li,
                -1,
                (
                    "allgather:moe_tokens",
                    "allgather:moe_scales",
                    "allgather:moe_ids",
                    "allgather:moe_weights",
                ),
            )
        )
        out.append(Section(f"layer {li} moe", "moe", li, -1))
        out.append(
            Section(f"layer {li} moe_rs", "moe_rs", li, -1, ("reduce_scatter:moe_out",))
        )
        for sl in range(rnd.n_slices):
            out.append(Section(f"layer {li} combine {sl}", "combine", li, sl))
    out.append(Section("head", "head", -1, -1))
    return out


def section_collectives(sections: list[Section]) -> list[str]:
    return [c for s in sections for c in s.collectives]


# ------------------------------------------------------------------ the CP4 selection
def min_prompt(cfg, tp: int, ranks: int = RANKS) -> int:
    """The shortest prompt CP4 serves: one whole round."""
    return ranks * tp


def selected(env: str | None, tp: int, prompt_tokens: int, ranks: int = RANKS) -> bool:
    """Whether a prefill of ``prompt_tokens`` takes CP4. ``RESIN_DS41_CP4`` is the switch (unset: off, the
    ordinary full-layer TP4 path); a prompt shorter than one round takes the ordinary path regardless, and
    so does a value the design does not implement."""
    if env in (None, "", "0"):
        return False
    if env not in ("1", "on", "yes", "true"):
        raise Cp4GeometryError(
            f"RESIN_DS41_CP4={env!r} is not a switch: unset it for the ordinary path, or set 1 for CP4"
        )
    if tp not in TP_CHOICES:
        raise Cp4GeometryError(f"RESIN_DS41_CP4_TP={tp} is not one of {TP_CHOICES}")
    return prompt_tokens >= min_prompt(None, tp, ranks)
