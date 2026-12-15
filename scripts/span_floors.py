"""Declared floors: the bytes a recipe family must move, and the regime that binds it.

Every entry states its derivation in one line, so a number can be re-checked rather than trusted. The floor is
**bytes divided by the full envelope at any tile size** — a span that misses it is above floor, and a small
tile is a finding to fix, not an allowance to make. The envelope figures are the manual's (ch 1, MEASURED at
≥16 MB DMA / ≥134 MB TPC); using them on a 5 MB tile is deliberate: it makes the small-tile penalty visible
as a ratio instead of hiding it as a caveat.

Regime: ``tpc`` (TPC stream: gather / dequant / elementwise), ``dma`` (DMA stream: copies and the MME's
operand fetch) or ``flops`` (MME matmul). A matmul judged
against a byte floor would look infinitely good and a gather against a FLOP floor infinitely bad, so a family
must say which binds it. ``None`` means the formula is not derivable from the recipe name alone — the span is
reported without a ratio rather than with a wrong one.

Usage from the timeline tool: ``family(name)`` groups, ``floor(name)`` gives ``(bytes, regime, derivation)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

# DeepSeek-V4.1-Flash text config (config.json), and the split we run.
HIDDEN = 5120
MOE_INTER = 2304
LAYERS = 40
EXPERTS = 384
TOP = 6
ENGRAM_HEADS = 8
ENGRAM_HEAD_DIM = 256
CARDS = 4

# Envelope bandwidth, bytes/s (manual ch 1: TPC stream ≈ 2147 GB/s at ≥134 MB, DMA ≈ 1776 GB/s at 16–64 MB).
TPC_BYTES_PER_S = 2147e9
DMA_BYTES_PER_S = 1776e9


def _t(name: str) -> int:
    """The token count a recipe name carries (``_T2048``), or 0 when it names none."""
    found = re.search(r"_T(\d+)", name)
    return int(found.group(1)) if found else 0


@dataclass(frozen=True)
class Floor:
    """One family's floor: what it must move, which resource binds it, and why."""

    regime: str
    """``tpc`` (TPC stream), ``dma`` (DMA stream) or ``flops`` (MME)."""
    bytes_of: Callable[[str], float] | None
    derivation: str


def _embed_bytes(name: str) -> float:
    # out is (T, hidden) bf16; the table rows it reads are the same size
    t = _t(name)
    return 2.0 * t * HIDDEN * 2


def _engram_bytes(name: str) -> float:
    # out is (T, engram_heads, engram_head_dim) f32; the gather itself is host-side
    t = _t(name)
    return float(t * ENGRAM_HEADS * ENGRAM_HEAD_DIM * 4)


def _ffn_paged_bytes(name: str) -> float:
    # every routed expert is touched once per chunk (T*top slots over 384 experts ≥ 1 row each), so the MoE
    # reads the whole per-card expert set: 384 x 3 x 5120 x 2304 params, fp4 (0.5 B), over 4 cards, one layer
    per_layer = EXPERTS * 3 * HIDDEN * MOE_INTER * 0.5 / CARDS
    return per_layer


HEAD_DIM = 512
HEADS = 64
# layers.py: the unified 640-key stream is TWO blocks at their natural sizes -- one WINDOW block of
# ATTN_WIN_BLK = 128 keys (fp8 window latents) and one listed block of ATTN_LIST_BLK = 512 keys (fp4 compressed
# latents). The block count is the recipe's cost (one accumulator round-trip and one serialized
# gather->dequant->QK->softmax->PV->acc step per block), not the keys per block.
ATTN_WIN_BLK = 128
ATTN_LIST_BLK = 512
ATTN_BLOCKS = 2
ATTN_ONE_KEYS = 640
"""The ONE-SHOT block's key count (WINDOW 128 + INDEX_TOP 512): one gather, one mixed dequant, one QK, one
online (a global max), one PV, fin reading the fresh PV output as the accumulator -- no init, no acc. The
recipe name carries `_O1`."""


def _attn_out_tile_bytes(name: str) -> float:
    # one launch runs the whole 2-block online softmax over one query tile of Q columns. Per block:
    #   ks_blk (D,B,Q) bf16 written by the gather and read by both gemms  -> 3*D*B*Q*2
    #   sc     (B,nh,Q) f32  written by the QK gemm, read by online       -> 2*B*nh*Q*4
    #   P      (B,nh,Q) bf16 written by online, read by the PV gemm       -> 2*B*nh*Q*2
    #   pv     (D,nh,Q) f32  written by the PV gemm, read by acc          -> 2*D*nh*Q*4
    #   acc_o  (D,nh,Q) f32  read and written by acc                      -> 2*D*nh*Q*4
    # then fin reads the last acc_o and writes o_tile, both (D,nh,Q) f32  -> 2*D*nh*Q*4
    # the shipping geometry is Q=ATTN_TILE_Q; a name without it (a grading label, not a recipe) gets the
    # shipping value
    found = re.search(r"_Q(\d+)_B\d+_A", name)
    q = int(found.group(1)) if found else 128
    if "_O1" in name:
        return _attn_out_tile_bytes_oneblock(q)

    def block(b: int) -> float:
        return (
            3 * HEAD_DIM * b * q * 2
            + 2 * b * HEADS * q * 4
            + 2 * b * HEADS * q * 2
            + 2 * HEAD_DIM * HEADS * q * 4
            + 2 * HEAD_DIM * HEADS * q * 4
        )

    return block(ATTN_WIN_BLK) + block(ATTN_LIST_BLK) + 2 * HEAD_DIM * HEADS * q * 4


def _attn_out_tile_bytes_oneblock(q: int) -> float:
    """The ONE-SHOT 640-key block (graph name suffix `_O1`): one launch over one query tile of Q columns.
    One gather + one mixed dequant producing the key slab (written once, read by both GEMMs), the staging
    slab written by the gather and read by the dequant, one QK, one online, one PV (written once, read by
    fin), fin writes o_tile. No init and no per-block acc_o."""
    b = ATTN_ONE_KEYS
    ks = 3 * HEAD_DIM * b * q * 2
    staging = 2 * ((HEAD_DIM + 4) * ATTN_WIN_BLK * q + (HEAD_DIM // 2 + 32) * ATTN_LIST_BLK * q)
    sc = 2 * b * HEADS * q * 4
    p = 2 * b * HEADS * q * 2
    pv = 2 * HEAD_DIM * HEADS * q * 4
    out = HEAD_DIM * HEADS * q * 4
    return ks + staging + sc + p + pv + out


def _attn_out_tile_bytes_5block(name: str) -> float:
    """The geometry this replaced: five blocks of 128 keys (1 window + 4 listed). Kept so a test can assert the
    new geometry strictly moves less, per launch, at the same Q -- the change is a byte/step reduction, not a
    relabelling."""
    found = re.search(r"_Q(\d+)_B\d+_A", name)
    q = int(found.group(1)) if found else 128
    per_block = (
        3 * HEAD_DIM * 128 * q * 2
        + 2 * 128 * HEADS * q * 4
        + 2 * 128 * HEADS * q * 2
        + 2 * HEAD_DIM * HEADS * q * 4
        + 2 * HEAD_DIM * HEADS * q * 4
    )
    return 5 * per_block + 2 * HEAD_DIM * HEADS * q * 4


def _attn_out_wo_bytes(name: str) -> float:
    # the output projection over the full T: read the tiles' inverse-roped o_out (D, nh*T) f32, wo_a per
    # group to (o_lora, T) f32 (written and read), wo_b to this rank's (hidden, T) bf16 partial
    t = _t(name)
    o_lora = 1024
    return HEAD_DIM * HEADS * t * 4 + 2 * o_lora * t * 4 + HIDDEN * t * 2


FLOORS: dict[str, Floor] = {
    "glm_embed": Floor(
        "tpc",
        _embed_bytes,
        "out (T, 5120) bf16 written + the same bytes of table rows read = 2*T*5120*2",
    ),
    "ds41_engram": Floor(
        "tpc",
        _engram_bytes,
        "out (T, 8 heads, 256) f32 written = T*8*256*4; the gather is host-side and not in this recipe",
    ),
    "ds41_ffn_paged": Floor(
        "dma",
        _ffn_paged_bytes,
        "all 384 routed experts touched per chunk: 384*3*5120*2304 params at 0.5 B (fp4) over 4 cards, "
        "one layer; T does not change it above T*top/384 >= 1 row per expert",
    ),
    "ds41_attn_out_tile": Floor(
        "tpc",
        _attn_out_tile_bytes,
        "two online-softmax blocks (128-key window + 512-key listed), each ks_blk(3x) + sc(2x) + P(2x) + "
        "pv(2x) + acc_o(2x) in D=512, nh=64, then fin reads acc_o and writes o_tile; dominated by the gathered "
        "bf16 ks_blk slab, whose 3 passes are the term the OneCat-shaped wide GEMM removes. The one-shot "
        "variant (name suffix `_O1`) is one 640-key block: ks(3x) + the mixed staging (2x, window fp8+scale "
        "and listed fp4+scales) + sc(2x) + P(2x) + pv(2x) + o_tile, no init and no acc_o",
    ),
    "ds41_attn_out_wo": Floor(
        "tpc",
        _attn_out_wo_bytes,
        "read o_out (D, nh*T) f32 + wo_a (o_lora, T) f32 written and read + wo_b (hidden, T) bf16 written",
    ),
    # No formula derivable from the recipe name alone: the attention path's per-pass KV and activation
    # shapes, and the indexer's key counts, are not in the name. Listed so their silence is visible.
    "ds41_attn_pre": Floor("tpc", None, "UNKNOWN: per-pass q/k/v and KV shapes not in the name"),
    "ds41_attn_win": Floor("tpc", None, "UNKNOWN: window slot geometry not in the name"),
    "ds41_attn_out": Floor("tpc", None, "UNKNOWN: listed-latent gather shapes not in the name"),
    "ds41_ix_chain": Floor("tpc", None, "UNKNOWN: indexer key counts and tile census not in the name"),
    "ds41_ix_gslot": Floor("tpc", None, "UNKNOWN: slot geometry not in the name"),
    "glm_sample": Floor("flops", None, "UNKNOWN: sampler work is not a bandwidth span"),
}

# Longest name first, so ``ds41_attn_out_tile`` is matched before ``ds41_attn_out``.
_FAMILIES = sorted(FLOORS, key=len, reverse=True)


def family(name: str) -> str:
    """The floor-table family of a recipe name (``ds41_ffn_paged_T2048`` -> ``ds41_ffn_paged``)."""
    for candidate in _FAMILIES:
        if name.startswith(candidate):
            return candidate
    return name


def floor(name: str) -> tuple[float, str, float] | None:
    """``(bytes, regime, envelope_bytes_per_s)`` for a recipe, or None when no floor is declared."""
    entry = FLOORS.get(family(name))
    if entry is None or entry.bytes_of is None:
        return None
    rate = {"tpc": TPC_BYTES_PER_S, "dma": DMA_BYTES_PER_S}.get(entry.regime, DMA_BYTES_PER_S)
    return entry.bytes_of(name), entry.regime, rate


def derivation(name: str) -> str:
    entry = FLOORS.get(family(name))
    return entry.derivation if entry else "no floor declared"
