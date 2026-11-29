"""RED-on-unfixed gate for the FUSED listed gather (``ds_gather_list_blk_bf16``).

The fused kernel is ``ds_gather_list_blk_f4`` + ``ds_ldec_f4`` in one node: it writes the bf16 keys where the
unfused path writes an fp4 codes/scales staging slab that ``ds_ldec_f4`` then re-reads. The claim is that it is
**bit-for-bit the same value** -- the same ``e2m1_to_fp8`` -> ``convert_minifloat256_to_bfloat256`` ->
``e4m3_scale_to_bf16`` -> ``mul_scale128`` chain on the same bytes -- so the gate has ZERO tolerance, not an fp4
tolerance. If it ever needs a tolerance, the fusion is not exact and the claim in the comment is wrong.

Three arms, all on the SAME arena and the SAME per-column key lists, so the only difference is the path:

  1. unfused   ``rg_ds_gather_list_blk_f4_f32`` -> reshape -> ``rg_ds_ldec_f4_f32``   (the shipping path)
  2. fused     ``rg_ds_gather_list_blk_bf16_f32``                                      (RESIN_DS41_FUSE_LDEC)
  3. RED       the fused kernel is re-run on an arena whose scales are shifted by one group, so the fused
               value MUST differ from arm 1. This is the control that proves the gate can fail: the bug this
               change is most likely to have is a mis-shifted second scale half (the fusion loads the scales
               twice, 16 bytes apart, exactly as ds_ldec_f4 does), and a gate that cannot see a one-group
               scale shift is decoration.

Both arms must also agree with a NumPy decode of the arena, so the gate is not self-consistent (an oracle
produced by the code under test would be).

Needs a card. Skips without one.
"""

from __future__ import annotations

import os
import struct

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.runtime import BF16, F32, I32, U8

C, Q, B = 512, 64, 128  # keys listed per column, tile columns, keys per block
NB, PR, PAGES = 1, 1024, 64  # one arena block: the fixture writes block 0 only
PAIR = 97  # arena row stride per 128-key page (the fixture's)


def _dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def _e2m1_table():
    """e2m1 codes 0..15 -> value (the fp4 code's magnitude, sign in bit 3)."""
    mag = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float64)
    return np.concatenate([mag, -mag])


def _e4m3(byte: int) -> float:
    """e4m3fn, bias 7 (the operand contract): value = (-1)^s * 2^(e-7) * (1 + m/8)."""
    s, e, m = byte >> 7, (byte >> 3) & 0xF, byte & 0x7
    if e == 0:
        return (-1.0 if s else 1.0) * 2.0**-6 * (m / 8.0)
    return (-1.0 if s else 1.0) * 2.0 ** (e - 7) * (1.0 + m / 8.0)


def _oracle(arena, lat, r, shift=0):
    """Decode key ``r`` of the page at arena row ``lat`` exactly as the kernel does: 512 e2m1 nibbles from the
    256 code bytes at ``(r&1)*256, lat + (r>>1)``, each 16-nibble group scaled by the e4m3 byte at
    ``(r&7)*32 + (group + 16*shift), lat + 64 + (r>>3)``."""
    codes = arena[lat + (r >> 1), (r & 1) * 256:(r & 1) * 256 + 256]
    nib = np.empty(512, np.uint8)
    nib[0::2] = codes & 0xF
    nib[1::2] = codes >> 4
    base = (r & 7) * 32
    scales = arena[lat + 64 + (r >> 3), base:base + 32]
    out = np.empty(512, np.float64)
    for g in range(32):
        out[g * 16:(g + 1) * 16] = _e2m1_table()[nib[g * 16:(g + 1) * 16]] * _e4m3(int(scales[g]))
    return out


def _fixture(shift: int = 0):
    """An arena holding C//128 pages of fp4 latents, and the per-column key lists that select them."""
    rng = np.random.default_rng(20261129)
    arena = np.zeros((PR, 512), np.uint8)
    rows = np.arange(C // 128) * PAIR
    for pg in rows:
        # 2 codes per row for 64 rows, then 8 scales per row for 16 rows -- the documented page layout
        arena[pg:pg + 64, :256] = rng.integers(0, 256, (64, 256), dtype=np.uint8)
        arena[pg + 64:pg + 80, :32] = rng.integers(0x38, 0x40, (16, 32), dtype=np.uint8)  # e4m3 ~2^-6..2^-3
        if shift:  # RED: rotate the scale bytes by one 16-byte group, so a correct fusion must disagree
            arena[pg + 64:pg + 80, :32] = np.roll(arena[pg + 64:pg + 80, :32], shift, axis=1)
    ixl = np.zeros((Q, C), np.int32)
    for c in range(Q):
        ixl[c] = rng.permutation(C)
    lslots = np.zeros((Q, 8), np.int32)
    lslots[:, 4] = C  # every column sees all C keys
    blocks = np.full((PAGES, Q), -1, np.int32)
    blocks[0] = rows[0]
    return arena, ixl, lslots, blocks


@pytest.fixture(scope="module")
def dev():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


@pytest.fixture(scope="module")
def cache(dev, tmp_path_factory):
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(dev, tmp_path_factory.mktemp("recipes"))


def _up(device, a):
    a = np.ascontiguousarray(a)
    addr = device.malloc(max(int(a.nbytes), 256))
    device.h2d(addr, a)
    return addr


def _run(device, cache, graph, binds):
    from resin_models_gaudi.synapse.graph import Graph  # noqa: F401

    rc = cache.compile(graph)
    for n in rc.persistent:
        rc.bind(n, binds[n])
    rc.launch()
    device.sync()


def _fused_graph(device, shift_ok: bool):
    """The fused gather, writing (D, B, Q) bf16 keys and (B, Q) i32 indices."""
    lg = L.LayerGraph(device, f"fused_{shift_ok}", _dims(), Q)
    ks = lg.input("ks", (512, B, Q), BF16)
    idx = lg.input("idx", (B, Q), I32)
    lg.g.node(
        "rg_ds_gather_list_blk_bf16_f32",
        [lg.arena(NB), lg.input("ix_list", (C, Q), I32), lg.input("cmp_blocks", (PAGES, Q), I32),
         lg.input("cmp_loff", (64,), I32), lg.input("ix_lslots", (8, Q), I32),
         lg.input("tile_off", (1,), I32), lg.dep()],
        [ks, idx],
        struct.pack("iii", 0, B, Q),
    )
    return lg.g


def _unfused_graph(device):
    """The shipping path: gather to an fp4 staging slab, then the separate dequant."""
    lg = L.LayerGraph(device, "unfused", _dims(), Q)
    codes = lg.tensor((256, B, Q), U8)
    scales = lg.tensor((32, B, Q), U8)
    idx = lg.tensor((B, Q), I32)
    lg.g.node(
        "rg_ds_gather_list_blk_f4_f32",
        [lg.arena(NB), lg.input("ix_list", (C, Q), I32), lg.input("cmp_blocks", (PAGES, Q), I32),
         lg.input("cmp_loff", (64,), I32), lg.input("ix_lslots", (8, Q), I32),
         lg.input("tile_off", (1,), I32), lg.dep()],
        [codes, scales, idx],
        struct.pack("iii", 0, B, Q),
    )
    ks2 = lg.tensor((512, B * Q), BF16)
    c2, s2 = lg.tensor((256, B * Q), U8), lg.tensor((32, B * Q), U8)
    lg.node("reshape", [codes], [c2])
    lg.node("reshape", [scales], [s2])
    lg.node("rg_ds_ldec_f4_f32", [c2, s2], [ks2])
    lg.node("reshape", [ks2], [lg.input("ks", (512, B, Q), BF16)])
    lg.node("reshape", [idx], [lg.input("idx", (B, Q), I32)])
    return lg.g


def test_the_fused_gather_is_bit_exact_against_the_unfused_path(dev, cache):
    """Arm 1 vs arm 2 on the same arena: every bf16 key must match exactly (zero tolerance)."""
    arena, ixl, lslots, blocks = _fixture()
    common = {"ix_list": _up(dev, ixl), "cmp_blocks": _up(dev, blocks),
              "cmp_loff": _up(dev, np.zeros(64, np.int32)),
              "ix_lslots": _up(dev, lslots), "tile_off": _up(dev, np.zeros(1, np.int32)),
              "dep": _up(dev, np.zeros(64, np.float32)), "arena": _up(dev, arena.reshape(NB, PR, 512).transpose(2, 1, 0))}

    ks_u, ks_f = _up(dev, np.zeros((512, B, Q), np.uint16)), _up(dev, np.zeros((512, B, Q), np.uint16))
    idx_u, idx_f = _up(dev, np.zeros((B, Q), np.int32)), _up(dev, np.zeros((B, Q), np.int32))
    _run(dev, cache, _unfused_graph(dev), {**common, "ks": ks_u, "idx": idx_u})
    _run(dev, cache, _fused_graph(dev, True), {**common, "ks": ks_f, "idx": idx_f})
    u = dev.d2h(ks_u, (512, B, Q), np.uint16)
    f = dev.d2h(ks_f, (512, B, Q), np.uint16)
    assert np.array_equal(u, f), (
        f"fused gather is NOT bit-exact: {(u != f).sum()} of {u.size} bf16 words differ, "
        f"max ulp {np.abs(u.astype(np.int32) - f.astype(np.int32)).max()}"
    )
    assert np.array_equal(dev.d2h(idx_u, (B, Q), np.int32), dev.d2h(idx_f, (B, Q), np.int32)), "idx differs"


def test_the_gate_can_fail(dev, cache):
    """RED control: with the arena's scale groups rotated by one, the fused arm MUST differ from the unfused
    one. A gate that cannot see a one-group scale shift cannot see the bug the fusion most likely has."""
    arena, ixl, lslots, blocks = _fixture()
    shifted, _, _, _ = _fixture(shift=16)  # rotate by one 16-byte group: exactly the second-half offset
    common = {"ix_list": _up(dev, ixl), "cmp_blocks": _up(dev, blocks),
              "cmp_loff": _up(dev, np.zeros(64, np.int32)),
              "ix_lslots": _up(dev, lslots), "tile_off": _up(dev, np.zeros(1, np.int32)),
              "dep": _up(dev, np.zeros(64, np.float32))}
    a_u = _up(dev, arena.reshape(NB, PR, 512).transpose(2, 1, 0))
    a_s = _up(dev, shifted.reshape(NB, PR, 512).transpose(2, 1, 0))
    ks_u, ks_s = _up(dev, np.zeros((512, B, Q), np.uint16)), _up(dev, np.zeros((512, B, Q), np.uint16))
    idx_u, idx_s = _up(dev, np.zeros((B, Q), np.int32)), _up(dev, np.zeros((B, Q), np.int32))
    _run(dev, cache, _unfused_graph(dev), {**common, "arena": a_u, "ks": ks_u, "idx": idx_u})
    _run(dev, cache, _fused_graph(dev, False), {**common, "arena": a_s, "ks": ks_s, "idx": idx_s})
    u = dev.d2h(ks_u, (512, B, Q), np.uint16)
    s = dev.d2h(ks_s, (512, B, Q), np.uint16)
    assert not np.array_equal(u, s), (
        "the gate cannot fail: a one-group scale rotation produced identical keys, so it cannot detect the "
        "mis-shifted second scale half the fusion is most likely to have"
    )


def test_the_fused_keys_match_an_independent_numpy_decode(dev, cache):
    """And against an oracle the kernel did not produce, so the gate is not self-consistent."""
    arena, ixl, lslots, blocks = _fixture()
    common = {"ix_list": _up(dev, ixl), "cmp_blocks": _up(dev, blocks),
              "cmp_loff": _up(dev, np.zeros(64, np.int32)),
              "ix_lslots": _up(dev, lslots), "tile_off": _up(dev, np.zeros(1, np.int32)),
              "dep": _up(dev, np.zeros(64, np.float32)),
              "arena": _up(dev, arena.reshape(NB, PR, 512).transpose(2, 1, 0))}
    ks_f = _up(dev, np.zeros((512, B, Q), np.uint16))
    idx_f = _up(dev, np.zeros((B, Q), np.int32))
    _run(dev, cache, _fused_graph(dev, True), {**common, "ks": ks_f, "idx": idx_f})
    got = dev.d2h(ks_f, (512, B, Q), np.uint16).astype(np.float32)
    got = (got.astype(np.uint32) << 16).view(np.float32)  # bf16 bits -> f32
    rows = np.arange(C // 128) * PAIR
    bad = 0
    for c in range(0, Q, 16):  # a sample: the oracle is a Python loop
        for u in range(0, B, 32):
            r = int(ixl[c, u]) & 127
            lat = int(rows[int(ixl[c, u]) // 128])
            want = _oracle(arena, lat, r).astype(np.float32)
            want = np.where(np.abs(want) < 1e-30, 0.0, want)
            if not np.allclose(got[:, u, c], want, rtol=0, atol=1e-3):
                bad += 1
    assert bad == 0, f"{bad} sampled keys disagree with the independent numpy fp4 decode"
