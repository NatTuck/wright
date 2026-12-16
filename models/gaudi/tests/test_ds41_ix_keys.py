"""ds_ix_keys_f4 (fused page-vectorized gather + dequant) == ds_ix_gather_f4 + ds_ix_decs, byte for byte.

The fused kernel reads the slot's fp4 index pages and writes the (2 * INDEX_DIM, C / 2, S) fp8 key operand
(two keys a row, the GEMM's own layout) and sk = 2^k.  Its reference is the production pair on the same
arena: rg_ds_ix_gather_f4_f32 -> reshapes -> rg_ds_ix_decs_f32.  Dead keys (key >= klen, or a page of -1)
must come out as the same zero fp8 bytes and sk = 2^-5.
"""
from __future__ import annotations

import os
import struct

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41 import layers as L

pytestmark = pytest.mark.skipif(
    not os.path.exists("/usr/include/habanalabs/synapse_api.h"), reason="needs SDK"
)


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as e:
        pytest.skip(f"no card: {e}")
    yield opened


@pytest.fixture(scope="module")
def recipes(device, tmp_path_factory):
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(device, tmp_path_factory.mktemp("recipes"))


def _upload(device, a):
    addr = device.malloc(max(a.nbytes, 256))
    device.h2d(addr, np.ascontiguousarray(a))
    return addr


def _dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)  # fmt: skip


def _arena(rng, nb, pr, pages, pair, page_rows):
    arena = np.zeros((nb, pr, 512), np.uint8)
    vals = np.array([0, 1, 5, 6, 18, 127, 132, 200, 254], np.uint8)
    for p in range(pages):
        base = p * pair + page_rows
        for r in range(16):
            row = base + r
            if row < pr:
                arena[:, row, :] = rng.integers(0, 256, (nb, 512), dtype=np.uint8)
        sr = base + 16
        if sr < pr:
            arena[:, sr, :] = rng.choice(vals, (nb, 512)).astype(np.uint8)
    return arena


def _run_pair(device, recipes, C, S, key0, klen, live_pages, shared=0):
    """Runs the reference pair and the fused kernel on the same arena; returns (ref, fused, sk)."""
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F8, F32, I32, U8

    rng = np.random.default_rng(11 + klen + key0 + 100 * S)
    PR, NB, PAIR, PAGE_ROWS = 1024, 16, 97, 80
    pages = C // 128
    arena = _arena(rng, NB, PR, pages, PAIR, PAGE_ROWS)
    cmp_blocks = np.full((pages, 1), -1, np.int32)
    for p in range(live_pages):
        cmp_blocks[p, 0] = p * PAIR
    loff = np.zeros(64, np.int32)
    slots = np.zeros((S, L.IX_SLOT_STRIDE), np.int32)  # FCD-first: device (IX_SLOT_STRIDE, S)
    for s in range(S):
        slots[s, 0], slots[s, 3], slots[s, 4], slots[s, 5], slots[s, 6], slots[s, 7] = (
            0, key0 + s * 3, klen, 0, 1, 0)

    # ---- the reference: gather -> reshapes -> ds_ix_decs
    g1 = Graph(device, f"t_ix_keys_ref_{C}_{S}")
    arena_i = g1.input("arena", (512, PR, NB), U8)
    pages_i = g1.input("cmp_blocks", (pages, 1), I32)
    slots_i = g1.input("ix_slots", (L.IX_SLOT_STRIDE, S), I32)
    dep_i = g1.input("dep", (64,), F32)
    loff_i = g1.input("cmp_loff", (64,), I32)
    codes = g1.tensor((64, C, S), U8)
    scales = g1.tensor((4, C, S), U8)
    sk_r = g1.input("sk_ref", (C, S), F32)
    ktab = g1.tensor((C, S), I32)
    ids = g1.tensor((C, S), I32)  # the gather still writes its identity row map (unread by ds_ix_decs)
    g1.node("rg_ds_ix_gather_f4_f32", [arena_i, pages_i, slots_i, dep_i, loff_i],
            [codes, scales, sk_r, ktab, ids], struct.pack("ii", PAGE_ROWS, shared))
    codes2 = g1.tensor((64, C * S), U8)
    scales2 = g1.tensor((4, C * S), U8)
    ktab2 = g1.tensor((C * S,), I32)
    dec = g1.tensor((128, C * S), F8)
    g1.node("reshape", [codes], [codes2])
    g1.node("reshape", [scales], [scales2])
    g1.node("reshape", [ktab], [ktab2])
    g1.node("rg_ds_ix_decs_f32", [codes2, scales2, ktab2], [dec])
    dec_out = g1.input("dec", (128, C * S), F8)
    g1.node("reshape", [dec], [dec_out])

    # ---- the fused kernel
    g2 = Graph(device, f"t_ix_keys_fused_{C}_{S}")
    a2 = g2.input("arena", (512, PR, NB), U8)
    p2 = g2.input("cmp_blocks", (pages, 1), I32)
    s2 = g2.input("ix_slots", (L.IX_SLOT_STRIDE, S), I32)
    d2 = g2.input("dep", (64,), F32)
    l2 = g2.input("cmp_loff", (64,), I32)
    keys = g2.input("keys", (256, C // 2, S), F8)
    sk2 = g2.input("sk", (C, S), F32)
    g2.node("rg_ds_ix_keys_f4_f32", [a2, p2, s2, d2, l2], [keys, sk2], struct.pack("ii", PAGE_ROWS, shared))

    common = {
        # the device tensor is (512, PR, NB) FCD-first: its flat order is (nb*PR + pr)*512 + byte, which is
        # exactly the C-order flat of the (NB, PR, 512) numpy array
        "arena": np.ascontiguousarray(arena),
        "cmp_blocks": cmp_blocks,
        "ix_slots": slots,
        "dep": np.zeros(64, np.float32),
        "cmp_loff": loff,
    }
    arr = {**common,
           "dec": np.zeros((C * S, 128), np.uint8), "sk_ref": np.zeros((S, C), np.float32),
           "keys": np.zeros((S, C // 2, 256), np.uint8), "sk": np.zeros((S, C), np.float32)}
    addr = {n: _upload(device, a) for n, a in arr.items()}
    try:
        for g in (g1, g2):
            rc = recipes.compile(g)
            for n in rc.persistent:
                rc.bind(n, addr[n])
            rc.launch()
        device.sync()
        ref = device.d2h(addr["dec"], (C * S, 128), np.uint8).reshape(S, C, 128)
        sk_ref = device.d2h(addr["sk_ref"], (S, C), np.float32)
        keys_got = device.d2h(addr["keys"], (S, C // 2, 256), np.uint8)
        sk_got = device.d2h(addr["sk"], (S, C), np.float32)
    finally:
        for a in addr.values():
            device.free(a)
        g1.destroy()
        g2.destroy()
    # (256, C/2, S) -> (S, C, 128): key c = 2 c' + h occupies bytes h*128 .. h*128+127 of pair c'
    fused = keys_got.reshape(S, C // 2, 2, 128).reshape(S, C, 128)
    return ref, fused, sk_ref, sk_got


@pytest.mark.parametrize(
    "C, S, key0, klen, live_pages",
    [
        (2048, 1, 0, 2048, 16),
        (2048, 1, 0, 1500, 16),
        (2048, 1, 256, 2048, 16),
        (2048, 1, 0, 2048, 10),
        (2048, 1, 0, 0, 0),
        (2048, 2, 0, 2048, 16),
    ],
    ids=["all-live", "dead-tail", "key0", "dead-pages", "all-dead", "S2"],
)
def test_fused_keys_match_gather_dequant(device, recipes, C, S, key0, klen, live_pages):
    ref, fused, sk_ref, sk_got = _run_pair(device, recipes, C, S, key0, klen, live_pages)
    bad = np.argwhere(ref != fused)
    assert bad.size == 0, (
        "fp8 differs", bad.shape[0], "bytes, first", bad[:6].tolist(),
        "ref", ref[tuple(bad[0])], "fused", fused[tuple(bad[0])])
    np.testing.assert_array_equal(sk_got.view(np.uint32), sk_ref.view(np.uint32))
    # RED control: a dead key is all-zero fp8 with sk = 2^-5 (not the arena's bytes)
    if klen - key0 < C or live_pages < C // 128:
        s0, c0 = 0, min(C - 1, max(0, (klen - key0) + 5)) if klen - key0 < C else live_pages * 128 + 5
        assert fused[s0, c0].sum() == 0, fused[s0, c0][:16].tolist()
        assert sk_got[s0, c0] == 2.0**-5
