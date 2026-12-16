"""ds_ix_keys_cand_f4 (fused page-vectorized CANDIDATE gather + dequant) == ix_cgather_f4 + ds_ix_decs.

The candidate path's fused key prep: one member per candidate block of 8 keys, read from its fp4 index page
row (natural block index P -> page P >> 4, row P & 15), decoded into the GEMM's (2 * INDEX_DIM, C / 2, S)
key operand + sk, and cpos = 8P + e.  The reference is the production pair on the same arena/cand_list.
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


def _run(device, recipes, C, KC, T, S, n_blocks, dead_slot=False):
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F8, F32, I32, U8

    rng = np.random.default_rng(41 + n_blocks + 7 * T)
    PR, NB, PAIR, PAGE_ROWS = 1024, 16, 97, 80
    PAGES = 64
    KB = 2048
    arena = _arena(rng, NB, PR, PAGES, PAIR, PAGE_ROWS)
    cand = np.zeros((KB, T), np.int32)
    cslots = np.zeros((8, T), np.int32)
    for c in range(T):
        n = n_blocks if c == 0 else max(1, n_blocks // 2)
        cand[:n, c] = rng.choice(PAGES * 16, n, replace=False)  # NATURAL block indices
        cslots[4, c] = n
    blocks = np.zeros((PAGES, T), np.int32)
    for c in range(T):
        blocks[:, c] = PAIR * np.arange(PAGES) + (0 if c == 0 else 1000)
    loff = np.zeros(64, np.int32)
    slots = np.zeros((S, 8), np.int32)  # FCD-first: device (8, S)
    chunks = KC // C
    for s in range(S):
        col = s // chunks
        chunk = s % chunks
        slots[s, 0] = -1 if (dead_slot and s == S - 1) else 0
        slots[s, 3] = C * chunk
        slots[s, 5] = col

    g1 = Graph(device, f"t_ix_keys_cand_ref_{C}_{S}")
    a1 = g1.input("arena", (512, PR, NB), U8)
    c1 = g1.input("cand", (KB, T), I32)
    cs1 = g1.input("cslots", (8, T), I32)
    b1 = g1.input("blocks", (PAGES, T), I32)
    l1 = g1.input("loff", (64,), I32)
    s1 = g1.input("slots", (8, S), I32)
    af1 = g1.input("after", (64,), I32)
    codes = g1.tensor((64, C, S), U8)
    scales = g1.tensor((4, C, S), U8)
    sk_r = g1.input("sk_ref", (C, S), F32)
    ktab = g1.tensor((C, S), I32)
    ids = g1.tensor((C, S), I32)
    cpos_r = g1.input("cpos_ref", (KC, T), I32)
    g1.node("rg_ix_cgather_f4_f32", [a1, c1, cs1, b1, l1, s1, af1],
            [codes, scales, sk_r, ktab, ids, cpos_r], struct.pack("ii", PAGE_ROWS, 0))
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

    g2 = Graph(device, f"t_ix_keys_cand_fused_{C}_{S}")
    a2 = g2.input("arena", (512, PR, NB), U8)
    c2 = g2.input("cand", (KB, T), I32)
    cs2 = g2.input("cslots", (8, T), I32)
    b2 = g2.input("blocks", (PAGES, T), I32)
    l2 = g2.input("loff", (64,), I32)
    s2 = g2.input("slots", (8, S), I32)
    af2 = g2.input("after", (64,), I32)
    keys = g2.input("keys", (256, C // 2, S), F8)
    sk2 = g2.input("sk", (C, S), F32)
    cpos2 = g2.input("cpos", (KC, T), I32)
    g2.node("rg_ds_ix_keys_cand_f4_f32", [a2, c2, cs2, b2, l2, s2, af2],
            [keys, sk2, cpos2], struct.pack("ii", PAGE_ROWS, 0))

    common = {
        "arena": np.ascontiguousarray(arena),
        "cand": cand, "cslots": cslots, "blocks": blocks, "loff": loff, "slots": slots,
        "after": np.zeros(64, np.int32),
    }
    arr = {**common,
           "dec": np.zeros((C * S, 128), np.uint8), "sk_ref": np.zeros((S, C), np.float32),
           "cpos_ref": np.full((T, KC), -1, np.int32),
           "keys": np.zeros((S, C // 2, 256), np.uint8), "sk": np.zeros((S, C), np.float32),
           "cpos": np.full((T, KC), -1, np.int32)}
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
        cpos_ref = device.d2h(addr["cpos_ref"], (T, KC), np.int32)
        keys_got = device.d2h(addr["keys"], (S, C // 2, 256), np.uint8)
        sk_got = device.d2h(addr["sk"], (S, C), np.float32)
        cpos_got = device.d2h(addr["cpos"], (T, KC), np.int32)
    finally:
        for a in addr.values():
            device.free(a)
        g1.destroy()
        g2.destroy()
    fused = keys_got.reshape(S, C // 2, 2, 128).reshape(S, C, 128)
    return ref, fused, sk_ref, sk_got, cpos_ref, cpos_got, slots, cand, cslots, KC, C


@pytest.mark.parametrize(
    "C, KC, T, S, n_blocks, dead_slot",
    [
        (2048, 8192, 2, 8, 2048, False),
        (2048, 4096, 2, 4, 300, False),
        (2048, 4096, 2, 4, 64, True),
    ],
    ids=["full", "short", "dead-slot"],
)
def test_fused_candidate_keys_match_gather_dequant(device, recipes, C, KC, T, S, n_blocks, dead_slot):
    ref, fused, sk_ref, sk_got, cpos_ref, cpos_got, slots, cand, cslots, KC, C = _run(
        device, recipes, C, KC, T, S, n_blocks, dead_slot)
    np.testing.assert_array_equal(cpos_got, cpos_ref)
    np.testing.assert_array_equal(sk_got.view(np.uint32), sk_ref.view(np.uint32))
    bad = np.argwhere(ref != fused)
    assert bad.size == 0, ("fp8 differs", bad.shape[0], "bytes, first", bad[:6].tolist(),
                           "ref", ref[tuple(bad[0])], "fused", fused[tuple(bad[0])])
    # the positions are the candidate blocks' natural keys (8P+e), per live slot
    for s in range(S):
        if slots[s, 0] < 0:
            continue
        col, chunk = int(slots[s, 5]), int(slots[s, 3]) // C
        n = int(cslots[4, col])
        for j in range(min(C // 8, n)):
            P = int(cand[j, col])
            want = 8 * P + np.arange(8)
            np.testing.assert_array_equal(cpos_got[col, chunk * C + 8 * j: chunk * C + 8 * j + 8], want)
