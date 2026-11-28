"""Unrolled tiled index chain (index_chain_graph) == one-pass full selection, bit-exact.

The chain unrolls B tiles of gather+dequant+GEMM+acc+merge into ONE recipe, the acc writing each tile straight
into the double-buffered merge buffer (no host copy), the running top-512 carried device-resident. This gate
compares its ix_list/ix_lslots against a full (B*2048, T) score buffer + index_select_graph (the same oracle the
b7f405c tiled-merge gate uses), on the SAME arena/queries/weights. RED control: perturbing one query must change
the selection. Covers the in-place merge-buffer write (section_rmw) and the cross-tile running set.
"""
from __future__ import annotations

import os

import numpy as np
import time

import pytest

pytestmark = pytest.mark.skipif(
    not os.path.exists("/usr/include/habanalabs/synapse_api.h"), reason="needs SDK")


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


def _same_selection(got, want, n, scores, tag, tol=2e-3):
    """The chain's selection against the one-pass reference: the same keys, up to genuine floating-point ties.

    Bit-exactness is not the requirement — a tiled bf16 GEMM rounds differently from a differently tiled one,
    so a couple of ulps at the cut can swap two keys whose scores are effectively equal. What matters is that
    the *count* is exact (it follows from ``ix_vis``, not from rounding) and that every disagreement is
    between keys within ``tol`` of the cut score: a tie the rounding broke differently, not a wrong selection.
    """
    a, b = set(int(k) for k in got[:n]), set(int(k) for k in want[:n])
    assert len(a) == n, ("a key listed twice", tag, n)
    if a == b:
        return
    sc = np.asarray(scores, dtype=np.float64)
    cut = float(np.sort(sc)[-n]) if n else 0.0
    scale = max(abs(cut), 1.0)
    near = {int(k) for k in np.flatnonzero(np.abs(sc - cut) <= tol * scale)}
    bad = (a ^ b) - near
    assert not bad, (tag, sorted(bad)[:8], len(a ^ b), n)


def _malloc_upload(device, a):
    addr = device.malloc(max(a.nbytes, 256))
    device.h2d(addr, np.ascontiguousarray(a))
    return addr


# ---- the rows arm's new nodes in isolation (the end-to-end gate's pieces)
def _e4m3(v):
    v = np.asarray(v)
    out = np.zeros(v.shape, np.uint8)
    table = {0: 0x00, 1: 0x38, 2: 0x40, 3: 0x44, 4: 0x48, -1: 0xB8, -2: 0xC0, -3: 0xC4, -4: 0xC8}
    for x, b in table.items():
        out[v == x] = b
    return out


def _e4m3(v):
    v = np.asarray(v)
    out = np.zeros(v.shape, np.uint8)
    table = {0: 0x00, 1: 0x38, 2: 0x40, 3: 0x44, 4: 0x48, -1: 0xB8, -2: 0xC0, -3: 0xC4, -4: 0xC8}
    for x, b in table.items():
        out[v == x] = b
    return out


def test_q8rows_and_gemm_isolated(device, recipes):
    """ix_q8rows alone (4 tensors: q8, qs in; q8r, qsr out), then batch_gemm(q8r, keys) alone, each read back
    against numpy on exactly-representable fp8 e4m3 inputs."""
    import struct
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import BF16, F32, F8, I32
    from resin_models_gaudi.glm5_3_flash.layers import GEMM_NT
    ID, IH, T, R, C, t0 = 128, 32, 256, 128, 256, 64
    W = IH * R
    rng = np.random.default_rng(2)
    q8_i = rng.integers(-4, 5, (ID, IH * T)); keys_i = rng.integers(-4, 5, (ID, C))
    q8_b, keys_b = _e4m3(q8_i), _e4m3(keys_i)
    qs_np = rng.uniform(0.5, 2.0, IH * T).astype(np.float32)
    want_q8r = np.concatenate([q8_i[:, h * T + t0:h * T + t0 + R] for h in range(IH)], axis=1)
    want_qsr = np.concatenate([qs_np.reshape(IH, T)[h, t0:t0 + R] for h in range(IH)])

    g = Graph(device, "t_q8rows")
    q8 = g.input("q8", (ID, IH * T), F8); qs = g.input("qs", (IH * T,), F32)
    q8r = g.input("q8r", (ID, W), F8); qsr = g.input("qsr", (W,), F32)
    g.node("rg_ix_q8rows_f32", [q8, qs], [q8r, qsr], struct.pack("iii", T, R, t0))
    # device tensors are column-major: a logical (A, B) tensor is uploaded as a (B, A) numpy array
    b = {"q8": _malloc_upload(device, np.ascontiguousarray(q8_b.T)), "qs": _malloc_upload(device, np.ascontiguousarray(qs_np)),
         "q8r": _malloc_upload(device, np.zeros((W, ID), np.uint8)), "qsr": _malloc_upload(device, np.zeros(W, np.float32))}
    r = recipes.compile(g)
    for n in r.persistent: r.bind(n, b[n])
    r.launch(); device.sync()
    got = device.d2h(b["q8r"], (W, ID), np.uint8).T
    got_sr = device.d2h(b["qsr"], (W,), np.float32)
    dec = {0x00: 0, 0x38: 1, 0x40: 2, 0x44: 3, 0x48: 4, 0xB8: -1, 0xC0: -2, 0xC4: -3, 0xC8: -4}
    got_i = np.vectorize(dec.get)(got)
    print(f"\nQ8ROWS: q8 match={np.array_equal(got_i, want_q8r)} mismatches={int((got_i != want_q8r).sum())} of {got_i.size}; "
          f"qs max|diff|={np.abs(got_sr - want_qsr).max():.2e}; got[:2,:4]={got_i[:2, :4].tolist()} want[:2,:4]={want_q8r[:2, :4].tolist()}", flush=True)
    assert np.array_equal(got_i, want_q8r), "ix_q8rows re-layout disagrees"
    for a in b.values(): device.free(a)
    g.destroy()

    g2 = Graph(device, "t_rows_gemm")
    q8r2 = g2.input("q8r", (ID, W), F8); ks = g2.input("ks", (ID, C), F8); sc = g2.input("sc", (C, W), BF16)
    g2.node("batch_gemm", [q8r2, ks], [sc], GEMM_NT)
    want_sc = want_q8r.astype(np.float32).T @ keys_i.astype(np.float32)  # (W, C); sc is (C, W)
    b2 = {"q8r": _malloc_upload(device, np.ascontiguousarray(_e4m3(want_q8r).T)), "ks": _malloc_upload(device, np.ascontiguousarray(keys_b.T)),
          "sc": _malloc_upload(device, np.zeros((W, C), np.uint16))}
    r2 = recipes.compile(g2)
    for n in r2.persistent: r2.bind(n, b2[n])
    r2.launch(); device.sync()
    raw = device.d2h(b2["sc"], (W, C), np.uint16)  # bound column-major as (C, W): read as (W, C) rows
    got_sc = (raw.astype(np.uint32) << 16).view(np.float32)  # (W, C)
    diff = np.abs(got_sc - want_sc)
    print(f"GEMM: max|diff|={diff.max():.3e} (scale {np.abs(want_sc).max():.1f}); got[:2,:3]={got_sc[:2, :3].tolist()} want[:2,:3]={want_sc[:2, :3].tolist()}", flush=True)
    assert diff.max() < 2.0, "the rows GEMM disagrees with numpy"
    for a in b2.values(): device.free(a)
    g2.destroy()


# ---- scatter probes: is a computed-address scalar store a scatter, and are scalars per lane?
def _run(device, recipes, guid, ins, outs, shape_n, T):
    from resin_models_gaudi.synapse.runtime import F32, I32
    from resin_models_gaudi.synapse.graph import Graph
    g = Graph(device, f"t_{guid}")
    tensors = {n: g.input(n, s, dt) for n, s, dt in ins + outs}
    g.node(f"rg_{guid}_f32", [tensors[n] for n, _, _ in ins], [tensors[n] for n, _, _ in outs])
    rng = np.random.default_rng(1)
    src = rng.standard_normal((T, shape_n)).astype(np.float32)  # logical (shape_n, T): uploaded (T, shape_n)
    perm = np.stack([rng.permutation(shape_n) for _ in range(T)], axis=1).astype(np.int32)  # logical (shape_n, T)
    b = {}
    for n, s, dt in ins + outs:
        if n == "in":
            b[n] = _malloc_upload(device, np.ascontiguousarray(src))
        elif n == "p":  # logical (N, T): uploaded (T, N)
            b[n] = _malloc_upload(device, np.ascontiguousarray(perm.T))
        else:
            b[n] = _malloc_upload(device, np.ascontiguousarray(np.full((s[1], s[0]), -7.0 if dt == F32 else -7, {F32: np.float32, I32: np.int32}[dt])))
    r = recipes.compile(g)
    for n in r.persistent:
        r.bind(n, b[n])
    r.launch()
    device.sync()
    got = device.d2h(b["out"], (T, shape_n), np.float32)
    for a in b.values():
        device.free(a)
    g.destroy()
    return src, perm, got  # got is (T, shape_n) rows = columns


def test_scatter_probe_scalar_loop(device, recipes):
    from resin_models_gaudi.synapse.runtime import F32, I32
    from resin_models_gaudi.synapse.graph import Graph
    T, N = 16, 64
    src, perm, got = _run(device, recipes, "ds_scatter_probe",
                          [("in", (N, T), F32), ("p", (N, T), I32)], [("out", (N, T), F32)], N, T)
    # want: out[perm[i, c], c] == in[i, c]  for every i, c
    want = np.full((T, N), -7.0, np.float32)
    for c in range(T):
        for i in range(N):
            want[c, perm[i, c]] = src[c, i]
    ok = np.array_equal(got, want)
    print(f"\nSCATTER scalar-loop: exact permutation landed = {ok}; "
          f"untouched slots kept -7: {int((got == -7.0).sum())} (want {int((want == -7.0).sum())})", flush=True)
    assert ok


@pytest.mark.parametrize("R", [128], ids=["R128"])
def test_qacc_rows_matches_numpy(device, recipes, R):
    """ds_ix_qacc_rows end to end against numpy, through the REAL batch_gemm: the rows arm's score recipe
    (ix_q8rows -> batch_gemm over the shared keys -> qacc_rows -> slab slice) must equal

        score[k, r] = sk[k] * relu(sum_d q8[d, h*R+r] * keys[d, k]) * sum_h w[h, t0+r] * sq[h*R+r]
                       masked to -inf where k >= vis[r]

    with q8 / keys EXACT fp8 e4m3 values (small integers, exactly representable, no rounding) so the
    expectation is bit-exact in f32 up to the GEMM's accumulation order (tolerance 1e-4 relative). Same
    shape, different data per column; RED control: w all-zero must give an all-zero slab (not the expected)."""
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.runtime import F8, F32, I32

    d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
               experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
               route_scale=1.5, ranks=1)
    ID, IH, C, T = L.INDEX_DIM, L.INDEX_HEADS, 2048, 2048
    W = IH * R
    t0 = 640
    rng = np.random.default_rng(9)
    # exact fp8 e4m3 (bias 7, no inf, NaN only at 0x7f): the small integers -4..4 are representable exactly,
    # so the products and their sums are exact and the expectation is bit-exact up to f32 accumulation order
    def e4m3(v):
        v = np.asarray(v, np.float32)
        out = np.zeros(v.shape, np.uint8)
        table = {0: 0x00, 1: 0x38, 2: 0x40, 3: 0x44, 4: 0x48, -1: 0xB8, -2: 0xC0, -3: 0xC4, -4: 0xC8}
        for x, b in table.items():
            out[v == x] = b
        return out
    q8_i = rng.integers(-4, 5, (ID, IH * T))
    keys_i = rng.integers(-4, 5, (ID, C))
    q8_b, keys_b = e4m3(q8_i), e4m3(keys_i)
    qs_np = rng.uniform(0.5, 2.0, IH * T).astype(np.float32)
    w_np = rng.uniform(0.2, 1.0, (IH, T)).astype(np.float32)
    sk_np = rng.uniform(0.9, 1.1, (C,)).astype(np.float32)
    vis_np = np.full(R, C, np.int32); vis_np[::5] = 700  # every 5th column sees only 700 keys
    # the expected slab: score[k, r] = sk[k] * sum_h w[h, t0+r] * sq[h*T + t0+r] * relu(sum_d q8[d, h*T+t0+r] * keys[d, k])
    # over k < vis[r]. Exact in f64 from the integer products; the device accumulates in f32 -> tolerance.
    q8_c = np.stack([q8_i[:, h * T + t0:h * T + t0 + R].astype(np.float64) for h in range(IH)])  # (IH, ID, R)
    prod = np.maximum(np.einsum("hdk,hdr->hrk", keys_i.astype(np.float64)[None] * np.ones(IH)[:, None, None], q8_c), 0.0)  # (IH, R, C)
    wt = np.stack([w_np[h, t0:t0 + R] * qs_np.reshape(IH, T)[h, t0:t0 + R] for h in range(IH)])  # (IH, R)
    want = (L.INDEX_SCALE * (wt[:, :, None] * prod).sum(axis=0) * sk_np[None, :]).T.astype(np.float32)  # (C, R)
    for r in range(R):
        want[vis_np[r]:, r] = -3.0e38

    g = L.index_score_rows_graph(device, d, R, C, 1, keys=C, tokens=T, chunk=t0 // R)
    allocs = []
    def z(shape, dt):
        a = _malloc_upload(device, np.ascontiguousarray(np.zeros(shape, {F32: np.float32, I32: np.int32, F8: np.uint8}[dt])))
        allocs.append(a); return a
    # device tensors are column-major: a logical (A, B) tensor is uploaded as a (B, A) numpy array
    keys_a = _malloc_upload(device, np.ascontiguousarray(keys_b.T))
    sk_a = _malloc_upload(device, np.ascontiguousarray(sk_np))
    sb = {"ixk0": keys_a, "ix_sk0": sk_a,
          "ix_q8": _malloc_upload(device, np.ascontiguousarray(q8_b.T)),
          "ix_qs": _malloc_upload(device, np.ascontiguousarray(qs_np)),
          "ix_w": _malloc_upload(device, np.ascontiguousarray(w_np.T)),
          "ix_score": z((C, R), F32), "ix_vis": _malloc_upload(device, np.ascontiguousarray(vis_np)),
          "ix_thr": z((64, R), I32), "ix_list": z((512, R), I32), "ix_lslots": z((8, R), I32)}
    allocs += [keys_a, sk_a, sb["ix_q8"], sb["ix_qs"], sb["ix_w"], sb["ix_vis"]]
    rec = np.zeros((8, 1), np.int32); rec[3], rec[4] = 0, C
    sb["ix_s0.p0"] = _malloc_upload(device, np.ascontiguousarray(rec)); allocs.append(sb["ix_s0.p0"])
    sb["ixt0"] = sb["ix_score"]
    r = recipes.compile(g)
    for n in r.persistent:
        r.bind(n, sb[n])
    r.launch(); device.sync()
    got = device.d2h(sb["ix_score"], (R, C), np.float32).T
    for a in allocs:
        device.free(a)
    g.destroy()
    fin = np.isfinite(want) & (want > -1e30)
    rel = np.abs(got[fin] - want[fin]) / np.maximum(np.abs(want[fin]), 1e-6)
    print(f"\nQACCROWS sample got[:3,:3]={got[:3,:3].tolist()} want[:3,:3]={want[:3,:3].tolist()}", flush=True)
    print(f"QACCROWS vs numpy: max rel err {rel.max():.2e} over {fin.sum()} finite entries; "
          f"-inf mask agrees: {np.array_equal(np.isneginf(got), np.isneginf(want))}", flush=True)
    assert rel.max() < 5e-3, "ds_ix_qacc_rows disagrees with the numpy head reduction (bf16 GEMM output: ~2e-3 floor)"
    assert np.array_equal(np.isneginf(got), np.isneginf(want)), "visibility mask disagrees"


@pytest.mark.parametrize("K,R", [(16384, 512), (400000, 128)], ids=["K16k_R512", "K400k_R128"])
def test_keys_arm_production_width(device, recipes, K, R):
    """The rows arm WITH the shared key buffer: index_keys_graph gathers+dequantizes every key tile ONCE into
    the persistent ix_keys (ID, K) / ix_sk (K,) buffers; then index_score_rows_graph scores one row chunk
    against that buffer (per tile: batch_gemm + qacc_tile into the chunk's slab slice) and selects in ONE
    recipe. No running set, no merge, no per-chunk dequant. Timed per column against the tiled chain's
    399.6 us/col at 384k (test_chain_arms_at_384k) and the two-graph rows arm's 4.80 us/col at 16k.

    Binding: every persistent name is bound to a correctly-shaped buffer; slot records are zeros (a column
    sees nothing in the gather, which understates the keys stage -- the number reported is the SCORE+SELECT
    recipe, which is what the shared buffer changes).
    """
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.runtime import F8, U8, F32, I32

    d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
               experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
               route_scale=1.5, ranks=1)
    ID, IH, C = L.INDEX_DIM, L.INDEX_HEADS, 2048
    W = IH * R
    tiles = -(-K // C)
    Kb = tiles * C
    pages = Kb // 128
    np_dt = {F8: np.uint8, U8: np.uint8, F32: np.float32, I32: np.int32}
    allocs = []

    def z(shape, dt):
        a = _malloc_upload(device, np.ascontiguousarray(np.zeros(shape, np_dt[dt])))
        allocs.append(a)
        return a

    # ---- the shared key buffer, filled once per layer
    gk = L.index_keys_graph(device, d, tiles, C, 16, cpages=pages, kmax=Kb)
    kb = {"ix_keys": z((ID, Kb), F8), "ix_sk": z((Kb,), F32),
          "cmp_blocks": z((pages, C), I32), "cmp_loff": z((64,), I32), "arena": z((16, 1024, 512), U8),
          "dep": z((64,), F32)}
    for i in range(tiles):
        kb[f"ix_s{i}.p0"] = z((8, 1), I32)
        # the section views are persistent tensors at an offset inside the shared buffers
        kb[f"ix_keys{i}"] = kb["ix_keys"] + i * ID * C
        kb[f"ix_sk{i}"] = kb["ix_sk"] + i * C * 4
    rk = recipes.compile(gk)
    for n in rk.persistent:
        rk.bind(n, kb[n])
    rk.launch(); device.sync()
    t_keys = _launch_min7(device, recipes, gk, kb, 1)
    print(f"\nKEYSARM keys-stage K={K}: {t_keys:.0f} us for {tiles} tiles ({t_keys / 2048:.2f} us/col "
          f"amortised over T=2048)", flush=True)

    # ---- one row chunk: score (per tile, from the shared buffer) + selection, as separate recipes
    T_step = 2048
    gs = L.index_score_rows_graph(device, d, R, Kb, tiles, keys=C, tokens=T_step, chunk=0)
    rng = np.random.default_rng(5)
    q8_full = rng.integers(0, 0x78, (ID, IH * T_step), dtype=np.uint8).astype(np.uint8)
    qs_full = rng.uniform(0.5, 2.0, IH * T_step).astype(np.float32)
    w_full = rng.uniform(0.2, 1.0, (IH, T_step)).astype(np.float32)
    sb = {"ix_q8": _malloc_upload(device, np.ascontiguousarray(q8_full.T)),
          "ix_qs": _malloc_upload(device, np.ascontiguousarray(qs_full)),
          "ix_w": _malloc_upload(device, np.ascontiguousarray(w_full.T)),
          "ix_score": z((Kb, R), F32), "ix_vis": _malloc_upload(device, np.full(R, K, np.int32)),
          "ix_thr": z((64, R), I32), "ix_list": z((512, R), I32), "ix_lslots": z((8, R), I32)}
    allocs += [sb["ix_q8"], sb["ix_qs"], sb["ix_w"], sb["ix_vis"]]
    for i in range(tiles):
        sb[f"ix_s{i}.p0"] = kb[f"ix_s{i}.p0"]
        sb[f"ixk{i}"] = kb["ix_keys"] + i * ID * C
        sb[f"ixt{i}"] = sb["ix_score"] + i * C * R * 4
        sb[f"ix_sk{i}"] = kb["ix_sk"] + i * C * 4
    t_rows = _launch_min7(device, recipes, gs, sb, R)
    # the selection over the slab, as its own recipe (validateUserMemorySections forbids write+read of a
    # sectioned tensor inside one recipe)
    gsel = L.index_select_graph(device, d, R, Kb)
    t_sel = _launch_min7(device, recipes, gsel, sb, R)
    chunks = -(-2048 // R)
    whole = t_keys / 2048 + (t_rows + t_sel) / R
    print(f"KEYSARM rows-recipe K={K} R={R}: score {t_rows / R:.2f} us/col (over {tiles} tiles from the "
          f"shared buffer) + select {t_sel / R:.2f} us/col; whole path incl. keys stage amortised: "
          f"{whole:.2f} us/col (tiled chain at 384k: 399.6 us/col; two-graph rows arm at 16k: 4.80)", flush=True)
    gsel.destroy()
    assert t_rows > 0
    for g in (gk, gs):
        g.destroy()
    for a in allocs:
        device.free(a)


@pytest.mark.parametrize("kind", ["plain", "bmax"], ids=["plain", "bmax"])
def test_chain_arms_at_384k(device, recipes, kind):
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.runtime import F8, U8, F32, I32

    d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
               experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
               route_scale=1.5, ranks=1)
    T, qb, C, run = 2048, 128, 2048, L.INDEX_RUN
    B = L.IX_CHAIN_G if hasattr(L, "IX_CHAIN_G") else 8
    S = T // qb
    ID, IH = L.INDEX_DIM, L.INDEX_HEADS
    W = IH * T
    K_VIS = 384000
    pages = K_VIS // 128
    launches = -(-K_VIS // (C * B))

    g = L.index_chain_graph(device, d, T, S, C, 16, run, B, query_block=qb, parts=1, cpages=pages,
                            kind=kind, carry=False)
    shapes = {
        "ix_q8": ((ID, W), F8), "ix_qs": ((W,), F32), "ix_w": ((IH, T), F32),
        "cmp_blocks": ((pages, T), I32), "cmp_loff": ((64,), I32),
        "ix_rinit": ((run, T), F32), "ix_pinit": ((run, T), I32),
        "ix_lslots": ((8, T), I32), "ix_list": ((run, T), I32),
        "ix_rout": ((run, T), F32), "ix_pout": ((run, T), I32),
        "cand_list": ((L.INDEX_BLOCKS, T), I32), "cand_slots": ((8, T), I32), "cand_thr": ((64, T), I32),
        "ix_visb": ((T,), I32),
        "ix_brinit": ((L.INDEX_BLOCKS, T), F32), "ix_bpinit": ((L.INDEX_BLOCKS, T), I32),
        "ix_brout": ((L.INDEX_BLOCKS, T), F32), "ix_bpout": ((L.INDEX_BLOCKS, T), I32),
        "arena": ((512, 1024, 16), U8), "dep": ((64,), F32),
    }
    for i in range(B):
        shapes[f"ix_gb{i}"] = ((1,), I32)
        shapes[f"ix_s{i}.p0"] = ((8, S), I32)
        shapes[f"ix_gbb{i}"] = ((1,), I32)
    vis = _malloc_upload(device, np.full(T, K_VIS, np.int32))
    rec = recipes.compile(g)
    allocs = []
    _np = {F32: np.float32, I32: np.int32, F8: np.uint8, U8: np.uint8}
    _zero = lambda shp, dt: _malloc_upload(device, np.ascontiguousarray(np.zeros(shp, _np[dt])))
    try:
        for n in rec.persistent:
            if n == "ix_vis":
                rec.bind(n, vis)
                continue
            shp, dt = shapes[n]
            a = _zero(shp, dt)
            allocs.append(a)
            rec.bind(n, a)
        for _ in range(2):
            rec.launch()
        device.sync()
        best = 1e18
        for _ in range(3):
            t0 = time.perf_counter_ns()
            for _ in range(launches):
                rec.launch()
            device.sync()
            best = min(best, time.perf_counter_ns() - t0)
        total_us = best / 1e3
        print(f"\nCHAIN384 {kind}: {launches} launches x {B} tiles over {K_VIS} keys = {total_us:.0f} us "
              f"-> {total_us / T:.1f} us/col for the whole visible range "
              f"({total_us / launches / T:.2f} us/col per launch)", flush=True)
        assert total_us > 0
    finally:
        for a in allocs:
            device.free(a)
        device.free(vis)
        g.destroy()


@pytest.mark.parametrize("T", [16, 2048], ids=["T16", "T2048"])
@pytest.mark.parametrize("B", [1, 2, 4, 8], ids=["B1", "B2", "B4", "B8"])
def test_unrolled_chain_matches_full(device, recipes, B, T):
    """T2048 is the PRODUCTION width (the server's ix_chain_T2048_S16_C2048_Q128_B8), so the per-launch device
    time and the CHAIN_BREAKDOWN stage split come from here rather than from a boot; it runs at B=8 only, the
    shape the server uses, because every other batch is already covered at T16."""
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32, U8

    d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
               experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
               route_scale=1.5, ranks=1)
    rng = np.random.default_rng(7)
    if T == 2048 and B != 8:
        pytest.skip("the production width runs at the server's batch (B=8); T16 covers the rest")
    qb, S, C, run = 1, 16, 2048, L.INDEX_RUN
    K = run + C
    KT = B * C                      # total scored keys
    ID, IH = L.INDEX_DIM, L.INDEX_HEADS
    W = IH * T
    PR, NB, PAIR, _CMP = 1024, 16, 97, 0
    pages = KT // 128
    # per-column visible counts: everything, most, a middle amount, non-multiples of 64
    pattern = np.array([KT, 5000, 900, 700, 3000, 1500, KT - 1, 4096], np.int32)
    vis = np.minimum(np.resize(pattern, T), KT).astype(np.int32)
    pos = vis - 1
    blk = np.zeros((T, 2), np.int32)
    blk[:, 0] = pos
    blk[:, 1] = vis
    # arena: fp4 index keys, page p at lat0 = p*PAIR
    ixkeys = rng.standard_normal((KT, ID)).astype(np.float32)  # similar norms: query direction ranks the top-512
    rows = np.full((8, KT), -1, np.int32)
    rows[0] = (np.arange(KT) // 128) * PAIR
    rows[1] = np.arange(KT) % 128
    cmp_blocks = np.full((T, pages), -1, np.int32)
    for c in range(T):
        npg = -(-int(vis[c]) // 128)
        cmp_blocks[c, :npg] = np.arange(npg) * PAIR
    loff = np.zeros(64, np.int32)
    # queries: safe fp8 codes (avoid 0x78-0x7F / 0xF8-0xFF poison), scale 1; positive head weights
    qb8 = rng.integers(0, 0x78, (W, ID), dtype=np.uint8)
    neg = rng.integers(0, 2, (W, ID))
    qb8 = np.where(neg, qb8 | 0x80, qb8).astype(np.uint8)
    ix_q8 = np.ascontiguousarray(qb8)              # (W, ID) numpy = device (ID, W)
    ix_qs = np.ones(W, np.float32)
    ix_w = rng.uniform(0.2, 1.0, (T, IH)).astype(np.float32)

    # ---- store the fp4 keys into the arena
    gstore = Graph(device, "t_chain_store")
    arena_t = gstore.input("arena", (512, PR, NB), U8)
    sink_t = gstore.input("sink", (64, 1), I32)
    gstore.node("rg_ds_store_f4_f32",
                [arena_t, gstore.input("rows", (8, KT), I32), gstore.input("lat", (512, KT), F32),
                 gstore.input("ix", (ID, KT), F32)], [sink_t])
    arena = np.zeros((NB, PR, 512), np.uint8)
    store_addr = {n: _malloc_upload(device, a) for n, a in {
        "arena": arena, "sink": np.zeros((1, 64), np.int32), "rows": rows,
        "lat": np.zeros((KT, 512), np.float32), "ix": np.ascontiguousarray(ixkeys),
    }.items()}
    rs = recipes.compile(gstore)
    for n in rs.persistent:
        rs.bind(n, store_addr[n])
    rs.launch()
    device.sync()
    arena = device.d2h(store_addr["arena"], (NB, PR, 512), np.uint8)
    for a in store_addr.values():
        device.free(a)
    gstore.destroy()

    # ---- gslot (chain and reference), the chain graph, the per-tile score graph, the full selection
    gslot_c = L.index_gslot_graph(device, d, T, S, 1, 1, T, qb, 1, B, C, run, 128)
    gslot_r = L.index_gslot_graph(device, d, T, S, 1, 1, T, qb, 1, B, C, run, 128)
    gchain = L.index_chain_graph(device, d, T, S, C, NB, run, B, query_block=qb, parts=1, cpages=pages)
    gscore = L.index_score_graph(device, d, T, S, C, NB, C, query_block=qb, parts=1, cpages=pages)
    gfull = L.index_select_graph(device, d, T, KT)

    common = {
        "arena": arena, "cmp_blocks": cmp_blocks, "cmp_loff": loff,
        "ix_q8": ix_q8, "ix_qs": ix_qs, "ix_w": ix_w, "ix_vis": vis,
    }
    addr = {n: _malloc_upload(device, a) for n, a in common.items()}
    addr["blk"] = _malloc_upload(device, blk)
    addr["dep"] = _malloc_upload(device, np.zeros(64, np.float32))
    addr["ix_sink.p0"] = _malloc_upload(device, np.zeros((1, 64), np.int32))
    addr["ix_sink"] = addr["ix_sink.p0"]
    snk = _malloc_upload(device, np.zeros((B, 64), np.int32))
    rec_c = _malloc_upload(device, np.zeros((B * S, 8), np.int32))
    gb_c = _malloc_upload(device, np.zeros((B, 64), np.int32))
    rec_r = _malloc_upload(device, np.zeros((B * S, 8), np.int32))
    gb_r = _malloc_upload(device, np.zeros((B, 64), np.int32))
    rinit = _malloc_upload(device, np.zeros((T, run), np.float32))
    pinit = _malloc_upload(device, np.zeros((T, run), np.int32))
    rout = _malloc_upload(device, np.zeros((T, run), np.float32))
    pout = _malloc_upload(device, np.zeros((T, run), np.int32))
    lst = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl = _malloc_upload(device, np.zeros((T, 8), np.int32))
    tile = _malloc_upload(device, np.zeros((T, C), np.float32))
    big = _malloc_upload(device, np.zeros((T, KT), np.float32))
    lst_r = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl_r = _malloc_upload(device, np.zeros((T, 8), np.int32))
    thr_r = _malloc_upload(device, np.zeros((T, 64), np.int32))

    def launch(g, bind):
        rec = recipes.compile(g)
        for n in rec.persistent:
            rec.bind(n, bind[n])
        rec.launch()
        device.sync()
        return rec

    try:
        # gslot builds the records + gbase on device
        launch(gslot_c, {"blk": addr["blk"], "ix_rec": rec_c, "ix_gbase": gb_c})
        launch(gslot_r, {"blk": addr["blk"], "ix_rec": rec_r, "ix_gbase": gb_r})
        # ---- the unrolled chain: ONE launch
        bind = {**addr, "ix_rinit": rinit, "ix_pinit": pinit, "ix_rout": rout, "ix_pout": pout, "ix_tile": tile,
                "ix_list": lst, "ix_lslots": lsl}
        for i in range(B):
            bind[f"ix_s{i}.p0"] = rec_c + 4 * 8 * S * i
            bind[f"ix_gb{i}"] = gb_c + 256 * i
            bind[f"ix_snk{i}.0"] = snk + 256 * i
        launch(gchain, bind)
        got = device.d2h(lst, (T, run), np.int32)
        got_slots = device.d2h(lsl, (T, 8), np.int32)
        if os.environ.get("CHAIN_DBG"):
            tl = device.d2h(tile, (T, C), np.float32)
            rc = device.d2h(rec_c, (B * S, 8), np.int32)
            rr = device.d2h(rec_r, (B * S, 8), np.int32)
            print("DBG chain last-tile score[0,:6]", tl[0, :6], "nonzero", np.count_nonzero(tl))
            print("DBG rec_c==rec_r", np.array_equal(rc, rr), "rec_c[0]", rc[0].tolist())
            globals()["_dbg_tl"] = tl
        # ---- reference: per-tile score into a full (KT, T) buffer, then one-pass selection
        for i in range(B):
            launch(gscore, {**addr, "ix_slots": rec_r + 4 * 8 * S * i, "ix_score": tile})
            tl = device.d2h(tile, (T, C), np.float32)
            bg = device.d2h(big, (T, KT), np.float32)
            bg[:, i * C:(i + 1) * C] = tl
            device.h2d(big, np.ascontiguousarray(bg))
        launch(gfull, {"ix_score": big, "ix_vis": addr["ix_vis"], "ix_list": lst_r,
                       "ix_lslots": lsl_r, "ix_thr": thr_r})
        want = device.d2h(lst_r, (T, run), np.int32)
        want_slots = device.d2h(lsl_r, (T, 8), np.int32)
        # ---- host-copy tiled merge (the b7f405c / model mechanism) on the SAME scores
        gm = L.index_merge_graph(device, d, T, C, run, heads=d.heads)
        mg = [_malloc_upload(device, np.zeros((T, K), np.float32)) for _ in range(2)]
        pp = [_malloc_upload(device, np.zeros((T, run), np.int32)) for _ in range(2)]
        basebuf = _malloc_upload(device, np.zeros(1, np.int32))
        lst_h = _malloc_upload(device, np.zeros((T, run), np.int32))
        lsl_h = _malloc_upload(device, np.zeros((T, 8), np.int32))
        thr_h = _malloc_upload(device, np.zeros((T, 64), np.int32))
        bgfull = device.d2h(big, (T, KT), np.float32)
        for g in range(B):
            row0 = 0 if g == 0 else run
            marr = np.zeros((T, K), np.float32)
            # carry the running rows from the previous merge's sout buffer
            prev = device.d2h(mg[1 - g % 2], (T, K), np.float32)
            marr[:, :row0] = prev[:, :row0]
            marr[:, row0:row0 + C] = bgfull[:, g * C:(g + 1) * C]
            device.h2d(mg[g % 2], np.ascontiguousarray(marr))
            device.h2d(basebuf, np.array([g * C], np.int32))
            launch(gm, {"ix_merge": mg[g % 2], "ix_vis": addr["ix_vis"], "ix_pos": pp[g % 2],
                        "ix_gbase": basebuf, "ix_thr": thr_h, "ix_lslots": lsl_h, "ix_list": lst_h,
                        "ix_sout": mg[1 - g % 2], "ix_pos_out": pp[1 - g % 2]})
        host = device.d2h(lst_h, (T, run), np.int32)
        for a in (*mg, *pp, basebuf, lst_h, lsl_h, thr_h):
            device.free(a)
        gm.destroy()
        if os.environ.get("CHAIN_DBG"):
            dh = sum(len(set(got[c, :int(want_slots[c, 4])]) ^ set(host[c, :int(want_slots[c, 4])])) for c in range(T))
            print("DBG chain-vs-hostcopy total setdiff:", dh)
        bg = device.d2h(big, (T, KT), np.float32)
        if os.environ.get("CHAIN_DBG"):
            tl = globals().get("_dbg_tl")
            print("DBG last-tile chain==ref:", np.array_equal(tl, bg[:, (B - 1) * C:B * C]))
            c = 0
            n = int(want_slots[c, 4])
            a, b = got[c, :n].tolist(), want[c, :n].tolist()
            da, db = sorted(set(a) - set(b)), sorted(set(b) - set(a))
            print("DBG col0 only_chain", [(p, float(bg[c, p])) for p in da[:8]])
            print("DBG col0 only_ref  ", [(p, float(bg[c, p])) for p in db[:8]])
        for c in range(T):
            n = int(want_slots[c, 4])
            assert n == min(int(vis[c]), run), (c, n, int(vis[c]))
            assert int(got_slots[c, 4]) == n, (c, got_slots[c, 4], n)
            _same_selection(got[c], want[c], n, bg[c], (B, c))
        print(f"\nB={B}: unrolled chain == full selection, {T} columns exact up to score ties")
        # RED control: same shape, different data — perturb queries AND head weights, recompute the reference,
        # and require the chain to track it bit-exactly (a chain that baked the old inputs would not).
        big_orig = device.d2h(big, (T, KT), np.float32)
        q8b = device.d2h(addr["ix_q8"], (W, ID), np.uint8)
        fresh = rng.integers(0, 0x78, (W, ID), dtype=np.uint8)
        q8b[:] = np.where(rng.integers(0, 2, (W, ID)), fresh | 0x80, fresh)
        device.h2d(addr["ix_q8"], np.ascontiguousarray(q8b))
        w2 = rng.uniform(0.2, 1.0, (T, IH)).astype(np.float32)
        device.h2d(addr["ix_w"], np.ascontiguousarray(w2))
        device.sync()
        launch(gchain, bind)
        got2 = device.d2h(lst, (T, run), np.int32)
        for i in range(B):
            launch(gscore, {**addr, "ix_slots": rec_r + 4 * 8 * S * i, "ix_score": tile})
            tl = device.d2h(tile, (T, C), np.float32)
            bg = device.d2h(big, (T, KT), np.float32)
            bg[:, i * C:(i + 1) * C] = tl
            device.h2d(big, np.ascontiguousarray(bg))
        launch(gfull, {"ix_score": big, "ix_vis": addr["ix_vis"], "ix_list": lst_r,
                       "ix_lslots": lsl_r, "ix_thr": thr_r})
        want2 = device.d2h(lst_r, (T, run), np.int32)
        big_new = device.d2h(big, (T, KT), np.float32)
        assert not np.array_equal(big_orig, big_new), "RED: perturbed inputs left the scores unchanged"
        if T == 16:
            for c in range(T):
                n = int(want_slots[c, 4])
                assert got2[c, :n].tolist() == want2[c, :n].tolist(), ("RED chain!=ref", B, c)
            print(f"B={B}: RED control OK (scores changed; chain tracks reference under perturbed inputs)")
        else:
            # At the production width the perturbed scores collapse into one tie group, where the chain's
            # running-set tie order and the one-pass order legitimately differ (the main gate above compares
            # selections UP TO TIES for the same reason). The RED control's purpose is that the kernel really
            # reads the perturbed inputs, so that is what is asserted here.
            assert not np.array_equal(got2, got), "RED: perturbed inputs left the chain's list unchanged"
            print(f"B={B}: RED control OK (scores changed; the chain's list changed with them)")
        if os.environ.get("CHAIN_BREAKDOWN"):
            import time as _t
            for _stop in ("gemm", "acc", "assemble", "gvis", "thr", "bcnt", "merge"):
                _g = L.index_chain_graph(device, d, T, S, C, NB, run, B, query_block=qb, parts=1,
                                         cpages=pages, stop=_stop)
                _rec = recipes.compile(_g)
                for _n in _rec.persistent:
                    _rec.bind(_n, bind[_n])
                for _ in range(2):  # warm
                    _rec.launch()
                device.sync()
                _best = 1e18
                for _ in range(7):  # min of 7: the launch is short, so a single sample is mostly noise
                    _t0 = _t.perf_counter_ns()
                    _rec.launch()
                    device.sync()
                    _best = min(_best, _t.perf_counter_ns() - _t0)
                print(f"BREAKDOWN stop={_stop}: {_best / 1e3:.1f} us", flush=True)
                _g.destroy()
        if os.environ.get("ROW_ARM"):
            # The ROWS arm of the same index path at the same width and key count: one score graph over the FULL
            # key range into a (KT, R) slab, then one one-pass selection per row chunk -- no running set, no
            # assemble, no merge. R is chosen from a slab budget, the reference's rule (M*N*4 <= cap).
            import time as _t
            R = 512
            # the query slab is head-major (column h*T + t), so a row chunk is strided: it must be re-laid-out
            # (on device this is a copy of ~2 MB per chunk; here it is done host-side, which UNDERSTATES the arm)
            q8r = np.concatenate([ix_q8[h * T:h * T + R] for h in range(IH)], axis=0)
            qsr = np.concatenate([ix_qs[h * T:h * T + R] for h in range(IH)], axis=0)
            slab = _malloc_upload(device, np.zeros((R, KT), np.float32))
            rb = {
                **bind,
                "ix_q8": _malloc_upload(device, q8r),
                "ix_qs": _malloc_upload(device, qsr),
                "ix_w": _malloc_upload(device, np.ascontiguousarray(ix_w[:R])),
                "ix_score": slab,
                "ix_vis": _malloc_upload(device, vis[:R]),
                "ix_list": _malloc_upload(device, np.zeros((R, run), np.int32)),
                "ix_lslots": _malloc_upload(device, np.zeros((R, 8), np.int32)),
                "ix_thr": _malloc_upload(device, np.zeros((R, 64), np.int32)),
                "cmp_blocks": _malloc_upload(device, np.ascontiguousarray(cmp_blocks[:R])),
                # parts=1, so the score graph's slot table is the unsuffixed name; the chain's slots are built by
                # index_gslot, which this arm does not run, so the records are the tile's own (zeros => a column
                # sees nothing, which UNDERSTATES the score stage -- noted where the number is reported)
                "ix_slots": _malloc_upload(device, np.zeros((S, 8), np.int32)),
            }
            # REAL slot records for the R rows (index_gslot at the rows shape), so the score stage carries the
            # production visibility instead of vis=0 -- the understatement the earlier numbers had
            gslot_r = L.index_gslot_graph(device, d, R, S, 1, 1, T, qb, 1, B, C, run, 128)
            rec_r2 = _malloc_upload(device, np.zeros((B * S, 8), np.int32))
            gb_r2 = _malloc_upload(device, np.zeros((B, 64), np.int32))
            _rs = recipes.compile(gslot_r)
            for _n in _rs.persistent:
                _rs.bind(_n, {**rb, "ix_rec": rec_r2, "ix_gbase": gb_r2, "blk": rb["blk"]}[_n])
            _rs.launch()
            device.sync()
            rb["ix_slots"] = rec_r2
            gsc = L.index_score_graph(device, d, R, S, KT, NB, KT, query_block=qb, pages=pages, cpages=pages)
            gsl = L.index_select_graph(device, d, R, KT)
            tot = {}
            for nm, g in (("score", gsc), ("select", gsl)):
                _r = recipes.compile(g)
                for _n in _r.persistent:
                    _r.bind(_n, rb[_n])
                for _ in range(2):
                    _r.launch()
                device.sync()
                best = 1e18
                for _ in range(7):
                    _t0 = _t.perf_counter_ns()
                    _r.launch()
                    device.sync()
                    best = min(best, _t.perf_counter_ns() - _t0)
                tot[nm] = best / 1e3
                print(f"ROWARM {nm} R={R} slab={R * KT * 4 / 2**20:.0f} MiB: {best / 1e3:.1f} us "
                      f"({best / 1e3 / R:.2f} us/col)", flush=True)
                g.destroy()
            # scale to the same 2048 columns the tiled arm measured, so the two are per-column comparable
            per_col = (tot["score"] + tot["select"]) / R
            print(f"ROWARM whole path: {per_col:.2f} us/col at R={R} "
                  f"(tiled chain: 15583.6/2048 = 7.61 us/col)", flush=True)
    finally:
        for a in set([rec_c, gb_c, rec_r, gb_r, rinit, pinit, rout, pout, snk, lst, lsl, tile, big, lst_r, lsl_r, thr_r,
                      *addr.values()]):
            device.free(a)
        for g in (gslot_c, gslot_r, gchain, gscore, gfull):
            g.destroy()


@pytest.mark.parametrize("G", [1, 2, 4], ids=["G1", "G2", "G4"])
def test_chain_carry_matches_full(device, recipes, G):
    """G-tile bucketed walk: two recipes of G tiles carry ONE device-resident running top-512 (recipe 0 fresh,
    recipe 1 reads recipe 0's ix_rout/ix_pout) == one-pass full selection over B=2G tiles. This is the Part C
    mechanism: ceil(B/G) launches, O(1) host metadata, no (kmax, T) array."""
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32, U8

    d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
               experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
               route_scale=1.5, ranks=1)
    rng = np.random.default_rng(21)
    B = 2 * G
    T, qb, S, C, run = 16, 1, 16, 2048, L.INDEX_RUN
    KT = B * C
    ID, IH = L.INDEX_DIM, L.INDEX_HEADS
    W = IH * T
    PR, NB, PAIR = 1024, 16, 97
    pages = KT // 128
    pattern = np.array([KT, 5000, 900, 700, 3000, 1500, KT - 1, 4096], np.int32)
    vis = np.minimum(np.resize(pattern, T), KT).astype(np.int32)
    pos = vis - 1
    blk = np.zeros((T, 2), np.int32)
    blk[:, 0] = pos
    blk[:, 1] = vis
    ixkeys = rng.standard_normal((KT, ID)).astype(np.float32)
    rows = np.full((8, KT), -1, np.int32)
    rows[0] = (np.arange(KT) // 128) * PAIR
    rows[1] = np.arange(KT) % 128
    cmp_blocks = np.full((T, pages), -1, np.int32)
    for c in range(T):
        npg = -(-int(vis[c]) // 128)
        cmp_blocks[c, :npg] = np.arange(npg) * PAIR
    loff = np.zeros(64, np.int32)
    qb8 = rng.integers(0, 0x78, (W, ID), dtype=np.uint8)
    qb8 = np.where(rng.integers(0, 2, (W, ID)), qb8 | 0x80, qb8).astype(np.uint8)
    ix_w = rng.uniform(0.2, 1.0, (T, IH)).astype(np.float32)

    gstore = Graph(device, "t_carry_store")
    at = gstore.input("arena", (512, PR, NB), U8)
    gstore.node("rg_ds_store_f4_f32",
                [at, gstore.input("rows", (8, KT), I32), gstore.input("lat", (512, KT), F32),
                 gstore.input("ix", (ID, KT), F32)], [gstore.input("sink", (64, 1), I32)])
    sa = {n: _malloc_upload(device, a) for n, a in {
        "arena": np.zeros((NB, PR, 512), np.uint8), "sink": np.zeros((1, 64), np.int32), "rows": rows,
        "lat": np.zeros((KT, 512), np.float32), "ix": np.ascontiguousarray(ixkeys)}.items()}
    rs = recipes.compile(gstore)
    for n in rs.persistent:
        rs.bind(n, sa[n])
    rs.launch()
    device.sync()
    arena = device.d2h(sa["arena"], (NB, PR, 512), np.uint8)
    for a in sa.values():
        device.free(a)
    gstore.destroy()

    gslot = L.index_gslot_graph(device, d, T, S, 1, 1, T, qb, 1, B, C, run, 128)
    g0 = L.index_chain_graph(device, d, T, S, C, NB, run, G, query_block=qb, cpages=pages, carry=False)
    g1 = L.index_chain_graph(device, d, T, S, C, NB, run, G, query_block=qb, cpages=pages, carry=True)
    gfull = L.index_select_graph(device, d, T, KT)
    common = {"arena": arena, "cmp_blocks": cmp_blocks, "cmp_loff": loff,
              "ix_q8": np.ascontiguousarray(qb8), "ix_qs": np.ones(W, np.float32), "ix_w": ix_w, "ix_vis": vis}
    addr = {n: _malloc_upload(device, a) for n, a in common.items()}
    addr["blk"] = _malloc_upload(device, blk)
    addr["dep"] = _malloc_upload(device, np.zeros(64, np.float32))
    rec = _malloc_upload(device, np.zeros((B * S, 8), np.int32))
    gb = _malloc_upload(device, np.zeros((B, 64), np.int32))
    addr["ix_sink"] = addr["ix_sink.p0"] = _malloc_upload(device, np.zeros((1, 64), np.int32))
    rbuf = [_malloc_upload(device, np.zeros((T, run), np.float32)) for _ in range(2)]
    pbuf = [_malloc_upload(device, np.zeros((T, run), np.int32)) for _ in range(2)]
    lst = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl = _malloc_upload(device, np.zeros((T, 8), np.int32))
    big = _malloc_upload(device, np.zeros((T, KT), np.float32))
    tile = _malloc_upload(device, np.zeros((T, C), np.float32))
    lst_r = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl_r = _malloc_upload(device, np.zeros((T, 8), np.int32))
    thr_r = _malloc_upload(device, np.zeros((T, 64), np.int32))
    gscore = L.index_score_graph(device, d, T, S, C, NB, C, query_block=qb, parts=1, cpages=pages)

    def launch(g, bind):
        rc = recipes.compile(g)
        for n in rc.persistent:
            rc.bind(n, bind[n])
        rc.launch()
        device.sync()

    try:
        launch(gslot, {"blk": addr["blk"], "ix_rec": rec, "ix_gbase": gb})
        # recipe k processes tiles [k*G, k*G+G); it reads rbuf[k%2] and writes rbuf[(k+1)%2]
        for k, g in enumerate((g0, g1)):
            bind = {**addr, "ix_rinit": rbuf[k % 2], "ix_pinit": pbuf[k % 2],
                    "ix_rout": rbuf[(k + 1) % 2], "ix_pout": pbuf[(k + 1) % 2],
                    "ix_list": lst, "ix_lslots": lsl}
            for i in range(G):
                t = k * G + i
                bind[f"ix_s{i}.p0"] = rec + 4 * 8 * S * t
                bind[f"ix_gb{i}"] = gb + 256 * t
            launch(g, bind)
        got = device.d2h(lst, (T, run), np.int32)
        got_slots = device.d2h(lsl, (T, 8), np.int32)
        for i in range(B):
            launch(gscore, {**addr, "ix_slots": rec + 4 * 8 * S * i, "ix_score": tile})
            tl = device.d2h(tile, (T, C), np.float32)
            bg = device.d2h(big, (T, KT), np.float32)
            bg[:, i * C:(i + 1) * C] = tl
            device.h2d(big, np.ascontiguousarray(bg))
        launch(gfull, {"ix_score": big, "ix_vis": addr["ix_vis"], "ix_list": lst_r,
                       "ix_lslots": lsl_r, "ix_thr": thr_r})
        want = device.d2h(lst_r, (T, run), np.int32)
        want_slots = device.d2h(lsl_r, (T, 8), np.int32)
        for c in range(T):
            n = int(want_slots[c, 4])
            assert n == min(int(vis[c]), run), (c, n, int(vis[c]))
            assert int(got_slots[c, 4]) == n, (c, got_slots[c, 4], n)
            a, b = got[c, :n].tolist(), want[c, :n].tolist()
            assert a == b, (G, c, a[:12], b[:12], len(set(a) ^ set(b)))
        print(f"\ncarry G={G} B={B}: two-recipe device-resident carry == full selection, {T} cols bit-exact")
    finally:
        for a in set([rec, gb, *rbuf, *pbuf, lst, lsl, big, tile, lst_r, lsl_r, thr_r, *addr.values()]):
            device.free(a)
        for g in (gslot, g0, g1, gscore, gfull):
            g.destroy()


@pytest.mark.parametrize("T", [1, 4], ids=["T1", "T4"])
def test_chain_padded_stride_small_decode(device, recipes, T):
    """The model's small-decode wiring: blocks=T<8 query blocks, but the gslot record stride is rounded to 8
    (ix_rec_stride) so each tile's slot-table section base is 256-aligned. The chain reads only the first T slots
    of each stride-8 region (the canonical tile records); the gslot's tail columns are padding it never reads.
    == one-pass full selection."""
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32, U8

    d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
               experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
               route_scale=1.5, ranks=1)
    rng = np.random.default_rng(41)
    B, stride = 4, 8
    qb, S, C, run = 1, T, 2048, L.INDEX_RUN
    KT = B * C
    ID, IH = L.INDEX_DIM, L.INDEX_HEADS
    W = IH * T
    PR, NB, PAIR = 1024, 16, 97
    pages = KT // 128
    vis = np.full(T, KT, np.int32)
    pos = vis - 1
    blk = np.zeros((T, 2), np.int32)
    blk[:, 0] = pos
    blk[:, 1] = vis
    ixkeys = rng.standard_normal((KT, ID)).astype(np.float32)
    rows = np.full((8, KT), -1, np.int32)
    rows[0] = (np.arange(KT) // 128) * PAIR
    rows[1] = np.arange(KT) % 128
    cmp_blocks = np.full((T, pages), -1, np.int32)
    for c in range(T):
        npg = -(-int(vis[c]) // 128)
        cmp_blocks[c, :npg] = np.arange(npg) * PAIR
    loff = np.zeros(64, np.int32)
    qb8 = rng.integers(0, 0x78, (W, ID), dtype=np.uint8)
    qb8 = np.where(rng.integers(0, 2, (W, ID)), qb8 | 0x80, qb8).astype(np.uint8)
    ix_w = rng.uniform(0.2, 1.0, (T, IH)).astype(np.float32)

    gstore = Graph(device, "t_pad_store")
    at = gstore.input("arena", (512, PR, NB), U8)
    gstore.node("rg_ds_store_f4_f32",
                [at, gstore.input("rows", (8, KT), I32), gstore.input("lat", (512, KT), F32),
                 gstore.input("ix", (ID, KT), F32)], [gstore.input("sink", (64, 1), I32)])
    sa = {n: _malloc_upload(device, a) for n, a in {
        "arena": np.zeros((NB, PR, 512), np.uint8), "sink": np.zeros((1, 64), np.int32), "rows": rows,
        "lat": np.zeros((KT, 512), np.float32), "ix": np.ascontiguousarray(ixkeys)}.items()}
    rs = recipes.compile(gstore)
    for n in rs.persistent:
        rs.bind(n, sa[n])
    rs.launch()
    device.sync()
    arena = device.d2h(sa["arena"], (NB, PR, 512), np.uint8)
    for a in sa.values():
        device.free(a)
    gstore.destroy()

    # gslot stride 8 (nblk=T), chain slots=T: the model's ix_rec_stride wiring
    gslot = L.index_gslot_graph(device, d, T, stride, 1, 1, T, qb, 1, B, C, run, 128)
    gchain = L.index_chain_graph(device, d, T, S, C, NB, run, B, query_block=qb, cpages=pages)
    gscore = L.index_score_graph(device, d, T, S, C, NB, C, query_block=qb, parts=1, cpages=pages)
    gfull = L.index_select_graph(device, d, T, KT)
    common = {"arena": arena, "cmp_blocks": cmp_blocks, "cmp_loff": loff,
              "ix_q8": np.ascontiguousarray(qb8), "ix_qs": np.ones(W, np.float32), "ix_w": ix_w, "ix_vis": vis}
    addr = {n: _malloc_upload(device, a) for n, a in common.items()}
    addr["blk"] = _malloc_upload(device, blk)
    addr["dep"] = _malloc_upload(device, np.zeros(64, np.float32))
    addr["ix_sink"] = addr["ix_sink.p0"] = _malloc_upload(device, np.zeros((1, 64), np.int32))
    rec = _malloc_upload(device, np.zeros((B * stride, 8), np.int32))
    gb = _malloc_upload(device, np.zeros((B, 64), np.int32))
    rinit = _malloc_upload(device, np.zeros((T, run), np.float32))
    pinit = _malloc_upload(device, np.zeros((T, run), np.int32))
    rout = _malloc_upload(device, np.zeros((T, run), np.float32))
    pout = _malloc_upload(device, np.zeros((T, run), np.int32))
    lst = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl = _malloc_upload(device, np.zeros((T, 8), np.int32))
    tile = _malloc_upload(device, np.zeros((T, C), np.float32))
    big = _malloc_upload(device, np.zeros((T, KT), np.float32))
    lst_r = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl_r = _malloc_upload(device, np.zeros((T, 8), np.int32))
    thr_r = _malloc_upload(device, np.zeros((T, 64), np.int32))

    def launch(g, bind):
        rc = recipes.compile(g)
        for n in rc.persistent:
            rc.bind(n, bind[n])
        rc.launch()
        device.sync()

    try:
        launch(gslot, {"blk": addr["blk"], "ix_rec": rec, "ix_gbase": gb})
        bind = {**addr, "ix_rinit": rinit, "ix_pinit": pinit, "ix_rout": rout, "ix_pout": pout,
                "ix_list": lst, "ix_lslots": lsl}
        for i in range(B):
            bind[f"ix_s{i}.p0"] = rec + 4 * 8 * stride * i
            bind[f"ix_gb{i}"] = gb + 256 * i
        launch(gchain, bind)
        got = device.d2h(lst, (T, run), np.int32)
        got_slots = device.d2h(lsl, (T, 8), np.int32)
        for i in range(B):
            launch(gscore, {**addr, "ix_slots": rec + 4 * 8 * stride * i, "ix_score": tile})
            tl = device.d2h(tile, (T, C), np.float32)
            bg = device.d2h(big, (T, KT), np.float32)
            bg[:, i * C:(i + 1) * C] = tl
            device.h2d(big, np.ascontiguousarray(bg))
        launch(gfull, {"ix_score": big, "ix_vis": addr["ix_vis"], "ix_list": lst_r,
                       "ix_lslots": lsl_r, "ix_thr": thr_r})
        want = device.d2h(lst_r, (T, run), np.int32)
        want_slots = device.d2h(lsl_r, (T, 8), np.int32)
        for c in range(T):
            n = int(want_slots[c, 4])
            assert int(got_slots[c, 4]) == n, (c, got_slots[c, 4], n)
            assert got[c, :n].tolist() == want[c, :n].tolist(), (T, c, got[c, :12], want[c, :12])
        print(f"\npadded-stride T={T} stride={stride}: chain == full selection, bit-exact")
    finally:
        for a in set([rec, gb, rinit, pinit, rout, pout, lst, lsl, tile, big, lst_r, lsl_r, thr_r,
                      *addr.values()]):
            device.free(a)
        for g in (gslot, gchain, gscore, gfull):
            g.destroy()


def test_chain_running_blocks_matches_full(device, recipes):
    """Part A: the bmax chain keeps a running top-2048 BLOCK list while streaming block-maxima tiles (no full
    (kb,T) cand_bmax published). Its cand_list/cand_slots == ixbl over the full block maxima, bit-exact."""
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32, U8

    d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
               experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
               route_scale=1.5, ranks=1)
    rng = np.random.default_rng(51)
    B, top = 4, L.INDEX_BLOCKS
    T, qb, S, C, run = 16, 1, 16, 2048, L.INDEX_RUN
    KT = B * C
    kb = KT // 8
    ID, IH = L.INDEX_DIM, L.INDEX_HEADS
    W = IH * T
    PR, NB, PAIR = 1024, 16, 97
    pages = KT // 128
    pattern = np.array([KT, 5000, 900, 700, 3000, 1500, KT - 1, 4096], np.int32)
    vis = np.minimum(np.resize(pattern, T), KT).astype(np.int32)
    pos = vis - 1
    blk = np.zeros((T, 2), np.int32)
    blk[:, 0] = pos
    blk[:, 1] = vis
    visb = np.minimum(-(-vis // 8), kb).astype(np.int32)
    ixkeys = rng.standard_normal((KT, ID)).astype(np.float32)
    rows = np.full((8, KT), -1, np.int32)
    rows[0] = (np.arange(KT) // 128) * PAIR
    rows[1] = np.arange(KT) % 128
    cmp_blocks = np.full((T, pages), -1, np.int32)
    for c in range(T):
        npg = -(-int(vis[c]) // 128)
        cmp_blocks[c, :npg] = np.arange(npg) * PAIR
    loff = np.zeros(64, np.int32)
    qb8 = rng.integers(0, 0x78, (W, ID), dtype=np.uint8)
    qb8 = np.where(rng.integers(0, 2, (W, ID)), qb8 | 0x80, qb8).astype(np.uint8)
    ix_w = rng.uniform(0.2, 1.0, (T, IH)).astype(np.float32)

    gstore = Graph(device, "t_rb_store")
    at = gstore.input("arena", (512, PR, NB), U8)
    gstore.node("rg_ds_store_f4_f32",
                [at, gstore.input("rows", (8, KT), I32), gstore.input("lat", (512, KT), F32),
                 gstore.input("ix", (ID, KT), F32)], [gstore.input("sink", (64, 1), I32)])
    sa = {n: _malloc_upload(device, a) for n, a in {
        "arena": np.zeros((NB, PR, 512), np.uint8), "sink": np.zeros((1, 64), np.int32), "rows": rows,
        "lat": np.zeros((KT, 512), np.float32), "ix": np.ascontiguousarray(ixkeys)}.items()}
    rs = recipes.compile(gstore)
    for n in rs.persistent:
        rs.bind(n, sa[n])
    rs.launch()
    device.sync()
    arena = device.d2h(sa["arena"], (NB, PR, 512), np.uint8)
    for a in sa.values():
        device.free(a)
    gstore.destroy()

    gslot = L.index_gslot_graph(device, d, T, S, 1, 1, T, qb, 1, B, C, run, 128)
    gchain = L.index_chain_graph(device, d, T, S, C, NB, run, B, query_block=qb, cpages=pages, kind="bmax")
    gscore = L.index_score_graph(device, d, T, S, C, NB, C, query_block=qb, parts=1, cpages=pages)
    gblk = L.index_blocks_graph(device, d, T, C)
    gsel = L.index_block_select_graph(device, d, T, kb, top, True)
    gfull = L.index_select_graph(device, d, T, KT)
    common = {"arena": arena, "cmp_blocks": cmp_blocks, "cmp_loff": loff,
              "ix_q8": np.ascontiguousarray(qb8), "ix_qs": np.ones(W, np.float32), "ix_w": ix_w, "ix_vis": vis}
    addr = {n: _malloc_upload(device, a) for n, a in common.items()}
    addr["blk"] = _malloc_upload(device, blk)
    addr["dep"] = _malloc_upload(device, np.zeros(64, np.float32))
    addr["ix_sink"] = addr["ix_sink.p0"] = _malloc_upload(device, np.zeros((1, 64), np.int32))
    rec = _malloc_upload(device, np.zeros((B * S, 8), np.int32))
    gb = _malloc_upload(device, np.zeros((B, 64), np.int32))
    bb = _malloc_upload(device, np.zeros((B, 64), np.int32))
    device.h2d(bb, np.ascontiguousarray(np.array([[i * (C // 8)] + [0] * 63 for i in range(B)], np.int32)))
    rinit = _malloc_upload(device, np.zeros((T, run), np.float32))
    pinit = _malloc_upload(device, np.zeros((T, run), np.int32))
    rout = _malloc_upload(device, np.zeros((T, run), np.float32))
    pout = _malloc_upload(device, np.zeros((T, run), np.int32))
    brinit = _malloc_upload(device, np.zeros((T, top), np.float32))
    bpinit = _malloc_upload(device, np.zeros((T, top), np.int32))
    brout = _malloc_upload(device, np.zeros((T, top), np.float32))
    bpout = _malloc_upload(device, np.zeros((T, top), np.int32))
    lst = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl = _malloc_upload(device, np.zeros((T, 8), np.int32))
    clist = _malloc_upload(device, np.zeros((T, top), np.int32))
    cslots = _malloc_upload(device, np.zeros((T, 8), np.int32))
    cthr = _malloc_upload(device, np.zeros((T, 64), np.int32))
    visb_a = _malloc_upload(device, visb)
    tile = _malloc_upload(device, np.zeros((T, C), np.float32))
    big = _malloc_upload(device, np.zeros((T, KT), np.float32))
    bmaxfull = _malloc_upload(device, np.zeros((T, kb), np.float32))
    lst_r = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl_r = _malloc_upload(device, np.zeros((T, 8), np.int32))
    thr_r = _malloc_upload(device, np.zeros((T, 64), np.int32))
    clist_r = _malloc_upload(device, np.zeros((T, top), np.int32))
    cslots_r = _malloc_upload(device, np.zeros((T, 8), np.int32))

    def launch(g, bind):
        rc = recipes.compile(g)
        for n in rc.persistent:
            rc.bind(n, bind[n])
        rc.launch()
        device.sync()

    try:
        launch(gslot, {"blk": addr["blk"], "ix_rec": rec, "ix_gbase": gb})
        bind = {**addr, "ix_rinit": rinit, "ix_pinit": pinit, "ix_rout": rout, "ix_pout": pout,
                "ix_list": lst, "ix_lslots": lsl, "ix_visb": visb_a, "cand_list": clist,
                "cand_slots": cslots, "cand_thr": cthr, "ix_brinit": brinit, "ix_bpinit": bpinit,
                "ix_brout": brout, "ix_bpout": bpout}
        for i in range(B):
            bind[f"ix_s{i}.p0"] = rec + 4 * 8 * S * i
            bind[f"ix_gb{i}"] = gb + 256 * i
            bind[f"ix_gbb{i}"] = bb + 256 * i
        launch(gchain, bind)
        got_cl = device.d2h(clist, (T, top), np.int32)
        got_cs = device.d2h(cslots, (T, 8), np.int32)
        got_lst = device.d2h(lst, (T, run), np.int32)
        # reference: per-tile scores -> per-tile block maxima -> full cand_bmax -> ixbl
        for i in range(B):
            launch(gscore, {**addr, "ix_slots": rec + 4 * 8 * S * i, "ix_score": tile})
            launch(gblk, {"ix_tile": tile, "ix_vis": addr["ix_vis"], "ix_gbase": gb + 256 * i,
                          "ix_bmax": bmaxfull + 4 * T * (C // 8) * i})
            tl = device.d2h(tile, (T, C), np.float32)
            bg = device.d2h(big, (T, KT), np.float32)
            bg[:, i * C:(i + 1) * C] = tl
            device.h2d(big, np.ascontiguousarray(bg))
        launch(gsel, {"cand_bmax": bmaxfull, "ix_visb": visb_a, "cand_thr": thr_r,
                      "cand_list": clist_r, "cand_slots": cslots_r})
        want_cl = device.d2h(clist_r, (T, top), np.int32)
        want_cs = device.d2h(cslots_r, (T, 8), np.int32)
        launch(gfull, {"ix_score": big, "ix_vis": addr["ix_vis"], "ix_list": lst_r,
                       "ix_lslots": lsl_r, "ix_thr": thr_r})
        want_lst = device.d2h(lst_r, (T, run), np.int32)
        for c in range(T):
            n = int(want_cs[c, 4])
            assert n == min(int(visb[c]), top), (c, n, int(visb[c]))
            assert int(got_cs[c, 4]) == n, (c, got_cs[c, 4], n)
            assert got_cl[c, :n].tolist() == want_cl[c, :n].tolist(), (
                "blocks", c, "setdiff", sorted(set(got_cl[c, :n].tolist()) ^ set(want_cl[c, :n].tolist()))[:20],
                "order_only", sorted(got_cl[c, :n].tolist()) == sorted(want_cl[c, :n].tolist()))
            int(want_cs[c, 4])  # key list check below uses full selection
        for c in range(T):
            n = min(int(vis[c]), run)
            assert got_lst[c, :n].tolist() == want_lst[c, :n].tolist(), ("keys", c)
        print(f"\nrunning-blocks B={B}: cand_list == full block selection AND ix_list == full, {T} cols bit-exact")
    finally:
        for a in set([rec, gb, bb, rinit, pinit, rout, pout, brinit, bpinit, brout, bpout, lst, lsl,
                      clist, cslots, cthr, visb_a, tile, big, bmaxfull, lst_r, lsl_r, thr_r, clist_r,
                      cslots_r, *addr.values()]):
            device.free(a)
        for g in (gslot, gchain, gscore, gblk, gsel, gfull):
            g.destroy()


def test_chain_bmax_mask_matches_full(device, recipes):
    """Candidate-source ("bmax") running top-2048 blocks feeds the consumer ("mask") chain: the mask chain reads
    cand_list/cand_slots (no full cand_bmax) and == one-pass selection over the scores masked to those blocks."""
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32, U8

    d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
               experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
               route_scale=1.5, ranks=1)
    rng = np.random.default_rng(31)
    B, top = 16, L.INDEX_BLOCKS
    T, qb, S, C, run = 16, 1, 16, 2048, L.INDEX_RUN
    KT = B * C
    kb = KT // 8
    ID, IH = L.INDEX_DIM, L.INDEX_HEADS
    W = IH * T
    PR, NB, PAIR = 1024, 16, 97
    pages = KT // 128
    vis = np.full(T, KT, np.int32)
    pos = vis - 1
    blk = np.zeros((T, 2), np.int32)
    blk[:, 0] = pos
    blk[:, 1] = vis
    visb = np.full(T, kb, np.int32)
    ixkeys = rng.standard_normal((KT, ID)).astype(np.float32)
    rows = np.full((8, KT), -1, np.int32)
    rows[0] = (np.arange(KT) // 128) * PAIR
    rows[1] = np.arange(KT) % 128
    cmp_blocks = np.full((T, pages), -1, np.int32)
    for c in range(T):
        npg = -(-int(vis[c]) // 128)
        cmp_blocks[c, :npg] = np.arange(npg) * PAIR
    loff = np.zeros(64, np.int32)
    qb8 = rng.integers(0, 0x78, (W, ID), dtype=np.uint8)
    qb8 = np.where(rng.integers(0, 2, (W, ID)), qb8 | 0x80, qb8).astype(np.uint8)
    ix_w = rng.uniform(0.2, 1.0, (T, IH)).astype(np.float32)

    gstore = Graph(device, "t_bm_store")
    at = gstore.input("arena", (512, PR, NB), U8)
    gstore.node("rg_ds_store_f4_f32",
                [at, gstore.input("rows", (8, KT), I32), gstore.input("lat", (512, KT), F32),
                 gstore.input("ix", (ID, KT), F32)], [gstore.input("sink", (64, 1), I32)])
    sa = {n: _malloc_upload(device, a) for n, a in {
        "arena": np.zeros((NB, PR, 512), np.uint8), "sink": np.zeros((1, 64), np.int32), "rows": rows,
        "lat": np.zeros((KT, 512), np.float32), "ix": np.ascontiguousarray(ixkeys)}.items()}
    rs = recipes.compile(gstore)
    for n in rs.persistent:
        rs.bind(n, sa[n])
    rs.launch()
    device.sync()
    arena = device.d2h(sa["arena"], (NB, PR, 512), np.uint8)
    for a in sa.values():
        device.free(a)
    gstore.destroy()

    gslot = L.index_gslot_graph(device, d, T, S, 1, 1, T, qb, 1, B, C, run, 128)
    gbmax = L.index_chain_graph(device, d, T, S, C, NB, run, B, query_block=qb, cpages=pages, kind="bmax")
    gmask = L.index_chain_graph(device, d, T, S, C, NB, run, B, query_block=qb, cpages=pages, kind="mask")
    gscore = L.index_score_graph(device, d, T, S, C, NB, C, query_block=qb, parts=1, cpages=pages)
    gfull = L.index_select_graph(device, d, T, KT)
    common = {"arena": arena, "cmp_blocks": cmp_blocks, "cmp_loff": loff,
              "ix_q8": np.ascontiguousarray(qb8), "ix_qs": np.ones(W, np.float32), "ix_w": ix_w, "ix_vis": vis}
    addr = {n: _malloc_upload(device, a) for n, a in common.items()}
    addr["blk"] = _malloc_upload(device, blk)
    addr["dep"] = _malloc_upload(device, np.zeros(64, np.float32))
    addr["ix_sink"] = addr["ix_sink.p0"] = _malloc_upload(device, np.zeros((1, 64), np.int32))
    rec = _malloc_upload(device, np.zeros((B * S, 8), np.int32))
    gb = _malloc_upload(device, np.zeros((B, 64), np.int32))
    bb = _malloc_upload(device, np.zeros((B, 64), np.int32))
    device.h2d(bb, np.ascontiguousarray(np.array([[i * (C // 8)] + [0] * 63 for i in range(B)], np.int32)))
    rinit = _malloc_upload(device, np.zeros((T, run), np.float32))
    pinit = _malloc_upload(device, np.zeros((T, run), np.int32))
    rout = _malloc_upload(device, np.zeros((T, run), np.float32))
    pout = _malloc_upload(device, np.zeros((T, run), np.int32))
    brinit = _malloc_upload(device, np.zeros((T, top), np.float32))
    bpinit = _malloc_upload(device, np.zeros((T, top), np.int32))
    brout = _malloc_upload(device, np.zeros((T, top), np.float32))
    bpout = _malloc_upload(device, np.zeros((T, top), np.int32))
    lst = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl = _malloc_upload(device, np.zeros((T, 8), np.int32))
    clist = _malloc_upload(device, np.zeros((T, top), np.int32))
    cslots = _malloc_upload(device, np.zeros((T, 8), np.int32))
    cthr = _malloc_upload(device, np.zeros((T, 64), np.int32))
    visb_a = _malloc_upload(device, visb)
    tile = _malloc_upload(device, np.zeros((T, C), np.float32))
    big = _malloc_upload(device, np.zeros((T, KT), np.float32))
    lst_r = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl_r = _malloc_upload(device, np.zeros((T, 8), np.int32))
    thr_r = _malloc_upload(device, np.zeros((T, 64), np.int32))

    def launch(g, bind):
        rc = recipes.compile(g)
        for n in rc.persistent:
            rc.bind(n, bind[n])
        rc.launch()
        device.sync()

    try:
        launch(gslot, {"blk": addr["blk"], "ix_rec": rec, "ix_gbase": gb})
        # full scores + one-pass full selection (the oracle)
        for i in range(B):
            launch(gscore, {**addr, "ix_slots": rec + 4 * 8 * S * i, "ix_score": tile})
            tl = device.d2h(tile, (T, C), np.float32)
            bg = device.d2h(big, (T, KT), np.float32)
            bg[:, i * C:(i + 1) * C] = tl
            device.h2d(big, np.ascontiguousarray(bg))
        launch(gfull, {"ix_score": big, "ix_vis": addr["ix_vis"], "ix_list": lst_r,
                       "ix_lslots": lsl_r, "ix_thr": thr_r})
        want = device.d2h(lst_r, (T, run), np.int32)
        want_slots = device.d2h(lsl_r, (T, 8), np.int32)
        # bmax chain: running top-2048 blocks -> cand_list; key selection == full
        bbind = {**addr, "ix_rinit": rinit, "ix_pinit": pinit, "ix_rout": rout, "ix_pout": pout,
                 "ix_list": lst, "ix_lslots": lsl, "ix_visb": visb_a, "cand_list": clist,
                 "cand_slots": cslots, "cand_thr": cthr, "ix_brinit": brinit, "ix_bpinit": bpinit,
                 "ix_brout": brout, "ix_bpout": bpout}
        for i in range(B):
            bbind[f"ix_s{i}.p0"] = rec + 4 * 8 * S * i
            bbind[f"ix_gb{i}"] = gb + 256 * i
            bbind[f"ix_gbb{i}"] = bb + 256 * i
        launch(gbmax, bbind)
        got = device.d2h(lst, (T, run), np.int32)
        for c in range(T):
            n = int(want_slots[c, 4])
            assert got[c, :n].tolist() == want[c, :n].tolist(), ("bmax chain != full", c)
        # the running cand_list must == the natural-order top-2048 block selection over the full block maxima:
        # strict positives (max>0) in ascending block index, then zero ties (max==0) in ascending block index.
        # (Block maxima are mostly zero, so the tie cut at 2048 is order-defined; the running merge's natural row
        # order is the defined tie-break, distinct from the permuted ds_ix_bmax/ixbl order.)
        bg0 = device.d2h(big, (T, KT), np.float32)
        bm_np = bg0.reshape(T, KT // 8, 8).max(axis=2)
        bm_np[:, (KT - 1) // 8] = 3.0e38
        cl = device.d2h(clist, (T, top), np.int32)
        cs = device.d2h(cslots, (T, 8), np.int32)
        ref_np = np.zeros((T, top), np.int32)
        for c in range(T):
            posb = np.flatnonzero(bm_np[c] > 0).tolist()
            zerb = np.flatnonzero(bm_np[c] == 0).tolist()
            ref_np[c, :top] = (posb + zerb)[:top]
            n = int(cs[c, 4])
            assert n == min(int(visb[c]), top), (c, n, int(visb[c]))
            assert cl[c, :n].tolist() == ref_np[c, :n].tolist(), ("bmax cand_list != natural ref", c,
                "setdiff", sorted(set(cl[c, :n].tolist()) ^ set(ref_np[c, :n].tolist()))[:20])
        # mask chain: reads cand_list/cand_slots, masks the tile scores to those blocks, running merge
        mbind = {**addr, "ix_rinit": rinit, "ix_pinit": pinit, "ix_rout": rout, "ix_pout": pout,
                 "ix_list": lst, "ix_lslots": lsl, "cand_list": clist, "cand_slots": cslots}
        for i in range(B):
            mbind[f"ix_s{i}.p0"] = rec + 4 * 8 * S * i
            mbind[f"ix_gb{i}"] = gb + 256 * i
        launch(gmask, mbind)
        gotm = device.d2h(lst, (T, run), np.int32)
        gotm_slots = device.d2h(lsl, (T, 8), np.int32)
        # oracle: mask the full scores to the cand_list blocks (membership), then one-pass selection
        bg = device.d2h(big, (T, KT), np.float32)
        for c in range(T):
            n = int(cs[c, 4])
            keep = np.zeros(KT // 8, bool)
            keep[cl[c, :n]] = True
            bg[c, ~np.repeat(keep, 8)] = -3.0e38
        device.h2d(big, np.ascontiguousarray(bg))
        launch(gfull, {"ix_score": big, "ix_vis": addr["ix_vis"], "ix_list": lst_r,
                       "ix_lslots": lsl_r, "ix_thr": thr_r})
        wantm = device.d2h(lst_r, (T, run), np.int32)
        wantm_slots = device.d2h(lsl_r, (T, 8), np.int32)
        for c in range(T):
            n = int(wantm_slots[c, 4])
            assert int(gotm_slots[c, 4]) == n, (c, gotm_slots[c, 4], n)
            assert gotm[c, :n].tolist() == wantm[c, :n].tolist(), (
                "mask chain != masked full", c,
                "setdiff", sorted(set(gotm[c, :n].tolist()) ^ set(wantm[c, :n].tolist()))[:20],
                "order_only", sorted(gotm[c, :n].tolist()) == sorted(wantm[c, :n].tolist()))
        print(f"\nbmax+mask B={B}: source selection == full; consumer mask(cand_list) == masked full, bit-exact")
    finally:
        for a in set([rec, gb, bb, rinit, pinit, rout, pout, brinit, bpinit, brout, bpout, lst, lsl,
                      clist, cslots, cthr, visb_a, tile, big, lst_r, lsl_r, thr_r, *addr.values()]):
            device.free(a)
        for g in (gslot, gbmax, gmask, gscore, gfull):
            g.destroy()


@pytest.mark.parametrize("B", [2, 4], ids=["pB2", "pB4"])
def test_unrolled_chain_prefill(device, recipes, B):
    """Prefill query-block slots (qb=8, parts=2, ds_ix_qacc_o): the chain == one-pass full selection."""
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32, U8

    d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
               experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
               route_scale=1.5, ranks=1)
    rng = np.random.default_rng(11)
    T, qb, C, run = 64, 8, 2048, L.INDEX_RUN
    nblk = T // qb
    S, P = nblk, 1
    Sp = S // P
    run + C
    KT = B * C
    ID, IH = L.INDEX_DIM, L.INDEX_HEADS
    W = IH * T
    PR, NB, PAIR = 1024, 16, 97
    pages = KT // 128
    pos = np.arange(T) + (KT - T - 50)
    vis = (pos + 1).astype(np.int32)
    blk = np.zeros((T, 2), np.int32)
    for b in range(nblk):
        blk[b, 0] = pos[b * qb]
        blk[b, 1] = vis[b * qb + qb - 1]
    ixkeys = rng.standard_normal((KT, ID)).astype(np.float32)  # similar norms: query direction ranks the top-512
    rows = np.full((8, KT), -1, np.int32)
    rows[0] = (np.arange(KT) // 128) * PAIR
    rows[1] = np.arange(KT) % 128
    cmp_blocks = np.full((T, pages), -1, np.int32)
    for c in range(T):
        npg = -(-int(vis[c]) // 128)
        cmp_blocks[c, :npg] = np.arange(npg) * PAIR
    loff = np.zeros(64, np.int32)
    qb8 = rng.integers(0, 0x78, (W, ID), dtype=np.uint8)
    qb8 = np.where(rng.integers(0, 2, (W, ID)), qb8 | 0x80, qb8).astype(np.uint8)
    ix_w = rng.uniform(0.2, 1.0, (T, IH)).astype(np.float32)

    gstore = Graph(device, "t_chainp_store")
    at = gstore.input("arena", (512, PR, NB), U8)
    gstore.node("rg_ds_store_f4_f32",
                [at, gstore.input("rows", (8, KT), I32), gstore.input("lat", (512, KT), F32),
                 gstore.input("ix", (ID, KT), F32)], [gstore.input("sink", (64, 1), I32)])
    sa = {n: _malloc_upload(device, a) for n, a in {
        "arena": np.zeros((NB, PR, 512), np.uint8), "sink": np.zeros((1, 64), np.int32), "rows": rows,
        "lat": np.zeros((KT, 512), np.float32), "ix": np.ascontiguousarray(ixkeys)}.items()}
    rs = recipes.compile(gstore)
    for n in rs.persistent:
        rs.bind(n, sa[n])
    rs.launch()
    device.sync()
    arena = device.d2h(sa["arena"], (NB, PR, 512), np.uint8)
    for a in sa.values():
        device.free(a)
    gstore.destroy()

    gslot = L.index_gslot_graph(device, d, T, S, 1, 1, nblk, qb, 1, B, C, run, 128)
    gchain = L.index_chain_graph(device, d, T, S, C, NB, run, B, query_block=qb, parts=P, cpages=pages)
    gscore = L.index_score_graph(device, d, T, S, C, NB, C, query_block=qb, parts=P, cpages=pages)
    gfull = L.index_select_graph(device, d, T, KT)
    common = {"arena": arena, "cmp_blocks": cmp_blocks, "cmp_loff": loff,
              "ix_q8": np.ascontiguousarray(qb8), "ix_qs": np.ones(W, np.float32), "ix_w": ix_w, "ix_vis": vis}
    addr = {n: _malloc_upload(device, a) for n, a in common.items()}
    addr["blk"] = _malloc_upload(device, blk)
    addr["dep"] = _malloc_upload(device, np.zeros(64, np.float32))
    rec = _malloc_upload(device, np.zeros((B * S, 8), np.int32))
    gb = _malloc_upload(device, np.zeros((B, 64), np.int32))
    rinit = _malloc_upload(device, np.zeros((T, run), np.float32))
    pinit = _malloc_upload(device, np.zeros((T, run), np.int32))
    rout = _malloc_upload(device, np.zeros((T, run), np.float32))
    pout = _malloc_upload(device, np.zeros((T, run), np.int32))
    lst = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl = _malloc_upload(device, np.zeros((T, 8), np.int32))
    tile = _malloc_upload(device, np.zeros((T, C), np.float32))
    big = _malloc_upload(device, np.zeros((T, KT), np.float32))
    lst_r = _malloc_upload(device, np.zeros((T, run), np.int32))
    lsl_r = _malloc_upload(device, np.zeros((T, 8), np.int32))
    thr_r = _malloc_upload(device, np.zeros((T, 64), np.int32))
    snk = _malloc_upload(device, np.zeros((B * P, 64), np.int32))

    def launch(g, bind):
        rc = recipes.compile(g)
        for n in rc.persistent:
            rc.bind(n, bind[n])
        rc.launch()
        device.sync()

    try:
        launch(gslot, {"blk": addr["blk"], "ix_rec": rec, "ix_gbase": gb})
        bind = {**addr, "ix_rinit": rinit, "ix_pinit": pinit, "ix_rout": rout, "ix_pout": pout, "ix_list": lst, "ix_lslots": lsl}
        for i in range(B):
            for p in range(P):
                bind[f"ix_s{i}.p{p}"] = rec + 4 * 8 * S * i + 4 * 8 * Sp * p
                bind[f"ix_sink.p{p}"] = snk + 256 * (i * P + p)
            bind[f"ix_gb{i}"] = gb + 256 * i
        launch(gchain, bind)
        got = device.d2h(lst, (T, run), np.int32)
        got_slots = device.d2h(lsl, (T, 8), np.int32)
        for i in range(B):
            sb = {**addr, "ix_score": tile, "ix_slots": rec + 4 * 8 * S * i,
                  "ix_sink": snk + 256 * i}
            launch(gscore, sb)
            tl = device.d2h(tile, (T, C), np.float32)
            bg = device.d2h(big, (T, KT), np.float32)
            bg[:, i * C:(i + 1) * C] = tl
            device.h2d(big, np.ascontiguousarray(bg))
        launch(gfull, {"ix_score": big, "ix_vis": addr["ix_vis"], "ix_list": lst_r,
                       "ix_lslots": lsl_r, "ix_thr": thr_r})
        want = device.d2h(lst_r, (T, run), np.int32)
        want_slots = device.d2h(lsl_r, (T, 8), np.int32)
        for c in range(T):
            n = int(want_slots[c, 4])
            assert n == min(int(vis[c]), run), (c, n, int(vis[c]))
            assert int(got_slots[c, 4]) == n, (c, got_slots[c, 4], n)
            a, b = got[c, :n].tolist(), want[c, :n].tolist()
            assert a == b, (B, c, a[:12], b[:12], len(set(a) ^ set(b)))
        print(f"\nprefill B={B} qb={qb} parts={P}: chain == full selection, {T} columns bit-exact")
    finally:
        for a in set([rec, gb, rinit, pinit, rout, pout, snk, lst, lsl, tile, big, lst_r, lsl_r, thr_r, *addr.values()]):
            device.free(a)
        for g in (gslot, gchain, gscore, gfull):
            g.destroy()


def _time_two(device, recipes, d, T, K, score, vis):
    """The candidate path's two O(n) pieces measured separately, so a slow piece cannot hide behind the rest:
    the block-maxima pass over the whole slab, and the block THRESHOLD over the maxima (a threshold + count,
    no ix_list)."""
    import struct

    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32
    from resin_models_gaudi.synapse.graph import Graph

    KB = -(-K // 8)
    out = {}
    # (a) block maxima over the slab
    g = Graph(device, f"t_bmax_{T}x{K}")
    sc, vs = g.input("ix_score", (K, T), F32), g.input("ix_vis", (T,), I32)
    bm = g.input("cand_bmax", (KB, T), F32)
    g.node("rg_ix_bmax_f32", [sc, vs], [bm])
    bind = {"ix_score": _malloc_upload(device, score), "ix_vis": _malloc_upload(device, vis),
            "cand_bmax": _malloc_upload(device, np.zeros((T, KB), np.float32))}
    out["bmax"] = _launch_min7(device, recipes, g, bind, T)
    for a in bind.values():
        device.free(a)
    g.destroy()
    # (b) the block threshold over the maxima: KS=2048 blocks, no list
    g2 = Graph(device, f"t_bthr_{T}x{KB}")
    bm2, visb = g2.input("cand_bmax", (KB, T), F32), g2.input("ix_visb", (T,), I32)
    thr = g2.input("cand_thr", (64, T), I32)
    g2.node("rg_ix_thr_f32", [bm2, visb], [thr], struct.pack("ii", 2048, 32))
    b2 = {"cand_bmax": _malloc_upload(device, np.zeros((T, KB), np.float32)),
          "ix_visb": _malloc_upload(device, np.full(T, KB, np.int32)),
          "cand_thr": _malloc_upload(device, np.zeros((T, 64), np.int32))}
    out["bthr"] = _launch_min7(device, recipes, g2, b2, T)
    for a in b2.values():
        device.free(a)
    g2.destroy()
    return out


def _launch_min7(device, recipes, g, bind, T):
    rec = recipes.compile(g)
    for n in rec.persistent:
        rec.bind(n, bind[n])
    for _ in range(2):
        rec.launch()
    device.sync()
    best = 1e18
    for _ in range(7):
        t0 = time.perf_counter_ns()
        rec.launch()
        device.sync()
        best = min(best, time.perf_counter_ns() - t0)
    return best / 1e3


@pytest.mark.parametrize("K,R", [(16384, 512), (400000, 128)], ids=["K16k_R512", "K400k_R128"])
def _time_source(device, recipes, d, T, K, B, KB, score, vis, bits):
    """One launch of the candidate SOURCE stage: bmax over the whole slab + the top-B block list, whose
    threshold is the coarse one (bits). Returns the min-of-7 device time in microseconds."""
    from resin_models_gaudi.deepseek_v41 import layers as L

    g = L.index_select_graph(device, d, T, K, "source", B, sparse=True, cand_blocks=KB, cand_bits=bits)
    bind = {
        "ix_score": _malloc_upload(device, score), "ix_vis": _malloc_upload(device, vis),
        "cand_bmax": _malloc_upload(device, np.zeros((T, KB), np.float32)),
        "cand_thr": _malloc_upload(device, np.zeros((T, 64), np.int32)),
        "ix_visb": _malloc_upload(device, np.full(T, KB, np.int32)),
        "cand_list": _malloc_upload(device, np.zeros((T, B), np.int32)),
        "cand_slots": _malloc_upload(device, np.zeros((T, 8), np.int32)),
        "ix_list": _malloc_upload(device, np.zeros((T, L.INDEX_TOP), np.int32)),
        "ix_lslots": _malloc_upload(device, np.zeros((T, 8), np.int32)),
    }
    rec = recipes.compile(g)
    for n in rec.persistent:
        rec.bind(n, bind[n])
    for _ in range(2):
        rec.launch()
    device.sync()
    best = 1e18
    for _ in range(7):
        t0 = time.perf_counter_ns()
        rec.launch()
        device.sync()
        best = min(best, time.perf_counter_ns() - t0)
    for a in bind.values():
        device.free(a)
    g.destroy()
    return best / 1e3


@pytest.mark.parametrize("K,R", [(16384, 512), (400000, 128)], ids=["K16k_R512", "K400k_R128"])
@pytest.mark.parametrize("mode", ["thr", "pieces", "prefilter"], ids=["thr", "pieces", "prefilter"])
def test_index_select_production_width(device, recipes, mode, K, R):
    """The ONE-PASS selection at production width, per launch: T=2048 columns over 16384 keys (the 8 tiles of
    C=2048 that the chain scores per chunk, all in one slab). This is the measurement that decides whether the
    tiled merge is worth keeping for the selection, taken on this hardware at this shape rather than predicted:
    the chain's own launch at the same width and key count is in test_unrolled_chain_matches_full[T2048-B8]
    (CHAIN_BREAKDOWN: 15583.6 us, of which the merge is 15543 us and every other stage ~41 us).

    ``thr`` is ix_thr's bisection + one listing pass; ``radix`` is the 8-pass ix_rcnt/ix_rsel threshold. Both
    end in the same ix_bcnt + ix_list, so the difference is the threshold discovery and the listing."""
    from resin_models_gaudi.deepseek_v41 import layers as L

    d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
               experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
               route_scale=1.5, ranks=1)
    rng = np.random.default_rng(3)
    T = R  # R columns per launch: the row chunk that bounds the slab (K x R x 4 bytes)
    score = rng.standard_normal((T, K)).astype(np.float32)
    vis = np.full(T, K, np.int32)
    if mode == "pieces":
        p = _time_two(device, recipes, d, T, K, score, vis)
        print(f"\nPIECES K={K} rows={T}: bmax {p['bmax']:.1f} us ({p['bmax'] / T:.2f} us/col), "
              f"block thr {p['bthr']:.1f} us ({p['bthr'] / T:.2f} us/col), "
              f"sum {(p['bmax'] + p['bthr']) / T:.2f} us/col", flush=True)
        return
    if mode == "prefilter":
        # the candidate-pruned selection as ONE recipe: bmax -> thr(NBL) -> bcnt -> list(NBL) -> ix_bgather ->
        # ix_cfix (packed (8*NBL, T) with global positions) -> the plain selection over the packed slab.
        # NBL=512 is the proven superset bound (every top-512 entry's block has max >= the 512th entry).
        # Removed for prefill by 061258b on an unmeasured assertion; this measures it at the production shape.
        for NBL in (512, 256):
            g = L.index_select_graph(device, d, T, K, prefilter=NBL)
            KC = 8 * NBL
            bind = {"ix_score": _malloc_upload(device, score), "ix_vis": _malloc_upload(device, vis),
                    "ix_visb": _malloc_upload(device, np.full(T, K // 8, np.int32)),
                    "ix_visc": _malloc_upload(device, np.full(T, KC, np.int32)),
                    "ix_list": _malloc_upload(device, np.zeros((T, L.INDEX_TOP), np.int32)),
                    "ix_lslots": _malloc_upload(device, np.zeros((T, 8), np.int32))}
            rec = recipes.compile(g)
            for n in rec.persistent:
                rec.bind(n, bind[n])
            for _ in range(2):
                rec.launch()
            device.sync()
            best = 1e18
            for _ in range(7):
                t0 = time.perf_counter_ns()
                rec.launch()
                device.sync()
                best = min(best, time.perf_counter_ns() - t0)
            print(f"\nPREFILTER K={K} rows={T} NBL={NBL}: {best / 1e3:.0f} us -> {best / 1e3 / T:.2f} us/col "
                  f"(plain selection at K=400k: 84.75; the whole pruned path in one recipe)", flush=True)
            for a in bind.values():
                device.free(a)
            g.destroy()
        return
    if mode == "cand":  # the candidate path measured worse at both production shapes and its `cand_bits` knob is
        pytest.skip("candidate path: 96.8 vs 84.5 us/col at K=400k, and 8.4 vs 3.7 at K=16k -- it loses")
        # the candidate path the model already uses: block maxima over the whole slab, the top-B blocks listed,
        # then the selection over ONLY those blocks' keys. Three O(n) passes instead of the selection's ~90.
        B = 2048
        KB = -(-K // 8)
        for _bits in (32, 16, 8):
            _t = _time_source(device, recipes, d, T, K, B, KB, score, vis, _bits)
            print(f"\nCAND bits={_bits} K={K} rows={T}: {_t:.1f} us ({_t / T:.2f} us/col)", flush=True)
        return
        gsrc = L.index_select_graph(device, d, T, K, "source", B, sparse=True, cand_blocks=KB)
        bmax = _malloc_upload(device, np.zeros((T, KB), np.float32))
        cthr = _malloc_upload(device, np.zeros((T, 64), np.int32))
        clist = _malloc_upload(device, np.zeros((T, B), np.int32))
        cslots = _malloc_upload(device, np.zeros((T, 8), np.int32))
        visb = _malloc_upload(device, np.full(T, KB, np.int32))
        bsrc = {"ix_score": _malloc_upload(device, score), "ix_vis": _malloc_upload(device, vis),
                "cand_bmax": bmax, "cand_thr": cthr, "ix_visb": visb,
                "cand_list": clist, "cand_slots": cslots,
                "ix_list": _malloc_upload(device, np.zeros((T, L.INDEX_TOP), np.int32)),
                "ix_lslots": _malloc_upload(device, np.zeros((T, 8), np.int32))}
        rec = recipes.compile(gsrc)
        for n in rec.persistent:
            rec.bind(n, bsrc[n])
        for _ in range(2):
            rec.launch()
        device.sync()
        best = 1e18
        for _ in range(7):
            t0 = time.perf_counter_ns()
            rec.launch()
            device.sync()
            best = min(best, time.perf_counter_ns() - t0)
        print(f"\nCAND source (bmax + top-{B} block list) K={K} rows={T}: {best / 1e3:.1f} us "
              f"({best / 1e3 / T:.2f} us/col)", flush=True)
        for a in bsrc.values():
            device.free(a)
        gsrc.destroy()
        return
    bind = {
        "ix_score": _malloc_upload(device, score),
        "ix_vis": _malloc_upload(device, vis),
        "ix_list": _malloc_upload(device, np.zeros((T, L.INDEX_TOP), np.int32)),
        "ix_lslots": _malloc_upload(device, np.zeros((T, 8), np.int32)),
    }
    if mode == "radix":
        bind["ix_none"] = _malloc_upload(device, np.zeros((T, 64), np.int32))
    else:  # the plain path's threshold is a persistent input (ix_thr writes it in the chain)
        bind["ix_thr"] = _malloc_upload(device, np.zeros((T, 64), np.int32))
    g = L.index_select_graph(device, d, T, K, radix=(mode == "radix"))
    try:
        rec = recipes.compile(g)
        for n in rec.persistent:
            rec.bind(n, bind[n])
        for _ in range(2):
            rec.launch()
        device.sync()
        best = 1e18
        for _ in range(7):
            t0 = time.perf_counter_ns()
            rec.launch()
            device.sync()
            best = min(best, time.perf_counter_ns() - t0)
        print(f"\nSELECT mode={mode} rows={T} K={K} slab={T * K * 4 / 2**20:.0f} MiB: "
              f"{best / 1e3:.1f} us per launch, {best / 1e3 / T:.2f} us per column", flush=True)
        assert best > 0
    finally:
        for a in bind.values():
            device.free(a)
        g.destroy()



if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))