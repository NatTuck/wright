"""Shared fixtures for the Gaudi model tests.

`device` and `recipes` were duplicated in several test modules; a new test file could not see them at all, which
is why the rows-arm tools could not be written without a boot. Defined once here, pytest makes them available to
every module in this directory, and a module that defines its own still shadows this one harmlessly.
"""
from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="session")
def device():
    """One Gaudi card for the session; skips the test if none is free (the space shares cards with siblings)."""
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


@pytest.fixture(scope="session")
def recipes(device, tmp_path_factory):
    """The recipe cache: compile once per graph shape, reuse across tests.

    Set ``RESIN_GAUDI_TEST_CACHE`` to keep the compiled graphs across pytest processes too:
    RecipeCache artifacts are keyed by graph identity (``{name}-{identity[:32]}.recipe``,
    where the identity covers the kernel digests and glue), so a stable directory can never
    serve a stale recipe for a changed kernel -- a rebuilt kernel is a new identity. Without
    the variable the cache is per-session, which recompiles every shape in every process.
    """
    import os
    from pathlib import Path

    from resin_models_gaudi.synapse.graph import RecipeCache

    store = os.environ.get("RESIN_GAUDI_TEST_CACHE")
    root = Path(store) if store else tmp_path_factory.mktemp("recipes")
    root.mkdir(parents=True, exist_ok=True)
    return RecipeCache(device, root)


@pytest.fixture(scope="session")
def index_fixtures(device, recipes):
    """Real, model-aligned index-path inputs for one (B tiles, T=64, qb=8, C=2048) case: the fp4 arena built by
    rg_ds_store_f4_f32 from random index keys, the page tables, fp8 queries/scales/weights, per-column
    visibility, and the slot records ds_ix_gslot builds on the device for B tiles. Every buffer is its own
    256-aligned allocation (two persistent inputs may not alias -- status 30). Yields a builder ``for_B(B)``
    returning a dict; the caller frees with the returned ``free()``.

    Extracted from test_unrolled_chain_prefill so the rows-arm tools (test_ds41_rows_arm.py,
    test_ds41_score_g.py) run against the same inputs the chain oracle uses -- without a model boot."""
    import numpy as np
    from test_ds41_index_chain import _malloc_upload

    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32, U8

    def for_B(B):
        d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                   experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                   route_scale=1.5, ranks=1)
        rng = np.random.default_rng(11)
        T, qb, C, run = 64, 8, 2048, L.INDEX_RUN
        nblk = T // qb
        S, P = nblk, 1
        Sp = S // P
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
        # spread the keys so the fixture is not degenerate: random fp8 queries underflow against
        # standard-normal keys, leaving mostly exact zeros, which puts the block-max cut AT the zero mass and
        # makes every above-cut key a tie. x3 keeps the ordering while lifting the products clear of zero.
        ixkeys = (rng.standard_normal((KT, ID)) * 3.0).astype(np.float32)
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

        gstore = Graph(device, f"t_chainp_store_B{B}")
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

        common = {"arena": arena, "cmp_blocks": cmp_blocks, "cmp_loff": loff,
                  "ix_q8": np.ascontiguousarray(qb8), "ix_qs": np.ones(W, np.float32), "ix_w": ix_w,
                  "ix_vis": vis}
        addr = {n: _malloc_upload(device, a) for n, a in common.items()}
        addr["blk"] = _malloc_upload(device, blk)
        addr["dep"] = _malloc_upload(device, np.zeros(64, np.float32))
        # ix_rec is (IX_SLOT_STRIDE, groups * S2): one 64-lane record per slot, slot stride 64 i32
        rec = _malloc_upload(device, np.zeros((B * S * L.IX_SLOT_STRIDE,), np.int32))
        gb = _malloc_upload(device, np.zeros((B, 64), np.int32))
        gslot = L.index_gslot_graph(device, d, T, S, 1, 1, nblk, qb, 1, B, C, run, 128)
        rc = recipes.compile(gslot)
        for n in rc.persistent:
            rc.bind(n, {"blk": addr["blk"], "ix_rec": rec, "ix_gbase": gb}[n])
        rc.launch()
        device.sync()
        gslot.destroy()

        allocs = [*(v for k, v in addr.items() if k != "_vis_np"), rec, gb]

        def free():
            for a in allocs:
                device.free(a)

        addr["_vis_np"] = vis  # the per-column visible counts, for the fill's block count (ix_visb)
        return {"d": d, "device": device, "recipes": recipes, "B": B, "T": T, "qb": qb, "C": C, "S": S,
                "Sp": Sp, "P": P, "KT": KT, "ID": ID, "IH": IH, "W": W, "NB": NB, "pages": pages, "run": run,
                "addr": addr, "rec": rec, "gb": gb, "rec_np_shape": (B * S, L.IX_SLOT_STRIDE), "free": free,
                "launch": None}

    yield for_B
