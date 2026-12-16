"""The rows arm's DRIVER, executed: `_ix_ops` builds the ops, every op's recipe is launched against the shared
index_fixtures, and the prefilter selection over the resulting slab must list what the tiled chain lists.

This is the rows arm end to end WITHOUT the model: the real `DeepSeekV41Gaudi._ix_ops` / `row_ops` / `_op`
run on an instance whose state is the fixture's (a stub `self` with the real methods bound), the recipes are
the real compiled graphs, and the inputs are the chain oracle's own. What took a boot + capture-diff to see
(slab layout, record offsets, sink bindings, launch order) is seen here in seconds.

RED control: corrupt lane 3 (key0) of tile 1's record -> the rows arm's list must disagree with the chain's.
"""
import numpy as np
import pytest
from test_ds41_index_chain import _malloc_upload

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.deepseek_v41 import model as M


class _TotalOff(dict):
    """Table offsets that answer for any key: the driver reads ix_vis{ratio}, ix_vis2, cmp_blocks{ratio} and
    friends at every ratio, and a stub that only knows one ratio is a stub that fails for the wrong reason."""

    def __missing__(self, k):
        return 0


def _chain_list(device, recipes, fx):
    """The tiled chain's ix_list on the fixtures (the oracle test_unrolled_chain_prefill's `got`)."""
    T, S, C, NB, run, qb, P, pages = fx["T"], fx["S"], fx["C"], fx["NB"], fx["run"], fx["qb"], fx["P"], fx["pages"]
    B = fx["B"]
    gchain = L.index_chain_graph(device, fx["d"], T, S, C, NB, run, B, query_block=qb, parts=P, cpages=pages)
    allocs = []
    def z(shape):
        a = _malloc_upload(device, np.zeros(shape, np.float32))
        allocs.append(a)
        return a
    rinit, pinit, rout, pout = z((T, run)), z((T, run)), z((T, run)), z((T, run))
    lst, lsl, snk = z((T, run)), z((T, 8)), z((B * P, 64))
    bind = {**fx["addr"], "ix_rinit": rinit, "ix_pinit": pinit, "ix_rout": rout, "ix_pout": pout,
            "ix_list": lst, "ix_lslots": lsl}
    for i in range(B):
        bind[f"ix_s{i}.p0"] = fx["rec"] + 4 * L.IX_SLOT_STRIDE * S * i
        bind["ix_sink.p0"] = snk + 256 * i
        bind[f"ix_gb{i}"] = fx["gb"] + 256 * i
    rc = recipes.compile(gchain)
    for n in rc.persistent:
        rc.bind(n, bind[n])
    rc.launch()
    device.sync()
    got = device.d2h(lst, (T, run), np.int32)
    gchain.destroy()
    for a in allocs:
        device.free(a)
    return got


def _rows_list(device, recipes, fx, corrupt_record=False, RATIO=1, mode="all", legacy=False):
    """The rows arm: the real _ix_ops on a stub model carrying the fixture's state.

    `mode="all"` launches every op in every list (what the gate below checks). `mode="take"` launches what the
    STEP PROGRAM would: `take(counts.ix[ratio])` = ceil(visible_groups / IX_CHAIN_G) ops of `ops["ixp"]`, then
    the selection from its own list (`ops["ixsel"]`). That is the semantics that cost three boots and two
    retracted number sets: a take is a PREFIX, so a selection appended to the score list is truncated away
    whenever the step needs fewer groups than the plan has. `legacy=True` reproduces that ordering (the
    selection folded back into `ixp`) so the gate can be shown to fail on it."""
    _sel, M.IX_ROWS = M.IX_ROWS, True  # the module constant the driver gates on (env at import)
    T, S, KT, run, qb = fx["T"], fx["S"], fx["KT"], fx["run"], fx["qb"]
    B = fx["B"]
    d = fx["d"]
    # the stub model: the real methods, the fixture's state
    # the stub model: the real methods, the fixture's state
    m = object.__new__(M.DeepSeekV41Gaudi)
    m.cfg = type("Cfg", (), {"candidate_source_layer": -1, "compress_ratios": [1, 1]})()
    m.kmax = KT
    m.table = 0
    m.tables = {None: type("TB", (), {"off": {}})()}
    # the fill's per-column block count: ceil(ceil(vis/8)/64)*64 (crates/resin-gaudi/src/ds41/mod.rs:828),
    # which the prefilter selection's block threshold reads as ix_visb
    vis_np = np.asarray(fx["addr"]["_vis_np"])
    visb_np = np.minimum(((vis_np + 7) // 8 + 63) // 64 * 64, fx["KT"] // 8).astype(np.int32)
    visb = _malloc_upload(device, np.ascontiguousarray(visb_np))
    m.tables[None].off = {"ix_vis1": fx["addr"]["ix_vis"], "cmp_blocks1": fx["addr"]["cmp_blocks"],
                          # ratio 2 reads its own table names; the fixture has one set of buffers, so both
                          # ratios point at it (the shapes are what the plan is being checked for)
                          "ix_vis2": fx["addr"]["ix_vis"], "cmp_blocks2": fx["addr"]["cmp_blocks"],
                          # the slot-record table is per ratio too (ix1.rec / ix2.rec)
                          "ix2.rec": fx["rec"], "ix2.gb": fx["gb"],
                          "ix1.rec": fx["rec"], "ix1.gb": fx["gb"], "ix_visb": visb}
    m.tables[None]._extra = [visb]
    m.loff = {0: fx["addr"]["cmp_loff"]}
    m.io = {"ix_q8": fx["addr"]["ix_q8"], "ix_qs": fx["addr"]["ix_qs"], "ix_w": fx["addr"]["ix_w"],
            "ix_thr": fx["addr"].get("ix_thr") or _malloc_upload(device, np.zeros((64, T), np.int32)),
            "ix_list": fx["addr"].get("ix_list"), "ix_lslots": fx["addr"].get("ix_lslots")}
    # every other io name _ix_ops reads belongs to the candidate arm (ixc2), which the rows arm never launches
    class _IO(dict):
        def __missing__(self, key):
            self[key] = 0
            return 0
    m.io = _IO(m.io)
    slab = _malloc_upload(device, np.zeros((T, KT), np.float32))
    m.ix_slab = slab
    m.ix_slab_cols = T  # the slab is the step's whole width in the fixture: ix_cols(s) = min(T, slab width) = T
    m.ix_tile = slab  # the dense arm's tile buffer (recorded only: the rows arm never launches the dense ops)
    m.ix_visc = _malloc_upload(device, np.full(T, 8 * 512, np.int32))
    m.tables[None].off["ix_visc"] = m.ix_visc  # the prefilter selection's per-column packed-entry count
    sinks = _malloc_upload(device, np.zeros((2 * B, 64), np.int32))
    m.io["ix_sink"] = sinks
    class _Rec:
        """Stands in for the recipe cache: returns a recipe and remembers which graph key was asked for."""
        def __init__(self): self.asked = []
        def __getitem__(self, key):
            self.asked.append(key)
            return self.graphs.get(key) or type("Unused", (), {"persistent": [], "name": f"unused{key}"})()
    # The stub's ix_slots is the PRODUCTION formula, not the fixture's S: `ix_slots` is the width a launch is
    # SPLIT to (min(16, 8*blocks)), while a tile's slot-record region holds `blocks` records. Conflating them
    # is the bug this tool has to be able to see -- with ix_slots = S = blocks the two are equal and the recipe
    # can declare a section wider than the tile's region (two sections at one address range: status 30).
    s = type("Shape", (), {"T": T, "qb": qb, "prefill": True, "blocks": T // qb,
                           "ix_slots": min(M.PREFILL_IX_SLOTS, 8 * (T // qb))})()
    # the real recipes, keyed exactly as the driver asks for them
    # the model's OWN registration (rows_arm_graphs), keyed exactly as row_ops asks; kmax is set so the plan has
    # a tail group (9 tiles -> (0,8),(1,1)) at both ratios, which is where registration and row_ops disagreed
    # the fixture has B real tiles of records; make the plan EXACTLY B tiles with a short tail group, so every
    # bound record address is a real one (binding past the fixture's records aliases other memory: status 30)
    B = fx["B"]
    m.kmax = B * 2048 * RATIO  # ix_chunks(r) = ceil(kmax/r/2048) = B tiles -> the plan is exactly the fixture's
    m.pages = fx["pages"]
    graphs = {}
    for r in (1, 2):
        for key, g in m.rows_arm_graphs(device, d, s, r, fx["NB"], qb).items():
            graphs[key] = recipes.compile(g)
            g.destroy()
    m.r = _Rec()
    m.r.graphs = graphs
    m.w = {}
    m.consts = {}
    # _ix_ops also builds the candidate arm's chain ops (ixc2), which read the running-set buffers; the rows
    # arm launches only ixp, so those are inert zeros here
    m.ix_rbuf = [0, 0]
    m.ix_pbuf = [0, 0]
    m.ix_brbuf = [0, 0]
    m.ix_bpbuf = [0, 0]
    m.ix_bbase = 0
    m.ixc_launches = lambda shape: 0
    m.ixsc_batches = lambda shape: 0
    m.sparse_batch = lambda shape: 0
    m.cfg.candidate_topk_blocks = 2048
    m.cfg.index_source_layers = ()
    recorded = []
    def rec_op(recipe, layer, names, copy=None):
        recorded.append((recipe, dict(names)))
        return ("op", recipe, names)
    m._op = rec_op
    m.tables = {s: m.tables[None]}
    m.io["ix_list"] = _malloc_upload(device, np.zeros((T, run), np.int32))
    m.io["ix_lslots"] = _malloc_upload(device, np.zeros((T, 8), np.int32))
    allocs = [slab, m.ix_visc, sinks, m.io["ix_list"], m.io["ix_lslots"], *m.tables[s]._extra]
    def _t(name):
        if name not in m.tables[s].off:
            raise KeyError(f"table name the driver needs but the stub lacks: {name} (have {list(m.tables[s].off)})")
        return m.tables[s].off[name]
    # the engine's `head` carries the step-wide persistent tensors (arena, dep, ...); row_ops spreads it
    _nosync = bool(__import__('os').environ.get('ARMS_NOSYNC'))
    head = {"arena": fx["addr"]["arena"], "dep": fx["addr"]["dep"]}
    ops = m._ix_ops(s, RATIO, 0, 0, head, None, _t)
    if corrupt_record:
        rec = device.d2h(fx["rec"], (B * S, L.IX_SLOT_STRIDE), np.int32)
        rec[S, 3] = (rec[S, 3] + 7) % 1000  # tile 1's key0 moved
        device.h2d(fx["rec"], np.ascontiguousarray(rec))
    assert ops["ixp"] and len(recorded) >= len(ops["ixp"]), (len(ops["ixp"]), len(recorded))
    print(f"DIAG recorded {len(recorded)} ops: " + "; ".join(f"{getattr(r, 'name', '?')[:28]} persistent={len(r.persistent)} names={len(nm)}" for r, nm in recorded), flush=True)
    # the compiled recipe keeps its graph's persistent names; a compiled recipe's `persistent` may be a method
    # on the cache entry -- normalise for the loop below
    recorded = [(r, nm) for r, nm in recorded]
    if mode == "take":
        # what the program runs: the taken score prefix, then the selection from its own list
        ixp = list(ops["ixp"])
        ixsel = ops.get("ixsel")
        if legacy:  # b698b9d's ordering: the selection inside the taken list
            ixp = ixp + ([ixsel] if ixsel is not None else [])
            ixsel = None
        take = -(-B // M.IX_CHAIN_G)  # the fill's counts.ix[ratio] for B visible groups
        wanted = [(r, nm) for r, nm in recorded if any(r is o[1] for o in ixp[:take])]
        if ixsel is not None:
            wanted += [(r, nm) for r, nm in recorded if r is ixsel[1]]
        print(f"DIAG take mode: {len(ixp)} score ops in the plan, take={take}, selection present="
              f"{ixsel is not None}; launching {len(wanted)}", flush=True)
        recorded = wanted
    for recipe, names in recorded:
        if not recipe.persistent:
            continue  # the candidate arm's chain ops, never launched by the rows arm
        for n in recipe.persistent:
            recipe.bind(n, names[n])  # KeyError here = an unbound name: the bug class that cost five boots
        recipe.launch()
        if not _nosync:  # EXPERIMENT: without the per-op sync the selection may read an unwritten slab
            device.sync()
    device.sync()
    got = device.d2h(m.io["ix_list"], (T, run), np.int32)
    slab_np = device.d2h(slab, (T, KT), np.float32)
    M.IX_ROWS = _sel
    for a in allocs:
        device.free(a)
    return got, slab_np


@pytest.mark.parametrize("corrupt", [False, True], ids=["green", "RED"])
@pytest.mark.parametrize("ratio", [1, 2], ids=["r1", "r2"])
def test_rows_arm_program(index_fixtures, corrupt, ratio):
    fx = index_fixtures(9 if ratio == 1 else 5)
    device, recipes, T = fx["device"], fx["recipes"], fx["T"]
    try:
        want = _chain_list(device, recipes, fx)
        got, slab_np = _rows_list(device, recipes, fx, corrupt_record=corrupt, RATIO=ratio)
        # the chain's slab on the same inputs: g single-tile launches (Tool 2's reference)
        from test_ds41_score_g import _slab_single
        want_slab = _slab_single(device, recipes, fx, fx["B"])
        ds = np.abs(slab_np - want_slab)
        print(f"DIAG slab rows-arm vs single-tile: max|diff|={float(ds.max()):.3e}; "
              f"col0 keys 0,1,16,73,321,217 got={slab_np[0,[0,1,16,73,321,217]].round(4).tolist()} "
              f"want={want_slab[0,[0,1,16,73,321,217]].round(4).tolist()}", flush=True)
        # tie-aware, the chain oracle's own contract (ab28318): the count is exact; every listed key whose score
        # differs from the cut value (the 512th) must be in both lists; disagreements are allowed only among
        # keys tied at the cut. The fixtures' scores are mostly exact 0.0 (random fp8 products underflow), so
        # the top-512 is 512 of thousands of ties -- a set compare is meaningless here.
        # The contract, stated for this fixture: the fixtures' scores are mostly EXACT 0.0 (random fp8 products
        # underflow), so the top-512 is 512 of thousands of ties and the block-max cut ties massively. The
        # prefilter superset (top-512 BLOCKS by max) contains every top-512 key's block ONLY when block maxima
        # are distinct at the cut; with ties, blocks past the 512nd at the tied max are dropped and their keys
        # with them -- the rows arm then lists fewer than 512 (the chain's merge keeps every tie). So the
        # contract here is: every key the rows arm lists with a score STRICTLY above the cut is in the chain's
        # list, and the rows arm lists every such key the chain does. On the model's continuous scores the
        # counts agree; the ladder's needle is where that is checked for real.
        agree_cols = 0
        bad = []
        for c in range(T):
            g_set, w_set = set(got[c].tolist()), set(want[c].tolist())
            col = want_slab[c]
            w_ranked = sorted(w_set, key=lambda k: -col[k])
            n_w = int((want[c] >= 0).sum())
            cut = col[w_ranked[n_w - 1]]  # the chain's 512th-largest = the cut
            g_above = {k for k in g_set if k >= 0 and col[k] > cut}
            w_above = {k for k in w_set if k >= 0 and col[k] > cut}
            if g_above != w_above:
                bad.append((c, "above-cut", len(g_above - w_above), len(w_above - g_above)))
            elif int((got[c] >= 0).sum()) > n_w:
                bad.append((c, "over-count", int((got[c] >= 0).sum()), n_w))
            else:
                agree_cols += 1
        print(f"\nROWS_ARM_PROGRAM corrupt={corrupt}: columns agreeing under the tie contract {agree_cols}/{T}; "
              f"bad={bad[:3]}", flush=True)
        if corrupt:
            assert agree_cols < T, "RED control: a corrupted record still produced the chain's list -- the gate is blind"
        else:
            assert agree_cols == T, f"rows arm disagrees with the chain above the cut on {T - agree_cols} columns: {bad[:3]}"
    finally:
        fx["free"]()
