"""DeepSeek-V4.1 candidate-pruned selection: the block list's unwritten tail must be -1.

`rg_ix_list_f32` fills the list only up to the number of blocks above the threshold and leaves the
rest of `blist` untouched. `ix_bgather` treats only `L < 0` as "no block", so an untouched tail --
zeros in a fresh graph scratch tensor -- aliases every unused slot to **block 0**: it packs block
0's eight keys into the padding slots with positions 0..7, all below `vis`, so `rg_ix_cfix_f32`
cannot mask them. Block 0's scores are real scores and often above the column's cut, so the packed
set carries many duplicates of them and the 512th-largest over the packed slab lands ABOVE the
column's true cut. The threshold is then too high and true top-512 keys that ARE in kept blocks
fall off the list. Pure loss: missing > 0, spurious == 0.

It bites exactly the columns whose visible block count is below `KS` (= NBL), i.e. `vis < 8*NBL` --
the first few thousand columns of every prefill.

Shape: K=32768, so this line's head `cnt/gsum` sizing (`KB // 4096`) is sound at KB=4096, and the
packed tail's (`K // 64`, `ceil(K / 4096)`) is exact at KC=4608. `vis` varies per column, with
several values below 8*NBL and several that are not multiples of 8.

usage: pytest models/gaudi/tests/test_ds41_ix_list_tail.py -q
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None,
    reason="requires the Synapse SDK and tpc-clang",
)

NBL = 576  # PREFILTER_BLOCKS: 512 plus a block of slack, in whole groups of 64


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


@pytest.fixture(scope="module")
def recipes(device, tmp_path_factory):
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(device, tmp_path_factory.mktemp("recipes"))


def dims():
    from resin_models_gaudi.deepseek_v41 import layers as L

    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def visb(vis, K):
    """The fill's per-column block count: ceil(ceil(vis/8)/64)*64, capped at K/8."""
    return np.minimum(((np.asarray(vis) + 7) // 8 + 63) // 64 * 64, K // 8).astype(np.int32)


def selection(device, recipes, T, K, score, vis, prefilter=NBL):
    """One launch of the candidate-pruned selection; returns ix_list (T, INDEX_TOP)."""
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.runtime import F32, I32

    KC = 8 * prefilter
    g = L.index_select_graph(device, dims(), T, K, prefilter=prefilter)
    shapes = {
        "ix_score": (T, K, F32),
        "ix_vis": (T, 1, I32),
        "ix_visb": (T, 1, I32),
        "ix_visc": (T, 1, I32),
        "ix_list": (T, L.INDEX_TOP, I32),
        "ix_lslots": (T, 8, I32),
    }
    values = {
        "ix_score": np.ascontiguousarray(score),
        "ix_vis": np.ascontiguousarray(vis),
        "ix_visb": np.ascontiguousarray(visb(vis, K)),
        "ix_visc": np.full(T, KC, np.int32),
        "ix_list": np.zeros((T, L.INDEX_TOP), np.int32),
        "ix_lslots": np.zeros((T, 8), np.int32),
    }
    recipe = recipes.compile(g)
    allocated = []
    try:
        for name in shapes:
            array = values[name]
            address = device.malloc(max(array.nbytes, 256))
            allocated.append(address)
            device.h2d(address, array)
            recipe.bind(name, address)
        recipe.launch()
        device.sync()
        out = device.d2h(allocated[list(shapes).index("ix_list")],
                         (T, L.INDEX_TOP), np.int32)
    finally:
        for address in allocated:
            device.free(address)
        g.destroy()
    return out


def slab(rng, T, K, vis):
    """Every key has a score, including the ones past each column's visibility: the engine's slab
    is persistent, so those entries hold stale values rather than -inf."""
    s = rng.standard_normal((T, K)).astype(np.float32)
    return s, np.asarray(vis, np.int32)


def disagreements(score, vis, got):
    """Per column: listed positions must lie in [0, vis) and carry a score above the column's
    512th largest. The above-cut sets must be identical; that second check is what catches a
    mis-mapped position, because a wrong position points at an entry that is not a top score."""
    T = score.shape[0]
    bad = []
    for t in range(T):
        n = min(512, int(vis[t]))
        order = np.argsort(-score[t, : int(vis[t])])[:n]
        cut = float(score[t, order[-1]])
        want = {int(p) for p in order if score[t, p] > cut}
        listed = [int(p) for p in got[t].tolist() if p >= 0]
        out = [p for p in listed if p >= int(vis[t])]
        if out:
            bad.append((t, "out-of-range", out[:3], int(vis[t])))
            continue
        above = {p for p in listed if score[t, p] > cut}
        if above != want:
            bad.append((t, "above-cut", len(above - want), len(want - above), int(vis[t])))
    return bad


@pytest.mark.parametrize("K,T", [(32768, 64)], ids=["K32k"])
def test_unwritten_tail_does_not_alias_block_zero(device, recipes, K, T):
    """The list must be the column's true top-512, not one inflated by block 0's duplicates."""
    rng = np.random.default_rng(11)
    vis = rng.integers(1000, K + 1, T).astype(np.int32)
    vis[:8] = (vis[:8] // 7) * 7 + 3  # several not multiples of 8, so cfix must mask something
    vis = np.minimum(vis, K).astype(np.int32)
    vis[:4] = np.minimum(vis[:4], 4000)  # several below 8*NBL = 4608, where the tail exists
    score, vis = slab(rng, T, K, vis)

    got = selection(device, recipes, T, K, score, vis)

    # The tail mechanism, directly and first: a column's list is a set of positions, so no position may
    # appear twice. An unwritten tail aliases to block 0, so block 0's eight keys land in the padding
    # slots over and over and whichever of them survive the cut are listed repeatedly -- a duplicate is
    # the bug's own signature, visible without going through the cut at all. (Naming position 0 would not
    # do: position 0 is only duplicated when its own score is above the cut.)
    dupes = []
    for t in range(T):
        listed = [int(p) for p in got[t].tolist() if p >= 0]
        if len(set(listed)) != len(listed):
            dupes.append((t, len(listed) - len(set(listed))))
    print(f"\nTAIL K={K} T={T} NBL={NBL}: {len(dupes)} columns list a position twice (must be 0); "
          f"first={dupes[:3]}", flush=True)
    assert not dupes, (
        f"{len(dupes)}/{T} columns list the same position more than once, i.e. the unwritten tail "
        f"aliased block 0: {dupes[:3]}"
    )

    # And the consequence the bug has: the packed set's 512th-largest lands above the true cut, so the
    # column loses real top-512 keys (pure loss -- missing > 0, spurious == 0).
    bad = disagreements(score, vis, got)
    print(f"TAIL K={K} T={T} NBL={NBL}: {T - len(bad)}/{T} columns exact; bad={bad[:3]}", flush=True)
    assert not bad, f"{len(bad)}/{T} columns disagree with numpy: {bad[:3]}"


@pytest.mark.parametrize("K,T", [(32768, 64)], ids=["K32k"])
def test_RED_control_the_oracle_sees_a_broken_selection(device, recipes, K, T):
    """Sensitivity control for the ORACLE, not for the tail: NBL = 64 < 512 breaks the block bound
    (`KS` must cover the 512 blocks a full cut can span), so the selection is wrong by construction
    and `disagreements` MUST report it -- in this arm as out-of-range positions, because the list is
    truncated rather than padded. It fires identically on the base and the fixed kernel, which is the
    point: it proves the oracle can see a wrong list at all.

    The tail mechanism's own RED is the base kernel failing the main test above (`above-cut`, missing
    keys, spurious 0), recorded in this PR; this control cannot stand in for it and does not claim to."""
    rng = np.random.default_rng(11)
    vis = rng.integers(1000, K + 1, T).astype(np.int32)
    vis = np.minimum(vis, K).astype(np.int32)
    score, vis = slab(rng, T, K, vis)

    got = selection(device, recipes, T, K, score, vis, prefilter=64)
    bad = disagreements(score, vis, got)
    print(f"\nRED NBL=64 K={K}: {len(bad)}/{T} columns disagree (must be > 0); first={bad[:2]}",
          flush=True)
    assert bad, "the RED control found no disagreement: the gate is blind"
