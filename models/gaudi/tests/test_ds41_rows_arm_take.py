"""The step program's TAKE semantics on the rows arm -- the guard that was missing.

`native.take(register)` runs the first `registers[register]` ops of an arm, and `_R_IX[ratio]` is the step's
visible tile-group count (`ceil(visible_groups / IX_CHAIN_G)`, computed by the fill). A take is a PREFIX, so
anything appended to that arm after the score launches is truncated away whenever the step needs fewer groups
than the plan has. That is exactly how the rows arm's selection stopped running (b698b9d put it in `ixp`, and
every step of more than one group dropped it), and no existing test could see it: they launch every op in the
list directly and never apply the take.

This runs the arm the way the PROGRAM does -- `ops["ixp"][:take]`, then the selection from its own list -- and
asserts the selection ran, the list is non-zero, and it matches the chain oracle under the tie contract.

RED control (`legacy=True`): the selection folded back into `ixp`, i.e. b698b9d's ordering. The list must then
come back all-zero, which is what the engine did.
"""
import numpy as np
import pytest

import test_ds41_rows_arm_program as P


@pytest.mark.parametrize("ratio", [1, 2], ids=["r1", "r2"])
def test_take_keeps_the_selection(device, recipes, index_fixtures, ratio):
    fx = index_fixtures(9 if ratio == 1 else 5)
    try:
        want = P._chain_list(device, recipes, fx)
        got, _slab = P._rows_list(device, recipes, fx, RATIO=ratio, mode="take")
        nz = int(sum(1 for c in range(fx["T"]) if got[c].max() > 0))
        print(f"\nTAKE r{ratio}: {nz}/{fx['T']} columns with a non-zero list", flush=True)
        assert nz == fx["T"], (f"the taken path lost the selection on {fx['T'] - nz} columns -- the list is "
                               f"all zeros, which is what a take-truncated selection looks like")
        # the list is the chain's list under the tie contract (same check the direct-launch gate uses)
        from test_ds41_prefilter import _contract
        score = np.asarray(fx["addr"].get("_score_np", np.zeros((fx["T"], fx["KT"]), np.float32)))
        bad = _contract(score, np.asarray(fx["addr"]["_vis_np"]), want, got) if score.any() else []
        if score.any():
            assert not bad, f"the taken-path list differs from the chain above the cut: {bad[:3]}"
    finally:
        fx["free"]()


def test_take_RED_legacy_order(device, recipes, index_fixtures):
    """RED control: b698b9d's ordering must lose the selection (list all zeros)."""
    fx = index_fixtures(9)
    try:
        got, _slab = P._rows_list(device, recipes, fx, mode="take", legacy=True)
        print(f"\nTAKE RED (legacy order): list max={int(got.max())} (must be 0)", flush=True)
        assert got.max() == 0, ("RED control: the legacy ordering still produced a list -- the gate cannot see "
                                "a selection truncated away by take")
    finally:
        fx["free"]()
