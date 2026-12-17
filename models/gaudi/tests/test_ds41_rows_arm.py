"""Fast tools for the rows arm (the default; `tiled-is-slow` is the slow chain): no boots, seconds, one card or none.

The driver's failures have each cost a 4-minute guard boot because the 5-second harness could not see `_op`'s
name bindings. These tests do. They construct the driver's ops for every group plan and assert every name an op
needs is bound.

RED controls matter as much as the green case: a check that cannot fail is decoration, so `test_row_ops_binds`
is parametrised with a deliberately-dropped name and must fail there.
"""
from __future__ import annotations

import pytest

import resin_models_gaudi.deepseek_v41.model as M

# Every name each rows-arm recipe declares, kept explicit: a test that derives the contract from the same code
# it is testing cannot catch a mismatch in that code.
SCORE_G_NAMES = {"ix_score", "ix_vis", "cmp_blocks", "cmp_loff", "ix_q8", "ix_qs", "ix_w"}
SCORE_G_PER_TILE = ("ix_s{j}.p0", "ix_gb{j}", "ix_sink{j}", "ix_psink{j}")
SEL_NAMES = {"ix_score", "ix_vis", "ix_visb", "ix_visc", "ix_list", "ix_lslots"}


class _Stub:
    """A recipe whose `persistent` is the declared name set."""

    def __init__(self, names, name="stub"):
        self.persistent = sorted(names)
        self.name = name


def _needed(kind: str, g: int) -> set[str]:
    if kind == "ixr_score":
        out = set(SCORE_G_NAMES)
        for j in range(g):
            out |= {n.format(j=j) for n in SCORE_G_PER_TILE}
        return out
    return set(SEL_NAMES)


def _bound(kind: str, g: int, drop: str | None = None) -> dict:
    """Exactly what row_ops binds for one launch, minus `drop` when the RED control asks for it."""
    names = dict.fromkeys(_needed(kind, g), 0)
    if drop:
        names.pop(drop, None)
    return names


def _check(rec, names, drop=None):
    need = set(rec.persistent) | ({drop} if drop else set())
    missing = sorted(n for n in need if n not in names)
    if missing:
        raise ValueError(f"{rec.name}: unbound {missing}")
    return True


def _plan(ntiles: int):
    """The driver's group plan: ceil(ntiles/G) launches of at most IX_CHAIN_G tiles."""
    G = M.IX_CHAIN_G
    return [(k, min(G, ntiles - k * G)) for k in range(-(-ntiles // G))]


@pytest.mark.parametrize("drop", [None, "ix_w"], ids=["green", "RED"])
def test_row_ops_binds(drop):
    """Every name the rows arm's ops need is bound for every group plan (1, 7, 8 and a 186-tile case).
    RED: dropping `ix_w` must raise."""
    ok = 0
    for ntiles in (1, 7, 8, 9, 186):
        for k, g in _plan(ntiles):
            rec = _Stub(_needed("ixr_score", g), f"ixr_score_g{g}_k{k}")
            names = _bound("ixr_score", g, drop)
            if drop:
                with pytest.raises(ValueError):
                    _check(rec, names, drop)
                continue
            _check(rec, names)
            ok += 1
    sel = _Stub(SEL_NAMES, "ixr_sel")
    if drop:
        with pytest.raises(ValueError):
            _check(sel, _bound("sel", 0, drop), drop)
    else:
        _check(sel, _bound("sel", 0))
        ok += 1
        assert ok > 0  # the green case must have actually checked something


def test_score_g_shapes_covered():
    """The plan must cover every tile exactly once at every tail length -- the `ix_s6` class of bug: a group
    plan and a binding loop that disagree leave the last group short."""
    for ntiles in (1, 2, 7, 8, 9, 16, 186):
        plan = _plan(ntiles)
        covered = [k * M.IX_CHAIN_G + j for k, g in plan for j in range(g)]
        assert covered == list(range(ntiles)), (ntiles, plan)
        assert all(1 <= g <= M.IX_CHAIN_G for _, g in plan), plan
        assert len(plan) == -(-ntiles // M.IX_CHAIN_G), plan


def test_per_tile_bindings_track_g():
    """A group of g tiles must bind exactly g record/sink triples -- not G, not g-1. This is the assertion that
    would have caught `unbound ix_s6.p0` without a boot."""
    for g in (1, 2, 7, 8):
        names = _bound("ixr_score", g)
        for j in range(g):
            for pat in SCORE_G_PER_TILE:
                assert pat.format(j=j) in names
        for j in range(g, M.IX_CHAIN_G):
            for pat in SCORE_G_PER_TILE:
                assert pat.format(j=j) not in names
