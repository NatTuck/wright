"""The step table image's write coverage: every byte the device reads is written by the step that reads it.

CHECKPOINT-FREE, unlike `test_deepseek_v41_native_fill.py`: the geometry comes from `tests/ds41_fixture.py`,
inline, so this file runs in CI (that file carries a module-level skipif and is 13-skipped there, which
would have made this guard vacuous exactly where it matters). Only the compiled extension is required, and
its absence skips with a reason. The fixture's numbers are checked against a checkpoint's own `config.json`
by `test_ds41_graph_reads.py::test_the_fixture_matches_the_checkpoint` -- one copy, one check.

THIS IS A REGRESSION GUARD, NOT A CORRECTNESS GATE. It passes on the code as it stands; its value is that
it fails on a future break -- a change that stops writing a live column fails here in a second instead of
producing eleven distinct continuations on a card.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "models/gaudi"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# the fill's own reference fixture and instrument; that module's `pytestmark` only skips the tests defined
# in it, not the helpers imported here
from ds41_fixture import config as _config  # noqa: E402
from test_deepseek_v41_native_fill import (  # noqa: E402
    _POISON,
    _poisoned_fill,
    _untouched,
    model,
    prefill_row,
)

pytestmark = pytest.mark.skipif(
    not hasattr(__import__("resin._resin", fromlist=["x"]), "Ds41Fill"),
    reason="resin built without the gaudi feature, so there is no fill to measure",
)


@pytest.fixture(scope="module")
def m():
    return model(cfg=_config())


# --------------------------------------------------------------- the table image's coverage
# Every byte of a step's table image is either WRITTEN by this step's fill, written on the device by a
# kernel, or read only by the step class that writes it. `_Tables.zero` used to carry the complement as a
# list of ranges the io program cleared; that list is now empty (`model.py`'s comment says why: the fill
# writes every byte the device reads), and `test_the_zero_ranges_are_never_written` therefore skips every
# shape. This is the coverage half that replaces it, measured rather than argued: for each plan, the bytes
# the fill leaves holding the poison, attributed to the table family they belong to.
#
# THE ALLOW-LIST IS THE REVIEW POINT. A family is here only with a reason that says which of the three
# kinds it is: DEVICE-WRITTEN (a kernel writes it, named), STEP-CLASS (only the step that writes it reads
# it), or PADDING (the bytes are columns/blocks/slots this step does not own, and no reader consults
# them). If a family listed as PADDING later becomes live, this list is the thing that lies -- so the test
# below also asserts the live part of the three padding families directly.
UNTOUCHED_OK: dict[str, str] = {
    # ---- DEVICE-WRITTEN: `ds_ix_gslot` publishes every group's slot records and first keys on the device
    "ix1.rec": "DEVICE: ds_ix_gslot writes every group's slot records",
    "ix2.rec": "DEVICE: ds_ix_gslot writes every group's slot records",
    "ix1.gb": "DEVICE: ds_ix_gslot writes gbase[g] = g*tp*keys",
    "ix2.gb": "DEVICE: ds_ix_gslot writes gbase[g] = g*tp*keys",
    # ---- STEP-CLASS: written only by a step class, and read only by that class
    "win_pos": "STEP-CLASS: written for prefill shapes only, and no decode graph reads it",
    "ixsc.rec": "STEP-CLASS: the sparse arm's records; read only by `ixc`, launched only for that arm",
    "ix_visc": "STEP-CLASS: the sparse arm's packed-entry count table; same guard as ixsc.rec",
    "eg_xh": "STEP-CLASS: a hashing Engram's XOR table, written and read only when model.hashed(shape)",
    "eg_xl": "STEP-CLASS: a hashing Engram's XOR table, written and read only when model.hashed(shape)",
    "cmp_lat": "STEP-CLASS: the dense arm's latent pages; written by a dense step, read by one",
    "cslots1": "STEP-CLASS: the dense arm's slots; written by a dense step, read by one",
    "cslots2": "STEP-CLASS: the dense arm's slots; written by a dense step, read by one",
    "dsp_bidx": "STEP-CLASS: a draft step's block keys; fill_draft writes them, only draft steps read them",
    "dsp_lslots": "STEP-CLASS: a draft step's slots; fill_draft writes them, only draft steps read them",
    "dsp_anchor": "STEP-CLASS: a draft step's anchors; fill_draft writes them, only draft steps read them",
    # ---- PADDING: the bytes belong to columns/blocks/slots this step does not own
    "tok": "PADDING: live columns only; a padding column has no token and nothing hashes one",
    "slots": "PADDING: lane 0 for every slot, all 8 lanes for a used one; the guard is lat_pages = -1",
}


def _family(name: str) -> str:
    """`rows.17` -> `rows`, `cmp_store.20` -> `cmp_store`, `eg_xh.3` -> `eg_xh`."""
    head, sep, tail = name.partition(".")
    return head if sep and tail.isdigit() else name


def _coverage_plans(m, shape, rng):
    """A few plans for one shape: a prefill chunk from the start and from far in, a decode step of one row
    and of `T`, and (where the shape takes one) a draft step."""
    from resin_models_gaudi.deepseek_v41.model import Row

    T = shape.T
    out = []
    if shape.prefill:
        for n, pos0 in ((max(1, T // 4), 0), (T, int(rng.integers(1000, 20_000)))):
            out.append(
                (
                    pos0 + np.arange(n),
                    [prefill_row(m, rng, n, pos0)],
                    rng.integers(0, m.cfg.vocab_size, n),
                    True,
                    None,
                )
            )
    else:
        for rows in (1, T):
            rs, positions, column = [], [], 0
            for _ in range(rows):
                pos0 = int(rng.integers(0, 9_000))
                last = pos0 // 128
                first = max(0, last - int(rng.integers(1, 18)))
                blocks = last - first + 1
                rs.append(
                    Row(
                        column,
                        pos0,
                        1,
                        rng.integers(0, 1 << 20, blocks) * 2 + 1,
                        rng.integers(0, 1 << 16, blocks),
                        first,
                        rng.integers(0, 1 << 22, pos0 // 256 + 1),
                        rng.integers(0, m.cfg.vocab_size, min(3, pos0)),
                    )
                )
                positions.append(pos0)
                column += 1
            out.append((np.asarray(positions, np.int64), rs, None, False, None))
            # AND ONE CARRYING ITS OWN TOKENS, which is the ordinary serving path: the host supplies the
            # batch's tokens and the fill writes `tok` for every live column. Unconditional on purpose --
            # every decode shape gets it, T=1 (the single-token step, and the hot path) included.
            out.append(
                (
                    np.asarray(positions, np.int64),
                    rs,
                    rng.integers(0, m.cfg.vocab_size, len(rs)),
                    True,
                    None,
                )
            )
        if m.stages and T >= m.block + 1:
            b = max(1, T // (m.block + 1))
            rs = [prefill_row(m, rng, 1, int(rng.integers(0, 9_000))) for _ in range(b)]
            out.append(
                (None, rs, None, False, (rng.integers(0, m.cfg.vocab_size, b), m.block))
            )
    return out


def test_the_fill_writes_every_byte_the_device_reads(m):
    """No table family may be left untouched unless a reviewed reason says which of the three kinds of
    "untouched" it is, and the live part of every PADDING family must be written.

    A GUARD, NOT A GATE: it passes on the code as it stands, and its value is the future break it refuses.
    The assertion is on the family set, so a change that stops writing a live column of a family that is
    not allow-listed fails here in a second instead of producing a wrong answer on a card.
    """
    unexpected: dict[str, str] = {}
    for shape, tb in sorted(m.tables.items(), key=lambda kv: (kv[0].prefill, kv[0].T)):
        rng = np.random.default_rng(shape.T * 7 + int(shape.prefill))
        for case, p in enumerate(_coverage_plans(m, shape, rng)):
            untouched = _untouched(
                m, tb,
                [_poisoned_fill(m, tb, p, _POISON[0]), _poisoned_fill(m, tb, p, _POISON[1])],
            )  # fmt: skip
            positions, rows, _tokens, _with_tokens, draft = p
            # the LIVE part of the three PADDING families must be written, or the reason above is wrong
            if draft is None:
                # `tok` is written only when the step carries its tokens; a prepared step's come from the
                # device, so that plan cannot say anything about this table
                n = len(positions)
                off, words = tb.off["tok"], 4 * n
                if _tokens is not None:
                    assert not untouched[off : off + words].any(), (
                        f"T={shape.T} prefill={shape.prefill} case {case}: {int(untouched[off : off + words].sum())} "
                        f"bytes of the first {n} `tok` entries are never written, but those are the step's "
                        f"LIVE columns -- the Engram hash would read the previous step's token"
                    )
                qb = shape.qb
                blocks = max((int(r.column) + int(r.real) + qb - 1) // qb for r in rows)
                for name in ("blk1", "blk2"):
                    if name not in tb.off:
                        continue
                    off, words = tb.off[name], 4 * 2 * blocks
                    assert not untouched[off : off + words].any(), (
                        f"T={shape.T} prefill={shape.prefill} case {case}: {int(untouched[off : off + words].sum())} "
                        f"bytes of `{name}`'s first {blocks} query blocks are never written, but those are "
                        f"the blocks this step's rows cover -- `ds_ix_gslot` would build their records from "
                        f"the previous step's positions"
                    )
                used = sum(-(-int(r.real) // qb) for r in rows)
                off, words = tb.off["slots"], 4 * 8 * used
                assert not untouched[off : off + words].any(), (
                    f"T={shape.T} prefill={shape.prefill} case {case}: {int(untouched[off : off + words].sum())} "
                    f"bytes of the first {used} `slots` records are never written, but those are the slots "
                    f"this step's rows use -- the window gather would read a stale key range"
                )
            for name, off in tb.off.items():
                dims = tb.spec[name][1]
                words = 4 * int(np.prod(dims))
                if untouched[off : off + words].any():
                    fam = _family(name)
                    if fam not in UNTOUCHED_OK:
                        unexpected.setdefault(
                            fam,
                            f"T={shape.T} prefill={shape.prefill} case {case}, table {name}: "
                            f"{int(untouched[off : off + words].sum())} of {words} bytes untouched",
                        )
    assert not unexpected, (
        "these table families leave bytes unwritten with no reviewed reason, so a step would read the "
        "previous step's bytes there. Either the fill must write them or they must be added to "
        f"UNTOUCHED_OK with the kind of 'untouched' they are: {unexpected}"
    )


def test_the_coverage_gate_can_see_a_partial_table(m):
    """The guard above is only worth having if its instrument can see a partial write. This poisons one
    family's bytes AFTER a fill and checks `_untouched` reports them, so a fill that stopped writing that
    family would be caught by exactly the same code path. (It is the instrument's self-test, not the fill's
    -- the guard's own RED demonstration is in the commit message, run by deleting the `ix_vis` write.)"""
    from resin_models_gaudi.deepseek_v41.model import Shape

    rng = np.random.default_rng(5)
    tb = m.tables[Shape(32, True)]
    # the FULL-length chunk: a partial one leaves the padding columns of `tok` unwritten by design
    plan_ = _coverage_plans(m, Shape(32, True), rng)[1]
    a = _poisoned_fill(m, tb, plan_, _POISON[0])
    b = _poisoned_fill(m, tb, plan_, _POISON[1])
    off, words = tb.off["tok"], 4 * 32
    # a fill that wrote the whole table reports nothing here
    assert not _untouched(m, tb, [a, b])[off : off + words].any()
    # now simulate a fill that skipped the table: restore the poison over it
    a, b = a.copy(), b.copy()
    a[off : off + words], b[off : off + words] = _POISON[0], _POISON[1]
    seen = _untouched(m, tb, [a, b])
    assert seen[off : off + words].all(), (
        "the coverage instrument does not see a table the fill never wrote, so the gate above cannot fail "
        "and is decoration"
    )


# --------------------------------------------------------------- the upload's extent
# The image is ONE contiguous pinned host copy and the io program used to upload all of it every step
# (`native.py`, one `io.upload` of `E.R_BYTES`). At the shipped 512k capacity a decode step's image is
# 1,692,672 B and the host writes 114,432 B of it -- 6.8 %. The rest is `ix{r}.rec`/`ix{r}.gb` (which
# `ds_ix_gslot` publishes on the device) and, on a decode shape, `win_pos.{layer}` (which the fill writes
# only `if tables.prefill` and which only the prefill tiled attention stream binds). `_Tables.host_written`
# is the upload's extent; these three tests pin it against the provenance the coverage gate above maintains.

# the families with no host writer, and why -- the same reasons `UNTOUCHED_OK` carries, restated here so a
# family added to one list without the other fails a test rather than shipping bytes or, worse, dropping them
DEVICE_OWNED: dict[str, str] = {
    "ix1.rec": "DEVICE: ds_ix_gslot writes every group's slot records",
    "ix2.rec": "DEVICE: ds_ix_gslot writes every group's slot records",
    "ix1.gb": "DEVICE: ds_ix_gslot writes gbase[g] = g*tp*keys",
    "ix2.gb": "DEVICE: ds_ix_gslot writes gbase[g] = g*tp*keys",
    "win_pos": "STEP-CLASS: written for prefill shapes only, and no decode graph reads it",
}


def _spans(tb) -> dict[str, tuple[int, int]]:
    """Each table's extent in the image: `[its offset, the next table's)`. `add` rounds every table up to
    256 B, so the rounded end IS the next offset and these tile the image exactly."""
    order = list(tb.spec)
    return {
        name: (tb.off[name], tb.off[order[i + 1]] if i + 1 < len(order) else tb.nbytes)
        for i, name in enumerate(order)
    }


def _excluded_families(tb) -> set[str]:
    spans = _spans(tb)
    return {
        _family(name)
        for name, (lo, hi) in spans.items()
        if any(a <= lo and hi <= b for a, b in tb.device_written)
    }


def test_the_upload_ranges_are_exactly_the_host_written_ones(m):
    """`host_written` and `device_written` partition the image: no gap, no overlap, nothing outside it.

    A gap would be bytes no upload carries and no kernel writes -- stale from the previous step. An overlap
    would mean a range is in both lists, and the upload's extent would no longer be the complement of what
    the device owns.
    """
    for shape, tb in m.tables.items():
        assert tb.device_written, f"{shape}: nothing excluded, so the upload is still the whole image"
        spans = sorted(tb.host_written + tb.device_written)
        at = 0
        for lo, hi in spans:
            assert lo == at, f"{shape}: {lo} where the previous range ended at {at} (a gap or an overlap)"
            assert hi > lo, f"{shape}: an empty range at {lo}"
            at = hi
        assert at == tb.nbytes, f"{shape}: the ranges end at {at}, not the image's {tb.nbytes}"


def test_only_a_device_owned_family_is_excluded_from_the_upload(m):
    """The exclusion set is exactly the device-owned families, and every one of them has a reviewed reason.

    This is the guard that keeps the upload honest: a family dropped from the upload without a writer on the
    device would be bytes the host computes and the device never receives, which is a wrong answer rather
    than a slow step. `win_pos` is the only shape-dependent one -- the fill writes it `if tables.prefill`,
    and only the prefill tiled attention stream binds it.
    """
    for shape, tb in m.tables.items():
        families = _excluded_families(tb)
        want = {"ix1.rec", "ix2.rec", "ix1.gb", "ix2.gb"}
        if not shape.prefill:
            want.add("win_pos")
        assert families == want, (
            f"{shape}: excluded {sorted(families)}, expected {sorted(want)}. A family added here without a "
            f"writer on the device is a correctness bug; one added to `UNTOUCHED_OK` as DEVICE-WRITTEN "
            f"belongs here too."
        )
        # and the reasons are the coverage gate's own, so the two lists cannot drift apart
        for family in families:
            assert family in UNTOUCHED_OK, f"{family} is excluded from the upload with no reviewed reason"
            assert UNTOUCHED_OK[family] == DEVICE_OWNED[family], (
                f"{family}: the upload's reason and the coverage gate's disagree -- "
                f"{DEVICE_OWNED[family]!r} vs {UNTOUCHED_OK[family]!r}"
            )


def test_the_single_token_decode_upload_is_a_fraction_of_the_image(m):
    """The hot shape -- one token, the decode step -- must upload a small fraction of its image.

    Measured on this fixture's geometry: 195,840 B of image, 37,632 B host-written (19.2 %). At the shipped
    512k capacity it is 1,692,672 B and 114,432 B (6.8 %), a 14.8x cut. The threshold is loose on purpose:
    it is here to fail if the upload ever goes back to the whole image, not to pin a byte count.
    """
    from resin_models_gaudi.deepseek_v41.model import Shape

    tb = m.tables[Shape(1, False)]
    host = sum(hi - lo for lo, hi in tb.host_written)
    assert host < tb.nbytes // 4, (
        f"a one-token decode step uploads {host} of {tb.nbytes} B ({100 * host / tb.nbytes:.1f} %); the "
        f"device-owned tables are back in the upload"
    )
