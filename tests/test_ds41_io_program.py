"""The executor's io program builds, section by section, on a host with no card.

WHY THIS FILE EXISTS. be8faf9 added two upload sections to ``deepseek_v41/native.py`` and one of them ended
with a bare ``io.end()`` -- no open ``select`` to close. Every source-order gate was green (160 neighbours),
``cargo`` was clean, and the first four-card boot died at attach: ``ValueError: end without an open take or
select``. Nothing on the host built the program the executor builds. ``_upload_sections`` is now that build as
a function, and this gate runs it over the checkpoint-free fixture's real ``_Tables`` for every shape, both
Engram placements, and walks the result with ``GaudiProgram.finish()`` and ``calls`` -- the same builder and
walk a card runs. RED on be8faf9: the stray ``end()`` raises at ``finish``.
"""

from __future__ import annotations

import pytest

import resin._resin as native

pytestmark = pytest.mark.skipif(
    not hasattr(native, "GaudiProgram"), reason="resin built without the gaudi feature",
)

R_IMAGE, R_BYTES, R_STAGE = 12, 13, 14
HOST, STRIDE, EVENTS = 0x7F00_0000_0000, 1 << 21, 20


class Registers:
    REGISTERS = 22
    R_IMAGE, R_BYTES, R_STAGE = R_IMAGE, R_BYTES, R_STAGE


def _shapes(m):
    """Every decode shape under both Engram placements, the model's tables rebuilt for each BEFORE it is
    used (a generator: a list would leave the last rebuild's tables in place for every earlier shape)."""
    from resin_models_gaudi.deepseek_v41 import model as M

    for engram in ("card", "host"):
        for s in m.shapes:
            if s.prefill:
                continue
            m.engram = engram
            m.tables = {s: M._Tables(s, m) for s in m.shapes}
            yield engram, s


def _build(m, s):
    from resin_models_gaudi.deepseek_v41.native import _upload_sections

    io = native.GaudiProgram(Registers.REGISTERS)
    _upload_sections(io, Registers, m, s, HOST, STRIDE, EVENTS)
    io.finish()
    return io


def _cover(ranges):
    """The bytes a list of (address, length) covers, as a sorted run list."""
    out = []
    for a, n in sorted(ranges):
        if out and out[-1][1] == a:
            out[-1][1] = a + n
        else:
            out.append([a, a + n])
    return [tuple(r) for r in out]


def _uploads(io, section, k):
    registers = [0] * Registers.REGISTERS
    registers[R_IMAGE] = k
    calls = io.calls(registers, [section])
    # an upload call records (device address, host address, bytes); the host address is copy k's
    return [(c[1][0], c[1][2], c[1][1]) for c in calls if c[0] == "upload"]


@pytest.fixture(scope="module")
def m():
    from ds41_fixture import config as _config
    from test_deepseek_v41_native_fill import model as _model

    m = _model(cfg=_config())
    m.table = 0x1_0000_0000  # the device table buffer's address (the real one is bound at load)
    return m


def test_every_shape_builds_its_upload_sections(m):
    """``finish()`` is the builder's own pairing check: an ``end()`` with no open select raises here."""
    for engram, s in _shapes(m):
        io = _build(m, s)
        names = list(io.sections)
        assert names[:3] == ["upload", "upload_pre", "upload_eg"], (engram, s, names)


def test_the_split_uploads_sum_to_the_whole_and_cut_at_the_token_tables(m):
    """`upload_pre` + `upload_eg` carry exactly the bytes `upload` carries, cut at `_Tables.late`: the late
    upload is the token tables (`tok`, and with the host Engram every `eg.{layer}`), the early one the rest."""
    for engram, s in _shapes(m):
        tb = m.tables[s]
        io = _build(m, s)
        whole = sorted((a, b) for a, b, _ in _uploads(io, 0, 0))
        pre = sorted((a, b) for a, b, _ in _uploads(io, 1, 1))
        late = sorted((a, b) for a, b, _ in _uploads(io, 2, 1))
        want = sorted((m.table + lo, hi - lo) for lo, hi in tb.host_written)
        assert whole == want, (engram, s, "the whole upload is `host_written`")
        assert _cover(pre + late) == _cover(want), (engram, s, "the split covers the whole upload's bytes")
        assert sum(b for _, b in pre + late) == sum(b for _, b in want), (engram, s, "no byte twice")
        assert late == sorted((m.table + lo, hi - lo) for lo, hi in tb.late), (engram, s)
        # each upload reads its copy's bytes: the host address is the copy's base plus the range's offset
        for a, b, h in _uploads(io, 2, 1):
            assert h == HOST + STRIDE + (a - m.table), (engram, s, (a, h))
        if engram == "host":
            eg = {m.table + tb.off[f"eg.{layer}"] for layer in m.engram_layers}
            assert eg <= {a for a, _ in late}, (engram, s, "the host Engram's eg rows are in the late upload")
            assert not (eg & {a for a, _ in pre})
        else:
            assert late == [(m.table + tb.off["tok"], 256)], (engram, s, "card Engram: only `tok` is late")


def test_each_sections_event_select_is_paired(m):
    """``upload`` and ``upload_eg`` each end with a select over R_IMAGE whose two arms record host copy 0's
    and copy 1's event slots: the walk takes ONE arm, so exactly one record, of ``EVENTS + k`` for copy ``k``.
    ``upload_pre`` has no select and records nothing (it is never the last upload of the image)."""
    for engram, s in _shapes(m):
        io = _build(m, s)
        for k in (0, 1):
            for section in (0, 2):
                registers = [0] * Registers.REGISTERS
                registers[R_IMAGE] = k
                calls = io.calls(registers, [section])
                kinds = [c[0] for c in calls]
                assert kinds[-1] == "record" and kinds.count("record") == 1, (engram, s, section, k, kinds[-4:])
                assert calls[-1][1] == [EVENTS + k], (engram, s, calls[-1])
        registers = [0] * Registers.REGISTERS
        kinds = [c[0] for c in io.calls(registers, [1])]
        assert "record" not in kinds, (engram, s, "upload_pre records no event")


def test_red_a_bare_end_in_a_section_without_a_select_is_refused():
    """The defect of be8faf9, reproduced on the builder: the gate must fail on it, not only pass on the fix."""
    io = native.GaudiProgram(Registers.REGISTERS)
    io.section("upload_pre")
    io.upload(0x1_0000_0000, (HOST, R_IMAGE, STRIDE), 4096)
    with pytest.raises(ValueError, match="end without an open take or select"):
        io.end()  # the builder refuses it here; finish() would too
