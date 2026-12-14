"""``scripts/launch_segments.py`` over synthetic launch logs.

The log is the same one ``tests/test_launch_timeline.py`` writes: a version-2 header (with the monotonic anchor
``origin_ns``), then one 16-byte ``(ticks, recipe, pad)`` record per launch, with a ``names.<pid>.tsv`` sidecar.

What is gated: the segment rule (a new segment at an embed NOT preceded by an embed, so a CP4 round's two
back-to-back embeds stay one segment), one segment per embed launch for plain and draft/verify steps, the collective
count per segment through ``--skew-dir``, and that a log with no embed at all does not crash.
"""

from __future__ import annotations

import json

from scripts.launch_segments import main
from scripts.launch_timeline import HEADER_V2, MAGIC, RECORD

ORIGIN_NS = 1_000_000_000


def write_log(directory, pid: int, rows: list[tuple[float, int, str]], *, capacity: int = 4096) -> None:
    """``rows`` are ``(ns, recipe, name)``; ticks are nanoseconds offset by a non-zero TSC (zero ends the log)."""
    base = 1 << 40
    names = {}
    head = HEADER_V2.pack(MAGIC, 2, RECORD.size, 1.0, base, capacity, ORIGIN_NS)
    blob = bytearray(head)
    for ns, ri, name in rows:
        names[ri] = name
        blob += RECORD.pack(base + int(ns), ri, 0)
    blob += b"\0" * (len(head) + capacity * RECORD.size - len(blob))
    (directory / f"launches.{pid}.bin").write_bytes(bytes(blob))
    (directory / f"names.{pid}.tsv").write_text(
        "# recipe\tname\n" + "".join(f"{ri}\t{name}\n" for ri, name in sorted(names.items()))
    )


def write_skew(directory, pid: int, rows: list[tuple[int, int, str]]) -> None:
    """``rows`` are ``(ordinal, monotonic_ns, kind)`` as ``skew_note`` writes them (module 4)."""
    (directory / f"skew.{pid}.tsv").write_text("".join(f"{o}\t{ns}\t4\t{kind}\n" for o, ns, kind in rows))


def run(directory, *extra: str) -> None:
    import sys

    argv = sys.argv
    sys.argv = ["launch_segments.py", str(directory), *extra]
    try:
        main()
    finally:
        sys.argv = argv


def cp4_round(t0_ms: float) -> list[tuple[float, int, str]]:
    """One CP4 round: TWO consecutive embeds (one per slice), then the round's launches."""
    return [
        (t0_ms * 1e6, 0, "ds41_embed_T512"),
        (t0_ms * 1e6 + 1000, 0, "ds41_embed_T512"),
        (t0_ms * 1e6 + 2000, 1, "ds41_attn_T512"),
        (t0_ms * 1e6 + 3000, 2, "ds41_moe_T512"),
        (t0_ms * 1e6 + 4000, 1, "ds41_attn_T512"),
    ]


def test_a_cp4_rounds_two_embeds_stay_one_segment(tmp_path, capsys):
    rows = cp4_round(0.0) + cp4_round(10.0)
    write_log(tmp_path, 100, rows)
    run(tmp_path, "--json", str(tmp_path / "out.json"))
    out = capsys.readouterr().out
    assert "2 program run(s)" in out, out
    report = json.loads((tmp_path / "out.json").read_text())
    assert len(report["segments"]) == 2
    assert [s["launches"] for s in report["segments"]] == [5, 5]
    assert report["segments"][0]["embed"] == "ds41_embed_T512"
    # the gap between the two rounds is the host tail: 10 ms minus the round's own 4 us
    assert report["segments"][1]["gap_ms"] == 10.0 - 0.004


def test_plain_and_draft_verify_steps_are_one_segment_per_embed(tmp_path, capsys):
    # one recipe id per NAME: the sidecar maps recipe -> name, so two names cannot share an id
    rows = [
        (0.0, 0, "ds41_embed_T1_g4"),
        (1_000.0, 1, "ds41_attn_T1_g4"),
        (2_000.0, 0, "ds41_embed_T1_g4"),
        (3_000.0, 1, "ds41_attn_T1_g4"),
        (4_000.0, 2, "ds41_embed_T8_g4"),  # draft
        (5_000.0, 3, "dsp_attn_T8"),
        (6_000.0, 4, "ds41_embed_T4_g4"),  # verify
        (7_000.0, 5, "ds41_attn_T4_g4"),
    ]
    write_log(tmp_path, 200, rows)
    run(tmp_path)
    out = capsys.readouterr().out
    assert "4 program run(s)" in out, out
    assert "ds41_embed_T1_g4" in out and "ds41_embed_T8_g4" in out and "ds41_embed_T4_g4" in out


def test_skew_dir_counts_collectives_in_each_segment(tmp_path, capsys):
    rows = cp4_round(0.0) + cp4_round(10.0)
    write_log(tmp_path, 300, rows)
    skew = tmp_path / "skew"
    skew.mkdir()
    # two collectives in the first round, one in the second (CLOCK_MONOTONIC = ORIGIN_NS + log ns)
    write_skew(
        skew,
        300,
        [
            (1, ORIGIN_NS + 2_500_000, "all_gather"),
            (2, ORIGIN_NS + 3_500_000, "all_reduce"),
            (3, ORIGIN_NS + 12_500_000, "tail_all_reduce"),
        ],
    )
    run(tmp_path, "--skew-dir", str(skew), "--json", str(tmp_path / "out.json"))
    report = json.loads((tmp_path / "out.json").read_text())
    assert [s["collectives"] for s in report["segments"]] == [2, 1], report["segments"]


def test_a_log_with_no_embed_does_not_crash(tmp_path, capsys):
    rows = [(0.0, 0, "ffn_T2048"), (1_000.0, 1, "ffn_T2048")]
    write_log(tmp_path, 400, rows)
    run(tmp_path)
    out = capsys.readouterr().out
    # one segment, no embed named: reported rather than crashed on
    assert "1 program run(s)" in out, out
    assert "(no embed)" in out, out
