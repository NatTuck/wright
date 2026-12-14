"""``scripts/draft_trace_agree.py``: the ranks' draft decisions compared from a boot's trace files.

WHY THIS FILE EXISTS. The checker is the gate that says the four ranks of a tensor-parallel replica agreed about
every decode step, and a gate nobody has seen fail is decoration. The first test here is the REAL pre-fix
artifact -- the trace of the boot that wedged, four files, one rank answering ``true`` where three answered
``false`` -- so the checker is validated against the defect it exists for rather than against a case invented to
suit it.

The second test is the positive result: step times that differ across ranks (which they must, they are each
rank's own measurement) with the decision and its inputs agreeing. That is what a boot on the fixed policy should
print, and it is worth pinning that the checker does NOT call it a failure -- otherwise the obvious reading of a
red gate would be to make the measurements agree, which is the bug.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.draft_trace_agree import COLUMNS, compare, main, risk  # noqa: E402

# the pre-fix trace of the boot that wedged: 5 columns, no decision inputs
PRE_FIX = ROOT / "tests" / "fixtures" / "drafttrace_wedge"


def write(directory: Path, name: str, rows: list[list[str]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text("".join("\t".join(row) + "\n" for row in rows))


def full(run: int, result: bool, ratio: str, tokens: str, p_ms: str = "-", v_ms: str = "-", probe: str = "0", records: str = "0"):
    """A decision line with every column `draft_trace` writes."""
    return ["speculating", str(run), "None", "None", str(result).lower(), "1", ratio, tokens, p_ms, v_ms, probe, records]


def test_the_wedged_boots_own_trace_is_caught(tmp_path: Path) -> None:
    """RED against the real artifact: run 2294, one rank ``true`` and three ``false``."""
    if not PRE_FIX.is_dir():
        pytest.skip("the pre-fix trace fixture is not present")
    disagreements, _ = compare(PRE_FIX)
    assert disagreements, "the checker missed the divergence the wedge was caused by"
    assert any("run=2294" in line and "result" in line for line in disagreements), disagreements
    assert main([str(PRE_FIX)]) == 1


def test_step_times_may_differ_when_the_decision_and_its_inputs_agree(tmp_path: Path) -> None:
    """The positive result. Each rank measured its own step times; the decision reads none of them, so this is a
    pass -- and the checker has to say so, or the natural response to a red gate would be to make the measurements
    agree, which is the defect."""
    for rank, (p_ms, v_ms) in enumerate([("9.1", "21.4"), ("12.0", "25.5"), ("8.0", "18.2"), ("30.0", "70.0")]):
        write(tmp_path, f"drafttrace.{100 + rank}.tsv", [full(11, True, "2.229000", "2.200000", p_ms, v_ms)])
    disagreements, warnings = compare(tmp_path)
    assert not disagreements, disagreements
    assert any("own measurement differs" in line for line in warnings), warnings
    assert main([str(tmp_path)]) == 0


def test_a_rank_local_input_is_caught_even_when_the_answer_agrees(tmp_path: Path) -> None:
    """The answer agreeing today is not a property of the code if an input is rank-local: it is luck about where
    the two ratios fall relative to the break-even. So `ratio` and `tokens` are compared too, not only `result`."""
    write(tmp_path, "drafttrace.1.tsv", [full(7, False, "2.229000", "2.200000")])
    write(tmp_path, "drafttrace.2.tsv", [full(7, False, "2.523000", "2.200000")])
    disagreements, _ = compare(tmp_path)
    assert len(disagreements) == 1, disagreements
    assert "ratio" in disagreements[0], disagreements


def test_a_differing_acceptance_is_caught(tmp_path: Path) -> None:
    """`tokens` is the acceptance, and a difference there means the ranks' samples diverged -- a correctness
    problem upstream of the policy, which the checker should name rather than pass over."""
    write(tmp_path, "drafttrace.1.tsv", [full(9, True, "2.229000", "2.200000")])
    write(tmp_path, "drafttrace.2.tsv", [full(9, True, "2.229000", "1.800000")])
    disagreements, _ = compare(tmp_path)
    assert len(disagreements) == 1 and "tokens" in disagreements[0], disagreements


def test_a_missing_directory_is_an_error_not_an_empty_pass(tmp_path: Path) -> None:
    """A zero count is a claim about the instrument first: an absent trace must not read as "the ranks agreed"."""
    assert main([str(tmp_path / "absent")]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    disagreements, warnings = compare(empty)
    assert not disagreements
    assert any("no drafttrace" in line for line in warnings), warnings
    # AND AN EMPTY DIRECTORY MUST NOT PASS. `compare` has nothing to disagree about there, so a caller that only
    # reads its verdict prints "the ranks agree" about a trace that was never written -- which this script did,
    # once, on a boot that had not reached its first decode step. The exit status is the guard.
    assert main([str(empty)]) == 3, "an empty trace directory must not report agreement"


def test_the_risk_report_says_how_close_a_boot_came_to_a_flip(tmp_path: Path) -> None:
    """Agreement is not the whole answer. The decision's one remaining rank-local input is the acceptance, and a
    boot measured it differing at 3 steps in 2524 with a spread up to 0.26 -- while the closest agreeing step was
    0.0017 from the threshold. So a boot that agrees is evidence only if its margin is outside the spread, and
    the checker has to say which. This pins both readings."""
    # two ranks far from the threshold (0.17 away) and agreeing within a 0.01 spread: a boot that is evidence
    write(tmp_path, "drafttrace.1.tsv", [full(5, True, "2.228571", "2.200000", "15.0", "30.0")])
    write(tmp_path, "drafttrace.2.tsv", [full(5, True, "2.228571", "2.210000", "15.1", "30.1")])
    lines = risk(tmp_path)
    text = "\n".join(lines)
    assert "closest margin to a flip" in text, text
    assert "differed at 1 step(s)" in text, text
    # 0.174 from the threshold against a 0.01 spread: NOT inside it, so no alarm
    assert "INSIDE THE OBSERVED SPREAD" not in text, text
    # now a step whose margin is inside the spread: the alarm has to fire
    other = tmp_path / "close"
    write(other, "drafttrace.1.tsv", [full(5, True, "2.228571", "2.026000", "15.0", "30.0")])
    write(other, "drafttrace.2.tsv", [full(5, True, "2.228571", "2.270000", "15.1", "30.1")])
    text = "\n".join(risk(other))
    assert "INSIDE THE OBSERVED SPREAD" in text, text


def test_the_margin_mirrors_the_policy() -> None:
    """The risk report is arithmetic on `MARGIN`; a margin that drifted from the policy's would make every boot's
    risk figure quietly wrong, which is the failure mode of a diagnostic nobody re-derives."""
    from scripts.draft_trace_agree import MARGIN

    rust = (ROOT / "crates" / "resin-gaudi" / "src" / "draft_choice.rs").read_text()
    assert f"pub const MARGIN: f64 = {MARGIN};" in rust, MARGIN
    python = (ROOT / "models" / "gaudi" / "resin_models_gaudi" / "draft_choice.py").read_text()
    assert f"MARGIN = {MARGIN}" in python, MARGIN
    """The header the checker parses is the one `draft_trace` writes, in order: a new column in the Rust without
    one here would silently shift `result` into `rows`."""
    source = (ROOT / "crates" / "resin-py" / "src" / "gaudi_ds41.rs").read_text()
    start = source.index("fn draft_facts(")
    body = source[start : source.index("\n    }\n", start)]
    # the format string's own columns, in order
    assert '"\\t{rows}\\t{ratio:.6}\\t{tokens:.6}\\t{}\\t{}\\t{}\\t{}"' in body, body
    assert '"{at}\\t{run}\\t{decided_here:?}\\t{frame:?}\\t{result}{extra}"' in source
    assert COLUMNS == (
        "at", "run", "decided_here", "frame", "result", "rows", "ratio", "tokens", "p_ms", "v_ms", "probe",
        "records",
    ), COLUMNS
    assert '"\\t{rows}\\t{ratio:.6}\\t{tokens:.6}\\t{}\\t{}\\t{}\\t{}"' in body, body


def test_a_tokens_split_is_classified_as_phase_or_data(tmp_path: Path) -> None:
    """A differing `tokens` is one of two very different defects, and the record counts say which.

    Boot 4 showed the phase kind: rank 0's value at run 728 was exactly the value the other three reached at run
    731, i.e. the same data read one acceptance record apart. That is an ordering defect. A split at the SAME
    record count would be different data -- a correctness defect upstream of the policy -- and the checker has to
    tell them apart, because the two are fixed in different places.
    """
    # the same record count, different tokens: the DATA differs
    write(tmp_path / "data", "drafttrace.1.tsv", [full(9, True, "2.228571", "2.500000", "15.0", "30.0")])
    write(tmp_path / "data", "drafttrace.2.tsv", [full(9, True, "2.228571", "2.700000", "15.1", "30.1")])
    disagreements, _ = compare(tmp_path / "data")
    assert len(disagreements) == 1 and "DATA" in disagreements[0], disagreements
    assert "PHASE" not in disagreements[0], disagreements
    # one rank a record ahead, and the values one step apart: the PHASE kind
    write(
        tmp_path / "phase",
        "drafttrace.1.tsv",
        [full(9, True, "2.228571", "2.960362", "15.0", "30.0", "0", "7")],
    )
    write(
        tmp_path / "phase",
        "drafttrace.2.tsv",
        [full(9, True, "2.228571", "2.700453", "15.1", "30.1", "0", "6")],
    )
    disagreements, _ = compare(tmp_path / "phase")
    assert len(disagreements) == 1 and "PHASE" in disagreements[0], disagreements
    assert "7, 6" in disagreements[0] or "6, 7" in disagreements[0], disagreements


def test_a_native_rank_boot_is_not_reported_as_a_disagreement(tmp_path: Path) -> None:
    """On a native-rank boot only the DRIVER runs the policy: `verified` is guarded by
    `drafting.decided.is_none()`, so a follower's acceptance is frozen at the prior while the driver's grows, and a
    follower still writes `speculating` lines. Comparing them would report a `tokens` disagreement on a HEALTHY
    boot, and the record counts would label it PHASE -- a false positive of exactly the kind this checker exists to
    prevent. A deciding rank's `frame` is None; a follower's carries the driver's decision.
    """
    # the driver decides and records; the followers replay (frame set) and have recorded nothing
    write(tmp_path, "drafttrace.1.tsv", [full(9, True, "2.228571", "2.900000", "15.0", "30.0", "0", "7")])
    for rank in (2, 3):
        line = full(9, True, "2.228571", "1.200000", "15.1", "30.1", "0", "0")
        line[3] = "Some(true)"  # frame: the driver's decision, shipped
        write(tmp_path, f"drafttrace.{rank}.tsv", [line])
    disagreements, warnings = compare(tmp_path)
    assert not disagreements, f"a healthy native-rank boot was reported as a disagreement: {disagreements}"
    assert any("NATIVE-RANK" in line for line in warnings), warnings


def test_a_rank_without_the_records_column_is_unclassified_not_misclassified(tmp_path: Path) -> None:
    """A trace from an older extension has no `records` column on some ranks. The counts are then only some ranks'
    values, so a difference among them is not evidence of a phase -- say unclassified rather than guess DATA."""
    old = full(9, True, "2.228571", "2.500000", "15.0", "30.0")
    del old[-1]  # an 11-column line: no `records`
    write(tmp_path, "drafttrace.1.tsv", [old])
    write(tmp_path, "drafttrace.2.tsv", [full(9, True, "2.228571", "2.700000", "15.1", "30.1", "0", "7")])
    disagreements, _ = compare(tmp_path)
    assert len(disagreements) == 1, disagreements
    assert "unclassified" in disagreements[0], disagreements
    assert "DATA" not in disagreements[0].replace("unclassified", ""), disagreements
