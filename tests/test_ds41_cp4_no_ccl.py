"""`RESIN_CP4_NO_CCL`: the collectives' timing arm is off by default, says so, and is consulted in one place.

WHY THIS FILE EXISTS. The arm exists to price the CP4 round's 248 collectives by running an otherwise identical
round with them removed, so three things have to be true or the number it produces is not about the collectives:
it must be OFF unless asked for (`"0"` is off -- the tree's convention, which `508e0a6` had to fix once already),
it must be consulted at ONE place inside `collective()` rather than at each call site (so the op count and the
ordering cannot drift between the arms), and it must be impossible to mistake for a real run, because its tokens
are meaningless.

What is pinned here is the flag's plumbing, not a number: the number needs a card and a boot.
"""

from __future__ import annotations

import inspect

from resin_models_gaudi.deepseek_v41 import native

ENV = "RESIN_CP4_NO_CCL"


def _fresh(monkeypatch, value: str | None) -> bool:
    """`no_ccl()` with the env set to `value` and the cache cleared, as a new process would see it."""
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    monkeypatch.setattr(native, "_NO_CCL", None)
    return native.no_ccl()


def test_the_arm_is_off_by_default_and_zero_is_off(monkeypatch):
    """Unset, empty and `"0"` are all off; anything else is on. The default must be the real path."""
    assert _fresh(monkeypatch, None) is False, (
        "the arm must be off when the variable is unset"
    )
    assert _fresh(monkeypatch, "") is False, (
        "an empty value is off, like every other flag in this tree"
    )
    assert _fresh(monkeypatch, "0") is False, (
        "`0` is off -- the convention, and the bug 508e0a6 fixed"
    )
    assert _fresh(monkeypatch, "1") is True
    # any other value is on, rather than a silently ignored typo
    assert _fresh(monkeypatch, "yes") is True


def test_the_flag_is_read_once_then_cached(monkeypatch):
    """The real path's whole cost is one bool read: the env is read at the first collective, not at each."""
    assert _fresh(monkeypatch, "1") is True
    monkeypatch.setenv(ENV, "0")
    assert native.no_ccl() is True, (
        "a cached flag: changing the env mid-run cannot arm or disarm a round"
    )


def test_collective_consults_the_flag_in_exactly_one_place():
    """`collective()` is the one place: a per-call-site check would let the two arms' op counts diverge."""
    source = inspect.getsource(native.cp4_program)
    start = source.index("    def collective(")
    end = source.index("    for section in C4.round_sections(")
    body = source[start:end]
    assert body.count("no_ccl()") == 1, (
        "the flag must be consulted once, inside `collective`, so every collective is skipped the same way: "
        f"{body.count('no_ccl()')} consults"
    )
    # ... and it must come AFTER the ordinal (and the trace line, which is the last thing before the dispatch),
    # so the arm counts the same collectives the real one does, and BEFORE the dispatch, so nothing reaches the
    # stream. `seam = payload` is the dispatch's first statement.
    assert (
        body.index("_ordinal[0] += 1")
        < body.index("handle.write(line)")
        < body.index("no_ccl()")
        < body.index("seam = payload")
    ), (
        "the flag must be consulted after the ordinal and the trace, and before the dispatch"
    )


def test_the_announcement_names_the_flag_and_says_the_tokens_are_meaningless(
    capsys, monkeypatch
):
    """One line, once a process: a debug configuration that can be mistaken for the product is a defect."""
    monkeypatch.setattr(native, "_NO_CCL_ANNOUNCED", False)
    native._announce_no_ccl(2)
    first = capsys.readouterr().err
    assert "RESIN_CP4_NO_CCL=1" in first, (
        "the line must name the variable that armed it"
    )
    assert "MEANINGLESS" in first, "the line must say the tokens cannot be used"
    assert "rank 2" in first, "the line must say which rank printed it"
    # once a process, not once a round
    native._announce_no_ccl(2)
    assert capsys.readouterr().err == "", "the announcement must not repeat every round"


def test_the_flag_is_not_armed_by_the_bench_or_the_deploy_presets():
    """A production path must not set it: it is a timing arm, so nothing that ships may enable it."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for path in (
        root / "deploy" / "models.py",
        root / "deploy" / "serving.py",
        root / "scripts" / "bench.py",
    ):
        assert ENV not in path.read_text(), (
            f"{path} sets {ENV}: the timing arm must stay a diagnostic"
        )


def test_the_section_list_does_not_know_about_the_flag():
    """The arm runs the same sections in the same order: `round_sections` builds them without consulting the
    flag, so the two arms differ in the collectives and nothing else -- which is what makes their walls
    subtractable."""
    from resin_models_gaudi.deepseek_v41 import cp4 as C4

    assert ENV not in inspect.getsource(C4), (
        "the section list must not branch on the timing arm"
    )
