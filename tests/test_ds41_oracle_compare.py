"""The oracle gate's comparison logic, RED-first: a deliberately-wrong reference id must be caught.

Why this file exists before the gate is ever trusted. `notes/obsolete-goals.md`: "Every correctness gate must
be RED on the unfixed code first (independent oracle, not self-produced)." A comparison harness that reports
"match" because it compares the wrong two lists, or because it truncates at the first EOS on both sides and
then compares empty to empty, is decoration -- and the failure mode is invisible, because a green gate looks
exactly like a correct implementation.

So each check is driven here with a MUTATED reference and must report a divergence at the mutated index. No
card: the checks are pure functions, which is why they are pure functions.
"""

from __future__ import annotations

from scripts.oracle_mode import (
    EOS,
    before_eos,
    first_divergence,
    generation_check,
    stop_check,
)

# the reference's own `capital` case: it stops after 3 tokens, the last of them EOS
WANT = [11111, 16, EOS]
GOT = [11111, 16, EOS]


def test_the_matching_case_is_green():
    check = generation_check(GOT, WANT)
    assert check["ok"] and check["first_divergence"] is None
    assert check["wright_eos_at"] == check["reference_eos_at"] == 2


def test_a_wrong_reference_id_is_caught_at_its_index():
    """RED-first: mutate one reference id and the check must fail AT THAT INDEX. Without this, "match" could
    mean "compared the wrong lists"."""
    for index in range(len(WANT)):
        wrong = list(WANT)
        wrong[index] = wrong[index] + 1
        check = generation_check(GOT, wrong)
        assert not check["ok"], f"a wrong id at {index} was not caught"
        assert check["first_divergence"] == index, (index, check["first_divergence"])
        # at the EOS index the mutation removes the reference's EOS, so Wright's list is the shorter one and
        # `wright_at` is empty -- which is itself the divergence, and the reason the truncation is compared by
        # length and not only element for element
        if check["wright_at"]:
            assert check["wright_at"][0] == GOT[index]


def test_a_wrong_reference_id_is_caught_even_when_it_is_the_eos():
    """The EOS is the most likely id to be wrong in a way that hides: if the reference's EOS index is mutated
    and the check truncated both sides first, the two could compare equal on the shorter lists."""
    wrong = [11111, 16, 5]
    check = generation_check(GOT, wrong)
    assert not check["ok"]
    assert check["first_divergence"] == 2


def test_emitting_past_the_eos_is_caught():
    """Wright emits the EOS and keeps going. The truncation means the ids still "match", so this must be
    caught by the truncation length, not by the ids."""
    got = [11111, 16, EOS, 999, 1000]
    check = generation_check(got, WANT)
    assert check["ok"], "the ids before the EOS match, and that is the comparison"
    stop = stop_check(got, finished_at=None)
    assert not stop["ok"] and stop["verdict"] == "past_eos", stop


def test_stopping_exactly_at_the_eos_is_green():
    stop = stop_check(GOT, finished_at=2)
    assert stop["ok"] and stop["verdict"] == "ok", stop


def test_never_finishing_is_caught():
    """A run that reaches the cap and never reports `finished` is a different defect from emitting past the
    EOS, and both must be distinguishable in the report."""
    got = [7, 8, 9]
    stop = stop_check(got, finished_at=None)
    assert not stop["ok"] and stop["verdict"] == "never", stop


def test_a_shorter_generation_is_a_divergence_at_its_end():
    """If Wright stops early, the ids agree up to the truncation and then Wright has nothing: that is a
    divergence at the shorter length, not a match."""
    check = generation_check([11111], WANT)
    assert not check["ok"] and check["first_divergence"] == 1


def test_before_eos_and_first_divergence_agree_on_the_edges():
    assert before_eos([]) == ([], None)
    assert before_eos([EOS]) == ([], 0)
    assert before_eos([5, EOS, 7]) == ([5], 1)
    assert first_divergence([], []) is None
    assert first_divergence([], [1]) == 0
    assert first_divergence([1], [1]) is None
