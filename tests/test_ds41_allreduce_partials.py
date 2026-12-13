"""The per-layer partial is summed by the COLLECTIVE, not by the next graph -- and the two arms are one call apart.

WHY THIS FILE EXISTS. `GATHER_T` was 16: a narrow decode step all-gathered the ranks' partials into `pall` and
summed them inside `rg_mhc_res_f32` (which takes a rank dimension), instead of all-reducing them. The arithmetic
is the same sum either way; the COLLECTIVE is not, and that is what cost the wedge: a bs1 decode step issued 80
`hcclAllGather`s of 5,120 f32 (20 KB) a step, and on 2026-12-13 one of them lost its completion on rank 1 --
`hcl.log` names it (`ArchStream 0 is stuck on Long So value 0x1a51d`, 18 signals missing: 9 scaleup sends, 9
scaleup receives, 3 EDMA copies, 1 force-order), the 9 compute completions behind it sat queued and undispatched,
and the same two network queues had stuck in an earlier boot. `GATHER_T` is 0 now, so every shape takes the
all-reduce arm that every step wider than 16 columns and every CP4 round already ran.

WHAT IS PINNED HERE, on the same fake model the step-program gate uses, for a T=1 two-rank decode shape:
  * the two arms make the SAME NUMBER of calls, and every call is identical except the per-layer partials -- the
    change is a collective kind and a binding, not a different graph and not a different count;
  * the gathered arm issues `allgather(partial, pall, hidden * T)` and the reduced arm issues
    `allreduce(partial, hidden * T)` IN PLACE (one address: the partial is its own receive buffer);
  * the head's logits gather is an `allgather` in BOTH arms -- it gathers disjoint vocabulary slices, so a sum
    there would be wrong -- and it is the ONLY all-gather left in a reduced step;
  * the Engram embedding's all-reduce is in both arms, untouched;
  * the shipped constant is 0, so the arm this file compares is the arm production runs.

WHERE THE SUM HAPPENS, which is why the two arms are the same arithmetic:
  gathered: `allgather` fills `pall = [p_0 | ... | p_{r-1}]` (H, T, ranks), and `rg_mhc_res_f32` sums the rank
            dimension while it applies the mHC post: `X_out = post(sum_r p_r) + comb^T X`.
  reduced:  `allreduce` leaves `sum_r p_r` in `p` (H, T, 1), and the SAME kernel with ranks=1 reads it.
Same kernel, same node, same sum. The one thing this gate cannot check is bit-exactness: a 4-way f32 sum in a
different association order can differ in the last ulp, and that is the boot's parity arm, not a CPU test.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_deepseek_v41_step_program import model, registers, steps

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.deepseek_v41 import model as M

PARTIALS = ("allgather", "allreduce")


def _calls(gathered: bool, T: int = 1, nranks: int = 2) -> list:
    """The step program's calls for a T-column decode shape, in the arm `gathered` selects."""
    _, m, prog = model(nranks)
    m.d = SimpleNamespace(
        hidden=m.d.hidden,
        vocab=m.d.vocab,
        ranks=m.d.ranks,
        gathered=lambda tokens: gathered,
    )
    s = M.Shape(T, False)
    program = m._step_program(s, prog)
    counts, logits = next(iter(steps()))
    return program.calls(
        registers(M, m, counts, logits), m._sections(0, m.n_layers, logits, s.prefill)
    )


def _per_layer_partials(calls: list) -> list[int]:
    """The indices of the calls that carry a per-layer partial: `allreduce`/`allgather` of `hidden * T` f32.

    The Engram embedding's all-reduce is 256 * J * T and the head's gather is the vocabulary count, so the
    partials are the collectives whose count is the hidden size -- which is the only count that repeats twice a
    layer.
    """
    hidden = 16  # the fixture's `d.hidden`
    out = []
    for i, (kind, args) in enumerate(calls):
        if kind == "allreduce" and args[1] == hidden:
            out.append(i)
        elif kind == "allgather" and args[2] == hidden:
            out.append(i)
    return out


def test_the_two_arms_differ_only_in_the_partials_collective():
    """Same calls, same order, same count: the change is a kind and a binding, not a different graph."""
    gathered, reduced = _calls(True), _calls(False)
    assert len(gathered) == len(reduced), "the arms must make the same number of calls"
    partials = _per_layer_partials(gathered)
    assert partials, "the fixture must exercise the per-layer partial"
    for i, (a, b) in enumerate(zip(gathered, reduced)):
        if i in partials:
            assert a[0] == "allgather" and b[0] == "allreduce", (i, a, b)
        else:
            assert a == b, f"call {i} differs outside the partials: {a} vs {b}"


def test_the_reduced_arm_sums_in_place():
    """`allreduce(address, count)` with the partial as its own receive buffer: one buffer, one address."""
    reduced = _calls(False)
    gathered = _calls(True)
    for i in _per_layer_partials(gathered):
        kind, args = reduced[i]
        assert kind == "allreduce"
        assert len(args) == 3, (
            args
        )  # (address, count, bf16): in place, no receive address
        send, recv, count = gathered[i][1][:3]
        assert args[0] == send, "the reduce must land where the partial already is"
        assert args[1] == count, "the same f32 count per rank in both arms"


def test_the_head_still_gathers_in_both_arms():
    """The head's logits gather moves disjoint vocabulary slices -- a sum would be wrong -- so it stays."""
    gathered, reduced = _calls(True), _calls(False)
    gathers = [i for i, (k, _) in enumerate(reduced) if k == "allgather"]
    assert len(gathers) == 1, (
        f"a reduced step has exactly one all-gather (the head's): {gathers}"
    )
    assert gathered[gathers[0]] == reduced[gathers[0]], (
        "the head's gather is the same call in both arms"
    )


def test_the_engram_embedding_all_reduce_is_untouched():
    """The Engram embedding's all-reduce is not a per-layer partial and must not move."""
    gathered, reduced = _calls(True), _calls(False)
    big = [i for i, (k, a) in enumerate(reduced) if k == "allreduce" and a[1] != 16]
    assert big, "the fixture must exercise the Engram all-reduce"
    for i in big:
        assert gathered[i] == reduced[i]


@pytest.mark.parametrize("T", [1, 2, 4, 8, 16])
def test_the_shipped_constant_takes_the_all_reduce_arm(T):
    """`GATHER_T = 0`: every decode shape production runs is on the all-reduce arm this file compares."""
    assert M.GATHER_T == 0, (
        "GATHER_T is not 0: the decode step is back on the all-gather arm that lost a completion on 2026-12-13 "
        "(see the constant's comment)"
    )
    # the model's own predicate, so this cannot drift from what `_step_program` and `rd` consult
    dims = SimpleNamespace(ranks=4, gather_tokens=M.GATHER_T)
    assert L.Dims.gathered(dims, T) is False, (
        f"a {T}-column decode step is gathered again"
    )
