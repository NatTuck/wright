"""The scratch-poison diagnostic: what it writes, and what it must never write.

`RESIN_DS41_SCRATCH_POISON` exists to answer one question -- does a graph read a byte it did not write? -- by
writing a pattern over the step program's device scratch and comparing two runs that differ only in the
pattern. A diagnostic that silently poisons the wrong thing is worse than no diagnostic: poisoning the KV
arena destroys every request's history, and poisoning a CONSTANT (uploaded once at attach, never rewritten)
breaks the model rather than testing it. So the exclusions are the whole design, and they are what this file
pins.

No card: the device is a recorder.
"""

from __future__ import annotations

from types import SimpleNamespace

from resin_models_gaudi.deepseek_v41.model import DeepSeekV41Gaudi


def _model(spans, arena, state, constants, consts=()):
    stub = object.__new__(DeepSeekV41Gaudi)
    stub._spans = list(spans)
    stub.arena = arena
    stub.state = state
    stub._constants = set(constants)
    stub.consts = {f"c{i}": address for i, address in enumerate(consts)}
    stub.calls = []
    stub.device = SimpleNamespace(
        memset32=lambda address, value, words: stub.calls.append((address, value, words))
    )
    return stub


def test_the_poison_writes_the_scratch_and_nothing_else():
    """The arena and the state are excluded (they hold every request's history), a constant is excluded (it is
    never rewritten, so a poison would corrupt the model instead of testing it), and everything else is
    written -- the residual stream, the attention partials, the table image, the head's logits."""
    stub = _model(
        spans=[
            (0x1000, 0x2000),  # the arena
            (0x2000, 0x3000),  # the pending state
            (0x3000, 0x4000),  # a `const()` constant
            (0x3100, 0x3200),  # a `self.consts` constant (a rope table)
            (0x4000, 0x5000),  # scratch
            (0x5000, 0x5C00),  # scratch
        ],
        arena=0x1000,
        state=0x2000,
        constants={0x3000},
        consts=(0x3100,),
    )
    written = DeepSeekV41Gaudi.scratch_poison(stub, 0x5A)
    assert stub.calls == [(0x4000, 0x5A, 0x400), (0x5000, 0x5A, 0x300)], stub.calls
    assert written == 0x400 * 4 + 0x300 * 4


def test_a_self_consts_buffer_is_never_poisoned():
    """`self.consts` holds the rope tables, `one`, `ix_none` -- uploaded once at attach and read every step.
    The first version of this instrument poisoned them, and the result was 16 identical continuations that
    matched none of the unpoisoned run's: a diagnostic whose control arm is "the model is broken" measures
    nothing."""
    stub = _model(
        spans=[(0x1000, 0x1100), (0x2000, 0x2100)],
        arena=None,
        state=None,
        constants=set(),
        consts=(0x1000,),
    )
    assert DeepSeekV41Gaudi.scratch_poison(stub, 0x5A) == 0x100
    assert stub.calls == [(0x2000, 0x5A, 0x40)], stub.calls


def test_the_poison_survives_a_model_with_no_arena_or_state():
    """A model with no cache attached has no `arena`/`state`; the exclusion set must not become `{None}`."""
    stub = _model(spans=[(0x1000, 0x2000)], arena=None, state=None, constants=set())
    assert DeepSeekV41Gaudi.scratch_poison(stub, 0x11) == 0x1000
    assert stub.calls == [(0x1000, 0x11, 0x400)]


def test_the_bisection_limits_the_write_to_the_first_n_allocations():
    """`<pattern>:<n>` poisons only the first n spans, so a bisection costs log2(n) runs rather than one run a
    buffer. The spans are made in a fixed order, so "the first half" is a stable region."""
    stub = _model(
        spans=[(0x1000, 0x1100), (0x2000, 0x2100), (0x3000, 0x3100)],
        arena=None,
        state=None,
        constants=set(),
    )
    assert DeepSeekV41Gaudi.scratch_poison(stub, 0x5A, 2) == 0x200
    assert stub.calls == [(0x1000, 0x5A, 0x40), (0x2000, 0x5A, 0x40)], stub.calls


def test_the_wrapper_poisons_once_per_new_request_and_never_per_step():
    """Once per request, not once per step: the buffers are gigabytes, and the question is whether a
    request's first touch of a bucket column reads the PREVIOUS request's bytes."""
    from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner as Runner

    poisoned: list[int] = []
    stub = object.__new__(Runner)
    stub.rank = 0
    stub.model = SimpleNamespace(
        scratch_poison=lambda pattern, spans=None: poisoned.append((pattern, spans)) or 1 << 30
    )
    inner = lambda plan, *a, **k: plan  # noqa: E731

    wrapped = Runner._poisoning(stub, inner, 0x5A)
    plan = SimpleNamespace(sequence_ids=[7])
    assert wrapped(plan) is plan
    assert poisoned == [(0x5A, None)], "the first step of a request must poison"
    wrapped(plan)
    assert poisoned == [(0x5A, None)], "a later step of the same request must not"
    wrapped(SimpleNamespace(sequence_ids=[8]))
    assert poisoned == [(0x5A, None), (0x5A, None)], "a new request must poison again"


def test_ix_visc_is_a_constant_and_the_poison_must_skip_it():
    """The one attach-time upload out of 24 that was NOT in `_constants`: `ix_visc` is written by a bare `h2d`
    (`model.py:3601`), not by `const()`, so the scratch poison overwrote it. Its packed-entry count then reads
    as 1.5e9 and the prefilter's second pass runs past its buffer -- a false positive of the same kind as the
    rope tables. It is inert below 32768 visible keys, i.e. invisible in the 4096-token arms, which is why it
    survived. Two storages share the name: the host table the fill writes every step (correct) and this device
    buffer, so an audit for "who writes ix_visc" finds the fill and stops."""
    stub = _model(
        spans=[(0x1000, 0x1100), (0x2000, 0x2100)],
        arena=None,
        state=None,
        constants={0x1000},  # ix_visc, added by the fix
    )
    assert DeepSeekV41Gaudi.scratch_poison(stub, 0x5A5A5A5A) == 0x100
    assert stub.calls == [(0x2000, 0x5A5A5A5A, 0x40)], stub.calls
