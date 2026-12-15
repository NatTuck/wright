"""The native step program (``resin._resin.GaudiProgram``, the ``gaudi`` feature): a model step's stream calls,
built once and recorded per step without a card. ``calls`` records the same walk that ``run`` makes on a card."""

from __future__ import annotations

import pytest

import resin._resin as native

pytestmark = pytest.mark.skipif(
    not hasattr(native, "GaudiProgram"), reason="resin built without the gaudi feature"
)

# registers of the example step: 0 the number of index launches, 1 sparse (0 or 1), 2 the token count
INDEX, SPARSE, TOKENS = 0, 1, 2


def example():
    p = native.GaudiProgram(3)
    assert p.section("layers") == 0
    # the token count decides an address: base + registers[TOKENS] * 4096
    p.launch(7, [0, 1], [0x1000, 0x2000], dynamic=[(1, (0x9000, TOKENS, 4096))])
    p.allreduce(0x1000, (0, TOKENS, 1024), bf16=True)
    p.take(INDEX)
    for recipe in (10, 11, 12):
        p.launch(recipe, [], [])
    p.end()
    p.select([(SPARSE, 2)], [0, 1])
    assert p.arm() == 0
    p.launch(20, [], [])
    assert p.arm() == 1
    p.launch(21, [], [])
    p.end()
    assert p.section("harvest") == 1
    p.download(0x7000, 0x3000, (0, TOKENS, 4))
    p.record(5)
    p.finish()
    return p


def test_a_step_makes_the_calls_its_registers_choose():
    p = example()
    assert p.registers == 3
    assert p.sections == ["layers", "harvest"]
    calls = p.calls([2, 1, 3], ["layers", 1])
    assert calls == [
        ("launch", [7, 0, 0x1000, 1, 0x2000, 1, 0x9000 + 3 * 4096]),
        ("allreduce", [0x1000, 3 * 1024, 1]),
        # NO WAIT follows a collective: the gate that used to be recorded here is gone (step.rs, and the
        # `ccl_kernel` 0.0 measurement that removed it)
        ("launch", [10]),
        ("launch", [11]),
        ("launch", [21]),
        ("download", [0x7000, 0x3000, 12]),
        ("record", [5]),
    ]
    # The contract, stated as the property: no call sits between a collective and the next launch. This
    # holds the Python-visible recording to the Rust Recorder test
    # (step.rs: no_call_sits_between_a_collective_and_the_next_launch).
    assert any(k in COLLECTIVES for k, _ in calls), (
        "this fixture must exercise a collective, or the property tests nothing"
    )
    assert_no_call_between_a_collective_and_the_next_launch(calls)
    assert [c[1][0] for c in p.calls([0, 0, 1], [0]) if c[0] == "launch"] == [7, 20]


COLLECTIVES = {"allreduce", "allgather", "reduce_scatter", "broadcast"}


def assert_no_call_between_a_collective_and_the_next_launch(calls) -> None:
    """The gate was recorded right after every collective -- a bounded wait per collective -- and it cost 13.6 ms
    of a 19.9 ms bs1 decode step (81 x ~168 us, `ccl_kernel` 0.0 at every gate: the host arriving after the device
    was already done). Upstream's shape, which this pins: a collective is followed by the next collective, the next
    launch, or the end of the step -- never by a wait. The INVERTED form of the test that held every collective to
    its gate; it fails on the gated code."""
    for i, (kind, _) in enumerate(calls):
        if kind not in COLLECTIVES:
            continue
        following = calls[i + 1][0] if i + 1 < len(calls) else None
        # a device-to-device copy after a collective is not a WAIT: the CP4 round's packed global-MoE gather
        # unpacks its payload (`copy_multi`) between the all-gather and the routed launch, on the same stream
        assert following is None or following in COLLECTIVES or following in ("launch", "copy_multi", "copy"), (
            f"a call was recorded between the collective at {i} ({kind}) and the next launch: "
            f"{calls[i + 1 : i + 2]}"
        )


def test_the_two_new_collectives_obey_the_same_take_rule():
    """`reduce_scatter` and `broadcast` are collectives like the first two: a rank may not skip one, so
    neither may appear inside a take (whose length a fill decides). RED on the base commit, where neither
    method exists at all."""
    for call in ("reduce_scatter", "broadcast"):
        q = native.GaudiProgram(1)
        q.section("step")
        q.take(0)
        with pytest.raises(ValueError, match="collective inside a take"):
            getattr(q, call)(1, 2, 3)
    # and neither is waited for on the stream: the step's end event is the wait
    p2 = native.GaudiProgram(1)
    p2.section("round")
    p2.reduce_scatter(1, 2, 3, True)
    p2.broadcast(4, 4, 5, False, 3)
    p2.finish()
    calls = p2.calls([0], ["round"])
    assert calls == [
        ("reduce_scatter", [1, 2, 3, 1]),
        ("broadcast", [4, 4, 5, 0, 3]),
    ]
    assert_no_call_between_a_collective_and_the_next_launch(calls)


def test_collectives_are_refused_where_ranks_could_disagree():
    p = example()
    assert not p.collective_free("layers")
    assert p.collective_free("harvest")
    q = native.GaudiProgram(1)
    q.section("step")
    q.take(0)
    with pytest.raises(ValueError, match="collective inside a take"):
        q.allgather(1, 2, 3)


def test_a_failed_step_says_how_many_calls_were_made():
    p = example()
    with pytest.raises(RuntimeError, match="takes 4 ops of 3") as raised:
        p.calls([4, 0, 1], ["layers"])
    # the first launch and the all-reduce were made before the take failed (an attribute the binding adds)
    assert getattr(raised.value, "issued") == 2
    with pytest.raises(RuntimeError, match="not below 2"):
        p.calls([0, 2, 1], ["layers"])
    with pytest.raises(RuntimeError, match="2 registers for a program of 3"):
        p.calls([0, 0], ["layers"])
    with pytest.raises(KeyError):
        p.calls([0, 0, 0], ["missing"])
    with pytest.raises(ValueError, match="section 2 of 2"):
        p.calls([0, 0, 0], [2])


def test_the_builder_checks_each_op_and_a_finished_program_is_fixed():
    p = native.GaudiProgram(1)
    with pytest.raises(ValueError, match="before the first section"):
        p.record(0)
    p.section("step")
    with pytest.raises(ValueError, match="register 1 of 1"):
        p.copy(1, 2, (0, 1, 1))
    with pytest.raises(ValueError, match="2 slots and 1 addresses"):
        p.launch(1, [0, 1], [5])
    with pytest.raises(ValueError, match="unequal lists"):
        p.copy_multi([1, 2], [3], [4, 5])
    with pytest.raises(ValueError, match="not finished"):
        p.calls([0], [0])
    p.take(0)
    with pytest.raises(ValueError, match="not ended"):
        p.finish()
    p.end()  # a failed finish leaves the builder as it was
    p.finish()
    with pytest.raises(ValueError, match="is finished"):
        p.record(0)


def test_several_programs_run_as_one_step():
    a = example()
    b = native.GaudiProgram(0)
    b.section("draft")
    b.copy_multi([1, 2], [8, 16], [3, 4])
    b.upload(0x10, 0x20, 64)
    b.upload_ring(0x30, 0x40, 8)
    b.memset(0x50, 7, 32)
    b.finish()
    calls = native.GaudiProgram.sequence_calls(
        [(b, "draft"), (a, "harvest")], [0, 0, 1]
    )
    assert calls == [
        ("copy_multi", [2, 1, 2, 8, 16, 3, 4]),
        ("upload", [0x10, 0x20, 64]),
        ("upload_ring", [0x30, 0x40, 8]),
        ("memset", [0x50, 7, 32]),
        ("download", [0x7000, 0x3000, 4]),
        ("record", [5]),
    ]


def test_the_glue_needs_the_loaded_runtime():
    with pytest.raises(ValueError, match="is not loaded"):
        native.GaudiGlue("/nonexistent/libresin_gaudi_rt.so")


# ---------------------------------------------------------------- RESIN_DS41_CP4_DEBUG's prefill capture
def test_the_prefill_per_layer_capture_adds_no_call_when_its_flag_is_unset():
    """The ordinary prefill's per-layer capture (``RESIN_DS41_CP4_DEBUG``): the unset path must add NO node to
    the step program -- the capture's buffers do not exist and ``_pf_capture`` calls nothing -- and the set path
    adds exactly the two copies a layer, at the step's last column. The residual is a two-buffer ping-pong, so
    without this capture a post-step dump prints the last layer forty times."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41.model import DeepSeekV41Gaudi

    H, T, layer = 8, 4, 2  # the arithmetic is the model's; the numbers are a stand-in
    model = SimpleNamespace(_pfcap=None, d=SimpleNamespace(hidden=H))
    ops = {"x_attn": 0x20000, "x_ffn": 0x30000}

    off = native.GaudiProgram(1)
    off.section("layer 0")
    DeepSeekV41Gaudi._pf_capture(model, off, ops, T, 0)
    off.finish()
    # the same program as a build without the flag: one section, no calls at all
    assert off.sections == ["layer 0"]
    assert off.calls([0], ["layer 0"]) == []

    model._pfcap = [0x100000, 0x200000]
    on = native.GaudiProgram(1)
    on.section(f"layer {layer}")
    DeepSeekV41Gaudi._pf_capture(model, on, ops, T, layer)
    on.finish()
    column = 4 * H  # one column: four streams of H f32
    last = column * 4 * (T - 1)
    # the dst stride is the copy's own size (`4 * column` bytes), not `column`: a `column`-byte stride put
    # every layer's copy over the next three slots and ran the last layers PAST the end of the buffer
    # the two residuals, then the two PARTIALS at the same column (H f32 = 4H bytes each), so a layer's gap
    # can be attributed to its attention or its MoE -- the ordinary arm's `dump.L{n}` block prints one
    # ping-pong buffer forty times and is not a per-layer reference
    assert on.calls([0], [f"layer {layer}"]) == [
        ("copy", [0x100000 + 4 * column * layer, 0x30000 + last, 4 * column]),
        ("copy", [0x200000 + 4 * column * layer, 0x20000 + last, 4 * column]),
    ]


def test_the_per_layer_capture_slots_tile_its_buffer():
    """Every layer's copy must land in its own slot and the last must fit the buffer ``_step_program``
    allocates (``pfcap_bytes``). This is the RED-on-the-old-code check: with a `column`-byte stride each copy
    of `4 * column` bytes covered four slots, and layer 39 of 40 wrote 61,440 bytes past the end of the
    buffer -- into `_pfemb`, the embed's own map, whose first 60 rows of 256 f32 that is exactly."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41.model import DeepSeekV41Gaudi, pfcap_bytes

    H, T, n = 8, 4, 40
    column = 4 * H
    base = 0x100000
    size = pfcap_bytes(H, n)
    assert size == 4 * column * n, "one `4 * column` slot a layer"
    model = SimpleNamespace(_pfcap=[base, 0x400000], d=SimpleNamespace(hidden=H))
    prev = None
    for layer in range(n):
        prog = native.GaudiProgram(1)
        prog.section(f"layer {layer}")
        DeepSeekV41Gaudi._pf_capture(model, prog, {"x_attn": 0, "x_ffn": 0}, T, layer)
        prog.finish()
        (_, (dst, _, count)), _ = prog.calls([0], [f"layer {layer}"])
        assert count == 4 * column, f"layer {layer}: the copy is one column"
        assert dst + count <= base + size, f"layer {layer} writes past the capture buffer"
        if prev is not None:
            assert dst == prev + count, f"layer {layer}'s slot overlaps layer {layer - 1}'s"
        prev = dst
    assert prev + 4 * column == base + size, "the slots tile the whole buffer"
