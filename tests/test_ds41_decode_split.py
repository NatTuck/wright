"""A host-Engram decode continuation submits the step's head before it waits for the feeding step's samples.

WHY. The plain decode step at bs1 is ~14.0 ms (B4 launch log, 6,496 steps): the host issues the 104 launches
in 6.2 ms, then 7.7 ms pass between the last launch and the next step's first. B1's TIMINGS split that 7.7:
`output_wait` 5.1 ms (the device draining a step it is ~80 % busy on -- the wait is a 0.2 s tight spin, so it
has no sleep granularity) and `fill` 0.9 ms, during which the device has NOTHING queued. The fill is the
position tables plus the token tables, and only the token tables (`tok`, the gathered `eg.{layer}` rows) need
the feeding step's sampled token -- which is what the wait is for. So the step is split at the model's first
Engram layer: the position-only tables and the layers before it (the embed among them: it reads `tok`, which
the device copies itself) go on the stream, THEN the host waits, and the token tables are written and uploaded
(`upload_eg`, a `synMemCopyAsync` on the context's one stream, ahead of the first launch that reads them).

WHAT THIS PINS, as source order, because reaching the order needs cards: the split exists only on the
host-Engram continuation; the split point is a model constant (every rank walks the same two programs, so the
collectives agree); the head is submitted before the harvest and the tail after; the samples the tail hashes
come from the staging buffer, never from the plan's stale bound token. RED on the base commit: there was no
split (one `decode_pass` after the harvest).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "crates" / "resin-py" / "src" / "gaudi_ds41.rs"
NATIVE = ROOT / "models" / "gaudi" / "resin_models_gaudi" / "deepseek_v41" / "native.py"
MODEL = ROOT / "models" / "gaudi" / "resin_models_gaudi" / "deepseek_v41" / "model.py"


def _fn(source: str, header: str) -> str:
    start = source.index(header)
    return source[start : source.index("\n    }\n", start)]


def test_the_continuation_submits_the_head_before_the_harvest_and_the_tail_after():
    body = _fn(
        RUST.read_text(),
        "    fn enqueue_call(",
    )
    split = body.index("if let Some(positions) = native_feedback.as_ref().filter(|_| host_continuation)")
    # a host-Engram model with zero Engram layers does not split (split=None runs the whole pass in `tail`)
    assert "let first_eg = (this.first_engram > 0).then_some(this.first_engram);" in body
    head = body.index("this.decode_head(py, p, positions, None, first_eg)?", split)
    harvest = body.index("this.harvest(py, 0)?", head)
    staged = body.index("this.staged(stage, rows)", harvest)
    tail = body.index("head.tail(&mut this, py, p, Some(&sampled), &steps)", staged)
    assert split < head < harvest < staged < tail, (
        "the host-Engram continuation must: submit the head, THEN harvest (wait the feeding step's samples), "
        "THEN read the staged samples, THEN submit the tail with them"
    )
    # the Engram rows hash the feeding step's REAL samples, never the plan's one-position-stale bound token
    assert "Some(&sampled)" in body[tail : tail + 70], "the tail's tokens are the staged samples"
    # no other path harvests after its first submit
    other = body.index("if !host_continuation {")
    other_harvest = body.index("this.harvest(py, usize::from(native_feedback.is_some()))?", other)
    other_head = body.index("this.decode_head(py, p, &positions, tokens.as_deref(), None)", other_harvest)
    assert other_harvest < other_head, "an unsplit step harvests before it submits, as it always did"


def test_the_split_point_is_a_model_constant_and_the_tail_carries_the_sampler():
    head = _fn(RUST.read_text(), "    fn decode_head(")
    assert "self.sections(0, first_eg, None, false)" in head, "the head is embed + layers before the first Engram layer"
    assert "IO_UPLOAD_PRE" in head and "decode_head" in head
    # 079a4ec's fix, pinned: the head copies the device's sampled token into `tok` BEFORE the embed, or a
    # host-token step embeds the PREVIOUS step's token (`tok` is in `_Tables.late` / `upload_eg`).
    tokbytes = head.index("self.registers[R_TOKBYTES] = (4 * n) as u64;")
    pre = head.index("self.io(head.shape, IO_UPLOAD_PRE)?")
    tokens = head.index("self.io(head.shape, IO_TOKENS)?")
    embed = head.index("head.sections")
    assert tokbytes < pre < tokens < embed, (
        "the split head must set R_TOKBYTES = 4*n and push IO_TOKENS between IO_UPLOAD_PRE and the embed"
    )
    tail = RUST.read_text()
    tail = tail[tail.index("    fn tail(") :]
    tail = tail[: tail.index("\n    }\n")]
    assert "fill_tokens_into" in tail and "IO_UPLOAD_EG" in tail
    assert "this.sections(first_eg, this.n_layers, Some(None), false)" in tail
    # the construction reads the split point from the model, not from a step's counts
    assert 'first_engram: item(&model, "engram_first")?' in RUST.read_text()
    model = NATIVE.read_text()
    assert '"engram_first": min(m.engram_layers) if m.engram == "host" and m.engram_layers else 0' in model


def test_the_image_uploads_split_at_the_token_tables():
    """`upload_pre` is the host-written image less the token tables; `upload_eg` is exactly those, and records
    host copy `R_IMAGE`'s event so the copy is not reused before its last upload lands."""
    tables = MODEL.read_text()
    assert "self.host_written_pre = subtract(self.host_written, self.late)" in tables
    assert 'late = ["tok"] + [' in tables and 'f"eg.{layer}"' in tables
    native = NATIVE.read_text()
    pre = native.index('io.section("upload_pre")')
    eg = native.index('io.section("upload_eg")')
    out = native.index('io.section("tokens")')
    assert pre < eg < out
    assert "m.tables[s].host_written_pre" in native[pre:eg]
    assert "m.tables[s].late" in native[eg:out]
    assert "io.record(host_events + k)" in native[eg:out], "the late upload records the image event"
    # the device clears stay after the LAST upload of the image (a clear between the two uploads could be
    # overwritten by the second)
    assert "_device_zero(io, E, m, s)" not in native[pre:eg]


def test_subtract_cuts_disjoint_ranges():
    source = MODEL.read_text()
    start = source.index("def subtract(")
    namespace: dict = {}
    exec(source[start : source.index("\n\n\nclass _Tables")], namespace)  # noqa: S102 - the pure helper alone
    subtract = namespace["subtract"]
    assert subtract([(0, 100), (200, 300)], [(50, 60)]) == [(0, 50), (60, 100), (200, 300)]
    assert subtract([(0, 100)], [(0, 100)]) == []
    assert subtract([(0, 100)], [(90, 200), (0, 10)]) == [(10, 90)]
    assert subtract([(0, 100)], [(100, 200)]) == [(0, 100)]
