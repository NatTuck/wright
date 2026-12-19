"""DeepSeek-V4.1's native step executor (``resin._resin.Ds41Executor``), built at startup.

The model's step programs (``DeepSeekV41Gaudi._step_program``: the embedding, each layer, the DSpark injection and
the head) stay as they are. Here each step shape also gets an I/O program whose sections the executor runs around
them, with the executor's registers (``Ds41Executor.R_*``):

- ``upload``: the host copy ``R_IMAGE`` of the table image (``R_BYTES`` bytes) to the device's tables, then that
  copy's event (the copy is free again when it is done);
- ``tokens``: a continuation's tokens (``R_TOKBYTES`` bytes) from the previous step's samples;
- ``sample`` (decode shapes): the sampler's table (ring upload) and the sampler over every column;
  ``sample_last``: over one column (a prefill chunk's last; with ranks, the one all-gathered column);
- ``out``: the sampler's outputs to staging set ``R_STAGE``, then its event.

The executor owns its pinned host copies of the table image, its staging sets and the sampler table; the
device's table buffer, sampler buffers and event slots are the model's.
"""

from __future__ import annotations

import os
import os as _os

import numpy as np

from resin_models_gaudi.deepseek_v41 import cp4 as C4
from resin_models_gaudi.deepseek_v41.cache import WINDOW_GROUP
from resin_models_gaudi.deepseek_v41.model import (
    _SAMPLE_LAST,
    _SAMPLE_TABLE,
    _SAMPLED,
    _SAMPLED_BYTES,
    DECODE_BUCKETS,
    DSPARK_ROWS,
    HEAD_COLS,
    PREFILL_BUCKETS,
    TMAX,
    Shape,
    _IxMergeOp,
    bucket,
)
from resin_models_gaudi.synapse import runtime

SCORE_COLUMNS = 64  # prompt positions whose logits come back to the host at a time


def _device_zero(io, E, m, s) -> None:
    """Clear, on the device, the host copy's byte ranges the fill does not write whole (``tables.zero`` of
    shape ``s``): one ``memset`` each, in the io program's upload section, after the upload so the upload
    cannot overwrite them and before the step's sections read them. ``fill`` skips its own zeroing then
    (``RESIN_DS41_HOST_ZERO=1`` restores it).

    The host pass this replaces was 40-49 ms of every prefill chunk, with the device idle (FILL_PROF `prep`).
    """
    for a, b in m.tables[s].zero:
        if b > a:
            io.memset((m.table + a, E.R_BYTES, 0), 0, (b - a) // 4)


def _upload_sections(io, E, m, s, host: int, stride: int, host_events: int) -> None:
    """The io program's three upload sections of shape ``s``: ``upload`` (the whole host-written image),
    ``upload_pre`` and ``upload_eg`` (the same bytes split at the token tables, for a host-Engram decode
    continuation: ``DeepSeekV41Gaudi._step_program``'s ``decode_head``/``tail``). ``host`` is the pinned copy's
    address and ``stride`` the copy's pitch (``R_IMAGE`` selects the copy). Built as one function so a host
    test builds exactly what the executor builds (``tests/test_ds41_io_program.py``): a bare ``end()`` in a
    section with no open select took a four-card boot down at attach (be8faf9) while every source-order gate
    stayed green."""
    io.section("upload")
    # ONE COPY PER HOST-WRITTEN RANGE. The image is one contiguous pinned host copy, and copying all of it
    # every step shipped the device-written tables too (see `_Tables.host_written` in `model.py`, which
    # names each excluded family and the writer that owns it). MEASURED on the checkpoint-free fixture's
    # geometry at decode T=1, and arithmetically at the shipped capacity (kmax 516,096, pages 4,032):
    # 1,692,672 B of image, 114,432 B written by the host -- 6.8 %, a 14.8x cut. The device trace put the
    # whole image at ~2.02 ms of PDMA H2D per step (4,349 intervals, ~470 B each), ~10 % of a 19.9 ms
    # decode step.
    for _lo, _hi in m.tables[s].host_written:
        io.upload(m.table + _lo, (host + _lo, E.R_IMAGE, stride), _hi - _lo)
    # The fill no longer zeroes the host copy: the byte ranges it does not write whole are cleared here,
    # on the device, after the upload (so the upload cannot overwrite them) and before the step's sections.
    # A host zeroing pass was 40-49 ms of every prefill chunk, with the device idle (FILL_PROF `prep`).
    _device_zero(io, E, m, s)
    _image_event(io, E, host_events)
    # A DECODE CONTINUATION WITH THE HOST ENGRAM splits its upload at the step's tokens: the
    # position-only tables go up (`upload_pre`) and the step's head runs before the host has the
    # feeding step's samples; then the token tables (`tok`, the gathered `eg.{layer}` rows:
    # `_Tables.late`) go up (`upload_eg`), on the same stream and so ordered before the first layer
    # that reads them. The SECOND records host copy `R_IMAGE`'s event (it is the last upload of the
    # image), so reusing the copy waits for it. A section with no select has no `end()`.
    io.section("upload_pre")
    for _lo, _hi in m.tables[s].host_written_pre:
        io.upload(m.table + _lo, (host + _lo, E.R_IMAGE, stride), _hi - _lo)
    io.section("upload_eg")
    for _lo, _hi in m.tables[s].late:
        io.upload(m.table + _lo, (host + _lo, E.R_IMAGE, stride), _hi - _lo)
    # the device clears (`_device_zero`) come after the LAST upload of the image, as in `upload`
    _device_zero(io, E, m, s)
    _image_event(io, E, host_events)


def _image_event(io, E, host_events: int) -> None:
    """Host copy ``R_IMAGE``'s event, recorded on the arm of whichever copy the upload used: ``take_image``
    waits for it before the copy is written again."""
    io.select([(E.R_IMAGE, 2)], [0, 1])
    for k in range(2):
        io.arm()
        io.record(host_events + k)
    io.end()


def _round(nbytes: int, unit: int = 4096) -> int:
    return -(-nbytes // unit) * unit


def build_executor(runner):
    """The native executor of ``runner`` (a ``DeepSeekV41GaudiRunner`` with its cache attached): it runs every
    step."""
    from resin._resin import Ds41Executor, GaudiProgram

    m = runner.model
    E, dev = Ds41Executor, m.device
    stride = _round(max(tb.nbytes for tb in m.tables.values()))
    host = dev.host_buffer(2 * stride, np.uint8)
    sstride = _round(_SAMPLED_BYTES, 256)
    staging = dev.host_buffer(2 * sstride, np.uint8)
    sample = dev.host_buffer(_SAMPLE_TABLE, np.uint8)
    host_events, stage_events = m._host_event, m._stage_event
    # DSpark: each draft step's program and bucket, the pinned buffer its drafts come back to, and its event
    draft, draft_shapes = None, {}
    if m.stages and runner.speculative_tokens:
        for rows in range(1, DSPARK_ROWS + 1):
            ds = Shape(bucket(rows * m.block, False), False)
            draft_shapes[ds.T] = m._draft_natives.get(ds) or m._draft_native(
                ds, m._draft_program(ds)
            )
        drafts = dev.host_buffer(_round(4 * m.block * DSPARK_ROWS, 256), np.uint8)
        draft = {
            "programs": draft_shapes,
            "host": drafts,
            "event": dev.event_slots(1),
            "block": m.block,
            "noise": m.cfg.dspark_noise_token_id,
            "stages": m.stages,
        }
    # prompt logprobs: SCORE_COLUMNS scored columns' logits of every rank at a time
    V = m.d.vocab
    sc_stride = _round(4 * SCORE_COLUMNS * V)
    scores = dev.host_buffer(m.nranks * sc_stride, np.uint8)
    scoring = {"host": scores, "stride": sc_stride, "columns": SCORE_COLUMNS, "vocab": V,
               "ranks": m.nranks, "event": dev.event_slots(1)}  # fmt: skip
    shapes = {}
    # ``RESIN_DS41_SECTION_DEBUG``: the ffn graph's ``X_out`` slot per prefill bucket, which is what the executor's
    # per-section residual read looks for (``x_ffn`` is ``X_out``). A ``Program`` holds addresses and no names, so
    # the slot has to come from here; the buckets must agree on it or the read would silently name the wrong tensor.
    ffn_slots = {}
    for s in m.shapes:
        prog = m._program(s)
        step = m._step_program(s, prog)
        io = GaudiProgram(E.REGISTERS)
        _upload_sections(io, E, m, s, host.ctypes.data, stride, host_events)
        io.section("tokens")
        io.copy(
            m.table + m.tables[s].off["tok"], m.sampled["tok_out"], (0, E.R_TOKBYTES, 1)
        )
        if not s.prefill:
            io.section("sample")
            _sampler(io, m, sample, s, s.T)
        io.section("sample_last")
        # a prefill chunk's sampler reads the compact (V_r, HEAD_COLS, ranks) buffer and its first column,
        # where the selected head (or the prompt-logprob head's last-column gather) put the sampled column
        compact = Shape(HEAD_COLS, False)
        _sampler(io, m, sample, compact if s.prefill else s, 1)
        if s.prefill:
            io.section("sample_at")  # the same compact buffer's first column
            _sampler(io, m, sample, compact, 1)
            io.section("gather_scores")
            # prompt logprobs: gather one run of at most SCORE_COLUMNS columns from the full per-rank head
            # scratch into the compact rank-major buffer the download reads
            if m.nranks > 1:
                io.allgather(
                    (m.logits, E.R_SCORE_COL, 4 * V),
                    m.logits_all,
                    (0, E.R_SCORE_ELEMS, 1),
                )
            else:
                io.copy(
                    m.logits_all,
                    (m.logits, E.R_SCORE_COL, 4 * V),
                    (0, E.R_SCORE_BYTES, 1),
                )
            io.section("scores")
            for r in range(m.nranks):
                io.download(
                    scores.ctypes.data + r * sc_stride,
                    (m.logits_all, E.R_SCORE_BYTES, r),
                    (0, E.R_SCORE_BYTES, 1),
                )
            io.record(scoring["event"])
        io.section("out")
        io.download(
            (staging.ctypes.data, E.R_STAGE, sstride), m.sampled_buf, _SAMPLED_BYTES
        )
        io.select([(E.R_STAGE, 2)], [0, 1])
        for k in range(2):
            io.arm()
            io.record(stage_events + k)
        io.end()
        if not s.prefill and s.T in draft_shapes:
            io.section("draft_out")  # the drafts (block, rows) of a draft step of this shape
            io.download(drafts.ctypes.data, m.io["dsp_out"], (0, E.R_TOKBYTES, 1))
            io.record(draft["event"])
        io.finish()
        shapes[s.T, s.prefill] = {"step": step, "io": io}
        if s.prefill:
            ffn_slots[s.T] = (m.r["ffn", s].handle, [ops["x_ffn"] for ops in prog.layers])
    debug_x_ffn = None
    if os.environ.get("RESIN_DS41_SECTION_DEBUG"):
        # every prefill bucket is its own ffn recipe (its own handle), but the residual column is the same pair of
        # device buffers in all of them, so the per-layer addresses must agree across buckets
        recipes = sorted({handle for handle, _ in ffn_slots.values()})
        addrs = {t: tuple(a) for t, (_, a) in ffn_slots.items()}
        if len(set(addrs.values())) != 1:
            raise RuntimeError(
                "RESIN_DS41_SECTION_DEBUG: the prefill buckets' x_ffn addresses differ "
                f"({ {t: [hex(x) for x in a] for t, a in addrs.items()} })"
            )
        addresses = list(next(iter(addrs.values())))
        # name the absolute column explicitly so runs are comparable (RESIN_DS41_SECTION_DEBUG_COL); the retired
        # replay harness demonstrated how implicit column zero could denote different absolute tokens
        column = int(os.environ.get("RESIN_DS41_SECTION_DEBUG_COL", "0"))
        # the carried inputs, read at the same section: X (column-contiguous, 4 streams), both pbufs
        # (column-contiguous) and both cbufs (whose 24 lanes are PLANES of the SHAPE's T, so the plane stride
        # is passed per run - for example 2048 or 512 for ordinary full-layer buckets)
        tshape = int(os.environ.get("RESIN_DS41_SECTION_DEBUG_T", "2048"))
        H = m.d.hidden
        parts = [
            ("X0", m.x[0], 0, 4 * H),
            ("p0", m.pbuf[0], 0, H),
            ("p1", m.pbuf[1], 0, H),
            ("c0", m.cbuf[0], 4 * tshape, 24),
            ("c1", m.cbuf[1], 4 * tshape, 24),
        ]
        debug_x_ffn = (recipes, addresses, 16 * H, column, parts)
        print(
            f"[sections] reading x_ffn of ffn recipes {recipes} per layer "
            f"({len(addresses)} layers, {sorted({hex(a) for a in addresses})}, {16 * m.d.hidden} bytes)"
        )
    g = runner.geometry
    layout = runner.cache_layout
    per = g.slab_rows // g.window_block_rows
    assert layout.groups[WINDOW_GROUP].blocks_per_slab == per
    return Ds41Executor(
        media=m.media,
        glue=dev.glue,
        fill=m._native,
        context=runner._context,
        layout=layout,
        shapes=shapes,
        image=(m.table, host, stride, host_events),
        staging=(
            staging,
            sstride,
            stage_events,
            (
                _SAMPLED["tok_out"],
                _SAMPLED["lp_out"],
                _SAMPLED["top_idx"],
                _SAMPLED["top_lp"],
                _SAMPLED_BYTES,
            ),
        ),
        sample=(sample, _SAMPLE_LAST),
        geometry=(g.slab_rows, g.window_block_rows, g.history_block_rows, per),
        model={
            "vocab": runner.vocab_size,
            "layers": m.n_layers,
            "prefill_buckets": list(PREFILL_BUCKETS),
            "decode_buckets": list(DECODE_BUCKETS),
            "tmax": TMAX,
            "one_column": m.nranks > 1,
            "max_batch_size": runner.max_batch_size,
            "max_seq_len": runner.max_seq_len,
            "draft_tokens": runner.speculative_tokens,
            "dspark_rows": DSPARK_ROWS,
            "engram_n": m.cfg.engram_max_ngram_size - 1,
            # the first layer whose `eg` launch reads the gathered rows: a host-Engram decode continuation
            # submits the layers before it while the host reads the feeding step's samples
            "engram_first": min(m.engram_layers) if m.engram == "host" and m.engram_layers else 0,
            "engram_host": m.engram == "host",
            "spin_ns": int(runtime._SPIN_WAIT * 1e9),
        },
        draft=draft,
        scoring=scoring,
        debug_x_ffn=debug_x_ffn,
    )


CP4_UNBUILT = ""

# ------------------------------------------------------------------ the collectives' timing arm
# `RESIN_CP4_NO_CCL=1` issues NO collective in a CP4 round: `cp4_program`'s `collective()` still counts its
# ordinal (and still writes the trace line when `RESIN_DS41_CP4_TRACE` is set), so the round's section order and
# its op count are unchanged, and then returns before anything reaches the stream. What it measures is the
# round's wall with the collectives' cost removed and everything else -- the sections, the launches, the copies,
# the ordering -- identical, so the difference against the real arm is the collectives' own cost.
#
# IT IS A TIMING ARM AND NEVER A CORRECTNESS CONFIGURATION. The round's tokens are MEANINGLESS: the MoE's four
# gathers never happen, the KV seams never happen, and the head's logits are never gathered, so the sampler reads
# whatever the buffer last held. Do not measure correctness, acceptance, a published rate or a token stream with
# it on; `no_ccl()` announces itself on stderr at the first round for exactly that reason.
#
# Off by default, and `"0"` is off -- the tree's convention (`not in (None, "", "0")`), which `508e0a6` had to
# fix once already. Read once and cached, so the real path's whole cost is one function call and one bool read a
# collective (~50 ns of a 2.6 ms call).
_NO_CCL: bool | None = None
_NO_CCL_ANNOUNCED = False


def no_ccl() -> bool:
    """Whether this process runs the collectives' timing arm (`RESIN_CP4_NO_CCL=1`). Read once, then cached."""
    global _NO_CCL
    if _NO_CCL is None:
        _NO_CCL = os.environ.get("RESIN_CP4_NO_CCL", "") not in ("", "0")
    return _NO_CCL


def _announce_no_ccl(rank: int) -> None:
    """One line, once a process, naming the arm and saying the tokens are meaningless (see `no_ccl`)."""
    global _NO_CCL_ANNOUNCED
    if _NO_CCL_ANNOUNCED:
        return
    _NO_CCL_ANNOUNCED = True
    print(
        f"[cp4nocc] rank {rank}: RESIN_CP4_NO_CCL=1 -- THE COLLECTIVES' TIMING ARM. Every CP4 collective is a "
        "no-op, so this round's tokens are MEANINGLESS: do not measure correctness, acceptance or a published "
        "rate with it on. It exists to price the collectives against an otherwise identical round.",
        file=__import__("sys").stderr,
        flush=True,
    )


def _window_publish_ops(m, layer: int, entries):
    """``(src, bytes, dst)`` operands for a slice's ``win_publish`` copies.

    Split out of `cp4_program` so a one-card gate drives the exact descriptor construction production
    emits. Each entry is ``(src, reg, dst, nbytes)`` from `cp4.window_page_copies`: ``src`` is a byte
    offset in ``win_lin`` and ``dst`` a byte offset past this layer's row in the arena block held by
    register ``reg``.
    """
    layer_row = m.cp4.layer_rows[layer]
    return (
        [m.cp4.buf["win_lin"] + src for src, _reg, _dst, _nb in entries],
        [nb for _src, _reg, _dst, nb in entries],
        [
            C4.scaled(m.arena + layer_row * C4.KV_ROW_BYTES + dst, reg, C4.KV_ROW_BYTES)
            for _src, reg, dst, _nb in entries
        ],
    )


def _win_copy_address(m, layer: int, copy, row: int):
    """One row's ``src`` address of a window copy, as an int or a `Scaled` operand (register-relative).

    Three sources, three buffers: the linear staging (a later slice shifts the previous local slice's last
    page), the window gather's receive block (rank ``r > 0``'s slice 0 takes its predecessor's page), and the
    ARENA's per-layer window page (rank 0's slice 0 takes the previous round's 128 positions out of the ring
    the round publishes). The last one is register-relative: ``C4.R_WIN_PRIOR`` is ``win_prior_row +
    layer_rows[layer]`` (``cp4.round_registers``), and the row is inside the scaled base, so one operand
    serves a whole contiguous run of rows too.
    """
    if copy.base == "win_lin":
        return m.cp4.buf["win_lin"] + C4.KV_ROW_BYTES * row
    if copy.base == "win_src":
        # the predecessor's block of the window gather (SEAM_ROWS rows a rank), so its last page is the 128
        # positions before this rank's slice 0
        return (
            m.cp4.buf["win_src"]
            + (getattr(m, "rank", 0) - 1) * C4.SEAM_ROWS * C4.KV_ROW_BYTES
            + C4.KV_ROW_BYTES * row
        )
    if copy.base == "win_arena":
        page_row = m.cp4.win_page_row(layer) if hasattr(m.cp4, "win_page_row") else None
        if page_row is None:
            raise RuntimeError(
                "CP4 round: rank 0's slice 0 needs the previous round's 128 positions out of this layer's "
                "ARENA window page, and the round's window-ring publication is not bound yet (the open F5 "
                "item: `cp4.window_ring_store`/`cp4.publish_rows` are defined but never launched, and the "
                "page's first row comes from the Engine's block table). Reading the linear staging instead "
                "would hand the round's first 128 queries another layer's keys with `kmin` 0, so the round "
                "refuses by name: set `Cp4.win_prior_row` (the page's first arena row) for layer "
                f"{layer}, or serve this prompt with the ordinary path (a round at start_pos 0 needs no "
                "prior copy)."
            )
        layer_row = m.cp4.layer_rows[layer]
        return C4.scaled(
            m.arena + (layer_row + row) * C4.KV_ROW_BYTES, C4.R_WIN_PRIOR, C4.KV_ROW_BYTES
        )
    raise RuntimeError(f"CP4 window copy from an unknown base {copy.base!r}")


def _win_copy_sources(m, layer: int, copy) -> list:
    """The ``src`` addresses of a window copy's rows, as ints or `Scaled` operands (register-relative)."""
    return [_win_copy_address(m, layer, copy, r) for r in copy.src]


def _win_copy_source(m, layer: int, copy) -> int:
    """The base address a window copy's ``src`` row numbers index, by ``IndexCopy.base``.

    Three sources, three buffers: the linear staging (a later slice shifts the previous local slice's last
    page), the window gather's receive block (rank ``r > 0``'s slice 0 takes its predecessor's page), and the
    ARENA's per-layer window page (rank 0's slice 0 takes the previous round's 128 positions out of the ring
    the round publishes). The last one's first row is decided by the Engine's block table at run time, so it
    is not a host constant: ``Cp4.win_prior_row`` carries it once the ring publication is bound (the open F5
    item), and until then a prior copy refuses by name rather than reading the staging -- which handed the
    round's first 128 queries another layer's keys with ``kmin`` 0, so nothing masked them.
    """
    if copy.base == "win_lin":
        return m.cp4.buf["win_lin"]
    if copy.base == "win_src":
        # the predecessor's block of the window gather (SEAM_ROWS rows a rank), so its last page is the 128
        # positions before this rank's slice 0
        return (
            m.cp4.buf["win_src"]
            + (getattr(m, "rank", 0) - 1) * C4.SEAM_ROWS * C4.KV_ROW_BYTES
        )
    if copy.base == "win_arena":
        row = m.cp4.win_page_row(layer) if hasattr(m.cp4, "win_page_row") else None
        if row is None:
            raise RuntimeError(
                "CP4 round: rank 0's slice 0 needs the previous round's 128 positions out of this layer's "
                "ARENA window page, and the round's window-ring publication is not bound yet (the open F5 "
                "item: `cp4.window_ring_store`/`cp4.publish_rows` are defined but never launched, and the "
                "page's first row comes from the Engine's block table). Reading the linear staging instead "
                "would hand the round's first 128 queries another layer's keys with `kmin` 0, so the round "
                "refuses by name: set `Cp4.win_prior_row` (the page's first arena row) for layer "
                f"{layer}, or serve this prompt with the ordinary path (a round at start_pos 0 needs no "
                "prior copy)."
            )
        return m.arena + row * C4.KV_ROW_BYTES
    raise RuntimeError(f"CP4 window copy from an unknown base {copy.base!r}")


def cp4_program(runner, rnd, *, allow_partial: bool = False):
    """The CP4 round of ``rnd`` as one native program: the section order is ``cp4.round_sections``'s, and
    every collective in it is one the plan names.

    The round is fully static -- the collective shapes are ``tp`` and ``R`` whatever the real length, and the
    routed MoE's fixed-capacity pages are bucketed on the device (``rg_moe_cnt`` / ``rg_moe_pages`` /
    ``rg_moe_asg``), so no launch list varies with the routing and the program holds no tile registers.
    """
    from resin._resin import GaudiProgram

    m = runner.model
    if CP4_UNBUILT and not allow_partial:
        raise NotImplementedError(
            "the CP4 prefill cannot run yet: " + CP4_UNBUILT + " (unset the debug switch for the CP4 path)"
        )
    if no_ccl():
        _announce_no_ccl(m.rank)
    prog = m._cp4_program(rnd)
    # the round's own register file: its per-round values (cp4.R_*) are `Scaled` operands over it, written by
    # the runner before `cp4_pass`, so this program is built once per geometry/rank
    native = GaudiProgram(C4.CP4_REGISTERS)

    # How many kernels the round is: the device half of the round is ~1.08 s, and if that is ~50 us an op then
    # the round is launch-bound rather than compute-bound and no single kernel's efficiency is the story. Counted
    # here because this closure sees every launch the round issues, and reported with the host phases.
    _ops = [0]
    _recipes = set()
    # WHERE THE CALLS COME FROM, counted at the two sites that produce them. A `[stepop]` line gives a round's
    # TOTALS -- 2,144 launches and 3,360 `copy_multi` calls in wedge5 -- and a total cannot say whether 1,800 of
    # the launches are one loop (which would be ~750 ms of the round) or whether the copies are 84 single-copy
    # calls a layer or a few hundred batched ones. The section plan says ~14 launches a layer and the timer says
    # 53.6, and neither number can arbitrate itself. These two dicts turn the totals into a breakdown, printed on
    # the same line as `[cp4ops]` so the next CP4 boot carries it for free -- no separate boot, no card spent on
    # counting. Gated by the same env as `[cp4ops]`; the counters themselves cost one dict increment a call.
    _launch_by_kind: dict[str, int] = {}
    _copy_by_site: dict[str, int] = {}
    _section_kind = [""]

    def copy_multi(site, src, size, dst) -> None:
        _copy_by_site[site] = _copy_by_site.get(site, 0) + 1
        native.copy_multi(src, size, dst)

    def launch(op) -> None:
        _ops[0] += 1
        _recipes.add(op.recipe.handle)
        _launch_by_kind[_section_kind[0]] = _launch_by_kind.get(_section_kind[0], 0) + 1
        if isinstance(op, _IxMergeOp):
            copy_multi("ix_merge", op.copy[0].tolist(), op.copy[1].tolist(), op.copy[2].tolist())
        native.launch(
            op.recipe.handle,
            op.slots.tolist(),
            op.addresses.tolist(),
            [(slot, operand) for slot, operand in getattr(op, "dynamic", ())],
        )

    _trace = os.environ.get("RESIN_DS41_CP4_TRACE", "") not in ("", "0")
    _ordinal = [0]
    # the stream-ordered publication probe (see `DeepSeekV41GaudiRunner._cp4_probe`): `None` when off
    _probe = runner._cp4_probe() if hasattr(runner, "_cp4_probe") else None
    _probe_at = None if _probe is None else _probe.ctypes.data

    def probe(slot: int, src: int) -> None:
        """A 16-byte read of `src` at THIS point in the stream, into the probe buffer's slot."""
        native.download(_probe_at + 16 * slot, src, 16)

    def collective(name: str, args) -> None:
        kind, payload = name, args
        _ordinal[0] += 1
        if _trace:

            if kind == "allgather:window":
                _what = f"rows={payload.send_rows}"
            elif kind == "allgather:compressed":
                _what = f"rows={payload.rows_per_rank} ratio={payload.ratio}"
            elif kind.startswith("allgather:"):
                _what = f"count={payload[2]}"
            elif kind == "reduce_scatter:moe_out":
                _what = f"count={payload[2]}"
            else:
                _what = ""
            # a per-rank FILE: the workers' stderr does not reach the driver's log, so a shared stream shows
            # only rank 0 and a desync between ranks is exactly what has to be visible
            line = f"rank {m.rank} #{_ordinal[0]} {kind} {_what}\n"
            with open(
                os.environ.get("RESIN_DS41_CP4_TRACE", "cp4trace") + f".rank{m.rank}", "a"
            ) as handle:
                handle.write(line)
        if no_ccl():
            # THE TIMING ARM (`no_ccl`): the ordinal and the trace line above still count this collective, so
            # the round's ordering and its op count are exactly the real arm's; nothing reaches the stream.
            return
        if kind == "allgather:window":
            seam = payload
            native.allgather(m.cp4.buf["win_tail_send"], m.cp4.buf["win_src"], seam.send_rows * C4.KV_ROW_BYTES // 4)
        elif kind.startswith("allgather:"):
            if kind == "allgather:compressed":
                # the compressor wrote the arena's page layout into the staging, so one gather moves the
                # latent pages and their index pages together; the destination is the owner's pool at page
                # `start_pos / ratio / 128` -- affine in the round's `R_START_POS` register
                recv = C4.scaled(
                    C4.pool_of(m, payload.layer),
                    C4.R_START_POS,
                    C4.PAIR_ROWS * C4.KV_ROW_BYTES // (payload.ratio * C4.WINDOW),
                )
                native.allgather(
                    m.cp4.buf["comp_stage"],
                    recv,
                    payload.rows_per_rank * C4.KV_ROW_BYTES // 4,
                )
            else:
                send, recv, count = payload
                native.allgather(send, recv, count)
        elif kind == "broadcast:compressor_state":
            # ONE PENDING RECORD, AT ITS OWN OFFSET. A record is [kv 512 | score 512] = 2*head_dim f32 = 4096
            # bytes, and it is dim0 of `cmp_state (2*head_dim, state_rows)` -- and DIM0 IS THE CONTIGUOUS AXIS
            # (see `state_load.c`: "row r is (., r % PR, r / PR)"), so the record is a contiguous run at
            # `4096 * row` and a flat broadcast names it exactly.
            #
            # This handler was written as `COMP_STATE_LEN * KV_ROW_BYTES // 4` = 8192 f32 from the buffer's
            # START, i.e. EIGHT records from record 0 -- neither the right count nor the right offset. It was
            # harmless only because NOTHING EVER EMITTED IT: a handler that is never called is a handler that
            # was never checked, and a constant that has never been executed has never been verified.
            root, oi = payload
            at = C4.scaled(m.cp4.buf["comp_state"], C4.R_PENDING + oi, 4 * 2 * m.d.head_dim)
            native.broadcast(at, at, 2 * m.d.head_dim, root=root)
        elif kind.startswith("broadcast:last_"):
            send, recv, count, root = payload
            native.broadcast(send, recv, count, root=root)
        elif kind == "allgather:logits":
            send, recv, count = payload
            native.allgather(send, recv, count)
        elif kind == "reduce_scatter:moe_out":
            # BF16: the reference's own arithmetic (`dsv41_cp4_prefill.cpp`: a f32->bf16 cast of moe_acc, then
            # `hccl reduce_scatter_bf16`, then a bf16 routed+shared add) and half the bytes on the wire. The
            # send is `moe_acc` (the combine writes bf16) and the receive `moe_recv` (bf16).
            send, recv, count = payload
            native.reduce_scatter(send, recv, count, bf16=True)

    for section in C4.round_sections(rnd, m.cfg, m.n_layers,
                                     engram_layers=m.engram_layers,
                                     kv_sources=C4.kv_source_layers(m.cfg, m.n_layers)):  # fmt: skip
        native.section(section.name)
        kind = section.kind
        _section_kind[0] = kind
        if kind == "embed":
            for op in prog["embed"]:
                launch(op)
            # the round's index group tables: the device derives each tile's slot records from blk/ix_vis
            for op in prog.get("ixg") or []:
                launch(op)
            for src, count, dst in prog.get("embed_capture") or []:
                # the count a capture entry carries is BYTES, and a copy's size IS bytes
                # (`synMemCopyAsyncMultiple`, runtime.cpp) -- `4 * count` wrote four times each buffer's slot
                copy_multi("embed_capture", [src], [count], [dst])
        elif kind == "engram":
            # one launch a SLICE: each slice's engram reads its own residual band and writes x2 for its own
            # attention (one a layer left slice 1 without an engram)
            for op in prog["seam"][section.layer]["engram_slices"].values():
                launch(op)
        elif kind == "seam":
            seam = prog["seam"][section.layer]
            for op in seam["kv"]:
                launch(op)
            launch(seam["tail"])
            if _probe is not None and section.layer == 0:
                # the tail launch's store, BEFORE any collective: the staging's last page (column 384 of the
                # tail slice) and its first stored page (column 0)
                _p4 = m.cp4.buf["win_lin"] + (C4.WIN_STAGE_ROWS - 129) * C4.KV_ROW_BYTES
                probe(0, _p4)
                probe(1, m.cp4.buf["win_lin"] + 129 * C4.KV_ROW_BYTES)
            for name, payload in seam["collectives"]:
                collective(name, payload)
            if _probe is not None and section.layer == 0:
                probe(2, _p4)
            # the compressed-history scatter: this round's entries into the arena's HISTORY blocks, so that a
            # decode (or an ordinary tail row, or a prefix hit) after the round reads real entries. ONCE, at
            # the layer that owns it -- `prog["hist_publish"]` is filled once before the walk, so iterating it
            # at every seam section issued the same 80 copies 40 times (3200 copy_multi a round, 160 MB of D2D
            # instead of 4 MB). Both offsets are register-relative: the source in `R_START_POS`, the
            # destination's block row in `R_HIST_BASE + k`.
            if section.layer == prog.get("hist_publish_layer"):
                for src_base, src_scale, dst_base, reg, rows in prog.get("hist_publish") or []:
                    copy_multi(
                        "hist_publish",
                        [C4.scaled(m.cp4.buf["comp_pool"] + src_base, C4.R_START_POS, src_scale)],
                        [rows * C4.KV_ROW_BYTES],
                        [C4.scaled(m.arena + dst_base, reg, C4.KV_ROW_BYTES)],
                    )
        elif kind == "win_copy":
            copy = prog["win_copy"][(section.layer, section.slice)]
            if copy is not None:
                # the copy names its own source buffer (`IndexCopy.base`): the linear staging, the window
                # gather's receive block, or the ARENA page the round's ring publication writes
                run = copy.contiguous_rows()
                if run is not None:
                    # ONE descriptor: both sides are contiguous (every window copy is: a whole 129-row page, or
                    # the arena page's tail and its scale row at the same row numbers), so 129 single-row
                    # 512-byte descriptors a slice (10,320 a round) become one copy
                    src0, dst0, rows = run
                    copy_multi(
                        "win_copy",
                        [_win_copy_address(m, section.layer, copy, src0)],
                        [rows * C4.KV_ROW_BYTES],
                        [m.cp4.buf["win_lin"] + C4.KV_ROW_BYTES * dst0],
                    )
                else:
                    copy_multi(
                        "win_copy",
                        _win_copy_sources(m, section.layer, copy),
                        [C4.KV_ROW_BYTES] * len(copy.src),
                        [m.cp4.buf["win_lin"] + C4.KV_ROW_BYTES * r for r in copy.dst],
                    )
        elif kind == "attn":
            for item in prog["attn"][(section.layer, section.slice)]:
                if isinstance(item, tuple):
                    if item[0] == "take":
                        # a `take` group: the visible index-chain score launches (register C4.R_IX1/R_IX2)
                        _, reg, ops = item
                        native.take(reg)
                        for op in ops:
                            launch(op)
                        native.end()
                    else:
                        # a two-arm index selection (plain one-pass / candidate-pruned): the round's
                        # C4.R_PFSEL[ratio] register picks the arm through `native.select`'s table -- the same
                        # control the ordinary step program emits for its column chunks
                        _, keys, table, arms = item
                        native.select(keys, table)
                        for arm in arms:
                            native.arm()
                            for op in arm:
                                launch(op)
                        native.end()
                else:
                    launch(item)
            # THIS slice's full window pages must reach the arena NOW, while `win_lin` still holds this
            # slice's keys: the next slice's `cp4/pre` store overwrites `win_lin`, so by `combine` only
            # the last slice's keys remain. The owner's final page is published from `win_src` at `combine`.
            _wp = prog.get("win_publish", {}).get((section.layer, section.slice), ())
            if _wp:
                copy_multi("win_publish", *_window_publish_ops(m, section.layer, _wp))
        elif kind == "pad":
            for src, dst, nbytes in prog["pad"][(section.layer, section.slice)]:
                copy_multi("pad", 
                    [m.cp4.buf["win_lin"] + src],
                    [nbytes],
                    [m.cp4.buf["win_pad_tail"] + dst],
                )
        elif kind == "route":
            launch(prog["route"][(section.layer, section.slice)])
        elif kind == "moe_ag":
            # the packed global MoE gather: a `copy_multi` pack, ONE `allgather:moe_all`, a `copy_multi`
            # unpack (16 descriptors, rank r's block of each table back to where the four separate gathers put
            # it). Both copies are device-to-device on the same stream, so the stream order is the barrier.
            for item in prog["moe_ag"][section.layer]:
                if item[0] == "copy_multi":
                    _, _site, (_srcs, _sizes, _dsts) = item
                    copy_multi(_site, list(_srcs), list(_sizes), list(_dsts))
                else:
                    name, payload = item
                    collective(name, payload)
        elif kind == "moe":
            launch(prog["moe"][section.layer])
        elif kind == "moe_rs":
            name, payload = prog["moe_rs"][section.layer]
            collective(name, payload)
        elif kind == "combine":
            op = prog["combine"][(section.layer, section.slice)]
            if op is not None:  # ONE combine a layer runs in slice 0's section (both slices' columns)
                launch(op)
            if section.slice == rnd.last_slice:
                # the per-layer captures that read what the ROUTE, the MoE and the COMBINE produced: those
                # sections run after the last slice's attention, so a capture riding the attention section
                # would read the previous layer's buffers
                for layer, sources, dsts in prog.get("combine_capture") or []:
                    if layer != section.layer:
                        continue
                    if layer == 0 and _os.environ.get("RESIN_DS41_CP4_DEBUG"):
                        # the marker: this branch is what the relocated captures ride, and a capture that
                        # silently did not run is what two boots of identical numbers looked like
                        print(
                            f"[cp4cc] rank {m.rank} L{layer} combine section ran {len(sources)} captures "
                            f"({', '.join(s[0] for s in sources)})",
                            file=__import__("sys").stderr, flush=True,
                        )
                    for (which, src, count), dst in zip(sources, dsts):
                        copy_multi("capture", [src], [count], [dst])
            # the round-ending window publication rides the layer's last slice: the staging holds that
            # slice's keys, and the next layer's store overwrites them. A copy is (source, source byte, page
            # byte, bytes) -- `lin` is the linear staging, `pad` the cross-slice pad.
            if section.slice == rnd.last_slice:
                _pub = prog.get("publish", {}).get(section.layer, [])
                if _probe is not None and section.layer == 0:
                    # the staging's last page AFTER this layer's slice stores (the per-slice attention)
                    probe(3, m.cp4.buf["win_lin"] + (C4.WIN_STAGE_ROWS - 129) * C4.KV_ROW_BYTES)
                for _i, (kind, src, dst, nbytes) in enumerate(_pub):
                    layer_row = m.cp4.layer_rows[section.layer]
                    if kind == "src":
                        src_op = C4.scaled(
                            m.cp4.buf["win_src"] + src, C4.R_OWNER_RANK, C4.SEAM_ROWS * C4.KV_ROW_BYTES
                        )
                        probe_src = m.cp4.buf["win_src"] + src
                    else:
                        src_op = {"lin": m.cp4.buf["win_lin"], "pad": m.cp4.buf["win_pad_tail"]}[
                            kind
                        ] + src
                        probe_src = src_op
                    dst_op = C4.scaled(
                        m.arena + layer_row * C4.KV_ROW_BYTES + dst, C4.R_WIN_PUB, C4.KV_ROW_BYTES
                    )
                    if _probe is not None and section.layer == 0 and _i == 0:
                        probe(4, probe_src)  # the source, in stream order, immediately before the copy
                    copy_multi("publish", [src_op], [nbytes], [dst_op])
                    if _probe is not None and section.layer == 0 and _i == 0:
                        probe(
                            5, m.arena + layer_row * C4.KV_ROW_BYTES + dst
                        )  # and the destination, immediately after it
                # the DEBUG per-layer capture rides the same section (its copies are single-source too, so the
                # two kinds are told apart by their buffers)
                for layer, sources, dsts in prog.get("capture") or []:
                    if layer != section.layer:
                        continue
                    for (which, src, count), dst in zip(sources, dsts):
                        copy_multi("combine_capture", [src], [count], [dst])
        elif kind == "head":
            # the owner's coefficient row first: a (T, 24) table's lanes are strided, so it is a gather
            launch(prog["head_col"])
            for name, payload in prog["head_bcast"]:
                collective(name, payload)
            launch(prog["head"])
            name, payload = prog["head_gather"]
            collective(name, payload)
        else:  # a section the plan does not name is a plan bug, not a silent skip
            raise RuntimeError(f"CP4 section {section.name} has kind {kind!r}, which the program does not know")
    native.finish()
    if os.environ.get("RESIN_DS41_CP4_HOST_PROF") not in (None, "", "0"):
        import sys as _sys

        print(
            f"[cp4ops] start {rnd.start_pos} ops {_ops[0]} distinct_recipes {len(_recipes)} "
            f"sections {len(native.sections)}",
            file=_sys.stderr,
            flush=True,
        )
        # THE BREAKDOWN, which a total cannot give. `[stepop]` says a round issues 2,144 launches and 3,360
        # `copy_multi` calls; the section plan says ~14 launches a layer and the timer says 53.6, and only a
        # count per section kind can say whether 1,800 of them are one loop. Same for the copies: the sites are
        # named, so the breakdown says whether they are 84 single-descriptor calls a layer or a few hundred
        # batched ones.
        print(
            "[cp4ops] launch by section: "
            + " ".join(f"{kind}={count}" for kind, count in sorted(_launch_by_kind.items())),
            file=_sys.stderr,
            flush=True,
        )
        print(
            "[cp4ops] copy_multi by site: "
            + " ".join(f"{site}={count}" for site, count in sorted(_copy_by_site.items())),
            file=_sys.stderr,
            flush=True,
        )
    # the program plus its dynamic (register) bindings, for the runner's per-round address check
    return native, prog.get("dyn") or []


def _sampler(io, m, sample, s: Shape, R: int) -> None:
    """The sampler's table (the executor's pinned copy, ring-uploaded) and the sampler of R columns of a step of
    shape ``s`` (``_sample_launch``)."""
    io.upload_ring(m.sample_table, sample.ctypes.data, _SAMPLE_TABLE)
    op = m._sample_ops.get((s, R))
    if op is None:
        op = m._sample_ops[s, R] = m._op(
            m.r["sample", s, R], None,
            {**m.sampled, "logits_all": m.logits_all, "samp_params": m.sample_table,
             "last": m.sample_table + _SAMPLE_LAST},
        )  # fmt: skip
    io.launch(op.recipe.handle, op.slots.tolist(), op.addresses.tolist())
