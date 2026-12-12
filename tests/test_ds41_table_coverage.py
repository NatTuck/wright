"""The step table image's write coverage: every byte the device reads is written by the step that reads it.

CHECKPOINT-FREE, unlike `test_deepseek_v41_native_fill.py`: the geometry is inline, so this file runs in CI
(that file carries a module-level skipif and is 13-skipped there, which would have made this gate vacuous
exactly where it matters). Only the compiled extension is required, and its absence skips with a reason.

THIS IS A REGRESSION GUARD, NOT A CORRECTNESS GATE. It passes on the code as it stands; its value is that
it fails on a future break -- a change that stops writing a live column fails here in a second instead of
producing eleven distinct continuations on a card.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "models/gaudi"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# the fill's own reference fixture and instrument; that module's `pytestmark` only skips the tests defined
# in it, not the helpers imported here
from test_deepseek_v41_native_fill import (  # noqa: E402
    _POISON,
    _poisoned_fill,
    _untouched,
    model,
    prefill_row,
)

pytestmark = pytest.mark.skipif(
    not hasattr(__import__("resin._resin", fromlist=["x"]), "Ds41Fill"),
    reason="resin built without the gaudi feature, so there is no fill to measure",
)


def _config():
    """The published checkpoint's geometry, inline. `test_the_fixture_matches_the_checkpoint` in
    `test_ds41_graph_reads.py` checks it against a checkpoint when one is present."""
    from resin.models.deepseek_v41 import DeepSeekV41Config

    return DeepSeekV41Config(
        vocab_size=129280,
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        rope_head_dim=64,
        sliding_window=128,
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0),
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        index_topk=512,
        index_head_dim=128,
        num_routed_experts=384,
        num_experts_per_token=6,
        moe_intermediate_size=2304,
        hc_mult=4,
        expert_dtype="fp4",
        candidate_source_layer=20,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        engram_layer_ids=(1, 14),
        engram_num_embeddings=(1 << 20, 1 << 20),
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_head_dim=64,
        dspark_block_size=5,
        dspark_noise_token_id=0,
        dspark_target_layer_ids=(37, 38, 39),
        dspark_markov_rank=256,
        rms_norm_eps=1e-20,
        rope_theta=10000.0,
        compress_rope_theta=10000.0,
        rope_factor=8.0,
        rope_original_max_position=4096,
        rope_beta_fast=32.0,
        rope_beta_slow=1.0,
        index_n_heads=32,
        n_shared_experts=1,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        engram_vocab_size=1 << 20,
        engram_pad_token_id=0,
        engram_compressed_vocab_size=1 << 20,
        num_nextn_predict_layers=3,
        dspark_n_routed_experts=384,
        dspark_num_experts_per_tok=6,
    )


@pytest.fixture(scope="module")
def m():
    return model(cfg=_config())


# --------------------------------------------------------------- the table image's coverage
# Every byte of a step's table image is either WRITTEN by this step's fill, written on the device by a
# kernel, or read only by the step class that writes it. `_Tables.zero` used to carry the complement as a
# list of ranges the io program cleared; that list is now empty (`model.py`'s comment says why: the fill
# writes every byte the device reads), and `test_the_zero_ranges_are_never_written` therefore skips every
# shape. This is the coverage half that replaces it, measured rather than argued: for each plan, the bytes
# the fill leaves holding the poison, attributed to the table family they belong to.
#
# THE ALLOW-LIST IS THE REVIEW POINT. A family is here only with a reason that says which of the three
# kinds it is: DEVICE-WRITTEN (a kernel writes it, named), STEP-CLASS (only the step that writes it reads
# it), or PADDING (the bytes are columns/blocks/slots this step does not own, and no reader consults
# them). If a family listed as PADDING later becomes live, this list is the thing that lies -- so the test
# below also asserts the live part of the three padding families directly.
UNTOUCHED_OK: dict[str, str] = {
    # ---- DEVICE-WRITTEN: `ds_ix_gslot` publishes every group's slot records and first keys on the device
    "ix1.rec": "DEVICE: ds_ix_gslot writes every group's slot records",
    "ix2.rec": "DEVICE: ds_ix_gslot writes every group's slot records",
    "ix1.gb": "DEVICE: ds_ix_gslot writes gbase[g] = g*tp*keys",
    "ix2.gb": "DEVICE: ds_ix_gslot writes gbase[g] = g*tp*keys",
    # ---- STEP-CLASS: written only by a step class, and read only by that class
    "win_pos": "STEP-CLASS: written for prefill shapes only, and no decode graph reads it",
    "ixsc.rec": "STEP-CLASS: the sparse arm's records; read only by `ixc`, launched only for that arm",
    "ix_visc": "STEP-CLASS: the sparse arm's packed-entry count table; same guard as ixsc.rec",
    "eg_xh": "STEP-CLASS: a hashing Engram's XOR table, written and read only when model.hashed(shape)",
    "eg_xl": "STEP-CLASS: a hashing Engram's XOR table, written and read only when model.hashed(shape)",
    "cmp_lat": "STEP-CLASS: the dense arm's latent pages; written by a dense step, read by one",
    "cslots1": "STEP-CLASS: the dense arm's slots; written by a dense step, read by one",
    "cslots2": "STEP-CLASS: the dense arm's slots; written by a dense step, read by one",
    "dsp_bidx": "STEP-CLASS: a draft step's block keys; fill_draft writes them, only draft steps read them",
    "dsp_lslots": "STEP-CLASS: a draft step's slots; fill_draft writes them, only draft steps read them",
    "dsp_anchor": "STEP-CLASS: a draft step's anchors; fill_draft writes them, only draft steps read them",
    # ---- PADDING: the bytes belong to columns/blocks/slots this step does not own
    "tok": "PADDING: live columns only; a padding column has no token and nothing hashes one",
    "blk1": "PADDING: the query blocks this step's rows cover; a padding block's record is padding-only",
    "blk2": "PADDING: the query blocks this step's rows cover; a padding block's record is padding-only",
    "slots": "PADDING: lane 0 for every slot, all 8 lanes for a used one; the guard is lat_pages = -1",
}


def _family(name: str) -> str:
    """`rows.17` -> `rows`, `cmp_store.20` -> `cmp_store`, `eg_xh.3` -> `eg_xh`."""
    head, sep, tail = name.partition(".")
    return head if sep and tail.isdigit() else name


def _coverage_plans(m, shape, rng):
    """A few plans for one shape: a prefill chunk from the start and from far in, a decode step of one row
    and of `T`, and (where the shape takes one) a draft step."""
    from resin_models_gaudi.deepseek_v41.model import Row

    T = shape.T
    out = []
    if shape.prefill:
        for n, pos0 in ((max(1, T // 4), 0), (T, int(rng.integers(1000, 20_000)))):
            out.append(
                (
                    pos0 + np.arange(n),
                    [prefill_row(m, rng, n, pos0)],
                    rng.integers(0, m.cfg.vocab_size, n),
                    True,
                    None,
                )
            )
    else:
        for rows in (1, T):
            rs, positions, column = [], [], 0
            for _ in range(rows):
                pos0 = int(rng.integers(0, 9_000))
                last = pos0 // 128
                first = max(0, last - int(rng.integers(1, 18)))
                blocks = last - first + 1
                rs.append(
                    Row(
                        column,
                        pos0,
                        1,
                        rng.integers(0, 1 << 20, blocks) * 2 + 1,
                        rng.integers(0, 1 << 16, blocks),
                        first,
                        rng.integers(0, 1 << 22, pos0 // 256 + 1),
                        rng.integers(0, m.cfg.vocab_size, min(3, pos0)),
                    )
                )
                positions.append(pos0)
                column += 1
            out.append((np.asarray(positions, np.int64), rs, None, False, None))
            if rows > 1:
                # A DECODE STEP CARRYING ITS OWN TOKENS is the ordinary serving path: the host supplies the
                # batch's tokens and the fill writes `tok` for every live column. Without this plan the
                # live-prefix assertion below never ran on a decode shape.
                out.append(
                    (
                        np.asarray(positions, np.int64),
                        rs,
                        rng.integers(0, m.cfg.vocab_size, len(rs)),
                        True,
                        None,
                    )
                )
        if m.stages and T >= m.block + 1:
            b = max(1, T // (m.block + 1))
            rs = [prefill_row(m, rng, 1, int(rng.integers(0, 9_000))) for _ in range(b)]
            out.append(
                (None, rs, None, False, (rng.integers(0, m.cfg.vocab_size, b), m.block))
            )
    return out


def test_the_fill_writes_every_byte_the_device_reads(m):
    """No table family may be left untouched unless a reviewed reason says which of the three kinds of
    "untouched" it is, and the live part of every PADDING family must be written.

    A GUARD, NOT A GATE: it passes on the code as it stands, and its value is the future break it refuses.
    The assertion is on the family set, so a change that stops writing a live column of a family that is
    not allow-listed fails here in a second instead of producing a wrong answer on a card.
    """
    unexpected: dict[str, str] = {}
    for shape, tb in sorted(m.tables.items(), key=lambda kv: (kv[0].prefill, kv[0].T)):
        rng = np.random.default_rng(shape.T * 7 + int(shape.prefill))
        for case, p in enumerate(_coverage_plans(m, shape, rng)):
            untouched = _untouched(
                m, tb,
                [_poisoned_fill(m, tb, p, _POISON[0]), _poisoned_fill(m, tb, p, _POISON[1])],
            )  # fmt: skip
            positions, rows, _tokens, _with_tokens, draft = p
            # the LIVE part of the three PADDING families must be written, or the reason above is wrong
            if draft is None:
                # `tok` is written only when the step carries its tokens; a prepared step's come from the
                # device, so that plan cannot say anything about this table
                n = len(positions)
                off, words = tb.off["tok"], 4 * n
                if _tokens is not None:
                    assert not untouched[off : off + words].any(), (
                        f"T={shape.T} prefill={shape.prefill} case {case}: {int(untouched[off : off + words].sum())} "
                        f"bytes of the first {n} `tok` entries are never written, but those are the step's "
                        f"LIVE columns -- the Engram hash would read the previous step's token"
                    )
                qb = shape.qb
                blocks = max((int(r.column) + int(r.real) + qb - 1) // qb for r in rows)
                for name in ("blk1", "blk2"):
                    if name not in tb.off:
                        continue
                    off, words = tb.off[name], 4 * 2 * blocks
                    assert not untouched[off : off + words].any(), (
                        f"T={shape.T} prefill={shape.prefill} case {case}: {int(untouched[off : off + words].sum())} "
                        f"bytes of `{name}`'s first {blocks} query blocks are never written, but those are "
                        f"the blocks this step's rows cover -- `ds_ix_gslot` would build their records from "
                        f"the previous step's positions"
                    )
                used = sum(-(-int(r.real) // qb) for r in rows)
                off, words = tb.off["slots"], 4 * 8 * used
                assert not untouched[off : off + words].any(), (
                    f"T={shape.T} prefill={shape.prefill} case {case}: {int(untouched[off : off + words].sum())} "
                    f"bytes of the first {used} `slots` records are never written, but those are the slots "
                    f"this step's rows use -- the window gather would read a stale key range"
                )
            for name, off in tb.off.items():
                dims = tb.spec[name][1]
                words = 4 * int(np.prod(dims))
                if untouched[off : off + words].any():
                    fam = _family(name)
                    if fam not in UNTOUCHED_OK:
                        unexpected.setdefault(
                            fam,
                            f"T={shape.T} prefill={shape.prefill} case {case}, table {name}: "
                            f"{int(untouched[off : off + words].sum())} of {words} bytes untouched",
                        )
    assert not unexpected, (
        "these table families leave bytes unwritten with no reviewed reason, so a step would read the "
        "previous step's bytes there. Either the fill must write them or they must be added to "
        f"UNTOUCHED_OK with the kind of 'untouched' they are: {unexpected}"
    )


def test_the_coverage_gate_can_see_a_partial_table(m):
    """The guard above is only worth having if its instrument can see a partial write. This poisons one
    family's bytes AFTER a fill and checks `_untouched` reports them, so a fill that stopped writing that
    family would be caught by exactly the same code path. (It is the instrument's self-test, not the fill's
    -- the guard's own RED demonstration is in the commit message, run by deleting the `ix_vis` write.)"""
    from resin_models_gaudi.deepseek_v41.model import Shape

    rng = np.random.default_rng(5)
    tb = m.tables[Shape(32, True)]
    # the FULL-length chunk: a partial one leaves the padding columns of `tok` unwritten by design
    plan_ = _coverage_plans(m, Shape(32, True), rng)[1]
    a = _poisoned_fill(m, tb, plan_, _POISON[0])
    b = _poisoned_fill(m, tb, plan_, _POISON[1])
    off, words = tb.off["tok"], 4 * 32
    # a fill that wrote the whole table reports nothing here
    assert not _untouched(m, tb, [a, b])[off : off + words].any()
    # now simulate a fill that skipped the table: restore the poison over it
    a, b = a.copy(), b.copy()
    a[off : off + words], b[off : off + words] = _POISON[0], _POISON[1]
    seen = _untouched(m, tb, [a, b])
    assert seen[off : off + words].all(), (
        "the coverage instrument does not see a table the fill never wrote, so the gate above cannot fail "
        "and is decoration"
    )
