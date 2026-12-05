"""The drafter's tables are written, checked at load (issue #11).

The warning this pins is the engine's own: "a drafter column with no finite logit drafts token 0,
which the target always rejects -- an anchor the Markov embedding cannot gather, or a rank slice
nobody wrote". Both are facts about the checkpoint, so both are caught by `audit_draft_stage` when
the stage is prepared, not by a diagnostic during generation.

The device binding checks no shapes (`WeightLoader._plain` uploads bytes by name), so this audit is
the only place a short table, a non-finite table or an empty rank slice can be caught before the
drafter drafts token 0 for a whole run.

The shapes here are the checkpoint's: `mtp.<last>.markov_head.{embed,head}.weight` are both
(129280, 256) on DeepSeek-V4.1-Flash-1017, and `text_config.dspark_markov_rank` is 256. The graph
reads `mk_embed` as its transpose with a column gather, so the buffer's own shape is the one checked.
"""

from __future__ import annotations

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41.weights import RankSlices, audit_draft_stage

VOCAB = 1024
MARKOV = 256


class Cfg:
    """The two config fields the audit reads, plus the slice partition it validates against."""

    vocab_size = VOCAB
    dspark_markov_rank = MARKOV
    num_attention_heads = 8
    o_groups = 2
    moe_intermediate_size = 256

    def validate_tensor_parallel(self, nranks: int) -> None:
        return None


def written() -> dict[str, np.ndarray]:
    """A prepared stage whose Markov tables are whole and finite (bf16 ones)."""
    return {
        "mk_embed": np.ones((VOCAB, MARKOV), np.uint16),
        "mk_head": np.ones((VOCAB, MARKOV), np.uint16),
    }


def test_a_written_draft_stage_passes():
    audit_draft_stage(written(), Cfg(), RankSlices.of(Cfg(), 0, 2), 2)
    audit_draft_stage(written(), Cfg(), RankSlices.of(Cfg(), 1, 2), 2)


@pytest.mark.parametrize("bits", [0x7FC0, 0x7F80], ids=["nan", "inf"])
@pytest.mark.parametrize("name", ["mk_embed", "mk_head"])
def test_a_non_finite_markov_table_is_rejected(name: str, bits: int):
    """An unwritten slice reads as poison: `ds_argmax` clamps its column to token 0."""
    out = written()
    out[name][3, 5] = bits
    with pytest.raises(ValueError, match="inf/NaN"):
        audit_draft_stage(out, Cfg(), RankSlices.of(Cfg(), 0, 2), 2)


@pytest.mark.parametrize("name", ["mk_embed", "mk_head"])
def test_a_short_markov_table_is_rejected(name: str):
    """A table shorter than the vocabulary is a range of it that nobody wrote."""
    out = written()
    out[name] = out[name][: VOCAB // 2]
    with pytest.raises(ValueError, match="is not"):
        audit_draft_stage(out, Cfg(), RankSlices.of(Cfg(), 0, 2), 2)


def test_a_rank_whose_slice_is_empty_is_rejected():
    """`nranks` above the heads (or groups, or the expert width) leaves a rank holding no rows."""
    for empty in (
        RankSlices(heads=slice(0, 0), group=slice(0, 1), expert=slice(0, 128), vocab=slice(0, 512)),
        RankSlices(heads=slice(0, 4), group=slice(1, 1), expert=slice(0, 128), vocab=slice(0, 512)),
        RankSlices(heads=slice(0, 4), group=slice(0, 1), expert=slice(64, 64), vocab=slice(0, 512)),
        RankSlices(heads=slice(0, 4), group=slice(0, 1), expert=slice(0, 128), vocab=slice(512, 512)),
    ):
        with pytest.raises(ValueError, match="slice is empty"):
            audit_draft_stage(written(), Cfg(), empty, 2)


def test_a_stage_without_markov_tables_is_not_audited_for_them():
    """Only the last DSpark stage carries the Markov head; the earlier ones have nothing to check."""
    audit_draft_stage({"wkv": np.ones(4, np.uint16)}, Cfg(), RankSlices.of(Cfg(), 0, 2), 0)


def test_a_vocabulary_slice_past_the_table_is_rejected():
    sl = RankSlices(
        heads=slice(0, 4),
        group=slice(0, 1),
        expert=slice(0, 128),
        vocab=slice(VOCAB, VOCAB + 512),
    )
    with pytest.raises(ValueError, match="exceeds"):
        audit_draft_stage(written(), Cfg(), sl, 2)
