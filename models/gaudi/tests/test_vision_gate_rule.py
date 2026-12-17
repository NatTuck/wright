"""The device gate's pass rule: what it forgives and what it must not.

The gate compares the card against the **bf16 oracle**, and it has to say two different things.
A residual-stream tap (`blocks`, `block0`, `attn`) is allowed to pass on a ratio, because a bf16
residual cancels and on a big grid the card is as close to the bf16 reference as bf16 is to f32.
The stages that reach the language model (`full`, `aligner`, `norm`) are not: they take an
absolute bound, or at worst one times the bf16 cost. `--ratio 3` used to apply to them too, which
licensed 0.39 rms at the aligner's output on a solid image - this is the test that keeps that shut.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.dsv41_vision_device import OUTPUT_STAGES, passes  # noqa: E402

ARGS = SimpleNamespace(tol=1e-1, ratio=3.0, tol_output=5e-2, output_ratio=1.0)


@pytest.mark.parametrize("stage", OUTPUT_STAGES)
def test_an_output_stage_refuses_three_times_the_bf16_cost(stage):
    # the reviewer's cases: 0.17 rms at `full` on small-upscale, 0.39 on solid, against bf16 costs
    # of 1.8e-2 and 1.32e-1
    assert not passes(stage, 0.17, 1.8e-2, ARGS)
    assert not passes(stage, 0.39, 1.32e-1, ARGS)
    # and anything an order of magnitude off is out, whatever the ratio
    assert not passes(stage, 0.5, 0.4, ARGS)


@pytest.mark.parametrize("stage", OUTPUT_STAGES)
def test_an_output_stage_passes_on_its_absolute_bound_or_the_bf16_cost(stage):
    assert passes(stage, 4.0e-2, 1.0e-3, ARGS)  # inside the absolute bound
    # above the bound, but no worse than the bf16 reference's own rounding (the measured case at
    # 74x74 on a gradient: 5.6e-2 against a bf16 cost of 9.9e-2)
    assert passes(stage, 5.6e-2, 9.9e-2, ARGS)
    assert not passes(stage, 5.6e-2, 3.0e-2, ARGS)


def test_a_residual_tap_may_still_pass_on_the_ratio():
    # the measured case: 74x74 gradient, `blocks` 1.26e-01 against a bf16 cost of 2.07e-01 - the
    # card is closer to the bf16 reference than bf16 is to f32, and an absolute bound would fail it
    assert passes("blocks", 1.26e-1, 2.07e-1, ARGS)
    assert passes("block0", 2.4e-3, 4.4e-3, ARGS)
    # but a residual tap still cannot be arbitrarily worse than bf16
    assert not passes("blocks", 0.9, 2.0e-2, ARGS)


def test_the_two_stage_sets_are_disjoint_and_cover_the_documented_names():
    assert set(OUTPUT_STAGES) == {"norm", "aligner", "full"}
    assert "blocks" not in OUTPUT_STAGES and "attn" not in OUTPUT_STAGES
