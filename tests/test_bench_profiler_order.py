"""The profiler must be armed before the rank's card is claimed.

``claim_card`` opens the device (``open_device(card.accel, wait=0.0)``) to test whether the card is
free. Synapse loads its profiler plugin only when ``HABANA_PROFILE`` is set at the first Synapse call,
and ``libSynapse.so``'s stub ``synSingleton::profilerStart`` answers ``status=18`` (synUnsupported)
once it is too late — which is what a trace bench reported for months. This pins the order.

The production gate runs first of all (it is what makes "no card before the gate" true in the process
that claims one), so these tests give it a configuration it passes: a non-DSv4.1 preset, which has no
production invariants, and the options a rank's capacity is computed from.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import scripts.bench as bench

CASE = {"phase": "decode", "context_length": 4096, "batch_size": 1}


def _options(tmp_path, trace: bool) -> dict:
    return {
        "trace_dir": str(tmp_path / "traces") if trace else None,
        "numa": "off",
        "draft_tokens": 0,
        "warmup_steps": 0,
        "measure_steps": 1,
        "prefix_cache": True,
    }


def test_rank_enables_the_profiler_before_it_claims_a_card(tmp_path, monkeypatch):
    calls = []

    monkeypatch.setattr(
        "resin_models_gaudi.synapse.trace.enable_profiler",
        lambda directory: calls.append("profiler"),
    )

    @contextmanager
    def claim_card(rank, **kwargs):
        calls.append("claim")  # claim_card opens the device
        yield SimpleNamespace(
            card=SimpleNamespace(accel=3, module=7, pci="0000:cc:00.0"),
            binding=None,
        )

    monkeypatch.setattr("resin_models_gaudi.synapse.runtime.claim_card", claim_card)
    monkeypatch.setattr(bench, "_run_rank", lambda *args, **kwargs: calls.append("run"))

    bench._rank(
        0,
        1,
        str(tmp_path / "report.json"),
        "qwen3_5-gaudi2",
        "checkpoint",
        [CASE],
        None,
        _options(tmp_path, trace=True),
    )

    assert calls == ["profiler", "claim", "run"]
    # THE CARD FILE THE PARENT READS INTO `cards.modules`: the module comes from the card this rank holds,
    # so a run records the mapping it used and not only the one it asked for.
    card = json.loads((tmp_path / "card-0.json").read_text())
    assert card == {"module": 7, "accel": 3, "pci": "0000:cc:00.0"}


def test_no_profiler_without_a_trace_directory(tmp_path, monkeypatch):
    calls = []

    monkeypatch.setattr(
        "resin_models_gaudi.synapse.trace.enable_profiler",
        lambda directory: calls.append("profiler"),
    )

    @contextmanager
    def claim_card(rank, **kwargs):
        yield SimpleNamespace(
            card=SimpleNamespace(accel=3, module=7, pci="0000:cc:00.0"),
            binding=None,
        )

    monkeypatch.setattr("resin_models_gaudi.synapse.runtime.claim_card", claim_card)
    monkeypatch.setattr(bench, "_run_rank", lambda *args, **kwargs: calls.append("run"))

    bench._rank(
        0,
        1,
        str(tmp_path / "report.json"),
        "qwen3_5-gaudi2",
        "checkpoint",
        [CASE],
        None,
        _options(tmp_path, trace=False),
    )

    assert calls == ["run"]


def test_a_non_production_configuration_is_refused_before_the_card_is_claimed(tmp_path, monkeypatch):
    """The gate is the FIRST thing a rank does: with a DSv4.1 preset and no prefix cache, `claim_card` must never
    run. This is the ordering the reviewer asked for, in the process that takes the card."""
    claimed = []

    @contextmanager
    def claim_card(rank, **kwargs):
        claimed.append("claim")
        yield SimpleNamespace(
            card=SimpleNamespace(accel=3, module=7, pci="0000:cc:00.0"),
            binding=None,
        )

    monkeypatch.setattr("resin_models_gaudi.synapse.runtime.claim_card", claim_card)
    monkeypatch.setattr(bench, "_run_rank", lambda *args, **kwargs: claimed.append("run"))
    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    options = _options(tmp_path, trace=False)
    options.update(prefix_cache=False, draft_tokens=3)
    with pytest.raises(ValueError, match="prefix_cache=False"):
        bench._rank(
            0,
            1,
            str(tmp_path / "report.json"),
            "deepseek_v41-gaudi2-tp4",
            "checkpoint",
            [dict(CASE, context_length=512_000)],
            None,
            options,
        )
    assert claimed == []
