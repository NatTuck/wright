"""Phase 0's full-layer prefill configuration: replay is zero, and every nonzero setting is refused.

Bounded replay is retired rather than repaired. These are the configuration gates: the default is zero, both
public routes to a nonzero setting raise before any checkpoint or device work, and the cache layout requests no
replay suffix. The paired 20k RED evidence for the retired path remains in ``notes/correct-attention.md``.
"""

from __future__ import annotations

import inspect

import pytest

from resin_models_gaudi.deepseek_v41.cache import CacheGeometry
from resin_models_gaudi.deepseek_v41.runner import (
    REPLAY_TOKENS,
    DeepSeekV41GaudiRunner,
    _validate_replay,
)


def test_full_layer_is_the_default(monkeypatch):
    monkeypatch.delenv("RESIN_DS41_REPLAY", raising=False)
    assert REPLAY_TOKENS == 0
    _validate_replay(None)
    _validate_replay(0)


def test_a_nonzero_environment_setting_is_refused(monkeypatch):
    monkeypatch.setenv("RESIN_DS41_REPLAY", "256")
    with pytest.raises(ValueError, match="RESIN_DS41_REPLAY=256.*bounded replay is retired"):
        DeepSeekV41GaudiRunner("/definitely/not/a/checkpoint")


def test_a_nonzero_environment_setting_is_refused_even_with_an_explicit_zero(monkeypatch):
    monkeypatch.setenv("RESIN_DS41_REPLAY", "1")
    with pytest.raises(ValueError, match="bounded replay is retired"):
        DeepSeekV41GaudiRunner("/definitely/not/a/checkpoint", replay=0)


def test_an_explicit_nonzero_setting_is_refused(monkeypatch):
    monkeypatch.delenv("RESIN_DS41_REPLAY", raising=False)
    with pytest.raises(ValueError, match="replay=256.*bounded replay is retired"):
        DeepSeekV41GaudiRunner("/definitely/not/a/checkpoint", replay=256)


def test_a_negative_setting_is_refused(monkeypatch):
    monkeypatch.delenv("RESIN_DS41_REPLAY", raising=False)
    with pytest.raises(ValueError, match="replay=-1.*bounded replay is retired"):
        DeepSeekV41GaudiRunner("/definitely/not/a/checkpoint", replay=-1)


@pytest.mark.parametrize("raw", ["", "abc"])
def test_a_malformed_environment_setting_names_its_variable(monkeypatch, raw):
    monkeypatch.setenv("RESIN_DS41_REPLAY", raw)
    with pytest.raises(ValueError, match="RESIN_DS41_REPLAY=.*not an integer.*bounded replay is retired"):
        DeepSeekV41GaudiRunner("/definitely/not/a/checkpoint")


def test_the_cache_layout_has_no_replay_knob_and_requests_no_suffix():
    # The signature assertion is RED on the retired implementation, whose optional replay argument made the
    # value assertion below pass without proving that the runner had retired replay.
    assert "replay" not in inspect.signature(CacheGeometry.layout).parameters
    geometry = CacheGeometry(2, (0, 1), (1, 1), 128, 256)
    assert geometry.layout(64).replay_suffix_tokens == 0
