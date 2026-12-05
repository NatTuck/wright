"""The inference loop holds no HTTP: the requirement, checked mechanically.

The engine side is `crates/resin-py/src/inference.rs`. It may not import `resin_http`, and no
`ConversationRequest` or `GenerationEvent` may appear in its types: the frontend hands it an
`Admit` and reads back `Report`s, and nothing else crosses.
"""

from __future__ import annotations

import re
from pathlib import Path

import resin._resin as native

INFERENCE = Path(__file__).resolve().parents[1] / "crates/resin-py/src/inference.rs"
LINK = Path(__file__).resolve().parents[1] / "crates/resin-py/src/inference_link.rs"


def test_the_inference_module_has_no_http_in_it():
    source = INFERENCE.read_text()
    assert "resin_http" not in source
    for name in ("ConversationRequest", "GenerationEvent", "GenerationJob", "MetricsEndpoint"):
        assert not re.search(rf"\b{name}\b", source), name


def test_the_link_carries_only_inference_types():
    source = LINK.read_text()
    assert "resin_http" not in source
    for name in ("ConversationRequest", "GenerationEvent"):
        assert name not in source, name


def test_the_native_boundary_is_the_inference_loop_alone():
    # The HTTP side is a thread now, not a Python object: its packets and its session are gone.
    assert hasattr(native, "_Inference")
    for gone in ("_HttpIngress", "_HttpEvents", "_HttpSession"):
        assert not hasattr(native, gone), gone


def test_the_inference_loop_is_the_serving_loop_and_nothing_else():
    # Its surface is a round, a stop request and a close: no HTTP payload crosses it.
    for name in ("round", "request_stop", "close", "has_work"):
        assert callable(getattr(native._Inference, name)), name
    assert not hasattr(native._Inference, "admit")
    assert not hasattr(native._Inference, "process")
