#!/usr/bin/env python3
"""The router's parameter packing must work with RESIN_DS41_NO_ROUTED_DEBUG unset (it raised struct.error)."""
import json
import os
import pathlib
import struct

CKPT = ("/data/nat/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/"
        "snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170")


def test_dims_route_scale_is_a_float_without_the_flag(monkeypatch):
    from dataclasses import replace

    from resin.models.deepseek_v41 import DeepSeekV41Config
    from resin_models_gaudi.deepseek_v41 import layers as L

    monkeypatch.delenv("RESIN_DS41_NO_ROUTED_DEBUG", raising=False)
    cfg = DeepSeekV41Config.from_hugging_face(
        json.loads(pathlib.Path(CKPT, "config.json").read_text())
    )
    d = replace(L.Dims.of(cfg, 4, 4096), gather_tokens=0,
                **({"route_scale": 0.0} if os.environ.get("RESIN_DS41_NO_ROUTED_DEBUG") else {}))
    assert isinstance(d.route_scale, float)
    # exactly what `rg_moe_route_ssp_f32` packs
    struct.pack("iif", d.top, d.experts, d.route_scale)


def test_dims_route_scale_zeroes_with_the_flag(monkeypatch):
    from dataclasses import replace

    from resin.models.deepseek_v41 import DeepSeekV41Config
    from resin_models_gaudi.deepseek_v41 import layers as L

    monkeypatch.setenv("RESIN_DS41_NO_ROUTED_DEBUG", "1")
    cfg = DeepSeekV41Config.from_hugging_face(
        json.loads(pathlib.Path(CKPT, "config.json").read_text())
    )
    d = replace(L.Dims.of(cfg, 4, 4096), gather_tokens=0,
                **({"route_scale": 0.0} if os.environ.get("RESIN_DS41_NO_ROUTED_DEBUG") else {}))
    assert d.route_scale == 0.0
    struct.pack("iif", d.top, d.experts, d.route_scale)
