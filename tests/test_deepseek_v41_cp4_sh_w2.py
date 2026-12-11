"""`sh_w2`'s arena slot holds the UNSHARDED quantization, and it is not gathered.

A rank's TP4 `sh_w2` is `w2[:, r*576:(r+1)*576]`; 576 is not a multiple of 256, so `mx8_rows` pads it to 768
columns before permuting K into tau order. The old `put` gathered `hidden * shared` = 5120*576 = 2,949,120 B of
a 3,932,160 B shard (truncating 25%), and four per-rank permutations concatenate to (5120, 3072) where the graph
binds (5120, 2304). So the slot is filled by a direct upload of the unsharded quantization.
"""
import numpy as np
import pytest


def _cfg():
    import json
    import pathlib

    from resin.models.deepseek_v41 import DeepSeekV41Config

    ckpt = (
        "/data/nat/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/"
        "snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
    )
    return DeepSeekV41Config.from_hugging_face(
        json.loads(pathlib.Path(ckpt, "config.json").read_text())
    )


def test_sh_w2_is_ungathered_and_its_slot_is_the_unsharded_size():
    from resin_models_gaudi.deepseek_v41 import cp4 as C4

    cfg = _cfg()
    lay = C4.layer_layout(cfg, 0, 4)
    slots = C4.arena_slots(cfg, 0, 4)
    names = {s.name for s in slots if s.gather}
    assert "sh_w2" not in names, "sh_w2 must not be gathered"
    assert "sh_w2.s" not in names, "sh_w2.s must not be gathered"
    # ... but the destination is still reserved, at the unsharded size
    assert "sh_w2" in lay.offsets and "sh_w2.s" in lay.offsets
    gathered = {call[1] for call in C4.gather_calls(cfg, 1, 4)}
    assert "sh_w2" not in gathered and "sh_w2.s" not in gathered
    # the reserved layout still has it, at the unsharded size
    reserved = {s.name: s for s in C4.arena_slots(cfg, 0, 4)}
    assert reserved["sh_w2"].shard_bytes == 5120 * 2304
    assert reserved["sh_w2.s"].shard_bytes == 5120 * 4


def test_a_576_column_shard_is_padded_and_the_four_are_not_the_unsharded_tensor():
    from resin_models_gaudi.deepseek_v41.weights import mx8_rows

    H, WF, WS = 5120, 2304, 576
    rng = np.random.default_rng(1)
    b = rng.integers(0, 256, (H, WF), dtype=np.uint8)
    b[(b & 0x7F) == 0x7F] = 0
    s = rng.integers(120, 126, (H // 32, WF // 32), dtype=np.uint8)
    full = mx8_rows(b, s)
    shard = mx8_rows(np.ascontiguousarray(b[:, :WS]), np.ascontiguousarray(s[:, : WS // 32]))
    assert full.bytes.shape == (H, WF)
    assert shard.bytes.shape == (H, 768), "a 576-column shard pads to 768 under tau"
    cat = np.concatenate(
        [
            mx8_rows(
                np.ascontiguousarray(b[:, r * WS : (r + 1) * WS]),
                np.ascontiguousarray(s[:, r * WS // 32 : (r + 1) * WS // 32]),
            ).bytes
            for r in range(4)
        ],
        axis=1,
    )
    assert cat.shape == (H, 4 * 768)
    assert not (cat[:, :WF] == full.bytes).all(), "the shards are not the unsharded tensor"
