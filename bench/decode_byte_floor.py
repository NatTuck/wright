"""The bs1 decode step's weight-read floor, from the config and the checkpoint headers.

Manual ch3 §3.1: "Decode at bs=1 is weight-read bound: compute the byte floor from the config and
checkpoint headers — not from a trace — and check the largest term before optimising." This prints the
largest terms and the floor, so a step time can be priced against it instead of against intuition.

It reads only the safetensors headers (48 small JSON preambles), so it costs a second and touches no
weights. Bytes are the tensors' own stored bytes (fp8 = 1 B/param, MXFP4 experts = 0.5 B/param packed as
I8 pairs, e8m0 scales counted where they live).

What it does NOT count, and therefore what makes the floor a LOWER bound on the achievable step time:
the KV/compressed-latent read (context-dependent), the MoE dispatch/combine traffic, and any kernel
inefficiency. A step far above the floor is not weight-read bound; a step at the floor is.
"""

from __future__ import annotations

import collections
import json
import os
import struct
import sys
from pathlib import Path

CHECKPOINT = Path(
    os.environ.get(
        "DS41_CHECKPOINT",
        "/data/nat/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017"
        "/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170",
    )
)
# the benchmark's measured rates (manual, MEASURED, >=16 MB): spec 2450, DMA engine 2025, TPC 2147
RATES = {"spec": 2450, "dma": 2025, "tpc": 2147}
GiB = 2**30
DTYPE_BYTES = {
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "U8": 1,
    "I8": 1,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "BOOL": 1,
}


def headers() -> dict[str, tuple[tuple[int, ...], str]]:
    index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    out = {}
    for shard in sorted(set(index.values())):
        with open(CHECKPOINT / shard, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            head = json.loads(fh.read(n))
        for name, spec in head.items():
            if name == "__metadata__":
                continue
            out[name] = (tuple(spec["shape"]), spec["dtype"])
    return out


def nbytes(name: str, rows) -> int:
    shape, dtype = rows[name]
    n = 1
    for d in shape:
        n *= d
    return n * DTYPE_BYTES[dtype]


def main() -> int:
    cfg = json.loads((CHECKPOINT / "config.json").read_text())["text_config"]
    rows = headers()
    layers = int(cfg["num_hidden_layers"])
    topk = int(cfg["num_experts_per_tok"])
    experts = int(cfg["n_routed_experts"])
    total = sum(nbytes(k, rows) for k in rows)

    def layer_bytes(pred) -> int:
        return sum(nbytes(k, rows) for k in rows if k.startswith("layers.") and pred(k))

    def in_layer(k: str) -> bool:
        return int(k.split(".")[1]) < layers

    def bucket(k: str) -> str:
        """ONE bucket per tensor, so no tensor can be counted twice and the residual stays honest."""
        # the tensor name after the layer index, dot-prefixed so the suffix tests below match
        rest = "." + k[len("layers.") :].split(".", 1)[1]
        if "engram.embed" in rest:
            return "engram table (host mmap)"
        if ".ffn.experts." in rest:
            return "routed experts"
        if ".ffn.shared_experts." in rest:
            return "shared expert"
        if ".ffn.gate." in rest:
            return "moe router"
        if "engram" in rest:
            return "engram wkv"
        if ".indexer." in rest:
            return "lightning index"
        if ".attn." in rest:
            return "attention projections"
        if "norm" in rest or "hc_" in rest or "attn_sink" in rest:
            return "norms + hc"
        return "other per-layer"

    per = collections.Counter()
    for k in rows:
        if k.startswith("layers.") and in_layer(k):
            per[bucket(k)] += nbytes(k, rows)
    head = nbytes("head.weight", rows)
    embed = nbytes("embed.weight", rows)

    expert_all = per["routed experts"]
    per_expert_layer = expert_all / layers / experts
    host_tables = per["engram table (host mmap)"]
    terms = collections.OrderedDict(
        [
            ("attention projections", per["attention projections"]),
            (
                "routed experts (top-%d of %d)" % (topk, experts),
                topk * per_expert_layer * layers,
            ),
            ("shared expert", per["shared expert"]),
            ("head / logits GEMM", head),
            ("engram wkv", per["engram wkv"]),
            ("norms + hc", per["norms + hc"]),
            ("moe router", per["moe router"]),
            ("lightning index", per["lightning index"]),
            ("other per-layer", per["other per-layer"]),
        ]
    )
    step = sum(terms.values())
    print(f"checkpoint: {total / GiB:.1f} GiB over {len(rows)} tensors")
    print(
        f"one expert of one layer: {per_expert_layer / 2**20:.2f} MiB;  "
        f"a step reads {topk} of {experts} per layer"
    )
    print(
        f"embed is a {embed / 2**20:.0f} MiB gather of ONE row at decode: not a per-step term"
    )
    print(
        f"the {host_tables / GiB:.1f} GiB of Engram TABLES are host mmap, not device weights: a step "
        f"reads {len(cfg['engram_layer_ids']) * 24} rows = "
        f"{len(cfg['engram_layer_ids']) * 24 * 264 / 1024:.0f} KiB"
    )
    print()
    print("per bs1 decode step, ONE copy of the model (all ranks together):")
    for name, b in sorted(terms.items(), key=lambda kv: -kv[1]):
        print(f"  {name:34s} {b / GiB * 1024:8.1f} MiB  {100 * b / step:5.1f}%")
    print(f"  {'TOTAL':34s} {step / GiB * 1024:8.1f} MiB  = {step / GiB:.2f} GiB")
    print()
    for tp in (4, 8):
        for label, rate in RATES.items():
            per_card = step / tp
            ms = per_card / (rate * 1e9) * 1e3
            print(
                f"  TP{tp} @ {rate:4d} GB/s ({label:4s}): {per_card / GiB:.2f} GiB/card "
                f"-> floor {ms:6.2f} ms/step = {1e3 / ms:5.0f} tok/s"
            )
    print()
    for ms in (34.5, 12.5):
        bw = (step / 4) / (ms / 1e3) / 1e9
        print(
            f"  a {ms:4.1f} ms step at TP4 implies {bw:6.0f} GB/s/card = "
            f"{100 * bw / RATES['spec']:4.1f}% of the 2450 GB/s spec"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
