"""The mixed-length-batch prefilter device gate (the `c01edf0` fix's production case).

Run it through ``scripts/bench.py`` on the 4-card production preset (the boot wrapper is
``boot_wt.sh``; export ``RESIN_DS41_DEBUG_COUNTS=1`` so the fill prints the visible-tile count
that proves the prefilter gate actually fired):

    RESIN_MIXED_PREFILTER_GATE=1 sh /tmp/divine-alpaca/run-mixed-prefilter-gate.sh

THE BUG IT GATES (`c01edf0`). In a mixed-length decode batch, one long row turns the step's
`Counts::pfsel` on (>= 16 visible key tiles = 32,768 keys) while a short row keeps
`Counts::sparse` false (sparse needs EVERY column past `kc` = 16,384 entries). The candidate-
pruned selection (`index_select_graph(..., prefilter=576)`) then packs the top 576 blocks of 8
entries per column and masks the packed buffer with `ix_visc[c]`. Before `c01edf0`, `ix_visc`
was the constant `8 * 576 = 4608`; for a short column with fewer than 512 visible entries the
576-block list was mostly -3e38 padding, the 512th-largest threshold fell below that padding,
and `ix_list` filled with padding positions (0) -- wrong attention for the short row.

WHY THREE ARMS, IN THIS ORDER.
  1. `long_solo`   (cache cleared): cold-prefill the LONG prompt alone, decode N greedy tokens.
     Also populates the prefix cache with LONG, so arm 2 does not pay a second cold prefill.
  2. `mixed`       (cache NOT cleared): submit LONG and SHORT together before the first step.
     LONG is a prefix hit (its 256-token replay tail takes the ordinary path); SHORT is a cold
     100-token prompt (also the ordinary path). In every decode step the two rows share one
     step: LONG has vis ~ 40,000 -> ratio-1 `chunks = 20 >= 16` -> `pfsel = 1`, and SHORT has
     vis ~ 100 < 16,384 -> `sparse = false`.
  3. `short_solo`  (cache cleared): submit SHORT alone, decode N greedy tokens. Every step has
     `chunks = 1 < 16` -> `pfsel = 0` (the exact one-pass selection).

VERDICT. Greedy decoding (`temperature = 0`, `stop_token_ids = []`) makes token equality exact:
  * PASS    -- `short_mixed == short_solo` AND `long_mixed == long_solo`, and every arm
               produced all N tokens with no failure.
  * DEFECT  -- any mismatch, reported at its first token index (a RED control: run this same
               script on `82c69e8`, before `c01edf0`, where `short_mixed` must diverge).
  * INVALID -- an arm failed or was cut off by the step budget: a precondition failure is
               INCONCLUSIVE, never a negative (the opt manual's rule).

Preconditions are asserted BEFORE anything runs, not assumed: LONG >= 30,722 tokens (the first
even position where ratio 1 sees 16 tiles), SHORT + N < 512 (fewer than INDEX_TOP entries), and
`ix_visc` for SHORT < 4608. With `RESIN_DS41_DEBUG_COUNTS=1`, the boot log shows `[fill ri=0]
chunks=20` on the mixed steps and `chunks=1` on `short_solo`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from scripts.prefill_gate import (
    _budget,
    _clear,
    _exhausted,
    _invalid,
    _params,
    _run_batch,
    _run_one,
)

# candidate_source_layer_id = 20 has compress_ratios[20] == 1 (checked against config.json at load).
RATIO1_CHUNKS_FOR_PFSEL = 16
INDEX_KEYS = 2048
PREFILTER_BLOCKS = 576
PREFILTER_PACKED_CAP = 8 * PREFILTER_BLOCKS


def _first_diff(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def _build_prompts(checkpoint: str, corpus_dir: Path, long_len: int, short_len: int) -> dict[str, list[int]]:
    """Two raw token prompts of exact lengths from DIFFERENT passages (no shared prefix).

    Raw ids (no chat template) so the position arithmetic is exact: after prefill the long
    row's first decode is at pos0 = long_len and the short row's at pos0 = short_len.
    """
    from transformers import AutoTokenizer

    # AutoTokenizer.from_pretrained's decorator widens its return type with None in transformers 5.x.
    tok: Any = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    passages = []
    for name in ("english.jsonl", "coding.jsonl"):
        path = corpus_dir / name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                passages.append(json.loads(line)["text"])
    if len(passages) < 2:
        raise RuntimeError(f"need two corpus passages under {corpus_dir}")
    enc = [tok.encode(p, add_special_tokens=False) for p in passages[:2]]
    if len(enc[0]) < long_len or len(enc[1]) < short_len:
        # fall back to concatenating more passages of the same kind if row 0/1 is short
        by_kind = [
            [json.loads(line)["text"] for line in (corpus_dir / name).read_text().splitlines() if line.strip()]
            for name in ("english.jsonl", "coding.jsonl")
            if (corpus_dir / name).exists()
        ]
        enc = [[t for text in texts for t in tok.encode(text, add_special_tokens=False)] for texts in by_kind]
    if len(enc[0]) < long_len or len(enc[1]) < short_len:
        raise RuntimeError(f"corpus too short: have {[len(e) for e in enc]}, want {long_len} and {short_len}")
    return {"long": enc[0][:long_len], "short": enc[1][:short_len]}


def run_mixed_prefilter_gate(engine, raw, spec, checkpoint, options) -> int:
    long_len = int(os.environ.get("RESIN_MIXED_PREFILTER_LONG", "40000"))
    short_len = int(os.environ.get("RESIN_MIXED_PREFILTER_SHORT", "100"))
    n_predict = int(os.environ.get("RESIN_MIXED_PREFILTER_N", "16"))
    if long_len < (RATIO1_CHUNKS_FOR_PFSEL - 1) * INDEX_KEYS + 2:
        raise RuntimeError(
            f"RESIN_MIXED_PREFILTER_LONG={long_len} gives fewer than {RATIO1_CHUNKS_FOR_PFSEL} ratio-1 tiles "
            f"(need >= {(RATIO1_CHUNKS_FOR_PFSEL - 1) * INDEX_KEYS + 2}); pfsel would be 0"
        )
    if short_len + n_predict >= 512:
        raise RuntimeError(
            f"short_len {short_len} + n_predict {n_predict} >= 512: the short column would fill all 512 "
            f"output entries even before the fix, so the arm cannot see the padding poison"
        )
    short_visc = 8 * ((short_len + n_predict + 7) // 8)
    if not 0 < short_visc < PREFILTER_PACKED_CAP:
        raise RuntimeError(f"short packed count {short_visc} is not in (0, {PREFILTER_PACKED_CAP})")

    corpus_dir = Path(os.environ.get("RESIN_MIXED_PREFILTER_CORPUS", "bench/corpus"))
    prompts = _build_prompts(str(checkpoint), corpus_dir, long_len, short_len)
    cfg = getattr(getattr(raw, "model", None), "cfg", None) or getattr(raw, "cfg", None)
    cand_layer = getattr(cfg, "candidate_source_layer", None) if cfg is not None else None
    cand_ratio = (
        cfg.compress_ratios[cand_layer]
        if cfg is not None and cand_layer is not None and cand_layer >= 0
        else None
    )
    kc = (cfg.candidate_topk_blocks * 8) if cfg is not None and cand_ratio is not None else 0
    if cand_ratio != 1:
        print(f"[mpgate] NOTE candidate ratio is {cand_ratio}, not 1; ratio-1 pfsel is what this gate drives", flush=True)
    if short_len + n_predict > kc:
        raise RuntimeError(f"short row reaches {short_len + n_predict} > kc {kc}: the step would take the sparse arm")

    print(
        f"[mpgate] long {long_len} (ratio-1 chunks {-(-long_len // INDEX_KEYS)} >= {RATIO1_CHUNKS_FOR_PFSEL} "
        f"-> pfsel 1), short {short_len} (visc {short_visc} < {PREFILTER_PACKED_CAP}, sparse false); "
        f"n_predict {n_predict}, greedy",
        flush=True,
    )

    arms: dict[str, dict] = {}

    # 1. long solo (cold): baseline + populates the prefix cache for LONG
    _clear(engine)
    arms["long_solo"] = _run_one(engine, "long_solo", prompts["long"], n_predict, eos=None)
    # 2. mixed batch (LONG is a prefix hit, SHORT is cold): pfsel=1, sparse=false on every step
    mixed = _run_batch(engine, ["long", "short"], prompts, n_predict, eos=None)
    arms["long_mixed"] = mixed["long"]
    arms["short_mixed"] = mixed["short"]
    # 3. short solo (cold): pfsel=0, exact plain selection
    _clear(engine)
    arms["short_solo"] = _run_one(engine, "short_solo", prompts["short"], n_predict, eos=None)

    invalid = {name: why for name, rec in arms.items() if (why := _invalid(rec)) is not None}
    long_diff = _first_diff(arms["long_mixed"]["generated"], arms["long_solo"]["generated"])
    short_diff = _first_diff(arms["short_mixed"]["generated"], arms["short_solo"]["generated"])

    if invalid:
        verdict = "INVALID"
        detail = "; ".join(f"{k}: {v}" for k, v in invalid.items())
    elif short_diff is not None:
        verdict = "DEFECT"
        detail = (
            f"short_mixed diverges from short_solo at token {short_diff}: "
            f"mixed {arms['short_mixed']['generated'][max(0, short_diff - 2) : short_diff + 4]} vs "
            f"solo {arms['short_solo']['generated'][max(0, short_diff - 2) : short_diff + 4]} "
            f"(the c01edf0 padding-poison bug)"
        )
    elif long_diff is not None:
        verdict = "DEFECT"
        detail = (
            f"long_mixed diverges from long_solo at token {long_diff}: "
            f"mixed {arms['long_mixed']['generated'][max(0, long_diff - 2) : long_diff + 4]} vs "
            f"solo {arms['long_solo']['generated'][max(0, long_diff - 2) : long_diff + 4]}"
        )
    else:
        verdict = "PASS"
        detail = (
            f"short_mixed == short_solo ({n_predict} greedy tokens, visc {short_visc}) and "
            f"long_mixed == long_solo in a pfsel=1 / sparse=false batch"
        )

    print(f"[mpgate] VERDICT {verdict}: {detail}", flush=True)
    for name, rec in arms.items():
        print(
            f"[mpgate] {name:<12} cached {rec['cached_tokens']:>6} steps {rec['steps']:>3} "
            f"ids {rec['generated']}",
            flush=True,
        )

    out_path = os.environ.get("RESIN_MIXED_PREFILTER_OUT")
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(
            json.dumps(
                {
                    "gate": "mixed-length-prefilter",
                    "long_tokens": long_len,
                    "short_tokens": short_len,
                    "n_predict": n_predict,
                    "short_ix_visc": short_visc,
                    "candidate_ratio": cand_ratio,
                    "kc": kc,
                    "verdict": verdict,
                    "detail": detail,
                    "long_first_diff": long_diff,
                    "short_first_diff": short_diff,
                    "arms": arms,
                },
                indent=1,
            )
        )
        print(f"[mpgate] report {out_path}", flush=True)
    return 0 if verdict == "PASS" else 1


# keep _budget imported for wrappers that size their own step loops from this module
__all__ = ["run_mixed_prefilter_gate", "_first_diff", "_budget", "_exhausted", "_params"]
