"""Re-judge a SAVED sequence report against a reference that arrived after the boot, on the CPU.

WHY. A reference produced by another implementation takes ~20 minutes; the boot that collects Wright's ids takes
~10. If the reference is not complete when the boot runs, the honest thing is to save the ids and re-judge later
-- not to boot again and not to widen anything. This reuses `_judge` from `scripts/prefill_seq.py` so there is one
implementation of the criterion, and it says every time which reference bytes it used and which suites they
cover.

    python scripts/prefill_seq_compare.py \
        --report /tmp/cp4-design/pseq/report.json \
        --reference 3k=/data/nat/Models/GGUF/reference/reference-broad.json \
        --reference broad=/data/nat/Models/GGUF/reference/reference-broad.json \
        --out /tmp/cp4-design/pseq/report-final.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.prefill_seq import _judge


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--reference", action="append", default=[],
                        help="suite=path; repeatable. Overrides the report's own reference per suite.")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text())
    threshold = args.threshold if args.threshold is not None else float(report.get("threshold_nats", 2.0))
    refs = {}
    identities = {}
    for spec in args.reference:
        suite, _, path = spec.partition("=")
        raw = Path(path).read_bytes()
        loaded = json.loads(raw)
        if not loaded.get("results"):
            raise SystemExit(f"{path} has no results")
        refs[suite] = loaded
        identities[suite] = {
            "path": path,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "covers": [str(c.get("id")) for c in loaded["results"]],
        }
        print(f"[pseq-cmp] suite {suite} <- {path} ({len(loaded['results'])} case(s)): "
              f"{identities[suite]['covers']}")

    plan = {"requests": [{"label": r, "suite": rec["suite"],
                          "kind": next((e.get("kind", "single") for e in report.get("plan_requests", [])
                                        if e.get("label") == r), "single"),
                          "compare_with": next((e.get("compare_with") for e in report.get("plan_requests", [])
                                                if e.get("label") == r), None)}
                         for r, rec in report["records"].items()]}
    # the plan's request list is not stored verbatim; recover the two fields the judge reads
    plan["requests"] = report.get("plan_requests") or plan["requests"]
    notes = report.get("suite_notes") or {}
    checks, verdicts = _judge(
        plan, report["records"], report["suite_prompt_tokens"], refs, notes, threshold, lambda ids: ""
    )
    report["reference_identity"] = identities
    report["verdicts"] = verdicts
    report["checks_offline"] = checks
    report["rejudged_offline"] = True
    print("[pseq-cmp] VERDICT")
    for line in verdicts:
        print(f"[pseq-cmp]   {line}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"[pseq-cmp] updated report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
