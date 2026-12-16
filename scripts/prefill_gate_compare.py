"""Compare a SAVED 20k-gate report against the reference, on the CPU, with no device.

WHY THIS IS A SEPARATE SCRIPT AND NOT PART OF THE BOOT. The reference is produced by a different implementation
on a different machine and takes 15-20 minutes; the boot that collects Wright's ids takes about the same. If the
reference is not ready when the boot runs, the honest thing is to save Wright's ids and compare them later --
NOT to run the boot again, and not to widen anything. The gate already writes every id, every per-step top-5,
every arm's `cached_tokens` and the row split, so the comparison needs no second device run.

It reuses `_classify` and `_verdicts` from `scripts/prefill_gate.py` deliberately: two implementations of the
acceptance criterion is two answers, and the one that matters is the one the gate prints.

It also states, every time it runs, the three facts a reader needs to judge the comparison: which file sets it
used, how many decisions were compared, and how many of those the reference held by the threshold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.prefill_gate import (
    _classify,
    _invalid,
    _reference_ids,
    _reference_margin,
    _verdicts,
)


def compare(report: dict, reference: dict, threshold: float) -> dict:
    """The oracle section, rebuilt from the saved arms, and the verdicts that follow from it."""
    arms = report.get("arms") or {}
    paths = report.get("paths") or {}
    oracle: dict[str, dict] = {}
    for name in paths:
        want = _reference_ids(reference, name)
        if want is None:
            oracle[name] = {"error": "the reference has no generated_tokens for this id"}
            continue
        entry: dict[str, object] = {"reference_ids": want}
        for arm_name in ("solo", "batch"):
            arm = arms.get(f"{name}_{arm_name}")
            if arm is None:
                # `_verdicts` turns an "error" entry into UNCLASSIFIED and keeps going: a missing arm is a
                # harness gap, and it must not be able to crash the comparator that is supposed to report it
                entry[arm_name] = {"error": f"the report has no arm {name}_{arm_name}"}
                continue
            why = _invalid(arm)
            if why is not None:
                # A CUT-OFF ARM HAS NOT DIVERGED FROM ANYTHING: it never produced the token at the index
                # where its list ends, so classifying it against the reference's margin THERE invented a
                # DEFECT at the cut-off index out of a step-budget truncation.
                entry[arm_name] = {"invalid": why}
                continue
            entry[arm_name] = _classify(list(arm.get("generated") or []), want, name, reference, threshold)
        # how many of the compared decisions the reference actually held by the threshold: a count without its
        # conditions is a number without its meaning
        robust = [i for i in range(min(len(want), 64)) if (_reference_margin(reference, name, i) or 0.0) >= threshold]
        entry["robust_steps"] = robust
        entry["reference_steps"] = len(want)
        oracle[name] = entry

    compare_section = report.get("compare") or {}
    # THE REPEAT CONTROL IS PER PROMPT. It is rebuilt from the arms when the section is missing, so an older
    # report can still be judged -- and a prompt with no repeat gets NO entry, which `_verdicts` reports as
    # INVALID rather than excusing it with another prompt's reproducibility.
    from scripts.prefill_gate import _same

    repeats = dict(compare_section.get("solo_vs_solo_repeat") or {})
    for name in paths:
        if name in repeats:
            continue
        solo, solo2 = arms.get(f"{name}_solo"), arms.get(f"{name}_solo2")
        if solo is not None and solo2 is not None:
            repeats[name] = _same(solo, solo2, f"{name}_solo", f"{name}_solo2")
    verdicts = _verdicts(compare_section, repeats, oracle, reference, threshold)
    return {"oracle": oracle, "verdicts": verdicts, "repeats": repeats}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, required=True, help="the gate's report.json")
    parser.add_argument("--reference", type=Path, required=True, help="the reference's completed json")
    parser.add_argument("--threshold", type=float, default=None, help="nats (default: the report's own)")
    parser.add_argument("--out", type=Path, default=None, help="write the updated report here")
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text())
    reference = json.loads(args.reference.read_text())
    threshold = args.threshold if args.threshold is not None else float(report.get("margin_threshold_nats", 2.0))
    if not reference.get("results"):
        raise SystemExit(f"{args.reference} has no results: nothing to compare")

    result = compare(report, reference, threshold)
    report["oracle"] = result["oracle"]
    report["compare"]["solo_vs_solo_repeat"] = result["repeats"]
    report["verdicts"] = result["verdicts"]
    raw = args.reference.read_bytes()
    covers = [str(c.get("id")) for c in reference["results"] if c.get("generated_tokens")]
    report["compared_offline"] = {
        "report": str(args.report),
        "reference": str(args.reference),
        # the exact bytes compared, so a report can be matched to the artifact that produced it
        "reference_sha256": __import__("hashlib").sha256(raw).hexdigest(),
        "reference_bytes": len(raw),
        "reference_covers": covers,
        "threshold_nats": threshold,
    }

    arms = report.get("arms") or {}
    print(f"[pgate-cmp] report {args.report}")
    print(f"[pgate-cmp] reference {args.reference} ({len(reference['results'])} case(s)), "
          f"threshold {threshold} nats")
    for name, entry in result["oracle"].items():
        want = entry.get("reference_ids") or []
        if "error" in entry:
            print(f"[pgate-cmp] {name}: {entry['error']}")
            continue
        print(
            f"[pgate-cmp] {name}: {entry['reference_steps']} reference steps, "
            f"{len(entry['robust_steps'])} of them held by >= {threshold} nats "
            f"(steps {entry['robust_steps']})"
        )
        for arm_name in ("solo", "batch"):
            res = entry.get(arm_name) or {}
            if "invalid" in res:
                print(f"[pgate-cmp]   {arm_name}: NOT COMPARABLE -- {res['invalid']}")
                continue
            if "error" in res:
                print(f"[pgate-cmp]   {arm_name}: {res['error']}")
                continue
            detail = "MATCH on ids" if res["ok"] else f"diverge at {res['first_divergence']} -- {res['verdict']}"
            # THE FIRST TOKEN IS ASKED SEPARATELY, and asked of the arm rather than of `res['steps']`: the steps
            # list is only built where the ids diverge, so reading the margin from it printed "None" on a
            # MATCHING arm -- a diagnostic that reports an absent margin where the margin is known is the
            # instrument trap this project has hit five times.
            arm = arms.get(f"{name}_{arm_name}") or {}
            got = list(arm.get("generated") or [])
            first_ok = bool(got) and got[0] == want[0]
            print(
                f"[pgate-cmp]   {arm_name}: {detail} | first token "
                f"{'MATCH' if first_ok else 'DIFFERS'} ({got[0] if got else None} vs {want[0]}) "
                f"| reference margin at step 0: {_reference_margin(reference, name, 0)}"
            )
    print("[pgate-cmp] VERDICT")
    for line in result["verdicts"]:
        print(f"[pgate-cmp]   {line}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"[pgate-cmp] updated report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
