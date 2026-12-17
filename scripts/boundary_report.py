"""Read the boundary probe: which spans still hold the previous request's bytes, and whether it is state at all.

`RESIN_DS41_BOUNDARY_PROBE=<path>` writes one JSONL record per snapshot: `{rank, phase, sequences, spans}`
with `spans` a list of `{span, group, nbytes, hash}`. `phase` is `pre` (before a request's first step) or
`post` (after it finished, at `release`).

TWO ANSWERS FROM ONE CAPTURE, and the second is the one a state-only probe would miss:

 1. THE RESIDUE SET. Group the spans and, per span, compare its pre-hash across turns. A span whose pre-hash
    is identical for every turn is fully rewritten by every request and carries nothing -- excluded, by proof
    rather than by argument. A span whose pre-hash differs between turn 0 and turn 1 is holding request 0's
    bytes when request 1 starts. That set is the residue.

 2. WHETHER IT IS STATE AT ALL. If two turns start from IDENTICAL pre-hashes and still produce different
    continuations, then no stale read explains the difference and the hunt moves to device nondeterminism --
    which would also explain why every static instrument came back clean. This is reported as its own verdict
    because it changes the next step entirely.

Groups are reported UNFILTERED and the finding is `scratch - arena - state`, computed here rather than in the
instrument: `arena` and `state` will always differ (per-block, reused by design, guarded by the block table) and
an instrument that filtered them would make an empty `scratch` look like "no residue at all".
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def turns(records):
    """`[(turn, sequences, {span: hash}, post {span: hash})]`, in order, rank-filtered to the first rank."""
    ranks = {r["rank"] for r in records}
    rank = sorted(ranks)[0]
    pre, post, order = {}, {}, []
    for record in records:
        if record["rank"] != rank:
            continue
        key = tuple(record["sequences"])
        if key not in pre and key not in post:
            order.append(key)
        bucket = pre if record["phase"] == "pre" else post
        bucket[key] = {s["span"]: s["hash"] for s in record["spans"]}
    groups = {}
    for record in records:
        if record["rank"] == rank:
            for s in record["spans"]:
                groups[s["span"]] = (s["group"], s["nbytes"])
    return [(i, key, pre.get(key, {}), post.get(key, {})) for i, key in enumerate(order)], groups, rank


def report(path: Path, outputs=None) -> int:
    records = load(path)
    rows, groups, rank = turns(records)
    if not rows:
        print("no snapshots", file=sys.stderr)
        return 1
    print(f"# rank {rank}, {len(rows)} turns, {len(groups)} allocations")

    by_group = defaultdict(list)
    for span, (group, nbytes) in groups.items():
        by_group[group].append(span)
    print("# allocations by group: " + ", ".join(f"{g}={len(v)}" for g, v in sorted(by_group.items())))

    # ---- 1. the residue set, per group
    residue = defaultdict(list)
    rewritten = defaultdict(list)
    for span, (group, _n) in sorted(groups.items()):
        hashes = [row[2].get(span) for row in rows]
        if len(set(hashes)) == 1:
            rewritten[group].append(span)
        else:
            residue[group].append(span)
    print("\n## residue set (pre-hashes that differ across turns), by group")
    for group in sorted(set(residue) | set(rewritten)):
        print(
            f"   {group:<9} residue {len(residue[group]):>4}  rewritten {len(rewritten[group]):>4}"
        )
    finding = sorted(set(residue.get("scratch", [])))
    print(
        f"\n## THE FINDING: {len(finding)} scratch span(s) hold a previous request's bytes"
        + (f": {finding[:20]}" if finding else " -- an EMPTY scratch residue, which is the static audit's "
           "prediction, not a failure to find anything")
    )

    # ---- 2. is it state at all?
    # group the turns by their pre-hash vector; if one group of identical pre-states produced more than one
    # distinct continuation, no stale read explains the difference.
    if outputs:
        seen = defaultdict(set)
        for index, _key, pre, _post in rows:
            signature = tuple(sorted(pre.items()))
            if index < len(outputs):
                seen[signature].add(tuple(outputs[index]))
        split = [s for s in seen.values() if len(s) > 1]
        print(
            f"\n## IS IT STATE? {len(split)} pre-state signature(s) produced more than one continuation."
            + (
                "\n   THAT is the answer: identical pre-state, different output -- no stale read explains it, "
                "and the hunt moves to device nondeterminism."
                if split
                else "\n   Every identical pre-state produced one continuation, so the residue DOES explain the "
                "divergence."
            )
        )
    else:
        print(
            "\n## IS IT STATE? not evaluated -- pass the per-turn continuations to `report(outputs=[...])`."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(report(Path(sys.argv[1])))
