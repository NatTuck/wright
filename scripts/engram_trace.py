#!/usr/bin/env python3
"""Read the Engram trace of a boot (`RESIN_DS41_ENGRAM_LOG`): the two questions it exists to answer.

    RESIN_DS41_ENGRAM_LOG=/tmp/run/engram resin_models_gaudi.deepseek_v41.runner ...
    python3 scripts/engram_trace.py /tmp/run/engram

The native executor appends one line a `before`, `seen` or verify step to `<path>.rank<R>` (the runner
names the file per rank, because a four-rank boot's stderr cannot be attributed). This reads those files
and answers, in one line each:

  1. **Do the ranks agree on every verify step's committed positions?** A rank's positions are
     `starts + counts`, computed from *that rank's own* samples and drafts. Two ranks that disagree have
     diverged, and the next step whose positions come from the plan rather than the device feedback
     (`engine.rs::continuation_plan` is conservative; a fresh step is exact) is where a follower's Engram
     record stops reaching the driver's position. This is the surviving explanation of the run-1660
     assertion, so **agreement kills it** and a disagreement names the step and both values.

  2. **Was any `before` answered by `restore` for a sequence that already had a record?** A restore is
     legitimate only for a sequence with no record at all (a prefix hit, or a sequence's first step).
     One that had a record and was asked for a position its record does not reach is the
     desynchronisation itself; it is invisible 127 times in 128 because a page-aligned position lets
     `restore` answer from a block tail instead of asserting, and the Engram hash then reads the wrong
     tokens for the rest of the run.

Exit code 0 when both are clean, 1 when either is not, so a harness can gate on it.

Line grammar (space separated, `key=value`; `-` is absent):

    before site=decode|prefill|speculate seq= pos0= from= rec_start= rec_end= served=record|restore \
           after_start= after_end= n= first= blocks= ok=true|false
    seen seq= pos0= len= rec_start= rec_end= ok=
    verify seq= starts= counts= accepted= committed=          (comma-separated lists, one entry a row)
"""

from __future__ import annotations

import collections
import glob
import sys
from pathlib import Path


def fields(line: str) -> tuple[str, dict[str, str]]:
    parts = line.split()
    return parts[0], dict(item.split("=", 1) for item in parts[1:] if "=" in item)


def read(path: str) -> dict[int, list[str]]:
    """rank -> its lines, from `<base>.rank<R>` (or a directory holding them)."""
    base = Path(path)
    files = sorted(glob.glob(f"{base}.rank*")) if not base.is_dir() else sorted(base.glob("*rank*"))
    if not files:
        raise SystemExit(f"no trace files: {base}.rank* (was RESIN_DS41_ENGRAM_LOG set?)")
    ranks: dict[int, list[str]] = {}
    for name in files:
        rank = int(str(name).rsplit(".rank", 1)[1])
        ranks[rank] = [line for line in Path(name).read_text().splitlines() if line.strip()]
    return ranks


def restores(ranks: dict[int, list[str]]) -> tuple[list, list, list]:
    """(late, failed, cold): restores for a sequence that had a record, failed calls, cold starts.

    A call can be in two lists: the boot's own error line is a restore that HAD a record (the
    desynchronisation) *and* failed (because the position was not page-aligned).
    """
    late, failed, cold = [], [], []
    for rank, lines in ranks.items():
        for at, line in enumerate(lines):
            kind, f = fields(line)
            if kind != "before":
                continue
            if f["served"] == "restore":
                (cold if f["rec_start"] == "-" else late).append((rank, at, f))
            if f["ok"] != "true":
                failed.append((rank, at, f))
    return late, failed, cold


def verify_agreement(ranks: dict[int, list[str]]) -> tuple[int, list[str]]:
    """(verify steps compared, disagreements). Ranks are aligned by verify-step index."""
    rows = {
        rank: [fields(line)[1] for line in lines if line.startswith("verify ")]
        for rank, lines in ranks.items()
    }
    counts = {rank: len(seq) for rank, seq in rows.items()}
    notes = []
    if len(set(counts.values())) > 1:
        notes.append(
            "the ranks ran a different NUMBER of verify steps (a different draft decision, or one rank "
            f"stopped): {counts}"
        )
    first = min(counts.values(), default=0)
    for i in range(first):
        seen = {rank: seq[i].get("committed", "?") for rank, seq in rows.items()}
        if len(set(seen.values())) > 1:
            notes.append(f"verify step {i}: committed positions disagree: {seen}")
            # the first disagreement is the one that matters; more are the same story
            break
    return first, notes


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        raise SystemExit(__doc__)
    ranks = read(argv[1])
    late, failed, cold = restores(ranks)
    steps, notes = verify_agreement(ranks)

    order = sorted(ranks)
    print(
        f"RESULT: ranks {order}, {len(ranks)} files; verify steps compared {steps}; "
        f"restores: cold {len(cold)} (legitimate), LATE {len(late)}, FAILED {len(failed)}; "
        f"verify positions {'DISAGREE' if notes else 'AGREE'}"
    )

    if notes:
        for note in notes:
            print(f"  DISAGREE {note}")

    if late:
        print(
            "\nA `before` that had a record and was asked for a position it does not reach. This is the "
            "desynchronisation: the caller supplied a position the sequence never committed to."
        )
        for rank, at, f in late[:20]:
            print(
                f"  rank {rank} line {at}: site={f['site']} seq={f['seq']} pos0={f['pos0']} "
                f"from={f['from']} record=[{f['rec_start']},{f['rec_end']}] "
                f"after=[{f['after_start']},{f['after_end']}] first={f['first']} blocks={f['blocks']}"
            )
        if len(late) > 20:
            print(f"  ... {len(late) - 20} more")

    if failed:
        print("\nA `before` that FAILED -- this is the boot's own error line, with its call site:")
        for rank, at, f in failed[:20]:
            print(
                f"  rank {rank} line {at}: site={f['site']} seq={f['seq']} pos0={f['pos0']} "
                f"from={f['from']} record=[{f['rec_start']},{f['rec_end']}] "
                f"first={f['first']} blocks={f['blocks']} n={f['n']}"
            )
        print(
            "\nRead `first` and `blocks` against pos0: `restore` needs pos0 % 128 == 0 and a block before "
            "it in the window table. `record=[-,-]` means the sequence had NO record (a cold start, or a "
            "release) and the position was not page-aligned."
        )

    if not notes and not late and not failed:
        print(
            "  the ranks agreed on every verify step and no `before` was answered by `restore` for a "
            "sequence that had a record: the per-rank position divergence is REFUTED for this boot"
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
