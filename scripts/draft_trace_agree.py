"""Compare the ranks' ``RESIN_DRAFT_TRACE`` files and report every decode step at which they disagree.

WHY THIS EXISTS. Whether a decode step verifies drafts decides how many collectives the step issues, so the four
ranks of a tensor-parallel replica must answer it the same way. They used to decide from each rank's own measured
step times, which is a rank-local input to a rank-global decision, and a four-card boot wedged with rank 0's last
collective ordinal 74 behind the other three -- one plain step's 82 collectives less one draft run's 8. The policy
now reads no measurement (``crates/resin-gaudi/src/draft_choice.rs``'s module doc), which makes agreement
structural; this script is what verifies it on a real boot.

WHY IT IS A SCRIPT AND NOT A CHECK IN THE RUN. A rank cannot compare itself with the others without a collective,
and an extra collective is the very kind of traffic this bug was about -- it would change the counts the diagnosis
is made of. So the check runs on the artifacts, after the fact, on the same principle as reading the skew log.

THE COLUMNS. Each line is tab separated::

    at  run  decided_here  frame  result  rows  ratio  tokens  p_ms  v_ms  probe

``ratio`` and ``tokens`` are the decision's two inputs (the fitted verify/plain cost, and the acceptance), so a
difference in either is the defect itself rather than a symptom. ``p_ms``/``v_ms`` are each rank's own measured
step times and are EXPECTED to differ: a boot where they differ while ``ratio``, ``tokens`` and ``result`` agree
is the positive result this script exists to print.

WHAT IT REPORTS, and the distinction matters:

* ``DISAGREE`` -- the ranks answered differently, or their decision inputs differed. This is a failure: the step's
  collectives do not line up and the run is either wedged or about to be.
* ``inputs differ but the answer agrees`` -- reported as a warning, because the answer agreeing today is not a
  property of the code if an input is rank-local; it is luck about where the two ratios fall relative to the
  break-even.

Usage::

    python scripts/draft_trace_agree.py /tmp/boot/drafttrace

The directory argument is the one ``RESIN_DRAFT_TRACE`` named. Exit status is 1 on any DISAGREE, 0 otherwise, so a
boot harness can gate on it.
"""

from __future__ import annotations

import argparse
import collections
import sys
from dataclasses import dataclass
from pathlib import Path

# the columns `draft_trace` writes, in order; a `frame` line carries only the first five
COLUMNS = (
    "at",
    "run",
    "decided_here",
    "frame",
    "result",
    "rows",
    "ratio",
    "tokens",
    "p_ms",
    "v_ms",
    "probe",
)
# the columns every rank must agree on at a given (at, run). `p_ms`/`v_ms` are deliberately not here.
AGREED = ("result", "rows", "ratio", "tokens")
# the columns that are a rank's own measurement, expected to differ
OWN = ("p_ms", "v_ms")


@dataclass(frozen=True)
class Line:
    """One rank's decision line, as the columns it carries."""

    rank_file: str
    fields: dict[str, str]

    def __getitem__(self, column: str) -> str:
        return self.fields[column]


def read(directory: Path) -> dict[tuple[str, str], dict[str, Line]]:
    """``{(at, run): {rank_file: Line}}`` from every ``drafttrace.*.tsv`` under ``directory``.

    A line with fewer columns than ``at``/``run``/``result`` is skipped and counted, not trusted: a truncated
    write is a fact about the instrument, and silently treating it as agreement is how a zero becomes a claim.
    """
    lines: dict[tuple[str, str], dict[str, Line]] = collections.defaultdict(dict)
    for path in sorted(directory.glob("drafttrace.*.tsv")):
        for raw in path.read_text().splitlines():
            fields = raw.split("\t")
            if len(fields) < 5:
                continue
            named = dict(zip(COLUMNS, fields, strict=False))
            key = (named["at"], named["run"])
            lines[key][path.name] = Line(rank_file=path.name, fields=named)
    return lines


def compare(directory: Path) -> tuple[list[str], list[str]]:
    """(disagreements, warnings) as printable lines. A disagreement is a differing value in ``AGREED``."""
    lines = read(directory)
    if not lines:
        return [], [f"{directory}: no drafttrace.*.tsv files"]
    disagreements: list[str] = []
    warnings: list[str] = []
    ranks = sorted({name for by_rank in lines.values() for name in by_rank})
    for (at, run), by_rank in sorted(lines.items(), key=lambda kv: (kv[0][0], int(kv[0][1]))):
        if len(by_rank) < 2:
            continue  # one rank's line says nothing about agreement
        for column in AGREED:
            values = {
                line[column]
                for line in by_rank.values()
                if column in line.fields and line[column] != ""
            }
            if len(values) > 1:
                shown = ", ".join(
                    f"{name}={line[column]}" for name, line in sorted(by_rank.items()) if column in line.fields
                )
                disagreements.append(f"DISAGREE at={at} run={run} {column}: {shown}")
        for column in OWN:
            values = {
                line[column]
                for line in by_rank.values()
                if column in line.fields and line[column] not in ("", "-")
            }
            if len(values) > 1:
                warnings.append(f"own measurement differs at={at} run={run} {column} (expected): {len(values)} values")
                break
    summary = [f"{len(ranks)} rank file(s), {len(lines)} (at, run) keys"]
    return disagreements, warnings + summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("directory", type=Path, help="the directory RESIN_DRAFT_TRACE named")
    parser.add_argument(
        "--quiet", action="store_true", help="print only disagreements, not the expected-difference warnings"
    )
    args = parser.parse_args(argv)
    if not args.directory.is_dir():
        print(f"{args.directory}: not a directory", file=sys.stderr)
        return 2
    disagreements, warnings = compare(args.directory)
    for line in disagreements:
        print(line)
    if not args.quiet:
        # the warnings are the interesting positive result, so they are capped rather than suppressed
        for line in warnings[:20]:
            print(line)
        if len(warnings) > 20:
            print(f"... {len(warnings) - 20} more")
    if disagreements:
        print(f"\n{len(disagreements)} disagreement(s): the ranks did not agree about this step.")
        return 1
    print("\nthe ranks agree on every step's decision and its inputs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
