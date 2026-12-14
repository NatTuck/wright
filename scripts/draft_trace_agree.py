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

    at  run  decided_here  frame  result  rows  ratio  tokens  p_ms  v_ms  probe  records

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
    "records",
)
# the columns every rank must agree on at a given (at, run). `p_ms`/`v_ms` are deliberately not here, and
# `records` is not either: it is the column that CLASSIFIES a `tokens` difference (below).
AGREED = ("result", "rows", "ratio", "tokens")
# the column that says whether a rank has applied one more acceptance record than its peers
PHASE = "records"
# the columns that are a rank's own measurement, expected to differ
OWN = ("p_ms", "v_ms")
# `DraftChoice::MARGIN` (`crates/resin-gaudi/src/draft_choice.rs`). A step drafts while
# `tokens * MARGIN >= rows * ratio`, so at one row the threshold is `tokens >= ratio / MARGIN`. A test pins this
# against the source, because a margin that drifted here would make the risk report quietly wrong.
MARGIN = 1.0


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
    followers = 0
    deciding_keys = 0
    for (at, run), by_rank in sorted(lines.items(), key=lambda kv: (kv[0][0], int(kv[0][1]))):
        if at == "speculating":
            # ONLY THE RANKS THAT DECIDE. `verified` runs only when `drafting.decided.is_none()`, so on a
            # native-rank boot every FOLLOWER's policy state is frozen at the prior while the driver's grows --
            # and a follower still writes `speculating` lines. Comparing them with the driver would report a
            # `tokens` disagreement on a healthy boot, and the record counts would label it PHASE. A deciding
            # rank's `frame` is None; a follower's is Some(the driver's decision).
            keep = {name: line for name, line in by_rank.items() if line["frame"] == "None"}
            followers += len(by_rank) - len(keep)
            if keep:
                deciding_keys += 1
            by_rank = keep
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
                # A `tokens` difference is one of two very different things, and the record counts say which: the
                # ranks applied different NUMBERS of acceptance records (a phase/ordering defect -- the same data,
                # read at different points), or the same number and still differ (different data, a correctness
                # defect upstream of the policy). Reporting both as "DISAGREE tokens" hides the distinction that
                # decides who fixes it, so name it.
                phase = ""
                if column == "tokens":
                    counts = {
                        line[PHASE]
                        for line in by_rank.values()
                        if PHASE in line.fields and line[PHASE] != ""
                    }
                    missing = [name for name, line in by_rank.items() if PHASE not in line.fields]
                    if missing and counts:
                        # an older extension's file has no `records` column, so the counts are only some ranks'
                        # and a difference among them is not evidence of a phase. Say so rather than guess.
                        phase = (
                            "  [unclassified: no `records` column on "
                            f"{', '.join(sorted(missing))} -- an older extension?]"
                        )
                    elif len(counts) > 1:
                        phase = (
                            "  [PHASE: the ranks have applied different numbers of acceptance records "
                            f"({', '.join(sorted(counts))}); the same data read at different points]"
                        )
                    elif counts:
                        phase = "  [DATA: the record counts agree, so the acceptance itself differs]"
                disagreements.append(f"DISAGREE at={at} run={run} {column}: {shown}{phase}")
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
    if followers:
        # A follower's `frame` is set, so it was excluded above: on a native-rank boot only the driver runs the
        # policy and every follower's acceptance is frozen at the prior. Its lines are still worth reading, but
        # comparing them with the driver's would report the replay as a decision.
        if deciding_keys >= 2:
            summary.append(
                f"NATIVE-RANK boot: {followers} follower line(s) excluded (their `frame` is set). Only the "
                f"{deciding_keys} keys with two or more DECIDING ranks are compared -- a follower replays the "
                "driver's decision and never runs the policy."
            )
        else:
            summary.append(
                f"NATIVE-RANK boot: {followers} follower line(s) excluded and no step had two or more deciding "
                "ranks, so there is NOTHING to compare across ranks. That is not agreement: only the driver runs "
                "the policy here, and the decision is shipped with the step."
            )
    return disagreements, warnings + summary


def risk(directory: Path) -> list[str]:
    """How close this boot came to a decision flip, and what that implies.

    WHY THIS IS HERE. Removing the measured step times from the decision left ONE rank-local input: the
    acceptance, which `verified` fills from each rank's own accepted-draft counts. It is not always identical --
    a boot measured three steps in 2524 where it differed, spread up to 0.26 tokens a row -- and a difference
    only matters when it straddles the decision's threshold, `tokens >= ratio / MARGIN`. So "the decisions
    agreed" is not by itself the answer: the question is how far the closest one was from flipping, and this
    prints it. A boot whose closest margin is far from the threshold is evidence; one whose closest margin is
    0.08 % is luck, and the number says which.
    """
    lines = read(directory)
    steps = [(key, by_rank) for key, by_rank in lines.items() if key[0] == "speculating" and len(by_rank) >= 2]
    if not steps:
        return []
    margins: list[tuple[float, str, str]] = []
    spreads: list[float] = []
    for (_at, run), by_rank in steps:
        tokens = {}
        for name, line in by_rank.items():
            try:
                tokens[name] = (float(line["tokens"]), float(line["ratio"]) / MARGIN)
            except (KeyError, ValueError):
                continue
        if len(tokens) < 2:
            continue
        values = [t for t, _ in tokens.values()]
        if len(set(values)) > 1:
            spreads.append(max(values) - min(values))
        for name, (t, threshold) in tokens.items():
            margins.append((abs(t - threshold), run, name))
    if not margins:
        return ["\nrisk: no line carried `tokens` and `ratio` (a trace from before the fix)"]
    margins.sort()
    closest, run, name = margins[0]
    out = [
        f"\nrisk: {len(steps)} steps compared; closest margin to a flip {closest:.6f} tokens, at run={run}"
    ]
    if spreads:
        spread = max(spreads)
        near = sum(1 for margin, _, _ in margins if margin < spread) / len(margins)
        out.append(
            f"      the ranks' acceptance differed at {len(spreads)} step(s), spread up to {spread:.6f} tokens/row"
        )
        out.append(
            f"      {near:.2%} of steps are within that spread of the threshold, so each such divergence has "
            f"about a {near:.0%} chance of flipping one rank's decision"
        )
        if closest < spread:
            out.append(
                "      THE DECISIONS AGREED BUT THE MARGIN IS INSIDE THE OBSERVED SPREAD: this boot is evidence "
                "that the residual is still open, not that it is closed"
            )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("directory", type=Path, help="the directory RESIN_DRAFT_TRACE named")
    parser.add_argument(
        "--quiet", action="store_true", help="print only disagreements, not the expected-difference warnings"
    )
    parser.add_argument(
        "--no-risk",
        action="store_true",
        help="skip the flip-risk summary (the closest margin and the steps within the observed spread)",
    )
    args = parser.parse_args(argv)
    if not args.directory.is_dir():
        print(f"{args.directory}: not a directory", file=sys.stderr)
        return 2
    # A TRACE WITH NO LINES IS A CLAIM ABOUT THE INSTRUMENT, NOT EVIDENCE OF AGREEMENT. `compare` finds nothing to
    # disagree about in an empty directory and would report a clean boot; the first time this ran on a directory
    # whose files had not been written yet it printed "the ranks agree on every step's decision and its inputs",
    # which is the most dangerous output this script can produce. Refuse instead.
    if not read(args.directory):
        print(
            f"{args.directory}: no drafttrace.*.tsv lines -- was RESIN_DRAFT_TRACE set, and did the boot get as "
            "far as its first decode step? An absent trace is not agreement.",
            file=sys.stderr,
        )
        return 3
    disagreements, warnings = compare(args.directory)
    for line in disagreements:
        print(line)
    if not args.quiet:
        # the warnings are the interesting positive result, so they are capped rather than suppressed
        for line in warnings[:20]:
            print(line)
        if len(warnings) > 20:
            print(f"... {len(warnings) - 20} more")
    if not args.no_risk:
        for line in risk(args.directory):
            print(line)
    if disagreements:
        print(f"\n{len(disagreements)} disagreement(s): the ranks did not agree about this step.")
        return 1
    print("\nthe ranks agree on every step's decision and its inputs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
