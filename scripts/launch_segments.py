"""Segment a launch log into PROGRAM RUNS, and report each one.

WHAT IT ANSWERS. A launch log (``RESIN_LAUNCH_LOG``) is a flat stream of launches with no run boundaries in it.
Every program run starts with its embed graph — ``_step_program`` and ``cp4_program`` both launch their embed
first — so an ``embed`` launch that does not follow another ``embed`` launch marks the start of a run. That is the
segmenter's whole rule, and the one exception it exists for: a **CP4 round launches two embeds back to back** (one
per slice), so an ``embed`` immediately after an ``embed`` continues the same segment instead of opening a new one.

Per segment it prints the launch count, the first/last ms relative to the first launch of the log, the span, the
**gap from the previous segment's end to this one's start** (the host tail between runs — the thing a timeline
exists to show), the number of collectives inside the segment when ``--skew-dir`` is given, the top three recipe
families, and the embed recipe name. Then a summary: the median span by embed name, and the launch count by family
over the whole log.

WHAT IT CANNOT SAY, stated because this project has paid for the distinction more than once:

* **These are HOST timestamps of the launch call, not device time.** A segment's span is how long the host spent
  issuing its launches; it is not how long the device ran them, and the two differ by the overlap the host has with
  the device. The device's own time comes from the profiler, not from this log.
* **The segmentation is a heuristic on a name.** It assumes every run begins with an embed launch and that no other
  recipe contains ``embed``. A run that never launched an embed would be folded into the previous segment.
* **The skew rows are arrival times too.** With ``--skew-dir`` the collective count per segment is exact (they are
  matched by time), but a collective's *completion* is not in either log.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from scripts.launch_timeline import read, read_skew
from scripts.span_floors import family

COLLECTIVE = "ccl:"


def is_embed(name: str) -> bool:
    return "embed" in name


def segments(rows: list[tuple[float, int, str]]) -> list[list[tuple[float, int, str]]]:
    """Split the launch stream into program runs.

    A new segment starts at an ``embed`` launch that is NOT preceded by an ``embed`` launch: the first row, or any
    embed after a non-embed. That keeps a CP4 round's two back-to-back embeds (one per slice) in ONE segment, which
    is the case the rule exists for.
    """
    out: list[list[tuple[float, int, str]]] = []
    current: list[tuple[float, int, str]] = []
    previous_was_embed = False
    for row in rows:
        embed = is_embed(row[2])
        if embed and not previous_was_embed and current:
            out.append(current)
            current = []
        current.append(row)
        previous_was_embed = embed
    if current:
        out.append(current)
    return out


def top_families(segment: list[tuple[float, int, str]], n: int = 3) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for _ns, _ri, name in segment:
        if name.startswith(COLLECTIVE):
            continue
        key = family(name)
        counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def embed_name(segment: list[tuple[float, int, str]]) -> str:
    for _ns, _ri, name in segment:
        if is_embed(name):
            return name
    return "(no embed)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rank", type=int, help="the pid to report (default: the most launches)")
    parser.add_argument("--top", type=int, default=3, help="families to list per segment")
    parser.add_argument(
        "--skew-dir",
        type=Path,
        help="also merge the collective log (RESIN_CCLSKEW_DIR -> skew.<pid>.tsv) through the header's "
        "monotonic anchor, and count the collectives in each segment",
    )
    parser.add_argument("--json", type=Path, help="also write the table here")
    args = parser.parse_args()

    files = sorted(args.directory.glob("launches.*.bin"))
    if not files:
        raise SystemExit(f"no launches.*.bin in {args.directory}")
    per_file: dict[int, list[tuple[float, int, str]]] = {}
    headers: dict[int, dict] = {}
    for path in files:
        pid = int(path.stem.split(".")[1])
        per_file[pid], headers[pid] = read(path)
    pid = args.rank if args.rank is not None else max(per_file, key=lambda k: len(per_file[k]))
    rows = per_file[pid]
    if not rows:
        raise SystemExit(f"{pid}: no launches")

    if args.skew_dir is not None:
        skew_path = args.skew_dir / f"skew.{pid}.tsv"
        if not skew_path.exists():
            raise SystemExit(f"{skew_path}: no skew log for pid {pid}")
        origin_ns = headers[pid].get("origin_ns")
        if origin_ns is None:
            raise SystemExit(
                f"{pid}: the launch log has no monotonic anchor (version 1); the skew log cannot be merged"
            )
        rows = sorted(rows + read_skew(skew_path, origin_ns), key=lambda r: r[0])

    parts = segments(rows)
    print(f"pid {pid}: {len(rows)} rows, {len(parts)} program run(s)")
    if not parts:
        print("no launches: nothing to segment")
        return

    report: list[dict[str, Any]] = []
    previous_end = None
    for index, part in enumerate(parts):
        launches = [r for r in part if not r[2].startswith(COLLECTIVE)]
        collectives = [r for r in part if r[2].startswith(COLLECTIVE)]
        if not launches:
            continue
        first = launches[0][0]
        last = launches[-1][0]
        gap_ms = None if previous_end is None else (first - previous_end) / 1e6
        entry = {
            "index": index,
            "embed": embed_name(launches),
            "launches": len(launches),
            "first_ms": first / 1e6,
            "last_ms": last / 1e6,
            "span_ms": (last - first) / 1e6,
            "gap_ms": gap_ms,
            "collectives": len(collectives) if args.skew_dir is not None else None,
            "top": [{"family": f, "count": c} for f, c in top_families(launches, args.top)],
        }
        report.append(entry)
        top = ", ".join(f"{f} x{c}" for f, c in top_families(launches, args.top))
        gap = "  -  " if gap_ms is None else f"{gap_ms:8.2f}"
        ccl = "" if args.skew_dir is None else f" ccl {len(collectives):4d} |"
        print(
            f"  [{index:3d}] {entry['embed']:<28} {len(launches):5d} launches | "
            f"{entry['first_ms']:10.2f} .. {entry['last_ms']:10.2f} ms | span {entry['span_ms']:9.2f} ms | "
            f"gap {gap} ms |{ccl} {top}"
        )
        previous_end = last

    print()
    print("median span by embed recipe:")
    by_embed: dict[str, list[float]] = {}
    for entry in report:
        by_embed.setdefault(entry["embed"], []).append(entry["span_ms"])
    for embed, spans in sorted(by_embed.items(), key=lambda kv: -len(kv[1])):
        print(f"  {embed:<28} n={len(spans):4d}  median {statistics.median(spans):9.2f} ms")

    totals: dict[str, int] = {}
    for _ns, _ri, name in rows:
        if name.startswith(COLLECTIVE):
            continue
        totals[family(name)] = totals.get(family(name), 0) + 1
    print()
    print(f"launches by family over the whole log ({sum(totals.values())}):")
    for fam, count in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[: args.top]:
        print(f"  {fam:<32} {count:6d}")

    if args.json is not None:
        args.json.write_text(
            json.dumps(
                {
                    "pid": pid,
                    "rows": len(rows),
                    "segments": report,
                    "median_span_by_embed": {e: statistics.median(s) for e, s in by_embed.items()},
                    "families": dict(sorted(totals.items(), key=lambda kv: -kv[1])),
                },
                indent=1,
            )
        )
        print(f"report -> {args.json}")


if __name__ == "__main__":
    main()
