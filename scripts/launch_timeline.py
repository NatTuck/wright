"""The launch timeline: every recipe launch with its name, from ``RESIN_LAUNCH_LOG``.

``runtime.cpp`` writes one 16-byte record per launch straight into a memory-mapped file —
``<dir>/launches.<pid>.bin``: a 48-byte header (magic, version, record size, ns-per-tick, origin, capacity,
origin_ns — version 2; version 1 was 40 bytes with no monotonic anchor) then ``capacity`` records of
``(ticks u64, recipe u32, pad u32)``. Writing into the mapping rather than buffering for a dump is deliberate: a
bench worker leaves through ``os._exit``, which skips ``atexit``, and a crash would lose the run — mapped pages
are already the file.

Per launch the cost is a TSC read and one 16-byte store: no sync, no device query, no allocation, no lock, no
syscall. That is the difference from ``RESIN_STEP_PROF``, which syncs after every launch and so destroys the
overlap a timeline exists to show.

What it answers: per recipe, when it launched and how often; and where the *host* stopped launching. A gap
between consecutive launches is host time the device was not being fed (a fill, a D2H wait, an allocator),
which the bench's ``step_seconds`` folds into the step and cannot separate.

``--skew-dir DIR`` also merges the collective log (``RESIN_CCLSKEW_DIR`` → ``skew.<pid>.tsv``, one row a
collective: ordinal, CLOCK_MONOTONIC ns, module, kind, plus a ``flush`` row per ``rg_ccl_flush``). Its ns
convert to this log's as ``skew_ns - origin_ns`` — the monotonic anchor the version-2 header carries — so a gap
can name the collective that sat inside it. Collectives have no device duration here (host issue time, like a
launch); device time is the profiler's business (``scripts/trace_union.py``). Two instruments, two questions.

usage: launch_timeline.py DIR [--rank PID] [--top N] [--gap-us US] [--skew-dir DIR] [--json OUT.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from scripts.span_floors import TPC_BYTES_PER_S, derivation, family, floor


@dataclass
class SpanRow:
    """One span's line in the cadence table: measured host cadence, and the declared floor for reference."""

    group: str
    launches: int
    period_ms: float
    bytes: float | None = None
    regime: str | None = None
    floor_ms: float | None = None
    ratio: float | None = None
    gbs: float | None = None


HEADER = struct.Struct("<8sIIdQQ")
"""Version 1: magic, version, entry, ns_per_tick, origin, capacity (40 bytes)."""
HEADER_V2 = struct.Struct("<8sIIdQQQ")
"""Version 2: the same plus ``origin_ns`` — CLOCK_MONOTONIC ns at ``origin``, the anchor a CLOCK_MONOTONIC
log (the CCLSKEW collective log) converts through: ``skew_ns - origin_ns`` is this log's ns."""
RECORD = struct.Struct("<QII")
MAGIC = b"RGLAUNCH"


def read(path: Path) -> tuple[list[tuple[float, int, str]], dict]:
    """``(ns, recipe, name)`` per launch in order, plus the header, from one ``launches.<pid>.bin``."""
    blob = path.read_bytes()
    if len(blob) < HEADER.size:
        raise SystemExit(f"{path}: not a launch log ({len(blob)} bytes, header is {HEADER.size})")
    magic, version, entry, ns_per_tick, origin, capacity = HEADER.unpack_from(blob, 0)
    if magic != MAGIC:
        raise SystemExit(f"{path}: not a launch log (magic {magic!r})")
    if version not in (1, 2) or entry != RECORD.size:
        raise SystemExit(
            f"{path}: version {version} / record {entry} bytes, expected 1 or 2 / {RECORD.size}"
        )
    origin_ns = None
    head = HEADER.size
    if version == 2:
        if len(blob) < HEADER_V2.size:
            raise SystemExit(f"{path}: version 2 log shorter than its {HEADER_V2.size}-byte header")
        origin_ns = HEADER_V2.unpack_from(blob, 0)[6]
        head = HEADER_V2.size
    names = names_for(path)
    out = []
    at = head
    for _ in range(capacity):
        if at + RECORD.size > len(blob):
            break
        ticks, ri, _pad = RECORD.unpack_from(blob, at)
        at += RECORD.size
        if ticks == 0:
            break  # records are written in order and never cleared, so the first zero ends the log
        # relative to the header's `origin`: the same epoch `origin_ns` anchors on the monotonic clock, so a
        # skew row's `ns - origin_ns` lands in this list's own units
        out.append(((ticks - origin) * ns_per_tick, ri, names.get(ri, f"recipe-{ri}")))
    return out, {
        "version": version,
        "ns_per_tick": ns_per_tick,
        "capacity": capacity,
        "written": len(out),
        "origin": origin,
        "origin_ns": origin_ns,
    }


def read_skew(path: Path, origin_ns: int) -> list[tuple[float, int, str]]:
    """``(ns, -1, "ccl:<kind>")`` per row of a ``skew.<pid>.tsv``, in this log's ns: ``skew_ns - origin_ns``.

    The skew log is written by ``runtime.cpp``'s ``skew_note``: ``ordinal<TAB>monotonic_ns<TAB>module<TAB>kind``
    per collective, plus a ``flush`` row per ``rg_ccl_flush`` (its ordinal is the collective count so far, not a
    collective of its own, so an ordinal is not unique in the file). Its ns are absolute CLOCK_MONOTONIC, which is
    why the header's ``origin_ns`` is the anchor: without it the two logs share no clock and cannot be merged.

    Rows before the launch log's origin (a collective issued before the log started, or a skew file from another
    process) are dropped and counted: a negative ns would otherwise read as one enormous host gap and poison the
    per-kind cadence. A file with lines but none parsed as four columns is refused by name rather than merged as
    zero rows ("merged: 0 rows" reads as "no collectives").
    """
    out: list[tuple[float, int, str]] = []
    before = 0
    malformed = 0
    lines = [line for line in path.read_text().splitlines() if line]
    for line in lines:
        parts = line.split("\t")
        if len(parts) < 4:
            malformed += 1
            continue
        ns = int(parts[1]) - origin_ns
        if ns < 0:
            before += 1
            continue
        out.append((float(ns), -1, f"ccl:{parts[3]}"))
    if lines and not out and not before:
        raise SystemExit(
            f"{path}: {len(lines)} lines, none in the 4-column `ordinal<TAB>ns<TAB>module<TAB>kind` form"
            " (a pre-fc352f0 skew file has three columns and no kind)"
        )
    if before:
        print(f"  skew: {before} rows before the launch log's origin, not on this timeline")
    if malformed:
        print(f"  skew: {malformed} malformed lines skipped")
    return out


def names_for(path: Path) -> dict[int, str]:
    """``recipe -> name`` from the ``names.<pid>.tsv`` the device writes beside the log, if present."""
    side = path.with_name(path.name.replace("launches.", "names.").replace(".bin", ".tsv"))
    names: dict[int, str] = {}
    if not side.exists():
        return names
    for line in side.read_text().splitlines():
        if not line or line[0] == "#":
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            names[int(parts[0])] = parts[1]
    return names


def spans(rows: list[tuple[float, int, str]], t0: float, args) -> None:
    """Every span against its declared floor, ranked by how far above it the span runs.

    Two span kinds, because a launch log holds host timestamps and nothing else:

    * **per family**: the *median period* between consecutive launches of that family, against the bytes one
      launch must move. A family launched once per layer then reports the layer period, which is its cost.
      The median is what makes this robust: the handful of ~780 ms between-sample holes in a bench run cannot
      move it, and they are reported separately as gaps.
    * **window** (``--between START END``): an explicit multi-launch span, from the first launch whose name
      contains START to the first after it whose name contains END. Its floor is the sum of every launch's
      own floor inside the window, so a 100-launch chunk is judged as a whole.

    **What these numbers are, and are not.** The log holds *host* timestamps, so a period is host cadence and
    a window is host elapsed time. Within a step the host races ahead of the device (it issues a chunk's ~100
    launches in ~130 ms while the device takes ~390 ms to run them) and then blocks at the next step's first
    launch, which is the ~780 ms holes. So a host window is **not** a device span and must not be divided into
    a device byte floor: the ratio would flatter the span by however far the host ran ahead. The floors are
    printed as a reference, and the ratio is printed only for the *gap* spans (host work with a host floor),
    never for a device span.

    **Launches only.** With ``--skew-dir`` the merged timeline also carries ``ccl:`` rows; those are collectives
    (no floor, not a launch) and are excluded here and from ``--between`` windows, so the span table and the
    window's launch counts stay what they claim to be. The gap list is the one place the merged rows are used.
    """
    rows = [row for row in rows if not row[2].startswith("ccl:")]
    per: dict[str, list[float]] = defaultdict(list)
    for ns, _, name in rows:
        per[family(name) if args.spans == "family" else name].append(ns / 1e6)

    table: list[SpanRow] = []
    for group, times in per.items():
        times.sort()
        periods = [b - a for a, b in zip(times, times[1:])]
        period = statistics.median(periods) if periods else 0.0
        row = SpanRow(group=group, launches=len(times), period_ms=period)
        declared = floor(group)
        if declared is not None:
            per_launch, regime, rate = declared
            row.bytes = per_launch
            row.regime = regime
            row.floor_ms = per_launch / rate * 1e3
            row.ratio = period / row.floor_ms if row.floor_ms > 0 else None
            row.gbs = per_launch / (period / 1e3) / 1e9 if period > 0 else None
        table.append(row)

    table.sort(key=lambda r: -r.launches)

    print("\nhost cadence per span (host timestamps: NOT device time, so no ratio against a device floor):")
    print(f"{'period ms':>10} {'launches':>9} {'MB/launch':>10} {'floor ms':>9}  span")
    for r in table[: args.top_spans]:
        mb = "-" if r.bytes is None else f"{r.bytes / 1e6:.3f}"
        fl = "-" if r.floor_ms is None else f"{r.floor_ms:.4f}"
        note = "" if r.floor_ms is not None else f"   [{derivation(r.group)}]"
        print(f"{r.period_ms:10.3f} {r.launches:9d} {mb:>10} {fl:>9}  {r.group}{note}")

    for start, end in args.between:
        window(rows, t0, start, end)


def window(rows: list[tuple[float, int, str]], t0: float, start: str, end: str) -> None:
    """One multi-launch span: first launch containing ``start`` to the first following one containing ``end``."""
    first = next((i for i, (_, _, n) in enumerate(rows) if start in n), None)
    if first is None:
        print(f"\nwindow {start!r}..{end!r}: no launch matches {start!r}")
        return
    last = next((i for i in range(first, len(rows)) if end in rows[i][2]), None)
    if last is None:
        print(f"\nwindow {start!r}..{end!r}: no launch matches {end!r} after the start")
        return
    launches = rows[first : last + 1]
    measured_ms = (rows[last][0] - rows[first][0]) / 1e6
    moved = 0.0
    unfloored = 0
    for _, _, name in launches:
        declared = floor(name)
        if declared is None:
            unfloored += 1
        else:
            moved += declared[0]
    floor_ms = moved / TPC_BYTES_PER_S * 1e3
    print(
        f"\nwindow {start!r}..{end!r}: {len(launches)} launches, {measured_ms:.1f} ms of HOST elapsed "
        f"({unfloored} launches with no floor declared)"
    )
    print(
        f"  its launches declare {moved / 1e6:.1f} MB, a {floor_ms:.2f} ms device floor at the full envelope."
        f"  Host elapsed is not device time, so this is not a ratio: it says how far the host ran ahead."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rank", type=int, help="the pid to report (default: the most launches)")
    parser.add_argument("--top", type=int, default=25, help="recipes to list")
    parser.add_argument("--gap-us", type=float, default=200.0, help="report host gaps at least this long")
    parser.add_argument(
        "--skew-dir",
        type=Path,
        help="also merge the collective log (RESIN_CCLSKEW_DIR -> skew.<pid>.tsv) through the header's "
        "monotonic anchor: gaps can then name the collective that sat inside them",
    )
    parser.add_argument(
        "--spans",
        choices=("family", "recipe"),
        help="also compare spans against their declared floors (scripts/span_floors.py)",
    )
    parser.add_argument("--top-spans", type=int, default=20, help="spans to list")
    parser.add_argument(
        "--between",
        nargs=2,
        action="append",
        default=[],
        metavar=("START", "END"),
        help="also measure one multi-launch span, from the first launch whose name contains START to the "
        "first following one containing END (repeatable)",
    )
    parser.add_argument("--json", type=Path, help="also write the table here")
    args = parser.parse_args()

    files = sorted(args.directory.glob("launches.*.bin"))
    if not files:
        raise SystemExit(f"no launches.*.bin in {args.directory}")
    per_file = {}
    headers = {}
    for path in files:
        rows, header = read(path)
        per_file[int(path.stem.split(".")[1])] = rows
        headers[int(path.stem.split(".")[1])] = header
    pid = args.rank if args.rank is not None else max(per_file, key=lambda k: len(per_file[k]))
    rows = per_file[pid]
    if not rows:
        raise SystemExit(f"{pid}: no launches")
    t0 = rows[0][0]
    end = rows[-1][0]
    span = (end - t0) / 1e9
    rate = f"{len(rows) / span:.0f} launches/s" if span > 0 else "a single launch"
    print(
        f"pid {pid}: {len(rows)} launches over {span:.3f} s  ({rate})"
        f"   [{headers[pid]['ns_per_tick']:.4f} ns/tick, capacity {headers[pid]['capacity']}]"
    )
    if len(rows) == headers[pid]["capacity"]:
        print(
            f"  WARNING: the log is FULL ({headers[pid]['capacity']} records): records past the capacity are "
            "dropped, so the tail of this run is missing — raise RESIN_LAUNCH_LOG_CAPACITY"
        )
    ccl_rows: list[tuple[float, int, str]] = []
    if args.skew_dir is not None:
        skew = args.skew_dir / f"skew.{pid}.tsv"
        if not skew.exists():
            raise SystemExit(f"no skew.{pid}.tsv in {args.skew_dir} (pid {pid})")
        anchor = headers[pid]["origin_ns"]
        if anchor is None:
            raise SystemExit(
                f"{args.skew_dir}: this launch log is version {headers[pid]['version']} and carries no "
                "monotonic anchor (origin_ns), so its ns and the CLOCK_MONOTONIC skew log share no clock; "
                "re-run with the current runtime.cpp (launch-log version 2)"
            )
        ccl_rows = read_skew(skew, anchor)
    timeline = sorted(rows + ccl_rows, key=lambda row: row[0])
    if len(per_file) > 1:
        print(
            "  "
            + f"{len(per_file)} rank files: "
            + ", ".join(f"{k}:{len(v)}" for k, v in sorted(per_file.items()))
        )

    per_recipe: dict[str, list[float]] = defaultdict(list)
    for ns, _, name in rows:
        per_recipe[name].append((ns - t0) / 1e6)
    table = sorted(per_recipe.items(), key=lambda item: -len(item[1]))
    print(f"\n{'launches':>9} {'share':>7} {'ms/launch':>10}  recipe")
    for name, times in table[: args.top]:
        gap = (times[-1] - times[0]) / max(len(times) - 1, 1)
        print(f"{len(times):9d} {100 * len(times) / len(rows):6.1f}% {gap:10.3f}  {name}")
    if len(table) > args.top:
        rest = sum(len(t) for _, t in table[args.top :])
        print(f"{rest:9d} {100 * rest / len(rows):6.1f}%   (remaining {len(table) - args.top} recipes)")

    ccl_table: list[tuple[str, int, float]] = []
    if ccl_rows:
        per_kind: dict[str, list[float]] = defaultdict(list)
        for ns, _, name in ccl_rows:
            per_kind[name].append((ns - t0) / 1e6)
        print(
            f"\ncollectives from {args.skew_dir}/skew.{pid}.tsv, merged by origin_ns: {len(ccl_rows)} rows"
            "  (host issue time; no device duration here)"
        )
        print(f"{'count':>9} {'ms/row':>10}  kind")
        for name, times in sorted(per_kind.items(), key=lambda item: -len(item[1])):
            times.sort()
            period = (times[-1] - times[0]) / max(len(times) - 1, 1)
            ccl_table.append((name, len(times), period))
            print(f"{len(times):9d} {period:10.3f}  {name}")

    gaps = []
    for (a_ns, _, a_name), (b_ns, _, b_name) in zip(timeline, timeline[1:]):
        gap = (b_ns - a_ns) / 1000.0
        if gap >= args.gap_us:
            gaps.append((gap, (a_ns - t0) / 1e6, a_name, b_name))
    gaps.sort(key=lambda item: -item[0])
    print(f"\nhost gaps >= {args.gap_us:.0f} us: {len(gaps)}")
    for gap, at, a_name, b_name in gaps[:20]:
        print(f"  {gap:9.1f} us at {at:9.3f} ms   after {a_name[:44]:44} before {b_name[:44]}")

    if args.spans:
        spans(timeline, t0, args)

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "pid": pid,
                    "launches": len(rows),
                    "span_s": span,
                    "recipes": [
                        {
                            "name": name,
                            "launches": len(times),
                            "first_ms": times[0],
                            "last_ms": times[-1],
                        }
                        for name, times in table
                    ],
                    "collectives": [
                        {"kind": name, "count": count, "ms_each": period}
                        for name, count, period in ccl_table
                    ],
                    "gaps": [
                        {"us": gap, "at_ms": at, "after": a, "before": b}
                        for gap, at, a, b in gaps
                    ],
                },
                indent=1,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
