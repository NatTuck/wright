#!/usr/bin/env python3
"""The last cheap H2D question: is the rate set by the ALLOCATION SPAN, not the copy size?

The two sweeps left one variable alive. Every fast arm copied into a freshly allocated buffer **of that size**
(4 MB -> 21.68, 16 MB -> 23.89 GB/s); every slow arm wrote into **one 178 MB allocation** even when each
individual copy was 16 MB (12 x 16 MB -> 9.81 GB/s, regardless of drain). If the span of the pinned/device
allocation is what the engine walks per copy, then the fix for the 178 MB table image is to segment it into
per-section allocations -- contained (the image is already named sections with offsets in `_Tables`) and worth
~21 ms of the 4k wall.

Three arms, same 178 MB total each, so only the allocation shape differs:

  one_alloc    1 x 178 MB pinned -> 1 x 178 MB device, 12 copies of 16 MB   (the slow arm, for the control)
  sep_alloc    12 x 16 MB pinned -> 12 x 16 MB device, 1 copy each          (the hypothesis)
  sep_alloc_1  same as sep_alloc but one 16 MB pair only, repeated 12x       (isolates reuse from span)

The verdict is one number: if `sep_alloc` is ~24 GB/s the span hypothesis holds and the production fix is
per-section host buffers; if it is ~10 GB/s the hypothesis dies with the other two and the driver really does
deliver 9.7 GB/s for a 178 MB working set, which is a finding in its own right.

usage: bench_ds41_h2d_alloc.py [--reps 7] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np

from resin_models_gaudi.synapse.runtime import open_device

TOTAL = int(178e6)
PIECE = int(16e6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    card = os.environ.get("RESIN_GAUDI_CARD")
    dev = open_device(None if card is None else int(card))
    out = {"total_mb": TOTAL / 1e6, "piece_mb": PIECE / 1e6, "reps": args.reps, "cases": {}}
    n = TOTAL // PIECE

    def timeit(fn):
        fn()
        dev.sync()
        s = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            fn()
            dev.sync()
            s.append(time.perf_counter() - t0)
        return min(s)

    # ---- control: one 178 MB allocation on each side, 12 copies of 16 MB
    big_src = dev.host_buffer(TOTAL, np.uint8)
    big_src[:] = 0
    big_dst = dev.malloc(TOTAL)

    def one_alloc():
        for i in range(n):
            dev.h2d_async(big_dst + i * PIECE, big_src[i * PIECE:(i + 1) * PIECE])

    # ---- the hypothesis: 12 separate 16 MB allocations on each side
    sep_src = []
    sep_dst = []
    for _ in range(n):
        b = dev.host_buffer(PIECE, np.uint8)
        b[:] = 0
        sep_src.append(b)
        sep_dst.append(dev.malloc(PIECE))

    def sep_alloc():
        for i in range(n):
            dev.h2d_async(sep_dst[i], sep_src[i])

    # ---- reuse: ONE 16 MB pair, copied 12 times (isolates allocation reuse from span)
    one_src = dev.host_buffer(PIECE, np.uint8)
    one_src[:] = 0
    one_dst = dev.malloc(PIECE)

    def sep_alloc_1():
        for _ in range(n):
            dev.h2d_async(one_dst, one_src)

    for label, fn in (("one_alloc", one_alloc), ("sep_alloc", sep_alloc), ("sep_alloc_1", sep_alloc_1)):
        best = timeit(fn)
        gbs = TOTAL / best / 1e9
        out["cases"][label] = {"min_ms": round(best * 1e3, 3), "gb_s": round(gbs, 2)}
        print(f"{label:12s} {best * 1e3:7.2f} ms  {gbs:6.2f} GB/s aggregate", flush=True)

    best = max(v["gb_s"] for v in out["cases"].values())
    print(f"\nbest {best:.2f} GB/s -> the {TOTAL / 1e6:.0f} MB image at that rate: "
          f"{TOTAL / best / 1e9 * 1e3:.2f} ms/chunk = {2 * TOTAL / best / 1e9 * 1e3:.2f} ms of the 4k wall")
    print(f"at the shipped single-copy 9.73 GB/s: {TOTAL / 9.73e9 * 1e3:.2f} ms/chunk = "
          f"{2 * TOTAL / 9.73e9 * 1e3:.2f} ms of the 4k wall")
    print("VERDICT: sep_alloc ~24 GB/s -> span hypothesis holds, segment the host image per section."
          "  ~10 GB/s -> hypothesis dead, the driver delivers 9.7 GB/s for this working set.")
    if args.json:
        open(args.json, "w").write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
