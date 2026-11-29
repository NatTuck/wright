#!/usr/bin/env python3
"""The H2D rate vs PIECE SIZE with an explicit drain: does splitting the image recover 24 GB/s?

The size sweep (`probe-h2d-sweep.json`) found the copy rate is size-dependent and concurrency-flat:

    4 MB 21.7 | 16 MB 23.9 | 64 MB 9.8 | 178 MB 9.7 GB/s      (1/2/4/8 copies all alike)

and that *total bytes in flight* is what tracks the regime -- 4 x 16 MB (64 MB total) behaves like one 64 MB
copy (9.95), 2 x 8 MB (16 MB total) behaves like one 16 MB (23.83). Two readings fit that:

  per-copy size   each copy must be <= ~16-32 MB, so splitting the 178 MB image is enough;
  in-flight bytes the engine must not have more than ~16-32 MB queued, so splitting alone is NOT enough and
                  each piece has to be DRAINED before the next is issued.

They differ in whether the production fix is possible at all: a drain between pieces is a `dev.sync()`, which
costs host time and cannot be expressed inside the step's io program (there is no device-side wait -- see
notes/prefill-4k-budget.md §12), so under the in-flight reading the fix needs a new primitive and is dead for
now. This settles it: the same 178 MB copied in pieces, under three drain policies, aggregate timed.

  no_sync     all pieces issued back to back, one sync at the end   (the in-flight case, maximum queued)
  2deep       sync after every SECOND piece                          (partial draining)
  sync_each   sync after EVERY piece                                 (the per-copy-size case, fully drained)

plus the cost of the syncs on their own, because a `dev.sync()` per piece is the price of the fix.

usage: bench_ds41_h2d_seq.py [--mb 178] [--reps 5] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np

from resin_models_gaudi.synapse.runtime import open_device

TOTAL_MB = 178.0
PIECE_MB = (8.0, 16.0, 24.0, 32.0, 44.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=TOTAL_MB)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    card = os.environ.get("RESIN_GAUDI_CARD")
    dev = open_device(None if card is None else int(card))
    total = int(args.mb * 1e6)
    # one pinned source and one device destination, sliced at offsets -- the production shape exactly
    src = dev.host_buffer(total, np.uint8)
    src[:] = 0
    dst = dev.malloc(total)
    out = {"total_mb": args.mb, "reps": args.reps, "cases": {}}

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

    # the syncs' own cost, so the price of a drain is measured rather than assumed
    def n_syncs(n):
        def f():
            for _ in range(n):
                dev.sync()
        return f

    for n in (1, 12, 22):
        best = timeit(n_syncs(n))
        out["cases"][f"sync_only_x{n}"] = {"min_ms": round(best * 1e3, 3)}
        print(f"sync only x{n:<3d}                {best * 1e3:7.3f} ms", flush=True)

    for pmb in PIECE_MB:
        piece = int(pmb * 1e6)
        if piece > total:
            continue
        offs = list(range(0, total, piece))
        n = len(offs)

        def run(policy):
            def f():
                for i, off in enumerate(offs):
                    k = min(piece, total - off)
                    dev.h2d_async(dst + off, src[off:off + k])
                    if policy == "sync_each" or (policy == "2deep" and i % 2 == 1):
                        dev.sync()
            return f

        for policy in ("no_sync", "2deep", "sync_each"):
            best = timeit(run(policy))
            gbs = total / best / 1e9
            key = f"{pmb:g}MB_x{n}_{policy}"
            out["cases"][key] = {"min_ms": round(best * 1e3, 3), "gb_s": round(gbs, 2), "pieces": n}
            print(f"{pmb:6.1f} MB x{n:<3d} {policy:10s} {best * 1e3:7.2f} ms  {gbs:6.2f} GB/s aggregate",
                  flush=True)

    best = max((v.get("gb_s", 0.0), k) for k, v in out["cases"].items())
    print(f"\nbest aggregate: {best[0]:.2f} GB/s ({best[1]})")
    print(f"  the {args.mb:.0f} MB image at that rate: {total / best[0] / 1e9 * 1e3:.2f} ms/chunk "
          f"-> {2 * total / best[0] / 1e9 * 1e3:.2f} ms of the 4k wall")
    print(f"  at the measured single-copy 9.73 GB/s: {total / 9.73e9 * 1e3:.2f} ms/chunk "
          f"-> {2 * total / 9.73e9 * 1e3:.2f} ms of the 4k wall")
    print(f"\nVERDICT RULE: sync_each >= 20 GB/s -> implement K pieces with a drain (no new primitive)."
          f" ~10 GB/s -> in-flight limit, lever dead without a device-side wait.")
    if args.json:
        open(args.json, "w").write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
