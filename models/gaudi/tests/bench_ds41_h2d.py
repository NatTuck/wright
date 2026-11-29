#!/usr/bin/env python3
"""The host->device rate for the step's table upload, one card, ~10 s of device time.

`native.py:102` issues `io.upload(m.table, (host, E.R_IMAGE, stride), (0, E.R_BYTES, 1))` once per step, and
the step then waits on the image's event (`io.select([(E.R_IMAGE, 2)], [0, 1])`) before its first section --
so the copy is fully exposed, not overlapped. What it costs is therefore `image_bytes / rate`, and the rate
is the one number nobody has measured. Two paths, because they differ by an order of magnitude on PCIe:

  pageable  dev.h2d(addr, np_array)        the blocking path a NumPy array takes
  pinned    dev.h2d_async(addr, pinned)    the path the executor's host_buffer actually uses

The image sizes come from `_Tables.add` at T=2048 (see notes/prefill-4k-budget.md §8): the whole image is
~178 MB, of which `cmp_blocks{1,2}` is 67.6 MB and `eg.{1}`,`eg.{14}` 100.7 MB.

usage: bench_ds41_h2d.py [--mb 178] [--reps 7] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np

from resin_models_gaudi.synapse.runtime import open_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=178.0, help="image size in MB (178 = the T=2048 table image)")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    card = os.environ.get("RESIN_GAUDI_CARD")
    dev = open_device(None if card is None else int(card))
    n = int(args.mb * 1e6)
    out = {"mb": args.mb, "reps": args.reps}

    addr = dev.malloc(n)
    pinned = dev.host_buffer(n, np.uint8)
    pinned[:] = np.arange(n, dtype=np.uint64).astype(np.uint8)  # touch it so it is resident
    pageable = np.ones(n, np.uint8)

    def timed(label, fn):
        fn()
        dev.sync()
        samples = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            fn()
            dev.sync()
            samples.append(time.perf_counter() - t0)
        best, med = min(samples), statistics.median(samples)
        out[label] = {"min_s": round(best, 6), "median_s": round(med, 6),
                      "min_gb_s": round(n / best / 1e9, 2), "median_gb_s": round(n / med / 1e9, 2)}
        print(f"{label:10s} {best * 1e3:8.2f} ms  {n / best / 1e9:6.2f} GB/s (min of {args.reps})", flush=True)

    timed("pinned", lambda: dev.h2d_async(addr, pinned))
    timed("pageable", lambda: dev.h2d(addr, pageable))

    # what the exposed copy costs per 2048-column chunk, at each rate, and what a fully-overlapped copy saves
    print(f"\nimage {args.mb:.0f} MB -> exposed per chunk, and therefore per 4k wall (2 chunks):")
    for label in ("pinned", "pageable"):
        s = out[label]["min_s"]
        print(f"  {label:9s} {s * 1e3:7.1f} ms/chunk  ->  {2 * s * 1e3:7.1f} ms of the 4k wall")
    # cmp_blocks is 2048 identical copies of one (pages,) row at prefill (see the note): 67.6 MB of 178
    for label in ("pinned", "pageable"):
        s = out[label]["min_s"] * (67.6 / args.mb)
        print(f"  {label:9s} dropping cmp_blocks' 2048x redundancy saves {s * 1e3:6.1f} ms/chunk "
              f"= {2 * s * 1e3:6.1f} ms of the 4k wall")

    dev.free(addr)
    if args.json:
        open(args.json, "w").write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
