#!/usr/bin/env python3
"""The host->device copy rate: size, concurrency, and which path — one card, ~1 min of device time.

The step's table image is copied once per step and the step waits on it before its first kernel
(`native.py:102` upload, `:107` select). At T=2048 the image is ~178 MB and the measured single-copy rate is
9.7 GB/s, which is **31 % of what the link can do**: every HL-225 on this box reports
`current_link_width=16/16, current_link_speed=16.0 GT/s` in sysfs, i.e. PCIe gen4 x16 (~31.5 GB/s raw,
~25 GB/s achievable). So the copy costs 18.3 ms/chunk where the link says it should cost ~7.

The runtime path is already the *optimal single copy* — `rg_host_malloc` is `synHostMalloc` (genuinely
pinned, `runtime.cpp:250-255`), and `rg_h2d_async` is ONE `synMemCopyAsync` straight from it
(`runtime.cpp:316-317`). Both copies run on the ONE generic stream the context creates
(`synStreamCreateGeneric(&c->stream, g_dev, 0)`, `runtime.cpp:99`), and no PDMA queue is created.

So the open question is not the code path but the transfer's *shape*: does a single copy saturate the link, or
does the link need several in flight? This sweeps it:

  size     4 / 16 / 64 / 178 MB   -- is the rate size-dependent (a fixed per-copy cost)?
  conc     1 / 2 / 4 / 8         -- does N concurrent copies of size/N beat one copy of size?
  path     pinned h2d_async      -- the executor's path (pageable h2d only stages through pinned memory,
                                 `rg_h2d` memcpys into a 64 MiB pinned buffer and pipelines 2-deep, so it
                                 cannot exceed the pinned rate; it measured 10.79 vs 9.72 GB/s, i.e. noise)

The number that matters is the AGGREGATE GB/s at each concurrency. If 4 x 44.5 MB beats 1 x 178 MB, the fix
is to issue the io program's upload as K copies at K offsets -- `io.upload` already takes a `(start, end, step)`
range, so K copies is K ops in the existing `upload` section, no new primitive. That would take the image from
18.3 ms/chunk to ~7 and is worth ~22 ms of the 4k wall.

usage: bench_ds41_h2d.py [--reps 7] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np

from resin_models_gaudi.synapse.runtime import open_device

SIZES_MB = (4.0, 16.0, 64.0, 178.0)
CONCURRENCY = (1, 2, 4, 8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    card = os.environ.get("RESIN_GAUDI_CARD")
    dev = open_device(None if card is None else int(card))
    out = {"reps": args.reps, "grid": {}}

    def timed(fn):
        fn()
        dev.sync()
        s = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            fn()
            dev.sync()
            s.append(time.perf_counter() - t0)
        return min(s), statistics.median(s)

    for mb in SIZES_MB:
        n = int(mb * 1e6)
        addr = dev.malloc(n)
        pinned = dev.host_buffer(n, np.uint8)
        pinned[:] = 0  # touch it so it is resident
        pageable = np.zeros(n, np.uint8)

        # one copy of the whole buffer, both paths
        for label, fn in (("pinned_1copy", lambda: dev.h2d_async(addr, pinned)),
                          ("pageable_1copy", lambda: dev.h2d(addr, pageable))):
            best, med = timed(fn)
            out["grid"][f"{mb:g}MB_{label}"] = {"min_ms": round(best * 1e3, 3),
                                                "gb_s": round(n / best / 1e9, 2)}
            print(f"{mb:6.1f} MB  {label:16s} {best * 1e3:7.2f} ms  {n / best / 1e9:6.2f} GB/s", flush=True)
        dev.free(addr)

        # N concurrent copies of n/N each: the aggregate rate is what a split upload would get
        for k in CONCURRENCY:
            if k == 1:
                continue
            piece = n // k
            dsts = [dev.malloc(piece) for _ in range(k)]
            # one pinned buffer per piece, so nothing aliases
            hbufs = []
            for _ in range(k):
                b = dev.host_buffer(piece, np.uint8)
                b[:] = 0
                hbufs.append(b)

            def issue():
                for d, b in zip(dsts, hbufs):
                    dev.h2d_async(d, b)

            best, med = timed(issue)
            out["grid"][f"{mb:g}MB_pinned_{k}copy"] = {"min_ms": round(best * 1e3, 3),
                                                      "gb_s": round(n / best / 1e9, 2)}
            print(f"{mb:6.1f} MB  pinned_{k}copy x {piece / 1e6:6.1f} MB {best * 1e3:7.2f} ms  "
                  f"{n / best / 1e9:6.2f} GB/s aggregate", flush=True)
            for d in dsts:
                dev.free(d)

    # the headline: what the best observed rate is worth per chunk and per 4k wall
    best = max(v["gb_s"] for v in out["grid"].values())
    print(f"\nbest observed aggregate: {best:.2f} GB/s")
    for mb, label in ((178.0, "the T=2048 image")):
        print(f"  {label}: {mb * 1e6 / best / 1e9 * 1e3:6.2f} ms/chunk -> "
              f"{2 * mb * 1e6 / best / 1e9 * 1e3:6.2f} ms of the 4k wall")
        print(f"  at 9.72 GB/s (measured single copy): {mb * 1e6 / 9.72e9 * 1e3:6.2f} ms/chunk -> "
              f"{2 * mb * 1e6 / 9.72e9 * 1e3:6.2f} ms of the 4k wall")
    if args.json:
        open(args.json, "w").write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
