# CP4 performance baseline, on the tree where CP4 actually runs

**Health first, because it is the result everything else depends on:** the CP4 prefill executes. A
102,400-token prompt took **28 profiled rounds across 27 distinct start positions, four ranks in step, no
exception, real tokens out**. Before `d15f243` the path raised `NameError` on every round and had been dead
since 2026-12-10 20:54.

## The configuration of the numbers below, stated because a number without it is not a number

`RESIN_DS41_CP4_HOST_PROF=1` **and** `RESIN_DS41_CP4_DEBUG=1`. **The second one is a debug path that syncs and
reads back per round**, and it is the reason one term below is unusable.

## The split, rank 0, `start 8192` .. `start 24576` (ms)

```
program 282-288   step_tables 109-119   tables 9-10   submit 1137-1147   sample 816-859
```

**`sample` at ~830 ms is the debug path, not the sampler.** It was 0.4-1.5 ms before the tree change, so it is
~500x larger and ~32 % of the round. Subtracting it (and adding back the production ~1.5 ms) gives a
**production round of ~1710 ms**, i.e. **4096 / 1.710 = ~2395 tok/s**. The raw numbers would give 1605 tok/s and
an apparent 37 % regression that is almost entirely the debug flag:

> A harness that sets env flags measures a configuration, not the product.

**A debug-off boot is required for a throughput number that can be compared to the pre-`f0241f1` 2,568 tok/s at
100K.** Drop `RESIN_DS41_CP4_DEBUG`; **keep `RESIN_DS41_CP4_HOST_PROF`**, which is the profiler and is cheap,
because without it the split cannot be reported.

## The performance problem, in one line

In the ~1710 ms production round: **`submit` ~1140 ms (67 %), host 402 ms (24 %)** (`program` 282 +
`step_tables` 110 + `tables` 10). **`submit` at 1140 ms for 4096 tokens is 3.6 tok/s of device time.**

The 8,000 tok/s goal needs a **0.512 s round**, so `submit` must fall from 1140 ms to roughly **250 ms — a 4.5x
reduction in device time** — with the host term already close to its budget. It is unchanged by the tree change.

## Why that is a kernel-streaming problem, not a scheduling one

The earlier notes attributed the MoE's cost to bandwidth: **84.3 GB of expert weights read from HBM every round,
a 34 ms floor at 2.45 TB/s, measured ~185 GB/s = 7.5 % of peak**, i.e. **13x headroom**. If `submit` is 1140 ms
and the MoE is its largest term, then the device-time problem and the bandwidth problem are the same problem and
the fix is kernel streaming. The two numbers belong side by side so nobody re-derives it.

## What the `blk` fix cost: nothing measurable

`step_tables` at **109-119 ms** against the ~130 ms steady figure. The whole-table `blk` fill added a `2*T` write
to the hot path and it is within noise. That is the answer to "did the fix cost us anything", and it is "no".

## Not yet measured

* **Throughput in the production configuration** -- needs the debug-off boot above.
* **CP4 determinism at 100k** -- the twice-in-one-process datum. If the two turns agree, CP4 is deterministic at
  that length in a fresh process; if they differ, CP4 has the contamination too and the boundary arm's target
  changes.
* **The `[cp4tab]` sentinel tail.** The dump shows the *writer* stating `stage_rows n=4096 real=1536` with `-1`
  in the tail. Whether the *kernel* leaves the tail at the sentinel is a different question, and it is the one
  `v41-mechanisms` addressed by construction (`cp4.index_tables` zeroes `2*R` before the block writes). The
  writer's intent is not the kernel's behaviour -- that distinction is what produced the `blk` finding.
