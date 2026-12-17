"""HCCL all-reduce latency on 4 ranks at the decode step's message sizes: is the 20 KB per-layer partial
barrier-bound or byte-bound?

WHY. A plain T=1 decode step issues 80 in-place f32 all-reduces of the residual partial (hidden 5120 x 4 B =
20,480 B, full-H per rank, not sharded) plus the head's one all-gather. B1's TIMINGS put the device ~5.1 ms
behind the host at the end of a step whose kernels are 5.6 ms, so ~70 us per collective is inferred for the
device -- against ~15 us of ring time for 30 KB per link. If that is right the collective is a 4-rank barrier
with a fixed cost, and halving the bytes (bf16) buys almost nothing while changing the partial's numerics.

THE FALSIFIER, PRE-COMMITTED: t(20 KB) / t(10 KB) < 1.3 -> barrier-bound -> bf16 is rejected on numbers and
the lever is a fused 4-rank custom all-reduce; >= 1.8 -> byte-bound -> bf16 is the pick. Between, inconclusive.

WHAT IT MEASURES. Per message size, two readings over the same 1000 back-to-back in-place all-reduces:
device time between two timed events around the burst (the chain the step pays: the ranks cannot run ahead of
the slowest), and the host's issue time per call. No model, no recipes: four processes, one card each, a
gloo rendezvous and the runtime's own ``rg_ccl_allreduce`` -- the same call the step program makes.

usage: ``python bench/hccl_allreduce_latency.py [--reps 1000] [--json out.json]``
Needs ``RESIN_CARD_MAP`` (one module a rank, as the serving boot pins them).
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SIZES_KB = [5, 10, 20, 40, 80]  # f32 elements x 4 B; 20 KB is the step's partial, 80 KB its bs4 (T=4) form


def _worker(rank: int, port: int, reps: int, out: str) -> None:
    import numpy as np

    from resin_models_gaudi import ranks as par
    from resin_models_gaudi.synapse.runtime import claim_card, current_device

    world = 4
    par.init_gloo(rank, world, port)
    with claim_card(rank) as claim:
        assert claim is not None, f"rank {rank} found no free Gaudi card"
        dev = current_device()
        par.hccl_rendezvous(dev, rank, world)
        slots = dev.event_slots(2)
        dev.timed_event(slots)
        dev.timed_event(slots + 1)
        results = []
        for kb in SIZES_KB:
            count = kb * 1024 // 4
            address = dev.malloc(4 * count)
            dev.h2d(address, np.full(count, rank + 1.0, np.float32))
            dev.sync()
            # warm the collective at this size (the algorithm is chosen on the first call)
            for _ in range(20):
                dev.allreduce(address, count)
            dev.sync()
            par.barrier()
            host0 = time.perf_counter()
            dev.record(slots)
            for _ in range(reps):
                dev.allreduce(address, count)
            dev.record(slots + 1)
            host_issue = (time.perf_counter() - host0) / reps * 1e6
            dev.wait(slots + 1)
            device = dev.elapsed(slots, slots + 1)
            total = float(dev.d2h(address, 4, np.float32)[0])
            results.append(
                {
                    "kb": kb,
                    "device_us": None if device is None else device / reps * 1e6,
                    "host_issue_us": host_issue,
                    "check": total,  # (rank + 1) x world, doubled by every in-place reduce: finite-ness only
                }
            )
        # ---- the P2P / all-to-all arms at the same sizes, each device-timed the same way.
        # The all-reduce the step issues is a 25 us fixed-cost barrier at 5-80 KB. A custom all-reduce is
        # only worth building if an EXCHANGE is clearly below ~15 us: each rank writes its partial to the
        # 3 peers' buffers and sums locally. Two shapes, both HCCL's own point-to-point paths (so the probe
        # measures the transport, not a new kernel):
        #   alltoall: hcclAlltoAll of `count` f32 per peer (send = 4 x count, rank-major);
        #   sendrecv: hcclGroupStart + 3 hcclSend + 3 hcclRecv + hcclGroupEnd, `count` f32 a peer.
        # The local sum of the 4 slices is NOT in these numbers: 20 KB of f32 adds is ~1 us of TPC work
        # against the exchange's tens of us.
        peers = [p for p in range(world) if p != rank]
        p2p = []
        for kb in SIZES_KB:
            count = kb * 1024 // 4
            mine = np.full(count, float(rank + 1), np.float32)
            send = dev.malloc(4 * world * count)  # slice p -> peer p (the same partial to every peer)
            recv = dev.malloc(4 * world * count)  # slice p <- peer p
            dev.h2d(send, np.tile(mine, world))
            dev.sync()
            arms = {}
            for name in ("alltoall", "sendrecv"):
                for _ in range(20):
                    if name == "alltoall":
                        dev.alltoall(send, recv, count)
                    else:
                        dev.group_start()
                        for p in peers:
                            dev.send(send + 4 * count * p, count, p)
                        for p in peers:
                            dev.recv(recv + 4 * count * p, count, p)
                        dev.group_end()
                dev.sync()
                par.barrier()
                host0 = time.perf_counter()
                dev.record(slots)
                for _ in range(reps):
                    if name == "alltoall":
                        dev.alltoall(send, recv, count)
                    else:
                        dev.group_start()
                        for p in peers:
                            dev.send(send + 4 * count * p, count, p)
                        for p in peers:
                            dev.recv(recv + 4 * count * p, count, p)
                        dev.group_end()
                dev.record(slots + 1)
                host_issue = (time.perf_counter() - host0) / reps * 1e6
                dev.wait(slots + 1)
                device = dev.elapsed(slots, slots + 1)
                # the exchange must have delivered every peer's partial: sum all four slices of recv
                got = float(dev.d2h(recv, 4 * count, np.float32).reshape(world, count).sum(axis=0)[0])
                arms[name] = {
                    "device_us": None if device is None else device / reps * 1e6,
                    "host_issue_us": host_issue,
                    # the all-to-all slice r is rank r's partial; send/recv fills only the peers' slices, so
                    # the sum is over the slices the arm wrote
                    "check": got,
                }
            p2p.append({"kb": kb, **arms})
            dev.free(send)
            dev.free(recv)
        dev.sync_all()
        dev.close() if hasattr(dev, "close") else None
        Path(out).with_suffix(f".{rank}.json").write_text(json.dumps({"allreduce": results, "p2p": p2p}))
        par.barrier()


def launch(world: int, port: int, reps: int, out: str, worker=_worker, device: str = "hpu") -> None:
    """``resin.process.spawn`` exactly as ``scripts/bench.py`` calls it: one ``hpu`` entry a rank (host placement
    only -- a rank binds its NUMA node itself once it holds a card), ``numa="off"``. The card each rank takes
    is the PIN's (``RESIN_CARD_MAP``: rank i takes module map[i]), resolved by ``claim_card`` -- never an accel
    index, and never "the first free card" while another boot is tearing down (``claim_card`` refuses a pinned
    module that stays busy rather than falling to another). ``worker`` is a parameter so a host test can run
    this very call path with a stub that touches no device (``tests/test_hccl_allreduce_latency.py``)."""
    import os

    from resin.process import spawn

    pin = (os.environ.get("RESIN_CARD_MAP") or "").strip()
    if not pin:
        raise SystemExit("set RESIN_CARD_MAP to four modules, one a rank (e.g. 4,5,6,7)")
    if len(pin.split(",")) != world:
        raise SystemExit(f"RESIN_CARD_MAP={pin!r}: the microbench spawns {world} ranks, one module each")
    spawn(worker, args=(port, reps, out), devices=[device] * world, numa="off", join=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--json", type=Path, default=Path("/tmp/hccl_allreduce_latency.json"))
    args = parser.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    launch(4, port, args.reps, str(args.json))
    report(args.json, args.reps)


def report(out: Path, reps: int) -> dict:
    """The all-reduce and P2P tables over the four ranks' records, the 20/10 ratio, the P2P falsifier and the
    verdict; written next to them. A record is ``{"allreduce": [...], "p2p": [...]}`` (a bare list is read as
    the all-reduce arm alone, for an older file)."""
    recs = [json.loads(out.with_suffix(f".{r}.json").read_text()) for r in range(4)]
    ranks = [r["allreduce"] if isinstance(r, dict) else r for r in recs]
    p2p = [r["p2p"] for r in recs if isinstance(r, dict) and r.get("p2p")]
    print(f"{'KB':>4} {'device us':>10} {'host issue us':>13}   (max over 4 ranks; reps={reps})")
    table: dict[int, dict[str, float]] = {}
    for i, kb in enumerate(SIZES_KB):
        dev_us = max(r[i]["device_us"] or 0.0 for r in ranks)
        host_us = max(r[i]["host_issue_us"] for r in ranks)
        table[kb] = {"device_us": dev_us, "host_issue_us": host_us}
        print(f"{kb:>4} {dev_us:>10.1f} {host_us:>13.1f}")
    ratio = (table[20]["device_us"] or 0.0) / max(table[10]["device_us"] or 1e-9, 1e-9)
    verdict = (
        "barrier-bound: bf16 rejected on numbers; the lever is a fused custom all-reduce"
        if ratio < 1.3
        else "byte-bound: bf16 is the pick (small commit, greedy-parity gate)"
        if ratio >= 1.8
        else "INCONCLUSIVE (1.3 <= ratio < 1.8)"
    )
    print(f"t(20 KB) / t(10 KB) = {ratio:.2f} -> {verdict}")
    p2p_table: dict[int, dict[str, dict[str, Any]]] = {}
    if p2p:
        print(f"\n{'KB':>4} {'alltoall dev':>13} {'host':>7} {'sendrecv dev':>13} {'host':>7}   (max over 4 ranks)")
        for i, kb in enumerate(SIZES_KB):
            row: dict[str, dict[str, Any]] = {}
            for arm in ("alltoall", "sendrecv"):
                row[arm] = {
                    "device_us": max(r[i][arm]["device_us"] or 0.0 for r in p2p),
                    "host_issue_us": max(r[i][arm]["host_issue_us"] for r in p2p),
                    "check": [r[i][arm].get("check") for r in p2p],
                }
            p2p_table[kb] = row
            print(f"{kb:>4} {row['alltoall']['device_us']:>13.1f} {row['alltoall']['host_issue_us']:>7.1f} "
                  f"{row['sendrecv']['device_us']:>13.1f} {row['sendrecv']['host_issue_us']:>7.1f}")
        best = min(p2p_table[20][arm]["device_us"] for arm in ("alltoall", "sendrecv"))
        p2p_verdict = (
            f"P2P exchange {best:.1f} us at 20 KB < 15 us -> a custom all-reduce is worth building"
            if best < 15.0
            else f"P2P exchange {best:.1f} us at 20 KB NOT below ~15 us -> custom all-reduce NOT worth building "
                 f"(ceiling 2.0 ms device + 2.0 ms host of an 11 ms step)"
        )
        print(f"P2P falsifier: {p2p_verdict}")
    else:
        p2p_verdict = None
    out.write_text(json.dumps({"reps": reps, "ranks": ranks, "ratio_20_10": ratio, "verdict": verdict,
                               "table": table, "p2p": p2p_table, "p2p_verdict": p2p_verdict}))
    print(f"wrote {out}")
    return {"ratio_20_10": ratio, "verdict": verdict, "table": table, "p2p": p2p_table,
            "p2p_verdict": p2p_verdict}


if __name__ == "__main__":
    main()
