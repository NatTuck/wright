# The collective gate

> **STATUS: REMOVED (2026-12-13).** The per-collective wait cost **13.6 ms of a 19.9 ms bs1 decode step** (81
> collectives x ~168 us), with `ccl_kernel` **0.0** at every gate — the host arriving after the device was already
> done. Upstream wright reaches 70+ tok/s at bs1 with the same HCCL collectives and no per-collective wait, so the
> wait, not the collective, was the cost. The step's own end event is the wait again (one bounded poll a step, not
> 81). What the gate's line carried is now carried by the step wait: the collective count (the cross-rank
> divergence discriminator), the recipe, the program run, the **section** (`rg_ccl_site`: "layer 36") and the kind
> of the **last collective issued** (`rg_ccl_last_kind`), the step ring's tail, the diag capture, and
> `RESIN_DFA_WAIT_S`'s 720 s window. The wording is "last collective", not "the collective": with the host able to
> run ahead, the stuck collective is **at or before** that ordinal. The gate's own 0-second DFA window went with it.
> This document is kept as the record of the fault, the mechanism and the evidence; read it as history, not as the
> current contract. The current contract is `wait.h`'s expire_message and `crates/resin-gaudi/src/step.rs`'s
> `no_call_sits_between_a_collective_and_the_next_launch`.

Every HCCL collective on the step path (each per-layer all-reduce and the head's all-gather) was
followed by a **gate**: the host recorded the calling context's gate event on the stream and waited
for it through the same bounded poll as the step event (`RESIN_EVENT_WAIT_S`, default 60 s). This
document is the operator's summary; the mechanism and its evidence are in
`models/gaudi/resin_models_gaudi/synapse/native/wait.h` ("the collective gate") and the commits
`b1b9be6` / `ee6bd38` / `35a9829` on `fix/replay-kept-window`.

## The symptom it exists for

A TP group's ranks issue the same collectives in the same order. In the measured fault, three
ranks' devices retired a collective and one rank's **network completion never arrived** — the
victim's `network_completion_queue` ended short by exactly the collectives it was waiting on,
every other queue idle, no NIC error, no reset. Because the collective was fire-and-forget on the
compute stream, nothing noticed until the step's end event, and the only diagnostic was Synapse's
600-second no-progress TDR: a ten-minute hang in which the server answered `/health` and admitted
nothing. The victim is not always the same rank (one occurrence wedged three followers; another,
the driver), so the gate cannot be a special case for one rank.

With the gate, that collective does not complete within the deadline and the wait fails **named**:
`collective wait: slot 62 collective <ordinal> (<kind>) pending after 60 s (recipe …, program run
…, collectives …)`. The ordinal is the rank's running count of collectives issued (`rg_ccl_count`);
because every rank of a group issues the same collectives in the same order, the per-rank captures'
ordinals compare directly. No rank's message names another rank — each rank waits on its own
collectives and fails with its own ordinal; comparing the counts across ranks is the
discriminator, and it is read from the per-rank diag captures, not from one rank's message.

## What the gate does and does not establish

The gate observes one fact: this rank's collective N did not complete in time. It cannot tell
*why*. A lost network completion, an operation wedged earlier on the same stream, and a slow or
late peer all read the same at the wait. What separates them after the fact is the diag capture's
device state — the idle/busy engine mask, utilisation, first-free sync-object indices, drop and
reset counters — read against the step ring's tail: an earlier wedged op leaves its engine busy
with the collective not yet issued; a lost completion leaves every compute engine idle with the
collective outstanding. The capture is written before the failure is published, exactly as for a
step wait.

## The knobs

- `RESIN_EVENT_WAIT_S` — the deadline of the gate's poll (and of every bounded event wait),
  default 60. The failure is published at the deadline.
- `RESIN_COLLECTIVE_DFA_WAIT_S` — the gate's own DFA window, default **0**. The step wait's
  window (`RESIN_DFA_WAIT_S`, default 720) blocks the rank in `synEventSynchronize` so Synapse's
  600 s TDR can write its DFA dump; for a collective deadline that block is the hang the gate
  exists to end, so the gate does not take it by default — its capture already holds the
  discriminator the probe can see. **If a recurrence needs the DFA's per-queue outstanding counts
  (which the probe does not provide), set this to >= 660** so the window outlasts the TDR that
  writes them.

Both are parsed strictly (the whole string a finite non-negative number of seconds, at most 1e9;
anything else is the default).

## Cost and the open question

An event record is a stream marker, not a kernel or a copy: the gate adds no device work and the
stream's work is byte-identical. It is, however, a **host block inside every collective** — the
host no longer runs ahead of the device to the step's end event, so at most one collective is in
flight per rank. Measured on the warm TP4 server: a 1-row 4-token verify step 26.0 → 26.7 ms
(+2.7 %), decode tok/s unchanged.

That this depth is what *prevented* the wedge in the clean cold boots under the gate is an
**unproven hypothesis**. Its falsifier: gate only every Nth collective (or queue several
collectives before gating) and rerun the cold-boot campaign — if the wedge returns, the depth is
the preventative and the gate can be made cheaper with the same effect; if it stays away, the
prevention is the bounded wait itself and the per-collective block is the price.

## The evidence

The root-cause write-up and the preserved DFA/capture sets from the 2026-12-08 investigation live
outside the repository (the working notes and `cache/phase0-a661760-*` directories of the
investigating host); they are not tracked here. The in-repo record is the commit series above and
the comments in `wait.h` / `runtime.cpp` / `step.rs`.
