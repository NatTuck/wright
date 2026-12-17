# Booting the 4-HPU box for a measurement: the things that cost a boot when rediscovered

Operational notes for whoever runs the next device job on this box. Nothing here is about the model; it is
about the harness, the cards, and the ways a run can produce a number that means something other than what it
says.

## Killing a job: kill the PIDs, never a pattern

`scripts/bench.py` spawns one worker process a rank (`multiprocessing.spawn`). **Killing the parent leaves the
four ranks alive, holding all four cards at ~97 GiB each**, and the next boot then fails with
`RuntimeError: rank N found no free Gaudi card` — from every rank, which reads like a card fault and is not.

* Kill the specific PIDs (`kill <pid> <pid> ...`), which is also what the shared-box rule requires.
* `hl-smi`'s `Compute Processes` table is the authority on whether the cards are free; it shows `N/A` for all
  four once they are.
* Never `pkill -f` anything: this box runs other agents' work (a multi-hour GGUF conversion, CPU-only labs).
* A killed boot costs a full reload (~180 s) plus the queue drain. Prefer letting a short run finish: a
  16-request probe is about four minutes end to end, and killing it to save two is a loss.

## Choosing the harness mode: the switch is the ENVIRONMENT, not the flag

`scripts/bench.py` forwards `--needle-depths` and friends into `options`, but the mode is chosen from the
**environment**:

| mode | switch | module |
|---|---|---|
| needle / repeat | `RESIN_NEEDLE_DEPTHS` | `scripts/needle_mode.py` |
| independent oracle | `RESIN_ORACLE_REFERENCE` or `RESIN_ORACLE_DUMP_NEEDLE` | `scripts/oracle_mode.py` |
| CP4 tail boundary | `RESIN_TAIL_BOUNDARY_ARM` | `scripts/tail_boundary.py` |

Passing only the CLI flag silently runs the **timing sweep** instead — a full prefill/decode ladder, which is
minutes of work that answers a different question. One boot was spent learning that.

## CPU-only work: clear `PYTHONPATH`

The shell exports `PYTHONPATH` including `/usr/lib/habanalabs/`, so **any** Python run imports
`habana_frameworks.torch`. For a host test or a numpy comparison that is unstated machinery; set
`PYTHONPATH=<the tree's paths>` explicitly (which *replaces* the inherited value) for CPU-only runs and keep
the full path for device runs. The host-test scripts in `/tmp/cp4-design/` do this.

## Comparing tokens: whole lists, never "diverges at token N"

The contamination this session hunted **moves where it diverges**: the same prompt, same process, produced
`43, 611, 1733…`, `43, 611, 270…`, `43, 5270, 1733…` and `43, 588, 1762…` across turns — divergence at token 1
*or* 2, varying by turn, against 3–6 in the earlier 40k measurement. A gate phrased "diverges at token N"
therefore tests nothing stable. **Every gate compares whole token lists**, and a summary statistic ("11/16
distinct") is a count of a comparison, not the comparison.

## Determinism is history-determined, not timing-determined

Two independent processes (one plain, one with a `device.sync()` before each request) produced the **same 16
continuations in the same order**, 7 distinct out of 16. So the residue a request inherits is a deterministic
function of the requests before it: it is **state accumulation, replayable**, not a race. Consequences:
timing knobs cannot fix it, a race-hunting frame is wrong, and any fix must **own or clear the state at request
start**. It also means a probe's turn index is a stable input, so a one-turn run is a reproducible datum.

## `RESIN_DS41_SCRATCH_POISON`: a diagnostic, and the exclusions are the instrument

`<i32>` poisons every device scratch allocation at each new request; `<pattern>:<n>` poisons only the first `n`
allocations (bisection); `sync` issues only a barrier (the control arm). Excluded: the KV arena, the pending
state, `_constants` (from `_buffers`' `const()`), `self.consts` (the rope tables, `one`, `ix_none`), and the
weights (not in `_allocs` at all).

The first version skipped only the first three and so poisoned `self.consts` — and produced 16 identical
continuations matching none of the unpoisoned run's. A diagnostic whose control arm is "the model is broken"
measures nothing. `models/gaudi/tests/test_ds41_scratch_poison.py` pins the exclusion set for that reason.

## Bisecting with `<pattern>:<n>`

`self._spans` is appended in a fixed allocation order, so "the first n" is a stable region and a bisection is
`log2(allocations)` boots. **A prefix search assumes one span matters.** If two do, the prefix search finds the
last one it needs and reports it as *the* one, so: run to the smallest prefix that changes the answer, then
verify by poisoning that span **alone**. If a single-span poison does not reproduce the change, there are at
least two and the search must be over subsets — stop and redesign rather than extend.

## A slow boot is usually host contention: check `uptime` and the top RSS first

Before believing that a boot has regressed, look at the box. Measured example: a boot well past its usual
~180 s while `uptime` read load average ~50 on 128 cores (not CPU saturation — the four ranks were ~14 cores
total) and another agent's GGUF repack held ~100 GiB of RAM and climbing. The repack evicts this process's
mmap'd weights from the page cache, so the weight load re-reads from disk. **That is the cause of a slow boot
and not an engine regression; do not chase it in the code.**

* `uptime` for load, `free -g` and `ps -o rss=` sorted for the top memory consumer, before concluding anything.
* Heavy jobs on this box are coordinated: one agent holds the box for the duration of a heavy run. Do not start
  a second device boot while another agent's heavy job is in flight — two boots on four cards is also how a
  measurement gets attributed to contention rather than to the code.
* If a boot is slow, let it finish. Killing it costs the whole reload and, if the ranks are orphaned, the next
  boot's cards too (see the kill semantics above).

## What `RESIN_DS41_SCRATCH_POISON` can and cannot see

The poison is applied once per new request, before the prefill, and **the prefill graphs overwrite what they
write**. So its coverage of the decode chain rests entirely on buffers that are **never written at all** — the
set `v41-mechanisms` names as allocated, never written, and declared as persistent inputs (`ix_rbuf`, `ix_pbuf`,
`ix_brbuf`, `ix_bpbuf`). Any buffer the prefill rewrites is blind to the poison by construction.

Consequence for reading the arms: **B and C changing the answer tells us only that *something* poisoned was
read — not that the read is in the never-written set.** If the residue turns out to be in a buffer the prefill
writes, no poison arm (B, C, D or E) could ever have found it, and a negative result from E would not exonerate
the scratch.

## The boundary probe's shape (agreed, not yet run)

1. **A 64-token prompt, 16 turns — does the residue exist at all at short length.** If it does, "long-context
   state accumulation" is the wrong frame; if it does not, the residue is depth- or bucket-dependent, which
   points at the arena or the pending state rather than the scratch. Either answer is worth more than the rest
   of the probe and costs one arm.
2. **A 4096-token prompt, 16 turns**, hashing every span at two points per turn — before the submit and after
   the request finishes. Before answers "what residue is present"; after answers "what this request left". A
   span identical after turn k and before turn k+1 is fully rewritten; one that differs after k but matches
   before k+1 was written back, which is a third mechanism.
3. **Groups (a) scratch, (b) arena, (c) pending state, (d) already dirty before anything ran — reported
   unfiltered, never silently excluded.** The finding is (a) − (b) − (c), computed in the report.

**The static audit predicts (a) empty** (0 anonymous tensors read with no writer in their own graph, 0 reads
before the first write, over 606 graphs). So an empty (a) is a **confirmed prediction, not a failure to find
anything** — and if it is empty in both arms, the next instrument is the host-side table audit and the
bisection should not be run at all.

## A four-rank boot must be launched with `background: true`

The `shell-cmd` default wall-clock limit is **10 s**, and a bench boot is ~180 s plus the run. Launch it with
`background: true` (the tracked form, no wall-clock limit) or an explicit generous `timeout`; the project rule
against timeouts has an exception here, because a four-rank boot is exactly a run that legitimately expects one.

**What it looks like when it goes wrong**, and why it costs a boot to diagnose: SIGTERM reaches the four ranks
and the log reads `worker rank N (pid ...) exited with code -15` for all four, with *no failure report written*
(the scratch directory is removed in the parent's cleanup path) and a `FileNotFoundError` on `results.json`
afterwards. That is **indistinguishable from an engine crash during the weight load**, which has taken real
debugging before; the only thing that separates them is the tool's own log line for the killed call.

**The same symptom has a second cause, and it is worse because it is deliberate:** killing the job on purpose
(`shell-kill`, to yield the box to another agent) produces *exactly* the same `-15` + missing-report + missing-
results signature. So before diagnosing "the engine died at load", check whether the job was killed -- by the
wall-clock limit or by hand -- and read the tool's job log, not the engine's.

**And the kill does not take the ranks with it.** After any kill, `pgrep -af spawn_main` still lists four
processes holding ~97 GiB each on all four cards, and the next boot fails with `RuntimeError: rank N found no
free Gaudi card` from every rank. Kill those specific PIDs (never a pattern), then confirm `hl-smi` shows `N/A`
on all four.

## The eighth instrument trap: the probe hashed 20 GiB a turn

*The boundary probe hashed ~20 GiB of arena twice per turn, so a run designed to answer a question about the
SCRATCH crawled through 6 of 16 turns, and a partial census nearly read as a null.*

The general form, which is the same as the other seven in `notes/instrument-traps.md`: **the instrument's own
cost shaped the result, and the result looked like the system's.** One line worth carrying:

> An instrument whose cost is proportional to a quantity the system also contains will report that quantity's
> absence when it runs out of budget.

The fix is to **sample, not hash whole**: 256 KiB at each end of every span over 512 KiB, the full bytes for
anything smaller. The arena and the pending state are expected to differ anyway -- per-block, reused by design,
guarded by the block table -- so a sample answers "did it change" at a fraction of the cost, while the scratch
spans, which are the question, stay exact.

## An arm whose enabling variable can be unset by a later line reports the other arm's result as its own

Found while arming the first CP4 round: a generated script set `RESIN_DS41_CP4=1` and then a later line in the
same script ran `unset RESIN_DS41_CP4`, so the run would have taken the **ordinary** path and reported "CP4
works" from the wrong arm. The check is trivial and **the failure is indistinguishable from success** -- which
is the definition of the trap class this project has hit ten times.

> Assert the arm from the RUN'S OWN OUTPUT, never from the script that launched it.

Concretely: a CP4 boot should show `[cp4plan]` lines (with `RESIN_DS41_CP4_DEBUG`) or `[cp4hprof]`, and the
row split should show at least one CP4 row. If the script's intent and the run's own evidence disagree, the run
is the authority and the script is the bug.

## The `-15` signature (see above) and this one are the same shape

Both are cases where a run that did not do what it claimed looks exactly like one that did. The discriminator
in each case is outside the engine: the tool's job log for a kill, the run's own debug output for an arm.

## The Engine's context capacity comes from the prefill-context ladder, not from the model

`_context_capacity` (`scripts/bench.py:105`) is `max(case.context_length) + headroom`, and the cases come from
`--prefill-context-lengths`, whose default ladder tops out at **65536**. So **every run above 64k silently needs
a flag nobody would think to pass**, and the configured serving target is **512k** -- two orders of magnitude
above the default.

The failure mode is an **admission rejection**: `ValueError: request context length N exceeds Engine
context_length 65565`. That reads like a policy refusal and is a harness default. Pass
`--prefill-context-lengths <length>` when the prompt is longer than the ladder's top.

## Require one line from the run stating what it actually did

Five traps in two days share a property that makes them findable: **the discriminator is a line the run prints
about itself, not anything the engine says.**

| trap | the line that discriminates |
|---|---|
| an arm's enabling variable unset by a later line | `[cp4plan]` / `[cp4hprof]`, the row split |
| a killed job's `-15` | the tool's job log, not the engine's |
| `logits_all` not existing in the tree | the flag being absent, not the run failing |
| the context ladder refusing above 64k | `exceeds Engine context_length` vs the flag passed |
| "the round completed" | the profiler's own lines |

> Before trusting a run's outcome, require one line from the run stating what it actually did -- the arm, the
> row split, the token count, the context capacity. Runs that print what they did can be audited; runs that
> print only their result cannot.

**"It completed" is not evidence that the intended path ran.** After two days of a dead CP4 path, that
distinction is the whole point.
