# Decoupling HTTP from inference

Status: **built.** A slow client can no longer destroy a request or stall a step, and the inference
loop no longer contains HTTP at all: `crates/resin-py/src/inference.rs` imports nothing from
`resin_http`, carries no `ConversationRequest` and no `GenerationEvent`, and takes part in no HTTP
collective. A serving round is the engine's own step gate. What is still open is listed under "What
remains" — an eviction victim key that prefers paused streams, a pause that a stuck step cannot
re-assert, and a rank that dies mid-round.

This note is the design record of that work. It says what the bug was, what the boundary is, what has
landed, what remains, and how each step is verified.

## The requirement

The inference thread must contain **no HTTP**: no HTTP sockets, no HTTP send/receive, and no HTTP
library data structures. If inference needs data, the HTTP thread unpacks it from the HTTP data
structures and hands it over in an inference-domain data structure.

Concretely, `grep -r resin_http` over the inference loop's module must return nothing, and neither
`ConversationRequest` nor `GenerationEvent` may appear in its types.

## What the bug was

A request's events reached the socket through one 64-slot channel written with `try_send`. When a
write did not fit, the frontend dropped the client and cancelled the request on its replica, and the
client received `server_error: "the inference stream ended before completion"` — a message that names
neither the cause nor the culprit, delivered inside a 200 after content had already streamed, so
nothing retried it.

Measured on a local four-card boot, a reader that stops for 100 s:

| | before | after |
|---|---|---|
| bytes delivered | 1,381,775 | 1,860,992 |
| chunks | 5,637 | 7,654 |
| outcome | `the inference stream ended before completion` | complete, no error |

The socket send queue plateaus at **1,355,668 bytes** with `SO_RCVBUF=2048`, so the margin was the
socket buffer, not the 64 slots: a client had to be ~75 s behind on loopback before anything was
dropped. That is why raising the queue size would have masked nothing, and why the fix is policy, not
capacity.

Two other things were wrong and are now fixed: the terminal event was dropped when the channel was
full, turning a request that *finished* into a client-visible failure; and Nagle was left on for a
streaming response.

## What has landed

| commit | what it establishes |
|---|---|
| `dd7e69b` | **A request can be paused.** `paused` on `Request<P>`, `is_paused`/`set_paused` on `Schedulable`, `EngineCore::set_paused`. Pause clears the running flag, so every `is_running()`-based accounting site excludes it: a paused stream stops holding one of the `max_running_requests` slots. KV and `resident_tokens` are untouched, so resume continues exactly where it stopped. (`211bd70` later narrowed this for the in-flight case: a pause on a dispatched row sets the flag and nothing else, because that row's step still owns it; `requeue_survivors` then returns it without a slot.) |
| `2bd050a` | **A slow client is buffered, not destroyed.** Per-client 256 kB buffer, delivered by a `try_send` pass that takes what the writer takes. Over the high-water mark the stream is paused; under the low-water mark it resumes. The terminal event is delivered through the same buffer, so it can no longer be dropped. `TCP_NODELAY` per accepted connection. |
| `bec1a87` | **The buffers live on their own thread.** A dispatch thread owns the per-client buffers, the delivery pass, the pause decisions and the stall timeout. The step loop hands over a round's events and reads back pause/resume once per round. |

All three are verified: 258 Rust tests pass, and the stall test completes where it previously died.

## What is still coupled

`DistributedHttpCoordinator._round` (`resin/server/distributed.py`) runs **nine collectives per
step**:

```
vote("shutdown requested")            HTTP
broadcast(ingress)                    HTTP: whole request bodies to every rank
  └ vote("ingress length")            HTTP
  └ vote("ingress buffers")           HTTP
  └ distributed.broadcast             HTTP
vote("ingress", error)                HTTP
engine.step()                         the only line that is inference
vote("step", error)                   HTTP
session.process(events)               HTTP: parser, stops, tool calls, logprobs
gather(events)                        HTTP: event bytes back to rank 0
  └ vote("events")                    HTTP
  └ vote("events buffers")            HTTP
  └ distributed.gather                HTTP
```

Seven of the nine are votes; the remaining two (`broadcast` and `gather`) move HTTP bytes. All nine
exist only because HTTP rides the step barrier. The votes exist to propagate failures before a
barrier — and they are **redundant**, because `DistributedEngine.step` already gates on phase,
supports empty participation, and propagates the first failure across the driver group
(`_drivers(...)` then `_first_error`). The HTTP votes duplicate machinery that is already there.

## The target

```
HTTP threads (rank 0)                    Inference thread (every rank)
─────────────────────                    ─────────────────────────────
axum, SSE, parser, stops,                Admit / Cancel / Pause / Resume
per-client buffers, pause                engine.step()          ← self-gating
decisions, metrics                       Vec<TokenEvent> out
      │                                        │
      └── Admit { client_id, prompt, ─────────►│
          sampling, media }                    │
      ◄──────── TokenEvent ────────────────────┘
```

### The type boundary

**Into inference** — primitives and engine types only:

```rust
Admit { client_id: u64, prompt: Vec<u32>, sampling: SamplingParams, media: Option<Media> }
Cancel(Vec<u64>)   Pause(Vec<u64>)   Resume(Vec<u64>)   Shutdown
```

**Out of inference** — `Vec<TokenEvent>` (`resin_core::engine::TokenEvent`: request id, token id,
index, finished, finish reason, logprobs). Model output, not a protocol event.

**Mapping.** The HTTP thread allocates `client_id`; the inference thread maps
`client_id ↔ engine_request_id` and translates token events back before sending. The HTTP thread
never sees an engine id.

**What stays on the HTTP side, where it always belonged:** rendering (already off-thread via
`render_aside`), the parser, stop sequences, output scores, per-client channels, `GenerationEvent`
construction, and metrics.

### The transport

The cross-rank payload becomes `Admit`/`Cancel`/`Pause`/`Resume` and `TokenEvent`s — all inference
types. Serializing them is a transport concern, not an HTTP one. `HttpIngress` and `HttpEvents` (and
their JSON payloads) disappear.

The scheduling payload must reach the rank that owns the request, and events must come back to rank 0.
`resin/server/transport.py` and `step_channel` already provide framed point-to-point delivery, and
`http_replicas.rs` is a working example of ingress and events over sockets with no per-step barrier.

### The one collective that stays

The ranks must still agree on *whether* to step, because TP4's all-reduce is a barrier: a rank that
enters `step()` while another does not hangs the mesh. That agreement is **already implemented** in
`DistributedEngine.step` (coordinated phase, empty participation, first-error propagation). It carries
scheduling data and no HTTP, so it stays — but it is one gate, not nine.

Target: **nine collectives → the engine's own step gate.**

## The pause / evict state machine

Pausing is the backpressure mechanism; it is worth stating as a state machine because eviction is a
later step and the two are easy to confuse.

```
                 client falls behind (buffer over high-water)
   running  ──────────────────────────────────────────────►  paused
      ▲                                                        │
      │ client drains (buffer under low-water)                 │ pool pressure
      └────────────────────────────────────────────────────────┘
                                                               ▼
                                                            evicted
                                                      (KV released, token
                                                       sequence retained)
                                                               │
                                                               │ resume
                                                               ▼
                                                    re-prefill from the best
                                                    prefix-cache hit, or from 0
```

| state | scheduled | running slot | KV | resume cost |
|---|---|---|---|---|
| running | yes | yes | resident | — |
| paused | no | **no** | resident | **zero** |
| evicted | no | no | released | re-prefill |
| closed | — | — | released | — (client gone) |

**Pause is free to resume.** `resident_tokens` never moves, so clearing the flag continues the stream
where it stopped — no cache lookup, no re-prefill, no token lost or repeated. That is the design; it
was *not* what the code did until this branch's second round. An earlier version of this note quoted
"34 pause/resume cycles, 64 tokens, no error" as evidence that the path worked. It was vacuous: the
run had `--overlap` on, so every pause landed on a stream whose step was in flight, `set_paused`
searched only the scheduler, found nothing, returned false and was ignored — the stream simply ran
normally, never paused once, and the "cycles" were counted by the test harness rather than observed
by the engine. `set_paused` now reaches the in-flight cohort, `requeue_survivors` returns a paused
survivor without its running slot, and `Inference` asserts a refused pause again after the next step.

The in-flight path sets the flag and **nothing else**. It must not clear `running`: the executor still
owns that row's device state until the step commits, and a row that drops its running slot mid-step
breaks the executor's accounting — observed as a driver death with no Python traceback, which is what
`test_ds41_pause_device.py` first found. Releasing the slot belongs to `requeue_survivors`, at the
commit boundary, like every other scheduling decision; that also keeps the rule that a pause takes
effect at a step boundary and never inside one.

The evidence for the path is `pausing_one_decode_stream_leaves_another_undisturbed`
(`crates/resin-core/tests/engine.rs`, two streams, paused mid-step) and `test_ds41_pause_device.py`
(four cards, no HTTP), which passes: 190 s, TP4, two streams with one paused mid-step and resumed,
against real KV. It discovers its own cards, so it needs no environment beyond `DS41_CKPT`.

**Pause does not free memory.** A paused stream keeps its KV. With `-np 8` the pool holds exactly
**8 sequences at 512,000 tokens**, so one paused stream pins one sequence. Several paused streams can
therefore force eviction of *other* requests' KV.

**Eviction is a drop, today.** `PagedKvResources::reset` → `CachePool::clear_request` drains the
request's page references and returns the pages to the free pool. Nothing is copied out. What survives
is whatever the prefix cache also references (`cache_refs`), and only if the prefix was published —
publishing happens at an aligned resident boundary during normal running, never as part of eviction.

**A cached prefix is always a strict, block-aligned prefix.** `publish_prefix` refuses an unaligned
length, and `restore_prefix` subtracts `replay_suffix_tokens` before searching, so the live tail — the
page being appended to — is never in the cache. Resuming from cache therefore always recomputes a
suffix.

**There is no third tier.** The prefix cache shares the *same* physical pages (`cache_refs` on the
request's own pages, no copy) and lives in the same HBM pool, so it competes for memory rather than
extending it. A DRAM tier slots in behind the same two calls — `reset` saves before releasing,
`restore_prefix` tries HBM then DRAM — and the paused-state record should carry *where the KV lives*
(resident / cached / DRAM / nowhere) from the start, so a pause that silently became an eviction is
visible rather than showing up as a mysteriously slow resume.

### The stall policy

| constant | value | why |
|---|---|---|
| `CLIENT_BUFFER_HIGH_WATER` | 256 kB | pause here: ~1,000 tokens, 10-14 s of generation at 76-100 tok/s |
| `CLIENT_BUFFER_LOW_WATER` | 64 kB | resume here: hysteresis, so a trickling client does not flap |
| `CLIENT_BUFFER_BYTES` | 1 MiB | close here: four times the pause point, the room the events in flight need when a pause lands, and a real bound on what one client can hold |
| `CLIENT_STALL_TIMEOUT` | 360 s | longer than the clients' own 300 s, so a client that gives up disconnects first |

The timeout is a **no-progress** timer reset on any delivery, not a request timer. Both closes are
the same event: `GenerationEvent::ClientTooSlow`, never `Error` — a client that stopped reading is
not a server failure, and telling it one is what makes a retry pointless.

Two details that were wrong until they were fixed. Clearing the pending buffer frees memory, not a
channel slot, so the terminal event could not be delivered in exactly the state it was written
for; the delivery pass now keeps one slot free, which is what makes the guarantee true. And
`CLIENT_BUFFER_BYTES` used to be derived-from, not enforced: `pending` could grow without limit,
and the comment described a bound nothing checked. It is a bound now.

### The error a stalled client is told

`GenerationEvent::ClientTooSlow { message }` is its own event, not an `Error` with a type field: the
protocol adapters own their taxonomy and the event should not pre-empt it.

| wire shape | type | status |
|---|---|---|
| OpenAI chat and responses, streamed | `client_too_slow` in the SSE error frame | 200 (the stream already began) |
| OpenAI chat and responses, not streamed | `client_too_slow` | 503 |
| Anthropic messages, streamed | `overloaded_error` in the SSE `error` frame | 200 |
| Anthropic messages, not streamed | `overloaded_error` | 503 |

Anthropic has no "your client stalled" type among `api_error`, `overloaded_error`, `rate_limit_error`
and `invalid_request_error`. `overloaded_error` is the one that means "this could not be served right
now, retry", which is the action a client that fell behind should take; `api_error` would say the
server broke, which is the bug. Every other `Error` keeps `server_error` / `api_error`, and a test
asserts `client_too_slow` never renders as either.

## Measured: does a stall reach inference?

The same 512-token request, read flat out, three ways:

| | time |
|---|---|
| alone | 6.84 s |
| beside 4 clients reading normally | 18.69 s |
| beside 4 clients that **stopped reading** | 18.77 s |

A stalled client costs **0.4 %** — inside the noise. The 2.7× is batching: five requests sharing one
step. So a stall does not reach inference today; *load* does, which is what concurrency is for.

Caveat: those four clients had not yet reached the 256 kB high-water mark (that needs ~4 MB of
undelivered output, given the socket buffer), so this measured the buffering regime, not the paused
one. Pausing should be strictly better — it frees a slot — but it is not measured.

### The three serving paths

| path | selected when | client output |
|---|---|---|
| distributed (`http_distributed.rs` + `inference`) | `HttpServer` over a `DistributedEngine`: one HTTP thread on the frontend rank, one inference loop per rank, joined by `inference_link` | buffers and pauses: the frontend's dispatcher; a pause travels as a command to the rank that owns the request |
| actor (`http.rs` `engines_actor`) | `HttpServer` over a local `Engine`: one thread, every model's Engine on it | buffers and pauses: the same dispatcher; a pause applies directly through `Inference::set_paused`, no command |
| replica-router (`http_replicas.rs`) | `HttpServer.register_replicas`: one one-card Engine per process, each holding its own card | buffers and pauses: the router's dispatcher; a pause travels as a name in the ingress frame |

All three now share `crates/resin-py/src/http_dispatch.rs` — the per-client buffer, the water marks,
the stall timeout and the delivery pass — so the policy cannot diverge again.

**Which one our boot uses, and why the collectives were cheap:** `boot-wright.sh` runs four ranks with
`attn_dp=1, attn_tp=4`, so the *driver* group is a single rank. The per-step votes and the two byte
collectives this branch deleted were therefore single-rank collectives: no network, and no measurable
step time to recover. The structural win is that a serving round is the engine's own gate; a
deployment with `attn_dp > 1` is where the deleted round trips would have cost something, and it is
the configuration `test_distributed_http.py` exercises.

## What remains

Still open, and still real: **5** (a paused stream should be the priority eviction victim — today
`release_where` picks the newest `turn_ordinal`, so a paused stream loses its KV by accident), **8**
(a pause that the engine refuses is re-asserted only after a step, so a step that never completes
leaves the intent unapplied; there is no engine step timeout to bound it) and **9** (the idle wait
only reaches `attn_dp = 1`). Everything else below is landed.

1. ~~**The inference loop moves to its own module** with no `resin_http` dependency.~~ Landed:
   `crates/resin-py/src/inference.rs`, and `http_distributed.rs` is the HTTP thread.
2. ~~**`Session` splits.**~~ Landed: `inference` keeps the engine side, `http_session` the frontend's.
3. ~~**The payload becomes inference types.**~~ Landed: `Admit`/`Cancel`/`Pause`/`Resume`/`Shutdown`
   in, `Report` out, over `inference_link`'s sockets. `HttpIngress`/`HttpEvents` are gone.
4. ~~**The seven votes are deleted.**~~ Landed: a round is `_Inference.round()`, which is the
   engine's own step gate. The stop agreement rides that gate's phase vote, and a frontend failure
   reaches the ranks as a `CLOSING` frame.
5. **Paused streams become the priority eviction victim.** `release_where` currently picks the newest
   `turn_ordinal`, so a paused stream loses its KV only by accident; the victim key should prefer paused
   requests, and the event should be logged with where the KV went.
6. ~~**The replica-router path** (`http_replicas.rs`) still kills on a full queue.~~ Landed: the
   router owns the client channels, so it runs the shared dispatcher; the replica owns the request and
   delivers nothing — `Session::flush()`, the destructive API, is **deleted**, so the old policy has no
   route back.
7. ~~**The local actor path** (`crates/resin-py/src/http.rs`).~~ Landed: the policy is now one module,
   `crates/resin-py/src/http_dispatch.rs` — `Client`, `Dispatch`, `Control`, the water marks, the stall
   timeout and the delivery pass — and both frontends use it. The actor applies a pause directly, on its
   own thread, through `Inference::set_paused`, because it already owns the engine. Its old test pinned
   the cancel; it is now `test_slow_client_pauses_then_resumes_without_losing_a_token`. Note that
   `Engine::set_paused_request` takes an *engine* request id, not a client id — a client id there
   silently misses, which is the same class of mistake as the pause-dropped-while-in-flight bug.
8. **No per-step pause re-assertion against a step that never completes.** `Inference` asserts a refused
   pause again after every step; a request whose step is stuck in the engine therefore keeps the intent
   unapplied until the engine returns. Bounded by the engine's own step timeout, which does not exist.
9. **The distributed idle wait only reaches `attn_dp = 1`.** `runnable` counts a request on
   another rank as work -- `placed.values().any(|rank| *rank != 0)` -- which is true for the whole
   life of any remote client, paused or not. At `attn_dp > 1` the loop therefore never waits and
   `IDLE_TIMEOUT` is dead code there, and a round costs a phase vote and a frame each way per
   iteration. Narrowing it needs the frontend to know a pause landed, which it does not: the replica
   re-asserts a refused pause after its next step, so a frontend that stopped rounding could leave a
   request paused on paper and running in fact. Unchanged from before the `Inbox`, and not reachable
   in our boot, where the driver group is one rank.

## Risks

- **Failure propagation, and the one case it does not cover.** A rank that *fails a step* is visible
  to every rank: `DistributedEngine.step` votes the phase, propagates the first error through
  `_finish`, and the commit vote carries it. A rank that *dies* between the frontend's command handoff
  and the step is **not** covered: the survivors block in the next collective until the driver group's
  Gloo timeout expires, which is 25 s in the tests and 60 minutes at boot. The votes this branch
  deleted would have surfaced it at the next round boundary instead. Closing this needs a liveness
  check on the link (a follower that has sent nothing for N seconds) rather than a per-step vote; it
  is unaddressed here.
- **Ordering.** Events from a rank reach rank 0 in order per request: one socket per follower and one
  report frame per round preserves it. A follower's report may arrive one round late, never out of
  order.
- **Bounded ingress queues.** A follower's command queue is the socket's send buffer plus the driver's
  outbox; a follower that reads nothing for 120 s fails the link. The driver never blocks on one
  follower, so one slow rank cannot stop the others' reports being read.
- **A protocol change across all four ranks** must land together: the command and report payloads are a
  private same-build archive with a version byte, and the frame kinds are the link's own.

## How it is verified

1. `grep -r resin_http` over the inference module returns nothing, and no `ConversationRequest` or
   `GenerationEvent` appears in its types. This is the requirement, checked mechanically, and it is a
   test (`tests/test_inference_boundary.py`) so it cannot regress silently.
2. Unit tests: pause/resume produces no tokens while paused and continues exactly on resume; a paused
   request does not hold a running slot; a stalled reader pauses instead of dying. Two of these need
   *two* streams to be meaningful — with one request neither blocker above is visible — so the engine
   test pauses one of two decoding streams while its step is in flight and asserts the other's token
   sequence is byte-identical to a run where nothing was paused.
3. Local four-card boot, then the stall harness: a 100 s and a 240 s stall must complete with no error,
   where they previously died at 5,669 tokens. Measured after the split: `DONE=True ERR=None`, 7,654
   chunks.
4. Cross-request: the same 512-token request alone, beside N normally-reading clients, and beside N
   stalled clients — the stalled case must stay within noise of the normal one. Measured after the
   split: 6.82 s alone, 19.02 s beside four normal readers, 18.89 s beside four stalled readers.
5. Step time with 1 client versus 8 clients, to confirm HTTP volume no longer costs step time.
   **Not measured.** With `attn_dp=1` in the serving config the driver group is one rank, so the
   collectives this branch removes were single-rank ones: the win is structural, and this check exists
   to confirm there is no regression.
6. Pause against real KV, with no HTTP anywhere: `models/gaudi/tests/test_ds41_pause_device.py` drives
   `submit`/`step`/`set_paused` on four cards and asserts a paused stream produces nothing, frees its
   slot, and resumes to the same token sequence as an unpaused reference run.
