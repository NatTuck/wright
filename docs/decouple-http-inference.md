# Decoupling HTTP from inference

Status: **the destructive half is fixed and measured; the structural half is designed and not yet
built.** A slow client can no longer destroy a request or stall a step. What remains is that the
inference thread still *contains* HTTP — it imports `resin_http`, carries `ConversationRequest` and
`GenerationEvent`, and takes part in six HTTP collectives per step.

This note is the design record for removing that. It says what is wrong, what the boundary is, what
has landed, what remains, and how each step is verified.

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
| `dd7e69b` | **A request can be paused.** `paused` on `Request<P>`, `is_paused`/`set_paused` on `Schedulable`, `EngineCore::set_paused`. Pause sets `running = false` as well, so every `is_running()`-based accounting site excludes it: a paused stream stops holding one of the `max_running_requests` slots. KV and `resident_tokens` are untouched, so resume continues exactly where it stopped. |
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
where it stopped — no cache lookup, no re-prefill, no token lost or repeated. Measured: with the
high-water mark forced to zero, a 64-token request went through **34 pause/resume cycles** and still
delivered all 64 tokens with no error.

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
| `CLIENT_BUFFER_BYTES` | 256 kB | ~1,000 tokens, 10-14 s of generation at 76-100 tok/s |
| `CLIENT_BUFFER_HIGH_WATER` | 248 kB | leaves room for the two steps still produced before the pause lands |
| `CLIENT_BUFFER_LOW_WATER` | 64 kB | hysteresis, so a trickling client does not flap |
| `CLIENT_STALL_TIMEOUT` | 360 s | longer than the clients' own 300 s, so a client that gives up disconnects first |

The timeout is a **no-progress** timer reset on any delivery, not a request timer.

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

## What remains

1. **The inference loop moves to its own module** with no `resin_http` dependency. `http_distributed.rs`
   becomes the HTTP thread.
2. **`Session` splits.** The engine side keeps `client_id ↔ engine_request_id`, `submit`, `cancel`,
   `set_paused`, `step`. The HTTP side keeps rendering, the parser, stops, scores, channels, metrics.
3. **The payload becomes inference types** (`Admit`/`Cancel`/`Pause`/`Resume`, `TokenEvent`), and
   `HttpIngress`/`HttpEvents` go away.
4. **The seven votes are deleted**, because `DistributedEngine.step` already gates on phase,
   participation and failure. Ingress and events move to point-to-point delivery.
5. **Paused streams become the priority eviction victim.** `release_where` currently picks the newest
   `turn_ordinal`, so a paused stream loses its KV only by accident; the victim key should prefer paused
   requests, and the event should be logged with where the KV went.
6. **The replica-router path** (`http_replicas.rs`) still kills on a full queue. It has the same defect
   and only gained diagnostic logging here.

## Risks

- **Failure propagation.** The votes exist so a rank that dies is visible before anyone blocks on it.
  Deleting them leans on `DistributedEngine`'s first-error gate; that gate must be shown to cover the
  cases the votes covered, including a rank that dies between the ingress handoff and the step.
- **Ordering.** Events from a rank must reach rank 0 in order per request. A socket preserves order;
  the gather's "rank 0 keeps its native packet" fast path does not survive for ranks 1..N.
- **Bounded ingress queues.** Point-to-point delivery needs per-rank queues, and a policy for a rank
  whose queue fills — the same backpressure question, one level down.
- **A protocol change across all four ranks** must land together.

## How it is verified

1. `grep -r resin_http` over the inference module returns nothing, and no `ConversationRequest` or
   `GenerationEvent` appears in its types. This is the requirement, checked mechanically.
2. Unit tests: pause/resume produces no tokens while paused and continues exactly on resume; a paused
   request does not hold a running slot; a stalled reader pauses instead of dying.
3. Local four-card boot, then the stall harness: a 100 s and a 240 s stall must complete with no error,
   where they previously died at 5,669 tokens.
4. Cross-request: the same 512-token request alone, beside N normally-reading clients, and beside N
   stalled clients — the stalled case must stay within noise of the normal one.
5. Step time with 1 client versus 8 clients, to confirm HTTP volume no longer costs step time.
