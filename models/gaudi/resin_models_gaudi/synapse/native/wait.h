// Bounded event waits: the decision, with no Synapse and no clock of its own, so it is unit-tested
// with a fake clock (wait_test.cpp). runtime.cpp drives it with synEventQuery and rg_now_ns.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace wait {

// Poll cadence between checks: ~50 us. Short enough that a completed wait is noticed promptly
// beside a ~1 ms step; long enough to keep the host idle rather than spinning a core.
constexpr int64_t SLEEP_NS = 50'000;
// Default deadline, in nanoseconds. 60 s is ~60x the worst step observed: a cold 232k prefill is
// many ~1 s steps, not one long one, so no legitimate step waits a minute. RESIN_EVENT_WAIT_S
// overrides it (read once, by the caller). The time of one prefill CHUNK at the longest context
// is not measured: a deployment that sees healthy steps hit this should raise the variable.
// Scope: this bounds the step path's event waits only. The H2D/ring upload waits and the stream
// synchronisations elsewhere in runtime.cpp still block unbounded, so a wedge there keeps the
// old blind window.
constexpr int64_t DEFAULT_NS = int64_t(60) * 1'000'000'000;

enum class Verdict { Pending, Done, Failed, Expired };

// `synSuccess`: the query says the event's work is done.
constexpr int SUCCESS = 0;

// One poll's verdict. `status` is the query's; `busy` is the platform's "not yet completed"
// status, which the caller supplies -- runtime.cpp passes `synBusy`. It is a parameter and not a
// literal here for a reason worth recording: this header is deliberately free of the SDK so it
// can be unit-tested without Synapse, and the first version of it compared against `1` on the
// belief that busy was 1. It is 22 on Gaudi 2 (habanalabs synapse_common_types.h:95), so every
// in-flight event -- which is every event of a multi-chunk prefill -- read as a FAILURE, and a
// healthy 20,939-token prefill died on the first chunk boundary. Taking the value from the
// caller makes the SDK's own enum the only source of truth and leaves nothing here to get wrong.
inline Verdict poll(int status, int busy, int64_t now, int64_t deadline) {
    if (status == SUCCESS) return Verdict::Done;
    if (status != busy) return Verdict::Failed;
    if (now >= deadline) return Verdict::Expired;
    return Verdict::Pending;
}

// Parse RESIN_EVENT_WAIT_S: seconds, positive; anything else (unset, empty, zero, negative, text)
// is the default. Never unbounded: there is no value that means "wait forever".
inline int64_t deadline_ns_from_env(const char* env) {
    if (!env || !*env) return DEFAULT_NS;
    char* end = nullptr;
    double seconds = strtod(env, &end);
    // The whole string must be the number, after optional trailing spaces: "1m" is not one
    // second (which would fail every real step) but the default. "60s" is refused for the same
    // reason. A finite, positive number, and not so large that the nanosecond count overflows
    // int64 (~292 years): "inf", "1e300", "0", "-5" and text are all the default.
    while (end && *end == ' ') end++;
    if (!end || *end != '\0') return DEFAULT_NS;
    if (end == env || !(seconds > 0.0) || !std::isfinite(seconds) || seconds > 1e9) return DEFAULT_NS;
    return int64_t(seconds * 1e9);
}

// The consecutive-deadline counter the host prints on the error line. There is NO give-up policy
// behind it: the first deadline is fatal for the step by the host's post-accept contract (the
// device state is unknown), so the process stops at one and the container's restart policy
// fires. The count only makes a RUN visible should a wait path ever be made survivable.
// Reset by a completed wait.
struct Timeouts {
    int64_t count = 0;
    void done() { count = 0; }
    void expired() { count += 1; }
};

// The head of the error a deadline produces; the runtime appends the step ring's tail after it
// (rg_step_ring_tail), which is the cross-rank hang discriminator: every rank of a group issues
// the same collectives in the same order when they agree, so the Error lines of the ranks that
// timed out must carry equal collective counts -- equal, the device wedged; different, the ranks
// diverged. `collectives` is the rank's running count at the stall; `run` is the host's count of
// program runs, not the engine's step id. Kept short: the message shares a 1024-byte buffer
// with the tail, and the tail is the point.
inline void expire_message(char* out, size_t size, int slot, int64_t deadline_ns,
                           const char* recipe, int64_t run, int64_t collectives) {
    snprintf(out, size,
             "event wait: slot %d pending after %.0f s (recipe %s, program run %lld, collectives %lld); device wedged or ranks diverged",
             slot, double(deadline_ns) / 1e9, (recipe && *recipe) ? recipe : "?", (long long)run,
             (long long)collectives);
}

// ---- the collective gate
//
// The fault this names (measured 2026-12-08, scal_log 16:06 / 22:30 x3 / 22:51): an HCCL AllGather is
// issued by every rank in the same order, three ranks' devices retire it, and ONE rank's network
// completion never arrives (`network_completion_queue_*_00` short by exactly the collectives it is
// waiting on, every other queue idle, no NIC error). The collective was fire-and-forget on the compute
// stream, so the host first noticed at the END of the step's event wait -- or, under
// RESIN_STEP_SYNC, in an unbounded synStreamSynchronize -- and the only diagnostic was Synapse's
// 600 s no-progress TDR. With the fence off, the peers are left in their step-channel gate for the
// whole window and the driver's gate has no deadline.
//
// The gate: after every collective the host records one event (COLLECTIVE_SLOT) on the stream and
// polls it through the SAME bounded poll as the step event. A lost completion is then a named
// failure at the collective, within RESIN_EVENT_WAIT_S, on the victim rank -- and the peers fail at
// their gate with that rank named. It does NOT retry, re-issue or recover: a lost completion is a
// fault to be surfaced (wait.h's post-accept contract: the device state is unknown after one).
//
// Happy path, from the code: an event record is a stream marker, not a kernel or a copy -- no device
// work is added; and the host was already going to block on this stream's completion at the step's
// end event. The gate moves that one host-side observation forward to each collective. The cost is
// one synEventRecord plus a host poll per collective (~81 per verify step), and the step's own end
// event is unchanged.

// The event slot the gate records. Beside the fence's 63 (step.rs FENCE_SLOT): both are the step
// path's own, below anything a model allocates through `event_slots` (which hands out from 0).
constexpr int COLLECTIVE_SLOT = 62;

// One poll of the gate: the same decision as the step event's wait, on the collective's own event.
inline Verdict collective_gate_poll(int status, int busy, int64_t now, int64_t deadline) {
    return poll(status, busy, now, deadline);
}

// The head of the error a collective's deadline produces. `collective` is the rank's running count of
// collectives issued (g_ccl_count): every rank of a group issues the same collectives in the same
// order, so the peers compare their own count against the victim's and the difference says how far
// past the lost one they got (repro4: the three followers 11 short at the head's all-gather; repro5:
// the driver 1 short at a layer reduce). The runtime appends the step ring's tail, as for a step wait.
inline void collective_expire_message(char* out, size_t size, int slot, int64_t collective,
                                      const char* kind, int64_t deadline_ns, const char* recipe,
                                      int64_t run, int64_t collectives) {
    snprintf(out, size,
             "collective wait: slot %d collective %lld (%s) pending after %.0f s (recipe %s, program run %lld, collectives %lld); a network completion was lost on this rank -- compare the peers' collective counts",
             slot, (long long)collective, (kind && *kind) ? kind : "?", double(deadline_ns) / 1e9,
             (recipe && *recipe) ? recipe : "?", (long long)run, (long long)collectives);
}

// The DFA window's cap, from RESIN_DFA_WAIT_S. The window blocks the rank in synEventSynchronize so
// Synapse's 600 s no-progress TDR can write its DFA, and a cap that fires first loses the dump. The
// dump is not small -- 2026-12-08 22:31: dfa_log 56 MB, dfa_api 4.7 MB, synapse_runtime 284 MB,
// written ~100 s after the TDR -- so the old 660 left that and nothing more. Default 720 s or more;
// 0 skips the window (documented); anything unparsable or negative is the default.
constexpr int64_t DFA_CAP_DEFAULT_NS = int64_t(720) * 1'000'000'000;
constexpr int64_t DFA_CAP_MAX_S = 1e9;

inline int64_t dfa_cap_ns_from_env(const char* env) {
    if (!env || !*env) return DFA_CAP_DEFAULT_NS;
    char* end = nullptr;
    double seconds = strtod(env, &end);
    if (end == env || !std::isfinite(seconds) || seconds < 0.0 || seconds > DFA_CAP_MAX_S) return DFA_CAP_DEFAULT_NS;
    return int64_t(seconds * 1e9);
}

}  // namespace wait
