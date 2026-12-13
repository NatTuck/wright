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
/// The COLLECTIVE gate spins this long before it starts sleeping. Every `nanosleep(SLEEP_NS)` rounds a completed
/// collective up to the next 50 us boundary, and at 81 collectives a step that is up to ~4 ms of pure
/// quantization (measured: `ccl_wait` 16.6 ms at bs1, 205 us a gate, ~1.96 polls a gate). Spinning briefly
/// removes the rounding for a collective that completes quickly while still yielding the CPU -- and the wedge
/// deadline still works -- for one that does not.
constexpr int64_t COLLECTIVE_SPIN_NS = 500'000;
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
// 600 s no-progress TDR, after a ten-minute hang in which the server was "healthy" and admitted
// nothing.
//
// The gate: after every collective the host records one event (COLLECTIVE_SLOT) on the stream and
// polls it through the SAME bounded poll as the step event. A collective that does not retire is
// then a NAMED failure at the collective within RESIN_EVENT_WAIT_S, with the collective's ordinal and
// kind on the line. It does NOT retry, re-issue or recover: after a deadline the device state is
// unknown (the post-accept contract), and a fault is surfaced, never papered over.
//
// What the gate can and cannot say. It observes ONE fact: this rank's collective N did not complete
// within the deadline. It does NOT know why. The measured cause was a lost network completion, but a
// wedged operation earlier on the same stream, or a peer that is slow or late for its own reasons,
// produce the same event. So the message names the collective and hedges the cause; what tells the
// cases apart AFTER the fact is the diag capture's device state (idle/busy engine mask, utilisation,
// first-free sync indices, drop and reset counters) read against the step ring's tail -- an earlier
// wedged op leaves its engine busy with the collective not yet issued; a lost completion leaves
// every compute engine idle with the collective outstanding. (The per-queue outstanding counts that
// the DFA, and the gate's default path exits before the TDR that writes it: a recurrence that needs
// them must set RESIN_COLLECTIVE_DFA_WAIT_S >= 660 so the window outlasts the 600 s TDR.)
// And the peers do not name this rank: each rank waits on its own collectives, so the others
// fail at their own gate (or at their step-channel frame when this rank stops replying) with their
// own ordinal on the line; comparing the counts across ranks is the discriminator, and it is read
// from the per-rank captures, not from one rank's message.
//
// Happy path, stated accurately. An event record is a stream marker, not a kernel or a copy: the gate
// adds NO device work, and the stream's work is byte-identical. But the gate IS a host block inside
// every collective: before, the host issued collective N and ran ahead (launching layer N+1 ... up
// to the step's end) and blocked only at the step's end event; now it blocks on N before issuing N+1.
// So at most ONE collective is in flight per rank, and the device can idle for the poll's latency
// (~50 us cadence) at each of the ~81 collectives of a verify step. MEASURED on the warm TP4 server,
// same request class: 1-row 3/3 step 26.0 -> 26.7 ms (+2.7 %), 2-row 0/6 16.8 -> 17.0 ms, decode
// tok/s unchanged (median 153/154 -> 152/149).
//
// A hypothesis, explicitly UNPROVEN: that one-collective-in-flight is also what PREVENTED the wedge
// in the three clean cold boots under the gate (repro6/7/8, versus 2 of 2 cold boots wedged without
// it). The measured fault was a lost completion; nothing in the evidence says the host's run-ahead
// depth caused it, and three clean boots do not establish a mechanism. The falsifier: gate only every
// Nth collective (or queue several collectives before the gate) and run the same cold-boot campaign
// -- if the wedge returns, the depth is the preventative and the gate can be made cheaper with the
// same effect; if it stays away, the prevention is the bounded wait itself (or the boots were lucky)
// and the per-collective block is the price. Do not claim prevention by stream timing on this
// evidence; run the falsifier.

// The event slot the gate records. Beside the fence's 63 (step.rs FENCE_SLOT): both are the step
// path's own, below anything a model allocates through `event_slots` (which hands out from 0 and
// must ceiling below these three).
constexpr int COLLECTIVE_SLOT = 62;

// One poll of the gate: the same decision as the step event's wait, on the collective's own event.
inline Verdict collective_gate_poll(int status, int busy, int64_t now, int64_t deadline) {
    return poll(status, busy, now, deadline);
}

// The head of the error a collective's deadline produces. `collective` is the rank's running count of
// collectives issued (g_ccl_count): every rank of a group issues the same collectives in the same
// order, so the counts in the per-rank captures compare directly (repro4: three followers 11 short at
// the head's all-gather; repro5: the driver 1 short at a layer reduce). The cause is hedged: the gate
// observed a collective that did not complete, which is what a lost completion, an earlier wedged op
// on the stream, or a slow peer all look like from here. The runtime appends the step ring's tail.
inline void collective_expire_message(char* out, size_t size, int slot, int64_t collective,
                                      const char* kind, int64_t deadline_ns, const char* recipe,
                                      int64_t run, int64_t collectives) {
    snprintf(out, size,
             "collective wait: slot %d collective %lld (%s) pending after %.0f s (recipe %s, program run %lld, collectives %lld); the collective did not complete -- a lost network completion, an earlier wedged op on this stream, or a slow peer all read this way; compare the ranks' collective counts",
             slot, (long long)collective, (kind && *kind) ? kind : "?", double(deadline_ns) / 1e9,
             (recipe && *recipe) ? recipe : "?", (long long)run, (long long)collectives);
}

// The DFA window's cap, from RESIN_DFA_WAIT_S. The window blocks the rank in synEventSynchronize so
// Synapse's 600 s no-progress TDR can write its DFA, and a cap that fires first loses the dump. The
// dump is not small -- 2026-12-08 22:31: dfa_log 56 MB, dfa_api 4.7 MB, synapse_runtime 284 MB,
// written ~100 s after the TDR -- so the old 660 left that and nothing more. Default 720 s or more.
// Parsed like deadline_ns_from_env: the whole string must be a finite non-negative number of seconds
// (after optional trailing spaces), else the default. BEHAVIOUR CHANGE from the first version, which
// took any leading number and treated an unparsable value as the default too but accepted "60s";
// now "60s" is the default, as for the step deadline. 0 still skips the window (no dump).
constexpr int64_t DFA_CAP_DEFAULT_NS = int64_t(720) * 1'000'000'000;

inline int64_t dfa_cap_ns_from_env(const char* env) {
    if (!env || !*env) return DFA_CAP_DEFAULT_NS;
    char* end = nullptr;
    double seconds = strtod(env, &end);
    while (end && *end == ' ') end++;
    if (!end || *end != '\0') return DFA_CAP_DEFAULT_NS;
    // The seconds <= 1e9 bound (as deadline_ns_from_env has): 1e10 s overflows int64 nanoseconds and
    // would wrap into a NEGATIVE cap, which the window reads as "skip" while the message says <= 0.
    if (end == env || !std::isfinite(seconds) || seconds < 0.0 || seconds > 1e9) return DFA_CAP_DEFAULT_NS;
    return int64_t(seconds * 1e9);
}

// The collective gate's entry guard. The device id is a uint32_t handle (synapse_api_types.h:85) and a
// correctly acquired card can have id 0: the first per-context gate (ee6bd38) tested `!g_dev` and
// refused every collective on module 4 with "no device" at the first warm-up step (repro9). The
// runtime's other entry points guard on `g_init`, the acquire's own flag; so does the gate.
inline bool gate_device_open(bool init, uint32_t dev) {
    (void)dev;  // the id's VALUE says nothing: 0 is a valid, acquired device
    return init;
}

// The collective gate's own DFA window, from RESIN_COLLECTIVE_DFA_WAIT_S (seconds). The step wait's
// window (above) exists so the TDR's dump lands before the process goes; for a COLLECTIVE deadline the
// gate's own capture already holds what the probe can see (idle/busy state, sync indices, drop/reset
// counters, the step ring, the ordinal), and a 600 s block before the error is published is the
// ten-minute hang this gate exists to end. So the gate's window defaults to 0: capture, name the
// collective, fail, within RESIN_EVENT_WAIT_S of the stall. A deployment that wants SCAL's dump --
// and specifically the per-queue outstanding counts the DFA carries and the probe does not -- sets
// this >= 660 so the window outlasts the TDR. Parsed as above.
constexpr int64_t COLLECTIVE_DFA_CAP_DEFAULT_NS = 0;

inline int64_t collective_dfa_cap_ns_from_env(const char* env) {
    if (!env || !*env) return COLLECTIVE_DFA_CAP_DEFAULT_NS;
    char* end = nullptr;
    double seconds = strtod(env, &end);
    while (end && *end == ' ') end++;
    if (!end || *end != '\0') return COLLECTIVE_DFA_CAP_DEFAULT_NS;
    // The seconds <= 1e9 bound (as deadline_ns_from_env has): a larger value overflows int64
    // nanoseconds and would wrap negative, silently skipping the window.
    if (end == env || !std::isfinite(seconds) || seconds < 0.0 || seconds > 1e9) return COLLECTIVE_DFA_CAP_DEFAULT_NS;
    return int64_t(seconds * 1e9);
}

}  // namespace wait
