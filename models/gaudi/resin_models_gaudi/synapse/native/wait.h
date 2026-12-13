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
//
// `site` and `kind` are WHERE THIS RANK HAD GOT TO: the section it was in when it issued the last
// collective (rg_ccl_site, e.g. "layer 36") and that collective's kind (rg_ccl_last_kind, e.g.
// "all_gather"). The site is recorded PER COLLECTIVE, not read from the section the host named most
// recently: every program that walks a step names sections, including the sampler's io program after
// the step's collectives, so the most recent name is where the host went NEXT. The wording is
// deliberately "last collective", NOT "the collective": the host runs ahead of the device now (the
// per-collective gate is gone), so the collective that is stuck is AT OR BEFORE this ordinal -- this
// names the region of the stream to look at, not the stuck op. Both are null-safe, and composed so an
// absent half does not print a stray colon.
inline void expire_message(char* out, size_t size, int slot, int64_t deadline_ns,
                           const char* recipe, int64_t run, int64_t collectives,
                           const char* site, const char* kind) {
    char where[160];
    const bool has_site = site && *site;
    const bool has_kind = kind && *kind;
    if (has_site && has_kind) snprintf(where, sizeof(where), "%s: %s", site, kind);
    else if (has_site) snprintf(where, sizeof(where), "%s", site);
    else if (has_kind) snprintf(where, sizeof(where), "%s", kind);
    else snprintf(where, sizeof(where), "?");
    snprintf(out, size,
             "event wait: slot %d pending after %.0f s (recipe %s, program run %lld, collectives %lld (last collective %s; last issued, the stall is at or before it)); device wedged or ranks diverged",
             slot, double(deadline_ns) / 1e9, (recipe && *recipe) ? recipe : "?", (long long)run,
             (long long)collectives, where);
}

// ---- the collective gate, and why it is gone
//
// The fault that motivated it (measured 2026-12-08, scal_log 16:06 / 22:30 x3 / 22:51): an HCCL AllGather
// whose network completion never arrived on ONE rank, fire-and-forget on the compute stream, first noticed at
// the END of the step's event wait and diagnosed only by Synapse's 600 s no-progress TDR.
//
// The gate recorded one event per collective on the stream and waited for it through this same bounded poll,
// which named the collective within RESIN_EVENT_WAIT_S. It worked, and it cost the thing it was built inside:
// MEASURED 13.6 ms of a 19.9 ms bs1 decode step (81 collectives x ~168 us), with `ccl_kernel` 0.0 at every gate
// -- the host arriving after the device was already done. Upstream wright reaches 70+ tok/s at bs1 with the same
// HCCL collectives and no per-collective wait, so the wait, not the collective, was the cost.
//
// So the wait is the STEP's end event again (upstream's shape): one bounded poll per step, not 81. What the
// gate's line carried is carried here instead -- the collective count (the cross-rank divergence
// discriminator), the recipe, the program run, the section (`rg_ccl_site`, the layer) and the kind of the last
// collective issued (`rg_ccl_last_kind`), the step ring's tail, the diag capture, and RESIN_DFA_WAIT_S's 720 s
// window so SCAL's TDR dump lands. The gate's own 0-second DFA window went with it: the step wait is the only
// deadline now, and it must never be the shorter one.
//
// What is lost, stated plainly: the gate could say WHICH collective did not retire. The step wait cannot --
// with the host able to run ahead, the stuck collective is at or before the last one issued. That is why the
// message says "last collective" and not "the collective".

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

}  // namespace wait
