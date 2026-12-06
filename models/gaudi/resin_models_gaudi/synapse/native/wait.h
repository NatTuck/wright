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
// Consecutive waits that hit the deadline before the host stops admitting and exits, so the
// container's restart policy fires promptly: one may be a slow device, a run is a wedged one.
constexpr int64_t GIVEUP = 3;
// Default deadline, in nanoseconds. 60 s is ~60x the worst step observed: a cold 232k prefill is
// many ~1 s steps, not one long one, so no legitimate step waits a minute. RESIN_EVENT_WAIT_S
// overrides it (read once, by the caller).
constexpr int64_t DEFAULT_NS = int64_t(60) * 1'000'000'000;

enum class Verdict { Pending, Done, Failed, Expired };

// One poll's verdict. `status` is the query's: 0 done, 1 busy (synBusy), anything else a failure.
inline Verdict poll(int status, int64_t now, int64_t deadline) {
    if (status == 0) return Verdict::Done;
    if (status != 1) return Verdict::Failed;
    if (now >= deadline) return Verdict::Expired;
    return Verdict::Pending;
}

// Parse RESIN_EVENT_WAIT_S: seconds, positive; anything else (unset, empty, zero, negative, text)
// is the default. Never unbounded: there is no value that means "wait forever".
inline int64_t deadline_ns_from_env(const char* env) {
    if (!env || !*env) return DEFAULT_NS;
    char* end = nullptr;
    double seconds = strtod(env, &end);
    // A finite, positive number of seconds, and not so large that the nanosecond count overflows
    // int64 (~292 years): "inf", "1e300", "0", "-5" and text are all the default.
    if (end == env || !(seconds > 0.0) || !std::isfinite(seconds) || seconds > 1e9) return DEFAULT_NS;
    return int64_t(seconds * 1e9);
}

// The consecutive-timeout counter the host reads after an error. Reset by a completed wait.
struct Timeouts {
    int64_t count = 0;
    void done() { count = 0; }
    void expired() { count += 1; }
    bool give_up() const { return count >= GIVEUP; }
};

// The error a deadline produces, naming the recipe and the step the caller was waiting for.
inline void expire_message(char* out, size_t size, int slot, int64_t deadline_ns,
                           const char* recipe, int64_t step) {
    snprintf(out, size,
             "event wait: slot %d still pending after %.0f s (recipe %s, step %lld); the device is wedged "
             "or the step's collectives diverged across ranks",
             slot, double(deadline_ns) / 1e9, (recipe && *recipe) ? recipe : "?", (long long)step);
}

}  // namespace wait
