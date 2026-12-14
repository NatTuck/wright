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

// THE BLOCK DEADLINE, and the policy it belongs to.
//
// There were eight waits in runtime.cpp with NO bound at all: the H2D and D2H copies, the ring upload's slot
// event, rg_sync, rg_sync_all, grow_workspace's drain before it frees, and destroy_context's drain before it
// destroys. A rank that hung in any of them wrote no capture, published no message, opened no DFA window, and was
// killed by Synapse's 600 s no-progress TDR with nothing on disk. That is the mechanical reason this project has
// never had a dump from the rank that was actually stuck -- every capture it owns came from a bystander.
//
// So every one of them is now bounded by this, and on expiry it CAPTURES, PUBLISHES, TELLS THE GROUP and EXITS.
// It does not return: a stuck stream has no recovery, and a caller that could carry on would carry on into the
// same block.
//
// WHY 5 s, AND WHAT THAT ARGUMENT IS ACTUALLY WORTH.
//
// The bound is on a STREAM POSITION, not on a copy. Every one of these waits is "record where the stream is, then
// wait for it", so it waits for the copy AND for everything queued ahead of it. That matters: the safety of 5 s
// depends on how much work can legitimately be ahead, not on how long a copy takes.
//
// The largest measured queue-ahead is ONE PREFILL CHUNK. wedge8's own TIMINGS line for a chunk reads `wall 2903.0`
// ms (and 2144.5, 1705.3, 2883.9 for the others in that round), and the engine's lookahead is one chunk. 5 s is
// ~1.7x that. The copies themselves are far below it (a 32 MiB staging copy is ~71 ms at the measured ~450 MB/s).
//
// THAT IS A MARGIN OVER A MEASURED MAXIMUM, NOT A PROOF, and the difference matters to whoever reads this next: a
// slower configuration -- a longer chunk, a bigger batch, a busier host -- can put more than 5 s in the queue and
// fire this on a healthy rank. `RESIN_BLOCK_WAIT_S` is the answer to that, and a run that expects long chunks
// should raise it. An earlier version of this comment claimed a legitimate step had measured 5,842 ms; that figure
// was the delta between two entries of the step ring six program runs apart, not one step, and it is withdrawn.
//
// The two waits that must stay longer are deliberately NOT on this deadline: the step wait (60 s -- its bound is a
// whole step plus its collectives, not one chunk, and it is the one path that opens the DFA window) and
// `dfa_window` itself (720 s, because holding the rank open for Synapse's dump is its entire job).
//
// AND IT IS NOT A LATENCY WIN. Waiting on an event instead of calling `synStreamSynchronize` waits for the SAME set
// of operations -- the event completes when everything ahead of it completes. What changes is the mechanism: a
// blocking driver call becomes a 50 us polled query, which is what lets the wait have a deadline, a kind and a
// caller line at all. It is not a cheaper drain, and nothing here should be read as one.
//
// WHAT IT IS NOT. It is not a fix and it is not a diagnosis. It converts a silent 600 s death into a named
// 5 s failure with a file beside it, which is what makes the next stall attributable at all.
constexpr int64_t BLOCK_DEFAULT_NS = int64_t(5) * 1'000'000'000;

// THE ONE RATE the nominal figure uses: ~450 MB/s, which is what this engine's HCCL collectives measured at bs1
// (168 us for a 20 KB all-reduce, 514 us at bs8 -- commit 13a1423, "the small-message transport signature"). It is
// a transport figure, so it is used only to say what a COPY of a known size should have cost. A wait whose size is
// not known -- a stream drain, which waits for whatever happens to be queued -- gets no nominal figure at all
// rather than a made-up one, and says so.
constexpr double TRANSPORT_BYTES_PER_SECOND = 450.0e6;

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

// Parse a seconds-valued deadline: seconds, positive; anything else (unset, empty, zero, negative, text) is
// `fallback`. Never unbounded: there is no value that means "wait forever".
//
// `fallback` is a parameter because the file now has two deadlines with different defaults -- the step wait's 60 s
// (DEFAULT_NS) and the block policy's 5 s (BLOCK_DEFAULT_NS). It defaults to DEFAULT_NS so that every existing
// caller keeps the bound it was written against, and the block policy passes its own explicitly.
inline int64_t deadline_ns_from_env(const char* env, int64_t fallback = DEFAULT_NS) {
    if (!env || !*env) return fallback;
    char* end = nullptr;
    double seconds = strtod(env, &end);
    // The whole string must be the number, after optional trailing spaces: "1m" is not one
    // second (which would fail every real step) but the fallback. "60s" is refused for the same
    // reason. A finite, positive number, and not so large that the nanosecond count overflows
    // int64 (~292 years): "inf", "1e300", "0", "-5" and text are all the fallback.
    while (end && *end == ' ') end++;
    if (!end || *end != '\0') return fallback;
    if (end == env || !(seconds > 0.0) || !std::isfinite(seconds) || seconds > 1e9) return fallback;
    return int64_t(seconds * 1e9);
}

// `RESIN_BLOCK_WAIT_S`: the block deadline, default 5 s. `0` is NOT "off" here -- it is refused as invalid and
// gives the 5 s default, because an unbounded block wait is the defect this exists to remove. A run that wants a
// longer bound states it.
inline int64_t block_deadline_ns_from_env(const char* env) {
    return deadline_ns_from_env(env, BLOCK_DEFAULT_NS);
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

// The head of the error a BLOCK deadline produces (`RESIN_BLOCK_WAIT_S`). Composed in the same shape as
// `expire_message` above, deliberately: the two lines describe the same kind of event and are compared across
// ranks by eye and by script, so a formatting difference between them is a difference someone will spend an hour
// explaining.
//
// THE BLOCK WAIT'S LINE. The shape is the one this project needed and never had: WHAT was attempted, what it
// SHOULD have cost, what it actually cost, WHERE in our code it was issued, which step it was in, and where the
// capture is.
//
//   block wait: a device-to-host download (chunk) at runtime.cpp:1187, 33554432 bytes, should take ~74.6 ms at the
//     measured 450 MB/s, but took 5.0 s, so this rank gave up; program run 872 (recipe draft, 33280 collectives
//     issued, last was draft_out: all_gather); capture /.../diag-...txt
//
// THE NOMINAL FIGURE IS FREE. It is the call site's byte count over one measured rate constant, computed on the
// expiry path only. An earlier draft kept a running maximum and a count per kind so the figure could be this run's
// own measurement -- two atomics and an extra clock read on EVERY wait, in an engine whose problem is that it is
// too slow. The diagnostics are not allowed to cost anything on the path they observe.
//
// `bytes == 0` means the call site does not know the size (a stream drain waits for whatever is queued), and the
// line says that rather than inventing a bound. `file`/`line` are the call site's, passed with __FILE__/__LINE__ so
// they cannot drift from the code.
struct BlockReport {
    const char* what = "?";
    const char* file = "?";
    int line = 0;
    int64_t deadline_ns = 0;
    int64_t bytes = 0;
    const char* recipe = nullptr;
    int64_t run = -1;
    int64_t collectives = 0;
    const char* site = nullptr;
    const char* kind = nullptr;
};

inline void block_message(char* out, size_t size, const BlockReport& r) {
    // "layer 36: all_gather", composed as `expire_message` composes it, so the two artifacts of one stall cannot
    // disagree about where the host was.
    char where[160];
    const bool has_site = r.site && *r.site;
    const bool has_kind = r.kind && *r.kind;
    if (has_site && has_kind) snprintf(where, sizeof(where), "%s: %s", r.site, r.kind);
    else if (has_site) snprintf(where, sizeof(where), "%s", r.site);
    else if (has_kind) snprintf(where, sizeof(where), "%s", r.kind);
    else snprintf(where, sizeof(where), "?");
    char expected[160];
    if (r.bytes > 0) {
        const double nominal_ns = double(r.bytes) / TRANSPORT_BYTES_PER_SECOND * 1e9;
        snprintf(expected, sizeof(expected),
                 "%lld bytes, should take ~%.1f %s at the measured %.0f MB/s", (long long)r.bytes,
                 nominal_ns < 1e6 ? nominal_ns / 1e3 : nominal_ns / 1e6, nominal_ns < 1e6 ? "us" : "ms",
                 TRANSPORT_BYTES_PER_SECOND / 1e6);
    } else {
        snprintf(expected, sizeof(expected), "no known size (it waits for whatever is queued)");
    }
    snprintf(out, size,
             "block wait: %s at %s:%d, %s, but took %.1f s, so this rank gave up; program run %lld "
             "(recipe %s, %lld collectives issued, last was %s); device wedged or ranks diverged",
             (r.what && *r.what) ? r.what : "?", (r.file && *r.file) ? r.file : "?", r.line, expected,
             double(r.deadline_ns) / 1e9, (long long)r.run,
             (r.recipe && *r.recipe) ? r.recipe : "?", (long long)r.collectives, where);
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
