// Unit tests of the bounded event wait's decision (wait.h), with a fake clock and a fake query.
// No device, no Synapse: built and run by tests/test_synapse.py::test_bounded_event_wait.
//   g++ -std=c++17 -Wall -I<native> wait_test.cpp -o wait_test && ./wait_test
#include "wait.h"
#include <cstdlib>
#include <string>

// The busy status comes from the SDK's own enum when its header is there, so this test can never
// disagree with the platform about what "not yet completed" is -- the earlier version hardcoded
// `1` and was decoration, which is how a healthy prefill came to be failed in production. A
// runner without the SDK uses the pinned copy, and tests/test_synapse_wait.py checks the pin
// against the header (line and value) when it can read it.
#if __has_include(<habanalabs/synapse_common_types.h>)
#include <habanalabs/synapse_common_types.h>
static constexpr int kBusy = synBusy;
#else
static constexpr int kBusy = 22;  // synBusy, habanalabs synapse_common_types.h:95 (1.24.2)
#endif
// The two values the first version confused: busy is neither success nor 1.
static_assert(kBusy != wait::SUCCESS, "the busy status is not success");
static_assert(kBusy != 1, "the busy status is not 1 (it is 22 on Gaudi 2)");

static int failures = 0;
#define CHECK(cond) \
    do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

// A fake event: busy until the clock reaches `ready_at`, then done. Fails the query outright
// when `status` is set to something other than busy.
struct FakeEvent {
    int64_t ready_at;
    int status = kBusy;  // the real busy status
};

// Drive the production decision the way runtime.cpp does, on a fake clock: the loop is the
// caller's, so this is the contract, not the production loop itself.
struct Clock {
    int64_t now = 1'000'000'000;
    int64_t advance() { return now += wait::SLEEP_NS; }
};

// Returns 0 done, -1 expired, -2 failed; polls as the runtime does until one of them.
static int drive(FakeEvent& event, Clock& clock, int64_t deadline_ns, int& polls) {
    int64_t deadline = clock.now + deadline_ns;
    for (;;) {
        int status = clock.now >= event.ready_at ? wait::SUCCESS : event.status;
        polls++;
        switch (wait::poll(status, kBusy, clock.now, deadline)) {
            case wait::Verdict::Done: return 0;
            case wait::Verdict::Failed: return -2;
            case wait::Verdict::Expired: return -1;
            case wait::Verdict::Pending: clock.advance(); break;
        }
    }
}

static void a_pending_event_within_the_deadline_completes() {
    FakeEvent event{1'000'000'000 + 3 * wait::SLEEP_NS};
    Clock clock;
    int polls = 0;
    CHECK(drive(event, clock, wait::DEFAULT_NS, polls) == 0);
    CHECK(polls == 4);  // three busy polls, then done
}

static void a_wedged_event_expires_at_the_deadline_not_before() {
    FakeEvent event{INT64_MAX / 2};  // never ready
    Clock clock;
    int64_t deadline_ns = 10 * wait::SLEEP_NS;
    int polls = 0;
    int64_t started = clock.now;
    CHECK(drive(event, clock, deadline_ns, polls) == -1);
    // Polled until the deadline: the last poll is at or after it, and not one sleep before.
    CHECK(clock.now >= started + deadline_ns);
    CHECK(clock.now < started + deadline_ns + 2 * wait::SLEEP_NS);
    // ~50 us cadence: a 500 us deadline is ~10 polls, not thousands (a spin) and not one (a block).
    CHECK(polls >= 10 && polls <= 13);
}

// The regression that cost a healthy 20,939-token prefill its request: an in-flight event is the
// NORMAL case, and its status must read as Pending, never as a failure. The value is the SDK's.
static void the_real_busy_status_is_pending_not_a_failure() {
    CHECK(kBusy == 22 || kBusy == synBusy);  // 22 on Gaudi 2; from the header when it is there
    const int64_t deadline = 1'000 + wait::DEFAULT_NS;
    CHECK(wait::poll(kBusy, kBusy, 1'000, deadline) == wait::Verdict::Pending);
    CHECK(wait::poll(kBusy, kBusy, 1'000, deadline) != wait::Verdict::Failed);
    // A literal 1 must NOT be treated as busy, and the real value must not be treated as done.
    CHECK(wait::poll(1, kBusy, 1'000, deadline) == wait::Verdict::Failed);
    CHECK(wait::poll(kBusy, kBusy, deadline, deadline) == wait::Verdict::Expired);
    CHECK(wait::poll(wait::SUCCESS, kBusy, 1'000, deadline) == wait::Verdict::Done);
}

static void a_failed_query_is_not_a_deadline() {
    FakeEvent event{INT64_MAX / 2};
    event.status = 7;  // not the busy status, not synSuccess
    Clock clock;
    int polls = 0;
    CHECK(drive(event, clock, wait::DEFAULT_NS, polls) == -2);
    CHECK(polls == 1);
}

static void the_expiry_message_names_the_recipe_and_the_step() {
    char out[1024];
    wait::expire_message(out, sizeof(out), 12, wait::DEFAULT_NS, "deepseek_v41.layers", 4242, 715'536);
    std::string message(out);
    CHECK(message.find("slot 12") != std::string::npos);
    CHECK(message.find("after 60 s") != std::string::npos);
    CHECK(message.find("recipe deepseek_v41.layers") != std::string::npos);
    CHECK(message.find("program run 4242") != std::string::npos);
    CHECK(message.find("collectives 715536") != std::string::npos);
    // Without a context (a wait outside any step) the message says so rather than lying.
    wait::expire_message(out, sizeof(out), 0, wait::DEFAULT_NS, "", -1, 0);
    message = out;
    CHECK(message.find("recipe ?") != std::string::npos);
    CHECK(message.find("program run -1") != std::string::npos);
    CHECK(message.find("collectives 0)") != std::string::npos);
}

static void the_counter_counts_consecutive_deadlines_and_resets_on_success() {
    wait::Timeouts timeouts;
    CHECK(timeouts.count == 0);
    timeouts.expired();
    timeouts.expired();
    CHECK(timeouts.count == 2);  // a run: visible on the host's error line
    timeouts.done();  // a completed wait between them resets the run
    CHECK(timeouts.count == 0);
}

static void the_deadline_is_overridable_but_never_unbounded() {
    CHECK(wait::deadline_ns_from_env(nullptr) == wait::DEFAULT_NS);
    CHECK(wait::deadline_ns_from_env("") == wait::DEFAULT_NS);
    CHECK(wait::deadline_ns_from_env("2.5") == 2'500'000'000);
    CHECK(wait::deadline_ns_from_env("120") == int64_t(120'000'000'000ll));
    CHECK(wait::deadline_ns_from_env(" 30 ") == int64_t(30'000'000'000ll));
    // Zero, negative, garbage, trailing text: the default. No value means "wait forever", and
    // "1m" is NOT one second -- that would fail every real step.
    CHECK(wait::deadline_ns_from_env("0") == wait::DEFAULT_NS);
    CHECK(wait::deadline_ns_from_env("-5") == wait::DEFAULT_NS);
    CHECK(wait::deadline_ns_from_env("forever") == wait::DEFAULT_NS);
    CHECK(wait::deadline_ns_from_env("inf") == wait::DEFAULT_NS);
    CHECK(wait::deadline_ns_from_env("1m") == wait::DEFAULT_NS);
    CHECK(wait::deadline_ns_from_env("60s") == wait::DEFAULT_NS);
    CHECK(wait::deadline_ns_from_env("1e300") == wait::DEFAULT_NS);
    CHECK(wait::deadline_ns_from_env("1.5x") == wait::DEFAULT_NS);
}

// The collective gate (issue #8's real fault: an HCCL AllGather whose network completion is lost on one
// rank, scal_log 16:06 / 22:30 / 22:51). Every collective records COLLECTIVE_SLOT after itself and the host
// waits on it through the same bounded poll as the step event, so a lost completion is a NAMED failure at
// the collective within the deadline, not a 600 s no-progress TDR. The slot sits beside the fence's 63.
static void the_collective_gate_slot_sits_beside_the_fence_and_inside_the_pool() {
    CHECK(wait::COLLECTIVE_SLOT == 62);
    CHECK(wait::COLLECTIVE_SLOT < 63);  // the fence's slot (step.rs FENCE_SLOT)
    CHECK(wait::COLLECTIVE_SLOT >= 0 && wait::COLLECTIVE_SLOT < 64);  // runtime.cpp kEvents
}

// The gate's expiry line names the collective by its ordinal, the recipe and the program run -- so
// the line says WHICH collective, not "a stream stalled". It names no rank (each rank waits on its
// own collectives and fails with its own ordinal; the ranks' counts are compared across the per-rank
// captures), and it hedges the cause (the gate cannot tell a lost completion from an earlier wedged
// op or a slow peer).
static void the_collective_expiry_message_names_the_ordinal_recipe_and_run() {
    char out[1024];
    wait::collective_expire_message(out, sizeof(out), wait::COLLECTIVE_SLOT, 2468, "all_gather",
                                    wait::DEFAULT_NS, "deepseek_v41.layers", 74, 2468);
    std::string message(out);
    CHECK(message.find("collective 2468") != std::string::npos);
    CHECK(message.find("all_gather") != std::string::npos);
    CHECK(message.find("after 60 s") != std::string::npos);
    CHECK(message.find("slot 62") != std::string::npos);
    CHECK(message.find("recipe deepseek_v41.layers") != std::string::npos);
    CHECK(message.find("program run 74") != std::string::npos);
    CHECK(message.find("collectives 2468") != std::string::npos);
    // The gate observes that the collective did not complete; it cannot know the cause, so the line
    // hedges (a lost completion, an earlier wedged op, a slow peer) and does not claim a rank or that
    // the peers will name one.
    CHECK(message.find("did not complete") != std::string::npos);
    CHECK(message.find("slow peer") != std::string::npos);
    CHECK(message.find("on this rank") == std::string::npos);
    CHECK(message.find("was lost on") == std::string::npos);
    // Without a context the line says so, as the step wait's does.
    wait::collective_expire_message(out, sizeof(out), wait::COLLECTIVE_SLOT, 5, "all_reduce",
                                    wait::DEFAULT_NS, "", -1, 5);
    message = out;
    CHECK(message.find("recipe ?") != std::string::npos);
    CHECK(message.find("all_reduce") != std::string::npos);
}

// The gate is a pending/done/expired decision on the collective's own event, same poll as the step event:
// it must never turn a busy collective into a failure, and a done one must cost no more than one poll.
static void the_collective_gate_poll_is_the_bounded_poll() {
    const int64_t deadline = 1'000 + wait::DEFAULT_NS;
    CHECK(wait::collective_gate_poll(kBusy, kBusy, 1'000, deadline) == wait::Verdict::Pending);
    CHECK(wait::collective_gate_poll(wait::SUCCESS, kBusy, 1'000, deadline) == wait::Verdict::Done);
    CHECK(wait::collective_gate_poll(kBusy, kBusy, deadline, deadline) == wait::Verdict::Expired);
    CHECK(wait::collective_gate_poll(1, kBusy, 1'000, deadline) == wait::Verdict::Failed);
}

// The DFA window's cap must outlast the dump it waits for: a 56 MB dfa_log + a 284 MB synapse log took
// ~100 s past the TDR on 2026-12-08 22:31, and the 660 s cap left only that. Default 720 or more; the
// variable still overrides; never negative.
static void the_dfa_window_cap_outlasts_a_large_dump() {
    CHECK(wait::dfa_cap_ns_from_env(nullptr) >= 720'000'000'000ll);
    CHECK(wait::dfa_cap_ns_from_env("") >= 720'000'000'000ll);
    CHECK(wait::dfa_cap_ns_from_env("900") == 900'000'000'000ll);
    CHECK(wait::dfa_cap_ns_from_env("0") == 0);  // the documented skip
    CHECK(wait::dfa_cap_ns_from_env("-5") >= 720'000'000'000ll);  // a negative is the default
    CHECK(wait::dfa_cap_ns_from_env("abc") >= 720'000'000'000ll);
    // Parsed like the step deadline: the WHOLE string must be the number. "60s" is no longer taken
    // as 60 (a behaviour change from the first version, on purpose: one parser, one rule).
    CHECK(wait::dfa_cap_ns_from_env("60s") >= 720'000'000'000ll);
    CHECK(wait::dfa_cap_ns_from_env("inf") >= 720'000'000'000ll);
    CHECK(wait::dfa_cap_ns_from_env(" 900 ") == 900'000'000'000ll);
    // The <= 1e9 bound: 1e10 and 1e300 overflow int64 nanoseconds and would wrap negative (a silent
    // skip), so they fall back to the default, as the step deadline's parser already does.
    CHECK(wait::dfa_cap_ns_from_env("1e10") >= 720'000'000'000ll);
    CHECK(wait::dfa_cap_ns_from_env("1e300") >= 720'000'000'000ll);
}

// The collective gate's own window: 0 by default, so a collective deadline publishes its failure at
// RESIN_EVENT_WAIT_S and does not block for SCAL's 600 s TDR -- the capture already holds the
// discriminator. A deployment can opt back into the dump with >= 600.
static void the_collective_gate_has_no_dfa_window_by_default() {
    CHECK(wait::collective_dfa_cap_ns_from_env(nullptr) == 0);
    CHECK(wait::collective_dfa_cap_ns_from_env("") == 0);
    CHECK(wait::collective_dfa_cap_ns_from_env("0") == 0);
    CHECK(wait::collective_dfa_cap_ns_from_env("720") == 720'000'000'000ll);
    CHECK(wait::collective_dfa_cap_ns_from_env("-9") == 0);
    CHECK(wait::collective_dfa_cap_ns_from_env("720s") == 0);
    CHECK(wait::collective_dfa_cap_ns_from_env(" 660 ") == 660'000'000'000ll);
    // The same <= 1e9 bound: a huge value must not wrap negative and skip the window.
    CHECK(wait::collective_dfa_cap_ns_from_env("1e10") == 0);
    CHECK(wait::collective_dfa_cap_ns_from_env("1e300") == 0);
}

// The gate's device guard. synDeviceId is a uint32_t and an acquired card can be id 0 (module 4 on
// this box is), so `!g_dev` is NOT "no device": the first per-context gate refused every collective
// at the first warm-up step (repro9, ee6bd38). The runtime's entry points guard on the acquire flag.
static void the_gate_guard_reads_the_acquire_flag_not_the_device_id() {
    CHECK(wait::gate_device_open(true, 0) == true);    // acquired, id 0: open
    CHECK(wait::gate_device_open(true, 7) == true);
    CHECK(wait::gate_device_open(false, 0) == false);  // never acquired: closed, whatever the id
    CHECK(wait::gate_device_open(false, 7) == false);
}

int main() {
    the_real_busy_status_is_pending_not_a_failure();
    a_pending_event_within_the_deadline_completes();
    a_wedged_event_expires_at_the_deadline_not_before();
    a_failed_query_is_not_a_deadline();
    the_expiry_message_names_the_recipe_and_the_step();
    the_counter_counts_consecutive_deadlines_and_resets_on_success();
    the_deadline_is_overridable_but_never_unbounded();
    the_collective_gate_slot_sits_beside_the_fence_and_inside_the_pool();
    the_collective_expiry_message_names_the_ordinal_recipe_and_run();
    the_collective_gate_poll_is_the_bounded_poll();
    the_dfa_window_cap_outlasts_a_large_dump();
    the_collective_gate_has_no_dfa_window_by_default();
    the_gate_guard_reads_the_acquire_flag_not_the_device_id();
    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    printf("wait_test: ok\n");
    return 0;
}
