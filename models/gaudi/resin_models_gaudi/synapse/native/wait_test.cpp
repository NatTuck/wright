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
#if __has_include(<habanalabs/synapse_common_types.h>)
    CHECK(kBusy == synBusy);  // from the SDK header when it is there
#else
    CHECK(kBusy == 22);  // 22 on Gaudi 2; the pin is checked against the header by test_synapse_wait.py
#endif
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

static void the_expiry_message_names_the_recipe_the_step_the_site_and_the_kind() {
    char out[1024];
    wait::expire_message(out, sizeof(out), 12, wait::DEFAULT_NS, "deepseek_v41.layers", 4242, 715'536,
                         "layer 36", "all_gather");
    std::string message(out);
    CHECK(message.find("slot 12") != std::string::npos);
    CHECK(message.find("after 60 s") != std::string::npos);
    CHECK(message.find("recipe deepseek_v41.layers") != std::string::npos);
    CHECK(message.find("program run 4242") != std::string::npos);
    CHECK(message.find("collectives 715536") != std::string::npos);
    // THE SECTION AND THE KIND, because the step's end event is now the ONLY wait on a collective: the gate that
    // used to name the collective per layer is gone (it cost 13.6 ms of a 19.9 ms bs1 decode step), and "layer 36:
    // collective gate after all_gather" is the line the wedge diagnosis actually used.
    CHECK(message.find("(last collective layer 36: all_gather") != std::string::npos);
    // AND THE HONEST LABEL: the host runs ahead of the device now, so this is the last collective ISSUED, and the
    // stuck one is at or before it. Nobody may read the line as the gate's exactness.
    CHECK(message.find("last collective") != std::string::npos);
    CHECK(message.find("the collective ") == std::string::npos);
    CHECK(message.find("last issued, the stall is at or before it") != std::string::npos);
    // Without a context (a wait outside any step) the message says so rather than lying.
    wait::expire_message(out, sizeof(out), 0, wait::DEFAULT_NS, "", -1, 0, "head", "reduce_scatter");
    message = out;
    CHECK(message.find("recipe ?") != std::string::npos);
    CHECK(message.find("program run -1") != std::string::npos);
    CHECK(message.find("collectives 0 (last collective head: reduce_scatter") != std::string::npos);
    // EACH HALF ALONE, and neither: no stray colon, and no read through a null.
    wait::expire_message(out, sizeof(out), 1, wait::DEFAULT_NS, "r", 0, 0, "layer 36", nullptr);
    message = out;
    CHECK(message.find("(last collective layer 36;") != std::string::npos);
    wait::expire_message(out, sizeof(out), 1, wait::DEFAULT_NS, "r", 0, 0, nullptr, "all_reduce");
    message = out;
    CHECK(message.find("(last collective all_reduce;") != std::string::npos);
    wait::expire_message(out, sizeof(out), 1, wait::DEFAULT_NS, "r", 0, 0, "", "");
    message = out;
    CHECK(message.find("(last collective ?;") != std::string::npos);
    wait::expire_message(out, sizeof(out), 1, wait::DEFAULT_NS, "r", 0, 0, nullptr, nullptr);
    message = out;
    CHECK(message.find("(last collective ?;") != std::string::npos);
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

// THE BLOCK DEADLINE. 5 s by default, overridable, and `0` is REFUSED -- an unbounded block wait is the defect this
// exists to remove, so there is no value that turns it off (unlike the DFA window's cap, where 0 is a documented
// skip). The fallback is a PARAMETER, so the step wait's 60 s and the block policy's 5 s cannot be confused by
// whoever writes the next caller.
static void the_block_deadline_is_five_seconds_and_cannot_be_turned_off() {
    CHECK(wait::BLOCK_DEFAULT_NS == int64_t(5) * 1'000'000'000);
    CHECK(wait::block_deadline_ns_from_env(nullptr) == wait::BLOCK_DEFAULT_NS);
    CHECK(wait::block_deadline_ns_from_env("") == wait::BLOCK_DEFAULT_NS);
    CHECK(wait::block_deadline_ns_from_env("12") == int64_t(12'000'000'000ll));
    CHECK(wait::block_deadline_ns_from_env(" 7 ") == int64_t(7'000'000'000ll));
    CHECK(wait::block_deadline_ns_from_env("0.5") == int64_t(500'000'000ll));
    // ZERO IS NOT "OFF": it is invalid, and an invalid value gets the bound rather than removing it.
    CHECK(wait::block_deadline_ns_from_env("0") == wait::BLOCK_DEFAULT_NS);
    CHECK(wait::block_deadline_ns_from_env("-5") == wait::BLOCK_DEFAULT_NS);
    CHECK(wait::block_deadline_ns_from_env("forever") == wait::BLOCK_DEFAULT_NS);
    CHECK(wait::block_deadline_ns_from_env("5s") == wait::BLOCK_DEFAULT_NS);
    // And the step wait's default is untouched: two deadlines, neither able to borrow the other's.
    CHECK(wait::deadline_ns_from_env(nullptr) == wait::DEFAULT_NS);
    CHECK(wait::deadline_ns_from_env(nullptr) != wait::BLOCK_DEFAULT_NS);
}

// THE LINE. One sentence has to answer: what was attempted, what it should have cost, what it actually cost, where
// in our code, which step, and what was in flight.
static void the_block_message_says_what_should_have_happened_and_where() {
    wait::BlockReport r;
    r.what = "a device-to-host download (chunk)";
    r.file = "runtime.cpp";
    r.line = 1187;
    r.deadline_ns = 5'000'000'000ll;
    r.bytes = 33'554'432;  // 32 MiB: ~74.6 ms at the measured 450 MB/s
    r.recipe = "draft";
    r.run = 872;
    r.collectives = 33280;
    r.site = "draft_out";
    r.kind = "all_gather";
    char out[1024];
    wait::block_message(out, sizeof(out), r);
    std::string line(out);
    // WHAT, and where in our code.
    CHECK(line.find("a device-to-host download (chunk)") != std::string::npos);
    CHECK(line.find("runtime.cpp:1187") != std::string::npos);
    // WHAT IT SHOULD HAVE COST: the size, and the nominal from the one measured rate.
    CHECK(line.find("33554432 bytes") != std::string::npos);
    CHECK(line.find("should take ~74.6 ms") != std::string::npos);
    CHECK(line.find("450 MB/s") != std::string::npos);
    // WHAT IT COST.
    CHECK(line.find("took 5.0 s") != std::string::npos);
    CHECK(line.find("gave up") != std::string::npos);
    // WHICH STEP, and what was in flight.
    CHECK(line.find("program run 872") != std::string::npos);
    CHECK(line.find("recipe draft") != std::string::npos);
    CHECK(line.find("33280 collectives") != std::string::npos);
    CHECK(line.find("draft_out: all_gather") != std::string::npos);
    // A SMALL COPY gets microseconds, not a rounded-to-zero millisecond figure.
    r.bytes = 20'480;  // 20 KB: ~45.5 us
    wait::block_message(out, sizeof(out), r);
    line = out;
    CHECK(line.find("should take ~45.5 us") != std::string::npos);
    // NO KNOWN SIZE: the line says so instead of inventing a bound.
    r.bytes = 0;
    wait::block_message(out, sizeof(out), r);
    line = out;
    CHECK(line.find("no known size") != std::string::npos);
    CHECK(line.find("should take") == std::string::npos);
    // A MISSING CONTEXT is printed as `?`, never as a plausible zero.
    wait::BlockReport bare;
    bare.deadline_ns = 5'000'000'000ll;
    wait::block_message(out, sizeof(out), bare);
    line = out;
    CHECK(line.find("program run -1") != std::string::npos);
    CHECK(line.find("last was ?") != std::string::npos);
}

int main() {
    the_real_busy_status_is_pending_not_a_failure();
    a_pending_event_within_the_deadline_completes();
    a_wedged_event_expires_at_the_deadline_not_before();
    a_failed_query_is_not_a_deadline();
    the_expiry_message_names_the_recipe_the_step_the_site_and_the_kind();
    the_counter_counts_consecutive_deadlines_and_resets_on_success();
    the_deadline_is_overridable_but_never_unbounded();
    the_dfa_window_cap_outlasts_a_large_dump();
    the_block_deadline_is_five_seconds_and_cannot_be_turned_off();
    the_block_message_says_what_should_have_happened_and_where();
    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    printf("wait_test: ok\n");
    return 0;
}
