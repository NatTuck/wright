// Unit tests of the bounded event wait's decision (wait.h), with a fake clock and a fake query.
// No device, no Synapse: built and run by tests/test_synapse.py::test_bounded_event_wait.
//   g++ -std=c++17 -Wall -I<native> wait_test.cpp -o wait_test && ./wait_test
#include "wait.h"
#include <cstdlib>
#include <string>

static int failures = 0;
#define CHECK(cond) \
    do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

// A fake event: busy until the clock reaches `ready_at`, then done. Fails the query outright
// when `status` is set to something other than busy.
struct FakeEvent {
    int64_t ready_at;
    int status = 1;  // synBusy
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
        int status = clock.now >= event.ready_at ? 0 : event.status;
        polls++;
        switch (wait::poll(status, clock.now, deadline)) {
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

static void a_failed_query_is_not_a_deadline() {
    FakeEvent event{INT64_MAX / 2};
    event.status = 7;  // not synBusy, not synSuccess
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

int main() {
    a_pending_event_within_the_deadline_completes();
    a_wedged_event_expires_at_the_deadline_not_before();
    a_failed_query_is_not_a_deadline();
    the_expiry_message_names_the_recipe_and_the_step();
    the_counter_counts_consecutive_deadlines_and_resets_on_success();
    the_deadline_is_overridable_but_never_unbounded();
    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    printf("wait_test: ok\n");
    return 0;
}
