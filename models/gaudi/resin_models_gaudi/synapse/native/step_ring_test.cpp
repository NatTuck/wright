// Unit tests of the step ring (step_ring.h), on a fake clock, with a second writer thread to
// exercise the no-lock scheme. No device, no Synapse: built and run by
// tests/test_synapse_wait.py::test_step_ring.
//   g++ -std=c++17 -Wall -I<native> step_ring_test.cpp -o step_ring_test && ./step_ring_test
#define STEP_RING_TEST 1  // the deterministic torn-read case drives the reader's read window
#include "step_ring.h"
#include <string>
#include <thread>
#include <vector>

static int failures = 0;
#define CHECK(cond) \
    do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

static void an_empty_ring_has_nothing() {
    step_ring::Ring ring;
    CHECK(ring.count() == 0);
    char buf[256];
    CHECK(ring.tail(buf, sizeof(buf), 16, "; ") == 0);
    CHECK(buf[0] == 0);
    CHECK(ring.tail(nullptr, 16, 16, "; ") == -1);
    CHECK(ring.tail(buf, 0, 16, "; ") == -1);
    CHECK(ring.tail(buf, sizeof(buf), 16, nullptr) == -1);
}

static void steps_are_recorded_in_order_with_their_counts() {
    step_ring::Ring ring;
    ring.push(1, 80, 0, 1'000);
    ring.push(2, 160, 1, 2'000);
    ring.push(3, 240, 0, 3'000);
    CHECK(ring.count() == 3);
    char buf[1024];
    CHECK(ring.tail(buf, sizeof(buf), 16, "; ") == 3);
    const std::string text(buf);
    // oldest first, ending at the latest step: the message reads in step order
    const auto a = text.find("programs=1 collectives=80 kind=forward at=1000");
    const auto b = text.find("programs=2 collectives=160 kind=enqueue at=2000");
    const auto c = text.find("programs=3 collectives=240 kind=forward at=3000");
    CHECK(a != std::string::npos && b != std::string::npos && c != std::string::npos);
    CHECK(a < b && b < c);
    // a tail of 2 is the last two
    CHECK(ring.tail(buf, sizeof(buf), 2, "; ") == 2);
    CHECK(std::string(buf).find("programs=1 ") == std::string::npos);
    CHECK(std::string(buf).find("programs=3 collectives=240") != std::string::npos);
}

static void the_ring_wraps_and_keeps_the_last_size_steps() {
    step_ring::Ring ring;
    for (int i = 0; i < step_ring::SIZE + 7; i++) ring.push(i, i * 10, 0, i);
    CHECK(ring.count() == step_ring::SIZE + 7);
    char big[64 * 1024];
    // the whole ring: SIZE entries, the oldest of which is step 7
    CHECK(ring.tail(big, sizeof(big), step_ring::SIZE, ";") == step_ring::SIZE);
    const std::string text(big);
    CHECK(text.find("programs=7 collectives=70") != std::string::npos);
    CHECK(text.find("programs=6 collectives=60") == std::string::npos);
    CHECK(text.find("programs=134 collectives=1340") != std::string::npos);
    // an asked-for tail beyond the size is the size; a negative one too
    CHECK(ring.tail(big, sizeof(big), 10'000, ";") == step_ring::SIZE);
    CHECK(ring.tail(big, sizeof(big), -1, ";") == step_ring::SIZE);
}

// A short buffer must keep the NEWEST steps. At a stall the last steps are the ones that matter,
// and a tail that fills the buffer from the oldest end drops exactly them -- which the error
// message's shared 1024-byte buffer did, losing the six newest of sixteen. This is RED on that
// code: it kept steps 4..7 and dropped 19.
static void a_short_buffer_keeps_the_newest_steps() {
    step_ring::Ring ring;
    for (int i = 0; i < 20; i++) ring.push(i, i * 10, 0, i);
    char small[200];
    int n = ring.tail(small, sizeof(small), 16, "; ");
    CHECK(n > 0 && n < 16);                // truncated, and it said how many it wrote
    CHECK(strlen(small) < sizeof(small));  // NUL-terminated, never overran
    const std::string text(small);
    CHECK(text.find("programs=19 ") != std::string::npos);  // the step at the stall survived
    CHECK(text.find("programs=4 ") == std::string::npos);   // the oldest of the sixteen went
    // What it kept still reads in step order (newest collected first, prepended).
    const size_t first = text.find("programs=");
    const size_t last = text.rfind("programs=");
    CHECK(first != std::string::npos && first < last);
    const long long p_first = std::stoll(text.substr(first + 9, text.find(' ', first) - first - 9));
    const long long p_last = std::stoll(text.substr(last + 9, text.find(' ', last) - last - 9));
    CHECK(p_first < p_last);
    CHECK(p_last == 19);
    // The whole sixteen still fit a buffer sized for them.
    char big[4096];
    CHECK(ring.tail(big, sizeof(big), 16, "; ") == 16);
    CHECK(std::string(big).find("programs=4 ") != std::string::npos);
    CHECK(std::string(big).find("programs=19 ") != std::string::npos);
}

// The second `seq` load is what makes an accepted entry intact, and this is the case that proves
// it: a reader reads entry k's fields, and generation k + SIZE then completes its overwrite of
// that slot before the reader's second load. The entry must be skipped -- what the reader read is
// already gone. Remove the second load and this fails (the entry is accepted, torn).
static step_ring::Ring* g_hooked_ring = nullptr;

static void an_entry_rewritten_under_the_reader_is_skipped() {
    step_ring::Ring ring;
    g_hooked_ring = &ring;
    ring.push(5, 50, 0, 1'000);
    char buf[1024];
    CHECK(ring.tail(buf, sizeof(buf), step_ring::SIZE, "; ") == 1);  // intact: accepted
    CHECK(std::string(buf).find("programs=5 collectives=50") != std::string::npos);
    // The hook runs after the reader's field reads and before its second `seq` load: complete
    // generation SIZE's overwrite of slot 0 inside that window, with a pair that would be
    // visibly torn (the new generation's programs, the old collectives), then let it continue.
    step_ring::test_after_fields_read = [] {
        step_ring::test_after_fields_read = nullptr;  // once
        step_ring::Entry& e = g_hooked_ring->entries[0];
        e.seq.store(step_ring::writing_seq(step_ring::SIZE), std::memory_order_release);  // began
        e.programs = 133;
    };
    CHECK(ring.tail(buf, sizeof(buf), step_ring::SIZE, "; ") == 0);
    CHECK(buf[0] == 0);
    // Slot 0 now holds generation SIZE's entry, which this ring's count does not cover: nothing
    // is reported, and certainly not a mix of the two.
    CHECK(ring.tail(buf, sizeof(buf), step_ring::SIZE, "; ") == 0);
    g_hooked_ring = nullptr;
}

// The same window, in a real race: one writer rewriting every slot generation after generation
// while a reader asks for the WHOLE ring. Each generation writes a self-consistent pair
// (collectives == 10 * programs), so a torn read shows as a mismatched pair, and a rewrite that
// completed under the reader must leave the entry out rather than mixing generations.
static void a_full_tail_never_accepts_an_entry_being_rewritten() {
    step_ring::Ring ring;
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        for (int64_t i = 0; i < 300'000; i++) ring.push(i, i * 10, 0, i);
        stop.store(true, std::memory_order_relaxed);
    });
    int accepted = 0;
    int torn = 0;
    while (!stop.load(std::memory_order_relaxed)) {
        char buf[64 * 1024];
        int n = ring.tail(buf, sizeof(buf), step_ring::SIZE, ";");
        if (n <= 0) continue;
        const std::string text(buf);
        size_t at = 0;
        while ((at = text.find("programs=", at)) != std::string::npos) {
            const size_t eq = text.find(' ', at);
            const std::string p = text.substr(at + 9, eq - at - 9);
            const size_t c_at = text.find("collectives=", eq);
            const size_t c_end = text.find(' ', c_at);
            const std::string c = text.substr(c_at + 12, c_end - c_at - 12);
            accepted++;
            if (std::stoll(c) != 10 * std::stoll(p)) torn++;
            at = c_end;
        }
    }
    writer.join();
    CHECK(accepted > 0);   // the reader really did read entries
    CHECK(torn == 0);      // and never one that mixed two generations
}

// Two writers pushing concurrently never lose an entry to a torn read: every entry a reader
// accepts is complete and well-formed, and the count is exact.
static void two_writers_never_publish_a_torn_entry() {
    step_ring::Ring ring;
    constexpr int per = 20'000;
    std::atomic<int64_t> clock{0};
    auto writer = [&](int base) {
        for (int i = 0; i < per; i++) ring.push(base + i, base + i, 0, clock.fetch_add(1));
    };
    std::thread a(writer, 0), b(writer, 1 << 20);
    // a reader hammering the tail while they write
    int reads = 0;
    while (reads < 2'000) {
        char buf[64 * 1024];
        int n = ring.tail(buf, sizeof(buf), step_ring::SIZE, ";");
        if (n < 0) { CHECK(n >= 0); break; }
        reads++;
    }
    a.join();
    b.join();
    CHECK(ring.count() == 2 * per);
    char buf[64 * 1024];
    int n = ring.tail(buf, sizeof(buf), step_ring::SIZE, ";");
    CHECK(n == step_ring::SIZE);
    // every accepted entry is well-formed: programs == collectives == a written value
    const std::string text(buf);
    size_t at = 0;
    while ((at = text.find("programs=", at)) != std::string::npos) {
        const size_t eq = text.find(' ', at);
        const std::string p = text.substr(at + 9, eq - at - 9);
        const size_t c_at = text.find("collectives=", eq);
        const size_t c_end = text.find(' ', c_at);
        CHECK(text.substr(c_at + 12, c_end - c_at - 12) == p);
        at = c_end;
    }
}

int main() {
    an_empty_ring_has_nothing();
    steps_are_recorded_in_order_with_their_counts();
    the_ring_wraps_and_keeps_the_last_size_steps();
    a_short_buffer_keeps_the_newest_steps();
    an_entry_rewritten_under_the_reader_is_skipped();
    a_full_tail_never_accepts_an_entry_being_rewritten();
    two_writers_never_publish_a_torn_entry();
    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    printf("step_ring_test: ok\n");
    return 0;
}
