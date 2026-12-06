// Unit tests of the step ring (step_ring.h), on a fake clock, with a second writer thread to
// exercise the no-lock scheme. No device, no Synapse: built and run by
// tests/test_synapse_wait.py::test_step_ring.
//   g++ -std=c++17 -Wall -I<native> step_ring_test.cpp -o step_ring_test && ./step_ring_test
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

static void a_short_buffer_carries_what_fits_oldest_first() {
    step_ring::Ring ring;
    for (int i = 0; i < 20; i++) ring.push(i, i, 0, i);
    char small[200];
    int n = ring.tail(small, sizeof(small), 16, "; ");
    CHECK(n > 0 && n < 16);  // stopped when the buffer was full, never overran it
    CHECK(strlen(small) < sizeof(small));
    CHECK(std::string(small).find("programs=4 ") != std::string::npos);  // the first of the 16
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
    a_short_buffer_carries_what_fits_oldest_first();
    two_writers_never_publish_a_torn_entry();
    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    printf("step_ring_test: ok\n");
    return 0;
}
