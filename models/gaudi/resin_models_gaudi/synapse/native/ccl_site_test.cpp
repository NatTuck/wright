// Unit tests of the per-collective site ring (ccl_site.h): no device, no Synapse, no clock.
// Built and run by tests/test_synapse_wait.py::test_the_collective_site_ring.
//   g++ -std=c++17 -Wall -I<native> ccl_site_test.cpp -o ccl_site_test && ./ccl_site_test
#include "ccl_site.h"

#include <cstdio>
#include <cstring>
#include <string>

static int failures = 0;
#define CHECK(cond) \
    do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

static std::string at(const ccl_site::Ring& ring) {
    const char* site = ring.last_site();
    return site ? std::string(site) : std::string("<null>");
}

// THE BUG, exactly: the site named at the collective, not the site named afterwards. The sampler's io program
// names its own section after the step's collectives are issued, so the old global said where the host was going
// next rather than where the last collective was -- a real stall's line said `out: all_gather` when the last
// collective issued was the head's logits all-gather.
static void a_later_name_does_not_move_the_last_collective_s_site() {
    ccl_site::Ring ring;
    CHECK(at(ring) == "<null>");  // before any collective there is no site, not a stale one
    ring.name("layer 36");
    ring.arrival(0);
    CHECK(at(ring) == "layer 36");
    // the sampler names its own section AFTER the step's collectives: the line must keep saying layer 36
    ring.name("sample");
    CHECK(at(ring) == "layer 36");
    // and it still says layer 36 after another later name, however many
    ring.name("io");
    CHECK(at(ring) == "layer 36");
    // the NEXT collective takes the name that is current when it is issued
    ring.arrival(1);
    CHECK(at(ring) == "io");
}

// EVERY COLLECTIVE KEEPS ITS OWN SLOT: two collectives in different sections are told apart, which a single
// global cannot do at all.
static void each_collective_keeps_the_site_it_was_issued_at() {
    ccl_site::Ring ring;
    const char* sites[] = {"embed", "layer 0", "layer 1", "head"};
    for (int i = 0; i < 4; i++) {
        ring.name(sites[i]);
        ring.arrival(static_cast<unsigned long long>(i));
        CHECK(at(ring) == sites[i]);
    }
    // the earlier slots are still there, addressed by the ordinal
    CHECK(std::strcmp(ring.slots[0], "embed") == 0);
    CHECK(std::strcmp(ring.slots[2], "layer 1") == 0);
}

// THE RING WRAPS AND THE POINTER NEVER DANGLES: after SIZE more collectives the slot is reused, so the value may
// be one collective stale -- which the message's wording already allows -- but the pointer is always into the
// ring, never freed.
static void the_ring_wraps_keeping_the_newest_and_a_stable_pointer() {
    ccl_site::Ring ring;
    ring.name("first");
    ring.arrival(0);
    const char* published = ring.last_site();
    CHECK(published == ring.slots[0]);
    for (unsigned long long at = 1; at <= static_cast<unsigned long long>(ccl_site::SIZE); at++) {
        ring.name("later");
        ring.arrival(at);
    }
    // the newest arrival is in slot 0 again (SIZE % SIZE == 0), so the pointer is the same and its text is new
    CHECK(ring.last_site() == published);
    CHECK(at(ring) == "later");
}

// A LONG NAME IS TRUNCATED, NOT REFUSED: a diagnostic must not fail a step, and it must not overrun the slot.
static void a_long_name_is_truncated_inside_its_slot() {
    ccl_site::Ring ring;
    const std::string long_name(ccl_site::NAME * 3, 'x');
    ring.name(long_name.c_str());
    ring.arrival(0);
    const std::string kept = at(ring);
    CHECK(kept.size() == static_cast<size_t>(ccl_site::NAME) - 1);
    CHECK(kept == long_name.substr(0, static_cast<size_t>(ccl_site::NAME) - 1));
}

// A NULL NAME IS IGNORED, and the current name survives it: `rg_ccl_site(nullptr)` returns 0 without clearing.
static void a_null_name_leaves_the_current_one_alone() {
    ccl_site::Ring ring;
    ring.name("layer 7");
    ring.name(nullptr);
    ring.arrival(0);
    CHECK(at(ring) == "layer 7");
}

int main() {
    a_later_name_does_not_move_the_last_collective_s_site();
    each_collective_keeps_the_site_it_was_issued_at();
    the_ring_wraps_keeping_the_newest_and_a_stable_pointer();
    a_long_name_is_truncated_inside_its_slot();
    a_null_name_leaves_the_current_one_alone();
    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    printf("ccl_site_test: ok\n");
    return 0;
}
