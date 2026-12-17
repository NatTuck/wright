// The section the host was in when it ISSUED each collective, recorded beside the arrival. Device-free and
// clock-free, so it is unit-tested without a Synapse SDK (ccl_site_test.cpp).
//
// WHY THIS EXISTS, and it is a defect in our own deadline line. `rg_ccl_site` used to be one process-global
// buffer that `rg_ccl_site(name)` overwrote on every call, and the deadline line read its CURRENT value. But the
// host names sections from more than one program: the step program names each of its sections, and the SAMPLER's
// io program names its own after the step's collectives have been issued. So by the time a deadline fired, the
// global held the sampler's section, and the line named a place the last collective was not. A DFA read of a real
// stall showed exactly that: our line said `out: all_gather` when the last collective actually issued was the
// head's logits all-gather in the step program.
//
// So the site is now recorded AT THE ARRIVAL, in a ring slot beside the ordinal, and the accessor returns the
// site of the LAST COLLECTIVE ISSUED -- which is what the message has always claimed ("last issued, the stall is
// at or before it"). The current name is still kept, because the next collective needs it; it is simply no longer
// what the deadline line reads.
#pragma once
#include <atomic>
#include <cstdio>
#include <cstring>

namespace ccl_site {

// The number of collectives kept. Matches the arrival ring's `kArrivals`, which carries the ordinal and the
// timestamp for the same events; the two are read together, so they must not disagree about how many there are.
constexpr int SIZE = 128;
// One section name. `rg_ccl_site` truncates rather than refusing: a long name must not fail a step over a
// diagnostic.
constexpr int NAME = 64;

struct Ring {
    /// The section the host is naming NOW. Written by `rg_ccl_site` on every call, by any program.
    char current[NAME] = {0};
    /// The section that was current at each of the last SIZE arrivals, indexed by `ordinal % SIZE`.
    char slots[SIZE][NAME] = {};
    /// The slot of the last collective issued: stable (never dangling) and overwritten only when the ring wraps
    /// SIZE collectives later, so a reader may see one collective stale but never a freed pointer.
    std::atomic<const char*> last{nullptr};

    /// `rg_ccl_site`: name the section the host is issuing. Does NOT publish -- publishing here is the bug.
    void name(const char* site) {
        if (!site) return;
        snprintf(current, sizeof(current), "%s", site);
    }

    /// Record the site at a collective's arrival. Call beside the ordinal, at the issue.
    void arrival(unsigned long long ordinal) {
        char* slot = slots[ordinal % SIZE];
        snprintf(slot, sizeof(slots[0]), "%s", current);
        last.store(slot, std::memory_order_relaxed);
    }

    /// The site of the last collective issued, or nullptr before the first one.
    const char* last_site() const { return last.load(std::memory_order_relaxed); }
};

}  // namespace ccl_site
