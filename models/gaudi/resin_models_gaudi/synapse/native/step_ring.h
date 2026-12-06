// The step ring: the last steps' collective counts, kept in memory instead of logged. No Synapse,
// no clock of its own, so it is unit-tested with a fake clock (step_ring_test.cpp). runtime.cpp
// wraps it as rg_step_ring_* and reads it on a bounded wait's deadline.
//
// A per-step log line was rejected: ~36 steps/s is ~12 M lines a day per rank, and the log is
// not a database -- a line nobody can query at the stall is not a discriminator. The ring is
// written once per step on the step path (no allocation, no lock, no formatting, no log: a few
// relaxed stores and two release stores) and read ON DEMAND only: by the bounded wait's failure
// path, which puts the tail in its error message, and by the diagnostic accessor (rg_step_ring_*
// through the glue) that asks a rank for its last steps. The cross-rank hang discriminator is a
// comparison of these: every rank of a tensor-parallel group issues the same collectives in the
// same order when they agree, so at a stall the ranks' last entries must carry equal collective
// counts -- equal, the device wedged; different, the ranks diverged (one took another path, and
// a collective waits for a peer that never came).
//
// Memory ordering -- a sequence lock (seqlock), and it needs all three of: an odd "write in
// progress" marker, and TWO `seq` loads in the reader. One writer in practice: a step runs on one
// thread (the inference actor on the driver, `serve` on a follower), and the ring is pushed from
// that thread after the step; the scheme is safe for more than one writer anyway, without a lock
// (a writer takes its slot with a `fetch_add` on the position, so two writers never choose the
// same slot within a wrap).
//
// `seq` is the entry's position `k` in unary-even form: `2 * (k + 1)` when the entry is complete,
// `2 * (k + 1) - 1` (odd) while a writer is overwriting it, 0 when never written. A writer stores
// the odd value with release BEFORE it touches the fields, writes them relaxed, and stores the
// even value with release after. A reader loads `seq` with acquire, reads the fields, and loads
// `seq` again; it accepts only if BOTH loads equal `2 * (k + 1)`.
//
// Why both loads, and why the odd marker. A slot is rewritten by generation `k + SIZE`, and that
// rewrite can begin in the middle of a reader's field reads -- the case a single load cannot see,
// because the writer has not stored anything yet. The odd marker is what makes it visible: a
// rewrite that has begun leaves an odd value, so the reader's second load differs and the entry
// is skipped. Without the odd marker the writer's old `seq` would still read as complete and a
// torn entry would be accepted (this was the bug; `a_full_tail_never_accepts_an_entry_being_rewritten`
// in step_ring_test.cpp catches it, and did). Without the second load a rewrite that begins and
// ends inside the read window would be missed. With both, an accepted entry was written by
// generation `k` and no other, so its fields are intact.
//
// How often that matters: with `TAIL = 16` against `SIZE = 128` and one writer in flight, entry
// `k`'s rewrite cannot begin until 112 more steps have been pushed, so the failure path's
// 16-entry tail practically never skips -- which is why the message is cheap. `tail(SIZE)` reads
// every slot, so it races rewrites routinely and does skip; the window bound is why the skip is
// RARE, never why it is unnecessary.
//
// Nothing on the step path reads the ring, so the writer never waits on a reader and the reader
// never blocks the writer. The `collectives` a writer records is the relaxed count the runtime
// reports: that step's collectives were issued before the push, in program order on the writing
// thread.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace step_ring {

constexpr int SIZE = 128;  // entries: the last ~128 steps, far more than a stall needs
constexpr int TAIL = 16;   // what the failure path puts in its message

#if defined(STEP_RING_TEST)
// Test-only: called after a reader has read an entry's fields and before its second `seq` load,
// so a test can begin a writer's overwrite inside that window deterministically. Never defined in
// production (the whole block is compiled out).
inline void (*test_after_fields_read)() = nullptr;
#endif

// The complete marker for position `k`, and the marker while that position is being overwritten.
constexpr uint64_t complete_seq(int64_t k) { return 2 * uint64_t(k + 1); }
constexpr uint64_t writing_seq(int64_t k) { return 2 * uint64_t(k + 1) - 1; }

struct Entry {
    std::atomic<uint64_t> seq{0};  // 0 never written; odd being overwritten; even = 2 * (pos + 1) done
    int64_t programs;              // the host's count of program runs (NOT the engine's step id)
    int64_t collectives;           // the rank's running collective count when the step ended
    int32_t kind;                  // 0 forward, 1 enqueue
    int32_t pad;
    int64_t at_ns;                 // the clock when the step ended
};

struct Ring {
    Entry entries[SIZE] = {};
    std::atomic<uint64_t> pos{0};
    std::atomic<uint64_t> written{0};

    // Record a finished step. `now_ns` is the caller's steady clock. One call per step.
    void push(int64_t programs_, int64_t collectives_, int kind_, int64_t now_ns) {
        const uint64_t n = pos.fetch_add(1, std::memory_order_relaxed);
        Entry& e = entries[n % SIZE];
        // Odd first, so a reader mid-read sees that a rewrite has begun.
        e.seq.store(writing_seq(int64_t(n)), std::memory_order_release);
        e.programs = programs_;
        e.collectives = collectives_;
        e.kind = kind_;
        e.at_ns = now_ns;
        written.fetch_add(1, std::memory_order_relaxed);
        e.seq.store(complete_seq(int64_t(n)), std::memory_order_release);
    }

    int64_t count() const { return int64_t(written.load(std::memory_order_relaxed)); }

    // Append the last `tail_` recorded steps (at most SIZE) to `buf` as
    // `sep + "programs=P collectives=C kind=K at=NS"`, in step order. Entries being overwritten
    // are skipped. Returns the number of entries written, or -1 on a bad argument.
    //
    // The steps are COLLECTED newest first and each line is prepended, so a buffer too small for
    // all of them drops the OLDEST and keeps the newest -- the ones at the stall, which are the
    // only reason the ring exists -- while the text still reads in step order. Collecting oldest
    // first is the natural loop and was the first version, and it is wrong: the error message
    // shares a 1024-byte buffer with a ~130-170 byte head, so ~10 of 16 entries fitted and the
    // six newest were the ones thrown away.
    int tail(char* buf, size_t n, int tail_, const char* sep) const {
        if (!buf || n == 0 || !sep) return -1;
        if (tail_ < 0 || tail_ > SIZE) tail_ = SIZE;
        buf[0] = 0;
        size_t used = 0;
        int out = 0;
        const int64_t total = count();
        const int64_t first = total > tail_ ? total - tail_ : 0;
        for (int64_t k = total - 1; k >= first; k--) {
            const Entry& e = entries[k % SIZE];
            const uint64_t want = complete_seq(k);
            if (e.seq.load(std::memory_order_acquire) != want) continue;  // not k, or mid-rewrite
            const int64_t programs = e.programs;
            const int64_t collectives = e.collectives;
            const int32_t kind = e.kind;
            const int64_t at_ns = e.at_ns;
#if defined(STEP_RING_TEST)
            if (test_after_fields_read) test_after_fields_read();
#endif
            // The second load: a rewrite that began while the fields were being read left an odd
            // value, and one that completed left generation `k + SIZE`'s even value. Either way
            // this entry is gone (see the note at the top).
            if (e.seq.load(std::memory_order_acquire) != want) continue;
            char line[160];
            int len = snprintf(line, sizeof(line), "%sprograms=%lld collectives=%lld kind=%s at=%lld", sep,
                               (long long)programs, (long long)collectives,
                               kind == 0 ? "forward" : "enqueue", (long long)at_ns);
            if (len < 0 || size_t(len) >= sizeof(line)) break;  // it did not fit its own buffer
            // No room for this (older) line: stop, having kept every newer one.
            if (used + size_t(len) + 1 > n) break;
            // Shift the newer lines right, NUL included, and put this one in front of them.
            memmove(buf + size_t(len), buf, used + 1);
            memcpy(buf, line, size_t(len));
            used += size_t(len);
            out++;
        }
        return out;
    }
};

}  // namespace step_ring
