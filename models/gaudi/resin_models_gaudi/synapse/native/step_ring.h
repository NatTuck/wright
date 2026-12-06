// The step ring: the last steps' collective counts, kept in memory instead of logged. No Synapse,
// no clock of its own, so it is unit-tested with a fake clock (step_ring_test.cpp). runtime.cpp
// wraps it as rg_step_ring_* and reads it on a bounded wait's deadline.
//
// A per-step log line was rejected: ~36 steps/s is ~12 M lines a day per rank, and the log is
// not a database -- a line nobody can query at the stall is not a discriminator. The ring is
// written once per step on the step path (no allocation, no lock, no formatting, no log: a few
// relaxed stores and one release store) and read ON DEMAND only: by the bounded wait's failure
// path, which puts the tail in its error message, and by the diagnostic accessor (rg_step_ring_*
// through the glue) that asks a rank for its last steps. The cross-rank hang discriminator is a
// comparison of these: every rank of a tensor-parallel group issues the same collectives in the
// same order when they agree, so at a stall the ranks' last entries must carry equal collective
// counts -- equal, the device wedged; different, the ranks diverged (one took another path, and
// a collective waits for a peer that never came).
//
// Memory ordering. One writer in practice: a step runs on one thread (the inference actor on the
// driver, `serve` on a follower), and the ring is pushed from that thread after the step. The
// scheme is safe for more than one writer anyway, without a lock: a writer takes a slot with a
// `fetch_add` on the position (two writers never choose the same slot within a wrap), writes the
// fields with relaxed stores, then publishes the entry with a release store of `seq` -- the
// entry's position plus one, so an entry is complete iff `seq == pos + 1`. A reader loads `seq`
// with acquire: a matching entry has intact fields; an entry whose `seq` is not `pos + 1` (never
// written: 0; being rewritten: the previous value, or the new one with the fields not yet
// visible) is skipped. Nothing on the step path reads the ring, so the writer never waits on a
// reader and the reader never blocks the writer. The `collectives` a writer records is the
// relaxed count the runtime reports: that step's collectives were issued before the push, in
// program order on the writing thread.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace step_ring {

constexpr int SIZE = 128;  // entries: the last ~128 steps, far more than a stall needs
constexpr int TAIL = 16;   // what the failure path puts in its message

struct Entry {
    std::atomic<uint64_t> seq;  // 0 until written; position + 1 when the entry is complete
    int64_t programs;           // the host's count of program runs (NOT the engine's step id)
    int64_t collectives;        // the rank's running collective count when the step ended
    int32_t kind;               // 0 forward, 1 enqueue
    int32_t pad;
    int64_t at_ns;              // the clock when the step ended
};

struct Ring {
    Entry entries[SIZE] = {};
    std::atomic<uint64_t> pos{0};
    std::atomic<uint64_t> written{0};

    // Record a finished step. `now_ns` is the caller's steady clock. One call per step.
    void push(int64_t programs_, int64_t collectives_, int kind_, int64_t now_ns) {
        const uint64_t n = pos.fetch_add(1, std::memory_order_relaxed);
        Entry& e = entries[n % SIZE];
        e.programs = programs_;
        e.collectives = collectives_;
        e.kind = kind_;
        e.at_ns = now_ns;
        written.fetch_add(1, std::memory_order_relaxed);
        e.seq.store(n + 1, std::memory_order_release);
    }

    int64_t count() const { return int64_t(written.load(std::memory_order_relaxed)); }

    // Append the last `tail_` recorded steps (oldest first, at most SIZE) to `buf` as
    // `sep + "programs=P collectives=C kind=K at=NS"`. Entries being rewritten are skipped.
    // Returns the number of entries written, or -1 on a bad argument.
    int tail(char* buf, size_t n, int tail_, const char* sep) const {
        if (!buf || n == 0 || !sep) return -1;
        if (tail_ < 0 || tail_ > SIZE) tail_ = SIZE;
        buf[0] = 0;
        size_t used = 0;
        int out = 0;
        const int64_t total = count();
        const int64_t first = total > tail_ ? total - tail_ : 0;
        // oldest first, so the message reads in step order and ends at the stall
        for (int64_t k = first; k < total; k++) {
            const Entry& e = entries[k % SIZE];
            if (e.seq.load(std::memory_order_acquire) != uint64_t(k + 1)) continue;
            char line[160];
            int len = snprintf(line, sizeof(line), "%sprograms=%lld collectives=%lld kind=%s at=%lld", sep,
                               (long long)e.programs, (long long)e.collectives,
                               e.kind == 0 ? "forward" : "enqueue", (long long)e.at_ns);
            if (len < 0) break;
            if (used + size_t(len) + 1 > n) break;  // the buffer is full: the tail is what fits
            memcpy(buf + used, line, size_t(len) + 1);
            used += size_t(len);
            out++;
        }
        return out;
    }
};

}  // namespace step_ring
