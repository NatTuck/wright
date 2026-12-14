// What the process knows at a stall, captured and written to disk BEFORE anything exits. No
// Synapse and no clock of its own, so it is unit-tested without a device (diag_test.cpp).
//
// Why this exists. On 2026-12-06 at 23:47:27 the bounded event wait fired at 60 s on rank 3, named
// the recipe and the collectives, and failed the request. The process exited, the container
// restarted, and no DFA dump was written: Synapse's own no-progress TDR never got to run, because
// the process that would have written it was gone. Every DFA on disk is from an older build. We
// had built a better error message and destroyed the evidence -- the one thing a stall is worth.
//
// The rule this implements: WE CAPTURE THE DATA WHEN THE THING HAPPENS AND SAVE IT. Automatically,
// at the stall, before anything exits, into a file whose path the error line names. g_err is the
// pointer; the file is the data.
//
// The order is the contract, and `on_deadline` is the only way to get it: capture, WRITE, then publish the
// failure, and only after the publish returns, open the `window`. A publish that runs before the file is on disk
// is the bug this file exists to prevent, so the publish callback cannot be called by anything but `on_deadline`,
// and the unit test's callback reads the file back.
//
// THE WINDOW COMES LAST, AND THAT ORDER IS ALSO EVIDENCE. The window is the DFA wait: a blocking
// `synEventSynchronize` held open so SCAL's 600 s no-progress TDR can write its dump. It is deliberately longer
// than the thing that kills the process (720 s against the TDR's 600 s), so a window that opens BEFORE the
// message exists is a window that eats it. That is what happened on 2026-12-13: the deadline fired at 60 s and
// wrote three ranks' captures, then `dfa_window` opened, then the TDR killed the process -- and the error line
// never printed, because it was built after the window. Detection worked; publication did not.
//
// Everything here formats into exactly-sized buffers, never through a fixed intermediate: the
// first version passed the ~6.6 KB ring dump through a 1024-byte snprintf and silently truncated
// it -- the same class of loss one layer down, which `the_file_keeps_the_whole_ring` caught.
#pragma once
#include "step_ring.h"

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace diag {

// Everything the deadline knows, filled by the caller (runtime.cpp) from what it already holds.
// Plain data: no device, no clock, so the body can be built and checked anywhere.
struct Context {
    int rank = -1;             // this process's rank in the group, -1 when unknown
    unsigned module = 0;       // module id, the only reliable device identity
    int pid = 0;
    int slot = -1;             // the event slot that never completed
    const char* recipe = "";   // the step program's name (the wait context's)
    int64_t programs = -1;     // the host's count of program runs, NOT the engine's step id
    int kind = -1;             // the last COMPLETED step's kind: 0 forward, 1 enqueue, -1 none yet
    int64_t deadline_s = 0;    // the deadline that expired
    int64_t timeouts = 0;      // consecutive deadlines
    int64_t collectives = 0;   // the rank's collective count at the stall
    // WHERE THE HOST WAS: the section it was in WHEN IT ISSUED the last collective (`rg_ccl_site`, "layer 36")
    // and that collective's kind (`rg_ccl_last_kind`, "all_gather"). Both are the step wait's own facts -- the
    // gate that used to print them per layer is gone -- and both are last ISSUED, not necessarily stuck: with
    // the host able to run ahead, the stuck collective is at or before this ordinal. nullptr when unknown.
    //
    // The site is NOT "the section named most recently": `rg_ccl_site` is called by every program that walks a
    // step, including the sampler's io program after the step's collectives, so the most recent name is where
    // the host went NEXT. `ccl_site.h` keeps one per collective and this reads the one at the last arrival.
    const char* ccl_site = nullptr;
    const char* ccl_kind = nullptr;
    int64_t now_ns = 0;        // the runtime's monotonic clock
    int query_status = -1;     // the last synEventQuery status (22 = synBusy)
    int64_t wall_seconds = 0;  // 0: take the wall clock now
    // The first line of the file. nullptr: the deadline's own ("event wait deadline"). An ON-DEMAND capture
    // (`rg_diag_capture`, a rank that saw a peer's failure rather than its own deadline) states its reason here,
    // so the file says why it exists instead of claiming a deadline it never hit.
    const char* reason = nullptr;
    // A filename suffix, for a writer that must NOT share a name with the deadline's capture. THE COLLISION IS BY
    // CONSTRUCTION WITHOUT IT: the name is (one-second stamp, rank, pid, program run), `write_file` opens O_TRUNC,
    // and the on-demand capture fires on the error-propagation path -- plausibly the same second, rank, pid and run
    // as the gate's capture at the 60 s deadline. That is what happened: four files from the 16k wedge all carried
    // the launcher's form (`slot: -1`, `query status: -1`, `deadline: 0`) and the gate's `slot: 62 / synBusy`
    // capture -- the one field that separates "never completed" from "an earlier op wedged the stream" -- was gone.
    const char* tag = nullptr;
    // THE PER-COLLECTIVE ARRIVAL RING, PRE-RENDERED by the caller (runtime.cpp owns the ring; this header is
    // device-free and must not reach into it). nullptr means the caller had none to offer, which is printed as
    // such rather than left out -- a missing block and an empty one are different claims.
    //
    // Why it belongs in the capture: the ring records the ordinal and monotonic time of EVERY collective this rank
    // ISSUED, in memory, and until now its only writer was `rg_ccl_dump_arrivals`, which prints to stderr -- and a
    // worker process's stderr does not reach the driver's log, so three of four ranks' rings were never seen. The
    // ring is what turns "which rank was at which collective" from an inference into a measurement.
    const char* arrivals = nullptr;
    // WHAT THIS CAPTURE'S OWN DEADLINE POLICY WAS, when it is not one of the two the tail note already knows about.
    // The tail note tells a reader whether a DFA dump should exist for this stall; a block-wait capture takes no
    // window and exits immediately, so saying nothing would leave a reader waiting for a dump that was never going
    // to be written. nullptr keeps the two existing notes, unchanged.
    const char* note = nullptr;
};

// Append `format...` to `out`, sized exactly: no fixed intermediate, so nothing is truncated.
inline void addf(std::string& out, const char* format, ...) __attribute__((format(printf, 2, 3)));
inline void addf(std::string& out, const char* format, ...) {
    va_list ap;
    va_start(ap, format);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = vsnprintf(nullptr, 0, format, ap);
    va_end(ap);
    if (n > 0) {
        const size_t at = out.size();
        out.resize(at + size_t(n) + 1);
        vsnprintf(&out[at], size_t(n) + 1, format, ap2);
        out.resize(at + size_t(n));
    }
    va_end(ap2);
}

// `RESIN_DIAG_DIR`, else `$RESIN_GAUDI_CACHE/diag`, else `$HABANA_LOGS`, else `/tmp`.
inline std::string dir() {
    if (const char* d = getenv("RESIN_DIAG_DIR"); d && *d) return d;
    if (const char* c = getenv("RESIN_GAUDI_CACHE"); c && *c) return std::string(c) + "/diag";
    if (const char* l = getenv("HABANA_LOGS"); l && *l) return l;
    return "/tmp";
}

// mkdir `path` and its parent, ignoring "already there". Returns "" or the errno text.
inline std::string ensure_dir(const std::string& path) {
    const std::string parent = path.find_last_of('/') == std::string::npos
                                   ? std::string()
                                   : path.substr(0, path.find_last_of('/'));
    for (const std::string& at : {parent, path}) {
        if (at.empty()) continue;
        if (mkdir(at.c_str(), 0755) != 0 && errno != EEXIST) {
            return std::string("mkdir ") + at + ": " + strerror(errno);
        }
    }
    return "";
}

inline std::string utc_stamp(int64_t wall_seconds) {
    const time_t at = time_t(wall_seconds ? wall_seconds : int64_t(time(nullptr)));
    struct tm tm {};
    gmtime_r(&at, &tm);
    char out[96];
    snprintf(out, sizeof(out), "%04d%02d%02dT%02d%02d%02dZ", int(tm.tm_year) + 1900,
             int(tm.tm_mon) + 1, int(tm.tm_mday), int(tm.tm_hour), int(tm.tm_min), int(tm.tm_sec));
    return out;
}

// "layer 36: all_gather" -- composed EXACTLY as wait.h's `expire_message` composes it, so the file and the error
// line cannot disagree about where the host was: no stray colon when one half is missing, `?` when both are. Two
// artifacts of one stall are compared across four ranks; a formatting difference between them is a difference
// someone will spend an hour explaining.
inline std::string ccl_where(const char* site, const char* kind) {
    const bool has_site = site && *site;
    const bool has_kind = kind && *kind;
    std::string out;
    if (has_site && has_kind) {
        out = site;
        out += ": ";
        out += kind;
    } else if (has_site) {
        out = site;
    } else if (has_kind) {
        out = kind;
    } else {
        out = "?";
    }
    return out;
}

// The part that needs no device. Everything here is already in memory when the deadline fires.
inline std::string body_context(const Context& ctx, const step_ring::Ring& ring) {
    std::string out;
    out.reserve(32 * 1024);
    addf(out, "%s\n",
         (ctx.reason && *ctx.reason) ? ctx.reason
                                     : "resin diag: event wait deadline (a step's event never completed)");
    addf(out, "  utc: %s\n", utc_stamp(ctx.wall_seconds).c_str());
    addf(out, "  rank: %d   pid: %d   module: %u\n", ctx.rank, ctx.pid, ctx.module);
    addf(out, "  event slot: %d   last synEventQuery status: %d (22 = synBusy)\n", ctx.slot,
         ctx.query_status);
    addf(out, "  recipe: %s\n", (ctx.recipe && *ctx.recipe) ? ctx.recipe : "?");
    addf(out, "  program run: %lld   last completed step's kind: %s\n", (long long)ctx.programs,
         ctx.kind == 0 ? "forward" : ctx.kind == 1 ? "enqueue" : "?");
    addf(out, "  deadline: %lld s   consecutive deadlines: %lld\n", (long long)ctx.deadline_s,
         (long long)ctx.timeouts);
    addf(out, "  collectives issued: %lld\n", (long long)ctx.collectives);
    // The step wait's line carries this; the file must carry it too, or the DFA dump and the file have to be
    // joined by hand to say where the host was.
    addf(out, "  last collective issued: %s\n", ccl_where(ctx.ccl_site, ctx.ccl_kind).c_str());
    addf(out, "  monotonic clock: %lld ns\n", (long long)ctx.now_ns);
    addf(out, "\n");
    addf(out,
         "step ring: %lld steps recorded in all, all %d kept here (the error line carries the last "
         "%d)\n",
         (long long)ring.count(), step_ring::SIZE, step_ring::TAIL);
    {
        // The full ring, every entry: ~52 bytes a line, ~7 KB. Sized for the worst case and
        // appended whole -- this is the data the error line cannot carry.
        std::string text(step_ring::SIZE * 192 + 64, '\0');
        const int written = ring.tail(&text[0], text.size(), step_ring::SIZE, "\n  ");
        text.resize(strnlen(text.c_str(), text.size()));
        out += text;
        out += "\n";
        addf(out, "  (entries written: %d of %d asked for)\n", written, step_ring::SIZE);
    }
    addf(out, "\n");
    // THE ARRIVAL RING, before the device is touched, because it is already in memory: the ordinal and monotonic
    // time of the last `ccl_site::SIZE` collectives this rank issued. It is the per-collective record the capture
    // has always been missing -- the step ring above is per PROGRAM RUN, and the "last collective" line is one
    // collective, so neither can say where this rank was relative to its peers except at the very end.
    if (ctx.arrivals && *ctx.arrivals) {
        out += ctx.arrivals;
        addf(out, "\n");
    } else {
        // NOT "(not collected)": that exact phrase is the device probe's marker for a probe that was never taken, and
        // a capture that a reader greps for it must not match this line instead. A missing ring and a hung device
        // read are different facts and the file has to keep them apart.
        addf(out, "arrivals: (no ring recorded by this caller)\n\n");
    }
    // THE SPLIT IS HERE, AND IT IS THE POINT. Everything above is already in memory when the deadline fires;
    // nothing above touches the device. Below this line the capture asks the device, which is the one part that
    // can BLOCK: `device_probe` dlopens `libhlml.so` and issues `hlthunk` ioctls (status, busy-engine mask,
    // utilisation, sync manager, cs counters, reset counts) on a device that has just wedged. If one of those
    // blocks, the launcher's grace SIGKILLs this rank -- so the file is written and fsynced with this marker
    // standing BEFORE the probe is called, and a file that ends here is a file whose probe never returned.
    //
    // THAT IS A DIFFERENT FACT FROM "no probe was collected", and telling them apart is the whole reason for the
    // split: "not collected" says the caller passed nothing, this marker says the device read hung.
    addf(out,
         "device state: COLLECTING -- a file that ends here means the probe did not return: the device read "
         "blocked and the launcher's grace killed this rank before it finished. A file with a probe block below "
         "is complete.\n");
    return out;
}

// THE PART THAT ASKS THE DEVICE, appended AFTER the context above is durable (see `on_deadline`). `probe` is
// whatever the caller's probe returned; empty means nothing was collected. It also carries the closing note and
// "end of diag", so a file that lacks them is a file whose probe never returned.
inline std::string body_tail(const Context& ctx, const std::string& probe) {
    std::string out;
    out.reserve(4 * 1024);
    addf(out, "device state (best effort; a read that failed says so instead of lying):\n");
    addf(out, "%s\n", probe.empty() ? "  (not collected)" : probe.c_str());
    // THE WINDOW IS THE DEADLINE'S, AND ONLY THE DEADLINE'S. This note used to promise a `synEventSynchronize`
    // block unconditionally, which is false for an on-demand capture: that one is written on the failure path by a
    // rank that is not waiting on a device (a follower has no step event to bound -- it is blocked in the
    // transport's receive), so it takes no window and must not claim one.
    if (ctx.reason == nullptr) {
        addf(out,
             "\nnote: after this file is written the STEP wait blocks in synEventSynchronize for up to "
             "RESIN_DFA_WAIT_S (default 720 s, wait.h DFA_CAP_DEFAULT_NS) so SCAL's 600 s no-progress TDR can "
             "write its DFA (dfa_log.txt etc. under HABANA_LOGS); measured stall -> TDR: 601.2 s and 600.8 s "
             "(notes/long-context/dfa-analysis.md). The window is opened AFTER the failure is published (see "
             "on_deadline below): a window that runs first outlives the process and takes the message with it.\n");
    } else {
        addf(out,
             "\nnote: this is an ON-DEMAND capture, written on the failure path, so it took NO DFA window: the "
             "rank is not waiting on a device (a follower is blocked in the transport's receive, which has no step "
             "event to bound and no failure action of its own). The deadline's capture is the one that blocks for "
             "RESIN_DFA_WAIT_S so SCAL's TDR can write its dump.\n");
    }
    addf(out, "\nend of diag\n");
    return out;
}

// The whole body in one string, for a caller that already has the probe text. `on_deadline` does NOT use this: it
// writes `body_context` first, then probes, then appends `body_tail`.
inline std::string body(const Context& ctx, const step_ring::Ring& ring, const char* probe) {
    return body_context(ctx, ring) + body_tail(ctx, probe ? std::string(probe) : std::string());
}

// Write `content` to `path` and fsync it, and fsync the directory entry too: the file must be
// durable, because the process may be gone a millisecond after this returns.
inline bool write_file(const std::string& path, const std::string& content, std::string& err) {
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        err = std::string("open: ") + strerror(errno);
        return false;
    }
    size_t at = 0;
    while (at < content.size()) {
        const ssize_t n = write(fd, content.data() + at, content.size() - at);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            err = std::string("write: ") + strerror(errno);
            close(fd);
            return false;
        }
        at += size_t(n);
    }
    if (fsync(fd) != 0) {
        err = std::string("fsync: ") + strerror(errno);
        close(fd);
        return false;
    }
    close(fd);
    const std::string parent = path.find_last_of('/') == std::string::npos
                                   ? std::string()
                                   : path.substr(0, path.find_last_of('/'));
    if (!parent.empty()) {
        const int dfd = open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dfd >= 0) {
            fsync(dfd);
            close(dfd);
        }
    }
    return true;
}

// Append one line to an existing capture (the DFA window's outcome). Best effort.
inline bool append(const std::string& path, const char* line) {
    if (path.empty() || !line) return false;
    const int fd = open(path.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
    if (fd < 0) return false;
    const size_t n = strlen(line);
    const bool ok = write(fd, line, n) == ssize_t(n);
    fsync(fd);
    close(fd);
    return ok;
}

// Capture, WRITE the context, PROBE, append the probe, publish, then the window -- and the ORDER is the fix.
//
// TWO STAGES, because the probe is the only part that can block. `body_context` (everything already in memory)
// is written and fsynced FIRST; only then is `probe()` called, and what it returns is appended. So a probe that
// hangs on a wedged device leaves a complete context file ending at the "COLLECTING" marker, and the launcher's
// grace can SIGKILL the rank with the evidence already on disk. A single-stage write lost all of it to one
// blocking ioctl -- and the boot that was staged to chase a wedge is exactly the boot that would have lost its
// own cause that way.
//
// `probe` is a CALLABLE, not a string, so it cannot be run before the context is durable: a caller cannot
// accidentally evaluate it early, and a test can substitute one that blocks or raises. It returns the device
// block as text; empty means nothing was collected.
//
// `publish` receives the path written ("" if the write failed) and the failure reason (nullptr on success), so the
// error line can name the file, or say why there is none. `window` runs AFTER `publish` returns: a window that
// blocks for longer than the thing that kills the process must never run before the message it would destroy.
//
// Returns the path ("" if nothing was written).
template <class Probe, class Publish, class Window>
inline std::string on_deadline(const Context& ctx, const step_ring::Ring& ring, Probe probe,
                               Publish publish, Window window) {
    const std::string base = dir();
    std::string path;
    std::string err = ensure_dir(base);
    if (err.empty()) {
        const std::string stamp = utc_stamp(ctx.wall_seconds);
        path = base + "/diag-" + stamp + "-rank" + std::to_string(ctx.rank) + "-pid" +
               std::to_string(ctx.pid) + "-run" + std::to_string(ctx.programs) +
               ((ctx.tag && *ctx.tag) ? std::string("-") + ctx.tag : std::string()) + ".txt";
        // STAGE ONE: the context, durable before the device is touched. `write_file` fsyncs the file and its
        // directory entry, so this is on disk, not merely in the page cache.
        if (!write_file(path, body_context(ctx, ring), err)) path.clear();
    }
    // PUBLISH AS SOON AS THE CONTEXT IS DURABLE, before the probe. The probe can hang, and a message published
    // after it would be a message the launcher's grace destroys -- the same ordering bug this file has already
    // been through once, one stage further out. It also means the file's name is known while the probe is still
    // running, so an observer can read the context without waiting for the device.
    publish(path.empty() ? "" : path.c_str(), err.empty() ? nullptr : err.c_str());
    if (!path.empty()) {
        // STAGE TWO: ask the device, then append. A probe that raises is reported in the file rather than
        // replacing the context with an exception, and a probe that never returns simply never appends -- which
        // the marker above already explains.
        std::string device;
        try {
            device = probe();
        } catch (...) {
            device = "  (the probe raised; the device read did not complete)";
        }
        append(path, body_tail(ctx, device).c_str());
    }
    window();
    return path;
}

// A probe already read as text, for a caller that has it (and for tests). Same two stages: the text is appended
// after the context is durable.
template <class Publish, class Window>
inline std::string on_deadline(const Context& ctx, const step_ring::Ring& ring, const char* probe,
                               Publish publish, Window window) {
    return on_deadline(
        ctx, ring, [probe] { return probe ? std::string(probe) : std::string(); }, publish, window);
}

// The same, with no window: the on-demand capture (`rg_diag_capture`) has none -- a rank that saw a peer's
// failure is not waiting on a device and must not sit in one for 720 s.
template <class Probe, class Publish>
inline std::string on_deadline(const Context& ctx, const step_ring::Ring& ring, Probe probe,
                               Publish publish) {
    return on_deadline(ctx, ring, probe, publish, [] {});
}

template <class Publish>
inline std::string on_deadline(const Context& ctx, const step_ring::Ring& ring, const char* probe,
                               Publish publish) {
    return on_deadline(ctx, ring, probe, publish, [] {});
}

}  // namespace diag
