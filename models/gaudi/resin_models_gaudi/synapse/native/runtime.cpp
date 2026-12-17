// Thin C API over Synapse (runtime) for Gaudi2, called from Python through ctypes and from resin's native step
// programs. Resin plans every step on the host. Graph building and compiling are in graph.cpp.
//
// One device per process; multi-card serving runs one process per card. Work issues on a context: a stream on
// its own queue slot, with its own workspace and pinned staging buffers. Each thread issues on its current
// context (rg_context_use); a thread starts on context 0, which rg_init creates. A process that serves several
// models gives each model its own context.
#include "diag.h"
#include "ccl_site.h"
#include "graph.h"
#include "step_ring.h"
#include "wait.h"

// The driver's user-space API, for the device state a stall needs. `hlthunk.h` needs drm.h, which
// lives in /usr/include/drm (build.py passes -I/usr/include/drm for this translation unit only).
#include <hlthunk.h>
#include <hccl.h>
#include <synapse_common_types.hpp>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <mutex>
#include <pthread.h>
#include <signal.h>
#include <unordered_map>
#include <unistd.h>
#include <time.h>
#include <thread>
#include <dlfcn.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif

thread_local char g_err[RG_ERR_BYTES];

struct Recipe {
    synRecipeHandle h = nullptr;
    uint64_t workspace_size = 0;
    std::vector<synLaunchTensorInfoExt> binds;   // one per persistent tensor
    std::vector<std::string> names;
    std::unordered_map<std::string, int> index;
    std::string graph_name;                      // rg_recipe_name: every recipe must have one
};

static const int kRing = 32;              // pinned slots for small non-blocking uploads (rg_h2d_nb)
static const size_t kSlot = 64 << 10;
static const size_t kStage = 64ull << 20; // pinned staging buffer of rg_h2d and rg_d2h

struct Context {
    synStreamHandle stream = nullptr;
    uint64_t affinity = 0;                // the stream's queue slot (a mask)
    uint64_t ws = 0, ws_size = 0;         // workspace of the recipes launched on this context
    void* stage = nullptr;
    synEventHandle h2d_ev[2] = {nullptr, nullptr};  // rg_h2d staging halves
    char* ring = nullptr;
    synEventHandle ring_ev[kRing] = {};
    bool ring_used[kRing] = {};
    int ring_i = 0;
    hcclComm_t comm = nullptr;            // this context's communicator (rg_ccl_init), else the process default
    uint64_t tail_buf = 0;                // 4 bytes, for the tail collective (rg_ccl_tail): a real op after the tail
    // CONCURRENT USE OF A CONTEXT IS UNSUPPORTED, and `d2h_ev` sharpens the reason rather than repeating `stage`'s.
    // Two threads sharing a context already corrupt the staging buffer; the event adds a SILENT failure mode on top:
    // A records it, B re-records it, A's wait then completes on B's copy, and A returns and memcpys stale data having
    // waited for a completion that was never its own. Not more likely than the buffer race -- it is the same
    // unsupported configuration -- but much worse to diagnose, so it is stated rather than glossed as "already
    // serialises on the buffer".
    synEventHandle block_ev = nullptr;
    synEventHandle d2h_ev = nullptr;
};

static synDeviceId g_dev;
static bool g_init = false;
static int g_card = -1;
static unsigned g_module = 0;
// THIS PROCESS'S RANK, for the diag's filename and body. The diag used to say `rank: -1` because nothing
// plumbed it: the rank is a property of the LAUNCH (one process a card), so the launcher states it
// (`rg_set_rank`) and the deadline path reads it. -1 stays "unknown", never a guessed 0.
static int g_rank = -1;
// The driver's reset counters AT DEVICE OPEN (`hlthunk_get_reset_count_info`, what the diag prints as
// `resets: hard N`). They are cumulative since driver load, so a value alone cannot be attributed to a run: a
// deadline prints the baseline beside the current count and the delta is the evidence. 0 = not read.
static unsigned g_reset_baseline_hard = 0;
static unsigned g_reset_baseline_soft = 0;
static bool g_reset_baseline_known = false;
static const int kContexts = 8;
static std::atomic<Context*> g_contexts[kContexts] = {};
static int g_context_count = 0;
static thread_local int t_context = 0;
// Fixed storage: recipes load on some threads while others launch.
static const int kRecipes = 1 << 16;
static Recipe* g_recipes[kRecipes] = {};
static int g_recipe_count = 0;
static const int kEvents = 64;
static synEventHandle g_ev[kEvents] = {};       // rg_event_* slots
static int g_ev_context[kEvents] = {};          // the context that recorded each slot last
static bool g_ev_timed[kEvents] = {};           // slots whose events collect device time
// Guards the recipe and context tables and the workspaces.
static std::mutex g_mu;
// Device allocations: the address rg_malloc returned -> the raw address.
static std::unordered_map<uint64_t, uint64_t> g_alloc;
static std::mutex g_alloc_mu;

RG_API int64_t rg_now_ns();
// THIS PROCESS'S RANK (`rg_set_rank`), for the diag's filename and body; -1 until a launcher states it.
RG_API void rg_set_rank(int rank);
// The driver's per-card reset counters (defined with the device probe, below; read at open for the baseline).
static bool reset_counts(unsigned* hard, unsigned* soft);
// Write this rank's diag NOW, from the failure path (`rg_diag_capture`), for a rank that saw a peer's failure
// rather than its own deadline. Best effort, no device call of its own beyond the probe, never blocks.
RG_API int rg_diag_capture(const char* reason);
// The collective gate's counters, KEPT WITH NOTHING TO INCREMENT THEM. The gate is removed (it cost 13.6 ms of
// a 19.9 ms bs1 decode step, 81 x ~168 us); these six getters stay for one boot so the boot can PROVE the
// removal -- `ccl_gates` must read 0 -- and they are dead the moment that boot is in. They read 0 now, always.
RG_API uint64_t rg_ccl_wait_ns();
RG_API uint64_t rg_ccl_wait_count();
RG_API uint64_t rg_ccl_kernel_ns();
RG_API uint64_t rg_ccl_ccl_ns();
RG_API uint64_t rg_ccl_polls();
RG_API uint64_t rg_ccl_sleeps();
// WHERE THIS RANK HAD GOT TO, for the step wait's deadline line: the kind of the last collective issued, and the
// section the host was in WHEN IT ISSUED IT (`rg_ccl_site`, recorded per collective in `ccl_site.h`). "last
// collective", not "the collective": the host runs ahead of the device now, so the stuck op is at or before this
// one.
RG_API const char* rg_ccl_last_kind();
RG_API const char* rg_ccl_last_site();
RG_API int rg_ccl_site(const char* name);
// Submit HCL's accumulated collective work items (the flush at the end of a program run; see rg_ccl_flush).
RG_API int rg_ccl_flush();
// A TRIVIAL REAL COLLECTIVE at the end of a program run, so the burst's tail is never the last op (rg_ccl_tail).
RG_API int rg_ccl_tail();
// The arrival ring: `CCLSKEW` lines on stderr, for comparing the four ranks' collective arrivals (see the ring).
RG_API void rg_ccl_dump_arrivals();

// ---------------------------------------------------------------- the block deadline (declared here, defined below)
// EVERY wait in this file that is not the step wait and not the DFA window is bounded by this, and on expiry it
// captures, publishes, tells the group and EXITS. It never returns: a stuck stream has no recovery, and a caller
// that could carry on would carry on into the same block.
//
// WHY ONE POLICY AND NOT EIGHT. The eight waits were each written as the simplest locally-correct thing -- a
// synchronous copy is "supposed" to block -- and nobody owned the composition. The union of eight local decisions
// was a host that could hang forever with no bound and no diagnosis, which is the mechanical reason every capture
// this project owns came from a bystander rather than from the rank that was actually stuck.
//
// WHAT THIS IS NOT. It is not a fix and it is not a diagnosis. It converts a silent 600 s death into a named 5 s
// failure with a file beside it, which is what makes the next stall attributable at all.
enum BlockKind {
    BK_H2D_SLOT,
    BK_H2D_DRAIN,
    BK_D2H_CHUNK,
    BK_RING_SLOT,
    BK_SYNC,
    BK_SYNC_ALL,
    BK_GROW_WS,
    BK_DESTROY,
    BK_COUNT,
};
// The WHAT of the line: the operation, in the words a reader who has never opened this file would use.
static const char* const kBlockWhat[BK_COUNT] = {
    "a host-to-device staging copy (slot reuse)",
    "a host-to-device upload (completion)",
    "a device-to-host download (chunk)",
    "a small upload (ring slot reuse)",
    "a stream synchronise",
    "a stream synchronise (every context)",
    "a workspace grow (draining before the old workspace is freed)",
    "a context teardown (draining before the stream is destroyed)",
};
// NO BASELINE STATE, AND NO PER-WAIT MEASUREMENT. An earlier draft kept a running maximum and a count per kind so
// the expiry line could say "should take <= 71 us" from this run's own samples. That is two atomics and an extra
// clock read on every wait in the hot path -- and the engine's problem is that it is too slow, not that its
// diagnostics are too vague. The nominal figure comes from the size at the call site and one measured rate constant
// (see `wait::TRANSPORT_BYTES_PER_SECOND`), which costs a division on the expiry path only and no state at all.

static int64_t block_deadline_ns() {
    static int64_t ns = wait::block_deadline_ns_from_env(getenv("RESIN_BLOCK_WAIT_S"));
    return ns;
}

static void block_expire(BlockKind kind, int64_t bytes, const char* file, int line, int status)
    __attribute__((noreturn));
static void block_wait_event(BlockKind kind, synEventHandle ev, int64_t bytes, const char* file, int line);
static void block_wait_stream(Context* c, BlockKind kind, int64_t bytes, const char* file, int line);
// The arrival ring rendered for a capture. Defined with the diagnostics below; declared here because the STEP wait's
// capture needs it too -- and that is the path that actually fires. A boot on 2026-12-14 had rank 0 write the one
// capture of a wedge and say `arrivals: (no ring recorded by this caller)`, because only the block captures set it.
static std::string arrivals_text();

#define BLOCK_WAIT_EVENT(kind, ev, bytes) block_wait_event((kind), (ev), (bytes), __FILE__, __LINE__)
#define BLOCK_WAIT_STREAM(c, kind, bytes) block_wait_stream((c), (kind), (bytes), __FILE__, __LINE__)

// Bounded event waits. A host blocked in synEventSynchronize has no bound: a wedged device costs the
// whole blind window before the container's restart policy notices (ten minutes, measured). The
// wait polls to a hard deadline instead and names, on expiry, the recipe and the step the caller was
// waiting for (rg_wait_context), so the line says what wedged rather than which slot. The decision
// itself is wait.h, unit-tested with a fake clock (wait_test.cpp).
//   RESIN_EVENT_WAIT_S: the deadline in seconds (default 60; see wait::DEFAULT_NS for why).
static long g_event_wait_ns() {
    static long ns = wait::deadline_ns_from_env(getenv("RESIN_EVENT_WAIT_S"));
    return ns;
}
// Consecutive waits that hit the deadline without a success between them (wait::Timeouts).
static wait::Timeouts g_wait_timeouts;
// Defined with the collectives below; read on a deadline for the hang discriminator.
static std::atomic<uint64_t> g_ccl_count{0};
// THE COLLECTIVE GATE'S OWN LATENCY, accumulated: how long its per-collective wait blocked, and how many gates
// ran. KEPT WITH NOTHING TO INCREMENT THEM, for one boot: the gate is removed, so a reading of 0 is the removal's
// own evidence (`ccl_gates`), and the counters are dead once that boot is in. When they were live they answered
// the one question a launch-count profile cannot: of the ~290 us between two recipe launches, how much was the
// per-layer collective and how much the kernel -- and the answer (ccl_kernel 0.0, ccl_ccl 13.6 ms a step at bs1)
// is what removed the gate.
static std::atomic<uint64_t> g_ccl_wait_ns{0};
static std::atomic<uint64_t> g_ccl_wait_count{0};
// THE SPLIT, from when the gate was live: a "pre_*" gate was the KERNEL DRAIN since the previous gate (the launch
// between them), a gate after a collective was that collective's own wait. The ratio was the question -- is the
// ~205 us between two launches the kernel or the collective? -- and the answer is why the gate is gone
// (`ccl_kernel` 0.0 at every gate, `ccl_ccl` 13.6 ms a step). Kept, unincremented, for the one proving boot.
static std::atomic<uint64_t> g_ccl_kernel_ns{0};
static std::atomic<uint64_t> g_ccl_ccl_ns{0};
static std::atomic<uint64_t> g_ccl_polls{0};
static std::atomic<uint64_t> g_ccl_sleeps{0};
// THE ARRIVAL RING: when this rank ISSUED each collective, for the last 128. A collective cannot complete until
// EVERY rank has issued it, so if one rank issues collective N 130 us after another, every rank's N lasts at least
// 130 us -- invisible in a single rank's counters. The four ranks' rings, compared index by index, are the skew.
// (It was written inside the gate; the gate is gone, so the same instant is recorded where the collective is
// issued. MEASURED cost: one clock read and three relaxed stores, ~25 ns a collective, ~2 us a step.)
static const int kArrivals = 128;
static std::atomic<uint64_t> g_arrival_ns[kArrivals];
static std::atomic<uint64_t> g_arrival_ord[kArrivals];
static std::atomic<uint64_t> g_arrival_head{0};
// THE SKEW LOG, A FILE PER RANK, WRITTEN AS IT GOES. stderr lost three of four ranks: a bench worker leaves through
// `os._exit`, which skips `atexit` and any buffered dump, which is the same reason the launch log is a mapped file
// (`scripts/launch_timeline.py`). `RESIN_CCLSKEW_DIR` -> `skew.<pid>.tsv`, one line a collective, appended per
// collective, so the file is complete whatever way the process leaves. PLUS a `flush` row per `rg_ccl_flush` whose
// ordinal is the collective count so far -- not a collective's own ordinal, so an ordinal is NOT unique in the
// file; a reader that keys by ordinal must filter on the kind. Env-gated: unset costs one cached int test.
static int g_skew_fd = -2;  // -2 unopened, -1 none
static bool skew_open() {
    if (g_skew_fd == -2) {
        const char* dir = getenv("RESIN_CCLSKEW_DIR");
        if (!dir || !*dir) {
            g_skew_fd = -1;
        } else {
            std::string path = std::string(dir) + "/skew." + std::to_string(getpid()) + ".tsv";
            g_skew_fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        }
    }
    return g_skew_fd >= 0;
}
// THE KIND IS THE FOURTH COLUMN, and its absence was a defect in this instrument. A boot on 2026-12-14 gave four
// files whose last ordinals were 33,329 / 33,403 / 33,403 / 33,403, and the files could not say whether the three
// ahead were "the same sequence, one rank behind" or "a DIFFERENT sequence at the same ordinal". Both produce
// identical files, and the two have different causes and different fixes. The kind is already in
// `g_last_ccl_kind` at this point -- every collective sets it one line before calling `ccl_arrival` -- so the
// column costs one pointer read and nothing else.
static void skew_note(uint64_t ordinal, uint64_t ns, const char* kind) {
    if (!skew_open()) return;
    dprintf(g_skew_fd, "%llu\t%llu\t%u\t%s\n", (unsigned long long)ordinal, (unsigned long long)ns, g_module,
            (kind && *kind) ? kind : "?");
}
// WHERE THE HOST WAS IN THE STEP, for the step wait's deadline line. THE SITE IS RECORDED PER COLLECTIVE, not as
// one global: `rg_ccl_site` is called by every program that walks a step (the step program per section, and the
// SAMPLER's io program after it), so a single buffer read at deadline time named where the host was going next,
// not where the last collective was. A DFA read of a real stall caught it -- our line said `out: all_gather` when
// the last collective issued was the head's logits all-gather. `ccl_site.h` holds the ring and its reasoning.
static ccl_site::Ring g_ccl_site;
static_assert(ccl_site::SIZE == kArrivals,
              "the site ring and the arrival ring carry the same events and must keep the same count");
// The kind of the last collective issued (a string literal, so the pointer is stable). Set beside the count.
static std::atomic<const char*> g_last_ccl_kind{nullptr};
// Record this rank's arrival at a collective, at the moment it is ISSUED (the gate used to do this before its
// wait). In memory always; the file only when RESIN_CCLSKEW_DIR is set.
static void ccl_arrival() {
    const uint64_t at = g_arrival_head.fetch_add(1, std::memory_order_relaxed);
    const int64_t now = rg_now_ns();
    g_arrival_ord[at % kArrivals].store(at, std::memory_order_relaxed);
    g_arrival_ns[at % kArrivals].store(uint64_t(now), std::memory_order_relaxed);
    // THE SITE AT THE ISSUE, beside the ordinal: a 64-byte copy and one atomic store, ~30-50 ns against a ~168 us
    // collective. This is what `rg_ccl_last_site` reads; the current name alone is not published anywhere.
    g_ccl_site.arrival(at);
    skew_note(at, uint64_t(now), g_last_ccl_kind.load(std::memory_order_relaxed));
}

// The step ring's storage, here so the deadline path (below) can read it; the accessors are with
// the rest of the ring further down.
static step_ring::Ring g_step_ring;
// The kind of the last step this rank recorded (0 forward, 1 enqueue, -1 before the first), set by
// `rg_step_ring_push` and read by the capture. It lives beside the ring and not in the wait context because it
// is PROCESS state, not thread state: the capture that needs it can run on a thread that never saw a step.
static std::atomic<int> g_last_step_kind{-1};
RG_API int rg_step_ring_tail(char* buf, size_t n, int tail, const char* sep);
// What the calling thread is waiting for: set by the host around a step (rg_wait_context).
static thread_local char t_wait_recipe[128] = {0};
static thread_local int64_t t_wait_step = -1;

static Context* current() {
    Context* c = g_contexts[t_context].load(std::memory_order_relaxed);
    if (!c) snprintf(g_err, sizeof(g_err), "no Gaudi device is open");
    return c;
}
#define CTX(c) Context* c = current(); if (!c) return -1

RG_API const char* rg_last_error() { return g_err; }

static std::string read_sys(int card, const char* f) {
    std::string p = "/sys/class/accel/accel" + std::to_string(card) + "/device/" + f;
    FILE* fp = fopen(p.c_str(), "r");
    if (!fp) return "";
    char buf[128] = {0};
    if (!fgets(buf, sizeof(buf), fp)) buf[0] = 0;
    fclose(fp);
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}

// A new stream on queue slot `affinity` (0: the slot Synapse picks).
static Context* new_context(uint64_t affinity) {
    auto* c = new Context();
    synStatus s = synStreamCreateGeneric(&c->stream, g_dev, 0);
    if (s != synSuccess) { delete c; fail(s, "synStreamCreateGeneric"); return nullptr; }
    const char* what = "synStreamSetAffinity";
    if (affinity) s = synStreamSetAffinity(g_dev, c->stream, affinity);
    if (s == synSuccess) { what = "synStreamGetAffinity"; s = synStreamGetAffinity(g_dev, c->stream, &c->affinity); }
    if (s != synSuccess) { synStreamDestroy(c->stream); delete c; fail(s, what); return nullptr; }
    return c;
}

static void destroy_context(Context* c) {
    // Bounded. This is a teardown, so a rank that reaches here is already leaving -- but it may be leaving because
    // something wedged, and an unbounded drain here is the last chance to lose the evidence. Its capture carries its
    // own tag ("block"), so it cannot truncate the deadline capture that says why the process is going.
    BLOCK_WAIT_STREAM(c, BK_DESTROY, 0);
    if (c->ws) synDeviceFree(g_dev, c->ws, 0);
    if (c->stage) synHostFree(g_dev, c->stage, 0);
    if (c->ring) synHostFree(g_dev, c->ring, 0);
    for (auto& e : c->h2d_ev) if (e) synEventDestroy(e);
    for (auto& e : c->ring_ev) if (e) synEventDestroy(e);
    if (c->block_ev) synEventDestroy(c->block_ev);
    if (c->d2h_ev) synEventDestroy(c->d2h_ev);
    synStreamDestroy(c->stream);
    delete c;
}

// THE NATIVE SIGNALLED-CAPTURE WATCHER: the GIL-proof half of the pair.
//
// `resin/process.py::capture_on_terminate` installs a Python thread that `sigwait`s SIGTERM and then writes the
// capture. It works for the case we actually hit -- `torch.distributed`'s `Work.wait()` releases the GIL, so a
// Python thread can run -- but it needs the GIL, and a rank blocked in a C call that holds the GIL would never
// reach it. This watcher cannot be defeated by the GIL: it is a native thread in `sigwaitinfo`, and the capture it
// runs is the runtime's own `rg_diag_capture`.
//
// THE MASK MUST BE IN PLACE BEFORE THE THREAD EXISTS, and it is taken at `rg_init`, before the first Synapse call:
// a thread created before the mask inherits an unblocked one and can take the signal itself, which is the default
// action. That is also why the PYTHON watcher must stand down when this one is present -- see
// `_block_terminate`, which defers on `_resin.NATIVE_SIGTERM_WATCHER` -- because whichever `sigwait` is already
// waiting owns the signal, and an emergent winner is not a design.
//
// WHAT THE PAIR STILL DOES NOT COVER, said plainly: a SIGKILL (the launcher's last resort, and `die_with_parent`'s
// PR_SET_PDEATHSIG) cannot be caught by anything, and an OOM kill is SIGKILL. A rank killed that way writes
// nothing. The marker (`write_fail_marker`) is what makes the group's other ranks capture in that case; it is the
// only path that covers a peer that dies without a deadline.
static std::atomic<bool> g_sigterm_owned{false};

static void install_sigterm_watcher() {
    if (g_sigterm_owned.exchange(true)) return;
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGTERM);
    // BEFORE the thread: the new thread inherits the mask, and every thread created after this point does too.
    pthread_sigmask(SIG_BLOCK, &set, nullptr);
    std::thread([] {
        sigset_t wait;
        sigemptyset(&wait);
        sigaddset(&wait, SIGTERM);
        for (;;) {
            if (sigwaitinfo(&wait, nullptr) < 0) continue;  // EINTR: wait again
            // THE REASON SAYS WHERE IT CAME FROM and what it is not, so a capture's first line is never a claim
            // about a deadline it did not hit.
            rg_diag_capture(
                "resin diag: signalled by the launcher after another rank failed (not a deadline), from the "
                "native watcher");
            _exit(1);
        }
    }).detach();
}

// Whether this process's SIGTERM belongs to the native watcher. Python asks before it installs its own, so the
// winner is decided rather than raced.
RG_API int rg_sigterm_owned() { return g_sigterm_owned.load() ? 1 : 0; }

// Acquire accel `card` (its /sys/class/accel index). A busy card returns -1.
RG_API int rg_init(int card) {
    if (g_init) return g_card;
    // BEFORE the first Synapse call, so the mask precedes any thread Synapse starts.
    install_sigterm_watcher();
    CHK(synInitialize());
    if (read_sys(card, "status") != "Operational") {
        synDestroy();
        snprintf(g_err, sizeof(g_err), "Gaudi card %d is not operational", card);
        return -1;
    }
    unsigned module = unsigned(std::stoul(read_sys(card, "module_id")));
    if (synDeviceAcquireByModuleId(&g_dev, module) != synSuccess) {
        synDestroy();
        snprintf(g_err, sizeof(g_err), "Gaudi card %d is busy", card);
        return -1;
    }
    g_module = module;
    // THE RESET BASELINE, taken at open: the driver's counters are cumulative since driver load, so a deadline
    // prints this beside the current value and the delta is what belongs to the run.
    {
        unsigned hard = 0, soft = 0;
        g_reset_baseline_known = reset_counts(&hard, &soft);
        g_reset_baseline_hard = hard;
        g_reset_baseline_soft = soft;
    }
    Context* c = new_context(0);
    if (!c) return -1;
    CHK(synHostMalloc(g_dev, kStage, 0, &c->stage));
    g_contexts[0].store(c);
    g_context_count = 1;
    g_card = card;
    g_init = true;
    return card;
}

RG_API int rg_module_id() { return g_init ? int(g_module) : -1; }

RG_API void rg_set_rank(int rank) { g_rank = rank; }

RG_API int rg_driver_version(char* out, int size) {
    CHK(synDriverGetVersion(out, unsigned(size)));
    return 0;
}

// ---------------------------------------------------------------- contexts
// A new context on queue slot `affinity` (a mask; 0: the lowest slot that no context uses). Returns its id.
RG_API int rg_context_create(uint64_t affinity) {
    if (!g_init) { snprintf(g_err, sizeof(g_err), "no Gaudi device is open"); return -1; }
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_context_count == kContexts) { snprintf(g_err, sizeof(g_err), "context: all %d are in use", kContexts); return -1; }
    if (!affinity) {
        uint64_t range = 0, used = 0;
        CHK(synDeviceGetAffinityMaskRange(g_dev, &range));
        for (int i = 0; i < g_context_count; i++) used |= g_contexts[i].load()->affinity;
        const uint64_t free = range & ~used;
        if (!free) {
            snprintf(g_err, sizeof(g_err), "context: every queue slot (mask %#lx) has a stream", (unsigned long)range);
            return -1;
        }
        affinity = free & (~free + 1);
    }
    Context* c = new_context(affinity);
    if (!c) return -1;
    g_contexts[g_context_count].store(c);
    return g_context_count++;
}

// Make context `id` this thread's current context; returns the one it replaces, or -1.
RG_API int rg_context_use(int id) {
    if (id < 0 || id >= kContexts || !g_contexts[id].load()) { snprintf(g_err, sizeof(g_err), "context: no context %d", id); return -1; }
    const int previous = t_context;
    t_context = id;
    return previous;
}

RG_API int rg_context_current() { return t_context; }

// The queue slot (mask) of context `id`, or 0.
RG_API uint64_t rg_context_affinity(int id) {
    if (id < 0 || id >= kContexts) return 0;
    Context* c = g_contexts[id].load();
    return c ? c->affinity : 0;
}

// Wait for the current context's work.
// Drain the current context's stream. Bounded: a drain behind a wedged op used to hang here with no deadline and no
// diagnostic, and `device.sync()` is called from failure paths where that is exactly the wrong time to go silent.
RG_API int rg_sync() { CTX(c); BLOCK_WAIT_STREAM(c, BK_SYNC, 0); return 0; }

// Wait for the work of every context.
RG_API int rg_sync_all() {
    for (auto& slot : g_contexts) if (Context* c = slot.load()) BLOCK_WAIT_STREAM(c, BK_SYNC_ALL, 0);
    return 0;
}

RG_API int rg_shutdown() {
    if (!g_init) return 0;
    rg_sync_all();
    for (int i = 0; i < g_recipe_count; i++) { synRecipeDestroy(g_recipes[i]->h); delete g_recipes[i]; g_recipes[i] = nullptr; }
    g_recipe_count = 0;
    rg_destroy_graphs();
    for (auto& kv : g_alloc) synDeviceFree(g_dev, kv.second, 0);
    g_alloc.clear();
    for (auto& e : g_ev) { if (e) synEventDestroy(e); e = nullptr; }
    for (auto& t : g_ev_timed) t = false;
    for (auto& slot : g_contexts) if (Context* c = slot.exchange(nullptr)) destroy_context(c);
    g_context_count = 0;
    synDeviceRelease(g_dev);
    synDestroy();
    g_card = -1;
    g_init = false;
    return 0;
}

// ---------------------------------------------------------------- memory
RG_API uint64_t rg_malloc(uint64_t bytes) {
    uint64_t raw = 0;
    synStatus s = synDeviceMalloc(g_dev, (bytes ? bytes : 256) + 256, 0, 0, &raw);
    if (s != synSuccess) { fail(s, "synDeviceMalloc"); return 0; }
    // 256-byte alignment: recipe sections bound at these addresses are validated at 256 (a 128-aligned
    // section fails synLaunchWithExternalEventsExt status=30 at the larger replay-kept group counts).
    const uint64_t aligned = (raw + 255) & ~uint64_t(255);
    std::lock_guard<std::mutex> lock(g_alloc_mu);
    g_alloc[aligned] = raw;
    return aligned;
}
RG_API int rg_free(uint64_t addr) {
    uint64_t raw;
    {
        std::lock_guard<std::mutex> lock(g_alloc_mu);
        auto it = g_alloc.find(addr);
        if (it == g_alloc.end()) { snprintf(g_err, sizeof(g_err), "free: %#lx was not allocated here", (unsigned long)addr); return -1; }
        raw = it->second;
        g_alloc.erase(it);
    }
    CHK(synDeviceFree(g_dev, raw, 0));
    return 0;
}

RG_API int rg_mem_info(uint64_t* free_bytes, uint64_t* total_bytes) {
    CHK(synDeviceGetMemoryInfo(g_dev, free_bytes, total_bytes));
    return 0;
}

RG_API void* rg_host_malloc(uint64_t bytes) {
    void* p = nullptr;
    synStatus s = synHostMalloc(g_dev, bytes, 0, &p);
    if (s != synSuccess) { fail(s, "synHostMalloc"); return nullptr; }
    return p;
}
RG_API int rg_host_free(void* p) { CHK(synHostFree(g_dev, p, 0)); return 0; }

static int stage(Context* c) {
    if (!c->stage) CHK(synHostMalloc(g_dev, kStage, 0, &c->stage));
    return 0;
}

// Synchronous host->device copy.
RG_API int rg_h2d(uint64_t dst, const void* src, uint64_t bytes) {
    CTX(c);
    if (stage(c)) return -1;
    const char* s = (const char*)src;
    const size_t half = kStage / 2;
    if (!c->h2d_ev[0]) for (auto& e : c->h2d_ev) CHK(synEventCreate(&e, g_dev, 0));
    bool pending[2] = {false, false};
    int last = -1;
    size_t last_n = 0;
    for (int b = 0; bytes; b ^= 1) {
        size_t n = bytes < half ? bytes : half;
        char* buf = (char*)c->stage + b * half;
        if (pending[b]) BLOCK_WAIT_EVENT(BK_H2D_SLOT, c->h2d_ev[b], int64_t(n));
        memcpy(buf, s, n);
        CHK(synMemCopyAsync(c->stream, (uint64_t)buf, n, dst, HOST_TO_DRAM));
        CHK(synEventRecord(c->h2d_ev[b], c->stream));
        pending[b] = true;
        last = b;
        last_n = n;
        s += n; dst += n; bytes -= n;
    }
    // THE DRAIN IS REPLACED, NOT REMOVED, AND THE DIFFERENCE MATTERS. `synStreamSynchronize` waited for every op
    // ahead of this copy; the LAST CHUNK'S OWN EVENT waits for exactly the same set, because an event completes when
    // everything ahead of it on the stream does. So this is NOT a cheaper wait and it is NOT "strictly tighter" --
    // an earlier version of this comment claimed both, and both are wrong. What changes is the MECHANISM: a blocking
    // driver call with no bound and no way to report becomes a polled query that can have a deadline, a kind and a
    // caller line. That is the whole point, and it is enough.
    //
    // What it does guarantee, and the old drain did too: on return every chunk's copy is complete, so the staging
    // halves are free and the caller's bytes are on the device.
    //
    // A ZERO-BYTE UPLOAD IS NO LONGER A BARRIER. With `bytes == 0` the loop never runs and nothing is waited for,
    // where the old drain would have drained the stream. No caller in this tree passes zero; say so here so that a
    // future one does not rely on it.
    if (last >= 0) BLOCK_WAIT_EVENT(BK_H2D_DRAIN, c->h2d_ev[last], int64_t(last_n));
    return 0;
}
// Small non-blocking uploads (per-launch tokens / metadata): a ring of pinned slots.
RG_API int rg_h2d_nb(uint64_t dst, const void* src, uint64_t bytes) {
    if (bytes > kSlot) return rg_h2d(dst, src, bytes);
    CTX(c);
    if (!c->ring) {
        CHK(synHostMalloc(g_dev, kRing * kSlot, 0, (void**)&c->ring));
        for (auto& e : c->ring_ev) CHK(synEventCreate(&e, g_dev, 0));
    }
    const int i = c->ring_i;
    c->ring_i = (c->ring_i + 1) % kRing;
    // BOUNDED. `ring_used[i]` is set below and cleared NOWHERE, so from the 33rd call in a process every call waits
    // here -- on the copy that used this slot 32 calls ago, which is downstream of every collective issued since.
    // That made this the single most likely place for a stuck rank to die silently: it is entered once or twice per
    // decode step, from the sampler's own section, immediately after the step program's head all-gather.
    if (c->ring_used[i]) BLOCK_WAIT_EVENT(BK_RING_SLOT, c->ring_ev[i], int64_t(bytes));
    memcpy(c->ring + i * kSlot, src, bytes);
    CHK(synMemCopyAsync(c->stream, (uint64_t)(c->ring + i * kSlot), bytes, dst, HOST_TO_DRAM));
    CHK(synEventRecord(c->ring_ev[i], c->stream));
    c->ring_used[i] = true;
    return 0;
}

RG_API int rg_d2h(void* dst, uint64_t src, uint64_t bytes) {
    CTX(c);
    if (stage(c)) return -1;
    // ONE EVENT FOR THE CHUNK, NOT A DRAIN OF THE STREAM -- and, as at rg_h2d, that is a change of MECHANISM, not a
    // cheaper wait: the chunk's event waits for the same set of operations the drain did. What it buys is a bound, a
    // kind and a caller line; what it does NOT buy is time. An earlier version of this comment claimed the 1,040 CP4
    // verification calls were "plausibly a large part of a boot's ~187 s"; that was an assumption with no measurement
    // behind it, and it is withdrawn. The load time is still unattributed.
    //
    // What it does guarantee, and the drain did too: the host `memcpy` below reads completed device data.
    if (!c->d2h_ev) CHK(synEventCreate(&c->d2h_ev, g_dev, 0));
    char* d = (char*)dst;
    while (bytes) {
        size_t n = bytes < kStage ? bytes : kStage;
        CHK(synMemCopyAsync(c->stream, src, n, (uint64_t)c->stage, DRAM_TO_HOST));
        CHK(synEventRecord(c->d2h_ev, c->stream));
        BLOCK_WAIT_EVENT(BK_D2H_CHUNK, c->d2h_ev, int64_t(n));
        memcpy(d, c->stage, n);
        d += n; src += n; bytes -= n;
    }
    return 0;
}
// Async copies between pinned host memory and device (the caller keeps pinned memory alive).
RG_API int rg_h2d_async(uint64_t dst, const void* pinned, uint64_t bytes) {
    CTX(c); CHK(synMemCopyAsync(c->stream, (uint64_t)pinned, bytes, dst, HOST_TO_DRAM)); return 0;
}
RG_API int rg_d2h_async(void* pinned, uint64_t src, uint64_t bytes) {
    CTX(c); CHK(synMemCopyAsync(c->stream, src, bytes, (uint64_t)pinned, DRAM_TO_HOST)); return 0;
}
RG_API int rg_d2d_async(uint64_t dst, uint64_t src, uint64_t bytes) {
    CTX(c); CHK(synMemCopyAsync(c->stream, src, bytes, dst, DRAM_TO_DRAM)); return 0;
}
// Batched device-to-device copies.
RG_API int rg_d2d_multi(const uint64_t* src, const uint64_t* size, const uint64_t* dst, uint64_t n) {
    if (!n) return 0;
    CTX(c);
    CHK(synMemCopyAsyncMultiple(c->stream, src, size, dst, DRAM_TO_DRAM, n));
    return 0;
}

RG_API int rg_memset32(uint64_t dst, uint32_t value, uint64_t count) {
    CTX(c); CHK(synMemsetD32Async(dst, value, count, c->stream)); return 0;
}

// ---------------------------------------------------------------- the stall capture
// Best-effort device state, read through the driver's user-space API at the deadline. libhlml.so
// exports the hlthunk_* entry points (this install has no libhlthunk.so), so they are resolved at
// run time: no new link dependency, and a missing symbol degrades to a line in the file instead of
// a boot failure. The CONTROL device is opened, not the compute one: the compute device is
// Synapse's, acquired exclusively, and opening it here would fail (or worse, disturb the
// acquisition that is already failing). Each read is recorded with its own outcome.
static std::string device_probe() {
    std::string out;
    // By soname first (this library's rpath points at HABANA_LIB), then by absolute path:
    // dlopen's search does not always include a calling object's RUNPATH.
    void* lib = dlopen("libhlml.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("/usr/lib/habanalabs/libhlml.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libhlml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        diag::addf(out, "  hlml: not loadable (%s); no device state read\n", dlerror());
        return out;
    }
    auto sym = [lib](const char* name) { return dlsym(lib, name); };
    using OpenByModule = int (*)(uint32_t);
    using StatusInfo = int (*)(int);
    using BusyEngines = int (*)(int, struct hlthunk_engines_idle_info*);
    using Utilization = int (*)(int, uint32_t, uint32_t*);
    using SyncManager = int (*)(int, int, struct hlthunk_sync_manager_info*);
    using CsCounters = int (*)(int, struct hl_info_cs_counters*);
    using ResetCount = int (*)(int, struct hlthunk_reset_count_info*);
    using Close = int (*)(int);
    auto open_by_module = OpenByModule(sym("hlthunk_open_control_by_module_id"));
    if (!open_by_module) {
        diag::addf(out, "  hlml: hlthunk_open_control_by_module_id not found\n");
        dlclose(lib);
        return out;
    }
    const int fd = open_by_module(g_module);
    if (fd < 0) {
        diag::addf(out,
                   "  control device: open by module %u failed (%d); no device state read\n",
                   g_module, fd);
        dlclose(lib);
        return out;
    }
    diag::addf(out, "  control device: module %u, fd %d\n", g_module, fd);
    if (auto status = StatusInfo(sym("hlthunk_get_device_status_info"))) {
        const int st = status(fd);
        diag::addf(out, "  device status: %d (%s)\n", st,
                   st == 0 ? "operational" : st < 0 ? "query failed" : "NOT operational");
    }
    if (auto busy = BusyEngines(sym("hlthunk_get_busy_engines_mask"))) {
        struct hlthunk_engines_idle_info info = {};
        if (busy(fd, &info) == 0) {
            // The host-readable form of the DFA's "Engines Status": which engines are still busy.
            diag::addf(out, "  is idle: %u   busy engines:", info.is_idle);
            for (uint64_t word : info.mask)
                if (word) diag::addf(out, " 0x%llx", (unsigned long long)word);
            diag::addf(out, "\n");
        } else {
            diag::addf(out, "  busy engines: query failed\n");
        }
    }
    if (auto util = Utilization(sym("hlthunk_get_device_utilization"))) {
        uint32_t rate = 0;
        if (util(fd, 100, &rate) == 0) diag::addf(out, "  utilization: %u%%\n", rate);
        else diag::addf(out, "  utilization: query failed\n");
    }
    if (auto sync = SyncManager(sym("hlthunk_get_sync_manager_info"))) {
        // Exhausted sync objects/monitors would make every wait hang with the device healthy.
        struct hlthunk_sync_manager_info info = {};
        if (sync(fd, 0, &info) == 0) {
            diag::addf(out, "  sync manager (dcore 0): first free sob %u, monitor %u, cq %u\n",
                       info.first_available_sync_object, info.first_available_monitor,
                       info.first_available_cq);
        } else {
            diag::addf(out, "  sync manager: query failed\n");
        }
    }
    if (auto cs = CsCounters(sym("hlthunk_get_cs_counters_info"))) {
        struct hl_info_cs_counters info = {};
        if (cs(fd, &info) == 0) {
            diag::addf(out,
                       "  cs counters: queue_full_drop %llu, parsing_drop %llu, out_of_mem_drop %llu, "
                       "device_in_reset_drop %llu, max_cs_in_flight_drop %llu, validation_drop %llu\n",
                       (unsigned long long)info.total_queue_full_drop_cnt,
                       (unsigned long long)info.total_parsing_drop_cnt,
                       (unsigned long long)info.total_out_of_mem_drop_cnt,
                       (unsigned long long)info.total_device_in_reset_drop_cnt,
                       (unsigned long long)info.total_max_cs_in_flight_drop_cnt,
                       (unsigned long long)info.total_validation_drop_cnt);
        } else {
            diag::addf(out, "  cs counters: query failed\n");
        }
    }
    if (auto reset = ResetCount(sym("hlthunk_get_reset_count_info"))) {
        struct hlthunk_reset_count_info info = {};
        if (reset(fd, &info) == 0) {
            // THE BASELINE AND THE DELTA, because the counters are cumulative since driver load: a `hard 1` that
            // was already 1 when this process opened the device is not this run's fault, and without the pair the
            // reader cannot tell (an earlier investigation attributed an inherited reset to a run).
            if (g_reset_baseline_known) {
                diag::addf(out,
                           "  resets: hard %u (baseline %u, delta %d), soft %u (baseline %u, delta %d)\n",
                           info.hard_reset_count, g_reset_baseline_hard,
                           int(info.hard_reset_count) - int(g_reset_baseline_hard),
                           info.soft_reset_count, g_reset_baseline_soft,
                           int(info.soft_reset_count) - int(g_reset_baseline_soft));
            } else {
                diag::addf(out, "  resets: hard %u, soft %u (baseline not read at open)\n",
                           info.hard_reset_count, info.soft_reset_count);
            }
        }
    }
    if (auto close_fd = Close(sym("hlthunk_close"))) close_fd(fd);
    dlclose(lib);
    return out;
}

// The probe's text, for a hardware-free check of the degrade path (no device: it must say so, not
// crash). Returns the bytes written, or -1 on a bad buffer.
RG_API int rg_diag_probe(char* buf, size_t n) {
    if (!buf || n == 0) return -1;
    const std::string text = device_probe();
    const size_t copy = text.size() < n - 1 ? text.size() : n - 1;
    memcpy(buf, text.data(), copy);
    buf[copy] = 0;
    return int(copy);
}

// The DFA. There is NO manual DFA trigger in the driver's user-space API (no HL_DEBUG_OP for it,
// no module parameter, and debugfs is not mounted), and the only DFA this install produces is
// Synapse/SCAL's own: it is written when the NO-PROGRESS TDR fires, and that TDR is 600 s.
//
// The number matters, and it is measured, not inferred. notes/long-context/dfa-analysis.md (two
// stalls on 2026-12-06) gives stall -> TDR as 13:00:56.23 -> 13:10:57.43 (601.2 s) and
// 16:26:14.11 -> 16:36:14.95 (600.8 s); the DFA's own queue lines say
// `engines timeout: 30000000 us  no-progress-timeout: 600000000 us` and "since armed"
// 601,269,824 us; and the dfa_logs.N.zip mtimes are the TDR's minute (13:11, 16:36), i.e. the
// archive is written BY the TDR. The 30 s figure is the per-ENGINE timeout
// ("timeout 30000000" on each queue), NOT the trigger -- reading it as the trigger is what made an
// earlier version of this window 90 s, which would have exited 510 s before the dump existed and
// repeated the failure it was built to prevent.
//
// The dump is collected INSIDE the process, and the TDR then kills the process, so a rank that
// exits first destroys it -- which is what happened at 23:47: our 60 s deadline failed the
// request, the actor exited, the container restarted, and no dump was written. So after the capture
// is on disk the rank blocks in `synEventSynchronize` (where it waits the full 600 s in the
// measured events) and stays alive until the TDR lands or the cap. The cap is enforced from a
// watchdog thread, because a Synapse call that never returns must not hold the process past it.
//
// The price is stated plainly: publication (which is what exits the process in this architecture)
// is delayed by up to the cap. That is the cost of the dump, and we pay it.
//   RESIN_DFA_WAIT_S: the cap in seconds, default 720 (wait.h DFA_CAP_DEFAULT_NS; was 660 = the 600 s
//   no-progress TDR plus a minute, until a 340 MB dump took ~100 s past the TDR and left that and
//   nothing more). 0 skips the window (no dump); a value below 600 cannot see a TDR at all.
static int64_t dfa_cap_ns() {
    static int64_t ns = wait::dfa_cap_ns_from_env(getenv("RESIN_DFA_WAIT_S"));
    return ns;
}

// The capture file the DFA window appends its outcome to (thread-local: one wait at a time).
static thread_local char t_diag_path[512] = {0};

// `cap_ns` <= 0 skips the window. The caller names the variable it read, in the skip line.
// TELL THE GROUP BEFORE OPENING THE WINDOW. The window keeps this rank alive for up to 720 s, and the launcher only
// learns of a failure when a worker EXITS -- so before this, a rank that hit its deadline sat in the window while its
// peers stayed blocked in the transport's receive, the launcher never reached its reaper, and the TDR killed all four
// ranks with the survivors having written nothing. Two wedges cost three ranks' evidence that way.
//
// The marker is one open/write/close, best effort, NEVER fatal -- the same discipline as the capture, which already
// proves the pattern works. `RESIN_FAIL_MARKER` has NO DEFAULT: unset means this writes nothing, so a binary that
// predates the change, or a launcher that did not set it, behaves exactly as before.
//
// It carries rank, pid, THE RUN TOKEN and the diag path. THE TOKEN IS EVIDENCE, NOT A GUARD: the launcher keys on the
// marker's PATH, which is unique per spawn, and `RESIN_RUN_TOKEN` is process-global (it is the step channel's token),
// so a marker stamped with an earlier spawn's token is still this run's. Comparing it rejected markers that were
// genuinely ours -- a false negative that could only hide a failure -- so the launcher reports a difference and acts
// on the marker anyway. (This comment is the only change here; the write is unchanged.)
static void write_fail_marker(const char* reason) {
    const char* path = getenv("RESIN_FAIL_MARKER");
    if (!path || !*path) return;
    const char* token = getenv("RESIN_RUN_TOKEN");
    const int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return;
    char text[1024];
    const int n = snprintf(text, sizeof(text),
                           "rank=%d\npid=%d\ntoken=%s\ndiag=%s\nreason=%s\n", g_rank, int(getpid()),
                           (token && *token) ? token : "?", t_diag_path[0] ? t_diag_path : "?",
                           (reason && *reason) ? reason : "?");
    if (n > 0) {
        const size_t bytes = size_t(n) < sizeof(text) ? size_t(n) : sizeof(text) - 1;
        size_t at = 0;
        while (at < bytes) {
            const ssize_t wrote = write(fd, text + at, bytes - at);
            if (wrote <= 0) break;
            at += size_t(wrote);
        }
        fsync(fd);
    }
    close(fd);
}

static void dfa_window(int slot, synEventHandle ev, int64_t cap_ns, const char* variable) {
    if (cap_ns <= 0) {
        diag::append(t_diag_path, "dfa window: skipped (");
        diag::append(t_diag_path, variable);
        diag::append(t_diag_path, " <= 0)\n");
        return;
    }
    // The watchdog: `_exit` rather than a hang, because the container's restart policy is what
    // recovers a wedged rank and an 11-minute stall is worse than a restart.
    std::thread([cap_ns] {
        struct timespec ts = {time_t(cap_ns / 1000000000), long(cap_ns % 1000000000)};
        while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
        }
        _exit(70);
    }).detach();
    const int64_t started = rg_now_ns();
    // The blocking wait Synapse's watchdog runs in. It returns when the TDR fires (an error: the
    // device is failed and the DFA has been written) or if the event somehow completes.
    synStatus s = synEventSynchronize(ev);
    char line[512];
    snprintf(line, sizeof(line),
             "dfa window: blocked %.1f s in synEventSynchronize; it returned status %d (%s); Synapse's "
             "DFA (dfa_log.txt etc. under HABANA_LOGS) is written on its TDR, before this returned\n",
             double(rg_now_ns() - started) / 1e9, int(s),
             s == synSuccess ? "the event completed" : "device failed: the DFA path");
    diag::append(t_diag_path, line);
}

// The driver's per-card reset counters. Read at device open (the baseline) and again at a deadline (the current
// value); `hlthunk_get_reset_count_info` is cumulative since driver load, so only the pair means anything.
static bool reset_counts(unsigned* hard, unsigned* soft) {
    void* lib = dlopen("libhlml.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("/usr/lib/habanalabs/libhlml.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libhlml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
    using OpenByModule = int (*)(uint32_t);
    using ResetCountFn = int (*)(int, struct hlthunk_reset_count_info*);
    using CloseFn = int (*)(int);
    auto open_by_module = OpenByModule(dlsym(lib, "hlthunk_open_control_by_module_id"));
    auto reset = ResetCountFn(dlsym(lib, "hlthunk_get_reset_count_info"));
    auto close_fd = CloseFn(dlsym(lib, "hlthunk_close"));
    bool ok = false;
    if (open_by_module && reset && close_fd) {
        const int fd = open_by_module(g_module);
        if (fd >= 0) {
            struct hlthunk_reset_count_info info = {};
            if (reset(fd, &info) == 0) {
                *hard = info.hard_reset_count;
                *soft = info.soft_reset_count;
                ok = true;
            }
            close_fd(fd);
        }
    }
    dlclose(lib);
    return ok;
}

// ---------------------------------------------------------------- events
// A small pool of reusable stream events (g_ev), for completions that wait on one step only. A slot records
// the work issued so far on the current context.
RG_API int rg_event_record(int slot) {
    if (slot < 0 || slot >= kEvents) { snprintf(g_err, sizeof(g_err), "event: bad slot %d", slot); return -1; }
    CTX(c);
    if (!g_ev[slot]) CHK(synEventCreate(&g_ev[slot], g_dev, g_ev_timed[slot] ? EVENT_COLLECT_TIME : 0));
    CHK(synEventRecord(g_ev[slot], c->stream));
    g_ev_context[slot] = t_context;
    return 0;
}
// The context the capture needs, from what this wait already holds.
//
// `on_demand` is `rg_diag_capture`'s path: the recipe and the program run live in THREAD-LOCALS that
// `rg_wait_context` sets around a step, so they describe whichever thread is asking. The deadline's caller IS that
// thread, so they are right there; the on-demand caller is the failure path, which may be any thread, and the
// thread-local it finds is stale or empty (a live 2026-12-13 capture said `program run: 162` while its own ring's
// newest entry was `programs=163`). So the on-demand capture reports them as UNKNOWN rather than passing off an
// unrelated thread's value: `-1` and `?` are true, and a plausible number that belongs to another step is not.
// (Reading the newest ring entry instead would answer a different question -- the last step that COMPLETED -- so
// it is not substituted either.)
static diag::Context diag_context(int slot, int64_t deadline_ns, int status, bool on_demand) {
    diag::Context ctx;
    ctx.rank = g_rank;
    ctx.module = g_module;
    ctx.pid = int(getpid());
    ctx.slot = slot;
    ctx.recipe = on_demand ? nullptr : t_wait_recipe;
    ctx.programs = on_demand ? -1 : t_wait_step;
    ctx.deadline_s = deadline_ns / 1000000000;
    ctx.timeouts = g_wait_timeouts.count;
    ctx.collectives = int64_t(g_ccl_count.load(std::memory_order_relaxed));
    // The kind of the last step this rank RECORDED (see `rg_step_ring_push`): a step that completed, which is the
    // datum that used to be `?` on every capture. On a deadline during the following step it is that step's kind
    // for any repeated shape, and -1 before the first step completes -- `?` is still a possible answer, and is
    // printed as one rather than guessed.
    ctx.kind = g_last_step_kind.load(std::memory_order_relaxed);
    // Where the host was, in the same two pieces the step wait's message prints: the section it was in when it
    // issued the last collective, and that collective's kind. Both are relaxed atomic loads of pointers that are
    // STABLE AND NEVER DANGLING -- a string literal for the kind, and one of `ccl_site::Ring`'s 128 slots for the
    // site (see `ccl_site.h`: the site is recorded per collective, because the section named most recently is
    // where the host went NEXT).
    // The site's BYTES are not atomic: a slot is rewritten in place when the ring wraps, so a reader on another
    // thread (the on-demand path) can see one collective's prefix beside the next one's suffix. That is bounded
    // and harmless -- the slot is NUL-terminated within its 64 bytes before and after every write, so the read
    // cannot run off it -- but it is not "a torn read is impossible", and the string may be half-written as well
    // as up to SIZE collectives stale. A double buffer is not worth it in a diagnostic path; the string is used
    // to say WHERE, and either the old or the new answer says where.
    ctx.ccl_site = rg_ccl_last_site();
    ctx.ccl_kind = rg_ccl_last_kind();
    ctx.now_ns = rg_now_ns();
    ctx.query_status = status;
    return ctx;
}

// PUBLISH THE MESSAGE NOW, NOT WHEN THE PROCESS NEXT READS `g_err`. `g_err` is read by the host after this call
// returns, and this call does not return until the DFA window closes -- 720 s against SCAL's 600 s no-progress
// TDR. A message left in `g_err` is therefore a message the TDR destroys, which is exactly what the 2026-12-13
// wedge did: the deadline fired at 60 s and wrote three ranks' captures, then `dfa_window` opened, then the TDR
// killed the process -- and the error line, the one artifact that names where the host was, never printed.
// stderr is used unbuffered because a bench worker leaves through `os._exit`, which skips `atexit` and any
// buffered dump (the same reason the skew log is a file written as it goes), and the same line is appended to the
// capture so the file is self-describing too.
static void publish_now(const char* message) {
    if (!message || !*message) return;
    fputs(message, stderr);
    fputc('\n', stderr);
    fflush(stderr);
    if (t_diag_path[0]) {
        const std::string line = std::string("\n") + message + "\n";
        diag::append(t_diag_path, line.c_str());
    }
}

// Capture, write, PUBLISH, then the DFA window -- in that order, and the order is the fix. The window is last
// because it deliberately outlasts the thing that kills the process (720 s against the TDR's 600 s): opened
// first, it eats the message. `head` builds the message and publishes it through `publish_now`; `window` is the
// block that keeps the rank alive for the dump.
template <class Head>
static int capture_then_fail(int slot, synEventHandle ev, int64_t deadline_ns, int status, int64_t cap_ns,
                             const char* variable, Head head) {
    // THE PROBE IS NOT READ HERE. `device_probe` dlopens `libhlml.so` and issues `hlthunk` ioctls on a device
    // that has just wedged, so it is the one part of a capture that can block -- and if it blocks, a probe read
    // here would lose the whole file when the launcher's grace expires. `on_deadline` writes and fsyncs the
    // context first and only then calls this.
    // THE ARRIVAL RING, HERE TOO, AND HERE ESPECIALLY. This is the path that actually fires: a wedge on 2026-12-14
    // wrote exactly one capture, from the rank whose device stopped, and it said `arrivals: (no ring recorded by
    // this caller)` -- because only the block captures set the field. The ring is the per-collective record that
    // makes "which rank was at which collective" a measurement, and it is already in memory at this point.
    const std::string arrivals = arrivals_text();
    diag::Context ctx = diag_context(slot, deadline_ns, status, false);
    ctx.arrivals = arrivals.c_str();
    diag::on_deadline(
        ctx, g_step_ring, [] { return device_probe(); },
        [&](const char* path, const char* error) {
            if (path && *path) {
                snprintf(t_diag_path, sizeof(t_diag_path), "%s", path);
            } else {
                t_diag_path[0] = 0;
            }
            head(path, error);
        },
        // The DFA window. It opens only after the message is out: the rank has to stay alive for Synapse's TDR
        // to write the dump, and the dump is why the window exists -- but the message is why anyone will know to
        // look for it.
        //
        // AND THE GROUP IS TOLD FIRST. The window is the thing that keeps this rank from exiting, and an exiting
        // worker is the only way the launcher used to learn of a failure -- so a rank in its window left its peers
        // to be killed by the TDR with nothing written. The marker closes that: written before the window opens, so
        // the survivors' captures land while this rank is still alive and the DFA still arrives.
        [&] {
            if (status == int(synBusy)) {
                write_fail_marker(variable);
                dfa_window(slot, ev, cap_ns, variable);
            }
        });
    return -1;
}

// THE ON-DEMAND CAPTURE: this rank's diag, written NOW, for a failure this rank did not itself wait on a deadline
// for. A stalled collective is a property of the GROUP, but only the rank whose WAIT expires writes a file, and the
// ranks that were merely ahead are killed by the launcher before their own deadlines fire -- so a four-rank stall
// produced one file, from the one rank that timed out, and the error's own advice ("compare the ranks' collective
// counts") could not be followed. The launcher calls this on every rank's failure path: no collective, no lock, no
// blocking, one file per rank and pid (`diag::on_deadline`'s name already carries both).
//
// It is the same body the deadline writes, with the reason as its first line, and the same order -- capture the
// context, WRITE and fsync it, then probe the device and append -- because a file that is not durable is not
// evidence, and a probe that blocks must not be able to take the context with it.
//
// WHAT IS DELIBERATELY ABSENT: a follower has no bounded wait of its own. Its step event belongs to the driver's
// step, the thing it is actually blocked in is the transport's receive, and a deadline there has no sensible
// failure action -- it cannot fail a step it has not been given. So the follower's capture is this on-demand one,
// written when the launcher's failure path reaches it, and it takes NO window (see `diag::on_deadline`'s
// four-argument form): four captures do not always exist, and the two that carry the real cause may be the
// on-demand ones. That is not a gap to close with a deadline on a receive; it is the reason this path exists.
RG_API int rg_diag_capture(const char* reason) {
    diag::Context ctx = diag_context(-1, 0, -1, true);
    ctx.reason = (reason && *reason) ? reason : "resin diag: step failure (captured on the failure path)";
    // ITS OWN FILENAME. The deadline capture and this one share (stamp, rank, pid, program run) and `write_file`
    // truncates, so without the tag this writer DESTROYS the deadline's capture -- including `query_status`, the one
    // field that separates "the collective never completed" from "an earlier op wedged the stream".
    ctx.tag = "capture";
    // THE ARRIVAL RING GOES IN THIS CAPTURE TOO. A follower's ring is the only per-collective record it has -- it
    // is not in a bounded wait of its own, so this on-demand path is the one that will carry it.
    const std::string arrivals = arrivals_text();
    ctx.arrivals = arrivals.c_str();
    bool written = false;
    // THE SAME TWO STAGES, and this is the path the SIGNAL capture runs -- the three ranks that are not in a step
    // wait, whose captures we have never had. The context is written and fsynced before the probe is called, so a
    // blocking ioctl on the wedged device cannot take it.
    std::string path = diag::on_deadline(ctx, g_step_ring, [] { return device_probe(); },
                                        [&](const char* p, const char*) { written = p && *p; });
    (void)path;
    return written ? 0 : -1;
}

// ---------------------------------------------------------------- the block deadline (definitions)
// The kinds, the policy and the deadline are declared at the top of this file; this is the body.

// The arrival ring rendered for the capture. It is in memory already; its only writer until now was
// `rg_ccl_dump_arrivals`, which prints to stderr -- which a worker process never reaches, so three of four ranks'
// rings were never seen. This is the per-collective record that turns "which rank was at which collective" from an
// inference into a measurement.
static std::string arrivals_text() {
    const uint64_t head = g_arrival_head.load(std::memory_order_relaxed);
    const int n = head < uint64_t(kArrivals) ? int(head) : kArrivals;
    std::string out;
    out.reserve(size_t(n) * 48 + 160);
    char line[160];
    snprintf(line, sizeof(line),
             "arrivals: %llu collectives issued in all; the last %d are below (ordinal, monotonic ns)\n",
             (unsigned long long)head, n);
    out += line;
    for (int k = n; k > 0; --k) {
        const uint64_t at = head - uint64_t(k);
        snprintf(line, sizeof(line), "  #%llu at %llu\n",
                 (unsigned long long)g_arrival_ord[at % kArrivals].load(std::memory_order_relaxed),
                 (unsigned long long)g_arrival_ns[at % kArrivals].load(std::memory_order_relaxed));
        out += line;
    }
    return out;
}

// Capture, publish, tell the group, exit. Never returns. `bytes` is the size of the operation when the call site
// knows it (a copy always does), and 0 when it does not (a stream drain waits for whatever happens to be queued).
//
// THE EXIT IS NOT ITSELF BOUNDED, and the honest sentence is "5 s to the deadline, then capture, publish, probe,
// exit". The probe is an unbounded `dlopen` + `hlthunk` ioctl on a device that has just stopped, and that is a
// deliberate trade: `on_deadline` puts the context on disk BEFORE the probe, so a probe that hangs loses the device
// block and nothing else. Anyone reading "exits in 5 s" as a wall-clock guarantee should read it as a bound on the
// WAIT, not on the teardown.
[[noreturn]] static void block_expire(BlockKind kind, int64_t bytes, const char* file, int line, int status) {
    const int64_t deadline_ns = block_deadline_ns();
    // Both strings live for the whole call, and the call never returns, so the pointers cannot dangle.
    static thread_local char t_reason[256];
    static thread_local char t_note[640];
    snprintf(t_reason, sizeof(t_reason), "resin diag: block wait deadline (%s)", kBlockWhat[kind]);
    snprintf(t_note, sizeof(t_note),
             "\nnote: NO DFA window was taken for this wait. This rank captured, published and exited "
             "immediately, so Synapse's no-progress TDR never runs and no DFA dump exists for this stall. The wait "
             "that fired was %s at %s:%d, bounded by RESIN_BLOCK_WAIT_S (default 5 s).\n",
             kBlockWhat[kind], file, line);
    const std::string arrivals = arrivals_text();
    diag::Context ctx = diag_context(-1, deadline_ns, status, false);
    ctx.reason = t_reason;
    ctx.note = t_note;
    // ITS OWN TAG. The capture name is (stamp, rank, pid, program run) and `write_file` truncates, so without a
    // distinct tag a block capture can DESTROY the step wait's capture -- the one that carries `query_status`, the
    // field that separates "never completed" from "an earlier op wedged the stream". That collision has already
    // cost this project a boot's evidence once.
    ctx.tag = "block";
    ctx.arrivals = arrivals.c_str();
    diag::on_deadline(
        ctx, g_step_ring, [] { return device_probe(); },
        [&](const char* path, const char* error) {
            if (path && *path) snprintf(t_diag_path, sizeof(t_diag_path), "%s", path);
            else t_diag_path[0] = 0;
            wait::BlockReport r;
            r.what = kBlockWhat[kind];
            r.file = file;
            r.line = line;
            r.deadline_ns = deadline_ns;
            r.bytes = bytes;
            r.recipe = t_wait_recipe;
            r.run = t_wait_step;
            r.collectives = int64_t(g_ccl_count.load(std::memory_order_relaxed));
            r.site = rg_ccl_last_site();
            r.kind = rg_ccl_last_kind();
            char message[1024];
            wait::block_message(message, sizeof(message), r);
            publish_now(message);
            if (error && *error) {
                char failed[512];
                snprintf(failed, sizeof(failed), "block wait: the capture was NOT written (%s)", error);
                publish_now(failed);
            }
            write_fail_marker(kBlockWhat[kind]);
        },
        // The window slot is used for the EXIT: `on_deadline` runs this after the context is durable and the
        // device probe has been appended, so the file is complete before the process goes. No DFA window -- the
        // point of this policy is that a stuck rank reports in 5 s instead of dying silently in 600.
        [&] { _exit(70); });
    _exit(70);  // unreachable: the window above always runs
}

// Poll `ev` to the block deadline. Returns when the event completed; never returns when it expires.
//
// THE SUCCESS PATH COSTS ONE CLOCK READ AND ONE QUERY: no accumulation, no state, no second clock read. The deadline
// needs a start time and that is all this takes.
static void block_wait_event(BlockKind kind, synEventHandle ev, int64_t bytes, const char* file, int line) {
    if (!ev) return;
    const int64_t deadline = rg_now_ns() + block_deadline_ns();
    for (;;) {
        const synStatus s = synEventQuery(ev);
        switch (wait::poll(int(s), int(synBusy), rg_now_ns(), deadline)) {
            case wait::Verdict::Done:
                return;
            case wait::Verdict::Failed:
                // A query that fails outright is neither a completion nor a deadline: it is the device saying no.
                block_expire(kind, bytes, file, line, int(s));
            case wait::Verdict::Expired:
                block_expire(kind, bytes, file, line, int(synBusy));
            case wait::Verdict::Pending:
                break;
        }
        struct timespec ts = {0, wait::SLEEP_NS};
        nanosleep(&ts, nullptr);
    }
}

// A stream drain, done as "record this point on the stream and wait for it" rather than `synStreamSynchronize`:
// the event IS the drain, it is the same wait the step path already uses, and it is the quiet poller.
static void block_wait_stream(Context* c, BlockKind kind, int64_t bytes, const char* file, int line) {
    if (!c || !c->stream) return;
    if (!c->block_ev) {
        const synStatus created = synEventCreate(&c->block_ev, g_dev, 0);
        if (created != synSuccess) {
            fail(created, "synEventCreate (block wait)");
            block_expire(kind, bytes, file, line, int(created));
        }
    }
    const synStatus recorded = synEventRecord(c->block_ev, c->stream);
    if (recorded != synSuccess) {
        fail(recorded, "synEventRecord (block wait)");
        block_expire(kind, bytes, file, line, int(recorded));
    }
    block_wait_event(kind, c->block_ev, bytes, file, line);
}

// Poll the slot to the hard deadline. 0 done, -1 on an error (a failed query, or the deadline).
// On the deadline the error names the recipe and the step, and the consecutive-timeout counter
// advances; a completed wait resets it. Never an unbounded block.
static int event_wait_bounded(int slot) {
    const int64_t deadline_ns = g_event_wait_ns();
    const int64_t deadline = rg_now_ns() + deadline_ns;
    for (;;) {
        synStatus s = synEventQuery(g_ev[slot]);
        switch (wait::poll(int(s), int(synBusy), rg_now_ns(), deadline)) {
            case wait::Verdict::Done: g_wait_timeouts.done(); return 0;
            case wait::Verdict::Failed:
                // A query that fails outright is the same evidence problem as a deadline: capture
                // before the process goes.
                return capture_then_fail(slot, g_ev[slot], deadline_ns, int(s), dfa_cap_ns(), "RESIN_DFA_WAIT_S", [&](const char* path, const char* error) {
                    fail(s, "synEventQuery");
                    const size_t used = strnlen(g_err, sizeof(g_err));
                    snprintf(g_err + used, sizeof(g_err) - used, "\n  diag: %s",
                             (path && *path) ? path : (error ? error : "not written"));
                    publish_now(g_err);
                });
            case wait::Verdict::Expired:
                g_wait_timeouts.expired();
                return capture_then_fail(slot, g_ev[slot], deadline_ns, int(s), dfa_cap_ns(), "RESIN_DFA_WAIT_S", [&](const char* path, const char* error) {
                    // The collective count at the stall is the cross-rank discriminator (the ring's tail
                    // puts the last steps' counts on the line too, see `the step ring`); the site and the
                    // kind say WHERE this rank had got to -- "last collective layer 36: all_gather" is the
                    // line the gate's per-layer message used to carry, and the step wait is the only
                    // deadline left that can carry it.
                    wait::expire_message(g_err, sizeof(g_err), slot, deadline_ns, t_wait_recipe,
                                         t_wait_step,
                                         int64_t(g_ccl_count.load(std::memory_order_relaxed)),
                                         rg_ccl_last_site(), rg_ccl_last_kind());
                    size_t used = strnlen(g_err, sizeof(g_err));
                    snprintf(g_err + used, sizeof(g_err) - used, "\n  diag: %s",
                             (path && *path) ? path : (error ? error : "not written"));
                    used = strnlen(g_err, sizeof(g_err));
                    rg_step_ring_tail(g_err + used, sizeof(g_err) - used, step_ring::TAIL,
                                      "\n  step ring: ");
                    // OUT BEFORE THE WINDOW OPENS. The next thing this call does is block for up to 720 s in
                    // `dfa_window`, and the TDR kills the process at 600 s: a message still in `g_err` at that
                    // point is the message the 2026-12-13 wedge lost.
                    publish_now(g_err);
                });
            case wait::Verdict::Pending: break;
        }
        struct timespec ts = {0, wait::SLEEP_NS};
        nanosleep(&ts, nullptr);
    }
}

RG_API int rg_event_wait(int slot) {
    if (slot < 0 || slot >= kEvents || !g_ev[slot]) { snprintf(g_err, sizeof(g_err), "event: slot %d not recorded", slot); return -1; }
    return event_wait_bounded(slot);
}

// Wait for what slot `slot` recorded: poll it for up to `spin_ns`, then keep polling to the hard
// deadline (never an unbounded block). Returns 0, or -1 on an error.
RG_API int rg_event_spin(int slot, int64_t spin_ns) {
    if (slot < 0 || slot >= kEvents || !g_ev[slot]) { snprintf(g_err, sizeof(g_err), "event: slot %d not recorded", slot); return -1; }
    const int64_t spin_until = rg_now_ns() + spin_ns;
    for (;;) {
        synStatus s = synEventQuery(g_ev[slot]);
        if (s == synSuccess) { g_wait_timeouts.done(); return 0; }
        if (s != synBusy) { fail(s, "synEventQuery"); return -1; }
        if (rg_now_ns() >= spin_until) break;
    }
    return event_wait_bounded(slot);
}
// Name what the calling thread's event waits are for: the recipe (a step program's name) and the
// engine step id, both known to the host around a step. Only error messages read them.
RG_API int rg_wait_context(const char* recipe, int64_t step) {
    if (!recipe) t_wait_recipe[0] = 0;
    else { strncpy(t_wait_recipe, recipe, sizeof(t_wait_recipe) - 1); t_wait_recipe[sizeof(t_wait_recipe) - 1] = 0; }
    t_wait_step = step;
    return 0;
}
// The consecutive event waits that hit the deadline (0 after any completed wait).
RG_API int64_t rg_wait_timeouts() { return g_wait_timeouts.count; }
// 1 when complete, 0 when pending.
RG_API int rg_event_query(int slot) {
    if (slot < 0 || slot >= kEvents || !g_ev[slot]) { snprintf(g_err, sizeof(g_err), "event: slot %d not recorded", slot); return -1; }
    synStatus s = synEventQuery(g_ev[slot]);
    if (s == synSuccess) return 1;
    if (s == synBusy) return 0;
    fail(s, "synEventQuery");
    return -1;
}
// Event slot `slot` collects device time for rg_event_elapsed; before its first record.
RG_API int rg_event_timed(int slot) {
    if (slot < 0 || slot >= kEvents || g_ev[slot]) { snprintf(g_err, sizeof(g_err), "event: slot %d is in use", slot); return -1; }
    g_ev_timed[slot] = true;
    return 0;
}
// Device nanoseconds from what timed slot `start` recorded to what timed slot `end` recorded; -2 while either is
// pending or its time is gone, -1 on an error.
RG_API int64_t rg_event_elapsed(int start, int end) {
    for (int slot : {start, end})
        if (slot < 0 || slot >= kEvents || !g_ev[slot] || !g_ev_timed[slot]) {
            snprintf(g_err, sizeof(g_err), "event: slot %d is not a recorded timed slot", slot);
            return -1;
        }
    uint64_t ns = 0;
    synStatus s = synEventElapsedTime(&ns, g_ev[start], g_ev[end]);
    if (s == synBusy || s == synUnavailable) return -2;
    if (s != synSuccess) { fail(s, "synEventElapsedTime"); return -1; }
    // An end that reads earlier than its start has no usable time either.
    return ns > uint64_t(INT64_MAX) ? -2 : int64_t(ns);
}
// The current context's later work waits on the device (not on the host) for what event `slot` recorded. A slot
// that the current context recorded needs no wait.
RG_API int rg_event_stream_wait(int slot) {
    if (slot < 0 || slot >= kEvents || !g_ev[slot]) { snprintf(g_err, sizeof(g_err), "event: slot %d not recorded", slot); return -1; }
    CTX(c);
    if (g_ev_context[slot] == t_context) return 0;
    CHK(synStreamWaitEvent(c->stream, g_ev[slot], 0));
    return 0;
}

// ---------------------------------------------------------------- recipes
// Grow the workspace of context `c` to `size` bytes; the caller holds g_mu.
static int grow_workspace(Context* c, uint64_t size) {
    if (size <= c->ws_size) return 0;
    // Bounded, and it must stay bounded: this drain exists because a workspace cannot be freed while the device is
    // still reading it, so the wait is required for correctness -- but an unbounded one hangs the rank inside an
    // allocation, with no deadline and no diagnostic, which is the worst place to lose the evidence.
    BLOCK_WAIT_STREAM(c, BK_GROW_WS, 0);
    if (c->ws) { CHK(synDeviceFree(g_dev, c->ws, 0)); c->ws = c->ws_size = 0; }
    CHK(synDeviceMalloc(g_dev, size, 0, 0, &c->ws));
    c->ws_size = size;
    return 0;
}

// The current context's workspace grows to fit the recipe here, while the model loads, so that the cache sizing
// that follows sees the memory it takes.
int rg_register_recipe(synRecipeHandle h, const std::vector<std::string>& persistent) {
    CTX(c);
    auto* r = new Recipe();
    r->h = h;
    r->names = persistent;
    std::vector<const char*> nm;
    for (auto& n : r->names) nm.push_back(n.c_str());
    std::vector<uint64_t> ids(nm.size());
    synStatus s = synWorkspaceGetSize(&r->workspace_size, r->h);
    if (s != synSuccess) { delete r; fail(s, "synWorkspaceGetSize"); return -1; }
    if (!nm.empty()) s = synTensorRetrieveIds(r->h, nm.data(), ids.data(), nm.size());
    if (s != synSuccess) { delete r; fail(s, "synTensorRetrieveIds"); return -1; }
    for (size_t i = 0; i < nm.size(); i++) {
        synLaunchTensorInfoExt b;
        memset(&b, 0, sizeof(b));
        b.tensorName = r->names[i].c_str();
        b.tensorType = DATA_TENSOR;
        b.tensorId = ids[i];
        r->binds.push_back(b);
        r->index[r->names[i]] = int(i);
    }
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_recipe_count == kRecipes) { delete r; snprintf(g_err, sizeof(g_err), "recipes: all %d are in use", kRecipes); return -1; }
    if (grow_workspace(c, r->workspace_size)) { delete r; return -1; }
    g_recipes[g_recipe_count] = r;
    return g_recipe_count++;
}

RG_API uint64_t rg_recipe_workspace(int ri) { return g_recipes[ri]->workspace_size; }

// ---------------------------------------------------------------- launch log
// ``RESIN_LAUNCH_LOG=<dir>``: one record per launch, written straight into a memory-mapped file
// (``<dir>/launches.<pid>.bin``) so it needs no exit hook — a worker that leaves through ``os._exit`` would
// skip an ``atexit`` dump, and a crash would lose the whole run. Per launch this is a TSC read and one
// 16-byte store into the mapping: no sync, no device query, no allocation, no lock, no syscall, so a logged
// run keeps its overlap and its timing (unlike ``RESIN_STEP_PROF``, which syncs after every launch).
// ``RESIN_LAUNCH_LOG_CAPACITY`` sets the record count (default 1<<22, 64 MB); records past it are counted
// and dropped, never written out of bounds. The reader stops at the first record with a zero tick count.
struct LaunchEntry {
    uint64_t ticks;
    uint32_t ri;
    uint32_t pad;
};

struct LaunchHeader {
    char magic[8];  // "RGLAUNCH"
    uint32_t version;  // 2: `origin_ns` present (v1 had 40 bytes and no monotonic anchor)
    uint32_t entry;
    double ns_per_tick;
    uint64_t origin;     // launch_ticks() at start: log ns are (ticks - origin) * ns_per_tick
    uint64_t capacity;
    uint64_t origin_ns;  // CLOCK_MONOTONIC ns at `origin`, read beside it: the anchor that joins a
                         // CLOCK_MONOTONIC log (the CCLSKEW skew.<pid>.tsv collective log) to this one
};

static LaunchEntry* g_launch_base = nullptr;
static size_t g_launch_capacity = 0;
static std::atomic<size_t> g_launch_written{0};
static std::atomic<int> g_launch_state{0};  // 0: not tried, 1: off, 2: on
static char g_launch_dir[4096];

static inline uint64_t launch_ticks() {
#if defined(__x86_64__) || defined(__i386__)
    return __rdtsc();
#else
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
#endif
}

// The recipe index -> name sidecar the reader needs, beside the log. Written when the log starts and again on
// every later `rg_recipe_name` (a load-time event, so the cost does not matter), so the file is complete even
// if a recipe is named after the log began.
static void launch_log_names() {
    if (g_launch_state.load(std::memory_order_acquire) != 2) return;
    char path[4200];
    snprintf(path, sizeof(path), "%s/names.%d.tsv", g_launch_dir, int(getpid()));
    FILE* f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "# recipe\tname\n");
    for (int i = 0; i < g_recipe_count; i++) {
        if (g_recipes[i]) fprintf(f, "%d\t%s\n", i, g_recipes[i]->graph_name.c_str());
    }
    fclose(f);
}

// Start the log if the environment asks for it; idempotent. Called from Python once the model has loaded, so
// the one-off clock calibration is charged to loading rather than to a step, and lazily from `rg_launch` if
// it was not.
RG_API int rg_launch_log_start() {
    int state = g_launch_state.load(std::memory_order_acquire);
    if (state != 0) return state == 2 ? 0 : 1;
    const char* dir = getenv("RESIN_LAUNCH_LOG");
    if (!dir || !*dir) {
        g_launch_state.store(1, std::memory_order_release);
        return 1;
    }
    snprintf(g_launch_dir, sizeof(g_launch_dir), "%s", dir);
    const char* cap = getenv("RESIN_LAUNCH_LOG_CAPACITY");
    size_t want = (cap && *cap) ? size_t(strtoull(cap, nullptr, 10)) : (size_t(1) << 22);
    if (want < 1024) want = 1024;
    char path[4200];
    snprintf(path, sizeof(path), "%s/launches.%d.bin", g_launch_dir, int(getpid()));
    const size_t bytes = sizeof(LaunchHeader) + want * sizeof(LaunchEntry);
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "[launch-log] cannot create %s\n", path);
        g_launch_state.store(1, std::memory_order_release);
        return 1;
    }
    if (ftruncate(fd, off_t(bytes))) {
        fprintf(stderr, "[launch-log] cannot size %s\n", path);
        close(fd);
        g_launch_state.store(1, std::memory_order_release);
        return 1;
    }
    void* map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        fprintf(stderr, "[launch-log] cannot map %s\n", path);
        g_launch_state.store(1, std::memory_order_release);
        return 1;
    }
    // ticks -> ns from two clock samples around a short sleep; the log is relative, so only the slope matters
    timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    uint64_t t0 = launch_ticks();
    usleep(5000);
    clock_gettime(CLOCK_MONOTONIC, &b);
    uint64_t t1 = launch_ticks();
    const long long ns = (long long)(b.tv_sec - a.tv_sec) * 1000000000LL + (long long)(b.tv_nsec - a.tv_nsec);
    double per = 1.0;
    if (t1 > t0 && ns > 0) per = double(ns) / double(t1 - t0);
    LaunchHeader* h = static_cast<LaunchHeader*>(map);
    // The monotonic anchor is sampled beside the TSC origin (tens of ns apart), so a CLOCK_MONOTONIC log
    // (RESIN_CCLSKEW_DIR's skew.<pid>.tsv) converts to this log's ns as `skew_ns - origin_ns`.
    timespec o;
    uint64_t origin_ticks = launch_ticks();
    clock_gettime(CLOCK_MONOTONIC, &o);
    uint64_t origin_ns = uint64_t(o.tv_sec) * 1000000000ull + uint64_t(o.tv_nsec);
    memcpy(h->magic, "RGLAUNCH", 8);
    h->version = 2;
    h->entry = uint32_t(sizeof(LaunchEntry));
    h->ns_per_tick = per;
    h->origin = origin_ticks;
    h->capacity = want;
    h->origin_ns = origin_ns;
    g_launch_base = reinterpret_cast<LaunchEntry*>(h + 1);
    g_launch_capacity = want;
    g_launch_state.store(2, std::memory_order_release);
    launch_log_names();
    fprintf(stderr, "[launch-log] %s: %zu records, %.4f ns/tick\n", path, want, per);
    return 0;
}

// Append one launch. Off in production: a relaxed load of `g_launch_state` and a predictable branch. On: one
// relaxed fetch_add and one 16-byte store into the mapping.
static inline void launch_log_note(int ri) {
    int state = g_launch_state.load(std::memory_order_relaxed);
    if (state == 0) {
        rg_launch_log_start();
        state = g_launch_state.load(std::memory_order_relaxed);
    }
    if (state != 2) return;
    const size_t i = g_launch_written.fetch_add(1, std::memory_order_relaxed);
    if (i < g_launch_capacity) g_launch_base[i] = LaunchEntry{launch_ticks(), uint32_t(ri), 0};
}

// ---------------------------------------------------------------- recipe names
// Every recipe must have a name before it is launched: `rg_launch` aborts otherwise, so a timeline or a
// profile can never hold an anonymous launch. The name is the graph's (``RecipeCache.compile`` sets it as
// soon as the index exists, for a fresh compile and for one loaded from the disk cache alike).
RG_API int rg_recipe_name(int ri, const char* name) {
    if (ri < 0 || ri >= g_recipe_count || !g_recipes[ri]) {
        snprintf(g_err, sizeof(g_err), "name: recipe %d does not exist", ri);
        return -1;
    }
    if (!name || !*name) {
        snprintf(g_err, sizeof(g_err), "name: recipe %d given an empty name", ri);
        return -1;
    }
    g_recipes[ri]->graph_name = name;
    launch_log_names();
    return 0;
}


// Slot of a persistent tensor name in recipe `ri`, or -1.
RG_API int rg_slot(int ri, const char* name) {
    Recipe* r = g_recipes[ri];
    auto it = r->index.find(name);
    if (it == r->index.end()) { snprintf(g_err, sizeof(g_err), "bind: tensor %s not in recipe", name); return -1; }
    return it->second;
}
RG_API int rg_bind_slots(int ri, const int* slots, const uint64_t* addrs, int n) {
    auto& b = g_recipes[ri]->binds;
    for (int i = 0; i < n; i++) b[slots[i]].pTensorAddress = addrs[i];
    return 0;
}

RG_API int rg_launch(int ri) {
    CTX(c);
    Recipe* r = g_recipes[ri];
    if (r->graph_name.empty()) {
        // No launch may be anonymous: a timeline, a profile or a rate that names nothing cannot be acted on.
        fprintf(stderr,
                "FATAL: launching recipe %d, which has no name; rg_recipe_name was never called for it "
                "(RecipeCache.compile sets it for every recipe, compiled or loaded)\n",
                ri);
        fflush(stderr);
        abort();
    }
    for (auto& b : r->binds) if (!b.pTensorAddress) { snprintf(g_err, sizeof(g_err), "launch: %s unbound", b.tensorName); return -1; }
    if (r->workspace_size > c->ws_size) {
        // a recipe that loaded on another context
        std::lock_guard<std::mutex> lock(g_mu);
        if (grow_workspace(c, r->workspace_size)) return -1;
    }
    launch_log_note(ri);
    synStatus ls = synLaunchWithExternalEventsExt(c->stream, r->binds.data(), r->binds.size(), c->ws, r->h, nullptr, 0, 0);
    if (ls != synSuccess) {
        // Name every bound section and its alignment so a sections-validation failure (status=30) identifies
        // the culprit instead of a bare status code. Diagnostic only; does not change the launch.
        fprintf(stderr, "RG_LAUNCH_FAIL recipe=%d status=%d nbinds=%zu\n", ri, int(ls), r->binds.size());
        uint64_t attrs[2] = {0, 0};
        synRecipeAttribute qa[2] = {RECIPE_ATTRIBUTE_PERSISTENT_TENSORS_SIZE, RECIPE_ATTRIBUTE_DEVICE_MEMORY_SIZE};
        synRecipeGetAttribute(attrs, qa, 2, r->h);
        fprintf(stderr, "  persistent_tensors_size=%llu device_memory_size=%llu workspace=%llu\n",
                (unsigned long long)attrs[0], (unsigned long long)attrs[1], (unsigned long long)r->workspace_size);
        for (auto& b : r->binds) {
            fprintf(stderr, "  section %-22s addr=0x%012llx mod128=%3llu mod256=%3llu tsize=[%llu,%llu,%llu,%llu]\n",
                    b.tensorName, (unsigned long long)b.pTensorAddress,
                    (unsigned long long)(b.pTensorAddress % 128), (unsigned long long)(b.pTensorAddress % 256),
                    (unsigned long long)b.tensorSize[0], (unsigned long long)b.tensorSize[1],
                    (unsigned long long)b.tensorSize[2], (unsigned long long)b.tensorSize[3]);
        }
        // Per-tensor declared max dims + section id + offset: identifies a section whose declared size exceeds
        // its bound buffer, or a bad section grouping/offset (the cause of a sections-validation failure).
        {
            std::vector<synRetrievedLaunchTensorInfoExt> infos(r->binds.size());
            memset(infos.data(), 0, infos.size() * sizeof(infos[0]));
            for (size_t i = 0; i < r->binds.size(); i++) infos[i].tensorId = r->binds[i].tensorId;
            synStatus qs = synTensorRetrieveLaunchInfoByIdExt(r->h, (uint32_t)infos.size(), infos.data());
            fprintf(stderr, "  launchinfo_query_status=%d\n", int(qs));
            for (size_t i = 0; i < infos.size(); i++) {
                auto& ti = infos[i];
                fprintf(stderr, "  tensor %-22s dtype=%d dims=%u max=[%llu,%llu,%llu,%llu,%llu] sect=%u off=%llu addr=0x%012llx\n",
                        ti.tensorName, int(ti.tensorDataType), ti.tensorDims,
                        (unsigned long long)ti.tensorMaxSize[0], (unsigned long long)ti.tensorMaxSize[1],
                        (unsigned long long)ti.tensorMaxSize[2], (unsigned long long)ti.tensorMaxSize[3],
                        (unsigned long long)ti.tensorMaxSize[4],
                        ti.tensorSectionId, (unsigned long long)ti.tensorOffsetInSection,
                        (unsigned long long)r->binds[i].pTensorAddress);
            }
        }
        fflush(stderr);
        fail(ls, "synLaunchWithExternalEventsExt");
        return -1;
    }
    return 0;
}

// ---------------------------------------------------------------- profiling
RG_API int rg_prof_start() {
    uint32_t bytes = 0;
    synStatus s = synProfilerQueryRequiredMemory(g_dev, &bytes);
    if (s != synSuccess && s != synUnsupported) { fail(s, "synProfilerQueryRequiredMemory"); return -1; }
    if (bytes) {
        uint64_t buf = 0;
        CHK(synDeviceMalloc(g_dev, bytes, 0, 0, &buf));
        CHK(synProfilerSetUserBuffer(g_dev, (void*)buf));
    }
    CHK(synProfilerStart(synTraceAll, g_dev));
    return 0;
}
RG_API int rg_prof_stop(const char* tsv_path) {
    if (rg_sync_all()) return -1;
    CHK(synProfilerStop(synTraceAll, g_dev));
    size_t bytes = 0, entries = 0;
    CHK(synProfilerGetTrace(synTraceAll, g_dev, synTraceFormatTEF, nullptr, &bytes, &entries));
    std::vector<unsigned char> buf(bytes);
    CHK(synProfilerGetTrace(synTraceAll, g_dev, synTraceFormatTEF, buf.data(), &bytes, &entries));
    FILE* f = fopen(tsv_path, "w");
    if (!f) { snprintf(g_err, sizeof(g_err), "prof_stop: cannot write %s", tsv_path); return -1; }
    fprintf(f, "ph\tengine_type\tengine_index\tts\tdur\tname\tcategory\tmeta\n");
    auto* ev = reinterpret_cast<synTraceEvent*>(buf.data());
    for (size_t i = 0; i < entries; i++) {
        auto& e = ev[i];
        fprintf(f, "%c\t%u\t%u\t%.3Lf\t%.3Lf\t%s\t%s\t%s\n", e.type ? e.type : '?', e.engineType, e.engineIndex,
                e.timestamp, e.duration, e.name ? e.name : "", e.category ? e.category : "",
                (e.type == 'M' && e.arguments.name) ? e.arguments.name : "");
    }
    fclose(f);
    return int(entries);
}

RG_API int64_t rg_now_ns() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return int64_t(ts.tv_sec) * 1000000000ll + ts.tv_nsec;
}

// ---------------------------------------------------------------- collectives (HCCL)
// rg_ccl_init makes a communicator for the current context. Collectives issue on the current context with its
// communicator, or with the first communicator of the process (the default) when the context has none, so a
// process with one communicator uses it on every context. A second model of the process (a replica that spans
// cards) makes its own on its own context. Ranks exchange the unique id out of band.
static hcclComm_t g_comm = nullptr;  // the process default: the first communicator made

static hcclComm_t comm_of(Context* c) {
    hcclComm_t comm = c->comm ? c->comm : g_comm;
    if (!comm) snprintf(g_err, sizeof(g_err), "no HCCL communicator on context %d", t_context);
    return comm;
}

RG_API int rg_ccl_id_size() { return int(sizeof(hcclUniqueId)); }

RG_API int rg_ccl_unique_id(void* out) {
    hcclUniqueId id;
    hcclResult_t r = hcclGetUniqueId(&id);
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclGetUniqueId failed: %d", int(r)); return -1; }
    memcpy(out, &id, sizeof(id));
    return 0;
}

RG_API int rg_ccl_init(const void* id_bytes, int nranks, int rank) {
    CTX(c);
    if (c->comm) { snprintf(g_err, sizeof(g_err), "context %d has a communicator", t_context); return -1; }
    hcclUniqueId id;
    memcpy(&id, id_bytes, sizeof(id));
    hcclComm_t comm = nullptr;
    hcclResult_t r = hcclCommInitRank(&comm, nranks, id, rank);
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclCommInitRank failed: %d", int(r)); return -1; }
    c->comm = comm;
    if (!g_comm) g_comm = comm;
    return 0;
}

// The process's running count of collectives issued (all-reduce and all-gather alike), in issue
// order. Every rank of a tensor-parallel group issues the same collectives in the same order when
// they agree, so two ranks' counts at the same point compare directly: this is the hang
// discriminator -- at a stall, the same number on every rank is a device fault, a different number
// is rank divergence. One counter per process (one card per process), monotonic for the process.
RG_API int64_t rg_ccl_count() { return int64_t(g_ccl_count.load(std::memory_order_relaxed)); }

// ---------------------------------------------------------------- the step ring
// The last steps' collective counts, in memory instead of logged; the ordering and the reason
// are in step_ring.h. Read on demand only: the bounded wait's deadline (the tail in its error
// message) and the diagnostic accessor below.
// Record a finished step: the host's program-run count and the kind. The collective count is
// read here, in the same translation unit as the counter, so a step costs one FFI call and the
// two can never be read out of order by a caller.
RG_API int rg_step_ring_push(int64_t programs, int kind) {
    // The kind the capture prints. `rg_step_ring_push` is the one place a finished step's kind arrives, and the
    // RING ENTRY it writes holds that kind beside the count it belongs to (a seqlock record, step_ring.h).
    // THE CAPTURE DOES NOT READ THAT ENTRY: `diag_context` takes `g_last_step_kind` and `g_ccl_count` as two
    // independent relaxed loads, and they are two different steps' -- the kind is the last step that COMPLETED,
    // the count is the running one, i.e. the current step's partial count -- so a capture taken during a step whose
    // kind differs from the step before it pairs the two. Each load is adequate on its own (an independent single
    // word, no ordering needed, an int cannot tear); the PAIRING is what the capture does not have, and the line's
    // "program run" (this step's) beside a kind (the last one's) is that residual, stated where it is read.
    g_last_step_kind.store(kind, std::memory_order_relaxed);
    g_step_ring.push(programs, int64_t(g_ccl_count.load(std::memory_order_relaxed)), kind, rg_now_ns());
    return 0;
}
RG_API int64_t rg_step_ring_count() { return g_step_ring.count(); }
// Append the last `tail` steps to `buf`, each after `sep`. Returns the entries written, -1 on a
// bad argument. (Declared above the event code, which calls it on a deadline.)
RG_API int rg_step_ring_tail(char* buf, size_t n, int tail, const char* sep) {
    return g_step_ring.tail(buf, n, tail, sep);
}

// dtype: 0 = f32, 1 = bf16. In place when send == recv.
RG_API int rg_ccl_allreduce(uint64_t send, uint64_t recv, uint64_t count, int dtype) {
    CTX(c);
    hcclComm_t comm = comm_of(c);
    if (!comm) return -1;
    hcclResult_t r = hcclAllReduce((const void*)send, (void*)recv, count, dtype ? hcclBfloat16 : hcclFloat32,
                                   hcclSum, comm, c->stream);
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclAllReduce failed: %d", int(r)); return -1; }
    // The count (the cross-rank discriminator), the kind and the arrival, all beside the issue: a collective that
    // failed above was never issued and names nothing.
    g_ccl_count.fetch_add(1, std::memory_order_relaxed);
    g_last_ccl_kind.store("all_reduce", std::memory_order_relaxed);
    ccl_arrival();
    return 0;
}

RG_API int rg_ccl_allgather(uint64_t send, uint64_t recv, uint64_t count, int dtype) {
    CTX(c);
    hcclComm_t comm = comm_of(c);
    if (!comm) return -1;
    hcclResult_t r = hcclAllGather((const void*)send, (void*)recv, count, dtype ? hcclBfloat16 : hcclFloat32,
                                   comm, c->stream);
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclAllGather failed: %d", int(r)); return -1; }
    // The count (the cross-rank discriminator), the kind and the arrival, all beside the issue: a collective that
    // failed above was never issued and names nothing.
    g_ccl_count.fetch_add(1, std::memory_order_relaxed);
    g_last_ccl_kind.store("all_gather", std::memory_order_relaxed);
    ccl_arrival();
    return 0;
}

// 4 * count values in, count summed values out: rank r's count-value block of the sum lands in recv. The CP4
// prefill's single ownership exchange (the global routed MoE's output back to the sequence owners).
RG_API int rg_ccl_reduce_scatter(uint64_t send, uint64_t recv, uint64_t count, int dtype) {
    CTX(c);
    hcclComm_t comm = comm_of(c);
    if (!comm) return -1;
    hcclResult_t r = hcclReduceScatter((const void*)send, (void*)recv, count, dtype ? hcclBfloat16 : hcclFloat32,
                                       hcclSum, comm, c->stream);
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclReduceScatter failed: %d", int(r)); return -1; }
    // The count (the cross-rank discriminator), the kind and the arrival, all beside the issue: a collective that
    // failed above was never issued and names nothing.
    g_ccl_count.fetch_add(1, std::memory_order_relaxed);
    g_last_ccl_kind.store("reduce_scatter", std::memory_order_relaxed);
    ccl_arrival();
    return 0;
}

// rank `root`'s count values to every rank's recv. The CP4 prefill's ratio-2 compressor state.
RG_API int rg_ccl_broadcast(uint64_t send, uint64_t recv, uint64_t count, int dtype, int root) {
    CTX(c);
    hcclComm_t comm = comm_of(c);
    if (!comm) return -1;
    hcclResult_t r = hcclBroadcast((const void*)send, (void*)recv, count, dtype ? hcclBfloat16 : hcclFloat32,
                                   root, comm, c->stream);
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclBroadcast failed: %d", int(r)); return -1; }
    // The count (the cross-rank discriminator), the kind and the arrival, all beside the issue: a collective that
    // failed above was never issued and names nothing.
    g_ccl_count.fetch_add(1, std::memory_order_relaxed);
    g_last_ccl_kind.store("broadcast", std::memory_order_relaxed);
    ccl_arrival();
    return 0;
}

// Print the arrival ring to stderr, oldest first, as `CCLSKEW\t<ordinal>\t<ns>`: the four ranks' logs, compared
// index by index, give the per-collective skew. Diagnostics only.
RG_API void rg_ccl_dump_arrivals() {
    const uint64_t head = g_arrival_head.load(std::memory_order_relaxed);
    const uint64_t first = head > uint64_t(kArrivals) ? head - uint64_t(kArrivals) : 0;
    for (uint64_t at = first; at < head; at++) {
        fprintf(stderr, "CCLSKEW\t%llu\t%llu\n", (unsigned long long)g_arrival_ord[at % kArrivals].load(std::memory_order_relaxed),
                (unsigned long long)g_arrival_ns[at % kArrivals].load(std::memory_order_relaxed));
    }
    fflush(stderr);
}

// The last collective's kind, and THE SITE IT WAS ISSUED AT. Both are what the step wait's deadline line prints;
// neither is a claim about which op is stuck (see wait.h, "the collective gate, and why it is gone").
//
// `rg_ccl_last_site` MEANS "the section named when the last collective was issued" -- it used to return the
// section the host named most recently, which is a different place by the time a deadline reads it, because the
// sampler's io program names its own section after the step's collectives. That is the meaning the message always
// claimed ("last issued, the stall is at or before it"), so this makes the field true rather than changing what
// it promises. The current name is still kept for the next collective; it is not published.
RG_API const char* rg_ccl_last_kind() { return g_last_ccl_kind.load(std::memory_order_relaxed); }
RG_API const char* rg_ccl_last_site() { return g_ccl_site.last_site(); }
// Name the section the host is issuing: a COPY into a fixed buffer (the caller's `&str` does not outlive the call),
// truncated rather than refused -- a long section name must not fail a step over a diagnostic. It does NOT publish
// the site: the deadline line reads the site recorded at the last collective's arrival.
RG_API int rg_ccl_site(const char* name) {
    g_ccl_site.name(name);
    return 0;
}
RG_API uint64_t rg_ccl_wait_ns() { return g_ccl_wait_ns.load(std::memory_order_relaxed); }
RG_API uint64_t rg_ccl_wait_count() { return g_ccl_wait_count.load(std::memory_order_relaxed); }
RG_API uint64_t rg_ccl_kernel_ns() { return g_ccl_kernel_ns.load(std::memory_order_relaxed); }
RG_API uint64_t rg_ccl_ccl_ns() { return g_ccl_ccl_ns.load(std::memory_order_relaxed); }
RG_API uint64_t rg_ccl_polls() { return g_ccl_polls.load(std::memory_order_relaxed); }
RG_API uint64_t rg_ccl_sleeps() { return g_ccl_sleeps.load(std::memory_order_relaxed); }

// RING THE DOORBELL. HCL accumulates a collective's work items in a host-side stream and submits them when its
// counter reaches the configured threshold OR at the last iteration of a group; the TAIL of a burst can therefore sit
// unsubmitted until something else submits it, and the host then waits on an event that can never fire. That is the
// measured wedge: three boots, three different ranks, always the LAST collective issued in the run (`out: all_gather`,
// then `draft: all_gather`). A stream `record` does NOT help -- it is a stream marker, not a collective -- so this
// calls the driver's own flush. `hcclFlushSubmissionsAllStreams` is exported by libhcl but not declared in hccl.h, so
// it is resolved by its mangled name and SKIPPED silently when absent: a driver without it behaves exactly as before.
RG_API int rg_ccl_flush() {
    static void (*flush)() = []() -> void (*)() {
        auto resolve = [](void* handle) -> void (*)() {
            if (!handle) return nullptr;
            auto fn = reinterpret_cast<void (*)()>(dlsym(handle, "_Z30hcclFlushSubmissionsAllStreamsv"));
            if (!fn) fn = reinterpret_cast<void (*)()>(dlsym(handle, "hcclFlushSubmissionsAllStreams"));
            return fn;
        };
        if (auto fn = resolve(RTLD_DEFAULT)) return fn;
        void* lib = dlopen("libhcl.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) lib = dlopen("/usr/lib/habanalabs/libhcl.so", RTLD_NOW | RTLD_LOCAL);
        return resolve(lib);
    }();
    if (!flush) return 0;
    flush();
    // THE FLUSH IN THE SKEW LOG. The flush is the doorbell that submits HCL's batched collective work items;
    // it is not a collective and has no ordinal of its own, so its row carries the collective count so far (the
    // last collective's ordinal -- NOT unique in the file) and the kind "flush", and its timestamp is when the
    // call returned. One row a program run that issued a collective. The clock is read only when the skew log is
    // open, so unset RESIN_CCLSKEW_DIR costs one cached int test and no clock read.
    if (skew_open()) {
        skew_note(uint64_t(g_ccl_count.load(std::memory_order_relaxed)), uint64_t(rg_now_ns()), "flush");
    }
    return 0;
}

// A REAL COLLECTIVE AFTER THE TAIL. The flush alone did not stop the wedge (514a6bb: still `draft: all_gather`, run
// 1197), so the remaining half of the mechanism is POSITION: if HCL submits a burst's accumulated work items only when
// the NEXT collective arrives, then the tail is never submitted while the host waits on it. A one-element f32
// all-reduce on a per-context scratch buffer is a genuine collective -- every rank issues it in the same order, at the
// same point in the program -- so the op that used to be last is now second to last and the scratch reduction itself
// is what waits for the doorbell. Cost ~168 us a run; the value it computes is unused.
RG_API int rg_ccl_tail() {
    CTX(c);
    hcclComm_t comm = comm_of(c);
    if (!comm) return -1;
    if (!c->tail_buf) {
        // 4 bytes, aligned like every other allocation (see rg_malloc): a reduction over one f32.
        uint64_t raw = 0;
        CHK(synDeviceMalloc(g_dev, 4 + 256, 0, 0, &raw));
        c->tail_buf = (raw + 255) & ~uint64_t(255);
    }
    hcclResult_t r = hcclAllReduce((const void*)c->tail_buf, (void*)c->tail_buf, 1, hcclFloat32, hcclSum, comm,
                                   c->stream);
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclAllReduce (tail) failed: %d", int(r)); return -1; }
    // A REAL COLLECTIVE: it counts, and its kind is named, so the cross-rank `collectives issued` discriminator still
    // compares like with like (it adds exactly one to every rank) and a deadline line can say `tail`.
    g_ccl_count.fetch_add(1, std::memory_order_relaxed);
    g_last_ccl_kind.store("tail_all_reduce", std::memory_order_relaxed);
    ccl_arrival();
    return 0;
}

// Destroy every communicator of the process.
// A P2P exchange's two shapes, for the all-reduce latency probe (`bench/hccl_allreduce_latency.py`): a
// 4-rank all-to-all and a grouped send/recv ring. Both are HCCL calls on the context's stream like the
// collectives above; they exist to measure whether an exchange is cheaper than `hcclAllReduce` at the decode
// step's 20 KB partial (measured: all-reduce is a 25 us fixed-cost barrier at 5-80 KB).
RG_API int rg_ccl_alltoall(uint64_t send, uint64_t recv, uint64_t count, int dtype) {
    CTX(c);
    hcclComm_t comm = comm_of(c);
    if (!comm) return -1;
    hcclResult_t r = hcclAlltoAll((const void*)send, (void*)recv, count, dtype ? hcclBfloat16 : hcclFloat32,
                                  comm, c->stream);
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclAlltoAll failed: %d", int(r)); return -1; }
    g_ccl_count.fetch_add(1, std::memory_order_relaxed);
    g_last_ccl_kind.store("all_to_all", std::memory_order_relaxed);
    ccl_arrival();
    return 0;
}

RG_API int rg_ccl_send(uint64_t send, uint64_t count, int dtype, int peer) {
    CTX(c);
    hcclComm_t comm = comm_of(c);
    if (!comm) return -1;
    hcclResult_t r = hcclSend((const void*)send, count, dtype ? hcclBfloat16 : hcclFloat32, peer, comm, c->stream);
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclSend failed: %d", int(r)); return -1; }
    return 0;
}

RG_API int rg_ccl_recv(uint64_t recv, uint64_t count, int dtype, int peer) {
    CTX(c);
    hcclComm_t comm = comm_of(c);
    if (!comm) return -1;
    hcclResult_t r = hcclRecv((void*)recv, count, dtype ? hcclBfloat16 : hcclFloat32, peer, comm, c->stream);
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclRecv failed: %d", int(r)); return -1; }
    return 0;
}

RG_API int rg_ccl_group_start() {
    hcclResult_t r = hcclGroupStart();
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclGroupStart failed: %d", int(r)); return -1; }
    return 0;
}

RG_API int rg_ccl_group_end() {
    hcclResult_t r = hcclGroupEnd();
    if (r != hcclSuccess) { snprintf(g_err, sizeof(g_err), "hcclGroupEnd failed: %d", int(r)); return -1; }
    return 0;
}

RG_API int rg_ccl_destroy() {
    for (auto& slot : g_contexts)
        if (Context* c = slot.load(); c && c->comm) { hcclCommDestroy(c->comm); c->comm = nullptr; }
    g_comm = nullptr;
    return 0;
}
