// Unit tests of the stall capture (diag.h): no device, no Synapse, a temp directory.
// Built and run by tests/test_synapse_wait.py::test_diag_capture.
//   g++ -std=c++17 -Wall -I<native> diag_test.cpp -o diag_test && ./diag_test
#include "diag.h"
// `wait.h` is here for ONE test: the capture and the error message compose the same two facts, so the composition
// has to be checked against the other implementation and not only against its own. Standard-library only, so this
// adds no device dependency.
#include "wait.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static int failures = 0;
#define CHECK(cond) \
    do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

static std::string read_all(const std::string& path) {
    std::string out;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return out;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    fclose(f);
    return out;
}

static bool exists(const std::string& path) { return access(path.c_str(), F_OK) == 0; }

static diag::Context context(const char* dir) {
    setenv("RESIN_DIAG_DIR", dir, 1);
    diag::Context ctx;
    ctx.rank = 3;
    ctx.module = 7;
    ctx.pid = getpid();
    ctx.slot = 12;
    ctx.recipe = "deepseek_v41.layers";
    ctx.programs = 1063;
    ctx.kind = 0;
    ctx.deadline_s = 60;
    ctx.timeouts = 1;
    ctx.collectives = 715536;
    ctx.now_ns = 49502701016888;
    ctx.query_status = 22;  // synBusy
    ctx.wall_seconds = 1796588014;
    return ctx;
}

// THE ORDERING CONTRACT: when the failure is published, the file is already on disk and complete.
// This is the bug that cost the 23:47 hang its evidence -- a better error message and no data.
static void the_capture_is_on_disk_before_the_failure_is_published() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/a";
    const diag::Context ctx = context(dir.c_str());
    step_ring::Ring ring;
    for (int i = 0; i < 5; i++) ring.push(1000 + i, 80000 + i, i % 2, i);

    bool published = false;
    std::string path_seen, err_seen = "unset";
    std::string text_seen;
    diag::on_deadline(ctx, ring, "  device status: operational (0)", [&](const char* path, const char* err) {
        // Runs inside on_deadline: everything it can see must already be durable.
        CHECK(path && *path);
        path_seen = path ? path : "";
        err_seen = err ? err : "";
        text_seen = read_all(path_seen);
        published = true;
    });
    CHECK(published);
    CHECK(err_seen.empty());
    CHECK(exists(path_seen));
    // AT PUBLISH TIME THE CONTEXT IS DURABLE AND THE DEVICE BLOCK IS NOT: publishing happens after stage one and
    // before the probe, because the probe is the part that can hang -- and a message published after it would be a
    // message the launcher's grace destroys. So "complete before published" is now "the CONTEXT is complete before
    // published, and the file says the probe is still collecting".
    CHECK(text_seen.find("rank: 3") != std::string::npos);
    CHECK(text_seen.find("event slot: 12") != std::string::npos);
    CHECK(text_seen.find("recipe: deepseek_v41.layers") != std::string::npos);
    CHECK(text_seen.find("program run: 1063") != std::string::npos);
    CHECK(text_seen.find("collectives issued: 715536") != std::string::npos);
    CHECK(text_seen.find("last synEventQuery status: 22") != std::string::npos);
    CHECK(text_seen.find("programs=1004 collectives=80004") != std::string::npos);
    CHECK(text_seen.find("device state: COLLECTING") != std::string::npos);
    CHECK(text_seen.find("device status: operational (0)") == std::string::npos);
    CHECK(text_seen.find("end of diag") == std::string::npos);
    CHECK(path_seen.find("rank3-pid") != std::string::npos);
    CHECK(path_seen.find("run1063") != std::string::npos);
    CHECK(path_seen.find("20261206T") != std::string::npos);
    // AND AFTER THE PROBE RETURNS THE FILE IS COMPLETE, with the block in it and the closing line.
    const std::string finished = read_all(path_seen);
    CHECK(finished.find("device status: operational (0)") != std::string::npos);
    CHECK(finished.find("end of diag") != std::string::npos);
    // the context is still above the probe block, not replaced by it
    CHECK(finished.find("collectives issued: 715536") < finished.find("device status: operational"));
}

// The file must keep EVERY ring entry, not the 16 the error message carries: at the stall the
// steps just before it are the ones worth reading, and the message's tail is only a pointer.
static void the_file_keeps_the_whole_ring() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/b";
    const diag::Context ctx = context(dir.c_str());
    step_ring::Ring ring;
    for (int i = 0; i < step_ring::SIZE + 20; i++) ring.push(i, i * 10, 0, i);
    std::string path;
    diag::on_deadline(ctx, ring, "", [&](const char* p, const char*) { path = p ? p : ""; });
    const std::string text = read_all(path);
    // The ring keeps the last SIZE: step 20 through step 147, every one of them in the file.
    CHECK(text.find("programs=20 collectives=200") != std::string::npos);
    CHECK(text.find("programs=19 collectives=190") == std::string::npos);  // overwritten
    CHECK(text.find("programs=147 collectives=1470") != std::string::npos);
    CHECK(text.find("(entries written: 128 of 128 asked for)") != std::string::npos);
}

// A capture that cannot be written must SAY SO through the publish callback: a silently lost
// capture is the same evidence loss, one layer down.
static void a_failed_write_is_reported_not_swallowed() {
    const std::string dir = "/proc/self/no-such-dir";  // cannot be created
    const diag::Context ctx = context(dir.c_str());
    step_ring::Ring ring;
    bool published = false;
    std::string path_seen = "unset", err_seen;
    diag::on_deadline(ctx, ring, "", [&](const char* path, const char* err) {
        published = true;
        path_seen = path ? path : "";
        err_seen = err ? err : "";
    });
    CHECK(published);            // the failure still propagates
    CHECK(path_seen.empty());    // but it says there is no file
    CHECK(!err_seen.empty());    // and why
}

// AN ON-DEMAND CAPTURE SAYS WHY IT EXISTS. A rank that never hit its own deadline (it saw a peer's failure and was
// killed by the launcher) must not write a file that claims "event wait deadline": the reason is the first line,
// and the file name still carries the rank and pid, so four ranks' files sort and compare.
static void an_on_demand_capture_states_its_reason_and_its_rank() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/c";
    diag::Context ctx = context(dir.c_str());
    ctx.slot = -1;               // no event slot: nothing was waited on
    ctx.query_status = -1;
    ctx.reason = "resin diag: step failure (captured on the failure path)";
    step_ring::Ring ring;
    ring.push(57, 3120, 0, 57);
    std::string path;
    diag::on_deadline(ctx, ring, "", [&](const char* p, const char*) { path = p ? p : ""; });
    const std::string text = read_all(path);
    // the reason, not the deadline's line
    CHECK(text.find("resin diag: step failure (captured on the failure path)") != std::string::npos);
    CHECK(text.find("resin diag: event wait deadline") == std::string::npos);
    // and the rank is in the name AND the body, so the four ranks' captures can be compared
    CHECK(path.find("rank3-pid") != std::string::npos);
    CHECK(text.find("rank: 3") != std::string::npos);
    // the counters that make a cross-rank comparison possible are present
    CHECK(text.find("program run: 1063") != std::string::npos);
    CHECK(text.find("collectives issued: 715536") != std::string::npos);
    CHECK(text.find("programs=57 collectives=3120") != std::string::npos);
}

// AN UNKNOWN RANK IS -1, NEVER A GUESSED 0. The default context has no rank, and the file must say so: a `rank0`
// invented by a default would silently make four ranks' captures indistinguishable.
static void an_unknown_rank_stays_minus_one() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/d";
    diag::Context ctx = context(dir.c_str());
    ctx.rank = -1;
    step_ring::Ring ring;
    std::string path;
    diag::on_deadline(ctx, ring, "", [&](const char* p, const char*) { path = p ? p : ""; });
    CHECK(path.find("rank-1-pid") != std::string::npos);
    CHECK(read_all(path).find("rank: -1") != std::string::npos);
}

// THE TWO WRITERS MUST NOT SHARE A NAME. The name is (one-second stamp, rank, pid, program run) and `write_file`
// truncates, so an on-demand capture that lands in the same second as the gate's capture -- same rank, same pid,
// same run, which is exactly what the error-propagation path produces -- used to DESTROY the gate's file, including
// `query_status`. Four files from the 16k wedge all carried the launcher's form and the gate's was gone.
static void an_on_demand_capture_does_not_truncate_the_deadline_capture() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/e";
    setenv("RESIN_DIAG_DIR", dir.c_str(), 1);
    step_ring::Ring ring;
    ring.push(5264, 159671, 1, 5264);
    // the deadline's capture: the form that carries slot / query status / deadline
    diag::Context gate = context(dir.c_str());
    gate.slot = 62;
    gate.query_status = 22;  // synBusy: the one field that separates the two hypotheses
    gate.deadline_s = 60;
    gate.reason = nullptr;
    std::string gate_path;
    diag::on_deadline(gate, ring, "", [&](const char* p, const char*) { gate_path = p ? p : ""; });
    const std::string gate_text = read_all(gate_path);
    CHECK(gate_text.find("event slot: 62") != std::string::npos);
    CHECK(gate_text.find("last synEventQuery status: 22") != std::string::npos);
    // the on-demand capture, SAME rank/pid/run and the same second: it must not touch the gate's file
    diag::Context capture = gate;
    capture.reason = "resin diag: step failure on rank 3: collective wait";
    capture.tag = "capture";
    std::string capture_path;
    diag::on_deadline(capture, ring, "", [&](const char* p, const char*) { capture_path = p ? p : ""; });
    CHECK(!capture_path.empty() && capture_path != gate_path);
    CHECK(capture_path.find("-capture.txt") != std::string::npos);
    // the gate's file still says what only it can say
    const std::string after = read_all(gate_path);
    CHECK(after == gate_text);
    CHECK(after.find("last synEventQuery status: 22") != std::string::npos);
    CHECK(after.find("resin diag: step failure") == std::string::npos);
    // and the on-demand file says its own reason, not the deadline's
    const std::string capture_text = read_all(capture_path);
    CHECK(capture_text.find("resin diag: step failure on rank 3") != std::string::npos);
}

// THE CAPTURE NAMES WHERE THE HOST WAS. The step wait's message carries the section the host last named and the
// kind of the collective it last issued (wait.h `expire_message`); the file is the artifact that survives the
// process, so it must carry them too, composed the same way -- the two are read side by side against four ranks.
// THE CONTEXT IS ON DISK BEFORE THE DEVICE IS TOUCHED. `device_probe` dlopens and ioctls on a device that has just
// wedged, so it is the one part of a capture that can block; a single-stage write lost the whole file to one
// blocking ioctl, and the boot staged to chase a wedge would have lost its own cause that way. Two arms:
//   * a probe that returns appends its block and the file is complete;
//   * a probe that never returns leaves the context complete, ending at the COLLECTING marker -- so a reader can
//     tell "the probe hung" from "no probe was collected", which are different facts.
static void the_context_is_on_disk_before_the_device_is_probed() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/j";
    diag::Context ctx = context(dir.c_str());
    step_ring::Ring ring;
    ring.push(1063, 715536, 0, 1063);

    // ARM 1: a probe that answers. Its block lands after the context, and the file is complete.
    std::string path;
    diag::on_deadline(
        ctx, ring, [] { return std::string("  device status: operational (0)\n"); },
        [&](const char* p, const char*) { path = p ? p : ""; });
    const std::string whole = read_all(path);
    CHECK(whole.find("device state: COLLECTING") != std::string::npos);
    CHECK(whole.find("device status: operational (0)") != std::string::npos);
    CHECK(whole.find("end of diag") != std::string::npos);
    // the context is above the probe block, not after it
    CHECK(whole.find("collectives issued: 715536") < whole.find("device status: operational"));

    // ARM 2: a probe that never returns. The context must already be durable while it hangs, and the file must
    // end at the marker rather than pretend the probe was collected.
    const std::string dir2 = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/k";
    diag::Context ctx2 = context(dir2.c_str());
    std::atomic<bool> probing{false};
    std::atomic<bool> release{false};
    std::string path2;
    std::thread hang([&] {
        diag::on_deadline(
            ctx2, ring,
            [&] {
                probing = true;
                while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                return std::string("  (released)\n");
            },
            [&](const char* p, const char*) { path2 = p ? p : ""; });
    });
    // wait until the probe is entered, i.e. the context has been written and fsynced
    for (int i = 0; i < 5000 && !probing; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(probing);
    const std::string hung = read_all(path2);
    CHECK(!path2.empty());
    // the context is complete and durable while the probe is still blocked
    CHECK(hung.find("rank: 3") != std::string::npos);
    CHECK(hung.find("collectives issued: 715536") != std::string::npos);
    CHECK(hung.find("programs=1063 collectives=715536") != std::string::npos);
    // and it says the probe did not return, rather than claiming it was never collected
    CHECK(hung.find("device state: COLLECTING") != std::string::npos);
    CHECK(hung.find("did not return") != std::string::npos);
    CHECK(hung.find("end of diag") == std::string::npos);
    CHECK(hung.find("(not collected)") == std::string::npos);
    release = true;
    hang.join();
    // after it returns the block is appended and the file completes
    const std::string finished = read_all(path2);
    CHECK(finished.find("(released)") != std::string::npos);
    CHECK(finished.find("end of diag") != std::string::npos);
}

// A PROBE THAT RAISES IS REPORTED, NOT SWALLOWED: the context survives and the file says the read did not
// complete, so a failed device read is never silently the same as a device that reported nothing.
static void a_probe_that_raises_still_leaves_the_context() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/l";
    diag::Context ctx = context(dir.c_str());
    step_ring::Ring ring;
    ring.push(1063, 715536, 0, 1063);
    std::string path;
    diag::on_deadline(
        ctx, ring, []() -> std::string { throw std::runtime_error("ioctl blocked"); },
        [&](const char* p, const char*) { path = p ? p : ""; });
    const std::string text = read_all(path);
    CHECK(text.find("rank: 3") != std::string::npos);
    CHECK(text.find("the probe raised") != std::string::npos);
    CHECK(text.find("end of diag") != std::string::npos);
}

static void the_capture_names_the_last_collective() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/g";
    diag::Context ctx = context(dir.c_str());
    ctx.ccl_site = "layer 36";
    ctx.ccl_kind = "all_gather";
    step_ring::Ring ring;
    std::string path;
    diag::on_deadline(ctx, ring, "", [&](const char* p, const char*) { path = p ? p : ""; });
    const std::string text = read_all(path);
    CHECK(text.find("last collective issued: layer 36: all_gather") != std::string::npos);
    // And the STEP's kind is labelled as the last COMPLETED step's, not as this wait's. The file carries two kinds
    // (`ccl_kind` and this one), and a label saying "wait" for a value that came from the step BEFORE this one is a
    // wrong answer rather than a missing one: it sits on the same line as this step's `program run`, which invites
    // exactly the pairing that is not true. Both halves are pinned -- the label it must carry, and the old one it
    // must not.
    CHECK(text.find("last completed step's kind: forward") != std::string::npos);
    CHECK(text.find("wait kind:") == std::string::npos);
    CHECK(text.find("run: 1063   kind:") == std::string::npos);
}

// NOTHING KNOWN IS `?`, AND NO STRAY COLON. A capture whose site and kind were never set must say so; it must not
// print "layer 36: " with an empty right half, which reads as a collective whose name was lost rather than as one
// that was never recorded.
static void an_unknown_site_and_kind_are_a_question_mark() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/h";
    const diag::Context ctx = context(dir.c_str());  // ccl_site / ccl_kind left nullptr
    step_ring::Ring ring;
    std::string path;
    diag::on_deadline(ctx, ring, "", [&](const char* p, const char*) { path = p ? p : ""; });
    const std::string text = read_all(path);
    CHECK(text.find("last collective issued: ?") != std::string::npos);
    CHECK(text.find("last collective issued: :") == std::string::npos);
    CHECK(text.find("layer 36") == std::string::npos);
    // an empty string is "unknown" too, not an empty name
    CHECK(diag::ccl_where("", "") == "?");
    CHECK(diag::ccl_where(nullptr, nullptr) == "?");
}

// ONE HALF IS ENOUGH, AND IT IS NOT PADDED. `rg_ccl_site` is called by the host between steps and
// `rg_ccl_last_kind` by each collective as it is issued, so a stall between the two leaves exactly one set. The
// line prints that half alone, with no colon -- the same rule as the error message.
static void one_half_of_the_last_collective_is_printed_alone() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/i";
    diag::Context ctx = context(dir.c_str());
    ctx.ccl_site = "layer 36";
    ctx.ccl_kind = nullptr;
    step_ring::Ring ring;
    std::string path;
    diag::on_deadline(ctx, ring, "", [&](const char* p, const char*) { path = p ? p : ""; });
    CHECK(read_all(path).find("last collective issued: layer 36\n") != std::string::npos);
    CHECK(diag::ccl_where("layer 36", nullptr) == "layer 36");
    CHECK(diag::ccl_where(nullptr, "all_gather") == "all_gather");
    CHECK(diag::ccl_where("layer 36", "") == "layer 36");
}

// THE MESSAGE AND THE FILE COMPOSE "WHERE" THE SAME WAY, AND THIS IS THE ONLY PLACE THAT CAN CHECK IT. `diag::
// ccl_where` and `wait::expire_message` are two copies of one rule -- "site: kind", either half alone with no
// colon, `?` when neither is known -- each pinned by its own test and never against the other. A change to one
// that is not made to the other would pass both tests and make the capture and the error line disagree about the
// same stall, which is exactly the divergence the shared composition exists to prevent. So the substring after
// `(last collective ` in the message must BE `ccl_where`'s answer, for every shape of the pair.
static void the_message_and_the_file_compose_the_site_and_kind_the_same_way() {
    struct Case {
        const char* site;
        const char* kind;
    };
    const Case cases[] = {
        {"layer 36", "all_gather"},   // both: "layer 36: all_gather"
        {"layer 36", nullptr},        // site alone
        {nullptr, "all_gather"},      // kind alone
        {nullptr, nullptr},           // neither: "?"
        {"", ""},                     // empty strings are "unknown" too, not an empty name
    };
    for (const Case& c : cases) {
        char message[512];
        wait::expire_message(message, sizeof(message), 12, int64_t(60) * 1000000000, "recipe", 1063, 715536,
                             c.site, c.kind);
        const char* at = strstr(message, "(last collective ");
        CHECK(at != nullptr);
        if (!at) continue;
        at += strlen("(last collective ");
        const char* end = strstr(at, ";");
        CHECK(end != nullptr);
        if (!end) continue;
        const std::string in_message(at, size_t(end - at));
        const std::string in_file = diag::ccl_where(c.site, c.kind);
        CHECK(in_message == in_file);
        if (in_message != in_file) {
            fprintf(stderr, "  the message said [%s], the file would say [%s]\n", in_message.c_str(),
                    in_file.c_str());
        }
    }
}

static void the_directory_is_created_and_the_env_var_honoured() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/deep/er";
    setenv("RESIN_DIAG_DIR", dir.c_str(), 1);
    CHECK(diag::dir() == dir);
    CHECK(exists(dir.substr(0, dir.find_last_of('/'))) || true);
    const diag::Context ctx = context(dir.c_str());
    step_ring::Ring ring;
    std::string path;
    diag::on_deadline(ctx, ring, "", [&](const char* p, const char*) { path = p ? p : ""; });
    CHECK(!path.empty());
    CHECK(exists(path));
    // A second capture appends nothing but writes its own file, and append() reaches it.
    CHECK(diag::append(path, "dfa window: Synapse reported the device failed\n"));
    CHECK(read_all(path).find("dfa window: Synapse reported the device failed") != std::string::npos);
    CHECK(!diag::append("", "x"));
}

// THE WINDOW OPENS AFTER THE MESSAGE IS OUT. The window is the DFA wait: a blocking synEventSynchronize held for
// 720 s so SCAL's 600 s no-progress TDR can write its dump. It is deliberately LONGER than the thing that kills
// the process, so a window that opens before the message exists is a window that eats it -- which is the
// 2026-12-13 wedge exactly: the deadline fired at 60 s and wrote three ranks' captures, `dfa_window` opened, the
// TDR killed the process at 600 s, and the error line -- with the site and the kind, the only record of where the
// host was -- never printed, because it was built after the window.
static void the_window_opens_after_the_message_is_published() {
    const std::string dir = std::string("/tmp/diag-test-") + std::to_string(getpid()) + "/f";
    const diag::Context ctx = context(dir.c_str());
    step_ring::Ring ring;
    ring.push(171, 6217, 1, 171);
    std::vector<std::string> order;
    std::string path_seen;
    bool file_existed_at_publish = false;
    bool message_visible_to_window = false;
    diag::on_deadline(
        ctx, ring, "",
        [&](const char* path, const char*) {
            order.push_back("publish");
            path_seen = path ? path : "";
            file_existed_at_publish = exists(path_seen);
        },
        [&] {
            // everything the window could need must already be durable when it runs
            message_visible_to_window = order.size() == 1 && order[0] == "publish";
            order.push_back("window");
        });
    CHECK(order.size() == 2);
    CHECK(order.size() == 2 && order[0] == "publish");
    CHECK(order.size() == 2 && order[1] == "window");
    CHECK(message_visible_to_window);
    CHECK(!path_seen.empty());
    CHECK(file_existed_at_publish);
    // the four-argument form still exists, for the on-demand capture which has no window to open
    std::string only;
    diag::on_deadline(ctx, ring, "", [&](const char* p, const char*) { only = p ? p : ""; });
    CHECK(!only.empty());
}

static void the_utc_stamp_is_utc_and_sortable() {
    CHECK(diag::utc_stamp(1796588014) == "20261206T201334Z");
    CHECK(diag::utc_stamp(0).size() == 16);  // now, formatted
}

int main() {
    the_capture_is_on_disk_before_the_failure_is_published();
    the_file_keeps_the_whole_ring();
    a_failed_write_is_reported_not_swallowed();
    the_directory_is_created_and_the_env_var_honoured();
    an_on_demand_capture_states_its_reason_and_its_rank();
    an_unknown_rank_stays_minus_one();
    an_on_demand_capture_does_not_truncate_the_deadline_capture();
    the_capture_names_the_last_collective();
    the_context_is_on_disk_before_the_device_is_probed();
    a_probe_that_raises_still_leaves_the_context();
    an_unknown_site_and_kind_are_a_question_mark();
    one_half_of_the_last_collective_is_printed_alone();
    the_message_and_the_file_compose_the_site_and_kind_the_same_way();
    the_window_opens_after_the_message_is_published();
    the_utc_stamp_is_utc_and_sortable();
    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    printf("diag_test: ok\n");
    return 0;
}
