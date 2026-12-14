//! One step program for every Gaudi model: the stream calls of a model step (graph launches with their
//! bindings, collectives, device copies, uploads, downloads, memsets, event records), made in one native call.
//!
//! A step's fill decides a few values per step: counts, lengths, addresses, flags. They go in an array of `u64`
//! registers, and an operand is a constant or `base + register * scale`. Two ops give control: `Take` makes the
//! first n ops of a list (n from a register), and `Select` makes one of several arms, chosen by a table over
//! key registers. A program has named sections, and one call runs a sequence of (program, section).
//!
//! `Program::run` walks the ops and makes each call on a `Stream`: the card (`CardStream`, through the glue of
//! the runtime library) or a `Recorder`, which keeps the calls. Tests and check mode read the recorded calls,
//! so what they compare is the same walk that runs on a card.

use std::ffi::{c_int, c_void};
use std::fmt;

use crate::glue::Glue;

pub type Register = u16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Const(u64),
    /// `base + registers[register] * scale`
    Scaled {
        base: u64,
        register: Register,
        scale: u64,
    },
}

impl From<u64> for Operand {
    fn from(value: u64) -> Self {
        Self::Const(value)
    }
}

impl Operand {
    fn value(self, registers: &[u64]) -> Result<u64, String> {
        match self {
            Self::Const(value) => Ok(value),
            Self::Scaled {
                base,
                register,
                scale,
            } => {
                let value = registers[usize::from(register)];
                value
                    .checked_mul(scale)
                    .and_then(|scaled| scaled.checked_add(base))
                    .ok_or_else(|| {
                        format!("{base} + register {register} ({value}) * {scale} overflows")
                    })
            }
        }
    }

    fn register(self) -> Option<Register> {
        match self {
            Self::Const(_) => None,
            Self::Scaled { register, .. } => Some(register),
        }
    }
}

/// One graph launch and the bindings it sets first. Bindings stay on the recipe between launches, so a launch
/// sets only the slots that change.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Launch {
    pub recipe: i32,
    pub slots: Vec<c_int>,
    pub addresses: Vec<u64>,
    /// Bindings whose address the step decides. They are set after the fixed ones and in order, so the last
    /// binding of a slot wins.
    pub dynamic: Vec<(c_int, Operand)>,
}

impl Launch {
    pub fn new(recipe: i32) -> Self {
        Self {
            recipe,
            ..Self::default()
        }
    }

    pub fn bind(mut self, slot: c_int, address: u64) -> Self {
        self.slots.push(slot);
        self.addresses.push(address);
        self
    }

    pub fn bind_dynamic(mut self, slot: c_int, address: Operand) -> Self {
        self.dynamic.push((slot, address));
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    Launch(Launch),
    AllGather {
        send: Operand,
        recv: Operand,
        count: Operand,
        bf16: bool,
    },
    /// in place
    AllReduce {
        address: Operand,
        count: Operand,
        bf16: bool,
    },
    /// `4 * count` values in `send` -> `count` summed values in `recv`, rank r's block of the sum landing in
    /// recv. The CP4 prefill's one ownership exchange: the global routed MoE's output for `4 * Tp` tokens comes
    /// back to the rank that owns each `Tp`-token slice of the sequence.
    ReduceScatter {
        send: Operand,
        recv: Operand,
        count: Operand,
        bf16: bool,
    },
    /// rank `root`'s `count` values to every rank's `recv` (in place when `send == recv`). The CP4 prefill's
    /// ratio-2 compressor state comes from the rank that owns the round's tail, so no rank invents a boundary.
    Broadcast {
        send: Operand,
        recv: Operand,
        count: Operand,
        bf16: bool,
        root: u32,
    },
    /// device to device (`rg_d2d_async`)
    Copy {
        dst: Operand,
        src: Operand,
        bytes: Operand,
    },
    /// several device copies in one call (`rg_d2d_multi`); operands, so a copy list can shift by a register
    CopyMulti {
        src: Vec<Operand>,
        bytes: Vec<Operand>,
        dst: Vec<Operand>,
    },
    /// from pinned host memory (`rg_h2d_async`)
    Upload {
        dst: Operand,
        host: Operand,
        bytes: Operand,
    },
    /// through the runtime's ring of pinned slots (`rg_h2d_nb`): the host bytes are read when the walk gets here
    UploadRing {
        dst: Operand,
        host: Operand,
        bytes: Operand,
    },
    /// to pinned host memory (`rg_d2h_async`)
    Download {
        host: Operand,
        src: Operand,
        bytes: Operand,
    },
    /// `count` 32-bit words of `value` (`rg_memset32`)
    Memset {
        dst: Operand,
        value: u32,
        count: Operand,
    },
    /// record the stream event of `slot`
    Record {
        slot: i32,
    },
    /// the first `registers[register]` ops
    Take {
        register: Register,
        ops: Vec<Op>,
    },
    /// The arm `table[index]`, where `index` combines the key registers' values with the first key the most
    /// significant (each value below its radix). A table entry of -1 means no arm, which is an error.
    Select {
        keys: Vec<(Register, u64)>,
        table: Vec<i32>,
        arms: Vec<Vec<Op>>,
    },
}

impl Op {
    fn is_collective(&self) -> bool {
        matches!(
            self,
            Self::AllGather { .. }
                | Self::AllReduce { .. }
                | Self::ReduceScatter { .. }
                | Self::Broadcast { .. }
        )
    }

    /// Whether this op, or any op inside it, is a collective.
    fn has_collective(&self) -> bool {
        match self {
            Self::Take { ops, .. } => ops.iter().any(Self::has_collective),
            Self::Select { arms, .. } => arms.iter().flatten().any(Self::has_collective),
            op => op.is_collective(),
        }
    }

    /// The op timer's bucket for this op. `Take`/`Select` are `Control`: the timer holds their own RESOLUTION
    /// (the register read, the slice, the arm) and the ops inside them are walked separately into their own
    /// buckets, so no bucket contains another and their sum is the walk.
    fn kind(&self) -> OpKind {
        match self {
            Self::Launch(_) => OpKind::Launch,
            Self::AllGather { .. } => OpKind::AllGather,
            Self::AllReduce { .. } => OpKind::AllReduce,
            Self::ReduceScatter { .. } => OpKind::ReduceScatter,
            Self::Broadcast { .. } => OpKind::Broadcast,
            Self::Copy { .. } => OpKind::Copy,
            Self::CopyMulti { .. } => OpKind::CopyMulti,
            Self::Upload { .. } => OpKind::Upload,
            Self::UploadRing { .. } => OpKind::UploadRing,
            Self::Download { .. } => OpKind::Download,
            Self::Memset { .. } => OpKind::Memset,
            Self::Record { .. } => OpKind::Record,
            Self::Take { .. } | Self::Select { .. } => OpKind::Control,
        }
    }
}

/// The buckets of the step program's op timer (`RESIN_STEP_OP_PROF`): one per kind of op the walk issues.
///
/// WHY A KIND AND NOT AN OP. A prefill round walks hundreds of ops; a per-op line would be unreadable and a
/// per-op accumulator would be 500 numbers nobody diffs. The question the timer answers is one sentence: of the
/// `submit` region's time, how much is the host issuing device calls, and how much is the four HCCL calls' own
/// bodies plus `upload_ring`'s synchronous host read? A kind is the coarsest split that still separates those.
///
/// WHAT A BUCKET IS NOT. It is the DURATION OF THE CALL, so a large `all_gather` bucket means "the time was
/// inside the HCCL call" -- NOT "HCCL was busy", and not "the device was working". A call can block inside HCCL
/// (buffer availability, a completion the library waits for) and this side cannot tell that from host CPU inside
/// the library. Separating those two needs HCCL's own instrumentation; this instrument stops at the call
/// boundary, and reading its collective buckets as device time is the same error as `ccl_kernel`, which was
/// computed at ~9.3 ms and measured 0.0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    Launch,
    AllGather,
    AllReduce,
    ReduceScatter,
    Broadcast,
    Copy,
    CopyMulti,
    Upload,
    UploadRing,
    Download,
    Memset,
    Record,
    /// `Take`/`Select`: the resolution only (see `Op::kind`).
    Control,
}

impl OpKind {
    /// Every kind, in the order the report prints them -- the declaration order, which `index` relies on.
    pub const ALL: [Self; 13] = [
        Self::Launch,
        Self::AllGather,
        Self::AllReduce,
        Self::ReduceScatter,
        Self::Broadcast,
        Self::Copy,
        Self::CopyMulti,
        Self::Upload,
        Self::UploadRing,
        Self::Download,
        Self::Memset,
        Self::Record,
        Self::Control,
    ];

    /// The name the report prints: the same word the `Op` variant uses, so a bucket reads as the op it is.
    pub fn name(self) -> &'static str {
        match self {
            Self::Launch => "launch",
            Self::AllGather => "all_gather",
            Self::AllReduce => "all_reduce",
            Self::ReduceScatter => "reduce_scatter",
            Self::Broadcast => "broadcast",
            Self::Copy => "copy",
            Self::CopyMulti => "copy_multi",
            Self::Upload => "upload",
            Self::UploadRing => "upload_ring",
            Self::Download => "download",
            Self::Memset => "memset",
            Self::Record => "record",
            Self::Control => "control",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The walk's per-kind accumulation: how many ops of each kind, and the host nanoseconds each kind took.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpTimes {
    ns: [u64; OpKind::ALL.len()],
    ops: [u64; OpKind::ALL.len()],
}

impl OpTimes {
    fn add(&mut self, kind: OpKind, ns: u64) {
        let at = kind.index();
        self.ns[at] += ns;
        self.ops[at] += 1;
    }

    /// The host nanoseconds this kind took, summed over the walk.
    pub fn ns(&self, kind: OpKind) -> u64 {
        self.ns[kind.index()]
    }

    /// How many ops of this kind the walk walked. For `Control`, a resolution -- not a stream call.
    pub fn ops(&self, kind: OpKind) -> u64 {
        self.ops[kind.index()]
    }

    pub fn total_ns(&self) -> u64 {
        self.ns.iter().sum()
    }

    pub fn total_ops(&self) -> u64 {
        self.ops.iter().sum()
    }

    /// The one line a program run prints. `walk_ns` is the whole walk and `calls` the number of stream calls it
    /// made (`run_sequence`'s return), so a reader can check the arithmetic from the line alone: `kinds` is the
    /// sum of the buckets, and `other` is `walk - kinds` -- the section loop and its `site` stores, which are not
    /// ops and are the only part of the walk this timer does not bucket.
    ///
    /// A ZERO BUCKET IS PRINTED AS A ZERO, every time: a missing bucket and an empty one are different claims, and
    /// the first thing to check when a number looks wrong is whether the instrument emitted at all.
    pub fn line(&self, pid: u32, walk_ns: u64, calls: usize) -> String {
        fn ms(ns: u64) -> f64 {
            ns as f64 / 1e6
        }
        let mut out = format!(
            "[stepop] pid {pid} walk {:.1} ms {calls} calls",
            ms(walk_ns)
        );
        for kind in OpKind::ALL {
            out.push_str(&format!(
                " | {} {:.1} ms {}",
                kind.name(),
                ms(self.ns(kind)),
                self.ops(kind)
            ));
        }
        let kinds = self.total_ns();
        out.push_str(&format!(
            " | kinds {:.1} ms | other {:.1} ms",
            ms(kinds),
            ms(walk_ns.saturating_sub(kinds))
        ));
        out
    }
}

/// A call on the stream, with every operand evaluated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Call {
    Launch {
        recipe: i32,
        binds: Vec<(c_int, u64)>,
    },
    AllGather {
        send: u64,
        recv: u64,
        count: u64,
        bf16: bool,
    },
    AllReduce {
        address: u64,
        count: u64,
        bf16: bool,
    },
    ReduceScatter {
        send: u64,
        recv: u64,
        count: u64,
        bf16: bool,
    },
    Broadcast {
        send: u64,
        recv: u64,
        count: u64,
        bf16: bool,
        root: u32,
    },
    Copy {
        dst: u64,
        src: u64,
        bytes: u64,
    },
    CopyMulti {
        src: Vec<u64>,
        bytes: Vec<u64>,
        dst: Vec<u64>,
    },
    Upload {
        dst: u64,
        host: u64,
        bytes: u64,
    },
    UploadRing {
        dst: u64,
        host: u64,
        bytes: u64,
    },
    Download {
        host: u64,
        src: u64,
        bytes: u64,
    },
    Memset {
        dst: u64,
        value: u32,
        count: u64,
    },
    Record {
        slot: i32,
    },
}

/// Where a program's calls go.
pub trait Stream {
    /// Set the bindings in order, then launch.
    fn launch(&mut self, recipe: i32, slots: &[c_int], addresses: &[u64]) -> Result<(), String>;
    fn all_gather(&mut self, send: u64, recv: u64, count: u64, bf16: bool) -> Result<(), String>;
    fn all_reduce(&mut self, address: u64, count: u64, bf16: bool) -> Result<(), String>;
    fn reduce_scatter(&mut self, send: u64, recv: u64, count: u64, bf16: bool) -> Result<(), String>;
    fn broadcast(&mut self, send: u64, recv: u64, count: u64, bf16: bool, root: u32)
    -> Result<(), String>;
    /// NAME THIS SECTION, before its ops are issued. The card stores it in the runtime (`rg_ccl_site`), where the
    /// bounded step wait reads it on a deadline -- so a stall says WHICH section: `layer 36: collective gate after
    /// all_gather` is the line the wedge diagnosis used, and the per-collective gate that printed it is gone.
    /// A STORE, never a wait, and the default does nothing: a `Recorder`'s `Call` sequence is unchanged.
    fn site(&mut self, _name: &str) -> Result<(), String> {
        Ok(())
    }
    /// RING THE DOORBELL AT THE END OF A PROGRAM RUN. HCL accumulates a collective's work items in a host-side stream
    /// and submits them when its counter reaches the configured threshold OR at the last iteration of a group; the
    /// TAIL of a burst can therefore sit unsubmitted until something else submits it, and the host then waits on an
    /// event that can never fire. That is the measured wedge: three boots, three different ranks, always the LAST
    /// collective issued in the run (`out: all_gather`, then `draft: all_gather`). A stream `record` does NOT help --
    /// it is a stream marker, not a collective -- so this calls the driver's own flush.
    ///
    /// The default does nothing, so a `Recorder`'s `Call` sequence is unchanged.
    fn flush_tail(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// ONE TRIVIAL REAL COLLECTIVE AT THE END OF A RUN, so the burst's tail is never the LAST op. The flush alone did
    /// not stop the wedge (514a6bb: still `draft: all_gather`, run 1197), so the remaining half of the mechanism is
    /// POSITION: if HCL submits a burst's accumulated work items only when the next collective arrives, the tail is
    /// never submitted while the host waits on it. This issues a real op after it. Every rank walks the same program,
    /// so every rank issues it in the same order, and the runtime counts it as `tail_all_reduce` so the cross-rank
    /// `collectives issued` discriminator still compares like with like. The default does nothing.
    fn tail_collective(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn copy(&mut self, dst: u64, src: u64, bytes: u64) -> Result<(), String>;
    fn copy_multi(&mut self, src: &[u64], bytes: &[u64], dst: &[u64]) -> Result<(), String>;
    fn upload(&mut self, dst: u64, host: u64, bytes: u64) -> Result<(), String>;
    fn upload_ring(&mut self, dst: u64, host: u64, bytes: u64) -> Result<(), String>;
    fn download(&mut self, host: u64, src: u64, bytes: u64) -> Result<(), String>;
    fn memset(&mut self, dst: u64, value: u32, count: u64) -> Result<(), String>;
    fn record(&mut self, slot: i32) -> Result<(), String>;
}

/// A stream that keeps the calls. With `fail_at = Some(n)`, call n fails (for tests of partial steps).
#[derive(Clone, Debug, Default)]
pub struct Recorder {
    pub calls: Vec<Call>,
    pub fail_at: Option<usize>,
}

impl Recorder {
    fn keep(&mut self, call: Call) -> Result<(), String> {
        if self.fail_at == Some(self.calls.len()) {
            return Err(format!("call {} fails", self.calls.len()));
        }
        self.calls.push(call);
        Ok(())
    }

    /// The collectives issued so far (all-reduce and all-gather alike), in issue order: the
    /// quantity the runtime's `rg_ccl_count` counts, one per `all_gather` / `all_reduce` call
    /// on the stream. Every rank of a group makes the same calls in the same order when they
    /// agree, so two ranks' counts at the same point compare directly.
    pub fn collectives(&self) -> usize {
        self.calls
            .iter()
            .filter(|call| {
                matches!(
                    call,
                    Call::AllGather { .. }
                        | Call::AllReduce { .. }
                        | Call::ReduceScatter { .. }
                        | Call::Broadcast { .. }
                )
            })
            .count()
    }
}

impl Stream for Recorder {
    fn launch(&mut self, recipe: i32, slots: &[c_int], addresses: &[u64]) -> Result<(), String> {
        let binds = slots
            .iter()
            .copied()
            .zip(addresses.iter().copied())
            .collect();
        self.keep(Call::Launch { recipe, binds })
    }

    fn all_gather(&mut self, send: u64, recv: u64, count: u64, bf16: bool) -> Result<(), String> {
        self.keep(Call::AllGather {
            send,
            recv,
            count,
            bf16,
        })
    }

    fn all_reduce(&mut self, address: u64, count: u64, bf16: bool) -> Result<(), String> {
        self.keep(Call::AllReduce {
            address,
            count,
            bf16,
        })
    }

    fn reduce_scatter(&mut self, send: u64, recv: u64, count: u64, bf16: bool) -> Result<(), String> {
        self.keep(Call::ReduceScatter {
            send,
            recv,
            count,
            bf16,
        })
    }

    fn broadcast(&mut self, send: u64, recv: u64, count: u64, bf16: bool, root: u32) -> Result<(), String> {
        self.keep(Call::Broadcast {
            send,
            recv,
            count,
            bf16,
            root,
        })
    }

    fn copy(&mut self, dst: u64, src: u64, bytes: u64) -> Result<(), String> {
        self.keep(Call::Copy { dst, src, bytes })
    }

    fn copy_multi(&mut self, src: &[u64], bytes: &[u64], dst: &[u64]) -> Result<(), String> {
        self.keep(Call::CopyMulti {
            src: src.to_vec(),
            bytes: bytes.to_vec(),
            dst: dst.to_vec(),
        })
    }

    fn upload(&mut self, dst: u64, host: u64, bytes: u64) -> Result<(), String> {
        self.keep(Call::Upload { dst, host, bytes })
    }

    fn upload_ring(&mut self, dst: u64, host: u64, bytes: u64) -> Result<(), String> {
        self.keep(Call::UploadRing { dst, host, bytes })
    }

    fn download(&mut self, host: u64, src: u64, bytes: u64) -> Result<(), String> {
        self.keep(Call::Download { host, src, bytes })
    }

    fn memset(&mut self, dst: u64, value: u32, count: u64) -> Result<(), String> {
        self.keep(Call::Memset { dst, value, count })
    }

    fn record(&mut self, slot: i32) -> Result<(), String> {
        self.keep(Call::Record { slot })
    }
}

/// The card's stream, through the glue of the runtime library the Python device loaded.
pub struct CardStream<'a> {
    glue: &'a Glue,
    debug: &'static Debug,
    calls: usize,
}

/// Debug aids for ordering problems, read from the environment once per process (all off by default).
#[derive(Debug, Default)]
struct Debug {
    /// `RESIN_STEP_SYNC`: wait for the stream after each call of these kinds: `launch`, `collective`, `copy`
    /// (uploads, downloads, copies, memsets) or `all`, comma-separated
    sync_after: u8,
    /// `RESIN_STEP_FENCE`: record an event and make the stream wait for it `before`, `after` or `both` sides of
    /// each collective (event slot 63, which nothing else may use then)
    fence: u8,
    /// `RESIN_STEP_SYNC_EVERY=N`: wait for the stream after every N calls
    every: usize,
    /// `RESIN_STEP_SYNC_RECIPES`: wait for the stream after each launch of these recipe handles (comma-separated)
    recipes: Vec<i32>,
    /// `RESIN_STEP_PROF=1`: time each launch on the device (now -> launch -> sync -> elapsed) and print
    /// `PROF\t<recipe_handle>\t<us>`; the caller maps the handle to a name via the compile order
    prof: bool,
    /// `RESIN_STEP_OP_PROF=1`: time each op of the walk BY KIND and print one `[stepop]` line per program run
    /// (`op_prof_line`). Off by default, and off costs one bool test per op: this project has been burned once by
    /// a debug flag that inflated the very term it was measuring (`RESIN_DS41_CP4_DEBUG`'s `sample`, ~830 ms), so
    /// the flag is on only for exactly `1` and the line reports the op count its own cost is proportional to.
    op_prof: bool,
    /// `RESIN_STEP_FLUSH_WAIT=1`: after the run's flush, ALSO record the fence slot and bounded-wait it -- the
    /// DETECTION half. It converts a lost completion into a named failure at the tail instead of a 60 s hang at the
    /// step's end event, and it costs one wait a step and one step's run-ahead, so it is off by default: the flush
    /// alone is the FIX, and this is the instrument that says whether the fix held.
    flush_wait: bool,
    /// `RESIN_STEP_TAIL_COLLECTIVE=0`: turn the tail collective OFF. On by default, because the wedge is at the tail
    /// and a real op after it is the half of the mechanism the flush did not cover.
    tail_collective: bool,
    /// `RESIN_STEP_TAIL_FLUSH=0`: turn the FLUSH off, leaving only the tail collective. The A/B arm: if the tail
    /// collective is what does the work, the flush is 168 us of nothing and this becomes the default.
    tail_flush: bool,
}

fn debug() -> &'static Debug {
    static DEBUG: std::sync::OnceLock<Debug> = std::sync::OnceLock::new();
    DEBUG.get_or_init(|| Debug {
        sync_after: sync_kinds(),
        fence: fence_sides(),
        every: std::env::var("RESIN_STEP_SYNC_EVERY")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(0),
        recipes: std::env::var("RESIN_STEP_SYNC_RECIPES")
            .map(|list| {
                list.split(',')
                    .filter_map(|r| r.trim().parse().ok())
                    .collect()
            })
            .unwrap_or_default(),
        prof: std::env::var("RESIN_STEP_PROF").map(|v| v == "1").unwrap_or(false),
        op_prof: std::env::var("RESIN_STEP_OP_PROF").map(|v| v == "1").unwrap_or(false),
        flush_wait: std::env::var("RESIN_STEP_FLUSH_WAIT").map(|v| v == "1").unwrap_or(false),
        // BOTH ON BY DEFAULT; `"0"` is OFF, as everywhere else in this tree.
        tail_collective: std::env::var("RESIN_STEP_TAIL_COLLECTIVE").map(|v| v != "0").unwrap_or(true),
        tail_flush: std::env::var("RESIN_STEP_TAIL_FLUSH").map(|v| v != "0").unwrap_or(true),
    })
}

/// One `PROF` line per launch. `RESIN_STEP_PROF_DIR=<dir>` writes `prof.<pid>.tsv` per rank instead of stderr:
/// four ranks sharing one stderr interleave their lines, and a reader that keeps only whole lines loses ~85% of
/// them, which is why the first decode decompositions could not be trusted. Per-rank files have no such loss.
fn prof_line(recipe: i32, us: f64) {
    use std::io::Write;
    static SINK: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let sink = SINK.get_or_init(|| {
        let dir = std::env::var("RESIN_STEP_PROF_DIR").ok()?;
        std::fs::create_dir_all(&dir).ok()?;
        let path = format!("{dir}/prof.{}.tsv", std::process::id());
        std::fs::File::create(path).ok().map(std::sync::Mutex::new)
    });
    match sink {
        Some(file) => {
            if let Ok(mut f) = file.lock() {
                let _ = writeln!(f, "PROF\t{recipe}\t{us:.1}");
            }
        }
        None => eprintln!("PROF\t{recipe}\t{us:.1}"),
    }
}

/// One `[stepop]` line per program run, when `RESIN_STEP_OP_PROF=1` (see `OpTimes` for what it can and cannot
/// claim).
///
/// THE PREFIX IS `[stepop]`, NOT `[cp4hprof]`: this is the step program's op walk (`step.rs`), which every model's
/// submit goes through -- GLM, Qwen and DSv4.1 -- so a CP4 prefix would say the number is about a CP4 round, and a
/// reader would file it as one of that line's phases. `[stepop]` names the layer it measures.
///
/// ONE WRITE A LINE. Four ranks share one stderr, and this project has already lost ~85 % of merged lines to
/// interleaving, which is why the first decode decompositions could not be trusted. A single `write_all` of the
/// whole line is atomic on a pipe below `PIPE_BUF` (4096), and `RESIN_STEP_OP_PROF_DIR` writes `stepop.<pid>.tsv`
/// per rank instead -- the answer `prof_line` gives to the same problem. stderr is unbuffered in Rust, so the line
/// survives a worker that leaves through `os._exit`, which skips `atexit` and any buffered flush.
fn op_prof_line(times: &OpTimes, walk_ns: u64, calls: usize) {
    use std::io::Write;
    let line = times.line(std::process::id(), walk_ns, calls);
    static SINK: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
        std::sync::OnceLock::new();
    let sink = SINK.get_or_init(|| {
        let dir = std::env::var("RESIN_STEP_OP_PROF_DIR").ok()?;
        std::fs::create_dir_all(&dir).ok()?;
        let path = format!("{dir}/stepop.{}.tsv", std::process::id());
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()
            .map(std::sync::Mutex::new)
    });
    match sink {
        Some(file) => {
            if let Ok(mut file) = file.lock() {
                let _ = writeln!(file, "{line}");
            }
        }
        None => {
            let _ = std::io::stderr()
                .lock()
                .write_all(format!("{line}\n").as_bytes());
        }
    }
}

const FENCE_SLOT: c_int = 63;// The RESIN_STEP_SYNC waits' slot: a stream sync is now "record here, bounded-wait here" so that it
// has the step waits' deadline and diag instead of an unbounded synStreamSynchronize (repro5 hung
// in one and no rank wrote a diag).
const SYNC_SLOT: c_int = 61;

fn fence_sides() -> u8 {
    match std::env::var("RESIN_STEP_FENCE").as_deref() {
        Ok("before") => 1,
        Ok("after") => 2,
        Ok("both") => 3,
        _ => 0,
    }
}

const SYNC_LAUNCH: u8 = 1;
// `RESIN_STEP_SYNC=collective` is accepted for compatibility and still means "wait after every
// collective" -- which the gate now ALWAYS does (see `Stream::gate`), through the bounded poll rather
// than an unbounded synStreamSynchronize (repro5: every rank hung in one, none wrote a diag). So this
// bit never reaches `done`'s sync: `all_gather` / `all_reduce` pass `0`. It stays here so the parser
// keeps accepting the value an operator may have set.
const SYNC_COLLECTIVE: u8 = 2;
const SYNC_COPY: u8 = 4;

/// The kinds of `RESIN_STEP_SYNC` that still select a stream sync in `done`: a collective's wait is the
/// gate's, so `collective` is not among them however it was spelled (`all` included).
fn sync_selects_a_sync(kinds: u8) -> u8 {
    kinds & (SYNC_LAUNCH | SYNC_COPY)
}

fn sync_kinds() -> u8 {
    let Ok(value) = std::env::var("RESIN_STEP_SYNC") else {
        return 0;
    };
    value
        .split(',')
        .map(|kind| match kind.trim() {
            "launch" => SYNC_LAUNCH,
            "collective" => SYNC_COLLECTIVE,
            "copy" => SYNC_COPY,
            "all" => SYNC_LAUNCH | SYNC_COLLECTIVE | SYNC_COPY,
            _ => 0,
        })
        .fold(0, |kinds, kind| kinds | kind)
}

impl<'a> CardStream<'a> {
    /// # Safety
    /// For every call of the programs run on this stream: recipes and event slots are valid; bound and copied
    /// device addresses are allocations of the loaded runtime with room for the call; host addresses point to
    /// live memory of at least `bytes`, pinned for `upload` and `download`, which stays alive until the stream
    /// has passed the copy.
    pub unsafe fn new(glue: &'a Glue) -> Self {
        Self {
            glue,
            debug: debug(),
            calls: 0,
        }
    }

    /// `new`, and name what this thread's event waits are for: the step program `recipe` and
    /// the host's program-run count `run` (not the engine's step id). The runtime's event waits
    /// are bounded (`RESIN_EVENT_WAIT_S`), and on expiry the error names these -- the two facts
    /// the caller knows and the slot does not. This names every collective gate's deadline too
    /// (GLM, Qwen and DSv4.1 all submit through this), so no model's gate failure prints `recipe ?`.
    ///
    /// # Safety
    /// The contract of [`CardStream::new`].
    pub unsafe fn with_context(glue: &'a Glue, recipe: &str, run: u64) -> Self {
        glue.set_wait_context(recipe, run);
        // SAFETY: the caller of `with_context` upholds `new`'s contract.
        unsafe { Self::new(glue) }
    }

    fn check(&self, status: c_int, what: impl FnOnce() -> String) -> Result<(), String> {
        if status < 0 {
            Err(self.glue.error(&what()))
        } else {
            Ok(())
        }
    }

    /// With `RESIN_STEP_FENCE` side `side`: an event on the stream, which the stream waits for.
    fn fence(&self, side: u8) -> Result<(), String> {
        if self.debug.fence & side != 0 {
            // SAFETY: the runtime checks the slot.
            let status = unsafe { (self.glue.record)(FENCE_SLOT) };
            self.check(status, || "fence record".to_owned())?;
            self.glue.stream_wait(FENCE_SLOT)?;
        }
        Ok(())
    }

    /// A call of `kind` is issued: with `RESIN_STEP_SYNC` (or every `RESIN_STEP_SYNC_EVERY` calls), wait until the
    /// stream has done it -- through the bounded wait (record SYNC_SLOT, poll to the deadline), never
    /// an unbounded block: repro5's `RESIN_STEP_SYNC=collective` left every rank in a synStreamSynchronize
    /// with no deadline and no diag.
    fn done(&mut self, kind: u8, result: Result<(), String>) -> Result<(), String> {
        result?;
        self.calls += 1;
        let d = self.debug;
        if sync_selects_a_sync(d.sync_after) & kind != 0
            || (d.every > 0 && self.calls.is_multiple_of(d.every))
        {
            self.glue.record(SYNC_SLOT)?;
            self.glue.wait(SYNC_SLOT, 0)?;
        }
        Ok(())
    }
}

impl Stream for CardStream<'_> {
    fn launch(&mut self, recipe: i32, slots: &[c_int], addresses: &[u64]) -> Result<(), String> {
        debug_assert_eq!(slots.len(), addresses.len());
        if !slots.is_empty() {
            let count = c_int::try_from(slots.len()).map_err(|_| "too many bindings".to_owned())?;
            // SAFETY: both arrays hold `count` entries; the addresses are valid by `CardStream::new`.
            let status = unsafe {
                (self.glue.bind_slots)(recipe, slots.as_ptr(), addresses.as_ptr(), count)
            };
            self.check(status, || format!("bindings of recipe {recipe}"))?;
        }
        // SAFETY: the recipe is valid by `CardStream::new`.
        let t0 = if self.debug.prof { Some(std::time::Instant::now()) } else { None };
        let status = unsafe { (self.glue.launch)(recipe) };
        self.check(status, || format!("launch of recipe {recipe}"))?;
        if let Some(t0) = t0 {
            // the sync waits for this (and only this, since the stream is empty before t0) launch: the device time
            self.glue.sync()?;
            prof_line(recipe, t0.elapsed().as_secs_f64() * 1e6);
        }
        if self.debug.recipes.contains(&recipe) {
            self.glue.sync()?;
        }
        self.done(SYNC_LAUNCH, Ok(()))
    }

    fn all_gather(&mut self, send: u64, recv: u64, count: u64, bf16: bool) -> Result<(), String> {
        self.fence(1)?;
        // SAFETY: device addresses, valid by `CardStream::new`.
        let status = unsafe { (self.glue.allgather)(send, recv, count, c_int::from(bf16)) };
        self.check(status, || "allgather".to_owned())?;
        self.fence(2)?;
        // THE COLLECTIVE IS NOT WAITED FOR HERE, BY DESIGN (upstream's shape): the step's own end event waits for
        // everything the stream holds, and the bounded step wait names the recipe, the run and the collective
        // ordinal if it never completes. A wait per collective serialised the host against the device: measured
        // 13.6 ms of a 19.9 ms decode step at bs1, 81 x ~168 us, with `ccl_kernel` 0.0 at every gate (the host
        // arriving after the device was already done). `sync_selects_a_sync` masks SYNC_COLLECTIVE, so this
        // `done` is a no-op on the stream and only counts the call.
        self.done(SYNC_COLLECTIVE, Ok(()))
    }

    fn all_reduce(&mut self, address: u64, count: u64, bf16: bool) -> Result<(), String> {
        self.fence(1)?;
        // SAFETY: a device address, valid by `CardStream::new`.
        let status = unsafe { (self.glue.allreduce)(address, address, count, c_int::from(bf16)) };
        self.check(status, || "allreduce".to_owned())?;
        self.fence(2)?;
        self.done(SYNC_COLLECTIVE, Ok(()))
    }

    fn reduce_scatter(&mut self, send: u64, recv: u64, count: u64, bf16: bool) -> Result<(), String> {
        self.fence(1)?;
        // SAFETY: device addresses, valid by `CardStream::new`.
        let status = unsafe { (self.glue.reduce_scatter)(send, recv, count, c_int::from(bf16)) };
        self.check(status, || "reduce_scatter".to_owned())?;
        self.fence(2)?;
        self.done(SYNC_COLLECTIVE, Ok(()))
    }

    fn broadcast(&mut self, send: u64, recv: u64, count: u64, bf16: bool, root: u32) -> Result<(), String> {
        self.fence(1)?;
        // SAFETY: device addresses, valid by `CardStream::new`.
        let status = unsafe {
            (self.glue.broadcast)(send, recv, count, c_int::from(bf16), c_int::try_from(root).unwrap_or(0))
        };
        self.check(status, || "broadcast".to_owned())?;
        self.fence(2)?;
        self.done(SYNC_COLLECTIVE, Ok(()))
    }

    fn site(&mut self, name: &str) -> Result<(), String> {
        // The runtime COPIES the name into its own fixed buffer: this `&str` does not outlive the call.
        let c = std::ffi::CString::new(name).map_err(|_| "a section name with a NUL byte".to_owned())?;
        // SAFETY: a NUL-terminated string, valid for the call.
        let status = unsafe { (self.glue.site)(c.as_ptr()) };
        self.check(status, || format!("site {name}"))
    }

    fn flush_tail(&mut self) -> Result<(), String> {
        // THE FLUSH: submit the burst's accumulated collective work items. One call, no wait, and the runtime skips it
        // silently when the driver exports no flush. `RESIN_STEP_TAIL_FLUSH=0` turns it OFF for the A/B arm.
        if self.debug.tail_flush {
            // SAFETY: no arguments; the runtime owns the stream.
            let status = unsafe { (self.glue.ccl_flush)() };
            self.check(status, || "collective flush".to_owned())?;
        }
        // THE DETECTION, opt-in: a bounded wait HERE names a lost completion at the tail, where it happened, instead
        // of at the step's end event 60 s later. Off by default because it costs one wait a step.
        if self.debug.flush_wait {
            self.glue.record(FENCE_SLOT)?;
            self.glue.wait(FENCE_SLOT, 0)?;
        }
        Ok(())
    }

    fn tail_collective(&mut self) -> Result<(), String> {
        // A REAL COLLECTIVE AFTER THE TAIL: one element, f32, summed in place on a per-context scratch buffer. Every
        // rank issues it in the same order (they walk the same program), and the runtime counts it as
        // `tail_all_reduce`, so the cross-rank discriminator is unaffected. `RESIN_STEP_TAIL_COLLECTIVE=0` turns it off.
        if self.debug.tail_collective {
            // SAFETY: no arguments; the runtime owns the stream and the scratch buffer.
            let status = unsafe { (self.glue.ccl_tail)() };
            self.check(status, || "tail collective".to_owned())?;
        }
        Ok(())
    }

    fn copy(&mut self, dst: u64, src: u64, bytes: u64) -> Result<(), String> {
        // SAFETY: device addresses, valid by `CardStream::new`.
        let status = unsafe { (self.glue.copy)(dst, src, bytes) };
        self.done(SYNC_COPY, self.check(status, || "device copy".to_owned()))
    }

    fn copy_multi(&mut self, src: &[u64], bytes: &[u64], dst: &[u64]) -> Result<(), String> {
        if src.len() != bytes.len() || src.len() != dst.len() {
            return Err("device copies with unequal lists".to_owned());
        }
        // SAFETY: three arrays of `src.len()` device addresses and sizes, valid by `CardStream::new`.
        let status = unsafe {
            (self.glue.copy_multi)(src.as_ptr(), bytes.as_ptr(), dst.as_ptr(), src.len() as u64)
        };
        self.done(SYNC_COPY, self.check(status, || "device copies".to_owned()))
    }

    fn upload(&mut self, dst: u64, host: u64, bytes: u64) -> Result<(), String> {
        // SAFETY: pinned host memory of `bytes`, alive until the copy is done, by `CardStream::new`.
        let status = unsafe { (self.glue.upload)(dst, host as *const c_void, bytes) };
        self.done(SYNC_COPY, self.check(status, || "upload".to_owned()))
    }

    fn upload_ring(&mut self, dst: u64, host: u64, bytes: u64) -> Result<(), String> {
        // SAFETY: host memory of `bytes`, read before the call returns, by `CardStream::new`.
        let status = unsafe { (self.glue.upload_ring)(dst, host as *const c_void, bytes) };
        self.done(SYNC_COPY, self.check(status, || "ring upload".to_owned()))
    }

    fn download(&mut self, host: u64, src: u64, bytes: u64) -> Result<(), String> {
        // SAFETY: pinned host memory of `bytes`, alive until the copy is done, by `CardStream::new`.
        let status = unsafe { (self.glue.download)(host as *mut c_void, src, bytes) };
        self.done(SYNC_COPY, self.check(status, || "download".to_owned()))
    }

    fn memset(&mut self, dst: u64, value: u32, count: u64) -> Result<(), String> {
        // SAFETY: a device address with room for `count` words, by `CardStream::new`.
        let status = unsafe { (self.glue.memset32)(dst, value, count) };
        self.done(SYNC_COPY, self.check(status, || "memset".to_owned()))
    }

    fn record(&mut self, slot: i32) -> Result<(), String> {
        // SAFETY: the runtime checks the slot.
        let status = unsafe { (self.glue.record)(slot) };
        self.check(status, || format!("record of event {slot}"))
    }
}

/// A failed run: the message, and how many calls the stream took before it. A run that failed after a call
/// may have changed device state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunError {
    pub message: String,
    pub issued: usize,
}

impl fmt::Display for RunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} (after {} stream calls)",
            self.message, self.issued
        )
    }
}

impl std::error::Error for RunError {}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub ops: Vec<Op>,
}

/// A built program: made by `Builder`, which checks it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Program {
    registers: usize,
    sections: Vec<Section>,
}

impl Program {
    /// The number of registers a run must give.
    pub fn registers(&self) -> usize {
        self.registers
    }

    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    pub fn section(&self, name: &str) -> Option<usize> {
        self.sections
            .iter()
            .position(|section| section.name == name)
    }

    /// Whether a section makes no collective, on any path. Sections that read results after a step (a
    /// harvest) must not, so that a rank never waits on a collective that another rank skipped.
    pub fn collective_free(&self, section: usize) -> bool {
        !self.sections[section].ops.iter().any(Op::has_collective)
    }

    /// Make the calls of `sections`, in that order, on `stream`. Returns the number of calls made.
    pub fn run<S: Stream>(
        &self,
        sections: &[usize],
        registers: &[u64],
        stream: &mut S,
    ) -> Result<usize, RunError> {
        let steps: Vec<(&Program, usize)> =
            sections.iter().map(|&section| (self, section)).collect();
        run_sequence(&steps, registers, stream)
    }

    /// The calls that `run` makes, recorded.
    pub fn calls(&self, sections: &[usize], registers: &[u64]) -> Result<Vec<Call>, RunError> {
        let mut recorder = Recorder::default();
        self.run(sections, registers, &mut recorder)?;
        Ok(recorder.calls)
    }
}

/// Make the calls of several programs' sections in order, with one register array. Returns the number of calls.
///
/// With `RESIN_STEP_OP_PROF=1` this also prints one `[stepop]` line for the walk (see [`OpTimes`]); off, the only
/// cost is the `debug()` read here and one bool test per op.
pub fn run_sequence<S: Stream>(
    steps: &[(&Program, usize)],
    registers: &[u64],
    stream: &mut S,
) -> Result<usize, RunError> {
    let prof = debug().op_prof;
    let (issued, times, walk_ns) = walk_sequence(steps, registers, stream, prof)?;
    if prof {
        op_prof_line(&times, walk_ns, issued);
    }
    Ok(issued)
}

/// The walk `run_sequence` makes, with the per-kind accumulation RETURNED rather than printed, and the walk's own
/// duration. `prof` off makes it the plain walk: no clock read, no count, and `walk_ns` 0 -- so a test can hold the
/// two arms against each other and the off arm is provably free.
fn walk_sequence<S: Stream>(
    steps: &[(&Program, usize)],
    registers: &[u64],
    stream: &mut S,
    prof: bool,
) -> Result<(usize, OpTimes, u64), RunError> {
    let started = if prof {
        Some(std::time::Instant::now())
    } else {
        None
    };
    for &(program, section) in steps {
        if registers.len() < program.registers {
            return Err(RunError {
                message: format!(
                    "{} registers for a program of {}",
                    registers.len(),
                    program.registers
                ),
                issued: 0,
            });
        }
        if section >= program.sections.len() {
            return Err(RunError {
                message: format!("section {section} of {}", program.sections.len()),
                issued: 0,
            });
        }
    }
    let mut walk = Walk {
        registers,
        stream,
        saw_collective: false,
        slots: Vec::new(),
        addresses: Vec::new(),
        issued: 0,
        prof,
        times: OpTimes::default(),
    };
    for &(program, section) in steps {
        // WHERE THE HOST IS, once per section, before its ops: the step wait's deadline line names it. The gate used
        // to carry the layer on every collective ("layer 36: collective gate after all_gather"); with the gate gone
        // this is the one store a section costs, and the line still says which layer.
        let name = &program.sections[section].name;
        walk.stream.site(name).map_err(|message| RunError {
            message: format!("{name}: {message}"),
            issued: walk.issued,
        })?;
        walk.ops(&program.sections[section].ops)
            .map_err(|message| RunError {
                message: format!("{}: {message}", program.sections[section].name),
                issued: walk.issued,
            })?;
    }
    // THE TAIL OF THE BURST. A run that issued any collective ends with a flush, so its last collective is submitted
    // rather than left waiting for the next one -- the wedge is always at that collective, on every rank measured. A
    // run with no collective pays one bool test.
    if walk.saw_collective {
        walk.stream.flush_tail().map_err(|message| RunError {
            message: format!("flush: {message}"),
            issued: walk.issued,
        })?;
        // AND A REAL OP AFTER THE TAIL, so the collective that used to be last is second to last.
        walk.stream.tail_collective().map_err(|message| RunError {
            message: format!("tail collective: {message}"),
            issued: walk.issued,
        })?;
    }
    let walk_ns = match started {
        Some(started) => u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
        None => 0,
    };
    Ok((walk.issued, walk.times, walk_ns))
}

struct Walk<'a, S: Stream> {
    registers: &'a [u64],
    stream: &'a mut S,
    /// whether any collective was issued in this walk: the flush at the end is for a burst that had one
    saw_collective: bool,
    /// a launch's fixed and step bindings together
    slots: Vec<c_int>,
    addresses: Vec<u64>,
    issued: usize,
    /// `RESIN_STEP_OP_PROF`, read once for the whole walk by `walk_sequence`: one bool test per op when off.
    prof: bool,
    times: OpTimes,
}

impl<S: Stream> Walk<'_, S> {
    /// Add one op's elapsed time to its kind's bucket. A no-op when the timer is off, where `t0` is `None` -- so
    /// the off path is the branch that decided `t0` and this inlined test, and nothing else.
    #[inline]
    fn count(&mut self, kind: OpKind, t0: Option<std::time::Instant>) {
        if let Some(t0) = t0 {
            self.times.add(
                kind,
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }

    fn ops(&mut self, ops: &[Op]) -> Result<(), String> {
        ops.iter().try_for_each(|op| self.op(op))
    }

    fn op(&mut self, op: &Op) -> Result<(), String> {
        if op.is_collective() {
            self.saw_collective = true;
        }
        // THE TIMER, AND WHAT IT COSTS WHEN OFF: one bool test. When on, one `Instant::now()` pair per op; the
        // line reports the op count, so the perturbation is (2 x the clock's cost x that count) and is checkable
        // rather than asserted. Nothing here reorders an op, adds a stream call, or touches the walk's meaning.
        let t0 = if self.prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let registers = self.registers;
        let value = |operand: &Operand| operand.value(registers);
        match op {
            Op::Launch(launch) => {
                if launch.dynamic.is_empty() {
                    self.stream
                        .launch(launch.recipe, &launch.slots, &launch.addresses)?;
                } else {
                    self.slots.clear();
                    self.addresses.clear();
                    self.slots.extend_from_slice(&launch.slots);
                    self.addresses.extend_from_slice(&launch.addresses);
                    for (slot, address) in &launch.dynamic {
                        self.slots.push(*slot);
                        self.addresses.push(value(address)?);
                    }
                    self.stream
                        .launch(launch.recipe, &self.slots, &self.addresses)?;
                }
            }
            Op::AllGather {
                send,
                recv,
                count,
                bf16,
            } => self
                .stream
                .all_gather(value(send)?, value(recv)?, value(count)?, *bf16)?,
            Op::AllReduce {
                address,
                count,
                bf16,
            } => self
                .stream
                .all_reduce(value(address)?, value(count)?, *bf16)?,
            Op::ReduceScatter {
                send,
                recv,
                count,
                bf16,
            } => self
                .stream
                .reduce_scatter(value(send)?, value(recv)?, value(count)?, *bf16)?,
            Op::Broadcast {
                send,
                recv,
                count,
                bf16,
                root,
            } => self
                .stream
                .broadcast(value(send)?, value(recv)?, value(count)?, *bf16, *root)?,
            Op::Copy { dst, src, bytes } => {
                self.stream.copy(value(dst)?, value(src)?, value(bytes)?)?
            }
            Op::CopyMulti { src, bytes, dst } => {
                let src: Result<Vec<u64>, String> = src.iter().map(|o| value(o)).collect();
                let bytes: Result<Vec<u64>, String> = bytes.iter().map(|o| value(o)).collect();
                let dst: Result<Vec<u64>, String> = dst.iter().map(|o| value(o)).collect();
                self.stream.copy_multi(&src?, &bytes?, &dst?)?
            }
            Op::Upload { dst, host, bytes } => {
                self.stream
                    .upload(value(dst)?, value(host)?, value(bytes)?)?
            }
            Op::UploadRing { dst, host, bytes } => {
                self.stream
                    .upload_ring(value(dst)?, value(host)?, value(bytes)?)?
            }
            Op::Download { host, src, bytes } => {
                self.stream
                    .download(value(host)?, value(src)?, value(bytes)?)?
            }
            Op::Memset {
                dst,
                value: word,
                count,
            } => self.stream.memset(value(dst)?, *word, value(count)?)?,
            Op::Record { slot } => self.stream.record(*slot)?,
            Op::Take { register, ops } => {
                let count = registers[usize::from(*register)];
                let taken = usize::try_from(count)
                    .ok()
                    .and_then(|count| ops.get(..count))
                    .ok_or_else(|| {
                        format!("register {register} takes {count} ops of {}", ops.len())
                    })?;
                // THE RESOLUTION IS THIS OP'S TIME; the ops inside it are walked by `self.ops` and time
                // themselves, so `control` never contains another bucket.
                self.count(OpKind::Control, t0);
                return self.ops(taken);
            }
            Op::Select { keys, table, arms } => {
                let mut index = 0u64;
                for &(register, radix) in keys {
                    let key = registers[usize::from(register)];
                    if key >= radix {
                        return Err(format!("register {register} is {key}, not below {radix}"));
                    }
                    // below the table length, which the builder checked
                    index = index * radix + key;
                }
                let arm = table[index as usize];
                let arm = usize::try_from(arm).map_err(|_| {
                    let values: Vec<u64> = keys
                        .iter()
                        .map(|&(register, _)| registers[usize::from(register)])
                        .collect();
                    format!("no arm for key values {values:?}")
                })?;
                self.count(OpKind::Control, t0);
                return self.ops(&arms[arm]);
            }
        }
        self.count(op.kind(), t0);
        self.issued += 1;
        Ok(())
    }
}

enum Frame {
    Take {
        register: Register,
        ops: Vec<Op>,
    },
    /// ops go to the last arm
    Select {
        keys: Vec<(Register, u64)>,
        table: Vec<i32>,
        arms: Vec<Vec<Op>>,
    },
}

/// Builds a program one op at a time, the way a Python builder walks a model step: `section`, then ops, with
/// `take` or `select` (and `arm` for each arm) opening a nested list that `end` closes. Every op is checked as it
/// is added.
pub struct Builder {
    registers: usize,
    sections: Vec<Section>,
    open: Vec<Frame>,
}

impl Builder {
    pub fn new(registers: usize) -> Self {
        Self {
            registers,
            sections: Vec::new(),
            open: Vec::new(),
        }
    }

    /// Start a section; the ops that follow go in it.
    pub fn section(&mut self, name: &str) -> Result<usize, String> {
        if !self.open.is_empty() {
            return Err(format!(
                "section {name} starts inside an open take or select"
            ));
        }
        if self.sections.iter().any(|section| section.name == name) {
            return Err(format!("two sections named {name}"));
        }
        self.sections.push(Section {
            name: name.to_owned(),
            ops: Vec::new(),
        });
        Ok(self.sections.len() - 1)
    }

    pub fn push(&mut self, op: Op) -> Result<(), String> {
        let in_take = self
            .open
            .iter()
            .any(|frame| matches!(frame, Frame::Take { .. }));
        self.check(&op, in_take)?;
        self.target()?.push(op);
        Ok(())
    }

    /// Open a list of ops of which a step makes the first `registers[register]`.
    pub fn take(&mut self, register: Register) -> Result<(), String> {
        self.check_register(register)?;
        self.target()?;
        self.open.push(Frame::Take {
            register,
            ops: Vec::new(),
        });
        Ok(())
    }

    /// Open a choice of arms by `table` over the key registers (see `Op::Select`); `arm` starts each arm.
    pub fn select(&mut self, keys: Vec<(Register, u64)>, table: Vec<i32>) -> Result<(), String> {
        self.check_keys(&keys, &table)?;
        self.target()?;
        self.open.push(Frame::Select {
            keys,
            table,
            arms: Vec::new(),
        });
        Ok(())
    }

    /// Start the next arm of the open select; returns its number.
    pub fn arm(&mut self) -> Result<usize, String> {
        match self.open.last_mut() {
            Some(Frame::Select { arms, .. }) => {
                arms.push(Vec::new());
                Ok(arms.len() - 1)
            }
            _ => Err("an arm outside a select".to_owned()),
        }
    }

    /// Close the innermost open take or select.
    pub fn end(&mut self) -> Result<(), String> {
        let op = match self.open.pop() {
            None => return Err("end without an open take or select".to_owned()),
            Some(Frame::Take { register, ops }) => Op::Take { register, ops },
            Some(Frame::Select { keys, table, arms }) => {
                if let Some(arm) = table
                    .iter()
                    .find(|&&arm| arm >= 0 && arm as usize >= arms.len())
                {
                    return Err(format!("a select table names arm {arm} of {}", arms.len()));
                }
                Op::Select { keys, table, arms }
            }
        };
        // the target was there when the take or select opened
        self.target()?.push(op);
        Ok(())
    }

    /// The program built so far; the builder is then empty. On an error the builder is unchanged.
    pub fn finish(&mut self) -> Result<Program, String> {
        if !self.open.is_empty() {
            return Err(format!("{} takes or selects not ended", self.open.len()));
        }
        Ok(Program {
            registers: self.registers,
            sections: std::mem::take(&mut self.sections),
        })
    }

    fn target(&mut self) -> Result<&mut Vec<Op>, String> {
        match self.open.last_mut() {
            Some(Frame::Take { ops, .. }) => Ok(ops),
            Some(Frame::Select { arms, .. }) => arms
                .last_mut()
                .ok_or_else(|| "an op in a select before its first arm".to_owned()),
            None => self
                .sections
                .last_mut()
                .map(|section| &mut section.ops)
                .ok_or_else(|| "an op before the first section".to_owned()),
        }
    }

    fn check_register(&self, register: Register) -> Result<(), String> {
        if usize::from(register) < self.registers {
            Ok(())
        } else {
            Err(format!("register {register} of {}", self.registers))
        }
    }

    fn check_keys(&self, keys: &[(Register, u64)], table: &[i32]) -> Result<(), String> {
        let mut size = 1u64;
        for &(register, radix) in keys {
            self.check_register(register)?;
            if radix == 0 {
                return Err(format!("register {register} has a radix of 0"));
            }
            size = size
                .checked_mul(radix)
                .ok_or_else(|| "a select table too large".to_owned())?;
        }
        if size != table.len() as u64 {
            return Err(format!(
                "a select table of {} entries for {size} key values",
                table.len()
            ));
        }
        if let Some(arm) = table.iter().find(|&&arm| arm < -1) {
            return Err(format!("a select table entry of {arm}"));
        }
        Ok(())
    }

    fn check(&self, op: &Op, in_take: bool) -> Result<(), String> {
        if in_take && op.is_collective() {
            return Err(
                "a collective inside a take: every rank must make the same collectives".to_owned(),
            );
        }
        let operands: Vec<Operand> = match op {
            Op::Launch(launch) => {
                if launch.slots.len() != launch.addresses.len() {
                    return Err(format!(
                        "recipe {}: {} slots and {} addresses",
                        launch.recipe,
                        launch.slots.len(),
                        launch.addresses.len()
                    ));
                }
                launch.dynamic.iter().map(|&(_, address)| address).collect()
            }
            Op::AllGather {
                send, recv, count, ..
            } => vec![*send, *recv, *count],
            Op::AllReduce { address, count, .. } => vec![*address, *count],
            Op::ReduceScatter {
                send, recv, count, ..
            } => vec![*send, *recv, *count],
            Op::Broadcast {
                send, recv, count, ..
            } => vec![*send, *recv, *count],
            Op::Copy { dst, src, bytes } => vec![*dst, *src, *bytes],
            Op::CopyMulti { src, bytes, dst } => {
                if src.len() != bytes.len() || src.len() != dst.len() {
                    return Err("device copies with unequal lists".to_owned());
                }
                Vec::new()
            }
            Op::Upload { dst, host, bytes } | Op::UploadRing { dst, host, bytes } => {
                vec![*dst, *host, *bytes]
            }
            Op::Download { host, src, bytes } => vec![*host, *src, *bytes],
            Op::Memset { dst, count, .. } => vec![*dst, *count],
            Op::Record { .. } => Vec::new(),
            Op::Take { register, ops } => {
                self.check_register(*register)?;
                return ops.iter().try_for_each(|op| self.check(op, true));
            }
            Op::Select { keys, table, arms } => {
                self.check_keys(keys, table)?;
                if let Some(arm) = table
                    .iter()
                    .find(|&&arm| arm >= 0 && arm as usize >= arms.len())
                {
                    return Err(format!("a select table names arm {arm} of {}", arms.len()));
                }
                return arms
                    .iter()
                    .flatten()
                    .try_for_each(|op| self.check(op, in_take));
            }
        };
        operands
            .into_iter()
            .filter_map(Operand::register)
            .try_for_each(|register| self.check_register(register))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scaled(base: u64, register: Register, scale: u64) -> Operand {
        Operand::Scaled {
            base,
            register,
            scale,
        }
    }

    fn launch(recipe: i32) -> Op {
        Op::Launch(Launch::new(recipe))
    }

    fn recipes(calls: &[Call]) -> Vec<i32> {
        calls
            .iter()
            .filter_map(|call| match call {
                Call::Launch { recipe, .. } => Some(*recipe),
                _ => None,
            })
            .collect()
    }

    fn one_section(registers: usize, build: impl FnOnce(&mut Builder)) -> Program {
        let mut builder = Builder::new(registers);
        builder.section("step").unwrap();
        build(&mut builder);
        builder.finish().unwrap()
    }

    #[test]
    fn operands_read_the_registers() {
        let program = one_section(2, |b| {
            b.push(Op::Copy {
                dst: scaled(1000, 0, 64),
                src: 7.into(),
                bytes: scaled(0, 1, 2),
            })
            .unwrap();
        });
        let calls = program.calls(&[0], &[3, 5]).unwrap();
        assert_eq!(
            calls,
            [Call::Copy {
                dst: 1000 + 3 * 64,
                src: 7,
                bytes: 10
            }]
        );
        let error = program.calls(&[0], &[u64::MAX, 1]).unwrap_err();
        assert!(error.message.contains("overflows"), "{error}");
        assert_eq!(error.issued, 0);
    }

    #[test]
    fn step_bindings_follow_the_fixed_ones_and_the_last_one_wins() {
        let program = one_section(1, |b| {
            b.push(Op::Launch(
                Launch::new(4)
                    .bind(0, 100)
                    .bind(1, 101)
                    .bind_dynamic(1, scaled(2000, 0, 8))
                    .bind_dynamic(2, 9.into()),
            ))
            .unwrap();
        });
        let calls = program.calls(&[0], &[3]).unwrap();
        assert_eq!(
            calls,
            [Call::Launch {
                recipe: 4,
                binds: vec![(0, 100), (1, 101), (1, 2024), (2, 9)]
            }]
        );
    }

    #[test]
    fn a_take_makes_the_first_n_ops() {
        let program = one_section(1, |b| {
            b.push(launch(1)).unwrap();
            b.take(0).unwrap();
            for recipe in 10..13 {
                b.push(launch(recipe)).unwrap();
            }
            b.end().unwrap();
            b.push(launch(2)).unwrap();
        });
        for n in 0..=3 {
            let calls = program.calls(&[0], &[n]).unwrap();
            let expected: Vec<i32> = [1]
                .into_iter()
                .chain(10..10 + n as i32)
                .chain([2])
                .collect();
            assert_eq!(recipes(&calls), expected);
        }
        let error = program.calls(&[0], &[4]).unwrap_err();
        assert_eq!(error.issued, 1, "the first launch was made: {error}");
        assert!(error.message.contains("takes 4 ops of 3"), "{error}");
    }

    #[test]
    fn a_select_makes_the_arm_its_table_names() {
        // keys (r0 below 2, r1 below 3): index = r0 * 3 + r1
        let table = vec![0, 1, 1, 2, -1, 0];
        let program = one_section(2, |b| {
            b.select(vec![(0, 2), (1, 3)], table.clone()).unwrap();
            for recipe in [10, 20, 30] {
                b.arm().unwrap();
                b.push(launch(recipe)).unwrap();
            }
            b.end().unwrap();
        });
        for r0 in 0..2u64 {
            for r1 in 0..3u64 {
                let arm = table[(r0 * 3 + r1) as usize];
                let result = program.calls(&[0], &[r0, r1]);
                if arm < 0 {
                    assert!(result.unwrap_err().message.contains("no arm"));
                } else {
                    assert_eq!(recipes(&result.unwrap()), [10 * (arm + 1)]);
                }
            }
        }
        assert!(
            program
                .calls(&[0], &[2, 0])
                .unwrap_err()
                .message
                .contains("not below 2")
        );
    }

    /// `RESIN_STEP_SYNC`: the kinds that still select a stream sync in `done`. A collective is not waited for on
    /// the stream at all -- the step's own end event is the wait (the per-collective gate is gone, upstream's
    /// shape) -- so `collective` selects none however it is spelled, `all` included, and a copy or launch still
    /// does. The unbounded `synStreamSynchronize` this replaces was where repro5 left every rank with no deadline
    /// and no diag.
    #[test]
    fn step_sync_collective_selects_no_stream_sync_because_the_step_wait_is_the_wait() {
        assert_eq!(sync_selects_a_sync(SYNC_LAUNCH), SYNC_LAUNCH);
        assert_eq!(sync_selects_a_sync(SYNC_COPY), SYNC_COPY);
        assert_eq!(
            sync_selects_a_sync(SYNC_COLLECTIVE),
            0,
            "a collective is not waited for on the stream: the step's end event is the wait"
        );
        assert_eq!(
            sync_selects_a_sync(SYNC_LAUNCH | SYNC_COLLECTIVE | SYNC_COPY),
            SYNC_LAUNCH | SYNC_COPY,
            "`all` still syncs copies and launches, never a collective twice"
        );
        assert_eq!(sync_selects_a_sync(0), 0);
    }

    /// NO CALL SITS BETWEEN A COLLECTIVE AND THE NEXT LAUNCH. The gate used to be recorded there -- a bounded
    /// wait per collective -- and it cost 13.6 ms of a 19.9 ms decode step at bs1 (81 x ~168 us, `ccl_kernel` 0.0
    /// at every gate: the host arriving after the device was already done). Upstream's shape is fire-and-forget on
    /// the stream, with the step's own end event as the wait. This test is the inverted one: it FAILS on the gated
    /// code (a `Call::Gate` sits between the collective and the next launch) and passes on the ungated form.
    #[test]
    fn no_call_sits_between_a_collective_and_the_next_launch() {
        let reduce = Op::AllReduce {
            address: 1.into(),
            count: 2.into(),
            bf16: false,
        };
        let gather = Op::AllGather {
            send: 1.into(),
            recv: 2.into(),
            count: 4.into(),
            bf16: true,
        };
        let program = one_section(1, |b| {
            b.push(launch(1)).unwrap();
            b.push(gather).unwrap();
            b.push(reduce.clone()).unwrap();
            b.push(launch(2)).unwrap();
            b.push(reduce).unwrap();
        });
        let mut recorder = Recorder::default();
        program.run(&[0], &[0], &mut recorder).unwrap();
        let kinds: Vec<&str> = recorder
            .calls
            .iter()
            .filter_map(|call| match call {
                Call::AllGather { .. } => Some("all_gather"),
                Call::AllReduce { .. } => Some("all_reduce"),
                Call::Launch { .. } => Some("launch"),
                _ => None,
            })
            .collect();
        // the shape: a collective is followed by the next collective or the next launch, never by a wait
        assert_eq!(
            kinds,
            ["launch", "all_gather", "all_reduce", "launch", "all_reduce"],
            "a call was recorded between a collective and the next launch: the gate is back"
        );
        // the count the runtime logs is one per collective, unchanged by the removal
        assert_eq!(recorder.collectives(), 3);
    }

    /// The per-step collective index the host logs on every rank (`rg_ccl_count`): equal across
    /// ranks that ran the same path, and the thing that differs when they did not. A rank that
    /// takes another arm of a select makes another set of collectives, and the count is where it
    /// shows -- the hang discriminator (equal at the stall: device fault; different: divergence).
    #[test]
    fn the_collective_count_is_the_same_on_agreeing_ranks_and_differs_on_a_diverged_one() {
        let reduce = Op::AllReduce {
            address: 1.into(),
            count: 2.into(),
            bf16: false,
        };
        let gather = Op::AllGather {
            send: 1.into(),
            recv: 2.into(),
            count: 4.into(),
            bf16: true,
        };
        // keys (r0 below 2): arm 0 gathers then reduces (2 collectives), arm 1 only reduces (1)
        let program = one_section(1, |b| {
            b.push(launch(1)).unwrap();
            b.select(vec![(0, 2)], vec![0, 1]).unwrap();
            b.arm().unwrap();
            b.push(gather).unwrap();
            b.push(reduce.clone()).unwrap();
            b.arm().unwrap();
            b.push(reduce).unwrap();
            b.end().unwrap();
            b.push(launch(2)).unwrap();
        });
        let count = |r0: u64| {
            let mut recorder = Recorder::default();
            program.run(&[0], &[r0], &mut recorder).unwrap();
            recorder.collectives()
        };
        // Two ranks on the same path: the same number, as the host log line must show.
        assert_eq!(count(0), count(0));
        assert_eq!(count(1), count(1));
        assert_eq!(count(0), 2, "arm 0 gathers and then reduces");
        assert_eq!(count(1), 1, "arm 1 only reduces");
        // A rank that read the key differently: the counts part, and the gap is the arm's gather.
        assert_ne!(count(0), count(1));
    }

    #[test]
    fn a_collective_inside_a_take_is_refused() {
        let reduce = Op::AllReduce {
            address: 1.into(),
            count: 2.into(),
            bf16: false,
        };
        let mut builder = Builder::new(2);
        builder.section("step").unwrap();
        builder.take(0).unwrap();
        assert!(
            builder
                .push(reduce.clone())
                .unwrap_err()
                .contains("collective")
        );
        // nor in a select inside the take
        builder.select(vec![(1, 1)], vec![0]).unwrap();
        builder.arm().unwrap();
        assert!(
            builder
                .push(reduce.clone())
                .unwrap_err()
                .contains("collective")
        );
        builder.end().unwrap();
        builder.end().unwrap();
        // nor in a take pushed whole
        let take = Op::Take {
            register: 0,
            ops: vec![reduce.clone()],
        };
        assert!(builder.push(take).unwrap_err().contains("collective"));
        // a collective in a select arm outside a take is allowed: every rank has the same key values
        builder.select(vec![(1, 1)], vec![0]).unwrap();
        builder.arm().unwrap();
        builder.push(reduce).unwrap();
        builder.end().unwrap();
        builder.finish().unwrap();
    }

    #[test]
    fn the_builder_checks_what_it_is_given() {
        let mut builder = Builder::new(1);
        assert!(
            builder
                .push(launch(1))
                .unwrap_err()
                .contains("before the first section")
        );
        builder.section("a").unwrap();
        assert!(builder.section("a").unwrap_err().contains("two sections"));
        assert!(builder.take(1).unwrap_err().contains("register 1 of 1"));
        let copy = Op::Copy {
            dst: scaled(0, 3, 1),
            src: 0.into(),
            bytes: 1.into(),
        };
        assert!(builder.push(copy).unwrap_err().contains("register 3"));
        let mut uneven = Launch::new(1).bind(0, 1);
        uneven.slots.push(1);
        assert!(
            builder
                .push(Op::Launch(uneven))
                .unwrap_err()
                .contains("2 slots and 1 addresses")
        );
        assert!(
            builder
                .select(vec![(0, 2)], vec![0])
                .unwrap_err()
                .contains("1 entries for 2")
        );
        assert!(
            builder
                .select(vec![(0, 0)], vec![])
                .unwrap_err()
                .contains("radix of 0")
        );
        assert!(
            builder
                .select(vec![(0, 1)], vec![-2])
                .unwrap_err()
                .contains("entry of -2")
        );
        builder.select(vec![(0, 2)], vec![0, 1]).unwrap();
        assert!(
            builder
                .push(launch(1))
                .unwrap_err()
                .contains("before its first arm")
        );
        builder.arm().unwrap();
        // the table names arm 1, which was never started
        assert!(builder.end().unwrap_err().contains("names arm 1 of 1"));
        assert!(
            builder.arm().is_err(),
            "the select is gone after a failed end"
        );
        assert!(builder.end().unwrap_err().contains("without an open"));
        builder.take(0).unwrap();
        assert!(builder.section("b").unwrap_err().contains("inside an open"));
        assert!(builder.finish().unwrap_err().contains("not ended"));
    }

    #[test]
    fn sections_and_programs_run_in_the_order_given() {
        let mut builder = Builder::new(1);
        let first = builder.section("first").unwrap();
        builder.push(launch(1)).unwrap();
        builder
            .push(Op::AllGather {
                send: 1.into(),
                recv: 2.into(),
                count: 3.into(),
                bf16: true,
            })
            .unwrap();
        let harvest = builder.section("harvest").unwrap();
        builder
            .push(Op::Download {
                host: 5.into(),
                src: 6.into(),
                bytes: scaled(0, 0, 4),
            })
            .unwrap();
        builder.push(Op::Record { slot: 3 }).unwrap();
        let a = builder.finish().unwrap();
        assert_eq!(a.section("harvest"), Some(harvest));
        assert!(!a.collective_free(first));
        assert!(a.collective_free(harvest));

        let b = one_section(0, |b| b.push(launch(9)).unwrap());
        let mut recorder = Recorder::default();
        let made =
            run_sequence(&[(&a, harvest), (&b, 0), (&a, first)], &[2], &mut recorder).unwrap();
        assert_eq!(made, 5);
        assert_eq!(
            recorder.calls,
            [
                Call::Download {
                    host: 5,
                    src: 6,
                    bytes: 8
                },
                Call::Record { slot: 3 },
                Call::Launch {
                    recipe: 9,
                    binds: vec![]
                },
                Call::Launch {
                    recipe: 1,
                    binds: vec![]
                },
                Call::AllGather {
                    send: 1,
                    recv: 2,
                    count: 3,
                    bf16: true
                },
            ]
        );
        let error = a.calls(&[first], &[]).unwrap_err();
        assert!(
            error.message.contains("0 registers for a program of 1"),
            "{error}"
        );
        assert!(
            a.calls(&[2], &[0])
                .unwrap_err()
                .message
                .contains("section 2 of 2")
        );
    }

    #[test]
    fn a_failed_call_reports_the_calls_made_before_it() {
        let program = one_section(0, |b| {
            for recipe in 0..4 {
                b.push(launch(recipe)).unwrap();
            }
        });
        let mut recorder = Recorder {
            fail_at: Some(2),
            ..Recorder::default()
        };
        let error = program.run(&[0], &[], &mut recorder).unwrap_err();
        assert_eq!(error.issued, 2);
        assert_eq!(error.message, "step: call 2 fails");
        assert_eq!(recipes(&recorder.calls), [0, 1]);
    }

    /// The DeepSeek decode index op that this program replaced (`Op::Index` of the DeepSeek-only program),
    /// written as a select over (sparse, cand, radix) whose arms take the index launches, makes the same
    /// launches for every count. `_decode_program` in deepseek_v41/model.py builds the same select.
    #[test]
    fn an_index_op_as_select_and_take_makes_the_ds41_launches() {
        use crate::ds41::Counts;

        /// The replaced op's launches between a launch (1) and an all-gather (-1): by candidates in a sparse
        /// step, else the first index launches and the all or radix selection. Err where it failed.
        fn reference(
            counts: &Counts,
            ratio: usize,
            ix: &[i32],
            ixc: Option<&[i32]>,
            sparse: Option<i32>,
            all: Option<i32>,
            radix: [Option<i32>; 2],
        ) -> Result<Vec<i32>, ()> {
            let mut out = vec![1];
            if let Some(ixc) = ixc.filter(|_| counts.sparse) {
                out.extend(ixc.get(..counts.ixc).ok_or(())?);
                out.push(sparse.ok_or(())?);
            } else {
                let ri = ratio - 1;
                out.extend(ix.get(..counts.ix[ri]).ok_or(())?);
                out.push(match all {
                    Some(all) if !counts.cand => all,
                    _ => radix[usize::from(counts.pfsel[ri])].ok_or(())?,
                });
            }
            out.push(-1);
            Ok(out)
        }

        // registers: 0 sparse, 1 cand, 2 ixc, 3 radix (ratio 1), 4 radix (ratio 2), 5 ix (ratio 1), 6 ix (ratio 2)
        fn as_select(
            ratio: usize,
            ix: &[i32],
            ixc: Option<&[i32]>,
            sparse: Option<i32>,
            all: Option<i32>,
            radix: [Option<i32>; 2],
        ) -> Program {
            let ri = ratio - 1;
            let mut arms: Vec<(Register, Vec<i32>, i32)> = Vec::new();
            let mut arm_of = |register: Register, launches: &[i32], select: i32| {
                arms.push((register, launches.to_vec(), select));
                arms.len() as i32 - 1
            };
            let sparse_arm = match (ixc, sparse) {
                (Some(ixc), Some(sparse)) => Some(arm_of(2, ixc, sparse)),
                _ => None,
            };
            let all_arm = all.map(|all| arm_of(5 + ri as Register, ix, all));
            let radix_arms =
                radix.map(|radix| radix.map(|radix| arm_of(5 + ri as Register, ix, radix)));
            let mut table = Vec::new();
            for s in 0..2 {
                for c in 0..2 {
                    for radix_arm in radix_arms {
                        let arm = if ixc.is_some() && s == 1 {
                            sparse_arm
                        } else if all.is_some() && c == 0 {
                            all_arm
                        } else {
                            radix_arm
                        };
                        table.push(arm.unwrap_or(-1));
                    }
                }
            }
            let mut builder = Builder::new(7);
            builder.section("layer").unwrap();
            builder.push(launch(1)).unwrap();
            builder
                .select(vec![(0, 2), (1, 2), (3 + ri as Register, 2)], table)
                .unwrap();
            for (register, launches, select) in arms {
                builder.arm().unwrap();
                builder.take(register).unwrap();
                for recipe in launches {
                    builder.push(launch(recipe)).unwrap();
                }
                builder.end().unwrap();
                builder.push(launch(select)).unwrap();
            }
            builder.end().unwrap();
            builder
                .push(Op::AllGather {
                    send: 1.into(),
                    recv: 2.into(),
                    count: 3.into(),
                    bf16: false,
                })
                .unwrap();
            builder.finish().unwrap()
        }

        let ix = [10, 11, 12];
        let ixc = [20, 21];
        let mut compared = 0;
        for ratio in [1, 2] {
            for with_ixc in [false, true] {
                for sparse in [None, Some(30)] {
                    for all in [None, Some(31)] {
                        for radix in [[Some(32), Some(33)], [Some(32), None], [None, Some(33)]] {
                            let select = as_select(
                                ratio,
                                &ix,
                                with_ixc.then_some(&ixc[..]),
                                sparse,
                                all,
                                radix,
                            );
                            for bits in 0..8u8 {
                                for n_ixc in 0..=3 {
                                    for n_ix in 0..=4 {
                                        // the other ratio's registers differ, so a wrong register read shows
                                        let counts = Counts {
                                            sparse: bits & 1 != 0,
                                            cand: bits & 2 != 0,
                                            ixc: n_ixc,
                                            pfsel: [bits & 4 != 0, bits & 4 == 0],
                                            ix: [n_ix, 4 - n_ix],
                                            ..Counts::default()
                                        };
                                        let registers = [
                                            u64::from(counts.sparse),
                                            u64::from(counts.cand),
                                            counts.ixc as u64,
                                            u64::from(counts.pfsel[0]),
                                            u64::from(counts.pfsel[1]),
                                            counts.ix[0] as u64,
                                            counts.ix[1] as u64,
                                        ];
                                        let expected = reference(
                                            &counts,
                                            ratio,
                                            &ix,
                                            with_ixc.then_some(&ixc[..]),
                                            sparse,
                                            all,
                                            radix,
                                        );
                                        let got = select.calls(&[0], &registers).map(|calls| {
                                            calls
                                                .iter()
                                                .map(|call| match call {
                                                    Call::Launch { recipe, .. } => *recipe,
                                                    _ => -1,
                                                })
                                                .filter(|r| *r != -2)
                                                .collect::<Vec<_>>()
                                        });
                                        match (expected, got) {
                                            (Ok(expected), Ok(got)) => {
                                                assert_eq!(expected, got, "{counts:?}")
                                            }
                                            (Err(_), Err(_)) => {}
                                            (expected, got) => panic!(
                                                "ratio {ratio} ixc {with_ixc} sparse {sparse:?} all {all:?} \
                                                 radix {radix:?} {counts:?}: {expected:?} vs {got:?}"
                                            ),
                                        }
                                        compared += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(compared, 2 * 2 * 2 * 2 * 3 * 8 * 4 * 5);
    }

    /// A stream that keeps the calls, the sections named AND the tail flush. A separate stream for the same reason
    /// `SiteRecorder` is one: the production `Recorder`'s `Call` sequence is what every pinned program test compares,
    /// so neither `site` nor `flush_tail` may appear in it.
    #[derive(Default)]
    struct FlushRecorder {
        calls: Recorder,
        sites: Vec<String>,
        flushes: usize,
        tails: usize,
        after_last_call: Vec<usize>,
    }

    impl Stream for FlushRecorder {
        fn site(&mut self, name: &str) -> Result<(), String> {
            self.sites.push(name.to_owned());
            Ok(())
        }
        fn flush_tail(&mut self) -> Result<(), String> {
            self.flushes += 1;
            self.after_last_call.push(self.calls.calls.len());
            Ok(())
        }
        fn tail_collective(&mut self) -> Result<(), String> {
            self.tails += 1;
            Ok(())
        }
        fn launch(&mut self, recipe: i32, slots: &[c_int], addresses: &[u64]) -> Result<(), String> {
            self.calls.launch(recipe, slots, addresses)
        }
        fn all_gather(&mut self, send: u64, recv: u64, count: u64, bf16: bool) -> Result<(), String> {
            self.calls.all_gather(send, recv, count, bf16)
        }
        fn all_reduce(&mut self, address: u64, count: u64, bf16: bool) -> Result<(), String> {
            self.calls.all_reduce(address, count, bf16)
        }
        fn reduce_scatter(&mut self, send: u64, recv: u64, count: u64, bf16: bool) -> Result<(), String> {
            self.calls.reduce_scatter(send, recv, count, bf16)
        }
        fn broadcast(&mut self, send: u64, recv: u64, count: u64, bf16: bool, root: u32) -> Result<(), String> {
            self.calls.broadcast(send, recv, count, bf16, root)
        }
        fn copy(&mut self, dst: u64, src: u64, bytes: u64) -> Result<(), String> {
            self.calls.copy(dst, src, bytes)
        }
        fn copy_multi(&mut self, src: &[u64], bytes: &[u64], dst: &[u64]) -> Result<(), String> {
            self.calls.copy_multi(src, bytes, dst)
        }
        fn upload(&mut self, dst: u64, host: u64, bytes: u64) -> Result<(), String> {
            self.calls.upload(dst, host, bytes)
        }
        fn upload_ring(&mut self, dst: u64, host: u64, bytes: u64) -> Result<(), String> {
            self.calls.upload_ring(dst, host, bytes)
        }
        fn download(&mut self, host: u64, src: u64, bytes: u64) -> Result<(), String> {
            self.calls.download(host, src, bytes)
        }
        fn memset(&mut self, dst: u64, value: u32, count: u64) -> Result<(), String> {
            self.calls.memset(dst, value, count)
        }
        fn record(&mut self, slot: i32) -> Result<(), String> {
            self.calls.record(slot)
        }
    }

    /// THE TAIL FLUSH IS CALLED ONCE, AFTER THE LAST OP, and only by a run that issued a collective. The wedge is
    /// always the LAST collective issued in a program run (three boots, three ranks: `out: all_gather`, then
    /// `draft: all_gather`), and a stream `record` cannot submit HCL's work items -- it is a marker, not a
    /// collective -- so the run ends with the driver's own flush.
    #[test]
    fn a_run_that_issues_a_collective_flushes_its_tail_once_after_the_last_op() {
        let program = one_section(1, |b| {
            b.push(launch(1)).unwrap();
            b.push(Op::AllReduce {
                address: 1.into(),
                count: 2.into(),
                bf16: false,
            })
            .unwrap();
            b.push(launch(2)).unwrap();
        });
        let mut stream = FlushRecorder::default();
        program.run(&[0], &[0], &mut stream).unwrap();
        assert_eq!(stream.flushes, 1, "the tail is flushed exactly once");
        assert_eq!(stream.tails, 1, "and one REAL collective follows it, so the tail is never the last op");
        assert_eq!(
            stream.after_last_call,
            [3],
            "the flush comes AFTER the last recorded call, not in the middle"
        );
        assert_eq!(stream.calls.collectives(), 1);
    }

    /// AND A RUN WITH NO COLLECTIVE PAYS NOTHING: one bool test, no call, no flush. A program that only launches
    /// must not start ringing a doorbell it never rang before.
    #[test]
    fn a_run_without_a_collective_does_not_flush() {
        let program = one_section(1, |b| {
            b.push(launch(1)).unwrap();
            b.push(Op::Copy {
                dst: 1.into(),
                src: 2.into(),
                bytes: 3.into(),
            })
            .unwrap();
        });
        let mut stream = FlushRecorder::default();
        program.run(&[0], &[0], &mut stream).unwrap();
        assert_eq!(stream.flushes, 0);
        assert_eq!(stream.tails, 0, "a run with no collective pays neither the flush nor a tail collective");
    }

    /// A stream that keeps the calls AND the sections named. A separate stream on purpose: the production
    /// `Recorder`'s `Call` sequence is what every pinned program test compares, so `site` is recorded here and
    /// nowhere else -- the gate's removal changed no recorded call, and this must not either.
    #[derive(Default)]
    struct SiteRecorder {
        calls: Recorder,
        sites: Vec<String>,
    }

    impl Stream for SiteRecorder {
        fn site(&mut self, name: &str) -> Result<(), String> {
            self.sites.push(name.to_owned());
            Ok(())
        }
        fn launch(&mut self, recipe: i32, slots: &[c_int], addresses: &[u64]) -> Result<(), String> {
            self.calls.launch(recipe, slots, addresses)
        }
        fn all_gather(&mut self, send: u64, recv: u64, count: u64, bf16: bool) -> Result<(), String> {
            self.calls.all_gather(send, recv, count, bf16)
        }
        fn all_reduce(&mut self, address: u64, count: u64, bf16: bool) -> Result<(), String> {
            self.calls.all_reduce(address, count, bf16)
        }
        fn reduce_scatter(&mut self, send: u64, recv: u64, count: u64, bf16: bool) -> Result<(), String> {
            self.calls.reduce_scatter(send, recv, count, bf16)
        }
        fn broadcast(&mut self, send: u64, recv: u64, count: u64, bf16: bool, root: u32) -> Result<(), String> {
            self.calls.broadcast(send, recv, count, bf16, root)
        }
        fn copy(&mut self, dst: u64, src: u64, bytes: u64) -> Result<(), String> {
            self.calls.copy(dst, src, bytes)
        }
        fn copy_multi(&mut self, src: &[u64], bytes: &[u64], dst: &[u64]) -> Result<(), String> {
            self.calls.copy_multi(src, bytes, dst)
        }
        fn upload(&mut self, dst: u64, host: u64, bytes: u64) -> Result<(), String> {
            self.calls.upload(dst, host, bytes)
        }
        fn upload_ring(&mut self, dst: u64, host: u64, bytes: u64) -> Result<(), String> {
            self.calls.upload_ring(dst, host, bytes)
        }
        fn download(&mut self, host: u64, src: u64, bytes: u64) -> Result<(), String> {
            self.calls.download(host, src, bytes)
        }
        fn memset(&mut self, dst: u64, value: u32, count: u64) -> Result<(), String> {
            self.calls.memset(dst, value, count)
        }
        fn record(&mut self, slot: i32) -> Result<(), String> {
            self.calls.record(slot)
        }
    }

    /// EVERY SECTION NAMES ITSELF, before its ops. The gate carried the layer on each collective ("layer 36:
    /// collective gate after all_gather") and the wedge diagnosis used exactly that; with the gate gone the step
    /// wait's deadline line carries it, from one store per section. This holds the walk to it: one name a section,
    /// in order, before that section's calls -- and NO recorded call for it.
    #[test]
    fn every_section_names_itself_before_its_ops() {
        let mut builder = Builder::new(1);
        builder.section("layer 36").unwrap();
        builder.push(launch(1)).unwrap();
        builder
            .push(Op::AllReduce {
                address: 1.into(),
                count: 2.into(),
                bf16: false,
            })
            .unwrap();
        builder.section("layer 37").unwrap();
        builder.push(launch(2)).unwrap();
        let program = builder.finish().unwrap();
        let mut stream = SiteRecorder::default();
        let issued = program.run(&[0, 1], &[0], &mut stream).unwrap();
        assert_eq!(stream.sites, ["layer 36", "layer 37"]);
        // the calls are the program's, one per op: the site is not a call on the stream
        assert_eq!(issued, 3);
        assert_eq!(recipes(&stream.calls.calls), [1, 2]);
        assert_eq!(stream.calls.collectives(), 1);
    }

    /// AND THE PRODUCTION RECORDER DOES NOT RECORD IT: its `Call` sequence is what the pinned program tests
    /// compare, so a `Call::Site` would change every one of them -- and a site that is a wait would change the
    /// shape the gate's removal restored.
    #[test]
    fn the_production_recorder_records_no_site() {
        let program = one_section(1, |b| {
            b.push(launch(1)).unwrap();
        });
        let calls = program.calls(&[0], &[0]).unwrap();
        assert_eq!(calls, [Call::Launch { recipe: 1, binds: Vec::new() }]);
    }

    /// A program that walks one op of EVERY kind the timer buckets, plus a `Take` and a `Select`. Registers are
    /// `[1, 0]`: the take makes 1 of its 2 ops, and the select's key is 0 below a radix of 1, so its only arm.
    fn every_kind_program() -> Program {
        let mut builder = Builder::new(2);
        builder.section("every kind").unwrap();
        builder.push(launch(1)).unwrap();
        builder
            .push(Op::AllGather {
                send: 1.into(),
                recv: 2.into(),
                count: 3.into(),
                bf16: true,
            })
            .unwrap();
        builder
            .push(Op::AllReduce {
                address: 1.into(),
                count: 2.into(),
                bf16: false,
            })
            .unwrap();
        builder
            .push(Op::ReduceScatter {
                send: 1.into(),
                recv: 2.into(),
                count: 3.into(),
                bf16: false,
            })
            .unwrap();
        builder
            .push(Op::Broadcast {
                send: 1.into(),
                recv: 2.into(),
                count: 3.into(),
                bf16: false,
                root: 0,
            })
            .unwrap();
        builder
            .push(Op::Copy {
                dst: 1.into(),
                src: 2.into(),
                bytes: 8.into(),
            })
            .unwrap();
        builder
            .push(Op::CopyMulti {
                src: vec![1.into()],
                bytes: vec![8.into()],
                dst: vec![2.into()],
            })
            .unwrap();
        builder
            .push(Op::Upload {
                dst: 1.into(),
                host: 2.into(),
                bytes: 8.into(),
            })
            .unwrap();
        builder
            .push(Op::UploadRing {
                dst: 1.into(),
                host: 2.into(),
                bytes: 8.into(),
            })
            .unwrap();
        builder
            .push(Op::Download {
                host: 1.into(),
                src: 2.into(),
                bytes: 8.into(),
            })
            .unwrap();
        builder
            .push(Op::Memset {
                dst: 1.into(),
                value: 0,
                count: 2.into(),
            })
            .unwrap();
        builder.push(Op::Record { slot: 3 }).unwrap();
        builder.take(0).unwrap();
        builder.push(launch(2)).unwrap();
        builder.push(launch(3)).unwrap();
        builder.end().unwrap();
        builder.select(vec![(1, 1)], vec![0]).unwrap();
        builder.arm().unwrap();
        builder.push(launch(4)).unwrap();
        builder.end().unwrap();
        builder.finish().unwrap()
    }

    /// THE TIMER COUNTS THE WALK, ONE BUCKET A KIND, AND IT ADDS NO CALL. Every leaf kind is walked once except
    /// `launch`, which the section, the take and the select arm make three times; `control` is the two
    /// resolutions and is NOT a stream call, so it is in the buckets but not in the walk's call count. The
    /// recorded `Call` sequence is the one the timer-off walk makes, which is the whole safety property: this
    /// adds an observation and changes nothing it observes.
    #[test]
    fn the_op_timer_counts_one_bucket_per_kind() {
        let program = every_kind_program();
        let mut recorder = Recorder::default();
        let (calls, times, walk_ns) =
            walk_sequence(&[(&program, 0)], &[1, 0], &mut recorder, true).unwrap();
        for kind in OpKind::ALL {
            let expected = if kind == OpKind::Launch {
                3
            } else if kind == OpKind::Control {
                2
            } else {
                1
            };
            assert_eq!(times.ops(kind), expected, "bucket {}", kind.name());
        }
        // 3 launches + the 11 other leaf kinds walked once each; the take and the select are not calls
        assert_eq!(calls, 14, "the walk's stream calls");
        assert_eq!(recorder.calls.len(), calls, "the timer adds no call");
        assert_eq!(
            recipes(&recorder.calls),
            [1, 2, 4],
            "and does not reorder them"
        );
        // 14 calls + the 2 resolutions = every op the walk walked
        assert_eq!(times.total_ops(), 16);
        // the buckets are disjoint sub-intervals of the walk, so their sum cannot exceed it
        assert!(
            times.total_ns() <= walk_ns,
            "the buckets sum to {} ns of a {walk_ns} ns walk: two buckets overlap",
            times.total_ns()
        );
    }

    /// OFF COUNTS NOTHING AND READS NO CLOCK, AND THE WALK IS THE SAME WALK. The flag is the difference between
    /// an instrument and a tax: with it off there is no `Instant`, every bucket is zero, and the recorded calls are
    /// byte for byte the ones the plain `run_sequence` makes.
    #[test]
    fn the_op_timer_off_counts_nothing_and_reads_no_clock() {
        let program = every_kind_program();
        let mut off = Recorder::default();
        let (off_calls, times, walk_ns) =
            walk_sequence(&[(&program, 0)], &[1, 0], &mut off, false).unwrap();
        assert_eq!(
            times,
            OpTimes::default(),
            "off counts nothing in any bucket"
        );
        assert_eq!(times.total_ops(), 0);
        assert_eq!(times.total_ns(), 0);
        assert_eq!(walk_ns, 0, "off takes no clock read at all");
        // the same walk, and `run_sequence` (which decides `prof` from the environment, unset here) agrees
        let mut plain = Recorder::default();
        let plain_calls = program.run(&[0], &[1, 0], &mut plain).unwrap();
        assert_eq!(plain_calls, off_calls);
        assert_eq!(plain.calls, off.calls);
    }

    /// THE LINE IS THE INSTRUMENT, so its arithmetic has to be checkable from the line itself. Built by hand, so
    /// every field is a number the test chose: `kinds` is the sum of the buckets, `other` is `walk - kinds`, and a
    /// bucket that was never walked is printed as `0.0 ms 0` rather than left out.
    #[test]
    fn the_op_timer_line_names_every_kind_and_its_arithmetic_adds_up() {
        let mut times = OpTimes::default();
        times.add(OpKind::Launch, 2_000_000);
        times.add(OpKind::Launch, 500_000);
        times.add(OpKind::AllGather, 3_000_000);
        times.add(OpKind::Control, 10_000);
        assert_eq!(
            times.line(4123, 10_000_000, 3),
            "[stepop] pid 4123 walk 10.0 ms 3 calls \
             | launch 2.5 ms 2 | all_gather 3.0 ms 1 | all_reduce 0.0 ms 0 | reduce_scatter 0.0 ms 0 \
             | broadcast 0.0 ms 0 | copy 0.0 ms 0 | copy_multi 0.0 ms 0 | upload 0.0 ms 0 \
             | upload_ring 0.0 ms 0 | download 0.0 ms 0 | memset 0.0 ms 0 | record 0.0 ms 0 \
             | control 0.0 ms 1 | kinds 5.5 ms | other 4.5 ms"
        );
        // a walk shorter than its buckets (clock granularity, or a caller's own mistake) must not print a
        // negative remainder: `other` saturates
        assert!(
            OpTimes::default()
                .line(1, 0, 0)
                .ends_with("| kinds 0.0 ms | other 0.0 ms")
        );
    }

    /// EVERY KIND HAS ITS OWN BUCKET AND ITS OWN NAME. A duplicated name would merge two kinds in a reader's eye
    /// while the array kept them apart; an `index` out of declaration order would write one kind's time into
    /// another's; and an op whose `kind()` is wrong would land in the wrong bucket silently.
    #[test]
    fn every_kind_has_its_own_bucket_and_its_own_name() {
        assert_eq!(OpKind::ALL.len(), 13);
        let mut names: Vec<&str> = OpKind::ALL.iter().map(|kind| kind.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), OpKind::ALL.len(), "two kinds share a name");
        for (at, kind) in OpKind::ALL.into_iter().enumerate() {
            assert_eq!(kind.index(), at, "{} is not at its index", kind.name());
            let mut times = OpTimes::default();
            times.add(kind, 7);
            assert_eq!(times.ops(kind), 1, "{} writes another bucket", kind.name());
            assert_eq!(times.ns(kind), 7);
            assert_eq!(times.total_ops(), 1);
            assert_eq!(times.total_ns(), 7);
        }
        // the kind of an op is the bucket it is named: a leaf is itself, and both control ops are `Control`
        assert_eq!(launch(1).kind(), OpKind::Launch);
        assert_eq!(Op::Record { slot: 1 }.kind(), OpKind::Record);
        assert_eq!(
            Op::AllGather {
                send: 1.into(),
                recv: 2.into(),
                count: 3.into(),
                bf16: true
            }
            .kind(),
            OpKind::AllGather
        );
        assert_eq!(
            Op::Take {
                register: 0,
                ops: Vec::new()
            }
            .kind(),
            OpKind::Control
        );
        assert_eq!(
            Op::Select {
                keys: Vec::new(),
                table: Vec::new(),
                arms: Vec::new()
            }
            .kind(),
            OpKind::Control
        );
    }
}
