//! The HTTP thread: it owns the clients, renders their prompts and turns the engine's reports
//! into protocol events. The engine side is [`crate::inference`], on this same thread, and
//! nothing here crosses a rank: the inference loop owns that.
//!
//! A client's events reach it through one bounded channel that the dispatcher drains into a
//! per-client buffer, so a client that stops reading is paused rather than dropped.

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use pyo3::prelude::*;
use resin_http::{GenerationEvent, GenerationJob, MetricsEndpoint};
use tokio::sync::{mpsc, watch};

use crate::http_dispatch::{self, Control, Dispatch};
use crate::http_session::Session;
use crate::inference::{Command, NativeInference, Report, Routed};

/// How long the loop waits when there is nothing to do. A wakeup that is missed degrades to a
/// slow poll instead of a hang.
const IDLE_TIMEOUT: Duration = Duration::from_millis(100);

/// One thing that makes the loop run another round.
// A job carries a whole request, and this enum is built once per job and per decision: the size
// difference is the payload, not slack.
#[allow(clippy::large_enum_variant)]
enum Wake {
    /// A request arrived from the HTTP server's queue.
    Job(GenerationJob),
    /// The dispatcher changed a client's state: a pause, a resume, a departure.
    Control,
    /// The HTTP server's queue is closed: no more requests will ever arrive.
    Closed,
}

/// The loop's wakeups. The HTTP queue is async and the dispatcher is another thread, so both
/// push into one channel and the loop waits on one thing.
///
/// Waiting matters: a paused-only engine has no work, and a round without work is a phase-vote
/// collective plus one frame each way to every follower. Spinning on that is a network round trip
/// per idle iteration.
struct Inbox {
    rx: std::sync::mpsc::Receiver<Wake>,
    jobs: VecDeque<GenerationJob>,
    control: bool,
    closed: bool,
    /// Jobs the intake thread has taken from the HTTP queue and the loop has not admitted:
    /// the queue depth a scrape should see, including what is still in front of it.
    depth: Arc<std::sync::atomic::AtomicUsize>,
}

impl Inbox {
    fn with(rx: std::sync::mpsc::Receiver<Wake>) -> Self {
        Self {
            rx,
            jobs: VecDeque::new(),
            control: false,
            closed: false,
            depth: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    /// The counter the intake thread increments as it forwards a job. The loop decrements it as
    /// it admits one, so the two halves add up to the whole queue.
    fn depth_handle(&self) -> Arc<std::sync::atomic::AtomicUsize> {
        Arc::clone(&self.depth)
    }

    /// Take everything that has arrived without blocking.
    fn drain(&mut self) {
        loop {
            match self.rx.try_recv() {
                Ok(Wake::Job(job)) => self.jobs.push_back(job),
                Ok(Wake::Control) => self.control = true,
                Ok(Wake::Closed) => self.closed = true,
                Err(std::sync::mpsc::TryRecvError::Empty) => return,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.closed = true;
                    return;
                }
            }
        }
    }

    /// The next job, or None when the queue is empty.
    ///
    /// One at a time, never a drain: a `GenerationJob` owns its client's channel, so a job that
    /// is taken and not admitted is a client whose channel closes with no event -- which is a
    /// request destroyed without a word.
    fn pop_job(&mut self) -> Option<GenerationJob> {
        let job = self.jobs.pop_front()?;
        // Saturating: the counter is a scrape's view, not an invariant, and a job that arrived
        // by another route must not make it wrap.
        let _ = self.depth.try_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |depth| Some(depth.saturating_sub(1)),
        );
        Some(job)
    }

    fn jobs_len(&self) -> usize {
        self.depth.load(std::sync::atomic::Ordering::Acquire)
    }

    fn take_control(&mut self) -> bool {
        std::mem::take(&mut self.control)
    }

    fn closed(&self) -> bool {
        self.closed
    }

    /// Wait for a reason to run a round: a job, a pause decision, or the engine having work.
    /// `false` means the timeout expired with nothing to do, and the caller must wait again.
    fn wait(&mut self, runnable: impl Fn() -> bool) -> bool {
        self.drain();
        if !self.jobs.is_empty() || self.control || self.closed {
            return true;
        }
        if runnable() {
            return true;
        }
        match self.rx.recv_timeout(IDLE_TIMEOUT) {
            Ok(Wake::Job(job)) => self.jobs.push_back(job),
            Ok(Wake::Control) => self.control = true,
            Ok(Wake::Closed) => self.closed = true,
            // The backstop: a missed wakeup costs one timeout, not a deadlock.
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => self.closed = true,
        }
        self.drain();
        !self.jobs.is_empty() || self.control || self.closed || runnable()
    }
}

/// Serve the clients of a distributed engine until shutdown.
pub(crate) fn run(
    coordinator: Py<PyAny>,
    recipe: Py<PyAny>,
    stream_interval: u32,
    mut jobs: mpsc::Receiver<GenerationJob>,
    shutdown: watch::Receiver<bool>,
    replicas: usize,
    metrics: Option<MetricsEndpoint>,
) -> Result<(), String> {
    let inference = Python::attach(|py| {
        let loop_ = coordinator.bind(py).getattr("inference")?;
        let loop_ = loop_.cast_into::<NativeInference>()?;
        Ok::<_, PyErr>(loop_.unbind())
    })
    .map_err(|error| format!("the distributed inference loop is unavailable: {error}"))?;
    let mut session = Python::attach(|py| {
        let mut session = Session::new(py, recipe, stream_interval)?;
        // a prompt renders beside the loop, not between two steps
        session.render_aside(py)?;
        Ok::<_, PyErr>(session)
    })
    .map_err(|error| format!("HTTP session preparation failed: {error}"))?;
    session.metrics = metrics.clone();

    let (dispatch_tx, dispatch_rx) = std::sync::mpsc::channel();
    let control = Arc::new(Mutex::new(Control::default()));
    let (wake_tx, wake_rx) = std::sync::mpsc::channel();
    let mut inbox = Inbox::with(wake_rx);
    // The HTTP queue is async; the loop waits on one channel, so a job and a pause decision
    // wake it the same way. This thread does buffer in front of the HTTP queue, which is why it
    // counts what it takes: the loop reports the sum, not just its own share.
    let depth = inbox.depth_handle();
    thread::Builder::new()
        .name("wright-http-intake".into())
        .spawn({
            let wake = wake_tx.clone();
            move || {
                while let Some(job) = jobs.blocking_recv() {
                    depth.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    if wake.send(Wake::Job(job)).is_err() {
                        return;
                    }
                }
                let _ = wake.send(Wake::Closed);
            }
        })
        .map_err(|error| format!("starting the HTTP intake thread: {error}"))?;
    let dispatcher = thread::Builder::new()
        .name("wright-http-dispatch".into())
        .spawn({
            let control = Arc::clone(&control);
            let wake = wake_tx.clone();
            move || {
                http_dispatch::dispatch(dispatch_rx, control, move || {
                    let _ = wake.send(Wake::Control);
                })
            }
        })
        .map_err(|error| format!("starting the HTTP dispatch thread: {error}"))?;

    let result = serve(
        &coordinator,
        &inference,
        &mut session,
        &mut inbox,
        shutdown,
        replicas,
        metrics.as_ref(),
        &dispatch_tx,
        &control,
    );
    drop(dispatch_tx);
    let _ = dispatcher.join();
    session.close();
    match result {
        Ok(()) => Ok(()),
        Err(error) => {
            eprintln!("[resin-http] inference actor failed: {error}");
            Err(error)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn serve(
    coordinator: &Py<PyAny>,
    inference: &Py<NativeInference>,
    session: &mut Session,
    inbox: &mut Inbox,
    shutdown: watch::Receiver<bool>,
    replicas: usize,
    metrics: Option<&MetricsEndpoint>,
    dispatch_tx: &std::sync::mpsc::Sender<Dispatch>,
    control: &Arc<Mutex<Control>>,
) -> Result<(), String> {
    let mut open = 0usize;
    let mut next_rank = 0usize;
    let mut next_metrics = Instant::now();
    // The other ranks' own figures, collected over the link between publishes.
    let mut rank_metrics: Vec<Vec<u8>> = Vec::new();
    // The frontend's own, refreshed once a second.
    let mut own_metrics: Vec<Vec<u8>> = Vec::new();
    // The frontend's name for each request, and the rank that runs it.
    let mut names = HashMap::<u64, String>::new();
    let mut placed = HashMap::<u64, u16>::new();
    let mut next_client_id = 0u64;
    // Clients the frontend dropped, and the rank that must be told: a client's rank is gone
    // from `placed` by the time the cancel is queued, so it travels with it.
    let mut cancel_next: Vec<(u64, u16)> = Vec::new();
    loop {
        // Wait for something to do: a job, a pause decision, or a step. An engine whose requests
        // are all paused has no work, and a round without work is still a phase-vote collective
        // and one frame each way to every follower -- so it must wait, not spin.
        let runnable = || {
            Python::attach(|py| {
                inference.bind(py).borrow().core().has_work(py)
                    || session.rendering() > 0
                    || session.has_pending()
                    // A request on another rank is work this rank's engine cannot see, and the
                    // round is the only thing that steps it.
                    //
                    // This is "any remote client", not "any *runnable* remote client", and the
                    // difference is a round per iteration for the whole life of a remote
                    // request: a paused remote stream is the worst case, since the round can
                    // only vote the phase and move two frames. Narrowing it needs the frontend
                    // to know the pause landed, and it does not: the replica re-asserts a
                    // refused pause after its *next* step, so a frontend that stopped rounding
                    // could leave a request paused on paper and running in fact, or stuck
                    // between the two, with nothing to wake it. That is a stall, and it is worse
                    // than the cost. Not reachable at `attn_dp = 1` (a one-rank driver group has
                    // no remote client), which is our boot; leave it until there is an
                    // `attn_dp > 1` measurement and an acknowledgement to narrow it on.
                    || placed.values().any(|rank| *rank != 0)
                    // The metrics snapshot is due: it is a round's work too, or an idle engine
                    // would never publish and a scrape would see nothing.
                    || (metrics.is_some() && Instant::now() >= next_metrics)
            })
        };
        while !inbox.wait(runnable) {
            if inbox.closed() || *shutdown.borrow() {
                break;
            }
        }
        if let Some(endpoint) = metrics {
            endpoint.set_queue_size(inbox.jobs_len());
        }
        let collect_metrics = metrics.is_some() && Instant::now() >= next_metrics;
        if collect_metrics {
            next_metrics = Instant::now() + Duration::from_secs(1);
        }
        let mut commands = Vec::new();
        // Take the dispatcher's decisions for this round, and clear the wake that brought us
        // here: an uncleared decision would keep the loop from ever waiting again.
        inbox.take_control();
        let (paused, resumed, removed) = {
            let mut control = control.lock().unwrap_or_else(|error| error.into_inner());
            control.take()
        };
        for (client_id, cancel) in removed {
            open = open.saturating_sub(1);
            names.remove(&client_id);
            let rank = placed.remove(&client_id).unwrap_or(0);
            if cancel {
                cancel_next.push((client_id, rank));
            }
        }
        for (client_id, rank) in cancel_next.drain(..) {
            commands.push(Routed {
                rank,
                command: Command::Cancel(vec![client_id]),
            });
        }
        for client_id in paused {
            let rank = placed.get(&client_id).copied().unwrap_or(0);
            commands.push(Routed {
                rank,
                command: Command::Pause(vec![client_id]),
            });
        }
        for client_id in resumed {
            let rank = placed.get(&client_id).copied().unwrap_or(0);
            commands.push(Routed {
                rank,
                command: Command::Resume(vec![client_id]),
            });
        }
        // Take this round's jobs, render them, and place them. Only the budget is taken: a job
        // left in the inbox waits for the next round, which is what a request arriving at the
        // active-request cap does too -- it is queued, not dropped and not refused.
        for _ in 0..super::http::ADMISSIONS_PER_STEP.saturating_mul(replicas) {
            if *shutdown.borrow() || open >= super::http::MAX_ACTIVE_REQUESTS.saturating_mul(replicas)
            {
                break;
            }
            let Some(job) = inbox.pop_job() else { break };
            if job.events.is_closed() {
                continue;
            }
            let rank = job.request.routed_dp_rank.unwrap_or_else(|| {
                let rank = next_rank;
                next_rank = (next_rank + 1) % replicas;
                rank
            });
            if rank >= replicas {
                // The frontend validated the routing header; a body field that names no rank
                // is this request's error, not the round's.
                let _ = job.events.try_send(GenerationEvent::Rejected {
                    message: "routed_dp_rank is outside the attention-DP mesh".to_owned(),
                });
                continue;
            }
            let client_id = next_client_id;
            next_client_id += 1;
            names.insert(client_id, job.request.id.clone());
            placed.insert(client_id, rank as u16);
            // The session keeps the client's channel; the dispatcher buffers what the client
            // has not taken and fills that channel as it does.
            let events = job.events.clone();
            let _ = dispatch_tx.send(Dispatch::Open { client_id, events });
            open += 1;
            Python::attach(|py| session.admit(py, client_id, job));
        }
        if collect_metrics {
            commands.push(Routed {
                rank: 0,
                command: Command::Metrics,
            });
        }
        let stopping = inbox.closed() || *shutdown.borrow();
        if stopping {
            commands.push(Routed {
                rank: 0,
                command: Command::Shutdown { error: None },
            });
        }
        // Hand the round's rendered admissions to the ranks that run them, then step.
        Python::attach(|py| session.poll_rendered(py));
        let rank_of = |client_id: u64| placed.get(&client_id).copied().unwrap_or(0);
        for admit in session.take_admits() {
            let rank = rank_of(admit.client_id);
            commands.push(Routed {
                rank,
                command: Command::Admit(admit),
            });
        }
        let round = Python::attach(|py| inference.bind(py).borrow().core().round(py, commands, None));
        let round = match round {
            Ok(round) => round,
            Err(error) => {
                // Nothing is left to serve: tell every client why, then stop.
                let message = format!("distributed HTTP execution failed: {error}");
                session.fail_all(&message);
                let events = session.take_events();
                if !events.is_empty() {
                    let _ = dispatch_tx.send(Dispatch::Events(events));
                }
                return Err(message);
            }
        };
        // Every rank's own figures: the ones this frontend cannot see arrive over the link.
        let mut reports = Vec::with_capacity(round.reports.len());
        for report in round.reports {
            match report {
                Report::Metrics(rows) => rank_metrics.extend(rows),
                other => reports.push(other),
            }
        }
        let cancel = session.process(reports);
        for client_id in cancel {
            let rank = placed.remove(&client_id).unwrap_or(0);
            cancel_next.push((client_id, rank));
        }
        let events = session.take_events();
        if !events.is_empty() {
            let _ = dispatch_tx.send(Dispatch::Events(events));
        }
        if let Some(endpoint) = metrics {
            // The frontend's own figures once a second, and every other rank's as they arrive:
            // publishing one without the other would drop a rank from the exposition.
            if collect_metrics {
                match metrics_snapshots(coordinator) {
                    Ok(own) => own_metrics = own,
                    Err(error) => {
                        // A rank that cannot report its own figures is a rank that has failed.
                        session.fail_all(&error);
                        let events = session.take_events();
                        if !events.is_empty() {
                            let _ = dispatch_tx.send(Dispatch::Events(events));
                        }
                        return Err(error);
                    }
                }
            }
            let mut snapshots = std::mem::take(&mut rank_metrics);
            snapshots.extend(own_metrics.iter().cloned());
            if !snapshots.is_empty() {
                endpoint
                    .publish(snapshots)
                    .map_err(|error| error.to_string())?;
            }
        }
        if round.stopping || stopping {
            return Ok(());
        }
    }
}

/// The ranks' metrics snapshots. Every rank's runners publish through the replica transport,
/// so this is the frontend's own explicit collective, once a second.
fn metrics_snapshots(coordinator: &Py<PyAny>) -> Result<Vec<Vec<u8>>, String> {
    Python::attach(|py| {
        coordinator
            .bind(py)
            .call_method0("metrics")
            .and_then(|value| value.extract::<Vec<Vec<u8>>>())
            .map_err(|error| format!("metrics snapshot failed: {error}"))
    })
}


#[cfg(test)]
mod tests {
    use super::*;

    fn an_inbox() -> (Inbox, std::sync::mpsc::Sender<Wake>) {
        let (tx, rx) = std::sync::mpsc::channel();
        (Inbox::with(rx), tx)
    }

    /// An engine whose requests are all paused has no work, and a round without work still costs
    /// a phase vote and one frame each way per follower. Over 200 ms that is a network round trip
    /// per idle iteration; it must be zero rounds instead.
    #[test]
    fn an_idle_loop_takes_no_rounds() {
        let (mut inbox, _wake) = an_inbox();
        let deadline = Instant::now() + Duration::from_millis(200);
        let mut rounds = 0;
        while Instant::now() < deadline {
            if inbox.wait(|| false) {
                rounds += 1;
            }
        }
        assert_eq!(rounds, 0, "an idle loop must wait, not spin");
    }

    /// Each wakeup source must wake the loop exactly once, or a missed one is a hang.
    #[test]
    fn every_wakeup_source_wakes_the_loop_once() {
        // A job from the HTTP queue.
        let (mut inbox, wake) = an_inbox();
        let (events, _receiver) = mpsc::channel(1);
        wake.send(Wake::Job(GenerationJob {
            request: serde_json::from_value(serde_json::json!({
                "id": "one", "model": "test", "messages": [], "tools": [],
                "max_output_tokens": null, "temperature": 1.0, "top_p": 1.0, "top_k": null,
                "seed": null, "logprobs": false, "top_logprobs": 0, "prompt_logprobs": false,
                "routed_dp_rank": null, "stop": [], "reasoning_effort": null, "extra": {}
            }))
            .unwrap(),
            events,
            enqueued_at: Instant::now(),
        }))
        .unwrap();
        assert!(inbox.wait(|| false), "an admission wakes the loop");
        assert!(inbox.pop_job().is_some(), "the job is queued for admission");
        assert_eq!(inbox.jobs_len(), 0);
        assert!(!inbox.wait(|| false), "one job is one round");

        // A pause decision, a resume decision and a departure are all the dispatcher's control.
        let (mut inbox, wake) = an_inbox();
        wake.send(Wake::Control).unwrap();
        assert!(inbox.wait(|| false), "a pause decision wakes the loop");
        assert!(inbox.take_control());
        assert!(!inbox.wait(|| false), "one decision is one round");

        // The queue closing is a reason to stop, and it wakes the loop too.
        let (mut inbox, wake) = an_inbox();
        wake.send(Wake::Closed).unwrap();
        assert!(inbox.wait(|| false));
        assert!(inbox.closed());
    }

    /// The backstop: with nothing ever sent, the loop must wake once per timeout window rather
    /// than hang, and a wakeup that arrives while it is blocked must interrupt it at once.
    #[test]
    fn the_timeout_is_a_liveness_backstop() {
        let (mut inbox, wake) = an_inbox();
        for _ in 0..3 {
            let started = Instant::now();
            assert!(!inbox.wait(|| false), "nothing to do after the timeout");
            let waited = started.elapsed();
            assert!(
                waited >= IDLE_TIMEOUT.mul_f32(0.9) && waited < IDLE_TIMEOUT.mul_f32(4.0),
                "the wait is one timeout window, not a spin: {waited:?}"
            );
        }
        // A wakeup that lands while the loop is blocked interrupts it immediately.
        let blocked = thread::spawn(move || {
            let started = Instant::now();
            assert!(inbox.wait(|| false));
            started.elapsed()
        });
        thread::sleep(Duration::from_millis(10));
        wake.send(Wake::Control).unwrap();
        let waited = blocked.join().unwrap();
        assert!(
            waited < IDLE_TIMEOUT.mul_f32(0.9),
            "a wakeup interrupts the block: {waited:?}"
        );
    }
}
