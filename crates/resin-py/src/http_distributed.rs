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

use crate::http_session::Session;
use crate::inference::{Command, NativeInference, Report, Routed};

/// Bytes one client's output may hold before its stream is paused. 256 kB is roughly a
/// thousand tokens -- about ten to fourteen seconds of generation -- so a client has to stop
/// reading for a long time before its stream stops being scheduled.
const CLIENT_BUFFER_BYTES: usize = 256 * 1024;

/// Pause once the buffer is this full. The gap to `CLIENT_BUFFER_BYTES` covers the events
/// still produced between deciding to pause and the pause reaching the owning rank.
const CLIENT_BUFFER_HIGH_WATER: usize = CLIENT_BUFFER_BYTES - 8 * 1024;

/// Resume once the buffer has drained this far, so a client reading slowly does not make the
/// stream flap between paused and running every round.
const CLIENT_BUFFER_LOW_WATER: usize = 64 * 1024;

/// A client that takes nothing for this long is gone; its stream is closed. Longer than the
/// clients' own timeouts, so a client that gives up disconnects first and this never fires.
const CLIENT_STALL_TIMEOUT: Duration = Duration::from_secs(360);

/// How long the dispatcher waits for work before doing a delivery pass anyway, so that a
/// stall timeout and a stalled client's retry happen without the step loop's help.
const DISPATCH_TICK: Duration = Duration::from_millis(10);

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
}

impl Inbox {
    fn with(rx: std::sync::mpsc::Receiver<Wake>) -> Self {
        Self {
            rx,
            jobs: VecDeque::new(),
            control: false,
            closed: false,
        }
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

    fn take_jobs(&mut self) -> Vec<GenerationJob> {
        self.jobs.drain(..).collect()
    }

    fn jobs_len(&self) -> usize {
        self.jobs.len()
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

/// What the step loop hands the dispatcher. Sending never blocks: the channel is unbounded
/// and the dispatcher is the only consumer.
enum Dispatch {
    /// A request was admitted: from now on this client's events arrive here.
    Open {
        client_id: u64,
        /// The channel the frontend's writer reads, which the dispatcher fills.
        events: mpsc::Sender<GenerationEvent>,
    },
    /// One round's events, in the order the session produced them.
    Events(Vec<(u64, GenerationEvent)>),
}

/// What the dispatcher tells the step loop, taken once per round.
#[derive(Default)]
struct Control {
    /// Streams whose client fell behind: stop scheduling them, keeping their KV.
    paused: Vec<u64>,
    /// Streams that caught up: schedule them again.
    resumed: Vec<u64>,
    /// Clients that left the frontend. `true` means the request must also be cancelled on its
    /// replica; `false` means it simply finished.
    removed: Vec<(u64, bool)>,
}

/// A rough byte cost for one event, for the buffer water marks. Exact sizes do not matter;
/// the point is that a tool-call delta or a logprobs frame is not counted as a text token.
fn event_bytes(event: &GenerationEvent) -> usize {
    match event {
        GenerationEvent::TextDelta { delta, logprobs } => delta.len() + logprobs.len() * 16,
        GenerationEvent::ReasoningDelta(delta) => delta.len(),
        GenerationEvent::ToolCallStart { id, name, .. } => id.len() + name.len(),
        GenerationEvent::ToolCallArgumentsDelta { delta, .. } => delta.len(),
        GenerationEvent::Logprobs(tokens) => tokens.len() * 32,
        GenerationEvent::PromptLogprobs(tokens) => tokens.len() * 32,
        GenerationEvent::PromptProgress(_) => 64,
        _ => 32,
    }
}

/// One HTTP client's output: the channel to its writer, plus whatever the writer has not
/// taken yet.
///
/// Delivery never fails a request. A client that stops reading has its stream paused -- the
/// request keeps its KV, stops holding a running slot, and resumes when the client drains --
/// and is only closed when it has taken nothing for [`CLIENT_STALL_TIMEOUT`].
struct Client {
    events: mpsc::Sender<GenerationEvent>,
    pending: VecDeque<GenerationEvent>,
    pending_bytes: usize,
    paused: bool,
    /// The stream produced its terminal event; the client goes once that is delivered.
    finished: bool,
    /// When this client last took a byte, so a stream that never drains can be closed.
    last_progress: Instant,
}

impl Client {
    fn new(events: mpsc::Sender<GenerationEvent>) -> Self {
        Self {
            events,
            pending: VecDeque::new(),
            pending_bytes: 0,
            paused: false,
            finished: false,
            last_progress: Instant::now(),
        }
    }

    /// Take one of the session's events for this client.
    fn receive(&mut self, event: GenerationEvent) {
        if matches!(
            event,
            GenerationEvent::Finished { .. }
                | GenerationEvent::Error { .. }
                | GenerationEvent::Rejected { .. }
        ) {
            self.finished = true;
        }
        // A progress update is optional: a full buffer drops only the update.
        if matches!(event, GenerationEvent::PromptProgress(_))
            && self.pending_bytes >= CLIENT_BUFFER_HIGH_WATER
        {
            return;
        }
        self.pending_bytes += event_bytes(&event);
        self.pending.push_back(event);
    }

    /// Move as much of `pending` into the channel as the writer takes now.
    fn flush(&mut self) {
        let mut progress = false;
        while let Some(event) = self.pending.pop_front() {
            let bytes = event_bytes(&event);
            match self.events.try_send(event) {
                Ok(()) => {
                    self.pending_bytes = self.pending_bytes.saturating_sub(bytes);
                    progress = true;
                }
                Err(mpsc::error::TrySendError::Full(event)) => {
                    self.pending.push_front(event);
                    break;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    // The writer is gone; nothing more can be delivered.
                    self.pending.clear();
                    self.pending_bytes = 0;
                    break;
                }
            }
        }
        if progress {
            self.last_progress = Instant::now();
        }
    }
}

/// Owns every client's output, on a thread of its own.
///
/// Nothing here is on the step loop's thread, so nothing a client does -- reading slowly,
/// stopping entirely, disconnecting -- can lengthen a step. The step loop hands over a round's
/// events and reads back the pause/resume decisions once per round.
fn dispatch(
    rx: std::sync::mpsc::Receiver<Dispatch>,
    control: Arc<Mutex<Control>>,
    wake: std::sync::mpsc::Sender<Wake>,
) {
    let mut clients = HashMap::<u64, Client>::new();
    loop {
        let mut inbox = Vec::new();
        let mut last = false;
        match rx.recv_timeout(DISPATCH_TICK) {
            Ok(message) => inbox.push(message),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            // The loop is gone. Deliver what it left -- the terminal events of a round that
            // failed -- and then stop.
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => last = true,
        }
        while let Ok(message) = rx.try_recv() {
            inbox.push(message);
        }
        for message in inbox {
            match message {
                Dispatch::Open { client_id, events } => {
                    clients.insert(client_id, Client::new(events));
                }
                Dispatch::Events(batch) => {
                    for (client_id, event) in batch {
                        if let Some(client) = clients.get_mut(&client_id) {
                            client.receive(event);
                        }
                    }
                }
            }
        }

        // Take what the session produced, deliver what the writers will take, then decide
        // pause and resume from what is left.
        let mut paused = Vec::new();
        let mut resumed = Vec::new();
        let mut removed = Vec::new();
        for (client_id, client) in clients.iter_mut() {
            client.flush();
            if !client.paused && client.pending_bytes >= CLIENT_BUFFER_HIGH_WATER {
                client.paused = true;
                eprintln!(
                    "[resin-http] client {client_id}: the client is {} bytes behind; pausing \
                     the stream",
                    client.pending_bytes
                );
                paused.push(*client_id);
            } else if client.paused && client.pending_bytes <= CLIENT_BUFFER_LOW_WATER {
                client.paused = false;
                resumed.push(*client_id);
            }
            if client.events.is_closed() {
                removed.push((*client_id, true));
            } else if !client.pending.is_empty()
                && client.last_progress.elapsed() >= CLIENT_STALL_TIMEOUT
            {
                eprintln!(
                    "[resin-http] client {client_id}: the client took nothing for {} s with {} \
                     bytes pending; closing the stream",
                    CLIENT_STALL_TIMEOUT.as_secs(),
                    client.pending_bytes
                );
                removed.push((*client_id, true));
            } else if client.finished && client.pending.is_empty() {
                removed.push((*client_id, false));
            }
        }
        for (client_id, _) in &removed {
            clients.remove(client_id);
        }
        if !paused.is_empty() || !resumed.is_empty() || !removed.is_empty() {
            let mut control = control.lock().unwrap_or_else(|error| error.into_inner());
            control.paused.append(&mut paused);
            control.resumed.append(&mut resumed);
            control.removed.append(&mut removed);
            // A pause or a resume is a reason for another round; the loop is asleep otherwise.
            let _ = wake.send(Wake::Control);
        }
        if last {
            return;
        }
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
    // The HTTP queue is async; the loop waits on one channel, so a job and a pause decision
    // wake it the same way.
    thread::Builder::new()
        .name("wright-http-intake".into())
        .spawn({
            let wake = wake_tx.clone();
            move || {
                while let Some(job) = jobs.blocking_recv() {
                    if wake.send(Wake::Job(job)).is_err() {
                        return;
                    }
                }
                let _ = wake.send(Wake::Closed);
            }
        })
        .map_err(|error| format!("starting the HTTP intake thread: {error}"))?;
    let mut inbox = Inbox::with(wake_rx);
    let dispatcher = thread::Builder::new()
        .name("wright-http-dispatch".into())
        .spawn({
            let control = Arc::clone(&control);
            let wake = wake_tx.clone();
            move || dispatch(dispatch_rx, control, wake)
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
            (
                std::mem::take(&mut control.paused),
                std::mem::take(&mut control.resumed),
                std::mem::take(&mut control.removed),
            )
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
        // Take this round's jobs, render them, and place them.
        let mut waiting = inbox.take_jobs().into_iter();
        for _ in 0..super::http::ADMISSIONS_PER_STEP.saturating_mul(replicas) {
            if *shutdown.borrow() || open >= super::http::MAX_ACTIVE_REQUESTS.saturating_mul(replicas)
            {
                break;
            }
            let Some(job) = waiting.next() else { break };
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

    /// Poll until `condition` holds, so a test never depends on a tick landing on time.
    fn wait_until(mut condition: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if condition() {
                return true;
            }
            thread::sleep(Duration::from_millis(2));
        }
        condition()
    }

    fn text(bytes: usize) -> GenerationEvent {
        GenerationEvent::TextDelta {
            delta: "x".repeat(bytes),
            logprobs: Vec::new(),
        }
    }

    /// A dispatcher with `count` clients: its sender, its control, each client's receiver, and
    /// the wake channel it reports through.
    type Dispatcher = (
        std::sync::mpsc::Sender<Dispatch>,
        Arc<Mutex<Control>>,
        Vec<mpsc::Receiver<GenerationEvent>>,
        std::sync::mpsc::Receiver<Wake>,
    );

    fn dispatcher(count: usize) -> Dispatcher {
        let (tx, rx) = std::sync::mpsc::channel();
        let control = Arc::new(Mutex::new(Control::default()));
        let (wake_tx, wake_rx) = std::sync::mpsc::channel();
        let mut clients = Vec::new();
        for client_id in 0..count as u64 {
            let (events, receiver) = mpsc::channel(64);
            tx.send(Dispatch::Open {
                client_id,
                events,
            })
            .unwrap();
            clients.push(receiver);
        }
        thread::Builder::new()
            .spawn({
                let control = Arc::clone(&control);
                move || dispatch(rx, control, wake_tx)
            })
            .unwrap();
        (tx, control, clients, wake_rx)
    }

    /// The property the branch exists for: one client that stops reading must not cost another
    /// client a single event. The stalled one is paused; the healthy one gets everything, in
    /// order, and its stream completes.
    #[test]
    fn a_stalled_client_pauses_and_leaves_another_client_untouched() {
        let (dispatch, control, mut clients, _wake) = dispatcher(2);
        let mut healthy = clients.pop().unwrap();
        let mut stalled = clients.pop().unwrap();
        // Client 0 is the stalled one; it never reads until the end.
        let mut batch = Vec::new();
        for round in 0..40u32 {
            for client_id in [0u64, 1] {
                batch.push((
                    client_id,
                    GenerationEvent::TextDelta {
                        delta: format!("{client_id}-{round};"),
                        logprobs: Vec::new(),
                    },
                ));
            }
        }
        batch.push((1, GenerationEvent::Finished {
            reason: resin_http::FinishReason::Length,
            input_tokens: 1,
            cached_tokens: 0,
            output_tokens: 40,
            elapsed_ms: 1.0,
            generation_elapsed_ms: 1.0,
            time_to_first_token_ms: 1.0,
        }));
        // Enough bytes behind the stalled client to cross the high-water mark: the client's own
        // channel takes 64 events before anything is held back.
        for _ in 0..200 {
            batch.push((0, text(4096)));
        }
        dispatch.send(Dispatch::Events(batch)).unwrap();

        // The healthy client reads everything, in order, and sees its terminal event.
        let mut seen = Vec::new();
        assert!(wait_until(|| {
            while let Ok(event) = healthy.try_recv() {
                seen.push(event);
            }
            seen.iter().any(|event| matches!(event, GenerationEvent::Finished { .. }))
        }));
        let deltas: Vec<String> = seen
            .iter()
            .filter_map(|event| match event {
                GenerationEvent::TextDelta { delta, .. } if !delta.starts_with('x') => {
                    Some(delta.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            deltas,
            (0..40u32).map(|round| format!("1-{round};")).collect::<Vec<_>>(),
            "the healthy client's events arrive in order and complete"
        );
        assert!(matches!(seen.last(), Some(GenerationEvent::Finished { .. })));

        // The stalled client is paused, not dropped.
        assert!(wait_until(|| !control
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .paused
            .is_empty()));
        assert!(
            !control
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .removed
                .iter()
                .any(|(client_id, _)| *client_id == 0),
            "a stalled client is paused, not removed"
        );
        // And it kept the events it could not deliver.
        let mut drained = 0;
        while stalled.try_recv().is_ok() {
            drained += 1;
        }
        assert!(drained > 0, "the stalled client's channel still holds its events");
    }

    /// A terminal event must survive a full channel: it is the only thing that ends a stream,
    /// and dropping it turns a finished request into a client-visible failure.
    #[test]
    fn a_terminal_event_survives_a_full_channel() {
        let (dispatch, _control, mut clients, _wake) = dispatcher(1);
        let mut client = clients.pop().unwrap();
        let mut batch: Vec<(u64, GenerationEvent)> =
            (0..200).map(|_| (0, text(4096))).collect();
        batch.push((
            0,
            GenerationEvent::Finished {
                reason: resin_http::FinishReason::Length,
                input_tokens: 1,
                cached_tokens: 0,
                output_tokens: 200,
                elapsed_ms: 1.0,
                generation_elapsed_ms: 1.0,
                time_to_first_token_ms: 1.0,
            },
        ));
        dispatch.send(Dispatch::Events(batch)).unwrap();

        // The reader takes everything, slowly, and the terminal event arrives last.
        let mut terminal = false;
        assert!(wait_until(|| {
            while let Ok(event) = client.try_recv() {
                terminal |= matches!(event, GenerationEvent::Finished { .. });
            }
            terminal
        }));
    }

    /// The water marks have hysteresis: crossing them once pauses once, and a client that drains
    /// a little does not make the stream flap between paused and running.
    #[test]
    fn the_water_marks_do_not_flap() {
        let (dispatch, control, mut clients, _wake) = dispatcher(1);
        let mut client = clients.pop().unwrap();
        // Cross the high-water mark without the client reading.
        dispatch
            .send(Dispatch::Events(
                (0..200).map(|_| (0u64, text(4096))).collect(),
            ))
            .unwrap();
        assert!(wait_until(|| !control
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .paused
            .is_empty()));
        assert_eq!(
            control
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .paused
                .len(),
            1
        );

        // Drain a little: still above the low-water mark, so no resume.
        let mut drained = 0;
        while drained < 8 {
            if client.try_recv().is_ok() {
                drained += 1;
            } else {
                thread::sleep(Duration::from_millis(2));
            }
        }
        thread::sleep(Duration::from_millis(50));
        assert!(
            control
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .resumed
                .is_empty(),
            "a trickling client must not flap the stream"
        );

        // Drain everything the dispatcher is still holding: exactly one resume.
        assert!(wait_until(|| {
            while client.try_recv().is_ok() {}
            !control
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .resumed
                .is_empty()
        }));
        assert_eq!(
            control
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .resumed
                .len(),
            1
        );
    }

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
        assert_eq!(inbox.take_jobs().len(), 1);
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
