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
fn dispatch(rx: std::sync::mpsc::Receiver<Dispatch>, control: Arc<Mutex<Control>>) {
    let mut clients = HashMap::<u64, Client>::new();
    loop {
        let mut inbox = Vec::new();
        match rx.recv_timeout(DISPATCH_TICK) {
            Ok(message) => inbox.push(message),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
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
    let dispatcher = thread::Builder::new()
        .name("wright-http-dispatch".into())
        .spawn({
            let control = Arc::clone(&control);
            move || dispatch(dispatch_rx, control)
        })
        .map_err(|error| format!("starting the HTTP dispatch thread: {error}"))?;

    let result = serve(
        &coordinator,
        &inference,
        &mut session,
        &mut jobs,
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
    jobs: &mut mpsc::Receiver<GenerationJob>,
    shutdown: watch::Receiver<bool>,
    replicas: usize,
    metrics: Option<&MetricsEndpoint>,
    dispatch_tx: &std::sync::mpsc::Sender<Dispatch>,
    control: &Arc<Mutex<Control>>,
) -> Result<(), String> {
    let mut disconnected = false;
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
    // Clients the frontend dropped: cancelled on their rank in the next round.
    let mut cancel_next = Vec::new();
    loop {
        if let Some(endpoint) = metrics {
            endpoint.set_queue_size(jobs.len());
        }
        let collect_metrics = metrics.is_some() && Instant::now() >= next_metrics;
        if collect_metrics {
            next_metrics = Instant::now() + Duration::from_secs(1);
        }
        let mut commands = Vec::new();
        // Take the dispatcher's decisions for this round.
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
            if cancel {
                cancel_next.push(client_id);
            }
        }
        for client_id in cancel_next.drain(..) {
            let rank = placed.remove(&client_id).unwrap_or(0);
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
        for _ in 0..super::http::ADMISSIONS_PER_STEP.saturating_mul(replicas) {
            if *shutdown.borrow() || open >= super::http::MAX_ACTIVE_REQUESTS.saturating_mul(replicas)
            {
                break;
            }
            let job = match jobs.try_recv() {
                Ok(job) => job,
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            };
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
        let stopping = disconnected || *shutdown.borrow();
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
        cancel_next.extend(cancel);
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
        if open == 0 {
            thread::sleep(Duration::from_millis(1));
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

