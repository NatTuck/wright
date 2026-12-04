//! The shared HTTP frontend keeps client channels; replica sessions own inference.

use std::{
    collections::{HashMap, VecDeque},
    thread,
    time::{Duration, Instant},
};

use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use resin_http::{ConversationRequest, GenerationEvent, GenerationJob, MetricsEndpoint};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};

/// Native ingress stays typed across the Python coordinator. Only transport
/// between ranks encodes it; JSON never becomes a Python object graph.
#[pyclass(
    name = "_HttpIngress",
    frozen,
    skip_from_py_object,
    module = "resin._resin"
)]
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct HttpIngress {
    pub(crate) requests: Vec<ConversationRequest>,
    pub(crate) canceled: Vec<String>,
    /// Streams whose client fell behind: the owning rank stops scheduling them. They keep
    /// their KV and their place, so `resumed` continues them where they stopped.
    pub(crate) paused: Vec<String>,
    pub(crate) resumed: Vec<String>,
    #[pyo3(get)]
    pub(crate) shutdown: bool,
    #[pyo3(get)]
    pub(crate) error: Option<String>,
    #[pyo3(get)]
    pub(crate) collect_metrics: bool,
}

#[pymethods]
impl HttpIngress {
    #[new]
    #[pyo3(signature = (*, shutdown = false))]
    fn new(shutdown: bool) -> Self {
        Self {
            shutdown,
            ..Self::default()
        }
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        if data.is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_slice(data).map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = if self.requests.is_empty()
            && self.canceled.is_empty()
            && self.paused.is_empty()
            && self.resumed.is_empty()
            && !self.shutdown
            && self.error.is_none()
            && !self.collect_metrics
        {
            Vec::new()
        } else {
            serde_json::to_vec(self).map_err(|error| PyValueError::new_err(error.to_string()))?
        };
        Ok(PyBytes::new(py, &bytes))
    }
}

#[pyclass(
    name = "_HttpEvents",
    frozen,
    skip_from_py_object,
    module = "resin._resin"
)]
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct HttpEvents {
    pub(crate) events: Vec<(String, GenerationEvent)>,
    pub(crate) metrics: Vec<Vec<u8>>,
}

#[pymethods]
impl HttpEvents {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        if data.is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_slice(data).map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = if self.events.is_empty() && self.metrics.is_empty() {
            Vec::new()
        } else {
            serde_json::to_vec(self).map_err(|error| PyValueError::new_err(error.to_string()))?
        };
        Ok(PyBytes::new(py, &bytes))
    }

    fn with_metrics(&self, snapshots: Vec<Vec<u8>>) -> Self {
        Self {
            events: self.events.clone(),
            metrics: snapshots,
        }
    }

    #[staticmethod]
    fn combine(packets: Vec<PyRef<'_, Self>>) -> Self {
        Self {
            metrics: packets
                .iter()
                .flat_map(|packet| packet.metrics.iter().cloned())
                .collect(),
            events: packets
                .iter()
                .flat_map(|packet| packet.events.iter().cloned())
                .collect(),
        }
    }
}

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
/// and is only closed when it has taken nothing for [`CLIENT_STALL_TIMEOUT`]. This is the
/// whole reason the buffering lives here rather than in the step loop: nothing a client does
/// can lengthen a step.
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

pub(crate) fn run(
    coordinator: Py<PyAny>,
    mut jobs: mpsc::Receiver<GenerationJob>,
    shutdown: watch::Receiver<bool>,
    replicas: usize,
    metrics: Option<MetricsEndpoint>,
) -> Result<(), String> {
    let mut clients = HashMap::<String, Client>::new();
    let mut disconnected = false;
    let mut canceled_next = Vec::new();
    let mut paused_next = Vec::new();
    let mut resumed_next = Vec::new();
    let mut next_rank = 0;
    let mut next_metrics = Instant::now();
    let mut started = HashMap::<String, Instant>::new();
    loop {
        if let Some(endpoint) = &metrics {
            endpoint.set_queue_size(jobs.len());
        }
        let collect_metrics = metrics.is_some() && Instant::now() >= next_metrics;
        if collect_metrics {
            next_metrics = Instant::now() + Duration::from_secs(1);
        }
        let mut admissions = Vec::new();
        let mut canceled = std::mem::take(&mut canceled_next);
        canceled.extend(
            clients
                .iter()
                .filter_map(|(id, client)| client.events.is_closed().then_some(id.clone())),
        );
        // A client that has taken nothing for the stall timeout is gone. This is the only
        // path that ends a stream the client did not end itself.
        canceled.extend(
            clients
                .iter()
                .filter(|(_, client)| {
                    !client.pending.is_empty()
                        && client.last_progress.elapsed() >= CLIENT_STALL_TIMEOUT
                })
                .map(|(id, client)| {
                    eprintln!(
                        "[resin-http] {id}: the client took nothing for {} s with {} bytes \
                         pending; closing the stream",
                        CLIENT_STALL_TIMEOUT.as_secs(),
                        client.pending_bytes
                    );
                    id.clone()
                }),
        );
        for id in &canceled {
            clients.remove(id);
            started.remove(id);
        }
        let mut ingress_error = None;
        for _ in 0..super::http::ADMISSIONS_PER_STEP.saturating_mul(replicas) {
            if *shutdown.borrow()
                || clients.len() >= super::http::MAX_ACTIVE_REQUESTS.saturating_mul(replicas)
            {
                break;
            }
            match jobs.try_recv() {
                Ok(mut job) if !job.events.is_closed() => {
                    if clients.contains_key(&job.request.id) {
                        ingress_error = Some("HTTP request IDs must be unique strings".to_owned());
                        break;
                    }
                    let rank = job.request.routed_dp_rank.unwrap_or_else(|| {
                        let rank = next_rank;
                        next_rank = (next_rank + 1) % replicas;
                        rank
                    });
                    if rank >= replicas {
                        ingress_error =
                            Some("routed_dp_rank is outside the attention-DP mesh".to_owned());
                        break;
                    }
                    job.request.routed_dp_rank = Some(rank);
                    if let Some(endpoint) = &metrics {
                        endpoint.observe_queue_time(job.enqueued_at.elapsed().as_secs_f64());
                        started.insert(job.request.id.clone(), job.enqueued_at);
                    }
                    clients.insert(job.request.id.clone(), Client::new(job.events));
                    admissions.push(job.request);
                }
                Ok(_) => {}
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        let ingress = HttpIngress {
            requests: admissions,
            canceled,
            paused: std::mem::take(&mut paused_next),
            resumed: std::mem::take(&mut resumed_next),
            shutdown: disconnected || *shutdown.borrow() || ingress_error.is_some(),
            error: ingress_error,
            collect_metrics,
        };
        let result = Python::attach(|py| {
            let object = coordinator.bind(py);
            let output = object.call_method1("round", (ingress,))?;
            let packet = output.cast::<HttpEvents>()?.borrow().clone();
            let closed: bool = object.getattr("closed")?.extract()?;
            Ok::<_, PyErr>((packet, closed))
        });
        let (output, closed) = match result {
            Ok(output) => output,
            Err(error) => {
                let message = format!("distributed HTTP execution failed: {error}");
                for client in clients.values() {
                    let _ = client.events.try_send(GenerationEvent::Error {
                        message: message.clone(),
                    });
                }
                return Err(message);
            }
        };
        if let Some(endpoint) = &metrics
            && !output.metrics.is_empty()
        {
            endpoint
                .publish(output.metrics)
                .map_err(|error| error.to_string())?;
        }
        // Buffer this round's events. Nothing here can block or fail: a client that is behind
        // is paused below, which stops its stream being scheduled rather than ending it.
        for (id, event) in output.events {
            if let Some(endpoint) = &metrics
                && let Some(since) = started.get(&id)
            {
                match &event {
                    GenerationEvent::FirstToken => {
                        endpoint.observe_first_token(since.elapsed().as_secs_f64())
                    }
                    GenerationEvent::Finished { .. } => {
                        endpoint.observe_completed(since.elapsed().as_secs_f64())
                    }
                    _ => {}
                }
            }
            if matches!(event, GenerationEvent::FirstToken) {
                continue;
            }
            let Some(client) = clients.get_mut(&id) else {
                continue;
            };
            if matches!(
                event,
                GenerationEvent::Finished { .. } | GenerationEvent::Error { .. }
            ) {
                client.finished = true;
            }
            // A progress update is optional: a full buffer drops only the update.
            if matches!(event, GenerationEvent::PromptProgress(_))
                && client.pending_bytes >= CLIENT_BUFFER_HIGH_WATER
            {
                continue;
            }
            client.pending_bytes += event_bytes(&event);
            client.pending.push_back(event);
        }
        // Deliver what the writers will take, then decide pause and resume from what is left.
        for (id, client) in clients.iter_mut() {
            client.flush();
            if !client.paused && client.pending_bytes >= CLIENT_BUFFER_HIGH_WATER {
                client.paused = true;
                eprintln!(
                    "[resin-http] {id}: the client is {} bytes behind; pausing the stream",
                    client.pending_bytes
                );
                paused_next.push(id.clone());
            } else if client.paused && client.pending_bytes <= CLIENT_BUFFER_LOW_WATER {
                client.paused = false;
                resumed_next.push(id.clone());
            }
        }
        // A stream whose terminal event has been delivered is done.
        clients.retain(|id, client| {
            let done = client.finished && client.pending.is_empty();
            if done {
                started.remove(id);
            }
            !done
        });
        if closed {
            return Ok(());
        }
        if clients.is_empty() {
            thread::sleep(Duration::from_millis(1));
        }
    }
}
