//! The inference loop: what a rank does between one step and the next, with no HTTP in it.
//!
//! The HTTP frontend renders a request and hands the engine an [`Admit`]: a prompt of token ids,
//! its sampling parameters and its media payload, named by a client id the frontend allocated.
//! The engine submits it, steps, and answers with [`Report`]s: the sampled tokens with their
//! request id rewritten to the client id, the committed steps' rows, and the engine facts a
//! frontend needs but cannot see (cached prompt tokens, prompt logprobs, a refused row).
//!
//! Nothing here names an HTTP type -- no request body, no protocol event, no socket -- and the
//! HTTP crate is not a dependency of this module. The cross-rank payload is these types and
//! nothing else; [`crate::inference_link`] only frames them.

use std::collections::HashMap;

use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict},
};
use resin_core::engine::{
    CompletionReason as EngineCompletionReason, StepReport, TokenEvent as EngineTokenEvent,
    TokenLogprobs as EngineLogprobs,
};

#[cfg(target_os = "linux")]
use crate::inference_link::{COMMAND, Driver, Follower};

/// The end of the link this rank holds.
///
/// Only Linux has a real one: the step channel's peer-credential check is Linux-only, so every
/// other platform serves alone and is refused a link rather than given a silent one. The type
/// lives here, and not in `inference_link`, so that `Inference` has the same shape everywhere.
pub(crate) enum Link {
    /// One rank: nothing crosses a socket.
    Alone,
    /// The replica's first rank, which owns every follower's socket.
    #[cfg(target_os = "linux")]
    Driver(Driver),
    /// A rank that receives its commands from the driver.
    #[cfg(target_os = "linux")]
    Follower(Follower),
}
use crate::{CompletionReason, Engine, RequestLease, SamplingParams, TokenEvent};

/// The sampling parameters an admitted request carries: the inference-domain form of the
/// frontend's `SamplingParams`, which cannot cross a socket (its `extra` is a Python object).
/// `extra` travels as the JSON it was built from, and becomes a Python object again here.
#[derive(Clone, Debug, Default, rkyv::Archive, rkyv::Deserialize, rkyv::Serialize)]
pub(crate) struct Sampling {
    pub(crate) max_output_tokens: Option<u32>,
    pub(crate) stop_token_ids: Vec<u32>,
    pub(crate) temperature: f64,
    pub(crate) top_p: f64,
    pub(crate) top_k: Option<u32>,
    pub(crate) seed: Option<i64>,
    pub(crate) logprobs: bool,
    pub(crate) top_logprobs: usize,
    pub(crate) prompt_logprobs: bool,
    pub(crate) prompt_top_logprobs: usize,
    /// The recipe's render options, as JSON: an opaque pass-through, never interpreted here.
    pub(crate) extra: Option<String>,
}

impl Sampling {
    pub(crate) fn to_params(&self, py: Python<'_>) -> PyResult<Py<SamplingParams>> {
        let extra = match &self.extra {
            Some(text) => {
                let value: serde_json::Value = serde_json::from_str(text).map_err(|error| {
                    PyValueError::new_err(format!("request options are not valid JSON: {error}"))
                })?;
                Some(pythonize::pythonize(py, &value)?.unbind())
            }
            None => None,
        };
        Py::new(
            py,
            SamplingParams::new(
                self.max_output_tokens,
                self.stop_token_ids.clone(),
                self.temperature,
                self.top_p,
                self.top_k,
                self.seed,
                self.logprobs,
                self.top_logprobs,
                self.prompt_logprobs,
                self.prompt_top_logprobs,
                extra,
            )?,
        )
    }
}

/// One tensor of a media payload: its dtype, its shape and its bytes, as the frontend's own
/// media transfer names them. Opaque here; the recipe's media builders read them.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Deserialize, rkyv::Serialize)]
pub(crate) struct MediaBuffer {
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// A prepared media payload (image patches, grids, token positions) in a form that crosses a
/// socket: the recipe's own media descriptor and the tensors it references.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Deserialize, rkyv::Serialize)]
pub(crate) struct Media {
    metadata: Vec<u8>,
    buffers: Vec<MediaBuffer>,
}

impl Media {
    /// The media payload of a rendered prompt, as tensors and a descriptor.
    pub(crate) fn from_python(py: Python<'_>, media: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (metadata, buffers) = crate::media_payload::to_buffers(py, media)?;
        let mut transferred = Vec::with_capacity(buffers.len());
        for buffer in buffers {
            let buffer = buffer.bind(py);
            let dtype: String = buffer.getattr("dtype")?.getattr("str")?.extract()?;
            let shape: Vec<usize> = buffer.getattr("shape")?.extract()?;
            let bytes: Vec<u8> = buffer.call_method0("tobytes")?.extract()?;
            transferred.push(MediaBuffer {
                dtype,
                shape,
                bytes,
            });
        }
        Ok(Self {
            metadata,
            buffers: transferred,
        })
    }

    /// The media payload as the engine's `media` argument.
    pub(crate) fn to_python(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let numpy = py.import("numpy")?;
        let mut buffers = Vec::with_capacity(self.buffers.len());
        for buffer in &self.buffers {
            let flat = numpy.call_method1(
                "frombuffer",
                (PyBytes::new(py, &buffer.bytes), buffer.dtype.as_str()),
            )?;
            let array = flat.call_method1("reshape", (buffer.shape.clone(),))?;
            buffers.push(array.unbind());
        }
        crate::media_payload::from_buffers(py, &self.metadata, buffers)
    }
}

/// One request, as the inference thread sees it: everything the engine needs and nothing the
/// protocol does. `client_id` is the frontend's name for it; the engine never sees that name,
/// and the frontend never sees the engine's request id.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Deserialize, rkyv::Serialize)]
pub(crate) struct Admit {
    pub(crate) client_id: u64,
    pub(crate) prompt: Vec<u32>,
    pub(crate) sampling: Sampling,
    pub(crate) media: Option<Media>,
}

/// What the inference thread is told to do. The frontend allocates every id here.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Deserialize, rkyv::Serialize)]
pub(crate) enum Command {
    Admit(Admit),
    /// These streams are over: release their KV.
    Cancel(Vec<u64>),
    /// These streams' clients fell behind: stop scheduling them, keeping their KV.
    Pause(Vec<u64>),
    /// These streams' clients caught up: schedule them again.
    Resume(Vec<u64>),
    /// Send this rank's own figures with the next round's reports.
    Metrics,
    /// The frontend is gone: stop, and release everything. `error` names why, when the frontend
    /// is going because it failed rather than because it was asked to stop.
    Shutdown { error: Option<String> },
}

/// What the inference thread reports. Model output and engine facts; a request id in a report is
/// a client id.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Deserialize, rkyv::Serialize)]
pub(crate) enum Report {
    /// The engine took the request; `cached_tokens` of its prompt were already cached.
    Admitted {
        client_id: u64,
        input_tokens: u32,
        cached_tokens: u32,
    },
    /// The engine refused the request. `invalid` when the client's own content was at fault.
    Refused {
        client_id: u64,
        message: String,
        invalid: bool,
    },
    /// Sampled tokens, in order.
    Tokens(Vec<EngineTokenEvent>),
    /// Committed steps: the frontend's per-step figures and prompt progress.
    Steps(Vec<StepReport>),
    /// The request ended without another token; the frontend finishes the stream.
    Ended { client_id: u64 },
    /// The engine failed the request after running it (its runner refused the row): the answer
    /// is absent, not shorter, and this names why.
    Failed { client_id: u64, message: String },
    /// This rank's own figures: its engine's snapshot and its replica's runners. A frontend
    /// publishes every rank's, so the frontend needs the ones it cannot see.
    Metrics(Vec<Vec<u8>>),
    /// The prompt's logprobs, after the request ended.
    PromptLogprobs {
        client_id: u64,
        scores: Vec<Option<EngineLogprobs>>,
    },
}

/// A command and the rank whose engine runs it. The frontend's router picks the rank; the
/// inference thread only delivers and applies.
pub(crate) struct Routed {
    pub(crate) rank: u16,
    pub(crate) command: Command,
}

/// One round's outcome.
pub(crate) struct Round {
    pub(crate) reports: Vec<Report>,
    /// The frontend is going away: no more rounds.
    pub(crate) stopping: bool,
    /// Why the frontend went, when it failed rather than being asked to stop.
    pub(crate) failure: Option<String>,
}

/// One request this rank's engine is running.
struct Active {
    engine_id: u64,
    lease: Py<RequestLease>,
    /// The client asked for its prompt's logprobs.
    prompt_logprobs: bool,
    /// The pause state the frontend asked for and the engine has not taken yet.
    ///
    /// A dispatched cohort owns its requests until its step completes, so a pause can arrive at
    /// a moment the scheduler cannot see. The engine says so; this holds the intent until the
    /// next round can assert it again, so a pause is never silently dropped.
    pause_pending: Option<bool>,
}

const WIRE_MAGIC: &[u8; 8] = b"RSNINFR\0";
/// Private same-build protocol: bump when an archived command or report changes.
const WIRE_VERSION: u32 = 1;
const WIRE_HEADER: usize = 20;

fn framed(payload: Vec<u8>) -> Vec<u8> {
    let mut bytes = vec![0u8; WIRE_HEADER];
    let length = payload.len() as u64;
    bytes[..8].copy_from_slice(WIRE_MAGIC);
    bytes[8..12].copy_from_slice(&WIRE_VERSION.to_le_bytes());
    bytes[12..WIRE_HEADER].copy_from_slice(&length.to_le_bytes());
    bytes.extend_from_slice(&payload);
    bytes
}

fn unframed(bytes: &[u8]) -> Result<&[u8], String> {
    if bytes.len() < WIRE_HEADER || &bytes[..8] != WIRE_MAGIC {
        return Err("invalid inference wire format".to_owned());
    }
    if u32::from_le_bytes(bytes[8..12].try_into().unwrap()) != WIRE_VERSION {
        return Err("unsupported inference wire version".to_owned());
    }
    let length = u64::from_le_bytes(bytes[12..WIRE_HEADER].try_into().unwrap());
    if length != (bytes.len() - WIRE_HEADER) as u64 {
        return Err("inference wire length mismatch".to_owned());
    }
    Ok(&bytes[WIRE_HEADER..])
}

fn encode_commands(commands: &[Command]) -> Result<Vec<u8>, String> {
    let mut bytes =
        rkyv::api::high::to_bytes_in::<_, rkyv::rancor::Error>(
            &commands.to_vec(),
            vec![0; WIRE_HEADER],
        )
        .map_err(|error| format!("cannot encode commands: {error}"))?;
    Ok(framed(std::mem::take(&mut bytes)))
}

fn decode_commands(bytes: &[u8]) -> Result<Vec<Command>, String> {
    rkyv::from_bytes::<Vec<Command>, rkyv::rancor::Error>(unframed(bytes)?)
        .map_err(|error| format!("invalid commands: {error}"))
}

fn encode_reports(reports: &[Report]) -> Result<Vec<u8>, String> {
    let mut bytes =
        rkyv::api::high::to_bytes_in::<_, rkyv::rancor::Error>(
            &reports.to_vec(),
            vec![0; WIRE_HEADER],
        )
        .map_err(|error| format!("cannot encode reports: {error}"))?;
    Ok(framed(std::mem::take(&mut bytes)))
}

fn decode_reports(bytes: &[u8]) -> Result<Vec<Report>, String> {
    rkyv::from_bytes::<Vec<Report>, rkyv::rancor::Error>(unframed(bytes)?)
        .map_err(|error| format!("invalid reports: {error}"))
}

/// The engine side of serving: submit, pause, cancel, step. No rendering, no parser, no
/// protocol event, no client socket.
pub(crate) struct Inference {
    engine: Py<Engine>,
    /// The coordinated engine, when several ranks step together: it agrees the phase, supports
    /// an empty participant and propagates the first failure, so the loop needs no gate of its
    /// own. Absent when one engine serves alone.
    stepper: Option<Py<PyAny>>,
    link: Link,
    /// This rank's place in the replica, by the frontend's numbering: 0 owns the clients.
    rank: u16,
    clients: HashMap<u64, Active>,
    /// The reverse of `clients`: the engine's name for a request to the frontend's.
    by_engine: HashMap<u64, u64>,
    /// The frontend asked to stop, or a rank did.
    stopping: bool,
    /// Why the frontend went, when it failed rather than being asked to stop.
    failure: Option<String>,
    /// The frontend asked for this rank's figures with the next round's reports.
    metrics_due: bool,
    closed: bool,
}

impl Inference {
    pub(crate) fn new(
        py: Python<'_>,
        engine: Py<Engine>,
        stepper: Option<Py<PyAny>>,
        link: Link,
        rank: u16,
    ) -> PyResult<Self> {
        engine.bind(py).borrow_mut().enable_step_reports();
        Ok(Self {
            engine,
            stepper,
            link,
            rank,
            clients: HashMap::new(),
            by_engine: HashMap::new(),
            stopping: false,
            failure: None,
            metrics_due: false,
            closed: false,
        })
    }

    pub(crate) fn active_count(&self) -> usize {
        self.clients.len()
    }

    /// Whether this rank's engine has a step to take. A request whose client is paused is not
    /// work: the loop must be able to wait on an engine that is only holding paused streams.
    pub(crate) fn has_work(&self, py: Python<'_>) -> bool {
        self.engine.bind(py).borrow().has_work()
    }

    /// One round: take this round's commands, step, and answer with this round's reports.
    ///
    /// `commands` is the frontend's, on the rank that owns the clients; a rank without clients
    /// takes them off the link instead. The step gate inside [`Inference::step`] is what keeps
    /// the ranks together: no round waits for a barrier of its own.
    pub(crate) fn round(
        &mut self,
        py: Python<'_>,
        commands: Vec<Routed>,
        metrics: Option<Vec<Vec<u8>>>,
    ) -> Result<Round, String> {
        if self.closed {
            return Err("the inference loop is closed".to_owned());
        }
        let mut local = Vec::new();
        let mut shutdown = None;
        match &mut self.link {
            #[cfg(target_os = "linux")]
            Link::Follower(follower) => {
                let (frames, closing) = follower.drain(py)?;
                for payload in frames {
                    local.extend(decode_commands(&payload)?);
                }
                if closing.is_some() {
                    // The driver is closing: no rank steps again, so the engine's own close
                    // gate is the next collective.
                    return Ok(Round {
                        reports: Vec::new(),
                        stopping: true,
                        failure: closing.filter(|text| !text.is_empty()),
                    });
                }
            }
            _ => {
                // One frame per follower per round, even an empty one: a follower reads one
                // frame a round, so a round with nothing to say still has to say it.
                // Annotated, not inferred: the only thing that fills this is the Linux-gated
                // driver arm below, so off Linux nothing would constrain the element type.
                let mut outgoing: Vec<(u16, Vec<Command>)> = Vec::new();
                #[cfg(target_os = "linux")]
                if let Link::Driver(driver) = &self.link {
                    outgoing = driver
                        .followers()
                        .map(|rank| (rank, Vec::<Command>::new()))
                        .collect();
                }
                for Routed { rank, command } in commands {
                    if matches!(command, Command::Metrics) {
                        for (_, list) in outgoing.iter_mut() {
                            list.push(Command::Metrics);
                        }
                        continue;
                    }
                    if let Command::Shutdown { error } = &command {
                        shutdown = Some(error.clone());
                        for (_, list) in outgoing.iter_mut() {
                            list.push(command.clone());
                        }
                        continue;
                    }
                    if rank == self.rank {
                        local.push(command);
                    } else if let Some((_, list)) =
                        outgoing.iter_mut().find(|(peer, _)| *peer == rank)
                    {
                        list.push(command);
                    }
                }
                #[cfg(target_os = "linux")]
                if let Link::Driver(driver) = &mut self.link {
                    // A follower that has already stopped cannot take its commands; what it
                    // says about why arrives with its next report.
                    for (rank, list) in outgoing {
                        let payload = encode_commands(&list)?;
                        let _ = driver.send(rank, COMMAND, &payload);
                    }
                    let _ = driver.flush();
                }
            }
        }
        let mut reports = Vec::new();
        for command in local {
            if let Command::Shutdown { error } = &command {
                shutdown = Some(error.clone());
            }
            self.apply(py, command, &mut reports)?;
        }
        if let Some(metrics) = metrics {
            reports.push(Report::Metrics(metrics));
        }
        let stopping = self.step(py, &mut reports)?;
        if stopping {
            self.stopping = true;
        }
        match &mut self.link {
            #[cfg(target_os = "linux")]
            Link::Driver(driver) => {
                // The step gate synchronises the ranks, so a follower's report follows its step
                // by microseconds; the deadline only covers a follower that has failed.
                let deadline = std::time::Instant::now() + FOLLOW_TIMEOUT;
                let (payloads, closed) = driver.exchange(py, deadline, "the round's reports")?;
                for payload in payloads {
                    reports.extend(decode_reports(&payload)?);
                }
                if closed.is_some() {
                    return Ok(Round {
                        reports,
                        stopping: true,
                        failure: closed.filter(|text| !text.is_empty()),
                    });
                }
            }
            #[cfg(target_os = "linux")]
            Link::Follower(follower) => {
                let payload = encode_reports(&reports)?;
                follower.send(&payload)?;
                reports.clear();
            }
            Link::Alone => {}
        }
        Ok(Round {
            reports,
            stopping,
            failure: self.failure.clone().or(shutdown.flatten()),
        })
    }

    /// Admit one request on this rank's engine; the reports say whether it was taken.
    pub(crate) fn submit(&mut self, py: Python<'_>, admit: Admit) -> Result<Vec<Report>, String> {
        let mut reports = Vec::new();
        self.admit(py, admit, &mut reports)?;
        Ok(reports)
    }

    /// Cancel these clients' requests.
    pub(crate) fn cancel(
        &mut self,
        py: Python<'_>,
        client_ids: &[u64],
    ) -> Result<Vec<Report>, String> {
        let mut reports = Vec::new();
        self.apply(py, Command::Cancel(client_ids.to_vec()), &mut reports)?;
        Ok(reports)
    }

    /// One step on this rank's engine, with the reports only this rank can read. A frontend
    /// that drives one engine directly uses this instead of [`Inference::round`].
    pub(crate) fn run_step(&mut self, py: Python<'_>) -> Result<Vec<Report>, String> {
        let mut reports = Vec::new();
        self.step(py, &mut reports)?;
        Ok(reports)
    }

    /// Apply one command; anything it establishes is a report for this round.
    fn apply(
        &mut self,
        py: Python<'_>,
        command: Command,
        reports: &mut Vec<Report>,
    ) -> Result<(), String> {
        match command {
            Command::Admit(admit) => self.admit(py, admit, reports),
            Command::Cancel(ids) => {
                for client_id in ids {
                    let Some(active) = self.clients.remove(&client_id) else {
                        continue;
                    };
                    self.by_engine.remove(&active.engine_id);
                    Python::attach(|py| {
                        self.engine
                            .bind(py)
                            .borrow_mut()
                            .cancel(py, active.lease.bind(py).borrow())
                    })
                    .map_err(|error| format!("cancelling a request failed: {error}"))?;
                }
                Ok(())
            }
            Command::Pause(ids) => {
                self.set_paused(py, &ids, true)?;
                Ok(())
            }
            Command::Resume(ids) => {
                self.set_paused(py, &ids, false)?;
                Ok(())
            }
            Command::Metrics => {
                self.metrics_due = true;
                Ok(())
            }
            Command::Shutdown { error } => {
                self.stopping = true;
                if error.is_some() {
                    self.failure = error;
                }
                Ok(())
            }
        }
    }


    fn admit(
        &mut self,
        py: Python<'_>,
        admit: Admit,
        reports: &mut Vec<Report>,
    ) -> Result<(), String> {
        let client_id = admit.client_id;
        if self.clients.contains_key(&client_id) {
            return Err(format!("client {client_id} is already admitted"));
        }
        let input_tokens = admit.prompt.len() as u32;
        let result = (|| -> PyResult<(Py<RequestLease>, u64, u32)> {
            let sampling = admit.sampling.to_params(py)?;
            let media = match &admit.media {
                Some(media) => Some(media.to_python(py)?),
                None => None,
            };
            let lease = self.engine.bind(py).borrow_mut().submit(
                py,
                Some(admit.prompt.clone()),
                0,
                None,
                Some(sampling),
                media,
                None,
            )?;
            let (engine_id, cached_tokens) = {
                let lease_ref = lease.bind(py).borrow();
                (lease_ref.request_id(), lease_ref.cached_tokens())
            };
            Ok((lease, engine_id, cached_tokens))
        })();
        match result {
            Ok((lease, engine_id, cached_tokens)) => {
                let prompt_logprobs = admit.sampling.prompt_logprobs;
                self.by_engine.insert(engine_id, client_id);
                self.clients.insert(
                    client_id,
                    Active {
                        engine_id,
                        lease,
                        prompt_logprobs,
                        pause_pending: None,
                    },
                );
                reports.push(Report::Admitted {
                    client_id,
                    input_tokens,
                    cached_tokens,
                });
                Ok(())
            }
            Err(error) => {
                // The client's own content is the client's error; anything else is the engine's.
                let invalid = error.is_instance_of::<PyValueError>(py)
                    || error.is_instance_of::<pyo3::exceptions::PyTypeError>(py);
                reports.push(Report::Refused {
                    client_id,
                    message: format!("{error}"),
                    invalid,
                });
                Ok(())
            }
        }
    }

    /// One step, and the reports that only this rank can read from the engine.
    fn step(&mut self, py: Python<'_>, reports: &mut Vec<Report>) -> Result<bool, String> {
        let (events, stopping) = match &self.stepper {
            Some(stepper) => {
                let kwargs = PyDict::new(py);
                kwargs
                    .set_item("stopping", self.stopping)
                    .map_err(|error| error.to_string())?;
                let stepped = stepper
                    .bind(py)
                    .call_method("step", (), Some(&kwargs))
                    .map_err(|error| message(py, error))?;
                let events: Vec<Py<TokenEvent>> = stepped
                    .extract()
                    .map_err(|error| format!("the engine returned no token events: {error}"))?;
                let stopping: bool = stepper
                    .bind(py)
                    .getattr("stopping")
                    .and_then(|value| value.extract())
                    .map_err(|error| format!("the engine agreed no phase: {error}"))?;
                (events, stopping)
            }
            None => {
                let mut engine = self.engine.bind(py).borrow_mut();
                let events = if engine.has_work() {
                    engine
                        .step(py, None, true)
                        .map_err(|error| message(py, error))?
                } else {
                    Vec::new()
                };
                (events, self.stopping)
            }
        };
        // A pause that arrived while the step was in flight could not reach its request; the
        // step has completed, so assert it again now rather than trusting an edge.
        self.reassert_pauses(py);
        // The steps come out of the engine before any client is forgotten, so that the round
        // that finishes a request still reports the step that finished it.
        let steps = self.engine.bind(py).borrow_mut().take_step_reports();
        if !steps.is_empty() {
            let translated = steps
                .into_iter()
                .filter_map(|mut report| {
                    report.rows.retain_mut(|row| {
                        let Some(&client_id) = self.by_engine.get(&row.request_id) else {
                            return false;
                        };
                        row.request_id = client_id;
                        true
                    });
                    (!report.rows.is_empty()).then_some(report)
                })
                .collect::<Vec<_>>();
            if !translated.is_empty() {
                reports.push(Report::Steps(translated));
            }
        }
        let mut grouped: HashMap<u64, Vec<EngineTokenEvent>> = HashMap::new();
        let mut ended = Vec::new();
        for event in events {
            let event = event.bind(py).borrow();
            let Some(&client_id) = self.by_engine.get(&event.request_id) else {
                continue;
            };
            let terminal = event.finished || event.finish_reason.is_some();
            grouped.entry(client_id).or_default().push(engine_event(&event));
            if terminal {
                ended.push(client_id);
            }
        }
        for (client_id, mut tokens) in grouped {
            for token in &mut tokens {
                token.request_id = client_id;
            }
            reports.push(Report::Tokens(tokens));
        }
        // A request the engine failed has no answer to finish: report that, not a shorter one.
        let failed: Vec<u64> = self
            .clients
            .iter()
            .filter_map(|(&client_id, active)| {
                active
                    .lease
                    .bind(py)
                    .borrow()
                    .failure()
                    .map(|message| (client_id, message))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|(client_id, message)| {
                reports.push(Report::Failed { client_id, message });
                client_id
            })
            .collect();
        for client_id in failed {
            self.finish(py, client_id, reports, false);
        }
        // A lease that is done with no token this round ended without one: the frontend's
        // stream finishes here (its stop filter may still flush).
        let quiet: Vec<u64> = self
            .clients
            .iter()
            .filter(|(client_id, active)| {
                !ended.contains(client_id) && active.lease.bind(py).borrow().done()
            })
            .map(|(&client_id, _)| client_id)
            .collect();
        for client_id in quiet {
            reports.push(Report::Ended { client_id });
            self.finish(py, client_id, reports, true);
        }
        for client_id in ended {
            self.finish(py, client_id, reports, true);
        }
        Ok(stopping)
    }

    /// Stop tracking a request, reporting its prompt's logprobs when the client asked for them.
    fn finish(
        &mut self,
        py: Python<'_>,
        client_id: u64,
        reports: &mut Vec<Report>,
        logprobs: bool,
    ) {
        let Some(active) = self.clients.remove(&client_id) else {
            return;
        };
        self.by_engine.remove(&active.engine_id);
        if !logprobs || !active.prompt_logprobs {
            return;
        }
        let scores = active
            .lease
            .bind(py)
            .borrow()
            .prompt_logprobs()
            .unwrap_or_default()
            .into_iter()
            .map(|score| score.map(|score| score.inner))
            .collect();
        reports.push(Report::PromptLogprobs { client_id, scores });
    }

    /// Pause or resume these clients' streams. Returns whether the engine took every one now;
    /// the ones it could not are asserted again after the next step.
    pub(crate) fn set_paused(
        &mut self,
        py: Python<'_>,
        client_ids: &[u64],
        paused: bool,
    ) -> Result<bool, String> {
        let mut engine = self.engine.bind(py).borrow_mut();
        let mut applied = true;
        for client_id in client_ids {
            let Some(active) = self.clients.get_mut(client_id) else {
                continue;
            };
            if engine.set_paused_request(active.engine_id, paused) {
                active.pause_pending = None;
            } else {
                active.pause_pending = Some(paused);
                applied = false;
            }
        }
        Ok(applied)
    }

    /// Assert again every pause the engine refused. Called once a step has completed, when the
    /// requests it held are back where `set_paused` can reach them.
    fn reassert_pauses(&mut self, py: Python<'_>) {
        if !self.clients.values().any(|active| active.pause_pending.is_some()) {
            return;
        }
        let mut engine = self.engine.bind(py).borrow_mut();
        for active in self.clients.values_mut() {
            let Some(paused) = active.pause_pending else {
                continue;
            };
            if engine.set_paused_request(active.engine_id, paused) {
                active.pause_pending = None;
            }
        }
    }

    /// Cancel every request this rank runs. The frontend is going away; the engine is closed by
    /// its own collective gate afterwards.
    // `error` reaches the link's peer, and there is no link off Linux.
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub(crate) fn close(&mut self, error: Option<&str>) -> Result<(), String> {
        // A follower cannot see the frontend fail: tell it, so that both ranks stop for the
        // same reason instead of one of them reading a closed socket.
        match &mut self.link {
            #[cfg(target_os = "linux")]
            Link::Driver(driver) => {
                let _ = driver.closing(error);
            }
            #[cfg(target_os = "linux")]
            Link::Follower(follower) => {
                let _ = follower.closing(error);
            }
            Link::Alone => {}
        }
        let clients = std::mem::take(&mut self.clients);
        self.by_engine.clear();
        self.closed = true;
        for active in clients.into_values() {
            Python::attach(|py| {
                self.engine
                    .bind(py)
                    .borrow_mut()
                    .cancel(py, active.lease.bind(py).borrow())
            })
            .map_err(|error| format!("cancelling a request failed: {error}"))?;
        }
        match &mut self.link {
            #[cfg(target_os = "linux")]
            Link::Driver(driver) => driver.close(),
            #[cfg(target_os = "linux")]
            Link::Follower(follower) => follower.close(),
            Link::Alone => {}
        }
        Ok(())
    }
}

/// A Python error's own message, without its exception type: a caller that re-raises it in a
/// type of its own must not say "RuntimeError: RuntimeError: ...".
fn message(py: Python<'_>, error: PyErr) -> String {
    error
        .value(py)
        .str()
        .map(|text| text.to_string())
        .unwrap_or_else(|_| error.to_string())
}

/// A peer that sends no report for this long has failed.
const FOLLOW_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

fn engine_event(event: &TokenEvent) -> EngineTokenEvent {
    EngineTokenEvent {
        request_id: event.request_id,
        token_id: event.token_id,
        index: event.index,
        finished: event.finished,
        finish_reason: event.finish_reason.map(|reason| match reason {
            CompletionReason::Stop => EngineCompletionReason::Stop,
            CompletionReason::Length => EngineCompletionReason::Length,
        }),
        logprobs: event.logprobs.clone(),
    }
}

/// The inference loop as a Python object: one round per call, driven by the serving loop.
#[pyclass(name = "_Inference", module = "resin._resin")]
pub(crate) struct NativeInference {
    inner: std::sync::Mutex<Inference>,
}

#[pymethods]
impl NativeInference {
    /// Join this replica's other ranks over `path` (a follower) or listen for them (rank 0).
    /// Without `path` the rank serves alone.
    #[new]
    #[pyo3(signature = (
        engine,
        *,
        stepper = None,
        path = None,
        token = None,
        followers = Vec::new(),
        rank = 0,
        timeout = 600.0
    ))]
    #[allow(clippy::too_many_arguments)]
    // `timeout` bounds the link's accept and connect, and there is no link off Linux.
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    fn new(
        py: Python<'_>,
        engine: Py<Engine>,
        stepper: Option<Py<PyAny>>,
        path: Option<std::path::PathBuf>,
        token: Option<Vec<u8>>,
        followers: Vec<u16>,
        rank: u16,
        timeout: f64,
    ) -> PyResult<Self> {
        let link = match (path, token) {
            (None, None) => Link::Alone,
            #[cfg(target_os = "linux")]
            (Some(path), Some(token)) => {
                if rank == 0 {
                    if followers.is_empty() {
                        Link::Alone
                    } else {
                        let mut listener = crate::step_channel::Listener::new(
                            path,
                            token,
                            followers.clone(),
                        )?;
                        let joined = listener.accept(py, timeout)?;
                        Link::Driver(Driver::new(
                            joined.into_iter().map(|(peer, _)| peer).collect(),
                        ))
                    }
                } else {
                    let peer =
                        crate::step_channel::connect(py, &path, &token, rank, &[], timeout)?;
                    Link::Follower(Follower::new(peer))
                }
            }
            // Refused, not silently dropped: a rank that is told to join a link and does not
            // would serve alone while its peers wait for it.
            #[cfg(not(target_os = "linux"))]
            (Some(_), Some(_)) => {
                return Err(PyRuntimeError::new_err(
                    "the inference link needs Linux: the step channel's peer check is Linux-only",
                ));
            }
            _ => {
                return Err(PyValueError::new_err(
                    "the inference link needs both a path and a token",
                ));
            }
        };
        Ok(Self {
            inner: std::sync::Mutex::new(Inference::new(py, engine, stepper, link, rank)?),
        })
    }

    /// One round of the loop on a rank that the frontend does not drive. Returns whether the
    /// ranks agreed to stop, after which every rank closes its engine.
    #[pyo3(signature = (*, metrics = None))]
    fn round(
        &self,
        py: Python<'_>,
        metrics: Option<Vec<Vec<u8>>>,
    ) -> PyResult<(bool, Option<String>, bool)> {
        let mut inference = self.core();
        let wanted = std::mem::take(&mut inference.metrics_due);
        inference
            .round(py, Vec::new(), metrics)
            .map(|round| (round.stopping, round.failure, wanted))
            .map_err(PyRuntimeError::new_err)
    }

    /// Ask the ranks to stop at the next round boundary: a follower's request, which the
    /// engine's own step gate carries to every rank.
    fn request_stop(&self) {
        self.core().stopping = true;
    }

    /// Cancel every request and close the sockets. The engine's own close gate follows.
    #[pyo3(signature = (*, error = None))]
    fn close(&self, error: Option<String>) -> PyResult<()> {
        self.core()
            .close(error.as_deref())
            .map_err(PyRuntimeError::new_err)
    }

    /// Requests this rank's engine is running.
    #[getter]
    fn active_count(&self) -> usize {
        self.core().active_count()
    }

    /// Whether this rank has anything to step.
    fn has_work(&self, py: Python<'_>) -> bool {
        self.core().has_work(py)
    }

    fn __repr__(&self) -> String {
        let inference = self.core();
        format!(
            "_Inference(rank={}, active={}, stopping={})",
            inference.rank,
            inference.clients.len(),
            inference.stopping
        )
    }
}

impl NativeInference {
    pub(crate) fn core(&self) -> std::sync::MutexGuard<'_, Inference> {
        self.inner.lock().unwrap_or_else(|error| error.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampling() -> Sampling {
        Sampling {
            max_output_tokens: Some(4),
            stop_token_ids: vec![2],
            temperature: 0.5,
            top_p: 0.9,
            top_k: Some(8),
            seed: Some(3),
            logprobs: true,
            top_logprobs: 2,
            prompt_logprobs: false,
            prompt_top_logprobs: 0,
            extra: Some(r#"{"reasoning_effort":"low"}"#.to_owned()),
        }
    }

    #[test]
    fn commands_survive_the_wire_with_their_ids_and_bytes() {
        let admit = Admit {
            client_id: 7,
            prompt: (0..1000).collect(),
            sampling: sampling(),
            media: Some(Media {
                metadata: vec![1, 2, 3],
                buffers: vec![MediaBuffer {
                    dtype: "<f4".to_owned(),
                    shape: vec![2, 3],
                    bytes: (0..24).collect(),
                }],
            }),
        };
        let commands = vec![
            Command::Admit(admit),
            Command::Cancel(vec![1, 2]),
            Command::Pause(vec![3]),
            Command::Resume(vec![4]),
            Command::Metrics,
            Command::Shutdown {
                error: Some("a reason".to_owned()),
            },
        ];
        let bytes = encode_commands(&commands).unwrap();
        assert_eq!(&bytes[..8], WIRE_MAGIC);
        let decoded = decode_commands(&bytes).unwrap();
        assert_eq!(decoded.len(), 6);
        match &decoded[0] {
            Command::Admit(admit) => {
                assert_eq!(admit.client_id, 7);
                assert_eq!(admit.prompt.len(), 1000);
                assert_eq!(admit.sampling.stop_token_ids, vec![2]);
                assert_eq!(admit.sampling.temperature, 0.5);
                assert_eq!(admit.sampling.extra.as_deref(), Some(r#"{"reasoning_effort":"low"}"#));
                let media = admit.media.as_ref().unwrap();
                assert_eq!(media.metadata, vec![1, 2, 3]);
                assert_eq!(media.buffers[0].shape, vec![2, 3]);
                assert_eq!(media.buffers[0].bytes.len(), 24);
            }
            other => panic!("wanted an admission, got {other:?}"),
        }
        assert!(matches!(decoded[4], Command::Metrics));
        match &decoded[5] {
            Command::Shutdown { error } => assert_eq!(error.as_deref(), Some("a reason")),
            other => panic!("wanted a shutdown, got {other:?}"),
        }
    }

    #[test]
    fn reports_survive_the_wire_with_client_ids() {
        let reports = vec![
            Report::Admitted {
                client_id: 1,
                input_tokens: 9,
                cached_tokens: 4,
            },
            Report::Tokens(vec![EngineTokenEvent {
                request_id: 1,
                token_id: 12,
                index: 3,
                finished: true,
                finish_reason: Some(EngineCompletionReason::Stop),
                logprobs: Some(EngineLogprobs {
                    logprob: -0.5,
                    top_logprobs: vec![(12, -0.5)],
                    target_logprobs: Vec::new(),
                }),
            }]),
            Report::Metrics(vec![b"one".to_vec(), b"two".to_vec()]),
            Report::Ended { client_id: 2 },
            Report::Failed {
                client_id: 3,
                message: "refused".to_owned(),
            },
            Report::PromptLogprobs {
                client_id: 4,
                scores: vec![None, Some(EngineLogprobs {
                    logprob: -1.0,
                    top_logprobs: Vec::new(),
                    target_logprobs: Vec::new(),
                })],
            },
        ];
        let bytes = encode_reports(&reports).unwrap();
        let decoded = decode_reports(&bytes).unwrap();
        assert_eq!(decoded.len(), 6);
        match &decoded[1] {
            Report::Tokens(tokens) => {
                assert_eq!(tokens[0].request_id, 1);
                assert_eq!(tokens[0].finish_reason, Some(EngineCompletionReason::Stop));
                assert_eq!(tokens[0].logprobs.as_ref().unwrap().top_logprobs, vec![(12, -0.5)]);
            }
            other => panic!("wanted tokens, got {other:?}"),
        }
        match &decoded[2] {
            Report::Metrics(rows) => assert_eq!(rows.len(), 2),
            other => panic!("wanted metrics, got {other:?}"),
        }
        match &decoded[5] {
            Report::PromptLogprobs { scores, .. } => assert_eq!(scores.len(), 2),
            other => panic!("wanted prompt logprobs, got {other:?}"),
        }
    }

    #[test]
    fn a_payload_that_is_not_this_protocol_is_refused() {
        assert!(decode_commands(b"").is_err());
        assert!(decode_commands(b"RSNINFR\0").is_err());
        let mut bytes = encode_commands(&[Command::Shutdown { error: None }]).unwrap();
        bytes[8] = 99;
        assert!(decode_commands(&bytes).unwrap_err().contains("version"));
        let mut bytes = encode_reports(&[Report::Ended { client_id: 1 }]).unwrap();
        bytes.pop();
        assert!(decode_reports(&bytes).unwrap_err().contains("length"));
    }
}
