//! The HTTP side of a request's lifecycle: rendering, the parser, stops, scores and the
//! client's channel. The engine side is [`crate::inference`], and the two meet at
//! [`crate::inference::Admit`] and [`crate::inference::Report`]: this module turns a job into an
//! admission and a report into protocol events, and never names an engine request id.
use crate::CompletionReason;
use crate::http_logprobs::Vocabulary;
use crate::http_output::OutputScores;
use crate::http_stop::StopFilter;
use crate::inference::{Admit, Media, Report, Sampling};
use crate::logging::HTTP;
use crate::recipe::{self, NativeRecipe, NativeResponseParser, RenderedPrompt, SharedParser};
use crate::recipe_events;
use crate::recipe_types::{Message, RenderOptions, Tool};
use pyo3::{
    exceptions::{PyAttributeError, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use resin_core::Phase;
use resin_core::engine::{
    StepReport, TokenEvent as EngineTokenEvent, TokenLogprobs as EngineLogprobs,
};
use resin_http::{
    EVENT_QUEUE_CAPACITY, FinishReason, GeneratedTokenLogprob, GenerationEvent, GenerationJob,
    PromptProgress,
};
use resin_recipe::{AttributedEvent, Event as ParsedEvent, FinishReason as ParserFinishReason};
use std::{collections::HashMap, sync::Mutex, time::Instant};
use tokio::sync::mpsc;

fn into_http(event: ParsedEvent) -> GenerationEvent {
    match event {
        ParsedEvent::ReasoningDelta { delta } => GenerationEvent::ReasoningDelta(delta),
        ParsedEvent::TextDelta { delta } => GenerationEvent::TextDelta {
            delta,
            logprobs: Vec::new(),
        },
        ParsedEvent::ToolCallStart { index, id, name } => {
            GenerationEvent::ToolCallStart { index, id, name }
        }
        ParsedEvent::ToolCallArgumentsDelta { index, delta } => {
            GenerationEvent::ToolCallArgumentsDelta { index, delta }
        }
    }
}

enum Parser {
    Native(SharedParser),
    Python {
        object: Py<PyAny>,
        finish: Option<Py<PyAny>>,
    },
}

impl Parser {
    fn new(py: Python<'_>, object: Py<PyAny>) -> PyResult<Self> {
        if let Ok(native) = object.bind(py).cast::<NativeResponseParser>() {
            return Ok(Self::Native(native.borrow().inner.clone()));
        }
        let finish = optional_method(py, &object, "finish")?;
        Ok(Self::Python { object, finish })
    }

    fn token_channel(&self, id: u32) -> Option<&'static str> {
        match self {
            Self::Native(parser) => parser
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .token_channel(id),
            Self::Python { .. } => None,
        }
    }

    fn feed(&self, ids: &[u32]) -> PyResult<Vec<AttributedEvent>> {
        match self {
            Self::Native(parser) => recipe::feed(parser, ids),
            Self::Python { object, .. } => Python::attach(|py| {
                recipe_events::from_python(&object.bind(py).call_method1("feed", (ids,))?)
            }),
        }
    }

    /// Anomalies the grammar worked around. They never reach the client; the caller logs them
    /// against the request so a model misbehaving is still visible in the logs.
    fn take_warnings(&self) -> Vec<String> {
        match self {
            Self::Native(parser) => recipe::take_warnings(parser),
            Self::Python { .. } => Vec::new(),
        }
    }

    fn finish(&self, reason: ParserFinishReason) -> PyResult<Vec<AttributedEvent>> {
        match self {
            Self::Native(parser) => recipe::finish(parser, reason),
            Self::Python { finish, .. } => Python::attach(|py| {
                let Some(method) = finish else {
                    return Ok(Vec::new());
                };
                let reason = match reason {
                    ParserFinishReason::Stop => "stop",
                    ParserFinishReason::Length => "length",
                };
                recipe_events::from_python(&method.bind(py).call1((reason,))?)
            }),
        }
    }
}

fn optional_method(py: Python<'_>, object: &Py<PyAny>, name: &str) -> PyResult<Option<Py<PyAny>>> {
    match object.bind(py).getattr(name) {
        Ok(method) if method.is_callable() => Ok(Some(method.unbind())),
        Ok(_) => Err(PyValueError::new_err(format!(
            "parser.{name} must be callable"
        ))),
        Err(error) if error.is_instance_of::<PyAttributeError>(py) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Coalesce protocol-neutral output across steps, without delaying parsing or stops.
#[derive(Default)]
struct StreamOutput {
    events: Vec<GenerationEvent>,
    scores: Vec<GeneratedTokenLogprob>,
    tokens: u32,
    sent_output: bool,
}

impl StreamOutput {
    fn has_output(&self) -> bool {
        self.events.iter().any(|event| match event {
            GenerationEvent::TextDelta { delta, .. }
            | GenerationEvent::ReasoningDelta(delta)
            | GenerationEvent::ToolCallArgumentsDelta { delta, .. } => !delta.is_empty(),
            GenerationEvent::ToolCallStart { .. } => true,
            _ => false,
        })
    }

    fn ready(&self, interval: u32, finished: bool) -> bool {
        finished
            || self.tokens >= interval
            || (!self.sent_output && self.has_output())
            // Bound noncoalescible lanes even with a large configured interval.
            || self.events.len() >= EVENT_QUEUE_CAPACITY / 2
    }

    /// Move what is ready into the round's events, in order.
    fn flush(&mut self, out: &mut Vec<GenerationEvent>) {
        let has_output = self.has_output();
        out.append(&mut self.events);
        if !self.scores.is_empty() {
            out.push(GenerationEvent::Logprobs(std::mem::take(&mut self.scores)));
        }
        self.sent_output |= has_output;
        self.tokens = 0;
    }
}

struct ActiveRequest {
    /// The request's name in the log: the client's request id, else `http_id`.
    log_id: String,
    parser: Parser,
    stops: StopFilter,
    scores: Option<OutputScores>,
    prompt_logprobs: bool,
    prompt_ids: Vec<u32>,
    started: Instant,
    first_token_at: Option<Instant>,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    last_source: u32,
    stream: StreamOutput,
    admitted_at: Instant,
    /// Prompt tokens computed so far and the launch time attributed to them.
    prefill_tokens: u32,
    prefill_seconds: f64,
    prefill_logged: bool,
    /// This request's tokens per second in each decode step that gave it tokens.
    step_rates: Vec<f64>,
    /// The client asked for `PromptProgress` events.
    return_progress: bool,
    /// The `processed` count of the last progress event sent.
    progress_sent: usize,
    /// The prompt tokens in the KV cache after this pass's newest prefill step, not yet sent.
    progress_pending: Option<usize>,
    /// The engine's step id as of the last report that gave this request tokens; named on the
    /// first-token-EOS warning so a set of such turns can be lined up with the step log.
    step_id: Option<u64>,
    /// The engine sampled EOS as this request's first generated token and ended the turn on
    /// it. Set from the token event itself, not inferred from the finish: a one-token budget
    /// ending at `length` is a client setting, not the model ending the turn.
    first_token_was_eos: bool,
}

impl ActiveRequest {
    /// Queue a `PromptProgress` event for `processed` prompt tokens. The count never goes back
    /// (a prefix restore can recompute some cached tokens) and stops after the first token.
    fn send_progress(&mut self, processed: usize, out: &mut Vec<GenerationEvent>) {
        if !self.return_progress || self.first_token_at.is_some() {
            return;
        }
        let processed = processed.max(self.progress_sent).min(self.input_tokens);
        self.progress_sent = processed;
        out.push(GenerationEvent::PromptProgress(PromptProgress {
            total: self.input_tokens,
            cache: self.cached_tokens,
            processed,
            time_ms: self.admitted_at.elapsed().as_millis() as u64,
        }));
    }

    fn log_prefill_done(&mut self) {
        self.prefill_logged = true;
        let computed = self.input_tokens.saturating_sub(self.cached_tokens);
        log::info!(
            target: HTTP,
            "{}: prefill done: {computed} tokens computed ({} cached) in {:.1} ms ({} tok/s); first token {:.1} ms after admission",
            self.log_id,
            self.cached_tokens,
            self.prefill_seconds * 1e3,
            describe_rate(rate(self.prefill_tokens as f64, self.prefill_seconds)),
            self.admitted_at.elapsed().as_secs_f64() * 1e3,
        );
    }

    fn log_finished(&self, reason: FinishReason, stop_sequence: Option<&str>) {
        let generation = self
            .first_token_at
            .map_or(0.0, |first| first.elapsed().as_secs_f64());
        let mut rates = self.step_rates.clone();
        rates.sort_by(f64::total_cmp);
        let steps = match (rates.first(), rates.last()) {
            (Some(min), Some(max)) => format!(
                "; per step min {} / median {} / max {} tok/s",
                describe_rate(*min),
                describe_rate(rates[rates.len() / 2]),
                describe_rate(*max)
            ),
            _ => String::new(),
        };
        let reason = match reason {
            FinishReason::Stop => match stop_sequence {
                Some(sequence) => format!("stop sequence {sequence:?}"),
                None => "stop".to_owned(),
            },
            FinishReason::Length => "length".to_owned(),
            FinishReason::Cancelled => "cancelled".to_owned(),
        };
        log::info!(
            target: HTTP,
            "{}: finished ({reason}): {} tokens generated in {:.2} s ({} tok/s{steps}); {:.2} s since admission, first token after {:.1} ms",
            self.log_id,
            self.output_tokens,
            generation,
            describe_rate(rate(self.output_tokens as f64, generation)),
            self.admitted_at.elapsed().as_secs_f64(),
            self.first_token_at.map_or(0.0, |first| {
                first.duration_since(self.admitted_at).as_secs_f64() * 1e3
            }),
        );
    }

    /// The turn ended at its very first token. Log only: the response is produced as the
    /// model made it, and nothing on the wire changes. But an empty answer from a model that
    /// should have spoken is the symptom we are hunting (identical greedy runs of one prompt
    /// disagree on whether the turn is empty), and the prompt/cache figures belong on the line
    /// because the condition correlates with cache state. One line per response, at WARN so it
    /// is grep-distinct from the `finished` INFO line beside it.
    fn log_first_token_eos(&self) {
        log::warn!(
            target: HTTP,
            "{}: ended the turn at its first token (empty response): prompt {} tokens, {} cached, step {}",
            self.log_id,
            self.input_tokens,
            self.cached_tokens,
            self.step_id.map_or_else(|| "?".to_owned(), |step| step.to_string())
        );
    }

    fn log_cancelled(&self, why: &str) {
        log::info!(
            target: HTTP,
            "{}: cancelled after {} tokens: {why}",
            self.log_id,
            self.output_tokens
        );
    }
    /// A request the engine failed (a runner refused its row): logged as a failure, not a cancellation,
    /// with the tokens the client did get.
    fn log_failed(&self, why: &str) {
        log::error!(
            target: HTTP,
            "{}: failed after {} tokens: {why}",
            self.log_id,
            self.output_tokens
        );
    }
    fn emit(&mut self, event: AttributedEvent, output: &mut Vec<GenerationEvent>) {
        if let Some(scores) = &mut self.scores {
            for event in scores.push(event) {
                push_event(output, event);
            }
        } else {
            push_event(output, into_http(event.event));
        }
    }

    fn parsed(
        &mut self,
        event: AttributedEvent,
        output: &mut Vec<GenerationEvent>,
    ) -> PyResult<()> {
        validate_spans(&event, self.output_tokens, self.scores.as_ref())?;
        if event
            .spans
            .first()
            .is_some_and(|span| span.token < self.last_source)
        {
            return Err(PyValueError::new_err(
                "response-parser token spans moved backwards",
            ));
        }
        if let Some(last) = event.spans.last() {
            self.last_source = last.token;
        }
        for event in self.stops.push(event) {
            self.emit(event, output);
        }
        Ok(())
    }

    fn flush_stops(&mut self, output: &mut Vec<GenerationEvent>) {
        for event in self.stops.finish() {
            self.emit(event, output);
        }
    }
}

fn rate(tokens: f64, seconds: f64) -> f64 {
    if seconds > 0.0 { tokens / seconds } else { 0.0 }
}

fn describe_rate(rate: f64) -> String {
    if rate >= 100.0 {
        format!("{rate:.0}")
    } else {
        format!("{rate:.1}")
    }
}

/// Take the committed steps' reports: the per-request prefill and decode figures the
/// lifecycle lines report, `PromptProgress` events for the requests that asked for them, and
/// (with `log`) one line per step naming the requests it ran. The reports come from host data
/// the engine keeps at each commit, so none of this touches the step loop.
fn apply_steps(
    active: &mut HashMap<u64, ActiveRequest>,
    reports: Vec<StepReport>,
    log: bool,
    progress_out: &mut Vec<(u64, GenerationEvent)>,
) {
    let mut progress = false;
    for report in reports {
        let seconds = report.elapsed.as_secs_f64();
        let names = if !log {
            String::new()
        } else {
            report
                .rows
                .iter()
                .map(|row| {
                    active.get(&row.request_id).map_or_else(
                        || format!("#{}", row.request_id),
                        |request| request.log_id.clone(),
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        match report.phase {
            Phase::Prefill => {
                let tokens = report
                    .rows
                    .iter()
                    .map(|row| row.scheduled_tokens)
                    .sum::<u32>()
                    .max(1);
                if log {
                    log::debug!(
                    target: HTTP,
                    "step {} prefill: {} rows [{names}]: {tokens} tokens in {:.1} ms ({} tok/s)",
                    report.step,
                    report.rows.len(),
                    seconds * 1e3,
                    describe_rate(rate(f64::from(tokens), seconds)),
                    );
                }
                for row in &report.rows {
                    let Some(request) = active.get_mut(&row.request_id) else {
                        continue;
                    };
                    request.prefill_tokens += row.scheduled_tokens;
                    request.prefill_seconds +=
                        seconds * f64::from(row.scheduled_tokens) / f64::from(tokens);
                    request.step_id = Some(report.step);
                    if request.return_progress {
                        request.progress_pending =
                            Some((row.token_start + row.scheduled_tokens) as usize);
                        progress = true;
                    }
                    if log && (row.sampled_tokens > 0 || row.finished) && !request.prefill_logged {
                        request.log_prefill_done();
                    }
                }
            }
            Phase::Decode => {
                let rows = report.rows.len() as u32;
                let tokens = report
                    .rows
                    .iter()
                    .map(|row| row.sampled_tokens)
                    .sum::<u32>();
                if log && report.draft_tokens > 0 {
                    let drafted = rows * report.draft_tokens;
                    let accepted = tokens.saturating_sub(rows);
                    log::info!(
                        target: HTTP,
                        "step {} verify: {rows} rows [{names}]: {accepted}/{drafted} drafts accepted ({:.0}%), {tokens} tokens in {:.1} ms ({} tok/s)",
                        report.step,
                        100.0 * f64::from(accepted) / f64::from(drafted.max(1)),
                        seconds * 1e3,
                        describe_rate(rate(f64::from(tokens), seconds)),
                    );
                } else if log {
                    log::info!(
                        target: HTTP,
                        "step {} decode: {rows} rows [{names}]: {tokens} tokens in {:.1} ms ({} tok/s)",
                        report.step,
                        seconds * 1e3,
                        describe_rate(rate(f64::from(tokens), seconds)),
                    );
                }
                // The engine's step number and the rows' request ids, so a debug line the runner emits
                // for the same step (`resin::ds41`) pairs with this one: the runner's host breakdown is
                // what a step that is too slow has to be attributed with, and the log ids do not name
                // the same thing the plan does.
                if log && log::log_enabled!(log::Level::Debug) {
                    log::debug!(
                        target: HTTP,
                        "step {} decode: request ids [{}], elapsed {:.1} ms",
                        report.step,
                        report
                            .rows
                            .iter()
                            .map(|row| row.request_id.to_string())
                            .collect::<Vec<_>>()
                            .join(", "),
                        seconds * 1e3,
                    );
                }
                for row in &report.rows {
                    if row.sampled_tokens == 0 || seconds <= 0.0 {
                        continue;
                    }
                    if let Some(request) = active.get_mut(&row.request_id) {
                        request
                            .step_rates
                            .push(f64::from(row.sampled_tokens) / seconds);
                        request.step_id = Some(report.step);
                    }
                }
            }
        }
    }
    // One event per request for this pass: its newest step.
    if progress {
        for (client_id, request) in active.iter_mut() {
            if let Some(processed) = request.progress_pending.take() {
                let mut out = Vec::new();
                request.send_progress(processed, &mut out);
                for event in out {
                    progress_out.push((*client_id, event));
                }
            }
        }
    }
}

/// One frontend's view of the requests it is serving: their prompts, their parsers, their
/// stop sequences, their scores and their clients' channels.
pub(crate) struct Session {
    recipe: Py<PyAny>,
    stop_token_ids: Vec<u32>,
    vocabulary: Vocabulary,
    active: HashMap<u64, ActiveRequest>,
    stream_interval: u32,
    pub(crate) metrics: Option<resin_http::MetricsEndpoint>,
    pub(crate) emit_first_token: bool,
    /// With [`Session::render_aside`]: the thread that renders admitted jobs.
    renderer: Option<Renderer>,
    /// Rendered requests the caller has not handed to an engine yet.
    pending: Vec<Admit>,
    /// This round's protocol events, in order, for the caller to deliver.
    outbox: Vec<(u64, GenerationEvent)>,
    /// Each client's channel. It outlives the request, so that the request's last events --
    /// its terminal one above all -- reach a client whose request has just ended.
    sinks: HashMap<u64, mpsc::Sender<GenerationEvent>>,
}

/// A thread that renders a session's jobs, so that a long prompt's tokenization does not hold the
/// Engine's loop: the loop submits what it has rendered
/// ([`Session::poll_rendered`]).
struct Renderer {
    jobs: std::sync::mpsc::Sender<(u64, bool, GenerationJob)>,
    // (a Mutex: a replica's session lives in a pyclass, which must be Sync)
    done: Mutex<std::sync::mpsc::Receiver<Rendered>>,
    pending: usize,
}

impl Renderer {
    fn new(py: Python<'_>, recipe: &Py<PyAny>, stop_token_ids: &[u32]) -> PyResult<Self> {
        let (jobs, inbox) = std::sync::mpsc::channel::<(u64, bool, GenerationJob)>();
        let (outbox, done) = std::sync::mpsc::channel::<Rendered>();
        let recipe = recipe.clone_ref(py);
        let stops = stop_token_ids.to_vec();
        std::thread::Builder::new()
            .name("wright-render".into())
            .spawn(move || {
                for (client_id, owned, job) in inbox {
                    let rendered = if owned && job.events.is_closed() {
                        Ok((None, None))
                    } else {
                        Python::attach(|py| render(py, &recipe, &stops, &job))
                    };
                    if outbox.send((client_id, owned, job, rendered)).is_err() {
                        break; // the session is gone
                    }
                }
            })
            .map_err(|error| {
                PyRuntimeError::new_err(format!("starting the render thread: {error}"))
            })?;
        Ok(Self {
            jobs,
            done: Mutex::new(done),
            pending: 0,
        })
    }
}

impl Session {
    pub fn new(py: Python<'_>, recipe: Py<PyAny>, stream_interval: u32) -> PyResult<Self> {
        if stream_interval == 0 {
            return Err(PyValueError::new_err(
                "stream_interval must be a positive integer",
            ));
        }
        let vocabulary = Vocabulary::from_recipe(py, &recipe)?;
        let stop_token_ids = if let Ok(native) = recipe.bind(py).cast::<NativeRecipe>() {
            native.borrow().resolved_stop_token_ids()?.to_vec()
        } else {
            recipe.bind(py).getattr("stop_token_ids")?.extract()?
        };
        Ok(Self {
            recipe,
            stop_token_ids,
            vocabulary,
            active: HashMap::new(),
            stream_interval,
            metrics: None,
            renderer: None,
            emit_first_token: false,
            pending: Vec::new(),
            outbox: Vec::new(),
            sinks: HashMap::new(),
        })
    }
    /// Requests in the session: admitted, and admitted but still rendering.
    pub fn active_count(&self) -> usize {
        self.active.len() + self.rendering()
    }
    /// Rendered admissions the caller has not handed to an engine yet: work the loop must
    /// take, or it would wait for a request that is already here.
    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }
    /// Admitted jobs that the render thread has not given back yet.
    pub fn rendering(&self) -> usize {
        self.renderer.as_ref().map_or(0, |r| r.pending)
    }
    /// Render admitted jobs on a thread of their own from now on (`admit` returns at once; the loop calls
    /// [`Session::poll_rendered`]).
    pub fn render_aside(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.renderer.is_none() {
            self.renderer = Some(Renderer::new(py, &self.recipe, &self.stop_token_ids)?);
        }
        Ok(())
    }
    /// Take the admissions of every job that the render thread has rendered.
    pub fn poll_rendered(&mut self, py: Python<'_>) {
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        let mut ready = Vec::new();
        {
            let done = renderer
                .done
                .get_mut()
                .unwrap_or_else(|error| error.into_inner());
            while let Ok(rendered) = done.try_recv() {
                renderer.pending -= 1;
                ready.push(rendered);
            }
        }
        for rendered in ready {
            self.admitted(py, rendered);
        }
    }
    /// Admit a job under the frontend's `client_id`: render it, then queue its admission.
    pub fn admit(&mut self, py: Python<'_>, client_id: u64, job: GenerationJob) {
        self.admit_owned(py, client_id, job, true);
    }

    /// Admit a job whose client's channel belongs to another process -- the replica router's.
    ///
    /// This session keeps no sink for it, so nothing is delivered here: the events leave
    /// through [`Session::take_events`] and the router's dispatcher decides how they reach the
    /// client. That is the whole difference between a frontend that owns its clients and a
    /// replica that only owns their requests.
    pub fn admit_detached(&mut self, py: Python<'_>, client_id: u64, job: GenerationJob) {
        self.admit_owned(py, client_id, job, false);
    }

    fn admit_owned(&mut self, py: Python<'_>, client_id: u64, job: GenerationJob, owned: bool) {
        if let Some(metrics) = &self.metrics {
            metrics.observe_queue_time(job.enqueued_at.elapsed().as_secs_f64());
        }
        if let Some(renderer) = self.renderer.as_mut() {
            if owned && job.events.is_closed() {
                return;
            }
            match renderer.jobs.send((client_id, owned, job)) {
                Ok(()) => {
                    renderer.pending += 1;
                    return;
                }
                // the render thread stopped (it does not, but render here then)
                Err(std::sync::mpsc::SendError((client_id, owned, job))) => {
                    self.renderer = None;
                    return self.admit_owned(py, client_id, job, owned);
                }
            }
        }
        let rendered = Python::attach(|py| render(py, &self.recipe, &self.stop_token_ids, &job));
        self.admitted(py, (client_id, owned, job, rendered));
    }
    /// The admissions this frontend has rendered and not yet handed to an engine.
    pub fn take_admits(&mut self) -> Vec<Admit> {
        std::mem::take(&mut self.pending)
    }
    /// Register a rendered job's request, or tell its client why it was refused.
    fn admitted(&mut self, py: Python<'_>, (client_id, owned, job, rendered): Rendered) {
        let (prepared, tokenized) = match rendered {
            Ok(rendered) => rendered,
            Err(error) => {
                refused(py, client_id, owned, &job, error, &mut self.outbox);
                return;
            }
        };
        if let Some(token_ids) = tokenized {
            let event = GenerationEvent::Tokenized { token_ids };
            if owned {
                let _ = job.events.try_send(event);
            } else {
                // This session does not own the client's channel: the answer leaves with the
                // round's events, like every other one.
                self.outbox.push((client_id, event));
            }
            return;
        }
        let Some(prepared) = prepared else {
            return;
        };
        let Prepared {
            prompt,
            media,
            parser,
            scores,
            stops,
            sampling,
            return_progress,
            prompt_logprobs,
        } = prepared;
        let input_tokens = prompt.len();
        let prompt_ids = prompt.clone();
        if owned {
            self.sinks.insert(client_id, job.events);
        }
        self.pending.push(Admit {
            client_id,
            prompt,
            sampling,
            media,
        });
        self.active.insert(
            client_id,
            ActiveRequest {
                log_id: job.request.log_id().to_owned(),
                parser,
                stops,
                scores,
                prompt_logprobs,
                prompt_ids,
                started: job.enqueued_at,
                first_token_at: None,
                input_tokens,
                cached_tokens: 0,
                output_tokens: 0,
                last_source: 0,
                stream: StreamOutput::default(),
                admitted_at: Instant::now(),
                prefill_tokens: 0,
                prefill_seconds: 0.0,
                prefill_logged: false,
                step_rates: Vec::new(),
                return_progress,
                progress_sent: 0,
                progress_pending: None,
                step_id: None,
                first_token_was_eos: false,
            },
        );
    }

    /// Turn one round's reports into protocol events. Returns the clients whose streams are over
    /// as far as the engine is concerned: the caller cancels them.
    pub fn process(&mut self, reports: Vec<Report>) -> Vec<u64> {
        let mut steps = Vec::new();
        let mut rest = Vec::with_capacity(reports.len());
        // Two reports must precede the round's tokens, and they are taken here rather than
        // relying on their order in the batch:
        //
        // - an admission, whose `Started` and first progress event come before the step the same
        //   round ran for it;
        // - the prompt's logprobs, which belong *before* the finish and must survive a request
        //   that ends in the same round as its prefill scoring (`max_output_tokens: 0`). A
        //   terminal report removes the request from `active`, so a `PromptLogprobs` handled
        //   after one would be dropped for the client that asked for it.
        for report in reports {
            match report {
                Report::Steps(rows) => steps.extend(rows),
                Report::Admitted {
                    client_id,
                    input_tokens,
                    cached_tokens,
                } => self.admitted_client(client_id, input_tokens, cached_tokens),
                Report::PromptLogprobs { client_id, scores } => {
                    self.prompt_logprobs(client_id, scores)
                }
                other => rest.push(other),
            }
        }
        if !steps.is_empty() {
            let log = log::log_enabled!(target: HTTP, log::Level::Info);
            let mut progress = Vec::new();
            apply_steps(&mut self.active, steps, log, &mut progress);
            self.outbox.extend(progress);
        }
        let mut cancel = Vec::new();
        for report in rest {
            match report {
                Report::Steps(_) | Report::Admitted { .. } | Report::Metrics(_) => {}
                Report::Refused {
                    client_id,
                    message,
                    invalid,
                } => {
                    let Some(request) = self.active.remove(&client_id) else {
                        continue;
                    };
                    let message = format!("request admission failed: {message}");
                    if invalid {
                        log::info!(target: HTTP, "{}: {message}", request.log_id);
                    } else {
                        log::error!(target: HTTP, "{}: {message}", request.log_id);
                    }
                    self.outbox.push((
                        client_id,
                        if invalid {
                            GenerationEvent::Rejected { message }
                        } else {
                            GenerationEvent::Error { message }
                        },
                    ));
                }
                Report::Tokens(tokens) => {
                    if let Some(&client_id) = tokens.first().map(|token| &token.request_id)
                        && let Some(over) = self.deliver(client_id, tokens, false)
                    {
                        cancel.push(over);
                    }
                }
                Report::Ended { client_id } => {
                    if let Some(over) = self.deliver(client_id, Vec::new(), true) {
                        cancel.push(over);
                    }
                }
                Report::Failed { client_id, message } => {
                    let Some(request) = self.active.remove(&client_id) else {
                        continue;
                    };
                    if let Some(metrics) = &self.metrics {
                        metrics.observe_completed(request.started.elapsed().as_secs_f64());
                    }
                    request.log_failed("the engine refused its row");
                    self.outbox
                        .push((client_id, GenerationEvent::Error { message }));
                }
                Report::PromptLogprobs { .. } => {
                    unreachable!("the prompt's scores are taken in the pre-pass")
                }
            }
        }
        cancel
    }

    /// The prompt's scores, for a client that asked for them: the first entry is `None` (the
    /// first token has no predecessor), then one per prompt token.
    fn prompt_logprobs(&mut self, client_id: u64, scores: Vec<Option<EngineLogprobs>>) {
        let vocabulary = &self.vocabulary;
        let Some(request) = self.active.get_mut(&client_id) else {
            return;
        };
        if !request.prompt_logprobs {
            return;
        }
        let scores = scores
            .into_iter()
            .zip(&request.prompt_ids)
            .map(|(score, &id)| score.map(|score| vocabulary.token(id, score.logprob)))
            .collect();
        self.outbox
            .push((client_id, GenerationEvent::PromptLogprobs(scores)));
    }

    /// The engine took a request: tell its client, and report the prompt cache.
    fn admitted_client(&mut self, client_id: u64, input_tokens: u32, cached_tokens: u32) {
        let Some(request) = self.active.get_mut(&client_id) else {
            return;
        };
        request.cached_tokens = cached_tokens as usize;
        log::info!(
            target: HTTP,
            "{}: admitted as client #{client_id} after {:.1} ms queued: {input_tokens} prompt tokens, {cached_tokens} cached",
            request.log_id,
            request.started.elapsed().as_secs_f64() * 1e3,
        );
        self.outbox.push((
            client_id,
            GenerationEvent::Started {
                input_tokens: input_tokens as usize,
            },
        ));
        let mut out = Vec::new();
        request.send_progress(cached_tokens as usize, &mut out);
        for event in out {
            self.outbox.push((client_id, event));
        }
    }

    /// Feed one request's tokens to its parser, stops and scores; finish it when it ends.
    /// Returns the client when the engine must cancel it.
    fn deliver(
        &mut self,
        client_id: u64,
        tokens: Vec<EngineTokenEvent>,
        ended: bool,
    ) -> Option<u64> {
        let vocabulary = &self.vocabulary;
        let metrics = self.metrics.as_ref();
        let stream_interval = self.stream_interval;
        let emit_first_token = self.emit_first_token;
        let mut first_token = false;
        let mut finished = ended.then_some(CompletionReason::Length);
        let mut cancel = false;
        let mut queued: Vec<GenerationEvent> = Vec::new();
        let request = self.active.get_mut(&client_id)?;
        if !tokens.is_empty() && request.first_token_at.is_none() {
            request.first_token_at = Some(Instant::now());
            if let Some(metrics) = metrics {
                metrics.observe_first_token(request.started.elapsed().as_secs_f64());
            } else if emit_first_token {
                first_token = true;
            }
        }
        let mut scores = std::mem::take(&mut request.stream.scores);
        let parsed = (|| -> PyResult<Vec<GenerationEvent>> {
            let mut output = std::mem::take(&mut request.stream.events);
            if tokens.is_empty() {
                for event in request.parser.finish(ParserFinishReason::Length)? {
                    request.parsed(event, &mut output)?;
                }
                request.flush_stops(&mut output);
            }
            for token in tokens {
                request.output_tokens += 1;
                request.stream.tokens = request.stream.tokens.saturating_add(1);
                if token.finish_reason == Some(CompletionReason::Stop) && request.output_tokens == 1
                {
                    request.first_token_was_eos = true;
                }
                let channel = if token.logprobs.is_none() {
                    None
                } else {
                    request.parser.token_channel(token.token_id)
                };
                if let Some(logprobs) = &token.logprobs {
                    let score =
                        vocabulary.generated(token.token_id, token.index, channel, logprobs);
                    // Every token with vocabulary bytes is queued, control tokens included:
                    // the join only releases a score to text that covers it, and the turn's
                    // finish reports the trailing ones nothing claimed -- an EOS that ends the
                    // turn has no text to join, and its score must still reach the client.
                    // Reasoning and tool channels are reported by their own raw events.
                    if score.token.bytes.is_some()
                        && !matches!(channel, Some("reasoning" | "tool"))
                        && let Some(output_scores) = &mut request.scores
                    {
                        output_scores.insert(score.clone());
                    }
                    scores.push(score);
                }
                let events = request.parser.feed(&[token.token_id])?;
                for event in events {
                    request.parsed(event, &mut output)?;
                    if request.stops.stopped() {
                        break;
                    }
                }
                if request.stops.stopped() {
                    finished = Some(CompletionReason::Stop);
                    // The engine keeps generating until it hears otherwise; it is told to stop
                    // in the next round, and any token it produced meanwhile is dropped here.
                    cancel = true;
                    break;
                }
                if let Some(reason) = token.finish_reason {
                    finished = Some(reason);
                    for event in request.parser.finish(match reason {
                        CompletionReason::Stop => ParserFinishReason::Stop,
                        CompletionReason::Length => ParserFinishReason::Length,
                    })? {
                        request.parsed(event, &mut output)?;
                    }
                    request.flush_stops(&mut output);
                    if request.stops.stopped() {
                        finished = Some(CompletionReason::Stop);
                    }
                    break;
                }
            }
            if finished.is_some()
                && let Some(scores) = &mut request.scores
            {
                for event in scores.finish() {
                    push_event(&mut output, event);
                }
            }
            Ok(output)
        })();
        // The parser never fails on what the model emitted; it records what it had to work around.
        // Log it against the request, then carry on: the client still gets a response.
        for warning in request.parser.take_warnings() {
            log::warn!(target: HTTP, "{}: {warning}", request.log_id);
        }
        let delivered = match parsed {
            Ok(events) => {
                request.stream.events = events;
                request.stream.scores = scores;
                if request.stream.ready(stream_interval, finished.is_some()) {
                    request.stream.flush(&mut queued);
                }
                true
            }
            Err(error) => {
                let message = format_python_error("response parser failed", error);
                log::warn!(target: HTTP, "{}: {message}", request.log_id);
                queued.push(GenerationEvent::Error { message });
                false
            }
        };
        if first_token {
            queued.push(GenerationEvent::FirstToken);
        }
        if !delivered {
            // The parser failed: this client's stream ends here, and only its own.
            request.log_cancelled("the response parser failed");
            self.outbox
                .extend(queued.into_iter().map(|event| (client_id, event)));
            self.active.remove(&client_id);
            return Some(client_id);
        }
        if let Some(reason) = finished {
            if let Some(sequence) = request.stops.matched() {
                queued.push(GenerationEvent::StopSequence(sequence.to_owned()));
            }
            let reason = match reason {
                CompletionReason::Stop => FinishReason::Stop,
                CompletionReason::Length => FinishReason::Length,
            };
            if let Some(metrics) = metrics {
                metrics.observe_completed(request.started.elapsed().as_secs_f64());
            }
            if log::log_enabled!(target: HTTP, log::Level::Info) {
                request.log_finished(reason, request.stops.matched());
            }
            if request.first_token_was_eos {
                request.log_first_token_eos();
            }
            queued.push(GenerationEvent::Finished {
                reason,
                input_tokens: request.input_tokens,
                cached_tokens: request.cached_tokens,
                output_tokens: request.output_tokens,
                elapsed_ms: request.started.elapsed().as_secs_f64() * 1000.0,
                generation_elapsed_ms: request
                    .first_token_at
                    .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0),
                time_to_first_token_ms: request.first_token_at.map_or(0.0, |first| {
                    first.duration_since(request.started).as_secs_f64() * 1000.0
                }),
            });
            self.active.remove(&client_id);
        }
        self.outbox
            .extend(queued.into_iter().map(|event| (client_id, event)));
        cancel.then_some(client_id)
    }

    /// The clients whose frontend channel closed: the caller cancels their requests.
    pub fn take_disconnected(&mut self) -> Vec<u64> {
        let gone: Vec<u64> = self
            .sinks
            .iter()
            .filter_map(|(&client_id, sink)| sink.is_closed().then_some(client_id))
            .collect();
        for client_id in &gone {
            if let Some(request) = self.active.remove(client_id) {
                request.log_cancelled("the client disconnected");
            }
        }
        gone
    }
    /// This round's protocol events, in order, for a caller that delivers them itself.
    pub fn take_events(&mut self) -> Vec<(u64, GenerationEvent)> {
        std::mem::take(&mut self.outbox)
    }
    /// Forget these clients; the caller cancels their requests on the engine.
    pub fn cancel(&mut self, client_ids: &[u64]) {
        for client_id in client_ids {
            self.sinks.remove(client_id);
            if let Some(request) = self.active.remove(client_id) {
                request.log_cancelled("by the frontend");
            }
        }
    }
    /// The round could not run: every client is told why, and no request is left to serve.
    pub fn fail_all(&mut self, message: &str) {
        for (client_id, _) in self.active.drain() {
            self.outbox.push((
                client_id,
                GenerationEvent::Error {
                    message: message.to_owned(),
                },
            ));
        }
        self.pending.clear();
    }
    pub fn close(&mut self) {
        self.active.clear();
        self.pending.clear();
        self.sinks.clear();
        self.outbox.clear();
    }
}

/// A request rendered for the engine: everything its admission needs before `engine.submit`.
struct Prepared {
    prompt: Vec<u32>,
    media: Option<Media>,
    parser: Parser,
    scores: Option<OutputScores>,
    stops: StopFilter,
    sampling: Sampling,
    return_progress: bool,
    prompt_logprobs: bool,
}

/// A rendered job: None when nothing is to be submitted (a tokenize-only request, answered here, or a
/// client gone before its render).
type Rendered = (
    u64,
    bool,
    GenerationJob,
    PyResult<(Option<Prepared>, Option<Vec<u32>>)>,
);

/// Tell a client why its request was not admitted. Invalid request content (rendering) is the
/// client's error; anything else is the server's.
///
/// A session that does not own the client's channel (a replica's) hands the event to its
/// outbox instead: writing to a channel whose receiver is in another process loses the refusal,
/// and the client then waits for an answer that cannot come.
fn refused(
    py: Python<'_>,
    client_id: u64,
    owned: bool,
    job: &GenerationJob,
    error: PyErr,
    outbox: &mut Vec<(u64, GenerationEvent)>,
) {
    let rejected = error.is_instance_of::<PyValueError>(py)
        || error.is_instance_of::<pyo3::exceptions::PyTypeError>(py);
    let message = format_python_error("request admission failed", error);
    if rejected {
        log::info!(target: HTTP, "{}: {message}", job.request.log_id());
    } else {
        log::error!(target: HTTP, "{}: {message}", job.request.log_id());
    }
    let event = if rejected {
        GenerationEvent::Rejected { message }
    } else {
        GenerationEvent::Error { message }
    };
    if owned {
        let _ = job.events.try_send(event);
    } else {
        outbox.push((client_id, event));
    }
}

/// The recipe's prompt, parser and sampling parameters of `job` (any thread: a native recipe tokenizes
/// without the GIL).
fn render(
    py: Python<'_>,
    recipe: &Py<PyAny>,
    stop_token_ids: &[u32],
    job: &GenerationJob,
) -> PyResult<(Option<Prepared>, Option<Vec<u32>>)> {
    // JSON is an HTTP concern; both native and custom recipes receive the
    // same typed conversation. Native recipes stay inside Rust here.
    let messages = job
        .request
        .messages
        .iter()
        .map(|value| {
            let message = if let Ok(native) = recipe.bind(py).cast::<NativeRecipe>() {
                native.borrow().message_from_wire(py, value)?
            } else {
                Message::from_wire(py, value)?
            };
            Py::new(py, message)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let tools = job
        .request
        .tools
        .iter()
        .map(|value| Py::new(py, Tool::from_wire(value)?))
        .collect::<PyResult<Vec<_>>>()?;
    let options = RenderOptions::from_wire(&serde_json::json!({
        "reasoning_effort": job.request.reasoning_effort,
        "extra": job.request.extra,
    }))?;
    let (token_ids, media, parser) = if let Ok(native) = recipe.bind(py).cast::<NativeRecipe>() {
        let native = native.borrow();
        let rendered = native.render(py, messages, tools, Some(&options))?;
        let parser = Py::new(py, native.create_parser(py, &rendered)?)?.into_any();
        (rendered.token_ids, rendered.media, parser)
    } else {
        let kwargs = PyDict::new(py);
        kwargs.set_item("tools", tools)?;
        kwargs.set_item("options", Py::new(py, options)?)?;
        let rendered = recipe
            .bind(py)
            .call_method("render", (messages,), Some(&kwargs))?;
        let parser = recipe
            .bind(py)
            .call_method1("create_parser", (&rendered,))?
            .unbind();
        let prompt = rendered.cast::<RenderedPrompt>()?.borrow();
        // Custom recipes also return the native prompt container, so media
        // and token ownership cross one well-defined admission boundary.
        (
            prompt.token_ids.clone(),
            prompt.media.as_ref().map(|value| value.clone_ref(py)),
            parser,
        )
    };
    if token_ids.is_empty() {
        return Err(PyValueError::new_err(
            "recipe.render returned an empty token_ids sequence",
        ));
    }
    if job.request.tokenize_only {
        log::info!(
            target: HTTP,
            "{}: tokenized: {} tokens",
            job.request.log_id(),
            token_ids.len()
        );
        // The answer is not a stream: the caller delivers it, because only it knows whether
        // this process owns the client's channel.
        return Ok((None, Some(token_ids)));
    }
    let parser = Parser::new(py, parser)?;
    let scores = job.request.logprobs.then(OutputScores::default);
    let extra = serde_json::to_string(&job.request.extra).map_err(|error| {
        PyValueError::new_err(format!("request options are not serializable: {error}"))
    })?;
    let stops = StopFilter::new(job.request.stop.clone())?;
    // The media payload travels as the tensors it is: the rank that runs the request rebuilds
    // them. Nothing here waits for an engine, so a prompt renders beside the loop.
    let media = match &media {
        Some(media) => Some(Media::from_python(py, media.bind(py))?),
        None => None,
    };
    let sampling = Sampling {
        max_output_tokens: job
            .request
            .max_output_tokens
            .map(u32::try_from)
            .transpose()
            .map_err(|_| PyValueError::new_err("max_output_tokens must fit in a uint32"))?,
        stop_token_ids: stop_token_ids.to_vec(),
        temperature: job.request.temperature,
        top_p: job.request.top_p,
        top_k: job.request.top_k,
        seed: job.request.seed,
        logprobs: job.request.logprobs,
        top_logprobs: job.request.top_logprobs,
        prompt_logprobs: job.request.prompt_logprobs,
        prompt_top_logprobs: 0,
        extra: Some(extra),
    };
    Ok((
        Some(Prepared {
            prompt: token_ids,
            media,
            parser,
            scores,
            stops,
            sampling,
            return_progress: job.request.return_progress,
            prompt_logprobs: job.request.prompt_logprobs,
        }),
        None,
    ))
}

fn format_python_error(context: &str, error: PyErr) -> String {
    format!("{context}: {error}")
}

fn validate_spans(
    event: &AttributedEvent,
    tokens: usize,
    scores: Option<&OutputScores>,
) -> PyResult<()> {
    let length = match &event.event {
        ParsedEvent::TextDelta { delta }
        | ParsedEvent::ReasoningDelta { delta }
        | ParsedEvent::ToolCallArgumentsDelta { delta, .. } => delta.len(),
        ParsedEvent::ToolCallStart { .. } => 0,
    };
    if event.spans.iter().any(|span| {
        span.token as usize >= tokens
            || span.source.start >= span.source.end
            || span.text.start >= span.text.end
            || span.text.end as usize > length
            || scores
                .and_then(|scores| scores.source_len(span.token))
                .is_some_and(|length| span.source.end as usize > length)
    }) || event
        .spans
        .windows(2)
        .any(|pair| pair[0].token > pair[1].token)
    {
        return Err(PyValueError::new_err("invalid response-parser token spans"));
    }
    Ok(())
}

fn push_event(events: &mut Vec<GenerationEvent>, event: GenerationEvent) {
    match (events.last_mut(), event) {
        (
            Some(GenerationEvent::TextDelta { delta, logprobs }),
            GenerationEvent::TextDelta {
                delta: next,
                logprobs: scores,
            },
        ) => {
            delta.push_str(&next);
            logprobs.extend(scores);
        }
        (Some(GenerationEvent::ReasoningDelta(delta)), GenerationEvent::ReasoningDelta(next)) => {
            delta.push_str(&next);
        }
        (
            Some(GenerationEvent::ToolCallArgumentsDelta { index, delta }),
            GenerationEvent::ToolCallArgumentsDelta {
                index: next_index,
                delta: next,
            },
        ) if *index == next_index => delta.push_str(&next),
        (_, event) => events.push(event),
    }
}
