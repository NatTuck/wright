//! One client's output, and the policy that keeps a slow client from destroying its request.
//!
//! Nothing here knows how a request is served: a client is a `(client_id, GenerationEvent)`
//! stream in and a pause/resume/removal decision out. Both frontends -- the distributed one and
//! the in-process actor -- hand their events to the same dispatcher, so the policy cannot
//! diverge between them again.
//!
//! The policy is: **delivery never fails a request.** A client that stops reading has its
//! stream paused -- the request keeps its KV and its place, and stops holding a running slot --
//! and resumes when the client drains. Only a client that has taken nothing for
//! [`CLIENT_STALL_TIMEOUT`] is closed, and it is told why.

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use resin_http::GenerationEvent;
use tokio::sync::mpsc;

/// Pause once this much of a client's output is waiting for it. 256 kB is roughly a thousand
/// tokens -- about ten to fourteen seconds of generation -- so a client has to stop reading for
/// a long time before its stream stops being scheduled.
const CLIENT_BUFFER_HIGH_WATER: usize = 256 * 1024;

/// Resume once the buffer has drained this far, so a client reading slowly does not make the
/// stream flap between paused and running every round.
const CLIENT_BUFFER_LOW_WATER: usize = 64 * 1024;

/// Close a client whose buffer reaches this, four times the pause point. That is the room the
/// events still in flight need between the pause being decided and the pause landing (a step
/// emits a handful), and it is a real bound on what one client can hold: past it the client is
/// not slow, it is gone. Nothing here lets `pending` grow without limit.
const CLIENT_BUFFER_BYTES: usize = 4 * CLIENT_BUFFER_HIGH_WATER;

/// A client that takes nothing for this long is gone; its stream is closed. Longer than the
/// clients' own timeouts, so a client that gives up disconnects first and this never fires.
const CLIENT_STALL_TIMEOUT: Duration = Duration::from_secs(360);

/// How long the dispatcher waits for work before doing a delivery pass anyway, so that a
/// stall timeout and a stalled client's retry happen without the serving loop's help.
const DISPATCH_TICK: Duration = Duration::from_millis(10);

/// What the serving loop hands the dispatcher. Sending never blocks: the channel is unbounded
/// and the dispatcher is the only consumer.
pub(crate) enum Dispatch {
    /// A request was admitted: from now on this client's events arrive here.
    Open {
        client_id: u64,
        /// The channel the frontend's writer reads, which the dispatcher fills.
        events: mpsc::Sender<GenerationEvent>,
    },
    /// One round's events, in the order the session produced them.
    Events(Vec<(u64, GenerationEvent)>),
}

/// What the dispatcher tells the serving loop, taken once per round.
#[derive(Default)]
pub(crate) struct Control {
    /// Streams whose client fell behind: stop scheduling them, keeping their KV.
    pub(crate) paused: Vec<u64>,
    /// Streams that caught up: schedule them again.
    pub(crate) resumed: Vec<u64>,
    /// Clients that left the frontend. `true` means the request must also be cancelled on its
    /// engine; `false` means it simply finished.
    pub(crate) removed: Vec<(u64, bool)>,
}

impl Control {
    /// Every decision this round, in one take.
    pub(crate) fn take(&mut self) -> (Vec<u64>, Vec<u64>, Vec<(u64, bool)>) {
        (
            std::mem::take(&mut self.paused),
            std::mem::take(&mut self.resumed),
            std::mem::take(&mut self.removed),
        )
    }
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
    ///
    /// One slot is always left free: a stream that has to end must be able to say why, and a
    /// full channel is exactly the state a client that stopped reading is in.
    fn flush(&mut self) {
        let mut progress = false;
        while let Some(event) = self.pending.pop_front() {
            if self.events.capacity() <= 1 {
                self.pending.push_front(event);
                break;
            }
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

    /// End the stream because the client is not taking its output, and tell it so.
    ///
    /// This is not a server failure, so the client is sent [`GenerationEvent::ClientTooSlow`]
    /// rather than an error: a client that retries should know it was the one that stalled.
    /// Delivery is guaranteed by [`Client::flush`] keeping one channel slot free for exactly
    /// this event -- clearing `pending` frees memory, not a slot.
    fn too_slow(&mut self, client_id: u64, reason: String) {
        eprintln!("[resin-http] client {client_id}: {reason}; closing the stream");
        self.pending.clear();
        self.pending_bytes = 0;
        if self
            .events
            .try_send(GenerationEvent::ClientTooSlow {
                message: reason.clone(),
            })
            .is_err()
        {
            // The writer took the reserved slot in the meantime. Nothing more can be done, but
            // the log says the client was not told, so a "stream ended silently" report is not
            // a mystery.
            eprintln!("[resin-http] client {client_id}: it could not be told: {reason}");
        }
    }

    /// The client has taken nothing for [`CLIENT_STALL_TIMEOUT`].
    fn stall(&mut self, client_id: u64) {
        let reason = format!(
            "the client took nothing for {} s",
            CLIENT_STALL_TIMEOUT.as_secs()
        );
        self.too_slow(client_id, reason);
    }

    /// The client is further behind than [`CLIENT_BUFFER_BYTES`].
    fn overflow(&mut self, client_id: u64) {
        let reason = format!(
            "the client fell more than {} bytes behind",
            CLIENT_BUFFER_BYTES
        );
        self.too_slow(client_id, reason);
    }
}

/// Owns every client's output, on a thread of its own.
///
/// Nothing here is on a serving loop's thread, so nothing a client does -- reading slowly,
/// stopping entirely, disconnecting -- can lengthen a step. The loop hands over its events and
/// reads back the pause/resume decisions; `notify` is how it hears that there are any, because
/// a loop that is waiting for work is otherwise asleep.
pub(crate) fn dispatch(
    rx: std::sync::mpsc::Receiver<Dispatch>,
    control: Arc<Mutex<Control>>,
    notify: impl Fn() + Send + 'static,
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
            if client.pending_bytes >= CLIENT_BUFFER_BYTES {
                // Past the bound the comment on `CLIENT_BUFFER_BYTES` promises: this client is
                // not slow, it is gone.
                client.overflow(*client_id);
                removed.push((*client_id, true));
                continue;
            }
            if client.events.is_closed() {
                removed.push((*client_id, true));
            } else if !client.pending.is_empty()
                && client.last_progress.elapsed() >= CLIENT_STALL_TIMEOUT
            {
                client.stall(*client_id);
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
            // A pause or a resume is a reason for another round; the loop may be asleep.
            notify();
        }
        if last {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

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
    /// the channel it reports a decision through.
    type Dispatcher = (
        std::sync::mpsc::Sender<Dispatch>,
        Arc<Mutex<Control>>,
        Vec<mpsc::Receiver<GenerationEvent>>,
        std::sync::mpsc::Receiver<()>,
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
                move || dispatch(rx, control, move || {
                    let _ = wake_tx.send(());
                })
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

    /// A client further behind than the buffer bound is closed, and told why: the bound is real,
    /// not a comment, and the event that says so is not a server error.
    #[test]
    fn a_client_past_the_buffer_bound_is_closed_with_the_reason() {
        let (dispatch, control, mut clients, _wake) = dispatcher(1);
        let mut client = clients.pop().unwrap();
        // 400 x 4 kB is well past the bound, and the channel (64 slots) is full by then.
        dispatch
            .send(Dispatch::Events(
                (0..400).map(|_| (0u64, text(4096))).collect(),
            ))
            .unwrap();
        assert!(wait_until(|| {
            control
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .removed
                .iter()
                .any(|(client_id, cancel)| *client_id == 0 && *cancel)
        }));
        // The client kept one slot free for the reason, so it learns what happened instead of
        // seeing a stream that stopped without a word.
        let mut last = None;
        while let Ok(event) = client.try_recv() {
            last = Some(event);
        }
        match last {
            Some(GenerationEvent::ClientTooSlow { message }) => {
                assert!(message.contains("bytes behind"), "{message}")
            }
            other => panic!("wanted the reason, got {other:?}"),
        }
    }

    /// The stall timeout's event: the same path, reached by no progress rather than by volume.
    #[test]
    fn the_stall_timeout_closes_the_stream_with_the_reason() {
        let (events, mut receiver) = mpsc::channel(2);
        let mut client = Client::new(events);
        client.receive(text(4096));
        client.stall(7);
        assert!(client.pending.is_empty(), "the pending output is dropped");
        assert_eq!(client.pending_bytes, 0);
        match receiver.try_recv().unwrap() {
            GenerationEvent::ClientTooSlow { message } => {
                assert!(message.contains("took nothing for"), "{message}")
            }
            other => panic!("wanted the reason, got {other:?}"),
        }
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
}
