use std::{collections::BTreeMap, time::Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;

/// The effort a request asks for: a named level (`low`, `high`, `max`) or a model-specific
/// integer budget. The recipe owns what it accepts — DSv4.1 takes an integer in 1..=100 as
/// well as the three names, while GLM and GPT-OSS take names only — so the wire carries either
/// shape and the recipe is the validator. Serialising is untagged for the same reason: the
/// engine receives this as the JSON value the client sent, so a number must stay a number.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ReasoningEffort {
    Name(String),
    Number(serde_json::Number),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ConversationRequest {
    pub id: String,
    pub model: String,
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    /// Omission lets the engine use the context budget left by the rendered prompt.
    pub max_output_tokens: Option<usize>,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: Option<u32>,
    pub seed: Option<i64>,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub prompt_logprobs: bool,
    pub routed_dp_rank: Option<usize>,
    pub stop: Vec<String>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub extra: BTreeMap<String, Value>,
    /// Render the prompt and report its tokens (`GenerationEvent::Tokenized`) without
    /// generating: the tokens a generation request with the same body would submit.
    #[serde(default)]
    pub tokenize_only: bool,
    /// Report prompt processing as `GenerationEvent::PromptProgress` events (a streamed
    /// chat completion with `"return_progress": true`).
    #[serde(default)]
    pub return_progress: bool,
    /// The client's `x-request-id` header, which names the request in the log.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_request_id: Option<String>,
}

impl ConversationRequest {
    /// The name the log gives this request: the client's request id, else the generated one.
    pub fn log_id(&self) -> &str {
        self.client_request_id.as_deref().unwrap_or(&self.id)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub const fn openai(self, has_tool_calls: bool) -> &'static str {
        if has_tool_calls {
            "tool_calls"
        } else {
            match self {
                Self::Stop => "stop",
                Self::Length => "length",
                Self::Cancelled => "stop",
            }
        }
    }

    pub const fn anthropic(self, has_tool_calls: bool) -> &'static str {
        if has_tool_calls {
            "tool_use"
        } else {
            match self {
                Self::Stop => "end_turn",
                Self::Length => "max_tokens",
                Self::Cancelled => "end_turn",
            }
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum GenerationEvent {
    /// Internal observation of the first raw output token, before stream
    /// coalescing and parser buffering. HTTP protocol adapters omit this event.
    FirstToken,
    Started {
        input_tokens: usize,
    },
    /// How much of the prompt the engine has processed, for a request with
    /// `return_progress`. Sent at admission and after each prefill step; the sender drops
    /// an update when the client's queue is nearly full, so the stream never waits on one.
    PromptProgress(PromptProgress),
    ReasoningDelta(String),
    TextDelta {
        delta: String,
        /// Scores proven to belong to this visible text, independent of raw-token events.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        logprobs: Vec<GeneratedTokenLogprob>,
    },
    Logprobs(Vec<GeneratedTokenLogprob>),
    PromptLogprobs(Vec<Option<TokenLogprob>>),
    StopSequence(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgumentsDelta {
        index: usize,
        delta: String,
    },
    Finished {
        reason: FinishReason,
        input_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
        elapsed_ms: f64,
        generation_elapsed_ms: f64,
        time_to_first_token_ms: f64,
    },
    /// The rendered prompt of a `tokenize_only` request.
    Tokenized {
        token_ids: Vec<u32>,
    },
    /// Admission refused the request's content (rendering or engine validation, such as a
    /// prompt beyond the context length): a client error, unlike `Error`.
    Rejected {
        message: String,
    },
    Error {
        message: String,
    },
    /// The stream was closed because its client stopped taking output: it is too far behind or
    /// took nothing for too long. Not the server's failure, so a protocol adapter must not
    /// report it as one -- a client that retries needs to know it was the one that stalled.
    ClientTooSlow {
        message: String,
    },
}

/// Prompt processing of one request, in tokens. `processed` counts the prompt tokens in the
/// KV cache, `cache` included, so it starts at `cache` and ends at `total`.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PromptProgress {
    pub total: usize,
    pub cache: usize,
    pub processed: usize,
    /// Milliseconds since the engine admitted the request.
    pub time_ms: u64,
}

/// A vocabulary token, independent of response parsing and UTF-8 buffering.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub token: String,
    pub bytes: Option<Vec<u8>>,
    #[serde(deserialize_with = "deserialize_logprob")]
    pub logprob: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GeneratedTokenLogprob {
    #[serde(flatten)]
    pub token: TokenLogprob,
    pub token_index: usize,
    /// Only populated when the parser can prove the token's semantic channel.
    pub channel: Option<String>,
    pub top_logprobs: Vec<TokenLogprob>,
}

#[derive(Debug)]
pub struct GenerationJob {
    pub request: ConversationRequest,
    pub events: mpsc::Sender<GenerationEvent>,
    /// Frontend queue admission, before recipe rendering and engine submission.
    pub enqueued_at: Instant,
}

#[derive(Debug, Default)]
pub(crate) struct ResponseAccumulator {
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub reasoning: String,
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub logprobs: Vec<GeneratedTokenLogprob>,
    pub content_logprobs: Vec<GeneratedTokenLogprob>,
    pub prompt_logprobs: Vec<Option<TokenLogprob>>,
    pub stop_sequence: Option<String>,
    pub reason: Option<FinishReason>,
    pub elapsed_ms: f64,
    pub generation_elapsed_ms: f64,
    pub time_to_first_token_ms: f64,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub(crate) struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ResponseAccumulator {
    /// Collect one non-streaming result. All wire protocols require an explicit
    /// completion event; dropping the actor's sender is never a partial success.
    pub async fn collect(
        mut receiver: mpsc::Receiver<GenerationEvent>,
    ) -> Result<Self, RequestFailure> {
        let mut response = Self::default();
        while let Some(event) = receiver.recv().await {
            match event {
                GenerationEvent::Error { message } => return Err(RequestFailure::Server(message)),
                GenerationEvent::ClientTooSlow { message } => {
                    return Err(RequestFailure::ClientTooSlow(message));
                }
                GenerationEvent::Rejected { message } => {
                    return Err(RequestFailure::Rejected(message));
                }
                event => response.apply(&event),
            }
            if response.reason.is_some() {
                return Ok(response);
            }
        }
        Err(RequestFailure::Server(
            "the inference engine ended the request without a result".to_owned(),
        ))
    }

    pub fn apply(&mut self, event: &GenerationEvent) {
        match event {
            GenerationEvent::Started { input_tokens } => self.input_tokens = *input_tokens,
            GenerationEvent::ReasoningDelta(delta) => self.reasoning.push_str(delta),
            GenerationEvent::TextDelta { delta, logprobs } => {
                self.text.push_str(delta);
                self.content_logprobs.extend_from_slice(logprobs);
            }
            GenerationEvent::Logprobs(tokens) => self.logprobs.extend_from_slice(tokens),
            GenerationEvent::PromptLogprobs(tokens) => self.prompt_logprobs.clone_from(tokens),
            GenerationEvent::StopSequence(sequence) => self.stop_sequence = Some(sequence.clone()),
            GenerationEvent::ToolCallStart { index, id, name } => {
                if self.tool_calls.len() <= *index {
                    self.tool_calls.resize_with(*index + 1, ToolCall::default);
                }
                self.tool_calls[*index].id.clone_from(id);
                self.tool_calls[*index].name.clone_from(name);
            }
            GenerationEvent::ToolCallArgumentsDelta { index, delta } => {
                if self.tool_calls.len() <= *index {
                    self.tool_calls.resize_with(*index + 1, ToolCall::default);
                }
                self.tool_calls[*index].arguments.push_str(delta);
            }
            GenerationEvent::Finished {
                reason,
                input_tokens,
                cached_tokens,
                output_tokens,
                elapsed_ms,
                generation_elapsed_ms,
                time_to_first_token_ms,
            } => {
                self.reason = Some(*reason);
                self.input_tokens = *input_tokens;
                self.cached_tokens = *cached_tokens;
                self.output_tokens = *output_tokens;
                self.elapsed_ms = *elapsed_ms;
                self.generation_elapsed_ms = *generation_elapsed_ms;
                self.time_to_first_token_ms = *time_to_first_token_ms;
            }
            GenerationEvent::FirstToken
            | GenerationEvent::PromptProgress(_)
            | GenerationEvent::Tokenized { .. }
            | GenerationEvent::Rejected { .. }
            | GenerationEvent::Error { .. }
            | GenerationEvent::ClientTooSlow { .. } => {}
        }
    }
}

/// Why a non-streaming request produced no result.
#[derive(Debug)]
pub(crate) enum RequestFailure {
    /// The request's content was refused at admission (HTTP 400).
    Rejected(String),
    /// The server failed (HTTP 500).
    Server(String),
    /// The client stopped taking output and the stream was closed (HTTP 503): it can retry.
    ClientTooSlow(String),
}

pub(crate) fn json_error(message: impl Into<String>, error_type: &str) -> Value {
    serde_json::json!({
        "error": {
            "message": message.into(),
            "type": error_type,
        }
    })
}

// JSON has no infinity literal. Null preserves a valid negative-infinite score
// across the private coordinator transport without changing finite values.
fn deserialize_logprob<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
    Option::<f32>::deserialize(deserializer).map(|value| value.unwrap_or(f32::NEG_INFINITY))
}
