//! Join visible text with complete source-token scores after parser/stop buffering.
use std::collections::VecDeque;

use resin_http::{GeneratedTokenLogprob, GenerationEvent};
use resin_recipe::{AttributedEvent, AttributedText, Event};

#[derive(Default)]
pub(crate) struct OutputScores {
    // Scores arrive in generated-token order; retain capacity across emissions.
    tokens: VecDeque<GeneratedTokenLogprob>,
    pending: AttributedText,
    retired_before: usize,
    /// The turn produced something the client can see: text, reasoning or a tool call. A turn
    /// that produced nothing is the one case `finish` reports scores for.
    delivered: bool,
}

impl OutputScores {
    pub fn insert(&mut self, token: GeneratedTokenLogprob) {
        if token.token_index >= self.retired_before && token.token.bytes.is_some() {
            self.tokens.push_back(token);
        }
    }

    fn position(&self, token: u32) -> Option<usize> {
        self.tokens
            .binary_search_by_key(&(token as usize), |score| score.token_index)
            .ok()
    }

    pub fn source_len(&self, token: u32) -> Option<usize> {
        let score = &self.tokens[self.position(token)?];
        score.token.bytes.as_ref().map(Vec::len)
    }

    pub fn push(&mut self, attributed: AttributedEvent) -> Vec<GenerationEvent> {
        let AttributedEvent { event, spans } = attributed;
        if let Event::TextDelta { delta } = event {
            if delta.is_empty() {
                return Vec::new();
            }
            self.delivered = true;
            if spans.is_empty() {
                let mut output = self.finish_text();
                output.push(GenerationEvent::TextDelta {
                    delta,
                    logprobs: Vec::new(),
                });
                return output;
            }
            self.pending.push(AttributedText { text: delta, spans });
            let mut boundary = self.pending.len();
            if let Some(last) = self.pending.spans.last() {
                let mut covered = 0;
                let mut start = boundary;
                let mut contiguous = true;
                for span in self
                    .pending
                    .spans
                    .iter()
                    .filter(|span| span.token == last.token)
                {
                    start = start.min(span.text.start as usize);
                    contiguous &= span.source.start == covered;
                    covered = span.source.end;
                }
                // Only a missing trailing suffix can still complete this token.
                if contiguous
                    && self
                        .source_len(last.token)
                        .is_some_and(|len| (covered as usize) < len)
                {
                    boundary = start;
                    // Split UTF-8 scalars connect tokens. Keep the entire source
                    // token connected to a held character, without a range map.
                    loop {
                        let previous = boundary;
                        while !self.pending.is_char_boundary(boundary) {
                            boundary -= 1;
                        }
                        for group in self.pending.spans.chunk_by(|a, b| a.token == b.token) {
                            let start = group.iter().map(|s| s.text.start as usize).min().unwrap();
                            let end = group.iter().map(|s| s.text.end as usize).max().unwrap();
                            if start < boundary && end > boundary {
                                boundary = start;
                            }
                        }
                        if boundary == previous {
                            break;
                        }
                    }
                }
            }
            return self.emit(boundary).into_iter().collect();
        }
        self.delivered = true;
        let mut output = self.finish_text();
        if let Some(last) = spans.last() {
            self.retire(last.token as usize + 1);
        }
        output.push(match event {
            Event::ReasoningDelta { delta } => GenerationEvent::ReasoningDelta(delta),
            Event::ToolCallStart { index, id, name } => {
                GenerationEvent::ToolCallStart { index, id, name }
            }
            Event::ToolCallArgumentsDelta { index, delta } => {
                GenerationEvent::ToolCallArgumentsDelta { index, delta }
            }
            Event::TextDelta { .. } => unreachable!(),
        });
        output
    }

    /// End the turn: emit the text still held. For a turn that delivered NOTHING -- no text, no
    /// reasoning, no tool call -- also report the scores still queued.
    ///
    /// That second half is the fix for a silent loss, and it is scoped to exactly the empty turn.
    /// A score joins a `TextDelta` only when the delta's spans cover a whole source token, and a
    /// control token that ends the turn (EOS) produces no delta at all: the grammar consumes it.
    /// So a bare EOS as the first sampled token left `logprobs.content` empty, and a client could
    /// not tell a confident stop from a near-tie that flipped to EOS -- the reading needed when
    /// identical greedy runs disagree on whether a turn is empty. In that turn the queued scores
    /// are the only record of what the model did, so they are reported (as a `TextDelta` with an
    /// empty delta, the way every adapter carries text scores), with each token's own channel.
    ///
    /// A turn that delivered anything is left exactly as before: its text retired every score up
    /// to its last token, the EOS after it is NOT reported, and the rule that scores travel with
    /// their visible text, never later in an empty delta, holds (tests/test_http_logprobs.py).
    /// A header-only turn counts as empty: it is the same "the turn produced nothing" fact.
    pub fn finish(&mut self) -> Vec<GenerationEvent> {
        let mut output = self.finish_text();
        if self.delivered {
            self.tokens.clear();
            return output;
        }
        let mut rest: Vec<_> = std::mem::take(&mut self.tokens).into_iter().collect();
        rest.sort_by_key(|score| score.token_index);
        if !rest.is_empty() {
            output.push(GenerationEvent::TextDelta {
                delta: String::new(),
                logprobs: rest,
            });
        }
        output
    }

    fn finish_text(&mut self) -> Vec<GenerationEvent> {
        self.emit(self.pending.len()).into_iter().collect()
    }

    fn emit(&mut self, boundary: usize) -> Option<GenerationEvent> {
        if boundary == 0 {
            return None;
        }
        let text = self.pending.take(boundary);
        let mut logprobs = Vec::new();
        for group in text.spans.chunk_by(|a, b| a.token == b.token) {
            let token = group[0].token;
            let mut covered = 0;
            let contiguous = group.iter().all(|span| {
                let adjacent = covered == span.source.start;
                covered = span.source.end;
                adjacent
            });
            if contiguous
                && self.source_len(token) == Some(covered as usize)
                && let Some(position) = self.position(token)
            {
                let mut score = self.tokens.remove(position).unwrap();
                score.channel = Some("content".to_owned());
                logprobs.push(score);
            }
        }
        if let Some(last) = text.spans.last() {
            self.retire(last.token as usize + 1);
        }
        Some(GenerationEvent::TextDelta {
            delta: text.text,
            logprobs,
        })
    }

    fn retire(&mut self, before: usize) {
        self.retired_before = self.retired_before.max(before);
        while self
            .tokens
            .front()
            .is_some_and(|score| score.token_index < self.retired_before)
        {
            self.tokens.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use resin_http::TokenLogprob;
    use resin_recipe::TokenSpan;

    fn token(index: usize, bytes: &[u8]) -> GeneratedTokenLogprob {
        GeneratedTokenLogprob {
            token: TokenLogprob {
                token_id: index as u32 + 100,
                token: String::from_utf8_lossy(bytes).into_owned(),
                bytes: Some(bytes.to_vec()),
                logprob: -0.5,
            },
            token_index: index,
            channel: None,
            top_logprobs: vec![TokenLogprob {
                token_id: 200,
                token: "alternative".to_owned(),
                bytes: Some(b"alternative".to_vec()),
                logprob: -1.0,
            }],
        }
    }

    fn span(
        index: usize,
        source: std::ops::Range<usize>,
        event: std::ops::Range<usize>,
    ) -> TokenSpan {
        TokenSpan {
            token: index as u32,
            source: source.start as u32..source.end as u32,
            text: event.start as u32..event.end as u32,
        }
    }

    fn text(delta: &str, spans: Vec<TokenSpan>) -> AttributedEvent {
        AttributedEvent {
            event: Event::TextDelta {
                delta: delta.to_owned(),
            },
            spans,
        }
    }

    fn unpack(events: Vec<GenerationEvent>) -> Vec<(String, Vec<GeneratedTokenLogprob>)> {
        events
            .into_iter()
            .map(|event| match event {
                GenerationEvent::TextDelta { delta, logprobs } => (delta, logprobs),
                _ => panic!("expected visible text"),
            })
            .collect()
    }

    #[test]
    fn withheld_suffix_later_completes_one_source_token() {
        let mut output = OutputScores::default();
        let original = token(0, b"hello ");
        output.insert(original.clone());
        assert!(
            output
                .push(text("hello", vec![span(0, 0..5, 0..5)]))
                .is_empty()
        );
        let events = unpack(output.push(text(" ", vec![span(0, 5..6, 0..1)])));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, "hello ");
        assert_eq!(events[0].1.len(), 1);
        let mut expected = original;
        expected.channel = Some("content".to_owned());
        assert_eq!(
            serde_json::to_value(&events[0].1[0]).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
        assert!(output.finish().is_empty());
    }

    #[test]
    fn incomplete_source_at_finish_or_after_trim_never_gets_a_partial_score() {
        let mut output = OutputScores::default();
        output.insert(token(0, b"hello "));
        assert!(
            output
                .push(text("hello", vec![span(0, 0..5, 0..5)]))
                .is_empty()
        );
        let events = output.finish();
        assert_eq!(
            events.len(),
            1,
            "a withheld suffix is not an unattached token: {events:?}"
        );
        assert!(unpack(output.finish()).is_empty());

        output.insert(token(1, b" hello"));
        let events = unpack(output.push(text("hello", vec![span(1, 1..6, 0..5)])));
        assert_eq!(events[0].0, "hello");
        assert!(events[0].1.is_empty());
        // A token whose bytes were partly delivered is not "unattached": reporting its
        // score at the finish would attach it to no text and contradict the rule above.
        assert!(output.finish().is_empty());
    }

    #[test]
    fn emits_whole_tokens_before_a_held_partial_tail_and_on_source_advance() {
        let mut output = OutputScores::default();
        output.insert(token(0, b"one"));
        output.insert(token(1, b" two "));
        let events = unpack(output.push(text(
            "one two",
            vec![span(0, 0..3, 0..3), span(1, 0..4, 3..7)],
        )));
        assert_eq!(events[0].0, "one");
        assert_eq!(events[0].1[0].token_index, 0);
        output.insert(token(2, b"!"));
        let events = unpack(output.push(text("!", vec![span(2, 0..1, 0..1)])));
        assert_eq!(events[0].0, " two!");
        assert_eq!(
            events[0]
                .1
                .iter()
                .map(|t| t.token_index)
                .collect::<Vec<_>>(),
            [2]
        );
    }

    #[test]
    fn utf8_byte_tokens_emit_together_with_original_bytes() {
        let mut output = OutputScores::default();
        output.insert(token(0, &[0xc3]));
        output.insert(token(1, &[0xa9, b' ']));
        // The character is valid UTF-8, but its second source token still has
        // a withheld space. Neither score can accompany a partial character.
        assert!(
            output
                .push(text("é", vec![span(0, 0..1, 0..1), span(1, 0..1, 1..2)]))
                .is_empty()
        );
        let events = unpack(output.push(text(" ", vec![span(1, 1..2, 0..1)])));
        assert_eq!(events[0].0, "é ");
        assert_eq!(
            events[0]
                .1
                .iter()
                .map(|t| t.token_index)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(
            events[0].1[0].token.bytes.as_deref(),
            Some([0xc3].as_slice())
        );
        assert_eq!(
            events[0].1[1].token.bytes.as_deref(),
            Some([0xa9, b' '].as_slice())
        );
    }

    #[test]
    fn held_utf8_character_also_holds_earlier_bytes_of_its_source_token() {
        let mut output = OutputScores::default();
        output.insert(token(0, &[b'a', 0xc3]));
        output.insert(token(1, &[0xa9, b' ']));
        assert!(
            output
                .push(text("aé", vec![span(0, 0..2, 0..3), span(1, 0..1, 1..3)]))
                .is_empty()
        );
        let events = unpack(output.push(text(" ", vec![span(1, 1..2, 0..1)])));
        assert_eq!(events[0].0, "aé ");
        assert_eq!(
            events[0]
                .1
                .iter()
                .map(|t| t.token_index)
                .collect::<Vec<_>>(),
            [0, 1]
        );
    }

    #[test]
    fn lane_changes_flush_partial_text_and_unknown_spans_never_guess() {
        let mut output = OutputScores::default();
        output.insert(token(0, b"text "));
        assert!(
            output
                .push(text("text", vec![span(0, 0..4, 0..4)]))
                .is_empty()
        );
        let events = output.push(
            Event::ReasoningDelta {
                delta: "reason".to_owned(),
            }
            .into(),
        );
        assert!(
            matches!(&events[0], GenerationEvent::TextDelta { delta, logprobs } if delta == "text" && logprobs.is_empty())
        );
        assert!(matches!(&events[1], GenerationEvent::ReasoningDelta(delta) if delta == "reason"));
        output.insert(token(1, b"unknown"));
        let events = unpack(output.push(text("unknown", vec![])));
        assert_eq!(events[0].0, "unknown");
        assert!(events[0].1.is_empty());
    }

    /// The turn ends at its first token and that token is EOS: the grammar consumes it as a
    /// control, so no text ever carries its score. It must still reach the client as the one
    /// content logprob of the turn, with the top-k the sampler reported.
    #[test]
    fn a_turn_ended_by_its_first_token_keeps_that_tokens_score() {
        let mut output = OutputScores::default();
        let mut eos = token(0, b"<|EOT|>");
        eos.channel = Some("control".to_owned());
        output.insert(eos.clone());
        // No TextDelta ever names token 0; the grammar took it as a control, and the
        // turn's finish is where the score used to be discarded.
        let events = output.finish();
        assert_eq!(events.len(), 1);
        let GenerationEvent::TextDelta { delta, logprobs } = &events[0] else {
            panic!("wanted the score on a text event, got {events:?}");
        };
        assert_eq!(delta, "");
        assert_eq!(logprobs.len(), 1);
        assert_eq!(logprobs[0].token_index, 0);
        // The token keeps its own channel: a client filtering on it is not told a control
        // token is content.
        assert_eq!(logprobs[0].channel.as_deref(), Some("control"));
        assert_eq!(logprobs[0].top_logprobs.len(), 1);
        assert_eq!(
            serde_json::to_value(&logprobs[0]).unwrap()["token"],
            serde_json::to_value(&eos).unwrap()["token"]
        );
        // The queue is drained: a second finish yields nothing.
        assert!(output.finish().is_empty());
    }

    /// An opening control marker (a header) that text follows is not reported: it is not
    /// trailing, and the text's emit retired it. Only the tokens after the last text are.
    #[test]
    fn an_opening_control_marker_followed_by_text_is_not_reported() {
        let mut output = OutputScores::default();
        output.insert(token(0, b"<|header|>"));
        output.insert(token(1, b"hi"));
        let events = unpack(output.push(text("hi", vec![span(1, 0..2, 0..2)])));
        assert_eq!(events[0].0, "hi");
        assert_eq!(events[0].1.len(), 1);
        assert!(output.finish().is_empty());
    }

    /// A text turn ends with EOS: the EOS score is NOT reported. The turn delivered its text,
    /// and the contract that scores travel with their visible text, never later in an empty
    /// delta, holds -- a normal turn's logprobs are byte-identical to before this fix.
    #[test]
    fn a_text_turn_does_not_report_its_eos() {
        let mut output = OutputScores::default();
        output.insert(token(0, b"hi"));
        output.insert(token(1, b"<|EOT|>"));
        let events = unpack(output.push(text("hi", vec![span(0, 0..2, 0..2)])));
        assert_eq!(events[0].0, "hi");
        assert_eq!(events[0].1.len(), 1);
        assert_eq!(events[0].1[0].token_index, 0);
        assert!(
            output.finish().is_empty(),
            "a turn that delivered text does not report its EOS"
        );
    }

    /// Reasoning or a tool call is a delivery too: a turn that reasoned then ended reports nothing.
    #[test]
    fn a_reasoning_or_tool_turn_does_not_report_its_eos() {
        let mut output = OutputScores::default();
        output.insert(token(0, b"think"));
        output.insert(token(1, b"<|EOT|>"));
        output.push(
            Event::ReasoningDelta {
                delta: "think".to_owned(),
            }
            .into(),
        );
        assert!(output.finish().is_empty());

        let mut output = OutputScores::default();
        output.insert(token(0, b"<|EOT|>"));
        output.push(
            Event::ToolCallStart {
                index: 0,
                id: "call_0".to_owned(),
                name: "f".to_owned(),
            }
            .into(),
        );
        assert!(output.finish().is_empty());
    }

    /// A header-only turn (a control marker, then EOS, nothing else) is the same "delivered
    /// nothing" fact: both scores are reported, in order, with their own channels.
    #[test]
    fn a_header_only_turn_reports_every_score() {
        let mut output = OutputScores::default();
        let mut header = token(0, b"<|header|>");
        header.channel = Some("control".to_owned());
        output.insert(header);
        output.insert(token(1, b"<|EOT|>"));
        let events = output.finish();
        assert_eq!(events.len(), 1);
        let GenerationEvent::TextDelta { delta, logprobs } = &events[0] else {
            panic!("wanted the scores on a text event, got {events:?}");
        };
        assert_eq!(delta, "");
        assert_eq!(
            logprobs.iter().map(|t| t.token_index).collect::<Vec<_>>(),
            [0, 1]
        );
    }

    #[test]
    fn scores_are_once_only_and_require_gapless_source_coverage() {
        let mut output = OutputScores::default();
        let first = token(0, b"x");
        output.insert(first.clone());
        let capacity = output.tokens.capacity();
        let events = unpack(output.push(text("x", vec![span(0, 0..1, 0..1)])));
        assert_eq!(events[0].1.len(), 1);
        assert_eq!(output.tokens.capacity(), capacity);
        output.insert(first);
        let events = unpack(output.push(text("x", vec![span(0, 0..1, 0..1)])));
        assert!(events[0].1.is_empty());

        output.insert(token(1, b"abcd"));
        let events =
            unpack(output.push(text("acd", vec![span(1, 0..1, 0..1), span(1, 2..4, 1..3)])));
        assert_eq!(events[0].0, "acd");
        assert!(events[0].1.is_empty());

        // Without original vocabulary bytes, completeness cannot be established.
        let mut unknown = token(2, b"x");
        unknown.token.bytes = None;
        output.insert(unknown);
        let events = unpack(output.push(text("x", vec![span(2, 0..1, 0..1)])));
        assert!(events[0].1.is_empty());
    }
}
