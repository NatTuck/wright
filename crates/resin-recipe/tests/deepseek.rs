use resin_recipe::{Recipe, deepseek::DeepSeekV41Recipe};
mod common;
use common::SemanticParser;

use resin_recipe::{
    AttributedText, Decoder, DeepSeekV41Parser, DeepSeekV41Tokens, Error, Event, FinishReason,
    ResponseParser,
};
use serde_json::{Value, json};

const TOKENS: DeepSeekV41Tokens = DeepSeekV41Tokens {
    bos: 1000,
    eos: 1001,
    thinking_start: 1002,
    thinking_end: 1003,
    dsml: 1004,
};

#[derive(Default)]
struct ByteDecoder(Vec<u8>);

impl Decoder for ByteDecoder {
    fn push(&mut self, ids: &[u32], _token_start: u32) -> Result<AttributedText, Error> {
        for &id in ids {
            self.0
                .push(u8::try_from(id).map_err(|_| Error::new("invalid byte token"))?);
        }
        let length = match std::str::from_utf8(&self.0) {
            Ok(_) => self.0.len(),
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            Err(_) => return Err(Error::new("invalid UTF-8")),
        };
        Ok(AttributedText::plain(
            String::from_utf8(self.0.drain(..length).collect()).unwrap(),
        ))
    }
    fn finish(&mut self) -> Result<AttributedText, Error> {
        Ok(AttributedText::plain(
            String::from_utf8_lossy(&std::mem::take(&mut self.0)).into_owned(),
        ))
    }
    fn reset(&mut self) {
        self.0.clear();
    }
}

fn ids(text: &str) -> Vec<u32> {
    // Only this fixture's explicit delimiter spellings become control IDs.
    let mut ids = Vec::new();
    for (index, text) in text.split("｜DSML｜").enumerate() {
        if index > 0 {
            ids.push(TOKENS.dsml);
        }
        ids.extend(text.bytes().map(u32::from));
    }
    ids
}

fn parser(thinking: bool) -> DeepSeekV41Parser {
    DeepSeekV41Parser::new(TOKENS, Box::<ByteDecoder>::default(), &[], thinking).unwrap()
}

fn semantic(events: &[Event]) -> (String, String, Vec<(String, Value)>) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tools = Vec::<(String, String)>::new();
    for event in events {
        match event {
            Event::TextDelta { delta } => content.push_str(delta),
            Event::ReasoningDelta { delta } => reasoning.push_str(delta),
            Event::ToolCallStart { index, id, name } => {
                assert_eq!(*index, tools.len());
                assert_eq!(*id, format!("call_{index}"));
                tools.push((name.clone(), String::new()));
            }
            Event::ToolCallArgumentsDelta { index, delta } => tools[*index].1.push_str(delta),
        }
    }
    (
        reasoning,
        content,
        tools
            .into_iter()
            .map(|(name, args)| (name, serde_json::from_str(&args).unwrap()))
            .collect(),
    )
}

#[test]
fn streaming_reasoning_and_dsml_are_chunk_invariant() {
    let mut response = ids("  thinking\n🦀");
    response.push(TOKENS.thinking_end);
    response.extend(ids("\nAnswer.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"weather\">\n<｜DSML｜ parameter name=\"location\" string=\"true\">東京\n\"SF\"</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">[1, true, null]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"clock\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
    response.push(TOKENS.eos);
    for size in [1, 2, 3, 7, 25, response.len()] {
        let mut parser = parser(true);
        let mut events = Vec::new();
        for chunk in response.chunks(size) {
            events.extend(parser.semantic_feed(chunk).unwrap());
        }
        events.extend(parser.semantic_finish(FinishReason::Stop).unwrap());
        assert_eq!(
            semantic(&events),
            (
                "  thinking\n🦀".into(),
                "\nAnswer.".into(),
                vec![
                    (
                        "weather".into(),
                        json!({"location": "東京\n\"SF\"", "days": [1, true, null]})
                    ),
                    ("clock".into(), json!({}))
                ]
            )
        );
        assert!(
            parser
                .semantic_finish(FinishReason::Stop)
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn a_clean_stream_reports_no_anomalies() {
    // Every other test looks for one specific warning; this one says a well-formed response
    // produces none at all, so a spurious per-request warning cannot hide behind `any(..)`.
    let mut parser = parser(true);
    let mut events = parser.semantic_feed(&ids("  thinking")).unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.thinking_end]).unwrap());
    events.extend(
        parser
            .semantic_feed(&ids(
                "\nanswer\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            ))
            .unwrap(),
    );
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    events.extend(parser.semantic_finish(FinishReason::Stop).unwrap());
    assert_eq!(
        semantic(&events),
        (
            "  thinking".into(),
            "\nanswer".into(),
            vec![("weather".into(), json!({"city": "東京"}))]
        )
    );
    let warnings = parser.warnings();
    assert!(warnings.is_empty(), "a clean stream warned: {warnings:?}");
}

/// The stable part of the #12 warning; the rest of the message carries the position and an excerpt.
const CLOSING_MARKUP: &str = "DSML tool markup as content";

#[test]
fn closing_tags_with_no_opener_are_reported_not_silent() {
    // #12: the model emitted only the closing half of the protocol. Every byte of it was delivered
    // as `content` with `finish_reason: "stop"` and no tool call, and nothing was reported, so the
    // client persisted a degenerate turn whose cause was invisible in the log. Log-only: the bytes
    // are the model's own and no call is invented for them.
    let sequence = "兄弟</parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let mut parser = parser(false);
    let mut events = parser.semantic_feed(&ids(sequence)).unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, content, tools) = semantic(&events);
    assert_eq!(content, sequence, "the content bytes changed");
    assert!(tools.is_empty(), "a call was invented: {tools:?}");
    let warnings = parser.warnings();
    assert_eq!(
        warnings.len(),
        1,
        "the closing markup should be reported exactly once: {warnings:?}"
    );
    assert!(
        warnings[0].contains(CLOSING_MARKUP),
        "the report does not name the defect: {warnings:?}"
    );
    // The position is the byte offset of the sentinel in the content, and the excerpt names it.
    let position = "兄弟</parameter>\n</".len();
    assert!(
        warnings[0].contains(&format!("byte {position}")),
        "the report does not carry the position: {warnings:?}"
    );
    // The sentinel arrives as its own token, so the excerpt leans on the content in front of it:
    // a closing `</parameter>` with nothing that opened it is the signature of this defect.
    assert!(
        warnings[0].contains("</parameter>") && warnings[0].contains("｜DSML｜"),
        "the report does not carry the excerpt: {warnings:?}"
    );
}

#[test]
fn closing_markup_with_no_opener_is_chunk_invariant() {
    // The same sequence one byte per call: the report cannot depend on where a chunk boundary fell,
    // and the content must be the same bytes however it was split.
    let sequence = "兄弟</parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let response = ids(sequence);
    let position = "兄弟</parameter>\n</".len();
    for size in [1, 2, 3, 7, response.len()] {
        let mut parser = parser(false);
        let mut events = Vec::new();
        for chunk in response.chunks(size) {
            events.extend(parser.semantic_feed(chunk).unwrap());
        }
        events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
        assert_eq!(semantic(&events).1, sequence, "chunk size {size}");
        let warnings = parser.warnings();
        assert_eq!(
            warnings.len(),
            1,
            "chunk size {size}: one report per response, got {warnings:?}"
        );
        assert!(
            warnings[0].contains(CLOSING_MARKUP)
                && warnings[0].contains(&format!("byte {position}")),
            "chunk size {size}: {warnings:?}"
        );
    }
    // The sentinel can also be spelled as literal text rather than emitted as the control token, so
    // it has to be recognised byte by byte too: a sentinel split across two pushes ("｜DS" | "ML｜")
    // must not be delivered in halves and then missed.
    let mut parser = parser(false);
    let mut events = Vec::new();
    for byte in sequence.bytes() {
        events.extend(parser.semantic_feed(&[u32::from(byte)]).unwrap());
    }
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    assert_eq!(semantic(&events).1, sequence);
    let warnings = parser.warnings();
    assert_eq!(
        warnings.len(),
        1,
        "the literal spelling should be reported once: {warnings:?}"
    );
    assert!(
        warnings[0].contains(&format!("byte {position}")),
        "{warnings:?}"
    );
}

#[test]
fn a_closing_fragment_before_a_real_call_does_not_cost_the_call() {
    // The report is log-only: a stray closing half in the content must not stop the grammar from
    // parsing the call that follows it, and must not put the call's markup into content.
    let mut parser = parser(false);
    let mut events = parser
        .semantic_feed(&ids(
            "兄弟</parameter>\n</｜DSML｜ invoke>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">v</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        ))
        .unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, content, tools) = semantic(&events);
    assert_eq!(content, "兄弟</parameter>\n</｜DSML｜ invoke>");
    assert_eq!(tools, vec![("f".to_owned(), json!({"q": "v"}))]);
    let warnings = parser.warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains(CLOSING_MARKUP), "{warnings:?}");
}

#[test]
fn a_dsml_spelling_inside_a_tool_argument_is_not_content_markup() {
    // Negative control: the sentinel is ordinary text inside a string value. Nothing here is
    // content markup, so nothing is flagged.
    let mut parser = parser(false);
    let events = parser
        .semantic_feed(&ids(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">a｜DSML｜b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        ))
        .unwrap();
    let (_, content, tools) = semantic(&events);
    assert!(
        content.is_empty(),
        "markup leaked into content: {content:?}"
    );
    assert_eq!(tools, vec![("f".to_owned(), json!({"q": "a｜DSML｜b"}))]);
    let warnings = parser.warnings();
    assert!(
        warnings.is_empty(),
        "a well-formed call was flagged: {warnings:?}"
    );
}

/// Every byte an ordinary token: the model spelling the `｜DSML｜` sentinel out instead of
/// emitting it as the control token. The vendor parser (`encoding.py`) reads tool calls from
/// text alone, so this is the same protocol and must parse the same.
fn literal_ids(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn feed_literal(parser: &mut DeepSeekV41Parser, text: &str) -> Vec<Event> {
    let mut events = Vec::new();
    for chunk in literal_ids(text).chunks(3) {
        events.extend(parser.semantic_feed(chunk).unwrap());
    }
    events
}

const ONE_CALL: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">v</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

#[test]
fn a_literal_dsml_spelling_parses_the_tool_call() {
    let mut p = parser(false);
    let mut events = feed_literal(&mut p, &format!("answer{ONE_CALL}"));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::ToolCallStart { name, .. } if name == "f")),
        "no call was announced: {events:?}"
    );
    events.extend(p.semantic_feed(&[TOKENS.eos]).unwrap());
    assert_eq!(
        semantic(&events),
        (
            "".into(),
            "answer".into(),
            vec![("f".to_owned(), json!({"q": "v"}))]
        )
    );
    assert!(
        p.warnings().is_empty(),
        "a well-formed call was flagged: {:?}",
        p.warnings()
    );
}

#[test]
fn a_mixed_spelling_parses_in_both_directions() {
    // A control-token opener with every inner tag spelled literally, and the reverse. The model
    // chooses per token, so the grammar cannot demand one provenance for the opener and another
    // for the tags inside the block.
    let (opener, rest) = ONE_CALL.split_at("\n\n<｜DSML｜ calls>".len());
    let mut response = ids(opener);
    response.extend(literal_ids(rest));
    let mut p = parser(false);
    let mut events = p.semantic_feed(&response).unwrap();
    events.extend(p.semantic_feed(&[TOKENS.eos]).unwrap());
    assert_eq!(
        semantic(&events).2,
        vec![("f".to_owned(), json!({"q": "v"}))],
        "control opener, literal inner tags"
    );
    let mut response = literal_ids(opener);
    response.extend(ids(rest));
    let mut p = parser(false);
    let mut events = p.semantic_feed(&response).unwrap();
    events.extend(p.semantic_feed(&[TOKENS.eos]).unwrap());
    assert_eq!(
        semantic(&events).2,
        vec![("f".to_owned(), json!({"q": "v"}))],
        "literal opener, control inner tags"
    );
}

#[test]
fn an_unterminated_literal_opener_stays_content() {
    // The opener arrived but no call did before EOS. No call is invented; the markup comes back
    // as content, reported, exactly as the control-token path returns it
    // (`eos_before_a_call_is_announced_delivers_the_markup_as_content` pins that path).
    for text in [
        "literal </think> and \n\n<｜DSML｜ calls>\n<｜DSML｜",
        "literal \n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"wea",
    ] {
        let control = {
            let mut p = parser(false);
            let mut events = p.semantic_feed(&ids(text)).unwrap();
            events.extend(p.semantic_feed(&[TOKENS.eos]).unwrap());
            (semantic(&events).1.clone(), p.warnings().clone())
        };
        let mut p = parser(false);
        let mut events = Vec::new();
        for id in literal_ids(text) {
            events.extend(p.semantic_feed(&[id]).unwrap());
        }
        events.extend(p.semantic_feed(&[TOKENS.eos]).unwrap());
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Event::ToolCallStart { .. })),
            "a call was invented for {text:?}"
        );
        assert_eq!(
            semantic(&events).1,
            control.0,
            "the spelling changed the turn: {text:?}"
        );
        assert_eq!(p.warnings(), control.1, "{text:?}");
    }
    // And the report is there for the opener that never became a call: markup the model spent
    // the turn on is never dropped or delivered without a word.
    let mut p = parser(false);
    let mut events = feed_literal(
        &mut p,
        "literal </think> and \n\n<｜DSML｜ calls>\n<｜DSML｜",
    );
    events.extend(p.semantic_feed(&[TOKENS.eos]).unwrap());
    assert_eq!(
        semantic(&events).1,
        "literal </think> and <｜DSML｜",
        "the opener was consumed rather than returned"
    );
    assert!(
        p.warnings()
            .iter()
            .any(|warning| warning.contains("tool call")),
        "the unterminated opener should be reported: {:?}",
        p.warnings()
    );
}

#[test]
fn eos_inside_a_tool_call_name_delivers_the_name_and_reports_it() {
    // The opener and `<｜DSML｜ invoke name="` were consumed and the name has no closing quote.
    // `Calls` returns its markup as content; `Name` used to return nothing at all -- the name
    // sat in `self.name`, the buffer was empty, and the turn ended with no content AND no
    // report. Whatever the spelling, the bytes the model wrote come back and the defect is named.
    let text = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"wea";
    for (label, response) in [("control", ids(text)), ("literal", literal_ids(text))] {
        let mut parser = parser(false);
        let mut events = parser.semantic_feed(&response).unwrap();
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Event::ToolCallStart { .. })),
            "{label}: a call was invented"
        );
        events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
        let (reasoning, content, tools) = semantic(&events);
        assert!(reasoning.is_empty() && tools.is_empty(), "{label}");
        assert_eq!(content, "wea", "{label}: the name was not returned");
        let warnings = parser.warnings();
        assert_eq!(warnings.len(), 1, "{label}: {warnings:?}");
        assert!(
            warnings[0].contains("inside a tool call name") && warnings[0].contains("wea"),
            "{label}: the report does not name the defect: {warnings:?}"
        );
    }
}

#[test]
fn a_literal_block_followed_by_prose_parses_and_reports_the_prose() {
    // `Stage::Done` delivers whatever follows a closed block as content, with a report. The
    // vendor parser refuses that text instead ("Unexpected content after tool calls"); we keep
    // the turn. Pinned here so a change to the grammar is a deliberate one.
    let mut p = parser(false);
    let mut events = feed_literal(&mut p, &format!("{ONE_CALL}trailing"));
    events.extend(p.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, content, tools) = semantic(&events);
    assert_eq!(tools, vec![("f".to_owned(), json!({"q": "v"}))]);
    assert_eq!(content, "trailing");
    assert!(
        p.warnings()
            .iter()
            .any(|warning| warning.contains("after the tool calls")),
        "the trailing text should be reported: {:?}",
        p.warnings()
    );
}

#[test]
fn a_closing_parameter_tag_inside_a_value_ends_the_value_for_either_spelling() {
    // The one place the provenance change can drop model bytes: a complete `</｜DSML｜ parameter>`
    // written inside a string value. It ends the value there, as the control spelling always did
    // and as the vendor's `tool_parameter_end_token` does; the call is delivered with what it had,
    // the leftover comes back as content, and the break is reported. Both spellings, same turn.
    let text = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">a</｜DSML｜ parameter>b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let mut turns = Vec::new();
    for response in [ids(text), literal_ids(text)] {
        let mut parser = parser(false);
        let mut events = parser.semantic_feed(&response).unwrap();
        events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
        let (reasoning, content, tools) = semantic(&events);
        assert!(reasoning.is_empty());
        assert_eq!(tools, vec![("f".to_owned(), json!({"q": "a"}))]);
        assert!(
            content.contains("b</｜DSML｜ parameter>"),
            "the leftover was dropped: {content:?}"
        );
        assert!(
            parser
                .warnings()
                .iter()
                .any(|w| w.contains("malformed DSML tool markup")),
            "the break is not reported: {:?}",
            parser.warnings()
        );
        turns.push((content, parser.warnings()));
    }
    assert_eq!(turns[0].0, turns[1].0, "the spelling changed the content");
    assert!(
        turns[0]
            .1
            .iter()
            .filter(|w| w.contains("malformed DSML tool markup"))
            .count()
            == turns[1]
                .1
                .iter()
                .filter(|w| w.contains("malformed DSML tool markup"))
                .count(),
        "the spelling changed the report: {:?} vs {:?}",
        turns[0].1,
        turns[1].1
    );
}

#[test]
fn partial_marker_and_unicode_flush_when_generation_is_truncated() {
    let mut parser = parser(false);
    let mut events = parser.semantic_feed(&ids("answer\n\n<")).unwrap();
    assert_eq!(semantic(&events).1, "answer");
    events.extend(parser.semantic_finish(FinishReason::Length).unwrap());
    assert_eq!(semantic(&events).1, "answer\n\n<");

    let mut parser = self::parser(false);
    let mut events = parser.semantic_feed(&[0xf0, 0x9f]).unwrap();
    assert!(events.is_empty());
    events.extend(parser.semantic_finish(FinishReason::Length).unwrap());
    assert_eq!(semantic(&events).1, "�");
}

#[test]
fn tool_events_arrive_before_eos() {
    let mut parser = parser(false);
    let mut events = parser.semantic_feed(&ids("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">value")).unwrap();
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::ToolCallStart { name, .. } if name == "f"))
    );
    assert!(events.iter().any(
        |event| matches!(event, Event::ToolCallArgumentsDelta { delta, .. } if delta == "value")
    ));
    // A length stop leaves the argument object open; closing it is what makes the call the
    // client already saw started executable.
    events.extend(parser.semantic_finish(FinishReason::Length).unwrap());
    let (_, _, tools) = semantic(&events);
    assert_eq!(tools, vec![("f".to_owned(), json!({"q": "value"}))]);
}

#[test]
fn a_duplicate_tool_parameter_is_reported_and_the_first_one_wins() {
    let mut parser = parser(false);
    let response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">x</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"q\" string=\"false\">1</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    );
    let events = parser.semantic_feed(&response).unwrap();
    let (_, _, tools) = semantic(&events);
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].1, json!({"q": "x"}));
    assert!(
        parser
            .warnings()
            .iter()
            .any(|warning| warning.contains("duplicate")),
        "the repeat should be reported"
    );
}

#[test]
fn eos_inside_reasoning_delivers_the_reasoning_it_has() {
    let mut parser = self::parser(true);
    let mut events = parser.semantic_feed(&ids("thinking")).unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (reasoning, content, _) = semantic(&events);
    assert_eq!(reasoning, "thinking");
    assert!(content.is_empty());
    assert!(
        parser
            .warnings()
            .iter()
            .any(|warning| warning.contains("reasoning")),
        "the anomaly should be reported"
    );
}

#[test]
fn tokens_after_eos_are_dropped_and_reported_not_fatal() {
    let mut parser = parser(false);
    let mut events = parser.semantic_feed(&ids("done")).unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    // The turn is already over, so the extra token is dropped rather than failing the request.
    events.extend(parser.semantic_feed(&ids("late")).unwrap());
    assert_eq!(semantic(&events).1, "done");
    assert!(
        parser
            .warnings()
            .iter()
            .any(|warning| warning.contains("after EOS")),
        "the extra token should be reported"
    );
}

#[test]
fn malformed_tool_markup_falls_back_to_content() {
    let mut parser = parser(false);
    let mut events = parser.semantic_feed(&ids("\n\n<｜DSML｜ calls>")).unwrap();
    events.extend(parser.semantic_feed(&ids("garbage")).unwrap());
    events.extend(parser.semantic_feed(&ids(" more")).unwrap());
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, content, tools) = semantic(&events);
    assert!(tools.is_empty());
    assert_eq!(content, "garbage more");
    assert!(
        parser
            .warnings()
            .iter()
            .any(|warning| warning.contains("malformed")),
        "the markup failure should be reported"
    );
}

#[test]
fn malformed_markup_from_the_arguments_stage_breaks_to_content() {
    // `Arguments` expects a parameter open or the invoke close; "x" is neither. A call was already
    // announced by then, so it is delivered with arguments that still parse.
    let mut parser = parser(false);
    let mut events = parser
        .semantic_feed(&ids("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">"))
        .unwrap();
    events.extend(parser.semantic_feed(&ids("x")).unwrap());
    events.extend(parser.semantic_feed(&ids("y")).unwrap());
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, content, tools) = semantic(&events);
    assert_eq!(content, "xy");
    // Empty, because no parameter had started before the markup broke.
    assert_eq!(tools, vec![("f".to_owned(), json!({}))]);
    assert!(
        parser
            .warnings()
            .iter()
            .any(|warning| warning.contains("malformed")),
        "the markup failure should be reported"
    );
}

#[test]
fn malformed_markup_from_a_parameter_attribute_breaks_to_content() {
    // The attribute must be `true">` or `false">`, so "tru!" is a model error, not a partial read.
    let mut parser = parser(false);
    let mut events = parser
        .semantic_feed(&ids(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"",
        ))
        .unwrap();
    events.extend(parser.semantic_feed(&ids("tru!")).unwrap());
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, content, tools) = semantic(&events);
    assert_eq!(content, "tru!");
    // The key had already gone out, so it is closed with a null rather than left dangling.
    assert_eq!(tools, vec![("f".to_owned(), json!({"q": null}))]);
    assert!(
        parser
            .warnings()
            .iter()
            .any(|warning| warning.contains("malformed")),
        "the markup failure should be reported"
    );
}

#[test]
fn content_after_the_tool_calls_is_delivered_as_text() {
    let mut parser = parser(false);
    let mut events = parser
        .semantic_feed(&ids(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">v</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        ))
        .unwrap();
    events.extend(parser.semantic_feed(&ids("trailing")).unwrap());
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, content, tools) = semantic(&events);
    assert_eq!(tools.len(), 1);
    assert_eq!(content, "trailing");
    assert!(
        parser
            .warnings()
            .iter()
            .any(|warning| warning.contains("after the tool calls")),
        "the trailing text should be reported"
    );
}

#[test]
fn done_delivers_content_and_is_not_a_tool_channel() {
    // `Done` now delivers its text as content, so a tool channel there would label the tokens as
    // tool tokens and drop their scores.
    let mut parser = parser(false);
    parser
        .semantic_feed(&ids(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">v</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        ))
        .unwrap();
    assert_eq!(parser.token_channel(u32::from(b'x')), None);
    assert_eq!(parser.token_channel(TOKENS.eos), Some("control"));
}

#[test]
fn eos_inside_a_tool_call_delivers_it_truncated() {
    let mut parser = parser(false);
    let mut events = parser
        .semantic_feed(&ids(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">abc",
        ))
        .unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    // The turn was cut short mid-value, so the call is delivered truncated -- but with the string
    // and the object closed, because arguments a client cannot parse are arguments it cannot
    // execute. The alternative was discarding a turn the model had already spent.
    let (_, _, tools) = semantic(&events);
    assert_eq!(tools, vec![("f".to_owned(), json!({"q": "abc"}))]);
    assert!(
        parser
            .warnings()
            .iter()
            .any(|warning| warning.contains("tool call")),
        "the truncation should be reported"
    );
}

#[test]
fn a_truncated_closing_marker_is_not_appended_to_a_non_string_value() {
    // In `ParameterValue` the value has already gone out; what the buffer holds is a prefix of the
    // closing marker, never value text. Appending it to a number would make the arguments
    // unparseable, which is the whole defect this arm exists to avoid.
    let mut parser = parser(false);
    let mut events = parser
        .semantic_feed(&ids(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"false\">123",
        ))
        .unwrap();
    events.extend(parser.semantic_feed(&ids("</")).unwrap());
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, _, tools) = semantic(&events);
    assert_eq!(tools, vec![("f".to_owned(), json!({"q": 123}))]);
}

#[test]
fn eos_inside_a_tool_call_escapes_the_buffered_tail() {
    // The value ends in "<", which the grammar holds back as a possible marker prefix, so it is
    // still in the buffer when eos arrives and the closing path is what escapes it.
    let mut parser = parser(false);
    let mut events = parser
        .semantic_feed(&ids(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">a\"b<",
        ))
        .unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, _, tools) = semantic(&events);
    assert_eq!(tools, vec![("f".to_owned(), json!({"q": "a\"b<"}))]);
}

#[test]
fn eos_before_a_call_is_announced_delivers_the_markup_as_content() {
    // `Calls` has not announced a call, so arguments here would reach the client as a phantom
    // `tool_calls[0]` with an empty id and name -- and, on the streaming paths, as a
    // `content_block_delta` with no `content_block_start` before it.
    let mut parser = parser(false);
    let mut events = parser
        .semantic_feed(&ids("\n\n<｜DSML｜ calls>\n<｜DSML｜"))
        .unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::ToolCallArgumentsDelta { .. })),
        "arguments for a call that was never announced: {events:?}"
    );
    let (_, content, tools) = semantic(&events);
    assert!(tools.is_empty(), "a phantom call was announced: {tools:?}");
    assert_eq!(content, "<｜DSML｜");
    assert!(
        parser
            .warnings()
            .iter()
            .any(|warning| warning.contains("tool call")),
        "the truncation should be reported"
    );

    // Same in `Name`, where the call is not announced until the name's closing quote arrives.
    let mut parser = self::parser(false);
    let mut events = parser
        .semantic_feed(&ids("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"wea\""))
        .unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::ToolCallArgumentsDelta { .. })),
        "arguments for a call that was never announced: {events:?}"
    );
    let (_, content, tools) = semantic(&events);
    assert!(tools.is_empty(), "a phantom call was announced: {tools:?}");
    // The partial name comes back, followed by the quote, held back as a possible marker
    // prefix. (The name used to be dropped: only the quote was returned.)
    assert_eq!(content, "wea\"");
    assert!(
        parser
            .warnings()
            .iter()
            .any(|warning| warning.contains("tool call")),
        "the truncation should be reported"
    );
}

#[test]
fn duplicate_control_token_ids_are_still_rejected() {
    // A configuration mistake, not model output: this one must keep failing.
    let mut duplicate = TOKENS;
    duplicate.dsml = duplicate.eos;
    assert!(DeepSeekV41Parser::new(duplicate, Box::<ByteDecoder>::default(), &[], false).is_err());
}

#[test]
fn a_reopened_thinking_block_does_not_abort_the_completion() {
    // reasoning -> <think> -> more reasoning -> </think> -> content: the second marker is
    // redundant, and used to raise.
    let mut parser = parser(true);
    let mut events = parser.semantic_feed(&ids("first")).unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.thinking_start]).unwrap());
    events.extend(parser.semantic_feed(&ids("second")).unwrap());
    events.extend(parser.semantic_feed(&[TOKENS.thinking_end]).unwrap());
    events.extend(parser.semantic_feed(&ids("answer")).unwrap());
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (reasoning, content, _) = semantic(&events);
    assert_eq!(reasoning, "firstsecond");
    assert_eq!(content, "answer");
}

#[test]
fn a_stray_thinking_start_in_content_is_dropped_and_the_turn_survives() {
    // A spurious <think> is by definition not followed by </think>, so switching to Reasoning here
    // would only have moved the failure to the eos that ends the turn. The marker is dropped and
    // the text either side of it stays content.
    let mut parser = parser(false); // Stage::Content
    let mut events = parser.semantic_feed(&ids("answer")).unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.thinking_start]).unwrap());
    events.extend(parser.semantic_feed(&ids(" more")).unwrap());
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (reasoning, content, _) = semantic(&events);
    assert_eq!(content, "answer more");
    assert!(
        reasoning.is_empty(),
        "re-labelled as reasoning: {reasoning}"
    );
}

#[test]
fn a_stray_thinking_end_in_content_is_dropped() {
    // In chat mode the rendered prompt itself ends with </think>, so this is the marker most
    // likely to come back as the first generated token.
    let mut parser = parser(false);
    let mut events = parser.semantic_feed(&[TOKENS.thinking_end]).unwrap();
    events.extend(parser.semantic_feed(&ids("answer")).unwrap());
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    assert_eq!(semantic(&events).1, "answer");
}

#[test]
fn a_held_content_suffix_survives_a_stray_marker() {
    // "answer\n\n<" leaves the "<" in the buffer as a possible marker prefix. A stray control
    // token must not strand it, and must not promote it to a marker.
    let mut parser = parser(false);
    let mut events = parser.semantic_feed(&ids("answer\n\n<")).unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.thinking_start]).unwrap());
    events.extend(parser.semantic_feed(&ids("x")).unwrap());
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    assert_eq!(semantic(&events).1, "answer\n\n<x");
}

#[test]
fn a_tool_call_after_a_stray_thinking_start_is_still_a_tool_call() {
    let mut parser = parser(false);
    let mut events = parser.semantic_feed(&ids("answer")).unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.thinking_start]).unwrap());
    events.extend(
        parser
            .semantic_feed(&ids(
                "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">v</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            ))
            .unwrap(),
    );
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (reasoning, content, tools) = semantic(&events);
    assert!(
        reasoning.is_empty(),
        "the call was re-labelled as reasoning: {reasoning}"
    );
    assert_eq!(content, "answer");
    assert_eq!(tools.len(), 1, "the call was lost");
    assert_eq!(tools[0].0, "f");
    assert_eq!(tools[0].1, json!({"q": "v"}));
}

#[test]
fn a_sentence_begin_token_is_ignored_in_every_stage() {
    // The production case: BOS as the very first generated token, in content.
    let mut parser = parser(false);
    assert!(parser.semantic_feed(&[TOKENS.bos]).unwrap().is_empty());
    let mut events = parser.semantic_feed(&ids("hi")).unwrap();
    assert!(parser.semantic_feed(&[TOKENS.bos]).unwrap().is_empty());
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    assert_eq!(semantic(&events).1, "hi");

    // In reasoning.
    let mut parser = self::parser(true);
    assert!(parser.semantic_feed(&[TOKENS.bos]).unwrap().is_empty());
    let events = parser.semantic_feed(&ids("think")).unwrap();
    assert_eq!(semantic(&events).0, "think");

    // Mid tool call: the call still parses.
    let mut parser = self::parser(false);
    let mut events = parser
        .semantic_feed(&ids(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">",
        ))
        .unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.bos]).unwrap());
    events.extend(
        parser
            .semantic_feed(&ids(
                "v</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            ))
            .unwrap(),
    );
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, _, tools) = semantic(&events);
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].1, json!({"q": "v"}));
}

#[test]
fn a_thinking_start_inside_a_tool_call_is_ignored() {
    let mut parser = parser(false);
    let mut events = parser
        .semantic_feed(&ids(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">",
        ))
        .unwrap();
    events.extend(parser.semantic_feed(&[TOKENS.thinking_start]).unwrap());
    events.extend(
        parser
            .semantic_feed(&ids(
                "v</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            ))
            .unwrap(),
    );
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    let (_, _, tools) = semantic(&events);
    assert_eq!(tools.len(), 1, "the call was lost");
    assert_eq!(tools[0].1, json!({"q": "v"}));
}

#[test]
fn prompt_parser_initial_stage_and_generation_suffix_agree() {
    let mut parser = DeepSeekV41Parser::new(
        TOKENS,
        Box::<ByteDecoder>::default(),
        &[TOKENS.thinking_end, TOKENS.thinking_start],
        false,
    )
    .unwrap();
    assert_eq!(
        semantic(&parser.semantic_feed(&ids("reason")).unwrap()).0,
        "reason"
    );
    let prompt = DeepSeekV41Recipe::default().render(&json!({"messages": [{"role": "user", "content": "hello"}], "add_generation_prompt": false})).unwrap();
    assert_eq!(
        prompt.rendered_text(),
        "<｜begin▁of▁sentence｜><｜User｜>hello"
    );
}

#[test]
fn v41_pinned_prompt_fixtures_and_numeric_effort() {
    for line in include_str!("fixtures/deepseek_v41_prompts.jsonl").lines() {
        let fixture: Value = serde_json::from_str(line).unwrap();
        let prompt = DeepSeekV41Recipe::default()
            .render(&fixture["request"])
            .unwrap();
        assert_eq!(
            prompt.rendered_text(),
            fixture["expected"].as_str().unwrap(),
            "{}",
            fixture["request"]
        );
    }
    for effort in [
        json!(0),
        json!(101),
        json!(true),
        json!(1.5),
        json!("medium"),
    ] {
        assert!(
            DeepSeekV41Recipe::default()
                .render(
                    &json!({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":effort})
                )
                .is_err()
        );
    }
}

#[test]
fn v41_image_slots_keep_literal_markers_in_ordinary_text() {
    use resin_recipe::{PromptSpan, deepseek::IMAGE};
    let request = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": format!("literal {IMAGE}")},
        {"type": "image"},
        {"type": "text", "text": "then"},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}
    ]}]});
    let prompt = DeepSeekV41Recipe::default().render(&request).unwrap();
    assert_eq!(
        prompt.rendered_text(),
        format!(
            "<｜begin▁of▁sentence｜><｜User｜>literal {IMAGE}\n\n{IMAGE}\n\nthen\n\n{IMAGE}<｜Assistant｜></think>"
        )
    );
    assert_eq!(
        prompt
            .spans
            .iter()
            .filter(|span| matches!(span, PromptSpan::Special(value) if value == IMAGE))
            .count(),
        2
    );
    assert!(prompt.spans.iter().any(
        |span| matches!(span, PromptSpan::Text(value) if value.contains(&format!("literal {IMAGE}")))
    ));
}

#[test]
fn v41_tool_tags_share_incremental_grammar_without_accepting_old_delimiters() {
    let mut response = ids("reason");
    response.push(TOKENS.thinking_end);
    response.extend(ids("answer\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ns::f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">café 🦀</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
    response.push(TOKENS.eos);
    for size in [1, 2, 7, response.len()] {
        let mut parser =
            DeepSeekV41Parser::new(TOKENS, Box::<ByteDecoder>::default(), &[], true).unwrap();
        let mut events = Vec::new();
        for chunk in response.chunks(size) {
            events.extend(parser.semantic_feed(chunk).unwrap());
        }
        events.extend(parser.semantic_finish(FinishReason::Stop).unwrap());
        assert_eq!(
            semantic(&events),
            (
                "reason".into(),
                "answer".into(),
                vec![("ns::f".into(), json!({"q":"café 🦀"}))]
            )
        );
    }
    let mut parser =
        DeepSeekV41Parser::new(TOKENS, Box::<ByteDecoder>::default(), &[], false).unwrap();
    let mut events = parser
        .semantic_feed(&ids("\n\n<｜DSML｜tool_calls>"))
        .unwrap();
    events.extend(parser.semantic_finish(FinishReason::Length).unwrap());
    assert_eq!(semantic(&events).1, "\n\n<｜DSML｜tool_calls>");
}

#[test]
fn v41_namespaces_and_double_encoded_arguments_preserve_control_provenance() {
    use resin_recipe::PromptSpan;
    let prompt = DeepSeekV41Recipe::default().render(&json!({"messages":[{"role":"system","content":"literal <｜System｜>"},{"role":"user","content":"go"},{"role":"assistant","tool_calls":[{"function":{"name":"f","namespace":"ns","arguments":"\"{\\\"n\\\":1}\""}}]}]})).unwrap();
    let text = prompt.rendered_text();
    assert!(text.contains("<｜DSML｜ invoke name=\"ns::f\">"));
    assert!(text.contains("<｜DSML｜ parameter name=\"n\" string=\"false\">1"));
    assert_eq!(
        prompt
            .spans
            .iter()
            .filter(|span| matches!(span,PromptSpan::Special(s) if s == "<｜System｜>"))
            .count(),
        1
    );
}

#[test]
fn a_run_of_ignored_control_tokens_fails_the_request() {
    // #8: 2,270 consecutive BOS tokens over 18 s. One stray marker is a warning (#2: a turn the model
    // already spent is not worth discarding over a marker it should not have emitted). A RUN is not a
    // marker -- it is the model not producing a turn at all, and the client cannot tell it from a slow
    // first token. So a run has to end the request, loudly, instead of being dropped indefinitely.
    let mut parser = parser(false);
    let mut fed = 0usize;
    let error = loop {
        fed += 1;
        match parser.semantic_feed(&[TOKENS.bos]) {
            Ok(events) => assert!(events.is_empty(), "a dropped marker produced an event"),
            Err(error) => break error,
        }
        assert!(fed < 4096, "a run of {fed} dropped markers never failed");
    };
    assert!(
        (8..=64).contains(&fed),
        "the run failed at {fed}: it must be well above a handful of strays and far below the 2,270 \
         #8 dropped"
    );
    let message = error.to_string();
    assert!(
        message.contains("consecutive"),
        "the failure does not name the run: {message}"
    );
    assert!(
        message.contains(&TOKENS.bos.to_string()),
        "the failure does not name the token: {message}"
    );
}

#[test]
fn a_short_run_of_ignored_control_tokens_is_still_a_warning() {
    // The other side of the same rule: #2's behaviour is unchanged for the case it was written for.
    let mut parser = parser(false);
    for _ in 0..4 {
        assert!(parser.semantic_feed(&[TOKENS.bos]).unwrap().is_empty());
    }
    let events = parser.semantic_feed(&ids("hi")).unwrap();
    assert_eq!(semantic(&events).1, "hi");
    assert!(
        parser
            .warnings()
            .iter()
            .any(|w| w.contains("sentence-begin")),
        "the stray markers stopped being reported"
    );
}

#[test]
fn text_between_ignored_control_tokens_resets_the_run() {
    // A long turn may carry a stray marker now and then; only an unbroken run is the broken model.
    let mut parser = parser(false);
    for _ in 0..6 {
        for _ in 0..8 {
            assert!(parser.semantic_feed(&[TOKENS.bos]).unwrap().is_empty());
        }
        parser.semantic_feed(&ids("x")).unwrap();
    }
    let events = parser.semantic_feed(&[TOKENS.bos]).unwrap();
    assert!(events.is_empty());
}
