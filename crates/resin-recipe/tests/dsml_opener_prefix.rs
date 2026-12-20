//! The opener's leading whitespace is matched LITERALLY (`OPENER_BEFORE = "\n\n<"`), so a tool
//! call the model opens with one newline, a quote, or a space is not an opener at all: the bare
//! sentinel is taken as the closing half of the protocol and delivered as content (#12's path),
//! and the call is lost. Seen on typhon:8002, chatcmpl_0040 (dev @ 0657434):
//!
//!     WARNING ... DeepSeek emitted malformed DSML tool markup
//!     WARNING ... delivered DSML tool markup as content instead of as a tool call
//!                 (at content byte 5): "aul\n<｜DSML｜"
//!
//! The model wrote `...aul\n<｜DSML｜ calls>` -- ONE newline -- and the vendor template shows the
//! opener both after `\n\n` (its example) and inside quotes (`"<｜DSML｜ calls>"`, its instruction
//! line), so the model is entitled to either. This pins the opener at every line/quote start,
//! and pins that a sentinel GLUED to a word is still content (the #12 rule this must not widen).

mod common;
use common::SemanticParser;

use resin_recipe::{Decoder, DeepSeekV41Tokens, Error, Event};
use serde_json::json;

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
    fn push(&mut self, ids: &[u32], _token_start: u32) -> Result<resin_recipe::AttributedText, Error> {
        for &id in ids {
            self.0
                .push(u8::try_from(id).map_err(|_| Error::new("invalid byte token"))?);
        }
        let length = match std::str::from_utf8(&self.0) {
            Ok(_) => self.0.len(),
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            Err(_) => return Err(Error::new("invalid UTF-8")),
        };
        Ok(resin_recipe::AttributedText::plain(
            String::from_utf8(self.0.drain(..length).collect()).unwrap(),
        ))
    }
    fn finish(&mut self) -> Result<resin_recipe::AttributedText, Error> {
        Ok(resin_recipe::AttributedText::plain(
            String::from_utf8_lossy(&std::mem::take(&mut self.0)).into_owned(),
        ))
    }
    fn reset(&mut self) {
        self.0.clear();
    }
}

/// `｜DSML｜` becomes the control token; everything else is bytes. The model chooses per token,
/// and `a_mixed_spelling_parses_in_both_directions` already pins that either is accepted.
fn ids(text: &str) -> Vec<u32> {
    let mut ids = Vec::new();
    for (index, text) in text.split("｜DSML｜").enumerate() {
        if index > 0 {
            ids.push(TOKENS.dsml);
        }
        ids.extend(text.bytes().map(u32::from));
    }
    ids
}

fn parser() -> resin_recipe::deepseek::DeepSeekV41Parser {
    resin_recipe::deepseek::DeepSeekV41Parser::new(
        TOKENS,
        Box::<ByteDecoder>::default(),
        &[],
        false,
    )
    .unwrap()
}

/// Everything after the opener, byte for byte the vendor template's protocol.
const BODY: &str = "\n<｜DSML｜ invoke name=\"shell-cmd\">\n<｜DSML｜ parameter name=\"command\" \
                    string=\"true\">cd /x && rg foo</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

/// `lead` is the prose the model wrote before the opener, `opener` the opener's own leading bytes.
/// Returns (content, tools, warnings) from the real grammar, chunked.
fn parse(lead: &str, opener: &str) -> (String, Vec<(String, serde_json::Value)>, Vec<String>) {
    let mut response = ids(&format!("{lead}{opener}｜DSML｜ calls>{BODY}"));
    response.push(TOKENS.eos);
    let mut p = parser();
    let mut events = Vec::new();
    for chunk in response.chunks(3) {
        match p.semantic_feed(chunk) {
            Ok(more) => events.extend(more),
            Err(error) => return (format!("ERROR: {error}"), vec![], p.warnings()),
        }
    }
    let mut content = String::new();
    let mut tools: Vec<(String, String)> = Vec::new();
    for event in &events {
        match event {
            Event::TextDelta { delta } => content.push_str(delta),
            Event::ToolCallStart { index, name, .. } => {
                assert_eq!(*index, tools.len());
                tools.push((name.clone(), String::new()));
            }
            Event::ToolCallArgumentsDelta { index, delta } => tools[*index].1.push_str(delta),
            _ => {}
        }
    }
    (
        content,
        tools
            .into_iter()
            .map(|(name, args)| (name, serde_json::from_str(&args).unwrap_or(json!(null))))
            .collect(),
        p.warnings(),
    )
}

const CALL: fn() -> (String, serde_json::Value) = || {
    ("shell-cmd".to_owned(), json!({"command": "cd /x && rg foo"}))
};

/// Every opener spelling the model is entitled to: on its own line, after one or two line
/// breaks, or at the start of the turn. Each must parse as exactly one call and flag nothing.
/// `want` is the content the prose in front must deliver: the lead minus any LINE BREAKS the
/// opener owns (a quote or a space before the opener is prose -- see the prose-side test).
#[test]
fn the_opener_is_recognised_at_every_line_start() {
    // (lead before the opener, the opener's own leading bytes, the content that must be delivered)
    let cases: &[(&str, &str, &str)] = &[
        // the template's example: two newlines (the control: works on dev). The breaks are the
        // opener's, so the prose is delivered without them.
        ("answer", "\n\n<", "answer"),
        // chatcmpl_0040 on typhon:8002 -- ONE newline
        ("…aul", "\n<", "…aul"),
        // start of the turn, no lead at all
        ("", "<", ""),
        // CRLF: the \r is the opener's too
        ("answer\r", "\n<", "answer"),
        // three newlines: still a line start, and the breaks are the opener's
        ("answer\n", "\n\n<", "answer"),
        // two newlines, the second split off into the opener's bytes
        ("answer\n\n", "<", "answer"),
        // the turn opens with the breaks themselves, no prose before
        ("\n\n", "<", ""),
    ];
    for (lead, opener, want) in cases {
        let (content, tools, warnings) = parse(lead, opener);
        assert_eq!(
            tools,
            vec![CALL()],
            "{opener:?} after {lead:?}: not a tool call. content={content:?} warnings={warnings:?}"
        );
        assert_eq!(content, *want, "{opener:?} after {lead:?}: the lead changed");
        assert!(
            warnings.is_empty(),
            "{opener:?} after {lead:?}: a well-formed call was flagged: {warnings:?}"
        );
    }
}

/// THE PROSE SIDE, and the reason the boundary is a LINE BREAK and nothing else: the template
/// quotes the opener in its own instruction line (`"<｜DSML｜ calls>"`), so a model explaining
/// the format writes `write "<｜DSML｜ calls>" like that`. With a quote as a boundary that was
/// taken as an opener, its bytes vanished from the content, and -- in the worst case -- the
/// REAL call that followed the example was swallowed into the broken markup. A space or a tab
/// before the opener is prose for the same reason. None of these may become a call, and the
/// real call after one must still parse.
#[test]
fn a_quoted_or_mid_sentence_opener_is_prose_and_costs_nothing_after_it() {
    // the opener described, not written: content, reported once, no call
    for (label, lead) in [
        ("quote", "write \""),
        ("single-quote", "write '"),
        ("space", "write "),
        ("tab", "write\t"),
        ("glued", "write"),
    ] {
        let (content, tools, warnings) = parse(lead, "<");
        assert!(tools.is_empty(), "{label}: a call was invented from prose: {tools:?}");
        assert!(content.contains("<｜DSML｜ calls>"), "{label}: the bytes changed: {content:?}");
        assert!(
            warnings.iter().any(|w| w.contains("DSML tool markup as content")),
            "{label}: not reported: {warnings:?}"
        );
    }
    // the dangerous shape: an example in quotes, THEN a real call on its own line. The real call
    // must parse and the example must come back as content.
    let mut response = ids(
        "Example: \"<｜DSML｜ calls>\". Now the real one:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke \
         name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    );
    response.push(TOKENS.eos);
    let mut p = parser();
    let mut events = Vec::new();
    for chunk in response.chunks(3) {
        events.extend(p.semantic_feed(chunk).unwrap());
    }
    let mut content = String::new();
    let mut tools: Vec<(String, String)> = Vec::new();
    for event in &events {
        match event {
            Event::TextDelta { delta } => content.push_str(delta),
            Event::ToolCallStart { index, name, .. } => {
                assert_eq!(*index, tools.len());
                tools.push((name.clone(), String::new()));
            }
            Event::ToolCallArgumentsDelta { index, delta } => tools[*index].1.push_str(delta),
            _ => {}
        }
    }
    assert_eq!(tools.len(), 1, "the real call after the example was lost: {events:?}");
    assert_eq!(tools[0].0, "f");
    assert!(
        content.contains("Example: \"<｜DSML｜ calls>\". Now the real one:"),
        "the example was eaten: {content:?}"
    );
}

/// THE OTHER SIDE (#12, which this fix must not widen): a sentinel glued to a word is prose's
/// closing half, not an opener. `ul｜DSML｜ calls>` mid-sentence is delivered as content and
/// reported, exactly as `closing_tags_with_no_opener_are_reported_not_silent` pins.
#[test]
fn a_sentinel_glued_to_a_word_is_still_content() {
    // "aul｜DSML｜ calls>" -- the lead's last byte runs straight into the sentinel
    let (content, tools, warnings) = parse("…aul", "");
    assert!(tools.is_empty(), "a call was invented from glued prose: {tools:?}");
    assert!(content.contains("aul｜DSML｜ calls>"), "{content:?}");
    assert!(
        warnings.iter().any(|w| w.contains("DSML tool markup as content")),
        "not reported: {warnings:?}"
    );
    // and a word's final letter before a NEWLINE is not "glued": that is the one-newline opener
    let (content, tools, warnings) = parse("…aul", "\n<");
    assert_eq!(tools, vec![CALL()], "{content:?} {warnings:?}");
}

/// The two-newline opener keeps working byte-for-byte through the control token (the control arm
/// of the fix): the template's own spelling must not regress.
#[test]
fn the_template_opener_still_parses_through_the_control_token() {
    let (content, tools, warnings) = parse("answer", "\n\n<");
    assert_eq!(tools, vec![CALL()]);
    assert_eq!(content, "answer");
    assert!(warnings.is_empty(), "{warnings:?}");
}
