//! The ROUND TRIP: a tool call the parser produces, written back into history by the renderer
//! and parsed again, must survive. The renderer emits `\n\n<｜DSML｜ calls>`; the parser now also
//! accepts a one-newline opener -- so this pins that the renderer's own spelling is still on the
//! accepted side, which is the contract multi-turn tool use depends on. A parser change that
//! rejects the renderer's opener breaks turn 2 of every tool-calling conversation.
use resin_recipe::{Decoder, DeepSeekV41Tokens, Error, Event, PromptSpan, Recipe};
use resin_recipe::deepseek::{DeepSeekV41Parser, DeepSeekV41Recipe};
mod common;
use common::SemanticParser;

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
    fn push(&mut self, ids: &[u32], _: u32) -> Result<resin_recipe::AttributedText, Error> {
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

/// The encoder the round trip needs: every byte is its own token, and the recipe's special
/// markers become the fixture's control ids. This is `Prompt::encode`'s contract, with the
/// tokenizer replaced by identity so the token stream is the rendered text byte for byte.
struct ByteEncoder;
impl resin_recipe::Encoder for ByteEncoder {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, Error> {
        Ok(text.bytes().map(u32::from).collect())
    }
    fn special_id(&self, spelling: &str) -> Result<u32, Error> {
        // Only the RESPONSE grammar's five markers are control tokens in this fixture. Every
        // other prompt sentinel (`<｜User｜>`, `<｜Assistant｜>`, `<｜tool▁result｜>`...) is
        // prompt-only scaffolding the model never emits, so it has no response id: the
        // round-trip stream needs its BYTES, and `encode` cannot express that per span. The
        // caller maps the prompt-only markers to text spans before encoding (see below).
        match spelling {
            "｜DSML｜" => Ok(TOKENS.dsml),
            "<｜begin▁of▁sentence｜>" => Ok(TOKENS.bos),
            "<｜end▁of▁sentence｜>" => Ok(TOKENS.eos),
            "<think>" => Ok(TOKENS.thinking_start),
            "</think>" => Ok(TOKENS.thinking_end),
            other => Err(Error::new(format!("no id for special {other:?}"))),
        }
    }
}

/// A rendered history: the user's question, the assistant's call, and the tool's answer. The
/// parser must find the SAME call in the assistant turn the renderer wrote.
#[test]
fn a_rendered_tool_call_parses_back_as_the_same_call() {
    let recipe = DeepSeekV41Recipe::default();
    let request = serde_json::json!({
        "messages": [
            {"role": "user", "content": "list the files"},
            {"role": "assistant", "tool_calls": [
                {"function": {"name": "shell-cmd", "arguments": "{\"command\": \"ls /tmp\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_0", "content": "a.txt"}
        ]
    });
    let prompt = recipe.render(&request).unwrap();
    let text = prompt.rendered_text();
    assert!(
        text.contains("<｜DSML｜ calls>"),
        "the renderer did not write the opener: {text:?}"
    );
    // exactly the stream the model would emit for this history: text bytes as bytes, the five
    // response markers as their control ids, and every prompt-only sentinel as its literal bytes
    // (the model never produces those as control tokens in a response, and the parser treats only
    // the five registered ids as control).
    let mut ids = Vec::new();
    for span in &prompt.spans {
        match span {
            PromptSpan::Text(text) => ids.extend(text.bytes().map(u32::from)),
            PromptSpan::Special(text) => match resin_recipe::Encoder::special_id(&ByteEncoder, text) {
                Ok(id) => ids.push(id),
                Err(_) => ids.extend(text.bytes().map(u32::from)),
            },
        }
    }
    // the assistant turn's opener is a real control token in this stream
    assert!(ids.contains(&TOKENS.dsml), "the renderer wrote no DSML special");
    let mut parser: DeepSeekV41Parser =
        DeepSeekV41Parser::new(TOKENS, Box::<ByteDecoder>::default(), &[], false).unwrap();
    let mut events = Vec::new();
    for chunk in ids.chunks(3) {
        events.extend(parser.semantic_feed(chunk).unwrap());
    }
    events.extend(parser.semantic_finish(resin_recipe::FinishReason::Stop).unwrap());

    let mut tools: Vec<(String, String)> = Vec::new();
    for event in &events {
        match event {
            Event::ToolCallStart { index, name, .. } => {
                assert_eq!(*index, tools.len());
                tools.push((name.clone(), String::new()));
            }
            Event::ToolCallArgumentsDelta { index, delta } => tools[*index].1.push_str(delta),
            _ => {}
        }
    }
    assert_eq!(tools.len(), 1, "the rendered call did not parse back: {events:?}");
    assert_eq!(tools[0].0, "shell-cmd");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&tools[0].1).unwrap(),
        serde_json::json!({"command": "ls /tmp"})
    );
    // and the parser's own provenance stream is what it read: no DSML markup was left as content
    let warnings = parser.warnings();
    assert!(
        !warnings.iter().any(|w| w.contains("DSML tool markup as content")),
        "the renderer's own opener was read as prose: {warnings:?}"
    );
    // the renderer puts the opener after TWO newlines: that spelling is still accepted
    assert!(text.contains("\n\n<｜DSML｜ calls>"), "{text:?}");
    // and the special spans are exactly the sentinels the encoder resolved
    assert!(prompt.spans.iter().any(|span| matches!(span, PromptSpan::Special(s) if s == DSML)));
}

const DSML: &str = "｜DSML｜";
