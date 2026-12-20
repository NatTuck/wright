//! The EXACT live shape of chatcmpl_0040: the newline is delivered as prose, the decoder is
//! flushed, and the sentinel then arrives as the CONTROL TOKEN into an empty buffer. The opener
//! must still be recognised from `last_delivered`, and a SPACE before the same control-token
//! sentinel must still be prose.
use resin_recipe::{Decoder, DeepSeekV41Tokens, Error, Event};
use resin_recipe::deepseek::DeepSeekV41Parser;
mod common;
use common::SemanticParser;

const TOKENS: DeepSeekV41Tokens = DeepSeekV41Tokens { bos: 1000, eos: 1001, thinking_start: 1002, thinking_end: 1003, dsml: 1004 };
#[derive(Default)]
struct ByteDecoder(Vec<u8>);
impl Decoder for ByteDecoder {
    fn push(&mut self, ids: &[u32], _: u32) -> Result<resin_recipe::AttributedText, Error> {
        for &id in ids { self.0.push(u8::try_from(id).map_err(|_| Error::new("byte"))?); }
        let n = match std::str::from_utf8(&self.0) { Ok(_) => self.0.len(), Err(e) if e.error_len().is_none() => e.valid_up_to(), Err(_) => return Err(Error::new("utf8")) };
        Ok(resin_recipe::AttributedText::plain(String::from_utf8(self.0.drain(..n).collect()).unwrap()))
    }
    fn finish(&mut self) -> Result<resin_recipe::AttributedText, Error> { Ok(resin_recipe::AttributedText::plain(String::from_utf8_lossy(&std::mem::take(&mut self.0)).into_owned())) }
    fn reset(&mut self) { self.0.clear(); }
}
fn run(label: &str, lead: &str, opener: &str) -> (String, Vec<String>) {
    // lead as BYTES, then the sentinel as the control token, then the rest as bytes
    let mut response: Vec<u32> = lead.bytes().chain(opener.bytes()).map(u32::from).collect();
    response.push(TOKENS.dsml);
    response.extend(" calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>".bytes().map(u32::from));
    response.push(TOKENS.eos);
    let mut p = DeepSeekV41Parser::new(TOKENS, Box::<ByteDecoder>::default(), &[], false).unwrap();
    let mut content = String::new();
    let mut tools = Vec::new();
    for c in response.chunks(2) {
        for ev in p.semantic_feed(c).unwrap() {
            match ev {
                Event::TextDelta { delta } => content.push_str(&delta),
                Event::ToolCallStart { name, .. } => tools.push(name),
                _ => {}
            }
        }
    }
    println!("{label:12} tools={tools:?} content={content:?} warn={:?}", p.warnings());
    (content, tools)
}
#[test]
fn the_control_token_opener_after_a_flush() {
    // chatcmpl_0040's exact shape: one newline delivered, flush, sentinel as a control token
    let (content, tools) = run("nl-then-ctl", "…aul", "\n<");
    assert_eq!(tools, vec!["f"], "{content:?}");
    assert_eq!(content, "…aul");
    // the prose side after a flush: a SPACE before the control-token sentinel is prose
    let (content, tools) = run("space-then-ctl", "write ", "<");
    assert!(tools.is_empty(), "a call was invented from prose after a flush: {tools:?}");
    assert!(content.contains("<｜DSML｜ calls>"), "{content:?}");
    // and nothing delivered before it: the true start of the turn
    let (_, tools) = run("start-ctl", "", "<");
    assert_eq!(tools, vec!["f"]);
    // a bare CR is a line break too, so `\r<` opens and the CR is the opener's (trimmed from
    // content) -- deliberate, the same rule as the pinned `answer\r` + `\n<` case
    let (content, tools) = run("cr-then-ctl", "answer\r", "<");
    assert_eq!(tools, vec!["f"], "{content:?}");
    assert_eq!(content, "answer");
}
