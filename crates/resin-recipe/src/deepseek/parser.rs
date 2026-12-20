use super::{BOS, DSML, EOS, TAGS, THINKING_END, THINKING_START};
use crate::parser::{EventSink, Grammar, Parser, tokens};
use crate::{AttributedText, Decoder, Error, Event, FinishReason};
use std::collections::HashSet;

tokens! { DeepSeekV41Tokens {
    bos => [BOS], eos => [EOS], thinking_start => [THINKING_START],
    thinking_end => [THINKING_END], dsml => [DSML],
}}

/// How many *consecutive* response control tokens the grammar may ignore before the turn is declared
/// broken. #2 made every marker the model should not have emitted a warning, and that is right for a
/// marker: a turn the model has already spent is not worth discarding over one. A run is a different
/// thing -- it is the model not producing a turn at all, and the client cannot tell it from a slow first
/// token. #8 dropped 2,270 `bos` tokens over 18 s, the parser ignored every one, and the client got
/// silence and then a fresh document.
///
/// 16 is four speculative steps at the production draft width (`--spec-draft-n-max 3`, four tokens a
/// step), so no sample of a working model produces it; and at the ~120 tok/s #8 measured it is ~130 ms,
/// so the client learns the turn is dead before it has waited a second.
const MAX_IGNORED_CONTROL_RUN: usize = 16;

/// What an opener puts before the sentinel: the `<`, at a boundary (`Buffer::at_boundary`). The
/// sentinel alone is the closing half of the protocol (#12); the `<` in front of it is the one
/// thing that tells the two apart, and the boundary is what keeps a sentinel glued to a word on
/// the prose side. The exact NUMBER of line breaks in front is NOT part of the contract: the
/// template's example shows `\n\n<` and the model writes `\n<` too. A quote is NOT a boundary --
/// the template quotes the opener in its instruction line, and a model describing the format
/// writes that (see `Buffer::at_boundary`).
const OPENER_BEFORE: &str = "<";

/// How much delivered content is kept for a report's excerpt. Enough to show the markup that led up
/// to a stray sentinel, far short of keeping the turn.
const CONTENT_TAIL: usize = 80;

/// How much of the response a report quotes at most.
const EXCERPT: usize = 200;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Stage {
    Reasoning,
    Content,
    Calls,
    Name,
    Arguments,
    ParameterName,
    ParameterAttribute,
    ParameterValue {
        string: bool,
    },
    Done,
    /// The tool markup went somewhere the grammar cannot follow. Everything from here is delivered
    /// as plain content so the turn still completes.
    Broken,
}

/// A marker, matched by text alone. Provenance is deliberately ignored: the DSML sentinel is
/// spelled both ways -- `control()` pushes the token as text, and the model also writes it out as
/// ordinary tokens -- and the vendor parser (`encoding.py`) reads tool calls from text with no
/// token-id check, so a marker that required the control token would miss a well-formed call.
/// Protocol is told apart from prose by the opener STARTING a line, quote or the turn, not by
/// provenance and not by an exact whitespace prefix (see `Marker::opener`). The thinking markers
/// are a different matter and do keep the distinction: they are matched by token id in
/// `control()`, which is what keeps a literal `</think>` in ordinary text from ending the
/// reasoning block.
struct Marker {
    text: String,
    /// Text that must not immediately precede the match. The bare sentinel uses this so a
    /// sentinel that is really an opener still arriving is not read as the closing half of a call
    /// the model never opened.
    not_after: &'static str,
    /// Whether the match must sit at a boundary: start of buffer, after a newline, after a quote,
    /// or after whitespace. An opener does (it begins a line of protocol); a glued sentinel does
    /// not, and stays prose.
    at_boundary: bool,
}

impl Marker {
    fn plain(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            not_after: "",
            at_boundary: false,
        }
    }

    fn dsml(before: &str, after: &str) -> Self {
        Self {
            text: format!("{before}{DSML}{after}"),
            not_after: "",
            at_boundary: false,
        }
    }

    /// The opener: the `<` sentinel then ` calls>`, wherever a line of protocol may start. The
    /// template's example puts it after `\n\n`, and the model also writes it after one newline
    /// (typhon:8002 chatcmpl_0040: `...aul\n<｜DSML｜ calls>`, delivered as content because the
    /// prefix was matched literally). The LINE-START boundary is what keeps a sentinel glued to a
    /// word (`aul｜DSML｜ calls>`) -- and one mid-sentence, after a quote or a space -- on the prose
    /// side, where #12 put it.
    fn opener(after: &str) -> Self {
        Self {
            text: format!("{OPENER_BEFORE}{DSML}{after}"),
            not_after: "",
            at_boundary: true,
        }
    }

    /// The sentinel alone, but never the opener's own: a sentinel with the opener's `<` in front
    /// of it is an opener that has not finished arriving.
    fn sentinel() -> Self {
        Self {
            text: DSML.to_owned(),
            not_after: OPENER_BEFORE,
            at_boundary: false,
        }
    }
}

impl Buffer {
    /// Whether `at` sits where a line of protocol may begin: the start of the buffer, or right
    /// after a line break. ONLY a line break -- a quote or a space is prose, and the template
    /// quotes the opener in its own instruction line (`"<｜DSML｜ calls>"`): a model explaining the
    /// format writes that, and reading it as an opener swallowed the real call that followed
    /// (the adversarial probe `quoted-then-real`). The template's EXAMPLE puts the opener on its
    /// own line after `\n\n`; the model is entitled to one newline, not to mid-sentence.
    fn at_boundary(&self, at: usize) -> bool {
        let before = match at {
            0 => self.last_delivered, // the buffer was flushed: the byte the client last saw
            _ => self.text.as_bytes().get(at - 1).copied(),
        };
        // `None` at `at == 0` with nothing delivered is the true start of the turn.
        before.is_none_or(|byte| matches!(byte, b'\n' | b'\r'))
    }
}

/// The pending suffix is bounded by a marker's length, except for a tool name
/// or parameter key that must be complete before it can be JSON escaped.
#[derive(Default)]
struct Buffer {
    text: AttributedText,
    /// Which bytes came from a control token. Markers ignore it (see `Marker`); `skip_whitespace`
    /// still reads it, so a sentinel is never consumed as whitespace.
    special: Vec<bool>,
    /// The last byte this buffer ever DELIVERED as content, across flushes. `Parser::run` flushes
    /// the decoder before every control token, so an opener that arrives as the control token is
    /// pushed into an EMPTY buffer where `at == 0` -- which `at_boundary` would read as the start
    /// of the turn, making `write <｜DSML｜ calls>` (a space, prose) an opener. The byte in front
    /// of the flush is what decides.
    last_delivered: Option<u8>,
}

impl Buffer {
    fn push(&mut self, text: AttributedText, special: bool) {
        self.special
            .extend(std::iter::repeat_n(special, text.len()));
        self.text.push(text);
    }

    fn take(&mut self, length: usize) -> AttributedText {
        self.special.drain(..length);
        if length > 0 {
            self.last_delivered = self.text.as_bytes().get(length - 1).copied();
        }
        self.text.take(length)
    }

    fn clear(&mut self) {
        self.text.clear();
        self.special.clear();
    }

    fn matches(&self, at: usize, marker: &Marker, length: usize) -> bool {
        self.text.as_bytes().get(at..at + length) == Some(&marker.text.as_bytes()[..length])
            && (marker.not_after.is_empty() || !self.follows(at, marker.not_after))
            && (!marker.at_boundary || self.at_boundary(at))
    }

    /// Whether `text` ends exactly where `at` begins.
    fn follows(&self, at: usize, text: &str) -> bool {
        at >= text.len() && self.text.as_bytes().get(at - text.len()..at) == Some(text.as_bytes())
    }

    /// The first complete marker in the buffer: its byte offset and its index in `markers`.
    /// Consumes nothing.
    fn find(&self, markers: &[Marker]) -> Option<(usize, usize)> {
        let mut found: Option<(usize, usize)> = None;
        for (index, marker) in markers.iter().enumerate() {
            let mut offset = 0;
            while let Some(at) = self.text[offset..].find(&marker.text) {
                let at = offset + at;
                if self.matches(at, marker, marker.text.len()) {
                    if found.is_none_or(|(best, _)| at < best) {
                        found = Some((at, index));
                    }
                    break;
                }
                offset = at + self.text[at..].chars().next().unwrap().len_utf8();
            }
        }
        found
    }

    /// How many trailing bytes could still turn into one of the markers, and so cannot be delivered
    /// yet. A marker split across two pushes is recognised when its second half arrives; the halves
    /// are never delivered as text. The opener is anchored at its `<`, so the line breaks the
    /// template puts in front of it are not part of its text -- and they must be held BOTH while
    /// the buffer ends on them (a chunk boundary inside the breaks) AND while it ends on a partial
    /// opener (`\n\n<`, `\n\n<｜DSML｜ c`): in the second case the breaks are no longer trailing,
    /// so they are counted from the partial's start instead. Otherwise `answer\n\n` is delivered
    /// the moment `<` arrives, and the call is announced after a stray blank line.
    fn held(&self, markers: &[Marker]) -> usize {
        let longest = markers
            .iter()
            .map(|marker| marker.text.len())
            .max()
            .unwrap_or(0);
        let partial = (1..=self.text.len().min(longest.saturating_sub(1)))
            .rev()
            .find(|&length| {
                let start = self.text.len() - length;
                self.text.is_char_boundary(start)
                    && markers.iter().any(|marker| {
                        length < marker.text.len() && self.matches(start, marker, length)
                    })
            })
            .unwrap_or(0);
        if !markers.iter().any(|marker| marker.at_boundary) {
            return partial;
        }
        // the text a partial opener (if any) begins at: its own line breaks sit just before it.
        // Only line breaks: a space before the opener is prose and is never held.
        let stable = self.text.len() - partial;
        let before_partial = &self.text.text[..stable];
        let breaks = before_partial.len()
            - before_partial.trim_end_matches(['\n', '\r']).len();
        partial + breaks
    }

    /// Return stable text before the first marker, consuming it if one matched. The index says which
    /// one matched, and the marker's own text comes back with it because on some paths it is
    /// content: the closing half of the protocol is delivered as text, not consumed.
    fn until(&mut self, markers: &[Marker]) -> (AttributedText, Option<(usize, AttributedText)>) {
        match self.find(markers) {
            Some((at, index)) => {
                let text = self.take(at);
                let marker = self.take(markers[index].text.len());
                (text, Some((index, marker)))
            }
            None => (self.take(self.text.len() - self.held(markers)), None),
        }
    }

    fn skip_whitespace(&mut self) {
        let length = self
            .text
            .bytes()
            .zip(&self.special)
            .take_while(|(byte, special)| !**special && byte.is_ascii_whitespace())
            .count();
        self.take(length);
    }

    /// Consume one of the expected markers, or wait for more bytes.
    fn expect(&mut self, markers: &[Marker]) -> Result<Option<usize>, Error> {
        for (index, marker) in markers.iter().enumerate() {
            if self.text.len() >= marker.text.len() && self.matches(0, marker, marker.text.len()) {
                self.take(marker.text.len());
                return Ok(Some(index));
            }
        }
        if markers.iter().any(|marker| {
            self.text.len() < marker.text.len() && self.matches(0, marker, self.text.len())
        }) {
            return Ok(None);
        }
        Err(Error::new("DeepSeek emitted malformed DSML tool markup"))
    }
}

/// Incremental DSML parsing. A DSML marker is recognised by its text, whether the sentinel arrived
/// as the control token or was spelled out as ordinary tokens; only the opener's line start and
/// the thinking markers' control provenance tell protocol from prose.
pub type DeepSeekV41Parser = Parser<DeepSeekV41Grammar>;
pub struct DeepSeekV41Grammar {
    tokens: DeepSeekV41Tokens,
    stage: Stage,
    buffer: Buffer,
    name: String,
    parameter_name: String,
    parameter_names: HashSet<String>,
    tool_index: usize,
    /// A `ToolCallStart` went out for the call being parsed and its argument object is still
    /// open. Nothing may be delivered as arguments until this is true: there is no call for the
    /// client to attach them to.
    announced: bool,
    first_parameter: bool,
    /// The parameter being parsed is a repeat of one already emitted; its value is dropped.
    skip_parameter: bool,
    /// Consecutive response control tokens that were ignored (`MAX_IGNORED_CONTROL_RUN` ends the turn).
    ignored_run: usize,
    /// Content bytes delivered so far, so a report can say where the markup it is about sat.
    content_bytes: usize,
    /// The last `CONTENT_TAIL` bytes of content delivered, for a report's excerpt.
    content_tail: String,
    /// DSML markup has already been delivered as content and reported. One report per response: the
    /// first one names the defect and a second says nothing new.
    stray_markup: bool,
    ended: bool,
}

impl DeepSeekV41Parser {
    pub fn new(
        tokens: DeepSeekV41Tokens,
        decoder: Box<dyn Decoder>,
        prompt_ids: &[u32],
        thinking: bool,
    ) -> Result<Self, Error> {
        tokens.validate()?;
        let thinking = prompt_ids
            .iter()
            .rev()
            .find_map(|&id| {
                if id == tokens.thinking_start {
                    Some(true)
                } else if id == tokens.thinking_end {
                    Some(false)
                } else {
                    None
                }
            })
            .unwrap_or(thinking);
        Ok(Self::with_grammar(
            DeepSeekV41Grammar {
                tokens,
                stage: if thinking {
                    Stage::Reasoning
                } else {
                    Stage::Content
                },
                buffer: Buffer::default(),
                name: String::new(),
                parameter_name: String::new(),
                parameter_names: HashSet::new(),
                tool_index: 0,
                announced: false,
                first_parameter: true,
                skip_parameter: false,
                ignored_run: 0,
                content_bytes: 0,
                content_tail: String::new(),
                stray_markup: false,
                ended: false,
            },
            decoder,
        ))
    }
}

impl DeepSeekV41Grammar {
    /// Deliver text as content. Every path that delivers content goes through here, because a
    /// response whose content carries DSML markup is a turn the model spent writing protocol the
    /// engine did not use: #12 was exactly that, delivered as a clean `stop` with nothing said about
    /// it. The bytes are delivered unchanged either way -- this reports, it never fails, because a
    /// marker is not worth killing a turn over (#2). `lookahead` is what follows in the buffer, so
    /// the excerpt can name the markup the model actually wrote.
    fn content(&mut self, text: AttributedText, lookahead: &str, events: &mut EventSink) {
        if text.is_empty() {
            return;
        }
        if let Some(at) = text.text.find(DSML) {
            self.report_stray_markup(at, &text.text[at..], lookahead, events);
        }
        self.content_bytes += text.len();
        self.content_tail.push_str(&text.text);
        let excess = self.content_tail.len().saturating_sub(CONTENT_TAIL);
        if excess > 0 {
            let mut cut = excess;
            while !self.content_tail.is_char_boundary(cut) {
                cut += 1;
            }
            self.content_tail.drain(..cut);
        }
        events.text(text, false);
    }

    /// Say once per response that DSML markup is being delivered as content. The excerpt is bounded:
    /// a warning is a log line, not a second copy of the turn.
    fn report_stray_markup(
        &mut self,
        at: usize,
        near: &str,
        lookahead: &str,
        events: &mut EventSink,
    ) {
        if self.stray_markup {
            return;
        }
        self.stray_markup = true;
        // The sentinel usually arrives on its own -- `control()` pushes it as a separate token --
        // so the excerpt leans on the content already delivered in front of it.
        let excerpt: String = self
            .content_tail
            .chars()
            .chain(near.chars())
            .chain(lookahead.chars())
            .take(EXCERPT)
            .collect();
        events.warn(format!(
            "DeepSeek delivered DSML tool markup as content instead of as a tool call \
             (at content byte {}): {excerpt:?}",
            self.content_bytes + at
        ));
    }

    fn argument(&self, text: String, events: &mut EventSink) {
        if !text.is_empty() {
            events.push(Event::ToolCallArgumentsDelta {
                index: self.tool_index,
                delta: text,
            });
        }
    }

    /// Close the argument object an announced call left open, so what the client receives is JSON
    /// it can parse rather than the half-written `{"q": "abc` a truncated turn would otherwise
    /// leave it with. Returns the text still to deliver, which always ends the object.
    ///
    /// `delta` is what the grammar had buffered but not yet delivered. Inside a string value it is
    /// the rest of that string, escaped exactly as the normal path escapes it. Anywhere else it is
    /// half-written markup -- a partial parameter name, a partial `string="true"` attribute, or a
    /// fragment of a marker -- which is not a value and is dropped.
    fn close_arguments(&mut self, delta: AttributedText) -> String {
        let mut tail = String::new();
        // A duplicate parameter emitted no key and no value, so only the object is open.
        if !self.skip_parameter {
            match self.stage {
                Stage::ParameterValue { string: true } => {
                    let quoted = serde_json::to_string(&delta.text).unwrap();
                    tail.push_str(&quoted[1..quoted.len() - 1]);
                    tail.push('"');
                }
                Stage::ParameterValue { string: false } => {
                    // In `ParameterValue` the value has already gone out; the buffer only ever
                    // holds a prefix of the closing marker, which is not a value and is dropped.
                }
                // The key went out and the value never started. `null` is the only thing that
                // closes it and still parses.
                Stage::ParameterAttribute => tail.push_str("null"),
                _ => {}
            }
        }
        tail.push('}');
        self.announced = false;
        self.skip_parameter = false;
        tail
    }

    /// A marker the grammar expected but did not find. The tool markup is unusable from here, so
    /// whatever is buffered goes out as content and the turn continues in `Broken`; the response is
    /// still delivered, which is the whole point of not raising here.
    fn markup(
        &mut self,
        found: Result<Option<usize>, Error>,
        events: &mut EventSink,
    ) -> Option<usize> {
        match found {
            Ok(value) => value,
            Err(error) => {
                events.warn(error.to_string());
                if self.announced {
                    // The client already saw this call start, so the object it opened has to be
                    // closed even though the markup is unusable from here.
                    let tail = self.close_arguments(AttributedText::default());
                    self.argument(tail, events);
                }
                let text = self.buffer.take(self.buffer.text.len());
                self.content(text, "", events);
                self.stage = Stage::Broken;
                None
            }
        }
    }

    fn push(
        &mut self,
        text: AttributedText,
        special: bool,
        events: &mut EventSink,
    ) -> Result<(), Error> {
        let (calls, invoke, parameter) = TAGS;
        // Text is the model producing a turn, so whatever run of ignored markers preceded it is over.
        // EMPTY text is not: `Parser::run` flushes the decoder before every control token, and an empty
        // flush would otherwise reset the run on every token of it.
        if !text.is_empty() {
            self.ignored_run = 0;
        }
        self.buffer.push(text, special);
        loop {
            match self.stage {
                Stage::Reasoning => {
                    let text = self.buffer.take(self.buffer.text.len());
                    if !text.is_empty() {
                        events.text(text, true);
                    }
                    break;
                }
                Stage::Content => {
                    // The opener is the protocol, whatever the provenance of its sentinel: a complete
                    // call written out literally is a call the vendor parser accepts, and reading
                    // it as content left a well-formed turn with no tool call (deepseek.rs renders
                    // that content back into history verbatim, so the model then continues from a
                    // malformed conversation). The bare sentinel is the closing half of it, which
                    // the model sometimes emits with nothing before it (#12): an opener-only search
                    // delivers that as content and never notices, so the client persists a
                    // degenerate turn and the log says nothing about why.
                    let (mut text, found) = self.buffer.until(&[
                        Marker::opener(&format!("{calls}>")),
                        Marker::sentinel(),
                    ]);
                    // The opener's own LINE BREAKS belong to the opener, not to the prose in
                    // front of it: the template puts `\n\n` there, and `answer\n\n<｜DSML｜ calls>`
                    // always delivered `answer` because the opener consumed both. With the opener
                    // anchored at the `<` (so one newline works too), drop the line
                    // breaks that precede it -- but only when an opener matched: the bare
                    // sentinel's bytes are the model's own, and #12 delivers every one of them,
                    // and a SPACE before the opener is prose (an unterminated ` <｜DSML｜` keeps
                    // it, `an_unterminated_literal_opener_stays_content`). Nothing is lost: the
                    // renderer writes its own `\n\n<` when it puts a call back into history.
                    let text = match found {
                        Some((0, _)) => {
                            let end = text.text.trim_end_matches(['\n', '\r']).len();
                            text.take(end)
                        }
                        _ => text,
                    };
                    self.content(text, "", events);
                    match found {
                        None => break,
                        Some((0, _)) => self.stage = Stage::Calls,
                        Some((_, markup)) => {
                            // Delivered as content, exactly as it was before this check existed.
                            // The excerpt wants what is still buffered behind the marker, which is
                            // the rest of the protocol the model wrote.
                            let lookahead = self.buffer.text.text.clone();
                            self.content(markup, &lookahead, events);
                        }
                    }
                }
                Stage::Calls => {
                    self.buffer.skip_whitespace();
                    let found = self.buffer.expect(&[
                        Marker::dsml("<", &format!("{invoke} name=\"")),
                        Marker::dsml("</", &format!("{calls}>")),
                    ]);
                    match self.markup(found, events) {
                        None => break,
                        Some(0) => {
                            self.stage = Stage::Name;
                        }
                        Some(_) => {
                            self.stage = Stage::Done;
                        }
                    }
                }
                Stage::Name => {
                    let (text, found) = self.buffer.until(&[Marker::plain("\">")]);
                    self.name.push_str(&text);
                    if found.is_none() {
                        break;
                    }
                    events.push(Event::ToolCallStart {
                        index: self.tool_index,
                        id: format!("call_{}", self.tool_index),
                        name: std::mem::take(&mut self.name),
                    });
                    self.announced = true;
                    self.argument("{".into(), events);
                    self.parameter_names.clear();
                    self.first_parameter = true;
                    self.stage = Stage::Arguments;
                }
                Stage::Arguments => {
                    self.buffer.skip_whitespace();
                    let found = self.buffer.expect(&[
                        Marker::dsml("<", &format!("{parameter} name=\"")),
                        Marker::dsml("</", &format!("{invoke}>")),
                    ]);
                    match self.markup(found, events) {
                        None => break,
                        Some(0) => {
                            self.stage = Stage::ParameterName;
                        }
                        Some(_) => {
                            self.argument("}".into(), events);
                            self.announced = false;
                            self.tool_index += 1;
                            self.stage = Stage::Calls;
                        }
                    }
                }
                Stage::ParameterName => {
                    let (text, found) = self.buffer.until(&[Marker::plain("\" string=\"")]);
                    self.parameter_name.push_str(&text);
                    if found.is_none() {
                        break;
                    }
                    // A repeated parameter is a model quirk, not a reason to fail: the first one
                    // already stands, so the repeat's value is parsed and discarded.
                    let duplicate = !self.parameter_names.insert(self.parameter_name.clone());
                    if duplicate {
                        events.warn(format!(
                            "duplicate tool parameter {:?} dropped",
                            self.parameter_name
                        ));
                    } else {
                        let separator = if self.first_parameter { "" } else { ", " };
                        self.argument(
                            format!(
                                "{separator}{}: ",
                                serde_json::to_string(&self.parameter_name).unwrap()
                            ),
                            events,
                        );
                        self.first_parameter = false;
                    }
                    self.skip_parameter = duplicate;
                    self.parameter_name.clear();
                    self.stage = Stage::ParameterAttribute;
                }
                Stage::ParameterAttribute => {
                    let found = self
                        .buffer
                        .expect(&[Marker::plain("true\">"), Marker::plain("false\">")]);
                    match self.markup(found, events) {
                        None => break,
                        Some(index) => {
                            let string = index == 0;
                            if string && !self.skip_parameter {
                                self.argument("\"".into(), events);
                            }
                            self.stage = Stage::ParameterValue { string };
                        }
                    }
                }
                Stage::ParameterValue { string } => {
                    let (text, found) = self
                        .buffer
                        .until(&[Marker::dsml("</", &format!("{parameter}>"))]);
                    if !self.skip_parameter {
                        let text = if string {
                            let quoted = serde_json::to_string(&text.text).unwrap();
                            quoted[1..quoted.len() - 1].to_owned()
                        } else {
                            text.text
                        };
                        self.argument(text, events);
                    }
                    if found.is_none() {
                        break;
                    }
                    if string && !self.skip_parameter {
                        self.argument("\"".into(), events);
                    }
                    self.skip_parameter = false;
                    self.stage = Stage::Arguments;
                }
                Stage::Done => {
                    let text = self.buffer.take(self.buffer.text.len());
                    if !text.is_empty() {
                        events.warn("content after the tool calls delivered as text");
                    }
                    self.content(text, "", events);
                    break;
                }
                Stage::Broken => {
                    let text = self.buffer.take(self.buffer.text.len());
                    self.content(text, "", events);
                    break;
                }
            }
        }
        Ok(())
    }
}

impl Grammar for DeepSeekV41Grammar {
    fn channel(&self) -> Option<&'static str> {
        // `Done` and `Broken` deliver their text as content, so labelling their tokens `tool`
        // would drop the tokens' scores and tell the client the wrong thing.
        (!matches!(
            self.stage,
            Stage::Content | Stage::Reasoning | Stage::Broken | Stage::Done
        ))
        .then_some("tool")
    }
    fn is_control(&self, id: u32) -> bool {
        self.tokens.ids().contains(&id)
    }
    fn ended(&self) -> bool {
        self.ended
    }
    fn text(&mut self, text: AttributedText, events: &mut EventSink) -> Result<(), Error> {
        self.push(text, false, events)
    }
    fn control(&mut self, id: u32, events: &mut EventSink) -> Result<(), Error> {
        // Whether this control token was only a warning. The four ignored branches set it; the rest act
        // on the turn and end any run.
        let mut ignored = false;
        if id == self.tokens.eos {
            match self.stage {
                Stage::Content | Stage::Broken => {
                    let delta = self.buffer.take(self.buffer.text.len());
                    self.content(delta, "", events);
                }
                Stage::Done => {}
                Stage::Reasoning => {
                    events.warn("DeepSeek ended its turn inside a reasoning block");
                    let delta = self.buffer.take(self.buffer.text.len());
                    if !delta.is_empty() {
                        events.text(delta, true);
                    }
                }
                _ => {
                    // Mid tool call: what arrived is all there is, so the call is delivered
                    // truncated -- the same shape a dropped connection leaves the client with,
                    // except that the arguments are closed and therefore still parse.
                    if self.stage == Stage::Name {
                        // The opener and `invoke name="` were consumed and the name has no closing
                        // quote. The name itself is held outside the buffer, so an empty buffer here
                        // would end the turn with no content and no report at all. It is markup the
                        // model wrote as protocol: the bytes come back, and the defect is named.
                        events.warn(format!(
                            "DeepSeek ended its turn inside a tool call name: {:?}",
                            self.name
                        ));
                        let name = AttributedText::plain(std::mem::take(&mut self.name));
                        self.content(name, "", events);
                    } else {
                        // `ParameterName` also holds text outside the buffer, and it is NOT
                        // returned. A half-written key cannot go into the argument object without
                        // a value being invented for it, and as content next to a call that has
                        // already gone out it would read as a second, unrelated thing. Unlike the
                        // tool name, nothing is lost unseen: the call is delivered and this
                        // warning says the turn was cut short.
                        events.warn("DeepSeek ended its turn inside a tool call");
                    }
                    let delta = self.buffer.take(self.buffer.text.len());
                    if self.announced {
                        let tail = self.close_arguments(delta);
                        self.argument(tail, events);
                    } else {
                        // `Calls` and `Name` have not announced a call yet, so there is nothing
                        // for arguments to belong to: the half-written markup is content.
                        self.content(delta, "", events);
                    }
                }
            }
            self.ended = true;
        } else if id == self.tokens.thinking_end {
            // Meaningful only as the close of a reasoning block. Anywhere else it is a stray echo,
            // and in chat mode the rendered prompt itself ends with this marker, so the model
            // repeating it is at least as likely as its repeating <think>.
            if self.stage == Stage::Reasoning {
                self.stage = Stage::Content;
            } else {
                ignored = true;
                events.warn("DeepSeek emitted a stray thinking-end marker; ignored");
            }
        } else if id == self.tokens.dsml {
            self.push(AttributedText::plain(DSML), true, events)?;
        } else if id == self.tokens.bos {
            // no content and no structure: dropped, but worth saying out loud
            ignored = true;
            events.warn("DeepSeek emitted a sentence-begin token mid-response; ignored");
        } else if id == self.tokens.thinking_start {
            // A reasoning block re-opened. Inside one it is redundant. Outside one the stage is
            // deliberately left alone: switching to Reasoning would make `push` re-label
            // everything after it -- including a tool call -- as reasoning text, which is silent
            // corruption where the old code at least failed loudly.
            ignored = true;
            events.warn("DeepSeek emitted a stray thinking-start marker; ignored");
        } else {
            // Unreachable while `is_control` names exactly the five ids handled above; kept so a
            // sixth token field cannot pass through here unnamed.
            ignored = true;
            events.warn(format!("unexpected response control token {id} ignored"));
        }
        if !ignored {
            self.ignored_run = 0;
        } else {
            self.ignored_run += 1;
            if self.ignored_run >= MAX_IGNORED_CONTROL_RUN {
                return Err(Error::new(format!(
                    "the model emitted {} consecutive response control tokens it cannot use (last: id {id}); \
                     it is not producing a turn, so the request is failed instead of being dropped token by token",
                    self.ignored_run
                )));
            }
        }
        Ok(())
    }
    fn finish(&mut self, _reason: FinishReason, events: &mut EventSink) -> Result<(), Error> {
        if !self.ended {
            let delta = self.buffer.take(self.buffer.text.len());
            match self.stage {
                Stage::Reasoning if !delta.is_empty() => events.text(delta, true),
                Stage::Content | Stage::Broken if !delta.is_empty() => {
                    self.content(delta, "", events)
                }
                // A length stop inside a call. The call was announced, so its arguments have to
                // be closed or the client cannot execute it.
                _ if self.announced => {
                    let tail = self.close_arguments(delta);
                    self.argument(tail, events);
                }
                _ => {}
            }
        }
        self.buffer.clear();
        Ok(())
    }
}
