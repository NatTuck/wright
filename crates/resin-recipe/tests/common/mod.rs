use resin_recipe::{Error, Event, FinishReason, ResponseParser};

/// Grammar fixtures compare semantic events; provenance has its own integration tests.
pub trait SemanticParser: ResponseParser {
    fn semantic_feed(&mut self, ids: &[u32]) -> Result<Vec<Event>, Error> {
        self.feed(ids)
            .map(|events| events.into_iter().map(|event| event.event).collect())
    }
    /// Finish the response (EOS) and collect its events; the counterpart of `semantic_feed` for
    /// a test that flushes the grammar at the end of a turn.
    #[allow(dead_code)] // the shared helper module is compiled into every grammar's test binary
    fn semantic_finish(&mut self, reason: FinishReason) -> Result<Vec<Event>, Error> {
        self.finish(reason)
            .map(|events| events.into_iter().map(|event| event.event).collect())
    }
    /// What the grammar had to work around. Never part of the response.
    #[allow(dead_code)] // the shared helper module is compiled into every grammar's test binary
    fn warnings(&mut self) -> Vec<String> {
        self.take_warnings()
    }
}
impl<T: ResponseParser> SemanticParser for T {}
