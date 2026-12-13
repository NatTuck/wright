//! DeepSeek-V4.1's Engram context: the tokens before each position that Engram hashes, for every sequence of a
//! runner (the port of `EngramContext` in `tests/ds41_reference.py`).
//!
//! `seen` records the tokens of a sequence at their positions as they are committed, from its first token: tokens
//! at a position it already holds replace those at that position and after. It also records the last `n` tokens
//! of each WINDOW block that they complete, by window block id. A sequence that the Engine starts from cached
//! blocks (a prefix hit, at a block boundary) has no record of its own; `before` then takes its tokens from the
//! record of the block before its first position, which is in its WINDOW table.
//!
//! A sequence's record can end one position past the next step's first position: a plain decode step records its
//! sample at the position after its own (the input of the step that continues it on the device), and when the
//! Engine instead starts the row's next step afresh, that step's first position is the sample's, with the sample
//! as its host token. So a record keeps `n + 1` tokens, and `before` and `seen` go by position, not by the
//! record's end.
//!
//! The Engine does not change a shared block, and the new owner of a free block writes it again before the block
//! can be shared. Thus the record of a block that a plan names is the record of that block's tokens.
//!
//! A record holds only tokens the Engram can compress: `seen` replaces a token outside the vocabulary with the pad
//! token as it writes it. That is the record's own invariant, not a step a caller takes -- a record outlives the
//! step that wrote it (a block's tail is inherited by every later sequence that restores it, and `restore` only
//! rejects negative tokens), so a value left in it would be inherited for the life of the block.

use std::collections::HashMap;

use super::PAGE_TOKENS;

/// A sequence's newest recorded tokens: `tokens` at positions `end - tokens.len()` .. `end - 1`.
#[derive(Clone, Debug)]
struct Record {
    end: i64,
    tokens: Vec<i64>,
}

/// How the most recent `before` or `seen` was answered, for the Engram trace
/// (`RESIN_DS41_ENGRAM_LOG`; see `scripts/engram_trace.py`).
///
/// The three things a reader needs to tell a desynchronisation from a cold start: the position asked
/// for, the record's range *before* the call (`None` when the sequence had no record at all), and
/// whether `restore` served it. A `restore` for a sequence that HAD a record is the defect this trace
/// exists to catch -- it is legitimate only for a sequence the Engine starts from cached blocks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Answer {
    /// the position the call was made for
    pub pos0: i64,
    /// the tokens the call needed: `pos0 - min(n, pos0)`
    pub from: i64,
    /// the record's first position before the call, `None` if the sequence had no record
    pub start: Option<i64>,
    /// the record's end before the call
    pub end: Option<i64>,
    /// `restore` answered a `before` (or was attempted, and failed)
    pub restored: bool,
    /// the record after the call: first position and end
    pub after: Option<(i64, i64)>,
}

impl Record {
    /// The position of `tokens[0]`.
    fn start(&self) -> i64 {
        self.end - self.tokens.len() as i64
    }
}

/// What a record may hold. `Context::new` requires one, so a caller states it instead of relying on a default --
/// `Unhashed` is a statement that nothing reads the record back, not an omission.
#[derive(Clone, Copy, Debug)]
pub enum Vocabulary {
    /// A model with no Engram layers: nothing hashes a record, so it holds the tokens it is given. Spelled out
    /// rather than left empty, so "records anything" is a decision a caller makes, not a default.
    Unhashed,
    /// The Engram's map: `tokens` entries, and the pad token -- a token the map does hold -- which is what a
    /// token outside them is recorded as.
    Engram { tokens: usize, pad_token: i64 },
}

impl Vocabulary {
    /// The vocabulary of an Engram map of `tokens` entries whose pad token is `pad_token`.
    ///
    /// # Panics
    /// If `pad_token` is not one of the map's tokens (debug builds). A record would then be written with a token
    /// outside the vocabulary, which is the one thing `seen` promises not to do.
    pub fn engram(tokens: usize, pad_token: i64) -> Self {
        debug_assert!(
            usize::try_from(pad_token).is_ok_and(|token| token < tokens),
            "the pad token {pad_token} is not one of the map's {tokens} tokens"
        );
        Self::Engram { tokens, pad_token }
    }

    /// Whether a record may hold `token`.
    pub fn holds(&self, token: i64) -> bool {
        match *self {
            Self::Unhashed => true,
            Self::Engram { tokens, .. } => usize::try_from(token).is_ok_and(|token| token < tokens),
        }
    }

    /// Whether a record may hold every one of `tokens`.
    fn holds_all(&self, tokens: &[i64]) -> bool {
        tokens.iter().all(|&token| self.holds(token))
    }

    /// `tokens` with every token the vocabulary does not hold replaced by the pad token. The warning names the
    /// sequence and the position: the step that produced the token, not a later sequence that restores its block.
    fn committed(&self, sequence: u64, pos0: i64, tokens: &[i64]) -> Vec<i64> {
        let mut fixed = tokens.to_vec();
        // `seen` calls this only after `holds_all` rejected a token, and `Unhashed` holds every token -- so this
        // arm is the total form of the function, not a path: it hands the tokens back as they came.
        let Self::Engram { tokens: held, pad_token } = *self else {
            return fixed;
        };
        for (at, token) in fixed.iter_mut().enumerate() {
            if !self.holds(*token) {
                log::warn!(
                    target: "resin::engram",
                    "engram: sequence {sequence} committed token {} at position {} with no such \
                     token in the vocabulary of {}; recorded as the pad token instead. This is the \
                     step that produced it.",
                    *token,
                    pos0 + at as i64,
                    held
                );
                *token = pad_token;
            }
        }
        fixed
    }
}

#[derive(Clone, Debug)]
pub struct Context {
    n: usize,
    /// what a record may hold: the Engram's map, or `Unhashed` for a model whose record nothing reads back
    vocabulary: Vocabulary,
    /// sequence id -> its last `n + 1` recorded tokens
    last: HashMap<u64, Record>,
    /// sequence id -> its WINDOW table of the latest plan: first logical block and the window block ids
    windows: HashMap<u64, (i64, Vec<i64>)>,
    /// window block id -> the last `n` tokens of the block (-1: not recorded), `n` a block
    tails: Vec<i64>,
    /// how the most recent `before`/`seen` was answered (the trace reads it; nothing else does)
    answer: Answer,
}

impl Context {
    /// A context of `n` tokens a position over `window_blocks` window blocks, recording only tokens
    /// `vocabulary` holds.
    pub fn new(n: usize, window_blocks: usize, vocabulary: Vocabulary) -> Result<Self, String> {
        if n < 1 {
            return Err("Engram hashes at least one token before a position".into());
        }
        Ok(Self {
            n,
            vocabulary,
            last: HashMap::new(),
            windows: HashMap::new(),
            tails: vec![-1; window_blocks * n],
            answer: Answer::default(),
        })
    }

    pub fn n(&self) -> usize {
        self.n
    }

    /// How the most recent `before`/`seen` was answered. Nothing in this crate reads it: it exists for
    /// the trace the executor writes under `RESIN_DS41_ENGRAM_LOG`, which is the only way to tell a
    /// desynchronised record from a cold start after a boot has died.
    pub fn answer(&self) -> Answer {
        self.answer
    }

    /// Whether the sequence has a record (it is not released).
    pub fn has(&self, sequence: u64) -> bool {
        self.last.contains_key(&sequence)
    }

    /// The tokens at positions `pos0 - n` .. `pos0 - 1` that Engram hashes (those that exist), for a row whose
    /// WINDOW table starts at logical block `first` with window block ids `ids`. They come from the sequence's
    /// record when it holds them, else from the record of the block before `pos0`.
    pub fn before(
        &mut self,
        sequence: u64,
        pos0: i64,
        first: i64,
        ids: &[i64],
    ) -> Result<Vec<i64>, String> {
        self.windows.insert(sequence, (first, ids.to_vec()));
        if pos0 == 0 {
            self.answer = Answer { pos0, ..Answer::default() };
            return Ok(Vec::new());
        }
        let from = pos0 - self.n.min(pos0 as usize) as i64;
        let held = self.last.get(&sequence).map(|record| (record.start(), record.end));
        let mut answer = Answer {
            pos0,
            from,
            start: held.map(|(start, _)| start),
            end: held.map(|(_, end)| end),
            restored: false,
            after: None,
        };
        if let Some(record) = self.last.get(&sequence)
            && record.start() <= from
            && pos0 <= record.end
        {
            let at = (from - record.start()) as usize;
            self.answer = Answer {
                after: Some((record.start(), record.end)),
                ..answer
            };
            return Ok(record.tokens[at..at + (pos0 - from) as usize].to_vec());
        }
        // the record does not hold these positions: restore, and keep the pre-call state either way, so a
        // failed restore is as legible in the trace as a successful one
        answer.restored = true;
        let restored = self.restore(sequence, pos0, first, ids);
        if let Some(record) = self.last.get(&sequence) {
            answer.after = Some((record.start(), record.end));
        }
        self.answer = answer;
        restored?;
        Ok(self.last[&sequence].tokens.clone())
    }

    fn restore(&mut self, sequence: u64, pos0: i64, first: i64, ids: &[i64]) -> Result<(), String> {
        let block = pos0 / PAGE_TOKENS - 1 - first;
        if pos0 % PAGE_TOKENS != 0 || block < 0 || block as usize >= ids.len() {
            return Err(format!(
                "sequence {sequence} starts at position {pos0}, which is not after a block in its WINDOW table"
            ));
        }
        let tail = self.tail(ids[block as usize])?;
        if tail.iter().any(|&token| token < 0) {
            return Err(format!(
                "sequence {sequence} starts at position {pos0} after a block with no recorded tokens"
            ));
        }
        let keep = self.n.min(pos0 as usize);
        let tokens = tail[self.n - keep..].to_vec();
        self.last.insert(sequence, Record { end: pos0, tokens });
        Ok(())
    }

    fn tail(&self, id: i64) -> Result<&[i64], String> {
        let at = usize::try_from(id)
            .ok()
            .filter(|&id| (id + 1) * self.n <= self.tails.len())
            .ok_or_else(|| format!("window block {id} is outside the context's blocks"))?;
        Ok(&self.tails[at * self.n..(at + 1) * self.n])
    }

    /// Record `tokens`, committed at positions `pos0` and after, in place of any tokens the record holds at
    /// `pos0` and after. Call after `before` for a row of this sequence whose WINDOW table covers those positions.
    pub fn seen(&mut self, sequence: u64, pos0: i64, tokens: &[i64]) -> Result<(), String> {
        // every token this writes is one the Engram can compress: a token outside the vocabulary is the pad
        // token, and the warning names the step that produced it
        let fixed;
        let tokens = if self.vocabulary.holds_all(tokens) {
            tokens
        } else {
            fixed = self.vocabulary.committed(sequence, pos0, tokens);
            &fixed[..]
        };
        // the recorded tokens before pos0, when the record reaches pos0
        let mut full = match self.last.get(&sequence) {
            Some(record) if pos0 > 0 && record.start() <= pos0 && pos0 <= record.end => {
                record.tokens[..(pos0 - record.start()) as usize].to_vec()
            }
            _ => Vec::new(),
        };
        let start = pos0 - full.len() as i64; // the position of full[0]
        full.extend_from_slice(tokens);
        let n = self.n as i64;
        let end = start + full.len() as i64;
        if let Some((first, ids)) = self.windows.get(&sequence) {
            let mut e = (pos0 + 1 + PAGE_TOKENS - 1).div_euclid(PAGE_TOKENS) * PAGE_TOKENS;
            while e <= end {
                let block = e / PAGE_TOKENS - 1 - first;
                if e - n >= start && block >= 0 && (block as usize) < ids.len() {
                    let id = ids[block as usize];
                    let at = usize::try_from(id)
                        .ok()
                        .filter(|&id| (id + 1) * self.n <= self.tails.len())
                        .ok_or_else(|| {
                            format!("window block {id} is outside the context's blocks")
                        })?;
                    let from = (e - n - start) as usize;
                    self.tails[at * self.n..(at + 1) * self.n]
                        .copy_from_slice(&full[from..from + self.n]);
                }
                e += PAGE_TOKENS;
            }
        }
        let keep = (self.n + 1).min(full.len());
        full.drain(..full.len() - keep);
        let recorded = end - keep as i64;
        self.answer = Answer {
            pos0,
            from: pos0 - self.n.min(pos0 as usize) as i64,
            start: None,
            end: None,
            restored: false,
            after: Some((recorded, end)),
        };
        self.last.insert(sequence, Record { end, tokens: full });
        Ok(())
    }

    /// Forget released sequences. The records of their blocks stay: cached blocks outlive their sequence.
    pub fn release(&mut self, sequences: &[u64]) {
        for sequence in sequences {
            self.last.remove(sequence);
            self.windows.remove(sequence);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::capture_warnings;
    use super::*;

    #[test]
    fn a_prefix_hit_restores_the_block_s_tail() {
        let mut context = Context::new(3, 4, Vocabulary::Unhashed).unwrap();
        // sequence 1 fills blocks 2 and 0 (logical 0 and 1)
        assert_eq!(context.before(1, 0, 0, &[2, 0]).unwrap(), Vec::<i64>::new());
        let tokens: Vec<i64> = (0..200).collect();
        context.seen(1, 0, &tokens).unwrap();
        assert_eq!(
            context.before(1, 200, 0, &[2, 0]).unwrap(),
            vec![197, 198, 199]
        );
        // sequence 2 starts at 128 from block 2's record
        assert_eq!(
            context.before(2, 128, 0, &[2, 3]).unwrap(),
            vec![125, 126, 127]
        );
        // a block without a record, or a start inside a block, is an error
        assert!(context.before(3, 128, 0, &[3]).is_err());
        assert!(context.before(4, 100, 0, &[2]).is_err());
        context.release(&[1]);
        assert!(!context.has(1) && context.has(2));
    }

    #[test]
    fn a_record_that_holds_pos0_is_read_and_replaced_by_position() {
        let mut context = Context::new(3, 4, Vocabulary::Unhashed).unwrap();
        let ids = [2, 0];
        context.before(1, 0, 0, &ids).unwrap();
        let tokens: Vec<i64> = (0..100).collect();
        context.seen(1, 0, &tokens).unwrap();
        // a plain decode step at 100 with its host token, then its sample recorded at 101
        assert_eq!(context.before(1, 100, 0, &ids).unwrap(), vec![97, 98, 99]);
        context.seen(1, 100, &[100]).unwrap();
        context.seen(1, 101, &[101]).unwrap();
        // the next step starts afresh at 101 with the sample as its host token: the record ends at 102
        assert_eq!(context.before(1, 101, 0, &ids).unwrap(), vec![98, 99, 100]);
        context.seen(1, 101, &[101]).unwrap();
        assert_eq!(context.before(1, 102, 0, &ids).unwrap(), vec![99, 100, 101]);
        // tokens at a recorded position replace those at it and after
        context.seen(1, 101, &[7]).unwrap();
        assert_eq!(context.before(1, 102, 0, &ids).unwrap(), vec![99, 100, 7]);
        context.seen(1, 100, &[5, 6, 8]).unwrap();
        assert_eq!(context.before(1, 102, 0, &ids).unwrap(), vec![99, 5, 6]);
        assert_eq!(context.before(1, 103, 0, &ids).unwrap(), vec![5, 6, 8]);
        // a speculative step from an anchor whose position the record already holds commits [anchor, drafts]
        context.seen(1, 103, &[103]).unwrap();
        assert_eq!(context.before(1, 103, 0, &ids).unwrap(), vec![5, 6, 8]);
        context.seen(1, 103, &[103, 104, 105]).unwrap();
        assert_eq!(
            context.before(1, 106, 0, &ids).unwrap(),
            vec![103, 104, 105]
        );
    }

    #[test]
    fn a_fresh_step_at_the_record_s_last_position_keeps_block_tails() {
        // the next step starts afresh at the last position of block 0 (127) and at the one before it (126)
        for fresh in [126, 127] {
            let mut context = Context::new(3, 4, Vocabulary::Unhashed).unwrap();
            let ids = [2, 0];
            context.before(1, 0, 0, &ids).unwrap();
            let tokens: Vec<i64> = (0..fresh - 1).collect();
            context.seen(1, 0, &tokens).unwrap();
            // a plain decode step at fresh - 1; its sample is recorded at fresh
            context.before(1, fresh - 1, 0, &ids).unwrap();
            context.seen(1, fresh - 1, &[fresh - 1]).unwrap();
            context.seen(1, fresh, &[fresh]).unwrap();
            for p in fresh..130 {
                // a fresh step at p, then its sample at p + 1
                let want: Vec<i64> = (p - 3..p).collect();
                assert_eq!(context.before(1, p, 0, &ids).unwrap(), want);
                context.seen(1, p, &[p]).unwrap();
                context.seen(1, p + 1, &[p + 1]).unwrap();
            }
            // sequence 2 starts at 128 from block 2's record
            assert_eq!(
                context.before(2, 128, 0, &[2, 3]).unwrap(),
                vec![125, 126, 127]
            );
        }
    }

    /// The trace's data source: `answer` reports the record's range *before* each call, whether `restore`
    /// served it, and the range after. `scripts/engram_trace.py` flags a `restore` whose `rec_start` is
    /// present as the desynchronisation, so that distinction has to be the one this reports -- and the case
    /// that matters is the one that does NOT fail: a sequence whose record has fallen behind, asked for a
    /// page-aligned position whose block tail some other sequence wrote. `restore` answers it with tokens
    /// that have nothing to do with the sequence's own, silently.
    #[test]
    fn the_answer_reports_the_record_it_was_answered_from() {
        let mut context = Context::new(3, 4, Vocabulary::Unhashed).unwrap();
        let ids = [2, 0, 1];
        // sequence 1 fills positions 0..299, so the tails of blocks 0 and 1 (window ids 2 and 0) exist
        assert_eq!(context.before(1, 0, 0, &ids).unwrap(), Vec::<i64>::new());
        assert_eq!(context.answer().start, None, "no record yet");
        let tokens: Vec<i64> = (0..300).collect();
        context.seen(1, 0, &tokens).unwrap();
        assert_eq!(context.answer().after, Some((296, 300)), "seen keeps n + 1 tokens");
        // a position the record holds: answered from the record, and the answer says which range it used
        assert_eq!(context.before(1, 300, 0, &ids).unwrap(), vec![297, 298, 299]);
        let answer = context.answer();
        assert_eq!((answer.from, answer.start, answer.end), (297, Some(296), Some(300)));
        assert!(!answer.restored, "the record held it");
        // sequence 2 starts from cached blocks: COLD (no record), so its restore is the legitimate kind
        assert_eq!(context.before(2, 128, 0, &ids).unwrap(), vec![125, 126, 127]);
        let answer = context.answer();
        assert!(answer.restored && answer.start.is_none(), "cold start");
        context.seen(2, 128, &[200, 201, 202]).unwrap();
        assert_eq!(context.answer().after, Some((127, 131)));
        // ... and then its record falls behind (this is what a desynchronised position looks like), and it is
        // asked for a PAGE-ALIGNED position whose block tail sequence 1 wrote: `restore` answers, silently,
        // with sequence 1's tokens. THIS is the line the reader reports as a LATE restore.
        assert_eq!(context.before(2, 256, 0, &ids).unwrap(), vec![253, 254, 255]);
        let answer = context.answer();
        assert!(answer.restored, "restore served it");
        assert_eq!(answer.start, Some(127), "and it had a record: a LATE restore");
        assert_eq!(answer.after, Some((253, 256)), "restore recreated the record at pos0");
        // a sequence with no record, at an aligned position whose block nobody recorded: cold, and it fails
        assert!(context.before(9, 512, 0, &[3]).is_err(), "no block 3 tail");
        let answer = context.answer();
        assert!(answer.restored && answer.start.is_none(), "cold, and it failed");
    }

    /// A record holds only tokens the Engram can compress, and `seen` is where that is enforced: a token outside
    /// the vocabulary is recorded as the pad token, at the step that committed it (the warning names that step,
    /// not a later sequence that restores the block). The pad TOKEN is a token the model could have emitted; the
    /// pad id is the compressed id the hash multiplies in, and a record holding one would be a record `before`
    /// hands to `hash_token` as a token.
    #[test]
    fn a_committed_token_outside_the_vocabulary_is_recorded_as_the_pad_token() {
        let mut context = Context::new(3, 4, Vocabulary::engram(4096, 7)).unwrap();
        let ids = [2, 0];
        assert_eq!(context.before(1, 0, 0, &ids).unwrap(), Vec::<i64>::new());
        // a token the model could not have emitted, committed at position 1
        let bad = i64::from(i32::MAX);
        let (result, warnings) = capture_warnings(|| context.seen(1, 0, &[5, bad, 6]));
        result.expect("a bad token must not fail the step");
        assert_eq!(context.before(1, 3, 0, &ids).unwrap(), vec![5, 7, 6]);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("sequence 1"), "{}", warnings[0]);
        assert!(warnings[0].contains("position 1"), "{}", warnings[0]);
        // a commit of tokens the vocabulary holds is recorded as it is, and warns about nothing
        let (result, warnings) = capture_warnings(|| context.seen(1, 3, &[8, 9]));
        result.expect("the commit");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(context.before(1, 5, 0, &ids).unwrap(), vec![6, 8, 9]);
    }

    /// The reason the substitution is the record's own: a block's tail outlives the step that wrote it, and every
    /// later sequence that restores the block inherits it. A bad token recorded at position 126 must be the pad
    /// token in the tail that a sequence starting at 128 reads back.
    #[test]
    fn a_block_tail_inherits_the_pad_token_not_the_bad_one() {
        let mut context = Context::new(3, 4, Vocabulary::engram(4096, 7)).unwrap();
        assert_eq!(context.before(1, 0, 0, &[2, 0]).unwrap(), Vec::<i64>::new());
        let mut tokens: Vec<i64> = (0..200).collect();
        tokens[126] = i64::from(i32::MAX);
        context.seen(1, 0, &tokens).unwrap();
        // sequence 2 starts at 128 from block 2's record: the tail of the block sequence 1 filled
        assert_eq!(
            context.before(2, 128, 0, &[2, 3]).unwrap(),
            vec![125, 7, 127]
        );
    }
}
