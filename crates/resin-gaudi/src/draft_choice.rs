//! Whether a decode step verifies drafts, from each row's recent acceptance and measured step times: the port of
//! `resin_models_gaudi/draft_choice.py` (`DraftChoice`, `RowAcceptance`, `StepTimes`), decision for decision.
//!
//! A step verifies drafts when its expected tokens per ms beat a plain step's: each row is expected to commit one
//! token and its average accepted drafts, over the verify step's time, against one token a row over the plain
//! step's time. A row with no verified step yet counts at the average of all rows, and its FIRST record is weighted
//! fully (`BETA.max(1.0 / n)`, as `StepTimes` weights its first steps), so one verify step sets its expectation to
//! what it observed instead of moving a fifth of the way from the prior. Once a bucket decodes plainly, its rows'
//! averages do not change, so after a run of plain steps a few steps verify drafts again (a probe). A probe costs
//! the tokens that plain steps would commit in its time, less the tokens it commits: its first step verifies zeros
//! (a plain step made no drafts), and the others accept the rows' averages. The run before a probe is long enough
//! that probes cost at most PROBE_SHARE of the run's tokens; a bucket whose rows have NO acceptance record yet
//! probes after PROBE_FIRST plain steps instead, so a fresh bucket measures early rather than waiting an interval
//! priced against an acceptance nobody has measured. So a bucket whose rows are near the break-even point probes
//! often (a probe costs little there, and the text can change to text that the drafter predicts well), and a bucket
//! far below it probes seldom. The probes do not back off. A bucket probes only where drafts could pay: where a
//! verify step that accepts every draft beats a plain step. `MARGIN` is 1.0: a bucket that verifies drafts keeps
//! them exactly at the expected-tokens/ms break-even, now that the fitted ratio matches the measured one.
//!
//! TENSOR-PARALLEL RANKS MUST DECIDE THE SAME, AND THE DECISION MUST NOT READ A MEASUREMENT. The ranks issue a
//! step's collectives from the same program only if they agree about whether the step drafts; a rank that
//! verifies while another decodes plainly issues a different number of collectives and the group deadlocks. Every
//! rank therefore decides from inputs that are identical on every rank: the fitted `StepCosts`, the step's rows,
//! the mode, and each row's acceptance. Nothing else. `StepTimes` still measures steps and `measured` still fills
//! it -- it is reported (`draft_step_times`) and it is how a run's drafting is explained -- but NO MEASUREMENT
//! REACHES `rates` OR `probe_after`, and there is no `ms` for one to reach them through.
//!
//! This was a real defect, not a precaution. Each rank used to decide with its own measured step times, and a
//! four-card boot wedged with the ranks' last collective ordinals at 33,329 / 33,403 / 33,403 / 33,403 -- a gap of
//! 74, exactly one plain decode step's collectives minus one draft run's. A trace then caught the decision itself
//! splitting: at step 2294 one rank returned true and the other three false. The ranks' acceptance, rows and fit
//! were never in doubt; the times were, because each rank measured its own. A rank-local input to a rank-global
//! decision is the whole bug.

use std::collections::{BTreeMap, HashMap, VecDeque};

/// "plain" or "verify"
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Plain,
    Verify,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Plain => "plain",
            Kind::Verify => "verify",
        }
    }

    pub fn of(name: &str) -> Option<Self> {
        match name {
            "plain" => Some(Kind::Plain),
            "verify" => Some(Kind::Verify),
            _ => None,
        }
    }
}

/// Each row's drafts accepted a verify step (`RowAcceptance`): an average that starts at the average of all rows
/// and weights the latest step by BETA; a sequence's FIRST record is weighted fully (`BETA.max(1.0 / n)` where n is
/// the number of records for that sequence, as `StepTimes` weights its first steps), so one verify step sets the
/// row's expectation to what it observed instead of moving 20 % from the prior. The average of all rows weights
/// each row's step by PRIOR_BETA.
#[derive(Clone, Debug)]
pub struct RowAcceptance {
    pub prior: f64,
    /// each row's `(records, average)`
    rows: HashMap<u64, (u64, f64)>,
    /// the rows in insertion order (a record moves its row to the end), for the LIMIT
    order: VecDeque<u64>,
}

impl RowAcceptance {
    pub const BETA: f64 = 0.2;
    pub const PRIOR_BETA: f64 = 0.02;
    pub const LIMIT: usize = 4096;

    pub fn new(prior: f64) -> Self {
        Self {
            prior,
            rows: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn expected(&self, sequence: u64) -> f64 {
        self.rows
            .get(&sequence)
            .map(|&(_, value)| value)
            .unwrap_or(self.prior)
    }

    /// Whether this sequence has any acceptance record yet.
    pub fn known(&self, sequence: u64) -> bool {
        self.rows.contains_key(&sequence)
    }

    pub fn record(&mut self, sequence: u64, accepted: i64) {
        let (count, old) = match self.rows.remove(&sequence) {
            Some(old) => {
                self.order.retain(|&s| s != sequence);
                old
            }
            None => (0, self.prior),
        };
        let count = count + 1;
        let accepted = accepted as f64;
        let beta = Self::BETA.max(1.0 / count as f64);
        self.rows
            .insert(sequence, (count, old + beta * (accepted - old)));
        self.order.push_back(sequence);
        self.prior += Self::PRIOR_BETA * (accepted - self.prior);
        if self.rows.len() > Self::LIMIT
            && let Some(oldest) = self.order.pop_front()
        {
            self.rows.remove(&oldest);
        }
    }

    pub fn forget(&mut self, sequences: &[u64]) {
        for sequence in sequences {
            if self.rows.remove(sequence).is_some() {
                self.order.retain(|s| s != sequence);
            }
        }
    }
}

/// Measured decode step times (ms) by kind and bucket (`StepTimes`): averages that take the first steps equally
/// and then weight the latest by BETA; a step SPIKE times its average is not counted unless SPIKE_RUN come in a
/// row.
#[derive(Clone, Debug, Default)]
pub struct StepTimes {
    /// [steps, average ms, spikes in a row]
    stats: BTreeMap<(Kind, usize), (u64, f64, u64)>,
}

impl StepTimes {
    pub const BETA: f64 = 0.05;
    pub const SPIKE: f64 = 3.0;
    pub const SPIKE_RUN: u64 = 3;

    pub fn record(&mut self, kind: Kind, bucket: usize, ms: f64) {
        // not a positive time (NaN too)
        if ms.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return;
        }
        let stats = self.stats.entry((kind, bucket)).or_insert((0, 0.0, 0));
        if stats.0 > 0 && ms > Self::SPIKE * stats.1 {
            stats.2 += 1;
            if stats.2 < Self::SPIKE_RUN {
                return;
            }
        }
        stats.2 = 0;
        stats.0 += 1;
        stats.1 += Self::BETA.max(1.0 / stats.0 as f64) * (ms - stats.1);
    }

    pub fn table(&self) -> BTreeMap<(Kind, usize), f64> {
        self.stats.iter().map(|(k, s)| (*k, s.1)).collect()
    }

    /// `table`'s rows with the samples behind each: `(kind, bucket) -> (ms, samples)`.
    ///
    /// `ms` is the average `record` keeps, NOT a median -- the first steps of a bucket equally, then each
    /// later step weighted by `BETA` -- and a spike run shorter than `SPIKE_RUN` is not in it at all. So a
    /// bucket's number describes the recent steps that counted, and the count says how many there were:
    /// an average of 2 and an average of 2,000 are not the same measurement, and a caller that quotes one
    /// as the other is quoting something this does not say. `table` is this without the counts, which is
    /// all the policy itself needs.
    pub fn measured_steps(&self) -> BTreeMap<(Kind, usize), (f64, u64)> {
        self.stats.iter().map(|(k, s)| (*k, (s.1, s.0))).collect()
    }
}

/// The fitted step times (ms) by rows a policy starts from (`step_costs`): plain steps `plain_0 + plain_row x
/// rows`, verify steps `scale x launches x (launch_0 + launch_row x min(rows, group))` in launches of `group` rows.
///
/// THIS FIT IS NOW THE ONLY COST THE DECISION READS, and what that changes is worth stating because a reader
/// arriving from the old code will look for the measurements. `rates` divides tokens by `verify(rows)` and rows by
/// `plain(rows)` and `speculate` compares the two, so the decision depends on this fit's RATIO and not on its
/// scale: `tokens * MARGIN / rows >= verify(rows) / plain(rows)`. `probe_after` takes the same ratio. The absolute
/// milliseconds therefore cancel out of every decision, and a fit in the wrong UNIT is only a wrong-ratio problem
/// -- which is the honest size of the unit worry that `draft_step_costs` in the DSv4.1 executor spends a page on.
/// Keep that page's numbers in mind when judging the ratio; do not go looking for a scale that decides anything,
/// because nothing does.
///
/// The unit the fit was fitted in is still recorded here so the ratio can be checked against a measurement:
/// bench STEP times, not the measured SPAN that `measured` records.
#[derive(Clone, Copy, Debug)]
pub struct StepCosts {
    pub plain_0: f64,
    pub plain_row: f64,
    pub launch_0: f64,
    pub launch_row: f64,
    pub scale: f64,
    pub group: usize,
}

impl StepCosts {
    pub fn plain(&self, rows: usize) -> f64 {
        self.plain_0 + self.plain_row * rows as f64
    }

    pub fn verify(&self, rows: usize) -> f64 {
        let launches = rows.div_ceil(self.group);
        self.scale
            * launches as f64
            * (self.launch_0 + self.launch_row * rows.min(self.group) as f64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    Always,
    Never,
}

impl Mode {
    pub fn of(name: &str) -> Result<Self, String> {
        match name {
            "auto" => Ok(Mode::Auto),
            "always" => Ok(Mode::Always),
            "never" => Ok(Mode::Never),
            _ => Err(format!("draft policy {name:?}: one of auto, always, never")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Always => "always",
            Mode::Never => "never",
        }
    }
}

/// The acceptance records waiting for the next decision: `(sequences, accepted drafts, which rows verified drafts
/// of their own)`. `settle` queues; `DraftChoice::apply` drains. Nothing else may apply them, which is what makes
/// the six settle call sites equivalent -- whichever one ran, the records land at the decision.
pub type Pending = Vec<(Vec<u64>, Vec<i64>, Option<Vec<bool>>)>;

/// The acceptance a decision may use, as of the drain that produced it: the decision's rows, already summed.
///
/// NO PUBLIC CONSTRUCTOR, NO `Clone`, PRIVATE FIELDS. `DraftChoice::apply` is the only way to obtain one, and it
/// applies every queued acceptance record first -- so "an acceptance that is missing a finished step" is not
/// REPRESENTABLE, which is a stronger statement than "the caller is asked not to read the field". An earlier
/// version took `&RowAcceptance`, and that was weaker than it looked: the accessor is public and the type is
/// `Clone`, so a caller could clone it before draining and hand over a stale one. This cannot.
///
/// It is also O(rows) rather than a deep clone of the whole table on every step.
#[derive(Debug)]
pub struct Settled {
    /// the sum over the rows of `1 + min(expected accepted drafts, k)`: a verify step's tokens
    tokens: f64,
    /// the mean over the rows of `min(expected, k)`: what a probe's cost is priced at
    accepted: f64,
    /// the decision's rows, i.e. its bucket
    rows: usize,
    /// how many of the decision's rows have an acceptance record yet
    known: usize,
}

/// Whether each decode step verifies drafts (`DraftChoice`). `speculate` must run once a decode step, on every
/// deciding rank in the same order, after the last step's `verified`. It reads no measurement, so the ranks agree.
#[derive(Clone, Debug)]
pub struct DraftChoice {
    pub k: usize,
    pub costs: StepCosts,
    pub max_rows: usize,
    pub mode: Mode,
    buckets: Vec<usize>,
    /// PRIVATE, and `verified` -- the only mutator -- is private too. The decision does not read this field at
    /// all: it reads a `Settled`, which only `apply` can build, and `apply` drains the queue of finished steps
    /// first. So the acceptance a rank decides with is "every finished step" and a rank cannot decide on a
    /// half-applied one. This changes when a verify step settles -- at a point in the call the HOST chooses, not
    /// the plan -- which is why the read point had to stop being a field read.
    acceptance: RowAcceptance,
    /// the steps this rank measured (`draft_step_times`), for REPORTING ONLY: `rates` and `probe_after` do not
    /// read it, and a change here cannot move a decision (see the module doc for why that is not an oversight)
    pub times: StepTimes,
    steps: u64,
    drafting: HashMap<usize, bool>,
    /// plain decisions in a row, by bucket
    plain_run: HashMap<usize, u64>,
    /// verify steps left in a probe
    probe: u64,
    /// how many times `verified` has recorded this rank's acceptance: the draft trace's `records` column, which
    /// is how a one-step phase difference in WHEN a verify step's acceptance lands is told from a difference in
    /// what it says. Two ranks that hold the same number of records and still disagree have different data; two
    /// ranks one record apart have the same data read at different points, which is a different bug.
    recorded: u64,
}

impl DraftChoice {
    pub const MARGIN: f64 = 1.0;
    /// the most plain steps in a bucket before a probe
    pub const PROBE_MAX: u64 = 512;
    /// verify steps of a probe; the first verifies zeros (a plain step made no drafts)
    pub const PROBE_STEPS: u64 = 2;
    /// the most of a plain run's tokens that its probe costs. The probes do not back off: text changes, and a
    /// back-off would keep rows near the break-even point on plain steps after their text changes to text that
    /// the drafter predicts well.
    pub const PROBE_SHARE: f64 = 0.05;
    /// the plain steps before a probe when the decision's rows have no acceptance record yet: a fresh bucket
    /// measures early rather than waiting `probe_after`, which prices a probe against an acceptance nobody has
    /// measured
    pub const PROBE_FIRST: u64 = 8;

    pub fn new(
        k: usize,
        costs: StepCosts,
        max_rows: usize,
        prior: f64,
        buckets: &[usize],
        mode: Mode,
    ) -> Self {
        let mut buckets = buckets.to_vec();
        buckets.sort_unstable();
        Self {
            k,
            costs,
            max_rows,
            mode,
            buckets,
            acceptance: RowAcceptance::new(prior),
            times: StepTimes::default(),
            steps: 0,
            drafting: HashMap::new(),
            plain_run: HashMap::new(),
            probe: 0,
            recorded: 0,
        }
    }

    pub fn bucket(&self, rows: usize) -> usize {
        self.buckets
            .iter()
            .copied()
            .find(|&b| b >= rows)
            .unwrap_or(*self.buckets.last().expect("buckets"))
    }

    /// Apply the queued acceptance records, then take the decision's snapshot for `sequences`.
    ///
    /// THE DRAIN IS THE MUTATION POINT AND THE SNAPSHOT IS THE READ POINT, and they are one call, so there is no
    /// ordering between them to keep right. `verified` is infallible (arithmetic and map updates), so `mem::take`
    /// cannot leave a half-applied queue: either every record is applied or none is.
    ///
    /// A settle that lands between two decisions waits in the queue for the next one, which is what makes the six
    /// settle call sites equivalent: whichever ran, the records are applied here. The one visible consequence is
    /// that a verification settled after the last decision is never drained, so `recorded()` ends one below the
    /// run's verify-step count. That is a reporting fact, not a lost record.
    pub fn apply(
        &mut self,
        pending: &mut Pending,
        sequences: &[u64],
    ) -> Settled {
        for (sequences, accepted, own) in std::mem::take(pending) {
            self.verified(&sequences, &accepted, own.as_deref());
        }
        let k = self.k as f64;
        let mut tokens = 0.0;
        let mut accepted = 0.0;
        let mut known = 0;
        for &s in sequences {
            let expected = self.acceptance.expected(s).min(k);
            tokens += 1.0 + expected;
            accepted += expected;
            known += usize::from(self.acceptance.known(s));
        }
        let rows = sequences.len();
        Settled {
            tokens,
            accepted: if rows == 0 { 0.0 } else { accepted / rows as f64 },
            rows,
            known,
        }
    }

    /// The expected tokens per ms of a verify step and of a plain step of these rows.
    ///
    /// THE COSTS ARE THE FIT, AND ONLY THE FIT. There is no measured-time branch here and must not be one: a
    /// measurement is this rank's own, and a rank that decided from it would decide differently from its peers.
    /// `tokens * MARGIN / rows >= verify(rows) / plain(rows)` is what `speculate` ends up testing, so only the
    /// fit's ratio reaches the decision.
    pub fn rates(&self, settled: &Settled) -> (f64, f64) {
        let rows = settled.rows;
        (
            settled.tokens / self.costs.verify(rows),
            rows as f64 / self.costs.plain(rows),
        )
    }

    pub fn speculate(&mut self, settled: &Settled) -> bool {
        let rows = settled.rows;
        if self.k == 0 || self.mode != Mode::Auto {
            return self.k > 0 && self.mode == Mode::Always && 0 < rows && rows <= self.max_rows;
        }
        self.steps += 1;
        if rows == 0 || rows > self.max_rows {
            return false;
        }
        if self.probe > 0 {
            self.probe -= 1;
            return true;
        }
        let b = self.bucket(rows);
        let (spec, plain) = self.rates(settled);
        let drafting = self.drafting.get(&b).copied().unwrap_or(true);
        let decide = if drafting {
            spec * Self::MARGIN >= plain
        } else {
            spec > plain
        };
        self.drafting.insert(b, decide);
        if decide {
            self.plain_run.insert(b, 0);
            return true;
        }
        let run = self.plain_run.get(&b).copied().unwrap_or(0) + 1;
        // A fresh bucket (no acceptance record on any of its rows) probes after PROBE_FIRST plain steps instead
        // of waiting `probe_after`, which prices a probe against an acceptance nobody has measured. `probe_after`
        // stays the guard on whether drafts could pay at all: an infinite interval is no probe, fresh or not.
        let after = self.probe_after(settled);
        let interval = if settled.known == 0 && after.is_finite() {
            (Self::PROBE_FIRST as f64).min(after)
        } else {
            after
        };
        if run as f64 >= interval {
            self.plain_run.insert(b, 0);
            self.probe = Self::PROBE_STEPS - 1;
            return true;
        }
        self.plain_run.insert(b, run);
        false
    }

    /// The plain steps of these rows before a probe (infinity: drafts cannot pay, even when the rows accept every
    /// draft). A verify step takes `ratio` plain steps' time: a probe's first step costs ratio - 1 tokens a row (it
    /// verifies zeros), and each other step ratio - 1 - the rows' average accepted drafts, at least 0.
    ///
    /// `ratio` comes from the fit, like `rates`' -- the interval is a decision input (it decides WHICH STEP
    /// probes), so a rank-local measurement here would put the ranks' probes on different steps, and a probe is
    /// `PROBE_STEPS` verify steps: that many draft runs' worth of divergence instead of one.
    pub fn probe_after(&self, settled: &Settled) -> f64 {
        let rows = settled.rows;
        let ratio = self.costs.verify(rows) / self.costs.plain(rows);
        if (1 + self.k) as f64 <= ratio {
            return f64::INFINITY;
        }
        let accepted = settled.accepted;
        let cost = ratio - 1.0 + (Self::PROBE_STEPS - 1) as f64 * (ratio - 1.0 - accepted).max(0.0);
        (cost / Self::PROBE_SHARE)
            .ceil()
            .min(Self::PROBE_MAX as f64)
    }

    /// A decode step of `rows` rows took `ms` (on this rank).
    pub fn measured(&mut self, kind: Kind, rows: usize, ms: f64) {
        let b = self.bucket(rows);
        self.times.record(kind, b, ms);
    }

    /// The acceptance to decide with, as a READ. `speculate` takes a snapshot of this rather than reading the
    /// field, so a caller that has not settled the finished steps cannot quietly decide on stale state -- see the
    /// field's comment.
    pub fn acceptance(&self) -> &RowAcceptance {
        &self.acceptance
    }

    /// How many verify steps have recorded their acceptance on this rank (`verified`). The draft trace prints it
    /// beside the decision, because the decision reads the acceptance and the acceptance arrives at a point in the
    /// call that is not the same on every rank.
    pub fn recorded(&self) -> u64 {
        self.recorded
    }

    /// The verify steps left in a probe. A probe is `PROBE_STEPS` verify steps and the counter is the policy's
    /// only state that is not a function of (fit, rows, acceptance), so a diagnostic that reports decisions
    /// beside their inputs reports this too: a `probe` that differs between two ranks shows up as a run of
    /// verify steps on one of them one step later.
    pub fn probe_left(&self) -> u64 {
        self.probe
    }

    /// A finished verify step: each row's accepted drafts; `own`: the rows that verified drafts of their own (None:
    /// all).
    fn verified(&mut self, sequences: &[u64], accepted: &[i64], own: Option<&[bool]>) {
        self.recorded += 1;
        for (r, &sequence) in sequences.iter().enumerate() {
            if own.is_none_or(|own| own[r]) {
                self.acceptance.record(sequence, accepted[r]);
            }
        }
    }

    pub fn forget(&mut self, sequences: &[u64]) {
        self.acceptance.forget(sequences);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn costs() -> StepCosts {
        // step_costs(4, 3, False, 4): MTP of 3 drafts on 4 cards
        StepCosts {
            plain_0: 8.8,
            plain_row: 1.53,
            launch_0: 12.7,
            launch_row: 6.4,
            scale: 1.0,
            group: 4,
        }
    }

    /// One decision, through the same two calls the executor makes: apply the queue, then decide on the snapshot.
    /// A `Settled` cannot be built any other way -- no public constructor, no `Clone` -- so this is not a
    /// convenience, it is the only way to reach `speculate`.
    fn decide_step(c: &mut DraftChoice, rows: &[u64]) -> bool {
        let mut pending = Vec::new();
        let settled = c.apply(&mut pending, rows);
        c.speculate(&settled)
    }

    fn probe_of(c: &mut DraftChoice, rows: &[u64]) -> f64 {
        let mut pending = Vec::new();
        let settled = c.apply(&mut pending, rows);
        c.probe_after(&settled)
    }

    fn rates_of(c: &mut DraftChoice, rows: &[u64]) -> (f64, f64) {
        let mut pending = Vec::new();
        let settled = c.apply(&mut pending, rows);
        c.rates(&settled)
    }

    #[test]
    fn modes_decide_without_measurements() {
        let buckets = [1, 2, 4, 8, 16, 32, 64];
        let mut always = DraftChoice::new(3, costs(), 4, 1.2, &buckets, Mode::Always);
        assert!(decide_step(&mut always, &[1, 2]));
        assert!(!decide_step(&mut always, &[1, 2, 3, 4, 5]));
        let mut never = DraftChoice::new(3, costs(), 4, 1.2, &buckets, Mode::Never);
        assert!(!decide_step(&mut never, &[1]));
    }

    #[test]
    fn a_row_that_accepts_nothing_turns_drafts_off_and_probes_later() {
        let buckets = [1, 2, 4, 8, 16, 32, 64];
        let mut choice = DraftChoice::new(3, costs(), 4, 1.2, &buckets, Mode::Auto);
        // prior 1.2: 2.2 / 19.1 >= 1 / 10.33 (MARGIN is 1.0)
        assert!(decide_step(&mut choice, &[7]));
        for _ in 0..40 {
            choice.verified(&[7], &[0], None);
        }
        assert!(choice.acceptance().expected(7) < 0.01);
        // a verify step takes 19.1 / 10.33 plain steps' time: a probe costs 0.85 tokens for its first step and
        // 0.85 for its other step (PROBE_STEPS is 2, no drafts accepted), so 1.7 / PROBE_SHARE plain steps come
        // before it
        let interval = probe_of(&mut choice, &[7]);
        assert_eq!(interval, 34.0);
        let decisions: Vec<bool> = (0..300).map(|_| decide_step(&mut choice, &[7])).collect();
        assert!(!decisions[0]);
        // probes of PROBE_STEPS verify steps, each after the same run of plain steps (no back-off). The decision
        // that reaches the interval is the probe's first step, so interval - 1 plain steps come before it
        let steps = DraftChoice::PROBE_STEPS as usize;
        let starts: Vec<usize> = (0..decisions.len())
            .filter(|&i| decisions[i] && (i == 0 || !decisions[i - 1]))
            .collect();
        assert_eq!(starts[0], interval as usize - 1);
        assert!(starts.len() >= 3);
        for pair in starts.windows(2) {
            assert!(decisions[pair[0]..pair[0] + steps].iter().all(|&d| d));
            assert_eq!(pair[1] - pair[0] - steps, interval as usize - 1);
        }
    }

    #[test]
    fn probes_come_often_near_the_break_even_point() {
        let buckets = [1, 2, 4, 8, 16, 32, 64];
        let mut choice = DraftChoice::new(3, costs(), 4, 1.2, &buckets, Mode::Auto);
        let ratio = costs().verify(1) / costs().plain(1);
        for _ in 0..40 {
            choice.verified(&[7], &[0], None);
            choice.verified(&[8], &[1], None);
        }
        let far = probe_of(&mut choice, &[7]);
        let near = probe_of(&mut choice, &[8]);
        assert!(near < far);
        let accepted = choice.acceptance().expected(8);
        let cost = ratio - 1.0 + (DraftChoice::PROBE_STEPS - 1) as f64 * (ratio - 1.0 - accepted).max(0.0);
        assert_eq!(near, (cost / DraftChoice::PROBE_SHARE).ceil());
        // 16 rows: a verify step of 4 launches loses even with every draft accepted, so no probe
        let rows: Vec<u64> = (10..26).collect();
        assert_eq!(probe_of(&mut choice, &rows), f64::INFINITY);
    }

    #[test]
    fn step_times_skip_spikes_until_they_last() {
        let mut times = StepTimes::default();
        times.record(Kind::Plain, 1, 10.0);
        times.record(Kind::Plain, 1, 50.0);
        assert_eq!(times.table()[&(Kind::Plain, 1)], 10.0);
        times.record(Kind::Plain, 1, 50.0);
        times.record(Kind::Plain, 1, 50.0);
        assert!(times.table()[&(Kind::Plain, 1)] > 10.0);
    }

    #[test]
    fn measured_steps_carry_the_samples_behind_each_average() {
        let mut times = StepTimes::default();
        // nothing measured: no rows at all, and no zero-sample row either
        assert!(times.measured_steps().is_empty());
        for ms in [10.0, 10.0, 10.0, 10.0] {
            times.record(Kind::Plain, 1, ms);
        }
        // the first steps count equally (`BETA` is below 1/n), so four 10s average to 10
        assert_eq!(
            times.measured_steps()[&(Kind::Plain, 1)],
            (10.0, 4),
            "a bucket's average with the steps behind it"
        );
        // a second kind and bucket is its own row, keyed by the bucket it was recorded at
        times.record(Kind::Verify, 4, 24.0);
        let rows = times.measured_steps();
        assert_eq!(rows.len(), 2, "one row a (kind, bucket): {rows:?}");
        assert_eq!(rows[&(Kind::Verify, 4)], (24.0, 1));
        // a skipped spike is not a sample: `table` and `measured_steps` agree on what counted
        times.record(Kind::Verify, 4, 100.0); // 4x the average: a spike, not counted
        assert_eq!(times.measured_steps()[&(Kind::Verify, 4)], (24.0, 1));
        assert_eq!(
            times.table()[&(Kind::Verify, 4)],
            times.measured_steps()[&(Kind::Verify, 4)].0,
            "the counts are the same measurement `table` reports"
        );
    }

    #[test]
    fn a_measurement_does_not_reach_the_rates() {
        // THE RANKS DECIDE FROM THE FIT, AND A MEASUREMENT IS THIS RANK'S OWN. This test used to assert the
        // opposite -- that a measured span replaced the fit 1:1 in `rates` -- and that substitution is what let a
        // four-card boot wedge: each rank decided with its own times, one rank drafted where three did not, and
        // the ranks issued different numbers of collectives. So the property is the negative one now: recording a
        // step time changes no rate, no interval and no decision. The times recorded here are the spans a 16k bs1
        // DSv4.1 run measured (plain 21.45 ms, verify 54.11 ms), i.e. the ones that used to decide.
        let buckets = [1, 2, 4, 8];
        let mut choice = DraftChoice::new(3, costs(), 8, 1.2, &buckets, Mode::Auto);
        let rates = rates_of(&mut choice, &[7]);
        let interval = probe_of(&mut choice, &[7]);
        assert_eq!(rates.1, 1.0 / costs().plain(1));
        assert!((rates.0 - (1.0 + 1.2) / costs().verify(1)).abs() < 1e-12);
        choice.measured(Kind::Plain, 1, 21.45);
        choice.measured(Kind::Verify, 1, 54.111);
        // recorded, and reported: the measurement is not lost, it is only not a decision input
        assert_eq!(choice.times.table()[&(Kind::Plain, 1)], 21.45);
        assert_eq!(choice.times.table()[&(Kind::Verify, 1)], 54.111);
        assert_eq!(rates_of(&mut choice, &[7]), rates, "a measurement moved a rate");
        assert_eq!(probe_of(&mut choice, &[7]), interval, "a measurement moved the probe interval");
        assert!(decide_step(&mut choice, &[7]), "a measurement moved a decision");
    }

    #[test]
    fn two_ranks_that_measure_differently_decide_alike() {
        // THE PROPERTY THE RANKS NEED, and the one whose absence wedged a boot. Four ranks see the same rows and
        // the same accepted drafts; they do not see the same step times. Given the same acceptance, the decision
        // sequence must be identical whatever each rank measured, or their collective counts differ.
        //
        // THIS IS A REAL GATE, not decoration: on the pre-fix code `a` measures a verify step 6x a plain one and
        // decides plain, while `b` measures the reverse and decides to draft, so the first assertion fails.
        let buckets = [1, 2, 4, 8, 16, 32, 64];
        let mut a = DraftChoice::new(3, costs(), 8, 1.2, &buckets, Mode::Auto);
        let mut b = DraftChoice::new(3, costs(), 8, 1.2, &buckets, Mode::Auto);
        let rows = [7u64, 8];
        let mut drafted = 0;
        for step in 0..400 {
            // the same acceptance on both ranks ...
            if step % 3 == 0 {
                a.verified(&rows, &[1, 0], None);
                b.verified(&rows, &[1, 0], None);
            }
            // ... and step times that disagree by 6x, in opposite directions
            a.measured(Kind::Verify, 2, 60.0);
            a.measured(Kind::Plain, 2, 10.0);
            b.measured(Kind::Verify, 2, 10.0);
            b.measured(Kind::Plain, 2, 60.0);
            assert_eq!(probe_of(&mut a, &rows), probe_of(&mut b, &rows), "step {step}");
            let (da, db) = (decide_step(&mut a, &rows), decide_step(&mut b, &rows));
            assert_eq!(da, db, "the ranks disagreed at step {step}");
            drafted += u32::from(da);
        }
        // and the sequence is not a constant false: a test that only pins "both say no" would pass on a policy
        // that never drafts, which is not the property
        assert!(drafted > 0, "neither rank ever drafted");
    }

    #[test]
    fn a_bucket_that_accepts_nothing_stops_drafting_and_probes_after_probe_after() {
        // a 1-row bucket of a 4-card model, 3 drafts a row (the DSv4.1 production shape)
        let buckets = [1, 2, 4, 8];
        let mut choice = DraftChoice::new(3, costs(), 8, 1.2, &buckets, Mode::Auto);
        let rows = [7u64];
        // The bucket drafts on the fit. The one verify step it runs accepts nothing, and a row's first record is
        // weighted fully, so its expectation becomes 0 and its verify rate falls below a plain step's: the policy
        // stops drafting there. THE MEASUREMENTS ARE NOT THE CAUSE and must not be -- they are recorded here and
        // change nothing (`a_measurement_does_not_reach_the_rates` pins that).
        let mut steps = 0;
        while decide_step(&mut choice, &rows) {
            choice.verified(&rows, &[0], None);
            choice.measured(Kind::Verify, 1, 30.0);
            choice.measured(Kind::Plain, 1, 10.0);
            steps += 1;
            assert!(steps < 32, "drafting never stopped: {steps} steps");
        }
        assert_eq!(
            steps, 1,
            "one verify step accepting nothing sets the row's expectation to 0 and turns drafting off: {steps}"
        );
        // then it stays plain for exactly `probe_after` steps, and the probe is PROBE_STEPS verify steps
        let after = probe_of(&mut choice, &rows);
        assert!(
            after.is_finite() && after > 0.0,
            "a finite ratio still probes: {after}"
        );
        // the step that turned the bucket plain is the run's first plain step, so the probe lands on the
        // `probe_after`-th plain step
        let plain: u64 = (1u64..).find(|_| decide_step(&mut choice, &rows)).expect("a probe");
        assert_eq!(
            plain as f64 + 1.0,
            after,
            "the probe came on plain step {}, not {after}",
            plain + 1
        );
        for _ in 1..DraftChoice::PROBE_STEPS {
            assert!(
                decide_step(&mut choice, &rows),
                "a probe is {} verify steps",
                DraftChoice::PROBE_STEPS
            );
        }
    }

    #[test]
    fn a_fresh_bucket_probes_after_probe_first_and_a_hopeless_one_never_probes() {
        let buckets = [1, 2, 4, 8];
        let rows = [7u64];
        // prior 0: a fresh row does not draft on faith (1 token a row against a ratio of 1.85)
        let mut choice = DraftChoice::new(3, costs(), 8, 0.0, &buckets, Mode::Auto);
        let mut pending = Vec::new();
        let settled = choice.apply(&mut pending, &rows);
        assert_eq!(settled.known, 0);
        let decisions: Vec<bool> = (0..40).map(|_| decide_step(&mut choice, &rows)).collect();
        assert!(!decisions[0], "a row with no evidence must not draft");
        // no acceptance record: the plain run before the probe is PROBE_FIRST, not probe_after's
        let settled = choice.apply(&mut pending, &rows);
        assert!(choice.probe_after(&settled) > DraftChoice::PROBE_FIRST as f64);
        let starts: Vec<usize> = (0..decisions.len())
            .filter(|&i| decisions[i] && (i == 0 || !decisions[i - 1]))
            .collect();
        assert_eq!(starts[0], DraftChoice::PROBE_FIRST as usize - 1);
        let steps = DraftChoice::PROBE_STEPS as usize;
        assert!(decisions[starts[0]..starts[0] + steps].iter().all(|&d| d));
        // the probe's first real verify step is the row's first acceptance record, and `known` counts it
        choice.verified(&rows, &[1], None);
        let settled = choice.apply(&mut pending, &rows);
        assert_eq!(settled.known, 1);
        assert_eq!(choice.acceptance().expected(7), 1.0);
        // a bucket where a verify step loses even with every draft accepted never probes, record or not
        let mut hopeless = DraftChoice::new(3, costs(), 8, 0.0, &buckets, Mode::Auto);
        let rows: Vec<u64> = (10..26).collect();
        assert!(!(0..200).any(|_| decide_step(&mut hopeless, &rows)));
    }

    #[test]
    fn no_step_ever_waits_to_share_a_table() {
        // The ranks used to align by sharing the first rank's times at SYNC_FIRST and then every SYNC_STEPS
        // steps, and this test used to pin `sync_due`, `set_shared` and `decide_alone` doing it. There is no table
        // to share now: the decision reads the fit, so the ranks are aligned by construction. What is left to pin
        // is that nothing reintroduces a per-step measurement on the decision path -- the policy has no method
        // that returns a step time at all, and 300 steps of wildly implausible measurements move no decision.
        let buckets = [1, 2, 4, 8, 16, 32, 64];
        let mut quiet = DraftChoice::new(3, costs(), 4, 1.2, &buckets, Mode::Auto);
        let mut loud = DraftChoice::new(3, costs(), 4, 1.2, &buckets, Mode::Auto);
        for _ in 0..200 {
            loud.measured(Kind::Verify, 1, 60.0); // three times the fit
            loud.measured(Kind::Plain, 1, 10.0);
        }
        for _ in 0..300 {
            assert_eq!(decide_step(&mut loud, &[7]), decide_step(&mut quiet, &[7]));
        }
    }
}
