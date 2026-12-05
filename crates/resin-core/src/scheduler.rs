use std::num::NonZeroUsize;

/// The phase a step runs. A serving transport carries it between ranks, so it is archivable.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, rkyv::Archive, rkyv::Deserialize, rkyv::Serialize,
)]
pub enum Phase {
    Prefill,
    Decode,
}

/// Native metadata required to order and co-batch a ready item.
///
/// Turn ordinals never cross the Python boundary. A `u128` gives the scheduler
/// a practically inexhaustible monotonically increasing age domain: even one
/// billion new turns per second would take vastly longer than the lifetime of
/// any process to exhaust it.
pub trait Schedulable {
    fn priority(&self) -> i32;
    fn batch_key(&self) -> Option<u64>;
    fn phase(&self) -> Phase;
    fn is_running(&self) -> bool;
    fn set_running(&mut self, running: bool);
    /// A paused request keeps its KV and its place in the queue, but it is not scheduled
    /// and does not hold one of the `max_running_requests` slots. The frontend pauses a
    /// stream whose client has stopped reading, and resumes it once the client drains, so
    /// that a slow client costs memory rather than a destroyed request or a stalled batch.
    fn is_paused(&self) -> bool;
    fn set_paused(&mut self, paused: bool);
    fn turn_ordinal(&self) -> u128;
    fn set_turn_ordinal(&mut self, turn: u128);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SelectedIdentity {
    index: usize,
    turn: u128,
}

/// The immutable identity of a ready-cohort selection.
///
/// Planning inspects selected requests before the engine pins and removes
/// them. The epoch and identities make the later removal fail loudly if an
/// accidental queue mutation or reordering is inserted between those steps.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Selection {
    epoch: u64,
    selected: Vec<SelectedIdentity>,
    /// `Some` for a running cohort of one phase that a time-share policy chose.
    phase: Option<Phase>,
}

impl Selection {
    /// Retain the oldest prefix of a previously selected homogeneous cohort.
    ///
    /// Token-budget planning happens after the engine has inspected the ready
    /// requests. It may admit fewer rows than the sequence limit, but it must
    /// never skip an older matching row to backfill a later one.
    pub fn truncate(&mut self, len: usize) {
        self.selected.truncate(len);
    }
}

/// Prefill-first homogeneous scheduling with sticky request admission.
///
/// Admitted prefill continues before decode, and waiting prefill may use a
/// vacant running slot. Priority and age order compatible requests within the
/// chosen phase. Survivors remain admitted until completion or retraction.
#[derive(Debug)]
pub struct Scheduler<T> {
    ready: Vec<T>,
    max_running_requests: NonZeroUsize,
    next_turn: u128,
    epoch: u64,
}

impl<T: Schedulable> Scheduler<T> {
    pub fn new(max_running_requests: NonZeroUsize) -> Self {
        Self {
            ready: Vec::new(),
            max_running_requests,
            next_turn: 1,
            epoch: 0,
        }
    }

    pub fn max_running_requests(&self) -> usize {
        self.max_running_requests.get()
    }

    pub fn len(&self) -> usize {
        self.ready.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ready.is_empty()
    }

    pub fn enqueue(&mut self, mut item: T) {
        let turn = self.take_fresh_turn();
        item.set_turn_ordinal(turn);
        self.ready.push(item);
        self.bump_epoch();
    }

    pub fn selected(&self) -> (Vec<&T>, Selection) {
        let selected = self.selected_identities();
        self.selection(selected, None)
    }

    /// Select already-admitted work without considering waiting requests.
    pub fn selected_running(&self) -> (Vec<&T>, Selection) {
        let selected = self.running_identities();
        self.selection(selected, None)
    }

    /// Select the admitted cohort of one phase, even when the default order
    /// would run the other phase first.
    pub fn selected_running_phase(&self, phase: Phase) -> (Vec<&T>, Selection) {
        let selected = self.running_phase_identities(phase);
        self.selection(selected, Some(phase))
    }

    fn selection(
        &self,
        selected: Vec<SelectedIdentity>,
        phase: Option<Phase>,
    ) -> (Vec<&T>, Selection) {
        let items = selected
            .iter()
            .map(|identity| &self.ready[identity.index])
            .collect();
        (
            items,
            Selection {
                epoch: self.epoch,
                selected,
                phase,
            },
        )
    }

    pub fn take_selected(&mut self, selection: Selection) -> Vec<T> {
        assert_eq!(
            selection.epoch, self.epoch,
            "ready queue changed after its dispatch cohort was selected"
        );
        let matches = |candidate: &[SelectedIdentity]| {
            selection.selected.len() <= candidate.len()
                && selection.selected == candidate[..selection.selected.len()]
        };
        let matched = match selection.phase {
            Some(phase) => matches(&self.running_phase_identities(phase)),
            None => matches(&self.selected_identities()) || matches(&self.running_identities()),
        };
        assert!(
            matched,
            "selected dispatch cohort no longer matches the ready queue"
        );

        let mut selected = std::iter::repeat_with(|| None)
            .take(selection.selected.len())
            .collect::<Vec<Option<T>>>();
        // Dispatch order may put an admitted row before an older waiting row.
        // Walk the queue in index order, retaining each row's dispatch position.
        let mut locations = selection
            .selected
            .into_iter()
            .enumerate()
            .collect::<Vec<_>>();
        locations.sort_unstable_by_key(|(_, identity)| identity.index);
        let mut locations = locations.into_iter().peekable();
        let mut remaining = Vec::with_capacity(self.ready.len() - selected.len());
        for (index, item) in self.ready.drain(..).enumerate() {
            if locations
                .peek()
                .is_some_and(|(_, identity)| identity.index == index)
            {
                let (position, identity) = locations.next().expect("selected location was peeked");
                assert_eq!(item.turn_ordinal(), identity.turn);
                selected[position] = Some(item);
            } else {
                remaining.push(item);
            }
        }
        assert!(
            selected.iter().all(Option::is_some),
            "selected index is out of range"
        );
        self.ready = remaining;
        self.bump_epoch();
        selected
            .into_iter()
            .map(|item| item.expect("selected item was found"))
            .collect()
    }

    pub fn restore_rejected(&mut self, mut selected: Vec<T>) {
        if selected.is_empty() {
            return;
        }
        for item in &mut selected {
            // A pause that raced the rejection must survive it: `requeue_survivors`' rule, and
            // the one place this sibling could hand a paused request back still holding the slot
            // it no longer has. Everything else keeps its flag: this is also the preparation
            // path's return, where the cohort it returns is still the running one.
            if item.is_paused() {
                item.set_running(false);
            }
        }
        self.merge_by_turn(selected);
        self.bump_epoch();
    }

    pub fn requeue_survivors(&mut self, mut survivors: Vec<T>) {
        if survivors.is_empty() {
            return;
        }
        for survivor in &mut survivors {
            // A request paused while its step was in flight gives up the slot it just had, or
            // the pause would be undone by the step it raced.
            survivor.set_running(!survivor.is_paused());
        }
        self.merge_by_turn(survivors);
        self.bump_epoch();
    }

    /// Return a memory-retracted request to the waiting tail.
    pub fn requeue_retracted(&mut self, mut item: T) {
        item.set_running(false);
        let turn = self.take_fresh_turn();
        item.set_turn_ordinal(turn);
        self.ready.push(item);
        self.bump_epoch();
    }

    pub fn position(&self, mut predicate: impl FnMut(&T) -> bool) -> Option<usize> {
        self.ready.iter().position(&mut predicate)
    }

    pub fn remove(&mut self, index: usize) -> T {
        let item = self.ready.remove(index);
        self.bump_epoch();
        item
    }

    pub fn restore(&mut self, index: usize, item: T) {
        self.ready.insert(index, item);
        self.bump_epoch();
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.ready.iter()
    }

    pub fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        self.bump_epoch();
        self.ready.drain(..)
    }

    fn selected_identities(&self) -> Vec<SelectedIdentity> {
        let limit = self.max_running_requests.get();
        let running = self.running_identities();
        let running_count = self.ready.iter().filter(|item| item.is_running()).count();
        if running
            .first()
            .is_some_and(|identity| self.ready[identity.index].phase() == Phase::Prefill)
        {
            let anchor = &self.ready[running[0].index];
            let free = limit - running_count;
            if free == 0 {
                return running;
            }
            let waiting = self.ready.iter().filter(|item| {
                !item.is_running()
                    && !item.is_paused()
                    && item.batch_key() == anchor.batch_key()
                    && item.phase() == anchor.phase()
            });
            let Some(max_priority) = waiting.clone().map(Schedulable::priority).max() else {
                return running;
            };
            let mut selected = running;
            selected.extend(
                self.ready
                    .iter()
                    .enumerate()
                    .filter(|(_, item)| {
                        !item.is_running()
                            && !item.is_paused()
                            && item.priority() == max_priority
                            && item.batch_key() == anchor.batch_key()
                            && item.phase() == anchor.phase()
                    })
                    .take(free)
                    .map(|(index, item)| SelectedIdentity {
                        index,
                        turn: item.turn_ordinal(),
                    }),
            );
            return selected;
        }

        if running_count < limit {
            let cohort = self
                .ready
                .iter()
                .find(|item| item.is_running())
                .map_or(Phase::Prefill, Schedulable::phase);
            let running_key = self
                .ready
                .iter()
                .find(|item| item.is_running())
                .and_then(Schedulable::batch_key);
            // A waiting prefill keeps its priority over a running decode cohort, as it always
            // had: a mixed domain must not starve prefill.
            if let Some(selected) =
                self.admit_waiting(Phase::Prefill, running_key, running_count, limit)
            {
                return selected;
            }
            // Then the cohort's own phase, so that a resumed decode stream joins the decode
            // cohort it belongs to instead of waiting for that cohort to drain. With nothing
            // running there is no cohort, and a prefill was admitted above.
            if cohort == Phase::Decode
                && let Some(admitted) =
                    self.admit_waiting(cohort, running_key, running_count, limit)
            {
                // The running cohort keeps its place; the resumed stream takes a free slot
                // beside it, which is the step a resumed stream needs to run again at all.
                let mut selected = running;
                selected.extend(admitted);
                return selected;
            }
        }
        if !running.is_empty() {
            return running;
        }

        // Catch-all: nothing is running and nothing was admitted above. Paused requests stay
        // out of it too, or a paused stream would be scheduled anyway by this path.
        let waiting = self.ready.iter().filter(|item| !item.is_paused());
        let Some(max_priority) = waiting.clone().map(Schedulable::priority).max() else {
            return Vec::new();
        };
        let anchor = waiting
            .clone()
            .find(|item| item.priority() == max_priority)
            .expect("maximum waiting priority has an anchor");
        self.ready
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                !item.is_paused()
                    && item.priority() == max_priority
                    && item.batch_key() == anchor.batch_key()
                    && item.phase() == anchor.phase()
            })
            .take(limit)
            .map(|(index, item)| SelectedIdentity {
                index,
                turn: item.turn_ordinal(),
            })
            .collect()
    }

    fn running_identities(&self) -> Vec<SelectedIdentity> {
        let limit = self.max_running_requests.get();
        let Some(anchor) = self
            .ready
            .iter()
            .filter(|item| item.is_running())
            .find(|item| item.phase() == Phase::Prefill)
            .or_else(|| self.ready.iter().find(|item| item.is_running()))
        else {
            return Vec::new();
        };
        let anchor_key = anchor.batch_key();
        let anchor_phase = anchor.phase();
        self.ready
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                item.is_running()
                    && !item.is_paused()
                    && item.batch_key() == anchor_key
                    && item.phase() == anchor_phase
            })
            .take(limit)
            .map(|(index, item)| SelectedIdentity {
                index,
                turn: item.turn_ordinal(),
            })
            .collect()
    }

    fn running_phase_identities(&self, phase: Phase) -> Vec<SelectedIdentity> {
        let Some(anchor) = self
            .ready
            .iter()
            .find(|item| item.is_running() && item.phase() == phase)
        else {
            return Vec::new();
        };
        let anchor_key = anchor.batch_key();
        self.ready
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                item.is_running()
                    && !item.is_paused()
                    && item.batch_key() == anchor_key
                    && item.phase() == phase
            })
            .take(self.max_running_requests.get())
            .map(|(index, item)| SelectedIdentity {
                index,
                turn: item.turn_ordinal(),
            })
            .collect()
    }

    /// The waiting cohort of `phase` that would join the running one, or None when nothing of
    /// that phase is waiting.
    fn admit_waiting(
        &self,
        phase: Phase,
        running_key: Option<u64>,
        running_count: usize,
        limit: usize,
    ) -> Option<Vec<SelectedIdentity>> {
        let waiting = self.ready.iter().filter(|item| {
            !item.is_running()
                && !item.is_paused()
                && item.phase() == phase
                && (running_count == 0 || item.batch_key() == running_key)
        });
        let max_priority = waiting.clone().map(Schedulable::priority).max()?;
        let anchor = waiting
            .clone()
            .find(|item| item.priority() == max_priority)
            .expect("maximum waiting priority has an anchor");
        Some(
            self.ready
                .iter()
                .enumerate()
                .filter(|(_, item)| {
                    !item.is_running()
                        && !item.is_paused()
                        && item.priority() == max_priority
                        && item.batch_key() == anchor.batch_key()
                        && item.phase() == phase
                })
                .take(limit - running_count)
                .map(|(index, item)| SelectedIdentity {
                    index,
                    turn: item.turn_ordinal(),
                })
                .collect(),
        )
    }

    fn take_fresh_turn(&mut self) -> u128 {
        let turn = self.next_turn;
        self.next_turn = self
            .next_turn
            .checked_add(1)
            .expect("practically inexhaustible u128 scheduler turn domain exhausted");
        turn
    }

    /// Queue mutations preserve age order. Only the returning batch may arrive
    /// out of order, so sort it and merge instead of sorting every waiting row.
    fn merge_by_turn(&mut self, mut returning: Vec<T>) {
        returning.sort_by_key(Schedulable::turn_ordinal);
        let mut merged = Vec::with_capacity(self.ready.len() + returning.len());
        let mut ready = std::mem::take(&mut self.ready).into_iter().peekable();
        let mut returning = returning.into_iter().peekable();
        while let (Some(queued), Some(returned)) = (ready.peek(), returning.peek()) {
            if queued.turn_ordinal() <= returned.turn_ordinal() {
                merged.push(ready.next().expect("queued item was peeked"));
            } else {
                merged.push(returning.next().expect("returning item was peeked"));
            }
        }
        merged.extend(ready);
        merged.extend(returning);
        self.ready = merged;
    }

    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::{Phase, Schedulable, Scheduler};

    #[derive(Clone, Debug, Eq, PartialEq)]
    struct Item {
        id: u32,
        priority: i32,
        key: Option<u64>,
        phase: Phase,
        running: bool,
        paused: bool,
        turn: u128,
    }

    impl Schedulable for Item {
        fn priority(&self) -> i32 {
            self.priority
        }

        fn batch_key(&self) -> Option<u64> {
            self.key
        }

        fn phase(&self) -> Phase {
            self.phase
        }

        fn is_running(&self) -> bool {
            self.running
        }

        fn set_running(&mut self, running: bool) {
            self.running = running;
        }

        fn is_paused(&self) -> bool {
            self.paused
        }

        fn set_paused(&mut self, paused: bool) {
            self.paused = paused;
        }

        fn turn_ordinal(&self) -> u128 {
            self.turn
        }

        fn set_turn_ordinal(&mut self, turn: u128) {
            self.turn = turn;
        }
    }

    fn item(id: u32, priority: i32, key: Option<u64>, phase: Phase) -> Item {
        Item {
            id,
            priority,
            key,
            phase,
            running: false,
            paused: false,
            turn: 0,
        }
    }

    fn scheduler(limit: usize, items: Vec<Item>) -> Scheduler<Item> {
        let mut scheduler = Scheduler::new(NonZeroUsize::new(limit).unwrap());
        for item in items {
            scheduler.enqueue(item);
        }
        scheduler
    }

    fn default_scheduler(limit: usize, count: u32) -> Scheduler<Item> {
        scheduler(
            limit,
            (0..count)
                .map(|id| item(id, 0, None, Phase::Prefill))
                .collect(),
        )
    }

    fn ready_ids(scheduler: &Scheduler<Item>) -> Vec<u32> {
        scheduler.iter().map(|item| item.id).collect()
    }

    fn ready_id_turns(scheduler: &Scheduler<Item>) -> Vec<(u32, u128)> {
        scheduler.iter().map(|item| (item.id, item.turn)).collect()
    }

    fn selected_ids(scheduler: &Scheduler<Item>) -> Vec<u32> {
        scheduler
            .selected()
            .0
            .into_iter()
            .map(|item| item.id)
            .collect()
    }

    #[test]
    fn survivors_remain_ahead_of_waiting_requests() {
        for queue_len in 0_u32..=8 {
            for limit in 1_usize..=8 {
                let scheduler = default_scheduler(limit, queue_len);
                assert_eq!(
                    selected_ids(&scheduler),
                    (0..queue_len.min(limit as u32)).collect::<Vec<_>>()
                );
                if queue_len == 0 {
                    continue;
                }
                let selected_len = (queue_len as usize).min(limit);
                for retired_mask in 0_u32..(1_u32 << selected_len) {
                    let mut scheduler = default_scheduler(limit, queue_len);
                    let (_, selection) = scheduler.selected();
                    let selected = scheduler.take_selected(selection);
                    let survivors = selected
                        .into_iter()
                        .enumerate()
                        .filter_map(|(row, request)| {
                            ((retired_mask & (1 << row)) == 0).then_some(request)
                        })
                        .collect::<Vec<_>>();
                    let survivor_ids = survivors.iter().map(|item| item.id).collect::<Vec<_>>();
                    scheduler.requeue_survivors(survivors);

                    let mut expected = survivor_ids;
                    expected.extend(selected_len as u32..queue_len);
                    assert_eq!(
                        ready_ids(&scheduler),
                        expected,
                        "len={queue_len}, limit={limit}, retired={retired_mask:#b}"
                    );
                }
            }
        }
    }

    #[test]
    fn admitted_survivors_fill_vacancies_without_yielding_the_running_set() {
        let mut scheduler = default_scheduler(2, 3);
        let (_, selection) = scheduler.selected();
        let mut admitted = scheduler.take_selected(selection);
        admitted.pop();
        scheduler.requeue_survivors(admitted);
        assert_eq!(selected_ids(&scheduler), vec![0, 2]);

        let (_, selection) = scheduler.selected();
        let newcomer = scheduler.take_selected(selection);
        scheduler.requeue_survivors(newcomer);
        assert_eq!(selected_ids(&scheduler), vec![0, 2]);
        assert_eq!(
            scheduler
                .selected_running()
                .0
                .into_iter()
                .map(|item| item.id)
                .collect::<Vec<_>>(),
            vec![0, 2]
        );
    }

    /// A pause is the frontend's backpressure, so no path may dispatch a paused item: not the
    /// running cohort, not a waiting filter, and not the catch-all that runs when nothing is
    /// running. A step that raced the pause leaves the item saying it is running, which is the
    /// case the running-cohort filters exist for.
    #[test]
    fn a_paused_item_is_never_selected_whatever_its_running_flag_says() {
        let mut healthy = item(0, 0, None, Phase::Decode);
        healthy.running = true;
        let mut raced = item(1, 0, None, Phase::Decode);
        raced.running = true;
        raced.paused = true;
        let mut waiting_prefill = item(2, 0, None, Phase::Prefill);
        waiting_prefill.paused = true;
        let mut waiting_decode = item(3, 0, None, Phase::Decode);
        waiting_decode.paused = true;
        let mixed = scheduler(4, vec![healthy, raced, waiting_prefill, waiting_decode]);
        assert_eq!(selected_ids(&mixed), vec![0]);
        assert_eq!(
            mixed
                .selected_running()
                .0
                .into_iter()
                .map(|item| item.id)
                .collect::<Vec<_>>(),
            vec![0]
        );
        // Nothing running at all: the catch-all leaves every paused item out too.
        let mut paused_prefill = item(0, 0, None, Phase::Prefill);
        paused_prefill.paused = true;
        let mut paused_decode = item(1, 0, None, Phase::Decode);
        paused_decode.paused = true;
        let paused_only = scheduler(4, vec![paused_prefill, paused_decode]);
        assert!(selected_ids(&paused_only).is_empty());
    }

    /// A rejected step returns its requests to the queue, and a pause that raced it must survive
    /// that too: it is the one sibling of `requeue_survivors` that could hand a paused row back
    /// with its slot, holding it until the client resumed.
    #[test]
    fn a_rejected_step_returns_a_paused_request_without_its_slot() {
        // A request that ran a step keeps `running` while it is re-selected, so a pause that
        // races a rejected step could hand it back holding the slot it no longer has -- and it
        // would keep that slot until the client resumed, starving the batch it is not in.
        let mut paused = item(0, 0, None, Phase::Prefill);
        paused.running = true;
        paused.paused = true;
        let mut scheduler = scheduler(2, vec![paused]);
        let cohort = vec![scheduler.remove(0)];
        scheduler.restore_rejected(cohort);
        let back = scheduler.iter().next().expect("the request is back");
        assert!(back.paused && !back.running, "a paused request holds no slot");
        assert!(selected_ids(&scheduler).is_empty(), "and it is not scheduled");
    }

    /// A resumed stream is a waiting request of its own phase. A running decode cohort must take
    /// it into a free slot, or the stream cannot run again until that cohort drains -- which,
    /// under continuous admission, is never.
    #[test]
    fn a_waiting_decode_joins_a_running_decode_cohort() {
        let mut running = item(0, 0, None, Phase::Decode);
        running.running = true;
        let resumed = item(1, 0, None, Phase::Decode);
        let pair = scheduler(2, vec![running, resumed]);
        assert_eq!(selected_ids(&pair), vec![0, 1]);

        // Full cohort: the resumed stream waits for a slot, and the running ones keep theirs.
        let mut running = item(0, 0, None, Phase::Decode);
        running.running = true;
        let mut other = item(1, 0, None, Phase::Decode);
        other.running = true;
        let resumed = item(2, 0, None, Phase::Decode);
        let full = scheduler(2, vec![running, other, resumed]);
        assert_eq!(selected_ids(&full), vec![0, 1]);
    }

    /// A waiting prefill keeps its priority over a running decode cohort: admitting a resumed
    /// decode stream must not starve prefill in a mixed domain.
    #[test]
    fn a_waiting_prefill_still_wins_a_free_slot_over_a_running_decode_cohort() {
        let mut running = item(0, 0, None, Phase::Decode);
        running.running = true;
        let prefill = item(1, 0, None, Phase::Prefill);
        let resumed = item(2, 0, None, Phase::Decode);
        let contended = scheduler(2, vec![running, prefill, resumed]);
        assert_eq!(selected_ids(&contended), vec![1]);
    }

    #[test]
    fn retracted_request_returns_to_the_waiting_tail() {
        let mut scheduler = default_scheduler(2, 3);
        let (_, selection) = scheduler.selected();
        let mut admitted = scheduler.take_selected(selection);
        let retracted = admitted.remove(0);
        scheduler.requeue_survivors(admitted);
        scheduler.requeue_retracted(retracted);
        assert_eq!(ready_ids(&scheduler), vec![1, 2, 0]);
        assert_eq!(selected_ids(&scheduler), vec![1, 2]);
    }

    #[test]
    fn exhaustive_small_queues_match_anchor_and_homogeneity_reference() {
        let classes = [
            (-1, None, Phase::Prefill),
            (-1, Some(7), Phase::Decode),
            (0, None, Phase::Decode),
            (0, Some(7), Phase::Prefill),
            (1, None, Phase::Prefill),
            (1, None, Phase::Decode),
            (1, Some(7), Phase::Prefill),
            (1, Some(7), Phase::Decode),
        ];
        for queue_len in 1_u32..=4 {
            let case_count = classes.len().pow(queue_len);
            for mut case in 0..case_count {
                let mut items = Vec::new();
                for id in 0..queue_len {
                    let (priority, key, phase) = classes[case % classes.len()];
                    case /= classes.len();
                    items.push(item(id, priority, key, phase));
                }
                for limit in 1..=queue_len as usize {
                    let scheduler = scheduler(limit, items.clone());
                    let preferred_phase = if items.iter().any(|item| item.phase == Phase::Prefill) {
                        Phase::Prefill
                    } else {
                        Phase::Decode
                    };
                    let max_priority = items
                        .iter()
                        .filter(|item| item.phase == preferred_phase)
                        .map(|item| item.priority)
                        .max()
                        .unwrap();
                    let anchor = items
                        .iter()
                        .find(|item| item.priority == max_priority && item.phase == preferred_phase)
                        .unwrap();
                    let expected = items
                        .iter()
                        .filter(|candidate| {
                            candidate.priority == max_priority
                                && candidate.key == anchor.key
                                && candidate.phase == anchor.phase
                        })
                        .take(limit)
                        .map(|item| item.id)
                        .collect::<Vec<_>>();
                    assert_eq!(selected_ids(&scheduler), expected);
                }
            }
        }
    }

    #[test]
    fn priority_is_strict_and_never_backfills_an_incompatible_cohort() {
        let scheduler = scheduler(
            4,
            vec![
                item(0, 0, None, Phase::Prefill),
                item(1, 2, Some(9), Phase::Prefill),
                item(2, 1, Some(9), Phase::Prefill),
                item(3, 2, None, Phase::Prefill),
            ],
        );
        assert_eq!(selected_ids(&scheduler), vec![1]);
    }

    #[test]
    fn none_is_a_real_key_and_phase_is_always_homogeneous() {
        let items = vec![
            item(0, 0, None, Phase::Prefill),
            item(1, 0, Some(0), Phase::Prefill),
            item(2, 0, None, Phase::Decode),
        ];
        let phase_homogeneous = scheduler(3, items);
        assert_eq!(selected_ids(&phase_homogeneous), vec![0]);
    }

    #[test]
    fn survivors_retain_age_ahead_of_tail_and_inflight_submissions() {
        let mut scheduler = scheduler(
            2,
            (0..3).map(|id| item(id, 0, None, Phase::Prefill)).collect(),
        );
        let original_turns = ready_id_turns(&scheduler);
        let (_, selection) = scheduler.selected();
        let selected = scheduler.take_selected(selection);
        scheduler.enqueue(item(3, 0, None, Phase::Prefill));
        scheduler.requeue_survivors(vec![selected[0].clone(), selected[1].clone()]);
        assert_eq!(ready_ids(&scheduler), vec![0, 1, 2, 3]);
        assert_eq!(&ready_id_turns(&scheduler)[..2], &original_turns[..2]);
    }

    #[test]
    fn rejection_restores_exact_noncontiguous_items_and_ordinals() {
        let mut scheduler = scheduler(
            3,
            vec![
                item(0, 1, None, Phase::Prefill),
                item(1, 0, None, Phase::Prefill),
                item(2, 1, None, Phase::Prefill),
                item(3, 1, Some(4), Phase::Prefill),
                item(4, 1, None, Phase::Prefill),
            ],
        );
        let original = ready_id_turns(&scheduler);
        assert_eq!(selected_ids(&scheduler), vec![0, 2, 4]);
        let (_, selection) = scheduler.selected();
        let rejected = scheduler.take_selected(selection);
        scheduler.restore_rejected(rejected);
        assert_eq!(ready_id_turns(&scheduler), original);
    }

    #[test]
    fn truncated_noncontiguous_prefix_takes_and_restores_exact_identities() {
        let mut scheduler = scheduler(
            4,
            vec![
                item(0, 1, Some(7), Phase::Prefill),
                item(1, 1, None, Phase::Prefill),
                item(2, 1, Some(7), Phase::Prefill),
                item(3, 0, Some(7), Phase::Prefill),
                item(4, 1, Some(7), Phase::Prefill),
            ],
        );
        let original = ready_id_turns(&scheduler);
        let (selected, mut selection) = scheduler.selected();
        assert_eq!(
            selected.iter().map(|item| item.id).collect::<Vec<_>>(),
            vec![0, 2, 4]
        );

        selection.truncate(2);
        let taken = scheduler.take_selected(selection);
        assert_eq!(
            taken.iter().map(|item| item.id).collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert_eq!(ready_ids(&scheduler), vec![1, 3, 4]);

        scheduler.restore_rejected(taken);
        assert_eq!(ready_id_turns(&scheduler), original);
    }

    #[test]
    fn decode_cohort_can_run_ahead_of_an_admitted_partial_prefill() {
        let mut decoding = item(0, 0, None, Phase::Decode);
        decoding.running = true;
        let mut partial = item(1, 0, None, Phase::Prefill);
        partial.running = true;
        let mut other = item(2, 0, None, Phase::Decode);
        other.running = true;
        let mut scheduler = scheduler(
            4,
            vec![decoding, partial, other, item(3, 0, None, Phase::Prefill)],
        );
        assert_eq!(selected_ids(&scheduler), vec![1, 3]);
        let original = ready_id_turns(&scheduler);

        let (selected, selection) = scheduler.selected_running_phase(Phase::Decode);
        assert_eq!(
            selected.iter().map(|item| item.id).collect::<Vec<_>>(),
            vec![0, 2]
        );
        let taken = scheduler.take_selected(selection);
        assert_eq!(ready_ids(&scheduler), vec![1, 3]);
        scheduler.restore_rejected(taken);
        assert_eq!(ready_id_turns(&scheduler), original);

        let (_, selection) = scheduler.selected_running_phase(Phase::Decode);
        let survivors = scheduler.take_selected(selection);
        scheduler.requeue_survivors(survivors);
        assert_eq!(ready_ids(&scheduler), vec![0, 1, 2, 3]);
        assert_eq!(selected_ids(&scheduler), vec![1, 3]);
    }

    #[test]
    fn phase_selection_keeps_one_batch_key() {
        let mut first = item(0, 0, Some(1), Phase::Decode);
        first.running = true;
        let mut second = item(1, 0, Some(2), Phase::Decode);
        second.running = true;
        let mut third = item(2, 0, Some(1), Phase::Decode);
        third.running = true;
        let scheduler = scheduler(4, vec![first, second, third]);
        let (selected, _) = scheduler.selected_running_phase(Phase::Decode);
        assert_eq!(
            selected.iter().map(|item| item.id).collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert!(
            scheduler
                .selected_running_phase(Phase::Prefill)
                .0
                .is_empty()
        );
    }

    #[test]
    #[should_panic(expected = "selected dispatch cohort no longer matches")]
    fn phase_selection_is_checked_against_its_own_phase() {
        let mut decoding = item(0, 0, None, Phase::Decode);
        decoding.running = true;
        let mut scheduler = scheduler(2, vec![decoding, item(1, 0, None, Phase::Prefill)]);
        let (_, mut selection) = scheduler.selected();
        selection.phase = Some(Phase::Decode);
        let _ = scheduler.take_selected(selection);
    }

    #[test]
    fn cancellation_rollback_restores_exact_index_and_ordinal() {
        for index in 0..5 {
            let mut scheduler = default_scheduler(3, 5);
            let original = ready_id_turns(&scheduler);
            let request = scheduler.remove(index);
            scheduler.restore(index, request);
            assert_eq!(ready_id_turns(&scheduler), original);
        }
    }

    #[test]
    #[should_panic(expected = "ready queue changed")]
    fn selection_cannot_be_taken_after_an_intervening_mutation() {
        let mut scheduler = default_scheduler(2, 3);
        let (_, selection) = scheduler.selected();
        scheduler.enqueue(item(3, 0, None, Phase::Prefill));
        let _ = scheduler.take_selected(selection);
    }

    #[test]
    fn drain_preserves_global_turn_order_and_empties_scheduler() {
        let mut scheduler = default_scheduler(2, 5);
        assert_eq!(
            scheduler.drain().map(|item| item.id).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
        assert!(scheduler.is_empty());
    }

    #[test]
    fn dispatch_order_can_differ_from_queue_age_without_changing_requeue_order() {
        let waiting = item(1, 0, Some(7), Phase::Prefill);
        let mut running = item(2, 5, Some(7), Phase::Prefill);
        running.running = true;
        let mut scheduler = scheduler(2, vec![waiting, running]);

        let (_, selection) = scheduler.selected();
        let selected = scheduler.take_selected(selection);
        assert_eq!(
            selected.iter().map(|item| item.id).collect::<Vec<_>>(),
            [2, 1]
        );
        scheduler.enqueue(item(3, 0, None, Phase::Prefill));
        scheduler.requeue_survivors(selected);
        assert_eq!(ready_ids(&scheduler), [1, 2, 3]);

        let (_, selection) = scheduler.selected();
        let rejected = scheduler.take_selected(selection);
        scheduler.enqueue(item(4, 0, None, Phase::Prefill));
        scheduler.restore_rejected(rejected);
        assert_eq!(ready_ids(&scheduler), [1, 2, 3, 4]);
    }
}
