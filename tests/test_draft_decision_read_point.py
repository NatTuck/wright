"""Where the draft decision's acceptance is READ, pinned as source order.

WHY THIS FILE EXISTS. The policy decides whether a decode step verifies drafts, and that choice decides how many
collectives the step issues -- so all four ranks of a tensor-parallel replica must answer it identically. After the
measured step times were removed it still read one rank-local quantity, `RowAcceptance`, and the ranks still
disagreed: a four-card boot showed rank 0 holding at run 728 exactly the value the other three reached at run 731,
five times, reproduced identically in two boots, while the Engram trace proved the accepted-draft data agreed on
all 1436 verify steps.

The cause is not a data difference, it is a READ-POINT difference. `settle` is reached from five places at five
different positions relative to `decide`, and it used to RECORD the acceptance at whichever one ran:

  * `forward_call` calls `Ds41Verification::result` inline at the end of its own step   (before the next decide)
  * `harvest(0)` inside a step                                                          (after decide)
  * `enqueue_call`'s explicit `Previous::Verify` settle                                 (after decide)
  * the host's `_execute`, `previous.result()` before a SYNCHRONOUS step                (before decide)
  * the host's `_execute`, `previous.result()` after an ASYNCHRONOUS submission         (after decide)

plus a driver-only sixth: `_local_command` drains `self._completion` at the top of every control command
(`release`, `bind_resources`, `configure_metrics`), and `metrics_snapshot` is explicitly exempted from it.

THE FIX IS IN TWO PARTS. `settle` now QUEUES instead of recording, and `DraftChoice::apply` drains the queue and
returns a `Settled` snapshot -- one call, so the mutation point and the read point are the same event and the six
call sites above are equivalent. And `Settled` has private fields, no `Clone` and no public constructor, so a
decision cannot be handed an acceptance that is missing a finished step. Note what that does and does not buy: the
TYPE makes an unsettled acceptance unrepresentable, but `decide`'s three lines are still what put the drain before
the read, and the first test below is what pins that order.

WHY A SOURCE GATE AND NOT A TEST THAT RUNS IT. Reaching any of those orderings needs cards and compiled recipes,
or a four-process spawn; the ordering itself is three lines of Python and five of Rust. What can regress silently is
the ORDER, and that is what this pins -- the same reason `test_ds41_timings.py` pins a call's shape.

THE ONE THAT MATTERS MOST is the first Rust assertion. `decide` used to call `harvest(py, 0)`, which also finishes
every inflight completion; the host-Engram gather keeps a plain completion alive with `harvest(1)` to read the
feeding step's sample, so the run died after 28 steps with "a host-Engram continuation needs a feeding step's
sample" and a per-step wall of 1802 ms against 13 ms. Settling the verification and nothing else is load-bearing,
and "simplify it back to harvest" is exactly the edit this gate refuses.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "crates" / "resin-py" / "src" / "gaudi_ds41.rs"
HOST = ROOT / "resin" / "backend" / "distributed.py"


def _decide_body() -> str:
    source = RUST.read_text()
    start = source.index("    fn decide(&mut self, py: Python<'_>, plan: &BatchPlan)")
    return source[start : source.index("\n    }\n", start)]


def test_the_decision_settles_then_drains_then_reads():
    """Three steps, in this order, and each one is load-bearing.

    `settle` queues the finished verify steps' accepted counts; the drain applies them to the policy's acceptance;
    `speculate` reads that acceptance. Because the drain sits HERE, the mutation point and the read point are one
    event, so the acceptance a rank decides with is "every finished step" whatever the host did with the settles.
    """
    body = _decide_body()
    assert "Ds41Verification::settle" in body, (
        "decide no longer settles the open verification: the acceptance it reads is then whatever the host's "
        "interleaving left, which is the defect this fix removed"
    )
    settle = body.index("Ds41Verification::settle")
    drain = body.index(".apply(&mut self.pending_acceptance")
    decide = body.index("self.choice.speculate")
    assert settle < drain < decide, (
        "the order must be settle -> drain -> speculate; the drain between them is what makes the read point and "
        "the mutation point the same event"
    )
    # and only a decode step, because a prefill must not pay for a wait it does not need
    assert body.index("BatchPhase::Decode") < settle, (
        "the settle must sit after the phase check, so prefill does not pay for it"
    )


def test_an_unsettled_acceptance_is_not_representable():
    """`speculate` takes a `Settled`, and a `Settled` can only come out of `DraftChoice::apply`, which drains the
    queue first.

    THIS IS THE STRONG CLAIM AND IT HAS TO BE EXACT. An earlier version took `&RowAcceptance`: the accessor was
    public and the type is `Clone`, so a caller could clone it before draining and hand over a stale one -- the
    signature made the read point visible but did not make staleness impossible, and the commit message claimed
    more than the code did. `Settled` closes that: private fields, no `Clone`, no public constructor.
    """
    body = _decide_body()
    assert ".apply(&mut self.pending_acceptance" in body, (
        "decide must take its snapshot from the drain"
    )
    policy = (ROOT / "crates" / "resin-gaudi" / "src" / "draft_choice.rs").read_text()
    assert "pub fn speculate(&mut self, settled: &Settled)" in policy, (
        "speculate must take the Settled snapshot"
    )
    body_start = policy.index("pub struct Settled {")
    settled = policy[body_start + len("pub struct Settled {") :]
    settled = settled[: settled.index("\n}")]
    assert "#[derive(Debug)]" in policy[policy.index("pub struct Settled {") - 40 :], (
        "Settled must not derive Clone: a clone would be a snapshot outliving its drain"
    )
    for field in ("tokens: f64", "accepted: f64", "rows: usize"):
        assert field in settled, f"Settled must keep {field!r} private"
    assert "pub " not in settled, "Settled's fields must be private"
    # and the only constructor is `apply`: every other mention is the declaration or the return type
    mentions = policy.count("Settled {")
    declarations = policy.count("pub struct Settled {") + policy.count("-> Settled {")
    assert mentions - declarations == 1, (
        f"`Settled` is constructed {mentions - declarations} times; the only constructor must be "
        "`DraftChoice::apply`"
    )


def test_the_policy_has_exactly_one_mutator_and_the_executor_cannot_reach_it():
    """`verified` advances the EMA and is PRIVATE to the policy crate, so the executors cannot call it at all -- the
    only way in is `DraftChoice::apply`, which is the drain. That is structural; an earlier version of this gate
    counted `choice.verified(` in the executor source, which a second caller written `policy.verified(` or wrapped
    by rustfmt would have evaded, and a comment mentioning the name would have failed it."""
    policy = (ROOT / "crates" / "resin-gaudi" / "src" / "draft_choice.rs").read_text()
    assert "    fn verified(&mut self, sequences: &[u64], accepted: &[i64], own: Option<&[bool]>) {" in policy, (
        "`verified` must be private: a `pub` mutator is a mutation point the drain does not control"
    )
    # the drain is its only caller, and it is in the same module
    assert policy.count("self.verified(") == 1, (
        "`verified` must have exactly one caller, `DraftChoice::apply`"
    )
    # and the executors queue instead
    for name in ("gaudi_ds41.rs", "gaudi_glm.rs"):
        source = (ROOT / "crates" / "resin-py" / "src" / name).read_text()
        assert ".verified(" not in source, (
            f"{name} must not record acceptance directly: it queues onto `pending_acceptance` and lets `apply` drain"
        )
        assert "pending_acceptance" in source, f"{name} has no queue"


def test_the_decision_settles_the_verification_and_never_the_completions():
    """`harvest(py, 0)` here killed a boot: it finishes the completion the host-Engram gather keeps alive."""
    body = _decide_body()
    assert "self.harvest(" not in body, (
        "decide must not harvest: harvest(0) finishes every inflight completion, and the host-Engram continuation "
        "keeps one alive with harvest(1) to read its feeding step's sample. Boot 6 died after 28 steps with "
        "'a host-Engram continuation needs a feeding step's sample'."
    )
    assert "self.verification" in body, "decide must settle the open verification by name"


def test_the_host_resolves_a_previous_result_at_two_different_points():
    """This is WHY the ranks could differ: a synchronous step resolves the previous result before the step runs, an
    asynchronous one after it is submitted. Both are correct for their transport; neither is a defined read point
    for a decision that must agree across ranks, which is why the executor now settles its own."""
    source = HOST.read_text()
    execute = source[source.index("    def _execute(self, command, plan=None):") :]
    execute = execute[: execute.index("\n    def ", 10)]
    sync = execute.index("if not asynchronous and previous is not None:")
    before = execute.index("previous.result()", sync)
    forward = execute.index("self._forward(plan, context)", sync)
    assert before < forward, (
        "a synchronous step must resolve the previous result BEFORE it runs the step -- if this moves, the "
        "settle points of the two transports collapse and the comment above is stale"
    )
    # the asynchronous branch resolves it after the submission, and the comment says why (the previous copy is
    # released only after the current submission, so the lifetime agrees across ranks)
    async_at = execute.index("if asynchronous:")
    enqueue = execute.index("enqueue(plan,", async_at)
    after = execute.index("previous.result()", async_at)
    assert enqueue < after, "an asynchronous step must resolve the previous result AFTER its submission"


def test_metrics_observation_is_still_exempt_from_draining_the_pipeline():
    """`_local_command` drains the pending completion at the top of every command, which settles a verification and
    moves the acceptance. `metrics_snapshot` is exempt because observation must not change what inference does --
    the fingerprint of this class of defect. If that exemption is ever removed, a metrics scrape becomes a decision
    input."""
    source = HOST.read_text()
    local = source[source.index("    def _local_command(self, command):") :]
    local = local[: local.index("\n    def ", 10)]
    snapshot = local.index('if operation == "metrics_snapshot":')
    drain = local.index("self._completion.result()")
    assert snapshot < drain, (
        "the metrics_snapshot exemption must come before the drain, or a scrape settles a verification"
    )
    assert "return" in local[snapshot:drain], "the metrics_snapshot branch must return before the drain"
