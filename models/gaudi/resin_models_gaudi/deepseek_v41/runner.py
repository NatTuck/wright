"""DeepSeek-V4.1-Flash on Gaudi2 as a Resin managed runner: one tensor-parallel rank per process.

The Engine owns the paged cache: every plan names each row's WINDOW blocks (the 128-token pages a query can still
see) and HISTORY blocks (compressed entries). Every rank receives the same plan, runs the same launches and
collectives, and samples the same tokens from the all-gathered logits on its own device.

Python loads the model and builds its programs at startup. Every step then runs in the native executor
(``resin._resin.Ds41Executor``, ``deepseek_v41.native``): the Engine calls its forward, enqueue and release. Prefill
rows run one at a time in chunks of up to TMAX (2048) tokens; decode rows run as one batch of up to MAX_T; with
DSpark, a decode step of up to DSPARK_ROWS rows drafts and verifies. Engram hashes each position with the three
tokens before it: the executor's Engram context (``Ds41Context``) keeps each sequence's newest tokens, by position,
and the last three tokens of each WINDOW block, for a sequence that the Engine's prefix cache starts from cached
blocks.
"""

from __future__ import annotations

import hashlib as _hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from resin import BatchPhase, ForwardOutput, RunnerConfig, RunnerMetrics
from resin.backend.resources import CachePoolBinding
from resin.backend.speculative import SpeculativeStats
from resin.backend.topology import ParallelismCapabilities
from resin.models.deepseek_v41 import DeepSeekV41Config
from resin_models_gaudi import ranks
from resin_models_gaudi.deepseek_v41 import cp4 as C4
from resin_models_gaudi.deepseek_v41.cache import (
    CacheGeometry,
)
from resin_models_gaudi.deepseek_v41.model import (
    COEF_LANES,
    DSPARK_ROWS,
    HEAD_COLS,
    MAX_T,
    TMAX,
    DeepSeekV41Gaudi,
)
from resin_models_gaudi.deepseek_v41.native import build_executor
from resin_models_gaudi.loading.progress import info

# one Engine prefill row: a whole CP4 round (the shipping width, `ranks * tp` = 4,096) on a four-rank DSv4.1
# process -- CP4 is the DEFAULT prefill there; the ordinary path is the debug escape hatch. The Engine caps a
# row at the cache layout's window-group max_write_tokens, which the geometry below declares.
PREFILL_CHUNK_SIZE = C4.row_tokens(C4.TP)
MAX_BATCH = 64
# decode continuations cross cache blocks; a chain ends every this many tokens of a row so that the prefix cache
# can publish (it publishes between chains)
CONTINUATION_PUBLISH_TOKENS = 2048
# Full-layer execution is the only prefill semantics. This remains a named zero so old configurations can be
# rejected explicitly: bounded replay is retired, and a nonzero value must never silently select it again.
REPLAY_TOKENS = 0
# The CP4 round's program cache is BOUNDED: a 512k context is ~128 rounds a request and a program is ~1000
# ops, so an unbounded cache grows with every request's every round. A miss costs a host walk, not a compile.
_CP4_PROGRAMS = 8
# and the round's host tables' pinned staging sets: the copies are asynchronous, so a set must not be rewritten
# while its copies are in flight. Two sets are enough because the wait is then for the round before the previous
# one -- whose copies landed before that round's kernels started.
_CP4_PIN_SETS = 2


def _write_snapshot(runner, path, phase, sequences) -> None:
    """Append one boundary snapshot as a JSONL record: the turn, the phase, and a digest per allocation."""
    import json as _json

    model = getattr(runner, "model", None)
    if model is None or not hasattr(model, "span_hashes"):
        return
    record = {
        "rank": getattr(runner, "rank", None),
        "phase": phase,
        "sequences": [int(v) for v in sequences],
        "spans": model.span_hashes(),
    }
    with open(path, "a") as handle:
        handle.write(_json.dumps(record) + "\n")


def _cp4_plan(plan):
    """``(rows, starts, lengths)`` of a plan, from the plan's own tables: the CP4 preflight's only input.

    A module function, not a method, so a host test can hand `_forward_cp4` a plan-shaped object and reach the
    refusal without a runner. The refusal is the thing under test; it must not need a device to run.
    """
    indptr = [int(v) for v in plan.token_indptr]
    rows = len(plan.sequence_ids)
    starts = [int(v) for v in plan.context_lengths]
    lengths = [indptr[r + 1] - indptr[r] for r in range(rows)]
    return rows, starts, lengths


def _cp4_engram_chunk(view, weight, scale, rows, a: int, b: int) -> None:
    """One row chunk of a CP4 round's host-Engram gather, expanded straight into the pinned buffer view.

    The same ``_engram_expand`` the serial path ran, on the same rows: a chunk only splits the row range, so
    the bytes written are identical.
    """
    from resin_models_gaudi.deepseek_v41.weights import _engram_expand

    view[a:b] = _engram_expand(weight[rows[a:b]], scale[rows[a:b]])


def _cp4_refuse_rows(plan, reason: str, rank, rows):
    """Refuse ROWS of a CP4 plan the round cannot serve, as a contained refusal. Always raises.

    THE MARKER IS THE WHOLE POINT. A bare exception out of ``forward`` is FATAL on a distributed
    step: ``DistributedEngine.step`` turns any ``BaseException`` into a failure string, the gate
    sees no unanimous refusal, and every worker exits -- which is the outage a refusal exists to
    prevent. An exception carrying ``_resin_failed_rows`` (and no ``_resin_post_accept``) is the one
    failure the transport contains: every rank stamps ``RESIN_REFUSED_ROWS[...]``, the gate matches
    them, and the engine fails exactly those requests (``Error::rejected_rows`` ->
    ``refuse_rows``). The same contract as ``gaudi_ds41.rs::failed_rows``: the raise must come
    BEFORE any device work, which promises no row's state changed.
    """
    rows = list(rows)
    error = ValueError(
        f"CP4 prefill refused on rank {rank}: {reason} "
        f"| plan: {len(rows)} row(s) refused {rows}, phase {getattr(plan, 'phase', None)}"
    )
    error._resin_failed_rows = rows
    error._resin_post_accept = False
    raise error


def _cp4_refuse(plan, reason: str, rank):
    """The one refusal of a prefill a CP4 process cannot serve as a round. Always raises.

    CP4 mode has ONE prefill path: the ordinary full-layer path is hard disabled, and every plan it cannot
    carry is an immediate error naming the numbers. A raise is the whole point -- the alternative was a silent
    delegation to a different implementation, which is how a batch 2..8 prefill measurement came to be a
    measurement of the ordinary path while the configuration said CP4.
    """
    rows, starts, lengths = _cp4_plan(plan)
    raise RuntimeError(
        f"CP4 prefill refused on rank {rank}: {reason} "
        f"| plan: {rows} row(s), starts {starts}, lengths {lengths}, "
        f"phase {plan.phase}"
    )


def _logit_column(logits_all, ranks: int, cols: int, vocab: int) -> np.ndarray:
    """The full-vocabulary logits of a step's SAMPLED column, out of the all-gathered ``logits_all``.

    ``logits_all`` is rank-major ``(V_r, cols, ranks)`` with dim0 (the vocabulary index) contiguous: rank r's
    block is ``cols * V_r`` floats at ``r * cols * V_r``, and within it column c is the contiguous ``V_r`` run
    at ``c * V_r``. The global vocabulary is the ranks' shards in rank order (``r * V_r + v``).

    ``cols`` is ``HEAD_COLS`` for the ordinary compact prefill head -- every column it computes is the row's
    last real column (``ds41/mod.rs`` writes ``n_real - 1`` into all of them) -- and 1 for a CP4 round's head,
    which runs on the round's owner column alone. So column 0 is the sampled column on both arms, and the two
    can be compared logit for logit at the same prompt end.
    """
    la = np.asarray(logits_all, np.float32).reshape(int(ranks), int(cols), int(vocab))
    return np.ascontiguousarray(la[:, 0, :]).reshape(-1)


def _logit_dump_path() -> str | None:
    """``RESIN_DS41_LOGIT_DUMP``'s path prefix, or None when the dump is off (the default: no transfer)."""
    path = os.environ.get("RESIN_DS41_LOGIT_DUMP")
    return path if path and path != "0" else None


def _cp4_program_key(rnd) -> tuple:
    """The round program's cache key: its geometry, ``(tp, n_real, min(start_pos, 128), owner.rank)``.

    One definition for the lookup (`_cp4_programs`) and the build (`_cp4_build_program`, and through it the
    load-time warm).
    """
    return (rnd.tp, rnd.n_real, min(rnd.start_pos, 128), rnd.owner.rank)


_ORDINARY_PREFILL_ENV = "ENABLE_DEBUG_ONLY_CONFIGS"


def _ordinary_prefill_allowed() -> bool:
    """Whether a prefill above ``CP4_MIN_TOKENS`` may take the ordinary path deliberately.

    The same switch the production gate honours (`deploy.production.ENV`), read here because this package must
    not import `deploy`; ``test_the_switch_and_debug_names_are_one_fact_across_the_packages`` keeps the two
    spellings in step.
    """
    return os.environ.get(_ORDINARY_PREFILL_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _timed_calls(runner, inner, kind):
    """``inner`` (a forward OR an enqueue) with one ``TIMINGS`` line per call: the executor's own host phases.

    THE CALL INDEX IS THE POINT OF THE SECOND VERSION. The first version printed the phase deltas and nothing to
    align them to, so a print could not be matched to a ``step_seconds`` entry, and it wrapped ``forward`` only
    -- while a run with ``overlap`` (continuous completions, the bench's default and the server's) runs every
    DECODE step through ``enqueue``. Both are fixed here: ``via`` says which path answered the plan, and ``call``
    is a per-process monotonic index, so decode prints can be counted against the measured steps.

    No behaviour change: the wrapped call's return value is passed through untouched, and nothing is installed
    unless ``RESIN_DS41_TIMINGS`` is set.
    """
    import time as _t

    def timed(plan, *args, **kwargs):
        t0 = dict(runner.executor.timings)
        # THE COLLECTIVE GATE'S BLOCK TIME for this call, from the device's own accumulator (ns, count). The gate
        # waits inside the step's launches, so this is the part of `submit` that is collectives rather than
        # kernels -- the one split a launch-count profile cannot make.
        device = getattr(runner, "device", None)
        c0 = device.ccl_wait() if hasattr(device, "ccl_wait") else None
        s0 = device.ccl_split() if hasattr(device, "ccl_split") else None
        w0 = _t.perf_counter()
        out = inner(plan, *args, **kwargs)
        w1 = _t.perf_counter()
        t1 = runner.executor.timings
        d = {k: round((t1[k] - t0[k]) / 1e6, 1) for k in t1}
        if c0 is not None:
            c1 = device.ccl_wait()
            d["ccl_wait"] = round((c1[0] - c0[0]) / 1e6, 1)
            d["ccl_gates"] = c1[1] - c0[1]
        if s0 is not None:
            s1 = device.ccl_split()
            d["ccl_kernel"] = round((s1[0] - s0[0]) / 1e6, 1)
            d["ccl_ccl"] = round((s1[1] - s0[1]) / 1e6, 1)
            d["ccl_polls"] = s1[2] - s0[2]
            d["ccl_sleeps"] = s1[3] - s0[3]
        d["wall"] = round((w1 - w0) * 1e3, 1)
        d["phase"] = str(getattr(plan, "phase", "?"))
        d["via"] = kind
        runner._timing_calls = getattr(runner, "_timing_calls", 0) + 1
        d["call"] = runner._timing_calls
        print(f"TIMINGS {d}", flush=True)
        return out

    return timed


def _ordinary_prefill_guard(inner, rank):
    """``inner`` with the CP4-OFF prefill rule enforced: no prefill at or above ``CP4_MIN_TOKENS`` runs ordinarily.

    CP4 IS THE DEFAULT PREFILL ON FOUR RANKS; there is no positive switch. ``DEBUG_DISABLE_RESIN_DS41_CP4=1`` is
    the debug-only A/B escape hatch that runs the ordinary full-layer path instead, and when it is set this guard
    is installed on both prefill entry points (``forward`` and ``enqueue``).

    WHY A RUNNER GUARD AND NOT ONLY THE PRODUCTION GATE. The gate refuses a CP4-off DSv4.1 *configuration* before
    a card is claimed, but a gate is only as good as its callers, and a prefill reaches the device through this
    object: the Engine, the bench harness, a serving entry and a direct API all call ``forward``/``enqueue``
    here. With CP4 off, ``cp4.selected`` returns False for every prompt and each prefill would run the ordinary
    full-layer path silently -- which is exactly how a 512k "production" smoke came to measure a pipeline the
    product does not ship.

    THE RULE IS THE DESIGN'S OWN, not a new policy: ``cp4.selected`` says a prompt below
    ``CP4_MIN_TOKENS`` (2,048) takes the ordinary path BY POLICY because it is faster there. At or above it,
    the ordinary path is not the product's prefill at all, so a CP4-off process must refuse rather than answer.

    ``ENABLE_DEBUG_ONLY_CONFIGS`` keeps the debug arm runnable -- the ordinary path is precisely what an A/B
    measures -- so a run is either the production pipeline or explicitly labelled debug.

    DECODE IS NOT A PREFILL: ``plan.phase`` decides, and a decode step passes straight through. That is the same
    exclusion ``_forward_cp4`` makes, and for the same reason.
    """
    from resin_models_gaudi.deepseek_v41 import cp4 as C4

    def guarded(plan, *args, **kwargs):
        if (
            plan is not None
            and plan.phase == BatchPhase.PREFILL
            and not _ordinary_prefill_allowed()
        ):
            rows, starts, lengths = _cp4_plan(plan)
            total = sum(lengths)
            span = max(lengths) if lengths else 0
            if total >= C4.CP4_MIN_TOKENS or span >= C4.CP4_MIN_TOKENS:
                raise RuntimeError(
                    f"CP4 prefill is OFF on rank {rank} ({C4.DISABLE_ENV} is set) and this prefill is at or above "
                    f"{C4.CP4_MIN_TOKENS} tokens, where the ordinary full-layer path is not the production "
                    f"prefill: {rows} row(s), starts {starts}, lengths {lengths} (total {total}, largest row "
                    f"{span}), phase {plan.phase}. Unset {C4.DISABLE_ENV} for the production CP4 prefill, or "
                    f"{_ORDINARY_PREFILL_ENV}=1 to run the ordinary path deliberately."
                )
        return inner(plan, *args, **kwargs)

    return guarded


def _validate_replay(replay: int | None) -> None:
    """Refuse every nonzero or malformed bounded-replay setting.

    Both public configuration routes are checked. A nonzero environment value is rejected even when an explicit
    argument says zero, because leaving a nonzero setting in the environment would otherwise look supported while
    silently doing something else.
    """
    raw = os.environ.get("RESIN_DS41_REPLAY")
    try:
        configured = REPLAY_TOKENS if raw is None else int(raw)
    except ValueError:
        raise ValueError(
            f"RESIN_DS41_REPLAY={raw!r}: not an integer; bounded replay is retired"
        ) from None
    if configured != 0:
        raise ValueError(
            f"RESIN_DS41_REPLAY={configured}: bounded replay is retired; full-layer prefill requires 0"
        )
    if replay is not None and replay != 0:
        raise ValueError(
            f"replay={replay}: bounded replay is retired; full-layer prefill requires 0"
        )


class DeepSeekV41GaudiRunner:
    """``ManagedRunner`` over ``DeepSeekV41Gaudi``; tensor parallel over ``groups``' attention replica."""

    parallelism_capabilities = ParallelismCapabilities(attn_tp=True, expert_tp=True)

    def __init__(
        self,
        checkpoint: str,
        *,
        groups=None,
        card: int | None = None,
        max_batch_size: int = MAX_T,
        max_seq_len: int = 16384,
        parent_capacity: int | None = None,
        num_layers: int | None = None,
        engram: str = "card",
        media: bool = False,
        engram_prewarm: bool = True,
        draft_tokens: int = 0,
        replay: int | None = None,
        defer_cache: bool = False,
        prefill_chunk_size: int = PREFILL_CHUNK_SIZE,
        native_ranks=None,
        log=info,
    ) -> None:
        """``replay``: retained for configuration compatibility; only 0 (full-layer prefill) is accepted.
        ``None`` reads ``RESIN_DS41_REPLAY``, which must also be 0. A nonzero value raises ``ValueError``
        before any device or checkpoint work; it is never silently ignored.

        ``defer_cache``: load the weights and stop; :meth:`attach` then makes the cache arena and what
        depends on its capacity. Every rank attaches at the same time (the capacity is agreed over the ranks).

        ``native_ranks``: this process's ``resin._resin.GaudiRanks``, a tensor-parallel replica without Gloo (in
        place of ``groups``): the group makes the HCCL communicator and agrees the cache capacity, and after the
        start rank 0's native executor sends each runner call to the other ranks, which ``serve``."""
        _validate_replay(replay)
        if max_batch_size > MAX_BATCH:
            raise ValueError(f"max_batch_size exceeds {MAX_BATCH}")
        self.prefill_chunk_size = prefill_chunk_size
        self.groups = groups
        self.native_ranks = native_ranks
        if native_ranks is not None:
            if groups is not None:
                raise ValueError("native ranks take no parallel groups")
            from resin_models_gaudi.synapse.runtime import open_device

            self.device = open_device(card)
            if native_ranks.size > 1:
                native_ranks.ccl_init(self.device.glue)
            rank, nranks = native_ranks.rank, native_ranks.size
        else:
            self.device, rank, nranks = ranks.open_rank(groups, card, "DeepSeek-V4.1-Flash")
        self.rank, self.nranks = rank, nranks
        # THE CP4 ROUNDS THIS PROCESS HAS SERVED, as a NUMBER and not a debug print. `compiles_after_start` is a
        # graph count, not rounds, and every other trace of a round lives behind `RESIN_DS41_CP4_DEBUG` or
        # `HOST_PROF` -- so without this the claim "the 20k prompt ran CP4 rounds" had no evidence in an artifact.
        # Incremented where the round is TAKEN (`_forward_cp4`), exposed to the bench's records
        # (`resin/bench.py`, beside `compiles_after_start`) and to serving's log.
        self.cp4_rounds = 0
        # THE DIAG'S RANK. A stall writes one diag file a rank, and the name has to say WHICH rank: `rank-1` (the
        # unplumbed default) made four ranks' captures indistinguishable.
        if self.device is not None and hasattr(self.device, "set_rank"):
            self.device.set_rank(self.rank)
        cfg = DeepSeekV41Config.from_hugging_face(
            json.loads((Path(checkpoint) / "config.json").read_text())
        )
        self.config = cfg
        self.max_batch_size, self.max_seq_len = max_batch_size, max_seq_len
        # DSpark: decode steps of up to DSPARK_ROWS rows verify each row's anchor and draft_tokens drafts
        if draft_tokens and not 0 < draft_tokens <= cfg.dspark_block_size:
            raise ValueError(
                f"draft_tokens: 1 to {cfg.dspark_block_size} (the DSpark block)"
            )
        speculative = draft_tokens > 0
        self.speculative_tokens = draft_tokens
        self.speculate = (
            speculative  # (off: plain decoding with the same graphs, for parity)
        )
        self.lookahead = (
            draft_tokens  # a verify step writes positions p .. p + draft_tokens
        )
        self._speculation = SpeculativeStats(draft_tokens)
        geometry = CacheGeometry.from_config(
            cfg,
            layers=num_layers,
            max_write=C4.row_tokens(C4.TP) if C4.enabled(nranks) else TMAX,
            draft_layers=cfg.num_nextn_predict_layers if speculative else 0,
        )

        if draft_tokens + 1 > geometry.max_pending_columns:
            raise ValueError(
                f"draft_tokens: a verify step writes at most {geometry.max_pending_columns} positions of a row "
                "(its pending-state slots)"
            )

        self._parent_capacity = parent_capacity

        barrier = None
        if native_ranks is not None and nranks > 1:
            barrier = native_ranks.barrier
        elif groups is not None and nranks > 1:
            # E731 IS ENABLED in this project's rule set, so this noqa is load-bearing. RUF100 called it
            # unused only because it was evaluated under a narrowed `--select`, where E731 is not
            # selected: a tool's verdict is relative to the configuration it ran under.
            barrier = lambda: ranks.barrier(groups.replica.handle)  # noqa: E731
        self._barrier = barrier
        self.geometry = geometry
        self.model = DeepSeekV41Gaudi(
            self.device, checkpoint, cfg, capacity=self._fit, max_seq_len=max_seq_len, rank=rank, nranks=nranks,
            layers=num_layers, engram=engram, barrier=barrier, log=log if rank == 0 else (lambda *_: None),
            dspark=speculative, defer_cache=True, engram_prewarm=engram_prewarm,
            media=media, max_batch_size=max_batch_size,
        )  # fmt: skip
        self.media = media
        self.checkpoint = str(checkpoint)  # the tower loads its weights from here, on first use
        self._tower = None  # built on the first image, so a text server never loads it
        self._prepared = {}  # media digest -> ImagePrompt, so a chunked prompt runs the tower once
        if barrier is not None:
            barrier()
        self.vocab_size = cfg.vocab_size
        self.executor = None  # the native executor, made at attach
        if not defer_cache:
            self.attach()

    # ------------------------------------------------------------------ the CP4 prefill
    def _forward_cp4(self, plan):
        """One CP4 round. The ordinary full-layer prefill path does not exist in this process.

        A round is ``4 * Tp`` global tokens split into rank-owned slices, run by ONE native program
        (``native.cp4_program``). The host's part is the round's tables -- the window and compressed masks, the
        positions, the linear-window store rows and the compressor store rows -- which are plain numpy arrays
        uploaded once, and the sampler over the round's compact logits.

        DECODE IS DELIBERATELY NOT A ROUND AND IS NOT REFUSED. CP4 is a prefill path; a decode step is a
        different phase with a different program, and it runs on the executor unchanged. The absence of a
        raise for a decode plan here is the design, not an oversight -- do not "fix" it into a refusal.
        """
        from resin._resin import ForwardOutput
        from resin_models_gaudi.common.sampling import plan_params
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        m = self.model
        if plan.phase != BatchPhase.PREFILL:
            # NOT A FALLBACK: a decode step is not a round. See the docstring.
            return self.executor.forward(plan)
        rows, starts, lengths = _cp4_plan(plan)
        # THE ROUND CANNOT SCORE THE PROMPT, and refuses before any device work: its head runs on
        # the owner's sampled column alone, so the per-position logits `prompt_logprobs` needs are
        # never computed. The HTTP layer refuses such a request up front (`supports_prompt_logprobs`
        # is False for a CP4 process); this is the second refusal, for a plan that reached the
        # runner some other way. It REFUSES BY ROW (`_cp4_refuse_rows`), because a bare exception
        # is fatal on a distributed step -- it would take every worker down exactly as the
        # quarantine it replaces did. It refuses EVERY row, which is correct only because a CP4
        # prefill plan has exactly one row: `prefill_rows_per_step = 1` (set in `attach`, enforced
        # by the Engine's `selected_cohort` in engine.rs). If a multi-row CP4 plan ever existed,
        # `range(rows)` would fail a plain survivor alongside the asking row -- the refusal would
        # have to name the asking rows only.
        # `needs_prompt_logprobs` is a pyo3 GETTER on the plan (an attribute, not a method), and a
        # plan object that does not carry it (a stub, another model's plan) is read as False.
        if bool(getattr(plan, "needs_prompt_logprobs", False)):
            _cp4_refuse_rows(
                plan,
                "prompt_logprobs are not available on the CP4 prefill: a round computes logits "
                "for its sampled column only, so the prompt cannot be scored. Omit "
                "prompt_logprobs, or serve with DEBUG_DISABLE_RESIN_DS41_CP4=1 for the ordinary "
                "full-layer path (debug only).",
                self.rank,
                range(rows),
            )
        if os.environ.get("RESIN_DS41_CP4_DEBUG"):
            print(
                f"[cp4plan] rank {self.rank} rows={rows} "
                + " ".join(f"(pos0={starts[r]}, n={lengths[r]})" for r in range(rows)),
                file=__import__("sys").stderr,
                flush=True,
            )
        # WHERE THIS PREFILL GOES, FROM ONE DERIVATION. `plan_route` calls `selected`/`plan_round` and
        # returns the round itself, so the decision, the reason and the round cannot disagree.
        #
        # THE GEOMETRY IS THE ROW'S: `C4.round_tps(m)` is every round width this process built (2,048-token
        # rounds at tp=512 and 4,096-token rounds at tp=1024), and `plan_route` picks per row the smallest one
        # whose round holds it. A 2,048-token prompt is therefore ONE unpadded tp=512 round and the rows of a
        # 20k prompt keep the 4,096-token round.
        #
        # TWO OF ITS THREE OUTCOMES ARE THE ORDINARY PATH AND NEITHER IS A FALLBACK:
        #   * SELECTION -- the row's prompt ends below `min_prompt` (2,048: `CP4_MIN_TOKENS` is the policy
        #     threshold), so the ordinary path is the cheaper one. That is a choice, and it is the whole of
        #     the < 2,048 rule (a prompt AT 2,048 is CP4's, as one unpadded tp=512 round).
        #   * AN ALLOWED TAIL -- a row shorter than `CP4_MIN_ROUND_TOKENS` (2,048) at the end of a long
        #     prompt. A round is a full round in SHAPE, so it costs what its geometry costs whatever the row's
        #     length (~0.9 s for a 4,096-token round, ~0.45 s for a 2,048-token one);
        #     the ordinary path serves the prefix-cache tail (256 tokens) in ~1.1 s of step wall (it has its
        #     own ~0.9 s fixed cost), so the tail floor is worth ~0.5 s a request. Below the round's window
        #     ring (176) a row cannot be padded at all. It reads the KV and the Engram Context the rounds
        #     before it wrote; the round publishes its 176 real rows into every rank's window ring for
        #     exactly that.
        # The third outcome is the one this whole change is about: a row that SHOULD have been a round and
        # was not. That was a silent delegation to a different implementation, and it raises.
        rnd, reason = C4.plan_route(C4.round_tps(m), m.nranks, TMAX, rows, starts, lengths)
        if reason is not None:
            _cp4_refuse(plan, reason, self.rank)
        if rnd is None:
            return self.executor.forward(plan)
        # A ROUND IS TAKEN (selection and an allowed tail returned above): count it before it runs, so a round
        # that later fails is still visible as one that was attempted.
        self.cp4_rounds += 1

        # AN ODD ROUND TAKES THE ROUND. It used to delegate to the ordinary path, because the ratio-2
        # compressor pairs consecutive positions and a round whose last real position is EVEN leaves a pending
        # token that the NEXT DECODE completes from the saved even position's KV and score. That record is now
        # written and carried:
        #   * `_cp4_upload_step_tables` names the owner's `pending_row` in `cmp_rows`, per ratio-2 owner, in
        #     the slice that holds the last real position, so `ds_cstate` stores the record;
        #   * the round's program emits `broadcast:compressor_state` after each ratio-2 KV source, carrying that
        #     one record from the rank that owns the position to every rank that will decode it.
        # The delegation was correct and slow, and it was ALSO what kept this mechanism unexecuted -- three
        # comments in this package disagreed about whether a broadcast was needed, impossible or harmful, and
        # none of them had ever been tested because nothing ever ran the path. Deleting the fallback is what
        # makes the mechanism testable, so the fallback does not come back: if an odd round breaks, it breaks
        # visibly instead of silently taking the slow road.
        self._cp4_bind_window_page(rnd, plan)
        if os.environ.get("RESIN_DS41_CP4_DEBUG"):
            # ZERO the three residual buffers before the round: a column a graph never writes then reads 0, and
            # a column that reads a non-zero value it never produced names a write that is MISSING rather than
            # a value that is wrong (the two are indistinguishable from a dump of uninitialised memory)
            for _n in ("x0", "x1", "x2"):
                m.device.memset32(m.cp4.buf[_n], 0, rnd.tp * 4 * m.d.hidden)
        # `RESIN_DS41_CP4_HOST_PROF`: the round's HOST phases, in ms, one line a round. The round's wall is
        # 1.63 s and its launches span 1.24 s, so ~0.39 s a round is host work between rounds -- and that host
        # time has four candidate homes: this program build (`_cp4_programs`, whose cache key carries
        # `start_pos`, so a 25-round request MISSES on every round), the step tables, the mask/position
        # tables, and the sampler's wait. Which one it is decides whether the fix is a cache, a batched
        # upload, or overlap. Off by default: the timers are `perf_counter` calls, ~1 us each.
        _hp = os.environ.get("RESIN_DS41_CP4_HOST_PROF") not in (None, "", "0")
        _t = {} if _hp else None

        def _mark(name: str) -> None:
            if _hp:
                _t[name] = time.perf_counter()

        _mark("a")
        program, upload, registers = self._cp4_programs(rnd)
        _mark("program")
        # WHICH ROWS SAMPLE: the Engine's `sampling_mask`, one flag a row. An intermediate prefill chunk does NOT
        # sample -- its token is discarded (`engine.rs::prepare_progress` keeps `sampled_tokens` only when
        # `scheduled.sample`, and `planning.rs` sets that only at the prompt's end) -- and all the Engine requires
        # of it is a non-empty one-token row (`validate_runner_output`). So a round with no sampled row skips the
        # head section -- the owner column's gather, the three broadcasts, `cp4/head`'s 331 MB weight read and the
        # vocabulary all-gather -- and the sampler with its `wait_stage` drain, and returns a placeholder token.
        # Every rank decides this from the plan, which is the same on every rank, so the collectives stay matched.
        sampled = [bool(v) for v in plan.sampling_mask]
        any_sampled = any(sampled)
        # the round's pinned staging set: the host builds and queues this round's tables while the PREVIOUS
        # round's kernels still run (`_cp4_pin_begin`)
        pin = self._cp4_pin_begin()
        self._cp4_upload_step_tables(rnd, plan, pin)
        _mark("step_tables")
        self._cp4_upload_tables(rnd, upload, pin)
        _mark("tables")
        self._cp4_pin_end(pin)
        # THE HEAD SECTION IS THE LAST ONE and the only thing that reads the round's last column, so skipping it
        # is passing every section but it. Indices, not names: `section_of` resolves a name by a linear scan of
        # the program's ~1000 sections, which for every section would be a scan of the whole program.
        sections = list(range(len(program.sections)))
        if not any_sampled:
            sections = [i for i, name in enumerate(program.sections) if name != "head"]
        # THE POOL'S PREFIX, arena -> pool, BEFORE the round's first attention reads it (B1).
        self._cp4_seed_pool(rnd, plan, upload, registers)
        # the next round's Engram gather runs on the pool while this round's kernels run (see the method)
        self._cp4_engram_prefetch(rnd, plan)
        self.executor.cp4_pass(program, upload, sections, "cp4 round", registers)
        _mark("submit")
        if any_sampled:
            # DEBUG (`RESIN_DS41_LOGIT_DUMP`): this round's head logits at the owner's column, a shard a rank.
            # Read only when the head ran (an unsampled round leaves `logits_all` holding the PREVIOUS round's
            # logits, which would look like a comparison against the wrong prompt).
            _ld = _logit_dump_path()
            if _ld:
                _la = m.device.d2h(m.logits_all, (m.d.vocab * m.nranks,), np.float32)
                np.save(
                    f"{_ld}.rank{self.rank}.npy",
                    _logit_column(_la, m.nranks, 1, m.d.vocab),
                )
        self._cp4_print_probe()
        if any_sampled and os.environ.get("RESIN_DS41_CP4_DEBUG"):
            # the dump reads the compact logits the head gathered, so with the head skipped it would print the
            # PREVIOUS round's logits as this one's
            self._cp4_debug(rnd)
        # DIAGNOSTIC ONLY, and guarded by the same env as the dump it feeds: the step's row identity, so
        # `dump_step` can say WHICH row the logits it prints belong to. Without it a dump that reads one row's
        # logits beside another row's sample looks exactly like a sampler defect.
        if os.environ.get("RESIN_DS41_HEAD_DEBUG"):
            m._last_seqs = [int(v) for v in plan.sequence_ids]
            m._last_starts = [int(v) for v in starts]
            m._last_rows = int(rows)
        _top_n = max((int(getattr(p, "top_logprobs", 0) or 0) for p in plan.sampling_params), default=0)
        params = plan_params(plan, m.d.vocab)
        if any_sampled and os.environ.get("RESIN_DS41_CP4_DEBUG"):
            print(
                f"[cp4smp] rank {self.rank} params row0 {np.asarray(params, np.float32)[0].tolist()}",
                file=__import__("sys").stderr,
                flush=True,
            )
        if any_sampled:
            try:
                tokens, lp, top_ids, top_lp = self.executor.cp4_sample(
                    np.asarray(params, np.float32).tolist(), rows
                )
            except Exception:
                # the sampler refused its own output: show what it was given and what it produced
                m.device.sync()
                first = np.asarray(m.device.d2h(m.logits_all, (8,), np.float32))
                staged = np.asarray(
                    m.device.d2h(m.sampled_buf, (16,), np.int32)
                )
                print(
                    f"[cp4smp-fail] rank {self.rank} logits_all[0:8] {first.tolist()} "
                    f"staged[0:16] {staged.tolist()}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
                raise
            if len(tokens) != rows:
                raise RuntimeError(f"the CP4 sampler returned {len(tokens)} tokens for {rows} rows")
        else:
            # NO ROW SAMPLES, so no head and no sampler: the Engine discards every one of these tokens and needs
            # only a non-empty row (`engine.rs::validate_runner_output`). A row's own last prompt token is a real
            # vocabulary token, so nothing downstream that reads it can be handed an out-of-vocabulary id.
            tokens = []
            for r in range(rows):
                end = int(plan.token_indptr[r + 1])
                tokens.append(
                    int(plan.token_ids[end - 1]) if end > int(plan.token_indptr[r]) else 0
                )
            lp, top_ids, top_lp = [], [], []
        # THE TOP-K EVIDENCE, printed BEFORE `ForwardOutput` is built: the Engine's
        # `validate_requested_logprobs` runs after this function returns, so a `top_logprobs > 0` request raises
        # there and this print is the only place the sampler's own top-k can be seen.
        # ZERO TRANSFERS: `top_ids`/`top_lp` are the arrays `cp4_sample` returned from the SAME `staged()` host
        # buffer the tokens came from, read after `wait_stage`. Nothing here reads the device again -- the first
        # version of this diagnostic d2h'd `m.sampled[...]` and the params table, which added three transfers to
        # a request that must add none.
        if any_sampled and os.environ.get("RESIN_DS41_HEAD_DEBUG"):
            from resin_models_gaudi.common.sampling import TOP_MAX
            from resin_models_gaudi.deepseek_v41.topk import row_counts

            _ti = np.asarray(top_ids, np.int32).reshape(TOP_MAX, rows).T
            _tl = np.asarray(top_lp, np.float32).reshape(TOP_MAX, rows).T
            _counts = row_counts(np.asarray(params), rows).tolist()
            print(
                f"[cp4top] rows {rows} seqs {[int(v) for v in plan.sequence_ids]} "
                f"starts {[int(v) for v in starts]} emitted {list(tokens)} "
                f"top_idx0 {_ti[0][:8].tolist()} top_lp0 {np.round(_tl[0][:8], 4).tolist()} "
                f"top1_is_emitted {bool(int(_ti[0][0]) == int(tokens[0]))} counts {_counts} "
                f"top_n {_top_n}",
                file=__import__("sys").stderr,
                flush=True,
            )
        _mark("sample")
        if _hp:
            print(
                f"[cp4hprof] rank {self.rank} start {rnd.start_pos} "
                f"program {1e3 * (_t['program'] - _t['a']):7.1f} ms  "
                f"step_tables {1e3 * (_t['step_tables'] - _t['program']):7.1f} ms  "
                f"tables {1e3 * (_t['tables'] - _t['step_tables']):7.1f} ms  "
                f"submit {1e3 * (_t['submit'] - _t['tables']):7.1f} ms  "
                f"sample {1e3 * (_t['sample'] - _t['submit']):7.1f} ms  "
                f"sampled {int(any_sampled)}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # RECORD THE ROUND'S TOKENS, exactly as the ordinary prefill does after its pass
        # (`gaudi_ds41.rs:2264` `self.seen(py, sequence, p, chunk)`). The record is what the Engram hash reads
        # for the tokens BEFORE a position, and it is also what `Context::before` restores from the window
        # blocks -- so without this the next step (a decode, or the ordinary tail row of a 4*Tp+1 prompt)
        # fails with "starts at position N after a block with no recorded tokens".
        # RECORDING A ROW IS ONE OPERATION: INSTALL ITS WINDOW MAPPING, THEN WRITE ITS TOKENS.
        # `Context::seen` writes its per-window-block tails only when `Context::before` has registered the
        # sequence's window mapping, and this path used to call `seen` alone -- so every CP4 round recorded its
        # tokens and left NO tails. Nothing failed at the time, because a CP4 round never reads a tail. The
        # failure needed a later request that resumed from that prefix onto the ORDINARY path, whose first
        # action is `before` -> `restore`, which reads the tail of the block before pos0: the 217,000-token warm
        # repeat resumed at 216,832 with a 168-token row (below MIN_ROUND_TOKENS, so ordinary) and died with
        # "starts at position 216832 after a block with no recorded tokens", while a 256-token resume at 20,000
        # stayed on CP4 and never read a tail -- which is why the bug looked 217k-specific.
        #
        # The mapping is the SAME one `_cp4_bind_window_page` builds: a row's window table is a SLIDING window
        # of pages, `block_table_start_indices[r]` is the first LOGICAL block it holds, and a block's id is
        # `geometry.window_block_id(slab, slot)` -- the id `Context::seen` keys its tails by.
        group = plan.cache_groups[0]
        geo = self.geometry
        for r in range(rows):
            sequence = int(plan.sequence_ids[r])
            start = int(starts[r])
            ids = [
                int(geo.window_block_id(int(group.block_slab_ids[j]), int(group.block_slotnums[j])))
                for j in range(int(group.block_indptr[r]), int(group.block_indptr[r + 1]))
            ]
            self._context.before(
                sequence, start, int(group.block_table_start_indices[r]), ids
            )
            row_tokens = [
                int(v) for v in plan.token_ids[plan.token_indptr[r] : plan.token_indptr[r + 1]]
            ]
            if row_tokens:
                self._context.seen(sequence, start, row_tokens)
        # the sampler writes its logprob output only when the row asks for it (parameter lane 6); with the flag
        # clear the staging slot holds whatever was there, so passing it would hand the Engine a garbage
        # "logprob" -- NaN on the first step, which is exactly what it refused
        wants = bool(getattr(plan, "needs_logprobs", False)) and bool(lp)
        if os.environ.get("RESIN_DS41_CP4_DEBUG"):
            print(
                f"[cp4smp] rank {self.rank} tokens {tokens} lp {lp} wants {wants}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # THE TOP-K FORWARD. `top_logprobs > 0` used to fail the Engine's validation above 8,192 tokens because
        # this path supplied none of the three `top_*` arrays, although the sampler writes them. They are the
        # arrays `cp4_sample` returns from the SAME `staged()` host buffer as the tokens -- so this adds NO
        # transfer: with `top_logprobs = 0` the block does nothing and the ForwardOutput below is byte-identical.
        top = {}
        if wants and rows and _top_n > 0:
            from resin_models_gaudi.common.sampling import TOP_MAX
            from resin_models_gaudi.deepseek_v41.topk import top_fields

            try:
                _idx = np.asarray(top_ids, np.int32).reshape(TOP_MAX, rows)
                _lp = np.asarray(top_lp, np.float32).reshape(TOP_MAX, rows)
                top = top_fields(
                    _idx, _lp, np.asarray(params), rows, _top_n, vocab=m.d.vocab, emitted=tokens
                )
            except Exception as error:  # noqa: BLE001 - a broken top list must be VISIBLE, never served
                # DO NOT FORWARD A LIST THAT FAILED ITS GUARD. Passing nothing lets the Engine raise its own
                # "runner did not return requested top logprobs", which is a loud, correct failure; passing a
                # list with `-1` cast to 4294967295 would be served as data.
                print(
                    f"[cp4top-fail] rank {self.rank} rows {rows} top_n {_top_n}: {error}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
                top = {}
        return ForwardOutput(
            token_ids=np.asarray(tokens, np.uint32),
            token_indptr=np.arange(rows + 1, dtype=np.uint32),
            logprobs=np.asarray(lp, np.float32) if wants else None,
            logprob_indptr=np.arange(rows + 1, dtype=np.uint32) if wants else None,
            **top,
        )

    def _cp4_debug(self, rnd) -> None:
        """Dump the head section's inputs and the compact logits after the round, gated on
        ``RESIN_DS41_CP4_DEBUG``: the first non-finite one names where a NaN logprob comes from."""
        m = self.model
        b = m.cp4.buf
        dev = m.device
        H, V = m.d.hidden, m.d.vocab
        print(
            f"[cp4dbg] rank {self.rank} round: tp={rnd.tp} start={rnd.start_pos} n_real={rnd.n_real} "
            f"slices={rnd.n_slices} owner=rank{rnd.owner.rank} local={rnd.owner.local} "
            f"slice={rnd.owner.slice}",
            file=__import__("sys").stderr,
            flush=True,
        )
        dev.sync()
        # THE PREFILL'S TOP FIVE, the quantity that decides the sampled token: `logits_all` is the round's
        # gathered compact logits (the whole vocabulary, rank-major), so this is directly comparable with the
        # ordinary arm's `[dump stepN] logits ... top5 ids [...]`. A different argmax here is a different
        # round, whatever the norms say.
        _all = np.asarray(dev.d2h(m.logits_all, (V * m.nranks,), np.float32))
        _top5 = np.argsort(_all)[-5:][::-1]
        # AND THIS RANK'S SHARD, because that is the quantity the ordinary arm's dump prints
        # (`[dump stepN] logits: norm ... top5 ids [...]` reads `self.logits`, (V_r,)), with `slice start` its
        # global offset. Comparing the GLOBAL top five against a SHARD top five compares different sets: a
        # shard's argmax need not be the global one, so the two only agree when no other shard wins.
        _shard = np.asarray(dev.d2h(m.logits, (V,), np.float32))
        _s5 = np.argsort(_shard)[-5:][::-1]
        _start = self.rank * V
        print(
            f"[cp4top] rank {self.rank} prefill global top5 ids {_top5.tolist()} "
            f"values {np.round(_all[_top5], 4).tolist()} norm {float(np.linalg.norm(_all)):.4f} | "
            f"shard (slice start {_start}) norm {float(np.linalg.norm(_shard)):.3f} "
            f"top5 ids {_s5.tolist()} global {[int(_start + t) for t in _s5]} "
            f"values {np.round(_shard[_s5], 3).tolist()}",
            file=__import__("sys").stderr,
            flush=True,
        )
        # THE HEAD'S THREE INPUTS, printed as VALUES and not only as norms: they are the only CP4-specific
        # quantities between the round's residual stream and the logits (the owner's column is broadcast, the
        # coefficient row is a strided gather, and the head runs on one column), so a wrong gather here is
        # "right magnitude, wrong mixing" -- a small norm shift with a different ranking, which is exactly the
        # symptom. Compare against the ordinary arm's `[parts]`/`[head-col]` at the SAME absolute column
        # (`RESIN_DS41_DUMP_COL=<the owner's global position>`), not at 1023.
        _hc = np.asarray(dev.d2h(b["head_c"], (24,), np.float32))
        _hx = np.asarray(dev.d2h(b["head_x"], (4 * H,), np.float32)).reshape(4, H)
        print(
            f"[cp4head] rank {self.rank} owner column (global {rnd.real_end - 1}): "
            f"c all24 {np.round(_hc, 6).tolist()} | "
            f"X stream norms {[round(float(np.linalg.norm(_hx[i])), 5) for i in range(4)]} "
            f"X head8 {np.round(_hx[0][:8], 6).tolist()}",
            file=__import__("sys").stderr,
            flush=True,
        )
        for name, count, shape in (
            ("head_x", 4 * H, (4, H)),
            ("head_p", H, (H,)),
            ("head_c", 24, (24,)),
            ("logits_all", V, (V,)),
            ("logits", V, (V,)),
        ):
            values = np.asarray(dev.d2h(b[name] if name in b else m.logits, (count,), np.float32))
            finite = np.isfinite(values)
            print(
                f"[cp4dbg] rank {self.rank} {name}: finite {int(finite.sum())}/{count} "
                f"absmax {float(np.abs(values[finite]).max()) if finite.any() else float('nan'):.4f} "
                f"norm {float(np.linalg.norm(values[finite])) if finite.any() else float('nan'):.4f}",
                file=__import__("sys").stderr,
                flush=True,
            )
        from resin_models_gaudi.deepseek_v41 import cp4 as _cp4

        if "emb" in m.w and "cap_emb_x" in b:
            # the owner's EMBEDDING ROW as the table holds it (bf16, a token's H values contiguous): the
            # ground truth the round's embed should have gathered
            tok = int(
                np.asarray(
                    dev.d2h(
                        b["cp4_tok"] + 4 * _cp4.R * rnd.owner.slice + 4 * (rnd.owner.local % _cp4.R),
                        (1,),
                        np.int32,
                    )
                )[0]
            )
            # the table is the FULL vocabulary on every rank (the fill writes the raw global id), so the row
            # for token t is column t. The old shard subtraction (`t - vocab_start`) read the wrong row on
            # every rank past 0 and was only right on rank 0, where vocab_start is 0.
            col = min(max(tok, 0), m.cfg.vocab_size - 1)
            row = np.asarray(dev.d2h(m.w["emb"] + 2 * H * col, (H,), np.uint16))
            values = (row.astype(np.uint32) << 16).view(np.float32)
            print(
                f"[cp4emb] rank {self.rank} table row for token {tok}: |e| "
                f"{float(np.linalg.norm(values)):.4f} head {np.round(values[:4], 6).tolist()}",
                flush=True,
            )
        if "cap_emb_x" in b and hasattr(rnd, "owner"):
            # the round's post-embed residual at the OWNER's column, head values, byte-comparable with the
            # ordinary arm's [pfemb] line at column 1023 (both are x1 at L0, i.e. the embed itself)
            _o = rnd.owner
            _col = (
                b["x1"]
                + 4 * 4 * H * (_o.local % _cp4.R)
                + 4 * 4 * H * _cp4.R * _o.slice
            )
            _head = np.asarray(dev.d2h(_col, (8,), np.float32))
            print(
                f"[cp4emb1023] rank {self.rank} x1 head {np.round(_head, 6).tolist()}",
                flush=True,
            )
        if "cap_emb0" in b:
            # the SAME two columns the [cap] series cannot give us: the embed's output and layer 0's attention
            # output at COLUMN 0 of slice 0 -- the token whose attention is non-finite
            for name, label in (("cap_emb0", "after embed"), ("cap_c0", "L0 attention out")):
                v = np.asarray(dev.d2h(b[name], (4 * H,), np.float32))
                bad = np.flatnonzero(~np.isfinite(v))
                print(
                    f"[cp4col0] rank {self.rank} {label} column 0: finite {int(np.isfinite(v).sum())}/{4 * H} "
                    f"norm {float(np.linalg.norm(v[np.isfinite(v)])):.4f} "
                    f"head {np.round(v[:4], 6).tolist()} bad {bad[:4].tolist()}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
        if "cap_emb_x" in b:
            ex = np.asarray(dev.d2h(b["cap_emb_x"], (4 * H,), np.float32))
            print(
                f"[cp4emb] rank {self.rank} after embed (owner's column): "
                f"|x0| {float(np.linalg.norm(ex)):.4f} head {np.round(ex[:4], 6).tolist()} "
                f"nonzero {int((ex != 0).sum())}/{4 * H} finite {bool(np.isfinite(ex).all())}",
                file=__import__("sys").stderr,
                flush=True,
            )
        if "cap_x0" in b:
            # the owner's column of each tensor, a layer, printed as norms: |x0|/|x1| are the residuals, |c|
            # the coefficients, |p_attn|/|p_ffn| the two partials the chain feeds forward, |o| the attention's
            # raw output, |stage| the linear staging's first page (the keys the owner's slice gathered), and
            # |p_attn0| slice 0's partial -- the reference the owner's slice is compared against
            rows = 4 * H

            def norm(values) -> float:
                return float(np.linalg.norm(values)) if values.size else 0.0

            for layer in range(m.n_layers):
                # the writer's stride is 4 bytes a float times the column's floats (4 * rows bytes), not
                # `rows`: the reader was 4x short, so every slot read the tail of another layer's column
                x0 = np.asarray(dev.d2h(b["cap_x0"] + 4 * rows * layer, (rows,), np.float32))
                x1 = np.asarray(dev.d2h(b["cap_x1"] + 4 * rows * layer, (rows,), np.float32))
                # NO coefficient column: the probe that wrote it is gone (a (T, 24) table's lanes are strided
                # by T, so a 24-float copy reads lane 0's tokens), so a reader here can only print stale bytes
                pa = np.asarray(dev.d2h(b["cap_pa"] + 4 * H * layer, (H,), np.float32))
                pf = np.asarray(dev.d2h(b["cap_pf"] + 4 * H * layer, (H,), np.float32))
                o = np.asarray(dev.d2h(b["cap_o"] + 4 * H * layer, (H,), np.float32))
                p0 = np.asarray(dev.d2h(b["cap_p0"] + 4 * H * layer, (H,), np.float32))
                # the staging is BYTES: read it as u8, not as floats
                # the WRITER's stride is `page * layer` (128 * 512 BYTES a slot), not 4x that: a 4x stride
                # read the slot of layer 4*layer, so layers 10 and up read past the last written slot and
                # printed a ZERO staging -- which is what "the window store stops at layer 10" was
                k = np.asarray(dev.d2h(b["cap_k"] + 128 * 512 * layer, (128 * 512,), np.uint8))
                q16 = np.asarray(
                    dev.d2h(
                        b["cap_q"] + 2 * m.d.heads * m.d.head_dim * layer,
                        (m.d.heads * m.d.head_dim,),
                        np.uint16,
                    )
                )
                q = (q16.astype(np.uint32) << 16).view(np.float32)
                xq = np.asarray(
                    dev.d2h(b["cap_xq"] + m.d.hidden * layer, (m.d.hidden,), np.uint8)
                )
                _at = 4 * 4 * H * layer
                c0 = np.asarray(dev.d2h(b["cap_x0c0"] + _at, (4 * H,), np.float32))
                c1 = np.asarray(dev.d2h(b["cap_x1c0"] + _at, (4 * H,), np.float32))
                f0 = np.asarray(dev.d2h(b["cap_pac0"] + 4 * H * layer, (H,), np.float32))
                f1 = np.asarray(dev.d2h(b["cap_pfc0"] + 4 * H * layer, (H,), np.float32))
                print(
                    f"[cap] rank {self.rank} L{layer}: |x0| {norm(x0):.4f} |x1| {norm(x1):.4f} "
                    f"|p_attn| {norm(pa):.4f} |p_ffn| {norm(pf):.4f} "
                    f"|o| {norm(o):.4f} |p_attn0| {norm(p0):.4f} "
                    f"|q| {norm(q):.4f} xq_nz {int((xq != 0).sum())}/{xq.size} "
                    f"stage_nz {int((k != 0).sum())} stage_head {k[:12].tolist()} "
                    f"col0 x0 {norm(c0):.4f} x1 {norm(c1):.4f} pa {norm(f0):.4f} pf {norm(f1):.4f} "
                    f"finite {bool(np.isfinite(x0).all() and np.isfinite(x1).all())}",
                    flush=True,
                )
        # the softmax's max and sum: a zero sum is "no visible keys", a nonzero one moves the fault to the
        # output stage
        _soft = m.d.heads * (512 // 8) * 8
        for name, count, dtype in (
            ("cap_ls", _soft, np.float32),
            ("cap_mx", _soft, np.float32),
        ):
            values = np.asarray(dev.d2h(b[name], (count,), dtype))
            print(
                f"[cp4dbg] rank {self.rank} {name}: nonzero {int((values != 0).sum())}/{count} "
                f"norm {float(np.linalg.norm(values)):.4f} "
                f"max {float(values.max()):.4f} min {float(values.min()):.4f}",
                flush=True,
            )
        # the combine's route lane in the KERNEL's order: lane 0's row for column t at t*4 bytes, and the
        # weight, cross-checked against moe_recv's band for the same column
        for name, count, dtype in (
            ("moe_identity", 64 * rnd.tp, np.int32),
            ("moe_one_w", 64 * rnd.tp, np.float32),
        ):
            flat = np.asarray(dev.d2h(b[name], (count,), dtype))
            lane0 = flat[0::64][:8]
            print(f"[cp4lane] rank {self.rank} {name} lane0[:8] {lane0.tolist()}", flush=True)
        # moe_recv is BF16 now (the reduce-scatter is bf16): read 8 codes and widen
        band = (np.asarray(dev.d2h(b["moe_recv"], (8,), np.uint16)).astype(np.uint32) << 16).view(np.float32)
        print(f"[cp4lane] rank {self.rank} moe_recv band[:8] {np.round(band, 4).tolist()}", flush=True)
        # the COMBINE's own tables: if these are wrong the combine writes garbage from sane inputs
        for name, count, dtype in (
            ("moe_one_c", 5120 * m.cfg.num_routed_experts, np.float32),
            ("moe_one_s", rnd.tp, np.float32),
            ("moe_identity", 64 * rnd.tp, np.int32),
            ("moe_one_w", 64 * rnd.tp, np.float32),
        ):
            values = np.asarray(dev.d2h(b[name], (count,), dtype))
            if dtype is np.int32:
                print(
                    f"[cp4tab] rank {self.rank} {name}: nonzero {int((values != 0).sum())}/{count} "
                    f"head {values[:8].tolist()} row1 {values[rnd.tp : rnd.tp + 4].tolist()}",
                    flush=True,
                )
            else:
                finite = values[np.isfinite(values)]
                print(
                    f"[cp4tab] rank {self.rank} {name}: nonzero {int((values != 0).sum())}/{count} "
                    f"nonfinite {int(count - finite.size)} "
                    f"absmax {float(np.abs(finite).max()) if finite.size else 0.0:.4f}",
                    flush=True,
                )
        # WHOLE-BUFFER scans: a column probe cannot tell "this column is bad" from "the path is dead", and
        # these are the buffers the compressed layers write, so the first non-finite index localizes the fault
        for name, count, dtype in (
            ("cp4_xq", rnd.tp * m.d.hidden, np.uint8),
            ("cp4_xs", rnd.tp, np.float32),
            ("p_attn0", 5120 * rnd.tp, np.float32),
            ("p_ffn0", 5120 * rnd.tp, np.float32),
            ("p_ffn1", 5120 * rnd.tp, np.float32),
        ):
            values = np.asarray(dev.d2h(b[name], (count,), dtype))
            if dtype is np.float32:
                bad = np.flatnonzero(~np.isfinite(values))
                print(
                    f"[cp4buf] rank {self.rank} {name}: nonzero {int((values != 0).sum())}/{count} "
                    f"nonfinite {int(bad.size)} first_bad {int(bad[0]) if bad.size else -1} "
                    f"finite_absmax {float(np.abs(values[np.isfinite(values)]).max()) if bad.size < count else 0.0:.4f}",
                    flush=True,
                )
            else:
                print(
                    f"[cp4buf] rank {self.rank} {name}: nonzero {int((values != 0).sum())}/{count}",
                    flush=True,
                )
        # the partials and the shared expert, WHOLE buffers: if these are zero everywhere, no column is special
        # and the graph that writes them is dead
        for name, count, dtype in (
            ("p_attn0", 5120 * rnd.tp, np.float32),
            ("p_ffn0", 5120 * rnd.tp, np.float32),
            ("p_ffn1", 5120 * rnd.tp, np.float32),
            ("q_all", m.d.heads * m.d.head_dim * rnd.tp, np.uint16),
            ("sh", 5120 * rnd.tp, np.uint16),
            ("moe_recv", 5120 * rnd.tp, np.uint16),  # bf16 since the reduce-scatter is bf16
            ("sh_s", rnd.tp, np.float32),
        ):
            raw = np.asarray(dev.d2h(b[name], (count,), dtype))
            values = (raw.astype(np.uint32) << 16).view(np.float32) if dtype is np.uint16 else raw
            finite = values[np.isfinite(values)]
            bad = int(count - finite.size)
            print(
                f"[cp4buf] rank {self.rank} {name}: nonzero {int((values != 0).sum())}/{count} "
                f"nonfinite {bad} "
                f"finite_absmax {float(np.abs(finite).max()) if finite.size else 0.0:.4f} "
                f"finite_norm {float(np.linalg.norm(finite)) if finite.size else 0.0:.4f}",
                flush=True,
            )
        # is x0/x1 zero EVERYWHERE, or only at the owner's column? The whole buffer's norm answers it. The
        # COLUMN indices of the non-finite entries say which tokens: a slice's first/last column is a seam
        # bug, a scattered set is a key/staging bug, every column is the graph itself
        for name in ("x0", "x1", "x2"):
            whole = np.asarray(dev.d2h(b[name], (4 * H * 1024,), np.float32))
            nz = int((whole != 0).sum())
            cols = np.unique(np.flatnonzero(~np.isfinite(whole)) // (4 * H))
            print(
                f"[cp4buf] rank {self.rank} {name}: nonzero {nz}/{4 * H * 1024} "
                f"norm {float(np.linalg.norm(whole)):.4f} badcols {cols.size} "
                f"first {cols[:8].tolist()}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # WHICH columns carry the residual's magnitude: the mean column norm and the five worst, so an
        # anomaly localised to a slice's first/last row is visible as the column INDICES, not a total norm
        for name in ("x0", "x1"):
            whole = np.asarray(dev.d2h(b[name], (4 * H * 1024,), np.float32)).reshape(1024, 4 * H)
            per = np.linalg.norm(np.nan_to_num(whole), axis=1)
            top = np.argsort(per)[-5:][::-1]
            print(
                f"[cp4col] rank {self.rank} {name}: mean column norm {float(per.mean()):.4f} "
                f"max {float(per.max()):.4f} at {top.tolist()} "
                f"values {np.round(per[top], 3).tolist()}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # THE ROUND'S LISTING at the owner's column: a compressed layer that selected nothing reads zeros
        # here and then attends over its window alone, which is a ~40% error on the partial with no NaN and
        # no complaint. The bands are the round's two slices, `INDEX_TOP` slots a column.
        from resin_models_gaudi.deepseek_v41 import cp4 as _L4

        # THE SLOT SOFTMAX'S STATISTICS at the owner's column, per layer: the max and sum the slot graph wrote
        # for layer 0 (and layer 1), from the per-layer copies. If these agree with the ordinary arm's `m1`/`l1`
        # at the same token, the two attentions see the same keys and scores and any output difference is the
        # output stage; if they differ, the keys or the scores differ.
        _s = rnd.owner.local % _L4.R
        for _l in (0, 1, 2):
            _mx = np.asarray(dev.d2h(b["cap_mx_l"] + 4 * m.cfg.num_attention_heads * _l,
                                    (m.cfg.num_attention_heads,), np.float32))
            _ls = np.asarray(dev.d2h(b["cap_ls_l"] + 4 * m.cfg.num_attention_heads * _l,
                                    (m.cfg.num_attention_heads,), np.float32))
            print(
                f"[cp4mx] rank {self.rank} L{_l} owner row {_s} (slot {_s // 64} lane {( _s % 64) * 64}): "
                f"mx[0:16] {np.round(_mx[:16], 4).tolist()} "
                f"mx min/max {float(_mx.min()):.4f}/{float(_mx.max()):.4f} | "
                f"ls[0:16] {np.round(_ls[:16], 4).tolist()} "
                f"ls min/max {float(_ls.min()):.4f}/{float(_ls.max()):.4f}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # THE STAGING PAGES THE OWNER'S WINDOW LIVES IN, per layer: keys 503..639 are 9 keys of page 3 and all
        # 128 of page 4, so both are captured and both are digested here. `sum` is over the bytes, so a page of
        # zeros and a page of another layer's keys are both visible at a glance.
        for _l in (0, 1):
            for _nm in ("cap_p3_l", "cap_p4_l"):
                _pg = np.asarray(
                    dev.d2h(b[_nm] + 129 * _L4.KV_ROW_BYTES * _l,
                            (129 * _L4.KV_ROW_BYTES,), np.uint8)
                )
                _lat = _pg[: 128 * _L4.KV_ROW_BYTES]
                _sc = _pg[128 * _L4.KV_ROW_BYTES :].view(np.float32)
                # THE BYTE IDENTITY of the page: the ordinary arm digests its arena page for the same
                # positions in `[winpg]`, so sha1 is what turns "both pages look plausible" into "these are
                # the same keys" or "they are not".
                print(
                    f"[cp4pg] rank {self.rank} L{_l} {_nm}: lat nonzero "
                    f"{int((_lat != 0).sum())}/{_lat.size} sum {int(_lat.astype(np.int64).sum())} "
                    f"sha1 {_hashlib.sha1(_pg.tobytes()).hexdigest()[:16]} "
                    f"head {_lat[:8].tolist()} last {_lat[-8:].tolist()} | "
                    f"scale finite {int(np.isfinite(_sc).sum())}/128 head {np.round(_sc[:4], 8).tolist()}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
        # THE RAW ATTENTION OUTPUT `o` AT THE OWNER'S COLUMN, PER LAYER. `o` precedes wo_a, which the
        # ordinary arm shards and the round does not, so it is the last quantity the two arms must agree on
        # exactly; a difference here is the softmax-output GEMM, a difference after it is the projection.
        for _l in (0, 1):
            _o = np.asarray(dev.d2h(b["cap_o_l"] + 4 * m.cfg.head_dim * _l,
                                    (m.cfg.head_dim,), np.float32))
            print(
                f"[cp4o_l] rank {self.rank} L{_l} owner row {_s}: |o| "
                f"{float(np.linalg.norm(_o)):.4f} absmax {float(np.abs(_o).max()):.4f} "
                f"head {np.round(_o[:6], 6).tolist()} "
                f"sha1 {_hashlib.sha1(_o.tobytes()).hexdigest()[:16]}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # GROUP 0's wo_a PRODUCT AT THE OWNER'S COLUMN, per layer. Group 0 is global heads 0..7 on both
        # arms and `o` is byte-identical there, so this block must agree exactly; a difference here is wo_a
        # (or the output rope), a difference only in `p_attn` is the concat / the second quantization / wo_b.
        for _l in (0, 1):
            _oa = np.asarray(dev.d2h(b["cap_ola0_l"] + 4 * m.cfg.o_lora_rank * _l,
                                    (m.cfg.o_lora_rank,), np.float32))
            print(
                f"[cp4ola] rank {self.rank} L{_l} owner row {_s}: |ola0| "
                f"{float(np.linalg.norm(_oa)):.6f} absmax {float(np.abs(_oa).max()):.6f} "
                f"head {np.round(_oa[:6], 6).tolist()} "
                f"sha1 {_hashlib.sha1(_oa.tobytes()).hexdigest()[:16]}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # THE TWO PARTIALS AT THE OWNER'S COLUMN, per layer, with their head lanes: the norms alone cannot tell
        # "a uniformly different projection" from "a few entries wrong", and the ordinary arm prints the same
        # two quantities in `[cap]`/`[winpa]`.
        for _l in (0, 1, 2):
            for _nm, _dst, _h in (
                ("p_attn", b["cap_pa"], m.d.hidden),
                ("p_ffn", b["cap_pf"], m.d.hidden),
            ):
                _v = np.asarray(dev.d2h(_dst + 4 * _h * _l, (_h,), np.float32))
                print(
                    f"[cp4part] rank {self.rank} L{_l} {_nm}: |{_nm}| "
                    f"{float(np.linalg.norm(_v)):.4f} absmax {float(np.abs(_v).max()):.6f} "
                    f"nz {int((_v != 0).sum())}/{_v.size} head {np.round(_v[:6], 6).tolist()} "
                    f"sha1 {_hashlib.sha1(_v.tobytes()).hexdigest()[:16]}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
        # THE BINDING READ (the `[embaddr]` method): for the routed recipe, what the persistent entry named
        # `cp4_dbg_hq`/`cp4_dbg_hsl` declares and what address `_op` bound to it. If those two disagree with the
        # buffer the capture reads, the kernel's write is landing on a different tensor.
        _p = getattr(self, "_cp4_last", None)
        if _p is not None:
            _rprog = _p[1].get("moe") or {}
            if 0 in _rprog:
                _op0 = _rprog[0]
                _bound = dict(zip(_op0.recipe.persistent, _op0.addresses.tolist()))
                for _nm in ("cp4_dbg_hq", "cp4_dbg_hsl", "cp4_moe_acc", "cp4_dbg_gidx"):
                    _t = _op0.recipe.persistent.get(_nm)
                    print(
                        f"[cp4bind] rank {self.rank} {_nm}: bound {_bound.get(_nm, -1):#x} "
                        f"declared {None if _t is None else (_t.shape, _t.nbytes)} "
                        f"buffer {b.get(_nm.replace('cp4_dbg_', 'dbg_').replace('cp4_', ''), -1):#x}",
                        file=__import__("sys").stderr, flush=True,
                    )
        # THE ROUTED GRAPH'S ASSIGNMENT, and the raw addresses of the shared expert's two buffers. `bm` is the
        # only record of which page row a (token, route) got: -1 there is a dropped route, and every route
        # present with the sum still short points at the product instead of the assignment.
        from resin_models_gaudi.glm5_3_flash.layers import paged_shape as _ps

        _psh, _Pp, _S = _ps(m.nranks * rnd.tp, m.cfg.num_experts_per_token,
                            m.cfg.num_routed_experts, min_ps=128)
        _bm = np.asarray(dev.d2h(b["dbg_bm"], (64 * m.nranks * rnd.tp,), np.int32)).reshape(
            64, m.nranks * rnd.tp
        )
        _gi = np.asarray(dev.d2h(b["dbg_gidx"], (_S,), np.int32))
        _live = int((_bm >= 0).sum())
        print(
            f"[cp4asg] rank {self.rank} psh {_psh} P {_Pp} S {_S}: bm live {_live}/{64 * m.nranks * rnd.tp} "
            f"gidx>=G {(int((_gi >= m.nranks * rnd.tp).sum()))}/{_S} gidx<0 {(int((_gi < 0).sum()))}/{_S} "
            f"gidx head {_gi[:8].tolist()}",
            file=__import__("sys").stderr, flush=True,
        )
        print(
            f"[cp4asg] rank {self.rank} sh addr {b['sh']:#x} (bf16, {2 * rnd.tp * m.d.hidden} B) "
            f"sh_s addr {b['sh_s']:#x} (f32, {4 * rnd.tp} B)",
            file=__import__("sys").stderr, flush=True,
        )
        _E = m.cfg.num_routed_experts
        # `cntm` is (E, 24) DIM-0-CONTIGUOUS: element (e, j) is at j*E + e, so the flat buffer reshapes to
        # (24, E) and the total is the sum over the members. Reshaped (E, 24) it read a transposed table --
        # which is how "expert 45 has zero routes" survived a reading.
        _cnt = np.asarray(dev.d2h(b["dbg_cntm"], (24 * _E,), np.int32)).reshape(24, _E)
        _tot = _cnt.sum(axis=0)
        _po = np.asarray(dev.d2h(b["dbg_po"], (_E,), np.int32))
        _pe = np.asarray(dev.d2h(b["dbg_pe"], (_Pp,), np.int32))
        _pg = -(-_tot // (1 << _psh))
        _need = int(_pg.sum())
        _hot = np.argsort(_tot)[::-1][:6]
        print(
            f"[cp4page] rank {self.rank} E {_E} P {_Pp} PS {1 << _psh}: pages needed {_need} of {_Pp} "
            f"({_need - _Pp:+d}), tot sum {int(_tot.sum())} max {int(_tot.max())} at {int(_hot[0])}, "
            f"po[45] {int(_po[45])} tot[45] {int(_tot[45])} pg[45] {int(_pg[45])} "
            f"lim[45] {int(min(_po[45] + _pg[45], _Pp))} | hot {[(int(e), int(_tot[e]), int(_pg[e])) for e in _hot]}",
            file=__import__("sys").stderr, flush=True,
        )
        _cap_col = rnd.owner.local % _L4.R + _L4.R  # this rank's slice 1, row 511 -> its own local column
        if os.environ.get("RESIN_DS41_CP4_SAVE"):
            # THE HOST ORACLE'S INPUTS for one token's routed contribution: the activation the experts
            # consumed (its fp8 codes and per-token scale), the six routes, and the card's own routed product.
            # `moe_x` is (H, G) FP8 dim-0-contiguous, `moe_xs` (G,) f32, `moe_recv` (H, tp) bf16.
            _H = m.d.hidden
            _G = m.nranks * rnd.tp
            # EVERY ONE OF THESE IS LAYER 0's, from the combine-section captures. They used to come straight
            # off `moe_x`/`moe_xs`/`moe_ids`/`moe_wts`/`moe_acc`, which are one buffer each and hold the LAST
            # layer's by the time the round ends -- comparing layer 39's activations and routes against layer
            # 0's weights and `hq` is why the host oracle's cos(hq) was ~0 for every expert.
            _tag = f"/tmp/cp4-build/or_rank{self.rank}"
            np.save(f"{_tag}_xq.npy",
                    np.asarray(dev.d2h(b["cap_moe_x"] + _H * _cap_col, (_H,), np.uint8)).copy())
            np.save(f"{_tag}_xs.npy",
                    np.asarray(dev.d2h(b["cap_moe_xs"] + 4 * _cap_col, (1,), np.float32)).copy())
            np.save(f"{_tag}_ids.npy",
                    np.asarray(dev.d2h(b["cap_moe_ids"] + 4 * 64 * _cap_col, (8,), np.int32)).copy())
            np.save(f"{_tag}_wts.npy",
                    np.asarray(dev.d2h(b["cap_moe_wts"] + 4 * 64 * _cap_col, (8,), np.float32)).copy())
            np.save(f"{_tag}_acc.npy",
                    np.asarray(dev.d2h(b["cap_moe_acc"] + 4 * _H * _cap_col, (_H,), np.float32)).copy())
            # the reduce-scattered product exists only on the OWNER rank, at the owner's LOCAL column: on rank r
            # `moe_recv[:, 1023]` is global token 1024*r + 1023, so only the owner's column is this token's
            if self.rank == rnd.owner.rank:
                _rr = np.asarray(
                    dev.d2h(b["moe_recv"] + 2 * _H * rnd.owner.local, (_H,), np.uint16)
                )
                np.save(f"{_tag}_recv.npy",
                        (np.asarray(_rr, np.uint32) << 16).view(np.float32).copy())
                print(f"[cpor] recv written by the owner (rank {self.rank}, local {rnd.owner.local})",
                      file=__import__("sys").stderr, flush=True)
            _bmc = np.asarray(dev.d2h(b["cap_bm0"] + 4 * 64 * _cap_col, (8,), np.int32))
            _wq = m.cfg.moe_intermediate_size // m.nranks
            _hq = np.asarray(dev.d2h(b["cap_hq"], (_wq * _S,), np.uint8)).reshape(_S, _wq)
            _hsl = np.asarray(dev.d2h(b["cap_hsl"], (_S,), np.float32))
            np.save("/tmp/cp4-build/or_hq.npy", np.stack([_hq[s] for s in _bmc[:6]]).copy())
            np.save("/tmp/cp4-build/or_hsl.npy", _hsl[_bmc[:6]].copy())
            np.save("/tmp/cp4-build/or_bm.npy", _bmc.copy())
            # THE GATHER'S ROW -> TOKEN MAPPING: `gidx[r] = t` says page row r holds token t, and the page
            # rows the assignment handed this token are `bm[k, col]`. If `gidx[bm[k, col]] != col` the
            # activation the experts consumed is another token's -- which is a different failure from a wrong
            # product and needs no host oracle to see.
            _allg = np.asarray(dev.d2h(b["cap_gidx0"], (_S,), np.int32))
            _rows = _bmc[:6]
            print(
                f"[cp4gi] rank {self.rank} col {_cap_col}: gidx at bm rows {_rows.tolist()} -> "
                f"{_allg[_rows].tolist()} (want {_cap_col})",
                file=__import__("sys").stderr, flush=True,
            )
            # THE SHARED EXPERT'S PRODUCT, READ DIRECTLY at the capture column -- not through the capture,
            # whose window kept mis-binding. `sh` is (H, tp) BF16 dim-0-contiguous, so a column is `H` values
            # at `2 * H * column`; `sh_s` is (1, tp) f32 at `4 * column`.
            _shb = np.asarray(dev.d2h(b["sh"] + 2 * _H * _cap_col, (_H,), np.uint16))
            # THE SHARED PRODUCT IS IN `even_odd_rows` ORDER (`fp8_gemm_bf16` writes tensor row j to output
            # row j and the loader row-permutes `sh_w2`'s rows); `ds_xsum` inverts that in its bf16 widening,
            # so `p_ffn` is natural while this raw read is not. Unpermuted, `routed + sh*shs` mixed two orders
            # and the probe reported cos +0.14 where the truth is +1.0.
            _raw = (_shb.astype(np.uint32) << 16).view(np.float32)
            _iv = np.argsort(
                __import__("resin_models_gaudi.deepseek_v41.weights", fromlist=["x"]).even_odd_rows(
                    m.d.hidden
                )
            )
            _shv = _raw[_iv]
            _shs = float(np.asarray(dev.d2h(b["sh_s"] + 4 * _cap_col, (1,), np.float32))[0])
            _rt = np.asarray(dev.d2h(b["moe_recv"] + 4 * _H * _cap_col, (_H,), np.float32))
            print(
                f"[cp4sh] rank {self.rank} col {_cap_col}: |sh| {float(np.linalg.norm(_shv)):.4f} "
                f"shs {_shs:.8g} |sh*shs| {float(abs(_shs) * np.linalg.norm(_shv)):.4f} "
                f"|routed| {float(np.linalg.norm(_rt)):.4f} "
                f"|routed+sh*shs| {float(np.linalg.norm(_rt + _shv * _shs)):.4f} "
                f"sh_head {np.round(_shv[:4], 6).tolist()}",
                file=__import__("sys").stderr, flush=True,
            )
            _allhq = np.asarray(dev.d2h(b["cap_hq"], (_wq * _S,), np.uint8))
            _allsl = np.asarray(dev.d2h(b["cap_hsl"], (_S,), np.float32))
            _live = np.flatnonzero(_allsl != 0)
            print(
                f"[cpohq] cap_hq nonzero {int((_allhq != 0).sum())}/{_allhq.size} "
                f"cap_hsl nonzero {int(_live.size)}/{_S} first live rows {_live[:6].tolist()} "
                f"| at bm rows {_bmc[:6].tolist()} hsl {np.round(_allsl[_bmc[:6]], 8).tolist()} "
                f"hq nonzero {[int((_allhq[_bmc[k] * _wq : (_bmc[k] + 1) * _wq] != 0).sum()) for k in range(6)]}",
                file=__import__("sys").stderr, flush=True,
            )
            print(f"[cpor] rank {self.rank} wrote the layer-0 oracle inputs for col {_cap_col} "
                  f"(H {_H}, G {_G}); hq slots "
                  f"{_bmc[:6].tolist()} scales {np.round(_hsl[_bmc[:6]], 8).tolist()}",
                  file=__import__("sys").stderr, flush=True)
        # `bm` is (64, T) DIM-0-CONTIGUOUS: a token's 64 lanes start at `64 * t`, not at `t`. Reading
        # `4 * column` printed token 15's lanes 63.. -- which is how "route 0 is dropped" survived a reading.
        _bcol = np.asarray(dev.d2h(b["dbg_bm"] + 4 * 64 * _cap_col, (8,), np.int32))
        _shs0 = np.asarray(dev.d2h(b["sh_s"], (4,), np.float32))
        _shs1 = np.asarray(dev.d2h(b["sh_s"] + 4 * _cap_col, (4,), np.float32))
        print(
            f"[cp4asg] rank {self.rank} col {_cap_col}: bm[:8] {_bcol.tolist()} "
            f"sh_s[0:4] {np.round(_shs0, 8).tolist()} sh_s[col:col+4] {np.round(_shs1, 8).tolist()}",
            file=__import__("sys").stderr, flush=True,
        )
        # THE ROUTE TABLES at the capture column: `cp4_ids`/`cp4_wts` are (64, tp) per rank, the router's top-K
        # with `route_scale` already in the weights. A routed product that is short with every expert valid and
        # the weights summing to the scaling factor is the tile loop; short with fewer routes than K, or with
        # weights that do not sum, is the router.
        for _l in (0, 1):
            _ids = np.asarray(dev.d2h(b["cp4_ids"] + 4 * 64 * _cap_col, (8,), np.int32))
            _wts = np.asarray(dev.d2h(b["cp4_wts"] + 4 * 64 * _cap_col, (8,), np.float32))
            print(
                f"[cp4route] rank {self.rank} L{_l} col {_cap_col}: ids {_ids.tolist()} "
                f"wts {np.round(_wts, 6).tolist()} sum {float(_wts.sum()):.6f} "
                f"nz {(int((_ids >= 0).sum()))}/8",
                file=__import__("sys").stderr,
                flush=True,
            )
        # THE COMBINE'S THREE TERMS at the CAPTURE column (rank r's own row 511 of slice 1 = global
        # r*1024 + 1023, the column the ordinary arm's `[cap]` reads): the reduce-scattered routed product,
        # the shared expert's product and its scale, and the combine's own output. A partial that is short
        # with the routed term short is the routed MoE; short with the routed term full is the combine.
        for _l in (0, 1):
            _rt = np.asarray(dev.d2h(b["cap_moe_l"] + 4 * m.d.hidden * _l,
                                     (m.d.hidden,), np.float32))
            _shb = np.asarray(dev.d2h(b["cap_sh_l"] + 8 * m.d.hidden * _l,
                                      (m.d.hidden,), np.uint16))
            # THE SHARED PRODUCT IS IN `even_odd_rows` ORDER (`fp8_gemm_bf16` writes tensor row j to output
            # row j and the loader row-permutes `sh_w2`'s rows); `ds_xsum` inverts that in its bf16 widening,
            # so `p_ffn` is natural while this raw read is not. Unpermuted, `routed + sh*shs` mixed two orders
            # and the probe reported cos +0.14 where the truth is +1.0.
            _raw = (_shb.astype(np.uint32) << 16).view(np.float32)
            _iv = np.argsort(
                __import__("resin_models_gaudi.deepseek_v41.weights", fromlist=["x"]).even_odd_rows(
                    m.d.hidden
                )
            )
            _shv = _raw[_iv]
            _shs = float(np.asarray(dev.d2h(b["cap_shs_l"] + 16 * _l, (1,), np.float32))[0])
            _pf = np.asarray(dev.d2h(b["cap_pf"] + 4 * m.d.hidden * _l,
                                     (m.d.hidden,), np.float32))
            # WHICH ROW ORDER DOES EACH TERM ARRIVE IN? A permutation leaves each term's norm intact and
            # destroys only the CROSS term, so a combine whose parts are all correct but misaligned reads as
            # "norms fine, sum short" -- exactly the L0 signature (|routed| 6.87, |sh*shs| 7.59, but
            # |p_ffn| 10.16 where the ordinary arm's same two terms give 11.47). All four alignments:
            _cands = {"nat/nat": (_rt, _shv), "nat/raw": (_rt, _raw),
                      "raw/nat": (_rt[_iv], _shv), "raw/raw": (_rt[_iv], _raw)}
            _cos = {k: float(_pf @ (r + s * _shs) /
                             (np.linalg.norm(_pf) * np.linalg.norm(r + s * _shs) + 1e-30))
                    for k, (r, s) in _cands.items()}
            print(
                f"[cp4align] rank {self.rank} L{_l} col {_cap_col}: "
                + " ".join(f"{k} {v:+.4f}" for k, v in _cos.items())
                + f" | cross(nn) {float(_rt @ _shv / (np.linalg.norm(_rt) * np.linalg.norm(_shv) + 1e-30)):+.4f}"
                + f" cross(oo) {float(_rt[_iv] @ _shv[_iv] / (np.linalg.norm(_rt) * np.linalg.norm(_shv) + 1e-30)):+.4f}",
                file=__import__("sys").stderr, flush=True,
            )
            print(
                f"[cp4ffn] rank {self.rank} L{_l} col {_cap_col}: |routed| "
                f"{float(np.linalg.norm(_rt)):.4f} |sh| {float(np.linalg.norm(_shv)):.4f} "
                f"shs {_shs:.6g} |sh*shs| {float(abs(_shs) * np.linalg.norm(_shv)):.4f} "
                f"|routed+sh*shs| {float(np.linalg.norm(_rt + _shv * _shs)):.4f} "
                f"|p_ffn| {float(np.linalg.norm(_pf)):.4f} "
                f"pf_head {np.round(_pf[:8], 6).tolist()} "
                f"rt_head {np.round(_rt[:8], 6).tolist()} "
                f"rt_eo_head "
                f"{np.round(_rt[__import__('resin_models_gaudi.deepseek_v41.weights', fromlist=['x']).even_odd_rows(m.d.hidden)][:8], 6).tolist()} "
                f"cos(p_ffn, routed+sh*shs) "
                f"{float(_pf @ (_rt + _shv * _shs) / (np.linalg.norm(_pf) * np.linalg.norm(_rt + _shv * _shs) + 1e-30)):+.4f} "
                f"head {np.round(_rt[:4], 6).tolist()}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # THE CONCATENATION ITSELF, per group, at the owner's column: a group whose o_lora block is dead makes
        # the partial short by sqrt(kept/total) with every other quantity (q, keys, scores, `o`) identical.
        for _l in (0, 1):
            _cg = np.asarray(
                dev.d2h(b["cap_cat_l"] + 4 * m.cfg.o_lora_rank * m.cfg.o_groups * _l,
                        (m.cfg.o_lora_rank * m.cfg.o_groups,), np.float32)
            ).reshape(m.cfg.o_groups, m.cfg.o_lora_rank)
            if _l == 0 and self.rank == 0 and os.environ.get("RESIN_DS41_CP4_SAVE"):
                # the host reference's inputs: the round's whole concatenation at the owner's column and the
                # partial the device computed from it, so a host product can say which of the two arms'
                # numbers is the correct one
                np.save("/tmp/cp4-build/cp4cat_L0.npy", _cg.reshape(-1).copy())
                _pv = np.asarray(
                    dev.d2h(b["cap_pa"], (m.d.hidden,), np.float32)
                )
                np.save("/tmp/cp4-build/cp4pa_L0.npy", _pv.copy())
                _kp = (-(-(m.cfg.o_lora_rank * m.cfg.o_groups) // 256) * 256)
                _q8 = np.asarray(dev.d2h(b["cap_q8_l"], (_kp,), np.uint8))
                np.save("/tmp/cp4-build/cp4q8_L0.npy", _q8.copy())
                _qs = float(
                    np.asarray(dev.d2h(b["cap_qs_l"] + 4 * _s, (1,), np.float32))[0]
                )
                np.save("/tmp/cp4-build/cp4qs_L0.npy", np.array([_qs], np.float32))
                print(f"[cp4save] q8 {_q8.shape} scale {_qs:.10g}", file=__import__("sys").stderr,
                      flush=True)
                print(f"[cp4save] wrote cp4cat_L0.npy and cp4pa_L0.npy ({_pv.size} floats)",
                      file=__import__("sys").stderr, flush=True)
            print(
                f"[cp4cat] rank {self.rank} L{_l} owner row {_s}: group norms "
                f"{[round(float(np.linalg.norm(_cg[_g])), 6) for _g in range(m.cfg.o_groups)]} "
                f"nz {[int((_cg[_g] != 0).sum()) for _g in range(m.cfg.o_groups)]}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # THE COEFFICIENT TABLES AT THE OWNER'S COLUMN, per layer: 24 lanes, lane-major, so lane j of column
        # `_s` is float `j * R + _s`. The ordinary arm's `[parts] c[...]` print reads ONE ping-pong buffer at
        # the END of the step (the last layer's), which is why no coefficient has ever been compared at layer
        # 0 -- the sub-layer whose post-mix consumes the first non-identity table the round writes.
        for _l in (0, 1):
            for _nm, _dst in (("c0_l", b["cap_c0_l"]), ("c1_l", b["cap_c1_l"])):
                _t = np.asarray(
                    dev.d2h(_dst + 4 * COEF_LANES * _L4.R * _l,
                            (COEF_LANES * _L4.R,), np.float32)
                ).reshape(COEF_LANES, _L4.R)
                _col = _t[:, _s]
                print(
                    f"[cp4coef] rank {self.rank} L{_l} {_nm} col {_s}: |c| "
                    f"{float(np.linalg.norm(_col)):.6f} lanes "
                    f"{np.round(_col, 6).tolist()}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
        # THE OWNER'S q, per layer, as the slot graph read it: bf16, `heads` of `head_dim` at the owner's
        # column. `cap_q` is a per-layer copy, so L0's is layer 0's own q and not the last layer's.
        for _l in (0, 1):
            _q = np.asarray(
                dev.d2h(b["cap_q"] + 2 * m.cfg.num_attention_heads * m.cfg.head_dim * _l,
                        (m.cfg.num_attention_heads * m.cfg.head_dim,), np.uint16)
            )
            _q = (_q.astype(np.uint32) << 16).view(np.float32)
            print(
                f"[cp4q] rank {self.rank} L{_l}: nz {int((_q != 0).sum())}/{_q.size} "
                f"absmax {float(np.abs(_q).max()):.6f} "
                f"head0[0:8] {np.round(_q[:8], 6).tolist()} "
                f"head0[448:456] {np.round(_q[448:456], 6).tolist()} "
                f"head1[0:8] {np.round(_q[m.cfg.head_dim:m.cfg.head_dim + 8], 6).tolist()} "
                f"sha1 {_hashlib.sha1(_q.astype(np.float32).tobytes()).hexdigest()[:16]}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # THE OWNER'S COLUMN THROUGH THE MoE, both sides of the reduce-scatter: `moe_acc`'s GLOBAL column
        # `real_end-1` (the MoE's own output, before the scatter) and `moe_recv`'s LOCAL column `owner.local`
        # (after it, summed over the ranks), each beside its predecessor as the control. A healthy column is
        # ~300 by the whole-buffer RMS (9754.7/sqrt(1024)); the owner's partial measured 25, i.e. ~the
        # shared-expert-only magnitude (~16), so one of these two reads should be the small one.
        if rnd.start_pos == 0 or True:
            _own = rnd.owner
            _g = rnd.real_end - 1
            _loc = _own.local
            for _name, _cols in (
                ("moe_acc", (_g - 1, _g)),
                ("moe_recv", (_loc - 1, _loc)),
            ):
                _vals = []
                for _c in _cols:
                    if _c < 0:
                        _vals.append(-1.0)
                        continue
                    _v = np.asarray(
                        dev.d2h(b[_name] + 4 * m.d.hidden * _c, (m.d.hidden,), np.float32)
                    )
                    _vals.append(float(np.linalg.norm(_v)))
                print(
                    f"[cp4moe] rank {self.rank} {_name} columns {_cols} (owner local {_loc}, global {_g}): "
                    f"norms {[round(v, 3) for v in _vals]}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
        # THE COMPRESSED-HISTORY SCATTER, verified: the arena's HISTORY block for the round's FIRST page must
        # hold, byte for byte, the pool's page 0 -- the page the prefill's listed gather reads (and which the
        # 8/8-at-40K result on the ordinary arm validated for the pool's layout). `comp_history_copies` sends
        # 97 contiguous rows (80 latent + 17 index, the same interleaving `ds_store_f4.c` writes and
        # `comp_store_rows` stages) from `slot*pool_bytes + p*PAIR_ROWS*512` to
        # `block_row(p*ratio*128//256) + owner_offset(owner) + PAIR_ROWS*(p % per_block)`; for the first owner
        # at ratio 2 that is page p to history block p's first row, so page 0 is `hist_block_rows(0)`.
        if getattr(m.cp4, "hist_block_rows", None) is not None and rnd.start_pos == 0:
            _rows = _L4.PAIR_ROWS
            _pool = np.asarray(dev.d2h(m.cp4.buf["comp_pool"], (_rows * _L4.KV_ROW_BYTES,), np.uint8))
            _dst = m.cp4.hist_block_rows(0)
            _arena = np.asarray(
                dev.d2h(m.arena + _dst * _L4.KV_ROW_BYTES, (_rows * _L4.KV_ROW_BYTES,), np.uint8)
            )
            _bad = int((_pool != _arena).sum())
            print(
                f"[cp4hist] rank {self.rank} page0 pool->arena row {_dst}: {_rows} rows, "
                f"{_bad} of {_rows * _L4.KV_ROW_BYTES} bytes differ | "
                f"pool head {_pool[:16].tolist()} arena head {_arena[:16].tolist()} | "
                f"pool scale row {np.asarray(dev.d2h(m.cp4.buf['comp_pool'] + 64 * _L4.KV_ROW_BYTES, (4,), np.uint8)).tolist()}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # THE COMPRESSED LISTING'S CONTENT, read with the KERNEL's own addressing: `ix_list` is declared
        # (INDEX_TOP, T) with dim0 contiguous, so the kernel's `int5 lc = {k, c}` is the flat word
        # `k + INDEX_TOP*c`; `row_ops` puts chunk `ci` at `4*INDEX_TOP*ci*cols` and `_ix_ops` puts slice `sl`
        # at `4*INDEX_TOP*T*sl`. The reader is VALIDATED against the memset sentinel: with PUBPROBE armed the
        # program poisons word 0 before the source layer's selection, and the kernel must overwrite it with its
        # no-keys marker for column 0 (vis 0 there), so word 0 reads -1 only if this reader is looking at the
        # word the kernel wrote.
        from resin_models_gaudi.deepseek_v41.model import Shape

        _top = 512  # INDEX_TOP: the listing's slots a column
        _cols = m.ix_cols(Shape(_L4.R, True))
        _nch = m.ix_col_chunks(Shape(_L4.R, True))
        _n = 2 * _nch * _top * _cols
        _il = np.asarray(dev.d2h(m.io["ix_list"], (_n,), np.int32))
        _ls = np.asarray(dev.d2h(m.io["ix_lslots"], (2 * _nch * 8 * _cols,), np.int32))
        print(
            f"[cp4list] rank {self.rank} layout: cols {_cols} chunks {_nch} words {_n} "
            f"word0 {int(_il[0])} (the memset sentinel, overwritten by the kernel for a vis-0 column)",
            file=__import__("sys").stderr,
            flush=True,
        )
        for _sl in range(rnd.n_slices):
            for _col in (0, _L4.R - 1):
                _ci, _within = divmod(_col, _cols)
                _at = ((_sl * _nch) + _ci) * _top * _cols + _within * _top
                _row = _il[_at : _at + _top]
                _rat = ((_sl * _nch) + _ci) * 8 * _cols + _within * 8
                _rec = _ls[_rat : _rat + 8]
                _vis = int(
                    np.asarray(
                        dev.d2h(m.cp4.buf["cp4_ix_vis2"] + 4 * (_sl * _L4.R + _col), (1,), np.int32)
                    )[0]
                )
                _live = _row[_row >= 0]
                print(
                    f"[cp4list] rank {self.rank} slice {_sl} column {_col} vis {_vis}: "
                    f"record {_rec.tolist()} | first8 {_row[:8].tolist()} at508 {_row[508:].tolist()} "
                    f"| live {int(_live.size)} ascending {bool(_live.size == 0 or np.all(np.diff(_live) >= 0))} "
                    f"max {int(_live.max()) if _live.size else -1}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
        # THE INDEX CHAIN'S INPUTS, read at the same place the chain reads them: `blk` (per query block: its
        # first position and the entries its last column sees) and `ix_vis` (per column: its visible entry
        # count), then the score slab's first words. The listing came back empty with the right bindings and
        # the right launch count, so the question is whether the chain's INPUTS are empty.
        for _name, _words in (("cp4_blk2", 8), ("cp4_ix_vis2", 8)):
            _addr = m.cp4.buf.get(_name)
            if _addr is None:
                continue
            for _sl in range(rnd.n_slices):
                _v = np.asarray(dev.d2h(_addr + 4 * _L4.R * _sl, (_words,), np.int32))
                print(
                    f"[cp4ixin] rank {self.rank} {_name} slice {_sl}: {_v.tolist()}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
        # THE SLOT GRAPH'S RAW ATTENTION OUTPUT at the owner's row, the fused path's `o1` counterpart: the
        # only implementation a CP4 round can use for its ratio-0 layers, so this is what decides "a different
        # implementation" from "a wrong one". Layout (D, heads*T) with D contiguous: a token's block is
        # `heads * D` floats at `row * heads * D`.
        _nh, _D = m.cfg.num_attention_heads, m.cfg.head_dim
        _orow = rnd.owner.local % _L4.R
        _o = np.asarray(
            dev.d2h(b["cap_slot_o"] + 4 * _nh * _D * _orow, (_nh * _D,), np.float32)
        )
        print(
            f"[cp4o] rank {self.rank} slot attention out at owner row {_orow}: |o| "
            f"{float(np.linalg.norm(_o)):.4f} head {np.round(_o[:6], 6).tolist()}",
            file=__import__("sys").stderr,
            flush=True,
        )
        # THE PUBLISHED WINDOW PAGE's row for the round's last position: the decode reads the last 128
        # positions out of it, so a page holding the wrong keys is "sane prefill, noisy decode"
        # what the seam's gather actually holds, in the owner's block and in rank 0's
        for _r in (0, rnd.owner.rank):
            _blk = np.asarray(
                dev.d2h(b["win_src"] + _r * _L4.SEAM_ROWS * _L4.KV_ROW_BYTES, (16,), np.uint8)
            )
            _tail = np.asarray(
                dev.d2h(
                    b["win_src"]
                    + _r * _L4.SEAM_ROWS * _L4.KV_ROW_BYTES
                    + 126 * _L4.KV_ROW_BYTES,
                    (16,),
                    np.uint8,
                )
            )
            print(
                f"[cp4src] rank {self.rank} win_src block {_r}: head {_blk.tolist()} row126 {_tail.tolist()}",
                file=__import__("sys").stderr,
                flush=True,
            )
        _pr = m.cp4.win_page_row(0, publish=True)
        if _pr is not None:
            _row = _pr + ((rnd.real_end - 1) % _L4.WINDOW)
            _lat = np.asarray(dev.d2h(m.arena + _row * _L4.KV_ROW_BYTES, (16,), np.uint8))
            _sc = np.asarray(
                dev.d2h(m.arena + (_pr + _L4.WINDOW) * _L4.KV_ROW_BYTES, (4,), np.float32)
            )
            print(
                f"[cp4win] rank {self.rank} published page row {_pr} pos {rnd.real_end - 1} "
                f"(row {_row}): latent head {_lat.tolist()} scale {float(_sc[0]):.8g}",
                file=__import__("sys").stderr,
                flush=True,
            )
        # the same columns for the partials, and the staging's SCALE row (page 1's row 128, one f32 a token):
        # an e8m0-style byte or a NaN here is what makes every key's logit NaN
        for name, rows in (("p_attn0", H), ("q_all", m.d.heads * m.d.head_dim)):
            count = rows * rnd.tp
            raw = np.asarray(dev.d2h(b[name], (count,), np.uint16 if name == "q_all" else np.float32))
            vals = (raw.astype(np.uint32) << 16).view(np.float32) if name == "q_all" else raw
            cols = np.unique(np.flatnonzero(~np.isfinite(vals)) // rows)
            print(
                f"[cp4buf] rank {self.rank} {name}: badcols {cols.size}/{rnd.tp} "
                f"first {cols[:8].tolist()}",
                file=__import__("sys").stderr,
                flush=True,
            )
        from resin_models_gaudi.deepseek_v41 import cp4 as _C4

        scale_row = np.asarray(
            dev.d2h(b["win_lin"] + (129 + 128) * _C4.KV_ROW_BYTES, (128,), np.float32)
        )
        latent = np.asarray(
            dev.d2h(b["win_lin"] + 129 * _C4.KV_ROW_BYTES, (16,), np.uint8)
        )
        print(
            f"[cp4stage] rank {self.rank} page1 scale row: finite {int(np.isfinite(scale_row).sum())}/128 "
            f"absmax {float(np.abs(scale_row[np.isfinite(scale_row)]).max()) if np.isfinite(scale_row).any() else 0.0:.6g} "
            f"head {np.round(scale_row[:6], 6).tolist()} latent head {latent.tolist()}",
            file=__import__("sys").stderr,
            flush=True,
        )
        # the owner's column: is the residual there finite at all, and is it the last real token's?
        owner = rnd.owner
        row = owner.local % 512
        base = b["x0"] + 4 * 4 * H * row + 4 * 4 * H * 512 * owner.slice
        x = np.asarray(dev.d2h(base, (4 * H,), np.float32))
        print(
            f"[cp4dbg] rank {self.rank} owner column (rank {owner.rank} slice {owner.slice} row {row}): "
            f"finite {int(np.isfinite(x).sum())}/{4 * H} norm {float(np.linalg.norm(x[np.isfinite(x)])):.4f}",
            file=__import__("sys").stderr,
            flush=True,
        )

    def _cp4_probe(self):
        """A pinned host buffer for one round's stream-ordered probes, or ``None`` when they are off.

        The probes are DOWNLOAD ops pushed INTO the round's program, so what they read is the device's state at
        exactly that point in the stream. That is the only honest instrument here: a host read during the BUILD
        (``cp4_program``) is before the round and shows the fresh buffers, and a read after the round cannot
        tell "the copy never happened" from "something overwrote it afterwards".

        Slots (16 bytes each), all for layer 0: ``0`` the staging's last page immediately after the seam's tail
        launch, ``1`` the staging's first stored page at the same point, ``2`` the last page again after the
        gather, ``3`` it again after the layer's last combine launch, ``4`` the publication's source just
        before its copy, ``5`` its destination just after.
        """
        if not os.environ.get("RESIN_DS41_CP4_PUBPROBE"):
            return None
        if getattr(self, "_cp4_probe_buf", None) is None:
            self._cp4_probe_buf = self.device.host_buffer((128,), np.uint8)
        return self._cp4_probe_buf

    def _cp4_print_probe(self) -> None:
        """Print the round's probe slots (see ``_cp4_probe``), after the stream has passed their downloads."""
        buf = getattr(self, "_cp4_probe_buf", None)
        if buf is None:
            return
        self.model.device.sync()
        names = (
            "staging_p4_after_tail_launch",
            "staging_p1_after_tail_launch",
            "staging_p4_after_gather",
            "staging_p4_after_combine",
            "publication_src",
            "publication_dst",
            "ix_list_after_memset",
            "ix_list_after_selection",
        )
        for i, name in enumerate(names):
            print(
                f"[cp4probe] rank {self.rank} L0 {name}: {buf[16 * i : 16 * (i + 1)].tolist()}",
                file=__import__("sys").stderr,
                flush=True,
            )

    def _cp4_bind_window_page(self, rnd, plan) -> None:
        """Bind the round's arena window pages: the prior page, the final publish page, and every real
        window page of this rank's slices (``win_page_rows``), from the Engine's block table.

        ``cp4.window_prior`` (rank 0's slice 0 of a continuation round), the round-ending publication, and
        the per-slice ``win_publish`` copies all address those pages, and only the block table knows where
        they are. A block's base row is
        ``slab_id * slab_rows + slotnum * window_block_rows`` (``gaudi_ds41.rs::blocks``), and layer ``L``'s
        page is ``base + layer_rows[L]`` (the fill's own arithmetic, ``ds41/mod.rs::fill``: ``win[c] + slot +
        offset``). Nothing is bound when the plan has no window group, and then a prior copy refuses by name.
        """
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        m = self.model
        # NO STALE MAPPING: a plan that fails to bind must not leave the previous request's history rows in
        # place, or the next round scatters into another request's blocks. Cleared before the try and in it.
        m.cp4.hist_block_rows = None
        m.cp4.win_page_rows = None
        try:
            group = plan.cache_groups[0]
            lo = int(group.block_indptr[0])
            hi = int(group.block_indptr[1])
            geo = self.geometry
            # A window block holds ONE PAGE of positions -- `PAGE_TOKENS` = 128 -- AND the row's table is a
            # SLIDING window of them: `block_table_start_indices[0]` is the first LOGICAL block the table holds
            # (34 of them at `sliding_window=128`, `max_write=4096`), so a position's row-relative index is
            # `pos // 128 - start`. The ordinary fill uses exactly this (`ds41/mod.rs:664`, `:727-728`:
            # `pg - rows.window_first[k]`). Dividing by the block's ROW count put every round in block 0;
            # using the global block as the row index put round 2's prior copy on logical 61 instead of 31.
            width = hi - lo
            start = int(group.block_table_start_indices[0])

            def page_row(pos: int) -> int:
                offset = pos // C4.WINDOW - start
                if not 0 <= offset < width:
                    raise ValueError(
                        f"window block {pos // C4.WINDOW} is outside this row's table "
                        f"({start} .. {start + width - 1})"
                    )
                j = lo + offset
                return int(group.block_slab_ids[j]) * geo.slab_rows + int(
                    group.block_slotnums[j]
                ) * geo.window_block_rows

            # the PRIOR page: the one holding `start_pos - 1` (rank 0's slice 0 reads it from the previous
            # round). A round at start_pos 0 has none.
            m.cp4.win_prior_row = (
                page_row(rnd.start_pos - 1) if rnd.start_pos > 0 else None
            )
            # and the PUBLISH page: the one holding this round's last real position
            m.cp4.win_pub_row = page_row(rnd.real_end - 1)
            # EVERY real window page of THIS rank's slices, so each slice's full pages can be published
            # right after its own attention (before the next slice overwrites `win_lin`). Without these,
            # decode step 1's 128-key window reads the unwritten page before `win_pub_row`.
            per_slice = C4.R // C4.WINDOW
            m.cp4.win_page_rows = tuple(
                page_row(rnd.start_pos + self.rank * rnd.tp + sl * C4.R + j * C4.WINDOW)
                if j * C4.WINDOW < rnd.slice_real(self.rank, sl)
                else 0
                for sl in range(rnd.n_slices)
                for j in range(per_slice)
            )
            # THE PENDING STATE'S BLOCK, for an odd round only. The last real position opens a ratio-2 group the
            # round cannot close; its record is what the next DECODE reads to complete that group. A BLOCK ID,
            # not `page_row`: `cache.state_row` indexes the pending state by `window_block_id`.
            def page_block(pos: int) -> int:
                offset = pos // C4.WINDOW - start
                if not 0 <= offset < width:
                    raise ValueError(
                        f"window block {pos // C4.WINDOW} is outside this row's table "
                        f"({start} .. {start + width - 1})"
                    )
                j = lo + offset
                return int(
                    geo.window_block_id(int(group.block_slab_ids[j]), int(group.block_slotnums[j]))
                )

            m.cp4.pending_block = page_block(rnd.real_end - 1) if rnd.n_real % 2 else None
            # and the HISTORY blocks, for the compressed-history scatter: block `b` of the row's table (the
            # index is the entry page's position over a 256-token block)
            hist = plan.cache_groups[1]
            h_lo, h_hi = int(hist.block_indptr[0]), int(hist.block_indptr[1])

            def _hist_row(block: int) -> int:
                # RAISE outside the row's table: clamping scatters every page past the plan's real entries
                # onto the last block, which is another owner's (or the next block's) data written into this
                # one -- the same class as the window page's clamp. A negative index is worse: it reaches
                # into the previous row's blocks.
                if not 0 <= block < h_hi - h_lo:
                    raise ValueError(
                        f"history block {block} is outside this row's table of {h_hi - h_lo} blocks"
                    )
                j = block + h_lo
                try:
                    slab, slot = int(hist.block_slab_ids[j]), int(hist.block_slotnums[j])
                except IndexError:
                    # a plan whose block arrays are shorter than its own `block_indptr` says. Name it here: a
                    # raw IndexError out of the program build says nothing about which table was short.
                    raise ValueError(
                        f"history block {block} is inside this row's table ({h_hi - h_lo} blocks) but the "
                        f"plan's block arrays hold {len(hist.block_slab_ids)} entries, not {j + 1}"
                    ) from None
                return slab * geo.slab_rows + slot * geo.history_block_rows

            m.cp4.hist_block_rows = _hist_row
            m.cp4.layer_rows = tuple(int(v) for v in m._layer_rows)
            if os.environ.get("RESIN_DS41_CP4_DEBUG"):
                print(
                    f"[cp4page] rank {self.rank} round pages: prior {m.cp4.win_prior_row} "
                    f"publish {m.cp4.win_pub_row} layer rows head {m.cp4.layer_rows[:4]}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
        except (AttributeError, IndexError, KeyError) as error:
            # NO window group in this plan: nothing to bind, and a prior copy refuses by name. A page OUTSIDE
            # the row's table is NOT this case -- `page_row` raises a ValueError that must surface here, because
            # turning it into a None row makes the failure appear later as a wrong-key read.
            m.cp4.win_prior_row = None
            m.cp4.win_pub_row = None
            m.cp4.win_page_rows = None
            m.cp4.pending_block = None
            if os.environ.get("RESIN_DS41_CP4_DEBUG"):
                print(
                    f"[cp4page] rank {self.rank}: no window page bound ({error})",
                    file=__import__("sys").stderr,
                    flush=True,
                )
            # A ROUND OF A COMPRESSED MODEL ALWAYS PUBLISHES ITS COMPRESSED PAGES INTO THE ARENA's HISTORY
            # BLOCKS (`cp4.history_copies`), so it needs the plan's history table. With the program warmed at
            # load (which emits the scatter copies) a round without one would run the scatter with the
            # R_HIST_BASE registers left at zero and write its pages over arena block 0 -- so refuse by name
            # instead of skipping it. (A model with no compressed layers has nothing to scatter.)
            if getattr(getattr(m, "geo", None), "owners", ()):
                raise RuntimeError(
                    f"CP4 round on rank {self.rank}: the round's window/history bind failed "
                    f"(the plan has {len(getattr(plan, 'cache_groups', ()))} cache group(s); a compressed "
                    f"model's round needs the window group cache_groups[0] and the history group "
                    f"cache_groups[1]), so the round cannot scatter its compressed pages into the arena's "
                    "HISTORY blocks: a decode or an ordinary tail row after this round would read zeros. "
                    f"The bind failed with: {error}"
                ) from error

    def _cp4_seed_pool(self, rnd, plan, upload, registers) -> None:
        """Make the round's compressed POOL hold this request's prefix pages, arena -> pool, before the round's
        attention reads it (the review's B1).

        THE ROUND READS ``comp_pool`` AT ABSOLUTE PAGE ROWS (``comp_tables``'s ``cmp_blocks`` ramp
        ``i * PAIR_ROWS``) and its own compression writes its pages there at ``start_pos/ratio/WINDOW + k``.
        Within one request the pool therefore accumulates round by round. TWO CASES LEAVE THE PREFIX MISSING:
          * a PREFIX-CACHE HIT: the prefix lives in the ARENA's HISTORY blocks -- that is what the cache
            restored -- and nothing ever copied them into the pool, so the round's compressed attention and its
            top-512 selection read zeros (fresh boot) or the PREVIOUS REQUEST's compressed KV;
          * TWO REQUESTS INTERLEAVED (a batch): the pool is ONE per card, so another request's rounds overwrite
            this request's pages.
        The 20k gate cannot see either (its two prompts share the first 20,434 tokens, so the pool's leftovers
        are the same tokens) and the ordinary arm is unaffected (it reads the arena's history blocks).

        ``cp4.pool_seed_copies`` is ``comp_history_copies`` reversed for the prefix's pages; it is emitted as its
        own small program BEFORE the round's whenever the pool does not already hold this request's pages. Per
        ROUND and not part of the cached round program on purpose: the descriptors name this round's
        ``start_pos`` and this plan's history blocks, and the round program is cached by a geometry key that
        does not carry them (a seed baked there would be reused by a later round or request -- the bug itself).
        """
        from resin._resin import GaudiProgram
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        m = self.model
        seq = int(plan.sequence_ids[0])
        # THE POOL HOLDS THIS REQUEST'S PAGES FROM ITS PREVIOUS ROUND ONLY IF THAT ROUND ENDED WHERE THIS ONE
        # STARTS.  The skip used to be keyed on the sequence id alone, which trusts the id: this engine never
        # reuses one (`engine.rs`: `next_request_id` is monotonic, refused at exhaustion), but a pool left by a
        # SKIPPED seed (flag 0) or by a round that did not finish must not be trusted either, and the pair
        # costs nothing.  The seed is idempotent, so a re-seed on a miss is always safe.
        same = (
            getattr(self, "_cp4_pool_seq", None) == seq
            and getattr(self, "_cp4_pool_end", None) == rnd.start_pos
        )
        _flag = os.environ.get("RESIN_DS41_CP4_POOL_SEED")
        _file = os.environ.get("RESIN_DS41_CP4_POOL_SEED_FILE")
        how = "seeded"
        if rnd.start_pos <= 0:
            # nothing before position 0: this request's own rounds write every page it reads
            self._cp4_pool_seq, self._cp4_pool_end = seq, rnd.real_end
            how = "no prefix (start_pos 0)"
        elif same:
            # this request's own earlier round wrote the prefix's pages (the pool accumulates within a request)
            self._cp4_pool_end = rnd.real_end
            how = "already held (same request's earlier round)"
        else:
            # DIAGNOSTIC ONLY (the negative control for the B1 fix): `RESIN_DS41_CP4_POOL_SEED=0`, or a flag FILE
            # (`RESIN_DS41_CP4_POOL_SEED_FILE`, whose content is read per round) skips the seed, so one process can
            # run the seeded and un-seeded arms of the same request back to back. The FILE exists because the
            # round runs on all four ranks and the driver only controls its own process's environment.
            if _file:
                try:
                    _flag = Path(_file).read_text().strip()
                except OSError:
                    _flag = None
            if _flag == "0":
                # `_cp4_pool_end = -1`: the pool does NOT hold this request's pages, so the next round of this
                # request must not take the skip above
                self._cp4_pool_seq, self._cp4_pool_end = seq, -1
                how = "SEED SKIPPED (flag 0): the pool holds the previous request's pages"
            else:
                block_rows = getattr(m.cp4, "hist_block_rows", None)
                if block_rows is None:
                    raise RuntimeError(
                        f"a CP4 round at start_pos {rnd.start_pos} has no history block table to seed its "
                        "compressed pool from: the prefix's compressed pages would be read as zeros or another "
                        "request's KV"
                    )
                seed = C4.pool_seed_copies(rnd, self.geometry, block_rows, m.cp4.buf["comp_pool_bytes"])
                if seed:
                    program = GaudiProgram(1)
                    program.section("cp4 pool seed")
                    program.copy_multi(
                        [m.arena + src * C4.KV_ROW_BYTES for src, _dst, _rows in seed],
                        [rows * C4.KV_ROW_BYTES for _src, _dst, rows in seed],
                        [m.cp4.buf["comp_pool"] + dst for _src, dst, _rows in seed],
                    )
                    program.finish()
                    self.executor.cp4_pass(program, upload, [0], "cp4 pool seed", registers)
                self._cp4_pool_seq, self._cp4_pool_end = seq, rnd.real_end
        # ONE DECISION LINE A RANK, when the probe's flag file is in play (or the byte check is on): the
        # followers are separate processes, so their own line is the only proof the flag reached them.  The
        # probe reads the boot log for it (`RESIN_CP4_POOL_PROBE_LOG`) before trusting a seed-off arm.
        if _file or os.environ.get("RESIN_DS41_CP4_POOL_VERIFY") not in (None, "", "0"):
            print(
                f"[cp4seed] rank {getattr(self, 'rank', '-')} start {rnd.start_pos} seq {seq} flag "
                f"{_flag if _flag is not None else '-'} file {_file or '-'} -> {how}",
                file=__import__("sys").stderr,
                flush=True,
            )
        if os.environ.get("RESIN_DS41_CP4_POOL_VERIFY") not in (None, "", "0"):
            self._cp4_pool_verify(rnd, how)

    def _cp4_pool_verify(self, rnd, how: str) -> None:
        """DIAGNOSTIC (`RESIN_DS41_CP4_POOL_VERIFY=1`): the pool's prefix pages vs the arena's HISTORY rows.

        THE MECHANISM CHECK FOR THE SEED THAT DOES NOT DEPEND ON THE SAMPLED TOKEN.  The 20k probe's token-level
        negative control could not see the difference: with the seed OFF on all four ranks (the pool dirty with
        another document's KV) `down_hit_off` still matched the reference, because the sampled column's top-512
        selection and the 4.7-10 nat argmax margins absorb the corrupted prefix keys.  This reads the bytes:
        with the seed ON every page here must equal the arena's HISTORY rows byte for byte, with it OFF (a
        dirty pool) they must differ.
        """
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        m = self.model
        block_rows = getattr(m.cp4, "hist_block_rows", None)
        if block_rows is None or rnd.start_pos <= 0:
            return
        m.device.sync()
        spots = C4.pool_verify_spots(rnd, self.geometry, block_rows, m.cp4.buf["comp_pool_bytes"])
        for slot, page, pool_off, arena_off, rows in spots:
            n = rows * C4.KV_ROW_BYTES
            pool = np.asarray(m.device.d2h(m.cp4.buf["comp_pool"] + pool_off, (n,), np.uint8))
            arena = np.asarray(m.device.d2h(m.arena + arena_off, (n,), np.uint8))
            bad = int((pool != arena).sum())
            print(
                f"[cp4seed] rank {self.rank} start {rnd.start_pos} {how} | owner_slot {slot} page {page}: "
                f"{bad} of {n} bytes differ from the arena | pool {pool[:8].tolist()} "
                f"arena {arena[:8].tolist()}",
                file=__import__("sys").stderr,
                flush=True,
            )

    def _cp4_registers(self, rnd, ix_groups) -> list[int]:
        """The round's CP4 register values (``cp4.R_*``), written before `cp4_pass`.

        The round's program is built ONCE per geometry/rank (``_cp4_programs``) and every per-round value is
        a `Scaled` operand over this register file: the arena window rows, the owner's column, the visible
        index groups, the history block rows and the pending state row.
        """
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        return C4.round_registers(self.model, rnd, self.rank, ix_groups)

    def _check_cp4_dyn(self, dyn, registers) -> None:
        """Check every dynamic (register) binding's resolved address fits its buffer.

        `_cp4_check_binds` guards the static bindings at build time; a dynamic binding's address is only known
        once the round's registers are, so the same guard runs here, per round, over the dynamic bindings the
        program carries (bisect over the sorted spans).

        THE SAME TEST IN NUMPY, NOT A PYTHON LOOP.  Measured with `[cp4hprof]` at 20k: the `program` phase (this
        guard, the register build and the dict lookup) was 16-46 ms of every round, and the loop over the
        binding list is the bulk of it.  The arrays are compiled once per program (keyed by the list object
        itself, kept alive by the cache) and the span table is the model's own `_span_cache`, so the check is
        a searchsorted over a few thousand entries: well under a millisecond, same bindings, same spans, same
        error.
        """
        m = self.model
        cache = self.__dict__.setdefault("_cp4_dyn_arrays", {})
        entry = cache.get(id(dyn))
        if entry is None or entry[0] is not dyn:
            sizes = self.__dict__.setdefault("_cp4_dyn_sizes", {})
            bases, regs, scales, nbytes, labels = [], [], [], [], []
            for recipe_name, name, (base, reg, scale) in dyn:
                key = (recipe_name, name)
                n = sizes.get(key)
                if n is None:
                    recipe = next((r for r in m.r.values() if r.name == recipe_name), None)
                    if recipe is None:
                        raise RuntimeError(
                            f"CP4 round: dynamic binding names recipe {recipe_name!r}, which the model does "
                            "not hold: the recipe-name key is wrong and the binding would go unchecked"
                        )
                    tensor = recipe.persistent.get(name)
                    if tensor is None:
                        raise RuntimeError(
                            f"CP4 round: dynamic binding {name!r} is not a persistent tensor of {recipe_name}"
                        )
                    n = tensor.nbytes
                    sizes[key] = n
                bases.append(base)
                regs.append(reg)
                scales.append(scale)
                nbytes.append(n)
                labels.append(f"{recipe_name}: {name}")
            entry = (
                dyn,
                np.asarray(bases, np.int64),
                np.asarray(regs, np.int64),
                np.asarray(scales, np.int64),
                np.asarray(nbytes, np.int64),
                labels,
            )
            cache[id(dyn)] = entry
        _, bases, regs, scales, nbytes, labels = entry
        if not len(bases) or not m._span_table():
            return
        _, merged, starts = m._span_cache
        reg_arr = np.asarray(registers, np.int64)
        addr = bases + reg_arr[regs] * scales
        starts_arr = np.asarray(starts, np.int64)
        stops_arr = np.asarray([s[1] for s in merged], np.int64)
        i = np.searchsorted(starts_arr, addr, side="right") - 1
        at = np.maximum(i, 0)
        stop = stops_arr[at]
        inside = (i >= 0) & (addr < stop)
        bad = inside & (nbytes > 0) & (addr + nbytes > stop)
        if bad.any():
            j = int(np.flatnonzero(bad)[0])
            raise RuntimeError(
                f"CP4 round: {labels[j]} resolves to {int(addr[j]):#x} + {int(nbytes[j])} bytes past the "
                f"buffer at {int(starts_arr[at[j]]):#x}..{int(stop[j]):#x} (register {int(regs[j])} = "
                f"{int(reg_arr[regs[j]])})"
            )

    def _cp4_programs(self, rnd):
        """The round's program, upload program and register values -- the program built ONCE per geometry.

        THE KEY IS THE GEOMETRY, not the round's identity: `(tp, n_real, min(start_pos, 128), owner.rank)`
        (with `start_pos % 128 == 0`, which `comp_seam` enforces, so the round's shape depends only on those).
        Everything that varies per round -- the arena window rows, the history block rows, the seam
        destination, the owner's column, the visible index groups, the pending state row, the tail slice --
        is a `Scaled` operand over the CP4 register file (``cp4.R_*``, written per round by
        ``_cp4_registers``), so a full round of a request reuses one program instead of rebuilding 2144 ops
        (~1 s) every round. The key keeps what changes the program's SHAPE: `n_real` (a padded round's
        publication/scatter lengths), `start_pos == 0` (no prior window copy) and the owner rank (the
        broadcast roots).
        """
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        m = self.model
        key = _cp4_program_key(rnd)
        if key not in self._cp4_upload_programs:
            if len(self._cp4_upload_programs) >= _CP4_PROGRAMS:
                # a BOUND, not a leak: a 512k context is 128 rounds a request
                self._cp4_upload_programs.pop(next(iter(self._cp4_upload_programs)))
            self._cp4_build_program(rnd)
        program, upload, dyn = self._cp4_upload_programs[key]
        ix_groups = C4.visible_groups(m, rnd)
        registers = self._cp4_registers(rnd, ix_groups)
        self._check_cp4_dyn(dyn, registers)
        return program, upload, registers

    def _cp4_build_program(self, rnd) -> None:
        """Build and cache the round's native program and upload program under its geometry key.

        The program build walks ~1,200 launches and 160 batched copies in Python (~30 ms a geometry); it is
        cached by `_cp4_program_key` and warmed at load by `_cp4_warm`, so the first round of a process does
        not pay it on the request's wall.
        """
        from resin._resin import GaudiProgram
        from resin_models_gaudi.deepseek_v41 import native as N

        key = _cp4_program_key(rnd)
        try:
            program, dyn = N.cp4_program(self, rnd)
        finally:
            self.model._cp4_dyn = None
        upload = GaudiProgram(1)
        upload.section("cp4 tables")
        upload.finish()
        self._cp4_upload_programs[key] = (program, upload, dyn)

    def _cp4_pin_inventory(self, rnd) -> dict[str, int]:
        """Every pinned host staging buffer a round of this geometry uploads: name -> bytes.

        MIRRORS the three upload paths (`_cp4_upload_step_tables`, `_cp4_upload_tables`, `_cp4_engram_start`):
        the pinned sets are allocated on first use, so warming them at load needs the same names and sizes.
        A host test drives the real upload methods and compares their names and sizes against this dict, so a
        new table cannot be added to one side only.
        """
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        m = self.model
        R = C4.R
        nsl = rnd.n_slices
        pages = m.pages
        out: dict[str, int] = {
            "win_slots": 4 * 64 * nsl,
            "owner_col": 4,
            "win_pages": 4 * pages * nsl,
            "wslots": 4 * 8 * R * nsl,
        }
        for sl in range(nsl):
            out[f"cp4_tok.{sl}"] = 4 * R
            for r in (0, 1):
                out[f"cp4_cs{r}.{sl}"] = 4 * 128 * R
                out[f"cp4_cs{r}_inv.{sl}"] = 4 * 128 * R
            out[f"cp4_cs_g1.{sl}"] = 4 * 128 * R
            out[f"cp4_cs_g2.{sl}"] = 4 * 128 * (R // 2)
            out[f"cp4_cmp_groups.{sl}"] = 4 * 4 * (R // 2)
            for oi in range(len(m.geo.pending_owners)):
                out[f"cp4_cmp_rows.{sl}.{oi}"] = 4 * R
            out[f"cp4_meta.{sl}"] = 4 * 8
            out[f"stage_rows.{sl}"] = 4 * 8 * R
            for r in (1, 2):
                out[f"comp_store_r{r}.{sl}"] = 4 * 8 * (R // r)
        for r in (1, 2):
            out[f"ix_ix_vis{r}"] = 4 * R * nsl
            out[f"ix_ix_visb{r}"] = 4 * R * nsl
            out[f"ix_ix_visc{r}"] = 4 * R * nsl
            out[f"ix_blk{r}"] = 4 * 2 * R * nsl
            out[f"ix_cmp_blocks{r}"] = 4 * pages * R * nsl
        layers = getattr(m, "_cp4_eg_layers", ())
        if layers:
            h = m._engram_hash()
            keep = h.multipliers.shape[1] - 1
            width = keep * m.cfg.engram_n_heads
            nbytes = 4 * 256 * width * R
            for sl in range(nsl):
                for e in range(len(layers)):
                    out[f"cp4_eg_emb.{sl}.{e}"] = nbytes
        return out

    def _cp4_warm(self) -> None:
        """Build the CP4 round's native programs and pinned host staging sets at load, not on the first request.

        MEASURED (`RESIN_DS41_CP4_HOST_PROF`, 2k prefill): the first round of a process paid `program` 10-31 ms
        (the `N.cp4_program` walk of ~1,200 launches, a cache miss) and `step_tables` 49-68 ms, whose
        `index_build` term is the `synHostMalloc` of the fresh pinned set (~42 MB of Engram + index tables: the
        index tables themselves build in ~1.5 ms at tp=512). Warming both at the end of `attach` moves ~40-50 ms
        out of the first request's wall (a single-round prompt like a 2k prefill has no later round to amortise
        it). The geometries are the process's `cp4_round_tps` at their FULL round length from start 0 -- the
        shape a full prompt takes (tp=512: n_real 2,048; tp=1024: n_real 4,096); a padded round keeps its own
        geometry key and builds on demand. Host cost of the pinned warm: both sets for every geometry (the
        Engram tables dominate: ~42 MB a set at tp=1024, ~21 MB at tp=512 -> ~168 MB of pinned host memory).

        The placeholders below (`win_pub_row`, `hist_block_rows`, `layer_rows`) are what `_cp4_geometry` reads
        to decide whether a round EMITS its publication and history-scatter copies: a real round binds them in
        `_cp4_bind_window_page` before its program is looked up, so the warmed program must be the one a bound
        round gets (a host test pins the warmed and cold programs' publish/hist_publish lists equal). The
        history binding is now REQUIRED for a round of a model with compressed layers -- `_cp4_bind_window_page`
        raises without it -- so a warmed program can never run with the scatter registers left at zero.
        """
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        m = self.model
        cp4 = m.cp4
        saved = (
            cp4.win_pub_row,
            cp4.hist_block_rows if hasattr(cp4, "hist_block_rows") else None,
            cp4.layer_rows,
            cp4.win_page_rows,
        )
        cp4.win_pub_row = 0
        cp4.hist_block_rows = lambda block: 0  # noqa: E731 - placeholder: only the presence is read
        cp4.layer_rows = tuple(int(v) for v in m._layer_rows)
        cp4.win_page_rows = ()
        try:
            for tp in m.cp4_round_tps:
                rnd = C4.Round(tp, 0, C4.row_tokens(tp, m.nranks), m.nranks)
                self._cp4_pin_warm(rnd)
                self._cp4_build_program(rnd)
        finally:
            cp4.win_pub_row, cp4.hist_block_rows, cp4.layer_rows, cp4.win_page_rows = saved

    def _cp4_pin_warm(self, rnd) -> None:
        """Allocate both pinned staging sets for ``rnd``'s geometry (see `_cp4_pin_inventory`)."""
        inventory = self._cp4_pin_inventory(rnd)
        for k in range(_CP4_PIN_SETS):
            for name, nbytes in inventory.items():
                self._cp4_pin_buffer(k, name, nbytes)

    def _cp4_pin_begin(self) -> int:
        """This round's pinned host staging set, ready to be written.

        The round's tables are ~86 MB (step tables ~3 MB, the index tables ~33 MB, the Engram tables ~50 MB, the
        slot tables ~3 MB) and were uploaded with blocking `h2d`, which WAITS FOR THE STREAM: `rg_h2d` waits on
        its last chunk's event, and an event completes when everything ahead of it on the stream does -- so the
        host could not build or copy the next round's tables until the previous round's device work was done, and
        the ~0.3 s of host table work sat BESIDE the ~1.08 s device half instead of behind it. `h2d_async` copies
        straight from pinned memory ON THE STREAM, so round N+1's tables are ordered after round N's kernels and
        before round N+1's, and the host does not wait for either.

        The one thing an asynchronous copy needs is a host buffer that is not rewritten while its copy is still
        in flight, so the pinned buffers are DOUBLE-BUFFERED (`_CP4_PIN_SETS`): a set is waited on before it is
        refilled, and its event is recorded after its last copy (`_cp4_pin_end`). With two sets that wait is for
        the round BEFORE the previous one, whose copies landed before that round's kernels started -- so it is a
        query, not a stall.
        """
        k = self._cp4_pin_turn
        self._cp4_pin_turn = (k + 1) % _CP4_PIN_SETS
        if self._cp4_pin_pending[k]:
            self.model.device.wait(self._cp4_pin_events + k)
            self._cp4_pin_pending[k] = False
        return k

    def _cp4_pin_end(self, k: int) -> None:
        """Close staging set ``k``: its event completes when its copies have landed, and then it is free."""
        self.model.device.record(self._cp4_pin_events + k)
        self._cp4_pin_pending[k] = True

    def _cp4_pin_buffer(self, k: int, name: str, nbytes: int):
        """Set ``k``'s pinned host buffer ``name``, sized on first use (so a fixed geometry allocates once).

        Returned so a producer can fill it IN PLACE (`_cp4_engram_begin` gathers the Engram rows straight into
        it): the copy `_cp4_send` makes into the same buffer is then skipped, along with the intermediate array.
        """
        pins = self._cp4_pin_sets[k]
        buf = pins.get(name)
        if buf is None or buf.nbytes < nbytes:
            buf = self.model.device.host_buffer(nbytes, np.uint8)
            pins[name] = buf
        return buf

    def _cp4_send_buffer(self, k: int, name: str, address: int, nbytes: int) -> None:
        """Queue the copy of a buffer whose contents were already written in place."""
        if not nbytes:
            return
        self.model.device.h2d_async(address, self._cp4_pin_sets[k][name][:nbytes])

    def _cp4_send(self, k: int, name: str, address: int, array) -> None:
        """Stage ``array`` in set ``k``'s pinned buffer ``name`` and queue its copy on the stream.

        ``name`` is the table's identity within a round, so the buffer is reused by the round after next rather
        than allocated again; it is sized on first use, which for a fixed geometry happens once. The copy is
        asynchronous and reads pinned host memory, so the array itself is released as soon as it has been
        memcpy'd -- nothing keeps a round's arrays alive any more.
        """
        data = np.ascontiguousarray(array)
        nbytes = data.nbytes
        if not nbytes:
            return
        buf = self._cp4_pin_buffer(k, name, nbytes)
        buf[:nbytes].view(data.dtype)[:] = data.reshape(-1)
        self._cp4_send_buffer(k, name, address, nbytes)

    def _cp4_upload_tables(self, rnd, upload, pin: int) -> None:
        """Upload the round's host tables, then run the upload program (one section, no launch)."""

        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        m = self.model
        # THE INDEX TABLES ARE NOT HERE: they are step tables and `_cp4_upload_step_tables` writes them, once,
        # from `cp4.index_tables` (see that method). `Cp4.slots` returns the slot table, the owner column and
        # the staging/compressor store rows; `cp4.stream_tables` the bounded attention stream's per-slice
        # window tables (`win_pages`, `wslots`) that `cp4/out_tile` gathers through.
        tables = {
            **m.cp4.slots(rnd, self.rank, m.cfg.num_attention_heads),
            **C4.stream_tables(rnd, self.rank, m.pages),
        }
        for name, values in tables.items():
            address = self._cp4_table_address(name, rnd)
            if address is None:
                continue
            array = np.ascontiguousarray(values, np.int32)
            if os.environ.get("RESIN_DS41_CP4_DEBUG") and (
                name.startswith("stage_rows.") or name == "win_slots"
            ):
                print(
                    f"[cp4tab] rank {self.rank} {name} -> {address:#x} "
                    f"n={array.size} real={int((array != -1).sum())} "
                    + (
                        # EVERY slice's table, because the fields differ per slice (qpos0, klen and kmin are
                        # the slice's own) and the round's slices are 64 i32 apart: a print of slice 0 alone
                        # says nothing about the slice a mismatching column lives in.
                        " ".join(
                            f"sl{_i}[qpos0={array[64 * _i + 16:64 * _i + 24].tolist()} "
                            f"klen={array[64 * _i + 32:64 * _i + 40].tolist()} "
                            f"kmin={array[64 * _i + 48:64 * _i + 56].tolist()} "
                            f"W={array[64 * _i + 56:64 * _i + 64].tolist()}]"
                            for _i in range(array.size // 64)
                        )
                        if name == "win_slots"
                        else f"head={array[:16].tolist()}"
                    ),
                    flush=True,
                )
            self._cp4_send(pin, name, address, array)

    def _cp4_upload_step_tables(self, rnd, plan, pin: int) -> None:
        """The round's per-slice STEP tables: the tokens, the rotary tables (both ratios, and their inverses),
        ``meta`` and the round's own INDEX tables.

        The ordinary path's ``Ds41Fill`` writes these for a plan row, and its step tables are ``TMAX`` wide --
        a round is ``4 * Tp`` tokens -- so a round cannot use them: without this the embed read the PREVIOUS
        step's token ids and the rotary tables were at the previous step's positions, which is why every layer
        of the round produced nothing that depended on the prompt.
        """
        from resin_models_gaudi.deepseek_v41 import cp4 as C4
        from resin_models_gaudi.deepseek_v41.model import Shape

        m = self.model
        b = m.cp4.buf
        _sub = os.environ.get("RESIN_DS41_CP4_HOST_PROF") not in (None, "", "0")
        _t0 = time.perf_counter() if _sub else 0.0
        indptr = [int(v) for v in plan.token_indptr]
        toks = np.asarray(plan.token_ids, np.uint32).astype(np.int32)
        row_tokens = toks[indptr[0] : indptr[1]]
        for sl in range(rnd.n_slices):
            first = self.rank * rnd.tp + sl * C4.R
            real = min(max(0, rnd.n_real - first), C4.R)
            piece = np.zeros(C4.R, np.int32)
            piece[:real] = row_tokens[first : first + real]
            self._cp4_send(pin, f"cp4_tok.{sl}", b["cp4_tok"] + 4 * C4.R * sl, piece)
            if os.environ.get("RESIN_DS41_CP4_DEBUG"):
                back = np.asarray(
                    m.device.d2h(b["cp4_tok"] + 4 * C4.R * sl, (8,), np.int32)
                )
                print(
                    f"[cp4tok] rank {self.rank} slice {sl} first={int(first)} real={real} "
                    f"host head={piece[:8].tolist()} tail={piece[-4:].tolist()} "
                    f"device head={back.tolist()}",
                    flush=True,
                )
            pos0 = rnd.start_pos + first
            positions = np.arange(pos0, pos0 + C4.R)
            for r in (0, 1):
                cs = np.ascontiguousarray(m._cs_all[r][positions], np.float32)
                self._cp4_send(pin, f"cp4_cs{r}.{sl}", b[f"cp4_cs{r}"] + 4 * 128 * C4.R * sl, cs)
                # the inverse is cs with its last 64 lanes negated (the fill's own rule)
                inverse = cs.copy()
                inverse[:, 64:] = -inverse[:, 64:]
                self._cp4_send(
                    pin, f"cp4_cs{r}_inv.{sl}", b[f"cp4_cs{r}_inv"] + 4 * 128 * C4.R * sl, inverse
                )
            # the compressor's per-round tables: the group rotary at each group's FIRST token, the group
            # records, and the pending rows (a round stores its state explicitly, so all -1)
            cs1 = m._cs_all[1]
            g1 = np.ascontiguousarray(cs1[positions], np.float32)          # (R, 128) per column
            self._cp4_send(pin, f"cp4_cs_g1.{sl}", b["cp4_cs_g1"] + 4 * 128 * C4.R * sl, g1)
            gpos = positions[0::2]                                          # each ratio-2 group's first token
            g2 = np.ascontiguousarray(cs1[gpos], np.float32)               # (R/2, 128) per group
            self._cp4_send(pin, f"cp4_cs_g2.{sl}", b["cp4_cs_g2"] + 4 * 128 * (C4.R // 2) * sl, g2)
            groups = np.zeros((C4.R // 2, 4), np.int32)
            for g in range(C4.R // 2):
                c = 2 * g + 1                                              # the group's odd column
                inside = c < real
                groups[g, 0] = c - 1 if inside else -1
                groups[g, 1] = c if inside else 0
            self._cp4_send(
                pin, f"cp4_cmp_groups.{sl}", b["cp4_cmp_groups"] + 4 * 4 * (C4.R // 2) * sl, groups
            )
            # THE PENDING ROW, PER RATIO-2 OWNER. An odd round's last real position opens a group it cannot
            # close; `ds_cstate` writes a record only for a column whose row is >= 0, so leaving every row -1
            # meant nothing was written and the next DECODE completed the group from ZERO state. Each owner
            # gets its own table because `state_row` carries the owner's index among the pending owners.
            npend = len(m.geo.pending_owners)
            for oi, owner_layer in enumerate(m.geo.pending_owners):
                rows = np.full(C4.R, -1, np.int32)
                if m.cp4.pending_block is not None and real > 0 and first + real == rnd.real_end:
                    rows[real - 1] = int(
                        m.geo.state_row(m.cp4.pending_block, owner_layer, rnd.real_end - 1)
                    )
                self._cp4_send(
                    pin, f"cp4_cmp_rows.{sl}.{oi}", b["cp4_cmp_rows"] + 4 * C4.R * (npend * sl + oi), rows
                )
            meta = np.zeros(8, np.int32)
            meta[0], meta[1] = pos0, real
            self._cp4_send(pin, f"cp4_meta.{sl}", b["cp4_meta"] + 256 * sl, meta)
        # THE ROUND'S OWN INDEX GROUP TABLES. The `ixg` launch (`ds_ix_gslot`) derives every tile's slot
        # records and its first key from `blk` and `ix_vis`, and BOTH are written by `Ds41Fill` -- which a
        # round never runs. So every compressed layer built its records out of the previous ORDINARY step's
        # tables: each query block's `q` and `seen` were at another position and every column's visible
        # entry count was another step's. That is invisible while the live compressed set is small (the
        # 640-key staging window and the sinks carry a short context) and fatal at 40K, where the selection
        # is what has to find the needle. Formulas copied from the fill itself
        # (`crates/resin-gaudi/src/ds41/mod.rs`, the `for (ri, ratio) in [(0, 1), (1, 2)]` loop).
        #
        # ONE IMPLEMENTATION, `cp4.index_tables`, uploaded whole: this block used to carry its own copy of the
        # arithmetic AND `_cp4_upload_tables` built the same four buffers again from `Cp4.slots`, so every
        # round wrote 33 MiB twice. The `cp4_{table}` buffers are (n_slices * R)-wide for `ix_vis`/`ix_visb`
        # and (n_slices * R * pages)-wide for `cmp_blocks`, which is exactly the flat table the plan returns,
        # and each graph binds a slice's band of it (`model.sl_ix`).
        _t_cs = time.perf_counter() if _sub else 0.0
        # THE ENGRAM GATHER STARTS FIRST and finishes after the index tables: it is the round's largest host
        # term (~82 ms at 20k) and it is random-row latency over the mmap tables, so its pool runs while this
        # thread builds and sends the index tables (~22 ms of it).
        _eg = self._cp4_engram_begin(rnd, plan, row_tokens, pin)
        nsl = rnd.n_slices
        index_bytes = {
            "ix_vis1": 4 * C4.R * nsl,
            "ix_vis2": 4 * C4.R * nsl,
            "ix_visb1": 4 * C4.R * nsl,
            "ix_visb2": 4 * C4.R * nsl,
            "ix_visc1": 4 * C4.R * nsl,
            "ix_visc2": 4 * C4.R * nsl,
            "blk1": 4 * 2 * C4.R * nsl,
            "blk2": 4 * 2 * C4.R * nsl,
            "cmp_blocks1": 4 * m.pages * C4.R * nsl,
            "cmp_blocks2": 4 * m.pages * C4.R * nsl,
        }
        # THE TABLES ARE BUILT IN PLACE IN THE PINNED UPLOAD BUFFERS: the `cmp_blocks` pair is 33 MiB, and
        # building it into a fresh array and copying it into the pinned set cost a 33 MiB allocation, a 33 MiB
        # fill, a 33 MiB concatenate and a 33 MiB copy every round (`[cp4step]` index_build 16-33 ms +
        # index_h2d 8-21 ms at 20k).  `out=` writes straight into the set; the copy is queued from there.
        index_buffers = {
            name: self._cp4_pin_buffer(pin, "ix_" + name, nbytes)
            for name, nbytes in index_bytes.items()
        }
        index = C4.index_tables(
            rnd,
            self.rank,
            heads=m.cfg.num_attention_heads,
            qb=Shape(C4.R, True).qb,
            pages=m.pages,
            kmax=m.kmax,
            pair_rows=C4.PAIR_ROWS,
            out=index_buffers,
        )
        _t_ix = time.perf_counter() if _sub else 0.0
        for name, values in index.items():
            self._cp4_send_buffer(pin, "ix_" + name, b["cp4_" + name], index_bytes[name])
        _t_ixh = time.perf_counter() if _sub else 0.0
        self._cp4_engram_finish(_eg)
        if _sub:
            _t_eg = time.perf_counter()
            print(
                f"[cp4step] rank {self.rank} start {rnd.start_pos} cs {1e3 * (_t_cs - _t0):6.1f} ms  "
                f"index_build {1e3 * (_t_ix - _t_cs):6.1f} ms  index_h2d {1e3 * (_t_ixh - _t_ix):6.1f} ms  "
                f"engram {1e3 * (_t_eg - _t_ixh):6.1f} ms",
                file=__import__("sys").stderr,
                flush=True,
            )

    def _cp4_engram_begin(self, rnd, plan, row_tokens, pin: int):
        """Start the round's host-Engram gather in the pool; ``_cp4_engram_finish`` joins it and copies it.

        The round's Engram tables are one ``(256 * J, R)`` f32 table a (slice, layer). ``Ds41Fill`` gathers
        them for a plan row (``engram_ids`` then ``engram_gather_into``) and a round runs no fill, so the round
        does the same two steps here in numpy, from the SAME ``EngramHash`` and the SAME mmap tables
        (``eg_host``); every rank maps the whole shard file a layer, so every rank gathers the full rows and
        nothing is summed. The layout is the fill's: column ``c``'s ``width`` rows of 256 f32 contiguous at
        ``c * width * 256``, i.e. ``eg_emb[256 * j + i, c]``.

        THE GATHER IS THE ROUND'S LARGEST HOST TERM (~82 ms at 20k) AND IT IS LATENCY-BOUND -- four
        (slice, layer) jobs of 12,288 rows, each a random-row read over a 100 GB mmap; the same shape in RAM
        measures ~24 ms. So it is (1) split into row chunks over a wider pool
        (``RESIN_DS41_CP4_EG_THREADS``, default 8, ``RESIN_DS41_CP4_EG_CHUNK`` 2048 rows a task: the rows are
        independent and numpy releases the GIL in the fancy index and ``np.take`` -- 8 threads and 16 measure
        the same, and four ranks share the box), (2) expanded STRAIGHT INTO the round's pinned host buffer, so
        the 50 MB intermediate array and the copy `_cp4_send` made into that buffer are both gone, and (3)
        started before the index tables are built, so it overlaps their build and upload.

        The hash's window is the ``n - 1`` tokens before each column, which for a round that starts a chunk are
        NOT in ``token_ids``: they are the prompt's, which the plan carries (``prefill_prompt``) for exactly
        this reason. Returns None when the model has no host-Engram layer.
        """
        m = self.model
        if not getattr(m, "_cp4_eg_layers", None):
            return None
        pf = getattr(self, "_cp4_engram_pf", None)
        self._cp4_engram_pf = None
        if pf is not None:
            if pf["pin"] == pin and pf["seq"] == int(plan.sequence_ids[0]) and (
                pf["start"] == rnd.start_pos and pf["n_real"] == rnd.n_real
            ):
                toks = np.asarray(row_tokens, np.int64)
                if len(toks) >= len(pf["tokens"]) and np.array_equal(toks[: len(pf["tokens"])], pf["tokens"]):
                    return pf["handle"]
            # A STALE PREFETCH (another request's round, a tail, a re-plan): join its tasks before this
            # round's gather can touch the same buffers, then discard it
            for future in pf["handle"][3]:
                future.result()
        return self._cp4_engram_start(
            rnd, np.asarray(row_tokens, np.int64), plan.prefill_prompt, pin
        )

    def _cp4_engram_prefetch(self, rnd, plan) -> None:
        """Gather the NEXT round's Engram rows while THIS round's kernels run on the device.

        The round's host work is serialised with its device work (the walk inside `cp4_pass` blocks ~1.0-1.3 s
        at 20k-200k) and the Engram gather is its largest host term (`[cp4step]` ~100 ms a round at 20k, ~54 ms
        of it exposed after the index tables).  The next round's tokens are not a guess: a chunked prefill's
        next chunk is the prompt's next widest-round tokens (`plan.prefill_prompt` carries the whole prompt --
        the same fact `_cp4_engram_begin` uses for the hash window's head), so the rows are gathered into the
        NEXT pinned set's buffers now and `_cp4_engram_begin` takes them directly when that round arrives.  It
        accepts the prefetch only when the sequence, start position, real count and tokens all match, and
        joins and discards it otherwise -- THAT (start, n_real, tokens) KEY CHECK IS THE CORRECTNESS GATE: the
        `min(widest round, remaining)` + `route_tp` guess above is only an optimisation, and a planner that
        checkpoint-rounds a chunk differently (a different row width, a tail) makes the check fail and the
        round gather for itself.  `RESIN_DS41_CP4_EG_PREFETCH=0` turns it off.
        """
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        m = self.model
        if not getattr(m, "_cp4_eg_layers", None) or os.environ.get("RESIN_DS41_CP4_EG_PREFETCH", "1") == "0":
            return
        prompt = getattr(plan, "prefill_prompt", None)
        if prompt is None:
            return
        prompt = np.asarray(prompt, np.int64)
        start = rnd.real_end
        # THE NEXT ROW IS THE PLANNER'S: a full chunk (the widest round's span) or the whole remainder, and
        # its geometry is `route_tp`'s -- the same call `plan_route` makes. A prefetch built for the wrong
        # width would gather rows the next round does not use and then discard them (the `_cp4_engram_begin`
        # check is on `start`, `n_real` and the tokens), so the guess is the planner's own split:
        # `min(chunk, remaining)`.
        tps = C4.round_tps(m)
        n = min(max(C4.row_tokens(t) for t in tps), len(prompt) - start)
        if n < C4.CP4_MIN_ROUND_TOKENS:
            return  # the next chunk is a tail the ordinary path serves: no round to prefetch for
        toks = prompt[start : start + n]
        next_rnd = C4.Round(
            C4.route_tp(n, C4.round_tps(m), rnd.ranks), start, n, rnd.ranks
        )
        pin_next = self._cp4_pin_turn
        if self._cp4_pin_pending[pin_next]:
            # the set's previous copies (two rounds back) have landed: a query, not a stall
            self.model.device.wait(self._cp4_pin_events + pin_next)
            self._cp4_pin_pending[pin_next] = False
        handle = self._cp4_engram_start(next_rnd, toks, prompt, pin_next)
        self._cp4_engram_pf = {
            "pin": pin_next,
            "start": start,
            "n_real": n,
            "seq": int(plan.sequence_ids[0]),
            "tokens": toks,
            "handle": handle,
        }

    def _cp4_engram_start(self, rnd, toks, prompt, pin: int):
        """Compute the round's Engram row ids and start the gather in the pool (see `_cp4_engram_begin`)."""
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        m = self.model
        layers = m._cp4_eg_layers
        h = m._engram_hash()
        n = h.multipliers.shape[1]
        keep = n - 1
        width = keep * m.cfg.engram_n_heads
        toks = np.asarray(toks, np.int64)
        prompt = np.asarray(prompt, np.int64)
        start = rnd.start_pos
        pad = int(h.pad_id)
        vocab = len(h.token_map)

        def compress(tokens):
            """the map's compressed ids, ``pad_id`` for a token it does not hold (the fill's own rule)"""
            t = np.asarray(tokens, np.int64)
            inside = (t >= 0) & (t < vocab)
            return np.where(inside, h.token_map[np.clip(t, 0, vocab - 1)], pad)

        targets: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
        nbytes = 4 * 256 * width * C4.R
        for sl in range(rnd.n_slices):
            first = self.rank * rnd.tp + sl * C4.R
            real = min(max(0, rnd.n_real - first), C4.R)
            pos0 = start + first
            # the window's head: the `keep` tokens before the slice's first position, from the round when it
            # holds them and from the prompt when it does not (a round that starts a chunk, or a prompt's start)
            if first >= keep:
                before = toks[first - keep : first]
            elif pos0:
                before = prompt[max(0, pos0 - keep) : pos0]
            else:
                before = np.zeros(0, np.int64)
            hist = np.full(len(before) + C4.R, pad, np.int64)
            hist[: len(before)] = compress(before)
            hist[len(before) : len(before) + real] = compress(toks[first : first + real])
            ids = h.ids(hist, np.arange(pos0, pos0 + C4.R), offset=pos0 - len(before))
            for e, layer in enumerate(layers):
                rows = ids[:, m.cfg.engram_layer_ids.index(layer), :].reshape(-1)
                weight = m.eg_host[layer][0]
                if rows.size and (rows.min() < 0 or rows.max() >= len(weight)):
                    raise RuntimeError(
                        f"CP4 round Engram gather: rows {int(rows.min())}..{int(rows.max())} are outside "
                        f"layer {layer}'s host table of {len(weight)} rows"
                    )
                buf = self._cp4_pin_buffer(pin, f"cp4_eg_emb.{sl}.{e}", nbytes)
                targets.append((sl, e, layer, rows, buf))
        pool = self._cp4_eg_pool()
        chunk = max(256, int(os.environ.get("RESIN_DS41_CP4_EG_CHUNK", "2048")))
        futures = []
        for sl, e, layer, rows, buf in targets:
            view = buf[:nbytes].view(np.float32).reshape(C4.R * width, 256)
            weight, scale = m.eg_host[layer]
            for a in range(0, len(rows), chunk):
                futures.append(
                    pool.submit(_cp4_engram_chunk, view, weight, scale, rows, a, min(a + chunk, len(rows)))
                )
        return rnd, pin, targets, futures, width

    def _cp4_eg_pool(self):
        """The round's Engram gather pool, created once (its threads outlive the round)."""
        pool = getattr(self, "_cp4_eg_threads", None)
        if pool is None:
            n = int(os.environ.get("RESIN_DS41_CP4_EG_THREADS", "8"))
            pool = self._cp4_eg_threads = ThreadPoolExecutor(max_workers=max(1, n))
        return pool

    def _cp4_engram_finish(self, handle) -> None:
        """Join the gather and queue each (slice, layer) table's copy from its pinned buffer."""
        if handle is None:
            return
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        rnd, pin, targets, futures, width = handle
        for future in futures:
            future.result()
        m = self.model
        layers = m._cp4_eg_layers
        nbytes = 4 * 256 * width * C4.R
        # the sends stay SEQUENTIAL and in the caller's thread: a context's stream is not thread-safe
        # (`runtime.cpp`: concurrent use of a context is unsupported), so the copies are queued from one thread
        # even though the gather above is parallel
        for sl, e, layer, rows, buf in targets:
            if os.environ.get("RESIN_DS41_CP4_DEBUG"):
                # THE ENGRAM TABLE'S OWN NUMBERS at the owner's column, so the two arms' gathered
                # embeddings compare directly (the ordinary arm prints the same column of its `eg.{layer}`
                # step table): an ids or layout error shows here, before any attention reads it
                _r = rnd.owner.local % C4.R
                _flat = buf[:nbytes].view(np.float32)
                _col = _flat[_r * 256 * width : (_r + 1) * 256 * width]
                print(
                    f"[cp4eg] rank {self.rank} L{layer} slice {sl} row {_r}: |eg column| "
                    f"{float(np.linalg.norm(_col)):.4f} head {np.round(_col[:6], 6).tolist()} "
                    f"ids head {rows[_r * width : _r * width + 4].tolist()}",
                    file=__import__("sys").stderr,
                    flush=True,
                )
            self._cp4_send_buffer(
                pin,
                f"cp4_eg_emb.{sl}.{e}",
                m.cp4.buf["cp4_eg_emb"] + 4 * 256 * width * C4.R * (sl * len(layers) + e),
                nbytes,
            )


    def _cp4_table_address(self, name: str, rnd) -> int | None:
        """Where a round table lives: a CP4 buffer for the per-round slot tables and the owner column, a step
        table (the fill's layout) for the staging/compressor store rows. A name with no address here is
        SKIPPED by `_cp4_upload_tables`, so every name `Cp4.slots` returns must have one (a test holds it)."""
        from resin_models_gaudi.deepseek_v41.model import Shape

        m = self.model
        tb = m.tables[Shape(512, True)]
        if name == "win_slots":
            # a CP4 BUFFER: the staging's per-round slot tables, a slice each
            return m.cp4.buf["win_slots"]
        if name in ("win_pages", "wslots"):
            # the bounded attention stream's window tables (`cp4/out_tile`), a slice a band
            return m.cp4.buf["cp4_" + name]
        if name == "owner_col":
            # a CP4 BUFFER: the head's gather column index (`cp4/col`'s `cols`). It used to be handled by a
            # branch INSIDE the upload loop, after `address is None: continue` -- and no address branch
            # named it, so the upload never ran and the gather read column 0 (or stale memory) instead of
            # the round's owner column.
            return m.cp4.buf["owner_col"]
        if name in ("ix_vis1", "ix_vis2", "blk1", "blk2", "ix_visb1", "ix_visb2",
                    "cmp_blocks1", "cmp_blocks2"):
            # the round's own index tables: one buffer, a slice after another
            return m.cp4.buf["cp4_" + name]
        if name.startswith("stage_rows."):
            sl = int(name.split(".")[1])
            return m.table + tb.off["cp4_rows"] + 4 * 8 * 512 * sl
        if name.startswith("comp_store_r"):
            r, sl = name[len("comp_store_r")], int(name.split(".")[1])
            return m.table + tb.off[f"cp4_comp_store{r}"] + 4 * 8 * 512 * sl
        return None

    @property
    def own_slab_rows(self) -> int:
        """This model's slab, for planning an arena that other models share."""
        return self.geometry.own_slab_rows

    @property
    def slab_unit(self) -> int:
        """A shared slab is a multiple of this many rows (whole 1024-row arena blocks)."""
        return 1024

    @property
    def workspace_reserve(self) -> int:
        return self.model.workspace_reserve

    def shared_capacity(self, free: int, slab_rows: int) -> int:
        """The slabs of ``slab_rows`` rows, with this model's pending state for each, that ``free`` bytes
        hold (for an arena that other models share), less ``parent_capacity`` when that is smaller."""
        return ranks.requested_capacity(
            self.geometry.with_slab_rows(slab_rows).capacity_for(free), self._parent_capacity
        )

    def _fit(self, free: int) -> int:
        """the arena every rank can hold: the smallest free memory over the ranks"""
        if self.native_ranks is not None:
            free = self.native_ranks.min(free)
        else:
            free = ranks.min_over_ranks(free, self.groups)
        return ranks.requested_capacity(
            self.geometry.capacity_for(free), self._parent_capacity
        )

    def attach(
        self,
        capacity: int | None = None,
        *,
        slab_rows: int | None = None,
        arena: int | None = None,
    ) -> None:
        """Make the cache arena: ``capacity`` slabs, or the most that every rank's free memory holds (less
        ``parent_capacity`` when that is smaller); then the recipes, the cache layout and the runner config.
        ``slab_rows``: slabs of that many rows, which another model's slabs share. ``arena``: the address of
        a shared arena of ``capacity`` slabs (see ``DeepSeekV41Gaudi.attach``)."""
        if slab_rows is not None:
            self.geometry = self.geometry.with_slab_rows(slab_rows)
        cfg, geometry = self.config, self.geometry
        self.model.attach(
            self._fit if capacity is None else capacity, slab_rows=slab_rows, arena=arena
        )
        if self._barrier is not None:
            self._barrier()
        self.cache_layout = geometry.layout(self.model.capacity)
        self._binding = CachePoolBinding(
            self.cache_layout, resource="DeepSeek-V4.1-Flash Gaudi cache"
        )
        self.runner_config = RunnerConfig(
            max_batch_tokens=self.prefill_chunk_size,
            prefill_chunk_size=self.prefill_chunk_size,
            continuation_prefill=True,
            cache_write_lookahead_tokens=self.lookahead,
            draft_tokens=self.speculative_tokens,
            cache_layout=self.cache_layout,
            # wider decode steps write one token a row and lease no lookahead (_decode_lookahead), so the Engine
            # keeps their continuations until a block's last token
            max_speculative_rows=DSPARK_ROWS if self.speculative_tokens else None,
            continuation_extension=CONTINUATION_PUBLISH_TOKENS,
            # ONE ROW A PREFILL STEP WHEN CP4 IS ON. A round is one row, so a step that carries two rows
            # cannot be a round -- and the runner must not be handed an input it can only answer by
            # delegating to a different implementation. The cap lives on the runner because the runner is
            # what cannot carry two rows; a launcher that forgot it would reintroduce the delegation.
            prefill_rows_per_step=1 if self.model.cp4_requested else None,
            # AND ONE ROW FOR A PROMPT THAT FITS ONE ROUND. A CP4 round's row is the prompt end, so the
            # single-chunk checkpoint rounding (which keeps a repeat's hit) would split a 2048-token prompt
            # into [1792, 256] -- a padded round plus a 256-token ordinary tail row. The ordinary path keeps
            # the rounding; the CP4 round takes the whole prompt as one padded round (an exact repeat of the
            # 2048-token prompt then misses its checkpoint; a longer prompt sharing the prefix still hits it).
            unrounded_single_chunk_prefill=self.model.cp4_requested,
        )
        from resin._resin import Ds41Context

        # The record may hold only tokens the Engram's map holds, and the model states which: `seen` replaces a
        # token outside it with the pad token. That is the record's own invariant, so the context is built with it
        # -- there is no later step to forget.
        self._context = Ds41Context(
            cfg.engram_max_ngram_size - 1,
            geometry.window_blocks(self.model.capacity),
            self.model.engram_record_vocabulary(),
        )
        # the native executor (deepseek_v41.native) runs every step: the Engine calls its forward, enqueue and
        # release
        # THE ENGRAM TRACE IS ONE FILE A RANK (`RESIN_DS41_ENGRAM_LOG`). A four-rank boot's stderr is
        # interleaved, so a line cannot be attributed to a rank and two ranks' positions cannot be compared --
        # which is exactly what the run-1660 assertion needs. The native executor appends to the path it is
        # given, and this is the one place that knows the rank, so it names the file before the executor is
        # built. Off unless the variable holds a non-empty path other than `0`; see
        # `scripts/engram_trace.py` for the reading.
        _trace = os.environ.get("RESIN_DS41_ENGRAM_LOG")
        if _trace and _trace != "0" and not _trace.endswith(f".rank{self.rank}"):
            os.environ["RESIN_DS41_ENGRAM_LOG"] = f"{_trace}.rank{self.rank}"
        self.executor = build_executor(self)
        self.forward = self.executor.forward
        if self.model.cp4_requested:
            from resin_models_gaudi.deepseek_v41 import cp4 as C4

            # The CP4 prefill takes a whole round a step, so one Engine prefill step must be one round. The
            # chunk size is the WIDEST round's span (`4 * Tp` = 4,096) -- or a round width of its own (the
            # short 2,048-token round, when every row of the plan is at most that wide): the Engine caps a
            # prefill row at the chunk size AND at the layout's max_write, and a row wider than every round
            # is the one chunking bug `plan_route` refuses.
            _widths = {C4.row_tokens(t) for t in self.model.cp4_round_tps}
            if self.prefill_chunk_size not in _widths:
                raise ValueError(
                    f"the CP4 prefill runs one round a step: prefill_chunk_size is {self.prefill_chunk_size}, "
                    f"but a round is one of {sorted(_widths)} tokens (4 * Tp for tp in "
                    f"{self.model.cp4_round_tps})"
                )
            self._cp4_upload_programs: dict = {}
            # the round's pinned host staging, double-buffered: one dict of pinned arrays a set (allocated on
            # first use, so the sets hold exactly the tables this geometry uploads), and one event a set
            self._cp4_pin_sets: list = [{} for _ in range(_CP4_PIN_SETS)]
            self._cp4_pin_turn = 0
            self._cp4_pin_pending = [False] * _CP4_PIN_SETS
            self._cp4_pin_events = self.device.event_slots(_CP4_PIN_SETS)
            self.forward = self._forward_cp4
            # the first round's program walk (~30 ms) and pinned-set allocations (~10-18 ms) are paid at load
            self._cp4_warm()
        else:
            # CP4 IS OFF IN THIS PROCESS: the ordinary full-layer path may serve a prefill only at or below
            # `CP4_MIN_TOKENS`. Above it, this is the one place that refuses -- see `_ordinary_prefill_guard`,
            # and note that it sits where the CP4 switch is read so the two arms are decided together.
            self.forward = _ordinary_prefill_guard(self.forward, self.rank)
        if self.media:
            # innermost, so the diagnostic wrappers below still see one call. It takes the forward it wraps:
            # calling `executor.forward` here would DISCARD whatever was installed above it, and in a CP4
            # process that is the round itself -- a media deployment would then serve every prefill on the
            # ordinary path with no round, no log and no error. (Unreachable today only because CP4 admission
            # refuses media by name; a silent discard one line from a refusal is not a design.)
            self.forward = self._forward_media(self.forward)
        if _logit_dump_path() and not self.model.cp4_requested:
            # the ORDINARY arm's logit dump (a CP4 round dumps its own inside `_forward_cp4`): only when CP4 is
            # off, because a CP4 process's ordinary forward is a selection/tail step and never the comparison's
            self.forward = self._forward_logit_dump(self.forward)
        if __import__("os").environ.get("RESIN_DS41_RANKCAP"):
            # EVERY RANK's copy of a per-layer capture: `dump_step` runs on rank 0 alone (the bench's followers
            # do not reach it), so the ordinary arm's ranks 1..3 have never been readable -- and a TP4 shard's
            # own product is exactly what a replicated (all-64-head) round has to reproduce.
            _fwd3 = self.forward
            _os3 = __import__("os")

            def _rankcap_forward(plan, *args, **kwargs):
                out = _fwd3(plan, *args, **kwargs)
                if "PREFILL" in str(getattr(plan, "phase", "")).upper():
                    m3 = self.model
                    b3 = getattr(m3, "cp4", None)
                    cat = getattr(m3, "_pfcat", None)
                    if cat is not None and b3 is None:
                        _c3 = int(_os3.environ.get("RESIN_DS41_DUMP_COL", "1023"))
                        _H3 = m3.d.hidden
                        _g3 = m3.d.groups
                        _o3 = m3.d.o_lora
                        # the copy already selected the column, so slot 0 holds L0's groups
                        _ct = np.asarray(
                            m3.device.d2h(cat, (_o3 * _g3,), np.float32)
                        ).reshape(_g3, _o3)
                        print(
                            f"[rankcat] rank {self.rank} L0 col {_c3}: group norms "
                            f"{[round(float(np.linalg.norm(_ct[_g])), 6) for _g in range(_g3)]}",
                            flush=True,
                        )
                        _pa3 = np.asarray(
                            m3.device.d2h(m3._pfpa + 0, (_H3,), np.float32)
                        )
                        print(
                            f"[rankpa] rank {self.rank} L0 col {_c3}: |p_attn| "
                            f"{float(np.linalg.norm(_pa3)):.4f} head "
                            f"{np.round(_pa3[:6], 6).tolist()}",
                            flush=True,
                        )
                return out

            self.forward = _rankcap_forward
        if __import__("os").environ.get("RESIN_DS41_IXCAP"):
            _fwd2 = self.forward
            _os = __import__("os")
            _flag = _os.environ.get("RESIN_DS41_IXCAP_FLAG", "")
            def _cap_forward(plan, *args, **kwargs):
                out = _fwd2(plan, *args, **kwargs)
                if _flag and _os.path.exists(_flag):
                    _ph = str(getattr(plan, "phase", "")).upper()
                    if "PREFILL" in _ph:
                        self.model.dump_full("prefill")
                    elif "DECODE" in _ph:
                        _os.remove(_flag)
                        self.model.dump_full("dec0")
                return out
            self.forward = _cap_forward
        self.enqueue = self.executor.enqueue
        if self.model.cp4_requested:
            # THE ENQUEUE PATH IS A PREFILL PATH TOO. `self.forward` is the CP4 round; `self.enqueue` was the
            # executor's own, so a prefill handed to `enqueue` (the asynchronous / distributed step, whose
            # executor-side `sync` check sends a non-decode plan to `forward_native`) ran the ordinary
            # full-layer path with no round, no log and no error -- the CP4 switch did not reach it. In a CP4
            # process that is now a raise. Decode is untouched: `enqueue` exists for it.
            self.enqueue = self._cp4_enqueue(self.enqueue)
        else:
            # THE ENQUEUE PATH IS A PREFILL PATH TOO, so the CP4-off rule is enforced here as well: a distributed
            # step (`enqueue_distributed`) never calls `forward`, and an unwrapped enqueue would run its prefill
            # on the ordinary path with no refusal and no log -- the same hole `_cp4_enqueue` closed for CP4.
            self.enqueue = _ordinary_prefill_guard(self.enqueue, self.rank)
        if self.media:
            # `enqueue` is wrapped too: a distributed step (`enqueue_distributed`) never calls
            # `forward`, and an unwrapped enqueue would run its first step with whatever mask the
            # last step of the previous plan left in the executor. Wrapped on the runner, because
            # the executor's own attribute is read-only.
            self.enqueue = self._wrap_enqueue(self.enqueue)
        # THE TIMINGS GO LAST, AND ON BOTH PATHS. `RESIN_DS41_TIMINGS` used to wrap `self.forward` only, and it
        # was installed BEFORE `self.enqueue` existed -- so a run with `overlap`/continuous completions (which is
        # the bench's default and the server's) printed nothing for decode: every decode step goes through
        # `enqueue`, and the wrapper never saw one. A boot was spent on that (20 lines, all PREFILL, while
        # `step_seconds` reported five measured decode steps). Both wrappers are installed here, after every
        # other one, so neither can be discarded by a later assignment.
        if __import__("os").environ.get("RESIN_DS41_TIMINGS"):
            self.forward = _timed_calls(self, self.forward, "forward")
            self.enqueue = _timed_calls(self, self.enqueue, "enqueue")
        # DIAGNOSTIC, NOT A FIX, AND IT MUST NOT BECOME ONE. `RESIN_DS41_SCRATCH_POISON=<i32>` overwrites the
        # step program's device scratch at the first step of each new request, so two runs that differ only
        # in the pattern differ only in the bytes the graph did NOT write. Invariant output under the pattern
        # means the graph writes every byte it reads; output that moves with the pattern means it does not,
        # and then the fix is whatever the mechanism demands (the graph must write what it reads, or the
        # buffer must be initialised at allocation) -- never a memset bolted on here.
        # THE BOUNDARY PROBE: snapshot every device allocation at the request boundary, before the submit and
        # after the request finishes, one JSONL record a snapshot. `scripts/boundary_report.py` diffs them.
        #
        # It answers TWO questions with the same data, which is why it is worth a boot:
        #   * which spans still hold the PREVIOUS request's bytes (the residue set) -- a span whose pre-hash
        #     differs between turn 0 and turn 1;
        #   * whether the divergence is state at all -- if two turns start from IDENTICAL pre-hashes and still
        #     produce different continuations, then no stale read explains it and the hunt moves to device
        #     nondeterminism. A probe that only hashed state would answer the first and be blind to the second.
        _probe = __import__("os").environ.get("RESIN_DS41_BOUNDARY_PROBE")
        if _probe not in (None, ""):
            self.forward = self._boundary_probe(self.forward, _probe)
            self.enqueue = self._boundary_probe(self.enqueue, _probe)
            _release = self.executor.release

            def release_probed(ids):
                _write_snapshot(self, _probe, "post", list(ids))
                return _release(ids)

            self.release = release_probed
        # DIAGNOSTIC, NOT THE FIX. `RESIN_DS41_ARENA_ZERO=1` zeroes the KV arena before each request AFTER
        # the first, so turn 0 (which already runs on a freshly-zeroed arena) stays the baseline and every
        # later turn starts from the same clean state.
        #
        # The reasoning that makes it decisive: turn 0 is ALWAYS distinct from turns 1+ in every experiment --
        # `turn 0 among turns 1+: False`, at 4096 and at 100k both. Turn 0 runs on a zeroed arena; every later
        # turn runs on one holding the previous turn's KV. That is exactly what a recycled-arena residue
        # produces, and no other candidate produces it: a host-table residue would be present in turn 0 too,
        # and a scheduling hole would not single out turn 0.
        #
        # It is NOT the fix, and the reason is worth stating: the arena is zeroed once at allocation
        # (`model.py:841`) and never on recycle, and the invariant we actually want is "every read is preceded
        # by a write of the same range by the same request". A memset on allocate would make that true by
        # construction while MASKING the unwritten read -- at a bandwidth cost on every block at 512k, and
        # hiding a defect that reappears the moment someone adds a read. The fix is the read.
        _arena_zero = __import__("os").environ.get("RESIN_DS41_ARENA_ZERO")
        if _arena_zero not in (None, "", "0"):
            self.forward = self._arena_zero(self.forward)
            self.enqueue = self._arena_zero(self.enqueue)
        _poison = __import__("os").environ.get("RESIN_DS41_SCRATCH_POISON")
        if _poison not in (None, ""):
            # `sync` is the CONTROL ARM: a barrier with no write, which separates "the bytes matter"
            # from "the barrier mattered".
            # `sync` is the barrier control; `<pattern>` poisons everything; `<pattern>:<n>` poisons only the
            # first n allocations (the bisection), which is what turns "somewhere in the scratch" into a
            # buffer name in log2(n) runs.
            _spec = _poison.strip().lower()
            if _spec == "sync":
                _pattern, _spans = None, None
            elif ":" in _spec:
                _head, _tail = _spec.split(":", 1)
                _pattern, _spans = int(_head, 0), int(_tail)
            else:
                _pattern, _spans = int(_poison, 0), None
            self.forward = self._poisoning(self.forward, _pattern, _spans)
            self.enqueue = self._poisoning(self.enqueue, _pattern, _spans)
        self.release = self.executor.release
        self.metrics_snapshot = self.executor.metrics_snapshot  # the Engine's metrics, no Python
        self._speculation = _NativeStats(self.executor, self._speculation)
        if self.native_ranks is not None:
            self.executor.attach_ranks(self.native_ranks)
        self.compiles_at_start = self._compiles_seen = self.device.compile_count
        # REMOVED: a `_dump_loop` thread that watched RESIN_DS41_DUMP_PATH's mtime and called
        # `self.model.dump_step("req")`. It outlived the engine and the device, so its `dev.d2h`
        # raised `SynapseError: d2h: no Gaudi device is open` and then rank 0 exited with code -11
        # (SIGSEGV) -- measured. It also read `self._programs`, whose per-layer buffers are reused
        # by the launch sequence, so all 40 layers printed the same numbers: a hook that hides
        # evidence and can kill the rank is not worth repairing in place.
        #
        # The one synchronous entry point is `self.model.dump_step(tag)`, called by whoever wants
        # the numbers (e.g. a harness, right after a step, with the device open). It reads the
        # tensors the head consumes and needs no thread and no env var.

    @property
    def kv_pool_bytes(self) -> int:
        return self.model.arena_blocks * 1024 * 512

    @property
    def drafting(self) -> bool:
        """Whether a decode step of up to DSPARK_ROWS rows drafts and verifies (DSpark loaded and switched on)."""
        return self.executor is not None and self.executor.drafting

    @drafting.setter
    def drafting(self, on: bool) -> None:
        """Switch DSpark at run time, between steps. Off: every decode step decodes one token a row with the same
        programs and leases no write lookahead; plain steps keep the drafter's inputs current, so drafts are good
        again when it goes back on. The Engine's ``max_speculative_rows`` must change with it: 0 while off,
        ``runner_config.max_speculative_rows`` while on (``runner_config`` keeps the values for drafting on).
        ``resin.bench.set_drafting`` does both. With ranks, switch rank 0: native ranks (``native_ranks``) send its
        decision with each step; a Gloo group (``groups``) cannot tell its other ranks."""
        if on and not self.speculative_tokens:
            raise ValueError("drafting needs a runner built with draft_tokens (DSpark)")
        if self.groups is not None and self.nranks > 1:
            raise NotImplementedError(
                "the drafting switch needs native ranks: the other ranks of a Gloo group cannot learn it"
            )
        if self.native_ranks is not None and self.rank > 0:
            raise ValueError("only rank 0 switches drafting: the other ranks take its decision with each step")
        if self.executor is None:
            raise RuntimeError("attach the cache before switching drafting")
        self.executor.drafting = bool(on)

    def _sync_speculation(self) -> None:
        """The native executor's acceptance counters into the shared SpeculativeStats."""
        if getattr(self, "executor", None) is not None:
            s = self._speculation
            s.blocks, s.drafts, s.accepted, s.emitted = self.executor.speculation

    @property
    def speculative_stats(self) -> dict[str, int | float]:
        self._sync_speculation()
        return self._speculation.snapshot(include_draft_tokens=True)

    def configure_metrics(self, *, enabled: bool = True) -> None:
        """Speculation counters always run, so there is nothing to switch on."""

    def metrics_snapshot(self) -> RunnerMetrics:
        self._sync_speculation()
        return RunnerMetrics(
            spec_draft_tokens=self._speculation.drafts,
            spec_accepted_tokens=self._speculation.accepted,
            spec_verify_rows=self._speculation.blocks,
        )

    def _prepare_media(self, plan) -> None:
        """Set this step's image mask, and upload its splice if the step carries one.

        Three separate things, with three different scopes - the fault this replaced was
        conflating them, which made a chunk that holds no image splice the previous chunk's
        features into its own columns:

        * the **mask** is every image of every row's prompt, on **every** step, prefill or decode.
          A later chunk's n-gram look-back reaches the earlier images' tokens through the cache,
          and every decode step after an image looks back into it. It comes from the payload's own
          `images` - `(start, len(types))` - so it costs nothing and never runs the tower.
        * the **splice** is every row whose prefill chunk holds part of an image, its table in the
          **row's own columns**: a prefill row is its own pass on the card at step column 0
          (`gaudi_ds41.rs`: `prefill_row` pushes column 0), so the kernel's index space is the
          row, not the concatenated step. (Decode is the other way round - `decode_pass` pushes
          `r` as the column - but a decode step never splices.) A chunk that holds no part of an
          image uploads nothing and takes the plain embed graph - `clear_splices()`, which is what
          selects it.
        * the **tower** runs only for a chunk that splices, cached per payload digest. Running it
          to build the mask would put a launch on every decode step of every image prompt.

        Several rows of one step may splice. A prefill row is **its own pass** on the card - the
        executor runs a row's chunks at step column 0 - so each splicing row's table is in its
        own columns, the rows' features pack into `img` in step order and each table's `off` is
        renumbered into that block, and the executor uploads a row's table **inside** that row's
        pass, ahead of the step program in the same `run_sequence` - never as a submit of its
        own, because the runtime's stream is thread-local and the server submits steps from more
        than one thread, so a separate submit is unordered against the pass (a row of a 4-row
        step read the previous row's features; measured). Two users sending an image at once is
        two tables, not a refusal. Every span is
        declared to the engine as an atomic prefill span, so the planner keeps each whole inside
        one row; the per-chunk intersection is a safety net for a prefix-cache restore, which can
        begin a chunk anywhere. The reference requires an image span inside one chunk (``assert
        start_pos == 0``).
        """
        import numpy as np

        media = getattr(plan, "media", None) or []
        rows = [r for r, m in enumerate(media) if m is not None]
        if not rows:
            self.executor.clear_media()
            return
        prefill = "PREFILL" in str(getattr(plan, "phase", "")).upper()
        # the mask, from the payload: no tower, no recipe, nothing that can compile mid-decode
        mask = [
            (r, int(image.start), len(image.types))
            for r in rows
            for image in media[r].images
        ]
        self.executor.set_media(mask)
        if not prefill:
            self.executor.clear_splices()
            return
        from resin_models_gaudi.deepseek_v41.media import (
            prepare_image_prompt,
            splice_spans,
            tower_from_checkpoint,
        )

        splices = []
        for r in rows:
            start = int(plan.context_lengths[r])
            chunk = int(plan.token_indptr[r + 1] - plan.token_indptr[r])
            # does this chunk hold any part of any of the row's images? decidable from the payload
            if not any(
                max(image.start, start) < min(image.start + len(image.types), start + chunk)
                for image in media[r].images
            ):
                continue
            prompt = self._prepared.get(media[r].digest)
            if prompt is None:
                if self._tower is None:
                    raw = json.loads((Path(self.checkpoint) / "config.json").read_text())
                    self._tower = tower_from_checkpoint(self.checkpoint, raw, device=self.device)
                prompt = prepare_image_prompt(media[r], self._tower)
                # a prompt's chunks are consecutive, so one or two entries cover the prompt in
                # flight; more than that is a previous request's 13 MB of features
                self._prepared[media[r].digest] = prompt
                while len(self._prepared) > 2:
                    self._prepared.pop(next(iter(self._prepared)))
            piece = splice_spans(prompt, start, chunk)
            if not piece.empty:
                # the row's own columns: a prefill row runs as its own pass at step column 0,
                # so the kernel's index space is the row, not the concatenated step
                splices.append((r, piece.spans, piece.features))
        if not splices:
            # nothing to splice in this chunk: the plain embed graph, which is a copy
            self.executor.clear_splices()
            return
        # the rows' features pack into `img` in step order and every table's `off` is renumbered
        # into that block; each table stays in its row's own columns, and the executor uploads
        # it inside that row's pass (ahead of the step program, same stream)
        splices.sort(key=lambda splice: splice[0])
        tables, blocks, off = {}, [], 0
        for r, spans, features in splices:
            table = np.zeros(self.model.io["img_span_len"], np.int32)
            table[0] = len(spans)
            for i, (first, count, at) in enumerate(spans):
                table[3 * (i + 1) : 3 * (i + 2)] = (first, count, off + at)
            tables[r] = table
            blocks.append(features)
            off += len(features)
            if off > self.model.io["img_shape"][1]:
                # the `img` buffer is (hidden, img_columns) - `max(TMAX, max_batch_size x
                # max_image_tokens)`, 8192 columns at the serving preset - and the graph declares
                # it at exactly that width: a block past it would read outside the tensor and the
                # kernel would silently splice nothing (measured: the row's embed came back zeros
                # and the model answered as if there were no image). Refuse by name instead.
                raise NotImplementedError(
                    f"{off} packed image columns for this step exceed the {self.model.io['img_shape'][1]}-column "
                    "`img` buffer: split the batch or the chunk"
                )
            # a checksum of the features, so a gate can tell "the tower produced different
            # features for the same image" from "the same features were spliced and the model
            # answered differently" - the two are indistinguishable from the answers alone
            __import__("logging").getLogger("wright").info(
                f"[media] row {r}: {len(spans)} span(s) at row columns "
                f"{[s[0] for s in spans]}+{[s[1] for s in spans]} (chunk "
                f"{plan.context_lengths[r]}+{plan.token_indptr[r + 1] - plan.token_indptr[r]}): "
                f"{len(mask)} masked; features {media[r].digest[:8]} "
                f"|.|1 {float(np.abs(features).sum()):.6e} "
                f"max {np.abs(features).max():.4e}"
            )
        # `img` is a (hidden, T) device tensor, so its host array is (T, hidden): the packed
        # features go in the first rows (one per spliced column, in span order) and the kernel
        # reads exactly those rows - through the table's [off, off + count) - so only the packed
        # rows are uploaded, not a whole T-sized block.
        features = (
            blocks[0] if len(blocks) == 1 else np.ascontiguousarray(np.concatenate(blocks, axis=0))
        )
        # The executor uploads each splicing row's table and features inside that row's pass
        # (ahead of the step program, same stream), from PINNED host memory the runner keeps
        # alive for the step (the device copies are async). Two blocks, alternated per step, so
        # the next step's `_prepare_media` never rewrites a block the device is still reading.
        hidden = self.model.io["img_shape"][0]
        words = self.model.io["img_span_len"]
        hosts = getattr(self, "_splice_hosts", None)
        if hosts is None or hosts[0][0].shape[0] < len(features) or hosts[0][1].shape[0] < len(tables):
            hosts = self._splice_hosts = [
                (
                    self.device.host_buffer((max(len(features), 1024), hidden), np.float32),
                    self.device.host_buffer((max(len(tables), 8), words), np.int32),
                )
                for _ in range(2)
            ]
            self._splice_next = 0
        self._splice_next ^= 1
        feature_host, table_host = hosts[self._splice_next]
        feature_host[: len(features)] = features.reshape(-1, hidden)
        table_host[:] = 0
        uploads, table_uploads, at = {}, {}, 0
        for i, (r, f) in enumerate(zip(tables, blocks)):
            uploads[r] = (
                self.model.io["img"] + 4 * at * hidden,
                feature_host.ctypes.data + 4 * at * hidden,
                4 * len(f) * hidden,
            )
            table_host[i, :] = tables[r]
            table_uploads[r] = (
                self.model.io["img_span"],
                table_host.ctypes.data + 4 * i * words,
                4 * words,
            )
            at += len(f)
        self.executor.set_media_splices(table_uploads, uploads)

    def _boundary_probe(self, inner, path):
        """Snapshot before each new request's first step, and (via the release hook) after it finishes."""
        seen: list = []

        def probed(plan, *args, **kwargs):
            if plan is not None:
                ids = list(getattr(plan, "sequence_ids", ()) or ())
                if ids != seen:
                    seen[:] = ids
                    _write_snapshot(self, path, "pre", ids)
            return inner(plan, *args, **kwargs)

        return probed

    def _arena_zero(self, inner):
        """DIAGNOSTIC: zero the KV arena at each new request after the first. See the call site."""

        def zeroed(plan, *args, **kwargs):
            if plan is not None:
                ids = list(getattr(plan, "sequence_ids", ()) or ())
                if ids != getattr(self, "_arena_zero_ids", None):
                    self._arena_zero_ids = ids
                    if getattr(self, "_arena_zero_seen", False):
                        model = self.model
                        # THE TWO BUFFERS WITH A ONCE-PER-PROCESS MEMSET, and nothing else: the arena
                        # (model.py:841) and the pending compressor state (:845). Both are block-keyed and
                        # recycled, and both are written once at allocation and never again on recycle.
                        #
                        # The arena alone was a PARTIAL result: zeroing it moved turn 0's continuation from
                        # never-recurring to recurring three times in 16, which proves the arena carries
                        # residue that reaches the logits AND that at least one more carrier exists. So this
                        # arm clears both, and prints a byte count for each so the run asserts from its own
                        # output what it actually cleared.
                        spans = {lo: hi for lo, hi in getattr(model, "_spans", ())}
                        cleared = []
                        for name, address in (
                            ("arena", getattr(model, "arena", None)),
                            ("state", getattr(model, "state", None)),
                        ):
                            if address is None:
                                continue
                            if name == "arena":
                                words = model.arena_blocks * 1024 * 128
                            else:
                                hi = spans.get(address)
                                if hi is None:
                                    continue
                                words = (hi - address) // 4
                            if words <= 0:
                                continue
                            model.device.memset32(address, 0, words)
                            cleared.append(f"{name} {words * 4 / 2**30:.2f} GiB")
                        # SYNCHRONISE, OR THE INSTRUMENT CANNOT EXONERATE ANYTHING. An unsynchronised
                        # memset can overlap the previous request's in-flight stores and the next request's
                        # reads, which injects variation rather than removing it -- a plausible explanation
                        # for the count going UP when the arena was zeroed.
                        #
                        # The fork is decisive because the race is DETERMINISTIC: the arena-only arm and the
                        # arena+state arm produced IDENTICAL sequences turn for turn, and a nondeterministically
                        # racing intervention could not do that. So the sync changes everything or nothing --
                        # there is no partially-racy middle.
                        model.device.sync()
                        print(
                            f"[arena-zero] rank {self.rank} zeroed {' + '.join(cleared)} "
                            f"(synced) for sequences {ids}",
                            flush=True,
                        )
                    else:
                        self._arena_zero_seen = True
            return inner(plan, *args, **kwargs)

        return zeroed

    def _poisoning(self, inner, pattern, spans=None):
        """DIAGNOSTIC: poison the device scratch when the plan's rows change, i.e. once per new request.

        Once per request and not once per step: the buffers are ~2 GiB together, and a per-step poison would
        cost more than the step. Once is enough for the question, which is whether a request's first touch of
        a bucket column reads the PREVIOUS request's bytes.
        """
        seen: list = []

        def poisoned(plan, *args, **kwargs):
            if plan is not None:
                ids = list(getattr(plan, "sequence_ids", ()) or ())
                if ids != seen:
                    seen[:] = ids
                    if pattern is None:
                        # THE CONTROL ARM: a barrier with no write. If this alone restores determinism then
                        # the poison's effect was never the bytes -- it was that ~2 GiB of memsets drained
                        # the device queue before the next request's first read, and the mechanism is a
                        # missing wait between one request's in-flight work and the next request's reads.
                        self.model.device.sync()
                        print(
                            f"[scratch-poison] rank {self.rank} SYNC ONLY for sequences {ids}",
                            flush=True,
                        )
                    else:
                        written = self.model.scratch_poison(pattern, spans)
                        print(
                            f"[scratch-poison] rank {self.rank} pattern {pattern:#x} "
                            f"spans {spans if spans is not None else 'all'} over "
                            f"{written / 2**30:.2f} GiB for sequences {ids}",
                            flush=True,
                        )
            return inner(plan, *args, **kwargs)

        return poisoned

    def _forward_logit_dump(self, inner):
        """``inner`` (the ordinary full-layer forward) with a per-prefill-step logit dump.

        DEBUG (`RESIN_DS41_LOGIT_DUMP=<path>`): after every PREFILL step, write this rank's vocabulary shard of
        the step's sampled column to ``<path>.rank<r>.npy``, the same file a CP4 round writes, so the two arms'
        logits at the same prompt end can be compared (``_logit_column``). The compact prefill head computes the
        row's last real column in all ``HEAD_COLS`` columns, so column 0 IS the sampled column. Off by default:
        the wrapper adds one env lookup and nothing else.
        """

        def dump_forward(plan, *args, **kwargs):
            out = inner(plan, *args, **kwargs)
            path = _logit_dump_path()
            if path and getattr(plan, "phase", None) == BatchPhase.PREFILL:
                m = self.model
                la = m.device.d2h(
                    m.logits_all, (m.d.vocab * HEAD_COLS * m.nranks,), np.float32
                )
                np.save(
                    f"{path}.rank{self.rank}.npy",
                    _logit_column(la, m.nranks, HEAD_COLS, m.d.vocab),
                )
            return out

        return dump_forward

    def _cp4_enqueue(self, enqueue):
        """``enqueue`` that refuses the one prefill it must not serve. Decode passes through untouched: CP4 is
        a prefill path, and `enqueue` exists for decode continuations.

        It asks the SAME `plan_route` the forward does, because the answer is the same question: a prefill
        the round must serve cannot be served here (the executor's `enqueue` sends a non-decode plan to
        `forward_native`, i.e. the ordinary path), and a prefill that selection or an allowed tail sends to
        the ordinary path is CORRECT here -- that is the ordinary path, reached deliberately. So this guard
        refuses exactly one case: a plan that carries a round.
        """
        from resin_models_gaudi.deepseek_v41 import cp4 as C4

        def enqueue_cp4(plan, *args, **kwargs):
            if plan is not None and plan.phase == BatchPhase.PREFILL:
                rows, starts, lengths = _cp4_plan(plan)
                rnd, reason = C4.plan_route(
                    C4.round_tps(self.model), self.model.nranks, TMAX, rows, starts, lengths
                )
                if reason is not None:
                    _cp4_refuse(plan, reason, self.rank)
                if rnd is not None:
                    _cp4_refuse(
                        plan,
                        "this prefill IS a CP4 round and reached `enqueue`, which runs the executor's own "
                        "step: the round can only run through `forward`, so this plan would have run the "
                        "ordinary full-layer path instead",
                        self.rank,
                    )
            return enqueue(plan, *args, **kwargs)

        return enqueue_cp4

    def _forward_media(self, inner):
        """``inner`` (the executor's forward, or the CP4 round) with this step's mask set and its splice, if
        any, uploaded first. ``inner`` is an argument, not ``self.executor.forward``: the wrapper must not
        decide which prefill path answers a plan, and reading the executor directly made it do exactly that.
        """

        def forward_media(plan, *args, **kwargs):
            self._prepare_media(plan)
            return inner(plan, *args, **kwargs)

        return forward_media

    def _wrap_enqueue(self, enqueue):
        """``executor.enqueue`` with the same preparation: the distributed path never calls
        ``forward``, and its first step would otherwise inherit the previous plan's mask."""

        def enqueue_media(plan, *args, **kwargs):
            self._prepare_media(plan)
            return enqueue(plan, *args, **kwargs)

        return enqueue_media

    def bind_resources(self, resources) -> None:
        self._binding.bind_resources(resources)

    @property
    def compiles_after_start(self) -> int:
        return self.device.compile_count - self.compiles_at_start


    def enqueue_distributed(self, plan, context, *, prepared=None, feedback=None):
        """``enqueue`` on every rank of the replica (tensor parallel: the same plan)"""
        if plan is None:
            return None
        return self.enqueue(plan, feedback=feedback)

    def forward_distributed(
        self, plan, context, *, prepared=None
    ) -> ForwardOutput | None:
        """Tensor parallel only: every rank of the replica runs the same plan."""
        return None if plan is None else self.forward(plan)

    def release(self, sequence_ids: list[int]) -> None:
        self._context.release(sequence_ids)

    def serve(self) -> int:
        """A follower rank (``native_ranks`` above rank 0): make the steps that rank 0 sends, until it closes the
        group. Returns the runner calls made."""
        return self.executor.serve()

    def close(self) -> None:
        if self.native_ranks is not None and self.rank == 0 and self.executor is not None:
            self.executor.close()  # the followers stop serving
        if self.nranks > 1:
            self.device.lib.rg_ccl_destroy()
        self.device.close()


class _NativeStats(SpeculativeStats):
    """``SpeculativeStats`` whose benchmark acceptance (``BenchmarkRunner``'s ``accepted_drafts``) goes to the native
    executor, which accepts the drafts."""

    def __init__(self, executor, stats: SpeculativeStats) -> None:
        super().__init__(stats.draft_tokens)
        self._executor = executor

    @property
    def benchmark_accepted_drafts(self) -> int | None:
        return self._executor.fixed_acceptance

    @benchmark_accepted_drafts.setter
    def benchmark_accepted_drafts(self, value: int | None) -> None:
        if getattr(self, "_executor", None) is not None:
            self._executor.fixed_acceptance = value


