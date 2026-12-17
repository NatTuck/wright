"""Run resident prefill/decode benchmarks on this host's Gaudi cards.

uv run --no-default-groups --group gaudi scripts/bench.py --model qwen3_5-gaudi2 \
    --checkpoint /path/to/Qwen3.8-27B-FP8 --output bench/qwen.jsonl
The measurement API lives in resin.bench; model definitions are shared with serving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

# Direct script execution must also make the repository packages importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch.distributed as dist

import resin
from deploy.gaudi_cli import add_gaudi_arguments, apply_gaudi_arguments
from deploy.models import (
    MODEL_SPECS,
    check_cache_types,
    create_runner,
    default_draft_tokens,
    get_model,
    require_checkpoint,
)
from deploy.production import check_production
from resin import Engine, Parallelism, SchedulerConfig
from resin.backend.distributed import DistributedEngine, DistributedWorker
from resin.backend.topology import ParallelGroups
from resin.bench import decode_output_budget

ROOT = Path(__file__).resolve().parents[1]


def apply_log_level(name: str) -> None:
    """Set the NATIVE crates' log level for this process, from a Python level name.

    WHY THIS EXISTS. `crates/resin-py/src/logging.rs::install()` installs the logger and then sets
    `log::set_max_level(LevelFilter::Off)` -- "off until a level is set" -- and `set_log_level` is the only
    thing that raises it. The serving path calls it (`deploy/logs.py:78`, from each rank's
    `setup_logging(rank)`), so the server sees native warnings; the bench never did, so EVERY native
    `log::warn!` / `log::info!` on a bench run was silently dropped. That is how a drafter that produced
    nothing for ~130 verify steps went unnoticed: the warning at `gaudi_ds41.rs:3261` fires at 32 consecutive
    zero-accept steps and prints the column it is about, and the bench had muted it.

    IT IS PROCESS-GLOBAL IN THE RUST CRATE, so it must be called in the PARENT (for anything the parent logs)
    AND IN EACH RANK PROCESS. `resin.process.spawn` uses the `spawn` start method, which does not inherit a Rust
    global: a parent-only call gives a bench log that still shows nothing, which is the worst outcome because it
    looks fixed. `_rank` calls this at the top of the rank's process for exactly that reason.

    The level is the crate's own scale -- a Python logging level int, which `set_log_level` maps to a Rust
    filter (`10` debug, `20` info, `30` warn, `40` error, anything above error OFF). `CRITICAL` (50) therefore
    SILENCES native records; it does not mean "critical only".
    """
    import logging

    level = getattr(logging, name, None)
    if not isinstance(level, int):
        raise ValueError(f"log level {name!r} is not a Python logging level name")
    resin.set_log_level(level)


def _synapse_trace(*args, **kwargs):
    from resin_models_gaudi.synapse.trace import perfetto_trace as synapse_trace

    return synapse_trace(*args, **kwargs)


def _runner(
    model, checkpoint, *, device, groups, cases, options, context_capacity, native_ranks=None
):
    return create_runner(
        get_model(model),
        checkpoint,
        device=device,
        groups=groups,
        native_ranks=native_ranks,
        context_length=context_capacity,
        max_batch_size=max(case.batch_size for case in cases),
        prefill_chunk_size=options["prefill_chunk_size"],
        draft_tokens=options["draft_tokens"],
        gpu_memory_utilization=options["gpu_memory_utilization"],
        assistant_checkpoint=options.get("assistant_checkpoint"),
        cache_types=options.get("cache_types"),
    )


def _dump_arrivals(raw) -> None:
    """Print this rank's gate arrivals (`CCLSKEW` lines) before it leaves. Every exit path calls it: a follower
    leaves from `worker.serve()`, not from the end of `_run_rank`, and the skew needs all four rings."""
    dump = getattr(getattr(raw, "device", None), "ccl_dump_arrivals", None)
    if dump is None:
        return
    try:
        dump()
    except Exception:  # noqa: BLE001 - a diagnostic must never decide the run's fate
        pass


def _say(line: str) -> None:
    """Print a diagnostic line and swallow EVERYTHING, including a broken stream.

    `print` raises `BrokenPipeError` when the launcher is gone, and that is the realistic case for an exit-path dump:
    on the follower path it lands immediately before `os._exit(0)`, so an unguarded print turns a clean exit into a
    traceback and a nonzero status, and on the driver path it propagates after the report is written. A diagnostic
    that can decide the run's fate is not a diagnostic.
    """
    try:
        print(line, flush=True)
    except Exception:  # noqa: BLE001 - see above: the dump must never decide the run's fate
        pass


def _dump_draft_times(raw) -> None:
    """Print the draft policy's own measured step times as one `DRAFTTIMES {json}` line per rank.

    WHY IT IS DUMPED AT ALL. `Ds41Executor.draft_step_times` is `{(kind, bucket): (ms, samples)}` from the policy's
    own `StepTimes` -- the same numbers `DraftChoice::rates` compares when it decides whether a step drafts. A
    property nobody prints is not an instrument, and the question it answers cannot be answered from a step-time
    histogram: `wedge3`'s decode steps were 12.1-13.2 ms, which is the PLAIN step at that shape, so a median over the
    boot says nothing about either population -- and only the table's `kind` separates "drafted and was rejected"
    from "never drafted". `('verify', *)` absent means drafting never happened.

    WHAT THE NUMBERS ARE, AND ARE NOT. The span `measured_step` records is **submission to the read of the samples**,
    so under overlap it includes the engine's work between the two calls, and with `engram="card"` a plain step's
    span covers two calls. These are the POLICY's decision inputs, not the step costs: a comparison of two buckets
    here is biased by that span, and the bias runs against drafting -- so `('plain', N)` is the honest comparison for
    a verify bucket of the same COLUMNS (`rows * (draft_tokens + 1)`), read with that caveat and against the step
    times from the TIMINGS lines, not in place of them.

    ENV-GATED (`RESIN_DS41_DRAFT_TIMES=1`; `"0"` is OFF, as everywhere else in this tree) and the gate is first, so
    an unset boot pays nothing. Called on the same two exit paths as `_dump_arrivals`: a follower leaves from
    `worker.serve()`, and the table must be printed there too, not only at the end of `_run_rank`. NOTE the driver's
    dump sits AFTER the `finally`, so a driver whose run raised prints no DRAFTTIMES at all: an artifact with a failed
    driver and empty follower lines means the RUN failed, not that the instrument broke.
    """
    if os.environ.get("RESIN_DS41_DRAFT_TIMES") in (None, "", "0"):
        return
    try:
        table = getattr(getattr(raw, "executor", None), "draft_step_times", None)
        if table is None:
            # NOT an empty table: no accessor is a stale binary or a non-DS41 model, and a follower's genuine empty
            # table prints `DRAFTTIMES {}`. Three different causes must not read the same.
            _say(f"DRAFTTIMES unavailable: no draft_step_times on {type(raw).__name__}")
            return
        flat = {f"{kind}:{bucket}": [round(ms, 3), count] for (kind, bucket), (ms, count) in dict(table).items()}
        _say(f"DRAFTTIMES {json.dumps(flat, sort_keys=True)}")
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never decide the run's fate
        _say(f"DRAFTTIMES unavailable: {exc}")


def _asked_cards() -> list[int] | None:
    """`RESIN_CARD_MAP` as a list, or None when unset -- the pin the run was ASKED for.

    Read through the one parser the launcher uses (`runtime.card_map`), so a malformed map fails here with
    the same message it fails with at the claim. Recorded beside what the device gave: `card_map` is the
    request, `module`/`accel` are the fact.
    """
    from resin_models_gaudi.synapse.runtime import card_map

    mapping = card_map()
    return None if mapping is None else list(mapping)


def _card_metadata(card) -> dict[str, Any]:
    """The card fields of a rank's metadata: which card this rank ran on, and which map it was asked for.

    `module` is read from the DEVICE -- the card this rank actually holds -- and not from the environment:
    a pin that could silently degrade to "first accepted" is worse than no pin, and the only way to know it
    did not is to record what the device gave. `card_map` is what was ASKED (`RESIN_CARD_MAP`, None when
    unset), beside `step_transport` and `native_log_level` for the same reason: a run whose cards are not
    recorded cannot be compared to one whose are.
    """
    return {
        "card_map": _asked_cards(),
        "module": None if card is None else card.module,
        "accel": None if card is None else card.accel,
        "pci": None if card is None else card.pci,
    }


def _card_identity(output, rank: int) -> dict[str, Any] | None:
    """`(module, accel, pci)` of the card rank `rank` held, from the file it wrote before it ran.

    One file a rank, like `binding-{rank}.json`, and for the same reason: a rank that exits from the
    dispatch, or never claimed a card, leaves no file, and a missing file is a fact about the run rather
    than an error in the reader. All three fields are recorded because they are three different
    numberings of one card: the module is the identity, the accel index is the `/sys/class/accel` path
    `rg_init` is given, and the PCI address is what the NUMA binding and `hl-smi` name. A reader that has
    only one of them has to convert, and converting between these is what `03-porting.md` §3.7 forbids.
    """
    path = Path(output).with_name(f"card-{rank}.json")
    if not path.exists():
        return None
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(found, dict):
        return None
    return {key: found.get(key) for key in ("module", "accel", "pci")}


def hl_smi_map(timeout: float = 10.0) -> dict[str, int] | None:
    """The vendor tool's own `index -> module_id`, MEASURED once, or None when it cannot be read.

    WHY THE LAUNCHER RECORDS IT. The module id is the identity, but every dump we compare a run against
    (`hl-smi`, an operator's screenshot, a stall report) names cards by `hl-smi`'s **index**, which is a
    host index in a different numbering: on this box `hl-smi -Q index,module_id` reads `0->6, 1->7, 2->4,
    3->5`, so a rank pinned to module 4 is the card `hl-smi` calls index **2**. A `.meta` that does not
    say that cannot be read beside an `hl-smi` dump without the reader converting -- which is the class of
    mistake this exists to remove.

    It is a `-Q` read-out and not a memory read, taken ONCE in the parent before any rank claims a card,
    so it cannot land in a startup or teardown window; it is best effort and never fatal, and a run that
    could not read it records `null` rather than a guess. The index numbering is NOT stable across a
    reboot and the module ids are (`03-porting.md` §3.7), which is exactly why the measured map is
    recorded with the run instead of being assumed from a document.
    """
    import subprocess

    try:
        out = subprocess.run(
            ["hl-smi", "-Q", "index,module_id", "-f", "csv"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    # STRING KEYS: the record is JSON, where an object's keys are strings, so a map that came back as
    # `{0: 6}` would compare unequal to the same map after a round trip through the file -- and a record
    # that changes shape when it is written down is a record two readers disagree about.
    mapping: dict[str, int] = {}
    for line in out.stdout.splitlines()[1:]:  # the first line is the header
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 2:
            continue
        try:
            mapping[fields[0]] = int(fields[1])
        except ValueError:
            continue
    return mapping or None


def _result_callback(report_path):
    """Keep a valid snapshot of completed cases and print untimed progress."""
    records = []
    path = Path(report_path)

    def save(record):
        records.append(record)
        pending = path.with_suffix(path.suffix + ".tmp")
        pending.write_text(json.dumps(records))
        pending.replace(path)
        print("[bench-result] " + json.dumps(record), flush=True)

    return save


def _decode_budget(options, raw=None):
    overlap = options.get("overlap", True) and (
        raw is None or callable(getattr(raw, "enqueue", None))
    )
    config = getattr(raw, "runner_config", None)
    return decode_output_budget(
        warmup_steps=options["warmup_steps"],
        measure_steps=options["measure_steps"],
        draft_tokens=options["draft_tokens"],
        overlap=overlap,
        trace_passes=2 + int(overlap) if options.get("trace_dir") else 0,
        cache_write_lookahead_tokens=getattr(
            config, "cache_write_lookahead_tokens", None
        ),
    )


def _context_capacity(cases, options):
    # Preserve existing untraced graph geometry. Traced cohorts additionally
    # reserve the continuation guard through their last requested completion.
    headroom = (options["warmup_steps"] + options["measure_steps"] + 4) * (
        options["draft_tokens"] + 1
    )
    if options.get("prompt_files"):
        headroom = max(
            headroom, options["text_output_tokens"] + options["draft_tokens"]
        )
    if options.get("trace_dir") and any(case.phase == "decode" for case in cases):
        headroom = max(headroom, _decode_budget(options))
    return max(case.context_length for case in cases) + headroom


def _engine_capacity(cases, options) -> int:
    """The Engine's ``context_length``: the cases' own capacity, or the stated ``--context-capacity`` when larger.

    TWO QUANTITIES, TWO NAMES. A case's ``context_length`` is a PROMPT LENGTH -- the harness builds and prefills a
    prompt that long -- while the Engine's capacity is how much context the KV arena and the scheduler admit. They
    are equal in a sweep that walks up to its capacity, and they are NOT equal when the point of the run is to
    admit the shipping 512k capacity without spending four minutes prefilling 512k tokens: a correctness boot at
    512k capacity with 3k and 20k prompts states the capacity and leaves the prompts small.

    It may never be SMALLER than the cases need: a capacity below the longest prompt plus its generated positions
    is a run the Engine would refuse at admission (or worse, admit and overrun), so it is refused here, by name.
    """
    derived = _context_capacity(cases, options)
    stated = options.get("context_capacity")
    if stated is None:
        return derived
    if stated < derived:
        raise ValueError(
            f"--context-capacity {stated} is below what these cases need ({derived} = the longest prompt "
            f"{max(case.context_length for case in cases)} + {derived - max(case.context_length for case in cases)}"
            " generated positions)"
        )
    return stated


def _resolved_prefix_cache(cases, options) -> bool:
    """The Engine's `prefix_cache` option, resolved once, so the production gate and the Engine cannot disagree.

    ONE EXPRESSION, ONE PLACE: an omitted `--prefix-cache` is not a cache-less run -- the grid keeps its prompts in
    the cache, and a case that shares a prefix needs it -- so a gate reading the raw flag would refuse a run that
    the Engine then serves WITH a cache, and a gate reading anything else would pass a run the Engine serves
    without one. The production gate calls this at all three places it runs (the parent's
    `_validate_configuration`, and `_rank` before it claims a card) and so does the Engine's own option.
    """
    return (
        bool(options.get("prefix_cache"))
        or bool(options.get("grid"))
        or any(case.shared_prefix_tokens for case in cases)
    )


def _cache_preflight(raw, cases, options, groups=None):
    """Reject a partial decode cohort before spending time on capture or prefill."""
    plan = getattr(raw, "cache_capacity_plan", None)
    layout = getattr(raw, "cache_layout", None)
    if layout is None:
        return cases
    requirements = []
    for case in cases:
        context = case.context_length
        if case.phase == "decode":
            if options.get("trace_dir"):
                # Include the same output reservation as admission, plus actual
                # cache writes beyond the final public token position.
                config = getattr(raw, "runner_config", None)
                lookahead = getattr(
                    config, "cache_write_lookahead_tokens", options["draft_tokens"]
                )
                context += _decode_budget(options, raw) + lookahead
            elif options.get("prompt_files"):
                context += options["text_output_tokens"] + options["draft_tokens"]
            else:
                context += (options["warmup_steps"] + options["measure_steps"] + 1) * (
                    options["draft_tokens"] + 1
                ) + options["draft_tokens"]
        parents = layout.estimated_parent_count(
            [context] * case.batch_size, shared_prefix_tokens=case.shared_prefix_tokens
        )
        requirements.append(
            dict(
                **asdict(case),
                peak_context=context,
                required_parents=parents,
            )
        )
    rank = 0 if groups is None else groups.rank
    print(
        "[bench-cache] "
        + json.dumps(
            dict(
                rank=rank,
                capacity=None if plan is None else asdict(plan),
                parent_capacity=layout.parent_capacity,
                cases=requirements,
            )
        ),
        flush=True,
    )
    failures = [
        f"rank {rank} {row['phase']} ctx={row['context_length']} "
        f"batch={row['batch_size']} needs {row['required_parents']} cache parents, "
        f"capacity={layout.parent_capacity} (peak context {row['peak_context']})"
        for row in requirements
        if row["required_parents"] > layout.parent_capacity
    ]
    errors = [failures]
    if groups is not None and groups.domain.size > 1:
        errors = [None] * groups.domain.size
        groups.distributed.all_gather_object(
            errors, failures, group=groups.domain.handle
        )
    failures = [failure for values in errors if values for failure in values]
    if failures and options.get("skip_unfit"):
        print("[bench-cache] skipped: " + "; ".join(failures), flush=True)
        unfit = {
            (row["phase"], row["context_length"], row["batch_size"])
            for row in requirements
            if row["required_parents"] > layout.parent_capacity
        }
        return [
            case
            for case in cases
            if (case.phase, case.context_length, case.batch_size) not in unfit
        ]
    if failures:
        raise ValueError("benchmark cache preflight failed: " + "; ".join(failures))
    return cases


def _text_workloads(raw, spec, checkpoint, options) -> list:
    """The real-text workloads: every prompt file with every sampling mode and seed."""
    from deploy.models import create_recipe
    from resin.bench import TextWorkload
    from resin.recipe import Message, RenderOptions, Role, Text

    if not options.get("prompt_files"):
        return []
    recipe = create_recipe(
        spec,
        checkpoint,
        runner=raw,
        tokenizer_checkpoint=options.get("tokenizer_checkpoint"),
    )
    render_options = RenderOptions(**options["render_options"])

    def render(instruction: str, passage: str) -> list[int]:
        message = Message(Role.USER, [Text(f"{instruction}\n\n{passage}")])
        return list(recipe.render([message], options=render_options).token_ids)

    workloads = []
    for name, path in options["prompt_files"].items():
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        fitted: dict[tuple[int, int], list[int]] = {}

        def prompts(index: int, context: int, rows=rows, fitted=fitted) -> list[int]:
            """A passage cut from its start so that the rendered prompt fills the context. A
            passage that is too short gives way to the next one that is long enough."""
            index %= len(rows)
            if (index, context) not in fitted:
                instruction = rows[index]["instruction"]
                keep = context - len(render(instruction, ""))
                for offset in range(len(rows)):
                    ids = recipe.tokenizer.encode(
                        rows[(index + offset) % len(rows)]["text"]
                    )
                    if keep <= len(ids):
                        break
                else:
                    raise ValueError(
                        f"no passage has the {keep} tokens of context {context}"
                    )
                while True:
                    tokens = render(instruction, recipe.tokenizer.decode(ids[:keep]))
                    if len(tokens) <= context:
                        break
                    keep -= len(tokens) - context
                fitted[index, context] = tokens
            return fitted[index, context]

        common: dict[str, Any] = dict(
            prompts=prompts,
            stop_token_ids=tuple(recipe.stop_token_ids),
            output_tokens=options["text_output_tokens"],
            steps=options["text_steps"],
        )
        for mode in options["text_modes"]:
            if mode == "greedy":
                workloads.append(TextWorkload(name=f"{name}/greedy", **common))
                continue
            for seed in options["text_seeds"]:
                workloads.append(
                    TextWorkload(
                        name=f"{name}/sampled",
                        temperature=options["temperature"],
                        top_k=options["top_k"],
                        top_p=options["top_p"],
                        seed=seed,
                        **common,
                    )
                )
    return workloads


# a grid prompt is the grid's context and then the template's closing tokens; the capacity
# and the cache checks reserve this many for them
GRID_TAIL_TOKENS = 256
# the families whose runner switches its drafts at run time (``drafting``)
SWITCHED_DRAFT_FAMILIES = ("deepseek_v41",)


def _grid_texts(raw, spec, checkpoint, options, grid) -> list:
    """The grid's text workloads: every prompt file with every sampling mode and seed, and the
    prompt stream of each row (``resin.bench.GridText``). Row r takes passage r mod n of its
    file (n passages), from a token offset that differs for each r div n."""
    import numpy as np

    from deploy.models import create_recipe
    from resin.bench import GridText, grid_rows
    from resin.recipe import Message, RenderOptions, Role, Text

    recipe = create_recipe(
        spec,
        checkpoint,
        runner=raw,
        tokenizer_checkpoint=options.get("tokenizer_checkpoint"),
    )
    render_options = RenderOptions(**options["render_options"])

    def render(instruction: str, passage: str) -> list[int]:
        message = Message(Role.USER, [Text(f"{instruction}\n\n{passage}")])
        return list(recipe.render([message], options=render_options).token_ids)

    longest = max(grid.cells())
    rows_needed = grid_rows(grid)
    texts = []
    for name, path in options["prompt_files"].items():
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        first, second = (render(rows[0]["instruction"], p) for p in ("x", "y"))
        size = 0
        while size < min(len(first), len(second)) and first[-1 - size] == second[-1 - size]:
            size += 1
        tail = tuple(first[len(first) - size :])
        if not tail or len(tail) > GRID_TAIL_TOKENS:
            raise ValueError(f"{name}: the template's closing tokens are {len(tail)} tokens")
        slots = -(-rows_needed // len(rows))  # offsets per passage
        encoded: dict[int, list[int]] = {}
        streams: dict[int, np.ndarray] = {}

        def stream(row: int, length: int, rows=rows, encoded=encoded, streams=streams, tail=tail):
            if row not in streams:
                index, slot = row % len(rows), row // len(rows)
                if index not in encoded:
                    # a passage too short for every slot takes the next passages after it
                    text, ids, extra = rows[index]["text"], [], 0
                    while True:
                        ids = recipe.tokenizer.encode(text)
                        if len(ids) >= longest + 256 * slots or extra == len(rows) - 1:
                            break
                        extra += 1
                        text += "\n\n" + rows[(index + extra) % len(rows)]["text"]
                    encoded[index] = ids
                ids = encoded[index]
                step = max(1, (len(ids) - longest) // slots)
                start = slot * step
                piece = ids[start : start + longest]
                prompt = render(rows[index]["instruction"], recipe.tokenizer.decode(piece))
                if tuple(prompt[len(prompt) - len(tail) :]) != tail:
                    raise ValueError(f"{name} row {row}: the prompt does not end with the closing tokens")
                body = prompt[: len(prompt) - len(tail)]
                if len(body) < longest:
                    raise ValueError(
                        f"{name} row {row}: passage {index} from token {start} gives "
                        f"{len(body)} of the {longest} prompt tokens"
                    )
                streams[row] = np.asarray(body, dtype=np.uint32)
            return streams[row][:length]

        from resin.bench import TextWorkload

        def workload(mode: str, seed: int | None) -> TextWorkload:
            sampled = mode != "greedy"
            return TextWorkload(
                name=f"{name}/{mode}",
                prompts=lambda index, context: [],
                stop_token_ids=tuple(recipe.stop_token_ids),
                output_tokens=options["text_output_tokens"],
                steps=options["text_steps"],
                temperature=options["temperature"] if sampled else 0.0,
                top_k=options["top_k"] if sampled else None,
                top_p=options["top_p"] if sampled else 1.0,
                seed=seed,
            )

        for mode in options["text_modes"]:
            seeds = [None] if mode == "greedy" else options["text_seeds"]
            for seed in seeds:
                texts.append(GridText(workload(mode, seed), stream, tail))
    return texts


def draft_name(spec, draft_tokens: int, assistant) -> str:
    """A draft configuration's name in the results: none, mtpK, dsparkK, dflashK or dspineK."""
    if not draft_tokens:
        return "none"
    if spec.family in ("deepseek_v41", "mistral_large4"):
        return f"dspark{draft_tokens}"
    if assistant is None:
        return f"mtp{draft_tokens}"
    config = json.loads((Path(assistant) / "config.json").read_text())
    kind = (
        "dspine"
        if (config.get("dflash_config") or {}).get("selected_prefix_code_bridge")
        else "dflash"
    )
    return f"{kind}{draft_tokens}"


def _empty_report(path) -> None:
    """Write the empty result file a follower rank leaves behind -- and never let THIS be the traceback.

    A rank that dies takes the harness's temp directory with it, so the `finally` block's write raised
    `FileNotFoundError: .../results.json` on every surviving rank and printed a second traceback after the real
    one. Two tracebacks where the second is a cleanup artifact is how a harness failure gets read as the
    verdict; recreate the directory and swallow only that.
    """
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("[]")
    except OSError:
        pass


def _rank(
    rank,
    port,
    report_path,
    model,
    checkpoint,
    case_values,
    topology,
    options,
):
    """A rank's process: it refuses a non-production configuration first, then takes a free visible card and
    binds to its node."""
    # THE NATIVE LOG LEVEL, IN THIS PROCESS. `spawn` does not inherit a Rust global, so a parent-only call
    # leaves the ranks blind -- which is the state this whole change exists to end. Before anything can log.
    apply_log_level(options.get("native_log_level") or "WARNING")
    run = (rank, port, report_path, model, checkpoint, case_values, topology, options)
    from resin.bench import BenchCase

    # THE PRODUCTION INVARIANTS, IN THE PROCESS THAT CLAIMS THE CARD AND BEFORE THE CLAIM -- nothing above or
    # below this line may take a card first. `run_benchmark` refuses a violating configuration in the parent,
    # before it spawns any rank (`_validate_configuration`), so this call cannot be the first refusal; what it
    # adds is the ordering where the card is actually taken, and it is the same guarantee for a caller that
    # drives this rank directly. Capacity comes from the cases and the prefix cache is resolved exactly as the
    # Engine resolves it; the verdict is handed to `_run_rank`, so the refusal here and the artifact's
    # `production_check` metadata are ONE decision rather than two computations that could disagree.
    cases = [BenchCase(**case) for case in case_values]
    context_capacity = _engine_capacity(cases, options)
    production_check = check_production(
        get_model(model),
        draft_tokens=options["draft_tokens"],
        context_capacity=context_capacity,
        prefix_cache=_resolved_prefix_cache(cases, options),
    )
    from resin_models_gaudi.synapse.runtime import claim_card

    if options.get("trace_dir"):
        # BEFORE claim_card: it opens the device, and Synapse loads its profiler plugin only when
        # HABANA_PROFILE is set at the first Synapse call. Enabled later, the plugin is never loaded
        # and synProfilerStart returns status=18 (synUnsupported) from libSynapse's stub.
        from resin_models_gaudi.synapse.trace import enable_profiler

        enable_profiler(Path(tempfile.mkdtemp(prefix="resin-synapse-profiler-")))

    with claim_card(rank, numa=options["numa"]) as claim:
        if claim is None:
            raise RuntimeError(f"rank {rank} found no free Gaudi card")
        Path(report_path).with_name(f"binding-{rank}.json").write_text(
            json.dumps(None if claim.binding is None else asdict(claim.binding))
        )
        # THE CARD THIS RANK GOT, WHICH IS A DIFFERENT FACT FROM THE ONE IT ASKED FOR. `card-{rank}.json` is
        # per rank like `binding-{rank}.json`, and the parent reads them all into one `cards` field: without
        # it a run records its rank and not its module, so it cannot be compared to a run whose cards are
        # known -- which is every card-versus-code-path question we have.
        Path(report_path).with_name(f"card-{rank}.json").write_text(
            json.dumps(
                {
                    "module": claim.card.module,
                    "accel": claim.card.accel,
                    "pci": claim.card.pci,
                }
            )
        )
        return _run_rank(
            *run,
            device=f"hpu:{claim.card.accel}",
            context_capacity=context_capacity,
            production_check=production_check,
            card=claim.card,
        )


def _run_rank(
    rank,
    port,
    report_path,
    model,
    checkpoint,
    case_values,
    topology,
    options,
    device,
    *,
    context_capacity,
    production_check,
    card=None,
):
    """A rank's work, on its claimed card. `context_capacity` and `production_check` come from `_rank`, which ran
    the production gate BEFORE it claimed the card: the capacity the gate judged is the capacity the Engine is
    built for, and the verdict is what the artifact records."""
    from resin.bench import (
        BenchCase,
        BenchmarkRunner,
        distributed_reducer,
        run_sweep,
    )

    spec = get_model(model)
    groups = native = None
    if topology.world_size > 1 and options.get("step_transport") == "native":
        from resin._resin import GaudiRanks

        # the native rank group: HCCL, the capacity and barriers at the start, then each runner call; no Gloo
        native = GaudiRanks(
            options["native_path"], options["native_token"], rank, topology.world_size, timeout=3600.0
        )
    elif topology.world_size > 1:
        # A Gloo control plane; the runner owns HCCL. Loading takes minutes per rank.
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=topology.world_size,
            timeout=timedelta(minutes=60),
        )
        groups = ParallelGroups.create(
            topology, device_backend="gloo", timeout=timedelta(minutes=60)
        )
    cases = [BenchCase(**case) for case in case_values]
    prefill_budget = (
        max(case.batch_size for case in cases) * options["prefill_chunk_size"]
    )
    # `capacity` is `_rank`'s: the value the production gate judged is the value the Engine is built for, so the
    # two cannot drift. `production_check` is that gate's verdict, which goes into the artifact's metadata.
    capacity = context_capacity
    if rank == 0:
        print(f"[bench] loading {model} over {topology.world_size} cards", flush=True)
    started = time.perf_counter()
    raw = _runner(
        model,
        checkpoint,
        device=device,
        groups=groups,
        cases=cases,
        options=options,
        context_capacity=capacity,
        native_ranks=native,
    )
    # THE EVIDENCE A FOLLOWER OTHERWISE NEVER WRITES. `_capture_diag` runs only when a STEP returns an error, and
    # a rank blocked in `receive()` never returns one -- so a wedge used to leave the blocked ranks with nothing
    # written (one wedge produced one capture out of four ranks). The launcher already signals the survivors
    # (`ProcessContext._reap`: SIGTERM, a grace, SIGKILL); this is the receiver. Registered here because the
    # device exists from this point, and every state worth capturing is after it.
    from resin.process import capture_on_terminate

    capture_on_terminate(raw.device.diag_capture)
    # A batch is a cohort per attention replica; never exceed the runner's
    # supported flattened row count when prefill spans several requests.
    prefill_budget = min(prefill_budget, raw.runner_config.max_batch_tokens)
    cases = _cache_preflight(raw, cases, options, groups)
    observed = BenchmarkRunner(raw, accepted_drafts=options["accepted_drafts"])
    # The runners compile and load every Synapse recipe during construction.
    synchronize = raw.device.sync
    synchronize()
    loaded_seconds = time.perf_counter() - started
    if rank == 0:
        print(f"[bench] runner ready in {loaded_seconds:.1f}s", flush=True)
    overlap = options.get("overlap", True) and callable(getattr(raw, "enqueue", None))
    metadata = {
        **options["metadata"],
        "model": model,
        "checkpoint": str(checkpoint),
        "hardware": f"{spec.gpu} (Gaudi2, Synapse {raw.device.driver_version})",
        "parallelism": {
            axis: getattr(topology, axis)
            for axis in ("world_size", "attn_dp", "attn_tp", "cp", "ep")
        },
        "graphs": {"prefill": "synapse_recipes", "decode": "synapse_recipes"},
        "quant": "checkpoint",
        "expert_backend": "none",
        "load_seconds": loaded_seconds,
        "overlap": overlap,
        "timing": "continuous_completions" if overlap else "synchronized_steps",
        # WHICH TRANSPORT THIS NUMBER WAS MEASURED ON, in the artifact and not only in the command line. The
        # bench's default was Gloo while the server's was socket, so a result whose transport was not written
        # down is a result that silently answered a different question. `step_transport` is what was ASKED for
        # (possibly "auto"); `step_transport_resolved` is set below, from the object that was built.
        "step_transport": options.get("step_transport"),
        # THE NATIVE LOG LEVEL THIS RUN RAN AT. A run whose native warnings were silenced must say so, for the
        # same reason the transport is recorded: a number measured with the diagnostics off is a different
        # question answered, and `CRITICAL` silences them entirely.
        "native_log_level": options.get("native_log_level"),
        "prefill_chunk_size": options["prefill_chunk_size"],
        "context_capacity": capacity,
        "max_batch_tokens": prefill_budget,
        **_card_metadata(card),
    }
    if options.get("grid"):
        metadata["grid"] = {
            key: options["grid"][key]
            for key in ("row_contexts", "row_streams", "column_contexts", "column_streams", "reuse")
        }
    engine_options: dict[str, Any] = dict(
        max_running_requests=max(case.batch_size for case in cases),
        context_length=capacity,
        # the grid keeps its prompts in the prefix cache
        prefix_cache=_resolved_prefix_cache(cases, options),
        enable_overlap=options.get("overlap", True),
        scheduler_config=SchedulerConfig(
            max_batch_tokens=prefill_budget,
            prefill_chunk_size=options["prefill_chunk_size"],
        ),
    )
    if native is not None and rank > 0:
        raw.serve()  # rank 0's native executor sends every runner call
        os._exit(0)
    # THE STEP TRANSPORT, INCLUDING THE ONE PRODUCTION SHIPS. `DistributedWorker(observed, groups)` with no
    # transport makes a `GlooStepTransport` itself, and that was the bench's only non-native option -- so every
    # decode number this harness produced was measured on Gloo while `deploy/serving.py` defaults to `auto`, which
    # `create_step_transport` resolves to SOCKET on a one-host, attention-DP-1 replica (the 4-card preset). One
    # factory call here, so `auto`/`socket`/`gloo` all reach the same construction the server uses.
    transport = None
    if groups is not None and options.get("step_transport") in ("auto", "gloo", "socket"):
        from resin.backend.step_transport import create_step_transport

        transport = create_step_transport(
            groups, options["step_transport"], timeout=3600.0
        )
    # The resolved transport, BY NAME, for every mode. `auto` is a request, not an answer, and the artifact has to
    # say which of the two it got -- so this is set from the thing that was actually built, not from the option.
    # `native` has no `StepTransport` (rank 0's native executor sends every runner call), which is why it is named
    # here rather than left to `None`: `None` means one card with no distributed worker at all, and a `native` run
    # answering `None` would say "nothing was transported" about a run that transported every call.
    metadata["step_transport_resolved"] = (
        "native" if native is not None else (None if transport is None else type(transport).__name__)
    )
    worker = (
        None
        if groups is None
        else DistributedWorker(observed, groups, transport=transport)
    )
    if groups is not None and worker is not None and not groups.is_driver:
        worker.serve()
        _dump_arrivals(raw)  # a follower leaves here, so its ring must be printed here
        _dump_draft_times(raw)
        os._exit(0)
    metadata["production_check"] = production_check
    engine = (
        Engine(observed, **engine_options)
        if worker is None
        else DistributedEngine(worker, **engine_options)
    )
    try:
        # THE CP4 TAIL BOUNDARY, same shape and same reason as the needle gate below: it is a gate whose two
        # arms are two PROCESSES (the CP4 switch is an environment variable), so it needs the harness that
        # already owns the ranks, the model load and the card claim.
        # THE INDEPENDENT-ORACLE GATE: llama.cpp's greedy ids against Wright's, five short prompts. Same shape
        # as the two modes below, and for the same reason -- it needs the ranks, the model load and the card
        # claim, which only this harness owns.
        # TEACHER-FORCING: the reference's continuation walked as a growing prefill, one token a step. Cheaper
        # than the oracle gate (no decode loop) and it separates a path-independent defect from an
        # indifference-band flip without needing the reference's margins.
        if os.environ.get("RESIN_TF_N") or os.environ.get("RESIN_TF_OUT"):
            from scripts.oracle_mode import run_teacher_force

            if groups is not None and not groups.is_driver:
                _empty_report(report_path)
                raise SystemExit(0)
            try:
                if rank == 0:
                    run_teacher_force(engine, raw, spec, checkpoint, options)
            finally:
                _empty_report(report_path)
            raise SystemExit(0)
        if os.environ.get("RESIN_ORACLE_REFERENCE") or os.environ.get("RESIN_ORACLE_DUMP_NEEDLE"):
            from scripts.oracle_mode import run_oracle

            if groups is not None and not groups.is_driver:
                _empty_report(report_path)
                raise SystemExit(0)
            try:
                if rank == 0:
                    run_oracle(engine, raw, spec, checkpoint, options)
            finally:
                _empty_report(report_path)
            raise SystemExit(0)
        if os.environ.get("RESIN_TAIL_BOUNDARY_ARM"):
            from scripts.tail_boundary import run_tail_boundary

            arm = os.environ["RESIN_TAIL_BOUNDARY_ARM"]
            if groups is not None and not groups.is_driver:
                _empty_report(report_path)
                raise SystemExit(0)
            try:
                if rank == 0:
                    run_tail_boundary(engine, raw, spec, checkpoint, options, arm)
            finally:
                _empty_report(report_path)
            raise SystemExit(0)
        # THE SEQUENCE GATE: many requests, one loaded engine, no reboots -- cold/warm/shared-prefix/mixed/batch
        # arms and multi-suite runs (3k ordinary path, 20k CP4, 217k integration). Env-switched like the modes
        # below, and it needs this harness for the ranks, the model load and the card claim.
        if os.environ.get("RESIN_PREFILL_SEQ"):
            from scripts.prefill_seq import run_prefill_seq

            if groups is not None and not groups.is_driver:
                _empty_report(report_path)
                raise SystemExit(0)
            try:
                if rank == 0:
                    run_prefill_seq(engine, raw, spec, checkpoint, options)
            finally:
                _empty_report(report_path)
            raise SystemExit(0)
        # THE 20k PREFILL GATE: solo vs batch-2 on the SAME request, plus the oracle's first token. Env-switched
        # for the same reason as the modes below (an option is dropped through three signatures), and it needs
        # this harness for the ranks, the model load and the card claim.
        if os.environ.get("RESIN_PREFILL_GATE"):
            from scripts.prefill_gate import run_prefill_gate

            if groups is not None and not groups.is_driver:
                _empty_report(report_path)
                raise SystemExit(0)
            try:
                if rank == 0:
                    run_prefill_gate(engine, raw, spec, checkpoint, options)
            finally:
                _empty_report(report_path)
            raise SystemExit(0)
        # THE CP4 POOL PROBE: one boot that both confirms the restored-prefix pool seed (a cache-hit prefill on
        # a dirtied pool, with a seed-off negative control) and samples the intermittent decode flip
        # (cold vs cache-hit arms, six repeats, the control prompt and the batch cohort). See
        # scripts/cp4_pool_probe.py.
        if os.environ.get("RESIN_CP4_POOL_PROBE"):
            from scripts.cp4_pool_probe import run_cp4_pool_probe

            if groups is not None and not groups.is_driver:
                _empty_report(report_path)
                raise SystemExit(0)
            try:
                if rank == 0:
                    run_cp4_pool_probe(engine, raw, spec, checkpoint, options)
            finally:
                _empty_report(report_path)
            raise SystemExit(0)
        # THE MIXED-LENGTH PREFILTER GATE: one long row turns pfsel on while one short row keeps sparse off,
        # gating c01edf0's per-column ix_visc on device (see scripts/mixed_prefilter_gate.py).
        if os.environ.get("RESIN_MIXED_PREFILTER_GATE"):
            from scripts.mixed_prefilter_gate import run_mixed_prefilter_gate

            if groups is not None and not groups.is_driver:
                _empty_report(report_path)
                raise SystemExit(0)
            try:
                if rank == 0:
                    run_mixed_prefilter_gate(engine, raw, spec, checkpoint, options)
            finally:
                _empty_report(report_path)
            raise SystemExit(0)
        # the needle gate is switched by an ENVIRONMENT variable, not an option: `run_benchmark` forwards the
        # options through three signatures and a dict, and one of them drops a key it does not know
        if os.environ.get("RESIN_NEEDLE_DEPTHS"):
            from scripts.needle_mode import run_needle

            # the followers serve the driver's requests and must not fall through to the sweep; every rank
            # leaves the harness's result file behind, because the driver reads it after the spawn
            if groups is not None and not groups.is_driver:
                _empty_report(report_path)
                raise SystemExit(0)
            try:
                if rank == 0:
                    run_needle(engine, raw, spec, checkpoint, options)
            finally:
                _empty_report(report_path)
            raise SystemExit(0)
        if options.get("grid"):
            _run_grid(
                engine,
                raw,
                observed,
                spec,
                checkpoint,
                cases,
                options,
                metadata=metadata,
                report_path=report_path,
                synchronize=synchronize,
                reduce_step=None if groups is None else distributed_reducer(groups),
                gpu_count=topology.world_size,
                budget=prefill_budget,
            )
        else:
            # REAL TEXT ONLY: the sweep measures the workload's passages, with the workload's
            # sampling. There is no synthetic prompt -- a seeded random token sequence is not a
            # text, and a drafter's acceptance on it says nothing about prose or code.
            workloads = _text_workloads(raw, spec, checkpoint, options)
            if not workloads:
                raise ValueError(
                    "the benchmark measures real text: give --prompt-file NAME=PATH "
                    "(scripts/fetch_bench_corpus.py --output bench/corpus)"
                )
            run_sweep(
                engine,
                cases,
                runner=observed,
                workloads=workloads,
                warmup_steps=options["warmup_steps"],
                measure_steps=options["measure_steps"],
                gpu_count=topology.world_size,
                attn_dp=topology.attn_dp,
                synchronize=synchronize,
                reduce_step=None if groups is None else distributed_reducer(groups),
                metadata=metadata,
                on_result=_result_callback(report_path) if rank == 0 else None,
                trace_step=(
                    None
                    if options.get("trace_dir") is None
                    else _synapse_trace(
                        options["trace_dir"],
                        rank,
                        metadata,
                        device=raw.device,
                        decode_passes=2 + int(overlap),
                    )
                ),
            )
    finally:
        # Closing a poisoned domain still tells followers to stop. Preserve the
        # original failure/report if close repeats that same domain error.
        failed = engine.poisoned or sys.exc_info()[0] is not None
        try:
            engine.close()
        except Exception:
            if not failed:
                raise
    # THE SKEW, before this rank goes: its last 128 gate arrivals, so the four ranks' logs can be compared index by
    # index. A collective completes only when every rank has issued it, and no single rank's counters can show that.
    _dump_arrivals(raw)
    _dump_draft_times(raw)
    # Every rank exits together, so the runners release their cards together.
    if native is not None:
        raw.close()  # the followers stop serving
    if groups is not None or native is not None:
        os._exit(0)


def _run_grid(
    engine,
    raw,
    observed,
    spec,
    checkpoint,
    cases,
    options,
    *,
    metadata,
    report_path,
    synchronize,
    reduce_step,
    gpu_count,
    budget,
):
    """The driver's grid (``resin.bench.run_grid``): the cells that the cache checks kept, each
    draft configuration of ``options["grid"]["drafts"]``, the progress file of each row."""
    from resin.bench import Chunking, CrossGrid, DraftConfig, run_grid, set_drafting

    settings = options["grid"]
    grid = CrossGrid(
        **{
            key: tuple(settings[key])
            for key in ("row_contexts", "row_streams", "column_contexts", "column_streams")
        }
    )
    kept = {
        (case.context_length - GRID_TAIL_TOKENS, case.batch_size)
        for case in cases
        if case.phase == "decode"
    }
    rows = raw.runner_config.max_speculative_rows
    drafts = settings["drafts"]
    assistant = options.get("assistant_checkpoint")
    configs = [
        DraftConfig(
            draft_name(spec, k, assistant), k, rows=rows if len(drafts) > 1 and k else None
        )
        for k in drafts
    ]
    switch = None
    if len(configs) > 1:
        if not hasattr(raw, "drafting"):
            raise ValueError(f"{spec.name}'s runner cannot switch its drafts at run time")
        switch = lambda config: set_drafting(  # noqa: E731
            engine, raw, config.draft_tokens > 0, rows
        )
    run_grid(
        engine,
        grid,
        _grid_texts(raw, spec, checkpoint, options, grid),
        runner=observed,
        chunking=Chunking.of(raw, options["prefill_chunk_size"], budget),
        configs=configs,
        switch=switch,
        fits=lambda context, streams: (context, streams) in kept,
        reuse=settings["reuse"],
        phases=options.get("phases", ("prefill", "decode")),
        warmup_steps=options["warmup_steps"],
        gpu_count=gpu_count,
        synchronize=synchronize,
        reduce_step=reduce_step,
        metadata=metadata,
        on_result=_result_callback(report_path),
    )


# the env-switched gates: they bring their own prompts and do not run the sweep
DIAGNOSTIC_MODES = (
    "RESIN_TF_N",
    "RESIN_TF_OUT",
    "RESIN_ORACLE_REFERENCE",
    "RESIN_ORACLE_DUMP_NEEDLE",
    "RESIN_TAIL_BOUNDARY_ARM",
    "RESIN_PREFILL_SEQ",
    "RESIN_PREFILL_GATE",
    "RESIN_CP4_POOL_PROBE",
    "RESIN_MIXED_PREFILTER_GATE",
    "RESIN_NEEDLE_DEPTHS",
)


def _diagnostic_mode() -> bool:
    """Whether this run is one of the env-switched gates rather than a sweep."""
    return any(os.environ.get(name) for name in DIAGNOSTIC_MODES)


def _validate_configuration(model, cases, topology, options):
    from resin.bench import BenchCase

    spec = get_model(model)
    draft_tokens = options["draft_tokens"]
    accepted_drafts = options["accepted_drafts"]
    prefill_chunk_size = options["prefill_chunk_size"]
    numa = options["numa"]
    for name, minimum in (
        ("warmup_steps", 0),
        ("measure_steps", 1),
        ("prefill_chunk_size", 1),
        ("draft_tokens", 0),
    ):
        value = options[name]
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if accepted_drafts is not None and type(accepted_drafts) is not int:
        raise ValueError("accepted_drafts must be an integer or None")
    stated = options.get("context_capacity")
    if stated is not None and (type(stated) is not int or stated < 1):
        raise ValueError("context_capacity must be an integer >= 1, or omitted")
    if not 0 < options["gpu_memory_utilization"] < 1:
        raise ValueError("gpu_memory_utilization must be between zero and one")
    if options.get("native_log_level") not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        raise ValueError(
            "native_log_level must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL, not "
            f"{options.get('native_log_level')!r}"
        )
    check_cache_types(spec, options.get("cache_types"))
    if topology.world_size != spec.world_size:
        raise ValueError(f"{model} runs on {spec.world_size} Gaudi cards")
    if (
        spec.family != "mistral_large4"
        and prefill_chunk_size != spec.prefill_chunk_size
    ):
        raise ValueError(f"{model} prefills in {spec.prefill_chunk_size}-token chunks")
    if numa not in ("auto", "off", "required"):
        raise ValueError("numa must be 'auto', 'off', or 'required'")
    if not cases:
        raise ValueError("the benchmark needs at least one case")
    parsed = [BenchCase(**values) for values in cases]
    if (
        draft_tokens < 0
        or accepted_drafts is not None
        and not 0 <= accepted_drafts <= draft_tokens
    ):
        raise ValueError("accepted drafts must be between zero and draft tokens")
    # THE PRODUCTION INVARIANTS, IN THE PARENT PROCESS, BEFORE A RANK EXISTS. `run_benchmark` calls this before
    # `resin.process.spawn`, and a rank claims a card before it loads a weight (`_rank` -> `claim_card` ->
    # `_run_rank` -> `_runner`), so a violating configuration is refused here at no cost: no card, no load, no
    # artifact. The capacity comes from the cases and the prefix cache as the Engine will resolve it -- the raw
    # `--prefix-cache` flag is NOT that value (see `_resolved_prefix_cache`), and capacity is NOT the case's
    # context length (the harness reserves generated positions on top).
    #
    # `text` holds the knobs `run_benchmark` merges into the option names flat (`prompt_files`,
    # `text_output_tokens`), and the CLI path calls this before that merge; `_context_capacity` reads them flat, so
    # merge here too or the capacity the gate sees would differ from the capacity the runner is built for.
    # THE CAPACITY THE ENGINE WILL ACTUALLY HAVE, which is not always the cases' own: `--context-capacity`
    # states it on its own, and the gate must judge the value the Engine is built for, not the prompts'.
    resolved = {**(options.get("text") or {}), **options}
    if not resolved.get("prompt_files") and not _diagnostic_mode():
        raise ValueError(
            "the benchmark measures real text: give --prompt-file NAME=PATH "
            "(scripts/fetch_bench_corpus.py --output bench/corpus)"
        )
    check_production(
        spec,
        draft_tokens=draft_tokens,
        context_capacity=_engine_capacity(parsed, resolved),
        prefix_cache=_resolved_prefix_cache(parsed, options),
    )


def run_benchmark(
    model: str,
    checkpoint: str | Path,
    cases: list[dict],
    *,
    parallelism: Parallelism | None = None,
    draft_tokens: int | None = None,
    accepted_drafts: int | None = None,
    warmup_steps: int = 5,
    measure_steps: int = 20,
    prefill_chunk_size: int = 4096,
    gpu_memory_utilization: float = 0.9,
    metadata: dict | None = None,
    overlap: bool = True,
    numa: Literal["auto", "off", "required"] = "auto",
    trace_dir: str | None = None,
    assistant_checkpoint: str | Path | None = None,
    progress_path: str | Path | None = None,
    text: dict | None = None,
    step_transport: Literal["auto", "gloo", "socket", "native"] = "auto",
    native_log_level: str = "WARNING",
    cache_types: tuple[str | None, str | None] | None = None,
    grid: dict | None = None,
    prefix_cache: bool | None = None,
    context_capacity: int | None = None,
) -> list[dict]:
    """One load and graph catalog for all compatible points in this sweep.

    ``progress_path`` optionally retains a JSON array of completed cases even
    if a later case or worker fails. It must be a new file. Updates happen
    outside timing; successful results also include worker NUMA placement.
    ``cache_types``: the types of the K and V cache pages (None: the model's); the results' metadata names
    them.
    ``grid``: measure ``resin.bench.run_grid``'s cross grid in place of ``cases`` (these then only size the
    runner and check the cache): the ``CrossGrid`` lists, ``reuse``, and ``drafts``, the draft tokens of each
    configuration (0,K: off and on, one load).
    """
    spec = get_model(model)
    cache_types = check_cache_types(spec, cache_types)
    topology = parallelism or Parallelism()
    if draft_tokens is None:
        draft_tokens = default_draft_tokens(spec, assistant_checkpoint)
    options = dict(
        draft_tokens=draft_tokens,
        accepted_drafts=accepted_drafts,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        prefill_chunk_size=prefill_chunk_size,
        gpu_memory_utilization=gpu_memory_utilization,
        metadata={**(metadata or {}), "cache_types": list(cache_types)},
        cache_types=cache_types,
        overlap=overlap,
        numa=numa,
        trace_dir=trace_dir,
        step_transport=step_transport,
        native_log_level=native_log_level,
        grid=grid,
        prefix_cache=prefix_cache,
        context_capacity=context_capacity,
        assistant_checkpoint=None
        if assistant_checkpoint is None
        else str(assistant_checkpoint),
        **(text or {}),
    )
    _validate_configuration(model, cases, topology, options)
    with tempfile.TemporaryDirectory(prefix="resin-bench-") as directory:
        output = (
            Path(directory) / "results.json"
            if progress_path is None
            else Path(progress_path).expanduser().resolve()
        )
        if progress_path is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x") as stream:
                stream.write("[]")
        port = 0
        # the native rank group's socket (rank 0 listens) and run token
        options["native_path"] = str(Path(directory) / "ranks")
        options["native_token"] = os.urandom(16)
        if topology.world_size > 1:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
        resin.process.spawn(
            _rank,
            args=(
                port,
                output,
                model,
                checkpoint,
                cases,
                topology,
                {**options, "numa": numa},
            ),
            devices=["hpu"] * topology.world_size,
            # A rank binds itself once it holds a card.
            numa="off",
        )
        records = json.loads(output.read_text())
        def _binding(rank: int):
            """One rank's card binding, or None when it never wrote one.

            A DIAGNOSTIC MODE EXITS FROM THE DISPATCH, and a rank that exits there still wrote its binding --
            except when the mode's own work ended the process a different way. Reading unconditionally then
            raised `FileNotFoundError: binding-0.json` AFTER a complete, valid gate report had been written, and
            turned a passing run into exit code 1: the verdict and the harness's bookkeeping are different
            facts and must not share an exit status.
            """
            path = output.with_name(f"binding-{rank}.json")
            if not path.exists():
                return None
            try:
                return json.loads(path.read_text())
            except (OSError, ValueError):
                return None

        placement = {
            "mode": numa,
            "bindings": [_binding(rank) for rank in range(topology.world_size)],
        }
        for rank in range(topology.world_size):
            output.with_name(f"binding-{rank}.json").unlink(missing_ok=True)
        # WHICH MODULE EACH RANK GOT, in one field: `map` is what was asked, `modules` what the device gave,
        # rank by rank. Read the same way the bindings are -- one file a rank, written before the run and
        # removed after it -- so a rank that never claimed a card reads None here instead of moving a column.
        # A run whose cards are not recorded cannot be compared to one whose are.
        devices = [
            _card_identity(output, rank) for rank in range(topology.world_size)
        ]
        cards = {
            "map": _asked_cards(),
            "modules": [None if device is None else device["module"] for device in devices],
            # THE FULL IDENTITY A RANK, so no reader has to convert between numberings: the module (the
            # identity), the accel index `rg_init` was given, and the PCI address the NUMA binding and
            # `hl-smi` name.
            "devices": devices,
            # THE VENDOR TOOL'S OWN NUMBERING, measured once: `{hl-smi index: module id}`. A dump names
            # cards by that index, so a run recorded only in modules cannot be read beside one.
            "hl_smi": hl_smi_map(),
        }
        for rank in range(topology.world_size):
            output.with_name(f"card-{rank}.json").unlink(missing_ok=True)
        for record in records:
            record["numa"] = placement
            record["cards"] = cards
        if progress_path is not None:
            pending = output.with_suffix(output.suffix + ".tmp")
            pending.write_text(json.dumps(records))
            pending.replace(output)
        return records


def write_results(path: str | Path, records: list[dict]) -> None:
    """Append raw points; plotting deliberately resolves repeated points later."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")


def source_metadata() -> dict:
    """Identify the submitted source, including local edits and new source files."""

    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=ROOT)

    try:
        revision = git("rev-parse", "HEAD").decode().strip()
        dirty = bool(git("status", "--porcelain"))
        source = hashlib.sha256(revision.encode())
        source.update(git("diff", "--binary", "HEAD"))
        for name in sorted(
            git("ls-files", "--others", "--exclude-standard").decode().splitlines()
        ):
            path = ROOT / name
            if path.suffix in {".py", ".rs", ".toml", ".lock", ".cu", ".cuh"}:
                source.update(name.encode())
                source.update(path.read_bytes())
        return dict(git_commit=revision, dirty=dirty, source_digest=source.hexdigest())
    except (OSError, subprocess.CalledProcessError):
        return dict(git_commit=None, dirty=None, source_digest=None)


def checkpoint_revision(spec, checkpoint: Path) -> str:
    """The pinned revision, or the commit Hugging Face recorded in a local download."""
    if Path(checkpoint) == spec.path:
        return spec.revision
    recorded = Path(checkpoint) / ".cache/huggingface/download/config.json.metadata"
    try:
        commit = recorded.read_text().split()[0]
    except (OSError, IndexError):
        return f"unpinned:{checkpoint}"
    return commit


def _integers(value: str) -> list[int]:
    try:
        values = [int(part) for part in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            "expected comma-separated positive integers"
        ) from None
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return list(dict.fromkeys(values))


def _integers_or_none(value: str) -> list[int]:
    return [] if value.strip().lower() == "none" else _integers(value)


def _draft_list(value: str) -> list[int]:
    try:
        values = [int(part) for part in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            "expected comma-separated integers >= 0"
        ) from None
    if not values or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError("draft tokens must be integers >= 0")
    return list(dict.fromkeys(values))


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_SPECS, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="local checkpoint directory (required)",
    )
    parser.add_argument(
        "--assistant-checkpoint",
        type=Path,
        help="local assistant/draft checkpoint when required",
    )
    parser.add_argument(
        "--tokenizer-checkpoint",
        type=Path,
        help="local tokenizer directory, for presets whose weights ship without one",
    )
    add_gaudi_arguments(parser)
    for axis in ("world-size", "attn-dp", "attn-tp", "cp", "ep"):
        parser.add_argument(f"--{axis}", type=int)
    parser.add_argument(
        "--phases", default="prefill,decode", help="prefill, decode, or prefill,decode"
    )
    parser.add_argument(
        "--context-lengths",
        type=_integers,
        help="prompt lengths for both phases; phase-specific options take precedence",
    )
    parser.add_argument(
        "--prefill-context-lengths",
        type=_integers,
        help="prefill prompt lengths (default: 4096,8192,16384,32768,65536)",
    )
    parser.add_argument(
        "--decode-context-lengths",
        type=_integers,
        help="initial decode context lengths (default: 8192)",
    )
    parser.add_argument(
        "--context-capacity",
        type=int,
        metavar="TOKENS",
        help="the Engine's context capacity, stated on its own (default: derived from the longest prompt plus "
        "the generated positions the harness reserves). A case's --context-lengths is a PROMPT LENGTH and the "
        "harness prefills it; the capacity is how much context the KV arena and the scheduler admit. Use this "
        "to measure the shipping 512k capacity without prefilling 512k tokens",
    )
    parser.add_argument(
        "--batch-sizes",
        type=_integers,
        help="requests per attention-DP replica for both phases; phase-specific options take precedence",
    )
    parser.add_argument(
        "--prefill-batch-sizes", type=_integers, help="prefill batches (default: 1)"
    )
    parser.add_argument(
        "--decode-batch-sizes",
        type=_integers,
        help="decode batches (default: 1,2,4,8,16,32,64)",
    )
    parser.add_argument("--shared-prefix-tokens", type=int, default=0)
    parser.add_argument(
        "--prefix-cache",
        action="store_true",
        default=None,
        help="force the prefix cache on (the shipping server's default). Otherwise it is on only "
        "for a --grid run or a nonzero --shared-prefix-tokens, which is the historical behaviour; "
        "the flag matters because the cache also sets the checkpoint alignment the prefill chunker "
        "rounds to",
    )
    parser.add_argument(
        "--draft-tokens",
        type=_draft_list,
        help="draft positions; defaults to model configuration. With --grid, 0,K measures "
        "each cell with the drafts off and on in one load (DeepSeek-V4.1: its DSpark switch)",
    )
    parser.add_argument(
        "--accepted-drafts",
        type=int,
        help="force this many accepted drafts per step; omit for natural acceptance",
    )
    parser.add_argument(
        "--needle-depths",
        default=None,
        help="run the needle gate instead of a timing sweep: comma-separated context depths",
    )
    parser.add_argument("--needle-seeds", type=int, default=8, help="needle cases a depth")
    parser.add_argument("--seed-base", type=int, default=0, help="first needle seed")
    parser.add_argument(
        "--answer-tokens", type=int, default=16, help="greedy tokens a needle answer may take"
    )
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measure-steps", type=int, default=20)
    parser.add_argument(
        "--prefill-chunk-size",
        type=int,
        help="execution chunk size, separate from prompt length (default: model preset, at least 4096; subject to kernel limits)",
    )
    parser.add_argument("--gpu-memory-utilization", type=float)
    for kind in ("k", "v"):
        parser.add_argument(
            f"--cache-type-{kind}",
            choices=("bf16", "fp8"),
            help=f"type of the {kind.upper()} cache pages (default: the model's)",
        )
    text = parser.add_argument_group(
        "real text", "the passages the sweep and the grid measure (--prompt-file is required)"
    )
    text.add_argument(
        "--prompt-file",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="JSONL of {text, instruction} passages, from scripts/fetch_bench_corpus.py; "
        "repeat for each kind of text",
    )
    text.add_argument(
        "--text-modes",
        type=lambda value: value.split(","),
        default=["sampled"],
        help="sampled, greedy, or sampled,greedy (default: sampled)",
    )
    text.add_argument("--temperature", type=float, default=1.0)
    text.add_argument("--top-k", type=int)
    text.add_argument("--top-p", type=float, default=1.0)
    text.add_argument(
        "--seeds",
        type=_integers,
        default=(1,),
        help="sampling seeds to repeat each point with; each row adds its index",
    )
    text.add_argument(
        "--text-steps",
        type=int,
        default=200,
        help="measured decode steps per point (default: %(default)s)",
    )
    text.add_argument(
        "--text-output-tokens",
        type=int,
        default=512,
        help="longest generation per passage, before a new passage starts (default: %(default)s)",
    )
    text.add_argument(
        "--render-options",
        type=json.loads,
        default={},
        help='JSON recipe options, such as {"enable_thinking": false}',
    )
    text.add_argument(
        "--skip-unfit",
        action="store_true",
        help="skip points that do not fit the KV cache in place of failing the run",
    )
    grid = parser.add_argument_group(
        "grid",
        "decode a grid of cells on real text, growing the prompts from context to context "
        "and decoding subsets of them (needs --prompt-file); in place of the phase options",
    )
    grid.add_argument(
        "--grid",
        choices=("cross",),
        help="cross: rows (each --grid-row-contexts at each --grid-row-streams) and "
        "columns (each --grid-column-streams at each --grid-column-contexts)",
    )
    for name, default, what in (
        ("row-contexts", "2048,4096,8192,16384,32768,65536", "the rows' contexts"),
        ("row-streams", "1,8", "the rows' stream counts"),
        ("column-contexts", "4096,65536", "the columns' contexts"),
        ("column-streams", "1,2,4,8,16,32,64", "the columns' stream counts"),
    ):
        grid.add_argument(
            f"--grid-{name}",
            type=_integers_or_none,
            help=f"{what} (default: {default}; none for no rows or columns)",
        )
    grid.add_argument(
        "--grid-reuse",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="grow the prompts and decode subsets of them; --no-grid-reuse prefills each "
        "cell from an empty prefix cache (to check the method)",
    )
    parser.add_argument(
        "--overlap", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--numa", choices=("auto", "off", "required"), default="auto")
    parser.add_argument(
        "--step-transport",        choices=("auto", "gloo", "socket", "native"),
        default="auto",
        help="how a multi-card model's ranks exchange each step: auto (the SERVER's default, and now this bench's: "
        "socket when every rank of a replica is on one Linux host with attention DP 1, else Gloo), socket (the "
        "host shared-memory transport, which is what production picks on a one-host box), gloo (the Python "
        "DistributedWorker over torch Gloo), or native (rank 0's native executor sends each runner call to the "
        "others; Qwen3.5/3.8, DeepSeek-V4.1 and GLM-5.3-Flash). This defaulted to gloo, so a run with no flag "
        "measured the Gloo control plane while the server ships socket on this box -- a slower path, though the "
        "size of the gap is not settled (the two arms that exist are on different commits). The resolved "
        "transport is recorded in the artifact's metadata",
    )
    parser.add_argument(
        "--native-log-level",
        dest="native_log_level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="WARNING",
        help="the NATIVE crates' log level (the Python logging name; the crate maps it to a Rust filter). "
        "Not to be confused with --log-level, which is Synapse's own integer level. The bench used to set no "
        "level at all, and the crate defaults to Off, so every native warning was silently dropped on every "
        "run -- a drafter producing nothing for 130 verify steps warned and the warning went nowhere. WARNING "
        "shows those; INFO also shows the per-step native diagnostics; CRITICAL SILENCES native records "
        "entirely (the crate maps anything above error to Off). The resolved level is recorded in the "
        "artifact's metadata",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="capture two untimed passes per case, then merge driver-rank Perfetto traces",
    )
    parser.add_argument("--output", type=Path, default=Path("bench/results.jsonl"))
    parser.add_argument(
        "--progress-path",
        type=Path,
        help="retain the completed cases here, as a JSON array, so a run that fails late still keeps the "
        "cases it finished (run_benchmark's `progress_path`). The parameter has existed with no way to reach "
        "it from the command line, which made the capability unusable; the file must be new",
    )
    parser.add_argument(
        "--plot", action="store_true", help="plot measured results after writing JSONL"
    )
    return parser


def _configuration(args):
    from resin.bench import BenchCase

    spec = get_model(args.model)
    world = spec.world_size if args.world_size is None else args.world_size
    topology = dict(world_size=world, cp=1 if args.cp is None else args.cp)
    for axis in ("attn_dp", "attn_tp", "ep"):
        explicit = getattr(args, axis)
        default = getattr(spec, axis)
        topology[axis] = (
            explicit
            if explicit is not None
            else (
                world if spec.world_size > 1 and default == spec.world_size else default
            )
        )
    parallelism = Parallelism(**topology)
    phases = args.phases.split(",")
    if not phases or any(phase not in {"prefill", "decode"} for phase in phases):
        raise ValueError("phases must be prefill, decode, or prefill,decode")
    contexts = {
        "prefill": args.prefill_context_lengths
        or args.context_lengths
        or [4096, 8192, 16384, 32768, 65536],
        "decode": args.decode_context_lengths or args.context_lengths or [8192],
    }
    batches = {
        "prefill": args.prefill_batch_sizes or args.batch_sizes or [1],
        "decode": args.decode_batch_sizes
        or args.batch_sizes
        or [1, 2, 4, 8, 16, 32, 64],
    }
    drafts = (
        [default_draft_tokens(spec, args.assistant_checkpoint)]
        if args.draft_tokens is None
        else args.draft_tokens
    )
    grid = None
    if args.grid is not None:
        from resin.bench import CrossGrid

        defaults = CrossGrid()
        lists = {
            name: getattr(defaults, name)
            if getattr(args, f"grid_{name}") is None
            else tuple(getattr(args, f"grid_{name}"))
            for name in ("row_contexts", "row_streams", "column_contexts", "column_streams")
        }
        CrossGrid(**lists)  # check the lists
        if not args.prompt_file:
            raise ValueError("--grid decodes real text: give --prompt-file")
        if args.trace_dir is not None or args.shared_prefix_tokens:
            raise ValueError("--grid takes no --trace-dir or --shared-prefix-tokens")
        if args.accepted_drafts is not None:
            raise ValueError("--grid measures natural acceptance only")
        if parallelism.attn_dp != 1:
            raise ValueError("--grid runs one attention replica")
        grid = dict(lists, reuse=args.grid_reuse, drafts=drafts)
        cells = CrossGrid(**lists).cells()
        # the cache checks and the capacity: each cell's prompts with their closing tokens
        cases = [
            asdict(BenchCase(phase="decode", context_length=c + GRID_TAIL_TOKENS, batch_size=n))
            for c, streams in cells.items()
            for n in streams
        ]
        if "prefill" in phases:
            cases += [
                asdict(BenchCase(phase="prefill", context_length=c + GRID_TAIL_TOKENS, batch_size=1))
                for c in cells
            ]
    else:
        cases = [
            asdict(
                BenchCase(
                    phase=phase,
                    context_length=context,
                    batch_size=batch,
                    shared_prefix_tokens=args.shared_prefix_tokens,
                )
            )
            for phase in dict.fromkeys(phases)
            for context in contexts[phase]
            for batch in batches[phase]
        ]
    if len(drafts) > 1:
        if grid is None or len(drafts) != 2 or 0 not in drafts:
            raise ValueError(
                "several --draft-tokens values: 0,K with --grid only (drafts off and on)"
            )
        if spec.family not in SWITCHED_DRAFT_FAMILIES:
            raise ValueError(
                f"--draft-tokens 0,K: {spec.name} cannot switch its drafts at run time "
                "(one load for each draft configuration)"
            )
        if parallelism.world_size > 1 and args.step_transport != "native":
            raise ValueError("--draft-tokens 0,K on several cards needs --step-transport native")
    chunk = (
        spec.prefill_chunk_size
        if args.prefill_chunk_size is None
        else args.prefill_chunk_size
    )
    options = dict(
        draft_tokens=max(drafts),
        grid=grid,
        prefix_cache=args.prefix_cache,
        context_capacity=args.context_capacity,
        accepted_drafts=args.accepted_drafts,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        prefill_chunk_size=chunk,
        gpu_memory_utilization=spec.gpu_memory_utilization
        if args.gpu_memory_utilization is None
        else args.gpu_memory_utilization,
        overlap=args.overlap,
        numa=args.numa,

        step_transport=args.step_transport,
        native_log_level=args.native_log_level,
        # THE FLAG THAT DID NOT EXIST. `run_benchmark` has taken `progress_path` since it was written, with the
        # docstring "retains a JSON array of completed cases even if a later case or worker fails", and nothing
        # in `add_argument` reached it -- a capability nobody could invoke from the command line.
        progress_path=args.progress_path,
        cache_types=(args.cache_type_k, args.cache_type_v),
        text=dict(
            tokenizer_checkpoint=None
            if args.tokenizer_checkpoint is None
            else str(args.tokenizer_checkpoint),
            prompt_files=dict(item.split("=", 1) for item in args.prompt_file),
            text_modes=args.text_modes,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            text_seeds=list(args.seeds),
            text_steps=args.text_steps,
            text_output_tokens=args.text_output_tokens,
            render_options=args.render_options,
            skip_unfit=args.skip_unfit or grid is not None,
            phases=phases,
            # the needle gate travels inside `text`, which `run_benchmark` already forwards verbatim
            needle_depths=None
            if args.needle_depths is None
            else [int(v) for v in str(args.needle_depths).split(",") if v.strip()],
            needle_seeds=args.needle_seeds,
            seed_base=args.seed_base,
            answer_tokens=args.answer_tokens,
        ),
    )
    _validate_configuration(spec.name, cases, parallelism, options)
    return spec, cases, parallelism, options


def main(argv=None) -> None:
    parser = argument_parser()
    args = parser.parse_args(argv)
    apply_gaudi_arguments(args)
    if args.checkpoint is None:
        parser.error("--checkpoint is required")
    try:
        spec, cases, topology, options = _configuration(args)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    # THE PARENT SETS IT TOO, before any rank spawns: it covers anything the parent itself logs natively, and it
    # is the one place a caller can see the level resolved. The RANKS need their own call (`_rank`) -- `spawn`
    # does not inherit a Rust global -- so this line alone would still leave a blind bench log.
    apply_log_level(options["native_log_level"])
    options["metadata"] = source_metadata()
    checkpoint = require_checkpoint(
        spec,
        checkpoint=args.checkpoint,
        assistant_checkpoint=args.assistant_checkpoint,
        tokenizer_checkpoint=args.tokenizer_checkpoint,
        draft_tokens=options["draft_tokens"],
    )
    options["metadata"]["checkpoint_revision"] = checkpoint_revision(spec, checkpoint)
    local_trace_dir = None
    if args.trace_dir is not None:
        from uuid import uuid4

        local_trace_dir = args.trace_dir / uuid4().hex
    options.update(
        trace_dir=None if local_trace_dir is None else str(local_trace_dir),
        assistant_checkpoint=args.assistant_checkpoint,
    )
    records = run_benchmark(
        spec.name, checkpoint, cases, parallelism=topology, **options
    )
    write_results(args.output, records)
    if args.trace_dir:
        from scripts.merge_bench_traces import main as merge_main

        merge_main([str(local_trace_dir)])
    print(f"Appended {len(records)} raw points to {args.output}")
    if args.plot:
        from scripts.plot_bench import main as plot_main

        plot_main(
            [str(args.output), "--mode", "both" if "," in args.phases else args.phases]
        )


if __name__ == "__main__":
    main()
