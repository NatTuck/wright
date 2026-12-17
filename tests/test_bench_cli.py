"""The benchmark CLI builds and validates the workload before it loads a model."""

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import bench

# the sweep measures real text: --prompt-file is required (scripts/fetch_bench_corpus.py)
TEXT = ["--prompt-file", "english=/unused/english.jsonl"]


@pytest.mark.parametrize(
    "name",
    # THE NATURAL LADDER TOPS OUT AT 65,536 TOKENS, which is a DEBUG sweep for a 512k model, so the three
    # DeepSeek-V4.1 presets are refused here by the production gate (their own test follows).
    [name for name, spec in bench.MODEL_SPECS.items() if spec.family != "deepseek_v41"],
)
def test_model_defaults_build_valid_natural_sweeps(name):
    args = bench.argument_parser().parse_args(["--model", name, *TEXT])
    spec, cases, topology, options = bench._configuration(args)
    assert {case["phase"] for case in cases} == {"prefill", "decode"}
    assert topology.world_size == spec.world_size
    assert options["draft_tokens"] == spec.draft_tokens
    assert options["accepted_drafts"] is None
    assert options["prefill_chunk_size"] == spec.prefill_chunk_size
    assert [
        (case["context_length"], case["batch_size"])
        for case in cases
        if case["phase"] == "prefill"
    ] == [(length, 1) for length in (4096, 8192, 16384, 32768, 65536)]
    assert [
        (case["context_length"], case["batch_size"])
        for case in cases
        if case["phase"] == "decode"
    ] == [(8192, batch) for batch in (1, 2, 4, 8, 16, 32, 64)]


def test_the_context_capacity_is_stated_on_its_own_without_prefilling_it(monkeypatch):
    """THE POINT OF `--context-capacity`: a production configuration must ADMIT the shipping 512k capacity, and the
    cases must stay SHORT. A case's `--context-lengths` is a prompt length -- the harness prefills it -- so
    "capacity 512,000 with 3k and 20k prompts" is only expressible if the capacity is its own number. Without
    this, the only way to reach 512k of capacity was a 511,956-token prompt, i.e. exactly the long run nobody
    wants for a correctness check."""
    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    monkeypatch.delenv("DEBUG_DISABLE_RESIN_DS41_CP4", raising=False)
    spec, cases, _, options = bench._configuration(
        bench.argument_parser().parse_args(
            [
                "--model", "deepseek_v41-gaudi2-tp4",
                "--phases", "decode",
                "--decode-context-lengths", "3000,20000",
                "--decode-batch-sizes", "1",
                "--context-capacity", "512000",
                "--prefix-cache",
                *TEXT,
            ]
        )
    )  # fmt: skip
    # the PROMPTS are unchanged: 3k and 20k, nothing near the capacity
    assert [case["context_length"] for case in cases] == [3000, 20000]
    assert max(case["context_length"] for case in cases) == 20000
    # and the Engine's capacity is the stated one, which is what the gate judged and what the runner is built for
    from resin.bench import BenchCase

    parsed = [BenchCase(**case) for case in cases]
    assert bench._engine_capacity(parsed, options) == 512000
    assert options["context_capacity"] == 512000


def test_a_stated_capacity_below_512k_is_refused_without_the_env(monkeypatch):
    """The other half: stating a capacity below the shipping one is the same fault as `--context-lengths 16384`,
    and the gate must judge the STATED value (the Engine's), not the prompts' (which would pass, since 20k of
    prompt needs only ~20k). 100,000 is above what the prompts need and below 512,000, so the ONLY thing wrong
    with the configuration is the capacity -- which is exactly what the gate must catch."""
    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    monkeypatch.delenv("DEBUG_DISABLE_RESIN_DS41_CP4", raising=False)
    with pytest.raises(ValueError, match="context_capacity=100000 < 512000"):
        bench._configuration(
            bench.argument_parser().parse_args(
                [
                    "--model", "deepseek_v41-gaudi2-tp4",
                    "--phases", "decode",
                    "--decode-context-lengths", "3000,20000",
                    "--decode-batch-sizes", "1",
                    "--context-capacity", "100000",
                    "--prefix-cache",
                    *TEXT,
                ]
            )
        )  # fmt: skip
    # with the debug label it builds, and the metadata would say `debug_only_config`
    monkeypatch.setenv("ENABLE_DEBUG_ONLY_CONFIGS", "1")
    with pytest.warns(UserWarning, match="DEBUG-ONLY"):
        _, cases, _, options = bench._configuration(
            bench.argument_parser().parse_args(
                [
                    "--model", "deepseek_v41-gaudi2-tp4",
                    "--phases", "decode",
                    "--decode-context-lengths", "3000,20000",
                    "--decode-batch-sizes", "1",
                    "--context-capacity", "100000",
                    "--prefix-cache",
                    *TEXT,
                ]
            )
        )  # fmt: skip
    assert options["context_capacity"] == 100000
    assert [case["context_length"] for case in cases] == [3000, 20000]


def test_a_stated_capacity_below_the_prompts_is_refused():
    """A capacity smaller than a prompt plus its generated positions is a run the Engine would refuse at admission
    (or admit and overrun), so it is refused here, by name, and not left to the first step."""
    from resin.bench import BenchCase

    cases = [BenchCase(phase="decode", context_length=20000, batch_size=1)]
    with pytest.raises(ValueError, match="is below what these cases need"):
        bench._engine_capacity(cases, {"context_capacity": 20000, "warmup_steps": 5, "measure_steps": 20,
                                       "draft_tokens": 0})  # fmt: skip
    # equal to the derived value is fine (that is the ordinary sweep), and larger is the point of the flag
    assert bench._engine_capacity(cases, {"warmup_steps": 5, "measure_steps": 20, "draft_tokens": 0}) == 20029
    assert bench._engine_capacity(
        cases, {"context_capacity": 20029, "warmup_steps": 5, "measure_steps": 20, "draft_tokens": 0}
    ) == 20029


def test_a_stated_capacity_reaches_the_gate_and_the_spawn_with_short_prompts(monkeypatch):
    """END TO END, and the reason the option exists: a production configuration at the shipping 512k capacity with
    3k and 20k prompts must pass the gate and reach the spawn -- no 512k prompt anywhere -- and the same run with
    the capacity stated below 512k must be refused before the spawn."""
    from resin import Parallelism

    calls = []
    monkeypatch.setattr(bench.resin.process, "spawn", lambda *a, **k: calls.append("spawn"))
    monkeypatch.setattr(bench, "create_runner", lambda *a, **k: calls.append("runner"))
    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    monkeypatch.delenv("DEBUG_DISABLE_RESIN_DS41_CP4", raising=False)
    cases = [
        dict(phase="decode", context_length=3000, batch_size=1),
        dict(phase="decode", context_length=20000, batch_size=1),
    ]
    kwargs: dict[str, Any] = dict(
        parallelism=Parallelism(world_size=4, attn_tp=4),
        prefill_chunk_size=4096,
        draft_tokens=3,
        prefix_cache=True,
        warmup_steps=2,
        measure_steps=5,
        text={"prompt_files": {"english": "/unused"}, "text_output_tokens": 512},
    )
    # the capacity below the shipping one is refused BEFORE a rank exists
    with pytest.raises(ValueError, match="context_capacity=100000 < 512000"):
        bench.run_benchmark(
            "deepseek_v41-gaudi2-tp4", "/missing", cases, context_capacity=100000, **kwargs
        )
    assert calls == []
    # the shipping capacity with the same short prompts passes the gate and spawns
    with pytest.raises(FileNotFoundError):  # the stubbed spawn wrote no results file
        bench.run_benchmark(
            "deepseek_v41-gaudi2-tp4", "/missing", cases, context_capacity=512000, **kwargs
        )
    assert calls == ["spawn"]


def test_the_natural_sweep_is_a_DEBUG_configuration_for_dsv41(monkeypatch):
    """The ladder above stops at 65,536 tokens: for a 512k model that is a debug sweep, and the bench must refuse
    it without the env var rather than measure it and label the artifact from memory. With the env var it builds,
    and the refusal's own metadata says `debug_only_config`. The capacity is the 65,536-token prompt plus the
    real-text reserve (512 generated tokens and 3 drafts: 66,051)."""
    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    with pytest.raises(ValueError, match="context_capacity=66051 < 512000"):
        bench._configuration(
            bench.argument_parser().parse_args(["--model", "deepseek_v41-gaudi2-tp4", *TEXT])
        )
    monkeypatch.setenv("ENABLE_DEBUG_ONLY_CONFIGS", "1")
    with pytest.warns(UserWarning, match="DEBUG-ONLY"):
        _, cases, topology, _ = bench._configuration(
            bench.argument_parser().parse_args(["--model", "deepseek_v41-gaudi2-tp4", *TEXT])
        )
    assert topology.world_size == 4 and {case["phase"] for case in cases} == {
        "prefill",
        "decode",
    }


def test_phase_specific_sweeps_override_shared_values():
    args = bench.argument_parser().parse_args(
        [
            "--model",
            "glm5_3_flash-gaudi2",
            "--context-lengths",
            "2048",
            "--batch-sizes",
            "2",
            "--prefill-context-lengths",
            "4096,8192",
            "--prefill-batch-sizes",
            "1",
            "--decode-context-lengths",
            "8192",
            "--decode-batch-sizes",
            "1,4",
            *TEXT,
        ]
    )
    _, cases, _, options = bench._configuration(args)
    assert [
        (case["phase"], case["context_length"], case["batch_size"]) for case in cases
    ] == [
        ("prefill", 4096, 1),
        ("prefill", 8192, 1),
        ("decode", 8192, 1),
        ("decode", 8192, 4),
    ]
    assert options["prefill_chunk_size"] == 4096


def test_shared_sweep_options_remain_compatible():
    args = bench.argument_parser().parse_args(
        [
            "--model",
            "mistral_large4-gaudi2",
            "--context-lengths",
            "1024,2048",
            "--batch-sizes",
            "1,2",
            "--prefill-chunk-size",
            "1024",
            *TEXT,
        ]
    )
    _, cases, _, options = bench._configuration(args)
    assert [
        (case["phase"], case["context_length"], case["batch_size"]) for case in cases
    ] == [
        (phase, length, batch)
        for phase in ("prefill", "decode")
        for length in (1024, 2048)
        for batch in (1, 2)
    ]
    assert options["prefill_chunk_size"] == 1024


def test_card_count_and_chunk_follow_the_preset():
    parser = bench.argument_parser()
    with pytest.raises(ValueError, match="runs on 8 Gaudi cards"):
        bench._configuration(
            parser.parse_args(["--model", "glm5_3_flash-gaudi2", "--world-size", "4"])
        )
    with pytest.raises(ValueError, match="4096-token chunks"):
        bench._configuration(
            parser.parse_args(
                ["--model", "qwen3_5-gaudi2", "--prefill-chunk-size", "2048"]
            )
        )


@pytest.mark.parametrize(
    "arguments,fragment",
    [
        (["--accepted-drafts", "4", "--draft-tokens", "3"], "accepted drafts"),
        (["--measure-steps", "0"], "measure_steps"),
        (["--warmup-steps", "-1"], "warmup_steps"),
        (["--prefill-chunk-size", "0"], "prefill_chunk_size"),
        (["--phases", "decode,invalid"], "phases"),
        (["--gpu-memory-utilization", "1.5"], "gpu_memory_utilization"),
    ],
)
def test_invalid_options_fail_before_the_load(arguments, fragment, capsys):
    with pytest.raises(SystemExit) as error:
        bench.main(["--model", "qwen3_5-gaudi2", "--checkpoint", "unused", *arguments])
    assert error.value.code == 2
    assert fragment in capsys.readouterr().err


def test_requires_explicit_checkpoint(capsys):
    with pytest.raises(SystemExit):
        bench.main(["--model", "qwen3_5-gaudi2"])
    assert "--checkpoint is required" in capsys.readouterr().err


def test_prefill_trace_uses_fresh_run_directory_and_appends_results(
    tmp_path, monkeypatch
):
    from scripts import merge_bench_traces

    output = tmp_path / "results.jsonl"
    output.write_text('{"prior":true}\n')
    checkpoint = tmp_path / "checkpoint"
    traces = tmp_path / "traces"
    seen = {}
    monkeypatch.setattr(bench, "source_metadata", lambda: {"git_commit": "fixture"})
    monkeypatch.setattr(bench, "checkpoint_revision", lambda spec, path: "fixture")

    def require(spec, **options):
        assert spec.name == "qwen3_5-gaudi2" and options["checkpoint"] == checkpoint
        assert options["draft_tokens"] == spec.draft_tokens
        return checkpoint

    def run(model, path, cases, *, parallelism, **options):
        assert model == "qwen3_5-gaudi2" and path == checkpoint
        assert parallelism.world_size == 1
        assert {case["phase"] for case in cases} == {"prefill"}
        assert options["metadata"]["git_commit"] == "fixture"
        seen.update(options)
        return [{"phase": "prefill", "input_tokens": 8192}]

    monkeypatch.setattr(bench, "require_checkpoint", require)
    monkeypatch.setattr(bench, "run_benchmark", run)
    monkeypatch.setattr(
        merge_bench_traces, "main", lambda argv: seen.update(merged=argv)
    )
    bench.main(
        [
            "--model",
            "qwen3_5-gaudi2",
            "--checkpoint",
            str(checkpoint),
            "--phases",
            "prefill",
            "--context-lengths",
            "4096,8192",
            "--batch-sizes",
            "1",
            "--trace-dir",
            str(traces),
            "--output",
            str(output),
            *TEXT,
        ]
    )
    assert Path(seen["trace_dir"]).parent == traces
    assert seen["merged"] == [seen["trace_dir"]]
    assert [json.loads(line) for line in output.read_text().splitlines()] == [
        {"prior": True},
        {"phase": "prefill", "input_tokens": 8192},
    ]


def test_the_bench_can_keep_the_cases_a_failed_run_finished():
    """`run_benchmark` has taken `progress_path` since it was written -- "retains a JSON array of completed cases
    even if a later case or worker fails" -- and **nothing in `add_argument` reached it**, so the capability
    existed only for a caller of the Python API. That is the second unreachable capability found in two days
    (the first was `--log-level`, which is Synapse's own integer level and not the native crates')."""
    import inspect

    parser = bench.argument_parser()
    base = ["--model", "qwen3_5-gaudi2"]
    assert parser.parse_args(base).progress_path is None
    assert (
        parser.parse_args([*base, "--progress-path", "/tmp/progress.json"]).progress_path
        == Path("/tmp/progress.json")
    )
    # and it reaches `run_benchmark`, which is the only thing that can act on it
    configuration = inspect.getsource(bench._configuration)
    assert "progress_path=args.progress_path" in configuration, configuration
    assert "progress_path" in inspect.signature(bench.run_benchmark).parameters


def test_the_bench_turns_the_native_log_on_in_the_parent_AND_in_every_rank():
    """THE BENCH WAS BLIND TO EVERY NATIVE WARNING, and that is not a stylistic gap.

    `crates/resin-py/src/logging.rs::install()` installs the logger and then sets `log::set_max_level(Off)` --
    "off until a level is set" -- and `set_log_level` is the only thing that raises it. The serving path calls it
    from each rank's `setup_logging(rank)` (`deploy/logs.py:78`); the bench never did, so `log::warn!` and
    `log::info!` from the Rust crates were dropped on every bench run. The concrete cost: the warning at
    `gaudi_ds41.rs:3261` fires at 32 consecutive zero-accept verify steps and prints the column it is about --
    exactly "the drafter produced nothing" -- and `wedge3` had ~130 such steps. It was constructed, installed and
    then muted by a default.

    STRUCTURAL, and labelled as such: this asserts the wiring, not that a native line appeared in a log. No cheap
    driver emits a native warning without a card (the two reachable ones need 32 zero-accept steps or a dead
    process holding a slab lock), so the behavioural half is unverified here.

    THE RANK HALF IS THE PART THAT WOULD BE MISSED. `set_max_level` is a Rust process global, and
    `resin.process.spawn` uses the `spawn` start method, which does not inherit it -- so a parent-only call gives
    a bench log that still shows nothing, which is the worst outcome because it looks fixed."""
    import inspect

    parser = bench.argument_parser()
    base = ["--model", "qwen3_5-gaudi2"]
    assert parser.parse_args(base).native_log_level == "WARNING"
    for name in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        assert parser.parse_args([*base, "--native-log-level", name]).native_log_level == name
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--native-log-level", "TRACE"])
    assert inspect.signature(bench.run_benchmark).parameters["native_log_level"].default == "WARNING"
    # THE RANK PROCESS SETS IT, before anything else it does
    rank = inspect.getsource(bench._rank)
    assert "apply_log_level(" in rank, rank
    assert rank.index("apply_log_level(") < rank.index("claim_card("), (
        "a rank sets the native log level after it has claimed a card: the load's warnings are lost"
    )
    # THE PARENT SETS IT TOO, before any rank spawns
    main = inspect.getsource(bench.main)
    assert "apply_log_level(" in main, main
    assert main.index("apply_log_level(") < main.index("run_benchmark("), main
    # it reaches the crate's own scale -- no second scale invented here
    assert "resin.set_log_level(" in inspect.getsource(bench.apply_log_level)
    # AND THE ARTIFACT SAYS WHAT THE LEVEL WAS: a run whose native warnings were silenced must not look like a
    # run that had none
    run_rank = inspect.getsource(bench._run_rank)
    assert '"native_log_level": options.get("native_log_level")' in run_rank, run_rank


def test_the_bench_measures_the_transport_production_ships():
    """A REAL GAP, closed twice. `--step-transport` first offered only `gloo` and `native`, while `deploy/serving.py`
    defaults to `auto`, which `create_step_transport` resolves to SOCKET on a one-host, attention-DP-1 replica --
    the 4-card preset -- so the transport the product ships could not be measured at all. `auto`/`gloo`/`socket`
    were then accepted, but the default stayed `gloo` for one more build, so a run with no flag measured the Gloo
    control plane while the server ships socket on this box.

    THE SIZE OF THAT GAP IS NOT SETTLED, and an earlier version of this docstring claimed 18 % "same build,
    measured" -- which the record does not support: at `f9f95a57` there is exactly one decode record, the socket
    one (31.89 ms mean), so the Gloo arm was never measured on that build. The only pair that reproduces 18 % is
    37.17 ms at `d7cb2d30` (an arm labelled nonproduction) against 31.49 ms at `f9f95a57` -- two different
    commits -- and the socket experiment's own stated Gloo baseline of 39.06 ms gives 24 %. The DIRECTION is well
    supported (Gloo is the slower path here); the figure is not.

    What it does assert is that the default is the server's and that the artifact records what it got. `auto` is a
    REQUEST -- it resolves to socket or Gloo depending on the box -- which is why the resolved transport is
    recorded separately from the option, and why `native` is named rather than left `None`."""
    import inspect

    parser = bench.argument_parser()
    base = ["--model", "qwen3_5-gaudi2"]
    for mode in ("auto", "gloo", "socket", "native"):
        assert parser.parse_args([*base, "--step-transport", mode]).step_transport == mode
    # THE DEFAULT IS THE SERVER'S, not the bench's old one: an artifact with no --step-transport on its command
    # line must be a number about the transport that ships.
    assert parser.parse_args(base).step_transport == "auto"
    assert inspect.signature(bench.run_benchmark).parameters["step_transport"].default == "auto"
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--step-transport", "shm"])
    # and the value reaches the factory: the call site passes the option through, not a hard-coded gloo
    source = inspect.getsource(bench._run_rank)
    assert "create_step_transport(" in source, source
    assert 'options["step_transport"]' in source, source
    # THE ARTIFACT SAYS WHICH TRANSPORT IT MEASURED. `auto` alone does not answer the question -- on a two-host
    # replica it is Gloo and on the one-host box it is socket -- so the object that was built names itself.
    assert '"step_transport": options.get("step_transport")' in source, source
    assert 'metadata["step_transport_resolved"]' in source, source
    assert "type(transport).__name__" in source, source
    # ... and `native` is NAMED, not `None`: it has no `StepTransport`, so a `native` run would otherwise report
    # "nothing was transported" about a run that transported every call. `None` means one card, no worker.
    assert '"native" if native is not None' in source, source
    # ... and it is set where the transport exists, so it cannot be None on a distributed run by omission
    assert source.index('metadata["step_transport_resolved"]') > source.index(
        "create_step_transport("
    ), source
