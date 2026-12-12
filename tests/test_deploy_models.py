"""Shared serving/benchmark configuration preserves runner and checkpoint contracts."""

import json
from dataclasses import replace
from inspect import signature
from types import SimpleNamespace

import pytest

from deploy.models import (
    MODEL_SPECS,
    create_runner,
    download_checkpoint,
    get_model,
    require_checkpoint,
)


@pytest.fixture(autouse=True)
def _allow_debug_presets(monkeypatch):
    """These tests construct DEBUG presets on purpose (cache adoption, geometry). The production gate refuses
    them without this env; the gate's own test deletes it again to exercise the refusal."""
    monkeypatch.setenv("ENABLE_DEBUG_ONLY_CONFIGS", "1")


@pytest.mark.parametrize("device, card", [(None, None), ("hpu", None), ("hpu:3", 3)])
def test_gaudi_factory_arguments_match_runner(monkeypatch, tmp_path, device, card):
    module = pytest.importorskip("resin_models_gaudi.qwen3_5.runner")
    spec = get_model("qwen3_5-gaudi2")
    constructor = signature(module.Qwen3_5GaudiRunner.__init__)
    calls = []

    class Runner:
        def __init__(self, *args, **kwargs):
            constructor.bind(self, *args, **kwargs)
            calls.append((args, kwargs))

    monkeypatch.setattr(module, "Qwen3_5GaudiRunner", Runner)
    options = dict(
        groups=None,
        context_length=8192,
        max_batch_size=8,
        prefill_chunk_size=4096,
        draft_tokens=spec.draft_tokens,
    )
    create_runner(spec, device=device, **options)
    args, kwargs = calls[0]
    assert args[0] == spec.path
    assert kwargs["card"] == card and kwargs["mtp"] == spec.draft_tokens
    assert kwargs["max_seq_len"] == 8192 + 2 * spec.draft_tokens - 1
    assert kwargs["max_batch_size"] == 8 and kwargs["drafter"] is None
    # a DFlash 2 drafter directory: its drafts, and a verify step's lookahead of K
    drafter = tmp_path / "drafter"
    drafter.mkdir()
    (drafter / "config.json").write_text(
        json.dumps({"dflash_config": {"block_size": 8}})
    )
    create_runner(
        spec,
        device=device,
        **{**options, "draft_tokens": 7},
        assistant_checkpoint=drafter,
    )
    args, kwargs = calls[1]
    assert kwargs["mtp"] == 7 and kwargs["drafter"] == drafter
    assert kwargs["max_seq_len"] == 8192 + 7
    create_runner(
        spec,
        device=device,
        **{**options, "draft_tokens": 0},
        assistant_checkpoint=drafter,
    )
    assert calls[2][1]["drafter"] is None  # no drafts: the drafter is not loaded
    with pytest.raises(ValueError, match="hpu"):
        create_runner(spec, device="cuda:0", **options)
    with pytest.raises(ValueError, match="4096"):
        create_runner(spec, device=device, **{**options, "prefill_chunk_size": 8192})


@pytest.mark.parametrize("device, card", [("hpu", None), ("hpu:5", 5)])
def test_glm_factory_arguments_match_runner(monkeypatch, tmp_path, device, card):
    """GLM-5.3-Flash speculates with its MTP layer (a lookahead of 2K - 1) or a DFlash 2 drafter
    directory (a lookahead of K); without drafts the drafter is not loaded."""
    from deploy.models import validate_gaudi_options

    module = pytest.importorskip("resin_models_gaudi.glm5_3_flash.runner")
    spec = get_model("glm5_3_flash-gaudi2")
    constructor = signature(module.Glm53FlashGaudiRunner.__init__)
    calls = []

    class Runner:
        def __init__(self, *args, **kwargs):
            constructor.bind(self, *args, **kwargs)
            calls.append((args, kwargs))

    monkeypatch.setattr(module, "Glm53FlashGaudiRunner", Runner)
    options = dict(
        groups=None,
        context_length=65536,
        max_batch_size=16,
        prefill_chunk_size=4096,
        draft_tokens=3,
    )
    create_runner(spec, device=device, **options)
    args, kwargs = calls[0]
    assert args[0] == str(spec.path)
    assert kwargs["card"] == card and kwargs["mtp"] == 3 and kwargs["drafter"] is None
    assert kwargs["max_seq_len"] == 65536 + 5
    drafter = tmp_path / "drafter"
    drafter.mkdir()
    (drafter / "config.json").write_text(
        json.dumps({"dflash_config": {"block_size": 8}})
    )
    create_runner(
        spec,
        device=device,
        **{**options, "draft_tokens": 7},
        assistant_checkpoint=drafter,
    )
    args, kwargs = calls[1]
    assert kwargs["mtp"] == 7 and kwargs["drafter"] == drafter
    assert kwargs["max_seq_len"] == 65536 + 7
    create_runner(
        spec,
        device=device,
        **{**options, "draft_tokens": 0},
        assistant_checkpoint=drafter,
    )
    assert calls[2][1]["drafter"] is None
    # the option check: up to 3 MTP drafts, up to the drafter's block with -md
    settings = dict(max_batch_size=16, prefill_chunk_size=4096)
    validate_gaudi_options(spec, draft_tokens=3, **settings)
    with pytest.raises(ValueError, match="--draft-tokens"):
        validate_gaudi_options(spec, draft_tokens=7, **settings)
    validate_gaudi_options(spec, draft_tokens=7, assistant=drafter, **settings)
    with pytest.raises(ValueError, match="--draft-tokens"):
        validate_gaudi_options(spec, draft_tokens=8, assistant=drafter, **settings)


@pytest.mark.parametrize("device, card", [("hpu", None), ("hpu:5", 5)])
def test_mistral_large4_factory_arguments_match_runner(
    monkeypatch, tmp_path, device, card
):
    module = pytest.importorskip("resin_models_gaudi.mistral_large4.runner")
    spec = get_model("mistral_large4-gaudi2")
    constructor = signature(module.MistralLarge4GaudiRunner.__init__)
    calls = []

    class Runner:
        def __init__(self, *args, **kwargs):
            constructor.bind(self, *args, **kwargs)
            calls.append((args, kwargs))

    monkeypatch.setattr(module, "MistralLarge4GaudiRunner", Runner)
    groups = SimpleNamespace(topology=SimpleNamespace(world_size=8))
    options = dict(
        groups=groups,
        context_length=65536,
        max_batch_size=16,
        prefill_chunk_size=module.PREFILL_CHUNK_SIZE,
        draft_tokens=0,
    )
    (tmp_path / "UD-Q4_K_XL").mkdir()
    create_runner(spec, tmp_path, device=device, **options)
    args, kwargs = calls[0]
    assert args[0] == str(tmp_path / "UD-Q4_K_XL")  # the quantization's subdirectory
    assert kwargs["card"] == card and kwargs["groups"] is groups
    assert kwargs["max_seq_len"] == 65536 and kwargs["max_batch_size"] == 16
    assert spec.world_size == spec.attn_tp == 8 and spec.tokenizer is not None
    assert kwargs["draft_checkpoint"] is None
    assert kwargs["prefill_chunk_size"] == module.PREFILL_CHUNK_SIZE
    assert spec.prefill_chunk_size == module.PREFILL_CHUNK_SIZE
    wider = {**options, "prefill_chunk_size": 4096}
    create_runner(spec, tmp_path, device=device, **wider)
    assert calls.pop()[1]["prefill_chunk_size"] == 4096
    with pytest.raises(ValueError, match="blocks of 3"):
        create_runner(spec, tmp_path, device=device, **{**options, "draft_tokens": 2})
    create_runner(
        spec,
        tmp_path,
        device=device,
        assistant_checkpoint=tmp_path / "draft",
        **{**options, "draft_tokens": 3},
    )
    _, kwargs = calls[1]
    assert kwargs["draft_checkpoint"] == str(tmp_path / "draft")
    assert kwargs["max_seq_len"] == 65536 + 3  # a verify step's lookahead
    with pytest.raises(ValueError, match="hpu"):
        create_runner(spec, tmp_path, device="cuda:0", **options)


def test_text_only_recipe_refuses_media():
    from deploy.models import TextOnlyRecipe

    text = SimpleNamespace(media=None)
    image = SimpleNamespace(media=object())
    native = SimpleNamespace(
        stop_token_ids=[1],
        tokenizer="tokenizer",
        render=lambda messages, **_: messages,
        create_parser=lambda prompt: ("parser", prompt),
    )
    recipe = TextOnlyRecipe(native)
    assert recipe.render(text) is text and recipe.stop_token_ids == [1]
    assert recipe.create_parser(text) == ("parser", text)
    with pytest.raises(ValueError, match="text only"):
        recipe.render(image)


THINKING_LEVELS = {
    "qwen3_5": ("low", "medium", "xhigh"),
    "qwen4_exp": ("low", "medium", "xhigh"),
    "glm5_3_flash": ("low", "high", "max"),
    "deepseek_v41": ("low", "high", "max"),
    "mistral_large4": ("low", "medium", "high"),
}


@pytest.mark.parametrize("name", sorted(MODEL_SPECS))
def test_model_capabilities_come_from_the_preset_and_its_recipe(name, tmp_path):
    from test_recipe import _byte_tokenizer

    from deploy.models import create_recipe, model_capabilities

    spec = MODEL_SPECS[name]
    _byte_tokenizer().save(str(tmp_path / "tokenizer.json"))
    if spec.media and spec.family == "qwen3_5":
        # The media recipe path takes the tower's image processor config from the checkpoint
        # (deploy/models.py:1203-1210) and raises without it, which is intended -- `warm_engine`'s own
        # note says a missing one should cost the image feature, not the server. The fixture supplies it.
        (tmp_path / "preprocessor_config.json").write_text("{}")
    recipe = create_recipe(spec, tmp_path, tokenizer_checkpoint=tmp_path)
    capabilities = model_capabilities(spec, recipe)
    assert capabilities.function_calling and capabilities.reasoning
    # The dense Qwen3.5 recipe ignores reasoning_effort, thus it has no levels.
    expected = None if spec.recipe == "qwen3_5" else THINKING_LEVELS[spec.family]
    assert capabilities.thinking_levels == expected
    # The preset is the source of truth for modalities, and some presets carry the vision tower now
    # (`media=True` on deepseek_v41-gaudi2-tp4 and qwen3_5-gaudi2), so the expectation is derived from
    # the preset rather than assuming every preset is text-only.
    assert capabilities.input_modalities == (("text", "image") if spec.media else ("text",))
    assert capabilities.output_modalities == ("text",)
    media = model_capabilities(replace(spec, media=True), recipe)
    assert media.input_modalities == ("text", "image")


def make_checkpoint(path, required_files):
    path.mkdir(parents=True)
    for name in required_files:
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}")
    (path / "model.safetensors").write_bytes(b"weights")


@pytest.mark.parametrize("name", MODEL_SPECS)
def test_existing_complete_cache_adoption_never_downloads(monkeypatch, tmp_path, name):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    spec = replace(get_model(name), model_mount=str(tmp_path))
    make_checkpoint(spec.path, spec.checkpoint.required_files)
    if spec.assistant:
        make_checkpoint(spec.assistant_path, spec.assistant.required_files)
    if spec.tokenizer:
        make_checkpoint(spec.tokenizer_path, spec.tokenizer.required_files)

    def no_download(*args, **kwargs):
        raise AssertionError("unexpected download")

    monkeypatch.setattr("huggingface_hub.snapshot_download", no_download)
    with pytest.raises(FileNotFoundError, match="incomplete"):
        require_checkpoint(spec)
    report = download_checkpoint(spec, metadata_only=True)
    assert report["cache_hit"] and report["metadata_only"]
    assert require_checkpoint(spec) == spec.path
    weights = (
        spec.checkpoint.required_files[0]
        if spec.checkpoint.weights_listed
        else "model.safetensors"
    )
    (spec.path / weights).write_bytes(b"changed size")
    with pytest.raises(FileNotFoundError, match="incomplete"):
        require_checkpoint(spec)


def test_sampling_defaults_come_from_generation_config(tmp_path):
    from deploy.models import SamplingDefaults

    assert SamplingDefaults.read(tmp_path) == SamplingDefaults()
    (tmp_path / "generation_config.json").write_text(
        '{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "do_sample": true}'
    )
    assert SamplingDefaults.read(tmp_path) == SamplingDefaults(1.0, 0.95, 20)
    (tmp_path / "generation_config.json").write_text(
        '{"temperature": "hot", "top_k": true}'
    )
    assert SamplingDefaults.read(tmp_path) == SamplingDefaults()


def test_the_production_4_hpu_presets_carry_dspark_and_a_legal_chunk():
    """Both 4-HPU presets must (a) run DSpark, because that IS the production decode, and (b) satisfy the
    runner's own chunk invariant. `prefill_chunk_size=2048` on the production preset satisfied it only while CP4
    was OFF: with `RESIN_DS41_CP4=1` the runner refuses it ("prefills in multiples of 4096-token chunks"), so the
    preset could not boot the path it exists to serve. Both faults were found by a production run that would not
    start, which is the cheapest possible place to find them.
    """
    from deploy.models import MODEL_SPECS, default_draft_tokens

    for name in ("deepseek_v41-gaudi2-tp4", "deepseek_v41-gaudi2-tp4-text"):
        spec = MODEL_SPECS[name]
        assert spec.draft_tokens == 3, f"{name} does not run DSpark"
        assert default_draft_tokens(spec) == 3, f"{name} defaults to DSpark off"
        assert spec.world_size == 4 and spec.context_length == 512_000 and spec.max_batch_size == 8

    production = MODEL_SPECS["deepseek_v41-gaudi2-tp4"]
    assert production.media is True, "the production preset must carry the vision tower"
    assert production.prefill_chunk_size == 4096, "the production preset's chunk is not a CP4 round"
    assert production.prefill_chunk_size % 4096 == 0


def test_a_debug_only_dsv41_configuration_is_refused_without_the_env(monkeypatch):
    """PRODUCTION POLICY: for the DSv4.1 family, a text-only preset or DSpark-off is DEBUG-ONLY and must crash
    unless `ENABLE_DEBUG_ONLY_CONFIGS` is set. CP4 prefill correctness NEVER required media off, and this campaign
    has already paid twice for the confusion -- a cold artifact whose decode column was non-speculative because
    the preset defaulted to 0, and a CP4 arm that was text-only while the product carries the vision tower."""
    from dataclasses import replace

    from deploy.models import MODEL_SPECS, reject_debug_only

    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    # the production preset is accepted: media on, DSpark on
    reject_debug_only(MODEL_SPECS["deepseek_v41-gaudi2-tp4"])

    # text-only is refused, and the message names the field
    with pytest.raises(ValueError, match="media=False"):
        reject_debug_only(MODEL_SPECS["deepseek_v41-gaudi2-tp4-text"])
    # DSpark-off is refused, and the message names that instead -- the two are different pipelines
    with pytest.raises(ValueError, match="draft_tokens=0"):
        reject_debug_only(replace(MODEL_SPECS["deepseek_v41-gaudi2-tp4"], draft_tokens=0))

    # the env makes both deliberate
    monkeypatch.setenv("ENABLE_DEBUG_ONLY_CONFIGS", "1")
    reject_debug_only(MODEL_SPECS["deepseek_v41-gaudi2-tp4-text"])
    reject_debug_only(replace(MODEL_SPECS["deepseek_v41-gaudi2-tp4"], draft_tokens=0))


def test_the_debug_only_gate_runs_before_any_card_is_claimed():
    """A structural guard: `create_runner` must ask the gate immediately after it resolves the spec, which is
    before `_runner`/`claim_card` can touch a device -- otherwise a wrong configuration costs a load."""
    from pathlib import Path

    source = Path("deploy/models.py").read_text()
    source = source[source.index("def create_runner("):]
    spec_at = source.index("spec = get_model(model)")
    gate_at = source.index("reject_debug_only(spec)")
    # the gate sits immediately after the spec is resolved ...
    assert spec_at < gate_at and gate_at - spec_at < 200, "the gate is not next to the spec resolution"
    # ... and no device work precedes it
    assert "claim_card" not in source[:gate_at], "a card is claimed before the debug-only gate"


# ---------------------------------------------------------------- the four production invariants

def _prod():
    from deploy.models import MODEL_SPECS

    return MODEL_SPECS["deepseek_v41-gaudi2-tp4"]


def test_the_production_configuration_passes_all_four_invariants():
    from deploy.production import check_production

    assert check_production(_prod(), draft_tokens=3, context_capacity=512_000, prefix_cache=True) == {
        "production": True
    }


def test_each_invariant_fails_ALONE_and_is_named_exactly(monkeypatch):
    """Four invariants, four independent failures: a test that only ever fails one of them would let the other
    three regress silently, which is how the preset faults of tonight survived."""
    from dataclasses import replace

    from deploy.production import check_production

    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    cases = [
        (replace(_prod(), media=False), dict(draft_tokens=3, context_capacity=512_000, prefix_cache=True),
         "media=False"),
        (_prod(), dict(draft_tokens=0, context_capacity=512_000, prefix_cache=True), "draft_tokens=0"),
        (_prod(), dict(draft_tokens=3, context_capacity=511_999, prefix_cache=True), "context_capacity=511999"),
        (_prod(), dict(draft_tokens=3, context_capacity=512_000, prefix_cache=False), "prefix_cache=False"),
    ]
    for spec, kwargs, needle in cases:
        with pytest.raises(ValueError, match=needle):
            check_production(spec, **kwargs)


def test_the_env_allows_a_debug_configuration_and_SAYS_SO_in_the_metadata(monkeypatch):
    """An artifact must be able to label itself: the returned metadata carries `debug_only_config` and the
    violations, so a debug run is identifiable from its own record rather than from someone's memory."""
    from dataclasses import replace

    from deploy.production import check_production

    monkeypatch.setenv("ENABLE_DEBUG_ONLY_CONFIGS", "1")
    with pytest.warns(UserWarning, match="DEBUG-ONLY"):
        meta = check_production(replace(_prod(), media=False), draft_tokens=3, context_capacity=512_000,
                                prefix_cache=True)
    assert meta["debug_only_config"] is True
    assert any("media=False" in v for v in meta["violations"])


def test_other_model_families_are_untouched(monkeypatch):
    """The gate is for DSv4.1 only: a Qwen preset with media off must not be refused."""
    from dataclasses import replace

    from deploy.models import MODEL_SPECS
    from deploy.production import production_violations

    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    other = replace(MODEL_SPECS["qwen3_5-gaudi2"], family="qwen3_5", media=False, draft_tokens=0)
    assert production_violations(other, draft_tokens=0, context_capacity=1024, prefix_cache=False) == []


def test_the_bench_cli_overrides_are_rejected_before_any_device_work(monkeypatch):
    """The two CLI paths that produced wrong artifacts tonight: a small `--context-lengths` (capacity below
    512k) and an omitted `--prefix-cache`. Both must be refused at bench startup, before the Engine claims a
    card, and both must pass with the env set and say `debug_only_config` in the metadata."""
    from deploy.production import check_production

    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    prod = _prod()
    # `--context-lengths 16384` resolves to a capacity far below 512k
    with pytest.raises(ValueError, match="context_capacity=24576 < 512000"):
        check_production(prod, draft_tokens=3, context_capacity=24576, prefix_cache=True)
    # an omitted `--prefix-cache` resolves to False
    with pytest.raises(ValueError, match="prefix_cache=False"):
        check_production(prod, draft_tokens=3, context_capacity=512_000, prefix_cache=False)

    monkeypatch.setenv("ENABLE_DEBUG_ONLY_CONFIGS", "1")
    with pytest.warns(UserWarning):
        meta = check_production(prod, draft_tokens=3, context_capacity=24576, prefix_cache=False)
    assert meta["debug_only_config"] is True
    assert len(meta["violations"]) == 2


def test_bench_calls_the_gate_before_it_constructs_the_engine():
    """Structural: `scripts/bench.py` must ask the validator after capacity and the resolved prefix cache exist
    and BEFORE `Engine(...)`, so a wrong configuration cannot claim a card."""
    from pathlib import Path

    source = Path("scripts/bench.py").read_text()
    gate_at = source.index("check_production(")
    engine_at = source.index("Engine(observed, **engine_options)")
    assert gate_at < engine_at, "the Engine is constructed before the production gate"
    # and it is given all four invariants
    block = source[gate_at:gate_at + 400]
    for field in ("draft_tokens=", "context_capacity=", "prefix_cache="):
        assert field in block, f"the bench gate does not pass {field}"


def test_serving_checks_the_gate_with_the_PREFIX_CACHE(monkeypatch):
    """The hole this closes: serving built `Engine(prefix_cache=args.prefix_cache)` and never called the gate, so
    `--no-prefix-cache` walked past it entirely. The validator must see the resolved value, and `False` is a
    violation -- `None` is only for call sites that genuinely cannot see the Engine option."""
    from deploy.production import check_production, production_violations

    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    prod = _prod()
    assert production_violations(prod, draft_tokens=3, context_capacity=512_000, prefix_cache=False) == [
        "prefix_cache=False (mandatory)"
    ]
    # None stays "not known at this call site": a structural pass must not fail on what it cannot see
    assert production_violations(prod, draft_tokens=3, context_capacity=512_000, prefix_cache=None) == []
    with pytest.raises(ValueError, match="prefix_cache=False"):
        check_production(prod, draft_tokens=3, context_capacity=512_000, prefix_cache=False)
    monkeypatch.setenv("ENABLE_DEBUG_ONLY_CONFIGS", "1")
    with pytest.warns(UserWarning):
        assert check_production(prod, draft_tokens=3, context_capacity=512_000, prefix_cache=False)[
            "debug_only_config"
        ]


def test_the_serving_entry_calls_the_gate_before_it_builds_the_runner():
    """Structural: `deploy/serving.py` must ask the gate before `create_runner`, with the prefix cache."""
    from pathlib import Path

    source = Path("deploy/serving.py").read_text()
    gate_at = source.index("check_production(")
    runner_at = source.index("runner = create_runner(")
    assert gate_at < runner_at, "serving builds the runner before the production gate"
    block = source[gate_at:gate_at + 300]
    for field in ("draft_tokens=", "context_capacity=", "prefix_cache="):
        assert field in block, f"the serving gate does not pass {field}"


def test_small_context_and_draft0_overrides_fail_at_the_SERVING_entry(monkeypatch):
    """The other two overrides that produced wrong artifacts: a small context and `--draft-tokens 0`."""
    from deploy.production import check_production

    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
    with pytest.raises(ValueError, match="context_capacity=16384 < 512000"):
        check_production(_prod(), draft_tokens=3, context_capacity=16384, prefix_cache=True)
    with pytest.raises(ValueError, match="draft_tokens=0"):
        check_production(_prod(), draft_tokens=0, context_capacity=512_000, prefix_cache=True)
