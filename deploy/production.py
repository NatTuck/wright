"""The five invariants of a DSv4.1 PRODUCTION configuration, in one place.

WHY ONE PLACE. Tonight produced four separate ways to measure or ship the wrong pipeline, each with its own
symptom: a preset whose `draft_tokens=0` made a whole cold artifact's decode column non-speculative; a text-only
preset used as a CP4 arm while the product carries the vision tower; a `prefill_chunk_size` that was legal only
while CP4 was off; and a 512k prefill run with `RESIN_DS41_CP4` unset, i.e. the ordinary full-layer path, which
is not the shipped prefill at all. Each was a *configuration* fault that a run reported as a number. So the
configuration itself is now checked, once, before a card is claimed or a weight is loaded, and the refusal names
every invariant that failed rather than the first one.

THE INVARIANTS (all five, for `family == "deepseek_v41"`):
  1. `media is True`            -- the vision tower is part of the product, not an extra;
  2. `draft_tokens >= 1`        -- DSpark is the production decode;
  3. `context_capacity >= 512000` -- the shipping context;
  4. `prefix_cache is True`     -- mandatory, and its absence is silent in a decode number;
  5. on FOUR cards, the CP4 prefill is ON (`RESIN_DS41_CP4`) -- the ordinary full-layer prefill is a different
     pipeline, and a prefill number from it is not the product's. The round's width is not an invariant because
     it is not a choice: `cp4.TP` is a shipped constant (1,024 tokens a rank, a 4,096-token round) and no
     environment variable can move it. The eight-card preset does not require CP4: it is not the shipping shape.

`ENABLE_DEBUG_ONLY_CONFIGS` makes a violating configuration runnable *deliberately*: it warns, and the returned
metadata carries `debug_only_config: True` so an artifact can be labelled from its own record rather than from
someone's memory.
"""
from __future__ import annotations

import os
import warnings

ENV = "ENABLE_DEBUG_ONLY_CONFIGS"
MIN_CAPACITY = 512_000

# THE CP4 PREFILL IS AN ENVIRONMENT SWITCH, and it is read HERE from the environment rather than passed in like
# the Engine option: it is global state that `resin_models_gaudi.deepseek_v41.model` reads at IMPORT, so a call
# site can neither forget to hand it over nor disagree with the runner about it. It must be set before the
# process starts, which is how every launcher uses it.
CP4_ENV = "RESIN_DS41_CP4"
CP4_RANKS = 4
"""`cp4.RANKS`: the CP4 prefill's rank count, i.e. the world size of the shipping four-card preset. It is the
card count the CP4 invariant applies to: the eight-card preset runs the ordinary prefill by design."""
CP4_OFF = (None, "", "0")
CP4_ON = ("1", "on", "yes", "true")
"""The switch's spellings, exactly as `cp4.requested` reads them: off, on, and anything else refused rather than
guessed at. `test_the_switch_and_debug_names_are_one_fact_across_the_packages` keeps the two in step."""


def _enabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() in ("1", "true", "yes", "on")


def cp4_violations(spec) -> list[str]:
    """The CP4 invariant, named: on the four-card shape the production prefill is CP4, and it is ON.

    Empty for any other shape (the eight-card preset serves the ordinary prefill by design), and empty when the
    switch is on. A value that is neither off nor on is its own violation rather than a silent off: the runner
    refuses it at import (`Cp4GeometryError`), and a gate that read it as off would report the wrong reason.
    """
    if getattr(spec, "world_size", None) != CP4_RANKS:
        return []
    switch = os.environ.get(CP4_ENV)
    if switch in CP4_OFF:
        return [f"{CP4_ENV} is off (the ordinary prefill: the production prefill is CP4)"]
    if switch not in CP4_ON:
        return [
            f"{CP4_ENV}={switch!r} is not a switch (unset it for the ordinary path, or set 1 for CP4)"
        ]
    return []


def production_violations(spec, *, draft_tokens=None, context_capacity=None, prefix_cache=None) -> list[str]:
    """Every invariant this configuration violates, named. Empty when it is a production configuration.

    `None` means "not known at this call site": an unknown value is not a violation, but the caller that knows it
    must pass it -- `create_runner` knows the drafts and the capacity, `bench` knows the prefix cache. The CP4
    switch is the one invariant with no parameter, because every call site can see it (see `CP4_ENV`).
    """
    if getattr(spec, "family", None) != "deepseek_v41":
        return []
    out: list[str] = []
    if not spec.media:
        out.append("media=False (text-only: no vision tower)")
    drafts = spec.draft_tokens if draft_tokens is None else draft_tokens
    if drafts is None or int(drafts) < 1:
        out.append(f"draft_tokens={drafts} (DSpark off: non-speculative decode)")
    capacity = context_capacity
    if capacity is not None and int(capacity) < MIN_CAPACITY:
        out.append(f"context_capacity={capacity} < {MIN_CAPACITY}")
    # WHEN THE VALUE IS KNOWN, only True is a production value: `None` means this call site cannot see the
    # Engine option, and a call site that CAN see it must pass it -- serving did not, which let
    # `--no-prefix-cache` through the gate entirely.
    if prefix_cache is not None and prefix_cache is not True:
        out.append("prefix_cache=False (mandatory)")
    out += cp4_violations(spec)
    return out



def check_production(spec, *, draft_tokens=None, context_capacity=None, prefix_cache=None) -> dict:
    """Raise unless this is a production configuration (or the env makes a debug one deliberate).

    Returns metadata for the run: `{"production": True}` or `{"debug_only_config": True, "violations": [...]}`.
    """
    violations = production_violations(
        spec, draft_tokens=draft_tokens, context_capacity=context_capacity, prefix_cache=prefix_cache
    )
    if not violations:
        return {"production": True}
    name = getattr(spec, "name", "?")
    if _enabled():
        warnings.warn(
            f"{name} is a DEBUG-ONLY configuration: " + "; ".join(violations) + f" ({ENV} is set)",
            stacklevel=2,
        )
        return {"debug_only_config": True, "violations": violations}
    raise ValueError(
        f"{name} is not a DSv4.1 production configuration: "
        + "; ".join(violations)
        + f". Set {ENV}=1 to run it deliberately; a debug configuration may never be used for CP4 correctness or "
        "production claims."
    )
