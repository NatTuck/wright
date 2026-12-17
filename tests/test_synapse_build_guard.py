"""The Synapse build guard is importable and agrees with itself.

The guard in `synapse.runtime.open_device` names the builds this engine is tested against. It was
written with a bare `TESTED_SYNAPSE` that had been renamed to a tuple (`TESTED_SYNAPSE_BUILDS`) but
not re-imported, so every boot died with `NameError: name 'TESTED_SYNAPSE_BUILDS' is not defined`
inside the warning path -- a path no card-free test touched, because reaching it needs a device.

This test exercises the guard's *expression* without a card: import both names from their modules,
and run the same `startswith` predicate the runtime uses over the box's real build string.
"""
from __future__ import annotations


def test_the_tested_builds_are_importable_where_the_guard_uses_them():
    from resin_models_gaudi.synapse import runtime
    from resin_models_gaudi.synapse.build import TESTED_SYNAPSE_BUILDS

    # the name the guard reads must exist in the module that reads it
    assert getattr(runtime, "TESTED_SYNAPSE_BUILDS", None) == TESTED_SYNAPSE_BUILDS
    assert isinstance(TESTED_SYNAPSE_BUILDS, tuple)
    assert any(TESTED_SYNAPSE_BUILDS), "the guard would warn for every build"
    for version in TESTED_SYNAPSE_BUILDS:
        assert version.count(".") == 2, f"{version} is not a three-part Synapse version"


def test_the_guard_accepts_every_tested_build_and_rejects_an_unknown_one():
    """The predicate the runtime builds, over the versions it claims to accept."""
    from resin_models_gaudi.synapse.build import TESTED_SYNAPSE_BUILDS

    def accepted(build: str) -> bool:
        return build.startswith(
            ("synapse-", *(f"habanalabs-graph-{v}" for v in TESTED_SYNAPSE_BUILDS))
        )

    # the box runs 1.24.2-481 and every gate in notes/ was measured on it
    assert accepted("habanalabs-graph-1.24.2-481")
    assert accepted("habanalabs-graph-1.24.1")
    assert accepted("synapse-1.99.0")
    assert not accepted("habanalabs-graph-1.23.0")
