"""Shared fixtures for the Gaudi model tests.

`device` and `recipes` were duplicated in several test modules; a new test file could not see them at all, which
is why the rows-arm tools could not be written without a boot. Defined once here, pytest makes them available to
every module in this directory, and a module that defines its own still shadows this one harmlessly.
"""
from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="session")
def device():
    """One Gaudi card for the session; skips the test if none is free (the space shares cards with siblings)."""
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


@pytest.fixture(scope="session")
def recipes(device, tmp_path_factory):
    """The recipe cache: compile once per graph shape, reuse across tests."""
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(device, tmp_path_factory.mktemp("recipes"))
