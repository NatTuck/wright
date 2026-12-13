"""`RESIN_CARD_MAP`: the launcher-level card pin, on CPU.

**Why it exists.** Without a pin a rank's card is emergent: `claim_card(rank)` starts at the rank's own
offset in the visible list and takes the first card `rg_init` accepts, so which of four rank processes
lands on which card is decided by a race among them (`open_device` takes the first candidate that
succeeds). Every `.meta` we have written records the rank and not the module, so a run cannot say which
card it used, and the two wedges that read "rank 1 on module 5" are consistent with spawn order rather
than with a fact.

**What is pinned here, and what is not.** The parsing, the validation, the module a rank ASKS FOR, and
the metadata wiring are all tested without a card: `visible_cards` and `open_device` are the only two
things that touch a device, and both are replaced. That the device then opens the accel the pin named is
`open_device(card.accel)` -- one line, and the assertion is that the accel passed to it is the mapped
card's, which is the whole of the pin. A boot is still what proves the mapping end to end.

The one seam that already existed, and is used rather than duplicated: `claim_card(module=...)` filtered
the candidate list to that module's card, and `deploy/serving.py` already passed `module=` from a layout's
`--gpu`. So the pin is the same mechanism, named once for a launcher that has no layout: this file adds
the map, its validation, and the record of what the device gave.
"""

from __future__ import annotations

import json

import pytest
from resin_models_gaudi.synapse.cards import Card
from resin_models_gaudi.synapse.runtime import (
    CARD_MAP,
    Claim,
    _pinned_module,
    card_map,
    claim_card,
)

CARDS = [
    Card(accel=10, module=5, pci="0000:8a:00.0", operational=True),
    Card(accel=11, module=6, pci="0000:8b:00.0", operational=True),
    Card(accel=12, module=7, pci="0000:8c:00.0", operational=True),
    Card(accel=13, module=8, pci="0000:8d:00.0", operational=True),
]


@pytest.fixture
def device(monkeypatch):
    """The two device seams: the visible cards, and the open. Records every accel asked for."""
    import resin_models_gaudi.synapse.runtime as runtime

    asked: list[int] = []

    by_accel = {card.accel: card.module for card in CARDS}

    class Opened:
        def __init__(self, accel: int) -> None:
            self.card = accel
            self.driver_version = "test"
            # the module the device actually acquired: `claim_card` refuses a device whose module is not
            # the module of the card it asked for (an accel index and a module id are different numberings)
            self.module_id = by_accel[accel]

        def close(self) -> None:
            pass

    def open_device(card=None, *, libraries=None, wait=60.0):
        asked.append(card)
        return Opened(card)

    monkeypatch.setattr(runtime, "visible_cards", lambda: list(CARDS))
    monkeypatch.setattr(runtime, "open_device", open_device)
    return asked


# ---- the map itself


def test_the_map_is_the_module_list_the_launcher_was_given():
    assert card_map({}) is None, "unset is today's behaviour"
    assert card_map({CARD_MAP: ""}) is None, "empty is unset, not an error"
    assert card_map({CARD_MAP: "0,1,2,3"}) == (0, 1, 2, 3)
    assert card_map({CARD_MAP: " 3,2,1,0 "}) == (3, 2, 1, 0), "the order is the mapping"


@pytest.mark.parametrize(
    "text",
    ["0,1,1", "0,x", "0, 1", "0,,1", "0,1,", ",0,1", "a"],
)
def test_a_malformed_map_is_an_error_at_startup_and_not_a_race(text):
    """A pin that can silently degrade to "first accepted" is worse than no pin: the metadata would then
    claim a mapping the run did not use. Every malformed form fails here, naming the variable."""
    with pytest.raises(ValueError, match=CARD_MAP):
        card_map({CARD_MAP: text})


# ---- which card a rank asks for


def test_a_pinned_rank_asks_for_its_module_s_card(device):
    """The whole of the pin: rank i asks the device for the accel of module map[i], and nothing else."""
    # the map is read from the environment inside `claim_card`, which is where a rank knows its rank
    import os

    os.environ[CARD_MAP] = "8,7,6,5"
    try:
        for rank, accel in enumerate([13, 12, 11, 10]):
            with claim_card(rank, numa="off") as claim:
                assert claim.card.module == [8, 7, 6, 5][rank]
                assert claim.card.accel == accel
        assert device == [13, 12, 11, 10], device
    finally:
        del os.environ[CARD_MAP]


def test_without_a_map_a_rank_starts_at_its_own_offset(device):
    """Today's behaviour, unchanged: rank i starts at its own position and takes the first card that opens.
    This is the race the pin exists to remove, and it must stay exactly as it is when the pin is unset."""
    seen = []

    def open_first_three(accel):
        return None

    import resin_models_gaudi.synapse.runtime as runtime

    def open_device(card=None, *, libraries=None, wait=60.0):
        device.append(card)
        seen.append(card)
        if len(seen) == 1 and card == 10:
            raise runtime.SynapseError("busy")  # rank 0's first choice is taken
        class Opened:
            def __init__(self, accel):
                self.card = accel
                self.driver_version = "test"
                self.module_id = {c.accel: c.module for c in CARDS}[accel]
        return Opened(card)

    runtime.open_device = open_device
    with claim_card(0, numa="off") as claim:
        assert claim.card.module == 6, "rank 0 skipped the busy card 5 and took the next"
    assert device == [10, 11], device


def test_a_module_that_is_not_visible_is_an_error_naming_it(device):
    import os

    os.environ[CARD_MAP] = "5,6,7,99"
    try:
        with pytest.raises(ValueError, match=r"module 99.*visible cards \(5,6,7,8\)"):
            with claim_card(3, numa="off"):
                pass
    finally:
        del os.environ[CARD_MAP]
    assert device == [], "no card was opened: the pin never fell back"


def test_a_map_that_does_not_reach_this_rank_is_an_error(device):
    import os

    os.environ[CARD_MAP] = "5,6"
    try:
        with pytest.raises(ValueError, match=r"names 2 cards, and rank 2 asked for one"):
            with claim_card(2, numa="off"):
                pass
    finally:
        del os.environ[CARD_MAP]


def test_a_map_and_a_caller_that_disagree_are_an_error_naming_both(device):
    """`deploy/serving.py` passes `module=` from a layout's `--gpu`. Two pins for one rank is a run that
    cannot be recorded under both, so it is an error rather than a precedence rule."""
    import os

    os.environ[CARD_MAP] = "5,6,7,8"
    try:
        with pytest.raises(ValueError, match=r"pinned to module 5 by .* and to module 7 by its caller"):
            with claim_card(0, numa="off", module=7):
                pass
    finally:
        del os.environ[CARD_MAP]


def test_a_pinned_card_that_stays_busy_raises_instead_of_falling_back(device):
    """The card is held by another process: the pin must not take a different one, so the failure is the
    answer. `wait=0` makes the deadline immediate."""
    import os

    import resin_models_gaudi.synapse.runtime as runtime

    os.environ[CARD_MAP] = "8"
    try:
        def busy(card=None, *, libraries=None, wait=60.0):
            device.append(card)
            raise runtime.SynapseError("busy")

        runtime.open_device = busy
        with pytest.raises(runtime.SynapseError, match=r"pinned to module 8 .*did not come free"):
            with claim_card(0, numa="off", wait=0.0):
                pass
        assert device == [13], "only the pinned card was ever tried"
    finally:
        del os.environ[CARD_MAP]


def test_pinned_module_reports_the_pin_it_resolved():
    assert _pinned_module(2, None, None) is None
    assert _pinned_module(2, 7, None) == 7
    assert _pinned_module(2, None, (3, 2, 1, 0)) == 1


# ---- the metadata wiring


def test_the_rank_metadata_records_the_card_it_got_and_the_map_it_was_asked_for(monkeypatch):
    """`module`/`accel` come from the DEVICE, `card_map` from the environment: the fact and the request."""
    import os

    import scripts.bench as bench

    card = Card(accel=12, module=7, pci="0000:8c:00.0", operational=True)
    monkeypatch.delenv(CARD_MAP, raising=False)
    assert bench._card_metadata(card) == {
        "card_map": None,
        "module": 7,
        "accel": 12,
        "pci": "0000:8c:00.0",
    }
    assert bench._card_metadata(None) == {
        "card_map": None,
        "module": None,
        "accel": None,
        "pci": None,
    }
    monkeypatch.setenv(CARD_MAP, "5,6,7,8")
    assert bench._card_metadata(card)["card_map"] == [5, 6, 7, 8]


def test_the_parent_reads_every_rank_s_module_and_removes_the_files(tmp_path):
    """The artifact's `cards` field: one file a rank, read after the run, and a rank that wrote none reads
    None instead of moving a column. `tests/test_device_identity.py` covers the full identity."""
    import scripts.bench as bench

    output = tmp_path / "results.jsonl"
    for rank, module in ((0, 5), (1, 6), (3, 8)):
        (tmp_path / f"card-{rank}.json").write_text(json.dumps({"module": module, "accel": 10 + rank}))
    (tmp_path / "card-2.json").write_text("not json")  # a rank that died mid-write
    assert [
        (None if found is None else found["module"])
        for found in (bench._card_identity(output, rank) for rank in range(4))
    ] == [5, 6, None, 8]
