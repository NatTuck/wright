"""Device identity: a card is named by its module, and an index is a derived rendering of it.

`03-porting.md` §3.7 (all MEASURED): **"reason and pin in module ids; treat any index list as a derived,
position-dependent rendering of the module set"**, and **"card N == module N is not a rule — it is a
coincidence when it holds."** The numberings on this box, measured today:

    /sys/class/accel  accelN -> module    accel0->6  accel1->7  accel2->4  accel3->5
                                          (accel4->3 accel5->2 accel6->1 accel7->0)
    hl-smi -Q index   index  -> module    0->6  1->7  2->4  3->5
    HABANA_VISIBLE_MODULES=4,5,6,7        the allocation, in module ids
    local index (offset into the above)   0->4  1->5  2->6  3->7

**None of these is the identity except the module id**, and the three index rows disagree with each
other and with the modules. What this file pins:

  * a pin in module space is resolved through `Card.module` and reaches the device as that card's
    **accel** — so a card set whose modules and accels are permuted (as they are here) still lands on
    the module that was asked for, and a `claim_card` that compared the pin to `Card.accel` fails;
  * the acquire is checked against the record: the device reports the module it holds
    (`Device.module_id`, from `rgModuleId`) and a disagreement with the card's `module_id` is refused,
    because a run that acquired one card and recorded another is the failure this is about;
  * the record carries all three numberings — module, accel, PCI — plus the measured `hl-smi` index map,
    so no reader has to convert.

`RESIN_GAUDI_CARD` (the ~50 test/tool scripts) is an **accel index** — it goes straight to
`open_device(card)` — while `RESIN_CARD_MAP` is **module ids**. Two adjacent names, two numberings; the
last test here says so, because that is the trap.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from resin_models_gaudi.synapse.cards import Card, visible_cards
from resin_models_gaudi.synapse.runtime import CARD_MAP, claim_card

# THIS BOX, measured: accel and module are permuted, so "card N == module N" is false for 3 of 4.
BOX = [
    Card(accel=0, module=6, pci="0000:b3:00.0", operational=True),
    Card(accel=1, module=7, pci="0000:b4:00.0", operational=True),
    Card(accel=2, module=4, pci="0000:cc:00.0", operational=True),
    Card(accel=3, module=5, pci="0000:cd:00.0", operational=True),
]


@pytest.fixture
def box(monkeypatch):
    """The device seams, on a card set where no index equals its module. Records (accel, module) asked."""
    import resin_models_gaudi.synapse.runtime as runtime

    asked: list[tuple[int, int]] = []
    by_accel = {card.accel: card for card in BOX}

    class Opened:
        def __init__(self, accel: int) -> None:
            self.card = accel
            self.driver_version = "test"
            self.module_id = by_accel[accel].module  # what `rg_init` acquired, reported back

        def close(self) -> None:
            pass

    def open_device(card=None, *, libraries=None, wait=60.0):
        asked.append((card, by_accel[card].module))
        return Opened(card)

    monkeypatch.setattr(runtime, "visible_cards", lambda: list(BOX))
    monkeypatch.setattr(runtime, "open_device", open_device)
    return asked


# ---- the numbering guard


def test_a_module_pin_reaches_the_device_as_that_module_s_accel(box, monkeypatch):
    """The guard against the whole class: the pin is in module space, and the accel it lands on is looked
    up. Module 4 is accel **2** on this box, so a `claim_card` that compared the pin to `Card.accel`
    would ask for accel 4 (which does not exist here) and this test would fail."""
    monkeypatch.setenv(CARD_MAP, "4,5,6,7")
    for rank, module in enumerate([4, 5, 6, 7]):
        with claim_card(rank, numa="off") as claim:
            assert claim.card.module == module, f"rank {rank} asked for module {module}"
            assert claim.card.accel == {4: 2, 5: 3, 6: 0, 7: 1}[module]
    assert box == [(2, 4), (3, 5), (0, 6), (1, 7)], box


def test_a_device_that_acquired_a_different_module_is_refused(box, monkeypatch):
    """The acquire is checked against the record. A device whose `module_id` is not the module of the card
    that was asked for means an index and a module id were conflated somewhere, and the run would serve
    one card while recording another -- so it is refused, naming both."""
    import resin_models_gaudi.synapse.runtime as runtime

    class Wrong:
        card = 2
        driver_version = "test"
        module_id = 6  # accel 2 is module 4 on this box, so this device is on the wrong card

        def close(self) -> None:
            pass

    monkeypatch.setattr(runtime, "open_device", lambda card=None, **k: Wrong())
    with pytest.raises(runtime.SynapseError, match=r"accel 2, whose module_id is 4.*acquired module 6"):
        with claim_card(0, numa="off", module=4):
            pass


def test_the_device_reports_the_module_it_acquired():
    """The guard has something to compare: `Device.module_id` comes from `rgModuleId`, not from the
    argument. This is a structural fact about the runtime, and the only part of the guard a CPU can see."""
    import inspect

    from resin_models_gaudi.synapse import runtime

    source = inspect.getsource(runtime.Device.__init__)
    assert "self.module_id = lib.rg_module_id()" in source


def test_visible_cards_selects_by_module_not_by_accel(tmp_path):
    """"HABANA_VISIBLE_MODULES lists the modules a process may use" -- modules. On the box's permuted card
    set, selecting `4,6` must give accel 2 and accel 0, never accel 4 or 6 (which are other cards, or
    none)."""
    for card in BOX:
        device = tmp_path / "devices" / card.pci
        device.mkdir(parents=True)
        (device / "module_id").write_text(f"{card.module}\n")
        (device / "status").write_text("Operational\n")
        node = tmp_path / f"accel{card.accel}"
        node.mkdir()
        (node / "device").symlink_to(device)
    chosen = visible_cards({"HABANA_VISIBLE_MODULES": "4,6"}, tmp_path)
    assert [(card.module, card.accel) for card in chosen] == [(4, 2), (6, 0)]


# ---- the record


def test_the_record_carries_all_three_numberings_of_a_card(tmp_path):
    """`module` (the identity), `accel` (the `/sys/class/accel` path `rg_init` takes) and `pci` (what the
    NUMA binding and `hl-smi` name). A reader with one of them has to convert; that is the mistake."""
    import scripts.bench as bench

    card = Card(accel=2, module=4, pci="0000:cc:00.0", operational=True)
    assert bench._card_metadata(card) == {
        "card_map": None,
        "module": 4,
        "accel": 2,
        "pci": "0000:cc:00.0",
    }
    output = tmp_path / "results.jsonl"
    (tmp_path / "card-0.json").write_text(
        json.dumps({"module": 4, "accel": 2, "pci": "0000:cc:00.0"})
    )
    assert bench._card_identity(output, 0) == {
        "module": 4,
        "accel": 2,
        "pci": "0000:cc:00.0",
    }
    assert bench._card_identity(output, 1) is None, "a rank that never claimed a card"


def test_the_hl_smi_map_is_measured_and_parsed(monkeypatch):
    """The vendor tool's own numbering, for reading a record beside an `hl-smi` dump: on this box
    `0->6, 1->7, 2->4, 3->5`, so a rank pinned to module 4 is the card `hl-smi` calls index 2."""
    import scripts.bench as bench

    class Done:
        returncode = 0
        stdout = "index, module_id\n0, 6\n1, 7\n2, 4\n3, 5\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Done())
    assert bench.hl_smi_map() == {"0": 6, "1": 7, "2": 4, "3": 5}, "string keys: the record is JSON"


@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param(FileNotFoundError("hl-smi"), id="not-installed"),
        pytest.param(subprocess.TimeoutExpired("hl-smi", 10), id="hangs"),
    ],
)
def test_a_map_that_cannot_be_read_is_null_and_never_fatal(monkeypatch, outcome):
    """A run that could not read the map records `null` rather than a guess, and never fails because of it:
    the module ids are the identity and the map is for the reader's convenience."""
    import scripts.bench as bench

    def run(*args, **kwargs):
        raise outcome

    monkeypatch.setattr(subprocess, "run", run)
    assert bench.hl_smi_map() is None


def test_a_nonzero_hl_smi_exit_is_null(monkeypatch):
    import scripts.bench as bench

    class Failed:
        returncode = 1
        stdout = ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Failed())
    assert bench.hl_smi_map() is None


# ---- the two env vars, two numberings


def test_the_accel_index_is_a_sysfs_path_and_the_acquire_is_by_module():
    """The runtime's own contract, in the one place a CPU can see it: `rg_init(int card)` takes the
    `/sys/class/accel` index, reads THAT card's `module_id`, and acquires by module
    (`synDeviceAcquireByModuleId`). So the accel index is a path into sysfs and the module is the
    identity -- which is why a mapping may be written in modules and resolved through `Card.module`."""
    from resin_models_gaudi.synapse import runtime

    source = open(runtime.__file__.replace("runtime.py", "native/runtime.cpp")).read()
    assert "RG_API int rg_init(int card)" in source
    assert 'read_sys(card, "module_id")' in source
    assert "synDeviceAcquireByModuleId(&g_dev, module)" in source


def test_the_two_card_variables_are_in_different_numberings():
    """`RESIN_GAUDI_CARD` (~50 scripts under `models/gaudi/`) is an **accel index** -- it goes straight into
    `open_device(card)` -- while `RESIN_CARD_MAP` is **module ids**. Adjacent names, different numberings,
    and on this box `RESIN_GAUDI_CARD=0` is module **6**, not module 0. This test does not rename
    anything; it states the difference where a reader will meet it, and fails if `RESIN_CARD_MAP` ever
    stops being documented as the module one."""
    from resin_models_gaudi.synapse import runtime

    assert runtime.CARD_MAP == "RESIN_CARD_MAP"
    # the numbering is stated in the constant's own docstring, so it is part of the contract a reader meets
    doc = runtime.CARD_MAP.__class__ and open(runtime.__file__).read()
    assert "rank i takes card map[i]" in doc
    # `RESIN_CARD_MAP` is read through `card_map`, whose docstring says it is a module list; the
    # accel-index variable (`RESIN_GAUDI_CARD`) is read by the model scripts, never by the runtime -- if
    # it ever appears here, the two numberings have been mixed and this file's premise has changed.
    assert "module" in (runtime.card_map.__doc__ or "")
    assert "RESIN_GAUDI_CARD" not in open(runtime.__file__).read()
