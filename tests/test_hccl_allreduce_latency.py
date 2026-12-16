"""``bench/hccl_allreduce_latency.py`` reaches the cards through ``resin.process.spawn`` correctly.

WHY THIS FILE EXISTS. The microbench's first run on a granted slot died before any device work:
``spawn(_worker, args=...)`` -- ``devices`` is a required keyword-only argument of ``resin.process.spawn``,
and nothing on the host had exercised the call. The slot was lost to a one-line signature error. These tests
run the script's OWN ``launch`` path with a stub worker on ``cpu`` devices (``tests/test_process.py``'s
idiom): the pin checks, the spawn, the four ranks' records and the report's arithmetic, with no card.

The real call is exactly ``scripts/bench.py``'s: ``devices=["hpu"] * world, numa="off"``; a rank's card is the
pin's (``RESIN_CARD_MAP``: rank i takes module map[i]), taken by ``claim_card`` -- never an accel index.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _stub_worker(rank: int, port: int, reps: int, out: str) -> None:
    """The real worker's shape with no device: per size, a device time that is byte-proportional plus a
    fixed 40 us, and a host issue time -- so the report's ratio and verdict are exercised on known numbers."""
    from bench.hccl_allreduce_latency import SIZES_KB

    results = [
        {"kb": kb, "device_us": 40.0 + kb * 0.5 + rank * 0.1, "host_issue_us": 30.0 + rank, "check": 1.0}
        for kb in SIZES_KB
    ]
    Path(out).with_suffix(f".{rank}.json").write_text(json.dumps(results))


@pytest.fixture
def pinned(monkeypatch, tmp_path):
    monkeypatch.setenv("RESIN_CARD_MAP", "4,5,6,7")
    return tmp_path / "latency.json"


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_launch_refuses_without_the_pin(monkeypatch, tmp_path):
    from bench.hccl_allreduce_latency import launch

    monkeypatch.delenv("RESIN_CARD_MAP", raising=False)
    with pytest.raises(SystemExit, match="RESIN_CARD_MAP"):
        launch(4, _port(), 3, str(tmp_path / "x.json"), _stub_worker, device="cpu")


def test_launch_refuses_a_pin_of_the_wrong_length(monkeypatch, tmp_path):
    from bench.hccl_allreduce_latency import launch

    monkeypatch.setenv("RESIN_CARD_MAP", "4,5,6")
    with pytest.raises(SystemExit, match="spawns 4 ranks"):
        launch(4, _port(), 3, str(tmp_path / "x.json"), _stub_worker, device="cpu")


def test_launch_spawns_four_ranks_through_the_real_call(pinned):
    """The call that failed on the slot, with bench.py's exact arguments, on cpu devices."""
    from bench.hccl_allreduce_latency import launch

    launch(4, _port(), 3, str(pinned), _stub_worker, device="cpu")
    ranks = [json.loads(pinned.with_suffix(f".{r}.json").read_text()) for r in range(4)]
    assert [len(r) for r in ranks] == [5, 5, 5, 5]
    assert ranks[3][0]["host_issue_us"] == 33.0, "the stub's rank reaches its own record"


def test_report_reads_the_max_over_ranks_and_decides(pinned):
    from bench.hccl_allreduce_latency import launch, report

    launch(4, _port(), 3, str(pinned), _stub_worker, device="cpu")
    verdict = report(pinned, 3)
    t = verdict["table"]
    # max over ranks: device = 40 + 0.5 kb + 0.3, host = 33
    assert t[20]["device_us"] == pytest.approx(50.3)
    assert t[10]["device_us"] == pytest.approx(45.3)
    assert t[20]["host_issue_us"] == 33.0
    assert verdict["ratio_20_10"] == pytest.approx(50.3 / 45.3)
    assert verdict["verdict"].startswith("barrier-bound"), "the stub's 20/10 ratio is 1.11: the falsifier's"
    saved = json.loads(pinned.read_text())
    assert saved["reps"] == 3 and len(saved["ranks"]) == 4 and saved["verdict"] == verdict["verdict"]


def test_a_byte_proportional_table_is_called_byte_bound(monkeypatch, tmp_path):
    from bench.hccl_allreduce_latency import report

    for r in range(4):
        rows = [{"kb": kb, "device_us": kb * 2.0, "host_issue_us": 30.0} for kb in (5, 10, 20, 40, 80)]
        tmp_path.joinpath(f"y.{r}.json").write_text(json.dumps(rows))
    verdict = report(tmp_path / "y.json", 1)
    assert verdict["ratio_20_10"] == pytest.approx(2.0)
    assert verdict["verdict"].startswith("byte-bound")


def test_the_real_worker_pins_by_module_not_accel_index():
    """The production worker takes its card through ``claim_card`` (the pin's module) and never through
    ``open_device(index)`` or ``RESIN_GAUDI_CARD``."""
    source = Path(__file__).resolve().parents[1].joinpath("bench/hccl_allreduce_latency.py").read_text()
    assert "claim_card(rank)" in source
    assert "RESIN_GAUDI_CARD" not in source
    assert "open_device(" not in source.split("def _worker")[1].split("def launch")[0]
