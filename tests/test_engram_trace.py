"""`scripts/engram_trace.py` against synthetic trace files: the reader that answers the two questions a
`RESIN_DS41_ENGRAM_LOG` boot leaves behind.

The reader is the instrument's whole value -- a trace nobody can read is not a trace -- so it is tested
on the two answers it must give and the two failures it must name, and its exit code is part of the
contract (0 clean, 1 something to look at, so a harness can gate on it):

  * every rank agrees on every verify step's committed positions -> 0, and it says the per-rank position
    divergence is refuted;
  * one rank's positions differ -> 1, naming the step, both ranks and both position lists;
  * a `before` answered by `restore` for a sequence that HAD a record -> 1, naming the call site;
  * a `before` that failed -> 1, naming the call site and the position.

The line grammar is the one the native executor writes (`crates/resin-py/src/gaudi_ds41.rs`, `trace`).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def reader():
    spec = importlib.util.spec_from_file_location(
        "engram_trace", ROOT / "scripts" / "engram_trace.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["engram_trace"] = module
    spec.loader.exec_module(module)
    return module


def before(site: str, seq: int, pos0: int, *, rec: tuple[int, int] | None, served: str, ok=True):
    start, end = rec if rec else ("-", "-")
    after = (pos0, pos0) if served == "restore" and ok else ("-", "-")
    return (
        f"before site={site} seq={seq} pos0={pos0} from={pos0 - 3} rec_start={start} "
        f"rec_end={end} served={served} after_start={after[0]} after_end={after[1]} "
        f"n=3 first=0 blocks=128 ok={'true' if ok else 'false'}"
    )


def verify(*committed: int) -> str:
    starts = ",".join(str(c - 1) for c in committed)
    counts = ",".join("1" for _ in committed)
    return (
        f"verify seq={','.join('7' for _ in committed)} starts={starts} counts={counts} "
        f"accepted={','.join('0' for _ in committed)} committed={','.join(map(str, committed))}"
    )


def write(tmp_path: Path, ranks: dict[int, list[str]]) -> str:
    base = tmp_path / "engram"
    for rank, lines in ranks.items():
        Path(f"{base}.rank{rank}").write_text("\n".join(lines) + "\n")
    return str(base)


def run(tmp_path: Path, ranks: dict[int, list[str]], capsys) -> tuple[int, str]:
    path = write(tmp_path, ranks)
    code = reader().main(["engram_trace.py", path])
    return code, capsys.readouterr().out


def test_the_ranks_agreeing_refutes_the_divergence(tmp_path, capsys):
    """Four ranks, three verify steps, the same positions: one line says the hypothesis is dead."""
    lines = [
        before("prefill", 7, 0, rec=None, served="record"),
        before("decode", 7, 16000, rec=(15997, 16000), served="record"),
        verify(16001, 16001),
        before("speculate", 7, 16001, rec=(15998, 16001), served="record"),
        verify(16003, 16003),
        verify(16005, 16005),
        before("decode", 7, 16005, rec=(16002, 16005), served="record"),
    ]
    code, out = run(tmp_path, {r: lines for r in range(4)}, capsys)
    assert code == 0, out
    assert "ranks [0, 1, 2, 3]" in out
    assert "verify steps compared 3" in out
    assert "verify positions AGREE" in out
    assert "REFUTED" in out


def test_a_disagreeing_rank_names_the_step_and_both_values(tmp_path, capsys):
    """The line that would have settled run 1660: which verify step, which rank, which positions."""
    same = [before("decode", 7, 16000, rec=(15997, 16000), served="record")]
    agree = same + [verify(16001), verify(16002)]
    diverged = same + [verify(16001), verify(16004)]
    code, out = run(
        tmp_path, {0: agree, 1: agree, 2: diverged, 3: agree}, capsys
    )
    assert code == 1, out
    assert "verify positions DISAGREE" in out
    assert "verify step 1" in out
    assert "16002" in out and "16004" in out


def test_a_late_restore_names_its_call_site(tmp_path, capsys):
    """A `restore` for a sequence that HAD a record is the desynchronisation, and the site names the caller."""
    lines = [
        before("decode", 7, 16380, rec=(16377, 16381), served="record"),
        # the record does not reach 16381, and the sequence had one: this is the failure's precondition
        before("decode", 7, 16381, rec=(16377, 16381), served="restore", ok=False),
    ]
    code, out = run(tmp_path, {r: lines for r in range(4)}, capsys)
    assert code == 1, out
    assert "LATE 4" in out
    assert "FAILED 4" in out
    assert "site=decode seq=7 pos0=16381" in out
    assert "record=[16377,16381]" in out


def test_a_cold_restore_is_legitimate(tmp_path, capsys):
    """A sequence with no record restoring from a block tail is a prefix hit, not a defect."""
    lines = [
        before("prefill", 9, 15872, rec=None, served="restore"),
        before("decode", 9, 16000, rec=(15869, 16000), served="record"),
        verify(16001),
    ]
    code, out = run(tmp_path, {r: lines for r in range(4)}, capsys)
    assert code == 0, out
    assert "cold 4" in out


def test_a_different_number_of_verify_steps_is_reported(tmp_path, capsys):
    """A rank that made a different draft decision is a divergence too, and it is not a position one."""
    lines = [before("decode", 7, 16000, rec=(15997, 16000), served="record"), verify(16001)]
    other = lines + [verify(16002)]
    code, out = run(tmp_path, {0: lines, 1: other}, capsys)
    assert code == 1, out
    assert "different NUMBER of verify steps" in out


def test_no_trace_files_is_a_named_error(tmp_path):
    with pytest.raises(SystemExit, match="no trace files"):
        reader().main(["engram_trace.py", str(tmp_path / "absent")])
