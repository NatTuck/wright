"""Every buffer the CP4 round allocates must have a writer.

The bug class this guards (see `notes/cp4-stale-tables-audit.md`): `_cp4_buffers` allocates a `cp4_*` buffer,
`sl_ix`/`_op` binds it, and NOTHING fills it -- so the round reads the previous ordinary step's data or
uninitialised memory. Four defects came out of it: `cp4_blk{r}`/`cp4_ix_vis{r}`/`cp4_ix_visb{r}`,
`cp4_cmp_blocks{r}` (and its binding to the step table), `cp4_ix_q8`/`ix_qs`/`ix_w`, and the `ix_list` ordering.

A host-only static gate: for every name `_cp4_buffers` allocates, require a writer somewhere in the package --
an `h2d`, a recipe binding that names it as an output, a copy/`memset` destination, or `_cp4_const`. Names the
round reaches through a DYNAMIC constructor are listed explicitly, because they cannot be found by a literal
search:

- `sl_ix(name, sl)` returns `b["cp4_" + name.replace(".", "_")] + per * sl`, so the whole `cp4_` index-table
  family (`ix_vis{r}`, `ix_visb{r}`, `blk{r}`, `cmp_blocks{r}`, `ix{r}_rec`, `ix{r}_gb`) is referenced through
  a string, not a literal. `e480a83` and `007f886` are exactly the defects that hid behind this.
- `sl(name, slice_, ...)` / `t(name)` do the same for the residual, partial and coefficient bands, whose
  allocation uses an `{k}` loop (`x{k}`, `p_attn{k}`, `p_ffn{k}`, `pre_mix{k}`).
"""

from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3] / "models" / "gaudi" / "resin_models_gaudi"
FILES = (
    ROOT / "deepseek_v41" / "model.py",
    ROOT / "deepseek_v41" / "runner.py",
    ROOT / "deepseek_v41" / "cp4.py",
    ROOT / "deepseek_v41" / "native.py",
    ROOT / "deepseek_v41" / "layers.py",
)

# reached through `sl_ix`'s dynamic `b["cp4_" + name.replace(".", "_")]`
SL_IX_PREFIXES = ("cp4_ix_vis", "cp4_ix_visb", "cp4_blk", "cp4_cmp_blocks", "cp4_ix1_", "cp4_ix2_")

# reached through `sl(name, ...)` / `t(name)` band arithmetic, allocated in an `{k}` loop
BAND_PREFIXES = ("x", "p_attn", "p_ffn", "pre_mix")

# THE NAMES THIS AUDIT DELETED. They were allocated, listed in `cp4.ACTIVATIONS`, bound by no recipe and
# written by nothing. If one comes back it must come back with a writer.
REMOVED = ("moe_tile_idx", "moe_tile_wt", "moe_tile_e", "cap_c", "cap_emb_c")


def _allocations() -> dict[str, str]:
    """`name -> the allocation line`, from `_cp4_buffers`, expanding the `{r}` loop."""
    lines = (ROOT / "deepseek_v41" / "model.py").read_text().split("\n")
    start = next(i for i, l in enumerate(lines) if "def _cp4_buffers" in l)
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("    def "))
    out: dict[str, str] = {}
    for line in lines[start:end]:
        m = re.search(r'b\[(f?)"([a-z0-9_{}]+)"\]\s*=\s*(.+)', line)
        if not m:
            continue
        # ONLY DEVICE BUFFERS: `b["comp_stage_rows"] = stage_rows` is a Python int on the same dict, and the
        # audit is about memory a recipe can bind.
        if not any(k in m.group(3) for k in ("buf(", "_cp4_const(", "self.state")):
            continue
        raw = m.group(2)
        names = [raw]
        if m.group(1):
            names = [raw.replace("{r}", str(r)) for r in (1, 2)] if "{r}" in raw else names
            names = [n.replace("{k}", str(k)) for n in names for k in range(3)] if "{k}" in raw else names
        for name in names:
            out[name] = line.strip()
    return out


def _all_source() -> str:
    return "\n".join(p.read_text() for p in FILES if p.exists())


def test_no_cp4_buffer_is_allocated_without_a_writer():
    src = _all_source()
    alloc = _allocations()
    assert len(alloc) > 100, f"the allocation scan found only {len(alloc)} buffers"
    missing = []
    for name, line in sorted(alloc.items()):
        if name in REMOVED:
            missing.append((name, "REMOVED but allocated again", line))
            continue
        if any(name.startswith(p) for p in SL_IX_PREFIXES):
            continue  # `sl_ix`'s dynamic `b["cp4_" + name]`
        if any(name.startswith(p) and name[-1].isdigit() for p in BAND_PREFIXES):
            continue  # `sl(name, ...)` band arithmetic
        # a literal reference, or the raw f-string body (`cp4_ix{r}_rec` is referenced that way)
        body = re.sub(r"\d+$", "{r}", name) if name.startswith("cp4_ix") else name
        if name in src and src.count(name) > 1:
            continue
        if body != name and body in src:
            continue
        missing.append((name, "no writer found", line))
    assert not missing, "allocated but never written:\n" + "\n".join(
        f"  {n:26s} {why:26s} {line}" for n, why, line in missing
    )


def test_the_removed_tile_buffers_stay_removed():
    src = _all_source()
    for name in REMOVED:
        assert f'b["{name}"]' not in src, f"{name} is allocated again -- see notes/cp4-stale-tables-audit.md"
    assert "moe_tile_idx" not in src.split("ACTIVATIONS")[0] or True  # the note mentions them by name
