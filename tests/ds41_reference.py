"""Reference copies of DeepSeek-V4.1's Python step code, which the native executor replaced (tests only): the
numpy table fills (``_fill_positions``, ``_fill_tokens``, ``_fill_draft``, the Engram hash), the Python launch
loops of a step and a draft (``_step_launches``, ``_run_layer``, ``_head``, ``_draft_launches``) and the Engram
context. The native code must equal them: byte for byte (tables), call for call (programs), record for record
(context). A test model is a ``ReferenceModel``: ``DeepSeekV41Gaudi`` with these methods."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.deepseek_v41.cache import (
    HISTORY_TOKENS,
    PAGE_TOKENS,
    PAIR_ROWS,
)
from resin_models_gaudi.deepseek_v41.model import (
    _R_CAND,
    _R_COLUMN,
    _R_DENSE,
    _R_IX,
    _R_IXC,
    _R_PF,
    _R_PFSEL,
    _R_SPARSE,
    DENSE_KEYS,
    HEAD_COLS,
    INDEX_KEYS,
    IX_CHAIN_G,
    PREFILTER_BLOCKS,
    PREFILTER_MIN_CHUNKS,
    DeepSeekV41Gaudi,
    J,
    Row,
    Shape,
    _Program,
    _Tables,
)
from resin_models_gaudi.deepseek_v41.rope import cs_table
from resin_models_gaudi.deepseek_v41.weights import engram_rows, split64

_NONE = np.zeros(0, np.int64)
logger = logging.getLogger("wright")


if TYPE_CHECKING:
    _Model = DeepSeekV41Gaudi  # the methods' ``self`` (ReferenceModel)
else:
    _Model = object


class Reference(_Model):
    """The Python step code's methods (``self``: a DeepSeekV41Gaudi)."""

    host: list[np.ndarray]  # the host copies of the table image (the tests set them)
    _registers: np.ndarray  # a step program's registers (the tests set them)

    def _step_launches(
        self, prog: _Program, s: Shape, counts: dict, logits: str | int | None
    ) -> None:
        """A step's launches in Python: embed, the layers, the DSpark injection, the head (``_head``)."""
        lib, ccl = self.device.lib, self.nranks > 1
        assert prog.embed is not None
        prog.embed.run(lib)
        for layer, ops in enumerate(prog.layers):
            self._run_layer(layer, ops, counts, s, ccl)
        if prog.inject is not None:  # the DSpark stages' window keys at the step's positions
            prog.inject.run(lib)
        self._head(prog, logits, s.T, ccl, s.prefill)

    def _run_layer(
        self, layer: int, ops: dict, counts: dict, s: Shape, ccl: bool
    ) -> None:
        """One layer's launches and collectives in the step's order."""
        dev, lib, T = self.device, self.device.lib, s.T
        if "eg" in ops:
            if "eg_gather" in ops:
                ops["eg_gather"].run(lib)
                if ccl:
                    dev.allreduce(cast(int, self.io["eg_emb"]), 256 * J * T)
            ops["eg"].run(lib)
            if "eg_gate" in ops:
                if ccl:
                    dev.allgather(
                        cast(int, self.io["eg_kv"]),
                        cast(int, self.io["eg_kv_all"]),
                        self.eg_rows_r * T,
                    )
                ops["eg_gate"].run(lib)
        ratio = self.cfg.compress_ratios[layer]
        dense = counts.get(("dense", ratio), False)
        (ops["attn_dense"] if dense and "attn_dense" in ops else ops["attn"]).run(lib)
        if "ixp" in ops:
            ratio = self.cfg.compress_ratios[layer]
            plain = ops["ixp"]
            if counts["sparse"] and "ixsp" in ops:
                # only the candidate entries
                for op in ops["ixsp"][: counts["ixc"]]:
                    op.run(lib)
                for op in ops.get("ixsp_tail", []):
                    op.run(lib)
            elif counts["cand"]:
                for op in ops["ixc2"][: counts["pf", ratio]]:
                    op.run(lib)
                for op in ops.get("ixc_tail", []):
                    op.run(lib)
            else:
                for op in plain[: counts[ratio]]:
                    op.run(lib)
            # The rows arm's dense-index launches and its selection, transcribed from `_step_program.index`.
            # `ixsel`/`ixpf` are one launch each, chosen by `Counts::pfsel` (`_R_PFSEL`). `ixdense` runs when the
            # step is NOT dense: the program puts those launches in arm 0 of the `_R_DENSE` select and leaves arm 1
            # empty, which is the opposite of `row_ops`'s docstring ("only a dense step launches them") and of the
            # attention's own dense select -- see the PR report; transcribed as the program has it, because this
            # loop's job is to make the same calls.
            if ops.get("ixdense") and not dense:
                for op in ops["ixdense"]:
                    op.run(lib)
            ixsel, ixpf = ops.get("ixsel"), ops.get("ixpf")
            if ixsel is not None and ixpf:
                if counts.get(("pfsel", ratio)):
                    ixpf.run(lib)
                else:
                    ixsel.run(lib)
            elif ixsel is not None:
                ixsel.run(lib)
        if "out" in ops:
            (ops["out_dense"] if dense and "out_dense" in ops else ops["out"]).run(lib)
        if ccl:
            self._reduce(ops["p_attn"], s)
        ops["ffn"].run(lib)
        if ccl:
            self._reduce(ops["p_ffn"], s)

    def _head(
        self,
        prog: _Program,
        logits: str | int | None,
        T: int,
        ccl: bool,
        prefill: bool,
    ) -> None:
        dev, d = self.device, self.d
        self._column = False
        if logits is None:
            return
        if prefill and logits != "all":
            assert prog.head_sel is not None
            prog.head_sel.run(dev.lib)
            if ccl:
                dev.allgather(self.logits, self.logits_all, d.vocab * HEAD_COLS)
            else:
                dev.copy(self.logits_all, self.logits, 4 * d.vocab * HEAD_COLS)
            return
        assert prog.head is not None
        prog.head.run(dev.lib)
        if prefill:
            # prompt logprobs: the full head, and the sampled last column gathered compact
            column = int(self._registers[_R_COLUMN])
            if ccl:
                dev.allgather(
                    self.logits + 4 * d.vocab * column, self.logits_all, d.vocab
                )
            else:
                dev.copy(
                    self.logits_all,
                    self.logits + 4 * d.vocab * column,
                    4 * d.vocab,
                )
            return
        if ccl:
            dev.allgather(self.logits, self.logits_all, d.vocab * T)
        else:
            dev.copy(self.logits_all, self.logits, 4 * d.vocab * T)

    def _reduce(self, partial: int, s: Shape) -> None:
        """Sum a sub-layer's partial over the ranks, or all-gather it for the next graph to sum."""
        count = self.d.hidden * s.T
        if self.d.gathered(s.T):
            self.device.allgather(partial, self.pall[self.pbuf.index(partial)], count)
        else:
            self.device.allreduce(partial, count)

    def _draft_launches(self, prog: dict, s: Shape, B: int) -> None:
        """A DSpark draft's launches in Python: embed, the stages, the head, the Markov steps of ``B`` rows."""
        dev, lib, ccl = self.device, self.device.lib, self.nranks > 1
        prog["embed"].run(lib)
        for ops in prog["stages"]:
            ops["attn"].run(lib)
            if ccl:
                self._reduce(ops["p_attn"], s)
            ops["ffn"].run(lib)
            if ccl:
                self._reduce(ops["p_ffn"], s)
        prog["head"].run(lib)
        if ccl:
            dev.allgather(self.logits, self.logits_all, self.d.vocab * s.T)
        else:
            dev.copy(self.logits_all, self.logits, 4 * self.d.vocab * s.T)
        prog["markov"][B].run(lib)

    def _fill_draft(
        self, k: int, tb: _Tables, anchors: np.ndarray, rows: Sequence[Row]
    ) -> None:
        """A draft step's tables: row b's block in columns b block .. b block + block - 1 at positions pos0 ..
        (their RoPE), each column's window slot over the stages' pages of the target's last positions before
        pos0 (the block's own keys are not stored), and the block keys' columns and slots."""
        cfg, s, v = self.cfg, tb.shape, tb.v[k]
        T, K, nh, B = s.T, self.block, self.d.heads, len(rows)
        n = B * K
        self.host[k][: tb.nbytes] = 0
        row_of, i_of = np.repeat(np.arange(B), K), np.tile(np.arange(K), B)
        start = np.array([r.pos0 for r in rows], np.int64)
        tok = np.full(n, cfg.dspark_noise_token_id, np.int64)
        tok[i_of == 0] = anchors
        v["tok"][:n] = tok
        v["meta"][:] = (int(start[0]), n, 0, 0)
        pos = np.zeros(T, np.int64)
        pos[:n] = start[row_of] + i_of
        for r in (0, 1):
            cs = self._cs(r, pos)
            v[f"cs{r}"][:] = cs
            v[f"cs{r}_inv"][:, :64] = cs[:, :64]
            v[f"cs{r}_inv"][:, 64:] = -cs[:, 64:]
        q = (
            start[row_of] - 1
        )  # every column's window ends at the position before its anchor
        key0 = np.maximum(q - (cfg.sliding_window - 1), 0) // PAGE_TOKENS * PAGE_TOKENS
        cols, zeros = np.arange(n), np.zeros(n, np.int64)
        slots = v["slots"]
        slots[:, 0] = -1
        slots[:n] = np.stack(
            [zeros, nh * cols, q, key0, start[row_of], zeros, zeros, np.full(n, cfg.sliding_window)], 1
        )  # fmt: skip
        pages = s.win_keys // PAGE_TOKENS
        lat0 = np.full((s.win_slots, pages), -1, np.int64)
        for col in range(n):
            r = rows[row_of[col]]
            idx = key0[col] // PAGE_TOKENS + np.arange(pages) - r.window_first
            ok = (
                (idx >= 0)
                & (idx < len(r.window))
                & (idx + r.window_first <= q[col] // PAGE_TOKENS)
            )
            ok &= q[col] >= 0
            lat0[col] = np.where(ok, np.asarray(r.window)[np.where(ok, idx, 0)], -1)
        v["lat"][:] = -1
        v["rows"][:] = -1  # nothing stored
        for st in range(self.stages):
            layer = self.n_layers + st
            v["lat"][layer] = np.where(lat0 >= 0, lat0 + self._layer_rows[layer], -1)
        v["dsp_bidx"][: n * K] = (row_of[:, None] * K + np.arange(K)).ravel()
        ls = v["dsp_lslots"]
        ls[:, 0] = -1
        ls[:n] = np.stack(
            [zeros, nh * cols, np.full(n, K), zeros, np.full(n, K), cols, zeros, zeros],
            1,
        )
        v["dsp_anchor"][:B] = anchors

    def _cs(self, r: int, positions: np.ndarray) -> np.ndarray:
        """cs_table(positions, freqs[r]); for many positions, rows of the precomputed table"""
        positions = np.asarray(positions, np.int64)
        if len(positions) <= 64:
            return cs_table(positions, self.freqs[r])
        return self._cs_all[r][positions]

    def _sections(
        self, first: int, last: int, logits: str | int | None, prefill: bool = False
    ) -> tuple[int, ...]:
        """The sections (``_step_program``) of layers ``first`` .. ``last`` - 1, with the embedding before them
        when ``first`` is 0 and the injection and the head for ``logits`` after them when ``last`` is the end."""
        n = self.n_layers
        if logits is None:
            head = ()
        elif prefill:
            head = (n + 3,) if logits == "all" else (n + 2,)
        else:
            head = (n + 2,)
        embed = (0,) if first == 0 else ()
        after = (n + 1, *head) if last == n else ()
        return (*embed, *range(1 + first, 1 + last), *after)

    def _one_column(self, logits: str | int | None) -> bool:
        """whether the head gathers one column's logits (``_head``)"""
        return self.nranks > 1 and logits is not None and logits != "all"

    def _step_registers(self, counts: dict) -> np.ndarray:
        """A decode step's counts as the registers of its native program (``_R_*``)."""
        r = self._registers
        r[_R_SPARSE] = counts["sparse"]
        r[_R_CAND] = counts["cand"]
        r[_R_IXC] = counts.get("ixc", 0)
        for ratio in (1, 2):
            r[_R_PFSEL[ratio]] = counts["pfsel", ratio]
            r[_R_IX[ratio]] = counts.get(ratio, 0)
            r[_R_PF[ratio]] = counts.get(("pf", ratio), False)
            r[_R_DENSE[ratio]] = counts.get(("dense", ratio), False)
        return r

    def _fill_tokens(
        self, k: int, tb: _Tables, tokens, n: int, rows: Sequence[Row]
    ) -> None:
        s, v = tb.shape, tb.v[k]
        if tokens is not None:
            v["tok"][:n] = tokens
        if self.engram_layers and self.hashed(s):
            xor = self._engram_older(rows, s.T, tokens)
            for layer in self.engram_layers:
                e = self.cfg.engram_layer_ids.index(layer)
                v[f"eg_xh.{layer}"][:, :J] = xor[:, e, :, 0]
                v[f"eg_xl.{layer}"][:, :J] = xor[:, e, :, 1]
        elif self.engram_layers:
            ids = self._engram_ids(rows, tokens, s.T)
            for layer in self.engram_layers:
                e = self.cfg.engram_layer_ids.index(layer)
                if self.engram == "card":
                    v[f"eg.{layer}"][:] = ids[:, e]
                else:
                    emb = v[f"eg.{layer}"]
                    for r in rows:
                        c = slice(r.column, r.column + r.real)
                        emb[c] = engram_rows(
                            self.src, layer, ids[c, e].reshape(-1)
                        ).reshape(r.real, -1)

    def _fill_positions(
        self, k: int, tb: _Tables, positions, rows: Sequence[Row]
    ) -> dict:
        """Write the tables of host copy ``k`` that follow from the step's positions and rows (all but
        ``_fill_tokens``'); returns the index launches per ratio."""
        cfg, geo, s, v = self.cfg, self.geo, tb.shape, tb.v[k]
        T, n, nh, R = s.T, len(positions), self.d.heads, len(rows)
        for a, b in tb.zero:
            self.host[k][a:b] = 0
        v["meta"][:] = (int(positions[0]), n, 0, 0)
        v["head_cols"][:] = (n - 1) if s.prefill and n else 0
        pos = np.zeros(T, np.int64)
        pos[:n] = positions
        for r in (0, 1):
            cs = self._cs(r, pos)
            v[f"cs{r}"][:] = cs
            v[f"cs{r}_inv"][:, :64] = cs[:, :64]
            v[f"cs{r}_inv"][:, 64:] = -cs[:, 64:]
        # each row's blocks, padded: WINDOW rows and ids from logical block wfirst, HISTORY rows from block 0
        wlen = max(len(r.window) for r in rows)
        wrow, wid = np.zeros((R, wlen), np.int64), np.zeros((R, wlen), np.int64)
        hist = np.full(
            (R, max(self.pages, max(len(r.history) for r in rows))), -1, np.int64
        )
        wfirst, pos0 = np.empty(R, np.int64), np.empty(R, np.int64)
        prev_id = np.zeros(R, np.int64)  # the WINDOW block id of position pos0 - 1
        col_row = np.full(T, -1, np.int64)
        slot_row, slot_b0 = [], []
        for k, r in enumerate(rows):
            wrow[k, : len(r.window)], wid[k, : len(r.window)] = r.window, r.window_ids
            hist[k, : len(r.history)] = r.history
            wfirst[k], pos0[k] = r.window_first, r.pos0
            if r.pos0:
                prev_id[k] = r.window_ids[(r.pos0 - 1) // PAGE_TOKENS - r.window_first]
            col_row[r.column : r.column + r.real] = k
            for b0 in range(0, r.real, s.qb):
                slot_row.append(k)
                slot_b0.append(b0)
        cols = np.flatnonzero(col_row >= 0)
        live = col_row >= 0
        cr, cp = col_row[cols], pos[cols]
        # The bounded attention stream's window gather table, from its CONSUMERS' contract: wslots (T, 8)
        # i32, lane 4 = the column's visible key count klen = pos + 1, because the causal window includes
        # the column's own position (ds_gather_win_blk.c:6-8, layers.py:2247-2248: "field 4 = each
        # column's visible key count"), and the gather bounds every window key by it (ds_gather_win_blk.c:
        # 9-11,19-21: "pos >= the column's visible count klen ... is an INVALID key"; "field 4 = visible
        # key count klen of step-column s"). The kernel's own test pins the same value:
        # test_ds41_tile_stream.py:184-185 `wslots[:, 4] = pos + 1`. Lanes 0-3, 5-7 are unread (0), and a
        # column with no row is bucket-tail padding, which keeps klen 0.
        v["wslots"][:] = 0
        v["wslots"][cols, 4] = pos[cols] + 1
        block = cp // PAGE_TOKENS - wfirst[cr]
        win = np.zeros(T, np.int64)
        win_id = np.zeros(T, np.int64)
        win[cols], win_id[cols] = wrow[cr, block], wid[cr, block]
        last = np.array([r.pos0 + r.real - 1 for r in rows], np.int64)
        last_col = np.array([r.column + r.real - 1 for r in rows], np.int64)
        # window slots, and every layer's store rows and window pages
        sr, sb = np.array(slot_row, np.int64), np.array(slot_b0, np.int64)
        S, pages = len(sr), s.win_keys // PAGE_TOKENS
        q0 = pos0[sr] + sb
        key0 = np.maximum(q0 - (cfg.sliding_window - 1), 0) // PAGE_TOKENS * PAGE_TOKENS
        col0 = np.array([rows[k].column for k in slot_row], np.int64) + sb
        slots = v["slots"]
        slots[:, 0] = -1
        slots[:S] = np.stack(
            [np.zeros(S, np.int64), nh * col0, q0, key0, last[sr] + 1, np.zeros(S, np.int64),
             np.zeros(S, np.int64), np.full(S, cfg.sliding_window)], 1,
        )  # fmt: skip
        pg = key0[:, None] // PAGE_TOKENS + np.arange(pages)
        ok = pg <= last[sr, None] // PAGE_TOKENS
        lat0 = np.full((s.win_slots, pages), -1, np.int64)
        lat0[:S] = np.where(
            ok, wrow[sr[:, None], np.where(ok, pg - wfirst[sr, None], 0)], -1
        )
        off = self._layer_rows[:, None, None]
        v["lat"][:] = np.where(lat0 >= 0, lat0[None] + off, -1)
        slot_pos = cp % PAGE_TOKENS
        rows0 = np.full((T, 8), -1, np.int64)
        rows0[cols, 0] = win[cols] + slot_pos
        rows0[cols, 3] = win[cols] + PAGE_TOKENS
        rows0[cols, 4] = slot_pos
        shift = np.zeros((T, 8), np.int64)
        shift[cols, 0] = shift[cols, 3] = 1
        np.add(rows0[None], shift[None] * off, out=v["rows"], casting="unsafe")
        if s.prefill:
            # Every layer's GLOBAL positional window page table, from its consumer's contract:
            # ds_gather_win_blk.c:18-19 -- "lat_pages (WP,) i32 [lat_pages[pos>>7] = first latent row,
            # -1 = zeros]" -- so entry pp is the first latent arena row of THIS layer's 129-row page
            # holding absolute positions [128*pp .. +127], and -1 is a page the row does not hold (the
            # gather reads zeros there, which is the cold state, not an error). Prefill only: the tile
            # stream is prefill. A page past the row's own block list reads as the block's first row 0
            # -- the fill's shared `padded(..., 0)` convention, which is why wrow is zero-padded.
            pg_lo = max(0, positions[0] - (cfg.sliding_window - 1)) // PAGE_TOKENS
            pg_hi = min(int(last[0]) // PAGE_TOKENS, self.pages - 1)
            if pg_hi >= pg_lo:
                pgs = np.arange(pg_lo, pg_hi + 1)
                blk = pgs - wfirst[0]
                ok = (blk >= 0) & (blk < wlen)
                for layer, layer_off in enumerate(self._layer_rows):
                    table = v[f"win_pos.{layer}"]
                    table[:] = -1
                    table[pgs[ok]] = wrow[0, blk[ok]] + layer_off
            else:
                for layer in range(len(self._layer_rows)):
                    v[f"win_pos.{layer}"][:] = -1
        # compressor: ratio-2 groups (completed at odd positions) and pending tokens, ratio-1 entries
        odd = cols[cp % 2 == 1]
        gr = col_row[odd]
        inside = pos[odd] - 1 >= pos0[gr]
        G2 = len(odd)
        entries2 = np.full(s.groups2, -1, np.int64)
        entries2[:G2] = pos[odd] // 2
        if geo.pending_owners:
            v["cs_g2"][:] = self._cs(1, np.where(entries2 >= 0, 2 * entries2, 0))
        # the columns whose pending state is stored: a prefill row's last column when its position is even (the
        # next chunk or step completes the group); every even column of a decode or verify row, since a rejected
        # draft can end the committed range at any of them, each in the slot of its position
        if s.prefill:
            stored = last_col[last % 2 == 0]
        else:
            stored = cols[cp % 2 == 0]
        for i, o in enumerate(geo.pending_owners):
            groups = v[f"cmp_groups.{o}"]
            # EVERY group is written, not just the G2 this step completes: `ds_cpool.c`'s index space is
            # [G] with G = groups2, so it reads all of them. The tail is the padded `[-1, 0, 0, 0]` -- the
            # same one a CP4 round writes for its padded groups -- so a padded group never carries the
            # previous step's column indices.
            groups[:] = 0
            groups[:G2, 0] = np.where(inside, odd - 1, -1)
            groups[:G2, 1] = odd
            groups[:G2, 2] = np.where(
                inside, 0, geo.pending_row(prev_id[gr], i, pos[odd] - 1)
            )
            groups[G2:, 0] = -1
            pend = v[f"cmp_rows.{o}"]
            pend[:] = -1
            pend[stored] = geo.pending_row(win_id[stored], i, pos[stored])
        if len(geo.pending_owners) < len(geo.owners):
            v["cs_g1"][:] = self._cs(1, np.where(live, pos, 0))
        for o in geo.owners:
            ratio, op, ooff = (
                cfg.compress_ratios[o],
                geo.owner_pages(o),
                geo.owner_offset(o),
            )
            store = v[f"cmp_store.{o}"]
            store[:] = -1
            g, j, er = (
                (np.arange(G2), entries2[:G2], gr) if ratio > 1 else (cols, cp, cr)
            )
            P = j // PAGE_TOKENS
            page = hist[er, P // op] + ooff + PAIR_ROWS * (P % op)
            e = j % PAGE_TOKENS
            store[g, 0] = page
            store[g, 1] = e  # fp4 store (ds_store_f4): lane 0 the latent page's first row, lane 1 the entry
        # indexer: the tiled chain's launches and the O(T) tables the device builds its group tables from. The
        # per-group tables themselves (slot records, group bases, visible rows, pins) are derived on the device
        # (ds_ix_gslot, ix_gvis, ds_ix_bmax, ix_cmask, ds_ix_merge), so nothing here is per group.
        counts = {"sparse": False, "cand": False}
        np.arange(INDEX_KEYS // PAGE_TOKENS)
        _tp, _lpg = self.ix_tp(s), self.ix_lpg(s)
        for ratio in (1, 2):
            v[f"ix_vis{ratio}"][:] = np.where(live, (pos + 1) // ratio, 0)
            vis = v[f"ix_vis{ratio}"]
            # each query block: its row, first column, position and visible keys (its last column's)
            nblk = s.T // s.qb
            # THE WHOLE TABLE, before this step's own blocks: `ds_ix_gslot` bakes `nblk` into the recipe
            # and reads every block, deriving each slot's `len` from its record's `seen`, so a block this
            # step does not cover must hold the padding record (`seen = 0`) rather than the previous
            # step's. The fill zeroes `blk` for the same reason (`ds41/mod.rs`).
            v[f"blk{ratio}"][:] = 0
            blk: list = [None] * nblk
            for k, r in enumerate(rows):
                seen_all = (r.pos0 + r.real) // ratio
                for b0 in range(0, r.real, s.qb):
                    q = r.pos0 + b0
                    seen = min((q + s.qb) // ratio, seen_all)
                    b = (r.column + b0) // s.qb
                    blk[b] = (k, r.column + b0, q, seen)
                    v[f"blk{ratio}"][b, 0] = q
                    v[f"blk{ratio}"][b, 1] = seen
            nb = -(-vis // 8)
            v[self._visb(ratio)][:] = np.minimum(-(-nb // 64) * 64, self.kmax // 8)
            # the candidate prefilter / sparse arm belong to the candidate source's ratio (prefill and decode)
            candidate_ratio = (
                cfg.candidate_source_layer < 0
                or ratio == cfg.compress_ratios[cfg.candidate_source_layer]
            )
            if candidate_ratio:
                counts["cand"] = bool(
                    cfg.candidate_source_layer >= 0
                    and int(vis.max()) > cfg.candidate_topk_blocks * 8
                )
            counts["dense", ratio] = self.dense(s) and bool(
                np.all(vis[live] <= DENSE_KEYS)
            )
            if counts["dense", ratio]:
                # a slot per query block over entries 0 .. klen - 1 (what its last column sees), and the
                # owners' latent pages of those entries
                kl = np.minimum(q0 + s.qb, last[sr] + 1) // ratio
                cslots = v[f"cslots{ratio}"]
                cslots[:] = 0
                cslots[:, 0] = -1
                z = np.zeros(S, np.int64)
                cslots[:S] = np.stack(
                    [z, nh * col0, q0, z, kl, col0, np.full(S, ratio), z], 1
                )
                pg = np.arange(DENSE_KEYS // PAGE_TOKENS)
                ok = pg[None, :] * PAGE_TOKENS < kl[:, None]
                for o in geo.owners:
                    if cfg.compress_ratios[o] != ratio:
                        continue
                    op, ooff = geo.owner_pages(o), geo.owner_offset(o)
                    lat = v[f"cmp_lat.{o}"]
                    lat[:] = -1
                    lat[:S] = np.where(
                        ok,
                        hist[sr[:, None], np.where(ok, pg // op, 0)]
                        + ooff
                        + PAIR_ROWS * (pg % op),
                        -1,
                    )
            # every live column sees more than kc entries: index sources after the candidate source score
            # only their columns' candidate entries (the candidate source's ratio only)
            if candidate_ratio:
                sparse = (
                    self.ixc_launches(s) > 0
                    and cfg.candidate_source_layer >= 0
                    and bool(np.all(vis[live] > self.kc))
                )
                counts["sparse"] = sparse
                if not sparse:
                    # THE PACKED-ENTRY COUNT THE PREFILTERED SELECTION SCANS, per column: 8 entries a kept
                    # block, clamped to the column's own blocks and capped at 8 * PREFILTER_BLOCKS. The
                    # sparse arm writes `kc` below; a dead column 0. A mixed-length batch at long context is
                    # the case this branch exists for: the long row turns `pfsel` on for the step while the
                    # short row is not sparse (sparse needs EVERY column past `kc`), so the selection reads
                    # this table for the short column too. It used to be the constant 8 * PREFILTER_BLOCKS
                    # for every column, and a column with fewer visible entries than INDEX_TOP then had its
                    # threshold fall to the -3e38 padding (`c01edf0`).
                    v["ix_visc"][:] = np.where(
                        live,
                        np.minimum(8 * ((vis + 7) // 8), 8 * PREFILTER_BLOCKS),
                        0,
                    )
                if sparse:
                    v["ix_visc"][:] = np.where(live, self.kc, 0)
                    chunks = self.kc // INDEX_KEYS
                    sb = self.sparse_batch(s)
                    batches, per = self.ixsc_batches(s), self.ixc_launches(s)
                    table = np.zeros((batches * per * s.ix_slots, 8), np.int64)
                    table[:, 0] = -1
                    for b in range(batches):
                        for rc in range(sb):
                            c = b * sb + rc
                            if c >= s.T or not live[c]:
                                continue
                            for chunk in range(chunks):
                                ri = rc * chunks + chunk
                                flat = (b * per + ri // s.ix_slots) * s.ix_slots + ri % s.ix_slots
                                table[flat] = [
                                    0, L.INDEX_HEADS * rc, self.kc - 1, INDEX_KEYS * chunk,
                                    self.kc, rc, 1, 0,
                                ]
                    counts["ixc"] = batches * (per + 1)
                    # the image's slot record is `IX_SLOT_STRIDE` (64) words wide and the fill writes
                    # lanes 0..7 of each; lanes 8.. are left untouched by BOTH fills, so they compare
                    # equal only because neither writes them. `[:] = table` was a shape error the oracle
                    # had carried since the record grew its stride (8 -> 64).
                    v["ixsc.rec"][:, : table.shape[1]] = table
            per = HISTORY_TOKENS // ratio // PAGE_TOKENS  # pages per HISTORY block
            pr = np.where(
                hist[:, :, None] >= 0, hist[:, :, None] + PAIR_ROWS * np.arange(per), -1
            )
            blocks = v[f"cmp_blocks{ratio}"]
            blocks[~live] = -1
            if R == 1:  # every column is the one row's (a broadcast, not a gather)
                blocks[cols] = pr.reshape(R, -1)[0, : self.pages]
            else:
                blocks[cols] = pr.reshape(R, -1)[cr, : self.pages]
            # the tiled chain: how many merge groups this step needs (each group's tables are the device's)
            chunks = 0
            for b in blk:
                if b is not None:
                    chunks = max(chunks, -(-b[3] // INDEX_KEYS))
            used = -(-chunks // IX_CHAIN_G)
            counts[ratio] = used
            counts["pf", ratio] = used
            # the fill's prefilter gate: the candidate-pruned selection pays only from PREFILTER_MIN_CHUNKS
            # visible key tiles (32768 keys) up, and below that the plain one-pass selection is cheaper
            # (`Counts::pfsel`, the step program's `_R_PFSEL`)
            counts["pfsel", ratio] = chunks >= PREFILTER_MIN_CHUNKS
        return counts

    def _engram_ids(
        self, rows: Sequence[Row], tokens: np.ndarray, T: int
    ) -> np.ndarray:
        """(T, Engram layers, J) i32 hashed rows of every column (padding: row 0)"""
        h = self._engram_hash()
        n = self.cfg.engram_max_ngram_size
        out = np.zeros((T, len(self.cfg.engram_layer_ids), J), np.int32)
        windows = np.zeros(
            (T, n), np.int64
        )  # each column's token and those before it, newest first
        blocked = np.zeros((T, n), bool)
        back = np.arange(n)
        for r in rows:
            c = slice(r.column, r.column + r.real)
            seq = np.concatenate(
                [np.asarray(r.before, np.int64), np.asarray(tokens[c], np.int64)]
            )
            at = len(r.before) + np.arange(r.real)[:, None] - back
            windows[c] = seq[np.maximum(at, 0)]
            blocked[c] = (r.pos0 + np.arange(r.real))[:, None] < back
        cols = np.concatenate([np.arange(r.column, r.column + r.real) for r in rows])
        out[cols] = h.hash(
            np.where(blocked[cols], h.pad_id, h.token_map[windows[cols]])
        )
        return out

    def _engram_older(self, rows: Sequence[Row], T: int, tokens=None) -> np.ndarray:
        """(T, Engram layers, J, 2) i32: per decode column and lane 8 (n - 2) + head, the XOR of the products of
        the n - 1 tokens before the column's (``Row.before``, then the row's earlier columns of the step:
        ``tokens``, needed when a row has more than one column), as (hi, lo); ``eg_hash`` adds the column's
        own."""
        h = self._engram_hash()
        n = self.cfg.engram_max_ngram_size
        older = np.full((T, n - 1), h.pad_id, np.int64)
        for r in rows:
            if r.real != 1 and tokens is None:
                raise ValueError(
                    "a step with several columns per row needs its tokens on the host"
                )
            seen = np.asarray(r.before, np.int64)
            for j in range(r.real):
                if j:
                    assert tokens is not None
                    seen = np.append(seen, tokens[r.column + j - 1])
                before = seen[::-1][: n - 1]  # newest first
                older[r.column + j, : len(before)] = h.token_map[before]
        xor = h.older(older)  # (T, layers, n - 1)
        heads = self.cfg.engram_n_heads
        return split64(np.repeat(xor, heads, axis=2))


class ReferenceModel(Reference, DeepSeekV41Gaudi):
    """A test model: the Python reference's methods on DeepSeekV41Gaudi."""


class EngramContext:
    """The ``n`` tokens before each position that Engram hashes, for every sequence of the runner.

    ``seen`` records the tokens of a sequence at their positions as they are committed, from its first token:
    tokens at a position it already holds replace those at that position and after. It also records the last ``n``
    tokens of each WINDOW block that they complete, by window block id. A sequence that the Engine starts from
    cached blocks (a prefix hit, at a block boundary) has no record of its own. ``before`` then takes its tokens
    from the record of the block before its first position, which is in its WINDOW table.

    A sequence's record can end one position past the next step's first position: a plain decode step records its
    sample at the position after its own (the input of the step that continues it on the device), and when the
    Engine instead starts the row's next step afresh, that step's first position is the sample's, with the sample
    as its host token. So a record keeps ``n + 1`` tokens, and ``before`` and ``seen`` go by position, not by the
    record's end.

    The Engine does not change a shared block, and the new owner of a free block writes it again before the
    block can be shared. Thus the record of a block that a plan names is the record of that block's tokens."""

    def __init__(self, n: int, window_blocks: int) -> None:
        if n < 1:
            raise ValueError("Engram hashes at least one token before a position")
        self.n = n
        self.last: dict[int, tuple[int, np.ndarray]] = {}
        """sequence id -> (end, its last ``n + 1`` recorded tokens, at positions ``end - len`` .. ``end - 1``)"""
        self._windows: dict[int, tuple[int, np.ndarray]] = {}
        """sequence id -> its WINDOW table of the latest plan: first logical block and the window block ids"""
        self._tails = np.full((window_blocks, n), -1, np.int64)
        """window block id -> the last ``n`` tokens of the block (-1: not recorded)"""

    def has(self, sequence: int) -> bool:
        """Whether ``sequence`` has a record (it is not released)."""
        return sequence in self.last

    def before(
        self, sequence: int, pos0: int, first: int, ids: np.ndarray
    ) -> np.ndarray:
        """The tokens at positions ``pos0 - n`` .. ``pos0 - 1`` that Engram hashes (those that exist), for a row
        whose WINDOW table starts at logical block ``first`` with window block ids ``ids``. They come from the
        sequence's record when it holds them, else from the record of the block before ``pos0``."""
        ids = np.asarray(ids, np.int64)
        self._windows[sequence] = (first, ids)
        if pos0 == 0:
            return _NONE
        start = pos0 - min(self.n, pos0)
        record = self.last.get(sequence)
        if record is not None:
            end, tokens = record
            if end - len(tokens) <= start and pos0 <= end:
                at = start - (end - len(tokens))
                return tokens[at : at + pos0 - start]
        return self._restore(sequence, pos0, first, ids)

    def _restore(
        self, sequence: int, pos0: int, first: int, ids: np.ndarray
    ) -> np.ndarray:
        block = pos0 // PAGE_TOKENS - 1 - first
        if pos0 % PAGE_TOKENS or not 0 <= block < len(ids):
            raise RuntimeError(
                f"sequence {sequence} starts at position {pos0}, which is not after a block in its WINDOW table"
            )
        tail = self._tails[ids[block]]
        if (tail < 0).any():
            raise RuntimeError(
                f"sequence {sequence} starts at position {pos0} after a block with no recorded tokens"
            )
        tail = tail[-min(self.n, pos0) :].copy()
        self.last[sequence] = (pos0, tail)
        logger.debug(
            f"sequence {sequence} starts from cached blocks at position {pos0} after tokens {tail.tolist()}"
        )
        return tail

    def seen(self, sequence: int, pos0: int, tokens) -> None:
        """Record ``tokens``, committed at positions ``pos0`` and after, in place of any tokens the record holds at
        ``pos0`` and after. Call after ``before`` for a row of this sequence whose WINDOW table covers those
        positions."""
        kept = _NONE  # the recorded tokens before pos0, when the record reaches pos0
        record = self.last.get(sequence)
        if record is not None and pos0 > 0:
            last_end, last = record
            if last_end - len(last) <= pos0 <= last_end:
                kept = last[: pos0 - (last_end - len(last))]
        full = np.concatenate([kept, np.asarray(tokens, np.int64)])
        start = pos0 - len(kept)  # the position of full[0]
        end = start + len(full)
        window = self._windows.get(sequence)
        if window is not None:
            first, ids = window
            for e in range(
                -(-(pos0 + 1) // PAGE_TOKENS) * PAGE_TOKENS, end + 1, PAGE_TOKENS
            ):
                block = e // PAGE_TOKENS - 1 - first
                if e - self.n >= start and 0 <= block < len(ids):
                    self._tails[ids[block]] = full[e - self.n - start : e - start]
        self.last[sequence] = (end, full[-(self.n + 1) :])

    def release(self, sequences) -> None:
        """Forget released sequences. The records of their blocks stay: cached blocks outlive their sequence."""
        for sequence in sequences:
            self.last.pop(int(sequence), None)
            self._windows.pop(int(sequence), None)
