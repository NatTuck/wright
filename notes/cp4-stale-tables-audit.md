# CP4 round: stale-table audit (host-only)

**The bug class.** `_cp4_buffers` (`models/gaudi/resin_models_gaudi/deepseek_v41/model.py:943`) allocates a
`cp4_*` buffer, `sl_ix`/`_op` binds it per slice, and nothing ever fills it. The round then reads whatever the
previous **ordinary** step left there — or uninitialised memory. Four defects came out of this class this
session:

| buffer | defect | fix |
|---|---|---|
| `cp4_blk{r}`, `cp4_ix_vis{r}`, `cp4_ix_visb{r}` | never written; `ixg`/`ds_ix_gslot` built every index tile's slot records from the previous ordinary step's tables | `e480a83` |
| `cp4_cmp_blocks{r}` | allocated, bound by `_cp4_ix_ops`, never written — **and** `cp4/out`'s listed gather bound the *step* `cmp_blocks` table instead of this one | `007f886` (40K needle 0/8 → 5/8) |
| `cp4_ix_q8`/`ix_qs`/`ix_w` (in `self.io`) | the fused `attention_graph` passes `source=False`, so they were never written; the index chain scored the pool with the previous step's queries | `f4f8764` |
| `ix_list` ordering | the fused graph gathered its listed rows *before* `_cp4_ix_ops` wrote them, so every compressed layer attended the previous layer's listing | `f4f8764` |

**Method.** `_cp4_buffers` is 127 allocations. For each name: (1) the allocation line, (2) every `h2d` in
`runner.py`, (3) every `_op`/node binding that names it as an *output*, (4) copy/memset destinations in
`cp4.py`/`native.py`, (5) `_cp4_const` (uploaded once at attach). The scan script is
`/tmp/cp4-build/audit_cp4_buffers.py` (host-only, reads the four source files and classifies by writer kind).

## Verdicts

### WRITTEN per round / per slice — correct

| buffer | writer |
|---|---|
| `cp4_tok`, `cp4_cs{0,1}`, `cp4_cs{0,1}_inv`, `cp4_meta` | `runner.py:_cp4_upload_step_tables` (a slice each) |
| `cp4_cs_g1`, `cp4_cs_g2`, `cp4_cmp_groups`, `cp4_cmp_rows` | same |
| `cp4_eg_emb` | `runner.py:_cp4_upload_engram` (a (slice, layer) each) |
| `cp4_blk{r}`, `cp4_ix_vis{r}`, `cp4_ix_visb{r}`, `cp4_cmp_blocks{r}` | `_cp4_upload_step_tables` (added by `e480a83`, `007f886`) |
| `win_slots`, `owner_col`, `stage_rows.{sl}`, `comp_store_r{1,2}.{sl}`, `win_mask`, `comp_mask_r{1,2}`, `comp_pos`, `rope_pos`, `comp_gpos_r2` | `_cp4_upload_tables` → `_cp4_table_address` |
| `cp4_ix{r}_rec`, `cp4_ix{r}_gb` | device: the `prog["ixg"]` launch (`ds_ix_gslot`), a slice each — **the only buffers whose writer is a graph node, and they are named through `sl_ix` string interpolation, so a literal-name grep does not find them** |
| `cp4_xq/xs/ids/wts`, `moe_x/xs/ids/wts/acc/send/recv`, `sh`, `sh_s`, `q_all`, `o1`, `m1`, `l1`, `o_out`, `rt`, `x{k}`, `p_attn{k}`, `p_ffn{k}`, `pre_mix{k}`, `col_c`, `head_x/p/c`, `tail_x/p/c`, `comp_stage`, `comp_send`, `idxk_send`, `comp_slots`, `win_lin`, `win_src`, `win_pad_tail`, `win_tail_send` | device (an `_op` output, a broadcast, a collective destination, or a `native.py` copy) |

### WRITTEN once at attach — correct, immutable

`cp4_loff0` (`[0, -1, 0...]`), `moe_meta`, `moe_identity`, `moe_one_w`, `moe_one_c`, `moe_one_s`,
`cp4_zero_b`, `cp4_zero`, `win_pages`, `p_zero` (`memset32`). All are genuinely round-invariant.

### **NEVER WRITTEN and never bound — dead allocations**

| buffer | size | note |
|---|---|---|
| `moe_tile_idx`, `moe_tile_wt` | `4 * caps.largest * max_tiles` each | listed in `cp4.ACTIVATIONS` (`cp4.py:1589-1590`) and allocated at `model.py:1161-1162`, but no recipe binds them and nothing writes them. The routed MoE's tiling is device-side inside `cp4_routed_graph`; these are leftovers of an earlier host-tiled design. |
| `moe_tile_e` | `64 * 4 * max_tiles` | same (`cp4.py:1591`, `model.py:1163`) |
| `cap_c`, `cap_emb_c` | small | capture buffers with **zero** references anywhere in the tree (not even a debug print) |

Harmless — they cost a few hundred KiB and cannot be read wrongly — but they are the only remaining names in
`ACTIVATIONS`/`_cp4_buffers` with no writer.

**Removed** in `tests: drop the CP4 round's dead allocations and gate the audit` (this commit):
`moe_tile_idx`, `moe_tile_wt`, `moe_tile_e`, `max_tiles` (`model.py`, the whole tile-table block), `cap_c`,
`cap_emb_c`, and the three `moe_tile_*` entries in `cp4.ACTIVATIONS`.

### The gate: `models/gaudi/tests/test_ds41_cp4_buffers_bound.py`

The audit is now a host test, so "allocated but never bound" fails a test instead of needing an audit. It
re-scans `_cp4_buffers` and requires a writer for every device buffer, with the two dynamic constructors
listed explicitly because a literal search cannot see through them:

- **`sl_ix(name, sl)` returns `b["cp4_" + name.replace(".", "_")] + per * sl`** — the whole `cp4_` index-table
  family (`ix_vis{r}`, `ix_visb{r}`, `blk{r}`, `cmp_blocks{r}`, `ix{r}_rec`, `ix{r}_gb`) is referenced through
  a string. **This is the caveat that matters: `cp4_ix1_rec`/`cp4_ix1_gb` have a device writer (`prog["ixg"]`)
  and a literal-name grep reports them as unwritten.** They are the two names this audit nearly filed as
  suspects.
- `sl(name, ...)` / `t(name)` band arithmetic for the `{k}`-loop allocations (`x{k}`, `p_attn{k}`, `p_ffn{k}`,
  `pre_mix{k}`).

Checked both ways: re-adding `b["cap_c"] = buf(...)` fails both the writer scan and the `REMOVED` assertion.

### Reverse direction: upload size vs declared size (the `sh_w2` truncation class)

Every round upload writes exactly one slice's worth at a slice-aligned offset, and each matches its
allocation and `sl_ix`'s `per`:

| buffer | allocated | uploaded (per slice) | `sl_ix` `per` |
|---|---|---|---|
| `cp4_ix_vis{r}`, `cp4_ix_visb{r}` | `4·R·nsl` | `4·R` | `4·C4.R` ✓ |
| `cp4_blk{r}` | `4·2·R·nsl` | `4·2·R` | `4·2·C4.R` ✓ |
| `cp4_cmp_blocks{r}` | `4·pages·R·nsl` | `4·pages·R` | `4·pages·C4.R` ✓ |
| `cp4_ix{r}_rec` | `4·64·ix_rec_stride(Shape(R,True))·ix_tiles_padded(r)·nsl` | (device) | same expression ✓ |
| `cp4_ix{r}_gb` | `4·64·ix_tiles_padded(r)·nsl` | (device) | same ✓ |
| `cp4_eg_emb` | `4·256·J·R·nsl·len(layers)` | `4·256·width·R` at `(sl·len+e)` | `_cp4_eg_table` uses the same stride ✓ |

No band lands past its allocation and no upload is short. The one place this class *did* bite was the
`sh_w2` arena gather (`165d0aa`), which is a weight upload rather than a round table.

## What this means for the remaining +15.6% at L2

The table-staleness class is now **closed**: every buffer the round binds is written before it is read, and
the four defects above are the complete set the audit finds. So the residual compressed-attention error is a
*numerics* difference, not a stale read — consistent with the 40K needle's current failure mode (five exact
retrievals, three six-digit near misses) rather than the earlier "never mentions the key".

The two candidate numerics, neither a table:
1. the round's index chain runs the ordinary rows arm at `T = R = 512` in `ix_col_chunks(512)` chunks sharing
   one `ix_slab`, where the ordinary runs one `T = 2048` step in 16 chunks of the same width — worth a
   single-card gate comparing `ix_list` for identical scores at both shapes;
2. the round's `shs` is one scale for the full 2304-wide shared expert where the ordinary has four per-576
   scales — measured harmless (`/tmp/cp4-build/sh_scale.py`: ratio 1.000000, cos 1.000000), so this one is
   already excluded.
