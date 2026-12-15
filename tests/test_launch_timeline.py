"""``scripts/launch_timeline.py`` over a synthetic launch log.

The log is what ``runtime.cpp`` maps under ``RESIN_LAUNCH_LOG``: a header (version 2: 48 bytes, with the
monotonic anchor ``origin_ns``; version 1: 40 bytes, without it), then one 16-byte record
``(ticks u64, recipe u32, pad u32)`` per launch, with a ``names.<pid>.tsv`` sidecar for the identities. These
gates check the tool reads that, ranks recipes, and finds a host gap — the thing the timeline exists for. The
gap gate is RED-provable: widen the hole and the reported gap must widen with it. And they check that the
collective log (``skew.<pid>.tsv``, CLOCK_MONOTONIC ns) merges through the anchor and refuses without one.
"""

from __future__ import annotations

import json

import pytest

from scripts.launch_timeline import HEADER, HEADER_V2, MAGIC, RECORD, main

ORIGIN_NS = 1_000_000_000


def write_log(
    directory,
    pid: int,
    rows: list[tuple[float, int, str]],
    *,
    capacity: int = 4096,
    version: int = 2,
    origin_ns: int = ORIGIN_NS,
) -> None:
    """``rows`` are ``(ns, recipe, name)``; the ticks are nanoseconds (ns_per_tick = 1) offset by a realistic
    non-zero TSC, because a zero tick count is what ends the log."""
    base = 1 << 40
    names = {}
    if version == 2:
        head = HEADER_V2.pack(MAGIC, 2, RECORD.size, 1.0, base, capacity, origin_ns)
    else:
        head = HEADER.pack(MAGIC, 1, RECORD.size, 1.0, base, capacity)
    blob = bytearray(head)
    for ns, ri, name in rows:
        names[ri] = name
        blob += RECORD.pack(base + int(ns), ri, 0)
    blob += b"\0" * (len(head) + capacity * RECORD.size - len(blob))
    (directory / f"launches.{pid}.bin").write_bytes(bytes(blob))
    (directory / f"names.{pid}.tsv").write_text(
        "# recipe\tname\n" + "".join(f"{ri}\t{name}\n" for ri, name in sorted(names.items()))
    )


def write_skew(directory, pid: int, rows: list[tuple[int, int, str]]) -> None:
    """``rows`` are ``(ordinal, monotonic_ns, kind)`` as ``skew_note`` writes them (module 4)."""
    (directory / f"skew.{pid}.tsv").write_text(
        "".join(f"{o}\t{ns}\t4\t{kind}\n" for o, ns, kind in rows)
    )


def run(directory, *extra: str) -> None:
    import sys

    argv = sys.argv
    sys.argv = ["launch_timeline.py", str(directory), *extra]
    try:
        main()
    finally:
        sys.argv = argv


def test_reads_ranks_and_finds_the_host_gap(tmp_path, capsys):
    rows = [
        (0.0, 0, "ffn_T2048"),
        (1_000_000.0, 1, "ixchain_T2048"),
        (2_000_000.0, 0, "ffn_T2048"),
        (2_000_500.0, 1, "ixchain_T2048"),
    ]
    write_log(tmp_path, 4242, rows)
    run(tmp_path, "--json", str(tmp_path / "out.json"))
    out = capsys.readouterr().out
    assert "pid 4242: 4 launches" in out
    assert "ffn_T2048" in out and "ixchain_T2048" in out
    # the two 1 ms holes are the only gaps at the default threshold (the 0.5 us step is below it)
    assert "host gaps >= 200 us: 2" in out
    report = json.loads((tmp_path / "out.json").read_text())
    assert report["launches"] == 4
    assert [(g["us"], g["after"], g["before"]) for g in report["gaps"]] == [
        (1000.0, "ffn_T2048", "ixchain_T2048"),
        (1000.0, "ixchain_T2048", "ffn_T2048"),
    ]


def test_the_gap_is_red_provable(tmp_path, capsys):
    """Widen the hole; the reported gap must widen. A tool that reported a constant would pass the first
    gate and fail this one."""
    narrow = [(0.0, 0, "a"), (1_000_000.0, 1, "b")]
    wide = [(0.0, 0, "a"), (5_000_000.0, 1, "b")]
    for rows, expect in ((narrow, 1000.0), (wide, 5000.0)):
        write_log(tmp_path, 7, rows)
        run(tmp_path, "--json", str(tmp_path / "o.json"))
        capsys.readouterr()
        report = json.loads((tmp_path / "o.json").read_text())
        assert report["gaps"][0]["us"] == pytest.approx(expect, rel=1e-6)


def test_picks_the_rank_with_most_launches(tmp_path, capsys):
    write_log(tmp_path, 1, [(0.0, 0, "a")])
    write_log(tmp_path, 2, [(0.0, 0, "a"), (1.0, 1, "b"), (2.0, 2, "c")])
    run(tmp_path)
    assert "pid 2: 3 launches" in capsys.readouterr().out


def test_a_truncated_or_foreign_file_is_refused(tmp_path):
    (tmp_path / "launches.9.bin").write_bytes(b"not a log at all")
    with pytest.raises(SystemExit, match="not a launch log"):
        run(tmp_path)


def test_an_unnamed_recipe_is_visible(tmp_path, capsys):
    """A record whose recipe has no sidecar entry must not silently become an empty name."""
    write_log(tmp_path, 5, [(0.0, 0, "ffn_T2048")])
    (tmp_path / "names.5.tsv").write_text("# recipe\tname\n")
    run(tmp_path)
    assert "recipe-0" in capsys.readouterr().out


def test_a_window_reports_host_elapsed_and_its_device_floor(tmp_path, capsys):
    """A window's measured time is host elapsed; its floor is the device bytes its launches declare. The tool
    must print both and must not present their quotient as a ratio — host time is not device time."""
    rows = [(0.0, 0, "glm_embed_T2048"), (5_000_000.0, 1, "ds41_ffn_paged_T2048"),
            (9_000_000.0, 2, "ds41_attn_out_wo_T2048")]
    write_log(tmp_path, 11, rows)
    run(tmp_path, "--spans", "family", "--between", "glm_embed", "ds41_attn_out_wo")
    out = capsys.readouterr().out
    assert "window 'glm_embed'..'ds41_attn_out_wo': 3 launches" in out
    assert "9.0 ms of HOST elapsed" in out
    # the ffn_paged launch declares the whole per-card expert set: 384*3*5120*2304*0.5/4 bytes
    assert "MB, a" in out and "device floor at the full envelope" in out
    assert "this is not a ratio" in out


def test_span_floors_declare_a_regime_and_a_derivation():
    """Every floor entry must say which resource binds it and where its number comes from; a family with no
    formula must say so instead of silently reporting zero."""
    from scripts.span_floors import FLOORS, derivation, family, floor

    for name, entry in FLOORS.items():
        assert entry.regime in ("tpc", "dma", "flops"), name
        assert entry.derivation, name
    declared = floor("ds41_ffn_paged_T2048")
    assert declared is not None, "the MoE floor must be declared"
    moved, regime, rate = declared
    assert regime == "dma" and rate > 0
    assert moved == pytest.approx(384 * 3 * 5120 * 2304 * 0.5 / 4)
    # the MoE floor does not depend on T above one row per expert
    t512 = floor("ds41_ffn_paged_T512")
    assert t512 is not None and t512[0] == moved
    assert floor("ds41_attn_win_T2048_S16_C384_Q128") is None
    assert "UNKNOWN" in derivation("ds41_attn_win_T2048")
    assert family("ds41_attn_out_tile_T512_Q128") == "ds41_attn_out_tile"


def test_span_grade_labels_a_launch_by_its_nodes():
    """The trace carries no recipe name, so a launch is named by the nodes inside its window. The markers
    must separate the families, and an unmatched window must stay unclassified rather than be guessed."""
    from scripts.span_grade import classify

    assert classify({"n10_rg_ds_attn_online_f32", "n10_rg_ds_attn_acc_f32"}) == "ds41_attn_out_tile"
    assert classify({"n16_rg_ds_ix_merge_f32"}) == "ds41_ix_chain"
    assert classify({"n10_rg_moe_asg_f32", "n19_rg_mx4_decs_f32"}) == "ds41_ffn_paged"
    assert classify({"n22_rg_ds_gather_list_blk_f4_f32"}) is None


def test_the_attention_tile_floor_is_dominated_by_its_gathered_key_slab():
    """Two blocks (128-key window + 512-key listed) means the traffic worth removing is no longer the f32
    accumulator: the gathered+dequantised bf16 ``ks_blk`` slab is written once and read by both GEMMs, so its
    three passes are the largest single term and the next lever is to stop materialising it. The 5-block
    geometry this replaced paid the (D, nh, Q) f32 state term once per block instead, which is what made the
    state look dominant at B = 128.

    The second assertion is the one that fails on the old geometry: at the same Q the blocked-at-natural-size
    stream must move strictly fewer bytes per launch, because the f32 state term is per block and the block
    count fell from 5 to 2.
    """
    from scripts.span_floors import ATTN_BLOCKS, _attn_out_tile_bytes_5block, floor

    assert ATTN_BLOCKS == 2, "the unified stream is one window block + one listed block"
    declared = floor("ds41_attn_out_tile_T512_Q128_B64_A27588")
    assert declared is not None, "the attention tile floor must be declared"
    moved, regime, rate = declared
    assert regime == "tpc"
    q = 128
    keys = 3 * 512 * (128 + 512) * q * 2  # ks_blk, written by the gather + read by both GEMMs
    state = ATTN_BLOCKS * (2 * 512 * 64 * q * 4 + 2 * 512 * 64 * q * 4)  # pv + acc_o, per block
    assert keys / moved > 0.4, "the gathered key slab must be the largest term"
    assert state / moved < 0.35, "the f32 accumulator must no longer dominate"
    old = _attn_out_tile_bytes_5block("ds41_attn_out_tile_T512_Q128_B64_A27588")
    assert moved < old, "blocking at each set's natural size must move fewer bytes than 5 blocks of 128"
    assert moved / old < 0.8, "and by a material margin"
    # and it is still not a small-tile case: one launch moves hundreds of MB
    assert moved > 4e8

    # THE ONE-SHOT 640-KEY BLOCK (graph name suffix `_O1`): one gather, one mixed dequant, one QK, one
    # online (a global max), one PV, fin -- no init and no per-block acc_o. Its floor is declared from the
    # `_O1` name: strictly fewer bytes than the 2-block at the same Q (it drops the init + both acc_o terms
    # and one pv, and pays only the window keys' staging round-trip), still dominated by the key slab, and
    # still hundreds of MB a launch.
    from scripts.span_floors import ATTN_ONE_KEYS, _attn_out_tile_bytes_oneblock

    assert ATTN_ONE_KEYS == 640
    one = floor("ds41_attn_out_tile_T512_Q128_B64_A27588_O1")
    assert one is not None, "the one-shot tile floor must be declared"
    one_moved, one_regime, _ = one
    assert one_regime == "tpc"
    assert one_moved == _attn_out_tile_bytes_oneblock(q)
    assert one_moved < moved, "the one-shot block must move fewer bytes than the 2-block at the same Q"
    keys_one = 3 * 512 * ATTN_ONE_KEYS * q * 2
    assert keys_one / one_moved > 0.5, "the gathered key slab must be the largest term of the one-shot"
    assert one_moved > 4e8


def test_a_version_one_log_still_reads(tmp_path, capsys):
    """A log written before the monotonic anchor existed (version 1, 40-byte header) must still read."""
    rows = [(0.0, 0, "a"), (1_000_000.0, 1, "b")]
    write_log(tmp_path, 3, rows, version=1)
    run(tmp_path)
    out = capsys.readouterr().out
    assert "pid 3: 2 launches" in out
    assert "host gaps >= 200 us: 1" in out


def test_the_skew_log_merges_through_the_monotonic_anchor(tmp_path, capsys):
    """The collective log's absolute CLOCK_MONOTONIC ns become this log's ns through ``origin_ns``: a gap
    between two launches can then name the collective that sat inside it, and the flush row is not a
    collective (its ordinal repeats the count so far)."""
    # launches at log ns 0, 5 ms, 10 ms; the anchor is ORIGIN_NS
    write_log(tmp_path, 9, [(0.0, 0, "ffn"), (5_000_000.0, 1, "ix"), (10_000_000.0, 0, "ffn")])
    # a collective 1 ms in, a flush at 4 ms, one more collective at 6 ms (all monotonic ns = ORIGIN_NS + log ns)
    write_skew(
        tmp_path,
        9,
        [
            (0, ORIGIN_NS + 1_000_000, "all_gather"),
            (1, ORIGIN_NS + 4_000_000, "flush"),
            (1, ORIGIN_NS + 6_000_000, "all_gather"),
        ],
    )
    run(tmp_path, "--skew-dir", str(tmp_path), "--json", str(tmp_path / "o.json"))
    out = capsys.readouterr().out
    assert "merged by origin_ns: 3 rows" in out
    assert "all_gather" in out and "flush" in out
    report = json.loads((tmp_path / "o.json").read_text())
    kinds = {row["kind"]: row["count"] for row in report["collectives"]}
    assert kinds == {"ccl:all_gather": 2, "ccl:flush": 1}
    # the 0 -> 1 ms gap is bounded by a collective, not by the next launch
    first = min(report["gaps"], key=lambda g: g["at_ms"])
    assert first["after"] == "ffn" and first["before"] == "ccl:all_gather"
    assert first["us"] == pytest.approx(1000.0)
    # the 1 ms collective -> 4 ms flush hole is 3 ms, and the flush -> launch hole is 1 ms
    assert any(g["after"] == "ccl:all_gather" and g["before"] == "ccl:flush" for g in report["gaps"])
    assert any(g["after"] == "ccl:flush" and g["before"] == "ix" for g in report["gaps"])


def test_the_skew_merge_refuses_a_log_with_no_anchor(tmp_path):
    """A version-1 log shares no clock with the CLOCK_MONOTONIC skew file; the merge must refuse by name
    rather than silently aligning two unrelated epochs."""
    write_log(tmp_path, 4, [(0.0, 0, "a")], version=1)
    write_skew(tmp_path, 4, [(0, ORIGIN_NS, "all_gather")])
    with pytest.raises(SystemExit, match="monotonic anchor"):
        run(tmp_path, "--skew-dir", str(tmp_path))


def test_a_full_log_says_so(tmp_path, capsys):
    """A log that reached its capacity has dropped records past it; the reader must warn rather than report a
    complete run."""
    write_log(tmp_path, 6, [(0.0, 0, "a"), (1_000_000.0, 0, "a")], capacity=2)
    run(tmp_path)
    assert "WARNING: the log is FULL" in capsys.readouterr().out
