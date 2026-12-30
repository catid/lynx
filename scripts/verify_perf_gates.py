#!/usr/bin/env python3
"""Fail-closed performance, I/O-invariant, tail-cliff, incumbent, and Spec-Anchor gate for Lynx.

Enforces AGENTS.md Section 3 (Spec Fidelity, Performance Non-Regression & Release Gates):
  1. --self-test:
       Runs 15 fail-closed negative & positive self-tests (works 100% in-memory even inside
       read-only sandboxes without /tmp write access!):
         - Clean 5-axis baseline + incumbent pass
         - Header-only / empty baseline CSVs or empty Axis 2 rejected (D4GK-P0-01)
         - Deleted baseline row or SKIPPED baseline row rejected (D4GK-P0-01)
         - Candidate-only new engine < 1.00x max(incumbents) rejected (D4GK-P0-02)
         - Cross-loss L99 < 0.70 * L10 cliff (e.g. 0.680x) rejected (D4GK-P0-03)
         - Synthetic -6% throughput regression rejected
         - Missing canonical contender rejected
         - 0%-tolerance 4k_cut / extents increase rejected
         - 0%-tolerance vtc_detect drop & clean-stripe false-positive rejected
         - Mutated k/n/shard_bytes, n_obs==0, or blank metrics rejected (D4GK-P1-01)
         - Axis 7 +25% latency increase (800 ns -> 1000 ns) rejected under strict <=5% (D4GK-P1-02)
         - Dead KernelTable slot & #if 0-only caller rejected (D4GK-P1-03)
         - Banned 0x11B / 0X11BU literal in src/*.h & all-zero lockfile SHA rejected (D4GK-P1-03)
         - > 5.0% --max-noise-pct ratchet violation rejected
  2. --check-source <repo_dir>:
       Mechanically enforces AGENTS.md Section 3 Lynx Repo Spec Anchor (4-winner core + additive r=6 Exact-MDS Clay):
         - 23/23 KernelTable, 9/9 ClayKernelTable & 12/12 ClayR6KernelTable slots live (>= 1 non-#if-0 production caller; 0 retired slots)
         - 7/7 Clay-r6 ISA dispatch tables + 84/84 per-ISA kernel definitions + _mm_sfence() on NT AVX-512 streaming TUs
         - 0 banned case-insensitive 0x11B[uUlL]* literals across all C/C++ headers & sources
         - All 5 orthogonal production profiles (101, 230, 300, 311, 312) + additive r=6 Exact-MDS profiles (105, 106) wired,
           retired IDs reserved in lynx.h, 0 archived 1001..1009 challengers in src/
         - bench/competitors.lock pins cheetah_rs_ec to valid non-placeholder 0x11D SHA
         - scripts/verify_github_math.py enforces <pre lang="math"> & single-unescape checks
         - AGENTS.md contains Repo Spec Anchor & all 5 Rules
  3. --baseline-dir <main_results_dir> --candidate-dir <cand_results_dir>:
       Independently validates full 8/8 canonical 4-winner contender & 6-competitor coverage across all 5 axes
       on BOTH baseline and candidate, enforces >= 1.00x max(incumbents) on any new candidate-only
       engine, enforces L99 >= 0.70 * L10 tail/loss cliff non-collapse, enforces strict <= 5.0%
       noise band on throughput & latency, and enforces 0% tolerance on 4k_cut, extents,
       parity_sectors_bP, zero-hot-alloc, KAT, and VTC integrity.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import zlib
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Canonical Summary CSV Schema & 29 Lynx Arena Contenders
# ---------------------------------------------------------------------------

SUMMARY_PREFIX_COLS: List[str] = [
    "schema_version",
    "run_id",
    "cell_id",
    "axis",
    "geometry",
    "k",
    "n",
    "s_requested_bytes",
    "s_effective_bytes",
    "codec_id",
    "adapter_variant",
    "profile_id",
    "layout_id",
    "isa_requested",
    "isa_actual",
    "threads",
    "cache_regime",
    "operation",
    "failure_class",
    "evidence_kind",
    "model_id",
    "status",
    "metric_name",
    "n_obs",
    "n_blocks",
    "mean",
    "min",
    "p50",
    "iqr",
    "p90",
    "p95",
    "p99",
    "max",
    "p50_ci95_lo",
    "p50_ci95_hi",
    "p99_ci95_lo",
    "p99_ci95_hi",
    "baseline_codec_id",
    "baseline_config_id",
]

SUMMARY_PAIRED_COLS: List[str] = [
    "paired_ratio_of_medians",
    "paired_median_of_block_ratios",
    "paired_speedup_ci95_lo",
    "paired_speedup_ci95_hi",
    "holm_adj_p_value",
]

SUMMARY_AXIS_TAIL_COLS: Dict[str, List[str]] = {
    "axis1_io_extents_summary.csv": [
        "phys_4k_cut_req_ratio_of_means",
        "phys_4k_cut_eff_ratio_of_means",
        "phys_4k_cut_worst_target",
        "phys_4k_cut_mean_of_ratios",
        "logical_cut_ratio_of_means",
        "max_helper_extents_p50",
        "max_helper_extents_max",
    ],
    "axis2_rebuild_walltime_summary.csv": [
        "cpu_goodput_target_gbs_p50",
        "net_10g_star_ms_p50",
        "net_25g_star_ms_p50",
        "net_100g_star_ms_p50",
        "nvme_gen4_25g_pipe_ms_p50",
        "nvme_gen5_100g_pipe_ms_p50",
        "ppr_full_25g_ms_p50",
        "kat_pass_count",
        "kat_total_count",
    ],
    "axis4_overwrite_summary.csv": [
        "parity_sectors_bP_mean",
        "parity_sectors_bP_max",
        "amp_total_parity_mean",
        "amp_touched_parity_mean",
        "delta_goodput_gbs_p50",
    ],
    "axis5_encode_memory_summary.csv": [
        "encode_goodput_gbs_p50",
        "encode_pct_of_scalar_rs",
        "verify_after_encode_overhead_pct",
        "hot_path_alloc_max",
        "hot_path_mmap_sbrk_max",
        "peak_live_bytes",
        "kat_pass_count",
        "kat_total_count",
    ],
    "axis7_integrity_summary.csv": [
        "detected_frac",
        "blind_spot_frac_of_read",
        "phys_overread_unchecked_bytes_mean",
        "within_radius_recovery_rate",
        "heal_speedup_vs_rs_p50",
        "max_rejected_mutated_bytes",
    ],
}

SUMMARY_AXIS_NUM: Dict[str, str] = {
    "axis1_io_extents_summary.csv": "1",
    "axis2_rebuild_walltime_summary.csv": "2",
    "axis4_overwrite_summary.csv": "4",
    "axis5_encode_memory_summary.csv": "5",
    "axis7_integrity_summary.csv": "7",
}

# Full 21-column run-ID-independent scenario identity key (includes axis, geometry, k, n, shard_bytes!).
SUMMARY_MATCH_KEY_COLS: Tuple[str, ...] = (
    "axis",
    "cell_id",
    "geometry",
    "k",
    "n",
    "s_requested_bytes",
    "s_effective_bytes",
    "codec_id",
    "adapter_variant",
    "profile_id",
    "layout_id",
    "isa_requested",
    "isa_actual",
    "threads",
    "cache_regime",
    "operation",
    "failure_class",
    "evidence_kind",
    "model_id",
    "metric_name",
    "baseline_config_id",
)

CANONICAL_PINNED_6_CONTENDERS: Tuple[Tuple[str, str], ...] = (
    # Clay (2) — Profile 101 (LYNX_PROFILE_CLAY_SHARED16)
    ("10+4", "lynx_clay101_shared16"),
    ("16+4", "lynx_clay101_shared16"),
    # Cyclic / Transposed-Parity MDS (1) — Profile 230 (LYNX_PROFILE_TRANSPOSE_FLAT_T16)
    ("64+16", "lynx_cyc230_flat_t16"),
    # LRC (3) — Profile 300 (LYNX_PROFILE_LRC_MR_SUMRANK)
    ("(12,2,2)", "lrc300_mr_sumrank"),
    ("(16,2,4)", "lrc300_mr_sumrank"),
    ("(32,4,4)", "lrc300_mr_sumrank"),
)

WAVE6_ACTIVE_MR_LRC_CONTENDERS: Tuple[Tuple[str, str], ...] = (
    # Active GF(2^8) Exact-MR LRC Profiles 311 & 312 (replacing retired non-MR LRC301)
    ("(12,2,2)", "lrc311_mr2_gf8"),
    ("(20,2,3)", "lrc311_mr2_gf8"),
    ("(21,3,3)", "lrc312_mr3_gf8"),
)

CANONICAL_9_CONTENDERS: Tuple[Tuple[str, str], ...] = (
    CANONICAL_PINNED_6_CONTENDERS + WAVE6_ACTIVE_MR_LRC_CONTENDERS
)

REQUIRED_EXTERNAL_COMPETITOR_CODECS: Tuple[str, ...] = (
    "ceph_clay",
    "clay_ref",
    "less_fast26",
    "isal_rs",
    "cheetah_rs_ec",
    "leopard2",
)

# Ratchet-only c68531e non-Lynx competitor upgrade definitions (NEVER applies to codec_id == "lynx"):
# - UPGRADED_ISAL_COMPETITOR_CODECS: one-way SCALAR_REF -> ISAL_AUTO upgrade (downgrade rejected).
# - UNIFIED_RS_COMPETITOR_CODECS / LEGACY_RS_UNSUPPORTED_STUBS: RS competitors merged from
#   rs_competitors_summary/ into unified summary/ when compiled in (superseding legacy NONE stubs).
# - ALLOWED_ADDITIVE_COMPETITOR_VARIANTS: 512-bit ISA-L Ceph LRC competitor reference on anchored geoms.
UPGRADED_ISAL_COMPETITOR_CODECS: FrozenSet[str] = frozenset({
    "ceph_clay",
    "clay_ref",
    "less_fast26",
})
UNIFIED_RS_COMPETITOR_CODECS: FrozenSet[str] = frozenset({
    "cheetah_rs_ec",
    "isal_rs",
    "leopard2",
})
LEGACY_RS_UNSUPPORTED_STUBS: FrozenSet[Tuple[str, str]] = frozenset({
    ("cheetah_rs_ec", "cheetah_auto"),
    ("isal_rs", "isal_cauchy_gf256"),
    ("leopard2", "leopard2_auto"),
})
# Exact 21-column legacy axis5 NONE/UNSUPPORTED stub keys ->
# (exact 20-column non-isa_actual mapped live replacement identity, allowed live SIMD isa_actual set).
# Strictly restricted to unified summary/ inventories (NEVER split inventories with rs_competitors_summary/).
_LIVE_RS_SIMD_ISAS: FrozenSet[str] = frozenset({
    "AVX512_GFNI",
    "AVX512",
    "AVX2_GFNI",
    "AVX2",
    "SSSE3",
    "NEON",
})
_NON_ISA_MATCH_KEY_COLS: Tuple[str, ...] = tuple(
    c for c in SUMMARY_MATCH_KEY_COLS if c != "isa_actual"
)
LEGACY_RS_UNSUPPORTED_STUB_REPLACEMENTS: Dict[
    Tuple[str, ...], Tuple[Tuple[str, ...], FrozenSet[str]]
] = {
    (
        "5", "16+4_s262144", "16+4", "16", "20", "262144", "262144",
        "cheetah_rs_ec", "cheetah_auto", "rs_alpha1", "linear", "AUTO", "NONE",
        "1", "warm_cache", "encode", "encode", "MEASURED", "", "encode_ns", "SELF",
    ): (
        (
            "5", "16+4_s1048576", "16+4", "16", "20", "1048576", "1048576",
            "cheetah_rs_ec", "cheetah_auto_Regime0DirectGF256", "rs_alpha1", "linear", "AUTO",
            "1", "cold_dram", "encode", "encode", "MEASURED", "", "encode_ns", "SELF",
        ),
        _LIVE_RS_SIMD_ISAS,
    ),
    (
        "5", "16+4_s262144", "16+4", "16", "20", "262144", "262144",
        "isal_rs", "isal_cauchy_gf256", "rs_alpha1", "linear", "AUTO", "NONE",
        "1", "warm_cache", "encode", "encode", "MEASURED", "", "encode_ns", "SELF",
    ): (
        (
            "5", "16+4_s262144", "16+4", "16", "20", "262144", "262144",
            "isal_rs", "isal_cauchy_gf256", "rs_alpha1", "linear", "AUTO",
            "1", "warm_cache", "encode", "encode", "MEASURED", "", "encode_ns", "SELF",
        ),
        frozenset({"ISAL_AUTO"}),
    ),
    (
        "5", "16+4_s262144", "16+4", "16", "20", "262144", "262144",
        "leopard2", "leopard2_auto", "rs_alpha1", "linear", "AUTO", "NONE",
        "1", "warm_cache", "encode", "encode", "MEASURED", "", "encode_ns", "SELF",
    ): (
        (
            "5", "16+4_s1048576", "16+4", "16", "20", "1048576", "1048576",
            "leopard2", "leopard2_auto_data_only", "rs_alpha1", "linear", "AUTO",
            "1", "cold_dram", "encode", "encode", "MEASURED", "", "encode_ns", "SELF",
        ),
        _LIVE_RS_SIMD_ISAS,
    ),
}
ALLOWED_ADDITIVE_COMPETITOR_VARIANTS: FrozenSet[Tuple[str, str]] = frozenset({
    ("ceph_lrc", "ceph_lrc_d_h_plus_1_0x11d"),
})
# Exact Ceph LRC measured benchmark suite geometry & payload set matching bench/common/lynx_bench_ceph_lrc.hpp.
ALLOWED_CEPH_LRC_GEOMS: FrozenSet[Tuple[str, str, str]] = frozenset({
    ("(12,2,2)", "12", "16"),
    ("(16,2,4)", "16", "22"),
    ("(32,4,4)", "32", "40"),
})
ALLOWED_CEPH_LRC_S_BYTES: FrozenSet[int] = frozenset({
    65536,
    262144,
    1048576,
    4194304,
})
# All 18 non-(evidence_kind, model_id, metric_name) key columns that MUST match identically between
# an Axis-2 DERIVED companion row and its MEASURED total_cpu_ns companion.
_DERIVED_COMPANION_EXACT_COLS: Tuple[str, ...] = tuple(
    c for c in SUMMARY_MATCH_KEY_COLS
    if c not in ("evidence_kind", "model_id", "metric_name")
)
# Non-degenerate 512-bit ISAL_AUTO throughput sanity floors for additive ceph_lrc reference rows.
CEPH_LRC_ISAL_MIN_AXIS2_GBS: float = 3.0
CEPH_LRC_ISAL_MIN_AXIS5_GBS: float = 5.0
CEPH_LRC_ISAL_MIN_PEER_RATIO: float = 0.35

_KEY_IDX_CODEC_ID: int = SUMMARY_MATCH_KEY_COLS.index("codec_id")
_KEY_IDX_ADAPTER_VAR: int = SUMMARY_MATCH_KEY_COLS.index("adapter_variant")
_KEY_IDX_ISA_ACTUAL: int = SUMMARY_MATCH_KEY_COLS.index("isa_actual")

ARCHIVED_ARENA_VARIANTS: Set[str] = {
    "lynx_clay100_minimax",
    "lynx_clay100_sector_aware",
    "lynx_cyc201_dft_g3",
    "lynx_cyc202_dft_g4",
    "lynx_cyc211_f2_255",
    "lynx_cyc212_f2_257",
    "lynx_cyc213_f2_4369",
    "lrc301_cauchy_opt_dist",
    "lrc305_h3_certified",
    "lrc308_h4_orbit_1b",
    "lrc309_h4_shift4_a4",
    "lrc1001_as_pack4_lw",
    "lrc1002_as_pack4_rf",
    "lrc1003_frob16_ondemand",
    "lrc1004_frob16_orbit_5b",
    "lrc1004_frob16_orbit_8b",
    "lrc1005_d32_transpose",
    "lrc1006_a32_transpose",
    "lrc1007_d64_transpose",
    "lrc1008_a64_transpose",
    "lrc1009_scalar_64_8_8",
}

LYNX_NON_CONTENDER_VARIANTS: Set[str] = {
    "lynx_c11_xor_diff",
    "lynx_io_planner_model",
}

ACTIVE_4_PROFILES: Dict[int, str] = {
    101: "LYNX_PROFILE_CLAY_SHARED16",
    230: "LYNX_PROFILE_TRANSPOSE_FLAT_T16",
    300: "LYNX_PROFILE_LRC_MR_SUMRANK",
    311: "LYNX_PROFILE_LRC_MR2_GF8",
    312: "LYNX_PROFILE_LRC_MR3_GF8",
}

RETIRED_WIRE_PROFILES: Tuple[int, ...] = (
    100, 102, 103, 104, 200, 201, 202, 203, 204, 205, 210, 211, 212, 213,
    220, 221, 222, 223, 224, 225, 231, 232, 301, 302, 303, 304, 305, 306, 307,
    308, 309, 310, 400, 401,
)

ACTIVE_2_LRC_VARIANTS: Dict[int, str] = {
    300: "LRC_VAR_P300_SUMRANK",
    311: "LRC_VAR_P311_MR2_GF8",
    312: "LRC_VAR_P312_MR3_GF8",
}

RETIRED_ARENA_9_CHALLENGERS: Dict[int, str] = {
    301: "LRC_VAR_P301_CAUCHY",
    1001: "LRC_VAR_ARENA_AS_PACK4_LW",
    1002: "LRC_VAR_ARENA_AS_PACK4_RF",
    1003: "LRC_VAR_ARENA_FROB16_ONDEMAND",
    1004: "LRC_VAR_ARENA_FROB16_ORBIT_SORTED",
    1005: "LRC_VAR_ARENA_D32_TRANSPOSE",
    1006: "LRC_VAR_ARENA_A32_TRANSPOSE",
    1007: "LRC_VAR_ARENA_D64_TRANSPOSE",
    1008: "LRC_VAR_ARENA_A64_TRANSPOSE",
    1009: "LRC_VAR_ARENA_SCALAR_64_8_8",
}

RETIRED_KERNEL_TABLE_SLOTS: Set[str] = {
    "gf16_lincomb",
    "gf32_split_matvec",
    "dft15_pfa",
    "moore64_ag_sub",
    "frob16_conj136_prep",
}

EXPECTED_PRUNED_KT_SLOTS: int = 23
EXPECTED_PRUNED_CLAY_KT_SLOTS: int = 9

# Additive r = 6 Exact-MDS Clay Profiles (105 = SHARED16_R6, 106 = FLAT64_R6).
ACTIVE_CLAY_R6_PROFILES: Dict[int, str] = {
    105: "LYNX_PROFILE_SHARED16_R6",
    106: "LYNX_PROFILE_FLAT64_R6",
}
EXPECTED_CLAY_R6_KT_SLOTS: int = 12
EXPECTED_CLAY_R6_ISAS: Tuple[str, ...] = (
    "scalar",
    "ssse3",
    "avx2",
    "avx2_gfni",
    "avx512",
    "avx512_gfni",
    "neon",
)
EXPECTED_CLAY_R6_DISPATCH_ISA_ENUMS: Tuple[str, ...] = (
    "LYNX_ISA_SCALAR",
    "LYNX_ISA_SSSE3",
    "LYNX_ISA_AVX2",
    "LYNX_ISA_AVX2_GFNI",
    "LYNX_ISA_AVX512",
    "LYNX_ISA_AVX512_GFNI",
    "LYNX_ISA_NEON",
)
EXPECTED_CLAY_R6_API_HOOKS: Tuple[str, ...] = (
    "is_clay_r6_profile",
    "clay_r6_engine_init",
    "clay_r6_engine_encode_mt",
    "clay_r6_engine_plan_repair",
    "clay_r6_engine_prepare_io_plan",
    "clay_r6_engine_repair_from_coalesced_mt",
    "clay_r6_engine_decode_mt",
    "clay_r6_engine_verify_stripe_mt",
    "clay_r6_engine_locate_and_correct_bdd",
)
# 5-axis summary schema invariants matching src/wire/lynx_wire.cpp (105 & 106):
# profile_id -> (adapter_variant_prefix, min_k, max_k, min_shard_bytes, shard_multiple)
CLAY_R6_PROFILE_META: Dict[str, Tuple[str, int, int, int, int]] = {
    "105": ("lynx_shared16_r6", 6, 18, 2048, 2048),
    "106": ("lynx_flat64_r6", 6, 24, 4096, 512),
}

# Additive 10+6 Shootout CSV Schema & Exact Zero-Tolerance NVMe 4 KiB I/O Ceilings
SHOOTOUT_10PLUS6_COLS: List[str] = [
    "cache_mode",
    "shard_bytes",
    "op",
    "contender",
    "chunk_bytes",
    "helpers_read",
    "nvme_4k_sectors_read",
    "bytes_read",
    "p50_us",
    "cpu_goodput_gbs",
    "repair_25g_eff_mbs",
    "repair_100g_eff_mbs",
]
SHOOTOUT_10PLUS6_CACHE_MODES: Tuple[str, ...] = ("warm", "cold")
SHOOTOUT_10PLUS6_SIZES: Tuple[int, ...] = (32768, 65536, 262144, 1048576)
SHOOTOUT_10PLUS6_ARCHIVED_CONTENDERS: FrozenSet[str] = frozenset({
    "lynx_lrc301_10_2_4",
})
SHOOTOUT_10PLUS6_INCUMBENT_OPS: Dict[str, Tuple[str, ...]] = {
    "lynx_lrc300_10_2_4": ("encode", "repair_1loss_data", "decode_5loss", "decode_6loss_split"),
    "lynx_lrc312_10_3_3": ("encode", "repair_1loss_data", "decode_5loss", "decode_6loss_split"),
    "cheetah_direct_rs_(10+6)": ("encode", "repair_1loss_data", "decode_5loss", "decode_6loss_split"),
    "cheetah_auto_rs_(10+6)": ("encode", "repair_1loss_data", "decode_5loss", "decode_6loss_split"),
    "isal_rs_unchunked_(10+6)": ("encode", "repair_1loss_data", "decode_5loss", "decode_6loss_split"),
    "isal_rs_best_chunked_(10+6)": ("encode", "repair_1loss_data", "decode_5loss", "decode_6loss_split"),
}
SHOOTOUT_10PLUS6_CLAY_R6_CONTENDERS: Tuple[str, ...] = (
    "lynx_shared16_r6_10_6",
    "lynx_flat64_r6_10_6",
)
SHOOTOUT_10PLUS6_CLAY_R6_OPS: Tuple[str, ...] = (
    "encode",
    "repair_1loss_data",
    "repair_1loss_par",
    "repair_2loss",
    "decode_5loss",
    "decode_6loss_split",
    "decode_6loss_cyclic",
)
# Complete 48 x 2 x 4 = 384-row candidate shootout matrix emitted by bench_shootout_10plus6.
SHOOTOUT_10PLUS6_FULL_CANDIDATE_OPS: Dict[str, Tuple[str, ...]] = {
    "lynx_lrc300_10_2_4": (
        "encode", "repair_1loss_data", "repair_2loss",
        "decode_5loss", "decode_6loss_split", "decode_6loss_cyclic",
    ),
    "lynx_lrc312_10_3_3": (
        "encode", "repair_1loss_data", "repair_2loss",
        "decode_5loss", "decode_6loss_split", "decode_6loss_cyclic",
    ),
    "lynx_shared16_r6_10_6": SHOOTOUT_10PLUS6_CLAY_R6_OPS,
    "lynx_flat64_r6_10_6": SHOOTOUT_10PLUS6_CLAY_R6_OPS,
    "cheetah_direct_rs_(10+6)": (
        "encode", "repair_1loss_data", "repair_2loss",
        "decode_5loss", "decode_6loss_split",
    ),
    "cheetah_auto_rs_(10+6)": (
        "encode", "repair_1loss_data", "repair_2loss",
        "decode_5loss", "decode_6loss_split",
    ),
    "isal_rs_unchunked_(10+6)": (
        "encode", "repair_1loss_data", "repair_2loss",
        "decode_5loss", "decode_6loss_split", "decode_6loss_cyclic",
    ),
    "isal_rs_best_chunked_(10+6)": (
        "encode", "repair_1loss_data", "repair_2loss",
        "decode_5loss", "decode_6loss_split", "decode_6loss_cyclic",
    ),
}
EXPECTED_SHOOTOUT_10PLUS6_FULL_ROWS: int = (
    len(SHOOTOUT_10PLUS6_CACHE_MODES)
    * len(SHOOTOUT_10PLUS6_SIZES)
    * sum(len(v) for v in SHOOTOUT_10PLUS6_FULL_CANDIDATE_OPS.values())
)
SHOOTOUT_10PLUS6_CLAY_R6_MAX_SECTORS: Dict[Tuple[str, str, int], int] = {
    # Profile 105 (SHARED16_R6): symmetric 3.50 S all-node 1-loss & 6.33 S 2-loss
    ("lynx_shared16_r6_10_6", "repair_1loss_data", 32768): 36,
    ("lynx_shared16_r6_10_6", "repair_1loss_data", 65536): 56,
    ("lynx_shared16_r6_10_6", "repair_1loss_data", 262144): 224,
    ("lynx_shared16_r6_10_6", "repair_1loss_data", 1048576): 896,
    ("lynx_shared16_r6_10_6", "repair_1loss_par", 32768): 36,
    ("lynx_shared16_r6_10_6", "repair_1loss_par", 65536): 56,
    ("lynx_shared16_r6_10_6", "repair_1loss_par", 262144): 224,
    ("lynx_shared16_r6_10_6", "repair_1loss_par", 1048576): 896,
    ("lynx_shared16_r6_10_6", "repair_2loss", 32768): 48,
    ("lynx_shared16_r6_10_6", "repair_2loss", 65536): 96,
    ("lynx_shared16_r6_10_6", "repair_2loss", 262144): 384,
    ("lynx_shared16_r6_10_6", "repair_2loss", 1048576): 1536,
    # Profile 106 (FLAT64_R6): data-centric 1-loss & partial-plane 2-loss
    ("lynx_flat64_r6_10_6", "repair_1loss_data", 32768): 35,
    ("lynx_flat64_r6_10_6", "repair_1loss_data", 65536): 59,
    ("lynx_flat64_r6_10_6", "repair_1loss_data", 262144): 219,
    ("lynx_flat64_r6_10_6", "repair_1loss_data", 1048576): 859,
    ("lynx_flat64_r6_10_6", "repair_2loss", 32768): 52,
    ("lynx_flat64_r6_10_6", "repair_2loss", 65536): 104,
    ("lynx_flat64_r6_10_6", "repair_2loss", 262144): 392,
    ("lynx_flat64_r6_10_6", "repair_2loss", 1048576): 1544,
}

STALE_PRE_0X11D_CHEETAH_COMMITS: Set[str] = {
    "6ec66729c2a00769744c80d5d1c86445b14bcdff",  # v1.1.0 (0x11B)
    "99383d013ca974aad82ab524697254e96ca796ac",  # v2.1.0 (0x11B)
    "38dd215db6a0a65b87636ad704d07cb369f0b11f",  # v2.1_pre_nw (0x11B)
    "35c87971b6b647d8c298f61d0a0c4e0e9f760a8a",  # Wave-3 pre-0x11D
}

CODE_EXTENSIONS: Tuple[str, ...] = (
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inc", ".ipp",
)

BANNED_0X11B_RE = re.compile(r"\b0[xX]0*11[bB](?:[uUlL]+)?\b")
LOSS_TIER_RE = re.compile(
    r"(?:^|(?<=[\s_\-|/:.,(]))(?:l|loss_?|erasure_?)(0*[1-9][0-9]?|100)(?:pct|%)?(?=$|[\s_\-|/:.,)])",
    flags=re.I,
)

MAX_ALLOWED_NOISE_PCT: float = 5.0
LOSS_CLIFF_MIN_RATIO: float = 0.70
FLOAT_EPS: float = 1e-6
SYNTHETIC_SELFTEST_RUN_ID: str = "lynx_selftest_synthetic_v1"

PINNED_MAIN_SCENARIOS_B85: str = (
    'c-rmVYj5L7qTccEGOrR05r`Mv@@{Z;Hd$n{vzR%15Wp}5kK5htY<Ih1yJvTBknbK|M2WiCrfiBLsUQB2W$CGs$ST'
    '&2#oK>=_xpGM{o>-g`-jE#-RG}2kGGF^>HCLopFdyS|M6Y$UHR@ZxcKhsU$+n8;`VNF^RLI7FOREe|LywW_cUr29'
    '4+o|e*1R&>D}U=SD!vT-hRH>6De8T{eE-*&->fQeWByU&6n%DcQ=dAH=pnB|JV~_y14!Fc=I9s{$^;ljz9meG}7P'
    'y`s?5S_P3vZ`S&0Hl$&AdMd@FX{*BYWY3}})FbY!s>*66CCA0B#l7>{gNjyt7oM;k-$)=Tz=9}M2!g&&pHX}{O<G'
    '6@5Nu79Wc`I+Vywa&Gue4UnTN#z*mEPv^l0C~yc9xgyE-%?$Ub1I-Np*Q~`gwbKYp-11%2_XOWtGcY8|&q*yw&n1'
    'NiYj$o6B2!<?>d}dU-3WT;AGPFK^|Q%L_-}C)H&wKQEV4d|EA|__+N2<%iX87oS(Z8*P4bvbC7W#$qOWBA1JqY%O'
    'L|T}<?SSovbKm6&LA^(WuQ)lbRy;iMY7G~!v5j7Fo1vs}&P$L(KOu4wsbwWdp>T-Dk4QRTb&ry{6YZ7XHIQXDHKr'
    'Lqy1dA`i-W!4mVvP^rC=5kevr50_+DF0Ueon<o;WmcTMD-x5%uEb4NakGz6zJ&a1SwOakB=cw4%Y6B@)wW(|Xql6'
    '%Y*^-9CDT?}QZ19?Fe<)3nvIsfRQb^)+5GWvQUt8a#Uz@H^Oc{*lOkv~%m42zKZ(-C7C~_|s=OJkRxWL7mm#xoUg'
    'YQX&DW2M>rYo%=W_k==H~J0<09>GZmzS>shxHp@6)%p4_BX3KYjP<=I-m&{ktfC`|z-MfA#PfWk3Dtk1zk){K>`p'
    'Z=XIb-rZ!~NA`0o|MnsM*{@f(_lwUDzf~4|_3iO)>*L~=n-6KXHTu)-{mu2`|M+v1=f<8G;o_%%`=5(dglsXtU46'
    'Rxa((k|ah)u#$EEw}_RG!H{o+%;<UC#1SKqEb{;~M*zW8pL!g6&sJ}=%~Jzg#DzI^(l%z*KS`@3&n(?0O}_FdXl-'
    'mHJ;{yH3u!o}6Y;_KD*Ka$0#f3DnU?cTp%x$)xt{oQYA)w}!h?&kB=mv^g>WEFD%+wJ3G{M%C@vvtUL@h*-QkM~z'
    '!9=_f^+^qb`;%cuyUA&tld;HnrYOg<EJY1(ae7{ITXNy_k$D`5W^L;iBNaO#b^ujWa@4h}R-rYVtmI33%$9QplbN'
    '_hz{`Tfw>CP4(lVy6s-%4|ynGYXt-#;dct7KW=7T008_}ATi`lIjPue@|KhuM1Ee!2a8^{;LFAuUMhH?ID9b$_!N'
    'mbS<rQ}bOoS^0llN2&ep{o~?8ykSO#nN-bmUEW8FXguC9qr#kSm~mz%@nl|g<I&>%r>n=s<9Y?s;oaA?6o0u%>q='
    'UUJ}n!VqDdKr#lNWd7Z?AEE^Ra}{uRy8Xj=T6760b>zoM}%Uh@_)%-@H_`|Q`!HOd;vQSln)ujBl6mcM4dvt9mED'
    '{VloK7IXom3^VyIO*27zQ0?I|H`pn-Y9J}4z(MNnpM2`kiN;PTUy4lHTdE0|Ne98{O}+DCtChXTaLf}rFcIMqt%<'
    'z{`KE}`00mVvNyl}`eR)DM(r>E<<}p6S}Yg&*Ps9T<HqmhZx+A&_~(ru4~v%cE*-hQyTAIJwN!VD4>xz8ZyxjgfN'
    'x(OzJ2|AcmJ4InzST;PHR}&D&}8H{*h+??T0UUSlVcPOgF%Xn}^56`@8!OX<psm{NJ<+lwn^#zf0TuaPj-&b!k03'
    '-rs(`S)_Xfx9_v1{r2u%79$TUq7~a`@%dZ2Q;~iwb`jDyA8*q3G>@0}AYZe(y!p-LHoU!Czt3JaKP}Rtk~Xb*$=V'
    '8exJq|o_6DRY{Vq@P(tWu7^5N6X_UDZTd^6<J&DHzOwOj_I&40Rcv$nG`T@>fwyEOjd=Kkv8+kLwCRHSt2E^~XC_'
    'p40bQz2H_SLWwxhb%9)dG0*ieoA-pifmn`Ec@!8e*EPx|B>!j1>gPeAAk7u@4pmpfBw^tKjp#MrplYCG|RH;@-3|'
    'bkBcO0n7{m<W#rA5ByF2Mq`8;Zk<uJ5(pF;WuGet!B^v>3l%m4QH+!~=S$xb}s^at4tRQ`R$kS2mA?B^`!{WEUWe'
    'F*o;<Uj2_Q&H*7VGiuG3$}Pek*>dD1zDhY%PBM@uxq3cX^rC@@y}86tqDI000000000000000000000000000000'
    '0000000000000000000000000000000000000000000006kG-uqhLRW{Zjk_Beaat4FCWD000000000000000000'
    '000000000000000000000000000000000002kB|@Xb00000FfbAT00000003x@%iv-Z000000000000000000000'
    '000000000000000000000000000000000000000000000M3nY2YCVj000000H8%KgNyp}m(LNufV@8a{4)Rm0000'
    '00000000000000000000000000000000000000000000000000001+A`1^@s6fPs+!00000002OHTm~0$6l9v@nr'
    '2FpT$5lt%9RAmIMtYC<V^GOEBUw9UrZHeU(Yn&`Gu|TPBy<X4n`^E={Du`={RK)OoLf455hD!4Ucvd?<m>Pct?{R'
    'O?Ncg(R^FcXh-3Wq8-IMN=l7OO-fBm%}ULeibuJ^T+xo=TuH8RuF1abS=Fr6e63^@Bw?wj)Ofk^lj)9TK{8)!T{>'
    '0@D~fg$Z)=1>;~Yb0P{J9Va3s46j4@~?Ct`YL%+8GYnUU?1_f8?TqKJs-*{ND0A|j%v4&V|I5fMFgS{D%!5z$j8d'
    'lS()Yf3~!MD&DaL^M#%iHL}(Pug?q6(S-c>as#2A|mRQA|e{7Vj?0U>Xi~Y1C5Dj5Sq{#Xi7wb(2UMNb0QjomJdl'
    'JqN+k7+EGMAwG|W5juPsO#zeHE$rG9qwW1jjQHM1rBI>k~5p_l(QKO28h&rse)Hp~c6-|kVI;=Sn5z)&UkBEpmtd'
    'NL^sD>gUq7Ex2A|j$bX_OMCL@9Afk}^)21k+#^%!4ouPQ#-e#XCxNG~Ur<N7EhEcqDkO$CuT4kizaAe0T2<xpN1y'
    'jhnSpFSxH>*t&Z)RrRFc-BSpkJ^KB^JYtOz+2}yR1BnhKK9J-I#s@N~FnxmA6U?6=t0P+qYba__@j#UfRO5ka(xR'
    'pV)vQH%P`QV=p4$WNJc{I0kGAOkt=v0*>*CJcin7bMH*51YMa|yIWw@8xAMsMomM^;*pW;%Rb3P^WoDbdiaO!cp$'
    '`=JD&$>}VgbfijMBEU`fs7ks@&wZw%xW;N!JgT+*Ui73c1F(ZpP9yU)0lcSgKD<c%y1VpCo|q=*UjX2SRQrWuZN|'
    '35OKdAhwD+3r+R?iP#^Tv#|MwJ`5*$fobS~Qr+aW$)b8Ic&z-c~@x@&tT+QqX$R>3eT$D!-vm=4?^>rorLATALi{'
    '<gcjiY`0j?%5aG~M&FWyCs%hWmJUx9*|ZX>I0jJ9v7CMgRZ+KnKqA1b|}`0RR9100000003u93;+NC000000Dw-C'
    '00000Xp}Jk004l-dCfDB0RR910B>QIvwD0{TMscJA|fIpA|fIpA|fIpA|fK97BqT-V?2$!&Aa40bydPk=gOQazt0'
    'U%mIplf1#kyEcQ|R|N>pcpzx_<|x%0<~p49$5N&9>DLha20F#7-iW{Y4J?A$PmcAl6UA|h&3m%&9jlbP+2XCt4<@'
    '>tF0EN8jTo-E@`w(bwKjvH<LQW2xgImkB08g=K0>#u#%(9y;a0001Rwg3PC00000000000E5Q0MF0Q*00000008c'
    'g1^@s6oCBVH0{{R39RCT6uF?Pi004kvQ$8_uvcxeU000000000$7ijaTrfpuy`_!3JFRkOT^3zjs0l51#+=T<KvT'
    'Xirc)i8j&t^%S#eyAn_mAx1*zW=W``Z9uegx)y&JClc^F)gTbcV~|qMQNCuF1^ivBOa?PuV_15HFdOk(Tj_xa&g-'
    '>$sI4n?Kv;Cl#6+6V4i9UW2;xi*aqXGx+uBaR2}S@D>sP=n0OF0RR91000000N|XN0RR91000000HBl10RR91G>R'
    'vu00000$A3Ow3;+NC05~$mQ=`hK6E*dWA^-pY000000NzfWC!2QdZmMs&8sVim{bS{)C*yj;CEyO!a3>D9(z5w8;'
    '+>K5_A^>0&SSwIcK49%<Jj}E2M53&HvpI+ftjCk!_3inqD2Ba!)0($*38k8{q?pC+m17-ysl%$l~|MfFZ)~`aVY1'
    'kCb=Kw&UhK8<f;4hJT>n%snG22RKHt|zmBu-x62sYxx4$D@zyWy#t)xOL7iN{@Gx&bY>X9$O@cvlZbtzo7&OK?`h'
    'ERifBOaP6=1&}0AQXC0PODrfcZwi@k9V{ybN$G3;-O%0szOJ0KhRL!0{jea2&^R2f)0pIUm42wS7PsW5fOejN4(K'
    '1h8*le2?eYe;0BX0|WL20DD13|F8!F*b@Wn1p_b}0GJB^V2%thUkL!`cgB9X|6PtJ3O~x7@zz=WPwlfmH70rL>VU'
    'WZPW8Lh_%Eev_q*HQ+g`_g>sKd@$CwvA_Wom2{b`*v9=gtT)@P{m)#fGI*$*1(6;;Z!^4yp5+-4bTb9<etO=zobo'
    '@%V|nsYC@*N%0eWHo&jOJ8~st$Cetk)<Td_3VGwN=VmA!l}0GTk^T7{CP_nowwwC3&+d5f1J-9Ote4RAMKC!$9!K'
    'O>rNlbp?$7??Q@+&ojvwG<2lqv$9Np$F{XMmm%+s}C@5>hbT4JtcARih{kM)gt;EX%!=mnId6s)&t|-@}2puo|sE'
    'k}v&G70<Eq|n{Xh)N69s8H7zqaS=)yUh69dBpK_Qolfuo=4d_ou-urTj{mw=Ko0h3gGC55l5WWj`_7OkNy>S^1t;'
    'k~no$=D=|l^st#?(Cq2Bi2AFDTG51PI5K`Vo;1GF@9RUg?SQ#80I+WY05CT~L_|d9_KC=`Ga@1)a_$G<ybb_xJ_Z'
    '0dkAjGZh#bi!a+U%S5fM3az>#jikwixsh{&uXnSCO%HwxINgFRf-MGaX#%gVl=y->2RNK`}npKA&GL>(UEsJKKgw'
    '&egE+qYLt_U(y?PCGWAEis#cDq#nRI)K?NV9%WAh`J*4DX22<0AVr&p+JA<Y^Kg>MxBv4U!q;bgV1;gnsk6p9D6q'
    'XO+;PRl)9qwOyA0ROO>-6MtR86oIH7Y@CzqD)i{OX*uPx;wLM?2MlK_ccQd01t{!52@>hzZY|(l?eLZ~_7IQAko!'
    'qVQ<TxKkRIAFd&)YuP*=;SJYf~qG-jv=~t@%*T)OSAS0MBi7CkS;=9aINTR0rFv7d<FH9d04pYN_6I6tBfRe$BP6'
    '$G#S^<#xUEWxPCB_ATd89^<^iW1JuK{COOQo+HrMvE1VwlX>=7!O7;%Ys}45*D71nNrP9+cWs>6%Q0IAdf^j~d5)'
    'G#?uOt_XZAN;J8M7M9aOc?+Go-})3A?goKf4NHg&kHwt1IeGZ@F%%0s;mn%1WKdoG9G@1XnFb)V{r)~2rEJYqXMj'
    'O(cyx=Q5G>mmkvrt)QQ5vHYX^RIjjgLva}l76m+uAO)lH(9yW@5G(B=H-}Vt!dUmKIQKV-(L#HdCUm_000000000'
    '000000000000000000000000000Dvbb@2_0mH(8DV0Py;LRKE(KPmJXO008LqSmvqc9033T00000000000Gxupoy'
    '$<J?<v-MXlJpG^E^}sP$dlFAdwFM00000002(KWpEJ(^I-EY$zL<3%Xj7LwDKv*<4u?G%DD4Yyz-ZduqX_o=%v?q'
    'TVWW4tI#Bf#>aHh#U(+QzL^AJzQRXzW<fX)qS0Y*qV&7-<!fr^$5E=@zVK?iSspxJz7I!x%<7vk`|c!&qaaSVaT3'
    'JiARYyA7{n{HaCRe%%Ft+EXqbPj{6e-Fs0BsTij*|vS$QVqS$S5TNqHVd*-)dEjUg!}A|g6pWd{Q~uBhuW&TL6Z4'
    '>j(edeA0lwa!3h1M~%hQbPLN;YcrUoM4<_oIu72#tCGcV4Pr_KzeZF1mgr6;5b1ar@wG4Qk!7k!M+3O3+y|PeTOc'
    'L6XMP*>Ac3B*QE2Bc3piO74)EXYk$r`V>*L2TrYD5vahZ0)_3c>N#CvS)_0S>Ti>nk)_0S>Ti>nk)-!6=9T8Kzjm'
    '*i&+{j!nV`NSZ^xd=0Yu<Hb&jjkWda#w1!!uC#Yl^z8#kQ5T*rdhQVk?JQY~@gkeRi5sXEdkINNH3rXh);`0q@x('
    '-m{0iPn1seg!CWk1)Wp9uq{Z5I+HQ(K*zkZK}dlmz2Z<cqpm1)ut3!ygAk&#8cJ!SlqfO+QM;**CQF6Iv|%=77)O'
    'IpJP0L&(0C9U4MO1{6p@yeb~Gma1?@;nYfNiQYfRf^X{Ea(BS~Xg+LgUsGNv`AHKsMDJs%CDcI#{OdSw4X-%T}?-'
    'HJGR={4R~7zW`gGzp^dF`c-)!Te--cj_ZLv*m4^4tle^TJpu$S>>F;**>T8X4!otWqk=tXIviX*a{t$q0zq3upAq'
    'dzfkKQ)lm(d&+i;>S#kfA)zd9S+p3it$&SX`+Ow=0ORu#)uiIWp4UJ!xboD-6%KV{uSm*IObsmjU<FOTuJ^ZJshq'
    'pBJ@D1teeY%wSL-Vl44QpR{W8j8v>}m}gxH)c9H>PRmcSiY5RwkWWuUg+~I1ir5i>9vrY3LfSx;F-B^D?H_Wm=o5'
    'SY949sW*{b=dfa(!(B~Hqc=6}*k;<BIz{Ptr*s@I?R5^nb*yYe!89nR?UpN?zrOMTaM7z|S?w&VYwH}-fzy%aGnM'
    'wLl)f_UO_k^5RT{rW@=zZ3CJ(hy=UFz+c}n+nDQ)T*^esMT{FTp%mWT4NFL|hqI?u9k+QS$}d%ocjpGPS-&N4Sze'
    'Hw#hwX>`~uJdVc;@9R49@|`2*KR%9)H-)Q4;wpL)YK)EO<n%i=A}n%Ud}Pp?bYV3D7toee;>D3Q<sJgvz}fC7u`M'
    'RH_Zp{&%f@D+=FNt7Uh@0H2paal9cRBsnmV*hwPMt`3tY3?983zOG&urWtVUj5=C3a`d=ATy;^EDe_xn|vl}5SL*'
    'pmDKHmI=DYc>*wIU@=c~+iDc~+j4XHuSrQ8v_QWn)O16A=-ev05Z*5o5o0^vW~BPOGqg8Y<C1u_vp|9Flt3&g+{<'
    'f2uzv{i*&`e@gmO{i*&`f2uzv{i*)caT&*Dv@OQH#=T_RtDPs~-jgbBkz}BZTV&EAee4J0fs#O*&;cd`#U6zAS^K'
    'Pg);?>Wwa?mTXrHyu+UIj_pS3OK>x?(l9peq-4dadTRGZ9NWZojvfifE?^MRr+tIO)Lx~wj%%j$A>7@_iH5bA=UO'
    'e&MgC@G`Lq%x^IsNHI}GO5fGsd?CC`4n3~r$eOcv|9|Nnog%EDYYJ*hVdYj3_{~UXfg<egHSXG#iXUB9Zg7oK|9j'
    'Y8q*rn8q;=JTIue{NYa>=c4cpujA@N&jcJW(&qu?k-TE569@)RpcT*h|&kcM2b-ttJW8G%U=QK6_IbPn7Z&KVJ@{'
    'J#+`Hdr<e_fu$_T<a<d2V6VFO9g|OPG{{ySQw7!hNA(85-{kjmrLf^$Sfs1nzu(=XlGS_fStfY_d)c)OkGHp%1of'
    'YFjk*Fgfero%L5fpMOwaotxM`f3wu4Zd-ilZD-$dOK9s>f8B;%LY}(WS)H4^9eQ)Ip)Tt!=k6clyQf%wyD59y)e$'
    'XRjC$<Lf!>~|x)(e|PhI9v=dezlDT~*guH4jA)$2}&J6_tGI^E)Uho_I1_Bw|WI#xEKc&WUS6l+|(w)yCJ%W7v?U'
    '0dfl)t#pq(mX_+v>cqShRS5Ew7)7h<d6JmCx5gL!`Qxkoc%h+gU_0JxYh9<ODCnnNU56D=2keyT<KdLgz=UKg;?i'
    'i*ZH)wr+&Hn>22pOL+5-yrDLqyiSwbU>DQ*NuW0JpfHu!dZu4Bvp>D4>uT$;XwSRrwUQJy$GR%5<8C-Pd5o$$CUw'
    'z-y$KBt5`=>+yXZwEf@|5Omv|WDQ_SfNIzNeS{pKp9BU*~De+4@|8obvrXcfS`6_K|!500000?9MyTTci{zt3=u;'
    'Kwm&a`Y%BLMMPRW=)Z`xz1jpK(ndjFK-vvuRXGH-Aw=3?K>JUm{Rg!FMB0C7yVN^C8$zTVw#EBZX5=<$C)F=y!}c'
    'QWq57q4*j}VPY=;<)K8vmIC<)5L_Ok^i`BNy0r@|>2%7^wsdFXO^kPqrb*Za{f_N!qBP*SwzT_Z$}*#ad(YmILA8'
    '0v-ITU)KIev0zQ$0UDZ?kpGqJ5NN0k^pEQv=2}(pnU)U{iZ$(fOfKd>R&apbp=f$A9sKM?Vk?)ALmE6_Wgy+BVXa'
    'h`|`C~lFE0RrE6b_TYqv_lkQ);ciL;p`gqlwb#7;UhLIa>{!W*-ruA%RJ%?JB4*jn6Iqmu!dVRy8@yGeK0JEbn=c'
    'zcaUEh7{edt+7hn~4LKlmGOId|@<-)U+cigS@>jqMK~dw=`b`|VwxUubi=WxEsR%gz4m0pc9SqwaU(PAGDtYq_Cz'
    'pDOL=Ht#Uh*+yxXc6GD;ZPbOiD(RKprqbKgeOJ!ycTTn3V_cEh)RnJI{m!wkT0V5SZKkVhXFi?7tm(1O40GmOH}j'
    ';%dR_(>?X1htuati(ozLaN=$T)7Io?auz1KnA65aG&?8Y^j)I@rvS9+yadZo9k>8+cNy6e~V<toq0vvQ?eNw0cz`'
    'h2dFhC1ujwPl^(xZ>Q$QBBp)rs`!=?fg*FrN5S5>FsZNwYS<^^-+4IS9>d6%BS>7uX!-@V3unh%s4^2D!tNcoY0q'
    'Xf@Sr2tYr)!UD738`fl4%x};0Gw3FIN>5?w#(oUKSvMh5!+Dz$^F6q*D>*Jd0<J58KI(@p-Wp!D))Ma&9nU}7v?^'
    '7JIUvbF3#Uc9_hwNh<vY#Oz<b!<J&-PtE<%{wmALPSf`EW?u4q4y6t%LHQAKj07qwcD^@}b*pn4C}|<b!-L`ZtPE'
    'H|4`{XEe1J*1<YxFXV%KkPq5P>tG%9o7zeFARqLb*1<Yh2jd6*g?x|??dC&*Mk&inxqZv+(H}p`o$=25xBSjA*6q'
    ';sKlFXyx8u3_L*4Gmv+{gy<=L`M=~vHX=)+iJ_Z*D&w#8^rHRiA!>_Uk@xAi>D`WK~Qdp{@K*ypY8r&jl|&o|DYI'
    'e+Zsb|LM@$hTwr%DFgwY){k+`7Dk&>cx5HvvnTcI*Ze<eJ*858*<KlqWtMs{`5FMFN2FX7zLYu<!ctd`Z=4;tcI?'
    'gWEFR`a;x7-4m!uDk4%?5<?johKJ!a&U!ze?PW4QKx@TL>Y9hVTE4|Vyz0%v&^uFbJXLZ-5OUqTBm1pHjxsqP>=='
    'Aygx~I$3S%cFq>-@$Q=RS^V^I14e)yZ>Cm;PFMrMJK7)!u4v)ko=-UhS=PDWB3Sz2?EpgITV5FyjR6s`N^)aYA3l'
    '36|C8v6eA_bV-+V>AP)5>5?w#(oSk8rAxY`OFL;U$g<1@X)~oux};0rt&eM}k5k8`>-6bTm(^wIQkT_bWnQ|vzE5'
    '$;e#J4LntI67O=kxnALN64*k${!pYlcdkPq_VuzWZqZHKIH-_}8S(2wp%y-|17UHQ=MHcU<^5%NJk82uZ?sGIVkk'
    'NL3uG$ZYWb+8WF3+<+SkPpWC*1<aHH?@=UK|bg=t%G&24#p4q3;7@)x-)-`rYOrxxqZv+(H}p|oypGoxBSjA*6q;'
    'sKlFXyx8u3_L*4Gmv+{gy<=L`M=~vHX=)+iJ_w4ufw#9T%H6}hN2fI+>&uu+Vv;O0p?fsn5#y)R#Kef7#eZFxH&G'
    '}<5w+m@MM!p@}SI))hV|$`r$Y*iHQ7_IjpRM!o)>)i>?Q<zh+K_YZ6Xj38@~6l7c^O=c0ssI2000000000000000'
    '00000000000000000000000000000000000000000000000000000000H8%KgNrcOPZl0;#gBJ>Azr=4PsA(2LbS'
    '}j?H%tyJn_U6PdxF&J8rylLpe~Ml`HYYQ;+n&Kr^*eoG!=F&xt2qf8&Xxy%kS9@wB(%D4*hqXC4eN4<?Rrf_UN?C'
    'jiC(;)o-Tv8Xv!al{cvJE@%%M;vjqljec|b3x*WBaXgX->t6^N1V5{T~L?BQJ0~NiPNRJ93L<q7gt<yhZ<MDh%2t'
    'RZ;K1%K|gwUzY29%TyeY7hRF$W#TD1+-zY|0ar+xrn+51U#1&UuV|_rsDXzHU>Nf!xKZq-?xZR2yqESY9{`dLs=|'
    '1E2zjKUrJ9PaI?<4&Uq1^U;yDQJi^SPC0%R1%XdK}r0vBvA>#G1;hVbz$XXBD-QqgG~V+h`G@3hT1(^{Lm_wI#<}'
    'ZWq#ijC?zO>G$fjf9;8SA)mc^RWHsnpRM!o*4b;n_PLZLZOA$IiSnmk`P1Y4ybLbp!G6M|)cEN)Tkm&1PF`S+mKg'
    '`rAPj>rs%)p}Qo@7@6DCZUFk!-k2@@tvm@r|&gb5SY?=T^+3sIhgsn<e;sB6N62@|Hj7NWlvCQO(x{k0Gw`fFjrg'
    'bCAM>vx0+Q?G?+4}}R6CQN@VM2NA3Ix9qo5FtYJU&h8lga{ELM2P-UKPyCt5FtYJv-(*fLbNUFtPmkWgb2}p>1Tx'
    'q5h6s05FtW@2oWMgh!7z{cIP7|f&~i}EVy^U8xI<;NOlPpELgB$!GZ+~K6DIeY$;f<V8Mbr+jGeo!GZ+~7A#n>V8'
    'Ma~H?VUtE463(YZQd>GruZWu*xO)RlzEeV6CEH!P;}dT1CNv1#8c>ih`AM!GZ;AxCHBo1Pd0dClW09=)og2$^-xa'
    '0O$=-C=*bxsAP=l{7X{m{X6sDeC8#2_ND#xiBA2mk#&oM@Swl9Y@^w;FVBCsSpM5zk5Nu$Wh!3$SN}Jq_Z-rz-t~'
    'REH1+rV_HAk_wE22yA0&1CO`ZDE-#l;g)jA)2ZReTNLgGzd-Zb^v$93*ny1cQK_r6Jv_EIN*-nNkD|GhR3>n}!b%'
    'k5*o^lnRC1{dR?30^vdYmAl&)4yyC&*SlUJRXn7<MDVr-mtx)I<~EH%TXVBJf8Med&}eTw6`4XEsw|3F7cFGj{3;'
    's@wB&`KDO-~4u@kbs-5I;INC|=B!|P%PHHDP=7KmJ4oBZ@TXQ%Z4u`|xa5(MkQ*gOl?mpxTm&@gHxv%d>^{ZSiw_'
    'k0ToZxb~TrQVuMw83sa=BbCm&@gHxm+%n%jI&p+-BSejWPlN004l2kpKVy00000Kzm#U7h$lU(Z>JXPou4PI2O^H'
    'zCBuQtr3sM<MDVr9*@W4@pyyvhU)N?TaNn3<MFh&+FKrvr@iH9Z+SePc8RCla@0p2kEgxm^s#N{a5x-eQSBs$!_i'
    'J^CpjFBc2YaZF&D()a5(yI4u`|xa5x+ehjYw*3NDw+t+o=IfAWRP<#M^)*Y~6PRW6s?M^{d8xm+%n%kA5q*zS{`<'
    'O`R}<#M@PE|<&Ya=BbCm&@gHyK@vC000000000000000I4PIG#VFWMwDEuUQ?wNi$0B^wx1%6lz4CZG9*@W4@pwE'
    'Qk2g$js18rL<*1K59#4C#z2)(E+FOqHmdE31mw3u8M}6e+c-mV|AKP{ghr=-z)lPCa9POlblEdL>C$*Ctb3q&qho'
    'kT2a5x+ehr{7;ILF+l;BvX#YAdn%CttW+E|<%FeLt#S<#M@wbmat>%jI&p+`jFJm7nZ+ak*SBm&@gHxm+%n%jI&p'
    'TrRhZN8teg0000000000004lKav5BVgZ;$8Bqy%CRzGbzFD+?|mYJ-!PrQ2N@pwEQkH_Qjcsw3&nBGtwo^s1kA9*'
    '~U_Evk#<MFh&9PKTS$I~wHlv|Ga$m8*}x12t<?Hmq=V=Stj<Zw9JN$n(u!_iJ^CpqSVI2;Z~-_7B0I2;a#!{Km_x'
    'lh66a=F!3V)IYFaJgJAm;3sDRKLpQa{K7Y2`-n*<#M@w+Y{S;@{@ewa=BbCm&@gHxm+%n%jI&pT<)pe1dTER0001'
    'hff1#IUY~hA^zYcq?LyjLew`lp7ajSpSkBvDyH-A>tB>hYFS?e`P5m7^pWA$Gvz|&<o9R+7`jyXZzFOxllpp(CUE'
    '1e5)%u*nw(IhK?y3HUx=rPe{Cx5CGPp1=3jhEB00000000000000000000000000000000000000000000000000'
    '00000000000000000000fL6J@{D1!+&%K)d'
)
_CACHED_PINNED_MAIN_SCENARIOS: Optional[List[Tuple[str, ...]]] = None

# Virtual FS mapping rel_or_abs_posix_path -> text contents (enables 0-disk --self-test).
VirtualFS = Dict[str, str]


# ---------------------------------------------------------------------------
# Virtual / Disk File Helpers
# ---------------------------------------------------------------------------

def _norm_p(path: str) -> str:
    return os.path.normpath(path).replace("\\", "/")


def _vfs_isfile(path: str, vfs: Optional[VirtualFS]) -> bool:
    np = _norm_p(path)
    if vfs is not None:
        return np in vfs
    return os.path.isfile(path)


def _vfs_isdir(path: str, vfs: Optional[VirtualFS]) -> bool:
    np = _norm_p(path).rstrip("/")
    if vfs is not None:
        prefix = np + "/"
        return any(k == np or k.startswith(prefix) for k in vfs)
    return os.path.isdir(path)


def _vfs_read_text(path: str, vfs: Optional[VirtualFS]) -> str:
    np = _norm_p(path)
    if vfs is not None:
        return vfs[np]
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _vfs_sha256(path: str, vfs: Optional[VirtualFS]) -> str:
    np = _norm_p(path)
    if vfs is not None:
        return hashlib.sha256(vfs[np].encode("utf-8")).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _vfs_list_code_files(repo_dir: str, subdirs: Sequence[str], vfs: Optional[VirtualFS]) -> List[str]:
    base = _norm_p(repo_dir).rstrip("/")
    out: List[str] = []
    if vfs is not None:
        for k in sorted(vfs.keys()):
            for sd in subdirs:
                pref = f"{base}/{sd}/"
                if k.startswith(pref) and k.endswith(CODE_EXTENSIONS):
                    out.append(k)
                    break
        return out

    for sd in subdirs:
        root_sd = os.path.join(repo_dir, sd)
        if not os.path.isdir(root_sd):
            continue
        for dirpath, _dirnames, filenames in os.walk(root_sd):
            for fn in filenames:
                if fn.endswith(CODE_EXTENSIONS):
                    out.append(_norm_p(os.path.join(dirpath, fn)))
    return sorted(out)


# ---------------------------------------------------------------------------
# Source-Code & Spec-Anchor Audit (--check-source)
# ---------------------------------------------------------------------------

_RAW_STR_PREFIX_RE = re.compile(r"(?:u8|u|U|L)?R\"")


def _strip_cpp_comments_and_strings(text: str) -> str:
    """Single-pass C++20 comment, string-literal (incl. u8R/LR/uR/UR/R raw strings), and char-literal stripper.

    - Preserves all newlines so line diagnostics stay exact.
    - Replaces string ("...", (u8|u|U|L)?R"delim(...)delim") and character ('...') literal bodies with
      spaces/empty quotes so neither `"0x11B"` nor `u8R"(kt.xor_acc()"` can cause false positives or spoof callers.
    - Preserves C++14 numeric digit separators (`1'048'576`, `0x01'1B` -> `1048576`, `0x011B`) without
      confusing them with character literals.
    """
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # Line comment // (handling backslash-newline line splicing)
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n:
                if text[i] == "\\" and i + 1 < n and text[i + 1] == "\n":
                    out.append("\n")
                    i += 2
                    continue
                if text[i] == "\n":
                    break
                i += 1
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            out.append(" ")
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        # Raw string literal (u8|u|U|L)?R"delim(...)delim" (D6-P1-01)
        if ch in ("R", "u", "U", "L") and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            m_raw = _RAW_STR_PREFIX_RE.match(text, i)
            if m_raw is not None:
                j = m_raw.end()
                delim_chars: List[str] = []
                valid_delim = False
                while j < n and len(delim_chars) <= 16:
                    cj = text[j]
                    if cj == "(":
                        valid_delim = True
                        break
                    if cj.isspace() or cj in (")", "\\"):
                        break
                    delim_chars.append(cj)
                    j += 1
                if valid_delim:
                    close_seq = ")" + "".join(delim_chars) + '"'
                    k = text.find(close_seq, j + 1)
                    out.append('""')
                    if k == -1:
                        out.extend("\n" for c in text[j + 1:] if c == "\n")
                        break
                    out.extend("\n" for c in text[j + 1:k] if c == "\n")
                    i = k + len(close_seq)
                    continue
        # Ordinary string literal "..."
        if ch == '"':
            out.append('""')
            i += 1
            while i < n:
                c2 = text[i]
                if c2 == "\\" and i + 1 < n:
                    if text[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if c2 == "\n":
                    out.append("\n")
                elif c2 == '"':
                    i += 1
                    break
                i += 1
            continue
        # Numeric token with optional C++14 digit separators (e.g. 1'000'000 or 0x01'1B)
        if ch.isdigit() and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            while i < n:
                cn = text[i]
                if cn.isalnum() or cn == "_":
                    out.append(cn)
                    i += 1
                elif cn == "'" and i + 1 < n and (text[i + 1].isalnum() or text[i + 1] == "_"):
                    # Drop C++14 digit separator so 0x01'1B normalizes to 0x011B.
                    i += 1
                else:
                    break
            continue
        # Character literal '...'
        if ch == "'":
            out.append("' '")
            i += 1
            while i < n:
                c2 = text[i]
                if c2 == "\\" and i + 1 < n:
                    if text[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if c2 == "\n":
                    out.append("\n")
                    i += 1
                    break
                if c2 == "'":
                    i += 1
                    break
                i += 1
            continue

        out.append(ch)
        i += 1
    return "".join(out)


_PP_TOKEN_RE = re.compile(
    r"\s*(?:(\|\||&&|==|!=|<=|>=|<<|>>|[()!~+\-*/%<>|&^?:])|(0[xX][0-9a-fA-F]+[uUlL]*|0[bB][01]+[uUlL]*|[0-9]+[uUlL]*)|([A-Za-z_][A-Za-z0-9_]*))"
)


_PP_MASK64: int = (1 << 64) - 1
_PP_SIGN64: int = 1 << 63
_PP_INT64_MIN: int = -(1 << 63)
_PP_INT64_MAX: int = (1 << 63) - 1
# Typed C++20 [cpp.cond] AST value: (u64_bits_or_None, is_unsigned_or_None, has_eval_err, is_macro_safe)
# - `has_eval_err`: True on literal or potential unresolved `/0`, `%0`, `INT64_MIN/-1`, or bad/unknown shift count
#   (so `(1 / (defined(F) - defined(F))) && 0` cannot be absorbed — D9-P1-02).
# - `is_macro_safe`: True when expression boundaries are sealed (literals, `defined(X)`/`defined X`, `(expr)`),
#   False for unparenthesized bare macro identifiers/expressions (so `#if FEATURE && 0` with `#define FEATURE 1 || 0`
#   and `#if 0 && FEATURE` with `#define FEATURE 0 || 1` cannot be absorbed — D9-P1-01).
PPNode = Tuple[Optional[int], Optional[bool], bool, bool]


def _pp_s64(u64: int) -> int:
    return (u64 - (1 << 64)) if (u64 & _PP_SIGN64) else u64


def _pp_combine_uns(u1: Optional[bool], u2: Optional[bool]) -> Optional[bool]:
    # Kleene monotone OR semilattice over sealed operands (`True` = uintmax_t is top — D11-P1-02):
    # unsealed subexpressions already pass `safe = False` and force `uns = None` at the operator site.
    if u1 is True or u2 is True:
        return True
    if u1 is False and u2 is False:
        return False
    return None


def _eval_pp_const_expr(expr: str) -> Optional[bool]:
    """3-valued C++20 `[cpp.cond]` 64-bit `intmax_t`/`uintmax_t` constant-expression evaluator."""
    tokens: List[Tuple[str, object]] = []
    pos = 0
    s = expr.strip()
    if not s or "++" in s or "--" in s:
        return None
    while pos < len(s):
        m = _PP_TOKEN_RE.match(s, pos)
        if not m:
            return None
        pos = m.end()
        op, num, ident = m.group(1), m.group(2), m.group(3)
        if op is not None:
            tokens.append(("OP", op))
        elif num is not None:
            has_u = ("u" in num) or ("U" in num)
            raw_num = num.rstrip("uUlL")
            try:
                v_int = int(raw_num, 0)
            except ValueError:
                return None
            if v_int < 0 or v_int > _PP_MASK64:
                return None
            is_uns = has_u or (v_int > _PP_INT64_MAX)
            tokens.append(("INT", (v_int & _PP_MASK64, is_uns, False, True)))
        elif ident is not None:
            if ident == "true":
                tokens.append(("INT", (1, False, False, True)))
            elif ident == "false":
                tokens.append(("INT", (0, False, False, True)))
            else:
                tokens.append(("UNK", ident))

    idx = 0

    def peek_op() -> Optional[str]:
        if idx < len(tokens) and tokens[idx][0] == "OP":
            return str(tokens[idx][1])
        return None

    def consume_op(expected: Optional[str] = None) -> str:
        nonlocal idx
        op_s = str(tokens[idx][1])
        if expected is not None and op_s != expected:
            raise ValueError(f"expected {expected}, got {op_s}")
        idx += 1
        return op_s

    def parse_cond() -> PPNode:
        cond = parse_lor()
        if peek_op() == "?":
            consume_op("?")
            t_node = parse_cond()
            if peek_op() != ":":
                raise ValueError("missing ':' in ternary")
            consume_op(":")
            f_node = parse_cond()
            res_uns = _pp_combine_uns(t_node[1], f_node[1])
            safe = cond[3] and t_node[3] and f_node[3]
            if not safe:
                return (None, None, cond[2] or t_node[2] or f_node[2], False)
            if cond[2]:
                return (None, res_uns, True, True)
            if cond[0] is not None:
                chosen = t_node if cond[0] != 0 else f_node
                return (chosen[0], res_uns, chosen[2], True)
            if t_node[2] or f_node[2]:
                return (None, res_uns, True, True)
            sel_val = t_node[0] if (t_node[0] is not None and t_node[0] == f_node[0]) else None
            return (sel_val, res_uns, False, True)
        return cond

    def parse_lor() -> PPNode:
        left = parse_land()
        while peek_op() == "||":
            consume_op("||")
            right = parse_land()
            safe = left[3] and right[3]
            u_bool = False if safe else None
            if safe and not left[2] and left[0] is not None and left[0] != 0:
                # Valid bounded truthy LHS short-circuits bounded RHS (clearing unevaluated RHS div-by-zero).
                left = (1, False, False, True)
            elif left[2] or right[2]:
                # Evaluated error (or unresolved potential `/0` / bad shift) on LHS or non-short-circuited RHS.
                left = (None, u_bool, True, safe)
            elif safe and right[0] is not None and right[0] != 0:
                # Bounded unknown LHS (`defined(F)` or `(F)`) absorbed by truthy RHS (D8-P1-01 & D9-P1-01).
                left = (1, False, False, True)
            elif safe and left[0] == 0 and right[0] == 0:
                left = (0, False, False, True)
            else:
                left = (None, u_bool, False, safe)
        return left

    def parse_land() -> PPNode:
        left = parse_bor()
        while peek_op() == "&&":
            consume_op("&&")
            right = parse_bor()
            safe = left[3] and right[3]
            u_bool = False if safe else None
            if safe and not left[2] and left[0] is not None and left[0] == 0:
                # Valid bounded falsy LHS short-circuits bounded RHS (clearing unevaluated RHS div-by-zero).
                left = (0, False, False, True)
            elif left[2] or right[2]:
                # Evaluated error (or unresolved potential `/0` / bad shift) on LHS or non-short-circuited RHS.
                left = (None, u_bool, True, safe)
            elif safe and right[0] is not None and right[0] == 0:
                # Bounded unknown LHS (`defined(F)` or `(F)`) absorbed by falsy RHS (D8-P1-01 & D9-P1-01).
                left = (0, False, False, True)
            elif safe and left[0] is not None and right[0] is not None:
                left = (int(right[0] != 0), False, False, True)
            else:
                left = (None, u_bool, False, safe)
        return left

    def parse_bor() -> PPNode:
        left = parse_bxor()
        while peek_op() == "|":
            consume_op("|")
            right = parse_bxor()
            err = left[2] or right[2]
            safe = left[3] and right[3]
            c_uns = _pp_combine_uns(left[1], right[1]) if safe else None
            val = None if (not safe or err or left[0] is None or right[0] is None) else ((left[0] | right[0]) & _PP_MASK64)
            left = (val, c_uns, err, safe)
        return left

    def parse_bxor() -> PPNode:
        left = parse_band()
        while peek_op() == "^":
            consume_op("^")
            right = parse_band()
            err = left[2] or right[2]
            safe = left[3] and right[3]
            c_uns = _pp_combine_uns(left[1], right[1]) if safe else None
            val = None if (not safe or err or left[0] is None or right[0] is None) else ((left[0] ^ right[0]) & _PP_MASK64)
            left = (val, c_uns, err, safe)
        return left

    def parse_band() -> PPNode:
        left = parse_eq()
        while peek_op() == "&":
            consume_op("&")
            right = parse_eq()
            err = left[2] or right[2]
            safe = left[3] and right[3]
            c_uns = _pp_combine_uns(left[1], right[1]) if safe else None
            val = None if (not safe or err or left[0] is None or right[0] is None) else ((left[0] & right[0]) & _PP_MASK64)
            left = (val, c_uns, err, safe)
        return left

    def parse_eq() -> PPNode:
        left = parse_rel()
        while peek_op() in ("==", "!="):
            op_s = consume_op()
            right = parse_rel()
            c_uns = _pp_combine_uns(left[1], right[1])
            err = left[2] or right[2]
            safe = left[3] and right[3]
            if not safe or err or left[0] is None or right[0] is None or c_uns is None:
                left = (None, (False if safe else None), err, safe)
            else:
                eq = (left[0] == right[0]) if c_uns else (_pp_s64(left[0]) == _pp_s64(right[0]))
                left = (int(eq if op_s == "==" else (not eq)), False, False, True)
        return left

    def parse_rel() -> PPNode:
        left = parse_shift()
        while peek_op() in ("<", "<=", ">", ">="):
            op_s = consume_op()
            right = parse_shift()
            c_uns = _pp_combine_uns(left[1], right[1])
            err = left[2] or right[2]
            safe = left[3] and right[3]
            if not safe or err or left[0] is None or right[0] is None or c_uns is None:
                left = (None, (False if safe else None), err, safe)
            else:
                a_c, b_c = (left[0], right[0]) if c_uns else (_pp_s64(left[0]), _pp_s64(right[0]))
                if op_s == "<":
                    res_b = a_c < b_c
                elif op_s == "<=":
                    res_b = a_c <= b_c
                elif op_s == ">":
                    res_b = a_c > b_c
                else:
                    res_b = a_c >= b_c
                left = (int(res_b), False, False, True)
        return left

    def parse_shift() -> PPNode:
        left = parse_add()
        while peek_op() in ("<<", ">>"):
            op_s = consume_op()
            right = parse_add()
            err = left[2] or right[2]
            safe = left[3] and right[3]
            l_uns = left[1] if safe else None
            if err or right[0] is None or right[1] is None:
                # Unknown shift count could be negative or >= 64 -> mark `has_eval_err = True` (D9-P1-02).
                left = (None, l_uns, True, safe)
                continue
            cnt = right[0] if right[1] else _pp_s64(right[0])
            if cnt < 0 or cnt >= 64:
                left = (None, l_uns, True, safe)
                continue
            if not safe or left[0] is None:
                left = (None, l_uns, False, safe)
                continue
            if op_s == "<<":
                # C++20 [expr.shift]: two's-complement modulo-2^64 left shift preserving LHS signedness (D7-P1-01).
                left = ((left[0] << cnt) & _PP_MASK64, l_uns, False, True)
            else:
                if l_uns is None:
                    left = (None, None, False, True)
                elif l_uns:
                    left = (left[0] >> cnt, True, False, True)
                else:
                    left = ((_pp_s64(left[0]) >> cnt) & _PP_MASK64, False, False, True)
        return left

    def parse_add() -> PPNode:
        left = parse_mul()
        while peek_op() in ("+", "-"):
            op_s = consume_op()
            right = parse_mul()
            err = left[2] or right[2]
            safe = left[3] and right[3]
            c_uns = _pp_combine_uns(left[1], right[1]) if safe else None
            if not safe or err or left[0] is None or right[0] is None:
                left = (None, c_uns, err, safe)
            else:
                val_u = ((left[0] + right[0]) if op_s == "+" else (left[0] - right[0])) & _PP_MASK64
                left = (val_u, c_uns, False, True)
        return left

    def parse_mul() -> PPNode:
        left = parse_unary()
        while peek_op() in ("*", "/", "%"):
            op_s = consume_op()
            right = parse_unary()
            err = left[2] or right[2]
            safe = left[3] and right[3]
            c_uns = _pp_combine_uns(left[1], right[1]) if safe else None
            if op_s == "*":
                val = None if (not safe or err or left[0] is None or right[0] is None) else ((left[0] * right[0]) & _PP_MASK64)
                left = (val, c_uns, err, safe)
            else:
                if safe and not right[2] and right[0] is not None and right[0] == 0:
                    # Match GCC libcpp `num_div_op`: when divisor is a resolved 0 in an unevaluated arm,
                    # GCC returns `lhs` before `lhs.unsignedp | rhs.unsignedp`, preserving `left[1]` (D8-P1-02).
                    left = (None, left[1], True, True)
                elif err or not safe or right[0] is None:
                    # GCC libcpp `num_div_op` yields `left[1]` when `right == 0` and `_pp_combine_uns(left[1], right[1])`
                    # when `right != 0`. Taking the exact semilattice meet across `{right == 0, right != 0}` when `safe`:
                    #   - `True` if `left[1] is True` (`True` under both outcomes — D11-P1-01),
                    #   - `False` if `left[1] is False and right[1] is False` (`False` under both outcomes),
                    #   - `None` otherwise (e.g. `1 / (FEATURE ? 0U : 0U)` or `1 / (0U * defined(F))` — D10-P1-01)!
                    if not safe:
                        div_uns: Optional[bool] = None
                    elif left[1] is True:
                        div_uns = True
                    elif left[1] is False and right[1] is False:
                        div_uns = False
                    else:
                        div_uns = None
                    left = (None, div_uns, True, safe)
                elif left[0] is None or c_uns is None:
                    may_ovf = (c_uns is not True) and (_pp_s64(right[0]) == -1)
                    left = (None, c_uns, may_ovf, safe)
                elif c_uns:
                    val = (left[0] // right[0]) if op_s == "/" else (left[0] % right[0])
                    left = (val & _PP_MASK64, True, False, True)
                else:
                    sa, sb = _pp_s64(left[0]), _pp_s64(right[0])
                    if sa == _PP_INT64_MIN and sb == -1:
                        left = (None, False, True, True)
                    else:
                        q = (abs(sa) // abs(sb)) * (-1 if ((sa < 0) ^ (sb < 0)) else 1)
                        res_s = q if op_s == "/" else (sa - q * sb)
                        left = (res_s & _PP_MASK64, False, False, True)
        return left

    def parse_unary() -> PPNode:
        nonlocal idx
        op_s = peek_op()
        if op_s in ("+", "-", "!", "~"):
            consume_op()
            v = parse_unary()
            u_out = v[1] if v[3] else None
            if op_s == "+":
                return (v[0] if v[3] else None, u_out, v[2], v[3])
            if op_s == "-":
                return (None if (not v[3] or v[2] or v[0] is None) else ((-v[0]) & _PP_MASK64), u_out, v[2], v[3])
            if op_s == "!":
                return (None if (not v[3] or v[2] or v[0] is None) else int(v[0] == 0), (False if v[3] else None), v[2], v[3])
            return (None if (not v[3] or v[2] or v[0] is None) else ((~v[0]) & _PP_MASK64), u_out, v[2], v[3])
        if op_s == "(":
            consume_op("(")
            v = parse_cond()
            if peek_op() != ")":
                raise ValueError("unclosed '('")
            consume_op(")")
            # Parentheses seal outer precedence boundaries (`is_macro_safe = True`), while dropping signedness
            # (`uns = None`) if the inner expression contained an unsealed bare macro (D10-P1-01)!
            return (v[0] if v[3] else None, (v[1] if v[3] else None), v[2], True)
        if idx >= len(tokens):
            raise ValueError("unexpected EOF")
        kind, val = tokens[idx]
        idx += 1
        if kind == "INT":
            return val  # type: ignore[return-value]
        if kind == "UNK":
            if val == "defined":
                # C++20 `defined(IDENT)` and `defined IDENT` suppress macro expansion and have known boundaries (`0` or `1`).
                if peek_op() == "(":
                    consume_op("(")
                    if idx >= len(tokens) or tokens[idx][0] != "UNK":
                        raise ValueError("invalid defined(...) operand")
                    idx += 1
                    if peek_op() != ")":
                        raise ValueError("unclosed defined(...)")
                    consume_op(")")
                    return (None, False, False, True)
                if idx < len(tokens) and tokens[idx][0] == "UNK":
                    idx += 1
                    return (None, False, False, True)
                raise ValueError("missing identifier after defined")

            # Bare unparenthesized macro identifier or function-like macro invocation: boundaries unknown (`is_macro_safe = False`)!
            if peek_op() == "(":
                depth = 1
                consume_op("(")
                while idx < len(tokens) and depth > 0:
                    if peek_op() == "(":
                        depth += 1
                    elif peek_op() == ")":
                        depth -= 1
                    idx += 1
            return (None, None, False, False)
        raise ValueError(f"unexpected token {kind}:{val}")

    try:
        res = parse_cond()
        if idx != len(tokens) or not res[3] or res[2] or res[0] is None:
            return None
        return bool(res[0] != 0)
    except ValueError:
        return None


def _strip_inactive_pp_blocks(text_nc: str) -> str:
    """Strip provably dead preprocessor branches (`#if 0`, `#if false`, `#if 1 ... #else DEAD #endif`)."""
    out_lines: List[str] = []
    # Stack of (parent_active: bool, branch_active: bool, definitely_satisfied: bool)
    stack: List[Tuple[bool, bool, bool]] = []
    pp_re = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")

    logical_buf = ""
    for raw_line in text_nc.splitlines():
        if logical_buf:
            line = logical_buf + " " + raw_line
            logical_buf = ""
        else:
            line = raw_line
        if line.rstrip().endswith("\\"):
            logical_buf = line.rstrip()[:-1]
            continue

        parent_act = stack[-1][1] if stack else True
        m = pp_re.match(line)
        if m:
            kw, rest = m.group(1), m.group(2).strip()
            if kw in ("if", "ifdef", "ifndef"):
                if not parent_act:
                    stack.append((False, False, True))
                elif kw == "if":
                    ev = _eval_pp_const_expr(rest)
                    if ev is False:
                        stack.append((True, False, False))
                    elif ev is True:
                        stack.append((True, True, True))
                    else:
                        stack.append((True, True, False))
                else:
                    stack.append((True, True, False))
            elif kw == "elif" and stack:
                p_act, _b_act, def_sat = stack[-1]
                if not p_act or def_sat:
                    stack[-1] = (p_act, False, True)
                else:
                    ev = _eval_pp_const_expr(rest)
                    if ev is False:
                        stack[-1] = (True, False, False)
                    elif ev is True:
                        stack[-1] = (True, True, True)
                    else:
                        stack[-1] = (True, True, False)
            elif kw == "else" and stack:
                p_act, _b_act, def_sat = stack[-1]
                if not p_act or def_sat:
                    stack[-1] = (p_act, False, True)
                else:
                    stack[-1] = (True, True, True)
            elif kw == "endif" and stack:
                stack.pop()
            out_lines.append("")
            continue

        cur_act = stack[-1][1] if stack else True
        out_lines.append(line if cur_act else "")

    return "\n".join(out_lines)


def _is_placeholder_sha40(sha: str) -> bool:
    if not re.match(r"^[0-9a-f]{40}$", sha):
        return True
    if len(set(sha)) <= 2:
        return True
    for pat_len in (2, 4, 5, 8, 10):
        if sha == (sha[:pat_len] * (40 // pat_len)):
            return True
    if sha in ("0123456789abcdef0123456789abcdef01234567", "1234567890abcdef1234567890abcdef12345678"):
        return True
    return False


def _parse_struct_fn_slots(header_text_nc: str, struct_name: str) -> List[str]:
    m = re.search(
        r"\bstruct\s+" + re.escape(struct_name) + r"\s*\{(.*?)\};",
        header_text_nc,
        flags=re.S,
    )
    if not m:
        raise ValueError(f"struct {struct_name} not found")
    slots: List[str] = []
    for raw_stmt in m.group(1).split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        fpm = re.search(r"\(\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", stmt)
        if fpm:
            slots.append(fpm.group(1))
            continue
        toks = stmt.split()
        if len(toks) >= 2 and toks[0] not in (
            "LynxCpuIsa",
            "unsigned",
            "uint32_t",
            "int32_t",
            "size_t",
            "std::size_t",
        ):
            name = toks[-1].lstrip("*&")
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
                slots.append(name)
    return slots


def _extract_cpp_functions(active_src: str) -> List[Tuple[str, bool, str]]:
    """Extract (fn_name, is_template_bool, brace_body) for C++ function definitions."""
    fns: List[Tuple[str, bool, str]] = []
    pat = re.compile(
        r"(?:(template\s*<[^>{};]+>)\s*)?"
        r"(?:(?:static|inline|constexpr|extern|LYNX_NOINLINE|__attribute__\s*\(\([^)]*\)\))\s+)*"
        r"(?:void|[A-Za-z_][A-Za-z0-9_:<>&\*\s]*?)\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*\("
    )
    kw_skip = {"if", "for", "while", "switch", "catch", "sizeof", "alignof", "return"}
    pos = 0
    n = len(active_src)
    while pos < n:
        m = pat.search(active_src, pos)
        if not m:
            break
        fn_name = m.group(2)
        if fn_name in kw_skip:
            pos = m.end()
            continue
        i = m.end() - 1
        depth = 0
        while i < n:
            ch = active_src[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        if depth != 0:
            pos = m.end()
            continue
        j = i
        while j < n:
            mskip = re.match(
                r"\s+|noexcept(?:\s*\([^)]*\))?|const\b|volatile\b|override\b|final\b",
                active_src[j:],
            )
            if mskip:
                j += mskip.end()
            else:
                break
        if j >= n or active_src[j] != "{":
            pos = m.end()
            continue
        bstart = j
        bdepth = 0
        k = j
        while k < n:
            ch = active_src[k]
            if ch == "{":
                bdepth += 1
            elif ch == "}":
                bdepth -= 1
                if bdepth == 0:
                    k += 1
                    break
            k += 1
        if bdepth != 0:
            pos = m.end()
            continue
        tmpl = m.group(1) or ""
        is_tbool = bool(re.search(r"\bbool\b", tmpl))
        fns.append((fn_name, is_tbool, active_src[bstart:k]))
        pos = k
    return fns


def _has_active_fn_definition(active_src: str, fn_sym: str) -> bool:
    """Return True iff `void <fn_sym>(...) { ... }` has a non-empty definition body (rejects forward decls)."""
    sig_re = re.compile(r"\bvoid\s+" + re.escape(fn_sym) + r"\s*\(")
    n = len(active_src)
    for m in sig_re.finditer(active_src):
        i = m.end() - 1
        depth = 0
        while i < n:
            ch = active_src[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        if depth != 0:
            continue
        j = i
        while j < n:
            mskip = re.match(
                r"\s+|noexcept(?:\s*\([^)]*\))?|const\b|volatile\b|override\b|final\b",
                active_src[j:],
            )
            if mskip:
                j += mskip.end()
            else:
                break
        if j >= n or active_src[j] != "{":
            continue
        bdepth = 0
        k = j
        while k < n:
            ch = active_src[k]
            if ch == "{":
                bdepth += 1
            elif ch == "}":
                bdepth -= 1
                if bdepth == 0:
                    k += 1
                    break
            k += 1
        if bdepth == 0 and active_src[j + 1 : k - 1].strip():
            return True
    return False


def _audit_nt_stream_fences(rel: str, active_src: str) -> List[str]:
    """Verify every streaming path invoking _mm512_stream_si512 executes a trailing _mm_sfence() barrier."""
    errs: List[str] = []
    if not re.search(r"\b_mm512_stream_si512\s*\(", active_src):
        return errs
    fns = _extract_cpp_functions(active_src)
    by_name: Dict[str, Tuple[bool, str]] = {name: (is_tb, body) for name, is_tb, body in fns}
    streams: Set[str] = {
        name for name, (_is_tb, body) in by_name.items() if re.search(r"\b_mm512_stream_si512\s*\(", body)
    }
    changed = True
    while changed:
        changed = False
        for name, (_is_tb, body) in by_name.items():
            if name in streams:
                continue
            for callee in streams:
                if re.search(r"\b" + re.escape(callee) + r"\s*(?:<\s*(?!false\b)[^>;]+>\s*)?\(", body):
                    streams.add(name)
                    changed = True
                    break

    def _is_self_fenced(name: str) -> bool:
        _is_tb, body = by_name[name]
        sf_matches = list(re.finditer(r"\b_mm_sfence\s*\(", body))
        if not sf_matches:
            return False
        last_sf = sf_matches[-1].start()
        first_st: Optional[int] = None
        last_st = -1
        for m in re.finditer(r"\b_mm512_stream_si512\s*\(", body):
            first_st = m.end() if first_st is None else min(first_st, m.end())
            last_st = max(last_st, m.end())
        for callee in streams:
            if callee == name:
                continue
            for m in re.finditer(r"\b" + re.escape(callee) + r"\s*(?:<\s*(?!false\b)[^>;]+>\s*)?\(", body):
                first_st = m.end() if first_st is None else min(first_st, m.end())
                last_st = max(last_st, m.end())
        if first_st is None or last_st < 0 or last_sf < last_st:
            return False
        if re.search(r"\breturn\b", body[first_st:last_sf]):
            return False
        return True

    self_fenced: Set[str] = {name for name in streams if _is_self_fenced(name)}
    non_tmpl_streamers = [name for name, (is_tb, _b) in by_name.items() if (not is_tb) and (name in streams)]
    if not non_tmpl_streamers:
        errs.append(f"{rel}: uses _mm512_stream_si512() NT stores with 0 non-template streaming entrypoints found")
        return errs

    for name in non_tmpl_streamers:
        _is_tb, body = by_name[name]
        if re.search(r"\b_mm512_stream_si512\s*\(", body) and name not in self_fenced:
            errs.append(
                f"{rel}:{name}: direct _mm512_stream_si512() NT stores missing trailing _mm_sfence() barriers"
            )
        for callee in sorted(streams):
            if callee == name or callee in self_fenced:
                continue
            for m in re.finditer(r"\b" + re.escape(callee) + r"\s*(?:<\s*(?!false\b)[^>;]+>\s*)?\(", body):
                tail = body[m.end():]
                depth = 0
                block_tail_end = len(tail)
                for idx_c, ch in enumerate(tail):
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        if depth == 0:
                            block_tail_end = idx_c
                            break
                        depth -= 1
                block_tail = tail[:block_tail_end]
                m_sf = re.search(r"\b_mm_sfence\s*\(", block_tail)
                if not m_sf or re.search(r"\breturn\b", block_tail[:m_sf.start()]):
                    errs.append(
                        f"{rel}:{name}: invokes unfenced streaming helper {callee}() without trailing _mm_sfence() barriers"
                    )
    return errs


def check_source_repo(repo_dir: str, vfs: Optional[VirtualFS] = None) -> List[str]:
    """Mechanically enforce AGENTS.md Section 3 Lynx Repo Spec Anchor."""
    errors: List[str] = []
    repo_norm = _norm_p(os.path.abspath(repo_dir) if vfs is None else repo_dir).rstrip("/")

    # 1. Verify AGENTS.md Repo Spec Anchor & all 5 Mandatory Anti-Regression Rules.
    agents_path = f"{repo_norm}/AGENTS.md"
    if not _vfs_isfile(agents_path, vfs):
        errors.append("AGENTS.md missing from repository root")
    else:
        agents_txt = _vfs_read_text(agents_path, vfs)
        required_agents_markers = [
            "### Repo Spec Anchor",
            "**Core Invariants:**",
            "**Banned Regressions:**",
            "**Primary Floors:**",
            "### Mandatory Anti-Regression Rules",
            "1. **Machine-Checked Spec Anchor:**",
            "2. **Fail-Closed Pre-Push Gates",
            "3. **No Zero-Payload Pivots",
            "4. **Separation of Powers & Self-Activating Pillar 0 Review:**",
            "5. **Hard Stop-and-Ask on Tradeoffs",
            "scripts/verify_perf_gates.py",
        ]
        for marker in required_agents_markers:
            if marker not in agents_txt:
                errors.append(f"AGENTS.md missing required Section 3 anchor/rule marker: {marker!r}")

        anchor_m = re.search(
            r"### Repo Spec Anchor.*?(?=### Mandatory Anti-Regression Rules|\Z)",
            agents_txt,
            flags=re.S,
        )
        anchor_block = anchor_m.group(0) if anchor_m else ""
        has_active_7 = all(tok in anchor_block for tok in ("101", "105", "106", "230", "300", "311", "312"))
        has_legacy_range = "100..309" in anchor_block
        if not (has_active_7 or has_legacy_range):
            errors.append(
                "AGENTS.md Repo Spec Anchor must list active Profiles '101, 105, 106, 230, 300, 311, 312' (or range '100..309')"
            )
        if "0x11D" not in anchor_block:
            errors.append("AGENTS.md Repo Spec Anchor must pin primitive polynomial '0x11D'")

    # 2. Verify scripts/verify_github_math.py enforces <pre lang="math"> & single-unescape.
    vgm_path = f"{repo_norm}/scripts/verify_github_math.py"
    if not _vfs_isfile(vgm_path, vfs):
        errors.append("scripts/verify_github_math.py missing")
    else:
        vgm_txt = _vfs_read_text(vgm_path, vfs)
        if 'lang="math"' not in vgm_txt and "lang=\\'math\\'" not in vgm_txt:
            errors.append('scripts/verify_github_math.py lacks <pre lang="math"> detection')
        if "&amp;lt;" not in vgm_txt and "raw '<' or '>'" not in vgm_txt:
            errors.append("scripts/verify_github_math.py lacks inline $`...`$ raw '<'/'>' guard")
        if re.search(r"unescape\s*\(\s*(?:html(?:_mod)?\.)?unescape\b", vgm_txt):
            errors.append("scripts/verify_github_math.py uses double html.unescape (hides &amp;lt; bugs)")
        if "html_mod.unescape" not in vgm_txt and "html.unescape" not in vgm_txt:
            errors.append("scripts/verify_github_math.py lacks single-pass html.unescape")

    # 3. Verify bench/competitors.lock pins cheetah_rs_ec to valid non-placeholder 0x11D SHA.
    lock_path = f"{repo_norm}/bench/competitors.lock"
    if not _vfs_isfile(lock_path, vfs):
        errors.append("bench/competitors.lock missing")
    else:
        try:
            lock_obj = json.loads(_vfs_read_text(lock_path, vfs))
        except Exception as exc:
            errors.append(f"bench/competitors.lock invalid JSON: {exc}")
            lock_obj = {}
        cheetah_entries = [
            c for c in lock_obj.get("competitors", [])
            if isinstance(c, dict) and c.get("id") == "cheetah_rs_ec"
        ]
        if len(cheetah_entries) != 1:
            errors.append("bench/competitors.lock missing unique 'cheetah_rs_ec' entry")
        else:
            ce = cheetah_entries[0]
            commit = str(ce.get("commit") or "").strip().lower()
            if _is_placeholder_sha40(commit):
                errors.append(
                    f"bench/competitors.lock cheetah_rs_ec commit is invalid or placeholder 40-hex SHA: {commit!r}"
                )
            elif commit in STALE_PRE_0X11D_CHEETAH_COMMITS or commit.startswith("35c8797"):
                errors.append(
                    f"bench/competitors.lock pins cheetah_rs_ec to pre-0x11D commit {commit}"
                )
            pinned_main = [
                str(p.get("commit") or "").strip().lower()
                for p in ce.get("pinned_revisions", [])
                if isinstance(p, dict) and p.get("label") == "main"
            ]
            if not pinned_main:
                errors.append("bench/competitors.lock cheetah_rs_ec missing pinned_revisions['main'] entry")
            elif pinned_main[0] != commit or _is_placeholder_sha40(pinned_main[0]):
                errors.append(
                    f"bench/competitors.lock cheetah_rs_ec pinned_revisions['main']={pinned_main[0]!r} "
                    f"mismatch or placeholder vs commit={commit!r}"
                )

    # 4. Scan ALL C/C++ headers & sources in src/ and include/ (incl. src/*.h, #if 0 stripped!).
    if not _vfs_isdir(f"{repo_norm}/src", vfs) or not _vfs_isdir(f"{repo_norm}/include", vfs):
        errors.append("src/ or include/ directory missing")
        return errors

    code_files = _vfs_list_code_files(repo_norm, ("src", "include"), vfs)
    active_by_rel: Dict[str, str] = {}
    for fp in code_files:
        rel = fp[len(repo_norm) + 1:]
        raw = _vfs_read_text(fp, vfs)
        nc = _strip_cpp_comments_and_strings(raw)
        # Scan EVEN inside #if 0 for banned 0x11B code literals (strings/comments stripped so diagnostic
        # messages containing "0x11B" never false-positive!), AND strip inactive #if/#else blocks before
        # counting active production callers/wiring!
        for m in BANNED_0X11B_RE.finditer(nc):
            errors.append(f"{rel}: banned legacy GF(2^8) polynomial literal {m.group(0)!r} in code")
        active_by_rel[rel] = _strip_inactive_pp_blocks(nc)

    # 5. Verify pruned 5 core production winners (101, 230, 300, 311, 312) are declared & live-wired,
    #    retired public enum IDs remain reserved in lynx.h for LYNX_1.0 ABI compatibility,
    #    and 0 archived Arena challengers (1001..1009) remain in src/ or include/.
    lynx_h_act = active_by_rel.get("include/lynx/lynx.h", "")
    lrc_arena_hpp_act = active_by_rel.get("src/profiles/lrc/lrc_arena.hpp", "")
    prod_cpp_items = [
        (rel, txt)
        for rel, txt in active_by_rel.items()
        if rel.startswith("src/") and rel.endswith((".c", ".cc", ".cpp", ".cxx"))
    ]

    for pid, sym in sorted(ACTIVE_4_PROFILES.items()):
        if not re.search(r"\b" + re.escape(sym) + r"\s*=\s*" + str(pid) + r"(?:[uUlL]*)\b", lynx_h_act):
            errors.append(f"include/lynx/lynx.h missing active profile enum {sym} = {pid}")
        wired = any(re.search(r"\b" + re.escape(sym) + r"\b", txt) for _rel, txt in prod_cpp_items)
        if not wired:
            errors.append(f"Active profile {sym} ({pid}) has 0 live production .cpp references in src/")

    expected_profiles = {"LYNX_PROFILE_AUTO", *ACTIVE_4_PROFILES.values(), *ACTIVE_CLAY_R6_PROFILES.values()}
    public_profiles = re.findall(r"\b(LYNX_PROFILE_\w+)\s*=", lynx_h_act)
    if (set(public_profiles) != expected_profiles or len(public_profiles) != len(expected_profiles)
            or not re.search(r"\bLYNX_PROFILE_AUTO\s*=\s*0[uUlL]*\b", lynx_h_act)):
        errors.append("Public profile enums must contain only AUTO and the seven canonical active profiles")
    wire_source = active_by_rel.get("src/wire/lynx_wire.cpp", "")
    for rpid in RETIRED_WIRE_PROFILES:
        if not re.search(rf"\bcase\s+{rpid}[uUlL]*\s*:", wire_source):
            errors.append(f"Missing retired wire profile check for {rpid}")

    for lvid, lvsym in sorted(ACTIVE_2_LRC_VARIANTS.items()):
        if not re.search(r"\b" + re.escape(lvsym) + r"\s*=\s*" + str(lvid) + r"(?:[uUlL]*)\b", lrc_arena_hpp_act):
            errors.append(f"src/profiles/lrc/lrc_arena.hpp missing active LRC variant {lvsym} = {lvid}")
        wired = any(re.search(r"\b" + re.escape(lvsym) + r"\b", txt) for _rel, txt in prod_cpp_items)
        if not wired:
            errors.append(f"Active LRC variant {lvsym} ({lvid}) has 0 live production .cpp references in src/")

    for aid, asym in sorted(RETIRED_ARENA_9_CHALLENGERS.items()):
        leaked_rels = [
            rel for rel, txt in active_by_rel.items()
            if re.search(r"\b" + re.escape(asym) + r"\b", txt)
        ]
        if leaked_rels:
            errors.append(
                f"Archived Arena challenger {asym} ({aid}) still present on pruned main in: {', '.join(leaked_rels[:4])}"
            )

    # 6. Verify 0 retired slots, exact 23/23 + 9/9 counts on real repo, and >= 1 live non-#if-0 production caller.
    internal_hpp_act = active_by_rel.get("src/core/lynx_internal.hpp")
    clay_hpp_act = active_by_rel.get("src/profiles/clay/clay_kernels.hpp")
    if not internal_hpp_act:
        errors.append("src/core/lynx_internal.hpp missing")
    if not clay_hpp_act:
        errors.append("src/profiles/clay/clay_kernels.hpp missing")

    if internal_hpp_act and clay_hpp_act:
        try:
            kt_slots = _parse_struct_fn_slots(internal_hpp_act, "KernelTable")
            clay_slots = _parse_struct_fn_slots(clay_hpp_act, "ClayKernelTable")
        except ValueError as exc:
            errors.append(str(exc))
            kt_slots, clay_slots = [], []

        if not kt_slots:
            errors.append("Parsed 0 function-pointer slots from KernelTable")
        if not clay_slots:
            errors.append("Parsed 0 function-pointer slots from ClayKernelTable")

        for rslot in sorted(RETIRED_KERNEL_TABLE_SLOTS):
            if rslot in kt_slots:
                errors.append(f"Retired challenger-only KernelTable slot {rslot!r} still declared in lynx_internal.hpp")

        if vfs is None and kt_slots and clay_slots:
            if len(kt_slots) != EXPECTED_PRUNED_KT_SLOTS:
                errors.append(
                    f"KernelTable slot count={len(kt_slots)} != expected {EXPECTED_PRUNED_KT_SLOTS} on pruned 4-winner core"
                )
            if len(clay_slots) != EXPECTED_PRUNED_CLAY_KT_SLOTS:
                errors.append(
                    f"ClayKernelTable slot count={len(clay_slots)} != expected {EXPECTED_PRUNED_CLAY_KT_SLOTS} on pruned 4-winner core"
                )

        non_kt_prod_files = [
            (rel, txt)
            for rel, txt in active_by_rel.items()
            if rel.startswith("src/")
            and not rel.startswith("src/kernels/kernels_")
            and rel != "src/core/lynx_internal.hpp"
        ]
        non_clay_kt_prod_files = [
            (rel, txt)
            for rel, txt in active_by_rel.items()
            if rel.startswith("src/")
            and not rel.startswith("src/profiles/clay/clay_kernels")
        ]

        for slot in kt_slots:
            # Require actual `.slot(` or `->slot(` member invocation (never bare declarations like `void xor_dispatch();` — D5-P1-02).
            slot_pat = re.compile(r"(?:\.|->)\s*" + re.escape(slot) + r"\s*\(")
            callers = [rel for rel, txt in non_kt_prod_files if slot_pat.search(txt)]
            if not callers:
                errors.append(
                    f"Dead KernelTable slot {slot!r}: 0 live non-test production callers in src/ "
                    f"(no active `.{slot}(...)` or `->{slot}(...)` invocation outside src/kernels/)"
                )

        def _enclosing_if_conds_at(src_txt: str, target_pos: int) -> List[str]:
            """Return enclosing `if (...)` condition strings active at `target_pos` in stripped C++ text."""
            conds_stack: List[Optional[str]] = []
            pending_if_cond: Optional[str] = None
            i_c = 0
            n_c = min(target_pos, len(src_txt))
            while i_c < n_c:
                ch = src_txt[i_c]
                if ch == "{":
                    conds_stack.append(pending_if_cond)
                    pending_if_cond = None
                    i_c += 1
                    continue
                if ch == "}":
                    if conds_stack:
                        conds_stack.pop()
                    pending_if_cond = None
                    i_c += 1
                    continue
                if ch == ";":
                    pending_if_cond = None
                    i_c += 1
                    continue
                if (
                    ch == "i"
                    and i_c + 2 <= n_c
                    and src_txt[i_c : i_c + 2] == "if"
                    and (i_c == 0 or not (src_txt[i_c - 1].isalnum() or src_txt[i_c - 1] == "_"))
                    and (i_c + 2 == len(src_txt) or not (src_txt[i_c + 2].isalnum() or src_txt[i_c + 2] == "_"))
                ):
                    j_c = i_c + 2
                    while j_c < n_c and src_txt[j_c].isspace():
                        j_c += 1
                    if src_txt.startswith("constexpr", j_c) and (
                        j_c + 9 == len(src_txt) or not (src_txt[j_c + 9].isalnum() or src_txt[j_c + 9] == "_")
                    ):
                        j_c += 9
                        while j_c < n_c and src_txt[j_c].isspace():
                            j_c += 1
                    if j_c < n_c and src_txt[j_c] == "(":
                        depth = 1
                        k_c = j_c + 1
                        while k_c < n_c and depth > 0:
                            if src_txt[k_c] == "(":
                                depth += 1
                            elif src_txt[k_c] == ")":
                                depth -= 1
                            k_c += 1
                        if depth == 0:
                            pending_if_cond = src_txt[j_c + 1 : k_c - 1]
                            i_c = k_c
                            continue
                i_c += 1
            active_conds = [c for c in conds_stack if c is not None]
            if pending_if_cond is not None:
                active_conds.append(pending_if_cond)
            return active_conds

        def _is_unreachable_if_cond(cond: str, is_clay101: bool) -> bool:
            # Constant-false `if (false)` / `if (0)` / `... && false` / `false && ...`
            for clause in cond.split("&&"):
                c_s = clause.strip()
                while c_s.startswith("(") and c_s.endswith(")") and len(c_s) >= 2:
                    c_s = c_s[1:-1].strip()
                if re.match(r"^(?:false|0[uUlL]*)$", c_s):
                    return True
                if is_clay101:
                    # Active Clay profile is strictly LYNX_CLAY_SHARED16 (kShared16Alpha == 16).
                    # Reject guards requiring retired alpha != 16 (e.g. alpha == 64u) or retired Profile 100.
                    for m_eq in re.finditer(r"\balpha\s*==\s*(0x[0-9a-fA-F]+|\d+)[uUlL]*\b", c_s):
                        if int(m_eq.group(1), 0) != 16:
                            return True
                    for m_req in re.finditer(r"\b(0x[0-9a-fA-F]+|\d+)[uUlL]*\s*==\s*[A-Za-z0-9_.\->\s\[\]]*\balpha\b", c_s):
                        if int(m_req.group(1), 0) != 16:
                            return True
                    if re.search(r"\balpha\s*!=\s*(?:16[uUlL]*|0x10[uUlL]*|kShared16Alpha)\b", c_s):
                        return True
                    for m_ge in re.finditer(r"\balpha\s*>=\s*(0x[0-9a-fA-F]+|\d+)[uUlL]*\b", c_s):
                        if int(m_ge.group(1), 0) > 16:
                            return True
                    for m_gt in re.finditer(r"\balpha\s*>\s*(0x[0-9a-fA-F]+|\d+)[uUlL]*\b", c_s):
                        if int(m_gt.group(1), 0) >= 16:
                            return True
                    if re.search(
                        r"\b(?:100[uUlL]*|LYNX_PROFILE_CLAY_STANDARD|LYNX_CLAY_STANDARD)\b",
                        c_s,
                    ) and "==" in c_s and "||" not in cond:
                        return True
            return False

        for slot in clay_slots:
            slot_pat = re.compile(r"(?:\.|->)\s*" + re.escape(slot) + r"\s*\(")
            callers = []
            unreachable_sites = []
            for rel, s_txt in non_clay_kt_prod_files:
                for m_call in slot_pat.finditer(s_txt):
                    enc_conds = _enclosing_if_conds_at(s_txt, m_call.start())
                    if any(_is_unreachable_if_cond(c_str, is_clay101=True) for c_str in enc_conds):
                        unreachable_sites.append(rel)
                    else:
                        callers.append(rel)
                        break
            if not callers:
                detail = (
                    f" (only unreachable guard site(s) in {sorted(set(unreachable_sites))}; active Clay101 SHARED16 requires alpha == 16)"
                    if unreachable_sites
                    else ""
                )
                errors.append(
                    f"Dead ClayKernelTable slot {slot!r}: 0 live non-test production callers in src/{detail}"
                )

    # 7. Verify additive r = 6 Exact-MDS Clay profiles (105 = SHARED16_R6, 106 = FLAT64_R6):
    #    - Public enum + alias declarations in include/lynx/lynx.h
    #    - Active production dispatch in src/wire/lynx_wire.cpp, src/profiles/clay_r6/clay_r6_engine.cpp, src/api/lynx_api.cpp
    #    - 12/12 ClayR6KernelTable slots live (>= 1 non-#if-0 production caller outside clay_r6_kernels*)
    #    - 7/7 ISA tables wired in clay_r6_kernels_dispatch.cpp + 84/84 definitions on disk
    #    - _mm_sfence() enforced in every NT AVX-512 streaming TU (P0-2 permanent lock)
    lynx_wire_act = active_by_rel.get("src/wire/lynx_wire.cpp", "")
    lynx_api_act = active_by_rel.get("src/api/lynx_api.cpp", "")
    clay_r6_engine_act = active_by_rel.get("src/profiles/clay_r6/clay_r6_engine.cpp", "")
    clay_r6_hpp_act = active_by_rel.get("src/profiles/clay_r6/clay_r6_kernels.hpp", "")
    clay_r6_disp_act = active_by_rel.get("src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp", "")

    for pid, canon_sym in sorted(ACTIVE_CLAY_R6_PROFILES.items()):
        if not re.search(r"\b" + re.escape(canon_sym) + r"\s*=\s*" + str(pid) + r"(?:[uUlL]*)\b", lynx_h_act):
            errors.append(f"include/lynx/lynx.h missing active Clay-r6 profile enum {canon_sym} = {pid}")
        if not re.search(r"\b" + re.escape(canon_sym) + r"\b", lynx_wire_act):
            errors.append(f"Active Clay-r6 profile {canon_sym} ({pid}) not dispatched in src/wire/lynx_wire.cpp")
        if not re.search(r"\b" + re.escape(canon_sym) + r"\b", clay_r6_engine_act):
            errors.append(f"Active Clay-r6 profile {canon_sym} ({pid}) not wired in src/profiles/clay_r6/clay_r6_engine.cpp")

    if not lynx_api_act:
        errors.append("src/api/lynx_api.cpp missing")
    else:
        for hook in EXPECTED_CLAY_R6_API_HOOKS:
            if not re.search(r"\b" + re.escape(hook) + r"\s*\(", lynx_api_act):
                errors.append(f"src/api/lynx_api.cpp missing live Clay-r6 C11 API dispatch call {hook}(...)")

    if not clay_r6_hpp_act:
        errors.append("src/profiles/clay_r6/clay_r6_kernels.hpp missing")
    else:
        try:
            clay_r6_slots = _parse_struct_fn_slots(clay_r6_hpp_act, "ClayR6KernelTable")
        except ValueError as exc:
            errors.append(str(exc))
            clay_r6_slots = []

        if not clay_r6_slots:
            errors.append("Parsed 0 function-pointer slots from ClayR6KernelTable")
        elif vfs is None and len(clay_r6_slots) != EXPECTED_CLAY_R6_KT_SLOTS:
            errors.append(
                f"ClayR6KernelTable slot count={len(clay_r6_slots)} != expected {EXPECTED_CLAY_R6_KT_SLOTS}"
            )

        non_clay_r6_kt_prod_files = [
            (rel, txt)
            for rel, txt in active_by_rel.items()
            if rel.startswith("src/")
            and not rel.startswith("src/profiles/clay_r6/clay_r6_kernels")
        ]
        for slot in clay_r6_slots:
            slot_pat = re.compile(r"(?:\.|->)\s*" + re.escape(slot) + r"\s*\(")
            callers = [rel for rel, txt in non_clay_r6_kt_prod_files if slot_pat.search(txt)]
            if not callers:
                errors.append(
                    f"Dead ClayR6KernelTable slot {slot!r}: 0 live non-test production callers in src/ "
                    f"(no active `.{slot}(...)` or `->{slot}(...)` invocation outside clay_r6_kernels*)"
                )

        if not clay_r6_disp_act:
            errors.append("src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp missing")
        else:
            for isa_enum in EXPECTED_CLAY_R6_DISPATCH_ISA_ENUMS:
                if not re.search(r"\b" + re.escape(isa_enum) + r"\b", clay_r6_disp_act):
                    errors.append(
                        f"src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp missing ISA dispatch table for {isa_enum}"
                    )
            for slot in clay_r6_slots:
                if not re.search(r"&\s*clay_r6_" + re.escape(slot) + r"_(?:##\s*[A-Za-z_][A-Za-z0-9_]*|[a-z0-9_]+)", clay_r6_disp_act):
                    errors.append(
                        f"src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp missing function binding for ClayR6KernelTable slot {slot!r}"
                    )
            # Verify exact table instantiations AND exact per-case dispatch return mapping for all 7 ISAs.
            defined_tables: Dict[Tuple[str, str], str] = {}
            for m_tbl in re.finditer(
                r"ClayR6KernelTable\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*LYNX_CLAY_R6_DEFINE_TABLE\s*\(\s*(LYNX_ISA_[A-Z0-9_]+)\s*,\s*([a-z0-9_]+)\s*\)",
                clay_r6_disp_act,
            ):
                defined_tables[(m_tbl.group(2), m_tbl.group(3))] = m_tbl.group(1)
            disp_fns = {n: b for n, _tb, b in _extract_cpp_functions(clay_r6_disp_act)}
            disp_body = disp_fns.get("clay_r6_kernel_table_for_isa", "")
            if not disp_body:
                errors.append(
                    "src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp missing clay_r6_kernel_table_for_isa() definition"
                )
            for isa_sfx, isa_enum in zip(EXPECTED_CLAY_R6_ISAS, EXPECTED_CLAY_R6_DISPATCH_ISA_ENUMS):
                tbl_var = defined_tables.get((isa_enum, isa_sfx))
                if tbl_var is None:
                    errors.append(
                        f"src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp missing table instantiation for ({isa_enum}, {isa_sfx})"
                    )
                elif disp_body:
                    m_case = re.search(
                        r"\bcase\s+" + re.escape(isa_enum) + r"\s*:(.*?)(?=\bcase\b|\bdefault\s*:|\})",
                        disp_body,
                        flags=re.S,
                    )
                    if not m_case:
                        errors.append(
                            f"src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp missing switch branch for {isa_enum}"
                        )
                    else:
                        m_ret = re.search(r"\breturn\s*&\s*([A-Za-z_][A-Za-z0-9_]*)\s*;", m_case.group(1))
                        if not m_ret or m_ret.group(1) != tbl_var:
                            got = m_ret.group(1) if m_ret else "<none>"
                            errors.append(
                                f"src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp wrong table returned for "
                                f"{isa_enum}: got &{got}, expected &{tbl_var}"
                            )

        if clay_r6_slots:
            for isa_sfx in EXPECTED_CLAY_R6_ISAS:
                tu_rel = f"src/profiles/clay_r6/clay_r6_kernels_{isa_sfx}.cpp"
                tu_act = active_by_rel.get(tu_rel)
                if not tu_act:
                    if vfs is None:
                        errors.append(f"{tu_rel} missing")
                    continue
                for slot in clay_r6_slots:
                    fn_sym = f"clay_r6_{slot}_{isa_sfx}"
                    if not _has_active_fn_definition(tu_act, fn_sym):
                        errors.append(
                            f"{tu_rel} missing active kernel definition body {fn_sym}(...) {{ ... }} (forward decl rejected)"
                        )

        for rel, txt in sorted(active_by_rel.items()):
            if not rel.startswith("src/profiles/clay_r6/clay_r6_kernels_") or not rel.endswith(".cpp"):
                continue
            errors.extend(_audit_nt_stream_fences(rel, txt))

    return errors


# ---------------------------------------------------------------------------
# Summary CSV Comparison, Completeness, Incumbent & Tail-Cliff Gate
# ---------------------------------------------------------------------------

def _parse_pos_int_field(row: Dict[str, str], col: str, min_val: int = 1) -> Optional[int]:
    raw = row.get(col, "").strip()
    if not raw or not raw.isascii() or not raw.isdigit():
        return None
    v = int(raw)
    return v if v >= min_val else None


def _parse_float(row: Dict[str, str], col: str) -> Optional[float]:
    raw = row.get(col, "").strip()
    if raw == "":
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def _format_cell_label(row: Dict[str, str], axis_fn: str) -> str:
    return (
        f"{axis_fn.split('_')[0]}|{row.get('geometry')}|s={row.get('s_requested_bytes')}|"
        f"{row.get('codec_id')}:{row.get('adapter_variant')}|{row.get('isa_actual')}|"
        f"T{row.get('threads')}|{row.get('cache_regime')}|{row.get('operation')}|"
        f"{row.get('failure_class')}|{row.get('metric_name')}"
    )


def _validate_row_completeness_and_invariants(
    row: Dict[str, str],
    axis_fn: str,
    side_label: str,
    red_cells: List[str],
) -> bool:
    """Validate structural geometry, observation counts, non-blank primary metrics & invariants on OK rows."""
    if row.get("status") != "OK":
        return True

    lbl = f"[{side_label}] {_format_cell_label(row, axis_fn)}"
    ok = True
    exp_axis = SUMMARY_AXIS_NUM[axis_fn]
    if row.get("axis", "").strip() != exp_axis:
        red_cells.append(f"{lbl} | axis column={row.get('axis')!r} != expected {exp_axis!r}")
        ok = False

    k_v = _parse_pos_int_field(row, "k", 1)
    n_v = _parse_pos_int_field(row, "n", 2)
    s_req = _parse_pos_int_field(row, "s_requested_bytes", 1)
    s_eff = _parse_pos_int_field(row, "s_effective_bytes", 1)
    thr_v = _parse_pos_int_field(row, "threads", 1)
    n_obs = _parse_pos_int_field(row, "n_obs", 1)
    n_blk = _parse_pos_int_field(row, "n_blocks", 1)
    if k_v is None or n_v is None or n_v <= k_v:
        red_cells.append(f"{lbl} | invalid geometry k={row.get('k')!r}, n={row.get('n')!r} (require n > k >= 1)")
        ok = False
    if s_req is None or s_eff is None:
        red_cells.append(
            f"{lbl} | non-positive payload s_requested={row.get('s_requested_bytes')!r}, "
            f"s_effective={row.get('s_effective_bytes')!r}"
        )
        ok = False
    if thr_v is None or n_obs is None or n_blk is None:
        red_cells.append(
            f"{lbl} | invalid threads/observations threads={row.get('threads')!r}, "
            f"n_obs={row.get('n_obs')!r}, n_blocks={row.get('n_blocks')!r}"
        )
        ok = False

    p50_v = _parse_float(row, "p50")
    mean_v = _parse_float(row, "mean")
    min_v = _parse_float(row, "min")
    max_v = _parse_float(row, "max")
    if p50_v is None or p50_v <= 0.0 or mean_v is None or mean_v <= 0.0:
        red_cells.append(f"{lbl} | missing/non-positive p50={row.get('p50')!r} or mean={row.get('mean')!r}")
        ok = False
    if (
        min_v is None
        or max_v is None
        or min_v <= 0.0
        or min_v > max_v + FLOAT_EPS
        or (p50_v is not None and (min_v > p50_v + FLOAT_EPS or p50_v > max_v + FLOAT_EPS))
    ):
        red_cells.append(f"{lbl} | invalid min/p50/max order ({min_v}, {p50_v}, {max_v})")
        ok = False

    # Statistical p99 vs p50 tail-cliff check when p99 is populated (n_obs >= 1000).
    p99_v = _parse_float(row, "p99")
    if p99_v is not None and p50_v is not None and axis_fn in (
        "axis2_rebuild_walltime_summary.csv",
        "axis5_encode_memory_summary.csv",
        "axis7_integrity_summary.csv",
    ):
        if p99_v <= 0.0 or (p50_v / p99_v) + FLOAT_EPS < LOSS_CLIFF_MIN_RATIO:
            red_cells.append(
                f"{lbl} | p99 statistical tail cliff: p50/p99={(p50_v / p99_v) if p99_v else 0.0:.3f} "
                f"< {LOSS_CLIFF_MIN_RATIO:.2f} (p50={p50_v}, p99={p99_v})"
            )
            ok = False

    op = row.get("operation", "")
    variant = row.get("adapter_variant", "")
    is_micro = op in ("repair_xor_micro", "xor_diff_micro") or variant in LYNX_NON_CONTENDER_VARIANTS

    # Additive Profile 105 (SHARED16_R6) & 106 (FLAT64_R6) 5-axis schema/geometry invariants.
    pid_s = row.get("profile_id", "").strip()
    if row.get("codec_id") == "lynx" and (
        pid_s in CLAY_R6_PROFILE_META
        or variant.startswith("lynx_shared16_r6")
        or variant.startswith("lynx_flat64_r6")
    ):
        meta = CLAY_R6_PROFILE_META.get(pid_s)
        if meta is None:
            red_cells.append(
                f"{lbl} | Clay-r6 adapter_variant={variant!r} has invalid profile_id={pid_s!r} (expected '105' or '106')"
            )
            ok = False
        else:
            exp_prefix, k_min, k_max, min_shard_b, align_b = meta
            if not variant.startswith(exp_prefix):
                red_cells.append(
                    f"{lbl} | Clay-r6 profile_id={pid_s} adapter_variant={variant!r} does not start with {exp_prefix!r}"
                )
                ok = False
            if k_v is not None and n_v is not None:
                r_v = n_v - k_v
                if r_v != 6 or k_v < k_min or k_v > k_max:
                    red_cells.append(
                        f"{lbl} | Clay-r6 profile {pid_s} invalid geometry k={k_v}, r={r_v} "
                        f"(require r=6, k in [{k_min}, {k_max}])"
                    )
                    ok = False
            if s_req is not None and (s_req < min_shard_b or (s_req % align_b) != 0):
                red_cells.append(
                    f"{lbl} | Clay-r6 profile {pid_s} invalid s_requested_bytes={s_req} "
                    f"(require >= {min_shard_b} and multiple of {align_b})"
                )
                ok = False

    if axis_fn == "axis1_io_extents_summary.csv":
        for col in (
            "phys_4k_cut_req_ratio_of_means",
            "phys_4k_cut_eff_ratio_of_means",
            "phys_4k_cut_worst_target",
            "phys_4k_cut_mean_of_ratios",
            "logical_cut_ratio_of_means",
        ):
            cv = _parse_float(row, col)
            if cv is None or cv <= 0.0:
                red_cells.append(f"{lbl} | missing/non-positive {col}={row.get(col)!r}")
                ok = False
        ep50 = _parse_pos_int_field(row, "max_helper_extents_p50", 1)
        emax = _parse_pos_int_field(row, "max_helper_extents_max", 1)
        if ep50 is None or emax is None or emax < ep50:
            red_cells.append(
                f"{lbl} | invalid helper extents p50={row.get('max_helper_extents_p50')!r} "
                f"max={row.get('max_helper_extents_max')!r}"
            )
            ok = False

    elif axis_fn == "axis2_rebuild_walltime_summary.csv":
        ev = row.get("evidence_kind", "")
        if ev == "MEASURED":
            kat_tot = _parse_pos_int_field(row, "kat_total_count", 0)
            kat_pass = _parse_pos_int_field(row, "kat_pass_count", 0)
            if is_micro:
                if kat_tot is None or kat_pass != kat_tot:
                    red_cells.append(f"{lbl} | micro KAT mismatch: pass={kat_pass} total={kat_tot}")
                    ok = False
            elif kat_tot is None or kat_tot <= 0 or kat_pass != kat_tot:
                red_cells.append(f"{lbl} | KAT fail: pass={kat_pass} total={kat_tot}")
                ok = False
            gbs = _parse_float(row, "cpu_goodput_target_gbs_p50")
            if gbs is None or gbs <= 0.0:
                red_cells.append(f"{lbl} | missing/non-positive cpu_goodput_target_gbs_p50={row.get('cpu_goodput_target_gbs_p50')!r}")
                ok = False
        elif ev == "DERIVED":
            m25 = _parse_float(row, "nvme_gen4_25g_pipe_ms_p50")
            m100 = _parse_float(row, "nvme_gen5_100g_pipe_ms_p50")
            if (m25 is None or m25 <= 0.0) and (m100 is None or m100 <= 0.0):
                red_cells.append(f"{lbl} | DERIVED row missing positive 25G/100G pipe walltime")
                ok = False
        else:
            red_cells.append(f"{lbl} | unexpected Axis 2 evidence_kind={ev!r}")
            ok = False

    elif axis_fn == "axis4_overwrite_summary.csv":
        bp_mean = _parse_float(row, "parity_sectors_bP_mean")
        bp_max = _parse_float(row, "parity_sectors_bP_max")
        amp_tot = _parse_float(row, "amp_total_parity_mean")
        amp_tch = _parse_float(row, "amp_touched_parity_mean")
        dgbs = _parse_float(row, "delta_goodput_gbs_p50")
        if (
            bp_mean is None or bp_mean < 1.0 - FLOAT_EPS
            or bp_max is None or bp_max + FLOAT_EPS < bp_mean
            or amp_tot is None or amp_tot <= 0.0
            or amp_tch is None or amp_tch <= 0.0
            or dgbs is None or dgbs < 0.0
        ):
            red_cells.append(f"{lbl} | missing/invalid Axis 4 overwrite metrics")
            ok = False

    elif axis_fn == "axis5_encode_memory_summary.csv":
        kat_tot = _parse_pos_int_field(row, "kat_total_count", 0)
        kat_pass = _parse_pos_int_field(row, "kat_pass_count", 0)
        if is_micro:
            if kat_tot is None or kat_pass != kat_tot:
                red_cells.append(f"{lbl} | micro KAT mismatch: pass={kat_pass} total={kat_tot}")
                ok = False
        elif kat_tot is None or kat_tot <= 0 or kat_pass != kat_tot:
            red_cells.append(f"{lbl} | KAT fail: pass={kat_pass} total={kat_tot}")
            ok = False
        egbs = _parse_float(row, "encode_goodput_gbs_p50")
        if egbs is None or egbs <= 0.0:
            red_cells.append(f"{lbl} | missing/non-positive encode_goodput_gbs_p50={row.get('encode_goodput_gbs_p50')!r}")
            ok = False
        if row.get("codec_id") == "lynx":
            hp_alloc = _parse_pos_int_field(row, "hot_path_alloc_max", 0)
            hp_mmap = _parse_pos_int_field(row, "hot_path_mmap_sbrk_max", 0)
            pk_mem = _parse_pos_int_field(row, "peak_live_bytes", 1)
            if hp_alloc != 0 or hp_mmap != 0:
                red_cells.append(f"{lbl} | Hot-path alloc leak: alloc={hp_alloc} mmap={hp_mmap}")
                ok = False
            if pk_mem is None:
                red_cells.append(f"{lbl} | missing/non-positive peak_live_bytes={row.get('peak_live_bytes')!r}")
                ok = False

    elif axis_fn == "axis7_integrity_summary.csv":
        det = _parse_float(row, "detected_frac")
        blind = _parse_float(row, "blind_spot_frac_of_read")
        over = _parse_float(row, "phys_overread_unchecked_bytes_mean")
        mut = _parse_pos_int_field(row, "max_rejected_mutated_bytes", 0)
        rec_raw = row.get("within_radius_recovery_rate", "").strip()
        rec = _parse_float(row, "within_radius_recovery_rate") if rec_raw != "" else None
        if op == "auth_stripe_verify":
            if det is None or abs(det - 0.0) > FLOAT_EPS:
                red_cells.append(f"{lbl} | clean-stripe false positive: detected_frac={det} (expected 0.0)")
                ok = False
        else:
            if det is None or abs(det - 1.0) > FLOAT_EPS:
                red_cells.append(f"{lbl} | vtc_detect drop: detected_frac={det} (expected 1.0)")
                ok = False
        if blind is None or abs(blind) > FLOAT_EPS:
            red_cells.append(f"{lbl} | blind_spot_frac_of_read={blind} (expected 0.0)")
            ok = False
        if over is None or over < 0.0:
            red_cells.append(f"{lbl} | missing/negative phys_overread_unchecked_bytes_mean={row.get('phys_overread_unchecked_bytes_mean')!r}")
            ok = False
        if mut is None or mut != 0:
            red_cells.append(f"{lbl} | max_rejected_mutated_bytes={row.get('max_rejected_mutated_bytes')!r} (expected 0)")
            ok = False
        if rec_raw != "" and (rec is None or abs(rec - 1.0) > FLOAT_EPS):
            red_cells.append(f"{lbl} | within_radius_recovery_rate={rec_raw!r} (expected 1.0)")
            ok = False

    return ok


def _load_summary_csv(
    csv_path: str,
    axis_filename: str,
    errors: List[str],
    label: str,
    vfs: Optional[VirtualFS] = None,
) -> Dict[Tuple[str, ...], Dict[str, str]]:
    expected_cols = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS[axis_filename]
    rows_by_key: Dict[Tuple[str, ...], Dict[str, str]] = {}
    if not _vfs_isfile(csv_path, vfs):
        errors.append(f"[{label}] Missing required summary CSV: {csv_path}")
        return rows_by_key

    txt = _vfs_read_text(csv_path, vfs)
    reader = csv.DictReader(io.StringIO(txt))
    if reader.fieldnames != expected_cols:
        errors.append(
            f"[{label}] Schema mismatch in {axis_filename}: "
            f"got {len(reader.fieldnames or [])} cols, expected {len(expected_cols)}"
        )
        return rows_by_key

    for line_no, row in enumerate(reader, start=2):
        st = row.get("status", "")
        # Both ERROR and SKIPPED are prohibited on published/gated summary matrices (D4GK-P0-01).
        if st in ("ERROR", "SKIPPED"):
            errors.append(
                f"[{label}] {axis_filename}:{line_no} has prohibited status=={st!r} "
                f"(cell={row.get('cell_id')}, variant={row.get('adapter_variant')})"
            )
        elif st not in ("OK", "UNSUPPORTED"):
            errors.append(f"[{label}] {axis_filename}:{line_no} invalid status={st!r}")

        key = tuple(row[c] for c in SUMMARY_MATCH_KEY_COLS)
        if key in rows_by_key:
            errors.append(f"[{label}] {axis_filename}:{line_no} duplicate scenario key {key}")
        else:
            rows_by_key[key] = row

    return rows_by_key


def _compare_matched_row(
    base: Dict[str, str],
    cand: Dict[str, str],
    axis_fn: str,
    max_noise_pct: float,
    red_cells: List[str],
) -> None:
    lbl = _format_cell_label(base, axis_fn)
    keep_frac = 1.0 - (max_noise_pct / 100.0)
    lat_mult = 1.0 + (max_noise_pct / 100.0)

    def chk_zero_tol_upper(col: str, required: bool = True) -> None:
        bv, cv = _parse_float(base, col), _parse_float(cand, col)
        if bv is None:
            if required:
                red_cells.append(f"{lbl} | baseline missing required {col}")
            return
        if cv is None or cv > bv + FLOAT_EPS:
            red_cells.append(f"{lbl} | 0%-tol I/O/invariant {col}: cand={cv} > base={bv}")

    def chk_zero_tol_lower(col: str, required: bool = True) -> None:
        bv, cv = _parse_float(base, col), _parse_float(cand, col)
        if bv is None:
            if required:
                red_cells.append(f"{lbl} | baseline missing required {col}")
            return
        if cv is None or cv + FLOAT_EPS < bv:
            red_cells.append(f"{lbl} | 0%-tol integrity {col}: cand={cv} < base={bv}")

    def chk_goodput(col: str, allow_zero_base: bool = False) -> None:
        bv, cv = _parse_float(base, col), _parse_float(cand, col)
        if bv is None or cv is None:
            red_cells.append(f"{lbl} | missing {col} (base={bv}, cand={cv})")
            return
        if bv == 0.0 and allow_zero_base:
            return
        if bv <= 0.0:
            red_cells.append(f"{lbl} | non-positive baseline {col}={bv}")
            return
        floor = bv * keep_frac
        if cv + 1e-9 < floor:
            pct = (cv - bv) / bv * 100.0
            red_cells.append(
                f"{lbl} | {col} regression {pct:+.2f}%: cand={cv} < floor={floor:.4f} (base={bv:.4f})"
            )

    def chk_strict_latency(col: str, required: bool = True) -> None:
        # Strict multiplicative <= (1 + max_noise_pct / 100) ceiling (0 additive ns floor — D4GK-P1-02).
        bv, cv = _parse_float(base, col), _parse_float(cand, col)
        if bv is None:
            if required:
                red_cells.append(f"{lbl} | baseline missing required latency {col}")
            return
        if bv <= 0.0 or cv is None or cv <= 0.0:
            red_cells.append(f"{lbl} | missing/non-positive latency {col} (base={bv}, cand={cv})")
            return
        ceil_v = bv * lat_mult
        if cv - 1e-9 > ceil_v:
            pct = (cv - bv) / bv * 100.0
            red_cells.append(
                f"{lbl} | {col} latency regression {pct:+.2f}%: cand={cv} > ceil={ceil_v:.3f} (base={bv:.3f})"
            )

    if axis_fn == "axis1_io_extents_summary.csv":
        # Lower-is-better (sector_4k_bytes & helper extent counts): 0% tolerance upper bound (cand <= base).
        for c in (
            "p50",
            "mean",
            "max_helper_extents_p50",
            "max_helper_extents_max",
        ):
            chk_zero_tol_upper(c, required=True)
        # Higher-is-better (RS_bytes / codec_bytes I/O reduction cut ratios): 0% tolerance lower bound (cand >= base).
        for c in (
            "phys_4k_cut_req_ratio_of_means",
            "phys_4k_cut_eff_ratio_of_means",
            "phys_4k_cut_worst_target",
            "phys_4k_cut_mean_of_ratios",
            "logical_cut_ratio_of_means",
        ):
            chk_zero_tol_lower(c, required=True)

    elif axis_fn == "axis2_rebuild_walltime_summary.csv":
        if base.get("evidence_kind") == "MEASURED":
            chk_goodput("cpu_goodput_target_gbs_p50")
            chk_strict_latency("p50", required=True)
        else:
            chk_strict_latency("p50", required=True)
            chk_strict_latency("nvme_gen4_25g_pipe_ms_p50", required=False)
            chk_strict_latency("nvme_gen5_100g_pipe_ms_p50", required=False)

    elif axis_fn == "axis4_overwrite_summary.csv":
        for c in (
            "p50",
            "parity_sectors_bP_mean",
            "parity_sectors_bP_max",
            "amp_total_parity_mean",
            "amp_touched_parity_mean",
        ):
            chk_zero_tol_upper(c, required=True)
        chk_goodput("delta_goodput_gbs_p50", allow_zero_base=True)

    elif axis_fn == "axis5_encode_memory_summary.csv":
        chk_goodput("encode_goodput_gbs_p50")
        chk_strict_latency("p50", required=True)
        if base.get("codec_id") == "lynx":
            bv_mem, cv_mem = _parse_float(base, "peak_live_bytes"), _parse_float(cand, "peak_live_bytes")
            if bv_mem is None or bv_mem <= 0.0 or cv_mem is None:
                red_cells.append(f"{lbl} | missing peak_live_bytes (base={bv_mem}, cand={cv_mem})")
            else:
                mem_ceil = bv_mem * lat_mult
                if cv_mem > mem_ceil + FLOAT_EPS:
                    red_cells.append(
                        f"{lbl} | peak_live_bytes regression: cand={cv_mem} > ceil={mem_ceil:.0f} (base={bv_mem:.0f})"
                    )

    elif axis_fn == "axis7_integrity_summary.csv":
        if base.get("operation") == "auth_stripe_verify":
            chk_zero_tol_upper("detected_frac", required=True)
        else:
            chk_zero_tol_lower("detected_frac", required=True)
        chk_zero_tol_lower("within_radius_recovery_rate", required=False)
        chk_zero_tol_upper("blind_spot_frac_of_read", required=True)
        chk_zero_tol_upper("phys_overread_unchecked_bytes_mean", required=True)
        chk_zero_tol_upper("max_rejected_mutated_bytes", required=True)
        chk_strict_latency("p50", required=True)


def _extract_loss_tier(
    row: Dict[str, str],
    axis_fn: str,
    red_cells: List[str],
) -> Optional[Tuple[int, Tuple[str, ...]]]:
    """Detect explicit loss tier (e.g. L10 / L50 / L99) across full 21-col SUMMARY_MATCH_KEY_COLS (D6-P0-02)."""
    found_pct: Optional[int] = None
    norm_vals: List[str] = []
    for col in SUMMARY_MATCH_KEY_COLS:
        val = row.get(col, "")
        if col in ("failure_class", "operation", "cell_id", "model_id", "layout_id"):
            matches = [int(x) for x in LOSS_TIER_RE.findall(val)]
            if matches:
                if len(set(matches)) > 1 or (found_pct is not None and matches[0] != found_pct):
                    red_cells.append(
                        f"{_format_cell_label(row, axis_fn)} | Ambiguous conflicting loss-tier tags in scenario key"
                    )
                if found_pct is None:
                    found_pct = matches[0]
                val = LOSS_TIER_RE.sub("LOSS_TIER", val)
        norm_vals.append(val)
    if found_pct is None:
        return None
    return found_pct, tuple(norm_vals)


def _check_cross_loss_cliffs(
    ok_rows: Iterable[Dict[str, str]],
    axis_fn: str,
    red_cells: List[str],
) -> None:
    """Enforce L99 >= 0.70 * L10 across any loss-rate sweep rows without order sensitivity (D5-P0-03 & D6-P0-02)."""
    by_group: Dict[Tuple[str, ...], Dict[int, List[Dict[str, str]]]] = {}
    for row in ok_rows:
        tier = _extract_loss_tier(row, axis_fn, red_cells)
        if tier is None:
            continue
        pct, gkey = tier
        bucket = by_group.setdefault(gkey, {}).setdefault(pct, [])
        if bucket:
            red_cells.append(
                f"{_format_cell_label(row, axis_fn)} | Ambiguous duplicate loss-tier L{pct} collision in loss group"
            )
        bucket.append(row)

    gbs_col = {
        "axis2_rebuild_walltime_summary.csv": "cpu_goodput_target_gbs_p50",
        "axis4_overwrite_summary.csv": "delta_goodput_gbs_p50",
        "axis5_encode_memory_summary.csv": "encode_goodput_gbs_p50",
    }.get(axis_fn)

    for _gkey, tiers in by_group.items():
        low_pcts = sorted(p for p in tiers if p <= 15)
        high_pcts = sorted(p for p in tiers if p >= 90)
        if not low_pcts or not high_pcts:
            continue
        for p_lo in low_pcts:
            for p_hi in high_pcts:
                for r_lo in tiers[p_lo]:
                    for r_hi in tiers[p_hi]:
                        lbl = _format_cell_label(r_hi, axis_fn)
                        if gbs_col is not None:
                            g_lo = _parse_float(r_lo, gbs_col)
                            g_hi = _parse_float(r_hi, gbs_col)
                            if g_lo is not None and g_lo > 0.0 and g_hi is not None:
                                ratio = g_hi / g_lo
                                if ratio + FLOAT_EPS < LOSS_CLIFF_MIN_RATIO:
                                    red_cells.append(
                                        f"{lbl} | L{p_lo}->L{p_hi} tail/loss cliff on {gbs_col}: "
                                        f"L{p_hi}={g_hi:.4f} / L{p_lo}={g_lo:.4f} = {ratio:.3f}x < {LOSS_CLIFF_MIN_RATIO:.2f}x"
                                    )
                        else:
                            t_lo = _parse_float(r_lo, "p50")
                            t_hi = _parse_float(r_hi, "p50")
                            if t_lo is not None and t_lo > 0.0 and t_hi is not None and t_hi > 0.0:
                                ratio = t_lo / t_hi
                                if ratio + FLOAT_EPS < LOSS_CLIFF_MIN_RATIO:
                                    red_cells.append(
                                        f"{lbl} | L{p_lo}->L{p_hi} latency cliff on p50: "
                                        f"L{p_lo}/L{p_hi} = {ratio:.3f}x < {LOSS_CLIFF_MIN_RATIO:.2f}x"
                                    )


def _check_new_engine_vs_incumbents(
    crow: Dict[str, str],
    axis_fn: str,
    incumbent_pool: List[Dict[str, str]],
    baseline_fallback_pool: List[Dict[str, str]],
    red_cells: List[str],
    *,
    allow_unanchored_new_op: bool = False,
) -> None:
    """Enforce >= 1.00x max(incumbents) on candidate-only new engines/contenders (D4GK-P0-02).

    Strict matching on (geometry, s_requested_bytes, threads, cache_regime, failure_class, evidence_kind,
    operation, metric_name, model_id) prevents any warm-vs-cold cross-regime re-pairing, and incumbent_pool
    is strictly restricted to baseline-anchored codecs so a candidate-only engine can never match itself.
    """
    lbl = _format_cell_label(crow, axis_fn)

    geom = crow.get("geometry", "")
    s_req = crow.get("s_requested_bytes", "")
    threads = crow.get("threads", "")
    creg = crow.get("cache_regime", "")
    fcls = crow.get("failure_class", "")
    ev = crow.get("evidence_kind", "")
    op = crow.get("operation", "")
    mname = crow.get("metric_name", "")
    mid = crow.get("model_id", "")

    s_req_i = _parse_pos_int_field(crow, "s_requested_bytes", 1)
    threads_i = _parse_pos_int_field(crow, "threads", 1)

    def _same_num_or_str(r: Dict[str, str], col: str, raw_val: str, int_val: Optional[int]) -> bool:
        if int_val is not None:
            r_int = _parse_pos_int_field(r, col, 1)
            if r_int is not None:
                return r_int == int_val
        return r.get(col) == raw_val

    def _exact_cell_filter(pool: List[Dict[str, str]]) -> List[Dict[str, str]]:
        return [
            r for r in pool
            if r.get("geometry") == geom
            and _same_num_or_str(r, "s_requested_bytes", s_req, s_req_i)
            and _same_num_or_str(r, "threads", threads, threads_i)
            and r.get("cache_regime") == creg
            and r.get("failure_class") == fcls
            and r.get("evidence_kind") == ev
            and r.get("operation") == op
            and r.get("metric_name") == mname
            and r.get("model_id") == mid
        ]

    matches = _exact_cell_filter(incumbent_pool)
    if not matches:
        # On Lynx-only LRC geometries, VTC authenticated heal operations (e.g. heal_auth_ec), or Axes 4/7
        # where no external library row exists, compare against baseline-anchored OK rows matching exact
        # (operation, metric_name, model_id) on the same cell (D5-P1-01).
        matches = _exact_cell_filter(baseline_fallback_pool)
    if not matches:
        if allow_unanchored_new_op:
            return
        red_cells.append(
            f"{lbl} | New candidate-only engine {crow.get('adapter_variant')!r} has 0 baseline incumbent reference rows "
            f"for ({geom}, s={s_req}, T{threads}, {creg}, {op}, {fcls}, {ev}, {mname}, model={mid!r})"
        )
        return

    if axis_fn == "axis1_io_extents_summary.csv":
        c_cut = _parse_float(crow, "phys_4k_cut_req_ratio_of_means")
        inc_cuts = [
            v for v in (_parse_float(r, "phys_4k_cut_req_ratio_of_means") for r in matches)
            if v is not None and v > 0.0
        ]
        c_p50 = _parse_float(crow, "p50")
        inc_p50s = [
            v for v in (_parse_float(r, "p50") for r in matches)
            if v is not None and v > 0.0
        ]
        if c_cut is None or not inc_cuts or c_p50 is None or not inc_p50s:
            red_cells.append(f"{lbl} | New engine missing Axis 1 4k_cut/p50 incumbent comparison")
            return
        best_inc_cut = max(inc_cuts)
        if c_cut + FLOAT_EPS < best_inc_cut:
            red_cells.append(
                f"{lbl} | New engine 4k_cut {c_cut:.4f} < 1.00x max(incumbents) {best_inc_cut:.4f} "
                f"({c_cut / best_inc_cut:.3f}x)"
            )
        best_inc_p50 = min(inc_p50s)
        if c_p50 > best_inc_p50 + FLOAT_EPS:
            red_cells.append(
                f"{lbl} | New engine Axis 1 p50={c_p50:.1f} > min(incumbents)={best_inc_p50:.1f} (< 1.00x incumbent)"
            )

    elif axis_fn == "axis2_rebuild_walltime_summary.csv":
        if ev == "MEASURED":
            c_gbs = _parse_float(crow, "cpu_goodput_target_gbs_p50")
            inc_gbs = [
                v for v in (_parse_float(r, "cpu_goodput_target_gbs_p50") for r in matches)
                if v is not None and v > 0.0
            ]
            if c_gbs is None or not inc_gbs:
                red_cells.append(f"{lbl} | New engine missing Axis 2 goodput incumbent comparison")
                return
            max_inc = max(inc_gbs)
            if c_gbs + 1e-9 < max_inc:
                red_cells.append(
                    f"{lbl} | New engine cpu_goodput_target_gbs_p50={c_gbs:.4f} < 1.00x max(incumbents)={max_inc:.4f} "
                    f"({c_gbs / max_inc:.3f}x)"
                )
        else:
            c_lat = _parse_float(crow, "p50")
            inc_lats = [v for v in (_parse_float(r, "p50") for r in matches) if v is not None and v > 0.0]
            if c_lat is None or not inc_lats:
                red_cells.append(f"{lbl} | New engine missing Axis 2 DERIVED latency incumbent comparison")
                return
            min_inc_lat = min(inc_lats)
            if c_lat - 1e-9 > min_inc_lat:
                red_cells.append(
                    f"{lbl} | New engine DERIVED p50={c_lat:.3f} > min(incumbents)={min_inc_lat:.3f} (< 1.00x incumbent)"
                )

    elif axis_fn == "axis4_overwrite_summary.csv":
        c_gbs = _parse_float(crow, "delta_goodput_gbs_p50")
        inc_gbs = [
            v for v in (_parse_float(r, "delta_goodput_gbs_p50") for r in matches)
            if v is not None and v > 0.0
        ]
        if c_gbs is None or not inc_gbs:
            red_cells.append(f"{lbl} | New engine missing Axis 4 delta_goodput incumbent comparison")
            return
        max_inc = max(inc_gbs)
        if c_gbs + 1e-9 < max_inc:
            red_cells.append(
                f"{lbl} | New engine delta_goodput_gbs_p50={c_gbs:.4f} < 1.00x max(incumbents)={max_inc:.4f} "
                f"({c_gbs / max_inc:.3f}x)"
            )

    elif axis_fn == "axis5_encode_memory_summary.csv":
        c_gbs = _parse_float(crow, "encode_goodput_gbs_p50")
        inc_gbs = [
            v for v in (_parse_float(r, "encode_goodput_gbs_p50") for r in matches)
            if v is not None and v > 0.0
        ]
        if c_gbs is None or not inc_gbs:
            red_cells.append(f"{lbl} | New engine missing Axis 5 encode goodput incumbent comparison")
            return
        max_inc = max(inc_gbs)
        if c_gbs + 1e-9 < max_inc:
            red_cells.append(
                f"{lbl} | New engine encode_goodput_gbs_p50={c_gbs:.4f} < 1.00x max(incumbents)={max_inc:.4f} "
                f"({c_gbs / max_inc:.3f}x)"
            )

    elif axis_fn == "axis7_integrity_summary.csv":
        c_lat = _parse_float(crow, "p50")
        inc_lats = [v for v in (_parse_float(r, "p50") for r in matches) if v is not None and v > 0.0]
        if c_lat is None or not inc_lats:
            red_cells.append(f"{lbl} | New engine missing Axis 7 p50 incumbent comparison")
            return
        min_inc_lat = min(inc_lats)
        if c_lat - 1e-9 > min_inc_lat:
            red_cells.append(
                f"{lbl} | New engine Axis 7 p50={c_lat:.3f} > min(incumbents)={min_inc_lat:.3f} (< 1.00x incumbent)"
            )


def _is_archived_arena_row(row: Dict[str, str]) -> bool:
    return row.get("codec_id") == "lynx" and row.get("adapter_variant", "") in ARCHIVED_ARENA_VARIANTS


def _upgrade_scalar_ref_key(key: Tuple[str, ...]) -> Optional[Tuple[str, ...]]:
    """One-way ratchet mapping SCALAR_REF -> ISAL_AUTO strictly for upgraded non-Lynx competitors."""
    if (
        key[_KEY_IDX_CODEC_ID] in UPGRADED_ISAL_COMPETITOR_CODECS
        and key[_KEY_IDX_ISA_ACTUAL] == "SCALAR_REF"
    ):
        return key[:_KEY_IDX_ISA_ACTUAL] + ("ISAL_AUTO",) + key[_KEY_IDX_ISA_ACTUAL + 1:]
    return None


def _downgrade_isal_auto_key(key: Tuple[str, ...]) -> Optional[Tuple[str, ...]]:
    """Reverse lookup helper used ONLY to locate a legacy SCALAR_REF baseline for an ISAL_AUTO candidate."""
    if (
        key[_KEY_IDX_CODEC_ID] in UPGRADED_ISAL_COMPETITOR_CODECS
        and key[_KEY_IDX_ISA_ACTUAL] == "ISAL_AUTO"
    ):
        return key[:_KEY_IDX_ISA_ACTUAL] + ("SCALAR_REF",) + key[_KEY_IDX_ISA_ACTUAL + 1:]
    return None


def _has_exact_unified_rs_replacement(
    axis_fn: str,
    status: str,
    key: Tuple[str, ...],
    summary_axis_rows: Dict[Tuple[str, ...], Dict[str, str]],
    has_rs_dir: bool,
) -> bool:
    """
    True iff:
      1. `has_rs_dir` is False (UNIFIED summary/ inventory ONLY — split inventories NEVER exempt stubs),
      2. `axis_fn == "axis5_encode_memory_summary.csv"` and `status == "UNSUPPORTED"`,
      3. `key` is strictly one of the exact 3 superseded 21-column legacy NONE/UNSUPPORTED stub keys, AND
      4. `summary_axis_rows` (summary/ itself) contains the exact explicitly mapped live 21-column OK
         replacement row (all 20 non-ISA key columns identical + live SIMD isa_actual, strictly rejecting
         SCALAR/SCALAR_REF/NONE or mutated profile_id/layout_id/cell_id/k/n/baseline_config_id).
    """
    if has_rs_dir or axis_fn != "axis5_encode_memory_summary.csv" or status != "UNSUPPORTED":
        return False
    expected = LEGACY_RS_UNSUPPORTED_STUB_REPLACEMENTS.get(key)
    if expected is None:
        return False
    exp_non_isa_sig, exp_live_isas = expected
    return any(
        r.get("status") == "OK"
        and r.get("isa_actual", "") in exp_live_isas
        and tuple(r.get(c, "") for c in _NON_ISA_MATCH_KEY_COLS) == exp_non_isa_sig
        for r in summary_axis_rows.values()
    )


def _is_additive_isal_derived_companion(
    row: Dict[str, str],
    axis_fn: str,
    cand_axis_rows: Dict[Tuple[str, ...], Dict[str, str]],
    allowed_codecs: Optional[FrozenSet[str]] = None,
    required_measured_keys: Optional[Set[Tuple[str, ...]]] = None,
) -> bool:
    """
    Allow additive Axis-2 DERIVED model row emitted alongside an ISAL_AUTO MEASURED competitor row
    ONLY when ALL 18 non-(evidence_kind, model_id, metric_name) identity columns (including
    s_effective_bytes, cell_id, k, n, profile_id, layout_id, isa_requested, baseline_config_id)
    match an OK MEASURED total_cpu_ns companion row identically (and when `required_measured_keys`
    is supplied, that MEASURED companion MUST itself be an anchored/matched baseline key).
    """
    if axis_fn != "axis2_rebuild_walltime_summary.csv":
        return False
    codecs = UPGRADED_ISAL_COMPETITOR_CODECS if allowed_codecs is None else allowed_codecs
    if (
        row.get("codec_id", "") not in codecs
        or row.get("isa_actual") != "ISAL_AUTO"
        or row.get("evidence_kind") != "DERIVED"
        or row.get("model_id") != "nvme_gen4_25g_star"
        or row.get("metric_name") != "model_wall_pipe_us"
    ):
        return False
    target_sig = tuple(row.get(c, "") for c in _DERIVED_COMPANION_EXACT_COLS)
    return any(
        (required_measured_keys is None or r_key in required_measured_keys)
        and r.get("status") == "OK"
        and r.get("evidence_kind") == "MEASURED"
        and r.get("model_id", "") == ""
        and r.get("metric_name") == "total_cpu_ns"
        and tuple(r.get(c, "") for c in _DERIVED_COMPANION_EXACT_COLS) == target_sig
        for r_key, r in cand_axis_rows.items()
    )


def _validate_additive_ceph_lrc_row(
    crow: Dict[str, str],
    axis_fn: str,
    anchored_geoms: Set[str],
    cand_axis_rows: Dict[Tuple[str, ...], Dict[str, str]],
    baseline_ok_rows: List[Dict[str, str]],
    red_cells: List[str],
) -> bool:
    """
    Validate an additive ceph_lrc competitor reference row.
    Applies the strict 3-geometry measured suite allowlist {(12,2,2), (16,2,4), (32,4,4)} to ALL
    ceph_lrc rows (including non-ISA-L SCALAR_REF), enforces canonical single-thread/payload tiers,
    normalizes numeric threads/payload keys during peer lookup, and fails closed if peer_gbs is empty.
    Returns True iff the row is terminally handled (accepted or rejected into `red_cells`);
    returns False only when non-ceph_lrc OR non-ISAL_AUTO ceph_lrc on an allowed anchored geometry
    falls back to standard new-engine incumbent enforcement.
    """
    if crow.get("codec_id", "") != "ceph_lrc":
        return False
    lbl = _format_cell_label(crow, axis_fn)

    geom = crow.get("geometry", "")
    k_s = crow.get("k", "")
    n_s = crow.get("n", "")
    k_i = _parse_pos_int_field(crow, "k", 1)
    n_i = _parse_pos_int_field(crow, "n", 2)
    if (
        k_i is None
        or n_i is None
        or k_s != str(k_i)
        or n_s != str(n_i)
        or (geom, k_s, n_s) not in ALLOWED_CEPH_LRC_GEOMS
    ):
        red_cells.append(
            f"{lbl} | Additive ceph_lrc geometry ({geom}, k={k_s}, n={n_s}) outside allowed "
            f"lynx_bench_ceph_lrc.hpp set {sorted(g[0] for g in ALLOWED_CEPH_LRC_GEOMS)}"
        )
        return True
    if geom not in anchored_geoms:
        red_cells.append(
            f"{lbl} | Additive ceph_lrc geometry {geom!r} is not anchored in baseline on {axis_fn}"
        )
        return True

    c_pair = (crow.get("codec_id", ""), crow.get("adapter_variant", ""))
    if c_pair not in ALLOWED_ADDITIVE_COMPETITOR_VARIANTS or crow.get("isa_actual") != "ISAL_AUTO":
        # Non-ISAL_AUTO ceph_lrc on an allowed anchored geometry is NOT exempted;
        # fall back to standard new-engine incumbent enforcement.
        return False

    s_req = crow.get("s_requested_bytes", "")
    s_eff = crow.get("s_effective_bytes", "")
    thr = crow.get("threads", "")
    s_req_i = _parse_pos_int_field(crow, "s_requested_bytes", 1)
    s_eff_i = _parse_pos_int_field(crow, "s_effective_bytes", 1)
    thr_i = _parse_pos_int_field(crow, "threads", 1)

    if (
        s_req_i is None
        or s_eff_i is None
        or s_req != str(s_req_i)
        or s_eff != str(s_eff_i)
        or s_req_i != s_eff_i
        or s_req_i not in ALLOWED_CEPH_LRC_S_BYTES
    ):
        red_cells.append(
            f"{lbl} | Additive ceph_lrc invalid/non-canonical payload "
            f"(s_requested_bytes={s_req!r}, s_effective_bytes={s_eff!r}, allowed={sorted(ALLOWED_CEPH_LRC_S_BYTES)})"
        )
        return True
    if thr_i != 1 or thr != "1":
        red_cells.append(
            f"{lbl} | Additive ceph_lrc invalid/non-canonical threads={thr!r} (adapter emits canonical '1' only)"
        )
        return True

    op = crow.get("operation", "")
    fcls = crow.get("failure_class", "")
    ev = crow.get("evidence_kind", "")
    mname = crow.get("metric_name", "")
    creg = crow.get("cache_regime", "")

    def _collect_ceph_peer_gbs(metric_col: str) -> List[float]:
        # Strict same-regime peer lookup ONLY (AGENTS.md §3.4 forbids warm-vs-cold cross-regime re-pairing).
        out: List[float] = []
        for r in baseline_ok_rows:
            if (
                r.get("geometry") == geom
                and _parse_pos_int_field(r, "s_requested_bytes", 1) == s_req_i
                and _parse_pos_int_field(r, "threads", 1) == thr_i
                and r.get("cache_regime") == creg
                and r.get("operation") == op
                and r.get("failure_class") == fcls
                and r.get("evidence_kind") == "MEASURED"
                and r.get("metric_name") == mname
            ):
                v = _parse_float(r, metric_col)
                if v is not None and v > 0.0:
                    out.append(v)
        return out

    if axis_fn == "axis1_io_extents_summary.csv":
        if creg != "io_geometry" or op != "repair_io" or fcls != "single" or ev != "MEASURED" or mname != "sector_4k_bytes":
            red_cells.append(
                f"{lbl} | Additive ceph_lrc invalid Axis-1 scenario "
                f"(cache={creg!r}, op={op!r}, fc={fcls!r}, ev={ev!r}, metric={mname!r})"
            )
            return True
        ext_p50 = _parse_float(crow, "max_helper_extents_p50")
        if ext_p50 is None or abs(ext_p50 - 1.0) > FLOAT_EPS:
            red_cells.append(
                f"{lbl} | Additive ceph_lrc Axis-1 max_helper_extents_p50={crow.get('max_helper_extents_p50')!r} != 1"
            )
        return True

    if axis_fn == "axis2_rebuild_walltime_summary.csv":
        if op != "repair_single" or fcls != "single" or creg not in ("warm_cache", "cold_dram"):
            red_cells.append(
                f"{lbl} | Additive ceph_lrc invalid Axis-2 scenario (op={op!r}, fc={fcls!r}, cache={creg!r})"
            )
            return True
        if ev == "DERIVED":
            if not _is_additive_isal_derived_companion(
                crow, axis_fn, cand_axis_rows, allowed_codecs=frozenset({"ceph_lrc"})
            ):
                red_cells.append(
                    f"{lbl} | Additive ceph_lrc Axis-2 DERIVED row missing exact 18-col MEASURED companion"
                )
            return True
        if ev != "MEASURED" or mname != "total_cpu_ns" or crow.get("model_id", "") != "":
            red_cells.append(
                f"{lbl} | Additive ceph_lrc invalid Axis-2 MEASURED fields (ev={ev!r}, metric={mname!r}, model={crow.get('model_id')!r})"
            )
            return True
        c_gbs = _parse_float(crow, "cpu_goodput_target_gbs_p50")
        if c_gbs is None or c_gbs < CEPH_LRC_ISAL_MIN_AXIS2_GBS:
            red_cells.append(
                f"{lbl} | Additive ceph_lrc ISAL_AUTO cpu_goodput_target_gbs_p50={c_gbs} "
                f"< minimum sane 512-bit ISA-L floor {CEPH_LRC_ISAL_MIN_AXIS2_GBS:.1f} GB/s"
            )
            return True
        peer_gbs = _collect_ceph_peer_gbs("cpu_goodput_target_gbs_p50")
        if not peer_gbs:
            red_cells.append(
                f"{lbl} | Additive ceph_lrc ISAL_AUTO has 0 matching baseline peers "
                f"for ({geom}, s={s_req_i}, T{thr_i}, {creg}, {op})"
            )
            return True
        max_peer = max(peer_gbs)
        if c_gbs + 1e-9 < CEPH_LRC_ISAL_MIN_PEER_RATIO * max_peer:
            red_cells.append(
                f"{lbl} | Additive ceph_lrc ISAL_AUTO cpu_goodput_target_gbs_p50={c_gbs:.4f} "
                f"< {CEPH_LRC_ISAL_MIN_PEER_RATIO:.2f}x baseline peer {max_peer:.4f} ({c_gbs / max_peer:.3f}x)"
            )
        return True

    if axis_fn == "axis5_encode_memory_summary.csv":
        if op != "encode" or fcls != "encode" or ev != "MEASURED" or mname != "encode_ns" or creg not in ("warm_cache", "cold_dram"):
            red_cells.append(
                f"{lbl} | Additive ceph_lrc invalid Axis-5 scenario (op={op!r}, fc={fcls!r}, ev={ev!r}, metric={mname!r})"
            )
            return True
        c_gbs = _parse_float(crow, "encode_goodput_gbs_p50")
        if c_gbs is None or c_gbs < CEPH_LRC_ISAL_MIN_AXIS5_GBS:
            red_cells.append(
                f"{lbl} | Additive ceph_lrc ISAL_AUTO encode_goodput_gbs_p50={c_gbs} "
                f"< minimum sane 512-bit ISA-L floor {CEPH_LRC_ISAL_MIN_AXIS5_GBS:.1f} GB/s"
            )
            return True
        peer_gbs = _collect_ceph_peer_gbs("encode_goodput_gbs_p50")
        if not peer_gbs:
            red_cells.append(
                f"{lbl} | Additive ceph_lrc ISAL_AUTO has 0 matching baseline peers "
                f"for ({geom}, s={s_req_i}, T{thr_i}, {creg}, {op})"
            )
            return True
        max_peer = max(peer_gbs)
        if c_gbs + 1e-9 < CEPH_LRC_ISAL_MIN_PEER_RATIO * max_peer:
            red_cells.append(
                f"{lbl} | Additive ceph_lrc ISAL_AUTO encode_goodput_gbs_p50={c_gbs:.4f} "
                f"< {CEPH_LRC_ISAL_MIN_PEER_RATIO:.2f}x baseline peer {max_peer:.4f} ({c_gbs / max_peer:.3f}x)"
            )
        return True

    red_cells.append(f"{lbl} | Additive ceph_lrc prohibited on {axis_fn}")
    return True


def _get_pinned_main_scenarios() -> List[Tuple[str, ...]]:
    global _CACHED_PINNED_MAIN_SCENARIOS
    if _CACHED_PINNED_MAIN_SCENARIOS is not None:
        return _CACHED_PINNED_MAIN_SCENARIOS
    raw = zlib.decompress(base64.b85decode(PINNED_MAIN_SCENARIOS_B85.replace("\n", "").strip()))
    obj = json.loads(raw.decode("utf-8"))
    vocabs: List[List[str]] = obj["v"]
    cols_idx: List[List[int]] = obj["c"]
    nrows = len(cols_idx[0])
    ncols = len(vocabs)
    cid_col = 3 + SUMMARY_MATCH_KEY_COLS.index("codec_id")
    av_col = 3 + SUMMARY_MATCH_KEY_COLS.index("adapter_variant")
    rows = []
    for i in range(nrows):
        tup = tuple(vocabs[j][cols_idx[j][i]] for j in range(ncols))
        if tup[cid_col] == "lynx" and tup[av_col] in ARCHIVED_ARENA_VARIANTS:
            continue
        rows.append(tup)
    _CACHED_PINNED_MAIN_SCENARIOS = rows
    return rows


def _verify_provenance_manifest(
    root_norm: str,
    side_label: str,
    errors: List[str],
    vfs: Optional[VirtualFS],
) -> bool:
    manifest_p = f"{root_norm}/provenance_manifest.json"
    if not _vfs_isfile(manifest_p, vfs):
        return False
    try:
        mobj = json.loads(_vfs_read_text(manifest_p, vfs))
        for ex in mobj.get("executions", []):
            if isinstance(ex, dict) and ex.get("contaminated") is True:
                errors.append(
                    f"[{side_label}] provenance_manifest.json execution {ex.get('binary')!r} contaminated==true"
                )
        csv_shas = mobj.get("csv_sha256", {})
        if isinstance(csv_shas, dict):
            for rel_csv, exp_sha in sorted(csv_shas.items()):
                if rel_csv.startswith(("summary/", "rs_competitors_summary/")):
                    disk_p = f"{root_norm}/{rel_csv}"
                    if not _vfs_isfile(disk_p, vfs):
                        errors.append(
                            f"[{side_label}] Missing CSV {rel_csv} referenced by provenance_manifest.json"
                        )
                    else:
                        act_sha = _vfs_sha256(disk_p, vfs)
                        if act_sha != exp_sha:
                            errors.append(
                                f"[{side_label}] SHA-256 mismatch for {rel_csv} vs provenance_manifest.json"
                            )
    except Exception as exc:
        errors.append(f"[{side_label}] Invalid provenance_manifest.json: {exc}")
    return True


def compare_results_dirs(
    baseline_dir: str,
    candidate_dir: str,
    max_noise_pct: float = 5.0,
    vfs: Optional[VirtualFS] = None,
) -> Tuple[List[str], int]:
    """Compare candidate results directory against pinned baseline results directory."""
    errors: List[str] = []
    if not math.isfinite(max_noise_pct) or max_noise_pct < 0.0 or max_noise_pct > MAX_ALLOWED_NOISE_PCT:
        errors.append(
            f"Ratchet violation: --max-noise-pct={max_noise_pct} outside [0.0, {MAX_ALLOWED_NOISE_PCT}] "
            "(AGENTS.md Section 3 forbids loosening the 5% noise band without user sign-off)"
        )
        return errors, 0

    base_norm = _norm_p(baseline_dir).rstrip("/")
    cand_norm = _norm_p(candidate_dir).rstrip("/")

    # Verify provenance_manifest.json on BOTH baseline and candidate when present (D5-P0-01).
    has_base_manifest = _verify_provenance_manifest(base_norm, "baseline", errors, vfs)
    has_cand_manifest = _verify_provenance_manifest(cand_norm, "candidate", errors, vfs)
    if has_base_manifest and not has_cand_manifest:
        errors.append("[candidate] Missing provenance_manifest.json present in baseline")

    # summary/ is ALWAYS mandatory on BOTH sides. rs_competitors_summary/ is mandatory whenever present on disk
    # (preserving D5-P0-01 partial-deletion detection); if absent, the side MUST be a unified summary/ run
    # containing live OK rows for all 3 external RS competitors (cheetah_rs_ec, isal_rs, leopard2).
    has_base_rs_dir = _vfs_isdir(f"{base_norm}/rs_competitors_summary", vfs)
    has_cand_rs_dir = _vfs_isdir(f"{cand_norm}/rs_competitors_summary", vfs)

    base_summary_tables: Dict[str, Dict[Tuple[str, ...], Dict[str, str]]] = {}
    cand_summary_tables: Dict[str, Dict[Tuple[str, ...], Dict[str, str]]] = {}
    base_rs_tables: Dict[str, Dict[Tuple[str, ...], Dict[str, str]]] = {}
    cand_rs_tables: Dict[str, Dict[Tuple[str, ...], Dict[str, str]]] = {}
    base_merged: Dict[str, Dict[Tuple[str, ...], Dict[str, str]]] = {}
    cand_merged: Dict[str, Dict[Tuple[str, ...], Dict[str, str]]] = {}
    known_baseline_variants: Set[Tuple[str, str]] = set()
    incumbents_by_axis: Dict[str, List[Dict[str, str]]] = {fn: [] for fn in SUMMARY_AXIS_TAIL_COLS}
    baseline_ok_by_axis: Dict[str, List[Dict[str, str]]] = {fn: [] for fn in SUMMARY_AXIS_TAIL_COLS}

    def _merge_side_axis(
        side_label: str,
        axis_fn: str,
        sum_rows: Dict[Tuple[str, ...], Dict[str, str]],
        rs_rows: Dict[Tuple[str, ...], Dict[str, str]],
    ) -> Dict[Tuple[str, ...], Dict[str, str]]:
        merged = dict(sum_rows)
        for k_rs, r_rs in rs_rows.items():
            if r_rs.get("codec_id") == "lynx":
                errors.append(
                    f"[{side_label}/rs_competitors_summary/{axis_fn}] Lynx row prohibited outside summary/: "
                    f"{_format_cell_label(r_rs, axis_fn)}"
                )
            elif k_rs in merged:
                errors.append(
                    f"[{side_label}/{axis_fn}] Duplicate scenario key across summary/ and rs_competitors_summary/: {k_rs}"
                )
            else:
                merged[k_rs] = r_rs
        return merged

    for axis_fn in sorted(SUMMARY_AXIS_TAIL_COLS.keys()):
        b_sum_rows = _load_summary_csv(
            f"{base_norm}/summary/{axis_fn}", axis_fn, errors, "baseline/summary", vfs=vfs
        )
        c_sum_rows = _load_summary_csv(
            f"{cand_norm}/summary/{axis_fn}", axis_fn, errors, "candidate/summary", vfs=vfs
        )
        b_rs_rows = (
            _load_summary_csv(
                f"{base_norm}/rs_competitors_summary/{axis_fn}",
                axis_fn,
                errors,
                "baseline/rs_competitors_summary",
                vfs=vfs,
            )
            if has_base_rs_dir
            else {}
        )
        c_rs_rows = (
            _load_summary_csv(
                f"{cand_norm}/rs_competitors_summary/{axis_fn}",
                axis_fn,
                errors,
                "candidate/rs_competitors_summary",
                vfs=vfs,
            )
            if has_cand_rs_dir
            else {}
        )
        base_summary_tables[axis_fn] = b_sum_rows
        cand_summary_tables[axis_fn] = c_sum_rows
        base_rs_tables[axis_fn] = b_rs_rows
        cand_rs_tables[axis_fn] = c_rs_rows
        b_all = _merge_side_axis("baseline", axis_fn, b_sum_rows, b_rs_rows)
        c_all = _merge_side_axis("candidate", axis_fn, c_sum_rows, c_rs_rows)
        base_merged[axis_fn] = b_all
        cand_merged[axis_fn] = c_all
        for r in b_all.values():
            if _is_archived_arena_row(r):
                continue
            if r.get("status") == "OK":
                known_baseline_variants.add((r.get("codec_id", ""), r.get("adapter_variant", "")))
                baseline_ok_by_axis[axis_fn].append(r)
                if r.get("codec_id") != "lynx":
                    incumbents_by_axis[axis_fn].append(r)

    # Independently validate baseline scenario completeness against the full 6,589-row pinned 4-winner +
    # 6-external-competitor scenario inventory (strictly exact on Lynx; supports unified summary/ and
    # one-way SCALAR_REF -> ISAL_AUTO upgrade on upgraded non-Lynx competitors).
    pinned_scenarios = _get_pinned_main_scenarios()
    missing_pinned: List[str] = []
    demoted_pinned: List[str] = []
    pinned_used_base_keys: Dict[str, Set[Tuple[str, ...]]] = {
        fn: set() for fn in SUMMARY_AXIS_TAIL_COLS
    }
    pinned_unmatched: List[Tuple[str, ...]] = []
    # Pass 1: exact pinned key matches first (consumes matched baseline keys strictly 1-to-1).
    for item in pinned_scenarios:
        p_sub, p_axis_fn, p_status = item[0], item[1], item[2]
        p_key = item[3:]
        if p_key[_KEY_IDX_CODEC_ID] == "lynx":
            brow = base_summary_tables.get(p_axis_fn, {}).get(p_key)
        else:
            brow = base_merged.get(p_axis_fn, {}).get(p_key)
        if brow is not None:
            pinned_used_base_keys[p_axis_fn].add(p_key)
            if p_status == "OK" and brow.get("status") != "OK":
                demoted_pinned.append(
                    f"{p_sub}/{p_axis_fn}:{p_key[1]}:{p_key[7]}:{p_key[8]}:{p_key[15]} (OK -> {brow.get('status')!r})"
                )
        else:
            pinned_unmatched.append(item)

    # Pass 2: unmatched pinned non-Lynx keys — strict unified RS stub replacement or 1-to-1 SCALAR_REF -> ISAL_AUTO.
    for item in pinned_unmatched:
        p_sub, p_axis_fn, p_status = item[0], item[1], item[2]
        p_key = item[3:]
        brow = None
        if p_key[_KEY_IDX_CODEC_ID] != "lynx":
            b_axis = base_merged.get(p_axis_fn, {})
            if _has_exact_unified_rs_replacement(
                p_axis_fn, p_status, p_key, base_summary_tables.get(p_axis_fn, {}), has_base_rs_dir
            ):
                continue
            up_key = _upgrade_scalar_ref_key(p_key)
            if (
                up_key is not None
                and up_key in b_axis
                and up_key not in pinned_used_base_keys[p_axis_fn]
            ):
                pinned_used_base_keys[p_axis_fn].add(up_key)
                brow = b_axis[up_key]
        if brow is None:
            missing_pinned.append(f"{p_sub}/{p_axis_fn}:{p_key[1]}:{p_key[7]}:{p_key[8]}:{p_key[15]}")
        elif p_status == "OK" and brow.get("status") != "OK":
            demoted_pinned.append(
                f"{p_sub}/{p_axis_fn}:{p_key[1]}:{p_key[7]}:{p_key[8]}:{p_key[15]} (OK -> {brow.get('status')!r})"
            )
    if missing_pinned:
        errors.append(
            f"[baseline] Incomplete baseline scenario matrix — missing {len(missing_pinned)}/{len(pinned_scenarios)} pinned "
            f"scenarios (e.g. {', '.join(missing_pinned[:5])})"
        )
    if demoted_pinned:
        errors.append(
            f"[baseline] Pinned baseline OK scenarios demoted ({len(demoted_pinned)}): "
            + ", ".join(demoted_pinned[:5])
        )

    # P0-1: Independently enforce pinned legacy RS UNSUPPORTED stubs on EVERY split side
    # (i.e., whenever rs_competitors_summary/ is present), even when the opposite side is unified!
    for side_lbl, has_rs_dir_side, side_sum_tables in (
        ("baseline", has_base_rs_dir, base_summary_tables),
        ("candidate", has_cand_rs_dir, cand_summary_tables),
    ):
        if not has_rs_dir_side:
            continue
        ax5_sum = side_sum_tables.get("axis5_encode_memory_summary.csv", {})
        for stub_key in LEGACY_RS_UNSUPPORTED_STUB_REPLACEMENTS:
            srow = ax5_sum.get(stub_key)
            if srow is None:
                errors.append(
                    f"[{side_lbl}/summary/axis5_encode_memory_summary.csv] Split inventory missing mandatory "
                    f"pinned legacy RS UNSUPPORTED stub ({stub_key[1]}:{stub_key[7]}:{stub_key[8]}:{stub_key[15]})"
                )
            elif srow.get("status") != "UNSUPPORTED":
                errors.append(
                    f"[{side_lbl}/summary/axis5_encode_memory_summary.csv] Split inventory legacy RS stub "
                    f"({stub_key[1]}:{stub_key[7]}:{stub_key[8]}) has invalid status {srow.get('status')!r} != 'UNSUPPORTED'"
                )

    # Require all 6 external OSS competitors (ceph_clay, clay_ref, less_fast26, isal_rs, cheetah_rs_ec, leopard2)
    # to have OK rows in BOTH baseline and candidate.
    base_ext_codecs = {
        r.get("codec_id", "")
        for tbl in base_merged.values()
        for r in tbl.values()
        if r.get("status") == "OK" and r.get("codec_id") != "lynx"
    }
    cand_ext_codecs = {
        r.get("codec_id", "")
        for tbl in cand_merged.values()
        for r in tbl.values()
        if r.get("status") == "OK" and r.get("codec_id") != "lynx"
    }
    for side_lbl, present_ext in (("baseline", base_ext_codecs), ("candidate", cand_ext_codecs)):
        miss_ext = [ec for ec in REQUIRED_EXTERNAL_COMPETITOR_CODECS if ec not in present_ext]
        if miss_ext:
            errors.append(
                f"[{side_lbl}] Missing mandatory external OSS competitor OK rows: {', '.join(miss_ext)}"
            )

    # Admit candidate non-Lynx rows into the incumbent pool ONLY when their corresponding baseline scenario
    # (exact key, or legacy SCALAR_REF baseline for an upgraded ISAL_AUTO competitor) was ALREADY `OK`
    # (never let a promoted `UNSUPPORTED -> OK` external adapter row self-match or suppress baseline fallback — D6-P0-01!).
    for axis_fn in sorted(SUMMARY_AXIS_TAIL_COLS.keys()):
        b_rows_for_inc = base_merged.get(axis_fn, {})
        for key, r in cand_merged.get(axis_fn, {}).items():
            if r.get("status") != "OK" or r.get("codec_id") == "lynx":
                continue
            brow_match = b_rows_for_inc.get(key)
            if brow_match is None:
                down_key = _downgrade_isal_auto_key(key)
                if down_key is not None:
                    brow_match = b_rows_for_inc.get(down_key)
            if brow_match is not None and brow_match.get("status") == "OK":
                incumbents_by_axis[axis_fn].append(r)

    compared_cells = 0
    red_cells: List[str] = []

    base_has_wave6_lrc = any(
        r.get("codec_id") == "lynx" and r.get("adapter_variant") in ("lrc311_mr2_gf8", "lrc312_mr3_gf8")
        for tbl in base_summary_tables.values()
        for r in tbl.values()
    )
    cand_has_wave6_lrc = any(
        r.get("codec_id") == "lynx" and r.get("adapter_variant") in ("lrc311_mr2_gf8", "lrc312_mr3_gf8")
        for tbl in cand_summary_tables.values()
        for r in tbl.values()
    )
    cand_has_legacy_301 = any(
        r.get("codec_id") == "lynx" and r.get("adapter_variant") == "lrc301_cauchy_opt_dist"
        for tbl in cand_summary_tables.values()
        for r in tbl.values()
    )
    req_base_contenders = CANONICAL_9_CONTENDERS if base_has_wave6_lrc else CANONICAL_PINNED_6_CONTENDERS
    req_cand_contenders = (
        CANONICAL_9_CONTENDERS
        if (cand_has_wave6_lrc or (vfs is None and not cand_has_legacy_301))
        else CANONICAL_PINNED_6_CONTENDERS
    )

    for axis_fn in sorted(SUMMARY_AXIS_TAIL_COLS.keys()):
        axis_compared = 0
        b_sum = base_summary_tables.get(axis_fn, {})
        c_sum = cand_summary_tables.get(axis_fn, {})

        # Independently enforce all active canonical contenders on EVERY axis in BOTH baseline and candidate!
        base_axis_contenders = {
            (r.get("geometry", ""), r.get("adapter_variant", ""))
            for r in b_sum.values()
            if r.get("codec_id") == "lynx" and r.get("status") == "OK" and not _is_archived_arena_row(r)
        }
        cand_axis_contenders = {
            (r.get("geometry", ""), r.get("adapter_variant", ""))
            for r in c_sum.values()
            if r.get("codec_id") == "lynx" and r.get("status") == "OK" and not _is_archived_arena_row(r)
        }
        miss_base = [c for c in req_base_contenders if c not in base_axis_contenders]
        miss_cand = [c for c in req_cand_contenders if c not in cand_axis_contenders]
        if miss_base:
            errors.append(
                f"[baseline/summary/{axis_fn}] Incomplete baseline matrix — missing {len(miss_base)}/{len(req_base_contenders)} "
                "canonical contenders: " + ", ".join(f"{g}:{v}" for g, v in miss_base[:9])
            )
        if miss_cand:
            errors.append(
                f"[candidate/summary/{axis_fn}] Incomplete candidate matrix — missing {len(miss_cand)}/{len(req_cand_contenders)} "
                "canonical contenders: " + ", ".join(f"{g}:{v}" for g, v in miss_cand[:9])
            )

        # Require both cold_dram and warm_cache regimes on Axes 2, 5, and 7 on BOTH sides.
        if axis_fn in (
            "axis2_rebuild_walltime_summary.csv",
            "axis5_encode_memory_summary.csv",
            "axis7_integrity_summary.csv",
        ):
            b_cregs = {r.get("cache_regime", "") for r in b_sum.values() if r.get("status") == "OK"}
            c_cregs = {r.get("cache_regime", "") for r in c_sum.values() if r.get("status") == "OK"}
            for needed_creg in ("cold_dram", "warm_cache"):
                if needed_creg not in b_cregs:
                    errors.append(f"[baseline/summary/{axis_fn}] Missing mandatory {needed_creg!r} OK rows")
                if needed_creg not in c_cregs:
                    errors.append(f"[candidate/summary/{axis_fn}] Missing mandatory {needed_creg!r} OK rows")

        # Require mandatory non-Lynx incumbent presence (both in-tree Clay/LESS/LRC and RS competitors) on Axes 1, 2, 5.
        if axis_fn in (
            "axis1_io_extents_summary.csv",
            "axis2_rebuild_walltime_summary.csv",
            "axis5_encode_memory_summary.csv",
        ):
            for side_lbl, has_rs, s_tbl, r_tbl, m_tbl in (
                ("baseline", has_base_rs_dir, b_sum, base_rs_tables.get(axis_fn, {}), base_merged[axis_fn]),
                ("candidate", has_cand_rs_dir, c_sum, cand_rs_tables.get(axis_fn, {}), cand_merged[axis_fn]),
            ):
                if has_rs:
                    s_inc = sum(1 for r in s_tbl.values() if r.get("status") == "OK" and r.get("codec_id") != "lynx")
                    r_inc = sum(1 for r in r_tbl.values() if r.get("status") == "OK" and r.get("codec_id") != "lynx")
                    if s_inc == 0:
                        errors.append(
                            f"[summary/{axis_fn}] Missing mandatory non-Lynx incumbent OK rows ({side_lbl}_incumbents=0)"
                        )
                    if r_inc == 0:
                        errors.append(
                            f"[rs_competitors_summary/{axis_fn}] Missing mandatory non-Lynx incumbent OK rows ({side_lbl}_incumbents=0)"
                        )
                else:
                    non_rs_inc = sum(
                        1 for r in m_tbl.values()
                        if r.get("status") == "OK"
                        and r.get("codec_id") != "lynx"
                        and r.get("codec_id") not in UNIFIED_RS_COMPETITOR_CODECS
                    )
                    rs_inc = sum(
                        1 for r in m_tbl.values()
                        if r.get("status") == "OK"
                        and r.get("codec_id") in UNIFIED_RS_COMPETITOR_CODECS
                    )
                    if non_rs_inc == 0 or rs_inc == 0:
                        errors.append(
                            f"[{side_lbl}/summary/{axis_fn}] Unified summary missing mandatory non-Lynx incumbent OK rows "
                            f"(non_rs={non_rs_inc}, rs={rs_inc})"
                        )

        b_rows = base_merged[axis_fn]
        c_rows = cand_merged[axis_fn]

        for brow in b_rows.values():
            if not _is_archived_arena_row(brow):
                _validate_row_completeness_and_invariants(brow, axis_fn, "baseline", red_cells)
        for crow in c_rows.values():
            if not (_is_archived_arena_row(crow) and tuple(crow[c] for c in SUMMARY_MATCH_KEY_COLS) in b_rows):
                _validate_row_completeness_and_invariants(crow, axis_fn, "candidate", red_cells)

        # Enforce cross-loss L99 >= 0.70 * L10 cliff check on candidate OK rows (D4GK-P0-03 & D5-P0-03).
        _check_cross_loss_cliffs(
            (r for r in c_rows.values() if r.get("status") == "OK" and not _is_archived_arena_row(r)),
            axis_fn,
            red_cells,
        )

        # Every non-archived baseline row (OK or UNSUPPORTED) must be accounted for without silent deletion.
        # Pass 1: Match all exact candidate keys first and mark them consumed (strict 1-to-1).
        # Pass 2: Allow one-way SCALAR_REF -> ISAL_AUTO upgrade ONLY against unused candidate keys not
        # already present in baseline (never many-to-one!), and allow legacy NONE/UNSUPPORTED RS stub
        # supersession ONLY in unified summary/ inventories with the exact mapped live RS OK row.
        matched_cand_keys: Set[Tuple[str, ...]] = set()
        unmatched_base_items: List[Tuple[Tuple[str, ...], Dict[str, str]]] = []
        for key, brow in b_rows.items():
            if _is_archived_arena_row(brow):
                continue
            crow = c_rows.get(key)
            if crow is None:
                unmatched_base_items.append((key, brow))
                continue
            matched_cand_keys.add(key)
            bst = brow.get("status", "")
            if bst == "OK":
                if crow.get("status") != "OK":
                    red_cells.append(
                        f"{_format_cell_label(brow, axis_fn)} | status regressed OK -> {crow.get('status')!r}"
                    )
                    continue
                _compare_matched_row(brow, crow, axis_fn, max_noise_pct, red_cells)
                compared_cells += 1
                axis_compared += 1
            elif bst == "UNSUPPORTED":
                if crow.get("status") == "OK":
                    # D5-P0-02: UNSUPPORTED -> OK promotion has no comparable baseline OK measurement,
                    # so enforce >= 1.00x max(incumbents) just like a candidate-only new engine!
                    _check_new_engine_vs_incumbents(
                        crow,
                        axis_fn,
                        incumbents_by_axis[axis_fn],
                        baseline_ok_by_axis[axis_fn],
                        red_cells,
                    )
                elif crow.get("status") != "UNSUPPORTED":
                    red_cells.append(
                        f"{_format_cell_label(brow, axis_fn)} | invalid status UNSUPPORTED -> {crow.get('status')!r}"
                    )

        for key, brow in unmatched_base_items:
            bst = brow.get("status", "")
            if bst == "OK":
                up_key = _upgrade_scalar_ref_key(key)
                if up_key is not None and up_key in c_rows:
                    if up_key in matched_cand_keys or up_key in b_rows:
                        red_cells.append(
                            f"{_format_cell_label(brow, axis_fn)} | MISSING baseline OK cell in candidate "
                            f"(ambiguous many-to-one SCALAR_REF -> ISAL_AUTO collision on already-matched key)"
                        )
                        continue
                    crow = c_rows[up_key]
                    matched_cand_keys.add(up_key)
                    if crow.get("status") != "OK":
                        red_cells.append(
                            f"{_format_cell_label(brow, axis_fn)} | status regressed OK -> {crow.get('status')!r}"
                        )
                        continue
                    _compare_matched_row(brow, crow, axis_fn, max_noise_pct, red_cells)
                    compared_cells += 1
                    axis_compared += 1
                else:
                    red_cells.append(
                        f"{_format_cell_label(brow, axis_fn)} | MISSING baseline OK cell in candidate"
                    )
            elif bst == "UNSUPPORTED":
                if _has_exact_unified_rs_replacement(axis_fn, bst, key, c_sum, has_cand_rs_dir):
                    continue
                red_cells.append(
                    f"{_format_cell_label(brow, axis_fn)} | MISSING baseline UNSUPPORTED cell in candidate"
                )

        b_vops = {
            (r.get("codec_id", ""), r.get("adapter_variant", ""), r.get("operation", ""))
            for r in b_rows.values()
            if not _is_archived_arena_row(r)
        }
        b_ok_vgeoms = {
            (r.get("codec_id", ""), r.get("adapter_variant", ""), r.get("geometry", ""))
            for r in b_rows.values()
            if r.get("status") == "OK" and not _is_archived_arena_row(r)
        }
        anchored_geoms = {r.get("geometry", "") for r in baseline_ok_by_axis[axis_fn]}
        for key, crow in c_rows.items():
            if _is_archived_arena_row(crow):
                if key not in b_rows:
                    red_cells.append(
                        f"{_format_cell_label(crow, axis_fn)} | Archived Arena challenger "
                        f"{crow.get('adapter_variant')!r} prohibited on pruned main (lives on archive/lynx-29-arena)"
                    )
                continue
            if crow.get("status") != "OK" or key in matched_cand_keys:
                continue
            c_pair = (crow.get("codec_id", ""), crow.get("adapter_variant", ""))
            if _validate_additive_ceph_lrc_row(
                crow, axis_fn, anchored_geoms, c_rows, baseline_ok_by_axis[axis_fn], red_cells
            ):
                continue
            if (
                axis_fn == "axis2_rebuild_walltime_summary.csv"
                and crow.get("evidence_kind") == "DERIVED"
                and crow.get("codec_id", "") != "lynx"
            ):
                # P0-3b: Terminal validation for non-Lynx Axis-2 DERIVED rows — NEVER fall through into
                # generic allow_unanchored_new_op=True on a failed 18-col MEASURED companion match!
                if not _is_additive_isal_derived_companion(
                    crow, axis_fn, c_rows, required_measured_keys=matched_cand_keys
                ):
                    red_cells.append(
                        f"{_format_cell_label(crow, axis_fn)} | Unanchored candidate OK cell "
                        f"(Axis-2 DERIVED competitor row missing exact 18-col anchored ISAL_AUTO MEASURED companion)"
                    )
                continue
            c_vop = (c_pair[0], c_pair[1], crow.get("operation", ""))
            c_vgeom = (c_pair[0], c_pair[1], crow.get("geometry", ""))
            if c_pair in known_baseline_variants:
                if c_vop in b_vops or c_vgeom not in b_ok_vgeoms:
                    red_cells.append(
                        f"{_format_cell_label(crow, axis_fn)} | Unanchored candidate OK cell for existing "
                        f"variant {c_pair} (baseline row deleted or geometry mutated)"
                    )
                else:
                    _check_new_engine_vs_incumbents(
                        crow,
                        axis_fn,
                        incumbents_by_axis[axis_fn],
                        baseline_ok_by_axis[axis_fn],
                        red_cells,
                        allow_unanchored_new_op=True,
                    )
            else:
                _check_new_engine_vs_incumbents(
                    crow,
                    axis_fn,
                    incumbents_by_axis[axis_fn],
                    baseline_ok_by_axis[axis_fn],
                    red_cells,
                    allow_unanchored_new_op=False,
                )

        if axis_compared < len(CANONICAL_PINNED_6_CONTENDERS):
            errors.append(
                f"[{axis_fn}] Insufficient matched OK comparisons ({axis_compared} < {len(CANONICAL_PINNED_6_CONTENDERS)})"
            )

    errors.extend(red_cells)
    return errors, compared_cells


# ---------------------------------------------------------------------------
# Additive 10+6 Storage Shootout CSV Schema & Clay-r6 (105 / 106) Perf Gate
# ---------------------------------------------------------------------------

def _load_shootout_10plus6_csv(
    csv_path: str,
    side_label: str,
    errors: List[str],
    vfs: Optional[VirtualFS] = None,
) -> Dict[Tuple[str, int, str, str], Dict[str, object]]:
    """Parse and strictly validate a 12-column bench_shootout_10plus6 CSV."""
    rows_by_key: Dict[Tuple[str, int, str, str], Dict[str, object]] = {}
    if not _vfs_isfile(csv_path, vfs):
        errors.append(f"[{side_label}] Missing 10+6 shootout CSV: {csv_path}")
        return rows_by_key

    txt = _vfs_read_text(csv_path, vfs)
    reader = csv.DictReader(io.StringIO(txt))
    if reader.fieldnames != SHOOTOUT_10PLUS6_COLS:
        errors.append(
            f"[{side_label}] 10+6 shootout CSV schema mismatch in {csv_path}: "
            f"got {reader.fieldnames}, expected {SHOOTOUT_10PLUS6_COLS}"
        )
        return rows_by_key

    row_count = 0
    for idx, raw in enumerate(reader, start=2):
        row_count += 1
        if None in raw or any(v is None for v in raw.values()):
            errors.append(f"[{side_label}] line {idx}: malformed CSV column count in {csv_path}")
            continue
        cmode = raw["cache_mode"].strip()
        op = raw["op"].strip()
        cont = raw["contender"].strip()
        s_b = _parse_pos_int_field(raw, "shard_bytes", 4096)
        chunk_b = _parse_pos_int_field(raw, "chunk_bytes", 0)
        helpers = _parse_pos_int_field(raw, "helpers_read", 1)
        sec_4k = _parse_pos_int_field(raw, "nvme_4k_sectors_read", 1)
        bytes_rd = _parse_pos_int_field(raw, "bytes_read", 1)
        p50_us = _parse_float(raw, "p50_us")
        gbs = _parse_float(raw, "cpu_goodput_gbs")
        eff25 = _parse_float(raw, "repair_25g_eff_mbs")
        eff100 = _parse_float(raw, "repair_100g_eff_mbs")

        lbl = f"[{side_label}] {cmode}/S={raw['shard_bytes']}/{op}/{cont}"
        if cmode not in SHOOTOUT_10PLUS6_CACHE_MODES:
            errors.append(f"{lbl} | invalid cache_mode={cmode!r}")
            continue
        if s_b is None or (s_b % 4096) != 0:
            errors.append(f"{lbl} | invalid shard_bytes={raw['shard_bytes']!r}")
            continue
        if not op or not cont:
            errors.append(f"{lbl} | blank op or contender")
            continue
        if chunk_b is None or helpers is None or sec_4k is None or bytes_rd is None:
            errors.append(f"{lbl} | malformed integer I/O fields")
            continue
        if p50_us is None or p50_us <= 0.0 or gbs is None or gbs <= 0.0:
            errors.append(f"{lbl} | non-positive p50_us={raw['p50_us']!r} or cpu_goodput_gbs={raw['cpu_goodput_gbs']!r}")
            continue
        if eff25 is None or eff25 < 0.0 or eff100 is None or eff100 < 0.0:
            errors.append(f"{lbl} | negative/malformed effective repair MB/s")
            continue

        # Exact arithmetic consistency against bench_shootout_10plus6 formulas:
        if cont == "isal_rs_unchunked_(10+6)" and chunk_b != 0:
            errors.append(f"{lbl} | isal_rs_unchunked must have chunk_bytes=0, got {chunk_b}")
            continue
        if cont == "isal_rs_best_chunked_(10+6)" and chunk_b <= 0:
            errors.append(f"{lbl} | isal_rs_best_chunked must have chunk_bytes>0, got {chunk_b}")
            continue
        exp_gbs = (10.0 * float(s_b)) / (p50_us * 1e3)
        rel_tol = max(0.005, 0.001 / p50_us)
        if abs(gbs - exp_gbs) / max(exp_gbs, 1e-12) > rel_tol:
            errors.append(
                f"{lbl} | cpu_goodput_gbs={gbs:.4f} inconsistent with p50_us={p50_us:.3f} (expected {exp_gbs:.4f})"
            )
            continue
        # Information-theoretic / cut-set physical lower bounds on helpers, bytes_read & 4 KiB sectors.
        is_lrc_2grp = cont in ("lynx_lrc300_10_2_4", "lynx_lrc301_10_2_4")
        is_lrc_3grp = cont == "lynx_lrc312_10_3_3"
        is_r6_cont = cont in SHOOTOUT_10PLUS6_CLAY_R6_CONTENDERS
        if is_lrc_2grp and op == "repair_1loss_data":
            min_helpers = 5
            min_logical_b = 5 * s_b
        elif is_lrc_3grp and op == "repair_1loss_data":
            min_helpers = 4
            min_logical_b = 4 * s_b
        elif is_r6_cont and (op == "repair_1loss_data" or (op == "repair_1loss_par" and cont == "lynx_shared16_r6_10_6")):
            # Dimakis MSR cut-set lower bound for (n=16, k=10, d<=15): d/(d-k+1)*S = 2.5*S
            min_helpers = 10
            min_logical_b = (5 * s_b + 1) // 2
        elif is_r6_cont and op == "repair_2loss":
            # Cooperative MSR cut-set lower bound for (n=16, k=10, d<=14): 2*d/(d-k+2)*S = (14/3)*S
            min_helpers = 10
            min_logical_b = (14 * s_b + 2) // 3
        else:
            min_helpers = 10
            min_logical_b = 10 * s_b
        min_sec_4k = (min_logical_b + 4095) // 4096
        if helpers < min_helpers or helpers > 15:
            errors.append(
                f"{lbl} | physically invalid helpers_read={helpers} (expected in [{min_helpers}, 15])"
            )
            continue
        if bytes_rd < min_logical_b:
            errors.append(
                f"{lbl} | physical read lower-bound violation: bytes_read={bytes_rd} < min_logical={min_logical_b}"
            )
            continue
        if sec_4k < min_sec_4k:
            errors.append(
                f"{lbl} | physical 4 KiB sector lower-bound violation: nvme_4k_sectors_read={sec_4k} < min={min_sec_4k}"
            )
            continue
        if sec_4k * 4096 < bytes_rd:
            errors.append(
                f"{lbl} | physical 4 KiB accounting under-report: {sec_4k}*4096 < bytes_read={bytes_rd}"
            )
            continue
        max_sector_slack = 2 * helpers * 4095
        if (sec_4k * 4096 - bytes_rd) > max_sector_slack:
            errors.append(
                f"{lbl} | inconsistent 4 KiB sector vs byte accounting: {sec_4k}*4096 - {bytes_rd} > {max_sector_slack}"
            )
            continue
        if op in ("repair_1loss_data", "repair_1loss_par", "repair_2loss"):
            repaired_shards = 2.0 if op == "repair_2loss" else 1.0
            exp_eff25 = (repaired_shards * float(s_b)) / (p50_us + float(bytes_rd) / (3.125 * 1e3))
            exp_eff100 = (repaired_shards * float(s_b)) / (p50_us + float(bytes_rd) / (12.5 * 1e3))
            if eff25 <= 0.0 or abs(eff25 - exp_eff25) / max(exp_eff25, 1e-12) > 0.005:
                errors.append(
                    f"{lbl} | repair_25g_eff_mbs={eff25:.2f} inconsistent with (p50_us, bytes_read) (expected {exp_eff25:.2f})"
                )
                continue
            if eff100 <= 0.0 or abs(eff100 - exp_eff100) / max(exp_eff100, 1e-12) > 0.005:
                errors.append(
                    f"{lbl} | repair_100g_eff_mbs={eff100:.2f} inconsistent with (p50_us, bytes_read) (expected {exp_eff100:.2f})"
                )
                continue

        key = (cmode, s_b, op, cont)
        if key in rows_by_key:
            errors.append(f"{lbl} | duplicate 10+6 shootout row")
            continue
        rows_by_key[key] = {
            "cache_mode": cmode,
            "shard_bytes": s_b,
            "op": op,
            "contender": cont,
            "chunk_bytes": chunk_b,
            "helpers_read": helpers,
            "nvme_4k_sectors_read": sec_4k,
            "bytes_read": bytes_rd,
            "p50_us": p50_us,
            "cpu_goodput_gbs": gbs,
            "repair_25g_eff_mbs": eff25,
            "repair_100g_eff_mbs": eff100,
        }

    if row_count == 0:
        errors.append(f"[{side_label}] Header-only / empty 10+6 shootout CSV: {csv_path}")
    return rows_by_key


def compare_shootout_10plus6_csv(
    candidate_csv: str,
    baseline_csv: Optional[str] = None,
    max_noise_pct: float = 5.0,
    require_clay_r6: bool = True,
    vfs: Optional[VirtualFS] = None,
) -> Tuple[List[str], int]:
    """Validate 10+6 shootout CSV (incumbents + Profiles 105/106) and enforce non-regression & incumbent gates."""
    errors: List[str] = []
    if not math.isfinite(max_noise_pct) or max_noise_pct < 0.0 or max_noise_pct > MAX_ALLOWED_NOISE_PCT:
        errors.append(
            f"Ratchet violation: --max-noise-pct={max_noise_pct} outside [0.0, {MAX_ALLOWED_NOISE_PCT}] "
            "(AGENTS.md Section 3 forbids loosening the 5% noise band without user sign-off)"
        )
        return errors, 0

    cand_rows = _load_shootout_10plus6_csv(candidate_csv, "shootout_candidate", errors, vfs=vfs)
    base_rows: Dict[Tuple[str, int, str, str], Dict[str, object]] = {}
    if baseline_csv is not None:
        base_rows = _load_shootout_10plus6_csv(baseline_csv, "shootout_baseline", errors, vfs=vfs)
    if errors:
        return errors, 0

    # 1. Require exact shootout matrix completeness (full 384-row candidate grid when require_clay_r6=True;
    #    pinned 192-row incumbent grid on baseline CSVs; reject partial subsets & substituted keys).
    expected_full_keys: Set[Tuple[str, int, str, str]] = {
        (cmode, s_b, op, cont)
        for cmode in SHOOTOUT_10PLUS6_CACHE_MODES
        for s_b in SHOOTOUT_10PLUS6_SIZES
        for cont, ops in SHOOTOUT_10PLUS6_FULL_CANDIDATE_OPS.items()
        for op in ops
    }
    base_has_legacy_301_only = (
        baseline_csv is not None
        and any(k[3] in SHOOTOUT_10PLUS6_ARCHIVED_CONTENDERS for k in base_rows)
        and not any(k[3] == "lynx_lrc312_10_3_3" for k in base_rows)
    )
    for cmode in SHOOTOUT_10PLUS6_CACHE_MODES:
        for s_b in SHOOTOUT_10PLUS6_SIZES:
            for cont, req_ops in SHOOTOUT_10PLUS6_INCUMBENT_OPS.items():
                for op in req_ops:
                    key = (cmode, s_b, op, cont)
                    if key not in cand_rows:
                        errors.append(f"[shootout_candidate] Missing incumbent cell {cmode}/S={s_b}/{op}/{cont}")
                    if baseline_csv is not None:
                        base_cont = "lynx_lrc301_10_2_4" if (base_has_legacy_301_only and cont == "lynx_lrc312_10_3_3") else cont
                        if (cmode, s_b, op, base_cont) not in base_rows:
                            errors.append(f"[shootout_baseline] Missing pinned incumbent cell {cmode}/S={s_b}/{op}/{base_cont}")
    for extra_key in sorted(set(cand_rows) - expected_full_keys):
        cmode, s_b, op, cont = extra_key
        errors.append(
            f"[shootout_candidate] Unexpected/substituted shootout cell {cmode}/S={s_b}/{op}/{cont}"
        )
    if require_clay_r6:
        for req_key in sorted(expected_full_keys - set(cand_rows)):
            cmode, s_b, op, cont = req_key
            if cont in SHOOTOUT_10PLUS6_CLAY_R6_CONTENDERS:
                continue  # reported with Clay-r6 context below
            if op in SHOOTOUT_10PLUS6_INCUMBENT_OPS.get(cont, ()):
                continue  # already reported as missing incumbent cell above
            errors.append(
                f"[shootout_candidate] Incomplete 384-row shootout grid: missing cell {cmode}/S={s_b}/{op}/{cont}"
            )
        if len(cand_rows) != EXPECTED_SHOOTOUT_10PLUS6_FULL_ROWS:
            errors.append(
                f"[shootout_candidate] Incomplete 384-row shootout grid: got {len(cand_rows)} rows, "
                f"expected exact {EXPECTED_SHOOTOUT_10PLUS6_FULL_ROWS}"
            )

    # 2. Require full 2 x 4 x 7 = 56 rows for EACH Clay-r6 profile (105 & 106) + exact 0%-tolerance I/O invariants.
    if require_clay_r6:
        for cmode in SHOOTOUT_10PLUS6_CACHE_MODES:
            for s_b in SHOOTOUT_10PLUS6_SIZES:
                rs_sec = 10 * (s_b // 4096)
                rs_bytes = 10 * s_b
                for cont in SHOOTOUT_10PLUS6_CLAY_R6_CONTENDERS:
                    for op in SHOOTOUT_10PLUS6_CLAY_R6_OPS:
                        key = (cmode, s_b, op, cont)
                        row = cand_rows.get(key)
                        if row is None:
                            errors.append(f"[shootout_candidate] Missing Clay-r6 cell {cmode}/S={s_b}/{op}/{cont}")
                            continue
                        lbl = f"[shootout_candidate] {cmode}/S={s_b}/{op}/{cont}"
                        sec_4k = int(row["nvme_4k_sectors_read"])
                        bytes_rd = int(row["bytes_read"])
                        helpers = int(row["helpers_read"])
                        ceil_key = (cont, op, s_b)
                        if ceil_key in SHOOTOUT_10PLUS6_CLAY_R6_MAX_SECTORS:
                            max_sec = SHOOTOUT_10PLUS6_CLAY_R6_MAX_SECTORS[ceil_key]
                            if sec_4k > max_sec:
                                errors.append(
                                    f"{lbl} | 4 KiB sector inflation: nvme_4k_sectors_read={sec_4k} > ceiling {max_sec} (0% tolerance)"
                                )
                            if bytes_rd > max_sec * 4096:
                                errors.append(
                                    f"{lbl} | bytes_read={bytes_rd} > ceiling {max_sec * 4096} (0% tolerance)"
                                )
                        else:
                            if helpers != 10 or sec_4k != rs_sec or bytes_rd != rs_bytes:
                                errors.append(
                                    f"{lbl} | full-stripe I/O mismatch: helpers={helpers} (exp 10), "
                                    f"sec4k={sec_4k} (exp {rs_sec}), bytes={bytes_rd} (exp {rs_bytes})"
                                )

                # Exact all-node symmetry on Profile 105 (SHARED16_R6): parity 1-loss sectors == data 1-loss sectors.
                r1d = cand_rows.get((cmode, s_b, "repair_1loss_data", "lynx_shared16_r6_10_6"))
                r1p = cand_rows.get((cmode, s_b, "repair_1loss_par", "lynx_shared16_r6_10_6"))
                if r1d is not None and r1p is not None:
                    if int(r1p["nvme_4k_sectors_read"]) != int(r1d["nvme_4k_sectors_read"]):
                        errors.append(
                            f"[shootout_candidate] {cmode}/S={s_b}/lynx_shared16_r6_10_6 | asymmetric parity 1-loss sectors "
                            f"{r1p['nvme_4k_sectors_read']} != data 1-loss {r1d['nvme_4k_sectors_read']}"
                        )

    # 3. Enforce primary incumbent dominance (>= 1.00x 512-bit Intel ISA-L) on candidate Clay-r6 primary cells.
    if require_clay_r6:
        def _best_isal(cmode: str, s_b: int, op: str) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
            u = cand_rows.get((cmode, s_b, op, "isal_rs_unchunked_(10+6)"))
            b = cand_rows.get((cmode, s_b, op, "isal_rs_best_chunked_(10+6)"))
            pool = [x for x in (u, b) if x is not None]
            if not pool:
                return None, None, None, None
            u_gbs = float(u["cpu_goodput_gbs"]) if u is not None else None
            max_gbs = max(float(x["cpu_goodput_gbs"]) for x in pool)
            max_25 = max(float(x["repair_25g_eff_mbs"]) for x in pool)
            max_100 = max(float(x["repair_100g_eff_mbs"]) for x in pool)
            return u_gbs, max_gbs, max_25, max_100

        def _max_rs_eff(cmode: str, s_b: int, op: str) -> Tuple[Optional[float], Optional[float]]:
            rs_conts = (
                "isal_rs_unchunked_(10+6)",
                "isal_rs_best_chunked_(10+6)",
                "cheetah_direct_rs_(10+6)",
                "cheetah_auto_rs_(10+6)",
            )
            pool = [cand_rows[(cmode, s_b, op, c)] for c in rs_conts if (cmode, s_b, op, c) in cand_rows]
            if not pool:
                return None, None
            return (
                max(float(x["repair_25g_eff_mbs"]) for x in pool),
                max(float(x["repair_100g_eff_mbs"]) for x in pool),
            )

        for cmode in SHOOTOUT_10PLUS6_CACHE_MODES:
            for s_b in SHOOTOUT_10PLUS6_SIZES:
                # 3a. FLAT64_R6 (106) encode (warm & cold): >= 1.00x max(ISA-L unchunked, best_chunked)
                f_enc = cand_rows.get((cmode, s_b, "encode", "lynx_flat64_r6_10_6"))
                _, isal_enc_max, _, _ = _best_isal(cmode, s_b, "encode")
                if f_enc is not None and isal_enc_max is not None:
                    fg = float(f_enc["cpu_goodput_gbs"])
                    if fg + FLOAT_EPS < isal_enc_max:
                        errors.append(
                            f"[shootout_candidate] {cmode}/S={s_b}/encode/lynx_flat64_r6_10_6 | "
                            f"goodput {fg:.2f} GB/s < 1.00x max(ISA-L) {isal_enc_max:.2f} GB/s ({fg / isal_enc_max:.3f}x)"
                        )

                # 3b. SHARED16_R6 (105) cold encode: >= 1.00x ISA-L unchunked (catches P0-6 cold encode regression)
                if cmode == "cold":
                    s_enc = cand_rows.get((cmode, s_b, "encode", "lynx_shared16_r6_10_6"))
                    isal_enc_u, _, _, _ = _best_isal(cmode, s_b, "encode")
                    if s_enc is not None and isal_enc_u is not None:
                        sg = float(s_enc["cpu_goodput_gbs"])
                        if sg + FLOAT_EPS < isal_enc_u:
                            errors.append(
                                f"[shootout_candidate] {cmode}/S={s_b}/encode/lynx_shared16_r6_10_6 | "
                                f"cold goodput {sg:.2f} GB/s < 1.00x ISA-L unchunked {isal_enc_u:.2f} GB/s ({sg / isal_enc_u:.3f}x)"
                            )

                # 3c. Primary 1-loss regenerating cells (warm & cold):
                #     FLAT64_R6 repair_1loss_data AND SHARED16_R6 repair_1loss_data + repair_1loss_par
                #     MUST beat max(ISA-L) CPU goodput AND max(ISA-L, Cheetah) 25G/100G effective MB/s.
                _, isal_r1_max, _, _ = _best_isal(cmode, s_b, "repair_1loss_data")
                rs_eff25_max, rs_eff100_max = _max_rs_eff(cmode, s_b, "repair_1loss_data")
                for cont, op in (
                    ("lynx_flat64_r6_10_6", "repair_1loss_data"),
                    ("lynx_shared16_r6_10_6", "repair_1loss_data"),
                    ("lynx_shared16_r6_10_6", "repair_1loss_par"),
                ):
                    r_row = cand_rows.get((cmode, s_b, op, cont))
                    if r_row is None:
                        continue
                    rg = float(r_row["cpu_goodput_gbs"])
                    r25 = float(r_row["repair_25g_eff_mbs"])
                    r100 = float(r_row["repair_100g_eff_mbs"])
                    if isal_r1_max is not None and rg + FLOAT_EPS < isal_r1_max:
                        errors.append(
                            f"[shootout_candidate] {cmode}/S={s_b}/{op}/{cont} | "
                            f"1-loss goodput {rg:.2f} GB/s < 1.00x max(ISA-L) {isal_r1_max:.2f} GB/s ({rg / isal_r1_max:.3f}x)"
                        )
                    if rs_eff25_max is not None and r25 + FLOAT_EPS < rs_eff25_max:
                        errors.append(
                            f"[shootout_candidate] {cmode}/S={s_b}/{op}/{cont} | "
                            f"25G eff {r25:.1f} MB/s < 1.00x max(RS) {rs_eff25_max:.1f} MB/s"
                        )
                    if rs_eff100_max is not None and r100 + FLOAT_EPS < rs_eff100_max:
                        errors.append(
                            f"[shootout_candidate] {cmode}/S={s_b}/{op}/{cont} | "
                            f"100G eff {r100:.1f} MB/s < 1.00x max(RS) {rs_eff100_max:.1f} MB/s"
                        )

                # 3d. Cold 2-loss regenerating cells: require ISA-L repair_2loss reference & >= 1.00x max(ISA-L).
                if cmode == "cold":
                    for isal_c in ("isal_rs_unchunked_(10+6)", "isal_rs_best_chunked_(10+6)"):
                        if (cmode, s_b, "repair_2loss", isal_c) not in cand_rows:
                            errors.append(
                                f"[shootout_candidate] Missing mandatory ISA-L 2-loss reference {cmode}/S={s_b}/repair_2loss/{isal_c}"
                            )
                    _, isal_r2_max, _, _ = _best_isal(cmode, s_b, "repair_2loss")
                    if isal_r2_max is not None:
                        for cont in SHOOTOUT_10PLUS6_CLAY_R6_CONTENDERS:
                            r2_row = cand_rows.get((cmode, s_b, "repair_2loss", cont))
                            if r2_row is None:
                                continue
                            r2g = float(r2_row["cpu_goodput_gbs"])
                            if r2g + FLOAT_EPS < isal_r2_max:
                                errors.append(
                                    f"[shootout_candidate] {cmode}/S={s_b}/repair_2loss/{cont} | "
                                    f"cold 2-loss goodput {r2g:.2f} GB/s < 1.00x max(ISA-L) {isal_r2_max:.2f} GB/s ({r2g / isal_r2_max:.3f}x)"
                                )

    # 4. Baseline non-regression comparison (strict 0% I/O tolerance, <= max_noise_pct throughput/latency).
    matched_count = 0
    if baseline_csv is not None:
        min_ratio = 1.0 - (max_noise_pct / 100.0)
        max_lat_ratio = 1.0 + (max_noise_pct / 100.0)
        for key, brow in sorted(base_rows.items()):
            cmode, s_b, op, cont = key
            if cont in SHOOTOUT_10PLUS6_ARCHIVED_CONTENDERS:
                continue
            crow = cand_rows.get(key)
            lbl = f"[shootout_diff] {cmode}/S={s_b}/{op}/{cont}"
            if crow is None:
                errors.append(f"{lbl} | DELETED baseline row missing from candidate shootout CSV")
                continue
            matched_count += 1
            for io_col in ("helpers_read", "nvme_4k_sectors_read", "bytes_read"):
                if int(crow[io_col]) > int(brow[io_col]):
                    errors.append(
                        f"{lbl} | 0%-tolerance I/O regression on {io_col}: {crow[io_col]} > baseline {brow[io_col]}"
                    )
            b_gbs = float(brow["cpu_goodput_gbs"])
            c_gbs = float(crow["cpu_goodput_gbs"])
            if c_gbs + FLOAT_EPS < b_gbs * min_ratio:
                delta_pct = (c_gbs / b_gbs - 1.0) * 100.0
                errors.append(
                    f"{lbl} | cpu_goodput_gbs regressed {delta_pct:+.2f}% "
                    f"({c_gbs:.2f} vs baseline {b_gbs:.2f} GB/s, limit -{max_noise_pct:.2f}%)"
                )
            b_p50 = float(brow["p50_us"])
            c_p50 = float(crow["p50_us"])
            if c_p50 > b_p50 * max_lat_ratio + FLOAT_EPS:
                delta_pct = (c_p50 / b_p50 - 1.0) * 100.0
                errors.append(
                    f"{lbl} | p50_us regressed {delta_pct:+.2f}% "
                    f"({c_p50:.3f} vs baseline {b_p50:.3f} us, limit +{max_noise_pct:.2f}%)"
                )
            for eff_col in ("repair_25g_eff_mbs", "repair_100g_eff_mbs"):
                b_eff = float(brow[eff_col])
                c_eff = float(crow[eff_col])
                if b_eff > 0.0 and c_eff + FLOAT_EPS < b_eff * min_ratio:
                    delta_pct = (c_eff / b_eff - 1.0) * 100.0
                    errors.append(
                        f"{lbl} | {eff_col} regressed {delta_pct:+.2f}% "
                        f"({c_eff:.1f} vs baseline {b_eff:.1f} MB/s, limit -{max_noise_pct:.2f}%)"
                    )

    return errors, (matched_count if baseline_csv is not None else len(cand_rows))


# ---------------------------------------------------------------------------
# Built-In 100% In-Memory Fail-Closed Self-Test (--self-test)
# ---------------------------------------------------------------------------

def _build_synthetic_results_vfs(vfs: VirtualFS, root: str) -> None:
    """Populate all 10 CSVs (20,953 pinned scenarios) in-memory without touching disk."""
    root = _norm_p(root).rstrip("/")
    grouped: Dict[Tuple[str, str], List[Tuple[str, Tuple[str, ...]]]] = {
        (sub, axis_fn): []
        for sub in ("summary", "rs_competitors_summary")
        for axis_fn in SUMMARY_AXIS_TAIL_COLS
    }
    for item in _get_pinned_main_scenarios():
        grouped[(item[0], item[1])].append((item[2], item[3:]))

    for (sub, axis_fn), entries in grouped.items():
        tail_cols = SUMMARY_AXIS_TAIL_COLS[axis_fn]
        cols = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + tail_cols
        col_idx = {c: i for i, c in enumerate(cols)}
        key_indices = [col_idx[c] for c in SUMMARY_MATCH_KEY_COLS]
        lines_out: List[str] = [",".join(cols)]

        for st, key in entries:
            vals = [""] * len(cols)
            vals[col_idx["schema_version"]] = "1.0.0"
            vals[col_idx["run_id"]] = SYNTHETIC_SELFTEST_RUN_ID
            vals[col_idx["status"]] = st
            for ki, kv in zip(key_indices, key):
                vals[ki] = kv

            if st == "OK":
                cid = vals[col_idx["codec_id"]]
                op = vals[col_idx["operation"]]
                ev = vals[col_idx["evidence_kind"]]
                vals[col_idx["n_obs"]] = "7"
                vals[col_idx["n_blocks"]] = "7"
                vals[col_idx["mean"]] = "800.0"
                vals[col_idx["min"]] = "760.0"
                vals[col_idx["p50"]] = "800.0"
                vals[col_idx["iqr"]] = "20.0"
                vals[col_idx["p90"]] = "820.0"
                vals[col_idx["p95"]] = "830.0"
                vals[col_idx["max"]] = "850.0"

                if axis_fn == "axis1_io_extents_summary.csv":
                    if cid == "lynx":
                        vals[col_idx["mean"]] = "250.0"
                        vals[col_idx["min"]] = "240.0"
                        vals[col_idx["p50"]] = "250.0"
                        vals[col_idx["iqr"]] = "10.0"
                        vals[col_idx["p90"]] = "260.0"
                        vals[col_idx["p95"]] = "265.0"
                        vals[col_idx["max"]] = "270.0"
                        cut = "3.2000"
                    else:
                        cut = "1.0000"
                    vals[col_idx["phys_4k_cut_req_ratio_of_means"]] = cut
                    vals[col_idx["phys_4k_cut_eff_ratio_of_means"]] = cut
                    vals[col_idx["phys_4k_cut_worst_target"]] = cut
                    vals[col_idx["phys_4k_cut_mean_of_ratios"]] = cut
                    vals[col_idx["logical_cut_ratio_of_means"]] = cut
                    vals[col_idx["max_helper_extents_p50"]] = "1"
                    vals[col_idx["max_helper_extents_max"]] = "1"
                elif axis_fn == "axis2_rebuild_walltime_summary.csv":
                    if ev == "MEASURED":
                        if op == "heal_auth_ec":
                            gbs_s = "0.0285"
                        elif cid == "cheetah_rs_ec" and vals[col_idx["geometry"]] == "10+4":
                            gbs_s = "2.6590"
                        elif cid != "lynx":
                            gbs_s = "21.0000"
                        else:
                            gbs_s = "25.0000"
                        vals[col_idx["cpu_goodput_target_gbs_p50"]] = gbs_s
                        vals[col_idx["kat_pass_count"]] = "7"
                        vals[col_idx["kat_total_count"]] = "7"
                    else:
                        vals[col_idx["nvme_gen4_25g_pipe_ms_p50"]] = "0.800"
                        vals[col_idx["nvme_gen5_100g_pipe_ms_p50"]] = "0.250"
                elif axis_fn == "axis4_overwrite_summary.csv":
                    vals[col_idx["p50"]] = "3.000"
                    vals[col_idx["mean"]] = "3.000"
                    vals[col_idx["min"]] = "3.000"
                    vals[col_idx["max"]] = "3.000"
                    vals[col_idx["parity_sectors_bP_mean"]] = "3.0000"
                    vals[col_idx["parity_sectors_bP_max"]] = "3.0000"
                    vals[col_idx["amp_total_parity_mean"]] = "0.7500"
                    vals[col_idx["amp_touched_parity_mean"]] = "1.0000"
                    vals[col_idx["delta_goodput_gbs_p50"]] = "12.0000"
                elif axis_fn == "axis5_encode_memory_summary.csv":
                    vals[col_idx["encode_goodput_gbs_p50"]] = "21.0000" if cid != "lynx" else "25.0000"
                    if cid == "lynx":
                        vals[col_idx["hot_path_alloc_max"]] = "0"
                        vals[col_idx["hot_path_mmap_sbrk_max"]] = "0"
                        vals[col_idx["peak_live_bytes"]] = "1048576"
                    vals[col_idx["kat_pass_count"]] = "7"
                    vals[col_idx["kat_total_count"]] = "7"
                elif axis_fn == "axis7_integrity_summary.csv":
                    vals[col_idx["detected_frac"]] = "0.0000" if op == "auth_stripe_verify" else "1.0000"
                    vals[col_idx["blind_spot_frac_of_read"]] = "0.0000"
                    vals[col_idx["phys_overread_unchecked_bytes_mean"]] = "0.00"
                    vals[col_idx["within_radius_recovery_rate"]] = "1.0000"
                    vals[col_idx["max_rejected_mutated_bytes"]] = "0"

            # Quote CSV fields containing commas (e.g. LRC geometries "(12,2,2)").
            buf = io.StringIO()
            csv.writer(buf, lineterminator="").writerow(vals)
            lines_out.append(buf.getvalue())

        vfs[f"{root}/{sub}/{axis_fn}"] = "\n".join(lines_out) + "\n"


def _build_synthetic_repo_vfs(
    vfs: VirtualFS,
    root: str,
    *,
    extra_dead_slot: bool = False,
    if0_only_caller: bool = False,
    if1_else_dead_caller: bool = False,
    custom_pp_dead_expr: Optional[str] = None,
    custom_pp_else_live_expr: Optional[str] = None,
    custom_pp_true_if_live_expr: Optional[str] = None,
    custom_pp_true_else_dead_expr: Optional[str] = None,
    decl_only_xor: bool = False,
    string_only_xor: bool = False,
    raw_prefix_only_xor: Optional[str] = None,
    raw_prefix_quote_then_0x11b: Optional[str] = None,
    inject_0x11b_dot_h: bool = False,
    zero_sha: bool = False,
    inject_retired_arena: bool = False,
    inject_retired_slot: bool = False,
    clay_r6_dead_slot: bool = False,
    clay_r6_if0_only_caller: bool = False,
    clay_r6_self_only_caller: bool = False,
    clay_r6_missing_profile: Optional[int] = None,
    clay_r6_missing_wire_dispatch: Optional[int] = None,
    clay_r6_missing_api_hook: Optional[str] = None,
    clay_r6_missing_dispatch_isa: Optional[str] = None,
    clay_r6_missing_dispatch_slot_bind: bool = False,
    clay_r6_missing_sfence: bool = False,
    clay_r6_wrong_dispatch_table: bool = False,
    clay_r6_neon_forward_decl: bool = False,
    clay_r6_hidden_missing_sfence: bool = False,
) -> None:
    root = _norm_p(root).rstrip("/")
    vfs[f"{root}/AGENTS.md"] = (
        "### Repo Spec Anchor\n"
        "- **Core Invariants:** Profiles `101, 105, 106, 230, 300, 311, 312` over `0x11D`.\n"
        "- **Banned Regressions:** 0 spills.\n"
        "- **Primary Floors:** 8/8 >= main.\n"
        "### Mandatory Anti-Regression Rules\n"
        "1. **Machine-Checked Spec Anchor:** `scripts/verify_perf_gates.py --check-source`\n"
        "2. **Fail-Closed Pre-Push Gates (`exit != 0` Blocks Push):**\n"
        "3. **No Zero-Payload Pivots or Extreme-Scale Bleed:**\n"
        "4. **Separation of Powers & Self-Activating Pillar 0 Review:**\n"
        "5. **Hard Stop-and-Ask on Tradeoffs (Overrides Any \"Push to Finish\" Rule):**\n"
    )
    vfs[f"{root}/scripts/verify_github_math.py"] = (
        'import html as html_mod\n'
        '# Reject <pre lang="math"> and raw \'<\' or \'>\' (&amp;lt;)\n'
        'tex = html_mod.unescape(raw_body)\n'
    )
    sha = ("0" * 40) if zero_sha else "2fd6eab9eb74f5391efd24584a6a2e94061d98cf"
    vfs[f"{root}/bench/competitors.lock"] = json.dumps({
        "competitors": [{
            "id": "cheetah_rs_ec",
            "commit": sha,
            "pinned_revisions": [{"label": "main", "commit": sha}],
        }]
    })
    all_hdr_profiles = dict(ACTIVE_4_PROFILES)
    all_hdr_profiles[0] = "LYNX_PROFILE_AUTO"
    prof_lines = [f"    {sym} = {pid}," for pid, sym in sorted(all_hdr_profiles.items())]
    for pid, canon_sym in sorted(ACTIVE_CLAY_R6_PROFILES.items()):
        if pid == clay_r6_missing_profile:
            continue
        prof_lines.append(f"    {canon_sym} = {pid},")
    prof_enums = "\n".join(prof_lines)
    vfs[f"{root}/include/lynx/lynx.h"] = f"enum {{\n{prof_enums}\n}};\n"
    lrc_vars = dict(ACTIVE_2_LRC_VARIANTS)
    if inject_retired_arena:
        lrc_vars[1009] = "LRC_VAR_ARENA_SCALAR_64_8_8"
    arena_enums = "\n".join(f"    {sym} = {aid}u," for aid, sym in sorted(lrc_vars.items()))
    vfs[f"{root}/src/profiles/lrc/lrc_arena.hpp"] = f"enum LrcArenaVariant : unsigned {{\n{arena_enums}\n}};\n"

    if inject_0x11b_dot_h:
        vfs[f"{root}/src/core/legacy_poly.h"] = "enum { kLegacyPoly = 0X11BU };\n"
    if raw_prefix_quote_then_0x11b is not None:
        vfs[f"{root}/src/core/raw_prefixed.h"] = (
            f'constexpr auto q = {raw_prefix_quote_then_0x11b}"tag(")tag";\n'
            "constexpr unsigned poly = 0x11B;\n"
        )

    need_slot = (
        extra_dead_slot
        or if0_only_caller
        or if1_else_dead_caller
        or custom_pp_dead_expr is not None
        or custom_pp_else_live_expr is not None
        or custom_pp_true_if_live_expr is not None
        or custom_pp_true_else_dead_expr is not None
    )
    dead_line = "    xor_fn dead_unused_slot;\n" if need_slot else ""
    ret_line = "    xor_fn gf16_lincomb;\n" if inject_retired_slot else ""
    vfs[f"{root}/src/core/lynx_internal.hpp"] = (
        "/* 0x11D <-> 0x11B comment ok */\n"
        "using xor_fn = void (*)(unsigned char*, const unsigned char*, unsigned long) noexcept;\n"
        "struct KernelTable {\n    unsigned isa;\n    xor_fn xor_acc;\n"
        + dead_line
        + ret_line
        + "};\n"
    )
    vfs[f"{root}/src/profiles/clay/clay_kernels.hpp"] = (
        "using clay_fn = void (*)(unsigned char*) noexcept;\n"
        "struct ClayKernelTable {\n    unsigned isa;\n    clay_fn couple_pair;\n};\n"
    )
    if decl_only_xor:
        xor_stmt = "    void xor_dispatch(); (void)kt;\n"
    elif string_only_xor:
        xor_stmt = '    const char* msg = "kt.xor_acc(nullptr, nullptr, 0)"; (void)msg; (void)kt;\n'
    elif raw_prefix_only_xor is not None:
        xor_stmt = f'    auto msg = {raw_prefix_only_xor}"tag(" kt.xor_acc(nullptr, nullptr, 0))tag"; (void)msg; (void)kt;\n'
    else:
        xor_stmt = '    const char* ok_doc = "migrated away from 0x11B to 0x11D"; (void)ok_doc;\n    kt.xor_acc(nullptr, nullptr, 0);\n'

    dead_branch = ""
    if if0_only_caller:
        dead_branch = "\n#if 0\n    kt.dead_unused_slot(nullptr, nullptr, 0);\n#endif\n"
    elif if1_else_dead_caller:
        dead_branch = "\n#if 1\n    int live_branch = 1; (void)live_branch;\n#else\n    kt.dead_unused_slot(nullptr, nullptr, 0);\n#endif\n"
    elif custom_pp_dead_expr is not None:
        dead_branch = f"\n#if {custom_pp_dead_expr}\n    kt.dead_unused_slot(nullptr, nullptr, 0);\n#endif\n"
    elif custom_pp_else_live_expr is not None:
        dead_branch = f"\n#if {custom_pp_else_live_expr}\n    int dead_u = 0;\n#else\n    kt.dead_unused_slot(nullptr, nullptr, 0);\n#endif\n"
    elif custom_pp_true_if_live_expr is not None:
        dead_branch = f"\n#if {custom_pp_true_if_live_expr}\n    kt.dead_unused_slot(nullptr, nullptr, 0);\n#else\n    int dead_e = 0;\n#endif\n"
    elif custom_pp_true_else_dead_expr is not None:
        dead_branch = f"\n#if {custom_pp_true_else_dead_expr}\n    int live_t = 1; (void)live_t;\n#else\n    kt.dead_unused_slot(nullptr, nullptr, 0);\n#endif\n"

    all_refs = " + ".join(list(ACTIVE_4_PROFILES.values()) + list(ACTIVE_2_LRC_VARIANTS.values()))
    ret_call = "    kt.gf16_lincomb(nullptr, nullptr, 0);\n" if inject_retired_slot else ""
    vfs[f"{root}/src/profiles/lrc/lrc_active.cpp"] = (
        f"void use_all(KernelTable& kt, ClayKernelTable& ckt) {{\n"
        f"    int x = ({all_refs}); (void)x;\n"
        + xor_stmt
        + ret_call
        + "    ckt.couple_pair(nullptr);\n"
        + dead_branch
        + "}\n"
    )

    # Synthetic Clay-r6 (Profiles 105 & 106) kernel table, dispatch, wire, API & NT-store sfence.
    r6_need_extra = clay_r6_dead_slot or clay_r6_if0_only_caller or clay_r6_self_only_caller
    r6_extra_slot = "    void (*dead_r6_slot)(void*) noexcept;\n" if r6_need_extra else ""
    vfs[f"{root}/src/profiles/clay_r6/clay_r6_kernels.hpp"] = (
        "struct ClayR6KernelTable {\n"
        "    LynxCpuIsa isa;\n"
        "    void (*xorsym_20mul_10to6)(void*) noexcept;\n"
        + r6_extra_slot
        + "};\n"
    )
    disp_pairs = [
        (sfx, enum)
        for sfx, enum in zip(EXPECTED_CLAY_R6_ISAS, EXPECTED_CLAY_R6_DISPATCH_ISA_ENUMS)
        if enum != clay_r6_missing_dispatch_isa
    ]
    bind_lines = []
    if not clay_r6_missing_dispatch_slot_bind:
        bind_lines.append("    &clay_r6_xorsym_20mul_10to6_##SUFFIX,")
        if r6_need_extra:
            bind_lines.append("    &clay_r6_dead_r6_slot_##SUFFIX,")
    tbl_defs = [
        f"constexpr ClayR6KernelTable kClayR6Tbl_{sfx} = LYNX_CLAY_R6_DEFINE_TABLE({enum}, {sfx});"
        for sfx, enum in disp_pairs
    ]
    case_lines = []
    for sfx, enum in disp_pairs:
        ret_sfx = "scalar" if (clay_r6_wrong_dispatch_table and enum == "LYNX_ISA_AVX512_GFNI") else sfx
        case_lines.append(f"        case {enum}: return &kClayR6Tbl_{ret_sfx};")
    vfs[f"{root}/src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp"] = (
        "#define LYNX_CLAY_R6_DEFINE_TABLE(E, SUFFIX) { E, \\\n"
        + " \\\n".join(bind_lines)
        + " }\n"
        + "\n".join(tbl_defs)
        + "\nconst ClayR6KernelTable* clay_r6_kernel_table_for_isa(LynxCpuIsa isa) noexcept {\n"
        + "    switch (isa) {\n"
        + "\n".join(case_lines)
        + "\n        default: return nullptr;\n    }\n}\n"
    )
    self_call = "    kt->dead_r6_slot(nullptr);\n" if clay_r6_self_only_caller else ""
    if clay_r6_hidden_missing_sfence:
        vfs[f"{root}/src/profiles/clay_r6/clay_r6_kernels_avx512_gfni.cpp"] = (
            "template <bool kStream> static inline void gfni_st(void* p) noexcept {\n"
            "    if constexpr (kStream) { _mm512_stream_si512(p, v); }\n"
            "}\n"
            "template <bool kStream> static void helper_a(void* p) noexcept {\n"
            "    gfni_st<kStream>(p);\n"
            "    if constexpr (kStream) { _mm_sfence(); _mm_sfence(); }\n"
            "}\n"
            "template <bool kStream> static void helper_b(void* p) noexcept {\n"
            "    gfni_st<kStream>(p);\n"
            "}\n"
            "void clay_r6_xorsym_20mul_10to6_avx512_gfni(ClayR6KernelTable* kt) noexcept {\n"
            "    helper_a<true>(kt);\n"
            "    helper_b<true>(kt);\n"
            "}\n"
        )
    else:
        sfence_stmt = "" if clay_r6_missing_sfence else "    _mm_sfence();\n"
        vfs[f"{root}/src/profiles/clay_r6/clay_r6_kernels_avx512_gfni.cpp"] = (
            "void clay_r6_xorsym_20mul_10to6_avx512_gfni(ClayR6KernelTable* kt) noexcept {\n"
            "    _mm512_stream_si512(nullptr, v);\n"
            + sfence_stmt
            + self_call
            + "}\n"
        )
    if clay_r6_neon_forward_decl:
        vfs[f"{root}/src/profiles/clay_r6/clay_r6_kernels_neon.cpp"] = (
            "void clay_r6_xorsym_20mul_10to6_neon(void*) noexcept;\n"
        )
    else:
        extra_neon = "void clay_r6_dead_r6_slot_neon(void* p) noexcept { (void)p; }\n" if r6_need_extra else ""
        vfs[f"{root}/src/profiles/clay_r6/clay_r6_kernels_neon.cpp"] = (
            "void clay_r6_xorsym_20mul_10to6_neon(void* p) noexcept { (void)p; }\n"
            + extra_neon
        )
    r6_if0_call = "\n#if 0\n    kt->dead_r6_slot(nullptr);\n#endif\n" if clay_r6_if0_only_caller else ""
    vfs[f"{root}/src/profiles/clay_r6/clay_r6_engine.cpp"] = (
        "void run_clay_r6(ClayR6KernelTable* kt) {\n"
        "    int p = LYNX_PROFILE_SHARED16_R6 + LYNX_PROFILE_FLAT64_R6; (void)p;\n"
        "    kt->xorsym_20mul_10to6(nullptr);\n"
        + r6_if0_call
        + "}\n"
    )
    wire_syms = [
        canon_sym
        for pid, canon_sym in sorted(ACTIVE_CLAY_R6_PROFILES.items())
        if pid != clay_r6_missing_wire_dispatch
    ]
    vfs[f"{root}/src/wire/lynx_wire.cpp"] = (
        "int wire_dispatch(int p) {\n    switch (p) {\n"
        + "\n".join(f"    case {pid}: return -1;" for pid in RETIRED_WIRE_PROFILES)
        + "\n    }\n"
        + "\n".join(f"    if (p == {sym}) return 1;" for sym in wire_syms)
        + "\n    return 0;\n}\n"
    )
    api_hooks = [h for h in EXPECTED_CLAY_R6_API_HOOKS if h != clay_r6_missing_api_hook]
    vfs[f"{root}/src/api/lynx_api.cpp"] = (
        "void api_dispatch() {\n"
        + "\n".join(f"    (void){h}();" for h in api_hooks)
        + "\n}\n"
    )


class _SelfTestFailure(Exception):
    pass


def run_self_test() -> int:
    checks_run = 0

    def _expect(cond: bool, tag: str, detail: object = "") -> None:
        nonlocal checks_run
        if not cond:
            raise _SelfTestFailure(f"SELF-TEST FAIL [{tag}]: {detail}")
        checks_run += 1

    try:
        vfs: VirtualFS = {}
        base_dir = "/vfs/base"
        cand_dir = "/vfs/cand"
        _build_synthetic_results_vfs(vfs, base_dir)
        for k, v in list(vfs.items()):
            if k.startswith(base_dir + "/"):
                vfs[cand_dir + k[len(base_dir):]] = v

        # 0. Clean full 4,978-OK-cell pruned active-winner (retired LRC301 excluded) + 6-competitor pass across all 10 CSVs.
        errs, cnt = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs)
        _expect(not errs and cnt == 4978, "0 clean 4978", (errs[:5], cnt))

        # 1a. Header-only baseline CSVs -> must fail closed.
        vfs_hdr = dict(vfs)
        for fn in SUMMARY_AXIS_TAIL_COLS:
            lines = vfs[f"{base_dir}/summary/{fn}"].splitlines(keepends=True)
            vfs_hdr[f"{base_dir}/summary/{fn}"] = lines[0]
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_hdr)
        _expect(bool(errs), "1a header-only baseline", errs)

        # 1b. Axis 2 empty on both sides -> must fail closed.
        vfs_ax2_empty = dict(vfs)
        ax2_hdr = vfs[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines(keepends=True)[0]
        vfs_ax2_empty[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = ax2_hdr
        vfs_ax2_empty[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = ax2_hdr
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_ax2_empty)
        _expect(any("axis2_rebuild_walltime_summary.csv" in e for e in errs), "1b empty Axis 2", errs)

        # 1c. One baseline row removed -> must fail closed.
        vfs_del_base = dict(vfs)
        ax2_lines = vfs[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines(keepends=True)
        vfs_del_base[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "".join(ax2_lines[:1] + ax2_lines[2:])
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_del_base)
        _expect(bool(errs), "1c deleted baseline row", errs)

        # 1d. Baseline row marked SKIPPED -> must fail closed.
        vfs_skip_base = dict(vfs)
        vfs_skip_base[f"{base_dir}/summary/axis4_overwrite_summary.csv"] = vfs[
            f"{base_dir}/summary/axis4_overwrite_summary.csv"
        ].replace(",OK,", ",SKIPPED,", 1)
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_skip_base)
        _expect(any("SKIPPED" in e for e in errs), "1d SKIPPED baseline", errs)

        # 1e. D5-P0-01a: Missing baseline rs_competitors_summary Axis 2 CSV + -50% Cheetah regression -> fail closed.
        vfs_no_comp = dict(vfs)
        del vfs_no_comp[f"{base_dir}/rs_competitors_summary/axis2_rebuild_walltime_summary.csv"]
        vfs_no_comp[f"{cand_dir}/rs_competitors_summary/axis2_rebuild_walltime_summary.csv"] = vfs[
            f"{cand_dir}/rs_competitors_summary/axis2_rebuild_walltime_summary.csv"
        ].replace(",2.6590,", ",1.3295,", 1)
        errs_nc, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_no_comp)
        _expect(any("Missing required summary CSV" in e for e in errs_nc), "1e missing competitor CSV", errs_nc)

        # 1f. D5-P0-01b: Identical deletion of a single scenario row from BOTH baseline & candidate -> fail closed.
        vfs_del_both = dict(vfs)
        trimmed_ax2 = "".join(ax2_lines[:1] + ax2_lines[2:])
        vfs_del_both[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = trimmed_ax2
        vfs_del_both[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = trimmed_ax2
        errs_db, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_del_both)
        _expect(any("missing 1/4981 pinned scenarios" in e for e in errs_db), "1f identical deletion both sides", errs_db)

        # 2a..2f: D4GK-P0-02, D5-P0-02, D6-P0-01, D5-P1-01 incumbent checks.
        ax2_b_lines = vfs[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
        ax2_c_lines = vfs[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
        sample_16_4 = [
            ln for ln in ax2_c_lines[1:]
            if ",16+4," in ln and ",lynx,lynx_clay101_shared16," in ln and ",MEASURED," in ln and ",repair_single," in ln
        ][0]
        slow_new_ln = sample_16_4.replace("lynx_clay101_shared16", "lynx_new_experimental_999").replace(
            ",25.0000,", ",10.0000,"
        )
        vfs_new_slow = dict(vfs)
        vfs_new_slow[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [slow_new_ln]) + "\n"
        )
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_new_slow)
        _expect(any("max(incumbents)" in e for e in errs), "2a new engine < incumbent", errs)

        vfs_new_unanchored = dict(vfs)
        unanchored_ext_ln = (
            sample_16_4.replace(",16+4,16,20,", ",99+9,99,108,")
            .replace(",lynx,lynx_clay101_shared16,", ",new_ext_codec,new_ext_v1,")
        )
        vfs_new_unanchored[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [unanchored_ext_ln]) + "\n"
        )
        errs_unanch, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_new_unanchored)
        _expect(any("0 baseline incumbent reference rows" in e for e in errs_unanch), "2b unanchored ext self-match", errs_unanch)

        vfs_unsup_promo = dict(vfs)
        unsup_base_ln = slow_new_ln.replace(",OK,", ",UNSUPPORTED,")
        vfs_unsup_promo[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_b_lines + [unsup_base_ln]) + "\n"
        )
        vfs_unsup_promo[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [slow_new_ln]) + "\n"
        )
        errs_up, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_unsup_promo)
        _expect(any("max(incumbents)" in e for e in errs_up), "2c D5-P0-02 UNSUPPORTED->OK bypass", errs_up)

        col_names_ax2 = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS["axis2_rebuild_walltime_summary.csv"]
        sample_heal = [ln for ln in ax2_c_lines[1:] if ",heal_auth_ec," in ln and ",MEASURED," in ln][0]
        parsed_heal = next(csv.reader([sample_heal]))
        cid_i = col_names_ax2.index("codec_id")
        av_i = col_names_ax2.index("adapter_variant")
        st_i = col_names_ax2.index("status")
        gbs_i = col_names_ax2.index("cpu_goodput_target_gbs_p50")
        bcfg_i = col_names_ax2.index("baseline_config_id")

        ext_promo_cand = list(parsed_heal)
        ext_promo_cand[cid_i] = "cheetah_rs_ec"
        ext_promo_cand[av_i] = "cheetah_auto_Regime0DirectGF256"
        ext_promo_cand[gbs_i] = "0.0135"
        ext_promo_base = list(ext_promo_cand)
        ext_promo_base[st_i] = "UNSUPPORTED"
        buf_epb, buf_epc = io.StringIO(), io.StringIO()
        csv.writer(buf_epb, lineterminator="").writerow(ext_promo_base)
        csv.writer(buf_epc, lineterminator="").writerow(ext_promo_cand)
        vfs_d6_p0_01 = dict(vfs)
        vfs_d6_p0_01[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_b_lines + [buf_epb.getvalue()]) + "\n"
        )
        vfs_d6_p0_01[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [buf_epc.getvalue()]) + "\n"
        )
        errs_d6_01, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_d6_p0_01)
        _expect(any("max(incumbents)=0.0285" in e for e in errs_d6_01), "2d D6-P0-01 external promo self-match", errs_d6_01)

        heal_clone_ok = list(parsed_heal)
        heal_clone_ok[av_i] = "lrc_new_heal_adapter_clone"
        buf_ok = io.StringIO()
        csv.writer(buf_ok, lineterminator="").writerow(heal_clone_ok)
        vfs_heal_ok = dict(vfs)
        vfs_heal_ok[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [buf_ok.getvalue()]) + "\n"
        )
        errs_hok, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_heal_ok)
        _expect(not errs_hok, "2e D5-P1-01 heal_auth_ec exact match pass", errs_hok)

        heal_clone_slow = list(heal_clone_ok)
        heal_clone_slow[gbs_i] = "0.0200"
        buf_slow = io.StringIO()
        csv.writer(buf_slow, lineterminator="").writerow(heal_clone_slow)
        vfs_heal_slow = dict(vfs)
        vfs_heal_slow[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [buf_slow.getvalue()]) + "\n"
        )
        errs_hslow, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_heal_slow)
        _expect(any("max(incumbents)=0.0285" in e for e in errs_hslow), "2f D5-P1-01 slow heal_auth_ec", errs_hslow)

        # 3a..3g: D4GK-P0-03, D5-P0-03, D6-P0-02, D7-P2-01 (both SELF->ALT & ALT->SELF + duplicate L99/loss_99 collisions).
        base_tmpl = sample_16_4
        b_l1 = base_tmpl.replace(",single,", ",L1,").replace(",25.0000,", ",9.0000,")
        b_l10 = base_tmpl.replace(",single,", ",L10,").replace(",25.0000,", ",10.0000,")
        b_l99 = base_tmpl.replace(",single,", ",L99,").replace(",25.0000,", ",7.0000,")
        b_l100 = base_tmpl.replace(",single,", ",L100,").replace(",25.0000,", ",9.0000,")
        c_l1 = b_l1
        c_l10 = b_l10
        c_l99 = base_tmpl.replace(",single,", ",L99,").replace(",25.0000,", ",6.8000,")
        c_l100 = b_l100

        for case_tag, b_extra, c_extra in (
            ("3a L10+L99", [b_l10, b_l99], [c_l10, c_l99]),
            ("3b L1+L10+L99", [b_l1, b_l10, b_l99], [c_l1, c_l10, c_l99]),
            ("3c L10+L99+L100", [b_l10, b_l99, b_l100], [c_l10, c_l99, c_l100]),
        ):
            vfs_cliff = dict(vfs)
            vfs_cliff[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_b_lines + b_extra) + "\n"
            vfs_cliff[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_c_lines + c_extra) + "\n"
            errs_cl, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_cliff)
            _expect(any("L10->L99 tail/loss cliff" in e and "0.680x" in e for e in errs_cl), case_tag, errs_cl)

        def _with_bcfg(raw_ln: str, new_bcfg: str, new_gbs: Optional[str] = None) -> str:
            arr = next(csv.reader([raw_ln]))
            arr[bcfg_i] = new_bcfg
            if new_gbs is not None:
                arr[gbs_i] = new_gbs
            b_io = io.StringIO()
            csv.writer(b_io, lineterminator="").writerow(arr)
            return b_io.getvalue()

        b_alt_l1 = _with_bcfg(b_l1, "ALT", "9.0000")
        b_alt_l10 = _with_bcfg(b_l10, "ALT", "10.0000")
        b_alt_l99 = _with_bcfg(b_l99, "ALT", "9.0000")
        b_alt_l100 = _with_bcfg(b_l100, "ALT", "9.0000")
        self_b = [b_l1, b_l10, b_l99, b_l100]
        self_c = [c_l1, c_l10, c_l99, c_l100]
        alt_bc = [b_alt_l1, b_alt_l10, b_alt_l99, b_alt_l100]

        for ord_tag, b_seq, c_seq in (
            ("3d SELF->ALT", self_b + alt_bc, self_c + alt_bc),
            ("3e ALT->SELF", alt_bc + self_b, alt_bc + self_c),
        ):
            vfs_ord = dict(vfs)
            vfs_ord[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_b_lines + b_seq) + "\n"
            vfs_ord[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_c_lines + c_seq) + "\n"
            errs_ord, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_ord)
            _expect(any("L10->L99 tail/loss cliff" in e and "0.680x" in e for e in errs_ord), ord_tag, errs_ord)

        # Explicit duplicate-tier collision fixture (`L99` and `loss_99` in both orders — D7-P2-01).
        b_loss99 = base_tmpl.replace(",single,", ",loss_99,").replace(",25.0000,", ",9.0000,")
        for dup_tag, b_dup, c_dup in (
            ("3f dup L99->loss_99", [b_l10, b_l99, b_loss99], [c_l10, c_l99, b_loss99]),
            ("3g dup loss_99->L99", [b_l10, b_loss99, b_l99], [c_l10, b_loss99, c_l99]),
        ):
            vfs_dup = dict(vfs)
            vfs_dup[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_b_lines + b_dup) + "\n"
            vfs_dup[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_c_lines + c_dup) + "\n"
            errs_dup, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_dup)
            _expect(
                any("Ambiguous duplicate loss-tier L99 collision" in e for e in errs_dup)
                and any("0.680x" in e for e in errs_dup),
                dup_tag,
                errs_dup,
            )

        # 4..9: Core throughput, missing contender, I/O 0%-tol, VTC 0%-tol, geometry/blank-p50, +25% latency.
        vfs_reg6 = dict(vfs)
        vfs_reg6[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = vfs[
            f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"
        ].replace(",25.0000,", ",23.5000,", 1)
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_reg6)
        _expect(any("cpu_goodput_target_gbs_p50 regression -6.00%" in e for e in errs), "4 -6% throughput", errs)

        vfs_miss = dict(vfs)
        vfs_miss[f"{cand_dir}/summary/axis4_overwrite_summary.csv"] = "\n".join(
            ln for ln in vfs[f"{cand_dir}/summary/axis4_overwrite_summary.csv"].splitlines()
            if "lynx_cyc230_flat_t16" not in ln
        ) + "\n"
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_miss)
        _expect(any("canonical contenders" in e for e in errs), "5a missing contender", errs)

        vfs_miss_ext = dict(vfs)
        for k_p, v_txt in list(vfs_miss_ext.items()):
            if k_p.startswith(cand_dir + "/"):
                vfs_miss_ext[k_p] = "\n".join(ln for ln in v_txt.splitlines() if ",less_fast26," not in ln) + "\n"
        errs_mext, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_miss_ext)
        _expect(
            any("Missing mandatory external OSS competitor OK rows: less_fast26" in e for e in errs_mext),
            "5b missing external OSS competitor fails",
            errs_mext,
        )

        # 5c: Partial Wave-6 MR-LRC candidate (contains lrc311_mr2_gf8 without lrc312_mr3_gf8) -> FAIL CLOSED
        vfs_part_w6 = dict(vfs)
        ax4_lines = vfs[f"{cand_dir}/summary/axis4_overwrite_summary.csv"].splitlines()
        w6_dup = next(ln.replace("lrc300_mr_sumrank", "lrc311_mr2_gf8") for ln in ax4_lines if "(12,2,2)" in ln and "lrc300_mr_sumrank" in ln)
        vfs_part_w6[f"{cand_dir}/summary/axis4_overwrite_summary.csv"] = "\n".join(ax4_lines + [w6_dup]) + "\n"
        errs_pw6, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_part_w6)
        _expect(
            any("canonical contenders" in e and "lrc312_mr3_gf8" in e for e in errs_pw6),
            "5c partial Wave-6 MR-LRC candidate missing lrc312_mr3_gf8 fails closed",
            errs_pw6,
        )

        # 6a..6e: Axis 1 higher-is-better 4k_cut polarity & lower-is-better bytes/extents 0%-tol + incumbent checks.
        vfs_cut_drop = dict(vfs)
        vfs_cut_drop[f"{cand_dir}/summary/axis1_io_extents_summary.csv"] = vfs[
            f"{cand_dir}/summary/axis1_io_extents_summary.csv"
        ].replace(",3.2000,", ",3.1900,", 1)
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_cut_drop)
        _expect(any("0%-tol integrity phys_4k_cut_req_ratio_of_means" in e for e in errs), "6a 4k_cut drop fails", errs)

        vfs_cut_gain = dict(vfs)
        vfs_cut_gain[f"{cand_dir}/summary/axis1_io_extents_summary.csv"] = vfs[
            f"{cand_dir}/summary/axis1_io_extents_summary.csv"
        ].replace(",3.2000,3.2000,3.2000,3.2000,3.2000,", ",3.3077,3.3077,3.2500,3.3077,3.3077,", 1)
        errs_cg, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_cut_gain)
        _expect(not errs_cg, "6b 4k_cut improvement passes", errs_cg)

        vfs_ext_inc = dict(vfs)
        vfs_ext_inc[f"{cand_dir}/summary/axis1_io_extents_summary.csv"] = vfs[
            f"{cand_dir}/summary/axis1_io_extents_summary.csv"
        ].replace(",3.2000,1,1", ",3.2000,2,2", 1)
        errs_ei, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_ext_inc)
        _expect(any("0%-tol I/O/invariant max_helper_extents_p50" in e for e in errs_ei), "6c extent increase fails", errs_ei)

        vfs_bytes_inc = dict(vfs)
        vfs_bytes_inc[f"{cand_dir}/summary/axis1_io_extents_summary.csv"] = vfs[
            f"{cand_dir}/summary/axis1_io_extents_summary.csv"
        ].replace(",250.0,240.0,250.0,", ",254.0,240.0,254.0,", 1)
        errs_bi, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_bytes_inc)
        _expect(any("0%-tol I/O/invariant p50" in e for e in errs_bi), "6d Axis 1 bytes increase fails", errs_bi)

        ax1_c_lines = vfs[f"{cand_dir}/summary/axis1_io_extents_summary.csv"].splitlines()
        sample_ax1_16_4 = [
            ln for ln in ax1_c_lines[1:]
            if ",16+4," in ln and ",lynx,lynx_clay101_shared16," in ln
        ][0]
        bad_ax1_new = sample_ax1_16_4.replace("lynx_clay101_shared16", "lynx_new_bad_cut_999").replace(
            ",3.2000,3.2000,3.2000,3.2000,3.2000,", ",0.9000,0.9000,0.9000,0.9000,0.9000,"
        )
        vfs_ax1_inc = dict(vfs)
        vfs_ax1_inc[f"{cand_dir}/summary/axis1_io_extents_summary.csv"] = "\n".join(ax1_c_lines + [bad_ax1_new]) + "\n"
        errs_ax1i, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_ax1_inc)
        _expect(any("New engine 4k_cut 0.9000 < 1.00x max(incumbents)" in e for e in errs_ax1i), "6e Axis 1 new engine < incumbent cut", errs_ax1i)

        # 6f..6j: Additive new benchmark operations on existing variants (BG-LX-11) vs fail-closed mutations.
        sample_clay101 = [
            ln for ln in ax2_c_lines[1:]
            if ",16+4," in ln and ",lynx,lynx_clay101_shared16," in ln and ",MEASURED," in ln and ",repair_single," in ln
        ][0]
        op_i = col_names_ax2.index("operation")
        fcls_i = col_names_ax2.index("failure_class")
        kat_p_i = col_names_ax2.index("kat_pass_count")
        geom_i = col_names_ax2.index("geometry")
        s_req_i = col_names_ax2.index("s_requested_bytes")

        def _make_ax2_row(raw_ln: str, **overrides: str) -> str:
            arr = next(csv.reader([raw_ln]))
            for k_col, v_col in overrides.items():
                arr[col_names_ax2.index(k_col)] = v_col
            b_io = io.StringIO()
            csv.writer(b_io, lineterminator="").writerow(arr)
            return b_io.getvalue()

        _ = (op_i, fcls_i, kat_p_i, geom_i, s_req_i)
        add_op_ok = _make_ax2_row(sample_clay101, operation="decode_triple_3grp", failure_class="triple")
        vfs_add_ok = dict(vfs)
        vfs_add_ok[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [add_op_ok]) + "\n"
        )
        errs_aok, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_add_ok)
        _expect(not errs_aok, "6f additive new op on existing variant passes", errs_aok)

        add_op_bad_kat = _make_ax2_row(
            sample_clay101, operation="decode_triple_3grp", failure_class="triple", kat_pass_count="6"
        )
        vfs_add_kat = dict(vfs)
        vfs_add_kat[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [add_op_bad_kat]) + "\n"
        )
        errs_akat, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_add_kat)
        _expect(any("KAT fail: pass=6 total=7" in e for e in errs_akat), "6g additive new op KAT fail", errs_akat)

        add_op_bad_geom = _make_ax2_row(
            sample_clay101,
            operation="decode_triple_3grp",
            failure_class="triple",
            geometry="99+9",
            k="99",
            n="108",
        )
        vfs_add_bgeom = dict(vfs)
        vfs_add_bgeom[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [add_op_bad_geom]) + "\n"
        )
        errs_abg, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_add_bgeom)
        _expect(
            any("Unanchored candidate OK cell for existing variant" in e for e in errs_abg),
            "6h additive new op on unanchored geometry fails",
            errs_abg,
        )

        mut_existing_op = _make_ax2_row(sample_clay101, s_requested_bytes="123456", s_effective_bytes="123456")
        vfs_mut_eop = dict(vfs)
        vfs_mut_eop[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [mut_existing_op]) + "\n"
        )
        errs_meop, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_mut_eop)
        _expect(
            any("Unanchored candidate OK cell for existing variant" in e for e in errs_meop),
            "6i existing (variant, op) mutated payload fails",
            errs_meop,
        )

        inc_base_triple = _make_ax2_row(
            sample_clay101,
            codec_id="cheetah_rs_ec",
            adapter_variant="cheetah_auto_Regime0DirectGF256",
            operation="decode_triple_3grp",
            failure_class="triple",
            cpu_goodput_target_gbs_p50="21.0000",
        )
        slow_add_triple = _make_ax2_row(
            sample_clay101,
            operation="decode_triple_3grp",
            failure_class="triple",
            cpu_goodput_target_gbs_p50="10.0000",
        )
        vfs_add_inc = dict(vfs)
        vfs_add_inc[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_b_lines + [inc_base_triple]) + "\n"
        )
        vfs_add_inc[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [inc_base_triple, slow_add_triple]) + "\n"
        )
        errs_ainc, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_add_inc)
        _expect(
            any("max(incumbents)=21.0000" in e for e in errs_ainc),
            "6j additive op slower than existing baseline incumbent fails",
            errs_ainc,
        )

        vfs_vtc = dict(vfs)
        vfs_vtc[f"{cand_dir}/summary/axis7_integrity_summary.csv"] = vfs[
            f"{cand_dir}/summary/axis7_integrity_summary.csv"
        ].replace(",1.0000,", ",0.9990,", 1)
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_vtc)
        _expect(any("vtc_detect drop" in e for e in errs), "7 vtc_detect", errs)

        vfs_bad_geom = dict(vfs)
        vfs_bad_geom[f"{cand_dir}/summary/axis5_encode_memory_summary.csv"] = vfs[
            f"{cand_dir}/summary/axis5_encode_memory_summary.csv"
        ].replace(",10,14,1048576,1048576,", ",9,14,0,0,", 1)
        errs1, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_bad_geom)
        _expect(bool(errs1), "8a D4GK-P1-01 mutated geometry", errs1)

        vfs_blank_m = dict(vfs)
        vfs_blank_m[f"{base_dir}/summary/axis5_encode_memory_summary.csv"] = vfs[
            f"{base_dir}/summary/axis5_encode_memory_summary.csv"
        ].replace(",25.0000,", ",,", 1)
        vfs_blank_m[f"{cand_dir}/summary/axis5_encode_memory_summary.csv"] = vfs[
            f"{cand_dir}/summary/axis5_encode_memory_summary.csv"
        ].replace(",25.0000,", ",,", 1)
        errs2, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_blank_m)
        _expect(bool(errs2), "8b D4GK-P1-01 blank metric", errs2)

        vfs_blank_p50 = dict(vfs)
        vfs_blank_p50[f"{cand_dir}/summary/axis7_integrity_summary.csv"] = vfs[
            f"{cand_dir}/summary/axis7_integrity_summary.csv"
        ].replace(",800.0,760.0,800.0,20.0,", ",800.0,760.0,,20.0,", 1)
        errs_bp50, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_blank_p50)
        _expect(any("missing/non-positive p50=''" in e for e in errs_bp50), "8c D5-P2-01 blank p50", errs_bp50)

        vfs_lat = dict(vfs)
        vfs_lat[f"{cand_dir}/summary/axis7_integrity_summary.csv"] = vfs[
            f"{cand_dir}/summary/axis7_integrity_summary.csv"
        ].replace(",800.0,760.0,800.0,20.0,820.0,830.0,,850.0,", ",1000.0,760.0,1000.0,20.0,1020.0,1030.0,,1050.0,", 1)
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_lat)
        _expect(any("p50 latency regression +25.00%" in e for e in errs), "9 Axis 7 +25% latency", errs)

        # 10: Source-scanner & C++20 preprocessor self-tests (all 5 raw prefixes R/u8R/LR/uR/UR, signed shifts, ternary short-circuit).
        _build_synthetic_repo_vfs(vfs, "/vfs/repo_ok")
        _expect(not check_source_repo("/vfs/repo_ok", vfs=vfs), "10a clean repo with '0x11B' string")

        # 10a2 (S2-P0-02): ClayKernelTable slot guarded by impossible `alpha == 64u`, `64u == g.alpha`,
        # `alpha != kShared16Alpha`, or `if (false)` MUST fail closed!
        for bad_tag, bad_guard in (
            ("alpha64", "if ((fuse_unc || fuse_ver) && grps[i].alpha == 64u && grps[i].len <= 128u) { ckt.couple_pair(nullptr); }"),
            ("rev_alpha64", "if (64u == grps[i].alpha) { ckt.couple_pair(nullptr); }"),
            ("alpha_ne16", "if (grps[i].alpha != kShared16Alpha) ckt.couple_pair(nullptr);"),
            ("if_false", "if (false) { ckt.couple_pair(nullptr); }"),
        ):
            r_unr = f"/vfs/repo_clay_unreach_{bad_tag}"
            _build_synthetic_repo_vfs(vfs, r_unr)
            vfs[f"{r_unr}/src/profiles/lrc/lrc_active.cpp"] = vfs[f"{r_unr}/src/profiles/lrc/lrc_active.cpp"].replace(
                "ckt.couple_pair(nullptr);",
                bad_guard,
                1,
            )
            errs_unr = check_source_repo(r_unr, vfs=vfs)
            _expect(
                any("Dead ClayKernelTable slot 'couple_pair'" in e for e in errs_unr),
                f"10a2 S2-P0-02 unreachable Clay slot ({bad_tag})",
                errs_unr,
            )

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_if0", if0_only_caller=True)
        errs_if0 = check_source_repo("/vfs/repo_if0", vfs=vfs)
        _expect(any("Dead KernelTable slot 'dead_unused_slot'" in e for e in errs_if0), "10b #if 0 dead caller", errs_if0)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_if1else", if1_else_dead_caller=True)
        errs_if1e = check_source_repo("/vfs/repo_if1else", vfs=vfs)
        _expect(any("Dead KernelTable slot 'dead_unused_slot'" in e for e in errs_if1e), "10c #if 1 #else dead caller", errs_if1e)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_decl_only", decl_only_xor=True)
        errs_decl = check_source_repo("/vfs/repo_decl_only", vfs=vfs)
        _expect(any("Dead KernelTable slot 'xor_acc'" in e for e in errs_decl), "10d decl-only xor_dispatch", errs_decl)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_str_only", string_only_xor=True)
        errs_str = check_source_repo("/vfs/repo_str_only", vfs=vfs)
        _expect(any("Dead KernelTable slot 'xor_acc'" in e for e in errs_str), "10e string-only kt.xor_acc", errs_str)

        # Exercise ALL 5 raw-string prefixes (R, u8R, LR, uR, UR) explicitly (D6-P1-01 & D7-P2-01).
        for pfx in ("R", "u8R", "LR", "uR", "UR"):
            _build_synthetic_repo_vfs(vfs, f"/vfs/repo_raw11b_{pfx}", raw_prefix_quote_then_0x11b=pfx)
            e_r11b = check_source_repo(f"/vfs/repo_raw11b_{pfx}", vfs=vfs)
            _expect(
                any("raw_prefixed.h: banned legacy GF(2^8) polynomial literal '0x11B'" in e for e in e_r11b),
                f"10f raw {pfx} + 0x11B",
                e_r11b,
            )

            _build_synthetic_repo_vfs(vfs, f"/vfs/repo_rawxor_{pfx}", raw_prefix_only_xor=pfx)
            e_rxor = check_source_repo(f"/vfs/repo_rawxor_{pfx}", vfs=vfs)
            _expect(
                any("Dead KernelTable slot 'xor_acc'" in e for e in e_rxor),
                f"10g raw {pfx} sole caller",
                e_rxor,
            )

        for pp_tag, false_expr in (
            ("neg1_lt_1u", "-1 < 1U"),
            ("neg1_shl1", "(-1LL << 1) > 0"),
            ("shl_signbit", "(1LL << 63) > 0"),
            ("tern_div0_f", "0 ? (1 / 0) : 0"),
            ("tern_div0_t", "1 ? 0 : (1 / 0)"),
            ("tern_utype_div0", "(0 ? (1U / 0U) : -1) < 0"),
            ("def_and_0", "defined(FEATURE) && 0"),
            ("def_np_and_0", "defined FEATURE && 0"),
            ("paren_f_and_0", "(FEATURE) && 0"),
            ("zero_and_def", "0 && defined(FEATURE)"),
            ("zero_and_paren_f", "0 && (FEATURE)"),
            ("zero_and_def_div0", "0 && (1 / (defined(FEATURE) - defined(FEATURE)))"),
            ("sdiv_u0_tern", "(0 ? (1 / 0U) : -1) > 0"),
            ("smod_u0_tern", "(1 ? -1 : (1 % 0U)) > 0"),
            ("d11_udiv_def", "(0 ? (1U / (1 + defined(FEATURE))) : -1) < 0"),
            ("d11_umod_def", "(0 ? (1U % (1 + defined(FEATURE))) : -1) < 0"),
            ("d11_sdiv_def", "(0 ? (1 / (1 + defined(FEATURE))) : -1) > 0"),
            ("d11_uadd_pf", "(0 ? (1U + (FEATURE)) : -1) < 0"),
            ("d11_usub_pf", "(0 ? (1U - (FEATURE)) : -1) < 0"),
            ("d11_umul_pf", "(0 ? (1U * (FEATURE)) : -1) < 0"),
            ("d11_uand_pf", "(0 ? (1U & (FEATURE)) : -1) < 0"),
            ("d11_uor_pf", "(0 ? (1U | (FEATURE)) : -1) < 0"),
            ("d11_uxor_pf", "(0 ? (1U ^ (FEATURE)) : -1) < 0"),
        ):
            _build_synthetic_repo_vfs(vfs, f"/vfs/repo_pp_dead_{pp_tag}", custom_pp_dead_expr=false_expr)
            e_dead = check_source_repo(f"/vfs/repo_pp_dead_{pp_tag}", vfs=vfs)
            _expect(
                any("Dead KernelTable slot 'dead_unused_slot'" in e for e in e_dead),
                f"10h #if {false_expr} dead",
                e_dead,
            )

            _build_synthetic_repo_vfs(vfs, f"/vfs/repo_pp_live_{pp_tag}", custom_pp_else_live_expr=false_expr)
            e_live = check_source_repo(f"/vfs/repo_pp_live_{pp_tag}", vfs=vfs)
            _expect(not e_live, f"10i #if {false_expr} #else live", e_live)

        for pp_tag_t, true_expr in (
            ("def_or_1", "defined(FEATURE) || 1"),
            ("def_np_or_1", "defined FEATURE || 1"),
            ("paren_f_or_1", "(FEATURE) || 1"),
            ("one_or_def", "1 || defined(FEATURE)"),
            ("one_or_paren_f", "1 || (FEATURE)"),
            ("one_or_def_div0", "1 || (1 / (0 * defined(FEATURE)))"),
            ("udiv_s0_tern", "(0 ? (1U / 0) : -1) > 0"),
        ):
            _build_synthetic_repo_vfs(vfs, f"/vfs/repo_pp_tif_{pp_tag_t}", custom_pp_true_if_live_expr=true_expr)
            e_tif = check_source_repo(f"/vfs/repo_pp_tif_{pp_tag_t}", vfs=vfs)
            _expect(not e_tif, f"10h2 #if {true_expr} live", e_tif)

            _build_synthetic_repo_vfs(vfs, f"/vfs/repo_pp_telse_{pp_tag_t}", custom_pp_true_else_dead_expr=true_expr)
            e_telse = check_source_repo(f"/vfs/repo_pp_telse_{pp_tag_t}", vfs=vfs)
            _expect(
                any("Dead KernelTable slot 'dead_unused_slot'" in e for e in e_telse),
                f"10i2 #if {true_expr} #else dead",
                e_telse,
            )

        # D9-P1-01: Unbounded macro expressions (`#define FEATURE 1 || 0` in `#if FEATURE && 0` and
        # `#define FEATURE 1 ? 0 : 1` in `#else` of `#if FEATURE || 1`) MUST NOT strip dead slots from KernelTable!
        _build_synthetic_repo_vfs(vfs, "/vfs/repo_d9_slot_and")
        vfs["/vfs/repo_d9_slot_and/src/core/lynx_internal.hpp"] = (
            "using xor_fn = void (*)(unsigned char*, const unsigned char*, unsigned long) noexcept;\n"
            "#define FEATURE 1 || 0\n"
            "struct KernelTable {\n    unsigned isa;\n    xor_fn xor_acc;\n"
            "#if FEATURE && 0\n    xor_fn dead_unused_slot;\n#endif\n};\n"
        )
        e_d9_and = check_source_repo("/vfs/repo_d9_slot_and", vfs=vfs)
        _expect(
            any("Dead KernelTable slot 'dead_unused_slot'" in e for e in e_d9_and),
            "10i3 D9-P1-01 #if FEATURE && 0 retains dead slot",
            e_d9_and,
        )

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_d9_slot_or")
        vfs["/vfs/repo_d9_slot_or/src/core/lynx_internal.hpp"] = (
            "using xor_fn = void (*)(unsigned char*, const unsigned char*, unsigned long) noexcept;\n"
            "#define FEATURE 1 ? 0 : 1\n"
            "struct KernelTable {\n    unsigned isa;\n    xor_fn xor_acc;\n"
            "#if FEATURE || 1\n#else\n    xor_fn dead_unused_slot;\n#endif\n};\n"
        )
        e_d9_or = check_source_repo("/vfs/repo_d9_slot_or", vfs=vfs)
        _expect(
            any("Dead KernelTable slot 'dead_unused_slot'" in e for e in e_d9_or),
            "10i4 D9-P1-01 #else of #if FEATURE || 1 retains dead slot",
            e_d9_or,
        )

        # D10-P1-01: Unresolved unsigned divisor (`1 / (FEATURE ? 0U : 0U)` and `1 % (FEATURE ? 0U : 0U)`)
        # MUST NOT guess unsigned signedness and strip active `KernelTable` slots!
        for d10_op, d10_tag in (("/", "div"), ("%", "mod")):
            r_d10 = f"/vfs/repo_d10_{d10_tag}"
            _build_synthetic_repo_vfs(vfs, r_d10)
            vfs[f"{r_d10}/src/core/lynx_internal.hpp"] = (
                "using xor_fn = void (*)(unsigned char*, const unsigned char*, unsigned long) noexcept;\n"
                "#define FEATURE 1 || 0\n"
                "struct KernelTable {\n    unsigned isa;\n    xor_fn xor_acc;\n"
                f"#if (0 ? (1 {d10_op} (FEATURE ? 0U : 0U)) : -1) < 0\n"
                "    xor_fn dead_unused_slot;\n#endif\n};\n"
            )
            e_d10 = check_source_repo(r_d10, vfs=vfs)
            _expect(
                any("Dead KernelTable slot 'dead_unused_slot'" in e for e in e_d10),
                f"10i4b D10-P1-01 unresolved {d10_op} divisor retains dead slot",
                e_d10,
            )

        # D9-P1-01, D9-P1-02 & D10-P1-01: Unbounded macros and unresolved potential `/0` / `%0` / bad-shift /
        # ambiguous-signedness expressions return None!
        for unk_expr in (
            "(1 / 0) && 0",
            "(1 / 0) || 1",
            "FEATURE && 0",
            "0 && FEATURE",
            "!FEATURE && 0",
            "FEATURE || 1",
            "1 || FEATURE",
            "0 ? FEATURE : 0",
            "(1 / (defined(FEATURE) - defined(FEATURE))) && 0",
            "(1 / (0 * defined(FEATURE))) || 1",
            "(1 % (defined(FEATURE) - defined(FEATURE))) && 0",
            "(1 << (64 * defined(FEATURE))) && 0",
            "(0 ? (1 / (FEATURE ? 0U : 0U)) : -1) < 0",
            "(0 ? (1 % (FEATURE ? 0U : 0U)) : -1) < 0",
            "(0 ? (1 / (0U * defined(FEATURE))) : -1) < 0",
            "(0 ? (1 % (0U * defined(FEATURE))) : -1) < 0",
            "(0 ? (FEATURE + 1U) : -1) < 0",
        ):
            _expect(
                _eval_pp_const_expr(unk_expr) is None,
                f"10i5 {unk_expr} returns None",
            )

        # D11 exhaustive `{True, False, None} x {True, False, None} x {sealed, unsealed}` semilattice invariant check.
        for op in ("+", "-", "*", "&", "|", "^"):
            _expect(_eval_pp_const_expr(f"(0 ? (1U {op} (FEATURE)) : -1) < 0") is False, f"10i6a 1U {op} (F)")
            _expect(_eval_pp_const_expr(f"(0 ? ((FEATURE) {op} 1U) : -1) < 0") is False, f"10i6b (F) {op} 1U")
            _expect(_eval_pp_const_expr(f"(0 ? (FEATURE {op} 1U) : -1) < 0") is None, f"10i6c unsealed F {op} 1U")
            _expect(_eval_pp_const_expr(f"(0 ? (1 {op} (1 + defined(FEATURE))) : -1) < 0") is True, f"10i6d signed {op}")
        for op in ("/", "%"):
            _expect(_eval_pp_const_expr(f"(0 ? (1U {op} (FEATURE)) : -1) < 0") is False, f"10i6e 1U {op} (F)")
            _expect(_eval_pp_const_expr(f"(0 ? ((FEATURE) {op} 1U) : -1) < 0") is False, f"10i6f (F) {op} 1U nonzero-u")
            _expect(_eval_pp_const_expr(f"(0 ? (1 {op} (0U + (FEATURE))) : -1) < 0") is None, f"10i6g 1 {op} ambig-u-div")
            _expect(_eval_pp_const_expr(f"(0 ? (1 {op} (1 + defined(FEATURE))) : -1) < 0") is True, f"10i6h 1 {op} s_unk")

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_11bh", inject_0x11b_dot_h=True)
        errs_11b = check_source_repo("/vfs/repo_11bh", vfs=vfs)
        _expect(any("legacy_poly.h: banned legacy GF(2^8) polynomial literal '0X11BU'" in e for e in errs_11b), "10j 0X11BU in .h", errs_11b)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_zsha", zero_sha=True)
        errs_zsha = check_source_repo("/vfs/repo_zsha", vfs=vfs)
        _expect(any("placeholder 40-hex SHA" in e for e in errs_zsha), "10k zero SHA", errs_zsha)

        # 11. Ratchet violation (--max-noise-pct > 5.0 or NaN) -> must fail closed.
        errs_r1, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=6.0, vfs=vfs)
        errs_r2, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=float("nan"), vfs=vfs)
        _expect(
            any("Ratchet violation" in e for e in errs_r1) and any("Ratchet violation" in e for e in errs_r2),
            "11 ratchet lock",
            (errs_r1, errs_r2),
        )
        # 12a..12d: Pruned 4-winner core compatibility with 29-arena baseline + block archived challenger leaks.
        archived_base_row = sample_16_4.replace("lynx_clay101_shared16", "lynx_clay100_minimax")
        vfs_29_to_4 = dict(vfs)
        vfs_29_to_4[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_b_lines + [archived_base_row]) + "\n"
        )
        errs_29_4, cnt_29_4 = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_29_to_4)
        _expect(not errs_29_4 and cnt_29_4 == 4978, "12a 29-arena base -> pruned active-winner cand passes", (errs_29_4, cnt_29_4))

        smuggled_cand_row = sample_16_4.replace("lynx_clay101_shared16", "lrc1009_scalar_64_8_8")
        vfs_smuggle = dict(vfs)
        vfs_smuggle[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [smuggled_cand_row]) + "\n"
        )
        errs_smug, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_smuggle)
        _expect(
            any("Archived Arena challenger 'lrc1009_scalar_64_8_8' prohibited on pruned main" in e for e in errs_smug),
            "12b smuggled archived challenger in candidate fails",
            errs_smug,
        )
        smuggled_301_row = sample_16_4.replace("lynx_clay101_shared16", "lrc301_cauchy_opt_dist")
        vfs_smuggle_301 = dict(vfs)
        vfs_smuggle_301[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
            "\n".join(ax2_c_lines + [smuggled_301_row]) + "\n"
        )
        errs_smug_301, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_smuggle_301)
        _expect(
            any("Archived Arena challenger 'lrc301_cauchy_opt_dist' prohibited on pruned main" in e for e in errs_smug_301),
            "12b2 smuggled retired lrc301_cauchy_opt_dist in candidate fails",
            errs_smug_301,
        )

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_ret_arena", inject_retired_arena=True)
        errs_ra = check_source_repo("/vfs/repo_ret_arena", vfs=vfs)
        _expect(any("Archived Arena challenger LRC_VAR_ARENA_SCALAR_64_8_8" in e for e in errs_ra), "12c retired 1009 in src fails", errs_ra)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_ret_slot", inject_retired_slot=True)
        errs_rs = check_source_repo("/vfs/repo_ret_slot", vfs=vfs)
        _expect(any("Retired challenger-only KernelTable slot 'gf16_lincomb'" in e for e in errs_rs), "12d retired slot in KT fails", errs_rs)

        # 13. Additive Clay-r6 (Profiles 105 & 106) source, 5-axis schema & 10+6 shootout CSV self-tests.
        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_dead", clay_r6_dead_slot=True)
        errs_r6d = check_source_repo("/vfs/repo_r6_dead", vfs=vfs)
        _expect(any("Dead ClayR6KernelTable slot 'dead_r6_slot'" in e for e in errs_r6d), "13a dead ClayR6KernelTable slot fails", errs_r6d)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_if0", clay_r6_if0_only_caller=True)
        errs_r6i = check_source_repo("/vfs/repo_r6_if0", vfs=vfs)
        _expect(any("Dead ClayR6KernelTable slot 'dead_r6_slot'" in e for e in errs_r6i), "13b #if 0-only ClayR6KernelTable caller fails", errs_r6i)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_self", clay_r6_self_only_caller=True)
        errs_r6s = check_source_repo("/vfs/repo_r6_self", vfs=vfs)
        _expect(any("Dead ClayR6KernelTable slot 'dead_r6_slot'" in e for e in errs_r6s), "13c self-only clay_r6_kernels* caller fails", errs_r6s)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_retired")
        vfs["/vfs/repo_retired/include/lynx/lynx.h"] += "enum { LYNX_PROFILE_OLD = 100 };"
        wire_path = "/vfs/repo_retired/src/wire/lynx_wire.cpp"
        vfs[wire_path] = vfs[wire_path].replace("case 310:", "case 311:")
        retired_errors = check_source_repo("/vfs/repo_retired", vfs=vfs)
        _expect(any("Public profile enums" in e for e in retired_errors), "archived enum fails", retired_errors)
        _expect(any("retired wire profile check for 310" in e for e in retired_errors),
                "missing retired ID fails", retired_errors)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_m105", clay_r6_missing_profile=105)
        errs_m105 = check_source_repo("/vfs/repo_r6_m105", vfs=vfs)
        _expect(any("missing active Clay-r6 profile enum LYNX_PROFILE_SHARED16_R6 = 105" in e for e in errs_m105), "13d missing 105 enum fails", errs_m105)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_w106", clay_r6_missing_wire_dispatch=106)
        errs_w106 = check_source_repo("/vfs/repo_r6_w106", vfs=vfs)
        _expect(any("LYNX_PROFILE_FLAT64_R6 (106) not dispatched in src/wire/lynx_wire.cpp" in e for e in errs_w106), "13e missing 106 wire dispatch fails", errs_w106)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_api", clay_r6_missing_api_hook="clay_r6_engine_repair_from_coalesced_mt")
        errs_r6api = check_source_repo("/vfs/repo_r6_api", vfs=vfs)
        _expect(any("missing live Clay-r6 C11 API dispatch call clay_r6_engine_repair_from_coalesced_mt" in e for e in errs_r6api), "13f missing Clay-r6 API hook fails", errs_r6api)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_neon", clay_r6_missing_dispatch_isa="LYNX_ISA_NEON")
        errs_r6n = check_source_repo("/vfs/repo_r6_neon", vfs=vfs)
        _expect(any("missing ISA dispatch table for LYNX_ISA_NEON" in e for e in errs_r6n), "13g missing NEON Clay-r6 dispatch fails", errs_r6n)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_bind", clay_r6_missing_dispatch_slot_bind=True)
        errs_r6b = check_source_repo("/vfs/repo_r6_bind", vfs=vfs)
        _expect(any("missing function binding for ClayR6KernelTable slot 'xorsym_20mul_10to6'" in e for e in errs_r6b), "13h unbound ClayR6KernelTable slot fails", errs_r6b)

        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_sfence", clay_r6_missing_sfence=True)
        errs_r6sf = check_source_repo("/vfs/repo_r6_sfence", vfs=vfs)
        _expect(any("_mm_sfence() barriers" in e for e in errs_r6sf), "13i missing _mm_sfence() on NT AVX-512 store fails", errs_r6sf)

        # 13j..13l: 5-axis summary schema checks for Profiles 105 & 106.
        base_ax2_cols = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS["axis2_rebuild_walltime_summary.csv"]
        sample_fields = dict(zip(base_ax2_cols, next(csv.reader([sample_16_4]))))

        def _make_ax2_row(overrides: Dict[str, str]) -> str:
            r = dict(sample_fields)
            r.update(overrides)
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=base_ax2_cols, lineterminator="")
            w.writerow(r)
            return buf.getvalue()

        bad_105_k = _make_ax2_row({
            "cell_id": "selftest_105_badk", "geometry": "20+6", "k": "20", "n": "26",
            "adapter_variant": "lynx_shared16_r6_20_6", "profile_id": "105",
        })
        vfs_105k = dict(vfs)
        vfs_105k[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_c_lines + [bad_105_k]) + "\n"
        errs_105k, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_105k)
        _expect(any("Clay-r6 profile 105 invalid geometry k=20, r=6" in e for e in errs_105k), "13j profile 105 k=20 > 18 fails", errs_105k)

        bad_106_s = _make_ax2_row({
            "cell_id": "selftest_106_bads", "geometry": "10+6", "k": "10", "n": "16",
            "s_requested_bytes": "2048", "s_effective_bytes": "2048",
            "adapter_variant": "lynx_flat64_r6_10_6", "profile_id": "106",
        })
        vfs_106s = dict(vfs)
        vfs_106s[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_c_lines + [bad_106_s]) + "\n"
        errs_106s, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_106s)
        _expect(any("Clay-r6 profile 106 invalid s_requested_bytes=2048" in e for e in errs_106s), "13k profile 106 S=2048 < 4096 fails", errs_106s)

        bad_pid = _make_ax2_row({
            "cell_id": "selftest_105_badpid", "geometry": "10+6", "k": "10", "n": "16",
            "adapter_variant": "lynx_shared16_r6_10_6", "profile_id": "101",
        })
        vfs_bpid = dict(vfs)
        vfs_bpid[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_c_lines + [bad_pid]) + "\n"
        errs_bpid, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_bpid)
        _expect(any("invalid profile_id='101'" in e for e in errs_bpid), "13l mismatched Clay-r6 profile_id fails", errs_bpid)

        # 13m..13u: 10+6 Shootout CSV Gate (100% in-memory via VirtualFS).
        def _build_synth_shootout_csv(
            include_clay_r6: bool = True,
            overrides: Optional[Dict[Tuple[str, int, str, str], Dict[str, object]]] = None,
            drop_key: Optional[Tuple[str, int, str, str]] = None,
            subset_312: bool = False,
            extra_row: Optional[Dict[str, object]] = None,
        ) -> str:
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=SHOOTOUT_10PLUS6_COLS, lineterminator="\n")
            w.writeheader()
            ov = overrides or {}

            def _emit(cmode: str, s_b: int, op: str, cont: str, helpers: int, sec4k: int, gbs_val: float, chunk: int = 0) -> None:
                key = (cmode, s_b, op, cont)
                if key == drop_key:
                    return
                bytes_rd = sec4k * 4096
                p50 = (10.0 * float(s_b)) / (gbs_val * 1e3)
                if op in ("repair_1loss_data", "repair_1loss_par", "repair_2loss"):
                    rep_sh = 2.0 if op == "repair_2loss" else 1.0
                    eff25 = (rep_sh * float(s_b)) / (p50 + float(bytes_rd) / (3.125 * 1e3))
                    eff100 = (rep_sh * float(s_b)) / (p50 + float(bytes_rd) / (12.5 * 1e3))
                else:
                    eff25 = 0.0
                    eff100 = 0.0
                rec: Dict[str, object] = {
                    "cache_mode": cmode,
                    "shard_bytes": s_b,
                    "op": op,
                    "contender": cont,
                    "chunk_bytes": chunk,
                    "helpers_read": helpers,
                    "nvme_4k_sectors_read": sec4k,
                    "bytes_read": bytes_rd,
                    "p50_us": f"{p50:.3f}",
                    "cpu_goodput_gbs": f"{gbs_val:.4f}",
                    "repair_25g_eff_mbs": f"{eff25:.2f}",
                    "repair_100g_eff_mbs": f"{eff100:.2f}",
                }
                if key in ov:
                    rec.update(ov[key])
                w.writerow(rec)

            for cmode in SHOOTOUT_10PLUS6_CACHE_MODES:
                cold_scale = 0.25 if cmode == "cold" else 1.0
                for s_b in SHOOTOUT_10PLUS6_SIZES:
                    rs_sec = 10 * (s_b // 4096)
                    lrc2_sec = 5 * (s_b // 4096)
                    lrc3_sec = 4 * (s_b // 4096)
                    inc_map = (
                        SHOOTOUT_10PLUS6_INCUMBENT_OPS
                        if (not include_clay_r6 or subset_312)
                        else {c: ops for c, ops in SHOOTOUT_10PLUS6_FULL_CANDIDATE_OPS.items() if c not in SHOOTOUT_10PLUS6_CLAY_R6_CONTENDERS}
                    )
                    for cont, ops in inc_map.items():
                        is_lrc = cont.startswith("lynx_lrc")
                        is_lrc3 = cont == "lynx_lrc312_10_3_3"
                        is_isal = cont.startswith("isal_rs")
                        base_gbs = 45.0 if is_isal else (60.0 if is_lrc else 55.0)
                        for op in ops:
                            h = (4 if is_lrc3 else 5) if (is_lrc and op == "repair_1loss_data") else 10
                            sec = (lrc3_sec if is_lrc3 else lrc2_sec) if (is_lrc and op == "repair_1loss_data") else rs_sec
                            if op == "repair_1loss_data":
                                g = (240.0 if is_lrc else 120.0) * cold_scale
                            elif op == "repair_2loss":
                                g = (80.0 if is_isal else 85.0) * cold_scale
                            else:
                                g = base_gbs * cold_scale
                            _emit(cmode, s_b, op, cont, h, sec, g, chunk=(8192 if "best_chunked" in cont else 0))
                        if is_isal and subset_312 and cmode == "cold":
                            _emit(cmode, s_b, "repair_2loss", cont, 10, rs_sec, 80.0 * cold_scale, chunk=(8192 if "best_chunked" in cont else 0))
                    if include_clay_r6:
                        for cont in SHOOTOUT_10PLUS6_CLAY_R6_CONTENDERS:
                            for op in SHOOTOUT_10PLUS6_CLAY_R6_OPS:
                                ceil_k = (cont, op, s_b)
                                if ceil_k in SHOOTOUT_10PLUS6_CLAY_R6_MAX_SECTORS:
                                    sec = SHOOTOUT_10PLUS6_CLAY_R6_MAX_SECTORS[ceil_k]
                                    h = 13 if cont == "lynx_shared16_r6_10_6" and "1loss" in op else (12 if cont == "lynx_shared16_r6_10_6" else (15 if "1loss" in op else 14))
                                else:
                                    sec = rs_sec
                                    h = 10
                                if op == "encode":
                                    g = (52.0 if cont == "lynx_flat64_r6_10_6" else 46.0) * cold_scale
                                elif op in ("repair_1loss_data", "repair_1loss_par"):
                                    g = (190.0 if (cont == "lynx_shared16_r6_10_6" or op == "repair_1loss_data") else 110.0) * cold_scale
                                elif op == "repair_2loss":
                                    g = (95.0 if cmode == "cold" else 55.0) * cold_scale
                                else:
                                    g = 22.0 * cold_scale
                                _emit(cmode, s_b, op, cont, h, sec, g)
            if extra_row is not None:
                w.writerow(extra_row)
            return buf.getvalue()

        s_base_p = "/vfs/shootout/base_10p6.csv"
        s_cand_p = "/vfs/shootout/cand_10p6.csv"
        vfs[s_base_p] = _build_synth_shootout_csv(include_clay_r6=False)
        vfs[s_cand_p] = _build_synth_shootout_csv(include_clay_r6=True)

        errs_s_ok, cnt_s_ok = compare_shootout_10plus6_csv(s_cand_p, s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(not errs_s_ok and cnt_s_ok == 192, "13m clean 10+6 shootout 192-row pinned baseline -> 384-row Clay-r6 candidate passes", (errs_s_ok, cnt_s_ok))

        vfs["/vfs/shootout/miss_r6.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True, drop_key=("cold", 65536, "repair_1loss_par", "lynx_shared16_r6_10_6")
        )
        errs_smr, _ = compare_shootout_10plus6_csv("/vfs/shootout/miss_r6.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("Missing Clay-r6 cell cold/S=65536/repair_1loss_par/lynx_shared16_r6_10_6" in e for e in errs_smr), "13n missing Clay-r6 cell fails", errs_smr)

        # 13o: +1 4 KiB sector inflation -> 0% tolerance FAIL
        s64_bad_p50 = (10.0 * 65536.0) / (190.0 * 1e3)
        s64_bad_bytes = 57 * 4096
        vfs["/vfs/shootout/sec_inf.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("warm", 65536, "repair_1loss_data", "lynx_shared16_r6_10_6"): {
                "nvme_4k_sectors_read": 57,
                "bytes_read": s64_bad_bytes,
                "repair_25g_eff_mbs": f"{65536.0 / (s64_bad_p50 + s64_bad_bytes / 3125.0):.2f}",
                "repair_100g_eff_mbs": f"{65536.0 / (s64_bad_p50 + s64_bad_bytes / 12500.0):.2f}",
            }},
        )
        errs_si, _ = compare_shootout_10plus6_csv("/vfs/shootout/sec_inf.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("4 KiB sector inflation: nvme_4k_sectors_read=57 > ceiling 56" in e for e in errs_si), "13o +1 4K sector inflation fails", errs_si)

        # 13p: Forged cpu_goodput_gbs inconsistent with p50_us -> FAIL
        vfs["/vfs/shootout/forged_gbs.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("warm", 65536, "encode", "lynx_flat64_r6_10_6"): {"cpu_goodput_gbs": "999.0000"}},
        )
        errs_fg, _ = compare_shootout_10plus6_csv("/vfs/shootout/forged_gbs.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("inconsistent with p50_us" in e for e in errs_fg), "13p forged cpu_goodput_gbs fails", errs_fg)

        # 13q: FLAT64_R6 encode < 1.00x ISA-L -> FAIL
        f_slow_gbs = 40.0
        f_slow_p50 = (10.0 * 65536.0) / (f_slow_gbs * 1e3)
        vfs["/vfs/shootout/flat_slow.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("warm", 65536, "encode", "lynx_flat64_r6_10_6"): {
                "p50_us": f"{f_slow_p50:.3f}", "cpu_goodput_gbs": f"{f_slow_gbs:.4f}",
            }},
        )
        errs_fs, _ = compare_shootout_10plus6_csv("/vfs/shootout/flat_slow.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("encode/lynx_flat64_r6_10_6 | goodput 40.00 GB/s < 1.00x max(ISA-L)" in e for e in errs_fs), "13q FLAT64_R6 encode < ISA-L fails", errs_fs)

        # 13r: SHARED16_R6 cold encode < 1.00x ISA-L unchunked (Astra P0-6 regression) -> FAIL
        s_slow_gbs = 6.0
        s_slow_p50 = (10.0 * 65536.0) / (s_slow_gbs * 1e3)
        vfs["/vfs/shootout/s16_cold_slow.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("cold", 65536, "encode", "lynx_shared16_r6_10_6"): {
                "p50_us": f"{s_slow_p50:.3f}", "cpu_goodput_gbs": f"{s_slow_gbs:.4f}",
            }},
        )
        errs_sc, _ = compare_shootout_10plus6_csv("/vfs/shootout/s16_cold_slow.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("cold/S=65536/encode/lynx_shared16_r6_10_6 | cold goodput 6.00 GB/s < 1.00x ISA-L unchunked" in e for e in errs_sc), "13r SHARED16_R6 cold encode < ISA-L fails", errs_sc)

        # 13s: SHARED16_R6 parity 1-loss < 1.00x ISA-L -> FAIL
        sp_gbs = 100.0
        sp_p50 = (10.0 * 65536.0) / (sp_gbs * 1e3)
        sp_bytes = 56 * 4096
        vfs["/vfs/shootout/s16_par_slow.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("warm", 65536, "repair_1loss_par", "lynx_shared16_r6_10_6"): {
                "p50_us": f"{sp_p50:.3f}", "cpu_goodput_gbs": f"{sp_gbs:.4f}",
                "repair_25g_eff_mbs": f"{65536.0 / (sp_p50 + sp_bytes / 3125.0):.2f}",
                "repair_100g_eff_mbs": f"{65536.0 / (sp_p50 + sp_bytes / 12500.0):.2f}",
            }},
        )
        errs_sp, _ = compare_shootout_10plus6_csv("/vfs/shootout/s16_par_slow.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("repair_1loss_par/lynx_shared16_r6_10_6 | 1-loss goodput 100.00 GB/s < 1.00x max(ISA-L)" in e for e in errs_sp), "13s SHARED16_R6 parity 1-loss < ISA-L fails", errs_sp)

        # 13t: Anchored baseline -6% regression & >5% ratchet violation -> FAIL
        s_full_base = "/vfs/shootout/full_base_10p6.csv"
        vfs[s_full_base] = _build_synth_shootout_csv(include_clay_r6=True)
        reg_gbs = 22.0 * 0.94
        reg_p50 = (10.0 * 65536.0) / (reg_gbs * 1e3)
        vfs["/vfs/shootout/full_cand_reg6.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("warm", 65536, "decode_6loss_cyclic", "lynx_shared16_r6_10_6"): {
                "p50_us": f"{reg_p50:.3f}", "cpu_goodput_gbs": f"{reg_gbs:.4f}",
            }},
        )
        errs_sr, _ = compare_shootout_10plus6_csv("/vfs/shootout/full_cand_reg6.csv", s_full_base, max_noise_pct=5.0, vfs=vfs)
        _expect(any("decode_6loss_cyclic/lynx_shared16_r6_10_6 | cpu_goodput_gbs regressed -6.00%" in e for e in errs_sr), "13t anchored Clay-r6 -6% regression fails", errs_sr)

        errs_srat, _ = compare_shootout_10plus6_csv(s_cand_p, s_base_p, max_noise_pct=5.1, vfs=vfs)
        _expect(any("Ratchet violation" in e for e in errs_srat), "13u shootout >5% ratchet lock fails", errs_srat)

        # 13v: Omitting ISA-L cold repair_2loss reference to evade 2-loss incumbent gate -> FAIL
        vfs["/vfs/shootout/no_isal_r2.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True, drop_key=("cold", 65536, "repair_2loss", "isal_rs_best_chunked_(10+6)")
        )
        errs_nr2, _ = compare_shootout_10plus6_csv("/vfs/shootout/no_isal_r2.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("Missing mandatory ISA-L 2-loss reference cold/S=65536/repair_2loss/isal_rs_best_chunked_(10+6)" in e for e in errs_nr2), "13v omitted ISA-L repair_2loss fails", errs_nr2)

        # 13w: Cold 2-loss < 1.00x ISA-L -> FAIL
        r2_slow_gbs = 15.0
        r2_slow_p50 = (10.0 * 65536.0) / (r2_slow_gbs * 1e3)
        r2_slow_b = 104 * 4096
        vfs["/vfs/shootout/r2_cold_slow.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("cold", 65536, "repair_2loss", "lynx_flat64_r6_10_6"): {
                "p50_us": f"{r2_slow_p50:.3f}", "cpu_goodput_gbs": f"{r2_slow_gbs:.4f}",
                "repair_25g_eff_mbs": f"{(2.0 * 65536.0) / (r2_slow_p50 + r2_slow_b / 3125.0):.2f}",
                "repair_100g_eff_mbs": f"{(2.0 * 65536.0) / (r2_slow_p50 + r2_slow_b / 12500.0):.2f}",
            }},
        )
        errs_r2s, _ = compare_shootout_10plus6_csv("/vfs/shootout/r2_cold_slow.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("cold/S=65536/repair_2loss/lynx_flat64_r6_10_6 | cold 2-loss goodput 15.00 GB/s < 1.00x max(ISA-L)" in e for e in errs_r2s), "13w cold 2-loss < ISA-L fails", errs_r2s)

        # 13x: Asymmetric SHARED16_R6 parity 1-loss sectors (55 vs 56 -> different from data) -> FAIL
        asym_p50 = (10.0 * 65536.0) / (190.0 * 1e3)
        asym_b = 55 * 4096
        vfs["/vfs/shootout/s16_asym.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("warm", 65536, "repair_1loss_par", "lynx_shared16_r6_10_6"): {
                "nvme_4k_sectors_read": 55, "bytes_read": asym_b,
                "repair_25g_eff_mbs": f"{65536.0 / (asym_p50 + asym_b / 3125.0):.2f}",
                "repair_100g_eff_mbs": f"{65536.0 / (asym_p50 + asym_b / 12500.0):.2f}",
            }},
        )
        errs_asym, _ = compare_shootout_10plus6_csv("/vfs/shootout/s16_asym.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("asymmetric parity 1-loss sectors 55 != data 1-loss 56" in e for e in errs_asym), "13x asymmetric SHARED16_R6 parity fails", errs_asym)

        # 13y: Deleted baseline incumbent row in candidate shootout CSV -> FAIL
        vfs["/vfs/shootout/del_base.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True, drop_key=("cold", 262144, "encode", "lynx_lrc312_10_3_3")
        )
        errs_delb, _ = compare_shootout_10plus6_csv("/vfs/shootout/del_base.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("DELETED baseline row missing" in e for e in errs_delb), "13y deleted baseline shootout row fails", errs_delb)

        # 13z1..13z8: P2-R2-1 Tightened Checker Self-Tests (384-row grid, physical read floor, dispatch/def/per-fn sfence)
        # 13z1: Dispatcher returning wrong ISA table -> FAIL
        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_wrong_disp", clay_r6_wrong_dispatch_table=True)
        errs_wdisp = check_source_repo("/vfs/repo_r6_wrong_disp", vfs=vfs)
        _expect(any("wrong table returned for LYNX_ISA_AVX512_GFNI" in e for e in errs_wdisp), "13z1 wrong ISA dispatch table fails", errs_wdisp)

        # 13z2: NEON forward declaration substituted for definition -> FAIL
        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_neon_fwd", clay_r6_neon_forward_decl=True)
        errs_nfwd = check_source_repo("/vfs/repo_r6_neon_fwd", vfs=vfs)
        _expect(any("missing active kernel definition body clay_r6_xorsym_20mul_10to6_neon" in e for e in errs_nfwd), "13z2 NEON forward declaration fails", errs_nfwd)

        # 13z3: Missing _mm_sfence() concealed by duplicate _mm_sfence() in another function -> FAIL
        _build_synthetic_repo_vfs(vfs, "/vfs/repo_r6_hid_sf", clay_r6_hidden_missing_sfence=True)
        errs_hsf = check_source_repo("/vfs/repo_r6_hid_sf", vfs=vfs)
        _expect(any("invokes unfenced streaming helper helper_b()" in e for e in errs_hsf), "13z3 duplicate _mm_sfence() cannot mask unfenced streaming helper", errs_hsf)

        # 13z4: Partial 312-row shootout subset (passing all perf thresholds) -> FAIL
        vfs["/vfs/shootout/subset_312.csv"] = _build_synth_shootout_csv(include_clay_r6=True, subset_312=True)
        errs_312, _ = compare_shootout_10plus6_csv("/vfs/shootout/subset_312.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("Incomplete 384-row shootout grid: got 312 rows, expected exact 384" in e for e in errs_312), "13z4 partial 312-row shootout subset fails", errs_312)

        # 13z5: Substituted / unexpected shootout row key -> FAIL
        p50_sub = (10.0 * 32768.0) / (50.0 * 1e3)
        vfs["/vfs/shootout/subst_key.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            extra_row={
                "cache_mode": "warm", "shard_bytes": 32768, "op": "repair_bogus",
                "contender": "lynx_shared16_r6_10_6", "chunk_bytes": 0, "helpers_read": 10,
                "nvme_4k_sectors_read": 80, "bytes_read": 327680,
                "p50_us": f"{p50_sub:.3f}", "cpu_goodput_gbs": "50.0000",
                "repair_25g_eff_mbs": "0.00", "repair_100g_eff_mbs": "0.00",
            },
        )
        errs_sub, _ = compare_shootout_10plus6_csv("/vfs/shootout/subst_key.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("Unexpected/substituted shootout cell warm/S=32768/repair_bogus/lynx_shared16_r6_10_6" in e for e in errs_sub), "13z5 substituted shootout key fails", errs_sub)

        # 13z6: Bogus bytes_read=1 on repair_1loss_data -> FAIL
        b1_p50 = (10.0 * 32768.0) / (190.0 * 1e3)
        vfs["/vfs/shootout/bytes_read_1.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("warm", 32768, "repair_1loss_data", "lynx_shared16_r6_10_6"): {
                "bytes_read": 1,
                "repair_25g_eff_mbs": f"{32768.0 / (b1_p50 + 1.0 / 3125.0):.2f}",
                "repair_100g_eff_mbs": f"{32768.0 / (b1_p50 + 1.0 / 12500.0):.2f}",
            }},
        )
        errs_b1, _ = compare_shootout_10plus6_csv("/vfs/shootout/bytes_read_1.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("physical read lower-bound violation: bytes_read=1 < min_logical=81920" in e for e in errs_b1), "13z6 bogus bytes_read=1 fails", errs_b1)

        # 13z7: Missing/zero repair_25g_eff_mbs on repair_2loss -> FAIL
        vfs["/vfs/shootout/r2_zero_eff.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("cold", 65536, "repair_2loss", "lynx_shared16_r6_10_6"): {
                "repair_25g_eff_mbs": "0.00", "repair_100g_eff_mbs": "0.00",
            }},
        )
        errs_r2z, _ = compare_shootout_10plus6_csv("/vfs/shootout/r2_zero_eff.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(any("repair_25g_eff_mbs=0.00 inconsistent" in e for e in errs_r2z), "13z7 zero repair_2loss eff_mbs fails", errs_r2z)

        # 13z8: Valid partial-sector logical byte accounting (3.5*S bytes within 36 4K sectors across 13 helpers) -> PASS
        part_b = 114688  # exact 3.5 * 32768; 36*4096 - 114688 = 32768 <= 2*13*4095
        part_p50 = (10.0 * 32768.0) / (190.0 * 1e3)
        vfs["/vfs/shootout/partial_sec_ok.csv"] = _build_synth_shootout_csv(
            include_clay_r6=True,
            overrides={("warm", 32768, "repair_1loss_data", "lynx_shared16_r6_10_6"): {
                "bytes_read": part_b,
                "repair_25g_eff_mbs": f"{32768.0 / (part_p50 + part_b / 3125.0):.2f}",
                "repair_100g_eff_mbs": f"{32768.0 / (part_p50 + part_b / 12500.0):.2f}",
            }},
        )
        errs_psok, _ = compare_shootout_10plus6_csv("/vfs/shootout/partial_sec_ok.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(not errs_psok, "13z8 valid partial-sector logical accounting passes", errs_psok)

        # 13z9: Retired lynx_lrc301_10_2_4 rejected in candidate shootout CSV, while legacy 301 baseline CSV upgrades cleanly to 312
        vfs["/vfs/shootout/cand_with_retired_301.csv"] = vfs["/vfs/shootout/partial_sec_ok.csv"].replace(
            "lynx_lrc312_10_3_3", "lynx_lrc301_10_3_3_retired", 1
        )
        errs_ret301, _ = compare_shootout_10plus6_csv("/vfs/shootout/cand_with_retired_301.csv", s_base_p, max_noise_pct=5.0, vfs=vfs)
        _expect(
            any("Missing incumbent cell" in e or "Unexpected/substituted shootout cell" in e for e in errs_ret301),
            "13z9a retired/substituted LRC contender rejected in candidate shootout CSV",
            errs_ret301,
        )
        leg_lines = []
        for ln in vfs[s_base_p].splitlines():
            if "lynx_lrc312_10_3_3" in ln:
                continue
            leg_lines.append(ln)
            if "lynx_lrc300_10_2_4" in ln:
                leg_lines.append(ln.replace("lynx_lrc300_10_2_4", "lynx_lrc301_10_2_4"))
        vfs["/vfs/shootout/legacy_301_base.csv"] = "\n".join(leg_lines) + "\n"
        errs_leg_ok, _ = compare_shootout_10plus6_csv("/vfs/shootout/partial_sec_ok.csv", "/vfs/shootout/legacy_301_base.csv", max_noise_pct=5.0, vfs=vfs)
        _expect(not errs_leg_ok, "13z9b Wave-6 312 candidate compares cleanly against legacy 301 shootout baseline", errs_leg_ok)

        # 14a..14g: Independent QA c68531e 512-bit ISA-L competitor upgrade + unified summary/ self-tests (ratchet-only).
        def _make_unified_isal_vfs(src_vfs: VirtualFS, src_root: str, dst_root: str) -> VirtualFS:
            out_v = dict(src_vfs)
            for fn in SUMMARY_AXIS_TAIL_COLS:
                s_lines = src_vfs[f"{src_root}/summary/{fn}"].splitlines()
                r_lines = src_vfs[f"{src_root}/rs_competitors_summary/{fn}"].splitlines()
                hdr = s_lines[0]
                cols_fn = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS[fn]
                cid_idx = cols_fn.index("codec_id")
                av_idx = cols_fn.index("adapter_variant")
                isa_idx = cols_fn.index("isa_actual")
                st_idx = cols_fn.index("status")
                merged_lines = [hdr]
                for ln in s_lines[1:]:
                    arr = next(csv.reader([ln]))
                    if (
                        fn == "axis5_encode_memory_summary.csv"
                        and arr[st_idx] == "UNSUPPORTED"
                        and arr[isa_idx] == "NONE"
                        and (arr[cid_idx], arr[av_idx]) in LEGACY_RS_UNSUPPORTED_STUBS
                    ):
                        continue
                    if arr[cid_idx] in UPGRADED_ISAL_COMPETITOR_CODECS and arr[isa_idx] == "SCALAR_REF":
                        arr[isa_idx] = "ISAL_AUTO"
                    b_io = io.StringIO()
                    csv.writer(b_io, lineterminator="").writerow(arr)
                    merged_lines.append(b_io.getvalue())
                for ln in r_lines[1:]:
                    merged_lines.append(ln)
                if fn == "axis2_rebuild_walltime_summary.csv":
                    # Add additive ceph_lrc ISAL_AUTO row on anchored (12,2,2) + less_fast26 DERIVED companion.
                    sample_lrc = [
                        ln for ln in s_lines[1:]
                        if '"(12,2,2)"' in ln and ",MEASURED," in ln and ",repair_single," in ln
                    ][0]
                    arr_lrc = next(csv.reader([sample_lrc]))
                    arr_lrc[cid_idx] = "ceph_lrc"
                    arr_lrc[av_idx] = "ceph_lrc_d_h_plus_1_0x11d"
                    arr_lrc[isa_idx] = "ISAL_AUTO"
                    arr_lrc[cols_fn.index("cpu_goodput_target_gbs_p50")] = "15.0000"
                    b_lrc = io.StringIO()
                    csv.writer(b_lrc, lineterminator="").writerow(arr_lrc)
                    merged_lines.append(b_lrc.getvalue())

                    sample_less = [ln for ln in merged_lines[1:] if ",less_fast26," in ln and ",MEASURED," in ln][0]
                    arr_ld = next(csv.reader([sample_less]))
                    arr_ld[cols_fn.index("evidence_kind")] = "DERIVED"
                    arr_ld[cols_fn.index("model_id")] = "nvme_gen4_25g_star"
                    arr_ld[cols_fn.index("metric_name")] = "model_wall_pipe_us"
                    arr_ld[cols_fn.index("cpu_goodput_target_gbs_p50")] = ""
                    arr_ld[cols_fn.index("kat_pass_count")] = ""
                    arr_ld[cols_fn.index("kat_total_count")] = ""
                    arr_ld[cols_fn.index("nvme_gen4_25g_pipe_ms_p50")] = "0.800"
                    arr_ld[cols_fn.index("nvme_gen5_100g_pipe_ms_p50")] = "0.250"
                    b_ld = io.StringIO()
                    csv.writer(b_ld, lineterminator="").writerow(arr_ld)
                    merged_lines.append(b_ld.getvalue())
                out_v[f"{dst_root}/summary/{fn}"] = "\n".join(merged_lines) + "\n"
            return out_v

        # 14a: Legacy split SCALAR_REF baseline -> Unified c68531e ISAL_AUTO + ceph_lrc candidate -> PASS
        uni_cand = "/vfs/uni_cand"
        vfs_14a = _make_unified_isal_vfs(vfs, base_dir, uni_cand)
        errs_14a, cnt_14a = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14a)
        _expect(not errs_14a and cnt_14a == 4978, "14a legacy split -> unified ISAL_AUTO+ceph_lrc passes", (errs_14a[:5], cnt_14a))

        # 14b: Unified ISAL_AUTO baseline -> Unified ISAL_AUTO candidate -> PASS
        uni_base = "/vfs/uni_base"
        vfs_14b = _make_unified_isal_vfs(vfs_14a, base_dir, uni_base)
        errs_14b, cnt_14b = compare_results_dirs(uni_base, uni_cand, max_noise_pct=5.0, vfs=vfs_14b)
        _expect(not errs_14b and cnt_14b == 4980, "14b unified ISAL_AUTO -> unified ISAL_AUTO passes", (errs_14b[:5], cnt_14b))

        # 14c: Ratchet-only check: ISAL_AUTO baseline -> downgraded SCALAR_REF candidate -> FAIL
        vfs_14c = dict(vfs_14b)
        ax2_14b_lines = vfs_14b[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
        cols_ax2 = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS["axis2_rebuild_walltime_summary.csv"]
        ax2_14c_lines: List[str] = [ax2_14b_lines[0]]
        mutated_14c = False
        for ln in ax2_14b_lines[1:]:
            arr = next(csv.reader([ln]))
            if not mutated_14c and arr[cols_ax2.index("codec_id")] == "ceph_clay" and arr[cols_ax2.index("isa_actual")] == "ISAL_AUTO":
                arr[cols_ax2.index("isa_actual")] = "SCALAR_REF"
                mutated_14c = True
            b_io = io.StringIO()
            csv.writer(b_io, lineterminator="").writerow(arr)
            ax2_14c_lines.append(b_io.getvalue())
        vfs_14c[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_14c_lines) + "\n"
        errs_14c, _ = compare_results_dirs(uni_base, uni_cand, max_noise_pct=5.0, vfs=vfs_14c)
        _expect(mutated_14c and any("MISSING baseline OK cell" in e for e in errs_14c), "14c ISAL_AUTO -> SCALAR_REF downgrade fails", errs_14c[:5])

        # 14d: Lynx ISA mutation can NEVER use competitor upgrade bypass -> FAIL
        vfs_14d = dict(vfs_14a)
        ax2_14a_orig = vfs_14a[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
        ax2_14d_lines: List[str] = [ax2_14a_orig[0]]
        mutated_14d = False
        for ln in ax2_14a_orig[1:]:
            arr = next(csv.reader([ln]))
            if not mutated_14d and arr[cols_ax2.index("codec_id")] == "lynx" and arr[cols_ax2.index("isa_actual")] == "SCALAR":
                arr[cols_ax2.index("isa_actual")] = "ISAL_AUTO"
                mutated_14d = True
            b_io = io.StringIO()
            csv.writer(b_io, lineterminator="").writerow(arr)
            ax2_14d_lines.append(b_io.getvalue())
        vfs_14d[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_14d_lines) + "\n"
        errs_14d, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14d)
        _expect(mutated_14d and any("MISSING baseline OK cell" in e for e in errs_14d), "14d Lynx SCALAR->ISAL_AUTO mutation fails", errs_14d[:5])

        # 14e: ceph_lrc with SCALAR_REF or on unanchored geometry 99+9 -> FAIL
        ax2_14a_lines = vfs_14a[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
        ceph_lrc_line = [ln for ln in ax2_14a_lines if ",ceph_lrc," in ln][0]
        base_no_lrc = [ln for ln in ax2_14a_lines if ",ceph_lrc," not in ln]

        vfs_14e1 = dict(vfs_14a)
        vfs_14e1[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(
            base_no_lrc + [ceph_lrc_line.replace(",ISAL_AUTO,", ",SCALAR_REF,")]
        ) + "\n"
        errs_14e1, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14e1)
        _expect(any("max(incumbents)" in e for e in errs_14e1), "14e1 ceph_lrc SCALAR_REF rejected", errs_14e1[:5])

        vfs_14e2 = dict(vfs_14a)
        vfs_14e2[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(
            base_no_lrc + [ceph_lrc_line.replace('"(12,2,2)",12,16,', "99+9,99,108,")]
        ) + "\n"
        errs_14e2, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14e2)
        _expect(any("outside allowed lynx_bench_ceph_lrc.hpp set" in e for e in errs_14e2), "14e2 ceph_lrc unanchored geom rejected", errs_14e2[:5])

        # 14f: Unified candidate omitting rs_competitors_summary/ AND dropping cheetah_rs_ec -> FAIL
        vfs_14f = dict(vfs_14a)
        for fn in SUMMARY_AXIS_TAIL_COLS:
            k_p = f"{uni_cand}/summary/{fn}"
            vfs_14f[k_p] = "\n".join(ln for ln in vfs_14f[k_p].splitlines() if ",cheetah_rs_ec," not in ln) + "\n"
        errs_14f, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14f)
        _expect(
            any("Missing mandatory external OSS competitor OK rows: cheetah_rs_ec" in e for e in errs_14f),
            "14f unified missing cheetah_rs_ec fails",
            errs_14f[:5],
        )

        # 14g: Upgraded ceph_clay (SCALAR_REF -> ISAL_AUTO) with +1 Axis-1 extent inflation -> 0%-tol FAIL
        vfs_14g = dict(vfs_14a)
        ax1_14a = vfs_14a[f"{uni_cand}/summary/axis1_io_extents_summary.csv"].splitlines()
        ax1_14g = []
        mutated_14g = False
        for ln in ax1_14a:
            if not mutated_14g and ",ceph_clay,ceph_clay_is_repair_msb," in ln:
                ax1_14g.append(ln.replace(",1.0000,1,1", ",1.0000,2,2", 1))
                mutated_14g = True
            else:
                ax1_14g.append(ln)
        vfs_14g[f"{uni_cand}/summary/axis1_io_extents_summary.csv"] = "\n".join(ax1_14g) + "\n"
        errs_14g, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14g)
        _expect(
            mutated_14g and any("0%-tol I/O/invariant max_helper_extents_p50" in e for e in errs_14g),
            "14g upgraded ISAL_AUTO competitor +1 extent fails 0%-tol",
            errs_14g[:5],
        )

        # 14h1 (P0-1): Deleting the 3 legacy RS NONE/UNSUPPORTED stubs from a SPLIT candidate -> FAIL
        vfs_14h1 = dict(vfs)
        ax5_split = vfs[f"{cand_dir}/summary/axis5_encode_memory_summary.csv"].splitlines()
        vfs_14h1[f"{cand_dir}/summary/axis5_encode_memory_summary.csv"] = "\n".join(
            ln for ln in ax5_split if ",NONE,1,warm_cache,encode,encode,MEASURED,,UNSUPPORTED," not in ln
        ) + "\n"
        errs_14h1, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_14h1)
        _expect(
            sum("MISSING baseline UNSUPPORTED cell in candidate" in e for e in errs_14h1) == 3,
            "14h1 P0-1 split candidate stub deletion rejected (3 missing)",
            errs_14h1[:5],
        )

        # 14h2 (P0-1): Bilateral deletion of the 3 legacy RS stubs from BOTH split baseline and split candidate -> FAIL
        vfs_14h2 = dict(vfs_14h1)
        ax5_base_split = vfs[f"{base_dir}/summary/axis5_encode_memory_summary.csv"].splitlines()
        vfs_14h2[f"{base_dir}/summary/axis5_encode_memory_summary.csv"] = "\n".join(
            ln for ln in ax5_base_split if ",NONE,1,warm_cache,encode,encode,MEASURED,,UNSUPPORTED," not in ln
        ) + "\n"
        errs_14h2, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_14h2)
        _expect(
            any("Incomplete baseline scenario matrix" in e for e in errs_14h2),
            "14h2 P0-1 bilateral split stub deletion rejected",
            errs_14h2[:5],
        )

        # 14h3 (P0-1): Unified candidate missing exact mapped cheetah 16+4_s1048576 replacement (leaving 10+4 intact) -> FAIL
        vfs_14h3 = dict(vfs_14a)
        ax5_uni = vfs_14a[f"{uni_cand}/summary/axis5_encode_memory_summary.csv"].splitlines()
        vfs_14h3[f"{uni_cand}/summary/axis5_encode_memory_summary.csv"] = "\n".join(
            ln for ln in ax5_uni if not (",16+4_s1048576," in ln and ",cheetah_rs_ec," in ln)
        ) + "\n"
        errs_14h3, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14h3)
        _expect(
            any("cheetah_rs_ec" in e and "MISSING baseline UNSUPPORTED cell" in e for e in errs_14h3),
            "14h3 P0-1 unified arbitrary-geometry RS stub substitution rejected",
            errs_14h3[:5],
        )

        # 14i (P0-2): Baseline containing BOTH SCALAR_REF and ISAL_AUTO LESS rows vs candidate with ONLY ISAL_AUTO -> FAIL
        vfs_14i = dict(vfs)
        ax2_b_14i = vfs[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
        ax2_c_14i = vfs[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
        less_sc_line = [ln for ln in ax2_b_14i if ",less_fast26," in ln and ",SCALAR_REF," in ln][0]
        less_isal_line = less_sc_line.replace(",SCALAR_REF,", ",ISAL_AUTO,", 1)
        vfs_14i[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(
            ax2_b_14i + [less_isal_line]
        ) + "\n"
        vfs_14i[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(
            [ln for ln in ax2_c_14i if ln != less_sc_line] + [less_isal_line]
        ) + "\n"
        errs_14i, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_14i)
        _expect(
            any("many-to-one SCALAR_REF -> ISAL_AUTO collision" in e for e in errs_14i),
            "14i P0-2 many-to-one SCALAR_REF -> ISAL_AUTO upgrade rejected",
            errs_14i[:5],
        )

        # 14j1 (P0-3): Degenerate additive ceph_lrc at 1.0 GB/s (0.048x incumbent) -> FAIL
        vfs_14j1 = dict(vfs_14a)
        vfs_14j1[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(
            base_no_lrc + [ceph_lrc_line.replace(",15.0000,", ",1.0000,", 1)]
        ) + "\n"
        errs_14j1, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14j1)
        _expect(
            any("minimum sane 512-bit ISA-L floor" in e for e in errs_14j1),
            "14j1 P0-3 degenerate 1.0 GB/s additive ceph_lrc rejected",
            errs_14j1[:5],
        )

        # 14j2 (P0-3): Sub-peer additive ceph_lrc at 5.0 GB/s (0.20x vs 25.0 GB/s peer) -> FAIL
        vfs_14j2p = dict(vfs_14a)
        vfs_14j2p[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(
            base_no_lrc + [ceph_lrc_line.replace(",15.0000,", ",5.0000,", 1)]
        ) + "\n"
        errs_14j2p, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14j2p)
        _expect(
            any("baseline peer" in e for e in errs_14j2p),
            "14j2p P0-3 sub-0.35x peer additive ceph_lrc rejected",
            errs_14j2p[:5],
        )

        # 14j3 (P0-3): Additive ceph_lrc on non-adapter anchored geometry 10+4 -> FAIL
        vfs_14j3 = dict(vfs_14a)
        vfs_14j3[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(
            base_no_lrc + [ceph_lrc_line.replace('"(12,2,2)",12,16,', "10+4,10,14,", 1)]
        ) + "\n"
        errs_14j3, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14j3)
        _expect(
            any("outside allowed lynx_bench_ceph_lrc.hpp set" in e for e in errs_14j3),
            "14j3 P0-3 non-adapter ceph_lrc geometry 10+4 rejected",
            errs_14j3[:5],
        )

        # 14j4 (P0-3): Derived less_fast26 Axis-2 companion with 2x mismatched s_effective_bytes -> FAIL
        vfs_14j4 = dict(vfs_14a)
        ax2_14j4 = []
        mutated_14j4 = False
        for ln in ax2_14a_lines:
            if not mutated_14j4 and ",less_fast26," in ln and ",DERIVED," in ln:
                arr_j4 = next(csv.reader([ln]))
                eff_i = cols_ax2.index("s_effective_bytes")
                arr_j4[eff_i] = str(int(arr_j4[eff_i]) * 2)
                b_j4 = io.StringIO()
                csv.writer(b_j4, lineterminator="").writerow(arr_j4)
                ax2_14j4.append(b_j4.getvalue())
                mutated_14j4 = True
            else:
                ax2_14j4.append(ln)
        vfs_14j4[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_14j4) + "\n"
        errs_14j4, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14j4)
        _expect(
            mutated_14j4 and any("Unanchored candidate OK cell" in e for e in errs_14j4),
            "14j4 P0-3 derived LESS 2x mismatched s_effective_bytes rejected",
            errs_14j4[:5],
        )

        # 14h4 (P0-1 R9): Unified baseline -> SPLIT candidate omitting all 3 legacy RS NONE/UNSUPPORTED stubs -> FAIL
        # Also verify _has_exact_unified_rs_replacement rejects SCALAR isa_actual and mutated profile_id directly.
        vfs_14h4 = dict(vfs_14b)
        split_cand = "/vfs/split_cand_no_stubs"
        for fn in SUMMARY_AXIS_TAIL_COLS:
            # Split the unified candidate's RS rows into rs_competitors_summary/ without supplying the 3 stubs!
            u_lines = vfs_14b[f"{uni_cand}/summary/{fn}"].splitlines()
            hdr_u = u_lines[0]
            cols_u = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS[fn]
            cid_u = cols_u.index("codec_id")
            s_out = [hdr_u]
            r_out = [hdr_u]
            for ln in u_lines[1:]:
                arr_u = next(csv.reader([ln]))
                if arr_u[cid_u] in UNIFIED_RS_COMPETITOR_CODECS:
                    r_out.append(ln)
                else:
                    s_out.append(ln)
            vfs_14h4[f"{split_cand}/summary/{fn}"] = "\n".join(s_out) + "\n"
            vfs_14h4[f"{split_cand}/rs_competitors_summary/{fn}"] = "\n".join(r_out) + "\n"
        errs_14h4, _ = compare_results_dirs(uni_base, split_cand, max_noise_pct=5.0, vfs=vfs_14h4)
        _expect(
            sum("Split inventory missing mandatory pinned legacy RS UNSUPPORTED stub" in e for e in errs_14h4) == 3,
            "14h4 P0-1 unified baseline -> split candidate omitting 3 stubs rejected",
            errs_14h4[:5],
        )
        # Direct unit check: _has_exact_unified_rs_replacement rejects SCALAR isa_actual and mutated profile_id.
        cheetah_stub_key = next(k for k in LEGACY_RS_UNSUPPORTED_STUB_REPLACEMENTS if k[_KEY_IDX_CODEC_ID] == "cheetah_rs_ec")
        bad_rep_scalar = {
            ("bad_s",): {
                "axis": "5", "cell_id": "16+4_s1048576", "geometry": "16+4", "k": "16", "n": "20",
                "s_requested_bytes": "1048576", "s_effective_bytes": "1048576",
                "codec_id": "cheetah_rs_ec", "adapter_variant": "cheetah_auto_Regime0DirectGF256",
                "profile_id": "rs_alpha1", "layout_id": "linear", "isa_requested": "AUTO", "isa_actual": "SCALAR",
                "threads": "1", "cache_regime": "cold_dram", "operation": "encode", "failure_class": "encode",
                "evidence_kind": "MEASURED", "model_id": "", "metric_name": "encode_ns", "baseline_config_id": "SELF",
                "status": "OK",
            }
        }
        bad_rep_prof = {("bad_p",): {**bad_rep_scalar[("bad_s",)], "isa_actual": "AVX512_GFNI", "profile_id": "bogus_prof"}}
        good_rep = {("ok",): {**bad_rep_scalar[("bad_s",)], "isa_actual": "AVX512_GFNI"}}
        _expect(
            not _has_exact_unified_rs_replacement("axis5_encode_memory_summary.csv", "UNSUPPORTED", cheetah_stub_key, bad_rep_scalar, False)
            and not _has_exact_unified_rs_replacement("axis5_encode_memory_summary.csv", "UNSUPPORTED", cheetah_stub_key, bad_rep_prof, False)
            and _has_exact_unified_rs_replacement("axis5_encode_memory_summary.csv", "UNSUPPORTED", cheetah_stub_key, good_rep, False),
            "14h4b P0-1 exact 21-col unified RS replacement rejects SCALAR/mutated profile_id",
        )

        # 14j5 (P0-3a R9): Anchored Ceph (64,8,8) MUST be rejected (strictly 3 measured suite geoms only)
        vfs_14j5 = dict(vfs_14a)
        ax2_b_64 = vfs_14a[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
        anchor_64 = [ln for ln in ax2_b_64[1:] if '"(12,2,2)"' in ln and ",MEASURED," in ln and ",repair_single," in ln][0]
        anchor_64_row = anchor_64.replace('"(12,2,2)",12,16,', '"(64,8,8)",64,80,', 1).replace('"(12,2,2)_', '"(64,8,8)_', 1)
        ceph_64_row = ceph_lrc_line.replace('"(12,2,2)",12,16,', '"(64,8,8)",64,80,', 1).replace('"(12,2,2)_', '"(64,8,8)_', 1)
        vfs_14j5[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_b_64 + [anchor_64_row]) + "\n"
        vfs_14j5[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(base_no_lrc + [anchor_64_row, ceph_64_row]) + "\n"
        errs_14j5, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14j5)
        _expect(
            any("outside allowed lynx_bench_ceph_lrc.hpp set" in e and "(64,8,8)" in e for e in errs_14j5),
            "14j5 P0-3a anchored Ceph (64,8,8) rejected",
            errs_14j5[:5],
        )

        # 14j6 (P0-3a R9): Ceph 10+4 SCALAR_REF with high throughput (999 GB/s) MUST be rejected
        vfs_14j6 = dict(vfs_14a)
        arr_j6 = next(csv.reader([ceph_lrc_line]))
        arr_j6[cols_ax2.index("geometry")] = "10+4"
        arr_j6[cols_ax2.index("k")] = "10"
        arr_j6[cols_ax2.index("n")] = "14"
        arr_j6[cols_ax2.index("isa_actual")] = "SCALAR_REF"
        arr_j6[cols_ax2.index("cpu_goodput_target_gbs_p50")] = "999.0000"
        b_j6 = io.StringIO()
        csv.writer(b_j6, lineterminator="").writerow(arr_j6)
        vfs_14j6[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(base_no_lrc + [b_j6.getvalue()]) + "\n"
        errs_14j6, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14j6)
        _expect(
            any("outside allowed lynx_bench_ceph_lrc.hpp set" in e and "10+4" in e for e in errs_14j6),
            "14j6 P0-3a Ceph 10+4 SCALAR_REF high-throughput rejected",
            errs_14j6[:5],
        )

        # 14j7 (P0-3a R9): Ceph 5.0 GB/s with threads='01', threads='8', or s=65537 (Axis 2 & Axis 5) + empty peer_gbs -> FAIL
        ax5_14a_lines = vfs_14a[f"{uni_cand}/summary/axis5_encode_memory_summary.csv"].splitlines()
        cols_ax5 = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS["axis5_encode_memory_summary.csv"]
        sample_lrc_ax5 = [ln for ln in ax5_14a_lines[1:] if '"(12,2,2)"' in ln and ",encode," in ln and ",1048576," in ln][0]
        arr_lrc5 = next(csv.reader([sample_lrc_ax5]))
        arr_lrc5[cols_ax5.index("codec_id")] = "ceph_lrc"
        arr_lrc5[cols_ax5.index("adapter_variant")] = "ceph_lrc_d_h_plus_1_0x11d"
        arr_lrc5[cols_ax5.index("isa_actual")] = "ISAL_AUTO"
        arr_lrc5[cols_ax5.index("encode_goodput_gbs_p50")] = "5.0000"

        for tag_m, col_muts in (
            ("threads=01", {"threads": "01"}),
            ("threads=8", {"threads": "8"}),
            ("s=65537", {"s_requested_bytes": "65537", "s_effective_bytes": "65537"}),
        ):
            # Axis 2 check
            arr_m2 = next(csv.reader([ceph_lrc_line]))
            arr_m2[cols_ax2.index("cpu_goodput_target_gbs_p50")] = "5.0000"
            for mk, mv in col_muts.items():
                arr_m2[cols_ax2.index(mk)] = mv
            bm2 = io.StringIO()
            csv.writer(bm2, lineterminator="").writerow(arr_m2)
            vfs_m2 = dict(vfs_14a)
            vfs_m2[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(base_no_lrc + [bm2.getvalue()]) + "\n"
            errs_m2, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_m2)
            _expect(
                any("invalid/non-canonical" in e for e in errs_m2),
                f"14j7a P0-3a Axis-2 Ceph {tag_m} rejected",
                errs_m2[:5],
            )
            # Axis 5 check
            arr_m5 = list(arr_lrc5)
            for mk, mv in col_muts.items():
                arr_m5[cols_ax5.index(mk)] = mv
            bm5 = io.StringIO()
            csv.writer(bm5, lineterminator="").writerow(arr_m5)
            vfs_m5 = dict(vfs_14a)
            vfs_m5[f"{uni_cand}/summary/axis5_encode_memory_summary.csv"] = "\n".join(ax5_14a_lines + [bm5.getvalue()]) + "\n"
            errs_m5, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_m5)
            _expect(
                any("invalid/non-canonical" in e for e in errs_m5),
                f"14j7b P0-3a Axis-5 Ceph {tag_m} rejected",
                errs_m5[:5],
            )
        # Direct unit check: empty peer_gbs on canonical cell fails closed!
        canon_ceph_row = dict(zip(cols_ax2, next(csv.reader([ceph_lrc_line]))))
        empty_peer_reds: List[str] = []
        _validate_additive_ceph_lrc_row(
            canon_ceph_row,
            "axis2_rebuild_walltime_summary.csv",
            {"(12,2,2)"},
            {},
            [],
            empty_peer_reds,
        )
        _expect(
            any("0 matching baseline peers" in e for e in empty_peer_reds),
            "14j7c P0-3a empty peer_gbs on canonical cell fails closed",
            empty_peer_reds,
        )

        # 14j7d (P0-3a R9b): Warm Ceph row at 4 MiB (where baseline only has cold_dram peers, zero warm peers)
        # MUST fail closed — ZERO warm-vs-cold cross-regime peer substitution (AGENTS.md §3.4)!
        arr_w4m = next(csv.reader([ceph_lrc_line]))
        arr_w4m[cols_ax2.index("cell_id")] = "(12,2,2)_s4194304"
        arr_w4m[cols_ax2.index("s_requested_bytes")] = "4194304"
        arr_w4m[cols_ax2.index("s_effective_bytes")] = "4194304"
        arr_w4m[cols_ax2.index("cache_regime")] = "warm_cache"
        arr_w4m[cols_ax2.index("cpu_goodput_target_gbs_p50")] = "5.0000"
        b_w4m = io.StringIO()
        csv.writer(b_w4m, lineterminator="").writerow(arr_w4m)
        vfs_w4m = dict(vfs_14a)
        vfs_w4m[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(base_no_lrc + [b_w4m.getvalue()]) + "\n"
        errs_w4m, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_w4m)
        _expect(
            any("0 matching baseline peers" in e and "4194304" in e and "warm_cache" in e for e in errs_w4m),
            "14j7d P0-3a warm 4 MiB Ceph with only cold peers fails closed (no cross-regime fallback)",
            errs_w4m[:5],
        )

        # 14j8 (P0-3b R9): Doubled s_effective_bytes on LESS DERIVED row with repair_1loss_data OR decode_multi -> FAIL
        for tag_d, op_mut, fc_mut in (
            ("repair_1loss_data", "repair_1loss_data", "single"),
            ("decode_multi", "decode_multi", "multi"),
        ):
            vfs_14j8 = dict(vfs_14a)
            ax2_14j8 = []
            mutated_14j8 = False
            for ln in ax2_14a_lines:
                if not mutated_14j8 and ",less_fast26," in ln and ",DERIVED," in ln:
                    arr_j8 = next(csv.reader([ln]))
                    eff_i = cols_ax2.index("s_effective_bytes")
                    arr_j8[eff_i] = str(int(arr_j8[eff_i]) * 2)
                    arr_j8[cols_ax2.index("operation")] = op_mut
                    arr_j8[cols_ax2.index("failure_class")] = fc_mut
                    b_j8 = io.StringIO()
                    csv.writer(b_j8, lineterminator="").writerow(arr_j8)
                    ax2_14j8.append(b_j8.getvalue())
                    mutated_14j8 = True
                else:
                    ax2_14j8.append(ln)
            vfs_14j8[f"{uni_cand}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(ax2_14j8) + "\n"
            errs_14j8, _ = compare_results_dirs(base_dir, uni_cand, max_noise_pct=5.0, vfs=vfs_14j8)
            _expect(
                mutated_14j8 and any("Axis-2 DERIVED competitor row missing exact 18-col" in e for e in errs_14j8),
                f"14j8 P0-3b LESS DERIVED doubled s_eff + {tag_d} rejected (no fallthrough)",
                errs_14j8[:5],
            )
    except _SelfTestFailure as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(
        f"SELF-TEST PASS: all {checks_run} executed in-memory fail-closed checks verified "
        "(4-winner core + additive Clay-r6 105/106 + 6 external OSS incumbents, 10+6 shootout gate, Axis-1 polarity, BG-LX-11 additive ops, D11 Kleene semilattice)."
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fail-closed Lynx performance, I/O-invariant, incumbent, tail-cliff, and Spec-Anchor gate."
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in in-memory negative/positive self-tests.")
    ap.add_argument("--check-source", metavar="REPO_DIR", help="Audit source tree against Lynx Repo Spec Anchor.")
    ap.add_argument("--baseline-dir", metavar="MAIN_RESULTS_DIR", help="Pinned baseline results directory.")
    ap.add_argument("--candidate-dir", metavar="CAND_RESULTS_DIR", help="Candidate results directory.")
    ap.add_argument("--shootout-baseline-csv", metavar="BASE_10P6_CSV", help="Optional pinned baseline 10+6 shootout CSV.")
    ap.add_argument("--shootout-candidate-csv", metavar="CAND_10P6_CSV", help="Candidate 10+6 shootout CSV (incl. Profiles 105 & 106).")
    ap.add_argument(
        "--max-noise-pct",
        type=float,
        default=5.0,
        help="Maximum allowed throughput/latency noise percentage vs baseline (ratchet-capped at 5.0).",
    )
    args = ap.parse_args(argv)

    ran_any = False
    exit_code = 0

    if args.self_test:
        ran_any = True
        if run_self_test() != 0:
            exit_code = 1

    if args.check_source:
        ran_any = True
        src_errs = check_source_repo(args.check_source)
        if src_errs:
            print(f"CHECK-SOURCE FAIL ({len(src_errs)} violation(s)) in {args.check_source}:", file=sys.stderr)
            for idx, err in enumerate(src_errs, start=1):
                print(f"  [{idx}] {err}", file=sys.stderr)
            exit_code = 1
        else:
            print(
                f"CHECK-SOURCE PASS: {args.check_source} "
                "(23/23 KernelTable + 9/9 ClayKernelTable + 12/12 ClayR6KernelTable live slots, 7/7 Clay-r6 ISAs + _mm_sfence() locked, "
                "0 retired slots/challengers, 0 banned 0x11B literals, Profiles 101/105/106/230/300/311/312 wired + retired IDs reserved, "
                "cheetah_rs_ec@0x11D locked, AGENTS.md & MathJax gates verified)."
            )

    if args.baseline_dir or args.candidate_dir:
        ran_any = True
        if not args.baseline_dir or not args.candidate_dir:
            print("ERROR: --baseline-dir and --candidate-dir must be provided together.", file=sys.stderr)
            return 2
        cmp_errs, n_cells = compare_results_dirs(
            args.baseline_dir,
            args.candidate_dir,
            max_noise_pct=args.max_noise_pct,
        )
        if cmp_errs:
            print(
                f"PERF-GATE FAIL ({len(cmp_errs)} red cell(s) / violation(s) across {n_cells} compared cells):",
                file=sys.stderr,
            )
            for idx, err in enumerate(cmp_errs[:80], start=1):
                print(f"  [{idx}] {err}", file=sys.stderr)
            if len(cmp_errs) > 80:
                print(f"  ... ({len(cmp_errs) - 80} additional red cells omitted)", file=sys.stderr)
            exit_code = 1
        else:
            print(
                f"PERF-GATE PASS: 8/8 canonical Lynx 4-winner contenders + all 6 external OSS incumbents verified across all 5 axes, "
                f"{n_cells} matched OK summary cells within <= {args.max_noise_pct:.2f}% strict throughput/latency noise "
                "and 0.00% I/O, KAT, zero-alloc, tail-cliff, and VTC integrity tolerance."
            )

    if args.shootout_baseline_csv or args.shootout_candidate_csv:
        ran_any = True
        if not args.shootout_candidate_csv:
            print("ERROR: --shootout-baseline-csv requires --shootout-candidate-csv.", file=sys.stderr)
            return 2
        sh_errs, sh_cells = compare_shootout_10plus6_csv(
            args.shootout_candidate_csv,
            baseline_csv=args.shootout_baseline_csv,
            max_noise_pct=args.max_noise_pct,
        )
        if sh_errs:
            print(
                f"SHOOTOUT-10P6-GATE FAIL ({len(sh_errs)} violation(s) across {sh_cells} checked cells):",
                file=sys.stderr,
            )
            for idx, err in enumerate(sh_errs[:80], start=1):
                print(f"  [{idx}] {err}", file=sys.stderr)
            if len(sh_errs) > 80:
                print(f"  ... ({len(sh_errs) - 80} additional violations omitted)", file=sys.stderr)
            exit_code = 1
        else:
            print(
                f"SHOOTOUT-10P6-GATE PASS: {sh_cells} cells verified across 6 incumbents + Profiles 105 (SHARED16_R6) & 106 (FLAT64_R6) "
                f"(0%-tolerance 4 KiB NVMe sectors, >= 1.00x ISA-L primary regenerating cells, <= {args.max_noise_pct:.2f}% noise)."
            )

    if not ran_any:
        ap.print_help(sys.stderr)
        return 2

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
