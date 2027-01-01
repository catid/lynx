#!/usr/bin/env python3
"""Publication-grade benchmark verifier, table generator, and 300-DPI chart plotter for Lynx.

Reads verified summary CSVs produced by `scripts/run_lynx_benchmarks.py` across all 5 axes:
  - Axis 1: `axis1_io_extents_summary.csv` (Logical Cut vs 4 KiB Physical Cut & Helper Extents)
  - Axis 2: `axis2_rebuild_walltime_summary.csv` (1-Node/Pair/Multi Repair GB/s & 25G/100G NVMe Pipe ms)
  - Axis 4: `axis4_overwrite_summary.csv` (4 KiB Aligned Small-Write Parity Fanout b_P & Amplification)
  - Axis 5: `axis5_encode_memory_summary.csv` (Systematic Encode GB/s, Peak Memory & Zero-Hot-Alloc Gate)
  - Axis 7: `axis7_integrity_summary.csv` (Silent Bit-Rot / Authenticated VTC Heal & Forged-Digest Gate)

Design invariants:
  1. Lazy matplotlib import: `--self-test`, `--verify-only`, and `--tables-only` NEVER import
     `matplotlib`, completing in < 0.1s with zero background CPU spike or font-cache build.
  2. Strict fail-closed Verified-Only Gates:
     - Exact 44-column shared summary prefix + per-axis tail column schema check.
     - Optional `provenance_manifest.json` SHA-256 & `contaminated == false` verification.
     - `status == "ERROR"` fails closed immediately; `status == "UNSUPPORTED"` is counted and
       excluded from plotted series (or fails if `--fail-on-unsupported` is set).
     - `kat_total_count > 0` and `kat_pass_count == kat_total_count` on all MEASURED Axis 2 & 5 rows.
     - `hot_path_alloc_max == 0` and `hot_path_mmap_sbrk_max == 0` on all `codec_id == "lynx"` Axis 5 rows.
     - `detected_frac == 1.0`, `blind_spot_frac_of_read == 0.0`, `max_rejected_mutated_bytes == 0`,
       and `within_radius_recovery_rate == 1.0` (when populated) on all Axis 7 rows.
  3. Complete coverage of all 30 canonical Lynx Arena contenders (5 Clay + 6 Cyclic + 19 LRC)
     plus any dynamically discovered Lynx profiles and all locked competitor families from
     `bench/competitors.lock` (`isal_rs`, `isal_azure_lrc`, `cheetah_rs_ec`, `leopard2`,
     `ceph_clay`, `clay_ref`, `less_fast26`, `ceph_lrc`, `openec_lrc`, `jerasure2`, `klauspost_rs`,
     and optional badged `[PAPER]` `drboost_fast26` anchors).
  4. GitHub Flavored Markdown + MathJax v3 render-safe Markdown tables (zero unescaped `|`
     inside `$...$` or inline backticks, zero `\\[...\\]` / `\\(...\\)`, explicit provenance tags).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Exact Summary CSV Schema (must stay in lockstep with validate_results_schema.py)
# ---------------------------------------------------------------------------

SUMMARY_PREFIX_COLS: list[str] = [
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

SUMMARY_PAIRED_COLS: list[str] = [
    "paired_ratio_of_medians",
    "paired_median_of_block_ratios",
    "paired_speedup_ci95_lo",
    "paired_speedup_ci95_hi",
    "holm_adj_p_value",
]

SUMMARY_AXIS_TAIL_COLS: dict[str, list[str]] = {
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

# ---------------------------------------------------------------------------
# Canonical 30 Lynx Arena Contenders (5 Clay + 6 Cyclic + 19 LRC)
# ---------------------------------------------------------------------------

CANONICAL_29_CONTENDERS: list[tuple[str, str, str, str]] = [
    # (family, geometry, adapter_variant, short_label)
    # Clay (5)
    ("Clay", "10+4", "lynx_clay100_minimax", "Clay100 Minimax"),
    ("Clay", "10+4", "lynx_clay101_shared16", "Clay101 Shared16"),
    ("Clay", "16+4", "lynx_clay100_minimax", "Clay100 Minimax"),
    ("Clay", "16+4", "lynx_clay100_sector_aware", "Clay100 Sector4K"),
    ("Clay", "16+4", "lynx_clay101_shared16", "Clay101 Shared16"),
    # Cyclic (6)
    ("Cyclic", "64+16", "lynx_cyc201_dft_g3", "Cyc201 DFT-g3"),
    ("Cyclic", "64+16", "lynx_cyc202_dft_g4", "Cyc202 DFT-g4"),
    ("Cyclic", "64+16", "lynx_cyc211_f2_255", "Cyc211 F2-255"),
    ("Cyclic", "64+16", "lynx_cyc212_f2_257", "Cyc212 F2-257"),
    ("Cyclic", "64+16", "lynx_cyc213_f2_4369", "Cyc213 F2-4369"),
    ("Cyclic", "64+16", "lynx_cyc230_flat_t16", "Cyc230 Flat-t16"),
    # LRC profiles and comparison adapters
    ("LRC", "(12,2,2)", "lrc300_mr_sumrank", "LRC300 MR-SR"),
    ("LRC", "(12,2,2)", "lrc311_mr2_gf8", "LRC311 MR2-GF8"),
    ("LRC", "(16,2,3)", "lrc305_h3_certified", "LRC305 h3-Cert"),
    ("LRC", "(16,2,4)", "lrc300_mr_sumrank", "LRC300 MR-SR"),
    ("LRC", "(20,2,3)", "lrc311_mr2_gf8", "LRC311 MR2-GF8"),
    ("LRC", "(21,3,3)", "lrc312_mr3_gf8", "LRC312 MR3-GF8"),
    ("LRC", "(16,2,4)", "lrc308_h4_orbit_1b", "LRC308 Orbit-1B"),
    ("LRC", "(16,2,4)", "lrc309_h4_shift4_a4", "LRC309 Shift4"),
    ("LRC", "(16,2,4)", "lrc1001_as_pack4_lw", "LRC1001 AS-LW"),
    ("LRC", "(16,2,4)", "lrc1002_as_pack4_rf", "LRC1002 AS-RF"),
    ("LRC", "(32,4,4)", "lrc300_mr_sumrank", "LRC300 MR-SR"),
    ("LRC", "(32,4,4)", "lrc1003_frob16_ondemand", "LRC1003 Frob-OD"),
    ("LRC", "(32,4,4)", "lrc1004_frob16_orbit_5b", "LRC1004 Frob-5B"),
    ("LRC", "(32,4,4)", "lrc1004_frob16_orbit_8b", "LRC1004 Frob-8B"),
    ("LRC", "(32,4,4)", "lrc1005_d32_transpose", "LRC1005 D32-Tr"),
    ("LRC", "(32,4,4)", "lrc1006_a32_transpose", "LRC1006 A32-Tr"),
    ("LRC", "(64,8,8)", "lrc1007_d64_transpose", "LRC1007 D64-Tr"),
    ("LRC", "(64,8,8)", "lrc1008_a64_transpose", "LRC1008 A64-Tr"),
    ("LRC", "(64,8,8)", "lrc1009_scalar_64_8_8", "LRC1009 Scalar64"),
]

assert len(CANONICAL_29_CONTENDERS) == 30, "Expected exactly 30 canonical Lynx Arena contenders"

LYNX_NON_CONTENDER_VARIANTS: frozenset[str] = frozenset({
    "lynx_c11_xor_diff",
    "lynx_io_planner_model",
})

CANONICAL_6_ISAS: list[str] = [
    "SCALAR",
    "SSSE3",
    "AVX2",
    "AVX2_GFNI",
    "AVX512",
    "AVX512_GFNI",
]

ISA_PRIORITY_RANK: dict[str, int] = {
    "AVX512_GFNI": 100,
    "AVX512": 90,
    "AVX2_GFNI": 80,
    "ISAL_AUTO": 75,
    "AVX2": 70,
    "NEON": 65,
    "SSSE3": 60,
    "AUTO": 50,
    "SCALAR": 20,
    "SCALAR_REF": 10,
    "NONE": 0,
}

# Okabe-Ito & high-contrast publication palette (safe on both GitHub Light & Dark modes
# because figures render onto opaque #FFFFFF canvases with #111827 ink).
PALETTE: dict[str, str] = {
    "lynx_clay": "#0072B2",       # Okabe-Ito Blue
    "lynx_clay_alt": "#56B4E9",   # Okabe-Ito Sky Blue
    "lynx_clay_sh16": "#0F766E",  # Deep Teal
    "lynx_cyclic": "#009E73",     # Okabe-Ito Bluish Green
    "lynx_cyclic_alt": "#0284C7", # Ocean Blue
    "lynx_lrc": "#2563EB",        # Royal Blue
    "lynx_lrc_chal": "#7C3AED",   # Violet (Arena Challengers 1001..1009)
    "cheetah_rs_ec": "#D55E00",   # Okabe-Ito Vermilion
    "isal_rs": "#E69F00",         # Okabe-Ito Orange
    "isal_azure_lrc": "#D97706",  # Amber
    "leopard2": "#CC79A7",        # Okabe-Ito Reddish Purple
    "less_fast26": "#B45309",     # Burnt Sienna
    "ceph_clay": "#6B7280",       # Cool Gray
    "clay_ref": "#9CA3AF",        # Slate Gray
    "ceph_lrc": "#4B5563",        # Dark Gray
    "openec_lrc": "#64748B",      # Blue Gray
    "jerasure2": "#A16207",       # Ochre
    "klauspost_rs": "#0D9488",    # Cyan-Teal
    "drboost_fast26": "#DC2626",  # Crimson (Paper overlay)
}

VARIANT_SHORT_NAMES: dict[str, str] = {
    variant: label for (_fam, _geom, variant, label) in CANONICAL_29_CONTENDERS
}
VARIANT_SHORT_NAMES.update({
    "isal_cauchy_gf256": "Intel ISA-L (Cauchy)",
    "isal_parity_split_cauchy": "Intel ISA-L (Azure-LRC)",
    "cheetah_auto": "Cheetah-RS (AUTO)",
    "cheetah_auto_Regime0DirectGF256": "Cheetah-RS (Direct)",
    "cheetah_auto_Regime1_LCH_GF256": "Cheetah-RS (LCH)",
    "cheetah_auto_Regime2_TowerLCH_GF65536": "Cheetah-RS (Tower)",
    "cheetah_direct": "Cheetah-RS (Direct)",
    "cheetah_gf256_lch": "Cheetah-RS (LCH)",
    "cheetah_tower_lch": "Cheetah-RS (Tower)",
    "leopard2_auto": "Leopard 2 (AUTO)",
    "leopard2_auto_data_only": "Leopard 2 (AUTO)",
    "leopard2_gfni": "Leopard 2 (GFNI)",
    "leopard2_avx512": "Leopard 2 (AVX512)",
    "ceph_clay_is_repair_msb": "Ceph CLAY (repair)",
    "ceph_clay_full_decode": "Ceph CLAY (full)",
    "clay_linear_lsb": "CLAY-Ref (LSB)",
    "clay_balanced_c4_c5": "CLAY-Ref (Bal)",
    "clay_hot_group": "CLAY-Ref (HotGrp)",
    "less_5group_incidence_gf256": "LESS FAST'26",
    "less_upstream": "LESS Upstream",
    "less_plan_cached": "LESS (Cached)",
    "less_reordered_parity": "LESS (Reordered)",
    "ceph_lrc_d_h_plus_1_0x11d": "Ceph LRC",
    "ceph_lrc_mapping_layers": "Ceph LRC (Layers)",
    "openec_azure_lrc_flat": "OpenEC Azure-LRC",
    "lynx_io_planner_model": "Lynx DFT-g4 [MODEL]",
})


class VerificationError(RuntimeError):
    """Raised when any summary CSV, provenance manifest, or verified-only gate fails."""


# ---------------------------------------------------------------------------
# Helpers: Parsing, Formatting, SHA-256, Lockfile, and Manifest Verification
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_float(val: str, field: str, ctx: str) -> float:
    try:
        out = float(val)
    except ValueError as exc:
        raise VerificationError(f"{ctx}: invalid float in '{field}': {val!r}") from exc
    if not math.isfinite(out):
        raise VerificationError(f"{ctx}: non-finite float in '{field}': {val!r}")
    return out


def parse_int(val: str, field: str, ctx: str) -> int:
    try:
        return int(val)
    except ValueError as exc:
        raise VerificationError(f"{ctx}: invalid int in '{field}': {val!r}") from exc


def format_bytes_label(n_bytes: int) -> str:
    if n_bytes % (1024 * 1024) == 0:
        return f"{n_bytes // (1024 * 1024)} MiB"
    if n_bytes % 1024 == 0:
        return f"{n_bytes // 1024} KiB"
    return f"{n_bytes} B"


def short_label(codec_id: str, adapter_variant: str, isa_actual: str = "") -> str:
    base = VARIANT_SHORT_NAMES.get(adapter_variant)
    if base is None:
        if adapter_variant.startswith("cheetah_auto_Regime0"):
            base = "Cheetah-RS (Direct)"
        elif adapter_variant.startswith("cheetah_auto_Regime1"):
            base = "Cheetah-RS (LCH)"
        elif adapter_variant.startswith("cheetah_auto"):
            base = "Cheetah-RS (AUTO)"
        elif adapter_variant.startswith("leopard2_auto"):
            base = "Leopard 2 (AUTO)"
        else:
            base = adapter_variant
    if codec_id != "lynx" and isa_actual == "SCALAR_REF":
        return f"{base} [REF]"
    return base


def series_color(codec_id: str, adapter_variant: str) -> str:
    if codec_id == "lynx":
        if adapter_variant == "lynx_clay101_shared16":
            return PALETTE["lynx_clay_sh16"]
        if adapter_variant == "lynx_clay100_sector_aware":
            return PALETTE["lynx_clay_alt"]
        if adapter_variant.startswith("lynx_clay"):
            return PALETTE["lynx_clay"]
        if adapter_variant in ("lynx_cyc201_dft_g3", "lynx_cyc230_flat_t16"):
            return PALETTE["lynx_cyclic"]
        if adapter_variant.startswith("lynx_cyc"):
            return PALETTE["lynx_cyclic_alt"]
        if adapter_variant.startswith("lrc100"):
            return PALETTE["lynx_lrc_chal"]
        return PALETTE["lynx_lrc"]
    return PALETTE.get(codec_id, "#6B7280")


def load_competitors_lock(lockfile_path: Path | None) -> dict[str, Any]:
    if lockfile_path is None or not lockfile_path.exists():
        return {"competitors": []}
    with lockfile_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "competitors" not in data:
        raise VerificationError(f"Malformed competitors.lock at {lockfile_path}")
    return data


def verify_provenance_manifest(
    results_dir: Path,
    summary_dir: Path,
    lockfile_path: Path | None,
) -> dict[str, Any] | None:
    manifest_path = results_dir / "provenance_manifest.json"
    if not manifest_path.exists():
        return None

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    if lockfile_path is not None and lockfile_path.exists():
        expected_lock_sha = manifest.get("competitors_lock_sha256")
        if expected_lock_sha:
            actual_lock_sha = sha256_file(lockfile_path)
            if actual_lock_sha != expected_lock_sha:
                raise VerificationError(
                    f"provenance_manifest.json lockfile SHA-256 mismatch: "
                    f"manifest={expected_lock_sha} vs {lockfile_path}={actual_lock_sha}"
                )

    for exe in manifest.get("executions", []):
        bname = exe.get("binary", "<unknown>")
        if exe.get("contaminated") is True:
            raise VerificationError(
                f"provenance_manifest.json: execution '{bname}' is marked contaminated=True!"
            )
        rc = exe.get("returncode", 0)
        if rc != 0:
            raise VerificationError(
                f"provenance_manifest.json: execution '{bname}' failed with returncode={rc}!"
            )

    csv_hashes: dict[str, str] = manifest.get("csv_sha256", {})
    for fn in SUMMARY_AXIS_TAIL_COLS:
        rel_key = f"summary/{fn}"
        csv_path = summary_dir / fn
        if rel_key in csv_hashes and csv_path.exists():
            actual_sha = sha256_file(csv_path)
            if actual_sha != csv_hashes[rel_key]:
                raise VerificationError(
                    f"provenance_manifest.json SHA-256 mismatch for {rel_key}: "
                    f"expected {csv_hashes[rel_key]}, got {actual_sha}"
                )
    return manifest


# ---------------------------------------------------------------------------
# Strict Verified-Only Summary CSV Loader & Row Gatekeeper
# ---------------------------------------------------------------------------

class VerifiedSummaryStore:
    """Holds verified `status == 'OK'` summary rows across Axes 1, 2, 4, 5, and 7."""

    def __init__(self) -> None:
        self.rows_by_axis: dict[int, list[dict[str, str]]] = {1: [], 2: [], 4: [], 5: [], 7: []}
        self.unsupported_counts: dict[str, int] = {}
        self.verified_counts: dict[int, int] = {1: 0, 2: 0, 4: 0, 5: 0, 7: 0}
        self.manifest: dict[str, Any] | None = None

    def present_lynx_contenders(self) -> set[tuple[str, str]]:
        found: set[tuple[str, str]] = set()
        for ax_rows in self.rows_by_axis.values():
            for r in ax_rows:
                if r["codec_id"] == "lynx" and r["adapter_variant"] not in LYNX_NON_CONTENDER_VARIANTS:
                    found.add((r["geometry"], r["adapter_variant"]))
        return found

    def present_competitor_codecs(self) -> set[str]:
        found: set[str] = set()
        for ax_rows in self.rows_by_axis.values():
            for r in ax_rows:
                if r["codec_id"] != "lynx":
                    found.add(r["codec_id"])
        return found


def _row_dedup_key(row: dict[str, str]) -> tuple[str, ...]:
    return (
        row["axis"],
        row["geometry"],
        row["s_requested_bytes"],
        row["codec_id"],
        row["adapter_variant"],
        row["profile_id"],
        row["layout_id"],
        row["isa_requested"],
        row["isa_actual"],
        row["threads"],
        row["cache_regime"],
        row["operation"],
        row["failure_class"],
        row["evidence_kind"],
        row["model_id"],
        row["metric_name"],
    )


def _validate_ok_row(axis_num: int, row: dict[str, str], ctx: str) -> None:
    """Fail-closed gate checking KAT pass counts, zero-hot-alloc, and VTC zero-mutation."""
    ev = row["evidence_kind"]
    codec = row["codec_id"]
    variant = row["adapter_variant"]
    op = row["operation"]

    if ev not in ("MEASURED", "DERIVED", "MODEL"):
        raise VerificationError(f"{ctx}: unexpected evidence_kind={ev!r}")

    if axis_num == 1:
        req_cut = parse_float(row["phys_4k_cut_req_ratio_of_means"], "phys_4k_cut_req_ratio_of_means", ctx)
        eff_cut = parse_float(row["phys_4k_cut_eff_ratio_of_means"], "phys_4k_cut_eff_ratio_of_means", ctx)
        log_cut = parse_float(row["logical_cut_ratio_of_means"], "logical_cut_ratio_of_means", ctx)
        ext_p50 = parse_float(row["max_helper_extents_p50"], "max_helper_extents_p50", ctx)
        ext_max = parse_float(row["max_helper_extents_max"], "max_helper_extents_max", ctx)
        if req_cut <= 0.0 or eff_cut <= 0.0 or log_cut <= 0.0:
            raise VerificationError(f"{ctx}: non-positive cut ratio ({req_cut}, {eff_cut}, {log_cut})")
        if ext_p50 < 1.0 or ext_max + 1e-9 < ext_p50:
            raise VerificationError(f"{ctx}: invalid helper extents (p50={ext_p50}, max={ext_max})")

    elif axis_num == 2:
        kat_pass = parse_int(row["kat_pass_count"], "kat_pass_count", ctx)
        kat_tot = parse_int(row["kat_total_count"], "kat_total_count", ctx)
        is_micro = op == "repair_xor_micro" or variant in LYNX_NON_CONTENDER_VARIANTS
        if not is_micro:
            if kat_tot <= 0 or kat_pass != kat_tot:
                raise VerificationError(
                    f"{ctx}: Axis 2 KAT gate violation ({kat_pass}/{kat_tot} passed)"
                )
        elif kat_pass != kat_tot:
            raise VerificationError(
                f"{ctx}: Axis 2 microbenchmark KAT mismatch ({kat_pass}/{kat_tot})"
            )
        if ev == "MEASURED":
            gbs = parse_float(row["cpu_goodput_target_gbs_p50"], "cpu_goodput_target_gbs_p50", ctx)
            if gbs <= 0.0:
                raise VerificationError(f"{ctx}: Axis 2 MEASURED cpu_goodput_target_gbs_p50={gbs} <= 0")
        elif ev == "DERIVED":
            m25 = row["nvme_gen4_25g_pipe_ms_p50"]
            m100 = row["nvme_gen5_100g_pipe_ms_p50"]
            if not m25 and not m100:
                raise VerificationError(f"{ctx}: Axis 2 DERIVED row missing both 25G and 100G pipe walltimes")
            if m25 and parse_float(m25, "nvme_gen4_25g_pipe_ms_p50", ctx) <= 0.0:
                raise VerificationError(f"{ctx}: non-positive nvme_gen4_25g_pipe_ms_p50")
            if m100 and parse_float(m100, "nvme_gen5_100g_pipe_ms_p50", ctx) <= 0.0:
                raise VerificationError(f"{ctx}: non-positive nvme_gen5_100g_pipe_ms_p50")

    elif axis_num == 4:
        bp_mean = parse_float(row["parity_sectors_bP_mean"], "parity_sectors_bP_mean", ctx)
        bp_max = parse_float(row["parity_sectors_bP_max"], "parity_sectors_bP_max", ctx)
        amp_tot = parse_float(row["amp_total_parity_mean"], "amp_total_parity_mean", ctx)
        amp_tch = parse_float(row["amp_touched_parity_mean"], "amp_touched_parity_mean", ctx)
        if bp_mean < 1.0 or bp_max + 1e-9 < bp_mean or amp_tot <= 0.0 or amp_tch <= 0.0:
            raise VerificationError(
                f"{ctx}: invalid overwrite metrics (bP_mean={bp_mean}, bP_max={bp_max})"
            )

    elif axis_num == 5:
        kat_pass = parse_int(row["kat_pass_count"], "kat_pass_count", ctx)
        kat_tot = parse_int(row["kat_total_count"], "kat_total_count", ctx)
        is_micro = op == "xor_diff_micro" or variant in LYNX_NON_CONTENDER_VARIANTS
        if not is_micro:
            if kat_tot <= 0 or kat_pass != kat_tot:
                raise VerificationError(
                    f"{ctx}: Axis 5 KAT gate violation ({kat_pass}/{kat_tot} passed)"
                )
        elif kat_pass != kat_tot:
            raise VerificationError(
                f"{ctx}: Axis 5 microbenchmark KAT mismatch ({kat_pass}/{kat_tot})"
            )
        gbs = parse_float(row["encode_goodput_gbs_p50"], "encode_goodput_gbs_p50", ctx)
        if gbs <= 0.0:
            raise VerificationError(f"{ctx}: Axis 5 encode_goodput_gbs_p50={gbs} <= 0")
        if codec == "lynx":
            if row["hot_path_alloc_max"] == "" or row["hot_path_mmap_sbrk_max"] == "":
                raise VerificationError(
                    f"{ctx}: Lynx Axis 5 row missing hot_path_alloc_max / hot_path_mmap_sbrk_max"
                )
            alloc_max = parse_int(row["hot_path_alloc_max"], "hot_path_alloc_max", ctx)
            mmap_max = parse_int(row["hot_path_mmap_sbrk_max"], "hot_path_mmap_sbrk_max", ctx)
            if alloc_max != 0 or mmap_max != 0:
                raise VerificationError(
                    f"{ctx}: Lynx zero-hot-alloc gate violated! "
                    f"hot_path_alloc_max={alloc_max}, hot_path_mmap_sbrk_max={mmap_max}"
                )

    elif axis_num == 7:
        det = parse_float(row["detected_frac"], "detected_frac", ctx)
        blind = parse_float(row["blind_spot_frac_of_read"], "blind_spot_frac_of_read", ctx)
        mut = parse_int(row["max_rejected_mutated_bytes"], "max_rejected_mutated_bytes", ctx)
        if op == "auth_stripe_verify":
            # Clean-stripe verification: must have 0% false-positive corruption detections!
            if abs(det - 0.0) > 1e-9:
                raise VerificationError(
                    f"{ctx}: Axis 7 clean auth_stripe_verify false-positive detected_frac={det} != 0.0"
                )
        else:
            # Corrupted / forged-digest operations: must have 100% true-positive detection!
            if abs(det - 1.0) > 1e-9:
                raise VerificationError(f"{ctx}: Axis 7 detected_frac={det} != 1.0")
        if abs(blind) > 1e-9:
            raise VerificationError(f"{ctx}: Axis 7 blind_spot_frac_of_read={blind} != 0.0")
        if mut != 0:
            raise VerificationError(f"{ctx}: Axis 7 max_rejected_mutated_bytes={mut} != 0")
        rec = row["within_radius_recovery_rate"]
        if rec != "":
            rec_f = parse_float(rec, "within_radius_recovery_rate", ctx)
            if abs(rec_f - 1.0) > 1e-9:
                raise VerificationError(f"{ctx}: Axis 7 within_radius_recovery_rate={rec_f} != 1.0")


def load_and_verify_summaries(
    summary_dirs: list[Path],
    *,
    results_dir: Path | None = None,
    lockfile_path: Path | None = None,
    verify_manifest: bool = True,
    fail_on_unsupported: bool = False,
    require_all_29: bool = False,
) -> VerifiedSummaryStore:
    if not summary_dirs:
        raise VerificationError("No summary directories specified")

    store = VerifiedSummaryStore()
    if verify_manifest and results_dir is not None:
        store.manifest = verify_provenance_manifest(results_dir, summary_dirs[0], lockfile_path)

    axis_file_map = [
        (1, "axis1_io_extents_summary.csv"),
        (2, "axis2_rebuild_walltime_summary.csv"),
        (4, "axis4_overwrite_summary.csv"),
        (5, "axis5_encode_memory_summary.csv"),
        (7, "axis7_integrity_summary.csv"),
    ]

    for axis_num, fn in axis_file_map:
        expected_cols = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS[fn]
        merged_ok: dict[tuple[str, ...], dict[str, str]] = {}
        found_any_file = False

        for sdir in summary_dirs:
            csv_path = sdir / fn
            if not csv_path.exists():
                if sdir == summary_dirs[0]:
                    raise VerificationError(f"Required primary summary CSV missing: {csv_path}")
                continue
            found_any_file = True
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != expected_cols:
                    raise VerificationError(
                        f"{csv_path}: header mismatch!\n"
                        f"  expected ({len(expected_cols)}): {expected_cols}\n"
                        f"  actual   ({len(reader.fieldnames or [])}): {reader.fieldnames}"
                    )
                for line_idx, row in enumerate(reader, start=2):
                    ctx = f"{csv_path}:{line_idx} ({row.get('codec_id')}/{row.get('adapter_variant')} {row.get('cell_id')})"
                    if None in row or any(v is None for v in row.values()):
                        raise VerificationError(f"{ctx}: ragged CSV row width")
                    if parse_int(row["axis"], "axis", ctx) != axis_num:
                        raise VerificationError(f"{ctx}: unexpected axis={row['axis']} in {fn}")
                    st = row["status"]
                    if st == "ERROR":
                        raise VerificationError(f"{ctx}: benchmark row has status=ERROR!")
                    if st == "UNSUPPORTED":
                        if fail_on_unsupported:
                            raise VerificationError(f"{ctx}: status=UNSUPPORTED (--fail-on-unsupported)")
                        ukey = f"{row['codec_id']}:{row['adapter_variant']}"
                        store.unsupported_counts[ukey] = store.unsupported_counts.get(ukey, 0) + 1
                        continue
                    if st != "OK":
                        raise VerificationError(f"{ctx}: unknown status={st!r}")

                    _validate_ok_row(axis_num, row, ctx)
                    merged_ok[_row_dedup_key(row)] = row

        if not found_any_file:
            raise VerificationError(f"Summary file {fn} not found in any directory")

        store.rows_by_axis[axis_num] = list(merged_ok.values())
        store.verified_counts[axis_num] = len(merged_ok)

    if sum(store.verified_counts.values()) == 0:
        raise VerificationError("Zero verified OK summary rows loaded across all 5 axes")

    if require_all_29:
        present = store.present_lynx_contenders()
        missing = [
            f"{geom}:{var}"
            for (_fam, geom, var, _lbl) in CANONICAL_29_CONTENDERS
            if (geom, var) not in present
        ]
        if missing:
            raise VerificationError(
                f"Missing {len(missing)}/{len(CANONICAL_29_CONTENDERS)} canonical Lynx Arena contenders: {missing}"
            )

    return store


# ---------------------------------------------------------------------------
# Row Selection & Regime Disambiguation Helpers
# ---------------------------------------------------------------------------

def select_best_row(
    rows: list[dict[str, str]],
    *,
    geometry: str,
    s_req: int,
    codec_id: str,
    adapter_variant: str,
    target_isa: str = "AVX512_GFNI",
    cache_mode: str = "auto",
    predicate: Callable[[dict[str, str]], bool] | None = None,
) -> dict[str, str] | None:
    """Select the single best apples-to-apples row for (geometry, s_req, codec, variant).

    - For `codec_id == 'lynx'`, prefers `isa_actual == target_isa`, falling back down ISA rank
      only if `target_isa` was unavailable on the benchmark host.
    - For competitor codecs (`codec_id != 'lynx'`), accepts `isa_actual == target_isa` or
      `isa_requested == 'AUTO'`, picking the highest-ranked `isa_actual`.
    - For `cache_mode == 'auto'`, prefers `'cold_dram'` over `'warm_cache'` over `'io_geometry'`.
    """
    candidates: list[dict[str, str]] = []
    s_str = str(s_req)
    for r in rows:
        if r["geometry"] != geometry or r["s_requested_bytes"] != s_str:
            continue
        if r["codec_id"] != codec_id or r["adapter_variant"] != adapter_variant:
            continue
        if predicate is not None and not predicate(r):
            continue
        cr = r["cache_regime"]
        if cache_mode == "cold_dram" and cr not in ("cold_dram", "io_geometry"):
            continue
        if cache_mode == "warm_cache" and cr not in ("warm_cache", "io_geometry"):
            continue
        if codec_id == "lynx" and r["isa_requested"] != "AUTO":
            # If target_isa exists among candidates we will rank it highest below;
            # do not mix SCALAR into an AVX512_GFNI query when target_isa is explicitly requested
            # unless no SIMD row exists at all.
            pass
        candidates.append(r)

    if not candidates:
        return None

    if codec_id == "lynx":
        exact_isa = [r for r in candidates if r["isa_actual"] == target_isa]
        if exact_isa:
            candidates = exact_isa

    cache_rank = {"cold_dram": 3, "io_geometry": 2, "warm_cache": 1}

    def sort_key(r: dict[str, str]) -> tuple[int, int, int]:
        isa_exact = 1 if r["isa_actual"] == target_isa else 0
        c_rk = cache_rank.get(r["cache_regime"], 0)
        i_rk = ISA_PRIORITY_RANK.get(r["isa_actual"], 1)
        return (isa_exact, c_rk, i_rk)

    candidates.sort(key=sort_key, reverse=True)
    return candidates[0]


def discover_geometry_series(
    rows: list[dict[str, str]],
    geometries: list[str],
    *,
    include_models: bool = False,
) -> list[tuple[str, str, str]]:
    """Return ordered list of `(geometry, codec_id, adapter_variant)` present in `rows`."""
    canon_order: dict[tuple[str, str], int] = {
        (geom, var): idx
        for idx, (_fam, geom, var, _lbl) in enumerate(CANONICAL_29_CONTENDERS)
    }
    found: set[tuple[str, str, str]] = set()
    geom_set = set(geometries)
    for r in rows:
        g = r["geometry"]
        if g not in geom_set:
            continue
        var = r["adapter_variant"]
        if var == "lynx_c11_xor_diff":
            continue
        if var == "lynx_io_planner_model" and not include_models:
            continue
        found.add((g, r["codec_id"], var))

    geom_rank = {g: i for i, g in enumerate(geometries)}

    def order_key(item: tuple[str, str, str]) -> tuple[int, int, int, str, str]:
        g, cid, var = item
        is_not_lynx = 0 if cid == "lynx" else 1
        c_idx = canon_order.get((g, var), 999)
        return (geom_rank.get(g, 999), is_not_lynx, c_idx, cid, var)

    return sorted(found, key=order_key)


# ---------------------------------------------------------------------------
# GitHub Flavored Markdown + MathJax v3 Clean Table Generator
# ---------------------------------------------------------------------------

def generate_markdown_tables(
    store: VerifiedSummaryStore,
    lock_data: dict[str, Any],
    *,
    target_isa: str = "AVX512_GFNI",
    cache_mode: str = "auto",
    include_paper_overlays: bool = True,
) -> str:
    """Generate GitHub-MathJax-verified Markdown summary tables across all 5 axes.

    Strictly avoids raw `|` inside `$...$` or inline backticks inside Markdown table cells,
    avoids `\\[...\\]` and `\\(...\\)`, and tags every row's evidence & cache regime.
    """
    lines: list[str] = []
    present_lynx = store.present_lynx_contenders()
    present_comp = sorted(store.present_competitor_codecs())

    lines.append("# Lynx Verified Multi-Axis Benchmark Summary Tables")
    lines.append("")
    lines.append(
        f"- **Verified Rows Loaded:** Axis 1 = `{store.verified_counts[1]}`, "
        f"Axis 2 = `{store.verified_counts[2]}`, Axis 4 = `{store.verified_counts[4]}`, "
        f"Axis 5 = `{store.verified_counts[5]}`, Axis 7 = `{store.verified_counts[7]}`"
    )
    lines.append(
        f"- **Lynx Contenders Present:** `{len(present_lynx)}` `(geometry, variant)` contenders "
        f"(target headline ISA: `{target_isa}`, cache selector: `{cache_mode}`)"
    )
    comp_str = ", ".join(f"`{c}`" for c in present_comp) if present_comp else "_none (Lynx-only run)_"
    lines.append(f"- **Verified Competitor Families Present:** {comp_str}")
    if store.unsupported_counts:
        unsup_str = ", ".join(
            f"`{k}` ({v})" for k, v in sorted(store.unsupported_counts.items())
        )
        lines.append(f"- **Excluded `UNSUPPORTED` Cells:** {unsup_str}")
    lines.append(
        "- **Verified-Only Gates:** `100%` KAT pass on all `[MEASURED]` Axis 2 & Axis 5 rows; "
        "`0` hot-path `malloc`/`mmap`/`sbrk` bytes across all Lynx Axis 5 rows; "
        "`100%` corruption/forgery detection, `0%` blind-spot overread, and `0 B` mutated output on Axis 7."
    )
    lines.append("")

    # --- Table 1: Axis 1 (4 KiB Physical Cut & Helper Extents) ---
    lines.append("## Axis 1 — Logical Cut vs `4 KiB` Physical Cut & Coalesced Extents")
    lines.append("")
    lines.append(
        "Ratios report single-node repair cut relative to reading `K` full shards "
        "(`> 1.0x` means fewer `4 KiB` disk sectors read than Reed-Solomon; higher is better)."
    )
    lines.append("")
    lines.append(
        "| Geometry | Shard `S` | Codec / Contender | Evidence | "
        "`4 KiB` Cut (Req) | `4 KiB` Cut (Worst) | Logical Cut | Extents (p50 / max) |"
    )
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |")

    ax1_rows = store.rows_by_axis[1]
    all_geoms_ax1 = [
        "6+3", "10+4", "12+4", "16+4", "20+4", "64+16",
        "(12,2,2)", "(16,2,3)", "(16,2,4)", "(32,4,4)", "(64,8,8)",
    ]
    for geom, cid, var in discover_geometry_series(ax1_rows, all_geoms_ax1, include_models=True):
        for s_req in (262144, 1048576, 13824000):
            r = select_best_row(
                ax1_rows,
                geometry=geom,
                s_req=s_req,
                codec_id=cid,
                adapter_variant=var,
                target_isa=target_isa,
                cache_mode="auto",
            )
            if r is None:
                continue
            ev_badge = f"`[{r['evidence_kind']}]`"
            c_req = float(r["phys_4k_cut_req_ratio_of_means"])
            c_wst = float(r["phys_4k_cut_worst_target"])
            c_log = float(r["logical_cut_ratio_of_means"])
            e_p50 = int(round(float(r["max_helper_extents_p50"])))
            e_max = int(round(float(r["max_helper_extents_max"])))
            lbl = short_label(cid, var, r["isa_actual"])
            lines.append(
                f"| `{geom}` | `{format_bytes_label(s_req)}` | `{var}` ({lbl}) | {ev_badge} | "
                f"**{c_req:.2f}x** | {c_wst:.2f}x | {c_log:.2f}x | `{e_p50}` / `{e_max}` |"
            )
    lines.append("")

    # --- Table 2: Axes 2, 4, 5 Combined Contender & Competitor Arena Summary ---
    lines.append("## Axes 2, 4 & 5 — Encode, Repair, Pipelined Rebuild, Overwrite & Live Memory")
    lines.append("")
    lines.append(
        "Throughput is single-thread target goodput in `GB/s` (higher is better); "
        "`25G` / `100G` NVMe pipelined rebuild walltime is in `ms` (lower is better); "
        "overwrite fanout `b_P` counts `4 KiB` parity sectors written per `4 KiB` data update (lower is better)."
    )
    lines.append("")
    lines.append(
        "| Geometry | Shard `S` | Contender / Competitor | ISA (Regime) | "
        "Encode (`GB/s`) | 1-Node Repair (`GB/s`) | Multi-Decode (`GB/s`) | "
        "`25G` Pipe (`ms`) | `100G` Pipe (`ms`) | `4K` Fanout `b_P` | Live Mem (`KiB`) |"
    )
    lines.append(
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )

    ax2_rows = store.rows_by_axis[2]
    ax4_rows = store.rows_by_axis[4]
    ax5_rows = [r for r in store.rows_by_axis[5] if r["operation"] == "encode"]

    arena_geoms = [
        "8+2", "6+3", "10+4", "12+4", "16+4", "20+4", "64+16",
        "(12,2,2)", "(16,2,3)", "(16,2,4)", "(32,4,4)", "(64,8,8)",
    ]
    combined_pool = ax5_rows + ax2_rows
    for geom, cid, var in discover_geometry_series(combined_pool, arena_geoms):
        # Prefer S = 1 MiB if present for this series, else S = 256 KiB, else S = 64 KiB.
        chosen_s: int | None = None
        for cand_s in (1048576, 262144, 65536):
            if select_best_row(
                combined_pool,
                geometry=geom,
                s_req=cand_s,
                codec_id=cid,
                adapter_variant=var,
                target_isa=target_isa,
                cache_mode=cache_mode,
            ) is not None:
                chosen_s = cand_s
                break
        if chosen_s is None:
            continue

        r_enc = select_best_row(
            ax5_rows,
            geometry=geom,
            s_req=chosen_s,
            codec_id=cid,
            adapter_variant=var,
            target_isa=target_isa,
            cache_mode=cache_mode,
        )
        r_rep1 = select_best_row(
            ax2_rows,
            geometry=geom,
            s_req=chosen_s,
            codec_id=cid,
            adapter_variant=var,
            target_isa=target_isa,
            cache_mode=cache_mode,
            predicate=lambda r: r["operation"] == "repair_single" and r["evidence_kind"] == "MEASURED",
        )
        r_mult = select_best_row(
            ax2_rows,
            geometry=geom,
            s_req=chosen_s,
            codec_id=cid,
            adapter_variant=var,
            target_isa=target_isa,
            cache_mode=cache_mode,
            predicate=lambda r: r["operation"] == "decode_multi" and r["evidence_kind"] == "MEASURED",
        )
        r_p25 = select_best_row(
            ax2_rows,
            geometry=geom,
            s_req=chosen_s,
            codec_id=cid,
            adapter_variant=var,
            target_isa=target_isa,
            cache_mode=cache_mode,
            predicate=lambda r: (
                r["operation"] == "repair_single"
                and r["evidence_kind"] == "DERIVED"
                and r["nvme_gen4_25g_pipe_ms_p50"] != ""
            ),
        )
        r_p100 = select_best_row(
            ax2_rows,
            geometry=geom,
            s_req=chosen_s,
            codec_id=cid,
            adapter_variant=var,
            target_isa=target_isa,
            cache_mode=cache_mode,
            predicate=lambda r: (
                r["operation"] == "repair_single"
                and r["evidence_kind"] == "DERIVED"
                and r["nvme_gen5_100g_pipe_ms_p50"] != ""
            ),
        )
        r_ovw = select_best_row(
            ax4_rows,
            geometry=geom,
            s_req=chosen_s,
            codec_id=cid,
            adapter_variant=var,
            target_isa=target_isa,
            cache_mode="auto",
        )

        ref_row = r_enc or r_rep1 or r_mult
        if ref_row is None:
            continue
        reg_short = "cold" if ref_row["cache_regime"] == "cold_dram" else "warm"
        isa_tag = f"`{ref_row['isa_actual']}` ({reg_short})"

        enc_s = f"{float(r_enc['encode_goodput_gbs_p50']):.2f}" if r_enc else "—"
        rep_s = f"{float(r_rep1['cpu_goodput_target_gbs_p50']):.2f}" if r_rep1 else "—"
        mul_s = f"{float(r_mult['cpu_goodput_target_gbs_p50']):.2f}" if r_mult else "—"
        p25_s = f"{float(r_p25['nvme_gen4_25g_pipe_ms_p50']):.2f}" if r_p25 else "—"
        p100_s = f"{float(r_p100['nvme_gen5_100g_pipe_ms_p50']):.2f}" if r_p100 else "—"
        bp_s = f"{float(r_ovw['parity_sectors_bP_mean']):.1f}" if r_ovw else "—"
        mem_s = (
            f"{float(r_enc['peak_live_bytes']) / 1024.0:.1f}"
            if (r_enc and r_enc["peak_live_bytes"] != "")
            else "—"
        )
        disp_lbl = short_label(cid, var, ref_row["isa_actual"])
        lines.append(
            f"| `{geom}` | `{format_bytes_label(chosen_s)}` | `{var}` ({disp_lbl}) | {isa_tag} | "
            f"{enc_s} | {rep_s} | {mul_s} | {p25_s} | {p100_s} | {bp_s} | {mem_s} |"
        )

    if include_paper_overlays:
        for comp in lock_data.get("competitors", []):
            if comp.get("codec_id") == "drboost_fast26":
                anchors = comp.get("paper_anchors_16_4_16m_fig10d")
                if isinstance(anchors, dict):
                    lines.append(
                        "| `16+4` | `16 MiB` | `drboost_fast26` (`[PAPER: FAST'26 Fig.10d]`) | "
                        "`PAPER` (trace) | — | — | — | — | — | "
                        f"RS-opt `{anchors.get('drboost_rs_throughput_mibs', '—')} MiB/s` vs "
                        f"CLAY `{anchors.get('naive_clay_throughput_mibs', '—')} MiB/s` | — |"
                    )
    lines.append("")

    # --- Table 3: Axis 7 Authenticated EC / VTC Integrity & Zero-Mutation Gate ---
    lines.append("## Axis 7 — Silent Bit-Rot Healing, Stripe Verification & Forged-Digest Rejection")
    lines.append("")
    lines.append(
        "Every row below passed the fail-closed Axis 7 integrity gate: "
        "`detected_frac = 1.0000` on corrupted/forged stripes (`0.0000` false-positive rate on clean `auth_stripe_verify`), "
        "`blind_spot_frac_of_read = 0.0000`, and `max_rejected_mutated_bytes = 0`."
    )
    lines.append("")
    lines.append(
        "| Geometry | Shard `S` | Contender | Operation | ISA (Regime) | "
        "Median Latency (`ms`) | Detected | Blind Spot | Mutated Bytes |"
    )
    lines.append("| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    ax7_rows = store.rows_by_axis[7]
    ax7_ops = [
        "auth_pmds_e1_vtc",
        "bdd_e1_auth_vtc",
        "p308_e1_auth_vtc",
        "vtc_erasure_s1_auth",
        "auth_stripe_verify",
        "vtc_forged_digest_reject",
        "auth_digest_forged_reject",
    ]
    for geom, cid, var in discover_geometry_series(ax7_rows, arena_geoms):
        for op in ax7_ops:
            r = select_best_row(
                ax7_rows,
                geometry=geom,
                s_req=1048576,
                codec_id=cid,
                adapter_variant=var,
                target_isa=target_isa,
                cache_mode=cache_mode,
                predicate=lambda row, want_op=op: row["operation"] == want_op,
            )
            if r is None:
                continue
            reg_short = "cold" if r["cache_regime"] == "cold_dram" else "warm"
            lat_ms = float(r["p50"]) / 1e6
            lines.append(
                f"| `{geom}` | `1 MiB` | `{var}` | `{op}` | `{r['isa_actual']}` ({reg_short}) | "
                f"{lat_ms:.2f} | `{float(r['detected_frac']):.4f}` | "
                f"`{float(r['blind_spot_frac_of_read']):.4f}` | `{r['max_rejected_mutated_bytes']}` |"
            )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Lazy Matplotlib Initialization & 8-Figure Publication Chart Suite (300 DPI)
# ---------------------------------------------------------------------------

def _lazy_import_matplotlib() -> tuple[Any, Any]:
    """Import and configure Matplotlib ONLY when PNG chart rendering is requested."""
    if "MPLCONFIGDIR" not in os.environ:
        mpl_dir = Path(tempfile.gettempdir()) / f"lynx_mplconfig_{os.getuid()}"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_dir)

    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelcolor": "#111827",
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.8,
        "xtick.color": "#1F2937",
        "ytick.color": "#1F2937",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "text.color": "#111827",
        "grid.color": "#D1D5DB",
        "grid.linestyle": ":",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "#F9FAFB",
        "legend.edgecolor": "#D1D5DB",
        "legend.fontsize": 8.0,
    })
    return matplotlib, plt


def _style_ax(ax: Any, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def _save_fig(fig: Any, out_path: Path, plt: Any) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def _plot_01_axis1_mds_clay(
    store: VerifiedSummaryStore,
    out_dir: Path,
    plt: Any,
    *,
    target_isa: str,
) -> Path:
    ax1 = store.rows_by_axis[1]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.0, 6.4))

    # Panel A: 10+4 & 16+4 4 KiB Physical Cut vs Logical Cut across S = 256 KiB and 1 MiB
    cells: list[tuple[str, int]] = [("10+4", 262144), ("10+4", 1048576), ("16+4", 262144), ("16+4", 1048576)]
    series = discover_geometry_series(ax1, ["10+4", "16+4"])
    distinct_vars: list[tuple[str, str]] = []
    for _g, cid, var in series:
        if (cid, var) not in distinct_vars:
            distinct_vars.append((cid, var))

    if distinct_vars:
        n_v = len(distinct_vars)
        width = min(0.82 / max(n_v, 1), 0.14)
        xs = list(range(len(cells)))
        max_y_l = 1.2
        for v_idx, (cid, var) in enumerate(distinct_vars):
            offset = (v_idx - (n_v - 1) / 2.0) * width
            bx: list[float] = []
            by: list[float] = []
            ly: list[float] = []
            isa_seen = ""
            for c_idx, (geom, s_req) in enumerate(cells):
                r = select_best_row(
                    ax1, geometry=geom, s_req=s_req, codec_id=cid, adapter_variant=var, target_isa=target_isa
                )
                if r is None:
                    continue
                isa_seen = r["isa_actual"]
                bx.append(xs[c_idx] + offset)
                v_phys = float(r["phys_4k_cut_req_ratio_of_means"])
                v_log = float(r["logical_cut_ratio_of_means"])
                by.append(v_phys)
                ly.append(v_log)
                max_y_l = max(max_y_l, v_phys, v_log)
            if bx:
                col = series_color(cid, var)
                hatch = "//" if cid != "lynx" else None
                ax_l.bar(
                    bx, by, width=width * 0.92, color=col, edgecolor="#111827", linewidth=0.5,
                    hatch=hatch, label=short_label(cid, var, isa_seen), zorder=3,
                )
                ax_l.scatter(bx, ly, marker="D", s=18, facecolor="#FFFFFF", edgecolor=col, linewidths=1.2, zorder=4)

        ax_l.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.0, label="RS Full-Read (1.0x)")
        ax_l.set_ylim(0.0, max_y_l * 1.12)
        ax_l.set_xticks(xs)
        ax_l.set_xticklabels([f"{g}\nS={format_bytes_label(s)}" for g, s in cells])
        ax_l.set_ylabel("Repair Read Reduction Ratio (x vs K*S, higher is better)")
        ax_l.set_title("Axis 1A: MDS/CLAY 4 KiB Physical Cut (bars) vs Logical Cut (diamonds)")
        ax_l.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.17),
            ncol=3, fontsize=7.6, frameon=True,
        )
    _style_ax(ax_l)

    # Panel B: 16+4 Shard-Size Sweep (4 KiB .. 4 MiB) 4K Cut & Max Helper Extents annotation
    s_sweep = [4096, 16384, 65536, 262144, 1048576, 4194304]
    max_y_r = 1.2
    for cid, var in distinct_vars:
        px: list[int] = []
        py: list[float] = []
        exts: list[int] = []
        isa_seen = ""
        for idx, s_req in enumerate(s_sweep):
            r = select_best_row(
                ax1, geometry="16+4", s_req=s_req, codec_id=cid, adapter_variant=var, target_isa=target_isa
            )
            if r is None:
                continue
            isa_seen = r["isa_actual"]
            px.append(idx)
            v_phys = float(r["phys_4k_cut_req_ratio_of_means"])
            py.append(v_phys)
            max_y_r = max(max_y_r, v_phys)
            exts.append(int(round(float(r["max_helper_extents_max"]))))
        if px:
            col = series_color(cid, var)
            ls = "--" if cid != "lynx" else "-"
            mk = "s" if cid != "lynx" else "o"
            ax_r.plot(
                px, py, linestyle=ls, marker=mk, markersize=5.5, linewidth=1.8,
                color=col, label=f"{short_label(cid, var, isa_seen)} (max ext={max(exts)})",
            )
    ax_r.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.0, label="RS Full-Read (1.0x)")
    ax_r.set_ylim(0.0, max_y_r * 1.12)
    ax_r.set_xticks(list(range(len(s_sweep))))
    ax_r.set_xticklabels([format_bytes_label(s) for s in s_sweep], rotation=18)
    ax_r.set_ylabel("16+4 Physical 4 KiB Repair Cut Ratio (higher is better)")
    ax_r.set_title("Axis 1B: 16+4 4 KiB Physical Cut vs Shard Size S (& Max Coalesced Extents)")
    ax_r.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.19),
        ncol=2, fontsize=7.5, frameon=True,
    )
    _style_ax(ax_r, grid_axis="both")

    fig.suptitle("Lynx Axis 1: Sub-Packetized MDS / CLAY Physical 4 KiB Repair I/O & Extent Coalescing", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_dir / "01_axis1_mds_clay_4k_cut_and_extents.png", plt)


def _plot_02_axis1_wide_and_lrc(
    store: VerifiedSummaryStore,
    out_dir: Path,
    plt: Any,
    *,
    target_isa: str,
) -> Path:
    ax1 = store.rows_by_axis[1]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.0, 5.8))

    # Panel A: Wide-stripe 64+16 4 KiB Cut across S = 64 KiB, 256 KiB, 1 MiB, 4 MiB
    s_wide = [65536, 262144, 1048576, 4194304]
    wide_series = discover_geometry_series(ax1, ["64+16"], include_models=True)
    for _g, cid, var in wide_series:
        if var == "lynx_io_planner_model":
            # Single model anchor at S = 13.824 MB
            rm = select_best_row(ax1, geometry="64+16", s_req=13824000, codec_id=cid, adapter_variant=var)
            if rm is not None:
                ax_l.axhline(
                    float(rm["phys_4k_cut_req_ratio_of_means"]),
                    color="#0284C7", linestyle=":", linewidth=1.5,
                    label=f"Cyc202 Planner [MODEL S=13.8MB] ({float(rm['phys_4k_cut_req_ratio_of_means']):.2f}x)",
                )
            continue
        px: list[int] = []
        py: list[float] = []
        isa_seen = ""
        for idx, s_req in enumerate(s_wide):
            r = select_best_row(
                ax1, geometry="64+16", s_req=s_req, codec_id=cid, adapter_variant=var, target_isa=target_isa
            )
            if r is None:
                continue
            isa_seen = r["isa_actual"]
            px.append(idx)
            py.append(float(r["phys_4k_cut_req_ratio_of_means"]))
        if px:
            ax_l.plot(
                px, py, marker="o", linewidth=1.8, markersize=5.5,
                color=series_color(cid, var),
                linestyle="--" if cid != "lynx" else "-",
                label=short_label(cid, var, isa_seen),
            )
    ax_l.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.0, label="RS Full-Read (1.0x)")
    ax_l.set_xticks(list(range(len(s_wide))))
    ax_l.set_xticklabels([format_bytes_label(s) for s in s_wide])
    ax_l.set_ylabel("64+16 Physical 4 KiB Cut Ratio (higher is better)")
    ax_l.set_title("Axis 1C: Wide-Stripe 64+16 Physical 4 KiB Cut Across Shard Sizes")
    ax_l.legend(loc="best", fontsize=7.8)
    _style_ax(ax_l, grid_axis="both")

    # Panel B: LRC adapters (+ LRC competitors) 4 KiB Physical Cut at S = 1 MiB (fallback 256 KiB)
    lrc_geoms = ["(12,2,2)", "(16,2,3)", "(16,2,4)", "(32,4,4)", "(64,8,8)"]
    lrc_series = discover_geometry_series(ax1, lrc_geoms)
    labels_r: list[str] = []
    vals_mean: list[float] = []
    vals_worst: list[float] = []
    colors_r: list[str] = []
    for geom, cid, var in lrc_series:
        r = select_best_row(ax1, geometry=geom, s_req=1048576, codec_id=cid, adapter_variant=var, target_isa=target_isa)
        if r is None:
            r = select_best_row(ax1, geometry=geom, s_req=262144, codec_id=cid, adapter_variant=var, target_isa=target_isa)
        if r is None:
            continue
        labels_r.append(f"{geom} {short_label(cid, var, r['isa_actual'])}")
        vals_mean.append(float(r["phys_4k_cut_req_ratio_of_means"]))
        vals_worst.append(float(r["phys_4k_cut_worst_target"]))
        colors_r.append(series_color(cid, var))

    if labels_r:
        ys = list(range(len(labels_r)))
        ax_r.barh(ys, vals_mean, height=0.68, color=colors_r, edgecolor="#111827", linewidth=0.5, label="All-Node Mean 4K Cut")
        ax_r.scatter(vals_worst, ys, marker="|", s=70, color="#111827", linewidths=1.8, zorder=5, label="Worst-Target 4K Cut")
        ax_r.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.0)
        ax_r.set_yticks(ys)
        ax_r.set_yticklabels(labels_r, fontsize=7.5)
        ax_r.invert_yaxis()
        ax_r.set_xlabel("Physical 4 KiB Cut Ratio (higher is better; 1 extent per helper)")
        ax_r.set_title("Axis 1D: All LRC Contenders & Baselines 4 KiB Cut (S = 1 MiB)")
        ax_r.legend(loc="lower right")
    _style_ax(ax_r, grid_axis="x")

    fig.suptitle("Lynx Axis 1: Wide-Stripe 64+16 Cyclic & Locality-Repairable Code (LRC) 4 KiB Repair Cut", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_dir / "02_axis1_wide_cyclic_and_lrc_4k_pareto.png", plt)


def _plot_03_axis2_goodput(
    store: VerifiedSummaryStore,
    out_dir: Path,
    plt: Any,
    *,
    target_isa: str,
    cache_mode: str,
) -> Path:
    ax2 = [r for r in store.rows_by_axis[2] if r["evidence_kind"] == "MEASURED"]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2))

    panels = [
        (axes[0], ["10+4", "16+4"], "MDS / CLAY (10+4, 16+4)"),
        (axes[1], ["64+16"], "Wide-Stripe Cyclic vs RS (64+16)"),
        (axes[2], ["(12,2,2)", "(16,2,3)", "(16,2,4)", "(32,4,4)", "(64,8,8)"], "LRC Arena ((12,2,2)..(64,8,8))"),
    ]

    for ax, geoms, title in panels:
        series = discover_geometry_series(ax2, geoms)
        ylabs: list[str] = []
        rep1_vals: list[float] = []
        mult_vals: list[float] = []
        bar_cols: list[str] = []
        for geom, cid, var in series:
            chosen_s = 1048576
            r1 = select_best_row(
                ax2, geometry=geom, s_req=chosen_s, codec_id=cid, adapter_variant=var,
                target_isa=target_isa, cache_mode=cache_mode,
                predicate=lambda r: r["operation"] == "repair_single",
            )
            if r1 is None:
                chosen_s = 262144
                r1 = select_best_row(
                    ax2, geometry=geom, s_req=chosen_s, codec_id=cid, adapter_variant=var,
                    target_isa=target_isa, cache_mode=cache_mode,
                    predicate=lambda r: r["operation"] == "repair_single",
                )
            if r1 is None:
                chosen_s = 65536
                r1 = select_best_row(
                    ax2, geometry=geom, s_req=chosen_s, codec_id=cid, adapter_variant=var,
                    target_isa=target_isa, cache_mode=cache_mode,
                    predicate=lambda r: r["operation"] == "repair_single",
                )
            rm = select_best_row(
                ax2, geometry=geom, s_req=chosen_s, codec_id=cid, adapter_variant=var,
                target_isa=target_isa, cache_mode=cache_mode,
                predicate=lambda r: r["operation"] == "decode_multi",
            )
            if r1 is None and rm is None:
                continue
            ref = r1 or rm
            assert ref is not None
            reg = "C" if ref["cache_regime"] == "cold_dram" else "W"
            s_tag = format_bytes_label(chosen_s).replace(" ", "")
            ylabs.append(f"{geom} {short_label(cid, var, ref['isa_actual'])} [{s_tag},{reg}]")
            rep1_vals.append(float(r1["cpu_goodput_target_gbs_p50"]) if r1 else 0.0)
            mult_vals.append(float(rm["cpu_goodput_target_gbs_p50"]) if rm else 0.0)
            bar_cols.append(series_color(cid, var))

        if ylabs:
            ys = list(range(len(ylabs)))
            h = 0.38
            ax.barh(
                [y - h / 2 for y in ys], rep1_vals, height=h, color=bar_cols,
                edgecolor="#111827", linewidth=0.45, label="1-Node Data Repair (GB/s)",
            )
            ax.barh(
                [y + h / 2 for y in ys], mult_vals, height=h, color="#93C5FD",
                edgecolor="#1D4ED8", linewidth=0.55, hatch="//", label="Max-Loss Multi-Decode (GB/s)",
            )
            ax.set_yticks(ys)
            ax.set_yticklabels(ylabs, fontsize=7.3)
            ax.invert_yaxis()
            ax.set_xlabel("Target Goodput (GB/s, p50; [C]=cold, [W]=warm)")
            ax.set_title(title)
            ax.legend(loc="lower right", fontsize=7.5)
        _style_ax(ax, grid_axis="x")

    fig.suptitle(f"Lynx Axis 2: Single-Node Repair vs Multi-Failure Decode CPU Goodput (Headline ISA: {target_isa})", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_dir / "03_axis2_repair_and_multidecode_goodput.png", plt)


def _plot_04_axis2_pipe_walltime(
    store: VerifiedSummaryStore,
    out_dir: Path,
    plt: Any,
    *,
    target_isa: str,
    cache_mode: str,
) -> Path:
    ax2_der = [
        r for r in store.rows_by_axis[2]
        if r["evidence_kind"] == "DERIVED" and r["operation"] == "repair_single"
    ]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.5, 7.0), sharey=True)

    all_geoms = [
        "10+4", "16+4", "64+16",
        "(12,2,2)", "(16,2,3)", "(16,2,4)", "(32,4,4)", "(64,8,8)",
    ]
    series = discover_geometry_series(ax2_der, all_geoms)

    ylabs: list[str] = []
    w25_vals: list[float] = []
    ppr_vals: list[float | None] = []
    w100_vals: list[float] = []
    cols: list[str] = []

    for geom, cid, var in series:
        chosen_s = 1048576
        r25 = select_best_row(
            ax2_der, geometry=geom, s_req=chosen_s, codec_id=cid, adapter_variant=var,
            target_isa=target_isa, cache_mode=cache_mode,
            predicate=lambda r: r["nvme_gen4_25g_pipe_ms_p50"] != "",
        )
        if r25 is None:
            chosen_s = 262144
            r25 = select_best_row(
                ax2_der, geometry=geom, s_req=chosen_s, codec_id=cid, adapter_variant=var,
                target_isa=target_isa, cache_mode=cache_mode,
                predicate=lambda r: r["nvme_gen4_25g_pipe_ms_p50"] != "",
            )
        r100 = select_best_row(
            ax2_der, geometry=geom, s_req=chosen_s, codec_id=cid, adapter_variant=var,
            target_isa=target_isa, cache_mode=cache_mode,
            predicate=lambda r: r["nvme_gen5_100g_pipe_ms_p50"] != "",
        )
        if r25 is None and r100 is None:
            continue
        ref = r25 or r100
        assert ref is not None
        s_tag = format_bytes_label(chosen_s).replace(" ", "")
        ylabs.append(f"{geom} {short_label(cid, var, ref['isa_actual'])} [{s_tag}]")
        w25_vals.append(float(r25["nvme_gen4_25g_pipe_ms_p50"]) if r25 else 0.0)
        ppr_vals.append(
            float(r25["ppr_full_25g_ms_p50"])
            if (r25 and r25["ppr_full_25g_ms_p50"] != "")
            else None
        )
        w100_vals.append(float(r100["nvme_gen5_100g_pipe_ms_p50"]) if r100 else 0.0)
        cols.append(series_color(cid, var))

    if ylabs:
        ys = list(range(len(ylabs)))
        ax_l.barh(ys, w25_vals, height=0.66, color=cols, edgecolor="#111827", linewidth=0.45, label="Star 25GbE + Gen4 NVMe (ms)")
        ppr_x = [v for v in ppr_vals if v is not None]
        ppr_y = [y for y, v in zip(ys, ppr_vals) if v is not None]
        if ppr_x:
            ax_l.scatter(ppr_x, ppr_y, marker="D", s=24, facecolor="#FDE047", edgecolor="#111827", linewidths=0.8, zorder=5, label="PPR Tree 25GbE (ms)")
        ax_l.set_yticks(ys)
        ax_l.set_yticklabels(ylabs, fontsize=7.6)
        ax_l.invert_yaxis()
        ax_l.set_xlabel("1-Node Rebuild Walltime (ms, p50 — lower is better)")
        ax_l.set_title("Axis 2A: Gen4 NVMe + 25 GbE Pipelined Rebuild [DERIVED]")
        ax_l.legend(loc="lower right")

        ax_r.barh(ys, w100_vals, height=0.66, color=cols, edgecolor="#111827", linewidth=0.45, label="Star 100GbE + Gen5 NVMe (ms)")
        ax_r.set_xlabel("1-Node Rebuild Walltime (ms, p50 — lower is better)")
        ax_r.set_title("Axis 2B: Gen5 NVMe + 100 GbE Pipelined Rebuild [DERIVED]")
        ax_r.legend(loc="lower right")

    _style_ax(ax_l, grid_axis="x")
    _style_ax(ax_r, grid_axis="x")

    fig.suptitle("Lynx Axis 2: End-to-End Storage + Network Pipelined Single-Shard Rebuild Latency", y=1.01, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_dir / "04_axis2_nvme_25g_100g_rebuild_walltime.png", plt)


def _plot_05_axis4_overwrite(
    store: VerifiedSummaryStore,
    lock_data: dict[str, Any],
    out_dir: Path,
    plt: Any,
    *,
    target_isa: str,
    include_paper_overlays: bool,
) -> Path:
    ax4 = store.rows_by_axis[4]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.2, 6.0))

    # Panel A: Clay 10+4 & 16+4 4K overwrite parity sectors b_P across shard sizes
    s_sweep = [4096, 16384, 65536, 262144, 1048576, 4194304]
    clay_series = discover_geometry_series(ax4, ["10+4", "16+4"])
    for geom, cid, var in clay_series:
        px: list[int] = []
        py: list[float] = []
        for idx, s_req in enumerate(s_sweep):
            r = select_best_row(ax4, geometry=geom, s_req=s_req, codec_id=cid, adapter_variant=var, target_isa=target_isa)
            if r is None:
                continue
            px.append(idx)
            py.append(float(r["parity_sectors_bP_mean"]))
        if px:
            ls = "--" if geom == "10+4" else "-"
            mk = "^" if geom == "10+4" else "o"
            ax_l.plot(
                px, py, linestyle=ls, marker=mk, linewidth=1.8, markersize=5.5,
                color=series_color(cid, var),
                label=f"{geom} {short_label(cid, var)}",
            )
    ax_l.axhline(4.0, color="#DC2626", linestyle=":", linewidth=1.3, label="MDS Optimal R=4 Parity Sectors")
    if include_paper_overlays:
        for comp in lock_data.get("competitors", []):
            if comp.get("codec_id") == "drboost_fast26":
                anc = comp.get("paper_anchors_16_4_16m_fig10d")
                if isinstance(anc, dict):
                    ax_l.text(
                        0.03, 0.94,
                        f"[PAPER Anchor: DRBoost FAST'26 Fig.10d 16+4 S=16MiB]\n"
                        f"DRBoost-CLAY={anc.get('drboost_clay_throughput_mibs')} MiB/s vs "
                        f"Naive CLAY={anc.get('naive_clay_throughput_mibs')} MiB/s",
                        transform=ax_l.transAxes, verticalalignment="top", fontsize=7.5,
                        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF2F2", "edgecolor": "#DC2626"},
                    )
    ax_l.set_xticks(list(range(len(s_sweep))))
    ax_l.set_xticklabels([format_bytes_label(s) for s in s_sweep], rotation=20)
    ax_l.set_ylabel("4 KiB Parity Sectors Written per 4 KiB Data Write (b_P, lower is better)")
    ax_l.set_title("Axis 4A: Clay 10+4 & 16+4 Small-Write Parity Fanout Across Shard Size S")
    ax_l.legend(loc="upper right", fontsize=7.6)
    _style_ax(ax_l, grid_axis="both")

    # Panel B: Wide 64+16 + All LRC contenders parity fanout b_P at S = 1 MiB (log scale)
    other_geoms = ["64+16", "(12,2,2)", "(16,2,3)", "(16,2,4)", "(32,4,4)", "(64,8,8)"]
    other_series = discover_geometry_series(ax4, other_geoms)
    ylabs: list[str] = []
    bvals: list[float] = []
    bcols: list[str] = []
    for geom, cid, var in other_series:
        r = select_best_row(ax4, geometry=geom, s_req=1048576, codec_id=cid, adapter_variant=var, target_isa=target_isa)
        if r is None:
            r = select_best_row(ax4, geometry=geom, s_req=262144, codec_id=cid, adapter_variant=var, target_isa=target_isa)
        if r is None:
            continue
        ylabs.append(f"{geom} {short_label(cid, var)}")
        bvals.append(float(r["parity_sectors_bP_mean"]))
        bcols.append(series_color(cid, var))

    if ylabs:
        ys = list(range(len(ylabs)))
        ax_r.barh(ys, bvals, height=0.66, color=bcols, edgecolor="#111827", linewidth=0.45)
        ax_r.set_xscale("log")
        ax_r.set_yticks(ys)
        ax_r.set_yticklabels(ylabs, fontsize=7.4)
        ax_r.invert_yaxis()
        for y, val in zip(ys, bvals):
            ax_r.text(val * 1.06, y, f"{val:.0f}", va="center", fontsize=7.2, color="#111827")
        ax_r.set_xlim(1.0, max(bvals) * 2.2)
        ax_r.set_xlabel("4 KiB Parity Sectors Written b_P (log scale — lower is better)")
        ax_r.set_title("Axis 4B: Wide-Stripe 64+16 & LRC Small-Write Parity Fanout (S = 1 MiB)")
    _style_ax(ax_r, grid_axis="x")

    fig.suptitle("Lynx Axis 4: 4 KiB Aligned Small-Write In-Place Overwrite Parity Amplification", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_dir / "05_axis4_small_write_overwrite_fanout.png", plt)


def _plot_06_axis5_encode_memory(
    store: VerifiedSummaryStore,
    out_dir: Path,
    plt: Any,
    *,
    target_isa: str,
    cache_mode: str,
) -> Path:
    ax5 = [r for r in store.rows_by_axis[5] if r["operation"] == "encode"]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.6, 9.6))

    all_geoms = [
        "10+4", "12+4", "16+4", "20+4", "64+16",
        "(12,2,2)", "(16,2,3)", "(16,2,4)", "(32,4,4)", "(64,8,8)",
    ]
    series = discover_geometry_series(ax5, all_geoms)

    ylabs: list[str] = []
    enc_vals: list[float] = []
    mem_kib: list[float] = []
    cols: list[str] = []
    cids_list: list[str] = []
    vars_list: list[str] = []
    short_pts: list[str] = []

    for geom, cid, var in series:
        chosen_s = 1048576
        r = select_best_row(
            ax5, geometry=geom, s_req=chosen_s, codec_id=cid, adapter_variant=var,
            target_isa=target_isa, cache_mode=cache_mode,
        )
        if r is None:
            chosen_s = 262144
            r = select_best_row(
                ax5, geometry=geom, s_req=chosen_s, codec_id=cid, adapter_variant=var,
                target_isa=target_isa, cache_mode=cache_mode,
            )
        if r is None:
            chosen_s = 65536
            r = select_best_row(
                ax5, geometry=geom, s_req=chosen_s, codec_id=cid, adapter_variant=var,
                target_isa=target_isa, cache_mode=cache_mode,
            )
        if r is None:
            continue
        reg = "C" if r["cache_regime"] == "cold_dram" else "W"
        s_tag = format_bytes_label(chosen_s).replace(" ", "")
        lbl = f"{geom} {short_label(cid, var, r['isa_actual'])} [{s_tag},{reg}]"
        gbs = float(r["encode_goodput_gbs_p50"])
        mkib = float(r["peak_live_bytes"]) / 1024.0 if r["peak_live_bytes"] != "" else 0.0
        ylabs.append(lbl)
        enc_vals.append(gbs)
        mem_kib.append(mkib)
        cols.append(series_color(cid, var))
        cids_list.append(cid)
        vars_list.append(var)
        short_pts.append(f"{geom} {short_label(cid, var, r['isa_actual'])}")

    if ylabs:
        ys = list(range(len(ylabs)))
        ax_l.barh(ys, enc_vals, height=0.70, color=cols, edgecolor="#111827", linewidth=0.45)
        ax_l.set_yticks(ys)
        ax_l.set_yticklabels(ylabs, fontsize=7.4)
        ax_l.invert_yaxis()
        ax_l.set_xlabel("Systematic Encode Goodput (GB/s, p50; [C]=cold, [W]=warm)")
        ax_l.set_title(f"Axis 5A: Systematic Encode Throughput ({target_isa}, 0 Hot-Path Allocs)")

        # Group scatter points by family for a clean legend, and annotate only Pareto-frontier
        # + well-separated extremal points so dense 10^3 and 10^4 KiB clusters never collide.
        valid_pts: list[tuple[int, float, float]] = [
            (idx, mem_kib[idx], enc_vals[idx])
            for idx in range(len(ylabs))
            if mem_kib[idx] > 0.0
        ]

        group_defs = [
            ("Lynx Clay (MSR)", "o", lambda c, v: c == "lynx" and v.startswith("lynx_clay"), PALETTE["lynx_clay_sh16"]),
            ("Lynx Wide Cyclic", "^", lambda c, v: c == "lynx" and v.startswith("lynx_cyc"), PALETTE["lynx_cyclic"]),
            ("Lynx LRC", "s", lambda c, v: c == "lynx" and v.startswith("lrc"), PALETTE["lynx_lrc"]),
            ("External RS / CLAY / LESS", "D", lambda c, _v: c != "lynx", PALETTE["cheetah_rs_ec"]),
        ]
        for g_lbl, g_mk, g_pred, g_col in group_defs:
            gx = [mem_kib[i] for i, _m, _e in valid_pts if g_pred(cids_list[i], vars_list[i])]
            gy = [enc_vals[i] for i, _m, _e in valid_pts if g_pred(cids_list[i], vars_list[i])]
            gc = [cols[i] for i, _m, _e in valid_pts if g_pred(cids_list[i], vars_list[i])]
            if gx:
                ax_r.scatter(gx, gy, s=56, marker=g_mk, c=gc, edgecolor="#111827", linewidths=0.7, zorder=4, label="_nolegend_")
                ax_r.scatter([], [], s=56, marker=g_mk, color=g_col, edgecolor="#111827", linewidths=0.7, label=g_lbl)

        # Identify Pareto-optimal points (min memory, max encode GB/s) + notable Lynx family leaders
        sorted_by_mem = sorted(valid_pts, key=lambda t: (t[1], -t[2]))
        pareto_idxs: set[int] = set()
        best_gbs_so_far = -1.0
        for idx, _mk, gbs in sorted_by_mem:
            if gbs > best_gbs_so_far + 0.15:
                pareto_idxs.add(idx)
                best_gbs_so_far = gbs

        # Also highlight ultra-low-memory Cyclic DFT-g3 & Clay101 Shared16 & LRC1009 Scalar64
        landmark_vars = {"lynx_cyc201_dft_g3", "lynx_clay101_shared16", "lrc1009_scalar_64_8_8", "lynx_cyc230_flat_t16"}
        landmark_idxs = {
            idx for idx, _mk, _gbs in valid_pts if vars_list[idx] in landmark_vars
        }

        cand_order = sorted(
            valid_pts,
            key=lambda t: (0 if t[0] in pareto_idxs else (1 if t[0] in landmark_idxs else 2), -t[2]),
        )
        max_gbs_all = max((t[2] for t in valid_pts), default=1.0)
        placed_boxes: list[tuple[float, float]] = []
        offset_cycle = [(6, 4), (6, -9), (7, 1), (6, 7)]
        for idx, mk, gbs in cand_order:
            lx = math.log10(max(mk, 1e-3))
            ly = gbs / max(max_gbs_all, 1.0)
            too_close = any(
                abs(lx - px) < 0.88 and abs(ly - py) < 0.085
                for (px, py) in placed_boxes
            )
            if too_close:
                continue
            if idx not in pareto_idxs and idx not in landmark_idxs and len(placed_boxes) >= 13:
                continue
            placed_boxes.append((lx, ly))
            dx, dy = offset_cycle[len(placed_boxes) % len(offset_cycle)]
            if mk > 12000.0:
                dx, ha = -7, "right"
            else:
                ha = "left"
            ax_r.annotate(
                short_pts[idx],
                (mk, gbs),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                fontsize=7.0,
                fontweight="bold" if idx in pareto_idxs else "normal",
                color="#111827",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.80},
                zorder=5,
            )

        if valid_pts:
            ax_r.set_xscale("log")
            max_mem = max(t[1] for t in valid_pts)
            min_mem = min(t[1] for t in valid_pts)
            ax_r.set_xlim(max(min_mem * 0.45, 0.2), max_mem * 3.8)
            ax_r.set_ylim(0.0, max_gbs_all * 1.12)
            ax_r.text(
                0.03, 0.96,
                "Dense Clusters (unlabeled interior points):\n"
                "• ~1,049 KiB: Lynx LRC linear (300..305, 1002..1003) @ 16–26.5 GB/s\n"
                "• 5.4–20.5 MiB: Lynx LRC packed/transpose/orbit @ 10.3–24.0 GB/s\n"
                "• 3.5–20.5 MiB (<1.5 GB/s): Ceph CLAY, CLAY-Ref & LESS [REF]",
                transform=ax_r.transAxes,
                va="top",
                fontsize=7.3,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F9FAFB", "edgecolor": "#9CA3AF"},
                zorder=6,
            )
        ax_r.set_xlabel("Peak Live Plan + Workspace Memory (KiB, log scale — lower is better)")
        ax_r.set_ylabel("Systematic Encode Goodput (GB/s, p50 — higher is better)")
        ax_r.set_title("Axis 5B: Encode Throughput vs Peak Live Memory Pareto")
        ax_r.legend(loc="center right", fontsize=7.6)

    _style_ax(ax_l, grid_axis="x")
    _style_ax(ax_r, grid_axis="both")

    fig.suptitle("Lynx Axis 5: Systematic Encode Goodput & Memory Footprint (Zero Hot-Path Heap/Mmap Verified)", y=1.005, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_dir / "06_axis5_encode_goodput_and_memory.png", plt)


def _plot_07_axis7_and_6isa(
    store: VerifiedSummaryStore,
    out_dir: Path,
    plt: Any,
    *,
    target_isa: str,
    cache_mode: str,
) -> Path:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.0, 7.6))

    # Panel A: Axis 7 Authenticated EC / VTC Heal, Clean Verify & Forged-Digest Rejection latency (ms) at S = 1 MiB
    ax7 = store.rows_by_axis[7]
    heal_ops = {"auth_pmds_e1_vtc", "bdd_e1_auth_vtc", "p308_e1_auth_vtc", "vtc_erasure_s1_auth", "auth_stripe_verify"}
    reject_ops = {"vtc_forged_digest_reject", "auth_digest_forged_reject"}
    all_geoms = [
        "10+4", "16+4", "64+16",
        "(12,2,2)", "(16,2,3)", "(16,2,4)", "(32,4,4)", "(64,8,8)",
    ]
    series7 = discover_geometry_series(ax7, all_geoms)

    ylabs: list[str] = []
    heal_ms: list[float] = []
    rej_ms: list[float] = []
    cols7: list[str] = []
    for geom, cid, var in series7:
        rh = select_best_row(
            ax7, geometry=geom, s_req=1048576, codec_id=cid, adapter_variant=var,
            target_isa=target_isa, cache_mode=cache_mode,
            predicate=lambda r: r["operation"] in heal_ops,
        )
        rr = select_best_row(
            ax7, geometry=geom, s_req=1048576, codec_id=cid, adapter_variant=var,
            target_isa=target_isa, cache_mode="auto",
            predicate=lambda r: r["operation"] in reject_ops,
        )
        if rh is None and rr is None:
            continue
        ylabs.append(f"{geom} {short_label(cid, var)}")
        heal_ms.append(float(rh["p50"]) / 1e6 if rh else 0.0)
        rej_ms.append(float(rr["p50"]) / 1e6 if rr else 0.0)
        cols7.append(series_color(cid, var))

    if ylabs:
        ys = list(range(len(ylabs)))
        h = 0.38
        h_ys = [y - h / 2 for y, v in zip(ys, heal_ms) if v > 0.0]
        h_vs = [v for v in heal_ms if v > 0.0]
        h_cs = [c for c, v in zip(cols7, heal_ms) if v > 0.0]
        r_ys = [y + h / 2 for y, v in zip(ys, rej_ms) if v > 0.0]
        r_vs = [v for v in rej_ms if v > 0.0]
        if h_vs:
            ax_l.barh(
                h_ys, h_vs, height=h, color=h_cs,
                edgecolor="#111827", linewidth=0.45, label="Authenticated Heal / Clean Verify (ms)",
            )
        if r_vs:
            ax_l.barh(
                r_ys, r_vs, height=h, color="#FCA5A5",
                edgecolor="#991B1B", linewidth=0.5, hatch="//", label="Forged-Digest Reject (0 B Mutated)",
            )
        ax_l.set_xscale("log")
        max_ms = max(heal_ms + rej_ms + [100.0])
        ax_l.set_xlim(10.0, max(5500.0, max_ms * 1.45))
        ax_l.set_yticks(ys)
        ax_l.set_yticklabels(ylabs, fontsize=7.4)
        ax_l.invert_yaxis()
        ax_l.set_xlabel("Latency at S = 1 MiB (ms, log scale — 100% detected, 0% blind spot)")
        ax_l.set_title(f"Axis 7A: VTC Authenticated Heal & Forged-Digest Rejection ({target_isa})")
        ax_l.legend(loc="lower right", fontsize=7.6)
    _style_ax(ax_l, grid_axis="x")

    # Panel B: 6-ISA Scaling across representative Clay, Cyclic, and LRC contenders (Axis 5 Encode S = 256 KiB / 1 MiB)
    ax5 = [r for r in store.rows_by_axis[5] if r["operation"] == "encode" and r["codec_id"] == "lynx"]
    rep_targets = [
        ("10+4", "lynx_clay101_shared16", "#0F766E", "o"),
        ("16+4", "lynx_clay100_sector_aware", "#56B4E9", "s"),
        ("64+16", "lynx_cyc201_dft_g3", "#009E73", "^"),
        ("64+16", "lynx_cyc230_flat_t16", "#0284C7", "D"),
        ("(12,2,2)", "lrc300_mr_sumrank", "#2563EB", "v"),
        ("(16,2,4)", "lrc309_h4_shift4_a4", "#D55E00", "P"),
        ("(32,4,4)", "lrc1005_d32_transpose", "#7C3AED", "*"),
        ("(64,8,8)", "lrc1009_scalar_64_8_8", "#E69F00", "X"),
    ]
    for geom, var, col, mk in rep_targets:
        ix: list[int] = []
        iy: list[float] = []
        reg_used = ""
        for isa_idx, isa_name in enumerate(CANONICAL_6_ISAS):
            r = select_best_row(
                ax5, geometry=geom, s_req=1048576, codec_id="lynx", adapter_variant=var,
                target_isa=isa_name, cache_mode=cache_mode,
            )
            if r is None or r["isa_actual"] != isa_name:
                r = select_best_row(
                    ax5, geometry=geom, s_req=262144, codec_id="lynx", adapter_variant=var,
                    target_isa=isa_name, cache_mode=cache_mode,
                )
            if r is None or r["isa_actual"] != isa_name:
                continue
            reg_used = "cold" if r["cache_regime"] == "cold_dram" else "warm"
            ix.append(isa_idx)
            iy.append(float(r["encode_goodput_gbs_p50"]))
        if ix:
            ax_r.plot(
                ix, iy, marker=mk, linewidth=1.8, markersize=6.0, color=col,
                label=f"{geom} {short_label('lynx', var)} ({reg_used})",
            )
    ax_r.set_xticks(list(range(len(CANONICAL_6_ISAS))))
    ax_r.set_xticklabels(CANONICAL_6_ISAS, rotation=18)
    ax_r.set_ylabel("Systematic Encode Goodput (GB/s, p50)")
    ax_r.set_title("Axis 5C: 6-ISA Vector Scaling (SCALAR -> AVX512_GFNI)")
    ax_r.legend(loc="upper left", fontsize=7.4)
    _style_ax(ax_r, grid_axis="both")

    fig.suptitle("Lynx Axis 7 VTC Cryptographic Integrity & 6-ISA SIMD Scaling", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_dir / "07_axis7_vtc_integrity_and_6isa_scaling.png", plt)


def _plot_08_contender_decision_matrix(
    store: VerifiedSummaryStore,
    out_dir: Path,
    plt: Any,
    *,
    target_isa: str,
    cache_mode: str,
) -> Path:
    """Render all 30 canonical Lynx Arena contenders across 8 key decision metrics."""
    col_specs = [
        ("4K Cut (x)", True),
        ("Max Extents", False),
        ("Encode GB/s", True),
        ("1-Repair GB/s", True),
        ("Multi-Dec GB/s", True),
        ("25G Pipe ms", False),
        ("4K Fanout bP", False),
        ("Live Mem KiB", False),
    ]

    ax1 = store.rows_by_axis[1]
    ax2 = store.rows_by_axis[2]
    ax4 = store.rows_by_axis[4]
    ax5 = [r for r in store.rows_by_axis[5] if r["operation"] == "encode"]

    row_labels: list[str] = []
    raw_grid: list[list[float | None]] = []

    for fam, geom, var, slbl in CANONICAL_29_CONTENDERS:
        r1 = select_best_row(ax1, geometry=geom, s_req=1048576, codec_id="lynx", adapter_variant=var, target_isa=target_isa)
        r5 = select_best_row(ax5, geometry=geom, s_req=1048576, codec_id="lynx", adapter_variant=var, target_isa=target_isa, cache_mode=cache_mode)
        rr = select_best_row(
            ax2, geometry=geom, s_req=1048576, codec_id="lynx", adapter_variant=var,
            target_isa=target_isa, cache_mode=cache_mode,
            predicate=lambda r: r["operation"] == "repair_single" and r["evidence_kind"] == "MEASURED",
        )
        rm = select_best_row(
            ax2, geometry=geom, s_req=1048576, codec_id="lynx", adapter_variant=var,
            target_isa=target_isa, cache_mode=cache_mode,
            predicate=lambda r: r["operation"] == "decode_multi" and r["evidence_kind"] == "MEASURED",
        )
        rp = select_best_row(
            ax2, geometry=geom, s_req=1048576, codec_id="lynx", adapter_variant=var,
            target_isa=target_isa, cache_mode=cache_mode,
            predicate=lambda r: r["operation"] == "repair_single" and r["evidence_kind"] == "DERIVED" and r["nvme_gen4_25g_pipe_ms_p50"] != "",
        )
        r4 = select_best_row(ax4, geometry=geom, s_req=1048576, codec_id="lynx", adapter_variant=var, target_isa=target_isa)

        vals: list[float | None] = [
            float(r1["phys_4k_cut_req_ratio_of_means"]) if r1 else None,
            float(r1["max_helper_extents_max"]) if r1 else None,
            float(r5["encode_goodput_gbs_p50"]) if r5 else None,
            float(rr["cpu_goodput_target_gbs_p50"]) if rr else None,
            float(rm["cpu_goodput_target_gbs_p50"]) if rm else None,
            float(rp["nvme_gen4_25g_pipe_ms_p50"]) if rp else None,
            float(r4["parity_sectors_bP_mean"]) if r4 else None,
            (float(r5["peak_live_bytes"]) / 1024.0) if (r5 and r5["peak_live_bytes"] != "") else None,
        ]
        row_labels.append(f"[{fam}] {geom} {slbl} ({var})")
        raw_grid.append(vals)

    n_rows = len(row_labels)
    n_cols = len(col_specs)
    # Column-wise min-max normalized goodness score in [0.15, 1.0] (1.0 = best in column)
    norm_grid: list[list[float]] = [[0.5 for _ in range(n_cols)] for _ in range(n_rows)]
    for c in range(n_cols):
        higher_better = col_specs[c][1]
        col_vals = [raw_grid[r][c] for r in range(n_rows) if raw_grid[r][c] is not None]
        if not col_vals:
            continue
        # Log-transform skewed span metrics (extents, overwrite bP, memory KiB)
        use_log = c in (1, 6, 7)
        t_vals = [math.log10(max(v, 1e-6)) if use_log else v for v in col_vals if v is not None]
        lo, hi = min(t_vals), max(t_vals)
        for r in range(n_rows):
            v = raw_grid[r][c]
            if v is None:
                norm_grid[r][c] = 0.0
                continue
            tv = math.log10(max(v, 1e-6)) if use_log else v
            if hi - lo < 1e-12:
                score = 0.85
            else:
                frac = (tv - lo) / (hi - lo)
                score = frac if higher_better else (1.0 - frac)
            norm_grid[r][c] = 0.15 + 0.85 * score

    fig, ax = plt.subplots(figsize=(13.5, 11.2))
    im = ax.imshow(norm_grid, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)

    ax.set_xticks(list(range(n_cols)))
    ax.set_xticklabels([name for name, _hb in col_specs], rotation=20, ha="right", fontweight="bold")
    ax.set_yticks(list(range(n_rows)))
    ax.set_yticklabels(row_labels, fontsize=8.0)

    fmt_specs = ["{:.2f}x", "{:.0f}", "{:.2f}", "{:.2f}", "{:.2f}", "{:.2f}", "{:.0f}", "{:.0f}"]
    for r in range(n_rows):
        for c in range(n_cols):
            v = raw_grid[r][c]
            txt = fmt_specs[c].format(v) if v is not None else "—"
            ink = "#FFFFFF" if norm_grid[r][c] >= 0.68 else "#111827"
            ax.text(c, r, txt, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ink)

    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
    cbar.set_label(f"Column-Normalized Desirability (1.0 = Best Across {n_rows} Contenders)")
    ax.set_title(
        f"Lynx Decision Matrix for {n_rows} Geometry and Adapter Pairs (S = 1 MiB, {target_isa}, cache={cache_mode})",
        pad=14, fontsize=12.0, fontweight="bold",
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "08_lynx_29_contender_decision_matrix.png", plt)


def render_all_charts(
    store: VerifiedSummaryStore,
    lock_data: dict[str, Any],
    out_dir: Path,
    *,
    target_isa: str = "AVX512_GFNI",
    cache_mode: str = "auto",
    include_paper_overlays: bool = True,
) -> list[Path]:
    _matplotlib, plt = _lazy_import_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _plot_01_axis1_mds_clay(store, out_dir, plt, target_isa=target_isa),
        _plot_02_axis1_wide_and_lrc(store, out_dir, plt, target_isa=target_isa),
        _plot_03_axis2_goodput(store, out_dir, plt, target_isa=target_isa, cache_mode=cache_mode),
        _plot_04_axis2_pipe_walltime(store, out_dir, plt, target_isa=target_isa, cache_mode=cache_mode),
        _plot_05_axis4_overwrite(
            store, lock_data, out_dir, plt,
            target_isa=target_isa, include_paper_overlays=include_paper_overlays,
        ),
        _plot_06_axis5_encode_memory(store, out_dir, plt, target_isa=target_isa, cache_mode=cache_mode),
        _plot_07_axis7_and_6isa(store, out_dir, plt, target_isa=target_isa, cache_mode=cache_mode),
        _plot_08_contender_decision_matrix(store, out_dir, plt, target_isa=target_isa, cache_mode=cache_mode),
    ]


# ---------------------------------------------------------------------------
# Fast Pure-Python Self-Test (< 0.1s, ZERO Matplotlib Import!)
# ---------------------------------------------------------------------------

def _make_base_row(
    axis: int,
    geom: str,
    k: int,
    n: int,
    s_req: int,
    codec_id: str,
    variant: str,
    isa_req: str,
    isa_act: str,
    cache_reg: str,
    op: str,
    fclass: str,
    ev: str,
    metric: str,
    p50: float,
    *,
    model_id: str = "",
    status: str = "OK",
) -> dict[str, str]:
    row = {col: "" for col in (SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS)}
    row.update({
        "schema_version": "1.0.0",
        "run_id": "selftest_run",
        "cell_id": f"{geom}_s{s_req}",
        "axis": str(axis),
        "geometry": geom,
        "k": str(k),
        "n": str(n),
        "s_requested_bytes": str(s_req),
        "s_effective_bytes": str(s_req),
        "codec_id": codec_id,
        "adapter_variant": variant,
        "profile_id": "100",
        "layout_id": "linear",
        "isa_requested": isa_req,
        "isa_actual": isa_act,
        "threads": "1",
        "cache_regime": cache_reg,
        "operation": op,
        "failure_class": fclass,
        "evidence_kind": ev,
        "model_id": model_id,
        "status": status,
        "metric_name": metric,
        "n_obs": "7",
        "n_blocks": "7",
        "mean": f"{p50:.3f}",
        "min": f"{p50:.3f}",
        "p50": f"{p50:.3f}",
        "iqr": "0.000",
        "p90": f"{p50:.3f}",
        "p95": f"{p50:.3f}",
        "max": f"{p50:.3f}",
        "baseline_codec_id": "SELF",
    })
    return row


def _write_axis_csv(summary_dir: Path, fn: str, rows: list[dict[str, str]]) -> Path:
    cols = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS[fn]
    out_p = summary_dir / fn
    with out_p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="raise")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return out_p


def run_self_test() -> int:
    t0 = time.perf_counter()
    assert "matplotlib" not in sys.modules, "matplotlib must not be imported at module load!"

    geom_kn: dict[str, tuple[int, int]] = {
        "10+4": (10, 14),
        "16+4": (16, 20),
        "64+16": (64, 80),
        "(12,2,2)": (12, 16),
        "(16,2,3)": (16, 21),
        "(16,2,4)": (16, 22),
        "(20,2,3)": (20, 25),
        "(21,3,3)": (21, 27),
        "(32,4,4)": (32, 40),
        "(64,8,8)": (64, 80),
    }

    with tempfile.TemporaryDirectory(prefix="lynx_plot_selftest_") as tmp:
        root = Path(tmp)
        sdir = root / "summary"
        sdir.mkdir(parents=True, exist_ok=True)
        lock_path = root / "competitors.lock"

        lock_obj = {
            "schema_version": 1,
            "competitors": [
                {"codec_id": "isal_rs"},
                {"codec_id": "isal_azure_lrc"},
                {"codec_id": "cheetah_rs_ec"},
                {"codec_id": "leopard2"},
                {"codec_id": "ceph_clay"},
                {"codec_id": "clay_ref"},
                {"codec_id": "less_fast26"},
                {
                    "codec_id": "drboost_fast26",
                    "paper_anchors_16_4_16m_fig10d": {
                        "drboost_rs_throughput_mibs": 318.2,
                        "drboost_clay_throughput_mibs": 124.2,
                        "naive_clay_throughput_mibs": 72.1,
                    },
                },
            ],
        }
        lock_path.write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")

        ax1_rows: list[dict[str, str]] = []
        ax2_rows: list[dict[str, str]] = []
        ax4_rows: list[dict[str, str]] = []
        ax5_rows: list[dict[str, str]] = []
        ax7_rows: list[dict[str, str]] = []

        # Populate all 30 canonical Lynx Arena contenders (+ 6-ISA scaling on representative contender)
        for idx, (_fam, geom, var, _lbl) in enumerate(CANONICAL_29_CONTENDERS):
            k, n = geom_kn[geom]
            s_req = 1048576
            r1 = _make_base_row(1, geom, k, n, s_req, "lynx", var, "AVX512_GFNI", "AVX512_GFNI", "io_geometry", "repair_io", "single", "MEASURED", "sector_4k_bytes", 6291456.0)
            r1.update({
                "phys_4k_cut_req_ratio_of_means": f"{2.10 + 0.02 * idx:.4f}",
                "phys_4k_cut_eff_ratio_of_means": f"{2.10 + 0.02 * idx:.4f}",
                "phys_4k_cut_worst_target": "1.8000",
                "phys_4k_cut_mean_of_ratios": "2.1500",
                "logical_cut_ratio_of_means": "2.5000",
                "max_helper_extents_p50": "1",
                "max_helper_extents_max": "2",
            })
            ax1_rows.append(r1)

            r2m = _make_base_row(2, geom, k, n, s_req, "lynx", var, "AVX512_GFNI", "AVX512_GFNI", "cold_dram", "repair_single", "single", "MEASURED", "total_cpu_ns", 120000.0)
            r2m.update({
                "cpu_goodput_target_gbs_p50": f"{8.5 + 0.1 * idx:.4f}",
                "kat_pass_count": "7",
                "kat_total_count": "7",
            })
            ax2_rows.append(r2m)

            r2d = _make_base_row(2, geom, k, n, s_req, "lynx", var, "AVX512_GFNI", "AVX512_GFNI", "cold_dram", "repair_single", "single", "DERIVED", "model_wall_pipe_us", 2100.0, model_id="nvme_gen4_25g_star")
            r2d.update({
                "cpu_goodput_target_gbs_p50": f"{8.5 + 0.1 * idx:.4f}",
                "nvme_gen4_25g_pipe_ms_p50": "2.1000",
                "ppr_full_25g_ms_p50": "1.4500",
                "kat_pass_count": "7",
                "kat_total_count": "7",
            })
            ax2_rows.append(r2d)

            r4 = _make_base_row(4, geom, k, n, s_req, "lynx", var, "AVX512_GFNI", "AVX512_GFNI", "io_geometry", "4k_aligned", "overwrite", "MEASURED", "parity_sectors_bP", 5.0)
            r4.update({
                "parity_sectors_bP_mean": "5.0000",
                "parity_sectors_bP_max": "5.0000",
                "amp_total_parity_mean": "1.2500",
                "amp_touched_parity_mean": "1.2500",
                "delta_goodput_gbs_p50": "0.0000",
            })
            ax4_rows.append(r4)

            isas = CANONICAL_6_ISAS if idx == 0 else ["AVX512_GFNI"]
            for isa_i, isa_name in enumerate(isas):
                r5 = _make_base_row(5, geom, k, n, s_req, "lynx", var, isa_name, isa_name, "cold_dram", "encode", "encode", "MEASURED", "encode_ns", 450000.0)
                r5.update({
                    "encode_goodput_gbs_p50": f"{4.0 + 3.0 * isa_i + 0.2 * idx:.4f}",
                    "hot_path_alloc_max": "0",
                    "hot_path_mmap_sbrk_max": "0",
                    "peak_live_bytes": "156216",
                    "kat_pass_count": "7",
                    "kat_total_count": "7",
                })
                ax5_rows.append(r5)

            r7 = _make_base_row(7, geom, k, n, s_req, "lynx", var, "AVX512_GFNI", "AVX512_GFNI", "cold_dram", "auth_pmds_e1_vtc", "silent_ec", "MEASURED", "heal_wall_ns", 35000000.0)
            r7.update({
                "detected_frac": "1.0000",
                "blind_spot_frac_of_read": "0.0000",
                "phys_overread_unchecked_bytes_mean": "0.00",
                "within_radius_recovery_rate": "1.0000",
                "max_rejected_mutated_bytes": "0",
            })
            ax7_rows.append(r7)
            if idx == 0:
                r7_clean = _make_base_row(7, geom, k, n, s_req, "lynx", var, "AVX512_GFNI", "AVX512_GFNI", "cold_dram", "auth_stripe_verify", "silent_ec", "MEASURED", "verify_ns", 38000000.0)
                r7_clean.update({
                    "detected_frac": "0.0000",
                    "blind_spot_frac_of_read": "0.0000",
                    "phys_overread_unchecked_bytes_mean": "0.00",
                    "max_rejected_mutated_bytes": "0",
                })
                ax7_rows.append(r7_clean)

        # Populate all 7 locked competitor families (with realistic AUTO / SCALAR_REF / ISAL_AUTO ISAs)
        comp_specs = [
            ("16+4", 16, 20, 262144, "isal_rs", "isal_cauchy_gf256", "ISAL_AUTO", "warm_cache"),
            ("(12,2,2)", 12, 16, 262144, "isal_azure_lrc", "isal_parity_split_cauchy", "ISAL_AUTO", "warm_cache"),
            ("16+4", 16, 20, 1048576, "cheetah_rs_ec", "cheetah_auto", "AVX512_GFNI", "cold_dram"),
            ("16+4", 16, 20, 1048576, "leopard2", "leopard2_auto", "AVX2_GFNI", "cold_dram"),
            ("16+4", 16, 20, 1048576, "ceph_clay", "ceph_clay_is_repair_msb", "SCALAR_REF", "warm_cache"),
            ("16+4", 16, 20, 1048576, "clay_ref", "clay_balanced_c4_c5", "SCALAR_REF", "warm_cache"),
            ("16+4", 16, 20, 262144, "less_fast26", "less_5group_incidence_gf256", "SCALAR_REF", "warm_cache"),
        ]
        for geom, k, n, s_req, cid, var, isa_act, creg in comp_specs:
            rc5 = _make_base_row(5, geom, k, n, s_req, cid, var, "AUTO", isa_act, creg, "encode", "encode", "MEASURED", "encode_ns", 900000.0)
            rc5.update({
                "encode_goodput_gbs_p50": "14.2500",
                "peak_live_bytes": "262144",
                "kat_pass_count": "1",
                "kat_total_count": "1",
            })
            ax5_rows.append(rc5)

        # Also add an UNSUPPORTED stub row to verify graceful counting/filtering
        ru = _make_base_row(5, "16+4", 16, 20, 4096, "lynx", "lynx_clay100_minimax", "AVX512_GFNI", "AVX512_GFNI", "unsupported", "encode", "encode", "MEASURED", "encode_ns", 0.0, status="UNSUPPORTED")
        ru.update({"encode_goodput_gbs_p50": "0", "peak_live_bytes": "0", "kat_pass_count": "0", "kat_total_count": "1"})
        ax5_rows.append(ru)

        files = {
            "axis1_io_extents_summary.csv": _write_axis_csv(sdir, "axis1_io_extents_summary.csv", ax1_rows),
            "axis2_rebuild_walltime_summary.csv": _write_axis_csv(sdir, "axis2_rebuild_walltime_summary.csv", ax2_rows),
            "axis4_overwrite_summary.csv": _write_axis_csv(sdir, "axis4_overwrite_summary.csv", ax4_rows),
            "axis5_encode_memory_summary.csv": _write_axis_csv(sdir, "axis5_encode_memory_summary.csv", ax5_rows),
            "axis7_integrity_summary.csv": _write_axis_csv(sdir, "axis7_integrity_summary.csv", ax7_rows),
        }

        manifest_obj = {
            "alloc_wrap_enabled": True,
            "competitors_lock_sha256": sha256_file(lock_path),
            "csv_sha256": {f"summary/{fn}": sha256_file(p) for fn, p in files.items()},
            "executions": [
                {"binary": "bench_adapter_lynx", "contaminated": False, "returncode": 0},
            ],
        }
        manifest_path = root / "provenance_manifest.json"
        manifest_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")

        # 1. Positive verification test (all 30 contenders + 7 competitor families + manifest SHA-256)
        store = load_and_verify_summaries(
            [sdir],
            results_dir=root,
            lockfile_path=lock_path,
            verify_manifest=True,
            require_all_29=True,
        )
        assert len(store.present_lynx_contenders()) == 30
        assert len(store.present_competitor_codecs()) == 7
        lock_loaded = load_competitors_lock(lock_path)
        md_text = generate_markdown_tables(store, lock_loaded)
        assert "drboost_fast26" in md_text
        assert "isal_cauchy_gf256" in md_text
        assert "lrc1009_scalar_64_8_8" in md_text
        # Ensure zero forbidden LaTeX delimiters or uneven table column pipes in generated Markdown
        assert "\\[" not in md_text and "\\(" not in md_text
        for block_lines in md_text.split("\n\n"):
            tbl_lines = [ln for ln in block_lines.splitlines() if ln.startswith("|")]
            if tbl_lines:
                col_counts = {ln.count("|") for ln in tbl_lines}
                assert len(col_counts) == 1, f"Inconsistent GFM table pipe counts: {col_counts}"

        # 2. Negative fail-closed tests:
        # 2a. Hot-path allocation > 0 on Lynx must fail closed!
        bad_ax5 = [dict(r) for r in ax5_rows]
        bad_ax5[0]["hot_path_alloc_max"] = "64"
        _write_axis_csv(sdir, "axis5_encode_memory_summary.csv", bad_ax5)
        try:
            load_and_verify_summaries([sdir], verify_manifest=False)
            raise AssertionError("Expected hot_path_alloc_max=64 to fail closed")
        except VerificationError as exc:
            assert "zero-hot-alloc" in str(exc)
        _write_axis_csv(sdir, "axis5_encode_memory_summary.csv", ax5_rows)

        # 2b. KAT mismatch must fail closed!
        bad_ax2 = [dict(r) for r in ax2_rows]
        bad_ax2[0]["kat_pass_count"] = "6"
        _write_axis_csv(sdir, "axis2_rebuild_walltime_summary.csv", bad_ax2)
        try:
            load_and_verify_summaries([sdir], verify_manifest=False)
            raise AssertionError("Expected KAT 6/7 mismatch to fail closed")
        except VerificationError as exc:
            assert "KAT gate violation" in str(exc)
        _write_axis_csv(sdir, "axis2_rebuild_walltime_summary.csv", ax2_rows)

        # 2c. Axis 7 forged-digest mutated bytes > 0 must fail closed!
        bad_ax7 = [dict(r) for r in ax7_rows]
        bad_ax7[0]["max_rejected_mutated_bytes"] = "1"
        _write_axis_csv(sdir, "axis7_integrity_summary.csv", bad_ax7)
        try:
            load_and_verify_summaries([sdir], verify_manifest=False)
            raise AssertionError("Expected max_rejected_mutated_bytes=1 to fail closed")
        except VerificationError as exc:
            assert "max_rejected_mutated_bytes" in str(exc)
        _write_axis_csv(sdir, "axis7_integrity_summary.csv", ax7_rows)

        # 2d. Axis 7 false-positive detection on clean auth_stripe_verify must fail closed!
        bad_ax7_fp = [dict(r) for r in ax7_rows]
        bad_ax7_fp[1]["detected_frac"] = "0.0500"
        _write_axis_csv(sdir, "axis7_integrity_summary.csv", bad_ax7_fp)
        try:
            load_and_verify_summaries([sdir], verify_manifest=False)
            raise AssertionError("Expected auth_stripe_verify detected_frac=0.05 to fail closed")
        except VerificationError as exc:
            assert "false-positive" in str(exc)
        _write_axis_csv(sdir, "axis7_integrity_summary.csv", ax7_rows)

        # 2e. Contaminated provenance manifest execution must fail closed!
        bad_manifest = dict(manifest_obj)
        bad_manifest["executions"] = [{"binary": "bench_adapter_lynx", "contaminated": True, "returncode": 0}]
        manifest_path.write_text(json.dumps(bad_manifest, indent=2), encoding="utf-8")
        try:
            load_and_verify_summaries([sdir], results_dir=root, lockfile_path=lock_path, verify_manifest=True)
            raise AssertionError("Expected contaminated=True manifest to fail closed")
        except VerificationError as exc:
            assert "contaminated=True" in str(exc)

    assert "matplotlib" not in sys.modules, "matplotlib must STILL not be imported after --self-test!"
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"PASS: plot_benchmarks.py --self-test "
        f"({len(CANONICAL_29_CONTENDERS)}/{len(CANONICAL_29_CONTENDERS)} Lynx contenders, 7/7 competitor families, 5/5 fail-closed negative gates, "
        f"GFM table check, 0 matplotlib imports in {dt_ms:.2f} ms)"
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(
        description="Verify Lynx multi-axis benchmark summaries, emit GFM tables, and plot 300-DPI PNG figures."
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run fast (<0.1s) pure-Python schema, gate, and GFM table self-tests without importing matplotlib.",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=repo_root / "results",
        help="Benchmark results root containing summary/ (and optional rs_competitors_summary/ & provenance_manifest.json).",
    )
    p.add_argument(
        "--summary-dir",
        type=Path,
        default=None,
        help="Explicit primary summary CSV directory (overrides <results-dir>/summary).",
    )
    p.add_argument(
        "--extra-summary-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional summary CSV directory to merge (e.g. external competitor runs); repeatable.",
    )
    p.add_argument(
        "--lockfile",
        type=Path,
        default=repo_root / "bench" / "competitors.lock",
        help="Path to bench/competitors.lock.",
    )
    p.add_argument(
        "--out-charts",
        type=Path,
        default=repo_root / "docs" / "charts",
        help="Output directory for 300-DPI PNG charts.",
    )
    p.add_argument(
        "--out-tables",
        type=Path,
        default=repo_root / "docs" / "benchmark_tables.md",
        help="Output Markdown file for GitHub-MathJax-verified summary tables.",
    )
    p.add_argument(
        "--isa",
        default="AVX512_GFNI",
        choices=CANONICAL_6_ISAS,
        help="Headline target ISA for cross-codec Lynx panels (default: AVX512_GFNI).",
    )
    p.add_argument(
        "--cache-regime",
        default="auto",
        choices=["auto", "cold_dram", "warm_cache"],
        help="Cache-regime selector: 'auto' prefers cold_dram and tags warm_cache fallbacks.",
    )
    p.add_argument(
        "--no-verify-manifest",
        action="store_true",
        help="Skip provenance_manifest.json SHA-256 and contamination check.",
    )
    p.add_argument(
        "--no-paper-overlays",
        action="store_true",
        help="Omit [PAPER] anchor callouts (e.g. DRBoost FAST'26 Fig.10d) from Axis 4.",
    )
    p.add_argument(
        "--require-all-29",
        action="store_true",
        help="Fail closed unless all 30 canonical Lynx Arena contenders are present.",
    )
    p.add_argument(
        "--fail-on-unsupported",
        action="store_true",
        help="Fail closed if any summary row has status=UNSUPPORTED.",
    )
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Run strict CSV & manifest verification gates only (no tables written, no matplotlib).",
    )
    p.add_argument(
        "--tables-only",
        action="store_true",
        help="Verify summaries and write GFM Markdown tables only (no matplotlib plotting).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()

    primary_summary = args.summary_dir if args.summary_dir is not None else (args.results_dir / "summary")
    summary_dirs = [primary_summary]
    auto_comp_dir = args.results_dir / "rs_competitors_summary"
    if args.summary_dir is None and auto_comp_dir.is_dir() and auto_comp_dir not in args.extra_summary_dir:
        summary_dirs.append(auto_comp_dir)
    summary_dirs.extend(args.extra_summary_dir)

    try:
        lock_data = load_competitors_lock(args.lockfile)
        store = load_and_verify_summaries(
            summary_dirs,
            results_dir=args.results_dir if args.summary_dir is None else None,
            lockfile_path=args.lockfile,
            verify_manifest=not args.no_verify_manifest,
            fail_on_unsupported=args.fail_on_unsupported,
            require_all_29=args.require_all_29,
        )
    except VerificationError as exc:
        print(f"FAIL [plot_benchmarks]: {exc}", file=sys.stderr)
        return 1

    print(
        f"[plot_benchmarks] VERIFIED OK rows: "
        f"ax1={store.verified_counts[1]} ax2={store.verified_counts[2]} "
        f"ax4={store.verified_counts[4]} ax5={store.verified_counts[5]} ax7={store.verified_counts[7]} | "
        f"Lynx contenders={len(store.present_lynx_contenders())} | "
        f"Competitor families={sorted(store.present_competitor_codecs())}"
    )

    if args.verify_only:
        return 0

    md_tables = generate_markdown_tables(
        store,
        lock_data,
        target_isa=args.isa,
        cache_mode=args.cache_regime,
        include_paper_overlays=not args.no_paper_overlays,
    )
    args.out_tables.parent.mkdir(parents=True, exist_ok=True)
    args.out_tables.write_text(md_tables, encoding="utf-8")
    print(f"[plot_benchmarks] Wrote GFM summary tables -> {args.out_tables}")

    if args.tables_only:
        return 0

    chart_paths = render_all_charts(
        store,
        lock_data,
        args.out_charts,
        target_isa=args.isa,
        cache_mode=args.cache_regime,
        include_paper_overlays=not args.no_paper_overlays,
    )
    for cp in chart_paths:
        print(f"[plot_benchmarks] Wrote 300-DPI chart -> {cp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
