#!/usr/bin/env python3
"""Generate clean, uncluttered benchmark charts for Lynx (7 active profiles).

Reads strictly from verified Lynx summary CSV directories (zero hardcoded metrics)
and produces crisp 200-DPI PNG charts:
  1. lynx_clay101_vs_competitors.png - Clay101 Shared16 (10+4, 16+4) vs Intel ISA-L RS & 512-bit ISA-L Ceph-CLAY / LESS-5Grp
  2. lynx_wide64_vs_rs.png           - Wide-Stripe 64+16 (Cyc230 Flat-T16) vs Cheetah RS & Leopard2 (AVX2, data-only)
  3. lynx_lrc_performance.png        - Selected MR-LRC Geometries (LRC300, LRC311 & LRC312) Encode, Local Repair & Multi-Erasure
  4. lynx_isa_scaling.png            - Multi-ISA Scaling across 6 x86-64 ISAs (uniform S = 256 KiB)

Fail-closed integrity gates (enabled by default):
  - Requires and verifies provenance_manifest.json by default (SHA-256 of all manifest-listed CSVs including
    summary/, raw/, and rs_competitors_summary/ when recorded, diagnostics_report.json when present,
    competitors_lock_sha256 when --lockfile is given, alloc_wrap_enabled == true globally and on all Lynx
    executions, zero contamination, and primary summary run_id match).
  - Validates status == OK, exact axis & metric_name, n_obs > 0, s_effective_bytes alignment,
    kat_pass_count == kat_total_count == n_obs (Axes 2 & 5), hot_path_alloc_max == 0 and
    hot_path_mmap_sbrk_max == 0 (Axis 5 Lynx rows), and positive finite metrics.
  - Computes speedup ratios directly from exact median nanoseconds (p50) rather than rounded GB/s.
  - Strictly pairs identical shard sizes and cache regimes inside every panel.
  - Auto-discovers sibling rs_competitors_summary/ when --rs-summary-dir is omitted.
  - Passes cleanly under `python3 -B -W error::UserWarning`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito-inspired colorblind-safe palette
NAVY = "#004488"
TEAL = "#009988"
SKY = "#00A8E8"
AMBER = "#E67E00"
CRIMSON = "#CC3311"
SLATE = "#334155"
MUTED = "#64748B"
LIGHT_GRAY = "#94A3B8"
GRID_COLOR = "#E2E8F0"

ISA_ORDER = ["SCALAR", "SSSE3", "AVX2", "AVX2_GFNI", "AVX512", "AVX512_GFNI"]
ISA_LABELS = {
    "SCALAR": "Scalar",
    "SSSE3": "SSSE3",
    "AVX2": "AVX2",
    "AVX2_GFNI": "AVX2\n+GFNI",
    "AVX512": "AVX-512",
    "AVX512_GFNI": "AVX-512\n+GFNI",
    "NEON": "ARM64\nNEON",
}
ISA_DISPLAY = {
    "SCALAR": "Scalar",
    "SSSE3": "SSSE3",
    "AVX2": "AVX2",
    "AVX2_GFNI": "AVX2+GFNI",
    "AVX512": "AVX-512",
    "AVX512_GFNI": "AVX-512+GFNI",
    "NEON": "ARMv8.0-A NEON",
}


def norm_isa(raw: str) -> str:
    s = re.sub(r"[^A-Z0-9]+", "", raw.strip().upper())
    aliases = {
        "SCALAR": "SCALAR",
        "SSSE3": "SSSE3",
        "AVX2": "AVX2",
        "AVX2GFNI": "AVX2_GFNI",
        "AVX512": "AVX512",
        "AVX512GFNI": "AVX512_GFNI",
        "NEON": "NEON",
        "ISALAUTO": "ISAL_AUTO",
        "ISALAVX512GFNI": "ISAL_AVX512_GFNI",
        "ISALAVX512": "ISAL_AVX512",
        "ISALAVX2GFNI": "ISAL_AVX2_GFNI",
        "ISALAVX2": "ISAL_AVX2",
        "SCALARREF": "SCALAR_REF",
    }
    return aliases.get(s, raw.strip().upper())


def fmt_gbs(v: float) -> str:
    """Format GB/s with 3 decimals for sub-1.0 bars so visual ratios match exact medians."""
    return f"{v:.3f}" if v < 1.0 else f"{v:.2f}"


def fmt_gbs_compact(v: float) -> str:
    """Compact GB/s formatter for denser multi-series charts."""
    if v < 1.0:
        return f"{v:.3f}"
    return f"{v:.1f}"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(
    manifest_path: str,
    summary_dir: str,
    rs_dir: str | None,
    lockfile_path: str | None,
    require_rs_manifest: bool,
) -> dict[str, Any]:
    """Fail-closed provenance verification against provenance_manifest.json."""
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Required provenance manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as fp:
        mf = json.load(fp)

    run_id = (mf.get("run_id") or "").strip()
    if not run_id:
        raise ValueError(f"Manifest {manifest_path}: missing non-empty run_id")
    if mf.get("alloc_wrap_enabled") is not True:
        raise ValueError(f"Manifest {manifest_path}: alloc_wrap_enabled is not true")

    execs = mf.get("executions", [])
    if not execs:
        raise ValueError(f"Manifest {manifest_path}: missing executions list")
    lynx_execs_checked = 0
    for ex in execs:
        binary = ex.get("binary", "<unknown>")
        if ex.get("returncode") != 0:
            raise ValueError(f"Manifest {manifest_path}: non-zero returncode in {binary}")
        if ex.get("contaminated") is not False:
            raise ValueError(f"Manifest {manifest_path}: contaminated execution in {binary}")
        if binary in ("lynx_bench_harness", "bench_adapter_lynx"):
            if ex.get("alloc_wrap_enabled") is not True:
                raise ValueError(f"Manifest {manifest_path}: alloc_wrap_enabled != true for {binary}")
            lynx_execs_checked += 1
    if lynx_execs_checked == 0:
        raise ValueError(f"Manifest {manifest_path}: no Lynx execution records found")

    # Verify competitors.lock SHA-256 when provided or present in manifest
    mf_lock_sha = (mf.get("competitors_lock_sha256") or "").strip()
    if not mf_lock_sha:
        raise ValueError(f"Manifest {manifest_path}: missing competitors_lock_sha256")
    if lockfile_path is not None:
        actual_lock = sha256_file(lockfile_path)
        if actual_lock != mf_lock_sha:
            raise ValueError(
                f"competitors.lock SHA-256 mismatch: manifest={mf_lock_sha}, file={actual_lock}"
            )

    run_root = os.path.dirname(os.path.abspath(manifest_path))
    csv_hashes = mf.get("csv_sha256", {})
    if not isinstance(csv_hashes, dict) or not csv_hashes:
        raise ValueError(f"Manifest {manifest_path}: missing csv_sha256 map")

    # Required primary summary CSVs
    for fname in (
        "axis1_io_extents_summary.csv",
        "axis2_rebuild_walltime_summary.csv",
        "axis4_overwrite_summary.csv",
        "axis5_encode_memory_summary.csv",
        "axis7_integrity_summary.csv",
    ):
        rel_key = f"summary/{fname}"
        expected = csv_hashes.get(rel_key)
        fpath = os.path.join(summary_dir, fname)
        if not expected:
            raise ValueError(f"Manifest {manifest_path}: missing csv_sha256 entry for {rel_key}")
        if not os.path.isfile(fpath):
            raise FileNotFoundError(f"Missing summary CSV referenced by manifest: {fpath}")
        actual = sha256_file(fpath)
        if actual != expected:
            raise ValueError(f"Manifest SHA-256 mismatch for {rel_key}: expected {expected}, got {actual}")

    # Verify every additional manifest-listed CSV (raw/*, rs_competitors_summary/*) present on disk
    for rel_key, expected in csv_hashes.items():
        if rel_key.startswith("summary/"):
            continue
        cand = os.path.join(run_root, rel_key)
        if os.path.isfile(cand):
            actual = sha256_file(cand)
            if actual != expected:
                raise ValueError(f"Manifest SHA-256 mismatch for {rel_key}: expected {expected}, got {actual}")

    # Verify diagnostics_report.json whenever present on disk
    diag_expected = (mf.get("diagnostics_report_sha256") or "").strip()
    diag_path = os.path.join(run_root, "diagnostics_report.json")
    if diag_expected and os.path.isfile(diag_path):
        actual_diag = sha256_file(diag_path)
        if actual_diag != diag_expected:
            raise ValueError(
                f"Manifest SHA-256 mismatch for diagnostics_report.json: expected {diag_expected}, got {actual_diag}"
            )

    # Verify rs_competitors_summary/ hashes whenever recorded (or fail if --require-rs-manifest)
    if rs_dir is not None:
        rs_keys_verified = 0
        for fname in (
            "axis1_io_extents_summary.csv",
            "axis2_rebuild_walltime_summary.csv",
            "axis5_encode_memory_summary.csv",
        ):
            rel_key = f"rs_competitors_summary/{fname}"
            expected = csv_hashes.get(rel_key)
            if expected:
                actual = sha256_file(os.path.join(rs_dir, fname))
                if actual != expected:
                    raise ValueError(f"Manifest SHA-256 mismatch for {rel_key}: expected {expected}, got {actual}")
                rs_keys_verified += 1
        if rs_keys_verified < 3 and require_rs_manifest:
            raise ValueError(
                f"Manifest {manifest_path}: --require-rs-manifest set, but rs_competitors_summary/ hashes are absent"
            )

    return mf


def verify_primary_run_id(rows: list[dict[str, str]], expected_run_id: str, label: str) -> None:
    """Confirm every primary summary OK row matches the verified manifest run_id."""
    for r in rows:
        if r.get("status") != "OK" or r.get("isa_actual", "").strip().upper() == "NONE":
            continue
        got = (r.get("run_id") or "").strip()
        if got != expected_run_id:
            raise ValueError(f"run_id mismatch in {label}: expected {expected_run_id!r}, got {got!r}")


def setup_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.titlesize": 11.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelcolor": SLATE,
        "axes.edgecolor": LIGHT_GRAY,
        "axes.linewidth": 0.9,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.96,
        "savefig.dpi": 200,
    })


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)


def load_csv(path: str) -> list[dict[str, str]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with open(path, newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    return rows


def merge_rows(primary: list[dict[str, str]], extra: list[dict[str, str]]) -> list[dict[str, str]]:
    """Merge primary and competitor CSV rows while skipping non-measured placeholders."""
    seen: set[tuple[tuple[str, str], ...]] = set()
    merged: list[dict[str, str]] = []
    for row in primary + extra:
        if row.get("isa_actual", "").strip().upper() == "NONE":
            continue
        key = tuple(sorted(row.items()))
        if key not in seen:
            seen.add(key)
            merged.append(row)
    return merged


def parse_req_int(row: dict[str, str], col: str) -> int:
    raw = (row.get(col) or "").strip()
    if not raw:
        raise ValueError(f"Missing required integer column {col!r} in row {row.get('cell_id')} {row.get('adapter_variant')}")
    return int(raw)


def find_row(
    rows: list[dict[str, str]],
    *,
    axis: str,
    codec_id: str,
    geometry: str,
    s_bytes: int,
    operation: str | None = None,
    cache_regime: str | None = None,
    profile_id: str | None = None,
    adapter_variant: str | None = None,
    isa_actual: str | None = None,
    threads: int = 1,
    metric_name: str | None = None,
    failure_class: str | None = None,
    evidence_kind: str = "MEASURED",
) -> dict[str, str]:
    axis_num = axis.replace("axis", "")
    matches = []
    for r in rows:
        if r.get("status") != "OK":
            continue
        if (r.get("axis") or "").strip() != axis_num:
            continue
        if r.get("codec_id") != codec_id:
            continue
        if r.get("geometry") != geometry:
            continue
        if int(r["s_requested_bytes"]) != s_bytes:
            continue
        if int(r["threads"]) != threads:
            continue
        if evidence_kind and r.get("evidence_kind") != evidence_kind:
            continue
        if operation is not None and r.get("operation") != operation:
            continue
        if cache_regime is not None and r.get("cache_regime") != cache_regime:
            continue
        if profile_id is not None and r.get("profile_id") != profile_id:
            continue
        if adapter_variant is not None and r.get("adapter_variant") != adapter_variant:
            continue
        if isa_actual is not None and norm_isa(r.get("isa_actual", "")) != norm_isa(isa_actual):
            continue
        if metric_name is not None and r.get("metric_name") != metric_name:
            continue
        if failure_class is not None and r.get("failure_class") != failure_class:
            continue
        matches.append(r)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 row for axis={axis} codec={codec_id} geom={geometry} S={s_bytes} "
            f"op={operation} cache={cache_regime} prof={profile_id} variant={adapter_variant} "
            f"isa={isa_actual} metric={metric_name}, found {len(matches)}"
        )
    row = matches[0]

    # Fail-closed per-axis schema gates
    n_obs = parse_req_int(row, "n_obs")
    if n_obs <= 0:
        raise ValueError(f"Invalid n_obs={n_obs} in row {row.get('cell_id')}")

    s_eff = parse_req_int(row, "s_effective_bytes")
    if s_eff < s_bytes or (s_eff % 64) != 0:
        raise ValueError(f"Invalid s_effective_bytes={s_eff} for s_requested_bytes={s_bytes} in row {row.get('cell_id')}")
    if (s_bytes % 4096) == 0 and s_eff != s_bytes:
        raise ValueError(
            f"Unexpected padding inflation s_effective_bytes={s_eff} != s_requested_bytes={s_bytes} in row {row.get('cell_id')}"
        )

    if axis in ("axis2", "axis5"):
        kat_total = parse_req_int(row, "kat_total_count")
        kat_pass = parse_req_int(row, "kat_pass_count")
        if kat_total <= 0 or kat_pass != kat_total or kat_total != n_obs:
            raise ValueError(
                f"KAT gate failed ({kat_pass}/{kat_total}, n_obs={n_obs}) in row {row.get('cell_id')}"
            )

    if axis == "axis5" and codec_id == "lynx":
        alloc_max = parse_req_int(row, "hot_path_alloc_max")
        mmap_max = parse_req_int(row, "hot_path_mmap_sbrk_max")
        if alloc_max != 0 or mmap_max != 0:
            raise ValueError(
                f"Hot-path allocation/VM violation (alloc={alloc_max}, mmap={mmap_max}) in Lynx row {row.get('cell_id')}"
            )

    return row


def pos_float(row: dict[str, str], col: str) -> float:
    raw = (row.get(col) or "").strip()
    if not raw:
        raise ValueError(f"Missing numeric column {col!r} in row {row.get('cell_id')}")
    v = float(raw)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"Invalid non-positive {col}={v} in row {row.get('cell_id')} {row.get('adapter_variant')}")
    return v


def collect_all_metrics(
    a1: list[dict[str, str]],
    a2: list[dict[str, str]],
    a5: list[dict[str, str]],
    primary_isa: str,
) -> dict[str, Any]:
    """Validate and extract every single chart datum upfront before writing any PNG."""
    m: dict[str, Any] = {}

    # Chart 1: Clay101 Shared16 vs Intel ISA-L RS & 512-bit ISA-L Ceph-CLAY / LESS-5Grp (S = 256 KiB, 1T, warm_cache)
    r2_10_lynx = find_row(a2, axis="axis2", codec_id="lynx", profile_id="101", geometry="10+4", s_bytes=262144, operation="repair_single", cache_regime="warm_cache", isa_actual=primary_isa, metric_name="total_cpu_ns")
    r2_10_isal = find_row(a2, axis="axis2", codec_id="isal_rs", geometry="10+4", s_bytes=262144, operation="repair_single", cache_regime="warm_cache", isa_actual="ISAL_AUTO", metric_name="total_cpu_ns")
    r2_10_ceph = find_row(a2, axis="axis2", codec_id="ceph_clay", adapter_variant="ceph_clay_is_repair_msb", geometry="10+4", s_bytes=262144, operation="repair_single", cache_regime="warm_cache", metric_name="total_cpu_ns")

    r2_16_lynx = find_row(a2, axis="axis2", codec_id="lynx", profile_id="101", geometry="16+4", s_bytes=262144, operation="repair_single", cache_regime="warm_cache", isa_actual=primary_isa, metric_name="total_cpu_ns")
    r2_16_isal = find_row(a2, axis="axis2", codec_id="isal_rs", geometry="16+4", s_bytes=262144, operation="repair_single", cache_regime="warm_cache", isa_actual="ISAL_AUTO", metric_name="total_cpu_ns")
    r2_16_less = find_row(a2, axis="axis2", codec_id="less_fast26", geometry="16+4", s_bytes=262144, operation="repair_single", cache_regime="warm_cache", metric_name="total_cpu_ns")

    m["c1_rep_10_lynx"], m["c1_ns_10_lynx"] = pos_float(r2_10_lynx, "cpu_goodput_target_gbs_p50"), pos_float(r2_10_lynx, "p50")
    m["c1_rep_10_isal"], m["c1_ns_10_isal"] = pos_float(r2_10_isal, "cpu_goodput_target_gbs_p50"), pos_float(r2_10_isal, "p50")
    m["c1_rep_10_ceph"], m["c1_ns_10_ceph"] = pos_float(r2_10_ceph, "cpu_goodput_target_gbs_p50"), pos_float(r2_10_ceph, "p50")
    m["c1_rep_16_lynx"], m["c1_ns_16_lynx"] = pos_float(r2_16_lynx, "cpu_goodput_target_gbs_p50"), pos_float(r2_16_lynx, "p50")
    m["c1_rep_16_isal"], m["c1_ns_16_isal"] = pos_float(r2_16_isal, "cpu_goodput_target_gbs_p50"), pos_float(r2_16_isal, "p50")
    m["c1_rep_16_less"], m["c1_ns_16_less"] = pos_float(r2_16_less, "cpu_goodput_target_gbs_p50"), pos_float(r2_16_less, "p50")
    m["c1_isa_10_isal"] = norm_isa(r2_10_isal.get("isa_actual", ""))
    m["c1_isa_16_isal"] = norm_isa(r2_16_isal.get("isa_actual", ""))
    m["c1_isa_10_ceph"] = norm_isa(r2_10_ceph.get("isa_actual", ""))
    m["c1_isa_16_less"] = norm_isa(r2_16_less.get("isa_actual", ""))

    # Axis 1 planned 4 KiB I/O at uniform S = 256 KiB
    r1_10_lynx = find_row(a1, axis="axis1", codec_id="lynx", profile_id="101", geometry="10+4", s_bytes=262144, operation="repair_io", failure_class="single", metric_name="sector_4k_bytes")
    r1_10_ceph = find_row(a1, axis="axis1", codec_id="ceph_clay", adapter_variant="ceph_clay_is_repair_msb", geometry="10+4", s_bytes=262144, operation="repair_io", failure_class="single", metric_name="sector_4k_bytes")
    r1_10_rs = find_row(a1, axis="axis1", codec_id="cheetah_rs_ec", geometry="10+4", s_bytes=262144, operation="repair_io", failure_class="single", metric_name="sector_4k_bytes")
    r1_16_lynx = find_row(a1, axis="axis1", codec_id="lynx", profile_id="101", geometry="16+4", s_bytes=262144, operation="repair_io", failure_class="single", metric_name="sector_4k_bytes")
    r1_16_less = find_row(a1, axis="axis1", codec_id="less_fast26", geometry="16+4", s_bytes=262144, operation="repair_io", failure_class="single", metric_name="sector_4k_bytes")

    rs_10_measured = pos_float(r1_10_rs, "phys_4k_cut_req_ratio_of_means")
    if abs(rs_10_measured - 1.0) > 1e-4:
        raise ValueError(f"Expected 10+4 RS Axis 1 cut == 1.0000, got {rs_10_measured}")

    m["c1_cut_10_lynx"] = pos_float(r1_10_lynx, "phys_4k_cut_req_ratio_of_means")
    m["c1_cut_10_ceph"] = pos_float(r1_10_ceph, "phys_4k_cut_req_ratio_of_means")
    m["c1_cut_10_rs"] = rs_10_measured
    m["c1_cut_16_lynx"] = pos_float(r1_16_lynx, "phys_4k_cut_req_ratio_of_means")
    m["c1_cut_16_less"] = pos_float(r1_16_less, "phys_4k_cut_req_ratio_of_means")
    m["c1_cut_16_rs"] = 1.0  # Analytical alpha=1 full-shard RS baseline (k * S = 16 * 256 KiB)
    m["c1_ext_lynx_max"] = max(
        parse_req_int(r1_10_lynx, "max_helper_extents_max"),
        parse_req_int(r1_16_lynx, "max_helper_extents_max"),
    )

    r5_10_lynx = find_row(a5, axis="axis5", codec_id="lynx", profile_id="101", geometry="10+4", s_bytes=262144, operation="encode", cache_regime="warm_cache", isa_actual=primary_isa, metric_name="encode_ns")
    r5_16_lynx = find_row(a5, axis="axis5", codec_id="lynx", profile_id="101", geometry="16+4", s_bytes=262144, operation="encode", cache_regime="warm_cache", isa_actual=primary_isa, metric_name="encode_ns")
    m["lynx_alloc_max"] = max(
        parse_req_int(r5_10_lynx, "hot_path_alloc_max"),
        parse_req_int(r5_16_lynx, "hot_path_alloc_max"),
    )

    # Chart 2: Wide-Stripe 64+16 (Cyc230 Flat-T16 vs Cheetah RS & Leopard2 AVX2 data-only, S = 256 KiB, cold_dram, 1T)
    r2_64_lynx = find_row(a2, axis="axis2", codec_id="lynx", profile_id="230", geometry="64+16", s_bytes=262144, operation="repair_single", cache_regime="cold_dram", isa_actual=primary_isa, metric_name="total_cpu_ns")
    r2_64_cheetah = find_row(a2, axis="axis2", codec_id="cheetah_rs_ec", geometry="64+16", s_bytes=262144, operation="repair_single", cache_regime="cold_dram", isa_actual="AVX512_GFNI", metric_name="total_cpu_ns")
    r2_64_leo = find_row(a2, axis="axis2", codec_id="leopard2", geometry="64+16", s_bytes=262144, operation="repair_single_data_only", cache_regime="cold_dram", isa_actual="AVX2", metric_name="total_cpu_ns")
    m["c2_rep_lynx"], m["c2_ns_lynx"] = pos_float(r2_64_lynx, "cpu_goodput_target_gbs_p50"), pos_float(r2_64_lynx, "p50")
    m["c2_rep_cheetah"], m["c2_ns_cheetah"] = pos_float(r2_64_cheetah, "cpu_goodput_target_gbs_p50"), pos_float(r2_64_cheetah, "p50")
    m["c2_rep_leo"], m["c2_ns_leo"] = pos_float(r2_64_leo, "cpu_goodput_target_gbs_p50"), pos_float(r2_64_leo, "p50")

    r1_64_lynx = find_row(a1, axis="axis1", codec_id="lynx", profile_id="230", geometry="64+16", s_bytes=262144, operation="repair_io", failure_class="single", metric_name="sector_4k_bytes")
    r1_64_cheetah = find_row(a1, axis="axis1", codec_id="cheetah_rs_ec", geometry="64+16", s_bytes=262144, operation="repair_io", failure_class="single", metric_name="sector_4k_bytes")
    r1_64_leo = find_row(a1, axis="axis1", codec_id="leopard2", geometry="64+16", s_bytes=262144, operation="repair_io", failure_class="single", metric_name="sector_4k_bytes")
    m["c2_cut_lynx"] = pos_float(r1_64_lynx, "phys_4k_cut_req_ratio_of_means")
    m["c2_ext_lynx"] = parse_req_int(r1_64_lynx, "max_helper_extents_max")
    m["c2_shards_lynx"] = pos_float(r1_64_lynx, "mean") / 262144.0
    m["c2_shards_cheetah"] = pos_float(r1_64_cheetah, "mean") / 262144.0
    m["c2_shards_leo"] = pos_float(r1_64_leo, "mean") / 262144.0
    m["c2_cut_cheetah"] = pos_float(r1_64_cheetah, "phys_4k_cut_req_ratio_of_means")
    m["c2_cut_leo"] = pos_float(r1_64_leo, "phys_4k_cut_req_ratio_of_means")

    # Chart 3: Selected Active MR-LRC Geometries (LRC300, LRC311 & LRC312, S = 256 KiB, 1T, primary_isa)
    has_lrc311 = any(r.get("codec_id") == "lynx" and r.get("profile_id") == "311" and r.get("geometry") == "(20,2,3)" for r in a5)
    has_lrc312 = any(r.get("codec_id") == "lynx" and r.get("profile_id") == "312" and r.get("geometry") == "(21,3,3)" for r in a5)
    lrc_specs = [
        ("300", "(12,2,2)", "LRC300\n(12,2,2)\n[3 erasures]", 3),
        ("300", "(16,2,4)", "LRC300\n(16,2,4)\n[5 erasures]", 5),
    ]
    if any(r.get("profile_id") == "311" and r.get("geometry") == "(12,2,2)" for r in a5):
        lrc_specs.insert(1, ("311", "(12,2,2)", "LRC311\n(12,2,2)\n[3 erasures]", 3))
    if has_lrc311:
        lrc_specs.append(("311", "(20,2,3)", "LRC311\n(20,2,3)\n[4 erasures]", 4))
    if has_lrc312:
        lrc_specs.append(("312", "(21,3,3)", "LRC312\n(21,3,3)\n[4 erasures]", 4))
    lrc_specs.append(("300", "(32,4,4)", "LRC300\n(32,4,4)\n[6 erasures]", 6))
    m["c3_labels_enc"] = [f"LRC{p}\n{g}" for (p, g, _, _) in lrc_specs]
    m["c3_labels_rec"] = [lbl for (_, _, lbl, _) in lrc_specs]
    m["c3_enc_warm"] = [pos_float(find_row(a5, axis="axis5", codec_id="lynx", profile_id=p, geometry=g, s_bytes=262144, operation="encode", cache_regime="warm_cache", isa_actual=primary_isa, metric_name="encode_ns"), "encode_goodput_gbs_p50") for (p, g, _, _) in lrc_specs]
    m["c3_enc_cold"] = [pos_float(find_row(a5, axis="axis5", codec_id="lynx", profile_id=p, geometry=g, s_bytes=262144, operation="encode", cache_regime="cold_dram", isa_actual=primary_isa, metric_name="encode_ns"), "encode_goodput_gbs_p50") for (p, g, _, _) in lrc_specs]
    m["c3_rep_warm"] = [pos_float(find_row(a2, axis="axis2", codec_id="lynx", profile_id=p, geometry=g, s_bytes=262144, operation="repair_single", cache_regime="warm_cache", isa_actual=primary_isa, metric_name="total_cpu_ns"), "cpu_goodput_target_gbs_p50") for (p, g, _, _) in lrc_specs]
    m["c3_rep_cold"] = [pos_float(find_row(a2, axis="axis2", codec_id="lynx", profile_id=p, geometry=g, s_bytes=262144, operation="repair_single", cache_regime="cold_dram", isa_actual=primary_isa, metric_name="total_cpu_ns"), "cpu_goodput_target_gbs_p50") for (p, g, _, _) in lrc_specs]
    m["c3_mul_warm"] = [pos_float(find_row(a2, axis="axis2", codec_id="lynx", profile_id=p, geometry=g, s_bytes=262144, operation="decode_multi", cache_regime="warm_cache", isa_actual=primary_isa, metric_name="total_cpu_ns"), "cpu_goodput_target_gbs_p50") for (p, g, _, _) in lrc_specs]
    m["c3_mul_cold"] = [pos_float(find_row(a2, axis="axis2", codec_id="lynx", profile_id=p, geometry=g, s_bytes=262144, operation="decode_multi", cache_regime="cold_dram", isa_actual=primary_isa, metric_name="total_cpu_ns"), "cpu_goodput_target_gbs_p50") for (p, g, _, _) in lrc_specs]

    lrc_a1_rows = [
        find_row(a1, axis="axis1", codec_id="lynx", profile_id=p, geometry=g, s_bytes=262144, operation="repair_io", failure_class="single", metric_name="sector_4k_bytes")
        for (p, g, _, _) in lrc_specs
    ]
    m["c3_ext_max"] = max(parse_req_int(r, "max_helper_extents_max") for r in lrc_a1_rows)
    lrc_cuts = [pos_float(r, "phys_4k_cut_req_ratio_of_means") for r in lrc_a1_rows]
    m["c3_cut_min"] = min(lrc_cuts)
    m["c3_cut_max"] = max(lrc_cuts)

    # Chart 4: Multi-ISA Scaling across 6 x86-64 ISAs (UNIFORM S = 256 KiB across ALL 4 series, 1T)
    m["c4_isas"] = list(ISA_ORDER)
    r4_ce = [find_row(a5, axis="axis5", codec_id="lynx", profile_id="101", geometry="10+4", s_bytes=262144, operation="encode", cache_regime="warm_cache", isa_actual=isa, metric_name="encode_ns") for isa in ISA_ORDER]
    r4_le = [find_row(a5, axis="axis5", codec_id="lynx", profile_id="300", geometry="(12,2,2)", s_bytes=262144, operation="encode", cache_regime="warm_cache", isa_actual=isa, metric_name="encode_ns") for isa in ISA_ORDER]
    r4_cr = [find_row(a2, axis="axis2", codec_id="lynx", profile_id="101", geometry="16+4", s_bytes=262144, operation="repair_single", cache_regime="cold_dram", isa_actual=isa, metric_name="total_cpu_ns") for isa in ISA_ORDER]
    r4_wr = [find_row(a2, axis="axis2", codec_id="lynx", profile_id="230", geometry="64+16", s_bytes=262144, operation="repair_single", cache_regime="cold_dram", isa_actual=isa, metric_name="total_cpu_ns") for isa in ISA_ORDER]

    m["c4_clay_enc_warm"], m["c4_clay_enc_ns"] = [pos_float(r, "encode_goodput_gbs_p50") for r in r4_ce], [pos_float(r, "p50") for r in r4_ce]
    m["c4_lrc_enc_warm"], m["c4_lrc_enc_ns"] = [pos_float(r, "encode_goodput_gbs_p50") for r in r4_le], [pos_float(r, "p50") for r in r4_le]
    m["c4_clay_rep_cold"], m["c4_clay_rep_ns"] = [pos_float(r, "cpu_goodput_target_gbs_p50") for r in r4_cr], [pos_float(r, "p50") for r in r4_cr]
    m["c4_wide_rep_cold"], m["c4_wide_rep_ns"] = [pos_float(r, "cpu_goodput_target_gbs_p50") for r in r4_wr], [pos_float(r, "p50") for r in r4_wr]

    return m


def _competitor_isa_label(isa_actual: str) -> str:
    """Map actual CSV `isa_actual` strictly from the CSV tier (never inferred from `--primary-isa`)."""
    isa_n = norm_isa(isa_actual)
    if isa_n in ("ISAL_AVX512_GFNI", "ISAL_AVX512"):
        return "512-bit ISA-L"
    if isa_n in ("ISAL_AVX2_GFNI", "ISAL_AVX2"):
        return "256-bit ISA-L"
    if isa_n == "ISAL_AUTO":
        return "ISA-L SIMD"
    if isa_n == "SCALAR_REF":
        return "scalar ref"
    return ISA_DISPLAY.get(isa_n, isa_n)


def _competitor_bar_tag(name: str, isa_actual: str) -> str:
    """Per-bar short tag driven strictly by that bar's own CSV `isa_actual` (never collapsed across bars)."""
    isa_n = norm_isa(isa_actual)
    if isa_n == "ISAL_AUTO":
        return f"{name} ISA-L"
    if isa_n == "SCALAR_REF":
        return f"{name} scalar"
    return f"{name} {ISA_DISPLAY.get(isa_n, isa_n)}"


def plot_chart1_clay101(m: dict[str, Any], primary_isa: str, cpu_label: str, out_path: str) -> None:
    """Chart 1: Clay101 Shared16 vs Intel ISA-L RS & Ceph-CLAY / LESS-5Grp (S = 256 KiB, 1T)."""
    isa_disp = ISA_DISPLAY.get(primary_isa, primary_isa)
    isa_isal_10 = norm_isa(m.get("c1_isa_10_isal", "ISAL_AUTO"))
    isa_isal_16 = norm_isa(m.get("c1_isa_16_isal", "ISAL_AUTO"))
    isa_ceph = norm_isa(m.get("c1_isa_10_ceph", ""))
    isa_less = norm_isa(m.get("c1_isa_16_less", ""))

    lbl_isal_10 = _competitor_isa_label(isa_isal_10)
    lbl_isal_16 = _competitor_isa_label(isa_isal_16)
    lbl_ceph = _competitor_isa_label(isa_ceph)
    lbl_less = _competitor_isa_label(isa_less)

    isal_legend = (
        f"Intel ISA-L RS ({lbl_isal_10})"
        if lbl_isal_10 == lbl_isal_16
        else f"Intel ISA-L RS ({lbl_isal_10} / {lbl_isal_16})"
    )
    ref_legend = (
        f"Ceph-CLAY / 5-Grp LESS ({lbl_ceph})"
        if lbl_ceph == lbl_less
        else f"Ceph-CLAY ({lbl_ceph}) / 5-Grp LESS ({lbl_less})"
    )
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.4, 5.5), constrained_layout=True)

    # Left panel: Single-Disk Repair Throughput (GB/s, warm_cache, S = 256 KiB)
    style_axis(ax_l)
    x = np.array([0.0, 1.38])
    w = 0.29
    v_lynx = [m["c1_rep_10_lynx"], m["c1_rep_16_lynx"]]
    v_isal = [m["c1_rep_10_isal"], m["c1_rep_16_isal"]]
    v_ref = [m["c1_rep_10_ceph"], m["c1_rep_16_less"]]
    ns_lynx = [m["c1_ns_10_lynx"], m["c1_ns_16_lynx"]]
    ns_isal = [m["c1_ns_10_isal"], m["c1_ns_16_isal"]]

    b1 = ax_l.bar(x - w - 0.02, v_lynx, width=w, color=NAVY, label=f"Lynx Clay101 ({isa_disp})")
    b2 = ax_l.bar(x, v_isal, width=w, color=AMBER, edgecolor="#9A5400", linewidth=0.65, label=isal_legend)
    b3 = ax_l.bar(x + w + 0.02, v_ref, width=w, color=CRIMSON, label=ref_legend)

    ymax_l = max(v_lynx + v_isal + v_ref) * 1.34
    ax_l.set_ylim(0.0, ymax_l)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(["10+4 Stripe\n(S = 256 KiB)", "16+4 Stripe\n(S = 256 KiB)"], fontsize=9.8)
    ax_l.set_ylabel("Single-Disk Repair Throughput (GB/s)")
    ax_l.set_title("Single-Disk Repair CPU Speed (Warm Cache, 1T)", pad=10, color=SLATE)
    ax_l.legend(loc="upper right", fontsize=8.3)

    for i, bar in enumerate(b1):
        h = bar.get_height()
        sp_isal = ns_isal[i] / ns_lynx[i]
        ax_l.annotate(
            f"{fmt_gbs(h)}\n({sp_isal:.2f}× vs ISA-L)",
            (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=NAVY,
        )
    for bar in b2:
        h = bar.get_height()
        ax_l.annotate(
            fmt_gbs(h),
            (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#9A5400",
        )
    ref_tags = [_competitor_bar_tag("Ceph", isa_ceph), _competitor_bar_tag("LESS", isa_less)]
    for i, bar in enumerate(b3):
        h = bar.get_height()
        ax_l.annotate(
            f"{fmt_gbs(h)}\n({ref_tags[i]})",
            (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(3, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CRIMSON,
        )

    # Right panel: Planned Physical 4 KiB Repair I/O Cut (Higher = Less Disk/Network Read)
    style_axis(ax_r)
    c_lynx = [m["c1_cut_10_lynx"], m["c1_cut_16_lynx"]]
    c_ref = [m["c1_cut_10_ceph"], m["c1_cut_16_less"]]
    c_rs = [m["c1_cut_10_rs"], m["c1_cut_16_rs"]]

    rb1 = ax_r.bar(x - w - 0.02, c_lynx, width=w, color=NAVY, label=f"Lynx Clay101 (≤ {m['c1_ext_lynx_max']} extents/helper)")
    rb2_label = (
        f"Ceph-CLAY (10+4) / 5-Grp LESS (16+4) ({lbl_ceph})"
        if lbl_ceph == lbl_less
        else f"Ceph-CLAY ({lbl_ceph}) / LESS ({lbl_less})"
    )
    rb2 = ax_r.bar(x, c_ref, width=w, color=TEAL, label=rb2_label)
    rb3 = ax_r.bar(x + w + 0.02, c_rs, width=w, color=LIGHT_GRAY, edgecolor="#475569", linewidth=0.65, label="Standard SIMD RS (α = 1, 1.00× analytical)")

    ymax_r = max(c_lynx + c_ref + c_rs) * 1.30
    ax_r.set_ylim(0.0, ymax_r)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(["10+4 Stripe\n(S = 256 KiB)", "16+4 Stripe\n(S = 256 KiB)"], fontsize=9.8)
    ax_r.set_ylabel("Planned 4 KiB Repair I/O Cut (× Less Read vs. RS)")
    ax_r.set_title("Planned 4 KiB Repair I/O Reduction (All-Target Mean)", pad=10, color=SLATE)
    ax_r.legend(loc="upper left", fontsize=8.3)

    for bar in rb1:
        h = bar.get_height()
        ax_r.annotate(f"{h:.2f}×", (bar.get_x() + bar.get_width() / 2.0, h),
                      xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                      fontsize=8.6, fontweight="bold", color=NAVY)
    for bar in rb2:
        h = bar.get_height()
        ax_r.annotate(f"{h:.2f}×", (bar.get_x() + bar.get_width() / 2.0, h),
                      xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                      fontsize=8.4, fontweight="bold", color="#0F766E")
    for i, bar in enumerate(rb3):
        h = bar.get_height()
        tag = "1.00×" if i == 0 else "1.00×*"
        ax_r.annotate(tag, (bar.get_x() + bar.get_width() / 2.0, h),
                      xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                      fontsize=8.3, fontweight="bold", color=SLATE)

    sp_ceph = m["c1_ns_10_ceph"] / m["c1_ns_10_lynx"]
    sp_less = m["c1_ns_16_less"] / m["c1_ns_16_lynx"]
    sp_ref_lo, sp_ref_hi = min(sp_ceph, sp_less), max(sp_ceph, sp_less)
    sp_isal_lo = min(m["c1_ns_10_isal"] / m["c1_ns_10_lynx"], m["c1_ns_16_isal"] / m["c1_ns_16_lynx"])
    sp_isal_hi = max(m["c1_ns_10_isal"] / m["c1_ns_10_lynx"], m["c1_ns_16_isal"] / m["c1_ns_16_lynx"])

    ref_desc = (
        f"{lbl_ceph} Ceph-CLAY/LESS"
        if lbl_ceph == lbl_less
        else f"Ceph-CLAY ({lbl_ceph}) / LESS ({lbl_less})"
    )
    both_scalar = (isa_ceph == "SCALAR_REF" and isa_less == "SCALAR_REF")
    ref_ratio = f"{sp_ref_lo:.0f}×–{sp_ref_hi:.0f}×" if both_scalar else f"{sp_ref_lo:.2f}×–{sp_ref_hi:.2f}×"
    if sp_ref_lo >= 1.0 and sp_isal_lo >= 1.0:
        title = (
            f"Clay101 Shared16: {sp_isal_lo:.2f}×–{sp_isal_hi:.2f}× vs ISA-L RS "
            f"& {ref_ratio} vs {ref_desc}"
        )
    else:
        title = (
            f"Clay101 Shared16 ({isa_disp}) vs ISA-L RS ({sp_isal_lo:.2f}×–{sp_isal_hi:.2f}×) "
            f"& {ref_desc} ({ref_ratio})"
        )
    fig.suptitle(title, fontsize=12.1, fontweight="bold", color="#0F172A")
    fig.text(
        0.5, -0.028,
        f"Higher is better · {cpu_label} ({isa_disp}, 1T, 256 KiB, warm) · Ratios from exact p50 ns · "
        f"*analytical α=1 RS · Lynx hot allocs = {m['lynx_alloc_max']}",
        ha="center", fontsize=8.4, color=MUTED,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot_chart2_wide64(m: dict[str, Any], primary_isa: str, cpu_label: str, out_path: str) -> None:
    """Chart 2: Wide-Stripe 64+16 (Cyc230 Flat-T16) vs Cheetah RS & Leopard2 (Cold DRAM, S = 256 KiB, 1T)."""
    isa_disp = ISA_DISPLAY.get(primary_isa, primary_isa)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.0, 5.4), constrained_layout=True)

    labels = [
        f"Lynx Cyc230\nFlat-T16 ({isa_disp})",
        "Cheetah RS\n(AVX-512+GFNI)",
        "Leopard2 RS\n(AVX2, data-only)",
    ]
    x = np.arange(len(labels))
    w = 0.50

    # Left: Cold DRAM Single-Disk Repair Throughput (GB/s, Higher is better)
    style_axis(ax_l)
    speeds = [m["c2_rep_lynx"], m["c2_rep_cheetah"], m["c2_rep_leo"]]
    bars_l = ax_l.bar(
        x, speeds, width=w,
        color=[NAVY, AMBER, CRIMSON],
        edgecolor=[NAVY, "#9A5400", CRIMSON],
        linewidth=0.65, zorder=3,
    )
    ax_l.set_ylim(0.0, max(speeds) * 1.28)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(labels, fontsize=9.4)
    ax_l.set_ylabel("Single-Disk Repair Throughput (GB/s)")
    ax_l.set_title("64+16 Repair CPU Speed (Cold DRAM, Higher = Better)", pad=10, color=SLATE)

    sp_ch = m["c2_ns_cheetah"] / m["c2_ns_lynx"]
    sp_leo = m["c2_ns_leo"] / m["c2_ns_lynx"]
    ann_l = [
        f"{fmt_gbs(speeds[0])} GB/s\n({sp_ch:.2f}× vs Cheetah)",
        f"{fmt_gbs(speeds[1])} GB/s",
        f"{fmt_gbs(speeds[2])} GB/s",
    ]
    for bar, txt, col in zip(bars_l, ann_l, [NAVY, "#9A5400", CRIMSON]):
        ax_l.annotate(
            txt, (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0, 5), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=col,
        )

    # Right: Planned Physical 4 KiB Full-Shard Equivalents Read (Lower is better!)
    style_axis(ax_r)
    reads = [m["c2_shards_lynx"], m["c2_shards_cheetah"], m["c2_shards_leo"]]
    bars_r = ax_r.bar(
        x, reads, width=w,
        color=[TEAL, LIGHT_GRAY, LIGHT_GRAY],
        edgecolor=["#0F766E", "#475569", "#475569"],
        linewidth=0.65, zorder=3,
    )
    ax_r.set_ylim(0.0, max(reads) * 1.25)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(labels, fontsize=9.4)
    ax_r.set_ylabel("Full-Shard Equivalents Read per Rebuilt Disk (Lower = Better)")
    ax_r.set_title(f"64+16 Planned 4 KiB Read Volume ({m['c2_ext_lynx']} Extent/Helper, Lower = Better)", pad=10, color=SLATE)

    ann_r = [
        f"{reads[0]:.2f} shards\n({m['c2_cut_lynx']:.2f}× less I/O)",
        f"{reads[1]:.0f} shards\n({m['c2_cut_cheetah']:.2f}× baseline)",
        f"{reads[2]:.0f} shards\n({m['c2_cut_leo']:.2f}× baseline)",
    ]
    for bar, txt, col in zip(bars_r, ann_r, ["#0F766E", SLATE, SLATE]):
        ax_r.annotate(
            txt, (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0, 5), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=col,
        )

    sp_lo, sp_hi = min(sp_ch, sp_leo), max(sp_ch, sp_leo)
    if sp_lo >= 1.0:
        title = (
            f"Wide-Stripe 64+16 (Flat-T16): {sp_lo:.2f}×–{sp_hi:.2f}× Faster Single-Disk Repair "
            f"& {m['c2_cut_lynx']:.2f}× Less Planned 4 KiB I/O"
        )
    else:
        title = (
            f"Wide-Stripe 64+16 Flat-T16 ({isa_disp}): {sp_lo:.2f}×–{sp_hi:.2f}× Repair Ratio "
            f"& {m['c2_cut_lynx']:.2f}× Less Planned 4 KiB I/O"
        )
    fig.suptitle(title, fontsize=12.1, fontweight="bold", color="#0F172A")
    fig.text(
        0.5, -0.028,
        f"Left: Higher is better · Right: Lower is better · {cpu_label} (1T, 256 KiB, cold DRAM) · "
        f"Leopard2: data-only · Ratios from exact p50 ns",
        ha="center", fontsize=8.4, color=MUTED,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot_chart3_lrc(m: dict[str, Any], primary_isa: str, cpu_label: str, out_path: str) -> None:
    """Chart 3: Selected Active MR-LRC Geometries (LRC300, LRC311 & LRC312) Encode, Local Repair & Multi-Erasure (S = 256 KiB, 1T)."""
    isa_disp = ISA_DISPLAY.get(primary_isa, primary_isa)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.0, 5.6), constrained_layout=True)

    x = np.arange(len(m["c3_labels_enc"]))
    w = 0.34

    # Left: Encode Throughput (Warm Cache vs Cold DRAM)
    style_axis(ax_l)
    b_ew = ax_l.bar(x - w / 2.0 - 0.015, m["c3_enc_warm"], width=w, color=NAVY, label="Warm Cache Encode")
    b_ec = ax_l.bar(x + w / 2.0 + 0.015, m["c3_enc_cold"], width=w, color=SKY, edgecolor="#0369A1", linewidth=0.65, label="Cold DRAM Encode")
    ax_l.set_ylim(0.0, max(m["c3_enc_warm"] + m["c3_enc_cold"]) * 1.22)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(m["c3_labels_enc"], fontsize=9.4)
    ax_l.set_ylabel("Encode Throughput (GB/s)")
    ax_l.set_title("Selected LRC Encode Throughput (1T, S = 256 KiB)", pad=10, color=SLATE)
    ax_l.legend(loc="upper right", fontsize=8.8)

    for bars, col in ((b_ew, NAVY), (b_ec, "#0369A1")):
        for bar in bars:
            h = bar.get_height()
            ax_l.annotate(
                fmt_gbs_compact(h), (bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col,
            )

    # Right: Single-Disk Local Repair (Warm & Cold DRAM) + Multi-Erasure Decode (Warm & Cold DRAM)
    style_axis(ax_r)
    wr = 0.19
    offs = [-1.5 * wr - 0.018, -0.5 * wr - 0.006, 0.5 * wr + 0.006, 1.5 * wr + 0.018]
    b_rw = ax_r.bar(x + offs[0], m["c3_rep_warm"], width=wr, color=TEAL, label="Local Repair (Warm)")
    b_rc = ax_r.bar(x + offs[1], m["c3_rep_cold"], width=wr, color="#5EEAD4", edgecolor="#0F766E", linewidth=0.65, label="Local Repair (Cold DRAM)")
    b_mw = ax_r.bar(x + offs[2], m["c3_mul_warm"], width=wr, color=NAVY, label="Multi-Erasure (Warm)")
    b_mc = ax_r.bar(x + offs[3], m["c3_mul_cold"], width=wr, color=AMBER, edgecolor="#9A5400", linewidth=0.65, label="Multi-Erasure (Cold DRAM)")

    all_r = m["c3_rep_warm"] + m["c3_rep_cold"] + m["c3_mul_warm"] + m["c3_mul_cold"]
    ax_r.set_ylim(0.0, max(all_r) * 1.28)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(m["c3_labels_rec"], fontsize=8.9)
    ax_r.set_ylabel("Recovery Throughput (GB/s)")
    ax_r.set_title("Local Repair & Multi-Erasure Recovery (Warm & Cold, 1T)", pad=10, color=SLATE)
    ax_r.legend(loc="upper right", ncol=2, fontsize=8.0)

    for bars, col, dx in (
        (b_rw, "#0F766E", -1.5),
        (b_rc, "#0F766E", 0.0),
        (b_mw, NAVY, 0.0),
        (b_mc, "#9A5400", 1.5),
    ):
        for bar in bars:
            h = bar.get_height()
            ax_r.annotate(
                fmt_gbs_compact(h), (bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(dx, 3.5), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col,
            )

    peak_enc = max(m["c3_enc_warm"])
    peak_rep = max(m["c3_rep_warm"])
    fig.suptitle(
        f"Selected LRC Geometries ({isa_disp}): Up to {peak_enc:.1f} GB/s Warm Encode & {peak_rep:.1f} GB/s Local Repair",
        fontsize=12.2, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.5, -0.028,
        f"Higher is better · {cpu_label} ({isa_disp}, 1T, 256 KiB) · {m['c3_ext_max']}-ext local reads "
        f"({m['c3_cut_min']:.2f}×–{m['c3_cut_max']:.2f}× mean cut) · Multi-erasure = erased×S/p50",
        ha="center", fontsize=8.4, color=MUTED,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot_chart4_isa_scaling(m: dict[str, Any], cpu_label: str, out_path: str) -> None:
    """Chart 4: Multi-ISA Scaling across 6 x86-64 ISAs (UNIFORM S = 256 KiB, 1T)."""
    isas = m["c4_isas"]
    x = np.arange(len(isas))
    w = 0.35

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.6, 5.5), constrained_layout=True)

    # Left: Warm Encode Scaling (Clay101 10+4 & LRC300 (12,2,2), S = 256 KiB)
    style_axis(ax_l)
    clay_e, clay_e_ns = m["c4_clay_enc_warm"], m["c4_clay_enc_ns"]
    lrc_e, lrc_e_ns = m["c4_lrc_enc_warm"], m["c4_lrc_enc_ns"]
    b_lrc = ax_l.bar(x - w / 2.0 - 0.015, lrc_e, width=w, color=NAVY, label="LRC300 (12,2,2) Warm Encode")
    b_clay = ax_l.bar(x + w / 2.0 + 0.015, clay_e, width=w, color=TEAL, label="Clay101 (10+4) Warm Encode")
    ax_l.set_ylim(0.0, max(lrc_e + clay_e) * 1.27)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([ISA_LABELS[i] for i in isas], fontsize=9.2)
    ax_l.set_ylabel("Single-Core Throughput (GB/s)")
    ax_l.set_title("Warm Encode ISA Scaling (S = 256 KiB, 1T)", pad=10, color=SLATE)
    ax_l.legend(loc="upper left", fontsize=8.7)

    for i, bar in enumerate(b_lrc):
        h = bar.get_height()
        sp = lrc_e_ns[0] / lrc_e_ns[i]
        ax_l.annotate(
            f"{h:.1f}\n({sp:.1f}×)" if i > 0 else f"{h:.1f}\n(1.0×)",
            (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3.5), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=NAVY,
        )
    for i, bar in enumerate(b_clay):
        h = bar.get_height()
        sp = clay_e_ns[0] / clay_e_ns[i]
        ax_l.annotate(
            f"{h:.1f}\n({sp:.1f}×)" if i > 0 else f"{h:.1f}\n(1.0×)",
            (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3.5), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#0F766E",
        )

    # Right: Cold DRAM Single-Disk Repair Scaling (UNIFORM S = 256 KiB: Clay101 16+4 & Flat-T16 64+16)
    style_axis(ax_r)
    clay_r, clay_r_ns = m["c4_clay_rep_cold"], m["c4_clay_rep_ns"]
    wide_r, wide_r_ns = m["c4_wide_rep_cold"], m["c4_wide_rep_ns"]
    b_cr = ax_r.bar(x - w / 2.0 - 0.015, clay_r, width=w, color=NAVY, label="Clay101 (16+4, 256 KiB) Repair")
    b_wr = ax_r.bar(x + w / 2.0 + 0.015, wide_r, width=w, color=AMBER, edgecolor="#9A5400", linewidth=0.65, label="Flat-T16 (64+16, 256 KiB) Repair")
    ax_r.set_ylim(0.0, max(clay_r + wide_r) * 1.28)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels([ISA_LABELS[i] for i in isas], fontsize=9.2)
    ax_r.set_ylabel("Single-Core Repair Throughput (GB/s)")
    ax_r.set_title("Cold DRAM Repair ISA Scaling (S = 256 KiB, 1T)", pad=10, color=SLATE)
    ax_r.legend(loc="upper left", fontsize=8.7)

    for i, bar in enumerate(b_cr):
        h = bar.get_height()
        sp = clay_r_ns[0] / clay_r_ns[i]
        dx = -5.0 if i == 0 else 0.0
        ax_r.annotate(
            f"{fmt_gbs(h)}\n({sp:.1f}×)" if i > 0 else f"{fmt_gbs(h)}\n(1.0×)",
            (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(dx, 3.5), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY,
        )
    for i, bar in enumerate(b_wr):
        h = bar.get_height()
        sp = wide_r_ns[0] / wide_r_ns[i]
        dx = 5.0 if i == 0 else 0.0
        ax_r.annotate(
            f"{fmt_gbs(h)}\n({sp:.1f}×)" if i > 0 else f"{fmt_gbs(h)}\n(1.0×)",
            (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(dx, 3.5), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9A5400",
        )

    sp_enc_max = max(clay_e_ns[0] / clay_e_ns[-1], lrc_e_ns[0] / lrc_e_ns[-1])
    sp_rep_max = max(clay_r_ns[0] / clay_r_ns[-1], wide_r_ns[0] / wide_r_ns[-1])
    fig.suptitle(
        f"x86-64 Runtime ISA Scaling (S = 256 KiB): Up to {sp_enc_max:.1f}× Encode & {sp_rep_max:.1f}× Cold Repair Over Scalar",
        fontsize=12.2, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.5, -0.028,
        f"Higher is better · {cpu_label} (1T, uniform S = 256 KiB, 6 x86-64 ISAs) · Ratios from exact p50 ns",
        ha="center", fontsize=8.4, color=MUTED,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def load_r6_csv(path: str, required_cols: tuple[str, ...]) -> list[dict[str, str]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"r=6 benchmark CSV not found: {path}")
    with open(path, newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header: {path}")
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"{os.path.basename(path)}: missing required columns {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No data rows found in {path}")
    return rows


def _best_r6_metric(
    rows: list[dict[str, str]],
    contenders: tuple[str, ...],
    op: str,
    shard_bytes: int,
    col: str,
    cache_mode: str = "cold",
    threads: str | None = None,
    geometry: str | None = None,
) -> float:
    vals: list[float] = []
    for r in rows:
        if r["cache_mode"] != cache_mode or r["op"] != op or int(r["shard_bytes"]) != shard_bytes:
            continue
        if threads is not None and r.get("threads") != threads:
            continue
        if geometry is not None and r.get("geometry") != geometry:
            continue
        if r["contender"] in contenders:
            v = float(r[col])
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"Invalid non-positive {col}={v} for {r}")
            vals.append(v)
    if not vals:
        raise ValueError(f"Missing r=6 row for {contenders} op={op} S={shard_bytes} T={threads} geom={geometry}")
    return max(vals)


def _r6_sectors(
    rows: list[dict[str, str]],
    contender: str,
    op: str,
    shard_bytes: int,
    cache_mode: str = "cold",
) -> int:
    for r in rows:
        if (
            r["cache_mode"] == cache_mode
            and r["op"] == op
            and int(r["shard_bytes"]) == shard_bytes
            and r["contender"] == contender
        ):
            return int(r["nvme_4k_sectors_read"])
    raise ValueError(f"Missing 4K sector row for {contender} op={op} S={shard_bytes}")


def plot_chart5_r6_shootout(
    rows_1t: list[dict[str, str]],
    rows_8t: list[dict[str, str]],
    cpu_label: str,
    out_path: str,
) -> None:
    """Chart 5: 10+6 r=6 Cold-DRAM Shootout (1T CPU, 4 KiB Sectors, 8T CPU at S = 1 MiB)."""
    sb = 1048576
    ops_cpu = ["encode", "repair_1loss_data", "repair_2loss"]
    op_labels = ["Encode", "1-Loss\n(Data)", "2-Loss\nRepair"]

    c_flat = ("lynx_flat64_r6_10_6",)
    c_sh16 = ("lynx_shared16_r6_10_6",)
    c_isal1 = ("isal_rs_best_chunked_(10+6)", "isal_rs_unchunked_(10+6)")
    c_ch1 = ("cheetah_auto_rs_(10+6)", "cheetah_direct_rs_(10+6)")
    c_isal8 = ("isal_rs_8t_best_(10+6)",)

    flat_1t = [_best_r6_metric(rows_1t, c_flat, op, sb, "cpu_goodput_gbs") for op in ops_cpu]
    sh16_1t = [_best_r6_metric(rows_1t, c_sh16, op, sb, "cpu_goodput_gbs") for op in ops_cpu]
    isal_1t = [_best_r6_metric(rows_1t, c_isal1, op, sb, "cpu_goodput_gbs") for op in ops_cpu]
    ch_1t = [_best_r6_metric(rows_1t, c_ch1, op, sb, "cpu_goodput_gbs") for op in ops_cpu]

    sec_ops = ["repair_1loss_data", "repair_1loss_par", "repair_2loss"]
    sec_labels = ["1-Loss\n(Data)", "1-Loss\n(Parity)", "2-Loss\nRepair"]
    sec_flat = [_r6_sectors(rows_1t, "lynx_flat64_r6_10_6", op, sb) for op in sec_ops]
    sec_sh16 = [_r6_sectors(rows_1t, "lynx_shared16_r6_10_6", op, sb) for op in sec_ops]
    # ISA-L has no parity-only sample in the 1 MiB data set.
    sec_rs = {i: _r6_sectors(rows_1t, "isal_rs_best_chunked_(10+6)", sec_ops[i], sb)
              for i in (0, 2)}

    flat_8t = [_best_r6_metric(rows_8t, c_flat, op, sb, "cpu_goodput_gbs", threads="8") for op in ops_cpu]
    sh16_8t = [_best_r6_metric(rows_8t, c_sh16, op, sb, "cpu_goodput_gbs", threads="8") for op in ops_cpu]
    ch_8t = [_best_r6_metric(rows_8t, c_ch1, op, sb, "cpu_goodput_gbs", threads="8") for op in ops_cpu]
    isal_8t = [_best_r6_metric(rows_8t, c_isal8, op, sb, "cpu_goodput_gbs", threads="8") for op in ops_cpu]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.4), constrained_layout=True)

    # Panel 1: 1T Cold DRAM CPU Goodput
    style_axis(ax1)
    x = np.arange(len(ops_cpu))
    w = 0.19
    b_f = ax1.bar(x - 1.5 * w, flat_1t, width=w, color=NAVY, label="Lynx FLAT64_R6 (106)", zorder=3)
    b_s = ax1.bar(x - 0.5 * w, sh16_1t, width=w, color=TEAL, label="Lynx SHARED16_R6 (105)", zorder=3)
    b_i = ax1.bar(x + 0.5 * w, isal_1t, width=w, color=AMBER, label="Intel ISA-L (best)", zorder=3)
    b_c = ax1.bar(x + 1.5 * w, ch_1t, width=w, color=CRIMSON, label="Cheetah RS (best)", zorder=3)
    ax1.set_ylim(0, max(flat_1t + sh16_1t + isal_1t + ch_1t) * 1.26)
    ax1.set_xticks(x)
    ax1.set_xticklabels(op_labels, fontsize=9.2)
    ax1.set_ylabel("Cold DRAM Goodput (GB/s)")
    ax1.set_title("1T Cold DRAM CPU (10+6, S = 1 MiB)", pad=10, color=SLATE)
    ax1.legend(loc="upper right", fontsize=8.0)
    for bars, col in ((b_f, NAVY), (b_s, "#0F766E"), (b_i, "#B45309"), (b_c, CRIMSON)):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}", (bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col,
            )

    # Panel 2: Physical 4 KiB Sectors Read (Lower Is Better)
    style_axis(ax2)
    x2 = np.arange(len(sec_ops))
    w2 = 0.25
    # Center the two measured parity bars over their tick.
    shift = np.array([0 if i in sec_rs else (w2 + 0.015) / 2 for i in x2])
    s_f = ax2.bar(x2 + shift - w2 - 0.015, sec_flat, width=w2, color=NAVY, label="Lynx FLAT64_R6 (106)", zorder=3)
    s_s = ax2.bar(x2 + shift, sec_sh16, width=w2, color=TEAL, label="Lynx SHARED16_R6 (105)", zorder=3)
    s_r = ax2.bar(x2[list(sec_rs)] + w2 + 0.015, list(sec_rs.values()), width=w2,
                   color=LIGHT_GRAY, label="ISA-L RS (data and pair)", zorder=3)
    ax2.set_ylim(0, max(sec_rs.values()) * 1.30)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sec_labels, fontsize=9.2)
    ax2.set_ylabel("4 KiB Sectors Read per Repair")
    ax2.set_title("4 KiB Physical Sectors Read (Lower Is Better)", pad=10, color=SLATE)
    ax2.legend(loc="upper right", fontsize=8.0)
    for i, bar in enumerate(s_f):
        h = bar.get_height()
        pct = (1.0 - h / sec_rs[i]) * 100.0 if i in sec_rs else 0.0
        lbl = f"{int(h)}\n(-{pct:.0f}%)" if pct >= 5.0 else f"{int(h)}"
        ax2.annotate(
            lbl, (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=NAVY,
        )
    for i, bar in enumerate(s_s):
        h = bar.get_height()
        pct = (1.0 - h / sec_rs[i]) * 100.0 if i in sec_rs else 0.0
        lbl = f"{int(h)}\n(-{pct:.0f}%)" if pct >= 5.0 else f"{int(h)}"
        ax2.annotate(
            lbl, (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F766E",
        )
    for bar in s_r:
        h = bar.get_height()
        ax2.annotate(
            f"{int(h)}", (bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=SLATE,
        )

    # Panel 3: 8T Cold DRAM CPU Goodput
    style_axis(ax3)
    x3 = np.arange(len(ops_cpu))
    w3 = 0.19
    t_f = ax3.bar(x3 - 1.5 * w3, flat_8t, width=w3, color=NAVY, label="Lynx FLAT64_R6 (8T)", zorder=3)
    t_s = ax3.bar(x3 - 0.5 * w3, sh16_8t, width=w3, color=TEAL, label="Lynx SHARED16_R6 (8T)", zorder=3)
    t_i = ax3.bar(x3 + 0.5 * w3, isal_8t, width=w3, color=AMBER, label="Intel ISA-L (8T)", zorder=3)
    t_c = ax3.bar(x3 + 1.5 * w3, ch_8t, width=w3, color=CRIMSON, label="Cheetah RS (best)", zorder=3)
    ax3.set_ylim(0, max(flat_8t + sh16_8t + isal_8t + ch_8t) * 1.36)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(op_labels, fontsize=9.2)
    ax3.set_ylabel("8T Cold DRAM Goodput (GB/s)")
    ax3.set_title("8T Run (10+6, S = 1 MiB)", pad=10, color=SLATE)
    ax3.legend(loc="upper right", fontsize=8.0)
    for bars, col in ((t_f, NAVY), (t_s, "#0F766E"), (t_i, "#B45309"), (t_c, CRIMSON)):
        for bar in bars:
            h = bar.get_height()
            ax3.annotate(
                f"{h:.1f}", (bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col,
            )

    sh16_par_1t = _best_r6_metric(rows_1t, c_sh16, "repair_1loss_par", sb, "cpu_goodput_gbs")
    sh16_par_8t = _best_r6_metric(rows_8t, c_sh16, "repair_1loss_par", sb, "cpu_goodput_gbs", threads="8")
    sp1_f = flat_1t[1] / isal_1t[1]
    sp8_f = flat_8t[1] / isal_8t[1]
    fig.suptitle(
        f"Lynx Flat64 (10+6, S = 1 MiB cold DRAM): {sp1_f:.2f}× 1T & {sp8_f:.2f}× 8T ISA-L Throughput for One Missing Data Shard",
        fontsize=12.4, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.5, -0.04,
        f"Left & Right: Higher is better (cold DRAM ring, stripe GB/s) · Center: Lower is better (4 KiB sectors, ISA-L parity unmeasured)\n"
        f"{cpu_label} (AVX-512+GFNI vs 512-bit Intel ISA-L & Cheetah RS; 1T SHARED16_R6 parity 1-loss = {sh16_par_1t:.1f} GB/s, 8T = {sh16_par_8t:.1f} GB/s)",
        ha="center", fontsize=8.6, color=MUTED,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot_chart6_r6_network_and_multigeom(
    rows_1t: list[dict[str, str]],
    rows_mg: list[dict[str, str]],
    cpu_label: str,
    out_path: str,
) -> None:
    """Chart 6: 10+6 Serial CPU and Network Rebuild (1T Cold) & Multi-Geometry 8T Scaling (10+6..24+6)."""
    sb = 1048576
    c_flat = ("lynx_flat64_r6_10_6",)
    c_sh16 = ("lynx_shared16_r6_10_6",)
    c_isal1 = ("isal_rs_best_chunked_(10+6)", "isal_rs_unchunked_(10+6)")
    c_ch1 = ("cheetah_auto_rs_(10+6)", "cheetah_direct_rs_(10+6)")

    # Left: 1T Cold 25 GbE & 100 GbE effective rebuild MB/s for 1-loss data and 2-loss
    net_keys = [
        ("repair_1loss_data", "repair_25g_eff_mbs", "1-Loss\n(25 GbE)"),
        ("repair_2loss", "repair_25g_eff_mbs", "2-Loss\n(25 GbE)"),
        ("repair_1loss_data", "repair_100g_eff_mbs", "1-Loss\n(100 GbE)"),
        ("repair_2loss", "repair_100g_eff_mbs", "2-Loss\n(100 GbE)"),
    ]
    n_flat = [_best_r6_metric(rows_1t, c_flat, op, sb, col) for op, col, _ in net_keys]
    n_sh16 = [_best_r6_metric(rows_1t, c_sh16, op, sb, col) for op, col, _ in net_keys]
    n_isal = [_best_r6_metric(rows_1t, c_isal1, op, sb, col) for op, col, _ in net_keys]
    n_ch = [_best_r6_metric(rows_1t, c_ch1, op, sb, col) for op, col, _ in net_keys]

    # Right: Multi-geometry 8T Cold 1-loss Data & 2-loss (10+6, 16+6, 18+6, 24+6)
    geoms = ["10+6", "16+6", "18+6", "24+6"]
    f_1l = [_best_r6_metric(rows_mg, (f"lynx_flat64_r6_{g.replace('+', '_')}",), "repair_1loss_data", sb, "cpu_goodput_gbs", threads="8", geometry=g) for g in geoms]
    # Shared16 supports up to 18 data shards. Only Flat64 has a 24+6 row.
    shared = [g for g in geoms if g != "24+6"]
    def shared_rates(op: str) -> list[float]:
        return [
            _best_r6_metric(rows_mg, (f"lynx_shared16_r6_{g.replace('+', '_')}",),
                            op, sb, "cpu_goodput_gbs", threads="8", geometry=g)
            for g in shared
        ]

    s_1l = shared_rates("repair_1loss_data")
    s_2l = shared_rates("repair_2loss")
    f_2l = [_best_r6_metric(rows_mg, (f"lynx_flat64_r6_{g.replace('+', '_')}",), "repair_2loss", sb, "cpu_goodput_gbs", threads="8", geometry=g) for g in geoms]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.6, 5.4), constrained_layout=True)

    # Left panel
    style_axis(ax_l)
    xl = np.arange(len(net_keys))
    wl = 0.19
    b1 = ax_l.bar(xl - 1.5 * wl, n_flat, width=wl, color=NAVY, label="Lynx FLAT64_R6", zorder=3)
    b2 = ax_l.bar(xl - 0.5 * wl, n_sh16, width=wl, color=TEAL, label="Lynx SHARED16_R6", zorder=3)
    b3 = ax_l.bar(xl + 0.5 * wl, n_isal, width=wl, color=AMBER, label="Intel ISA-L (best)", zorder=3)
    b4 = ax_l.bar(xl + 1.5 * wl, n_ch, width=wl, color=CRIMSON, label="Cheetah RS (best)", zorder=3)
    ax_l.set_ylim(0, max(n_flat + n_sh16 + n_isal + n_ch) * 1.24)
    ax_l.set_xticks(xl)
    ax_l.set_xticklabels([lbl for _, _, lbl in net_keys], fontsize=9.1)
    ax_l.set_ylabel("Estimated Network Rebuild (MB/s)")
    ax_l.set_title("10+6 Estimated Network Rebuild (1T Cold, S = 1 MiB)", pad=10, color=SLATE)
    ax_l.legend(loc="upper left", fontsize=8.3, ncol=2)
    for bars, col in ((b1, NAVY), (b2, "#0F766E"), (b3, "#B45309"), (b4, CRIMSON)):
        for bar in bars:
            h = bar.get_height()
            ax_l.annotate(
                f"{h:.0f}", (bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col,
            )

    # Right panel
    style_axis(ax_r)
    xr = np.arange(len(geoms))
    wr = 0.205
    shared_x = np.array([geoms.index(g) for g in shared])
    offset = np.where(np.isin(xr, shared_x), 1.5, 0.5) * wr
    r1 = ax_r.bar(xr - offset, f_1l, width=wr, color=NAVY, label="Flat64, one data loss", zorder=3)
    r2 = ax_r.bar(shared_x - wr * 0.5, s_1l, width=wr, color=TEAL, label="Shared16, one data loss", zorder=3)
    r3 = ax_r.bar(xr + wr * 0.5, f_2l, width=wr, color=SKY, label="Flat64, two losses", zorder=3)
    r4 = ax_r.bar(shared_x + wr * 1.5, s_2l, width=wr, color=AMBER, label="Shared16, two losses", zorder=3)
    ax_r.set_ylim(0, max(f_1l + s_1l + f_2l + s_2l) * 1.34)
    ax_r.set_xticks(xr)
    ax_r.set_xticklabels(geoms, fontsize=9.4)
    ax_r.set_xlabel("Stripe Geometry (k + 6 Exact MDS)")
    ax_r.set_ylabel("8T Cold Stripe Goodput (GB/s)")
    ax_r.set_title("Multi-Geometry 8T Cold Repair Scaling (S = 1 MiB)", pad=10, color=SLATE)
    ax_r.legend(loc="upper left", fontsize=8.4)
    for bars, col in ((r1, NAVY), (r2, "#0F766E"), (r3, "#0369A1"), (r4, "#B45309")):
        for bar in bars:
            h = bar.get_height()
            ax_r.annotate(
                f"{h:.1f}", (bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col,
            )

    sec24_1l = _r6_sectors(rows_mg, "lynx_flat64_r6_24_6", "repair_1loss_data", sb)
    sec24_enc = _r6_sectors(rows_mg, "lynx_flat64_r6_24_6", "encode", sb)
    cut24_pct = (1.0 - sec24_1l / sec24_enc) * 100.0
    fig.suptitle(
        f"Lynx r = 6: Estimated 10+6 network rebuilds and 8-thread CPU repair • Flat64 reaches {f_1l[-1]:.1f} GB/s at 24+6",
        fontsize=12.4, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.5, -0.03,
        f"Higher is better · {cpu_label} (AVX-512+GFNI, cold DRAM, S = 1 MiB) · SHARED16_R6 supports 6+6..18+6 (E2), FLAT64_R6 scales to 24+6 (E4, -{cut24_pct:.1f}% sectors)",
        ha="center", fontsize=8.6, color=MUTED,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate clean, uncluttered Lynx benchmark PNG charts.")
    ap.add_argument("--summary-dir", default=None, help="Directory with axis{1,2,5}_*_summary.csv")
    ap.add_argument("--rs-summary-dir", default=None, help="Optional directory with RS competitor summary CSVs (auto-discovers sibling rs_competitors_summary/)")
    ap.add_argument("--r6-shootout-csv", default=None, help="Verified 1T 10+6 r=6 shootout CSV (results/lynx_10plus6_shootout_9980x_r6.csv)")
    ap.add_argument("--r6-8t-csv", default=None, help="Verified 8T 10+6 r=6 shootout CSV (results/lynx_10plus6_8t_9980x_r6.csv)")
    ap.add_argument("--r6-multigeom-csv", default=None, help="Verified multi-geometry r=6 CSV (results/lynx_r6_multigeom_9980x.csv)")
    ap.add_argument("--manifest", default=None, help="Path to provenance_manifest.json (required by default; auto-discovers ../provenance_manifest.json)")
    ap.add_argument("--lockfile", default=None, help="Optional bench/competitors.lock to verify against manifest competitors_lock_sha256")
    ap.add_argument("--require-rs-manifest", action="store_true", help="Require rs_competitors_summary/* SHA-256 entries inside provenance_manifest.json")
    ap.add_argument("--allow-unverified-manifest", action="store_true", help="Opt-out of mandatory manifest verification (for synthetic tests only)")
    ap.add_argument("--cpu-label", default=None, help="Host CPU label for chart footnotes (auto-reads manifest host.cpu_model when present)")
    ap.add_argument("--out-dir", default="docs/charts", help="Output PNG directory")
    ap.add_argument("--primary-isa", default="AVX512_GFNI", help="Primary ISA for Charts 1-3")
    args = ap.parse_args()

    if not args.summary_dir and not args.r6_shootout_csv:
        ap.error("Provide --summary-dir and/or --r6-shootout-csv")

    setup_rcparams()
    os.makedirs(args.out_dir, exist_ok=True)
    cpu_label = args.cpu_label

    if args.summary_dir:
        primary_isa = norm_isa(args.primary_isa)
        summary_abs = os.path.abspath(args.summary_dir)
        parent_dir = os.path.dirname(summary_abs)

        rs_dir = args.rs_summary_dir
        if rs_dir is None:
            cand_rs = os.path.join(parent_dir, "rs_competitors_summary")
            if os.path.isdir(cand_rs):
                rs_dir = cand_rs

        manifest_path = args.manifest or os.path.join(parent_dir, "provenance_manifest.json")
        mf: dict[str, Any] | None = None
        if not args.allow_unverified_manifest:
            mf = verify_manifest(manifest_path, summary_abs, rs_dir, args.lockfile, args.require_rs_manifest)
            print(f"Verified provenance manifest: {manifest_path} (run_id={mf.get('run_id')})")
        elif os.path.isfile(manifest_path):
            mf = verify_manifest(manifest_path, summary_abs, rs_dir, args.lockfile, args.require_rs_manifest)

        if not cpu_label and mf:
            cpu_label = (mf.get("host", {}).get("cpu_model") or "").strip() or None

        a1_pri = load_csv(os.path.join(summary_abs, "axis1_io_extents_summary.csv"))
        a2_pri = load_csv(os.path.join(summary_abs, "axis2_rebuild_walltime_summary.csv"))
        a5_pri = load_csv(os.path.join(summary_abs, "axis5_encode_memory_summary.csv"))
        if mf is not None:
            verify_primary_run_id(a1_pri, mf["run_id"], "summary/axis1_io_extents_summary.csv")
            verify_primary_run_id(a2_pri, mf["run_id"], "summary/axis2_rebuild_walltime_summary.csv")
            verify_primary_run_id(a5_pri, mf["run_id"], "summary/axis5_encode_memory_summary.csv")

        if rs_dir:
            a1 = merge_rows(a1_pri, load_csv(os.path.join(rs_dir, "axis1_io_extents_summary.csv")))
            a2 = merge_rows(a2_pri, load_csv(os.path.join(rs_dir, "axis2_rebuild_walltime_summary.csv")))
            a5 = merge_rows(a5_pri, load_csv(os.path.join(rs_dir, "axis5_encode_memory_summary.csv")))
        else:
            a1 = merge_rows(a1_pri, [])
            a2 = merge_rows(a2_pri, [])
            a5 = merge_rows(a5_pri, [])

        metrics = collect_all_metrics(a1, a2, a5, primary_isa)
        c_label = cpu_label or "AMD Ryzen Threadripper 9980X 64-Cores"
        paths = [
            (os.path.join(args.out_dir, "lynx_clay101_vs_competitors.png"), lambda p: plot_chart1_clay101(metrics, primary_isa, c_label, p)),
            (os.path.join(args.out_dir, "lynx_wide64_vs_rs.png"), lambda p: plot_chart2_wide64(metrics, primary_isa, c_label, p)),
            (os.path.join(args.out_dir, "lynx_lrc_performance.png"), lambda p: plot_chart3_lrc(metrics, primary_isa, c_label, p)),
            (os.path.join(args.out_dir, "lynx_isa_scaling.png"), lambda p: plot_chart4_isa_scaling(metrics, c_label, p)),
        ]
        for path_out, fn in paths:
            fn(path_out)
            print(f"Wrote: {path_out}")

    if args.r6_shootout_csv:
        c_label = cpu_label or "AMD Ryzen Threadripper 9980X 64-Cores"
        r6_1t = load_r6_csv(
            args.r6_shootout_csv,
            ("cache_mode", "shard_bytes", "op", "contender", "nvme_4k_sectors_read", "cpu_goodput_gbs", "repair_25g_eff_mbs", "repair_100g_eff_mbs"),
        )
        if args.r6_8t_csv:
            r6_8t = load_r6_csv(
                args.r6_8t_csv,
                ("threads", "geometry", "cache_mode", "shard_bytes", "op", "contender", "cpu_goodput_gbs"),
            )
            p5 = os.path.join(args.out_dir, "lynx_r6_shootout.png")
            plot_chart5_r6_shootout(r6_1t, r6_8t, c_label, p5)
            print(f"Wrote: {p5}")
        if args.r6_multigeom_csv:
            r6_mg = load_r6_csv(
                args.r6_multigeom_csv,
                ("threads", "geometry", "cache_mode", "shard_bytes", "op", "contender", "cpu_goodput_gbs"),
            )
            p6 = os.path.join(args.out_dir, "lynx_r6_network_and_multigeom.png")
            plot_chart6_r6_network_and_multigeom(r6_1t, r6_mg, c_label, p6)
            print(f"Wrote: {p6}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
