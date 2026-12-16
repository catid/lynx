#!/usr/bin/env python3
"""Fail-closed performance, I/O-invariant, integrity, and Spec-Anchor gate for Lynx.

Enforces AGENTS.md Section 3 (Spec Fidelity, Performance Non-Regression & Release Gates):
  1. --self-test:
       Proves fail-closed rejection on synthetic -6% throughput regression,
       missing canonical contender/row, 0%-tolerance 4k_cut/extents increase,
       0%-tolerance vtc_detect/mutation integrity drop, dead KernelTable slot,
       and banned 0x11B polynomial / stale pre-0x11D cheetah_rs_ec lock.
  2. --check-source <repo_dir>:
       Mechanically enforces AGENTS.md Section 3 Lynx Repo Spec Anchor:
         - 0 dead KernelTable / ClayKernelTable slots (>= 1 non-test production caller)
         - 0 banned 0x11B field polynomial definitions in src/ or include/
         - All 13 active Tier-A profiles (100..309) & 9 Arena challengers (1001..1009) wired
         - bench/competitors.lock pins cheetah_rs_ec to 0x11D (2fd6eab... or newer)
         - scripts/verify_github_math.py enforces <pre lang="math"> & single-unescape checks
         - AGENTS.md contains Repo Spec Anchor (100..309 & 1001..1009) & all 5 Rules
  3. --baseline-dir <main_results_dir> --candidate-dir <cand_results_dir>:
       Verifies all 29/29 canonical Lynx Arena contenders are present and schema-valid,
       and compares every matched (contender, scenario, metric) summary cell against
       pinned baseline CSVs (<= 5.0% max noise band on throughput/latency, 0% tolerance
       on 4k_cut, extents, parity_sectors_bP, zero-hot-alloc, KAT, and vtc_detect).
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Set, Tuple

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

# Run-ID-independent 15-column composite key pairing candidate vs baseline cells.
SUMMARY_MATCH_KEY_COLS: Tuple[str, ...] = (
    "cell_id",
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

CANONICAL_29_CONTENDERS: Tuple[Tuple[str, str], ...] = (
    # Clay (5)
    ("10+4", "lynx_clay100_minimax"),
    ("10+4", "lynx_clay101_shared16"),
    ("16+4", "lynx_clay100_minimax"),
    ("16+4", "lynx_clay100_sector_aware"),
    ("16+4", "lynx_clay101_shared16"),
    # Cyclic (6)
    ("64+16", "lynx_cyc201_dft_g3"),
    ("64+16", "lynx_cyc202_dft_g4"),
    ("64+16", "lynx_cyc211_f2_255"),
    ("64+16", "lynx_cyc212_f2_257"),
    ("64+16", "lynx_cyc213_f2_4369"),
    ("64+16", "lynx_cyc230_flat_t16"),
    # LRC (18)
    ("(12,2,2)", "lrc300_mr_sumrank"),
    ("(12,2,2)", "lrc301_cauchy_opt_dist"),
    ("(16,2,3)", "lrc305_h3_certified"),
    ("(16,2,4)", "lrc300_mr_sumrank"),
    ("(16,2,4)", "lrc301_cauchy_opt_dist"),
    ("(16,2,4)", "lrc308_h4_orbit_1b"),
    ("(16,2,4)", "lrc309_h4_shift4_a4"),
    ("(16,2,4)", "lrc1001_as_pack4_lw"),
    ("(16,2,4)", "lrc1002_as_pack4_rf"),
    ("(32,4,4)", "lrc300_mr_sumrank"),
    ("(32,4,4)", "lrc1003_frob16_ondemand"),
    ("(32,4,4)", "lrc1004_frob16_orbit_5b"),
    ("(32,4,4)", "lrc1004_frob16_orbit_8b"),
    ("(32,4,4)", "lrc1005_d32_transpose"),
    ("(32,4,4)", "lrc1006_a32_transpose"),
    ("(64,8,8)", "lrc1007_d64_transpose"),
    ("(64,8,8)", "lrc1008_a64_transpose"),
    ("(64,8,8)", "lrc1009_scalar_64_8_8"),
)

ACTIVE_13_PROFILES: Dict[int, str] = {
    100: "LYNX_PROFILE_CLAY_STANDARD",
    101: "LYNX_CLAY_SHARED16",
    201: "LYNX_PROFILE_CYCLIC_DFT_G3",
    202: "LYNX_PROFILE_CYCLIC_DFT_G4",
    211: "LYNX_PROFILE_CYCLIC_F2_255",
    212: "LYNX_PROFILE_CYCLIC_F2_257",
    213: "LYNX_PROFILE_CYCLIC_F2_4369",
    230: "LYNX_PROFILE_TRANSPOSE_FLAT_T16",
    300: "LYNX_LRC_MR_SUMRANK",
    301: "LYNX_LRC_CAUCHY_OPT_DIST",
    305: "LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED",
    308: "LYNX_PROFILE_LRC_1BYTE_H4_ORBIT",
    309: "LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4",
}

ARENA_9_CHALLENGERS: Dict[int, str] = {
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

STALE_PRE_0X11D_CHEETAH_COMMITS: Set[str] = {
    "6ec66729c2a00769744c80d5d1c86445b14bcdff",  # v1.1.0 (0x11B)
    "99383d013ca974aad82ab524697254e96ca796ac",  # v2.1.0 (0x11B)
    "38dd215db6a0a65b87636ad704d07cb369f0b11f",  # v2.1_pre_nw (0x11B)
    "35c87971b6b647d8c298f61d0a0c4e0e9f760a8a",  # Wave-3 pre-0x11D
}

MAX_ALLOWED_NOISE_PCT: float = 5.0
NS_TIMER_JITTER_FLOOR: float = 250.0
FLOAT_EPS: float = 1e-6


# ---------------------------------------------------------------------------
# Source-Code & Spec-Anchor Audit (--check-source)
# ---------------------------------------------------------------------------

def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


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


def check_source_repo(repo_dir: str) -> List[str]:
    """Mechanically enforce AGENTS.md Section 3 Lynx Repo Spec Anchor."""
    errors: List[str] = []
    repo_dir = os.path.abspath(repo_dir)

    # 1. Verify AGENTS.md Repo Spec Anchor & all 5 Mandatory Anti-Regression Rules.
    agents_path = os.path.join(repo_dir, "AGENTS.md")
    if not os.path.isfile(agents_path):
        errors.append("AGENTS.md missing from repository root")
    else:
        agents_txt = open(agents_path, "r", encoding="utf-8").read()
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

        # Verify Lynx Spec Anchor enumerates Profiles 100..309 & Arena 1001..1009 + 0x11D.
        anchor_m = re.search(
            r"### Repo Spec Anchor.*?(?=### Mandatory Anti-Regression Rules|\Z)",
            agents_txt,
            flags=re.S,
        )
        anchor_block = anchor_m.group(0) if anchor_m else ""
        if "100..309" not in anchor_block:
            errors.append(
                "AGENTS.md Repo Spec Anchor must list active Profiles '100..309' "
                "(found stale range or missing 309)"
            )
        if "1001..1009" not in anchor_block:
            errors.append(
                "AGENTS.md Repo Spec Anchor must list LRC Arena challengers '1001..1009'"
            )
        if "0x11D" not in anchor_block:
            errors.append("AGENTS.md Repo Spec Anchor must pin primitive polynomial '0x11D'")

    # 2. Verify scripts/verify_github_math.py enforces <pre lang="math"> & single-unescape.
    vgm_path = os.path.join(repo_dir, "scripts", "verify_github_math.py")
    if not os.path.isfile(vgm_path):
        errors.append("scripts/verify_github_math.py missing")
    else:
        vgm_txt = open(vgm_path, "r", encoding="utf-8").read()
        if 'lang="math"' not in vgm_txt and "lang=\\'math\\'" not in vgm_txt:
            errors.append('scripts/verify_github_math.py lacks <pre lang="math"> detection')
        if "&amp;lt;" not in vgm_txt and "raw '<' or '>'" not in vgm_txt:
            errors.append("scripts/verify_github_math.py lacks inline $`...`$ raw '<'/'>' guard")
        if re.search(r"unescape\s*\(\s*(?:html(?:_mod)?\.)?unescape\b", vgm_txt):
            errors.append("scripts/verify_github_math.py uses double html.unescape (hides &amp;lt; bugs)")
        if "html_mod.unescape" not in vgm_txt and "html.unescape" not in vgm_txt:
            errors.append("scripts/verify_github_math.py lacks single-pass html.unescape")

    # 3. Verify bench/competitors.lock pins cheetah_rs_ec to 0x11D (2fd6eab... or newer).
    lock_path = os.path.join(repo_dir, "bench", "competitors.lock")
    if not os.path.isfile(lock_path):
        errors.append("bench/competitors.lock missing")
    else:
        try:
            lock_obj = json.loads(open(lock_path, "r", encoding="utf-8").read())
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
            if not re.match(r"^[0-9a-f]{40}$", commit):
                errors.append(f"bench/competitors.lock cheetah_rs_ec commit is not a 40-hex SHA: {commit!r}")
            elif commit in STALE_PRE_0X11D_CHEETAH_COMMITS or commit.startswith("35c8797"):
                errors.append(
                    f"bench/competitors.lock pins cheetah_rs_ec to pre-0x11D commit {commit}"
                )
            pinned_main = [
                p.get("commit", "").strip().lower()
                for p in ce.get("pinned_revisions", [])
                if isinstance(p, dict) and p.get("label") == "main"
            ]
            if pinned_main and pinned_main[0] != commit:
                errors.append(
                    f"bench/competitors.lock cheetah_rs_ec pinned_revisions['main']={pinned_main[0]} != commit={commit}"
                )

    # 4. Collect production source/header files & enforce 0 banned 0x11B polynomial regressions.
    src_root = os.path.join(repo_dir, "src")
    inc_root = os.path.join(repo_dir, "include")
    if not os.path.isdir(src_root) or not os.path.isdir(inc_root):
        errors.append("src/ or include/ directory missing")
        return errors

    code_files: List[str] = sorted(
        glob.glob(os.path.join(src_root, "**", "*.[ch]pp"), recursive=True)
        + glob.glob(os.path.join(inc_root, "**", "*.h"), recursive=True)
        + glob.glob(os.path.join(inc_root, "**", "*.hpp"), recursive=True)
    )
    stripped_by_rel: Dict[str, str] = {}
    for fp in code_files:
        rel = os.path.relpath(fp, repo_dir).replace("\\", "/")
        raw = open(fp, "r", encoding="utf-8").read()
        nc = _strip_cpp_comments(raw)
        stripped_by_rel[rel] = nc
        # Banned 0x11B polynomial literal in executable/declarator C/C++ code (comments already stripped).
        for m in re.finditer(r"\b0x0*11[bB]u?\b", nc):
            errors.append(f"{rel}: banned legacy GF(2^8) polynomial literal {m.group(0)!r} in code")

    # 5. Verify active profiles 100..309 & Arena challengers 1001..1009 are declared & wired.
    lynx_h_nc = stripped_by_rel.get("include/lynx/lynx.h", "")
    lrc_arena_hpp_nc = stripped_by_rel.get("src/profiles/lrc/lrc_arena.hpp", "")
    prod_cpp_nc_items = [
        (rel, txt)
        for rel, txt in stripped_by_rel.items()
        if rel.startswith("src/") and rel.endswith(".cpp")
    ]

    for pid, sym in sorted(ACTIVE_13_PROFILES.items()):
        if not re.search(r"\b" + re.escape(sym) + r"\s*=\s*" + str(pid) + r"u?\b", lynx_h_nc):
            errors.append(f"include/lynx/lynx.h missing active profile enum {sym} = {pid}")
        wired = any(
            re.search(r"\b" + re.escape(sym) + r"\b", txt)
            for _rel, txt in prod_cpp_nc_items
        )
        if not wired:
            errors.append(f"Active profile {sym} ({pid}) has 0 production .cpp wiring references in src/")

    for aid, asym in sorted(ARENA_9_CHALLENGERS.items()):
        if not re.search(r"\b" + re.escape(asym) + r"\s*=\s*" + str(aid) + r"u?\b", lrc_arena_hpp_nc):
            errors.append(f"src/profiles/lrc/lrc_arena.hpp missing Arena challenger {asym} = {aid}")
        wired = any(
            re.search(r"\b" + re.escape(asym) + r"\b", txt)
            for _rel, txt in prod_cpp_nc_items
        )
        if not wired:
            errors.append(f"Arena challenger {asym} ({aid}) has 0 production .cpp wiring references in src/")

    # 6. Verify 0 dead KernelTable & ClayKernelTable slots (>= 1 non-test production caller per slot).
    internal_hpp_nc = stripped_by_rel.get("src/core/lynx_internal.hpp")
    clay_hpp_nc = stripped_by_rel.get("src/profiles/clay/clay_kernels.hpp")
    if not internal_hpp_nc:
        errors.append("src/core/lynx_internal.hpp missing")
    if not clay_hpp_nc:
        errors.append("src/profiles/clay/clay_kernels.hpp missing")

    if internal_hpp_nc and clay_hpp_nc:
        try:
            kt_slots = _parse_struct_fn_slots(internal_hpp_nc, "KernelTable")
            clay_slots = _parse_struct_fn_slots(clay_hpp_nc, "ClayKernelTable")
        except ValueError as exc:
            errors.append(str(exc))
            kt_slots, clay_slots = [], []

        if not kt_slots:
            errors.append("Parsed 0 function-pointer slots from KernelTable")
        if not clay_slots:
            errors.append("Parsed 0 function-pointer slots from ClayKernelTable")

        # Non-kernel production TUs (excludes kernel leaf definitions & dispatch table TUs).
        non_kt_prod_files = [
            (rel, txt)
            for rel, txt in stripped_by_rel.items()
            if rel.startswith("src/")
            and not rel.startswith("src/kernels/kernels_")
            and rel != "src/core/lynx_internal.hpp"
        ]
        non_clay_kt_prod_files = [
            (rel, txt)
            for rel, txt in stripped_by_rel.items()
            if rel.startswith("src/")
            and not rel.startswith("src/profiles/clay/clay_kernels")
        ]

        for slot in kt_slots:
            disp_fn = "xor_dispatch" if slot == "xor_acc" else f"{slot}_dispatch"
            slot_pat = re.compile(
                r"(?:(?:\.|->)\s*" + re.escape(slot) + r"\s*\()"
                r"|(?:\b" + re.escape(disp_fn) + r"\s*\()"
            )
            callers = [rel for rel, txt in non_kt_prod_files if slot_pat.search(txt)]
            if not callers:
                errors.append(
                    f"Dead KernelTable slot {slot!r}: 0 non-test production callers in src/ "
                    f"(neither kt.{slot}(...) nor {disp_fn}(...) invoked outside src/kernels/)"
                )

        for slot in clay_slots:
            slot_pat = re.compile(r"(?:\.|->)\s*" + re.escape(slot) + r"\s*\(")
            callers = [rel for rel, txt in non_clay_kt_prod_files if slot_pat.search(txt)]
            if not callers:
                errors.append(
                    f"Dead ClayKernelTable slot {slot!r}: 0 non-test production callers in src/"
                )

    return errors


# ---------------------------------------------------------------------------
# Summary CSV Comparison & 29-Contender Performance/Invariant Gate
# ---------------------------------------------------------------------------

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_summary_csv(
    csv_path: str,
    axis_filename: str,
    errors: List[str],
    label: str,
) -> Dict[Tuple[str, ...], Dict[str, str]]:
    expected_cols = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS[axis_filename]
    rows_by_key: Dict[Tuple[str, ...], Dict[str, str]] = {}
    if not os.path.isfile(csv_path):
        errors.append(f"[{label}] Missing required summary CSV: {csv_path}")
        return rows_by_key

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_cols:
            errors.append(
                f"[{label}] Schema mismatch in {axis_filename}: "
                f"got {len(reader.fieldnames or [])} cols, expected {len(expected_cols)}"
            )
            return rows_by_key

        for line_no, row in enumerate(reader, start=2):
            st = row.get("status", "")
            if st == "ERROR":
                errors.append(
                    f"[{label}] {axis_filename}:{line_no} has status=='ERROR' "
                    f"(cell={row.get('cell_id')}, variant={row.get('adapter_variant')})"
                )
            elif st not in ("OK", "UNSUPPORTED", "SKIPPED"):
                errors.append(f"[{label}] {axis_filename}:{line_no} invalid status={st!r}")

            key = tuple(row[c] for c in SUMMARY_MATCH_KEY_COLS)
            if key in rows_by_key:
                errors.append(f"[{label}] {axis_filename}:{line_no} duplicate match key {key}")
            else:
                rows_by_key[key] = row

    return rows_by_key


def _parse_float(row: Dict[str, str], col: str) -> Optional[float]:
    raw = row.get(col, "").strip()
    if raw == "":
        return None
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float {raw!r} in {col}")
    return val


def _format_cell_label(row: Dict[str, str], axis_fn: str) -> str:
    return (
        f"{axis_fn.split('_')[0]}|{row.get('geometry')}|{row.get('adapter_variant')}|"
        f"{row.get('isa_actual')}|T{row.get('threads')}|{row.get('cache_regime')}|"
        f"{row.get('operation')}|{row.get('failure_class')}|{row.get('metric_name')}"
    )


def _check_candidate_invariants(row: Dict[str, str], axis_fn: str, red_cells: List[str]) -> None:
    if row.get("status") != "OK":
        return
    lbl = _format_cell_label(row, axis_fn)
    op = row.get("operation", "")
    variant = row.get("adapter_variant", "")
    is_micro = op in ("repair_xor_micro", "xor_diff_micro") or variant in (
        "lynx_c11_xor_diff",
        "lynx_io_planner_model",
    )

    if axis_fn in ("axis2_rebuild_walltime_summary.csv", "axis5_encode_memory_summary.csv"):
        if row.get("evidence_kind") == "MEASURED":
            kat_tot = _parse_float(row, "kat_total_count")
            kat_pass = _parse_float(row, "kat_pass_count")
            if is_micro:
                if kat_pass != kat_tot:
                    red_cells.append(f"{lbl} | micro KAT mismatch: pass={kat_pass} total={kat_tot}")
            elif kat_tot is None or kat_tot <= 0 or kat_pass != kat_tot:
                red_cells.append(f"{lbl} | KAT fail: pass={kat_pass} total={kat_tot}")

    if axis_fn == "axis5_encode_memory_summary.csv" and row.get("codec_id") == "lynx":
        hp_alloc = _parse_float(row, "hot_path_alloc_max")
        hp_mmap = _parse_float(row, "hot_path_mmap_sbrk_max")
        if hp_alloc is None or hp_mmap is None or hp_alloc != 0.0 or hp_mmap != 0.0:
            red_cells.append(f"{lbl} | Hot-path alloc leak: alloc={hp_alloc} mmap={hp_mmap}")

    if axis_fn == "axis7_integrity_summary.csv":
        det = _parse_float(row, "detected_frac")
        blind = _parse_float(row, "blind_spot_frac_of_read")
        mut = _parse_float(row, "max_rejected_mutated_bytes")
        rec = _parse_float(row, "within_radius_recovery_rate")
        if op == "auth_stripe_verify":
            if det is None or abs(det - 0.0) > FLOAT_EPS:
                red_cells.append(f"{lbl} | clean-stripe false positive: detected_frac={det} (expected 0.0)")
        else:
            if det is None or abs(det - 1.0) > FLOAT_EPS:
                red_cells.append(f"{lbl} | vtc_detect drop: detected_frac={det} (expected 1.0)")
        if blind is None or abs(blind) > FLOAT_EPS:
            red_cells.append(f"{lbl} | blind_spot_frac_of_read={blind} (expected 0.0)")
        if mut is None or mut != 0.0:
            red_cells.append(f"{lbl} | max_rejected_mutated_bytes={mut} (expected 0)")
        if rec is not None and abs(rec - 1.0) > FLOAT_EPS:
            red_cells.append(f"{lbl} | within_radius_recovery_rate={rec} (expected 1.0)")


def _compare_matched_row(
    base: Dict[str, str],
    cand: Dict[str, str],
    axis_fn: str,
    max_noise_pct: float,
    red_cells: List[str],
) -> None:
    lbl = _format_cell_label(base, axis_fn)
    keep_frac = 1.0 - (max_noise_pct / 100.0)

    def chk_zero_tol_upper(col: str) -> None:
        bv, cv = _parse_float(base, col), _parse_float(cand, col)
        if bv is not None and (cv is None or cv > bv + FLOAT_EPS):
            red_cells.append(f"{lbl} | 0%-tol I/O/invariant {col}: cand={cv} > base={bv}")

    def chk_zero_tol_lower(col: str) -> None:
        bv, cv = _parse_float(base, col), _parse_float(cand, col)
        if bv is not None and (cv is None or cv + FLOAT_EPS < bv):
            red_cells.append(f"{lbl} | 0%-tol integrity {col}: cand={cv} < base={bv}")

    def chk_goodput(col: str) -> None:
        bv, cv = _parse_float(base, col), _parse_float(cand, col)
        if bv is not None and bv > 0.0:
            floor = bv * keep_frac
            if cv is None or cv + 1e-9 < floor:
                pct = ((cv - bv) / bv * 100.0) if cv is not None else -100.0
                red_cells.append(
                    f"{lbl} | {col} regression {pct:+.2f}%: cand={cv} < floor={floor:.4f} (base={bv:.4f})"
                )

    def chk_latency_ns_or_us(col: str, jitter_floor: float) -> None:
        bv, cv = _parse_float(base, col), _parse_float(cand, col)
        if bv is not None and bv > 0.0:
            ceil_v = (bv / keep_frac) + jitter_floor
            if cv is None or cv - 1e-9 > ceil_v:
                pct = ((cv - bv) / bv * 100.0) if cv is not None else 100.0
                red_cells.append(
                    f"{lbl} | {col} latency regression {pct:+.2f}%: cand={cv} > ceil={ceil_v:.3f} (base={bv:.3f})"
                )

    if axis_fn == "axis1_io_extents_summary.csv":
        for c in (
            "p50",
            "mean",
            "phys_4k_cut_req_ratio_of_means",
            "phys_4k_cut_eff_ratio_of_means",
            "phys_4k_cut_worst_target",
            "phys_4k_cut_mean_of_ratios",
            "logical_cut_ratio_of_means",
            "max_helper_extents_p50",
            "max_helper_extents_max",
        ):
            chk_zero_tol_upper(c)

    elif axis_fn == "axis2_rebuild_walltime_summary.csv":
        if base.get("evidence_kind") == "MEASURED":
            chk_goodput("cpu_goodput_target_gbs_p50")
            chk_latency_ns_or_us("p50", NS_TIMER_JITTER_FLOOR)
        else:
            chk_latency_ns_or_us("p50", 0.5)
            chk_latency_ns_or_us("nvme_gen4_25g_pipe_ms_p50", 0.001)
            chk_latency_ns_or_us("nvme_gen5_100g_pipe_ms_p50", 0.001)

    elif axis_fn == "axis4_overwrite_summary.csv":
        for c in (
            "p50",
            "parity_sectors_bP_mean",
            "parity_sectors_bP_max",
            "amp_total_parity_mean",
            "amp_touched_parity_mean",
        ):
            chk_zero_tol_upper(c)
        chk_goodput("delta_goodput_gbs_p50")

    elif axis_fn == "axis5_encode_memory_summary.csv":
        chk_goodput("encode_goodput_gbs_p50")
        chk_latency_ns_or_us("p50", NS_TIMER_JITTER_FLOOR)
        if base.get("codec_id") == "lynx":
            bv_mem, cv_mem = _parse_float(base, "peak_live_bytes"), _parse_float(cand, "peak_live_bytes")
            if bv_mem is not None and bv_mem > 0.0:
                mem_ceil = bv_mem * (1.0 + max_noise_pct / 100.0)
                if cv_mem is None or cv_mem > mem_ceil + FLOAT_EPS:
                    red_cells.append(
                        f"{lbl} | peak_live_bytes regression: cand={cv_mem} > ceil={mem_ceil:.0f} (base={bv_mem:.0f})"
                    )

    elif axis_fn == "axis7_integrity_summary.csv":
        chk_zero_tol_lower("detected_frac")
        chk_zero_tol_lower("within_radius_recovery_rate")
        chk_zero_tol_upper("blind_spot_frac_of_read")
        chk_zero_tol_upper("phys_overread_unchecked_bytes_mean")
        chk_zero_tol_upper("max_rejected_mutated_bytes")
        chk_latency_ns_or_us("p50", NS_TIMER_JITTER_FLOOR)


def compare_results_dirs(
    baseline_dir: str,
    candidate_dir: str,
    max_noise_pct: float = 5.0,
) -> Tuple[List[str], int]:
    """Compare candidate results directory against pinned baseline results directory."""
    errors: List[str] = []
    if math.isnan(max_noise_pct) or max_noise_pct < 0.0 or max_noise_pct > MAX_ALLOWED_NOISE_PCT:
        errors.append(
            f"Ratchet violation: --max-noise-pct={max_noise_pct} outside [0.0, {MAX_ALLOWED_NOISE_PCT}] "
            "(AGENTS.md Section 3 forbids loosening the 5% noise band without user sign-off)"
        )
        return errors, 0

    # Verify candidate provenance_manifest.json contamination & summary CSV SHA-256s when present.
    cand_manifest = os.path.join(candidate_dir, "provenance_manifest.json")
    if os.path.isfile(cand_manifest):
        try:
            mobj = json.loads(open(cand_manifest, "r", encoding="utf-8").read())
            for ex in mobj.get("executions", []):
                if isinstance(ex, dict) and ex.get("contaminated") is True:
                    errors.append(
                        f"[candidate] provenance_manifest.json execution {ex.get('binary')!r} contaminated==true"
                    )
            csv_shas = mobj.get("csv_sha256", {})
            if isinstance(csv_shas, dict):
                for rel_csv, exp_sha in sorted(csv_shas.items()):
                    if rel_csv.startswith("summary/"):
                        disk_p = os.path.join(candidate_dir, rel_csv)
                        if os.path.isfile(disk_p):
                            act_sha = _sha256_file(disk_p)
                            if act_sha != exp_sha:
                                errors.append(
                                    f"[candidate] SHA-256 mismatch for {rel_csv} vs provenance_manifest.json"
                                )
        except Exception as exc:
            errors.append(f"[candidate] Invalid provenance_manifest.json: {exc}")

    # Determine subdirectories to audit: summary/ is mandatory; rs_competitors_summary/ checked if in baseline.
    subdirs: List[str] = ["summary"]
    if os.path.isdir(os.path.join(baseline_dir, "rs_competitors_summary")):
        subdirs.append("rs_competitors_summary")

    seen_contenders: Set[Tuple[str, str]] = set()
    compared_cells = 0
    red_cells: List[str] = []

    for sub in subdirs:
        base_sub = os.path.join(baseline_dir, sub)
        cand_sub = os.path.join(candidate_dir, sub)
        for axis_fn in sorted(SUMMARY_AXIS_TAIL_COLS.keys()):
            base_csv = os.path.join(base_sub, axis_fn)
            cand_csv = os.path.join(cand_sub, axis_fn)
            if sub != "summary" and not os.path.isfile(base_csv):
                continue

            base_rows = _load_summary_csv(base_csv, axis_fn, errors, f"baseline/{sub}")
            cand_rows = _load_summary_csv(cand_csv, axis_fn, errors, f"candidate/{sub}")

            for row in cand_rows.values():
                _check_candidate_invariants(row, axis_fn, red_cells)
                if sub == "summary" and row.get("codec_id") == "lynx" and row.get("status") == "OK":
                    seen_contenders.add((row.get("geometry", ""), row.get("adapter_variant", "")))

            for key, brow in base_rows.items():
                if brow.get("status") != "OK":
                    continue
                crow = cand_rows.get(key)
                if crow is None:
                    red_cells.append(
                        f"{_format_cell_label(brow, axis_fn)} | MISSING baseline OK cell in candidate/{sub}"
                    )
                    continue
                if crow.get("status") != "OK":
                    red_cells.append(
                        f"{_format_cell_label(brow, axis_fn)} | status regressed OK -> {crow.get('status')!r}"
                    )
                    continue
                _compare_matched_row(brow, crow, axis_fn, max_noise_pct, red_cells)
                compared_cells += 1

    missing_contenders = [c for c in CANONICAL_29_CONTENDERS if c not in seen_contenders]
    if missing_contenders:
        errors.append(
            f"Missing {len(missing_contenders)}/29 canonical Lynx Arena contenders in candidate/summary: "
            + ", ".join(f"{g}:{v}" for g, v in missing_contenders)
        )

    errors.extend(red_cells)
    return errors, compared_cells


# ---------------------------------------------------------------------------
# Built-In Fail-Closed Self-Test (--self-test)
# ---------------------------------------------------------------------------

def _write_synthetic_results(root: str) -> None:
    os.makedirs(os.path.join(root, "summary"), exist_ok=True)
    for axis_fn, tail_cols in SUMMARY_AXIS_TAIL_COLS.items():
        cols = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + tail_cols
        axis_num = axis_fn.split("_")[0].replace("axis", "")
        path = os.path.join(root, "summary", axis_fn)
        with open(path, "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols)
            wr.writeheader()
            for idx, (geom, variant) in enumerate(CANONICAL_29_CONTENDERS):
                row = {c: "" for c in cols}
                row.update({
                    "schema_version": "1.0.0",
                    "run_id": "synth_run",
                    "cell_id": f"{geom}_s1048576",
                    "axis": axis_num,
                    "geometry": geom,
                    "k": "16",
                    "n": "20",
                    "s_requested_bytes": "1048576",
                    "s_effective_bytes": "1048576",
                    "codec_id": "lynx",
                    "adapter_variant": variant,
                    "profile_id": str(100 + idx),
                    "layout_id": "linear",
                    "isa_requested": "AVX512_GFNI",
                    "isa_actual": "AVX512_GFNI",
                    "threads": "1",
                    "cache_regime": "cold_dram",
                    "operation": "op_" + axis_num,
                    "failure_class": "single",
                    "evidence_kind": "MEASURED",
                    "status": "OK",
                    "n_obs": "7",
                    "n_blocks": "7",
                    "mean": "100000.0",
                    "min": "95000.0",
                    "p50": "100000.0",
                    "iqr": "1000.0",
                    "p90": "102000.0",
                    "p95": "103000.0",
                    "max": "105000.0",
                    "baseline_config_id": "SELF",
                })
                if axis_fn == "axis1_io_extents_summary.csv":
                    row["metric_name"] = "sector_4k_bytes"
                    row["phys_4k_cut_req_ratio_of_means"] = "0.2500"
                    row["phys_4k_cut_eff_ratio_of_means"] = "0.2500"
                    row["phys_4k_cut_worst_target"] = "0.2500"
                    row["phys_4k_cut_mean_of_ratios"] = "0.2500"
                    row["logical_cut_ratio_of_means"] = "0.2500"
                    row["max_helper_extents_p50"] = "1"
                    row["max_helper_extents_max"] = "1"
                elif axis_fn == "axis2_rebuild_walltime_summary.csv":
                    row["metric_name"] = "total_cpu_ns"
                    row["cpu_goodput_target_gbs_p50"] = "10.0000"
                    row["kat_pass_count"] = "7"
                    row["kat_total_count"] = "7"
                elif axis_fn == "axis4_overwrite_summary.csv":
                    row["metric_name"] = "parity_sectors_bP"
                    row["p50"] = "3.000"
                    row["mean"] = "3.000"
                    row["parity_sectors_bP_mean"] = "3.0000"
                    row["parity_sectors_bP_max"] = "3.0000"
                    row["amp_total_parity_mean"] = "0.7500"
                    row["amp_touched_parity_mean"] = "1.0000"
                    row["delta_goodput_gbs_p50"] = "12.0000"
                elif axis_fn == "axis5_encode_memory_summary.csv":
                    row["metric_name"] = "encode_ns"
                    row["encode_goodput_gbs_p50"] = "20.0000"
                    row["hot_path_alloc_max"] = "0"
                    row["hot_path_mmap_sbrk_max"] = "0"
                    row["peak_live_bytes"] = "1048576"
                    row["kat_pass_count"] = "7"
                    row["kat_total_count"] = "7"
                elif axis_fn == "axis7_integrity_summary.csv":
                    row["metric_name"] = "heal_wall_ns"
                    row["detected_frac"] = "1.0000"
                    row["blind_spot_frac_of_read"] = "0.0000"
                    row["phys_overread_unchecked_bytes_mean"] = "0.00"
                    row["within_radius_recovery_rate"] = "1.0000"
                    row["max_rejected_mutated_bytes"] = "0"
                wr.writerow(row)


def _write_synthetic_repo(root: str, extra_dead_slot: bool = False, inject_0x11b: bool = False) -> None:
    os.makedirs(os.path.join(root, "include", "lynx"), exist_ok=True)
    os.makedirs(os.path.join(root, "src", "core"), exist_ok=True)
    os.makedirs(os.path.join(root, "src", "kernels"), exist_ok=True)
    os.makedirs(os.path.join(root, "src", "profiles", "clay"), exist_ok=True)
    os.makedirs(os.path.join(root, "src", "profiles", "lrc"), exist_ok=True)
    os.makedirs(os.path.join(root, "scripts"), exist_ok=True)
    os.makedirs(os.path.join(root, "bench"), exist_ok=True)

    open(os.path.join(root, "AGENTS.md"), "w", encoding="utf-8").write(
        "### Repo Spec Anchor\n"
        "- **Core Invariants:** Profiles `100..309` & Arena `1001..1009` over `0x11D`.\n"
        "- **Banned Regressions:** 0 spills.\n"
        "- **Primary Floors:** 29/29 >= main.\n"
        "### Mandatory Anti-Regression Rules\n"
        "1. **Machine-Checked Spec Anchor:** `scripts/verify_perf_gates.py --check-source`\n"
        "2. **Fail-Closed Pre-Push Gates (`exit != 0` Blocks Push):**\n"
        "3. **No Zero-Payload Pivots or Extreme-Scale Bleed:**\n"
        "4. **Separation of Powers & Self-Activating Pillar 0 Review:**\n"
        "5. **Hard Stop-and-Ask on Tradeoffs (Overrides Any \"Push to Finish\" Rule):**\n"
    )
    open(os.path.join(root, "scripts", "verify_github_math.py"), "w", encoding="utf-8").write(
        'import html as html_mod\n'
        '# Reject <pre lang="math"> and raw \'<\' or \'>\' (&amp;lt;)\n'
        'tex = html_mod.unescape(raw_body)\n'
    )
    open(os.path.join(root, "bench", "competitors.lock"), "w", encoding="utf-8").write(
        json.dumps({
            "competitors": [{
                "id": "cheetah_rs_ec",
                "commit": "2fd6eab9eb74f5391efd24584a6a2e94061d98cf",
                "pinned_revisions": [{"label": "main", "commit": "2fd6eab9eb74f5391efd24584a6a2e94061d98cf"}],
            }]
        })
    )
    prof_enums = "\n".join(f"    {sym} = {pid}," for pid, sym in sorted(ACTIVE_13_PROFILES.items()))
    open(os.path.join(root, "include", "lynx", "lynx.h"), "w", encoding="utf-8").write(
        f"enum {{\n{prof_enums}\n}};\n"
    )
    arena_enums = "\n".join(f"    {sym} = {aid}u," for aid, sym in sorted(ARENA_9_CHALLENGERS.items()))
    open(os.path.join(root, "src", "profiles", "lrc", "lrc_arena.hpp"), "w", encoding="utf-8").write(
        f"enum LrcArenaVariant : unsigned {{\n{arena_enums}\n}};\n"
    )
    dead_line = "    xor_fn dead_unused_slot;\n" if extra_dead_slot else ""
    poly_line = "constexpr unsigned kBad = 0x11Bu;\n" if inject_0x11b else "/* 0x11D <-> 0x11B comment ok */\n"
    open(os.path.join(root, "src", "core", "lynx_internal.hpp"), "w", encoding="utf-8").write(
        poly_line
        + "using xor_fn = void (*)(unsigned char*, const unsigned char*, unsigned long) noexcept;\n"
        + "struct KernelTable {\n    unsigned isa;\n    xor_fn xor_acc;\n"
        + dead_line
        + "};\n"
    )
    open(os.path.join(root, "src", "profiles", "clay", "clay_kernels.hpp"), "w", encoding="utf-8").write(
        "using clay_fn = void (*)(unsigned char*) noexcept;\n"
        "struct ClayKernelTable {\n    unsigned isa;\n    clay_fn couple_pair;\n};\n"
    )
    all_refs = " ".join(list(ACTIVE_13_PROFILES.values()) + list(ARENA_9_CHALLENGERS.values()))
    open(os.path.join(root, "src", "profiles", "lrc", "lrc_active.cpp"), "w", encoding="utf-8").write(
        f"/* refs */ void use_all(KernelTable& kt, ClayKernelTable& ckt) {{\n"
        f"    int x = ({all_refs.replace(' ', ' + ')}); (void)x;\n"
        f"    kt.xor_acc(nullptr, nullptr, 0);\n"
        f"    ckt.couple_pair(nullptr);\n"
        f"}}\n"
    )


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="lynx_vpg_selftest_") as tmp:
        base_dir = os.path.join(tmp, "base")
        cand_dir = os.path.join(tmp, "cand")
        _write_synthetic_results(base_dir)
        _write_synthetic_results(cand_dir)

        # 0. Identical clean baseline -> must pass.
        errs, cnt = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0)
        if errs or cnt != 29 * 5:
            print(f"SELF-TEST FAIL [clean results]: errs={errs}, cnt={cnt}", file=sys.stderr)
            return 1

        # 1. Synthetic -6% throughput regression -> must fail closed.
        ax2_path = os.path.join(cand_dir, "summary", "axis2_rebuild_walltime_summary.csv")
        txt_orig = open(ax2_path, "r", encoding="utf-8").read()
        open(ax2_path, "w", encoding="utf-8").write(txt_orig.replace(",10.0000,", ",9.4000,", 1))
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0)
        open(ax2_path, "w", encoding="utf-8").write(txt_orig)
        if not any("cpu_goodput_target_gbs_p50 regression -6.00%" in e for e in errs):
            print(f"SELF-TEST FAIL [-6% throughput]: did not reject: {errs}", file=sys.stderr)
            return 1

        # 2. Missing canonical contender -> must fail closed.
        for fn in SUMMARY_AXIS_TAIL_COLS:
            p = os.path.join(cand_dir, "summary", fn)
            lines = open(p, "r", encoding="utf-8").readlines()
            open(p + ".bak", "w", encoding="utf-8").writelines(lines)
            open(p, "w", encoding="utf-8").writelines(
                [ln for ln in lines if "lynx_cyc230_flat_t16" not in ln]
            )
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0)
        for fn in SUMMARY_AXIS_TAIL_COLS:
            p = os.path.join(cand_dir, "summary", fn)
            os.replace(p + ".bak", p)
        if not any("canonical Lynx Arena contenders" in e for e in errs):
            print(f"SELF-TEST FAIL [missing contender]: did not reject: {errs}", file=sys.stderr)
            return 1

        # 3. 4k_cut / extents +0.4% increase (0% tolerance) -> must fail closed even under 5% noise band.
        ax1_path = os.path.join(cand_dir, "summary", "axis1_io_extents_summary.csv")
        ax1_orig = open(ax1_path, "r", encoding="utf-8").read()
        open(ax1_path, "w", encoding="utf-8").write(ax1_orig.replace(",0.2500,", ",0.2510,", 1))
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0)
        open(ax1_path, "w", encoding="utf-8").write(ax1_orig)
        if not any("0%-tol I/O/invariant phys_4k_cut_req_ratio_of_means" in e for e in errs):
            print(f"SELF-TEST FAIL [4k_cut 0%-tol]: did not reject: {errs}", file=sys.stderr)
            return 1

        # 4. vtc_detect drop (1.0000 -> 0.9990) -> must fail closed.
        ax7_path = os.path.join(cand_dir, "summary", "axis7_integrity_summary.csv")
        ax7_orig = open(ax7_path, "r", encoding="utf-8").read()
        open(ax7_path, "w", encoding="utf-8").write(ax7_orig.replace(",1.0000,", ",0.9990,", 1))
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0)
        open(ax7_path, "w", encoding="utf-8").write(ax7_orig)
        if not any("vtc_detect drop" in e for e in errs):
            print(f"SELF-TEST FAIL [vtc_detect]: did not reject: {errs}", file=sys.stderr)
            return 1

        # 5. Clean synthetic repo -> must pass --check-source.
        repo_ok = os.path.join(tmp, "repo_ok")
        _write_synthetic_repo(repo_ok)
        errs = check_source_repo(repo_ok)
        if errs:
            print(f"SELF-TEST FAIL [clean repo]: {errs}", file=sys.stderr)
            return 1

        # 6. Dead KernelTable slot -> must fail --check-source.
        repo_dead = os.path.join(tmp, "repo_dead")
        _write_synthetic_repo(repo_dead, extra_dead_slot=True)
        errs = check_source_repo(repo_dead)
        if not any("Dead KernelTable slot 'dead_unused_slot'" in e for e in errs):
            print(f"SELF-TEST FAIL [dead slot]: did not reject: {errs}", file=sys.stderr)
            return 1

        # 7. Banned 0x11B literal -> must fail --check-source.
        repo_11b = os.path.join(tmp, "repo_11b")
        _write_synthetic_repo(repo_11b, inject_0x11b=True)
        errs = check_source_repo(repo_11b)
        if not any("banned legacy GF(2^8) polynomial literal" in e for e in errs):
            print(f"SELF-TEST FAIL [0x11B literal]: did not reject: {errs}", file=sys.stderr)
            return 1

        # 8. Ratchet violation (--max-noise-pct > 5.0) -> must fail closed.
        errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=6.0)
        if not any("Ratchet violation" in e for e in errs):
            print(f"SELF-TEST FAIL [ratchet > 5%]: did not reject: {errs}", file=sys.stderr)
            return 1

    print(
        "SELF-TEST PASS: all 8 fail-closed checks verified "
        "(-6% throughput, missing contender, 4k_cut 0%-tol, vtc_detect 0%-tol, "
        "dead KernelTable slot, banned 0x11B, >5% ratchet lock, clean baseline)."
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fail-closed Lynx performance, I/O-invariant, and Spec-Anchor gate."
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in negative/positive self-tests.")
    ap.add_argument("--check-source", metavar="REPO_DIR", help="Audit source tree against Lynx Repo Spec Anchor.")
    ap.add_argument("--baseline-dir", metavar="MAIN_RESULTS_DIR", help="Pinned baseline results directory.")
    ap.add_argument("--candidate-dir", metavar="CAND_RESULTS_DIR", help="Candidate results directory.")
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
                "(0 dead KernelTable/ClayKernelTable slots, 0 banned 0x11B literals, "
                "Profiles 100..309 & Arena 1001..1009 wired, cheetah_rs_ec@0x11D locked, AGENTS.md & MathJax gates verified)."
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
                f"PERF-GATE PASS: 29/29 canonical Lynx Arena contenders verified, "
                f"{n_cells} matched OK summary cells within <= {args.max_noise_pct:.2f}% throughput noise "
                "and 0.00% I/O, KAT, zero-alloc, and VTC integrity tolerance."
            )

    if not ran_any:
        ap.print_help(sys.stderr)
        return 2

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
