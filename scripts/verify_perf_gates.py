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
       Mechanically enforces AGENTS.md Section 3 Lynx Repo Spec Anchor:
         - 0 dead KernelTable / ClayKernelTable slots (>= 1 live non-#if-0 production caller)
         - 0 banned case-insensitive 0x11B[uUlL]* literals across all C/C++ headers & sources
         - All 13 active Tier-A profiles (100..309) & 9 Arena challengers (1001..1009) wired
         - bench/competitors.lock pins cheetah_rs_ec to valid non-placeholder 0x11D SHA
         - scripts/verify_github_math.py enforces <pre lang="math"> & single-unescape checks
         - AGENTS.md contains Repo Spec Anchor (100..309 & 1001..1009) & all 5 Rules
  3. --baseline-dir <main_results_dir> --candidate-dir <cand_results_dir>:
       Independently validates full 29/29 Arena contender & incumbent coverage across all 5 axes
       on BOTH baseline and candidate, enforces >= 1.00x max(incumbents) on any new candidate-only
       engine, enforces L99 >= 0.70 * L10 tail/loss cliff non-collapse, enforces strict <= 5.0%
       noise band on throughput & latency, and enforces 0% tolerance on 4k_cut, extents,
       parity_sectors_bP, zero-hot-alloc, KAT, and VTC integrity.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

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

LYNX_NON_CONTENDER_VARIANTS: Set[str] = {
    "lynx_c11_xor_diff",
    "lynx_io_planner_model",
}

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

def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _is_constant_zero_pp_expr(expr: str) -> bool:
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        wrapped = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx + 1 < len(s):
                    wrapped = False
                    break
        if wrapped:
            s = s[1:-1].strip()
        else:
            break
    return s in ("0", "0u", "0U", "0l", "0L", "0ul", "0UL", "0ull", "0ULL", "false")


def _strip_if_zero_blocks(text_nc: str) -> str:
    """Strip dead `#if 0` / `#if false` preprocessor branches (with full nesting support)."""
    out_lines: List[str] = []
    # Stack of (parent_active: bool, branch_active: bool, any_branch_taken: bool)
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
                elif kw == "if" and _is_constant_zero_pp_expr(rest):
                    stack.append((True, False, False))
                else:
                    stack.append((True, True, True))
            elif kw == "elif" and stack:
                p_act, _b_act, taken = stack[-1]
                if not p_act:
                    stack[-1] = (False, False, True)
                elif _is_constant_zero_pp_expr(rest):
                    stack[-1] = (True, False, taken)
                else:
                    # Could be active if prior branch wasn't guaranteed; keep live unless `#elif 0`.
                    stack[-1] = (True, True, True)
            elif kw == "else" and stack:
                p_act, b_act, taken = stack[-1]
                if not p_act:
                    stack[-1] = (False, False, True)
                elif not taken:
                    stack[-1] = (True, True, True)
                else:
                    # Unknown runtime condition in earlier `#if`: both branches may compile.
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
        nc = _strip_cpp_comments(raw)
        # Scan EVEN inside #if 0 for banned 0x11B literals so dormant 0x11B code cannot hide,
        # AND strip #if 0 before counting active production callers/wiring!
        for m in BANNED_0X11B_RE.finditer(nc):
            errors.append(f"{rel}: banned legacy GF(2^8) polynomial literal {m.group(0)!r} in code")
        active_by_rel[rel] = _strip_if_zero_blocks(nc)

    # 5. Verify active profiles 100..309 & Arena challengers 1001..1009 are declared & live-wired.
    lynx_h_act = active_by_rel.get("include/lynx/lynx.h", "")
    lrc_arena_hpp_act = active_by_rel.get("src/profiles/lrc/lrc_arena.hpp", "")
    prod_cpp_items = [
        (rel, txt)
        for rel, txt in active_by_rel.items()
        if rel.startswith("src/") and rel.endswith((".c", ".cc", ".cpp", ".cxx"))
    ]

    for pid, sym in sorted(ACTIVE_13_PROFILES.items()):
        if not re.search(r"\b" + re.escape(sym) + r"\s*=\s*" + str(pid) + r"(?:[uUlL]*)\b", lynx_h_act):
            errors.append(f"include/lynx/lynx.h missing active profile enum {sym} = {pid}")
        wired = any(re.search(r"\b" + re.escape(sym) + r"\b", txt) for _rel, txt in prod_cpp_items)
        if not wired:
            errors.append(f"Active profile {sym} ({pid}) has 0 live production .cpp references in src/")

    for aid, asym in sorted(ARENA_9_CHALLENGERS.items()):
        if not re.search(r"\b" + re.escape(asym) + r"\s*=\s*" + str(aid) + r"(?:[uUlL]*)\b", lrc_arena_hpp_act):
            errors.append(f"src/profiles/lrc/lrc_arena.hpp missing Arena challenger {asym} = {aid}")
        wired = any(re.search(r"\b" + re.escape(asym) + r"\b", txt) for _rel, txt in prod_cpp_items)
        if not wired:
            errors.append(f"Arena challenger {asym} ({aid}) has 0 live production .cpp references in src/")

    # 6. Verify 0 dead KernelTable & ClayKernelTable slots (>= 1 live non-#if-0 production caller).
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
            disp_fn = "xor_dispatch" if slot == "xor_acc" else f"{slot}_dispatch"
            slot_pat = re.compile(
                r"(?:(?:\.|->)\s*" + re.escape(slot) + r"\s*\()"
                r"|(?:\b" + re.escape(disp_fn) + r"\s*\()"
            )
            callers = [rel for rel, txt in non_kt_prod_files if slot_pat.search(txt)]
            if not callers:
                errors.append(
                    f"Dead KernelTable slot {slot!r}: 0 live non-test production callers in src/ "
                    f"(neither kt.{slot}(...) nor {disp_fn}(...) invoked outside src/kernels/)"
                )

        for slot in clay_slots:
            slot_pat = re.compile(r"(?:\.|->)\s*" + re.escape(slot) + r"\s*\(")
            callers = [rel for rel, txt in non_clay_kt_prod_files if slot_pat.search(txt)]
            if not callers:
                errors.append(
                    f"Dead ClayKernelTable slot {slot!r}: 0 live non-test production callers in src/"
                )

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
    if min_v is None or max_v is None or min_v <= 0.0 or min_v > p50_v + FLOAT_EPS or p50_v > max_v + FLOAT_EPS:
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
            chk_zero_tol_upper(c, required=True)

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


def _extract_loss_tier(row: Dict[str, str]) -> Optional[Tuple[int, Tuple[str, ...]]]:
    """Detect explicit loss tier (e.g. L10 / L50 / L99) in failure_class, operation, cell_id, model_id, or layout_id."""
    found_pct: Optional[int] = None
    norm_vals: List[str] = []
    for col in (
        "axis", "cell_id", "geometry", "k", "n", "s_requested_bytes", "s_effective_bytes",
        "codec_id", "adapter_variant", "profile_id", "layout_id", "isa_requested", "isa_actual",
        "threads", "cache_regime", "operation", "failure_class", "evidence_kind", "model_id", "metric_name",
    ):
        val = row.get(col, "")
        if col in ("failure_class", "operation", "cell_id", "model_id", "layout_id"):
            m = LOSS_TIER_RE.search(val)
            if m:
                pct = int(m.group(1))
                if found_pct is None:
                    found_pct = pct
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
    """Enforce L99 >= 0.70 * L10 across any loss-rate sweep rows (D4GK-P0-03)."""
    by_group: Dict[Tuple[str, ...], Dict[int, Dict[str, str]]] = {}
    for row in ok_rows:
        tier = _extract_loss_tier(row)
        if tier is None:
            continue
        pct, gkey = tier
        by_group.setdefault(gkey, {})[pct] = row

    gbs_col = {
        "axis2_rebuild_walltime_summary.csv": "cpu_goodput_target_gbs_p50",
        "axis4_overwrite_summary.csv": "delta_goodput_gbs_p50",
        "axis5_encode_memory_summary.csv": "encode_goodput_gbs_p50",
    }.get(axis_fn)

    for _gkey, tiers in by_group.items():
        low_pcts = [p for p in tiers if p <= 15]
        high_pcts = [p for p in tiers if p >= 90]
        if not low_pcts or not high_pcts:
            continue
        p_lo = min(low_pcts)
        p_hi = max(high_pcts)
        r_lo, r_hi = tiers[p_lo], tiers[p_hi]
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
) -> None:
    """Enforce >= 1.00x max(incumbents) on candidate-only new engines/contenders (D4GK-P0-02).

    Strict matching on (geometry, s_requested_bytes, threads, cache_regime, failure_class, evidence_kind)
    prevents any warm-vs-cold cross-regime re-pairing, and incumbent_pool is strictly restricted to
    baseline-anchored codecs so a candidate-only engine can never match itself.
    """
    lbl = _format_cell_label(crow, axis_fn)

    geom = crow.get("geometry", "")
    s_req = crow.get("s_requested_bytes", "")
    threads = crow.get("threads", "")
    creg = crow.get("cache_regime", "")
    fcls = crow.get("failure_class", "")
    ev = crow.get("evidence_kind", "")

    def _exact_cell_filter(pool: List[Dict[str, str]]) -> List[Dict[str, str]]:
        return [
            r for r in pool
            if r.get("geometry") == geom
            and r.get("s_requested_bytes") == s_req
            and r.get("threads") == threads
            and r.get("cache_regime") == creg
            and r.get("failure_class") == fcls
            and r.get("evidence_kind") == ev
        ]

    matches = _exact_cell_filter(incumbent_pool)
    if not matches:
        # On Lynx-only LRC geometries or Axes 4/7 where no external library row exists, compare against
        # all baseline-anchored OK rows on the exact same cell (never allowing unanchored cells to pass).
        matches = _exact_cell_filter(baseline_fallback_pool)
    if not matches:
        red_cells.append(
            f"{lbl} | New candidate-only engine {crow.get('adapter_variant')!r} has 0 baseline incumbent reference rows "
            f"for ({geom}, s={s_req}, T{threads}, {creg}, {fcls}, {ev})"
        )
        return

    if axis_fn == "axis1_io_extents_summary.csv":
        c_cut = _parse_float(crow, "phys_4k_cut_req_ratio_of_means")
        inc_cuts = [
            v for v in (_parse_float(r, "phys_4k_cut_req_ratio_of_means") for r in matches)
            if v is not None and v > 0.0
        ]
        if c_cut is None or not inc_cuts:
            red_cells.append(f"{lbl} | New engine missing Axis 1 4k_cut incumbent comparison")
            return
        best_inc = min(inc_cuts)
        if c_cut > best_inc + FLOAT_EPS:
            red_cells.append(
                f"{lbl} | New engine 4k_cut {c_cut:.4f} > min(incumbents) {best_inc:.4f} (< 1.00x incumbent)"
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

    # Verify candidate provenance_manifest.json contamination & summary CSV SHA-256s when present.
    cand_manifest = f"{cand_norm}/provenance_manifest.json"
    if _vfs_isfile(cand_manifest, vfs):
        try:
            mobj = json.loads(_vfs_read_text(cand_manifest, vfs))
            for ex in mobj.get("executions", []):
                if isinstance(ex, dict) and ex.get("contaminated") is True:
                    errors.append(
                        f"[candidate] provenance_manifest.json execution {ex.get('binary')!r} contaminated==true"
                    )
            csv_shas = mobj.get("csv_sha256", {})
            if isinstance(csv_shas, dict):
                for rel_csv, exp_sha in sorted(csv_shas.items()):
                    if rel_csv.startswith("summary/"):
                        disk_p = f"{cand_norm}/{rel_csv}"
                        if _vfs_isfile(disk_p, vfs):
                            act_sha = _vfs_sha256(disk_p, vfs)
                            if act_sha != exp_sha:
                                errors.append(
                                    f"[candidate] SHA-256 mismatch for {rel_csv} vs provenance_manifest.json"
                                )
        except Exception as exc:
            errors.append(f"[candidate] Invalid provenance_manifest.json: {exc}")

    has_base_rs_comp = _vfs_isdir(f"{base_norm}/rs_competitors_summary", vfs)
    has_cand_rs_comp = _vfs_isdir(f"{cand_norm}/rs_competitors_summary", vfs)
    if has_base_rs_comp and not has_cand_rs_comp:
        errors.append("[candidate] Missing rs_competitors_summary/ directory present in baseline")
    subdirs: List[str] = ["summary"]
    if has_base_rs_comp:
        subdirs.append("rs_competitors_summary")

    # Preload all rows across subdirs & axes so baseline-anchored incumbent pools & variant registries are global.
    base_tables: Dict[Tuple[str, str], Dict[Tuple[str, ...], Dict[str, str]]] = {}
    cand_tables: Dict[Tuple[str, str], Dict[Tuple[str, ...], Dict[str, str]]] = {}
    known_baseline_variants: Set[Tuple[str, str]] = set()
    incumbents_by_axis: Dict[str, List[Dict[str, str]]] = {fn: [] for fn in SUMMARY_AXIS_TAIL_COLS}
    baseline_ok_by_axis: Dict[str, List[Dict[str, str]]] = {fn: [] for fn in SUMMARY_AXIS_TAIL_COLS}
    require_dual_cache = has_base_rs_comp or _vfs_isfile(f"{base_norm}/provenance_manifest.json", vfs)

    for sub in subdirs:
        for axis_fn in sorted(SUMMARY_AXIS_TAIL_COLS.keys()):
            b_path = f"{base_norm}/{sub}/{axis_fn}"
            c_path = f"{cand_norm}/{sub}/{axis_fn}"
            if sub != "summary" and not _vfs_isfile(b_path, vfs):
                continue
            b_rows = _load_summary_csv(b_path, axis_fn, errors, f"baseline/{sub}", vfs=vfs)
            c_rows = _load_summary_csv(c_path, axis_fn, errors, f"candidate/{sub}", vfs=vfs)
            base_tables[(sub, axis_fn)] = b_rows
            cand_tables[(sub, axis_fn)] = c_rows
            for r in b_rows.values():
                if r.get("status") == "OK":
                    known_baseline_variants.add((r.get("codec_id", ""), r.get("adapter_variant", "")))
                    baseline_ok_by_axis[axis_fn].append(r)
                    if r.get("codec_id") != "lynx":
                        incumbents_by_axis[axis_fn].append(r)

    # Also include candidate rows for established baseline non-Lynx incumbents (never candidate-only engines!).
    for sub in subdirs:
        for axis_fn in sorted(SUMMARY_AXIS_TAIL_COLS.keys()):
            for r in cand_tables.get((sub, axis_fn), {}).values():
                pair = (r.get("codec_id", ""), r.get("adapter_variant", ""))
                if r.get("status") == "OK" and r.get("codec_id") != "lynx" and pair in known_baseline_variants:
                    incumbents_by_axis[axis_fn].append(r)

    compared_cells = 0
    red_cells: List[str] = []

    for axis_fn in sorted(SUMMARY_AXIS_TAIL_COLS.keys()):
        axis_compared = 0
        b_sum = base_tables.get(("summary", axis_fn), {})
        c_sum = cand_tables.get(("summary", axis_fn), {})

        # Independently enforce all 29/29 canonical contenders on EVERY axis in BOTH baseline and candidate!
        base_axis_contenders = {
            (r.get("geometry", ""), r.get("adapter_variant", ""))
            for r in b_sum.values()
            if r.get("codec_id") == "lynx" and r.get("status") == "OK"
        }
        cand_axis_contenders = {
            (r.get("geometry", ""), r.get("adapter_variant", ""))
            for r in c_sum.values()
            if r.get("codec_id") == "lynx" and r.get("status") == "OK"
        }
        miss_base = [c for c in CANONICAL_29_CONTENDERS if c not in base_axis_contenders]
        miss_cand = [c for c in CANONICAL_29_CONTENDERS if c not in cand_axis_contenders]
        if miss_base:
            errors.append(
                f"[baseline/summary/{axis_fn}] Incomplete baseline matrix — missing {len(miss_base)}/29 "
                "canonical contenders: " + ", ".join(f"{g}:{v}" for g, v in miss_base[:8])
            )
        if miss_cand:
            errors.append(
                f"[candidate/summary/{axis_fn}] Incomplete candidate matrix — missing {len(miss_cand)}/29 "
                "canonical contenders: " + ", ".join(f"{g}:{v}" for g, v in miss_cand[:8])
            )

        # On full repo results trees, require both cold_dram and warm_cache regimes on Axes 2, 5, and 7.
        if require_dual_cache and axis_fn in (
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

        # Require mandatory non-Lynx incumbent presence on Axes 1, 2, and 5 (D4GK-P0-01).
        if axis_fn in (
            "axis1_io_extents_summary.csv",
            "axis2_rebuild_walltime_summary.csv",
            "axis5_encode_memory_summary.csv",
        ):
            base_inc_cnt = sum(
                1 for sub in subdirs
                for r in base_tables.get((sub, axis_fn), {}).values()
                if r.get("status") == "OK" and r.get("codec_id") != "lynx"
            )
            cand_inc_cnt = sum(
                1 for sub in subdirs
                for r in cand_tables.get((sub, axis_fn), {}).values()
                if r.get("status") == "OK" and r.get("codec_id") != "lynx"
            )
            if base_inc_cnt == 0 or cand_inc_cnt == 0:
                errors.append(
                    f"[{axis_fn}] Missing mandatory non-Lynx incumbent OK rows "
                    f"(baseline_incumbents={base_inc_cnt}, candidate_incumbents={cand_inc_cnt})"
                )

        for sub in subdirs:
            if (sub, axis_fn) not in base_tables:
                continue
            b_rows = base_tables[(sub, axis_fn)]
            c_rows = cand_tables[(sub, axis_fn)]

            for brow in b_rows.values():
                _validate_row_completeness_and_invariants(brow, axis_fn, f"baseline/{sub}", red_cells)
            for crow in c_rows.values():
                _validate_row_completeness_and_invariants(crow, axis_fn, f"candidate/{sub}", red_cells)

            # Enforce cross-loss L99 >= 0.70 * L10 cliff check on candidate OK rows (D4GK-P0-03).
            _check_cross_loss_cliffs(
                (r for r in c_rows.values() if r.get("status") == "OK"),
                axis_fn,
                red_cells,
            )

            # Every baseline row (OK or UNSUPPORTED) must be accounted for without silent deletion.
            for key, brow in b_rows.items():
                bst = brow.get("status", "")
                crow = c_rows.get(key)
                if bst == "OK":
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
                    axis_compared += 1
                elif bst == "UNSUPPORTED" and crow is None:
                    red_cells.append(
                        f"{_format_cell_label(brow, axis_fn)} | MISSING baseline UNSUPPORTED cell in candidate/{sub}"
                    )

            # Check candidate OK rows absent from baseline:
            #   - If (codec_id, adapter_variant) already existed in baseline -> baseline row was deleted/mutated -> FAIL!
            #   - Otherwise -> genuinely new candidate-only engine -> enforce >= 1.00x max(incumbents) (D4GK-P0-02)!
            for key, crow in c_rows.items():
                if crow.get("status") != "OK" or key in b_rows:
                    continue
                c_pair = (crow.get("codec_id", ""), crow.get("adapter_variant", ""))
                if c_pair in known_baseline_variants:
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
                    )

        if axis_compared < len(CANONICAL_29_CONTENDERS):
            errors.append(
                f"[{axis_fn}] Insufficient matched OK comparisons ({axis_compared} < {len(CANONICAL_29_CONTENDERS)})"
            )

    errors.extend(red_cells)
    return errors, compared_cells


# ---------------------------------------------------------------------------
# Built-In 100% In-Memory Fail-Closed Self-Test (--self-test)
# ---------------------------------------------------------------------------

def _parse_geom_kn(geom: str) -> Tuple[str, str]:
    nums = [int(x) for x in re.findall(r"\d+", geom)]
    k = nums[0]
    n = sum(nums)
    return str(k), str(n)


def _build_synthetic_results_vfs(vfs: VirtualFS, root: str) -> None:
    root = _norm_p(root).rstrip("/")
    for axis_fn, tail_cols in SUMMARY_AXIS_TAIL_COLS.items():
        cols = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + tail_cols
        axis_num = SUMMARY_AXIS_NUM[axis_fn]
        buf = io.StringIO()
        wr = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
        wr.writeheader()

        entries: List[Tuple[str, str, str, float]] = [
            ("lynx", geom, variant, 25.0)
            for geom, variant in CANONICAL_29_CONTENDERS
        ]
        if axis_fn in (
            "axis1_io_extents_summary.csv",
            "axis2_rebuild_walltime_summary.csv",
            "axis5_encode_memory_summary.csv",
        ):
            entries.append(("isal_rs", "16+4", "isal_cauchy_gf256", 21.0))

        for idx, (cid, geom, variant, gbs_val) in enumerate(entries):
            k_s, n_s = _parse_geom_kn(geom)
            row = {c: "" for c in cols}
            row.update({
                "schema_version": "1.0.0",
                "run_id": "synth_run",
                "cell_id": f"{geom}_s1048576",
                "axis": axis_num,
                "geometry": geom,
                "k": k_s,
                "n": n_s,
                "s_requested_bytes": "1048576",
                "s_effective_bytes": "1048576",
                "codec_id": cid,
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
                "mean": "800.0",
                "min": "760.0",
                "p50": "800.0",
                "iqr": "20.0",
                "p90": "820.0",
                "p95": "830.0",
                "max": "850.0",
                "baseline_config_id": "SELF",
            })
            if axis_fn == "axis1_io_extents_summary.csv":
                cut = "1.0000" if cid != "lynx" else "0.2500"
                row["metric_name"] = "sector_4k_bytes"
                row["phys_4k_cut_req_ratio_of_means"] = cut
                row["phys_4k_cut_eff_ratio_of_means"] = cut
                row["phys_4k_cut_worst_target"] = cut
                row["phys_4k_cut_mean_of_ratios"] = cut
                row["logical_cut_ratio_of_means"] = cut
                row["max_helper_extents_p50"] = "1"
                row["max_helper_extents_max"] = "1"
            elif axis_fn == "axis2_rebuild_walltime_summary.csv":
                row["metric_name"] = "total_cpu_ns"
                row["cpu_goodput_target_gbs_p50"] = f"{gbs_val:.4f}"
                row["kat_pass_count"] = "7"
                row["kat_total_count"] = "7"
            elif axis_fn == "axis4_overwrite_summary.csv":
                row["metric_name"] = "parity_sectors_bP"
                row["p50"] = "3.000"
                row["mean"] = "3.000"
                row["min"] = "3.000"
                row["max"] = "3.000"
                row["parity_sectors_bP_mean"] = "3.0000"
                row["parity_sectors_bP_max"] = "3.0000"
                row["amp_total_parity_mean"] = "0.7500"
                row["amp_touched_parity_mean"] = "1.0000"
                row["delta_goodput_gbs_p50"] = "12.0000"
            elif axis_fn == "axis5_encode_memory_summary.csv":
                row["metric_name"] = "encode_ns"
                row["encode_goodput_gbs_p50"] = f"{gbs_val:.4f}"
                if cid == "lynx":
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
        vfs[f"{root}/summary/{axis_fn}"] = buf.getvalue()


def _build_synthetic_repo_vfs(
    vfs: VirtualFS,
    root: str,
    *,
    extra_dead_slot: bool = False,
    if0_only_caller: bool = False,
    inject_0x11b_dot_h: bool = False,
    zero_sha: bool = False,
) -> None:
    root = _norm_p(root).rstrip("/")
    vfs[f"{root}/AGENTS.md"] = (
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
    prof_enums = "\n".join(f"    {sym} = {pid}," for pid, sym in sorted(ACTIVE_13_PROFILES.items()))
    vfs[f"{root}/include/lynx/lynx.h"] = f"enum {{\n{prof_enums}\n}};\n"
    arena_enums = "\n".join(f"    {sym} = {aid}u," for aid, sym in sorted(ARENA_9_CHALLENGERS.items()))
    vfs[f"{root}/src/profiles/lrc/lrc_arena.hpp"] = f"enum LrcArenaVariant : unsigned {{\n{arena_enums}\n}};\n"

    if inject_0x11b_dot_h:
        vfs[f"{root}/src/core/legacy_poly.h"] = "enum { kLegacyPoly = 0X11BU };\n"

    need_slot = extra_dead_slot or if0_only_caller
    dead_line = "    xor_fn dead_unused_slot;\n" if need_slot else ""
    vfs[f"{root}/src/core/lynx_internal.hpp"] = (
        "/* 0x11D <-> 0x11B comment ok */\n"
        "using xor_fn = void (*)(unsigned char*, const unsigned char*, unsigned long) noexcept;\n"
        "struct KernelTable {\n    unsigned isa;\n    xor_fn xor_acc;\n"
        + dead_line
        + "};\n"
    )
    vfs[f"{root}/src/profiles/clay/clay_kernels.hpp"] = (
        "using clay_fn = void (*)(unsigned char*) noexcept;\n"
        "struct ClayKernelTable {\n    unsigned isa;\n    clay_fn couple_pair;\n};\n"
    )
    if0_call = "\n#if 0\n    kt.dead_unused_slot(nullptr, nullptr, 0);\n#endif\n" if if0_only_caller else ""
    all_refs = " + ".join(list(ACTIVE_13_PROFILES.values()) + list(ARENA_9_CHALLENGERS.values()))
    vfs[f"{root}/src/profiles/lrc/lrc_active.cpp"] = (
        f"void use_all(KernelTable& kt, ClayKernelTable& ckt) {{\n"
        f"    int x = ({all_refs}); (void)x;\n"
        f"    kt.xor_acc(nullptr, nullptr, 0);\n"
        f"    ckt.couple_pair(nullptr);\n"
        + if0_call
        + "}\n"
    )


def run_self_test() -> int:
    vfs: VirtualFS = {}
    base_dir = "/vfs/base"
    cand_dir = "/vfs/cand"
    _build_synthetic_results_vfs(vfs, base_dir)
    _build_synthetic_results_vfs(vfs, cand_dir)

    # 0. Clean baseline + incumbent pass (29 * 5 + 3 incumbent rows = 148).
    errs, cnt = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs)
    if errs or cnt != 148:
        print(f"SELF-TEST FAIL [0 clean]: errs={errs}, cnt={cnt}", file=sys.stderr)
        return 1

    # 1. D4GK-P0-01a: Header-only baseline CSVs -> must fail closed.
    vfs_hdr = dict(vfs)
    for fn in SUMMARY_AXIS_TAIL_COLS:
        lines = vfs[f"{base_dir}/summary/{fn}"].splitlines(keepends=True)
        vfs_hdr[f"{base_dir}/summary/{fn}"] = lines[0]
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_hdr)
    if not errs:
        print("SELF-TEST FAIL [1a header-only baseline]: did not reject", file=sys.stderr)
        return 1

    # 2. D4GK-P0-01b: Axis 2 empty on both sides -> must fail closed.
    vfs_ax2_empty = dict(vfs)
    ax2_hdr = vfs[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines(keepends=True)[0]
    vfs_ax2_empty[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = ax2_hdr
    vfs_ax2_empty[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = ax2_hdr
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_ax2_empty)
    if not any("axis2_rebuild_walltime_summary.csv" in e for e in errs):
        print(f"SELF-TEST FAIL [1b empty Axis 2]: did not reject: {errs}", file=sys.stderr)
        return 1

    # 3. D4GK-P0-01c: One baseline row removed -> must fail closed.
    vfs_del_base = dict(vfs)
    ax2_lines = vfs[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines(keepends=True)
    vfs_del_base[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "".join(ax2_lines[:1] + ax2_lines[2:])
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_del_base)
    if not errs:
        print("SELF-TEST FAIL [1c deleted baseline row]: did not reject", file=sys.stderr)
        return 1

    # 4. D4GK-P0-01d: Baseline row marked SKIPPED -> must fail closed.
    vfs_skip_base = dict(vfs)
    vfs_skip_base[f"{base_dir}/summary/axis4_overwrite_summary.csv"] = vfs[
        f"{base_dir}/summary/axis4_overwrite_summary.csv"
    ].replace(",OK,", ",SKIPPED,", 1)
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_skip_base)
    if not any("SKIPPED" in e for e in errs):
        print(f"SELF-TEST FAIL [1d SKIPPED baseline]: did not reject: {errs}", file=sys.stderr)
        return 1

    # 5. D4GK-P0-02: Candidate-only new engine at 10 GB/s vs 21 GB/s incumbent (0.476x) -> must fail closed,
    #    AND candidate-only non-lynx codec on an unanchored cell cannot match itself!
    vfs_new_slow = dict(vfs)
    ax2_c_lines = vfs[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
    sample_16_4 = [ln for ln in ax2_c_lines[1:] if ",16+4," in ln and ",lynx," in ln][0]
    slow_new_ln = sample_16_4.replace("lynx_clay100_minimax", "lynx_new_experimental_999").replace(
        ",25.0000,", ",10.0000,"
    )
    vfs_new_slow[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
        "\n".join(ax2_c_lines + [slow_new_ln]) + "\n"
    )
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_new_slow)
    if not any("max(incumbents)" in e for e in errs):
        print(f"SELF-TEST FAIL [2a new engine < incumbent]: did not reject: {errs}", file=sys.stderr)
        return 1

    vfs_new_unanchored = dict(vfs)
    unanchored_ext_ln = (
        sample_16_4.replace(",16+4,16,20,", ",99+9,99,108,")
        .replace(",lynx,lynx_clay100_minimax,", ",new_ext_codec,new_ext_v1,")
    )
    vfs_new_unanchored[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = (
        "\n".join(ax2_c_lines + [unanchored_ext_ln]) + "\n"
    )
    errs_unanch, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_new_unanchored)
    if not any("0 baseline incumbent reference rows" in e for e in errs_unanch):
        print(f"SELF-TEST FAIL [2b unanchored new ext codec self-match]: did not reject: {errs_unanch}", file=sys.stderr)
        return 1

    # 6. D4GK-P0-03: L10 = 10.0, L99 = 7.0 -> 6.8 (L99/L10 = 0.680 < 0.70) -> must fail closed.
    vfs_cliff = dict(vfs)
    b_ax2 = vfs[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
    c_ax2 = vfs[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"].splitlines()
    base_tmpl = b_ax2[1]
    b_l10 = base_tmpl.replace(",single,", ",L10,").replace(",25.0000,", ",10.0000,")
    b_l99 = base_tmpl.replace(",single,", ",L99,").replace(",25.0000,", ",7.0000,")
    c_l10 = base_tmpl.replace(",single,", ",L10,").replace(",25.0000,", ",10.0000,")
    c_l99 = base_tmpl.replace(",single,", ",L99,").replace(",25.0000,", ",6.8000,")
    vfs_cliff[f"{base_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(b_ax2 + [b_l10, b_l99]) + "\n"
    vfs_cliff[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = "\n".join(c_ax2 + [c_l10, c_l99]) + "\n"
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_cliff)
    if not any("tail/loss cliff" in e and "0.680x" in e for e in errs):
        print(f"SELF-TEST FAIL [3 L10->L99 0.680 cliff]: did not reject: {errs}", file=sys.stderr)
        return 1

    # 7. Synthetic -6% throughput regression -> must fail closed.
    vfs_reg6 = dict(vfs)
    vfs_reg6[f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"] = vfs[
        f"{cand_dir}/summary/axis2_rebuild_walltime_summary.csv"
    ].replace(",25.0000,", ",23.5000,", 1)
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_reg6)
    if not any("cpu_goodput_target_gbs_p50 regression -6.00%" in e for e in errs):
        print(f"SELF-TEST FAIL [4 -6% throughput]: did not reject: {errs}", file=sys.stderr)
        return 1

    # 8. Missing canonical contender -> must fail closed.
    vfs_miss = dict(vfs)
    vfs_miss[f"{cand_dir}/summary/axis4_overwrite_summary.csv"] = "\n".join(
        ln for ln in vfs[f"{cand_dir}/summary/axis4_overwrite_summary.csv"].splitlines()
        if "lynx_cyc230_flat_t16" not in ln
    ) + "\n"
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_miss)
    if not any("canonical contenders" in e for e in errs):
        print(f"SELF-TEST FAIL [5 missing contender]: did not reject: {errs}", file=sys.stderr)
        return 1

    # 9. 0%-tolerance 4k_cut +0.4% increase -> must fail closed.
    vfs_cut = dict(vfs)
    vfs_cut[f"{cand_dir}/summary/axis1_io_extents_summary.csv"] = vfs[
        f"{cand_dir}/summary/axis1_io_extents_summary.csv"
    ].replace(",0.2500,", ",0.2510,", 1)
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_cut)
    if not any("0%-tol I/O/invariant phys_4k_cut_req_ratio_of_means" in e for e in errs):
        print(f"SELF-TEST FAIL [6 4k_cut 0%-tol]: did not reject: {errs}", file=sys.stderr)
        return 1

    # 10. 0%-tolerance vtc_detect drop -> must fail closed.
    vfs_vtc = dict(vfs)
    vfs_vtc[f"{cand_dir}/summary/axis7_integrity_summary.csv"] = vfs[
        f"{cand_dir}/summary/axis7_integrity_summary.csv"
    ].replace(",1.0000,", ",0.9990,", 1)
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_vtc)
    if not any("vtc_detect drop" in e for e in errs):
        print(f"SELF-TEST FAIL [7 vtc_detect]: did not reject: {errs}", file=sys.stderr)
        return 1

    # 11. D4GK-P1-01: Changed k/n/zero payload with unchanged cell_id, n_obs==0, and blank metric -> must fail closed.
    vfs_bad_geom = dict(vfs)
    vfs_bad_geom[f"{cand_dir}/summary/axis5_encode_memory_summary.csv"] = vfs[
        f"{cand_dir}/summary/axis5_encode_memory_summary.csv"
    ].replace(",10,14,1048576,1048576,", ",9,14,0,0,", 1)
    errs1, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_bad_geom)
    vfs_blank_m = dict(vfs)
    vfs_blank_m[f"{base_dir}/summary/axis5_encode_memory_summary.csv"] = vfs[
        f"{base_dir}/summary/axis5_encode_memory_summary.csv"
    ].replace(",25.0000,", ",,", 1)
    vfs_blank_m[f"{cand_dir}/summary/axis5_encode_memory_summary.csv"] = vfs[
        f"{cand_dir}/summary/axis5_encode_memory_summary.csv"
    ].replace(",25.0000,", ",,", 1)
    errs2, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_blank_m)
    if not errs1 or not errs2:
        print(f"SELF-TEST FAIL [8 D4GK-P1-01]: errs1={errs1}, errs2={errs2}", file=sys.stderr)
        return 1

    # 12. D4GK-P1-02: Axis 7 latency 800 ns -> 1000 ns (+25%) -> must fail closed under strict <= 5%.
    vfs_lat = dict(vfs)
    vfs_lat[f"{cand_dir}/summary/axis7_integrity_summary.csv"] = vfs[
        f"{cand_dir}/summary/axis7_integrity_summary.csv"
    ].replace(",800.0,760.0,800.0,20.0,820.0,830.0,,850.0,", ",1000.0,760.0,1000.0,20.0,1020.0,1030.0,,1050.0,", 1)
    errs, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=5.0, vfs=vfs_lat)
    if not any("p50 latency regression +25.00%" in e for e in errs):
        print(f"SELF-TEST FAIL [9 Axis 7 +25% latency]: did not reject: {errs}", file=sys.stderr)
        return 1

    # 13. D4GK-P1-03: Clean repo passes; #if 0-only caller, 0X11BU in src/*.h, and all-zero SHA all fail closed.
    _build_synthetic_repo_vfs(vfs, "/vfs/repo_ok")
    if check_source_repo("/vfs/repo_ok", vfs=vfs):
        print(f"SELF-TEST FAIL [10a clean repo]: {check_source_repo('/vfs/repo_ok', vfs=vfs)}", file=sys.stderr)
        return 1

    _build_synthetic_repo_vfs(vfs, "/vfs/repo_if0", if0_only_caller=True)
    errs_if0 = check_source_repo("/vfs/repo_if0", vfs=vfs)
    if not any("Dead KernelTable slot 'dead_unused_slot'" in e for e in errs_if0):
        print(f"SELF-TEST FAIL [10b #if 0 dead caller]: did not reject: {errs_if0}", file=sys.stderr)
        return 1

    _build_synthetic_repo_vfs(vfs, "/vfs/repo_11bh", inject_0x11b_dot_h=True)
    errs_11b = check_source_repo("/vfs/repo_11bh", vfs=vfs)
    if not any("legacy_poly.h: banned legacy GF(2^8) polynomial literal '0X11BU'" in e for e in errs_11b):
        print(f"SELF-TEST FAIL [10c 0X11BU in src/*.h]: did not reject: {errs_11b}", file=sys.stderr)
        return 1

    _build_synthetic_repo_vfs(vfs, "/vfs/repo_zsha", zero_sha=True)
    errs_zsha = check_source_repo("/vfs/repo_zsha", vfs=vfs)
    if not any("placeholder 40-hex SHA" in e for e in errs_zsha):
        print(f"SELF-TEST FAIL [10d zero SHA]: did not reject: {errs_zsha}", file=sys.stderr)
        return 1

    # 14. Ratchet violation (--max-noise-pct > 5.0 or NaN) -> must fail closed.
    errs_r1, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=6.0, vfs=vfs)
    errs_r2, _ = compare_results_dirs(base_dir, cand_dir, max_noise_pct=float("nan"), vfs=vfs)
    if not any("Ratchet violation" in e for e in errs_r1) or not any("Ratchet violation" in e for e in errs_r2):
        print("SELF-TEST FAIL [11 ratchet lock]: did not reject", file=sys.stderr)
        return 1

    print(
        "SELF-TEST PASS: all 16 in-memory fail-closed checks verified "
        "(D4GK-P0-01 full-matrix/no-skip/no-delete, D4GK-P0-02 >=1.00x incumbent & no self-match, "
        "D4GK-P0-03 L10->L99 0.70x cliff, D4GK-P1-01 geometry/completeness, "
        "D4GK-P1-02 strict <=5% latency, D4GK-P1-03 #if-0/0X11BU-in-.h/zero-SHA, "
        "-6% goodput, 0%-tol 4k_cut & vtc_detect, >5% ratchet lock)."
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
                f"PERF-GATE PASS: 29/29 canonical Lynx Arena contenders + incumbents verified across all 5 axes, "
                f"{n_cells} matched OK summary cells within <= {args.max_noise_pct:.2f}% strict throughput/latency noise "
                "and 0.00% I/O, KAT, zero-alloc, tail-cliff, and VTC integrity tolerance."
            )

    if not ran_any:
        ap.print_help(sys.stderr)
        return 2

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
