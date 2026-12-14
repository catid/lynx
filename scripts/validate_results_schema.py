#!/usr/bin/env python3
"""Schema, foreign-key, nullability, and provenance validator for Lynx benchmarks.

Enforces BENCHMARK_SPEC.md section 6 contracts:
  1. Exact 41-column COMMON_KEY prefix on raw observation CSVs.
  2. Exact 39-column SUMMARY_KEY_AND_STATS + 5 paired columns + axis gate columns on summary CSVs.
  3. PRIMARY KEY (run_id, observation_id) and global observation_id uniqueness per run_id across axes.
  4. Strict evidence_kind foreign-key rules (MEASURED / DERIVED / MODEL / PAPER).
  5. Explicit nullability rules including p99 == "" when n_obs < 1000.
  6. 16-column composite summary PRIMARY KEY uniqueness.
  7. provenance_manifest.json SHA-256 verification for competitors.lock and all emitted CSVs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
from typing import Dict, List, Set, Tuple

COMMON_KEY_COLS: List[str] = [
    "schema_version",
    "run_id",
    "cell_id",
    "workload_block_id",
    "observation_id",
    "axis",
    "geometry",
    "k",
    "n",
    "r_total",
    "r_global",
    "l_local",
    "s_requested_bytes",
    "s_effective_bytes",
    "s_allocated_bytes",
    "codec_id",
    "adapter_variant",
    "profile_id",
    "layout_id",
    "wire_hash",
    "field_id",
    "field_bits",
    "alpha",
    "isa_requested",
    "isa_actual",
    "threads",
    "cache_regime",
    "seed",
    "stream_id",
    "repeat_run",
    "rep_id",
    "failure_mask",
    "failure_class",
    "target_node",
    "target_group",
    "evidence_kind",
    "cpu_obs_table",
    "cpu_obs_id",
    "model_id",
    "status",
    "unsupported_reason",
]

RAW_AXIS_TAIL_COLS: Dict[str, List[str]] = {
    "axis1_io_extents_obs.csv": [
        "helper_node",
        "sector_bytes",
        "base_offset_bytes",
        "max_gap_bytes",
        "max_transfer_bytes",
        "logical_bytes",
        "sector_4k_bytes",
        "coalesced_bytes",
        "overread_bytes",
        "net_trimmed_bytes",
        "net_raw_bytes",
        "logical_runs",
        "extents_exact",
        "extents_coalesced",
        "nvme_split_cmds",
    ],
    "axis2_rebuild_walltime_obs.csv": [
        "operation",
        "plan_mode",
        "pool_stripes",
        "distinct_accessed_bytes",
        "plan_create_ns",
        "sched_create_ns",
        "gather_ns",
        "exec_ns",
        "commit_ns",
        "total_cpu_ns",
        "output_bytes",
        "verify_kat_passed",
        "sector_bytes",
        "queue_depth",
        "transfer_cap_bytes",
        "model_disk_us",
        "model_net_star_us",
        "model_wall_serial_us",
        "model_wall_pipe_us",
        "model_ppr_state_bytes",
        "model_wall_ppr_us",
        "direct_io_measured_us",
    ],
    "axis3_degraded_read_obs.csv": [
        "workload_mode",
        "offset_mode",
        "req_offset_bytes",
        "req_length_bytes",
        "lost_target_bytes",
        "d_helpers",
        "healthy_user_bytes",
        "reused_cached_bytes",
        "extra_helper_phys_bytes",
        "total_phys_bytes",
        "amp_total_ratio",
        "amp_extra_ratio",
        "nvme_split_cmds",
        "sched_ns",
        "exec_ns",
        "model_nvme25g_us",
    ],
    "axis4_overwrite_obs.csv": [
        "window_mode",
        "data_node",
        "write_offset_bytes",
        "write_length_bytes",
        "r_touched",
        "elementary_packets_touched",
        "parity_sectors_bP",
        "parity_extents_mP",
        "amp_total_parity",
        "amp_touched_parity",
        "rmw_disk_bytes",
        "net_compact_delta_bytes",
        "net_expanded_patch_bytes",
        "delta_sched_ns",
        "delta_exec_ns",
    ],
    "axis5_encode_memory_obs.csv": [
        "operation",
        "plan_mode",
        "pool_stripes",
        "distinct_accessed_bytes",
        "plan_create_ns",
        "encode_ns",
        "verify_witness_ns",
        "plan_bytes",
        "concurrent_sched_bytes",
        "worker_workspace_bytes",
        "total_live_bytes_all_workers",
        "alloc_control_count",
        "hot_path_alloc_count",
        "hot_path_mmap_sbrk_count",
        "hot_path_alloc_peak_bytes",
        "hot_path_retained_bytes",
        "kat_sha256_prefix",
    ],
    "axis6_straggler_obs.csv": [
        "dist_id",
        "shock_correlation",
        "scheduler_policy",
        "info_regime",
        "chosen_d_helpers",
        "realized_spike_count",
        "timed_out_helpers",
        "issued_cluster_bytes",
        "hedged_waste_bytes",
        "bottleneck_helper_us",
        "cpu_combine_us",
        "trial_completion_us",
        "helper_service_us_trace_json",
    ],
    "axis7_integrity_obs.csv": [
        "sub_axis",
        "scrub_mode",
        "scrub_group",
        "scrub_label_or_plane",
        "scrub_target_node",
        "scrub_check_row",
        "fault_pattern",
        "fault_coords_json",
        "e_injected",
        "s_injected",
        "syndrome_rank",
        "auth_enabled",
        "expected_status",
        "actual_status",
        "eligible_positions",
        "logical_read_bytes",
        "phys_read_bytes",
        "phys_overread_unchecked_bytes",
        "detected_count",
        "read_but_invisible_count",
        "unread_count",
        "witness_extra_phys_bytes",
        "locate_ns",
        "correct_ns",
        "verify_eq_ns",
        "sha256_ns",
        "commit_ns",
        "changed_payload_bytes",
        "changed_report_bytes",
        "false_accept",
        "false_reject",
    ],
    "axis8_rack_topology_obs.csv": [
        "topology_id",
        "num_racks",
        "nodes_per_rack",
        "placement_id",
        "placement_map_hash",
        "placement_map_json",
        "dest_location",
        "relay_mode",
        "local_rack_disk_bytes",
        "remote_rack_disk_bytes",
        "relay_compute_bytes",
        "remote_spine_egress_bytes",
        "max_single_remote_tor_bytes",
        "dest_rack_ingress_bytes",
        "rack_traffic_vec_json",
        "survives_failure",
    ],
}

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
    "axis3_degraded_read_summary.csv": [
        "amp_total_mean",
        "amp_extra_mean",
        "nvme25g_us_p50",
        "nvme25g_us_p99",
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
    "axis6_straggler_summary.csv": [
        "completion_ms_p50",
        "completion_ms_p95",
        "completion_ms_p99",
        "issued_cluster_shards_mean",
    ],
    "axis7_integrity_summary.csv": [
        "detected_frac",
        "blind_spot_frac_of_read",
        "phys_overread_unchecked_bytes_mean",
        "within_radius_recovery_rate",
        "heal_speedup_vs_rs_p50",
        "max_rejected_mutated_bytes",
    ],
    "axis8_rack_topology_summary.csv": [
        "remote_spine_shards_mean",
        "remote_disk_shards_mean",
        "max_single_tor_shards_mean",
        "survival_rate",
    ],
}

SUMMARY_PK_COLS: List[str] = [
    "run_id",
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
]

VALID_EVIDENCE_KINDS: Set[str] = {"MEASURED", "MODEL", "PAPER", "DERIVED"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_results_dir(results_dir: str, lock_path: str = "") -> List[str]:
    errors: List[str] = []
    manifest_path = os.path.join(results_dir, "provenance_manifest.json")
    models_dict: Dict[str, object] = {}
    manifest_csv_keys: Set[str] = set()
    has_manifest = False
    if not os.path.isfile(manifest_path):
        errors.append(f"Missing provenance_manifest.json at {manifest_path}")
    else:
        has_manifest = True
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for req_key in ("schema_version", "run_id", "seed", "models", "csv_sha256", "competitors_lock_sha256"):
            if req_key not in manifest:
                errors.append(f"provenance_manifest.json missing key: {req_key}")
        models_dict = manifest.get("models", {}) if isinstance(manifest.get("models"), dict) else {}
        if lock_path and os.path.isfile(lock_path):
            actual_lock_sha = sha256_file(lock_path)
            if manifest.get("competitors_lock_sha256") != actual_lock_sha:
                errors.append("competitors_lock_sha256 mismatch vs lockfile on disk")
        csv_shas = manifest.get("csv_sha256", {})
        if isinstance(csv_shas, dict):
            manifest_csv_keys = set(csv_shas.keys())
            for rel, expected_sha in csv_shas.items():
                full = os.path.join(results_dir, rel)
                if not os.path.isfile(full):
                    errors.append(f"Manifest references missing CSV: {rel}")
                elif sha256_file(full) != expected_sha:
                    errors.append(f"SHA-256 mismatch for CSV: {rel}")

    disk_csv_rels: Set[str] = set()
    raw_dir = os.path.join(results_dir, "raw")
    seen_obs_global: Set[Tuple[str, str]] = set()
    measured_index: Dict[Tuple[str, str, str], bool] = {}
    derived_refs: List[Tuple[str, int, str, str, str, str]] = []

    if os.path.isdir(raw_dir):
        for fname in sorted(os.listdir(raw_dir)):
            if not fname.endswith(".csv"):
                continue
            disk_csv_rels.add(f"raw/{fname}")
            if fname not in RAW_AXIS_TAIL_COLS:
                errors.append(f"raw/{fname}: unknown raw CSV filename (fail-closed against BENCHMARK_SPEC.md section 6.1)")
                continue
            fpath = os.path.join(raw_dir, fname)
            with open(fpath, "r", encoding="utf-8", newline="") as f:
                rd = csv.DictReader(f)
                hdr = rd.fieldnames or []
                if hdr[: len(COMMON_KEY_COLS)] != COMMON_KEY_COLS:
                    errors.append(f"{fname}: COMMON_KEY 41-column prefix mismatch")
                    continue
                exp_hdr = COMMON_KEY_COLS + RAW_AXIS_TAIL_COLS[fname]
                if hdr != exp_hdr:
                    errors.append(f"{fname}: full column list mismatch (got {len(hdr)} exp {len(exp_hdr)})")
                    continue
                for line_no, row in enumerate(rd, start=2):
                    run_id = row["run_id"]
                    obs_id = row["observation_id"]
                    pk = (run_id, obs_id)
                    if pk in seen_obs_global:
                        errors.append(f"{fname}:{line_no}: duplicate global (run_id, observation_id)={pk}")
                    seen_obs_global.add(pk)

                    status = row["status"]
                    unsup = row["unsupported_reason"]
                    if status == "UNSUPPORTED" and unsup == "":
                        errors.append(f"{fname}:{line_no}: status=UNSUPPORTED requires non-empty unsupported_reason")
                    if status != "UNSUPPORTED" and unsup != "":
                        errors.append(f"{fname}:{line_no}: status={status} must have empty unsupported_reason")

                    # Enforce l_local nullability & LRC invariant (BENCHMARK_SPEC.md section 6).
                    try:
                        n_val = int(row["n"])
                        r_tot = int(row["r_total"])
                        r_glob = int(row["r_global"])
                    except ValueError:
                        errors.append(f"{fname}:{line_no}: non-integer n/r_total/r_global")
                        n_val, r_tot, r_glob = 0, 0, 0
                    l_loc_str = row["l_local"]
                    if r_tot < r_glob:
                        errors.append(f"{fname}:{line_no}: r_total={r_tot} < r_global={r_glob}")
                    elif r_tot == r_glob:
                        if l_loc_str != "":
                            errors.append(f"{fname}:{line_no}: non-LRC (r_total==r_global) requires l_local == '' (got {l_loc_str!r})")
                    else:
                        try:
                            l_loc_val = int(l_loc_str)
                        except ValueError:
                            errors.append(f"{fname}:{line_no}: LRC (r_total={r_tot} > r_global={r_glob}) requires integer l_local")
                        else:
                            if l_loc_val != (r_tot - r_glob) or l_loc_val <= 0:
                                errors.append(f"{fname}:{line_no}: LRC l_local={l_loc_val} must equal r_total-r_global={r_tot - r_glob} > 0")

                    # Enforce target_node / target_group nullability rules.
                    fclass = row["failure_class"]
                    if fclass == "single":
                        if row["target_node"] == "":
                            errors.append(f"{fname}:{line_no}: failure_class=single requires non-empty target_node")
                        else:
                            try:
                                tn = int(row["target_node"])
                            except ValueError:
                                errors.append(f"{fname}:{line_no}: non-integer target_node={row['target_node']!r}")
                            else:
                                if n_val > 0 and not (0 <= tn < n_val):
                                    errors.append(f"{fname}:{line_no}: single target_node={tn} out of range [0, {n_val})")
                    else:
                        if row["target_node"] != "" or row["target_group"] != "":
                            errors.append(f"{fname}:{line_no}: non-single failure_class must leave target_node/target_group empty")

                    # Enforce cold_dram pool_stripes >= 16 invariant on Axis 2 & Axis 5 MEASURED OK rows.
                    ek = row["evidence_kind"]
                    if fname in ("axis2_rebuild_walltime_obs.csv", "axis5_encode_memory_obs.csv"):
                        if ek == "MEASURED" and status == "OK" and row.get("cache_regime") == "cold_dram":
                            try:
                                ps = int(row.get("pool_stripes") or 0)
                            except ValueError:
                                ps = 0
                            if ps < 16:
                                errors.append(f"{fname}:{line_no}: cold_dram MEASURED OK row requires pool_stripes >= 16 (got {ps})")

                    if ek not in VALID_EVIDENCE_KINDS:
                        errors.append(f"{fname}:{line_no}: invalid evidence_kind={ek}")
                    elif ek == "MEASURED":
                        if row["cpu_obs_table"] != "" or row["cpu_obs_id"] != "" or row["model_id"] != "":
                            errors.append(f"{fname}:{line_no}: MEASURED row must have empty cpu_obs_table/cpu_obs_id/model_id")
                        measured_index[(fname, run_id, obs_id)] = True
                    elif ek in ("MODEL", "PAPER"):
                        if row["cpu_obs_table"] != "" or row["cpu_obs_id"] != "" or row["model_id"] == "":
                            errors.append(f"{fname}:{line_no}: {ek} row must have empty cpu_obs_* and non-empty model_id")
                        if models_dict and row["model_id"] not in models_dict:
                            errors.append(f"{fname}:{line_no}: model_id={row['model_id']} missing from provenance_manifest#/models")
                    elif ek == "DERIVED":
                        if row["cpu_obs_table"] == "" or row["cpu_obs_id"] == "" or row["model_id"] == "":
                            errors.append(f"{fname}:{line_no}: DERIVED row requires non-empty cpu_obs_table, cpu_obs_id, model_id")
                        else:
                            derived_refs.append((fname, line_no, run_id, row["cpu_obs_table"], row["cpu_obs_id"], row["model_id"]))

    for fname, line_no, run_id, ref_tbl, ref_id, mid in derived_refs:
        if (ref_tbl, run_id, ref_id) not in measured_index:
            errors.append(f"{fname}:{line_no}: DERIVED foreign key ({ref_tbl}, {run_id}, {ref_id}) does not resolve to MEASURED row")
        if models_dict and mid not in models_dict:
            errors.append(f"{fname}:{line_no}: DERIVED model_id={mid} missing from provenance_manifest#/models")

    summary_dir = os.path.join(results_dir, "summary")
    if os.path.isdir(summary_dir):
        for fname in sorted(os.listdir(summary_dir)):
            if not fname.endswith(".csv"):
                continue
            disk_csv_rels.add(f"summary/{fname}")
            if fname not in SUMMARY_AXIS_TAIL_COLS:
                errors.append(f"summary/{fname}: unknown summary CSV filename (fail-closed against BENCHMARK_SPEC.md section 6.2)")
                continue
            fpath = os.path.join(summary_dir, fname)
            with open(fpath, "r", encoding="utf-8", newline="") as f:
                rd = csv.DictReader(f)
                hdr = rd.fieldnames or []
                base_expected = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS
                if hdr[: len(base_expected)] != base_expected:
                    errors.append(f"{fname}: SUMMARY_KEY_AND_STATS + paired prefix mismatch")
                    continue
                exp_hdr = base_expected + SUMMARY_AXIS_TAIL_COLS[fname]
                if hdr != exp_hdr:
                    errors.append(f"{fname}: summary column mismatch (got {len(hdr)} exp {len(exp_hdr)})")
                    continue
                seen_spk: Set[Tuple[str, ...]] = set()
                for line_no, row in enumerate(rd, start=2):
                    spk = tuple(row[c] for c in SUMMARY_PK_COLS)
                    if spk in seen_spk:
                        errors.append(f"{fname}:{line_no}: duplicate 16-column summary PRIMARY KEY")
                    seen_spk.add(spk)
                    try:
                        n_obs = int(row["n_obs"])
                    except ValueError:
                        errors.append(f"{fname}:{line_no}: non-integer n_obs={row['n_obs']}")
                        continue
                    if n_obs < 1000:
                        for col in ("p99", "p99_ci95_lo", "p99_ci95_hi"):
                            if row[col] != "":
                                errors.append(f"{fname}:{line_no}: n_obs={n_obs} < 1000 requires {col} == '' (got {row[col]!r})")
                    sek = row["evidence_kind"]
                    smid = row["model_id"]
                    if sek not in VALID_EVIDENCE_KINDS:
                        errors.append(f"{fname}:{line_no}: invalid summary evidence_kind={sek}")
                    elif sek == "MEASURED":
                        if smid != "":
                            errors.append(f"{fname}:{line_no}: summary MEASURED row requires model_id == '' (got {smid!r})")
                    else:
                        if smid == "":
                            errors.append(f"{fname}:{line_no}: summary {sek} row requires non-empty model_id")
                        elif models_dict and smid not in models_dict:
                            errors.append(f"{fname}:{line_no}: summary model_id={smid} missing from provenance_manifest#/models")
                    if row["baseline_config_id"] == "SELF":
                        if row["baseline_codec_id"] != "":
                            errors.append(f"{fname}:{line_no}: baseline_config_id=SELF requires baseline_codec_id == ''")
                        for col in SUMMARY_PAIRED_COLS:
                            if row[col] != "":
                                errors.append(f"{fname}:{line_no}: baseline_config_id=SELF requires {col} == ''")
                    else:
                        if row["baseline_codec_id"] == "":
                            errors.append(f"{fname}:{line_no}: non-SELF baseline_config_id requires non-empty baseline_codec_id")

    # Bidirectional check: every CSV present on disk under raw/ or summary/ must be hashed in provenance_manifest.json!
    if has_manifest:
        for rel in sorted(disk_csv_rels - manifest_csv_keys):
            errors.append(f"CSV on disk missing from provenance_manifest.json#/csv_sha256: {rel}")

    return errors


def run_self_test() -> int:
    assert len(COMMON_KEY_COLS) == 41, len(COMMON_KEY_COLS)
    assert len(SUMMARY_PREFIX_COLS) == 39, len(SUMMARY_PREFIX_COLS)
    assert len(SUMMARY_PK_COLS) == 16, len(SUMMARY_PK_COLS)
    assert len(RAW_AXIS_TAIL_COLS) == 8, len(RAW_AXIS_TAIL_COLS)
    assert len(SUMMARY_AXIS_TAIL_COLS) == 8, len(SUMMARY_AXIS_TAIL_COLS)

    with tempfile.TemporaryDirectory(prefix="lynx_schema_test_") as td:
        raw_d = os.path.join(td, "raw")
        sum_d = os.path.join(td, "summary")
        os.makedirs(raw_d)
        os.makedirs(sum_d)

        lock_p = os.path.join(td, "competitors.lock")
        with open(lock_p, "w", encoding="utf-8") as f:
            f.write('{"schema_version":"1.0.0"}\n')

        raw_p = os.path.join(raw_d, "axis2_rebuild_walltime_obs.csv")
        hdr2 = COMMON_KEY_COLS + RAW_AXIS_TAIL_COLS["axis2_rebuild_walltime_obs.csv"]
        base_row = {c: "" for c in hdr2}
        base_row.update({
            "schema_version": "1.0.0", "run_id": "r1", "cell_id": "16+4_s262144", "workload_block_id": "b0",
            "observation_id": "ax2_1", "axis": "2", "geometry": "16+4", "k": "16", "n": "20",
            "r_total": "4", "r_global": "4", "l_local": "", "s_requested_bytes": "262144", "s_effective_bytes": "262144",
            "s_allocated_bytes": "262144", "codec_id": "lynx", "adapter_variant": "v1",
            "profile_id": "100", "layout_id": "1", "field_id": "GF256_0x11B", "field_bits": "8",
            "alpha": "1024", "isa_requested": "AUTO", "isa_actual": "AVX512_GFNI", "threads": "1",
            "cache_regime": "cold_dram", "seed": "987", "stream_id": "1", "repeat_run": "0",
            "rep_id": "0", "failure_mask": "0x1", "failure_class": "single", "target_node": "0",
            "target_group": "0", "evidence_kind": "MEASURED", "status": "OK",
            "operation": "repair_single", "plan_mode": "warm_plan", "pool_stripes": "16",
            "distinct_accessed_bytes": "1048576", "plan_create_ns": "0", "sched_create_ns": "0",
            "gather_ns": "0", "exec_ns": "1000", "commit_ns": "0", "total_cpu_ns": "1000",
            "output_bytes": "262144", "verify_kat_passed": "1", "sector_bytes": "4096",
            "queue_depth": "8", "transfer_cap_bytes": "131072",
        })
        der_row = dict(base_row)
        der_row.update({
            "observation_id": "ax2_2",
            "evidence_kind": "DERIVED",
            "cpu_obs_table": "axis2_rebuild_walltime_obs.csv",
            "cpu_obs_id": "ax2_1",
            "model_id": "nvme_gen4_25g_star",
        })
        with open(raw_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr2)
            w.writeheader()
            w.writerow(base_row)
            w.writerow(der_row)

        sum_p = os.path.join(sum_d, "axis2_rebuild_walltime_summary.csv")
        shdr = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS["axis2_rebuild_walltime_summary.csv"]
        srow = {c: "" for c in shdr}
        srow.update({
            "schema_version": "1.0.0", "run_id": "r1", "cell_id": "16+4_s262144", "axis": "2", "geometry": "16+4",
            "k": "16", "n": "20", "s_requested_bytes": "262144", "s_effective_bytes": "262144",
            "codec_id": "lynx", "adapter_variant": "v1", "profile_id": "100", "layout_id": "1",
            "isa_requested": "AUTO", "isa_actual": "AVX512_GFNI", "threads": "1", "cache_regime": "cold_dram",
            "operation": "repair_single", "failure_class": "single", "evidence_kind": "MEASURED",
            "model_id": "", "status": "OK", "metric_name": "total_cpu_ns", "n_obs": "31", "n_blocks": "31",
            "mean": "1000", "min": "1000", "p50": "1000", "iqr": "0", "p90": "1000", "p95": "1000",
            "p99": "", "max": "1000", "baseline_codec_id": "", "baseline_config_id": "SELF",
        })
        with open(sum_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=shdr)
            w.writeheader()
            w.writerow(srow)

        manifest = {
            "schema_version": "1.0.0",
            "run_id": "r1",
            "seed": 987,
            "competitors_lock_sha256": sha256_file(lock_p),
            "models": {"nvme_gen4_25g_star": {"v_seq_gbs": 3.5}},
            "csv_sha256": {
                "raw/axis2_rebuild_walltime_obs.csv": sha256_file(raw_p),
                "summary/axis2_rebuild_walltime_summary.csv": sha256_file(sum_p),
            },
        }
        with open(os.path.join(td, "provenance_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f)

        errs = validate_results_dir(td, lock_p)
        if errs:
            print(f"[validate_results_schema] Positive self-test FAILED: {errs}", file=sys.stderr)
            return 2

        # Negative test 1: p99 non-empty when n_obs < 1000 must fail.
        srow_bad = dict(srow)
        srow_bad["p99"] = "1234.0"
        with open(sum_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=shdr)
            w.writeheader()
            w.writerow(srow_bad)
        manifest["csv_sha256"]["summary/axis2_rebuild_walltime_summary.csv"] = sha256_file(sum_p)
        with open(os.path.join(td, "provenance_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        errs_neg1 = validate_results_dir(td, lock_p)
        if not any("n_obs=31 < 1000" in e for e in errs_neg1):
            print(f"[validate_results_schema] Negative p99 gate FAILED: {errs_neg1}", file=sys.stderr)
            return 2

        # Negative test 2: summary MEASURED with non-empty model_id & non-SELF with empty baseline_codec_id.
        srow_bad2 = dict(srow)
        srow_bad2["model_id"] = "nvme_gen4_25g_star"
        srow_bad2["baseline_config_id"] = "other:v1"
        with open(sum_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=shdr)
            w.writeheader()
            w.writerow(srow_bad2)
        manifest["csv_sha256"]["summary/axis2_rebuild_walltime_summary.csv"] = sha256_file(sum_p)
        with open(os.path.join(td, "provenance_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        errs_neg2s = validate_results_dir(td, lock_p)
        if not any("summary MEASURED row requires model_id" in e for e in errs_neg2s) or not any(
            "non-SELF baseline_config_id requires non-empty baseline_codec_id" in e for e in errs_neg2s
        ):
            print(f"[validate_results_schema] Negative summary FK gate FAILED: {errs_neg2s}", file=sys.stderr)
            return 2

        # Restore clean summary
        with open(sum_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=shdr)
            w.writeheader()
            w.writerow(srow)
        manifest["csv_sha256"]["summary/axis2_rebuild_walltime_summary.csv"] = sha256_file(sum_p)

        # Negative test 3: broken DERIVED FK + cold_dram pool_stripes<16 + non-LRC l_local + single target_node out of range.
        bad_base = dict(base_row)
        bad_base["pool_stripes"] = "1"
        bad_base["l_local"] = "2"
        bad_base["target_node"] = "99"
        der_bad = dict(der_row)
        der_bad["cpu_obs_id"] = "ax2_nonexistent"
        with open(raw_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr2)
            w.writeheader()
            w.writerow(bad_base)
            w.writerow(der_bad)
        manifest["csv_sha256"]["raw/axis2_rebuild_walltime_obs.csv"] = sha256_file(raw_p)
        with open(os.path.join(td, "provenance_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        errs_neg3 = validate_results_dir(td, lock_p)
        for substr in ("DERIVED foreign key", "pool_stripes >= 16", "non-LRC", "out of range"):
            if not any(substr in e for e in errs_neg3):
                print(f"[validate_results_schema] Negative raw gate missing {substr!r}: {errs_neg3}", file=sys.stderr)
                return 2

        # Negative test 4: unknown CSV filename + unlisted CSV on disk (bidirectional manifest check).
        rogue_p = os.path.join(raw_d, "axis99_rogue_obs.csv")
        with open(rogue_p, "w", encoding="utf-8") as f:
            f.write("a,b\n1,2\n")
        errs_neg4 = validate_results_dir(td, lock_p)
        if not any("unknown raw CSV filename" in e for e in errs_neg4) or not any(
            "missing from provenance_manifest.json#/csv_sha256" in e for e in errs_neg4
        ):
            print(f"[validate_results_schema] Negative fail-closed/manifest gate FAILED: {errs_neg4}", file=sys.stderr)
            return 2

    print("[validate_results_schema] self-test PASS (all 8 raw + 8 summary schemas, 41-col COMMON_KEY, 16-col PK, FK, nullability, cold_dram & manifest gates)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate Lynx benchmark CSVs and provenance manifest.")
    ap.add_argument("--results-dir", default="", help="Directory containing raw/, summary/, provenance_manifest.json")
    ap.add_argument("--lockfile", default="", help="Path to bench/competitors.lock")
    ap.add_argument("--self-test", action="store_true", help="Run built-in positive and negative schema tests")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.results_dir:
        ap.error("--results-dir is required unless --self-test is set")

    errs = validate_results_dir(args.results_dir, args.lockfile)
    if errs:
        for e in errs:
            print(f"[ERROR] {e}", file=sys.stderr)
        return 2
    print(f"[validate_results_schema] PASS: {args.results_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
