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
import math
import os
import sys
import tempfile
from typing import Dict, List, Optional, Set, Tuple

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
VALID_STATUSES: Set[str] = {"OK", "UNSUPPORTED", "SKIPPED", "ERROR"}

LYNX_ALLOC_WRAP_BINS: Set[str] = {"lynx_bench_harness", "bench_adapter_lynx"}

EXPECTED_WRAPPED_SYMBOLS: Set[str] = {
    "malloc", "calloc", "realloc", "reallocarray", "free",
    "posix_memalign", "aligned_alloc", "memalign", "valloc", "pvalloc",
    "_Znwm", "_Znam", "_ZnwmSt11align_val_t", "_ZnamSt11align_val_t",
    "_ZnwmRKSt9nothrow_t", "_ZnamRKSt9nothrow_t",
    "_ZnwmSt11align_val_tRKSt9nothrow_t", "_ZnamSt11align_val_tRKSt9nothrow_t",
    "mmap", "munmap", "mremap", "brk", "sbrk",
}

RAW_BINARY_FLAG_COLS: Set[str] = {
    "verify_kat_passed",
    "auth_enabled",
    "survives_failure",
}

SUMMARY_UNIT_FRAC_COLS: Set[str] = {
    "detected_frac",
    "blind_spot_frac_of_read",
    "within_radius_recovery_rate",
    "survival_rate",
}

ALLOC_AUDIT_COLS: Tuple[str, ...] = (
    "alloc_control_count",
    "hot_path_alloc_count",
    "hot_path_mmap_sbrk_count",
    "hot_path_alloc_peak_bytes",
    "hot_path_retained_bytes",
)

RAW_AXIS_NUMBER: Dict[str, int] = {
    "axis1_io_extents_obs.csv": 1,
    "axis2_rebuild_walltime_obs.csv": 2,
    "axis3_degraded_read_obs.csv": 3,
    "axis4_overwrite_obs.csv": 4,
    "axis5_encode_memory_obs.csv": 5,
    "axis6_straggler_obs.csv": 6,
    "axis7_integrity_obs.csv": 7,
    "axis8_rack_topology_obs.csv": 8,
}

SUMMARY_AXIS_NUMBER: Dict[str, int] = {
    "axis1_io_extents_summary.csv": 1,
    "axis2_rebuild_walltime_summary.csv": 2,
    "axis3_degraded_read_summary.csv": 3,
    "axis4_overwrite_summary.csv": 4,
    "axis5_encode_memory_summary.csv": 5,
    "axis6_straggler_summary.csv": 6,
    "axis7_integrity_summary.csv": 7,
    "axis8_rack_topology_summary.csv": 8,
}

STANDARD_10_CSVS: Set[str] = {
    "raw/axis1_io_extents_obs.csv",
    "raw/axis2_rebuild_walltime_obs.csv",
    "raw/axis4_overwrite_obs.csv",
    "raw/axis5_encode_memory_obs.csv",
    "raw/axis7_integrity_obs.csv",
    "summary/axis1_io_extents_summary.csv",
    "summary/axis2_rebuild_walltime_summary.csv",
    "summary/axis4_overwrite_summary.csv",
    "summary/axis5_encode_memory_summary.csv",
    "summary/axis7_integrity_summary.csv",
}

RAW_NONNEG_INT_COLS: Set[str] = {
    # Axis 1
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
    # Axis 2
    "pool_stripes",
    "distinct_accessed_bytes",
    "output_bytes",
    "verify_kat_passed",
    "queue_depth",
    "transfer_cap_bytes",
    "model_ppr_state_bytes",
    # Axis 3
    "req_offset_bytes",
    "req_length_bytes",
    "lost_target_bytes",
    "d_helpers",
    "healthy_user_bytes",
    "reused_cached_bytes",
    "extra_helper_phys_bytes",
    "total_phys_bytes",
    # Axis 4
    "data_node",
    "write_offset_bytes",
    "write_length_bytes",
    "r_touched",
    "elementary_packets_touched",
    "parity_sectors_bP",
    "parity_extents_mP",
    "rmw_disk_bytes",
    "net_compact_delta_bytes",
    "net_expanded_patch_bytes",
    # Axis 5 (ALLOC_AUDIT_COLS validated separately via strict all-or-none rule)
    "plan_bytes",
    "concurrent_sched_bytes",
    "worker_workspace_bytes",
    "total_live_bytes_all_workers",
    # Axis 6
    "chosen_d_helpers",
    "realized_spike_count",
    "timed_out_helpers",
    "issued_cluster_bytes",
    "hedged_waste_bytes",
    # Axis 7
    "e_injected",
    "s_injected",
    "syndrome_rank",
    "auth_enabled",
    "eligible_positions",
    "logical_read_bytes",
    "phys_read_bytes",
    "phys_overread_unchecked_bytes",
    "detected_count",
    "read_but_invisible_count",
    "unread_count",
    "witness_extra_phys_bytes",
    "changed_payload_bytes",
    "changed_report_bytes",
    "false_accept",
    "false_reject",
    # Axis 8
    "num_racks",
    "nodes_per_rack",
    "local_rack_disk_bytes",
    "remote_rack_disk_bytes",
    "relay_compute_bytes",
    "remote_spine_egress_bytes",
    "max_single_remote_tor_bytes",
    "dest_rack_ingress_bytes",
    "survives_failure",
}

RAW_FLOAT_COLS: Set[str] = {
    # Axis 2 timings & models
    "plan_create_ns",
    "sched_create_ns",
    "gather_ns",
    "exec_ns",
    "commit_ns",
    "total_cpu_ns",
    "model_disk_us",
    "model_net_star_us",
    "model_wall_serial_us",
    "model_wall_pipe_us",
    "model_wall_ppr_us",
    "direct_io_measured_us",
    # Axis 3
    "amp_total_ratio",
    "amp_extra_ratio",
    "sched_ns",
    "model_nvme25g_us",
    # Axis 4
    "amp_total_parity",
    "amp_touched_parity",
    "delta_sched_ns",
    "delta_exec_ns",
    # Axis 5
    "encode_ns",
    "verify_witness_ns",
    # Axis 6
    "bottleneck_helper_us",
    "cpu_combine_us",
    "trial_completion_us",
    # Axis 7
    "locate_ns",
    "correct_ns",
    "verify_eq_ns",
    "sha256_ns",
}

SUMMARY_NONNEG_INT_COLS: Set[str] = {
    "max_helper_extents_p50",
    "max_helper_extents_max",
    "kat_pass_count",
    "kat_total_count",
    "hot_path_alloc_max",
    "hot_path_mmap_sbrk_max",
    "peak_live_bytes",
    "max_rejected_mutated_bytes",
}

SUMMARY_FLOAT_COLS: Set[str] = {
    # Prefix statistics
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
    # Exact SUMMARY_PAIRED_COLS names
    "paired_ratio_of_medians",
    "paired_median_of_block_ratios",
    "paired_speedup_ci95_lo",
    "paired_speedup_ci95_hi",
    "holm_adj_p_value",
    # Axis 1
    "phys_4k_cut_req_ratio_of_means",
    "phys_4k_cut_eff_ratio_of_means",
    "phys_4k_cut_worst_target",
    "phys_4k_cut_mean_of_ratios",
    "logical_cut_ratio_of_means",
    # Axis 2
    "cpu_goodput_target_gbs_p50",
    "net_10g_star_ms_p50",
    "net_25g_star_ms_p50",
    "net_100g_star_ms_p50",
    "nvme_gen4_25g_pipe_ms_p50",
    "nvme_gen5_100g_pipe_ms_p50",
    "ppr_full_25g_ms_p50",
    # Axis 3
    "amp_total_mean",
    "amp_extra_mean",
    "nvme25g_us_p50",
    "nvme25g_us_p99",
    # Axis 4
    "parity_sectors_bP_mean",
    "parity_sectors_bP_max",
    "amp_total_parity_mean",
    "amp_touched_parity_mean",
    "delta_goodput_gbs_p50",
    # Axis 5
    "encode_goodput_gbs_p50",
    "encode_pct_of_scalar_rs",
    "verify_after_encode_overhead_pct",
    # Axis 6
    "completion_ms_p50",
    "completion_ms_p95",
    "completion_ms_p99",
    "issued_cluster_shards_mean",
    # Axis 7
    "detected_frac",
    "blind_spot_frac_of_read",
    "phys_overread_unchecked_bytes_mean",
    "within_radius_recovery_rate",
    "heal_speedup_vs_rs_p50",
    # Axis 8
    "remote_spine_shards_mean",
    "remote_disk_shards_mean",
    "max_single_tor_shards_mean",
    "survival_rate",
}

SUMMARY_SIGNED_FLOAT_COLS: Set[str] = {
    "verify_after_encode_overhead_pct",
}


def _reject_nonfinite_json(tok: str) -> None:
    raise ValueError(f"Non-finite JSON constant rejected: {tok}")


def _parse_finite_float(s: str) -> float:
    fv = float(s)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite JSON float rejected: {s!r}")
    return fv


def _check_finite_float_str(val: str, nonneg: bool = False) -> bool:
    if val == "":
        return True
    try:
        fv = float(val)
    except ValueError:
        return False
    if not math.isfinite(fv):
        return False
    if nonneg and fv < 0.0:
        return False
    return True


def _check_nonneg_int_str(val: str) -> bool:
    if val == "":
        return True
    return val.isascii() and val.isdigit()


def axis7_forged_reject_ns_opt(row: Dict[str, str]) -> Optional[float]:
    """Return max(correct_ns, sha256_ns) as a finite nonneg float, or None if both are empty/invalid."""
    c_str = row.get("correct_ns", "")
    s_str = row.get("sha256_ns", "")
    vals: List[float] = []
    for raw_v in (c_str, s_str):
        if raw_v != "":
            if not _check_finite_float_str(raw_v, nonneg=True):
                return None
            vals.append(float(raw_v))
    if not vals:
        return None
    return max(vals)


def axis7_row_errors(row: Dict[str, str]) -> List[str]:
    """Shared strict Axis 7 integrity predicate used identically by validator, CSV summary, and JSON diagnostics."""
    errs: List[str] = []
    exp_st = row.get("expected_status", "")
    act_st = row.get("actual_status", "")
    if not exp_st or not act_st:
        errs.append("Axis 7 OK row requires non-empty expected_status and actual_status")
    elif act_st != exp_st:
        errs.append(f"Axis 7 OK row has actual_status={act_st!r} != expected_status={exp_st!r}")
    if row.get("false_accept") != "0":
        errs.append(f"Axis 7 OK row requires explicit false_accept=='0' (got {row.get('false_accept')!r})")
    if row.get("false_reject") != "0":
        errs.append(f"Axis 7 OK row requires explicit false_reject=='0' (got {row.get('false_reject')!r})")
    is_forged = "forged" in row.get("fault_pattern", "").lower()
    if is_forged and exp_st == "LYNX_SUCCESS":
        errs.append("Axis 7 forged fault_pattern cannot expect LYNX_SUCCESS")
    if is_forged or (exp_st != "" and exp_st != "LYNX_SUCCESS"):
        if row.get("changed_payload_bytes") != "0" or row.get("changed_report_bytes") != "0":
            errs.append(
                f"Axis 7 rejected trial violated 0-mutation invariant "
                f"(changed_payload_bytes={row.get('changed_payload_bytes')!r}, changed_report_bytes={row.get('changed_report_bytes')!r})"
            )
        rej_ns = axis7_forged_reject_ns_opt(row)
        if rej_ns is None or rej_ns <= 0.0:
            errs.append(
                f"Axis 7 rejected trial requires positive finite max(correct_ns, sha256_ns) "
                f"(correct_ns={row.get('correct_ns')!r}, sha256_ns={row.get('sha256_ns')!r})"
            )
    return errs


def axis7_trial_passed(row: Dict[str, str]) -> bool:
    """Return True iff an Axis 7 row has status==OK and satisfies every strict Axis 7 invariant."""
    return row.get("status") == "OK" and len(axis7_row_errors(row)) == 0


def raw_summary_op_and_metric(row: Dict[str, str], axis_num: int) -> Tuple[str, str]:
    """Compute canonical (operation, metric_name) matching summarize_raw_axis and SUMMARY_PK_COLS."""
    if axis_num == 1:
        return row.get("operation", "repair_io"), "sector_4k_bytes"
    if axis_num == 2:
        op = row.get("operation", "repair_io")
        metric = "model_wall_pipe_us" if row.get("evidence_kind") == "DERIVED" else "total_cpu_ns"
        return op, metric
    if axis_num == 3:
        return row.get("workload_mode") or "degraded_read", "model_nvme25g_us"
    if axis_num == 4:
        return row.get("window_mode") or "overwrite_4k", "parity_sectors_bP"
    if axis_num == 5:
        return row.get("operation", "encode"), "encode_ns"
    if axis_num == 6:
        return row.get("scheduler_policy") or "straggler", "trial_completion_us"
    if axis_num == 7:
        op = row.get("fault_pattern") or "integrity_vtc"
        exp_st = row.get("expected_status", "")
        try:
            e_inj = int(row.get("e_injected") or 0)
            s_inj = int(row.get("s_injected") or 0)
        except ValueError:
            e_inj, s_inj = 0, 0
        if (exp_st != "" and exp_st != "LYNX_SUCCESS") or "forged" in op.lower():
            return op, "forged_reject_ns"
        if e_inj > 0 or s_inj > 0:
            return op, "heal_wall_ns"
        return op, "verify_ns"
    return row.get("relay_mode") or "rack_topology", "remote_spine_egress_bytes"


def raw_summary_pk_key(row: Dict[str, str], axis_num: int) -> Tuple[str, ...]:
    """Exact 16-column SUMMARY_PK_COLS tuple for a raw observation row (baseline_config_id='SELF')."""
    op, metric_name = raw_summary_op_and_metric(row, axis_num)
    return (
        row["run_id"],
        row["cell_id"],
        row["codec_id"],
        row["adapter_variant"],
        row["profile_id"],
        row["layout_id"],
        row["isa_requested"],
        row["isa_actual"],
        row["threads"],
        row["cache_regime"],
        op,
        row["failure_class"],
        row["evidence_kind"],
        row["model_id"],
        metric_name,
        "SELF",
    )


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
    manifest_run_id: Optional[str] = None
    manifest_preset: str = ""
    manifest_has_lynx_adapter = False
    manifest_alloc_wrap_by_bin: Dict[str, Optional[bool]] = {}
    has_manifest = False
    if not os.path.isfile(manifest_path):
        errors.append(f"Missing provenance_manifest.json at {manifest_path}")
    else:
        has_manifest = True
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(
                    f, parse_constant=_reject_nonfinite_json, parse_float=_parse_finite_float
                )
        except Exception as exc:
            errors.append(f"Invalid provenance_manifest.json: {exc}")
            manifest = {}
        for req_key in ("schema_version", "run_id", "seed", "models", "csv_sha256", "competitors_lock_sha256"):
            if req_key not in manifest:
                errors.append(f"provenance_manifest.json missing key: {req_key}")
        if isinstance(manifest.get("run_id"), str) and manifest.get("run_id"):
            manifest_run_id = manifest["run_id"]
        else:
            errors.append("provenance_manifest.json run_id must be a non-empty string")
        manifest_preset = str(manifest.get("preset") or "")
        models_dict = manifest.get("models", {}) if isinstance(manifest.get("models"), dict) else {}

        # Extract per-binary alloc_wrap status & verify strict manifest wrapped-symbol consistency.
        execs = manifest.get("executions", [])
        manifest_lynx_exec_bins: Set[str] = set()
        if isinstance(execs, list):
            for ex in execs:
                if not isinstance(ex, dict):
                    continue
                bname = ""
                if isinstance(ex.get("binary"), str) and ex["binary"]:
                    bname = ex["binary"]
                elif isinstance(ex.get("cmd"), list) and ex["cmd"]:
                    bname = os.path.basename(str(ex["cmd"][0]))
                if bname == "bench_adapter_lynx":
                    manifest_has_lynx_adapter = True
                if bname in LYNX_ALLOC_WRAP_BINS:
                    manifest_lynx_exec_bins.add(bname)
                    awe = ex.get("alloc_wrap_enabled")
                    if not isinstance(awe, bool):
                        errors.append(
                            f"provenance_manifest.json execution for {bname} requires explicit boolean alloc_wrap_enabled (got {awe!r})"
                        )
                    else:
                        manifest_alloc_wrap_by_bin[bname] = awe
                elif bname and "alloc_wrap_enabled" in ex:
                    awe = ex["alloc_wrap_enabled"]
                    if awe is None or isinstance(awe, bool):
                        manifest_alloc_wrap_by_bin[bname] = awe
        if manifest_lynx_exec_bins:
            if not isinstance(manifest.get("alloc_wrap_enabled"), bool):
                errors.append("provenance_manifest.json requires boolean top-level alloc_wrap_enabled when Lynx binaries ran")
            elif len(manifest_alloc_wrap_by_bin) > 0:
                exp_top_wrap = any(
                    manifest_alloc_wrap_by_bin.get(b) is True for b in manifest_lynx_exec_bins
                )
                if manifest["alloc_wrap_enabled"] != exp_top_wrap:
                    errors.append(
                        f"provenance_manifest.json top-level alloc_wrap_enabled={manifest['alloc_wrap_enabled']} "
                        f"contradicts per-binary Lynx alloc_wrap_enabled={manifest_alloc_wrap_by_bin}"
                    )
        if "alloc_wrap_enabled" in manifest or "wrapped_heap_and_vm_symbols" in manifest:
            top_wrap = manifest.get("alloc_wrap_enabled")
            wsyms = manifest.get("wrapped_heap_and_vm_symbols")
            if top_wrap is False:
                if not isinstance(wsyms, list) or len(wsyms) > 0:
                    errors.append("provenance_manifest.json lists wrapped_heap_and_vm_symbols while alloc_wrap_enabled is false")
            elif top_wrap is True:
                if (
                    not isinstance(wsyms, list)
                    or len(wsyms) != len(EXPECTED_WRAPPED_SYMBOLS)
                    or set(wsyms) != EXPECTED_WRAPPED_SYMBOLS
                ):
                    errors.append(
                        "provenance_manifest.json alloc_wrap_enabled is true but wrapped_heap_and_vm_symbols does not match the exact 23 wrapped symbols"
                    )

        if lock_path:
            if not os.path.isfile(lock_path):
                errors.append(f"Explicit --lockfile does not exist: {lock_path}")
            else:
                actual_lock_sha = sha256_file(lock_path)
                if manifest.get("competitors_lock_sha256") != actual_lock_sha:
                    errors.append("competitors_lock_sha256 mismatch vs lockfile on disk")
        # Verify diagnostics_report.json integrity & run_id agreement whenever present, referenced, or required by preset.
        diag_path = os.path.join(results_dir, "diagnostics_report.json")
        diag_sha_exp = manifest.get("diagnostics_report_sha256")
        require_diag = manifest_preset in ("microscope", "smoke", "default")
        if require_diag or diag_sha_exp is not None or os.path.isfile(diag_path):
            if not os.path.isfile(diag_path):
                errors.append("Missing required diagnostics_report.json")
            else:
                if not isinstance(diag_sha_exp, str) or not diag_sha_exp:
                    errors.append("diagnostics_report.json present on disk but missing diagnostics_report_sha256 in manifest")
                elif sha256_file(diag_path) != diag_sha_exp:
                    errors.append("SHA-256 mismatch for diagnostics_report.json")
                try:
                    with open(diag_path, "r", encoding="utf-8") as df:
                        diag_obj = json.load(
                            df, parse_constant=_reject_nonfinite_json, parse_float=_parse_finite_float
                        )
                    if manifest_run_id is not None and diag_obj.get("run_id") != manifest_run_id:
                        errors.append(
                            f"diagnostics_report.json run_id={diag_obj.get('run_id')!r} != manifest run_id={manifest_run_id!r}"
                        )
                except Exception as exc:
                    errors.append(f"Invalid diagnostics_report.json: {exc}")

        csv_shas = manifest.get("csv_sha256", {})
        if not isinstance(csv_shas, dict) or len(csv_shas) == 0:
            errors.append("provenance_manifest.json#/csv_sha256 must be a non-empty mapping")
        else:
            manifest_csv_keys = set(csv_shas.keys())
            if manifest_preset in ("microscope", "smoke", "default"):
                missing_std = sorted(STANDARD_10_CSVS - manifest_csv_keys)
                if missing_std:
                    errors.append(f"provenance_manifest.json missing required preset CSVs: {missing_std}")
            for rel, expected_sha in csv_shas.items():
                full = os.path.join(results_dir, rel)
                if not os.path.isfile(full):
                    errors.append(f"Manifest references missing CSV: {rel}")
                elif sha256_file(full) != expected_sha:
                    errors.append(f"SHA-256 mismatch for CSV: {rel}")

    disk_csv_rels: Set[str] = set()
    raw_dir = os.path.join(results_dir, "raw")
    raw_row_counts: Dict[str, int] = {}
    seen_obs_global: Set[Tuple[str, str]] = set()
    timed_measured_cpu_index: Dict[Tuple[str, str, str], bool] = {}
    derived_refs: List[Tuple[str, int, str, str, str, str]] = []
    raw_group_seff: Dict[Tuple[int, Tuple[str, ...]], int] = {}
    raw_group_status: Dict[Tuple[int, Tuple[str, ...]], str] = {}
    raw_group_alloc_pop: Dict[Tuple[int, Tuple[str, ...]], bool] = {}

    if os.path.isdir(raw_dir):
        for fname in sorted(os.listdir(raw_dir)):
            if not fname.endswith(".csv"):
                continue
            rel_raw = f"raw/{fname}"
            disk_csv_rels.add(rel_raw)
            if fname not in RAW_AXIS_TAIL_COLS:
                errors.append(f"raw/{fname}: unknown raw CSV filename (fail-closed against BENCHMARK_SPEC.md section 6.1)")
                continue
            exp_axis_num = RAW_AXIS_NUMBER[fname]
            raw_row_counts[rel_raw] = 0
            fpath = os.path.join(raw_dir, fname)
            with open(fpath, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f)
                hdr = next(rdr, [])
                if hdr[: len(COMMON_KEY_COLS)] != COMMON_KEY_COLS:
                    errors.append(f"{fname}: COMMON_KEY 41-column prefix mismatch")
                    continue
                exp_hdr = COMMON_KEY_COLS + RAW_AXIS_TAIL_COLS[fname]
                if hdr != exp_hdr:
                    errors.append(f"{fname}: full column list mismatch (got {len(hdr)} exp {len(exp_hdr)})")
                    continue
                for line_no, cells in enumerate(rdr, start=2):
                    if len(cells) != len(exp_hdr):
                        errors.append(f"{fname}:{line_no}: row column count mismatch (got {len(cells)} exp {len(exp_hdr)})")
                        continue
                    raw_row_counts[rel_raw] += 1
                    row = dict(zip(exp_hdr, cells))
                    run_id = row["run_id"]
                    if manifest_run_id is not None and run_id != manifest_run_id:
                        errors.append(f"{fname}:{line_no}: row run_id={run_id!r} != manifest run_id={manifest_run_id!r}")
                    obs_id = row["observation_id"]
                    pk = (run_id, obs_id)
                    if pk in seen_obs_global:
                        errors.append(f"{fname}:{line_no}: duplicate global (run_id, observation_id)={pk}")
                    seen_obs_global.add(pk)

                    status = row["status"]
                    unsup = row["unsupported_reason"]
                    if status not in VALID_STATUSES:
                        errors.append(f"{fname}:{line_no}: invalid status={status!r} (expected one of {sorted(VALID_STATUSES)})")
                    if status == "UNSUPPORTED" and unsup == "":
                        errors.append(f"{fname}:{line_no}: status=UNSUPPORTED requires non-empty unsupported_reason")
                    if status != "UNSUPPORTED" and unsup != "":
                        errors.append(f"{fname}:{line_no}: status={status} must have empty unsupported_reason")

                    # Enforce positive & nonnegative integer geometry, sizing, and common-key domains.
                    try:
                        axis_val = int(row["axis"])
                        k_val = int(row["k"])
                        n_val = int(row["n"])
                        r_tot = int(row["r_total"])
                        r_glob = int(row["r_global"])
                        s_req_val = int(row["s_requested_bytes"])
                        s_eff_val = int(row["s_effective_bytes"])
                        s_alloc_val = int(row["s_allocated_bytes"])
                        fbits_val = int(row["field_bits"])
                        alpha_val = int(row["alpha"])
                        thr_val = int(row["threads"])
                        seed_val = int(row["seed"])
                        stream_val = int(row["stream_id"])
                        repeat_val = int(row["repeat_run"])
                        rep_val = int(row["rep_id"])
                    except ValueError:
                        errors.append(f"{fname}:{line_no}: non-integer common-key numeric field")
                        k_val, n_val, r_tot, r_glob, s_req_val, s_eff_val, thr_val = 0, 0, 0, 0, 0, 0, 0
                    else:
                        if axis_val != exp_axis_num:
                            errors.append(f"{fname}:{line_no}: axis={axis_val} does not match filename axis {exp_axis_num}")
                        if (
                            k_val <= 0
                            or n_val < k_val
                            or r_tot < 0
                            or r_glob < 0
                            or s_req_val <= 0
                            or s_eff_val <= 0
                            or s_alloc_val < 0
                            or fbits_val < 0
                            or alpha_val < 0
                            or thr_val <= 0
                            or seed_val < 0
                            or stream_val < 0
                            or repeat_val < 0
                            or rep_val < 0
                        ):
                            errors.append(
                                f"{fname}:{line_no}: invalid domain (k={k_val}, n={n_val}, r_total={r_tot}, r_global={r_glob}, "
                                f"s_req={s_req_val}, s_eff={s_eff_val}, s_alloc={s_alloc_val}, threads={thr_val})"
                            )

                    # Enforce strict nonnegative integers, binary flags, and finite nonnegative floats across ALL raw tail columns.
                    for ic in RAW_NONNEG_INT_COLS:
                        if ic in row and not _check_nonneg_int_str(row[ic]):
                            errors.append(f"{fname}:{line_no}: invalid nonnegative integer in {ic}={row[ic]!r}")
                    for bc in RAW_BINARY_FLAG_COLS:
                        if bc in row and row[bc] != "" and row[bc] not in ("0", "1"):
                            errors.append(f"{fname}:{line_no}: binary flag {bc} must be '0' or '1' (got {row[bc]!r})")
                    for fc in RAW_FLOAT_COLS:
                        if fc in row and not _check_finite_float_str(row[fc], nonneg=True):
                            errors.append(f"{fname}:{line_no}: non-finite or negative float in {fc}={row[fc]!r}")

                    # Enforce uniform s_effective_bytes and status within each exact 16-column SUMMARY_PK group.
                    gkey = (exp_axis_num, raw_summary_pk_key(row, exp_axis_num))
                    if s_eff_val > 0:
                        prev_seff = raw_group_seff.get(gkey)
                        if prev_seff is None:
                            raw_group_seff[gkey] = s_eff_val
                        elif prev_seff != s_eff_val:
                            errors.append(
                                f"{fname}:{line_no}: mixed s_effective_bytes ({s_eff_val} vs {prev_seff}) inside same summary PK group"
                            )
                    prev_st = raw_group_status.get(gkey)
                    if prev_st is None:
                        raw_group_status[gkey] = status
                    elif prev_st != status:
                        errors.append(
                            f"{fname}:{line_no}: mixed status ({status!r} vs {prev_st!r}) inside same summary PK group"
                        )

                    # Enforce l_local nullability & LRC invariant (BENCHMARK_SPEC.md section 6).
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

                    # Enforce target_node / target_group nullability & integer domain rules.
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
                        if row["target_group"] != "" and not _check_nonneg_int_str(row["target_group"]):
                            errors.append(f"{fname}:{line_no}: invalid nonnegative integer target_group={row['target_group']!r}")
                    else:
                        if row["target_node"] != "" or row["target_group"] != "":
                            errors.append(f"{fname}:{line_no}: non-single failure_class must leave target_node/target_group empty")

                    ek = row["evidence_kind"]
                    # Enforce positive timing and cold_dram pool_stripes >= 16 invariants on Axis 2 & Axis 5 OK rows.
                    row_has_pos_cpu_timing = False
                    if fname in ("axis2_rebuild_walltime_obs.csv", "axis5_encode_memory_obs.csv"):
                        if status == "OK" and ek in ("MEASURED", "DERIVED"):
                            if ek == "MEASURED" and row.get("cache_regime") == "cold_dram":
                                try:
                                    ps = int(row.get("pool_stripes") or 0)
                                except ValueError:
                                    ps = 0
                                if ps < 16:
                                    errors.append(f"{fname}:{line_no}: cold_dram MEASURED OK row requires pool_stripes >= 16 (got {ps})")
                            if fname == "axis2_rebuild_walltime_obs.csv":
                                t_str = row.get("total_cpu_ns", "")
                                if not t_str or not _check_finite_float_str(t_str, nonneg=True) or float(t_str) <= 0.0:
                                    errors.append(f"{fname}:{line_no}: Axis 2 {ek} OK requires total_cpu_ns > 0 (got {t_str!r})")
                                else:
                                    row_has_pos_cpu_timing = True
                                if ek == "DERIVED":
                                    p_str = row.get("model_wall_pipe_us", "")
                                    if not p_str or not _check_finite_float_str(p_str, nonneg=True) or float(p_str) <= 0.0:
                                        errors.append(f"{fname}:{line_no}: Axis 2 DERIVED OK requires model_wall_pipe_us > 0 (got {p_str!r})")
                            elif ek == "MEASURED":
                                e_str = row.get("encode_ns", "")
                                if not e_str or not _check_finite_float_str(e_str, nonneg=True) or float(e_str) <= 0.0:
                                    errors.append(f"{fname}:{line_no}: Axis 5 MEASURED OK requires encode_ns > 0 (got {e_str!r})")
                                else:
                                    row_has_pos_cpu_timing = True

                    # Enforce strict all-or-none allocation-audit column validation on Axis 5.
                    if fname == "axis5_encode_memory_obs.csv":
                        avals = [row[c] for c in ALLOC_AUDIT_COLS]
                        all_empty = all(v == "" for v in avals)
                        all_pop = all(v != "" for v in avals)
                        if all_pop:
                            raw_group_alloc_pop[gkey] = True
                        elif gkey not in raw_group_alloc_pop:
                            raw_group_alloc_pop[gkey] = False
                        if not (all_empty or all_pop):
                            errors.append(f"{fname}:{line_no}: partial allocation-audit columns (must be all empty or all populated)")
                        elif all_pop:
                            bad_alloc_int = [c for c, v in zip(ALLOC_AUDIT_COLS, avals) if not _check_nonneg_int_str(v)]
                            if bad_alloc_int:
                                errors.append(f"{fname}:{line_no}: non-integer/negative allocation-audit columns: {bad_alloc_int}")
                            elif row["codec_id"] == "lynx" and ek == "MEASURED" and status == "OK":
                                ctrl_v = int(row["alloc_control_count"])
                                hot_a = int(row["hot_path_alloc_count"])
                                hot_v = int(row["hot_path_mmap_sbrk_count"])
                                if ctrl_v != 3 or hot_a != 0 or hot_v != 0:
                                    errors.append(
                                        f"{fname}:{line_no}: instrumented Lynx OK row failed alloc audit "
                                        f"(alloc_control_count={ctrl_v}, hot_path_alloc_count={hot_a}, hot_path_mmap_sbrk_count={hot_v})"
                                    )
                        if row["codec_id"] == "lynx" and ek == "MEASURED" and status == "OK":
                            exp_bin = "lynx_bench_harness" if row["profile_id"] == "xor_diff_micro" else "bench_adapter_lynx"
                            exp_wrap = manifest_alloc_wrap_by_bin.get(exp_bin)
                            if exp_wrap is True and all_empty:
                                errors.append(f"{fname}:{line_no}: {exp_bin} reported alloc_wrap=1 but Axis 5 audit columns are empty")
                            elif exp_wrap is False and not all_empty:
                                errors.append(f"{fname}:{line_no}: {exp_bin} reported alloc_wrap=0 but Axis 5 audit columns are populated")

                    # Enforce strict shared Axis 7 invariants on OK integrity trials.
                    if fname == "axis7_integrity_obs.csv" and status == "OK":
                        for a7_err in axis7_row_errors(row):
                            errors.append(f"{fname}:{line_no}: {a7_err}")

                    if ek not in VALID_EVIDENCE_KINDS:
                        errors.append(f"{fname}:{line_no}: invalid evidence_kind={ek}")
                    elif ek == "MEASURED":
                        if row["cpu_obs_table"] != "" or row["cpu_obs_id"] != "" or row["model_id"] != "":
                            errors.append(f"{fname}:{line_no}: MEASURED row must have empty cpu_obs_table/cpu_obs_id/model_id")
                        if status == "OK" and row_has_pos_cpu_timing:
                            timed_measured_cpu_index[(fname, run_id, obs_id)] = True
                    elif ek in ("MODEL", "PAPER"):
                        if row["cpu_obs_table"] != "" or row["cpu_obs_id"] != "" or row["model_id"] == "":
                            errors.append(f"{fname}:{line_no}: {ek} row must have empty cpu_obs_* and non-empty model_id")
                        elif row["model_id"] not in models_dict:
                            errors.append(f"{fname}:{line_no}: model_id={row['model_id']} missing from provenance_manifest#/models")
                    elif ek == "DERIVED":
                        if row["cpu_obs_table"] == "" or row["cpu_obs_id"] == "" or row["model_id"] == "":
                            errors.append(f"{fname}:{line_no}: DERIVED row requires non-empty cpu_obs_table, cpu_obs_id, model_id")
                        else:
                            derived_refs.append((fname, line_no, run_id, row["cpu_obs_table"], row["cpu_obs_id"], row["model_id"]))

    # Enforce non-empty required raw axes on standard presets.
    if manifest_preset in ("microscope", "smoke", "default"):
        req_nonempty = [
            "raw/axis1_io_extents_obs.csv",
            "raw/axis2_rebuild_walltime_obs.csv",
            "raw/axis5_encode_memory_obs.csv",
        ]
        if manifest_preset == "microscope" or manifest_has_lynx_adapter:
            req_nonempty.extend(["raw/axis4_overwrite_obs.csv", "raw/axis7_integrity_obs.csv"])
        for req_rel in req_nonempty:
            if raw_row_counts.get(req_rel, 0) < 1:
                errors.append(f"{req_rel}: required raw axis has 0 data rows under preset={manifest_preset!r}")

    for fname, line_no, run_id, ref_tbl, ref_id, mid in derived_refs:
        if fname == "axis2_rebuild_walltime_obs.csv" and ref_tbl != "axis2_rebuild_walltime_obs.csv":
            errors.append(
                f"{fname}:{line_no}: Axis 2 DERIVED cpu_obs_table must reference axis2_rebuild_walltime_obs.csv (got {ref_tbl!r})"
            )
        elif (ref_tbl, run_id, ref_id) not in timed_measured_cpu_index:
            errors.append(
                f"{fname}:{line_no}: DERIVED foreign key ({ref_tbl}, {run_id}, {ref_id}) does not resolve to timed MEASURED OK row"
            )
        if mid not in models_dict:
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
            exp_s_axis = SUMMARY_AXIS_NUMBER[fname]
            fpath = os.path.join(summary_dir, fname)
            with open(fpath, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f)
                hdr = next(rdr, [])
                base_expected = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS
                if hdr[: len(base_expected)] != base_expected:
                    errors.append(f"{fname}: SUMMARY_KEY_AND_STATS + paired prefix mismatch")
                    continue
                exp_hdr = base_expected + SUMMARY_AXIS_TAIL_COLS[fname]
                if hdr != exp_hdr:
                    errors.append(f"{fname}: summary column mismatch (got {len(hdr)} exp {len(exp_hdr)})")
                    continue
                seen_spk: Set[Tuple[str, ...]] = set()
                for line_no, cells in enumerate(rdr, start=2):
                    if len(cells) != len(exp_hdr):
                        errors.append(f"{fname}:{line_no}: summary row column count mismatch (got {len(cells)} exp {len(exp_hdr)})")
                        continue
                    row = dict(zip(exp_hdr, cells))
                    if manifest_run_id is not None and row["run_id"] != manifest_run_id:
                        errors.append(f"{fname}:{line_no}: summary run_id={row['run_id']!r} != manifest run_id={manifest_run_id!r}")
                    sstatus = row["status"]
                    if sstatus not in VALID_STATUSES:
                        errors.append(f"{fname}:{line_no}: invalid summary status={sstatus!r}")
                    spk = tuple(row[c] for c in SUMMARY_PK_COLS)
                    if spk in seen_spk:
                        errors.append(f"{fname}:{line_no}: duplicate 16-column summary PRIMARY KEY")
                    seen_spk.add(spk)
                    try:
                        s_axis_val = int(row["axis"])
                        n_obs = int(row["n_obs"])
                        n_blocks = int(row["n_blocks"])
                        sk_val = int(row["k"])
                        sn_val = int(row["n"])
                        ss_req = int(row["s_requested_bytes"])
                        ss_eff = int(row["s_effective_bytes"])
                        sthr = int(row["threads"])
                    except ValueError:
                        errors.append(f"{fname}:{line_no}: non-integer axis/n_obs/n_blocks/k/n/s_bytes/threads")
                        continue
                    if s_axis_val != exp_s_axis:
                        errors.append(f"{fname}:{line_no}: summary axis={s_axis_val} does not match filename axis {exp_s_axis}")
                    if n_obs < 0 or n_blocks < 0 or sk_val <= 0 or sn_val < sk_val or ss_req <= 0 or ss_eff <= 0 or sthr <= 0:
                        errors.append(
                            f"{fname}:{line_no}: invalid summary domain (n_obs={n_obs}, n_blocks={n_blocks}, k={sk_val}, n={sn_val}, s_req={ss_req}, s_eff={ss_eff}, threads={sthr})"
                        )
                    if sstatus == "OK" and n_obs < 1:
                        errors.append(f"{fname}:{line_no}: summary status=OK requires n_obs >= 1 (got {n_obs})")
                    # Validate summary s_effective_bytes matches its corresponding raw summary-PK group!
                    sgkey = (exp_s_axis, spk)
                    if sgkey in raw_group_seff and ss_eff != raw_group_seff[sgkey]:
                        errors.append(
                            f"{fname}:{line_no}: summary s_effective_bytes={ss_eff} != raw group s_effective_bytes={raw_group_seff[sgkey]}"
                        )
                    for ic in SUMMARY_NONNEG_INT_COLS:
                        if ic in row and not _check_nonneg_int_str(row[ic]):
                            errors.append(f"{fname}:{line_no}: invalid nonnegative integer in summary {ic}={row[ic]!r}")
                    for fc in SUMMARY_FLOAT_COLS:
                        if fc in row:
                            require_nonneg = fc not in SUMMARY_SIGNED_FLOAT_COLS
                            if not _check_finite_float_str(row[fc], nonneg=require_nonneg):
                                errors.append(f"{fname}:{line_no}: non-finite or invalid float in summary {fc}={row[fc]!r}")
                    for uf in SUMMARY_UNIT_FRAC_COLS:
                        if uf in row and row[uf] != "" and _check_finite_float_str(row[uf], nonneg=True):
                            uv = float(row[uf])
                            if uv > 1.0:
                                errors.append(f"{fname}:{line_no}: summary {uf}={uv} out of [0, 1]")
                    if row.get("holm_adj_p_value", "") != "" and _check_finite_float_str(row["holm_adj_p_value"], nonneg=True):
                        hpv = float(row["holm_adj_p_value"])
                        if hpv > 1.0:
                            errors.append(f"{fname}:{line_no}: holm_adj_p_value={hpv} out of [0, 1]")
                    if fname == "axis5_encode_memory_summary.csv":
                        ha = row.get("hot_path_alloc_max", "")
                        hv = row.get("hot_path_mmap_sbrk_max", "")
                        if (ha == "") != (hv == ""):
                            errors.append(f"{fname}:{line_no}: summary hot_path_alloc_max and hot_path_mmap_sbrk_max must be both empty or both populated")
                        elif ha != "" and _check_nonneg_int_str(ha) and _check_nonneg_int_str(hv):
                            if row["codec_id"] == "lynx" and row["evidence_kind"] == "MEASURED" and sstatus == "OK":
                                if int(ha) != 0 or int(hv) != 0:
                                    errors.append(f"{fname}:{line_no}: instrumented Lynx summary failed zero-alloc audit (alloc={ha}, vm={hv})")
                        raw_pop = raw_group_alloc_pop.get(sgkey)
                        if raw_pop is True and ha == "":
                            errors.append(f"{fname}:{line_no}: summary hot_path_alloc_max is empty despite populated raw Axis 5 audit columns")
                        elif raw_pop is False and ha != "":
                            errors.append(f"{fname}:{line_no}: summary hot_path_alloc_max is populated despite empty raw Axis 5 audit columns")
                        if row["codec_id"] == "lynx" and row["evidence_kind"] == "MEASURED" and sstatus == "OK":
                            exp_bin = "lynx_bench_harness" if row["profile_id"] == "xor_diff_micro" else "bench_adapter_lynx"
                            exp_wrap = manifest_alloc_wrap_by_bin.get(exp_bin)
                            if exp_wrap is True and ha == "":
                                errors.append(f"{fname}:{line_no}: {exp_bin} reported alloc_wrap=1 but summary hot_path_alloc_max is empty")
                            elif exp_wrap is False and ha != "":
                                errors.append(f"{fname}:{line_no}: {exp_bin} reported alloc_wrap=0 but summary hot_path_alloc_max is populated")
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
                        elif smid not in models_dict:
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

    if not disk_csv_rels:
        errors.append("No CSV files found on disk under raw/ or summary/")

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
            "profile_id": "100", "layout_id": "1", "field_id": "GF256_0x11D", "field_bits": "8",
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
            "model_wall_pipe_us": "10.000",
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

        raw4_p = os.path.join(raw_d, "axis4_overwrite_obs.csv")
        hdr4 = COMMON_KEY_COLS + RAW_AXIS_TAIL_COLS["axis4_overwrite_obs.csv"]
        row4 = {c: "" for c in hdr4}
        row4.update({
            "schema_version": "1.0.0", "run_id": "r1", "cell_id": "(16,2,4)_s16384", "workload_block_id": "b0",
            "observation_id": "ax4_1", "axis": "4", "geometry": "(16,2,4)", "k": "16", "n": "22",
            "r_total": "6", "r_global": "4", "l_local": "2", "s_requested_bytes": "16384", "s_effective_bytes": "16384",
            "s_allocated_bytes": "16384", "codec_id": "lynx", "adapter_variant": "lrc1001_as_pack4_lw",
            "profile_id": "1001", "layout_id": "packed", "field_id": "GF65536_TOWER", "field_bits": "16",
            "alpha": "4", "isa_requested": "AUTO", "isa_actual": "AVX512_GFNI", "threads": "1",
            "cache_regime": "io_geometry", "seed": "987", "stream_id": "1", "repeat_run": "0",
            "rep_id": "0", "failure_mask": "0", "failure_class": "overwrite", "target_node": "",
            "target_group": "", "evidence_kind": "MEASURED", "status": "OK",
            "window_mode": "4k_aligned", "data_node": "0", "write_offset_bytes": "0", "write_length_bytes": "4096",
            "r_touched": "6", "elementary_packets_touched": "7", "parity_sectors_bP": "7", "parity_extents_mP": "7",
            "amp_total_parity": "1.1667", "amp_touched_parity": "1.1667", "rmw_disk_bytes": "57344",
            "net_compact_delta_bytes": "4096", "net_expanded_patch_bytes": "28672", "delta_sched_ns": "0", "delta_exec_ns": "0",
        })
        with open(raw4_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr4)
            w.writeheader()
            w.writerow(row4)

        raw7_p = os.path.join(raw_d, "axis7_integrity_obs.csv")
        hdr7 = COMMON_KEY_COLS + RAW_AXIS_TAIL_COLS["axis7_integrity_obs.csv"]
        row7 = {c: "" for c in hdr7}
        row7.update({
            "schema_version": "1.0.0", "run_id": "r1", "cell_id": "(16,2,4)_s16384", "workload_block_id": "b0",
            "observation_id": "ax7_1", "axis": "7", "geometry": "(16,2,4)", "k": "16", "n": "22",
            "r_total": "6", "r_global": "4", "l_local": "2", "s_requested_bytes": "16384", "s_effective_bytes": "16384",
            "s_allocated_bytes": "16384", "codec_id": "lynx", "adapter_variant": "lrc300_mr_sumrank",
            "profile_id": "300", "layout_id": "linear", "field_id": "GF65536_TOWER", "field_bits": "16",
            "alpha": "1", "isa_requested": "AUTO", "isa_actual": "AVX512_GFNI", "threads": "1",
            "cache_regime": "smoke_unwarmed", "seed": "987", "stream_id": "1", "repeat_run": "0",
            "rep_id": "0", "failure_mask": "0x1", "failure_class": "silent_ec", "target_node": "",
            "target_group": "", "evidence_kind": "MEASURED", "status": "OK",
            "sub_axis": "7B", "fault_pattern": "auth_pmds_e1_vtc", "fault_coords_json": "[0]",
            "e_injected": "1", "s_injected": "0", "syndrome_rank": "1", "auth_enabled": "1",
            "expected_status": "LYNX_SUCCESS", "actual_status": "LYNX_SUCCESS", "eligible_positions": "22",
            "logical_read_bytes": "360448", "phys_read_bytes": "360448", "phys_overread_unchecked_bytes": "0",
            "detected_count": "1", "read_but_invisible_count": "0", "unread_count": "0",
            "witness_extra_phys_bytes": "0", "locate_ns": "0", "correct_ns": "5000", "verify_eq_ns": "0",
            "sha256_ns": "1000", "commit_ns": "1000", "changed_payload_bytes": "0", "changed_report_bytes": "0",
            "false_accept": "0", "false_reject": "0",
        })
        with open(raw7_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr7)
            w.writeheader()
            w.writerow(row7)

        manifest = {
            "schema_version": "1.0.0",
            "run_id": "r1",
            "seed": 987,
            "competitors_lock_sha256": sha256_file(lock_p),
            "models": {"nvme_gen4_25g_star": {"v_seq_gbs": 3.5}},
            "csv_sha256": {
                "raw/axis2_rebuild_walltime_obs.csv": sha256_file(raw_p),
                "raw/axis4_overwrite_obs.csv": sha256_file(raw4_p),
                "raw/axis7_integrity_obs.csv": sha256_file(raw7_p),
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
        os.remove(rogue_p)

        # Negative test 5 (R2 P1-1 & P1-9): 62-column truncated raw row, NaN float, negative n_obs,
        # mismatched run_id, modified diagnostics_report.json, and nonexistent --lockfile.
        with open(raw_p, "w", encoding="utf-8", newline="") as f:
            f.write(",".join(hdr2) + "\n")
            f.write(",".join([base_row[c] for c in hdr2[:-1]]) + "\n")  # 62 columns!
        srow_nan = dict(srow)
        srow_nan["mean"] = "NaN"
        srow_nan["n_obs"] = "-5"
        srow_nan["run_id"] = "other_run"
        with open(sum_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=shdr)
            w.writeheader()
            w.writerow(srow_nan)
        diag_p = os.path.join(td, "diagnostics_report.json")
        with open(diag_p, "w", encoding="utf-8") as f:
            json.dump({"run_id": "r1"}, f)
        manifest["diagnostics_report_sha256"] = "0" * 64
        manifest["csv_sha256"]["raw/axis2_rebuild_walltime_obs.csv"] = sha256_file(raw_p)
        manifest["csv_sha256"]["summary/axis2_rebuild_walltime_summary.csv"] = sha256_file(sum_p)
        with open(os.path.join(td, "provenance_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        errs_neg5 = validate_results_dir(td, os.path.join(td, "missing.lock"))
        for substr in (
            "row column count mismatch",
            "non-finite or invalid float",
            "invalid summary domain",
            "summary run_id=",
            "SHA-256 mismatch for diagnostics_report.json",
            "Explicit --lockfile does not exist",
        ):
            if not any(substr in e for e in errs_neg5):
                print(f"[validate_results_schema] Negative R2 gate missing {substr!r}: {errs_neg5}", file=sys.stderr)
                return 2

        # Negative test 6 (R3 P1-10..P1-14): invalid status, ERROR parent for DERIVED FK, NaN exec_ns,
        # 0 encode_ns, partial/nonzero Axis 5 audit columns, mutated Axis 7 forged rejection,
        # 1e999 JSON float overflow, empty models dict rejecting DERIVED model_id, paired NaN,
        # mixed s_effective_bytes in summary PK, and header-only empty raw CSV under preset=microscope.
        raw5_p = os.path.join(raw_d, "axis5_encode_memory_obs.csv")
        hdr5 = COMMON_KEY_COLS + RAW_AXIS_TAIL_COLS["axis5_encode_memory_obs.csv"]
        row5_bad1 = {c: "" for c in hdr5}
        row5_bad1.update({
            "schema_version": "1.0.0", "run_id": "r1", "cell_id": "16+4_s262144", "workload_block_id": "b0",
            "observation_id": "ax5_bad1", "axis": "5", "geometry": "16+4", "k": "16", "n": "20",
            "r_total": "4", "r_global": "4", "l_local": "", "s_requested_bytes": "262144", "s_effective_bytes": "262144",
            "s_allocated_bytes": "262144", "codec_id": "lynx", "adapter_variant": "v1",
            "profile_id": "100", "layout_id": "1", "field_id": "GF256_0x11D", "field_bits": "8",
            "alpha": "1024", "isa_requested": "AUTO", "isa_actual": "AVX512_GFNI", "threads": "1",
            "cache_regime": "warm_cache", "seed": "987", "stream_id": "1", "repeat_run": "0",
            "rep_id": "0", "failure_mask": "0", "failure_class": "encode", "target_node": "",
            "target_group": "", "evidence_kind": "MEASURED", "status": "OK",
            "operation": "encode", "plan_mode": "warm_plan", "pool_stripes": "1",
            "distinct_accessed_bytes": "1048576", "plan_create_ns": "0", "encode_ns": "0",
            "verify_witness_ns": "0", "plan_bytes": "1024", "concurrent_sched_bytes": "0",
            "worker_workspace_bytes": "2048", "total_live_bytes_all_workers": "3072",
            "alloc_control_count": "3", "hot_path_alloc_count": "1", "hot_path_mmap_sbrk_count": "0",
            "hot_path_alloc_peak_bytes": "64", "hot_path_retained_bytes": "0", "kat_sha256_prefix": "0123456789abcdef",
        })
        row5_bad2 = dict(row5_bad1)
        row5_bad2.update({
            "observation_id": "ax5_bad2",
            "s_effective_bytes": "266240",
            "encode_ns": "1000",
            "alloc_control_count": "3",
            "hot_path_alloc_count": "",
        })
        with open(raw5_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr5)
            w.writeheader()
            w.writerow(row5_bad1)
            w.writerow(row5_bad2)

        bad_err_base = dict(base_row)
        bad_err_base["status"] = "ERROR"
        bad_err_base["exec_ns"] = "NaN"
        bad_bogus = dict(base_row)
        bad_bogus["observation_id"] = "ax2_bogus"
        bad_bogus["status"] = "BOGUS"
        with open(raw_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr2)
            w.writeheader()
            w.writerow(bad_err_base)
            w.writerow(der_row)
            w.writerow(bad_bogus)

        bad_row7 = dict(row7)
        bad_row7["expected_status"] = "LYNX_ERR_CORRUPT_DATA"
        bad_row7["actual_status"] = "LYNX_ERR_CORRUPT_DATA"
        bad_row7["changed_payload_bytes"] = "1"
        with open(raw7_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr7)
            w.writeheader()
            w.writerow(bad_row7)

        bad_srow6 = dict(srow)
        bad_srow6["baseline_codec_id"] = "rs"
        bad_srow6["baseline_config_id"] = "rs:v1"
        bad_srow6["paired_ratio_of_medians"] = "NaN"
        bad_srow6["holm_adj_p_value"] = "1.5"
        with open(sum_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=shdr)
            w.writeheader()
            w.writerow(bad_srow6)

        with open(diag_p, "w", encoding="utf-8") as f:
            f.write('{"run_id": "r1", "overflow": 1e999}\n')

        manifest6 = {
            "schema_version": "1.0.0",
            "run_id": "r1",
            "preset": "microscope",
            "seed": 987,
            "alloc_wrap_enabled": False,
            "wrapped_heap_and_vm_symbols": ["malloc"],
            "competitors_lock_sha256": sha256_file(lock_p),
            "diagnostics_report_sha256": sha256_file(diag_p),
            "models": {},
            "csv_sha256": {
                "raw/axis2_rebuild_walltime_obs.csv": sha256_file(raw_p),
                "raw/axis4_overwrite_obs.csv": sha256_file(raw4_p),
                "raw/axis5_encode_memory_obs.csv": sha256_file(raw5_p),
                "raw/axis7_integrity_obs.csv": sha256_file(raw7_p),
                "summary/axis2_rebuild_walltime_summary.csv": sha256_file(sum_p),
            },
        }
        with open(os.path.join(td, "provenance_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest6, f)
        errs_neg6 = validate_results_dir(td, lock_p)
        for substr in (
            "invalid status='BOGUS'",
            "non-finite or negative float in exec_ns",
            "does not resolve to timed MEASURED OK row",
            "DERIVED model_id=nvme_gen4_25g_star missing from provenance_manifest#/models",
            "Axis 5 MEASURED OK requires encode_ns > 0",
            "failed alloc audit",
            "partial allocation-audit columns",
            "mixed s_effective_bytes",
            "0-mutation invariant",
            "Non-finite JSON float rejected",
            "wrapped_heap_and_vm_symbols while alloc_wrap_enabled is false",
            "required raw axis has 0 data rows",
            "paired_ratio_of_medians",
            "holm_adj_p_value=1.5 out of [0, 1]",
        ):
            if not any(substr in e for e in errs_neg6):
                print(f"[validate_results_schema] Negative R3 gate missing {substr!r}: {errs_neg6}", file=sys.stderr)
                return 2

        # Negative test 7 (R4 P1-9..P1-12 + P2): duplicate 23x malloc symbols, contradictory top-level
        # alloc_wrap_enabled, untimed Axis 1 parent referenced by Axis 2 DERIVED FK, Axis 7 contradictions
        # (forged LYNX_SUCCESS, actual!=expected, empty false_reject, zero reject timing), summary
        # s_effective_bytes mismatch vs raw group, empty summary alloc_max on instrumented raw, binary flag
        # >1, invalid target_group, and unit-fraction >1.
        raw1_p = os.path.join(raw_d, "axis1_io_extents_obs.csv")
        hdr1 = COMMON_KEY_COLS + RAW_AXIS_TAIL_COLS["axis1_io_extents_obs.csv"]
        row1 = {c: "" for c in hdr1}
        row1.update({
            "schema_version": "1.0.0", "run_id": "r1", "cell_id": "16+4_s262144", "workload_block_id": "b0",
            "observation_id": "ax1_untimed", "axis": "1", "geometry": "16+4", "k": "16", "n": "20",
            "r_total": "4", "r_global": "4", "l_local": "", "s_requested_bytes": "262144", "s_effective_bytes": "262144",
            "s_allocated_bytes": "262144", "codec_id": "lynx", "adapter_variant": "v1",
            "profile_id": "100", "layout_id": "1", "field_id": "GF256_0x11D", "field_bits": "8",
            "alpha": "1024", "isa_requested": "AUTO", "isa_actual": "AVX512_GFNI", "threads": "1",
            "cache_regime": "io_geometry", "seed": "987", "stream_id": "1", "repeat_run": "0",
            "rep_id": "0", "failure_mask": "0x1", "failure_class": "single", "target_node": "0",
            "target_group": "badgrp", "evidence_kind": "MEASURED", "status": "OK",
            "helper_node": "1", "sector_bytes": "4096", "base_offset_bytes": "0", "max_gap_bytes": "0",
            "max_transfer_bytes": "131072", "logical_bytes": "4096", "sector_4k_bytes": "4096",
            "coalesced_bytes": "4096", "overread_bytes": "0", "net_trimmed_bytes": "4096",
            "net_raw_bytes": "4096", "logical_runs": "1", "extents_exact": "1",
            "extents_coalesced": "1", "nvme_split_cmds": "1",
        })
        with open(raw1_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr1)
            w.writeheader()
            w.writerow(row1)

        der_ax1 = dict(der_row)
        der_ax1["observation_id"] = "ax2_der_ax1"
        der_ax1["cpu_obs_table"] = "axis1_io_extents_obs.csv"
        der_ax1["cpu_obs_id"] = "ax1_untimed"
        base_badflag = dict(base_row)
        base_badflag["verify_kat_passed"] = "2"
        with open(raw_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr2)
            w.writeheader()
            w.writerow(base_badflag)
            w.writerow(der_ax1)

        row5_ok = dict(row5_bad1)
        row5_ok.update({"observation_id": "ax5_ok1", "encode_ns": "5000", "hot_path_alloc_count": "0"})
        with open(raw5_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr5)
            w.writeheader()
            w.writerow(row5_ok)

        sum5_p = os.path.join(sum_d, "axis5_encode_memory_summary.csv")
        shdr5 = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS["axis5_encode_memory_summary.csv"]
        srow5 = {c: "" for c in shdr5}
        srow5.update({
            "schema_version": "1.0.0", "run_id": "r1", "cell_id": "16+4_s262144", "axis": "5", "geometry": "16+4",
            "k": "16", "n": "20", "s_requested_bytes": "262144", "s_effective_bytes": "266240",
            "codec_id": "lynx", "adapter_variant": "v1", "profile_id": "100", "layout_id": "1",
            "isa_requested": "AUTO", "isa_actual": "AVX512_GFNI", "threads": "1", "cache_regime": "warm_cache",
            "operation": "encode", "failure_class": "encode", "evidence_kind": "MEASURED",
            "model_id": "", "status": "OK", "metric_name": "encode_ns", "n_obs": "1", "n_blocks": "1",
            "mean": "5000", "min": "5000", "p50": "5000", "iqr": "0", "p90": "5000", "p95": "5000",
            "p99": "", "max": "5000", "baseline_codec_id": "", "baseline_config_id": "SELF",
            "hot_path_alloc_max": "", "hot_path_mmap_sbrk_max": "",
        })
        with open(sum5_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=shdr5)
            w.writeheader()
            w.writerow(srow5)

        sum7_p = os.path.join(sum_d, "axis7_integrity_summary.csv")
        shdr7 = SUMMARY_PREFIX_COLS + SUMMARY_PAIRED_COLS + SUMMARY_AXIS_TAIL_COLS["axis7_integrity_summary.csv"]
        srow7 = {c: "" for c in shdr7}
        srow7.update({
            "schema_version": "1.0.0", "run_id": "r1", "cell_id": "(16,2,4)_s16384", "axis": "7", "geometry": "(16,2,4)",
            "k": "16", "n": "22", "s_requested_bytes": "16384", "s_effective_bytes": "16384",
            "codec_id": "lynx", "adapter_variant": "lrc300_mr_sumrank", "profile_id": "300", "layout_id": "linear",
            "isa_requested": "AUTO", "isa_actual": "AVX512_GFNI", "threads": "1", "cache_regime": "smoke_unwarmed",
            "operation": "forged_bad", "failure_class": "silent_ec", "evidence_kind": "MEASURED",
            "model_id": "", "status": "OK", "metric_name": "forged_reject_ns", "n_obs": "1", "n_blocks": "1",
            "mean": "100", "min": "100", "p50": "100", "iqr": "0", "p90": "100", "p95": "100",
            "p99": "", "max": "100", "baseline_codec_id": "", "baseline_config_id": "SELF",
            "detected_frac": "1.5",
        })
        with open(sum7_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=shdr7)
            w.writeheader()
            w.writerow(srow7)

        bad_row7_r4 = dict(row7)
        bad_row7_r4.update({
            "fault_pattern": "vtc_forged_digest_reject",
            "expected_status": "LYNX_SUCCESS",
            "actual_status": "LYNX_INTEGRITY_FAILURE",
            "false_reject": "",
            "correct_ns": "0",
            "sha256_ns": "0",
        })
        with open(raw7_p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr7)
            w.writeheader()
            w.writerow(bad_row7_r4)

        with open(diag_p, "w", encoding="utf-8") as f:
            json.dump({"run_id": "r1"}, f)
        manifest7 = {
            "schema_version": "1.0.0",
            "run_id": "r1",
            "seed": 987,
            "alloc_wrap_enabled": True,
            "wrapped_heap_and_vm_symbols": ["malloc"] * 23,
            "executions": [
                {"binary": "bench_adapter_lynx", "alloc_wrap_enabled": False},
                {"binary": "lynx_bench_harness"},
            ],
            "competitors_lock_sha256": sha256_file(lock_p),
            "diagnostics_report_sha256": sha256_file(diag_p),
            "models": {"nvme_gen4_25g_star": {"v_seq_gbs": 3.5}},
            "csv_sha256": {
                "raw/axis1_io_extents_obs.csv": sha256_file(raw1_p),
                "raw/axis2_rebuild_walltime_obs.csv": sha256_file(raw_p),
                "raw/axis4_overwrite_obs.csv": sha256_file(raw4_p),
                "raw/axis5_encode_memory_obs.csv": sha256_file(raw5_p),
                "raw/axis7_integrity_obs.csv": sha256_file(raw7_p),
                "summary/axis2_rebuild_walltime_summary.csv": sha256_file(sum_p),
                "summary/axis5_encode_memory_summary.csv": sha256_file(sum5_p),
                "summary/axis7_integrity_summary.csv": sha256_file(sum7_p),
            },
        }
        with open(os.path.join(td, "provenance_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest7, f)
        errs_neg7 = validate_results_dir(td, lock_p)
        for substr in (
            "requires explicit boolean alloc_wrap_enabled",
            "contradicts per-binary Lynx alloc_wrap_enabled",
            "does not match the exact 23 wrapped symbols",
            "Axis 2 DERIVED cpu_obs_table must reference axis2_rebuild_walltime_obs.csv",
            "binary flag verify_kat_passed must be '0' or '1'",
            "invalid nonnegative integer target_group",
            "actual_status='LYNX_INTEGRITY_FAILURE' != expected_status='LYNX_SUCCESS'",
            "requires explicit false_reject=='0'",
            "forged fault_pattern cannot expect LYNX_SUCCESS",
            "requires positive finite max(correct_ns, sha256_ns)",
            "summary s_effective_bytes=266240 != raw group s_effective_bytes=262144",
            "summary hot_path_alloc_max is empty despite populated raw Axis 5 audit columns",
            "summary detected_frac=1.5 out of [0, 1]",
        ):
            if not any(substr in e for e in errs_neg7):
                print(f"[validate_results_schema] Negative R4 gate missing {substr!r}: {errs_neg7}", file=sys.stderr)
                return 2

    print("[validate_results_schema] self-test PASS (all 8 raw + 8 summary schemas, strict row widths, finite floats, domains, alloc-audit, Axis7 0-mutation, timed FK, 16-col PK, nullability, cold_dram & manifest gates)")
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
