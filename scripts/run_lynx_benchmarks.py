#!/usr/bin/env python3
"""Lynx benchmark runner with quiet-host preflight and per-thread contamination monitor.

Implements:
  - bench/competitors.lock schema and commit pin validation.
  - Mode-B quiet-host preflight: sustained 1-min /proc/loadavg < 0.15 (default 30s)
    plus active competing-process scan across /proc/[0-9]*/comm and CPU deltas.
  - Per-thread external contamination monitor sampling BOTH /proc/stat per-CPU busy
    ticks AND per-thread /proc/<pid>/task/<tid>/stat (processor field #39 + utime/stime
    deltas across PID != bench_pid and bench_pid's own per-thread CPU deltas).
  - Explicit Mode-A --smoke-test mode (untimed build/correctness verification that records
    actual host loadavg and affinity without waiting 30s or publishing timed claims).
  - Aggregation of raw Axis 1/2/5 observation CSVs into schema-compliant summary CSVs
    (strictly enforcing p99 == "" when n_obs < 1000) and provenance_manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import validate_results_schema as vschema

COMPETING_COMMS: Set[str] = {
    "cmake",
    "ninja",
    "cc1plus",
    "cc1",
    "clang++",
    "clang",
    "clang-20",
    "ld.lld",
    "ld",
    "ctest",
    "lake",
    "lean",
    "con-ron",
    "nanoda",
    "libFuzzer",
    "astra",
    "codex",
}

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_loadavg_1m() -> float:
    with open("/proc/loadavg", "r", encoding="utf-8") as f:
        return float(f.read().split()[0])


def parse_proc_stat_line(stat_line: str) -> Optional[Tuple[int, str, int, int]]:
    """Parse /proc/<pid>/task/<tid>/stat safely even when comm contains spaces or ')'."""
    rparen = stat_line.rfind(")")
    lparen = stat_line.find("(")
    if lparen < 0 or rparen <= lparen:
        return None
    try:
        tid = int(stat_line[:lparen].strip())
        comm = stat_line[lparen + 1 : rparen]
        fields = stat_line[rparen + 2 :].split()
        # After ') ', field index 0 is state (field #3), index 11 is utime (#14),
        # index 12 is stime (#15), index 36 is processor (#39).
        if len(fields) < 37:
            return None
        utime = int(fields[11])
        stime = int(fields[12])
        processor = int(fields[36])
        return tid, comm, utime + stime, processor
    except ValueError:
        return None


def sample_proc_per_cpu_ticks() -> Dict[int, Tuple[int, int]]:
    """Return {cpu_id: (busy_ticks, total_ticks)} from /proc/stat."""
    out: Dict[int, Tuple[int, int]] = {}
    if not os.path.isfile("/proc/stat"):
        return out
    with open("/proc/stat", "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("cpu"):
                continue
            parts = line.split()
            if parts[0] == "cpu":
                continue
            try:
                cpu_id = int(parts[0][3:])
                nums = [int(x) for x in parts[1:]]
            except ValueError:
                continue
            if len(nums) < 4:
                continue
            idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
            total = sum(nums)
            out[cpu_id] = (total - idle, total)
    return out


def sample_all_threads() -> Dict[Tuple[int, int], Tuple[str, int, int]]:
    """Sample {(pid, tid): (comm, cpu_ticks, processor)} from /proc/<pid>/task/<tid>/stat."""
    snap: Dict[Tuple[int, int], Tuple[str, int, int]] = {}
    if not os.path.isdir("/proc"):
        return snap
    for pid_name in os.listdir("/proc"):
        if not pid_name.isdigit():
            continue
        pid = int(pid_name)
        task_dir = f"/proc/{pid}/task"
        try:
            tids = os.listdir(task_dir)
        except OSError:
            continue
        for tid_name in tids:
            if not tid_name.isdigit():
                continue
            stat_path = f"{task_dir}/{tid_name}/stat"
            try:
                with open(stat_path, "r", encoding="utf-8") as f:
                    parsed = parse_proc_stat_line(f.read())
            except OSError:
                continue
            if parsed is None:
                continue
            tid, comm, ticks, cpu = parsed
            snap[(pid, tid)] = (comm, ticks, cpu)
    return snap


def detect_active_competing_processes(sample_sec: float = 0.25) -> List[Tuple[int, str, int, int]]:
    """Return active competing threads [(pid, comm, delta_ticks, processor)] with delta_ticks > 0."""
    s0 = sample_all_threads()
    time.sleep(sample_sec)
    s1 = sample_all_threads()
    active: List[Tuple[int, str, int, int]] = []
    my_pid = os.getpid()
    for key, (comm, t1, cpu1) in s1.items():
        pid, _ = key
        if pid == my_pid:
            continue
        if comm in COMPETING_COMMS:
            t0 = s0.get(key, (comm, t1, cpu1))[1]
            dt = t1 - t0
            if dt > 0:
                active.append((pid, comm, dt, cpu1))
    return active


class PerCoreContaminationMonitor:
    """Monitors per-thread external CPU consumption on target cores while a benchmark runs."""

    def __init__(
        self,
        bench_pid: int,
        target_cpus: Set[int],
        max_ext_cpu_pct: float = 5.0,
        poll_interval_sec: float = 0.20,
    ) -> None:
        self.bench_pid = bench_pid
        self.target_cpus = set(target_cpus)
        self.max_ext_cpu_pct = max_ext_cpu_pct
        self.poll_interval_sec = poll_interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.max_observed_ext_pct: float = 0.0
        self.contaminated: bool = False
        self.events: List[Dict[str, object]] = []

    @staticmethod
    def evaluate_delta(
        bench_pid: int,
        target_cpus: Set[int],
        cpu_s0: Dict[int, Tuple[int, int]],
        cpu_s1: Dict[int, Tuple[int, int]],
        thr_s0: Dict[Tuple[int, int], Tuple[str, int, int]],
        thr_s1: Dict[Tuple[int, int], Tuple[str, int, int]],
        max_ext_cpu_pct: float,
    ) -> Tuple[float, List[Dict[str, object]]]:
        """Compute per-target-core external busy % from both per-thread and /proc/stat deltas."""
        ext_thread_ticks: Dict[int, int] = {c: 0 for c in target_cpus}
        bench_thread_ticks: Dict[int, int] = {c: 0 for c in target_cpus}
        offenders: Dict[int, List[str]] = {c: [] for c in target_cpus}
        self_pid = os.getpid()

        for key, (comm, t1, cpu1) in thr_s1.items():
            pid, _ = key
            prev = thr_s0.get(key)
            if prev is None:
                continue
            dt = t1 - prev[1]
            if dt <= 0:
                continue
            prev_cpu = prev[2]
            if pid == bench_pid:
                if cpu1 in target_cpus:
                    bench_thread_ticks[cpu1] += dt
                continue
            if pid == self_pid:
                continue
            if cpu1 in target_cpus or prev_cpu in target_cpus:
                hit_cpu = cpu1 if cpu1 in target_cpus else prev_cpu
                ext_thread_ticks[hit_cpu] += dt
                offenders[hit_cpu].append(f"{comm}({pid}):+{dt}t")

        worst_pct = 0.0
        events: List[Dict[str, object]] = []
        for cpu in sorted(target_cpus):
            if cpu not in cpu_s0 or cpu not in cpu_s1:
                continue
            busy_dt = max(0, cpu_s1[cpu][0] - cpu_s0[cpu][0])
            tot_dt = max(1, cpu_s1[cpu][1] - cpu_s0[cpu][1])
            stat_ext_dt = max(0, busy_dt - bench_thread_ticks[cpu])
            eff_ext_dt = max(ext_thread_ticks[cpu], stat_ext_dt)
            ext_pct = 100.0 * float(eff_ext_dt) / float(tot_dt)
            if ext_pct > worst_pct:
                worst_pct = ext_pct
            if ext_pct > max_ext_cpu_pct:
                events.append({
                    "cpu": cpu,
                    "ext_pct": round(ext_pct, 2),
                    "ext_thread_ticks": ext_thread_ticks[cpu],
                    "stat_ext_ticks": stat_ext_dt,
                    "offenders": offenders[cpu][:5],
                })
        return worst_pct, events

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        cpu_prev = sample_proc_per_cpu_ticks()
        thr_prev = sample_all_threads()
        while not self._stop.wait(self.poll_interval_sec):
            cpu_cur = sample_proc_per_cpu_ticks()
            thr_cur = sample_all_threads()
            worst_pct, evs = self.evaluate_delta(
                self.bench_pid,
                self.target_cpus,
                cpu_prev,
                cpu_cur,
                thr_prev,
                thr_cur,
                self.max_ext_cpu_pct,
            )
            if worst_pct > self.max_observed_ext_pct:
                self.max_observed_ext_pct = worst_pct
            if evs:
                self.contaminated = True
                self.events.extend(evs)
            cpu_prev = cpu_cur
            thr_prev = thr_cur


def validate_competitors_lock(lock_path: str) -> Dict[str, object]:
    with open(lock_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("schema_version") != "1.0.0":
        raise ValueError("competitors.lock schema_version must be 1.0.0")
    if data.get("master_seed") != 987:
        raise ValueError("competitors.lock master_seed must be 987")
    comps = {c["id"]: c for c in data.get("competitors", [])}
    required_ids = {
        "isal_rs",
        "isal_azure_lrc",
        "cheetah_rs_ec",
        "leopard2",
        "ceph_clay",
        "ceph_lrc",
        "less_fast26",
        "openec_lrc",
        "jerasure2",
        "klauspost_rs",
        "drboost_fast26",
    }
    missing = required_ids - set(comps.keys())
    if missing:
        raise ValueError(f"competitors.lock missing required competitors: {sorted(missing)}")
    for cid in required_ids - {"drboost_fast26"}:
        commit = comps[cid].get("commit", "")
        if not isinstance(commit, str) or not HEX40_RE.match(commit):
            raise ValueError(f"competitors.lock {cid} missing valid 40-hex commit SHA: {commit!r}")
    if len(comps["less_fast26"].get("mandatory_fairness_patches", [])) != 5:
        raise ValueError("less_fast26 must declare all 5 mandatory fairness patches")
    ceph_ref = comps["ceph_lrc"].get("ceph_d_h_plus_1_reference", {})
    if len(ceph_ref.get("verified_geometries", [])) != 4:
        raise ValueError("ceph_lrc must declare all 4 d=h+1 verified geometries")
    return data


def quiet_host_preflight(max_loadavg: float, hold_sec: float, smoke_test: bool) -> Dict[str, object]:
    load_now = read_loadavg_1m() if os.path.isfile("/proc/loadavg") else 0.0
    active_comp = detect_active_competing_processes(0.15)
    info: Dict[str, object] = {
        "mode": "mode_a_smoke_untimed" if smoke_test else "mode_b_quiet_timed",
        "initial_loadavg_1m": load_now,
        "max_loadavg_gate": max_loadavg,
        "quiet_hold_sec": 0.0 if smoke_test else hold_sec,
        "competing_processes_detected": [
            {"pid": p, "comm": c, "delta_ticks": dt, "cpu": cpu} for p, c, dt, cpu in active_comp
        ],
    }
    if smoke_test:
        return info

    if active_comp:
        raise RuntimeError(f"Quiet-host preflight FAILED: active competing processes {active_comp}")
    if load_now >= max_loadavg:
        raise RuntimeError(f"Quiet-host preflight FAILED: 1-min loadavg {load_now:.3f} >= {max_loadavg:.3f}")

    # Sustain loadavg < max_loadavg for hold_sec.
    deadline = time.monotonic() + hold_sec
    samples = [load_now]
    while time.monotonic() < deadline:
        time.sleep(min(2.0, max(0.1, deadline - time.monotonic())))
        cur = read_loadavg_1m()
        samples.append(cur)
        if cur >= max_loadavg:
            raise RuntimeError(f"Quiet-host hold FAILED: 1-min loadavg rose to {cur:.3f} >= {max_loadavg:.3f}")
    info["sustained_loadavg_max"] = max(samples)
    return info


def merge_csv_files(dst_path: str, src_paths: Sequence[str], expected_header: List[str]) -> int:
    rows_written = 0
    with open(dst_path, "w", encoding="utf-8", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=expected_header, lineterminator="\n")
        writer.writeheader()
        for sp in src_paths:
            if not os.path.isfile(sp):
                continue
            with open(sp, "r", encoding="utf-8", newline="") as in_f:
                rd = csv.DictReader(in_f)
                for row in rd:
                    writer.writerow({k: row.get(k, "") for k in expected_header})
                    rows_written += 1
    return rows_written


def percentile_sorted(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    if len(vals) == 1:
        return vals[0]
    idx = p * (len(vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    frac = idx - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def summarize_raw_axis(raw_csv: str, summary_csv: str, axis_num: int) -> int:
    summary_name = os.path.basename(summary_csv)
    hdr = vschema.SUMMARY_PREFIX_COLS + vschema.SUMMARY_PAIRED_COLS + vschema.SUMMARY_AXIS_TAIL_COLS[summary_name]
    groups: Dict[Tuple[str, ...], List[Dict[str, str]]] = {}

    if os.path.isfile(raw_csv):
        with open(raw_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                op = row.get("operation", "repair_io")
                key = (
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
                    row["status"],
                )
                groups.setdefault(key, []).append(row)

    written = 0
    with open(summary_csv, "w", encoding="utf-8", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=hdr, lineterminator="\n")
        writer.writeheader()
        for key, rows in sorted(groups.items()):
            r0 = rows[0]
            target_log_totals: List[float] = []
            target_sec_totals: List[float] = []
            target_max_exts: List[int] = []
            if axis_num == 1:
                metric_name = "sector_4k_bytes"
                # Group helper rows by (failure_mask, target_node) first so every statistic
                # reflects per-target total repair read B_sector(f) = sum_{i in H} B_sector,i!
                by_target: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
                for r in rows:
                    tkey = (r.get("failure_mask", ""), r.get("target_node", "0") or "0")
                    by_target.setdefault(tkey, []).append(r)
                for trows in by_target.values():
                    target_log_totals.append(sum(float(x["logical_bytes"]) for x in trows))
                    target_sec_totals.append(sum(float(x["sector_4k_bytes"]) for x in trows))
                    target_max_exts.append(max(int(x["extents_coalesced"]) for x in trows))
                vals = list(target_sec_totals)
                blocks = len(by_target)
            elif axis_num == 2:
                if r0["evidence_kind"] == "DERIVED":
                    metric_name = "model_wall_pipe_us"
                    vals = [float(r["model_wall_pipe_us"]) for r in rows if r.get("model_wall_pipe_us")]
                else:
                    metric_name = "total_cpu_ns"
                    vals = [float(r["total_cpu_ns"]) for r in rows]
                blocks = len({r["workload_block_id"] for r in rows})
            else:
                metric_name = "encode_ns"
                vals = [float(r["encode_ns"]) for r in rows]
                blocks = len({r["workload_block_id"] for r in rows})
            vals.sort()
            n_obs = len(vals)
            mean_v = statistics.fmean(vals) if vals else 0.0
            p50 = percentile_sorted(vals, 0.50)
            p25 = percentile_sorted(vals, 0.25)
            p75 = percentile_sorted(vals, 0.75)
            p90 = percentile_sorted(vals, 0.90)
            p95 = percentile_sorted(vals, 0.95)
            # Enforce BENCHMARK_SPEC.md section 5.1.3: p99 == "" whenever n_obs < 1000!
            p99_str = f"{percentile_sorted(vals, 0.99):.3f}" if n_obs >= 1000 else ""

            out = {c: "" for c in hdr}
            out.update({
                "schema_version": r0["schema_version"],
                "run_id": r0["run_id"],
                "cell_id": r0["cell_id"],
                "axis": str(axis_num),
                "geometry": r0["geometry"],
                "k": r0["k"],
                "n": r0["n"],
                "s_requested_bytes": r0["s_requested_bytes"],
                "s_effective_bytes": r0["s_effective_bytes"],
                "codec_id": r0["codec_id"],
                "adapter_variant": r0["adapter_variant"],
                "profile_id": r0["profile_id"],
                "layout_id": r0["layout_id"],
                "isa_requested": r0["isa_requested"],
                "isa_actual": r0["isa_actual"],
                "threads": r0["threads"],
                "cache_regime": r0["cache_regime"],
                "operation": key[10],
                "failure_class": r0["failure_class"],
                "evidence_kind": r0["evidence_kind"],
                "model_id": r0["model_id"],
                "status": r0["status"],
                "metric_name": metric_name,
                "n_obs": str(n_obs),
                "n_blocks": str(blocks),
                "mean": f"{mean_v:.3f}",
                "min": f"{vals[0]:.3f}" if vals else "0.000",
                "p50": f"{p50:.3f}",
                "iqr": f"{p75 - p25:.3f}",
                "p90": f"{p90:.3f}",
                "p95": f"{p95:.3f}",
                "p99": p99_str,
                "max": f"{vals[-1]:.3f}" if vals else "0.000",
                "p50_ci95_lo": "",
                "p50_ci95_hi": "",
                "p99_ci95_lo": "",
                "p99_ci95_hi": "",
                "baseline_codec_id": "",
                "baseline_config_id": "SELF",
            })

            if axis_num == 1:
                k_val = float(r0["k"])
                s_req = float(r0["s_requested_bytes"])
                s_eff = float(r0["s_effective_bytes"])
                mean_log = statistics.fmean(target_log_totals) if target_log_totals else 0.0
                mean_sec = statistics.fmean(target_sec_totals) if target_sec_totals else 0.0
                worst_sec = max(target_sec_totals) if target_sec_totals else 0.0
                mean_of_ratios = (
                    statistics.fmean((k_val * s_req / s) for s in target_sec_totals if s > 0)
                    if any(s > 0 for s in target_sec_totals)
                    else 0.0
                )
                target_max_exts.sort()
                out["phys_4k_cut_req_ratio_of_means"] = f"{(k_val * s_req / mean_sec):.4f}" if mean_sec > 0 else "0"
                out["phys_4k_cut_eff_ratio_of_means"] = f"{(k_val * s_eff / mean_sec):.4f}" if mean_sec > 0 else "0"
                out["phys_4k_cut_worst_target"] = f"{(k_val * s_req / worst_sec):.4f}" if worst_sec > 0 else "0"
                out["phys_4k_cut_mean_of_ratios"] = f"{mean_of_ratios:.4f}"
                out["logical_cut_ratio_of_means"] = f"{(k_val * s_req / mean_log):.4f}" if mean_log > 0 else "0"
                out["max_helper_extents_p50"] = str(target_max_exts[len(target_max_exts) // 2]) if target_max_exts else "0"
                out["max_helper_extents_max"] = str(target_max_exts[-1]) if target_max_exts else "0"
            elif axis_num == 2:
                out_b = float(r0["output_bytes"]) if r0.get("output_bytes") else 0.0
                cpu_vals = sorted(float(r["total_cpu_ns"]) for r in rows if r.get("total_cpu_ns"))
                cpu_p50 = percentile_sorted(cpu_vals, 0.50) if cpu_vals else 0.0
                out["cpu_goodput_target_gbs_p50"] = f"{(out_b / cpu_p50):.4f}" if cpu_p50 > 0 else "0"
                if r0["evidence_kind"] == "DERIVED":
                    mid = r0.get("model_id", "").lower()
                    net_us = sorted(float(r["model_net_star_us"]) for r in rows if r.get("model_net_star_us"))
                    pipe_us = sorted(float(r["model_wall_pipe_us"]) for r in rows if r.get("model_wall_pipe_us"))
                    ppr_us = sorted(float(r["model_wall_ppr_us"]) for r in rows if r.get("model_wall_ppr_us"))
                    net_ms_p50 = percentile_sorted(net_us, 0.50) * 1e-3 if net_us else 0.0
                    pipe_ms_p50 = percentile_sorted(pipe_us, 0.50) * 1e-3 if pipe_us else 0.0
                    ppr_ms_p50 = percentile_sorted(ppr_us, 0.50) * 1e-3 if ppr_us else 0.0
                    if "10g" in mid:
                        out["net_10g_star_ms_p50"] = f"{net_ms_p50:.4f}"
                    elif "100g" in mid:
                        out["net_100g_star_ms_p50"] = f"{net_ms_p50:.4f}"
                        out["nvme_gen5_100g_pipe_ms_p50"] = f"{pipe_ms_p50:.4f}"
                    elif "25g" in mid:
                        out["net_25g_star_ms_p50"] = f"{net_ms_p50:.4f}"
                        out["nvme_gen4_25g_pipe_ms_p50"] = f"{pipe_ms_p50:.4f}"
                        if ppr_ms_p50 > 0.0:
                            out["ppr_full_25g_ms_p50"] = f"{ppr_ms_p50:.4f}"
                out["kat_pass_count"] = str(sum(1 for r in rows if r.get("verify_kat_passed") == "1"))
                out["kat_total_count"] = str(n_obs)
            elif axis_num == 5:
                k_val = float(r0["k"])
                s_req = float(r0["s_requested_bytes"])
                out["encode_goodput_gbs_p50"] = f"{(k_val * s_req / p50):.4f}" if p50 > 0 else "0"
                out["hot_path_alloc_max"] = str(max(int(r.get("hot_path_alloc_count") or 0) for r in rows))
                out["hot_path_mmap_sbrk_max"] = str(max(int(r.get("hot_path_mmap_sbrk_count") or 0) for r in rows))
                out["peak_live_bytes"] = str(max(int(r.get("total_live_bytes_all_workers") or 0) for r in rows))
                out["kat_pass_count"] = str(sum(1 for r in rows if r.get("status") == "OK"))
                out["kat_total_count"] = str(n_obs)

            writer.writerow(out)
            written += 1
    return written


def build_diagnostics_report(
    raw1_csv: str,
    raw2_csv: str,
    raw5_csv: str,
    out_json: str,
    run_id: str,
    roofline_1t_gbs: float = 65.0,
    roofline_mt_gbs: float = 320.0,
) -> Dict[str, object]:
    """Emit per-profile Optimization Arena diagnostic breakdowns:
      1. 5-component timing breakdown (plan/sched/gather/exec/commit ns),
      2. logical vs 4 KiB physical sector overread ratio and exact cut ratios,
      3. effective memory BW vs host/Zen-5 roofline utilization %,
      4. per-node min/p50/p95/max + all/data/parity spread.
    """
    IoKey = Tuple[str, int, str, str, str, str]
    ProfKey = Tuple[str, int, str, str, str, str, str, int]

    def make_io_key(row: Dict[str, str]) -> IoKey:
        return (
            row.get("geometry", ""),
            int(row.get("s_requested_bytes") or 0),
            row.get("codec_id", ""),
            row.get("adapter_variant", ""),
            row.get("profile_id", ""),
            row.get("layout_id", ""),
        )

    def make_prof_key(row: Dict[str, str]) -> ProfKey:
        ik = make_io_key(row)
        return (
            ik[0], ik[1], ik[2], ik[3], ik[4], ik[5],
            row.get("isa_actual", ""),
            int(row.get("threads") or 1),
        )

    profiles: Dict[ProfKey, Dict[str, object]] = {}

    def get_entry(pkey: ProfKey, row: Dict[str, str]) -> Dict[str, object]:
        if pkey not in profiles:
            profiles[pkey] = {
                "cell_id": row.get("cell_id", ""),
                "geometry": pkey[0],
                "s_requested_bytes": pkey[1],
                "s_effective_bytes": int(row.get("s_effective_bytes") or 0),
                "codec_id": pkey[2],
                "adapter_variant": pkey[3],
                "profile_id": pkey[4],
                "layout_id": pkey[5],
                "isa_actual": pkey[6],
                "threads": pkey[7],
                "io_overread": {},
                "per_node_spread_shards": {},
                "timing_breakdown_ns": {},
                "roofline": {},
            }
        return profiles[pkey]

    # Axis 1: thread-independent logical vs 4 KiB physical sector overread + per-node spread.
    axis1_io_map: Dict[IoKey, Tuple[Dict[str, str], Dict[str, object], Dict[str, object]]] = {}
    if os.path.isfile(raw1_csv):
        by_io_target: Dict[Tuple[IoKey, int], List[Dict[str, str]]] = {}
        io_meta: Dict[IoKey, Dict[str, str]] = {}
        with open(raw1_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                ik = make_io_key(row)
                tnode = int(row.get("target_node") or 0)
                by_io_target.setdefault((ik, tnode), []).append(row)
                io_meta.setdefault(ik, row)
        for ik in sorted(io_meta.keys()):
            r0 = io_meta[ik]
            k_val = int(r0["k"])
            s_req = float(r0["s_requested_bytes"])
            s_eff = float(r0["s_effective_bytes"])
            all_log: List[float] = []
            all_sec: List[float] = []
            data_sec: List[float] = []
            par_sec: List[float] = []
            max_exts: List[int] = []
            for (ik2, tnode), trows in sorted(by_io_target.items()):
                if ik2 != ik:
                    continue
                l_sh = sum(float(x["logical_bytes"]) for x in trows) / s_req
                p_sh = sum(float(x["sector_4k_bytes"]) for x in trows) / s_req
                all_log.append(l_sh)
                all_sec.append(p_sh)
                if tnode < k_val:
                    data_sec.append(p_sh)
                else:
                    par_sec.append(p_sh)
                max_exts.append(max(int(x["extents_coalesced"]) for x in trows))
            all_sec_sorted = sorted(all_sec)
            mean_log = statistics.fmean(all_log) if all_log else 0.0
            mean_sec = statistics.fmean(all_sec) if all_sec else 0.0
            io_over = {
                "targets_measured": len(all_sec),
                "logical_mean_shards": round(mean_log, 4),
                "phys_4k_mean_shards": round(mean_sec, 4),
                "overread_ratio": round(mean_sec / mean_log, 4) if mean_log > 0 else 0.0,
                "phys_4k_cut_req": round(float(k_val) / mean_sec, 4) if mean_sec > 0 else 0.0,
                "phys_4k_cut_eff": round((float(k_val) * (s_eff / s_req)) / mean_sec, 4) if mean_sec > 0 else 0.0,
                "worst_node_shards": round(all_sec_sorted[-1], 4) if all_sec_sorted else 0.0,
            }
            spread = {
                "all_nodes_mean": round(mean_sec, 4),
                "data_nodes_mean": round(statistics.fmean(data_sec), 4) if data_sec else None,
                "parity_nodes_mean": round(statistics.fmean(par_sec), 4) if par_sec else None,
                "min": round(all_sec_sorted[0], 4) if all_sec_sorted else 0.0,
                "p50": round(percentile_sorted(all_sec_sorted, 0.50), 4) if all_sec_sorted else 0.0,
                "p95": round(percentile_sorted(all_sec_sorted, 0.95), 4) if all_sec_sorted else 0.0,
                "max": round(all_sec_sorted[-1], 4) if all_sec_sorted else 0.0,
                "max_helper_extents": max(max_exts) if max_exts else 0,
            }
            axis1_io_map[ik] = (r0, io_over, spread)

    # Axis 2: 5-component repair timing breakdown + effective memory BW vs roofline.
    if os.path.isfile(raw2_csv):
        by_pk2: Dict[ProfKey, List[Dict[str, str]]] = {}
        with open(raw2_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("evidence_kind") == "MEASURED" and row.get("status") == "OK":
                    by_pk2.setdefault(make_prof_key(row), []).append(row)
        for pk, rows in sorted(by_pk2.items()):
            r0 = rows[0]
            entry = get_entry(pk, r0)
            plan_p50 = percentile_sorted(sorted(float(r["plan_create_ns"]) for r in rows), 0.50)
            sched_p50 = percentile_sorted(sorted(float(r["sched_create_ns"]) for r in rows), 0.50)
            gather_p50 = percentile_sorted(sorted(float(r["gather_ns"]) for r in rows), 0.50)
            exec_p50 = percentile_sorted(sorted(float(r["exec_ns"]) for r in rows), 0.50)
            commit_p50 = percentile_sorted(sorted(float(r["commit_ns"]) for r in rows), 0.50)
            tot_p50 = percentile_sorted(sorted(float(r["total_cpu_ns"]) for r in rows), 0.50)
            dist_bytes = float(r0.get("distinct_accessed_bytes") or 0)
            threads = int(r0.get("threads") or 1)
            eff_bw = (dist_bytes / tot_p50) if tot_p50 > 0 else 0.0
            ref_roof = roofline_1t_gbs if threads <= 1 else roofline_mt_gbs
            entry["timing_breakdown_ns"] = {
                "plan_create_ns_p50": round(plan_p50, 2),
                "sched_create_ns_p50": round(sched_p50, 2),
                "gather_ns_p50": round(gather_p50, 2),
                "exec_ns_p50": round(exec_p50, 2),
                "commit_ns_p50": round(commit_p50, 2),
                "total_cpu_ns_p50": round(tot_p50, 2),
            }
            entry["roofline"] = {
                "operation": r0.get("operation", "repair"),
                "distinct_accessed_bytes": int(dist_bytes),
                "effective_mem_bw_gbs": round(eff_bw, 3),
                "roofline_ref_bw_gbs": ref_roof,
                "roofline_utilization_pct": round(100.0 * eff_bw / ref_roof, 2) if ref_roof > 0 else 0.0,
                "threads": threads,
            }

    # Axis 5: encode roofline & zero-alloc verification status.
    if os.path.isfile(raw5_csv):
        by_pk5: Dict[ProfKey, List[Dict[str, str]]] = {}
        with open(raw5_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("evidence_kind") == "MEASURED" and row.get("status") == "OK":
                    by_pk5.setdefault(make_prof_key(row), []).append(row)
        for pk, rows in sorted(by_pk5.items()):
            r0 = rows[0]
            entry = get_entry(pk, r0)
            enc_p50 = percentile_sorted(sorted(float(r["encode_ns"]) for r in rows), 0.50)
            dist_bytes = float(r0.get("distinct_accessed_bytes") or 0)
            threads = int(r0.get("threads") or 1)
            eff_bw = (dist_bytes / enc_p50) if enc_p50 > 0 else 0.0
            ref_roof = roofline_1t_gbs if threads <= 1 else roofline_mt_gbs
            entry["encode_roofline"] = {
                "operation": r0.get("operation", "encode"),
                "encode_ns_p50": round(enc_p50, 2),
                "effective_mem_bw_gbs": round(eff_bw, 3),
                "roofline_ref_bw_gbs": ref_roof,
                "roofline_utilization_pct": round(100.0 * eff_bw / ref_roof, 2) if ref_roof > 0 else 0.0,
                "hot_path_alloc_max": max(int(r.get("hot_path_alloc_count") or 0) for r in rows),
                "hot_path_mmap_sbrk_max": max(int(r.get("hot_path_mmap_sbrk_count") or 0) for r in rows),
            }

    # Join thread-independent Axis 1 I/O profiles onto every matching Axis 2/5 profile entry,
    # and include standalone Axis 1 profiles that have no Axis 2/5 CPU observations yet.
    attached_io: Set[IoKey] = set()
    for pk, entry in profiles.items():
        ik: IoKey = (pk[0], pk[1], pk[2], pk[3], pk[4], pk[5])
        if ik in axis1_io_map:
            _, io_over, spread = axis1_io_map[ik]
            entry["io_overread"] = dict(io_over)
            entry["per_node_spread_shards"] = dict(spread)
            attached_io.add(ik)
    for ik, (r0, io_over, spread) in sorted(axis1_io_map.items()):
        if ik not in attached_io:
            pk = make_prof_key(r0)
            entry = get_entry(pk, r0)
            entry["io_overread"] = dict(io_over)
            entry["per_node_spread_shards"] = dict(spread)

    report = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "roofline_reference_gbs": {"1T": roofline_1t_gbs, "MT": roofline_mt_gbs},
        "profile_count": len(profiles),
        "profiles": [profiles[k] for k in sorted(profiles.keys())],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    return report


def run_monitored_command(
    cmd: List[str],
    target_cpus: Set[int],
    max_ext_cpu_pct: float,
    smoke_test: bool,
) -> Dict[str, object]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    mon = PerCoreContaminationMonitor(proc.pid, target_cpus, max_ext_cpu_pct=max_ext_cpu_pct)
    mon.start()
    stdout, stderr = proc.communicate()
    mon.stop()
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}")
    if (not smoke_test) and mon.contaminated:
        raise RuntimeError(f"External CPU contamination > {max_ext_cpu_pct}% during {' '.join(cmd)}: {mon.events[:5]}")
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "max_observed_ext_cpu_pct": round(mon.max_observed_ext_pct, 2),
        "contaminated": mon.contaminated,
        "stdout_lines": len(stdout.splitlines()),
    }


def run_self_test(lock_path: str) -> int:
    # 1. Validate competitors.lock
    lock_data = validate_competitors_lock(lock_path)
    assert len(lock_data["competitors"]) >= 11

    # 2. Verify /proc/<pid>/task/<tid>/stat parser handles spaces & parens in comm
    # Fields after ') ': idx 0=state(#3), idx 11=utime(#14), idx 12=stime(#15), idx 36=processor(#39).
    sample_fields = ["R"] + ["0"] * 35 + ["34", "0", "0", "0"]
    sample_fields[11] = "100"
    sample_fields[12] = "25"
    sample_stat = f"12345 (Web (Content) 1) {' '.join(sample_fields)}"
    parsed = parse_proc_stat_line(sample_stat)
    assert parsed == (12345, "Web (Content) 1", 125, 34), parsed
    if os.path.isfile("/proc/self/stat"):
        with open("/proc/self/stat", "r", encoding="utf-8") as f:
            live = parse_proc_stat_line(f.read())
        assert live is not None and live[0] == os.getpid() and live[3] >= 0, live

    # 3. Verify PerCoreContaminationMonitor delta logic (clean vs contaminated)
    cpu0 = {32: (1000, 10000)}
    cpu1_clean = {32: (1100, 10100)}
    thr0 = {(5000, 5000): ("lynx_bench", 500, 32), (9999, 9999): ("python3", 200, 32)}
    thr1_clean = {(5000, 5000): ("lynx_bench", 600, 32), (9999, 9999): ("python3", 200, 32)}
    pct_c, ev_c = PerCoreContaminationMonitor.evaluate_delta(5000, {32}, cpu0, cpu1_clean, thr0, thr1_clean, 5.0)
    assert pct_c == 0.0 and not ev_c, (pct_c, ev_c)

    cpu1_dirty = {32: (1100, 10100)}
    thr1_dirty = {(5000, 5000): ("lynx_bench", 580, 32), (9999, 9999): ("python3", 220, 32)}
    pct_d, ev_d = PerCoreContaminationMonitor.evaluate_delta(5000, {32}, cpu0, cpu1_dirty, thr0, thr1_dirty, 5.0)
    assert pct_d == 20.0 and len(ev_d) == 1 and ev_d[0]["cpu"] == 32, (pct_d, ev_d)

    # 4. Run schema validator self-test
    assert vschema.run_self_test() == 0

    print("[run_lynx_benchmarks] self-test PASS (lockfile, /proc/task/stat parser, contamination monitor, schema)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Lynx dual-metric benchmarks and standalone competitor adapters.")
    ap.add_argument("--build-dir", default="", help="Directory containing built lynx_bench_harness and bench_adapter_*")
    ap.add_argument("--out-dir", default="", help="Output directory for raw/, summary/, provenance_manifest.json")
    ap.add_argument(
        "--lockfile",
        default=os.path.join(os.path.dirname(SCRIPT_DIR), "bench", "competitors.lock"),
        help="Path to bench/competitors.lock",
    )
    ap.add_argument("--run-id", default="", help="Unique benchmark run identifier")
    ap.add_argument("--threads", type=int, default=1, help="Worker thread count for MT harness probes")
    ap.add_argument("--max-loadavg", type=float, default=0.15, help="Quiet-host 1-min loadavg gate (Mode B)")
    ap.add_argument("--quiet-hold-sec", type=float, default=30.0, help="Sustained quiet hold duration in seconds")
    ap.add_argument("--max-ext-cpu-pct", type=float, default=5.0, help="Per-core external CPU contamination cap")
    ap.add_argument("--roofline-1t-gbs", type=float, default=65.0, help="Single-core DRAM roofline reference (GB/s)")
    ap.add_argument("--roofline-mt-gbs", type=float, default=320.0, help="Multi-core DRAM roofline reference (GB/s)")
    ap.add_argument("--smoke-test", action="store_true", help="Mode-A untimed correctness/schema smoke run")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-tests and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.lockfile)

    if not args.build_dir or not args.out_dir:
        ap.error("--build-dir and --out-dir are required unless --self-test is set")

    validate_competitors_lock(args.lockfile)
    preflight = quiet_host_preflight(args.max_loadavg, args.quiet_hold_sec, args.smoke_test)

    run_id = args.run_id or ("smoke_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    raw_dir = os.path.join(args.out_dir, "raw")
    sum_dir = os.path.join(args.out_dir, "summary")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(sum_dir, exist_ok=True)

    target_cpus: Set[int] = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else {0}
    pin_cpu = min(target_cpus)

    bin_search_dirs = [
        args.build_dir,
        os.path.join(args.build_dir, "bench"),
        os.path.join(args.build_dir, "bench", "adapters"),
    ]

    def find_bin(name: str) -> Optional[str]:
        for d in bin_search_dirs:
            cand = os.path.join(d, name)
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        return None

    ax1_parts: List[str] = []
    ax2_parts: List[str] = []
    ax5_parts: List[str] = []
    exec_reports: List[Dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="lynx_bench_parts_") as tmp_parts:
        harness_bin = find_bin("lynx_bench_harness")
        if harness_bin is None:
            raise FileNotFoundError(f"Could not find lynx_bench_harness under {args.build_dir}")
        h_dir = os.path.join(tmp_parts, "harness")
        os.makedirs(h_dir)
        cmd = [
            harness_bin,
            "--run-id", run_id,
            "--threads", str(args.threads),
            "--pin-cpu", str(pin_cpu),
            "--out-dir", h_dir,
        ]
        if args.smoke_test:
            cmd.append("--smoke")
        exec_reports.append(run_monitored_command(cmd, target_cpus, args.max_ext_cpu_pct, args.smoke_test))
        ax1_parts.append(os.path.join(h_dir, "axis1_io_extents_obs.csv"))
        ax2_parts.append(os.path.join(h_dir, "axis2_rebuild_walltime_obs.csv"))
        ax5_parts.append(os.path.join(h_dir, "axis5_encode_memory_obs.csv"))

        adapters = [
            "bench_adapter_lynx",
            "bench_adapter_clay_ref",
            "bench_adapter_less_incidence",
            "bench_adapter_cheetah",
            "bench_adapter_leopard",
            "bench_adapter_isal",
        ]
        for aname in adapters:
            abin = find_bin(aname)
            if abin is None:
                continue
            p1 = os.path.join(tmp_parts, f"{aname}_ax1.csv")
            p2 = os.path.join(tmp_parts, f"{aname}_ax2.csv")
            p5 = os.path.join(tmp_parts, f"{aname}_ax5.csv")
            acmd = [abin, "--run-id", run_id, "--pin-cpu", str(pin_cpu), "--out-axis1", p1, "--out-axis5", p5]
            if aname != "bench_adapter_lynx":
                acmd.extend(["--out-axis2", p2])
            if aname in ("bench_adapter_cheetah", "bench_adapter_leopard"):
                acmd.extend(["--threads", str(args.threads)])
            if args.smoke_test:
                acmd.append("--smoke")
            exec_reports.append(run_monitored_command(acmd, target_cpus, args.max_ext_cpu_pct, args.smoke_test))
            ax1_parts.append(p1)
            ax2_parts.append(p2)
            ax5_parts.append(p5)

        raw1 = os.path.join(raw_dir, "axis1_io_extents_obs.csv")
        raw2 = os.path.join(raw_dir, "axis2_rebuild_walltime_obs.csv")
        raw5 = os.path.join(raw_dir, "axis5_encode_memory_obs.csv")
        merge_csv_files(raw1, ax1_parts, vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis1_io_extents_obs.csv"])
        merge_csv_files(raw2, ax2_parts, vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis2_rebuild_walltime_obs.csv"])
        merge_csv_files(raw5, ax5_parts, vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis5_encode_memory_obs.csv"])

    sum1 = os.path.join(sum_dir, "axis1_io_extents_summary.csv")
    sum2 = os.path.join(sum_dir, "axis2_rebuild_walltime_summary.csv")
    sum5 = os.path.join(sum_dir, "axis5_encode_memory_summary.csv")
    summarize_raw_axis(raw1, sum1, 1)
    summarize_raw_axis(raw2, sum2, 2)
    summarize_raw_axis(raw5, sum5, 5)

    diag_path = os.path.join(args.out_dir, "diagnostics_report.json")
    build_diagnostics_report(
        raw1,
        raw2,
        raw5,
        diag_path,
        run_id,
        roofline_1t_gbs=args.roofline_1t_gbs,
        roofline_mt_gbs=args.roofline_mt_gbs,
    )

    manifest = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "utc_completed": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": 987,
        "competitors_lock_sha256": sha256_file(args.lockfile),
        "diagnostics_report_sha256": sha256_file(diag_path),
        "cli_invocation": sys.argv,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_affinity_cpuset": sorted(target_cpus),
        },
        "preflight": preflight,
        "wrapped_heap_and_vm_symbols": [
            "malloc", "calloc", "realloc", "reallocarray", "free",
            "posix_memalign", "aligned_alloc", "memalign", "valloc", "pvalloc",
            "_Znwm", "_Znam", "_ZnwmSt11align_val_t", "_ZnamSt11align_val_t",
            "_ZnwmRKSt9nothrow_t", "_ZnamRKSt9nothrow_t",
            "_ZnwmSt11align_val_tRKSt9nothrow_t", "_ZnamSt11align_val_tRKSt9nothrow_t",
            "mmap", "munmap", "mremap", "brk", "sbrk",
        ],
        "models": {
            "dft_g4_gray_bucket_4k": {
                "description": "Analytical 4 KiB sector union for 64+16 GROUPED_DFT G4 GRAY_BUCKET at 13,824,000 B",
                "sector_bytes": 4096,
            },
            "nvme_gen4_25g_star": {
                "description": "NVMe-Gen4 (3.5 GB/s, 500k IOPS, 75 us, Q=8) + 25 Gbps Star (92% eff, 25 us RPC)",
                "v_seq_gbs": 3.5,
                "i_rand_iops": 500000,
                "l_req_us": 75.0,
                "queue_depth": 8,
                "c_line_gbps": 25.0,
                "t_rpc_us": 25.0,
            },
            "nvme_gen5_100g_star": {
                "description": "NVMe-Gen5 (7.0 GB/s, 600k IOPS, 60 us, Q=32) + 100 Gbps Star (92% eff, 20 us RPC)",
                "v_seq_gbs": 7.0,
                "i_rand_iops": 600000,
                "l_req_us": 60.0,
                "queue_depth": 32,
                "c_line_gbps": 100.0,
                "t_rpc_us": 20.0,
            },
        },
        "executions": exec_reports,
        "csv_sha256": {
            "raw/axis1_io_extents_obs.csv": sha256_file(raw1),
            "raw/axis2_rebuild_walltime_obs.csv": sha256_file(raw2),
            "raw/axis5_encode_memory_obs.csv": sha256_file(raw5),
            "summary/axis1_io_extents_summary.csv": sha256_file(sum1),
            "summary/axis2_rebuild_walltime_summary.csv": sha256_file(sum2),
            "summary/axis5_encode_memory_summary.csv": sha256_file(sum5),
        },
    }
    manifest_path = os.path.join(args.out_dir, "provenance_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    errs = vschema.validate_results_dir(args.out_dir, args.lockfile)
    if errs:
        for e in errs:
            print(f"[SCHEMA ERROR] {e}", file=sys.stderr)
        return 2

    print(f"[run_lynx_benchmarks] PASS run_id={run_id} adapters={len(exec_reports)} schema_validated=1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
