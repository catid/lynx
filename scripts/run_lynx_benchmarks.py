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
import resource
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


def parse_proc_stat_line(stat_line: str) -> Optional[Tuple[int, str, int, int, str]]:
    """Parse /proc/<pid>/task/<tid>/stat safely even with spaces/parens/non-UTF8 in comm.

    Returns (tid, comm, cpu_ticks, processor, state).
    """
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
        state = fields[0]
        utime = int(fields[11])
        stime = int(fields[12])
        processor = int(fields[36])
        return tid, comm, utime + stime, processor, state
    except ValueError:
        return None


def is_kernel_thread_status_text(text: str) -> bool:
    """Return True iff /proc/<pid>/status describes a Linux kernel thread.

    Prefers the explicit `Kthread:` field (`1` -> kernel, `0` -> userspace) when present
    so PID-namespace userspace processes with PID 2 or PPid 2 are never misclassified.
    Falls back to `not has_vmsize` only when `Kthread:` is absent.
    """
    has_vmsize = False
    for line in text.splitlines():
        if line.startswith("Kthread:"):
            return line.split(":", 1)[1].strip() == "1"
        if line.startswith("VmSize:"):
            has_vmsize = True
    return not has_vmsize


def is_kernel_thread_pid(pid: int) -> bool:
    """Return True iff pid is a Linux kernel thread."""
    try:
        with open(f"/proc/{pid}/status", "rb") as f:
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return False
    return is_kernel_thread_status_text(text)


def own_ancestor_pids(
    start_pid: Optional[int] = None,
    ppid_reader=None,
) -> Set[int]:
    """Walk /proc/<pid>/status PPid chain to PID 1 so runner & harness ancestors (e.g. agy) are excluded."""
    cur = os.getpid() if start_pid is None else int(start_pid)
    ancestors: Set[int] = {cur}
    for _ in range(64):
        if cur <= 1:
            break
        ppid = 0
        if ppid_reader is not None:
            ppid = int(ppid_reader(cur) or 0)
        else:
            try:
                with open(f"/proc/{cur}/status", "rb") as f:
                    text = f.read().decode("utf-8", errors="replace")
                for line in text.splitlines():
                    if line.startswith("PPid:"):
                        ppid = int(line.split(":", 1)[1].strip())
                        break
            except (OSError, ValueError):
                ppid = os.getppid() if (start_pid is None and cur == os.getpid()) else 0
        if ppid <= 1 or ppid in ancestors:
            break
        ancestors.add(ppid)
        cur = ppid
    return ancestors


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


MAX_LINUX_CPU_ID = 65535


def parse_linux_cpu_list(spec: str) -> Set[int]:
    """Parse a Linux sysfs cpulist string such as '16,80' or '0-3,64-67'."""
    s = spec.strip()
    if not s:
        raise ValueError("Empty Linux CPU list")
    cpus: Set[int] = set()
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"Empty token in Linux CPU list: {spec!r}")
        if "-" in tok:
            bounds = tok.split("-")
            if len(bounds) != 2 or not (bounds[0].isascii() and bounds[0].isdigit()) or not (bounds[1].isascii() and bounds[1].isdigit()):
                raise ValueError(f"Invalid range in Linux CPU list: {tok!r}")
            lo, hi = int(bounds[0]), int(bounds[1])
            if lo > hi or hi > MAX_LINUX_CPU_ID:
                raise ValueError(f"Invalid or out-of-bounds range in Linux CPU list: {tok!r}")
            cpus.update(range(lo, hi + 1))
        else:
            if not (tok.isascii() and tok.isdigit()):
                raise ValueError(f"Invalid CPU id in Linux CPU list: {tok!r}")
            cid = int(tok)
            if cid > MAX_LINUX_CPU_ID:
                raise ValueError(f"Out-of-bounds CPU id in Linux CPU list: {tok!r}")
            cpus.add(cid)
    return cpus


def discover_smt_siblings(cpu_id: int, sysfs_root: str = "/sys/devices/system/cpu") -> Optional[Set[int]]:
    """Return {cpu_id} union its SMT thread siblings from Linux sysfs topology, or None on discovery failure."""
    cid = int(cpu_id)
    topo_path = os.path.join(sysfs_root, f"cpu{cid}", "topology", "thread_siblings_list")
    try:
        with open(topo_path, "r", encoding="utf-8") as f:
            parsed = parse_linux_cpu_list(f.read())
    except (OSError, ValueError):
        return None
    if cid not in parsed:
        return None
    return parsed


def resolve_monitored_cpus(
    affinity_cpus: Set[int],
    pin_cpu: int,
    threads: int,
    monitor_all_cpus: bool = False,
    smt_resolver=None,
    online_cpus: Optional[Set[int]] = None,
) -> Tuple[Set[int], Optional[bool]]:
    """Select the CPU set monitored by PerCoreContaminationMonitor and SMT discovery status.

    Returns `(monitored_cpus, smt_topology_discovered)`:
    - When `monitor_all_cpus` is True or `threads > 1`, monitors `set(affinity_cpus)` and
      returns `smt_topology_discovered = None` (narrowing not requested).
    - For 1T runs (`threads == 1` and not `monitor_all_cpus`), after global quiet-host
      preflight has passed, monitors strictly `{pin_cpu, smt_sibling}` when sysfs topology
      discovery succeeds (`smt_topology_discovered = True`), and fails CLOSED conservatively
      to `set(affinity_cpus)` (`smt_topology_discovered = False`) whenever sysfs topology is
      missing, unreadable, or malformed.
    """
    if monitor_all_cpus or threads > 1:
        return set(affinity_cpus), None
    cid = int(pin_cpu)
    resolver = smt_resolver if smt_resolver is not None else discover_smt_siblings
    try:
        raw = resolver(cid)
    except Exception:
        return set(affinity_cpus), False
    if raw is None:
        return set(affinity_cpus), False
    try:
        core_cpus: Set[int] = {int(c) for c in raw}
    except (TypeError, ValueError):
        return set(affinity_cpus), False
    if cid not in core_cpus:
        return set(affinity_cpus), False
    if online_cpus is not None and online_cpus:
        core_cpus = (core_cpus & set(online_cpus)) | {cid}
    return core_cpus, True


def sample_all_threads() -> Dict[Tuple[int, int], Tuple[str, int, int]]:
    """Sample {(pid, tid): (comm, cpu_ticks, processor)} from /proc/<pid>/task/<tid>/stat.

    Excludes zombie threads (state == 'Z') and decodes comm tolerating non-UTF8 bytes.
    """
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
                with open(stat_path, "rb") as f:
                    raw_line = f.read().decode("utf-8", errors="replace")
                parsed = parse_proc_stat_line(raw_line)
            except OSError:
                continue
            if parsed is None:
                continue
            tid, comm, ticks, cpu, state = parsed
            if state == "Z":
                continue
            snap[(pid, tid)] = (comm, ticks, cpu)
    return snap


def evaluate_competing_processes(
    s0: Dict[Tuple[int, int], Tuple[str, int, int]],
    s1: Dict[Tuple[int, int], Tuple[str, int, int]],
    my_pid: int,
    parent_pid: int,
    ext_busy_tick_threshold: int = 5,
    kthread_checker=None,
    exclude_pids: Optional[Set[int]] = None,
) -> List[Tuple[int, str, int, int]]:
    """Aggregate CPU tick deltas per external non-kernel PID (newly spawned threads use t0=0)."""
    if kthread_checker is None:
        kthread_checker = is_kernel_thread_pid
    excluded: Set[int] = {my_pid, parent_pid}
    if exclude_pids:
        excluded.update(exclude_pids)
    pid_totals: Dict[int, int] = {}
    pid_meta: Dict[int, Tuple[str, int]] = {}
    pid_has_known_comm: Set[int] = set()
    kthread_cache: Dict[int, bool] = {}

    for key, (comm, t1, cpu1) in s1.items():
        pid, _ = key
        if pid in excluded:
            continue
        if pid not in kthread_cache:
            kthread_cache[pid] = bool(kthread_checker(pid))
        if kthread_cache[pid]:
            continue
        # Newly spawned threads (absent in s0) start at t0 = 0 so bursts are never missed!
        t0 = s0[key][1] if key in s0 else 0
        dt = t1 - t0
        if dt <= 0:
            continue
        pid_totals[pid] = pid_totals.get(pid, 0) + dt
        if pid not in pid_meta or comm in COMPETING_COMMS:
            pid_meta[pid] = (comm, cpu1)
        if comm in COMPETING_COMMS:
            pid_has_known_comm.add(pid)

    active: List[Tuple[int, str, int, int]] = []
    for pid in sorted(pid_totals.keys()):
        dt_sum = pid_totals[pid]
        comm, cpu1 = pid_meta[pid]
        if pid in pid_has_known_comm or dt_sum >= ext_busy_tick_threshold:
            active.append((pid, comm, dt_sum, cpu1))
    return active


def detect_active_competing_processes(
    sample_sec: float = 0.25,
    ext_busy_tick_threshold: int = 5,
) -> List[Tuple[int, str, int, int]]:
    """Return active competing processes [(pid, comm, agg_delta_ticks, processor)]."""
    s0 = sample_all_threads()
    time.sleep(sample_sec)
    s1 = sample_all_threads()
    return evaluate_competing_processes(
        s0,
        s1,
        os.getpid(),
        os.getppid(),
        ext_busy_tick_threshold=ext_busy_tick_threshold,
        exclude_pids=own_ancestor_pids(),
    )


def rusage_delta_ticks(ut0: float, st0: float, ut1: float, st1: float, clk_tck: int) -> int:
    """Exact integer-microsecond child CPU tick delta (zero FP ceil over-credit like 10.000000000000004 -> 11)."""
    us0 = int(round(ut0 * 1_000_000.0)) + int(round(st0 * 1_000_000.0))
    us1 = int(round(ut1 * 1_000_000.0)) + int(round(st1 * 1_000_000.0))
    delta_us = max(0, us1 - us0)
    if delta_us == 0 or clk_tck <= 0:
        return 0
    return (delta_us * int(clk_tck) + 999_999) // 1_000_000


class PerCoreContaminationMonitor:
    """Monitors per-thread external CPU consumption on target cores while a benchmark runs."""

    def __init__(
        self,
        bench_pid: int,
        target_cpus: Set[int],
        max_ext_cpu_pct: float = 5.0,
        poll_interval_sec: float = 1.0,
        expected_bench_cpus: Optional[Set[int]] = None,
        exclude_pids: Optional[Set[int]] = None,
    ) -> None:
        self.bench_pid = bench_pid
        self.target_cpus = set(target_cpus)
        self.expected_bench_cpus: Set[int] = (
            set(expected_bench_cpus) & self.target_cpus if expected_bench_cpus is not None else set()
        )
        self.exclude_pids: Set[int] = (
            set(exclude_pids) if exclude_pids is not None else own_ancestor_pids()
        )
        self.max_ext_cpu_pct = max_ext_cpu_pct
        self.poll_interval_sec = poll_interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cpu_prev: Dict[int, Tuple[int, int]] = {}
        self._thr_prev: Dict[Tuple[int, int], Tuple[str, int, int]] = {}
        self._bench_ticks_accumulated: int = 0
        self._bench_observed_cpus: Set[int] = set()
        # Each interval: (disappeared_bench_cpus, is_final, [(cpu, raw_stat_ext_dt, ext_thr_dt, tot_dt, offenders), ...])
        self._provisional_intervals: List[
            Tuple[Set[int], bool, List[Tuple[int, int, int, int, List[str]]]]
        ] = []
        self.covered_cpus: Set[int] = set()
        self.missing_coverage_cpus: Set[int] = set()
        self.samples_evaluated: int = 0
        self.max_observed_ext_pct: float = 0.0
        self.contaminated: bool = False
        self.events: List[Dict[str, object]] = []

    @staticmethod
    def _quantized_stat_ext_dt(stat_ext_dt: int, ext_thr_dt: int, tot_dt: int) -> int:
        # On short (< 0.4s at HZ=100) intervals with zero observed external thread ticks,
        # tolerate 1 single Linux HZ=100 read-order jiffy quantization tick.
        if ext_thr_dt == 0 and tot_dt < 40 and stat_ext_dt <= 1:
            return 0
        return stat_ext_dt

    @staticmethod
    def _compute_interval_stats(
        bench_pid: int,
        target_cpus: Set[int],
        cpu_s0: Dict[int, Tuple[int, int]],
        cpu_s1: Dict[int, Tuple[int, int]],
        thr_s0: Dict[Tuple[int, int], Tuple[str, int, int]],
        thr_s1: Dict[Tuple[int, int], Tuple[str, int, int]],
        self_pid: Optional[int] = None,
        exclude_pids: Optional[Set[int]] = None,
    ) -> Tuple[Set[int], Set[int], Set[int], List[Tuple[int, int, int, int, List[str]]]]:
        """Compute per-target-core raw stat vs thread ticks for one interval.

        Returns (covered_cpus, bench_cpus_seen, disappeared_bench_cpus, per_cpu_rows) where each row is
        (cpu, raw_stat_ext_dt, ext_thread_dt, tot_dt, offenders).
        """
        stationary_ext_ticks: Dict[int, int] = {c: 0 for c in target_cpus}
        migrated_ext_ticks: Dict[int, int] = {c: 0 for c in target_cpus}
        bench_thread_ticks: Dict[int, int] = {c: 0 for c in target_cpus}
        stationary_offenders: Dict[int, List[str]] = {c: [] for c in target_cpus}
        migrated_offenders: Dict[int, List[str]] = {c: [] for c in target_cpus}
        bench_cpus_seen: Set[int] = set()
        disappeared_bench_cpus: Set[int] = set()
        if self_pid is None:
            self_pid = os.getpid()
        excl_pids: Set[int] = {self_pid}
        if exclude_pids:
            excl_pids.update(exclude_pids)

        for key, (_, _, cpu0) in thr_s0.items():
            pid, _ = key
            if pid == bench_pid and cpu0 in target_cpus:
                bench_cpus_seen.add(cpu0)
                if key not in thr_s1:
                    disappeared_bench_cpus.add(cpu0)

        for key, (comm, t1, cpu1) in thr_s1.items():
            pid, _ = key
            prev = thr_s0.get(key)
            # Newly spawned threads start at t0 = 0 so both new bench workers & short external threads are accounted!
            t0 = prev[1] if prev is not None else 0
            prev_cpu = prev[2] if prev is not None else cpu1
            if pid == bench_pid:
                if cpu1 in target_cpus:
                    bench_cpus_seen.add(cpu1)
                if prev_cpu in target_cpus:
                    bench_cpus_seen.add(prev_cpu)
            dt = t1 - t0
            if dt <= 0:
                continue
            if pid == bench_pid or pid in excl_pids:
                if cpu1 in target_cpus:
                    bench_thread_ticks[cpu1] += dt
                elif prev_cpu in target_cpus:
                    bench_thread_ticks[prev_cpu] += dt
                continue
            if is_kernel_thread_pid(pid):
                continue
            if cpu1 in target_cpus or prev_cpu in target_cpus:
                if cpu1 in target_cpus and prev_cpu == cpu1:
                    stationary_ext_ticks[cpu1] += dt
                    stationary_offenders[cpu1].append(f"{comm}({pid}):+{dt}t")
                else:
                    if cpu1 in target_cpus:
                        migrated_ext_ticks[cpu1] += dt
                        migrated_offenders[cpu1].append(f"{comm}({pid}):+{dt}t")
                    if prev_cpu in target_cpus and prev_cpu != cpu1:
                        migrated_ext_ticks[prev_cpu] += dt
                        migrated_offenders[prev_cpu].append(f"{comm}({pid}):+{dt}t")

        rows: List[Tuple[int, int, int, int, List[str]]] = []
        covered: Set[int] = set()
        for cpu in sorted(target_cpus):
            if cpu not in cpu_s0 or cpu not in cpu_s1:
                continue
            covered.add(cpu)
            busy_dt = max(0, cpu_s1[cpu][0] - cpu_s0[cpu][0])
            tot_dt = max(1, cpu_s1[cpu][1] - cpu_s0[cpu][1])
            raw_stat_ext_dt = max(0, busy_dt - bench_thread_ticks[cpu])
            stat_dt = stationary_ext_ticks[cpu]
            mig_room = max(0, raw_stat_ext_dt - stat_dt)
            mig_charged = min(migrated_ext_ticks[cpu], mig_room)
            ext_dt = stat_dt + mig_charged
            off_list = list(stationary_offenders[cpu])
            if mig_charged > 0:
                off_list.extend(migrated_offenders[cpu])
            rows.append((cpu, raw_stat_ext_dt, ext_dt, tot_dt, off_list))
        return covered, bench_cpus_seen, disappeared_bench_cpus, rows

    @staticmethod
    def evaluate_delta(
        bench_pid: int,
        target_cpus: Set[int],
        cpu_s0: Dict[int, Tuple[int, int]],
        cpu_s1: Dict[int, Tuple[int, int]],
        thr_s0: Dict[Tuple[int, int], Tuple[str, int, int]],
        thr_s1: Dict[Tuple[int, int], Tuple[str, int, int]],
        max_ext_cpu_pct: float,
        self_pid: Optional[int] = None,
        exited_bench_ticks_budget: int = 0,
        creditable_cpus: Optional[Set[int]] = None,
        exclude_pids: Optional[Set[int]] = None,
    ) -> Tuple[float, List[Dict[str, object]]]:
        """Compute per-target-core external busy % with strict CPU-attributed exited-child credit."""
        _, bench_cpus_seen, disappeared_cpus, rows = PerCoreContaminationMonitor._compute_interval_stats(
            bench_pid, target_cpus, cpu_s0, cpu_s1, thr_s0, thr_s1, self_pid=self_pid, exclude_pids=exclude_pids
        )
        if creditable_cpus is not None:
            eff_creditable = set(creditable_cpus) & target_cpus
        elif disappeared_cpus:
            eff_creditable = set(disappeared_cpus)
        elif not bench_cpus_seen and len(target_cpus) == 1:
            eff_creditable = set(target_cpus)
        else:
            eff_creditable = set()

        rem_exited_budget = max(0, int(exited_bench_ticks_budget))
        worst_pct = 0.0
        events: List[Dict[str, object]] = []
        eligible_unexplained_sum = 0
        eligible_credit_used = 0
        eligible_ext_sum = 0
        eligible_min_tot_dt: Optional[int] = None
        eligible_cpus_hit: List[int] = []
        for cpu, raw_stat_ext_dt, ext_thr_dt, tot_dt, off_list in rows:
            unexplained = max(0, raw_stat_ext_dt - ext_thr_dt)
            if cpu in eff_creditable:
                eligible_unexplained_sum += unexplained
                eligible_ext_sum += ext_thr_dt
                eligible_cpus_hit.append(cpu)
                eligible_min_tot_dt = tot_dt if eligible_min_tot_dt is None else min(eligible_min_tot_dt, tot_dt)
                if rem_exited_budget > 0:
                    credit = min(unexplained, rem_exited_budget)
                    rem_exited_budget -= credit
                    eligible_credit_used += credit
                    stat_ext_dt = raw_stat_ext_dt - credit
                else:
                    stat_ext_dt = raw_stat_ext_dt
            else:
                stat_ext_dt = raw_stat_ext_dt
            stat_ext_dt = PerCoreContaminationMonitor._quantized_stat_ext_dt(stat_ext_dt, ext_thr_dt, tot_dt)
            eff_ext_dt = max(ext_thr_dt, stat_ext_dt)
            ext_pct = 100.0 * float(eff_ext_dt) / float(tot_dt)
            if ext_pct > worst_pct:
                worst_pct = ext_pct
            if ext_pct > max_ext_cpu_pct:
                events.append({
                    "cpu": cpu,
                    "ext_pct": round(ext_pct, 2),
                    "ext_thread_ticks": ext_thr_dt,
                    "stat_ext_ticks": stat_ext_dt,
                    "offenders": off_list[:5],
                })
        if len(eligible_cpus_hit) > 1 and eligible_min_tot_dt is not None:
            pooled_stat_excess = PerCoreContaminationMonitor._quantized_stat_ext_dt(
                max(0, eligible_unexplained_sum - eligible_credit_used),
                eligible_ext_sum,
                eligible_min_tot_dt,
            )
            pooled_excess = pooled_stat_excess + eligible_ext_sum
            pooled_pct = 100.0 * float(pooled_excess) / float(eligible_min_tot_dt)
            if pooled_pct > worst_pct:
                worst_pct = pooled_pct
            if pooled_pct > max_ext_cpu_pct:
                events.append({
                    "cpu": eligible_cpus_hit[0],
                    "pooled_cpus": sorted(eligible_cpus_hit),
                    "ext_pct": round(pooled_pct, 2),
                    "ext_thread_ticks": eligible_ext_sum,
                    "stat_ext_ticks": pooled_stat_excess,
                    "offenders": [],
                })
        return worst_pct, events

    def _record_sample(
        self,
        cpu_cur: Dict[int, Tuple[int, int]],
        thr_cur: Dict[Tuple[int, int], Tuple[str, int, int]],
        defer_stat_only: bool = True,
        is_final: bool = False,
    ) -> None:
        for key, (_, t1, cpu1) in thr_cur.items():
            if key[0] == self.bench_pid:
                if cpu1 in self.target_cpus:
                    self._bench_observed_cpus.add(cpu1)
                prev = self._thr_prev.get(key)
                t0 = prev[1] if prev is not None else 0
                if t1 > t0:
                    self._bench_ticks_accumulated += (t1 - t0)
        covered, bench_cpus_seen, disappeared_cpus, rows = self._compute_interval_stats(
            self.bench_pid,
            self.target_cpus,
            self._cpu_prev,
            cpu_cur,
            self._thr_prev,
            thr_cur,
            exclude_pids=self.exclude_pids,
        )
        self._bench_observed_cpus.update(bench_cpus_seen)
        self.covered_cpus.update(covered)
        missing_now = self.target_cpus - covered
        if missing_now:
            self.missing_coverage_cpus.update(missing_now)
        if covered:
            self.samples_evaluated += 1
        interval_prov_rows: List[Tuple[int, int, int, int, List[str]]] = []
        for cpu, raw_stat_ext_dt, ext_thr_dt, tot_dt, off_list in rows:
            # Direct external thread activity immediately triggers contamination without waiting for stop().
            direct_pct = 100.0 * float(ext_thr_dt) / float(tot_dt)
            if direct_pct > self.max_observed_ext_pct:
                self.max_observed_ext_pct = direct_pct
            if direct_pct > self.max_ext_cpu_pct:
                self.contaminated = True
                self.events.append({
                    "cpu": cpu,
                    "ext_pct": round(direct_pct, 2),
                    "ext_thread_ticks": ext_thr_dt,
                    "stat_ext_ticks": raw_stat_ext_dt,
                    "offenders": off_list[:5],
                })
            elif raw_stat_ext_dt > ext_thr_dt:
                if defer_stat_only:
                    interval_prov_rows.append((cpu, raw_stat_ext_dt, ext_thr_dt, tot_dt, off_list))
                else:
                    q_stat = self._quantized_stat_ext_dt(raw_stat_ext_dt, ext_thr_dt, tot_dt)
                    eff_pct = 100.0 * float(max(ext_thr_dt, q_stat)) / float(tot_dt)
                    if eff_pct > self.max_observed_ext_pct:
                        self.max_observed_ext_pct = eff_pct
                    if eff_pct > self.max_ext_cpu_pct:
                        self.contaminated = True
                        self.events.append({
                            "cpu": cpu,
                            "ext_pct": round(eff_pct, 2),
                            "ext_thread_ticks": ext_thr_dt,
                            "stat_ext_ticks": q_stat,
                            "offenders": off_list[:5],
                        })
        if defer_stat_only and interval_prov_rows:
            self._provisional_intervals.append((set(disappeared_cpus), is_final, interval_prov_rows))
        self._cpu_prev = cpu_cur
        self._thr_prev = thr_cur

    def _reconcile_provisional_residuals(self, unaccounted_bench_ticks: int) -> None:
        rem_budget = max(0, int(unaccounted_bench_ticks))
        fallback_expected = (
            set(self.expected_bench_cpus)
            if self.expected_bench_cpus
            else (set(self.target_cpus) if len(self.target_cpus) == 1 else set())
        )
        for disapp_cpus, is_final, interval_rows in self._provisional_intervals:
            # Credit ONLY CPUs where a benchmark worker disappeared in this exact interval, or
            # (on the final snapshot when no poll ever observed the child) the exact pinned CPU set.
            eligible_cpus = set(disapp_cpus)
            if not eligible_cpus and is_final and not self._bench_observed_cpus:
                eligible_cpus = set(fallback_expected)
            eligible_unexplained_sum = 0
            eligible_credit_used = 0
            eligible_ext_sum = 0
            eligible_min_tot_dt: Optional[int] = None
            eligible_cpus_hit: List[int] = []
            for cpu, raw_stat_ext_dt, ext_thr_dt, tot_dt, off_list in interval_rows:
                unexplained = max(0, raw_stat_ext_dt - ext_thr_dt)
                if cpu in eligible_cpus:
                    eligible_unexplained_sum += unexplained
                    eligible_ext_sum += ext_thr_dt
                    eligible_cpus_hit.append(cpu)
                    eligible_min_tot_dt = tot_dt if eligible_min_tot_dt is None else min(eligible_min_tot_dt, tot_dt)
                    if rem_budget > 0:
                        credit = min(unexplained, rem_budget)
                        rem_budget -= credit
                        eligible_credit_used += credit
                        stat_ext_dt = raw_stat_ext_dt - credit
                    else:
                        stat_ext_dt = raw_stat_ext_dt
                else:
                    stat_ext_dt = raw_stat_ext_dt
                stat_ext_dt = self._quantized_stat_ext_dt(stat_ext_dt, ext_thr_dt, tot_dt)
                eff_ext_dt = max(ext_thr_dt, stat_ext_dt)
                ext_pct = 100.0 * float(eff_ext_dt) / float(tot_dt)
                if ext_pct > self.max_observed_ext_pct:
                    self.max_observed_ext_pct = ext_pct
                if ext_pct > self.max_ext_cpu_pct:
                    self.contaminated = True
                    self.events.append({
                        "cpu": cpu,
                        "ext_pct": round(ext_pct, 2),
                        "ext_thread_ticks": ext_thr_dt,
                        "stat_ext_ticks": stat_ext_dt,
                        "offenders": off_list[:5],
                    })
            # Pooled-excess guard prevents smearing aggregate excess across multiple disappearing CPUs.
            if len(eligible_cpus_hit) > 1 and eligible_min_tot_dt is not None:
                pooled_stat_excess = self._quantized_stat_ext_dt(
                    max(0, eligible_unexplained_sum - eligible_credit_used),
                    eligible_ext_sum,
                    eligible_min_tot_dt,
                )
                pooled_excess = pooled_stat_excess + eligible_ext_sum
                pooled_pct = 100.0 * float(pooled_excess) / float(eligible_min_tot_dt)
                if pooled_pct > self.max_observed_ext_pct:
                    self.max_observed_ext_pct = pooled_pct
                if pooled_pct > self.max_ext_cpu_pct:
                    self.contaminated = True
                    self.events.append({
                        "cpu": eligible_cpus_hit[0],
                        "pooled_cpus": sorted(eligible_cpus_hit),
                        "ext_pct": round(pooled_pct, 2),
                        "ext_thread_ticks": eligible_ext_sum,
                        "stat_ext_ticks": pooled_stat_excess,
                        "offenders": [],
                    })
        self._provisional_intervals.clear()

    def start(
        self,
        baseline_cpu: Optional[Dict[int, Tuple[int, int]]] = None,
        baseline_thr: Optional[Dict[Tuple[int, int], Tuple[str, int, int]]] = None,
    ) -> None:
        self._cpu_prev = baseline_cpu if baseline_cpu is not None else sample_proc_per_cpu_ticks()
        self._thr_prev = baseline_thr if baseline_thr is not None else sample_all_threads()
        self._bench_ticks_accumulated = 0
        self._bench_observed_cpus.clear()
        self._provisional_intervals.clear()
        self.covered_cpus.clear()
        self.missing_coverage_cpus.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self, final_bench_total_ticks: Optional[int] = None) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        # Always evaluate a guaranteed final snapshot so even <200ms commands never fail open with 0 samples!
        cpu_cur = sample_proc_per_cpu_ticks()
        thr_cur = sample_all_threads()
        self._record_sample(cpu_cur, thr_cur, defer_stat_only=True, is_final=True)
        unaccounted = 0
        if final_bench_total_ticks is not None and final_bench_total_ticks > 0:
            unaccounted = max(0, int(final_bench_total_ticks) - self._bench_ticks_accumulated)
        self._reconcile_provisional_residuals(unaccounted)

    def _run(self) -> None:
        while not self._stop.wait(self.poll_interval_sec):
            self._record_sample(sample_proc_per_cpu_ticks(), sample_all_threads(), defer_stat_only=True, is_final=False)


def validate_competitors_lock(lock_path: str) -> Dict[str, object]:
    with open(lock_path, "r", encoding="utf-8") as f:
        data = json.load(
            f, parse_constant=vschema._reject_nonfinite_json, parse_float=vschema._parse_finite_float
        )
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

    # Sustain loadavg < max_loadavg for hold_sec and re-verify 0 competing processes at end.
    deadline = time.monotonic() + hold_sec
    samples = [load_now]
    while time.monotonic() < deadline:
        time.sleep(min(2.0, max(0.1, deadline - time.monotonic())))
        cur = read_loadavg_1m()
        samples.append(cur)
        if cur >= max_loadavg:
            raise RuntimeError(f"Quiet-host hold FAILED: 1-min loadavg rose to {cur:.3f} >= {max_loadavg:.3f}")
    post_comp = detect_active_competing_processes(0.20)
    if post_comp:
        raise RuntimeError(f"Quiet-host hold FAILED: competing processes appeared {post_comp}")
    info["sustained_loadavg_max"] = max(samples)
    return info


def merge_csv_files(dst_path: str, src_paths: Sequence[str], expected_header: List[str]) -> int:
    """Strictly merge declared adapter CSVs; fail closed on missing, empty, or malformed parts."""
    rows_written = 0
    exp_len = len(expected_header)
    with open(dst_path, "w", encoding="utf-8", newline="") as out_f:
        writer = csv.writer(out_f, lineterminator="\n")
        writer.writerow(expected_header)
        for sp in src_paths:
            if not os.path.isfile(sp):
                raise FileNotFoundError(f"Expected adapter CSV missing: {sp}")
            with open(sp, "r", encoding="utf-8", newline="") as in_f:
                rdr = csv.reader(in_f)
                src_hdr = next(rdr, None)
                if src_hdr is None:
                    raise ValueError(f"Expected adapter CSV is empty/headerless: {sp}")
                if src_hdr != expected_header:
                    raise ValueError(
                        f"CSV header mismatch in {sp}: got {len(src_hdr)} cols, expected {exp_len} cols"
                    )
                for line_no, cells in enumerate(rdr, start=2):
                    if len(cells) != exp_len:
                        raise ValueError(
                            f"CSV row width mismatch in {sp}:{line_no}: got {len(cells)} fields, expected {exp_len}"
                        )
                    writer.writerow(cells)
                    rows_written += 1
    return rows_written


def _safe_nonneg_float(val: Optional[str]) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
    except ValueError:
        return None
    if not math.isfinite(fv) or fv < 0.0:
        return None
    return fv


def _safe_pos_float(val: Optional[str]) -> Optional[float]:
    fv = _safe_nonneg_float(val)
    if fv is None or fv <= 0.0:
        return None
    return fv


def _safe_int(val: Optional[str], default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


def axis7_forged_reject_ns_opt(row: Dict[str, str]) -> Optional[float]:
    """Shared forged-digest rejection latency metric used identically by validator, CSV, and JSON."""
    return vschema.axis7_forged_reject_ns_opt(row)


def axis7_trial_passed(row: Dict[str, str]) -> bool:
    """Shared strict Axis 7 integrity predicate matching validate_results_schema.py identically."""
    return vschema.axis7_trial_passed(row)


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
                pk16 = vschema.raw_summary_pk_key(row, axis_num)
                groups.setdefault(pk16, []).append(row)

    written = 0
    with open(summary_csv, "w", encoding="utf-8", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=hdr, lineterminator="\n")
        writer.writeheader()
        for pk16, rows in sorted(groups.items()):
            seff_vals = {r.get("s_effective_bytes", "") for r in rows}
            if len(seff_vals) > 1:
                raise ValueError(
                    f"Mixed s_effective_bytes {sorted(seff_vals)} inside summary PK group {pk16} in {raw_csv}"
                )
            st_vals = {r.get("status", "") for r in rows}
            if len(st_vals) > 1:
                raise ValueError(
                    f"Mixed status {sorted(st_vals)} inside summary PK group {pk16} in {raw_csv}"
                )
            r0 = rows[0]
            op_name = pk16[10]
            metric_name = pk16[14]
            target_log_totals: List[float] = []
            target_sec_totals: List[float] = []
            target_max_exts: List[int] = []
            if axis_num == 1:
                # Group helper rows by (failure_mask, target_node) first so every statistic
                # reflects per-target total repair read B_sector(f) = sum_{i in H} B_sector,i!
                by_target: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
                for r in rows:
                    tkey = (r.get("failure_mask", ""), r.get("target_node", "0") or "0")
                    by_target.setdefault(tkey, []).append(r)
                for trows in by_target.values():
                    log_vals = [v for v in (_safe_nonneg_float(x.get("logical_bytes")) for x in trows) if v is not None]
                    sec_vals = [v for v in (_safe_nonneg_float(x.get("sector_4k_bytes")) for x in trows) if v is not None]
                    ext_vals = [_safe_int(x.get("extents_coalesced"), 0) for x in trows if x.get("extents_coalesced", "") != ""]
                    if sec_vals:
                        target_log_totals.append(sum(log_vals))
                        target_sec_totals.append(sum(sec_vals))
                        target_max_exts.append(max(ext_vals) if ext_vals else 0)
                vals = list(target_sec_totals)
                blocks = len(by_target)
            elif axis_num == 2:
                if r0["evidence_kind"] == "DERIVED":
                    vals = [v for v in (_safe_nonneg_float(r.get("model_wall_pipe_us")) for r in rows) if v is not None]
                else:
                    vals = [v for v in (_safe_nonneg_float(r.get("total_cpu_ns")) for r in rows) if v is not None]
                blocks = len({r["workload_block_id"] for r in rows})
            elif axis_num == 4:
                vals = [v for v in (_safe_nonneg_float(r.get("parity_sectors_bP")) for r in rows) if v is not None]
                blocks = len({(r["data_node"], r["write_offset_bytes"]) for r in rows})
            elif axis_num == 7:
                if metric_name == "forged_reject_ns":
                    vals = [v for v in (axis7_forged_reject_ns_opt(r) for r in rows) if v is not None]
                elif metric_name == "heal_wall_ns":
                    vals = [v for v in (_safe_nonneg_float(r.get("correct_ns")) for r in rows) if v is not None]
                else:
                    vals = [v for v in (_safe_nonneg_float(r.get("sha256_ns")) for r in rows) if v is not None]
                blocks = len({r["workload_block_id"] for r in rows})
            else:
                vals = [v for v in (_safe_nonneg_float(r.get("encode_ns")) for r in rows) if v is not None]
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
                "operation": op_name,
                "failure_class": r0["failure_class"],
                "evidence_kind": r0["evidence_kind"],
                "model_id": r0["model_id"],
                "status": r0["status"],
                "metric_name": metric_name,
                "n_obs": str(n_obs),
                "n_blocks": str(blocks),
                "mean": f"{mean_v:.3f}" if vals else "",
                "min": f"{vals[0]:.3f}" if vals else "",
                "p50": f"{p50:.3f}" if vals else "",
                "iqr": f"{p75 - p25:.3f}" if vals else "",
                "p90": f"{p90:.3f}" if vals else "",
                "p95": f"{p95:.3f}" if vals else "",
                "p99": p99_str,
                "max": f"{vals[-1]:.3f}" if vals else "",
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
                target_max_exts_f = [float(x) for x in target_max_exts]
                out["phys_4k_cut_req_ratio_of_means"] = f"{(k_val * s_req / mean_sec):.4f}" if mean_sec > 0 else "0"
                out["phys_4k_cut_eff_ratio_of_means"] = f"{(k_val * s_eff / mean_sec):.4f}" if mean_sec > 0 else "0"
                out["phys_4k_cut_worst_target"] = f"{(k_val * s_req / worst_sec):.4f}" if worst_sec > 0 else "0"
                out["phys_4k_cut_mean_of_ratios"] = f"{mean_of_ratios:.4f}"
                out["logical_cut_ratio_of_means"] = f"{(k_val * s_req / mean_log):.4f}" if mean_log > 0 else "0"
                out["max_helper_extents_p50"] = f"{int(round(percentile_sorted(target_max_exts_f, 0.50)))}" if target_max_exts_f else "0"
                out["max_helper_extents_max"] = str(target_max_exts[-1]) if target_max_exts else "0"
            elif axis_num == 2:
                out_b = _safe_nonneg_float(r0.get("output_bytes")) or 0.0
                cpu_vals = sorted(v for v in (_safe_pos_float(r.get("total_cpu_ns")) for r in rows) if v is not None)
                cpu_p50 = percentile_sorted(cpu_vals, 0.50) if cpu_vals else 0.0
                out["cpu_goodput_target_gbs_p50"] = f"{(out_b / cpu_p50):.4f}" if cpu_p50 > 0 else "0"
                if r0["evidence_kind"] == "DERIVED":
                    mid = r0.get("model_id", "").lower()
                    net_us = sorted(v for v in (_safe_nonneg_float(r.get("model_net_star_us")) for r in rows) if v is not None)
                    pipe_us = sorted(v for v in (_safe_nonneg_float(r.get("model_wall_pipe_us")) for r in rows) if v is not None)
                    ppr_us = sorted(v for v in (_safe_nonneg_float(r.get("model_wall_ppr_us")) for r in rows) if v is not None)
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
                def _ax2_kat_ok(r: Dict[str, str]) -> bool:
                    if r.get("status") != "OK" or r.get("verify_kat_passed") != "1":
                        return False
                    if _safe_pos_float(r.get("total_cpu_ns")) is None:
                        return False
                    if r.get("evidence_kind") == "DERIVED" and _safe_pos_float(r.get("model_wall_pipe_us")) is None:
                        return False
                    return True

                out["kat_pass_count"] = str(sum(1 for r in rows if _ax2_kat_ok(r)))
                out["kat_total_count"] = str(len(rows))
            elif axis_num == 4:
                bp_vals = [v for v in (_safe_nonneg_float(r.get("parity_sectors_bP")) for r in rows) if v is not None]
                amp_tot = [v for v in (_safe_nonneg_float(r.get("amp_total_parity")) for r in rows) if v is not None]
                amp_tch = [v for v in (_safe_nonneg_float(r.get("amp_touched_parity")) for r in rows) if v is not None]
                out["parity_sectors_bP_mean"] = f"{statistics.fmean(bp_vals):.4f}" if bp_vals else "0"
                out["parity_sectors_bP_max"] = f"{max(bp_vals):.4f}" if bp_vals else "0"
                out["amp_total_parity_mean"] = f"{statistics.fmean(amp_tot):.4f}" if amp_tot else "0"
                out["amp_touched_parity_mean"] = f"{statistics.fmean(amp_tch):.4f}" if amp_tch else "0"
                out["delta_goodput_gbs_p50"] = "0.0000"
            elif axis_num == 5:
                k_val = float(r0["k"])
                s_req = float(r0["s_requested_bytes"])
                thr_val = float(r0.get("threads") or 1)
                out_bytes_enc = (thr_val * s_req) if op_name == "xor_diff_micro" else (k_val * s_req)
                out["encode_goodput_gbs_p50"] = f"{(out_bytes_enc / p50):.4f}" if (vals and p50 > 0) else "0"
                alloc_vals = [_safe_int(r["hot_path_alloc_count"]) for r in rows if r.get("hot_path_alloc_count", "") != ""]
                vm_vals = [_safe_int(r["hot_path_mmap_sbrk_count"]) for r in rows if r.get("hot_path_mmap_sbrk_count", "") != ""]
                out["hot_path_alloc_max"] = str(max(alloc_vals)) if alloc_vals else ""
                out["hot_path_mmap_sbrk_max"] = str(max(vm_vals)) if vm_vals else ""
                out["peak_live_bytes"] = str(max(_safe_int(r.get("total_live_bytes_all_workers"), 0) for r in rows))
                out["kat_pass_count"] = str(
                    sum(1 for r in rows if r.get("status") == "OK" and _safe_pos_float(r.get("encode_ns")) is not None)
                )
                out["kat_total_count"] = str(len(rows))
            elif axis_num == 7:
                det_cnt = sum(_safe_int(r.get("detected_count"), 0) for r in rows)
                tot_cnt = max(1, len(rows))
                rec_rows = [
                    r for r in rows
                    if r.get("expected_status") == "LYNX_SUCCESS"
                    and (_safe_int(r.get("e_injected"), 0) > 0 or _safe_int(r.get("s_injected"), 0) > 0)
                ]
                out["detected_frac"] = f"{(float(det_cnt) / float(tot_cnt)):.4f}"
                out["blind_spot_frac_of_read"] = "0.0000"
                out["phys_overread_unchecked_bytes_mean"] = f"{statistics.fmean(_safe_nonneg_float(r.get('phys_overread_unchecked_bytes')) or 0.0 for r in rows):.2f}"
                if rec_rows:
                    rec_ok = sum(1 for r in rec_rows if axis7_trial_passed(r))
                    out["within_radius_recovery_rate"] = f"{(float(rec_ok) / float(len(rec_rows))):.4f}"
                else:
                    out["within_radius_recovery_rate"] = ""
                out["heal_speedup_vs_rs_p50"] = ""
                out["max_rejected_mutated_bytes"] = str(max(_safe_int(r.get("changed_payload_bytes"), 0) for r in rows))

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
    raw4_csv: str = "",
    raw7_csv: str = "",
) -> Dict[str, object]:
    """Emit Anti-Greedy Optimization Arena diagnostic breakdowns (ZERO candidate pruning):
      1. 5-component timing breakdown (plan/sched/gather/exec/commit ns) per operation,
      2. logical vs 4 KiB physical sector overread ratio, cut ratios & write amplification,
      3. effective memory BW vs host/Zen-5 roofline utilization % & multi-ISA ladder,
      4. per-node min/p50/p95/max + all/data/parity spread + workspace/table RAM + VTC status,
      5. per-candidate arena_analysis highlighting BOTH worst_bottleneck_cliff AND strongest_flagship_shape.
    """
    IoKey = Tuple[str, int, int, str, str, str, str]
    ProfKey = Tuple[str, int, int, str, str, str, str, str, int, str]

    def make_io_key(row: Dict[str, str]) -> IoKey:
        return (
            row.get("geometry", ""),
            _safe_int(row.get("s_requested_bytes"), 0),
            _safe_int(row.get("s_effective_bytes"), 0),
            row.get("codec_id", ""),
            row.get("adapter_variant", ""),
            row.get("profile_id", ""),
            row.get("layout_id", ""),
        )

    def make_prof_key(row: Dict[str, str]) -> ProfKey:
        ik = make_io_key(row)
        return (
            ik[0], ik[1], ik[2], ik[3], ik[4], ik[5], ik[6],
            row.get("isa_actual", ""),
            _safe_int(row.get("threads"), 1),
            row.get("cache_regime", "io_geometry"),
        )

    profiles: Dict[ProfKey, Dict[str, object]] = {}

    def get_entry(pkey: ProfKey, row: Dict[str, str]) -> Dict[str, object]:
        if pkey not in profiles:
            profiles[pkey] = {
                "cell_id": row.get("cell_id", ""),
                "geometry": pkey[0],
                "s_requested_bytes": pkey[1],
                "s_effective_bytes": pkey[2],
                "codec_id": pkey[3],
                "adapter_variant": pkey[4],
                "profile_id": pkey[5],
                "layout_id": pkey[6],
                "isa_actual": pkey[7],
                "threads": pkey[8],
                "cache_regime": pkey[9],
                "io_overread": {},
                "per_node_spread_shards": {},
                "timing_breakdown_ns": {},
                "roofline": {},
                "operations": {},
                "memory_footprint_bytes": {},
                "write_amplification": {},
                "integrity_vtc": {},
            }
        return profiles[pkey]

    # Axis 1: thread-independent logical vs 4 KiB physical sector overread + per-node spread.
    axis1_io_map: Dict[IoKey, Tuple[Dict[str, str], Dict[str, object], Dict[str, object]]] = {}
    if os.path.isfile(raw1_csv):
        by_io_target: Dict[Tuple[IoKey, int], List[Dict[str, str]]] = {}
        io_meta: Dict[IoKey, Dict[str, str]] = {}
        with open(raw1_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("status") != "OK":
                    continue
                ik = make_io_key(row)
                tnode = _safe_int(row.get("target_node"), 0)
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
                l_sh = sum(_safe_nonneg_float(x.get("logical_bytes")) or 0.0 for x in trows) / s_req
                p_sh = sum(_safe_nonneg_float(x.get("sector_4k_bytes")) or 0.0 for x in trows) / s_req
                all_log.append(l_sh)
                all_sec.append(p_sh)
                if tnode < k_val:
                    data_sec.append(p_sh)
                else:
                    par_sec.append(p_sh)
                max_exts.append(max(_safe_int(x.get("extents_coalesced"), 0) for x in trows))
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

    # Axis 4: thread-independent 4 KiB write amplification stats.
    axis4_map: Dict[IoKey, Dict[str, object]] = {}
    if raw4_csv and os.path.isfile(raw4_csv):
        by_ik4: Dict[IoKey, List[Dict[str, str]]] = {}
        with open(raw4_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("status") != "OK":
                    continue
                by_ik4.setdefault(make_io_key(row), []).append(row)
        for ik, rows in sorted(by_ik4.items()):
            bps = [v for v in (_safe_nonneg_float(r.get("parity_sectors_bP")) for r in rows) if v is not None]
            amps = [v for v in (_safe_nonneg_float(r.get("amp_total_parity")) for r in rows) if v is not None]
            exts = [_safe_int(r.get("parity_extents_mP"), 0) for r in rows if r.get("parity_extents_mP", "") != ""]
            axis4_map[ik] = {
                "parity_sectors_bP_mean": round(statistics.fmean(bps), 4) if bps else 0.0,
                "parity_sectors_bP_max": round(max(bps), 4) if bps else 0.0,
                "amp_total_parity_mean": round(statistics.fmean(amps), 4) if amps else 0.0,
                "parity_extents_mP_max": max(exts) if exts else 0,
            }

    # Axis 2: per-operation 5-component timing breakdown + effective memory BW vs roofline.
    if os.path.isfile(raw2_csv):
        by_pk_op: Dict[Tuple[ProfKey, str], List[Dict[str, str]]] = {}
        with open(raw2_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("evidence_kind") == "MEASURED" and row.get("status") == "OK":
                    if _safe_pos_float(row.get("total_cpu_ns")) is None:
                        continue
                    op = row.get("operation") or "repair_single"
                    by_pk_op.setdefault((make_prof_key(row), op), []).append(row)
        for (pk, op), rows in sorted(by_pk_op.items()):
            r0 = rows[0]
            entry = get_entry(pk, r0)
            plan_p50 = percentile_sorted(sorted(_safe_nonneg_float(r.get("plan_create_ns")) or 0.0 for r in rows), 0.50)
            sched_p50 = percentile_sorted(sorted(_safe_nonneg_float(r.get("sched_create_ns")) or 0.0 for r in rows), 0.50)
            gather_p50 = percentile_sorted(sorted(_safe_nonneg_float(r.get("gather_ns")) or 0.0 for r in rows), 0.50)
            exec_p50 = percentile_sorted(sorted(_safe_nonneg_float(r.get("exec_ns")) or 0.0 for r in rows), 0.50)
            commit_p50 = percentile_sorted(sorted(_safe_nonneg_float(r.get("commit_ns")) or 0.0 for r in rows), 0.50)
            tot_p50 = percentile_sorted(sorted(_safe_pos_float(r.get("total_cpu_ns")) or 0.0 for r in rows), 0.50)
            dist_bytes = _safe_nonneg_float(r0.get("distinct_accessed_bytes")) or 0.0
            out_bytes = _safe_nonneg_float(r0.get("output_bytes")) or 0.0
            threads = _safe_int(r0.get("threads"), 1)
            eff_bw = (dist_bytes / tot_p50) if tot_p50 > 0 else 0.0
            out_gbs = (out_bytes / tot_p50) if tot_p50 > 0 else 0.0
            ref_roof = roofline_1t_gbs if threads <= 1 else roofline_mt_gbs
            roof_pct = round(100.0 * eff_bw / ref_roof, 2) if ref_roof > 0 else 0.0
            creg = pk[9]
            roof_scope = (
                "cold_dram_roofline"
                if creg == "cold_dram"
                else ("smoke_unwarmed_vs_dram_ref" if creg == "smoke_unwarmed" else "cache_resident_vs_dram_ref")
            )
            comp_map = {
                "sched": sched_p50,
                "gather": gather_p50,
                "exec": exec_p50,
                "commit": commit_p50,
            }
            dom_comp = max(comp_map.items(), key=lambda kv: kv[1])[0]
            t_dict = {
                "plan_create_ns_p50": round(plan_p50, 2),
                "sched_create_ns_p50": round(sched_p50, 2),
                "gather_ns_p50": round(gather_p50, 2),
                "exec_ns_p50": round(exec_p50, 2),
                "commit_ns_p50": round(commit_p50, 2),
                "total_cpu_ns_p50": round(tot_p50, 2),
                "dominant_component": dom_comp,
            }
            r_dict = {
                "operation": op,
                "distinct_accessed_bytes": int(dist_bytes),
                "output_goodput_gbs_p50": round(out_gbs, 3),
                "effective_mem_bw_gbs": round(eff_bw, 3),
                "roofline_ref_bw_gbs": ref_roof,
                "roofline_utilization_pct": roof_pct,
                "roofline_scope": roof_scope,
                "threads": threads,
            }
            ops_map = entry["operations"]
            assert isinstance(ops_map, dict)
            ops_map[op] = {"timing_breakdown_ns": t_dict, "roofline": r_dict}
            if op in ("repair_single", "repair_single_data_only", "repair_xor_micro") or not entry["timing_breakdown_ns"]:
                entry["timing_breakdown_ns"] = t_dict
                entry["roofline"] = r_dict

    # Axis 5: encode roofline, workspace/table RAM, & 23-symbol zero-alloc verification status.
    if os.path.isfile(raw5_csv):
        by_pk5: Dict[ProfKey, List[Dict[str, str]]] = {}
        with open(raw5_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("evidence_kind") == "MEASURED" and row.get("status") == "OK":
                    if _safe_pos_float(row.get("encode_ns")) is None:
                        continue
                    by_pk5.setdefault(make_prof_key(row), []).append(row)
        for pk, rows in sorted(by_pk5.items()):
            r0 = rows[0]
            entry = get_entry(pk, r0)
            op_name = r0.get("operation") or "encode"
            enc_p50 = percentile_sorted(sorted(_safe_pos_float(r.get("encode_ns")) or 0.0 for r in rows), 0.50)
            ver_p50 = percentile_sorted(sorted(_safe_nonneg_float(r.get("verify_witness_ns")) or 0.0 for r in rows), 0.50)
            dist_bytes = _safe_nonneg_float(r0.get("distinct_accessed_bytes")) or 0.0
            k_val = float(r0.get("k") or 1)
            s_req = float(r0.get("s_requested_bytes") or 0)
            threads = _safe_int(r0.get("threads"), 1)
            out_bytes_enc = (float(threads) * s_req) if op_name == "xor_diff_micro" else (k_val * s_req)
            eff_bw = (dist_bytes / enc_p50) if enc_p50 > 0 else 0.0
            enc_gbs = (out_bytes_enc / enc_p50) if enc_p50 > 0 else 0.0
            ref_roof = roofline_1t_gbs if threads <= 1 else roofline_mt_gbs
            creg = pk[9]
            roof_scope = (
                "cold_dram_roofline"
                if creg == "cold_dram"
                else ("smoke_unwarmed_vs_dram_ref" if creg == "smoke_unwarmed" else "cache_resident_vs_dram_ref")
            )
            alloc_vals = [_safe_int(r["hot_path_alloc_count"]) for r in rows if r.get("hot_path_alloc_count", "") != ""]
            vm_vals = [_safe_int(r["hot_path_mmap_sbrk_count"]) for r in rows if r.get("hot_path_mmap_sbrk_count", "") != ""]
            ctrl_vals = [_safe_int(r["alloc_control_count"]) for r in rows if r.get("alloc_control_count", "") != ""]
            hot_alloc_max: Optional[int] = max(alloc_vals) if alloc_vals else None
            hot_vm_max: Optional[int] = max(vm_vals) if vm_vals else None
            alloc_ctrl_min: Optional[int] = min(ctrl_vals) if ctrl_vals else None
            entry["encode_roofline"] = {
                "operation": op_name,
                "encode_ns_p50": round(enc_p50, 2),
                "verify_witness_ns_p50": round(ver_p50, 2),
                "encode_goodput_gbs_p50": round(enc_gbs, 3),
                "effective_mem_bw_gbs": round(eff_bw, 3),
                "roofline_ref_bw_gbs": ref_roof,
                "roofline_utilization_pct": round(100.0 * eff_bw / ref_roof, 2) if ref_roof > 0 else 0.0,
                "roofline_scope": roof_scope,
                "hot_path_alloc_max": hot_alloc_max,
                "hot_path_mmap_sbrk_max": hot_vm_max,
            }
            entry["memory_footprint_bytes"] = {
                "plan_bytes": max(_safe_int(r.get("plan_bytes"), 0) for r in rows),
                "concurrent_sched_bytes": max(_safe_int(r.get("concurrent_sched_bytes"), 0) for r in rows),
                "worker_workspace_bytes": max(_safe_int(r.get("worker_workspace_bytes"), 0) for r in rows),
                "total_live_bytes_all_workers": max(_safe_int(r.get("total_live_bytes_all_workers"), 0) for r in rows),
                "alloc_control_min": alloc_ctrl_min,
                "hot_path_alloc_max": hot_alloc_max,
                "hot_path_mmap_sbrk_max": hot_vm_max,
            }

    # Axis 7: authenticated silent-corruption VTC summary with strict cohort separation.
    if raw7_csv and os.path.isfile(raw7_csv):
        by_pk7: Dict[ProfKey, List[Dict[str, str]]] = {}
        with open(raw7_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                by_pk7.setdefault(make_prof_key(row), []).append(row)
        for pk, rows in sorted(by_pk7.items()):
            r0 = rows[0]
            entry = get_entry(pk, r0)
            recovery_rows = [
                r for r in rows
                if r.get("expected_status") == "LYNX_SUCCESS"
                and (_safe_int(r.get("e_injected"), 0) > 0 or _safe_int(r.get("s_injected"), 0) > 0)
            ]
            forged_rows = [
                r for r in rows
                if bool(r.get("expected_status")) and r.get("expected_status") != "LYNX_SUCCESS"
            ]
            clean_rows = [
                r for r in rows
                if r.get("expected_status") == "LYNX_SUCCESS"
                and _safe_int(r.get("e_injected"), 0) == 0
                and _safe_int(r.get("s_injected"), 0) == 0
            ]
            forged_rej_vals = sorted(
                v for v in (axis7_forged_reject_ns_opt(r) for r in forged_rows) if v is not None
            )
            forged_sha_vals = sorted(
                v for v in (_safe_nonneg_float(r.get("sha256_ns")) for r in forged_rows) if v is not None
            )
            rec_sha_vals = sorted(
                v for v in (_safe_nonneg_float(r.get("sha256_ns")) for r in recovery_rows) if v is not None
            )
            rec_cor_vals = sorted(
                v for v in (_safe_nonneg_float(r.get("correct_ns")) for r in recovery_rows) if v is not None
            )
            clean_sha_vals = sorted(
                v for v in (_safe_nonneg_float(r.get("sha256_ns")) for r in clean_rows) if v is not None
            )
            entry["integrity_vtc"] = {
                "trials": len(rows),
                "passed_trials": sum(1 for r in rows if axis7_trial_passed(r)),
                "max_rejected_mutated_bytes": max((_safe_int(r.get("changed_payload_bytes"), 0) for r in forged_rows), default=0),
                "max_rejected_report_mutated_bytes": max((_safe_int(r.get("changed_report_bytes"), 0) for r in forged_rows), default=0),
                "false_accept_total": sum(_safe_int(r.get("false_accept"), 0) for r in rows),
                "false_reject_total": sum(_safe_int(r.get("false_reject"), 0) for r in rows),
                "recovery_trials": {
                    "count": len(recovery_rows),
                    "passed": sum(1 for r in recovery_rows if axis7_trial_passed(r)),
                    "sha256_ns_p50": round(percentile_sorted(rec_sha_vals, 0.50), 2) if rec_sha_vals else None,
                    "correct_ns_p50": round(percentile_sorted(rec_cor_vals, 0.50), 2) if rec_cor_vals else None,
                },
                "forged_reject_trials": {
                    "count": len(forged_rows),
                    "passed": sum(1 for r in forged_rows if axis7_trial_passed(r)),
                    "max_rejected_mutated_bytes": max((_safe_int(r.get("changed_payload_bytes"), 0) for r in forged_rows), default=0),
                    "max_rejected_report_mutated_bytes": max((_safe_int(r.get("changed_report_bytes"), 0) for r in forged_rows), default=0),
                    "sha256_ns_p50": round(percentile_sorted(forged_sha_vals, 0.50), 2) if forged_sha_vals else None,
                    "reject_ns_p50": round(percentile_sorted(forged_rej_vals, 0.50), 2) if forged_rej_vals else None,
                },
                "clean_verify_trials": {
                    "count": len(clean_rows),
                    "passed": sum(1 for r in clean_rows if axis7_trial_passed(r)),
                    "verify_ns_p50": round(percentile_sorted(clean_sha_vals, 0.50), 2) if clean_sha_vals else None,
                },
            }

    # Join thread-independent Axis 1 & Axis 4 profiles onto every matching Axis 2/5/7 entry.
    attached_io: Set[IoKey] = set()
    for pk, entry in profiles.items():
        ik: IoKey = (pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], pk[6])
        if ik in axis1_io_map:
            _, io_over, spread = axis1_io_map[ik]
            entry["io_overread"] = dict(io_over)
            entry["per_node_spread_shards"] = dict(spread)
            attached_io.add(ik)
        if ik in axis4_map:
            entry["write_amplification"] = dict(axis4_map[ik])
    for ik, (r0, io_over, spread) in sorted(axis1_io_map.items()):
        if ik not in attached_io:
            pk = make_prof_key(r0)
            entry = get_entry(pk, r0)
            entry["io_overread"] = dict(io_over)
            entry["per_node_spread_shards"] = dict(spread)
            if ik in axis4_map:
                entry["write_amplification"] = dict(axis4_map[ik])

    # Build Anti-Greedy Optimization Arena Analysis (ZERO pruning):
    # Keyed per (codec_id, adapter_variant, profile_id, layout_id, geometry) so every
    # geometry & challenger stays visible side-by-side and ISA ladders compare identical
    # (geometry, s_requested_bytes, s_effective_bytes, cache_regime, threads, exact_op) slices.
    isa_rank = {
        "AVX512_GFNI": 7,
        "AVX512": 6,
        "AVX2_GFNI": 5,
        "AVX2": 4,
        "SSSE3": 3,
        "NEON": 3,
        "SCALAR": 2,
        "SCALAR_REF": 1,
    }
    auth_ec_ops: Set[str] = {"heal_auth_ec", "repair_single_leaf_vtc"}
    CandKey = Tuple[str, str, str, str, str]
    SliceKey = Tuple[int, int, str, int]

    def _is_timed_entry(entry: Dict[str, object]) -> bool:
        ops = entry.get("operations")
        if isinstance(ops, dict):
            for op_data in ops.values():
                if isinstance(op_data, dict):
                    tb = op_data.get("timing_breakdown_ns")
                    if isinstance(tb, dict):
                        tns = float(tb.get("total_cpu_ns_p50") or 0.0)
                        if math.isfinite(tns) and tns > 0.0:
                            return True
        enc = entry.get("encode_roofline")
        if isinstance(enc, dict) and enc:
            ens = float(enc.get("encode_ns_p50") or 0.0)
            if math.isfinite(ens) and ens > 0.0:
                return True
        return False

    def _filter_peak_isa(pts: List[Dict[str, object]]) -> List[Dict[str, object]]:
        if not pts:
            return []
        best_r = max(isa_rank.get(str(p["isa_actual"]), 0) for p in pts)
        return [p for p in pts if isa_rank.get(str(p["isa_actual"]), 0) == best_r]

    by_cand: Dict[CandKey, List[Dict[str, object]]] = {}
    for pk in sorted(profiles.keys()):
        e = profiles[pk]
        ck_id: CandKey = (
            str(e["codec_id"]),
            str(e["adapter_variant"]),
            str(e["profile_id"]),
            str(e["layout_id"]),
            str(e["geometry"]),
        )
        by_cand.setdefault(ck_id, []).append(e)

    arena_candidates: List[Dict[str, object]] = []
    for ck_id, entries in sorted(by_cand.items()):
        timed_entries = [e for e in entries if _is_timed_entry(e)]

        # Collect exact-slice ISA ladder buckets keyed by (s_requested_bytes, s_effective_bytes, cache_regime, threads).
        ladder_buckets: Dict[SliceKey, Dict[str, Dict[str, Dict[str, object]]]] = {}
        core_points: List[Dict[str, object]] = []
        auth_ec_points: List[Dict[str, object]] = []

        for e in timed_entries:
            geom = str(e["geometry"])
            s_req = int(e["s_requested_bytes"])  # type: ignore[arg-type]
            s_eff = int(e["s_effective_bytes"])  # type: ignore[arg-type]
            isa = str(e["isa_actual"])
            creg = str(e["cache_regime"])
            thr = int(e["threads"])  # type: ignore[arg-type]
            io_ov = e.get("io_overread", {})
            wa = e.get("write_amplification", {})
            enc = e.get("encode_roofline", {})
            ops = e.get("operations", {})
            bkey: SliceKey = (s_req, s_eff, creg, thr)

            if isinstance(enc, dict) and enc:
                enc_op = str(enc.get("operation") or "encode")
                enc_ns = float(enc.get("encode_ns_p50") or 0.0)
                if math.isfinite(enc_ns) and enc_ns > 0.0:
                    cur_ops = ladder_buckets.setdefault(bkey, {}).setdefault(isa, {})
                    cur_ops[enc_op] = {
                        "ns_p50": enc_ns,
                        "goodput_gbs_p50": enc.get("encode_goodput_gbs_p50"),
                        "effective_mem_bw_gbs": enc.get("effective_mem_bw_gbs"),
                        "roofline_utilization_pct": enc.get("roofline_utilization_pct"),
                    }
                    core_points.append({
                        "geometry": geom,
                        "s_requested_bytes": s_req,
                        "s_effective_bytes": s_eff,
                        "isa_actual": isa,
                        "threads": thr,
                        "cache_regime": creg,
                        "roofline_scope": enc.get("roofline_scope", "cold_dram_roofline"),
                        "operation": enc_op,
                        "roofline_utilization_pct": float(enc.get("roofline_utilization_pct") or 0.0),
                        "effective_mem_bw_gbs": float(enc.get("effective_mem_bw_gbs") or 0.0),
                        "output_goodput_gbs_p50": float(enc.get("encode_goodput_gbs_p50") or 0.0),
                        "total_cpu_ns_p50": enc_ns,
                        "dominant_component": "exec",
                        "overread_ratio": io_ov.get("overread_ratio") if isinstance(io_ov, dict) else None,
                        "phys_4k_cut_req": io_ov.get("phys_4k_cut_req") if isinstance(io_ov, dict) else None,
                        "worst_node_shards": io_ov.get("worst_node_shards") if isinstance(io_ov, dict) else None,
                        "write_amp_bP_max": wa.get("parity_sectors_bP_max") if isinstance(wa, dict) and wa else None,
                    })

            if isinstance(ops, dict):
                for op_name, op_data in sorted(ops.items()):
                    if not isinstance(op_data, dict):
                        continue
                    rf = op_data.get("roofline", {})
                    tb = op_data.get("timing_breakdown_ns", {})
                    if not isinstance(rf, dict) or not isinstance(tb, dict):
                        continue
                    tot_ns = float(tb.get("total_cpu_ns_p50") or 0.0)
                    if not (math.isfinite(tot_ns) and tot_ns > 0.0):
                        continue
                    pct = float(rf.get("roofline_utilization_pct") or 0.0)
                    cur_ops = ladder_buckets.setdefault(bkey, {}).setdefault(isa, {})
                    cur_ops[op_name] = {
                        "ns_p50": tot_ns,
                        "goodput_gbs_p50": rf.get("output_goodput_gbs_p50"),
                        "effective_mem_bw_gbs": rf.get("effective_mem_bw_gbs"),
                        "roofline_utilization_pct": pct,
                    }
                    cand_pt = {
                        "geometry": geom,
                        "s_requested_bytes": s_req,
                        "s_effective_bytes": s_eff,
                        "isa_actual": isa,
                        "threads": thr,
                        "cache_regime": creg,
                        "roofline_scope": rf.get("roofline_scope", "cold_dram_roofline"),
                        "operation": op_name,
                        "roofline_utilization_pct": pct,
                        "effective_mem_bw_gbs": float(rf.get("effective_mem_bw_gbs") or 0.0),
                        "output_goodput_gbs_p50": float(rf.get("output_goodput_gbs_p50") or 0.0),
                        "total_cpu_ns_p50": tot_ns,
                        "dominant_component": tb.get("dominant_component", "exec"),
                        "overread_ratio": io_ov.get("overread_ratio") if isinstance(io_ov, dict) else None,
                        "phys_4k_cut_req": io_ov.get("phys_4k_cut_req") if isinstance(io_ov, dict) else None,
                        "worst_node_shards": io_ov.get("worst_node_shards") if isinstance(io_ov, dict) else None,
                        "write_amp_bP_max": wa.get("parity_sectors_bP_max") if isinstance(wa, dict) and wa else None,
                    }
                    if op_name in auth_ec_ops:
                        auth_ec_points.append(cand_pt)
                    else:
                        core_points.append(cand_pt)

        # Select peak ISA independently per (cache_regime_bucket, op_class) so warm-only or
        # auth-only higher-ISA entries can never displace cold_dram core erasure ops.
        cold_core = _filter_peak_isa([p for p in core_points if p["cache_regime"] == "cold_dram"])
        warm_core = _filter_peak_isa([p for p in core_points if p["cache_regime"] == "warm_cache"])
        other_core = _filter_peak_isa([p for p in core_points if p["cache_regime"] not in ("cold_dram", "warm_cache")])
        primary_core = cold_core if cold_core else (other_core if other_core else warm_core)

        worst_cliff: Optional[Dict[str, object]] = (
            min(primary_core, key=lambda p: (float(p["roofline_utilization_pct"]), -float(p["total_cpu_ns_p50"])))
            if primary_core
            else None
        )
        best_flagship: Optional[Dict[str, object]] = (
            max(primary_core, key=lambda p: (float(p["roofline_utilization_pct"]), float(p["effective_mem_bw_gbs"])))
            if primary_core
            else None
        )
        warm_cache_flagship: Optional[Dict[str, object]] = (
            max(warm_core, key=lambda p: (float(p["effective_mem_bw_gbs"]), float(p["output_goodput_gbs_p50"])))
            if warm_core
            else None
        )
        cold_auth = _filter_peak_isa([p for p in auth_ec_points if p["cache_regime"] == "cold_dram"])
        primary_auth = cold_auth if cold_auth else _filter_peak_isa(auth_ec_points)
        worst_auth_ec_cliff: Optional[Dict[str, object]] = (
            min(primary_auth, key=lambda p: (float(p["roofline_utilization_pct"]), -float(p["total_cpu_ns_p50"])))
            if primary_auth
            else None
        )

        # Select richest exact slice (SCALAR present > ISA count > cold_dram > threads==1 > largest s_req).
        isa_ladder: Dict[str, Dict[str, object]] = {}
        isa_ladder_ref: Optional[Dict[str, object]] = None
        if ladder_buckets:
            best_bkey = max(
                ladder_buckets.keys(),
                key=lambda bk: (
                    1 if "SCALAR" in ladder_buckets[bk] else 0,
                    len(ladder_buckets[bk]),
                    1 if bk[2] == "cold_dram" else 0,
                    1 if bk[3] == 1 else 0,
                    bk[0],
                ),
            )
            raw_ladder = ladder_buckets[best_bkey]
            isa_ladder_ref = {
                "s_requested_bytes": best_bkey[0],
                "s_effective_bytes": best_bkey[1],
                "cache_regime": best_bkey[2],
                "threads": best_bkey[3],
            }
            scalar_ops = raw_ladder.get("SCALAR", {})
            for isa_k, op_map in sorted(raw_ladder.items()):
                out_ops: Dict[str, Dict[str, object]] = {}
                for op_name, om in sorted(op_map.items()):
                    rec = dict(om)
                    if op_name in scalar_ops:
                        s_ns = float(scalar_ops[op_name]["ns_p50"])
                        cur_ns = float(om["ns_p50"])
                        if math.isfinite(s_ns) and s_ns > 0.0 and math.isfinite(cur_ns) and cur_ns > 0.0:
                            rec["speedup_vs_scalar"] = round(s_ns / cur_ns, 3)
                    out_ops[op_name] = rec
                isa_ladder[isa_k] = {"ops": out_ops}

        max_plan_ram = max(
            (int(e["memory_footprint_bytes"].get("plan_bytes") or 0) for e in entries if isinstance(e.get("memory_footprint_bytes"), dict)),
            default=0,
        )
        max_ws_ram = max(
            (int(e["memory_footprint_bytes"].get("worker_workspace_bytes") or 0) for e in entries if isinstance(e.get("memory_footprint_bytes"), dict)),
            default=0,
        )
        arena_candidates.append({
            "codec_id": ck_id[0],
            "adapter_variant": ck_id[1],
            "profile_id": ck_id[2],
            "layout_id": ck_id[3],
            "geometry": ck_id[4],
            "plan_and_table_bytes_max": max_plan_ram,
            "worker_workspace_bytes_max": max_ws_ram,
            "worst_bottleneck_cliff": worst_cliff,
            "strongest_flagship_shape": best_flagship,
            "warm_cache_flagship": warm_cache_flagship,
            "worst_auth_ec_cliff": worst_auth_ec_cliff,
            "isa_ladder_ref": isa_ladder_ref,
            "isa_ladder": isa_ladder,
        })

    report = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "roofline_reference_gbs": {"1T": roofline_1t_gbs, "MT": roofline_mt_gbs},
        "profile_count": len(profiles),
        "arena_candidate_count": len(arena_candidates),
        "arena_analysis": arena_candidates,
        "profiles": [profiles[k] for k in sorted(profiles.keys())],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return report


def run_monitored_command(
    cmd: List[str],
    target_cpus: Set[int],
    max_ext_cpu_pct: float,
    smoke_test: bool,
    expected_bench_cpus: Optional[Set[int]] = None,
    max_retries: int = 3,
) -> Dict[str, object]:
    attempts = 1 if smoke_test else (max(0, max_retries) + 1)
    for attempt in range(1, attempts + 1):
        # Capture baseline /proc snapshots & child rusage BEFORE Popen so short commands never miss their baseline!
        ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        base_cpu = sample_proc_per_cpu_ticks()
        base_thr = sample_all_threads()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        mon = PerCoreContaminationMonitor(
            proc.pid,
            target_cpus,
            max_ext_cpu_pct=max_ext_cpu_pct,
            expected_bench_cpus=expected_bench_cpus,
        )
        mon.start(baseline_cpu=base_cpu, baseline_thr=base_thr)
        stdout, stderr = proc.communicate()
        ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        clk_tck = int(os.sysconf("SC_CLK_TCK")) if hasattr(os, "sysconf") else 100
        bench_total_ticks = rusage_delta_ticks(ru0.ru_utime, ru0.ru_stime, ru1.ru_utime, ru1.ru_stime, clk_tck)
        mon.stop(final_bench_total_ticks=bench_total_ticks)
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}")
        if not smoke_test:
            req_cov = set(expected_bench_cpus) if expected_bench_cpus else set(target_cpus)
            if mon.samples_evaluated == 0 or not req_cov.issubset(mon.covered_cpus) or mon.missing_coverage_cpus:
                raise RuntimeError(
                    f"Incomplete /proc/stat CPU coverage during {' '.join(cmd)}: "
                    f"samples={mon.samples_evaluated} missing={sorted(mon.missing_coverage_cpus)} "
                    f"covered={sorted(mon.covered_cpus)} required={sorted(req_cov)}"
                )
            if mon.contaminated:
                if attempt < attempts:
                    print(
                        f"  [retry {attempt}/{attempts - 1}] {os.path.basename(cmd[0])} contaminated "
                        f"(max_ext={mon.max_observed_ext_pct:.2f}%, events={mon.events[:2]}); pausing 3s...",
                        flush=True,
                    )
                    time.sleep(3.0)
                    continue
                raise RuntimeError(f"External CPU contamination > {max_ext_cpu_pct}% during {' '.join(cmd)}: {mon.events[:5]}")
        alloc_wrap_enabled: Optional[bool] = None
        if "alloc_wrap=1" in stdout:
            alloc_wrap_enabled = True
        elif "alloc_wrap=0" in stdout:
            alloc_wrap_enabled = False
        return {
            "binary": os.path.basename(cmd[0]),
            "cmd": cmd,
            "returncode": proc.returncode,
            "samples_evaluated": mon.samples_evaluated,
            "max_observed_ext_cpu_pct": round(mon.max_observed_ext_pct, 2),
            "contaminated": mon.contaminated,
            "alloc_wrap_enabled": alloc_wrap_enabled,
            "stdout_lines": len(stdout.splitlines()),
            "retries": attempt - 1,
        }
    raise RuntimeError("unreachable")


def parse_requested_families(families_spec: str) -> Set[str]:
    if families_spec == "all":
        return {"clay", "cyclic", "lrc"}
    valid = {"clay", "cyclic", "lrc"}
    toks = [t.strip() for t in families_spec.split(",")]
    if not toks or any(not t for t in toks):
        raise ValueError(f"Invalid --families specification: {families_spec!r}")
    out: Set[str] = set()
    for t in toks:
        if t not in valid or t in out:
            raise ValueError(f"Invalid or duplicate --families token: {t!r}")
        out.add(t)
    return out


def validate_cli_args(args: argparse.Namespace) -> Set[str]:
    """Validate all CLI arguments strictly; return requested family set or raise ValueError."""
    u64_max = (1 << 64) - 1
    if args.microscope and args.smoke_test:
        raise ValueError("--microscope and --smoke-test are mutually exclusive")
    for name, val, lo, hi, allow_eq_lo in [
        ("--max-loadavg", args.max_loadavg, 0.0, None, False),
        ("--quiet-hold-sec", args.quiet_hold_sec, 0.0, None, True),
        ("--max-ext-cpu-pct", args.max_ext_cpu_pct, 0.0, 100.0, False),
        ("--roofline-1t-gbs", args.roofline_1t_gbs, 0.0, None, False),
        ("--roofline-mt-gbs", args.roofline_mt_gbs, 0.0, None, False),
    ]:
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite (got {val!r})")
        if (val < lo) or (not allow_eq_lo and val <= lo):
            raise ValueError(f"{name} out of range (got {val!r})")
        if hi is not None and val > hi:
            raise ValueError(f"{name} must be <= {hi} (got {val!r})")
    if args.threads < 1 or args.threads > 256:
        raise ValueError(f"--threads must be in [1, 256] (got {args.threads})")
    if args.reps < 0 or args.reps > 100000:
        raise ValueError(f"--reps must be in [0, 100000] (got {args.reps})")
    if args.max_ring_mib < 0 or args.max_ring_mib > u64_max:
        raise ValueError(f"--max-ring-mib must be in [0, uint64_max] (got {args.max_ring_mib})")
    if args.max_op_ms < -1 or args.max_op_ms > u64_max:
        raise ValueError(f"--max-op-ms must be in [-1, uint64_max] (got {args.max_op_ms})")
    if args.cache_regime not in ("auto", "cold_dram", "warm_cache", "both"):
        raise ValueError(f"Invalid --cache-regime: {args.cache_regime!r}")
    req_families = parse_requested_families(args.families)
    if args.shard_sizes:
        seen_s: Set[int] = set()
        for tok in args.shard_sizes.split(","):
            if not tok or not (tok.isascii() and tok.isdigit()):
                raise ValueError(f"Invalid --shard-sizes token: {tok!r}")
            v = int(tok)
            if v <= 0 or v > u64_max or v in seen_s:
                raise ValueError(f"Out-of-range or duplicate --shard-sizes value: {v}")
            seen_s.add(v)
    return req_families


def verify_requested_families_present(raw5_csv: str, requested_families: Set[str]) -> None:
    """Assert bench_adapter_lynx emitted >= 1 OK MEASURED positive-timing row per requested family."""
    found: Set[str] = set()
    if os.path.isfile(raw5_csv):
        with open(raw5_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if (
                    row.get("codec_id") != "lynx"
                    or row.get("evidence_kind") != "MEASURED"
                    or row.get("status") != "OK"
                ):
                    continue
                if _safe_pos_float(row.get("encode_ns")) is None:
                    continue
                pid_str = row.get("profile_id", "")
                if pid_str.isascii() and pid_str.isdigit():
                    pid = int(pid_str)
                    if 100 <= pid < 200:
                        found.add("clay")
                    elif 200 <= pid < 300:
                        found.add("cyclic")
                    elif pid >= 300:
                        found.add("lrc")
    missing = sorted(requested_families - found)
    if missing:
        raise RuntimeError(
            f"Missing OK MEASURED bench_adapter_lynx rows with encode_ns > 0 for requested families: "
            f"{missing} (found={sorted(found)})"
        )


def run_self_test(lock_path: str) -> int:
    # 1. Validate competitors.lock
    lock_data = validate_competitors_lock(lock_path)
    assert len(lock_data["competitors"]) >= 11

    # 2. Verify /proc/<pid>/task/<tid>/stat parser handles spaces, parens & returns 5-tuple with state
    sample_fields = ["R"] + ["0"] * 35 + ["34", "0", "0", "0"]
    sample_fields[11] = "100"
    sample_fields[12] = "25"
    sample_stat = f"12345 (Web (Content) 1) {' '.join(sample_fields)}"
    parsed = parse_proc_stat_line(sample_stat)
    assert parsed == (12345, "Web (Content) 1", 125, 34, "R"), parsed
    if os.path.isfile("/proc/self/stat"):
        with open("/proc/self/stat", "r", encoding="utf-8") as f:
            live = parse_proc_stat_line(f.read())
        assert live is not None and live[0] == os.getpid() and live[3] >= 0 and len(live) == 5, live

    # 3. Verify competing-process evaluator handles newly spawned threads (t0=0) & per-PID aggregation
    s0_c = {(8000, 8000): ("worker", 10, 4), (8000, 8001): ("worker", 10, 5), (8000, 8002): ("worker", 10, 6), (8000, 8003): ("worker", 10, 7)}
    s1_c = {
        (8000, 8000): ("worker", 14, 4),
        (8000, 8001): ("worker", 14, 5),
        (8000, 8002): ("worker", 14, 6),
        (8000, 8003): ("worker", 14, 7),  # 4 threads * 4 ticks = 16 ticks >= 5 -> MUST flag PID 8000!
        (8100, 8100): ("burst", 7, 2),    # newly spawned thread absent from s0 -> t0=0 -> dt=7 >= 5 -> MUST flag!
    }
    comp = evaluate_competing_processes(
        s0_c, s1_c, my_pid=100, parent_pid=99, ext_busy_tick_threshold=5, kthread_checker=lambda _pid: False
    )
    comp_pids = {c[0]: c[2] for c in comp}
    assert comp_pids.get(8000) == 16 and comp_pids.get(8100) == 7, comp

    # 4. Verify PerCoreContaminationMonitor delta logic (clean, new bench worker, self_pid, exited short cmd, dirty)
    cpu0 = {32: (1000, 10000)}
    cpu1_clean = {32: (1100, 10100)}
    thr0 = {(5000, 5000): ("lynx_bench", 500, 32), (9999, 9999): ("python3", 200, 32)}
    thr1_clean = {
        (5000, 5000): ("lynx_bench", 540, 32),
        (5000, 5001): ("lynx_bench", 58, 32),  # newly spawned bench worker thread -> t0=0 -> 58 bench ticks
        (7777, 7777): ("orch", 2, 32),         # self_pid polling -> credited, not external
        (9999, 9999): ("python3", 200, 32),
    }
    pct_c, ev_c = PerCoreContaminationMonitor.evaluate_delta(
        5000, {32}, cpu0, cpu1_clean, thr0, thr1_clean, 5.0, self_pid=7777
    )
    assert pct_c == 0.0 and not ev_c, (pct_c, ev_c)

    # Exited short-lived benchmark command: bench_pid absent from thr1, credited via exited_bench_ticks_budget
    pct_short_ok, ev_short_ok = PerCoreContaminationMonitor.evaluate_delta(
        5000, {32}, cpu0, {32: (1010, 10020)}, thr0, {}, 5.0, self_pid=7777, exited_bench_ticks_budget=10
    )
    assert pct_short_ok == 0.0 and not ev_short_ok, (pct_short_ok, ev_short_ok)
    # Exited short-lived command WITH external ticks exceeding budget -> MUST flag!
    pct_short_bad, ev_short_bad = PerCoreContaminationMonitor.evaluate_delta(
        5000, {32}, cpu0, {32: (1018, 10020)}, thr0, {}, 5.0, self_pid=7777, exited_bench_ticks_budget=10
    )
    assert pct_short_bad == 40.0 and len(ev_short_bad) == 1, (pct_short_bad, ev_short_bad)

    cpu1_dirty = {32: (1100, 10100)}
    thr1_dirty = {(5000, 5000): ("lynx_bench", 580, 32), (9999, 9999): ("python3", 220, 32)}
    pct_d, ev_d = PerCoreContaminationMonitor.evaluate_delta(5000, {32}, cpu0, cpu1_dirty, thr0, thr1_dirty, 5.0)
    assert pct_d == 20.0 and len(ev_d) == 1 and ev_d[0]["cpu"] == 32, (pct_d, ev_d)

    # Newly spawned external thread absent from thr0 -> MUST flag!
    thr1_new_ext = {(5000, 5000): ("lynx_bench", 580, 32), (9876, 9876): ("rogue", 20, 32)}
    pct_ne, ev_ne = PerCoreContaminationMonitor.evaluate_delta(5000, {32}, cpu0, cpu1_dirty, thr0, thr1_new_ext, 5.0)
    assert pct_ne == 20.0 and len(ev_ne) == 1, (pct_ne, ev_ne)

    # 5. Verify strict CLI validation rejects NaN/inf/bad flags/mutually exclusive microscope+smoke
    def _base_ns(**overrides: object) -> argparse.Namespace:
        d = dict(
            microscope=False, smoke_test=False, max_loadavg=0.15, quiet_hold_sec=30.0,
            max_ext_cpu_pct=5.0, roofline_1t_gbs=65.0, roofline_mt_gbs=320.0,
            threads=1, reps=0, max_ring_mib=0, max_op_ms=-1,
            cache_regime="auto", families="all", shard_sizes="",
        )
        d.update(overrides)
        return argparse.Namespace(**d)

    assert validate_cli_args(_base_ns()) == {"clay", "cyclic", "lrc"}
    for bad_kw in [
        {"microscope": True, "smoke_test": True},
        {"max_loadavg": float("nan")},
        {"quiet_hold_sec": -1.0},
        {"max_ext_cpu_pct": 0.0},
        {"max_ext_cpu_pct": 101.0},
        {"roofline_1t_gbs": float("inf")},
        {"threads": 0},
        {"reps": -5},
        {"max_ring_mib": -1},
        {"max_op_ms": -2},
        {"cache_regime": "invalid_regime"},
        {"families": "clay,clay"},
        {"shard_sizes": "65536,65536"},
        {"shard_sizes": "65536,abc"},
    ]:
        raised = False
        try:
            validate_cli_args(_base_ns(**bad_kw))
        except ValueError:
            raised = True
        assert raised, f"validate_cli_args failed to reject {bad_kw}"

    # 6. Verify merge_csv_files width enforcement & build_diagnostics_report arena_analysis invariants
    with tempfile.TemporaryDirectory(prefix="lynx_runner_selftest_") as td:
        hdr2 = vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis2_rebuild_walltime_obs.csv"]
        bad_part = os.path.join(td, "bad_ax2.csv")
        with open(bad_part, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr2)
            w.writerow(["x"] * (len(hdr2) - 1))  # 62 cols instead of 63 -> MUST raise!
        merge_rejected = False
        try:
            merge_csv_files(os.path.join(td, "merged.csv"), [bad_part], hdr2)
        except ValueError:
            merge_rejected = True
        assert merge_rejected, "merge_csv_files failed to reject short row"

        # Build synthetic raw2/raw5/raw7 CSVs to verify encode-only, timed-only best_isa_rank,
        # cold_dram vs warm_cache vs auth_ec separation, exact-op isa_ladder, and empty alloc fields.
        hdr5 = vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis5_encode_memory_obs.csv"]
        hdr7 = vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis7_integrity_obs.csv"]
        p2 = os.path.join(td, "r2.csv")
        p5 = os.path.join(td, "r5.csv")
        p7 = os.path.join(td, "r7.csv")

        def _ck_row(axis: int, obs: str, var: str, isa: str, creg: str) -> Dict[str, str]:
            return {
                "schema_version": "1.0.0", "run_id": "st1", "cell_id": f"c_{var}", "workload_block_id": "wb1",
                "observation_id": obs, "axis": str(axis), "geometry": "16+4", "k": "16", "n": "20",
                "r_total": "4", "r_global": "4", "l_local": "0",
                "s_requested_bytes": "65536", "s_effective_bytes": "65536", "s_allocated_bytes": "65536",
                "codec_id": "lynx", "adapter_variant": var, "profile_id": "100", "layout_id": "HELPER_MINIMAX",
                "wire_hash": "0123456789abcdef", "field_id": "GF256_0x11B", "field_bits": "8", "alpha": "4",
                "isa_requested": isa, "isa_actual": isa, "threads": "1", "cache_regime": creg,
                "seed": "987", "stream_id": "0", "repeat_run": "1", "rep_id": "0",
                "failure_mask": "0x1", "failure_class": "single", "target_node": "0", "target_group": "0",
                "evidence_kind": "MEASURED", "cpu_obs_table": "", "cpu_obs_id": "", "model_id": "",
                "status": "OK", "unsupported_reason": "",
            }

        with open(p5, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr5)
            w.writeheader()
            # Candidate A: encode-only with empty alloc columns (ASan fallback)
            r5a = _ck_row(5, "o5a", "enc_only", "AVX2", "cold_dram")
            r5a.update({
                "operation": "encode", "plan_mode": "cached", "pool_stripes": "64",
                "distinct_accessed_bytes": "1310720", "plan_create_ns": "100", "encode_ns": "40000",
                "verify_witness_ns": "1000", "plan_bytes": "1024", "concurrent_sched_bytes": "0",
                "worker_workspace_bytes": "2048", "total_live_bytes_all_workers": "3072",
                "alloc_control_count": "", "hot_path_alloc_count": "", "hot_path_mmap_sbrk_count": "",
                "hot_path_alloc_peak_bytes": "", "hot_path_retained_bytes": "",
                "kat_sha256_prefix": "0123456789abcdef",
            })
            w.writerow(r5a)
            # Candidate B: SCALAR + AVX2 cold_dram + warm_cache encode
            for oid, isa, creg, ens in [("o5b1", "SCALAR", "cold_dram", "80000"), ("o5b2", "AVX2", "cold_dram", "20000"), ("o5b3", "AVX2", "warm_cache", "5000")]:
                r5b = _ck_row(5, oid, "full_cand", isa, creg)
                r5b.update({
                    "operation": "encode", "plan_mode": "cached", "pool_stripes": "64",
                    "distinct_accessed_bytes": "1310720", "plan_create_ns": "100", "encode_ns": ens,
                    "verify_witness_ns": "1000", "plan_bytes": "1024", "concurrent_sched_bytes": "0",
                    "worker_workspace_bytes": "2048", "total_live_bytes_all_workers": "3072",
                    "alloc_control_count": "3", "hot_path_alloc_count": "0", "hot_path_mmap_sbrk_count": "0",
                    "hot_path_alloc_peak_bytes": "0", "hot_path_retained_bytes": "0",
                    "kat_sha256_prefix": "0123456789abcdef",
                })
                w.writerow(r5b)

        with open(p2, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr2)
            w.writeheader()
            for oid, isa, creg, op, ns in [
                ("o2a", "SCALAR", "cold_dram", "repair_single", "100000"),
                ("o2b", "AVX2", "cold_dram", "repair_single", "25000"),
                ("o2c", "AVX2", "cold_dram", "repair_single_data_only", "12500"),
                ("o2d", "AVX2", "warm_cache", "repair_single", "2000"),
                ("o2e", "AVX2", "cold_dram", "heal_auth_ec", "200000"),
            ]:
                r2 = _ck_row(2, oid, "full_cand", isa, creg)
                r2.update({
                    "operation": op, "plan_mode": "cached", "pool_stripes": "64",
                    "distinct_accessed_bytes": "524288", "plan_create_ns": "100", "sched_create_ns": "50",
                    "gather_ns": "100", "exec_ns": ns, "commit_ns": "0", "total_cpu_ns": ns,
                    "output_bytes": "65536", "verify_kat_passed": "1", "sector_bytes": "4096",
                    "queue_depth": "1", "transfer_cap_bytes": "131072",
                    "model_disk_us": "", "model_net_star_us": "", "model_wall_serial_us": "",
                    "model_wall_pipe_us": "", "model_ppr_state_bytes": "", "model_wall_ppr_us": "",
                    "direct_io_measured_us": "",
                })
                w.writerow(r2)

        with open(p7, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr7)
            w.writeheader()
            # Integrity-only AVX512_GFNI row on enc_only MUST NOT steal best_isa_rank from AVX2 encode!
            r7a = _ck_row(7, "o7a", "enc_only", "AVX512_GFNI", "cold_dram")
            r7a.update({
                "sub_axis": "7B", "scrub_mode": "", "scrub_group": "", "scrub_label_or_plane": "",
                "scrub_target_node": "", "scrub_check_row": "",
                "fault_pattern": "forged_reject", "fault_coords_json": "[0]",
                "e_injected": "1", "s_injected": "0", "syndrome_rank": "1", "auth_enabled": "1",
                "expected_status": "LYNX_ERR_CORRUPT_DATA", "actual_status": "LYNX_ERR_CORRUPT_DATA",
                "eligible_positions": "20", "logical_read_bytes": "1310720", "phys_read_bytes": "1310720",
                "phys_overread_unchecked_bytes": "0", "detected_count": "1",
                "read_but_invisible_count": "0", "unread_count": "0", "witness_extra_phys_bytes": "0",
                "locate_ns": "0", "correct_ns": "3000", "verify_eq_ns": "0",
                "sha256_ns": "1000", "commit_ns": "0",
                "changed_payload_bytes": "0", "changed_report_bytes": "0",
                "false_accept": "0", "false_reject": "0",
            })
            w.writerow(r7a)

        diag = build_diagnostics_report(os.path.join(td, "none.csv"), p2, p5, os.path.join(td, "diag.json"), "st1", raw7_csv=p7)
        by_var = {a["adapter_variant"]: a for a in diag["arena_analysis"]}
        # Encode-only candidate: BOTH cliff & flagship populated (and NOT wiped out by AVX512_GFNI Axis 7 row!)
        assert by_var["enc_only"]["worst_bottleneck_cliff"] is not None, by_var["enc_only"]
        assert by_var["enc_only"]["strongest_flagship_shape"] is not None, by_var["enc_only"]
        assert by_var["enc_only"]["worst_bottleneck_cliff"]["operation"] == "encode"
        # Full candidate: cold_dram primary flagship is NOT hijacked by warm_cache; heal_auth_ec is separated!
        fc = by_var["full_cand"]
        assert fc["strongest_flagship_shape"]["cache_regime"] == "cold_dram", fc["strongest_flagship_shape"]
        assert fc["warm_cache_flagship"] is not None and fc["warm_cache_flagship"]["cache_regime"] == "warm_cache"
        assert fc["worst_auth_ec_cliff"] is not None and fc["worst_auth_ec_cliff"]["operation"] == "heal_auth_ec"
        assert fc["worst_bottleneck_cliff"]["operation"] != "heal_auth_ec"
        # Exact-op ISA ladder keeps repair_single vs repair_single_data_only distinct & computes 4.0x speedup!
        avx2_ops = fc["isa_ladder"]["AVX2"]["ops"]
        assert "repair_single" in avx2_ops and "repair_single_data_only" in avx2_ops, avx2_ops
        assert avx2_ops["repair_single"]["speedup_vs_scalar"] == 4.0, avx2_ops["repair_single"]
        assert "speedup_vs_scalar" not in avx2_ops["repair_single_data_only"]

        # 6b (R3 P1-8..P1-14 + P2): Verify kthread status parsing, CPU-attributed exited credit,
        # provisional worker-exit reconciliation, zero-coverage samples_evaluated, strict merge_csv_files,
        # OK-only verify_requested_families_present, s_effective_bytes isolation, Axis 7 challenger reject_ns
        # + failed-mutation exclusion, per-bucket peak ISA, and xor_diff_micro preservation.
        assert is_kernel_thread_status_text("Name:\tpython3\nPPid:\t2\nKthread:\t0\nVmSize:\t1024 kB\n") is False
        assert is_kernel_thread_status_text("Name:\tkworker\nPPid:\t2\nKthread:\t1\n") is True
        assert is_kernel_thread_status_text("Name:\tpython3\nPPid:\t2\nVmSize:\t1024 kB\n") is False
        assert is_kernel_thread_status_text("Name:\tkthreadd\nPPid:\t0\n") is True

        # Exited credit on CPU 0 must NOT hide 10% external load on CPU 1!
        pct_attr, ev_attr = PerCoreContaminationMonitor.evaluate_delta(
            5000,
            {0, 1},
            {0: (100, 1000), 1: (100, 1000)},
            {0: (100, 1100), 1: (110, 1100)},
            {(5000, 5000): ("lynx_bench", 50, 0)},
            {},
            5.0,
            self_pid=7777,
            exited_bench_ticks_budget=10,
        )
        assert pct_attr == 10.0 and len(ev_attr) == 1 and ev_attr[0]["cpu"] == 1, (pct_attr, ev_attr)

        # Worker exit between polls stays clean after stop() reconciles exact RUSAGE_CHILDREN ticks (no +1)!
        mon_rec = PerCoreContaminationMonitor(5000, {0, 1}, max_ext_cpu_pct=5.0)
        mon_rec._cpu_prev = {0: (100, 1000), 1: (100, 1000)}
        mon_rec._thr_prev = {(5000, 5000): ("lynx_bench", 10, 0), (5000, 5001): ("lynx_bench", 10, 1)}
        # Worker 5001 ran 15 ticks on CPU 1 and exited before poll 1 -> deferred, NOT immediately contaminated!
        mon_rec._record_sample({0: (110, 1100), 1: (115, 1100)}, {(5000, 5000): ("lynx_bench", 20, 0)}, defer_stat_only=True)
        assert mon_rec.contaminated is False and mon_rec.samples_evaluated == 1
        mon_rec._reconcile_provisional_residuals(unaccounted_bench_ticks=15)
        assert mon_rec.contaminated is False and mon_rec.max_observed_ext_pct == 0.0
        # Zero target-CPU coverage must NOT increment samples_evaluated!
        mon_zero = PerCoreContaminationMonitor(5000, {99}, max_ext_cpu_pct=5.0)
        mon_zero._cpu_prev = {0: (100, 1000)}
        mon_zero._thr_prev = {}
        mon_zero._record_sample({0: (110, 1100)}, {}, defer_stat_only=True)
        assert mon_zero.samples_evaluated == 0

        # merge_csv_files MUST reject missing or headerless parts!
        missing_rejected = False
        try:
            merge_csv_files(os.path.join(td, "m_miss.csv"), [os.path.join(td, "does_not_exist.csv")], hdr2)
        except FileNotFoundError:
            missing_rejected = True
        assert missing_rejected
        empty_part = os.path.join(td, "empty_part.csv")
        with open(empty_part, "w", encoding="utf-8") as f:
            pass
        empty_rejected = False
        try:
            merge_csv_files(os.path.join(td, "m_empty.csv"), [empty_part], hdr2)
        except ValueError:
            empty_rejected = True
        assert empty_rejected

        # verify_requested_families_present MUST reject UNSUPPORTED-only family!
        p5_unsup = os.path.join(td, "r5_unsup.csv")
        with open(p5_unsup, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr5)
            w.writeheader()
            r_u = _ck_row(5, "ou1", "clay_u", "AVX2", "cold_dram")
            r_u.update({
                "status": "UNSUPPORTED", "unsupported_reason": "min_shard_exceeds_4x_tier",
                "operation": "encode", "plan_mode": "warm_plan", "pool_stripes": "0",
                "distinct_accessed_bytes": "0", "plan_create_ns": "0", "encode_ns": "0",
                "verify_witness_ns": "0", "plan_bytes": "0", "concurrent_sched_bytes": "0",
                "worker_workspace_bytes": "0", "total_live_bytes_all_workers": "0",
                "alloc_control_count": "", "hot_path_alloc_count": "", "hot_path_mmap_sbrk_count": "",
                "hot_path_alloc_peak_bytes": "", "hot_path_retained_bytes": "", "kat_sha256_prefix": "",
            })
            w.writerow(r_u)
        unsup_rejected = False
        try:
            verify_requested_families_present(p5_unsup, {"clay"})
        except RuntimeError:
            unsup_rejected = True
        assert unsup_rejected

        # Test s_effective_bytes isolation, challenger sha256_ns forged reject, mutated Axis 7 exclusion,
        # warm-only higher-ISA not displacing cold_dram core, and xor_diff_micro preservation!
        p5_r3 = os.path.join(td, "r5_r3.csv")
        p7_r3 = os.path.join(td, "r7_r3.csv")
        with open(p5_r3, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr5)
            w.writeheader()
            # Two different s_effective_bytes for same s_requested_bytes=65536 (must NOT merge in ProfKey!)
            for oid, isa, seff, ens, creg in [
                ("os1", "SCALAR", "65536", "80000", "cold_dram"),
                ("os2", "AVX2", "65536", "40000", "cold_dram"),
                ("os3", "AVX2", "69632", "20000", "cold_dram"),
                ("os4", "AVX512_GFNI", "65536", "5000", "warm_cache"),  # warm-only higher ISA!
            ]:
                r = _ck_row(5, oid, "seff_cand", isa, creg)
                r["s_effective_bytes"] = seff
                r.update({
                    "operation": "encode", "plan_mode": "cached", "pool_stripes": "64",
                    "distinct_accessed_bytes": "1310720", "plan_create_ns": "100", "encode_ns": ens,
                    "verify_witness_ns": "0", "plan_bytes": "1024", "concurrent_sched_bytes": "0",
                    "worker_workspace_bytes": "2048", "total_live_bytes_all_workers": "3072",
                    "alloc_control_count": "3", "hot_path_alloc_count": "0", "hot_path_mmap_sbrk_count": "0",
                    "hot_path_alloc_peak_bytes": "0", "hot_path_retained_bytes": "0",
                    "kat_sha256_prefix": "0123456789abcdef",
                })
                w.writerow(r)
            # xor_diff_micro row must preserve operation="xor_diff_micro" and output_bytes=threads*s_req
            rx = _ck_row(5, "ox1", "lynx_c11_xor_diff", "AVX2", "cold_dram")
            rx["profile_id"] = "xor_diff_micro"
            rx["threads"] = "4"
            rx.update({
                "operation": "xor_diff_micro", "plan_mode": "warm_plan", "pool_stripes": "64",
                "distinct_accessed_bytes": "786432", "plan_create_ns": "0", "encode_ns": "10000",
                "verify_witness_ns": "0", "plan_bytes": "0", "concurrent_sched_bytes": "0",
                "worker_workspace_bytes": "0", "total_live_bytes_all_workers": "0",
                "alloc_control_count": "3", "hot_path_alloc_count": "0", "hot_path_mmap_sbrk_count": "0",
                "hot_path_alloc_peak_bytes": "0", "hot_path_retained_bytes": "0",
                "kat_sha256_prefix": "0123456789abcdef",
            })
            w.writerow(rx)

        with open(p7_r3, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr7)
            w.writeheader()
            # Challenger forged-digest trial: correct_ns=0, sha256_ns=591253 -> reject_ns_p50 MUST be 591253.0!
            rc1 = _ck_row(7, "o7c1", "seff_cand", "AVX2", "cold_dram")
            rc1.update({
                "sub_axis": "7B", "scrub_mode": "", "scrub_group": "", "scrub_label_or_plane": "",
                "scrub_target_node": "", "scrub_check_row": "",
                "fault_pattern": "auth_digest_forged_reject", "fault_coords_json": "[0]",
                "e_injected": "1", "s_injected": "0", "syndrome_rank": "0", "auth_enabled": "1",
                "expected_status": "LYNX_ERR_CORRUPT_DATA", "actual_status": "LYNX_ERR_CORRUPT_DATA",
                "eligible_positions": "16", "logical_read_bytes": "1048576", "phys_read_bytes": "1048576",
                "phys_overread_unchecked_bytes": "0", "detected_count": "1",
                "read_but_invisible_count": "0", "unread_count": "0", "witness_extra_phys_bytes": "0",
                "locate_ns": "0", "correct_ns": "0", "verify_eq_ns": "0",
                "sha256_ns": "591253", "commit_ns": "0",
                "changed_payload_bytes": "0", "changed_report_bytes": "0",
                "false_accept": "0", "false_reject": "0",
            })
            # Mutated forged-reject trial MUST NOT be counted as passed!
            rc2 = dict(rc1)
            rc2["observation_id"] = "o7c2"
            rc2["changed_payload_bytes"] = "4"
            w.writerow(rc1)
            w.writerow(rc2)

        diag_r3 = build_diagnostics_report(os.path.join(td, "none.csv"), os.path.join(td, "none2.csv"), p5_r3, os.path.join(td, "diag_r3.json"), "st1", raw7_csv=p7_r3)
        by_var3 = {a["adapter_variant"]: a for a in diag_r3["arena_analysis"]}
        sc = by_var3["seff_cand"]
        # Exact 2.0x speedup on s_effective=65536 (NOT 4.0x from colliding with s_effective=69632)!
        assert sc["isa_ladder_ref"]["s_effective_bytes"] == 65536, sc["isa_ladder_ref"]
        assert sc["isa_ladder"]["AVX2"]["ops"]["encode"]["speedup_vs_scalar"] == 2.0, sc["isa_ladder"]
        # Warm-only AVX512_GFNI did NOT displace cold_dram AVX2 core flagship!
        assert sc["strongest_flagship_shape"]["cache_regime"] == "cold_dram"
        assert sc["strongest_flagship_shape"]["isa_actual"] == "AVX2"
        assert sc["warm_cache_flagship"]["isa_actual"] == "AVX512_GFNI"
        # xor_diff_micro preserved operation name & exact 4 * 65536 / 10000 = 26.214 GB/s goodput!
        xc = by_var3["lynx_c11_xor_diff"]
        assert xc["strongest_flagship_shape"]["operation"] == "xor_diff_micro", xc["strongest_flagship_shape"]
        assert abs(xc["strongest_flagship_shape"]["output_goodput_gbs_p50"] - 26.214) < 0.01
        # Axis 7 challenger reject_ns_p50 == 591253.0 and mutated trial NOT counted passed (passed == 1/2)!
        vtc_profs = [p["integrity_vtc"] for p in diag_r3["profiles"] if p["integrity_vtc"]]
        assert len(vtc_profs) == 1
        assert vtc_profs[0]["forged_reject_trials"]["reject_ns_p50"] == 591253.0, vtc_profs[0]
        assert vtc_profs[0]["forged_reject_trials"]["passed"] == 1, vtc_profs[0]
        assert vtc_profs[0]["passed_trials"] == 1, vtc_profs[0]

        # 6c (R4 P1-8..P1-12): Verify integer microsecond rusage_delta_ticks (no float round-up),
        # cross-CPU & pooled-excess provisional reconciliation, clean MT exit, CSV/JSON forged-reject
        # latency parity with missing timing, DERIVED zero-timing kat_pass_count=0, and mixed-status PK rejection.
        assert rusage_delta_ticks(0.41, 0.0, 0.51, 0.0, 100) == 10, rusage_delta_ticks(0.41, 0.0, 0.51, 0.0, 100)
        assert rusage_delta_ticks(0.41, 0.10, 0.51, 0.20, 100) == 20
        assert rusage_delta_ticks(0.50, 0.0, 0.500001, 0.0, 100) == 1
        assert rusage_delta_ticks(0.50, 0.0, 0.50, 0.0, 100) == 0

        # Cross-CPU exit: worker 5001 exited on CPU 1 while CPU 0 had 10% external load -> MUST contaminate CPU 0!
        mon_cross = PerCoreContaminationMonitor(5000, {0, 1}, max_ext_cpu_pct=5.0)
        mon_cross._cpu_prev = {0: (100, 1000), 1: (100, 1000)}
        mon_cross._thr_prev = {(5000, 5000): ("lynx_bench", 10, 0), (5000, 5001): ("lynx_bench", 10, 1)}
        mon_cross._record_sample(
            {0: (120, 1100), 1: (115, 1100)}, {(5000, 5000): ("lynx_bench", 20, 0)}, defer_stat_only=True
        )
        mon_cross._reconcile_provisional_residuals(unaccounted_bench_ticks=15)
        assert mon_cross.contaminated is True and mon_cross.max_observed_ext_pct == 10.0, (
            mon_cross.contaminated, mon_cross.max_observed_ext_pct, mon_cross.events
        )
        assert any(e.get("cpu") == 0 for e in mon_cross.events), mon_cross.events

        # Pooled-excess guard: BOTH CPU 0 and CPU 1 exited; CPU 0 had 6% external + CPU 1 had 2% bench (budget=2).
        # Must NOT smear 6% across two CPUs into 4% + 2% < 5%!
        mon_pool = PerCoreContaminationMonitor(5000, {0, 1}, max_ext_cpu_pct=5.0)
        mon_pool._cpu_prev = {0: (100, 1000), 1: (100, 1000)}
        mon_pool._thr_prev = {(5000, 5000): ("lynx_bench", 10, 0), (5000, 5001): ("lynx_bench", 10, 1)}
        mon_pool._record_sample({0: (106, 1100), 1: (102, 1100)}, {}, defer_stat_only=True, is_final=True)
        mon_pool._reconcile_provisional_residuals(unaccounted_bench_ticks=2)
        assert mon_pool.contaminated is True and mon_pool.max_observed_ext_pct == 6.0, (
            mon_pool.contaminated, mon_pool.max_observed_ext_pct
        )

        # Clean multi-thread exit (all 4 pinned workers exit together cleanly with exact matching rusage ticks).
        mon_mt = PerCoreContaminationMonitor(5000, {0, 1, 2, 3}, max_ext_cpu_pct=5.0, expected_bench_cpus={0, 1, 2, 3})
        mon_mt._cpu_prev = {c: (100, 1000) for c in range(4)}
        mon_mt._thr_prev = {(5000, 5000 + c): ("lynx_bench", 10, c) for c in range(4)}
        mon_mt._record_sample({c: (110, 1100) for c in range(4)}, {}, defer_stat_only=True, is_final=True)
        mon_mt._reconcile_provisional_residuals(unaccounted_bench_ticks=40)
        assert mon_mt.contaminated is False and mon_mt.max_observed_ext_pct == 0.0, (
            mon_mt.contaminated, mon_mt.max_observed_ext_pct
        )

        # CSV vs JSON Axis 7 forged_reject_ns parity when an empty-timing forged row coexists with valid row.
        p7_r4 = os.path.join(td, "r7_r4.csv")
        s7_r4 = os.path.join(td, "axis7_integrity_summary.csv")
        with open(p7_r4, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr7)
            w.writeheader()
            w.writerow(rc1)
            rc_empty = dict(rc1)
            rc_empty["observation_id"] = "o7c_empty"
            rc_empty["correct_ns"] = ""
            rc_empty["sha256_ns"] = ""
            w.writerow(rc_empty)
        summarize_raw_axis(p7_r4, s7_r4, 7)
        with open(s7_r4, "r", encoding="utf-8", newline="") as f:
            s7_rows = list(csv.DictReader(f))
        assert len(s7_rows) == 1 and float(s7_rows[0]["p50"]) == 591253.0, s7_rows
        diag_r4 = build_diagnostics_report(
            os.path.join(td, "none.csv"), os.path.join(td, "none2.csv"), p5_r3, os.path.join(td, "diag_r4.json"), "st1", raw7_csv=p7_r4
        )
        vtc_r4 = [p["integrity_vtc"] for p in diag_r4["profiles"] if p["integrity_vtc"]][0]
        assert vtc_r4["forged_reject_trials"]["reject_ns_p50"] == 591253.0, vtc_r4
        assert vtc_r4["forged_reject_trials"]["passed"] == 1, vtc_r4

        # Zero-timing DERIVED OK row MUST NOT count in kat_pass_count; mixed status in same 16-col PK MUST raise!
        p2_r4 = os.path.join(td, "r2_r4.csv")
        s2_r4 = os.path.join(td, "axis2_rebuild_walltime_summary.csv")
        with open(p2_r4, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr2)
            w.writeheader()
            rd = _ck_row(2, "o2d_zero", "full_cand", "AVX2", "cold_dram")
            rd.update({
                "evidence_kind": "DERIVED", "cpu_obs_table": "axis2_rebuild_walltime_obs.csv",
                "cpu_obs_id": "o2b", "model_id": "single_disk_pipe",
                "operation": "repair_single", "plan_mode": "cached", "pool_stripes": "64",
                "distinct_accessed_bytes": "524288", "plan_create_ns": "100", "sched_create_ns": "50",
                "gather_ns": "100", "exec_ns": "25000", "commit_ns": "0", "total_cpu_ns": "25000",
                "output_bytes": "65536", "verify_kat_passed": "1", "sector_bytes": "4096",
                "queue_depth": "1", "transfer_cap_bytes": "131072",
                "model_disk_us": "10.0", "model_net_star_us": "10.0", "model_wall_serial_us": "20.0",
                "model_wall_pipe_us": "0.0", "model_ppr_state_bytes": "0", "model_wall_ppr_us": "0.0",
                "direct_io_measured_us": "",
            })
            w.writerow(rd)
        summarize_raw_axis(p2_r4, s2_r4, 2)
        with open(s2_r4, "r", encoding="utf-8", newline="") as f:
            s2_rows = list(csv.DictReader(f))
        assert len(s2_rows) == 1 and s2_rows[0]["kat_pass_count"] == "0", s2_rows

        p5_mix = os.path.join(td, "r5_mix.csv")
        with open(p5_mix, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr5)
            w.writeheader()
            w.writerow(r5a)
            r5_bad = dict(r5a)
            r5_bad["observation_id"] = "o5_mix_unsup"
            r5_bad["status"] = "UNSUPPORTED"
            r5_bad["unsupported_reason"] = "test_mix"
            w.writerow(r5_bad)
        mix_rejected = False
        try:
            summarize_raw_axis(p5_mix, os.path.join(td, "axis5_encode_memory_summary.csv"), 5)
        except ValueError:
            mix_rejected = True
        assert mix_rejected, "summarize_raw_axis failed to reject mixed status inside same 16-col PK"

        # 6d (HZ=100 Live-Host Calibration): Verify own_ancestor_pids exclusion, 1.0s default poll interval,
        # 1-tick HZ=100 jiffy quantization tolerance on short (<40 tick) intervals with ext_thr_dt == 0,
        # strict rejection on 2+ ticks or ext_thr_dt > 0, and fast MT exit before first poll across expected_bench_cpus.
        anc = own_ancestor_pids()
        assert os.getpid() in anc and (os.getppid() <= 1 or os.getppid() in anc), anc
        chain_map = {100: 200, 200: 300, 300: 1}
        assert own_ancestor_pids(100, ppid_reader=lambda p: chain_map.get(p, 0)) == {100, 200, 300}
        assert PerCoreContaminationMonitor(5000, {16}).poll_interval_sec == 1.0
        # Grandparent/ancestor PID (8888) excluded in both competing-process & per-core monitor
        comp_anc = evaluate_competing_processes(
            {(8888, 8888): ("agy", 10, 0)},
            {(8888, 8888): ("agy", 30, 0)},
            my_pid=1000,
            parent_pid=2000,
            kthread_checker=lambda _: False,
            exclude_pids={8888},
        )
        assert comp_anc == [], comp_anc
        pct_anc, ev_anc = PerCoreContaminationMonitor.evaluate_delta(
            5000,
            {16},
            {16: (100, 1000)},
            {16: (110, 1100)},
            {(8888, 8888): ("agy", 10, 16)},
            {(8888, 8888): ("agy", 20, 16)},
            5.0,
            self_pid=7777,
            exclude_pids={8888},
        )
        assert pct_anc == 0.0 and ev_anc == [], (pct_anc, ev_anc)
        # 1-jiffy quantization on short 18-tick interval with ext_thr_dt == 0 -> tolerated (0.0%),
        # while 2 ticks (11.1%) or direct ext_thr_dt=1 (5.56%) STILL contaminates!
        pct_q1, ev_q1 = PerCoreContaminationMonitor.evaluate_delta(
            5000, {20}, {20: (100, 1000)}, {20: (101, 1018)}, {}, {}, 5.0, self_pid=7777
        )
        assert pct_q1 == 0.0 and ev_q1 == [], (pct_q1, ev_q1)
        pct_q2, ev_q2 = PerCoreContaminationMonitor.evaluate_delta(
            5000, {20}, {20: (100, 1000)}, {20: (102, 1018)}, {}, {}, 5.0, self_pid=7777
        )
        assert pct_q2 > 10.0 and len(ev_q2) == 1, (pct_q2, ev_q2)
        pct_qext, ev_qext = PerCoreContaminationMonitor.evaluate_delta(
            5000,
            {20},
            {20: (100, 1000)},
            {20: (101, 1018)},
            {(9999, 9999): ("ext", 10, 20)},
            {(9999, 9999): ("ext", 11, 20)},
            5.0,
            self_pid=7777,
        )
        assert pct_qext > 5.0 and len(ev_qext) == 1, (pct_qext, ev_qext)
        # Fast <1-poll MT binary exiting before any poll: expected_bench_cpus={16..23} gets exact rusage credit!
        mon_mt_fast = PerCoreContaminationMonitor(
            5000, set(range(16, 24)), max_ext_cpu_pct=5.0, expected_bench_cpus=set(range(16, 24))
        )
        mon_mt_fast._cpu_prev = {c: (100, 1000) for c in range(16, 24)}
        mon_mt_fast._thr_prev = {}
        mon_mt_fast._record_sample({c: (110, 1020) for c in range(16, 24)}, {}, defer_stat_only=True, is_final=True)
        mon_mt_fast._reconcile_provisional_residuals(unaccounted_bench_ticks=80)
        assert mon_mt_fast.contaminated is False and mon_mt_fast.max_observed_ext_pct == 0.0, (
            mon_mt_fast.contaminated, mon_mt_fast.max_observed_ext_pct
        )

        # 6e (Cycle-2 1T Isolated Core + SMT Sibling Monitoring): Verify cpulist parser,
        # resolve_monitored_cpus defaults for 1T vs MT vs --monitor-all-cpus, offline sibling
        # filtering, and contamination isolation from unrelated-CCD ticks while catching SMT sibling!
        assert parse_linux_cpu_list("16,80") == {16, 80}
        assert parse_linux_cpu_list("0-2,64-65\n") == {0, 1, 2, 64, 65}
        for bad_cpulist in ["", "16,,80", "5-2", "abc", "-1", "0-4294967295", "70000"]:
            bad_raised = False
            try:
                parse_linux_cpu_list(bad_cpulist)
            except ValueError:
                bad_raised = True
            assert bad_raised, f"parse_linux_cpu_list failed to reject {bad_cpulist!r}"

        all_128 = set(range(128))
        assert resolve_monitored_cpus(
            all_128, 16, threads=1, monitor_all_cpus=False, smt_resolver=lambda _: {16, 80}, online_cpus=all_128
        ) == ({16, 80}, True)
        assert resolve_monitored_cpus(
            all_128, 16, threads=1, monitor_all_cpus=True, smt_resolver=lambda _: {16, 80}, online_cpus=all_128
        ) == (all_128, None)
        assert resolve_monitored_cpus(
            set(range(16, 24)), 16, threads=8, monitor_all_cpus=False, smt_resolver=lambda _: {16, 80}, online_cpus=all_128
        ) == (set(range(16, 24)), None)
        assert resolve_monitored_cpus(
            all_128, 16, threads=1, monitor_all_cpus=False, smt_resolver=lambda _: {16, 80}, online_cpus={16}
        ) == ({16}, True)
        # Missing, unreadable, or malformed sysfs topology fails CLOSED to full affinity_cpus!
        assert discover_smt_siblings(16, sysfs_root=os.path.join(td, "nonexistent_sysfs")) is None
        bad_sysfs = os.path.join(td, "bad_sysfs", "cpu16", "topology")
        os.makedirs(bad_sysfs, exist_ok=True)
        with open(os.path.join(bad_sysfs, "thread_siblings_list"), "w", encoding="utf-8") as f:
            f.write("not-a-cpulist\n")
        assert discover_smt_siblings(16, sysfs_root=os.path.join(td, "bad_sysfs")) is None
        assert resolve_monitored_cpus(
            all_128, 16, threads=1, monitor_all_cpus=False,
            smt_resolver=lambda c: discover_smt_siblings(c, sysfs_root=os.path.join(td, "nonexistent_sysfs")),
            online_cpus=all_128,
        ) == (all_128, False)
        assert resolve_monitored_cpus(
            all_128, 16, threads=1, monitor_all_cpus=False,
            smt_resolver=lambda c: discover_smt_siblings(c, sysfs_root=os.path.join(td, "bad_sysfs")),
            online_cpus=all_128,
        ) == (all_128, False)
        assert resolve_monitored_cpus(
            all_128, 16, threads=1, monitor_all_cpus=False,
            smt_resolver=lambda _: {80},  # malformed: missing pin_cpu itself
            online_cpus=all_128,
        ) == (all_128, False)
        # Unrelated CCD CPU 32 spiking 50% does NOT contaminate 1T monitor watching {16, 80},
        # while SMT sibling CPU 80 spiking 20% DOES immediately contaminate!
        pct_unrel, ev_unrel = PerCoreContaminationMonitor.evaluate_delta(
            5000,
            {16, 80},
            {16: (100, 1000), 80: (100, 1000), 32: (100, 1000)},
            {16: (180, 1100), 80: (100, 1100), 32: (150, 1100)},
            {(5000, 5000): ("lynx_bench", 10, 16), (9999, 9999): ("bg", 10, 32)},
            {(5000, 5000): ("lynx_bench", 90, 16), (9999, 9999): ("bg", 60, 32)},
            5.0,
            self_pid=7777,
        )
        assert pct_unrel == 0.0 and ev_unrel == [], (pct_unrel, ev_unrel)
        # Off-core migration from idle SMT sibling (prev_cpu=80 -> cpu1=32, cpu80 busy_dt=0)
        # MUST NOT cause a false abort, while genuine pre-migration work on cpu80 IS caught!
        pct_mig_idle, ev_mig_idle = PerCoreContaminationMonitor.evaluate_delta(
            5000,
            {16, 80},
            {16: (100, 1000), 80: (100, 1000), 32: (100, 1000)},
            {16: (180, 1100), 80: (100, 1100), 32: (150, 1100)},
            {(5000, 5000): ("lynx_bench", 10, 16), (9999, 9999): ("bg_migrated", 10, 80)},
            {(5000, 5000): ("lynx_bench", 90, 16), (9999, 9999): ("bg_migrated", 60, 32)},
            5.0,
            self_pid=7777,
        )
        assert pct_mig_idle == 0.0 and ev_mig_idle == [], (pct_mig_idle, ev_mig_idle)
        pct_mig_real, ev_mig_real = PerCoreContaminationMonitor.evaluate_delta(
            5000,
            {16, 80},
            {16: (100, 1000), 80: (100, 1000), 32: (100, 1000)},
            {16: (180, 1100), 80: (120, 1100), 32: (130, 1100)},
            {(5000, 5000): ("lynx_bench", 10, 16), (9999, 9999): ("bg_migrated", 10, 80)},
            {(5000, 5000): ("lynx_bench", 90, 16), (9999, 9999): ("bg_migrated", 60, 32)},
            5.0,
            self_pid=7777,
        )
        assert pct_mig_real == 20.0 and len(ev_mig_real) == 1 and ev_mig_real[0]["cpu"] == 80, (pct_mig_real, ev_mig_real)
        pct_smt, ev_smt = PerCoreContaminationMonitor.evaluate_delta(
            5000,
            {16, 80},
            {16: (100, 1000), 80: (100, 1000)},
            {16: (180, 1100), 80: (120, 1100)},
            {(5000, 5000): ("lynx_bench", 10, 16), (9999, 9999): ("smt_noisy", 10, 80)},
            {(5000, 5000): ("lynx_bench", 90, 16), (9999, 9999): ("smt_noisy", 30, 80)},
            5.0,
            self_pid=7777,
        )
        assert pct_smt == 20.0 and len(ev_smt) == 1 and ev_smt[0]["cpu"] == 80, (pct_smt, ev_smt)

        # CLI upper bounds: threads > 256 and uint64 overflow in shard_sizes rejected!
        for bad_r3 in [{"threads": 257}, {"shard_sizes": str(1 << 64)}]:
            raised = False
            try:
                validate_cli_args(_base_ns(**bad_r3))
            except ValueError:
                raised = True
            assert raised, f"validate_cli_args failed to reject {bad_r3}"

    # 7. Run schema validator self-test
    assert vschema.run_self_test() == 0

    print("[run_lynx_benchmarks] self-test PASS (lockfile, /proc/task/stat, competing/contamination, CLI, merge, diagnostics, schema)")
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
    ap.add_argument("--microscope", action="store_true", help="Mode-B Quiet Microscope 0 / Checkpoint / Final Arena preset")
    ap.add_argument("--families", default="all", help="Lynx Arena families: all or comma list of clay,cyclic,lrc")
    ap.add_argument("--isa-sweep", action="store_true", help="Sweep all host-supported ISAs (SCALAR..AVX512_GFNI)")
    ap.add_argument("--shard-sizes", default="", help="Optional comma-separated shard byte sizes for bench_adapter_lynx")
    ap.add_argument("--cache-regime", default="auto", help="Cache regime for bench_adapter_lynx: auto|cold_dram|warm_cache|both")
    ap.add_argument("--reps", type=int, default=0, help="Override timed repetition count for bench_adapter_lynx")
    ap.add_argument("--max-ring-mib", type=int, default=0, help="Optional cold-DRAM ring memory cap in MiB for bench_adapter_lynx (0=default)")
    ap.add_argument("--max-op-ms", type=int, default=-1, help="Optional per-op adaptive timing cap in ms for bench_adapter_lynx (-1=default)")
    ap.add_argument(
        "--monitor-all-cpus",
        action="store_true",
        help="Monitor every CPU in process affinity mask even for 1T runs (default for 1T monitors {pin_cpu, smt_sibling} after global quiet-host preflight)",
    )
    ap.add_argument("--smoke-test", action="store_true", help="Mode-A untimed correctness/schema smoke run")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-tests and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.lockfile)

    if not args.build_dir or not args.out_dir:
        ap.error("--build-dir and --out-dir are required unless --self-test is set")

    try:
        requested_families = validate_cli_args(args)
    except ValueError as exc:
        ap.error(str(exc))

    if args.microscope:
        # Quiet Microscope 0 contract: enforce strict loadavg <= 0.15 sustained >= 30s, <= 5% ext CPU, 0 competing procs.
        args.max_loadavg = min(args.max_loadavg, 0.15)
        args.quiet_hold_sec = max(args.quiet_hold_sec, 30.0)
        args.max_ext_cpu_pct = min(args.max_ext_cpu_pct, 5.0)

    validate_competitors_lock(args.lockfile)
    preflight = quiet_host_preflight(args.max_loadavg, args.quiet_hold_sec, args.smoke_test)

    prefix = "microscope_" if args.microscope else ("smoke_" if args.smoke_test else "bench_")
    run_id = args.run_id or (prefix + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    raw_dir = os.path.join(args.out_dir, "raw")
    sum_dir = os.path.join(args.out_dir, "summary")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(sum_dir, exist_ok=True)

    target_cpus: Set[int] = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else {0}
    pin_cpu = min(target_cpus)
    online_cpus = set(sample_proc_per_cpu_ticks().keys())
    monitored_cpus, smt_topology_discovered = resolve_monitored_cpus(
        target_cpus,
        pin_cpu,
        args.threads,
        monitor_all_cpus=args.monitor_all_cpus,
        online_cpus=online_cpus if online_cpus else None,
    )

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
    ax4_parts: List[str] = []
    ax5_parts: List[str] = []
    ax7_parts: List[str] = []
    exec_reports: List[Dict[str, object]] = []
    lynx_adapter_ran = False
    canon_families = "all" if requested_families == {"clay", "cyclic", "lrc"} else ",".join(sorted(requested_families))

    with tempfile.TemporaryDirectory(prefix="lynx_bench_parts_") as tmp_parts:
        harness_bin = find_bin("lynx_bench_harness")
        if harness_bin is None:
            raise FileNotFoundError(f"Could not find lynx_bench_harness under {args.build_dir}")
        if args.microscope and find_bin("bench_adapter_lynx") is None:
            raise FileNotFoundError(f"--microscope requires bench_adapter_lynx under {args.build_dir}")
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
        h_expected_cpus = {pin_cpu} if args.threads == 1 else set(target_cpus)
        exec_reports.append(
            run_monitored_command(cmd, monitored_cpus, args.max_ext_cpu_pct, args.smoke_test, expected_bench_cpus=h_expected_cpus)
        )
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
            p4 = os.path.join(tmp_parts, f"{aname}_ax4.csv")
            p5 = os.path.join(tmp_parts, f"{aname}_ax5.csv")
            p7 = os.path.join(tmp_parts, f"{aname}_ax7.csv")
            acmd = [abin, "--run-id", run_id, "--pin-cpu", str(pin_cpu), "--out-axis1", p1, "--out-axis2", p2, "--out-axis5", p5]
            if aname == "bench_adapter_lynx":
                lynx_adapter_ran = True
                acmd.extend(["--out-axis4", p4, "--out-axis7", p7, "--families", canon_families, "--cache-regime", args.cache_regime])
                if args.microscope:
                    acmd.append("--microscope")
                if args.isa_sweep:
                    acmd.append("--isa-sweep")
                if args.shard_sizes:
                    acmd.extend(["--shard-sizes", args.shard_sizes])
                if args.reps > 0:
                    acmd.extend(["--reps", str(args.reps)])
                if args.max_ring_mib > 0:
                    acmd.extend(["--max-ring-mib", str(args.max_ring_mib)])
                if args.max_op_ms >= 0:
                    acmd.extend(["--max-op-ms", str(args.max_op_ms)])
            if aname == "bench_adapter_cheetah":
                acmd.extend(["--threads", str(args.threads)])
                a_expected_cpus = {pin_cpu} if args.threads == 1 else set(target_cpus)
            elif aname == "bench_adapter_leopard":
                acmd.extend(["--threads", str(args.threads)])
                a_expected_cpus = {pin_cpu}
            else:
                a_expected_cpus = {pin_cpu}
            if args.smoke_test:
                acmd.append("--smoke")
            exec_reports.append(
                run_monitored_command(acmd, monitored_cpus, args.max_ext_cpu_pct, args.smoke_test, expected_bench_cpus=a_expected_cpus)
            )
            ax1_parts.append(p1)
            ax2_parts.append(p2)
            ax5_parts.append(p5)
            if aname == "bench_adapter_lynx":
                ax4_parts.append(p4)
                ax7_parts.append(p7)

        raw1 = os.path.join(raw_dir, "axis1_io_extents_obs.csv")
        raw2 = os.path.join(raw_dir, "axis2_rebuild_walltime_obs.csv")
        raw4 = os.path.join(raw_dir, "axis4_overwrite_obs.csv")
        raw5 = os.path.join(raw_dir, "axis5_encode_memory_obs.csv")
        raw7 = os.path.join(raw_dir, "axis7_integrity_obs.csv")
        merge_csv_files(raw1, ax1_parts, vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis1_io_extents_obs.csv"])
        merge_csv_files(raw2, ax2_parts, vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis2_rebuild_walltime_obs.csv"])
        merge_csv_files(raw4, ax4_parts, vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis4_overwrite_obs.csv"])
        merge_csv_files(raw5, ax5_parts, vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis5_encode_memory_obs.csv"])
        merge_csv_files(raw7, ax7_parts, vschema.COMMON_KEY_COLS + vschema.RAW_AXIS_TAIL_COLS["axis7_integrity_obs.csv"])

    if lynx_adapter_ran:
        verify_requested_families_present(raw5, requested_families)

    sum1 = os.path.join(sum_dir, "axis1_io_extents_summary.csv")
    sum2 = os.path.join(sum_dir, "axis2_rebuild_walltime_summary.csv")
    sum4 = os.path.join(sum_dir, "axis4_overwrite_summary.csv")
    sum5 = os.path.join(sum_dir, "axis5_encode_memory_summary.csv")
    sum7 = os.path.join(sum_dir, "axis7_integrity_summary.csv")
    summarize_raw_axis(raw1, sum1, 1)
    summarize_raw_axis(raw2, sum2, 2)
    summarize_raw_axis(raw4, sum4, 4)
    summarize_raw_axis(raw5, sum5, 5)
    summarize_raw_axis(raw7, sum7, 7)

    diag_path = os.path.join(args.out_dir, "diagnostics_report.json")
    build_diagnostics_report(
        raw1,
        raw2,
        raw5,
        diag_path,
        run_id,
        roofline_1t_gbs=args.roofline_1t_gbs,
        roofline_mt_gbs=args.roofline_mt_gbs,
        raw4_csv=raw4,
        raw7_csv=raw7,
    )

    any_alloc_wrap = any(ex.get("alloc_wrap_enabled") is True for ex in exec_reports)
    wrapped_symbols = (
        [
            "malloc", "calloc", "realloc", "reallocarray", "free",
            "posix_memalign", "aligned_alloc", "memalign", "valloc", "pvalloc",
            "_Znwm", "_Znam", "_ZnwmSt11align_val_t", "_ZnamSt11align_val_t",
            "_ZnwmRKSt9nothrow_t", "_ZnamRKSt9nothrow_t",
            "_ZnwmSt11align_val_tRKSt9nothrow_t", "_ZnamSt11align_val_tRKSt9nothrow_t",
            "mmap", "munmap", "mremap", "brk", "sbrk",
        ]
        if any_alloc_wrap
        else []
    )

    manifest = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "preset": "microscope" if args.microscope else ("smoke" if args.smoke_test else "default"),
        "utc_completed": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": 987,
        "competitors_lock_sha256": sha256_file(args.lockfile),
        "diagnostics_report_sha256": sha256_file(diag_path),
        "cli_invocation": sys.argv,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_affinity_cpuset": sorted(target_cpus),
            "pin_cpu": pin_cpu,
            "monitored_cpus": sorted(monitored_cpus),
            "monitor_all_cpus": bool(args.monitor_all_cpus),
            "smt_topology_discovered": smt_topology_discovered,
        },
        "preflight": preflight,
        "alloc_wrap_enabled": any_alloc_wrap,
        "wrapped_heap_and_vm_symbols": wrapped_symbols,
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
            "raw/axis4_overwrite_obs.csv": sha256_file(raw4),
            "raw/axis5_encode_memory_obs.csv": sha256_file(raw5),
            "raw/axis7_integrity_obs.csv": sha256_file(raw7),
            "summary/axis1_io_extents_summary.csv": sha256_file(sum1),
            "summary/axis2_rebuild_walltime_summary.csv": sha256_file(sum2),
            "summary/axis4_overwrite_summary.csv": sha256_file(sum4),
            "summary/axis5_encode_memory_summary.csv": sha256_file(sum5),
            "summary/axis7_integrity_summary.csv": sha256_file(sum7),
        },
    }
    manifest_path = os.path.join(args.out_dir, "provenance_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, allow_nan=False)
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
