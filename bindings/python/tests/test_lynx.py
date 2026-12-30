from __future__ import annotations

import copy
import hashlib
import os
import pickle
import struct
import threading
import unittest

import lynx
from lynx import _ffi


def make_shard(seed: int, n: int) -> bytearray:
    return bytearray((((i * 73) ^ (seed * 131) ^ ((i >> 8) * 37)) + 19) & 0xFF for i in range(n))


class TestLynxBindings(unittest.TestCase):
    def _run_winner(
        self,
        name: str,
        cfg: lynx.Config,
        single_lost: int,
        multi_lost: tuple[int, ...],
        corrupt_node: int | None,
    ) -> None:
        with lynx.Plan(cfg) as plan, lynx.Workspace() as ws:
            info = plan.info()
            inspected = lynx.inspect_wire(info.wire)
            self.assertEqual((inspected.k, inspected.r, inspected.l, inspected.shard_bytes), (cfg.k, cfg.r, cfg.l, cfg.shard_bytes))

            with lynx.Plan.from_wire(info.wire) as wire_plan:
                self.assertEqual(wire_plan.info().wire_hash, info.wire_hash)

            data = [make_shard(i + 1, cfg.shard_bytes) for i in range(cfg.k)]
            parity = plan.encode(data, ws=ws)
            shards = data + parity

            digest = plan.stripe_digest(data, stripe_id=42, generation=7, ws=ws)
            auth = lynx.StripeAuth(stripe_id=42, generation=7, expected_digest=digest)
            plan.verify(shards, auth=auth, ws=ws)

            # 1. Sub-K minimum-I/O single-node repair (both repair_shards and repair_flat)
            with plan.prepare_repair(lynx.RepairRequest([single_lost], [single_lost])) as sched:
                with self.assertRaises(lynx.LynxError):
                    plan.close()
                io = sched.io_info()
                full_rs = cfg.k * cfg.shard_bytes
                phys_cap = full_rs if (cfg.shard_bytes >= 16384 or cfg.l > 0) else ((cfg.k + cfg.r - 1) * ((cfg.shard_bytes + 4095) & ~4095) + 1)
                self.assertLess(io.logical_bytes, full_rs, f"{name}: logical I/O not sub-K")
                self.assertLess(io.physical_bytes, phys_cap, f"{name}: physical I/O not sub-K")

                rec = sched.repair_shards(shards, ws=ws)
                self.assertEqual(rec[0], shards[single_lost], f"{name}: repair_shards mismatch")

                rec_flat = sched.repair_flat(shards, ws=ws)
                self.assertEqual(rec_flat[0], shards[single_lost], f"{name}: repair_flat mismatch")

            # 2. Multi-erasure repair
            with plan.prepare_repair(lynx.RepairRequest(multi_lost, multi_lost)) as sched_m:
                rec_m = sched_m.repair_shards(shards, ws=ws)
                for got, node in zip(rec_m, multi_lost):
                    self.assertEqual(got, shards[node], f"{name}: multi repair mismatch at {node}")

            # 3. 1-bit silent corruption locate + transactional heal when BDD supported
            if corrupt_node is not None and (info.caps & lynx.LYNX_CAP_BDD):
                corrupted = [bytearray(s) for s in shards]
                corrupted[corrupt_node][77] ^= 0x80
                with self.assertRaises(lynx.LynxError):
                    plan.verify(corrupted, auth=auth, ws=ws)

                loc = plan.locate(lynx.EcMode.BOUNDED_DISTANCE, corrupted, auth=auth, error_budget=lynx.MAX_RADIUS, ws=ws)
                self.assertEqual(loc.errors, 1)
                self.assertIn(corrupt_node, loc.error_nodes)
                self.assertTrue(loc.authenticated)

                cor = plan.correct_errors(lynx.EcMode.BOUNDED_DISTANCE, corrupted, auth=auth, error_budget=lynx.MAX_RADIUS, ws=ws)
                self.assertEqual(cor.errors, 1)
                self.assertIn(corrupt_node, cor.error_nodes)
                self.assertEqual(corrupted, shards)

    def test_stripe_v2_vector(self) -> None:
        with lynx.Plan(lynx.Config.clay4(6, 1024)) as plan:
            data = [bytes([i]) * 1024 for i in range(6)]
            meta = plan.info().wire_hash + struct.pack("<QQ", 42, 7)
            hashes = [
                hashlib.sha256(_ffi.LYNX_SHARD_DIGEST_DOMAIN + b"\0" + meta + struct.pack("<I", i) + d).digest()
                for i, d in enumerate(data)
            ]
            root = hashlib.sha256(_ffi.LYNX_STRIPE_DIGEST_DOMAIN + b"\0" + meta + b"".join(hashes))
            self.assertEqual(root.hexdigest(), "d22542798fb20b8f3f992368a3cdb8cdd41a9be59cab5f331ca52727c01901f2")
            self.assertEqual(plan.stripe_digest(data, 42, 7), root.digest())
            self.assertEqual(lynx.IntegrityScheme.HELPER_AND_TARGET_SHA256, 3)

    def test_abi_and_helpers(self) -> None:
        self.assertEqual(lynx.abi_version(), lynx.LYNX_ABI_VERSION)
        self.assertNotEqual(lynx.detected_isa(), lynx.Isa.AUTO)

        a = make_shard(11, 4096)
        b = make_shard(29, 4096)
        diff = lynx.xor_diff(a, b)
        self.assertEqual(diff, bytes(x ^ y for x, y in zip(a, b)))

        plan = lynx.Plan(lynx.Config.lrc_mr(12, groups=2, globals=2, shard_bytes=4096))
        plan.close()
        with self.assertRaises(RuntimeError):
            plan.info()

    def test_winner_clay101_shared16_10_4(self) -> None:
        self._run_winner("Clay101 Shared16 10+4", lynx.Config.clay4(10, 65536), 0, (0, 3, 7, 12), 2)

    def test_winner_shared16_r6_10_6(self) -> None:
        self._run_winner("Shared16-r6 10+6", lynx.Config.shared6(10, 65536), 12, (3, 6, 7, 10, 12, 13), 2)

    def test_non_4k_shard_bytes_r6(self) -> None:
        for sb in (2048, 6144):
            self._run_winner(f"Shared16-r6 {sb}B", lynx.Config.shared6(10, sb), 0, (1, 10), None)
        for sb in (4608, 5120, 6144, 33280, 65024, 66048):
            self._run_winner(f"Flat64-r6 {sb}B", lynx.Config.flat6(10, sb), 1, (0, 5), None)

    def test_winner_flat64_r6_10_6(self) -> None:
        self._run_winner("Flat64-r6 10+6", lynx.Config.flat6(10, 32768), 3, (0, 1, 2, 5, 6, 7), 4)

    def test_winner_cyc230_flat_t16_64_16(self) -> None:
        self._run_winner("Cyc230 Flat-T16 64+16", lynx.Config.wide16(65536), 0, (0, 17, 45, 70), None)

    def test_winner_lrc300_mr_sumrank_12_2_2(self) -> None:
        self._run_winner("LRC300 MR-SumRank (12,2,2)", lynx.Config.lrc_mr(12, groups=2, globals=2, shard_bytes=4096), 0, (1, 8, 14), 3)

    def test_winner_lrc311_mr2_gf8_20_2_3(self) -> None:
        self._run_winner("LRC311 MR2-GF8 (20,2,3)", lynx.Config.lrc_mr2(20, globals=3, shard_bytes=4096, layout=lynx.Layout.CIRCULAR_INTERLEAVED), 0, (0, 1, 2, 10, 11), 4)
        for i in range(25):
            r = lynx.lrc_logical_to_ring_slot(20, 2, 3, i)
            self.assertEqual(lynx.lrc_ring_slot_to_logical(20, 2, 3, r), i)
        for i in range(80):
            p = lynx.flat_t16_logical_to_physical_slot(i, 9)
            self.assertEqual(lynx.flat_t16_physical_to_logical_slot(p, 9), i)

    def test_winner_lrc312_mr3_gf8_21_3_3(self) -> None:
        self._run_winner("LRC312 MR3-GF8 (21,3,3)", lynx.Config.lrc_mr3(21, globals=3, shard_bytes=4096), 0, (0, 1, 7, 8, 14, 15), 5)

    def test_ffi_all_25_status_codes(self) -> None:
        from lynx import _ffi

        expected = {
            "LYNX_SUCCESS": 0,
            "LYNX_INVALID_ARGUMENT": -1,
            "LYNX_INVALID_SIZE": -2,
            "LYNX_BAD_ALIGNMENT": -3,
            "LYNX_INVALID_GEOMETRY": -4,
            "LYNX_UNSUPPORTED": -5,
            "LYNX_PLATFORM_UNSUPPORTED": -6,
            "LYNX_NOT_INITIALIZED": -7,
            "LYNX_WORKSPACE_TOO_SMALL": -8,
            "LYNX_STORAGE_TOO_SMALL": -9,
            "LYNX_NEED_MORE_DATA": -10,
            "LYNX_DATA_CORRUPTED": -11,
            "LYNX_UNCORRECTABLE": -12,
            "LYNX_OVERLAP": -13,
            "LYNX_OVERFLOW": -14,
            "LYNX_BAD_SLICE": -15,
            "LYNX_IO_BUDGET_EXCEEDED": -16,
            "LYNX_WIRE_MISMATCH": -17,
            "LYNX_INTEGRITY_FAILURE": -18,
            "LYNX_OUT_OF_MEMORY": -19,
            "LYNX_INTERNAL_ERROR": -20,
            "LYNX_AUTH_REQUIRED": -22,
            "LYNX_STALE": -24,
            "LYNX_DUPLICATE": -25,
            "LYNX_BAD_STATE": -26,
        }
        lib = _ffi.load_lib()
        for name, val in expected.items():
            self.assertEqual(getattr(_ffi, name), val)
            msg = lib.lynx_result_string(val)
            self.assertIsNotNone(msg)
            self.assertGreater(len(msg), 0)

    def test_p0_r2_2_truncated_and_empty_helpers_rejected(self) -> None:
        from lynx import _ffi

        cfgs = (
            lynx.Config.shared6(10, 6144),
            lynx.Config.flat6(10, 6144),
        )
        loss_cases = (
            (0,),
            (0, 5),
            (0, 1, 2, 5, 10, 13),
        )
        for cfg in cfgs:
            with lynx.Plan(cfg) as plan, lynx.Workspace() as ws:
                data = [make_shard(i + 1, plan.shard_bytes) for i in range(plan.k)]
                par = plan.encode(data, ws=ws)
                shards = [bytes(x) for x in (data + par)]

                for erased in loss_cases:
                    with plan.prepare_repair(lynx.RepairRequest(erased, erased)) as sched:
                        io = sched.io_info()
                        self.assertGreater(len(io.sources), 0)
                        helper_node = io.sources[0].node

                        # Erased slots set to empty b"" remain valid:
                        valid_partial = list(shards)
                        for e in erased:
                            valid_partial[e] = b""
                        rec_s = sched.repair_shards(valid_partial, ws=ws)
                        rec_f = sched.repair_flat(valid_partial, ws=ws)
                        for idx, e in enumerate(erased):
                            self.assertEqual(bytes(rec_s[idx]), shards[e])
                            self.assertEqual(bytes(rec_f[idx]), shards[e])

                        # Participating helper empty (0 B), truncated (S - 1 B), or oversized (S + 1 B) MUST fail with LYNX_INVALID_SIZE:
                        for bad_bytes in (b"", shards[helper_node][:-1], shards[helper_node] + b"\x00"):
                            bad = list(valid_partial)
                            bad[helper_node] = bad_bytes
                            with self.assertRaises(lynx.LynxError) as ctx_s:
                                sched.repair_shards(bad, ws=ws)
                            self.assertEqual(ctx_s.exception.code, _ffi.LYNX_INVALID_SIZE)
                            with self.assertRaises(lynx.LynxError) as ctx_f:
                                sched.repair_flat(bad, ws=ws)
                            self.assertEqual(ctx_f.exception.code, _ffi.LYNX_INVALID_SIZE)

    def test_p0_r2_2_sector_4096_rounded_tail_positive(self) -> None:
        cfgs = (
            lynx.Config.shared6(10, 6144),
            lynx.Config.flat6(10, 4608),
            lynx.Config.flat6(10, 6144),
        )
        for cfg in cfgs:
            with lynx.Plan(cfg) as plan, lynx.Workspace() as ws:
                sb = plan.shard_bytes
                data = [make_shard(i + 17, sb) for i in range(plan.k)]
                par = plan.encode(data, ws=ws)
                shards = [bytes(x) for x in (data + par)]

                for erased in ((0,), (0, 1)):
                    with plan.prepare_repair(lynx.RepairRequest(erased, erased), lynx.DeviceReads(4096)) as sched:
                        io = sched.io_info()
                        crossed = any((src.off + src.length) > sb for src in io.sources)
                        self.assertFalse(crossed)

                        partial = list(shards)
                        for e in erased:
                            partial[e] = b""
                        rec_s = sched.repair_shards(partial, ws=ws)
                        rec_f = sched.repair_flat(partial, ws=ws)
                        for idx, e in enumerate(erased):
                            self.assertEqual(bytes(rec_s[idx]), shards[e])
                            self.assertEqual(bytes(rec_f[idx]), shards[e])

    def test_multithreaded_shared_plan_schedule_and_workspace_safety(self) -> None:
        from lynx import _ffi

        cfg_small = lynx.Config.shared6(10, 4096)
        cfg_large = lynx.Config.shared6(10, 65536)
        with (
            lynx.Plan(cfg_small) as plan_s,
            lynx.Plan(cfg_large, workers=4) as plan_l,
            lynx.Workspace(0) as shared_ws,
        ):
            data_s = [make_shard(i + 1, 4096) for i in range(10)]
            par_s = plan_s.encode(data_s, ws=shared_ws)
            shards_s = [bytes(x) for x in (data_s + par_s)]

            data_l = [make_shard(i + 31, 65536) for i in range(10)]
            par_l = plan_l.encode(data_l, ws=shared_ws)
            shards_l = [bytes(x) for x in (data_l + par_l)]

            with (
                plan_s.prepare_repair(lynx.RepairRequest((0, 5), (0, 5))) as sched_s,
                plan_l.prepare_repair(lynx.RepairRequest((2, 11), (2, 11))) as sched_l,
            ):
                # Cross-plan schedule misuse rejected cleanly
                with self.assertRaises(lynx.LynxError) as ctx_cross:
                    with sched_l._pin(expected_parent=plan_s):
                        self.fail("accepted foreign plan")
                self.assertEqual(ctx_cross.exception.code, _ffi.LYNX_INVALID_ARGUMENT)

                # In-flight pin prevents Plan.close() and Schedule.close() from UAF
                with plan_l._pin(), sched_l._pin(expected_parent=plan_l):
                    with self.assertRaises(lynx.LynxError) as ctx_pc:
                        plan_l.close()
                    self.assertEqual(ctx_pc.exception.code, _ffi.LYNX_BAD_STATE)
                    with self.assertRaises(lynx.LynxError) as ctx_sc:
                        sched_l.close()
                    self.assertEqual(ctx_sc.exception.code, _ffi.LYNX_BAD_STATE)

                barrier = threading.Barrier(8)
                errors: list[BaseException] = []
                err_lock = threading.Lock()

                def worker(tid: int) -> None:
                    try:
                        barrier.wait(timeout=10.0)
                        for it in range(12):
                            if ((tid + it) & 1) == 0:
                                p = plan_s.encode(data_s, ws=shared_ws)
                                self.assertEqual([bytes(x) for x in p], shards_s[10:])
                                rec = sched_s.repair_shards(shards_s, ws=shared_ws)
                                self.assertEqual(bytes(rec[0]), shards_s[0])
                                self.assertEqual(bytes(rec[1]), shards_s[5])
                            else:
                                rec_l = sched_l.repair_flat(shards_l, ws=shared_ws)
                                self.assertEqual(bytes(rec_l[0]), shards_l[2])
                                self.assertEqual(bytes(rec_l[1]), shards_l[11])
                                plan_l.verify(shards_l, ws=shared_ws)
                            if (it % 4) == 3 and tid == 0:
                                shared_ws.close()
                    except BaseException as exc:  # noqa: BLE001
                        with err_lock:
                            errors.append(exc)

                threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=30.0)
                    self.assertFalse(th.is_alive())
                if errors:
                    raise errors[0]

    def test_ownership_copy_narrowing_buffer_release_and_fork(self) -> None:
        from lynx import _ffi

        cfg = lynx.Config.shared6(10, 4096)
        with lynx.Plan(cfg) as plan, lynx.Workspace(4096) as ws:
            with plan.prepare_repair(lynx.RepairRequest((0,), (0,))) as sched:
                for obj in (plan, ws, sched):
                    with self.assertRaises(TypeError):
                        copy.copy(obj)
                    with self.assertRaises(TypeError):
                        copy.deepcopy(obj)
                    with self.assertRaises(TypeError):
                        pickle.dumps(obj)

            # Reject ctypes 2**32 / 2**64 modular truncation, negative sizes, booleans, and out-of-range node indices
            with self.assertRaises(lynx.LynxError) as c_k:
                lynx.describe(lynx.Config.shared6(10 + (1 << 32), 4096))
            self.assertEqual(c_k.exception.code, _ffi.LYNX_INVALID_ARGUMENT)

            with self.assertRaises(lynx.LynxError) as c_sb:
                lynx.describe(lynx.Config.shared6(10, 4096 + (1 << 64)))
            self.assertEqual(c_sb.exception.code, _ffi.LYNX_INVALID_ARGUMENT)

            with self.assertRaises(TypeError):
                lynx.describe(lynx.Config.shared6(True, 4096))  # type: ignore[arg-type]

            with self.assertRaises(lynx.LynxError) as c_ws:
                ws.ensure(-1)
            self.assertEqual(c_ws.exception.code, _ffi.LYNX_INVALID_SIZE)

            with self.assertRaises(TypeError):
                ws.ensure(True)  # type: ignore[arg-type]

            with self.assertRaises(lynx.LynxError) as c_mask_neg:
                plan.prepare_repair(lynx.RepairRequest((-1,), (0,)))
            self.assertEqual(c_mask_neg.exception.code, _ffi.LYNX_INVALID_ARGUMENT)

            with self.assertRaises(lynx.LynxError) as c_mask_hi:
                plan.prepare_repair(lynx.RepairRequest((256,), (0,)))
            self.assertEqual(c_mask_hi.exception.code, _ffi.LYNX_INVALID_ARGUMENT)

            # Plan-scoped node masks must also reject indices >= plan.n (e.g. 16 and 255 on a 16-node plan)
            for oob_node in (plan.n, 255):
                with self.assertRaises(lynx.LynxError) as c_oob1:
                    plan.prepare_repair(lynx.RepairRequest((oob_node,), (0,)))
                self.assertEqual(c_oob1.exception.code, _ffi.LYNX_INVALID_ARGUMENT)
                with self.assertRaises(lynx.LynxError) as c_oob2:
                    plan.locate(lynx.EcMode.BOUNDED_DISTANCE, [make_shard(i, 4096) for i in range(plan.n)], erased=(oob_node,), error_budget=lynx.MAX_RADIUS, ws=ws)
                self.assertEqual(c_oob2.exception.code, _ffi.LYNX_INVALID_ARGUMENT)
                with self.assertRaises(lynx.LynxError) as c_oob3:
                    plan.correct_errors(lynx.EcMode.BOUNDED_DISTANCE, [make_shard(i, 4096) for i in range(plan.n)], erased=(oob_node,), error_budget=lynx.MAX_RADIUS, ws=ws)
                self.assertEqual(c_oob3.exception.code, _ffi.LYNX_INVALID_ARGUMENT)

            # Reject 2**32 / 2**32+1 narrowing on ISA (describe, Plan, Plan.from_wire) and repair/locate/correct modes!
            wire_bytes = lynx.describe(cfg).wire
            for bad_enum in (1 << 32, (1 << 32) + 1, -1):
                with self.assertRaises(lynx.LynxError) as e_d:
                    lynx.describe(cfg, isa=bad_enum)  # type: ignore[arg-type]
                self.assertEqual(e_d.exception.code, _ffi.LYNX_INVALID_ARGUMENT)
                with self.assertRaises(lynx.LynxError) as e_p:
                    lynx.Plan(cfg, isa=bad_enum)  # type: ignore[arg-type]
                self.assertEqual(e_p.exception.code, _ffi.LYNX_INVALID_ARGUMENT)
                with self.assertRaises(lynx.LynxError) as e_w:
                    lynx.Plan.from_wire(wire_bytes, isa=bad_enum)  # type: ignore[arg-type]
                self.assertEqual(e_w.exception.code, _ffi.LYNX_INVALID_ARGUMENT)
                with self.assertRaises(lynx.LynxError) as e_rm:
                    plan.prepare_repair(lynx.RepairRequest((0,), (0,), method=bad_enum))  # type: ignore[arg-type]
                self.assertEqual(e_rm.exception.code, _ffi.LYNX_INVALID_ARGUMENT)
                with self.assertRaises(lynx.LynxError) as e_lm:
                    plan.locate(bad_enum, [make_shard(i, 4096) for i in range(plan.n)], error_budget=lynx.MAX_RADIUS, ws=ws)  # type: ignore[arg-type]
                self.assertEqual(e_lm.exception.code, _ffi.LYNX_INVALID_ARGUMENT)
                with self.assertRaises(lynx.LynxError) as e_cm:
                    plan.correct_errors(bad_enum, [make_shard(i, 4096) for i in range(plan.n)], error_budget=lynx.MAX_RADIUS, ws=ws)  # type: ignore[arg-type]
                self.assertEqual(e_cm.exception.code, _ffi.LYNX_INVALID_ARGUMENT)

            with self.assertRaises(lynx.LynxError):
                lynx.StripeAuth(1 << 64, 1, b"\x00" * 32)._to_c()

            # Failed Plan.correct_errors() must immediately release writable ctypes buffer exports on ALL shards (0..n-1)
            # even while the exception and its __traceback__ remain retained!
            bad_shards = [make_shard(i + 1, 2048) for i in range(plan.n)]  # wrong shard size -> LYNX_INVALID_SIZE
            caught: lynx.LynxError | None = None
            retained_tb = None
            try:
                plan.correct_errors(lynx.EcMode.BOUNDED_DISTANCE, bad_shards, error_budget=lynx.MAX_RADIUS, ws=ws)
            except lynx.LynxError as exc:
                caught = exc
                retained_tb = exc.__traceback__
                for idx in range(plan.n):
                    bad_shards[idx].append(0x7F)  # EVERY shard 0..n-1 (incl. final shard 15) must resize without BufferError!
            self.assertIsNotNone(caught)
            self.assertIsNotNone(retained_tb)
            for idx in range(plan.n):
                self.assertEqual(len(bad_shards[idx]), 2049)
            retained_tb = None
            caught = None

            # Quiescent Linux os.fork() safety smoke (Lynx spawns zero background threads; callers must only fork when idle)
            if hasattr(os, "fork"):
                data = [make_shard(i + 9, 4096) for i in range(plan.k)]
                expected_par = [bytes(p) for p in plan.encode(data, ws=ws)]
                pid = os.fork()
                if pid == 0:
                    ok = 0
                    try:
                        with lynx.Workspace() as child_ws:
                            got_par = [bytes(p) for p in plan.encode(data, ws=child_ws)]
                            if got_par != expected_par:
                                ok = 2
                    except BaseException:  # noqa: BLE001
                        ok = 3
                    os._exit(ok)
                _, status = os.waitpid(pid, 0)
                self.assertTrue(os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0)


    def test_exact_and_device_reads(self):
        cfg = lynx.Config.lrc_mr(12, groups=2, globals=2, shard_bytes=64)
        self.assertEqual(cfg.round_shard_bytes(63), 64)
        with self.assertRaises(TypeError):
            lynx.Config.lrc_mr(12, 2, 2, 64)
        with self.assertRaises(TypeError):
            lynx.Config.lrc_mr2(20, 3, 64)
        with lynx.Plan(cfg) as plan, lynx.Workspace() as ws:
            self.assertEqual(plan.plane_info(0, 0).length, 64)
            data = [bytes(make_shard(i, 64)) for i in range(12)]
            shards = data + plan.encode(data, ws)
            req = lynx.RepairRequest([0], [0])
            with plan.prepare_repair(req, lynx.ExactReads()) as sched:
                self.assertEqual((sched.logical_bytes(), sched.physical_bytes()), (384, 384))
                with sched.rebind_io(lynx.DeviceReads(4096)) as rebound:
                    self.assertEqual(sched.recipe(), rebound.recipe())
                    for s in (sched, rebound):
                        src = [shards[r.node][r.off:r.off + r.length] for r in s.sources()]
                        dst = [bytearray(r.length) for r in s.outputs()]
                        s.repair_into(src, dst, ws)
                        self.assertEqual(dst, [data[0]])
            for size in (0, -1, 3, 1 << 32):
                with self.assertRaises(lynx.LynxError):
                    plan.prepare_repair(req, lynx.DeviceReads(size))
            for n in (300, 0xffffffff):
                with self.assertRaises(lynx.LynxError) as exc:
                    plan.prepare_repair(lynx.RepairRequest([0, n], [0]))
                self.assertEqual(exc.exception.code, -1)

    def test_pin_release_with_retained_native_and_validation_errors(self):
        with lynx.Plan(lynx.Config.shared6(10, 4096)) as plan:
            data = [make_shard(i, 4096) for i in range(10)]
            parity = plan.encode(data)
            shards = data + parity
            shards[0][17] ^= 1
            try:
                plan.correct_errors(lynx.EcMode.BOUNDED_DISTANCE, shards, error_budget=0)
            except lynx.LynxError as exc:
                self.assertIsNotNone(exc.__traceback__)
                for b in shards:
                    b.append(1)
                    b.clear()
            else:
                self.fail("accepted corruption with zero budget")
            data = [bytearray(4096) for _ in range(10)]
            parity = [bytearray(4096) for _ in range(5)] + [bytearray(1)]
            try:
                plan.encode_into(data, parity)
            except lynx.LynxError as exc:
                self.assertEqual(exc.code, -2)
                for b in data + parity:
                    b.clear()
            else:
                self.fail("accepted short parity")
            with plan.prepare_repair(lynx.RepairRequest([0], [0])) as sched:
                sources = [bytearray(r.length) for r in sched.sources()]
                with self.assertRaises(BufferError):
                    sched.repair_into(sources, [bytes(4096)])
                for b in sources:
                    b.append(1)

    def test_rebind_changes_only_physical_reads(self):
        req = lynx.RepairRequest([0], [0])
        with lynx.Plan(lynx.Config.shared6(10, 4096)) as p, p.prepare_repair(req) as exact:
            with exact.rebind_io(lynx.DeviceReads(4096)) as device:
                self.assertEqual(exact.logical_bytes(), exact.physical_bytes())
                self.assertGreater(device.physical_bytes(), exact.physical_bytes())
                self.assertEqual(device.logical_bytes(), exact.logical_bytes())
                self.assertEqual(device.recipe(), exact.recipe())
                self.assertNotEqual(device.io_info().binding_hash, exact.io_info().binding_hash)
                for r in device.sources():
                    self.assertEqual((r.off % 4096, r.length % 4096), (0, 0))

    def test_workers_and_error_budget(self):
        cfg = lynx.Config.shared6(10, 262144)
        with lynx.Plan(cfg) as serial, lynx.Workspace() as ws:
            data = [bytearray([i + 3]) * cfg.shard_bytes for i in range(10)]
            expected = serial.encode(data, ws)
            with lynx.Plan.from_wire(serial.info().wire, workers=4) as mt:
                parity = mt.encode(data, ws)
                self.assertEqual(expected, parity)
                shards = data + parity
                original = bytes(shards[0])
                shards[0][:] = bytes(cfg.shard_bytes)
                mt.recover_erasures(shards, [0], ws)
                self.assertEqual(original, shards[0])
                shards[0][8] ^= 1
                with self.assertRaises(lynx.LynxError):
                    mt.correct_errors(lynx.EcMode.BOUNDED_DISTANCE, shards, error_budget=0, ws=ws)
                mt.correct_errors(lynx.EcMode.BOUNDED_DISTANCE, shards, error_budget=lynx.MAX_RADIUS, ws=ws)
                self.assertEqual(original, shards[0])
                mt.verify(shards, ws=ws)

    def test_isa_wasm_simd128_and_large_lrc_plan(self) -> None:
        self.assertEqual(_ffi.LYNX_MAX_WORKERS, 256)
        self.assertEqual(_ffi.LYNX_ISA_WASM_SIMD128, 8)
        self.assertEqual(int(lynx.Isa.WASM_SIMD128), 8)
        with self.assertRaises(lynx.LynxError) as exc:
            lynx.Plan(lynx.Config.clay4(10, 4096), isa=lynx.Isa.WASM_SIMD128)
        self.assertEqual(exc.exception.code, _ffi.LYNX_PLATFORM_UNSUPPORTED)

        big_cfg = lynx.Config.lrc_mr2(20, globals=3, shard_bytes=16 * 1024 * 1024, layout=lynx.Layout.CIRCULAR_INTERLEAVED)
        with lynx.Plan(big_cfg) as lp:
            self.assertEqual(lp.shard_bytes, 16 * 1024 * 1024)

    def test_require_leaves_repair_auth(self) -> None:
        cfg = lynx.Config.clay4(10, 4096)
        with lynx.Plan(cfg) as plan, lynx.Workspace() as ws:
            data = [bytearray(((i * 53 + j * 17) & 0xFF) for j in range(4096)) for i in range(10)]
            parity = plan.encode(data, ws)
            shards = data + parity

            req = lynx.RepairRequest([2], [2], trust=lynx.Trust.REQUIRE_LEAVES)
            with plan.prepare_repair(req) as sched:
                self.assertEqual(sched.trust(), int(lynx.Trust.REQUIRE_LEAVES))
                out = [bytearray([0xCC]) * 4096]
                sources = [shards[s.node][s.off:s.off + s.length] for s in sched.sources()]

                with self.assertRaises(lynx.LynxError) as exc:
                    sched.repair_into(sources, out, ws)
                self.assertEqual(exc.exception.code, _ffi.LYNX_AUTH_REQUIRED)
                self.assertEqual(out[0], bytearray([0xCC]) * 4096)

                stripe_id = 42
                gen = 7
                out_range = sched.outputs()[0]
                target_digest = plan.leaf_digest(shards[out_range.node], stripe_id, gen, out_range, ws)
                target_auth = lynx.LeafAuth(stripe_id, gen, [lynx.Leaf(gen, target_digest)], lynx.IntegrityScheme.LEAF_SHA256)

                repaired = sched.repair_shards(shards, ws, auth=target_auth)
                self.assertEqual(repaired[0], shards[2])

                repaired_flat = sched.repair_flat(shards, ws, auth=target_auth)
                self.assertEqual(repaired_flat[0], shards[2])

                helper_leaves = [
                    lynx.Leaf(gen, plan.leaf_digest(shards[ex.node][ex.off:ex.off + ex.length], stripe_id, gen, ex, ws))
                    for ex in sched.exact()
                ]
                both_auth = lynx.LeafAuth(
                    stripe_id,
                    gen,
                    helper_leaves + [lynx.Leaf(gen, target_digest)],
                    lynx.IntegrityScheme.HELPER_AND_TARGET_SHA256,
                )
                out[0][:] = b"\x55" * 4096
                sched.repair_into(sources, out, ws, auth=both_auth)
                self.assertEqual(out[0], shards[2])

                bad_digest = bytearray(helper_leaves[0].digest)
                bad_digest[0] ^= 0x01
                forged_auth = lynx.LeafAuth(
                    stripe_id,
                    gen,
                    [lynx.Leaf(gen, bytes(bad_digest))] + helper_leaves[1:] + [lynx.Leaf(gen, target_digest)],
                    lynx.IntegrityScheme.HELPER_AND_TARGET_SHA256,
                )
                out[0][:] = b"\xAA" * 4096
                with self.assertRaises(lynx.LynxError) as forged_exc:
                    sched.repair_into(sources, out, ws, auth=forged_auth)
                self.assertEqual(forged_exc.exception.code, _ffi.LYNX_INTEGRITY_FAILURE)
                self.assertEqual(out[0], bytearray([0xAA]) * 4096)

                future_auth = lynx.LeafAuth(
                    stripe_id,
                    gen - 1,
                    [lynx.Leaf(gen, target_digest)],
                    lynx.IntegrityScheme.LEAF_SHA256,
                )
                with self.assertRaises(lynx.LynxError) as future_exc:
                    sched.repair_into(sources, out, ws, auth=future_auth)
                self.assertEqual(future_exc.exception.code, _ffi.LYNX_INTEGRITY_FAILURE)
                self.assertEqual(out[0], bytearray([0xAA]) * 4096)

    def test_r3_bug01_workers_fork_and_parallel_for_edge_cases(self) -> None:
        import ctypes
        import signal
        from lynx import _ffi, _workers

        adapter = _workers.load()
        calls: list[tuple[int, int, int]] = []

        @_ffi.LynxTaskFn
        def rec_task(_arg, wid, begin, end):
            calls.append((int(wid), int(begin), int(end)))

        # Null ctx, null task, workers=0, workers=1, count=0, count=1 must never SIGFPE or deref NULL
        adapter.parallel_for(None, 4, 7, _ffi.LynxTaskFn(), None)
        self.assertEqual(calls, [])
        calls.clear()
        adapter.parallel_for(None, 0, 7, rec_task, None)
        self.assertEqual(calls, [(0, 0, 7)])

        pool = adapter.binding_pool_create(3)  # created = 2 worker threads + caller = 3 max
        self.assertTrue(bool(pool))
        try:
            for w_req, cnt, want_total in [
                (0, 10, 10),        # workers = 0 (formerly SIGFPE!)
                (1, 10, 10),        # workers = 1 (inline)
                (4, 0, 0),          # count = 0 (no-op)
                (4, 1, 1),          # count = 1 (inline)
                (3 + 8, 19, 19),    # workers = created + 9 (formerly permanent cond_wait deadlock!)
            ]:
                calls.clear()
                adapter.parallel_for(pool, w_req, cnt, rec_task, None)
                covered = sum(e - b for _, b, e in calls)
                self.assertEqual(covered, want_total)
                for wid, b, e in calls:
                    self.assertLess(b, e)
                    self.assertLess(wid, 3)
        finally:
            adapter.binding_pool_destroy(pool)

        # Post-os.fork() with workers=4 under 5-second SIGALRM timeout must complete cleanly
        if hasattr(os, "fork"):
            cfg = lynx.Config.shared6(10, 65536)
            with lynx.Plan(cfg, workers=4) as plan:
                data = [make_shard(i + 21, 65536) for i in range(10)]
                expected = [bytes(p) for p in plan.encode(data)]
                pid = os.fork()
                if pid == 0:
                    rc = 0
                    try:
                        if hasattr(signal, "SIGALRM"):
                            signal.alarm(5)
                        got = [bytes(p) for p in plan.encode(data)]
                        if got != expected:
                            rc = 2
                        plan.close()
                    except BaseException:  # noqa: BLE001
                        rc = 3
                    os._exit(rc)
                _, status = os.waitpid(pid, 0)
                self.assertTrue(
                    os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0,
                    f"forked child failed or timed out: status={status}",
                )

    def test_r3_bug03_fallback_workers_and_cross_platform_build_flags(self) -> None:
        from pathlib import Path
        import sys
        from unittest import mock
        from lynx import _workers

        py_root = Path(__file__).resolve().parents[1]
        if str(py_root) not in sys.path:
            sys.path.insert(0, str(py_root))
        import build_native

        # (a) Missing prebuilt _liblynx_workers + disabled runtime cc must fall back cleanly
        saved_lib = _workers._LIB
        _workers.load.cache_clear()
        _workers._LIB = None
        try:
            with (
                mock.patch.object(_workers, "_find_prebuilt_workers", return_value=None),
                mock.patch.object(_workers, "build", side_effect=FileNotFoundError("no cc")),
            ):
                cfg = lynx.Config.shared6(10, 32768)
                with lynx.Plan(cfg, workers=4) as plan:
                    self.assertIsInstance(plan._adapter, _workers._PythonFallbackAdapter)
                    data = [make_shard(i + 5, 32768) for i in range(10)]
                    par = plan.encode(data)
                    shards = data + par
                    plan.verify(shards)
                    orig0 = bytes(shards[0])
                    shards[0][:] = b"\x00" * 32768
                    plan.recover_erasures(shards, [0])
                    self.assertEqual(bytes(shards[0]), orig0)
        finally:
            _workers.load.cache_clear()
            _workers._LIB = saved_lib

        # (b) Cross-platform build_native.plan_native_build unit tests
        src_root = build_native.find_lynx_root()
        exports = build_native.parse_exports(src_root)
        self.assertEqual(len(exports), 40)

        # Linux x86_64 GNU: has ELF version-script & hardening flags
        p_lin = build_native.plan_native_build(
            src_root=src_root, exports=exports, sys_name="linux", arch="x86_64", compiler_kind="gnu",
        )
        lin_link = p_lin.link_command("g++", ["a.o"], Path("/tmp/lib.so"), Path("/tmp/lynx.ver"))
        self.assertTrue(any("--version-script=" in f for f in lin_link))
        self.assertIn("-Wl,-z,relro,-z,now", lin_link)

        # FreeBSD x86_64 Clang: zero GNU-Linux-only version-script / relro / exclude-libs flags
        p_bsd = build_native.plan_native_build(
            src_root=src_root, exports=exports, sys_name="freebsd", arch="x86_64", compiler_kind="clang",
        )
        bsd_link = p_bsd.link_command("clang++", ["a.o"], Path("/tmp/lib.so"), None)
        for bad in ("--version-script", "-z,relro", "--exclude-libs"):
            self.assertFalse(any(bad in f for f in bsd_link), f"leaked {bad} into FreeBSD link: {bsd_link}")

        # Darwin Universal2 ARCHFLAGS="-arch x86_64 -arch arm64"
        archs = build_native.parse_darwin_archflags("-arch x86_64 -arch arm64")
        self.assertEqual(archs, ["x86_64", "arm64"])
        p_dar_arm = build_native.plan_native_build(
            src_root=src_root, exports=exports, sys_name="darwin", arch="x86_64",
            compiler_kind="clang", archflags="-arch arm64",
        )
        self.assertEqual(p_dar_arm.arch, "arm64")
        self.assertIn("-arch", p_dar_arm.common_flags)
        self.assertIn("NEON", p_dar_arm.tier_flags)
        dar_link = p_dar_arm.link_command("clang++", ["a.o"], Path("/tmp/lib.dylib"), Path("/tmp/lynx.exp"))
        self.assertIn("-Wl,-exported_symbols_list,/tmp/lynx.exp", dar_link)

        # Windows win32 MinGW & MSVC cl.exe: zero ELF flags, .def exports, /arch:AVX2 & /arch:AVX512
        p_mingw = build_native.plan_native_build(
            src_root=src_root, exports=exports, sys_name="win32", arch="AMD64", compiler_kind="gnu",
        )
        self.assertEqual(p_mingw.default_lib_ext, ".dll")
        self.assertNotIn("-fPIC", p_mingw.common_flags)
        mingw_link = p_mingw.link_command("g++", ["a.o"], Path("/tmp/lib.dll"), Path("/tmp/lynx.def"))
        self.assertIn("/tmp/lynx.def", mingw_link)
        self.assertFalse(any("--version-script" in f or "relro" in f for f in mingw_link))

        p_msvc = build_native.plan_native_build(
            src_root=src_root, exports=exports, sys_name="win32", arch="AMD64", compiler_kind="msvc",
        )
        self.assertEqual(p_msvc.obj_ext, ".obj")
        self.assertEqual(p_msvc.tier_flags["AVX2"], ["/arch:AVX2"])
        self.assertEqual(p_msvc.tier_flags["AVX512_GFNI"], ["/arch:AVX512"])
        msvc_cc = p_msvc.compile_command("cl.exe", "AVX512", Path("a.cpp"), Path("a.obj"))
        self.assertIn("/arch:AVX512", msvc_cc)
        self.assertIn("/Fo" + str(Path("a.obj")), msvc_cc)
        msvc_link = p_msvc.link_command("cl.exe", ["a.obj"], Path("out.dll"), Path("lynx.def"))
        self.assertIn("/LD", msvc_link)
        self.assertIn("/DEF:lynx.def", msvc_link)


class DiagonalMdsR4Test(unittest.TestCase):
    def test_diagonal_mds_bijection_and_80disk_burst_repair(self) -> None:
        for L in (1, 4, 16):
            tot = 16 * L
            for node in (0, 7, 23, 63, 64, 79):
                for plane in range(16):
                    for sec in range(L):
                        ps = lynx.flat_t16_diagonal_logical_to_physical_sector(node, tot, plane, sec)
                        self.assertEqual(
                            lynx.flat_t16_diagonal_physical_to_logical_sector(node, tot, ps),
                            (plane, sec),
                        )

        sb = 262144  # 256 KiB -> N = 64 sectors, floor(64/5) = 12 common sectors across all 80 drives
        cfg = lynx.Config.wide16_diagonal(sb)
        with lynx.Plan(cfg, workers=4) as plan:
            shards = [bytearray(((i * 37 + j * 13) & 0xFF) for j in range(sb)) for i in range(64)]
            shards.extend(bytearray(sb) for _ in range(16))
            plan.encode_into(shards[:64], shards[64:])
            plan.verify(shards)

            # Single-disk repair preserves exact 8.6875 S (139/16) and 1 physical extent per helper
            with plan.prepare_repair(lynx.RepairRequest(unavailable=[19], wanted=[19]), lynx.DeviceReads(4096)) as s1:
                self.assertEqual(s1.logical_bytes(), (139 * sb) // 16)
                self.assertEqual(len(s1.sources()), 79)
                rec1 = s1.repair_shards(shards)
                self.assertEqual(bytes(rec1[0]), bytes(shards[19]))

            # 80-disk common-sector burst: erase sectors [10..22) (12 * 4 KiB = 48 KiB) on ALL 80 drives!
            all80 = list(range(80))
            resident = []
            for nd in all80:
                resident.append(lynx.Range(node=nd, role=0, off=0, length=10 * 4096))
                resident.append(lynx.Range(node=nd, role=0, off=22 * 4096, length=(64 - 22) * 4096))

            # Poison erased sectors [10..22) on every drive in our disk copy so unread/dead reads would fail
            damaged = [bytearray(s) for s in shards]
            for nd in all80:
                damaged[nd][10 * 4096 : 22 * 4096] = b"\xDE" * (12 * 4096)

            with plan.prepare_repair(
                lynx.RepairRequest(unavailable=all80, wanted=all80),
                lynx.DeviceReads(4096, resident=resident),
            ) as burst_sched:
                self.assertEqual(len(burst_sched.outputs()), 80)
                rebuilt = burst_sched.repair_shards(damaged)
                for nd in all80:
                    self.assertEqual(bytes(rebuilt[nd]), bytes(shards[nd][10 * 4096 : 22 * 4096]))
                rebuilt_flat = burst_sched.repair_flat(damaged)
                for nd in all80:
                    self.assertEqual(bytes(rebuilt_flat[nd]), bytes(shards[nd][10 * 4096 : 22 * 4096]))


    def test_recommend_profile_wire_pack_repair_batch_objectives_and_auth_pmds(self) -> None:
        # 1. recommend_profile + Workload + wire_pack/wire_unpack/describe_wire + node_info
        req_obj = lynx.Config.auto(10, r=6, shard_bytes=4096)
        rec_obj = lynx.recommend_profile(req_obj, lynx.Workload(lynx.WorkloadKind.OBJECT, min_distance=7))
        self.assertEqual(rec_obj.profile, lynx.Profile.SHARED16_R6)

        req_mut = lynx.Config.auto(10, r=6, shard_bytes=4096)
        rec_mut = lynx.recommend_profile(req_mut, lynx.Workload(lynx.WorkloadKind.MUTABLE, min_distance=7))
        self.assertEqual(rec_mut.profile, lynx.Profile.FLAT64_R6)

        req_512_grid = lynx.Config.auto(10, r=6, shard_bytes=4608)
        rec_512_grid = lynx.recommend_profile(req_512_grid)
        self.assertEqual(rec_512_grid.profile, lynx.Profile.FLAT64_R6)

        req_lrc = lynx.Config.auto(12, r=3, l=2, shard_bytes=4096)
        wl_pmds = lynx.Workload(lynx.WorkloadKind.MUTABLE, require_caps=lynx.LYNX_CAP_AUTH_PMDS)
        rec_lrc = lynx.recommend_profile(req_lrc, wl_pmds)
        self.assertEqual(rec_lrc.profile, lynx.Profile.LRC_MR2_GF8)

        info = lynx.describe(rec_lrc)
        hdr = lynx.wire_unpack(info.wire)
        self.assertEqual(hdr.magic, b"LYNX")
        self.assertEqual(hdr.profile, lynx.Profile.LRC_MR2_GF8)
        repacked = lynx.wire_pack(hdr)
        self.assertEqual(repacked, info.wire)
        self.assertEqual(lynx.describe_wire(repacked).wire_hash, info.wire_hash)

        with lynx.Plan.from_wire(repacked, workers=2) as plan:
            n0 = plan.node_info(0)
            n12 = plan.node_info(12)
            n14 = plan.node_info(14)
            self.assertEqual(n0.kind, lynx.NodeKind.DATA)
            self.assertEqual(n12.kind, lynx.NodeKind.LOCAL)
            self.assertEqual(n14.kind, lynx.NodeKind.GLOBAL)

            # 2. Repair objectives (MIN_BYTES, MIN_FANOUT, MIN_COST, MIN_TIME), slow, max_helpers, and repair_batch
            s1 = [bytearray(((i * 31 + j * 7) & 0xFF) for j in range(4096)) for i in range(12)]
            s1.extend(plan.encode(s1))
            s2 = [bytearray(((i * 53 + j * 11) & 0xFF) for j in range(4096)) for i in range(12)]
            s2.extend(plan.encode(s2))

            for obj in (lynx.MIN_BYTES, lynx.MIN_FANOUT, lynx.MIN_COST, lynx.MIN_TIME):
                rreq = lynx.RepairRequest(
                    unavailable=[0],
                    wanted=[0],
                    slow=[1],
                    objective=obj,
                    max_helpers=6,
                )
                with plan.prepare_repair(rreq) as sched:
                    out1 = [bytearray(4096)]
                    out2 = [bytearray(4096)]
                    statuses = sched.repair_batch([
                        lynx.BatchJob(sources=s1, outputs=out1, whole_shards=True),
                        lynx.BatchJob(sources=s2, outputs=out2, whole_shards=True),
                    ])
                    self.assertEqual(statuses, (0, 0))
                    self.assertEqual(bytes(out1[0]), bytes(s1[0]))
                    self.assertEqual(bytes(out2[0]), bytes(s2[0]))

            # 2b. repair_batch check=False / overlap / partial leaf-auth failure regression tests
            with plan.prepare_repair(lynx.RepairRequest(unavailable=[0], wanted=[0])) as bsched:
                shared_out = [bytearray(4096)]
                # (i) shared output with check=True -> LynxError(LYNX_OVERLAP = -13)
                with self.assertRaises(lynx.LynxError) as ov_true:
                    bsched.repair_batch([
                        lynx.BatchJob(sources=s1, outputs=shared_out, whole_shards=True),
                        lynx.BatchJob(sources=s2, outputs=shared_out, whole_shards=True),
                    ], check=True)
                self.assertEqual(ov_true.exception.code, _ffi.LYNX_OVERLAP)

                # (ii) shared output with check=False -> must ALSO raise LynxError(LYNX_OVERLAP = -13), never (0, 0)!
                with self.assertRaises(lynx.LynxError) as ov_false:
                    bsched.repair_batch([
                        lynx.BatchJob(sources=s1, outputs=shared_out, whole_shards=True),
                        lynx.BatchJob(sources=s2, outputs=shared_out, whole_shards=True),
                    ], check=False)
                self.assertEqual(ov_false.exception.code, _ffi.LYNX_OVERLAP)

                # (iii) separate outputs with check=False -> (0, 0) and exact repaired payloads
                sep1 = [bytearray(4096)]
                sep2 = [bytearray(4096)]
                st_ok = bsched.repair_batch([
                    lynx.BatchJob(sources=s1, outputs=sep1, whole_shards=True),
                    lynx.BatchJob(sources=s2, outputs=sep2, whole_shards=True),
                ], check=False)
                self.assertEqual(st_ok, (0, 0))
                self.assertEqual(bytes(sep1[0]), bytes(s1[0]))
                self.assertEqual(bytes(sep2[0]), bytes(s2[0]))

                # (iv) bad digest on job 2 with check=False -> returns (0, -18) with job 1 intact!
                out_rng = bsched.outputs()[0]
                d1 = plan.leaf_digest(s1[0], 99, 3, out_rng)
                d2_bad = bytearray(plan.leaf_digest(s2[0], 99, 3, out_rng))
                d2_bad[0] ^= 0xFF
                auth1_ok = lynx.LeafAuth(99, 3, [lynx.Leaf(3, d1)], lynx.IntegrityScheme.LEAF_SHA256)
                auth2_bad = lynx.LeafAuth(99, 3, [lynx.Leaf(3, bytes(d2_bad))], lynx.IntegrityScheme.LEAF_SHA256)
                out_j1 = [bytearray(b"\xAA" * 4096)]
                out_j2 = [bytearray(b"\xBB" * 4096)]
                st_partial = bsched.repair_batch([
                    lynx.BatchJob(sources=s1, outputs=out_j1, whole_shards=True, auth=auth1_ok),
                    lynx.BatchJob(sources=s2, outputs=out_j2, whole_shards=True, auth=auth2_bad),
                ], check=False)
                self.assertEqual(st_partial, (0, -18))
                self.assertEqual(st_partial[1], _ffi.LYNX_INTEGRITY_FAILURE)
                self.assertEqual(bytes(out_j1[0]), bytes(s1[0]))

            # 3. EcMode.AUTH_PMDS beyond-half-distance recovery (2 erasures + 1 silent corruption on d=5 MR-LRC)
            digest = plan.stripe_digest(s1[:12], stripe_id=77, generation=5)
            auth = lynx.StripeAuth(stripe_id=77, generation=5, expected_digest=digest)
            corrupted = [bytearray(x) for x in s1]
            corrupted[0][:] = b"\xEE" * 4096
            corrupted[1][:] = b"\xDD" * 4096
            corrupted[4][23] ^= 0xA5
            rep = plan.correct_errors(
                lynx.EcMode.AUTH_PMDS,
                corrupted,
                error_budget=1,
                erased=[0, 1],
                auth=auth,
            )
            self.assertTrue(rep.authenticated)
            self.assertEqual(rep.errors, 1)
            self.assertIn(4, rep.error_nodes)
            for idx in range(17):
                self.assertEqual(bytes(corrupted[idx]), bytes(s1[idx]))

    def test_adversarial_type_and_wire_bounds(self) -> None:
        import dataclasses

        cfg = lynx.Config.clay4(6, 4096)
        info = lynx.describe(cfg)
        self.assertEqual(lynx.inspect_wire(info.wire), lynx.Config(lynx.Profile.CLAY_SHARED16, 6, 4, 0, 4096, lynx.Layout.SHARED_ROTATE, 0))
        hdr = lynx.wire_unpack(info.wire)
        self.assertEqual(lynx.wire_pack(hdr), info.wire)

        # uint16 overflow (> 0xFFFF) MUST NOT wrap mod 65536 into valid fields
        for field, bad_val in (("wire_version", 0x10001), ("family", 0x10001), ("profile", 0x10000 + 101), ("layout", 0x10000 + 7)):
            with self.assertRaises(lynx.LynxError):
                lynx.wire_pack(dataclasses.replace(hdr, **{field: bad_val}))

        # bool / float / str / non-bytes rejection across wire_pack, Workload, StripeAuth, LeafAuth, and topology helpers
        with self.assertRaises(TypeError):
            lynx.wire_pack(dataclasses.replace(hdr, profile=True))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lynx.wire_pack(dataclasses.replace(hdr, magic="LYNX"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lynx.recommend_profile(lynx.Config.auto(10, r=6, shard_bytes=4096), lynx.Workload(workload=True))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lynx.lrc_logical_to_ring_slot(True, 1, 1, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lynx.flat_t16_logical_to_physical_slot(True, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lynx.flat_t16_diagonal_logical_to_physical_sector(True, 16, 0, 0)  # type: ignore[arg-type]

        with lynx.Plan(cfg) as plan:
            shards = [bytearray(4096) for _ in range(10)]
            shards[6:] = plan.encode(shards[:6])
            with self.assertRaises(TypeError):
                plan.verify(shards, auth=lynx.StripeAuth(1, 1, "a" * 32))  # type: ignore[arg-type]
            # Strided non-contiguous memoryview MUST fail closed with BufferError
            strided = memoryview(bytearray(8192))[::2]
            with self.assertRaises(BufferError):
                plan.encode([strided] + shards[1:6])


if __name__ == "__main__":
    unittest.main()
