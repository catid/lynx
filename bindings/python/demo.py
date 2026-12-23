#!/usr/bin/env python3
"""Runnable showcase of Lynx's 4 orthogonal production winners from Python."""
from __future__ import annotations

import lynx


def make_shard(seed: int, n: int) -> bytearray:
    return bytearray((((i * 73) ^ (seed * 131) ^ ((i >> 8) * 37)) + 19) & 0xFF for i in range(n))


def demo_profile(label: str, cfg: lynx.Config, lost: int = 0) -> None:
    with lynx.Plan(cfg) as plan, lynx.Workspace() as ws:
        info = plan.info()
        data = [make_shard(i + 1, cfg.shard_bytes) for i in range(cfg.k)]
        parity = plan.encode(data, ws=ws)
        shards = data + parity

        digest = plan.stripe_digest(data, stripe_id=1, generation=1, ws=ws)
        plan.verify(shards, auth=lynx.StripeAuth(1, 1, digest), ws=ws)

        with plan.prepare_repair(lynx.RepairRequest([lost], [lost])) as sched:
            io = sched.io_info()
            recovered = sched.repair_shards(shards, ws=ws)
            assert recovered[0] == shards[lost], f"{label}: mismatch"
            full_rs = cfg.k * cfg.shard_bytes
            saved = 100.0 * (1.0 - io.physical_bytes / full_rs)
            print(
                f"{label:28} | n={info.n:2d} k={cfg.k:2d} alpha={info.alpha:2d} S={cfg.shard_bytes:5d}B "
                f"| helpers={io.helper_count:2d}, read={io.physical_bytes:6d}B vs RS={full_rs:6d}B "
                f"({saved:4.1f}% I/O saved) | PASS"
            )


def main() -> None:
    print(f"Lynx Python demo (ABI 0x{lynx.abi_version():08x}, host ISA {lynx.detected_isa().name})")
    demo_profile("Clay101 Shared16 (10+4)", lynx.Config.clay4(10, 65536))
    demo_profile("Cyc230 Flat-T16 (64+16)", lynx.Config.wide16(65536))
    demo_profile("LRC300 MR-SumRank (12,2,2)", lynx.Config.lrc_mr(12, groups=2, globals=2, shard_bytes=4096))
    demo_profile("LRC311 MR2-GF8 (20,2,3)", lynx.Config.lrc_mr2(20, globals=3, shard_bytes=4096))
    demo_profile("LRC312 MR3-GF8 (21,3,3)", lynx.Config.lrc_mr3(21, globals=3, shard_bytes=4096))


if __name__ == "__main__":
    main()
