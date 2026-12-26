# Lynx Integration & Rebuild Planning Guide

This guide covers the canonical `64`-byte wire-descriptor persistence workflow, multi-language integration examples (**C11**, **C++20**, **Python**, **Rust**, **Go**, and **WebAssembly / TypeScript**), exact sub-shard rebuild read volumes across single and multiple failures, repair planner policies (`LYNX_MIN_BYTES`, `LYNX_MIN_FANOUT`, `LYNX_MIN_COST`, and `LYNX_MIN_TIME`), physical placement bijections, schedule-bound `SHA-256` verification, and zero-allocation workspace sizing.

For language package details, see **[bindings/](../bindings/)**. For mobile and edge builds, see [Package.swift](../Package.swift), [scripts/build_ios_xcframework.sh](../scripts/build_ios_xcframework.sh), [scripts/build_android.sh](../scripts/build_android.sh), and [scripts/build_wasm.sh](../scripts/build_wasm.sh). For full benchmark tables, see **[docs/BENCHMARKS.md](BENCHMARKS.md)**.

---

## 1. Canonical Persistence Workflow & `LYNX_PROFILE_AUTO` Warning

Production storage engines should separate **cold profile selection** (when creating a bucket, volume, or stripe) from **reopening persisted stripes**:

1. **Select a concrete profile (`lynx_recommend_profile`):** Pass your target `(k, r, l, shard_bytes)` and optional `lynx_workload_t` (`LYNX_OBJECT`, `LYNX_MUTABLE`, or `LYNX_ARCHIVE`, plus `min_distance` / `require_caps`) to `lynx_recommend_profile(&requested, &workload, &resolved)`.
2. **Size & inspect (`lynx_round_shard_bytes` & `lynx_describe`):**
   - Calling `lynx_describe(&cfg, LYNX_ISA_AUTO, &info)` with `shard_bytes == 0` performs **size-agnostic geometry discovery**: it populates `info.min_shard_bytes`, `info.shard_multiple`, `info.alpha`, `info.distance`, and `info.caps`, while leaving `info.wire` and `info.wire_hash` zeroed because no concrete shard size is bound yet.
   - Calling `lynx_round_shard_bytes(&resolved, raw_bytes, &shard_bytes)` rounds any payload length up to the profile's valid byte grid `b * ceil(max(raw_bytes, m) / b)` (`m = min_shard_bytes`, `b = shard_multiple`) without mutating `cfg` or padding caller buffers.
3. **Persist the `64`-byte `info.wire` (`lynx_wire_t`):** Once `resolved.shard_bytes > 0`, `lynx_describe` (or `lynx_plan_info`) emits a canonical `64`-byte little-endian `lynx_wire_t` (`info.wire`) and its `32`-byte `SHA-256` commitment (`info.wire_hash`). Store those `64` bytes in your object manifest, extent table, or chunk header.
4. **Reopen strictly from `lynx_wire_t` (`lynx_plan_from_wire`):** On every read, scrub, or rebuild path, construct the plan via `lynx_plan_from_wire(&wire, LYNX_ISA_AUTO, &plan)` (or zero-heap `lynx_plan_init_from_wire`).

> [!CAUTION]
> **Never reopen persisted stripes with `LYNX_PROFILE_AUTO`.**
> `LYNX_PROFILE_AUTO` is a cold-creation convenience selector whose resolution depends on `shard_bytes`, geometry, and workload:
> - On `r = 6` stripes (`6+6..24+6`), default `LYNX_PROFILE_AUTO` chooses `LYNX_PROFILE_SHARED16_R6` (`105`, `2048 B` step, `k <= 18`) when `shard_bytes` is a multiple of `2048 B`, but **silently switches to `LYNX_PROFILE_FLAT64_R6` (`106`, `512 B` step at `S >= 4096 B`, `k <= 24`)** on non-`2048 B` multiples (such as `4608 B` or `5120 B`), when `k > 18`, or under `LYNX_MUTABLE`.
> - On `l = 2, 3` `MR-LRC` stripes, `LYNX_PROFILE_AUTO` switches between `LRC_MR2_GF8` / `LRC_MR3_GF8` (`311`/`312`) and `LRC_MR_SUMRANK` (`300`) depending on `r` (`r == 3` vs `r != 3`) and `LYNX_MUTABLE`.
>
> Reopening a persisted stripe via `lynx_plan_from_wire(&wire, ...)` locks the exact profile ID, layout, field polynomial, generator tag, and bound `shard_bytes`, failing closed with `LYNX_WIRE_MISMATCH` / `LYNX_INVALID_SIZE` on corruption instead of decoding under the wrong code.

---

## 2. Quick-Start Examples Across All 6 Languages

Every example below follows the canonical workflow: `recommend_profile -> persist 64 B wire -> plan_from_wire -> encode -> sub-shard schedule & repair`.

### C11 (`<lynx/lynx.h>`)

```c
#include <lynx/lynx.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void must(LynxResult rc, const char *op) {
    if (rc != LYNX_SUCCESS) {
        fprintf(stderr, "%s failed: %s (%d)\n", op, lynx_result_string(rc), (int)rc);
        exit(1);
    }
}

int main(void) {
    /* 1. Recommend a concrete profile and round shard_bytes to its grid. */
    lynx_config_t req = {LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 0u, 10u, 6u, 0u, 0u};
    lynx_workload_t wl = {LYNX_OBJECT, 7u, LYNX_CAP_MDS};
    lynx_config_t cfg;
    must(lynx_recommend_profile(&req, &wl, &cfg), "recommend_profile");
    must(lynx_round_shard_bytes(&cfg, 65536u, &cfg.shard_bytes), "round_shard_bytes");

    /* 2. Persist the 64-byte wire descriptor alongside stripe metadata. */
    lynx_info_t meta;
    must(lynx_describe(&cfg, LYNX_ISA_AUTO, &meta), "describe");
    lynx_wire_t stored_wire = meta.wire;

    /* 3. Reopen exclusively from the 64-byte wire descriptor. */
    lynx_plan_t *plan = NULL;
    must(lynx_plan_from_wire(&stored_wire, LYNX_ISA_AUTO, &plan), "plan_from_wire");

    const size_t S = (size_t)cfg.shard_bytes;
    uint8_t *slab = (uint8_t *)lynx_alloc_aligned(16u * S);
    const void *data[10];
    void *parity[6];
    for (size_t i = 0; i < 10u; ++i) {
        memset(slab + i * S, (int)(0x20u + i), S);
        data[i] = slab + i * S;
    }
    for (size_t i = 0; i < 6u; ++i) parity[i] = slab + (10u + i) * S;

    lynx_need_t need;
    must(lynx_requirements(plan, LYNX_OP_ENCODE, NULL, NULL, 1u, 0u, &need), "req_encode");
    void *ws = lynx_alloc_aligned(need.workspace_bytes);
    must(lynx_encode_shards(plan, data, parity, ws, need.workspace_bytes, NULL), "encode");

    /* 4. Schedule 4 KiB-aligned sub-shard reads to rebuild lost drive 0. */
    lynx_repair_request_t rreq;
    memset(&rreq, 0, sizeof(rreq));
    rreq.unavailable.words[0] = 1ULL;
    rreq.wanted.words[0] = 1ULL;
    rreq.objective = LYNX_MIN_BYTES;
    lynx_io_policy_t io;
    memset(&io, 0, sizeof(io));
    io.policy = LYNX_IO_DEVICE;
    io.sector_bytes = 4096u;

    lynx_schedule_t *sched = NULL;
    must(lynx_schedule_create(plan, &rreq, &io, &sched), "schedule_create");
    lynx_schedule_info_t sinfo;
    must(lynx_schedule_info(sched, &sinfo), "schedule_info");

    lynx_ro_t reads[64];
    for (size_t i = 0; i < sinfo.source_count; ++i) {
        const lynx_source_t s = sinfo.sources[i];
        reads[i].data = slab + (size_t)s.node * S + (size_t)s.off;
        reads[i].bytes = (size_t)s.len;
    }
    uint8_t *rebuilt = (uint8_t *)lynx_alloc_aligned(S);
    lynx_rw_t out_buf = {rebuilt, S};
    lynx_in_t in_view = {0u, LYNX_SOURCE_SLOTS, reads, sinfo.source_count, NULL, 0u, &sinfo.binding_hash};
    lynx_out_t out_view = {0u, 0u, &out_buf, 1u, NULL, 0u};

    must(lynx_requirements(plan, LYNX_OP_REPAIR, sched, NULL, 1u, 0u, &need), "req_repair");
    lynx_free_aligned(ws);
    ws = lynx_alloc_aligned(need.workspace_bytes);
    lynx_exec_t exec = {0u, 1u, {ws, need.workspace_bytes}, NULL, NULL, NULL, NULL};
    must(lynx_repair_from_slices(plan, sched, &in_view, &out_view, &exec), "repair");

    if (memcmp(rebuilt, data[0], S) != 0) return 1;
    lynx_free_aligned(rebuilt);
    lynx_free_aligned(ws);
    lynx_free_aligned(slab);
    lynx_schedule_destroy(sched);
    lynx_plan_destroy(plan);
    return 0;
}
```

### C++20 (`<lynx/lynx.hpp>`)

```cpp
#include <lynx/lynx.hpp>
#include <array>
#include <cstring>
#include <vector>

int main() {
    lynx_config_t req{LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 0u, 10u, 6u, 0u, 65536u};
    lynx_config_t cfg{};
    if (lynx::recommend_profile(req, cfg) != LYNX_SUCCESS) return 1;

    lynx_info_t meta{};
    if (lynx::describe(cfg, meta) != LYNX_SUCCESS) return 1;
    const lynx_wire_t stored_wire = meta.wire; // Persist 64 B wire descriptor

    lynx::Plan plan;
    if (plan.from_wire(stored_wire) != LYNX_SUCCESS) return 1;

    constexpr std::size_t S = 65536u;
    std::vector<std::vector<uint8_t>> shards(16u, std::vector<uint8_t>(S, 0x42u));
    std::array<const void*, 10> data{};
    std::array<void*, 6> parity{};
    for (std::size_t i = 0; i < 10u; ++i) data[i] = shards[i].data();
    for (std::size_t i = 0; i < 6u; ++i) parity[i] = shards[10u + i].data();

    lynx_need_t need{};
    lynx::Workspace ws;
    if (lynx::requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 0u, need) != LYNX_SUCCESS) return 1;
    if (ws.allocate(need.workspace_bytes) != LYNX_SUCCESS) return 1;
    if (lynx::encode_shards(plan, data, parity, lynx::exec(ws.borrow())) != LYNX_SUCCESS) return 1;

    lynx_repair_request_t rreq{};
    rreq.unavailable.words[0] = 1ULL;
    rreq.wanted.words[0] = 1ULL;
    lynx::Schedule sched;
    if (sched.create(plan, rreq) != LYNX_SUCCESS) return 1;

    lynx_schedule_info_t sinfo{};
    if (sched.info(sinfo) != LYNX_SUCCESS) return 1;
    std::vector<lynx_ro_t> reads(sinfo.source_count);
    for (std::size_t i = 0; i < sinfo.source_count; ++i) {
        const auto& s = sinfo.sources[i];
        reads[i] = {shards[s.node].data() + s.off, static_cast<std::size_t>(s.len)};
    }
    std::vector<uint8_t> rebuilt(S);
    std::array<lynx_rw_t, 1> outs{{{rebuilt.data(), S}}};

    ws.reset();
    if (lynx::requirements(plan, LYNX_OP_REPAIR, &sched, nullptr, 1u, 0u, need) != LYNX_SUCCESS) return 1;
    if (ws.allocate(need.workspace_bytes) != LYNX_SUCCESS) return 1;
    if (sched.repair_into(plan, lynx::inputs(reads, {}, &sinfo.binding_hash),
                          lynx::outputs(outs), lynx::exec(ws.borrow())) != LYNX_SUCCESS) return 1;
    return std::memcmp(rebuilt.data(), shards[0].data(), S) == 0 ? 0 : 1;
}
```

### Python (`bindings/python`)

```python
import lynx

req = lynx.Config.auto(10, r=6, shard_bytes=65536)
cfg = lynx.recommend_profile(req, lynx.Workload(lynx.WorkloadKind.OBJECT, min_distance=7))
persisted_wire = lynx.describe(cfg).wire  # Persist these 64 bytes

with lynx.Plan.from_wire(persisted_wire, workers=2) as plan:
    shards = [bytearray([0x30 + i]) * plan.shard_bytes for i in range(plan.k)]
    shards.extend(plan.encode(shards))
    plan.verify(shards)

    rreq = lynx.RepairRequest(unavailable=[0], wanted=[0], objective=lynx.MIN_BYTES)
    with plan.prepare_repair(rreq, lynx.DeviceReads(4096)) as sched:
        rebuilt = sched.repair_shards(shards)
        assert rebuilt[0] == shards[0]
```

### Rust (`bindings/rust`)

```rust
use purrfec_lynx::{
    describe, recommend_profile, Config, Isa, Plan, ReadPolicy, RepairRequest, Workload, Workspace,
    MIN_BYTES,
};

fn main() -> purrfec_lynx::Result<()> {
    let req = Config::auto(10, 0, 6, 65536);
    let cfg = recommend_profile(&req, Some(&Workload::object().with_min_distance(7)))?;
    let persisted_wire = describe(&cfg, Isa::Auto)?.wire; // Persist 64-byte WireDescriptor

    let plan = Plan::from_wire(&persisted_wire, Isa::Auto)?;
    let mut ws = Workspace::new();
    let data: Vec<Vec<u8>> = (0..10).map(|i| vec![i as u8; 65536]).collect();
    let mut parity: Vec<Vec<u8>> = (0..6).map(|_| vec![0u8; 65536]).collect();
    plan.encode(&data, &mut parity, &mut ws)?;

    let mut shards = data;
    shards.extend(parity);
    let mut rreq = RepairRequest::new(&[0], &[0])?;
    rreq.objective = MIN_BYTES;
    let sched = plan.prepare_repair(&rreq, ReadPolicy::device_reads(4096))?;
    let mut out = vec![vec![0u8; 65536]];
    sched.repair_shards(&shards, &mut out, &mut ws)?;
    assert_eq!(out[0], shards[0]);
    Ok(())
}
```

### Go (`bindings/go`)

```go
package main

import (
	"bytes"

	"github.com/catid/lynx/bindings/go/lynx"
)

func main() {
	req := lynx.Config{Profile: lynx.ProfileAuto, K: 10, R: 6, ShardBytes: 65536}
	cfg, err := lynx.RecommendProfile(req, &lynx.Workload{Workload: lynx.WorkloadObject, MinDistance: 7})
	if err != nil {
		panic(err)
	}
	info, err := lynx.Describe(cfg, lynx.ISAAuto)
	if err != nil {
		panic(err)
	}
	persistedWire := info.Wire // Persist 64-byte WireDescriptor

	plan, err := lynx.NewPlanFromWire(persistedWire, lynx.ISAAuto, lynx.ExecOptions{Workers: 2})
	if err != nil {
		panic(err)
	}
	defer plan.Close()

	ws := lynx.NewWorkspace()
	defer ws.Close()
	shards := make([][]byte, 16)
	for i := range shards {
		shards[i] = bytes.Repeat([]byte{byte(i + 1)}, 65536)
	}
	if err := plan.Encode(shards[:10], shards[10:], ws); err != nil {
		panic(err)
	}
	sched, err := plan.PrepareRepair(lynx.RepairRequest{
		Unavailable: []uint32{0},
		Wanted:      []uint32{0},
		Objective:   lynx.MinBytes,
	}, lynx.DeviceReads(4096))
	if err != nil {
		panic(err)
	}
	defer sched.Close()

	out := [][]byte{make([]byte, 65536)}
	if err := sched.RepairShards(shards, out, ws); err != nil {
		panic(err)
	}
	if !bytes.Equal(out[0], shards[0]) {
		panic("mismatch")
	}
}
```

### WebAssembly (`ESM` / TypeScript — `bindings/wasm`)

```ts
import fs from "node:fs";
import {
  LynxIoPolicyMode,
  LynxProfile,
  LynxRepairObjective,
  LynxWorkloadKind,
  loadLynxWasm,
} from "./bindings/wasm/lynx.mjs";

const lynx = await loadLynxWasm(fs.readFileSync("build-wasm/lynx_simd128.wasm"));
const cfg = lynx.recommendProfile(
  { profile: LynxProfile.AUTO, k: 10, r: 6, shardBytes: 65536 },
  { workload: LynxWorkloadKind.OBJECT, minDistance: 7 },
);
const persistedWire = lynx.describe(cfg).wire; // Persist 64-byte Uint8Array

const plan = lynx.createPlanFromWire(persistedWire);
const stripe = plan.createStripe();
for (let i = 0; i < plan.k; i++) stripe.shardView(i).fill(0x10 + i);
stripe.encode();

const sched = plan.createRepairSchedule([0], [0], {
  objective: LynxRepairObjective.MIN_BYTES,
  ioPolicy: { policy: LynxIoPolicyMode.DEVICE, sectorBytes: 4096 },
});
sched.gatherFromStripe(stripe);
sched.execute(); // Reconstructed node 0 is in sched.dstView

sched.dispose();
stripe.dispose();
plan.dispose();
lynx.dispose();
```

---

## 3. Exact Sub-Shard Rebuild Read Volumes

Let `S` denote one shard (for example, `1 MiB` = `256` sectors of `4 KiB` each). Read volume sums the physical bytes fetched across all surviving helper nodes:

| Stripe & Profile | Losses | Standard RS Reads | Lynx Reads | Planner Schedule & Distribution |
| :--- | :---: | ---: | ---: | :--- |
| `16+4` `CLAY_SHARED16` (`Clay101`) | `1` | `16 S` | **`5.95 S`** | Uniform mean across all `20` targets (range `5.5–6.25 S`; `<= 2` contiguous reads/helper) |
| `16+4` `CLAY_SHARED16` (`Clay101`) | `2` | `16 S` | **`16 S`** | `Pair16` (`LYNX_PAIR`, `16` full helpers) selected by `LYNX_REPAIR_AUTO` under both `LYNX_MIN_BYTES` and `LYNX_MIN_FANOUT` when uncached (`18 S` only if `LYNX_FULL` is forced) |
| `16+4` `CLAY_SHARED16` (`Clay101`) | `3, 4` | `16 S` | `17 S, 16 S` | `LYNX_FULL` schedule reading all surviving helpers |
| `10+6` `SHARED16_R6` | `1` (data or parity) | `10 S` | **`3.50 S`** | Exact `896` `4 KiB` sectors (`3.50 S`) for every data and parity target |
| `10+6` `FLAT64_R6` | `1` (data) | `10 S` | **`3.1867 S`** | Uniform mean across the `10` data targets (`815.8` sectors, range `649–859` sectors) |
| `10+6` `FLAT64_R6` | `1` (parity) | `10 S` | `10 S` | Reads all `10` data shards (`5.74 S` uniform mean across all `16` data + parity targets) |
| `10+6` `SHARED16_R6` / `FLAT64_R6` | `2` (nodes `{0,1}`) | `10 S` | `6.00 / 6.03 S` | `1,536 / 1,544` `4 KiB` sectors |
| `10+6` `SHARED16_R6` / `FLAT64_R6` | `3–6` | `10 S` | `10 S` | Full MDS decode |
| `64+16` `TRANSPOSE_FLAT_T16` | `1` / `2` | `64 S` | **`8.69 S`** / `19.49 S` | `1` read/helper on 1-loss; `16.75 S` cross-group pair (`19.4921875 S` worst-pair 16-stripe cycle mean via `lynx_flat_t16_logical_to_physical_slot`) |

### Byte Grids, Objectives & Subpacketization Notes

- **Byte grids vs. `4 KiB` physical slice alignment:** Every profile enforces an algebraic `(min_shard_bytes, shard_multiple)` byte grid:
  - `CLAY_SHARED16` (`101`, discrete `k in {6, 10, 12, 16, 20}`, `alpha = 16`): `(1024 B, 1024 B)` — individual slices reach `>= 4 KiB` whenever `S >= 64 KiB`.
  - `SHARED16_R6` (`105`, `k = 6..18`, `alpha = 16`): `(2048 B, 2048 B)` — individual slices reach `>= 4 KiB` whenever `S >= 64 KiB`.
  - `FLAT64_R6` (`106`, `k = 6..24`, `alpha = 64`): `(4096 B, 512 B)` — `64`-plane quanta reach `>= 4 KiB` whenever `S >= 256 KiB` (at `1 MiB`, one plane is `4 KiB` = `0.390625%` of a shard, and a 4-plane component is `16 KiB`; single-data repairs span `649–859` sectors, with node `0` at the `859`-sector worst case).
  - `TRANSPOSE_FLAT_T16` (`230`, `64+16`, `alpha = 16`): `(1024 B, 1024 B)` under `LYNX_LAYOUT_LINEAR` (`>= 4 KiB` slices at `S >= 64 KiB`), and `(65536 B, 65536 B)` under `LYNX_LAYOUT_DIAGONAL_MDS`.
  - `LRC_MR_SUMRANK` (`300`), `LRC_MR2_GF8` (`311`, `l = 2, r <= 3, k <= 20`), and `LRC_MR3_GF8` (`312`, `l = 3, r <= 3, k <= 21`): `(64 B, 64 B)` (`alpha = 1`, single full-range local reads down to `64 B` / `4 KiB` objects).
- **Where `LYNX_MIN_COST`, `LYNX_MIN_TIME`, and `helper_price` apply:**
  - **`MR-LRC` (`300`, `311`, `312`):** Runs general cost-, latency-, and fanout-aware basis selection over `io.helper_price` (`lynx_cost_t.{price, setup_ns, request_ns, bytes_per_sec}`), choosing the minimum-cost or minimum-time valid recovery subset across local and remote racks.
  - **`Clay101` (`101`):** Scores `Pair16` (`16` helpers) against `LYNX_FULL` (`18` helpers) on two-node losses using `objective`, `slow`, `resident`, and `helper_price` (with no cached resident slices, `Pair16` wins under both `LYNX_MIN_BYTES` and `LYNX_MIN_FANOUT`). Note that three-loss `Clay101` reads `17` surviving helpers, so setting `max_helpers = 16` rejects three-loss repair unless relaxed.
  - **`Shared16` (`105`), `Flat64` (`106`), and `Flat-T16` (`230`):** Single- and two-node sub-shard schedules read fixed algebraic helper plane sets, so `helper_price` does not change helper selection on those profiles.
- **Two-loss distributions (`10+6`):** `SHARED16_R6` reads `6.00 S` for `48` of `120` failure pairs, `6.125 S` for `64` pairs, and `10.00 S` for `8` pairs (`6.33 S` uniform mean). `FLAT64_R6` achieves `~6.03 S` across cross-group pairs and falls back to full-component reads when both failed nodes share a coupled group.
- **Small objects (`MR-LRC` locality & circular ring placement):** `MR-LRC` profiles rebuild any single lost **data or local-parity** shard from its own local group (`k / l` peers, `1` read per local peer), whereas rebuilding a single lost **global-parity** shard reads `k` data shards. Opting into `LYNX_LAYOUT_CIRCULAR_INTERLEAVED` (`lynx_lrc_interleaved`) interleaves equal-sized local groups around the physical ring so every contiguous burst of `l + r` adjacent nodes (`25/25` on `20+2+3`, `27/27` on `21+3+3`) is MR-recoverable.
- **Wide-stripe `64+16` diagonal burst layout (`LYNX_LAYOUT_DIAGONAL_MDS = 9`):** Opt-in on `LYNX_PROFILE_TRANSPOSE_FLAT_T16` (`230`, `S >= 64 KiB` in `64 KiB` multiples). Permutes the `16` logical planes across `4 KiB` physical sectors via a coprime bank shift so a correlated contiguous burst of up to **`floor(L_sectors / 5)` common physical sectors across all `80` drives simultaneously** — for example, **`51` consecutive `4 KiB` sectors (`204 KiB`) out of `256` sectors on a `1 MiB` shard across all `80` drives** — distributes evenly across planes and recovers cleanly while keeping `8.69 S` (`1` contiguous read/helper) single-drive rebuild I/O.

---

## 4. API & Placement Contracts (`<lynx/lynx.h>`)

- **External physical placement agreement (`stripe_id` & ring slots):** Lynx plans index logical stripe nodes `[0 .. n)`. Any physical disk or rack permutation outside the plan layout MUST be applied identically by writers and readers:
  - On `64+16` `TRANSPOSE_FLAT_T16`, `lynx_flat_t16_logical_to_physical_slot(logical_node, stripe_id)` (self-inverse with `lynx_flat_t16_physical_to_logical_slot`) rotates the `4` data banks across a 16-stripe cycle (`stripe_id & 15`) so any two physical drives collide in at most `1` of `16` stripes (`19.4921875 S` worst-pair cycle mean). Writers and readers must pass the same `stripe_id`.
  - On balanced `MR-LRC` (`k % l == 0`), `lynx_lrc_logical_to_ring_slot(k, l, r, logical_node)` / `lynx_lrc_ring_slot_to_logical` provide the standalone logical-to-physical ring bijection when mapping logical LRC nodes onto physical racks externally.
- **`LYNX_EXACT_SLOTS` vs. `LYNX_SOURCE_SLOTS` (`binding_hash`):**
  - `LYNX_EXACT_SLOTS` (`0`) supplies logical sub-shard slices matching `schedule_info.exact[0 .. exact_count)` and **requires `in.binding = NULL`**.
  - `LYNX_SOURCE_SLOTS` (`1`) supplies coalesced device-aligned read buffers matching `schedule_info.sources[0 .. source_count)` and **requires `in.binding = &schedule_info.binding_hash`**. Passing slices or a `binding_hash` from a different schedule or rebound I/O policy fails closed with `LYNX_WIRE_MISMATCH`.
  - Rebinding a schedule across storage tiers via `lynx_rebind_io` preserves `schedule_info.recipe_hash` (same logical algebra) while updating `schedule_info.binding_hash` to reflect the new physical `sources[]` layout.
- **`(k, r, l)` struct field order vs. `lynx_lrc(profile, k, l, r, shard_bytes)`:** In `lynx_config_t`, integer dimensions appear in struct order `{k, r, l}` (`data`, `global_parities`, `local_groups`). By contrast, the C/C++ helper `lynx_lrc(profile, k, l, r, shard_bytes)` (and `lynx_lrc_interleaved`) takes `(k, l, r)` to match standard LRC literature notation (`data`, `local_groups`, `global_parities`). Prefer designated initializers or named language config builders to avoid swapping `l` and `r`.
- **Reserved fields & `layout_parameter`:** Across all `7` production profiles in `LYNX_2.0`, `lynx_config_t.layout_parameter` MUST be `0`. Likewise, `lynx_out_t.flags`, `lynx_job_t.flags`, and every `reserved` / `reserved0` / `reserved1` struct field MUST be zero-initialized (`nonzero` fails closed with `LYNX_INVALID_ARGUMENT` or `LYNX_INVALID_GEOMETRY`).
- **Full-stripe `LYNX-STRIPE-V2` commitment migration:** Full-stripe `SHA-256` authentication (`LYNX_STRIPE_SHA256`, required by `LYNX_EC_AUTH_PMDS` and optional on `lynx_verify*` / `lynx_correct*`) uses a two-level domain-separated tree: per-data-shard `LYNX-SHARD-V2` digests folded into a `LYNX-STRIPE-V2` root bound to `(wire_hash, stripe_id, generation)`. Partial-repair range commitments (`LYNX_LEAF_SHA256` and `LYNX_HELPER_AND_TARGET_SHA256`) continue to use `LYNX-LEAF-V1`. Legacy `1.x` `LYNX-STRIPE-V1` digests are rejected (`LYNX_INTEGRITY_FAILURE`) and must be recomputed via `lynx_digest` when migrating to `2.0`.

---

## 5. Interpreting Throughput & Network-Rebuild Metrics

In **[docs/BENCHMARKS.md](BENCHMARKS.md)** and the benchmark CSVs:

- **Stripe CPU goodput (`GB/s`):** Counts the full logical data stripe `G_CPU = (k * S) / t_CPU`.
- **Reconstructed-byte throughput (`GB/s`):** Counts only the `e` rebuilt shards `(e * S) / t_CPU`. For example, `56.18 GB/s` of `10+6` stripe CPU goodput for `e = 1` failed drive corresponds to `5.618 GB/s` of reconstructed output bytes before network transfer.
- **Serialized CPU-plus-link rate (`MB/s`):** Models end-to-end rebuild throughput over a bottleneck link of rate `R` bytes/s (`25 GbE` or `100 GbE`) with no CPU/network overlap: `G_link = (e * S) / (t_CPU + B_read / R)`, where `B_read` is the exact physical helper read volume scheduled by `lynx_schedule_create`.

---

## 6. Workspaces, Integrity & `SIMD` Isolation

- **Zero Hot-Path Allocations (`<lynx/lynx.h>` & `<lynx/lynx.hpp>`):** Query exact `64`-byte-aligned workspace sizes via `lynx_requirements(plan, op, schedule, ...)` once and reuse caller-owned buffers across stripes (`0` `malloc`/`free`/`mmap` on encode, decode, or sub-shard repair; built with `-fno-exceptions -fno-rtti -fno-lto`).
- **Schedule-Bound `SHA-256` Integrity:** Pass `info.binding_hash` on `lynx_in_t.binding` to prevent mismatched slice schedules from being fed into `lynx_repair_from_slices`. Enable `LYNX_HELPER_AND_TARGET_SHA256` with trusted digests to verify helper slices prior to decoding and reconstructed targets prior to commit (see [`docs/math/05-vtc-integrity-and-references.md`](math/05-vtc-integrity-and-references.md)).
- **Cross-Platform `SIMD` Dispatch:** A single native binary dispatches automatically at runtime across `AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARMv8.2-A NEON+EOR3`, `ARMv8-A NEON+PMULL`, baseline `ARMv8.0-A NEON` (Linux, macOS, iOS, Android, Raspberry Pi), and portable `Scalar` — alongside freestanding zero-import `WebAssembly SIMD128` reactor builds (`bindings/wasm/`) — with bit-identical outputs across every target.
