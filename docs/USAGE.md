# How do I use Lynx in a storage service?

To rebuild a 64-byte data shard, you might only need bytes 0–63 from two neighbors. With larger shards, a helper may have to send several short ranges. **Ask Lynx for the read list before issuing I/O.**

A **wire descriptor** records how you stored the stripe. A **plan** implements that code on this machine. A **schedule** tells you how to repair particular losses using the plan.

[C11 example](#can-i-try-a-local-repair) · [Geometry](#which-geometries-fit) · [Persistence](#what-do-i-store) · [I/O](#how-do-i-submit-reads) · [Costs](#how-do-i-choose-helpers) · [Memory](#how-do-i-size-memory) · [Integrity](#how-do-i-check-the-bytes) · [WebAssembly](#can-i-use-webassembly)

## Can I try a local repair?

Use the [four-byte example](../codec_details.md#1-rebuild-a-shard-by-hand) with four 64-byte data shards. Their first bytes are `01 02 04 08` and the other bytes are zero. If node 0 disappears, node 1 and local parity node 4 give us `02 ⊕ 03 = 01`.

Build Lynx with the [Quick Start](../README.md#quick-start). Save the C11 program below as `local.c` in the repository root. It uses memory for disk reads, then checks parity and compares every recovered byte with the original.

<details open>
<summary>Encode, remove node 0 and repair it in C11</summary>

```c
#include <lynx/lynx.h>
#include <stdio.h>
#include <string.h>

#define TRY(call) do { rc = (call); if (rc != LYNX_SUCCESS) goto done; } while (0)

int main(void) {
    enum { K = 4, N = 9, S = 64 };
    uint8_t nodes[N][S] = {{1}, {2}, {4}, {8}};
    uint8_t saved[S];
    const void *data[K], *all[N];
    void *parity[N - K], *ws = NULL;
    lynx_plan_t *plan = NULL;
    lynx_schedule_t *schedule = NULL;
    lynx_config_t cfg = lynx_lrc(LYNX_PROFILE_LRC_MR2_GF8, K, 2, 3, S);
    lynx_info_t info;
    LynxResult rc;

    TRY(lynx_describe(&cfg, LYNX_ISA_AUTO, &info));
    lynx_wire_t wire = info.wire;  /* Save the 64 bytes. */
    TRY(lynx_plan_from_wire(&wire, LYNX_ISA_AUTO, &plan));

    /* This example knows in advance which drive will go offline. */
    lynx_repair_request_t req = {0};
    req.unavailable.words[0] = req.wanted.words[0] = 1;
    TRY(lynx_schedule_create(plan, &req, NULL, &schedule));
    lynx_schedule_info_t job;
    TRY(lynx_schedule_info(schedule, &job));

    lynx_need_t enc, rep, ver;
    TRY(lynx_requirements(plan, LYNX_OP_ENCODE, NULL, NULL, 1, 0, &enc));
    TRY(lynx_requirements(plan, LYNX_OP_REPAIR, schedule, NULL, 1, 0, &rep));
    TRY(lynx_requirements(plan, LYNX_OP_VERIFY, NULL, NULL, 1, 0, &ver));
    size_t bytes = enc.workspace_bytes;
    if (bytes < rep.workspace_bytes) bytes = rep.workspace_bytes;
    if (bytes < ver.workspace_bytes) bytes = ver.workspace_bytes;
    ws = lynx_alloc_aligned(bytes);
    if (!ws) { rc = LYNX_OUT_OF_MEMORY; goto done; }

    for (size_t i = 0; i < N; ++i) {
        all[i] = nodes[i];
        if (i < K) data[i] = nodes[i];
        else parity[i - K] = nodes[i];
    }
    TRY(lynx_encode_shards(plan, data, parity, ws, bytes, NULL));
    memcpy(saved, nodes[0], S);
    memset(nodes[0], 0, S);

    /* Here each source is a distinct whole shard. */
    if (job.source_count > N || job.output_count != 1) {
        rc = LYNX_BAD_STATE;
        goto done;
    }
    lynx_ro_t reads[N];
    for (size_t i = 0; i < job.source_count; ++i) {
        const lynx_source_t *s = &job.sources[i];
        reads[i] = (lynx_ro_t){nodes[s->node] + s->off, (size_t)s->len};
    }
    lynx_in_t in = {.space = LYNX_SOURCE_SLOTS, .buffers = reads,
                    .count = job.source_count, .binding = &job.binding_hash};
    lynx_rw_t dst = {nodes[0], S};
    lynx_out_t out = {.buffers = &dst, .count = 1};
    lynx_exec_t exec = {.workers = 1, .workspace = {ws, bytes}};
    TRY(lynx_repair_from_slices(plan, schedule, &in, &out, &exec));
    TRY(lynx_verify_shards(plan, all, ws, bytes, NULL));
    if (memcmp(saved, nodes[0], S) != 0) { rc = LYNX_DATA_CORRUPTED; goto done; }
    printf("Read %llu bytes, recovered %02x\n",
           (unsigned long long)job.physical_bytes, (unsigned)nodes[0][0]);

done:
    if (rc != LYNX_SUCCESS) fprintf(stderr, "%s\n", lynx_result_string(rc));
    lynx_free_aligned(ws);
    lynx_schedule_destroy(schedule);
    lynx_plan_destroy(plan);
    return rc != LYNX_SUCCESS;
}
```

</details>

Use a C++ linker for the static library. On Linux or macOS, the following prints `Read 128 bytes, recovered 01`.

```bash
cc -std=c11 -Iinclude -c local.c -o local.o
c++ local.o build/liblynx.a -pthread -o local
./local
```

<details>
<summary>How do I link from another CMake project?</summary>

Install with `cmake --install build --prefix /path/to/prefix`. In a separate project containing `local.c`, put the following in `CMakeLists.txt` and configure with `-DCMAKE_PREFIX_PATH=/path/to/prefix`.

An installation also provides `lynx.pc` for `pkg-config`. The default build uses `-DLYNX_PGO_MODE=OFF` and `-DLYNX_SVE2=OFF`.

```cmake
cmake_minimum_required(VERSION 3.22)
project(local_repair LANGUAGES C CXX)
find_package(lynx CONFIG REQUIRED)
add_executable(local local.c)
target_compile_features(local PRIVATE c_std_11)
target_link_libraries(local PRIVATE lynx::lynx)
```

The default build also exports `lynx::lynx_shared`. For an embedded build, use `add_subdirectory` with the Lynx source tree and link the same targets.

When loading a shared library, compare `lynx_abi_version()` with `LYNX_ABI_VERSION` from the [C header](../include/lynx/lynx.h). The [C++20 wrapper](../include/lynx/lynx.hpp) owns plans, schedules and workspaces through RAII.

</details>

For a sub-shard example, try [C++20](../README.md#quick-start), [Go](../bindings/go/README.md), [Python](../bindings/python/README.md), [Rust](../bindings/rust/README.md) or [WebAssembly](#can-i-use-webassembly).

## Which geometries fit?

Each shard holds `S` bytes. Starting at zero, number the `k` data nodes first, then `l` local parities, then `r` global parities. The total is `n = k + l + r ≤ 256`, with `l = 0` for MDS codes.

| Profile | C constructor or profile argument | Data shards | Parity | Minimum S / multiple, bytes |
| --- | --- | --- | --- | ---: |
| `101` | `lynx_clay4(k, S)` | 6, 10, 12, 16, 20 | 4 | 1,024 / 1,024 |
| `105` | `lynx_shared6(k, S)` | 6–18 | 6 | 2,048 / 2,048 |
| `106` | `lynx_flat6(k, S)` | 6–24 | 6 | 4,096 / 512 |
| `230` | `lynx_wide16(S)` | 64 | 16 | 1,024 / 1,024 |
| `230` | `lynx_wide16_diagonal(S)` | 64 | 16 | 65,536 / 65,536 |
| `300` | `LYNX_PROFILE_LRC_MR_SUMRANK` | See below | 1–4 globals | 64 / 64 |
| `311` | `LYNX_PROFILE_LRC_MR2_GF8` | 2–20 | 2 locals, 1–3 globals | 64 / 64 |
| `312` | `LYNX_PROFILE_LRC_MR3_GF8` | 3–21 | 3 locals, 1–3 globals | 64 / 64 |

Call `lynx_lrc(profile, k, l, r, S)` for the last three rows. **The helper takes local count before global count.** The fields in `lynx_config_t` appear in the order `k, r, l`. Zero-initialize the structs and leave `layout_parameter`, reserved fields and output/job flags zero.

For `300`, choose `1 ≤ l ≤ k` and calculate the largest group size as `ceil(k/l)`. With at most 14 groups of at most 15 data nodes each, you can choose up to four globals. Outside that range you can choose up to two, subject to the total node limit.

### How do I pad an object?

1. For a new stripe set `shard_bytes = 0` while choosing a profile. `lynx_describe` reports the geometry and leaves `wire` and `wire_hash` zeroed.
2. Call `lynx_round_shard_bytes(&cfg, requested, &rounded)`. For an explicit profile this rounds up to a multiple of `shard_multiple` at or above both `requested` and `min_shard_bytes`. A request for 4,097 bytes on `106` returns 4,608.
3. Set `cfg.shard_bytes = rounded` and supply exactly that many bytes for each shard. Fill unused bytes deterministically, for example with zeros. Store the original data length separately.

A valid shard size can still lead to unaligned reads. For `101` and `105`, choosing a multiple of 64 KiB puts all 16 planes on 4 KiB boundaries.

For `106`, `alpha = 10` and `subpacket_bytes` is the greatest common divisor of the two component plane lengths. Use `lynx_plane_info` to get offsets and lengths.

## What do I store?

**Save the 64 bytes of `info.wire` unchanged** from a successful description or plan with a positive shard size. On read, `lynx_inspect_wire` validates and describes them. Use `lynx_wire_unpack` and `lynx_wire_pack` to work with [individual fields](../codec_details.md#7-what-do-i-save-with-the-stripe).

For **new** stripes you can also start from a configuration with `lynx_plan_create` or `lynx_plan_init`. Use `lynx_plan_info` to retrieve the resolved descriptor. Reopen existing stripes with `lynx_plan_from_wire` or `lynx_plan_init_from_wire`.

Store your stripe ID, object length, generation, trusted digests and device placement with the descriptor. A different host can use `LYNX_ISA_AUTO` to choose its own implementation of the same code. The wire hash identifies the code and layout, so many stripes can share it.

<details>
<summary>When should I use automatic selection?</summary>

Use `LYNX_PROFILE_AUTO` for new stripes. `lynx_recommend_profile` returns the first valid configuration meeting your layout, size, `min_distance` and `require_caps` constraints. It checks only the named profile if you specify one.

- With six global parities and no locals it tries `105` then `106`. `LYNX_MUTABLE` reverses that order. Four parities select `101` and `64+16` selects `230`.
- With two or three local groups it prefers `311` or `312` respectively for three globals or `LYNX_MUTABLE`. Otherwise it tries `300` first. Other group counts use `300`.

Resolve the profile before rounding to its grid. With AUTO, rounding can return the smallest padded size across candidates, so recommending again at that size can select a different profile. On reopen, use the stored descriptor even if your workload preferences have changed.

</details>

## How do I submit reads?

For logical node `i`, set bit `i & 63` of `words[i >> 6]` using `UINT64_C(1) << (i & 63)`. Set `unavailable` for every missing node and `wanted` for the nonempty subset you want back. A `slow` helper remains available.

Start with `lynx_schedule_create` and `lynx_schedule_info`. By default the planner chooses a repair method, favors fewer bytes and trusts the supplied inputs. **All arrays in the returned info belong to the schedule.** Keep it alive through the last read and repair.

| If your service has… | Input space | Supply in this order | `in.binding` |
| --- | --- | --- | --- |
| Precisely the requested slices | `LYNX_EXACT_SLOTS` | `exact[0..exact_count)` | `NULL` |
| Device reads and cached data | `LYNX_SOURCE_SLOTS` | `sources[0..source_count)` | Pointer to the saved `binding_hash` |

Issue a read for `LYNX_READ` or retrieve bytes from cache for `LYNX_RESIDENT`. Include **both** kinds in source order, even if a node appears more than once. The schedule's `map` tells Lynx how to extract the exact slices from those buffers.

Give `lynx_repair_from_slices` one writable buffer per `outputs` entry in order. Use each entry's node, offset and length when storing the result. This also handles partial outputs, such as repaired sectors on a wide stripe.

### How do I describe a disk?

A null policy or `LYNX_IO_EXACT` starts with byte alignment. `LYNX_IO_DEVICE` takes a power-of-two `sector_bytes`, default 4,096, capped at the largest power of two dividing `S`. If your device requires 4 KiB transfers, choose a compatible shard size and placement.

With no regions, read `source.len` bytes at `source.off` within `source.node`. To map fragmented storage, supply `lynx_region_t` entries.

A region maps a shard interval starting at `node_off` to a device interval starting at `base`. For a mapped read, `source.off` is already a device offset. Use `source.region` to find the device.

Set `lo` and `hi` to the accessible device interval, with `hi` exclusive. Region `offset_align` can require additional rounding even for exact I/O. Respect `mem_align` when allocating device buffers and set `max_transfer` to split large requests.

<details>
<summary>What if the cache, device mapping or buffer layout changes?</summary>

- List available shard ranges in `io.resident` using `LYNX_STORED`. Use `lynx_rebind_sizes` and `lynx_rebind_io` for a new schedule with the same `recipe_hash` and a binding computed for the new I/O. To reconsider which helpers to use, prepare a fresh repair.
- Capture `binding_hash` when submitting the reads. A different binding gives `LYNX_STALE`, while a schedule and plan with different wire hashes give `LYNX_WIRE_MISMATCH`. Attaching a fresh hash to stale buffers cannot detect stale contents.
- For scatter/gather, each `lynx_piece_t` maps `len` bytes between `buffer_off` in a buffer and `slot_off` in a range. Cover each range once, with no gaps or overlaps. Ordered pieces avoid sorting.
- Use `LYNX_ZERO` as an input buffer index to supply zeros. Outputs need real writable storage.
- For one packed input and one packed output use `lynx_repair_flat`. Describe the ranges inside each block with pieces using buffer index 0.
- For multiple stripes sharing a schedule, use `lynx_repair_batch`. After batch validation succeeds, inspect each job status. The return value reports the first failing job in input order.

</details>

## How do I choose helpers?

In the C example, reading nodes 1 and 4 is cheapest by bytes. If node 1 costs 100 times as much per byte, reading nodes 2, 3, 4 and 6 costs less. [Work through the equations](../codec_details.md#2-what-if-two-neighbors-fail).

Replace the schedule creation call in the example with this block. The output becomes `Read 256 bytes, recovered 01`.

```c
lynx_cost_t prices[N] = {0};
for (size_t i = 0; i < N; ++i) prices[i].price = 1;
prices[1].price = 100;
lynx_io_policy_t io = {.helper_price = prices, .helper_price_count = N};
req.objective = LYNX_MIN_COST;
TRY(lynx_schedule_create(plan, &req, &io, &schedule));
```

The LRC planner can use local XOR or eliminate expensive survivors from the global equations. It first tries to avoid slow helpers, then compares feasible recipes by objective. Use `LYNX_LOCAL_GROUP` to require a local repair.

The [cost-aware solver](../src/api/lynx_api.cpp) runs when you request a subset of the missing nodes, supply resident ranges, mark slow helpers or provide prices for a cost or time objective. `LYNX_FULL` bypasses this choice.

| Objective | What the LRC planner charges per uncached whole helper |
| --- | --- |
| `LYNX_MIN_BYTES` | `S` |
| `LYNX_MIN_FANOUT` | One helper |
| `LYNX_MIN_COST` | `price × S` |
| `LYNX_MIN_TIME` | `setup_ns + request_ns + floor(10⁹ × S / bytes_per_sec)` |

Index `helper_price` by logical node. Express rack costs through these entries. A zero price means free.

Supply a price entry for each node and a positive `bytes_per_sec` for time estimates. A missing entry costs `S`. With a zero rate, the transfer term falls back to the byte count.

The time score adds estimates and cannot predict queueing or parallel transfers. Selection depends on the code's available equations and the planner's elimination order. It does not exhaustively search all helper sets.

For Clay101 at `16+4` with the rotated layout, the planner can compare the 16-helper pair repair against reading all 18 survivors. Profiles `105`, `106` and `230` use algebraic plane selections independent of prices. The `slow` mask can still affect which reads the planner schedules.

Use `max_helpers` for a hard cap on distinct helpers, including those in cache. Use `max_extents_per_helper`, `max_read_bytes` and `max_overread_bytes` to limit device I/O. Zero leaves these caps unset.

<details>
<summary>What if the expensive helper is already cached?</summary>

The LRC solver gives node 1 zero cost if a **single** entry in `io.resident` covers its whole shard. The I/O planner can combine several cached ranges later, after the solver has chosen the helpers.

Try the same 64-byte example with `prices[1].price = 100`. Leave `max_helpers` at zero unless specified.

| Cached bytes on node 1 | Selected helpers | Bytes to read |
| --- | --- | ---: |
| None | 2, 3, 4, 6 | 256 |
| One range of 64 bytes | 1, 4 | 64 |
| Two adjacent ranges of 32 bytes | 2, 3, 4, 6 | 256 |
| Two adjacent ranges, `max_helpers = 2` | 1, 4 | 64 |

Combine adjacent cache entries before planning if you want the solver to recognize a complete shard. Even with node 1 fully cached the local repair still uses two logical helpers. Setting `max_helpers = 1` returns `LYNX_IO_BUDGET_EXCEEDED`.

</details>

## How much will I read?

For `10+6` Shared16, one missing shard at 1 MiB takes 56 planes of 64 KiB each. The 13 helpers can issue 26 reads covering 896 sectors. Each number answers a different sizing question.

| Schedule field | What to budget for |
| --- | --- |
| `helper_count` | Distinct logical nodes contributing bytes |
| `read_count` | Physical read requests after alignment and splitting |
| `logical_bytes` | Bytes the equations need |
| `cached_bytes` | Useful bytes already resident |
| `physical_bytes` | Bytes to fetch from storage |
| `overread_bytes` | Extra bytes fetched beyond the uncached need |
| `output_bytes` | Bytes to write back |

Here are default repairs in units of one shard, for 1 MiB shards, 4 KiB sectors, no cached data and all missing nodes requested. A mean gives each indicated target equal weight.

| Code | One missing node | Two missing nodes |
| --- | --- | --- |
| `101` at `16+4` | 5.5 or 6.25, mean 5.95 | 16 with Pair16, 18 with `LYNX_FULL` |
| `105` at `10+6` | 3.5 | 6 for nodes 0 and 1, mean 6⅓ |
| `106` at `10+6` | Data mean 3.1867, parity 10 | 6.03125 for nodes 0 and 1, mean 8.5445 |
| `230` at `64+16` | 8.6875 | 16.75 across groups, 60.625 within one group |
| `312` at `(10, 3, 3)` | 3 or 4 local peers, 10 for a global | Nodes 0 and 4 need 4 + 3 peers |

<details>
<summary>Why does the pair matter?</summary>

At `10+6` there are 120 unordered pairs. Shared16 reads 6 shards for 48 pairs, 6.125 for 64 pairs and 10 for eight pairs.

Flat64 reads ten shards for all 75 pairs involving parity. Its 45 data pairs can use different schedules for the six-plane and four-plane components.

Three to six losses at `10+6` take ten whole shards with either code. At `16+4` the rotated Clay101 layout offers Pair16 for two losses. With three losses you need 17 survivors and with four you need 16.

On a wide stripe, the default single repair uses all 79 survivors. Marking a helper slow can cause the planner to treat it as another erasure. Setting `max_helpers = 64` requests the 64-survivor alternative.

</details>

### Who maps nodes to devices?

Lynx indexes **logical** nodes. Use the same placement on every read and write, including the inverse mapping for failure masks. `lynx_node_info` gives the role and group of a node.

- **Local rings.** For balanced groups (`k % l == 0`), `lynx_lrc_interleaved` selects the circular layout. Use `lynx_lrc_logical_to_ring_slot` and `lynx_lrc_ring_slot_to_logical` externally. Every circular burst of up to `l + r` nodes is recoverable.
- **Wide stripes.** The optional `lynx_flat_t16_logical_to_physical_slot` and inverse `lynx_flat_t16_physical_to_logical_slot` take the same stripe ID. Over 16 consecutive stripes a fixed pair of devices costs at most 19.4921875 shards on average.
- **Wide sectors.** With `LYNX_LAYOUT_DIAGONAL_MDS`, the codec accounts for the sector permutation. Use the [sector conversion helpers](../include/lynx/lynx.h) to relate logical planes to physical media. Do not permute encoded buffers a second time.

  To repair a burst, mark affected nodes unavailable and list their intact ranges in `io.resident`. On these nodes the list identifies usable sectors, which can still appear as `LYNX_READ` requests. Follow the schedule's source and output ranges.

See the [placement examples](../codec_details.md#6-where-should-the-bytes-live) and [wide-stripe limits](math/03-wide-stripe-flat-t16-and-lean4.md).

### How do I estimate the transfer time?

If helpers send every byte read from disk, divide `physical_bytes` by the available link rate in bytes per second. If they send only the requested ranges, count the bytes that actually cross the link. Use `output_bytes` for the [recovered data rate](BENCHMARKS.md).

For example, Flat64 on `10+6` with cold 1 MiB shards and one thread measured 56.56 GB/s of stripe goodput on the 9980X. Rebuilding node 0 produces **5.656 GB/s** of output at that CPU rate. Moving the 859 sectors from helpers adds time.

## How do I size memory?

For sequential calls, reuse an aligned workspace sized to the largest `workspace_bytes` requirement. That figure already includes `staging_bytes`. Give overlapping calls separate workspaces and keep writable data, scratch and live metadata disjoint.

| Object | Convenience call | With caller-owned memory |
| --- | --- | --- |
| Plan | `lynx_plan_from_wire` | `lynx_inspect_wire` → `plan_bytes` → `lynx_plan_init_from_wire` |
| Schedule | `lynx_schedule_create` | `lynx_repair_sizes` → storage and scratch → `lynx_prepare_repair` |
| Workspace | `lynx_alloc_aligned` | `lynx_requirements` → `alignment` and `workspace_bytes` |

Use 64-byte alignment for all three arenas. The allocating plan constructors reserve `LYNX_MAX_PLAN_BYTES` (8,192). With your own arena, reserve the [reported plan size](benchmark_tables.md#how-much-memory-should-i-reserve).

Schedule sizes are conservative bounds. Keep storage until `lynx_schedule_destroy`. You can reuse the preparation scratch as soon as preparation returns.

Call `lynx_plan_destroy` after the plan's last use. Destroy functions release library-owned arenas. Free your own allocations separately.

Pass the operation, schedule for repair, EC request for locate or correct, worker count and descriptor count to `lynx_requirements`. Count **all buffer and piece descriptors** across views if using pieces. Direct shards and views without pieces can pass zero.

Direct shard calls and `lynx_repair_flat` use the explicit workspace argument. A null executor selects one worker.

For segmented data, use `lynx_encode` with `k` logical inputs and `l + r` logical outputs, or `lynx_verify` with all `n` inputs. Both take `LYNX_EXACT_SLOTS` inputs and get their workspace from `lynx_exec_t`.

Set `workers = 1` without a callback. For more workers, provide a synchronous `parallel_for` that joins all tasks before returning. See [the callback contract and example](../simd_details.md#5-what-can-run-in-parallel).

Plan and schedule creation can allocate. Reuse them, the I/O buffers and the workspace to run the native encode, repair, verify and correction calls without heap allocations.

## How do I check the bytes?

If the drives agree with the parity equations, `lynx_verify_shards` succeeds. A different valid stripe can pass the same test. To check the identity of the data, keep a trusted digest in independent metadata and supply `exec.auth`.

**Create the expected digest from trusted data.** Call `lynx_digest` with the stripe ID, generation, all `k` data shards in logical order and `leaf = NULL`. Store the result as `expected_digest`. A [range digest](math/05-vtc-integrity-and-references.md) covers only its specified bytes.

| Operation | Scheme | Expected value |
| --- | --- | --- |
| Encode, verify, locate or correct | `LYNX_STRIPE_SHA256` | One `expected_digest` for the ordered data shards |
| Repair with trusted inputs | `LYNX_LEAF_SHA256` | One leaf per output, in output order |
| Repair checking both sides | `LYNX_HELPER_AND_TARGET_SHA256` | One leaf per **exact** range, then one per output |

For authenticated encoding, Lynx checks the data against the trusted digest before writing any parity.

Size the digest workspace with `LYNX_OP_DIGEST`. Call `lynx_digest` on known-good data with an exact input view, the stripe ID and the generation.

For a stripe root pass `leaf = NULL` and all `k` data shards. For a range pass its `lynx_range_t` with role `LYNX_STORED` and one input covering exactly those bytes. Device padding is outside the range.

Set `req.trust = LYNX_REQUIRE_LEAVES` to reject repairs without leaf verification. Either repair scheme satisfies this requirement. To verify helpers before solving, choose the third row explicitly.

Each leaf uses its own recorded generation, which must be no later than the generation in `auth`. Keep the approved generation for each range in trusted metadata.

Lynx checks authenticated outputs before copying them to their destinations. A binding hash only checks the schedule. See the [exact digest inputs](math/05-vtc-integrity-and-references.md) for interoperability.

### What if I don't know which node is bad?

For known losses with whole shards in memory, call `lynx_recover_erasures` with a mask and `n` writable buffers, including destinations. Size it as `LYNX_OP_CORRECT` with a zero error budget and the same erasure mask.

For unknown errors use `lynx_locate` to inspect a read-only stripe or `lynx_correct_errors` to repair it in place. `lynx_correct_views` accepts segmented writable buffers.

Set `erased` to the known losses. A zero `error_budget` permits only erasures. For bounded-distance decoding, `LYNX_EC_MAX_RADIUS` requests the supported radius.

Let `s` count known erasures and `e` count **other** bad nodes, even if only one byte in a node is wrong.

| Code | Known erasures alone | `LYNX_EC_BOUNDED_DISTANCE` with unknown errors |
| --- | --- | --- |
| `101`, `105`, `106` | `s ≤ r` | `2e + s ≤ r` |
| `230` | `s ≤ 16` | One error and zero erasures. A positive budget with erasures is unsupported. |
| `300`, `311`, `312` | [MR excess](../codec_details.md#how-many-failures-can-the-local-code-tolerate) at most `r` | `2e + s ≤ r + 1` |

Use the erasure-only path for a distributed LRC loss beyond the distance bound.

In `LYNX_EC_AUTH_PMDS`, LRCs can search for unknown errors using a **required trusted stripe digest**. Candidates with unknown errors normally have combined excess at most `r − 1`. With no erasures the search can also repair up to `r` bad globals alone.

Beyond the bounded-distance radius, recovery depends on [which patterns the locator can find](math/05-vtc-integrity-and-references.md#why-can-the-same-four-nodes-give-different-results).

On success inspect `error_nodes` and `erased_nodes` in the EC report. On failure check `lynx_result_string(rc)`. If you see `LYNX_UNCORRECTABLE` or `LYNX_INTEGRITY_FAILURE`, keep the original data and consult another trusted copy.

## Can I use WebAssembly?

Install a WASI sysroot and a compatible Clang, C++ compiler, wasm linker and runtime libraries. Point `WASI_SDK_PATH` at your SDK or set `WASI_SYSROOT` directly. From the repository root build and test both modules.

```bash
bash scripts/build_wasm.sh build-wasm
node bindings/wasm/test_node.mjs build-wasm
```

The [build script](../scripts/build_wasm.sh) emits `lynx_scalar.wasm` and `lynx_simd128.wasm` by default. The CMake option `LYNX_WASM_RELAXED_SIMD` defaults to `OFF`.

Set `WASM_RELAXED_SIMD=ON` when running `scripts/build_wasm.sh` to emit an additional `lynx_relaxed_simd128.wasm` module, and use `loadLynxWasmAuto(readBytes)` from `bindings/wasm/lynx.mjs` to probe `relaxed_simd128`, `simd128` and `scalar` in order.

Save this as `repair.mjs` in the repository root and run `node repair.mjs`. For a runtime without SIMD128, use `lynx_scalar.wasm`.

```js
import { readFile } from "node:fs/promises";
import { loadLynxWasm, LynxProfile } from "./bindings/wasm/lynx.mjs";

const api = await loadLynxWasm(await readFile("build-wasm/lynx_simd128.wasm"));
let plan, stripe, job;
try {
  const { wire } = api.describe({
    profile: LynxProfile.SHARED16_R6, k: 10, r: 6, shardBytes: 65536
  });
  plan = api.createPlanFromWire(wire);
  stripe = plan.createStripe();
  for (let i = 0; i < 10; ++i) stripe.shardView(i).fill(i + 1);
  stripe.encode();
  stripe.shardView(0).fill(0);
  job = plan.createRepairSchedule([0]);
  job.gatherFromStripe(stripe);
  job.execute();
  stripe.shardView(0).set(job.dstView);
  if (!stripe.verify() || !stripe.shardView(0).every(b => b === 1))
    throw new Error("Repair failed");
  console.log("Recovered node 0");
} finally {
  job?.dispose();
  stripe?.dispose();
  plan?.dispose();
  api.dispose();
}
```

`shardView` borrows memory from the module. Obtain a fresh view after an operation that may grow memory.

`gatherFromStripe` copies the scheduled sources into a packed input. This example trusts them and verifies the reconstructed stripe afterward. See the [TypeScript declarations](../bindings/wasm/lynx.d.ts), [NodeNext declarations](../bindings/wasm/lynx.d.mts) and [Node tests](../bindings/wasm/test_node.mjs) for the full interface.
