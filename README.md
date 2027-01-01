# <img src="docs/logo.svg" alt="Lynx logo" width="56" height="56" align="absmiddle"> Lynx

*Part of the [PurrFEC](https://purrfec.com) collection of public-domain coding theory releases.*

**Lynx is an erasure coding library that lets a storage service rebuild a missing shard from parts of the surviving shards.** It tells you which byte ranges to read, then reconstructs the missing bytes from the buffers you supply.

Suppose you store ten 1 MiB data shards and six parity shards on separate drives. If one drive fails, a conventional Reed–Solomon rebuild reads 10 MiB. With Lynx's Shared16 code, twelve helpers each send a quarter shard and one sends half.

**12 × 256 KiB + 512 KiB = 3.5 MiB.** That's 65% less to read from disk and move across the network. You still have enough parity to recover from any six drive failures in the stripe.

[Quick Start](#quick-start) · [Integration guide](docs/USAGE.md) · [How the codes work](codec_details.md) · [SIMD and threading](simd_details.md) · [Benchmarks](docs/BENCHMARKS.md) · [Math](math.md)

## How can part of a shard be enough?

Imagine a shard as 16 rows of symbols. Shared16 mixes pairs of symbols from different rows on different drives before applying the parity equations. Solving for one row gives information about three more.

The `10+6` stripe above uses **two-byte symbols**. The [four-parity example](codec_details.md#3-how-can-a-quarter-of-a-shard-help) shows the same pairing idea with one-byte symbols you can work through by hand.

If reaching another rack costs more than reading a whole shard nearby, consider a **local reconstruction code** (LRC). Put a group of data shards and their XOR parity in one rack so you can rebuild a missing member there. Global parity helps when several members disappear together.

![Local XOR repairs one missing member while the other group stays idle. Global parity helps with multiple losses.](docs/charts/lynx_cluster_demo.gif)

## Which code fits my storage?

For an MDS code, `k+r` means `k` data shards and `r` parity shards. **Any `r` missing shards can be rebuilt.** The examples below count helper reads in units of one shard, with aligned 1 MiB shards and no cached data.

| If you need… | Choose | One missing shard |
| --- | --- | --- |
| Four parities | Clay101 (`101`), `k` of 6, 10, 12, 16 or 20 | `16+4` averages 5.95 shards |
| Six parities, similar data and parity repair | Shared16 (`105`), `k` from 6 to 18 | `10+6` reads 3.5 for every target |
| Six parities, favor data repair | Flat64 (`106`), `k` from 6 to 24 | `10+6` averages 3.19 for data, 10 for parity |
| A wide archive with 25% extra storage | Flat-T16 (`230`), `64+16` | 8.6875 shards, one range from each of 79 helpers |

For an LRC, `(k, l, r)` means `k` data shards, `l` local parities and `r` global parities. Profiles `300`, `311` and `312` are **maximally recoverable**.

Count one free loss per affected local group. The remaining losses, including lost global parities, must fit within `r`.

For example, `(10, 3, 3)` uses the same 16 drives as `10+6`. A data repair reads just three or four local peers, but losing five members of one group exceeds the budget. [Compare failure patterns and helper prices](codec_details.md#2-what-if-two-neighbors-fail).

## Quick Start

Build from the repository root with CMake 3.22 or later, a C11 compiler and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The example below encodes a `10+6` stripe, takes node 0 offline and checks every recovered byte. With 64 KiB shards the same 3½-shard repair takes **56 sectors of 4 KiB**.

<details open>
<summary>Save as <code>rebuild.cpp</code></summary>

```cpp
#include <lynx/lynx.hpp>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

void check(LynxResult rc) {
    if (rc != LYNX_SUCCESS) {
        std::fprintf(stderr, "%s\n", lynx_result_string(rc));
        std::exit(1);
    }
}

int main() {
    constexpr size_t S = 65536;
    lynx_info_t meta{};
    check(lynx::describe(lynx::shared6(10, S), meta));
    const auto wire = meta.wire;  // Save these 64 bytes with the stripe.

    lynx::Plan plan;
    check(plan.from_wire(wire));
    std::vector<std::vector<uint8_t>> shards(16, std::vector<uint8_t>(S));
    std::array<const void*, 10> data{};
    std::array<void*, 6> parity{};
    for (size_t i = 0; i < data.size(); ++i) {
        for (size_t j = 0; j < S; ++j)
            shards[i][j] = static_cast<uint8_t>(31 * i + j + j / 4096);
        data[i] = shards[i].data();
    }
    for (size_t p = 0; p < parity.size(); ++p)
        parity[p] = shards[10 + p].data();

    lynx_need_t need{};
    lynx::Workspace ws;
    check(lynx::requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1, 0, need));
    check(ws.allocate(need.workspace_bytes));
    check(lynx::encode_shards(plan, data, parity, lynx::exec(ws.borrow())));

    const auto original = shards[0];
    shards[0].clear();
    lynx_repair_request_t request{};
    request.unavailable.words[0] = request.wanted.words[0] = 1;
    lynx_io_policy_t io{};
    io.policy = LYNX_IO_DEVICE;
    io.sector_bytes = 4096;
    lynx::Schedule schedule;
    check(schedule.create(plan, request, &io));
    lynx_schedule_info_t job{};
    check(schedule.info(job));

    // Use memory in place of disk reads. Keep the schedule's order.
    std::vector<lynx_ro_t> reads;
    for (size_t i = 0; i < job.source_count; ++i) {
        const auto& s = job.sources[i];
        reads.push_back({shards[s.node].data() + s.off, static_cast<size_t>(s.len)});
    }
    std::vector<uint8_t> rebuilt(S);
    std::array<lynx_rw_t, 1> outputs{{{rebuilt.data(), S}}};
    ws.reset();
    check(lynx::requirements(plan, LYNX_OP_REPAIR, &schedule, nullptr, 1, 0, need));
    check(ws.allocate(need.workspace_bytes));
    check(schedule.repair_into(plan, lynx::inputs(reads, {}, &job.binding_hash),
                               lynx::outputs(outputs), lynx::exec(ws.borrow())));
    if (rebuilt != original) return 1;
    std::printf("Rebuilt node 0 from %llu sectors\n",
                static_cast<unsigned long long>(job.physical_bytes / 4096));
}
```

</details>

On Linux or macOS, link the static library and run the example.

```bash
c++ -std=c++20 -Iinclude rebuild.cpp build/liblynx.a -pthread -o rebuild
./rebuild
```

**Save the 64-byte wire descriptor.** Use `lynx_recommend_profile` for new stripes. Automatic selection can choose a different code, so reopen stored stripes with `lynx_plan_from_wire` or `lynx_plan_init_from_wire`.

The [C11 API](include/lynx/lynx.h) and [C++20 wrappers](include/lynx/lynx.hpp) support caller-owned memory and synchronous parallel execution. Reuse the plan, schedule and aligned workspace to keep allocations out of the data path. Optional [SHA-256 verification](docs/USAGE.md#how-do-i-check-the-bytes) checks trusted helper and target digests before publishing a repair.

## How fast is a rebuild?

These are one-thread results for data node 0, 1 MiB shards and cold DRAM on an AMD Ryzen Threadripper 9980X. CPU goodput counts all ten data shards. The network estimates count **rebuilt bytes per second** and add transfer time for every helper read to CPU time.

| Code | 4 KiB sectors | CPU, GB/s | 25 / 100 GbE, MB/s |
| --- | ---: | ---: | ---: |
| Intel ISA-L RS `10+6` | 2,560 | 18.93 | 268.2 / 752.9 |
| Shared16 `10+6` | 896 | 40.96 | 733.1 / 1,907.9 |
| Flat64 `10+6` | 859 | 56.56 | 799.6 / 2,245.9 |
| Local `(10, 3, 3)` · `312` | 1,024 | 86.63 | 716.6 / 2,296.6 |

Flat64 reached **2.99×** the CPU goodput of ISA-L in this case. The link model gives **2.98×** at both speeds. For a missing *parity* shard Flat64 reads all ten data shards, while Shared16 still reads 3.5.

![Cold CPU goodput and sector counts for 10+6 stripes](docs/charts/lynx_r6_shootout.png)

<details>
<summary>How do cache, link speed and stripe width affect the result?</summary>

The four-peer repair in the last row reached 325.15 GB/s of stripe goodput with warm data. With cold data it had the fastest CPU time here, but transferring four shards on a 25 GbE link costs more than transferring Flat64's 859 sectors.

For 256 KiB shards on one thread, profile `311` at `(20, 2, 3)` encoded at 68.66 GB/s warm and 25.65 GB/s cold. Profile `312` at `(21, 3, 3)` reached 64.77 and 23.64 GB/s respectively.

![Modeled network rebuild rates and measured scaling across stripe widths](docs/charts/lynx_r6_network_and_multigeom.png)

See the [benchmark guide](docs/BENCHMARKS.md) for the full comparisons, including [Clay101](docs/charts/lynx_clay101_vs_competitors.png), [wide stripes](docs/charts/lynx_wide64_vs_rs.png), [local repair](docs/charts/lynx_lrc_performance.png) and [CPU backends](docs/charts/lynx_isa_scaling.png).

</details>

## Where should I start?

- **Integrating Lynx?** [Read the API guide](docs/USAGE.md) or try [Python](bindings/python/README.md), [Rust](bindings/rust/README.md), [Go](bindings/go/README.md) or [WebAssembly](bindings/wasm/lynx.d.ts). See also [SwiftPM](Package.swift), [iOS](scripts/build_ios_xcframework.sh) and [Android](scripts/build_android.sh).
- **Curious about the algorithms?** [Recover bytes by hand](codec_details.md), then see [how SIMD executes the same equations](simd_details.md).
- **Checking a guarantee?** Start with the [five-minute math guide](math.md), browse the [derivations](math_details.md) or inspect the [26 Lean theorems](proofs/transposed_parity_mds/README.md).
- **Measuring your workload?** See the [results tables](docs/benchmark_tables.md) and [benchmark harness](bench/README.md).

## Credits and license

Christopher A. Taylor created Lynx. Thanks to Jeff Reid for the augmented self-reciprocal Reed–Solomon generator and paired-vector table sharing. AI research tools, including Google Gemini and OpenAI models, assisted with algorithm exploration, proof search and benchmarking.

The codec uses [BSD-3-Clause](License.md). The Lean proof project has its own [Apache-2.0 license](proofs/transposed_parity_mds/LICENSE).

[Patent grant and non-assertion pledge](PATENTS.md)

[Technical whitepaper](docs/papers/01_block_tower_storage_fec.pdf) · [LaTeX source](docs/papers/01_block_tower_storage_fec.tex) · [TDCommons](https://www.tdcommons.org/dpubs_series/14269) · [Zenodo](https://doi.org/10.5281/zenodo.25497474) · [Delta Addendum](https://doi.org/10.5281/zenodo.25765389) ([TDCommons #14576](https://www.tdcommons.org/dpubs_series/14576))
