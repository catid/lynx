# <img src="docs/logo.svg" alt="Lynx logo" width="56" height="56" align="absmiddle"> Lynx

**Read 65% less data to rebuild a failed drive.** For ten data shards and six parities, Lynx Shared16 reads 3.5 shards to rebuild one. A conventional Reed–Solomon repair reads ten.

With 1 MiB shards, twelve helpers send 256 KiB each and one sends 512 KiB. Lynx tells you which ranges to fetch. You can still recover **any six losses** in the stripe.

![Cold CPU goodput and sectors read for 10+6 stripes compared with ISA-L and Cheetah](docs/charts/lynx_r6_shootout.png)

## Why Lynx?

- **Balance the load.** Shared16 reads the same amount for a missing data or parity shard.
- **Favor data repair.** Flat64 rebuilt data node 0 at **2.99×** ISA-L's stripe goodput on one Threadripper 9980X core with 1 MiB shards and cold buffers. Parity repair reads all ten data shards.
- **Keep traffic local.** Local reconstruction codes can recover one loss within its group. Multiple losses in a group draw on global parity.
- **Control memory.** Reuse a plan, schedule and aligned workspace for allocation-free repairs.
- **Use it commercially.** The BSD-3-Clause codec comes with the author’s [royalty-free patent grant](PATENTS.md).

![Local XOR repairs a missing member while the other group stays idle](docs/charts/lynx_cluster_demo.gif)

[Quick start](#quick-start) · [Integration guides](#integrate-and-learn-more) · [PurrFEC](https://purrfec.com)

## Quick start

[Try it in your browser](https://purrfec.com/demo/) or build the native example below. The CPU codec needs no third-party libraries.

Build from the repository root with CMake 3.22 or later, a C11 compiler and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The example below encodes a `10+6` stripe, takes node 0 offline and checks every recovered byte. With 64 KiB shards the 3½-shard repair takes **56 sectors of 4 KiB**.

<details>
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

The C11 API and C++20 wrappers support caller-owned memory and synchronous parallel execution. Reuse the plan, schedule and aligned workspace to keep allocations out of the data path. Optional [SHA-256 verification](docs/USAGE.md#how-do-i-check-the-bytes) checks trusted helper and target digests before publishing a repair.

## Integrate and learn more

| Guide | What it covers |
| --- | --- |
| [Usage](docs/USAGE.md) | C11 and C++20, helper costs, mobile and WebAssembly |
| [Python](bindings/python/README.md) · [Rust](bindings/rust/README.md) · [Go](bindings/go/README.md) | Binding examples and installation |
| [Benchmarks](docs/BENCHMARKS.md) | Throughput, memory and test conditions |
| [SIMD](simd_details.md) | x86-64 SIMD, Arm NEON, optional Linux SVE2 and WebAssembly Relaxed SIMD |
| [Math](math.md) | 26 Lean 4 theorems on coding and layout |

## Credits and license

Christopher A. Taylor created Lynx. Thanks to Jeff Reid for the augmented self-reciprocal Reed–Solomon generator and paired-vector table sharing. AI research tools, including Google Gemini and OpenAI models, assisted with algorithm exploration, proof search and benchmarking.

The codec uses [BSD-3-Clause](License.md). The Lean proof project has its own [Apache-2.0 license](proofs/transposed_parity_mds/LICENSE).
