# How Lynx runs the same code on different CPUs

[SIMD architecture](#simd-architecture-and-kernel-design) · [One pass](#1-what-fits-in-one-pass) · [Multiplication](#2-how-do-you-multiply-64-bytes-at-once) · [Layout](#3-what-should-be-next-to-what) · [Dispatch](#4-which-instructions-will-my-plan-use) · [Threads](#5-what-can-run-in-parallel) · [Measurement](#6-how-do-i-check-the-result)

## SIMD architecture and kernel design

Lynx maps every erasure-coding profile onto **horizontal within-shard vector strips** (`64` consecutive bytes of one shard per `512b` register, `32 B` on AVX2, `16 B` on SSSE3/NEON/WASM128, with zero cross-drive scatter/gather) across 10 per-TU-isolated kernel tables (`AVX512_GFNI`, `AVX512`, `AVX2_GFNI`, `AVX2`, `SSSE3`, `NEON+SHA3`, `NEON+PMULL`, baseline `NEON`, `WASM_SIMD128`, `SCALAR`), operating inside `64 B`-aligned caller workspaces with zero hot-path heap allocations, `-fno-lto` ISA boundary preservation, and zero vector-register stack spills ([kernels_dispatch.cpp](src/kernels/kernels_dispatch.cpp), [lynx_cpu.cpp](src/core/lynx_cpu.cpp)):

| Kernel Subsystem | Register-Resident Vector Design | Memory-Hierarchy & Alignment Engineering | Source Anchor |
| --- | --- | --- | --- |
| **Single-load multi-output LRC & rectangular matrix tiles** | Loads each `64 B` data vector **once**, accumulates it into its group's local `GF(2)` parity register (flushed & recycled at each group boundary), and multiplies-accumulates simultaneously into `2–4` live global parity accumulators (`avx512_gfni_lrc_12_2_2_1pass`, `4 × {2,3,4}` rectangular GFNI tiles using `VPTERNLOGD` `0x96` 3-way XOR, or `xor_multi_region` on `1`-loss local repair) | Cuts input DRAM/L1 read traffic by `3×–4×` versus row-by-row dot products while sizing tile heights below architectural vector-register spill limits | [lrc_active.cpp](src/profiles/lrc/lrc_active.cpp), [kernels_avx512_gfni.cpp](src/kernels/kernels_avx512_gfni.cpp), [kernels_avx2_gfni.cpp](src/kernels/kernels_avx2_gfni.cpp) |
| **Constant-weight `GF(2⁸)` (`0x11D`) & `3`-multiply Karatsuba `GF(2¹⁶)`** | **GFNI:** `1` `vgf2p8affineqb(..., 0)` applying the compile-time-verified `8 × 8` `0x11D` linear bit matrix (`uint64_t`) across `32` or `64` bytes (avoiding `vgf2p8mulb`'s `0x11B` polynomial mismatch). **Non-GFNI:** `2` compile-time `16 B` split-nibble lookups (`pshufb` / `vpshufb` / `vqtbl1q_u8` / `i8x16.swizzle`) + XOR (`EOR3` on `NEON+SHA3`). **`GF(2¹⁶)` (`z² = z + 0x20`):** `3`-product Karatsuba over `64 B` low + `64 B` high deinterleaved (or pre-split `128 B` R6) planes | Zero payload padding past declared shard lengths via masked/narrow tail cleanups; byte-subfield weights (`b = 0`) act on low and high planes directly without cross-plane mixing | [kernels_dispatch.cpp](src/kernels/kernels_dispatch.cpp), [clay_r6_kernels.hpp](src/profiles/clay_r6/clay_r6_kernels.hpp), [kernels_neon.cpp](src/kernels/kernels_neon.cpp), [kernels_wasm_simd128.cpp](src/kernels/kernels_wasm_simd128.cpp) |
| **Paired/feedback `R6` outer encoders (`105` & `106`)** | At `k = 10`, pairs adjacent inputs to compute all `6` parity planes in `20` constant vector products; for `k > 10`, runs a `5`-stage vector feedback shift-register + `1` polynomial accumulator where symmetric coefficients update `4` stages from `2` products | Tiles `R6` encoding at `≤ 4 KiB/plane` in L1/L2, uses non-temporal streaming stores on large aligned `Flat64` writes, and shifts serial `Clay101` parity scratch by `512 B` to break `4 KiB` cache-set aliasing | [clay_r6_engine.cpp](src/profiles/clay_r6/clay_r6_engine.cpp), [clay_r6_kernels_avx512_gfni.cpp](src/profiles/clay_r6/clay_r6_kernels_avx512_gfni.cpp), [clay_engine.cpp](src/profiles/clay/clay_engine.cpp) |
| **Transposed `4 KiB` symbol tiles for `Flat-T16` (`230`)** | Deinterleaves `256` consecutive `16 B` symbols (`4 KiB`) into `16` planar `256 B` streams, executes coupled horizontal-plane and vertical-group equations across identical byte offsets in vector registers, and re-interleaves to storage order | Aligns logical planes (`64 KiB` at `1 MiB` shards) directly to `4 KiB` physical disk sectors while partitioning independent byte offsets across `lynx_exec_t` worker pools with zero cross-thread write contention | [cyclic_simd_t16.cpp](src/profiles/cyclic/cyclic_simd_t16.cpp), [lynx.hpp](include/lynx/lynx.hpp) |

*The sections below trace these vector kernels step by step starting from a `(12, 2, 2)` LRC stripe; skip them if the summary above is already clear.*

---

## 1. What fits in one pass?

Try profile `300` with `(12, 2, 2)` and 64-byte shards. Number the data shards 0 through 11 and store the low byte of `i + 1 + 16·j` at byte offset `j` of shard `i`. The table shows the first two offsets in hex.

| Shards | Offset 0 | Offset 1 |
| --- | --- | --- |
| Data 0–5 | `01 02 03 04 05 06` | `11 12 13 14 15 16` |
| Data 6–11 | `07 08 09 0a 0b 0c` | `17 18 19 1a 1b 1c` |
| Local 0, 1 | `07 0b` | `07 0b` |
| Global 0, 1 | `65 05` | `23 26` |

Check the first local byte by hand. `01 ⊕ 02 ⊕ 03` is zero and `04 ⊕ 05 ⊕ 06` is `07`. At the next offset all six inputs flip the bit with mask `10`, so the flips cancel in local parity even as the weighted global sums change.

A 512-bit vector holds 64 consecutive bytes from **one** shard. Position 0 in the vector holds that shard's byte at offset 0, position 1 its byte at offset 1, and so on. The vector never has to gather one byte from each of 64 drives.

### Where do the four answers go?

The [LRC encoder](src/profiles/lrc/lrc_active.cpp) can select a [specialized AVX-512+GFNI loop](src/kernels/kernels_avx512_gfni.cpp) called `avx512_gfni_lrc_12_2_2_1pass`. Imagine three running sums, each 64 bytes wide.

```text
global0 = global1 = zero
for each local group
    local = zero
    for each data shard i in this group
        x = next 64 bytes from shard i at the common offset
        local   = local   ⊕ x
        global0 = global0 ⊕ weight[0,i] · x
        global1 = global1 ⊕ weight[1,i] · x
    store local
store global0 and global1
```

After the first six loads, store the first local result and reuse its register. Keep both globals live across the group boundary. In total that's **12 input vectors and 4 output vectors** for this piece of the stripe, excluding coefficients.

Three separate passes for local parity and the two globals would visit each input three times. Cache hits can make the second visit cheap, but they still consume load capacity.

Fusing the sums saves those visits. Trying to keep too many sums live can spill registers to the stack, so Lynx selects the loop by field, shape, length and CPU.

<details>
<summary>What if the matrix has a different shape?</summary>

The general matrix kernels break a large matrix into smaller rectangles. For example, [AVX2+GFNI](src/kernels/kernels_avx2_gfni.cpp) has a two-output, four-input loop. The [AVX-512+GFNI](src/kernels/kernels_avx512_gfni.cpp) four-input loop handles two, three or four output rows.

Load an input once and apply a different coefficient for each output. The first rectangle can initialize its outputs, and later rectangles XOR in their contributions. On AVX-512 the ternary logic instruction with truth table `0x96` XORs an accumulator and two products at once.

A one-loss local repair has no global sums to compute. The [prepared repair path](src/api/lynx_api.cpp) can call `xor_multi_region` directly and skip multiplication altogether.

</details>

## 2. How do you multiply 64 bytes at once?

Take a single multiplication in Lynx's byte field, `02 · ab`. Multiplication by `02` shifts left and reduces by the polynomial `0x11D` if the high bit was set.

```text
ab shifted left  = 156
156 ⊕ 11d        = 04b
```

Two useful observations turn that rule into fast vector code. The weights stay constant over many offsets. And multiplying an XOR is the same as XORing the two products.

### Two tiny tables

Split `ab` into `a0 ⊕ 0b`. The two products are `5d` and `16`, and `5d ⊕ 16 = 4b`. Each half has only 16 possible inputs.

For every weight, Lynx [builds two tables at compile time](src/kernels/kernels_dispatch.cpp). One maps the low four bits, the other the high four. The kernel extracts the two indices for each byte, looks them up in parallel and XORs the results.

| Kernel | Bytes per vector | How it looks up the products |
| --- | ---: | --- |
| [SSSE3](src/kernels/kernels_ssse3.cpp) | 16 | `pshufb` selects a byte from a 16-byte table |
| [AVX2](src/kernels/kernels_avx2.cpp) | 32 | Repeat the table in both 128-bit lanes |
| [AVX-512](src/kernels/kernels_avx512.cpp) | 64 | Repeat the table in four lanes |
| [AArch64 NEON](src/kernels/kernels_neon.cpp) | 16 | `vqtbl1q_u8` looks up each index |
| [WebAssembly SIMD128](src/kernels/kernels_wasm_simd128.cpp) | 16 | `i8x16.swizzle` selects the entries |

The [scalar kernel](src/kernels/kernels_scalar.cpp) uses the same table values. Vector tails use smaller operations, masked loads and stores, or scalar cleanup according to the kernel. No padding past the declared payload is needed.

### One binary matrix

For a fixed weight, each output bit is the XOR of a known subset of input bits. Write those eight subsets as eight masks. The resulting **8 × 8 bit matrix fits in one 64-bit word**.

GFNI (Galois Field New Instructions) can apply this matrix to each byte in a vector. Lynx broadcasts the packed word, then uses `vgf2p8affineqb` with an additive constant of zero. The [256-bit](src/kernels/kernels_avx2_gfni.cpp) and [512-bit](src/kernels/kernels_avx512_gfni.cpp) implementations process 32 or 64 bytes per instruction.

<details>
<summary>Why use an affine instruction for a field product?</summary>

GFNI's byte multiply uses the `0x11B` polynomial. Lynx's byte coefficients use `0x11D`. The affine instruction lets Lynx specify the exact linear map for its own representation.

For each column of the matrix, multiply the weight `c` by the corresponding byte in `01 02 04 08 10 20 40 80`. Pack the rows in the instruction's bit order. The [dispatcher](src/kernels/kernels_dispatch.cpp) checks two examples at compile time.

| Weight | Packed matrix |
| --- | --- |
| `01` | `0x0102040810204080` |
| `02` | `0x8001828488102040` |

A matrix here transforms the **bits of one byte**. The much larger coding matrix combines **different shards**. Each coefficient in the coding matrix can select one of these small bit matrices.

</details>

<details>
<summary>How does a two-byte field use byte instructions?</summary>

In the quadratic extension with `z² = z + 20` (hex), write the input as `x₀ + x₁·z` and the weight as `a + b·z`. Separate the low and high bytes into vectors. Compute three byte-field products, reusing the product `a·x₀`.

```text
p = a · x₀
q = (20 · b) · x₁
r = (a ⊕ b) · (x₀ ⊕ x₁)

low byte  = p ⊕ q
high byte = p ⊕ r
```

The [general AVX-512+GFNI kernel](src/kernels/kernels_avx512_gfni.cpp) deinterleaves 128 input bytes into 64 low and 64 high bytes, applies the three maps, then interleaves the results. When `b` is zero, one byte weight works on both halves.

In the [two-byte R6 kernels](src/profiles/clay_r6/clay_r6_kernels.hpp), each 128-byte block already holds 64 low bytes followed by the 64 matching high bytes. A 512-bit kernel can get the two vectors with two loads. Use the [field constant for that component](docs/math/06-clay-r6-exact-mds.md#how-does-one-parity-plane-reveal-all-the-data-planes) in place of `20` in the calculation above.

</details>

## 3. What should be next to what?

The disk wants long consecutive reads. The CPU wants consecutive bytes that use the same instructions. A **plane** serves both when the same parity equation applies across a range.

For [Shared16 at 10+6](codec_details.md#count-the-reads-on-a-106-stripe), divide each 1 MiB shard into 16 planes. A 64 KiB plane holds sixteen 4 KiB sectors, each containing 64 vectors of 64 bytes. On an aligned device, the repair of node 0 fetches 56 planes in 896 sectors.

| Unit | Who chooses it? | What does it control? |
| --- | --- | --- |
| Plane | Code and layout | Which parts of which shards can solve a loss |
| Sector | Device and I/O policy | How many bytes a physical read fetches |
| Strip or tile | Engine and operation | How much of the work is live at once |
| Vector | CPU backend | How many bytes one instruction handles |

**Check the plane size before assuming sector alignment.** With 32 KiB Shared16 shards each plane is only 2 KiB. The actual sector count depends on which neighboring planes share a sector. Use `lynx_schedule_info` to price your requests.

### What stays in cache?

- **Clay101.** The [encoder](src/profiles/clay/clay_engine.cpp) keeps strips of parity and scratch for coupled planes. With four-way groups and strips of at least 1,024 bytes, its serial path shifts the parity buffer by 512 bytes. That reduces competition for the same cache sets when input shards start on 4 KiB boundaries.
- **Shared16 with six parities.** The [R6 engine](src/profiles/clay_r6/clay_r6_engine.cpp) tiles encoding in up to 4 KiB per plane. Its `10+6` kernels can exploit repeated coefficients across six outputs.
- **Flat64.** The encoder processes the six-plane and four-plane components separately. [Selected large writes](src/profiles/clay_r6/clay_r6_kernels_avx512_gfni.cpp) use streaming stores when the destination and length permit them.
- **Flat-T16.** The [wide engine](src/profiles/cyclic/cyclic_simd_t16.cpp) can process 256 consecutive 16-byte symbols per repair tile. A transpose turns those 4 KiB into 16 streams of 256 bytes each. A kernel can work on the same byte position across many symbols, then interleave the answer again for storage.
- **Local codes.** [Strip sizes](src/profiles/lrc/lrc_active.cpp) depend on the number of inputs and the field. For example, the byte-field encoder selects a 32 KiB strip for up to 12 data shards and 16 KiB for 13–32. A specialized fused loop can process the entire range directly.

<details>
<summary>Which loop builds six parity shards?</summary>

At ten inputs the [outer transform](docs/math/06-clay-r6-exact-mds.md#what-makes-ten-inputs-special) can compute six answers with 20 constant products by grouping adjacent inputs in pairs. A SIMD instruction applies one of those products to a whole vector. The same pairing works at every offset.

With more than ten inputs the [R6 encoder](src/profiles/clay_r6/clay_r6_engine.cpp) can use a feedback register. Five running vectors produce five parity rows and a sixth accumulates a polynomial evaluation. The symmetric coefficients let two products update four stages.

The [R6 dispatcher](src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp) supplies this loop for scalar, AVX2+GFNI, both AVX-512 backends, NEON and WebAssembly SIMD128. On SSSE3 and plain AVX2 the encoder multiplies by the corresponding generator matrix. Both paths produce the same parity bytes.

</details>

<details>
<summary>Why are several different things aligned to 64 bytes?</summary>

**Data.** Nonempty plan, schedule and workspace arenas require `LYNX_ALIGNMENT` (64 bytes). Many payload loops accept unaligned inputs, though aligning them can avoid split accesses on machines with 64-byte cache lines. A direct-I/O request must also meet the device's own alignment rules.

**Instructions.** [R6 build rules](cmake/track_clay_r6.cmake) test for `-falign-loops=64` on native GCC and Clang and apply it to selected R6 files. [Clay101](cmake/track_clay.cmake) requests `-falign-functions=64` for its AVX2+GFNI file on supported compilers. These flags only affect the placement of instructions in the executable.

</details>

## 4. Which instructions will my plan use?

`LYNX_ISA_AUTO` asks Lynx to pick a compiled backend supported by the host. Use `lynx_detected_isa()` for the automatic choice or `lynx_plan_info` for an individual plan. An unavailable explicit backend gives `LYNX_PLATFORM_UNSUPPORTED`.

| Host | Public choices in preference order, before scalar |
| --- | --- |
| x86-64 | `AVX512_GFNI`, `AVX512`, `AVX2_GFNI`, `AVX2`, `SSSE3` |
| AArch64 | `NEON` |
| WebAssembly | `WASM_SIMD128` in a SIMD build |

Add the prefix `LYNX_ISA_` to each name. With `SCALAR` there are eight concrete public choices.

The [kernel dispatcher](src/kernels/kernels_dispatch.cpp) has ten general tables across all targets because NEON also has private [PMULL](src/kernels/kernels_arm_pmull.cpp) and [SHA3](src/kernels/kernels_arm_sha3.cpp) variants. The SHA3 variant gets first preference and can use `EOR3` for a three-way XOR. On Linux AArch64, `-DLYNX_SVE2=ON` (off by default) compiles an optional [SVE2 leaf](src/lynx_sve2.cpp) gated at runtime on `AT_HWCAP` and `AT_HWCAP2` (`SVE2`, `SHA3`, `SVEAES`, `SVEPMULL` and `SVEBITPERM`).

Reopen a stripe written on x86 with the same [64-byte descriptor](codec_details.md#7-what-do-i-save-with-the-stripe) on Arm. The code and field are unchanged. Only the implementation is chosen again.

<details>
<summary>What prevents an unsupported instruction from running?</summary>

[CPU detection](src/core/lynx_cpu.cpp) checks both the compiled set and the hardware. On x86 the OS must enable saving the vector state. The detector checks `XCR0` masks `0x06` for YMM and `0xE6` for ZMM state as well as the CPUID features.

For example, the AVX-512 tier requires F, BW, VL and DQ as well as its prerequisite features. The GFNI tier also checks GFNI, PCLMUL and VPCLMULQDQ.

Arm uses [feature bits](src/core/arm_hwcap.hpp) from platform probes. Digest code [selects SHA instructions and parallel hash lanes](src/integrity/lynx_sha256.cpp) separately from the parity kernels.

[CMake](CMakeLists.txt) sets instruction flags per source file. Keep global `-march=native` and global AVX flags out of portable builds.

GCC and Clang builds use `-fno-lto` to keep the compiler from inlining a specialized routine into the baseline path. Profile-guided optimization is off by default.

On WebAssembly the runtime must accept the instructions in the module before dispatch can run. For engines without SIMD support build with `-DLYNX_WASM_SIMD128=OFF`. Relaxed SIMD for masked nibble lookups is opt-in with `LYNX_WASM_RELAXED_SIMD` (or `WASM_RELAXED_SIMD=ON` in `scripts/build_wasm.sh`, paired with `loadLynxWasmAuto`).

</details>

## 5. What can run in parallel?

Split the work at independent offsets. Eight workers repairing a local XOR over 1 MiB can each own 128 KiB of the output. Each reads the corresponding interval of the helpers, so no two workers need to update the same byte.

A coupled code may need several planes at once. The engine chooses the task boundaries and can request fewer workers than the allowed maximum. A small repair can stay serial.

### Can I use my own thread pool?

Supply `parallel_for` and `ctx` in [`lynx_exec_t`](include/lynx/lynx.h). The callback receives a task and a count, which can refer to tiles or jobs. Cover `[0, count)` exactly once with nonoverlapping ranges and finish all work before returning.

Worker IDs select private scratch. Use IDs in `[0, workers)`, never concurrently reuse an ID, retain no task arguments, and keep exceptions inside the callback. With no callback set `workers = 1`.

The [C++ wrapper](include/lynx/lynx.hpp) also offers `lynx::ParallelExecutor`. On native platforms `create(8, pool)` starts seven persistent workers and the caller participates as worker 0.

With a supplied callback it uses your executor. A WebAssembly build without atomics cannot create its own multi-worker pool.

<details>
<summary>How do I run the Quick Start on eight workers?</summary>

In the [C++ example](README.md#quick-start), before the first requirements query, create the pool once.

```cpp
lynx::ParallelExecutor pool;
check(lynx::ParallelExecutor::create(8, pool));
```

Use `pool.workers()` in place of the worker count `1` in **both** calls to `lynx::requirements`. Replace both occurrences of `lynx::exec(ws.borrow())` with `pool.exec(ws.borrow())`. Keep the pool and workspace alive until the calls return.

</details>

### Where do allocations happen?

Create plans, prepare schedules, initialize workers and allocate the buffers **before** starting the timed work. [Size the workspace](docs/USAGE.md#how-do-i-size-memory) for the operation, schedule, worker count and descriptor count. A workspace can be reused after a synchronous call finishes.

With those resources in place, encode, repair and verification use the supplied memory and bounded stack scratch. For concurrent calls give each its own workspace, outputs and executor. Account separately for any allocations made by your application, language binding or thread pool.

## 6. How do I check the result?

In the [9980X measurements](docs/benchmark_tables.md#how-fast-are-encode-and-recovery), warm `(12,2,2)` encode on profile `300` at 256 KiB reached 3.44 GB/s scalar, 64.18 on AVX2+GFNI and 122.84 on AVX-512+GFNI. With cold inputs, memory traffic can matter more than the number of arithmetic instructions.

For [cold data repair at 10+6](docs/BENCHMARKS.md#when-do-eight-threads-help), Flat64 went from 42.55 to 50.57 stripe GB/s at 32 KiB and from 56.56 to 282.52 at 1 MiB as the worker count rose from one to eight. Measure at the shard sizes and concurrency your service actually uses.

To check a Linux x86-64 build, run the [kernel comparisons](tests/test_a1_kernels.cpp) as part of CTest and inspect the generated code with the [ISA audit](tests/audit_isa.py).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
python3 -B tests/audit_isa.py --build-dir build --hooks-off --require-shared --check-linked-elfs
```

The audit checks instruction boundaries, hot-loop register spills on the supported target and the shared library's 40 C exports. For application-level validation, compare parity and repaired bytes against a scalar plan opened from the same wire descriptor.
