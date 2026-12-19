# Lynx Unified ARM64 (`arm/gemini` + `arm/macbook`) Engineering, Benchmark & Integration Report

## 1. Integration Checklist & Carbon Merge-Ready Verdict

### Two-Layer Branch Layout (`origin/main` Fast-Forward Ready)
This `arm/gemini` branch is packaged in a strict two-layer layout directly over `origin/main` (`0c17c72aee3577221a5916189ffb46e8c02720a5`) so an integration swarm can merge `arm/gemini~1` cleanly into `main` without carrying handoff markdown files:

- **Base `origin/main`:** `0c17c72aee3577221a5916189ffb46e8c02720a5`
- **Layer 1 — Pure Code, Tests & Tooling (`main..arm/gemini~1` == `arm64-opt`, `0` handoff `.md` files, `40 files changed, +1752/-831`):**
  1. `df9e8c1d8ac8abe8528f08c2beee3008d8b7c06c` — `Accelerate AArch64 codecs with isolated SHA2 and SHA3 leaves` (`33 files changed, +1358/-696`)
  2. `ba63f0f229e94fe31bc92b41f012a9c97f5f279f` (`arm/gemini~1 == arm64-opt`) — `Specialize ARM64 partial tiles and integrate Darwin dispatch and ISA audits` (`17 files changed, +429/-170`)
- **Layer 2 — Consolidated Handoff Report (`arm/gemini` tip commit):**
  - Adds **only** `ARM_GEMINI_REPORT.md` (`git diff --name-status arm/gemini~1..arm/gemini` is `A ARM_GEMINI_REPORT.md`), consolidating all findings, benchmarks, caveats, and x86-64 cross-port items from both `arm/gemini` (Linux ARM64 Neoverse-V2) and `origin/arm/macbook` (`b5ed39e9c6d03f088d4fd744633e1517d0017647` code + `c08521f` `ARM_MACBOOK_FEEDBACK.md`, Apple M5 Max & M4 Max).
  - **To land on `main`:** Fast-forward or cherry-pick `0c17c72aee3577221a5916189ffb46e8c02720a5..ba63f0f229e94fe31bc92b41f012a9c97f5f279f` (`arm/gemini~1`), dropping this tip documentation commit.

### Attribution & Cross-Model Audit
- **Linux ARM64 (`gemini2` Neoverse-V2, 64 KiB page size) & Unification Engineering:** `astra-6.3` (`gpt-6.3-astra`, `codex` CLI, high reasoning effort) driven and diff-audited with final architectural calls by `@lynx` (Carbon), independently audited and benchmark-verified by `@verifier-g2` (Carbon).
- **Apple Silicon (`arm/macbook`, M5 Max & M4 Max) Engineering Integrated:** Commit `b5ed39e9c6d03f088d4fd744633e1517d0017647` and dual-host benchmark findings (`ARM_MACBOOK_FEEDBACK.md`).

### Pre-Integration Verification Checklist (`ba63f0f229e94fe31bc92b41f012a9c97f5f279f`)
- [x] **GCC 13.3.0 Release CTest (`aarch64-linux-gnu`, 64 KiB pages):** `31/31 PASS` (including 7 `*_base_neon` `-Wl,--wrap=getauxval` hardware-masked ARMv8.0-A fallback binaries).
- [x] **Clang 18.1.3 Release CTest (`aarch64-linux-gnu`, 64 KiB pages):** `31/31 PASS`.
- [x] **GCC 13.3.0 ASan + UBSan (`-fsanitize=address,undefined -fno-sanitize-recover=all`):** `24/24 PASS` (`17/17` core tests with benchmarks disabled; `0` alignment, bounds, lifetime, or shift UB; `0` leaks).
- [x] **Language Bindings & Standalone Builders (`32` TUs with `ARM_SHA2` + `ARM_SHA3` + `-O3` SIMD leaves):** Python `13/13 PASS` (both CMake `liblynx.so` and standalone `bindings/python/build_native.py` producing `48` `SHA256H` + `1,351` `EOR3` instructions); Go `bindings/go/build_native.sh` `32/32` TUs compiled cleanly; Rust `bindings/rust/lynx-sys/build.rs` updated in lockstep (`10/10` Rust & `11/11` Go tests previously verified on macOS M5 Max).
- [x] **Unified ELF + Mach-O ISA, Spill & ABI Audit (`tests/audit_isa.py`):**
  - `--self-test` (`EM_X86_64` ELF, `EM_AARCH64` ELF, `CPU_TYPE_ARM64` Mach-O, fail-closed Intel Mach-O rejection, CFG-dominator Q-register spill detector): `PASS`.
  - GCC Release (`483,200` disassembled instructions) & Clang Release (`490,654` disassembled instructions) with `--hooks-off --require-shared --check-linked-elfs`: `0` baseline/scalar FP or SIMD leaks, `0` `ARM_SHA2`/`ARM_SHA3` leaks into portable `NEON`, **`0` hot-loop Q-register stack spills at both `-O2` and `-O3`**, `47/47` versioned `@@LYNX_1.0` C11 ABI exports, byte-identical static archive objects, `0` hot-path allocator imports outside `lynx_alloc.cpp.o`.
  - Freestanding `clang++ -target arm64-apple-macos11` Mach-O cross-compile audit across all `9` baseline/scalar/NEON/`ARM_SHA2`/`ARM_SHA3` TUs at `-O2` and `-O3`: `0` ISA leaks and `0` Q-register spills.
- [x] **Spec-Anchor Stack & Workspace Ceiling (`AGENTS.md` $`\le 12{,}288`$ B):**
  - Worst-case static hot call-chain stack depth reduced from **`51,680 B` (`main`) / `~44.4–53.2 KiB` (`arm/macbook`) to `12,096 B` (GCC) and `12,112 B` (Clang)** ($`\le 12{,}288`$ B).
  - Live dynamic stack high-water mark across `1T`, callback, and `63T` worker threads: **`9,648 B` (GCC) / `9,528 B` (Clang)**.
  - Matched Axis-5 memory audit across `2,618` observations (`bench_adapter_lynx` + `lynx_bench_mt`): **`+0 B` workspace delta** vs `main`, `hot_alloc_calls = 0`, `hot_vm_calls = 0`.
- [x] **Repo Spec Anchor & Markdown/Math Gates:**
  - `python3 -B scripts/verify_perf_gates.py --self-test` (`236/236`) & `--check-source .`: `PASS` (`0` banned symbols, `0` dead kernel-table slots, `0` protected-file edits).
  - `python3 -B scripts/verify_github_math.py --skip-api README.md docs/BENCHMARKS.md math.md math_details.md docs/math ARM_GEMINI_REPORT.md`: `PASS` (`local_errs=0, gfm_errs=0, mathjax_tex_errs=0`).

### Carbon Merge-Ready Verdict
**MERGE-READY FOR `main` INTEGRATION** (via `0c17c72..ba63f0f`), subject only to the standard repo-wide release gate on the x86-64 benchmark host (`scripts/verify_perf_gates.py` across the pinned 29-scenario Threadripper 9980X matrix + synchronized `README.md`/`docs/BENCHMARKS.md` chart refresh per `AGENTS.md` §1) and a quick native macOS AppleClang 21 `.dylib` runtime smoke/benchmark pass for the newly enabled Darwin `ARM_SHA2` and `ARM_SHA3` leaves. All three `P0 HOLD` blockers noted in `ARM_MACBOOK_FEEDBACK.md` (`33` pre-existing NEON Q-register loop spills, `~44.4–53.2 KiB` multi-frame call-chain stack depth, and CMake's trailing `-O2` SIMD override) are **resolved** in `ba63f0f229e94fe31bc92b41f012a9c97f5f279f`.

---

## 2. Per-Component Merge Decision Table (`arm/macbook` vs Pre-Merge `arm/gemini` -> Unified `arm/gemini~1`)

Carbon reviewed every hunk across `origin/arm/macbook` (`b5ed39e9c6d03f088d4fd744633e1517d0017647`) and pre-merge `arm64-opt` (`df9e8c1d8ac8abe8528f08c2beee3008d8b7c06c`), benchmarking all four revisions (`main`, `arm/macbook`, `pre-merge`, `unified`) head-to-head across `669` cells on `gemini2` before finalizing `ba63f0f229e94fe31bc92b41f012a9c97f5f279f`:

| Subsystem & Files | `arm/macbook` (`b5ed39e`) | Pre-Merge `arm/gemini` (`df9e8c1`) | Carbon Final Call in Unified `ba63f0f` & Rationale |
|---|---|---|---|
| **CMake SIMD `-O3` & Darwin/Linux Feature Leaves**<br>`CMakeLists.txt`, `cmake/kernels.cmake`, `cmake/track_a_integrity.cmake`, `cmake/track_b_clay_r6.cmake` | Portable `NEON` only; compiled at `-O2` due to trailing `LYNX_COMMON_CXX_FLAGS` `-O2` override | Per-TU `$<$<CONFIG:Release>:-O3>` on `NEON`, `ARM_SHA2`, `ARM_SHA3`; Linux-only `ARM_SHA2`/`ARM_SHA3` | **Extended `df9e8c1` to Darwin (`APPLE`)** — Kept per-TU Release `-O3` strictly on ARM64 SIMD leaves (blanket `-O3` on general TUs regressed one `Shared16-R6` cell to `0.83x`), enabled `ARM_SHA2` & `ARM_SHA3` object libraries on macOS `arm64` alongside Linux `aarch64`, and kept `-Wl,--wrap=getauxval` tests Linux-scoped. |
| **Runtime CPU Dispatch**<br>`src/core/lynx_cpu.cpp`, `src/core/lynx_cpu.hpp`, `tests/arm_hwcap.cpp`, `tests/test_a0_cpu.cpp` | Baseline `LYNX_ISA_NEON` (`7`); documented Darwin `sysctl` keys (`hw.optional.AdvSIMD` absent on macOS 26/27) | Linux `getauxval(AT_HWCAP)` probes for `HWCAP_SHA2` & `HWCAP_SHA3` + `arm_hwcap` mask wrapper | **Merged both** — Retained Linux `getauxval(AT_HWCAP)` + 7 masked-HWCAP fallback tests and added affirmative Darwin `sysctlbyname("hw.optional.arm.FEAT_SHA256")` (fallback `"hw.optional.armv8_2_sha256"`) and `sysctlbyname("hw.optional.arm.FEAT_SHA3")` (fallback `"hw.optional.armv8_2_sha3"`) probes requiring value `== 1`, never touching absent `hw.optional.AdvSIMD`. |
| **Standalone Language Builders & Python FFI**<br>`bindings/python/lynx/_ffi.py`, `bindings/python/build_native.py`, `bindings/go/build_native.sh`, `bindings/rust/lynx-sys/build.rs` | `_library_names()` `.dylib`/`.dll`/`.so` discovery in `_ffi.py`; 28-TU `-O2` builders | `.so`-only `_ffi.py`; 28-TU `-O2` standalone builders | **Adopted `b5ed39e` `_ffi.py` + Upgraded all 3 standalone builders** — Adopted cross-platform `_library_names()` and wired all 4 `ARM_SHA2`/`ARM_SHA3` leaf TUs plus per-leaf `-O3` and strict `-march=` flags into Python, Go, and Rust standalone builders on Linux & Darwin ARM64 (`32` TUs total, matching CMake parity). |
| **Hardware `FEAT_SHA2` SHA-256 (`ISA ARM_SHA2`)**<br>`src/integrity/lynx_sha256*.cpp`, `src/wire/lynx_wire.cpp`, `tests/test_a3_integrity.cpp` | Untouched (`19` pre-existing `-O2` Q-register spills in 4-way NEON SHA-256) | `lynx_sha256_arm_sha2.cpp` (`vsha256hq_u32`, `vsha256h2q_u32`, `vsha256su0q_u32`, `vsha256su1q_u32`) + zero-spill NEON `x4` rewrite | **Kept `df9e8c1` & enabled on Darwin** — Delivers **5.12x** single-stream (`1.56 GB/s`) and **4.21x** 4-way (`3.11 GB/s`) SHA-256 with `0` Q-register spills, accelerating `heal_auth_ec` and `repair_single_leaf_vtc` by **3.0x–4.95x**. |
| **Generic $`\mathbb{F}_{2^8}`$, $`\mathbb{F}_{2^{16}}`$ & Multi-Source XOR Kernels**<br>`src/kernels/kernels_neon.cpp`, `src/kernels/kernels_arm_sha3.cpp`, `src/kernels/neon_xor.hpp`, `src/kernels/kernel_table.cpp`, `tests/test_a1_kernels.cpp` | Compile-time `neon_gf8_tile_small<rb,cb>` (`<1..3,2>`, `<1..4,1>`) + 5/6-helper `32 B/iter` `xor_multi_region_neon` | `32 B/iter` unrolling + `ARM_SHA3` `veor3q_u8` (`neon_xor3`) + `4x2` table hoist, runtime partial loops | **Synergistic merge (beats both branches)** — Combined `b5ed39e`'s 7 compile-time `neon_gf8_tile_small<rb,cb>` partial tile specializations (`#pragma GCC unroll 4` keeping split-nibble LUTs in Q registers) with `df9e8c1`'s `32 B/iter` pipeline and `veor3q_u8` ternary accumulate; scheduled paired adjacent loads before stores in `neon_xor_fixed<N>` (`32 B` stride for `N=5,6`, `64 B` for `N=2..4,7,8`) plus an exact `64 B` `N=5` `Flat-T16` compact-verify unroll; added 2-block `64 B/iter` `neon_gf16_row<2>` partial-row $`\mathbb{F}_{2^{16}}`$ accumulation (`+19.4%` single-row GF16, `0` Q-spills); added `5x1..5x3` active-5th-row tests. |
| **Clay & Flagship `10+6` `Clay-R6` Kernels**<br>`src/profiles/clay/clay_kernels_*.cpp`, `src/profiles/clay_r6/clay_r6_kernels_*.cpp`, `tests/clay_r6/test_clay_r6.cpp` | Untouched (`6` `-O3` Q-spills in Clay Q4 noted in feedback) | Fused single-pass `clay_r6_xorsym_20mul_10to6` (`10 -> 6`), hoisted 12-table `32 B/iter` `pair_10in`, `ARM_SHA3` `veor3q_u8` R6 TU, Clay Q4 zero-spill fix | **Kept `df9e8c1` & enabled `ARM_SHA3` on Darwin** — Delivers **1.56x–1.58x** warm / **1.43x** cold `106 FLAT64_R6` encode (`185.8 GB/s` at `24T`) and **1.29x–1.30x** `105 SHARED16_R6` encode with `0` Q-register spills. |
| **API Staging & Hot Call-Chain Stack Arena Migration**<br>`src/api/lynx_api.cpp` | Reused `schedule->info.outputs` in `execute_repair_core`; zero-copy `staged_ptrs`/`out_view->buffers` in `execute_ec_core` (`~44.4 KiB` aggregate chain remained) | Migrated `[LYNX_MAX_NODES]` staging arrays into caller workspace arenas (`<= 12.1 KiB` hot call-chain ceiling, `+0 B` `axis5` workspace) | **Merged both** — Combined `df9e8c1`'s arena-backed `node_array` layout with `b5ed39e`'s direct `schedule->info.outputs` verification and zero-copy view pass-through, eliminating redundant pointer copies while holding aggregate hot stack chains $`\le 12{,}112`$ B. |
| **I/O Coalescer Stack Tightening**<br>`src/io/lynx_io_coalescer.cpp` | Sentinel `node_group_offsets[257]`, reused `node_possible` for `node_h_budget`, `lynx_mask_t` (`32 B`) `node_whole_read` | Untouched | **Adopted `b5ed39e`** — Clean architecture-neutral stack reduction (`-4.3 KiB` across `coalesce_io_ranges` and `optimize_joint_exact`) with zero workspace cost. |
| **Wide Cyclic `Flat-T16` (`230`) Engine, SIMD & Scalar Reference**<br>`src/profiles/cyclic/cyclic_engine.cpp`, `cyclic_simd_internal.hpp`, `cyclic_simd_t16.cpp`, `transpose_flat_t16.cpp` | Bounded `kT16*` target arrays; scalar `t16_encode` on-the-fly `Y` + post-inversion `m_sys` `StripeScratch` reuse (`14` NEON T16 Q-spills remained) | Stricter `kT16K/R/N/Alpha` geometry guard, workspace-carved 10 KiB `RepairGrid`, `NormScratch` tail reuse, zero-spill NEON `cyclic_simd_t16.cpp` + padded `neon_t16_tail` | **Merged both** — Kept `df9e8c1`'s stricter `kT16K` geometry validation, workspace-backed `RepairGrid` (`+0 B` `axis5` growth), and zero-spill NEON `Flat-T16` transforms (`1.28x–1.38x` `230` encode), while adopting `b5ed39e`'s scalar `transpose_flat_t16.cpp` stack reductions (`-52.6 KiB` across scalar reference helpers). |
| **Sum-Rank / Cauchy LRC (`300`/`301`) Scratch**<br>`src/profiles/lrc/lrc_active.cpp`, `lrc_arena.hpp`, `lrc_arena.cpp`, `lrc_ec.cpp` | Untouched | Workspace-backed `ErasureProjector` & search scratch reuse, pointer reuse during global re-encode | **Kept `df9e8c1`** — Essential for keeping LRC `decode_erasures` hot call chains within the $`12{,}288`$ B Spec Anchor at `+0 B` workspace delta. |
| **Cross-Platform ISA, Spill & Linker Auditor**<br>`tests/audit_isa.py` | Thin `arm64` Mach-O (`otool`/`nm`/`xcrun llvm-objdump`) audit, gated on `sys.platform == "darwin"` | Native `EM_AARCH64` ELF + `ARM_SHA2`/`ARM_SHA3` tier rules + CFG-dominator Q-register hot-loop spill audit | **Unified `x86-64` ELF + `AArch64` ELF + `arm64` Mach-O & fixed §6.2 bug** — Detects Mach-O `arm64` via actual binary magic `(0xFEEDFACF, 0x0100000C)` (`MH_MAGIC_64` + `CPU_TYPE_ARM64`) so Intel `x86_64` macOS builds fail closed instead of misrouting; enforces `NEON`/`ARM_SHA2`/`ARM_SHA3` isolation and CFG-dominator Q-register spill checks across both ELF and Mach-O (`--mattr=+sha2,+sha3` + LLVM `.16b`/`.4s` suffix normalization); exercises Darwin syntax & linked ownership in `--self-test`. |

---

## 3. Unified ARM64 Benchmarks (Neoverse-V2 4-Way + Apple Silicon M5/M4 Max)

### 3.1 Linux Neoverse-V2 (`gemini2`) 4-Way Head-to-Head (`main` vs `arm/macbook` vs Pre-Merge vs Unified)

- **Host & Methodology:** `gemini2` — 72-core ARM Neoverse-V2 (`aarch64`), 128-bit AdvSIMD/SVE2, `FEAT_SHA2`, `FEAT_SHA3` (`eor3`/`bcax`), `FEAT_PMULL`, `64 KiB` Linux kernel pages (`nvidia-64k`), `64 KiB` L1D + `1 MiB` L2 per core, `114 MiB` shared L3, GCC `13.3.0` Release (`-fno-lto`, PGO off), pinned strictly to isolated cores `0-23` (`1T` on CPU `0`, `8T` on CPUs `0-7`, `24T` on CPUs `0-23`). Throughput is reported in decimal `GB/s` ($`10^9`$ B/s); adapter latencies are in `us` (lower is faster).

#### Suite-Wide Geometric/Median Ratios Across `669` Timed Cells (`ba63f0f` Unified)
| Benchmark Suite | Cell Count | Unified vs `main` (`0c17c72`) | Unified vs `arm/macbook` (`b5ed39e`) | Unified vs Pre-Merge (`df9e8c1`) | Unified vs `max(ARM)` |
|---|---:|---:|---:|---:|---:|
| **All Timed Suite Cells** | **669** | **`1.163x`** | **`1.152x`** | **`1.001x`** | **`1.000x`** |
| `10+6` & LRC Shootout (`256 KiB` & `1 MiB`, cold & warm) | 104 | **`1.174x`** | **`1.169x`** | `1.003x` | `1.002x` |
| Persistent Worker Pool (`256 KiB`, `1T`/`8T`/`24T`, warm & rotating) | 144 | **`1.135x`** | **`1.130x`** | `0.998x` | `0.997x` |
| Authenticated Pool (`heal_auth_ec` & `repair_single_leaf_vtc`) | 72 | **`4.221x`** | **`4.215x`** | `1.000x` | `0.999x` |
| Public Codec Adapter + `64 KiB` Leaf VTC | 316 | **`1.091x`** | **`1.085x`** | `1.001x` | `1.000x` |
| Direct SIMD & SHA-256 Microkernels (`4 KiB` & `64 KiB`) | 30 | **`1.412x`** | **`1.308x`** | **`1.014x`** | **`1.013x`** |
| Stock Cold-DRAM XOR-Diff Harness (`4 MiB`, `1T`/`8T`/`24T`) | 3 | `0.987x` | `0.994x` | `0.994x` | `0.994x` |

#### Direct SIMD & SHA-256 Microkernels (`1T` Warm, `GB/s`, Higher Is Faster)
| Kernel | Size | `main` (`0c17c72`) | `arm/macbook` (`b5ed39e`) | Pre-Merge (`df9e8c1`) | Unified (`ba63f0f`) | Unified vs `main` | Unified vs `macbook` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sha256_x1` (1-stream SHA-256) | 64 KiB | 0.305 | 0.305 | 1.559 | **1.559** | **5.12x** | **5.12x** |
| `sha256_x4` (4-stream SHA-256) | 64 KiB | 0.740 | 0.740 | 3.113 | **3.113** | **4.21x** | **4.21x** |
| `xor3` (3-helper XOR) | 4 KiB | 41.81 | 41.93 | 63.49 | **67.84** | **1.62x** | **1.62x** |
| `xor4` (4-helper XOR) | 4 KiB | 42.65 | 41.19 | 67.71 | **72.33** | **1.70x** | **1.76x** |
| `xor5` (5-helper XOR) | 4 KiB | 34.34 | 50.03 | 49.55 | **51.85** | **1.51x** | **1.04x** |
| `xor6` (6-helper XOR) | 4 KiB | 28.80 | 39.92 | 38.86 | **40.90** | **1.42x** | **1.02x** |
| `xor7` (7-helper XOR) | 4 KiB | 23.56 | 23.63 | 28.62 | **28.77** | **1.22x** | **1.22x** |
| `gf8_1x8` ($`\mathbb{F}_{2^8}`$ `1x8`) | 4 KiB | 19.25 | 19.30 | 25.34 | **25.41** | **1.32x** | **1.32x** |
| `gf8_2x7` ($`\mathbb{F}_{2^8}`$ `2x7` partial) | 4 KiB | 10.75 | 12.47 | 17.75 | **19.01** | **1.77x** | **1.52x** |
| `gf8_3x7` ($`\mathbb{F}_{2^8}`$ `3x7` partial) | 4 KiB | 7.89 | 8.67 | 13.67 | **14.08** | **1.79x** | **1.62x** |
| `gf8_4x8` ($`\mathbb{F}_{2^8}`$ `4x8` full tile) | 4 KiB | 9.15 | 8.83 | 10.87 | **11.22** | **1.23x** | **1.27x** |
| `gf16_1x16` ($`\mathbb{F}_{2^{16}}`$ `1x16` partial) | 4 KiB | 11.75 | 11.79 | 12.60 | **14.91** | **1.27x** | **1.26x** |
| `gf16_1x32` ($`\mathbb{F}_{2^{16}}`$ `1x32` partial) | 4 KiB | 11.76 | 11.77 | 12.75 | **15.22** | **1.29x** | **1.29x** |
| `gf16_4x32` ($`\mathbb{F}_{2^{16}}`$ `4x32` full tile) | 4 KiB | 3.81 | 3.83 | 4.13 | **4.09** | **1.07x** | **1.07x** |

#### `1 MiB` Shard `10+6` & LRC `10+2+4` Shootout (`1T`, `GB/s`, Higher Is Faster)
| Profile & Geometry | Cache | Operation | `main` (`0c17c72`) | `arm/macbook` (`b5ed39e`) | Pre-Merge (`df9e8c1`) | Unified (`ba63f0f`) | Unified vs `main` | Unified vs `macbook` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `106` `FLAT64_R6` `10+6` | cold | `encode` | 4.02 | 4.11 | 5.76 | **5.74** | **1.43x** | **1.40x** |
| `106` `FLAT64_R6` `10+6` | warm | `encode` | 5.40 | 5.43 | 8.51 | **8.54** | **1.58x** | **1.57x** |
| `106` `FLAT64_R6` `10+6` | cold | `repair_1loss_data` | 18.13 | 18.29 | 24.67 | **24.84** | **1.37x** | **1.36x** |
| `106` `FLAT64_R6` `10+6` | warm | `repair_1loss_data` | 25.94 | 25.88 | 37.27 | **37.38** | **1.44x** | **1.44x** |
| `106` `FLAT64_R6` `10+6` | warm | `repair_2loss` | 10.97 | 10.96 | 14.82 | **14.81** | **1.35x** | **1.35x** |
| `105` `SHARED16_R6` `10+6` | cold | `encode` | 4.01 | 4.01 | 4.47 | **4.46** | **1.11x** | **1.11x** |
| `105` `SHARED16_R6` `10+6` | warm | `encode` | 5.47 | 5.55 | 6.96 | **7.10** | **1.30x** | **1.28x** |
| `105` `SHARED16_R6` `10+6` | warm | `repair_2loss` | 16.05 | 16.09 | 18.92 | **18.89** | **1.18x** | **1.17x** |
| `300` `Sum-Rank LRC` `10+2+4` | cold | `decode_5loss` | 3.25 | 3.26 | 3.50 | **3.96** | **1.22x** | **1.21x** |
| `300` `Sum-Rank LRC` `10+2+4` | warm | `decode_5loss` | 3.44 | 3.44 | 3.82 | **4.45** | **1.29x** | **1.29x** |
| `300` `Sum-Rank LRC` `10+2+4` | warm | `decode_6loss_cyclic` | 2.57 | 2.57 | 2.77 | **3.22** | **1.25x** | **1.25x** |
| `301` `Cauchy LRC` `10+2+4` | cold | `decode_5loss` | 5.46 | 5.48 | 6.96 | **7.01** | **1.28x** | **1.28x** |
| `301` `Cauchy LRC` `10+2+4` | warm | `decode_5loss` | 6.86 | 7.00 | 10.83 | **11.08** | **1.62x** | **1.58x** |
| `301` `Cauchy LRC` `10+2+4` | warm | `repair_2loss` | 15.86 | 15.95 | 18.50 | **21.03** | **1.33x** | **1.32x** |

#### `256 KiB` Persistent Worker Pool Warm Encode Scaling (`1T`, `8T`, `24T`, `GB/s`)
| Profile & Geometry | Threads | `main` (`0c17c72`) | `arm/macbook` (`b5ed39e`) | Pre-Merge (`df9e8c1`) | Unified (`ba63f0f`) | Unified vs `main` |
|---|---:|---:|---:|---:|---:|---:|
| `101` `Clay Shared16` `10+4` | `1T` / `8T` / `24T` | 5.41 / 38.67 / 91.10 | 5.43 / 38.68 / 91.43 | 6.02 / 42.99 / 101.71 | **6.03 / 42.84 / 101.09** | **1.12x / 1.11x / 1.11x** |
| `105` `Clay Shared16-R6` `10+6` | `1T` / `8T` / `24T` | 5.49 / 39.26 / 91.04 | 5.50 / 39.18 / 90.18 | 7.06 / 49.49 / 109.31 | **7.10 / 49.55 / 109.05** | **1.29x / 1.26x / 1.20x** |
| `106` `Clay Flat64-R6` `10+6` | `1T` / `8T` / `24T` | 5.44 / 40.42 / 118.79 | 5.47 / 40.53 / 119.69 | 8.51 / 62.97 / 189.37 | **8.48 / 62.07 / 185.84** | **1.56x / 1.54x / 1.56x** |
| `230` `Cyclic Flat-T16` `64+16` | `1T` / `8T` / `24T` | 3.59 / 23.02 / 56.41 | 3.60 / 22.97 / 56.49 | 4.93 / 29.72 / 73.66 | **4.94 / 29.76 / 72.07** | **1.38x / 1.29x / 1.28x** |
| `300` `Sum-Rank LRC` `16+2+4` | `1T` / `8T` / `24T` | 3.49 / 28.04 / 76.27 | 3.47 / 28.06 / 76.60 | 3.73 / 30.08 / 81.43 | **3.73 / 29.96 / 81.47** | **1.07x / 1.07x / 1.07x** |
| `301` `Cauchy LRC` `16+2+4` | `1T` / `8T` / `24T` | 7.36 / 58.26 / 151.11 | 7.34 / 58.91 / 152.09 | 8.68 / 69.54 / 177.41 | **8.69 / 69.87 / 177.36** | **1.18x / 1.20x / 1.17x** |

#### `64 KiB` Adapter Latency (`us`, Lower Is Faster) & `256 KiB` Authenticated Pool (`GB/s`, Higher Is Faster)
| Workload | Metric | `main` (`0c17c72`) | `arm/macbook` (`b5ed39e`) | Pre-Merge (`df9e8c1`) | Unified (`ba63f0f`) | Speedup vs `main` / `macbook` |
|---|---|---:|---:|---:|---:|---:|
| Adapter `300 (12+2+2)` `64 KiB` `1T` warm `encode` | `us` | 86.95 | 76.96 | 52.19 | **51.30** | **1.69x / 1.50x** |
| Adapter `101 (16+4)` `64 KiB` `1T` warm `repair_pair_same_group` | `us` | 227.81 | 224.51 | 153.22 | **153.02** | **1.49x / 1.47x** |
| Adapter `101 (16+4)` `64 KiB` `1T` warm `heal_auth_ec` | `us` | 3754.2 | 3749.3 | 896.8 | **896.5** | **4.19x / 4.18x** |
| Adapter `230 (64+16)` `64 KiB` `1T` cold `encode` | `us` | 1172.9 | 1180.4 | 886.5 | **872.7** | **1.34x / 1.35x** |
| Adapter `230 (64+16)` `64 KiB` `1T` cold `heal_auth_ec` | `us` | 15143.7 | 15102.9 | 3781.9 | **3711.4** | **4.08x / 4.07x** |
| Leaf VTC `300 (12+2+2)` `64 KiB` `1T` warm `repair_single_leaf_vtc` | `us` | 225.83 | 222.66 | 48.74 | **48.86** | **4.62x / 4.56x** |
| Leaf VTC `301 (16+2+4)` `64 KiB` `1T` warm `repair_single_leaf_vtc` | `us` | 225.51 | 225.51 | 52.29 | **52.32** | **4.31x / 4.31x** |
| Auth Pool `106 (10+6)` `256 KiB` `24T` warm `heal_auth_ec` / `leaf_vtc` | `GB/s` | 0.291 / 3.00 | 0.289 / 3.00 | 1.236 / 14.54 | **1.243 / 14.73** | **4.28x / 4.92x** |
| Auth Pool `230 (64+16)` `256 KiB` `24T` warm `heal_auth_ec` / `leaf_vtc` | `GB/s` | 0.298 / 18.78 | 0.298 / 18.75 | 1.393 / 85.29 | **1.398 / 84.96** | **4.69x / 4.52x** |
| Auth Pool `301 (16+2+4)` `256 KiB` `24T` warm `heal_auth_ec` / `leaf_vtc` | `GB/s` | 0.293 / 4.82 | 0.293 / 4.82 | 1.306 / 23.87 | **1.288 / 23.84** | **4.39x / 4.95x** |

---

### 3.2 Attributed Apple Silicon M5 Max & M4 Max Benchmarks (`origin/arm/macbook`)

The measurements below are preserved and attributed from `origin/arm/macbook:ARM_MACBOOK_FEEDBACK.md`, comparing `main` (`0c17c72`) against `arm/macbook` (`b5ed39e`, portable `NEON` at `-O2`) under exclusive `/tmp/purrfec_bench.lock` alternating-pair execution:
- **Apple M5 Max (`Mac17,6` MacBook Pro):** 18 cores (`6` Super + `12` Performance), `128 GB` RAM, `128 B` cache line, `128 KiB` L1D, macOS `27.2.1`, AppleClang `21.0.0`.
- **Apple M4 Max (`Mac16,9` Mac Studio `scenefit`):** 16 cores (`12` Performance + `4` Efficiency), `64 GB` RAM, `128 B` cache line, `128 KiB` P-core L1D / `16 MiB` L2, macOS `26.5.2`, AppleClang `21.0.0`.

#### Apple Silicon Highlight Results (`main` `0c17c72` -> `arm/macbook` `b5ed39e`, Portable `NEON` `-O2`)
| Workload (`arm/macbook` `b5ed39e` vs `main` `0c17c72`) | M5 Max Base -> Final (`Delta`) | M4 Max Base -> Final (`Delta`) | Primary Driver Retained in Unified `ba63f0f` |
|---|---|---|---|
| Direct `xor_multi_region_neon` (5 / 6 helpers) | **`+79.2%` / `+85.6%`** | **`+75.8%` / `+78.6%`** | 5/6-helper `32 B/iter` `neon_xor_fixed<N>` (+ `veor3q_u8` in `ba63f0f`) |
| Direct `gf8_mul_add_batch_neon` (2 / 3 partial rows) | **`+23.8%` / `+23.6%`** | **`+27.3%` / `+22.3%`** | `neon_gf8_tile_small<rb,cb>` (`+32 B/iter` & `veor3q_u8` in `ba63f0f`) |
| Public API `300 (12+2+2)` `256 KiB` `1T` / `4T` `encode` | `15.91 -> 21.06 GB/s` (**`+32.4%`**) / `51.20 -> 63.87 GB/s` (**`+24.7%`**) | `15.48 -> 19.90 GB/s` (**`+28.6%`**) / `47.33 -> 57.74 GB/s` (**`+22.0%`**) | `neon_gf8_tile_small<2,2>` register-pinned LUTs |
| Public API `301 (12+2+2)` `256 KiB` `1T` / `4T` `encode` | `15.96 -> 21.02 GB/s` (**`+31.7%`**) / `51.27 -> 63.82 GB/s` (**`+24.5%`**) | `15.51 -> 19.93 GB/s` (**`+28.5%`**) / `47.24 -> 57.52 GB/s` (**`+21.8%`**) | `neon_gf8_tile_small<2,2>` register-pinned LUTs |
| Single-Shard Repair `300 (12+2+2)` `256 KiB` (`6` helpers) | `24.40 -> 15.17 us` (**`+60.9%`**) | `24.58 -> 17.94 us` (**`+37.1%`**) | 6-helper `neon_xor_fixed<6>` |
| Single-Shard Repair `301 (10+2+4)` `64 KiB` (`5` helpers) | `4.169 -> 2.883 us` (**`+44.6%`**) | `4.396 -> 3.454 us` (**`+27.3%`**) | 5-helper `neon_xor_fixed<5>` |
| Warm Shootout `301 (10+2+4)` `256 KiB` `decode_5loss` | `12.23 -> 14.67 GB/s` (**`+20.0%`**) | `11.34 -> 13.67 GB/s` (**`+20.6%`**) | Partial `1..3` row $`\mathbb{F}_{2^8}`$ tiles |
| Warm Shootout `301 (10+2+4)` `256 KiB` `decode_6loss_cyclic` | `8.21 -> 10.66 GB/s` (**`+29.9%`**) | `7.69 -> 9.89 GB/s` (**`+28.5%`**) | Partial `1..3` row $`\mathbb{F}_{2^8}`$ tiles |
| Baseline Reference `106 (10+6)` `256 KiB` `1T` / `4T` `encode` | `11.21 -> 11.23 GB/s` (`+0.1%`) / `35.93 GB/s` | `9.46 -> 9.52 GB/s` (`+0.7%`) / `29.84 GB/s` | Pre-fusion `-O2` baseline (see macOS re-verify callout below) |
| Baseline Reference `230 (64+16)` `64 KiB` vs `256 KiB` `1T` `encode` | `9.27 GB/s` (`64 KiB`) vs `3.49 GB/s` (`256 KiB`) | `8.83 GB/s` (`64 KiB`) vs `7.05 GB/s` (`256 KiB`) | Motivates `230` L2 column-slab tiling (Roadmap §4.3) |
| 266-Cell Suite Distribution (`Delta > +5%` / `Delta < -5%` on repeat) | **`67` gains / `0` losses** | **`46` gains / `0` losses** | Zero regressions across both Apple hosts |

> [!IMPORTANT]
> **Native macOS Re-Validation Callout for Unified `ba63f0f`:** On `arm/macbook` (`b5ed39e`), Apple M5 Max and M4 Max ran **portable `NEON` at `-O2`** without `ARM_SHA2`, `ARM_SHA3`, fused `106` `xorsym`, `neon_gf16_row<2>`, or zero-spill `Flat-T16` / `SHA-256 x4`. Unified `ba63f0f` enables Darwin `ARM_SHA2` (`FEAT_SHA256`), Darwin `ARM_SHA3` (`EOR3`), per-leaf Release `-O3`, fused `clay_r6_xorsym_20mul_10to6`, and `neon_gf16_row<2>`. Cross-compilation (`clang++ -target arm64-apple-macos11` at `-O2`/`-O3`) passes `tests/audit_isa.py` with `0` leaks and `0` Q-register spills, but **native AppleClang `21.0.0` compilation, `liblynx.1.dylib` link/install-name checks, and locked M5/M4 Max re-benchmarking** must be run on a macOS host to record the expected `~3x–5x` authenticated VTC/heal, `~1.4x–1.6x` `106` encode, and `+15%–30%` `300` 5/6-loss decode gains on Apple Silicon.

---

### 3.3 Reproducible Build, Gate & Benchmark Commands (Linux ARM64)

```bash
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/go/bin:$PATH"

# 1. Configure & build Release (GCC or Clang) + run full 31-target CTest & ELF ISA/spill/ABI audit
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release -DLYNX_BUILD_BENCHMARKS=ON
cmake --build build-rel -j24
ctest --test-dir build-rel --output-on-failure -j24
python3 -B tests/audit_isa.py --self-test
python3 -B tests/audit_isa.py --build-dir build-rel --hooks-off --require-shared --check-linked-elfs
python3 -B scripts/verify_perf_gates.py --self-test
python3 -B scripts/verify_perf_gates.py --check-source .

# 2. Pinned Neoverse-V2 benchmarks (1T on CPU 0; 8T on CPUs 0-7; 24T on CPUs 0-23)
taskset -c 0 ./build-rel/bench/bench_clay_r6_10_6 --out /tmp/lynx_shootout.csv
taskset -c 0 ./build-rel/bench/bench_adapter_lynx \
  --out-axis1 /tmp/lynx_a1.csv --out-axis2 /tmp/lynx_a2.csv \
  --out-axis5 /tmp/lynx_a5.csv --out-axis7 /tmp/lynx_a7.csv
taskset -c 0-23 ./build-rel/bench/lynx_bench_mt \
  --threads 1,8,24 --shard-bytes 262144 --out /tmp/lynx_mt.csv
taskset -c 0-23 ./build-rel/bench/lynx_bench_mt \
  --threads 1,8,24 --shard-bytes 262144 --include-auth --out /tmp/lynx_mt_auth.csv
```

---

## 4. Merged Caveats, Tested Dead-Ends & Combined ARM64 Roadmap

### 4.1 Tested & Discarded Dead-Ends (Do Not Repeat)
1. **Row-Serialized or 2-Row 12-Table Cached $`\mathbb{F}_{2^{16}}`$ Streaming (`REVERTED` on both M5 Max & Neoverse-V2):**
   - Streaming $`\mathbb{F}_{2^{16}}`$ coefficients row-by-row regressed `300` (`16+2+4` and `32+4+4`, `64 KiB`) encode by **`-20.0%` to `-20.4%` on M5 Max** and **`-14.9%` to `-16.4%` on M4 Max**. A separate 2-row 12-table cached trial on Neoverse-V2 (`gemini2`, GCC 13.3) also regressed `300` `16+2+4` encode (`268.5 -> 280.5 us` warm, `302.2 -> 371.2 us` cold) and `32+4+4` encode (`552.9 -> 563.5 us` warm, `742.8 -> 773.4 us` cold) due to extra strip passes. Keep the 4-row deinterleaved source reuse loop (`0`/`1`/subfield fastpaths) paired with 2-block `neon_gf16_row<2>` for partial rows.
2. **4-Block `neon_gf16_row<4>` Partial-Row Unrolling (`DISCARDED` on Neoverse-V2):**
   - Expanding partial-row $`\mathbb{F}_{2^{16}}`$ accumulation from `2` to `4` adjacent blocks spilled Q registers; `neon_gf16_row<2>` (`64 B/iter`) achieved **`+19.4%`** single-row speedup with **`0` Q-register spills**.
3. **Blanket `-O3` Across Non-SIMD Engine TUs (`DISCARDED` on Neoverse-V2):**
   - Applying `-O3` globally to scalar/control TUs regressed one `Shared16-R6` cell to `0.83x`. Scoping `$<$<CONFIG:Release>:-O3>` strictly to `NEON`, `ARM_SHA2`, and `ARM_SHA3` leaf TUs while keeping general TUs at `-O2` avoided all regressions.
4. **Unspecialized Partial $`\mathbb{F}_{2^8}`$ Tile Helper (`REVERTED` on M5 Max):**
   - Sharing a runtime-loop helper across `1..3` partial $`\mathbb{F}_{2^8}`$ rows lost `~10%` on 3-row probes and regressed `301` `10+2+4` `decode_5loss` (`50.14 -> 56.92 us`). Full compile-time `<rb, cb>` specialization across all 7 partial shapes is mandatory to keep split-nibble LUTs in Q registers.
5. **128-Bit SVE2 GF8 LUT + Ternary XOR Tier (`NOT WORTH EXTRA TIER` on 128-Bit VL Silicon):**
   - Prototyping an SVE2 (`svtbl_u8` + `sveor3_u8`) leaf on Neoverse-V2 (`128`-bit hardware SVE VL) matched AdvSIMD `vqtbl1q_u8` + `veor3q_u8` within **`0.2%–0.3%`** (`1.003x` at `4 KiB`, `1.002x` at `64 KiB`), which does not justify maintaining a fourth ARM64 binary tier until `>= 256`-bit SVE2 silicon is targeted.
6. **Altering Public `64 B` Arena Alignment Constants Directly (`DEFERRED`):**
   - Changing public arena alignment constants for `128 B` Apple Silicon cache lines would alter caller-visible workspace size contracts; any `128 B` worker status padding must live strictly inside private slack.

### 4.2 Closed Caveats vs Remaining Operational Caveats
- **Closed in Unified `ba63f0f`:** (a) Pre-existing `33` (`-O2`) / `37` (`-O3`) NEON Q-register loop spills -> **`0` spills**; (b) multi-frame hot call-chain stack depth (`51.7 KiB` -> **`<= 12,112 B`** at `+0 B` workspace); (c) CMake Release `-O2` override on ARM64 SIMD leaves -> **fixed (`-O3` per leaf)**; (d) Darwin `ARM_SHA2` & `ARM_SHA3` build + `sysctlbyname` dispatch -> **wired & cross-compile audited**; (e) standalone Python/Go/Rust builders missing `ARM_SHA2`/`ARM_SHA3`/`-O3` -> **all 3 upgraded to 32 TUs**; (f) `tests/audit_isa.py` `sys.platform == "darwin"` Intel macOS bug -> **fixed via Mach-O `(0xFEEDFACF, 0x0100000C)` header verification**.
- **Remaining Caveats:**
  1. **Native macOS AppleClang `21.0.0` Runtime Qualification:** Execute `ctest`, `tests/audit_isa.py --require-shared --check-linked-elfs`, and locked alternating benchmarks on a physical Apple Silicon Mac to validate the newly enabled Darwin `ARM_SHA2`/`ARM_SHA3`/`-O3` leaves natively.
  2. **Windows ARM64 Feature Probes:** `src/core/lynx_cpu.cpp` currently probes Linux `getauxval(AT_HWCAP)` and Darwin `sysctlbyname`; Windows ARM64 (`_M_ARM64`) still defaults to portable `NEON` until `IsProcessorFeaturePresent` probes are wired.
  3. **Legacy ARMv8.0-A Physical Hardware & Pinned 29-Scenario x86-64 Gate:** Portable `NEON` fallback is enforced both statically (`audit_isa.py`) and dynamically (`7` `--wrap=getauxval` tests), but a physical Cortex-A53/A72 smoke check and the mandatory 29-scenario x86-64 Threadripper 9980X gate remain standard pre-release steps.

### 4.3 Prioritized Combined ARM64 Roadmap (Apple Silicon + Server ARM64)
1. **P1 — Native macOS Qualification & Windows ARM64 Crypto/SHA3 Dispatch:**
   - Run native AppleClang 21 verification + M5/M4 Max re-benchmarks on unified `ba63f0f`, and wire `IsProcessorFeaturePresent(PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE)` (and Windows 11 `PF_ARM_SHA3_INSTRUCTIONS_AVAILABLE` when SDK-available) in `src/core/lynx_cpu.cpp` + `cmake/kernels.cmake` for Windows ARM64.
2. **P1 — `Flat-T16` (`230` `64+16`) `256 KiB+` L2 Column-Slab & Twiddle Tiling:**
   - On M5 Max, `230` `1T` encode drops from `9.27 GB/s` at `64 KiB` shards (`5 MiB` stripe) to `3.49 GB/s` at `256 KiB` shards (`20 MiB` stripe) due to 80-stream cache thrashing. Strip-mining `230` encode/repair outer loops across `4 KiB` column slabs across all `80` shards (`80 x 4 KiB = 320 KiB`) keeps the active working set resident inside L2 (`1 MiB` on Neoverse-V2, `16 MiB` on M4/M5 Max).
3. **P2 — ARMv9 `FEAT_SME2` (`512`-Bit Streaming SVL) `LUTI4` + `ZA` Wide-Parity Engine:**
   - Apple M4/M5 Max implement `FEAT_SME2` with `512`-bit streaming vectors (`64 B` SVL; M5 Max adds `FEAT_SME2p1`). For shards $`\ge 64`$ KiB and parity counts $`R \ge 6`$ (`105`, `106`, `230`, `300 32+4+4`), `smstart sm` entry overhead is amortized, allowing multi-vector `LUTI4` table lookups and `ZA` outer-product accumulation across `4–8` parity rows per source pass.
4. **P2 — Clay (`101`/`105`/`106`) Sub-Packet Gather + PHT Fusion & Apple Hybrid QoS / `128 B` Padding:**
   - Fuse coalesced single-node helper slice offsets directly into pairwise PHT transforms to skip intermediate gather copies; add Darwin `hw.perflevel0.logicalcpu` + `QOS_CLASS_USER_INITIATED` thread hints in benchmark/executor pools and test internal `128 B` worker-slot padding inside private workspace slack.
5. **P3 — Cold-DRAM 8-Helper LRC (`300`/`301` `32+4+4`) Software Prefetching & Wide-VL SVE2:**
   - Add software read-ahead prefetching across scattered 8-helper local group pointers in cold-DRAM `(32,4,4)` LRC repair, and revisit an `SVE2` (`svtbl2_u8` / `sveor3_u8`) tier when `>= 256`-bit SVE2 server silicon is benchmarked.

---

## 5. Combined Intel / x86-64 Cross-Port Findings

Combining the x86-64 code audits from `ARM_MACBOOK_FEEDBACK.md` (§6) and our `gemini2` build/kernel audits yields six high-leverage items for the Intel / AMD x86-64 codebase (note: existing `CPUID` + `XGETBV` + MSVC `/arch:` gating in `src/core/lynx_cpu.cpp` is already solid):

1. **P1 — CMake Release Trailing `-O2` Override Currently Downgrades All x86-64 SIMD Leaves (`CMakeLists.txt`):**
   - `LYNX_COMMON_CXX_FLAGS` appends `$<$<NOT:$<CONFIG:Debug>>:-O2>`, which appears *after* `CMAKE_CXX_FLAGS_RELEASE` (`-O3 -DNDEBUG`) on the compiler command line. As a result, all x86-64 Release SIMD leaves (`SSSE3`, `AVX2`, `AVX2_GFNI`, `AVX512`, `AVX512_GFNI`) currently compile at **`-O2`** rather than **`-O3`**.
   - Unified `ba63f0f` conservatively scoped `$<$<CONFIG:Release>:-O3>` to `NEON|ARM_SHA2|ARM_SHA3` so x86-64 codegen would not change unverified on an ARM64 runner. Extending `$<$<CONFIG:Release>:-O3>` to the x86-64 SIMD leaf tiers under `tests/audit_isa.py` (`0` `%zmm` hot-loop spills) and the pinned Threadripper 9980X benchmark suite is an immediate x86-64 performance opportunity.
2. **P1 — Missing `SSSE3`, `AVX2`, and `AVX2_GFNI` Fused `Clay-R6` ASR-RS Encode Fastpaths (`src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp`, `clay_r6_engine.cpp`):**
   - `clay_r6_asr_rs_for_isa()` wires `SCALAR`, `AVX512`, `AVX512_GFNI`, and `NEON`/`ARM_SHA3`, but returns `nullptr` for `LYNX_ISA_SSSE3`, `LYNX_ISA_AVX2`, and `LYNX_ISA_AVX2_GFNI` (and lacks the `10 -> 6` fused `clay_r6_xorsym_20mul_10to6` fastpath that delivered **`1.56x–1.58x`** on ARM64).
   - Porting `xorsym_20mul_10to6` and wiring `clay_r6_asr_rs_for_isa()` for `AVX2_GFNI` (`vgf2p8affineqb` / `vgf2p8mulb`), `AVX2` (`vpshufb`), and `SSSE3` eliminates the multi-pass `run_matvec` fallback across all non-AVX-512 Intel client CPUs (Haswell through 12th–15th Gen Alder / Raptor / Arrow / Lunar Lake) and older x86-64 servers.
3. **P1 — Missing x86-64 `SHA-NI` (`-msha`) Single-Stream SHA-256 Leaf (`src/integrity/lynx_sha256.cpp`, `src/wire/lynx_wire.cpp`):**
   - While x86-64 accelerates 4-way (`SSSE3`), 8-way (`AVX2`), and 16-way (`AVX-512`) multi-buffer leaf VTC, **single-stream SHA-256** (`sha256_compress` in `lynx_sha256.cpp` for stripe digests / `heal_auth_ec` / single-leaf digests, and `sha256_block` in `lynx_wire.cpp`) still executes **pure scalar C++** on x86-64.
   - Adding an isolated `ISA X86_SHANI` leaf (`-msse4.1 -msha`, gated on `CPUID.7.0:EBX[29]` in `lynx_cpu.cpp` and `tests/audit_isa.py`) using `_mm_sha256rnds2_epu32`, `_mm_sha256msg1_epu32`, and `_mm_sha256msg2_epu32` — directly mirroring `lynx_sha256_arm_sha2.cpp` — should deliver **`~3x–5x`** faster `heal_auth_ec` and stripe-digest verification on Intel Goldmont+/Ice Lake+/Alder Lake+ and AMD Zen 1–5 (and 2-way interleaved `SHA-NI` often beats 8-way software `AVX2` SHA-256 on small leaf batches).
4. **P2 — 256-Bit VEX `VPCLMULQDQ` Disabled in `AVX2_GFNI` on Intel 12th–15th Gen Client CPUs (`CMakeLists.txt`, `src/core/lynx_cpu.cpp`):**
   - `_lynx_x86_avx2_gfni_flags` currently passes `-mgfni -mpclmul -mno-vpclmulqdq` and `lynx_cpu.cpp` checks only `has_gfni && has_pclmul`. Intel Alder / Raptor / Arrow / Lunar Lake client CPUs support 256-bit VEX `VPCLMULQDQ` (`CPUID.7.0:ECX[10]`) alongside `AVX2 + GFNI` without `AVX-512`; gating `-mvpclmulqdq` on `has_vpclmulqdq` unlocks `2x` wider carryless products on client Intel silicon.
5. **P2/P3 — Intel Hybrid P+E Core Scheduling & Short-Burst `ZMM` Frequency Licensing:**
   - On Intel 12th–15th Gen hybrid P+E CPUs, equal static shard partitioning across P-cores and lower-clocked E-cores stalls worker barriers on E-core stragglers; expose Linux (`/sys/devices/cpu_core/cpus` vs `cpu_atom`, `CPUID` leaf `0x1A`) and Windows (`GetLogicalProcessorInformationEx` `EfficiencyClass`) P-core affinity or dynamic work-stealing in executor helpers.
   - On older Skylake-X / Cascade Lake / Ice Lake Xeons, benchmark short `<= 4 KiB` strip bursts using 256-bit `AVX512VL` (`YMM` `vpternlogd` + `vgf2p8*`) against 512-bit `ZMM` where `ZMM` frequency-license transitions may outweigh 512-bit width on sub-4 KiB calls.
6. **Already Active on x86-64 via Unified `arm/gemini~1` (`ba63f0f`):**
   - **Hot Call-Chain Stack Ceiling ($`51.7\text{ KiB}`$ down to $`\le 12.1\text{ KiB}`$, `+0 B` workspace):** Architecture-independent arena migration in `lynx_api.cpp`, `cyclic_engine.cpp`, `lrc_ec.cpp`, `lynx_io_coalescer.cpp`, and `transpose_flat_t16.cpp`, plus zero-copy view pass-through, immediately protects x86-64 callers on small-stack Go `cgo`, Rust async, and storage fiber runtimes.
   - **Fail-Closed Intel macOS Mach-O Guard (`tests/audit_isa.py`):** Replacing `sys.platform == "darwin"` with Mach-O header `(0xFEEDFACF, 0x0100000C)` inspection ensures Intel `x86_64` Mach-O builds fail closed rather than being misclassified as `arm64`, while `_ffi.py` now resolves `.dylib`/`.dll`/`.so` portably.
