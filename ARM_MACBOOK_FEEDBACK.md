# Apple Silicon (`arm/macbook`) Improvements, Benchmarks & Next-Swarm Handoff

Branch: `arm/macbook` (branched from `main` @ `0c17c72aee3577221a5916189ffb46e8c02720a5`)  
Code Commit: `b5ed39e9c6d03f088d4fd744633e1517d0017647` (`7 files changed, 251 insertions(+), 99 deletions(-)`)

> [!IMPORTANT]
> **Pillar 0 Release Status (`P0 HOLD` for `main` merge):** Commit `b5ed39e` passes `24/24` CTest on both Apple M5 Max and Apple M4 Max, `17/17` ASan+UBSan, all 3 language bindings (`Rust`, `Go`, `Python`), `scripts/verify_perf_gates.py --check-source .` (`236/236` self-tests), and the native ARM64 Mach-O ISA/ABI audit (`47` C11 exports, `0` ISA leaks, `0` hot-path allocator imports). Before merging to `main`, the next swarm must still qualify: (1) the full 29-scenario pinned incumbent CSV matrix (`scripts/verify_perf_gates.py --baseline-dir results`), (2) `33` pre-existing `-O2` NEON Q-register hot-loop spill sites in untouched SHA-256 x4 and Flat-T16 transform kernels, and (3) multi-frame aggregate call-chain stack depth (`~44.4` to `45.3 KiB` static upper bound vs the `12,288 B` single-chain Spec Anchor cap, even after all `9` oversized individual frames were reduced below `12,288 B`).

---

## 1. Hardware, OS, Toolchain & Verified Runtime SIMD Dispatch

### Dual-Machine Testbed
| Property | Local Host (Apple M5 Max) | Remote Host `scenefit` (Apple M4 Max) |
|---|---|---|
| Machine | MacBook Pro (`Mac17,6`), 128 GB Unified RAM | Mac Studio (`Mac16,9`), 64 GB Unified RAM |
| CPU Topology | 18 cores (`6` Super + `12` Performance, 18 logical) | 16 cores (`12` Performance + `4` Efficiency, 16 logical) |
| Cache Hierarchy | `128 B` cache line, `128 KiB` level-0 L1D | `128 B` cache line, `128 KiB` P-core L1D / `16 MiB` L2 |
| OS / Kernel | macOS 27.2.1 (`26B131`), `RELEASE_ARM64_T6050` | macOS 26.5.2 (`25F84`), `RELEASE_ARM64_T6041` |
| Compiler & Build | AppleClang `21.0.0` (`clang-2100.1.1.101`), CMake `4.2.3`, Ninja `1.13.2` | AppleClang `21.0.0` (`clang-2100.1.1.101`), CMake `4.5.1`, Ninja `1.13.2` |
| Bindings Toolchain | Rust `1.95.0`, Go `1.27.1` (`darwin/arm64`), Python `3.12.9` | Python `3.11.15` (`cargo`/`go` not installed on remote) |

### Runtime Apple Silicon SIMD / ISA Dispatch Verification
- **Active Runtime Tier:** `lynx_detected_isa() == 7` (`LYNX_ISA_NEON`) on **both Apple M5 Max and Apple M4 Max** with **zero scalar fallback**.
- **Active Kernel Tables:** Generic `KernelTable` (`23/23` slots), Clay (`9/9` slots), Clay R6 (`12/12` slots), and Flat-T16 leaf pointers all resolve to NEON (`1,052` `TBL` and `2,342` vector `EOR` instruction sites in `liblynx.1.0.0.dylib`). Scalar code executes only for intentional sub-16B byte tails and one-time cold field/table setup.
- **Darwin `sysctl` Capability Keys Observed on Both Hosts:**
  - `hw.optional.AdvSIMD`: **absent** (`ENOENT`) on macOS 26 and 27 — never rely on unqualified `hw.optional.AdvSIMD` on modern Darwin! Use architectural `__aarch64__` AdvSIMD guarantee or `hw.optional.arm.AdvSIMD` (`1`) / `hw.optional.neon` (`1`).
  - `hw.optional.arm.FEAT_SHA3 = 1` and `hw.optional.armv8_2_sha3 = 1` (`EOR3` / `BCAX` / `XAR`).
  - `hw.optional.arm.FEAT_PMULL = 1`, `hw.optional.arm.FEAT_AES = 1`, `hw.optional.arm.FEAT_DotProd = 1`, `hw.optional.arm.FEAT_I8MM = 1`.
  - `hw.optional.arm.FEAT_SME = 1`, `hw.optional.arm.FEAT_SME2 = 1` (`sme_max_svl_b = 64` = `512`-bit streaming vectors on both; M5 Max additionally has `FEAT_SME2p1 = 1`).
- **Per-TU Compile-Time ISA Isolation:**
  - Baseline TUs (`42` objects): `-mcpu=generic -march=armv8-a+nosve -mgeneral-regs-only` (verified `0` FP/SIMD register or instruction leaks).
  - Scalar TUs (`6` objects): baseline flags + vectorization disabled (`0` FP/SIMD leaks).
  - NEON TUs (`8` objects across static + shared targets from 4 sources): `-mcpu=generic -march=armv8-a+simd+nosve+nosha3+nocrypto` (strictly portable ARMv8.0-A AdvSIMD; `0` `EOR3`, `PMULL`, `AES`, or `SME` leaks).
  - *Build-flag note for next swarm:* `CMakeLists.txt` appends `-O2` after CMake's default Release `-O3`, so production library TUs currently compile at effective `-O2`.

---

## 2. Commit 1 (`b5ed39e`) Summary & Dual-Machine Verification

### Files Modified (`7 files changed, 251 insertions(+), 99 deletions(-)`)
1. **`src/kernels/kernels_neon.cpp` (`+53/-12`):**
   - **Compile-time specialized partial $`\mathbb{F}_{2^8}`$ tiles (`neon_gf8_tile_small<rb, cb>`):** Previously, `rb` and `cb` were runtime parameters for partial (`1..3` row or `1`-column) tiles, causing AppleClang to store split-nibble `vqtbl1q_u8` lookup tables in a stack-indexed array inside the inner byte loop. Specializing the 7 partial `<rb, cb>` shapes via `neon_gf8_tile<cb>` keeps all active lookup tables pinned in NEON registers with **0 stack spills** (**+22% to +27%** on 2-row and 3-row $`\mathbb{F}_{2^8}`$ batches; **+25% to +32%** on LRC `12+2+2` encode; **+18% to +30%** on Cauchy LRC `10+2+4` 5/6-loss decode).
   - **5- and 6-helper 2x16B balanced XOR fastpath (`xor_multi_region_neon`):** Local repair groups in LRC (`10+2+4` and `12+2+2`) read 5 or 6 helper shards. Added a non-accumulating fastpath keeping all 5 or 6 source pointers live in GPRs across the entire shard (no 4 KiB strip loop overhead) and reducing two 16B vectors (`32 B`/iter) via a balanced pairwise `veorq_u8` tree `(s0^s1) ^ (s2^s3) ^ (s4[^s5])` (**+76% to +86%** direct kernel speedup; **+25% to +61%** end-to-end single-shard repair speedup).
2. **Individual Function Stack-Frame Reductions (`9 -> 0` frames exceeding `12,288 B` at `-O2`):**
   - **`src/api/lynx_api.cpp`:** Reused immutable `schedule->info.outputs` in `execute_repair_core` instead of rebuilding `lynx_range_t target_ranges[256]`, passed `staged_ptrs` and `out_view->buffers` directly in `execute_ec_core`, and deferred `lynx_rw_t lrc_shards[256]` construction until the serial `lrc_locate_and_correct` path.
   - **`src/io/lynx_io_coalescer.cpp`:** Replaced paired `node_g_lo[256]` / `node_g_hi[256]` arrays in `optimize_joint_exact` with a single `node_group_offsets[257]` sentinel table, reused dead `node_possible` storage for `node_h_budget`, and packed `node_whole_read` into `lynx_mask_t` (`32 B`) in `coalesce_io_ranges`.
   - **`src/profiles/cyclic/cyclic_engine.cpp`:** Enforced `plan.n == kT16N (80) && plan.r == kT16R (16) && plan.alpha == kT16Alpha (16)` in `plan_valid` and sized Flat-T16 target/commit arrays to `kT16R` / `kT16N` instead of `256`.
   - **`src/profiles/cyclic/transpose_flat_t16.cpp`:** Computed `Y[t][p]` on the fly during `t16_encode` (eliminating `E16 Y[16][16]`), and reused the dead `65,536 B` `m_sys` scratch matrix after `build_gamma_recurrence_inv` via byte-aligned `stripe_scratch<StripeScratch>(m_sys)` (`memmove` implicit-lifetime start + `static_assert(alignof(T) == 1 && sizeof(T) <= 65536)`) in `t16_repair_two_same_group_planes` and `t16_decode_erasures`.
3. **`bindings/python/lynx/_ffi.py` (`+10/-6`):**
   - Unified platform library naming via `_library_names()` so the final `ctypes.CDLL(...)` fallback loads `liblynx.dylib` on macOS (and `lynx.dll` on Windows) instead of hardcoded Linux `liblynx.so`.
4. **`tests/audit_isa.py` (`+124/-13`):**
   - Added native thin `arm64` Mach-O auditing (`otool -hv`, `otool -l`, `nm -m` / `nm -gUm`, `xcrun llvm-objdump -d` and `--exports-trie`, Darwin `ar` `__.SYMDEF` handling) verifying per-TU instruction/register purity, zero static initializers/bitcode, zero hot-path allocator imports outside `lynx_alloc.cpp.o` (`_posix_memalign`/`_free`), byte-for-byte `liblynx.a` parity, `@rpath/liblynx.1.dylib` v1.0.0 install-name/version, exact `47` public C11 exports, and linked executable symbol-tier isolation, while preserving the Linux ELF `x86-64` auditor unchanged.

### Stack Frame Reduction Table (`-O2 -fstack-usage`, Identical on M5 Max & M4 Max)
| Function | Before (`-O2`) | After (`-O2`) | Delta |
|---|---:|---:|---:|
| `execute_repair_core` (`src/api/lynx_api.cpp`) | `15,056 B` | `8,912 B` | `-6,144 B` |
| `execute_ec_core` (`src/api/lynx_api.cpp`) | `18,304 B` | `10,384 B` | `-7,920 B` |
| `cyclic_engine_repair_impl` (`src/profiles/cyclic/cyclic_engine.cpp`) | `14,144 B` | `11,072 B` | `-3,072 B` |
| `commit_repaired_targets` (`src/profiles/cyclic/cyclic_engine.cpp`) | `15,440 B` | `1,040 B` | `-14,400 B` |
| `t16_encode` (`src/profiles/cyclic/transpose_flat_t16.cpp`) | `12,528 B` | `8,432 B` | `-4,096 B` |
| `t16_repair_two_same_group_planes` (`src/profiles/cyclic/transpose_flat_t16.cpp`) | `29,856 B` | `1,824 B` | `-28,032 B` |
| `t16_decode_erasures` (`src/profiles/cyclic/transpose_flat_t16.cpp`) | `22,080 B` | `1,616 B` | `-20,464 B` |
| `coalesce_io_ranges` (`src/io/lynx_io_coalescer.cpp`) | `12,416 B` | `12,192 B` | `-224 B` |
| `optimize_joint_exact` (`src/io/lynx_io_coalescer.cpp`) | `14,688 B` | `10,592 B` | `-4,096 B` |

### Verification Matrix
| Gate / Suite | Local Apple M5 Max | Remote `scenefit` Apple M4 Max |
|---|---|---|
| Release Ninja CTest (`-j4`, tests + bench smoke) | **24/24 PASS** (`2.21 s`) | **24/24 PASS** (`2.86 s`) |
| ASan + UBSan CTest (`-DLYNX_BUILD_BENCHMARKS=OFF`) | **17/17 PASS** | Not run (remote disk conservation) |
| `tests/audit_isa.py --build-dir build --hooks-off --require-shared --check-linked-elfs` | **PASS** (`431,110` insns, `47` exports, `5` Mach-Os) | **PASS** (`431,110` insns, `47` exports, `5` Mach-Os) |
| `tests/audit_isa.py --self-test` + negative leak fixtures | **PASS** | **PASS** |
| `scripts/verify_perf_gates.py --check-source .` & `--self-test` | **PASS** (`236/236` self-tests) | **PASS** (`236/236` self-tests) |
| Rust bindings (`bindings/rust`, bundled + Release dylib override) | **10/10 PASS** (`otool -L` verified) | N/A (`cargo` not installed) |
| Go bindings (`bindings/go`, `go test -p 4 -count=1 -v ./...`) | **11/11 PASS** (`otool -L` verified) | N/A (`go` not installed) |
| Python bindings (`bindings/python`, `LYNX_LIB_PATH` + `.dylib` fallback) | **13/13 PASS** | Verified via C API / CTest |

---

## 3. Tested & Reverted Experiments (Avoid These Dead Ends)

1. **Row-Serialized $`\mathbb{F}_{2^{16}}`$ Coefficient Streaming (REVERTED):**
   - *Hypothesis:* Stream $`\mathbb{F}_{2^{16}}`$ coefficients row-by-row to lower NEON `TBL` table register pressure.
   - *Measured Result:* Lost source-vector nibble reuse across output rows; Profile `300` (`16+2+4` and `32+4+4`, 64 KiB shards) encode **regressed by `-20.0%` to `-20.4%` on M5 Max and `-14.9%` to `-16.4%` on M4 Max**. Keep source loads amortized across multiple output rows!
2. **Unspecialized Partial $`\mathbb{F}_{2^8}`$ Tile Helper (REVERTED):**
   - *Hypothesis:* Handle partial `1..3` row tiles with a shared helper instead of full `<rb, cb>` template instantiation.
   - *Measured Result:* Lost `~10%` on the 3-row direct NEON probe on M5 Max and regressed Profile `301` (`10+2+4` 5-loss shootout) from `50.141 -> 56.922 us` at 64 KiB and `202.875 -> 229.812 us` at 256 KiB across 6 alternating pairs. Specializing all 7 `<rb, cb>` shapes eliminated the regression and turned `301` `decode_5loss` into a **+18.2% (M5) / +19.7% (M4)** win.
3. **Enabling `+sha3` / `+crypto` Directly on Portable `kernels_neon.cpp` (REJECTED BY DESIGN):**
   - Portable `LYNX_ISA_NEON` (`7`) targets baseline ARMv8.0-A AdvSIMD; emitting `EOR3` or `PMULL64`/`AESE` inside `kernels_neon.cpp` fails `tests/audit_isa.py` and risks `SIGILL` on v8.0 cores. Must be added as a separate runtime-dispatched TU (see Roadmap §5.2).
4. **Changing Public 64-Byte Worker-Slot / Arena Alignment Directly (DEFERRED):**
   - Clay, Cyclic, and LRC worker status slots are `64 B`, so two adjacent slots share one `128 B` Apple Silicon coherence line. Expanding public arena layout constants directly would alter caller-visible workspace size contracts; pad internally within private worker slack or benchmark in isolation first.

---

## 4. Prioritized Next-Swarm Roadmap (Apple Silicon & Algorithmic)

### Priority 0 — Qualify Open `AGENTS.md` Release Gates Before Merging to `main`
1. **Eliminate Pre-Existing NEON Q-Register Loop Spills (`33` sites at `-O2`, `37` at `-O3`) & Audit `-O2` vs `-O3`:**
   - Reproduction (`clang++ -S -O2` / `-O3` counting Q-register `Folded Spill` stores inside loop blocks):
     - At `-O2`: `19` sites in 4-way NEON SHA-256 (`SHA-256 x4`) and `14` sites in NEON Flat-T16 transforms (`0` in the new `kernels_neon.cpp` partial tiles or 5/6-helper XOR loop).
     - At `-O3`: `19` in SHA-256 x4, `11` in Flat-T16, `6` in Clay Q4, `1` in fused LRC leaf.
   - Shorten vector live ranges across butterfly/round boundaries (or split multi-stage loops over L1D-resident 4 KiB strips) and resolve the unintended trailing `-O2` override in `CMakeLists.txt` once `-O3` is spill-free and non-regressing.
2. **Reduce Aggregate Call-Chain Stack Depth (`<= 12,288 B`) & Run Dynamic 63-Worker High-Water Checks:**
   - While every individual function frame at `-O2` is now `<= 12,192 B`, static direct-call path sums across `execute_repair_core` and `execute_ec_core` still estimate `~44,352` to `53,232 B` (combining caller staging arrays with callee descriptors). Pass spans/views over caller/plan storage instead of allocating `LYNX_MAX_NODES` (`256`-element) arrays at multiple levels of the call stack, and measure live stack high-water marks across `1T`, callback, and `63T` authenticated paths.
3. **Full 29-Scenario Pinned Incumbent Gate & Linux ELF Verification:**
   - Run `scripts/verify_perf_gates.py --baseline-dir results` on an idle pinned Linux/x86 host (and establish a dedicated pinned Apple Silicon baseline manifest once Darwin `QOS_CLASS_USER_INITIATED` + P-core affinity harness support is added), plus verify ELF `@@LYNX_1.0` version sections and Linux `LD_PRELOAD`/hook zero-allocation counters.

### Priority 1 — Dedicated Runtime-Gated `ARM64_SHA3` (`EOR3`) & `ARM64_CRYPTO` (`PMULL`) Kernel TU
- Add a separate CMake object library compiled with `-mcpu=generic -march=armv8.2-a+simd+crypto+sha3+nosve` and dispatched at runtime in `src/core/lynx_cpu.cpp` when `sysctlbyname("hw.optional.arm.FEAT_SHA3")` (or `"hw.optional.armv8_2_sha3"`) and `"hw.optional.arm.FEAT_PMULL"` return `1` (preserving portable `kernels_neon.cpp` as the ARMv8.0-A fallback and adding the new tier to `tests/audit_isa.py`).
- **Target hot loops:**
  - Split-nibble $`\mathbb{F}_{2^8}`$ and $`\mathbb{F}_{2^{16}}`$ multiply-accumulate: `acc = veor3q_u8(acc, vqtbl1q_u8(tbl_lo, s_lo), vqtbl1q_u8(tbl_hi, s_hi))` fuses the two `veorq_u8` accumulations per source-row product into a single `EOR3` instruction, cutting vector XOR port pressure in half while `TBL` saturates table pipes.
  - Multi-helper parity/repair XOR trees (`3..8+` helpers): 3-way `veor3q_u8` reduces 6 helpers in `3` XOR instructions per 16B vector instead of `5`.

### Priority 2 — $`\mathbb{F}_{2^{16}}`$ Split-Nibble Multi-Row Reuse & `0`/`1` Coefficient Pre-Filtering in LRC (`300`/`301`)
- In `Public API encode`, `300` (`12+2+2`, $`\mathbb{F}_{2^8}`$-like / 2 global parities) reaches **`21.6 GB/s` (1T) / `63.9 GB/s` (4T)** on M5 Max, whereas `300` (`16+2+4` and `32+4+4`, 4 global parities over $`\mathbb{F}_{2^{16}}`$/Frobenius) runs at **`6.1–6.3 GB/s` (1T) / `19.7–22.3 GB/s` (4T)**, and `301` (`16+2+4`) runs at **`13.0 GB/s` (1T) / `44.8 GB/s` (4T)**.
- Unpack `(s_lo, s_hi)` nibbles once per source strip and accumulate across `2` or `4` $`\mathbb{F}_{2^{16}}`$ parity rows simultaneously in registers (with `EOR3` when available), while hoisting `coeff == 0` skips and `coeff == 1` pure-XOR lanes outside the inner byte loop.

### Priority 3 — Flat-T16 (`230` `64+16`) 256 KiB Cache-Residency & Twiddle Tiling
- Look at `230 64+16` 1T encode in the table below: at `64 KiB` shards (`5 MiB` total stripe), M5 Max achieves `9.27 GB/s` and M4 Max achieves `8.83 GB/s`, whereas at `256 KiB` shards (`20 MiB` total stripe), 1T throughput drops to **`3.49 GB/s` on M5 Max** (`7.05 GB/s` on M4 Max) due to LLC capacity/bandwidth thrashing across 80 shards, while 4T recovers to `24.06 GB/s` (M5) / `23.14 GB/s` (M4).
- Strip-mine outer `230` encode/repair passes across `4 KiB` (`32 x 128 B` cache line) column slabs across all 80 nodes before advancing shard offset so source+parity working sets (`80 x 4 KiB = 320 KiB`) stay inside L2!

### Priority 4 — ARMv9 `FEAT_SME2` Multi-Vector `LUTI4` / `LUTI2` + `ZA` Wide-Parity Engine
- Both M4 Max and M5 Max support `FEAT_SME2` with `512`-bit SVL (`64 B` per Z-vector).
- For large payloads (`>= 64 KiB` per shard) and wide parity counts (`R >= 6` in `105`, `106`, `230`, `300 32+4+4`), benchmark streaming-mode `smstart sm` / `smstop sm` entry cost (~tens of nanoseconds, negligible over `>= 64 KiB`) and evaluate `LUTI4` 4-bit table lookups + multi-vector `ZA` accumulation to compute 4–8 parity rows per single pass over source data.

### Priority 5 — Clay (`101` / `105` / `106`) Sub-Packet Gather + Pairwise PHT Fusion & Apple Hybrid Scheduling
- Precompute coalesced helper slice offsets and PHT partner indices per `wanted_mask` in Clay single-node repair so coalesced reads stream directly into pairwise transforms without intermediate sub-packet gather copies (keeping authenticated staging order intact).
- Add Darwin `sysctlbyname("hw.perflevel0.logicalcpu")` / `"hw.perflevel1.logicalcpu"` and `pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0)` awareness to benchmark & default executor helpers, and test `128 B` internal worker-slot padding inside existing workspace slack to avoid false sharing across M4/M5 coherence granules.

---

## 5. Dual-Machine Locked Benchmark Methodology & Summary (`266` Cells / Host)

All timing runs on both Apple M5 Max and `scenefit` Apple M4 Max acquired an exclusive `fcntl.flock` on `/tmp/purrfec_bench.lock` (`<= 2.5 min` per lock hold) and alternated execution order between preserved baseline binaries (`main` @ `0c17c72`) and candidate binaries (`b5ed39e`):
- **Tested Profiles:** `101` (Clay Shared16, 4 parities), `105` (Clay Shared16 R6), `106` (Clay Flat64 R6), `230` (Wide Cyclic Flat-T16 `64+16`), `300` (Sum-Rank MR LRC with Frobenius arithmetic), `301` (Cauchy LRC).
- **Throughput & Delta Convention:** Decimal GB/s (`10^9 B/s`), binary KiB shard sizes (`64 KiB`, `256 KiB`), `% delta = 100 * (baseline_time / final_time - 1)` (positive = faster).

### Direct NEON Kernel Probes (`160` shapes x `15` alternating pairs x `2` runs/host)
| Kernel Operation | Shapes | M5 Max Median | M5 Max Min | M4 Max Median | M4 Max Min |
|---|---:|---:|---:|---:|---:|
| `xor_multi_region_neon`, 4 helpers (control) | 4 | `-0.2%` | `-0.6%` | `-0.3%` | `-0.5%` |
| `xor_multi_region_neon`, 5 helpers | 4 | **`+79.2%`** | `+64.4%` | **`+75.8%`** | `+67.4%` |
| `xor_multi_region_neon`, 6 helpers | 4 | **`+85.6%`** | `+65.6%` | **`+78.6%`** | `+68.7%` |
| `xor_multi_region_neon`, 8 helpers (control) | 4 | `+1.2%` | `+0.7%` | `+1.8%` | `-1.2%` |
| `gf8_mul_add_batch_neon`, 1 row (control) | 36 | `-0.1%` | `-1.3%` | `+0.3%` | `-0.8%` |
| `gf8_mul_add_batch_neon`, 2 rows | 36 | **`+23.8%`** | `+18.1%` | **`+27.3%`** | `+11.8%` |
| `gf8_mul_add_batch_neon`, 3 rows | 36 | **`+23.6%`** | `+15.1%` | **`+22.3%`** | `+12.6%` |
| `gf8_mul_add_batch_neon`, 4 rows (control) | 36 | `+1.3%` | `+0.1%` | `+1.5%` | `-0.6%` |

### 266-Cell Primary Distribution & Repeat Follow-Up Summary
| Metric Across 266 Distinct Timed Cells | Apple M5 Max | `scenefit` Apple M4 Max |
|---|---:|---:|
| Median throughput gain above `+5%` | **67** | **46** |
| Throughput gain above `+5%` in every single pair | **37** | **39** |
| Median throughput loss exceeding `-5%` (initial 6-pair sweep) | **2** (`0` on repeat) | **0** |
| Throughput loss exceeding `-5%` in every pair | **0** | **0** |

**8- to 10-Pair Alternating Repeat Check on Flagged 64 KiB Cells:**
| Workload | Host | Initial Base us | Initial Final us | Initial Delta | Repeat Base us | Repeat Final us | Repeat Delta |
|---|---|---:|---:|---:|---:|---:|---:|
| `101` Clay `10+4` `repair_single_leaf_vtc` | M5 | 201.084 | 213.688 | -5.9% | 195.479 | 197.396 | **-1.0%** |
| `101` Clay `10+4` `repair_single_leaf_vtc` | M4 | 203.084 | 202.916 | +0.1% | 200.791 | 199.104 | **+0.8%** |
| `300` LRC `10+2+4` cold `decode_6loss_split` | M5 | 116.729 | 125.688 | -7.1% | 149.000 | 150.334 | **-0.9%** |
| `300` LRC `10+2+4` cold `decode_6loss_split` | M4 | 120.499 | 119.542 | +0.8% | 122.084 | 121.708 | **+0.3%** |
| `300` LRC `32+4+4` `repair_single_parity` | M5 | 112.978 | 110.834 | +1.9% | 111.812 | 110.688 | **+1.0%** |
| `300` LRC `32+4+4` `repair_single_parity` | M4 | 106.375 | 110.791 | -4.0% | 105.980 | 106.228 | **-0.2%** |

---

## Complete benchmark tables

### Public API encode, GB/s

| Profile and K+L+R or K+R | KiB | T | Operation | M5 base | M5 final | M5 Δ | M4 base | M4 final | M4 Δ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 101 10+4 | 64 | 1 | encode | 11.01 | 10.78 | -2.1% | 9.58 | 9.58 | 0.0% |
| 101 10+4 | 64 | 4 | encode | 24.12 | 23.87 | -1.1% | 21.30 | 20.86 | -2.1% |
| 101 10+4 | 256 | 1 | encode | 10.49 | 10.37 | -1.2% | 9.87 | 9.58 | -2.9% |
| 101 10+4 | 256 | 4 | encode | 33.22 | 33.23 | +0.0% | 29.52 | 29.31 | -0.7% |
| 105 10+6 | 64 | 1 | encode | 10.51 | 10.52 | +0.1% | 9.90 | 9.98 | +0.8% |
| 105 10+6 | 64 | 4 | encode | 23.98 | 23.58 | -1.6% | 20.71 | 20.65 | -0.3% |
| 105 10+6 | 256 | 1 | encode | 10.42 | 10.39 | -0.3% | 9.91 | 9.94 | +0.3% |
| 105 10+6 | 256 | 4 | encode | 34.16 | 33.99 | -0.5% | 31.03 | 30.48 | -1.8% |
| 106 10+6 | 64 | 1 | encode | 11.50 | 11.49 | 0.0% | 10.50 | 10.51 | +0.1% |
| 106 10+6 | 64 | 4 | encode | 25.68 | 25.41 | -1.0% | 21.86 | 21.71 | -0.7% |
| 106 10+6 | 256 | 1 | encode | 11.21 | 11.23 | +0.1% | 9.46 | 9.52 | +0.7% |
| 106 10+6 | 256 | 4 | encode | 36.18 | 35.93 | -0.7% | 29.76 | 29.84 | +0.3% |
| 230 64+16 | 64 | 1 | encode | 9.34 | 9.27 | -0.8% | 8.84 | 8.83 | -0.1% |
| 230 64+16 | 64 | 4 | encode | 28.02 | 27.90 | -0.4% | 25.36 | 25.54 | +0.7% |
| 230 64+16 | 256 | 1 | encode | 3.50 | 3.49 | -0.3% | 7.03 | 7.05 | +0.4% |
| 230 64+16 | 256 | 4 | encode | 24.37 | 24.06 | -1.3% | 23.00 | 23.14 | +0.6% |
| 300 12+2+2 | 64 | 1 | encode | 17.01 | 21.63 | +27.2% | 15.48 | 19.85 | +28.2% |
| 300 12+2+2 | 64 | 4 | encode | 33.98 | 39.04 | +14.9% | 28.45 | 33.47 | +17.6% |
| 300 12+2+2 | 256 | 1 | encode | 15.91 | 21.06 | +32.4% | 15.48 | 19.90 | +28.6% |
| 300 12+2+2 | 256 | 4 | encode | 51.20 | 63.87 | +24.7% | 47.33 | 57.74 | +22.0% |
| 300 16+2+4 | 64 | 1 | encode | 6.26 | 6.26 | +0.1% | 5.66 | 5.73 | +1.4% |
| 300 16+2+4 | 64 | 4 | encode | 19.54 | 19.71 | +0.9% | 17.37 | 17.28 | -0.5% |
| 300 16+2+4 | 256 | 1 | encode | 6.02 | 6.13 | +1.8% | 5.44 | 5.47 | +0.5% |
| 300 16+2+4 | 256 | 4 | encode | 22.44 | 22.34 | -0.4% | 19.88 | 20.01 | +0.6% |
| 300 32+4+4 | 64 | 1 | encode | 6.08 | 6.12 | +0.7% | 5.74 | 5.77 | +0.5% |
| 300 32+4+4 | 64 | 4 | encode | 21.35 | 21.25 | -0.5% | 19.43 | 19.69 | +1.3% |
| 300 32+4+4 | 256 | 1 | encode | 4.78 | 4.68 | -2.2% | 5.49 | 5.56 | +1.3% |
| 300 32+4+4 | 256 | 4 | encode | 17.29 | 16.84 | -2.6% | 20.70 | 20.88 | +0.9% |
| 301 12+2+2 | 64 | 1 | encode | 16.48 | 21.64 | +31.4% | 15.49 | 19.86 | +28.2% |
| 301 12+2+2 | 64 | 4 | encode | 34.51 | 39.16 | +13.5% | 28.45 | 33.64 | +18.3% |
| 301 12+2+2 | 256 | 1 | encode | 15.96 | 21.02 | +31.7% | 15.51 | 19.93 | +28.5% |
| 301 12+2+2 | 256 | 4 | encode | 51.27 | 63.82 | +24.5% | 47.24 | 57.52 | +21.8% |
| 301 16+2+4 | 64 | 1 | encode | 13.00 | 13.00 | +0.0% | 12.02 | 12.07 | +0.4% |
| 301 16+2+4 | 64 | 4 | encode | 33.38 | 33.11 | -0.8% | 28.12 | 28.15 | +0.1% |
| 301 16+2+4 | 256 | 1 | encode | 12.90 | 12.99 | +0.7% | 12.14 | 12.23 | +0.7% |
| 301 16+2+4 | 256 | 4 | encode | 44.72 | 44.82 | +0.2% | 39.86 | 40.40 | +1.4% |

### Single data shard repair, I/O and median CPU time

The dash marks a shootout observation for which the source reports sector-rounded bytes only. The counts were identical for both binaries and both machines.

| Profile and geometry | KiB | Helpers | Logical KiB | Sector-rounded KiB | M5 base µs | M5 final µs | M5 Δ | M4 base µs | M4 final µs | M4 Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 10+4 | 64 | 13 | 256 | 256 | 23.042 | 22.875 | +0.7% | 23.812 | 23.937 | -0.5% |
| 101 10+4 | 256 | 13 | 1024 | 1024 | 107.751 | 108.188 | -0.4% | 121.980 | 120.501 | +1.2% |
| 101 16+4 | 64 | 19 | 400 | 400 | 25.042 | 25.229 | -0.7% | 26.959 | 26.791 | +0.6% |
| 101 16+4 | 256 | 19 | 1600 | 1600 | 102.520 | 102.750 | -0.2% | 113.353 | 115.188 | -1.6% |
| 230 64+16 | 64 | 79 | 556 | 556 | 32.478 | 31.209 | +4.1% | 35.041 | 34.124 | +2.7% |
| 300 12+2+2 | 64 | 6 | 384 | 384 | 5.437 | 4.000 | +35.9% | 6.124 | 4.604 | +33.0% |
| 300 12+2+2 | 256 | 6 | 1536 | 1536 | 24.395 | 15.166 | +60.9% | 24.584 | 17.938 | +37.1% |
| 300 16+2+4 | 64 | 8 | 512 | 512 | 6.500 | 6.479 | +0.3% | 6.667 | 6.646 | +0.3% |
| 300 16+2+4 | 256 | 8 | 2048 | 2048 | 22.895 | 22.730 | +0.7% | 25.334 | 25.292 | +0.2% |
| 300 32+4+4 | 64 | 8 | 512 | 512 | 6.543 | 6.479 | +1.0% | 6.708 | 6.687 | +0.3% |
| 300 32+4+4 | 256 | 8 | 2048 | 2048 | 24.437 | 22.792 | +7.2% | 25.396 | 25.395 | +0.0% |
| 301 12+2+2 | 64 | 6 | 384 | 384 | 6.500 | 4.021 | +61.6% | 6.063 | 4.583 | +32.3% |
| 301 12+2+2 | 256 | 6 | 1536 | 1536 | 21.000 | 15.188 | +38.3% | 24.500 | 17.896 | +36.9% |
| 301 16+2+4 | 64 | 8 | 512 | 512 | 6.480 | 6.458 | +0.3% | 6.625 | 6.646 | -0.3% |
| 301 16+2+4 | 256 | 8 | 2048 | 2048 | 22.875 | 22.688 | +0.8% | 25.166 | 25.271 | -0.4% |
| 105 10+6 | 64 | 13 | — | 224 | 10.765 | 10.534 | +2.2% | 11.633 | 11.697 | -0.6% |
| 105 10+6 | 256 | 13 | — | 896 | 44.505 | 42.516 | +4.7% | 46.109 | 46.447 | -0.7% |
| 106 10+6 | 64 | 15 | — | 236 | 15.081 | 14.477 | +4.2% | 16.054 | 16.185 | -0.8% |
| 106 10+6 | 256 | 15 | — | 876 | 65.875 | 64.599 | +2.0% | 60.870 | 60.677 | +0.3% |
| 300 10+2+4 | 64 | 5 | — | 320 | 4.232 | 2.989 | +41.5% | 4.391 | 3.506 | +25.3% |
| 300 10+2+4 | 256 | 5 | — | 1280 | 16.651 | 12.067 | +38.0% | 18.395 | 14.547 | +26.5% |
| 301 10+2+4 | 64 | 5 | — | 320 | 4.169 | 2.883 | +44.6% | 4.396 | 3.454 | +27.3% |
| 301 10+2+4 | 256 | 5 | — | 1280 | 16.463 | 11.677 | +41.0% | 18.328 | 14.541 | +26.0% |

### Warm codec adapter, GB/s

| Profile and K+L+R or K+R | KiB | T | Operation | M5 base | M5 final | M5 Δ | M4 base | M4 final | M4 Δ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 101 10+4 | 64 | 1 | encode | 10.47 | 10.48 | +0.1% | 9.53 | 9.56 | +0.3% |
| 101 10+4 | 256 | 1 | encode | 9.78 | 9.71 | -0.7% | 9.15 | 9.31 | +1.8% |
| 101 16+4 | 64 | 1 | encode | 18.16 | 18.20 | +0.2% | 16.79 | 17.01 | +1.3% |
| 101 16+4 | 256 | 1 | encode | 16.18 | 16.17 | 0.0% | 15.02 | 15.15 | +0.9% |
| 230 64+16 | 64 | 1 | encode | 9.17 | 9.18 | +0.1% | 8.71 | 8.71 | +0.0% |
| 300 12+2+2 | 64 | 1 | encode | 17.14 | 21.60 | +26.0% | 15.63 | 19.83 | +26.8% |
| 300 12+2+2 | 256 | 1 | encode | 17.20 | 20.96 | +21.8% | 15.49 | 19.89 | +28.4% |
| 300 16+2+4 | 64 | 1 | encode | 6.16 | 6.33 | +2.7% | 5.84 | 5.83 | -0.2% |
| 300 16+2+4 | 256 | 1 | encode | 5.96 | 6.08 | +2.1% | 5.44 | 5.47 | +0.5% |
| 300 32+4+4 | 64 | 1 | encode | 6.03 | 6.13 | +1.6% | 5.78 | 5.78 | +0.0% |
| 300 32+4+4 | 256 | 1 | encode | 5.45 | 5.79 | +6.4% | 5.53 | 5.51 | -0.2% |
| 301 12+2+2 | 64 | 1 | encode | 17.16 | 21.53 | +25.5% | 15.77 | 19.82 | +25.6% |
| 301 12+2+2 | 256 | 1 | encode | 16.88 | 20.95 | +24.1% | 15.69 | 19.78 | +26.0% |
| 301 16+2+4 | 64 | 1 | encode | 12.94 | 13.03 | +0.7% | 12.20 | 12.30 | +0.8% |
| 301 16+2+4 | 256 | 1 | encode | 12.76 | 12.85 | +0.7% | 12.14 | 12.00 | -1.1% |
| 101 10+4 | 64 | 1 | decode_multi | 4.16 | 4.08 | -1.8% | 3.72 | 3.78 | +1.4% |
| 101 10+4 | 64 | 1 | repair_single | 2.84 | 2.86 | +0.7% | 2.75 | 2.74 | -0.5% |
| 101 10+4 | 256 | 1 | decode_multi | 3.91 | 4.00 | +2.3% | 3.56 | 3.71 | +4.3% |
| 101 10+4 | 256 | 1 | repair_single | 2.43 | 2.42 | -0.4% | 2.15 | 2.18 | +1.2% |
| 101 16+4 | 64 | 1 | decode_multi | 4.57 | 4.57 | +0.1% | 4.18 | 4.24 | +1.2% |
| 101 16+4 | 64 | 1 | repair_single | 2.62 | 2.60 | -0.7% | 2.43 | 2.45 | +0.6% |
| 101 16+4 | 256 | 1 | decode_multi | 4.16 | 4.11 | -1.1% | 3.77 | 3.83 | +1.7% |
| 101 16+4 | 256 | 1 | repair_single | 2.56 | 2.55 | -0.2% | 2.31 | 2.28 | -1.6% |
| 230 64+16 | 64 | 1 | decode_multi | 0.51 | 0.53 | +4.1% | 0.47 | 0.50 | +4.4% |
| 230 64+16 | 64 | 1 | repair_single | 2.02 | 2.10 | +4.1% | 1.87 | 1.92 | +2.7% |
| 300 12+2+2 | 64 | 1 | decode_multi | 6.71 | 7.25 | +8.1% | 5.87 | 6.38 | +8.6% |
| 300 12+2+2 | 64 | 1 | repair_single | 12.05 | 16.38 | +35.9% | 10.70 | 14.23 | +33.0% |
| 300 12+2+2 | 256 | 1 | decode_multi | 6.62 | 7.11 | +7.4% | 5.81 | 6.34 | +9.2% |
| 300 12+2+2 | 256 | 1 | repair_single | 10.75 | 17.28 | +60.9% | 10.66 | 14.61 | +37.1% |
| 300 16+2+4 | 64 | 1 | decode_multi | 1.94 | 1.96 | +0.7% | 1.83 | 1.84 | +0.3% |
| 300 16+2+4 | 64 | 1 | repair_single | 10.08 | 10.12 | +0.3% | 9.83 | 9.86 | +0.3% |
| 300 16+2+4 | 256 | 1 | decode_multi | 1.79 | 1.84 | +2.3% | 1.71 | 1.71 | +0.3% |
| 300 16+2+4 | 256 | 1 | repair_single | 11.45 | 11.53 | +0.7% | 10.35 | 10.36 | +0.2% |
| 300 32+4+4 | 64 | 1 | decode_multi | 1.11 | 1.16 | +4.6% | 1.09 | 1.10 | +0.8% |
| 300 32+4+4 | 64 | 1 | repair_single | 10.02 | 10.11 | +1.0% | 9.77 | 9.80 | +0.3% |
| 300 32+4+4 | 256 | 1 | decode_multi | 1.00 | 1.11 | +10.9% | 1.06 | 1.07 | +0.9% |
| 300 32+4+4 | 256 | 1 | repair_single | 10.73 | 11.50 | +7.2% | 10.32 | 10.32 | +0.0% |
| 301 12+2+2 | 64 | 1 | decode_multi | 6.69 | 7.23 | +8.0% | 5.95 | 6.41 | +7.6% |
| 301 12+2+2 | 64 | 1 | repair_single | 10.08 | 16.30 | +61.6% | 10.81 | 14.30 | +32.3% |
| 301 12+2+2 | 256 | 1 | decode_multi | 6.61 | 7.09 | +7.2% | 5.84 | 6.31 | +7.9% |
| 301 12+2+2 | 256 | 1 | repair_single | 12.48 | 17.26 | +38.3% | 10.70 | 14.65 | +36.9% |
| 301 16+2+4 | 64 | 1 | decode_multi | 3.72 | 4.10 | +10.2% | 3.39 | 3.74 | +10.4% |
| 301 16+2+4 | 64 | 1 | repair_single | 10.11 | 10.15 | +0.3% | 9.89 | 9.86 | -0.3% |
| 301 16+2+4 | 256 | 1 | decode_multi | 3.57 | 4.01 | +12.2% | 3.37 | 3.72 | +10.3% |
| 301 16+2+4 | 256 | 1 | repair_single | 11.46 | 11.55 | +0.8% | 10.42 | 10.37 | -0.4% |

### Warm 10+6 shootout, GB/s

| Profile and K+L+R or K+R | KiB | T | Operation | M5 base | M5 final | M5 Δ | M4 base | M4 final | M4 Δ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 105 10+6 | 64 | 1 | decode_5loss | 3.94 | 3.96 | +0.6% | 3.66 | 3.63 | -0.9% |
| 105 10+6 | 64 | 1 | decode_6loss_cyclic | 2.19 | 2.23 | +1.7% | 2.05 | 2.04 | -0.6% |
| 105 10+6 | 64 | 1 | decode_6loss_split | 6.41 | 6.57 | +2.6% | 5.92 | 5.86 | -1.0% |
| 105 10+6 | 64 | 1 | encode | 10.21 | 10.41 | +2.0% | 9.88 | 9.84 | -0.3% |
| 105 10+6 | 64 | 1 | repair_1loss_data | 60.88 | 62.21 | +2.2% | 56.34 | 56.03 | -0.6% |
| 105 10+6 | 64 | 1 | repair_1loss_par | 61.02 | 62.57 | +2.5% | 56.72 | 56.68 | -0.1% |
| 105 10+6 | 64 | 1 | repair_2loss | 32.11 | 32.77 | +2.1% | 29.70 | 29.58 | -0.4% |
| 105 10+6 | 256 | 1 | decode_5loss | 3.82 | 3.94 | +3.2% | 3.64 | 3.61 | -0.9% |
| 105 10+6 | 256 | 1 | decode_6loss_cyclic | 2.13 | 2.22 | +4.0% | 2.05 | 2.03 | -0.7% |
| 105 10+6 | 256 | 1 | decode_6loss_split | 6.25 | 6.38 | +2.1% | 5.86 | 5.87 | +0.0% |
| 105 10+6 | 256 | 1 | encode | 10.18 | 10.34 | +1.6% | 9.89 | 9.85 | -0.4% |
| 105 10+6 | 256 | 1 | repair_1loss_data | 58.90 | 61.66 | +4.7% | 56.85 | 56.44 | -0.7% |
| 105 10+6 | 256 | 1 | repair_1loss_par | 60.31 | 62.01 | +2.8% | 56.83 | 56.50 | -0.6% |
| 105 10+6 | 256 | 1 | repair_2loss | 32.00 | 32.97 | +3.0% | 30.29 | 30.15 | -0.5% |
| 106 10+6 | 64 | 1 | decode_5loss | 2.91 | 2.95 | +1.5% | 2.72 | 2.70 | -0.8% |
| 106 10+6 | 64 | 1 | decode_6loss_cyclic | 4.50 | 4.58 | +1.8% | 4.14 | 4.15 | +0.0% |
| 106 10+6 | 64 | 1 | decode_6loss_split | 2.63 | 2.69 | +2.3% | 2.47 | 2.47 | +0.0% |
| 106 10+6 | 64 | 1 | encode | 11.02 | 11.44 | +3.8% | 10.54 | 10.42 | -1.1% |
| 106 10+6 | 64 | 1 | repair_1loss_data | 43.46 | 45.27 | +4.2% | 40.82 | 40.49 | -0.8% |
| 106 10+6 | 64 | 1 | repair_1loss_par | 20.72 | 22.01 | +6.3% | 17.51 | 19.21 | +9.7% |
| 106 10+6 | 64 | 1 | repair_2loss | 17.65 | 18.03 | +2.2% | 16.74 | 16.63 | -0.7% |
| 106 10+6 | 256 | 1 | decode_5loss | 2.71 | 2.81 | +3.6% | 2.60 | 2.57 | -1.3% |
| 106 10+6 | 256 | 1 | decode_6loss_cyclic | 4.31 | 4.35 | +0.9% | 3.96 | 3.94 | -0.7% |
| 106 10+6 | 256 | 1 | decode_6loss_split | 2.62 | 2.68 | +2.4% | 2.49 | 2.48 | -0.4% |
| 106 10+6 | 256 | 1 | encode | 8.11 | 8.32 | +2.6% | 9.48 | 9.49 | +0.1% |
| 106 10+6 | 256 | 1 | repair_1loss_data | 39.79 | 40.58 | +2.0% | 43.07 | 43.20 | +0.3% |
| 106 10+6 | 256 | 1 | repair_1loss_par | 20.39 | 21.54 | +5.6% | 17.55 | 19.86 | +13.1% |
| 106 10+6 | 256 | 1 | repair_2loss | 18.22 | 18.68 | +2.6% | 17.89 | 17.81 | -0.5% |
| 300 10+2+4 | 64 | 1 | decode_5loss | 6.40 | 6.53 | +2.0% | 6.11 | 6.08 | -0.6% |
| 300 10+2+4 | 64 | 1 | decode_6loss_cyclic | 4.78 | 5.01 | +4.8% | 4.66 | 4.65 | -0.3% |
| 300 10+2+4 | 64 | 1 | decode_6loss_split | 5.87 | 6.06 | +3.2% | 5.67 | 5.64 | -0.5% |
| 300 10+2+4 | 64 | 1 | encode | 6.01 | 6.37 | +5.9% | 5.76 | 5.83 | +1.2% |
| 300 10+2+4 | 64 | 1 | repair_1loss_data | 154.88 | 219.22 | +41.5% | 149.25 | 186.95 | +25.3% |
| 300 10+2+4 | 64 | 1 | repair_2loss | 18.02 | 18.78 | +4.3% | 17.66 | 17.50 | -0.9% |
| 300 10+2+4 | 256 | 1 | decode_5loss | 6.16 | 6.34 | +2.9% | 6.01 | 5.99 | -0.3% |
| 300 10+2+4 | 256 | 1 | decode_6loss_cyclic | 4.33 | 4.56 | +5.4% | 4.43 | 4.44 | +0.2% |
| 300 10+2+4 | 256 | 1 | decode_6loss_split | 5.72 | 5.93 | +3.7% | 5.46 | 5.44 | -0.3% |
| 300 10+2+4 | 256 | 1 | encode | 4.93 | 5.18 | +5.0% | 5.45 | 5.55 | +1.8% |
| 300 10+2+4 | 256 | 1 | repair_1loss_data | 157.43 | 217.23 | +38.0% | 142.50 | 180.20 | +26.5% |
| 300 10+2+4 | 256 | 1 | repair_2loss | 17.88 | 18.47 | +3.3% | 17.26 | 17.26 | +0.0% |
| 301 10+2+4 | 64 | 1 | decode_5loss | 12.60 | 14.90 | +18.2% | 11.48 | 13.74 | +19.7% |
| 301 10+2+4 | 64 | 1 | decode_6loss_cyclic | 8.51 | 10.84 | +27.3% | 7.80 | 9.98 | +28.1% |
| 301 10+2+4 | 64 | 1 | decode_6loss_split | 11.57 | 12.07 | +4.4% | 11.22 | 11.21 | 0.0% |
| 301 10+2+4 | 64 | 1 | encode | 12.31 | 13.40 | +8.8% | 11.92 | 12.35 | +3.6% |
| 301 10+2+4 | 64 | 1 | repair_1loss_data | 157.18 | 227.32 | +44.6% | 149.08 | 189.77 | +27.3% |
| 301 10+2+4 | 64 | 1 | repair_2loss | 30.67 | 31.47 | +2.6% | 28.15 | 28.05 | -0.4% |
| 301 10+2+4 | 256 | 1 | decode_5loss | 12.23 | 14.67 | +20.0% | 11.34 | 13.67 | +20.6% |
| 301 10+2+4 | 256 | 1 | decode_6loss_cyclic | 8.21 | 10.66 | +29.9% | 7.69 | 9.89 | +28.5% |
| 301 10+2+4 | 256 | 1 | decode_6loss_split | 11.62 | 12.05 | +3.7% | 11.23 | 11.21 | -0.3% |
| 301 10+2+4 | 256 | 1 | encode | 12.27 | 12.95 | +5.6% | 11.90 | 12.32 | +3.5% |
| 301 10+2+4 | 256 | 1 | repair_1loss_data | 159.23 | 224.50 | +41.0% | 143.03 | 180.27 | +26.0% |
| 301 10+2+4 | 256 | 1 | repair_2loss | 29.00 | 29.77 | +2.7% | 27.31 | 27.37 | +0.2% |

### Cold 10+6 shootout, GB/s

| Profile and K+L+R or K+R | KiB | T | Operation | M5 base | M5 final | M5 Δ | M4 base | M4 final | M4 Δ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 105 10+6 | 64 | 1 | decode_5loss | 3.32 | 3.29 | -0.9% | 3.18 | 3.16 | -0.7% |
| 105 10+6 | 64 | 1 | decode_6loss_cyclic | 1.97 | 1.98 | +0.1% | 1.86 | 1.86 | -0.1% |
| 105 10+6 | 64 | 1 | decode_6loss_split | 4.95 | 4.92 | -0.6% | 4.72 | 4.71 | -0.2% |
| 105 10+6 | 64 | 1 | encode | 8.56 | 8.60 | +0.5% | 7.94 | 7.97 | +0.4% |
| 105 10+6 | 64 | 1 | repair_1loss_data | 37.95 | 38.13 | +0.5% | 37.14 | 36.71 | -1.2% |
| 105 10+6 | 64 | 1 | repair_1loss_par | 37.76 | 38.22 | +1.2% | 37.01 | 37.05 | +0.1% |
| 105 10+6 | 64 | 1 | repair_2loss | 22.57 | 22.85 | +1.2% | 21.31 | 21.55 | +1.1% |
| 105 10+6 | 256 | 1 | decode_5loss | 3.22 | 3.20 | -0.6% | 3.22 | 3.19 | -0.9% |
| 105 10+6 | 256 | 1 | decode_6loss_cyclic | 1.91 | 1.91 | -0.2% | 1.87 | 1.88 | +0.8% |
| 105 10+6 | 256 | 1 | decode_6loss_split | 4.63 | 4.51 | -2.6% | 4.73 | 4.77 | +0.8% |
| 105 10+6 | 256 | 1 | encode | 8.07 | 8.14 | +0.8% | 8.31 | 8.30 | -0.1% |
| 105 10+6 | 256 | 1 | repair_1loss_data | 40.24 | 39.73 | -1.3% | 40.85 | 41.03 | +0.4% |
| 105 10+6 | 256 | 1 | repair_1loss_par | 40.09 | 39.81 | -0.7% | 41.04 | 41.28 | +0.6% |
| 105 10+6 | 256 | 1 | repair_2loss | 24.83 | 24.56 | -1.1% | 24.11 | 24.38 | +1.1% |
| 106 10+6 | 64 | 1 | decode_5loss | 2.79 | 2.79 | -0.1% | 2.55 | 2.54 | -0.4% |
| 106 10+6 | 64 | 1 | decode_6loss_cyclic | 4.08 | 4.11 | +0.7% | 3.83 | 3.81 | -0.7% |
| 106 10+6 | 64 | 1 | decode_6loss_split | 2.55 | 2.54 | -0.2% | 2.33 | 2.34 | +0.2% |
| 106 10+6 | 64 | 1 | encode | 9.45 | 9.64 | +2.0% | 9.09 | 9.12 | +0.3% |
| 106 10+6 | 64 | 1 | repair_1loss_data | 33.25 | 33.97 | +2.2% | 32.23 | 31.87 | -1.1% |
| 106 10+6 | 64 | 1 | repair_1loss_par | 17.62 | 19.04 | +8.0% | 16.31 | 18.15 | +11.3% |
| 106 10+6 | 64 | 1 | repair_2loss | 14.80 | 15.17 | +2.5% | 14.39 | 14.56 | +1.2% |
| 106 10+6 | 256 | 1 | decode_5loss | 2.64 | 2.65 | +0.2% | 2.40 | 2.40 | -0.1% |
| 106 10+6 | 256 | 1 | decode_6loss_cyclic | 3.91 | 3.96 | +1.2% | 3.56 | 3.58 | +0.6% |
| 106 10+6 | 256 | 1 | decode_6loss_split | 2.52 | 2.51 | -0.3% | 2.30 | 2.31 | +0.4% |
| 106 10+6 | 256 | 1 | encode | 9.21 | 9.29 | +0.8% | 8.53 | 8.51 | -0.2% |
| 106 10+6 | 256 | 1 | repair_1loss_data | 38.74 | 38.48 | -0.7% | 35.68 | 36.01 | +0.9% |
| 106 10+6 | 256 | 1 | repair_1loss_par | 18.44 | 20.30 | +10.1% | 16.71 | 19.12 | +14.4% |
| 106 10+6 | 256 | 1 | repair_2loss | 15.90 | 15.84 | -0.4% | 15.14 | 15.19 | +0.3% |
| 300 10+2+4 | 64 | 1 | decode_5loss | 6.03 | 6.27 | +4.1% | 5.82 | 5.78 | -0.7% |
| 300 10+2+4 | 64 | 1 | decode_6loss_cyclic | 4.65 | 4.53 | -2.5% | 4.53 | 4.52 | -0.2% |
| 300 10+2+4 | 64 | 1 | decode_6loss_split | 5.61 | 5.21 | -7.1% | 5.44 | 5.48 | +0.8% |
| 300 10+2+4 | 64 | 1 | encode | 6.00 | 6.07 | +1.2% | 5.64 | 5.78 | +2.4% |
| 300 10+2+4 | 64 | 1 | repair_1loss_data | 129.45 | 146.30 | +13.0% | 120.98 | 139.81 | +15.6% |
| 300 10+2+4 | 64 | 1 | repair_2loss | 17.47 | 17.67 | +1.2% | 16.76 | 16.17 | -3.5% |
| 300 10+2+4 | 256 | 1 | decode_5loss | 6.16 | 6.07 | -1.3% | 5.87 | 5.91 | +0.6% |
| 300 10+2+4 | 256 | 1 | decode_6loss_cyclic | 4.55 | 4.47 | -1.9% | 4.36 | 4.40 | +0.9% |
| 300 10+2+4 | 256 | 1 | decode_6loss_split | 5.69 | 5.62 | -1.1% | 5.31 | 5.35 | +0.8% |
| 300 10+2+4 | 256 | 1 | encode | 5.76 | 5.69 | -1.2% | 5.44 | 5.53 | +1.7% |
| 300 10+2+4 | 256 | 1 | repair_1loss_data | 146.49 | 173.80 | +18.6% | 128.27 | 163.20 | +27.2% |
| 300 10+2+4 | 256 | 1 | repair_2loss | 17.85 | 17.76 | -0.5% | 17.02 | 17.08 | +0.3% |
| 301 10+2+4 | 64 | 1 | decode_5loss | 12.15 | 14.16 | +16.6% | 11.10 | 13.36 | +20.4% |
| 301 10+2+4 | 64 | 1 | decode_6loss_cyclic | 8.43 | 10.38 | +23.1% | 7.57 | 9.77 | +29.1% |
| 301 10+2+4 | 64 | 1 | decode_6loss_split | 11.53 | 11.69 | +1.3% | 10.77 | 10.92 | +1.4% |
| 301 10+2+4 | 64 | 1 | encode | 12.19 | 12.38 | +1.6% | 11.41 | 11.81 | +3.5% |
| 301 10+2+4 | 64 | 1 | repair_1loss_data | 132.73 | 149.08 | +12.3% | 125.32 | 153.46 | +22.5% |
| 301 10+2+4 | 64 | 1 | repair_2loss | 28.21 | 28.16 | -0.2% | 26.41 | 26.24 | -0.7% |
| 301 10+2+4 | 256 | 1 | decode_5loss | 12.65 | 14.53 | +14.8% | 11.19 | 13.61 | +21.6% |
| 301 10+2+4 | 256 | 1 | decode_6loss_cyclic | 8.30 | 10.50 | +26.4% | 7.66 | 9.90 | +29.2% |
| 301 10+2+4 | 256 | 1 | decode_6loss_split | 11.86 | 11.88 | +0.2% | 11.18 | 11.19 | +0.1% |
| 301 10+2+4 | 256 | 1 | encode | 11.91 | 12.38 | +4.0% | 11.25 | 11.65 | +3.5% |
| 301 10+2+4 | 256 | 1 | repair_1loss_data | 147.51 | 179.50 | +21.7% | 127.88 | 162.99 | +27.5% |
| 301 10+2+4 | 256 | 1 | repair_2loss | 29.17 | 29.29 | +0.4% | 26.76 | 26.70 | -0.2% |

### Additional recovery cases, GB/s

| Profile and K+L+R or K+R | KiB | T | Operation | M5 base | M5 final | M5 Δ | M4 base | M4 final | M4 Δ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 101 10+4 | 64 | 1 | decode_quad_2grp | 0.95 | 0.95 | +0.1% | 0.86 | 0.82 | -4.2% |
| 101 10+4 | 64 | 1 | decode_quad_4grp | 0.92 | 0.91 | -0.7% | 0.83 | 0.84 | +1.1% |
| 101 10+4 | 64 | 1 | decode_triple_3grp | 0.89 | 0.89 | -0.8% | 0.78 | 0.81 | +2.9% |
| 101 10+4 | 64 | 1 | decode_triple_singular_prefix | 1.04 | 1.05 | +0.4% | 0.91 | 0.91 | -0.7% |
| 101 10+4 | 64 | 1 | heal_auth_ec | 0.03 | 0.04 | +1.6% | 0.03 | 0.03 | +1.7% |
| 101 10+4 | 64 | 1 | repair_pair_cross_group | 0.73 | 0.71 | -2.3% | 0.64 | 0.66 | +2.6% |
| 101 10+4 | 64 | 1 | repair_pair_same_group | 1.22 | 1.24 | +1.5% | 1.06 | 1.09 | +2.8% |
| 101 10+4 | 64 | 1 | repair_single_leaf_vtc | 0.33 | 0.31 | -5.9% | 0.32 | 0.32 | +0.1% |
| 101 10+4 | 64 | 1 | repair_single_parity | 3.13 | 3.07 | -1.8% | 2.96 | 2.92 | -1.3% |
| 101 10+4 | 256 | 1 | decode_quad_2grp | 0.98 | 0.97 | -0.9% | 0.87 | 0.87 | -0.4% |
| 101 10+4 | 256 | 1 | decode_quad_4grp | 0.93 | 0.94 | +0.6% | 0.85 | 0.88 | +4.0% |
| 101 10+4 | 256 | 1 | decode_triple_3grp | 0.90 | 0.91 | +0.8% | 0.82 | 0.84 | +2.8% |
| 101 10+4 | 256 | 1 | decode_triple_singular_prefix | 1.03 | 1.03 | -0.3% | 0.91 | 0.93 | +2.3% |
| 101 10+4 | 256 | 1 | heal_auth_ec | 0.03 | 0.04 | +5.1% | 0.03 | 0.03 | +2.5% |
| 101 10+4 | 256 | 1 | repair_pair_cross_group | 0.72 | 0.73 | +1.3% | 0.66 | 0.69 | +4.8% |
| 101 10+4 | 256 | 1 | repair_pair_same_group | 1.21 | 1.20 | -1.1% | 1.09 | 1.13 | +3.6% |
| 101 10+4 | 256 | 1 | repair_single_leaf_vtc | 0.32 | 0.32 | -2.1% | 0.31 | 0.32 | +1.5% |
| 101 10+4 | 256 | 1 | repair_single_parity | 2.59 | 2.59 | -0.3% | 2.28 | 2.30 | +0.9% |
| 101 16+4 | 64 | 1 | decode_quad_2grp | 0.88 | 0.88 | +0.1% | 0.77 | 0.78 | +2.4% |
| 101 16+4 | 64 | 1 | decode_quad_4grp | 0.80 | 0.80 | -0.1% | 0.75 | 0.74 | -1.6% |
| 101 16+4 | 64 | 1 | decode_triple_3grp | 0.76 | 0.76 | +0.1% | 0.69 | 0.69 | +1.4% |
| 101 16+4 | 64 | 1 | decode_triple_singular_prefix | 0.88 | 0.86 | -2.9% | 0.76 | 0.75 | -0.7% |
| 101 16+4 | 64 | 1 | heal_auth_ec | 0.02 | 0.02 | +2.0% | 0.02 | 0.02 | +1.9% |
| 101 16+4 | 64 | 1 | repair_pair_cross_group | 0.63 | 0.64 | +1.1% | 0.57 | 0.58 | +1.8% |
| 101 16+4 | 64 | 1 | repair_pair_same_group | 1.06 | 1.03 | -3.3% | 0.92 | 0.92 | -0.1% |
| 101 16+4 | 64 | 1 | repair_single_leaf_vtc | 0.33 | 0.33 | +0.5% | 0.31 | 0.32 | +2.3% |
| 101 16+4 | 64 | 1 | repair_single_parity | 2.63 | 2.61 | -0.8% | 2.44 | 2.46 | +0.9% |
| 101 16+4 | 256 | 1 | decode_quad_2grp | 0.88 | 0.88 | +0.2% | 0.79 | 0.78 | -0.7% |
| 101 16+4 | 256 | 1 | decode_quad_4grp | 0.82 | 0.82 | -0.7% | 0.78 | 0.77 | -2.3% |
| 101 16+4 | 256 | 1 | decode_triple_3grp | 0.77 | 0.76 | -1.1% | 0.70 | 0.69 | -1.4% |
| 101 16+4 | 256 | 1 | decode_triple_singular_prefix | 0.86 | 0.85 | -1.7% | 0.78 | 0.77 | -1.0% |
| 101 16+4 | 256 | 1 | heal_auth_ec | 0.02 | 0.02 | +9.0% | 0.02 | 0.02 | +3.0% |
| 101 16+4 | 256 | 1 | repair_pair_cross_group | 0.63 | 0.64 | +0.5% | 0.57 | 0.58 | +1.9% |
| 101 16+4 | 256 | 1 | repair_pair_same_group | 1.03 | 1.02 | -0.8% | 0.89 | 0.91 | +1.6% |
| 101 16+4 | 256 | 1 | repair_single_leaf_vtc | 0.33 | 0.33 | -0.7% | 0.31 | 0.32 | +2.3% |
| 101 16+4 | 256 | 1 | repair_single_parity | 2.54 | 2.55 | +0.2% | 2.27 | 2.30 | +1.2% |
| 230 64+16 | 64 | 1 | heal_auth_ec | 0.01 | 0.01 | +8.4% | 0.01 | 0.01 | +1.3% |
| 230 64+16 | 64 | 1 | repair_pair_cross_group | 1.46 | 1.46 | +0.3% | 1.36 | 1.37 | +0.4% |
| 230 64+16 | 64 | 1 | repair_pair_same_group | 0.34 | 0.35 | +1.7% | 0.32 | 0.33 | +3.0% |
| 230 64+16 | 64 | 1 | repair_single_leaf_vtc | 0.29 | 0.29 | +1.5% | 0.27 | 0.28 | +3.0% |
| 230 64+16 | 64 | 1 | repair_single_parity | 2.17 | 2.26 | +4.5% | 1.98 | 2.04 | +3.1% |
| 300 12+2+2 | 64 | 1 | heal_auth_ec | 0.02 | 0.02 | +2.5% | 0.01 | 0.02 | +1.8% |
| 300 12+2+2 | 64 | 1 | repair_pair_cross_group | 12.66 | 16.87 | +33.2% | 11.00 | 14.94 | +35.9% |
| 300 12+2+2 | 64 | 1 | repair_pair_same_group | 5.38 | 5.60 | +4.2% | 4.73 | 4.93 | +4.2% |
| 300 12+2+2 | 64 | 1 | repair_single_parity | 3.48 | 3.50 | +0.3% | 3.07 | 3.07 | +0.1% |
| 300 12+2+2 | 256 | 1 | heal_auth_ec | 0.01 | 0.02 | +7.3% | 0.01 | 0.02 | +1.7% |
| 300 12+2+2 | 256 | 1 | repair_pair_cross_group | 12.86 | 16.43 | +27.7% | 11.02 | 15.28 | +38.7% |
| 300 12+2+2 | 256 | 1 | repair_pair_same_group | 5.29 | 5.52 | +4.5% | 4.67 | 4.88 | +4.5% |
| 300 12+2+2 | 256 | 1 | repair_single_parity | 3.33 | 3.38 | +1.4% | 3.04 | 3.05 | +0.4% |
| 300 16+2+4 | 64 | 1 | heal_auth_ec | 0.01 | 0.01 | +3.2% | 0.01 | 0.01 | +1.5% |
| 300 16+2+4 | 64 | 1 | repair_pair_cross_group | 10.88 | 10.81 | -0.7% | 9.94 | 9.97 | +0.3% |
| 300 16+2+4 | 64 | 1 | repair_pair_same_group | 2.27 | 2.26 | -0.2% | 2.15 | 2.15 | 0.0% |
| 300 16+2+4 | 64 | 1 | repair_single_parity | 1.28 | 1.29 | +0.9% | 1.21 | 1.21 | +0.0% |
| 300 16+2+4 | 256 | 1 | heal_auth_ec | 0.01 | 0.01 | +6.3% | 0.01 | 0.01 | +1.3% |
| 300 16+2+4 | 256 | 1 | repair_pair_cross_group | 11.34 | 11.37 | +0.2% | 10.34 | 10.38 | +0.4% |
| 300 16+2+4 | 256 | 1 | repair_pair_same_group | 2.24 | 2.25 | +0.4% | 2.14 | 2.15 | +0.2% |
| 300 16+2+4 | 256 | 1 | repair_single_parity | 1.08 | 1.14 | +5.0% | 1.09 | 1.10 | +0.5% |
| 300 32+4+4 | 64 | 1 | heal_auth_ec | 0.00 | 0.01 | +8.7% | 0.01 | 0.01 | +1.7% |
| 300 32+4+4 | 64 | 1 | repair_pair_cross_group | 10.76 | 10.81 | +0.5% | 9.92 | 10.00 | +0.8% |
| 300 32+4+4 | 64 | 1 | repair_pair_same_group | 1.21 | 1.21 | +0.3% | 1.15 | 1.15 | +0.0% |
| 300 32+4+4 | 64 | 1 | repair_single_parity | 0.58 | 0.59 | +1.9% | 0.62 | 0.59 | -4.0% |
| 300 32+4+4 | 256 | 1 | heal_auth_ec | 0.00 | 0.01 | +11.1% | 0.01 | 0.01 | +0.8% |
| 300 32+4+4 | 256 | 1 | repair_pair_cross_group | 10.45 | 11.38 | +8.9% | 10.33 | 10.39 | +0.5% |
| 300 32+4+4 | 256 | 1 | repair_pair_same_group | 1.11 | 1.21 | +8.1% | 1.15 | 1.16 | +0.7% |
| 300 32+4+4 | 256 | 1 | repair_single_parity | 0.50 | 0.54 | +9.5% | 0.57 | 0.57 | -0.1% |
| 301 12+2+2 | 64 | 1 | heal_auth_ec | 0.03 | 0.03 | +3.5% | 0.03 | 0.03 | +1.2% |
| 301 12+2+2 | 64 | 1 | repair_pair_cross_group | 12.58 | 16.73 | +33.0% | 11.10 | 14.87 | +34.0% |
| 301 12+2+2 | 64 | 1 | repair_pair_same_group | 5.37 | 5.58 | +4.0% | 4.81 | 4.92 | +2.3% |
| 301 12+2+2 | 64 | 1 | repair_single_parity | 3.49 | 3.48 | -0.1% | 3.09 | 3.07 | -0.7% |
| 301 12+2+2 | 256 | 1 | heal_auth_ec | 0.03 | 0.03 | +8.5% | 0.03 | 0.03 | +1.3% |
| 301 12+2+2 | 256 | 1 | repair_pair_cross_group | 12.81 | 16.77 | +30.9% | 11.03 | 15.28 | +38.5% |
| 301 12+2+2 | 256 | 1 | repair_pair_same_group | 5.28 | 5.52 | +4.5% | 4.74 | 4.84 | +2.2% |
| 301 12+2+2 | 256 | 1 | repair_single_parity | 3.33 | 3.41 | +2.5% | 3.05 | 3.04 | -0.3% |
| 301 16+2+4 | 64 | 1 | heal_auth_ec | 0.02 | 0.02 | +4.0% | 0.02 | 0.02 | +0.2% |
| 301 16+2+4 | 64 | 1 | repair_pair_cross_group | 10.90 | 10.87 | -0.3% | 9.92 | 9.94 | +0.1% |
| 301 16+2+4 | 64 | 1 | repair_pair_same_group | 3.99 | 4.05 | +1.5% | 3.71 | 3.69 | -0.5% |
| 301 16+2+4 | 64 | 1 | repair_single_parity | 2.61 | 2.60 | -0.4% | 2.34 | 2.32 | -0.8% |
| 301 16+2+4 | 256 | 1 | heal_auth_ec | 0.02 | 0.02 | +6.8% | 0.02 | 0.02 | -0.3% |
| 301 16+2+4 | 256 | 1 | repair_pair_cross_group | 11.07 | 11.36 | +2.6% | 10.43 | 10.35 | -0.8% |
| 301 16+2+4 | 256 | 1 | repair_pair_same_group | 3.94 | 4.01 | +1.9% | 3.77 | 3.69 | -2.0% |
| 301 16+2+4 | 256 | 1 | repair_single_parity | 2.47 | 2.54 | +2.7% | 2.29 | 2.27 | -0.9% |

---

## 6. Intel / x86_64 Follow-Up Findings

From the cross-repository Intel / `x86_64` port audit (note: Lynx's `x86_64` CPUID / `XGETBV` / MSVC `/arch:` gating in `src/core/lynx_cpu.cpp:245-272` is already well-hardened, gating `FMA`, `F16C`, `BMI1`, `BMI2`, `LZCNT`, `POPCNT`, `MOVBE`, and `AVX512CD`):

1. **P1 — Missing `AVX2`, `AVX2_GFNI`, and `SSSE3` Fused Clay $`r = 6`$ ASR RS Encode Path (`src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp:115-134`, `src/profiles/clay_r6/clay_r6_engine.cpp:795,1423,1982,2524,2566`):**
   - `clay_r6_asr_rs_for_isa()` currently wires only `LYNX_ISA_SCALAR`, `LYNX_ISA_AVX512`, `LYNX_ISA_AVX512_GFNI`, and `LYNX_ISA_NEON`, returning `nullptr` for `LYNX_ISA_SSSE3`, `LYNX_ISA_AVX2`, and `LYNX_ISA_AVX2_GFNI`.
   - As a result, all non-AVX-512 Intel client CPUs (Haswell through 12th–15th Gen Alder / Raptor / Arrow / Lunar Lake) miss the $`k \gt 10`$ fused ASR RS encode fastpath in `clay_r6_engine.cpp` and fall back to multi-call `run_matvec`. Wiring `AVX2_GFNI` (`vgf2p8affineqb` / `vgf2p8mulb`), `AVX2` (`vpshufb`), and `SSSE3` into `clay_r6_asr_rs_for_isa()` closes this gap.
2. **P1/P2 — Guard `tests/audit_isa.py` for Intel `x86_64` macOS Mach-O Builds (`tests/audit_isa.py:1818,1899-1903`):**
   - Linux `x86_64` ELF builds are completely unaffected, but `mach = sys.platform == "darwin"` at `tests/audit_isa.py:1818` currently assumes every Darwin build is `arm64`, which would reject `SSSE3` / `AVX2` / `AVX512` `.o` files (`Unexpected {tier} object in arm64 build` at `:1900`) on an Intel `x86_64` macOS runner.
   - Gate `arm64` Mach-O auditing on Mach-O `cputype` (`ARM64` vs `X86_64`) or CMake target architecture rather than `sys.platform == "darwin"` alone.
3. **Cross-Platform Win Already Active on Intel `x86_64` (`b5ed39e`):**
   - All 9 stack-frame reductions in Commit 1 (`src/api/lynx_api.cpp`, `src/io/lynx_io_coalescer.cpp`, `src/profiles/cyclic/cyclic_engine.cpp`, and `src/profiles/cyclic/transpose_flat_t16.cpp`, bringing every individual `-O2` frame to $`\le 12{,}192`$ B) are architecture-independent and directly lower stack footprint on Intel `x86_64` Linux and Windows builds.
4. **P2 — 256-Bit `VPCLMULQDQ` Disabled in `AVX2_GFNI` on Intel 12th–15th Gen Client CPUs (`CMakeLists.txt:246-256`, `src/core/lynx_cpu.cpp:259`):**
   - `_lynx_x86_avx2_gfni_flags` currently passes `-mgfni -mpclmul -mno-vpclmulqdq` (`CMakeLists.txt:254-256`) and `lynx_cpu.cpp:259` checks only `has_gfni && has_pclmul`.
   - Intel Alder / Raptor / Arrow / Lunar Lake client CPUs support 256-bit VEX `VPCLMULQDQ` alongside `AVX2 + GFNI` (without `AVX-512`); enabling `-mvpclmulqdq` (when `has_vpclmulqdq` is set, or via an `AVX2_GFNI` sub-gate since all Intel `GFNI + AVX2` silicon also implements `VPCLMULQDQ` — verify AMD/Intel CPUID matrix) unlocks 2x wider carryless products.
5. **P2/P3 — Intel Hybrid P+E Core Scheduling (Alder / Raptor / Arrow Lake on Linux & Windows):**
   - Like Apple M4 Max (`12P + 4E`), Intel 12th–15th Gen hybrid CPUs mix high-throughput P-cores with lower-frequency E-cores, and Lynx currently has no Linux (`/sys/devices/cpu_core/cpus` vs `/sys/devices/cpu_atom/cpus`, `CPUID` leaf `0x1A`) or Windows (`GetLogicalProcessorInformationEx` `EfficiencyClass`) hybrid topology awareness in benchmark/executor helpers. Equal static shard partitioning across P+E threads stalls at barriers on the slowest E-core; prefer P-core worker counts or dynamic atomic work-stealing.
6. **P2/P3 — `AVX512` vs `AVX2_GFNI` Priority & Short-Burst ZMM Frequency Licensing (`src/core/lynx_cpu.cpp:286-294`):**
   - `detect_host_isa()` currently ranks `LYNX_ISA_AVX512` (split-nibble `vpshufb`) ahead of `LYNX_ISA_AVX2_GFNI` (`vgf2p8mulb` / `vgf2p8affineqb`); while virtually all `GFNI`+`AVX512` CPUs select `LYNX_ISA_AVX512_GFNI` first, on Skylake-X / Cascade Lake / Ice Lake Xeons short ZMM bursts (`<= 4 KiB` strips) can incur AVX-512 frequency licensing transitions where 256-bit `YMM` (`AVX512VL` `vpternlogd` + `vgf2p8*` without `ZMM`) avoids downclocking.

