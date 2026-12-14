# Lynx

Storage-native C11 and C++20 erasure-coding library designed for low repair I/O, explicit physical read/write scheduling, zero hidden heap allocations, and verified silent-corruption recovery across distributed storage systems.

## Status (Phase 0 Bootstrap)

This repository currently provides the locked Phase 0 (`A0`) foundation:

- **Locked C11 / C++20 Public ABI:** [`include/lynx/lynx.h`](include/lynx/lynx.h) (`47` exported C11 entry points, `38` zero-implicit-padding ABI records across LP64/LLP64/ILP32/ARMv7/AArch64) and [`include/lynx/lynx.hpp`](include/lynx/lynx.hpp) (zero-overhead `noexcept` RAII and `std::span` wrappers).
- **Multi-ISA Per-TU Isolation Scaffold:** Strict baseline x86-64/ARM64/non-vectorized scalar compilation (`-fno-exceptions -fno-rtti -fno-lto`) with isolated SIMD leaf translation units (`SSSE3`, `AVX2`, `AVX2_GFNI`, `AVX512`, `AVX512_GFNI` on x86-64; `NEON` on ARM64 with Linux `getauxval(AT_HWCAP)` / Apple Silicon AdvSIMD detection). On x86-64 ELF builds, [`tests/audit_isa.py`](tests/audit_isa.py) verifies per-TU instruction isolation, strict scalar purity, zero COMDAT/weak/constructor emission, and the exact 47-symbol dynamic ABI.
- **Wire Descriptor & Profile Discovery:** Canonical 64-byte little-endian wire packing/unpacking (`lynx_wire_pack`, `lynx_wire_unpack`, `lynx_inspect_wire`), SHA-256 wire hashing, `lynx_describe`, `lynx_recommend_profile`, and `lynx_xor_diff`. Remaining profile encode/repair/scrub/correction kernels are staged for Tracks `A1`–`D2` and return `LYNX_UNSUPPORTED` (with mandatory `LYNX_AUTH_REQUIRED` pre-read checks enforced on authenticated error-correction modes).
- **Machine-Checked Lean 4 Formalization:** [`proofs/transposed_parity_mds/`](proofs/transposed_parity_mds/) contains the complete 19-theorem Lean `v4.35.0-rc2` + Mathlib formalization of Transposed-Parity MDS array codes (`Flat T16`, `Flat T8`, `Rack T8`), verified across Lean, `nanoda`, and `con-ron` — also published at root on orphan branch [`palomar/transposed-parity-mds`](https://github.com/catid/lynx/tree/palomar/transposed-parity-mds) for Palomar Registry submission.

## Active `v1.0` Persistent Profile Registry

| Family | Profile ID | Constant | Summary |
|---:|---:|---|---|
| `1` (`CLAY`) | `100` | `LYNX_PROFILE_CLAY_STANDARD` | Coupled-layer Clay MSR (`R` in `{2, 3, 4}`) |
| `1` (`CLAY`) | `101` | `LYNX_CLAY_SHARED16` | 16-subpacket shared coupled-layer MSR (`R = 4`) |
| `2` (`WIDE`) | `201` | `LYNX_PROFILE_CYCLIC_DFT_G3` | Odd-Abelian grouped cyclic MDS (`alpha = 225`) |
| `2` (`WIDE`) | `202` | `LYNX_PROFILE_CYCLIC_DFT_G4` | Odd-Abelian grouped cyclic MDS (`alpha = 3375`) |
| `2` (`WIDE`) | `211` | `LYNX_PROFILE_CYCLIC_F2_255` | Cyclotomic binary ring MDS (`p = 255, alpha = 128`) |
| `2` (`WIDE`) | `212` | `LYNX_PROFILE_CYCLIC_F2_257` | Cyclotomic binary ring MDS (`p = 257, alpha = 256`) |
| `2` (`WIDE`) | `213` | `LYNX_PROFILE_CYCLIC_F2_4369` | Cyclotomic binary ring MDS (`p = 4369, alpha = 4096`) |
| `2` (`WIDE`) | `230` | `LYNX_PROFILE_TRANSPOSE_FLAT_T16` | Flat 16-plane transposed-parity MDS (`64+16`) |
| `3` (`LRC`) | `300` | `LYNX_LRC_MR_SUMRANK` | Maximally recoverable Sum-Rank LRC (`alpha = 1`) |
| `3` (`LRC`) | `301` | `LYNX_LRC_CAUCHY_OPT_DIST` | 1-byte optimal-distance Cauchy LRC (`d = h + 2`) |
| `3` (`LRC`) | `305` | `LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED` | Certified 1-byte `GF(2^8)` exact PMDS (`h = 3`) |
| `3` (`LRC`) | `308` | `LYNX_PROFILE_LRC_1BYTE_H4_ORBIT` | 1-byte `GF(2^8)` `16+2+4` exact MR (`alpha = 1`) |
| `3` (`LRC`) | `309` | `LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4` | 1-byte `GF(2^8)` `16+2+4` exact MR (`alpha = 4`, `10S` pair) |

Reserved `TIER-B` profile IDs (`102`–`104`, `203`–`205`, `220`–`225`, `231`–`232`, `302`–`304`, `306`–`307`, `310`, `400`–`401`) return `LYNX_UNSUPPORTED` in `v1.0`.

## Building and Testing

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

On x86-64 ELF hosts, run the per-TU ISA isolation, scalar purity, and 47-symbol ABI auditor:

```bash
python3 -B tests/audit_isa.py --self-test
python3 -B tests/audit_isa.py --build-dir build --hooks-off --require-shared --check-linked-elfs
```

To build with AddressSanitizer and UndefinedBehaviorSanitizer:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLYNX_ENABLE_SANITIZERS=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

## License

Lynx library source code is licensed under the 3-Clause BSD License; see [`License.md`](License.md).
The Lean 4 formalization under [`proofs/transposed_parity_mds/`](proofs/transposed_parity_mds/) is licensed under the Apache-2.0 License per Palomar Registry requirements; see [`proofs/transposed_parity_mds/LICENSE`](proofs/transposed_parity_mds/LICENSE).
