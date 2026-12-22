/*
 * lynx_internal.hpp — Internal baseline, 7-ISA kernel & engine interfaces for Lynx.
 *
 * Strictly zero inline function definitions or templates in this header so every
 * library TU emits 0 .text COMDAT groups and 0 WEAK/UNIQUE FUNC symbols even at -O0.
 */

#ifndef LYNX_INTERNAL_HPP
#define LYNX_INTERNAL_HPP

#include "lynx/lynx.h"

#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#define LYNX_NOINLINE __declspec(noinline)
#define LYNX_RESTRICT __restrict
#define LYNX_COMPILER_BARRIER() _ReadWriteBarrier()
#define LYNX_FORCE_REG2(a, b) do { _ReadWriteBarrier(); (void)(a); (void)(b); } while (0)
#define LYNX_FORCE_REG2_MEM(a, b) do { _ReadWriteBarrier(); (void)(a); (void)(b); } while (0)
#define LYNX_FORCE_VEC_REG(v) do { _ReadWriteBarrier(); (void)(v); } while (0)
#define LYNX_ATOMIC_STORE_U32_RELAXED(ptr, val) (void)_InterlockedExchange(reinterpret_cast<volatile long*>(ptr), static_cast<long>(val))
#define LYNX_ATOMIC_LOAD_U32_RELAXED(ptr) static_cast<uint32_t>(_InterlockedCompareExchange(reinterpret_cast<volatile long*>(ptr), 0L, 0L))
#elif defined(__GNUC__) || defined(__clang__)
#define LYNX_NOINLINE __attribute__((noinline))
#define LYNX_RESTRICT __restrict__
#define LYNX_COMPILER_BARRIER() __asm__ volatile("" ::: "memory")
#define LYNX_FORCE_REG2(a, b) __asm__ volatile("" : "+r"(a), "+r"(b))
#define LYNX_FORCE_REG2_MEM(a, b) __asm__ volatile("" : "+r"(a), "+r"(b) :: "memory")
#if defined(__x86_64__) || defined(__i386__)
#define LYNX_FORCE_VEC_REG(v) __asm__ volatile("" : "+v"(v))
#elif defined(__aarch64__)
#define LYNX_FORCE_VEC_REG(v) __asm__ volatile("" : "+w"(v))
#elif defined(__wasm__)
#define LYNX_FORCE_VEC_REG(v) __asm__ volatile("" : "+r"(v))
#else
#define LYNX_FORCE_VEC_REG(v) __asm__ volatile("" : "+g"(v))
#endif
#define LYNX_ATOMIC_STORE_U32_RELAXED(ptr, val) __atomic_store_n((ptr), static_cast<uint32_t>(val), __ATOMIC_RELAXED)
#define LYNX_ATOMIC_LOAD_U32_RELAXED(ptr) __atomic_load_n((ptr), __ATOMIC_RELAXED)
#else
#include <atomic>
#define LYNX_NOINLINE
#define LYNX_RESTRICT
#define LYNX_COMPILER_BARRIER() std::atomic_signal_fence(std::memory_order_acq_rel)
#define LYNX_FORCE_REG2(a, b) do { (void)(a); (void)(b); } while (0)
#define LYNX_FORCE_REG2_MEM(a, b) do { std::atomic_signal_fence(std::memory_order_acq_rel); (void)(a); (void)(b); } while (0)
#define LYNX_FORCE_VEC_REG(v) do { (void)(v); } while (0)
#define LYNX_ATOMIC_STORE_U32_RELAXED(ptr, val) std::atomic_ref<uint32_t>(*(ptr)).store(static_cast<uint32_t>(val), std::memory_order_relaxed)
#define LYNX_ATOMIC_LOAD_U32_RELAXED(ptr) std::atomic_ref<uint32_t>(*(ptr)).load(std::memory_order_relaxed)
#endif

/* SwiftPM zero-unsafeFlags build: auto-enable target architecture SIMD leaves. */
#if defined(LYNX_SWIFTPM_BUILD)
#if defined(__x86_64__) || defined(_M_X64)
#ifndef LYNX_HAS_SSSE3_KERNELS
#define LYNX_HAS_SSSE3_KERNELS 1
#endif
#ifndef LYNX_HAS_AVX2_KERNELS
#define LYNX_HAS_AVX2_KERNELS 1
#endif
#ifndef LYNX_HAS_AVX2_GFNI_KERNELS
#define LYNX_HAS_AVX2_GFNI_KERNELS 1
#endif
#ifndef LYNX_HAS_AVX512_KERNELS
#define LYNX_HAS_AVX512_KERNELS 1
#endif
#ifndef LYNX_HAS_AVX512_GFNI_KERNELS
#define LYNX_HAS_AVX512_GFNI_KERNELS 1
#endif
#ifndef LYNX_HAS_X86_SHANI
#define LYNX_HAS_X86_SHANI 1
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#ifndef LYNX_HAS_NEON_KERNELS
#define LYNX_HAS_NEON_KERNELS 1
#endif
#ifndef LYNX_HAS_ARM_PMULL
#define LYNX_HAS_ARM_PMULL 1
#endif
#ifndef LYNX_HAS_ARM_SHA2
#define LYNX_HAS_ARM_SHA2 1
#endif
#ifndef LYNX_HAS_ARM_SHA3
#define LYNX_HAS_ARM_SHA3 1
#endif
#endif
#endif

/* Strict compile-time guard preventing SIMD flag leakage into baseline TUs. */
#if defined(LYNX_ENFORCE_BASELINE_TU) && !defined(LYNX_SWIFTPM_BUILD)
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) ||          \
    defined(__SSE4_2__) || defined(__AVX__) || defined(__AVX2__) ||            \
    defined(__AVX512F__) || defined(__AVX512BW__) || defined(__AVX512VL__) ||  \
    defined(__AVX512DQ__) || defined(__AVX512VBMI__) || defined(__GFNI__) ||   \
    defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(__BMI__) ||      \
    defined(__BMI2__) || defined(__LZCNT__) || defined(__POPCNT__) ||          \
    defined(__FMA__) || defined(__F16C__) || defined(__AES__) ||               \
    defined(__VAES__) || defined(__SHA__)
#error "Lynx baseline translation unit compiled with forbidden non-baseline x86 ISA flag!"
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2) ||               \
    defined(__ARM_FEATURE_SME) || defined(__ARM_FEATURE_SHA3) ||               \
    defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_SHA512) ||            \
    defined(__ARM_FEATURE_AES) || defined(__ARM_FEATURE_CRYPTO) ||             \
    defined(__ARM_FEATURE_SM3) || defined(__ARM_FEATURE_SM4) ||                \
    defined(__ARM_FEATURE_CRC32) || defined(__ARM_FEATURE_DOTPROD)
#error "Lynx baseline translation unit compiled with forbidden non-baseline ARM64 ISA flag!"
#endif
#elif defined(__wasm__)
#if defined(__wasm_simd128__) || defined(__wasm_relaxed_simd__)
#error "Lynx baseline translation unit compiled with forbidden -msimd128 / -mrelaxed-simd flag!"
#endif
#endif
#endif

namespace lynx_internal {

#if defined(__wasm__)
inline constexpr lynx_isa_t kLynxIsaLast = LYNX_ISA_WASM_SIMD128;
#else
inline constexpr lynx_isa_t kLynxIsaLast = LYNX_ISA_NEON;
#endif

/* Runtime CPU ISA detection & host capability check (src/core/lynx_cpu.cpp). */
bool       arm_has_pmull() noexcept;
bool       arm_has_aes() noexcept;
bool       arm_has_dotprod() noexcept;
bool       arm_has_i8mm() noexcept;
bool       arm_has_sha2() noexcept;
bool       arm_has_sha3() noexcept;
bool       x86_has_shani() noexcept;
uint32_t   compute_arm64_mask_from_hwcaps(uint64_t hwcap, uint64_t hwcap2) noexcept;
bool       compute_x86_shani_from_cpuid(
    uint32_t leaf0_eax,
    uint32_t leaf1_ecx,
    uint32_t leaf7_ebx) noexcept;
lynx_isa_t detect_host_isa() noexcept;
bool       isa_is_supported(lynx_isa_t isa) noexcept;
uint32_t   compute_x86_mask_from_cpuid(
    uint32_t leaf0_eax,
    uint32_t leaf1_ecx,
    uint64_t xcr0,
    uint32_t leaf7_ebx,
    uint32_t leaf7_ecx,
    uint32_t ext0_eax,
    uint32_t ext1_ecx,
    bool     require_msvc_arch_bits) noexcept;

/* Canonical FIPS 180-4 SHA-256 & wire packing/discovery (src/wire/lynx_wire.cpp). */
void sha256_bytes(const void* data, std::size_t len, uint8_t out[LYNX_HASH_BYTES]) noexcept;

LynxResult wire_pack_checked(
    const lynx_wire_header_t* hdr,
    lynx_wire_t*   out_wire) noexcept;

LynxResult wire_unpack_checked(
    const lynx_wire_t* wire,
    lynx_wire_header_t*           out_hdr) noexcept;

LynxResult describe_config_or_wire(
    const lynx_config_t*          cfg,
    const lynx_wire_t* wire,
    lynx_isa_t                    isa,
    lynx_info_t*                  out_info) noexcept;

LynxResult recommend_profile_impl(
    const lynx_config_t*   requested,
    const lynx_workload_t* workload,
    lynx_config_t*         out_cfg) noexcept;

/* ========================================================================== */
/* Compile-Time Constant GF(2^8) (0x11D) Nibble & Tower Tables (.rodata)      */
/* ========================================================================== */

struct Gf8NibbleTables {
    alignas(64) uint8_t  lo[256][16];      /* lo[c][n]       = gf8_mul(c, n)            */
    alignas(64) uint8_t  hi[256][16];      /* hi[c][n]       = gf8_mul(c, n << 4)       */
    alignas(64) uint8_t  x20[256];         /* x20[c]         = gf8_mul(0x20, c)         */
    alignas(64) uint64_t mul_mat_11d[256]; /* mul_mat_11d[c] = VGF2P8AFFINEQB(x -> c*x) */
};

/* Self-inverse Pascal ring isomorphism T: GF(2^8)/0x11D <-> GF(2^8)/0x11B (T^2 = I). */
inline constexpr uint64_t kPascalIso11B11D = 0xFFAACC88F0A0C080ULL;

extern const Gf8NibbleTables kGf8Tables;

/* ========================================================================== */
/* 7-ISA Linear-Algebra Kernel Table & Function Pointer Signatures            */
/*                                                                            */
/* Field definitions:                                                         */
/*   - GF(2^8):  Primitive RS polynomial 0x11D (x^8 + x^4 + x^3 + x^2 + 1).   */
/*   - GF(2^16): Artin-Schreier tower GF(2^8)[u] / (u^2 + u + 0x20), stored   */
/*               as packed little-endian 2-byte symbols [lo, hi] = lo + hi*u. */
/*               For GF(2^16) routines, `bytes` is the buffer byte length     */
/*               (processing `bytes & ~size_t(1)` bytes = `bytes / 2` elems;  */
/*               any trailing odd byte is neither read nor written).          */
/*                                                                            */
/* Aliasing & sparse-column preconditions (identical across all 7 ISAs):      */
/*   - xor_acc, xor_diff, gf8_mul, gf8_muladd, gf8_muladd_2way,               */
/*     gf8_muladd_4way, gf16_mul, gf16_muladd: exact same-pointer aliasing    */
/*     (dst == src_k) is permitted; partial non-identical overlap is UB.      */
/*   - xor_multi_region: for src_count == 1, exact same-pointer self-aliasing */
/*     (dst == srcs[0]) is permitted; for src_count >= 2, dst MUST NOT        */
/*     overlap any srcs[0..src_count) (all ISAs accumulate in 8-source chunks */
/*     that mutate dst between chunks).                                       */
/*   - gf8_matvec, gf16_matvec, gf8_lincomb, gf8_mul_add_batch and           */
/*     gf16_mul_add_batch: all outputs[0..rows) (or dst for gf8_lincomb)     */
/*     MUST be pairwise disjoint, disjoint from all referenced inputs /      */
/*     srcs[0..src_count), AND disjoint from live metadata storage (selected  */
/*     KernelTable, matrix, coeffs, inputs/srcs, outputs). Disjointness       */
/*     applies across the full supplied byte span (including trailing         */
/*     sub-symbol bytes on gf16_*) so trailing                               */
/*     bytes are never overwritten by another output. Any column `c` / source */
/*     `k` whose coefficient(s) are all zero (`coeffs[k] == 0` or             */
/*     `matrix[r*cols + c] == 0` for all 0 <= r < rows) is NEVER dereferenced */
/*     (inputs[c] / srcs[k] may be nullptr for sparse zero columns/sources on */
/*     every ISA).                                                            */
/* ========================================================================== */

using xor_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept;

using xor_diff_fn = void (*)(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;

using gf8_mul_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept;

using gf8_muladd_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept;

using gf8_muladd_2way_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept;

using gf8_muladd_4way_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    const uint8_t* src2,
    uint8_t        c2,
    const uint8_t* src3,
    uint8_t        c3,
    std::size_t    bytes) noexcept;

using gf8_matvec_fn = void (*)(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

using gf16_mul_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept;

using gf16_muladd_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept;

using gf16_matvec_fn = void (*)(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

/* Cycle-1 additive fused multi-source / multi-destination batch signatures. */
using xor_multi_region_fn = void (*)(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

using gf8_lincomb_fn = void (*)(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept;


using gf8_mul_add_batch_fn = void (*)(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

using gf16_mul_add_batch_fn = void (*)(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;


/*
 * 16-lane AoS <-> SoA byte transpose helpers (used by flagship 230_flat_t16):
 *   - aos16_to_soa16: dst_lanes[lane][s] = src[s * 16 + lane]  (0 <= lane < 16, 0 <= s < n_stripes)
 *   - soa16_to_aos16: dst[s * 16 + lane] = src_lanes[lane][s]  (0 <= lane < 16, 0 <= s < n_stripes)
 * Outputs must be pairwise disjoint and disjoint from inputs.
 */
using aos16_to_soa16_fn = void (*)(
    const uint8_t*  src,
    uint8_t* const* dst_lanes,
    std::size_t     n_stripes) noexcept;

using soa16_to_aos16_fn = void (*)(
    const uint8_t* const* src_lanes,
    uint8_t*              dst,
    std::size_t           n_stripes) noexcept;

/* Native 128-bit AoS E_16 = GF(2^8)[z]/(z^16 + z^3 + z + 0x06) primitives (never null). */
using e16_aos_unary_fn = void (*)(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;

consteval uint8_t e16_gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (unsigned bit = 0u; bit < 8u; ++bit) {
        if ((b & 1u) != 0u) r = static_cast<uint8_t>(r ^ a);
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a = static_cast<uint8_t>(a ^ 0x1Du);
        b = static_cast<uint8_t>(b >> 1u);
    }
    return r;
}

consteval uint8_t e16_gf8_inv_ce(uint8_t a) noexcept {
    uint8_t r = 1u;
    uint8_t base = a;
    unsigned e = 254u;
    while (e > 0u) {
        if ((e & 1u) != 0u) r = e16_gf8_mul_ce(r, base);
        base = e16_gf8_mul_ce(base, base);
        e >>= 1u;
    }
    return r;
}

inline constexpr uint8_t kE16PolyC0 = 0x06u;
inline constexpr uint8_t kE16Inv06  = e16_gf8_inv_ce(0x06u);
inline constexpr uint8_t kE16Inv07  = e16_gf8_inv_ce(0x07u);
static_assert(kE16Inv06 == 0x7Au && e16_gf8_mul_ce(0x06u, kE16Inv06) == 1u, "0x06 * inv(0x06) == 1 in GF(2^8) 0x11D");
static_assert(kE16Inv07 == 0xBAu && e16_gf8_mul_ce(0x07u, kE16Inv07) == 1u, "0x07 * 0xBA == 1 in GF(2^8) 0x11D");

/*
 * Compile-time Rabin irreducibility test for monic power-of-two degree
 * polynomials f(z) = z^{Deg} + sum_{i=0}^{Deg-1} c[i] z^i over GF(2^8) (0x11D).
 * Uses characteristic-2 linear squaring (sum c_i z^i)^2 = sum c_i^2 z^{2i}
 * and e16_gf8_mul_ce (~30,000 constexpr steps total across all assertions).
 */
template <std::size_t Deg>
struct CeGf256PolyMod {
    uint8_t c[Deg + 1u]{};
};

template <std::size_t Deg>
consteval CeGf256PolyMod<Deg> ce_gf256_poly_sq_mod(
    const CeGf256PolyMod<Deg>& a,
    const CeGf256PolyMod<Deg>& mod_f) noexcept {
    uint8_t prod[2u * Deg]{};
    for (std::size_t i = 0u; i < Deg; ++i) {
        if (a.c[i] != 0u) {
            prod[2u * i] = e16_gf8_mul_ce(a.c[i], a.c[i]);
        }
    }
    for (std::size_t d = 2u * Deg - 1u; d >= Deg; --d) {
        const uint8_t lead = prod[d];
        if (lead != 0u) {
            const std::size_t shift = d - Deg;
            prod[d] = 0u;
            for (std::size_t k = 0u; k < Deg; ++k) {
                if (mod_f.c[k] != 0u) {
                    prod[shift + k] = static_cast<uint8_t>(
                        prod[shift + k] ^ e16_gf8_mul_ce(lead, mod_f.c[k]));
                }
            }
        }
    }
    CeGf256PolyMod<Deg> out{};
    for (std::size_t i = 0u; i < Deg; ++i) out.c[i] = prod[i];
    return out;
}

template <std::size_t Deg>
consteval bool ce_gf256_poly_gcd_is_one(
    CeGf256PolyMod<Deg> a,
    CeGf256PolyMod<Deg> b) noexcept {
    auto deg_of = [](const CeGf256PolyMod<Deg>& p_in) noexcept -> int {
        for (int i = static_cast<int>(Deg); i >= 0; --i) {
            if (p_in.c[static_cast<std::size_t>(i)] != 0u) return i;
        }
        return -1;
    };
    while (true) {
        const int db = deg_of(b);
        if (db < 0) return deg_of(a) == 0;
        if (db == 0) return true;
        int da = deg_of(a);
        const uint8_t inv_lb = e16_gf8_inv_ce(b.c[static_cast<std::size_t>(db)]);
        while (da >= db) {
            const uint8_t scale = e16_gf8_mul_ce(a.c[static_cast<std::size_t>(da)], inv_lb);
            const std::size_t shift = static_cast<std::size_t>(da - db);
            for (int k = 0; k <= db; ++k) {
                const std::size_t uk = static_cast<std::size_t>(k);
                a.c[shift + uk] = static_cast<uint8_t>(
                    a.c[shift + uk] ^ e16_gf8_mul_ce(scale, b.c[uk]));
            }
            da = deg_of(a);
        }
        const CeGf256PolyMod<Deg> tmp = a;
        a = b;
        b = tmp;
    }
}

template <std::size_t Deg>
consteval bool rabin_irreducible_gf256_pow2(const CeGf256PolyMod<Deg>& f) noexcept {
    static_assert(Deg >= 2u && (Deg & (Deg - 1u)) == 0u, "Deg must be a power of 2 >= 2");
    if (f.c[Deg] != 1u || f.c[0] == 0u) return false;
    CeGf256PolyMod<Deg> h{};
    h.c[1] = 1u; /* h(z) = z */
    const std::size_t half_sq = 8u * (Deg / 2u);
    for (std::size_t s = 0u; s < half_sq; ++s) {
        h = ce_gf256_poly_sq_mod<Deg>(h, f);
    }
    CeGf256PolyMod<Deg> h_minus_z = h;
    h_minus_z.c[1] = static_cast<uint8_t>(h_minus_z.c[1] ^ 1u);
    if (!ce_gf256_poly_gcd_is_one<Deg>(f, h_minus_z)) return false;
    for (std::size_t s = 0u; s < half_sq; ++s) {
        h = ce_gf256_poly_sq_mod<Deg>(h, f);
    }
    if (h.c[1] != 1u) return false;
    for (std::size_t i = 0u; i < Deg; ++i) {
        if (i != 1u && h.c[i] != 0u) return false;
    }
    return true;
}

/* Compile-time Rabin proofs for all shipped Lynx extension moduli over GF(2^8) (0x11D): */
static_assert(
    rabin_irreducible_gf256_pow2<2u>(CeGf256PolyMod<2u>{{0x20u, 1u, 1u}}),
    "E_2 modulus z^2 + z + 0x20 must be irreducible over GF(2^8) 0x11D");
static_assert(
    rabin_irreducible_gf256_pow2<2u>(CeGf256PolyMod<2u>{{0x23u, 1u, 1u}}),
    "E_2 modulus z^2 + z + 0x23 must be irreducible over GF(2^8) 0x11D");
static_assert(
    rabin_irreducible_gf256_pow2<2u>(CeGf256PolyMod<2u>{{0x27u, 1u, 1u}}),
    "E_2 modulus z^2 + z + 0x27 must be irreducible over GF(2^8) 0x11D");
static_assert(
    rabin_irreducible_gf256_pow2<2u>(CeGf256PolyMod<2u>{{0x2Bu, 1u, 1u}}),
    "E_2 modulus z^2 + z + 0x2B (SHARED16_R6 k > 10 & FLAT64_R6 k in [11,16] Flat6 ASR-RS) must be irreducible over GF(2^8) 0x11D");
static_assert(
    rabin_irreducible_gf256_pow2<2u>(CeGf256PolyMod<2u>{{0x60u, 1u, 1u}}),
    "E_2 modulus z^2 + z + 0x60 (FLAT64_R6 k in [11,16] Flat4 ASR-RS) must be irreducible over GF(2^8) 0x11D");
static_assert(
    rabin_irreducible_gf256_pow2<4u>(CeGf256PolyMod<4u>{{0x06u, 0u, 1u, 1u, 1u}}),
    "E_4 modulus u^4 + u^3 + u^2 + 0x06 must be irreducible over GF(2^8) 0x11D");
static_assert(
    rabin_irreducible_gf256_pow2<16u>(CeGf256PolyMod<16u>{{
        0x06u, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u}}),
    "E_16 modulus z^16 + z^3 + z + 0x06 must be irreducible over GF(2^8) 0x11D");
static_assert(
    rabin_irreducible_gf256_pow2<16u>(CeGf256PolyMod<16u>{{
        0x07u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u}}),
    "FLAT_T16 gamma minimal polynomial g^16 + g^3 + g^2 + 0x07 must be irreducible over GF(2^8) 0x11D");

/* Non-vacuity negative controls (must reject reducible polynomials, incl. squarefree products): */
static_assert(
    !rabin_irreducible_gf256_pow2<2u>(CeGf256PolyMod<2u>{{0x01u, 1u, 1u}}),
    "z^2 + z + 1 splits over GF(2^8) (Tr(1) = 0) and must be rejected");
static_assert(
    !rabin_irreducible_gf256_pow2<4u>(CeGf256PolyMod<4u>{{
        e16_gf8_mul_ce(0x20u, 0x23u), static_cast<uint8_t>(0x20u ^ 0x23u),
        static_cast<uint8_t>(0x20u ^ 0x23u ^ 1u), 0u, 1u}}),
    "Squarefree product (u^2+u+0x20)(u^2+u+0x23) must be rejected by Rabin test");
static_assert(
    !rabin_irreducible_gf256_pow2<16u>(CeGf256PolyMod<16u>{{
        1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u}}),
    "z^16 + 1 = (z + 1)^16 must be rejected by Rabin test");

struct KernelTable {
    uint32_t              isa;
    xor_fn                xor_acc;
    xor_diff_fn           xor_diff;
    gf8_mul_fn            gf8_mul;
    gf8_muladd_fn         gf8_muladd;
    gf8_muladd_2way_fn    gf8_muladd_2way;
    gf8_muladd_4way_fn    gf8_muladd_4way;
    gf8_matvec_fn         gf8_matvec;
    gf16_mul_fn           gf16_mul;
    gf16_muladd_fn        gf16_muladd;
    gf16_matvec_fn        gf16_matvec;
    /* Cycle-1 additive fused batch, lincomb & 16-lane transpose pointers (never null). */
    xor_multi_region_fn   xor_multi_region;
    gf8_lincomb_fn        gf8_lincomb;
    gf8_mul_add_batch_fn  gf8_mul_add_batch;
    gf16_mul_add_batch_fn gf16_mul_add_batch;
    aos16_to_soa16_fn     aos16_to_soa16;
    soa16_to_aos16_fn     soa16_to_aos16;
    /* Wave-3 optional in-register algebraic transform leaves (nullable -> baseline kt fallback). */
    void (*t16_cauchy145)(
        const uint8_t* const data_in[64],
        uint8_t* const       y_out[16],
        uint8_t* const       dxor_out[16],
        bool                 xor_diag_into_y,
        std::size_t          bytes) noexcept;
    /* Round-2 native 128-bit AoS E_16 gamma / gamma^-1 / z^-1 transforms (never null). */
    e16_aos_unary_fn      e16_mul_gamma_aos;
    e16_aos_unary_fn      e16_mul_gamma_inv_aos;
    e16_aos_unary_fn      e16_mul_z_inv_aos;
    /* Fuse local XOR parities and GF(256) global parity rows in one data pass. */
    void (*gf8_lrc_fused_encode)(
        const uint8_t*        matrix,
        std::size_t           rows,
        std::size_t           num_groups,
        const uint32_t*       group_sizes,
        const uint8_t* const* data_in,
        uint8_t* const*       local_out,
        uint8_t* const*       global_out,
        std::size_t           bytes,
        bool                  accumulate_globals) noexcept;
    /* Track-4 Cyc230 native-AoS gamma^{2,4,8,16} XOR-accumulate & wire-basis DD solver (never null). */
    void (*e16_xor_mul_gamma_pow_aos)(
        uint32_t              exp_pow,
        const uint8_t*        src,
        uint8_t*              dst,
        std::size_t           bytes) noexcept;
    void (*t16_wire_reciprocal)(
        uint32_t              dim,
        const uint8_t*        B,
        const uint8_t*        inv,
        uint8_t*              D_aos,
        uint8_t*              work,
        std::size_t           m_stride,
        std::size_t           n_st,
        std::size_t           tile_bytes) noexcept;
};

/* Kernel table lookup & runtime host-ISA dispatchers (src/kernels/kernels_dispatch.cpp). */
const KernelTable& active_kernel_table() noexcept;
const KernelTable* kernel_table_for_isa(lynx_isa_t isa) noexcept;

void xor_dispatch(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept;
void xor_diff_dispatch(const uint8_t* a, const uint8_t* b, uint8_t* dst, std::size_t bytes) noexcept;
void gf8_mul_dispatch(uint8_t* dst, const uint8_t* src, uint8_t coeff, std::size_t bytes) noexcept;
void gf8_muladd_dispatch(uint8_t* dst, const uint8_t* src, uint8_t coeff, std::size_t bytes) noexcept;
void gf8_muladd_2way_dispatch(
    uint8_t* dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    std::size_t bytes) noexcept;
void gf8_muladd_4way_dispatch(
    uint8_t* dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    const uint8_t* src2, uint8_t c2,
    const uint8_t* src3, uint8_t c3,
    std::size_t bytes) noexcept;
void gf8_matvec_dispatch(
    const uint8_t* matrix,
    std::size_t rows,
    std::size_t cols,
    const uint8_t* const* inputs,
    uint8_t* const* outputs,
    std::size_t bytes,
    bool accumulate) noexcept;
void gf16_mul_dispatch(uint8_t* dst, const uint8_t* src, uint16_t coeff, std::size_t bytes) noexcept;
void gf16_muladd_dispatch(uint8_t* dst, const uint8_t* src, uint16_t coeff, std::size_t bytes) noexcept;
void gf16_matvec_dispatch(
    const uint16_t* matrix,
    std::size_t rows,
    std::size_t cols,
    const uint8_t* const* inputs,
    uint8_t* const* outputs,
    std::size_t bytes,
    bool accumulate) noexcept;
void xor_multi_region_dispatch(
    uint8_t* dst,
    const uint8_t* const* srcs,
    std::size_t src_count,
    std::size_t bytes,
    bool accumulate) noexcept;
void gf8_lincomb_dispatch(
    uint8_t* dst,
    const uint8_t* const* srcs,
    const uint8_t* coeffs,
    std::size_t src_count,
    std::size_t bytes,
    bool accumulate) noexcept;
void gf8_mul_add_batch_dispatch(
    const uint8_t* matrix,
    std::size_t rows,
    std::size_t cols,
    const uint8_t* const* inputs,
    uint8_t* const* outputs,
    std::size_t bytes,
    bool accumulate) noexcept;
void gf16_mul_add_batch_dispatch(
    const uint16_t* matrix,
    std::size_t rows,
    std::size_t cols,
    const uint8_t* const* inputs,
    uint8_t* const* outputs,
    std::size_t bytes,
    bool accumulate) noexcept;
void aos16_to_soa16_dispatch(
    const uint8_t* src,
    uint8_t* const* dst_lanes,
    std::size_t n_stripes) noexcept;
void soa16_to_aos16_dispatch(
    const uint8_t* const* src_lanes,
    uint8_t* dst,
    std::size_t n_stripes) noexcept;
void e16_coupled_pair_inv_shift_dispatch(
    lynx_isa_t     isa,
    const uint8_t* a_src,
    const uint8_t* b_src,
    const uint8_t* dx_src,
    const uint8_t* dy_src,
    uint8_t*       out_x,
    uint8_t*       out_y,
    std::size_t    bytes) noexcept;

using LrcFused16Fn = void(const uint16_t* matrix, std::size_t rows, std::size_t groups,
                           const uint32_t* sizes, const uint8_t* const* data,
                           uint8_t* const* local, uint8_t* const* global, std::size_t bytes,
                           uint8_t* scratch) noexcept;
using LrcRow16Fn = void(const uint16_t* row, std::size_t cols, const uint8_t* const* inputs,
                         uint8_t* dst, std::size_t bytes, uint8_t* scratch) noexcept;
#if defined(LYNX_HAS_AVX512_KERNELS)
LrcFused16Fn gf16_lrc_fused_encode_avx512;
#endif
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
LrcFused16Fn gf16_lrc_fused_encode_avx2_gfni;
LrcRow16Fn gf16_row1_ws_avx2_gfni;
#endif
#if defined(LYNX_HAS_NEON_KERNELS)
LrcFused16Fn gf16_lrc_fused_encode_neon;
LrcRow16Fn gf16_row1_ws_neon;
#endif
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
LrcFused16Fn gf16_lrc_fused_encode_wasm_simd128;
LrcRow16Fn gf16_row1_ws_wasm_simd128;
#endif

bool gf16_lrc_fused_encode_fast(
    lynx_isa_t            isa,
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           num_groups,
    const uint32_t*       group_sizes,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t* const*       global_out,
    std::size_t           bytes,
    uint8_t*              ws = nullptr,
    std::size_t           ws_bytes = 0u) noexcept;
bool gf16_row1_ws_fast(
    lynx_isa_t            isa,
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept;

/*
 * Alias-enforcing matvec entry points: validate non-null pointers, checked
 * metadata/payload byte-size and address-span representability (LYNX_OVERFLOW),
 * pairwise disjointness of outputs[0..rows), disjointness of outputs[0..rows)
 * from live metadata storage (selected KernelTable, matrix, inputs, outputs),
 * and disjointness from every non-zero matrix column inputs[c] BEFORE
 * dispatching to `kt` (or active_kernel_table() if `kt == nullptr`). On GF16,
 * validation and disjointness are enforced across the full supplied `bytes`
 * length (including `bytes == 1`, returning LYNX_SUCCESS with zero writes when
 * valid while processing `bytes & ~size_t(1)`). Returns LYNX_OVERLAP with
 * ZERO bytes mutated on any conflicting overlap.
 */
LynxResult gf8_matvec_checked(
    const KernelTable*    kt,
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

LynxResult gf16_matvec_checked(
    const KernelTable*    kt,
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

/* ========================================================================== */
/* Per-ISA Isolated Leaf Kernel Declarations                                  */
/* ========================================================================== */

#define LYNX_DECLARE_ISA_KERNELS(suffix)                                      \
    void xor_##suffix(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept; \
    void xor_diff_##suffix(const uint8_t* a, const uint8_t* b, uint8_t* dst, std::size_t bytes) noexcept; \
    void gf8_mul_##suffix(uint8_t* dst, const uint8_t* src, uint8_t coeff, std::size_t bytes) noexcept; \
    void gf8_muladd_##suffix(uint8_t* dst, const uint8_t* src, uint8_t coeff, std::size_t bytes) noexcept; \
    void gf8_muladd_2way_##suffix(                                            \
        uint8_t* dst,                                                         \
        const uint8_t* src0, uint8_t c0,                                      \
        const uint8_t* src1, uint8_t c1,                                      \
        std::size_t bytes) noexcept;                                          \
    void gf8_muladd_4way_##suffix(                                            \
        uint8_t* dst,                                                         \
        const uint8_t* src0, uint8_t c0,                                      \
        const uint8_t* src1, uint8_t c1,                                      \
        const uint8_t* src2, uint8_t c2,                                      \
        const uint8_t* src3, uint8_t c3,                                      \
        std::size_t bytes) noexcept;                                          \
    void gf8_matvec_##suffix(                                                 \
        const uint8_t* matrix, std::size_t rows, std::size_t cols,            \
        const uint8_t* const* inputs, uint8_t* const* outputs,                \
        std::size_t bytes, bool accumulate) noexcept;                         \
    void gf16_mul_##suffix(uint8_t* dst, const uint8_t* src, uint16_t coeff, std::size_t bytes) noexcept; \
    void gf16_muladd_##suffix(uint8_t* dst, const uint8_t* src, uint16_t coeff, std::size_t bytes) noexcept; \
    void gf16_matvec_##suffix(                                                \
        const uint16_t* matrix, std::size_t rows, std::size_t cols,           \
        const uint8_t* const* inputs, uint8_t* const* outputs,                \
        std::size_t bytes, bool accumulate) noexcept;                         \
    void xor_multi_region_##suffix(                                           \
        uint8_t* dst, const uint8_t* const* srcs, std::size_t src_count,      \
        std::size_t bytes, bool accumulate) noexcept;                         \
    void gf8_lincomb_##suffix(                                                \
        uint8_t* dst, const uint8_t* const* srcs, const uint8_t* coeffs,      \
        std::size_t src_count, std::size_t bytes, bool accumulate) noexcept;  \
    void gf16_lincomb_##suffix(                                               \
        uint8_t* dst, const uint8_t* const* srcs, const uint16_t* coeffs,     \
        std::size_t src_count, std::size_t bytes, bool accumulate) noexcept;  \
    void gf8_mul_add_batch_##suffix(                                          \
        const uint8_t* matrix, std::size_t rows, std::size_t cols,            \
        const uint8_t* const* inputs, uint8_t* const* outputs,                \
        std::size_t bytes, bool accumulate) noexcept;                         \
    void gf16_mul_add_batch_##suffix(                                         \
        const uint16_t* matrix, std::size_t rows, std::size_t cols,           \
        const uint8_t* const* inputs, uint8_t* const* outputs,                \
        std::size_t bytes, bool accumulate) noexcept;                         \
    void aos16_to_soa16_##suffix(                                             \
        const uint8_t* src, uint8_t* const* dst_lanes,                        \
        std::size_t n_stripes) noexcept;                                      \
    void soa16_to_aos16_##suffix(                                             \
        const uint8_t* const* src_lanes, uint8_t* dst,                        \
        std::size_t n_stripes) noexcept;                                      \
    void e16_mul_gamma_aos_##suffix(                                          \
        const uint8_t* src, uint8_t* dst, std::size_t bytes) noexcept;        \
    void e16_mul_gamma_inv_aos_##suffix(                                      \
        const uint8_t* src, uint8_t* dst, std::size_t bytes) noexcept;        \
    void e16_mul_z_inv_aos_##suffix(                                          \
        const uint8_t* src, uint8_t* dst, std::size_t bytes) noexcept;        \
    void e16_coupled_pair_inv_shift_aos_##suffix(                             \
        const uint8_t* a_src, const uint8_t* b_src,                           \
        const uint8_t* dx_src, const uint8_t* dy_src,                         \
        uint8_t* out_x, uint8_t* out_y, std::size_t bytes) noexcept;          \
    void gf8_lrc_fused_encode_##suffix(                                       \
        const uint8_t* matrix, std::size_t rows, std::size_t num_groups,      \
        const uint32_t* group_sizes, const uint8_t* const* data_in,           \
        uint8_t* const* local_out, uint8_t* const* global_out,                \
        std::size_t bytes, bool accumulate_globals) noexcept;                 \
    void e16_xor_mul_gamma_pow_aos_##suffix(                                  \
        uint32_t exp_pow, const uint8_t* src, uint8_t* dst,                   \
        std::size_t bytes) noexcept;                                          \
    void t16_wire_reciprocal_##suffix(                                        \
        uint32_t dim, const uint8_t* B, const uint8_t* inv,                   \
        uint8_t* D_aos, uint8_t* work, std::size_t m_stride,                  \
        std::size_t n_st, std::size_t tile_bytes) noexcept

LYNX_DECLARE_ISA_KERNELS(scalar);

#if defined(LYNX_HAS_SSSE3_KERNELS)
LYNX_DECLARE_ISA_KERNELS(ssse3);
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
LYNX_DECLARE_ISA_KERNELS(avx2);
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
LYNX_DECLARE_ISA_KERNELS(avx2_gfni);
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
LYNX_DECLARE_ISA_KERNELS(avx512);
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
LYNX_DECLARE_ISA_KERNELS(avx512_gfni);
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
LYNX_DECLARE_ISA_KERNELS(neon);
#endif

#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
LYNX_DECLARE_ISA_KERNELS(wasm_simd128);
#endif

#undef LYNX_DECLARE_ISA_KERNELS


#if defined(LYNX_HAS_SSSE3_KERNELS)
void t16_cauchy145_ssse3(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept;
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
void t16_cauchy145_avx2(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept;
void gf16_row1_ws_avx2(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           bytes,
    uint8_t*              ws64) noexcept;
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
void t16_cauchy145_neon(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept;
#endif

#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
void t16_cauchy145_wasm_simd128(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept;
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
void t16_cauchy145_avx2_gfni(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept;
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
void t16_cauchy145_avx512(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept;
void gf16_row1_ws_avx512(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           bytes,
    uint8_t*              ws64) noexcept;
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
void t16_cauchy145_avx512_gfni(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept;
void gf16_row1_ws_avx512_gfni(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           bytes,
    uint8_t*              ws64,
    bool                  wide_16k = false) noexcept;
void gf16_lrc_fused_encode_avx512_gfni(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           num_groups,
    const uint32_t*       group_sizes,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t* const*       global_out,
    std::size_t           bytes,
    uint8_t*              ws = nullptr,
    std::size_t           ws_bytes = 0u) noexcept;
#endif

} // namespace lynx_internal

#endif /* LYNX_INTERNAL_HPP */
