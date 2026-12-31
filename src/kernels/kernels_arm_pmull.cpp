// Recompile the AdvSIMD schedule in a private namespace with FEAT_PMULL (Cortex-A76 / ARMv8 Crypto).
// Dispatched internally under LYNX_ISA_NEON when FEAT_PMULL is present and FEAT_SHA3 is absent.
#if defined(__aarch64__) || defined(_M_ARM64)
#define LYNX_ARM_PMULL_LEAF 1
#if defined(LYNX_SVE2)
#include "../lynx_sve2.hpp"
#endif
#include "kernels_neon.cpp"

namespace lynx_internal::arm_pmull {

extern constinit const KernelTable kTable = {
    LYNX_ISA_NEON,
    &xor_neon,
    &xor_diff_neon,
    &gf8_mul_neon,
    &gf8_muladd_neon,
    &gf8_muladd_2way_neon,
    &gf8_muladd_4way_neon,
    &gf8_matvec_neon,
    &gf16_mul_neon,
    &gf16_muladd_neon,
    &gf16_matvec_neon,
    &xor_multi_region_neon,
    &gf8_lincomb_neon,
    &gf8_mul_add_batch_neon,
    &gf16_mul_add_batch_neon,
    &aos16_to_soa16_neon,
    &soa16_to_aos16_neon,
    &t16_cauchy145_neon,
    &e16_mul_gamma_aos_neon,
    &e16_mul_gamma_inv_aos_neon,
    &e16_mul_z_inv_aos_neon,
    &gf8_lrc_fused_encode_neon,
    &e16_xor_mul_gamma_pow_aos_neon,
    &t16_wire_reciprocal_neon,
};

} // namespace lynx_internal::arm_pmull
#endif
