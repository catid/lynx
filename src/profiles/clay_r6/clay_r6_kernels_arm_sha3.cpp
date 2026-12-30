#if defined(__aarch64__) || defined(_M_ARM64)
// Recompile the same AdvSIMD schedule in a private namespace with FEAT_SHA3.
// Only the runtime FEAT_SHA3 probe enables this table.
#define LYNX_ARM_SHA3_LEAF 1
#include "clay_r6_kernels_neon.cpp"

namespace lynx_clay_r6::arm_sha3 {

extern constinit const ClayR6KernelTable kTable = {
    LYNX_ISA_NEON,
    &clay_r6_xorsym_20mul_10to6_neon,
    &clay_r6_xorsym_pair_10in_neon,
    &clay_r6_matvec_3rows_neon,
    &clay_r6_flat_e2_twist_add_neon,
    &clay_r6_flat_e4_twist_add_neon,
    &clay_r6_e2_lincomb_128_neon,
    &clay_r6_e2_inv_z_peel_neon,
    &clay_r6_e4_inv_u_peel_neon,
    &clay_r6_shared16_couple_tz_neon,
    &clay_r6_shared16_peel_mixed_tz_neon,
    &clay_r6_shared16_peel_offdiag_tz_neon,
    &clay_r6_copy_stream_neon,
};

} // namespace lynx_clay_r6::arm_sha3

#endif
