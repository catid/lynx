#if defined(__aarch64__) || defined(_M_ARM64)
// Recompile the same AdvSIMD schedule in a private namespace with FEAT_SHA3.
// Only the runtime FEAT_SHA3 probe enables this table.
#define LYNX_ARM_SHA3_LEAF 1
#if defined(LYNX_SVE2)
#include "../../lynx_sve2.hpp"
#endif
#include "clay_kernels_neon.cpp"

namespace lynx_clay::arm_sha3 {

extern constinit const ClayKernelTable kTable = {
    LYNX_ISA_NEON,
    &clay_couple_pair_neon,
    &clay_couple_one_neon,
    &clay_lincomb2_neon,
    &clay_encode_group_q4_neon,
    &clay_uncouple_parity_q4_neon,
    &clay_uncouple_pair_q4_neon,
    &clay_encode_fused_pair_q4_neon,
    &clay_couple_matvec_r4_batch_neon,
    &clay_sparse_matvec_4row_batch_neon,
};

} // namespace lynx_clay::arm_sha3

#endif
