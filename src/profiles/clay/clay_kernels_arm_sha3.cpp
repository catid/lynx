// Recompile the same AdvSIMD schedule in a private namespace with FEAT_SHA3.
// Only the HWCAP_SHA3-qualified table can reach these functions.
#define LYNX_ARM_SHA3_LEAF 1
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
