/* ABI v2 layout, persistent wire offsets and exact C call signatures. */
#include "lynx/lynx.h"
#include <stddef.h>
#include <stdint.h>

_Static_assert(LYNX_ABI_VERSION == 0x00020000u && LYNX_VERSION_MAJOR == 2u &&
               LYNX_VERSION_MINOR == 0u && LYNX_VERSION_PATCH == 2u, "ABI version");
_Static_assert(LYNX_WIRE_VERSION == 1 && LYNX_WIRE_DESCRIPTOR_BYTES == 64, "persistent format");
_Static_assert(LYNX_ALIGNMENT == 64u && LYNX_MAX_PLAN_BYTES == 8192u, "placement contract");
_Static_assert(LYNX_EC_MAX_RADIUS == UINT32_MAX, "explicit full BDD radius");
_Static_assert(LYNX_PROFILE_AUTO == 0 && LYNX_PROFILE_CLAY_SHARED16 == 101 &&
               LYNX_PROFILE_SHARED16_R6 == 105 && LYNX_PROFILE_FLAT64_R6 == 106 &&
               LYNX_PROFILE_TRANSPOSE_FLAT_T16 == 230 && LYNX_PROFILE_LRC_MR_SUMRANK == 300 &&
               LYNX_PROFILE_LRC_MR2_GF8 == 311 && LYNX_PROFILE_LRC_MR3_GF8 == 312 &&
               LYNX_LAYOUT_CIRCULAR_INTERLEAVED == 8 && LYNX_LAYOUT_DIAGONAL_MDS == 9, "persistent IDs");

#define WIRE_OFFSET(field, tag) _Static_assert(offsetof(lynx_wire_header_t, field) == LYNX_WIRE_OFF_##tag, #field)
WIRE_OFFSET(magic, MAGIC);
WIRE_OFFSET(wire_version, WIRE_VERSION);
WIRE_OFFSET(family, FAMILY);
WIRE_OFFSET(profile, PROFILE);
WIRE_OFFSET(layout, LAYOUT);
WIRE_OFFSET(layout_parameter, LAYOUT_PARAMETER);
WIRE_OFFSET(k, K);
WIRE_OFFSET(r, R);
WIRE_OFFSET(l, L);
WIRE_OFFSET(alpha, ALPHA);
WIRE_OFFSET(shard_bytes, SHARD_BYTES);
WIRE_OFFSET(field_tag, FIELD_TAG);
WIRE_OFFSET(ring_param, RING_PARAM);
WIRE_OFFSET(generator_tag, GENERATOR_TAG);
WIRE_OFFSET(group_tag, GROUP_TAG);
WIRE_OFFSET(reserved0, RESERVED0);
WIRE_OFFSET(reserved1, RESERVED1);

#if UINTPTR_MAX == UINT64_MAX
#define LAYOUT(T, size, alignment) _Static_assert(sizeof(T) == size && _Alignof(T) == alignment, #T)
LAYOUT(lynx_wire_t, 64, 1);
LAYOUT(lynx_wire_header_t, 64, 8);
LAYOUT(lynx_hash_t, 32, 1);
LAYOUT(lynx_mask_t, 32, 8);
LAYOUT(lynx_ro_t, 16, 8);
LAYOUT(lynx_rw_t, 16, 8);
LAYOUT(lynx_range_t, 24, 8);
LAYOUT(lynx_piece_t, 32, 8);
LAYOUT(lynx_in_t, 48, 8);
LAYOUT(lynx_out_t, 40, 8);
LAYOUT(lynx_config_t, 32, 8);
LAYOUT(lynx_workload_t, 16, 8);
LAYOUT(lynx_info_t, 160, 8);
LAYOUT(lynx_node_info_t, 32, 8);
LAYOUT(lynx_region_t, 64, 8);
LAYOUT(lynx_cost_t, 40, 8);
LAYOUT(lynx_plane_extent_t, 24, 8);
LAYOUT(lynx_io_policy_t, 80, 8);
LAYOUT(lynx_repair_request_t, 112, 8);
LAYOUT(lynx_repair_sizes_t, 16, 8);
LAYOUT(lynx_source_t, 32, 8);
LAYOUT(lynx_schedule_info_t, 304, 8);
LAYOUT(lynx_flat_io_t, 80, 8);
LAYOUT(lynx_leaf_t, 40, 8);
LAYOUT(lynx_integrity_t, 72, 8);
LAYOUT(lynx_ec_request_t, 40, 8);
LAYOUT(lynx_ec_result_t, 88, 8);
LAYOUT(lynx_diag_t, 4, 4);
LAYOUT(lynx_exec_t, 56, 8);
LAYOUT(lynx_need_t, 24, 8);
LAYOUT(lynx_job_t, 32, 8);
#endif

#define SIGNATURE(name, ret, ...) \
    _Static_assert(_Generic(&name, ret (LYNX_CALL *)(__VA_ARGS__): 1, default: 0), #name)
SIGNATURE(lynx_abi_version, uint32_t,
          void);
SIGNATURE(lynx_result_string, const char *,
          LynxResult);
SIGNATURE(lynx_detected_isa, lynx_isa_t,
          void);
SIGNATURE(lynx_alloc_aligned, void       *,
          size_t);
SIGNATURE(lynx_free_aligned, void,
          void *);
SIGNATURE(lynx_wire_pack, LynxResult,
          const lynx_wire_header_t *, lynx_wire_t *);
SIGNATURE(lynx_wire_unpack, LynxResult,
          const lynx_wire_t *, lynx_wire_header_t *);
SIGNATURE(lynx_recommend_profile, LynxResult,
          const lynx_config_t *, const lynx_workload_t *, lynx_config_t *);
SIGNATURE(lynx_describe, LynxResult,
          const lynx_config_t *, lynx_isa_t, lynx_info_t *);
SIGNATURE(lynx_inspect_wire, LynxResult,
          const lynx_wire_t *, lynx_isa_t, lynx_info_t *);
SIGNATURE(lynx_round_shard_bytes, LynxResult,
          const lynx_config_t *, uint64_t, uint64_t *);
SIGNATURE(lynx_plan_create, LynxResult,
          const lynx_config_t *, lynx_isa_t, lynx_plan_t **);
SIGNATURE(lynx_plan_from_wire, LynxResult,
          const lynx_wire_t *, lynx_isa_t, lynx_plan_t **);
SIGNATURE(lynx_plan_init, LynxResult,
          const lynx_config_t *, lynx_isa_t, void *, size_t, lynx_plan_t **);
SIGNATURE(lynx_plan_init_from_wire, LynxResult,
          const lynx_wire_t *, lynx_isa_t, void *, size_t, lynx_plan_t **);
SIGNATURE(lynx_plan_destroy, void,
          lynx_plan_t *);
SIGNATURE(lynx_plan_info, LynxResult,
          const lynx_plan_t *, lynx_info_t *);
SIGNATURE(lynx_node_info, LynxResult,
          const lynx_plan_t *, uint32_t, lynx_node_info_t *);
SIGNATURE(lynx_plane_info, LynxResult,
          const lynx_plan_t *, uint32_t, uint32_t, lynx_plane_extent_t *);
SIGNATURE(lynx_repair_sizes, LynxResult,
          const lynx_plan_t *, const lynx_repair_request_t *, const lynx_io_policy_t *, lynx_repair_sizes_t *);
SIGNATURE(lynx_prepare_repair, LynxResult,
          const lynx_plan_t *, const lynx_repair_request_t *, const lynx_io_policy_t *, void *, size_t, void *, size_t, lynx_schedule_t **);
SIGNATURE(lynx_schedule_create, LynxResult,
          const lynx_plan_t *, const lynx_repair_request_t *, const lynx_io_policy_t *, lynx_schedule_t **);
SIGNATURE(lynx_rebind_sizes, LynxResult,
          const lynx_plan_t *, const lynx_schedule_t *, const lynx_io_policy_t *, lynx_repair_sizes_t *);
SIGNATURE(lynx_rebind_io, LynxResult,
          const lynx_plan_t *, const lynx_schedule_t *, const lynx_io_policy_t *, void *, size_t, void *, size_t, lynx_schedule_t **);
SIGNATURE(lynx_schedule_info, LynxResult,
          const lynx_schedule_t *, lynx_schedule_info_t *);
SIGNATURE(lynx_schedule_destroy, void,
          lynx_schedule_t *);
SIGNATURE(lynx_requirements, LynxResult,
          const lynx_plan_t *, LynxOperation, const lynx_schedule_t *, const lynx_ec_request_t *, uint32_t, size_t, lynx_need_t *);
SIGNATURE(lynx_encode_shards, LynxResult,
          const lynx_plan_t *, const void *const *, void *const *, void *, size_t, const lynx_exec_t *);
SIGNATURE(lynx_verify_shards, LynxResult,
          const lynx_plan_t *, const void *const *, void *, size_t, const lynx_exec_t *);
SIGNATURE(lynx_recover_erasures, LynxResult,
          const lynx_plan_t *, lynx_mask_t, void *const *, void *, size_t, const lynx_exec_t *);
SIGNATURE(lynx_correct_errors, LynxResult,
          const lynx_plan_t *, const lynx_ec_request_t *, void *const *, void *, size_t, lynx_ec_result_t *, const lynx_exec_t *);
SIGNATURE(lynx_repair_flat, LynxResult,
          const lynx_plan_t *, const lynx_schedule_t *, const lynx_flat_io_t *, void *, size_t, const lynx_exec_t *);
SIGNATURE(lynx_encode, LynxResult,
          const lynx_plan_t *, const lynx_in_t *, const lynx_out_t *, const lynx_exec_t *);
SIGNATURE(lynx_verify, LynxResult,
          const lynx_plan_t *, const lynx_in_t *, const lynx_exec_t *);
SIGNATURE(lynx_repair_from_slices, LynxResult,
          const lynx_plan_t *, const lynx_schedule_t *, const lynx_in_t *, const lynx_out_t *, const lynx_exec_t *);
SIGNATURE(lynx_repair_batch, LynxResult,
          const lynx_plan_t *, const lynx_schedule_t *, const lynx_job_t *const *, size_t, LynxResult *);
SIGNATURE(lynx_locate, LynxResult,
          const lynx_plan_t *, const lynx_ec_request_t *, const lynx_in_t *, lynx_ec_result_t *, const lynx_exec_t *);
SIGNATURE(lynx_correct_views, LynxResult,
          const lynx_plan_t *, const lynx_ec_request_t *, const lynx_out_t *, lynx_ec_result_t *, const lynx_exec_t *);
SIGNATURE(lynx_digest, LynxResult,
          const lynx_plan_t *, const lynx_in_t *, uint64_t, uint64_t, const lynx_range_t *, lynx_hash_t *, const lynx_exec_t *);
SIGNATURE(lynx_xor_diff, LynxResult,
          const void *, const void *, void *, size_t);

#ifdef LYNX_ABI_BUILD_MAIN
int main(void) {
    const lynx_config_t cfg = lynx_lrc(LYNX_PROFILE_LRC_MR2_GF8, 20, 2, 3, 4096);
    const lynx_config_t icfg = lynx_lrc_interleaved(LYNX_PROFILE_LRC_MR3_GF8, 21, 3, 3, 4096);
    const uint32_t rs = lynx_lrc_logical_to_ring_slot(20, 2, 3, 1);
    const uint32_t ln = lynx_lrc_ring_slot_to_logical(20, 2, 3, rs);
    const uint32_t ps = lynx_flat_t16_logical_to_physical_slot(5, 7);
    const uint32_t fl = lynx_flat_t16_physical_to_logical_slot(ps, 7);
    return !(cfg.k == 20 && cfg.l == 2 && cfg.r == 3 && cfg.shard_bytes == 4096 &&
             icfg.layout == LYNX_LAYOUT_CIRCULAR_INTERLEAVED && ln == 1 && fl == 5);
}
#endif
