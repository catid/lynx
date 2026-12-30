/*
 * fuzz_lynx_wire_and_describe.cpp — Coverage-guided libFuzzer harness for
 * untrusted 64-byte wire descriptors, wire packing/unpacking, profile
 * recommendation, shard-size rounding, geometry discovery, and plan lifecycle.
 */
#include <lynx/lynx.hpp>

#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

struct ByteReader {
    const uint8_t* p;
    std::size_t    rem;

    uint8_t u8() noexcept {
        if (rem == 0u) return 0u;
        const uint8_t v = *p++;
        --rem;
        return v;
    }
    uint16_t u16() noexcept {
        const uint16_t lo = u8();
        const uint16_t hi = u8();
        return static_cast<uint16_t>(lo | static_cast<uint16_t>(hi << 8u));
    }
    uint32_t u32() noexcept {
        const uint32_t b0 = u8();
        const uint32_t b1 = u8();
        const uint32_t b2 = u8();
        const uint32_t b3 = u8();
        return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
    uint64_t u64() noexcept {
        const uint64_t lo = u32();
        const uint64_t hi = u32();
        return lo | (hi << 32u);
    }
};

inline void require_true_at(bool cond, int line, const char* expr) noexcept {
    if (!cond) {
        std::fprintf(stderr, "FUZZ REQUIRE_TRUE failed at line %d: %s\n", line, expr);
        std::abort();
    }
}
#define require_true(cond) require_true_at((cond), __LINE__, #cond)

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    require_true((lynx_abi_version() >> 16u) == (LYNX_ABI_VERSION >> 16u));
    const lynx_isa_t host_isa = lynx_detected_isa();
    require_true(host_isa != LYNX_ISA_AUTO);

    ByteReader br{data, size};
    const int32_t probe_rc = static_cast<int32_t>(br.u8()) - 40;
    const char* rc_str = lynx_result_string(static_cast<LynxResult>(probe_rc));
    require_true(rc_str != nullptr && rc_str[0] != '\0');

    // 1. Raw arbitrary-byte wire descriptor unpacking, inspection & plan_from_wire
    lynx_wire_t raw_wire{};
    const std::size_t copy_n = (size < sizeof(raw_wire.bytes)) ? size : sizeof(raw_wire.bytes);
    if (copy_n > 0u) {
        std::memcpy(raw_wire.bytes, data, copy_n);
    }
    lynx_wire_header_t unp_hdr{};
    const LynxResult urc = lynx_wire_unpack(&raw_wire, &unp_hdr);
    if (urc == LYNX_SUCCESS) {
        lynx_wire_t repacked{};
        if (lynx_wire_pack(&unp_hdr, &repacked) == LYNX_SUCCESS) {
            require_true(std::memcmp(repacked.bytes, raw_wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) == 0);
        }
    }

    lynx_info_t insp_cfg{};
    const LynxResult irc = lynx_inspect_wire(&raw_wire, LYNX_ISA_SCALAR, &insp_cfg);
    lynx_info_t winfo{};
    const LynxResult wdrc = lynx_inspect_wire(&raw_wire, LYNX_ISA_AUTO, &winfo);
    require_true((irc == LYNX_SUCCESS) == (wdrc == LYNX_SUCCESS));
    if (irc == LYNX_SUCCESS && insp_cfg.plan_bytes <= (1ULL << 20)) {
        lynx_plan_t* rw_plan = nullptr;
        if (lynx_plan_from_wire(&raw_wire, LYNX_ISA_SCALAR, &rw_plan) == LYNX_SUCCESS && rw_plan != nullptr) {
            lynx_plan_destroy(rw_plan);
        }
    }

    // 2. Structured + mutated wire header fuzzing across all 7 profiles + DIAGONAL_MDS
    static constexpr lynx_profile_t kProfiles[10] = {
        LYNX_PROFILE_AUTO,
        LYNX_PROFILE_CLAY_SHARED16,
        LYNX_PROFILE_SHARED16_R6,
        LYNX_PROFILE_FLAT64_R6,
        LYNX_PROFILE_TRANSPOSE_FLAT_T16,
        LYNX_PROFILE_LRC_MR_SUMRANK,
        LYNX_PROFILE_LRC_MR2_GF8,
        LYNX_PROFILE_LRC_MR3_GF8,
        static_cast<lynx_profile_t>(301u),
        static_cast<lynx_profile_t>(999u),
    };
    static constexpr LynxLayout kLayouts[9] = {
        LYNX_LAYOUT_AUTO,
        LYNX_LAYOUT_LINEAR,
        2u,
        3u,
        LYNX_LAYOUT_SHARED_ROTATE,
        LYNX_LAYOUT_CIRCULAR_INTERLEAVED,
        LYNX_LAYOUT_DIAGONAL_MDS,
        10u,
        static_cast<LynxLayout>(99u),
    };

    lynx_config_t cfg{};
    cfg.profile          = kProfiles[br.u8() % 10u];
    cfg.layout           = kLayouts[br.u8() % 9u];
    cfg.layout_parameter = (br.u8() & 7u) == 0u ? (1u | br.u32()) : 0u;
    cfg.k                = (br.u8() & 3u) == 0u ? br.u32() : (br.u8() % 68u);
    cfg.r                = (br.u8() & 3u) == 0u ? br.u32() : (br.u8() % 20u);
    cfg.l                = (br.u8() & 3u) == 0u ? br.u32() : (br.u8() % 8u);
    const uint8_t sb_sel = br.u8() & 7u;
    if (sb_sel == 0u) cfg.shard_bytes = 0u;
    else if (sb_sel == 1u) cfg.shard_bytes = static_cast<uint64_t>(br.u16()) * 512ULL;
    else if (sb_sel == 2u) cfg.shard_bytes = 4096ULL;
    else if (sb_sel == 3u) cfg.shard_bytes = 32768ULL;
    else if (sb_sel == 4u) cfg.shard_bytes = 65536ULL;
    else if (sb_sel == 5u) cfg.shard_bytes = 131072ULL;
    else cfg.shard_bytes = br.u64();

    // Fuzz profile recommender & lynx_round_shard_bytes
    lynx_workload_t wl{};
    wl.workload      = br.u8() % 5u;
    wl.min_distance  = br.u8() % 20u;
    wl.require_caps  = br.u64();
    lynx_config_t rec_cfg{};
    (void)lynx_recommend_profile(&cfg, (br.u8() & 1u) ? &wl : nullptr, &rec_cfg);

    static constexpr uint64_t kRoundProbes[6] = {
        0ULL, 1ULL, 7ULL, 4097ULL, UINT64_MAX - 15ULL, UINT64_MAX
    };
    const uint64_t req_sb = (br.u8() & 1u) ? kRoundProbes[br.u8() % 6u] : br.u64();
    uint64_t rounded_sb = 0u;
    if (lynx_round_shard_bytes(&cfg, req_sb, &rounded_sb) == LYNX_SUCCESS) {
        require_true(rounded_sb >= req_sb && rounded_sb > 0u);
    }

    // Exercise inline topology helpers on hostile parameters
    (void)lynx_lrc_logical_to_ring_slot(cfg.k, cfg.l, cfg.r, br.u32());
    (void)lynx_lrc_ring_slot_to_logical(cfg.k, cfg.l, cfg.r, br.u32());
    (void)lynx_flat_t16_logical_to_physical_slot(br.u32(), br.u64());
    uint64_t out_psec = 0u;
    (void)lynx_flat_t16_diagonal_logical_to_physical_sector(br.u8(), br.u16(), br.u8(), br.u16());
    (void)lynx_flat_t16_diagonal_physical_to_logical_sector(br.u8(), br.u16(), br.u16(), &out_psec);

    const lynx_isa_t isa_req = static_cast<lynx_isa_t>(br.u8() % 10u);
    lynx_info_t info{};
    if (lynx_describe(&cfg, isa_req, &info) == LYNX_SUCCESS) {
        lynx_wire_header_t hdr{};
        if (cfg.shard_bytes > 0u) {
            require_true(lynx_wire_unpack(&info.wire, &hdr) == LYNX_SUCCESS);
            lynx_wire_t packed{};
            require_true(lynx_wire_pack(&hdr, &packed) == LYNX_SUCCESS);
            require_true(std::memcmp(packed.bytes, info.wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) == 0);

            // Non-zero reserved0 / reserved1 / layout_parameter must fail wire_pack
            lynx_wire_header_t bad_hdr = hdr;
            const uint8_t which_bad = br.u8() % 3u;
            if (which_bad == 0u) bad_hdr.reserved0 = 1u;
            else if (which_bad == 1u) bad_hdr.reserved1 = 1u;
            else bad_hdr.layout_parameter = 1u;
            lynx_wire_t bad_wire{};
            require_true(lynx_wire_pack(&bad_hdr, &bad_wire) != LYNX_SUCCESS);
        } else {
            require_true(lynx_wire_unpack(&info.wire, &hdr) != LYNX_SUCCESS);
        }

        // Bit-flip mutation on wire descriptor must either fail cleanly or describe a valid config
        lynx_wire_t mutated = info.wire;
        mutated.bytes[br.u8() % LYNX_WIRE_DESCRIPTOR_BYTES] ^= static_cast<uint8_t>(1u << (br.u8() & 7u));
        lynx_info_t mut_cfg{};
        (void)lynx_inspect_wire(&mutated, LYNX_ISA_AUTO, &mut_cfg);

        // If shard_bytes > 0 and bounded, exercise lynx_plan_init & lynx_plan_init_from_wire
        if (cfg.shard_bytes > 0u && cfg.shard_bytes <= (1ULL << 20) && info.plan_bytes > 0u &&
            info.plan_bytes <= (1ULL << 20)) {
            const std::size_t pb = static_cast<std::size_t>(info.plan_bytes);
            void* arena = lynx_alloc_aligned(pb + 64u);
            if (arena != nullptr) {
                std::memset(arena, 0xDE, pb + 64u);
                lynx_plan_t* plan = nullptr;
                require_true(
                    lynx_plan_init(&cfg, LYNX_ISA_AUTO, static_cast<uint8_t*>(arena) + 1u, pb, &plan) ==
                    LYNX_BAD_ALIGNMENT);
                require_true(
                    lynx_plan_init(&cfg, LYNX_ISA_AUTO, arena, pb - 1u, &plan) ==
                    LYNX_STORAGE_TOO_SMALL);
                const LynxResult init_rc = (br.u8() & 1u)
                    ? lynx_plan_init(&cfg, isa_req, arena, pb, &plan)
                    : lynx_plan_init_from_wire(&info.wire, isa_req, arena, pb, &plan);
                if (init_rc == LYNX_SUCCESS && plan != nullptr) {
                    lynx_info_t pinfo{};
                    require_true(lynx_plan_info(plan, &pinfo) == LYNX_SUCCESS);
                    require_true(std::memcmp(pinfo.wire_hash.bytes, info.wire_hash.bytes, LYNX_HASH_BYTES) == 0);

                    const uint32_t probe_node = br.u8() % (pinfo.n + 2u);
                    lynx_node_info_t ninfo{};
                    (void)lynx_node_info(plan, probe_node, &ninfo);

                    lynx_plane_extent_t extent{};
                    const uint32_t probe_plane = br.u8() % (pinfo.alpha + 2u);
                    (void)lynx_plane_info(plan, probe_node, probe_plane, &extent);

                    lynx_plan_destroy(plan);
                }

                // Exercise C++20 lynx::Plan & wrong-split lynx::encode_shards rejection
                lynx::Plan cpp_plan;
                if (cpp_plan.from_wire(info.wire, isa_req) == LYNX_SUCCESS) {
                    const void* dummy_ro[256]{};
                    void* dummy_rw[256]{};
                    const lynx_exec_t x = lynx::exec({});
                    if (hdr.k > 0u && info.n <= 256u) {
                        const std::size_t bad_k = static_cast<std::size_t>(hdr.k - 1u);
                        const std::size_t bad_m = static_cast<std::size_t>(info.n) - bad_k;
                        require_true(
                            lynx::encode_shards(
                                cpp_plan,
                                std::span<const void* const>(dummy_ro, bad_k),
                                std::span<void* const>(dummy_rw, bad_m),
                                x) == LYNX_INVALID_SIZE);
                    }
                }
                lynx_free_aligned(arena);
            }
        }
    }
    lynx_plan_destroy(nullptr);
    lynx_free_aligned(nullptr);
    return 0;
}
