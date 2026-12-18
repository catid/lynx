/*
 * fuzz_lynx_wire_and_describe.cpp — Coverage-guided libFuzzer harness for
 * untrusted 64-byte wire descriptors, wire packing/unpacking, profile
 * recommendation, geometry discovery, and plan lifecycle / node introspection.
 */
#include <lynx/lynx.h>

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
    const LynxCpuIsa host_isa = lynx_detected_isa();
    require_true(host_isa != LYNX_ISA_AUTO);

    ByteReader br{data, size};
    const int32_t probe_rc = static_cast<int32_t>(br.u8()) - 40;
    const char* rc_str = lynx_result_string(static_cast<LynxResult>(probe_rc));
    require_true(rc_str != nullptr && rc_str[0] != '\0');

    // 1. Raw arbitrary-byte wire descriptor unpacking & inspection
    lynx_wire_descriptor_t raw_wire{};
    const std::size_t copy_n = (size < sizeof(raw_wire.bytes)) ? size : sizeof(raw_wire.bytes);
    if (copy_n > 0u) {
        std::memcpy(raw_wire.bytes, data, copy_n);
    }
    lynx_wire_header_t unp_hdr{};
    const LynxResult urc = lynx_wire_unpack(&raw_wire, &unp_hdr);
    if (urc == LYNX_SUCCESS) {
        lynx_wire_descriptor_t repacked{};
        if (lynx_wire_pack(&unp_hdr, &repacked) == LYNX_SUCCESS) {
            require_true(std::memcmp(repacked.bytes, raw_wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) == 0);
        }
    }

    lynx_config_t insp_cfg{};
    insp_cfg.struct_size = sizeof(insp_cfg);
    const LynxResult irc = lynx_inspect_wire(&raw_wire, &insp_cfg);
    lynx_info_t winfo{};
    winfo.struct_size = sizeof(winfo);
    const LynxResult wdrc = lynx_describe(nullptr, &raw_wire, LYNX_ISA_AUTO, &winfo);
    require_true((irc == LYNX_SUCCESS) == (wdrc == LYNX_SUCCESS));

    // 2. Structured + mutated wire header fuzzing
    static constexpr LynxProfile kProfiles[8] = {
        LYNX_PROFILE_AUTO,
        LYNX_CLAY_SHARED16,
        LYNX_PROFILE_SHARED16_R6,
        LYNX_PROFILE_FLAT64_R6,
        LYNX_PROFILE_TRANSPOSE_FLAT_T16,
        LYNX_LRC_MR_SUMRANK,
        LYNX_LRC_CAUCHY_OPT_DIST,
        static_cast<LynxProfile>(999u),
    };
    static constexpr LynxCode kFamilies[5] = {
        static_cast<LynxCode>(0u), LYNX_CODE_CLAY, LYNX_CODE_WIDE, LYNX_CODE_LRC, static_cast<LynxCode>(77u)
    };
    static constexpr LynxLayout kLayouts[7] = {
        LYNX_LAYOUT_AUTO, LYNX_LAYOUT_LINEAR, LYNX_LAYOUT_BALANCED,
        LYNX_LAYOUT_HOT_GROUP, LYNX_LAYOUT_SECTOR_AWARE, LYNX_SHARED_ROTATE,
        static_cast<LynxLayout>(99u)
    };

    lynx_config_t cfg{};
    cfg.struct_size      = (br.u8() == 0xFFu) ? 4u : static_cast<uint32_t>(sizeof(cfg));
    cfg.family           = kFamilies[br.u8() % 5u];
    cfg.profile          = kProfiles[br.u8() % 8u];
    cfg.layout           = kLayouts[br.u8() % 7u];
    cfg.layout_parameter = (br.u8() & 7u) == 0u ? br.u32() : 0u;
    cfg.k                = (br.u8() & 3u) == 0u ? br.u32() : (br.u8() % 68u);
    cfg.r                = (br.u8() & 3u) == 0u ? br.u32() : (br.u8() % 20u);
    cfg.l                = (br.u8() & 3u) == 0u ? br.u32() : (br.u8() % 8u);
    const uint8_t sb_sel = br.u8() & 7u;
    if (sb_sel == 0u) cfg.shard_bytes = 0u;
    else if (sb_sel == 1u) cfg.shard_bytes = static_cast<uint64_t>(br.u16()) * 512ULL;
    else if (sb_sel == 2u) cfg.shard_bytes = 4096ULL;
    else if (sb_sel == 3u) cfg.shard_bytes = 32768ULL;
    else if (sb_sel == 4u) cfg.shard_bytes = 65536ULL;
    else cfg.shard_bytes = br.u64();

    // Fuzz profile recommender
    lynx_workload_t wl{};
    wl.struct_size   = (br.u8() == 0xFEu) ? 1u : static_cast<uint32_t>(sizeof(wl));
    wl.workload      = br.u8() % 5u;
    wl.sector_bytes  = (br.u8() & 1u) ? 4096u : br.u32();
    wl.min_distance  = br.u8() % 20u;
    wl.require_caps  = br.u64();
    wl.typical_get   = br.u32();
    wl.typical_write = br.u32();
    lynx_config_t rec_cfg{};
    rec_cfg.struct_size = sizeof(rec_cfg);
    (void)lynx_recommend_profile(&cfg, (br.u8() & 1u) ? &wl : nullptr, &rec_cfg);

    const LynxCpuIsa isa_req = static_cast<LynxCpuIsa>(br.u8() % 9u);
    lynx_info_t info{};
    info.struct_size = sizeof(info);
    if (lynx_describe(&cfg, nullptr, isa_req, &info) == LYNX_SUCCESS) {
        // Bound (shard_bytes > 0) wire descriptors MUST unpack & repack bit-identically;
        // unbound discovery queries (shard_bytes == 0) MUST be rejected as stored wire headers.
        lynx_wire_header_t hdr{};
        if (cfg.shard_bytes > 0u) {
            require_true(lynx_wire_unpack(&info.wire, &hdr) == LYNX_SUCCESS);
            lynx_wire_descriptor_t packed{};
            require_true(lynx_wire_pack(&hdr, &packed) == LYNX_SUCCESS);
            require_true(std::memcmp(packed.bytes, info.wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) == 0);
        } else {
            require_true(lynx_wire_unpack(&info.wire, &hdr) != LYNX_SUCCESS);
        }

        // Bit-flip mutation on wire descriptor must either fail cleanly or describe a valid config
        lynx_wire_descriptor_t mutated = info.wire;
        mutated.bytes[br.u8() % LYNX_WIRE_DESCRIPTOR_BYTES] ^= static_cast<uint8_t>(1u << (br.u8() & 7u));
        lynx_config_t mut_cfg{};
        mut_cfg.struct_size = sizeof(mut_cfg);
        (void)lynx_inspect_wire(&mutated, &mut_cfg);

        // If shard_bytes > 0 and bounded, exercise lynx_plan_create (misaligned, undersized, and valid)
        if (cfg.shard_bytes > 0u && cfg.shard_bytes <= (1ULL << 20) && info.plan_bytes > 0u &&
            info.plan_bytes <= (1ULL << 20)) {
            const std::size_t pb = static_cast<std::size_t>(info.plan_bytes);
            void* arena = lynx_alloc_aligned(pb + 64u);
            if (arena != nullptr) {
                std::memset(arena, 0xDE, pb + 64u);
                LynxPlan* plan = nullptr;
                // Misaligned +1 B must be rejected cleanly
                require_true(
                    lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, static_cast<uint8_t*>(arena) + 1u, pb, &plan) ==
                    LYNX_BAD_ALIGNMENT);
                // Undersized pb - 1 must be rejected cleanly
                require_true(
                    lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, arena, pb - 1u, &plan) ==
                    LYNX_STORAGE_TOO_SMALL);
                if (lynx_plan_create(&cfg, nullptr, isa_req, arena, pb, &plan) == LYNX_SUCCESS && plan != nullptr) {
                    lynx_info_t pinfo{};
                    pinfo.struct_size = sizeof(pinfo);
                    require_true(lynx_plan_info(plan, &pinfo) == LYNX_SUCCESS);
                    require_true(std::memcmp(pinfo.wire_hash.bytes, info.wire_hash.bytes, LYNX_HASH_BYTES) == 0);

                    const uint32_t probe_node = br.u8() % (pinfo.n + 2u);
                    lynx_node_info_t ninfo{};
                    ninfo.struct_size = sizeof(ninfo);
                    (void)lynx_node_info(plan, probe_node, &ninfo);

                    uint32_t phys_slot = 0u;
                    const uint32_t probe_plane = br.u8() % (pinfo.alpha + 2u);
                    (void)lynx_plane_slot(plan, probe_node, probe_plane, &phys_slot);

                    lynx_plan_destroy(plan);
                }
                lynx_free_aligned(arena);
            }
        }
    }
    lynx_plan_destroy(nullptr);
    lynx_free_aligned(nullptr);
    return 0;
}
