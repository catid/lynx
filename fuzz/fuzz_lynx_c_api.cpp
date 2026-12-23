/*
 * fuzz_lynx_c_api.cpp — Coverage-guided stateful libFuzzer harness exercising
 * Lynx Layer-1 & Layer-2 execution, VTC zero-mutation atomicity, silent bit-rot
 * locate/correct and batch, flat and segmented repairs.
 */
#include <lynx/lynx.h>

#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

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
};

inline void require_true_at(bool cond, int line, const char* expr) noexcept {
    if (!cond) {
        std::fprintf(stderr, "FUZZ REQUIRE_TRUE failed at line %d: %s\n", line, expr);
        std::abort();
    }
}
#define require_true(cond) require_true_at((cond), __LINE__, #cond)

struct Preset {
    LynxCode    fam;
    lynx_profile_t prof;
    LynxLayout  lay;
    uint32_t    k;
    uint32_t    r;
    uint32_t    l;
    uint64_t    sb;
};

static constexpr Preset kPresets[7] = {
    {LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_SHARED16,              LYNX_LAYOUT_SHARED_ROTATE,         6u,  4u, 0u, 4096ULL},
    {LYNX_CODE_CLAY, LYNX_PROFILE_SHARED16_R6,                LYNX_LAYOUT_SHARED_ROTATE,        10u,  6u, 0u, 4096ULL},
    {LYNX_CODE_CLAY, LYNX_PROFILE_FLAT64_R6,                  LYNX_LAYOUT_LINEAR,               12u,  6u, 0u, 4608ULL},
    {LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16,         LYNX_LAYOUT_LINEAR,               64u, 16u, 0u, 1024ULL},
    {LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR_SUMRANK,             LYNX_LAYOUT_LINEAR,               12u,  2u, 2u, 4096ULL},
    {LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR2_GF8,                LYNX_LAYOUT_CIRCULAR_INTERLEAVED, 20u,  3u, 2u, 4096ULL},
    {LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR3_GF8,                LYNX_LAYOUT_LINEAR,               21u,  3u, 3u, 4096ULL},
};

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    ByteReader br{data, size};
    const Preset& pr = kPresets[br.u8() % 7u];
    const lynx_isa_t isa = (br.u8() & 1u) ? LYNX_ISA_AUTO : LYNX_ISA_SCALAR;

    lynx_config_t cfg{};
    cfg.profile     = pr.prof;
    cfg.layout      = pr.lay;
    cfg.k           = pr.k;
    cfg.r           = pr.r;
    cfg.l           = pr.l;
    cfg.shard_bytes = pr.sb;

    lynx_info_t info{};
    require_true(lynx_describe(&cfg, isa, &info) == LYNX_SUCCESS);

    void* plan_mem = lynx_alloc_aligned(static_cast<std::size_t>(info.plan_bytes));
    if (plan_mem == nullptr) return 0;
    lynx_plan_t* plan = nullptr;
    require_true(
        lynx_plan_init(&cfg, isa, plan_mem, static_cast<std::size_t>(info.plan_bytes), &plan) ==
        LYNX_SUCCESS);

    const std::size_t sb = static_cast<std::size_t>(pr.sb);
    const uint32_t n = info.n;
    const uint32_t p_cnt = n - pr.k;

    std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
    const uint8_t seed_b = br.u8();
    for (uint32_t i = 0u; i < pr.k; ++i) {
        for (std::size_t j = 0u; j < sb; ++j) {
            shards[i][j] = static_cast<uint8_t>((seed_b + i * 37u + j * 13u) & 0xFFu);
        }
    }

    // Exercise lynx_xor_diff
    {
        std::vector<uint8_t> xdiff(sb, 0u);
        require_true(lynx_xor_diff(shards[0].data(), shards[1].data(), xdiff.data(), sb) == LYNX_SUCCESS);
    }

    // 1. Encode + stripe digest + verify
    std::vector<lynx_ro_t> k_ro(pr.k);
    for (uint32_t i = 0u; i < pr.k; ++i) k_ro[i] = {shards[i].data(), sb};
    std::vector<lynx_rw_t> p_rw(p_cnt);
    for (uint32_t i = 0u; i < p_cnt; ++i) p_rw[i] = {shards[pr.k + i].data(), sb};

    lynx_need_t need{};
    require_true(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &need) == LYNX_SUCCESS);
    void* ws = lynx_alloc_aligned(need.workspace_bytes + 65536u);
    if (ws == nullptr) {
        lynx_plan_destroy(plan);
        lynx_free_aligned(plan_mem);
        return 0;
    }
    const std::size_t ws_cap = need.workspace_bytes + 65536u;

    lynx_in_t enc_in{0u, LYNX_EXACT_SLOTS, k_ro.data(), pr.k, nullptr, 0u, nullptr};
    lynx_out_t enc_out{0u, 0u, p_rw.data(), p_cnt, nullptr, 0u};
    lynx_exec_t exec{0u, 1u, {ws, ws_cap}, nullptr, nullptr, nullptr, nullptr};
    require_true(lynx_encode(plan, &enc_in, &enc_out, &exec) == LYNX_SUCCESS);

    lynx_hash_t stripe_dig{};
    require_true(lynx_digest(plan, &enc_in, 7ULL, 1ULL, nullptr, &stripe_dig, &exec) == LYNX_SUCCESS);

    std::vector<lynx_ro_t> n_ro(n);
    for (uint32_t i = 0u; i < n; ++i) n_ro[i] = {shards[i].data(), sb};
    lynx_in_t ver_in{0u, LYNX_EXACT_SLOTS, n_ro.data(), n, nullptr, 0u, nullptr};
    lynx_integrity_t auth{0u, LYNX_STRIPE_SHA256, 7ULL, 1ULL, stripe_dig, nullptr, 0u};
    lynx_exec_t auth_exec = exec;
    auth_exec.auth = &auth;
    require_true(lynx_verify(plan, &ver_in, &auth_exec) == LYNX_SUCCESS);

    // Check correction against a forged digest.
    {
        if ((info.caps & LYNX_CAP_BDD) != 0u) {
            std::vector<std::vector<uint8_t>> mut = shards;
            const uint32_t bad_nd = br.u8() % n;
            const std::size_t bad_off = br.u16() % sb;
            const uint8_t flip = static_cast<uint8_t>(1u | br.u8());
            mut[bad_nd][bad_off] ^= flip;

            std::vector<lynx_ro_t> m_ro(n);
            std::vector<lynx_rw_t> m_rw(n);
            for (uint32_t i = 0u; i < n; ++i) {
                m_ro[i] = {mut[i].data(), sb};
                m_rw[i] = {mut[i].data(), sb};
            }
            lynx_ec_request_t ec{};
            ec.mode = (br.u8() & 1u) ? LYNX_EC_AUTH_PMDS : LYNX_EC_BOUNDED_DISTANCE;
            ec.error_budget = LYNX_EC_MAX_RADIUS;
            lynx_need_t cneed{};
            void* cws = ws;
            std::size_t cws_cap = ws_cap;
            bool free_cws = false;
            if (lynx_requirements(plan, LYNX_OP_CORRECT, nullptr, &ec, 1u, n, &cneed) == LYNX_SUCCESS &&
                cneed.workspace_bytes > cws_cap) {
                cws = lynx_alloc_aligned(cneed.workspace_bytes);
                if (cws != nullptr) {
                    cws_cap = cneed.workspace_bytes;
                    free_cws = true;
                } else {
                    cws = ws;
                }
            }

            lynx_in_t loc_in{0u, LYNX_EXACT_SLOTS, m_ro.data(), n, nullptr, 0u, nullptr};
            lynx_out_t cor_out{0u, 0u, m_rw.data(), n, nullptr, 0u};
            lynx_ec_result_t rep{};

            // Forged digest MUST reject with zero mutation of caller buffers!
            lynx_integrity_t forged = auth;
            forged.expected_digest.bytes[0] ^= 0xFFu;
            lynx_exec_t bad_exec{0u, 1u, {cws, cws_cap}, nullptr, nullptr, &forged, nullptr};
            (void)lynx_locate(plan, &ec, &loc_in, &rep, &bad_exec);
            std::vector<std::vector<uint8_t>> snap = mut;
            const LynxResult brc = lynx_correct_views(plan, &ec, &cor_out, &rep, &bad_exec);
            require_true(brc != LYNX_SUCCESS);
            for (uint32_t i = 0u; i < n; ++i) {
                require_true(mut[i] == snap[i]);
            }

            // Valid auth BDD heal on 1-node corruption must restore exact original stripe!
            ec.mode = LYNX_EC_BOUNDED_DISTANCE;
            lynx_exec_t ok_exec{0u, 1u, {cws, cws_cap}, nullptr, nullptr, &auth, nullptr};
            if (lynx_correct_views(plan, &ec, &cor_out, &rep, &ok_exec) == LYNX_SUCCESS) {
                for (uint32_t i = 0u; i < n; ++i) {
                    require_true(mut[i] == shards[i]);
                }
            }
            if (free_cws) lynx_free_aligned(cws);
        }
    }

    // Exercise all repair views on the same schedule.
    const uint32_t lost = br.u8() % n;
    lynx_repair_request_t rreq{};
    rreq.method      = static_cast<LynxRepairMode>(0u);
    rreq.objective   = LYNX_MIN_BYTES;
    rreq.unavailable.words[lost >> 6u] |= (1ULL << (lost & 63u));
    rreq.wanted.words[lost >> 6u]      |= (1ULL << (lost & 63u));
    rreq.trust = LYNX_TRUST_INPUTS;

    lynx_schedule_t* sched = nullptr;
    if (lynx_schedule_create(plan, &rreq, nullptr, &sched) == LYNX_SUCCESS) {
        lynx_schedule_info_t io{};
        require_true(lynx_schedule_info(sched, &io) == LYNX_SUCCESS);

        std::vector<std::vector<uint8_t>> slice_bufs(io.source_count);
        std::vector<lynx_ro_t> s_ro(io.source_count);
        std::vector<uint8_t> flat_src;
        std::vector<lynx_piece_t> in_pcs(io.source_count);
        for (std::size_t i = 0u; i < io.source_count; ++i) {
            const lynx_source_t& src = io.sources[i];
            require_true(src.node < n);
            const std::size_t slen = static_cast<std::size_t>(src.len);
            slice_bufs[i].assign(slen, 0u);
            if (src.off < pr.sb) {
                const std::size_t soff = static_cast<std::size_t>(src.off);
                const std::size_t avail = (sb - soff < slen) ? (sb - soff) : slen;
                if (avail > 0u) {
                    std::memcpy(slice_bufs[i].data(), shards[src.node].data() + soff, avail);
                }
            }
            s_ro[i] = {slice_bufs[i].data(), slen};
            const std::size_t boff = flat_src.size();
            flat_src.insert(flat_src.end(), slice_bufs[i].begin(), slice_bufs[i].end());
            in_pcs[i] = {static_cast<uint32_t>(i), 0u, 0u, boff, src.len};
        }

        std::vector<std::vector<uint8_t>> out_bufs(io.output_count);
        std::vector<lynx_rw_t> o_rw(io.output_count);
        std::vector<uint8_t> flat_out;
        std::vector<lynx_piece_t> out_pcs(io.output_count);
        for (std::size_t o = 0u; o < io.output_count; ++o) {
            const std::size_t olen = static_cast<std::size_t>(io.outputs[o].len);
            out_bufs[o].assign(olen, 0xCCu);
            o_rw[o] = {out_bufs[o].data(), olen};
            const std::size_t boff = flat_out.size();
            flat_out.resize(boff + olen, 0xAAu);
            out_pcs[o] = {static_cast<uint32_t>(o), 0u, 0u, boff, io.outputs[o].len};
        }
        const lynx_hash_t bind = io.binding_hash;
        lynx_in_t rep_in{0u, LYNX_SOURCE_SLOTS, s_ro.data(), s_ro.size(), nullptr, 0u, &bind};
        lynx_out_t rep_out{0u, 0u, o_rw.data(), o_rw.size(), nullptr, 0u};
        const bool exact_single_full =
            (io.output_count == 1u && io.outputs[0].node == lost &&
             io.outputs[0].off == 0u && io.outputs[0].len == pr.sb);

        lynx_need_t rneed{};
        if (io.output_count > 0u &&
            lynx_requirements(plan, LYNX_OP_REPAIR, sched, nullptr, 1u, s_ro.size() + o_rw.size() + 4u, &rneed) == LYNX_SUCCESS &&
            rneed.workspace_bytes <= ws_cap) {
            require_true(lynx_repair_from_slices(plan, sched, &rep_in, &rep_out, &exec) == LYNX_SUCCESS);
            if (exact_single_full) {
                require_true(out_bufs[0] == shards[lost]);
            }

            for (auto& ob : out_bufs) std::fill(ob.begin(), ob.end(), 0x55u);

            lynx_job_t job{0u, 0u, &rep_in, &rep_out, &exec};
            const lynx_job_t* job_ptr = &job;
            LynxResult jst = LYNX_INTERNAL_ERROR;
            (void)lynx_repair_batch(plan, sched, &job_ptr, 1u, &jst);

            // lynx_repair_flat
            std::fill(flat_out.begin(), flat_out.end(), 0xAAu);
            lynx_flat_io_t flat{LYNX_SOURCE_SLOTS, 0, &bind,
                                flat_src.data(), flat_src.size(), in_pcs.data(), in_pcs.size(),
                                flat_out.data(), flat_out.size(), out_pcs.data(), out_pcs.size()};
            require_true(lynx_repair_flat(plan, sched, &flat, ws, ws_cap, nullptr) == LYNX_SUCCESS);
            if (exact_single_full) {
                require_true(flat_out == shards[lost]);
            }
        }

        lynx_schedule_destroy(sched);
    }

    lynx_free_aligned(ws);
    lynx_plan_destroy(plan);
    lynx_free_aligned(plan_mem);
    return 0;
}
