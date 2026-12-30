/*
 * fuzz_lynx_c_api.cpp — Coverage-guided stateful libFuzzer harness exercising
 * Lynx Layer-1 & Layer-2 execution across all 7 profiles + DIAGONAL_MDS,
 * reserved/flag contract checks, AUTH_PMDS + BDD bit-rot locate/correct,
 * EXACT_SLOTS vs SOURCE_SLOTS binding-hash tampering, HELPER_AND_TARGET_SHA256
 * leaf authentication, Diagonal-MDS sector-burst repair, and 2-thread batch repair.
 */
#include <lynx/lynx.hpp>

#include <algorithm>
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
    LynxCode       fam;
    lynx_profile_t prof;
    LynxLayout     lay;
    uint32_t       k;
    uint32_t       r;
    uint32_t       l;
    uint64_t       sb;
};

static constexpr Preset kPresets[8] = {
    {LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_SHARED16,      LYNX_LAYOUT_SHARED_ROTATE,         6u,  4u, 0u,  4096ULL},
    {LYNX_CODE_CLAY, LYNX_PROFILE_SHARED16_R6,        LYNX_LAYOUT_SHARED_ROTATE,        10u,  6u, 0u,  4096ULL},
    {LYNX_CODE_CLAY, LYNX_PROFILE_FLAT64_R6,          LYNX_LAYOUT_LINEAR,               12u,  6u, 0u,  4608ULL},
    {LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR,               64u, 16u, 0u,  1024ULL},
    {LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_DIAGONAL_MDS,         64u, 16u, 0u, 65536ULL},
    {LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR_SUMRANK,     LYNX_LAYOUT_LINEAR,               12u,  2u, 2u,  4096ULL},
    {LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR2_GF8,        LYNX_LAYOUT_CIRCULAR_INTERLEAVED, 20u,  3u, 2u,  4096ULL},
    {LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR3_GF8,        LYNX_LAYOUT_LINEAR,               21u,  3u, 3u,  4096ULL},
};

lynx::ParallelExecutor& shared_pool() noexcept {
    static lynx::ParallelExecutor pool;
    static const bool ok = (lynx::ParallelExecutor::create(2u, pool) == LYNX_SUCCESS);
    require_true(ok);
    return pool;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    ByteReader br{data, size};
    const uint8_t psel = br.u8();
    static constexpr uint8_t kNonDiag[7] = {0u, 1u, 2u, 3u, 5u, 6u, 7u};
    const Preset& pr = ((psel & 15u) == 15u) ? kPresets[4] : kPresets[kNonDiag[psel % 7u]];
    const lynx_isa_t isa = (br.u8() & 1u) ? LYNX_ISA_AUTO : LYNX_ISA_SCALAR;
    const bool use_mt = (br.u8() & 1u) != 0u;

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
        lynx_plan_init_from_wire(&info.wire, isa, plan_mem, static_cast<std::size_t>(info.plan_bytes), &plan) ==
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

    // Exercise lynx_xor_diff (disjoint, supported diff == old in-place, and rejected overlaps)
    {
        std::vector<uint8_t> xdiff(sb, 0u);
        require_true(lynx_xor_diff(shards[0].data(), shards[1].data(), xdiff.data(), sb) == LYNX_SUCCESS);
        require_true(lynx_xor_diff(shards[0].data(), shards[1].data(), shards[1].data(), sb) == LYNX_OVERLAP);
        require_true(lynx_xor_diff(shards[0].data(), shards[1].data(), shards[0].data() + 1u, sb - 1u) == LYNX_OVERLAP);
        require_true(lynx_xor_diff(xdiff.data(), shards[1].data(), xdiff.data(), sb) == LYNX_SUCCESS);
        require_true(xdiff == shards[0]);
    }

    // 1. Encode + non-zero reserved/flags rejection + stripe digest + verify
    std::vector<lynx_ro_t> k_ro(pr.k);
    for (uint32_t i = 0u; i < pr.k; ++i) k_ro[i] = {shards[i].data(), sb};
    std::vector<lynx_rw_t> p_rw(p_cnt);
    for (uint32_t i = 0u; i < p_cnt; ++i) p_rw[i] = {shards[pr.k + i].data(), sb};

    const uint32_t workers = use_mt ? 2u : 1u;
    lynx_need_t need{};
    require_true(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, workers, n, &need) == LYNX_SUCCESS);
    const std::size_t ws_cap = need.workspace_bytes + 65536u;
    void* ws = lynx_alloc_aligned(ws_cap);
    if (ws == nullptr) {
        lynx_plan_destroy(plan);
        lynx_free_aligned(plan_mem);
        return 0;
    }

    lynx_in_t enc_in{0u, LYNX_EXACT_SLOTS, k_ro.data(), pr.k, nullptr, 0u, nullptr};
    lynx_out_t enc_out{0u, 0u, p_rw.data(), p_cnt, nullptr, 0u};
    lynx_exec_t exec = use_mt
        ? shared_pool().exec(lynx::Bytes(static_cast<std::byte*>(ws), ws_cap))
        : lynx_exec_t{0u, 1u, {ws, ws_cap}, nullptr, nullptr, nullptr, nullptr};

    // Hostile non-zero reserved / flags fields MUST fail closed with LYNX_INVALID_ARGUMENT
    {
        lynx_in_t bad_in = enc_in;
        bad_in.reserved = 1u;
        require_true(lynx_encode(plan, &bad_in, &enc_out, &exec) == LYNX_INVALID_ARGUMENT);
        lynx_out_t bad_out = enc_out;
        bad_out.reserved = 1u;
        require_true(lynx_encode(plan, &enc_in, &bad_out, &exec) == LYNX_INVALID_ARGUMENT);
        bad_out.reserved = 0u;
        bad_out.flags = 1u;
        require_true(lynx_encode(plan, &enc_in, &bad_out, &exec) == LYNX_INVALID_ARGUMENT);
        lynx_exec_t bad_exec = exec;
        bad_exec.reserved = 1u;
        require_true(lynx_encode(plan, &enc_in, &enc_out, &bad_exec) == LYNX_INVALID_ARGUMENT);
    }

    require_true(lynx_encode(plan, &enc_in, &enc_out, &exec) == LYNX_SUCCESS);

    lynx_hash_t stripe_dig{};
    require_true(lynx_digest(plan, &enc_in, 7ULL, 1ULL, nullptr, &stripe_dig, &exec) == LYNX_SUCCESS);

    std::vector<lynx_ro_t> n_ro(n);
    for (uint32_t i = 0u; i < n; ++i) n_ro[i] = {shards[i].data(), sb};
    lynx_in_t ver_in{0u, LYNX_EXACT_SLOTS, n_ro.data(), n, nullptr, 0u, nullptr};
    lynx_integrity_t auth{0u, LYNX_STRIPE_SHA256, 7ULL, 1ULL, stripe_dig, nullptr, 0u};
    {
        lynx_integrity_t bad_auth = auth;
        bad_auth.reserved = 1u;
        lynx_exec_t bad_auth_exec = exec;
        bad_auth_exec.auth = &bad_auth;
        require_true(lynx_verify(plan, &ver_in, &bad_auth_exec) == LYNX_INVALID_ARGUMENT);
    }
    lynx_exec_t auth_exec = exec;
    auth_exec.auth = &auth;
    require_true(lynx_verify(plan, &ver_in, &auth_exec) == LYNX_SUCCESS);

    // 2. Bounded-distance & AUTH_PMDS locate/correct + forged-digest zero-mutation atomicity
    if ((info.caps & LYNX_CAP_BDD) != 0u || (info.caps & LYNX_CAP_AUTH_PMDS) != 0u) {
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
        const bool try_pmds = ((info.caps & LYNX_CAP_AUTH_PMDS) != 0u) && ((br.u8() & 1u) != 0u);
        ec.mode = try_pmds ? LYNX_EC_AUTH_PMDS : LYNX_EC_BOUNDED_DISTANCE;
        ec.error_budget = LYNX_EC_MAX_RADIUS;
        if (try_pmds && (br.u8() & 1u) != 0u) {
            const uint32_t er_nd = (bad_nd + 1u + (br.u8() % (n - 1u))) % n;
            ec.erased.words[er_nd >> 6u] |= (1ULL << (er_nd & 63u));
            std::fill(mut[er_nd].begin(), mut[er_nd].end(), 0xEEu);
        }

        lynx_need_t cneed{};
        lynx_need_t lneed{};
        std::size_t req_ws = ws_cap;
        if (lynx_requirements(plan, LYNX_OP_CORRECT, nullptr, &ec, workers, n, &cneed) == LYNX_SUCCESS &&
            cneed.workspace_bytes > req_ws) {
            req_ws = cneed.workspace_bytes;
        }
        if (lynx_requirements(plan, LYNX_OP_LOCATE, nullptr, &ec, workers, n, &lneed) == LYNX_SUCCESS &&
            lneed.workspace_bytes > req_ws) {
            req_ws = lneed.workspace_bytes;
        }
        void* cws = ws;
        std::size_t cws_cap = ws_cap;
        bool free_cws = false;
        if (req_ws > cws_cap) {
            cws = lynx_alloc_aligned(req_ws);
            if (cws != nullptr) {
                cws_cap = req_ws;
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
        lynx_exec_t bad_exec = exec;
        bad_exec.workspace = {cws, cws_cap};
        bad_exec.auth = &forged;
        (void)lynx_locate(plan, &ec, &loc_in, &rep, &bad_exec);
        std::vector<std::vector<uint8_t>> snap = mut;
        const LynxResult brc = lynx_correct_views(plan, &ec, &cor_out, &rep, &bad_exec);
        require_true(brc != LYNX_SUCCESS);
        for (uint32_t i = 0u; i < n; ++i) {
            require_true(mut[i] == snap[i]);
        }

        // Valid auth heal must restore exact original stripe!
        lynx_exec_t ok_exec = exec;
        ok_exec.workspace = {cws, cws_cap};
        ok_exec.auth = &auth;
        if (lynx_correct_views(plan, &ec, &cor_out, &rep, &ok_exec) == LYNX_SUCCESS) {
            for (uint32_t i = 0u; i < n; ++i) {
                require_true(mut[i] == shards[i]);
            }
        }
        if (free_cws) lynx_free_aligned(cws);
    }

    // 3. Multi-node & Diagonal-MDS burst repair, binding-hash tampering, leaf auth, and 2-job batch repair
    lynx_repair_request_t rreq{};
    static constexpr LynxRepairMode kModes[6] = {
        LYNX_REPAIR_AUTO, LYNX_SINGLE, LYNX_PAIR, LYNX_FULL, LYNX_LOCAL_GROUP, LYNX_MULTI
    };
    rreq.method    = (br.u8() & 3u) == 0u ? kModes[br.u8() % 6u] : LYNX_REPAIR_AUTO;
    rreq.objective = (br.u8() & 3u) == 0u ? (br.u8() % 5u) : LYNX_MIN_BYTES;
    rreq.trust     = LYNX_TRUST_INPUTS;

    lynx_range_t diag_res[20]{};
    std::size_t diag_res_cnt = 0u;
    lynx_io_policy_t io_pol{};
    const lynx_io_policy_t* io_pol_ptr = nullptr;

    if (pr.lay == LYNX_LAYOUT_DIAGONAL_MDS && (br.u8() & 1u) != 0u) {
        // Exercise >16-node 4 KiB physical sector burst with resident intact complements!
        const uint32_t burst_cnt = 1u + (br.u8() % 19u);
        const uint32_t start_nd = br.u8() % n;
        const uint64_t bad_sec = static_cast<uint64_t>(br.u8() % 16u) * 4096ULL;
        for (uint32_t b = 0u; b < burst_cnt; ++b) {
            const uint32_t nd = (start_nd + b) % n;
            rreq.unavailable.words[nd >> 6u] |= (1ULL << (nd & 63u));
            if (b == 0u || (b & 1u) == 0u) {
                rreq.wanted.words[nd >> 6u] |= (1ULL << (nd & 63u));
            }
            if (bad_sec > 0u && diag_res_cnt < 20u) {
                diag_res[diag_res_cnt++] = {nd, LYNX_STORED, 0ULL, bad_sec};
            }
            if (bad_sec + 4096ULL < pr.sb && diag_res_cnt < 20u) {
                diag_res[diag_res_cnt++] = {nd, LYNX_STORED, bad_sec + 4096ULL, pr.sb - (bad_sec + 4096ULL)};
            }
        }
        io_pol.policy         = LYNX_IO_DEVICE;
        io_pol.sector_bytes   = 4096u;
        io_pol.resident       = diag_res_cnt > 0u ? diag_res : nullptr;
        io_pol.resident_count = diag_res_cnt;
        io_pol_ptr            = &io_pol;
    } else {
        // Include inadmissible (> r / > l + r) erasure counts on ~25% of runs to fuzz fail-closed planner paths
        const uint32_t max_er = ((br.u8() & 3u) == 0u) ? (pr.r + pr.l + 2u) : 2u;
        const uint32_t er_cnt = 1u + (br.u8() % (max_er > 0u ? max_er : 1u));
        for (uint32_t e = 0u; e < er_cnt; ++e) {
            const uint32_t nd = br.u8() % n;
            rreq.unavailable.words[nd >> 6u] |= (1ULL << (nd & 63u));
            if (e == 0u || (br.u8() & 1u) != 0u) {
                rreq.wanted.words[nd >> 6u] |= (1ULL << (nd & 63u));
            }
        }
    }

    lynx_schedule_t* sched = nullptr;
    if (lynx_schedule_create(plan, &rreq, io_pol_ptr, &sched) == LYNX_SUCCESS && sched != nullptr) {
        lynx_schedule_info_t io{};
        require_true(lynx_schedule_info(sched, &io) == LYNX_SUCCESS);

        std::vector<std::vector<uint8_t>> slice_bufs(io.source_count);
        std::vector<lynx_ro_t> s_ro(io.source_count);
        std::vector<uint8_t> flat_src;
        std::vector<lynx_piece_t> in_pcs(io.source_count);
        for (std::size_t i = 0u; i < io.source_count; ++i) {
            const lynx_source_t& src = io.sources[i];
            require_true(src.node < n && src.off + src.len <= pr.sb);
            const std::size_t slen = static_cast<std::size_t>(src.len);
            const std::size_t soff = static_cast<std::size_t>(src.off);
            slice_bufs[i].assign(shards[src.node].data() + soff, shards[src.node].data() + soff + slen);
            s_ro[i] = {slice_bufs[i].data(), slen};
            const std::size_t boff = flat_src.size();
            flat_src.insert(flat_src.end(), slice_bufs[i].begin(), slice_bufs[i].end());
            in_pcs[i] = {static_cast<uint32_t>(i), 0u, 0u, boff, src.len};
        }

        std::vector<std::vector<uint8_t>> out_bufs(io.output_count);
        std::vector<std::vector<uint8_t>> out_bufs2(io.output_count);
        std::vector<lynx_rw_t> o_rw(io.output_count);
        std::vector<lynx_rw_t> o_rw2(io.output_count);
        std::vector<uint8_t> flat_out;
        std::vector<lynx_piece_t> out_pcs(io.output_count);
        for (std::size_t o = 0u; o < io.output_count; ++o) {
            const std::size_t olen = static_cast<std::size_t>(io.outputs[o].len);
            out_bufs[o].assign(olen, 0xCCu);
            out_bufs2[o].assign(olen, 0xDDu);
            o_rw[o]  = {out_bufs[o].data(), olen};
            o_rw2[o] = {out_bufs2[o].data(), olen};
            const std::size_t boff = flat_out.size();
            flat_out.resize(boff + olen, 0xAAu);
            out_pcs[o] = {static_cast<uint32_t>(o), 0u, 0u, boff, io.outputs[o].len};
        }

        const lynx_hash_t bind = io.binding_hash;
        lynx_in_t rep_in{0u, LYNX_SOURCE_SLOTS, s_ro.data(), s_ro.size(), nullptr, 0u, &bind};
        lynx_out_t rep_out{0u, 0u, o_rw.data(), o_rw.size(), nullptr, 0u};

        lynx_need_t rneed{};
        if (io.output_count > 0u &&
            lynx_requirements(plan, LYNX_OP_REPAIR, sched, nullptr, workers, s_ro.size() + o_rw.size() + 4u, &rneed) ==
                LYNX_SUCCESS) {
            void* rws = ws;
            std::size_t rws_cap = ws_cap;
            bool free_rws = false;
            if (rneed.workspace_bytes > rws_cap) {
                rws = lynx_alloc_aligned(rneed.workspace_bytes);
                if (rws != nullptr) {
                    rws_cap = rneed.workspace_bytes;
                    free_rws = true;
                } else {
                    rws = ws;
                }
            }
            if (rneed.workspace_bytes <= rws_cap) {
                lynx_exec_t rexec = exec;
                rexec.workspace = {rws, rws_cap};

                // Tampered binding_hash on SOURCE_SLOTS MUST return LYNX_STALE with zero output mutation!
                {
                    lynx_hash_t stale_bind = bind;
                    stale_bind.bytes[0] ^= 0x01u;
                    lynx_in_t stale_in = rep_in;
                    stale_in.binding = &stale_bind;
                    require_true(lynx_repair_from_slices(plan, sched, &stale_in, &rep_out, &rexec) == LYNX_STALE);
                    for (std::size_t o = 0u; o < io.output_count; ++o) {
                        require_true(out_bufs[o][0] == 0xCCu);
                    }
                    // Non-null binding on EXACT_SLOTS MUST return LYNX_INVALID_ARGUMENT!
                    lynx_in_t bad_exact_in = rep_in;
                    bad_exact_in.space = LYNX_EXACT_SLOTS;
                    require_true(lynx_repair_from_slices(plan, sched, &bad_exact_in, &rep_out, &rexec) ==
                                 LYNX_INVALID_ARGUMENT);
                }

                // Exact slice repair & byte-for-byte verification against original stripe ranges
                require_true(lynx_repair_from_slices(plan, sched, &rep_in, &rep_out, &rexec) == LYNX_SUCCESS);
                for (std::size_t o = 0u; o < io.output_count; ++o) {
                    const lynx_range_t& rng = io.outputs[o];
                    require_true(
                        std::memcmp(
                            out_bufs[o].data(),
                            shards[rng.node].data() + static_cast<std::size_t>(rng.off),
                            static_cast<std::size_t>(rng.len)) == 0);
                }

                // Exercise LYNX_HELPER_AND_TARGET_SHA256 leaf commitment verification + tamper rejection
                if ((info.caps & LYNX_CAP_LEAVES) != 0u && io.exact_count + io.output_count <= 96u) {
                    std::vector<lynx_leaf_t> leaves(io.exact_count + io.output_count);
                    bool leaves_ok = true;
                    for (std::size_t e = 0u; e < io.exact_count; ++e) {
                        const lynx_range_t& er = io.exact[e];
                        const lynx_ro_t lro{shards[er.node].data() + static_cast<std::size_t>(er.off),
                                            static_cast<std::size_t>(er.len)};
                        const lynx_in_t lin{0u, LYNX_EXACT_SLOTS, &lro, 1u, nullptr, 0u, nullptr};
                        leaves[e].generation = 9ULL;
                        if (lynx_digest(plan, &lin, 7ULL, 9ULL, &er, &leaves[e].digest, &rexec) != LYNX_SUCCESS) {
                            leaves_ok = false;
                            break;
                        }
                    }
                    for (std::size_t o = 0u; leaves_ok && o < io.output_count; ++o) {
                        const lynx_range_t& orng = io.outputs[o];
                        const lynx_ro_t lro{shards[orng.node].data() + static_cast<std::size_t>(orng.off),
                                            static_cast<std::size_t>(orng.len)};
                        const lynx_in_t lin{0u, LYNX_EXACT_SLOTS, &lro, 1u, nullptr, 0u, nullptr};
                        leaves[io.exact_count + o].generation = 9ULL;
                        if (lynx_digest(plan, &lin, 7ULL, 9ULL, &orng, &leaves[io.exact_count + o].digest, &rexec) !=
                            LYNX_SUCCESS) {
                            leaves_ok = false;
                            break;
                        }
                    }
                    if (leaves_ok) {
                        for (auto& ob : out_bufs) std::fill(ob.begin(), ob.end(), 0x77u);
                        lynx_integrity_t leaf_auth{
                            0u, LYNX_HELPER_AND_TARGET_SHA256, 7ULL, 9ULL, {}, leaves.data(), leaves.size()};
                        lynx_exec_t la_exec = rexec;
                        la_exec.auth = &leaf_auth;
                        require_true(lynx_repair_from_slices(plan, sched, &rep_in, &rep_out, &la_exec) == LYNX_SUCCESS);

                        // Tamper last leaf digest -> MUST fail with LYNX_INTEGRITY_FAILURE and zero output mutation!
                        for (auto& ob : out_bufs) std::fill(ob.begin(), ob.end(), 0x66u);
                        leaves.back().digest.bytes[0] ^= 0x80u;
                        require_true(lynx_repair_from_slices(plan, sched, &rep_in, &rep_out, &la_exec) ==
                                     LYNX_INTEGRITY_FAILURE);
                        for (std::size_t o = 0u; o < io.output_count; ++o) {
                            require_true(out_bufs[o][0] == 0x66u);
                        }
                    }
                }

                // Multi-job lynx_repair_batch (including reserved != 0 rejection)
                void* rws2 = lynx_alloc_aligned(rws_cap);
                if (rws2 != nullptr) {
                    for (auto& ob : out_bufs) std::fill(ob.begin(), ob.end(), 0x55u);
                    for (auto& ob : out_bufs2) std::fill(ob.begin(), ob.end(), 0x44u);
                    lynx_out_t rep_out2{0u, 0u, o_rw2.data(), o_rw2.size(), nullptr, 0u};
                    lynx_exec_t rexec2 = rexec;
                    rexec2.workspace = {rws2, rws_cap};

                    lynx_job_t j0{0u, 0u, &rep_in, &rep_out, &rexec};
                    lynx_job_t j1{0u, 0u, &rep_in, &rep_out2, &rexec2};
                    const lynx_job_t* jobs[2] = {&j0, &j1};
                    LynxResult jst[2] = {LYNX_INTERNAL_ERROR, LYNX_INTERNAL_ERROR};

                    j1.reserved = 1u;
                    require_true(lynx_repair_batch(plan, sched, jobs, 2u, jst) == LYNX_INVALID_ARGUMENT);
                    j1.reserved = 0u;

                    require_true(lynx_repair_batch(plan, sched, jobs, 2u, jst) == LYNX_SUCCESS);
                    require_true(jst[0] == LYNX_SUCCESS && jst[1] == LYNX_SUCCESS);
                    for (std::size_t o = 0u; o < io.output_count; ++o) {
                        require_true(out_bufs[o] == out_bufs2[o]);
                    }
                    lynx_free_aligned(rws2);
                }

                // lynx_repair_flat
                std::fill(flat_out.begin(), flat_out.end(), 0xAAu);
                lynx_flat_io_t flat{LYNX_SOURCE_SLOTS, 0u, &bind,
                                    flat_src.data(), flat_src.size(), in_pcs.data(), in_pcs.size(),
                                    flat_out.data(), flat_out.size(), out_pcs.data(), out_pcs.size()};
                require_true(lynx_repair_flat(plan, sched, &flat, rws, rws_cap, &rexec) == LYNX_SUCCESS);
            }
            if (free_rws) lynx_free_aligned(rws);
        }

        lynx_schedule_destroy(sched);
    }

    lynx_free_aligned(ws);
    lynx_plan_destroy(plan);
    lynx_free_aligned(plan_mem);
    return 0;
}
