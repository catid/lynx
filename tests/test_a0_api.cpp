/*
 * test_a0_api.cpp — Real Linked C++20 Consumer Exercising <lynx/lynx.hpp>
 * Against Compiled liblynx.so / liblynx.a (Zero Mocks).
 */

#include "lynx/lynx.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

int main() {
    if (lynx::abi_version() != LYNX_ABI_VERSION) return 1;
    if (std::strcmp(lynx::result_string(LYNX_SUCCESS), "LYNX_SUCCESS") != 0) return 2;
    const LynxCpuIsa host_isa = lynx::detected_isa();
    if (host_isa < LYNX_ISA_SCALAR || host_isa > LYNX_ISA_NEON) return 3;

    /* 1. Workspace aligned allocation + real move semantics against real allocator. */
    lynx::Workspace ws;
    if (ws.allocate(1024u) != LYNX_SUCCESS || !ws || ws.size() != 1024u) return 4;
    if ((reinterpret_cast<std::uintptr_t>(ws.data()) % LYNX_ALIGNMENT) != 0u) return 5;
    lynx::Workspace ws_moved = std::move(ws);
    if (ws || !ws_moved || ws_moved.size() != 1024u) return 6;
    ws = std::move(ws_moved);
    if (!ws || ws_moved || ws.size() != 1024u) return 7;

    /* 2. Describe, wire pack/unpack, inspect, and recommend via C++20 wrappers. */
    const lynx_config_t cfg = lynx::make_config(
        LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,
        10u, 4u, 0u, 1048576u);
    lynx_info_t info{};
    if (lynx::describe(&cfg, nullptr, info) != LYNX_SUCCESS) return 8;
    if (info.n != 14u || info.alpha != 256u) return 9;

    lynx_wire_header_t whdr{};
    lynx_wire_descriptor_t wdesc{};
    if (lynx::wire_unpack(info.wire, whdr) != LYNX_SUCCESS) return 10;
    if (lynx::wire_pack(whdr, wdesc) != LYNX_SUCCESS) return 11;
    if (std::memcmp(wdesc.bytes, info.wire.bytes, sizeof(wdesc.bytes)) != 0) return 12;

    lynx_config_t inspected{};
    if (lynx::inspect_wire(wdesc, inspected) != LYNX_SUCCESS ||
        inspected.profile != LYNX_PROFILE_CLAY_STANDARD) {
        return 13;
    }

    /* Real lynx::recommend_profile coverage (explicit family, capability, size). */
    lynx_config_t rec = lynx::zero_init<lynx_config_t>();
    const lynx_workload_t empty_wl = lynx::zero_init<lynx_workload_t>();
    const lynx_config_t wide_req = lynx::make_config(
        LYNX_CODE_WIDE, LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 64u, 16u, 0u, 16384u);
    lynx_workload_t wl = lynx::zero_init<lynx_workload_t>();
    wl.require_caps = LYNX_CAP_MDS | LYNX_CAP_BDD | LYNX_CAP_RANGE;
    if (lynx::recommend_profile(wide_req, wl, rec) != LYNX_SUCCESS ||
        rec.profile != LYNX_PROFILE_CYCLIC_F2_257) {
        return 14;
    }
    const lynx_config_t clay_small = lynx::make_config(
        LYNX_CODE_CLAY, LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 10u, 4u, 0u, 4096u);
    if (lynx::recommend_profile(clay_small, empty_wl, rec) != LYNX_SUCCESS ||
        rec.profile != LYNX_CLAY_SHARED16) {
        return 15;
    }
    const lynx_config_t rack_req = lynx::make_config(
        LYNX_CODE_RACK, LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 16u, 4u, 2u, 4096u);
    if (lynx::recommend_profile(rack_req, empty_wl, rec) != LYNX_UNSUPPORTED) {
        return 16;
    }

    /* 3. Verify 308 (H4_ORBIT, AUTH_PMDS gated pending ratification) & 309 (H4_SHIFT4). */
    const lynx_config_t c308 = lynx::make_config(
        LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_ORBIT, LYNX_LAYOUT_LINEAR,
        16u, 4u, 2u, 4096u);
    const lynx_config_t c309 = lynx::make_config(
        LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4, LYNX_LAYOUT_LINEAR,
        16u, 4u, 2u, 4096u);
    lynx_info_t i308{}, i309{};
    if (lynx::describe(&c308, nullptr, i308) != LYNX_SUCCESS ||
        i308.alpha != 1u || (i308.caps & LYNX_CAP_SAME_OFFSET) == 0u ||
        (i308.caps & LYNX_CAP_AUTH_PMDS) != 0u) {
        return 17;
    }
    if (lynx::describe(&c309, nullptr, i309) != LYNX_SUCCESS ||
        i309.alpha != 4u || (i309.caps & LYNX_CAP_SAME_OFFSET) != 0u ||
        (i309.caps & LYNX_CAP_MR) == 0u) {
        return 18;
    }

    /* 4. Real dispatched lynx::xor_diff + exact length & aliasing checks. */
    std::array<std::byte, 259> a{}, b{}, d{};
    for (std::size_t i = 0u; i < a.size(); ++i) {
        a[i] = static_cast<std::byte>((i * 13u + 7u) & 0xFFu);
        b[i] = static_cast<std::byte>((i * 29u + 3u) & 0xFFu);
    }
    if (lynx::xor_diff(a, b, d) != LYNX_SUCCESS) return 19;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        if (d[i] != (a[i] ^ b[i])) return 20;
    }
    if (lynx::xor_diff(a, a, a) != LYNX_OVERLAP) return 21;
    std::array<std::byte, 128> short_buf{};
    if (lynx::xor_diff(a, b, short_buf) != LYNX_INVALID_SIZE) return 22;

    /* 5. Real pre-read LYNX_AUTH_REQUIRED via lynx::locate & lynx::correct. */
    lynx::Plan empty_plan;
    lynx_ec_t ec = lynx::zero_init<lynx_ec_t>();
    ec.mode = LYNX_EC_AUTH_PMDS;
    lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
    const lynx_exec_t x = lynx::exec(ws.borrow());
    std::array<lynx_ro_t, 1> ro_b{{{a.data(), a.size()}}};
    std::array<lynx_rw_t, 1> rw_b{{{d.data(), d.size()}}};
    if (lynx::locate(empty_plan, ec, lynx::inputs(ro_b), rep, x) != LYNX_AUTH_REQUIRED) return 23;
    if (lynx::correct(empty_plan, ec, lynx::outputs(rw_b), rep, x) != LYNX_AUTH_REQUIRED) return 24;

    std::printf("test_a0_api (C++20): PASS (linked lynx.hpp, host_isa=%u, move + recommend + 308/309 + XOR + AUTH_PMDS verified)\n",
                host_isa);
    return 0;
}
