// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track C1..C2 Unified Cyclic (201, 202, 211..213) & Flat Transposed-Parity
// (230) 7-ISA SIMD + A2 I/O Coalescer + A3 Verify-Then-Commit (VTC) Engine.
//
// Strictly zero inline function definitions and zero templates in this header
// so every library TU emits 0 .text COMDAT groups and 0 WEAK/UNIQUE FUNC
// symbols even at -O0. All orchestration TUs compile as ISA BASELINE (literal
// 0 SIMD) and route bulk linear algebra through frozen A1 KernelTable.

#ifndef LYNX_PROFILES_CYCLIC_CYCLIC_ENGINE_HPP
#define LYNX_PROFILES_CYCLIC_CYCLIC_ENGINE_HPP

#include <stddef.h>
#include <stdint.h>

#include "lynx/lynx.h"
#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "io/lynx_io_coalescer.hpp"
#include "cyclic_dft.hpp"
#include "cyclic_f2.hpp"
#include "transpose_flat_t16.hpp"

namespace lynx {
namespace cyclic {

static constexpr uint32_t kCyclicEngineMagic     = 0x43594331u; // "CYC1"
static constexpr size_t   kCyclicEngineAlignment = 64u;         // LYNX_ALIGNMENT
static constexpr uint32_t kDft257ExactMulCount   = 5683u;

enum CyclicEngineOp : uint32_t {
    CYCLIC_OP_ENCODE          = 1u,
    CYCLIC_OP_VERIFY          = 2u,
    CYCLIC_OP_PLAN_REPAIR     = 3u,
    CYCLIC_OP_REPAIR          = 4u,
    CYCLIC_OP_DECODE_ERASURES = 5u,
    CYCLIC_OP_DECODE_BDD      = 6u
};

// Placement-friendly unified Track C engine plan (pure POD, zero heap, fits
// comfortably inside lynx_wire.cpp's 8,192 B plan_bytes arena).
struct CyclicEnginePlan {
    uint32_t                          magic;
    LynxProfile                       profile;
    LynxLayout                        layout;
    LynxCpuIsa                        isa;
    uint32_t                          k;
    uint32_t                          r;
    uint32_t                          n;
    uint32_t                          alpha;
    uint32_t                          symbol_bytes;
    uint32_t                          reserved;
    uint64_t                          bound_shard_bytes; // 0 if unbound
    lynx_wire_descriptor_t            wire;
    lynx_hash_t                       wire_hash;
    const lynx_internal::KernelTable* kt;
    union {
        DftPlan     dft;
        F2Plan      f2;
        FlatT16Plan t16;
    } impl;
};

static_assert(sizeof(CyclicEnginePlan) <= 4096u,
              "CyclicEnginePlan must stay compact (<= 4 KiB << 8 KiB wire plan_bytes)");

// Repair I/O planning request bridging cyclic logical extents into A2 coalescer.
struct CyclicRepairPlanRequest {
    const uint32_t*         targets;         // 1 target (all profiles), 2 targets (230), or <= r (full)
    uint32_t                target_count;
    LynxRepairMode          method;          // LYNX_REPAIR_AUTO / SINGLE / PAIR / FULL
    uint32_t                request_flags;   // LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED
    const lynx_io_limits_t* limits;          // Nullable -> 4 KiB LYNX_IO_MIN_BYTES
    const uint32_t*         node_racks;      // Optional [node_rack_count] node -> rack map
    size_t                  node_rack_count; // Must be 0 iff node_racks == nullptr
};

// Initialize a unified CyclicEnginePlan for profile 201, 202, 211, 212, 213, or 230.
// `cfg->family` may be LYNX_CODE_WIDE or 0 (auto-resolved via describe_config_or_wire()).
// `isa == LYNX_ISA_AUTO` selects the host's best supported A1 KernelTable; an explicit
// ISA unsupported on the running CPU returns LYNX_PLATFORM_UNSUPPORTED.
// Computes canonical `wire` and `wire_hash` matching lynx_describe() bit-for-bit.
// Note: bound plans (`cfg->shard_bytes > 0`) enforce the exact wire-validated shard size
// (`min_shard_bytes` / `shard_multiple`), whereas unbound plans (`cfg->shard_bytes == 0`)
// accept any algebraically valid `alpha`-multiple `shard_bytes` (plus 16-byte E_16 stripes
// on 230) so callers and reference tests can exercise arbitrary subpacket sizes.
LynxResult cyclic_engine_init(CyclicEnginePlan*    plan,
                              const lynx_config_t* cfg,
                              LynxCpuIsa           isa) noexcept;

// Query exact 64-byte-aligned caller workspace requirement for `op` at `shard_bytes`.
// Zero hot-path heap allocations: callers supply a 64B-aligned workspace >= *out_bytes.
LynxResult cyclic_engine_workspace_bytes(const CyclicEnginePlan& plan,
                                         CyclicEngineOp          op,
                                         size_t                  shard_bytes,
                                         size_t*                 out_bytes) noexcept;

// Query exact 64B-aligned workspace size for `cyclic_engine_plan_repair()` taking into
// account any caller-supplied `req->limits` (resident slices, O_DIRECT regions, max_transfer).
LynxResult cyclic_engine_plan_repair_workspace_bytes(
    const CyclicEnginePlan&        plan,
    size_t                         shard_bytes,
    const CyclicRepairPlanRequest* req,
    size_t*                        out_bytes) noexcept;

// Query safe unsplit logical upper bounds on A2 CoalesceOutputs buffer capacities for a
// repair request (before caller-supplied `max_transfer` or `resident` fragmentation; when
// using small `max_transfer` or dense resident slices, add split slack or re-allocate from
// the exact counts returned on LYNX_STORAGE_TOO_SMALL).
LynxResult cyclic_engine_plan_repair_bounds(const CyclicEnginePlan& plan,
                                            uint32_t                target_count,
                                            size_t*                 out_max_exact,
                                            size_t*                 out_max_sources,
                                            size_t*                 out_max_map) noexcept;

// Query exact 64B-aligned workspace size for `cyclic_engine_repair_from_sources()`.
LynxResult cyclic_engine_repair_from_sources_workspace_bytes(
    const CyclicEnginePlan&                   plan,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    size_t                                    shard_bytes,
    size_t*                                   out_bytes) noexcept;

// 7-ISA SIMD systematic encode across all 6 profiles (201, 202, 211..213, 230).
// Bit-exact against C0 scalar reference and all 6 frozen golden parity SHA-256s.
LynxResult cyclic_engine_encode(const CyclicEnginePlan& plan,
                                const uint8_t* const*   data_shards,
                                uint8_t* const*         parity_shards,
                                size_t                  shard_bytes,
                                void*                   workspace,
                                size_t                  workspace_bytes) noexcept;

// 7-ISA SIMD full-stripe parity verification + optional A3 "LYNX-STRIPE-V1\0" SHA-256
// digest verification (when `auth != nullptr`, verified even when parity holds!).
LynxResult cyclic_engine_verify_stripe(const CyclicEnginePlan& plan,
                                       const uint8_t* const*   shards,
                                       size_t                  shard_bytes,
                                       const lynx_integrity_t* auth,
                                       void*                   workspace,
                                       size_t                  workspace_bytes) noexcept;

// Emit exact logical repair extents for 201/202, 211..213, or 230 and coalesce them
// through frozen A2 (`lynx_internal::io::coalesce_io_ranges`) into 4 KiB-aligned
// physical sources, piece mappings, and logical-vs-physical over-read stats.
LynxResult cyclic_engine_plan_repair(const CyclicEnginePlan&             plan,
                                     size_t                              shard_bytes,
                                     const CyclicRepairPlanRequest*      req,
                                     void*                               workspace,
                                     size_t                              workspace_bytes,
                                     lynx_internal::io::CoalesceOutputs* out) noexcept;

// 7-ISA SIMD single-node (all 6 profiles) or 2-node pair (230 Flat T16 cross-group
// 16.75S / same-group 60.625S) repair over contiguous helper shards, with optional
// Row-15 witness check (201/202) and optional A3 "LYNX-LEAF-V1\0" VTC (`auth != nullptr`).
// On ANY witness or A3 leaf VTC failure, ZERO bytes of `target_outs` are mutated.
LynxResult cyclic_engine_repair(const CyclicEnginePlan& plan,
                                const uint32_t*         targets,
                                uint32_t                target_count,
                                const uint8_t* const*   shards,
                                uint8_t* const*         target_outs,
                                size_t                  shard_bytes,
                                bool                    verify_witness,
                                const lynx_integrity_t* auth,
                                void*                   workspace,
                                size_t                  workspace_bytes,
                                uint64_t*               out_logical_bytes_read) noexcept;

// End-to-end A2 coalesced-source + A1 7-ISA SIMD + A3 "LYNX-LEAF-V1\0" VTC repair:
// reconstructs `targets[0..target_count-1]` strictly from the caller-read physical
// `source_buffers[0..source_count-1]` described by `io_plan` (unread subpackets are
// strictly nullptr-poisoned!). Rejects corrupted helpers via Row-15 witness or A3
// leaf VTC with ZERO bytes mutated in `target_outs`.
LynxResult cyclic_engine_repair_from_sources(
    const CyclicEnginePlan&                   plan,
    const uint32_t*                           targets,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    size_t                                    source_count,
    uint8_t* const*                           target_outs,
    size_t                                    shard_bytes,
    bool                                      verify_witness,
    const lynx_integrity_t*                   auth,
    void*                                     workspace,
    size_t                                    workspace_bytes) noexcept;

// 7-ISA SIMD full-stripe MDS erasure decode (`allow_silent_errors == false`, |E| <= R)
// or full-radius GRS Bounded-Distance Decode (`allow_silent_errors == true`,
// 2e + s <= R on 201/202/211..213) wrapped in A3 `verify_and_commit_stripe()`.
// Stages all modified shards in `workspace` and enforces full-lane parity replay +
// optional "LYNX-STRIPE-V1\0" SHA-256 verification (even when syndrome == 0!) BEFORE
// mutating a single byte of caller `shards[]`, `out_err_pos`, or `out_err_count`.
LynxResult cyclic_engine_decode(const CyclicEnginePlan& plan,
                                uint8_t* const*         shards,
                                const uint32_t*         erasure_pos,
                                uint32_t                erasure_count,
                                size_t                  shard_bytes,
                                LynxEcMode              ec_mode,
                                bool                    allow_silent_errors,
                                const lynx_integrity_t* auth,
                                void*                   workspace,
                                size_t                  workspace_bytes,
                                uint32_t*               out_err_pos,
                                uint32_t*               out_err_count) noexcept;

// Direct 5,683-mul Rader-Zeta Short-Karatsuba 257-point DFT over Artin-Schreier
// GF(2^16) (packed little-endian 2-byte [lo, hi] strips) via A1 KernelTable.
// `strip_bytes` must be even and > 0. Writes exact GF(2^16) mul count (= 5683)
// into `*out_mul_count` when non-null.
size_t dft257_gf16_strip_workspace_bytes(size_t strip_bytes) noexcept;

LynxResult dft257_gf16_strip_simd(const lynx_internal::KernelTable& kt,
                                  const uint8_t* const*             in_rows,
                                  uint8_t* const*                   out_rows,
                                  size_t                            strip_bytes,
                                  void*                             workspace,
                                  size_t                            workspace_bytes,
                                  uint32_t*                         out_mul_count) noexcept;

// ============================================================================
// Caller-Scheduled Strip-Parallel Execution (lynx_exec_t::parallel_for)
// ============================================================================

LynxResult cyclic_engine_workspace_bytes_mt(
    const CyclicEnginePlan& plan,
    CyclicEngineOp          op,
    size_t                  shard_bytes,
    uint32_t                workers,
    size_t*                 out_bytes) noexcept;

LynxResult cyclic_engine_repair_from_sources_workspace_bytes_mt(
    const CyclicEnginePlan&                   plan,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    size_t                                    shard_bytes,
    uint32_t                                  workers,
    size_t*                                   out_bytes) noexcept;

LynxResult cyclic_engine_encode_mt(
    const CyclicEnginePlan& plan,
    const uint8_t* const*   data_shards,
    uint8_t* const*         parity_shards,
    size_t                  shard_bytes,
    const lynx_exec_t*      exec,
    void*                   workspace,
    size_t                  workspace_bytes) noexcept;

LynxResult cyclic_engine_verify_stripe_mt(
    const CyclicEnginePlan& plan,
    const uint8_t* const*   shards,
    size_t                  shard_bytes,
    const lynx_integrity_t* auth,
    const lynx_exec_t*      exec,
    void*                   workspace,
    size_t                  workspace_bytes) noexcept;

LynxResult cyclic_engine_repair_mt(
    const CyclicEnginePlan& plan,
    const uint32_t*         targets,
    uint32_t                target_count,
    const uint8_t* const*   shards,
    uint8_t* const*         target_outs,
    size_t                  shard_bytes,
    bool                    verify_witness,
    const lynx_integrity_t* auth,
    const lynx_exec_t*      exec,
    void*                   workspace,
    size_t                  workspace_bytes,
    uint64_t*               out_logical_bytes_read) noexcept;

LynxResult cyclic_engine_repair_from_sources_mt(
    const CyclicEnginePlan&                   plan,
    const uint32_t*                           targets,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    size_t                                    source_count,
    uint8_t* const*                           target_outs,
    size_t                                    shard_bytes,
    bool                                      verify_witness,
    const lynx_integrity_t*                   auth,
    const lynx_exec_t*                        exec,
    void*                                     workspace,
    size_t                                    workspace_bytes) noexcept;

LynxResult cyclic_engine_decode_mt(
    const CyclicEnginePlan& plan,
    uint8_t* const*         shards,
    const uint32_t*         erasure_pos,
    uint32_t                erasure_count,
    size_t                  shard_bytes,
    LynxEcMode              ec_mode,
    bool                    allow_silent_errors,
    const lynx_integrity_t* auth,
    const lynx_exec_t*      exec,
    void*                   workspace,
    size_t                  workspace_bytes,
    uint32_t*               out_err_pos,
    uint32_t*               out_err_count) noexcept;

} // namespace cyclic
} // namespace lynx

#endif // LYNX_PROFILES_CYCLIC_CYCLIC_ENGINE_HPP
