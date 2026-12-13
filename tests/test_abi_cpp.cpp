/*
 * test_abi_cpp.cpp — Exhaustive C++20 ABI Layout Parity, Zero-Overhead RAII,
 * Lifetime/Dangling-Temporary Rejection, Unconditional noexcept Coverage &
 * Standalone Mocked Runtime Transactional/Overlap Verification for lynx.hpp.
 *
 * Compiles cleanly under:
 *   g++ / clang++-20 -std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra
 *     -Wpedantic -Werror -Wconversion -Wshadow -Wpadded -Wold-style-cast -Wundef
 *   (with and without -fshort-enums; links standalone at BOTH -O0 and -O2
 *    when compiled with -DLYNX_ABI_BUILD_MAIN).
 */

#include "lynx/lynx.hpp"
#include "lynx/lynx.hpp" /* Double-inclusion guard check */

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kPtrBytes = sizeof(void*);
constexpr std::size_t kSzBytes  = sizeof(std::size_t);
constexpr std::size_t kPzBytes  = kPtrBytes + kSzBytes;

/* 1. Every public C ABI record MUST be standard-layout & trivially copyable. */
template <class T>
consteval bool is_abi_pod() noexcept {
    return std::is_standard_layout_v<T> && std::is_trivially_copyable_v<T>;
}

static_assert(is_abi_pod<lynx_wire_descriptor_t>());
static_assert(is_abi_pod<lynx_wire_header_t>());
static_assert(is_abi_pod<lynx_recipe_header_t>());
static_assert(is_abi_pod<lynx_hash_t>());
static_assert(is_abi_pod<lynx_mask_t>());
static_assert(is_abi_pod<lynx_ro_t>());
static_assert(is_abi_pod<lynx_rw_t>());
static_assert(is_abi_pod<lynx_range_t>());
static_assert(is_abi_pod<lynx_piece_t>());
static_assert(is_abi_pod<lynx_in_t>());
static_assert(is_abi_pod<lynx_out_t>());
static_assert(is_abi_pod<lynx_config_t>());
static_assert(is_abi_pod<lynx_workload_t>());
static_assert(is_abi_pod<lynx_info_t>());
static_assert(is_abi_pod<lynx_node_info_t>());
static_assert(is_abi_pod<lynx_region_t>());
static_assert(is_abi_pod<lynx_cost_t>());
static_assert(is_abi_pod<lynx_io_limits_t>());
static_assert(is_abi_pod<lynx_repair_request_t>());
static_assert(is_abi_pod<lynx_update_request_t>());
static_assert(is_abi_pod<lynx_scrub_request_t>());
static_assert(is_abi_pod<lynx_tile_t>());
static_assert(is_abi_pod<lynx_build_t>());
static_assert(is_abi_pod<lynx_source_t>());
static_assert(is_abi_pod<lynx_io_info_t>());
static_assert(is_abi_pod<lynx_leaf_t>());
static_assert(is_abi_pod<lynx_integrity_t>());
static_assert(is_abi_pod<lynx_ec_t>());
static_assert(is_abi_pod<lynx_error_report_t>());
static_assert(is_abi_pod<lynx_scrub_result_t>());
static_assert(is_abi_pod<lynx_diag_t>());
static_assert(is_abi_pod<lynx_exec_t>());
static_assert(is_abi_pod<lynx_need_t>());
static_assert(is_abi_pod<lynx_job_t>());
static_assert(is_abi_pod<lynx_frame_t>());
static_assert(is_abi_pod<lynx_graph_t>());
static_assert(is_abi_pod<lynx_epoch_t>());
static_assert(is_abi_pod<lynx_packet_id_t>());

/* 2. Exact C++20 sizeof parity with C11 across all 38 structs. */
static_assert(sizeof(lynx_wire_descriptor_t) == 64u);
static_assert(sizeof(lynx_wire_header_t) == 64u);
static_assert(sizeof(lynx_recipe_header_t) == 48u);
static_assert(sizeof(lynx_hash_t) == 32u);
static_assert(sizeof(lynx_mask_t) == 32u);
static_assert(sizeof(lynx_ro_t) == kPzBytes);
static_assert(sizeof(lynx_rw_t) == kPzBytes);
static_assert(sizeof(lynx_range_t) == 24u);
static_assert(sizeof(lynx_piece_t) == 32u);
static_assert(sizeof(lynx_in_t) == 8u + 2u * kPzBytes + kPtrBytes);
static_assert(sizeof(lynx_out_t) == 8u + 2u * kPzBytes);
static_assert(sizeof(lynx_config_t) == 40u);
static_assert(sizeof(lynx_workload_t) == 40u);
static_assert(sizeof(lynx_info_t) == 160u);
static_assert(sizeof(lynx_node_info_t) == 32u);
static_assert(sizeof(lynx_region_t) == 64u);
static_assert(sizeof(lynx_cost_t) == 40u);
static_assert(sizeof(lynx_io_limits_t) == 64u + 3u * kPzBytes);
static_assert(sizeof(lynx_repair_request_t) == 144u + kPzBytes);
static_assert(sizeof(lynx_update_request_t) == 48u + kPzBytes);
static_assert(sizeof(lynx_scrub_request_t) == 40u);
static_assert(sizeof(lynx_tile_t) == 56u + kPzBytes);
static_assert(sizeof(lynx_build_t) == 8u + 2u * kPzBytes + 2u * kSzBytes + kPtrBytes);
static_assert(sizeof(lynx_source_t) == 32u);
static_assert(sizeof(lynx_io_info_t) == 248u + 5u * kPzBytes);
static_assert(sizeof(lynx_leaf_t) == 40u);
static_assert(sizeof(lynx_integrity_t) == 56u + kPzBytes);
static_assert(sizeof(lynx_ec_t) == 48u);
static_assert(sizeof(lynx_error_report_t) == 88u);
static_assert(sizeof(lynx_scrub_result_t) == 104u);
static_assert(sizeof(lynx_diag_t) == 72u);
static_assert(sizeof(lynx_exec_t) == 8u + kPzBytes + 4u * kPtrBytes);
static_assert(sizeof(lynx_need_t) == 8u + 3u * kSzBytes);
static_assert(sizeof(lynx_job_t) == 8u + 3u * kPtrBytes);
static_assert(sizeof(lynx_frame_t) == 56u);
static_assert(sizeof(lynx_graph_t) == 8u + 2u * kPzBytes);
static_assert(sizeof(lynx_epoch_t) == 40u);
static_assert(sizeof(lynx_packet_id_t) == 80u);

/* 3. Zero-overhead RAII ownership & move-only contracts. */
static_assert(sizeof(lynx::Plan) == kPtrBytes);
static_assert(sizeof(lynx::Schedule) == kPtrBytes);
static_assert(sizeof(lynx::RepairPlan) == kPtrBytes);
static_assert(sizeof(lynx::DeltaPlan) == kPtrBytes);
static_assert(sizeof(lynx::ScrubPlan) == kPtrBytes);
static_assert(sizeof(lynx::Accumulator) == kPtrBytes);
static_assert(sizeof(lynx::Workspace) == 2u * kPtrBytes);

static_assert(!std::is_copy_constructible_v<lynx::Plan>);
static_assert(!std::is_copy_assignable_v<lynx::Plan>);
static_assert(std::is_nothrow_move_constructible_v<lynx::Plan>);
static_assert(std::is_nothrow_move_assignable_v<lynx::Plan>);
static_assert(std::is_nothrow_destructible_v<lynx::Plan>);

static_assert(!std::is_copy_constructible_v<lynx::Workspace>);
static_assert(!std::is_copy_assignable_v<lynx::Workspace>);
static_assert(std::is_nothrow_move_constructible_v<lynx::Workspace>);
static_assert(std::is_nothrow_move_assignable_v<lynx::Workspace>);
static_assert(std::is_nothrow_destructible_v<lynx::Workspace>);

/* 4. Lifetime & dangling-temporary rejection concepts (positive & negative). */
template <class T>
concept CanBorrow = requires(T&& ws) { static_cast<T&&>(ws).borrow(); };

template <class T>
concept CanData = requires(T&& ws) { static_cast<T&&>(ws).data(); };

template <class Sched>
concept CanIoPlanInfo = requires(Sched&& s, lynx_io_info_t& out) {
    lynx::io_plan_info(static_cast<Sched&&>(s), out);
};

template <class Sched>
concept CanGraph = requires(Sched&& s, lynx_graph_t& out) {
    lynx::graph(static_cast<Sched&&>(s), out);
};

template <class Pl, class Sched>
concept CanBeginRepair = requires(lynx::Accumulator& a, Pl&& p, Sched&& s,
                                  const lynx_epoch_t& e, lynx::Bytes mem) {
    lynx::begin_repair(a, static_cast<Pl&&>(p), static_cast<Sched&&>(s), e, mem);
};

template <class B>
concept CanInputs1 = requires(B&& b) { lynx::inputs(static_cast<B&&>(b)); };

template <class B, class P>
concept CanInputs2 = requires(B&& b, P&& p) {
    lynx::inputs(static_cast<B&&>(b), static_cast<P&&>(p));
};

template <class B>
concept CanOutputs1 = requires(B&& b) { lynx::outputs(static_cast<B&&>(b)); };

template <class B, class P>
concept CanOutputs2 = requires(B&& b, P&& p) {
    lynx::outputs(static_cast<B&&>(b), static_cast<P&&>(p));
};

/* Workspace lvalue-only borrow & data. */
static_assert(CanBorrow<lynx::Workspace&>);
static_assert(!CanBorrow<lynx::Workspace>);
static_assert(!CanBorrow<lynx::Workspace&&>);
static_assert(CanData<lynx::Workspace&>);
static_assert(CanData<const lynx::Workspace&>);
static_assert(!CanData<lynx::Workspace>);
static_assert(!CanData<const lynx::Workspace>);
static_assert(!CanData<lynx::Workspace&&>);
static_assert(!CanData<const lynx::Workspace&&>);

/* Parent-handle rvalue rejection for borrowed-view & retaining calls. */
static_assert(CanIoPlanInfo<const lynx::Schedule&>);
static_assert(CanIoPlanInfo<lynx::Schedule&>);
static_assert(!CanIoPlanInfo<lynx::Schedule>);
static_assert(!CanIoPlanInfo<lynx::Schedule&&>);
static_assert(!CanIoPlanInfo<const lynx::Schedule&&>);

static_assert(CanGraph<const lynx::Schedule&>);
static_assert(!CanGraph<lynx::Schedule>);
static_assert(!CanGraph<lynx::Schedule&&>);
static_assert(!CanGraph<const lynx::Schedule&&>);

static_assert(CanBeginRepair<const lynx::Plan&, const lynx::Schedule&>);
static_assert(!CanBeginRepair<lynx::Plan, const lynx::Schedule&>);
static_assert(!CanBeginRepair<const lynx::Plan&, lynx::Schedule>);
static_assert(!CanBeginRepair<lynx::Plan, lynx::Schedule>);
static_assert(!CanBeginRepair<const lynx::Plan&&, const lynx::Schedule&>);
static_assert(!CanBeginRepair<const lynx::Plan&, const lynx::Schedule&&>);

/* Schedule-producing wrappers reject rvalue Plan. */
template <class Pl>
concept CanPrepareWithPlan = requires(lynx::Schedule& q, Pl&& p,
                                      const lynx_repair_request_t& r,
                                      lynx::Bytes a, lynx::Bytes s) {
    lynx::prepare<lynx_plan_repair>(q, static_cast<Pl&&>(p), r, nullptr, a, s);
};
template <class Pl>
concept CanRebindWithPlan = requires(lynx::Schedule& q, Pl&& p,
                                     const lynx::Schedule& e,
                                     lynx::Bytes a, lynx::Bytes s) {
    lynx::rebind_io(q, static_cast<Pl&&>(p), e, nullptr, a, s);
};
template <class Pl>
concept CanRecipeImportWithPlan = requires(lynx::Schedule& q, Pl&& p,
                                           lynx::ConstBytes r,
                                           lynx::Bytes a, lynx::Bytes s) {
    lynx::recipe_import(q, static_cast<Pl&&>(p), r, a, s);
};
template <class Pl>
concept CanHelperPlanWithPlan = requires(lynx::Schedule& q, Pl&& p,
                                         const lynx::Schedule& e,
                                         lynx::Bytes a, lynx::Bytes s) {
    lynx::helper_plan(q, static_cast<Pl&&>(p), e, 0u, nullptr, a, s);
};

static_assert(CanPrepareWithPlan<const lynx::Plan&>);
static_assert(CanPrepareWithPlan<lynx::Plan&>);
static_assert(!CanPrepareWithPlan<lynx::Plan>);
static_assert(!CanPrepareWithPlan<lynx::Plan&&>);
static_assert(!CanPrepareWithPlan<const lynx::Plan&&>);

static_assert(CanRebindWithPlan<const lynx::Plan&>);
static_assert(!CanRebindWithPlan<lynx::Plan>);
static_assert(!CanRebindWithPlan<lynx::Plan&&>);
static_assert(!CanRebindWithPlan<const lynx::Plan&&>);

static_assert(CanRecipeImportWithPlan<const lynx::Plan&>);
static_assert(!CanRecipeImportWithPlan<lynx::Plan>);
static_assert(!CanRecipeImportWithPlan<lynx::Plan&&>);
static_assert(!CanRecipeImportWithPlan<const lynx::Plan&&>);

static_assert(CanHelperPlanWithPlan<const lynx::Plan&>);
static_assert(!CanHelperPlanWithPlan<lynx::Plan>);
static_assert(!CanHelperPlanWithPlan<lynx::Plan&&>);
static_assert(!CanHelperPlanWithPlan<const lynx::Plan&&>);

/* Braced temporary rejection concepts. */
template <class T>
concept CanBracedInputsBuf = requires { lynx::inputs({std::declval<T>()}); };
template <class T>
concept CanBracedOutputsBuf = requires { lynx::outputs({std::declval<T>()}); };
template <class T>
concept CanBracedInputsPieces = requires(std::span<const lynx_ro_t> b) {
    lynx::inputs(b, {std::declval<T>()});
};
template <class T>
concept CanBracedOutputsPieces = requires(std::span<const lynx_rw_t> b) {
    lynx::outputs(b, {std::declval<T>()});
};
template <class B>
concept CanDefaultEmptyPiecesIn = requires(B&& b, const lynx_hash_t* h) {
    lynx::inputs(static_cast<B&&>(b), {}, h);
};
template <class B>
concept CanDefaultEmptyPiecesOut = requires(B&& b) {
    lynx::outputs(static_cast<B&&>(b), {});
};

static_assert(!CanBracedInputsBuf<std::vector<lynx_ro_t>>);
static_assert(!CanBracedInputsBuf<std::array<lynx_ro_t, 1>>);
static_assert(!CanBracedOutputsBuf<std::vector<lynx_rw_t>>);
static_assert(!CanBracedOutputsBuf<std::array<lynx_rw_t, 1>>);
static_assert(!CanBracedInputsPieces<std::array<lynx_piece_t, 1>>);
static_assert(!CanBracedInputsPieces<std::vector<lynx_piece_t>>);
static_assert(!CanBracedOutputsPieces<std::array<lynx_piece_t, 1>>);
static_assert(!CanBracedOutputsPieces<std::vector<lynx_piece_t>>);
static_assert(CanDefaultEmptyPiecesIn<std::span<const lynx_ro_t>>);
static_assert(CanDefaultEmptyPiecesIn<std::array<lynx_ro_t, 1>&>);
static_assert(CanDefaultEmptyPiecesOut<std::span<const lynx_rw_t>>);
static_assert(CanDefaultEmptyPiecesOut<std::vector<lynx_rw_t>&>);

/* Temporary owning container rejection vs borrowed range / lvalue acceptance. */
static_assert(CanInputs1<std::span<const lynx_ro_t>>);
static_assert(CanInputs1<std::span<lynx_ro_t>>);
static_assert(CanInputs1<std::array<lynx_ro_t, 1>&>);
static_assert(CanInputs1<const std::array<lynx_ro_t, 1>&>);
static_assert(CanInputs1<std::vector<lynx_ro_t>&>);
static_assert(CanInputs1<const std::vector<lynx_ro_t>&>);
static_assert(CanInputs1<lynx_ro_t (&)[2]>);
static_assert(!CanInputs1<std::array<lynx_ro_t, 1>>);
static_assert(!CanInputs1<const std::array<lynx_ro_t, 1>>);
static_assert(!CanInputs1<std::vector<lynx_ro_t>>);
static_assert(!CanInputs2<std::span<const lynx_ro_t>, std::array<lynx_piece_t, 1>>);
static_assert(!CanInputs2<std::span<const lynx_ro_t>, std::vector<lynx_piece_t>>);
static_assert(CanInputs2<std::span<const lynx_ro_t>, std::vector<lynx_piece_t>&>);

static_assert(CanOutputs1<std::span<const lynx_rw_t>>);
static_assert(CanOutputs1<std::array<lynx_rw_t, 1>&>);
static_assert(CanOutputs1<std::vector<lynx_rw_t>&>);
static_assert(CanOutputs1<const std::vector<lynx_rw_t>&>);
static_assert(!CanOutputs1<std::array<lynx_rw_t, 1>>);
static_assert(!CanOutputs1<std::vector<lynx_rw_t>>);
static_assert(!CanOutputs2<std::span<const lynx_rw_t>, std::array<lynx_piece_t, 1>>);
static_assert(!CanOutputs2<std::span<const lynx_rw_t>, std::vector<lynx_piece_t>>);
static_assert(CanOutputs2<std::span<const lynx_rw_t>, std::vector<lynx_piece_t>&>);

/* Constrained generic bound<PlanFn> rejects mismatched signatures cleanly. */
template <auto Fn, class Req>
concept CanGenericBound = requires(const lynx::Plan& p, const Req& r,
                                   const lynx_io_limits_t* l, std::size_t& a, std::size_t& b) {
    lynx::bound<Fn>(p, r, l, a, b);
};
static_assert(CanGenericBound<lynx_plan_repair, lynx_repair_request_t>);
static_assert(CanGenericBound<lynx_plan_update, lynx_update_request_t>);
static_assert(CanGenericBound<lynx_plan_scrub, lynx_scrub_request_t>);
static_assert(CanGenericBound<lynx_plan_encode_range, lynx_tile_t>);
static_assert(!CanGenericBound<lynx_plan_repair, lynx_update_request_t>);
static_assert(!CanGenericBound<lynx_rebind_io, lynx::Schedule>);
static_assert(!CanGenericBound<lynx_recipe_import, lynx::ConstBytes>);

/* constexpr zero_init & span_ptr checks. */
static_assert(lynx::zero_init<lynx_repair_request_t>().struct_size == sizeof(lynx_repair_request_t));
static_assert(lynx::zero_init<lynx_io_limits_t>().struct_size == sizeof(lynx_io_limits_t));
static_assert(lynx::zero_init<lynx_scrub_result_t>().struct_size == sizeof(lynx_scrub_result_t));
static_assert(lynx::zero_init<lynx_error_report_t>().struct_size == sizeof(lynx_error_report_t));
static_assert(lynx::zero_init<lynx_diag_t>().struct_size == sizeof(lynx_diag_t));

/* 5. Unconditional unevaluated noexcept proofs for ALL lynx:: wrappers (0 ODR-use). */
static_assert(noexcept(lynx::span_ptr(std::declval<std::span<const std::byte>>())));
static_assert(noexcept(lynx::zero_init<lynx_config_t>()));
static_assert(noexcept(lynx::Workspace()));
static_assert(noexcept(static_cast<bool>(std::declval<const lynx::Workspace&>())));
static_assert(noexcept(lynx::Drop<LynxPlan, lynx_plan_destroy>{}(nullptr)));
static_assert(noexcept(lynx::abi_version()));
static_assert(noexcept(lynx::result_string(LYNX_SUCCESS)));
static_assert(noexcept(lynx::detected_isa()));
static_assert(noexcept(std::declval<lynx::Workspace&>().allocate(std::size_t{})));
static_assert(noexcept(std::declval<lynx::Workspace&>().reset()));
static_assert(noexcept(std::declval<lynx::Workspace&>().borrow()));
static_assert(noexcept(std::declval<lynx::Workspace&>().data()));
static_assert(noexcept(std::declval<const lynx::Workspace&>().data()));
static_assert(noexcept(std::declval<const lynx::Workspace&>().size()));
static_assert(noexcept(lynx::make_config(LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED,
                                         LYNX_LAYOUT_LINEAR, 16u, 3u, 2u, 4096u)));
static_assert(noexcept(lynx::exec(std::declval<lynx::BorrowedWorkspace>())));
static_assert(noexcept(lynx::inputs(std::declval<std::span<const lynx_ro_t>>())));
static_assert(noexcept(lynx::outputs(std::declval<std::span<const lynx_rw_t>>())));
static_assert(noexcept(lynx::wire_pack(std::declval<const lynx_wire_header_t&>(),
                                       std::declval<lynx_wire_descriptor_t&>())));
static_assert(noexcept(lynx::wire_unpack(std::declval<const lynx_wire_descriptor_t&>(),
                                         std::declval<lynx_wire_header_t&>())));
static_assert(noexcept(lynx::describe(std::declval<const lynx_config_t*>(), nullptr,
                                      std::declval<lynx_info_t&>())));
static_assert(noexcept(lynx::inspect_wire(std::declval<const lynx_wire_descriptor_t&>(),
                                          std::declval<lynx_config_t&>())));
static_assert(noexcept(lynx::recommend_profile(std::declval<const lynx_config_t&>(),
                                               std::declval<const lynx_workload_t&>(),
                                               std::declval<lynx_config_t&>())));
static_assert(noexcept(lynx::create(std::declval<lynx::Plan&>(), std::declval<lynx::Bytes>(),
                                    std::declval<const lynx_config_t*>())));
static_assert(noexcept(lynx::plan_info(std::declval<const lynx::Plan&>(),
                                       std::declval<lynx_info_t&>())));
static_assert(noexcept(lynx::node_info(std::declval<const lynx::Plan&>(), 0u,
                                       std::declval<lynx_node_info_t&>())));
static_assert(noexcept(lynx::plane_slot(std::declval<const lynx::Plan&>(), 0u, 0u,
                                        std::declval<uint32_t&>())));
static_assert(noexcept(lynx::io_plan_info(std::declval<const lynx::Schedule&>(),
                                          std::declval<lynx_io_info_t&>())));
static_assert(noexcept(lynx::requirements(std::declval<const lynx::Plan&>(), LYNX_OP_REPAIR,
                                          std::declval<const lynx::Schedule*>(), nullptr,
                                          1u, 16u, std::declval<lynx_need_t&>())));
static_assert(noexcept(lynx::bound<lynx_plan_repair>(
    std::declval<const lynx::Plan&>(), std::declval<const lynx_repair_request_t&>(),
    nullptr, std::declval<std::size_t&>(), std::declval<std::size_t&>())));
static_assert(noexcept(lynx::measure<lynx_plan_repair>(
    std::declval<const lynx::Plan&>(), std::declval<const lynx_repair_request_t&>(),
    nullptr, std::declval<lynx::Bytes>(), std::declval<std::size_t&>())));
static_assert(noexcept(lynx::prepare<lynx_plan_repair>(
    std::declval<lynx::Schedule&>(), std::declval<const lynx::Plan&>(),
    std::declval<const lynx_repair_request_t&>(), nullptr,
    std::declval<lynx::Bytes>(), std::declval<lynx::Bytes>())));
static_assert(noexcept(lynx::rebind_io_bound(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(), nullptr,
    std::declval<std::size_t&>(), std::declval<std::size_t&>())));
static_assert(noexcept(lynx::rebind_io_measure(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(), nullptr,
    std::declval<lynx::Bytes>(), std::declval<std::size_t&>())));
static_assert(noexcept(lynx::rebind_io(
    std::declval<lynx::Schedule&>(), std::declval<const lynx::Plan&>(),
    std::declval<const lynx::Schedule&>(), nullptr,
    std::declval<lynx::Bytes>(), std::declval<lynx::Bytes>())));
static_assert(noexcept(lynx::encode(std::declval<const lynx::Plan&>(),
                                    std::declval<const lynx_in_t&>(),
                                    std::declval<const lynx_out_t&>(),
                                    std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::run(std::declval<const lynx::Plan&>(),
                                 std::declval<const lynx::Schedule&>(),
                                 std::declval<const lynx_in_t&>(),
                                 std::declval<const lynx_out_t&>(),
                                 std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::run<lynx_update_delta>(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(),
    std::declval<const lynx_in_t&>(), std::declval<const lynx_out_t&>(),
    std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::run<lynx_encode_range>(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(),
    std::declval<const lynx_in_t&>(), std::declval<const lynx_out_t&>(),
    std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::run<lynx_degraded_read_range>(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(),
    std::declval<const lynx_in_t&>(), std::declval<const lynx_out_t&>(),
    std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::run<lynx_repair_private>(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(),
    std::declval<const lynx_in_t&>(), std::declval<const lynx_out_t&>(),
    std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::run<lynx_helper_project>(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(),
    std::declval<const lynx_in_t&>(), std::declval<const lynx_out_t&>(),
    std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::verify(std::declval<const lynx::Plan&>(),
                                    std::declval<const lynx_in_t&>(),
                                    std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::scrub(std::declval<const lynx::Plan&>(),
                                   std::declval<const lynx::Schedule&>(),
                                   std::declval<const lynx_in_t&>(),
                                   std::declval<lynx_scrub_result_t&>(),
                                   std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::locate(std::declval<const lynx::Plan&>(),
                                    std::declval<const lynx_ec_t&>(),
                                    std::declval<const lynx_in_t&>(),
                                    std::declval<lynx_error_report_t&>(),
                                    std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::correct(std::declval<const lynx::Plan&>(),
                                     std::declval<const lynx_ec_t&>(),
                                     std::declval<const lynx_out_t&>(),
                                     std::declval<lynx_error_report_t&>(),
                                     std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::digest(std::declval<const lynx::Plan&>(),
                                    std::declval<const lynx_in_t&>(),
                                    1u, 2u, nullptr, std::declval<lynx_hash_t&>(),
                                    std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::xor_diff(std::declval<lynx::ConstBytes>(),
                                      std::declval<lynx::ConstBytes>(),
                                      std::declval<lynx::Bytes>())));
static_assert(noexcept(lynx::repair_batch(std::declval<const lynx::Plan&>(),
                                          std::declval<const lynx::Schedule&>(),
                                          std::declval<std::span<const lynx_job_t* const>>(),
                                          std::declval<std::span<LynxResult>>())));
static_assert(noexcept(lynx::repair_flat(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(),
    std::declval<lynx::ConstBytes>(), std::declval<std::span<const lynx_piece_t>>(),
    std::declval<lynx::Bytes>(), std::declval<std::span<const lynx_piece_t>>(),
    std::declval<lynx::BorrowedWorkspace>())));
static_assert(noexcept(lynx::recipe_size(std::declval<const lynx::Schedule&>(),
                                         std::declval<std::size_t&>())));
static_assert(noexcept(lynx::recipe_export(std::declval<const lynx::Schedule&>(),
                                           std::declval<lynx::Bytes>(),
                                           std::declval<std::size_t&>())));
static_assert(noexcept(lynx::recipe_import_bound(
    std::declval<const lynx::Plan&>(), std::declval<lynx::ConstBytes>(),
    std::declval<std::size_t&>(), std::declval<std::size_t&>())));
static_assert(noexcept(lynx::recipe_import_measure(
    std::declval<const lynx::Plan&>(), std::declval<lynx::ConstBytes>(),
    std::declval<lynx::Bytes>(), std::declval<std::size_t&>())));
static_assert(noexcept(lynx::recipe_import(
    std::declval<lynx::Schedule&>(), std::declval<const lynx::Plan&>(),
    std::declval<lynx::ConstBytes>(), std::declval<lynx::Bytes>(),
    std::declval<lynx::Bytes>())));
static_assert(noexcept(lynx::graph(std::declval<const lynx::Schedule&>(),
                                   std::declval<lynx_graph_t&>())));
static_assert(noexcept(lynx::helper_plan_bound(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(), 0u, nullptr,
    std::declval<std::size_t&>(), std::declval<std::size_t&>())));
static_assert(noexcept(lynx::helper_plan_measure(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(), 0u, nullptr,
    std::declval<lynx::Bytes>(), std::declval<std::size_t&>())));
static_assert(noexcept(lynx::helper_plan(
    std::declval<lynx::Schedule&>(), std::declval<const lynx::Plan&>(),
    std::declval<const lynx::Schedule&>(), 0u, nullptr,
    std::declval<lynx::Bytes>(), std::declval<lynx::Bytes>())));
static_assert(noexcept(lynx::rack_aggregate(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(),
    std::declval<const lynx_packet_id_t&>(), std::declval<std::span<const lynx_packet_id_t>>(),
    std::declval<const lynx_in_t&>(), std::declval<const lynx_out_t&>(),
    std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::begin_repair(
    std::declval<lynx::Accumulator&>(), std::declval<const lynx::Plan&>(),
    std::declval<const lynx::Schedule&>(), std::declval<const lynx_epoch_t&>(),
    std::declval<lynx::Bytes>())));
static_assert(noexcept(lynx::accumulate(
    std::declval<lynx::Accumulator&>(), std::declval<const lynx_packet_id_t&>(),
    std::declval<const lynx_in_t&>(), std::declval<const lynx_exec_t&>())));
static_assert(noexcept(lynx::finalize(
    std::declval<lynx::Accumulator&>(), std::declval<const lynx_out_t&>(),
    std::declval<const lynx_exec_t&>())));

/*
 * 6. Full body instantiation probe for -fsyntax-only / -c object builds.
 * Guarded out of standalone -DLYNX_ABI_BUILD_MAIN executables so GCC -O0
 * links cleanly without pulling in unmocked C backend symbols.
 */
#if !defined(LYNX_ABI_BUILD_MAIN)
[[maybe_unused]] LynxResult instantiate_all_wrappers_syntax_only(
    lynx::Workspace&               ws,
    std::span<std::byte>           plan_arena,
    std::span<std::byte>           s1_arena,
    std::span<std::byte>           s2_arena,
    std::span<std::byte>           s3_arena,
    std::span<std::byte>           s4_arena,
    std::span<std::byte>           s5_arena,
    std::span<std::byte>           s6_arena,
    std::span<std::byte>           s7_arena,
    std::span<std::byte>           acc_arena,
    std::span<std::byte>           scratch,
    std::span<const std::byte>     ro_bytes,
    std::span<std::byte>           rw_bytes,
    std::span<const lynx_ro_t>     ro_bufs,
    std::span<const lynx_rw_t>     rw_bufs,
    std::span<const lynx_piece_t>  pieces,
    const lynx_hash_t*             binding,
    const lynx_io_limits_t*        limits,
    const lynx_repair_request_t&   rep_req,
    const lynx_update_request_t&   upd_req,
    const lynx_scrub_request_t&    scr_req,
    const lynx_tile_t&             tile_req,
    const lynx_ec_t&               ec,
    const lynx_epoch_t&            epoch,
    const lynx_packet_id_t&        pkt_id,
    std::span<const lynx_job_t* const> jobs,
    std::span<LynxResult>          statuses) noexcept {
    (void)lynx::abi_version();
    (void)lynx::result_string(LYNX_SUCCESS);
    (void)lynx::detected_isa();

    const lynx_config_t cfg = lynx::make_config(
        LYNX_CODE_CLAY, LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE, 16u, 4u, 0u, 65536u);
    const lynx_workload_t wl{
        static_cast<uint32_t>(sizeof(lynx_workload_t)), LYNX_OBJECT, 4096u, 5u,
        LYNX_CAP_MDS | LYNX_CAP_BDD, 65536u, 4096u};
    lynx::Plan plan;
    lynx::Schedule s1, s2, s3, s4, s5, s6, s7;
    lynx::Accumulator accum;
    lynx_config_t rec_cfg{};
    lynx_info_t info{};
    lynx_node_info_t ninfo{};
    lynx_io_info_t ioinfo{};
    lynx_need_t need{};
    lynx_scrub_result_t sres = lynx::zero_init<lynx_scrub_result_t>();
    lynx_error_report_t erep = lynx::zero_init<lynx_error_report_t>();
    lynx_hash_t digest_out{};
    lynx_wire_header_t whdr{};
    lynx_wire_descriptor_t wdesc{};
    lynx_graph_t gview{};
    uint32_t phys_slot = 0u;
    std::size_t st_b = 0u, sc_b = 0u, written = 0u;
    const lynx_packet_id_t parent_pkts[1] = {pkt_id};

    const lynx_exec_t x        = lynx::exec(ws.borrow());
    const lynx_in_t   in_exact = lynx::inputs(ro_bufs);
    const lynx_in_t   in_bound = lynx::inputs(ro_bufs, pieces, binding);
    const lynx_out_t  out_view = lynx::outputs(rw_bufs, pieces);

    LynxResult rc = lynx::wire_pack(whdr, wdesc);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::wire_unpack(wdesc, whdr);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::describe(&cfg, nullptr, info);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::inspect_wire(info.wire, rec_cfg);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::recommend_profile(cfg, wl, rec_cfg);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::create(plan, plan_arena, &cfg);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::plan_info(plan, info);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::node_info(plan, 0u, ninfo);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::plane_slot(plan, 0u, 0u, phys_slot);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::bound<lynx_plan_repair>(plan, rep_req, limits, st_b, sc_b);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::measure<lynx_plan_repair>(plan, rep_req, limits, scratch, st_b);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::prepare<lynx_plan_repair>(s1, plan, rep_req, limits, s1_arena, scratch);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::prepare<lynx_plan_update>(s2, plan, upd_req, limits, s2_arena, scratch);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::prepare<lynx_plan_scrub>(s3, plan, scr_req, limits, s3_arena, scratch);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::prepare<lynx_plan_encode_range>(s4, plan, tile_req, limits, s4_arena, scratch);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::rebind_io_bound(plan, s1, limits, st_b, sc_b);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::rebind_io_measure(plan, s1, limits, scratch, st_b);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::rebind_io(s5, plan, s1, limits, s5_arena, scratch);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::io_plan_info(s1, ioinfo);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::requirements(plan, LYNX_OP_REPAIR, &s1, nullptr, 1u, 16u, need);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::encode(plan, in_exact, out_view, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::run(plan, s1, in_bound, out_view, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::run<lynx_update_delta>(plan, s2, in_exact, out_view, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::run<lynx_encode_range>(plan, s4, in_exact, out_view, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::run<lynx_degraded_read_range>(plan, s1, in_bound, out_view, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::run<lynx_repair_private>(plan, s1, in_bound, out_view, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::verify(plan, in_exact, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::scrub(plan, s3, in_bound, sres, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::locate(plan, ec, in_exact, erep, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::correct(plan, ec, out_view, erep, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::digest(plan, in_exact, 1u, 2u, nullptr, digest_out, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::xor_diff(ro_bytes, ro_bytes, rw_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::repair_batch(plan, s1, jobs, statuses);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::repair_flat(plan, s1, ro_bytes, pieces, rw_bytes, pieces, ws.borrow());
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::recipe_size(s1, written);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::recipe_export(s1, rw_bytes, written);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::recipe_import_bound(plan, ro_bytes, st_b, sc_b);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::recipe_import_measure(plan, ro_bytes, scratch, st_b);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::recipe_import(s6, plan, ro_bytes, s6_arena, scratch);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::graph(s6, gview);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::helper_plan_bound(plan, s6, 0u, limits, st_b, sc_b);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::helper_plan_measure(plan, s6, 0u, limits, scratch, st_b);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::helper_plan(s7, plan, s6, 0u, limits, s7_arena, scratch);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::run<lynx_helper_project>(plan, s7, in_bound, out_view, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::rack_aggregate(plan, s6, pkt_id, parent_pkts, in_exact, out_view, x);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::begin_repair(accum, plan, s6, epoch, acc_arena);
    if (rc != LYNX_SUCCESS) return rc;
    rc = lynx::accumulate(accum, pkt_id, in_exact, x);
    if (rc != LYNX_SUCCESS) return rc;
    return lynx::finalize(accum, out_view, x);
}
#endif

} // namespace

#if defined(LYNX_ABI_BUILD_MAIN)
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <malloc.h>
#endif
#include <new>

struct LynxPlan     { uint32_t magic; };
struct lynx_io_plan { uint32_t magic; };
struct lynx_accum   { uint32_t magic; };

namespace {

int g_plan_destroyed  = 0;
int g_sched_destroyed = 0;
int g_accum_destroyed = 0;
int g_alloc_live      = 0;
int g_force_fail      = 0;
int g_destroy_order[4] = {0, 0, 0, 0};
int g_destroy_seq      = 0;

bool ranges_overlap(const void* a, std::size_t na, const void* b, std::size_t nb) noexcept {
    if (na == 0u || nb == 0u || a == nullptr || b == nullptr) {
        return false;
    }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto a1 = a0 + na;
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    const auto b1 = b0 + nb;
    return (a0 < b1) && (b0 < a1);
}

bool report_overlaps_out(const void* rep, std::size_t rep_sz, const lynx_out_t* out) noexcept {
    if (out == nullptr || out->buffers == nullptr) {
        return false;
    }
    for (std::size_t i = 0u; i < out->count; ++i) {
        if (ranges_overlap(rep, rep_sz, out->buffers[i].data, out->buffers[i].bytes)) {
            return true;
        }
    }
    return false;
}

bool report_overlaps_in(const void* rep, std::size_t rep_sz, const lynx_in_t* in) noexcept {
    if (in == nullptr || in->buffers == nullptr) {
        return false;
    }
    for (std::size_t i = 0u; i < in->count; ++i) {
        if (ranges_overlap(rep, rep_sz, in->buffers[i].data, in->buffers[i].bytes)) {
            return true;
        }
    }
    return false;
}

} // namespace

extern "C" {

void* lynx_alloc_aligned(size_t bytes) {
    if (bytes == 0u || bytes > std::numeric_limits<std::size_t>::max() - (LYNX_ALIGNMENT - 1u)) {
        return nullptr;
    }
    const std::size_t rounded = ((bytes + (LYNX_ALIGNMENT - 1u)) / LYNX_ALIGNMENT) * LYNX_ALIGNMENT;
#if defined(_WIN32)
    void* p = _aligned_malloc(rounded, LYNX_ALIGNMENT);
#else
    void* p = std::aligned_alloc(LYNX_ALIGNMENT, rounded);
#endif
    if (p != nullptr) ++g_alloc_live;
    return p;
}

void lynx_free_aligned(void* ptr) {
    if (ptr != nullptr) {
        --g_alloc_live;
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }
}

LynxResult lynx_plan_create(
    const lynx_config_t* cfg, const lynx_wire_descriptor_t* wire,
    LynxCpuIsa, void* storage, size_t storage_bytes, LynxPlan** out_plan) {
    if (((cfg == nullptr) == (wire == nullptr)) || out_plan == nullptr ||
        storage == nullptr || storage_bytes < sizeof(LynxPlan)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (g_force_fail != 0) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    LynxPlan* p = ::new (storage) LynxPlan{0x504C4E31u};
    *out_plan = p;
    return LYNX_SUCCESS;
}

void lynx_plan_destroy(LynxPlan* p) {
    if (p != nullptr) {
        p->magic = 0u;
        p->~LynxPlan();
        ++g_plan_destroyed;
        if (g_destroy_seq < 4) g_destroy_order[g_destroy_seq++] = 3;
    }
}

LynxResult lynx_plan_repair(
    const LynxPlan* p, const lynx_repair_request_t* req,
    const lynx_io_limits_t*, lynx_build_t* b) {
    if (p == nullptr || req == nullptr || b == nullptr ||
        b->struct_size != sizeof(lynx_build_t)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (b->mode == LYNX_BOUND || b->mode == LYNX_MEASURE) {
        b->storage_bytes = sizeof(lynx_io_plan_t);
        b->scratch_bytes = 64u;
        return LYNX_SUCCESS;
    }
    if (g_force_fail != 0) {
        return LYNX_IO_BUDGET_EXCEEDED;
    }
    if (b->storage.data == nullptr || b->storage.bytes < sizeof(lynx_io_plan_t)) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    lynx_io_plan_t* q = ::new (b->storage.data) lynx_io_plan{0x53434831u};
    b->plan = q;
    return LYNX_SUCCESS;
}

void lynx_io_plan_destroy(lynx_io_plan_t* q) {
    if (q != nullptr) {
        q->magic = 0u;
        q->~lynx_io_plan();
        ++g_sched_destroyed;
        if (g_destroy_seq < 4) g_destroy_order[g_destroy_seq++] = 2;
    }
}

LynxResult lynx_repair_begin(
    const LynxPlan* p, const lynx_io_plan_t* q, const lynx_epoch_t* e,
    void* state, size_t bytes, lynx_accum_t** out) {
    if (p == nullptr || q == nullptr || e == nullptr || out == nullptr ||
        state == nullptr || bytes < sizeof(lynx_accum_t)) {
        return LYNX_INVALID_ARGUMENT;
    }
    lynx_accum_t* a = ::new (state) lynx_accum{0x41434331u};
    *out = a;
    return LYNX_SUCCESS;
}

void lynx_repair_destroy(lynx_accum_t* a) {
    if (a != nullptr) {
        a->magic = 0u;
        a->~lynx_accum();
        ++g_accum_destroyed;
        if (g_destroy_seq < 4) g_destroy_order[g_destroy_seq++] = 1;
    }
}

LynxResult lynx_plane_slot(const LynxPlan* p, uint32_t, uint32_t lp, uint32_t* out) {
    if (p == nullptr || out == nullptr) return LYNX_INVALID_ARGUMENT;
    if (g_force_fail != 0) {
        *out = 0xDEADu; /* Deliberate dirty write on fail to verify stack-tmp rollback! */
        return LYNX_INVALID_ARGUMENT;
    }
    *out = lp ^ 1u;
    return LYNX_SUCCESS;
}

LynxResult lynx_correct(
    const LynxPlan* p, const lynx_ec_t* ec, const lynx_out_t* nodes,
    lynx_error_report_t* rep, const lynx_exec_t* x) {
    if (p == nullptr || ec == nullptr || nodes == nullptr || rep == nullptr ||
        x == nullptr || rep->struct_size != sizeof(lynx_error_report_t)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (report_overlaps_out(rep, sizeof(*rep), nodes) ||
        ranges_overlap(rep, sizeof(*rep), x->workspace.data, x->workspace.bytes)) {
        return LYNX_OVERLAP;
    }
    if (nodes->buffers != nullptr && nodes->count > 0u &&
        nodes->buffers[0].data != nullptr && nodes->buffers[0].bytes > 0u) {
        std::memset(nodes->buffers[0].data, 0x5Au, nodes->buffers[0].bytes);
    }
    rep->errors = 1u;
    rep->authenticated = 1u;
    return LYNX_SUCCESS;
}

LynxResult lynx_scrub(
    const LynxPlan* p, const lynx_io_plan_t* q, const lynx_in_t* in,
    lynx_scrub_result_t* res, const lynx_exec_t* x) {
    if (p == nullptr || q == nullptr || in == nullptr || res == nullptr ||
        x == nullptr || res->struct_size != sizeof(lynx_scrub_result_t)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (report_overlaps_in(res, sizeof(*res), in) ||
        ranges_overlap(res, sizeof(*res), x->workspace.data, x->workspace.bytes)) {
        return LYNX_OVERLAP;
    }
    res->coverage_model = LYNX_FULL_STRIPE;
    res->verdict = LYNX_PASS;
    return LYNX_SUCCESS;
}

LynxResult lynx_locate(
    const LynxPlan* p, const lynx_ec_t* ec, const lynx_in_t* in,
    lynx_error_report_t* rep, const lynx_exec_t* x) {
    if (p == nullptr || ec == nullptr || in == nullptr || rep == nullptr ||
        x == nullptr || rep->struct_size != sizeof(lynx_error_report_t)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (report_overlaps_in(rep, sizeof(*rep), in) ||
        ranges_overlap(rep, sizeof(*rep), x->workspace.data, x->workspace.bytes)) {
        return LYNX_OVERLAP;
    }
    rep->errors = 0u;
    return LYNX_SUCCESS;
}

LynxResult lynx_digest(
    const LynxPlan* p, const lynx_in_t* in, uint64_t, uint64_t,
    const lynx_range_t*, lynx_hash_t* out_hash, const lynx_exec_t* x) {
    if (p == nullptr || in == nullptr || out_hash == nullptr || x == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (report_overlaps_in(out_hash, sizeof(*out_hash), in) ||
        ranges_overlap(out_hash, sizeof(*out_hash), x->workspace.data, x->workspace.bytes)) {
        return LYNX_OVERLAP;
    }
    std::memset(out_hash->bytes, 0xA5, sizeof(out_hash->bytes));
    return LYNX_SUCCESS;
}

LynxResult lynx_repair_flat(
    const LynxPlan* p, const lynx_io_plan_t* q, LynxSlotSpace, const lynx_hash_t*,
    const void* src, size_t ns, const lynx_piece_t* ip, size_t ni,
    void* dst, size_t nd, const lynx_piece_t* op, size_t no,
    void*, size_t, uint64_t, uint64_t,
    const lynx_leaf_t* leaves, size_t leaf_count, lynx_diag_t*) {
    if (p == nullptr || q == nullptr) return LYNX_INVALID_ARGUMENT;
    if ((ns > 0u && src == nullptr) || (nd > 0u && dst == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    /* Strict pointer/count pairing rule for optional/mode-selecting tables. */
    if (((ip == nullptr) != (ni == 0u)) ||
        ((op == nullptr) != (no == 0u)) ||
        ((leaves == nullptr) != (leaf_count == 0u))) {
        return LYNX_INVALID_ARGUMENT;
    }
    return LYNX_SUCCESS;
}

LynxResult lynx_xor_diff(const void* a, const void* b, void* d, size_t n) {
    if (n == 0u) return LYNX_SUCCESS;
    if (a == nullptr || b == nullptr || d == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (d != a && ranges_overlap(d, n, a, n)) {
        return LYNX_OVERLAP;
    }
    if (ranges_overlap(d, n, b, n)) {
        return LYNX_OVERLAP;
    }
    return LYNX_SUCCESS;
}

LynxResult lynx_repair_batch(
    const LynxPlan* p, const lynx_io_plan_t* q,
    const lynx_job_t* const* jobs, size_t n, LynxResult* out) {
    if (p == nullptr || q == nullptr) return LYNX_INVALID_ARGUMENT;
    if (((jobs == nullptr) != (n == 0u)) || ((out == nullptr) != (n == 0u))) {
        return LYNX_INVALID_ARGUMENT;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (jobs[i] == nullptr) return LYNX_INVALID_ARGUMENT;
        if (jobs[i]->struct_size != sizeof(lynx_job_t)) return LYNX_ABI_MISMATCH;
        if (jobs[i]->in == nullptr || jobs[i]->out == nullptr || jobs[i]->exec == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (jobs[i]->in->struct_size != sizeof(lynx_in_t) ||
            jobs[i]->out->struct_size != sizeof(lynx_out_t) ||
            jobs[i]->exec->struct_size != sizeof(lynx_exec_t)) {
            return LYNX_ABI_MISMATCH;
        }
        if ((jobs[i]->in->count > 0u && jobs[i]->in->buffers == nullptr) ||
            ((jobs[i]->in->pieces == nullptr) != (jobs[i]->in->piece_count == 0u)) ||
            (jobs[i]->out->count > 0u && jobs[i]->out->buffers == nullptr) ||
            ((jobs[i]->out->pieces == nullptr) != (jobs[i]->out->piece_count == 0u)) ||
            jobs[i]->exec->workers == 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        out[i] = LYNX_SUCCESS;
    }
    return LYNX_SUCCESS;
}

LynxResult lynx_recipe_export(
    const lynx_io_plan_t* q, void* buf, size_t cap, size_t* out_written) {
    if (q == nullptr || out_written == nullptr) return LYNX_INVALID_ARGUMENT;
    if (buf == nullptr && cap > 0u) return LYNX_INVALID_ARGUMENT;
    *out_written = 128u;
    if (buf == nullptr && cap == 0u) return LYNX_SUCCESS;
    if (cap < 128u) return LYNX_STORAGE_TOO_SMALL;
    return LYNX_SUCCESS;
}

} // extern "C"

int main() {
    /* 1. Builders + empty-span non-null normalization. */
    const lynx_config_t cfg = lynx::make_config(
        LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR,
        64u, 16u, 0u, 65536u);
    if (cfg.struct_size != sizeof(lynx_config_t) || cfg.profile != 230u) return 1;

    lynx_piece_t dummy_piece{};
    const std::span<const lynx_piece_t> empty_nonnull_pieces(&dummy_piece, 0u);
    if (empty_nonnull_pieces.data() == nullptr || lynx::span_ptr(empty_nonnull_pieces) != nullptr) {
        return 2;
    }
    std::array<lynx_ro_t, 1> ro_arr{{{nullptr, 0u}}};
    std::array<lynx_rw_t, 1> rw_arr{{{nullptr, 0u}}};
    lynx_hash_t bind{};
    const lynx_in_t  in0  = lynx::inputs(ro_arr, empty_nonnull_pieces);
    const lynx_in_t  in1  = lynx::inputs(ro_arr, empty_nonnull_pieces, &bind);
    const lynx_out_t out0 = lynx::outputs(rw_arr, empty_nonnull_pieces);
    if (in0.pieces != nullptr || in0.piece_count != 0u ||
        in0.space != LYNX_EXACT_SLOTS || in1.space != LYNX_SOURCE_SLOTS ||
        out0.pieces != nullptr || out0.piece_count != 0u) {
        return 3;
    }

    /* 2. Ownership, occupied-handle rejection, transactional failure & destruction. */
    alignas(64) std::byte plan_mem[64]{};
    alignas(64) std::byte sched_mem[64]{};
    alignas(64) std::byte scratch_mem[64]{};
    alignas(64) std::byte accum_mem[64]{};

    {
        lynx::Workspace ws;
        if (ws.allocate(200u) != LYNX_SUCCESS || g_alloc_live != 1) return 4;
        if (ws.allocate(64u) != LYNX_BAD_STATE) return 5;
        lynx::Workspace ws2 = std::move(ws);
        if (ws || !ws2 || ws2.size() != 200u ||
            (reinterpret_cast<std::uintptr_t>(ws2.data()) % LYNX_ALIGNMENT) != 0u) return 6;

        lynx::Plan plan;
        g_force_fail = 1;
        if (lynx::create(plan, plan_mem, &cfg) != LYNX_STORAGE_TOO_SMALL || plan) return 7;
        g_force_fail = 0;
        if (lynx::create(plan, plan_mem, &cfg) != LYNX_SUCCESS || !plan) return 8;
        if (lynx::create(plan, plan_mem, &cfg) != LYNX_BAD_STATE) return 9;

        /* Pure metadata stack-tmp rollback on failure. */
        uint32_t slot = 42u;
        g_force_fail = 1;
        if (lynx::plane_slot(plan, 0u, 3u, slot) != LYNX_INVALID_ARGUMENT || slot != 42u) return 10;
        g_force_fail = 0;
        if (lynx::plane_slot(plan, 0u, 3u, slot) != LYNX_SUCCESS || slot != 2u) return 11;

        lynx::Schedule sched;
        lynx_repair_request_t req = lynx::zero_init<lynx_repair_request_t>();
        req.objective            = LYNX_MIN_BYTES;
        req.trust                = LYNX_TRUST_INPUTS;
        req.unavailable.words[0] = 1u;
        req.wanted.words[0]      = 1u;
        std::size_t st_b = 0u, sc_b = 0u;
        if (lynx::bound<lynx_plan_repair>(plan, req, nullptr, st_b, sc_b) != LYNX_SUCCESS ||
            st_b == 0u || sc_b == 0u) return 12;
        if (lynx::prepare<lynx_plan_repair>(sched, plan, req, nullptr, sched_mem, scratch_mem) != LYNX_SUCCESS ||
            !sched) return 13;
        if (lynx::prepare<lynx_plan_repair>(sched, plan, req, nullptr, sched_mem, scratch_mem) != LYNX_BAD_STATE) {
            return 14;
        }

        /* 3. Report object overlap -> LYNX_OVERLAP + full byte snapshot untouched. */
        const lynx_ec_t ec = lynx::zero_init<lynx_ec_t>();
        const lynx_exec_t x = lynx::exec(ws2.borrow());

        lynx_error_report_t aliased_rep = lynx::zero_init<lynx_error_report_t>();
        aliased_rep.errors = 0x7777u;
        aliased_rep.erased_nodes.words[3] = UINT64_C(0xCAFEBABE12345678);
        lynx_error_report_t aliased_snap = aliased_rep;
        std::array<lynx_rw_t, 1> aliased_nodes{{{&aliased_rep, sizeof(aliased_rep)}}};
        if (lynx::correct(plan, ec, lynx::outputs(aliased_nodes), aliased_rep, x) != LYNX_OVERLAP) {
            return 15;
        }
        if (std::memcmp(&aliased_rep, &aliased_snap, sizeof(aliased_rep)) != 0) return 16;

        /* Disjoint correct() MUST succeed and update both payload and report. */
        std::byte good_node[64]{};
        std::array<lynx_rw_t, 1> good_nodes{{{good_node, sizeof(good_node)}}};
        lynx_error_report_t good_rep = lynx::zero_init<lynx_error_report_t>();
        if (lynx::correct(plan, ec, lynx::outputs(good_nodes), good_rep, x) != LYNX_SUCCESS ||
            good_rep.errors != 1u || good_node[0] != std::byte{0x5A}) {
            return 17;
        }

        /* Overlap checks with full byte snapshots on scrub, locate, and digest + successful digest. */
        lynx_scrub_result_t sres = lynx::zero_init<lynx_scrub_result_t>();
        sres.tested_bytes = 999u;
        const lynx_scrub_result_t sres_snap = sres;
        std::array<lynx_ro_t, 1> aliased_in_scrub{{{&sres, sizeof(sres)}}};
        if (lynx::scrub(plan, sched, lynx::inputs(aliased_in_scrub), sres, x) != LYNX_OVERLAP ||
            std::memcmp(&sres, &sres_snap, sizeof(sres)) != 0) {
            return 18;
        }
        lynx_error_report_t lrep = lynx::zero_init<lynx_error_report_t>();
        lrep.rank = 3u;
        const lynx_error_report_t lrep_snap = lrep;
        std::array<lynx_ro_t, 1> aliased_in_loc{{{&lrep, sizeof(lrep)}}};
        if (lynx::locate(plan, ec, lynx::inputs(aliased_in_loc), lrep, x) != LYNX_OVERLAP ||
            std::memcmp(&lrep, &lrep_snap, sizeof(lrep)) != 0) {
            return 19;
        }
        lynx_hash_t h_out{};
        std::memset(h_out.bytes, 0x3C, sizeof(h_out.bytes));
        const lynx_hash_t h_snap = h_out;
        std::array<lynx_ro_t, 1> aliased_in_dig{{{&h_out, sizeof(h_out)}}};
        if (lynx::digest(plan, lynx::inputs(aliased_in_dig), 1u, 2u, nullptr, h_out, x) != LYNX_OVERLAP ||
            std::memcmp(&h_out, &h_snap, sizeof(h_out)) != 0) {
            return 20;
        }
        std::byte dig_src[32]{};
        std::array<lynx_ro_t, 1> good_in_dig{{{dig_src, sizeof(dig_src)}}};
        if (lynx::digest(plan, lynx::inputs(good_in_dig), 1u, 2u, nullptr, h_out, x) != LYNX_SUCCESS ||
            h_out.bytes[0] != 0xA5u || h_out.bytes[31] != 0xA5u) {
            return 29;
        }

        /* 4. Empty-span non-null leaves passed to lynx::repair_flat() MUST normalize & pass! */
        lynx_leaf_t dummy_leaf{};
        const std::span<const lynx_leaf_t> empty_nonnull_leaves(&dummy_leaf, 0u);
        std::byte src_b[16]{}, dst_b[16]{};
        if (lynx::repair_flat(plan, sched, src_b, empty_nonnull_pieces,
                              dst_b, empty_nonnull_pieces, ws2.borrow(),
                              nullptr, 1u, 2u, empty_nonnull_leaves) != LYNX_SUCCESS) {
            return 21;
        }

        /* 5. Exact length & overlap guards on xor_diff / repair_batch & recipe_size query. */
        std::byte b8_old[8]{}, b8_new[8]{}, b8_out[8]{}, b16[16]{};
        if (lynx::xor_diff(b8_old, b8_new, b16) != LYNX_INVALID_SIZE) return 22;
        if (lynx::xor_diff(b8_old, b8_new, b8_out) != LYNX_SUCCESS) return 23;
        if (lynx::xor_diff(b8_old, b8_new, b8_old) != LYNX_SUCCESS) return 30;
        if (lynx::xor_diff(b8_old, b8_old, b8_old) != LYNX_OVERLAP) return 31;
        if (lynx::xor_diff(b8_old, b8_new, b8_new) != LYNX_OVERLAP) return 32;
        lynx_job_t j = lynx::zero_init<lynx_job_t>();
        j.in   = &in0;
        j.out  = &out0;
        j.exec = &x;
        const lynx_job_t* jptrs[1] = {&j};
        LynxResult st2[2] = {LYNX_INTERNAL_ERROR, LYNX_INTERNAL_ERROR};
        if (lynx::repair_batch(plan, sched, jptrs, st2) != LYNX_INVALID_SIZE) return 24;
        LynxResult st1[1] = {LYNX_INTERNAL_ERROR};
        if (lynx::repair_batch(plan, sched, jptrs, st1) != LYNX_SUCCESS ||
            st1[0] != LYNX_SUCCESS) return 25;
        lynx_job_t bad_j{};
        const lynx_job_t* bad_jptrs[1] = {&bad_j};
        if (lynx::repair_batch(plan, sched, bad_jptrs, st1) != LYNX_ABI_MISMATCH) return 33;
        lynx_job_t bad_j_null = lynx::zero_init<lynx_job_t>();
        const lynx_job_t* bad_jnull_ptrs[1] = {&bad_j_null};
        if (lynx::repair_batch(plan, sched, bad_jnull_ptrs, st1) != LYNX_INVALID_ARGUMENT) return 34;
        lynx_in_t bad_batch_in = lynx::zero_init<lynx_in_t>();
        bad_batch_in.count = 1u; /* buffers == nullptr */
        lynx_job_t bad_j_in = lynx::zero_init<lynx_job_t>();
        bad_j_in.in = &bad_batch_in; bad_j_in.out = &out0; bad_j_in.exec = &x;
        const lynx_job_t* bad_jin_ptrs[1] = {&bad_j_in};
        if (lynx::repair_batch(plan, sched, bad_jin_ptrs, st1) != LYNX_INVALID_ARGUMENT) return 35;
        lynx_out_t bad_batch_out = lynx::zero_init<lynx_out_t>();
        bad_batch_out.count = 1u; /* buffers == nullptr */
        lynx_job_t bad_j_out = lynx::zero_init<lynx_job_t>();
        bad_j_out.in = &in0; bad_j_out.out = &bad_batch_out; bad_j_out.exec = &x;
        const lynx_job_t* bad_jout_ptrs[1] = {&bad_j_out};
        if (lynx::repair_batch(plan, sched, bad_jout_ptrs, st1) != LYNX_INVALID_ARGUMENT) return 36;

        std::size_t rsz = 0u;
        if (lynx::recipe_size(sched, rsz) != LYNX_SUCCESS || rsz != 128u) return 26;

        lynx::Accumulator acc;
        lynx_epoch_t ep{};
        if (lynx::begin_repair(acc, plan, sched, ep, accum_mem) != LYNX_SUCCESS || !acc) {
            return 27;
        }
    }

    if (g_plan_destroyed != 1 || g_sched_destroyed != 1 ||
        g_accum_destroyed != 1 || g_alloc_live != 0 ||
        g_destroy_seq != 3 ||
        g_destroy_order[0] != 1 || g_destroy_order[1] != 2 || g_destroy_order[2] != 3) {
        std::fprintf(stderr, "FAIL: RAII destruction counts/order (%d,%d,%d,%d; seq=%d:%d,%d,%d)\n",
                     g_plan_destroyed, g_sched_destroyed, g_accum_destroyed, g_alloc_live,
                     g_destroy_seq, g_destroy_order[0], g_destroy_order[1], g_destroy_order[2]);
        return 28;
    }

    std::printf("test_abi_cpp (C++20): PASS (ptr=%zuB, 38 POD, RAII/overlap/span/noexcept/rvalue-guards verified)\n",
                kPtrBytes);
    return 0;
}
#endif
