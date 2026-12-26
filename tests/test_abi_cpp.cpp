#include "lynx/lynx.hpp"

#include <array>
#include <type_traits>
#include <utility>
#include <vector>

template<class... Ts>
constexpr bool public_pods = ((std::is_standard_layout_v<Ts> && std::is_trivially_copyable_v<Ts>) && ...);

static_assert(public_pods<
    lynx_wire_t,
    lynx_wire_header_t,
    lynx_hash_t,
    lynx_mask_t,
    lynx_ro_t,
    lynx_rw_t,
    lynx_range_t,
    lynx_piece_t,
    lynx_in_t,
    lynx_out_t,
    lynx_config_t,
    lynx_workload_t,
    lynx_info_t,
    lynx_node_info_t,
    lynx_region_t,
    lynx_cost_t,
    lynx_plane_extent_t,
    lynx_io_policy_t,
    lynx_repair_request_t,
    lynx_repair_sizes_t,
    lynx_source_t,
    lynx_schedule_info_t,
    lynx_flat_io_t,
    lynx_leaf_t,
    lynx_integrity_t,
    lynx_ec_request_t,
    lynx_ec_result_t,
    lynx_diag_t,
    lynx_exec_t,
    lynx_need_t,
    lynx_job_t>);

template<class T>
constexpr bool owner = !std::is_copy_constructible_v<T> && !std::is_copy_assignable_v<T>
    && std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>
    && std::is_nothrow_destructible_v<T>;
static_assert(owner<lynx::Plan> && owner<lynx::Schedule> && owner<lynx::Workspace>);
static_assert(sizeof(lynx::Plan) == sizeof(void*) && sizeof(lynx::Schedule) == sizeof(void*));
static_assert(!std::is_copy_constructible_v<lynx::ParallelExecutor>);
static_assert(std::is_nothrow_default_constructible_v<lynx::ParallelExecutor>);
static_assert(std::is_nothrow_destructible_v<lynx::ParallelExecutor>);
static_assert(noexcept(lynx::ParallelExecutor::create(2u, std::declval<lynx::ParallelExecutor&>())));
static_assert(!std::is_constructible_v<lynx::Plan, lynx_plan_t*>);
static_assert(!std::is_constructible_v<lynx::Schedule, lynx_schedule_t*>);

template<class R>
concept Input = requires(R&& r) { lynx::inputs(std::forward<R>(r)); };
template<class R>
concept Output = requires(R&& r) { lynx::outputs(std::forward<R>(r)); };
static_assert(Input<std::vector<lynx_ro_t>&> && !Input<std::vector<lynx_ro_t>>);
static_assert(Output<std::vector<lynx_rw_t>&> && !Output<std::vector<lynx_rw_t>>);
template<class T>
concept BorrowInfo = requires(T&& s, lynx_schedule_info_t& info) { std::forward<T>(s).info(info); };
static_assert(BorrowInfo<lynx::Schedule&> && !BorrowInfo<lynx::Schedule>);
static_assert(noexcept(lynx::round_shard_bytes(
    std::declval<const lynx_config_t&>(), uint64_t{0}, std::declval<uint64_t&>())));
static_assert(noexcept(lynx::plane_info(
    std::declval<const lynx::Plan&>(), 0u, 0u, std::declval<lynx_plane_extent_t&>())));
static_assert(noexcept(lynx::rebind_sizes(
    std::declval<const lynx::Plan&>(), std::declval<const lynx::Schedule&>(),
    nullptr, std::declval<lynx_repair_sizes_t&>())));
static_assert(noexcept(lynx::encode_shards(
    std::declval<const lynx::Plan&>(), std::span<const void* const>{},
    std::span<void* const>{}, std::declval<const lynx_exec_t&>())));

#ifdef LYNX_ABI_BUILD_MAIN
int main() {
    std::array<lynx_ro_t, 1> buffers{};
    const auto empty = lynx::inputs(std::span<const lynx_ro_t>(buffers).first(0));
    if (empty.buffers || empty.count) return 1;
    const auto cfg = lynx::lrc(LYNX_PROFILE_LRC_MR_SUMRANK, 12, 2, 4, 4096);
    return !(cfg.k == 12 && cfg.l == 2 && cfg.r == 4 && cfg.shard_bytes == 4096);
}
#endif
