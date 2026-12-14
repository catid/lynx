#ifndef LYNX_BENCH_SCHEMA_HPP
#define LYNX_BENCH_SCHEMA_HPP

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

namespace lynx_bench {

constexpr const char* kSchemaVersion = "1.0.0";

// Exact 41-column COMMON_KEY prefix (BENCHMARK_SPEC.md section 6).
struct CommonKey {
    std::string schema_version = kSchemaVersion;
    std::string run_id = "smoke";
    std::string cell_id;
    std::string workload_block_id = "blk_0";
    std::string observation_id;
    uint32_t axis = 1U;
    std::string geometry;
    uint32_t k = 0U;
    uint32_t n = 0U;
    uint32_t r_total = 0U;
    uint32_t r_global = 0U;
    int32_t l_local = -1; // < 0 emits empty string "" for non-LRC codes
    uint64_t s_requested_bytes = 0ULL;
    uint64_t s_effective_bytes = 0ULL;
    uint64_t s_allocated_bytes = 0ULL;
    std::string codec_id;
    std::string adapter_variant;
    std::string profile_id;
    std::string layout_id;
    std::string wire_hash;
    std::string field_id = "GF256_0x11B";
    uint32_t field_bits = 8U;
    uint32_t alpha = 1U;
    std::string isa_requested = "AUTO";
    std::string isa_actual = "SCALAR";
    uint32_t threads = 1U;
    std::string cache_regime = "io_geometry";
    uint64_t seed = 987ULL;
    uint64_t stream_id = 1ULL;
    uint32_t repeat_run = 0U;
    uint32_t rep_id = 0U;
    std::string failure_mask;
    std::string failure_class = "single";
    int32_t target_node = -1;  // < 0 emits ""
    int32_t target_group = -1; // < 0 emits ""
    std::string evidence_kind = "MEASURED";
    std::string cpu_obs_table;
    std::string cpu_obs_id;
    std::string model_id;
    std::string status = "OK";
    std::string unsupported_reason;
};

inline std::string csv_escape(const std::string& s) {
    bool need_quotes = false;
    for (char c : s) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            need_quotes = true;
            break;
        }
    }
    if (!need_quotes) {
        return s;
    }
    std::string out;
    out.reserve(s.size() + 2U);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') {
            out.push_back('"');
        }
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

inline const char* common_key_header() noexcept {
    return "schema_version,run_id,cell_id,workload_block_id,observation_id,axis,"
           "geometry,k,n,r_total,r_global,l_local,"
           "s_requested_bytes,s_effective_bytes,s_allocated_bytes,"
           "codec_id,adapter_variant,profile_id,layout_id,wire_hash,"
           "field_id,field_bits,alpha,isa_requested,isa_actual,"
           "threads,cache_regime,seed,stream_id,repeat_run,rep_id,"
           "failure_mask,failure_class,target_node,target_group,"
           "evidence_kind,cpu_obs_table,cpu_obs_id,model_id,status,unsupported_reason";
}

inline std::string format_common_key(const CommonKey& ck) {
    char buf[512];
    std::string out;
    out.reserve(512U);
    out += csv_escape(ck.schema_version) + "," + csv_escape(ck.run_id) + "," + csv_escape(ck.cell_id) + "," +
           csv_escape(ck.workload_block_id) + "," + csv_escape(ck.observation_id) + ",";
    std::snprintf(buf, sizeof(buf), "%u,", ck.axis);
    out += buf;
    out += csv_escape(ck.geometry) + ",";
    if (ck.l_local >= 0) {
        std::snprintf(buf, sizeof(buf), "%u,%u,%u,%u,%d,", ck.k, ck.n, ck.r_total, ck.r_global, ck.l_local);
    } else {
        std::snprintf(buf, sizeof(buf), "%u,%u,%u,%u,,", ck.k, ck.n, ck.r_total, ck.r_global);
    }
    out += buf;
    std::snprintf(
        buf,
        sizeof(buf),
        "%llu,%llu,%llu,",
        static_cast<unsigned long long>(ck.s_requested_bytes),
        static_cast<unsigned long long>(ck.s_effective_bytes),
        static_cast<unsigned long long>(ck.s_allocated_bytes));
    out += buf;
    out += csv_escape(ck.codec_id) + "," + csv_escape(ck.adapter_variant) + "," + csv_escape(ck.profile_id) + "," +
           csv_escape(ck.layout_id) + "," + csv_escape(ck.wire_hash) + "," + csv_escape(ck.field_id) + ",";
    std::snprintf(buf, sizeof(buf), "%u,%u,", ck.field_bits, ck.alpha);
    out += buf;
    out += csv_escape(ck.isa_requested) + "," + csv_escape(ck.isa_actual) + ",";
    std::snprintf(
        buf,
        sizeof(buf),
        "%u,",
        ck.threads);
    out += buf;
    out += csv_escape(ck.cache_regime) + ",";
    std::snprintf(
        buf,
        sizeof(buf),
        "%llu,%llu,%u,%u,",
        static_cast<unsigned long long>(ck.seed),
        static_cast<unsigned long long>(ck.stream_id),
        ck.repeat_run,
        ck.rep_id);
    out += buf;
    out += csv_escape(ck.failure_mask) + "," + csv_escape(ck.failure_class) + ",";
    if (ck.target_node >= 0) {
        std::snprintf(buf, sizeof(buf), "%d,", ck.target_node);
        out += buf;
    } else {
        out += ",";
    }
    if (ck.target_group >= 0) {
        std::snprintf(buf, sizeof(buf), "%d,", ck.target_group);
        out += buf;
    } else {
        out += ",";
    }
    out += csv_escape(ck.evidence_kind) + "," + csv_escape(ck.cpu_obs_table) + "," + csv_escape(ck.cpu_obs_id) + "," +
           csv_escape(ck.model_id) + "," + csv_escape(ck.status) + "," + csv_escape(ck.unsupported_reason);
    return out;
}

inline std::string axis1_header() {
    return std::string(common_key_header()) +
           ",helper_node,sector_bytes,base_offset_bytes,max_gap_bytes,max_transfer_bytes,"
           "logical_bytes,sector_4k_bytes,coalesced_bytes,overread_bytes,net_trimmed_bytes,net_raw_bytes,"
           "logical_runs,extents_exact,extents_coalesced,nvme_split_cmds";
}

inline std::string axis2_header() {
    return std::string(common_key_header()) +
           ",operation,plan_mode,pool_stripes,distinct_accessed_bytes,"
           "plan_create_ns,sched_create_ns,gather_ns,exec_ns,commit_ns,total_cpu_ns,"
           "output_bytes,verify_kat_passed,sector_bytes,queue_depth,transfer_cap_bytes,"
           "model_disk_us,model_net_star_us,model_wall_serial_us,model_wall_pipe_us,"
           "model_ppr_state_bytes,model_wall_ppr_us,direct_io_measured_us";
}

inline std::string axis5_header() {
    return std::string(common_key_header()) +
           ",operation,plan_mode,pool_stripes,distinct_accessed_bytes,"
           "plan_create_ns,encode_ns,verify_witness_ns,"
           "plan_bytes,concurrent_sched_bytes,worker_workspace_bytes,total_live_bytes_all_workers,"
           "alloc_control_count,hot_path_alloc_count,hot_path_mmap_sbrk_count,"
           "hot_path_alloc_peak_bytes,hot_path_retained_bytes,kat_sha256_prefix";
}

class CsvFileWriter {
public:
    CsvFileWriter() noexcept = default;
    ~CsvFileWriter() noexcept { close(); }

    CsvFileWriter(const CsvFileWriter&) = delete;
    CsvFileWriter& operator=(const CsvFileWriter&) = delete;

    bool open(const std::string& path, const std::string& header, bool append = false) noexcept {
        close();
        if (path.empty()) {
            return true;
        }
        bool write_hdr = !append;
        if (append) {
            if (FILE* probe = std::fopen(path.c_str(), "rb")) {
                std::fseek(probe, 0, SEEK_END);
                const long sz = std::ftell(probe);
                std::fclose(probe);
                write_hdr = (sz <= 0L);
            } else {
                write_hdr = true;
            }
        }
        fp_ = std::fopen(path.c_str(), append ? "ab" : "wb");
        if (!fp_) {
            return false;
        }
        if (write_hdr) {
            std::fprintf(fp_, "%s\n", header.c_str());
        }
        return true;
    }

    void write_line(const std::string& line) noexcept {
        if (fp_) {
            std::fprintf(fp_, "%s\n", line.c_str());
        }
    }

    void flush() noexcept {
        if (fp_) {
            std::fflush(fp_);
        }
    }

    void close() noexcept {
        if (fp_) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
    }

    bool is_open() const noexcept { return fp_ != nullptr; }

private:
    FILE* fp_ = nullptr;
};

inline uint64_t steady_now_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

inline std::vector<int> discover_allowed_cpus() {
    std::vector<int> cpus;
#if defined(__linux__)
    cpu_set_t* mask = CPU_ALLOC(1024U);
    if (mask) {
        const size_t sz = CPU_ALLOC_SIZE(1024U);
        CPU_ZERO_S(sz, mask);
        if (sched_getaffinity(0, sz, mask) == 0) {
            for (int c = 0; c < 1024; ++c) {
                if (CPU_ISSET_S(static_cast<size_t>(c), sz, mask)) {
                    cpus.push_back(c);
                }
            }
        }
        CPU_FREE(mask);
    }
#endif
    if (cpus.empty()) {
        cpus.push_back(0);
    }
    return cpus;
}

inline std::string canonical_cell_id(const std::string& geometry, uint64_t s_requested_bytes) {
    return geometry + "_s" + std::to_string(s_requested_bytes);
}

inline std::string single_node_failure_mask(uint32_t target_node) {
    char buf[48];
    if (target_node < 64U) {
        std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(1ULL << target_node));
    } else {
        const uint32_t hi = target_node - 64U;
        std::snprintf(buf, sizeof(buf), "0x%llx%016llx",
                      static_cast<unsigned long long>(1ULL << (hi & 63U)),
                      0ULL);
    }
    return std::string(buf);
}

inline uint64_t discover_llc_bytes() noexcept {
#if defined(__linux__)
    FILE* f = std::fopen("/sys/devices/system/cpu/cpu0/cache/index3/size", "rb");
    if (f) {
        char buf[64]{};
        if (std::fgets(buf, sizeof(buf), f)) {
            char* endp = nullptr;
            const unsigned long long val = std::strtoull(buf, &endp, 10);
            std::fclose(f);
            if (val > 0ULL && endp) {
                if (*endp == 'K' || *endp == 'k') return static_cast<uint64_t>(val) * 1024ULL;
                if (*endp == 'M' || *endp == 'm') return static_cast<uint64_t>(val) * 1024ULL * 1024ULL;
                if (*endp == 'G' || *endp == 'g') return static_cast<uint64_t>(val) * 1024ULL * 1024ULL * 1024ULL;
                return static_cast<uint64_t>(val);
            }
        } else {
            std::fclose(f);
        }
    }
#endif
    return 32ULL * 1024ULL * 1024ULL;
}

inline bool set_thread_cpu_mask(const std::vector<int>& cpus) noexcept {
#if defined(__linux__)
    if (cpus.empty()) {
        return false;
    }
    cpu_set_t* mask = CPU_ALLOC(1024U);
    if (!mask) {
        return false;
    }
    const size_t sz = CPU_ALLOC_SIZE(1024U);
    CPU_ZERO_S(sz, mask);
    for (int c : cpus) {
        if (c >= 0 && c < 1024) {
            CPU_SET_S(static_cast<size_t>(c), sz, mask);
        }
    }
    const int rc = sched_setaffinity(0, sz, mask);
    CPU_FREE(mask);
    return rc == 0;
#else
    (void)cpus;
    return true;
#endif
}

inline bool pin_thread_to_cpu(int cpu_id) noexcept {
#if defined(__linux__)
    if (cpu_id < 0 || cpu_id >= 1024) {
        return false;
    }
    cpu_set_t* mask = CPU_ALLOC(1024U);
    if (!mask) {
        return false;
    }
    const size_t sz = CPU_ALLOC_SIZE(1024U);
    CPU_ZERO_S(sz, mask);
    CPU_SET_S(static_cast<size_t>(cpu_id), sz, mask);
    const int rc = sched_setaffinity(0, sz, mask);
    CPU_FREE(mask);
    return rc == 0;
#else
    (void)cpu_id;
    return true;
#endif
}

} // namespace lynx_bench

#endif // LYNX_BENCH_SCHEMA_HPP
