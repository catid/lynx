#ifndef LYNX_BENCH_SCHEMA_HPP
#define LYNX_BENCH_SCHEMA_HPP

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <type_traits>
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
    std::string field_id = "GF256_0x11D";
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

inline std::string axis4_header() {
    return std::string(common_key_header()) +
           ",window_mode,data_node,write_offset_bytes,write_length_bytes,"
           "r_touched,elementary_packets_touched,parity_sectors_bP,parity_extents_mP,"
           "amp_total_parity,amp_touched_parity,rmw_disk_bytes,"
           "net_compact_delta_bytes,net_expanded_patch_bytes,delta_sched_ns,delta_exec_ns";
}

inline std::string axis5_header() {
    return std::string(common_key_header()) +
           ",operation,plan_mode,pool_stripes,distinct_accessed_bytes,"
           "plan_create_ns,encode_ns,verify_witness_ns,"
           "plan_bytes,concurrent_sched_bytes,worker_workspace_bytes,total_live_bytes_all_workers,"
           "alloc_control_count,hot_path_alloc_count,hot_path_mmap_sbrk_count,"
           "hot_path_alloc_peak_bytes,hot_path_retained_bytes,kat_sha256_prefix";
}

inline std::string axis7_header() {
    return std::string(common_key_header()) +
           ",sub_axis,scrub_mode,scrub_group,scrub_label_or_plane,scrub_target_node,scrub_check_row,"
           "fault_pattern,fault_coords_json,e_injected,s_injected,syndrome_rank,auth_enabled,"
           "expected_status,actual_status,eligible_positions,logical_read_bytes,phys_read_bytes,"
           "phys_overread_unchecked_bytes,detected_count,read_but_invisible_count,unread_count,"
           "witness_extra_phys_bytes,locate_ns,correct_ns,verify_eq_ns,sha256_ns,commit_ns,"
           "changed_payload_bytes,changed_report_bytes,false_accept,false_reject";
}

class CsvFileWriter {
public:
    CsvFileWriter() noexcept = default;
    ~CsvFileWriter() noexcept { close(); }

    CsvFileWriter(const CsvFileWriter&) = delete;
    CsvFileWriter& operator=(const CsvFileWriter&) = delete;

    bool open(const std::string& path, const std::string& header, bool append = false) noexcept {
        close();
        write_ok_ = true;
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
            write_ok_ = false;
            return false;
        }
        if (write_hdr) {
            if (std::fprintf(fp_, "%s\n", header.c_str()) < 0) {
                write_ok_ = false;
                return false;
            }
        }
        return true;
    }

    void write_line(const std::string& line) noexcept {
        if (fp_) {
            if (std::fprintf(fp_, "%s\n", line.c_str()) < 0) {
                write_ok_ = false;
            }
        }
    }

    bool flush() noexcept {
        if (fp_) {
            if (std::fflush(fp_) != 0 || std::ferror(fp_) != 0) {
                write_ok_ = false;
            }
        }
        return write_ok_;
    }

    bool close_checked() noexcept {
        if (fp_) {
            if (std::fflush(fp_) != 0 || std::ferror(fp_) != 0) {
                write_ok_ = false;
            }
            if (std::fclose(fp_) != 0) {
                write_ok_ = false;
            }
            fp_ = nullptr;
        }
        return write_ok_;
    }

    void close() noexcept {
        (void)close_checked();
    }

    bool ok() const noexcept { return write_ok_; }
    bool is_open() const noexcept { return fp_ != nullptr; }

private:
    FILE* fp_ = nullptr;
    bool write_ok_ = true;
};

inline uint64_t steady_now_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

inline std::vector<int> discover_allowed_cpus() {
    std::vector<int> cpus;
#if defined(__linux__) && !defined(__ANDROID__) && defined(CPU_ALLOC)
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
#if defined(__linux__) && !defined(__ANDROID__) && defined(CPU_ALLOC)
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

inline std::string sha256_hex_prefix_16(const uint8_t* data, size_t len) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) noexcept -> uint32_t {
        return (x >> n) | (x << (32U - n));
    };
    auto compress = [&](const uint8_t blk[64]) noexcept {
        uint32_t w[64];
        for (size_t i = 0U; i < 16U; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4U]) << 24U) |
                   (static_cast<uint32_t>(blk[i * 4U + 1U]) << 16U) |
                   (static_cast<uint32_t>(blk[i * 4U + 2U]) << 8U) |
                   static_cast<uint32_t>(blk[i * 4U + 3U]);
        }
        for (size_t i = 16U; i < 64U; ++i) {
            const uint32_t s0 = rotr(w[i - 15U], 7U) ^ rotr(w[i - 15U], 18U) ^ (w[i - 15U] >> 3U);
            const uint32_t s1 = rotr(w[i - 2U], 17U) ^ rotr(w[i - 2U], 19U) ^ (w[i - 2U] >> 10U);
            w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
        }
        uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
        for (size_t i = 0U; i < 64U; ++i) {
            const uint32_t S1 = rotr(e, 6U) ^ rotr(e, 11U) ^ rotr(e, 25U);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2U) ^ rotr(a, 13U) ^ rotr(a, 22U);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    };
    size_t pos = 0U;
    while (data && pos + 64U <= len) {
        compress(data + pos);
        pos += 64U;
    }
    uint8_t tail[128]{};
    const size_t rem = len - pos;
    if (data && rem > 0U) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    const size_t total_blk = (rem < 56U) ? 64U : 128U;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (size_t i = 0U; i < 8U; ++i) {
        tail[total_blk - 1U - i] = static_cast<uint8_t>((bit_len >> (i * 8U)) & 0xFFu);
    }
    compress(tail);
    if (total_blk == 128U) compress(tail + 64U);
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%08x%08x", st[0], st[1]);
    return std::string(hex);
}

template <typename T>
inline bool parse_strict_int(const char* s, T& out) noexcept {
    if (!s || *s == '\0') return false;
    bool neg = false;
    const char* p = s;
    if constexpr (std::is_signed_v<T>) {
        if (*p == '-') {
            neg = true;
            ++p;
            if (*p == '\0') return false;
        }
    }
    uint64_t acc = 0ULL;
    const uint64_t max_u = std::is_signed_v<T>
        ? (neg ? (static_cast<uint64_t>(std::numeric_limits<T>::max()) + 1ULL)
               : static_cast<uint64_t>(std::numeric_limits<T>::max()))
        : static_cast<uint64_t>(std::numeric_limits<T>::max());
    for (; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (acc > (max_u - d) / 10ULL) return false;
        acc = acc * 10ULL + d;
    }
    if constexpr (std::is_signed_v<T>) {
        if (neg) {
            if (acc == static_cast<uint64_t>(std::numeric_limits<T>::max()) + 1ULL) {
                out = std::numeric_limits<T>::min();
            } else {
                out = static_cast<T>(-static_cast<int64_t>(acc));
            }
        } else {
            out = static_cast<T>(acc);
        }
    } else {
        out = static_cast<T>(acc);
    }
    return true;
}

inline std::string detect_l3_domain_key(int cpu_id) {
#if defined(__linux__)
    if (cpu_id >= 0) {
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", cpu_id);
        FILE* f = std::fopen(path, "rb");
        if (f) {
            char buf[128]{};
            const bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr);
            std::fclose(f);
            if (ok) {
                std::string s(buf);
                while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
                    s.pop_back();
                }
                if (!s.empty()) {
                    return s;
                }
            }
        }
    }
#endif
    return "cpu_" + std::to_string(cpu_id);
}

// Compute the minimum number of active worker threads sharing any active L3 cache domain (CCD).
// Ensures multi-CCD systems size per-worker cold rings so EVEN the least-loaded active CCD exceeds 4*LLC!
inline uint32_t min_workers_per_l3_domain(const std::vector<int>& worker_cpus) {
    if (worker_cpus.empty()) {
        return 1U;
    }
    std::map<std::string, uint32_t> counts;
    for (int cpu : worker_cpus) {
        ++counts[detect_l3_domain_key(cpu)];
    }
    uint32_t min_w = std::numeric_limits<uint32_t>::max();
    for (const auto& kv : counts) {
        if (kv.second < min_w) {
            min_w = kv.second;
        }
    }
    return (min_w == 0U || min_w == std::numeric_limits<uint32_t>::max()) ? 1U : min_w;
}

inline bool pin_thread_to_cpu(int cpu_id) noexcept {
#if defined(__linux__) && !defined(__ANDROID__) && defined(CPU_ALLOC)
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
