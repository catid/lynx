#ifndef LYNX_BENCH_PRNG_HPP
#define LYNX_BENCH_PRNG_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace lynx_bench {

constexpr uint64_t kMasterSeed = 987ULL;

constexpr uint64_t kStreamPayloadFill = 1ULL;
constexpr uint64_t kStreamFailureMasks = 2ULL;
constexpr uint64_t kStreamExecutionOrder = 3ULL;
constexpr uint64_t kStreamStragglerShocks = 4ULL;

struct SplitMix64 {
    uint64_t state;

    explicit constexpr SplitMix64(uint64_t seed) noexcept : state(seed) {}

    constexpr uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
};

struct Xoshiro256StarStar {
    uint64_t s[4];

    static constexpr uint64_t rotl(uint64_t x, unsigned k) noexcept {
        return (x << k) | (x >> (64U - k));
    }

    explicit constexpr Xoshiro256StarStar(uint64_t seed, uint64_t stream_id) noexcept
        : s{0ULL, 0ULL, 0ULL, 0ULL} {
        SplitMix64 sm(seed ^ (stream_id * 0x9E3779B97F4A7C15ULL));
        s[0] = sm.next();
        s[1] = sm.next();
        s[2] = sm.next();
        s[3] = sm.next();
    }

    constexpr uint64_t next() noexcept {
        const uint64_t result = rotl(s[1] * 5ULL, 7U) * 9ULL;
        const uint64_t t = s[1] << 17U;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45U);
        return result;
    }
};

inline void fill_deterministic_payload(
    uint8_t* dst,
    size_t bytes,
    uint64_t seed,
    uint64_t stream_id,
    uint64_t block_tag) noexcept {
    Xoshiro256StarStar rng(seed ^ (block_tag * 0xD1B54A32D192ED03ULL), stream_id);
    size_t off = 0U;
    while (off + 8U <= bytes) {
        const uint64_t v = rng.next();
        std::memcpy(dst + off, &v, 8U);
        off += 8U;
    }
    if (off < bytes) {
        const uint64_t v = rng.next();
        std::memcpy(dst + off, &v, bytes - off);
    }
}

class AlignedBuffer {
public:
    AlignedBuffer() noexcept = default;
    ~AlignedBuffer() noexcept { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), align_(other.align_) {
        other.ptr_ = nullptr;
        other.size_ = 0U;
        other.align_ = 64U;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            size_ = other.size_;
            align_ = other.align_;
            other.ptr_ = nullptr;
            other.size_ = 0U;
            other.align_ = 64U;
        }
        return *this;
    }

    bool allocate(size_t bytes, size_t alignment = 64U) noexcept {
        reset();
        if (alignment < sizeof(void*)) {
            alignment = sizeof(void*);
        }
        const size_t alloc_bytes = (bytes == 0U) ? alignment : ((bytes + alignment - 1U) / alignment) * alignment;
        void* p = nullptr;
#if defined(_WIN32)
        p = _aligned_malloc(alloc_bytes, alignment);
        if (!p) {
            return false;
        }
#else
        if (posix_memalign(&p, alignment, alloc_bytes) != 0 || !p) {
            return false;
        }
#endif
        ptr_ = static_cast<uint8_t*>(p);
        size_ = bytes;
        align_ = alignment;
        return true;
    }

    void reset() noexcept {
        if (ptr_) {
#if defined(_WIN32)
            _aligned_free(ptr_);
#else
            std::free(ptr_);
#endif
            ptr_ = nullptr;
        }
        size_ = 0U;
    }

    void zero() noexcept {
        if (ptr_ && size_ > 0U) {
            std::memset(ptr_, 0, size_);
        }
    }

    void poison(uint8_t byte_val = 0xA5U) noexcept {
        if (ptr_ && size_ > 0U) {
            std::memset(ptr_, byte_val, size_);
        }
    }

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0U;
    size_t align_ = 64U;
};

} // namespace lynx_bench

#endif // LYNX_BENCH_PRNG_HPP
