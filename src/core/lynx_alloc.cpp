/*
 * lynx_alloc.cpp — Cold-Path 64-Byte Aligned Convenience Arena Allocator.
 * Never invoked internally by Lynx hot paths. Zero COMDATs, zero SIMD.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"

#include <cstdint>

#if defined(_WIN32)
#include <malloc.h>
#else
/* Declare POSIX allocator symbols directly so -mgeneral-regs-only stays
 * clean on ARM64 Clang+libstdc++ without pulling <cstdlib> float overloads.
 * Match glibc's C++ __THROW (noexcept) exception specification when present. */
#if defined(__GLIBC__)
#define LYNX_POSIX_NOEXCEPT noexcept
#else
#define LYNX_POSIX_NOEXCEPT
#endif
extern "C" {
int  posix_memalign(void** memptr, size_t alignment, size_t size) LYNX_POSIX_NOEXCEPT;
void free(void* ptr) LYNX_POSIX_NOEXCEPT;
}
#undef LYNX_POSIX_NOEXCEPT
#endif

extern "C" {

LYNX_API void* LYNX_CALL lynx_alloc_aligned(size_t bytes) {
    if (bytes == 0u) {
        return nullptr;
    }
    constexpr std::size_t kAlign = LYNX_ALIGNMENT;
    if (bytes > SIZE_MAX - (kAlign - 1u)) {
        return nullptr;
    }
    const std::size_t rounded = ((bytes + (kAlign - 1u)) / kAlign) * kAlign;
#if defined(_WIN32)
    return _aligned_malloc(rounded, kAlign);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kAlign, rounded) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

LYNX_API void LYNX_CALL lynx_free_aligned(void* ptr) {
    if (ptr == nullptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

} // extern "C"
