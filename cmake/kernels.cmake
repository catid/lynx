# Multi-ISA per-TU isolated SIMD and scalar kernel manifest for Lynx.
# Parsed by tests/audit_isa.py to enforce zero cross-tier ISA leakage.

lynx_add_sources(ISA BASELINE
    src/kernels/kernels_dispatch.cpp
)

lynx_add_sources(ISA SCALAR
    src/kernels/kernels_scalar.cpp
)

if(LYNX_ARCH_X86_64)
    lynx_add_sources(ISA SSSE3
        src/kernels/kernels_ssse3.cpp
        src/integrity/lynx_sha256_ssse3.cpp
    )
    lynx_add_sources(ISA AVX2
        src/kernels/kernels_avx2.cpp
        src/integrity/lynx_sha256_avx2.cpp
    )
    lynx_add_sources(ISA AVX2_GFNI
        src/kernels/kernels_avx2_gfni.cpp
    )
    lynx_add_sources(ISA AVX512
        src/kernels/kernels_avx512.cpp
        src/integrity/lynx_sha256_avx512.cpp
    )
    lynx_add_sources(ISA AVX512_GFNI
        src/kernels/kernels_avx512_gfni.cpp
    )

    set(_lynx_x86_kernel_defs
        LYNX_HAS_SSSE3_KERNELS=1
        LYNX_HAS_AVX2_KERNELS=1
        LYNX_HAS_AVX2_GFNI_KERNELS=1
        LYNX_HAS_AVX512_KERNELS=1
        LYNX_HAS_AVX512_GFNI_KERNELS=1
    )
    target_compile_definitions(lynx PRIVATE ${_lynx_x86_kernel_defs})
    if(TARGET lynx_shared)
        target_compile_definitions(lynx_shared PRIVATE ${_lynx_x86_kernel_defs})
    endif()
endif()

if(LYNX_ARCH_ARM64)
    lynx_add_sources(ISA NEON
        src/kernels/kernels_neon.cpp
        src/integrity/lynx_sha256_neon.cpp
    )
    target_compile_definitions(lynx PRIVATE LYNX_HAS_NEON_KERNELS=1)
    if(TARGET lynx_shared)
        target_compile_definitions(lynx_shared PRIVATE LYNX_HAS_NEON_KERNELS=1)
    endif()
endif()
