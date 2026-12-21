# Track F (F0..F1): Lynx Dual-Metric Benchmark Harness & Isolated Competitor Adapters.
#
# Designed to work both:
#   1. Included optionally from the root CMakeLists.txt via:
#        include(cmake/track_bench.cmake OPTIONAL)
#      controlled by -DLYNX_BUILD_BENCHMARKS=ON, AND
#   2. Included from standalone bench/CMakeLists.txt (without modifying root CMakeLists.txt).
#
# Strict Isolation Guarantee:
#   - Never modifies target properties, flags, or symbol exports of `lynx` or `lynx_shared`.
#   - Compiles `lynx_bench_harness` and `bench_adapter_lynx` under baseline LYNX_COMMON_CXX_FLAGS
#     (zero -march=native on Lynx targets).
#   - Isolates standalone competitor adapters into separate executables so upstream symbols
#     (Cheetah, Leopard2, ISA-L, Clay reference, 5-Group LESS-Incidence) never collide.

include_guard(GLOBAL)

option(LYNX_BUILD_BENCHMARKS "Build Lynx dual-metric benchmark harness and competitor adapters" OFF)
option(LYNX_BENCH_ENABLE_ALLOC_WRAP "Enable link-time malloc/mmap/sbrk zero-alloc audit hooks on Linux non-sanitizer builds" ON)

set(LYNX_CHEETAH_SOURCE_DIR "$ENV{LYNX_CHEETAH_SOURCE_DIR}" CACHE PATH
    "Optional read-only path to catid/cheetah checkout for bench_adapter_cheetah")
set(LYNX_LEOPARD_SOURCE_DIR "$ENV{LYNX_LEOPARD_SOURCE_DIR}" CACHE PATH
    "Optional read-only path to catid/leopard checkout for bench_adapter_leopard")
set(LYNX_ISAL_ROOT "$ENV{LYNX_ISAL_ROOT}" CACHE PATH
    "Optional prefix path to Intel ISA-L installation for bench_adapter_isal")

if(LYNX_BUILD_BENCHMARKS)
    find_package(Threads REQUIRED)

    get_filename_component(_lynx_repo_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
    set(_lynx_bench_dir "${_lynx_repo_root}/bench")
    set(_lynx_bench_common_dir "${_lynx_bench_dir}/common")

    # Fallback flags when invoked standalone outside root CMakeLists.txt
    if(NOT DEFINED LYNX_COMMON_CXX_FLAGS)
        if(MSVC)
            set(_lynx_bench_base_cxx_flags /W4 /GR- /EHs-c-)
        else()
            set(_lynx_bench_base_cxx_flags
                -Wall -Wextra -Wpedantic -Wconversion -Wshadow
                -fno-exceptions -fno-rtti -fno-lto
                $<$<CONFIG:>:-O2>
            )
            if(NOT DEFINED LYNX_WARNINGS_AS_ERRORS OR LYNX_WARNINGS_AS_ERRORS)
                list(APPEND _lynx_bench_base_cxx_flags -Werror)
            endif()
        endif()
    else()
        set(_lynx_bench_base_cxx_flags ${LYNX_COMMON_CXX_FLAGS})
    endif()

    set(_lynx_bench_san_flags "")
    if(DEFINED LYNX_SANITIZER_FLAGS AND LYNX_SANITIZER_FLAGS)
        set(_lynx_bench_san_flags ${LYNX_SANITIZER_FLAGS})
    endif()

    # Pure standalone competitor flags (-O3 -DNDEBUG -march=native on non-Debug builds;
    # NEVER applied to lynx, lynx_shared, cheetah, or leopard multi-ISA libraries).
    set(_lynx_bench_native_comp_flags "")
    if(NOT MSVC)
        set(_lynx_bench_native_comp_flags
            -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
            -fno-exceptions -fno-rtti -fno-lto
            $<$<NOT:$<CONFIG:Debug>>:-O3>
            $<$<NOT:$<CONFIG:Debug>>:-DNDEBUG>
            $<$<NOT:$<CONFIG:Debug>>:-march=native>
        )
    else()
        set(_lynx_bench_native_comp_flags /W4 /WX /GR- /EHs-c- $<$<NOT:$<CONFIG:Debug>>:/O2>)
    endif()

    # ------------------------------------------------------------------------
    # 1. Core Dual-Metric Harness (lynx_bench_harness)
    # ------------------------------------------------------------------------
    # Adapt only C API references in a build-tree copy of the frozen harness.
    # Keep every allocation probe, argument and measured call in place.
    set(_harness "${_lynx_bench_dir}/lynx_bench_harness.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_harness}")
    file(READ "${_harness}" _probe)
    string(REPLACE "cfg.struct_size = sizeof(cfg);" "" _probe "${_probe}")
    string(REPLACE "cfg.family = LYNX_CODE_CLAY;" "" _probe "${_probe}")
    string(REPLACE "info.struct_size = sizeof(info);" "" _probe "${_probe}")
    string(REPLACE "LYNX_CLAY_SHARED16" "LYNX_PROFILE_CLAY_SHARED16" _probe "${_probe}")
    string(REPLACE "lynx_describe(&cfg, nullptr," "lynx_describe(&cfg," _probe "${_probe}")
    string(REPLACE "lynx_wire_descriptor_t" "lynx_wire_t" _probe "${_probe}")
    string(REPLACE "LynxCpuIsa" "lynx_isa_t" _probe "${_probe}")
    set(_adapter "${CMAKE_CURRENT_BINARY_DIR}/bench/adapters/lynx_bench_harness.cpp")
    file(GENERATE OUTPUT "${_adapter}" CONTENT "${_probe}")
    add_executable(lynx_bench_harness "${_adapter}")
    set_target_properties(lynx_bench_harness PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bench"
    )
    target_include_directories(lynx_bench_harness PRIVATE "${_lynx_bench_common_dir}")
    target_link_libraries(lynx_bench_harness PRIVATE lynx::lynx Threads::Threads)
    target_compile_options(lynx_bench_harness PRIVATE ${_lynx_bench_base_cxx_flags} ${_lynx_bench_san_flags})
    if(_lynx_bench_san_flags)
        target_link_options(lynx_bench_harness PRIVATE ${_lynx_bench_san_flags})
    endif()

    # Shared 23-symbol link-time allocation, C++20 operator new, and OS VM syscall wrap flags
    # (enabled on Linux non-sanitizer builds for both lynx_bench_harness and bench_adapter_lynx).
    set(_lynx_bench_wrap_link_flags
        -Wl,--wrap=malloc
        -Wl,--wrap=calloc
        -Wl,--wrap=realloc
        -Wl,--wrap=reallocarray
        -Wl,--wrap=free
        -Wl,--wrap=posix_memalign
        -Wl,--wrap=aligned_alloc
        -Wl,--wrap=memalign
        -Wl,--wrap=valloc
        -Wl,--wrap=pvalloc
        -Wl,--wrap=_Znwm
        -Wl,--wrap=_Znam
        -Wl,--wrap=_ZnwmSt11align_val_t
        -Wl,--wrap=_ZnamSt11align_val_t
        -Wl,--wrap=_ZnwmRKSt9nothrow_t
        -Wl,--wrap=_ZnamRKSt9nothrow_t
        -Wl,--wrap=_ZnwmSt11align_val_tRKSt9nothrow_t
        -Wl,--wrap=_ZnamSt11align_val_tRKSt9nothrow_t
        -Wl,--wrap=mmap
        -Wl,--wrap=munmap
        -Wl,--wrap=mremap
        -Wl,--wrap=brk
        -Wl,--wrap=sbrk
    )

    set(_lynx_bench_has_san_in_flags FALSE)
    set(_lynx_bench_all_flag_vars
        "${CMAKE_CXX_FLAGS}"
        "${CMAKE_C_FLAGS}"
        "${CMAKE_EXE_LINKER_FLAGS}"
    )
    if(CMAKE_CONFIGURATION_TYPES)
        foreach(_lynx_cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
            string(TOUPPER "${_lynx_cfg}" _lynx_cfg_up)
            list(APPEND _lynx_bench_all_flag_vars
                "${CMAKE_CXX_FLAGS_${_lynx_cfg_up}}"
                "${CMAKE_C_FLAGS_${_lynx_cfg_up}}"
                "${CMAKE_EXE_LINKER_FLAGS_${_lynx_cfg_up}}"
            )
        endforeach()
    elseif(CMAKE_BUILD_TYPE)
        string(TOUPPER "${CMAKE_BUILD_TYPE}" _lynx_bt_up)
        list(APPEND _lynx_bench_all_flag_vars
            "${CMAKE_CXX_FLAGS_${_lynx_bt_up}}"
            "${CMAKE_C_FLAGS_${_lynx_bt_up}}"
            "${CMAKE_EXE_LINKER_FLAGS_${_lynx_bt_up}}"
        )
    else()
        foreach(_lynx_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
            list(APPEND _lynx_bench_all_flag_vars
                "${CMAKE_CXX_FLAGS_${_lynx_cfg}}"
                "${CMAKE_C_FLAGS_${_lynx_cfg}}"
                "${CMAKE_EXE_LINKER_FLAGS_${_lynx_cfg}}"
            )
        endforeach()
    endif()
    string(JOIN " " _lynx_bench_joined_flags ${_lynx_bench_all_flag_vars})
    if(_lynx_bench_san_flags)
        set(_lynx_bench_has_san_in_flags TRUE)
    elseif("${_lynx_bench_joined_flags}" MATCHES "-fsanitize=")
        set(_lynx_bench_has_san_in_flags TRUE)
    endif()
    set(_lynx_san_active 0)
    if(LYNX_ENABLE_SANITIZERS OR _lynx_bench_has_san_in_flags)
        set(_lynx_san_active 1)
    endif()
    set(_lynx_bench_can_wrap FALSE)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND LYNX_BENCH_ENABLE_ALLOC_WRAP AND NOT _lynx_san_active)
        set(_lynx_bench_can_wrap TRUE)
    endif()

    if(_lynx_bench_can_wrap)
        target_compile_definitions(lynx_bench_harness PRIVATE LYNX_BENCH_WRAP_ALLOC=1 LYNX_SANITIZERS_ACTIVE=0)
        target_link_options(lynx_bench_harness PRIVATE ${_lynx_bench_wrap_link_flags})
    else()
        target_compile_definitions(lynx_bench_harness PRIVATE LYNX_BENCH_WRAP_ALLOC=0 LYNX_SANITIZERS_ACTIVE=${_lynx_san_active})
    endif()

    # ------------------------------------------------------------------------
    # 2. Lynx Anti-Greedy Optimization Arena Adapter (bench_adapter_lynx)
    #    Wires Family 1 (Clay 100/101), Family 2 (Cyclic 201..213 + Flat T16 230),
    #    and Family 3 (Unified LRC Arena: 300..309 + ARENA-PROMOTE 1001..1009).
    # ------------------------------------------------------------------------
    set(_lynx_src_dir "${_lynx_repo_root}/src")
    set(_lynx_linked_srcs "")
    if(TARGET lynx)
        get_target_property(_lynx_linked_srcs lynx SOURCES)
    endif()
    set(_lynx_has_clay_engine 0)
    set(_lynx_has_cyclic_engine 0)
    set(_lynx_has_lrc_arena 0)
    set(_lynx_has_frob16_attach 0)
    if(EXISTS "${_lynx_src_dir}/profiles/clay/clay_engine.hpp" AND
       (("${_lynx_linked_srcs}" MATCHES "clay_engine\\.cpp") OR (NOT TARGET lynx AND EXISTS "${_lynx_repo_root}/cmake/track_clay.cmake")))
        set(_lynx_has_clay_engine 1)
    endif()
    if(EXISTS "${_lynx_src_dir}/profiles/cyclic/cyclic_engine.hpp" AND
       (("${_lynx_linked_srcs}" MATCHES "cyclic_engine\\.cpp") OR (NOT TARGET lynx AND EXISTS "${_lynx_repo_root}/cmake/track_cyclic.cmake")))
        set(_lynx_has_cyclic_engine 1)
    endif()
    if(EXISTS "${_lynx_src_dir}/profiles/lrc/lrc_arena.hpp" AND
       (("${_lynx_linked_srcs}" MATCHES "lrc_arena\\.cpp") OR (NOT TARGET lynx AND EXISTS "${_lynx_repo_root}/cmake/track_lrc.cmake")))
        set(_lynx_has_lrc_arena 1)
        file(READ "${_lynx_src_dir}/profiles/lrc/lrc_arena.hpp" _lynx_lrc_hdr_content)
        string(FIND "${_lynx_lrc_hdr_content}" "lrc_plan_attach_frob16_orbit_table" _lynx_frob16_attach_pos)
        if(NOT _lynx_frob16_attach_pos EQUAL -1)
            set(_lynx_has_frob16_attach 1)
        endif()
    endif()

    add_executable(bench_adapter_lynx "${_lynx_bench_dir}/adapters/bench_adapter_lynx.cpp")
    set_target_properties(bench_adapter_lynx PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bench/adapters"
    )
    target_include_directories(bench_adapter_lynx PRIVATE
        "${_lynx_bench_common_dir}"
        "${_lynx_src_dir}"
        "${_lynx_src_dir}/profiles/cyclic"
    )
    target_compile_definitions(bench_adapter_lynx PRIVATE
        LYNX_BENCH_HAS_CLAY_ENGINE=${_lynx_has_clay_engine}
        LYNX_BENCH_HAS_CYCLIC_ENGINE=${_lynx_has_cyclic_engine}
        LYNX_BENCH_HAS_LRC_ARENA=${_lynx_has_lrc_arena}
        LYNX_BENCH_HAS_FROB16_ATTACH=${_lynx_has_frob16_attach}
    )
    target_link_libraries(bench_adapter_lynx PRIVATE lynx::lynx Threads::Threads)
    target_compile_options(bench_adapter_lynx PRIVATE ${_lynx_bench_base_cxx_flags} ${_lynx_bench_san_flags})
    if(_lynx_bench_san_flags)
        target_link_options(bench_adapter_lynx PRIVATE ${_lynx_bench_san_flags})
    endif()
    if(_lynx_bench_can_wrap)
        target_compile_definitions(bench_adapter_lynx PRIVATE LYNX_BENCH_WRAP_ALLOC=1 LYNX_SANITIZERS_ACTIVE=0)
        target_link_options(bench_adapter_lynx PRIVATE ${_lynx_bench_wrap_link_flags})
    else()
        target_compile_definitions(bench_adapter_lynx PRIVATE LYNX_BENCH_WRAP_ALLOC=0 LYNX_SANITIZERS_ACTIVE=${_lynx_san_active})
    endif()

    set(_lynx_isal_hints "")
    if(LYNX_ISAL_ROOT)
        list(APPEND _lynx_isal_hints "${LYNX_ISAL_ROOT}")
    endif()
    find_library(LYNX_ISAL_LIBRARY NAMES isal HINTS ${_lynx_isal_hints} PATH_SUFFIXES lib lib64)
    find_path(LYNX_ISAL_INCLUDE_DIR NAMES isa-l/erasure_code.h erasure_code.h HINTS ${_lynx_isal_hints} PATH_SUFFIXES include)

    function(_lynx_wire_optional_isal tgt)
        if(LYNX_ISAL_LIBRARY AND LYNX_ISAL_INCLUDE_DIR)
            target_compile_definitions(${tgt} PRIVATE LYNX_BENCH_HAS_ISAL=1)
            if(EXISTS "${LYNX_ISAL_INCLUDE_DIR}/isa-l/erasure_code.h")
                target_compile_definitions(${tgt} PRIVATE LYNX_ISAL_HEADER_SUBDIR=1)
            else()
                target_compile_definitions(${tgt} PRIVATE LYNX_ISAL_HEADER_SUBDIR=0)
            endif()
            target_include_directories(${tgt} PRIVATE "${LYNX_ISAL_INCLUDE_DIR}")
            target_link_libraries(${tgt} PRIVATE "${LYNX_ISAL_LIBRARY}")
            if(UNIX AND NOT APPLE)
                get_filename_component(_lynx_isal_libdir "${LYNX_ISAL_LIBRARY}" DIRECTORY)
                set_target_properties(${tgt} PROPERTIES BUILD_RPATH "${_lynx_isal_libdir}")
            endif()
        else()
            target_compile_definitions(${tgt} PRIVATE LYNX_BENCH_HAS_ISAL=0)
            if(CMAKE_DL_LIBS)
                target_link_libraries(${tgt} PRIVATE ${CMAKE_DL_LIBS})
            endif()
        endif()
    endfunction()

    # ------------------------------------------------------------------------
    # 3. Clay Reference Adapter (Ceph v19.2.3 MSB + Linear/C4/C5/HotGroup/FullDecode)
    # ------------------------------------------------------------------------
    add_executable(bench_adapter_clay_ref "${_lynx_bench_dir}/adapters/bench_adapter_clay_ref.cpp")
    set_target_properties(bench_adapter_clay_ref PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bench/adapters"
    )
    target_include_directories(bench_adapter_clay_ref PRIVATE "${_lynx_bench_common_dir}")
    target_link_libraries(bench_adapter_clay_ref PRIVATE Threads::Threads)
    _lynx_wire_optional_isal(bench_adapter_clay_ref)
    target_compile_options(bench_adapter_clay_ref PRIVATE ${_lynx_bench_native_comp_flags} ${_lynx_bench_san_flags})
    if(_lynx_bench_san_flags)
        target_link_options(bench_adapter_clay_ref PRIVATE ${_lynx_bench_san_flags})
    endif()

    # ------------------------------------------------------------------------
    # 4. 5-Group LESS-Incidence + Ceph d=h+1 LRC Adapter (bench_adapter_less_incidence)
    # ------------------------------------------------------------------------
    add_executable(bench_adapter_less_incidence "${_lynx_bench_dir}/adapters/bench_adapter_less_incidence.cpp")
    set_target_properties(bench_adapter_less_incidence PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bench/adapters"
    )
    target_include_directories(bench_adapter_less_incidence PRIVATE "${_lynx_bench_common_dir}")
    target_link_libraries(bench_adapter_less_incidence PRIVATE Threads::Threads)
    _lynx_wire_optional_isal(bench_adapter_less_incidence)
    target_compile_options(bench_adapter_less_incidence PRIVATE ${_lynx_bench_native_comp_flags} ${_lynx_bench_san_flags})
    if(_lynx_bench_san_flags)
        target_link_options(bench_adapter_less_incidence PRIVATE ${_lynx_bench_san_flags})
    endif()

    # ------------------------------------------------------------------------
    # 5. Cheetah-RS Isolated Adapter (optional via LYNX_CHEETAH_SOURCE_DIR)
    # ------------------------------------------------------------------------
    add_executable(bench_adapter_cheetah "${_lynx_bench_dir}/adapters/bench_adapter_cheetah.cpp")
    set_target_properties(bench_adapter_cheetah PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bench/adapters"
    )
    target_include_directories(bench_adapter_cheetah PRIVATE "${_lynx_bench_common_dir}")
    target_link_libraries(bench_adapter_cheetah PRIVATE Threads::Threads)
    target_compile_options(bench_adapter_cheetah PRIVATE ${_lynx_bench_base_cxx_flags} ${_lynx_bench_san_flags})
    if(_lynx_bench_san_flags)
        target_link_options(bench_adapter_cheetah PRIVATE ${_lynx_bench_san_flags})
    endif()
    if(LYNX_CHEETAH_SOURCE_DIR AND EXISTS "${LYNX_CHEETAH_SOURCE_DIR}/CMakeLists.txt")
        if(NOT TARGET cheetah::cheetah)
            set(CHEETAH_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            set(CHEETAH_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
            set(CHEETAH_BUILD_CLI OFF CACHE BOOL "" FORCE)
            set(CHEETAH_INSTALL OFF CACHE BOOL "" FORCE)
            add_subdirectory("${LYNX_CHEETAH_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/bench/deps/cheetah_build" EXCLUDE_FROM_ALL)
        endif()
        target_link_libraries(bench_adapter_cheetah PRIVATE cheetah::cheetah)
        target_compile_definitions(bench_adapter_cheetah PRIVATE LYNX_BENCH_HAS_CHEETAH=1)
    else()
        target_compile_definitions(bench_adapter_cheetah PRIVATE LYNX_BENCH_HAS_CHEETAH=0)
    endif()

    # ------------------------------------------------------------------------
    # 6. Leopard2-RS Isolated Adapter (optional via LYNX_LEOPARD_SOURCE_DIR)
    # ------------------------------------------------------------------------
    add_executable(bench_adapter_leopard "${_lynx_bench_dir}/adapters/bench_adapter_leopard.cpp")
    set_target_properties(bench_adapter_leopard PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bench/adapters"
    )
    target_include_directories(bench_adapter_leopard PRIVATE "${_lynx_bench_common_dir}")
    target_link_libraries(bench_adapter_leopard PRIVATE Threads::Threads)
    target_compile_options(bench_adapter_leopard PRIVATE ${_lynx_bench_base_cxx_flags} ${_lynx_bench_san_flags})
    if(_lynx_bench_san_flags)
        target_link_options(bench_adapter_leopard PRIVATE ${_lynx_bench_san_flags})
    endif()
    if(LYNX_LEOPARD_SOURCE_DIR AND EXISTS "${LYNX_LEOPARD_SOURCE_DIR}/CMakeLists.txt")
        if(NOT TARGET leopard)
            set(LEO2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            set(LEO2_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
            set(LEO2_ENABLE_CUDA OFF CACHE BOOL "" FORCE)
            add_subdirectory("${LYNX_LEOPARD_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/bench/deps/leopard_build" EXCLUDE_FROM_ALL)
        endif()
        target_link_libraries(bench_adapter_leopard PRIVATE leopard)
        target_compile_definitions(bench_adapter_leopard PRIVATE LYNX_BENCH_HAS_LEOPARD=1)
    else()
        target_compile_definitions(bench_adapter_leopard PRIVATE LYNX_BENCH_HAS_LEOPARD=0)
    endif()

    # ------------------------------------------------------------------------
    # 7. Intel ISA-L Isolated Adapter (auto-detects libisal + algebraic matrix self-test)
    # ------------------------------------------------------------------------

    add_executable(bench_adapter_isal "${_lynx_bench_dir}/adapters/bench_adapter_isal.cpp")
    set_target_properties(bench_adapter_isal PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bench/adapters"
    )
    target_include_directories(bench_adapter_isal PRIVATE "${_lynx_bench_common_dir}")
    target_link_libraries(bench_adapter_isal PRIVATE Threads::Threads)
    target_compile_options(bench_adapter_isal PRIVATE ${_lynx_bench_native_comp_flags} ${_lynx_bench_san_flags})
    if(_lynx_bench_san_flags)
        target_link_options(bench_adapter_isal PRIVATE ${_lynx_bench_san_flags})
    endif()
    if(LYNX_ISAL_LIBRARY AND LYNX_ISAL_INCLUDE_DIR)
        target_compile_definitions(bench_adapter_isal PRIVATE LYNX_BENCH_HAS_ISAL=1)
        if(EXISTS "${LYNX_ISAL_INCLUDE_DIR}/isa-l/erasure_code.h")
            target_compile_definitions(bench_adapter_isal PRIVATE LYNX_ISAL_HEADER_SUBDIR=1)
        else()
            target_compile_definitions(bench_adapter_isal PRIVATE LYNX_ISAL_HEADER_SUBDIR=0)
        endif()
        target_include_directories(bench_adapter_isal PRIVATE "${LYNX_ISAL_INCLUDE_DIR}")
        target_link_libraries(bench_adapter_isal PRIVATE "${LYNX_ISAL_LIBRARY}")
    else()
        target_compile_definitions(bench_adapter_isal PRIVATE LYNX_BENCH_HAS_ISAL=0)
    endif()

    # ------------------------------------------------------------------------
    # 8. Additive 10+6 Storage Shootout Probe: Lynx LRC300/301 (10,2,4) vs
    #    Cheetah 10+6 RS vs Full 512-Bit Intel ISA-L 10+6 RS
    # ------------------------------------------------------------------------
    if(EXISTS "${_lynx_bench_dir}/adapters/bench_shootout_10plus6.cpp")
        add_executable(bench_shootout_10plus6 "${_lynx_bench_dir}/adapters/bench_shootout_10plus6.cpp")
        set_target_properties(bench_shootout_10plus6 PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
            INTERPROCEDURAL_OPTIMIZATION OFF
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bench/adapters"
        )
        target_include_directories(bench_shootout_10plus6 PRIVATE
            "${_lynx_bench_common_dir}"
            "${_lynx_src_dir}"
        )
        target_link_libraries(bench_shootout_10plus6 PRIVATE lynx::lynx Threads::Threads)
        target_compile_options(bench_shootout_10plus6 PRIVATE ${_lynx_bench_base_cxx_flags} ${_lynx_bench_san_flags})
        if(_lynx_bench_san_flags)
            target_link_options(bench_shootout_10plus6 PRIVATE ${_lynx_bench_san_flags})
        endif()
        if(TARGET cheetah::cheetah)
            target_link_libraries(bench_shootout_10plus6 PRIVATE cheetah::cheetah)
            target_compile_definitions(bench_shootout_10plus6 PRIVATE LYNX_BENCH_HAS_CHEETAH=1)
        else()
            target_compile_definitions(bench_shootout_10plus6 PRIVATE LYNX_BENCH_HAS_CHEETAH=0)
        endif()
        if(LYNX_ISAL_LIBRARY AND LYNX_ISAL_INCLUDE_DIR)
            target_compile_definitions(bench_shootout_10plus6 PRIVATE LYNX_BENCH_HAS_ISAL=1)
            if(EXISTS "${LYNX_ISAL_INCLUDE_DIR}/isa-l/erasure_code.h")
                target_compile_definitions(bench_shootout_10plus6 PRIVATE LYNX_ISAL_HEADER_SUBDIR=1)
            else()
                target_compile_definitions(bench_shootout_10plus6 PRIVATE LYNX_ISAL_HEADER_SUBDIR=0)
            endif()
            target_include_directories(bench_shootout_10plus6 PRIVATE "${LYNX_ISAL_INCLUDE_DIR}")
            target_link_libraries(bench_shootout_10plus6 PRIVATE "${LYNX_ISAL_LIBRARY}")
            if(UNIX AND NOT APPLE)
                get_filename_component(_lynx_isal_libdir "${LYNX_ISAL_LIBRARY}" DIRECTORY)
                set_target_properties(bench_shootout_10plus6 PROPERTIES BUILD_RPATH "${_lynx_isal_libdir}")
            endif()
        else()
            target_compile_definitions(bench_shootout_10plus6 PRIVATE LYNX_BENCH_HAS_ISAL=0)
        endif()
    endif()

    # Optional CTest registration (fast untimed correctness smoke gates only).
    if(DEFINED LYNX_BUILD_TESTS AND LYNX_BUILD_TESTS)
        add_test(NAME bench_smoke_harness COMMAND lynx_bench_harness --smoke)
        add_test(NAME bench_smoke_lynx COMMAND bench_adapter_lynx --smoke)
        if(LYNX_ISAL_LIBRARY AND LYNX_ISAL_INCLUDE_DIR)
            add_test(NAME bench_smoke_clay_ref COMMAND bench_adapter_clay_ref --smoke)
            add_test(NAME bench_smoke_less_incidence COMMAND bench_adapter_less_incidence --smoke)
        else()
            add_test(NAME bench_smoke_clay_ref COMMAND bench_adapter_clay_ref --smoke --allow-scalar)
            add_test(NAME bench_smoke_less_incidence COMMAND bench_adapter_less_incidence --smoke --allow-scalar)
        endif()
        add_test(NAME bench_smoke_cheetah COMMAND bench_adapter_cheetah --smoke)
        add_test(NAME bench_smoke_leopard COMMAND bench_adapter_leopard --smoke)
        add_test(NAME bench_smoke_isal COMMAND bench_adapter_isal --smoke)
    endif()
endif()
