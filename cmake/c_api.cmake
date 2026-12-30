# Strict 40-symbol C11 Public ABI Export Manifest & Parity Verification for Lynx.
# Enforces 1-to-1 parity between include/lynx/lynx.h, _lynx_c_exported_symbols,
# and the linker export map applied to liblynx.so / liblynx.dylib / lynx.dll.

set(_lynx_c_exported_symbols
    lynx_abi_version
    lynx_result_string
    lynx_detected_isa
    lynx_alloc_aligned
    lynx_free_aligned
    lynx_wire_pack
    lynx_wire_unpack
    lynx_recommend_profile
    lynx_describe
    lynx_inspect_wire
    lynx_round_shard_bytes
    lynx_plan_create
    lynx_plan_from_wire
    lynx_plan_init
    lynx_plan_init_from_wire
    lynx_plan_destroy
    lynx_plan_info
    lynx_node_info
    lynx_plane_info
    lynx_repair_sizes
    lynx_prepare_repair
    lynx_schedule_create
    lynx_rebind_sizes
    lynx_rebind_io
    lynx_schedule_info
    lynx_schedule_destroy
    lynx_requirements
    lynx_encode_shards
    lynx_verify_shards
    lynx_recover_erasures
    lynx_correct_errors
    lynx_repair_flat
    lynx_encode
    lynx_verify
    lynx_repair_from_slices
    lynx_repair_batch
    lynx_locate
    lynx_correct_views
    lynx_digest
    lynx_xor_diff
)

# Configure-time 1:1 parity check against include/lynx/lynx.h
set(_lynx_c_header_path "${CMAKE_CURRENT_SOURCE_DIR}/include/lynx/lynx.h")
if(NOT EXISTS "${_lynx_c_header_path}")
    message(FATAL_ERROR "Missing public C11 ABI header: ${_lynx_c_header_path}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_lynx_c_header_path}")

file(READ "${_lynx_c_header_path}" _lynx_c_header_text)
foreach(_ver_part IN ITEMS MAJOR MINOR PATCH)
    if(_lynx_c_header_text MATCHES "#[ \t]*define[ \t]+LYNX_VERSION_${_ver_part}[ \t]+([0-9]+)u")
        if(NOT "${CMAKE_MATCH_1}" STREQUAL "${PROJECT_VERSION_${_ver_part}}")
            message(FATAL_ERROR
                "lynx.h LYNX_VERSION_${_ver_part} (${CMAKE_MATCH_1}) != CMake PROJECT_VERSION_${_ver_part} (${PROJECT_VERSION_${_ver_part}})")
        endif()
    else()
        message(FATAL_ERROR "Failed to parse LYNX_VERSION_${_ver_part} from lynx.h")
    endif()
endforeach()
string(ASCII 30 _lynx_rs)
string(ASCII 31 _lynx_us)
string(REPLACE "*/" "${_lynx_us}" _lynx_no_comments "${_lynx_c_header_text}")
string(REGEX REPLACE "/\\*[^${_lynx_us}]*${_lynx_us}" " " _lynx_no_comments "${_lynx_no_comments}")
string(REGEX REPLACE "//[^\r\n]*" "" _lynx_no_comments "${_lynx_no_comments}")
string(REGEX REPLACE "(^|\n)[ \t]*#[^\n]*" "\n" _lynx_decls_only "${_lynx_no_comments}")
string(REPLACE ";" "${_lynx_rs}" _lynx_decls_no_semi "${_lynx_decls_only}")

string(REGEX MATCHALL "LYNX_API[^${_lynx_rs}]*${_lynx_rs}" _lynx_api_decls "${_lynx_decls_no_semi}")
set(_lynx_header_symbols "")
foreach(_decl IN LISTS _lynx_api_decls)
    if(_decl MATCHES "^LYNX_API[ \t\r\n]+[A-Za-z0-9_* \t\r\n]+[ \t\r\n*]LYNX_CALL[ \t\r\n]+(lynx_[A-Za-z0-9_]+)[ \t\r\n]*\\([^()]*\\)[ \t\r\n]*${_lynx_rs}$")
        list(APPEND _lynx_header_symbols "${CMAKE_MATCH_1}")
    else()
        string(REPLACE "${_lynx_rs}" ";" _decl_pretty "${_decl}")
        message(FATAL_ERROR
            "LYNX_API declaration in lynx.h violates single-declarator `LYNX_CALL lynx_*(...)` contract:\n${_decl_pretty}")
    endif()
endforeach()

string(REGEX MATCHALL "LYNX_CALL[ \t\r\n]+lynx_[A-Za-z0-9_]+[ \t\r\n]*\\("
       _lynx_all_call_matches "${_lynx_decls_only}")
list(LENGTH _lynx_header_symbols _lynx_hdr_api_len)
list(LENGTH _lynx_all_call_matches _lynx_hdr_call_len)
if(NOT _lynx_hdr_api_len EQUAL _lynx_hdr_call_len)
    message(FATAL_ERROR
        "lynx.h has ${_lynx_hdr_call_len} LYNX_CALL lynx_* declarations but ${_lynx_hdr_api_len} LYNX_API declarations")
endif()

set(_lynx_frozen_v2_symbol_count 40)
set(_lynx_header_sorted ${_lynx_header_symbols})
set(_lynx_manifest_sorted ${_lynx_c_exported_symbols})
list(SORT _lynx_header_sorted)
list(SORT _lynx_manifest_sorted)
set(_lynx_manifest_unique ${_lynx_manifest_sorted})
list(REMOVE_DUPLICATES _lynx_manifest_unique)
if(NOT "${_lynx_manifest_sorted}" STREQUAL "${_lynx_manifest_unique}")
    message(FATAL_ERROR "Duplicate symbol in _lynx_c_exported_symbols manifest")
endif()
list(LENGTH _lynx_manifest_unique _lynx_man_cnt)
if(NOT _lynx_man_cnt EQUAL ${_lynx_frozen_v2_symbol_count})
    message(FATAL_ERROR
        "Frozen v2.0 C11 ABI manifest must contain exact ${_lynx_frozen_v2_symbol_count} symbols (found ${_lynx_man_cnt})")
endif()
if(NOT "${_lynx_header_sorted}" STREQUAL "${_lynx_manifest_sorted}")
    list(LENGTH _lynx_header_sorted _hdr_len)
    list(LENGTH _lynx_manifest_sorted _man_len)
    message(FATAL_ERROR
        "lynx.h declarations (${_hdr_len}) do not match _lynx_c_exported_symbols manifest (${_man_len})")
endif()

# Apply strict linker symbol export map to liblynx shared library
if(TARGET lynx_shared)
    if(APPLE)
        # Keep the build-tree dylib relocatable for app bundles as well.
        set_target_properties(lynx_shared PROPERTIES
            BUILD_WITH_INSTALL_NAME_DIR ON
            INSTALL_NAME_DIR "@rpath"
        )
        set(_lynx_exp_file "${CMAKE_CURRENT_BINARY_DIR}/lynx_exports.exp")
        set(_lynx_exp_content "")
        foreach(_sym IN LISTS _lynx_manifest_sorted)
            string(APPEND _lynx_exp_content "_${_sym}\n")
        endforeach()
        file(CONFIGURE OUTPUT "${_lynx_exp_file}" CONTENT "${_lynx_exp_content}" @ONLY)
        target_link_options(lynx_shared PRIVATE
            "-Wl,-exported_symbols_list,${_lynx_exp_file}"
        )
        set_property(TARGET lynx_shared APPEND PROPERTY LINK_DEPENDS "${_lynx_exp_file}")
    elseif(WIN32)
        set(_lynx_def_file "${CMAKE_CURRENT_BINARY_DIR}/lynx_exports.def")
        set(_lynx_def_content "EXPORTS\n")
        foreach(_sym IN LISTS _lynx_manifest_sorted)
            string(APPEND _lynx_def_content "    ${_sym}\n")
        endforeach()
        file(CONFIGURE OUTPUT "${_lynx_def_file}" CONTENT "${_lynx_def_content}" @ONLY)
        target_sources(lynx_shared PRIVATE "${_lynx_def_file}")
    else()
        set(_lynx_ver_file "${CMAKE_CURRENT_BINARY_DIR}/lynx_exports.ver")
        set(_lynx_ver_content "LYNX_2.0 {\n  global:\n")
        foreach(_sym IN LISTS _lynx_manifest_sorted)
            string(APPEND _lynx_ver_content "    ${_sym};\n")
        endforeach()
        string(APPEND _lynx_ver_content "  local:\n    *;\n};\n")
        file(CONFIGURE OUTPUT "${_lynx_ver_file}" CONTENT "${_lynx_ver_content}" @ONLY)
        target_link_options(lynx_shared PRIVATE
            "-Wl,--version-script=${_lynx_ver_file}"
            "-Wl,--exclude-libs,ALL"
        )
        if(NOT LYNX_ENABLE_SANITIZERS
           AND NOT LYNX_BUILD_FUZZERS
           AND NOT "${CMAKE_CXX_FLAGS} ${CMAKE_C_FLAGS} ${CMAKE_SHARED_LINKER_FLAGS}" MATCHES "-fsanitize=")
            target_link_options(lynx_shared PRIVATE "-Wl,--no-undefined")
        endif()
        set_property(TARGET lynx_shared APPEND PROPERTY LINK_DEPENDS "${_lynx_ver_file}")
    endif()
endif()
