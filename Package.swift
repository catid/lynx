// swift-tools-version: 5.9
// Copyright (c) 2026 Christopher A. Taylor. All rights reserved.
// BSD-3-Clause License — see License.md.

import PackageDescription

let package = Package(
    name: "Lynx",
    platforms: [
        .iOS(.v14),
        .macOS(.v11),
        .tvOS(.v14),
        .watchOS(.v7),
        .visionOS(.v1),
    ],
    products: [
        .library(
            name: "Lynx",
            targets: ["Lynx"]
        ),
    ],
    targets: [
        .target(
            name: "Lynx",
            path: ".",
            exclude: [
                "AGENTS.md",
                "CMakeLists.txt",
                "License.md",
                "PATENTS.md",
                "README.md",
                "bench",
                "bindings",
                "cmake",
                "docs",
                "fuzz",
                "math.md",
                "math_details.md",
                "proofs",
                "results",
                "scripts",
                "src/lynx_sve2.cpp",
                "src/lynx_sve2.hpp",
                "src/integrity/lynx_sha256_wasm_simd128.cpp",
                "src/kernels/kernels_wasm_simd128.cpp",
                "src/profiles/clay/clay_kernels_wasm_simd128.cpp",
                "src/profiles/clay_r6/clay_r6_kernels_wasm_simd128.cpp",
                "tests",
                "tools",
            ],
            sources: ["src"],
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("src"),
                .define("LYNX_STATIC", to: "1"),
                .define("LYNX_SWIFTPM_BUILD", to: "1"),
            ]
        ),
        .testTarget(
            name: "LynxC11Tests",
            dependencies: ["Lynx"],
            path: "tests",
            exclude: [
                "arm_hwcap.cpp",
                "audit_isa.py",
                "clay",
                "clay_r6",
                "cyclic",
                "device_regions.hpp",
                "kernels_test_dispatch.hpp",
                "lrc",
                "test_a0_api.cpp",
                "test_a0_cpu.cpp",
                "test_a1_kernels.cpp",
                "test_a2_io.cpp",
                "test_a3_integrity.cpp",
                "test_abi_cpp.cpp",
                "test_abi_layout.c",
                "test_wave3_infra.cpp",
            ],
            sources: ["test_a0_c_consumer.c"],
            cSettings: [
                .define("LYNX_STATIC", to: "1"),
            ]
        ),
    ],
    cLanguageStandard: .c11,
    cxxLanguageStandard: .cxx20
)
