use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn is_lynx_root(p: &Path) -> bool {
    p.join("include/lynx/lynx.h").is_file() && p.join("src/api/lynx_api.cpp").is_file()
}

fn find_lynx_root() -> PathBuf {
    if let Some(dir) = env::var_os("LYNX_SRC_DIR") {
        let p = PathBuf::from(dir);
        if is_lynx_root(&p) {
            return p;
        }
        panic!(
            "LYNX_SRC_DIR={} does not contain include/lynx/lynx.h and src/api/lynx_api.cpp",
            p.display()
        );
    }

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"));

    let staged = manifest_dir.join("_csrc");
    if is_lynx_root(&staged) {
        return staged;
    }
    if manifest_dir.parent().and_then(|p| p.file_name()) == Some(std::ffi::OsStr::new("package")) {
        panic!(
            "Bundled _csrc not found under {} during cargo package/publish verification. Run bindings/rust/stage_csrc.sh first.",
            manifest_dir.display()
        );
    }

    // Relative search when embedded under <repo>/bindings/rust/lynx-sys (3 levels up)
    // or <repo>/rust/lynx-sys (2 levels up).
    for up in [3usize, 2, 1] {
        let mut candidate = manifest_dir.clone();
        let mut ok = true;
        for _ in 0..up {
            if !candidate.pop() {
                ok = false;
                break;
            }
        }
        if ok && is_lynx_root(&candidate) {
            return candidate;
        }
    }

    panic!(
        "Could not locate Lynx source root from {}. Set LYNX_SRC_DIR to the Lynx repository root.",
        manifest_dir.display()
    );
}

/// Parse `lynx_add_sources(ISA <TIER> src/...)` blocks from CMake manifests so the
/// zero-CMake cc build preserves exact per-TU ISA isolation and tracks source layout
/// changes without invoking CMake.
fn parse_lynx_sources(root: &Path) -> BTreeMap<String, Vec<String>> {
    let cmake_files = [
        "CMakeLists.txt",
        "cmake/kernels.cmake",
        "cmake/track_clay.cmake",
        "cmake/track_clay_r6.cmake",
        "cmake/track_cyclic.cmake",
        "cmake/track_lrc.cmake",
    ];

    let mut by_tier: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    for rel in cmake_files {
        let path = root.join(rel);
        if !path.is_file() {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {}", path.display(), e));

        let mut cleaned = String::with_capacity(text.len());
        for line in text.lines() {
            if let Some(idx) = line.find('#') {
                cleaned.push_str(&line[..idx]);
            } else {
                cleaned.push_str(line);
            }
            cleaned.push('\n');
        }

        let mut rest = cleaned.as_str();
        while let Some(pos) = rest.find("lynx_add_sources(") {
            let after_open = &rest[pos + "lynx_add_sources(".len()..];
            let Some(end) = after_open.find(')') else {
                break;
            };
            let body = &after_open[..end];
            rest = &after_open[end + 1..];

            let tokens: Vec<&str> = body.split_whitespace().collect();
            if tokens.len() < 3 || tokens[0] != "ISA" {
                continue;
            }
            let tier = tokens[1].to_string();
            for &tok in &tokens[2..] {
                let src = tok.trim_matches('"');
                if !src.ends_with(".cpp") && !src.ends_with(".c") {
                    continue;
                }
                if !root.join(src).is_file() {
                    continue;
                }
                if seen.insert(src.to_string()) {
                    by_tier
                        .entry(tier.clone())
                        .or_default()
                        .push(src.to_string());
                }
            }
        }
    }

    assert!(
        !by_tier.is_empty(),
        "No Lynx source files parsed from {}",
        root.display()
    );
    by_tier
}

fn base_cpp_build(root: &Path, is_msvc: bool, shell_escaped: bool) -> cc::Build {
    let mut b = cc::Build::new();
    b.inherit_rustflags(false)
        .shell_escaped_flags(shell_escaped)
        .cpp(true)
        .include(root.join("include"))
        .include(root.join("src"))
        .define("LYNX_STATIC", "1")
        .warnings(true);

    if env::var("OPT_LEVEL").as_deref() == Ok("0") {
        b.opt_level(2);
    }

    if is_msvc {
        b.flag("/std:c++20")
            .flag("/W4")
            .flag("/GR-")
            .flag("/EHs-c-");
        if b.get_compiler().is_like_clang() {
            b.flag("/clang:-fno-lto");
        } else {
            b.flag("/GL-");
        }
    } else {
        b.std("c++20")
            .flag("-Wall")
            .flag("-Wextra")
            .flag("-Wpedantic")
            .flag("-Wconversion")
            .flag("-Wshadow")
            .flag("-fno-exceptions")
            .flag("-fno-rtti")
            .flag("-fno-lto")
            .flag("-fvisibility=hidden")
            .flag("-fvisibility-inlines-hidden");
    }
    b
}

fn all_flags_supported(root: &Path, is_msvc: bool, shell_escaped: bool, flags: &[&str]) -> bool {
    let probe = base_cpp_build(root, is_msvc, shell_escaped);
    flags
        .iter()
        .all(|&f| probe.is_flag_supported(f).unwrap_or(false))
}

fn probe_supported(root: &Path, is_msvc: bool, shell_escaped: bool, candidates: &[&str]) -> Vec<String> {
    let probe = base_cpp_build(root, is_msvc, shell_escaped);
    candidates
        .iter()
        .filter(|&&f| probe.is_flag_supported(f).unwrap_or(false))
        .map(|&f| f.to_string())
        .collect()
}

fn can_compile_snippet(
    root: &Path,
    is_msvc: bool,
    shell_escaped: bool,
    flags: &[&str],
    snippet: &str,
) -> bool {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let probe_dir = out_dir.join("_lynx_isa_probes");
    let _ = fs::create_dir_all(&probe_dir);
    let src = probe_dir.join("probe.cpp");
    let obj = probe_dir.join(if is_msvc { "probe.obj" } else { "probe.o" });
    if fs::write(&src, snippet).is_err() {
        return false;
    }
    let _ = fs::remove_file(&obj);
    let mut b = base_cpp_build(root, is_msvc, shell_escaped);
    for &f in flags {
        b.flag(f);
    }
    let mut cmd = b.get_compiler().to_command();
    if is_msvc {
        cmd.arg("/c").arg(&src).arg(format!("/Fo{}", obj.display()));
    } else {
        cmd.arg("-c").arg(&src).arg("-o").arg(&obj);
    }
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

include!("env_flag_guard.rs");

/// Scrub ambient ISA/LTO/RTTI/exception flags from C/CXX/CPPFLAGS* inside this
/// build-script subprocess so cc::Build (which appends env flags after b.flag)
/// can never override per-TU ISA isolation, even under CC_SHELL_ESCAPED_FLAGS.
fn sanitize_ambient_env_flags() -> bool {
    println!("cargo:rerun-if-env-changed=CC_SHELL_ESCAPED_FLAGS");
    println!("cargo:rerun-if-env-changed=CCC_OVERRIDE_OPTIONS");
    println!("cargo:rerun-if-env-changed=CCC_ADD_ARGS");
    let suffixes = active_cc_target_suffixes();
    for base_k in [
        "CC", "CXX", "HOST_CC", "HOST_CXX", "TARGET_CC", "TARGET_CXX",
        "CFLAGS", "CXXFLAGS", "CPPFLAGS", "HOST_CFLAGS", "HOST_CXXFLAGS", "HOST_CPPFLAGS",
        "TARGET_CFLAGS", "TARGET_CXXFLAGS", "TARGET_CPPFLAGS", "CL", "_CL_",
    ] {
        println!("cargo:rerun-if-env-changed={}", base_k);
    }
    for pfx in ["CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS"] {
        for sfx in &suffixes {
            println!("cargo:rerun-if-env-changed={}_{}", pfx, sfx);
        }
    }

    for drv_override in ["CCC_OVERRIDE_OPTIONS", "CCC_ADD_ARGS"] {
        if env::var_os(drv_override).is_some() {
            env::remove_var(drv_override);
        }
    }

    let shell_escaped = is_cc_shell_escaped_os(env::var_os("CC_SHELL_ESCAPED_FLAGS").as_deref());

    let mut flag_updates: Vec<(String, String)> = Vec::new();
    let mut compiler_updates: Vec<(String, String)> = Vec::new();

    for (k_os, v_os) in env::vars_os() {
        let Some(k) = k_os.to_str() else {
            // Unrelated non-UTF-8 environment variables must never panic build.rs.
            continue;
        };
        if is_watched_flag_env_key_for(k, &suffixes) {
            println!("cargo:rerun-if-env-changed={}", k);
            let v = v_os
                .to_str()
                .unwrap_or_else(|| panic!("{} contains non-UTF-8 bytes", k));
            let is_cl = matches!(k, "CL" | "_CL_");
            let scrubbed = scrub_ambient_flags_with_mode(v, shell_escaped, is_cl)
                .unwrap_or_else(|e| panic!("invalid compiler flags in {}: {}", k, e));
            flag_updates.push((k.to_string(), scrubbed));
        } else if is_watched_compiler_env_key_for(k, &suffixes) {
            println!("cargo:rerun-if-env-changed={}", k);
            let v = v_os
                .to_str()
                .unwrap_or_else(|| panic!("{} contains non-UTF-8 bytes", k));
            let scrubbed = sanitize_compiler_launcher(v)
                .unwrap_or_else(|e| panic!("invalid compiler setting in {}: {}", k, e));
            compiler_updates.push((k.to_string(), scrubbed));
        }
    }

    for (k, v) in flag_updates {
        env::set_var(&k, v);
    }
    for (k, v) in compiler_updates {
        if v.is_empty() {
            env::remove_var(&k);
        } else {
            env::set_var(&k, v);
        }
    }
    shell_escaped
}

fn emit_rerun_for_headers(dir: &Path) {
    if !dir.is_dir() {
        return;
    }
    println!("cargo:rerun-if-changed={}", dir.display());
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            emit_rerun_for_headers(&p);
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            if matches!(ext, "h" | "hpp" | "inc" | "inl") {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }
}

fn main() {
    let shell_escaped = sanitize_ambient_env_flags();
    println!("cargo:rerun-if-env-changed=LYNX_SRC_DIR");

    let root = find_lynx_root();
    emit_rerun_for_headers(&root.join("include"));
    emit_rerun_for_headers(&root.join("src"));

    let sources = parse_lynx_sources(&root);
    for files in sources.values() {
        for rel in files {
            println!("cargo:rerun-if-changed={}", root.join(rel).display());
        }
    }

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let is_msvc = target_env == "msvc";

    let probe_compiler = base_cpp_build(&root, is_msvc, shell_escaped).get_compiler();
    let is_gnu = probe_compiler.is_like_gnu() && !probe_compiler.is_like_clang();
    let is_clang = probe_compiler.is_like_clang();

    let is_clang_cl = is_msvc && is_clang;
    let is_native_msvc = is_msvc && !is_clang;
    let wrap_clang = |flags: &[&str]| -> Vec<String> {
        if is_clang_cl {
            flags.iter().map(|f| format!("/clang:{}", f)).collect()
        } else {
            flags.iter().map(|f| (*f).to_string()).collect()
        }
    };
    fn as_refs(v: &[String]) -> Vec<&str> { v.iter().map(String::as_str).collect() }

    let x86_baseline: Vec<String> = if !is_native_msvc && target_arch == "x86_64" {
        let mut cands = vec![
            "-march=x86-64", "-mtune=generic",
            "-mno-mmx", "-mno-sse", "-mno-sse2", "-mno-sse3", "-mno-ssse3",
            "-mno-sse4.1", "-mno-sse4.2", "-mno-pclmul", "-mno-vpclmulqdq",
            "-mno-aes", "-mno-vaes", "-mno-sha", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
            "-mno-avx", "-mno-avx2", "-mno-avx512f", "-mno-avx512vl", "-mno-avx512bw",
            "-mno-avx512dq", "-mno-avx512cd", "-mno-avx512vbmi", "-mno-avx512vbmi2",
            "-mno-gfni", "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
            "-mno-popcnt", "-mno-fma", "-mno-f16c", "-mno-cx16",
        ];
        if is_gnu {
            cands.push("-mno-sse2avx");
        }
        let wrapped = wrap_clang(&cands);
        probe_supported(&root, is_msvc, shell_escaped, &as_refs(&wrapped))
    } else {
        Vec::new()
    };

    let no_vec_flags: Vec<String> = if !is_native_msvc {
        if is_gnu {
            probe_supported(&root, is_msvc, shell_escaped, &["-fno-tree-vectorize", "-fno-tree-slp-vectorize"])
        } else if is_clang {
            let wrapped = wrap_clang(&["-fno-vectorize", "-fno-slp-vectorize"]);
            probe_supported(&root, is_msvc, shell_escaped, &as_refs(&wrapped))
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let arm64_baseline: Vec<String> = if !is_native_msvc && target_arch == "aarch64" {
        let wrapped = wrap_clang(&["-mcpu=generic", "-march=armv8-a+nosve", "-mgeneral-regs-only"]);
        probe_supported(&root, is_msvc, shell_escaped, &as_refs(&wrapped))
    } else {
        Vec::new()
    };

    let arm64_neon: Vec<String> = if !is_native_msvc && target_arch == "aarch64" {
        let wrapped = wrap_clang(&["-mcpu=generic", "-march=armv8-a+simd+nosve+nosha3+nocrypto"]);
        probe_supported(&root, is_msvc, shell_escaped, &as_refs(&wrapped))
    } else {
        Vec::new()
    };

    let wasm_baseline: Vec<String> = if !is_msvc && target_arch == "wasm32" {
        probe_supported(
            &root,
            is_msvc,
            shell_escaped,
            &["-mno-simd128", "-mno-relaxed-simd"],
        )
    } else {
        Vec::new()
    };

    struct SimdTier {
        tier_key: &'static str,
        lib_name: &'static str,
        macro_name: &'static str,
        required_flags: Vec<String>,
        extra_flags: Vec<String>,
        probe_snippet: Option<&'static str>,
    }

    let mut active_tiers: Vec<SimdTier> = Vec::new();
    if target_arch == "x86_64" {
        let candidates: Vec<SimdTier> = if is_native_msvc {
            vec![
                SimdTier {
                    tier_key: "X86_SHANI",
                    lib_name: "lynx_isa_x86_shani",
                    macro_name: "LYNX_HAS_X86_SHANI",
                    required_flags: Vec::new(),
                    extra_flags: Vec::new(),
                    probe_snippet: Some("#include <immintrin.h>
int f(){__m128i z=_mm_setzero_si128();return _mm_cvtsi128_si32(_mm_sha256rnds2_epu32(z,z,z));}
"),
                },
                SimdTier {
                    tier_key: "SSSE3",
                    lib_name: "lynx_isa_ssse3",
                    macro_name: "LYNX_HAS_SSSE3_KERNELS",
                    required_flags: Vec::new(),
                    extra_flags: Vec::new(),
                    probe_snippet: Some("#include <tmmintrin.h>
int f(){__m128i z=_mm_setzero_si128();return _mm_cvtsi128_si32(_mm_shuffle_epi8(z,z));}
"),
                },
                SimdTier {
                    tier_key: "AVX2",
                    lib_name: "lynx_isa_avx2",
                    macro_name: "LYNX_HAS_AVX2_KERNELS",
                    required_flags: vec!["/arch:AVX2".into()],
                    extra_flags: vec!["/arch:AVX2".into()],
                    probe_snippet: None,
                },
                SimdTier {
                    tier_key: "AVX2_GFNI",
                    lib_name: "lynx_isa_avx2_gfni",
                    macro_name: "LYNX_HAS_AVX2_GFNI_KERNELS",
                    required_flags: vec!["/arch:AVX2".into()],
                    extra_flags: vec!["/arch:AVX2".into()],
                    probe_snippet: Some("#include <immintrin.h>
int f(){__m256i z=_mm256_setzero_si256();__m256i r=_mm256_gf2p8affine_epi64_epi8(z,z,0);return _mm256_extract_epi32(r,0);}
"),
                },
                SimdTier {
                    tier_key: "AVX512",
                    lib_name: "lynx_isa_avx512",
                    macro_name: "LYNX_HAS_AVX512_KERNELS",
                    required_flags: vec!["/arch:AVX512".into()],
                    extra_flags: vec!["/arch:AVX512".into()],
                    probe_snippet: None,
                },
                SimdTier {
                    tier_key: "AVX512_GFNI",
                    lib_name: "lynx_isa_avx512_gfni",
                    macro_name: "LYNX_HAS_AVX512_GFNI_KERNELS",
                    required_flags: vec!["/arch:AVX512".into()],
                    extra_flags: vec!["/arch:AVX512".into()],
                    probe_snippet: Some("#include <immintrin.h>
int f(){__m512i z=_mm512_setzero_si512();__m512i r=_mm512_gf2p8affine_epi64_epi8(z,z,0);return _mm_cvtsi128_si32(_mm512_castsi512_si128(r));}
"),
                },
            ]
        } else {
            vec![
                SimdTier {
                    tier_key: "X86_SHANI",
                    lib_name: "lynx_isa_x86_shani",
                    macro_name: "LYNX_HAS_X86_SHANI",
                    required_flags: wrap_clang(&["-msse3", "-mssse3", "-msha"]),
                    extra_flags: wrap_clang(&[
                        "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3", "-msha",
                        "-mno-sse4.1", "-mno-sse4.2", "-mno-pclmul", "-mno-vpclmulqdq",
                        "-mno-aes", "-mno-vaes", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
                        "-mno-avx", "-mno-avx2", "-mno-avx512f", "-mno-avx512vl",
                        "-mno-avx512bw", "-mno-avx512dq", "-mno-avx512cd",
                        "-mno-avx512vbmi", "-mno-avx512vbmi2", "-mno-gfni",
                        "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
                        "-mno-popcnt", "-mno-fma", "-mno-f16c", "-mno-cx16",
                    ]),
                    probe_snippet: None,
                },
                SimdTier {
                    tier_key: "SSSE3",
                    lib_name: "lynx_isa_ssse3",
                    macro_name: "LYNX_HAS_SSSE3_KERNELS",
                    required_flags: wrap_clang(&["-msse3", "-mssse3"]),
                    extra_flags: wrap_clang(&[
                        "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3",
                        "-mno-sse4.1", "-mno-sse4.2", "-mno-pclmul", "-mno-vpclmulqdq",
                        "-mno-aes", "-mno-vaes", "-mno-sha", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
                        "-mno-avx", "-mno-avx2", "-mno-avx512f", "-mno-avx512vl",
                        "-mno-avx512bw", "-mno-avx512dq", "-mno-avx512cd",
                        "-mno-avx512vbmi", "-mno-avx512vbmi2", "-mno-gfni",
                        "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
                        "-mno-popcnt", "-mno-fma", "-mno-f16c", "-mno-cx16",
                    ]),
                    probe_snippet: None,
                },
                SimdTier {
                    tier_key: "AVX2",
                    lib_name: "lynx_isa_avx2",
                    macro_name: "LYNX_HAS_AVX2_KERNELS",
                    required_flags: wrap_clang(&["-mavx", "-mavx2"]),
                    extra_flags: wrap_clang(&[
                        "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3",
                        "-msse4.1", "-msse4.2", "-mavx", "-mavx2",
                        "-mno-pclmul", "-mno-vpclmulqdq", "-mno-aes", "-mno-vaes", "-mno-sha",
                        "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
                        "-mno-avx512f", "-mno-avx512vl", "-mno-avx512bw", "-mno-avx512dq",
                        "-mno-avx512cd", "-mno-avx512vbmi", "-mno-avx512vbmi2", "-mno-gfni",
                        "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
                        "-mno-popcnt", "-mno-fma", "-mno-f16c", "-mno-cx16",
                    ]),
                    probe_snippet: None,
                },
                SimdTier {
                    tier_key: "AVX2_GFNI",
                    lib_name: "lynx_isa_avx2_gfni",
                    macro_name: "LYNX_HAS_AVX2_GFNI_KERNELS",
                    required_flags: wrap_clang(&["-mavx2", "-mgfni", "-mpclmul"]),
                    extra_flags: wrap_clang(&[
                        "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3",
                        "-msse4.1", "-msse4.2", "-mavx", "-mavx2", "-mgfni", "-mpclmul",
                        "-mno-vpclmulqdq", "-mno-aes", "-mno-vaes", "-mno-sha",
                        "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
                        "-mno-avx512f", "-mno-avx512vl", "-mno-avx512bw", "-mno-avx512dq",
                        "-mno-avx512cd", "-mno-avx512vbmi", "-mno-avx512vbmi2",
                        "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
                        "-mno-popcnt", "-mno-fma", "-mno-f16c", "-mno-cx16",
                    ]),
                    probe_snippet: None,
                },
                SimdTier {
                    tier_key: "AVX512",
                    lib_name: "lynx_isa_avx512",
                    macro_name: "LYNX_HAS_AVX512_KERNELS",
                    required_flags: wrap_clang(&["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq"]),
                    extra_flags: wrap_clang(&[
                        "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3",
                        "-msse4.1", "-msse4.2", "-mavx", "-mavx2",
                        "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq",
                        "-mno-avx512cd", "-mno-avx512vbmi", "-mno-avx512vbmi2",
                        "-mno-avx512vnni", "-mno-avx512ifma", "-mno-avx512bitalg", "-mno-avx512vpopcntdq",
                        "-mno-gfni", "-mno-pclmul", "-mno-vpclmulqdq",
                        "-mno-aes", "-mno-vaes", "-mno-sha", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
                        "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
                        "-mno-popcnt", "-mno-cx16",
                    ]),
                    probe_snippet: None,
                },
                SimdTier {
                    tier_key: "AVX512_GFNI",
                    lib_name: "lynx_isa_avx512_gfni",
                    macro_name: "LYNX_HAS_AVX512_GFNI_KERNELS",
                    required_flags: wrap_clang(&[
                        "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq",
                        "-mgfni", "-mpclmul", "-mvpclmulqdq",
                    ]),
                    extra_flags: wrap_clang(&[
                        "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3",
                        "-msse4.1", "-msse4.2", "-mavx", "-mavx2",
                        "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq",
                        "-mgfni", "-mpclmul", "-mvpclmulqdq",
                        "-mno-avx512cd", "-mno-avx512vbmi", "-mno-avx512vbmi2",
                        "-mno-avx512vnni", "-mno-avx512ifma", "-mno-avx512bitalg", "-mno-avx512vpopcntdq",
                        "-mno-aes", "-mno-vaes", "-mno-sha", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
                        "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
                        "-mno-popcnt", "-mno-cx16",
                    ]),
                    probe_snippet: None,
                },
            ]
        };

        for tier in candidates {
            let req_refs = as_refs(&tier.required_flags);
            let flags_ok = all_flags_supported(&root, is_msvc, shell_escaped, &req_refs);
            let snippet_ok = tier
                .probe_snippet
                .map(|code| can_compile_snippet(&root, is_msvc, shell_escaped, &req_refs, code))
                .unwrap_or(true);
            if sources.contains_key(tier.tier_key) && flags_ok && snippet_ok {
                active_tiers.push(tier);
            }
        }
    } else if target_arch == "aarch64" && sources.contains_key("NEON") {
        active_tiers.push(SimdTier {
            tier_key: "NEON",
            lib_name: "lynx_isa_neon",
            macro_name: "LYNX_HAS_NEON_KERNELS",
            required_flags: Vec::new(),
            extra_flags: if is_native_msvc {
                Vec::new()
            } else {
                wrap_clang(&["-mcpu=generic", "-march=armv8-a+simd+nosve+nosha3+nocrypto"])
            },
            probe_snippet: None,
        });
        let arm_opt_tiers = if is_native_msvc {
            vec![
                SimdTier {
                    tier_key: "ARM_PMULL",
                    lib_name: "lynx_isa_arm_pmull",
                    macro_name: "LYNX_HAS_ARM_PMULL",
                    required_flags: Vec::new(),
                    extra_flags: Vec::new(),
                    probe_snippet: Some("#include <arm_neon.h>
int f(){poly64_t a=1,b=3;uint64x2_t r=vreinterpretq_u64_p128(vmull_p64(a,b));return (int)vgetq_lane_u64(r,0);}
"),
                },
                SimdTier {
                    tier_key: "ARM_SHA2",
                    lib_name: "lynx_isa_arm_sha2",
                    macro_name: "LYNX_HAS_ARM_SHA2",
                    required_flags: Vec::new(),
                    extra_flags: Vec::new(),
                    probe_snippet: Some("#include <arm_neon.h>
int f(){uint32x4_t z=vdupq_n_u32(0);return (int)vgetq_lane_u32(vsha256hq_u32(z,z,z),0);}
"),
                },
                SimdTier {
                    tier_key: "ARM_SHA3",
                    lib_name: "lynx_isa_arm_sha3",
                    macro_name: "LYNX_HAS_ARM_SHA3",
                    required_flags: Vec::new(),
                    extra_flags: Vec::new(),
                    probe_snippet: Some("#include <arm_neon.h>
int f(){uint8x16_t z=vdupq_n_u8(0);return (int)vgetq_lane_u8(veor3q_u8(z,z,z),0);}
"),
                },
            ]
        } else {
            vec![
                SimdTier {
                    tier_key: "ARM_PMULL",
                    lib_name: "lynx_isa_arm_pmull",
                    macro_name: "LYNX_HAS_ARM_PMULL",
                    required_flags: wrap_clang(&["-mcpu=generic", "-march=armv8-a+simd+crypto+nosha3+nosve"]),
                    extra_flags: wrap_clang(&["-mcpu=generic", "-march=armv8-a+simd+crypto+nosha3+nosve"]),
                    probe_snippet: None,
                },
                SimdTier {
                    tier_key: "ARM_SHA2",
                    lib_name: "lynx_isa_arm_sha2",
                    macro_name: "LYNX_HAS_ARM_SHA2",
                    required_flags: wrap_clang(&["-mcpu=generic", "-march=armv8-a+sha2"]),
                    extra_flags: wrap_clang(&["-mcpu=generic", "-march=armv8-a+sha2"]),
                    probe_snippet: None,
                },
                SimdTier {
                    tier_key: "ARM_SHA3",
                    lib_name: "lynx_isa_arm_sha3",
                    macro_name: "LYNX_HAS_ARM_SHA3",
                    required_flags: wrap_clang(&["-mcpu=generic", "-march=armv8-a+sha3"]),
                    extra_flags: wrap_clang(&["-mcpu=generic", "-march=armv8-a+sha3"]),
                    probe_snippet: None,
                },
            ]
        };
        for tier in arm_opt_tiers {
            let req_refs = as_refs(&tier.required_flags);
            let flags_ok = all_flags_supported(&root, is_msvc, shell_escaped, &req_refs);
            let snippet_ok = tier
                .probe_snippet
                .map(|code| can_compile_snippet(&root, is_msvc, shell_escaped, &req_refs, code))
                .unwrap_or(true);
            if sources.contains_key(tier.tier_key) && flags_ok && snippet_ok {
                active_tiers.push(tier);
            }
        }
    } else if !is_msvc && target_arch == "wasm32" && sources.contains_key("WASM_SIMD128") {
        let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        let has_simd128 = target_features.split(',').any(|f| f.trim() == "simd128");
        let wasm_tier = SimdTier {
            tier_key: "WASM_SIMD128",
            lib_name: "lynx_isa_wasm_simd128",
            macro_name: "LYNX_HAS_WASM_SIMD128_KERNELS",
            required_flags: vec!["-msimd128".into()],
            extra_flags: vec!["-msimd128".into(), "-mno-relaxed-simd".into()],
            probe_snippet: None,
        };
        let wasm_req = as_refs(&wasm_tier.required_flags);
        if has_simd128
            && all_flags_supported(&root, is_msvc, shell_escaped, &wasm_req)
        {
            active_tiers.push(wasm_tier);
        }
    }

    let apply_active_macros = |b: &mut cc::Build| {
        for tier in &active_tiers {
            b.define(tier.macro_name, "1");
        }
    };

    // 1. Baseline core TUs first so GNU ld resolves their calls into SIMD & scalar archives.
    if let Some(files) = sources.get("BASELINE") {
        let mut b = base_cpp_build(&root, is_msvc, shell_escaped);
        apply_active_macros(&mut b);
        for f in &x86_baseline {
            b.flag(f);
        }
        for f in &arm64_baseline {
            b.flag(f);
        }
        for f in &wasm_baseline {
            b.flag(f);
        }
        for rel in files {
            b.file(root.join(rel));
        }
        b.compile("lynx_baseline");
    }

    // 2. Each SIMD ISA tier in its own strictly isolated archive.
    for tier in &active_tiers {
        let Some(files) = sources.get(tier.tier_key) else {
            continue;
        };
        let mut b = base_cpp_build(&root, is_msvc, shell_escaped);
        apply_active_macros(&mut b);
        if tier.tier_key == "NEON" {
            for f in &arm64_neon {
                b.flag(f);
            }
        } else {
            let extra_refs = as_refs(&tier.extra_flags);
            for f in probe_supported(&root, is_msvc, shell_escaped, &extra_refs) {
                b.flag(&f);
            }
            if matches!(tier.tier_key, "SSSE3" | "X86_SHANI") && is_gnu {
                b.flag_if_supported("-mno-sse2avx");
            }
        }
        for rel in files {
            b.file(root.join(rel));
        }
        b.compile(tier.lib_name);
    }

    // 3. Scalar fallback TUs last so both baseline and any SIMD tail fallback resolve cleanly.
    if let Some(files) = sources.get("SCALAR") {
        let mut b = base_cpp_build(&root, is_msvc, shell_escaped);
        apply_active_macros(&mut b);
        for f in &x86_baseline {
            b.flag(f);
        }
        for f in &arm64_baseline {
            b.flag(f);
        }
        for f in &wasm_baseline {
            b.flag(f);
        }
        for f in &no_vec_flags {
            b.flag(f);
        }
        for rel in files {
            b.file(root.join(rel));
        }
        b.compile("lynx_scalar");
    }
}
