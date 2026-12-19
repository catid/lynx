#[path = "../env_flag_guard.rs"]
mod env_flag_guard;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn which_any(cands: &[&str]) -> Option<String> {
    for &c in cands {
        if let Ok(st) = Command::new(c).arg("--version").output() {
            if st.status.success() {
                return Some(c.to_string());
            }
        }
    }
    None
}

fn arm64_line_is_decoded_insn(trimmed: &str) -> Option<&str> {
    if trimmed.ends_with(':') {
        return None;
    }
    let (lhs_raw, rhs) = trimmed.split_once(':')?;
    let lhs = lhs_raw.trim();
    if lhs.is_empty() || !lhs.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let rest = rhs.trim_start();
    // Require genuine hex instruction encoding before mnemonic:
    // either 8 contiguous hex digits (`d65f03c0 \t ret`) or 4 space-separated byte pairs.
    let bytes = rest.as_bytes();
    if bytes.len() >= 9
        && bytes[..8].iter().all(|b| b.is_ascii_hexdigit())
        && bytes[8].is_ascii_whitespace()
    {
        return Some(rest[8..].trim_start());
    }
    if bytes.len() >= 12
        && bytes[0].is_ascii_hexdigit()
        && bytes[1].is_ascii_hexdigit()
        && bytes[2] == b' '
        && bytes[3].is_ascii_hexdigit()
        && bytes[4].is_ascii_hexdigit()
        && bytes[5] == b' '
        && bytes[6].is_ascii_hexdigit()
        && bytes[7].is_ascii_hexdigit()
        && bytes[8] == b' '
        && bytes[9].is_ascii_hexdigit()
        && bytes[10].is_ascii_hexdigit()
        && bytes[11].is_ascii_whitespace()
    {
        return Some(rest[11..].trim_start());
    }
    None
}

fn is_arm64_simd_or_fp_reg_token(tok: &str) -> bool {
    if matches!(tok, "fpcr" | "fpsr" | "ffr" | "zt0") || tok.starts_with("za") {
        return true;
    }
    let base = tok.split('.').next().unwrap_or(tok);
    let mut chars = base.chars();
    let Some(prefix) = chars.next() else {
        return false;
    };
    let num_str = chars.as_str();
    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Ok(idx) = num_str.parse::<u32>() else {
        return false;
    };
    match prefix {
        'q' | 'v' | 'd' | 's' | 'h' | 'b' | 'z' => idx <= 31,
        'p' => idx <= 15,
        _ => false,
    }
}

fn arm64_insn_has_forbidden_baseline_feature(insn_body: &str) -> bool {
    let no_comment = insn_body
        .split("//")
        .next()
        .unwrap_or(insn_body)
        .split('<')
        .next()
        .unwrap_or(insn_body)
        .trim();
    let mut parts = no_comment.split_whitespace();
    let Some(mnem_raw) = parts.next() else {
        return false;
    };
    let mnem = mnem_raw.to_ascii_lowercase();
    let ops_raw = no_comment[mnem_raw.len()..].trim().to_ascii_lowercase();
    if mnem.starts_with("eor3")
        || mnem.starts_with("bcax")
        || mnem.starts_with("rax1")
        || mnem.starts_with("xar")
        || mnem.starts_with("sha1")
        || mnem.starts_with("sha256")
        || mnem.starts_with("sha512")
    {
        return true;
    }
    // Strip PC-relative hex target operand on branch/adr instructions so hex addresses
    // like `b14` or `d10` are not mistaken for register names.
    if matches!(mnem.as_str(), "b" | "bl") || mnem.starts_with("b.") {
        return false;
    }
    let ops_to_scan = if matches!(
        mnem.as_str(),
        "cbz" | "cbnz" | "tbz" | "tbnz" | "adr" | "adrp"
    ) {
        ops_raw
            .rsplit_once(',')
            .map_or(ops_raw.as_str(), |(head, _)| head)
    } else {
        ops_raw.as_str()
    };

    for tok in ops_to_scan.split(|c: char| !c.is_ascii_alphanumeric() && c != '.') {
        if !tok.is_empty() && is_arm64_simd_or_fp_reg_token(tok) {
            return true;
        }
    }
    false
}

#[test]
fn scrubs_override_compiler_and_assembler_flags_in_both_modes() {
    let mixed = concat!(
        "-DLYNX_SAFE=1 -O2 -g -m64 -mcmodel=small -mgeneral-regs-only ",
        "-I -mtune -mavx2 ",
        "-Xclang -target-feature -Xclang +sha3 ",
        "-Xclang=-target-feature -Xclang=+sha3 ",
        "-Xclang -target-cpu -Xclang apple-m3 ",
        "--machine=avx2 --machine avx512f ",
        "-Wa,-msse2avx -Wa,-march=armv8.4-a+sha3 ",
        "-Wp,-D__AVX512F__ -Wl,-flto ",
        "-Xassembler -msse2avx -mllvm -x86-use-base-pointer ",
        "-mfma4 -msse4.2 -mavx512cd -mavx512vbmi -msha -maes ",
        "@/tmp/custom_flags.rsp ",
        "/clang:-mavx512f /GL /LTCG /arch:AVX512 /EHsc /GR /link /fp:fast /FA ",
        "-clang:-mavx512vbmi -clang:-Xclang +sha3 -GL -LTCG -arch:AVX2 -EHsc -GR -link -fp:fast -FA ",
        "\"-flto=thin\" \"-march=native\" '-Xclang' '+eor3' '-Wa,-mcpu=apple-m3'"
    );
    let expected = vec!["-DLYNX_SAFE=1", "-O2", "-g", "-m64", "-mcmodel=small", "-I"];

    let scrubbed_sh = env_flag_guard::scrub_ambient_flags_with_mode(mixed, true, false)
        .expect("shell-escaped scrub");
    let decoded_sh = env_flag_guard::tokenize_shlex_strict(&scrubbed_sh).expect("shlex re-decode");
    assert_eq!(decoded_sh, expected);

    let scrubbed_raw = env_flag_guard::scrub_ambient_flags_with_mode(mixed, false, false)
        .expect("raw-mode scrub");
    let decoded_raw: Vec<&str> = scrubbed_raw.split_ascii_whitespace().collect();
    assert_eq!(decoded_raw, expected);
}

#[test]
fn preserves_shell_escape_mode_invariance_and_blocks_backslash_reinterpretation() {
    assert!(!env_flag_guard::is_cc_shell_escaped(None));
    assert!(!env_flag_guard::is_cc_shell_escaped(Some("")));
    assert!(!env_flag_guard::is_cc_shell_escaped(Some("0")));
    assert!(!env_flag_guard::is_cc_shell_escaped(Some("false")));
    assert!(!env_flag_guard::is_cc_shell_escaped(Some("no")));
    assert!(env_flag_guard::is_cc_shell_escaped(Some("none")));
    assert!(env_flag_guard::is_cc_shell_escaped(Some("1")));
    assert!(env_flag_guard::is_cc_shell_escaped(Some("true")));

    // When CC_SHELL_ESCAPED_FLAGS is "none" (which cc-rs treats as true), quoted SIMD
    // overrides must be parsed in shell-escaped mode and stripped.
    let none_mode = env_flag_guard::is_cc_shell_escaped(Some("none"));
    let scrubbed_none = env_flag_guard::scrub_ambient_flags_with_mode(
        "\"-mavx512vbmi\" -arch:AVX2 -clang:-mavx512vbmi -DKEEP",
        none_mode,
        false,
    )
    .expect("scrub under shell-escaped none value");
    assert_eq!(
        env_flag_guard::tokenize_shlex_strict(&scrubbed_none).unwrap(),
        vec!["-DKEEP"]
    );

    // Mode A: CC_SHELL_ESCAPED_FLAGS unset/false -> raw whitespace split, never enables shlex!
    // In raw mode, `\-flto` and `\@flags.rsp` start with `\` and are dropped rather than
    // ever turning on global shell unescaping that would convert them into `-flto` and `@flags.rsp`.
    let cpp_raw = env_flag_guard::scrub_ambient_flags_with_mode("\"-I/a b\"", false, false)
        .expect("raw cppflags");
    assert_eq!(cpp_raw, "\"-I/a b\"");
    let cxx_raw =
        env_flag_guard::scrub_ambient_flags_with_mode("\\-flto \\@flags.rsp -O2", false, false)
            .expect("raw cxxflags");
    assert_eq!(cxx_raw, "-O2");

    // Mode B: CC_SHELL_ESCAPED_FLAGS enabled -> shlex tokenizes `\-flto` as `-flto` (dropped),
    // `\@flags.rsp` as `@flags.rsp` (dropped), and every retained token is single-quoted.
    let cpp_sh = env_flag_guard::scrub_ambient_flags_with_mode("\"-I/a b\"", true, false)
        .expect("shlex cppflags");
    assert_eq!(cpp_sh, "'-I/a b'");
    assert_eq!(
        env_flag_guard::tokenize_shlex_strict(&cpp_sh).unwrap(),
        vec!["-I/a b"]
    );

    let cxx_sh = env_flag_guard::scrub_ambient_flags_with_mode(
        "\\-flto \\@flags.rsp '-DNAME=O'\\''Reilly' -DPATH=\\literal -O2",
        true,
        false,
    )
    .expect("shlex cxxflags");
    assert_eq!(
        env_flag_guard::tokenize_shlex_strict(&cxx_sh).unwrap(),
        vec!["-DNAME=O'Reilly", "-DPATH=literal", "-O2"]
    );

    // Reject control characters (\r, \n, \0) and MSVC CL/_CL_ '#' separator fail-closed.
    assert!(env_flag_guard::scrub_ambient_flags_with_mode("-O2\r#-mavx2", true, false).is_err());
    assert!(env_flag_guard::scrub_ambient_flags_with_mode("-O2\n-mavx2", false, false).is_err());
    assert!(env_flag_guard::scrub_ambient_flags_with_mode("-O2 -flto#thin", false, true).is_err());
}

#[test]
fn sanitizes_compiler_launcher_embedded_isa_flags() {
    assert_eq!(
        env_flag_guard::sanitize_compiler_launcher("g++ -mavx512vbmi -mavx512cd -flto").unwrap(),
        "g++"
    );
    assert_eq!(
        env_flag_guard::sanitize_compiler_launcher("ccache clang++-20 -march=znver5 -m64").unwrap(),
        "ccache clang++-20 -m64"
    );
    assert!(env_flag_guard::sanitize_compiler_launcher("-mavx512vbmi").is_err());

    // Live x86-64 compiler replay when g++ is available: sanitized CXX + AVX512_GFNI exclusions
    // must emit zero AVX-512 VBMI instructions (e.g. vpermi2b / vpermb).
    if cfg!(target_arch = "x86_64") {
        if let Some(gxx) = which_any(&["g++", "clang++-20", "clang++"]) {
            if let Some(objdump) = which_any(&["objdump", "llvm-objdump-20", "llvm-objdump"]) {
                let sanitized =
                    env_flag_guard::sanitize_compiler_launcher(&format!("{} -mavx512vbmi", gxx))
                        .expect("sanitize launcher");
                assert_eq!(sanitized, gxx);

                let tmp_dir =
                    std::env::temp_dir().join(format!("lynx_x86_vbmi_iso_{}", std::process::id()));
                let _ = fs::remove_dir_all(&tmp_dir);
                fs::create_dir_all(&tmp_dir).expect("create temp dir");
                let src = tmp_dir.join("vbmi_probe.cpp");
                let obj = tmp_dir.join("vbmi_probe.o");
                fs::write(
                    &src,
                    concat!(
                        "#include <cstdint>\n",
                        "extern \"C\" void lynx_vbmi_probe(uint8_t* __restrict out, ",
                        "const uint8_t* __restrict a, const uint8_t* __restrict b, ",
                        "const uint8_t* __restrict idx) noexcept {\n",
                        "    for (int i = 0; i < 64; ++i) {\n",
                        "        uint8_t k = idx[i] & 127u;\n",
                        "        out[i] = (k < 64u) ? a[k] : b[k - 64u];\n",
                        "    }\n",
                        "}\n",
                    ),
                )
                .expect("write vbmi probe");

                let st = Command::new(&sanitized)
                    .args([
                        "-std=c++20",
                        "-O3",
                        "-fno-exceptions",
                        "-fno-rtti",
                        "-fno-lto",
                        "-march=x86-64",
                        "-mtune=generic",
                        "-msse3",
                        "-mssse3",
                        "-msse4.1",
                        "-msse4.2",
                        "-mavx",
                        "-mavx2",
                        "-mavx512f",
                        "-mavx512bw",
                        "-mavx512vl",
                        "-mavx512dq",
                        "-mgfni",
                        "-mpclmul",
                        "-mvpclmulqdq",
                        "-mno-avx512cd",
                        "-mno-avx512vbmi",
                        "-mno-avx512vbmi2",
                        "-mno-avx512vnni",
                        "-mno-avx512ifma",
                        "-mno-avx512bitalg",
                        "-mno-avx512vpopcntdq",
                        "-c",
                    ])
                    .arg(&src)
                    .arg("-o")
                    .arg(&obj)
                    .output()
                    .expect("compile vbmi probe");
                assert!(
                    st.status.success(),
                    "vbmi probe compile failed: {}",
                    String::from_utf8_lossy(&st.stderr)
                );
                let dis = Command::new(&objdump)
                    .arg("-d")
                    .arg(&obj)
                    .output()
                    .expect("disassemble vbmi probe");
                assert!(dis.status.success());
                let text = String::from_utf8_lossy(&dis.stdout).to_ascii_lowercase();
                assert!(
                    !text.contains("vpermi2b")
                        && !text.contains("vpermt2b")
                        && !text.contains("vpermb"),
                    "unexpected VBMI instruction in AVX512_GFNI probe:\n{}",
                    text
                );
                let _ = fs::remove_dir_all(&tmp_dir);
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn unrelated_non_utf8_env_var_does_not_panic_env_iteration() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    if std::env::var_os("LYNX_TEST_NON_UTF8_CHILD").is_some() {
        for (k_os, v_os) in std::env::vars_os() {
            let Some(k) = k_os.to_str() else {
                continue;
            };
            if env_flag_guard::is_watched_flag_env_key(k) {
                let v = v_os.to_str().expect("watched flag UTF-8");
                let _ = env_flag_guard::scrub_ambient_flags_with_mode(v, false, false).unwrap();
            } else if env_flag_guard::is_watched_compiler_env_key(k) {
                let v = v_os.to_str().expect("watched compiler UTF-8");
                let _ = env_flag_guard::sanitize_compiler_launcher(v).unwrap();
            }
        }
        return;
    }

    let exe = std::env::current_exe().expect("current test binary");
    let non_utf8_val = OsString::from_vec(vec![0xff, 0xfe, b'x']);
    let non_utf8_key = OsString::from_vec(vec![b'U', b'N', b'R', b'E', b'L', 0xff]);
    let out = Command::new(exe)
        .arg("--exact")
        .arg("unrelated_non_utf8_env_var_does_not_panic_env_iteration")
        .arg("--nocapture")
        .env("LYNX_TEST_NON_UTF8_CHILD", "1")
        .env("TARGET", "x86_64-unknown-linux-gnu")
        .env("HOST", "x86_64-unknown-linux-gnu")
        .env("UNRELATED", &non_utf8_val)
        .env("CC_CUSTOM_NOTE", &non_utf8_val)
        .env("CXX_CUSTOM_NOTE", &non_utf8_val)
        .env("CFLAGS_CUSTOM_NOTE", &non_utf8_val)
        .env(&non_utf8_key, "1")
        .env("CXXFLAGS", "-O2 -mavx512vbmi -mgeneral-regs-only")
        .env("CXXFLAGS_x86_64_unknown_linux_gnu", "-O2 -arch:AVX2 -clang:-mavx512vbmi")
        .output()
        .expect("spawn child test with non-UTF-8 env");
    assert!(
        out.status.success(),
        "child panicked on unrelated non-UTF-8 env: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn arm64_baseline_tu_emits_zero_fp_simd_eor3_or_lto_across_all_32_registers() {
    // Self-check register detector across q1..q31, v1..v31, d/s/h/b/z/p and decoded-line filter.
    assert!(arm64_line_is_decoded_insn("baseline_probe.o:\tfile format elf64-littleaarch64").is_none());
    assert!(arm64_line_is_decoded_insn("0000000000000000 <lynx_arm64_env_probe>:").is_none());
    let body_q1 = arm64_line_is_decoded_insn("   4:\t3dc003e1 \tldr\tq1, [sp]").expect("decoded q1");
    assert!(arm64_insn_has_forbidden_baseline_feature(body_q1));
    let body_v17 =
        arm64_line_is_decoded_insn("   8:\t4e221e31 \teor\tv17.16b, v17.16b, v2.16b").expect("decoded v17");
    assert!(arm64_insn_has_forbidden_baseline_feature(body_v17));
    let body_d31 = arm64_line_is_decoded_insn("   c:\tf94003ff \tldr\td31, [sp]").expect("decoded d31");
    assert!(arm64_insn_has_forbidden_baseline_feature(body_d31));
    let body_br = arm64_line_is_decoded_insn("  10:\tb4000160 \tcbz\tx0, d10 <lbl>").expect("decoded cbz");
    assert!(!arm64_insn_has_forbidden_baseline_feature(body_br));

    let compiler_and_target: Option<(String, Vec<&str>)> =
        if let Some(gnu) = which_any(&["aarch64-linux-gnu-g++"]) {
            Some((gnu, vec![]))
        } else if let Some(cl) = which_any(&["clang++-20", "clang++-19", "clang++-18", "clang++"]) {
            Some((cl, vec!["--target=aarch64-linux-gnu"]))
        } else {
            None
        };
    let (cxx, extra_target) =
        compiler_and_target.expect("expected aarch64-linux-gnu-g++ or clang++ on test host");
    let objdump = which_any(&[
        "llvm-objdump-20",
        "llvm-objdump-19",
        "llvm-objdump-18",
        "llvm-objdump",
        "aarch64-linux-gnu-objdump",
    ])
    .expect("expected llvm-objdump or aarch64-linux-gnu-objdump on test host");

    let tmp_dir = std::env::temp_dir().join(format!("lynx_arm64_env_iso_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let src_path: PathBuf = tmp_dir.join("baseline_probe.cpp");
    let obj_path: PathBuf = tmp_dir.join("baseline_probe.o");

    fs::write(
        &src_path,
        concat!(
            "extern \"C\" void lynx_arm64_env_probe(",
            "unsigned char* __restrict dst, ",
            "const unsigned char* __restrict a, ",
            "const unsigned char* __restrict b, ",
            "const unsigned char* __restrict c, ",
            "unsigned long n) noexcept {\n",
            "    for (unsigned long i = 0; i < n; ++i) {\n",
            "        dst[i] = static_cast<unsigned char>(a[i] ^ b[i] ^ c[i]);\n",
            "    }\n",
            "}\n"
        ),
    )
    .expect("write probe cpp");

    let raw_env = concat!(
        "\"-flto=thin\" \"-march=armv8.4-a+sha3+crypto\" ",
        "-Xclang -target-feature -Xclang +sha3 ",
        "-Xclang=-target-feature -Xclang=+aes ",
        "-Wa,-march=armv8.4-a+sha3 --machine=armv8.4-a -ftree-vectorize -fvectorize -O3"
    );
    let scrubbed_str =
        env_flag_guard::scrub_ambient_flags_with_mode(raw_env, true, false).expect("scrub");
    let scrubbed = env_flag_guard::tokenize_shlex_strict(&scrubbed_str).expect("decode");
    assert_eq!(scrubbed, vec!["-O3"]);

    let mut cmd = Command::new(&cxx);
    for k in ["CCC_OVERRIDE_OPTIONS", "CCC_ADD_ARGS", "CL", "_CL_"] {
        cmd.env_remove(k);
    }
    for t in &extra_target {
        cmd.arg(t);
    }
    cmd.args([
        "-std=c++20",
        "-fno-exceptions",
        "-fno-rtti",
        "-fno-lto",
        "-march=armv8-a+nosve",
        "-mgeneral-regs-only",
        "-c",
    ])
    .arg(&src_path)
    .arg("-o")
    .arg(&obj_path);
    for f in &scrubbed {
        cmd.arg(f);
    }
    let out = cmd.output().expect("invoke arm64 compiler");
    assert!(
        out.status.success(),
        "arm64 baseline compile failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let mut dis_cmd = Command::new(&objdump);
    dis_cmd.arg("-d");
    if objdump.contains("llvm-objdump") {
        dis_cmd.args(["--mattr=+all", "--no-symbolic-operands"]);
    }
    dis_cmd.arg(&obj_path);
    let dis_out = dis_cmd.output().expect("invoke objdump");
    assert!(dis_out.status.success(), "objdump failed");
    let dis_text = String::from_utf8_lossy(&dis_out.stdout);

    let mut insn_cnt = 0usize;
    for line in dis_text.lines() {
        let trimmed = line.trim();
        let Some(insn_body) = arm64_line_is_decoded_insn(trimmed) else {
            continue;
        };
        insn_cnt += 1;
        assert!(
            !arm64_insn_has_forbidden_baseline_feature(insn_body),
            "forbidden FP/SIMD/SVE/SHA instruction leaked into ARM64 baseline TU: {}",
            trimmed
        );
    }
    assert!(
        insn_cnt >= 6,
        "expected >= 6 decoded ARM64 instructions, got {}",
        insn_cnt
    );
    let _ = fs::remove_dir_all(&tmp_dir);
}


#[test]
fn msvc_cl_hash_rejected_even_when_shell_escaped() {
    assert!(
        env_flag_guard::scrub_ambient_flags_with_mode("-O2 #define=1", true, true).is_err(),
        "CL/_CL_ '#' syntax must be rejected before shlex comment stripping"
    );
    assert!(
        env_flag_guard::scrub_ambient_flags_with_mode("-O2 -DNDEBUG", true, true).is_ok()
    );
}


#[test]
fn target_suffixed_env_keys_match_only_active_triples() {
    let sfx = env_flag_guard::cc_target_suffixes(
        Some("x86_64-unknown-linux-gnu"),
        Some("aarch64-apple-darwin"),
    );
    assert!(env_flag_guard::is_watched_compiler_env_key_for("CC", &sfx));
    assert!(env_flag_guard::is_watched_compiler_env_key_for("HOST_CXX", &sfx));
    assert!(env_flag_guard::is_watched_compiler_env_key_for("CC_x86_64-unknown-linux-gnu", &sfx));
    assert!(env_flag_guard::is_watched_compiler_env_key_for("CXX_x86_64_unknown_linux_gnu", &sfx));
    assert!(env_flag_guard::is_watched_compiler_env_key_for("CC_aarch64-apple-darwin", &sfx));
    assert!(!env_flag_guard::is_watched_compiler_env_key_for("CC_CUSTOM_NOTE", &sfx));
    assert!(!env_flag_guard::is_watched_compiler_env_key_for("CXX_BUILD_TAG", &sfx));

    assert!(env_flag_guard::is_watched_flag_env_key_for("CXXFLAGS", &sfx));
    assert!(env_flag_guard::is_watched_flag_env_key_for("CXXFLAGS_x86_64-unknown-linux-gnu", &sfx));
    assert!(env_flag_guard::is_watched_flag_env_key_for("CFLAGS_aarch64_apple_darwin", &sfx));
    assert!(!env_flag_guard::is_watched_flag_env_key_for("CFLAGS_CUSTOM_NOTE", &sfx));
}
