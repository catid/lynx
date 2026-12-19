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

#[test]
fn scrubs_all_adversarial_compiler_and_assembler_bypasses() {
    let hostile = concat!(
        "-DLYNX_SAFE=1 -O2 -g -m64 -mcmodel=small ",
        "-Xclang -target-feature -Xclang +sha3 ",
        "-Xclang=-target-feature -Xclang=+sha3 ",
        "-Xclang -target-cpu -Xclang apple-m3 ",
        "--machine=avx2 --machine avx512f ",
        "-Wa,-msse2avx -Wa,-march=armv8.4-a+sha3 ",
        "-Wp,-D__AVX512F__ -Wl,-flto ",
        "-Xassembler -msse2avx -mllvm -x86-use-base-pointer ",
        "-mfma4 -msse4.2 -mavx512cd -msha -maes ",
        "@/tmp/hostile_response_file.rsp ",
        "/clang:-mavx512f /GL /LTCG /arch:AVX512 /EHsc /GR ",
        "\"-flto=thin\" \"-march=native\" '-Xclang' '+eor3' '-Wa,-mcpu=apple-m3'"
    );
    let kept = env_flag_guard::scrub_ambient_flags(hostile);
    assert_eq!(
        kept,
        vec!["-DLYNX_SAFE=1", "-O2", "-g", "-m64", "-mcmodel=small"],
        "unexpected surviving flags: {:?}",
        kept
    );
    let (joined, needs_q) = env_flag_guard::format_scrubbed_flags(&kept);
    assert!(!needs_q);
    assert_eq!(joined, "-DLYNX_SAFE=1 -O2 -g -m64 -mcmodel=small");
}

#[test]
fn preserves_quoted_include_path_while_scrubbing_quoted_lto_and_isa() {
    let input = "\"-I/tmp/path with spaces/inc\" \"-flto=thin\" \"-march=znver5\" '-mfma4'";
    let kept = env_flag_guard::scrub_ambient_flags(input);
    assert_eq!(kept, vec!["-I/tmp/path with spaces/inc"]);
    let (formatted, needs_q) = env_flag_guard::format_scrubbed_flags(&kept);
    assert!(needs_q);
    assert_eq!(formatted, "\"-I/tmp/path with spaces/inc\"");
}

#[test]
fn real_arm64_baseline_tu_emits_zero_fp_simd_eor3_or_lto_under_hostile_flags() {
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

    let hostile_env = concat!(
        "\"-flto=thin\" \"-march=armv8.4-a+sha3+crypto\" ",
        "-Xclang -target-feature -Xclang +sha3 ",
        "-Xclang=-target-feature -Xclang=+aes ",
        "-Wa,-march=armv8.4-a+sha3 --machine=armv8.4-a -ftree-vectorize -fvectorize -O3"
    );
    let scrubbed = env_flag_guard::scrub_ambient_flags(hostile_env);
    assert_eq!(scrubbed, vec!["-O3"]);

    let mut cmd = Command::new(&cxx);
    for t in &extra_target {
        cmd.arg(t);
    }
    cmd.args([
        "-std=c++20",
        "-fno-exceptions",
        "-fno-rtti",
        "-fno-lto",
        "-march=armv8-a",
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
        if !trimmed.contains(':') || trimmed.ends_with(':') {
            continue;
        }
        let after_colon = trimmed.split_once(':').map_or("", |(_, r)| r).trim();
        if after_colon.is_empty() {
            continue;
        }
        insn_cnt += 1;
        let lower = after_colon.to_ascii_lowercase();
        assert!(
            !lower.contains("eor3")
                && !lower.contains("bcax")
                && !lower.contains("sha256")
                && !lower.contains("v0.")
                && !lower.contains("q0"),
            "forbidden SIMD/SHA3 instruction leaked into ARM64 baseline TU: {}",
            trimmed
        );
    }
    assert!(insn_cnt >= 6, "expected >= 6 decoded ARM64 instructions, got {}", insn_cnt);
    let _ = fs::remove_dir_all(&tmp_dir);
}
