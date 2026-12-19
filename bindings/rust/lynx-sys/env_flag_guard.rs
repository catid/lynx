// Shared ambient compiler-flag and launcher scrubber for lynx-sys.
//
// Mirrors cc 1.15.0's exact CC_SHELL_ESCAPED_FLAGS detection and shlex 2.0.1
// byte tokenization without mutating CC_SHELL_ESCAPED_FLAGS, single-quoting
// every retained token in shell-escaped mode so cc-rs decodes the exact
// validated token stream with zero backslash or response-file reinterpretation.

use std::ffi::OsStr;

pub fn is_cc_shell_escaped_os(val: Option<&OsStr>) -> bool {
    match val {
        None => false,
        Some(v) => !v.is_empty() && v != "0" && v != "false" && v != "no",
    }
}

pub fn is_cc_shell_escaped(val: Option<&str>) -> bool {
    is_cc_shell_escaped_os(val.map(OsStr::new))
}

pub fn has_disallowed_control_chars(val: &str) -> bool {
    val.bytes().any(|b| matches!(b, b'\0' | b'\r' | b'\n'))
}

pub fn tokenize_raw_flags(val: &str) -> Result<Vec<String>, &'static str> {
    if has_disallowed_control_chars(val) {
        return Err("control character in compiler flag environment variable");
    }
    Ok(val.split_ascii_whitespace().map(str::to_string).collect())
}

/// Exact shlex 2.0.1 byte tokenizer (rejecting control characters, dangling
/// escapes, and unclosed quotes fail-closed).
pub fn tokenize_shlex_strict(val: &str) -> Result<Vec<String>, &'static str> {
    if has_disallowed_control_chars(val) {
        return Err("control character in shell-escaped compiler flag environment variable");
    }
    let bytes = val.as_bytes();
    let mut out: Vec<String> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut in_word = false;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        i += 1;
        match b {
            b' ' | b'\t' => {
                if in_word {
                    let s = String::from_utf8(std::mem::take(&mut cur))
                        .map_err(|_| "invalid UTF-8 in shell-escaped token")?;
                    out.push(s);
                    in_word = false;
                }
            }
            b'#' if !in_word => {
                // shlex comment until newline/EOF (newlines already rejected above).
                break;
            }
            b'\\' => {
                if i >= bytes.len() {
                    return Err("dangling backslash in shell-escaped compiler flags");
                }
                in_word = true;
                cur.push(bytes[i]);
                i += 1;
            }
            b'\'' => {
                in_word = true;
                let mut closed = false;
                while i < bytes.len() {
                    let sb = bytes[i];
                    i += 1;
                    if sb == b'\'' {
                        closed = true;
                        break;
                    }
                    cur.push(sb);
                }
                if !closed {
                    return Err("unclosed single quote in shell-escaped compiler flags");
                }
            }
            b'"' => {
                in_word = true;
                let mut closed = false;
                while i < bytes.len() {
                    let db = bytes[i];
                    i += 1;
                    if db == b'"' {
                        closed = true;
                        break;
                    }
                    if db == b'\\' {
                        if i >= bytes.len() {
                            return Err("dangling backslash inside double quote");
                        }
                        let nxt = bytes[i];
                        if matches!(nxt, b'"' | b'\\' | b'$' | b'`') {
                            cur.push(nxt);
                            i += 1;
                            continue;
                        }
                    }
                    cur.push(db);
                }
                if !closed {
                    return Err("unclosed double quote in shell-escaped compiler flags");
                }
            }
            _ => {
                in_word = true;
                cur.push(b);
            }
        }
    }

    if in_word {
        let s = String::from_utf8(cur).map_err(|_| "invalid UTF-8 in shell-escaped token")?;
        out.push(s);
    }
    Ok(out)
}

fn strip_outer_quotes(raw: &str) -> &str {
    raw.trim_matches(|c| c == '"' || c == '\'')
}

fn strip_clang_cl_driver_prefix(raw: &str) -> &str {
    let u = strip_outer_quotes(raw);
    u.strip_prefix("/clang:")
        .or_else(|| u.strip_prefix("-clang:"))
        .unwrap_or(u)
}

fn strip_msvc_or_dash_prefix(raw: &str) -> Option<&str> {
    raw.strip_prefix('/').or_else(|| raw.strip_prefix('-'))
}

pub fn is_forwarding_two_arg_flag(raw: &str) -> bool {
    let tok = strip_clang_cl_driver_prefix(raw);
    matches!(
        tok,
        "-Xclang" | "-mllvm" | "-Xassembler" | "-Xpreprocessor" | "-Xlinker"
    )
}

pub fn is_unsafe_two_arg_flag(raw: &str) -> bool {
    if is_forwarding_two_arg_flag(raw) {
        return true;
    }
    let tok = strip_clang_cl_driver_prefix(raw);
    matches!(
        tok,
        "-march"
            | "-mcpu"
            | "-mtune"
            | "-Wa"
            | "-Wp"
            | "-Wl"
            | "--machine"
            | "--target-cpu"
            | "-target-cpu"
            | "-target-feature"
            | "-arch"
            | "--param"
            | "/arch"
            | "-arch_only"
    )
}

pub fn is_unsafe_ambient_flag(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }
    if raw.starts_with('@') || raw.starts_with('\\') || raw.starts_with('+') {
        return true;
    }
    let tok = strip_outer_quotes(raw);
    if tok.is_empty() {
        return false;
    }
    if tok.starts_with('@') || tok.starts_with('\\') || tok.starts_with('+') {
        return true;
    }
    if is_unsafe_two_arg_flag(tok) {
        return true;
    }
    if let Some(body) = strip_msvc_or_dash_prefix(tok) {
        if body.starts_with("clang:")
            || body == "arch"
            || body.starts_with("arch:")
            || body.starts_with("arch=")
            || body.starts_with("GL")
            || body.starts_with("LTCG")
            || body.starts_with("EH")
            || body == "GR"
            || body == "GR-"
            || body.starts_with("link")
            || body.starts_with("FA")
            || body.starts_with("fp:fast")
            || body.starts_with("fp:except")
            || body == "clr"
            || body.starts_with("clr:")
            || body == "ZW"
            || body.starts_with("ZW:")
            || body.starts_with("Qvec")
            || body.starts_with("Qpar")
            || body.starts_with("Qimf")
            || body.starts_with("Qx")
            || body.starts_with("Qm")
        {
            return true;
        }
    }
    if tok.starts_with("-march=")
        || tok.starts_with("-mcpu=")
        || tok.starts_with("-mtune=")
        || tok.starts_with("--machine=")
        || tok.starts_with("--target-cpu=")
        || tok.starts_with("-target-cpu=")
        || tok.starts_with("-target-feature=")
        || tok.starts_with("--param=")
        || tok.starts_with("-Xclang")
        || tok.starts_with("-mllvm")
        || tok.starts_with("-Xassembler")
        || tok.starts_with("-Xpreprocessor")
        || tok.starts_with("-Xlinker")
        || tok.starts_with("-Wa,")
        || tok.starts_with("-Wp,")
        || tok.starts_with("-Wl,")
        || tok.starts_with("-flto")
        || tok == "-fno-lto"
        || tok.starts_with("--lto")
        || tok.starts_with("-fembed-bitcode")
        || tok == "-fexceptions"
        || tok == "-fcxx-exceptions"
        || tok == "-frtti"
        || tok == "-ftree-vectorize"
        || tok == "-ftree-slp-vectorize"
        || tok == "-fvectorize"
        || tok == "-fslp-vectorize"
        || tok == "-ffast-math"
        || tok == "-Ofast"
    {
        return true;
    }
    if tok.starts_with("-m")
        && tok != "-m64"
        && tok != "-m32"
        && tok != "-mlittle-endian"
        && tok != "-mbig-endian"
        && !tok.starts_with("-mcmodel=")
        && !tok.starts_with("-mmacosx-version-min")
        && !tok.starts_with("-miphoneos-version-min")
        && !tok.starts_with("-mtargetos=")
        && !tok.starts_with("-mabi=")
    {
        return true;
    }
    false
}

pub fn scrub_flag_tokens(
    toks: &[String],
    is_msvc_cl_env: bool,
) -> Result<Vec<String>, &'static str> {
    if is_msvc_cl_env && toks.iter().any(|t| t.contains('#')) {
        return Err("disallowed '#' option separator in CL/_CL_ environment variable");
    }
    let mut kept = Vec::with_capacity(toks.len());
    let mut i = 0usize;
    while i < toks.len() {
        let cur = &toks[i];
        if is_unsafe_two_arg_flag(cur) {
            let is_fwd = is_forwarding_two_arg_flag(cur);
            if i + 1 < toks.len() {
                let nxt = strip_outer_quotes(&toks[i + 1]);
                if !nxt.starts_with('-') && !nxt.starts_with('/') {
                    // Non-option argument to `-march znver5` / `-Xclang +sha3`: drop both.
                    i += 2;
                    continue;
                }
                if is_fwd && !is_unsafe_two_arg_flag(nxt) {
                    // Dash-prefixed cc1/llvm/assembler argument to `-Xclang -foo`: drop both.
                    i += 2;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if !is_unsafe_ambient_flag(cur) {
            kept.push(cur.clone());
        }
        i += 1;
    }
    Ok(kept)
}

pub fn single_quote_shlex_token(tok: &str) -> String {
    let mut out = String::with_capacity(tok.len() + 2);
    out.push('\'');
    for c in tok.chars() {
        if c == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(c);
        }
    }
    out.push('\'');
    out
}

pub fn format_retained_flags(kept: &[String], shell_escaped: bool) -> Result<String, &'static str> {
    if kept.is_empty() {
        return Ok(String::new());
    }
    if shell_escaped {
        let quoted: Vec<String> = kept.iter().map(|t| single_quote_shlex_token(t)).collect();
        return Ok(quoted.join(" "));
    }
    if kept
        .iter()
        .any(|t| t.bytes().any(|b| b.is_ascii_whitespace()))
    {
        return Err("whitespace inside retained token when CC_SHELL_ESCAPED_FLAGS is disabled");
    }
    Ok(kept.join(" "))
}

pub fn scrub_ambient_flags_with_mode(
    val: &str,
    shell_escaped: bool,
    is_msvc_cl_env: bool,
) -> Result<String, &'static str> {
    if is_msvc_cl_env && val.contains('#') {
        return Err("MSVC CL/# response-value syntax rejected in ambient flags");
    }
    let toks = if shell_escaped {
        tokenize_shlex_strict(val)?
    } else {
        tokenize_raw_flags(val)?
    };
    let kept = scrub_flag_tokens(&toks, is_msvc_cl_env)?;
    format_retained_flags(&kept, shell_escaped)
}

pub fn sanitize_compiler_launcher(val: &str) -> Result<String, &'static str> {
    if has_disallowed_control_chars(val) {
        return Err("control character in CC/CXX compiler environment variable");
    }
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    // Preserve exact single-binary paths that exist on disk (including paths with spaces).
    if std::path::Path::new(val).is_file() {
        return Ok(val.to_string());
    }
    if val.contains('\'') || val.contains('"') || val.contains('\\') {
        return Err("quoted or backslash-escaped non-file path in CC/CXX environment variable");
    }
    let raw_toks: Vec<String> = val.split_whitespace().map(str::to_string).collect();
    if raw_toks.is_empty() {
        return Ok(String::new());
    }
    let prog = &raw_toks[0];
    if prog.starts_with('-') || prog.starts_with('@') || prog.starts_with('+') {
        return Err("CC/CXX compiler binary token starts with option prefix");
    }
    if raw_toks.len() == 1 {
        return Ok(prog.clone());
    }
    let kept_args = scrub_flag_tokens(&raw_toks[1..], false)?;
    let mut out = Vec::with_capacity(1 + kept_args.len());
    out.push(prog.clone());
    out.extend(kept_args);
    Ok(out.join(" "))
}

pub fn cc_target_suffixes(target: Option<&str>, host: Option<&str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push_unique = |s: String| {
        if !s.is_empty() && !out.iter().any(|x| x == &s) {
            out.push(s);
        }
    };
    for raw in [target, host].into_iter().flatten() {
        if raw.is_empty() {
            continue;
        }
        let u = raw.replace(['-', '.'], "_");
        let lo = raw.to_ascii_lowercase();
        let lo_u = lo.replace(['-', '.'], "_");
        let hi = raw.to_ascii_uppercase();
        let hi_u = hi.replace(['-', '.'], "_");
        push_unique(raw.to_string());
        push_unique(u);
        push_unique(lo);
        push_unique(lo_u);
        push_unique(hi);
        push_unique(hi_u);
    }
    out
}

pub fn active_cc_target_suffixes() -> Vec<String> {
    let target = std::env::var("TARGET").ok();
    let host = std::env::var("HOST").ok();
    cc_target_suffixes(target.as_deref(), host.as_deref())
}

pub fn is_watched_flag_env_key_for(k: &str, suffixes: &[String]) -> bool {
    if matches!(
        k,
        "CFLAGS"
            | "CXXFLAGS"
            | "CPPFLAGS"
            | "HOST_CFLAGS"
            | "HOST_CXXFLAGS"
            | "HOST_CPPFLAGS"
            | "TARGET_CFLAGS"
            | "TARGET_CXXFLAGS"
            | "TARGET_CPPFLAGS"
            | "CL"
            | "_CL_"
    ) {
        return true;
    }
    for prefix in ["CFLAGS_", "CXXFLAGS_", "CPPFLAGS_"] {
        if let Some(rest) = k.strip_prefix(prefix) {
            return suffixes.iter().any(|s| s == rest);
        }
    }
    false
}

pub fn is_watched_compiler_env_key_for(k: &str, suffixes: &[String]) -> bool {
    if matches!(
        k,
        "CC" | "CXX" | "HOST_CC" | "HOST_CXX" | "TARGET_CC" | "TARGET_CXX"
    ) {
        return true;
    }
    for prefix in ["CC_", "CXX_"] {
        if let Some(rest) = k.strip_prefix(prefix) {
            return suffixes.iter().any(|s| s == rest);
        }
    }
    false
}

pub fn is_watched_flag_env_key(k: &str) -> bool {
    let suffixes = active_cc_target_suffixes();
    is_watched_flag_env_key_for(k, &suffixes)
}

pub fn is_watched_compiler_env_key(k: &str) -> bool {
    let suffixes = active_cc_target_suffixes();
    is_watched_compiler_env_key_for(k, &suffixes)
}
