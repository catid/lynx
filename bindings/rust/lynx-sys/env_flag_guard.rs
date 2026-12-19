// Shared ambient compiler-flag tokenizer and scrubber for lynx-sys.
//
// cc::Build appends ambient CFLAGS* / CXXFLAGS* / CPPFLAGS* environment
// flags after crate-supplied .flag(...) arguments, and supports shell-quoted
// tokens when CC_SHELL_ESCAPED_FLAGS is set. This module parses shell-quoted
// token streams and drops any ambient ISA, target-feature, assembler/preprocessor/
// linker forwarding, response-file, LTO, exception, RTTI, or auto-vectorization
// override before cc::Build runs.

pub fn tokenize_ambient_flags(val: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut chars = val.chars().peekable();

    while let Some(c) = chars.next() {
        if c.is_whitespace() {
            if in_token {
                out.push(std::mem::take(&mut cur));
                in_token = false;
            }
            continue;
        }
        in_token = true;
        match c {
            '\'' => {
                for sc in chars.by_ref() {
                    if sc == '\'' {
                        break;
                    }
                    cur.push(sc);
                }
            }
            '"' => {
                while let Some(dc) = chars.next() {
                    if dc == '"' {
                        break;
                    }
                    if dc == '\\' {
                        if let Some(&nxt) = chars.peek() {
                            if matches!(nxt, '"' | '\\' | '$' | '`') {
                                cur.push(chars.next().unwrap());
                                continue;
                            }
                        }
                    }
                    cur.push(dc);
                }
            }
            '\\' => {
                if let Some(&nxt) = chars.peek() {
                    if nxt.is_whitespace() || nxt == '"' || nxt == '\'' || nxt == '\\' {
                        cur.push(chars.next().unwrap());
                        continue;
                    }
                }
                cur.push(c);
            }
            _ => cur.push(c),
        }
    }
    if in_token {
        out.push(cur);
    }
    out
}

pub fn is_unsafe_two_arg_flag(raw: &str) -> bool {
    let tok = raw.strip_prefix("/clang:").unwrap_or(raw);
    matches!(
        tok,
        "-march"
            | "-mcpu"
            | "-mtune"
            | "-Xclang"
            | "-mllvm"
            | "-Xassembler"
            | "-Xpreprocessor"
            | "-Xlinker"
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
    )
}

pub fn is_unsafe_ambient_flag(raw: &str) -> bool {
    let tok = raw.strip_prefix("/clang:").unwrap_or(raw);
    if tok.is_empty() {
        return false;
    }
    if tok.starts_with('@') {
        return true;
    }
    if tok.starts_with("-march=")
        || tok.starts_with("-mcpu=")
        || tok.starts_with("-mtune=")
        || tok.starts_with("--machine=")
        || tok.starts_with("--target-cpu=")
        || tok.starts_with("-target-cpu=")
        || tok.starts_with("-target-feature=")
        || tok.starts_with("-Xclang=")
        || tok.starts_with("-mllvm=")
        || tok.starts_with("-Xassembler=")
        || tok.starts_with("-Xpreprocessor=")
        || tok.starts_with("-Xlinker=")
        || tok.starts_with("-Wa,")
        || tok.starts_with("-Wp,")
        || tok.starts_with("-Wl,")
        || tok.starts_with("-flto")
        || tok == "-fno-lto"
        || tok.starts_with("--lto")
        || tok == "-fexceptions"
        || tok == "-fcxx-exceptions"
        || tok == "-frtti"
        || tok == "-ftree-vectorize"
        || tok == "-ftree-slp-vectorize"
        || tok == "-fvectorize"
        || tok == "-fslp-vectorize"
        || tok.starts_with("/GL")
        || tok.starts_with("/LTCG")
        || tok.starts_with("/arch:")
        || tok.starts_with("/EH")
        || tok == "/GR"
    {
        return true;
    }
    if tok.starts_with("-m")
        && tok != "-m64"
        && tok != "-m32"
        && tok != "-pthread"
        && tok != "-mgeneral-regs-only"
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

pub fn scrub_ambient_flags(val: &str) -> Vec<String> {
    let toks = tokenize_ambient_flags(val);
    let mut kept = Vec::with_capacity(toks.len());
    let mut i = 0usize;
    while i < toks.len() {
        if is_unsafe_two_arg_flag(&toks[i]) {
            i += if i + 1 < toks.len() { 2 } else { 1 };
            continue;
        }
        if !is_unsafe_ambient_flag(&toks[i]) {
            kept.push(toks[i].clone());
        }
        i += 1;
    }
    kept
}

pub fn format_scrubbed_flags(kept: &[String]) -> (String, bool) {
    let needs_quotes = kept
        .iter()
        .any(|t| t.chars().any(|c| c.is_whitespace() || c == '"' || c == '\''));
    if !needs_quotes {
        return (kept.join(" "), false);
    }
    let escaped: Vec<String> = kept
        .iter()
        .map(|t| {
            let mut s = String::with_capacity(t.len() + 2);
            s.push('"');
            for c in t.chars() {
                if matches!(c, '"' | '\\' | '$' | '`') {
                    s.push('\\');
                }
                s.push(c);
            }
            s.push('"');
            s
        })
        .collect();
    (escaped.join(" "), true)
}
