#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""ELF x86-64/AArch64 and arm64 Mach-O ISA purity, scalar purity, COMDAT/init_array,
Hooks-OFF & C11 ABI auditor for Lynx.

Verifies Lynx ELF and arm64 Mach-O build artifacts against strict zero-SIGILL per-TU ISA
isolation and 47-symbol C11 ABI export contracts:

AArch64 requires general registers in baseline and scalar code, ARMv8-A
AdvSIMD in NEON, and allows SHA-256 or EOR3/BCAX only in their respective
optional leaves. The object audit checks innermost loops for Q spills.

1. Repo-relative manifest classification of every library object under
   ``CMakeFiles/{lynx,lynx_shared}.dir`` using ``lynx_add_sources(ISA ...)``
   from ``CMakeLists.txt`` and ``cmake/*.cmake`` (zero unclassified objects,
   single consistent build configuration enforced across all targets & artifacts,
   static ``lynx`` target + byte-for-byte ``ar p liblynx.a`` member parity mandatory).
2. Strict general-register-only baseline & scalar purity across BOTH ``BASELINE``
   and ``SCALAR`` TUs:
   - Literal 0 ``tzcnt`` (``f3 ... 0f bc``) and 0 ``popcnt`` (``f3 ... 0f b8``)
     across ALL x86-64 tiers.
   - Literal 0 XMM/MMX/YMM/ZMM operands, 0 implicit-MMX (``emms``/``femms``),
     0 VEX/EVEX/XOP, 0 ``0F 38``/``0F 3A``, 0 SSE/SSE2/SSE3/SSSE3/SSE4/AVX/AVX2/
     FMA/F16C/GFNI/AVX-512/BMI/BMI2/LZCNT/POPCNT/MOVBE/AES/VAES/SHA/ADX/etc.
     in BOTH ``BASELINE`` and ``SCALAR`` TUs.
   - Rejects slim LTO (``.gnu.lto_*`` / ``.llvm.lto``) and zero-instruction objects.
3. Strict per-tier ISA isolation across every x86-64 SIMD leaf TU
   (``SSSE3``, ``AVX2``, ``AVX2_GFNI``, ``AVX512``, ``AVX512_GFNI``):
   - Explicitly bans ``AVX-512CD``, ``AVX-512ER``, ``AVX-512PF``,
     ``AVX-512_4FMAPS``, ``AVX-512_4VNNIW``, ``AVX-512FP16`` (including all
     ``vcmp*ph``/``vcmp*sh`` predicate aliases and AT&T operand-size suffixes),
     AMD XOP/TBM (raw ``0x8F`` prefix + mnemonics), AMX (incl. ``ldtilecfg``/
     ``sttilecfg``), ``vpermb``/VBMI, VBMI2, BITALG, VNNI, IFMA, BF16,
     VP2INTERSECT, VAES, AES, SHA, BMI, BMI2, LZCNT, TZCNT, POPCNT, FMA, F16C,
     and ALL PCLMUL/VPCLMUL in plain ``AVX512``.
4. Zero executable ``.text`` COMDAT groups, zero defined ``WEAK``/``UNIQUE``
   ``FUNC`` symbols, and zero ``.init_array``/``.ctors`` static constructors
   across ALL library TUs (``BASELINE``, ``SCALAR``, and SIMD leaves).
5. Production Hooks-OFF symbol hygiene (``--hooks-off``).
6. Fail-closed C11 ABI dynamic export verification on ``liblynx.so`` via
   ``readelf --dyn-syms -W`` and ``readelf -V -W``:
   - Requires genuine ``.gnu.version_d`` defining ``LYNX_1.0`` (index >= 2) and
     ``.gnu.version`` binding every exported function to default ``LYNX_1.0``.
   - Requires all 47 ``lynx_*`` exports to be ``FUNC GLOBAL DEFAULT`` with
     numeric section index and exact ``@@LYNX_1.0`` default version (rejects
     ``STT_OBJECT`` in ``.text``, ``IFUNC``, ``WEAK``, hidden ``@LYNX_1.0``,
     unversioned names, and missing GNU version sections).
   - Zero C++ exception / RTTI / ``atomic_wait`` / static-guard dynamic imports.
7. Section-aware linked-ELF verification (``--check-linked-elfs`` / additive
   ``--linked-elf`` which auto-enables linked auditing):
   - Requires every linked binary to match the build architecture and be ``ET_EXEC`` or ``ET_DYN`` (rejects ``ET_REL``).
   - Tracks ALL library symbols (including ``BASELINE`` and ``SCALAR``) with
     stepwise right-to-left nearest-parent clone resolution.
8. Built-in ``--self-test`` validating real assembler-derived instruction encodings,
   nested clone/section/tier fixtures, ``readelf`` dynamic export/version fixtures,
   config-consistency resolution, and CLI option validation.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

INSN_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\t([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*\t(.*)$"
)
SYM_HDR_RE = re.compile(r"^[0-9a-fA-F]+ <(.+)>:$")
SEC_HDR_RE = re.compile(r"^Disassembly of section ([^:]+):$")
INSN_ADDR_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\t([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*\t(.*)$"
)
BRANCH_TARGET_RE = re.compile(r"^j[a-z0-9]+\s+([0-9a-fA-F]+)\s+<")
ZMM_STACK_MOVE_RE = re.compile(
    r"^vmov(?:dqa(?:32|64)|dqu(?:8|16|32|64)|ap[sd]|up[sd])\b"
)
RSP_STACK_OPERAND_RE = re.compile(r"\([^)]*%rsp[^)]*\)")
RBP_STACK_OPERAND_RE = re.compile(r"\([^)]*%rbp[^)]*\)")
ARM64_INSN_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2}){3})\s+(\S+)(?:\s+(.*))?$"
)
FORBIDDEN_ARM64_MNEM_RE = re.compile(
    r"^(?:"
    r"sha1[a-z0-9]*|sha256[a-z0-9]*|sha512[a-z0-9]*|"
    r"aese|aesd|aesmc|aesimc|"
    r"eor3|rax1|xar|bcax|sm3[a-z0-9]*|sm4[a-z0-9]*|"
    r"crc32c?[bhwx]|"
    r"ldapr[bh]?|ldapur(?:s?[bh]|sw)?|stlur[bh]?|"
    r"sqrdmlah|sqrdmlsh|fjcvtzs|fcmla|fcadd|fmlal2?|fmlsl2?|"
    r"cfinv|rmif|setf8|setf16|axflag|xaflag|"
    r"udot|sdot|usdot|sudot|ummla|smmla|usmmla|"
    r"bfdot|bfmmla|bfmlal[bt]|bfcvtn?2?|"
    r"ptrue|pfalse|whilel[teos]|whilewr|whilerw|"
    r"cnt[bhwdp]|inc[bhwdp]|dec[bhwdp]|sqinc[bhwdp]|uqinc[bhwdp]|sqdec[bhwdp]|uqdec[bhwdp]|"
    r"rdvl|addvl|addpl|rdsvl|addsvl|rdspl|addspl|setffr|rdffr|wrffr|smstart|smstop|ctermeq|ctermne|"
    r"frint32[xz]|frint64[xz]|wfet|wfit|sb|ld64b|st64b|st64bv0?|"
    r"cpyf?[pme][a-z]*|setg?[pme][a-z]*|"
    r"reta[ab]|bra[ab]z?|blra[ab]z?|ereta[ab]|ldra[ab]|"
    r"paci(?:a|b|za|zb)|pacd(?:a|b|za|zb)|pacga|"
    r"auti(?:a|b|za|zb)|autd(?:a|b|za|zb)|xpac(?:i|d|lri)|"
    r"irg|gmi|subps?|addg|subg|stz?2?g|stgp|ldg|ldgm|stz?gm|"
    r"cas[abhlp]*|swp[abhl]*|ld(?:add|clr|eor|set|smax|smin|umax|umin)[abhl]*|"
    r"st(?:add|clr|eor|set|smax|smin|umax|umin)[abhl]*"
    r")$"
)
ARM64_CSSC_GPR_MNEM_RE = re.compile(r"^(?:smax|smin|umax|umin|abs|cnt|ctz)$")
ARM64_GPR_OPERAND_RE = re.compile(r"\b[wx](?:[0-9]|[12][0-9]|30|zr)\b")
ARM64_RNG_SYSREG_RE = re.compile(r"\brndrr?s?\b")
ARM64_FP16_ARITH_MNEM_RE = re.compile(
    r"^(?:"
    r"f(?:mov|add|sub|mul|mla|mls|mulx|nmul|madd|msub|nmadd|nmsub|div|abs|neg|sqrt|abd|"
    r"max(?:nm)?(?:p|v)?|min(?:nm)?(?:p|v)?|addp|recp[esx]|rsqrt[es]|"
    r"cmp|cmpe|ccmp|ccmpe|csel|cmeq|cmge|cmgt|cmle|cmlt|acge|acgt|"
    r"rint[aimnpxz]|cvt[amnpsz][su])|"
    r"[su]cvtf"
    r")$"
)
ARM64_FP16_OPERAND_RE = re.compile(
    r"(?:\.(?:4|8)?h\b|\bh(?:[0-9]|[12][0-9]|3[01])\b)"
)
FORBIDDEN_ARM64_SVE_REG_RE = re.compile(
    r"\b(?:z(?:[0-9]|[12][0-9]|3[01])|p(?:[0-9]|1[0-5])|za(?:\d+)?|zt0|ffr)\b"
)

# Exact single trailing GCC/Clang clone suffix (stripped one step at a time from
# the right so nested clones resolve to their nearest registered parent).
# Numbered clone forms (.part/.isra/.constprop/.lto_priv) require an explicit
# numeric suffix; .cold allows an optional numeric suffix (.cold or .cold.<n>).
SINGLE_CLONE_SUFFIX_RE = re.compile(
    r"(?:\s+\[clone\s+\.(?:cold(?:\.\d+)?|(?:part|isra|constprop|lto_priv)\.\d+)\]"
    r"|\.(?:cold(?:\.\d+)?|(?:part|isra|constprop|lto_priv)\.\d+))$"
)
CLONE_BRACKET_NORM_RE = re.compile(
    r"\s+\[clone\s+(\.(?:cold(?:\.\d+)?|(?:part|isra|constprop|lto_priv)\.\d+))\]"
)

ASM_PREFIXES = frozenset({
    "lock", "rep", "repe", "repz", "repne", "repnz",
    "data16", "data32", "addr32", "addr16",
    "rex", "rex.w", "rex.r", "rex.x", "rex.b",
    "rex.wr", "rex.wx", "rex.wb", "rex.rx", "rex.rb", "rex.xb",
    "rex.wrx", "rex.wrb", "rex.wxb", "rex.rxb", "rex.wrxb",
    "bnd", "notrack", "{vex}", "{vex2}", "{vex3}", "{evex}",
    "{disp8}", "{disp32}", "cs", "ds", "es", "fs", "gs", "ss",
})

SEG_ADDR_PREFIXES = frozenset({0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x67})
LEGACY_PREFIXES = frozenset({0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3})

EVEX_OPERAND_RE = re.compile(
    r"%zmm\d+|%k[0-7]\b|\{k[0-7]\}|\{z\}|\{evex\}|%[xy]mm(?:1[6-9]|2\d|3[01])\b"
)
YMM_OPERAND_RE = re.compile(r"%ymm\d+")
XMM_OR_MM_OPERAND_RE = re.compile(r"%(?:xmm\d+|mm[0-7])\b")
IMPLICIT_MMX_RE = re.compile(r"^(?:emms|femms)$")

BMI_NO_TZCNT_RE = re.compile(
    r"^(?:lzcnt|andn|bextr|blsi|blsmsk|blsr|bzhi|"
    r"mulx|pdep|pext|rorx|sarx|shlx|shrx)[bwlq]?$"
)
TZCNT_RE = re.compile(r"^tzcnt[wlq]?$")
POPCNT_RE = re.compile(r"^popcnt[wlq]?$")

MISC_NON_BASELINE_RE = re.compile(
    r"^(?:movbe[wlq]?|adcx[lq]?|adox[lq]?|rdrand[wlq]?|rdseed[wlq]?|"
    r"cmpxchg16b|sha[0-9a-z]+|v?aes[a-z0-9]+|vsha512[a-z0-9]+|vsm[34][a-z0-9]+|"
    r"(?:ld|st)tilecfg|tile[a-z0-9]+|tdp[a-z0-9]+|tcmm[a-z0-9]+|"
    r"fxsave(?:64)?|fxrstor(?:64)?|xsave(?:64)?|xrstor(?:64)?|"
    r"xsaveopt(?:64)?|xsavec(?:64)?|xsaves(?:64)?|xrstors(?:64)?|xsetbv|"
    r"extrq|insertq|movntss|movntsd|"
    r"rdfsbase[lq]?|rdgsbase[lq]?|wrfsbase[lq]?|wrgsbase[lq]?|"
    r"clflushopt|clwb|clzero|cldemote|rdpid|rdpru|invpcid|"
    r"xbegin|xend|xtest|xabort|movdiri|movdir64b|"
    r"prefetchwt1|prefetchw|pconfig|enclu|encls|enclv|"
    r"wbnoinvd|tpause|umwait|umonitor|serialize|enqcmd|enqcmds|"
    r"rdssp[dq]|incssp[dq]|monitorx|mwaitx)$"
)

BASELINE_EXTRA_FORBIDDEN_RE = re.compile(r"^(?:lahf|sahf|monitor|mwait|v?ldmxcsr|v?stmxcsr)$")

SSE3_RE = re.compile(
    r"^(?:movddup|movshdup|movsldup|addsubp[sd]|haddp[sd]|hsubp[sd]|"
    r"lddqu|fisttp(?:s|l|ll|q)?|monitor|mwait)$"
)
SSSE3_RE = re.compile(
    r"^(?:pshufb|palignr|phadd(?:w|d|sw)|phsub(?:w|d|sw)|"
    r"pmaddubsw|pmulhrsw|psign[bwd]|pabs[bwd])$"
)
PCLMUL_RE = re.compile(r"^v?pclmul[a-z0-9]*$")
SSE4_RE = re.compile(
    r"^(?:movntdqa|pblendvb|pblendw|blendp[sd]|blendvp[sd]|ptest|pcmpeqq|pcmpgtq|packusdw|"
    r"pmov[sz]x(?:bw|bd|bq|wd|wq|dq)|pextr[bdq]|pinsr[bdq]|"
    r"pmax(?:sb|sd|uw|ud)|pmin(?:sb|sd|uw|ud)|pmuldq|pmulld|phminposuw|mpsadbw|"
    r"dpp[sd]|round[ps][sd]|insertps|extractps|crc32[bwlq]?|pcmp[ei]str[im])$"
)
GFNI_RE = re.compile(r"^v?gf2p8(?:mulb|affineqb|affineinvqb)$")
FMA_F16C_RE = re.compile(
    r"^(?:v?fmadd[0-9a-z]*|v?fmsub[0-9a-z]*|v?fnmadd[0-9a-z]*|v?fnmsub[0-9a-z]*|"
    r"v?fmaddsub[0-9a-z]*|v?fmsubadd[0-9a-z]*|vcvtph2ps|vcvtps2ph)$"
)

# Unauthorized AVX/AVX-512/AMD-XOP subsets outside F+BW+VL+DQ (+GFNI+VPCLMULQDQ where enabled):
# explicitly bans AVX-512CD, AVX-512ER, AVX-512PF, AVX-512_4FMAPS, AVX-512_4VNNIW,
# AVX-512FP16 (incl. all vcmp*ph/vcmp*sh predicate aliases and AT&T operand-size suffixes),
# AMD XOP, VBMI, VBMI2, BITALG, VNNI, IFMA, BF16, VP2INTERSECT, VAES, VPOPCNTDQ.
FORBIDDEN_EXTENDED_SIMD_RE = re.compile(
    r"^(?:vpconflict[dq]|vplzcnt[dq]|vpbroadcastm(?:b2q|w2d)|"
    r"vexp2p[sd]|vrcp28[ps][sd]|vrsqrt28[ps][sd]|"
    r"vgatherpf[01][dq]p[sd]|vscatterpf[01][dq]p[sd]|"
    r"v4fmadd[ps]s|v4fnmadd[ps]s|vp4dpwssd(?:s)?|"
    r"vperm[ti]2b|vpermb|vpmultishiftqb|vpshufbitqmb|vpcompress[bw]|vpexpand[bw]|"
    r"vpshld[wdq]?|vpshrd[wdq]?|vpshldv[wdq]|vpshrdv[wdq]|"
    r"vpdp(?:busd|wssd|bsud|buud|bssd|wusd|wsud|wuud)s?|"
    r"vdpbf16ps|vcvtne[a-z0-9]*|vbcstne[a-z0-9]*|vpmadd52[hl]uq|"
    r"vp2intersect[dq]|vpopcnt[bwdq]|vaes[a-z0-9]*|"
    r"vprot[bwdq]|vpcmov|vpcom(?!press)[a-z0-9]*|vpmac[a-z0-9]*|vpmadc[a-z0-9]*|"
    r"vpperm|vpsha[bwdq]|vpshl[bwdq]|vfrcz[ps][sd]|"
    r"vphadd(?:u?(?:bw|bd|bq|wd|wq|dq))|vphsub(?:bw|wd|dq)|"
    r"vmov(?:w|sh)|vcmp[a-z0-9_]*[ps]h|"
    r"v(?:add|sub|mul|div|sqrt|min|max|comi|ucomi|"
    r"rcp|rsqrt|reduce|rndscale|scalef|getexp|getmant|fpclass)[ps]h[xyz]?|"
    r"v(?:fmadd|fmsub|fnmadd|fnmsub|fmaddsub|fmsubadd)(?:132|213|231)[ps]h|"
    r"vf(?:c|nc)?(?:madd|mul)c[ps]h|"
    r"vcvt(?:t?ph2(?:u?w|u?dq|u?qq|pd|psx)[xyz]?|t?sh2[a-z0-9]+|"
    r"(?:u?w|u?dq|u?qq|pd|ps)2ph[xyz]?|ps2phx[xy]?|(?:sd|ss|si|usi)2sh[bwlq]?))$"
)

HOOK_SYMBOL_RE = re.compile(
    r"(?:lynx_test_hook|g_lynx_test_|set_lynx_test_|ScopedIsaOverride|set_isa_override|test_hook)"
)

ALLOWED_CXA_UNDEF = frozenset({
    "__cxa_finalize",
    "__cxa_atexit",
    "__cxa_thread_atexit",
})
FORBIDDEN_SHARED_UNDEF_EXACT = frozenset({
    "__throw_system_error",
    "__gxx_personality_v0",
    "__dynamic_cast",
})
FORBIDDEN_SHARED_UNDEF_PREFIXES = (
    "_ZTI",
    "_ZTVN10__cxxabiv1",
)
FORBIDDEN_SHARED_UNDEF_SUBSTRINGS = (
    "atomic_wait",
    "__throw_",
)

IGNORED_LINKER_DATA_DYNSYMS = frozenset({"_edata", "_end", "__bss_start"})
LINKER_DATA_READELF_TYPES = frozenset({"NOTYPE", "OBJECT"})
EXPECTED_ELF_VERSION_NODE = "LYNX_1.0"
EXPECTED_DEFAULT_VERSION_SUFFIX = f"@@{EXPECTED_ELF_VERSION_NODE}"

READELF_DYNSYM_RE = re.compile(
    r"^\s*(\d+):\s+[0-9a-fA-F]+\s+(?:0x[0-9a-fA-F]+|\d+)\s+"
    r"(\S+)\s+(\S+)\s+(\S+)\s+(\S+)(?:\s+(.*))?$"
)
READELF_VERDEF_RE = re.compile(
    r"Flags:\s*(\S+)\s+Index:\s*(\d+)\s+Cnt:\s*(\d+)\s+Name:\s*(\S+)"
)
READELF_VERSYM_ROW_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(.*)$")
READELF_VERSYM_ENTRY_RE = re.compile(r"(\d+)(h?)\s*\(([^)]+)\)")

VALID_TIERS = frozenset({
    "BASELINE", "SCALAR", "SSSE3", "AVX2", "AVX2_GFNI", "AVX512", "AVX512_GFNI", "NEON", "ARM_SHA2", "ARM_SHA3",
})

CRT_TEXT_SKIP_SYMS = frozenset({
    "_start",
    "deregister_tm_clones",
    "register_tm_clones",
    "__do_global_dtors_aux",
    "frame_dummy",
})


def run_cmd(cmd: Sequence[str]) -> str:
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)


def parse_mnemonic(code_str: str) -> str:
    toks = code_str.split()
    i = 0
    while i < len(toks) and toks[i].lower() in ASM_PREFIXES:
        i += 1
    return toks[i].lower() if i < len(toks) else ""


def strip_seg_addr(raw: List[int]) -> int:
    i = 0
    while i < len(raw) and raw[i] in SEG_ADDR_PREFIXES:
        i += 1
    return i


def has_vex_prefix(raw: List[int]) -> bool:
    i = strip_seg_addr(raw)
    return i < len(raw) and raw[i] in (0xC4, 0xC5)


def has_evex_prefix(raw: List[int]) -> bool:
    i = strip_seg_addr(raw)
    return i < len(raw) and raw[i] == 0x62


def has_disallowed_evex_map(raw: List[int]) -> bool:
    # Authorized AVX-512F/BW/VL/DQ (+GFNI/VPCLMULQDQ) use EVEX maps 1 (0F), 2 (0F38),
    # and 3 (0F3A) exclusively. Any other map (e.g. MAP4 APX, MAP5/MAP6 AVX-512FP16)
    # is unauthorized regardless of AT&T mnemonic suffix.
    i = strip_seg_addr(raw)
    return i < len(raw) and raw[i] == 0x62 and (i + 1) < len(raw) and (raw[i + 1] & 0x0F) not in (1, 2, 3)


def has_3dnow_escape(raw: List[int]) -> bool:
    # AMD 3DNow! instructions use the legacy two-byte escape 0F 0F.
    if has_vex_prefix(raw) or has_evex_prefix(raw) or has_xop_prefix(raw):
        return False
    i = 0
    while i < len(raw) and raw[i] in LEGACY_PREFIXES:
        i += 1
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 1) < len(raw) and raw[i] == 0x0F and raw[i + 1] == 0x0F


def has_xop_prefix(raw: List[int]) -> bool:
    # AMD XOP/TBM uses 0x8F followed by RXB.mmmmm with mmmmm >= 8;
    # POP r/m (0x8F /0) has ModRM reg bits [5:3] == 000, so (byte & 0x1F) <= 7.
    i = strip_seg_addr(raw)
    return i < len(raw) and raw[i] == 0x8F and (i + 1) < len(raw) and (raw[i + 1] & 0x1F) >= 8


def has_three_byte_escape(raw: List[int]) -> bool:
    if has_vex_prefix(raw) or has_evex_prefix(raw) or has_xop_prefix(raw):
        return False
    i = 0
    while i < len(raw) and raw[i] in LEGACY_PREFIXES:
        i += 1
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 1) < len(raw) and raw[i] == 0x0F and raw[i + 1] in (0x38, 0x3A)


def has_raw_f3_0f_opcode(raw: List[int], opcode: int) -> bool:
    has_f3 = False
    i = 0
    while i < len(raw) and raw[i] in LEGACY_PREFIXES:
        if raw[i] == 0xF3:
            has_f3 = True
        i += 1
    if not has_f3:
        return False
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 1) < len(raw) and raw[i] == 0x0F and raw[i + 1] == opcode


def is_sse4_pextrw(raw: List[int]) -> bool:
    if has_vex_prefix(raw) or has_evex_prefix(raw) or has_xop_prefix(raw):
        return False
    i = 0
    while i < len(raw) and raw[i] in LEGACY_PREFIXES:
        i += 1
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 2) < len(raw) and raw[i] == 0x0F and raw[i + 1] == 0x3A and raw[i + 2] == 0x15


def normalize_clone_name(sym: str) -> str:
    return CLONE_BRACKET_NORM_RE.sub(r"\1", sym)


def resolve_symbol_tier(
    sym: str,
    sym_to_tier: Dict[str, str],
    norm_to_tier: Dict[str, str],
    ambiguous_norms: Set[str],
    default_tier: str,
) -> str:
    """Resolve symbol ownership by stripping ONE recognized clone suffix per step from the right."""
    cand = sym
    while True:
        tier = sym_to_tier.get(cand)
        if tier is not None:
            return tier
        ncand = normalize_clone_name(cand)
        if ncand in ambiguous_norms:
            return default_tier
        tier = norm_to_tier.get(ncand)
        if tier is not None:
            return tier
        stripped = SINGLE_CLONE_SUFFIX_RE.sub("", cand)
        if stripped == cand:
            return default_tier
        cand = stripped


def parse_tu_manifest(source_dir: Path) -> Dict[str, str]:
    cmake_files = [source_dir / "CMakeLists.txt"] + sorted((source_dir / "cmake").glob("*.cmake"))
    call_re = re.compile(r"lynx_add_sources\s*\(([^)]*)\)", re.S)
    manifest: Dict[str, str] = {}

    for cf in cmake_files:
        if not cf.is_file():
            continue
        cleaned_lines = [re.sub(r"#.*$", "", ln) for ln in cf.read_text(encoding="utf-8").splitlines()]
        text = "\n".join(cleaned_lines)
        for m in call_re.finditer(text):
            tokens = m.group(1).split()
            if not tokens:
                continue
            tier = "BASELINE"
            idx = 0
            if len(tokens) >= 2 and tokens[0] == "ISA":
                tier = tokens[1]
                idx = 2
            if tier not in VALID_TIERS:
                continue
            for tok in tokens[idx:]:
                tok = tok.strip('"').strip("'").replace("\\", "/")
                if not tok or tok.startswith("$") or not tok.endswith((".cpp", ".cc", ".c")):
                    continue
                rel = tok.lstrip("./")
                if rel in manifest and manifest[rel] != tier:
                    raise RuntimeError(f"Conflicting ISA tier for {rel}: {manifest[rel]} vs {tier}")
                manifest[rel] = tier
    return manifest


def parse_header_c_exports(header_path: Path) -> List[str]:
    text = header_path.read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    syms = re.findall(
        r"\bLYNX_API\b[^;{}]*?\bLYNX_CALL\s+(lynx_[A-Za-z0-9_]+)\s*\(",
        text,
        flags=re.S,
    )
    if len(syms) != len(set(syms)):
        dups = sorted(s for s in set(syms) if syms.count(s) > 1)
        raise RuntimeError(f"Duplicate LYNX_API declarations in {header_path}: {dups}")
    return sorted(syms)


def parse_cmake_c_manifest(cmake_path: Path) -> List[str]:
    text = cmake_path.read_text(encoding="utf-8")
    text = re.sub(r"#.*$", "", text, flags=re.M)
    syms: Set[str] = set()
    found_any = False

    for m in re.finditer(r"set\s*\(\s*_lynx_c_exported_symbols\b(.*?)\)", text, flags=re.S):
        found_any = True
        syms.update(re.findall(r"\b(lynx_[A-Za-z0-9_]+)\b", m.group(1)))

    for m in re.finditer(
        r"list\s*\(\s*APPEND\s+_lynx_c_exported_symbols\b(.*?)\)", text, flags=re.S
    ):
        found_any = True
        syms.update(re.findall(r"\b(lynx_[A-Za-z0-9_]+)\b", m.group(1)))

    if not found_any:
        raise RuntimeError(f"Could not find _lynx_c_exported_symbols in {cmake_path}")
    return sorted(syms)


def _detect_target_object_configs(td: Path) -> Set[str]:
    """Return set of config layouts found in a CMake target .dir ('' = flat root, '<CFG>' = multi-config)."""
    configs: Set[str] = set()
    if not td.is_dir():
        return configs
    for p in td.rglob("*.o"):
        rel = p.relative_to(td)
        if len(rel.parts) == 1:
            configs.add("")
        elif rel.parts[0] in ("src", "tests", "__"):
            configs.add("")
        else:
            configs.add(rel.parts[0])
    return configs


def resolve_build_config(build_dir: Path, requested_config: Optional[str]) -> str:
    """Resolve one single consistent configuration across all CMake targets and artifacts."""
    if requested_config is not None:
        return requested_config

    detected: Set[str] = set()
    for target_name in ("lynx", "lynx_shared"):
        detected.update(_detect_target_object_configs(build_dir / "CMakeFiles" / f"{target_name}.dir"))
    for art_name in ("liblynx.a", "liblynx.so"):
        if (build_dir / art_name).is_file():
            detected.add("")
        for p in sorted(build_dir.glob(f"*/{art_name}")):
            if p.is_file() and p.parent.name != "CMakeFiles":
                detected.add(p.parent.name)

    if len(detected) > 1:
        labels = sorted(c if c else "<root>" for c in detected)
        raise RuntimeError(
            f"Mixed/inconsistent build configurations under {build_dir}: {labels}; pass --config <CFG>"
        )
    return next(iter(detected), "")


def find_artifact(build_dir: Path, name: str, resolved_cfg: str) -> Optional[Path]:
    cand = (build_dir / resolved_cfg / name) if resolved_cfg else (build_dir / name)
    return cand if cand.is_file() else None


def discover_objects_by_target(
    build_dir: Path,
    resolved_cfg: str,
    explicit_config: bool,
) -> Dict[str, Tuple[Path, List[Path]]]:
    targets = {
        "lynx": build_dir / "CMakeFiles" / "lynx.dir",
        "lynx_shared": build_dir / "CMakeFiles" / "lynx_shared.dir",
    }
    out: Dict[str, Tuple[Path, List[Path]]] = {}
    found_config_dir = False
    for name, td in targets.items():
        if not td.is_dir():
            continue
        root = (td / resolved_cfg) if resolved_cfg else td
        if not root.is_dir():
            continue
        if resolved_cfg:
            found_config_dir = True
        objs = sorted(root.rglob("*.o"))
        if objs:
            out[name] = (root, objs)
    if explicit_config and not found_config_dir:
        raise RuntimeError(
            f"Requested --config '{resolved_cfg}' not found under {build_dir}/CMakeFiles/*.dir/{resolved_cfg}"
        )
    return out


def verify_x86_64_elf(path: Path) -> bool:
    hdr = run_cmd(["readelf", "-h", str(path)])
    return "Advanced Micro Devices X86-64" in hdr or "X86-64" in hdr


def verify_x86_64_linked_elf(path: Path) -> Optional[str]:
    hdr = run_cmd(["readelf", "-h", str(path)])
    if "Advanced Micro Devices X86-64" not in hdr and "X86-64" not in hdr:
        return "not an x86-64 ELF binary"
    m = re.search(r"^\s*Type:\s*(\S+)", hdr, flags=re.M)
    if not m or m.group(1) not in ("EXEC", "DYN"):
        found = m.group(1) if m else "unknown"
        return f"expected linked ELF Type EXEC or DYN, got '{found}'"
    return None


def check_instruction(tier: str, raw: List[int], mnem: str, code: str) -> Optional[str]:
    is_vex = has_vex_prefix(raw)
    is_evex = has_evex_prefix(raw) or bool(EVEX_OPERAND_RE.search(code))
    has_ymm = bool(YMM_OPERAND_RE.search(code))
    has_xmm_or_mm = bool(XMM_OR_MM_OPERAND_RE.search(code))
    has_tzcnt_raw = has_raw_f3_0f_opcode(raw, 0xBC)
    has_lzcnt_raw = has_raw_f3_0f_opcode(raw, 0xBD)
    has_popcnt_raw = has_raw_f3_0f_opcode(raw, 0xB8)

    # Globally banned across ALL x86-64 tiers (matches CMake -mno-bmi -mno-popcnt -mno-avx512cd ...).
    if has_xop_prefix(raw):
        return f"forbidden AMD XOP/TBM (0x8F) instruction '{mnem}' in {tier} TU"
    if has_3dnow_escape(raw):
        return f"forbidden AMD 3DNow! (0F 0F) instruction '{mnem}' in {tier} TU"
    if has_disallowed_evex_map(raw):
        return f"forbidden unauthorized EVEX opcode map (FP16/APX) instruction '{mnem}' in {tier} TU"
    if BMI_NO_TZCNT_RE.match(mnem) or has_lzcnt_raw:
        return f"forbidden BMI/LZCNT instruction '{mnem}' in {tier} TU"
    if has_tzcnt_raw or TZCNT_RE.match(mnem):
        return f"forbidden literal tzcnt (f3 0f bc) in {tier} TU"
    if has_popcnt_raw or POPCNT_RE.match(mnem):
        return f"forbidden popcnt (f3 0f b8) in {tier} TU ('{mnem}')"
    if MISC_NON_BASELINE_RE.match(mnem):
        return f"forbidden non-baseline extension '{mnem}' in {tier} TU"
    if FORBIDDEN_EXTENDED_SIMD_RE.match(mnem):
        return f"forbidden unauthorized SIMD extension '{mnem}' in {tier} TU"

    if tier in ("BASELINE", "SCALAR", "HOST_BASELINE"):
        if BASELINE_EXTRA_FORBIDDEN_RE.match(mnem):
            return f"forbidden non-baseline instruction '{mnem}' in {tier} TU"
        if is_evex:
            return f"forbidden EVEX/AVX-512 instruction in {tier} TU"
        if is_vex or has_ymm or mnem.startswith("v"):
            return f"forbidden VEX/AVX instruction in {tier} TU ('{mnem}')"
        if has_three_byte_escape(raw):
            return f"forbidden 0F 38/0F 3A (SSSE3+) opcode in {tier} TU ('{mnem}')"
        if (
            SSE3_RE.match(mnem)
            or SSSE3_RE.match(mnem)
            or SSE4_RE.match(mnem)
            or PCLMUL_RE.match(mnem)
            or GFNI_RE.match(mnem)
            or FMA_F16C_RE.match(mnem)
            or (mnem == "pextrw" and is_sse4_pextrw(raw))
        ):
            return f"forbidden SSE3+ instruction in {tier} TU ('{mnem}')"
        if tier in ("BASELINE", "SCALAR"):
            if has_xmm_or_mm or IMPLICIT_MMX_RE.match(mnem):
                return f"forbidden XMM/MMX/SIMD instruction in strict {tier} TU ('{mnem}')"
        return None

    if tier == "SSSE3":
        if is_evex:
            return "forbidden EVEX instruction in SSSE3 TU"
        if is_vex or has_ymm or mnem.startswith("v"):
            return f"forbidden VEX/AVX instruction in SSSE3 TU ('{mnem}')"
        if GFNI_RE.match(mnem) or SSE4_RE.match(mnem) or PCLMUL_RE.match(mnem) or FMA_F16C_RE.match(mnem):
            return f"forbidden SSE4+/PCLMUL/GFNI/FMA instruction in SSSE3 TU ('{mnem}')"
        if mnem == "pextrw" and is_sse4_pextrw(raw):
            return "forbidden SSE4.1 pextrw in SSSE3 TU"
        return None

    if tier == "AVX2":
        if is_evex:
            return "forbidden EVEX instruction in AVX2 TU"
        if GFNI_RE.match(mnem) or PCLMUL_RE.match(mnem) or FMA_F16C_RE.match(mnem):
            return f"forbidden GFNI/PCLMUL/FMA/F16C instruction in AVX2 TU ('{mnem}')"
        return None

    if tier == "AVX2_GFNI":
        if is_evex:
            return "forbidden EVEX instruction in AVX2_GFNI TU"
        if FMA_F16C_RE.match(mnem):
            return f"forbidden FMA/F16C instruction in AVX2_GFNI TU ('{mnem}')"
        if PCLMUL_RE.match(mnem) and (has_ymm or is_evex):
            return "forbidden 256-bit/EVEX vpclmulqdq in AVX2_GFNI TU"
        return None

    if tier == "AVX512":
        if GFNI_RE.match(mnem) or PCLMUL_RE.match(mnem) or FMA_F16C_RE.match(mnem):
            return f"forbidden GFNI/PCLMUL/FMA/F16C instruction in AVX512 TU ('{mnem}')"
        return None

    if tier == "AVX512_GFNI":
        if FMA_F16C_RE.match(mnem):
            return f"forbidden FMA/F16C instruction in AVX512_GFNI TU ('{mnem}')"
        return None

    return f"unsupported audit tier '{tier}'"


def object_source_relpath(obj_path: Path, target_root: Path) -> str:
    rel = obj_path.relative_to(target_root).as_posix()
    if rel.endswith(".o"):
        rel = rel[:-2]
    return rel


def audit_sections(obj_path: Path, rel_label: str, tier: str, errors: List[str]) -> None:
    sec = run_cmd(["readelf", "-SW", str(obj_path)])
    if re.search(r"\.(?:gnu\.lto_|llvm\.lto)\S*", sec):
        errors.append(f"{rel_label} ({tier}): contains LTO bitcode section (.gnu.lto_/.llvm.lto)")
    if re.search(r"\.(?:init_array|preinit_array|ctors)\b|\b(?:INIT_ARRAY|PREINIT_ARRAY)\b", sec):
        errors.append(f"{rel_label} ({tier}): contains static constructor (.init_array/SHT_INIT_ARRAY/.ctors)")

    # Enforce zero executable .text COMDAT groups and zero WEAK/UNIQUE FUNC symbols
    # across ALL library TUs (BASELINE, SCALAR, and every SIMD leaf).
    grp = run_cmd(["readelf", "-gW", str(obj_path)])
    for line in grp.splitlines():
        if ".text" in line:
            errors.append(f"{rel_label} ({tier}): executable .text COMDAT group: {line.strip()}")
            break
    syms = run_cmd(["readelf", "-Ws", str(obj_path)])
    for line in syms.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[3] == "FUNC" and parts[4] in ("WEAK", "UNIQUE") and parts[6] != "UND":
            errors.append(f"{rel_label} ({tier}): weak/unique FUNC symbol: {line.strip()}")
            break


def audit_object(
    obj_path: Path,
    target_name: str,
    tier: str,
    errors: List[str],
    verbose: bool,
) -> Tuple[int, int]:
    rel_label = f"{target_name}/{obj_path.name}"
    if not verify_x86_64_elf(obj_path):
        errors.append(f"{rel_label}: expected x86-64 ELF object")
        return 0, 0

    audit_sections(obj_path, rel_label, tier, errors)
    dis = run_cmd(["objdump", "-d", "--show-raw-insn", "--insn-width=16", str(obj_path)])
    insn_count = 0
    bad_count = 0
    func_insns: List[Tuple[str, List[Tuple[int, str, str, str, str]]]] = []
    cur_func = "<unnamed>"
    cur_list: List[Tuple[int, str, str, str, str]] = []
    for line in dis.splitlines():
        ms = SYM_HDR_RE.match(line.strip())
        if ms:
            if cur_list:
                func_insns.append((cur_func, cur_list))
            cur_func = ms.group(1)
            cur_list = []
            continue
        ma = INSN_ADDR_RE.match(line)
        if not ma:
            continue
        addr = int(ma.group(1), 16)
        raw = [int(b, 16) for b in ma.group(2).split()]
        raw_code = ma.group(3).strip()
        code = raw_code.split("#")[0].split("<")[0].strip()
        mnem = parse_mnemonic(code)
        if not mnem:
            continue
        if mnem in ("(bad)", ".byte"):
            bad_count += 1
            if bad_count <= 5:
                errors.append(f"{rel_label} ({tier}): bad instruction encoding '{mnem}': {line.strip()}")
            continue
        insn_count += 1
        cur_list.append((addr, mnem, code, raw_code, line.strip()))
        reason = check_instruction(tier, raw, mnem, code)
        if reason is not None:
            bad_count += 1
            if bad_count <= 5:
                errors.append(f"{rel_label} ({tier}): {reason}: {line.strip()}")
    if cur_list:
        func_insns.append((cur_func, cur_list))

    if tier in ("AVX512", "AVX512_GFNI"):
        spills = scan_avx512_hot_loop_zmm_spills(func_insns)
        for fn_name, spill_line in spills:
            bad_count += 1
            if bad_count <= 5:
                errors.append(
                    f"{rel_label} ({tier}): hot-loop %zmm stack spill in '{fn_name}': {spill_line}"
                )

    if insn_count == 0:
        errors.append(f"{rel_label} ({tier}): decoded 0 machine instructions (empty/slim-LTO object?)")

    if verbose:
        print(f"  [{tier:11s}] {rel_label:42s} insns={insn_count:7d} violations={bad_count}")
    return insn_count, bad_count


def scan_avx512_hot_loop_zmm_spills(
    func_insns: Sequence[Tuple[str, Sequence[Tuple[int, str, str, str, str]]]],
) -> List[Tuple[str, str]]:
    """Detect 64-byte %zmm vector register spills/reloads (%rsp/%rbp) inside innermost SIMD back-edge loops."""
    spills: List[Tuple[str, str]] = []
    for fn_name, insns in func_insns:
        if not insns:
            continue
        fn_lo = insns[0][0]
        fn_hi = insns[-1][0]
        addr_set = {ins[0] for ins in insns}
        loops: List[Tuple[int, int]] = []
        for addr, mnem, _code, raw_code, _orig in insns:
            if not mnem.startswith("j"):
                continue
            mb = BRANCH_TARGET_RE.match(raw_code)
            if not mb:
                continue
            tgt = int(mb.group(1), 16)
            if fn_lo <= tgt <= addr <= fn_hi and tgt in addr_set:
                loops.append((tgt, addr))
        if not loops:
            continue
        # Coalesce multiple back-edges sharing the same loop header `lo` into one natural loop `[lo, max_hi]`;
        # a loop `[lo, hi]` is non-innermost iff it contains a strictly nested inner loop header `lo < lo2 <= hi2 <= hi`.
        max_hi_by_hdr: Dict[int, int] = {}
        for lo, hi in loops:
            if lo not in max_hi_by_hdr or hi > max_hi_by_hdr[lo]:
                max_hi_by_hdr[lo] = hi
        natural_loops = sorted(max_hi_by_hdr.items())
        innermost: List[Tuple[int, int]] = []
        for lo, hi in natural_loops:
            if not any(
                (lo < lo2 and hi2 <= hi)
                for lo2, hi2 in natural_loops
            ):
                innermost.append((lo, hi))
        has_rbp_frame = any(
            (ins[1] in ("mov", "movq", "lea", "leaq") and "%rsp" in ins[2] and "%rbp" in ins[2])
            for ins in insns[:24]
        )
        seen_addrs: Set[int] = set()
        for lo, hi in innermost:
            body = [ins for ins in insns if lo <= ins[0] <= hi]
            if any(ins[1] in ("call", "callq") for ins in body):
                continue
            zmm_compute_ops = sum(
                1 for ins in body if ("%zmm" in ins[2] and not ZMM_STACK_MOVE_RE.match(ins[1]))
            )
            if zmm_compute_ops < 2:
                continue
            for addr, mnem, code, _raw_code, orig in body:
                if addr in seen_addrs:
                    continue
                is_stack_op = bool(RSP_STACK_OPERAND_RE.search(code)) or (
                    has_rbp_frame and bool(RBP_STACK_OPERAND_RE.search(code))
                )
                if (
                    "%zmm" in code
                    and is_stack_op
                    and ZMM_STACK_MOVE_RE.match(mnem)
                ):
                    seen_addrs.add(addr)
                    spills.append((fn_name, orig))
    return spills


def is_mach_arm64(header: bytes) -> bool:
    """Thin little-endian MH_MAGIC_64 and CPU_TYPE_ARM64, independent of host."""
    return len(header) >= 8 and struct.unpack_from("<II", header) == (0xFEEDFACF, 0x0100000C)


def verify_arm64_elf(path: Path, linked: bool = False) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as f:
        hdr = f.read(20)
    if len(hdr) < 20 or hdr[:4] != b"\x7fELF":
        return False
    ei_class = hdr[4]
    ei_data = hdr[5]
    e_type = int.from_bytes(hdr[16:18], "little")
    e_machine = int.from_bytes(hdr[18:20], "little")
    return ei_class == 2 and ei_data == 1 and e_type in ((2, 3) if linked else (1,)) and e_machine == 183


def find_arm64_objdump() -> Optional[str]:
    for cand in (
        "aarch64-linux-gnu-objdump",
        "llvm-objdump-20",
        "llvm-objdump",
        "llvm-objdump-19",
        "llvm-objdump-18",
        "aarch64-none-elf-objdump",
    ):
        found = shutil.which(cand)
        if found is not None:
            return found
    # Native binutils without a target-prefixed alias.
    return shutil.which("objdump") if platform.machine() == "aarch64" and sys.platform == "linux" else None


def check_arm64_neon_instruction(mnem: str, operands: str) -> Optional[str]:
    m = mnem.lower().strip()
    ops = operands.lower().strip()
    if m in ("(bad)", "<unknown>", "udf", ".inst", ".word", ".byte"):
        return f"invalid/undefined ARM64 instruction '{mnem}'"
    base_m = m.split(".")[0]
    if FORBIDDEN_ARM64_MNEM_RE.match(m) or FORBIDDEN_ARM64_MNEM_RE.match(base_m):
        return f"forbidden non-ARMv8.0-A instruction in portable NEON TU ('{mnem}')"
    if base_m in ("pmull", "pmull2"):
        expected_src = ".8b" if base_m == "pmull" else ".16b"
        op_parts = [p.strip() for p in ops.split(",")]
        if (
            len(op_parts) != 3
            or not op_parts[0].endswith(".8h")
            or not op_parts[1].endswith(expected_src)
            or not op_parts[2].endswith(expected_src)
        ):
            return f"forbidden FEAT_PMULL 64-bit polynomial multiply in portable NEON TU ('{mnem} {operands}')"
    if ARM64_FP16_ARITH_MNEM_RE.match(base_m) and ARM64_FP16_OPERAND_RE.search(ops):
        return f"forbidden ARMv8.2-A FEAT_FP16 arithmetic instruction in portable NEON TU ('{mnem} {operands}')"
    if m.startswith("bc."):
        return f"forbidden ARMv8.8-A FEAT_HBC branch in portable NEON TU ('{mnem} {operands}')"
    if ARM64_CSSC_GPR_MNEM_RE.match(base_m) and ARM64_GPR_OPERAND_RE.search(ops):
        return f"forbidden ARMv8.9-A FEAT_CSSC scalar GPR instruction in portable NEON TU ('{mnem} {operands}')"
    if base_m in ("mrs", "msr") and ARM64_RNG_SYSREG_RE.search(ops):
        return f"forbidden ARMv8.5-A FEAT_RNG system register access in portable NEON TU ('{mnem} {operands}')"
    if FORBIDDEN_ARM64_SVE_REG_RE.search(ops):
        return f"forbidden SVE/SME register operand in portable NEON TU ('{mnem} {operands}')"
    return None


ARM_TIERS = {"NEON", "ARM_SHA2", "ARM_SHA3"}
ARM_VECTOR = re.compile(r"\b[vqdsbh](?:[0-9]|[12][0-9]|3[01])\b")
ARM_Q_STACK = re.compile(r"^(?:ld|st)(?:p|r|ur|np)\s+q\d+,.*?\[(sp|x29)\b")


def check_arm_instruction(tier: str, mnem: str, ops: str) -> Optional[str]:
    if tier in ("BASELINE", "SCALAR") and (ARM_VECTOR.search(ops) or re.search(r"\b(?:fpcr|fpsr)\b", ops)):
        return "FP/AdvSIMD in general-register-only TU"
    # LLVM's Darwin syntax puts the lane arrangement on the mnemonic.
    base = mnem.split(".")[0]
    if not FORBIDDEN_ARM64_SVE_REG_RE.search(ops):
        if tier == "ARM_SHA2" and base in ("sha256h", "sha256h2", "sha256su0", "sha256su1"):
            return None
        if tier == "ARM_SHA3" and base in ("eor3", "bcax"):
            return None
    return check_arm64_neon_instruction(mnem, ops)


def arm_loop_spills(code: Dict[int, str]) -> List[str]:
    """Find direct Q stack accesses in innermost natural loops of one function."""
    if not code:
        return []
    # Build basic blocks first. A backward jump to an epilogue is not a loop.
    start = min(code)
    heads = {start}
    edges: Dict[int, List[int]] = {}
    for pc, ins in code.items():
        branch = re.match(r"^(b(?:\.\w+)?|[ct]bn?z)\s+.*?\b(?:0x)?([0-9a-f]+)$", ins)
        if branch:
            targets = [int(branch[2], 16)]
            if branch[1] != "b":
                targets.append(pc + 4)
        elif ins.split()[0] in ("ret", "br"):
            targets = []
        else:
            continue
        edges[pc] = [t for t in targets if t in code]
        heads.update(edges[pc])
        if pc + 4 in code:
            heads.add(pc + 4)
    pred: Dict[int, Set[int]] = {h: set() for h in heads}
    stack: Dict[int, List[str]] = {}
    frame = any(re.match(r"(?:mov|add)\s+x29, sp", ins) for ins in code.values())
    for pc, ins in code.items():
        if pc in heads:
            block = pc
        for t in edges.get(pc, [pc + 4]):
            if t in heads:
                pred[t].add(block)
        access = ARM_Q_STACK.match(ins)
        if access and (access[1] == "sp" or frame):
            stack.setdefault(block, []).append(f"{pc:x}: {ins}")
    if not stack:
        return []
    dom = {h: ({h} if h == start else set(heads)) for h in heads}
    changed = True
    while changed:
        changed = False
        for h in sorted(heads - {start}):
            new = {h}
            if pred[h]:
                new.update(set.intersection(*(dom[t] for t in pred[h])))
            if new != dom[h]:
                dom[h] = new
                changed = True
    loops = []
    for h in heads:
        for tail in pred[h]:
            if h not in dom[tail]:
                continue
            body = {h}
            todo = [tail]
            while todo:
                block = todo.pop()
                if block not in body:
                    body.add(block)
                    todo.extend(pred[block])
            loops.append(body)
    return [line for loop in loops if not any(other < loop for other in loops)
            for block in sorted(loop) for line in stack.get(block, [])]


def audit_arm_disassembly(label: str, dis: str, default: str, errors: List[str],
                          symbols: Optional[Dict[str, str]] = None) -> Tuple[int, int]:
    normalized = {normalize_clone_name(k): v for k, v in (symbols or {}).items()}
    count = bad = 0
    tier = default
    name = "<unnamed>"
    code: Dict[int, str] = {}
    for line in dis.splitlines() + ["0 <end>:"]:
        sym = SYM_HDR_RE.match(line)
        if sym:
            if symbols is None and tier in ARM_TIERS:
                for spill in arm_loop_spills(code):
                    bad += 1
                    if bad <= 5:
                        errors.append(f"{label} ({tier}): inner-loop Q stack access in {name}: {spill}")
            code = {}
            name = sym[1].split("@@")[0]
            if symbols is not None:
                tier = resolve_symbol_tier(name, symbols, normalized, set(), default)
            continue
        m = ARM64_INSN_RE.match(line)
        if not m:
            if re.match(r"^\s*[0-9a-fA-F]+:", line):
                errors.append(f"{label}: undecoded ARM64 instruction {line}")
            continue
        mnemonic = m[2]
        ops = re.split(r"//|;|<", m[3] or "", maxsplit=1)[0].strip()
        code[int(m[1], 16)] = f"{mnemonic} {ops}"
        count += 1
        # Hex branch targets and literal addresses can look like d0 or b12.
        operands = re.sub(r"(?:^|,\s*)(?:0x)?[0-9a-f]+$", "", ops) if "<" in line else ops
        if tier == "MACH_HOST":
            # Apple executables may use optional extensions in non-library code.
            continue
        reason = check_arm_instruction(tier, mnemonic, operands)
        if reason:
            bad += 1
            if bad <= 5:
                errors.append(f"{label} ({tier}): {reason} in {name}: {line.strip()}")
    if not count:
        errors.append(f"{label}: decoded 0 ARM64 instructions")
    return count, bad


def audit_arm64_object(obj_path: Path, errors: List[str], verbose: bool, tier: str = "NEON") -> Tuple[int, int]:
    label = f"arm64/{obj_path.name}"
    if not obj_path.is_file():
        errors.append(f"{label}: --arm64-obj file does not exist: {obj_path}")
        return 0, 1
    if not verify_arm64_elf(obj_path):
        errors.append(f"{label}: expected EM_AARCH64 (183) 64-bit little-endian ET_REL ELF object")
        return 0, 1

    audit_sections(obj_path, label, tier, errors)
    dis_tool = find_arm64_objdump()
    if dis_tool is None:
        errors.append(f"{label} ({tier}): no ARM64 disassembler (llvm-objdump / aarch64-linux-gnu-objdump) found")
        return 0, 1

    dis = run_cmd([dis_tool, "-d", str(obj_path)])
    count, bad = audit_arm_disassembly(label, dis, tier, errors)
    if verbose:
        print(f"  [{tier:11s}] {label:42s} insns={count:7d} violations={bad}")
    return count, bad


def audit_hooks_off_symbols(artifacts: Iterable[Path], errors: List[str]) -> int:
    checked = 0
    for art in artifacts:
        if not art.is_file():
            continue
        checked += 1
        out = run_cmd(["nm", "-C", str(art)])
        if art.suffix == ".so" or ".so." in art.name:
            out += "\n" + run_cmd(["nm", "-D", "-C", str(art)])
        hits = [ln.strip() for ln in out.splitlines() if HOOK_SYMBOL_RE.search(ln)]
        for h in hits[:5]:
            errors.append(f"Hooks-OFF violation in {art.name}: {h}")
    return checked


def parse_shared_readelf(
    dynsym_text: str,
    version_text: str,
    arm64: bool = False,
) -> Tuple[List[str], List[str], List[str], bool, List[str]]:
    """Fail-closed ELF dynamic export & GNU symbol-version parser using readelf --dyn-syms -W and -V -W."""
    ver_section = ""
    verdefs: Dict[str, List[Tuple[int, str]]] = {}
    versym: Dict[int, Tuple[int, bool, str]] = {}
    saw_verdef_section = False
    saw_versym_section = False

    for line in version_text.splitlines():
        if "Version definition section '.gnu.version_d'" in line:
            ver_section = "verdef"
            saw_verdef_section = True
            continue
        if "Version symbols section '.gnu.version'" in line:
            ver_section = "versym"
            saw_versym_section = True
            continue
        if "Version needs section" in line:
            ver_section = "verneed"
            continue

        if ver_section == "verdef":
            mv = READELF_VERDEF_RE.search(line)
            if mv:
                flags, idx_s, _, vname = mv.groups()
                verdefs.setdefault(vname, []).append((int(idx_s), flags))
        elif ver_section == "versym":
            mr = READELF_VERSYM_ROW_RE.match(line)
            if mr:
                base_idx = int(mr.group(1), 16)
                for offset, me in enumerate(READELF_VERSYM_ENTRY_RE.finditer(mr.group(2))):
                    versym[base_idx + offset] = (
                        int(me.group(1)),
                        me.group(2) == "h",
                        me.group(3).strip(),
                    )

    version_errors: List[str] = []
    expected_ver_idx: Optional[int] = None
    if not saw_verdef_section:
        version_errors.append("missing ELF '.gnu.version_d' section")
    if not saw_versym_section:
        version_errors.append("missing ELF '.gnu.version' section")

    matching_verdefs = [
        (idx, flags)
        for idx, flags in verdefs.get(EXPECTED_ELF_VERSION_NODE, [])
        if flags != "BASE" and idx >= 2
    ]
    if len(matching_verdefs) == 1:
        expected_ver_idx = matching_verdefs[0][0]
    else:
        version_errors.append(
            f"expected unique non-BASE '.gnu.version_d' entry for '{EXPECTED_ELF_VERSION_NODE}' "
            f"(index >= 2), found {matching_verdefs}"
        )

    defined_lynx: List[str] = []
    non_lynx: List[str] = []
    bad_undef: List[str] = []
    seen_lynx: Set[str] = set()

    for line in dynsym_text.splitlines():
        m = READELF_DYNSYM_RE.match(line)
        if not m:
            continue
        sym_num = int(m.group(1))
        sym_type, bind, vis, ndx = m.group(2), m.group(3), m.group(4), m.group(5)
        rest = (m.group(6) or "").strip()
        raw_name = rest.split()[0] if rest else ""

        if sym_num == 0 and ndx == "UND" and not raw_name:
            continue

        if ndx == "UND":
            undef_base = raw_name.split("@")[0]
            if (
                (undef_base.startswith("__cxa_") and undef_base not in ALLOWED_CXA_UNDEF)
                or undef_base in FORBIDDEN_SHARED_UNDEF_EXACT
                or any(undef_base.startswith(pfx) for pfx in FORBIDDEN_SHARED_UNDEF_PREFIXES)
                or any(sub in undef_base for sub in FORBIDDEN_SHARED_UNDEF_SUBSTRINGS)
            ):
                bad_undef.append(undef_base)
            continue

        # AArch64 GNU ld includes local section descriptors in .dynsym.
        if arm64 and bind == "LOCAL" and sym_type == "SECTION" and ndx.isdigit():
            continue

        # Ignore linker-generated data markers ONLY for NOTYPE/OBJECT and unversioned names.
        if sym_type in LINKER_DATA_READELF_TYPES and raw_name in IGNORED_LINKER_DATA_DYNSYMS:
            continue

        # Accept the ELF version definition marker symbol ONLY as OBJECT GLOBAL DEFAULT ABS LYNX_1.0.
        if (
            ndx == "ABS"
            and sym_type == "OBJECT"
            and bind == "GLOBAL"
            and vis == "DEFAULT"
            and raw_name in (
                EXPECTED_ELF_VERSION_NODE,
                f"{EXPECTED_ELF_VERSION_NODE}{EXPECTED_DEFAULT_VERSION_SUFFIX}",
            )
        ):
            vs = versym.get(sym_num)
            if expected_ver_idx is not None and vs is not None:
                if vs[1] or vs[0] not in (1, expected_ver_idx):
                    non_lynx.append(f"{sym_type} {bind} {vis} {ndx} {raw_name} [versym={vs}]")
            continue

        # Exported Lynx API functions MUST be:
        #   - Type == FUNC (rejects STT_OBJECT in .text, IFUNC, NOTYPE, TLS, etc.)
        #   - Bind == GLOBAL (rejects WEAK, LOCAL, UNIQUE)
        #   - Vis  == DEFAULT (rejects HIDDEN, PROTECTED, INTERNAL)
        #   - Ndx  is numeric section index (rejects ABS, COM, UND)
        #   - Name == lynx_*@@LYNX_1.0 (default version, no extra '@')
        #   - .gnu.version[sym_num] == (expected_ver_idx, hidden=False, "LYNX_1.0")
        if (
            sym_type == "FUNC"
            and bind == "GLOBAL"
            and vis == "DEFAULT"
            and ndx.isdigit()
            and raw_name.endswith(EXPECTED_DEFAULT_VERSION_SUFFIX)
        ):
            base = raw_name[: -len(EXPECTED_DEFAULT_VERSION_SUFFIX)]
            vs = versym.get(sym_num)
            if (
                base.startswith("lynx_")
                and "@" not in base
                and expected_ver_idx is not None
                and vs == (expected_ver_idx, False, EXPECTED_ELF_VERSION_NODE)
            ):
                if base in seen_lynx:
                    non_lynx.append(f"DUPLICATE {sym_type} {bind} {vis} {ndx} {raw_name}")
                else:
                    seen_lynx.add(base)
                    defined_lynx.append(base)
                continue

        non_lynx.append(f"{sym_type} {bind} {vis} {ndx} {raw_name}")

    defined_lynx.sort()
    bad_undef = sorted(set(bad_undef))
    has_valid_verdef = (expected_ver_idx is not None) and not version_errors
    return defined_lynx, non_lynx, bad_undef, has_valid_verdef, version_errors


def audit_shared_library(
    so_path: Path,
    header_exports: List[str],
    cmake_exports: List[str],
    errors: List[str],
    verbose: bool,
) -> int:
    if header_exports != cmake_exports:
        only_hdr = sorted(set(header_exports) - set(cmake_exports))
        only_cm = sorted(set(cmake_exports) - set(header_exports))
        errors.append(
            f"lynx.h ({len(header_exports)}) vs cmake/c_api.cmake ({len(cmake_exports)}) "
            f"manifest drift! only_hdr={only_hdr[:5]} only_cmake={only_cm[:5]}"
        )

    dynsym_text = run_cmd(["readelf", "--dyn-syms", "-W", str(so_path)])
    version_text = run_cmd(["readelf", "-V", "-W", str(so_path)])
    defined_lynx, non_lynx, bad_undef, has_valid_verdef, ver_errors = parse_shared_readelf(
        dynsym_text, version_text, arm64=verify_arm64_elf(so_path, linked=True)
    )

    if not has_valid_verdef:
        for ve in ver_errors:
            errors.append(f"{so_path.name}: {ve}")
    if defined_lynx != header_exports:
        missing = sorted(set(header_exports) - set(defined_lynx))
        extra = sorted(set(defined_lynx) - set(header_exports))
        errors.append(
            f"{so_path.name}: export mismatch (got {len(defined_lynx)}, expected {len(header_exports)}); "
            f"missing={missing[:5]} extra={extra[:5]}"
        )
    if non_lynx:
        errors.append(f"{so_path.name}: unexpected/unversioned/non-FUNC dynamic exports: {non_lynx[:10]}")
    for bad in bad_undef:
        errors.append(f"{so_path.name}: forbidden dynamic C++ runtime/RTTI import '{bad}'")

    if verbose:
        print(
            f"  [SHARED ABI ] {so_path.name:42s} exports={len(defined_lynx)}/{len(header_exports)} "
            f"non_lynx={len(non_lynx)} bad_undef={len(bad_undef)}"
        )
    return len(defined_lynx)


def build_symbol_tier_map(
    objs_by_tier: Dict[str, List[Path]],
    errors: List[str],
) -> Dict[str, str]:
    """Build exact demangled-symbol -> ISA-tier map across ALL tiers (incl. BASELINE & SCALAR)."""
    sym_to_tier: Dict[str, str] = {}
    norm_to_tier: Dict[str, str] = {}
    for tier, objs in objs_by_tier.items():
        for obj in objs:
            nm_out = run_cmd(["nm", "-C", "--defined-only", str(obj)])
            for line in nm_out.splitlines():
                parts = line.split(None, 2)
                if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                    sym = parts[2]
                    if sym.startswith(".L"):
                        continue
                    prev = sym_to_tier.get(sym)
                    if prev is not None and prev != tier:
                        errors.append(
                            f"Symbol '{sym}' defined in conflicting ISA tiers: {prev} vs {tier}"
                        )
                        continue
                    nsym = normalize_clone_name(sym)
                    nprev = norm_to_tier.get(nsym)
                    if nprev is not None and nprev != tier:
                        errors.append(
                            f"Symbol '{sym}' (canonical '{nsym}') defined in conflicting ISA tiers: "
                            f"{nprev} vs {tier}"
                        )
                        continue
                    sym_to_tier[sym] = tier
                    norm_to_tier[nsym] = tier
    return sym_to_tier


def audit_disassembly_by_symbol_tier(
    label: str,
    dis_text: str,
    sym_to_tier: Dict[str, str],
    errors: List[str],
    default_unmapped_tier: str = "BASELINE",
) -> Tuple[int, int]:
    norm_to_tier: Dict[str, str] = {}
    ambiguous_norms: Set[str] = set()
    for k, t in sym_to_tier.items():
        nk = normalize_clone_name(k)
        prev = norm_to_tier.get(nk)
        if prev is not None and prev != t:
            ambiguous_norms.add(nk)
            errors.append(f"{label}: ambiguous canonical symbol ownership for '{nk}': {prev} vs {t}")
        else:
            norm_to_tier[nk] = t

    cur_sec = ".text"
    cur_sym = ""
    insn_count = 0
    leaks = 0
    for line in dis_text.splitlines():
        ms = SEC_HDR_RE.match(line)
        if ms:
            cur_sec = ms.group(1)
            cur_sym = ""
            continue
        mh = SYM_HDR_RE.match(line)
        if mh:
            cur_sym = mh.group(1)
            continue
        # Only skip PLT stubs inside .plt* sections, and CRT glue outside library symbol ownership.
        if cur_sec.startswith(".plt") and cur_sym.endswith("@plt"):
            continue
        if cur_sym not in sym_to_tier:
            if (cur_sym == "_init" and cur_sec == ".init") or (cur_sym == "_fini" and cur_sec == ".fini"):
                continue
            if cur_sym in CRT_TEXT_SKIP_SYMS and cur_sec == ".text":
                continue
        m = INSN_RE.match(line)
        if not m:
            continue
        raw = [int(b, 16) for b in m.group(1).split()]
        code = m.group(2).split("#")[0].split("<")[0].strip()
        mnem = parse_mnemonic(code)
        if not mnem:
            continue
        if mnem in ("(bad)", ".byte"):
            leaks += 1
            if leaks <= 5:
                errors.append(f"{label}: bad instruction encoding '{mnem}' in <{cur_sym}>: {line.strip()}")
            continue
        insn_count += 1
        tier = resolve_symbol_tier(cur_sym, sym_to_tier, norm_to_tier, ambiguous_norms, default_unmapped_tier)
        reason = check_instruction(tier, raw, mnem, code)
        if reason is not None:
            leaks += 1
            if leaks <= 5:
                errors.append(f"{label}: {reason} in <{cur_sym}>: {line.strip()}")
    return insn_count, leaks


def audit_linked_elf(
    elf_path: Path,
    sym_to_tier: Dict[str, str],
    errors: List[str],
    verbose: bool,
    is_library_so: bool,
    arm: bool = False,
) -> int:
    if arm:
        if not verify_arm64_elf(elf_path, linked=True):
            errors.append(f"{elf_path}: expected AArch64 ET_EXEC or ET_DYN")
            return 0
        dis = run_cmd([find_arm64_objdump() or "objdump", "-d", "-C", str(elf_path)])
        default = "BASELINE" if is_library_so else "HOST_BASELINE"
        return audit_arm_disassembly(elf_path.name, dis, default, errors, sym_to_tier)[0]
    elf_err = verify_x86_64_linked_elf(elf_path)
    if elf_err is not None:
        errors.append(f"{elf_path.name}: {elf_err}")
        return 0
    dis = run_cmd(["objdump", "-d", "-C", "--show-raw-insn", "--insn-width=16", str(elf_path)])
    # Inside liblynx.so, every unmapped symbol MUST still obey strict 0-SIMD BASELINE;
    # inside external/test executables, mapped library symbols obey exact library tiers
    # (0-SIMD BASELINE/SCALAR + SIMD leaves) while test harness main() obeys HOST_BASELINE.
    default_tier = "BASELINE" if is_library_so else "HOST_BASELINE"
    insn_count, leaks = audit_disassembly_by_symbol_tier(
        elf_path.name, dis, sym_to_tier, errors, default_unmapped_tier=default_tier
    )
    if insn_count == 0:
        errors.append(f"{elf_path.name}: decoded 0 machine instructions in linked ELF")
    if verbose:
        print(f"  [LINKED ELF ] {elf_path.name:42s} insns={insn_count:7d} leaks={leaks}")
    return insn_count


def run_self_test() -> int:
    failures: List[str] = []

    for header, expected in (
        (struct.pack("<II", 0xFEEDFACF, 0x0100000C), True),
        (struct.pack("<II", 0xFEEDFACF, 0x01000007), False),  # Intel macOS
        (struct.pack("<II", 0xFEEDFACE, 0x0100000C), False),
        (struct.pack(">II", 0xFEEDFACF, 0x0100000C), False),
        (b"\x7fELF" + bytes(16), False),
        (b"\xcf\xfa\xed\xfe", False),
    ):
        if is_mach_arm64(header) != expected:
            failures.append(f"Incorrect Mach-O classification for {header.hex()}")

    # Exercise Darwin disassembly, including linked symbol ownership, without Xcode.
    if ARM_TIERS != {"NEON", "ARM_SHA2", "ARM_SHA3"}:
        failures.append("Incorrect ARM SIMD tier set")
    for owner, insn in (
        ("NEON", "4e011800 tbl.16b v0, { v0 }, v1"),
        ("ARM_SHA2", "5e024020 sha256h.4s q0, q1, v2"),
        ("ARM_SHA3", "ce020c20 eor3.16b v0, v1, v2, v3"),
    ):
        fixture = f"0000000000000000 <_kernel>:\n  0: {insn} ; comment"
        for tier in ARM_TIERS | {"BASELINE", "SCALAR"}:
            legal = tier == owner or (owner == "NEON" and tier in ARM_TIERS)
            errs: List[str] = []
            audit_arm_disassembly("mach", fixture, "MACH_HOST", errs, {"_kernel": tier})
            if bool(errs) == legal:
                failures.append(f"Mach-O {tier} classification of {insn}: {errs}")
        errs = []
        audit_arm_disassembly("mach", "0: 3dc003e1 ldr q1, [sp]\n4: 54ffffe1 b.ne 0x0 ; loop",
                              owner, errs)
        if len(errs) != 1 or "inner-loop Q" not in errs[0]:
            failures.append(f"Mach-O {owner} missed loop spill")

    for tier, mnemonic, ops, legal in (
        ("BASELINE", "ldr", "d31, [sp]", False),
        ("BASELINE", "mrs", "x0, fpcr", False),
        ("SCALAR", "ptrue", "p1.b", False),
        ("ARM_SHA2", "aese", "v1.16b, v2.16b", False),
        ("SCALAR", "add", "v1.4s, v2.4s, v3.4s", False),
        ("ARM_SHA2", "sha256h", "q1, q2, v0.4s", True),
        ("ARM_SHA2", "eor3", "v1.16b, v2.16b, v3.16b, v4.16b", False),
        ("ARM_SHA3", "eor3", "v1.16b, v2.16b, v3.16b, v4.16b", True),
        ("ARM_SHA3", "sha256su0", "v1.4s, v2.4s", False),
        ("ARM_SHA3", "eor3", "z1.d, z1.d, z2.d, z3.d", False),
    ):
        if (check_arm_instruction(tier, mnemonic, ops) is None) != legal:
            failures.append(f"{tier} ARM instruction check: {mnemonic}")
    if not arm_loop_spills({0: "ldr q1, [sp]", 4: "cbnz x0, 0"}):
        failures.append("missed ARM Q spill")
    if not arm_loop_spills({0: "mov x29, sp", 4: "stp q0, q1, [x29, #32]", 8: "b.ne 4"}):
        failures.append("missed ARM frame-pointer Q spill")
    if arm_loop_spills({0: "mov x29, x0", 4: "ldp q0, q1, [x29]", 8: "b.ne 4"}):
        failures.append("ARM general register x29 mistaken for a frame pointer")
    if arm_loop_spills({0: "str q1, [sp]", 4: "add x0, x0, x1", 8: "b.ne 4"}):
        failures.append("ARM prologue outside loop")

    def expect_ok(tier: str, raw: List[int], mnem: str, code: str, label: str) -> None:
        res = check_instruction(tier, raw, mnem, code)
        if res is not None:
            failures.append(f"[expected PASS] {label}: got rejection '{res}'")

    def expect_fail(tier: str, raw: List[int], mnem: str, code: str, label: str) -> None:
        res = check_instruction(tier, raw, mnem, code)
        if res is None:
            failures.append(f"[expected FAIL] {label}: unexpectedly accepted")

    # 1. Positive and negative instruction fixtures across ALL x86-64 tiers (real MC encodings).
    expect_ok("SCALAR", [0x48, 0x31, 0xC0], "xor", "xor %rax,%rax", "SCALAR GPR xor")
    expect_ok("SCALAR", [0x8F, 0x00], "popq", "popq (%rax)", "SCALAR POP r/m (0x8F /0) allowed")
    expect_ok("BASELINE", [0x8F, 0x00], "popq", "popq (%rax)", "BASELINE POP r/m (0x8F /0) allowed")
    expect_ok("BASELINE", [0x41, 0x8F, 0x00], "popq", "popq (%r8)", "BASELINE REX POP r/m allowed")
    expect_fail("SCALAR", [0x0F, 0x57, 0xC0], "xorps", "xorps %xmm0,%xmm0", "SCALAR XMM xorps banned")
    expect_fail("SCALAR", [0x0F, 0x77], "emms", "emms", "SCALAR implicit MMX emms banned")
    expect_ok("BASELINE", [0x48, 0x31, 0xC0], "xor", "xor %rax,%rax", "BASELINE GPR xor")
    expect_fail("BASELINE", [0x0F, 0x57, 0xC0], "xorps", "xorps %xmm0,%xmm0", "BASELINE strict 0-SIMD xorps banned")
    expect_fail("BASELINE", [0x0F, 0x77], "emms", "emms", "BASELINE implicit MMX emms banned")
    expect_ok("HOST_BASELINE", [0x0F, 0x57, 0xC0], "xorps", "xorps %xmm0,%xmm0", "HOST_BASELINE SSE2 allowed")
    expect_fail("BASELINE", [0x66, 0x0F, 0x38, 0x00, 0xC1], "pshufb", "pshufb %xmm1,%xmm0", "BASELINE SSSE3 banned")
    expect_fail("BASELINE", [0xF3, 0x0F, 0xBC, 0xC0], "tzcnt", "tzcnt %eax,%eax", "BASELINE tzcnt banned")
    expect_fail("BASELINE", [0xF3, 0x0F, 0xB8, 0xC0], "popcnt", "popcnt %eax,%eax", "BASELINE popcnt banned")
    expect_fail("BASELINE", [0xC4, 0xE2, 0x78, 0x49, 0x00], "ldtilecfg", "ldtilecfg (%rax)", "BASELINE ldtilecfg banned")
    expect_fail("BASELINE", [0x0F, 0xAE, 0x30], "xsaveopt", "xsaveopt (%rax)", "BASELINE xsaveopt banned")
    expect_fail("BASELINE", [0x0F, 0x0F, 0xC1, 0x9E], "pfadd", "pfadd %mm1,%mm0", "BASELINE 3DNow! pfadd banned")

    expect_ok("SSSE3", [0x66, 0x0F, 0x38, 0x00, 0xC1], "pshufb", "pshufb %xmm1,%xmm0", "SSSE3 pshufb allowed")
    expect_fail("SSSE3", [0xC5, 0xF5, 0xEF, 0xC1], "vpxor", "vpxor %ymm1,%ymm1,%ymm0", "SSSE3 VEX banned")
    expect_fail("SSSE3", [0xC5, 0xF8, 0x77], "vzeroupper", "vzeroupper", "SSSE3 vzeroupper banned")
    expect_fail("SSSE3", [0xF3, 0x0F, 0xB8, 0xC0], "popcnt", "popcnt %eax,%eax", "SSSE3 popcnt banned")
    expect_fail("SSSE3", [0x0F, 0x0F, 0xC1, 0x9E], "pfadd", "pfadd %mm1,%mm0", "SSSE3 3DNow! pfadd banned")

    expect_ok("AVX2", [0xC5, 0xF5, 0xEF, 0xC1], "vpxor", "vpxor %ymm1,%ymm1,%ymm0", "AVX2 vpxor allowed")
    expect_ok("AVX2", [0xC4, 0xE2, 0x75, 0x01, 0xC1], "vphaddw", "vphaddw %ymm1,%ymm1,%ymm0", "AVX2 vphaddw allowed")
    expect_fail("AVX2", [0xC4, 0xE2, 0x75, 0xCF, 0xC1], "vgf2p8mulb", "vgf2p8mulb %ymm1,%ymm1,%ymm0", "AVX2 GFNI banned")
    expect_fail("AVX2", [0x66, 0x0F, 0x3A, 0x44, 0xC1, 0x00], "pclmulqdq", "pclmulqdq $0x0,%xmm1,%xmm0", "AVX2 pclmul banned")
    expect_fail("AVX2", [0xF3, 0x0F, 0xB8, 0xC0], "popcnt", "popcnt %eax,%eax", "AVX2 popcnt banned")
    expect_fail("AVX2", [0x62, 0xF1, 0x75, 0x48, 0xEF, 0xC1], "vpxord", "vpxord %zmm1,%zmm1,%zmm0", "AVX2 EVEX banned")
    expect_fail("AVX2", [0x8F, 0xE8, 0x78, 0xC2, 0xC1, 0x01], "vprotd", "vprotd $1,%xmm1,%xmm0", "AVX2 XOP vprotd banned")
    expect_fail("AVX2", [0x8F, 0xE8, 0x70, 0xA2, 0xC2, 0x30], "vpcmov", "vpcmov %xmm3,%xmm2,%xmm1,%xmm0", "AVX2 XOP vpcmov banned")
    expect_fail("AVX2", [0x8F, 0xE8, 0x70, 0xCC, 0xC2, 0x00], "vpcomb", "vpcomb $0,%xmm2,%xmm1,%xmm0", "AVX2 XOP vpcomb banned")
    expect_fail("AVX2", [0x0F, 0xAE, 0x30], "xsaveopt", "xsaveopt (%rax)", "AVX2 xsaveopt banned")
    expect_fail("AVX2", [0x0F, 0x0F, 0xC1, 0x9E], "pfadd", "pfadd %mm1,%mm0", "AVX2 3DNow! pfadd banned")
    expect_fail("AVX2", [0xC4, 0xE2, 0x78, 0x49, 0x00], "ldtilecfg", "ldtilecfg (%rax)", "AVX2 AMX ldtilecfg banned")
    expect_fail("AVX2", [0xC4, 0xE2, 0x79, 0x49, 0x00], "sttilecfg", "sttilecfg (%rax)", "AVX2 AMX sttilecfg banned")

    expect_ok("AVX2_GFNI", [0xC4, 0xE2, 0x75, 0xCF, 0xC1], "vgf2p8mulb", "vgf2p8mulb %ymm1,%ymm1,%ymm0", "AVX2_GFNI vgf2p8mulb allowed")
    expect_ok("AVX2_GFNI", [0x66, 0x0F, 0x3A, 0x44, 0xC1, 0x00], "pclmulqdq", "pclmulqdq $0x0,%xmm1,%xmm0", "AVX2_GFNI 128b pclmul allowed")
    expect_fail("AVX2_GFNI", [0xC4, 0xE3, 0x75, 0x44, 0xC1, 0x00], "vpclmulqdq", "vpclmulqdq $0x0,%ymm1,%ymm1,%ymm0", "AVX2_GFNI 256b vpclmul banned")
    expect_fail("AVX2_GFNI", [0x62, 0xF2, 0x75, 0x48, 0xCF, 0xC1], "vgf2p8mulb", "vgf2p8mulb %zmm1,%zmm1,%zmm0", "AVX2_GFNI EVEX banned")
    expect_fail("AVX2_GFNI", [0x8F, 0xE8, 0x78, 0xC2, 0xC1, 0x01], "vprotd", "vprotd $1,%xmm1,%xmm0", "AVX2_GFNI XOP vprotd banned")

    expect_ok("AVX512", [0x62, 0xF1, 0x75, 0x48, 0xEF, 0xC1], "vpxord", "vpxord %zmm1,%zmm1,%zmm0", "AVX512 vpxord allowed")
    expect_ok("AVX512", [0x62, 0xF2, 0x7D, 0x49, 0x8B, 0xC8], "vpcompressd", "vpcompressd %zmm1,%zmm0{%k1}", "AVX512F vpcompressd allowed")
    expect_ok("AVX512", [0x62, 0xF2, 0xFD, 0x49, 0x8B, 0xC8], "vpcompressq", "vpcompressq %zmm1,%zmm0{%k1}", "AVX512F vpcompressq allowed")
    expect_fail("AVX512", [0x62, 0xF2, 0x7D, 0x49, 0x63, 0xC8], "vpcompressb", "vpcompressb %zmm1,%zmm0{%k1}", "AVX512 VBMI2 vpcompressb banned")
    expect_fail("AVX512", [0x66, 0x0F, 0x3A, 0x44, 0xC1, 0x00], "pclmulqdq", "pclmulqdq $0x0,%xmm1,%xmm0", "AVX512 128b pclmul banned")
    expect_fail("AVX512", [0x62, 0xF2, 0x75, 0x48, 0xCF, 0xC1], "vgf2p8mulb", "vgf2p8mulb %zmm1,%zmm1,%zmm0", "AVX512 GFNI banned")
    expect_fail("AVX512", [0x62, 0xF2, 0x7D, 0x48, 0xC4, 0xC1], "vpconflictd", "vpconflictd %zmm1,%zmm0", "AVX512 CD vpconflictd banned")
    expect_fail("AVX512", [0x62, 0xF2, 0x7D, 0x48, 0x44, 0xC1], "vplzcntd", "vplzcntd %zmm1,%zmm0", "AVX512 CD vplzcntd banned")
    expect_fail("AVX512", [0x62, 0xF2, 0x7D, 0x48, 0xC8, 0xC1], "vexp2ps", "vexp2ps %zmm1,%zmm0", "AVX512 ER vexp2ps banned")
    expect_fail("AVX512", [0x62, 0xF2, 0x7D, 0x48, 0xCA, 0xC1], "vrcp28ps", "vrcp28ps %zmm1,%zmm0", "AVX512 ER vrcp28ps banned")
    expect_fail("AVX512", [0x62, 0xF2, 0x5F, 0x48, 0x9A, 0x00], "v4fmaddps", "v4fmaddps (%rax),%zmm4,%zmm0", "AVX512 4FMAPS banned")
    expect_fail("AVX512", [0x62, 0xF2, 0x5F, 0x48, 0x52, 0x00], "vp4dpwssd", "vp4dpwssd (%rax),%zmm4,%zmm0", "AVX512 4VNNIW banned")
    expect_fail("AVX512", [0x62, 0xF3, 0x74, 0x48, 0xC2, 0xCA, 0x00], "vcmpeqph", "vcmpeqph %zmm2,%zmm1,%k1", "AVX512 FP16 vcmpeqph alias banned")
    expect_fail("AVX512", [0x62, 0xF5, 0xF6, 0x08, 0x2A, 0x10], "vcvtsi2shq", "vcvtsi2shq (%rax),%xmm1,%xmm2", "AVX512 FP16 vcvtsi2shq banned")
    expect_fail("AVX512", [0x62, 0xF5, 0xF6, 0x08, 0x7B, 0x10], "vcvtusi2shq", "vcvtusi2shq (%rax),%xmm1,%xmm2", "AVX512 FP16 vcvtusi2shq banned")
    expect_fail("AVX512", [0x62, 0xF5, 0xFD, 0x28, 0x5A, 0x00], "vcvtpd2phy", "vcvtpd2phy (%rax),%xmm0", "AVX512 FP16 vcvtpd2phy banned")
    expect_fail("AVX512", [0x62, 0xF5, 0x7D, 0x08, 0x1D, 0x00], "vcvtps2phxx", "vcvtps2phxx (%rax),%xmm0", "AVX512 FP16 vcvtps2phxx banned")
    expect_fail("AVX512", [0x62, 0xF5, 0x7D, 0x28, 0x1D, 0x00], "vcvtps2phxy", "vcvtps2phxy (%rax),%xmm0", "AVX512 FP16 vcvtps2phxy banned")
    expect_fail("AVX512", [0x62, 0xF3, 0x7C, 0x48, 0x66, 0x08, 0x00], "vfpclassphz", "vfpclassphz $0,(%rax),%k1", "AVX512 FP16 vfpclassphz banned")
    expect_fail("AVX512", [0x8F, 0xE8, 0x78, 0xC2, 0xC1, 0x01], "vprotd", "vprotd $1,%xmm1,%xmm0", "AVX512 XOP vprotd banned")
    expect_fail("AVX512", [0x8F, 0xE8, 0x70, 0xA2, 0xC2, 0x30], "vpcmov", "vpcmov %xmm3,%xmm2,%xmm1,%xmm0", "AVX512 XOP vpcmov banned")
    expect_fail("AVX512", [0x0F, 0xAE, 0x30], "xsaveopt", "xsaveopt (%rax)", "AVX512 xsaveopt banned")
    expect_fail("AVX512", [0x0F, 0x0F, 0xC1, 0x9E], "pfadd", "pfadd %mm1,%mm0", "AVX512 3DNow! pfadd banned")
    expect_fail("AVX512", [0x62, 0xF2, 0x75, 0x48, 0x8D, 0xC1], "vpermb", "vpermb %zmm1,%zmm1,%zmm0", "AVX512 VBMI vpermb banned")
    expect_fail("AVX512", [0xF3, 0x0F, 0xB8, 0xC0], "popcnt", "popcnt %eax,%eax", "AVX512 popcnt banned")

    expect_ok("AVX512_GFNI", [0x62, 0xF2, 0x75, 0x48, 0xCF, 0xC1], "vgf2p8mulb", "vgf2p8mulb %zmm1,%zmm1,%zmm0", "AVX512_GFNI vgf2p8mulb allowed")
    expect_ok("AVX512_GFNI", [0x62, 0xF3, 0x75, 0x48, 0x44, 0xC1, 0x00], "vpclmulqdq", "vpclmulqdq $0x0,%zmm1,%zmm1,%zmm0", "AVX512_GFNI vpclmulqdq allowed")
    expect_ok("AVX512_GFNI", [0x62, 0xF2, 0x7D, 0x49, 0x8B, 0xC8], "vpcompressd", "vpcompressd %zmm1,%zmm0{%k1}", "AVX512_GFNI vpcompressd allowed")
    expect_ok("AVX512_GFNI", [0x62, 0xF2, 0xFD, 0x49, 0x8B, 0xC8], "vpcompressq", "vpcompressq %zmm1,%zmm0{%k1}", "AVX512_GFNI vpcompressq allowed")
    expect_fail("AVX512_GFNI", [0x62, 0xF2, 0x7D, 0x48, 0xC4, 0xC1], "vpconflictd", "vpconflictd %zmm1,%zmm0", "AVX512_GFNI CD vpconflictd banned")
    expect_fail("AVX512_GFNI", [0x62, 0xF3, 0x74, 0x48, 0xC2, 0xCA, 0x00], "vcmpeqph", "vcmpeqph %zmm2,%zmm1,%k1", "AVX512_GFNI FP16 vcmpeqph banned")
    expect_fail("AVX512_GFNI", [0x62, 0xF5, 0xF6, 0x08, 0x2A, 0x10], "vcvtsi2shq", "vcvtsi2shq (%rax),%xmm1,%xmm2", "AVX512_GFNI FP16 vcvtsi2shq banned")
    expect_fail("AVX512_GFNI", [0x62, 0xF5, 0xF6, 0x08, 0x7B, 0x10], "vcvtusi2shq", "vcvtusi2shq (%rax),%xmm1,%xmm2", "AVX512_GFNI FP16 vcvtusi2shq banned")
    expect_fail("AVX512_GFNI", [0x62, 0xF5, 0x7D, 0x08, 0x1D, 0x00], "vcvtps2phxx", "vcvtps2phxx (%rax),%xmm0", "AVX512_GFNI FP16 vcvtps2phxx banned")
    expect_fail("AVX512_GFNI", [0x62, 0xF5, 0x7D, 0x28, 0x1D, 0x00], "vcvtps2phxy", "vcvtps2phxy (%rax),%xmm0", "AVX512_GFNI FP16 vcvtps2phxy banned")
    expect_fail("AVX512_GFNI", [0x8F, 0xE8, 0x78, 0xC2, 0xC1, 0x01], "vprotd", "vprotd $1,%xmm1,%xmm0", "AVX512_GFNI XOP vprotd banned")
    expect_fail("AVX512_GFNI", [0x0F, 0xAE, 0x30], "xsaveopt", "xsaveopt (%rax)", "AVX512_GFNI xsaveopt banned")
    expect_fail("AVX512_GFNI", [0x0F, 0x0F, 0xC1, 0x9E], "pfadd", "pfadd %mm1,%mm0", "AVX512_GFNI 3DNow! pfadd banned")
    expect_fail("AVX512_GFNI", [0xC4, 0xE2, 0x78, 0x49, 0x00], "ldtilecfg", "ldtilecfg (%rax)", "AVX512_GFNI AMX ldtilecfg banned")
    expect_fail("AVX512_GFNI", [0xC4, 0xE2, 0x79, 0x49, 0x00], "sttilecfg", "sttilecfg (%rax)", "AVX512_GFNI AMX sttilecfg banned")
    expect_fail("AVX512_GFNI", [0x62, 0xF2, 0x75, 0x48, 0xDC, 0xC1], "vaesenc", "vaesenc %zmm1,%zmm1,%zmm0", "AVX512_GFNI vaesenc banned")
    expect_fail("AVX512_GFNI", [0xF3, 0x0F, 0xB8, 0xC0], "popcnt", "popcnt %eax,%eax", "AVX512_GFNI popcnt banned")

    # 2. Linked-ELF per-symbol-tier, stepwise nested clone, and section-aware skip checks.
    sym_map = {
        "lynx_internal::xor_diff_avx2": "AVX2",
        "lynx_internal::xor_diff_scalar": "SCALAR",
        "helper": "AVX2_GFNI",
        "helper.constprop.0": "SCALAR",
        "ly::scalar(unsigned char*)": "SCALAR",
    }
    good_dis = (
        "Disassembly of section .text:\n"
        "0000000000001000 <lynx_internal::xor_diff_avx2>:\n"
        "  1000:\tc5 f5 ef c1\tvpxor %ymm1,%ymm1,%ymm0\n"
        "0000000000001020 <lynx_internal::xor_diff_scalar>:\n"
        "  1020:\t48 31 c0\txor %rax,%rax\n"
        "0000000000001040 <helper [clone .cold]>:\n"
        "  1040:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001050 <helper.constprop.1.cold>:\n"
        "  1050:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001060 <helper.constprop.0.cold>:\n"
        "  1060:\t48 31 c0\txor %rax,%rax\n"
    )
    errs: List[str] = []
    _, leaks = audit_disassembly_by_symbol_tier("selftest_good", good_dis, sym_map, errs)
    if leaks != 0 or errs:
        failures.append(f"Linked good fixture unexpectedly failed: {errs}")

    # Verify nested clones resolve to nearest parent (SCALAR, NOT AVX2_GFNI),
    # unnumbered .part/.isra/.constprop/.lto_priv DO NOT inherit AVX2_GFNI,
    # forged clone-like suffixes DO NOT inherit AVX2_GFNI, and _init in .text is NOT skipped!
    bad_dis = (
        "Disassembly of section .text:\n"
        "0000000000001000 <lynx_internal::xor_diff_avx2>:\n"
        "  1000:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001020 <ly::scalar(unsigned char*) [clone .cold]>:\n"
        "  1020:\t0f 57 c0\txorps %xmm0,%xmm0\n"
        "0000000000001030 <helper.constprop.0.cold>:\n"
        "  1030:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001038 <helper [clone .constprop.0] [clone .cold]>:\n"
        "  1038:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001040 <helper.part>:\n"
        "  1040:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001048 <helper.isra>:\n"
        "  1048:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001050 <helper.constprop>:\n"
        "  1050:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001058 <helper.lto_priv>:\n"
        "  1058:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001060 <helper.participant>:\n"
        "  1060:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001068 <helper.colder>:\n"
        "  1068:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001070 <helper.isra_not_a_clone>:\n"
        "  1070:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001078 <helper.constprop123>:\n"
        "  1078:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
        "0000000000001080 <_init>:\n"
        "  1080:\tc4 e2 75 cf c1\tvgf2p8mulb %ymm1,%ymm1,%ymm0\n"
    )
    errs = []
    _, leaks = audit_disassembly_by_symbol_tier("selftest_bad", bad_dis, sym_map, errs)
    if leaks != 13:
        failures.append(f"Linked bad fixture expected 13 leaks, got {leaks}: {errs}")

    # 3. Fail-closed readelf --dyn-syms -W + readelf -V -W export & GNU version checks.
    re_ver_good = (
        "Version symbols section '.gnu.version' contains 5 entries:\n"
        "  000:   0 (*local*)       3 (GLIBC_2.2.5)   2 (LYNX_1.0)      2 (LYNX_1.0)\n"
        "  004:   1 (*global*)\n"
        "\n"
        "Version definition section '.gnu.version_d' contains 2 entries:\n"
        "  000000: Rev: 1  Flags: BASE  Index: 1  Cnt: 1  Name: liblynx.so.1\n"
        "  0x001c: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: LYNX_1.0\n"
    )
    re_dynsym_good = (
        "Symbol table '.dynsym' contains 5 entries:\n"
        "   Num:    Value          Size Type    Bind   Vis      Ndx Name\n"
        "     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND\n"
        "     1: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND free@GLIBC_2.2.5 (3)\n"
        "     2: 0000000000000000     0 OBJECT  GLOBAL DEFAULT  ABS LYNX_1.0\n"
        "     3: 0000000000001100    32 FUNC    GLOBAL DEFAULT   15 lynx_abi_version@@LYNX_1.0\n"
        "     4: 0000000000002000     0 NOTYPE  GLOBAL DEFAULT   25 _end\n"
    )
    lynx_syms, non_lynx, bad_undef, has_verdef, ver_errs = parse_shared_readelf(re_dynsym_good, re_ver_good)
    if lynx_syms != ["lynx_abi_version"] or non_lynx or bad_undef or not has_verdef or ver_errs:
        failures.append(
            f"Shared readelf good fixture failed: lynx={lynx_syms} non_lynx={non_lynx} "
            f"bad_undef={bad_undef} has_verdef={has_verdef} ver_errs={ver_errs}"
        )

    # Missing .gnu.version_d / .gnu.version MUST reject literal @@LYNX_1.0 names!
    lynx_syms_nv, non_lynx_nv, _, has_verdef_nv, ver_errs_nv = parse_shared_readelf(re_dynsym_good, "")
    if has_verdef_nv or not ver_errs_nv or lynx_syms_nv or not non_lynx_nv:
        failures.append(
            f"Shared missing-verdef fixture unexpectedly passed: has_verdef={has_verdef_nv} "
            f"lynx={lynx_syms_nv} non_lynx={non_lynx_nv} ver_errs={ver_errs_nv}"
        )

    # STT_OBJECT in .text, IFUNC, WEAK, FUNC _end, hidden @LYNX_1.0, unversioned, bad ABS, forbidden undef.
    re_ver_bad = (
        "Version symbols section '.gnu.version' contains 11 entries:\n"
        "  000:   0 (*local*)       1 (*global*)      2 (LYNX_1.0)      2 (LYNX_1.0)\n"
        "  004:   2 (LYNX_1.0)      2 (LYNX_1.0)      2 (LYNX_1.0)      1 (*global*)\n"
        "  008:   2h(LYNX_1.0)      1 (*global*)      2 (LYNX_1.0)\n"
        "\n"
        "Version definition section '.gnu.version_d' contains 2 entries:\n"
        "  000000: Rev: 1  Flags: BASE  Index: 1  Cnt: 1  Name: liblynx.so.1\n"
        "  0x001c: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: LYNX_1.0\n"
    )
    re_dynsym_bad = (
        "Symbol table '.dynsym' contains 11 entries:\n"
        "   Num:    Value          Size Type    Bind   Vis      Ndx Name\n"
        "     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND\n"
        "     1: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND __gxx_personality_v0\n"
        "     2: 0000000000001100    32 FUNC    GLOBAL DEFAULT   15 lynx_abi_version@@LYNX_1.0\n"
        "     3: 0000000000001200    16 OBJECT  GLOBAL DEFAULT   15 lynx_verify@@LYNX_1.0\n"
        "     4: 0000000000001300    16 IFUNC   GLOBAL DEFAULT   15 lynx_locate@@LYNX_1.0\n"
        "     5: 0000000000001400    16 FUNC    WEAK   DEFAULT   15 lynx_correct@@LYNX_1.0\n"
        "     6: 0000000000001500    16 FUNC    GLOBAL DEFAULT   15 LYNX_extra@@LYNX_1.0\n"
        "     7: 0000000000001600    16 FUNC    GLOBAL DEFAULT   15 _end\n"
        "     8: 0000000000001700    16 FUNC    GLOBAL DEFAULT   15 lynx_encode@LYNX_1.0\n"
        "     9: 0000000000001800    16 FUNC    GLOBAL DEFAULT   15 lynx_digest\n"
        "    10: 0000000000000000     0 OBJECT  GLOBAL DEFAULT  ABS LYNX_1.0@@WRONG\n"
    )
    lynx_syms_b, non_lynx_b, bad_undef_b, has_verdef_b, _ = parse_shared_readelf(re_dynsym_bad, re_ver_bad)
    if (
        not has_verdef_b
        or lynx_syms_b != ["lynx_abi_version"]
        or len(non_lynx_b) != 8
        or bad_undef_b != ["__gxx_personality_v0"]
    ):
        failures.append(
            f"Shared readelf bad fixture mismatch: lynx={lynx_syms_b} non_lynx({len(non_lynx_b)})={non_lynx_b} "
            f"bad_undef={bad_undef_b}"
        )

    # 4. Single-config consistency check (reject mixed Release/Debug configs across targets/artifacts).
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "CMakeFiles" / "lynx.dir" / "Release" / "src" / "core").mkdir(parents=True)
        (root / "CMakeFiles" / "lynx.dir" / "Release" / "src" / "core" / "lynx_cpu.cpp.o").write_bytes(b"")
        (root / "Debug").mkdir(parents=True)
        (root / "Debug" / "liblynx.a").write_bytes(b"")
        try:
            resolve_build_config(root, None)
            failures.append("Mixed Release objects + Debug archive unexpectedly passed resolve_build_config()")
        except RuntimeError:
            pass

    # 5. ARMv8.0-A NEON instruction purity & AVX-512 innermost-loop %zmm spill checks.
    for ok_m, ok_ops in (
        ("eor", "v0.16b, v1.16b, v2.16b"),
        ("tbl", "v3.16b, { v0.16b }, v4.16b"),
        ("sri", "v1.4s, v2.4s, #7"),
        ("shl", "v2.4s, v2.4s, #25"),
        ("pmul", "v0.16b, v1.16b, v2.16b"),
        ("pmull", "v0.8h, v1.8b, v2.8b"),
        ("pmull2", "v0.8h, v1.16b, v2.16b"),
        ("fadd", "v0.4s, v1.4s, v2.4s"),
        ("fcvtl", "v0.4s, v1.4h"),
        ("fmov", "s0, w0"),
        ("fmov", "d0, x0"),
        ("cnt", "v0.16b, v1.16b"),
        ("umax", "v0.16b, v1.16b, v2.16b"),
        ("smin", "v0.16b, v1.16b, v2.16b"),
        ("abs", "v0.16b, v1.16b"),
    ):
        rsn = check_arm64_neon_instruction(ok_m, ok_ops)
        if rsn is not None:
            failures.append(f"ARMv8.0-A baseline NEON '{ok_m} {ok_ops}' unexpectedly failed: {rsn}")
    for bad_m, bad_ops in (
        ("sha256h", "q0, q1, v2.4s"),
        ("sha256su0", "v0.4s, v1.4s"),
        ("eor3", "v0.16b, v1.16b, v2.16b, v3.16b"),
        ("pmull", "v0.1q, v1.1d, v2.1d"),
        ("pmull2", "v0.1q, v1.2d, v2.2d"),
        ("crc32w", "w0, w1, w2"),
        ("crc32cx", "w0, w1, x2"),
        ("ldapr", "x0, [x1]"),
        ("fadd", "v0.8h, v1.8h, v2.8h"),
        ("fmul", "h0, h1, h2"),
        ("ldr", "z0, [x0]"),
        ("str", "p0, [x0]"),
        ("aese", "v0.16b, v1.16b"),
        ("udot", "v0.4s, v1.16b, v2.16b"),
        ("ptrue", "p0.b"),
        ("eor", "z0.d, z1.d, z2.d"),
        ("casal", "w0, w1, [x2]"),
        ("addsvl", "x0, x1, #0x1"),
        ("rdsvl", "x0, #0x1"),
        ("addspl", "x0, x1, #1"),
        ("rdspl", "x0, #1"),
        ("fmov", "h0, w0"),
        ("fmov", "w0, h0"),
        ("fmov", "v0.8h, #1.0"),
        ("frint32x", "d0, d1"),
        ("frint32z", "s0, s1"),
        ("frint64x", "v0.2d, v1.2d"),
        ("frint64z", "v0.4s, v1.4s"),
        ("retaa", ""),
        ("braa", "x0, x1"),
        ("pacia", "x0, x1"),
        ("pacga", "x0, x1, x2"),
        ("autia", "x0, x1"),
        ("xpaci", "x0"),
        ("irg", "x0, x1"),
        ("stg", "x0, [x1]"),
        ("ldg", "x0, [x1]"),
        ("setp", "[x0]!, x1!, x2"),
        ("setm", "[x0]!, x1!, x2"),
        ("sete", "[x0]!, x1!, x2"),
        ("umax", "w0, w1, w2"),
        ("smin", "x0, x1, x2"),
        ("cnt", "x0, x1"),
        ("ctz", "x0, x1"),
        ("abs", "w0, w1"),
        ("bc.eq", "0x40"),
        ("mrs", "x0, rndr"),
        ("mrs", "x0, rndrrs"),
        ("setffr", ""),
        ("rdffr", "p0.b"),
        ("wrffr", "p0.b"),
        ("addpl", "x1, x2, #4"),
    ):
        if check_arm64_neon_instruction(bad_m, bad_ops) is None:
            failures.append(f"Non-ARMv8.0-A instruction '{bad_m} {bad_ops}' unexpectedly passed")

    spill_loop_fixture = [
        (
            "hot_kernel",
            [
                (0x10, "vmovdqa64", "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa64 %zmm0,0x40(%rsp)", "10: prologue"),
                (0x20, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "20: xor0"),
                (0x28, "vpxord", "vpxord %zmm3,%zmm4,%zmm5", "vpxord %zmm3,%zmm4,%zmm5", "28: xor1"),
                (0x30, "vmovdqa64", "vmovdqa64 %zmm5,-0x38(%rsp)", "vmovdqa64 %zmm5,-0x38(%rsp)", "30: spill"),
                (0x38, "vpxord", "vpxord %zmm6,%zmm7,%zmm8", "vpxord %zmm6,%zmm7,%zmm8", "38: xor2"),
                (0x40, "jne", "jne 20", "jne 20 <hot_kernel+0x10>", "40: backedge"),
            ],
        )
    ]
    sp_hits = scan_avx512_hot_loop_zmm_spills(spill_loop_fixture)
    if len(sp_hits) != 1 or "30: spill" not in sp_hits[0][1]:
        failures.append(f"Expected exact 1 hot-loop %zmm spill hit (0x30), got {sp_hits}")

    indexed_spill_fixture = [
        (
            "indexed_spill_kernel",
            [
                (0x00, "movq", "movq %rsp,%rbp", "movq %rsp,%rbp", "00: fp"),
                (0x10, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "10: xor0"),
                (0x18, "vpxord", "vpxord %zmm3,%zmm4,%zmm5", "vpxord %zmm3,%zmm4,%zmm5", "18: xor1"),
                (0x20, "vmovdqa64", "vmovdqa64 %zmm5,0x40(%rsp,%rax,1)", "vmovdqa64 %zmm5,0x40(%rsp,%rax,1)", "20: idx_rsp"),
                (0x28, "vmovdqa64", "vmovdqa64 -0x40(%rbp,%rax,1),%zmm6", "vmovdqa64 -0x40(%rbp,%rax,1),%zmm6", "28: idx_rbp"),
                (0x30, "jne", "jne 10", "jne 10 <indexed_spill_kernel+0x10>", "30: backedge"),
            ],
        )
    ]
    idx_hits = scan_avx512_hot_loop_zmm_spills(indexed_spill_fixture)
    if len(idx_hits) != 2:
        failures.append(f"Expected 2 indexed %rsp/%rbp hot-loop spill hits, got {idx_hits}")

    if shutil.which("readelf") and find_arm64_objdump() is not None:
        with tempfile.TemporaryDirectory() as td_arm:
            text_bytes = struct.pack("<IIIIII", 0x04215820, 0x04BF5820, 0x1EE70000, 0x1E68C020, 0x252C9000, 0x04625081)
            shstrtab = b"\x00.text\x00.shstrtab\x00.symtab\x00.strtab\x00"
            shstrtab_padded = shstrtab + (b"\x00" * ((8 - (len(shstrtab) % 8)) % 8))
            strtab = b"\x00bad_post_v80\x00"
            strtab_padded = strtab + (b"\x00" * ((8 - (len(strtab) % 8)) % 8))
            sym0 = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
            sym1 = struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(text_bytes))
            symtab = sym0 + sym1
            off_text = 64
            off_shstr = off_text + len(text_bytes)
            off_str = off_shstr + len(shstrtab_padded)
            off_sym = off_str + len(strtab_padded)
            off_shdr = off_sym + len(symtab)
            e_ident = b"\x7fELF\x02\x01\x01\x00" + (b"\x00" * 8)
            ehdr = e_ident + struct.pack(
                "<HHIQQQIHHHHHH",
                1, 183, 1, 0, 0, off_shdr, 0, 64, 0, 0, 64, 5, 2
            )
            def shdr(name, stype, flags, addr, offset, size, link, info, align, entsize):
                return struct.pack("<IIQQQQIIQQ", name, stype, flags, addr, offset, size, link, info, align, entsize)
            shdrs = (
                shdr(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                + shdr(1, 1, 6, 0, off_text, len(text_bytes), 0, 0, 4, 0)
                + shdr(7, 3, 0, 0, off_shstr, len(shstrtab), 0, 0, 1, 0)
                + shdr(25, 3, 0, 0, off_str, len(strtab), 0, 0, 1, 0)
                + shdr(17, 2, 0, 0, off_sym, len(symtab), 3, 1, 8, 24)
            )
            elf_p = Path(td_arm) / "post_v80_neg.o"
            elf_p.write_bytes(ehdr + text_bytes + shstrtab_padded + strtab_padded + symtab + shdrs)
            arm_errs: List[str] = []
            arm_insns, arm_bad = audit_arm64_object(elf_p, arm_errs, False)
            if arm_insns != 6 or arm_bad != 6:
                failures.append(
                    f"ARM64 encoded ELF negative fixture expected (6 insns, 6 violations), "
                    f"got ({arm_insns}, {arm_bad}), errs={arm_errs}"
                )

    clean_outer_fixture = [
        (
            "outer_reload_only",
            [
                (0x10, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm0", "vmovdqa64 0x40(%rsp),%zmm0", "10: outer_load"),
                (0x20, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "20: inner0"),
                (0x28, "vpxord", "vpxord %zmm3,%zmm4,%zmm5", "vpxord %zmm3,%zmm4,%zmm5", "28: inner1"),
                (0x30, "vpxord", "vpxord %zmm6,%zmm7,%zmm8", "vpxord %zmm6,%zmm7,%zmm8", "30: inner2"),
                (0x38, "vpxord", "vpxord %zmm9,%zmm10,%zmm11", "vpxord %zmm9,%zmm10,%zmm11", "38: inner3"),
                (0x40, "jne", "jne 20", "jne 20 <outer_reload_only+0x10>", "40: inner_backedge"),
                (0x48, "jne", "jne 10", "jne 10 <outer_reload_only>", "48: outer_backedge"),
            ],
        )
    ]
    sp_clean = scan_avx512_hot_loop_zmm_spills(clean_outer_fixture)
    if sp_clean:
        failures.append(f"Outer-loop frame reload falsely flagged as innermost hot-loop spill: {sp_clean}")

    multi_backedge_short_fixture = [
        (
            "multi_backedge_hot",
            [
                (0x18, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "18: compute1"),
                (0x1c, "vpxord", "vpxord %zmm3,%zmm0,%zmm0", "vpxord %zmm3,%zmm0,%zmm0", "1c: compute2"),
                (0x20, "jne", "jne 18", "jne 18 <multi_backedge_hot>", "20: early_continue"),
                (0x28, "vmovdqa64", "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa64 %zmm0,0x40(%rsp)", "28: multi_spill"),
                (0x30, "jne", "jne 18", "jne 18 <multi_backedge_hot>", "30: tail_backedge"),
            ],
        )
    ]
    sp_multi = scan_avx512_hot_loop_zmm_spills(multi_backedge_short_fixture)
    if len(sp_multi) != 1 or "28: multi_spill" not in sp_multi[0][1]:
        failures.append(f"Expected <4-ZMM multi-backedge %zmm spill hit (0x28), got {sp_multi}")

    if failures:
        print(f"FAIL: audit_isa.py --self-test encountered {len(failures)} failure(s):", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print(
        "PASS: audit_isa.py --self-test clean (x86-64/AArch64 ELF and arm64 Mach-O tiers, strict 0-SIMD BASELINE/SCALAR, "
        "AVX-512CD/ER/PF/4FMAPS/4VNNIW/FP16-suffixes/AMD-XOP/AMX-tilecfg/emms, stepwise nested clone tiers, "
        "readelf --dyn-syms/-V LYNX_1.0 checks, and config consistency verified)."
    )
    return 0


MACH_ALLOCATOR = re.compile(r"_(?:malloc|calloc|realloc|aligned_alloc|posix_memalign|mmap|free|"
                            r"lynx_(?:alloc|free)_aligned|_Zn[aw].*|_Zd[al].*)$")


def audit_mach_arm64(path: Path, tier: Optional[str], symbols: Dict[str, str],
                     errors: List[str], verbose: bool, dylib: bool = False) -> int:
    """Classify library text by TU, then recheck the linked code by raw Mach symbol."""
    kinds = "OBJECT" if tier else ("DYLIB" if dylib else "(?:EXECUTE|DYLIB)")
    header = run_cmd(["otool", "-hv", str(path)])
    if not re.search(r"MH_MAGIC_64\s+ARM64\s+ALL\s+\S+\s+" + kinds + r"\b", header):
        errors.append(f"{path}: expected thin arm64 Mach-O {kinds}")
        return 0
    if tier:
        sections = run_cmd(["otool", "-l", str(path)])
        if re.search(r"sectname\s+__(?:mod_init_func|init_offsets|bitcode)\b", sections):
            errors.append(f"{path}: unexpected static initializer or bitcode")
        for line in run_cmd(["nm", "-m", str(path)]).splitlines():
            if not line.strip():
                continue
            name = line.split()[-1]
            if "(__TEXT,__text)" in line and not name.startswith("ltmp"):
                if " weak " in line or symbols.setdefault(name, tier) != tier:
                    errors.append(f"{path}: weak or ambiguous text symbol {name}")
            if "(undefined)" in line and MACH_ALLOCATOR.fullmatch(name):
                if path.name != "lynx_alloc.cpp.o" or name not in ("_posix_memalign", "_free"):
                    errors.append(f"{path}: unexpected allocator reference {name}")

    dis = run_cmd(["xcrun", "llvm-objdump", "-d", "--mattr=+sha2,+sha3", str(path)])
    default = tier or ("BASELINE" if dylib else "MACH_HOST")
    count, bad = audit_arm_disassembly(path.name, dis, default, errors, None if tier else symbols)
    if verbose:
        print(f"  [{tier or 'LINKED':8s}] {path.name:42s} insns={count:7d} leaks={bad}")
    return count


def audit_mach_exports(path: Path, header: List[str], manifest: List[str], errors: List[str]) -> int:
    # Mach-O has an install name and compatibility version, not GNU symbol versions.
    commands = run_cmd(["otool", "-l", str(path)])
    if not re.search(r"cmd LC_ID_DYLIB\n.*\n\s*name @rpath/liblynx\.1\.dylib .*"
                     r"\n.*\n\s*current version 1\.0\.0\n\s*compatibility version 1\.0\.0\b", commands):
        errors.append(f"{path}: unexpected install name or ABI version")
    exports = run_cmd(["nm", "-gUm", str(path)]).splitlines()
    text = sorted(re.findall(r"^\w+ \(__TEXT,__text\) external _(lynx_\w+)$", "\n".join(exports), re.M))
    trie = run_cmd(["xcrun", "llvm-objdump", "--macho", "--exports-trie", str(path)])
    entries = trie.partition("Exports trie:")[2].strip().splitlines()
    names = sorted(re.findall(r"^0x[0-9a-fA-F]+\s+_(lynx_\w+)$", "\n".join(entries), re.M))
    if not (len(exports) == len(entries) == len(header) == 47 and names == text == header == manifest):
        errors.append(f"{path}: expected exactly 47 public C functions matching header and export map, "
                      f"got {len(exports)} symbols, {len(entries)} trie entries, diff={set(names) ^ set(header)}")
    for sym in run_cmd(["nm", "-uj", str(path)]).splitlines():
        name = sym.removeprefix("_")
        if ((name.startswith("__cxa_") and name not in ALLOWED_CXA_UNDEF)
                or name in FORBIDDEN_SHARED_UNDEF_EXACT or name.startswith(FORBIDDEN_SHARED_UNDEF_PREFIXES)
                or any(s in name for s in FORBIDDEN_SHARED_UNDEF_SUBSTRINGS)):
            errors.append(f"{path}: forbidden C++ import {sym}")
    return len(text)


def run_audit(args: argparse.Namespace) -> int:
    if args.self_test:
        incompatible: List[str] = []
        if args.build_dir is not None or args.build_dir_pos is not None:
            incompatible.append("build directory")
        if args.config is not None:
            incompatible.append("--config")
        if args.hooks_off:
            incompatible.append("--hooks-off")
        if args.require_shared:
            incompatible.append("--require-shared")
        if args.check_linked_elfs:
            incompatible.append("--check-linked-elfs")
        if args.linked_elf:
            incompatible.append("--linked-elf")
        if args.arm64_obj:
            incompatible.append("--arm64-obj")
        if incompatible:
            print(
                f"ERROR: --self-test cannot be combined with artifact-audit options: {', '.join(incompatible)}",
                file=sys.stderr,
            )
            return 2
        return run_self_test()

    # Supplying --linked-elf always enables linked auditing (never silently ignored).
    if args.linked_elf:
        args.check_linked_elfs = True

    build_dir_arg = args.build_dir or args.build_dir_pos
    if build_dir_arg is None and args.arm64_obj and not (
            args.config or args.hooks_off or args.require_shared or args.check_linked_elfs):
        problems: List[str] = []
        count = sum(audit_arm64_object(o, problems, args.verbose)[0] for o in args.arm64_obj)
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        print(f"PASS: {len(args.arm64_obj)} NEON objects, {count} ARMv8.0-A instructions")
        return 0
    if build_dir_arg is None:
        print("ERROR: specify build directory via --build-dir <DIR> or positional <DIR>", file=sys.stderr)
        return 2
    build_dir = build_dir_arg.resolve()
    source_dir = args.source_dir.resolve()
    if not build_dir.is_dir():
        print(f"ERROR: build directory does not exist: {build_dir}", file=sys.stderr)
        return 2

    manifest = parse_tu_manifest(source_dir)
    expected_baseline = sorted(k for k, v in manifest.items() if v == "BASELINE")
    expected_scalar = sorted(k for k, v in manifest.items() if v == "SCALAR")
    expected_x86_simd = sorted(k for k, v in manifest.items() if v not in ARM_TIERS | {"BASELINE", "SCALAR"})
    if len(expected_baseline) < 5:
        print(
            f"ERROR: expected >=5 baseline TUs in CMake manifest, parsed {len(expected_baseline)}: {expected_baseline}",
            file=sys.stderr,
        )
        return 2
    if len(expected_scalar) < 1:
        print(
            f"ERROR: expected >=1 strict scalar TU in CMake manifest, parsed {len(expected_scalar)}: {expected_scalar}",
            file=sys.stderr,
        )
        return 2
    if len(expected_x86_simd) < 5:
        print(
            f"ERROR: expected >=5 x86-64 SIMD TUs in CMake manifest, parsed {len(expected_x86_simd)}: {expected_x86_simd}",
            file=sys.stderr,
        )
        return 2

    resolved_cfg = resolve_build_config(build_dir, args.config)
    objs_by_target = discover_objects_by_target(build_dir, resolved_cfg, args.config is not None)
    if not objs_by_target:
        print(
            f"ERROR: no library .o files found under {build_dir}/CMakeFiles/{{lynx,lynx_shared}}.dir",
            file=sys.stderr,
        )
        return 2

    errors: List[str] = []
    all_objs: List[Path] = []
    objs_by_tier: Dict[str, List[Path]] = {}
    baseline_obj_count = 0
    scalar_obj_count = 0
    simd_obj_count = 0
    total_insns = 0

    if "lynx" not in objs_by_target:
        errors.append(f"Missing required static object directory CMakeFiles/lynx.dir under {build_dir}")

    first_obj = next(obj for _, objs in objs_by_target.values() for obj in objs)
    with first_obj.open("rb") as f:
        header = f.read(8)
    mach = is_mach_arm64(header)
    if not mach and not header.startswith(b"\x7fELF"):
        print(f"ERROR: expected x86-64/AArch64 ELF or thin arm64 Mach-O: {first_obj}", file=sys.stderr)
        return 2
    tools = ("xcrun", "otool", "nm", "ar") if mach else ("objdump", "readelf", "nm", "ar")
    for tool in tools:
        if shutil.which(tool) is None:
            print(f"ERROR: required binutils tool '{tool}' not found on PATH", file=sys.stderr)
            return 2

    mach_symbols: Dict[str, str] = {}
    arm = mach or verify_arm64_elf(first_obj)
    arch = "AArch64" if arm else "x86-64"
    expected_simd = sorted(k for k, v in manifest.items() if v in ARM_TIERS) if arm else expected_x86_simd
    if arm and not any(v == "NEON" for v in manifest.values()):
        errors.append("No NEON sources in manifest")
    for target_name, (target_root, objs) in sorted(objs_by_target.items()):
        seen_relpaths: Set[str] = set()
        seen_baseline: Set[str] = set()
        seen_scalar: Set[str] = set()
        seen_simd: Set[str] = set()
        for obj in objs:
            all_objs.append(obj)
            rel_src = object_source_relpath(obj, target_root)
            if rel_src in seen_relpaths:
                errors.append(f"Duplicate object for source '{rel_src}' in target '{target_name}': {obj}")
                continue
            seen_relpaths.add(rel_src)
            tier = manifest.get(rel_src)
            if tier is None:
                errors.append(f"Unclassified library object file ({target_name}, rel='{rel_src}'): {obj}")
                continue
            if tier not in ("BASELINE", "SCALAR") and (tier in ARM_TIERS) != arm:
                errors.append(f"Unexpected {tier} object in {arch} build ({target_name}): {obj}")
                continue
            if mach:
                insns = audit_mach_arm64(obj, tier, mach_symbols, errors, args.verbose)
            elif arm:
                insns, _ = audit_arm64_object(obj, errors, args.verbose, tier)
            else:
                insns, _ = audit_object(obj, target_name, tier, errors, args.verbose)
            total_insns += insns
            objs_by_tier.setdefault(tier, []).append(obj)
            if tier == "BASELINE":
                baseline_obj_count += 1
                seen_baseline.add(rel_src)
            elif tier == "SCALAR":
                scalar_obj_count += 1
                seen_scalar.add(rel_src)
            else:
                simd_obj_count += 1
                seen_simd.add(rel_src)

        missing_baseline = sorted(set(expected_baseline) - seen_baseline)
        if missing_baseline:
            errors.append(f"Missing expected BASELINE TUs in target '{target_name}': {missing_baseline}")
        missing_scalar = sorted(set(expected_scalar) - seen_scalar)
        if missing_scalar:
            errors.append(f"Missing expected SCALAR TUs in target '{target_name}': {missing_scalar}")
        missing_simd = sorted(set(expected_simd) - seen_simd)
        if missing_simd:
            errors.append(f"Missing expected {arch} SIMD leaf TUs in target '{target_name}': {missing_simd}")

    # Mandatory static archive liblynx.a presence, 1-to-1 membership & byte-for-byte SHA-256 parity.
    a_path = find_artifact(build_dir, "liblynx.a", resolved_cfg)
    if a_path is None:
        errors.append(f"Required static library liblynx.a not found under {build_dir}")
    elif "lynx" in objs_by_target:
        ar_members = [m.strip() for m in run_cmd(["ar", "t", str(a_path)]).splitlines() if m.strip()]
        if mach and ar_members and ar_members[0] in ("__.SYMDEF", "__.SYMDEF SORTED"):
            ar_members.pop(0)
        static_objs = objs_by_target["lynx"][1]
        static_by_name: Dict[str, Path] = {}
        dup_static: List[str] = []
        for p in static_objs:
            if p.name in static_by_name:
                dup_static.append(p.name)
            static_by_name[p.name] = p
        if dup_static:
            errors.append(f"Ambiguous duplicate static object basenames in CMakeFiles/lynx.dir: {dup_static}")
        elif len(ar_members) != len(set(ar_members)):
            errors.append(f"{a_path.name}: duplicate member names inside static archive: {ar_members}")
        elif sorted(ar_members) != sorted(static_by_name.keys()):
            errors.append(
                f"{a_path.name}: archive member mismatch vs CMakeFiles/lynx.dir "
                f"(archive={sorted(ar_members)}, audited={sorted(static_by_name.keys())})"
            )
        else:
            for member in sorted(ar_members):
                archived_bytes = subprocess.check_output(["ar", "p", str(a_path), member])
                audited_path = static_by_name[member]
                archived_sha = hashlib.sha256(archived_bytes).hexdigest()
                audited_sha = hashlib.sha256(audited_path.read_bytes()).hexdigest()
                if archived_sha != audited_sha:
                    errors.append(
                        f"{a_path.name}: archived member '{member}' bytes differ from audited "
                        f"{audited_path} (archive={archived_sha[:12]} vs obj={audited_sha[:12]})"
                    )

    shared_name = "liblynx.dylib" if mach else "liblynx.so"
    so_path = find_artifact(build_dir, shared_name, resolved_cfg)
    if (so_path is not None or args.require_shared) and "lynx_shared" not in objs_by_target:
        errors.append(f"Missing object directory CMakeFiles/lynx_shared.dir under {build_dir}")

    hooks_checked_count = 0
    if args.hooks_off:
        artifacts: List[Path] = list(all_objs)
        if a_path is not None:
            artifacts.append(a_path)
        if so_path is not None:
            artifacts.append(so_path)
        hooks_checked_count = audit_hooks_off_symbols(artifacts, errors)

    header_exports = parse_header_c_exports(source_dir / "include" / "lynx" / "lynx.h")
    cmake_exports = parse_cmake_c_manifest(source_dir / "cmake" / "c_api.cmake")
    shared_export_count = 0
    linked_elfs_checked = 0

    sym_to_tier: Dict[str, str] = {}
    if args.check_linked_elfs and not mach:
        sym_to_tier = build_symbol_tier_map(objs_by_tier, errors)

    linked_targets: List[Tuple[Path, bool]] = []
    seen_linked_paths: Set[Path] = set()

    def add_linked_target(p: Path, is_lib_so: bool) -> None:
        rp = p.resolve()
        if rp not in seen_linked_paths:
            seen_linked_paths.add(rp)
            linked_targets.append((p, is_lib_so))

    if so_path is not None:
        if mach:
            shared_export_count = audit_mach_exports(so_path, header_exports, cmake_exports, errors)
        else:
            shared_export_count = audit_shared_library(
                so_path, header_exports, cmake_exports, errors, args.verbose
            )
        if args.check_linked_elfs:
            add_linked_target(so_path, True)
    elif args.require_shared:
        errors.append(f"Required shared library {shared_name} not found under {build_dir}")

    if args.check_linked_elfs:
        # Always include default built test binaries; --linked-elf is strictly additive.
        for default_bin in ("test_a0_c_static", "test_a0_c_shared", "test_a0_api", "test_a0_cpu"):
            cand = find_artifact(build_dir, default_bin, resolved_cfg)
            if cand is not None:
                add_linked_target(cand, False)
        for elf in args.linked_elf:
            if not elf.is_file():
                errors.append(f"Requested --linked-elf does not exist: {elf}")
                continue
            add_linked_target(elf, False)
        for elf, is_lib_so in linked_targets:
            if mach:
                audit_mach_arm64(elf, None, mach_symbols, errors, args.verbose, is_lib_so)
            else:
                audit_linked_elf(elf, sym_to_tier, errors, args.verbose, is_lib_so, arm)
            linked_elfs_checked += 1
        if linked_elfs_checked == 0:
            errors.append(
                f"--check-linked-elfs requested but 0 linked binaries were found under {build_dir}"
            )

    arm64_insns = 0
    for arm_obj in args.arm64_obj:
        ai, _ = audit_arm64_object(arm_obj, errors, args.verbose)
        arm64_insns += ai
        total_insns += ai

    if errors:
        print(f"FAIL: Lynx ISA audit found {len(errors)} violation(s) in {build_dir}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    hooks_msg = f"hooks_off=verified({hooks_checked_count} artifacts)" if args.hooks_off else "hooks_off=skipped"
    if mach:
        print(f"PASS: Lynx arm64 Mach-O ISA audit ({build_dir}, liblynx.a=verified, "
              f"baseline={baseline_obj_count}, scalar={scalar_obj_count}, ARM SIMD={simd_obj_count}, "
              f"{total_insns:,} object instructions, {hooks_msg}, dylib_exports={shared_export_count}, "
              f"linked_machos={linked_elfs_checked})")
        return 0
    abi_msg = f"liblynx.so={shared_export_count}/{len(header_exports)} exports (@@LYNX_1.0)" if so_path is not None else "liblynx.so=not_built"
    linked_msg = f"linked_elfs={linked_elfs_checked}" if args.check_linked_elfs else "linked_elfs=skipped"
    arm64_msg = (
        f", arm64_neon={len(args.arm64_obj)} objs ({arm64_insns:,} ARMv8.0-A insns)"
        if args.arm64_obj
        else ""
    )
    targets_msg = ",".join(sorted(objs_by_target.keys()))
    print(
        f"PASS: Lynx {arch} ELF ISA audit clean ({build_dir}, targets=[{targets_msg}], liblynx.a=verified) — "
        f"baseline_TUs={len(expected_baseline)}/{len(expected_baseline)} "
        f"({baseline_obj_count} objs, strict 0 SIMD), "
        f"scalar_TUs={len(expected_scalar)}/{len(expected_scalar)} "
        f"({scalar_obj_count} objs, strict 0 SIMD), "
        f"simd_leaves={len(expected_simd)}/{len(expected_simd)} "
        f"({simd_obj_count} objs, 0 forbidden instructions or hot-loop spills)"
        f"{arm64_msg}, "
        f"0 .text COMDAT & 0 weak FUNC across all TUs, 0 .init_array, "
        f"{hooks_msg}, {abi_msg}, {linked_msg}, {total_insns:,} insns scanned."
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Lynx x86-64/AArch64 ELF or arm64 Mach-O baseline/scalar/SIMD ISA purity, Hooks-OFF hygiene & C11 ABI."
    )
    parser.add_argument("build_dir_pos", nargs="?", type=Path, help="Optional positional CMake build directory.")
    parser.add_argument("--build-dir", type=Path, default=None, help="CMake build directory to audit.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: parent of tests/).",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional multi-config name.")
    parser.add_argument("--hooks-off", action="store_true", help="Require zero test-hook symbols.")
    parser.add_argument("--require-shared", action="store_true", help="Fail if liblynx.so is missing.")
    parser.add_argument(
        "--check-linked-elfs",
        action="store_true",
        help="Disassemble liblynx.so and linked test/tool ELFs to verify exact per-symbol ISA isolation.",
    )
    parser.add_argument(
        "--linked-elf",
        action="append",
        type=Path,
        default=[],
        help="Additional linked ELF binary to audit alongside default targets (implies --check-linked-elfs; repeatable).",
    )
    parser.add_argument(
        "--arm64-obj",
        action="append",
        type=Path,
        default=[],
        help="Cross-compiled ARM64 NEON .o file to audit for strict ARMv8.0-A purity (repeatable).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in positive/negative instruction, linked-ELF, and export fixtures.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Print per-object details.")
    args = parser.parse_args(argv)
    try:
        return run_audit(args)
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
