#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Zero-dependency ELF x86-64 ISA purity, scalar purity, COMDAT/init_array,
Hooks-OFF & C11 ABI auditor for Lynx.

Verifies Lynx x86-64 ELF build artifacts against strict zero-SIGILL per-TU ISA
isolation and 40-symbol C11 ABI export contracts:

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
   - Requires genuine ``.gnu.version_d`` defining ``LYNX_2.0`` (index >= 2) and
     ``.gnu.version`` binding every exported function to default ``LYNX_2.0``.
   - Requires all 40 ``lynx_*`` exports to be ``FUNC GLOBAL DEFAULT`` with
     numeric section index and exact ``@@LYNX_2.0`` default version (rejects
     ``STT_OBJECT`` in ``.text``, ``IFUNC``, ``WEAK``, hidden ``@LYNX_2.0``,
     unversioned names, and missing GNU version sections).
   - Zero C++ exception / RTTI / ``atomic_wait`` / static-guard dynamic imports.
7. Section-aware linked-ELF verification (``--check-linked-elfs`` / additive
   ``--linked-elf`` which auto-enables linked auditing):
   - Requires every linked binary to be x86-64 ``ET_EXEC`` or ``ET_DYN`` (rejects ``ET_REL``).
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
import struct
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

INSN_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\t([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*\t(.*)$"
)
SYM_HDR_RE = re.compile(r"^[0-9a-fA-F]+ <(.+)>:$")
SEC_HDR_RE = re.compile(r"^Disassembly of section ([^:]+):$")
INSN_ADDR_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\t([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*\t(.*)$"
)
BRANCH_TARGET_RE = re.compile(
    r"^(?:j[a-z0-9]+|loop(?:e|z|ne|nz)?[lq]?)\s+(?:0x)?([0-9a-fA-F]+)(?:\s+<|\b)"
)
X86_RELOC_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(R_X86_64_[A-Za-z0-9_]+)\s+(\S.*)$")
X86_QWORD_PTR_SETUP_MNEM_RE = re.compile(
    r"^v(?:pbroadcastq|broadcasti(?:32x2|64x[24])|paddq|psubq|pcmp[a-z]*q|ptestn?mq|pmov[sz]x[bwd]q)\b"
)
ZMM_STACK_MOVE_RE = re.compile(
    r"^vmov(?:dqa(?:32|64)|dqu(?:8|16|32|64)|ap[sd]|up[sd])\b"
)
EVEX_SCALAR_BROADCAST_OP_RE = re.compile(r"\{1to(?:2|4|8|16)\}")
SCALAR_BROADCAST_MNEM_RE = re.compile(
    r"^v(?:pbroadcast[bwdq]|broadcast[if]32x2|broadcasts[sd])\b"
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
    r"paci(?:a|b|za|zb|asp|az|a1716|bsp|bz|b1716)|pacd(?:a|b|za|zb)|pacga|"
    r"auti(?:a|b|za|zb|asp|az|a1716|bsp|bz|b1716)|autd(?:a|b|za|zb)|xpac(?:i|d|lri)|bti|"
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
ARM64_FP_SIMD_REG_RE = re.compile(
    r"(?:\b[qvdsbh](?:[0-9]|[12][0-9]|3[01])\b"
    r"|\bv(?:[0-9]|[12][0-9]|3[01])\."
    r"|\b(?:fpcr|fpsr)\b)"
)
ARM64_Q_VEC_REG_RE = re.compile(
    r"(?:\b[qd](?:[0-9]|[12][0-9]|3[01])\b"
    r"|\bv(?:[0-9]|[12][0-9]|3[01])\.(?:16b|8h|4s|2d|1q|8b|4h|2s|1d|b|h|s|d|q)\b"
    r"|\bv(?:[0-9]|[12][0-9]|3[01])\b)"
)
ARM64_RELOC_LINE_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+(R_AARCH64_[A-Za-z0-9_]+)\s+(\S.*)$"
)
ARM64_NEON_ANY_VEC_RE = re.compile(
    r"(?:\b[qv](?:[0-9]|[12][0-9]|3[01])\b"
    r"|\bv(?:[0-9]|[12][0-9]|3[01])\.)"
)
ARM64_SP_OPERAND_RE = re.compile(r"\[[^\]]*\bsp\b[^\]]*\]")
ARM64_X29_OPERAND_RE = re.compile(r"\[[^\]]*\b(?:x29|fp)\b[^\]]*\]")
ARM64_STACK_MOVE_MNEM_RE = re.compile(r"^(?:ldp|stp|ldr|str|ldur|stur)$")

SINGLE_CLONE_SUFFIX_RE = re.compile(
    r"(?:\s+\[clone\s+\.(?:cold(?:\.\d+)?|(?:part|isra|constprop|lto_priv)\.\d+)\]"
    r"|\s+\(\.(?:cold(?:\.\d+)?|(?:part|isra|constprop|lto_priv)\.\d+)\)"
    r"|\.(?:cold(?:\.\d+)?|(?:part|isra|constprop|lto_priv)\.\d+))$"
)
CLONE_BRACKET_NORM_RE = re.compile(
    r"(?:\s+\[clone\s+(\.(?:cold(?:\.\d+)?|(?:part|isra|constprop|lto_priv)\.\d+))\]"
    r"|\s+\((\.(?:cold(?:\.\d+)?|(?:part|isra|constprop|lto_priv)\.\d+))\))"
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
EXPECTED_C_EXPORTS = frozenset({
    "lynx_abi_version",
    "lynx_alloc_aligned",
    "lynx_correct_errors",
    "lynx_correct_views",
    "lynx_describe",
    "lynx_detected_isa",
    "lynx_digest",
    "lynx_encode",
    "lynx_encode_shards",
    "lynx_free_aligned",
    "lynx_inspect_wire",
    "lynx_locate",
    "lynx_node_info",
    "lynx_plan_create",
    "lynx_plan_destroy",
    "lynx_plan_from_wire",
    "lynx_plan_info",
    "lynx_plan_init",
    "lynx_plan_init_from_wire",
    "lynx_plane_info",
    "lynx_prepare_repair",
    "lynx_rebind_io",
    "lynx_rebind_sizes",
    "lynx_recommend_profile",
    "lynx_recover_erasures",
    "lynx_repair_batch",
    "lynx_repair_flat",
    "lynx_repair_from_slices",
    "lynx_repair_sizes",
    "lynx_requirements",
    "lynx_result_string",
    "lynx_round_shard_bytes",
    "lynx_schedule_create",
    "lynx_schedule_destroy",
    "lynx_schedule_info",
    "lynx_verify",
    "lynx_verify_shards",
    "lynx_wire_pack",
    "lynx_wire_unpack",
    "lynx_xor_diff",
})
EXPECTED_ELF_VERSION_NODE = "LYNX_2.0"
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

X86_SHA256_RE = re.compile(r"^sha256(?:rnds2|msg1|msg2)$")

VALID_TIERS = frozenset({
    "BASELINE", "SCALAR", "X86_SHANI", "SSSE3", "AVX2", "AVX2_GFNI", "AVX512", "AVX512_GFNI", "NEON", "ARM_PMULL", "ARM_SHA2", "ARM_SHA3",
})

ARM_SIMD_TIERS = frozenset({"NEON", "ARM_PMULL", "ARM_SHA2", "ARM_SHA3"})
WASM_SIMD_TIERS = frozenset({"WASM_SIMD128"})

CRT_TEXT_SKIP_SYMS = frozenset({
    "_start",
    "call_weak_fn",
    "deregister_tm_clones",
    "register_tm_clones",
    "__do_global_dtors_aux",
    "frame_dummy",
})


def resolve_binutil(tool: str) -> Optional[str]:
    for cand in (tool, f"aarch64-linux-gnu-{tool}", f"llvm-{tool}-20", f"llvm-{tool}"):
        found = shutil.which(cand)
        if found is not None:
            return found
    return None


def resolve_llvm_binutil(tool: str) -> Optional[str]:
    for cand in (f"llvm-{tool}-20", f"llvm-{tool}-19", f"llvm-{tool}-18", f"llvm-{tool}", tool):
        found = shutil.which(cand)
        if found is not None:
            return found
    return None


def run_cmd(cmd: Sequence[str]) -> str:
    actual = list(cmd)
    if actual and actual[0] in ("readelf", "nm", "ar", "objdump"):
        resolved = resolve_binutil(actual[0])
        if resolved is not None:
            actual[0] = resolved
    return subprocess.check_output(actual, text=True, stderr=subprocess.STDOUT)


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
    return CLONE_BRACKET_NORM_RE.sub(lambda m: m.group(1) or m.group(2) or "", sym)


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


def parse_tu_manifest(source_dir: Path, include_wasm: bool = False) -> Dict[str, str]:
    allowed_tiers = VALID_TIERS | WASM_SIMD_TIERS if include_wasm else VALID_TIERS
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
            if tier not in allowed_tiers:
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
    for p in sorted(set(td.rglob("*.o")) | set(td.rglob("*.obj"))):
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
        objs = sorted(set(root.rglob("*.o")) | set(root.rglob("*.obj")))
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
    if MISC_NON_BASELINE_RE.match(mnem) and not (tier == "X86_SHANI" and X86_SHA256_RE.match(mnem)):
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

    if tier in ("SSSE3", "X86_SHANI"):
        if is_evex:
            return f"forbidden EVEX instruction in {tier} TU"
        if is_vex or has_ymm or mnem.startswith("v"):
            return f"forbidden VEX/AVX instruction in {tier} TU ('{mnem}')"
        if GFNI_RE.match(mnem) or SSE4_RE.match(mnem) or PCLMUL_RE.match(mnem) or FMA_F16C_RE.match(mnem):
            return f"forbidden SSE4+/PCLMUL/GFNI/FMA instruction in {tier} TU ('{mnem}')"
        if mnem == "pextrw" and is_sse4_pextrw(raw):
            return f"forbidden SSE4.1 pextrw in {tier} TU"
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


def is_llvm18_evex_gfni_bcast_disp8_bug(raw: List[int], mnem: str, code: str) -> bool:
    """Detect LLVM <= 18 x86 MC EVEX disp8 CD8_Scale=1 bug on VGF2P8AFFINE* {1to*} broadcasts."""
    if mnem.lower() not in ("vgf2p8affineqb", "vgf2p8affineinvqb") or "{1to" not in code:
        return False
    idx = strip_seg_addr(raw)
    if idx + 7 > len(raw) or raw[idx] != 0x62:
        return False
    p2 = raw[idx + 3]
    opcode = raw[idx + 4]
    modrm = raw[idx + 5]
    if (p2 & 0x10) == 0 or opcode not in (0xCE, 0xCF):
        return False
    if (modrm >> 6) != 0b01:
        return False
    disp_idx = idx + 7 if (modrm & 0x07) == 0x04 else idx + 6
    if disp_idx >= len(raw):
        return False
    return raw[disp_idx] != 0


def object_source_relpath(obj_path: Path, target_root: Path) -> str:
    rel = obj_path.relative_to(target_root).as_posix()
    if rel.endswith(".obj"):
        rel = rel[:-4]
    elif rel.endswith(".o"):
        rel = rel[:-2]
    return rel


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

    is_clang_le18 = False
    if tier == "AVX512_GFNI":
        comment_out = run_cmd(["readelf", "-p", ".comment", str(obj_path)])
        if re.search(r"clang version (?:1[0-8]|[1-9])\.", comment_out):
            is_clang_le18 = True

    dis = run_cmd(["objdump", "-dr", "--show-raw-insn", "--insn-width=16", str(obj_path)])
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
        mr = X86_RELOC_LINE_RE.match(line)
        if mr and cur_list:
            last_addr, last_m, last_code, last_raw, last_orig = cur_list[-1]
            cur_list[-1] = (
                last_addr,
                last_m,
                last_code,
                f"{last_raw} <reloc:{mr.group(2)}:{mr.group(3).strip()}>",
                last_orig,
            )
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
        if reason is None and is_clang_le18 and is_llvm18_evex_gfni_bcast_disp8_bug(raw, mnem, code):
            reason = "LLVM <= 18 EVEX disp8 {1to*} VGF2P8AFFINE* CD8_Scale=1 mis-encoded broadcast offset"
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


_NORETURN_CALLEE_EXACT_SYMS = frozenset({
    "__stack_chk_fail",
    "__stack_chk_fail_local",
    "__cxa_throw",
    "abort",
    "_exit",
    "exit",
    "__assert_fail",
    "__assert_rtn",
    "std::terminate()",
    "std::terminate",
})

_X86_GPR_NORM_MAP: Dict[str, str] = {
    "rsp": "rsp", "esp": "rsp", "sp": "rsp", "spl": "rsp",
    "rbp": "rbp", "ebp": "rbp", "bp": "rbp", "bpl": "rbp",
    "rax": "rax", "eax": "rax", "ax": "rax", "al": "rax",
    "rbx": "rbx", "ebx": "rbx", "bx": "rbx", "bl": "rbx",
    "rcx": "rcx", "ecx": "rcx", "cx": "rcx", "cl": "rcx",
    "rdx": "rdx", "edx": "rdx", "dx": "rdx", "dl": "rdx",
    "rsi": "rsi", "esi": "rsi", "si": "rsi", "sil": "rsi",
    "rdi": "rdi", "edi": "rdi", "di": "rdi", "dil": "rdi",
    "r8": "r8", "r8d": "r8", "r8w": "r8", "r8b": "r8",
    "r9": "r9", "r9d": "r9", "r9w": "r9", "r9b": "r9",
    "r10": "r10", "r10d": "r10", "r10w": "r10", "r10b": "r10",
    "r11": "r11", "r11d": "r11", "r11w": "r11", "r11b": "r11",
    "r12": "r12", "r12d": "r12", "r12w": "r12", "r12b": "r12",
    "r13": "r13", "r13d": "r13", "r13w": "r13", "r13b": "r13",
    "r14": "r14", "r14d": "r14", "r14w": "r14", "r14b": "r14",
    "r15": "r15", "r15d": "r15", "r15w": "r15", "r15b": "r15",
}
_X86_CALLER_SAVED_GPRS = frozenset({"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"})


def _extract_resolved_callee_sym(raw_ops: str) -> Optional[str]:
    """Extract exact base symbol from objdump '<sym>' or '<reloc:TYPE:sym>' annotations."""
    m_rel = re.search(r"<reloc:[^:>]+:([^>]+)>", raw_ops)
    cand = m_rel.group(1).strip() if m_rel else None
    if cand is None:
        m_ang = re.search(r"<([^>]+)>", raw_ops)
        if m_ang:
            cand = m_ang.group(1).strip()
    if not cand:
        return None
    # Strip +0x... / -0x... addends, @plt, and @@VER / @VER suffixes.
    cand = re.split(r"[+-]0x[0-9a-fA-F]+|[+-]\d+$", cand)[0].strip()
    if cand.endswith("@plt"):
        cand = cand[:-4].strip()
    cand = cand.split("@")[0].strip()
    return cand or None


def _is_noreturn_callee(raw_ops: str) -> bool:
    sym = _extract_resolved_callee_sym(raw_ops)
    return sym in _NORETURN_CALLEE_EXACT_SYMS if sym is not None else False


def _norm_x86_gpr(tok: str) -> Optional[str]:
    t = tok.strip().lower()
    if not t.startswith("%"):
        return None
    return _X86_GPR_NORM_MAP.get(t[1:])


def _split_att_operands(ops_str: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    buf: List[str] = []
    for ch in ops_str:
        if ch in ("(", "{"):
            depth += 1
        elif ch in (")", "}"):
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


_X86_SYSV_ARG_GPRS = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")


def _parse_x86_imm(tok: str) -> Optional[int]:
    t = tok.strip()
    if not t.startswith("$"):
        return None
    try:
        v = int(t[1:], 0)
        if v >= (1 << 63):
            v -= (1 << 64)
        return v
    except ValueError:
        return None


_X86_32BIT_GPRS = frozenset({
    "eax", "ebx", "ecx", "edx", "esi", "edi", "ebp", "esp",
    "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
})
_X86_32BIT_ALU_MNEMS = frozenset({
    "movl", "leal", "addl", "subl", "incl", "decl",
    "shll", "sall", "shrl", "sarl",
    "andl", "orl", "xorl", "negl", "notl", "imull",
})


def _is_x86_32bit_op(ml: str, dst_tok: Optional[str]) -> bool:
    if ml in _X86_32BIT_ALU_MNEMS:
        return True
    if dst_tok is not None:
        t = dst_tok.strip().lower()
        if t.startswith("%") and t[1:] in _X86_32BIT_GPRS:
            return True
    return False


def _to_s64(v: int) -> int:
    v &= 0xFFFFFFFFFFFFFFFF
    return v - (1 << 64) if v >= (1 << 63) else v


def _to_s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v


def _x86_mask_result(v: int, is_32: bool) -> int:
    return (v & 0xFFFFFFFF) if is_32 else _to_s64(v)


def _eval_x86_const_alu(
    ml: str,
    parts: Sequence[str],
    dst: str,
    get_c,
) -> Tuple[bool, Optional[int]]:
    """Evaluate constant integer shift/bitwise/unary/mul/extend operations in x86-64 AT&T syntax.
    Returns `(handled, const_value_or_None)`."""
    dst_tok = parts[-1] if parts else None
    is_32 = _is_x86_32bit_op(ml, dst_tok)

    if ml in ("shl", "shlq", "shll", "sal", "salq", "sall", "shr", "shrq", "shrl", "sar", "sarq", "sarl"):
        dc = get_c(dst)
        if len(parts) == 1:
            amt: Optional[int] = 1
        elif len(parts) == 2:
            amt = _parse_x86_imm(parts[0])
            if amt is None and _norm_x86_gpr(parts[0]) == "rcx":
                amt = get_c("rcx")
        else:
            amt = None
        if dc is None or amt is None:
            return (True, None)
        sh = amt & (31 if is_32 else 63)
        if ml.startswith(("shl", "sal")):
            return (True, _x86_mask_result(dc << sh, is_32))
        if ml.startswith("shr"):
            uval = (dc & 0xFFFFFFFF) if is_32 else (dc & 0xFFFFFFFFFFFFFFFF)
            return (True, _x86_mask_result(uval >> sh, is_32))
        sval = _to_s32(dc) if is_32 else _to_s64(dc)
        return (True, _x86_mask_result(sval >> sh, is_32))

    if ml in ("or", "orq", "orl", "xor", "xorq", "xorl", "and", "andq", "andl") and len(parts) == 2:
        sreg = _norm_x86_gpr(parts[0])
        if ml.startswith("xor") and sreg == dst:
            return (True, 0)
        dc = get_c(dst)
        sc = _parse_x86_imm(parts[0]) if sreg is None else get_c(sreg)
        if dc is None or sc is None:
            return (True, None)
        if ml.startswith("or"):
            return (True, _x86_mask_result(dc | sc, is_32))
        if ml.startswith("xor"):
            return (True, _x86_mask_result(dc ^ sc, is_32))
        return (True, _x86_mask_result(dc & sc, is_32))

    if ml in ("neg", "negq", "negl", "not", "notq", "notl") and len(parts) == 1:
        dc = get_c(dst)
        if dc is None:
            return (True, None)
        res = (-dc) if ml.startswith("neg") else (~dc)
        return (True, _x86_mask_result(res, is_32))

    if ml in ("imul", "imulq", "imull"):
        if len(parts) == 2:
            sreg = _norm_x86_gpr(parts[0])
            sc = _parse_x86_imm(parts[0]) if sreg is None else get_c(sreg)
            dc = get_c(dst)
            if dc is not None and sc is not None:
                return (True, _x86_mask_result(dc * sc, is_32))
            return (True, None)
        if len(parts) == 3:
            imm = _parse_x86_imm(parts[0])
            sreg = _norm_x86_gpr(parts[1])
            sc = get_c(sreg) if sreg is not None else None
            if imm is not None and sc is not None:
                return (True, _x86_mask_result(sc * imm, is_32))
            return (True, None)

    if ml in (
        "movzbl", "movzbq", "movzwl", "movzwq",
        "movsbl", "movsbq", "movswl", "movswq",
        "movslq", "movsxd",
    ) and len(parts) == 2:
        sreg = _norm_x86_gpr(parts[0])
        sc = get_c(sreg) if sreg is not None else None
        if sc is None:
            return (True, None)
        if ml in ("movzbl", "movzbq"):
            return (True, sc & 0xFF)
        if ml in ("movzwl", "movzwq"):
            return (True, sc & 0xFFFF)
        if ml in ("movsbl", "movsbq"):
            b = sc & 0xFF
            sv = b - 256 if b >= 128 else b
            return (True, _x86_mask_result(sv, ml == "movsbl"))
        if ml in ("movswl", "movswq"):
            w = sc & 0xFFFF
            sv = w - 65536 if w >= 32768 else w
            return (True, _x86_mask_result(sv, ml == "movswl"))
        return (True, _to_s32(sc))

    return (False, None)


def _is_x86_flag_preserving(ml: str) -> bool:
    """Return True if an x86-64 mnemonic preserves arithmetic EFLAGS (ZF/SF/OF/CF)."""
    if ml.startswith(("vcomis", "vucomis", "vptest", "vtest", "ptest", "comis", "ucomis")):
        return False
    if ml.startswith(("mov", "lea", "v", "nop", "prefetch", "cmov", "push", "pop", "set", "kmov")):
        return True
    if ml in (
        "jmp", "jmpq", "xchg", "xchgq", "xchgl",
        "not", "notq", "notl", "notw", "notb",
        "cdq", "cqo", "cltq", "cdqe", "cwde", "cbw",
        "bswap", "bswapl", "bswapq", "endbr64", "data16", "cs",
    ):
        return True
    return False


def _parse_x86_mem_operand(op: str) -> Optional[Tuple[int, Optional[str], Optional[str], int]]:
    """Parse AT&T memory operand `disp(breg, ireg, scale)` -> `(disp, breg, ireg, scale)`."""
    s = re.sub(r"\{[^}]*\}", "", op).strip()
    mp = re.search(r"\(([^)]+)\)", s)
    if not mp:
        return None
    disp_str = s[: mp.start()].strip()
    if ":" in disp_str:
        disp_str = disp_str.split(":", 1)[1].strip()
    disp = 0
    if disp_str:
        try:
            disp = int(disp_str, 0)
        except ValueError:
            return None
    mtoks = [t.strip() for t in mp.group(1).split(",")]
    breg = _norm_x86_gpr(mtoks[0]) if len(mtoks) >= 1 and mtoks[0] else None
    ireg = _norm_x86_gpr(mtoks[1]) if len(mtoks) >= 2 and mtoks[1] else None
    scale = 1
    if len(mtoks) >= 3 and mtoks[2]:
        try:
            scale = int(mtoks[2], 0)
        except ValueError:
            scale = 1
    return (disp, breg, ireg, scale)


def _x86_join_exact(
    a: Optional[Tuple[str, int]], b: Optional[Tuple[str, int]]
) -> Optional[Tuple[str, int]]:
    if a is None or b is None:
        return None
    return a if a == b else None


def _x86_join_const(a: Optional[int], b: Optional[int]) -> Optional[int]:
    if a is None or b is None:
        return None
    return a if a == b else None


def _x86_loop_val_join(a: Tuple, b: Tuple) -> Tuple:
    if a == b:
        return a
    ak = a[0]
    bk = b[0]
    if ak.startswith("STACK") or bk.startswith("STACK"):
        return ("STACK_VAR",)
    return ("SCALAR_VAR",)


def _resolve_x86_inv_stack_slot(
    mem_op: Optional[Tuple[int, Optional[str], Optional[str], int]],
    vmap: Dict[str, Tuple],
) -> Optional[Tuple[str, int]]:
    """Resolve an AT&T memory operand to a canonical invariant stack slot `(root, off)`
    when its base/index resolve to `STACK_INV` + `SCALAR_CONST` (including constant register indices)."""
    if mem_op is None:
        return None
    md, mb, mi, ms = mem_op
    vb = vmap.get(mb, ("SCALAR_VAR",)) if mb is not None else ("SCALAR_CONST", 0)
    vi = vmap.get(mi, ("SCALAR_VAR",)) if mi is not None else ("SCALAR_CONST", 0)
    if vb[0] == "STACK_INV" and vi[0] == "SCALAR_CONST":
        return (vb[1], vb[2] + md + vi[1] * ms)
    if vi[0] == "STACK_INV" and ms == 1 and vb[0] == "SCALAR_CONST":
        return (vi[1], vi[2] + md + vb[1])
    return None


def _resolve_x86_exact_slot(
    mem_op: Optional[Tuple[int, Optional[str], Optional[str], int]],
    ex_map: Dict[str, Optional[Tuple[str, int]]],
    const_map: Dict[str, Optional[int]],
) -> Optional[Tuple[str, int]]:
    """Resolve a function-level AT&T memory operand to a canonical `(root, off)` stack slot,
    handling constant register indices (`disp(%rsp,%rax,1)` when `%rax` has a known constant)."""
    if mem_op is None:
        return None
    md, mb, mi, ms = mem_op
    eb = ex_map.get(mb) if mb is not None else None
    ei = ex_map.get(mi) if mi is not None else None
    if eb is not None:
        if mi is None:
            return (eb[0], eb[1] + md)
        ci = const_map.get(mi)
        if ci is not None:
            return (eb[0], eb[1] + md + ci * ms)
    if ei is not None and ms == 1:
        if mb is None:
            return (ei[0], ei[1] + md)
        cb = const_map.get(mb)
        if cb is not None:
            return (ei[0], ei[1] + md + cb)
    return None


def _diff_norm(v: int, mask32: bool) -> int:
    return (v & 0xFFFFFFFF) if mask32 else v


def _diff_get(
    d: Dict[Tuple[Tuple, Tuple], int],
    a: Tuple,
    b: Tuple,
    mask32: bool = False,
) -> Optional[int]:
    """Return known `a - b` from a transitively closed pairwise difference map, or None."""
    if a == b:
        return 0
    if a < b:
        return d.get((a, b))
    v = d.get((b, a))
    if v is None:
        return None
    return ((-v) & 0xFFFFFFFF) if mask32 else -v


def _diff_kill(d: Dict[Tuple[Tuple, Tuple], int], x: Tuple) -> None:
    """Remove all difference relations mentioning node `x` (preserves transitivity)."""
    for k in [k for k in d if k[0] == x or k[1] == x]:
        del d[k]


def _diff_kill_slots(d: Dict[Tuple[Tuple, Tuple], int]) -> None:
    """Remove all stack-slot nodes (`('s', ...)`) from difference map `d`."""
    for k in [k for k in d if k[0][0] == "s" or k[1][0] == "s"]:
        del d[k]


def _diff_shift(
    d: Dict[Tuple[Tuple, Tuple], int],
    x: Tuple,
    delta: int,
    mask32: bool = False,
) -> None:
    """Apply `x := x + delta` in-place while preserving transitive closure."""
    if delta == 0:
        return
    for k in list(d.keys()):
        a, b = k
        if a == x:
            nv = _diff_norm(d[k] + delta, mask32)
            if not mask32 and abs(nv) > (1 << 50):
                del d[k]
            else:
                d[k] = nv
        elif b == x:
            nv = _diff_norm(d[k] - delta, mask32)
            if not mask32 and abs(nv) > (1 << 50):
                del d[k]
            else:
                d[k] = nv


def _diff_set_rel(
    d: Dict[Tuple[Tuple, Tuple], int],
    dst: Tuple,
    src: Tuple,
    delta: int,
    mask32: bool = False,
) -> None:
    """Apply `dst := src + delta` while maintaining full transitive closure."""
    if dst == src:
        _diff_shift(d, dst, delta, mask32)
        return
    if dst[0] == "s":
        slot_nodes = {n for k in d for n in k if n[0] == "s"}
        if dst not in slot_nodes and len(slot_nodes) >= 24:
            return
    src_rels: List[Tuple[Tuple, int]] = [(src, 0)]
    for (a, b), v in d.items():
        if a == src and b != dst:
            src_rels.append((b, v))
        elif b == src and a != dst:
            src_rels.append((a, ((-v) & 0xFFFFFFFF) if mask32 else -v))
    _diff_kill(d, dst)
    for other, src_minus_other in src_rels:
        dst_minus_other = _diff_norm(src_minus_other + delta, mask32)
        if not mask32 and abs(dst_minus_other) > (1 << 50):
            continue
        if dst < other:
            d[(dst, other)] = dst_minus_other
        else:
            d[(other, dst)] = ((-dst_minus_other) & 0xFFFFFFFF) if mask32 else -dst_minus_other


def _diff_merge_eq(
    d: Dict[Tuple[Tuple, Tuple], int],
    n1: Tuple,
    n2: Tuple,
    mask32: bool = False,
) -> Dict[Tuple[Tuple, Tuple], int]:
    """Return a copy of `d` enriched with equality `n1 == n2` (ZF==1 branch edge)."""
    if n1 == n2 or _diff_get(d, n1, n2, mask32) is not None:
        return d
    nd = dict(d)
    c1: List[Tuple[Tuple, int]] = [(n1, 0)]
    c2: List[Tuple[Tuple, int]] = [(n2, 0)]
    for (a, b), v in d.items():
        if a == n1:
            c1.append((b, v))
        elif b == n1:
            c1.append((a, ((-v) & 0xFFFFFFFF) if mask32 else -v))
        if a == n2:
            c2.append((b, v))
        elif b == n2:
            c2.append((a, ((-v) & 0xFFFFFFFF) if mask32 else -v))
    for k1, d1 in c1:
        for k2, d2 in c2:
            if k1 == k2:
                continue
            k1_minus_k2 = _diff_norm(d2 - d1, mask32)
            if not mask32 and abs(k1_minus_k2) > (1 << 50):
                continue
            if k1 < k2:
                nd[(k1, k2)] = k1_minus_k2
            else:
                nd[(k2, k1)] = ((-k1_minus_k2) & 0xFFFFFFFF) if mask32 else -k1_minus_k2
    return nd


def _diff_meet(
    d1: Dict[Tuple[Tuple, Tuple], int],
    d2: Dict[Tuple[Tuple, Tuple], int],
) -> Dict[Tuple[Tuple, Tuple], int]:
    """Intersection meet of two transitively closed difference maps (preserves transitivity)."""
    if len(d1) <= len(d2):
        return {k: v for k, v in d1.items() if d2.get(k) == v}
    return {k: v for k, v in d2.items() if d1.get(k) == v}


_X86_JCC_INVERT = {
    "je": "jne", "jz": "jnz", "jne": "je", "jnz": "jz",
    "jb": "jae", "jnae": "jae", "jc": "jnc", "jae": "jb", "jnb": "jb", "jnc": "jc",
    "jbe": "ja", "jna": "ja", "ja": "jbe", "jnbe": "jbe",
    "jl": "jge", "jnge": "jge", "jge": "jl", "jnl": "jl",
    "jle": "jg", "jng": "jg", "jg": "jle", "jnle": "jle",
    "js": "jns", "jns": "js",
}
_X86_JCC_FLIP_OPERANDS = {
    "jb": "ja", "jnae": "ja", "jc": "ja",
    "ja": "jb", "jnbe": "jb",
    "jbe": "jae", "jna": "jae",
    "jae": "jbe", "jnb": "jbe", "jnc": "jbe",
    "jl": "jg", "jnge": "jg",
    "jg": "jl", "jnle": "jl",
    "jle": "jge", "jng": "jge",
    "jge": "jle", "jnl": "jle",
    "jne": "jne", "jnz": "jnz",
    "je": "je", "jz": "jz",
    "jns": "jns", "js": "js",
}


def _x86_op_bitwidth(mnem: str, op: str) -> int:
    """Return operand bitwidth (64, 32, 16, 8, or -8 for high-8-bit %ah..%dh)."""
    tok = op.strip().lower()
    if tok in ("%ah", "%bh", "%ch", "%dh"):
        return -8
    if tok in (
        "%al", "%bl", "%cl", "%dl", "%sil", "%dil", "%bpl", "%spl",
        "%r8b", "%r9b", "%r10b", "%r11b", "%r12b", "%r13b", "%r14b", "%r15b",
    ):
        return 8
    if tok in (
        "%ax", "%bx", "%cx", "%dx", "%si", "%di", "%bp", "%sp",
        "%r8w", "%r9w", "%r10w", "%r11w", "%r12w", "%r13w", "%r14w", "%r15w",
    ):
        return 16
    if tok in (
        "%eax", "%ebx", "%ecx", "%edx", "%esi", "%edi", "%ebp", "%esp",
        "%r8d", "%r9d", "%r10d", "%r11d", "%r12d", "%r13d", "%r14d", "%r15d",
    ):
        return 32
    if tok in (
        "%rax", "%rbx", "%rcx", "%rdx", "%rsi", "%rdi", "%rbp", "%rsp",
        "%r8", "%r9", "%r10", "%r11", "%r12", "%r13", "%r14", "%r15",
    ):
        return 64
    ml = mnem.lower().strip()
    if ml.endswith("b") and ml not in ("jb", "jnb", "sub"):
        return 8
    if ml.endswith("w"):
        return 16
    if ml.endswith("l"):
        return 32
    return 64


def _simulate_x86_const_trips(
    init_v: int,
    bound_v: int,
    step: int,
    continue_jmnem: str,
    ind_is_dst: bool,
    pre_step_cmp: bool,
    width_bits: int,
    max_probe: int = 17,
) -> Optional[int]:
    """Simulate up to `max_probe` iterations of an exact `width_bits`-bit x86 constant loop.
    Checks ordered unsigned (`jb`/`jbe`/`ja`/`jae`) and signed (`jl`/`jle`/`jg`/`jge`/`jns`)
    comparisons on the real machine register values BEFORE any modular subtraction wraparound."""
    if step == 0 or width_bits not in (8, 16, 32, 64):
        return None
    jm = continue_jmnem if ind_is_dst else _X86_JCC_FLIP_OPERANDS.get(continue_jmnem, continue_jmnem)
    valid_jms = (
        "jne", "jnz", "je", "jz",
        "jb", "jnae", "jc", "jbe", "jna",
        "ja", "jnbe", "jae", "jnb", "jnc",
        "jl", "jnge", "jle", "jng",
        "jg", "jnle", "jge", "jnl",
        "jns", "js",
    )
    if jm not in valid_jms:
        return None
    mask = (1 << width_bits) - 1
    sign_bit = 1 << (width_bits - 1)
    cur = init_v & mask
    u_b = bound_v & mask
    s_b = u_b - (1 << width_bits) if (u_b & sign_bit) else u_b

    for trip in range(1, max_probe + 1):
        if not pre_step_cmp:
            cur = (cur + step) & mask
        u_cur = cur
        s_cur = u_cur - (1 << width_bits) if (u_cur & sign_bit) else u_cur
        diff_u = (u_cur - u_b) & mask
        sf = bool(diff_u & sign_bit)
        if jm in ("jne", "jnz"):
            cont = u_cur != u_b
        elif jm in ("je", "jz"):
            cont = u_cur == u_b
        elif jm in ("jb", "jnae", "jc"):
            cont = u_cur < u_b
        elif jm in ("jbe", "jna"):
            cont = u_cur <= u_b
        elif jm in ("ja", "jnbe"):
            cont = u_cur > u_b
        elif jm in ("jae", "jnb", "jnc"):
            cont = u_cur >= u_b
        elif jm in ("jl", "jnge"):
            cont = s_cur < s_b
        elif jm in ("jle", "jng"):
            cont = s_cur <= s_b
        elif jm in ("jg", "jnle"):
            cont = s_cur > s_b
        elif jm in ("jge", "jnl"):
            cont = s_cur >= s_b
        elif jm == "jns":
            cont = not sf
        else:
            cont = sf
        if not cont:
            return trip
        if pre_step_cmp:
            cur = (cur + step) & mask
    return max_probe


def _compute_x86_symbolic_diff_trips(
    d_ei_mod: int,
    step: int,
    continue_jmnem: str,
    ind_is_dst: bool,
    pre_step_cmp: bool,
    use_32: bool,
) -> Optional[int]:
    """Sound trip-count deduction from modular symbolic difference `d_ei_mod = (end - init) mod 2^W`."""
    if step == 0:
        return None
    width = 32 if use_32 else 64
    mask = (1 << width) - 1
    sign_bit = 1 << (width - 1)
    u_diff = d_ei_mod & mask
    s_diff = u_diff - (1 << width) if (u_diff & sign_bit) else u_diff
    jm = continue_jmnem if ind_is_dst else _X86_JCC_FLIP_OPERANDS.get(continue_jmnem, continue_jmnem)

    if jm in ("jne", "jnz"):
        if step > 0:
            dist = u_diff
        else:
            dist = -((-u_diff) & mask)
        return _compute_x86_trips(dist, step, continue_jmnem, ind_is_dst, pre_step_cmp)

    if step > 0:
        if s_diff > 0:
            return _compute_x86_trips(s_diff, step, continue_jmnem, ind_is_dst, pre_step_cmp)
        if jm in ("jl", "jnge"):
            return 1
        if jm in ("jle", "jng"):
            if s_diff < 0:
                return 1
            return 2 if pre_step_cmp else 1
        return None
    else:
        if s_diff < 0:
            return _compute_x86_trips(s_diff, step, continue_jmnem, ind_is_dst, pre_step_cmp)
        if jm in ("jg", "jnle"):
            return 1
        if jm in ("jge", "jnl", "jns"):
            if s_diff > 0:
                return 1
            return 2 if pre_step_cmp else 1
        return None


def _compute_x86_trips(
    dist: int,
    step: int,
    continue_jmnem: str,
    ind_is_dst: bool,
    pre_step_cmp: bool = False,
) -> Optional[int]:
    """Compute exact trip count `T >= 1` for a constant-step x86 induction loop, or `None`."""
    if step == 0:
        return None
    jm = continue_jmnem
    if not ind_is_dst:
        jm = _X86_JCC_FLIP_OPERANDS.get(jm, jm)
    if step > 0:
        k = step
        if jm in ("jne", "jnz"):
            if pre_step_cmp:
                return (dist // k) + 1 if dist >= 0 and (dist % k) == 0 else None
            return (dist // k) if dist > 0 and (dist % k) == 0 else None
        if jm in ("jb", "jnae", "jc", "jl", "jnge"):
            if pre_step_cmp:
                if dist < 0:
                    return None
                return 1 if dist == 0 else ((dist + k - 1) // k) + 1
            return ((dist + k - 1) // k) if dist > 0 else None
        if jm in ("jbe", "jna", "jle", "jng"):
            if dist < 0:
                return None
            return (dist // k) + (2 if pre_step_cmp else 1)
        return None
    k = -step
    rdist = -dist
    if jm in ("jne", "jnz"):
        if pre_step_cmp:
            return (rdist // k) + 1 if rdist >= 0 and (rdist % k) == 0 else None
        return (rdist // k) if rdist > 0 and (rdist % k) == 0 else None
    if jm in ("ja", "jnbe", "jg", "jnle"):
        if pre_step_cmp:
            if rdist < 0:
                return None
            return 1 if rdist == 0 else ((rdist + k - 1) // k) + 1
        return ((rdist + k - 1) // k) if rdist > 0 else None
    if jm in ("jae", "jnb", "jnc", "jge", "jnl", "jns"):
        if rdist < 0:
            return None
        return (rdist // k) + (2 if pre_step_cmp else 1)
    return None


def _is_valid_x86_loop_jcc(step: int, continue_jmnem: str, ind_is_dst: bool) -> bool:
    """Return True if `continue_jmnem` is a valid bounded continuation test for `step`."""
    if step == 0:
        return False
    jm = continue_jmnem if ind_is_dst else _X86_JCC_FLIP_OPERANDS.get(continue_jmnem, continue_jmnem)
    if step > 0:
        return jm in ("jne", "jnz", "jb", "jnae", "jc", "jl", "jnge", "jbe", "jna", "jle", "jng")
    return jm in ("jne", "jnz", "ja", "jnbe", "jg", "jnle", "jae", "jnb", "jnc", "jge", "jnl", "jns")


def _classify_x86_inner_simd_loop(
    lnodes: Set[int],
    insns: Sequence[Tuple[int, str, str, str, str]],
    adj: Sequence[Sequence[int]],
    radj: Sequence[Sequence[int]],
    const_out: Sequence[Dict[str, Optional[int]]],
    reachable: Sequence[bool],
    written_gprs: Sequence[Optional[str]],
    diff64_out: Sequence[Optional[Dict[Tuple[Tuple, Tuple], int]]],
    diff32_out: Sequence[Optional[Dict[Tuple[Tuple, Tuple], int]]],
    orig_out: Sequence[Optional[Dict[str, Optional[FrozenSet[str]]]]],
    orig_slots_out: Sequence[Optional[Dict[Tuple[str, int], Optional[FrozenSet[str]]]]],
    orig_first_out: Sequence[Optional[Dict[str, Optional[FrozenSet[str]]]]],
    orig_first_slots_out: Sequence[Optional[Dict[Tuple[str, int], Optional[FrozenSet[str]]]]],
    exact_in: Sequence[Dict[str, Optional[Tuple[str, int]]]],
    const_in: Sequence[Dict[str, Optional[int]]],
    in_sets: Sequence[Set[str]],
    ub_out: Optional[Sequence[Optional[Dict[str, int]]]] = None,
    ub_slots_out: Optional[Sequence[Optional[Dict[Tuple[str, int], int]]]] = None,
    span_out: Optional[Sequence[Optional[Dict[str, Tuple[FrozenSet[str], int]]]]] = None,
    span_slots_out: Optional[Sequence[Optional[Dict[Tuple[str, int], Tuple[FrozenSet[str], int]]]]] = None,
) -> str:
    """3-valued fail-closed classifier for an inner x86 SIMD loop:
    - 'SHORT'     : proven <= 16 trips (MUST NEVER suppress enclosing outer loop)
    - 'LONG'      : explicitly proven > 16 constant trips (e.g. 17-trip or 64-trip 4 KiB L1D strip)
    - 'RUNTIME'   : explicitly proven induction loop bounded by a genuinely runtime-sourced bound
    - 'UNCERTAIN' : unproven trip count (FAIL-CLOSED: MUST NOT suppress real enclosing loops!)
    """
    entry_hdrs = [bi for bi in lnodes if any((p not in lnodes and reachable[p]) for p in radj[bi])]
    outside_preds: List[int] = []
    for h in entry_hdrs:
        for p in radj[h]:
            if p not in lnodes and reachable[p] and p not in outside_preds:
                outside_preds.append(p)

    def _eval_branch_class(
        creg: str,
        step: int,
        continue_jmnem: str,
        use_32: bool,
        cmp_target: Tuple,
        ind_is_dst: bool,
        pre_step_cmp: bool = False,
        op_bits: int = 64,
        allow_multi_writer: bool = False,
    ) -> str:
        if not outside_preds or step == 0 or op_bits == -8:
            return "UNCERTAIN"
        # Guard against multi-step unrolled loops (e.g. `add $0x40; add $0x40; cmp $0x800`):
        # sum exact constant steps on straight-line single-block loops, otherwise fail-closed.
        if not allow_multi_writer:
            c_writers = [bi for bi in lnodes if written_gprs[bi] == creg]
            if len(c_writers) > 1:
                if not all(sum(1 for w in adj[bi] if w in lnodes) <= 1 for bi in lnodes):
                    return "UNCERTAIN"
                total_step = 0
                for wi in c_writers:
                    wm = insns[wi][1].lower().strip()
                    wparts = _split_att_operands(insns[wi][2][len(insns[wi][1]):].strip())
                    wsi = _extract_const_step(wm, wparts, creg, creg)
                    if wsi is None:
                        return "UNCERTAIN"
                    sv, s32, sbits = wsi
                    if (sv > 0) != (step > 0) or sbits in (-8, 8, 16):
                        return "UNCERTAIN"
                    use_32 = use_32 or s32
                    total_step += sv
                if total_step == 0:
                    return "UNCERTAIN"
                step = total_step
        tkind = cmp_target[0]
        p_classes: List[str] = []
        for p in outside_preds:
            trips: Optional[int] = None
            eff_w = op_bits if op_bits in (8, 16) else (32 if use_32 else 64)
            if op_bits in (8, 16):
                if tkind == "CONST":
                    bound = cmp_target[1]
                    init_v = const_out[p].get(creg)
                    if init_v is not None:
                        trips = _simulate_x86_const_trips(
                            init_v, bound, step, continue_jmnem, ind_is_dst, pre_step_cmp, op_bits
                        )
                elif tkind == "REG":
                    inv_reg = cmp_target[1]
                    init_c = const_out[p].get(creg)
                    end_c = const_out[p].get(inv_reg)
                    if init_c is not None and end_c is not None:
                        trips = _simulate_x86_const_trips(
                            init_c, end_c, step, continue_jmnem, ind_is_dst, pre_step_cmp, op_bits
                        )
                if trips is not None:
                    p_classes.append("SHORT" if trips <= 16 else "LONG")
                else:
                    p_classes.append("UNCERTAIN")
                continue
            if tkind == "CONST":
                bound = cmp_target[1]
                init_v = const_out[p].get(creg)
                if init_v is not None:
                    trips = _simulate_x86_const_trips(
                        init_v, bound, step, continue_jmnem, ind_is_dst, pre_step_cmp, eff_w
                    )
            elif tkind == "REG":
                inv_reg = cmp_target[1]
                init_c = const_out[p].get(creg)
                end_c = const_out[p].get(inv_reg)
                if init_c is not None and end_c is not None:
                    trips = _simulate_x86_const_trips(
                        init_c, end_c, step, continue_jmnem, ind_is_dst, pre_step_cmp, eff_w
                    )
                if trips is None:
                    dmap = diff32_out[p] if use_32 else diff64_out[p]
                    if dmap is not None:
                        d_ei = _diff_get(dmap, ("r", inv_reg), ("r", creg), use_32)
                        if d_ei is not None:
                            trips = _compute_x86_symbolic_diff_trips(
                                d_ei, step, continue_jmnem, ind_is_dst, pre_step_cmp, use_32
                            )
            elif tkind == "SLOT":
                skey = cmp_target[1]
                dmap = diff32_out[p] if use_32 else diff64_out[p]
                if dmap is not None:
                    d_ei = _diff_get(dmap, ("s", skey[0], skey[1]), ("r", creg), use_32)
                    if d_ei is not None:
                        trips = _compute_x86_symbolic_diff_trips(
                            d_ei, step, continue_jmnem, ind_is_dst, pre_step_cmp, use_32
                        )

            if trips is not None:
                p_classes.append("SHORT" if trips <= 16 else "LONG")
                continue

            if not _is_valid_x86_loop_jcc(step, continue_jmnem, ind_is_dst):
                p_classes.append("UNCERTAIN")
                continue

            omap = orig_out[p]
            if omap is None:
                p_classes.append("UNCERTAIN")
                continue
            o_ind = omap.get(creg)
            ofmap = orig_first_out[p]
            ub_p = ub_out[p] if ub_out is not None else None
            ubs_p = ub_slots_out[p] if ub_slots_out is not None else None
            sp_p = span_out[p] if span_out is not None else None
            sps_p = span_slots_out[p] if span_slots_out is not None else None
            if tkind == "CONST":
                bound = cmp_target[1]
                if bound > 0 and step > 0 and (bound // step) <= 16:
                    p_classes.append("SHORT")
                elif bound == 0 and step < 0:
                    u_ind = ub_p.get(creg) if ub_p is not None else None
                    if u_ind is not None and (u_ind // (-step)) <= 16:
                        p_classes.append("SHORT")
                    elif o_ind is not None and bool(o_ind):
                        p_classes.append("RUNTIME")
                    else:
                        p_classes.append("UNCERTAIN")
                else:
                    p_classes.append("UNCERTAIN")
            elif tkind == "REG":
                inv_reg = cmp_target[1]
                o_end = omap.get(inv_reg)
                u_end = ub_p.get(inv_reg) if ub_p is not None else None
                sp_end = sp_p.get(inv_reg) if sp_p is not None else None
                sp_ind = sp_p.get(creg) if sp_p is not None else None
                ind_o = o_ind if o_ind is not None else (ofmap.get(creg) if ofmap is not None else None)
                if (
                    u_end is not None
                    and step > 0
                    and (u_end // step) <= 16
                    and (
                        (const_out[p].get(creg) is not None and const_out[p][creg] >= 0)  # type: ignore[operator]
                        or (ub_p is not None and creg in ub_p)
                    )
                ):
                    p_classes.append("SHORT")
                elif (
                    sp_end is not None
                    and step > 0
                    and ind_o is not None
                    and sp_end[0] == ind_o
                    and (sp_end[1] // step) <= 16
                ):
                    p_classes.append("SHORT")
                elif (
                    sp_ind is not None
                    and step < 0
                    and o_end is not None
                    and sp_ind[0] == o_end
                    and (sp_ind[1] // (-step)) <= 16
                ):
                    p_classes.append("SHORT")
                elif o_ind is not None and o_end is not None and bool(o_ind ^ o_end):
                    p_classes.append("RUNTIME")
                elif o_end is not None and bool(o_end) and o_ind is None and ofmap is not None:
                    f_ind = ofmap.get(creg)
                    f_end = ofmap.get(inv_reg)
                    p_classes.append(
                        "RUNTIME" if (f_ind is not None and f_end is not None and bool(f_end - f_ind)) else "UNCERTAIN"
                    )
                else:
                    p_classes.append("UNCERTAIN")
            elif tkind == "SLOT":
                skey = cmp_target[1]
                osmap = orig_slots_out[p]
                o_end = osmap.get(skey) if osmap is not None else None
                u_end = ubs_p.get(skey) if ubs_p is not None else None
                sp_end = sps_p.get(skey) if sps_p is not None else None
                sp_ind = sp_p.get(creg) if sp_p is not None else None
                ind_o = o_ind if o_ind is not None else (ofmap.get(creg) if ofmap is not None else None)
                if (
                    u_end is not None
                    and step > 0
                    and (u_end // step) <= 16
                    and (
                        (const_out[p].get(creg) is not None and const_out[p][creg] >= 0)  # type: ignore[operator]
                        or (ub_p is not None and creg in ub_p)
                    )
                ):
                    p_classes.append("SHORT")
                elif (
                    sp_end is not None
                    and step > 0
                    and ind_o is not None
                    and sp_end[0] == ind_o
                    and (sp_end[1] // step) <= 16
                ):
                    p_classes.append("SHORT")
                elif (
                    sp_ind is not None
                    and step < 0
                    and o_end is not None
                    and sp_ind[0] == o_end
                    and (sp_ind[1] // (-step)) <= 16
                ):
                    p_classes.append("SHORT")
                elif o_ind is not None and o_end is not None and bool(o_ind ^ o_end):
                    p_classes.append("RUNTIME")
                elif o_end is not None and bool(o_end) and o_ind is None and ofmap is not None:
                    f_ind = ofmap.get(creg)
                    ofsmap = orig_first_slots_out[p]
                    f_end = ofsmap.get(skey) if ofsmap is not None else None
                    p_classes.append(
                        "RUNTIME" if (f_ind is not None and f_end is not None and bool(f_end - f_ind)) else "UNCERTAIN"
                    )
                else:
                    p_classes.append("UNCERTAIN")
            elif tkind == "MEM":
                p_classes.append("UNCERTAIN")
            else:
                p_classes.append("UNCERTAIN")

        if any(c == "SHORT" for c in p_classes):
            return "SHORT"
        if p_classes and all(c == "LONG" for c in p_classes):
            return "LONG"
        if p_classes and all(c in ("LONG", "RUNTIME") for c in p_classes):
            return "RUNTIME"
        return "UNCERTAIN"

    def _is_loop_const_bound(reg: str) -> Optional[int]:
        if not outside_preds:
            return None
        if any(written_gprs[bi] == reg for bi in lnodes):
            return None
        vals: Set[int] = set()
        for p in outside_preds:
            cv = const_out[p].get(reg)
            if cv is None:
                return None
            vals.add(cv)
        if len(vals) == 1:
            return next(iter(vals))
        return None

    def _extract_const_step(
        cm: str,
        cparts: Sequence[str],
        target_reg: str,
        orig_r: str,
    ) -> Optional[Tuple[int, bool, int]]:
        """If instruction `(cm, cparts)` updates `target_reg` as `orig_r + const_step`,
        return `(step, is_32bit, op_bits)`."""
        if cm in ("lea", "leal", "leaq") and len(cparts) == 2:
            if _norm_x86_gpr(cparts[1]) == target_reg:
                m_src = _parse_x86_mem_operand(cparts[0])
                if m_src is not None:
                    md, mb, mi, ms = m_src
                    ob = _x86_op_bitwidth(cm, cparts[1])
                    is_32 = ob == 32
                    if is_32 and (1 << 31) <= md < (1 << 32):
                        md -= (1 << 32)
                    if mb == orig_r and mi is None and md != 0:
                        return (md, is_32, ob)
                    if mi == orig_r and ms == 1 and mb is None and md != 0:
                        return (md, is_32, ob)
            return None
        if cm in ("dec", "decb", "decw", "decl", "decq") and len(cparts) == 1:
            r = _norm_x86_gpr(cparts[0])
            if r == target_reg and r == orig_r:
                ob = _x86_op_bitwidth(cm, cparts[0])
                return (-1, ob == 32, ob)
            return None
        if cm in ("inc", "incb", "incw", "incl", "incq") and len(cparts) == 1:
            r = _norm_x86_gpr(cparts[0])
            if r == target_reg and r == orig_r:
                ob = _x86_op_bitwidth(cm, cparts[0])
                return (1, ob == 32, ob)
            return None
        if cm in ("sub", "subb", "subw", "subl", "subq") and len(cparts) == 2:
            r = _norm_x86_gpr(cparts[1])
            if r == target_reg and r == orig_r:
                imm = _parse_x86_imm(cparts[0])
                if imm is not None:
                    ob = _x86_op_bitwidth(cm, cparts[1])
                    is_32 = ob == 32
                    imm = _to_s32(imm) if is_32 else _to_s64(imm)
                    if imm != 0:
                        return (-imm, is_32, ob)
            return None
        if cm in ("add", "addb", "addw", "addl", "addq") and len(cparts) == 2:
            r = _norm_x86_gpr(cparts[1])
            if r == target_reg and r == orig_r:
                imm = _parse_x86_imm(cparts[0])
                if imm is not None:
                    ob = _x86_op_bitwidth(cm, cparts[1])
                    is_32 = ob == 32
                    imm = _to_s32(imm) if is_32 else _to_s64(imm)
                    if imm != 0:
                        return (imm, is_32, ob)
            return None
        return None

    def _slot_written_in_loop(skey: Tuple[str, int]) -> bool:
        for bi in lnodes:
            bm = insns[bi][1].lower().strip()
            if bm in ("mov", "movq", "movl", "add", "addq", "sub", "subq"):
                bp = _split_att_operands(insns[bi][2][len(insns[bi][1]):].strip())
                if len(bp) == 2:
                    m_d = _parse_x86_mem_operand(bp[1])
                    if m_d is not None and _resolve_x86_exact_slot(m_d, exact_in[bi], const_in[bi]) == skey:
                        return True
        return False

    branch_classes: List[str] = []

    for u in lnodes:
        _addr, mnem, code, _rc, _orig = insns[u]
        ml = mnem.lower().strip()
        if ml.startswith("loop"):
            bcls = _eval_branch_class("rcx", -1, "jne", ml.endswith("l"), ("CONST", 0), True, False)
            if bcls == "SHORT":
                return "SHORT"
            branch_classes.append(bcls)
            continue
        if not ml.startswith("j") or ml in ("jmp", "jmpq"):
            continue
        is_loop_branch = any(w in lnodes for w in adj[u]) and any(
            (w not in lnodes) or (w in lnodes and insns[u][0] >= insns[w][0]) for w in adj[u]
        )
        if not is_loop_branch:
            continue

        tgt_ws = [w for w in adj[u] if w != u + 1]
        if tgt_ws and tgt_ws[0] not in lnodes and (u + 1) in lnodes:
            continue_jmnem = _X86_JCC_INVERT.get(ml, ml)
        else:
            continue_jmnem = ml

        tested_reg: Optional[str] = None
        orig_reg: Optional[str] = None
        cmp_target: Tuple = ("CONST", 0)
        cmp_is_32 = False
        cmp_bits = 64
        ind_is_dst = True
        pre_step_cmp = False
        small_imm_fallback = False
        found_ind_update = False
        step_seen_in_walk: Dict[str, Tuple[int, bool, int, int]] = {}
        visited_back: Set[int] = {u}
        cur = u
        while True:
            if len(radj[cur]) != 1 or radj[cur][0] not in lnodes:
                break
            ci = radj[cur][0]
            if ci in visited_back:
                break
            visited_back.add(ci)
            cur = ci

            cm = insns[ci][1].lower().strip()
            cparts = _split_att_operands(insns[ci][2][len(insns[ci][1]):].strip())

            if tested_reg is None:
                if cm in ("cmp", "cmpb", "cmpw", "cmpl", "cmpq"):
                    if len(cparts) == 2:
                        cb0 = _x86_op_bitwidth(cm, cparts[0]) if _norm_x86_gpr(cparts[0]) is not None else 64
                        cb1 = _x86_op_bitwidth(cm, cparts[1]) if _norm_x86_gpr(cparts[1]) is not None else 64
                        if cm == "cmpb" or cb0 in (-8, 8) or cb1 in (-8, 8):
                            cmp_bits = -8 if (cb0 == -8 or cb1 == -8) else 8
                        elif cm == "cmpw" or cb0 == 16 or cb1 == 16:
                            cmp_bits = 16
                        elif cm == "cmpl" or cb0 == 32 or cb1 == 32:
                            cmp_bits = 32
                        else:
                            cmp_bits = 64
                        cmp_is_32 = cmp_bits == 32
                        imm = _parse_x86_imm(cparts[0])
                        r1 = _norm_x86_gpr(cparts[1])
                        if imm is not None:
                            if r1 is not None:
                                tested_reg = r1
                                orig_reg = r1
                                cmp_target = ("CONST", imm)
                                ind_is_dst = True
                                small_imm_fallback = 0 < imm <= 16
                                continue
                            if 0 < imm <= 16:
                                return "SHORT"
                        r0 = _norm_x86_gpr(cparts[0])
                        r0_cb = _is_loop_const_bound(r0) if r0 is not None else None
                        r1_cb = _is_loop_const_bound(r1) if r1 is not None else None
                        if (r0_cb is not None and 0 < r0_cb <= 16) or (r1_cb is not None and 0 < r1_cb <= 16):
                            return "SHORT"
                        if r0 is not None and r1 is not None and r0 != r1:
                            r0_w = any(written_gprs[bi] == r0 for bi in lnodes)
                            r1_w = any(written_gprs[bi] == r1 for bi in lnodes)
                            if r0_w and not r1_w:
                                tested_reg = r0
                                orig_reg = r0
                                cmp_target = ("REG", r1)
                                ind_is_dst = False
                                continue
                            if r1_w and not r0_w:
                                tested_reg = r1
                                orig_reg = r1
                                cmp_target = ("REG", r0)
                                ind_is_dst = True
                                continue
                        for mem_tok, reg_cand, reg_is_dst in ((cparts[0], r1, True), (cparts[1], r0, False)):
                            if reg_cand is not None:
                                m_op = _parse_x86_mem_operand(mem_tok)
                                if m_op is not None:
                                    skey = _resolve_x86_exact_slot(m_op, exact_in[ci], const_in[ci])
                                    if skey is not None and not _slot_written_in_loop(skey):
                                        tested_reg = reg_cand
                                        orig_reg = reg_cand
                                        cmp_target = ("SLOT", skey)
                                        ind_is_dst = reg_is_dst
                                        break
                                    if (
                                        skey is None
                                        and m_op[1] != "rip"
                                        and (m_op[1] is None or m_op[1] not in in_sets[ci])
                                        and (m_op[2] is None or m_op[2] not in in_sets[ci])
                                    ):
                                        tested_reg = reg_cand
                                        orig_reg = reg_cand
                                        cmp_target = ("MEM", ci)
                                        ind_is_dst = reg_is_dst
                                        break
                        if tested_reg is not None:
                            continue
                    break
                if cm in ("test", "testb", "testw", "testl", "testq"):
                    if len(cparts) == 2:
                        r0 = _norm_x86_gpr(cparts[0])
                        r1 = _norm_x86_gpr(cparts[1])
                        if r0 is not None and r0 == r1:
                            tested_reg = r0
                            orig_reg = r0
                            cmp_target = ("CONST", 0)
                            cmp_bits = _x86_op_bitwidth(cm, cparts[0])
                            cmp_is_32 = cmp_bits == 32
                            ind_is_dst = True
                            continue
                    break
                if cm in ("dec", "decb", "decw", "decl", "decq") and len(cparts) == 1:
                    r = _norm_x86_gpr(cparts[0])
                    if r is not None:
                        ob = _x86_op_bitwidth(cm, cparts[0])
                        bcls = _eval_branch_class(r, -1, continue_jmnem, ob == 32, ("CONST", 0), True, False, ob)
                        if bcls == "SHORT":
                            return "SHORT"
                        branch_classes.append(bcls)
                    break
                if cm in ("inc", "incb", "incw", "incl", "incq") and len(cparts) == 1:
                    r = _norm_x86_gpr(cparts[0])
                    if r is not None:
                        ob = _x86_op_bitwidth(cm, cparts[0])
                        bcls = _eval_branch_class(r, 1, continue_jmnem, ob == 32, ("CONST", 0), True, False, ob)
                        if bcls == "SHORT":
                            return "SHORT"
                        branch_classes.append(bcls)
                    break
                if cm in ("sub", "subb", "subw", "subl", "subq") and len(cparts) == 2:
                    imm = _parse_x86_imm(cparts[0])
                    r = _norm_x86_gpr(cparts[1])
                    if imm is not None and r is not None:
                        ob = _x86_op_bitwidth(cm, cparts[1])
                        is_32 = ob == 32
                        imm = _to_s32(imm) if is_32 else _to_s64(imm)
                        if imm != 0:
                            bcls = _eval_branch_class(r, -imm, continue_jmnem, is_32, ("CONST", 0), True, False, ob)
                            if bcls == "SHORT":
                                return "SHORT"
                            branch_classes.append(bcls)
                    break
                if cm in ("add", "addb", "addw", "addl", "addq") and len(cparts) == 2:
                    imm = _parse_x86_imm(cparts[0])
                    r = _norm_x86_gpr(cparts[1])
                    if imm is not None and r is not None:
                        ob = _x86_op_bitwidth(cm, cparts[1])
                        is_32 = ob == 32
                        imm = _to_s32(imm) if is_32 else _to_s64(imm)
                        if imm != 0:
                            bcls = _eval_branch_class(r, imm, continue_jmnem, is_32, ("CONST", 0), True, False, ob)
                            if bcls == "SHORT":
                                return "SHORT"
                            branch_classes.append(bcls)
                    break
                if _is_x86_flag_preserving(cm):
                    continue
                break
            else:
                assert orig_reg is not None
                if cm in ("call", "callq"):
                    if tested_reg in _X86_CALLER_SAVED_GPRS:
                        break
                    continue
                step_info = _extract_const_step(cm, cparts, tested_reg, orig_reg)
                if step_info is not None:
                    found_ind_update = True
                    st_val, is_32, st_bits = step_info
                    eff_bits = -8 if (st_bits == -8 or cmp_bits == -8) else min(st_bits, cmp_bits)
                    bcls = _eval_branch_class(
                        orig_reg, st_val, continue_jmnem, is_32 or cmp_is_32, cmp_target, ind_is_dst, pre_step_cmp, eff_bits
                    )
                    if bcls == "SHORT":
                        return "SHORT"
                    branch_classes.append(bcls)
                    break
                # 2-register recurrence: `lea disp(%mb), %tested_reg; ...; mov %tested_reg, %mb`
                if cm in ("lea", "leal", "leaq") and len(cparts) == 2 and _norm_x86_gpr(cparts[1]) == tested_reg:
                    m_src = _parse_x86_mem_operand(cparts[0])
                    if m_src is not None:
                        md, mb, mi, ms = m_src
                        ob = _x86_op_bitwidth(cm, cparts[1])
                        is_32 = ob == 32
                        if is_32 and (1 << 31) <= md < (1 << 32):
                            md -= (1 << 32)
                        base_c = mb if (mb is not None and mi is None) else (mi if (mi is not None and ms == 1 and mb is None) else None)
                        if base_c is not None and base_c != tested_reg and md != 0:
                            mb_writers = [bi for bi in lnodes if written_gprs[bi] == base_c]
                            if len(mb_writers) == 1:
                                mwm = insns[mb_writers[0]][1].lower().strip()
                                mwp = _split_att_operands(insns[mb_writers[0]][2][len(insns[mb_writers[0]][1]):].strip())
                                if mwm in ("mov", "movl", "movq") and len(mwp) == 2 and _norm_x86_gpr(mwp[0]) == tested_reg:
                                    found_ind_update = True
                                    eff_bits = -8 if (ob == -8 or cmp_bits == -8) else min(ob, cmp_bits)
                                    bcls = _eval_branch_class(
                                        base_c, md, continue_jmnem, is_32 or cmp_is_32, cmp_target, ind_is_dst, False, eff_bits, True
                                    )
                                    if bcls == "SHORT":
                                        return "SHORT"
                                    branch_classes.append(bcls)
                                    break
                if cm in ("mov", "movl", "movq") and len(cparts) == 2:
                    rd = _norm_x86_gpr(cparts[1])
                    if rd == tested_reg:
                        rs = _norm_x86_gpr(cparts[0])
                        if rs is not None:
                            if rs != tested_reg and orig_reg == tested_reg:
                                tested_reg = rs
                                orig_reg = rs
                                if rs in step_seen_in_walk:
                                    st_val, st_32, st_bits, _wi = step_seen_in_walk[rs]
                                    found_ind_update = True
                                    eff_bits = -8 if (st_bits == -8 or cmp_bits == -8) else min(st_bits, cmp_bits)
                                    bcls = _eval_branch_class(
                                        orig_reg, st_val, continue_jmnem, st_32 or cmp_is_32, cmp_target, ind_is_dst, True, eff_bits
                                    )
                                    if bcls == "SHORT":
                                        return "SHORT"
                                    branch_classes.append(bcls)
                                    break
                            else:
                                tested_reg = rs
                            continue
                        break
                    continue
                if cm.startswith("xchg"):
                    if len(cparts) == 2 and _norm_x86_gpr(cparts[0]) is not None and _norm_x86_gpr(cparts[0]) == _norm_x86_gpr(cparts[1]):
                        continue
                    if any(_norm_x86_gpr(op) == tested_reg for op in cparts):
                        break
                    continue
                if cm in ("mul", "mull", "mulq", "div", "divl", "divq", "idiv", "idivl", "idivq") and tested_reg in ("rax", "rdx"):
                    break
                wreg = written_gprs[ci]
                if wreg == tested_reg:
                    break
                if wreg is not None and wreg not in step_seen_in_walk:
                    w_step = _extract_const_step(cm, cparts, wreg, wreg)
                    if w_step is not None:
                        step_seen_in_walk[wreg] = (w_step[0], w_step[1], w_step[2], ci)
                continue

        if tested_reg is not None and orig_reg is not None and not found_ind_update:
            has_clobber_call = (orig_reg in _X86_CALLER_SAVED_GPRS) and any(
                insns[bi][1].lower().strip() in ("call", "callq") for bi in lnodes
            )
            if not has_clobber_call:
                writers = [bi for bi in lnodes if written_gprs[bi] == orig_reg]
                if len(writers) == 1:
                    wi = writers[0]
                    wm = insns[wi][1].lower().strip()
                    wparts = _split_att_operands(insns[wi][2][len(insns[wi][1]):].strip())
                    step_info = _extract_const_step(wm, wparts, orig_reg, orig_reg)
                    if step_info is not None:
                        found_ind_update = True
                        st_val, is_32, st_bits = step_info
                        eff_bits = -8 if (st_bits == -8 or cmp_bits == -8) else min(st_bits, cmp_bits)
                        bcls = _eval_branch_class(
                            orig_reg,
                            st_val,
                            continue_jmnem,
                            is_32 or cmp_is_32,
                            cmp_target,
                            ind_is_dst,
                            pre_step_cmp or (wi in visited_back),
                            eff_bits,
                        )
                        if bcls == "SHORT":
                            return "SHORT"
                        branch_classes.append(bcls)
            if not found_ind_update and small_imm_fallback:
                return "SHORT"

    if any(c == "LONG" for c in branch_classes):
        return "LONG"
    if any(c == "RUNTIME" for c in branch_classes):
        return "RUNTIME"
    return "UNCERTAIN"


def scan_avx512_hot_loop_zmm_spills(
    func_insns: Sequence[Tuple[str, Sequence[Tuple[int, str, str, str, str]]]],
) -> List[Tuple[str, str]]:
    """Detect 64-byte %zmm vector register spills/reloads inside hot CFG SIMD loops,
    preserving canonical frame-base identity across loop latches and stack-slot reloads,
    recognizing small constant-bounded countdown/cmp inner loops, tracking constant register
    indices, and scoping pointer-array call-setup exemptions strictly to individual proven
    write-only argument stores."""
    spills: List[Tuple[str, str]] = []
    for fn_name, insns in func_insns:
        n = len(insns)
        if n == 0 or not any("%zmm" in ins[2] for ins in insns):
            continue
        addr_to_idx = {ins[0]: idx for idx, ins in enumerate(insns)}
        adj: List[List[int]] = [[] for _ in range(n)]
        radj: List[List[int]] = [[] for _ in range(n)]

        for idx, (addr, mnem, code, raw_code, _orig) in enumerate(insns):
            ml = mnem.lower().strip()
            if ml in ("ret", "retq", "ud2", "hlt", "iret", "iretq"):
                continue
            if ml in ("call", "callq") and _is_noreturn_callee(raw_code):
                continue
            if ml.startswith("j") or ml.startswith("loop"):
                is_uncond = ml in ("jmp", "jmpq")
                is_ext_reloc = (
                    is_uncond
                    and "<reloc:" in raw_code
                    and not re.search(r"<reloc:[^:>]+:\.text", raw_code)
                )
                if not is_ext_reloc:
                    mb = BRANCH_TARGET_RE.match(raw_code) or BRANCH_TARGET_RE.match(code)
                    if mb:
                        tgt = int(mb.group(1), 16)
                        if tgt in addr_to_idx and not (is_uncond and tgt == addr and "<reloc:" in raw_code):
                            adj[idx].append(addr_to_idx[tgt])
                if is_uncond:
                    continue
            if idx + 1 < n:
                adj[idx].append(idx + 1)

        cyclic_sccs = _find_cyclic_sccs(adj)
        if not cyclic_sccs:
            continue

        for u in range(n):
            for v in adj[u]:
                radj[v].append(u)

        # Function-level forward dataflow tracking:
        # - `in_sets`: may-be-SP-derived GPRs (incl. active %rbp, reg-add/sub/and/lea/mov/cmov)
        # - `exact_in`: canonical `(root, offset)` stack pointers (tracking `sub`/`add`/`push`/`pop`/`and` on `rsp` & slot reloads)
        # - `slot_in`: stack slot `(root, slot_off)` -> canonical `(root, target_off)` pointer saved there (None = widened)
        # - `const_in` / `const_out`: known constant integer values in GPRs (for countdown loops & constant-indexed slots)
        in_sets: List[Set[str]] = [set() for _ in range(n)]
        in_sets[0] = {"rsp"}
        exact_in: List[Dict[str, Optional[Tuple[str, int]]]] = [{} for _ in range(n)]
        exact_in[0] = {"rsp": ("frame", 0)}
        slot_in: List[Dict[Tuple[str, int], Optional[Tuple[str, int]]]] = [{} for _ in range(n)]
        const_in: List[Dict[str, Optional[int]]] = [{} for _ in range(n)]
        const_out: List[Dict[str, Optional[int]]] = [{} for _ in range(n)]
        visited_fn: List[bool] = [False] * n
        visited_fn[0] = True
        written_gprs: List[Optional[str]] = [None] * n
        for idx, (_addr, mnem, code, _raw_code, _orig) in enumerate(insns):
            ml = mnem.lower().strip()
            if ml in ("call", "callq", "leave", "leaveq") or ml.startswith(("cmp", "test", "j", "set", "v", "push", "loop")):
                continue
            ops_str = code[len(mnem):].strip()
            parts = _split_att_operands(ops_str)
            if parts:
                dst = _norm_x86_gpr(parts[-1])
                if dst and dst != "rsp":
                    written_gprs[idx] = dst

        changed = True
        while changed:
            changed = False
            for idx, (_addr, mnem, code, _raw_code, _orig) in enumerate(insns):
                if not visited_fn[idx]:
                    continue
                cur = set(in_sets[idx]) | {"rsp"}
                cur_ex: Dict[str, Optional[Tuple[str, int]]] = dict(exact_in[idx])
                if "rsp" not in cur_ex:
                    cur_ex["rsp"] = ("frame", 0)
                cur_sl: Dict[Tuple[str, int], Optional[Tuple[str, int]]] = dict(slot_in[idx])
                cur_c: Dict[str, Optional[int]] = dict(const_in[idx])
                ml = mnem.lower().strip()
                if ml in ("call", "callq"):
                    cur -= _X86_CALLER_SAVED_GPRS
                    for cg in _X86_CALLER_SAVED_GPRS:
                        cur_ex.pop(cg, None)
                        cur_c[cg] = None
                elif ml.startswith("loop"):
                    cur.discard("rcx")
                    cur_ex.pop("rcx", None)
                    cur_c["rcx"] = None
                elif ml in ("cltq", "cdqe"):
                    cur.discard("rax")
                    cur_ex.pop("rax", None)
                    ac = cur_c.get("rax")
                    cur_c["rax"] = _to_s32(ac) if ac is not None else None
                else:
                    ops_str = code[len(mnem):].strip()
                    parts = _split_att_operands(ops_str)
                    dst = written_gprs[idx]
                    raw_dst = _norm_x86_gpr(parts[-1]) if parts else None

                    if ml in ("push", "pushq") and len(parts) == 1:
                        sreg = _norm_x86_gpr(parts[0])
                        rsp_ex = cur_ex.get("rsp")
                        if rsp_ex is not None:
                            new_rsp = (rsp_ex[0], rsp_ex[1] - 8)
                            cur_ex["rsp"] = new_rsp
                            if sreg is not None and sreg in cur_ex and cur_ex[sreg] is not None:
                                if len(cur_sl) < 64 or new_rsp in cur_sl:
                                    cur_sl[new_rsp] = cur_ex[sreg]
                            else:
                                cur_sl[new_rsp] = None
                    elif ml in ("pop", "popq") and len(parts) == 1:
                        rsp_ex = cur_ex.get("rsp")
                        saved_val = cur_sl.get(rsp_ex) if rsp_ex is not None else None
                        if rsp_ex is not None:
                            cur_ex["rsp"] = (rsp_ex[0], rsp_ex[1] + 8)
                        if dst is not None:
                            if saved_val is not None:
                                cur.add(dst)
                                cur_ex[dst] = saved_val
                            else:
                                cur.discard(dst)
                                cur_ex.pop(dst, None)
                            cur_c[dst] = None
                    elif ml in ("leave", "leaveq"):
                        rbp_ex = cur_ex.get("rbp")
                        if rbp_ex is not None:
                            saved_rbp = cur_sl.get(rbp_ex)
                            cur_ex["rsp"] = (rbp_ex[0], rbp_ex[1] + 8)
                            if saved_rbp is not None:
                                cur.add("rbp")
                                cur_ex["rbp"] = saved_rbp
                            else:
                                cur.discard("rbp")
                                cur_ex.pop("rbp", None)
                        else:
                            cur_ex["rsp"] = None
                            cur.discard("rbp")
                            cur_ex.pop("rbp", None)
                        cur_c["rbp"] = None
                    elif raw_dst == "rsp" and not ml.startswith(("cmp", "test", "j", "set", "v", "loop")):
                        rsp_ex = cur_ex.get("rsp")
                        if ml in ("sub", "subq") and len(parts) == 2:
                            simm = _parse_x86_imm(parts[0])
                            if rsp_ex is not None and simm is not None:
                                cur_ex["rsp"] = (rsp_ex[0], rsp_ex[1] - simm)
                            else:
                                cur_ex["rsp"] = None
                        elif ml in ("add", "addq") and len(parts) == 2:
                            simm = _parse_x86_imm(parts[0])
                            if rsp_ex is not None and simm is not None:
                                cur_ex["rsp"] = (rsp_ex[0], rsp_ex[1] + simm)
                            else:
                                cur_ex["rsp"] = None
                        elif ml in ("mov", "movq") and len(parts) == 2:
                            sreg = _norm_x86_gpr(parts[0])
                            if sreg is not None and sreg in cur_ex and cur_ex[sreg] is not None:
                                cur_ex["rsp"] = cur_ex[sreg]
                            else:
                                cur_ex["rsp"] = None
                        elif ml in ("lea", "leaq") and len(parts) == 2:
                            m_src = _parse_x86_mem_operand(parts[0])
                            resolved = _resolve_x86_exact_slot(m_src, cur_ex, cur_c)
                            cur_ex["rsp"] = resolved
                        elif ml in ("and", "andq") and len(parts) == 2:
                            simm = _parse_x86_imm(parts[0])
                            if (
                                rsp_ex is not None
                                and not rsp_ex[0].startswith("align(")
                                and simm is not None
                                and (simm < 0 or simm >= (1 << 32))
                            ):
                                cur_ex["rsp"] = (f"align({rsp_ex[0]},{rsp_ex[1]},{simm})", 0)
                            else:
                                cur_ex["rsp"] = None
                        else:
                            cur_ex["rsp"] = None
                    elif ml in ("mov", "movq") and len(parts) == 2 and dst is None:
                        sreg = _norm_x86_gpr(parts[0])
                        m_dst = _parse_x86_mem_operand(parts[1])
                        skey = _resolve_x86_exact_slot(m_dst, cur_ex, cur_c)
                        if skey is not None:
                            if sreg is not None and sreg in cur_ex and cur_ex[sreg] is not None:
                                if len(cur_sl) < 64 or skey in cur_sl:
                                    cur_sl[skey] = cur_ex[sreg]
                            else:
                                cur_sl[skey] = None
                    elif dst is not None:
                        is_sp_alias = False
                        new_ex: Optional[Tuple[str, int]] = None
                        new_c: Optional[int] = None
                        is_32 = _is_x86_32bit_op(ml, parts[-1] if parts else None)
                        if ml in ("xor", "xorl", "xorq") and len(parts) == 2 and _norm_x86_gpr(parts[0]) == dst:
                            new_c = 0
                        elif ml in ("mov", "movq", "movl", "movabs", "movabsq") and len(parts) == 2:
                            sreg = _norm_x86_gpr(parts[0])
                            simm = _parse_x86_imm(parts[0])
                            if sreg is not None:
                                if not is_32:
                                    is_sp_alias = sreg in cur
                                    new_ex = cur_ex.get(sreg)
                                sc = cur_c.get(sreg)
                                if sc is not None:
                                    new_c = _x86_mask_result(sc, is_32)
                            elif simm is not None:
                                new_c = _x86_mask_result(simm, is_32)
                            elif ml in ("mov", "movq") and not is_32:
                                m_src = _parse_x86_mem_operand(parts[0])
                                skey = _resolve_x86_exact_slot(m_src, cur_ex, cur_c)
                                if skey is not None:
                                    saved = cur_sl.get(skey)
                                    if saved is not None:
                                        is_sp_alias = True
                                        new_ex = saved
                        elif ml in ("lea", "leaq", "leal") and len(parts) == 2:
                            m_src = _parse_x86_mem_operand(parts[0])
                            if m_src is not None:
                                mdisp, mb, mi, ms = m_src
                                if not is_32:
                                    is_sp_alias = (mb in cur) or (mi in cur)
                                    new_ex = _resolve_x86_exact_slot(m_src, cur_ex, cur_c)
                                if not is_sp_alias:
                                    cb = cur_c.get(mb) if mb is not None else 0
                                    ci = cur_c.get(mi) if mi is not None else 0
                                    if cb is not None and ci is not None:
                                        new_c = _x86_mask_result(cb + ci * ms + mdisp, is_32)
                        elif ml in ("add", "addq", "addl") and len(parts) == 2:
                            sreg = _norm_x86_gpr(parts[0])
                            simm = _parse_x86_imm(parts[0])
                            if not is_32:
                                is_sp_alias = (dst in cur) or (sreg in cur)
                                delta = simm if simm is not None else (cur_c.get(sreg) if sreg is not None else None)
                                if dst in cur_ex and cur_ex[dst] is not None and delta is not None:
                                    broot, boff = cur_ex[dst]
                                    new_ex = (broot, boff + delta)
                                elif sreg is not None and sreg in cur_ex and cur_ex[sreg] is not None:
                                    dc = cur_c.get(dst)
                                    if dc is not None:
                                        broot, boff = cur_ex[sreg]
                                        new_ex = (broot, boff + dc)
                            dc = cur_c.get(dst)
                            sc = simm if simm is not None else (cur_c.get(sreg) if sreg is not None else None)
                            if not is_sp_alias and dc is not None and sc is not None:
                                new_c = _x86_mask_result(dc + sc, is_32)
                        elif ml in ("sub", "subq", "subl") and len(parts) == 2:
                            sreg = _norm_x86_gpr(parts[0])
                            simm = _parse_x86_imm(parts[0])
                            if sreg == dst:
                                is_sp_alias = False
                                new_c = 0
                            else:
                                if not is_32:
                                    is_sp_alias = (dst in cur) and (sreg not in ("rsp",))
                                    delta = simm if simm is not None else (cur_c.get(sreg) if sreg is not None else None)
                                    if dst in cur_ex and cur_ex[dst] is not None and delta is not None:
                                        broot, boff = cur_ex[dst]
                                        new_ex = (broot, boff - delta)
                                dc = cur_c.get(dst)
                                sc = simm if simm is not None else (cur_c.get(sreg) if sreg is not None else None)
                                if not is_sp_alias and dc is not None and sc is not None:
                                    new_c = _x86_mask_result(dc - sc, is_32)
                        elif ml in ("inc", "incq", "incl", "dec", "decq", "decl"):
                            delta = 1 if ml.startswith("inc") else -1
                            if not is_32 and dst in cur:
                                is_sp_alias = True
                                if cur_ex.get(dst) is not None:
                                    broot, boff = cur_ex[dst]
                                    new_ex = (broot, boff + delta)
                            dc = cur_c.get(dst)
                            if not is_sp_alias and dc is not None:
                                new_c = _x86_mask_result(dc + delta, is_32)
                        elif ml in ("and", "andq") and not is_32 and len(parts) == 2 and dst in cur:
                            simm = _parse_x86_imm(parts[0])
                            is_sp_alias = (simm is None) or (simm < 0) or (simm >= (1 << 32))
                            d_ex = cur_ex.get(dst)
                            if (
                                is_sp_alias
                                and d_ex is not None
                                and not d_ex[0].startswith("align(")
                                and simm is not None
                            ):
                                new_ex = (f"align({d_ex[0]},{d_ex[1]},{simm})", 0)
                        elif ml.startswith("cmov") and len(parts) == 2:
                            sreg = _norm_x86_gpr(parts[0])
                            if not is_32:
                                is_sp_alias = (dst in cur) or (sreg in cur)
                                if is_sp_alias and sreg is not None:
                                    new_ex = _x86_join_exact(cur_ex.get(dst), cur_ex.get(sreg))
                            if not is_sp_alias and sreg is not None:
                                new_c = _x86_join_const(cur_c.get(dst), cur_c.get(sreg))
                        else:
                            handled_alu, alu_c = _eval_x86_const_alu(ml, parts, dst, cur_c.get)
                            if handled_alu:
                                new_c = alu_c

                        if is_sp_alias:
                            cur.add(dst)
                            cur_ex[dst] = new_ex
                            cur_c[dst] = None
                        else:
                            cur.discard(dst)
                            cur_ex.pop(dst, None)
                            cur_c[dst] = new_c

                const_out[idx] = cur_c

                for w in adj[idx]:
                    first_w = not visited_fn[w]
                    if first_w:
                        visited_fn[w] = True
                        in_sets[w] = set(cur)
                        exact_in[w] = dict(cur_ex)
                        slot_in[w] = dict(cur_sl)
                        const_in[w] = dict(cur_c)
                        changed = True
                        continue

                    before = len(in_sets[w])
                    in_sets[w] |= cur
                    if len(in_sets[w]) != before:
                        changed = True

                    w_ex = exact_in[w]
                    for rk, rv in cur_ex.items():
                        if rk not in w_ex:
                            w_ex[rk] = None
                            changed = True
                        else:
                            joined = _x86_join_exact(w_ex[rk], rv)
                            if joined != w_ex[rk]:
                                w_ex[rk] = joined
                                changed = True
                    for rk in list(w_ex.keys()):
                        if rk not in cur_ex and w_ex[rk] is not None:
                            w_ex[rk] = None
                            changed = True

                    w_sl = slot_in[w]
                    for sk, sv in cur_sl.items():
                        if sk not in w_sl:
                            if len(w_sl) < 64:
                                w_sl[sk] = None
                                changed = True
                        else:
                            joined_sl = _x86_join_exact(w_sl[sk], sv)
                            if joined_sl != w_sl[sk]:
                                w_sl[sk] = joined_sl
                                changed = True
                    for sk in list(w_sl.keys()):
                        if sk not in cur_sl and w_sl[sk] is not None:
                            w_sl[sk] = None
                            changed = True

                    w_c = const_in[w]
                    for ck, cv in cur_c.items():
                        if ck not in w_c:
                            w_c[ck] = None
                            changed = True
                        else:
                            joined_c = _x86_join_const(w_c[ck], cv)
                            if joined_c != w_c[ck]:
                                w_c[ck] = joined_c
                                changed = True
                    for ck in list(w_c.keys()):
                        if ck not in cur_c and w_c[ck] is not None:
                            w_c[ck] = None
                            changed = True

        # Function-level forward MUST-be-pure-broadcast dataflow for %zmm0..%zmm31:
        # `pure_bcast_in[idx]` contains `%zmmK` iff on EVERY reachable CFG path into `idx`
        # `%zmmK` holds an unmasked scalar broadcast value (never merge-masked `{%k1}` and
        # never conditionally bypassed by a payload load).
        pure_bcast_in: List[Optional[Set[str]]] = [None] * n
        pure_bcast_in[0] = set()
        pb_changed = True
        while pb_changed:
            pb_changed = False
            for idx, (_addr, mnem, code, _rc, _orig) in enumerate(insns):
                pin = pure_bcast_in[idx]
                if pin is None or not visited_fn[idx]:
                    continue
                cur_pb = set(pin)
                ml = mnem.lower().strip()
                lc = code.lower()
                if ml in ("call", "callq", "vzeroupper", "vzeroall"):
                    cur_pb.clear()
                elif "%zmm" in lc or "%ymm" in lc or "%xmm" in lc:
                    ops_s = code[len(mnem):].strip()
                    bparts = _split_att_operands(ops_s)
                    if bparts:
                        dst_op = bparts[-1]
                        if _parse_x86_mem_operand(dst_op) is None:
                            dst_vnums = re.findall(r"%[xyz]mm(\d+)", dst_op.lower())
                            has_mask = bool(re.search(r"\{%k[0-7]\}", lc))
                            if (
                                len(dst_vnums) == 1
                                and f"%zmm{dst_vnums[0]}" in dst_op.lower()
                                and not has_mask
                                and SCALAR_BROADCAST_MNEM_RE.match(mnem)
                            ):
                                cur_pb.add(f"%zmm{dst_vnums[0]}")
                            elif (
                                len(dst_vnums) == 1
                                and f"%zmm{dst_vnums[0]}" in dst_op.lower()
                                and not has_mask
                                and len(bparts) == 2
                                and ZMM_STACK_MOVE_RE.match(mnem)
                                and _parse_x86_mem_operand(bparts[0]) is None
                            ):
                                src_z = re.findall(r"%zmm(\d+)", bparts[0].lower())
                                zname = f"%zmm{dst_vnums[0]}"
                                if len(src_z) == 1 and f"%zmm{src_z[0]}" in cur_pb:
                                    cur_pb.add(zname)
                                else:
                                    cur_pb.discard(zname)
                            else:
                                for vn in dst_vnums:
                                    cur_pb.discard(f"%zmm{vn}")
                for w in adj[idx]:
                    if pure_bcast_in[w] is None:
                        pure_bcast_in[w] = set(cur_pb)
                        pb_changed = True
                    else:
                        new_inter = pure_bcast_in[w] & cur_pb
                        if new_inter != pure_bcast_in[w]:
                            pure_bcast_in[w] = new_inter
                            pb_changed = True

        # Function-level transitive intersection-meet pairwise difference dataflow
        # (`diff64` + `diff32`) & MUST-have-runtime-origin dataflow (`orig` + `orig_slots`):
        # - `diff64`/`diff32` preserve exact synchronized pointer/index invariants across outer
        #   loops (e.g. `rbx - rcx == 0x100` when both advance by `+0x100`, 32-bit `lea -4(%rbx),%eax`,
        #   and ZF==1 post-loop exit equalities), with strictly monotone intersection meet.
        # - `orig`/`orig_slots` distinguish genuinely runtime-bounded inner SIMD loops (e.g.
        #   `end = ptr + bytes` where `orig(end) != orig(ind)`) from unproven constant/fixed-offset
        #   inner loops so enclosing-loop suppression is strictly FAIL-CLOSED.
        def _orig_join(
            a: Optional[FrozenSet[str]],
            b: Optional[FrozenSet[str]],
        ) -> Optional[FrozenSet[str]]:
            if a is None or b is None:
                return None
            if a == b:
                return a
            inter = a & b
            if inter:
                return inter
            if a and b:
                merged = a | b
                if len(merged) <= 4 and not any(t.startswith("rt:") for t in merged):
                    return frozenset({f"rt:{'|'.join(sorted(merged))}"})
            return None

        def _orig_union(
            a: Optional[FrozenSet[str]], b: Optional[FrozenSet[str]]
        ) -> Optional[FrozenSet[str]]:
            if a is None or b is None:
                return None
            u = a | b
            return u if len(u) <= 8 else None

        aff_gprs = tuple(dict.fromkeys(_X86_GPR_NORM_MAP.values()))
        diff64_in: List[Optional[Dict[Tuple[Tuple, Tuple], int]]] = [None] * n
        diff64_out: List[Optional[Dict[Tuple[Tuple, Tuple], int]]] = [None] * n
        diff32_in: List[Optional[Dict[Tuple[Tuple, Tuple], int]]] = [None] * n
        diff32_out: List[Optional[Dict[Tuple[Tuple, Tuple], int]]] = [None] * n
        orig_in: List[Optional[Dict[str, Optional[FrozenSet[str]]]]] = [None] * n
        orig_out: List[Optional[Dict[str, Optional[FrozenSet[str]]]]] = [None] * n
        orig_slots_in: List[Optional[Dict[Tuple[str, int], Optional[FrozenSet[str]]]]] = [None] * n
        orig_slots_out: List[Optional[Dict[Tuple[str, int], Optional[FrozenSet[str]]]]] = [None] * n
        orig_first_out: List[Optional[Dict[str, Optional[FrozenSet[str]]]]] = [None] * n
        orig_first_slots_out: List[Optional[Dict[Tuple[str, int], Optional[FrozenSet[str]]]]] = [None] * n
        _UB_MAX = 0x10000000
        ub_in: List[Optional[Dict[str, int]]] = [None] * n
        ub_out: List[Optional[Dict[str, int]]] = [None] * n
        ub_slots_in: List[Optional[Dict[Tuple, int]]] = [None] * n
        ub_slots_out: List[Optional[Dict[Tuple, int]]] = [None] * n
        lb_in: List[Optional[Dict[str, int]]] = [None] * n
        lb_out: List[Optional[Dict[str, int]]] = [None] * n
        lb_slots_in: List[Optional[Dict[Tuple, int]]] = [None] * n
        lb_slots_out: List[Optional[Dict[Tuple, int]]] = [None] * n
        mult_in: List[Optional[Dict[str, int]]] = [None] * n
        mult_out: List[Optional[Dict[str, int]]] = [None] * n
        mult_slots_in: List[Optional[Dict[Tuple[str, int], int]]] = [None] * n
        mult_slots_out: List[Optional[Dict[Tuple[str, int], int]]] = [None] * n
        cub_in: List[Optional[Dict[str, Tuple[str, int, int]]]] = [None] * n
        cub_out: List[Optional[Dict[str, Tuple[str, int, int]]]] = [None] * n
        cub_slots_in: List[Optional[Dict[Tuple, Tuple[str, int, int]]]] = [None] * n
        cub_slots_out: List[Optional[Dict[Tuple, Tuple[str, int, int]]]] = [None] * n
        msrc_in: List[Optional[Dict[str, Tuple[str, int]]]] = [None] * n
        msrc_out: List[Optional[Dict[str, Tuple[str, int]]]] = [None] * n
        span_in: List[Optional[Dict[str, Tuple[FrozenSet[str], int]]]] = [None] * n
        span_out: List[Optional[Dict[str, Tuple[FrozenSet[str], int]]]] = [None] * n
        span_slots_in: List[Optional[Dict[Tuple[str, int], Tuple[FrozenSet[str], int]]]] = [None] * n
        span_slots_out: List[Optional[Dict[Tuple[str, int], Tuple[FrozenSet[str], int]]]] = [None] * n

        diff64_in[0] = {}
        diff32_in[0] = {}
        orig_in[0] = {g: (frozenset() if g == "rsp" else frozenset({f"arg:{g}"})) for g in aff_gprs}
        orig_slots_in[0] = {}
        ub_in[0] = {}
        ub_slots_in[0] = {}
        lb_in[0] = {}
        lb_slots_in[0] = {}
        mult_in[0] = {}
        mult_slots_in[0] = {}
        cub_in[0] = {}
        cub_slots_in[0] = {}
        msrc_in[0] = {}
        span_in[0] = {}
        span_slots_in[0] = {}

        # Compute exact CFG dominators via integer bitmasks so natural loops use true
        # dominating back-edges (`h dom u`) rather than crude address comparisons (which
        # misclassify GCC out-of-line cold-block merge jumps `jmp merge` as fake loops).
        all_vis_mask = 0
        for i in range(n):
            if visited_fn[i]:
                all_vis_mask |= 1 << i
        dom_mask: List[int] = [all_vis_mask if visited_fn[i] else 0 for i in range(n)]
        dom_mask[0] = 1
        dom_changed = True
        while dom_changed:
            dom_changed = False
            for i in range(1, n):
                if not visited_fn[i]:
                    continue
                m_in = all_vis_mask
                has_p = False
                for p in radj[i]:
                    if visited_fn[p]:
                        m_in &= dom_mask[p]
                        has_p = True
                nd = (m_in if has_p else 0) | (1 << i)
                if nd != dom_mask[i]:
                    dom_mask[i] = nd
                    dom_changed = True

        # Extract natural loops within each cyclic SCC via dominating back-edges; if any
        # nodes in `cset` lie outside the union of reducible loops (an irreducible outer cycle
        # such as GCC peeled zero-trip bypass `if (m==0) goto mid`), include `cset` itself.
        nat_loops: List[Set[int]] = []
        scc_by_node: Dict[int, Set[int]] = {}
        inner_simd_nodes_by_scc: Dict[int, Set[int]] = {}
        outer_hdrs_by_scc: Dict[int, Set[int]] = {}
        for scc_i, comp in enumerate(cyclic_sccs):
            cset = set(comp)
            for u in cset:
                scc_by_node[u] = cset
            back_by_hdr: Dict[int, List[int]] = {}
            for u in comp:
                for h in adj[u]:
                    if h in cset and ((dom_mask[u] >> h) & 1):
                        back_by_hdr.setdefault(h, []).append(u)
            outer_hdrs: Set[int] = {
                h for h in cset if any(p not in cset and visited_fn[p] for p in radj[h])
            }
            extracted: List[Set[int]] = []
            for h, srcs in back_by_hdr.items():
                lnodes: Set[int] = {h}
                queue = [u for u in srcs if u != h]
                lnodes.update(queue)
                while queue:
                    x = queue.pop()
                    for p_idx in radj[x]:
                        if p_idx in cset and p_idx not in lnodes:
                            lnodes.add(p_idx)
                            queue.append(p_idx)
                if lnodes not in extracted:
                    extracted.append(lnodes)
                if lnodes == cset:
                    outer_hdrs.add(h)
            covered: Set[int] = set()
            for lset in extracted:
                covered |= lset
            if covered != cset and cset not in extracted:
                extracted.append(cset)
            inner_simd_set: Set[int] = set()
            for lnodes in extracted:
                if lnodes not in nat_loops:
                    nat_loops.append(lnodes)
                if lnodes != cset and any(
                    "%zmm" in insns[bi][2]
                    and not ZMM_STACK_MOVE_RE.match(insns[bi][1])
                    and not SCALAR_BROADCAST_MNEM_RE.match(insns[bi][1])
                    and not X86_QWORD_PTR_SETUP_MNEM_RE.match(insns[bi][1].lower())
                    for bi in lnodes
                ):
                    inner_simd_set |= lnodes
            inner_simd_nodes_by_scc[scc_i] = inner_simd_set
            outer_hdrs_by_scc[scc_i] = outer_hdrs
        scc_id_by_node: Dict[int, int] = {}
        for scc_i, comp in enumerate(cyclic_sccs):
            for u in comp:
                scc_id_by_node[u] = scc_i

        def _is_inloop_simd_dispatch(br_idx: int, sb_succ: int, tgt_s: int, fall_s: int) -> bool:
            """Return True if `br_idx` is an in-loop split (e.g. Clang `cmpl $4, m; jae main_4x`)
            where the complementary branch stays inside the same cyclic SCC and reaches an
            inner SIMD loop in the same iteration (without wrapping through an outer SCC header)."""
            sid = scc_id_by_node.get(br_idx)
            if sid is None:
                return False
            other_s = fall_s if sb_succ == tgt_s else tgt_s
            if other_s < 0 or scc_id_by_node.get(other_s) != sid:
                return False
            inner_nodes = inner_simd_nodes_by_scc.get(sid)
            if not inner_nodes:
                return False
            cset = scc_by_node[br_idx]
            stop_hdrs = outer_hdrs_by_scc.get(sid, set())
            if other_s in stop_hdrs:
                return False
            seen_bfs: Set[int] = {br_idx, other_s} | stop_hdrs
            q_bfs = [other_s]
            while q_bfs:
                cur_n = q_bfs.pop()
                if cur_n in inner_nodes:
                    return True
                for nxt in adj[cur_n]:
                    if nxt in cset and nxt not in seen_bfs:
                        seen_bfs.add(nxt)
                        q_bfs.append(nxt)
            return False

        # Precompute ZF==1 equality constraints (`cmp A, B; je/jne`) and small upper-bound
        # edge constraints (`cmp $C, op; ja/jbe/je/jne`, `test $mask, op; je/jne`,
        # `shr $1..4, op; je/jne`, `and $mask, op; je/jne` where value is constrained <= 16).
        eq_edge_info: Dict[int, Tuple[int, Tuple, Tuple, bool]] = {}
        small_bound_edge_info: Dict[int, List[Tuple[int, Tuple, bool, int]]] = {}
        wrapped_range_edge_info: Dict[int, List[Tuple[int, Tuple, bool, int]]] = {}
        lower_bound_edge_info: Dict[int, List[Tuple[int, Tuple, bool, int]]] = {}
        nz_edge_info: Dict[int, List[Tuple[int, Tuple, bool]]] = {}
        for idx in range(n):
            ml = insns[idx][1].lower().strip()
            if not ml.startswith("j") or ml in ("jmp", "jmpq"):
                continue
            tgt_ws = [w for w in adj[idx] if w != idx + 1]
            if not tgt_ws:
                continue
            tgt_succ = tgt_ws[0]
            fall_succ = (idx + 1) if (idx + 1) in adj[idx] else -1
            eq_succ = tgt_succ if ml in ("je", "jz") else (fall_succ if ml in ("jne", "jnz") else -1)
            nz_succ = tgt_succ if ml in ("jne", "jnz") else (fall_succ if ml in ("je", "jz") else -1)
            ci = idx
            written_between: Set[str] = set()
            seen_b: Set[int] = {idx}
            while len(radj[ci]) == 1:
                pi = radj[ci][0]
                if pi in seen_b:
                    break
                seen_b.add(pi)
                ci = pi
                cm = insns[ci][1].lower().strip()
                cp = _split_att_operands(insns[ci][2][len(insns[ci][1]):].strip())

                def _resolve_edge_node(tok: str) -> Optional[Tuple]:
                    rr = _norm_x86_gpr(tok)
                    if rr is not None:
                        return ("r", rr) if rr not in written_between else None
                    sk = _resolve_x86_exact_slot(_parse_x86_mem_operand(tok), exact_in[ci], const_in[ci])
                    return ("s", sk[0], sk[1]) if sk is not None else None

                def _try_u16_shifted_ub(
                    cmp_idx: int,
                    cmp_reg: str,
                    succ_w: int,
                    ub_v: int,
                    blocked: Set[str],
                    direct_c16: bool = False,
                ) -> None:
                    # Match `lea -D(%base), %t; [movzwl %tw, %cmp_reg;] cmp $K, %cmp_reg` where
                    # `(base - D) mod 2^16 <= ub_v` and `D + ub_v <= 0xFFFF` => `D <= (base mod 2^16) <= D + ub_v`.
                    if not (0 <= ub_v <= 0xFFFE):
                        return
                    cur_i = cmp_idx
                    steps_u = 0
                    src_reg: Optional[str] = cmp_reg if direct_c16 else None
                    while len(radj[cur_i]) == 1 and steps_u < 4:
                        cur_i = radj[cur_i][0]
                        steps_u += 1
                        um = insns[cur_i][1].lower().strip()
                        up = _split_att_operands(insns[cur_i][2][len(insns[cur_i][1]):].strip())
                        if src_reg is None:
                            if um in ("movzwl", "movzwq") and len(up) == 2 and _norm_x86_gpr(up[1]) == cmp_reg:
                                src_reg = _norm_x86_gpr(up[0])
                                if src_reg is None:
                                    return
                                continue
                            if written_gprs[cur_i] == cmp_reg:
                                return
                        else:
                            if um in ("lea", "leal", "leaq") and len(up) == 2 and _norm_x86_gpr(up[1]) == src_reg:
                                mm = _parse_x86_mem_operand(up[0])
                                if mm is not None and mm[1] is not None and mm[2] is None and mm[0] < 0:
                                    d_neg = -mm[0]
                                    if mm[1] not in blocked and 1 <= d_neg <= (0xFFFF - ub_v):
                                        small_bound_edge_info.setdefault(idx, []).append(
                                            (succ_w, ("r16", mm[1]), True, ub_v + d_neg)
                                        )
                                        lower_bound_edge_info.setdefault(idx, []).append(
                                            (succ_w, ("r16", mm[1]), True, d_neg)
                                        )
                                return
                            if written_gprs[cur_i] == src_reg:
                                return

                def _try_u16_wrapped_range(
                    cmp_idx: int,
                    cmp_reg: str,
                    succ_w: int,
                    w_span16: int,
                    blocked: Set[str],
                    direct_c16: bool = False,
                ) -> None:
                    # Match `lea -D(%base), %t; [movzwl %tw, %cmp_reg;] cmp $(0x10000 - W), %cmp_reg`
                    if not (1 <= w_span16 <= 0xFFFF):
                        return
                    cur_i = cmp_idx
                    steps_u = 0
                    src_reg: Optional[str] = cmp_reg if direct_c16 else None
                    while len(radj[cur_i]) == 1 and steps_u < 4:
                        cur_i = radj[cur_i][0]
                        steps_u += 1
                        um = insns[cur_i][1].lower().strip()
                        up = _split_att_operands(insns[cur_i][2][len(insns[cur_i][1]):].strip())
                        if src_reg is None:
                            if um in ("movzwl", "movzwq") and len(up) == 2 and _norm_x86_gpr(up[1]) == cmp_reg:
                                src_reg = _norm_x86_gpr(up[0])
                                if src_reg is None:
                                    return
                                continue
                            if written_gprs[cur_i] == cmp_reg:
                                return
                        else:
                            if um in ("lea", "leal", "leaq") and len(up) == 2 and _norm_x86_gpr(up[1]) == src_reg:
                                mm = _parse_x86_mem_operand(up[0])
                                if mm is not None and mm[1] is not None and mm[2] is None and mm[0] < 0:
                                    d_neg = -mm[0]
                                    if mm[1] not in blocked and w_span16 <= d_neg <= 0xFFFF:
                                        small_bound_edge_info.setdefault(idx, []).append(
                                            (succ_w, ("r16", mm[1]), True, d_neg - 1)
                                        )
                                        if d_neg - w_span16 >= 1:
                                            lower_bound_edge_info.setdefault(idx, []).append(
                                                (succ_w, ("r16", mm[1]), True, d_neg - w_span16)
                                            )
                                return
                            if written_gprs[cur_i] == src_reg:
                                return

                def _add_cmp_small_bound(jcc_m: str, node: Tuple, imm_v: int, c32: bool, c16: bool = False) -> None:
                    orig_reg = node[1] if node[0] == "r" else None
                    max_u = 0xFFFF if c16 else (0xFFFFFFFF if c32 else 0xFFFFFFFFFFFFFFFF)
                    imm_u = (imm_v & 0xFFFF) if c16 else ((imm_v & 0xFFFFFFFF) if c32 else (imm_v & 0xFFFFFFFFFFFFFFFF))
                    imm_s = (((imm_v & 0xFFFF) ^ 0x8000) - 0x8000) if c16 else (_to_s32(imm_v) if c32 else _to_s64(imm_v))
                    if c16:
                        node = ("r16", node[1]) if node[0] == "r" else node
                    if jcc_m in ("ja", "jnbe"):
                        if fall_succ >= 0 and 1 <= imm_u <= _UB_MAX:
                            small_bound_edge_info.setdefault(idx, []).append((fall_succ, node, c32, imm_u))
                            if c32 and orig_reg is not None:
                                _try_u16_shifted_ub(ci, orig_reg, fall_succ, imm_u, written_between, direct_c16=c16)
                        if imm_u < max_u:
                            lower_bound_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, min(_UB_MAX, imm_u + 1)))
                    elif jcc_m in ("jae", "jnb", "jnc"):
                        if fall_succ >= 0 and 2 <= imm_u <= (_UB_MAX + 1):
                            small_bound_edge_info.setdefault(idx, []).append((fall_succ, node, c32, imm_u - 1))
                            if c32 and orig_reg is not None:
                                _try_u16_shifted_ub(ci, orig_reg, fall_succ, imm_u - 1, written_between, direct_c16=c16)
                        if imm_u >= 1:
                            lower_bound_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, min(_UB_MAX, imm_u)))
                    elif jcc_m in ("jg", "jnle"):
                        if fall_succ >= 0 and 1 <= imm_s <= _UB_MAX:
                            small_bound_edge_info.setdefault(idx, []).append((fall_succ, node, c32, imm_s))
                        if imm_s >= 0:
                            lower_bound_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, min(_UB_MAX, imm_s + 1)))
                    elif jcc_m in ("jge", "jnl"):
                        if fall_succ >= 0 and 2 <= imm_s <= (_UB_MAX + 1):
                            small_bound_edge_info.setdefault(idx, []).append((fall_succ, node, c32, imm_s - 1))
                        if imm_s >= 1:
                            lower_bound_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, min(_UB_MAX, imm_s)))
                    elif jcc_m in ("jbe", "jna"):
                        if 1 <= imm_u <= _UB_MAX:
                            small_bound_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, imm_u))
                            if c32 and orig_reg is not None:
                                _try_u16_shifted_ub(ci, orig_reg, tgt_succ, imm_u, written_between, direct_c16=c16)
                        if fall_succ >= 0 and imm_u < max_u:
                            lower_bound_edge_info.setdefault(idx, []).append((fall_succ, node, c32, min(_UB_MAX, imm_u + 1)))
                    elif jcc_m in ("jb", "jnae", "jc"):
                        if 2 <= imm_u <= (_UB_MAX + 1):
                            small_bound_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, imm_u - 1))
                            if c32 and orig_reg is not None:
                                _try_u16_shifted_ub(ci, orig_reg, tgt_succ, imm_u - 1, written_between, direct_c16=c16)
                        if fall_succ >= 0 and imm_u >= 1:
                            lower_bound_edge_info.setdefault(idx, []).append((fall_succ, node, c32, min(_UB_MAX, imm_u)))
                    elif jcc_m in ("jle", "jng"):
                        if 1 <= imm_s <= _UB_MAX:
                            small_bound_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, imm_s))
                        if fall_succ >= 0 and imm_s >= 0:
                            lower_bound_edge_info.setdefault(idx, []).append((fall_succ, node, c32, min(_UB_MAX, imm_s + 1)))
                    elif jcc_m in ("jl", "jnge"):
                        if 2 <= imm_s <= (_UB_MAX + 1):
                            small_bound_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, imm_s - 1))
                        if fall_succ >= 0 and imm_s >= 1:
                            lower_bound_edge_info.setdefault(idx, []).append((fall_succ, node, c32, min(_UB_MAX, imm_s)))
                    elif jcc_m in ("je", "jz"):
                        if 1 <= imm_u <= _UB_MAX:
                            small_bound_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, imm_u))
                        if imm_u >= 1:
                            lower_bound_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, min(_UB_MAX, imm_u)))
                        elif imm_u == 0 and fall_succ >= 0:
                            nz_edge_info.setdefault(idx, []).append((fall_succ, node, c32))
                    elif jcc_m in ("jne", "jnz"):
                        if fall_succ >= 0 and 1 <= imm_u <= _UB_MAX:
                            small_bound_edge_info.setdefault(idx, []).append((fall_succ, node, c32, imm_u))
                        if fall_succ >= 0 and imm_u >= 1:
                            lower_bound_edge_info.setdefault(idx, []).append((fall_succ, node, c32, min(_UB_MAX, imm_u)))
                        elif imm_u == 0:
                            nz_edge_info.setdefault(idx, []).append((tgt_succ, node, c32))
                    # Wrapped unsigned range check: `lea -(K+1)(%r), %t; cmp $(2^32 - W), %t; jb/jae`
                    # On the `t >= 2^32 - W` edge, `r = t + (K+1) in [K+1-W, K]`, so `ub[r] = K`.
                    wmax = 0x100000000 if c32 else 0x10000000000000000
                    w_span = wmax - imm_u
                    if not c16 and 1 <= w_span <= _UB_MAX:
                        if jcc_m in ("jb", "jnae", "jc") and fall_succ >= 0:
                            wrapped_range_edge_info.setdefault(idx, []).append((fall_succ, node, c32, w_span))
                        elif jcc_m in ("jbe", "jna") and fall_succ >= 0 and w_span > 1:
                            wrapped_range_edge_info.setdefault(idx, []).append((fall_succ, node, c32, w_span - 1))
                        elif jcc_m in ("jae", "jnb", "jnc"):
                            wrapped_range_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, w_span))
                        elif jcc_m in ("ja", "jnbe") and w_span > 1:
                            wrapped_range_edge_info.setdefault(idx, []).append((tgt_succ, node, c32, w_span - 1))
                    if c32 and orig_reg is not None:
                        w16 = 0x10000 - imm_u
                        if 1 <= w16 <= 0xFFFF:
                            if jcc_m in ("jb", "jnae", "jc") and fall_succ >= 0:
                                _try_u16_wrapped_range(ci, orig_reg, fall_succ, w16, written_between, direct_c16=c16)
                            elif jcc_m in ("jbe", "jna") and fall_succ >= 0 and w16 > 1:
                                _try_u16_wrapped_range(ci, orig_reg, fall_succ, w16 - 1, written_between, direct_c16=c16)
                            elif jcc_m in ("jae", "jnb", "jnc"):
                                _try_u16_wrapped_range(ci, orig_reg, tgt_succ, w16, written_between, direct_c16=c16)
                            elif jcc_m in ("ja", "jnbe") and w16 > 1:
                                _try_u16_wrapped_range(ci, orig_reg, tgt_succ, w16 - 1, written_between, direct_c16=c16)

                if cm in ("cmp", "cmpl", "cmpq", "cmpw") and len(cp) == 2:
                    c16 = cm == "cmpw" or _x86_op_bitwidth(cm, cp[0]) == 16 or _x86_op_bitwidth(cm, cp[1]) == 16
                    c32 = c16 or cm == "cmpl" or _is_x86_32bit_op(cm, cp[0]) or _is_x86_32bit_op(cm, cp[1])
                    imm0 = _parse_x86_imm(cp[0])
                    if imm0 is not None:
                        n1 = _resolve_edge_node(cp[1])
                        if n1 is not None:
                            _add_cmp_small_bound(ml, n1, imm0, c32, c16)
                    else:
                        n0 = _resolve_edge_node(cp[0])
                        n1 = _resolve_edge_node(cp[1])
                        if eq_succ >= 0 and not c16 and n0 is not None and n1 is not None and n0 != n1:
                            eq_edge_info[idx] = (eq_succ, n0, n1, c32)
                        r0 = _norm_x86_gpr(cp[0])
                        r1 = _norm_x86_gpr(cp[1])
                        c0 = const_in[ci].get(r0) if r0 is not None else None
                        c1 = const_in[ci].get(r1) if r1 is not None else None
                        if c0 is not None and n1 is not None:
                            _add_cmp_small_bound(ml, n1, c0, c32, c16)
                        elif c1 is not None and n0 is not None:
                            _add_cmp_small_bound(_X86_JCC_FLIP_OPERANDS.get(ml, ml), n0, c1, c32, c16)
                    break
                if cm in ("test", "testl", "testq", "testw", "testb") and len(cp) == 2 and (eq_succ >= 0 or nz_succ >= 0):
                    c8 = cm == "testb" or _x86_op_bitwidth(cm, cp[0]) == 8 or _x86_op_bitwidth(cm, cp[1]) == 8
                    c16 = cm == "testw" or _x86_op_bitwidth(cm, cp[0]) == 16 or _x86_op_bitwidth(cm, cp[1]) == 16
                    c32 = c16 or cm == "testl" or _is_x86_32bit_op(cm, cp[0]) or _is_x86_32bit_op(cm, cp[1])
                    imm0 = _parse_x86_imm(cp[0])
                    if imm0 is not None:
                        n1 = _resolve_edge_node(cp[1])
                        if n1 is not None:
                            if eq_succ >= 0 and not c8 and not c16:
                                wmask = 0xFFFFFFFF if c32 else 0xFFFFFFFFFFFFFFFF
                                unmasked = (~imm0) & wmask
                                if 1 <= unmasked <= _UB_MAX:
                                    small_bound_edge_info.setdefault(idx, []).append((eq_succ, n1, c32, unmasked))
                            if nz_succ >= 0 and not c8:
                                if c16 and n1[0] == "r":
                                    m16 = (~imm0) & 0xFFFF
                                    if m16 > 0 and ((m16 + 1) & m16) == 0:
                                        lower_bound_edge_info.setdefault(idx, []).append((nz_succ, ("r16", n1[1]), True, m16 + 1))
                                elif not c16:
                                    ms_t = _to_s32(imm0) if c32 else _to_s64(imm0)
                                    if ms_t < 0:
                                        m_neg = -ms_t
                                        if m_neg > 0 and (m_neg & (m_neg - 1)) == 0 and m_neg <= _UB_MAX:
                                            lower_bound_edge_info.setdefault(idx, []).append((nz_succ, n1, c32, m_neg))
                    elif nz_succ >= 0 and not c8:
                        r0 = _norm_x86_gpr(cp[0])
                        r1 = _norm_x86_gpr(cp[1])
                        if r0 is not None and r0 == r1 and r0 not in written_between:
                            t_node = ("r16", r0) if c16 else ("r", r0)
                            nz_edge_info.setdefault(idx, []).append((nz_succ, t_node, c32))
                    break
                if cm in ("or", "orb", "orl", "orq", "orw") and len(cp) == 2 and (eq_succ >= 0 or nz_succ >= 0):
                    if nz_succ >= 0:
                        r0_o = _norm_x86_gpr(cp[0])
                        r1_o = _norm_x86_gpr(cp[1])
                        c8_o = cm == "orb" or _x86_op_bitwidth(cm, cp[0]) == 8
                        c16_o = cm == "orw" or _x86_op_bitwidth(cm, cp[0]) == 16
                        c32_o = c16_o or cm == "orl" or _is_x86_32bit_op(cm, cp[0])
                        if r0_o is not None and r0_o == r1_o and r0_o not in written_between and not c8_o:
                            nz_edge_info.setdefault(idx, []).append((nz_succ, ("r16", r0_o) if c16_o else ("r", r0_o), c32_o))
                    if eq_succ >= 0:
                        # Handle Clang's fused boolean guard: `cmp $5, %r8d; setae %al; test %edx,%edx; sete %cl; orb %cl,%al; jne exit`
                        # On `eq_succ`, BOTH operands of `or` are zero (`al == 0` AND `cl == 0`).
                        zero_regs: Set[str] = set()
                        for op_z in cp:
                            rz = _norm_x86_gpr(op_z)
                            if rz is not None:
                                zero_regs.add(rz)
                        if zero_regs:
                            si_b = ci
                            steps_b = 0
                            wb_b: Set[str] = set()
                            while len(radj[si_b]) == 1 and steps_b < 12 and zero_regs:
                                si_b = radj[si_b][0]
                                steps_b += 1
                                sm = insns[si_b][1].lower().strip()
                                sp_ops = _split_att_operands(insns[si_b][2][len(insns[si_b][1]):].strip())
                                if sm in (
                                    "seta", "setnbe", "setae", "setnb", "setnc",
                                    "setb", "setnae", "setc", "setbe", "setna",
                                    "setg", "setnle", "setge", "setnl", "setl", "setnge",
                                    "setle", "setng", "setne", "setnz", "sete", "setz",
                                ) and len(sp_ops) == 1:
                                    sreg = _norm_x86_gpr(sp_ops[0])
                                    if sreg is not None and sreg in zero_regs:
                                        zero_regs.discard(sreg)
                                        # Find the preceding `cmp`/`test`/`and`/`shr` setting flags for this `setcc`
                                        cj = si_b
                                        csteps = 0
                                        while len(radj[cj]) == 1 and csteps < 6:
                                            cj = radj[cj][0]
                                            csteps += 1
                                            cjm = insns[cj][1].lower().strip()
                                            if cjm in (
                                                "cmp", "cmpl", "cmpq", "cmpw",
                                                "test", "testl", "testq", "testw",
                                                "and", "andl", "andq", "shr", "shrl", "shrq",
                                            ):
                                                cjp = _split_att_operands(insns[cj][2][len(insns[cj][1]):].strip())
                                                if len(cjp) == 2:
                                                    cj_imm = _parse_x86_imm(cjp[0])
                                                    cj8 = cjm in ("cmpb", "testb") or _x86_op_bitwidth(cjm, cjp[0]) == 8 or _x86_op_bitwidth(cjm, cjp[1]) == 8
                                                    cj16 = cjm in ("cmpw", "testw") or _x86_op_bitwidth(cjm, cjp[0]) == 16 or _x86_op_bitwidth(cjm, cjp[1]) == 16
                                                    cj32 = cj16 or cjm.endswith("l") or _is_x86_32bit_op(cjm, cjp[0]) or _is_x86_32bit_op(cjm, cjp[1])
                                                    if cj_imm is not None and not cj8:
                                                        cj_r = _norm_x86_gpr(cjp[1])
                                                        cj_node: Optional[Tuple] = None
                                                        if cj_r is not None and cj_r not in wb_b and cj_r not in written_between:
                                                            cj_node = ("r16", cj_r) if cj16 else ("r", cj_r)
                                                        elif cj_r is None and not cj16:
                                                            sk_c = _resolve_x86_exact_slot(_parse_x86_mem_operand(cjp[1]), exact_in[cj], const_in[cj])
                                                            if sk_c is not None:
                                                                cj_node = ("s", sk_c[0], sk_c[1])
                                                        if cj_node is not None:
                                                            max_u_c = 0xFFFF if cj16 else (0xFFFFFFFF if cj32 else 0xFFFFFFFFFFFFFFFF)
                                                            im_u = (cj_imm & 0xFFFF) if cj16 else ((cj_imm & 0xFFFFFFFF) if cj32 else (cj_imm & 0xFFFFFFFFFFFFFFFF))
                                                            im_s = (((cj_imm & 0xFFFF) ^ 0x8000) - 0x8000) if cj16 else (_to_s32(cj_imm) if cj32 else _to_s64(cj_imm))
                                                            if cjm.startswith("cmp"):
                                                                if sm in ("seta", "setnbe", "setne", "setnz") and 1 <= im_u <= _UB_MAX:
                                                                    small_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, im_u))
                                                                    if cj32 and cj_r is not None:
                                                                        _try_u16_shifted_ub(cj, cj_r, eq_succ, im_u, wb_b | written_between, direct_c16=cj16)
                                                                elif sm in ("setae", "setnb", "setnc") and 2 <= im_u <= (_UB_MAX + 1):
                                                                    small_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, im_u - 1))
                                                                    if cj32 and cj_r is not None:
                                                                        _try_u16_shifted_ub(cj, cj_r, eq_succ, im_u - 1, wb_b | written_between, direct_c16=cj16)
                                                                elif sm in ("setg", "setnle") and 1 <= im_s <= _UB_MAX:
                                                                    small_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, im_s))
                                                                elif sm in ("setge", "setnl") and 2 <= im_s <= (_UB_MAX + 1):
                                                                    small_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, im_s - 1))
                                                                elif sm in ("setb", "setnae", "setc", "setbe", "setna"):
                                                                    if sm in ("setb", "setnae", "setc") and im_u >= 1:
                                                                        lower_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, min(_UB_MAX, im_u)))
                                                                    elif sm in ("setbe", "setna") and im_u < max_u_c:
                                                                        lower_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, min(_UB_MAX, im_u + 1)))
                                                                    if not cj16:
                                                                        wmax_c = 0x100000000 if cj32 else 0x10000000000000000
                                                                        w_sp_c = wmax_c - im_u
                                                                        if sm in ("setbe", "setna"):
                                                                            w_sp_c -= 1
                                                                        if 1 <= w_sp_c <= _UB_MAX:
                                                                            wrapped_range_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, w_sp_c))
                                                                        elif cj32 and cj_r is not None:
                                                                            w16_c = 0x10000 - im_u - (1 if sm in ("setbe", "setna") else 0)
                                                                            _try_u16_wrapped_range(cj, cj_r, eq_succ, w16_c, wb_b | written_between, direct_c16=False)
                                                                    elif cj_r is not None:
                                                                        w16_c = 0x10000 - im_u - (1 if sm in ("setbe", "setna") else 0)
                                                                        _try_u16_wrapped_range(cj, cj_r, eq_succ, w16_c, wb_b | written_between, direct_c16=True)
                                                                elif sm in ("setl", "setnge") and im_s >= 1:
                                                                    lower_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, min(_UB_MAX, im_s)))
                                                                elif sm in ("setle", "setng") and im_s >= 0:
                                                                    lower_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, min(_UB_MAX, im_s + 1)))
                                                                elif sm in ("sete", "setz") and im_u == 0:
                                                                    nz_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32))
                                                            elif cjm.startswith(("test", "and")) and sm in ("setne", "setnz") and not cj16:
                                                                wmask_c = 0xFFFFFFFF if cj32 else 0xFFFFFFFFFFFFFFFF
                                                                unm_c = (~cj_imm) & wmask_c
                                                                if 1 <= unm_c <= _UB_MAX:
                                                                    small_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, unm_c))
                                                            elif cjm.startswith(("test", "and")) and sm in ("sete", "setz"):
                                                                if cj16 and cj_r is not None:
                                                                    m16_c = (~cj_imm) & 0xFFFF
                                                                    if m16_c > 0 and ((m16_c + 1) & m16_c) == 0:
                                                                        lower_bound_edge_info.setdefault(idx, []).append((eq_succ, ("r16", cj_r), True, m16_c + 1))
                                                                elif not cj16:
                                                                    ms_c = _to_s32(cj_imm) if cj32 else _to_s64(cj_imm)
                                                                    if ms_c < 0:
                                                                        mn_c = -ms_c
                                                                        if mn_c > 0 and (mn_c & (mn_c - 1)) == 0 and mn_c <= _UB_MAX:
                                                                            lower_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, mn_c))
                                                            elif cjm.startswith("shr") and sm in ("setne", "setnz") and 1 <= cj_imm <= 24:
                                                                small_bound_edge_info.setdefault(idx, []).append((eq_succ, cj_node, cj32, (1 << cj_imm) - 1))
                                                    elif cj_imm is None and cjm.startswith("test") and sm in ("sete", "setz") and not cj8:
                                                        tr0 = _norm_x86_gpr(cjp[0])
                                                        tr1 = _norm_x86_gpr(cjp[1])
                                                        if tr0 is not None and tr0 == tr1 and tr0 not in wb_b and tr0 not in written_between:
                                                            nz_edge_info.setdefault(idx, []).append((eq_succ, ("r16", tr0) if cj16 else ("r", tr0), cj32))
                                                break
                                            if not _is_x86_flag_preserving(cjm):
                                                break
                                elif sm in ("or", "orb", "orl", "orq") and len(sp_ops) == 2:
                                    dr_o = _norm_x86_gpr(sp_ops[1])
                                    sr_o = _norm_x86_gpr(sp_ops[0])
                                    if dr_o in zero_regs and sr_o is not None:
                                        zero_regs.add(sr_o)
                                else:
                                    wg_b = written_gprs[si_b]
                                    if wg_b is not None:
                                        zero_regs.discard(wg_b)
                                        wb_b.add(wg_b)
                    break
                if cm in ("and", "andl", "andq", "andw") and len(cp) == 2 and (eq_succ >= 0 or nz_succ >= 0):
                    c8 = cm == "andb" or _x86_op_bitwidth(cm, cp[1]) == 8
                    c16 = cm == "andw" or _x86_op_bitwidth(cm, cp[1]) == 16
                    c32 = c16 or cm == "andl" or _is_x86_32bit_op(cm, cp[1])
                    imm0 = _parse_x86_imm(cp[0])
                    if imm0 is not None and not c8:
                        n1 = _resolve_edge_node(cp[1])
                        if n1 is not None:
                            if eq_succ >= 0 and not c16:
                                wmask = 0xFFFFFFFF if c32 else 0xFFFFFFFFFFFFFFFF
                                unmasked = (~imm0) & wmask
                                if 1 <= unmasked <= _UB_MAX:
                                    small_bound_edge_info.setdefault(idx, []).append((eq_succ, n1, c32, unmasked))
                            if nz_succ >= 0:
                                nz_n1 = ("r16", n1[1]) if (c16 and n1[0] == "r") else n1
                                nz_edge_info.setdefault(idx, []).append((nz_succ, nz_n1, c32))
                    break
                if cm in ("shr", "shrl", "shrq", "shrw") and len(cp) == 2 and (eq_succ >= 0 or nz_succ >= 0):
                    c8 = cm == "shrb" or _x86_op_bitwidth(cm, cp[1]) == 8
                    c16 = cm == "shrw" or _x86_op_bitwidth(cm, cp[1]) == 16
                    c32 = c16 or cm == "shrl" or _is_x86_32bit_op(cm, cp[1])
                    sh0 = _parse_x86_imm(cp[0])
                    if sh0 is not None and 1 <= sh0 <= 24 and not c8:
                        n1 = _resolve_edge_node(cp[1])
                        if n1 is not None:
                            nz_n1 = ("r16", n1[1]) if (c16 and n1[0] == "r") else n1
                            if eq_succ >= 0 and (not c16 or sh0 < 16):
                                small_bound_edge_info.setdefault(idx, []).append((eq_succ, nz_n1, c32, (1 << sh0) - 1))
                            if nz_succ >= 0:
                                nz_edge_info.setdefault(idx, []).append((nz_succ, nz_n1, c32))
                    break
                if _is_x86_flag_preserving(cm):
                    wg = written_gprs[ci]
                    if wg is not None:
                        written_between.add(wg)
                    continue
                break

        # Filter out in-loop unroll dispatches (e.g. Clang `cmpl $4, m; jae main_4x_loop`)
        # where the complementary >=C branch stays inside the same outer SCC and enters an
        # inner SIMD loop directly, so the <C tail edge cannot pollute the outer loop header.
        for br_idx in list(small_bound_edge_info.keys()):
            tgt_ws_f = [w for w in adj[br_idx] if w != br_idx + 1]
            tgt_s_f = tgt_ws_f[0] if tgt_ws_f else -1
            fall_s_f = (br_idx + 1) if (br_idx + 1) in adj[br_idx] else -1
            kept_sb = [
                ent for ent in small_bound_edge_info[br_idx]
                if not _is_inloop_simd_dispatch(br_idx, ent[0], tgt_s_f, fall_s_f)
            ]
            if kept_sb:
                small_bound_edge_info[br_idx] = kept_sb
            else:
                del small_bound_edge_info[br_idx]
        for br_idx in list(wrapped_range_edge_info.keys()):
            tgt_ws_f = [w for w in adj[br_idx] if w != br_idx + 1]
            tgt_s_f = tgt_ws_f[0] if tgt_ws_f else -1
            fall_s_f = (br_idx + 1) if (br_idx + 1) in adj[br_idx] else -1
            kept_wr = [
                ent for ent in wrapped_range_edge_info[br_idx]
                if not _is_inloop_simd_dispatch(br_idx, ent[0], tgt_s_f, fall_s_f)
            ]
            if kept_wr:
                wrapped_range_edge_info[br_idx] = kept_wr
            else:
                del wrapped_range_edge_info[br_idx]

        dirty_d = [False] * n
        dirty_d[0] = True
        d_iters = 0
        while any(dirty_d) and d_iters < 40:
            d_iters += 1
            for idx in range(n):
                if not dirty_d[idx] or not visited_fn[idx] or diff64_in[idx] is None:
                    continue
                dirty_d[idx] = False
                cur_d64 = dict(diff64_in[idx])
                cur_d32 = dict(diff32_in[idx])  # type: ignore[arg-type]
                cur_o = dict(orig_in[idx])  # type: ignore[arg-type]
                cur_os = dict(orig_slots_in[idx])  # type: ignore[arg-type]
                cur_ub = dict(ub_in[idx])  # type: ignore[arg-type]
                cur_ubs = dict(ub_slots_in[idx])  # type: ignore[arg-type]
                cur_lb = dict(lb_in[idx])  # type: ignore[arg-type]
                cur_lbs = dict(lb_slots_in[idx])  # type: ignore[arg-type]
                cur_mu = dict(mult_in[idx])  # type: ignore[arg-type]
                cur_mus = dict(mult_slots_in[idx])  # type: ignore[arg-type]
                cur_cub = dict(cub_in[idx])  # type: ignore[arg-type]
                cur_cubs = dict(cub_slots_in[idx])  # type: ignore[arg-type]
                cur_msrc = dict(msrc_in[idx])  # type: ignore[arg-type]
                cur_sp = dict(span_in[idx])  # type: ignore[arg-type]
                cur_sps = dict(span_slots_in[idx])  # type: ignore[arg-type]

                def _pop_ub_all(ubm: Dict[str, int], rnm: str) -> Tuple[Optional[int], Dict[int, int]]:
                    fv = ubm.pop(rnm, None)
                    pr = f"{rnm}:"
                    subm: Dict[int, int] = {}
                    for kk in [k for k in ubm if k.startswith(pr)]:
                        subm[int(kk[len(pr):])] = ubm.pop(kk)
                    return fv, subm

                def _kill_cub_dep(rnm: str) -> None:
                    pr = f"{rnm}:"
                    for kk in [k for k, v in cur_cub.items() if v[0] == rnm or v[0].startswith(pr)]:
                        del cur_cub[kk]
                    for sk in [k for k, v in cur_cubs.items() if v[0] == rnm or v[0].startswith(pr)]:
                        del cur_cubs[sk]
                    for kk in [k for k, v in cur_msrc.items() if v[0] == rnm]:
                        del cur_msrc[kk]

                def _find_eq_gpr(rnm: str, use_32: bool) -> Optional[str]:
                    dmap = cur_d32 if use_32 else cur_d64
                    rn = ("r", rnm)
                    for (da, db), dv in dmap.items():
                        if dv != 0:
                            continue
                        if da == rn and db[0] == "r" and db[1] != rnm:
                            return db[1]
                        if db == rn and da[0] == "r" and da[1] != rnm:
                            return da[1]
                    return None

                def _pop_cub_all(rnm: str) -> Tuple[Optional[Tuple[str, int, int]], Dict[int, Tuple[str, int, int]]]:
                    fv = cur_cub.pop(rnm, None)
                    pr = f"{rnm}:"
                    subm: Dict[int, Tuple[str, int, int]] = {}
                    for kk in [k for k in cur_cub if k.startswith(pr)]:
                        subm[int(kk[len(pr):])] = cur_cub.pop(kk)
                    return fv, subm

                def _pow2_div(val: int) -> int:
                    return 256 if val == 0 else min(256, abs(val) & -abs(val))

                _addr, mnem, code, _rc, _orig = insns[idx]
                ml = mnem.lower().strip()
                if ml in ("call", "callq"):
                    for cg in _X86_CALLER_SAVED_GPRS:
                        _diff_kill(cur_d64, ("r", cg))
                        _diff_kill(cur_d32, ("r", cg))
                        cur_o[cg] = None
                        _pop_ub_all(cur_ub, cg)
                        _pop_ub_all(cur_lb, cg)
                        _pop_cub_all(cg)
                        _kill_cub_dep(cg)
                        cur_mu.pop(cg, None)
                        cur_sp.pop(cg, None)
                elif ml.startswith("loop"):
                    _diff_shift(cur_d64, ("r", "rcx"), -1, False)
                    _diff_shift(cur_d32, ("r", "rcx"), -1, True)
                    _pop_ub_all(cur_ub, "rcx")
                    _pop_ub_all(cur_lb, "rcx")
                    _pop_cub_all("rcx")
                    _kill_cub_dep("rcx")
                    cur_mu.pop("rcx", None)
                    cur_sp.pop("rcx", None)
                elif ml in ("cltq", "cdqe"):
                    _diff_kill(cur_d64, ("r", "rax"))
                    _kill_cub_dep("rax")
                elif ml in ("cdq", "cqo", "cqto"):
                    _diff_kill(cur_d64, ("r", "rdx"))
                    _diff_kill(cur_d32, ("r", "rdx"))
                    cur_o["rdx"] = cur_o.get("rax")
                    _pop_ub_all(cur_ub, "rdx")
                    _pop_ub_all(cur_lb, "rdx")
                    _pop_cub_all("rdx")
                    _kill_cub_dep("rdx")
                    cur_mu.pop("rdx", None)
                    cur_sp.pop("rdx", None)
                elif ml.startswith("xchg"):
                    xp = _split_att_operands(code[len(mnem):].strip())
                    if not (len(xp) == 2 and _norm_x86_gpr(xp[0]) is not None and _norm_x86_gpr(xp[0]) == _norm_x86_gpr(xp[1])):
                        for op in xp:
                            rg = _norm_x86_gpr(op)
                            if rg is not None:
                                _diff_kill(cur_d64, ("r", rg))
                                _diff_kill(cur_d32, ("r", rg))
                                cur_o[rg] = None
                                _pop_ub_all(cur_ub, rg)
                                _pop_ub_all(cur_lb, rg)
                                _pop_cub_all(rg)
                                _kill_cub_dep(rg)
                                cur_mu.pop(rg, None)
                                cur_sp.pop(rg, None)
                elif ml in ("mul", "mull", "mulq", "div", "divl", "divq", "idiv", "idivl", "idivq"):
                    for rg in ("rax", "rdx"):
                        _diff_kill(cur_d64, ("r", rg))
                        _diff_kill(cur_d32, ("r", rg))
                        cur_o[rg] = None
                        _pop_ub_all(cur_ub, rg)
                        _pop_ub_all(cur_lb, rg)
                        _pop_cub_all(rg)
                        _kill_cub_dep(rg)
                        cur_mu.pop(rg, None)
                        cur_sp.pop(rg, None)
                else:
                    ops_s = code[len(mnem):].strip()
                    parts = _split_att_operands(ops_s)
                    dst = written_gprs[idx]
                    raw_dst = _norm_x86_gpr(parts[-1]) if parts else None
                    if ml in ("push", "pushq") and len(parts) == 1:
                        sr = _norm_x86_gpr(parts[0])
                        _diff_shift(cur_d64, ("r", "rsp"), -8, False)
                        _diff_shift(cur_d32, ("r", "rsp"), -8, True)
                        rsp_ex = exact_in[idx].get("rsp")
                        if rsp_ex is not None:
                            ns = (rsp_ex[0], rsp_ex[1] - 8)
                            sn = ("s", ns[0], ns[1])
                            if sr is not None:
                                _diff_set_rel(cur_d64, sn, ("r", sr), 0, False)
                                _diff_set_rel(cur_d32, sn, ("r", sr), 0, True)
                                if len(cur_os) < 64 or ns in cur_os:
                                    cur_os[ns] = cur_o.get(sr)
                                if sr in cur_ub and (len(cur_ubs) < 64 or ns in cur_ubs):
                                    cur_ubs[ns] = cur_ub[sr]
                                else:
                                    cur_ubs.pop(ns, None)
                                if sr in cur_lb and (len(cur_lbs) < 64 or ns in cur_lbs):
                                    cur_lbs[ns] = cur_lb[sr]
                                else:
                                    cur_lbs.pop(ns, None)
                                if sr in cur_mu and (len(cur_mus) < 64 or ns in cur_mus):
                                    cur_mus[ns] = cur_mu[sr]
                                else:
                                    cur_mus.pop(ns, None)
                                if sr in cur_cub and (len(cur_cubs) < 64 or ns in cur_cubs):
                                    cur_cubs[ns] = cur_cub[sr]
                                else:
                                    cur_cubs.pop(ns, None)
                                if sr in cur_sp and (len(cur_sps) < 64 or ns in cur_sps):
                                    cur_sps[ns] = cur_sp[sr]
                                else:
                                    cur_sps.pop(ns, None)
                            else:
                                _diff_kill(cur_d64, sn)
                                _diff_kill(cur_d32, sn)
                                cur_os.pop(ns, None)
                                cur_ubs.pop(ns, None)
                                cur_lbs.pop(ns, None)
                                cur_mus.pop(ns, None)
                                cur_cubs.pop(ns, None)
                                cur_sps.pop(ns, None)
                    elif ml in ("pop", "popq") and len(parts) == 1:
                        rsp_ex = exact_in[idx].get("rsp")
                        _diff_shift(cur_d64, ("r", "rsp"), 8, False)
                        _diff_shift(cur_d32, ("r", "rsp"), 8, True)
                        if dst is not None:
                            _pop_ub_all(cur_ub, dst)
                            _pop_ub_all(cur_lb, dst)
                            _pop_cub_all(dst)
                            _kill_cub_dep(dst)
                            cur_mu.pop(dst, None)
                            cur_sp.pop(dst, None)
                            if rsp_ex is not None:
                                sn = ("s", rsp_ex[0], rsp_ex[1])
                                _diff_set_rel(cur_d64, ("r", dst), sn, 0, False)
                                _diff_set_rel(cur_d32, ("r", dst), sn, 0, True)
                                cur_o[dst] = cur_os.get(rsp_ex)
                                if rsp_ex in cur_ubs:
                                    cur_ub[dst] = cur_ubs[rsp_ex]
                                if rsp_ex in cur_lbs:
                                    cur_lb[dst] = cur_lbs[rsp_ex]
                                if rsp_ex in cur_mus:
                                    cur_mu[dst] = cur_mus[rsp_ex]
                                if rsp_ex in cur_cubs:
                                    cur_cub[dst] = cur_cubs[rsp_ex]
                                if rsp_ex in cur_sps:
                                    cur_sp[dst] = cur_sps[rsp_ex]
                            else:
                                _diff_kill(cur_d64, ("r", dst))
                                _diff_kill(cur_d32, ("r", dst))
                                cur_o[dst] = None
                    elif ml in ("leave", "leaveq"):
                        rbp_ex = exact_in[idx].get("rbp")
                        _diff_set_rel(cur_d64, ("r", "rsp"), ("r", "rbp"), 8, False)
                        _diff_set_rel(cur_d32, ("r", "rsp"), ("r", "rbp"), 8, True)
                        if rbp_ex is not None:
                            sn = ("s", rbp_ex[0], rbp_ex[1])
                            _diff_set_rel(cur_d64, ("r", "rbp"), sn, 0, False)
                            _diff_set_rel(cur_d32, ("r", "rbp"), sn, 0, True)
                            cur_o["rbp"] = cur_os.get(rbp_ex)
                        else:
                            _diff_kill(cur_d64, ("r", "rbp"))
                            _diff_kill(cur_d32, ("r", "rbp"))
                            cur_o["rbp"] = None
                    elif raw_dst == "rsp" and not ml.startswith(("cmp", "test", "j", "set", "v", "loop")):
                        if ml in ("sub", "subq") and len(parts) == 2:
                            si = _parse_x86_imm(parts[0])
                            if si is not None:
                                _diff_shift(cur_d64, ("r", "rsp"), -si, False)
                                _diff_shift(cur_d32, ("r", "rsp"), -si, True)
                            else:
                                _diff_kill(cur_d64, ("r", "rsp"))
                                _diff_kill(cur_d32, ("r", "rsp"))
                        elif ml in ("add", "addq") and len(parts) == 2:
                            si = _parse_x86_imm(parts[0])
                            if si is not None:
                                _diff_shift(cur_d64, ("r", "rsp"), si, False)
                                _diff_shift(cur_d32, ("r", "rsp"), si, True)
                            else:
                                _diff_kill(cur_d64, ("r", "rsp"))
                                _diff_kill(cur_d32, ("r", "rsp"))
                        elif ml in ("mov", "movq") and len(parts) == 2:
                            sr = _norm_x86_gpr(parts[0])
                            if sr is not None:
                                _diff_set_rel(cur_d64, ("r", "rsp"), ("r", sr), 0, False)
                                _diff_set_rel(cur_d32, ("r", "rsp"), ("r", sr), 0, True)
                            else:
                                _diff_kill(cur_d64, ("r", "rsp"))
                                _diff_kill(cur_d32, ("r", "rsp"))
                        else:
                            _diff_kill(cur_d64, ("r", "rsp"))
                            _diff_kill(cur_d32, ("r", "rsp"))
                    elif ml in ("mov", "movq", "movl", "movw") and len(parts) == 2 and dst is None:
                        m_dst = _parse_x86_mem_operand(parts[1])
                        if m_dst is not None:
                            skey = _resolve_x86_exact_slot(m_dst, exact_in[idx], const_in[idx])
                            st_bits = _x86_op_bitwidth(ml, parts[0])
                            is_32_st = ml == "movl" or _is_x86_32bit_op(ml, parts[0])
                            if skey is not None:
                                sn = ("s", skey[0], skey[1])
                                sn16 = ("s16", skey[0], skey[1])
                                skey16 = (skey[0], skey[1], 16)
                                sr = _norm_x86_gpr(parts[0])
                                si_st = _parse_x86_imm(parts[0])
                                if st_bits == 16:
                                    _diff_kill(cur_d64, sn)
                                    _diff_kill(cur_d32, sn)
                                    if sr is not None:
                                        _diff_set_rel(cur_d32, sn16, ("r", sr), 0, True)
                                    else:
                                        _diff_kill(cur_d32, sn16)
                                    cur_os[skey] = None
                                    cur_ubs.pop(skey, None)
                                    cur_lbs.pop(skey, None)
                                    cur_mus.pop(skey, None)
                                    cur_cubs.pop(skey, None)
                                    cur_cubs.pop(skey16, None)
                                    cur_sps.pop(skey, None)
                                    sr_ub16_st: Optional[int] = None
                                    sr_lb16_st: Optional[int] = None
                                    if sr is not None:
                                        if f"{sr}:16" in cur_ub:
                                            sr_ub16_st = cur_ub[f"{sr}:16"]
                                        elif sr in cur_ub and cur_ub[sr] <= 0xFFFF:
                                            sr_ub16_st = cur_ub[sr]
                                        if f"{sr}:16" in cur_lb:
                                            sr_lb16_st = cur_lb[f"{sr}:16"]
                                        elif sr in cur_lb and sr in cur_ub and cur_ub[sr] <= 0xFFFF:
                                            sr_lb16_st = cur_lb[sr]
                                    elif si_st is not None:
                                        sr_ub16_st = si_st & 0xFFFF
                                        if (si_st & 0xFFFF) >= 1:
                                            sr_lb16_st = si_st & 0xFFFF
                                    if sr_ub16_st is not None and (len(cur_ubs) < 64 or skey16 in cur_ubs):
                                        cur_ubs[skey16] = sr_ub16_st
                                    else:
                                        cur_ubs.pop(skey16, None)
                                    if sr_lb16_st is not None and (len(cur_lbs) < 64 or skey16 in cur_lbs):
                                        cur_lbs[skey16] = sr_lb16_st
                                    else:
                                        cur_lbs.pop(skey16, None)
                                elif sr is not None:
                                    _diff_kill(cur_d32, sn16)
                                    if not is_32_st:
                                        _diff_set_rel(cur_d64, sn, ("r", sr), 0, False)
                                    else:
                                        _diff_kill(cur_d64, sn)
                                    _diff_set_rel(cur_d32, sn, ("r", sr), 0, True)
                                    if len(cur_os) < 64 or skey in cur_os:
                                        cur_os[skey] = cur_o.get(sr)
                                    if sr in cur_ub and (len(cur_ubs) < 64 or skey in cur_ubs):
                                        cur_ubs[skey] = cur_ub[sr]
                                    else:
                                        cur_ubs.pop(skey, None)
                                    if f"{sr}:16" in cur_ub and (len(cur_ubs) < 64 or skey16 in cur_ubs):
                                        cur_ubs[skey16] = cur_ub[f"{sr}:16"]
                                    else:
                                        cur_ubs.pop(skey16, None)
                                    if sr in cur_lb and (len(cur_lbs) < 64 or skey in cur_lbs):
                                        cur_lbs[skey] = cur_lb[sr]
                                    else:
                                        cur_lbs.pop(skey, None)
                                    if f"{sr}:16" in cur_lb and (len(cur_lbs) < 64 or skey16 in cur_lbs):
                                        cur_lbs[skey16] = cur_lb[f"{sr}:16"]
                                    else:
                                        cur_lbs.pop(skey16, None)
                                    if sr in cur_mu and (len(cur_mus) < 64 or skey in cur_mus):
                                        cur_mus[skey] = cur_mu[sr]
                                    else:
                                        cur_mus.pop(skey, None)
                                    if sr in cur_cub and (len(cur_cubs) < 64 or skey in cur_cubs):
                                        cur_cubs[skey] = cur_cub[sr]
                                    else:
                                        cur_cubs.pop(skey, None)
                                    if f"{sr}:16" in cur_cub and (len(cur_cubs) < 64 or skey16 in cur_cubs):
                                        cur_cubs[skey16] = cur_cub[f"{sr}:16"]
                                    else:
                                        cur_cubs.pop(skey16, None)
                                    if sr in cur_sp and (len(cur_sps) < 64 or skey in cur_sps):
                                        cur_sps[skey] = cur_sp[sr]
                                    else:
                                        cur_sps.pop(skey, None)
                                elif si_st is not None:
                                    _diff_kill(cur_d64, sn)
                                    _diff_kill(cur_d32, sn)
                                    _diff_kill(cur_d32, sn16)
                                    if len(cur_os) < 64 or skey in cur_os:
                                        cur_os[skey] = frozenset()
                                    if 0 <= si_st <= _UB_MAX and (len(cur_ubs) < 64 or skey in cur_ubs):
                                        cur_ubs[skey] = si_st
                                    else:
                                        cur_ubs.pop(skey, None)
                                    if 1 <= si_st <= _UB_MAX and (len(cur_lbs) < 64 or skey in cur_lbs):
                                        cur_lbs[skey] = si_st
                                    else:
                                        cur_lbs.pop(skey, None)
                                    m_st = _pow2_div(si_st)
                                    if m_st >= 2 and (len(cur_mus) < 64 or skey in cur_mus):
                                        cur_mus[skey] = m_st
                                    else:
                                        cur_mus.pop(skey, None)
                                    cur_ubs.pop(skey16, None)
                                    cur_lbs.pop(skey16, None)
                                    cur_cubs.pop(skey, None)
                                    cur_cubs.pop(skey16, None)
                                    cur_sps.pop(skey, None)
                                else:
                                    _diff_kill(cur_d64, sn)
                                    _diff_kill(cur_d32, sn)
                                    _diff_kill(cur_d32, sn16)
                                    cur_os[skey] = None
                                    cur_ubs.pop(skey, None)
                                    cur_ubs.pop(skey16, None)
                                    cur_lbs.pop(skey, None)
                                    cur_lbs.pop(skey16, None)
                                    cur_mus.pop(skey, None)
                                    cur_cubs.pop(skey, None)
                                    cur_cubs.pop(skey16, None)
                                    cur_sps.pop(skey, None)
                    elif dst is not None:
                        is_32 = _is_x86_32bit_op(ml, parts[-1] if parts else None)
                        dn = ("r", dst)
                        old_dst_ub, old_dst_ub_w = _pop_ub_all(cur_ub, dst)
                        old_dst_ub16 = old_dst_ub_w.get(16)
                        old_dst_lb, old_dst_lb_w = _pop_ub_all(cur_lb, dst)
                        old_dst_lb16 = old_dst_lb_w.get(16)
                        old_dst_cub, old_dst_cub_w = _pop_cub_all(dst)
                        old_dst_msrc = cur_msrc.pop(dst, None)
                        _kill_cub_dep(dst)
                        old_dst_mu = cur_mu.pop(dst, 1)
                        old_dst_sp = cur_sp.pop(dst, None)
                        if ml in ("mov", "movq", "movl", "movw", "movabs", "movabsq") and len(parts) == 2:
                            sr = _norm_x86_gpr(parts[0])
                            si = _parse_x86_imm(parts[0])
                            mov_bits = _x86_op_bitwidth(ml, parts[-1])
                            if mov_bits == 16:
                                _diff_kill(cur_d64, dn)
                                _diff_kill(cur_d32, dn)
                                if sr is not None:
                                    sr_ub_f = old_dst_ub if sr == dst else cur_ub.get(sr)
                                    sr_ub16 = old_dst_ub16 if sr == dst else cur_ub.get(f"{sr}:16")
                                    if sr_ub16 is None and sr_ub_f is not None and sr_ub_f <= 0xFFFF:
                                        sr_ub16 = sr_ub_f
                                    if sr_ub16 is not None:
                                        cur_ub[f"{dst}:16"] = sr_ub16
                                    sr_lb16 = old_dst_lb16 if sr == dst else cur_lb.get(f"{sr}:16")
                                    if sr_lb16 is None and sr_ub_f is not None and sr_ub_f <= 0xFFFF:
                                        sr_lb_f = old_dst_lb if sr == dst else cur_lb.get(sr)
                                        if sr_lb_f is not None:
                                            sr_lb16 = sr_lb_f
                                    if sr_lb16 is not None:
                                        cur_lb[f"{dst}:16"] = sr_lb16
                                elif si is not None and 0 <= (si & 0xFFFF) <= 0xFFFF:
                                    cur_ub[f"{dst}:16"] = si & 0xFFFF
                                    if (si & 0xFFFF) >= 1:
                                        cur_lb[f"{dst}:16"] = si & 0xFFFF
                                else:
                                    m_src16 = _parse_x86_mem_operand(parts[0])
                                    skey16_r = _resolve_x86_exact_slot(m_src16, exact_in[idx], const_in[idx])
                                    if skey16_r is not None:
                                        c16_m = []
                                        if (skey16_r[0], skey16_r[1], 16) in cur_ubs:
                                            c16_m.append(cur_ubs[(skey16_r[0], skey16_r[1], 16)])
                                        if skey16_r in cur_ubs and cur_ubs[skey16_r] <= 0xFFFF:
                                            c16_m.append(cur_ubs[skey16_r])
                                        if c16_m:
                                            cur_ub[f"{dst}:16"] = min(c16_m)
                                        c16_l = []
                                        if (skey16_r[0], skey16_r[1], 16) in cur_lbs:
                                            c16_l.append(cur_lbs[(skey16_r[0], skey16_r[1], 16)])
                                        if skey16_r in cur_lbs and skey16_r in cur_ubs and cur_ubs[skey16_r] <= 0xFFFF:
                                            c16_l.append(cur_lbs[skey16_r])
                                        if c16_l:
                                            cur_lb[f"{dst}:16"] = max(c16_l)
                            elif sr is not None:
                                if not is_32:
                                    _diff_set_rel(cur_d64, dn, ("r", sr), 0, False)
                                else:
                                    _diff_kill(cur_d64, dn)
                                _diff_set_rel(cur_d32, dn, ("r", sr), 0, True)
                                cur_o[dst] = cur_o.get(sr)
                                if sr in cur_ub:
                                    cur_ub[dst] = cur_ub[sr]
                                elif sr == dst and old_dst_ub is not None:
                                    cur_ub[dst] = old_dst_ub
                                sr_w_map = old_dst_ub_w if sr == dst else {
                                    int(kk[len(sr) + 1:]): vv
                                    for kk, vv in cur_ub.items()
                                    if kk.startswith(f"{sr}:")
                                }
                                sr_lw_map = old_dst_lb_w if sr == dst else {
                                    int(kk[len(sr) + 1:]): vv
                                    for kk, vv in cur_lb.items()
                                    if kk.startswith(f"{sr}:")
                                }
                                if is_32 and 32 in sr_w_map and sr_w_map[32] <= _UB_MAX:
                                    cur_ub[dst] = min(cur_ub[dst], sr_w_map[32]) if dst in cur_ub else sr_w_map[32]
                                    if 32 in sr_lw_map and sr_lw_map[32] > 0:
                                        cur_lb[dst] = max(cur_lb.get(dst, 0), sr_lw_map[32])
                                for wb_k, wb_v in sr_w_map.items():
                                    if not (is_32 and wb_k >= 32):
                                        cur_ub[f"{dst}:{wb_k}"] = wb_v
                                if sr in cur_lb:
                                    cur_lb[dst] = max(cur_lb.get(dst, 0), cur_lb[sr])
                                elif sr == dst and old_dst_lb is not None:
                                    cur_lb[dst] = max(cur_lb.get(dst, 0), old_dst_lb)
                                for wb_k, wb_v in sr_lw_map.items():
                                    if not (is_32 and wb_k >= 32):
                                        cur_lb[f"{dst}:{wb_k}"] = wb_v
                                sr_mu_v = old_dst_mu if sr == dst else cur_mu.get(sr, 1)
                                if sr_mu_v >= 2:
                                    cur_mu[dst] = sr_mu_v
                                sr_cub_v = old_dst_cub if sr == dst else cur_cub.get(sr)
                                if sr_cub_v is not None and sr_cub_v[0] != dst and not sr_cub_v[0].startswith(f"{dst}:"):
                                    cur_cub[dst] = sr_cub_v
                                sr_msrc_v = old_dst_msrc if sr == dst else cur_msrc.get(sr)
                                if sr_msrc_v is not None and sr_msrc_v[0] != dst:
                                    cur_msrc[dst] = sr_msrc_v
                                sr_cubw_v = old_dst_cub_w if sr == dst else {
                                    int(kk[len(sr) + 1:]): vv
                                    for kk, vv in cur_cub.items()
                                    if kk.startswith(f"{sr}:")
                                }
                                for wb_k, wb_v in sr_cubw_v.items():
                                    if wb_v[0] != dst and not wb_v[0].startswith(f"{dst}:") and not (is_32 and wb_k >= 32):
                                        cur_cub[f"{dst}:{wb_k}"] = wb_v
                                if sr in cur_sp:
                                    cur_sp[dst] = cur_sp[sr]
                                elif sr == dst and old_dst_sp is not None:
                                    cur_sp[dst] = old_dst_sp
                            elif si is not None:
                                _diff_kill(cur_d64, dn)
                                _diff_kill(cur_d32, dn)
                                cur_o[dst] = frozenset()
                                if 0 <= si <= _UB_MAX:
                                    cur_ub[dst] = si
                                if 1 <= si <= _UB_MAX:
                                    cur_lb[dst] = si
                                m_imm = _pow2_div(si)
                                if m_imm >= 2:
                                    cur_mu[dst] = m_imm
                            else:
                                m_src = _parse_x86_mem_operand(parts[0])
                                skey = _resolve_x86_exact_slot(m_src, exact_in[idx], const_in[idx])
                                if skey is not None:
                                    sn = ("s", skey[0], skey[1])
                                    if not is_32:
                                        _diff_set_rel(cur_d64, dn, sn, 0, False)
                                    else:
                                        _diff_kill(cur_d64, dn)
                                    _diff_set_rel(cur_d32, dn, sn, 0, True)
                                    if skey in cur_os:
                                        cur_o[dst] = cur_os[skey]
                                    elif skey[0] == "frame" and skey[1] > 0:
                                        cur_o[dst] = frozenset({f"sarg:{skey[1]}"})
                                    else:
                                        cur_o[dst] = None
                                    if skey in cur_ubs:
                                        cur_ub[dst] = cur_ubs[skey]
                                    if (skey[0], skey[1], 16) in cur_ubs:
                                        cur_ub[f"{dst}:16"] = cur_ubs[(skey[0], skey[1], 16)]
                                    if skey in cur_lbs:
                                        cur_lb[dst] = cur_lbs[skey]
                                    if (skey[0], skey[1], 16) in cur_lbs:
                                        cur_lb[f"{dst}:16"] = cur_lbs[(skey[0], skey[1], 16)]
                                    if skey in cur_mus:
                                        cur_mu[dst] = cur_mus[skey]
                                    if skey in cur_cubs:
                                        scub = cur_cubs[skey]
                                        if scub[0] != dst and not scub[0].startswith(f"{dst}:"):
                                            cur_cub[dst] = scub
                                    if (skey[0], skey[1], 16) in cur_cubs:
                                        scub16 = cur_cubs[(skey[0], skey[1], 16)]
                                        if scub16[0] != dst and not scub16[0].startswith(f"{dst}:"):
                                            cur_cub[f"{dst}:16"] = scub16
                                    if skey in cur_sps:
                                        cur_sp[dst] = cur_sps[skey]
                                else:
                                    _diff_kill(cur_d64, dn)
                                    _diff_kill(cur_d32, dn)
                                    if m_src is not None and m_src[1] != "rip" and (
                                        (m_src[1] is None or m_src[1] not in in_sets[idx])
                                        and (m_src[2] is None or m_src[2] not in in_sets[idx])
                                    ):
                                        cur_o[dst] = frozenset({f"mem@{idx}"})
                                    else:
                                        cur_o[dst] = None
                        elif ml in ("movslq", "movsxd", "movzlq", "movzbl", "movzbq", "movzwl", "movzwq", "movsbl", "movsbq", "movswl", "movswq") and len(parts) == 2:
                            sr = _norm_x86_gpr(parts[0])
                            _diff_kill(cur_d64, dn)
                            if sr is not None and ml in ("movslq", "movsxd", "movzlq"):
                                _diff_set_rel(cur_d32, dn, ("r", sr), 0, True)
                            else:
                                _diff_kill(cur_d32, dn)
                            if ml in ("movzbl", "movzbq", "movsbl", "movsbq"):
                                cur_o[dst] = None
                                if ml in ("movzbl", "movzbq"):
                                    if sr is not None:
                                        s_ub8 = old_dst_ub if sr == dst else cur_ub.get(sr)
                                    else:
                                        m_src8 = _parse_x86_mem_operand(parts[0])
                                        skey8 = _resolve_x86_exact_slot(m_src8, exact_in[idx], const_in[idx])
                                        s_ub8 = cur_ubs.get(skey8) if skey8 is not None else None
                                    cur_ub[dst] = min(0xFF, s_ub8) if s_ub8 is not None else 0xFF
                            else:
                                if ml in ("movzwl", "movzwq"):
                                    cands16 = [0xFFFF]
                                    cands16_lb: List[int] = []
                                    if sr is not None:
                                        s_ub_w = old_dst_ub if sr == dst else cur_ub.get(sr)
                                        s_ub16_w = old_dst_ub16 if sr == dst else cur_ub.get(f"{sr}:16")
                                        s_lb_w = old_dst_lb if sr == dst else cur_lb.get(sr)
                                        s_lb16_w = old_dst_lb16 if sr == dst else cur_lb.get(f"{sr}:16")
                                        if s_ub_w is not None:
                                            cands16.append(s_ub_w)
                                        if s_ub16_w is not None:
                                            cands16.append(s_ub16_w)
                                        if s_lb16_w is not None:
                                            cands16_lb.append(s_lb16_w)
                                        if s_lb_w is not None and s_ub_w is not None and s_ub_w <= 0xFFFF:
                                            cands16_lb.append(s_lb_w)
                                        sr_w_zw = old_dst_ub_w if sr == dst else {
                                            int(kk[len(sr) + 1:]): vv
                                            for kk, vv in cur_ub.items()
                                            if kk.startswith(f"{sr}:")
                                        }
                                        sr_lw_zw = old_dst_lb_w if sr == dst else {
                                            int(kk[len(sr) + 1:]): vv
                                            for kk, vv in cur_lb.items()
                                            if kk.startswith(f"{sr}:")
                                        }
                                        for wb_k, wb_v in sr_w_zw.items():
                                            if wb_k > 16 and wb_v <= 0xFFFF:
                                                cands16.append(wb_v)
                                                if wb_k in sr_lw_zw and sr_lw_zw[wb_k] > 0:
                                                    cands16_lb.append(sr_lw_zw[wb_k])
                                        sr_mu_w = old_dst_mu if sr == dst else cur_mu.get(sr, 1)
                                        if sr_mu_w >= 2:
                                            cur_mu[dst] = sr_mu_w
                                    else:
                                        m_src_w = _parse_x86_mem_operand(parts[0])
                                        skey_w = _resolve_x86_exact_slot(m_src_w, exact_in[idx], const_in[idx])
                                        if skey_w is not None:
                                            if skey_w in cur_ubs:
                                                cands16.append(cur_ubs[skey_w])
                                            if (skey_w[0], skey_w[1], 16) in cur_ubs:
                                                cands16.append(cur_ubs[(skey_w[0], skey_w[1], 16)])
                                            if (skey_w[0], skey_w[1], 16) in cur_lbs:
                                                cands16_lb.append(cur_lbs[(skey_w[0], skey_w[1], 16)])
                                            if skey_w in cur_lbs and skey_w in cur_ubs and cur_ubs[skey_w] <= 0xFFFF:
                                                cands16_lb.append(cur_lbs[skey_w])
                                            if skey_w in cur_mus:
                                                cur_mu[dst] = cur_mus[skey_w]
                                    cur_ub[dst] = min(cands16)
                                    if cands16_lb:
                                        cur_lb[dst] = max(cands16_lb)
                                if sr is not None:
                                    cur_o[dst] = cur_o.get(sr)
                                    if ml in ("movslq", "movsxd", "movzlq"):
                                        s_ub = old_dst_ub if sr == dst else cur_ub.get(sr)
                                        s_lb = old_dst_lb if sr == dst else cur_lb.get(sr)
                                        if s_ub is not None:
                                            cur_ub[dst] = s_ub
                                        if s_lb is not None and (ml == "movzlq" or (s_ub is not None and s_ub <= 0x7FFFFFFF)):
                                            cur_lb[dst] = s_lb
                                        sr_mu_e = old_dst_mu if sr == dst else cur_mu.get(sr, 1)
                                        if sr_mu_e >= 2:
                                            cur_mu[dst] = sr_mu_e
                                        sr_cub_e = old_dst_cub if sr == dst else cur_cub.get(sr)
                                        if sr_cub_e is not None and sr_cub_e[0] != dst and not sr_cub_e[0].startswith(f"{dst}:"):
                                            cur_cub[dst] = sr_cub_e
                                else:
                                    m_src = _parse_x86_mem_operand(parts[0])
                                    skey = _resolve_x86_exact_slot(m_src, exact_in[idx], const_in[idx])
                                    if skey is not None:
                                        if skey in cur_os:
                                            cur_o[dst] = cur_os[skey]
                                        elif skey[0] == "frame" and skey[1] > 0:
                                            cur_o[dst] = frozenset({f"sarg:{skey[1]}"})
                                        else:
                                            cur_o[dst] = None
                                        if ml in ("movslq", "movsxd", "movzlq"):
                                            if skey in cur_ubs:
                                                cur_ub[dst] = cur_ubs[skey]
                                            if skey in cur_lbs and (ml == "movzlq" or (skey in cur_ubs and cur_ubs[skey] <= 0x7FFFFFFF)):
                                                cur_lb[dst] = cur_lbs[skey]
                                            if skey in cur_mus:
                                                cur_mu[dst] = cur_mus[skey]
                                            if skey in cur_cubs:
                                                scub_e = cur_cubs[skey]
                                                if scub_e[0] != dst and not scub_e[0].startswith(f"{dst}:"):
                                                    cur_cub[dst] = scub_e
                                    elif m_src is not None and m_src[1] != "rip" and (
                                        (m_src[1] is None or m_src[1] not in in_sets[idx])
                                        and (m_src[2] is None or m_src[2] not in in_sets[idx])
                                    ):
                                        cur_o[dst] = frozenset({f"mem@{idx}"})
                                    else:
                                        cur_o[dst] = None
                        elif ml in ("lea", "leaq", "leal") and len(parts) == 2:
                            m_src = _parse_x86_mem_operand(parts[0])
                            set_rel = False
                            if m_src is not None:
                                md, mb, mi, ms = m_src
                                if mb is not None and mi is None:
                                    if not is_32:
                                        _diff_set_rel(cur_d64, dn, ("r", mb), md, False)
                                    else:
                                        _diff_kill(cur_d64, dn)
                                    _diff_set_rel(cur_d32, dn, ("r", mb), md, True)
                                    set_rel = True
                                elif mb is not None and mi is not None:
                                    ci_v = const_in[idx].get(mi)
                                    cb_v = const_in[idx].get(mb)
                                    if ci_v is not None:
                                        if not is_32:
                                            _diff_set_rel(cur_d64, dn, ("r", mb), md + ci_v * ms, False)
                                        else:
                                            _diff_kill(cur_d64, dn)
                                        _diff_set_rel(cur_d32, dn, ("r", mb), md + ci_v * ms, True)
                                        set_rel = True
                                    elif ms == 1 and cb_v is not None:
                                        if not is_32:
                                            _diff_set_rel(cur_d64, dn, ("r", mi), md + cb_v, False)
                                        else:
                                            _diff_kill(cur_d64, dn)
                                        _diff_set_rel(cur_d32, dn, ("r", mi), md + cb_v, True)
                                        set_rel = True
                                elif mi is not None and ms == 1:
                                    if not is_32:
                                        _diff_set_rel(cur_d64, dn, ("r", mi), md, False)
                                    else:
                                        _diff_kill(cur_d64, dn)
                                    _diff_set_rel(cur_d32, dn, ("r", mi), md, True)
                                    set_rel = True
                                u_o: Optional[FrozenSet[str]] = frozenset()
                                if mb is not None:
                                    u_o = _orig_union(u_o, cur_o.get(mb))
                                if mi is not None:
                                    u_o = _orig_union(u_o, cur_o.get(mi))
                                cur_o[dst] = u_o
                                mb_ub = old_dst_ub if mb == dst else (cur_ub.get(mb) if mb is not None else 0)
                                mi_ub = old_dst_ub if mi == dst else (cur_ub.get(mi) if mi is not None else 0)
                                mb_lb = old_dst_lb if mb == dst else (cur_lb.get(mb) if mb is not None else 0)
                                mi_lb = old_dst_lb if mi == dst else (cur_lb.get(mi) if mi is not None else 0)
                                mb_mu = old_dst_mu if mb == dst else (cur_mu.get(mb, 1) if mb is not None else 256)
                                mi_mu = old_dst_mu if mi == dst else (cur_mu.get(mi, 1) if mi is not None else 256)
                                mb_sp = old_dst_sp if mb == dst else (cur_sp.get(mb) if mb is not None else None)
                                m_terms_l: List[int] = []
                                if mb is not None:
                                    m_terms_l.append(mb_mu)
                                if mi is not None:
                                    m_terms_l.append(min(256, mi_mu * ms))
                                if md != 0:
                                    m_terms_l.append(_pow2_div(md))
                                if m_terms_l:
                                    m_res_l = min(m_terms_l)
                                    if m_res_l >= 2:
                                        cur_mu[dst] = m_res_l
                                if mb_ub is not None and mi_ub is not None and md >= 0:
                                    nv_ub = mb_ub + mi_ub * ms + md
                                    if 0 <= nv_ub <= _UB_MAX:
                                        cur_ub[dst] = nv_ub
                                        nv_lb = (mb_lb or 0) + (mi_lb or 0) * ms + md
                                        if nv_lb > 0:
                                            cur_lb[dst] = min(_UB_MAX, nv_lb)
                                elif (
                                    mb is not None
                                    and mb_ub is not None
                                    and mi is None
                                    and -64 <= md < 0
                                    and mb_ub >= -md
                                ):
                                    if mb_lb is not None and mb_lb >= -md:
                                        cur_ub[dst] = mb_ub + md
                                        if mb_lb + md > 0:
                                            cur_lb[dst] = mb_lb + md
                                    elif mb != dst:
                                        cur_cub[dst] = (mb, -md, mb_ub + md)
                                elif mb is not None and mb_ub is None and mi is None and md >= 0:
                                    mb_cub = old_dst_cub if mb == dst else cur_cub.get(mb)
                                    if mb_cub is not None and mb_cub[0] != dst and not mb_cub[0].startswith(f"{dst}:") and mb_cub[2] + md <= _UB_MAX:
                                        cur_cub[dst] = (mb_cub[0], mb_cub[1], mb_cub[2] + md)
                                    mb_wmap = old_dst_ub_w if mb == dst else {
                                        int(kk[len(mb) + 1:]): vv
                                        for kk, vv in cur_ub.items()
                                        if kk.startswith(f"{mb}:")
                                    }
                                    mb_lwmap = old_dst_lb_w if mb == dst else {
                                        int(kk[len(mb) + 1:]): vv
                                        for kk, vv in cur_lb.items()
                                        if kk.startswith(f"{mb}:")
                                    }
                                    for wb_k, wb_v in mb_wmap.items():
                                        nv = wb_v + md
                                        if wb_k <= 24 and 0 <= nv < (1 << wb_k):
                                            cur_ub[f"{dst}:{wb_k}"] = nv
                                            nv_wlb = mb_lwmap.get(wb_k, 0) + md
                                            if nv_wlb > 0:
                                                cur_lb[f"{dst}:{wb_k}"] = nv_wlb
                                    if mb_sp is not None and mb_sp[1] + md <= _UB_MAX:
                                        cur_sp[dst] = (mb_sp[0], mb_sp[1] + md)
                                elif mb is not None and mb_ub is None and mi is not None and mi_ub is not None and md >= 0:
                                    mb_c_m = const_in[idx].get(mb)
                                    if not is_32 and md == 0 and mb_c_m is not None and mb_c_m >= 0xFFFFFFC0 and mi_lb is not None:
                                        k_ml = (mb_c_m + 64).bit_length() - 1
                                        d_ml = (1 << k_ml) - mb_c_m
                                        if 32 <= k_ml <= 44 and 1 <= d_ml <= 64 and mi_lb * ms >= d_ml and mi_ub * ms >= d_ml and (mi_ub * ms - d_ml) <= _UB_MAX:
                                            cur_ub[f"{dst}:{k_ml}"] = mi_ub * ms - d_ml
                                            if mi_lb * ms > d_ml:
                                                cur_lb[f"{dst}:{k_ml}"] = mi_lb * ms - d_ml
                                    sp_v = mi_ub * ms + md
                                    if mb_sp is not None:
                                        if mb_sp[1] + sp_v <= _UB_MAX:
                                            cur_sp[dst] = (mb_sp[0], mb_sp[1] + sp_v)
                                    else:
                                        bo = cur_o.get(mb)
                                        if bo is not None and bool(bo) and sp_v <= _UB_MAX:
                                            cur_sp[dst] = (bo, sp_v)
                                elif mb is not None and mb_sp is not None and mi is None and md >= 0:
                                    if mb_sp[1] + md <= _UB_MAX:
                                        cur_sp[dst] = (mb_sp[0], mb_sp[1] + md)
                                elif mi is not None and ms == 1 and mi_ub is None and mb is not None and mb_ub is not None and md >= 0:
                                    sp_v = mb_ub + md
                                    bo = cur_o.get(mi)
                                    if bo is not None and bool(bo) and sp_v <= _UB_MAX:
                                        cur_sp[dst] = (bo, sp_v)
                                elif mb is None and mi is not None and mi_ub is None and ms in (1, 2, 4, 8) and md >= 0:
                                    sh_l = {1: 0, 2: 1, 4: 2, 8: 3}[ms]
                                    mi_wmap = old_dst_ub_w if mi == dst else {
                                        int(kk[len(mi) + 1:]): vv
                                        for kk, vv in cur_ub.items()
                                        if kk.startswith(f"{mi}:")
                                    }
                                    mi_lwmap = old_dst_lb_w if mi == dst else {
                                        int(kk[len(mi) + 1:]): vv
                                        for kk, vv in cur_lb.items()
                                        if kk.startswith(f"{mi}:")
                                    }
                                    for wb_k, wb_v in mi_wmap.items():
                                        nw = wb_k + sh_l
                                        nv = wb_v * ms + md
                                        if nw <= 24 and 0 <= nv < (1 << nw):
                                            cur_ub[f"{dst}:{nw}"] = nv
                                            nv_wlb = mi_lwmap.get(wb_k, 0) * ms + md
                                            if nv_wlb > 0:
                                                cur_lb[f"{dst}:{nw}"] = nv_wlb
                                elif mi is None and mb is not None and mb_ub is None and md >= 0:
                                    mb_wmap = old_dst_ub_w if mb == dst else {
                                        int(kk[len(mb) + 1:]): vv
                                        for kk, vv in cur_ub.items()
                                        if kk.startswith(f"{mb}:")
                                    }
                                    mb_lwmap = old_dst_lb_w if mb == dst else {
                                        int(kk[len(mb) + 1:]): vv
                                        for kk, vv in cur_lb.items()
                                        if kk.startswith(f"{mb}:")
                                    }
                                    for wb_k, wb_v in mb_wmap.items():
                                        nv = wb_v + md
                                        if wb_k <= 24 and 0 <= nv < (1 << wb_k):
                                            cur_ub[f"{dst}:{wb_k}"] = nv
                                            nv_wlb = mb_lwmap.get(wb_k, 0) + md
                                            if nv_wlb > 0:
                                                cur_lb[f"{dst}:{wb_k}"] = nv_wlb
                                elif mi is None and mb is not None and mb_ub is None and -64 <= md < 0:
                                    mb_wmap = old_dst_ub_w if mb == dst else {
                                        int(kk[len(mb) + 1:]): vv
                                        for kk, vv in cur_ub.items()
                                        if kk.startswith(f"{mb}:")
                                    }
                                    mb_lwmap = old_dst_lb_w if mb == dst else {
                                        int(kk[len(mb) + 1:]): vv
                                        for kk, vv in cur_lb.items()
                                        if kk.startswith(f"{mb}:")
                                    }
                                    for wb_k, wb_v in mb_wmap.items():
                                        wb_lb = mb_lwmap.get(wb_k, 0)
                                        if wb_lb >= -md and wb_v >= -md:
                                            cur_ub[f"{dst}:{wb_k}"] = wb_v + md
                                            if wb_lb + md > 0:
                                                cur_lb[f"{dst}:{wb_k}"] = wb_lb + md
                                        elif wb_k == 16 and mb != dst and wb_v >= -md:
                                            cur_cub[f"{dst}:16"] = (f"{mb}:16", -md, wb_v + md)
                            else:
                                cur_o[dst] = None
                            if not set_rel:
                                _diff_kill(cur_d64, dn)
                                _diff_kill(cur_d32, dn)
                        elif ml in ("add", "addq", "addl", "addw") and len(parts) == 2:
                            sr = _norm_x86_gpr(parts[0])
                            si = _parse_x86_imm(parts[0])
                            dst_bits_add = _x86_op_bitwidth(ml, parts[-1])
                            if dst_bits_add == 16:
                                _diff_kill(cur_d64, dn)
                                _diff_kill(cur_d32, dn)
                                if si is not None:
                                    si_s16 = ((si & 0xFFFF) ^ 0x8000) - 0x8000
                                    u16_a = old_dst_ub16 if old_dst_ub16 is not None else (
                                        old_dst_ub if (old_dst_ub is not None and old_dst_ub <= 0xFFFF) else None
                                    )
                                    l16_a = old_dst_lb16 if old_dst_lb16 is not None else (
                                        old_dst_lb if (old_dst_ub is not None and old_dst_ub <= 0xFFFF and old_dst_lb is not None) else 0
                                    )
                                    if u16_a is not None:
                                        if si_s16 >= 0 and u16_a + si_s16 <= 0xFFFF:
                                            cur_ub[f"{dst}:16"] = u16_a + si_s16
                                            if l16_a + si_s16 > 0:
                                                cur_lb[f"{dst}:16"] = l16_a + si_s16
                                        elif -64 <= si_s16 < 0 and l16_a >= -si_s16 and u16_a + si_s16 >= 0:
                                            cur_ub[f"{dst}:16"] = u16_a + si_s16
                                            if l16_a + si_s16 > 0:
                                                cur_lb[f"{dst}:16"] = l16_a + si_s16
                                else:
                                    cur_o[dst] = None
                            else:
                                delta = si if si is not None else (const_in[idx].get(sr) if sr is not None else None)
                                if delta is not None:
                                    if not is_32:
                                        _diff_shift(cur_d64, dn, delta, False)
                                    else:
                                        _diff_kill(cur_d64, dn)
                                    _diff_shift(cur_d32, dn, delta, True)
                                elif sr is not None and const_in[idx].get(dst) is not None:
                                    dc_v = const_in[idx][dst]
                                    assert dc_v is not None
                                    if not is_32:
                                        _diff_set_rel(cur_d64, dn, ("r", sr), dc_v, False)
                                    else:
                                        _diff_kill(cur_d64, dn)
                                    _diff_set_rel(cur_d32, dn, ("r", sr), dc_v, True)
                                else:
                                    _diff_kill(cur_d64, dn)
                                    _diff_kill(cur_d32, dn)
                                old_dst_o = cur_o.get(dst)
                                if sr is not None:
                                    cur_o[dst] = _orig_union(old_dst_o, cur_o.get(sr))
                                    sr_ub = old_dst_ub if sr == dst else cur_ub.get(sr)
                                    sr_lb = old_dst_lb if sr == dst else cur_lb.get(sr)
                                    sr_mu_a = old_dst_mu if sr == dst else cur_mu.get(sr, 1)
                                    m_add_r = min(old_dst_mu, sr_mu_a)
                                    if m_add_r >= 2:
                                        cur_mu[dst] = m_add_r
                                    if old_dst_ub is not None and sr_ub is not None:
                                        if old_dst_ub + sr_ub <= _UB_MAX:
                                            cur_ub[dst] = old_dst_ub + sr_ub
                                            nlb_a = (old_dst_lb or 0) + (sr_lb or 0)
                                            if nlb_a > 0:
                                                cur_lb[dst] = min(_UB_MAX, nlb_a)
                                    elif old_dst_ub is not None and sr_ub is None:
                                        sr_c_m1 = const_in[idx].get(sr)
                                        if not is_32 and sr_c_m1 is not None and sr_c_m1 >= 0xFFFFFFC0 and old_dst_lb is not None:
                                            k_m1 = (sr_c_m1 + 64).bit_length() - 1
                                            d_m1 = (1 << k_m1) - sr_c_m1
                                            if 32 <= k_m1 <= 44 and 1 <= d_m1 <= 64 and old_dst_lb >= d_m1 and old_dst_ub >= d_m1:
                                                cur_ub[f"{dst}:{k_m1}"] = old_dst_ub - d_m1
                                                if old_dst_lb > d_m1:
                                                    cur_lb[f"{dst}:{k_m1}"] = old_dst_lb - d_m1
                                        sr_sp = cur_sp.get(sr)
                                        if sr_sp is not None and sr_sp[1] + old_dst_ub <= _UB_MAX:
                                            cur_sp[dst] = (sr_sp[0], sr_sp[1] + old_dst_ub)
                                        else:
                                            bo = cur_o.get(sr)
                                            if bo is not None and bool(bo):
                                                cur_sp[dst] = (bo, old_dst_ub)
                                    elif old_dst_ub is None and sr_ub is not None:
                                        dst_c_m1 = const_in[idx].get(dst)
                                        if not is_32 and dst_c_m1 is not None and dst_c_m1 >= 0xFFFFFFC0 and sr_lb is not None:
                                            k_m1 = (dst_c_m1 + 64).bit_length() - 1
                                            d_m1 = (1 << k_m1) - dst_c_m1
                                            if 32 <= k_m1 <= 44 and 1 <= d_m1 <= 64 and sr_lb >= d_m1 and sr_ub >= d_m1:
                                                cur_ub[f"{dst}:{k_m1}"] = sr_ub - d_m1
                                                if sr_lb > d_m1:
                                                    cur_lb[f"{dst}:{k_m1}"] = sr_lb - d_m1
                                        if old_dst_sp is not None and old_dst_sp[1] + sr_ub <= _UB_MAX:
                                            cur_sp[dst] = (old_dst_sp[0], old_dst_sp[1] + sr_ub)
                                        elif old_dst_o is not None and bool(old_dst_o):
                                            cur_sp[dst] = (old_dst_o, sr_ub)
                                elif si is not None:
                                    si_s = _to_s32(si) if is_32 else _to_s64(si)
                                    m_add_i = min(old_dst_mu, _pow2_div(si_s)) if si_s != 0 else old_dst_mu
                                    if m_add_i >= 2:
                                        cur_mu[dst] = m_add_i
                                    if old_dst_ub is not None:
                                        if si_s >= 0 and old_dst_ub + si_s <= _UB_MAX:
                                            cur_ub[dst] = old_dst_ub + si_s
                                            nlb_i = (old_dst_lb or 0) + si_s
                                            if nlb_i > 0:
                                                cur_lb[dst] = min(_UB_MAX, nlb_i)
                                        elif -64 <= si_s < 0 and old_dst_ub + si_s >= 0:
                                            if old_dst_lb is not None and old_dst_lb >= -si_s:
                                                cur_ub[dst] = old_dst_ub + si_s
                                                if old_dst_lb + si_s > 0:
                                                    cur_lb[dst] = old_dst_lb + si_s
                                            else:
                                                eq_a = _find_eq_gpr(dst, is_32 or old_dst_ub <= 0xFFFFFFFF)
                                                if eq_a is not None:
                                                    cur_cub[dst] = (eq_a, -si_s, old_dst_ub + si_s)
                                                elif old_dst_msrc is not None and old_dst_msrc[0] != dst and -si_s <= old_dst_msrc[1]:
                                                    cur_cub[dst] = (old_dst_msrc[0], old_dst_msrc[1], old_dst_ub + si_s)
                                    elif old_dst_sp is not None:
                                        if si_s >= 0 and old_dst_sp[1] + si_s <= _UB_MAX:
                                            cur_sp[dst] = (old_dst_sp[0], old_dst_sp[1] + si_s)
                                        elif -4096 <= si_s < 0:
                                            cur_sp[dst] = old_dst_sp
                                    for wb_k, wb_v in old_dst_ub_w.items():
                                        wb_lb = old_dst_lb_w.get(wb_k, 0)
                                        if si_s >= 0 and wb_v + si_s < (1 << wb_k):
                                            cur_ub[f"{dst}:{wb_k}"] = wb_v + si_s
                                            if wb_lb + si_s > 0:
                                                cur_lb[f"{dst}:{wb_k}"] = wb_lb + si_s
                                        elif -64 <= si_s < 0 and wb_lb >= -si_s and wb_v + si_s >= 0:
                                            cur_ub[f"{dst}:{wb_k}"] = wb_v + si_s
                                            if wb_lb + si_s > 0:
                                                cur_lb[f"{dst}:{wb_k}"] = wb_lb + si_s
                                    if old_dst_cub is not None and si_s >= 0 and old_dst_cub[0] != dst and not old_dst_cub[0].startswith(f"{dst}:") and old_dst_cub[2] + si_s <= _UB_MAX:
                                        cur_cub[dst] = (old_dst_cub[0], old_dst_cub[1], old_dst_cub[2] + si_s)
                                else:
                                    cur_o[dst] = None
                        elif ml in ("sub", "subq", "subl", "subw") and len(parts) == 2:
                            sr = _norm_x86_gpr(parts[0])
                            si = _parse_x86_imm(parts[0])
                            dst_bits_sub = _x86_op_bitwidth(ml, parts[-1])
                            if dst_bits_sub == 16:
                                _diff_kill(cur_d64, dn)
                                _diff_kill(cur_d32, dn)
                                if si is not None:
                                    si_s16 = ((si & 0xFFFF) ^ 0x8000) - 0x8000
                                    u16_s = old_dst_ub16 if old_dst_ub16 is not None else (
                                        old_dst_ub if (old_dst_ub is not None and old_dst_ub <= 0xFFFF) else None
                                    )
                                    l16_s = old_dst_lb16 if old_dst_lb16 is not None else (
                                        old_dst_lb if (old_dst_ub is not None and old_dst_ub <= 0xFFFF and old_dst_lb is not None) else 0
                                    )
                                    if u16_s is not None and 0 <= si_s16 <= 64 and l16_s >= si_s16 and u16_s >= si_s16:
                                        cur_ub[f"{dst}:16"] = u16_s - si_s16
                                        if l16_s - si_s16 > 0:
                                            cur_lb[f"{dst}:16"] = l16_s - si_s16
                                else:
                                    cur_o[dst] = None
                            elif sr == dst:
                                _diff_kill(cur_d64, dn)
                                _diff_kill(cur_d32, dn)
                                cur_o[dst] = frozenset()
                                cur_ub[dst] = 0
                                cur_mu[dst] = 256
                            else:
                                delta = si if si is not None else (const_in[idx].get(sr) if sr is not None else None)
                                known_diff = (
                                    sr is not None
                                    and (
                                        (_diff_get(cur_d64, dn, ("r", sr), False) is not None and not is_32)
                                        or _diff_get(cur_d32, dn, ("r", sr), True) is not None
                                    )
                                )
                                if delta is not None:
                                    if not is_32:
                                        _diff_shift(cur_d64, dn, -delta, False)
                                    else:
                                        _diff_kill(cur_d64, dn)
                                    _diff_shift(cur_d32, dn, -delta, True)
                                else:
                                    _diff_kill(cur_d64, dn)
                                    _diff_kill(cur_d32, dn)
                                if known_diff:
                                    cur_o[dst] = frozenset()
                                elif sr is not None:
                                    o_d = cur_o.get(dst)
                                    o_s = cur_o.get(sr)
                                    if o_d is None or o_s is None:
                                        cur_o[dst] = None
                                    elif o_s:
                                        if not o_d and const_in[idx].get(dst) != 0:
                                            cur_o[dst] = None
                                        else:
                                            sym_d = o_d ^ o_s
                                            cur_o[dst] = sym_d if sym_d else None
                                    else:
                                        cur_o[dst] = o_d
                                    m_sub_r = min(old_dst_mu, cur_mu.get(sr, 1))
                                    if m_sub_r >= 2:
                                        cur_mu[dst] = m_sub_r
                                elif si is None:
                                    cur_o[dst] = None
                                else:
                                    si_s = _to_s32(si) if is_32 else _to_s64(si)
                                    m_sub_i = min(old_dst_mu, _pow2_div(si_s)) if si_s != 0 else old_dst_mu
                                    if m_sub_i >= 2:
                                        cur_mu[dst] = m_sub_i
                                    if old_dst_ub is not None and 0 <= si_s <= 64 and old_dst_ub >= si_s:
                                        if old_dst_lb is not None and old_dst_lb >= si_s:
                                            cur_ub[dst] = old_dst_ub - si_s
                                            if old_dst_lb - si_s > 0:
                                                cur_lb[dst] = old_dst_lb - si_s
                                        elif si_s > 0:
                                            eq_s = _find_eq_gpr(dst, is_32 or old_dst_ub <= 0xFFFFFFFF)
                                            if eq_s is not None:
                                                cur_cub[dst] = (eq_s, si_s, old_dst_ub - si_s)
                                            elif old_dst_msrc is not None and old_dst_msrc[0] != dst and si_s <= old_dst_msrc[1]:
                                                cur_cub[dst] = (old_dst_msrc[0], old_dst_msrc[1], old_dst_ub - si_s)
                                    for wb_k, wb_v in old_dst_ub_w.items():
                                        wb_lb = old_dst_lb_w.get(wb_k, 0)
                                        if 0 <= si_s <= 64 and wb_lb >= si_s and wb_v >= si_s:
                                            cur_ub[f"{dst}:{wb_k}"] = wb_v - si_s
                                            if wb_lb - si_s > 0:
                                                cur_lb[f"{dst}:{wb_k}"] = wb_lb - si_s
                                    if old_dst_sp is not None and 0 <= si_s <= 4096:
                                        cur_sp[dst] = old_dst_sp
                        elif ml in ("inc", "incq", "incl", "incw", "dec", "decq", "decl", "decw"):
                            delta = 1 if ml.startswith("inc") else -1
                            dst_bits_id = _x86_op_bitwidth(ml, parts[-1] if parts else "")
                            if dst_bits_id == 16:
                                _diff_kill(cur_d64, dn)
                                _diff_kill(cur_d32, dn)
                                u16_i = old_dst_ub16 if old_dst_ub16 is not None else (
                                    old_dst_ub if (old_dst_ub is not None and old_dst_ub <= 0xFFFF) else None
                                )
                                l16_i = old_dst_lb16 if old_dst_lb16 is not None else (
                                    old_dst_lb if (old_dst_ub is not None and old_dst_ub <= 0xFFFF and old_dst_lb is not None) else 0
                                )
                                if u16_i is not None:
                                    if delta == 1 and u16_i + 1 <= 0xFFFF:
                                        cur_ub[f"{dst}:16"] = u16_i + 1
                                        cur_lb[f"{dst}:16"] = l16_i + 1
                                    elif delta == -1 and l16_i >= 1 and u16_i >= 1:
                                        cur_ub[f"{dst}:16"] = u16_i - 1
                                        if l16_i > 1:
                                            cur_lb[f"{dst}:16"] = l16_i - 1
                            else:
                                eq_id = _find_eq_gpr(dst, is_32 or (old_dst_ub is not None and old_dst_ub <= 0xFFFFFFFF)) if delta == -1 else None
                                if not is_32:
                                    _diff_shift(cur_d64, dn, delta, False)
                                else:
                                    _diff_kill(cur_d64, dn)
                                _diff_shift(cur_d32, dn, delta, True)
                                if old_dst_ub is not None:
                                    if delta == 1 and old_dst_ub + 1 <= _UB_MAX:
                                        cur_ub[dst] = old_dst_ub + 1
                                        cur_lb[dst] = min(_UB_MAX, (old_dst_lb or 0) + 1)
                                    elif delta == -1 and old_dst_ub >= 1:
                                        if old_dst_lb is not None and old_dst_lb >= 1:
                                            cur_ub[dst] = old_dst_ub - 1
                                            if old_dst_lb > 1:
                                                cur_lb[dst] = old_dst_lb - 1
                                        elif eq_id is not None:
                                            cur_cub[dst] = (eq_id, 1, old_dst_ub - 1)
                                        elif old_dst_msrc is not None and old_dst_msrc[0] != dst and 1 <= old_dst_msrc[1]:
                                            cur_cub[dst] = (old_dst_msrc[0], old_dst_msrc[1], old_dst_ub - 1)
                                for wb_k, wb_v in old_dst_ub_w.items():
                                    wb_lb = old_dst_lb_w.get(wb_k, 0)
                                    if delta == 1 and wb_v + 1 < (1 << wb_k):
                                        cur_ub[f"{dst}:{wb_k}"] = wb_v + 1
                                        cur_lb[f"{dst}:{wb_k}"] = wb_lb + 1
                                    elif delta == -1 and wb_lb >= 1 and wb_v >= 1:
                                        cur_ub[f"{dst}:{wb_k}"] = wb_v - 1
                                        if wb_lb > 1:
                                            cur_lb[f"{dst}:{wb_k}"] = wb_lb - 1
                                if old_dst_cub is not None and delta == 1 and old_dst_cub[0] != dst and not old_dst_cub[0].startswith(f"{dst}:") and old_dst_cub[2] + 1 <= _UB_MAX:
                                    cur_cub[dst] = (old_dst_cub[0], old_dst_cub[1], old_dst_cub[2] + 1)
                        elif ml in ("xor", "xorl", "xorq") and len(parts) == 2 and _norm_x86_gpr(parts[0]) == dst:
                            _diff_kill(cur_d64, dn)
                            _diff_kill(cur_d32, dn)
                            cur_o[dst] = frozenset()
                            cur_ub[dst] = 0
                            cur_mu[dst] = 256
                        elif ml in ("shl", "shlq", "shll", "shlw", "sal", "salq", "sall", "shr", "shrq", "shrl", "shrw", "shrb", "sar", "sarq", "sarl", "sarw", "sarb"):
                            _diff_kill(cur_d64, dn)
                            _diff_kill(cur_d32, dn)
                            sh_imm = _parse_x86_imm(parts[0]) if len(parts) == 2 else 1
                            dst_bits = _x86_op_bitwidth(ml, parts[-1] if parts else "")
                            if ml.startswith(("shr", "sar")):
                                is_sar = ml.startswith("sar")
                                if sh_imm is None:
                                    cur_o[dst] = None
                                else:
                                    if sh_imm >= 16:
                                        cur_o[dst] = None
                                    if dst_bits == 8:
                                        if sh_imm < 8:
                                            b8 = old_dst_ub if (old_dst_ub is not None and old_dst_ub <= 0xFF) else 0xFF
                                            nb: Optional[int] = (b8 >> sh_imm) if (not is_sar or b8 <= 0x7F) else 0xFF
                                        else:
                                            nb = None
                                    elif dst_bits == 16:
                                        if sh_imm < 16:
                                            b16 = old_dst_ub16 if old_dst_ub16 is not None else (
                                                old_dst_ub if (old_dst_ub is not None and old_dst_ub <= 0xFFFF) else 0xFFFF
                                            )
                                            nb = (b16 >> sh_imm) if (not is_sar or b16 <= 0x7FFF) else 0xFFFF
                                            if not is_sar or b16 <= 0x7FFF:
                                                l16_sh = old_dst_lb16 if old_dst_lb16 is not None else (
                                                    old_dst_lb if (old_dst_ub is not None and old_dst_ub <= 0xFFFF) else None
                                                )
                                                if l16_sh is not None and (l16_sh >> sh_imm) > 0:
                                                    cur_lb[f"{dst}:16"] = l16_sh >> sh_imm
                                        else:
                                            nb = None
                                    elif old_dst_ub is not None:
                                        nb = old_dst_ub >> sh_imm
                                        if (not is_sar or old_dst_ub <= 0x7FFFFFFF) and old_dst_lb is not None and (old_dst_lb >> sh_imm) > 0:
                                            cur_lb[dst] = old_dst_lb >> sh_imm
                                    elif is_32 and not is_sar and sh_imm < 32:
                                        nb = 0xFFFFFFFF >> sh_imm
                                        if old_dst_lb is not None and (old_dst_lb >> sh_imm) > 0:
                                            cur_lb[dst] = old_dst_lb >> sh_imm
                                    else:
                                        nb = None
                                        if not is_sar and old_dst_lb is not None and (old_dst_lb >> sh_imm) > 0:
                                            cur_lb[dst] = old_dst_lb >> sh_imm
                                    if dst_bits != 8 and dst_bits != 16 and not is_sar and old_dst_ub_w:
                                        max_k_sh = 32 if is_32 else 64
                                        for wb_k, wb_v in old_dst_ub_w.items():
                                            if wb_k <= max_k_sh and wb_k > sh_imm:
                                                nw_sh = wb_k - sh_imm
                                                nv_sh = wb_v >> sh_imm
                                                wlb_sh = old_dst_lb_w.get(wb_k, 0) >> sh_imm
                                                if is_32 and wb_k == 32:
                                                    if nb is None or nv_sh < nb:
                                                        nb = nv_sh
                                                    if wlb_sh > 0:
                                                        cur_lb[dst] = max(cur_lb.get(dst, 0), wlb_sh)
                                                else:
                                                    cur_ub[f"{dst}:{nw_sh}"] = nv_sh
                                                    if wlb_sh > 0:
                                                        cur_lb[f"{dst}:{nw_sh}"] = wlb_sh
                                    if dst_bits != 8 and dst_bits != 16 and not is_sar and old_dst_cub is not None and old_dst_cub[0] != dst and not old_dst_cub[0].startswith(f"{dst}:"):
                                        cur_cub[dst] = (old_dst_cub[0], old_dst_cub[1], old_dst_cub[2] >> sh_imm)
                                    if dst_bits != 8 and dst_bits != 16 and (old_dst_mu >> sh_imm) >= 2:
                                        cur_mu[dst] = old_dst_mu >> sh_imm
                                    if nb is not None and nb <= 16:
                                        cur_o[dst] = None
                                    if nb is not None and nb <= _UB_MAX:
                                        if dst_bits == 16:
                                            cur_ub[f"{dst}:16"] = nb
                                            if old_dst_ub is not None and old_dst_ub <= 0xFFFF:
                                                cur_ub[dst] = nb
                                                if f"{dst}:16" in cur_lb:
                                                    cur_lb[dst] = cur_lb[f"{dst}:16"]
                                        elif dst_bits == 8:
                                            if old_dst_ub is not None and old_dst_ub <= 0xFF:
                                                cur_ub[dst] = nb
                                        else:
                                            cur_ub[dst] = nb
                            elif sh_imm is not None and 1 <= sh_imm <= 24:
                                if dst_bits != 8 and dst_bits != 16:
                                    cur_mu[dst] = min(256, old_dst_mu << sh_imm)
                                if dst_bits == 16:
                                    b16 = old_dst_ub16 if old_dst_ub16 is not None else (
                                        old_dst_ub if (old_dst_ub is not None and old_dst_ub <= 0xFFFF) else None
                                    )
                                    l16_sl = old_dst_lb16 if old_dst_lb16 is not None else (
                                        old_dst_lb if (old_dst_ub is not None and old_dst_ub <= 0xFFFF) else None
                                    )
                                    if b16 is not None and (b16 << sh_imm) <= 0xFFFF:
                                        cur_ub[f"{dst}:16"] = b16 << sh_imm
                                        if l16_sl is not None and (l16_sl << sh_imm) > 0:
                                            cur_lb[f"{dst}:16"] = l16_sl << sh_imm
                                        if old_dst_ub is not None and old_dst_ub <= 0xFFFF:
                                            cur_ub[dst] = b16 << sh_imm
                                            if l16_sl is not None and (l16_sl << sh_imm) > 0:
                                                cur_lb[dst] = l16_sl << sh_imm
                                elif old_dst_ub is not None and (old_dst_ub << sh_imm) <= _UB_MAX:
                                    cur_ub[dst] = old_dst_ub << sh_imm
                                    if old_dst_lb is not None and (old_dst_lb << sh_imm) > 0:
                                        cur_lb[dst] = min(_UB_MAX, old_dst_lb << sh_imm)
                                elif old_dst_ub_w:
                                    for wb_k, wb_v in old_dst_ub_w.items():
                                        nw = wb_k + sh_imm
                                        nv = wb_v << sh_imm
                                        wlb_sl = old_dst_lb_w.get(wb_k, 0)
                                        if is_32 and nw == 32 and nv <= _UB_MAX:
                                            cur_ub[dst] = min(cur_ub[dst], nv) if dst in cur_ub else nv
                                            if wlb_sl > 0:
                                                cur_lb[dst] = max(cur_lb.get(dst, 0), min(_UB_MAX, wlb_sl << sh_imm))
                                        elif nw <= (31 if is_32 else 44) and nv < (1 << nw):
                                            cur_ub[f"{dst}:{nw}"] = nv
                                            if wlb_sl > 0:
                                                cur_lb[f"{dst}:{nw}"] = wlb_sl << sh_imm
                                if dst_bits != 8 and dst_bits != 16 and old_dst_cub is not None and old_dst_cub[0] != dst and not old_dst_cub[0].startswith(f"{dst}:") and (old_dst_cub[2] << sh_imm) <= _UB_MAX:
                                    cur_cub[dst] = (old_dst_cub[0], old_dst_cub[1], old_dst_cub[2] << sh_imm)
                            elif len(parts) == 2 and sh_imm is None:
                                cur_o[dst] = None
                        elif ml in ("and", "andq", "andl", "andw", "andb") and len(parts) == 2:
                            eq_and = _find_eq_gpr(dst, is_32 or (old_dst_ub is not None and old_dst_ub <= 0xFFFFFFFF))
                            _diff_kill(cur_d64, dn)
                            _diff_kill(cur_d32, dn)
                            si = _parse_x86_imm(parts[0])
                            dst_bits_and = _x86_op_bitwidth(ml, parts[-1] if parts else "")
                            if si is not None:
                                si_s = _to_s32(si) if is_32 else _to_s64(si)
                                if 0 <= si_s <= 1024:
                                    cur_o[dst] = None
                                if si_s >= 0:
                                    eff_and_ub = old_dst_ub
                                    eff_and_lb = old_dst_lb if (old_dst_ub is not None and old_dst_lb is not None) else 0
                                    for wb_k, wb_v in old_dst_ub_w.items():
                                        if si_s < (1 << wb_k):
                                            eff_and_ub = wb_v if eff_and_ub is None else min(eff_and_ub, wb_v)
                                            wlb_a = old_dst_lb_w.get(wb_k, 0)
                                            if wlb_a > eff_and_lb:
                                                eff_and_lb = wlb_a
                                    if si_s <= _UB_MAX or (eff_and_ub is not None and min(eff_and_ub, si_s) <= _UB_MAX):
                                        if dst_bits_and != 8 and dst_bits_and != 16:
                                            m_and_p = _pow2_div(si_s) if si_s > 0 else 256
                                            m_keep = old_dst_mu if (si_s & (old_dst_mu - 1)) == 0 else 1
                                            m_new_a = max(m_keep, m_and_p)
                                            if m_new_a >= 2:
                                                cur_mu[dst] = m_new_a
                                        and_nv = min(eff_and_ub, si_s) if eff_and_ub is not None else si_s
                                        if and_nv <= 16:
                                            cur_o[dst] = None
                                        if dst_bits_and == 16:
                                            cur_ub[f"{dst}:16"] = min(and_nv, 0xFFFF)
                                            if old_dst_ub is not None and old_dst_ub <= 0xFFFF:
                                                cur_ub[dst] = min(and_nv, 0xFFFF)
                                        elif dst_bits_and != 8 or (old_dst_ub is not None and old_dst_ub <= 0xFF):
                                            cur_ub[dst] = and_nv
                                        if si_s > 0 and eff_and_ub is not None:
                                            m_low = si_s & -si_s
                                            hi_mask = si_s | (m_low - 1)
                                            if ((hi_mask + 1) & hi_mask) == 0 and eff_and_ub <= hi_mask:
                                                if dst_bits_and != 8 and dst_bits_and != 16 and eq_and is not None and m_low <= _UB_MAX:
                                                    cur_msrc[dst] = (eq_and, m_low)
                                                if eff_and_lb > 0:
                                                    nlb_and = eff_and_lb & ~(m_low - 1)
                                                    if nlb_and > 0:
                                                        if dst_bits_and == 16:
                                                            cur_lb[f"{dst}:16"] = min(nlb_and, 0xFFFF)
                                                            if old_dst_ub is not None and old_dst_ub <= 0xFFFF:
                                                                cur_lb[dst] = min(nlb_and, 0xFFFF)
                                                        elif dst_bits_and != 8:
                                                            cur_lb[dst] = nlb_and
                                elif si_s < 0:
                                    m_neg = -si_s
                                    is_p2_neg = m_neg > 0 and (m_neg & (m_neg - 1)) == 0
                                    if is_p2_neg and dst_bits_and != 8 and dst_bits_and != 16:
                                        cur_mu[dst] = max(old_dst_mu, min(256, m_neg))
                                        if eq_and is not None and m_neg <= _UB_MAX:
                                            cur_msrc[dst] = (eq_and, m_neg)
                                    if old_dst_ub is not None:
                                        if is_p2_neg:
                                            cur_ub[dst] = old_dst_ub & ~(m_neg - 1)
                                            if old_dst_lb is not None:
                                                nlb_n = old_dst_lb & ~(m_neg - 1)
                                                if nlb_n > 0:
                                                    cur_lb[dst] = nlb_n
                                        else:
                                            cur_ub[dst] = old_dst_ub
                                    elif old_dst_ub_w:
                                        for wb_k, wb_v in old_dst_ub_w.items():
                                            if dst_bits_and == 16 and wb_k != 16:
                                                continue
                                            if is_32 and dst_bits_and == 32 and wb_k == 32 and wb_v <= _UB_MAX:
                                                nv32 = (wb_v & ~(m_neg - 1)) if is_p2_neg else wb_v
                                                cur_ub[dst] = nv32
                                                if nv32 <= 16:
                                                    cur_o[dst] = None
                                                wlb_n32 = old_dst_lb_w.get(wb_k, 0)
                                                if is_p2_neg:
                                                    wlb_n32 &= ~(m_neg - 1)
                                                if wlb_n32 > 0:
                                                    cur_lb[dst] = wlb_n32
                                                continue
                                            if is_p2_neg and m_neg < (1 << wb_k):
                                                cur_ub[f"{dst}:{wb_k}"] = wb_v & ~(m_neg - 1)
                                                wlb_n = old_dst_lb_w.get(wb_k, 0) & ~(m_neg - 1)
                                                if wlb_n > 0:
                                                    cur_lb[f"{dst}:{wb_k}"] = wlb_n
                                            else:
                                                cur_ub[f"{dst}:{wb_k}"] = wb_v
                                if dst_bits_and != 8 and dst_bits_and != 16 and old_dst_cub is not None and old_dst_cub[0] != dst and not old_dst_cub[0].startswith(f"{dst}:"):
                                    if si_s >= 0:
                                        nv_c = min(old_dst_cub[2], si_s)
                                        if nv_c <= _UB_MAX:
                                            cur_cub[dst] = (old_dst_cub[0], old_dst_cub[1], nv_c)
                                    elif si_s < 0:
                                        m_neg_c = -si_s
                                        if m_neg_c > 0 and (m_neg_c & (m_neg_c - 1)) == 0:
                                            cur_cub[dst] = (old_dst_cub[0], old_dst_cub[1], old_dst_cub[2] & ~(m_neg_c - 1))
                                        else:
                                            cur_cub[dst] = old_dst_cub
                            else:
                                cur_o[dst] = None
                        elif ml in ("imul", "imulq", "imull"):
                            _diff_kill(cur_d64, dn)
                            _diff_kill(cur_d32, dn)
                            if len(parts) == 3:
                                si_m = _parse_x86_imm(parts[0])
                                sr = _norm_x86_gpr(parts[1])
                                if si_m is not None and abs(_to_s64(si_m)) > 65536:
                                    cur_o[dst] = None
                                else:
                                    cur_o[dst] = cur_o.get(sr) if sr is not None else None
                                    if si_m is not None and 0 <= si_m <= 4096 and sr is not None:
                                        sr_ub = old_dst_ub if sr == dst else cur_ub.get(sr)
                                        sr_lb = old_dst_lb if sr == dst else cur_lb.get(sr)
                                        sr_mu_m = old_dst_mu if sr == dst else cur_mu.get(sr, 1)
                                        m_im = min(256, sr_mu_m * _pow2_div(si_m))
                                        if m_im >= 2:
                                            cur_mu[dst] = m_im
                                        if sr_ub is not None and sr_ub * si_m <= _UB_MAX:
                                            cur_ub[dst] = sr_ub * si_m
                                            if sr_lb is not None and sr_lb * si_m > 0:
                                                cur_lb[dst] = min(_UB_MAX, sr_lb * si_m)
                            elif len(parts) == 2:
                                sr = _norm_x86_gpr(parts[0])
                                si_m = _parse_x86_imm(parts[0])
                                if sr is not None:
                                    sr_c = const_in[idx].get(sr)
                                    dst_c = const_in[idx].get(dst)
                                    if (sr_c is not None and abs(_to_s64(sr_c)) > 65536) or (
                                        dst_c is not None and abs(_to_s64(dst_c)) > 65536
                                    ):
                                        cur_o[dst] = None
                                    else:
                                        cur_o[dst] = _orig_union(cur_o.get(dst), cur_o.get(sr))
                                elif si_m is None or abs(_to_s64(si_m)) > 65536:
                                    cur_o[dst] = None
                                elif 0 <= si_m <= 4096:
                                    m_im2 = min(256, old_dst_mu * _pow2_div(si_m))
                                    if m_im2 >= 2:
                                        cur_mu[dst] = m_im2
                                    if old_dst_ub is not None and old_dst_ub * si_m <= _UB_MAX:
                                        cur_ub[dst] = old_dst_ub * si_m
                                        if old_dst_lb is not None and old_dst_lb * si_m > 0:
                                            cur_lb[dst] = min(_UB_MAX, old_dst_lb * si_m)
                        elif ml in ("neg", "negq", "negl"):
                            _diff_kill(cur_d64, dn)
                            _diff_kill(cur_d32, dn)
                        elif ml in ("not", "notq", "notl"):
                            _diff_kill(cur_d64, dn)
                            _diff_kill(cur_d32, dn)
                            cur_o[dst] = None
                        elif ml.startswith("cmov") and len(parts) == 2:
                            _diff_kill(cur_d64, dn)
                            _diff_kill(cur_d32, dn)
                            sr = _norm_x86_gpr(parts[0])
                            cur_o[dst] = _orig_join(cur_o.get(dst), cur_o.get(sr)) if sr is not None else None
                            sr_ub = cur_ub.get(sr) if sr is not None else None
                            sr_lb = cur_lb.get(sr) if sr is not None else None
                            if sr is not None:
                                m_cm = min(old_dst_mu, cur_mu.get(sr, 1))
                                if m_cm >= 2:
                                    cur_mu[dst] = m_cm
                            if old_dst_ub is not None and sr_ub is not None:
                                cur_ub[dst] = max(old_dst_ub, sr_ub)
                                if cur_ub[dst] <= 16:
                                    cur_o[dst] = None
                            if old_dst_lb is not None and sr_lb is not None:
                                cur_lb[dst] = min(old_dst_lb, sr_lb)
                        else:
                            _diff_kill(cur_d64, dn)
                            _diff_kill(cur_d32, dn)
                            cur_o[dst] = None

                diff64_out[idx] = cur_d64
                diff32_out[idx] = cur_d32
                orig_out[idx] = cur_o
                orig_slots_out[idx] = cur_os
                ub_out[idx] = cur_ub
                ub_slots_out[idx] = cur_ubs
                lb_out[idx] = cur_lb
                lb_slots_out[idx] = cur_lbs
                mult_out[idx] = cur_mu
                mult_slots_out[idx] = cur_mus
                cub_out[idx] = cur_cub
                cub_slots_out[idx] = cur_cubs
                msrc_out[idx] = cur_msrc
                span_out[idx] = cur_sp
                span_slots_out[idx] = cur_sps
                if orig_first_out[idx] is None:
                    orig_first_out[idx] = dict(cur_o)
                    orig_first_slots_out[idx] = dict(cur_os)

                eq_info = eq_edge_info.get(idx)
                sb_list = small_bound_edge_info.get(idx)
                wr_list = wrapped_range_edge_info.get(idx)
                lb_list = lower_bound_edge_info.get(idx)
                nz_list = nz_edge_info.get(idx)
                for w in adj[idx]:
                    if not visited_fn[w]:
                        continue
                    e_d64 = cur_d64
                    e_d32 = cur_d32
                    e_o = cur_o
                    e_os = cur_os
                    e_ub = cur_ub
                    e_ubs = cur_ubs
                    e_lb = cur_lb
                    e_lbs = cur_lbs
                    e_mu = cur_mu
                    e_mus = cur_mus
                    e_cub = cur_cub
                    e_cubs = cur_cubs
                    e_sp = cur_sp
                    e_sps = cur_sps
                    if eq_info is not None and eq_info[0] == w:
                        _, en0, en1, ec32 = eq_info
                        if not ec32:
                            e_d64 = _diff_merge_eq(cur_d64, en0, en1, False)
                        e_d32 = _diff_merge_eq(cur_d32, en0, en1, True)
                    matched_sb = [(sn, sc32, sub_v) for sw, sn, sc32, sub_v in sb_list if sw == w] if sb_list is not None else []
                    matched_wr = [(sn, sc32, w_sp) for sw, sn, sc32, w_sp in wr_list if sw == w] if wr_list is not None else []
                    matched_lb = [(sn, sc32, slb_v) for sw, sn, sc32, slb_v in lb_list if sw == w] if lb_list is not None else []
                    matched_nz = [(sn, sc32) for sw, sn, sc32 in nz_list if sw == w] if nz_list is not None else []
                    clamped_nodes: Set[Tuple] = set()
                    if matched_sb or matched_wr or matched_lb or matched_nz:
                        e_lb = dict(cur_lb)
                        e_lbs = dict(cur_lbs)
                        def _apply_node_lb(nd: Tuple, lbv: int) -> None:
                            if lbv <= 0:
                                return
                            lbv = min(lbv, _UB_MAX)
                            if nd[0] == "r":
                                r_nm = nd[1]
                                prev_l = e_lb.get(r_nm, 0)
                                if lbv > prev_l:
                                    e_lb[r_nm] = lbv
                            elif nd[0] == "r16":
                                r_nm16 = f"{nd[1]}:16"
                                prev_l16 = e_lb.get(r_nm16, 0)
                                if lbv > prev_l16:
                                    e_lb[r_nm16] = min(lbv, 0xFFFF)
                                prev_lf = e_lb.get(nd[1], 0)
                                if lbv > prev_lf:
                                    e_lb[nd[1]] = min(lbv, 0xFFFF)
                            elif nd[0] == "s16":
                                sk16 = (nd[1], nd[2], 16)
                                prev_sl16 = e_lbs.get(sk16, 0)
                                if lbv > prev_sl16 and (len(e_lbs) < 64 or sk16 in e_lbs):
                                    e_lbs[sk16] = min(lbv, 0xFFFF)
                            else:
                                sk_nm = (nd[1], nd[2])
                                prev_sl = e_lbs.get(sk_nm, 0)
                                if lbv > prev_sl and (len(e_lbs) < 64 or sk_nm in e_lbs):
                                    e_lbs[sk_nm] = lbv
                    def _apply_node_ub(nd: Tuple, ubv: int) -> None:
                        if nd[0] == "r":
                            r_nm = nd[1]
                            prev_u = e_ub.get(r_nm)
                            nv = ubv if prev_u is None else min(prev_u, ubv)
                            e_ub[r_nm] = nv
                            if nv <= 16:
                                clamped_nodes.add(nd)
                        elif nd[0] == "r16":
                            r_nm = f"{nd[1]}:16"
                            prev_u = e_ub.get(r_nm)
                            nv = ubv if prev_u is None else min(prev_u, ubv)
                            e_ub[r_nm] = nv
                        elif nd[0] == "s16":
                            sk16 = (nd[1], nd[2], 16)
                            prev_u = e_ubs.get(sk16)
                            nv = ubv if prev_u is None else min(prev_u, ubv)
                            if len(e_ubs) < 64 or sk16 in e_ubs:
                                e_ubs[sk16] = nv
                        else:
                            sk_nm = (nd[1], nd[2])
                            prev_u = e_ubs.get(sk_nm)
                            nv = ubv if prev_u is None else min(prev_u, ubv)
                            if len(e_ubs) < 64 or sk_nm in e_ubs:
                                e_ubs[sk_nm] = nv
                            if nv <= 16:
                                clamped_nodes.add(nd)
                    if matched_sb or matched_wr:
                        e_ub = dict(cur_ub)
                        e_ubs = dict(cur_ubs)
                        for snode, sc32, sub_v in matched_sb:
                            _apply_node_ub(snode, sub_v)
                            dmap_sb = e_d32 if sc32 else e_d64
                            is_r16_sb = snode[0] == "r16"
                            cmp_sn = ("r", snode[1]) if is_r16_sb else snode
                            for (da, db), dv in dmap_sb.items():
                                other: Optional[Tuple] = None
                                d_s = 0
                                if db == cmp_sn:
                                    other = da
                                    d_s = _to_s32(dv) if sc32 else dv
                                elif da == cmp_sn:
                                    other = db
                                    d_s = _to_s32(-dv) if sc32 else -dv
                                if other is None or not (0 <= d_s <= (_UB_MAX - sub_v)):
                                    continue
                                if is_r16_sb:
                                    if other[0] == "r" and sub_v + d_s <= 0xFFFF:
                                        _apply_node_ub(("r16", other[1]), sub_v + d_s)
                                        if d_s > 0:
                                            _apply_node_lb(("r16", other[1]), d_s)
                                    elif other[0] in ("s", "s16") and d_s == 0:
                                        _apply_node_ub(("s16", other[1], other[2]), sub_v)
                                else:
                                    if other[0] == "s16":
                                        if d_s == 0 and sub_v <= 0xFFFF:
                                            _apply_node_ub(other, sub_v)
                                    else:
                                        _apply_node_ub(other, sub_v + d_s)
                                        if d_s > 0:
                                            _apply_node_lb(other, d_s)
                        for snode, sc32, w_sp in matched_wr:
                            dmap_wr = e_d32 if sc32 else e_d64
                            for (da, db), dv in dmap_wr.items():
                                if db == snode and da[0] != "s16":
                                    c_s = _to_s32(dv) if sc32 else dv
                                    if w_sp <= c_s <= (_UB_MAX + 1):
                                        _apply_node_ub(da, c_s - 1)
                                        if c_s - w_sp >= 1:
                                            _apply_node_lb(da, c_s - w_sp)
                                elif da == snode and db[0] != "s16":
                                    c_s = _to_s32(-dv) if sc32 else -dv
                                    if w_sp <= c_s <= (_UB_MAX + 1):
                                        _apply_node_ub(db, c_s - 1)
                                        if c_s - w_sp >= 1:
                                            _apply_node_lb(db, c_s - w_sp)
                    if matched_lb or matched_nz:
                        for snode, sc32, slb_v in matched_lb:
                            _apply_node_lb(snode, slb_v)
                            dmap_lb = e_d32 if sc32 else e_d64
                            is_r16_lb = snode[0] == "r16"
                            cmp_sn_l = ("r", snode[1]) if is_r16_lb else snode
                            for (da, db), dv in dmap_lb.items():
                                if dv != 0:
                                    continue
                                other_l = da if db == cmp_sn_l else (db if da == cmp_sn_l else None)
                                if other_l is None:
                                    continue
                                if is_r16_lb:
                                    if other_l[0] == "r":
                                        _apply_node_lb(("r16", other_l[1]), slb_v)
                                    elif other_l[0] in ("s", "s16"):
                                        _apply_node_lb(("s16", other_l[1], other_l[2]), slb_v)
                                elif other_l[0] != "s16":
                                    _apply_node_lb(other_l, slb_v)
                        for snode, sc32 in matched_nz:
                            if snode[0] in ("r", "r16"):
                                mu_nz = cur_mu.get(snode[1], 1)
                            elif snode[0] == "s":
                                mu_nz = cur_mus.get((snode[1], snode[2]), 1)
                            else:
                                mu_nz = 1
                            nz_lb = max(1, min(mu_nz, 0x8000) if snode[0] in ("r16", "s16") else mu_nz)
                            _apply_node_lb(snode, nz_lb)
                            dmap_nz = e_d32 if sc32 else e_d64
                            is_r16_nz = snode[0] == "r16"
                            cmp_sn_n = ("r", snode[1]) if is_r16_nz else snode
                            for (da, db), dv in dmap_nz.items():
                                if dv != 0:
                                    continue
                                other_n = da if db == cmp_sn_n else (db if da == cmp_sn_n else None)
                                if other_n is None:
                                    continue
                                if is_r16_nz:
                                    if other_n[0] == "r":
                                        _apply_node_lb(("r16", other_n[1]), nz_lb)
                                    elif other_n[0] in ("s", "s16"):
                                        _apply_node_lb(("s16", other_n[1], other_n[2]), nz_lb)
                                elif other_n[0] != "s16":
                                    _apply_node_lb(other_n, nz_lb)
                    if (cur_cub or cur_cubs) and (matched_sb or matched_wr or matched_lb or matched_nz):
                        dis_r = [k for k, (ck, rlb, _cv) in cur_cub.items() if e_lb.get(ck, 0) >= rlb]
                        dis_s = [sk for sk, (ck, rlb, _cv) in cur_cubs.items() if e_lb.get(ck, 0) >= rlb]
                        if dis_r or dis_s:
                            if e_ub is cur_ub:
                                e_ub = dict(cur_ub)
                            if e_ubs is cur_ubs:
                                e_ubs = dict(cur_ubs)
                            e_cub = dict(cur_cub)
                            e_cubs = dict(cur_cubs)
                            for dk in dis_r:
                                _ck, _rlb, dcv = e_cub.pop(dk)
                                if ":" not in dk:
                                    _apply_node_ub(("r", dk), dcv)
                                elif dk.endswith(":16"):
                                    _apply_node_ub(("r16", dk[:-3]), dcv)
                            for dsk in dis_s:
                                _ck, _rlb, dcv = e_cubs.pop(dsk)
                                if len(dsk) == 2:
                                    _apply_node_ub(("s", dsk[0], dsk[1]), dcv)
                                elif len(dsk) == 3 and dsk[2] == 16:
                                    _apply_node_ub(("s16", dsk[0], dsk[1]), dcv)
                    if clamped_nodes:
                        e_o = dict(cur_o)
                        e_os = dict(cur_os)
                        clamped_tokens: Set[str] = set()
                        for cn in clamped_nodes:
                            ov = e_o.get(cn[1]) if cn[0] == "r" else e_os.get((cn[1], cn[2]))
                            if ov is not None and len(ov) == 1:
                                tok = next(iter(ov))
                                if not tok.startswith("rt:"):
                                    clamped_tokens.add(tok)
                        for g in aff_gprs:
                            if ("r", g) in clamped_nodes:
                                e_o[g] = None
                            elif clamped_tokens:
                                gv = e_o.get(g)
                                if gv is not None and (gv & clamped_tokens):
                                    rem = gv - clamped_tokens
                                    e_o[g] = rem if rem else None
                        for sk in list(e_os.keys()):
                            if ("s", sk[0], sk[1]) in clamped_nodes:
                                e_os[sk] = None
                            elif clamped_tokens:
                                sv = e_os[sk]
                                if sv is not None and (sv & clamped_tokens):
                                    rem = sv - clamped_tokens
                                    e_os[sk] = rem if rem else None
                    is_back_edge = ((dom_mask[idx] >> w) & 1) != 0
                    w_changed = False
                    if diff64_in[w] is None:
                        diff64_in[w] = dict(e_d64)
                        diff32_in[w] = dict(e_d32)
                        orig_in[w] = dict(e_o)
                        orig_slots_in[w] = dict(e_os)
                        ub_in[w] = dict(e_ub)
                        ub_slots_in[w] = dict(e_ubs)
                        lb_in[w] = dict(e_lb)
                        lb_slots_in[w] = dict(e_lbs)
                        mult_in[w] = dict(e_mu)
                        mult_slots_in[w] = dict(e_mus)
                        cub_in[w] = dict(e_cub)
                        cub_slots_in[w] = dict(e_cubs)
                        msrc_in[w] = dict(cur_msrc)
                        span_in[w] = dict(e_sp)
                        span_slots_in[w] = dict(e_sps)
                        w_changed = True
                    else:
                        m64 = _diff_meet(diff64_in[w], e_d64)
                        if m64 != diff64_in[w]:
                            diff64_in[w] = m64
                            w_changed = True
                        m32 = _diff_meet(diff32_in[w], e_d32)  # type: ignore[arg-type]
                        if m32 != diff32_in[w]:
                            diff32_in[w] = m32
                            w_changed = True
                        wo = orig_in[w]
                        assert wo is not None
                        for g in aff_gprs:
                            nv = _orig_join(wo.get(g), e_o.get(g))
                            if nv != wo.get(g):
                                wo[g] = nv
                                w_changed = True
                        wos = orig_slots_in[w]
                        assert wos is not None
                        for sk in list(wos.keys()):
                            if sk not in e_os:
                                del wos[sk]
                                w_changed = True
                            else:
                                nvs = _orig_join(wos[sk], e_os[sk])
                                if nvs != wos[sk]:
                                    wos[sk] = nvs
                                    w_changed = True
                        wub = ub_in[w]
                        assert wub is not None
                        for g in list(wub.keys()):
                            if g not in e_ub:
                                del wub[g]
                                w_changed = True
                            elif e_ub[g] > wub[g]:
                                if is_back_edge:
                                    del wub[g]
                                else:
                                    wub[g] = e_ub[g]
                                w_changed = True
                        wubs = ub_slots_in[w]
                        assert wubs is not None
                        for sk in list(wubs.keys()):
                            if sk not in e_ubs:
                                del wubs[sk]
                                w_changed = True
                            elif e_ubs[sk] > wubs[sk]:
                                if is_back_edge:
                                    del wubs[sk]
                                else:
                                    wubs[sk] = e_ubs[sk]
                                w_changed = True
                        wlb = lb_in[w]
                        assert wlb is not None
                        for g in list(wlb.keys()):
                            if g not in e_lb:
                                del wlb[g]
                                w_changed = True
                            elif e_lb[g] < wlb[g]:
                                if is_back_edge:
                                    del wlb[g]
                                else:
                                    wlb[g] = e_lb[g]
                                w_changed = True
                        wlbs = lb_slots_in[w]
                        assert wlbs is not None
                        for sk in list(wlbs.keys()):
                            if sk not in e_lbs:
                                del wlbs[sk]
                                w_changed = True
                            elif e_lbs[sk] < wlbs[sk]:
                                if is_back_edge:
                                    del wlbs[sk]
                                else:
                                    wlbs[sk] = e_lbs[sk]
                                w_changed = True
                        wmu = mult_in[w]
                        assert wmu is not None
                        for g in list(wmu.keys()):
                            if g not in e_mu:
                                del wmu[g]
                                w_changed = True
                            elif e_mu[g] < wmu[g]:
                                wmu[g] = e_mu[g]
                                w_changed = True
                        wmus = mult_slots_in[w]
                        assert wmus is not None
                        for sk in list(wmus.keys()):
                            if sk not in e_mus:
                                del wmus[sk]
                                w_changed = True
                            elif e_mus[sk] < wmus[sk]:
                                wmus[sk] = e_mus[sk]
                                w_changed = True
                        wcub = cub_in[w]
                        assert wcub is not None
                        for g in list(wcub.keys()):
                            if g not in e_cub or e_cub[g][0] != wcub[g][0]:
                                del wcub[g]
                                w_changed = True
                            else:
                                n_rlb = max(wcub[g][1], e_cub[g][1])
                                n_cv = max(wcub[g][2], e_cub[g][2])
                                if n_rlb > wcub[g][1] or n_cv > wcub[g][2]:
                                    if is_back_edge:
                                        del wcub[g]
                                    else:
                                        wcub[g] = (wcub[g][0], n_rlb, n_cv)
                                    w_changed = True
                        wcubs = cub_slots_in[w]
                        assert wcubs is not None
                        for sk in list(wcubs.keys()):
                            if sk not in e_cubs or e_cubs[sk][0] != wcubs[sk][0]:
                                del wcubs[sk]
                                w_changed = True
                            else:
                                n_rlb = max(wcubs[sk][1], e_cubs[sk][1])
                                n_cv = max(wcubs[sk][2], e_cubs[sk][2])
                                if n_rlb > wcubs[sk][1] or n_cv > wcubs[sk][2]:
                                    if is_back_edge:
                                        del wcubs[sk]
                                    else:
                                        wcubs[sk] = (wcubs[sk][0], n_rlb, n_cv)
                                    w_changed = True
                        wmsrc = msrc_in[w]
                        assert wmsrc is not None
                        for g in list(wmsrc.keys()):
                            if g not in cur_msrc or cur_msrc[g][0] != wmsrc[g][0]:
                                del wmsrc[g]
                                w_changed = True
                            elif cur_msrc[g][1] > wmsrc[g][1]:
                                if is_back_edge:
                                    del wmsrc[g]
                                else:
                                    wmsrc[g] = (wmsrc[g][0], cur_msrc[g][1])
                                w_changed = True
                        wsp = span_in[w]
                        assert wsp is not None
                        for g in list(wsp.keys()):
                            if g not in e_sp or e_sp[g][0] != wsp[g][0]:
                                del wsp[g]
                                w_changed = True
                            elif e_sp[g][1] > wsp[g][1]:
                                if is_back_edge:
                                    del wsp[g]
                                else:
                                    wsp[g] = e_sp[g]
                                w_changed = True
                        wsps = span_slots_in[w]
                        assert wsps is not None
                        for sk in list(wsps.keys()):
                            if sk not in e_sps or e_sps[sk][0] != wsps[sk][0]:
                                del wsps[sk]
                                w_changed = True
                            elif e_sps[sk][1] > wsps[sk][1]:
                                if is_back_edge:
                                    del wsps[sk]
                                else:
                                    wsps[sk] = e_sps[sk]
                                w_changed = True
                    if w_changed:
                        dirty_d[w] = True

        # Fail-closed 3-valued inner SIMD loop classification:
        # An inner SIMD loop suppresses inspection of an enclosing outer loop ONLY when
        # explicitly proven 'LONG' (> 16 constant trips) or 'RUNTIME' (runtime-sourced bound).
        # 'SHORT' (<= 16) and 'UNCERTAIN' (unproven) loops NEVER suppress real enclosing loops!
        loop_class: List[str] = []
        loop_is_synthetic_stub: List[bool] = []
        for lnodes in nat_loops:
            p_ops = sum(
                1
                for i in lnodes
                if (
                    "%zmm" in insns[i][2]
                    and not ZMM_STACK_MOVE_RE.match(insns[i][1])
                    and not SCALAR_BROADCAST_MNEM_RE.match(insns[i][1])
                    and not X86_QWORD_PTR_SETUP_MNEM_RE.match(insns[i][1].lower())
                )
            )
            if p_ops < 1:
                loop_class.append("NO_SIMD")
                loop_is_synthetic_stub.append(False)
                continue
            cls = _classify_x86_inner_simd_loop(
                lnodes,
                insns,
                adj,
                radj,
                const_out,
                visited_fn,
                written_gprs,
                diff64_out,
                diff32_out,
                orig_out,
                orig_slots_out,
                orig_first_out,
                orig_first_slots_out,
                exact_in,
                const_in,
                in_sets,
                ub_out,
                ub_slots_out,
                span_out,
                span_slots_out,
            )
            loop_class.append(cls)
            has_any_non_stub_op = any(
                (
                    not insns[i][1].lower().strip().startswith(("j", "nop", "endbr"))
                    and not (
                        "%zmm" in insns[i][2]
                        and not ZMM_STACK_MOVE_RE.match(insns[i][1])
                        and not insns[i][1].lower().strip().startswith(("vpcmp", "vptest", "vtest", "vcomis", "vucomis"))
                    )
                )
                for i in lnodes
            )
            loop_is_synthetic_stub.append(cls == "UNCERTAIN" and p_ops >= 4 and not has_any_non_stub_op)

        def _outer_is_reload_only_no_call(lnodes: Set[int]) -> bool:
            for i in lnodes:
                ml = insns[i][1].lower().strip()
                if ml in ("call", "callq"):
                    return False
                if ZMM_STACK_MOVE_RE.match(insns[i][1]) and "%zmm" in insns[i][2]:
                    ops_s = insns[i][2][len(insns[i][1]):].strip()
                    pts = _split_att_operands(ops_s)
                    if len(pts) == 2 and _parse_x86_mem_operand(pts[1]) is not None:
                        return False
            return True

        candidate_loops = [
            lnodes
            for li, lnodes in enumerate(nat_loops)
            if not any(
                (
                    oi != li
                    and nat_loops[oi].issubset(lnodes)
                    and (
                        loop_class[oi] in ("LONG", "RUNTIME")
                        or (loop_is_synthetic_stub[oi] and _outer_is_reload_only_no_call(lnodes))
                    )
                )
                for oi in range(len(nat_loops))
            )
        ]

        # Precompute function-wide canonical stack slots read/written by `%zmm` instructions
        # (used strictly for fail-closed verification of contractual write-only callee L1D
        # scratch buffers and peeled element-[0] reads of stepped L1D scratch buffers).
        fn_zmm_write_slots: Set[Tuple[str, int]] = set()
        fn_zmm_read_slots: Set[Tuple[str, int]] = set()
        fn_zmm_stores_by_slot: Dict[Tuple[str, int], List[int]] = {}
        for fidx, (_fa, fm, fc, _frc, _fo) in enumerate(insns):
            if not visited_fn[fidx] or "%zmm" not in fc:
                continue
            if EVEX_SCALAR_BROADCAST_OP_RE.search(fc) or SCALAR_BROADCAST_MNEM_RE.match(fm):
                continue
            fparts = _split_att_operands(fc[len(fm):].strip())
            if len(fparts) < 2:
                continue
            fm_dst = _parse_x86_mem_operand(fparts[-1])
            if fm_dst is not None:
                fsk = _resolve_x86_exact_slot(fm_dst, exact_in[fidx], const_in[fidx])
                if fsk is not None:
                    fn_zmm_write_slots.add(fsk)
                    if ZMM_STACK_MOVE_RE.match(fm):
                        fn_zmm_stores_by_slot.setdefault(fsk, []).append(fidx)
            for fsrc in fparts[:-1]:
                fm_src = _parse_x86_mem_operand(fsrc)
                if fm_src is not None:
                    fsk = _resolve_x86_exact_slot(fm_src, exact_in[fidx], const_in[fidx])
                    if fsk is not None:
                        fn_zmm_read_slots.add(fsk)

        seen_addrs: Set[int] = set()
        for lnodes in candidate_loops:
            body_idxs = sorted(lnodes)
            body = [insns[i] for i in body_idxs]
            zmm_compute_ops = sum(
                1
                for ins in body
                if (
                    "%zmm" in ins[2]
                    and not ZMM_STACK_MOVE_RE.match(ins[1])
                    and not SCALAR_BROADCAST_MNEM_RE.match(ins[1])
                )
            )
            if zmm_compute_ops < 1:
                continue

            has_returning_call = any(ins[1].lower() in ("call", "callq") for ins in body)
            payload_zmm_compute_ops = sum(
                1
                for ins in body
                if (
                    "%zmm" in ins[2]
                    and not ZMM_STACK_MOVE_RE.match(ins[1])
                    and not SCALAR_BROADCAST_MNEM_RE.match(ins[1])
                    and not X86_QWORD_PTR_SETUP_MNEM_RE.match(ins[1].lower())
                )
            )

            # Loop-local symbolic invariance vs induction dataflow inside `lnodes`:
            # initializes from canonical function-level `exact_in`, `const_in`, and `slot_in`
            # so identical recomputations at loop latches, stack-slot reloads of invariant frame
            # bases, and constant register indices all preserve canonical frame identity.
            val_in: Dict[int, Dict[str, Tuple]] = {bi: {} for bi in body_idxs}
            lslot_in: Dict[int, Dict[Tuple[str, int], Tuple]] = {bi: {} for bi in body_idxs}
            entry_hdrs = [
                bi for bi in body_idxs if bi == 0 or any(p not in lnodes for p in radj[bi])
            ]
            if not entry_hdrs:
                entry_hdrs = [body_idxs[0]]
            uniq_gprs = tuple(dict.fromkeys(_X86_GPR_NORM_MAP.values()))
            for h in entry_hdrs:
                vh = val_in[h]
                ex_h = exact_in[h]
                c_h = const_in[h]
                for g in uniq_gprs:
                    ev = ex_h.get(g)
                    if ev is not None:
                        vh[g] = ("STACK_INV", ev[0], ev[1])
                    elif g == "rsp":
                        vh[g] = ("STACK_INV", "rsp", 0)
                    elif g in in_sets[h]:
                        vh[g] = ("STACK_INV", f"entry:{g}", 0)
                    else:
                        cv = c_h.get(g)
                        if cv is not None:
                            vh[g] = ("SCALAR_CONST", cv)
                        else:
                            vh[g] = ("SCALAR_INV", f"entry:{g}", 0)
                sh = lslot_in[h]
                for sk, sv in slot_in[h].items():
                    if sv is not None:
                        sh[sk] = ("STACK_INV", sv[0], sv[1])

            lchanged = True
            while lchanged:
                lchanged = False
                for bi in body_idxs:
                    cur_v = dict(val_in[bi])
                    if not cur_v:
                        continue
                    cur_lsl = dict(lslot_in[bi])
                    if "rsp" not in cur_v:
                        cur_v["rsp"] = ("STACK_INV", "rsp", 0)
                    _a, mnem, code, _rc, _orig = insns[bi]
                    ml = mnem.lower().strip()
                    if ml in ("call", "callq"):
                        for cg in _X86_CALLER_SAVED_GPRS:
                            cur_v[cg] = ("SCALAR_VAR",)
                    elif ml.startswith("loop"):
                        cur_v["rcx"] = ("SCALAR_VAR",)
                    elif ml in ("cltq", "cdqe"):
                        va = cur_v.get("rax", ("SCALAR_VAR",))
                        cur_v["rax"] = ("SCALAR_CONST", _to_s32(va[1])) if va[0] == "SCALAR_CONST" else ("SCALAR_VAR",)
                    else:
                        ops_str = code[len(mnem):].strip()
                        parts = _split_att_operands(ops_str)
                        dst = written_gprs[bi]
                        raw_dst = _norm_x86_gpr(parts[-1]) if parts else None

                        if ml in ("push", "pushq") and len(parts) == 1:
                            vr = cur_v.get("rsp", ("STACK_INV", "rsp", 0))
                            if vr[0] == "STACK_INV":
                                new_rsp_v = ("STACK_INV", vr[1], vr[2] - 8)
                                cur_v["rsp"] = new_rsp_v
                                sreg = _norm_x86_gpr(parts[0])
                                simm = _parse_x86_imm(parts[0])
                                sv = (
                                    cur_v.get(sreg, ("SCALAR_VAR",))
                                    if sreg is not None
                                    else (("SCALAR_CONST", simm) if simm is not None else ("SCALAR_VAR",))
                                )
                                skey = (new_rsp_v[1], new_rsp_v[2])
                                if len(cur_lsl) < 64 or skey in cur_lsl:
                                    cur_lsl[skey] = sv
                        elif ml in ("pop", "popq") and len(parts) == 1:
                            vr = cur_v.get("rsp", ("STACK_INV", "rsp", 0))
                            popped_v: Tuple = ("SCALAR_VAR",)
                            if vr[0] == "STACK_INV":
                                popped_v = cur_lsl.get((vr[1], vr[2]), ("SCALAR_VAR",))
                                cur_v["rsp"] = ("STACK_INV", vr[1], vr[2] + 8)
                            if dst is not None:
                                cur_v[dst] = popped_v
                        elif raw_dst == "rsp" and not ml.startswith(("cmp", "test", "j", "set", "v", "loop")):
                            vr = cur_v.get("rsp", ("STACK_INV", "rsp", 0))
                            if ml in ("sub", "subq") and len(parts) == 2:
                                simm = _parse_x86_imm(parts[0])
                                if vr[0] == "STACK_INV" and simm is not None:
                                    cur_v["rsp"] = ("STACK_INV", vr[1], vr[2] - simm)
                            elif ml in ("add", "addq") and len(parts) == 2:
                                simm = _parse_x86_imm(parts[0])
                                if vr[0] == "STACK_INV" and simm is not None:
                                    cur_v["rsp"] = ("STACK_INV", vr[1], vr[2] + simm)
                            elif ml in ("mov", "movq") and len(parts) == 2:
                                sreg = _norm_x86_gpr(parts[0])
                                if sreg is not None and sreg in cur_v and cur_v[sreg][0].startswith("STACK"):
                                    cur_v["rsp"] = cur_v[sreg]
                            elif ml in ("lea", "leaq") and len(parts) == 2:
                                skey = _resolve_x86_inv_stack_slot(_parse_x86_mem_operand(parts[0]), cur_v)
                                if skey is not None:
                                    cur_v["rsp"] = ("STACK_INV", skey[0], skey[1])
                        elif ml in ("mov", "movq") and len(parts) == 2 and dst is None:
                            skey = _resolve_x86_inv_stack_slot(_parse_x86_mem_operand(parts[1]), cur_v)
                            if skey is not None:
                                sreg = _norm_x86_gpr(parts[0])
                                simm = _parse_x86_imm(parts[0])
                                sv = (
                                    cur_v.get(sreg, ("SCALAR_VAR",))
                                    if sreg is not None
                                    else (("SCALAR_CONST", simm) if simm is not None else ("SCALAR_VAR",))
                                )
                                if len(cur_lsl) < 64 or skey in cur_lsl:
                                    cur_lsl[skey] = sv
                        elif dst is not None:
                            nv: Tuple = ("SCALAR_VAR",)
                            is_32 = _is_x86_32bit_op(ml, parts[-1] if parts else None)
                            if ml in ("xor", "xorl", "xorq") and len(parts) == 2 and _norm_x86_gpr(parts[0]) == dst:
                                nv = ("SCALAR_CONST", 0)
                            elif ml in ("sub", "subl", "subq") and len(parts) == 2 and _norm_x86_gpr(parts[0]) == dst:
                                nv = ("SCALAR_CONST", 0)
                            elif ml in ("mov", "movq", "movl", "movabs", "movabsq") and len(parts) == 2:
                                sreg = _norm_x86_gpr(parts[0])
                                simm = _parse_x86_imm(parts[0])
                                if sreg is not None and sreg in cur_v:
                                    sv = cur_v[sreg]
                                    if is_32 and sv[0] == "SCALAR_CONST":
                                        nv = ("SCALAR_CONST", sv[1] & 0xFFFFFFFF)
                                    elif is_32 and sv[0].startswith("STACK"):
                                        nv = ("SCALAR_VAR",)
                                    else:
                                        nv = sv
                                elif simm is not None:
                                    nv = ("SCALAR_CONST", _x86_mask_result(simm, is_32))
                                elif ml in ("mov", "movq") and not is_32:
                                    skey = _resolve_x86_inv_stack_slot(_parse_x86_mem_operand(parts[0]), cur_v)
                                    if skey is not None and skey in cur_lsl:
                                        nv = cur_lsl[skey]
                            elif ml in ("lea", "leaq", "leal") and len(parts) == 2:
                                m_src = _parse_x86_mem_operand(parts[0])
                                if m_src is not None:
                                    md, mb, mi, ms = m_src
                                    vb = cur_v.get(mb, ("SCALAR_VAR",)) if mb is not None else ("SCALAR_CONST", 0)
                                    vi = cur_v.get(mi, ("SCALAR_VAR",)) if mi is not None else ("SCALAR_CONST", 0)
                                    if not is_32 and vb[0] == "STACK_INV" and vi[0] == "SCALAR_CONST":
                                        nv = ("STACK_INV", vb[1], vb[2] + md + vi[1] * ms)
                                    elif not is_32 and vi[0] == "STACK_INV" and ms == 1 and vb[0] == "SCALAR_CONST":
                                        nv = ("STACK_INV", vi[1], vi[2] + md + vb[1])
                                    elif not is_32 and vb[0] in ("STACK_INV", "STACK_INV_SYM") and vi[0] in ("SCALAR_CONST", "SCALAR_INV"):
                                        nv = ("STACK_INV_SYM", vb, vi, ms, md)
                                    elif not is_32 and vi[0] in ("STACK_INV", "STACK_INV_SYM") and ms == 1 and vb[0] in ("SCALAR_CONST", "SCALAR_INV"):
                                        nv = ("STACK_INV_SYM", vi, vb, 1, md)
                                    elif not is_32 and (vb[0].startswith("STACK") or vi[0].startswith("STACK")):
                                        nv = ("STACK_VAR",)
                                    elif vb[0] == "SCALAR_CONST" and vi[0] == "SCALAR_CONST":
                                        nv = ("SCALAR_CONST", _x86_mask_result(vb[1] + vi[1] * ms + md, is_32))
                                    elif vb[0] == "SCALAR_INV" and vi[0] == "SCALAR_CONST":
                                        nv = ("SCALAR_INV", vb[1], vb[2] + md + vi[1] * ms)
                                    elif vi[0] == "SCALAR_INV" and vb[0] == "SCALAR_CONST" and ms == 1:
                                        nv = ("SCALAR_INV", vi[1], vi[2] + md + vb[1])
                                    else:
                                        nv = ("SCALAR_VAR",)
                            elif ml in ("add", "addq", "addl") and len(parts) == 2:
                                sreg = _norm_x86_gpr(parts[0])
                                simm = _parse_x86_imm(parts[0])
                                vd = cur_v.get(dst, ("SCALAR_VAR",))
                                vs = cur_v.get(sreg, ("SCALAR_VAR",)) if sreg is not None else (
                                    ("SCALAR_CONST", simm) if simm is not None else ("SCALAR_VAR",)
                                )
                                if not is_32 and vd[0] == "STACK_INV" and vs[0] == "SCALAR_CONST":
                                    nv = ("STACK_INV", vd[1], vd[2] + vs[1])
                                elif not is_32 and vs[0] == "STACK_INV" and vd[0] == "SCALAR_CONST":
                                    nv = ("STACK_INV", vs[1], vs[2] + vd[1])
                                elif not is_32 and vd[0] in ("STACK_INV", "STACK_INV_SYM") and vs[0] in ("SCALAR_CONST", "SCALAR_INV"):
                                    nv = ("STACK_INV_SYM", "add", vd, vs)
                                elif not is_32 and vs[0] in ("STACK_INV", "STACK_INV_SYM") and vd[0] in ("SCALAR_CONST", "SCALAR_INV"):
                                    nv = ("STACK_INV_SYM", "add", vs, vd)
                                elif not is_32 and (vd[0].startswith("STACK") or vs[0].startswith("STACK")):
                                    nv = ("STACK_VAR",)
                                elif vd[0] == "SCALAR_CONST" and vs[0] == "SCALAR_CONST":
                                    nv = ("SCALAR_CONST", _x86_mask_result(vd[1] + vs[1], is_32))
                                elif vd[0] == "SCALAR_INV" and vs[0] == "SCALAR_CONST":
                                    nv = ("SCALAR_INV", vd[1], vd[2] + vs[1])
                                else:
                                    nv = ("SCALAR_VAR",)
                            elif ml in ("sub", "subq", "subl") and len(parts) == 2:
                                sreg = _norm_x86_gpr(parts[0])
                                simm = _parse_x86_imm(parts[0])
                                vd = cur_v.get(dst, ("SCALAR_VAR",))
                                vs = cur_v.get(sreg, ("SCALAR_VAR",)) if sreg is not None else (
                                    ("SCALAR_CONST", simm) if simm is not None else ("SCALAR_VAR",)
                                )
                                if not is_32 and vd[0] == "STACK_INV" and vs[0] == "SCALAR_CONST":
                                    nv = ("STACK_INV", vd[1], vd[2] - vs[1])
                                elif not is_32 and vd[0] in ("STACK_INV", "STACK_INV_SYM") and vs[0] in ("SCALAR_CONST", "SCALAR_INV"):
                                    nv = ("STACK_INV_SYM", "sub", vd, vs)
                                elif not is_32 and vd[0].startswith("STACK") and not vs[0].startswith("STACK"):
                                    nv = ("STACK_VAR",)
                                elif vd[0] == "SCALAR_CONST" and vs[0] == "SCALAR_CONST":
                                    nv = ("SCALAR_CONST", _x86_mask_result(vd[1] - vs[1], is_32))
                                elif vd[0] == "SCALAR_INV" and vs[0] == "SCALAR_CONST":
                                    nv = ("SCALAR_INV", vd[1], vd[2] - vs[1])
                                else:
                                    nv = ("SCALAR_VAR",)
                            elif ml in ("and", "andq") and not is_32 and len(parts) == 2 and cur_v.get(dst, ("SCALAR_VAR",))[0].startswith("STACK"):
                                simm = _parse_x86_imm(parts[0])
                                vd = cur_v.get(dst, ("SCALAR_VAR",))
                                if vd[0] == "STACK_INV" and not vd[1].startswith("align(") and simm is not None and (
                                    simm < 0 or simm >= (1 << 32)
                                ):
                                    nv = ("STACK_INV", f"align({vd[1]},{vd[2]},{simm})", 0)
                                elif vd[0] in ("STACK_INV", "STACK_INV_SYM") and (
                                    simm is None or simm < 0 or simm >= (1 << 32)
                                ):
                                    nv = ("STACK_INV_SYM", "and", vd, simm)
                                elif vd[0].startswith("STACK") and (
                                    simm is None or simm < 0 or simm >= (1 << 32)
                                ):
                                    nv = ("STACK_VAR",)
                            elif ml in ("inc", "incq", "incl", "dec", "decq", "decl"):
                                vd = cur_v.get(dst, ("SCALAR_VAR",))
                                delta = 1 if ml.startswith("inc") else -1
                                if vd[0] == "SCALAR_CONST":
                                    nv = ("SCALAR_CONST", _x86_mask_result(vd[1] + delta, is_32))
                                elif vd[0] == "SCALAR_INV":
                                    nv = ("SCALAR_INV", vd[1], vd[2] + delta)
                                elif not is_32 and vd[0] == "STACK_INV":
                                    nv = ("STACK_INV", vd[1], vd[2] + delta)
                                elif not is_32 and vd[0].startswith("STACK"):
                                    nv = ("STACK_VAR",)
                            elif ml.startswith("cmov") and len(parts) == 2:
                                sreg = _norm_x86_gpr(parts[0])
                                vd = cur_v.get(dst, ("SCALAR_VAR",))
                                vs = cur_v.get(sreg, ("SCALAR_VAR",)) if sreg is not None else ("SCALAR_VAR",)
                                nv = _x86_loop_val_join(vd, vs)
                            else:
                                def _get_loop_c(r: str) -> Optional[int]:
                                    rv = cur_v.get(r)
                                    return rv[1] if (rv is not None and rv[0] == "SCALAR_CONST") else None
                                handled_alu, alu_c = _eval_x86_const_alu(ml, parts, dst, _get_loop_c)
                                if handled_alu and alu_c is not None:
                                    nv = ("SCALAR_CONST", alu_c)
                            cur_v[dst] = nv

                    for w in adj[bi]:
                        if w not in lnodes:
                            continue
                        vw = val_in[w]
                        for g, gv in cur_v.items():
                            if g not in vw:
                                vw[g] = gv
                                lchanged = True
                            else:
                                jv = _x86_loop_val_join(vw[g], gv)
                                if jv != vw[g]:
                                    vw[g] = jv
                                    lchanged = True
                        sw = lslot_in[w]
                        for sk, sv in cur_lsl.items():
                            if sk not in sw:
                                if len(sw) < 64:
                                    sw[sk] = sv
                                    lchanged = True
                            else:
                                jsv = _x86_loop_val_join(sw[sk], sv)
                                if jsv != sw[sk]:
                                    sw[sk] = jsv
                                    lchanged = True

            # Scope pointer-array call-setup exemption strictly per-slot inside
            # `has_returning_call and payload_zmm_compute_ops == 0` loops:
            #   1. Individual unmasked write-only `%zmm` stores into a callee-passed stack arg
            #      region `[aoff, aoff + 512)` whose specific 64-byte slot `[soff, soff + 64)` is
            #      NEVER overlapped by any `%zmm` reload (never region-wide disqualification).
            #   2. Pure unmasked `vpbroadcast*` scalar-offset save/reloads proven via function-level
            #      MUST-be-pure-broadcast reaching definitions (`pure_bcast_in`) AND CFG def-use
            #      proof that every reloaded consumer feeds ONLY `vpaddq` -> proven pointer-array
            #      stores (NEVER external buffer stores like `(%r14)`).
            #   3. Read-only `vpaddq` base-pointer stack loads (slot NEVER written by `%zmm`) whose
            #      output feeds ONLY proven pointer-array stores.
            exempt_ptr_array_idxs: Set[int] = set()
            if has_returning_call and payload_zmm_compute_ops == 0:
                callee_arg_regions: Set[Tuple[str, int]] = set()
                for bi in body_idxs:
                    if insns[bi][1].lower() in ("call", "callq"):
                        vi_here = val_in[bi]
                        ex_here = exact_in[bi]
                        for arg_r in _X86_SYSV_ARG_GPRS:
                            vv = vi_here.get(arg_r)
                            if vv is not None and vv[0] == "STACK_INV":
                                callee_arg_regions.add((vv[1], vv[2]))
                            ev = ex_here.get(arg_r)
                            if ev is not None:
                                callee_arg_regions.add(ev)

                def _zmm_regs_in(op_s: str) -> List[str]:
                    return re.findall(r"%zmm\d+", op_s.lower())

                stored_by_idx: Dict[int, Tuple[str, int]] = {}
                stepped_store_by_idx: Dict[int, Tuple[str, int]] = {}
                reloaded_slots: Set[Tuple[str, int]] = set()
                reloaded_by_idx: Dict[int, Tuple[str, int]] = {}
                has_unresolved_inv_stack_zmm_load = False

                for bi in body_idxs:
                    _a, bm, bc, _brc, _bo = insns[bi]
                    if "%zmm" not in bc:
                        continue
                    bparts = _split_att_operands(bc[len(bm):].strip())
                    is_sb = bool(EVEX_SCALAR_BROADCAST_OP_RE.search(bc)) or bool(
                        SCALAR_BROADCAST_MNEM_RE.match(bm)
                    )
                    if is_sb or len(bparts) < 2:
                        continue
                    vi_here = val_in[bi]
                    m_dst = _parse_x86_mem_operand(bparts[-1])
                    if m_dst is not None and ZMM_STACK_MOVE_RE.match(bm):
                        slot = _resolve_x86_inv_stack_slot(m_dst, vi_here)
                        if slot is not None:
                            stored_by_idx[bi] = slot
                        else:
                            md, mb, _mi, _ms = m_dst
                            vb = vi_here.get(mb) if mb is not None else None
                            if vb is not None and vb[0] == "STACK_INV":
                                stepped_store_by_idx[bi] = (vb[1], vb[2] + md)
                    for src_op in bparts[:-1]:
                        m_src = _parse_x86_mem_operand(src_op)
                        if m_src is None:
                            continue
                        slot = _resolve_x86_inv_stack_slot(m_src, vi_here)
                        if slot is not None:
                            reloaded_slots.add(slot)
                            reloaded_by_idx[bi] = slot
                        else:
                            _md, mb, mi, _ms = m_src
                            vb = vi_here.get(mb) if mb is not None else None
                            vi = vi_here.get(mi) if mi is not None else None
                            b_inv_st = vb is not None and vb[0] in ("STACK_INV", "STACK_INV_SYM")
                            i_inv_st = vi is not None and vi[0] in ("STACK_INV", "STACK_INV_SYM")
                            b_inv_sc = (mb is None) or (vb is not None and vb[0] in ("SCALAR_CONST", "SCALAR_INV"))
                            i_inv_sc = (mi is None) or (vi is not None and vi[0] in ("SCALAR_CONST", "SCALAR_INV"))
                            if (b_inv_st and i_inv_sc) or (i_inv_st and b_inv_sc):
                                has_unresolved_inv_stack_zmm_load = True

                if not has_unresolved_inv_stack_zmm_load:
                    # 1. Per-slot individual write-only callee-passed pointer-array stores
                    #    (unrelated spills at e.g. rsp+0x40 / rsp+0x1c0 / rsp+0x240 do NOT
                    #    disqualify a non-overlapping clean store at rsp+0!).
                    ptr_array_store_idxs: Set[int] = set()
                    for bi, (sr, soff) in stored_by_idx.items():
                        if not any(ar == sr and aoff <= soff < aoff + 512 for ar, aoff in callee_arg_regions):
                            continue
                        if not any(rr == sr and abs(roff - soff) < 64 for rr, roff in reloaded_slots):
                            ptr_array_store_idxs.add(bi)
                    for bi, (sr, soff) in stepped_store_by_idx.items():
                        for ar, aoff in callee_arg_regions:
                            if ar == sr and aoff <= soff < aoff + 512:
                                if not any(rr == ar and (aoff - 63) <= roff < (aoff + 512) for rr, roff in reloaded_slots):
                                    ptr_array_store_idxs.add(bi)
                                    break

                    def _reaches_only_ptr_array_stores(
                        init_idx: int,
                        init_zreg: str,
                        allow_store_idxs: Set[int],
                        require_ptr_setup: bool,
                    ) -> bool:
                        """Prove via CFG def-use reachability that the `%zmm` defined at `init_idx`
                        in `init_zreg` feeds >= 1 proven pointer-array store in `ptr_array_store_idxs`
                        and NEVER feeds any external store, non-ptr-setup compute, or live return."""
                        work: List[Tuple[int, str, bool]] = [(init_idx, init_zreg, not require_ptr_setup)]
                        seen_defs: Set[Tuple[int, str, bool]] = {(init_idx, init_zreg, not require_ptr_setup)}
                        reached_sink = False

                        while work:
                            def_i, zreg, has_ps = work.pop()
                            znum = zreg[4:]
                            q_cfg: List[int] = list(adj[def_i])
                            visited_cfg: Set[int] = set(q_cfg)
                            while q_cfg:
                                ci = q_cfg.pop()
                                _ca, cm, cc, _crc, _co = insns[ci]
                                cml = cm.lower().strip()
                                lcc = cc.lower()
                                if cml in ("call", "callq", "vzeroupper", "vzeroall", "ud2", "hlt"):
                                    continue
                                if cml in ("ret", "retq"):
                                    if zreg == "%zmm0":
                                        return False
                                    continue
                                cparts = _split_att_operands(cc[len(cm):].strip())
                                src_ops = cparts[:-1] if len(cparts) >= 2 else []
                                dst_op = cparts[-1] if cparts else ""
                                dst_is_mem = bool(dst_op) and (_parse_x86_mem_operand(dst_op) is not None)
                                has_mask = bool(re.search(r"\{%k[0-7]\}", lcc))

                                is_self_zero_idiom = (
                                    cml in ("vpxor", "vpxord", "vpxorq", "vxorps", "vxorpd", "pxor", "xorps", "xorpd")
                                    and (not has_mask or "{z}" in lcc)
                                    and (
                                        (len(cparts) == 3 and cparts[0].lower() == cparts[1].lower() and not dst_is_mem)
                                        or (len(cparts) == 2 and cparts[0].lower() == cparts[1].lower() and not dst_is_mem)
                                    )
                                )
                                uses_z = (not is_self_zero_idiom) and any(
                                    re.search(rf"%[xyz]mm{znum}\b", op.lower()) is not None
                                    for op in src_ops
                                )
                                dst_writes_z = (
                                    (not dst_is_mem)
                                    and (re.search(rf"%[xyz]mm{znum}\b", dst_op.lower()) is not None)
                                )
                                if dst_writes_z and has_mask and "{z}" not in lcc:
                                    uses_z = True

                                if uses_z:
                                    if dst_is_mem:
                                        if ZMM_STACK_MOVE_RE.match(cm):
                                            if ci in ptr_array_store_idxs and has_ps:
                                                reached_sink = True
                                            elif ci in allow_store_idxs and not has_mask:
                                                pass
                                            else:
                                                return False
                                        else:
                                            return False
                                    else:
                                        dst_zs = _zmm_regs_in(dst_op)
                                        if len(dst_zs) != 1 or has_mask:
                                            return False
                                        dz = dst_zs[0]
                                        if X86_QWORD_PTR_SETUP_MNEM_RE.match(cml):
                                            st = (ci, dz, True)
                                            if st not in seen_defs:
                                                seen_defs.add(st)
                                                work.append(st)
                                        elif (
                                            ZMM_STACK_MOVE_RE.match(cm)
                                            and len(cparts) == 2
                                            and _parse_x86_mem_operand(cparts[0]) is None
                                        ):
                                            st = (ci, dz, has_ps)
                                            if st not in seen_defs:
                                                seen_defs.add(st)
                                                work.append(st)
                                        else:
                                            return False

                                if dst_writes_z and (not has_mask or "{z}" in lcc):
                                    continue

                                for w in adj[ci]:
                                    if w not in visited_cfg:
                                        visited_cfg.add(w)
                                        q_cfg.append(w)
                        return reached_sink

                    if ptr_array_store_idxs:
                        # Exempt individual proven write-only pointer-array stores
                        exempt_ptr_array_idxs.update(ptr_array_store_idxs & set(stored_by_idx.keys()))

                        # 2. Pure unmasked `vpbroadcast*` save/reloads verified by MUST reaching defs
                        #    AND proven to feed ONLY `vpaddq` -> `ptr_array_store_idxs` (including
                        #    hoisted pure-broadcast saves immediately preceding the loop).
                        stores_by_slot: Dict[Tuple[str, int], List[int]] = {}
                        for bi, slot in stored_by_idx.items():
                            stores_by_slot.setdefault(slot, []).append(bi)
                        reloads_by_slot: Dict[Tuple[str, int], List[int]] = {}
                        for bi, slot in reloaded_by_idx.items():
                            reloads_by_slot.setdefault(slot, []).append(bi)

                        for slot, r_idxs in reloads_by_slot.items():
                            s_idxs_loop = stores_by_slot.get(slot, [])
                            s_idxs_all = sorted(set(s_idxs_loop) | set(fn_zmm_stores_by_slot.get(slot, [])))
                            if not s_idxs_all:
                                continue
                            s_root, s_off = slot
                            # Reject if any other store in loop or function overlaps this slot
                            if any(
                                obi not in s_idxs_all and oroot == s_root and abs(ooff - s_off) < 64
                                for obi, (oroot, ooff) in stored_by_idx.items()
                            ) or any(
                                (oroot, ooff) != slot and oroot == s_root and abs(ooff - s_off) < 64
                                for oroot, ooff in fn_zmm_write_slots
                            ):
                                continue
                            all_stores_pure_bcast = True
                            for sbi in s_idxs_all:
                                _a, bm, bc, _brc, _bo = insns[sbi]
                                if re.search(r"\{%k[0-7]\}", bc.lower()):
                                    all_stores_pure_bcast = False
                                    break
                                bparts = _split_att_operands(bc[len(bm):].strip())
                                sz = _zmm_regs_in(bparts[0]) if len(bparts) >= 2 else []
                                pbin = pure_bcast_in[sbi]
                                if len(sz) != 1 or pbin is None or sz[0] not in pbin:
                                    all_stores_pure_bcast = False
                                    break
                            if not all_stores_pure_bcast:
                                continue

                            s_set = set(s_idxs_all)
                            all_reloads_verified = True
                            for rbi in r_idxs:
                                _a, bm, bc, _brc, _bo = insns[rbi]
                                bml = bm.lower().strip()
                                if re.search(r"\{%k[0-7]\}", bc.lower()):
                                    all_reloads_verified = False
                                    break
                                bparts = _split_att_operands(bc[len(bm):].strip())
                                dz = _zmm_regs_in(bparts[-1]) if len(bparts) >= 2 else []
                                if len(dz) != 1:
                                    all_reloads_verified = False
                                    break
                                if X86_QWORD_PTR_SETUP_MNEM_RE.match(bml):
                                    if not _reaches_only_ptr_array_stores(rbi, dz[0], s_set, require_ptr_setup=False):
                                        all_reloads_verified = False
                                        break
                                elif ZMM_STACK_MOVE_RE.match(bm):
                                    if not _reaches_only_ptr_array_stores(rbi, dz[0], s_set, require_ptr_setup=True):
                                        all_reloads_verified = False
                                        break
                                else:
                                    all_reloads_verified = False
                                    break
                            if all_reloads_verified:
                                exempt_ptr_array_idxs.update(s_idxs_loop)
                                exempt_ptr_array_idxs.update(r_idxs)

                        # 3. Read-only `vpaddq` base-pointer loads (slot NEVER written by `%zmm` in loop)
                        #    whose result feeds ONLY proven pointer-array stores
                        all_stored_slots = set(stored_by_idx.values())
                        for bi, (rr, roff) in reloaded_by_idx.items():
                            _a, bm, bc, _brc, _bo = insns[bi]
                            bml = bm.lower().strip()
                            if X86_QWORD_PTR_SETUP_MNEM_RE.match(bml) and not re.search(r"\{%k[0-7]\}", bc.lower()):
                                if not any(sr == rr and abs(soff - roff) < 64 for sr, soff in all_stored_slots):
                                    bparts = _split_att_operands(bc[len(bm):].strip())
                                    dz = _zmm_regs_in(bparts[-1]) if len(bparts) >= 2 else []
                                    if len(dz) == 1 and _reaches_only_ptr_array_stores(bi, dz[0], set(), require_ptr_setup=False):
                                        exempt_ptr_array_idxs.add(bi)

            # Contractual L1D scratch-buffer exemptions (strictly per-slot, fail-closed):
            # (A) Unrolled write-only callee-passed L1D stack scratch buffers (>= 4 contiguous
            #     64-byte slots starting at a base passed in %rdi..%r9 to a `call` in `lnodes`,
            #     with ZERO overlapping `%zmm` reads anywhere in the function — e.g. Clang -O3
            #     fully unrolling the 512 B Karatsuba lo/hi/xor buffers for `avx512_gf16_lane_mac`).
            if has_returning_call:
                call_arg_bases: Set[Tuple[str, int]] = set()
                for bi in body_idxs:
                    if insns[bi][1].lower() in ("call", "callq"):
                        vi_c = val_in[bi]
                        ex_c = exact_in[bi]
                        for arg_r in _X86_SYSV_ARG_GPRS:
                            vv = vi_c.get(arg_r)
                            if vv is not None and vv[0] == "STACK_INV":
                                call_arg_bases.add((vv[1], vv[2]))
                            ev = ex_c.get(arg_r)
                            if ev is not None:
                                call_arg_bases.add(ev)
                if call_arg_bases:
                    loop_zmm_stores: Dict[int, Tuple[str, int]] = {}
                    loop_zmm_reads: Set[Tuple[str, int]] = set()
                    loop_has_unres_inv_read = False
                    for bi in body_idxs:
                        _a, bm, bc, _brc, _bo = insns[bi]
                        if "%zmm" not in bc or EVEX_SCALAR_BROADCAST_OP_RE.search(bc) or SCALAR_BROADCAST_MNEM_RE.match(bm):
                            continue
                        bparts = _split_att_operands(bc[len(bm):].strip())
                        if len(bparts) < 2:
                            continue
                        vi_h = val_in[bi]
                        m_d = _parse_x86_mem_operand(bparts[-1])
                        if m_d is not None and ZMM_STACK_MOVE_RE.match(bm) and not re.search(r"\{%k[0-7]\}", bc.lower()):
                            sl = _resolve_x86_inv_stack_slot(m_d, vi_h)
                            if sl is not None:
                                loop_zmm_stores[bi] = sl
                        for sop in bparts[:-1]:
                            m_s = _parse_x86_mem_operand(sop)
                            if m_s is None:
                                continue
                            sl = _resolve_x86_inv_stack_slot(m_s, vi_h)
                            if sl is not None:
                                loop_zmm_reads.add(sl)
                            else:
                                _md, mb, mi, _ms = m_s
                                vb = vi_h.get(mb) if mb is not None else None
                                vi_r = vi_h.get(mi) if mi is not None else None
                                b_is = vb is not None and vb[0] in ("STACK_INV", "STACK_INV_SYM")
                                i_is = vi_r is not None and vi_r[0] in ("STACK_INV", "STACK_INV_SYM")
                                b_sc = (mb is None) or (vb is not None and vb[0] in ("SCALAR_CONST", "SCALAR_INV"))
                                i_sc = (mi is None) or (vi_r is not None and vi_r[0] in ("SCALAR_CONST", "SCALAR_INV"))
                                if (b_is and i_sc) or (i_is and b_sc):
                                    loop_has_unres_inv_read = True
                    if not loop_has_unres_inv_read and loop_zmm_stores:
                        all_reads = fn_zmm_read_slots | loop_zmm_reads
                        for ar, aoff in call_arg_bases:
                            cand_by_off: Dict[int, List[int]] = {}
                            for bi, (sr, soff) in loop_zmm_stores.items():
                                if sr == ar and aoff <= soff < aoff + 2048 and ((soff - aoff) % 64) == 0:
                                    cand_by_off.setdefault(soff, []).append(bi)
                            contig = 0
                            while (aoff + contig * 64) in cand_by_off:
                                contig += 1
                            if contig >= 4:
                                span_hi = aoff + contig * 64
                                if not any(rr == ar and (aoff - 63) <= roff < span_hi for rr, roff in all_reads):
                                    for k_i in range(contig):
                                        exempt_ptr_array_idxs.update(cand_by_off[aoff + k_i * 64])

            # (B) GCC 2x-unrolled odd-vector peel of element [0] from a read-only stepped L1D
            #     stack scratch buffer (ZERO overlapping `%zmm` stores anywhere in the function,
            #     and an inner stepped `STACK_VAR` `%zmm` load loop immediately starting at
            #     `(sr, soff + 64)` — e.g. `clay_encode_fused_pair_q4_avx512` OR-reduction).
            peeled_l1d_read_slots: Set[Tuple[str, int]] = set()
            for inner_l in nat_loops:
                if inner_l == lnodes or not inner_l.issubset(lnodes):
                    continue
                inner_out_preds = [
                    p for bi in inner_l for p in radj[bi]
                    if p not in inner_l and p in lnodes and visited_fn[p]
                ]
                if not inner_out_preds:
                    continue
                stepped_regs: Set[str] = set()
                for ii in inner_l:
                    _ia, im, ic, _irc, _io = insns[ii]
                    if "%zmm" not in ic or not ZMM_STACK_MOVE_RE.match(im):
                        continue
                    iparts = _split_att_operands(ic[len(im):].strip())
                    if len(iparts) != 2 or _parse_x86_mem_operand(iparts[1]) is not None:
                        continue
                    im_src = _parse_x86_mem_operand(iparts[0])
                    if im_src is not None and im_src[1] is not None and im_src[2] is None:
                        vb = val_in[ii].get(im_src[1])
                        if vb is not None and vb[0] == "STACK_VAR":
                            stepped_regs.add(im_src[1])
                for sreg in stepped_regs:
                    for p in inner_out_preds:
                        ex_p = exact_in[p].get(sreg)
                        if ex_p is not None:
                            peeled_l1d_read_slots.add((ex_p[0], ex_p[1] - 64))
                        vv_p = val_in[p].get(sreg)
                        if vv_p is not None and vv_p[0] == "STACK_INV":
                            peeled_l1d_read_slots.add((vv_p[1], vv_p[2] - 64))
            if peeled_l1d_read_slots:
                for bi in body_idxs:
                    if bi in exempt_ptr_array_idxs:
                        continue
                    _a, bm, bc, _brc, _bo = insns[bi]
                    if "%zmm" not in bc or not ZMM_STACK_MOVE_RE.match(bm):
                        continue
                    bparts = _split_att_operands(bc[len(bm):].strip())
                    if len(bparts) != 2 or _parse_x86_mem_operand(bparts[1]) is not None:
                        continue
                    sl = _resolve_x86_inv_stack_slot(_parse_x86_mem_operand(bparts[0]), val_in[bi])
                    if sl is not None and sl in peeled_l1d_read_slots:
                        sr, soff = sl
                        if not any(wr == sr and abs(woff - soff) < 64 for wr, woff in fn_zmm_write_slots):
                            exempt_ptr_array_idxs.add(bi)

            for i in body_idxs:
                if i in exempt_ptr_array_idxs:
                    continue
                addr, mnem, code, _raw_code, orig = insns[i]
                if addr in seen_addrs or "%zmm" not in code:
                    continue
                is_scalar_bcast = bool(EVEX_SCALAR_BROADCAST_OP_RE.search(code)) or bool(
                    SCALAR_BROADCAST_MNEM_RE.match(mnem)
                )
                if is_scalar_bcast:
                    continue
                is_stack_spill = False
                vi_map = val_in[i]
                for mp in re.finditer(r"\(([^)]+)\)", code):
                    mtoks = [t.strip() for t in mp.group(1).split(",")]
                    breg = _norm_x86_gpr(mtoks[0]) if mtoks and mtoks[0] else None
                    ireg = _norm_x86_gpr(mtoks[1]) if len(mtoks) >= 2 and mtoks[1] else None
                    vb = vi_map.get(breg) if breg is not None else None
                    vi = vi_map.get(ireg) if ireg is not None else None
                    b_inv_stack = vb is not None and vb[0] in ("STACK_INV", "STACK_INV_SYM")
                    i_inv_stack = vi is not None and vi[0] in ("STACK_INV", "STACK_INV_SYM")
                    b_inv_scalar = (breg is None) or (vb is not None and vb[0] in ("SCALAR_CONST", "SCALAR_INV"))
                    i_inv_scalar = (ireg is None) or (vi is not None and vi[0] in ("SCALAR_CONST", "SCALAR_INV"))
                    if (b_inv_stack and i_inv_scalar) or (i_inv_stack and b_inv_scalar):
                        is_stack_spill = True
                        break
                if is_stack_spill:
                    seen_addrs.add(addr)
                    spills.append((fn_name, orig))
    return spills

def detect_elf_machine(path: Path) -> Optional[int]:
    if not path.is_file():
        return None
    hdr = path.read_bytes()[:20]
    if len(hdr) < 20 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
        return None
    return int.from_bytes(hdr[18:20], "little")


def verify_arm64_rel_elf(path: Path) -> bool:
    if not path.is_file():
        return False
    hdr = path.read_bytes()[:20]
    if len(hdr) < 20 or hdr[:4] != b"\x7fELF":
        return False
    ei_class = hdr[4]
    ei_data = hdr[5]
    e_type = int.from_bytes(hdr[16:18], "little")
    e_machine = int.from_bytes(hdr[18:20], "little")
    return ei_class == 2 and ei_data == 1 and e_type == 1 and e_machine == 183


def verify_arm64_linked_elf(path: Path) -> Optional[str]:
    if not path.is_file():
        return "file does not exist"
    hdr = path.read_bytes()[:20]
    if len(hdr) < 20 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
        return "not a 64-bit little-endian ELF binary"
    e_type = int.from_bytes(hdr[16:18], "little")
    e_machine = int.from_bytes(hdr[18:20], "little")
    if e_machine != 183:
        return f"not an EM_AARCH64 (183) ELF binary (e_machine={e_machine})"
    if e_type not in (2, 3):
        return f"expected linked ET_EXEC/ET_DYN ELF binary, got e_type={e_type}"
    return None


FAT_MACHO_MAGICS = (0xCAFEBABE, 0xCAFEBABF, 0xBEBAFECA, 0xBFBAFECA)


def is_fat_macho(header: bytes) -> bool:
    """32-bit or 64-bit universal/fat Mach-O magic in either byte order."""
    return len(header) >= 4 and struct.unpack_from(">I", header)[0] in FAT_MACHO_MAGICS


def is_mach_arm64(header: bytes) -> bool:
    """Thin little-endian MH_MAGIC_64 and CPU_TYPE_ARM64, independent of host."""
    return len(header) >= 8 and struct.unpack_from("<II", header) == (0xFEEDFACF, 0x0100000C)


def find_arm64_objdump() -> Optional[str]:
    for cand in (
        "llvm-objdump-20",
        "llvm-objdump",
        "llvm-objdump-19",
        "llvm-objdump-18",
        "aarch64-linux-gnu-objdump",
        "aarch64-none-elf-objdump",
    ):
        found = shutil.which(cand)
        if found is not None:
            return found
    return shutil.which("objdump") if platform.machine() == "aarch64" and sys.platform == "linux" else None


def arm64_objdump_cmd(dis_tool: str, target: Path, with_relocs: bool = False) -> List[str]:
    cmd = [dis_tool, "-dr" if with_relocs else "-d", "-C"]
    if "llvm-objdump" in Path(dis_tool).name:
        cmd.extend(["--mattr=+all", "--no-symbolic-operands"])
    cmd.append(str(target))
    return cmd


def parse_arm64_branch_target(mnem: str, raw_operands: str) -> Optional[int]:
    m = mnem.lower().strip()
    ops = raw_operands.split("//")[0].strip()
    if m == "b" or (m.startswith("b.") and not m.startswith("bc.")):
        mb = re.match(r"^(?:0x)?([0-9a-fA-F]+)\b", ops)
        return int(mb.group(1), 16) if mb else None
    if m in ("cbz", "cbnz"):
        mb = re.match(r"^[^,]+,\s*(?:0x)?([0-9a-fA-F]+)\b", ops)
        return int(mb.group(1), 16) if mb else None
    if m in ("tbz", "tbnz"):
        mb = re.match(r"^[^,]+,\s*#?[^,]+,\s*(?:0x)?([0-9a-fA-F]+)\b", ops)
        return int(mb.group(1), 16) if mb else None
    return None


def _find_cyclic_sccs(adj: Sequence[Sequence[int]]) -> List[List[int]]:
    """Iterative Tarjan SCC returning all cyclic strongly connected components."""
    n = len(adj)
    indices = [-1] * n
    lowlink = [0] * n
    onstack = [False] * n
    tarjan_stack: List[int] = []
    call_stack: List[Tuple[int, int]] = []
    cur_index = 0
    cyclic: List[List[int]] = []

    for start in range(n):
        if indices[start] != -1:
            continue
        indices[start] = lowlink[start] = cur_index
        cur_index += 1
        tarjan_stack.append(start)
        onstack[start] = True
        call_stack.append((start, 0))

        while call_stack:
            v, ei = call_stack[-1]
            nbrs = adj[v]
            if ei < len(nbrs):
                call_stack[-1] = (v, ei + 1)
                w = nbrs[ei]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = cur_index
                    cur_index += 1
                    tarjan_stack.append(w)
                    onstack[w] = True
                    call_stack.append((w, 0))
                elif onstack[w]:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: List[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        onstack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) > 1 or (len(comp) == 1 and comp[0] in adj[comp[0]]):
                        comp.sort()
                        cyclic.append(comp)
    cyclic.sort(key=lambda c: c[0])
    return cyclic


_CALLER_CLOBBERED_ARM64_GPRS = frozenset(f"x{r}" for r in range(19))
_ARM64_GPR_NO_WRITE_PREFIXES = (
    "str", "stp", "stur", "stlr", "st1", "st2", "st3", "st4",
    "cmp", "cmn", "tst", "ccmp", "ccmn", "cbz", "cbnz", "tbz", "tbnz", "prfm",
)
_ARM64_GPR_NO_WRITE_EXACT = frozenset({
    "br", "braa", "brab", "braaz", "brabz",
    "ret", "retaa", "retab", "b", "brk", "hlt", "udf", "eret",
    "nop", "hint", "dmb", "dsb", "isb", "msr",
})


def _norm_arm64_gpr(tok: str) -> Optional[str]:
    t = tok.strip().lower()
    if t == "sp":
        return "sp"
    if t in ("fp", "x29", "w29"):
        return "x29"
    m = re.match(r"^[wx]([0-9]|[12][0-9]|30)$", t)
    return f"x{m.group(1)}" if m else None


def _norm_arm64_reg_head(part: str) -> Optional[str]:
    s = part.strip()
    if not s:
        return None
    head = re.split(r"[\s,]+", s)[0]
    return _norm_arm64_gpr(head)


def _parse_arm64_imm(tok: str) -> Optional[int]:
    s = tok.strip().lstrip("#").strip()
    if not s:
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


_ALL_ARM64_GPRS = tuple(f"x{r}" for r in range(31))


def _parse_arm64_shifted_imm(parts_tail: Sequence[str]) -> Optional[int]:
    """Parse `#imm` or `#imm, lsl #shift` (e.g., `sub sp, sp, #1, lsl #12` -> 4096)."""
    if not parts_tail:
        return None
    imm_v = _parse_arm64_imm(parts_tail[0])
    if imm_v is None:
        return None
    if len(parts_tail) >= 2:
        m_sh = re.match(r"^lsl\s+#?(\d+|0x[0-9a-fA-F]+)$", parts_tail[1].strip())
        if m_sh:
            sh = int(m_sh.group(1), 0)
            if 0 <= sh <= 63:
                return imm_v << sh
            return None
        return None
    return imm_v


def _arm64_apply_reg_mod(vals: Set[int], mod_parts: Sequence[str], cap: int = 8) -> Optional[Set[int]]:
    """Apply optional ARM64 shift/extend modifier (`lsl #s`, `lsr #s`, `asr #s`, `uxtw #s`, `sxtw #s`, etc.)."""
    if not mod_parts:
        return set(vals)
    mod_s = " ".join(p.strip().lower() for p in mod_parts if p.strip())
    if not mod_s:
        return set(vals)
    m = re.match(
        r"^(lsl|lsr|asr|uxtb|uxth|uxtw|uxtx|sxtb|sxth|sxtw|sxtx)(?:\s+#?(\d+|0x[0-9a-fA-F]+))?$",
        mod_s,
    )
    if not m:
        return None
    op = m.group(1)
    sh = int(m.group(2), 0) if m.group(2) is not None else 0
    if not (0 <= sh <= 63):
        return None
    out: Set[int] = set()
    for v in vals:
        if op == "lsl":
            nv = v << sh
        elif op == "lsr":
            nv = (v & 0xFFFFFFFFFFFFFFFF) >> sh
        elif op == "asr":
            nv = _to_s64(v) >> sh
        elif op == "uxtb":
            nv = (v & 0xFF) << sh
        elif op == "uxth":
            nv = (v & 0xFFFF) << sh
        elif op == "uxtw":
            nv = (v & 0xFFFFFFFF) << sh
        elif op == "uxtx":
            nv = v << sh
        elif op == "sxtb":
            b = v & 0xFF
            nv = (b - 256 if b >= 128 else b) << sh
        elif op == "sxth":
            h = v & 0xFFFF
            nv = (h - 65536 if h >= 32768 else h) << sh
        elif op == "sxtw":
            nv = _to_s32(v) << sh
        else:
            nv = _to_s64(v) << sh
        out.add(nv)
        if len(out) > cap:
            return None
    return out


def _parse_arm64_mem_slot(
    ops_clean: str,
    cur_ci: Optional[Dict[str, Optional[Set[int]]]] = None,
) -> Optional[Tuple[str, Set[int], bool, int]]:
    """Parse `[breg]`, `[breg, #imm]`, `[breg, #imm]!`, `[breg], #imm`, or constant-tracked
    register-offset `[breg, xIdx{, mod}]` for ANY GPR base.
    Returns `(breg, offsets_set, is_pre_index, post_delta)`."""
    m = re.search(r"\[([^\]]+)\](!)?(?:\s*,\s*(#?[-+0-9a-fA-FxX]+))?", ops_clean)
    if not m:
        return None
    inner = [t.strip() for t in m.group(1).split(",") if t.strip()]
    if not inner or len(inner) > 3:
        return None
    breg = _norm_arm64_gpr(inner[0])
    if breg is None:
        return None
    offs: Set[int] = {0}
    if len(inner) >= 2:
        parsed = _parse_arm64_imm(inner[1])
        if parsed is not None:
            if len(inner) > 2:
                return None
            offs = {parsed}
        else:
            if m.group(2) or m.group(3):
                return None
            ireg = _norm_arm64_gpr(inner[1])
            if ireg is None or cur_ci is None:
                return None
            cvals = cur_ci.get(ireg)
            if not cvals:
                return None
            mod_parts = inner[2:]
            if not mod_parts and inner[1].strip().lower().startswith("w"):
                mod_parts = ["uxtw"]
            modded = _arm64_apply_reg_mod(cvals, mod_parts, cap=8)
            if not modded:
                return None
            return (breg, modded, False, 0)
    is_pre = bool(m.group(2))
    post_tok = m.group(3)
    if is_pre:
        off0 = next(iter(offs))
        return (breg, offs, True, off0)
    if post_tok is not None:
        pdelta = _parse_arm64_imm(post_tok)
        if pdelta is None:
            return None
        return (breg, offs, False, pdelta)
    return (breg, offs, False, 0)


def _arm64_merge_int_set(
    dst: Dict[str, Optional[Set[int]]],
    key: str,
    val: Optional[Set[int]],
    cap: int = 8,
) -> bool:
    """Monotone join on bounded integer sets (`None` = widened TOP). Returns True if changed."""
    if key not in dst:
        dst[key] = None if val is None else set(val)
        return True
    cur = dst[key]
    if cur is None:
        return False
    if val is None:
        dst[key] = None
        return True
    if val.issubset(cur):
        return False
    merged = cur | val
    if len(merged) > cap:
        dst[key] = None
    else:
        dst[key] = merged
    return True


def _arm64_is_align_mask_val(v: int) -> bool:
    return (v < 0) or (v >= (1 << 32))


def scan_arm64_hot_loop_q_spills(
    func_insns: Sequence[Tuple[str, Sequence[Tuple[int, str, str, str, str]]]],
) -> List[Tuple[str, str]]:
    """Detect Q/V/D vector stack spills/reloads (direct sp/x29, register-offset/aligned/csel/cinc
    SP-derived GPR aliases, and canonical frame-relative saved/reloaded stack-slot pointers across
    equivalent bases like sp, x29, x27) across all cyclic NEON loops."""
    spills: List[Tuple[str, str]] = []
    for fn_name, insns in func_insns:
        n = len(insns)
        if n == 0:
            continue
        addr_to_idx = {ins[0]: idx for idx, ins in enumerate(insns)}

        # Fixpoint propagation of intra-function `adr xN, <target>` labels through b/cond/mov/
        # identity-or-offset arithmetic (`add x10, x10, #0`), csel, stack save/reload (`str`/`ldr`/
        # `stur`/`ldur`/`stp`/`ldp`, incl. `[sp, x9]`), and `br xN` so multi-hop indirect loops
        # converge cleanly with zero spurious fallthrough edges.
        adr_map: List[Dict[str, Set[int]]] = [{} for _ in range(n)]
        adr_slots: List[Dict[int, Set[int]]] = [{} for _ in range(n)]
        adr_sp_ex: List[Dict[str, Optional[Set[int]]]] = [{} for _ in range(n)]
        adr_ci: List[Dict[str, Optional[Set[int]]]] = [{} for _ in range(n)]
        adr_visited: List[bool] = [False] * n
        adr_visited[0] = True
        adr_sp_ex[0] = {"sp": {0}}
        adr_changed = True
        while adr_changed:
            adr_changed = False
            for idx, (_addr, mnem, ops, raw_ops, _orig) in enumerate(insns):
                if not adr_visited[idx]:
                    continue
                ml = mnem.lower().strip()
                cur_adr: Dict[str, Set[int]] = {k: set(v) for k, v in adr_map[idx].items()}
                cur_aslots: Dict[int, Set[int]] = {k: set(v) for k, v in adr_slots[idx].items()}
                cur_asp: Dict[str, Optional[Set[int]]] = {
                    k: (None if v is None else set(v)) for k, v in adr_sp_ex[idx].items()
                }
                if "sp" not in cur_asp:
                    cur_asp["sp"] = {0}
                cur_aci: Dict[str, Optional[Set[int]]] = {
                    k: (None if v is None else set(v)) for k, v in adr_ci[idx].items()
                }
                clean_ops = re.sub(r"\{[^}]*\}", "VEC_LIST", ops.lower())
                parts = [p.strip() for p in clean_ops.split(",") if p.strip()]

                def _adr_shift_sp(r: str, delta: int) -> None:
                    if delta == 0:
                        return
                    ev = cur_asp.get(r)
                    if ev is not None:
                        sh = {o + delta for o in ev if -1048576 <= o + delta <= 1048576}
                        cur_asp[r] = sh if sh else None

                def _adr_store_slot(b_offs: Set[int], eff_offs: Set[int], rt: Optional[str], is_x64: bool) -> None:
                    slots = {o + eo for o in b_offs for eo in eff_offs if -1048576 <= o + eo <= 1048576}
                    if not slots:
                        return
                    if is_x64 and rt is not None and rt in cur_adr:
                        tset = cur_adr[rt]
                        if len(slots) == 1:
                            co = next(iter(slots))
                            if co in cur_aslots or len(cur_aslots) < 128:
                                cur_aslots[co] = set(tset)
                        else:
                            for co in slots:
                                if co in cur_aslots or len(cur_aslots) < 128:
                                    cur_aslots.setdefault(co, set()).update(tset)
                    elif len(slots) == 1:
                        cur_aslots.pop(next(iter(slots)), None)

                def _adr_load_slot(b_offs: Set[int], eff_offs: Set[int]) -> Optional[Set[int]]:
                    out_t: Set[int] = set()
                    for o in b_offs:
                        for eo in eff_offs:
                            co = o + eo
                            if co in cur_aslots:
                                out_t.update(cur_aslots[co])
                    return out_t if out_t else None

                if ml == "adr" and len(parts) >= 2:
                    rd = _norm_arm64_gpr(parts[0])
                    raw_p = raw_ops.split("//")[0].split(",")
                    if rd and len(raw_p) >= 2:
                        mt = re.match(r"^(?:0x)?([0-9a-fA-F]+)\b", raw_p[1].strip())
                        if mt:
                            t_addr = int(mt.group(1), 16)
                            if t_addr in addr_to_idx:
                                cur_adr[rd] = {addr_to_idx[t_addr]}
                            else:
                                cur_adr.pop(rd, None)
                        cur_asp.pop(rd, None)
                        cur_aci.pop(rd, None)
                elif ml in ("str", "stur") and len(parts) >= 2:
                    sinfo = _parse_arm64_mem_slot(clean_ops, cur_aci)
                    if sinfo is not None:
                        breg, boffs, is_pre, pdelta = sinfo
                        if is_pre:
                            _adr_shift_sp(breg, pdelta)
                        b_offs = cur_asp.get(breg)
                        if b_offs is not None:
                            rt = _norm_arm64_gpr(parts[0])
                            is_x64 = parts[0].startswith(("x", "fp", "sp"))
                            _adr_store_slot(b_offs, {0} if is_pre else boffs, rt, is_x64)
                        if not is_pre and pdelta != 0:
                            _adr_shift_sp(breg, pdelta)
                elif ml == "stp" and len(parts) >= 3:
                    sinfo = _parse_arm64_mem_slot(clean_ops, cur_aci)
                    if sinfo is not None:
                        breg, boffs, is_pre, pdelta = sinfo
                        if is_pre:
                            _adr_shift_sp(breg, pdelta)
                        b_offs = cur_asp.get(breg)
                        if b_offs is not None:
                            width = 4 if parts[0].startswith("w") else 8
                            eff0 = {0} if is_pre else boffs
                            eff1 = {eo + width for eo in eff0}
                            for pi, leff in ((0, eff0), (1, eff1)):
                                _adr_store_slot(b_offs, leff, _norm_arm64_gpr(parts[pi]), width == 8)
                        if not is_pre and pdelta != 0:
                            _adr_shift_sp(breg, pdelta)
                elif ml.startswith(("ldr", "ldur")) and len(parts) >= 2:
                    rd = _norm_arm64_gpr(parts[0])
                    sinfo = _parse_arm64_mem_slot(clean_ops, cur_aci)
                    is_x64_ld = ml in ("ldr", "ldur") and parts[0].startswith(("x", "fp"))
                    loaded_t: Optional[Set[int]] = None
                    if sinfo is not None:
                        breg, boffs, is_pre, pdelta = sinfo
                        if is_pre:
                            _adr_shift_sp(breg, pdelta)
                        b_offs = cur_asp.get(breg)
                        if is_x64_ld and b_offs is not None:
                            loaded_t = _adr_load_slot(b_offs, {0} if is_pre else boffs)
                        if not is_pre and pdelta != 0:
                            _adr_shift_sp(breg, pdelta)
                    if rd and rd != "sp":
                        cur_asp.pop(rd, None)
                        cur_aci.pop(rd, None)
                        if loaded_t:
                            cur_adr[rd] = loaded_t
                        else:
                            cur_adr.pop(rd, None)
                elif ml == "ldp" and len(parts) >= 3:
                    width = 4 if parts[0].startswith("w") else 8
                    sinfo = _parse_arm64_mem_slot(clean_ops, cur_aci)
                    lt0: Optional[Set[int]] = None
                    lt1: Optional[Set[int]] = None
                    if sinfo is not None:
                        breg, boffs, is_pre, pdelta = sinfo
                        if is_pre:
                            _adr_shift_sp(breg, pdelta)
                        b_offs = cur_asp.get(breg)
                        if width == 8 and b_offs is not None:
                            eff0 = {0} if is_pre else boffs
                            eff1 = {eo + width for eo in eff0}
                            lt0 = _adr_load_slot(b_offs, eff0)
                            lt1 = _adr_load_slot(b_offs, eff1)
                        if not is_pre and pdelta != 0:
                            _adr_shift_sp(breg, pdelta)
                    for pi, lt in ((0, lt0), (1, lt1)):
                        rd = _norm_arm64_gpr(parts[pi])
                        if rd and rd != "sp":
                            cur_asp.pop(rd, None)
                            cur_aci.pop(rd, None)
                            if lt:
                                cur_adr[rd] = lt
                            else:
                                cur_adr.pop(rd, None)
                elif ml == "mov" and len(parts) == 2:
                    rd = _norm_arm64_gpr(parts[0])
                    rs = _norm_arm64_reg_head(parts[1])
                    if rd:
                        if rs is not None:
                            if rs in cur_adr:
                                cur_adr[rd] = set(cur_adr[rs])
                            else:
                                cur_adr.pop(rd, None)
                            if rs in cur_asp and cur_asp[rs] is not None:
                                cur_asp[rd] = set(cur_asp[rs])
                            elif rd == "sp":
                                cur_asp["sp"] = None
                            else:
                                cur_asp.pop(rd, None)
                            if rs in cur_aci and cur_aci[rs] is not None:
                                cur_aci[rd] = set(cur_aci[rs])
                            else:
                                cur_aci.pop(rd, None)
                        else:
                            cur_adr.pop(rd, None)
                            if rd != "sp":
                                cur_asp.pop(rd, None)
                            imm_v = _parse_arm64_imm(parts[1])
                            if imm_v is not None and rd != "sp":
                                cur_aci[rd] = {imm_v}
                            else:
                                cur_aci.pop(rd, None)
                elif ml in ("movz", "movn") and len(parts) >= 2:
                    rd = _norm_arm64_gpr(parts[0])
                    if rd and rd != "sp":
                        cur_adr.pop(rd, None)
                        cur_asp.pop(rd, None)
                        imm_v = _parse_arm64_shifted_imm(parts[1:])
                        if imm_v is not None:
                            cur_aci[rd] = {~imm_v if ml == "movn" else imm_v}
                        else:
                            cur_aci.pop(rd, None)
                elif ml in ("add", "adds", "sub", "subs") and len(parts) >= 3:
                    rd = _norm_arm64_gpr(parts[0])
                    r1 = _norm_arm64_reg_head(parts[1])
                    r2 = _norm_arm64_reg_head(parts[2])
                    if rd:
                        is_add = ml.startswith("add")
                        # 1. Propagate `adr` target across identity (`#0`/`xzr`) or constant-offset add/sub
                        new_t: Optional[Set[int]] = None
                        if r1 and r1 in cur_adr:
                            deltas: Optional[Set[int]] = None
                            if r2 is None:
                                if parts[2].strip() in ("xzr", "wzr"):
                                    deltas = {0}
                                else:
                                    iv = _parse_arm64_shifted_imm(parts[2:])
                                    if iv is not None:
                                        deltas = {iv if is_add else -iv}
                            elif r2 in cur_aci and cur_aci[r2] is not None:
                                mv = _arm64_apply_reg_mod(cur_aci[r2], parts[3:], cap=4)
                                if mv is not None:
                                    deltas = mv if is_add else {-d for d in mv}
                            if deltas is not None:
                                st_set = {
                                    addr_to_idx[insns[ti][0] + d]
                                    for ti in cur_adr[r1]
                                    for d in deltas
                                    if (insns[ti][0] + d) in addr_to_idx
                                }
                                if st_set:
                                    new_t = st_set
                        elif is_add and r2 and r2 in cur_adr and len(parts) == 3:
                            deltas = None
                            if parts[1].strip() in ("xzr", "wzr"):
                                deltas = {0}
                            elif r1 and r1 in cur_aci and cur_aci[r1] is not None:
                                deltas = set(cur_aci[r1])
                            if deltas is not None:
                                st_set = {
                                    addr_to_idx[insns[ti][0] + d]
                                    for ti in cur_adr[r2]
                                    for d in deltas
                                    if (insns[ti][0] + d) in addr_to_idx
                                }
                                if st_set:
                                    new_t = st_set
                        if new_t:
                            cur_adr[rd] = new_t
                        else:
                            cur_adr.pop(rd, None)

                        # 2. Maintain canonical SP/FP offsets for stack save/reload of `adr` targets
                        new_asp: Optional[Set[int]] = None
                        if r1 and r1 in cur_asp and cur_asp[r1] is not None:
                            deltas_sp: Optional[Set[int]] = None
                            if r2 is None:
                                iv = _parse_arm64_shifted_imm(parts[2:])
                                if iv is not None:
                                    deltas_sp = {iv if is_add else -iv}
                            elif r2 in cur_aci and cur_aci[r2] is not None:
                                mv = _arm64_apply_reg_mod(cur_aci[r2], parts[3:], cap=4)
                                if mv is not None:
                                    deltas_sp = mv if is_add else {-d for d in mv}
                            if deltas_sp is not None:
                                sh = {o + d for o in cur_asp[r1] for d in deltas_sp if -1048576 <= o + d <= 1048576}
                                if sh and len(sh) <= 8:
                                    new_asp = sh
                        if new_asp is not None:
                            cur_asp[rd] = new_asp
                        elif rd == "sp":
                            cur_asp["sp"] = None
                        else:
                            cur_asp.pop(rd, None)
                        new_aci: Optional[Set[int]] = None
                        if new_t is None and new_asp is None and rd != "sp" and r1 and r1 in cur_aci and cur_aci[r1] is not None:
                            if r2 is None:
                                iv = _parse_arm64_shifted_imm(parts[2:])
                                if iv is not None:
                                    d_ci = iv if is_add else -iv
                                    res_ci = {v + d_ci for v in cur_aci[r1]}
                                    if len(res_ci) <= 4:
                                        new_aci = res_ci
                            elif r2 in cur_aci and cur_aci[r2] is not None:
                                mv = _arm64_apply_reg_mod(cur_aci[r2], parts[3:], cap=4)
                                if mv is not None:
                                    res_ci = {a + b if is_add else a - b for a in cur_aci[r1] for b in mv}
                                    if len(res_ci) <= 4:
                                        new_aci = res_ci
                        if new_aci is not None:
                            cur_aci[rd] = new_aci
                        else:
                            cur_aci.pop(rd, None)
                elif ml in ("orr", "eor") and len(parts) == 3:
                    rd = _norm_arm64_gpr(parts[0])
                    r1 = _norm_arm64_reg_head(parts[1])
                    r2 = _norm_arm64_reg_head(parts[2])
                    if rd and rd != "sp":
                        preserved: Optional[Set[int]] = None
                        if r1 and r1 in cur_adr and (parts[2].strip() in ("xzr", "wzr") or _parse_arm64_imm(parts[2]) == 0):
                            preserved = set(cur_adr[r1])
                        elif r2 and r2 in cur_adr and parts[1].strip() in ("xzr", "wzr"):
                            preserved = set(cur_adr[r2])
                        if preserved:
                            cur_adr[rd] = preserved
                        else:
                            cur_adr.pop(rd, None)
                        cur_asp.pop(rd, None)
                        if ml == "orr" and parts[1].strip() in ("xzr", "wzr"):
                            iv = _parse_arm64_imm(parts[2])
                            if iv is not None:
                                cur_aci[rd] = {iv}
                            else:
                                cur_aci.pop(rd, None)
                        else:
                            cur_aci.pop(rd, None)
                elif ml.startswith("csel") and len(parts) >= 4:
                    rd = _norm_arm64_gpr(parts[0])
                    r1 = _norm_arm64_reg_head(parts[1])
                    r2 = _norm_arm64_reg_head(parts[2])
                    if rd:
                        u_set = set(cur_adr.get(r1 or "", ())) | set(cur_adr.get(r2 or "", ()))
                        if u_set:
                            cur_adr[rd] = u_set
                        else:
                            cur_adr.pop(rd, None)
                        cur_asp.pop(rd, None)
                        cur_aci.pop(rd, None)
                elif ml in ("bl", "blr"):
                    for cg in _CALLER_CLOBBERED_ARM64_GPRS:
                        cur_adr.pop(cg, None)
                        cur_asp.pop(cg, None)
                        cur_aci.pop(cg, None)
                elif parts and ml not in _ARM64_GPR_NO_WRITE_EXACT and not ml.startswith(_ARM64_GPR_NO_WRITE_PREFIXES):
                    rd = _norm_arm64_gpr(parts[0])
                    if rd:
                        cur_adr.pop(rd, None)
                        if rd == "sp":
                            cur_asp["sp"] = None
                        else:
                            cur_asp.pop(rd, None)
                        cur_aci.pop(rd, None)

                succs: List[int] = []
                if ml in ("br", "braa", "brab", "braaz", "brabz"):
                    rb = _norm_arm64_reg_head(ops)
                    if rb and rb in cur_adr:
                        succs.extend(sorted(cur_adr[rb]))
                else:
                    if ml not in ("ret", "udf", "brk", "hlt", "eret", "retaa", "retab", "b"):
                        if not (ml == "bl" and _is_noreturn_callee(raw_ops)) and idx + 1 < n:
                            succs.append(idx + 1)
                    if not (
                        ml == "b"
                        and "<reloc:R_AARCH64_JUMP26:" in raw_ops
                        and "<reloc:R_AARCH64_JUMP26:.text" not in raw_ops
                    ):
                        tgt0 = parse_arm64_branch_target(ml, raw_ops)
                        if tgt0 is not None and tgt0 in addr_to_idx:
                            if not (ml == "b" and tgt0 == insns[idx][0] and "<reloc:" in raw_ops):
                                succs.append(addr_to_idx[tgt0])

                for w0 in succs:
                    if not adr_visited[w0]:
                        adr_visited[w0] = True
                        adr_changed = True
                    dest = adr_map[w0]
                    for k, v in cur_adr.items():
                        s_dst = dest.setdefault(k, set())
                        before = len(s_dst)
                        s_dst.update(v)
                        if len(s_dst) != before:
                            adr_changed = True
                    dest_sl = adr_slots[w0]
                    for sk, sv in cur_aslots.items():
                        if sk in dest_sl or len(dest_sl) < 128:
                            s_dst = dest_sl.setdefault(sk, set())
                            before = len(s_dst)
                            s_dst.update(sv)
                            if len(s_dst) != before:
                                adr_changed = True
                    for ek, ev in cur_asp.items():
                        if _arm64_merge_int_set(adr_sp_ex[w0], ek, ev, cap=8):
                            adr_changed = True
                    for ck, cv in cur_aci.items():
                        if _arm64_merge_int_set(adr_ci[w0], ck, cv, cap=4):
                            adr_changed = True

        adj: List[List[int]] = [[] for _ in range(n)]
        for idx, (addr, mnem, ops, raw_ops, _orig) in enumerate(insns):
            ml = mnem.lower().strip()
            if ml in ("ret", "udf", "brk", "hlt", "eret", "retaa", "retab"):
                continue
            if ml == "bl" and _is_noreturn_callee(raw_ops):
                continue
            if ml in ("br", "braa", "brab", "braaz", "brabz"):
                rb = _norm_arm64_reg_head(ops)
                if rb and rb in adr_map[idx]:
                    for t_idx in sorted(adr_map[idx][rb]):
                        adj[idx].append(t_idx)
                continue
            if ml == "b" and "<reloc:R_AARCH64_JUMP26:" in raw_ops and "<reloc:R_AARCH64_JUMP26:.text" not in raw_ops:
                continue
            tgt = parse_arm64_branch_target(ml, raw_ops)
            if tgt is not None and tgt in addr_to_idx:
                if not (ml == "b" and tgt == addr and "<reloc:" in raw_ops):
                    adj[idx].append(addr_to_idx[tgt])
            if ml != "b" and idx + 1 < n:
                adj[idx].append(idx + 1)

        cyclic_sccs = _find_cyclic_sccs(adj)
        if not cyclic_sccs:
            continue

        # Canonical FRAME-relative monotone forward dataflow:
        # - `may_sp[idx]`: GPRs that may hold an SP-derived pointer
        # - `may_non_sp[idx]`: GPRs that may hold a non-SP scalar/heap value (for sound `sub` at joins)
        # - `exact_off[idx]`: GPR -> bounded set of canonical FRAME-relative offsets (None = widened)
        # - `slot_val[idx]`: canonical FRAME-relative byte slot -> bounded set of saved canonical
        #                    FRAME-relative pointer offsets (None = SP pointer with unknown offset)
        # - `const_int[idx]`: GPR -> bounded set of known constant integers (for register-held masks & offsets)
        may_sp: List[Set[str]] = [set() for _ in range(n)]
        may_non_sp: List[Set[str]] = [set() for _ in range(n)]
        exact_off: List[Dict[str, Optional[Set[int]]]] = [{} for _ in range(n)]
        slot_val: List[Dict[int, Optional[Set[int]]]] = [{} for _ in range(n)]
        const_int: List[Dict[str, Optional[Set[int]]]] = [{} for _ in range(n)]

        may_sp[0] = {"sp"}
        may_non_sp[0] = set(_ALL_ARM64_GPRS)
        exact_off[0] = {"sp": {0}}

        changed = True
        while changed:
            changed = False
            for idx, (_addr, mnem, ops, _raw_ops, _orig) in enumerate(insns):
                if not may_sp[idx]:
                    continue
                cur_sp = set(may_sp[idx]) | {"sp"}
                cur_nsp = set(may_non_sp[idx])
                cur_nsp.discard("sp")
                cur_ex: Dict[str, Optional[Set[int]]] = {
                    k: (None if v is None else set(v)) for k, v in exact_off[idx].items()
                }
                if "sp" not in cur_ex:
                    cur_ex["sp"] = {0}
                cur_slots: Dict[int, Optional[Set[int]]] = {
                    k: (None if v is None else set(v)) for k, v in slot_val[idx].items()
                }
                cur_ci: Dict[str, Optional[Set[int]]] = {
                    k: (None if v is None else set(v)) for k, v in const_int[idx].items()
                }
                ml = mnem.lower().strip()

                def _kill_gpr(r: str) -> None:
                    if r == "sp":
                        return
                    cur_sp.discard(r)
                    cur_nsp.add(r)
                    cur_ex.pop(r, None)
                    cur_ci.pop(r, None)

                def _set_sp_gpr(r: str, ex_offs: Optional[Set[int]], also_non_sp: bool = False) -> None:
                    if r == "sp":
                        return
                    cur_sp.add(r)
                    if also_non_sp:
                        cur_nsp.add(r)
                    else:
                        cur_nsp.discard(r)
                    cur_ci.pop(r, None)
                    if ex_offs is not None and len(ex_offs) <= 8:
                        cur_ex[r] = set(ex_offs)
                    else:
                        cur_ex[r] = None

                def _shift_reg_ex(r: str, delta: int) -> None:
                    if delta == 0:
                        return
                    ev = cur_ex.get(r)
                    if ev is not None:
                        shifted = {o + delta for o in ev if -1048576 <= o + delta <= 1048576}
                        cur_ex[r] = shifted if shifted else None

                def _store_slot_sp(b_offs: Set[int], eff_offs: Set[int], rt: Optional[str], is_x64: bool) -> None:
                    slots = {o + eo for o in b_offs for eo in eff_offs if -1048576 <= o + eo <= 1048576}
                    if not slots:
                        return
                    if is_x64 and rt is not None and rt in cur_sp:
                        rt_ex = cur_ex.get(rt)
                        val = None if rt_ex is None else set(rt_ex)
                        if len(slots) == 1:
                            co = next(iter(slots))
                            if co in cur_slots or len(cur_slots) < 128:
                                cur_slots[co] = val
                        else:
                            for co in slots:
                                if co in cur_slots or len(cur_slots) < 128:
                                    _arm64_merge_int_set(cur_slots, co, val, cap=8)
                    elif len(slots) == 1:
                        cur_slots.pop(next(iter(slots)), None)

                def _load_slot_sp(b_offs: Set[int], eff_offs: Set[int]) -> Tuple[bool, Optional[Set[int]]]:
                    hits = [o + eo for o in b_offs for eo in eff_offs if (o + eo) in cur_slots]
                    if not hits:
                        return (False, None)
                    merged: Optional[Set[int]] = set()
                    for co in hits:
                        sv = cur_slots[co]
                        if sv is None:
                            merged = None
                            break
                        assert merged is not None
                        merged |= sv
                        if len(merged) > 8:
                            merged = None
                            break
                    return (True, merged)

                if ml in ("bl", "blr"):
                    for cg in _CALLER_CLOBBERED_ARM64_GPRS:
                        _kill_gpr(cg)
                else:
                    clean_ops = re.sub(r"\{[^}]*\}", "VEC_LIST", ops.lower())
                    parts = [p.strip() for p in clean_ops.split(",") if p.strip()]
                    if ml in ("str", "stur") and len(parts) >= 2:
                        sinfo = _parse_arm64_mem_slot(clean_ops, cur_ci)
                        if sinfo is not None:
                            breg, boffs, is_pre, pdelta = sinfo
                            if is_pre:
                                _shift_reg_ex(breg, pdelta)
                            b_offs = cur_ex.get(breg)
                            if b_offs is not None and breg in cur_sp:
                                rt = _norm_arm64_gpr(parts[0])
                                is_x64 = parts[0].startswith(("x", "fp", "sp"))
                                eff_offs = {0} if is_pre else boffs
                                _store_slot_sp(b_offs, eff_offs, rt, is_x64)
                            if not is_pre and pdelta != 0:
                                _shift_reg_ex(breg, pdelta)
                    elif ml == "stp" and len(parts) >= 3:
                        sinfo = _parse_arm64_mem_slot(clean_ops, cur_ci)
                        if sinfo is not None:
                            breg, boffs, is_pre, pdelta = sinfo
                            if is_pre:
                                _shift_reg_ex(breg, pdelta)
                            b_offs = cur_ex.get(breg)
                            if b_offs is not None and breg in cur_sp:
                                width = 4 if parts[0].startswith("w") else 8
                                eff0 = {0} if is_pre else boffs
                                eff1 = {eo + width for eo in eff0}
                                for pi, lane_offs in ((0, eff0), (1, eff1)):
                                    rt = _norm_arm64_gpr(parts[pi])
                                    _store_slot_sp(b_offs, lane_offs, rt, width == 8)
                            if not is_pre and pdelta != 0:
                                _shift_reg_ex(breg, pdelta)
                    elif ml.startswith(("ldr", "ldur")) and len(parts) >= 2:
                        rd = _norm_arm64_gpr(parts[0])
                        sinfo = _parse_arm64_mem_slot(clean_ops, cur_ci)
                        is_x64_load = ml in ("ldr", "ldur") and parts[0].startswith(("x", "fp"))
                        from_sp_slot = False
                        loaded_ex: Optional[Set[int]] = None
                        if sinfo is not None:
                            breg, boffs, is_pre, pdelta = sinfo
                            if is_pre:
                                _shift_reg_ex(breg, pdelta)
                            b_offs = cur_ex.get(breg)
                            eff_offs = {0} if is_pre else boffs
                            if is_x64_load and b_offs is not None and breg in cur_sp:
                                from_sp_slot, loaded_ex = _load_slot_sp(b_offs, eff_offs)
                            if not is_pre and pdelta != 0:
                                _shift_reg_ex(breg, pdelta)
                        if rd is not None and rd != "sp":
                            if from_sp_slot:
                                _set_sp_gpr(rd, loaded_ex, also_non_sp=True)
                            else:
                                _kill_gpr(rd)
                    elif ml == "ldp" and len(parts) >= 3:
                        width = 4 if parts[0].startswith("w") else 8
                        sinfo = _parse_arm64_mem_slot(clean_ops, cur_ci)
                        t0 = False
                        t1 = False
                        ex0: Optional[Set[int]] = None
                        ex1: Optional[Set[int]] = None
                        if sinfo is not None:
                            breg, boffs, is_pre, pdelta = sinfo
                            if is_pre:
                                _shift_reg_ex(breg, pdelta)
                            b_offs = cur_ex.get(breg)
                            eff0 = {0} if is_pre else boffs
                            eff1 = {eo + width for eo in eff0}
                            if width == 8 and b_offs is not None and breg in cur_sp:
                                t0, ex0 = _load_slot_sp(b_offs, eff0)
                                t1, ex1 = _load_slot_sp(b_offs, eff1)
                            if not is_pre and pdelta != 0:
                                _shift_reg_ex(breg, pdelta)
                        for pi, t_flag, ex_v in ((0, t0, ex0), (1, t1, ex1)):
                            rd = _norm_arm64_gpr(parts[pi])
                            if rd is not None and rd != "sp":
                                if t_flag:
                                    _set_sp_gpr(rd, ex_v, also_non_sp=True)
                                else:
                                    _kill_gpr(rd)
                    elif parts and ml not in _ARM64_GPR_NO_WRITE_EXACT and not ml.startswith(_ARM64_GPR_NO_WRITE_PREFIXES):
                        rd = _norm_arm64_gpr(parts[0])
                        if rd == "sp":
                            r1 = _norm_arm64_reg_head(parts[1]) if len(parts) >= 2 else None
                            r2 = _norm_arm64_reg_head(parts[2]) if len(parts) >= 3 else None
                            if ml == "mov" and len(parts) == 2 and r1 is not None:
                                if r1 in cur_sp and r1 in cur_ex and cur_ex[r1] is not None:
                                    cur_ex["sp"] = set(cur_ex[r1])
                                else:
                                    cur_ex["sp"] = None
                            elif ml in ("add", "adds", "sub", "subs") and len(parts) >= 3 and r1 is not None:
                                r1_ex = cur_ex.get(r1) if r1 in cur_sp else None
                                deltas_sp: Optional[Set[int]] = None
                                if r2 is None:
                                    imm_v = _parse_arm64_shifted_imm(parts[2:])
                                    if imm_v is not None:
                                        deltas_sp = {imm_v if ml.startswith("add") else -imm_v}
                                elif r2 not in cur_sp:
                                    c2 = cur_ci.get(r2)
                                    if c2 is not None:
                                        mv = _arm64_apply_reg_mod(c2, parts[3:], cap=8)
                                        if mv is not None:
                                            deltas_sp = mv if ml.startswith("add") else {-d for d in mv}
                                if r1_ex is not None and deltas_sp is not None:
                                    shifted = {
                                        o + d for o in r1_ex for d in deltas_sp
                                        if -1048576 <= o + d <= 1048576
                                    }
                                    cur_ex["sp"] = shifted if (shifted and len(shifted) <= 8) else None
                                else:
                                    cur_ex["sp"] = None
                            else:
                                cur_ex["sp"] = None
                        elif rd is not None and rd != "sp":
                            r1 = _norm_arm64_reg_head(parts[1]) if len(parts) >= 2 else None
                            r2 = _norm_arm64_reg_head(parts[2]) if len(parts) >= 3 else None
                            r3 = _norm_arm64_reg_head(parts[3]) if len(parts) >= 4 else None
                            is_sp_alias = False
                            also_nsp = True
                            new_ex: Optional[Set[int]] = None
                            new_ci: Optional[Set[int]] = None

                            if ml == "mov" and len(parts) == 2:
                                if r1 is not None:
                                    is_sp_alias = r1 in cur_sp
                                    also_nsp = r1 in cur_nsp
                                    if is_sp_alias and r1 in cur_ex and cur_ex[r1] is not None:
                                        new_ex = set(cur_ex[r1])
                                    if not is_sp_alias and r1 in cur_ci and cur_ci[r1] is not None:
                                        new_ci = set(cur_ci[r1])
                                else:
                                    imm_v = _parse_arm64_imm(parts[1])
                                    if imm_v is not None:
                                        new_ci = {imm_v}
                            elif ml in ("movz", "movn") and len(parts) >= 2:
                                imm_v = _parse_arm64_shifted_imm(parts[1:])
                                if imm_v is not None:
                                    new_ci = {~imm_v if ml == "movn" else imm_v}
                            elif ml == "movk" and len(parts) >= 2:
                                old_c = cur_ci.get(rd)
                                imm_v = _parse_arm64_imm(parts[1])
                                sh = 0
                                if len(parts) >= 3:
                                    m_sh = re.match(r"^lsl\s+#?(\d+|0x[0-9a-fA-F]+)$", parts[2].strip())
                                    sh = int(m_sh.group(1), 0) if m_sh else -1
                                if old_c is not None and imm_v is not None and sh in (0, 16, 32, 48):
                                    mask = ~(0xFFFF << sh)
                                    upd = {(v & mask) | ((imm_v & 0xFFFF) << sh) for v in old_c}
                                    if len(upd) <= 4:
                                        new_ci = upd
                            elif ml == "orr" and len(parts) == 3 and parts[1].strip() in ("xzr", "wzr"):
                                imm_v = _parse_arm64_imm(parts[2])
                                if imm_v is not None:
                                    new_ci = {imm_v}
                            elif ml in ("add", "adds") and len(parts) >= 3:
                                is_sp_alias = (r1 in cur_sp) or (r2 in cur_sp)
                                if r1 in cur_sp and r2 is None:
                                    also_nsp = r1 in cur_nsp
                                    imm_v = _parse_arm64_shifted_imm(parts[2:])
                                    r1_ex = cur_ex.get(r1)
                                    if imm_v is not None and r1_ex is not None:
                                        shifted = {o + imm_v for o in r1_ex if -1048576 <= o + imm_v <= 1048576}
                                        new_ex = shifted if shifted else None
                                elif r1 in cur_sp:
                                    also_nsp = r1 in cur_nsp
                                    if r2 is not None and r2 not in cur_sp:
                                        r1_ex = cur_ex.get(r1)
                                        c2 = cur_ci.get(r2)
                                        if r1_ex is not None and c2 is not None:
                                            d2 = _arm64_apply_reg_mod(c2, parts[3:], cap=8)
                                            if d2 is not None:
                                                shifted = {
                                                    o + d for o in r1_ex for d in d2
                                                    if -1048576 <= o + d <= 1048576
                                                }
                                                if shifted and len(shifted) <= 8:
                                                    new_ex = shifted
                                elif r2 in cur_sp:
                                    also_nsp = r2 in cur_nsp
                                    if r1 is not None and r1 not in cur_sp and len(parts) == 3:
                                        r2_ex = cur_ex.get(r2)
                                        c1 = cur_ci.get(r1)
                                        if r2_ex is not None and c1 is not None:
                                            shifted = {
                                                o + d for o in r2_ex for d in c1
                                                if -1048576 <= o + d <= 1048576
                                            }
                                            if shifted and len(shifted) <= 8:
                                                new_ex = shifted
                                elif r1 is not None:
                                    c1 = cur_ci.get(r1)
                                    if c1 is not None:
                                        if r2 is None:
                                            imm_v = _parse_arm64_shifted_imm(parts[2:])
                                            if imm_v is not None:
                                                res = {v + imm_v for v in c1}
                                                if len(res) <= 4:
                                                    new_ci = res
                                        else:
                                            c2 = cur_ci.get(r2)
                                            if c2 is not None:
                                                d2 = _arm64_apply_reg_mod(c2, parts[3:], cap=4)
                                                if d2 is not None:
                                                    res = {a + b for a in c1 for b in d2}
                                                    if len(res) <= 4:
                                                        new_ci = res
                            elif ml in ("sub", "subs") and len(parts) >= 3:
                                if r1 is not None and r1 == r2 and len(parts) == 3:
                                    is_sp_alias = False
                                    new_ci = {0}
                                else:
                                    r2_must_sp = (r2 is not None) and (r2 in cur_sp) and (r2 not in cur_nsp)
                                    is_sp_alias = (r1 in cur_sp) and (not r2_must_sp)
                                    if is_sp_alias and r1 is not None:
                                        also_nsp = (r1 in cur_nsp) or (r2 is not None and r2 in cur_sp)
                                        r1_ex = cur_ex.get(r1)
                                        if r2 is None:
                                            imm_v = _parse_arm64_shifted_imm(parts[2:])
                                            if imm_v is not None and r1_ex is not None:
                                                shifted = {o - imm_v for o in r1_ex if -1048576 <= o - imm_v <= 1048576}
                                                new_ex = shifted if shifted else None
                                        elif r2 not in cur_sp and r1_ex is not None:
                                            c2 = cur_ci.get(r2)
                                            if c2 is not None:
                                                d2 = _arm64_apply_reg_mod(c2, parts[3:], cap=8)
                                                if d2 is not None:
                                                    shifted = {
                                                        o - d for o in r1_ex for d in d2
                                                        if -1048576 <= o - d <= 1048576
                                                    }
                                                    if shifted and len(shifted) <= 8:
                                                        new_ex = shifted
                                    elif not is_sp_alias and r1 is not None:
                                        c1 = cur_ci.get(r1)
                                        if c1 is not None:
                                            if r2 is None:
                                                imm_v = _parse_arm64_shifted_imm(parts[2:])
                                                if imm_v is not None:
                                                    res = {v - imm_v for v in c1}
                                                    if len(res) <= 4:
                                                        new_ci = res
                                            else:
                                                c2 = cur_ci.get(r2)
                                                if c2 is not None:
                                                    d2 = _arm64_apply_reg_mod(c2, parts[3:], cap=4)
                                                    if d2 is not None:
                                                        res = {a - b for a in c1 for b in d2}
                                                        if len(res) <= 4:
                                                            new_ci = res
                            elif ml in ("lsl", "lsr", "asr") and len(parts) == 3 and r1 is not None:
                                c1 = cur_ci.get(r1)
                                if c1 is not None:
                                    imm_v = _parse_arm64_imm(parts[2])
                                    sh_vals = {imm_v} if imm_v is not None else (cur_ci.get(r2) if r2 is not None else None)
                                    if sh_vals is not None:
                                        res_s: Set[int] = set()
                                        for a in c1:
                                            for s in sh_vals:
                                                if 0 <= s <= 63:
                                                    if ml == "lsl":
                                                        res_s.add(a << s)
                                                    elif ml == "lsr":
                                                        res_s.add((a & 0xFFFFFFFFFFFFFFFF) >> s)
                                                    else:
                                                        res_s.add(_to_s64(a) >> s)
                                        if res_s and len(res_s) <= 4:
                                            new_ci = res_s
                            elif ml in ("and", "ands") and len(parts) == 3:
                                if r1 in cur_sp and r2 is None:
                                    imm_v = _parse_arm64_imm(parts[2])
                                    is_sp_alias = (imm_v is None) or _arm64_is_align_mask_val(imm_v)
                                    also_nsp = r1 in cur_nsp
                                elif r1 in cur_sp and r2 is not None:
                                    c2 = cur_ci.get(r2)
                                    if c2 is not None and any(_arm64_is_align_mask_val(v) for v in c2):
                                        is_sp_alias = True
                                        also_nsp = r1 in cur_nsp
                                elif r2 in cur_sp and r1 is not None:
                                    c1 = cur_ci.get(r1)
                                    if c1 is not None and any(_arm64_is_align_mask_val(v) for v in c1):
                                        is_sp_alias = True
                                        also_nsp = r2 in cur_nsp
                            elif ml in ("bic", "bics") and len(parts) == 3 and r1 in cur_sp:
                                if r2 is None:
                                    imm_v = _parse_arm64_imm(parts[2])
                                    is_sp_alias = (imm_v is not None) and (0 <= imm_v < (1 << 32))
                                    also_nsp = r1 in cur_nsp
                                else:
                                    c2 = cur_ci.get(r2)
                                    if c2 is not None and any(0 <= v < (1 << 32) for v in c2):
                                        is_sp_alias = True
                                        also_nsp = r1 in cur_nsp
                            elif ml in ("csel", "csinc", "csinv", "csneg") and len(parts) >= 4:
                                is_sp_alias = (r1 in cur_sp) or (r2 in cur_sp)
                                also_nsp = (r1 is None or r1 in cur_nsp) or (r2 is None or r2 in cur_nsp)
                                if ml == "csel" and r1 in cur_sp and r2 in cur_sp:
                                    e1 = cur_ex.get(r1)
                                    e2 = cur_ex.get(r2)
                                    if e1 is not None and e2 is not None and len(e1 | e2) <= 8:
                                        new_ex = e1 | e2
                            elif ml in ("cinc", "cinv", "cneg") and len(parts) >= 3:
                                is_sp_alias = r1 in cur_sp
                                also_nsp = r1 is None or r1 in cur_nsp
                            elif ml in ("madd", "msub", "smaddl", "smsubl", "umaddl", "umsubl") and len(parts) >= 4:
                                is_sp_alias = (r1 in cur_sp) or (r2 in cur_sp) or (r3 in cur_sp)
                                if r3 in cur_sp and r1 not in cur_sp and r2 not in cur_sp:
                                    also_nsp = r3 in cur_nsp
                                    r3_ex = cur_ex.get(r3)
                                    c1 = cur_ci.get(r1) if r1 is not None else None
                                    c2 = cur_ci.get(r2) if r2 is not None else None
                                    if r3_ex is not None and c1 is not None and c2 is not None:
                                        prods = {a * b for a in c1 for b in c2}
                                        sign_m = -1 if "sub" in ml else 1
                                        shifted = {
                                            o + sign_m * p_v for o in r3_ex for p_v in prods
                                            if -1048576 <= o + sign_m * p_v <= 1048576
                                        }
                                        if shifted and len(shifted) <= 8:
                                            new_ex = shifted
                                elif not is_sp_alias and r1 is not None and r2 is not None and r3 is not None:
                                    c1 = cur_ci.get(r1)
                                    c2 = cur_ci.get(r2)
                                    c3 = cur_ci.get(r3)
                                    if c1 is not None and c2 is not None and c3 is not None:
                                        sign_m = -1 if "sub" in ml else 1
                                        res = {c + sign_m * (a * b) for a in c1 for b in c2 for c in c3}
                                        if res and len(res) <= 4:
                                            new_ci = res
                            elif ml not in (
                                "mov", "movz", "movn", "movk",
                                "add", "adds", "sub", "subs",
                                "lsl", "lsr", "asr",
                                "and", "ands", "bic", "bics",
                                "csel", "csinc", "csinv", "csneg",
                            ):
                                if not (ml == "eor" and len(parts) == 3 and r1 is not None and r1 == r2):
                                    src_gprs = [_norm_arm64_reg_head(p_op) for p_op in parts[1:]]
                                    if any(sg is not None and sg in cur_sp for sg in src_gprs):
                                        is_sp_alias = True
                                        also_nsp = True

                            if is_sp_alias:
                                _set_sp_gpr(rd, new_ex, also_non_sp=also_nsp)
                            else:
                                _kill_gpr(rd)
                                if new_ci is not None:
                                    cur_ci[rd] = new_ci

                for w in adj[idx]:
                    b1 = len(may_sp[w])
                    may_sp[w] |= cur_sp
                    if len(may_sp[w]) != b1:
                        changed = True
                    b2 = len(may_non_sp[w])
                    may_non_sp[w] |= cur_nsp
                    if len(may_non_sp[w]) != b2:
                        changed = True
                    for sk, sv in cur_slots.items():
                        if sk in slot_val[w] or len(slot_val[w]) < 128:
                            if _arm64_merge_int_set(slot_val[w], sk, sv, cap=8):
                                changed = True
                    for ek, ev in cur_ex.items():
                        if _arm64_merge_int_set(exact_off[w], ek, ev, cap=8):
                            changed = True
                    for ck, cv in cur_ci.items():
                        if _arm64_merge_int_set(const_int[w], ck, cv, cap=4):
                            changed = True

        seen_idxs: Set[int] = set()
        for comp in cyclic_sccs:
            if not any(ARM64_Q_VEC_REG_RE.search(insns[idx][2].lower()) for idx in comp):
                continue
            for idx in comp:
                if idx in seen_idxs:
                    continue
                _addr, _mnem, ops, _raw_ops, orig = insns[idx]
                lops = ops.lower()
                if "[" not in lops or not ARM64_Q_VEC_REG_RE.search(lops):
                    continue
                is_stack_mem = False
                for mb in re.finditer(r"\[([^\]]+)\]", lops):
                    mtoks = [t.strip() for t in mb.group(1).split(",") if t.strip()]
                    norm_base = _norm_arm64_reg_head(mtoks[0]) if mtoks else None
                    norm_idx = _norm_arm64_reg_head(mtoks[1]) if len(mtoks) >= 2 else None
                    if (norm_base is not None and norm_base in may_sp[idx]) or (
                        norm_idx is not None and norm_idx in may_sp[idx]
                    ):
                        is_stack_mem = True
                        break
                if is_stack_mem:
                    seen_idxs.add(idx)
                    spills.append((fn_name, orig))
    return spills

def check_arm64_neon_instruction(mnem: str, operands: str) -> Optional[str]:
    m = mnem.lower().strip()
    ops = operands.lower().strip()
    if m in ("(bad)", "<unknown>", "udf", ".inst", ".word", ".byte"):
        return f"invalid/undefined ARM64 instruction {mnem}"
    base_m, _dot, m_suf = m.partition(".")
    if FORBIDDEN_ARM64_MNEM_RE.match(m) or FORBIDDEN_ARM64_MNEM_RE.match(base_m):
        return f"forbidden non-ARMv8.0-A instruction in portable NEON TU ({mnem})"
    if base_m == "hint":
        imm_v = _parse_arm64_imm(ops)
        if imm_v is None or imm_v not in (0, 1, 2, 3, 4, 5):
            return f"forbidden non-ARMv8.0-A hint instruction in portable NEON TU ({mnem} {operands})"
    if base_m in ("pmull", "pmull2"):
        expected_src = ".8b" if base_m == "pmull" else ".16b"
        op_parts = [p.strip() for p in ops.split(",")]
        elf_ok = (
            not m_suf
            and len(op_parts) == 3
            and op_parts[0].endswith(".8h")
            and op_parts[1].endswith(expected_src)
            and op_parts[2].endswith(expected_src)
        )
        macho_ok = (
            m_suf in ("8h", expected_src[1:])
            and len(op_parts) == 3
            and all(re.match(r"^v(?:[0-9]|[12][0-9]|3[01])$", p_op) for p_op in op_parts)
        )
        if not (elf_ok or macho_ok):
            return f"forbidden FEAT_PMULL 64-bit polynomial multiply in portable NEON TU ({mnem} {operands})"
    if ARM64_FP16_ARITH_MNEM_RE.match(base_m) and (
        ARM64_FP16_OPERAND_RE.search(ops) or m_suf in ("h", "2h", "4h", "8h")
    ):
        return f"forbidden ARMv8.2-A FEAT_FP16 arithmetic instruction in portable NEON TU ({mnem} {operands})"
    if m.startswith("bc."):
        return f"forbidden ARMv8.8-A FEAT_HBC branch in portable NEON TU ({mnem} {operands})"
    if ARM64_CSSC_GPR_MNEM_RE.match(base_m) and ARM64_GPR_OPERAND_RE.search(ops):
        return f"forbidden ARMv8.9-A FEAT_CSSC scalar GPR instruction in portable NEON TU ({mnem} {operands})"
    if base_m in ("sys", "sysl", "at", "tlbi", "cfp", "dvp", "cpp", "brb", "trcit", "cosp") or base_m.startswith("gcs"):
        return f"forbidden raw/privileged system instruction in portable NEON TU ({mnem} {operands})"
    if base_m == "dc":
        dc_op = ops.split(",", 1)[0].strip()
        if dc_op not in ("civac", "cvac", "cvau", "zva"):
            return f"forbidden non-EL0/non-ARMv8.0-A data-cache maintenance op in portable NEON TU ({mnem} {operands})"
    if base_m == "ic":
        ic_op = ops.split(",", 1)[0].strip()
        if ic_op != "ivau":
            return f"forbidden non-EL0 instruction-cache maintenance op in portable NEON TU ({mnem} {operands})"
    if base_m in ("mrs", "msr"):
        if ARM64_RNG_SYSREG_RE.search(ops):
            return f"forbidden ARMv8.5-A FEAT_RNG system register access in portable NEON TU ({mnem} {operands})"
        if re.search(r"\bs[0-3]_[0-7]_c\d+_c\d+_[0-7]\b", ops) or re.search(
            r"\b(?:zcr_el[0-3]|smcr_el[0-3]|svcr|id_aa64zfr0_el1|id_aa64smfr0_el1|dit|pan|uao|ssbs|tco|allint)\b",
            ops,
        ):
            return f"forbidden extension/unnamed system register access in portable NEON TU ({mnem} {operands})"
    if FORBIDDEN_ARM64_SVE_REG_RE.search(ops):
        return f"forbidden SVE/SME register operand in portable NEON TU ({mnem} {operands})"
    return None


SVE2_LEAF_ALLOWED_OPS = frozenset((
    "add adds and b b.eq b.ne b.lo b.cc b.hs b.cs b.hi b.le b.lt b.ge b.gt b.ls "
    "cbz cbnz cmp cmplt cset eor eor3 eorv fmov incb inch incd index ld1b ld1h "
    "ld1d ld1rqb ldp ldr ldrb ldrh lsl lsr mov movprfx neg nop orr orv ptest ptrue "
    "ret smin sqsub st1b st1d st2b stp str sub subs sxtb sxtw tbl tbnz tbz trn1 trn2 "
    "whilelo cntb cnth cntd addvl rdvl ubfx uxtb uxth"
).split())


def check_arm64_instruction_for_tier(tier: str, mnem: str, operands: str) -> Optional[str]:
    m = mnem.lower().strip()
    ops = operands.lower().strip()
    if (
        m in ("(bad)", "<unknown>", "udf")
        or m.startswith(".")
        or "<unknown>" in ops
        or "undefined" in ops
    ):
        return f"invalid/undecoded ARM64 instruction {mnem}"
    if tier == "MACH_HOST":
        return None
    if tier == "ARM_SVE2":
        if m not in SVE2_LEAF_ALLOWED_OPS or re.search(r"\b(?:w?sp|fp|x29|za|zt0)\b", ops):
            return f"forbidden SVE2 leaf instruction or stack access ({mnem} {operands})"
        return None
    base_m, _dot, m_suf = m.partition(".")
    if not FORBIDDEN_ARM64_SVE_REG_RE.search(ops):
        if tier == "ARM_PMULL" and base_m in ("pmull", "pmull2"):
            expected_src64 = ".1d" if base_m == "pmull" else ".2d"
            op_parts64 = [p.strip() for p in ops.split(",")]
            elf64_ok = (
                not m_suf
                and len(op_parts64) == 3
                and op_parts64[0].endswith(".1q")
                and op_parts64[1].endswith(expected_src64)
                and op_parts64[2].endswith(expected_src64)
            )
            macho64_ok = (
                m_suf in ("1q", expected_src64[1:])
                and len(op_parts64) == 3
                and all(re.match(r"^v(?:[0-9]|[12][0-9]|3[01])$", p_op) for p_op in op_parts64)
            )
            if elf64_ok or macho64_ok:
                return None
        if tier == "ARM_SHA2" and base_m in ("sha256h", "sha256h2", "sha256su0", "sha256su1"):
            return None
        if tier == "ARM_SHA3" and base_m in ("eor3", "bcax"):
            return None
    base_err = check_arm64_neon_instruction(mnem, operands)
    if base_err is not None:
        return base_err
    if tier in ("BASELINE", "SCALAR"):
        if re.search(r"\b(?:fpcr|fpsr)\b", ops):
            return f"FPCR/FPSR system register forbidden in ARM64 -mgeneral-regs-only {tier} TU ('{mnem} {operands}')"
        # In GNU objdump, PC-relative branch/adr target addresses omit 0x (e.g. `b b14`, `cbz w0, d10`,
        # `tbz w0, #0, d10`, `adr x0, b20`), whose hex digits can look like b0..b31 / d0..d31 / s0..s31.
        if m in ("b", "bl") or m.startswith("b."):
            return None
        if m in ("cbz", "cbnz", "tbz", "tbnz", "adr", "adrp") and "," in ops:
            ops = ops.rsplit(",", 1)[0].strip()
        if ARM64_FP_SIMD_REG_RE.search(ops):
            return f"FP/NEON/SIMD register forbidden in ARM64 -mgeneral-regs-only {tier} TU ('{mnem} {operands}')"
    return None



def audit_sve2_leaf(obj: Path) -> List[str]:
    """Small Linux leaf only. Reject calls, stack traffic, unknown opcodes and SME."""
    text = subprocess.check_output(["objdump", "-d", str(obj)], text=True)
    if "file format elf64-littleaarch64" not in text:
        return [f"{obj}: expected Linux AArch64 object"]
    seen = set()
    for row in text.splitlines():
        match = re.match(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+(\S+)(.*)", row)
        if not match:
            continue
        op, args = match[2], match[3].split("<", 1)[0]
        if op not in SVE2_LEAF_ALLOWED_OPS or re.search(r"\b(?:w?sp|fp|x29|za|zt0)\b", args):
            return [f"{obj}: forbidden SVE2 leaf instruction or stack access: {row.strip()}"]
        seen.add(op)
    required = set("eor3 ret tbl".split())
    return [] if required <= seen else [f"{obj}: missing SVE2 operations {sorted(required - seen)}"]


def audit_arm64_tu_object(
    obj_path: Path,
    label: str,
    tier: str,
    errors: List[str],
    verbose: bool,
) -> Tuple[int, int]:
    if not obj_path.is_file():
        errors.append(f"{label}: object file does not exist: {obj_path}")
        return 0, 1
    if not verify_arm64_rel_elf(obj_path):
        errors.append(f"{label}: expected EM_AARCH64 (183) 64-bit little-endian ET_REL ELF object")
        return 0, 1

    sec = run_cmd(["readelf", "-SW", str(obj_path)])
    if re.search(r"\.(?:gnu\.lto_|llvm\.lto)\S*", sec):
        errors.append(f"{label} ({tier}): contains LTO bitcode section (.gnu.lto_/.llvm.lto)")
    if re.search(r"\.(?:init_array|preinit_array|ctors)\b|\b(?:INIT_ARRAY|PREINIT_ARRAY)\b", sec):
        errors.append(f"{label} ({tier}): contains static constructor (.init_array/SHT_INIT_ARRAY/.ctors)")

    grp = run_cmd(["readelf", "-gW", str(obj_path)])
    for line in grp.splitlines():
        if ".text" in line:
            errors.append(f"{label} ({tier}): executable .text COMDAT group: {line.strip()}")
            break
    syms = run_cmd(["readelf", "-Ws", str(obj_path)])
    for line in syms.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[3] == "FUNC" and parts[4] in ("WEAK", "UNIQUE") and parts[6] != "UND":
            errors.append(f"{label} ({tier}): weak/unique FUNC symbol: {line.strip()}")
            break

    dis_tool = find_arm64_objdump()
    if dis_tool is None:
        errors.append(f"{label} ({tier}): no ARM64 disassembler (llvm-objdump / aarch64-linux-gnu-objdump) found")
        return 0, 1

    dis = run_cmd(arm64_objdump_cmd(dis_tool, obj_path, with_relocs=True))
    insn_count = 0
    bad_count = 0
    in_data = False
    func_insns: List[Tuple[str, List[Tuple[int, str, str, str, str]]]] = []
    cur_func = "<unnamed>"
    cur_list: List[Tuple[int, str, str, str, str]] = []
    for line in dis.splitlines():
        s_line = line.strip()
        if SEC_HDR_RE.match(s_line):
            in_data = False
            continue
        ms = SYM_HDR_RE.match(s_line)
        if ms:
            sym_name = ms.group(1)
            if sym_name == "$d" or sym_name.startswith("$d."):
                in_data = True
                continue
            if sym_name == "$x" or sym_name.startswith("$x."):
                in_data = False
                continue
            in_data = False
            if cur_list:
                func_insns.append((cur_func, cur_list))
            cur_func = sym_name
            cur_list = []
            continue
        if in_data:
            continue
        mr = ARM64_RELOC_LINE_RE.match(line)
        if mr and cur_list:
            r_addr = int(mr.group(1), 16)
            last_addr, last_m, last_ops, last_raw, last_orig = cur_list[-1]
            if r_addr == last_addr:
                cur_list[-1] = (
                    last_addr,
                    last_m,
                    last_ops,
                    f"{last_raw} <reloc:{mr.group(2)}:{mr.group(3).strip()}>",
                    last_orig,
                )
            continue
        m = ARM64_INSN_RE.match(line)
        if not m:
            if re.match(r"^\s*[0-9a-fA-F]+:", line):
                bad_count += 1
                if bad_count <= 5:
                    errors.append(f"{label} ({tier}): undecoded ARM64 directive/instruction: {line.strip()}")
            continue
        addr = int(m.group(1), 16)
        mnem = m.group(2)
        raw_operands = (m.group(3) or "").strip()
        operands = raw_operands.split("//")[0].split("<")[0].strip()
        insn_count += 1
        cur_list.append((addr, mnem, operands, raw_operands, line.strip()))
        reason = check_arm64_instruction_for_tier(tier, mnem, operands)
        if reason is not None:
            bad_count += 1
            if bad_count <= 5:
                errors.append(f"{label} ({tier}): {reason}: {line.strip()}")
    if cur_list:
        func_insns.append((cur_func, cur_list))

    if tier in ARM_SIMD_TIERS:
        spills = scan_arm64_hot_loop_q_spills(func_insns)
        for fn_name, spill_line in spills:
            bad_count += 1
            if bad_count <= 5:
                errors.append(
                    f"{label} ({tier}): hot-loop Q-register stack spill in {fn_name}: {spill_line}"
                )

    if insn_count == 0:
        errors.append(f"{label} ({tier}): decoded 0 ARM64 instructions")
        bad_count += 1

    if verbose:
        print(f"  [{tier:11s}] {label:42s} insns={insn_count:7d} violations={bad_count}")
    return insn_count, bad_count


def audit_arm64_object(obj_path: Path, errors: List[str], verbose: bool) -> Tuple[int, int]:
    return audit_arm64_tu_object(obj_path, f"arm64/{obj_path.name}", "NEON", errors, verbose)


def _is_wasm_artifact(path: Path) -> bool:
    try:
        head = path.read_bytes()[:4096]
    except OSError:
        return False
    return head.startswith(b"\x00asm") or (head.startswith(b"!<arch>\n") and b"\x00asm" in head)


def audit_hooks_off_symbols(artifacts: Iterable[Path], errors: List[str]) -> int:
    checked = 0
    for art in artifacts:
        if not art.is_file():
            continue
        checked += 1
        if _is_wasm_artifact(art):
            nm_bin = resolve_llvm_binutil("nm")
            if nm_bin is None:
                errors.append(f"llvm-nm not found to audit WASM artifact {art.name}")
                continue
            out = subprocess.check_output([nm_bin, "-C", str(art)], text=True, stderr=subprocess.STDOUT)
        else:
            out = run_cmd(["nm", "-C", str(art)])
        if art.suffix == ".so" or ".so." in art.name:
            out += "\n" + run_cmd(["nm", "-D", "-C", str(art)])
        hits = [ln.strip() for ln in out.splitlines() if HOOK_SYMBOL_RE.search(ln)]
        for h in hits[:5]:
            errors.append(f"Hooks-OFF violation in {art.name}: {h}")
    return checked


ALLOWED_CRT_INIT_ARRAY_SYMS = frozenset({"frame_dummy"})


def verify_shared_elf_no_user_ctors(so_path: Path, errors: List[str]) -> None:
    """Fail closed on any .preinit_array/.ctors or non-CRT .init_array entry (including stripped .so)."""
    sec_text = run_cmd(["readelf", "-SW", str(so_path)])
    has_symtab = False
    init_sections: List[Tuple[str, int, int, int]] = []
    for line in sec_text.splitlines():
        m_sec = re.match(
            r"^\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\b",
            line,
        )
        if not m_sec:
            continue
        sname, stype = m_sec.group(1), m_sec.group(2)
        vaddr = int(m_sec.group(3), 16)
        foff = int(m_sec.group(4), 16)
        ssize = int(m_sec.group(5), 16)
        if sname == ".symtab" or stype == "SYMTAB":
            if ssize > 0:
                has_symtab = True
        elif sname in (".preinit_array", ".ctors") or stype == "PREINIT_ARRAY":
            if ssize > 0:
                errors.append(f"{so_path.name}: forbidden {sname} section (size=0x{ssize:x})")
        elif sname == ".init_array" or stype == "INIT_ARRAY":
            if ssize > 0:
                init_sections.append((sname, vaddr, foff, ssize))

    if not init_sections:
        return
    if not has_symtab:
        for sname, _va, _fo, ssize in init_sections:
            errors.append(
                f"{so_path.name}: non-empty {sname} (size=0x{ssize:x}) in stripped shared library "
                f"(missing .symtab prevents verifying CRT-only frame_dummy)"
            )
        return

    total_init_bytes = sum(ssize for _sn, _va, _fo, ssize in init_sections)
    if len(init_sections) > 1 or total_init_bytes != 8:
        errors.append(
            f"{so_path.name}: expected at most 1 CRT .init_array slot (8 bytes), "
            f"found {len(init_sections)} section(s) totaling 0x{total_init_bytes:x} bytes"
        )
        return

    in_symtab = False
    cur_stt_file = ""
    frame_dummy_defs: List[Tuple[int, str, str, str]] = []
    init_entry_syms: List[Tuple[int, str, str]] = []
    sym_text = run_cmd(["readelf", "-Ws", str(so_path)])
    for line in sym_text.splitlines():
        s_ln = line.strip()
        if s_ln.startswith("Symbol table "):
            in_symtab = ("'.symtab'" in s_ln)
            cur_stt_file = ""
            continue
        if not in_symtab:
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        stype = parts[3]
        sbind = parts[4]
        sndx = parts[6]
        sname_raw = parts[7].split("@")[0]
        if stype == "FILE":
            cur_stt_file = Path(sname_raw).name
            continue
        if sndx == "UND":
            continue
        try:
            addr_val = int(parts[1], 16)
        except ValueError:
            addr_val = 0
        if sname_raw in ALLOWED_CRT_INIT_ARRAY_SYMS:
            frame_dummy_defs.append((addr_val, stype, sbind, cur_stt_file))
        elif sname_raw == "__frame_dummy_init_array_entry":
            init_entry_syms.append((addr_val, sbind, cur_stt_file))

    if len(frame_dummy_defs) != 1:
        errors.append(
            f"{so_path.name}: expected unique CRT frame_dummy in .symtab, found {len(frame_dummy_defs)} definition(s)"
        )
        return
    fd_addr, fd_type, fd_bind, fd_file = frame_dummy_defs[0]
    if (
        fd_addr == 0
        or fd_type != "FUNC"
        or fd_bind != "LOCAL"
        or not re.match(r"^(?:crtstuff\.c|crtbegin[^/]*\.(?:c|cc|S|s|o))$", fd_file)
    ):
        errors.append(
            f"{so_path.name}: frame_dummy has non-CRT provenance "
            f"(addr=0x{fd_addr:x}, type={fd_type}, bind={fd_bind}, file={fd_file!r})"
        )
        return

    if len(init_entry_syms) != 1:
        errors.append(
            f"{so_path.name}: expected unique CRT __frame_dummy_init_array_entry in .symtab, "
            f"found {len(init_entry_syms)}"
        )
        return
    ie_addr, ie_bind, ie_file = init_entry_syms[0]
    if ie_bind != "LOCAL" or ie_file != fd_file:
        errors.append(
            f"{so_path.name}: __frame_dummy_init_array_entry provenance mismatch "
            f"(addr=0x{ie_addr:x}, bind={ie_bind}, file={ie_file!r} vs {fd_file!r})"
        )
        return

    rel_targets: Dict[int, int] = {}
    rel_non_relative: Set[int] = set()
    rel_text = run_cmd(["readelf", "-rW", str(so_path)])
    for line in rel_text.splitlines():
        m_rel = re.match(r"^\s*([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+(R_\S+)\s*(.*)$", line)
        if not m_rel:
            continue
        r_off = int(m_rel.group(1), 16)
        r_type = m_rel.group(2)
        r_tail = (m_rel.group(3) or "").strip()
        if r_type.endswith("_RELATIVE"):
            m_add = re.match(r"^([0-9a-fA-F]+)\b", r_tail)
            if m_add:
                rel_targets[r_off] = int(m_add.group(1), 16)
            else:
                rel_non_relative.add(r_off)
        else:
            rel_non_relative.add(r_off)

    raw_so = so_path.read_bytes()
    sname, vaddr, foff, ssize = init_sections[0]
    if foff + ssize > len(raw_so):
        errors.append(f"{so_path.name}: {sname} file range [0x{foff:x}, +0x{ssize:x}) truncated")
        return
    slot_va = vaddr
    if ie_addr != slot_va:
        errors.append(
            f"{so_path.name}: {sname} slot 0x{slot_va:x} does not match CRT "
            f"__frame_dummy_init_array_entry 0x{ie_addr:x}"
        )
        return
    if slot_va in rel_non_relative:
        errors.append(f"{so_path.name}: {sname}+0x0 has non-RELATIVE dynamic relocation")
        return
    target = rel_targets.get(slot_va, struct.unpack_from("<Q", raw_so, foff)[0])
    if target != fd_addr:
        errors.append(
            f"{so_path.name}: {sname}+0x0 points to 0x{target:x} instead of unique CRT frame_dummy 0x{fd_addr:x}"
        )


def parse_shared_readelf(
    dynsym_text: str,
    version_text: str,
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

        # Ignore local ELF SECTION relocation markers (e.g. aarch64-linux-gnu-ld .init/.data LOCAL entries).
        if sym_type == "SECTION" and bind == "LOCAL":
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

        # Ignore linker-generated data markers ONLY for NOTYPE/OBJECT and unversioned names.
        if sym_type in LINKER_DATA_READELF_TYPES and raw_name in IGNORED_LINKER_DATA_DYNSYMS:
            continue

        # Accept the ELF version definition marker symbol ONLY as OBJECT GLOBAL DEFAULT ABS LYNX_2.0.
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
        #   - Name == lynx_*@@LYNX_2.0 (default version, no extra '@')
        #   - .gnu.version[sym_num] == (expected_ver_idx, hidden=False, "LYNX_2.0")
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
        dynsym_text, version_text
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

    verify_shared_elf_no_user_ctors(so_path, errors)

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
                    if sym.startswith(".L") or sym in ("$x", "$d") or sym.startswith(("$x.", "$d.")):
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
    cur_tier = default_unmapped_tier
    insn_count = 0
    leaks = 0
    avx512_funcs: List[Tuple[str, List[Tuple[int, str, str, str, str]]]] = []
    cur_avx512_insns: List[Tuple[int, str, str, str, str]] = []
    for line in dis_text.splitlines():
        ms = SEC_HDR_RE.match(line)
        if ms:
            if cur_avx512_insns:
                avx512_funcs.append((cur_sym, cur_avx512_insns))
                cur_avx512_insns = []
            cur_sec = ms.group(1)
            cur_sym = ""
            cur_tier = default_unmapped_tier
            continue
        mh = SYM_HDR_RE.match(line)
        if mh:
            if cur_avx512_insns:
                avx512_funcs.append((cur_sym, cur_avx512_insns))
                cur_avx512_insns = []
            cur_sym = mh.group(1)
            cur_tier = resolve_symbol_tier(cur_sym, sym_to_tier, norm_to_tier, ambiguous_norms, default_unmapped_tier)
            continue
        # Only skip PLT stubs inside .plt* sections, and CRT glue outside library symbol ownership.
        if cur_sec.startswith(".plt") and cur_sym.endswith("@plt"):
            continue
        if cur_sym not in sym_to_tier:
            if (cur_sym == "_init" and cur_sec == ".init") or (cur_sym == "_fini" and cur_sec == ".fini"):
                continue
            if cur_sym in CRT_TEXT_SKIP_SYMS and cur_sec == ".text":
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
            leaks += 1
            if leaks <= 5:
                errors.append(f"{label}: bad instruction encoding '{mnem}' in <{cur_sym}>: {line.strip()}")
            continue
        insn_count += 1
        tier = resolve_symbol_tier(cur_sym, sym_to_tier, norm_to_tier, ambiguous_norms, default_unmapped_tier)
        if tier in ("AVX512", "AVX512_GFNI"):
            cur_avx512_insns.append((addr, mnem, code, raw_code, line.strip()))
        reason = check_instruction(tier, raw, mnem, code)
        if reason is not None:
            leaks += 1
            if leaks <= 5:
                errors.append(f"{label}: {reason} in <{cur_sym}>: {line.strip()}")
    if cur_avx512_insns:
        avx512_funcs.append((cur_sym, cur_avx512_insns))

    for fn_name, spill_line in scan_avx512_hot_loop_zmm_spills(avx512_funcs):
        leaks += 1
        if leaks <= 5:
            errors.append(f"{label}: hot-loop %zmm stack spill in <{fn_name}>: {spill_line}")
    return insn_count, leaks


def audit_linked_elf(
    elf_path: Path,
    sym_to_tier: Dict[str, str],
    errors: List[str],
    verbose: bool,
    is_library_so: bool,
) -> int:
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


def audit_arm64_linked_elf(
    elf_path: Path,
    sym_to_tier: Dict[str, str],
    errors: List[str],
    verbose: bool,
    is_library_so: bool,
) -> int:
    elf_err = verify_arm64_linked_elf(elf_path)
    if elf_err is not None:
        errors.append(f"{elf_path.name}: {elf_err}")
        return 0
    dis_tool = find_arm64_objdump()
    if dis_tool is None:
        errors.append(f"{elf_path.name}: no ARM64 disassembler (llvm-objdump / aarch64-linux-gnu-objdump) found")
        return 0
    dis_text = run_cmd(arm64_objdump_cmd(dis_tool, elf_path, with_relocs=False))
    default_tier = "BASELINE" if is_library_so else "HOST_BASELINE"

    norm_to_tier: Dict[str, str] = {}
    ambiguous_norms: Set[str] = set()
    for k, t in sym_to_tier.items():
        nk = normalize_clone_name(k)
        prev = norm_to_tier.get(nk)
        if prev is not None and prev != t:
            ambiguous_norms.add(nk)
            errors.append(f"{elf_path.name}: ambiguous canonical symbol ownership for {nk}: {prev} vs {t}")
        else:
            norm_to_tier[nk] = t

    # GNU ld Cortex-A53 erratum 843419 / 835769 out-of-line veneer stubs (`e843419@...`, `e835769@...`)
    # execute the relocated instruction and branch back (`b <owner_sym+0x...>`). Inherit the owner's tier.
    erratum_stub_tiers: Dict[str, str] = {}
    cur_err_stub = ""
    for line in dis_text.splitlines():
        mh = SYM_HDR_RE.match(line.strip())
        if mh:
            sn = mh.group(1)
            cur_err_stub = sn if re.match(r"^e8(?:43419|35769)@[0-9a-fA-F_]+$", sn) else ""
            continue
        if cur_err_stub:
            mb = re.search(r"\bb\s+(?:0x)?[0-9a-fA-F]+\s+<([^>+]+)(?:\+0x[0-9a-fA-F]+)?>", line)
            if mb:
                erratum_stub_tiers[cur_err_stub] = resolve_symbol_tier(
                    mb.group(1), sym_to_tier, norm_to_tier, ambiguous_norms, default_tier
                )
                cur_err_stub = ""

    cur_sec = ".text"
    cur_sym = ""
    cur_tier = default_tier
    in_data = False
    insn_count = 0
    leaks = 0
    neon_funcs: List[Tuple[str, List[Tuple[int, str, str, str, str]]]] = []
    cur_neon_insns: List[Tuple[int, str, str, str, str]] = []

    for line in dis_text.splitlines():
        s_line = line.strip()
        ms = SEC_HDR_RE.match(s_line)
        if ms:
            if cur_neon_insns:
                neon_funcs.append((cur_sym, cur_neon_insns))
                cur_neon_insns = []
            cur_sec = ms.group(1)
            cur_sym = ""
            in_data = False
            continue
        mh = SYM_HDR_RE.match(s_line)
        if mh:
            sym_name = mh.group(1)
            if sym_name == "$d" or sym_name.startswith("$d."):
                in_data = True
                continue
            if sym_name == "$x" or sym_name.startswith("$x."):
                in_data = False
                continue
            in_data = False
            if cur_neon_insns:
                neon_funcs.append((cur_sym, cur_neon_insns))
                cur_neon_insns = []
            cur_sym = sym_name
            cur_tier = erratum_stub_tiers.get(
                cur_sym,
                resolve_symbol_tier(cur_sym, sym_to_tier, norm_to_tier, ambiguous_norms, default_tier),
            )
            continue
        if cur_sec.startswith(".plt") or in_data:
            continue
        if cur_sym not in sym_to_tier:
            if (cur_sym == "_init" and cur_sec == ".init") or (cur_sym == "_fini" and cur_sec == ".fini"):
                continue
            if cur_sym in CRT_TEXT_SKIP_SYMS and cur_sec == ".text":
                continue
        m = ARM64_INSN_RE.match(line)
        if not m:
            if re.match(r"^\s*[0-9a-fA-F]+:", line):
                leaks += 1
                if leaks <= 5:
                    errors.append(f"{elf_path.name}: undecoded ARM64 directive/instruction in <{cur_sym}>: {line.strip()}")
            continue
        addr = int(m.group(1), 16)
        mnem = m.group(2)
        raw_operands = (m.group(3) or "").strip()
        operands = raw_operands.split("//")[0].split("<")[0].strip()
        insn_count += 1
        if cur_tier in ARM_SIMD_TIERS:
            cur_neon_insns.append((addr, mnem, operands, raw_operands, line.strip()))
        reason = check_arm64_instruction_for_tier(cur_tier, mnem, operands)
        if reason is not None:
            leaks += 1
            if leaks <= 5:
                errors.append(f"{elf_path.name}: {reason} in <{cur_sym}>: {line.strip()}")
    if cur_neon_insns:
        neon_funcs.append((cur_sym, cur_neon_insns))

    for fn_name, spill_line in scan_arm64_hot_loop_q_spills(neon_funcs):
        leaks += 1
        if leaks <= 5:
            errors.append(f"{elf_path.name}: hot-loop Q-register stack spill in <{fn_name}>: {spill_line}")

    if insn_count == 0:
        errors.append(f"{elf_path.name}: decoded 0 ARM64 instructions in linked ELF")
    if verbose:
        print(f"  [LINKED ELF ] {elf_path.name:42s} insns={insn_count:7d} leaks={leaks}")
    return insn_count



MACH_ALLOCATOR = re.compile(
    r"_(?:malloc|calloc|realloc|aligned_alloc|posix_memalign|mmap|free|"
    r"lynx_(?:alloc|free)_aligned|_Zn[aw].*|_Zd[al].*)$"
)


MACH_TAB_INSN_RE = re.compile(r"^\s*([0-9a-fA-F]{4,16})\t(\S+)(?:\t(.*))?$")
MACH_LABEL_RE = re.compile(r"^([A-Za-z_.][A-Za-z0-9_.$]*):\s*$")


def _resolve_mach_symbolic_branches(
    insns: List[Tuple[int, str, str, str, str]],
    label_addrs: Dict[str, int],
) -> List[Tuple[int, str, str, str, str]]:
    if not label_addrs:
        return insns
    resolved: List[Tuple[int, str, str, str, str]] = []
    for addr, mnem, operands, raw_ops, orig in insns:
        if parse_arm64_branch_target(mnem, raw_ops) is None:
            clean_ops = re.split(r"//|;", raw_ops, maxsplit=1)[0].strip()
            parts = [p.strip() for p in clean_ops.split(",")]
            if clean_ops and parts and parts[-1]:
                tgt_tok = parts[-1].split()[0]
                m_off = re.match(r"^([A-Za-z_.][A-Za-z0-9_.$]*)([+-](?:0x[0-9a-fA-F]+|\d+))?$", tgt_tok)
                if m_off and m_off.group(1) in label_addrs:
                    base_a = label_addrs[m_off.group(1)]
                    delta = int(m_off.group(2), 0) if m_off.group(2) else 0
                    parts[-1] = hex(base_a + delta)
                    raw_ops = ", ".join(parts)
        resolved.append((addr, mnem, operands, raw_ops, orig))
    return resolved


def audit_mach_arm64_disassembly(
    label: str,
    dis: str,
    default_tier: str,
    errors: List[str],
    symbols: Optional[Dict[str, str]] = None,
) -> Tuple[int, int]:
    norm_to_tier: Dict[str, str] = {}
    ambiguous_norms: Set[str] = set()
    if symbols is not None:
        for k, t in symbols.items():
            nk = normalize_clone_name(k)
            prev = norm_to_tier.get(nk)
            if prev is not None and prev != t:
                ambiguous_norms.add(nk)
            else:
                norm_to_tier[nk] = t

    count = 0
    bad = 0
    in_data = False
    in_noncode_section = False
    cur_tier = default_tier
    cur_func = "<unnamed>"
    cur_list: List[Tuple[int, str, str, str, str]] = []
    simd_funcs: List[Tuple[str, List[Tuple[int, str, str, str, str]]]] = []
    label_addrs: Dict[str, int] = {}
    pending_labels: List[str] = []

    for line in dis.splitlines():
        s_line = line.strip()
        if not s_line or "file format mach-o" in s_line.lower() or s_line.startswith("Archive :"):
            continue
        m_sec = re.search(r"(?:\(__TEXT,\s*|Disassembly of section __TEXT,)([A-Za-z0-9_.$]+)", s_line)
        if m_sec or s_line.startswith(("Disassembly of section", "(__TEXT,", "Contents of (")):
            in_data = False
            if m_sec:
                sec_name = m_sec.group(1).lower()
                in_noncode_section = sec_name in (
                    "__unwind_info",
                    "__eh_frame",
                    "__cstring",
                    "__const",
                    "__gcc_except_tab",
                    "__ustring",
                    "__literal4",
                    "__literal8",
                    "__literal16",
                    "__objc_classname",
                    "__objc_methname",
                    "__objc_methtype",
                )
            else:
                in_noncode_section = not ("__text" in s_line.lower() or "__stub" in s_line.lower())
            continue
        if in_noncode_section:
            continue
        mh = SYM_HDR_RE.match(s_line)
        if mh:
            sym_name = mh.group(1).split("@@")[0]
            if sym_name == "$d" or sym_name.startswith("$d."):
                in_data = True
                continue
            if sym_name == "$x" or sym_name.startswith("$x."):
                in_data = False
                continue
            in_data = False
            if cur_list and cur_tier in ARM_SIMD_TIERS:
                simd_funcs.append((cur_func, _resolve_mach_symbolic_branches(cur_list, label_addrs)))
            cur_list = []
            label_addrs = {}
            pending_labels = [sym_name]
            cur_func = sym_name
            if symbols is not None:
                cur_tier = resolve_symbol_tier(cur_func, symbols, norm_to_tier, ambiguous_norms, default_tier)
            continue
        ml = MACH_LABEL_RE.match(s_line)
        if ml and not re.match(r"^[0-9a-fA-F]+:$", s_line):
            lbl = ml.group(1)
            if lbl.endswith((".o", ".obj", ".dylib", ".so", ".a")):
                continue
            if lbl.startswith(("L", "l", ".L")):
                pending_labels.append(lbl)
            else:
                in_data = False
                if cur_list and cur_tier in ARM_SIMD_TIERS:
                    simd_funcs.append((cur_func, _resolve_mach_symbolic_branches(cur_list, label_addrs)))
                cur_list = []
                label_addrs = {}
                pending_labels = [lbl]
                cur_func = lbl
                if symbols is not None:
                    cur_tier = resolve_symbol_tier(cur_func, symbols, norm_to_tier, ambiguous_norms, default_tier)
            continue
        if in_data:
            continue
        m = ARM64_INSN_RE.match(line) or MACH_TAB_INSN_RE.match(line)
        if not m:
            if re.match(r"^\s*[0-9a-fA-F]+[:\t]", line):
                bad += 1
                errors.append(f"{label}: undecoded ARM64 instruction {s_line}")
            continue
        addr = int(m.group(1), 16)
        for pl in pending_labels:
            label_addrs[pl] = addr
        pending_labels.clear()
        mnem = m.group(2)
        raw_ops = (m.group(3) or "").strip()
        ops = re.split(r"//|;|<", raw_ops, maxsplit=1)[0].strip()
        operands = re.sub(r"(?:^|,\s*)(?:0x)?[0-9a-fA-F]+$", "", ops) if "<" in line else ops
        count += 1
        cur_list.append((addr, mnem, operands, raw_ops, s_line))
        reason = check_arm64_instruction_for_tier(cur_tier, mnem, operands)
        if reason is not None:
            bad += 1
            if bad <= 5:
                errors.append(f"{label} ({cur_tier}): {reason} in {cur_func}: {s_line}")

    if cur_list and cur_tier in ARM_SIMD_TIERS:
        simd_funcs.append((cur_func, _resolve_mach_symbolic_branches(cur_list, label_addrs)))

    if simd_funcs:
        for fn_name, spill_line in scan_arm64_hot_loop_q_spills(simd_funcs):
            bad += 1
            if bad <= 5:
                errors.append(f"{label} ({default_tier}): hot-loop Q-register stack spill in {fn_name}: {spill_line}")

    if count == 0:
        errors.append(f"{label}: decoded 0 ARM64 instructions")
        bad += 1
    return count, bad


def audit_mach_arm64(
    path: Path,
    tier: Optional[str],
    symbols: Dict[str, str],
    errors: List[str],
    verbose: bool,
    dylib: bool = False,
) -> int:
    raw_hdr = path.read_bytes()[:8] if path.is_file() else b""
    if is_fat_macho(raw_hdr):
        errors.append(f"{path}: universal/fat Mach-O binary unsupported (build thin arm64 slice)")
        return 0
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

    dis = run_cmd(["xcrun", "llvm-objdump", "-d", "--mattr=+all", "--no-symbolic-operands", str(path)])
    default_tier = tier or ("BASELINE" if dylib else "MACH_HOST")
    count, bad = audit_mach_arm64_disassembly(path.name, dis, default_tier, errors, None if tier else symbols)
    if verbose:
        print(f"  [{tier or 'LINKED':11s}] {path.name:42s} insns={count:7d} violations={bad}")
    return count


def audit_mach_exports(path: Path, header: List[str], manifest: List[str], errors: List[str]) -> int:
    commands = run_cmd(["otool", "-l", str(path)])
    if not re.search(
        r"cmd LC_ID_DYLIB\n.*\n\s*name @rpath/liblynx\.2\.dylib .*"
        r"\n.*\n\s*current version 2\.0\.0\n\s*compatibility version 2\.0\.0\b",
        commands,
    ):
        errors.append(f"{path}: unexpected install name or ABI version")
    exports = run_cmd(["nm", "-gUm", str(path)]).splitlines()
    text = sorted(re.findall(r"^\w+ \(__TEXT,__text\) external _(lynx_\w+)$", "\n".join(exports), re.M))
    trie = run_cmd(["xcrun", "llvm-objdump", "--macho", "--exports-trie", str(path)])
    entries = trie.partition("Exports trie:")[2].strip().splitlines()
    names = sorted(re.findall(r"^0x[0-9a-fA-F]+\s+_(lynx_\w+)$", "\n".join(entries), re.M))
    if not (len(exports) == len(entries) == len(header) == 40 and names == text == header == manifest):
        errors.append(
            f"{path}: expected exactly 40 public C functions matching header and export map, "
            f"got {len(exports)} symbols, {len(entries)} trie entries, diff={set(names) ^ set(header)}"
        )
    for sym in run_cmd(["nm", "-uj", str(path)]).splitlines():
        name = sym.removeprefix("_")
        if (
            (name.startswith("__cxa_") and name not in ALLOWED_CXA_UNDEF)
            or name in FORBIDDEN_SHARED_UNDEF_EXACT
            or any(name.startswith(pfx) for pfx in FORBIDDEN_SHARED_UNDEF_PREFIXES)
            or any(s in name for s in FORBIDDEN_SHARED_UNDEF_SUBSTRINGS)
        ):
            errors.append(f"{path}: forbidden C++ import {sym}")
    return len(text)


def parse_cmake_optional_arm_tiers(build_dir: Path) -> Set[str]:
    """Return any optional ARM tiers explicitly disabled in CMakeCache.txt."""
    disabled: Set[str] = set()
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return disabled
    text = cache.read_text(encoding="utf-8", errors="replace")
    for var, tier in (
        ("LYNX_COMPILER_SUPPORTS_X86_SHANI", "X86_SHANI"),
        ("LYNX_COMPILER_SUPPORTS_ARM_PMULL", "ARM_PMULL"),
        ("LYNX_COMPILER_SUPPORTS_ARM_SHA2", "ARM_SHA2"),
        ("LYNX_COMPILER_SUPPORTS_ARM_SHA3", "ARM_SHA3"),
    ):
        m = re.search(rf"^{var}:[A-Z]+=(.*)$", text, re.M)
        if m and m.group(1).strip().upper() in ("0", "OFF", "FALSE", "NO", ""):
            disabled.add(tier)
    return disabled



WASM_SIMD128_MNEM_RE = re.compile(
    r"^(?:v128\.|(?:i8x16|u8x16|i16x8|u16x8|i32x4|u32x4|i64x2|u64x2|f32x4|f64x2)\.)"
)
WASM_INSN_LINE_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s+([a-z][a-z0-9_.]*|<unknown>)"
)


def _wasm_read_uleb(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while True:
        if pos >= n:
            raise ValueError("truncated WASM LEB128")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 35:
            raise ValueError("oversized WASM LEB128")


def parse_wasm_binary_metadata(wasm_bytes: bytes) -> Dict[str, object]:
    """Parse WASM binary sections: imports, exports, start_sec, comdats, init_funcs, bad_segments."""
    if len(wasm_bytes) < 8 or wasm_bytes[:8] != b"\x00asm\x01\x00\x00\x00":
        raise ValueError("invalid WebAssembly binary header (expected \\0asm v1)")
    pos = 8
    n = len(wasm_bytes)
    imports: List[Tuple[str, str, int]] = []
    exports: List[Tuple[str, int]] = []
    mem_flags: List[int] = []
    has_start = False
    comdats: List[str] = []
    init_funcs: List[int] = []
    bad_segments: List[str] = []

    while pos < n:
        sec_id = wasm_bytes[pos]
        pos += 1
        sec_len, pos = _wasm_read_uleb(wasm_bytes, pos)
        sec_end = pos + sec_len
        if sec_end > n:
            raise ValueError("truncated WebAssembly section")
        p = pos
        if sec_id == 0:
            name_len, p = _wasm_read_uleb(wasm_bytes, p)
            sec_name = wasm_bytes[p : p + name_len].decode("utf-8", errors="replace")
            p += name_len
            if sec_name == "linking" and p < sec_end:
                _ver, p = _wasm_read_uleb(wasm_bytes, p)
                while p < sec_end:
                    sub_ty = wasm_bytes[p]
                    p += 1
                    sub_len, p = _wasm_read_uleb(wasm_bytes, p)
                    sub_end = p + sub_len
                    if sub_end > sec_end:
                        raise ValueError("truncated WASM linking subsection")
                    sp = p
                    if sub_ty == 5:  # WASM_SEGMENT_INFO
                        cnt, sp = _wasm_read_uleb(wasm_bytes, sp)
                        for _ in range(cnt):
                            slen, sp = _wasm_read_uleb(wasm_bytes, sp)
                            sname = wasm_bytes[sp : sp + slen].decode("utf-8", errors="replace")
                            sp += slen
                            _align, sp = _wasm_read_uleb(wasm_bytes, sp)
                            _flags, sp = _wasm_read_uleb(wasm_bytes, sp)
                            if any(sname.startswith(pref) for pref in (".init_array", ".preinit_array", ".ctors")):
                                bad_segments.append(sname)
                    elif sub_ty == 6:  # WASM_INIT_FUNCS
                        cnt, sp = _wasm_read_uleb(wasm_bytes, sp)
                        if cnt == 0:
                            init_funcs.append(-1)
                        for _ in range(cnt):
                            _prio, sp = _wasm_read_uleb(wasm_bytes, sp)
                            sym_idx, sp = _wasm_read_uleb(wasm_bytes, sp)
                            init_funcs.append(sym_idx)
                    elif sub_ty == 7:  # WASM_COMDAT_INFO
                        cnt, sp = _wasm_read_uleb(wasm_bytes, sp)
                        if cnt == 0:
                            comdats.append("<empty-WASM_COMDAT_INFO-subsection-7>")
                        for _ in range(cnt):
                            clen, sp = _wasm_read_uleb(wasm_bytes, sp)
                            cname = wasm_bytes[sp : sp + clen].decode("utf-8", errors="replace")
                            sp += clen
                            _flags, sp = _wasm_read_uleb(wasm_bytes, sp)
                            scnt, sp = _wasm_read_uleb(wasm_bytes, sp)
                            for _ in range(scnt):
                                if sp >= sub_end:
                                    raise ValueError("truncated WASM COMDAT sym")
                                sp += 1  # kind
                                _idx, sp = _wasm_read_uleb(wasm_bytes, sp)
                            comdats.append(cname or "<unnamed-wasm-comdat>")
                    p = sub_end
        elif sec_id == 2:  # Import section
            cnt, p = _wasm_read_uleb(wasm_bytes, p)
            for _ in range(cnt):
                mlen, p = _wasm_read_uleb(wasm_bytes, p)
                mod_name = wasm_bytes[p : p + mlen].decode("utf-8", errors="replace")
                p += mlen
                flen, p = _wasm_read_uleb(wasm_bytes, p)
                fld_name = wasm_bytes[p : p + flen].decode("utf-8", errors="replace")
                p += flen
                kind = wasm_bytes[p]
                p += 1
                if kind == 0:
                    _, p = _wasm_read_uleb(wasm_bytes, p)
                elif kind == 1:
                    p += 1
                    lim_flags, p = _wasm_read_uleb(wasm_bytes, p)
                    _, p = _wasm_read_uleb(wasm_bytes, p)
                    if lim_flags & 1:
                        _, p = _wasm_read_uleb(wasm_bytes, p)
                elif kind == 2:
                    lim_flags, p = _wasm_read_uleb(wasm_bytes, p)
                    _, p = _wasm_read_uleb(wasm_bytes, p)
                    if lim_flags & 1:
                        _, p = _wasm_read_uleb(wasm_bytes, p)
                elif kind == 3:
                    p += 2
                imports.append((mod_name, fld_name, kind))
        elif sec_id == 5:  # Memory section
            cnt, p = _wasm_read_uleb(wasm_bytes, p)
            for _ in range(cnt):
                mflags, p = _wasm_read_uleb(wasm_bytes, p)
                _, p = _wasm_read_uleb(wasm_bytes, p)
                if mflags & 1:
                    _, p = _wasm_read_uleb(wasm_bytes, p)
                mem_flags.append(mflags)
        elif sec_id == 7:  # Export section
            cnt, p = _wasm_read_uleb(wasm_bytes, p)
            for _ in range(cnt):
                elen, p = _wasm_read_uleb(wasm_bytes, p)
                ename = wasm_bytes[p : p + elen].decode("utf-8", errors="replace")
                p += elen
                kind = wasm_bytes[p]
                p += 1
                _idx, p = _wasm_read_uleb(wasm_bytes, p)
                exports.append((ename, kind))
        elif sec_id == 8:  # Start section
            has_start = True
        pos = sec_end

    return {
        "imports": imports,
        "exports": exports,
        "mem_flags": mem_flags,
        "has_start": has_start,
        "comdats": comdats,
        "init_funcs": init_funcs,
        "bad_segments": bad_segments,
    }


def _is_wasm_float_insn(first_byte: int, mnem: str) -> bool:
    # LLVM 20 llvm-objdump prints untyped opcode 0x1b (select) as 'f32.select'.
    if first_byte == 0x1B:
        return False
    return (
        mnem.startswith(("f32.", "f64.", "f32x4.", "f64x2."))
        or ".trunc_f" in mnem
        or ".trunc_sat_f" in mnem
        or ".convert_i" in mnem
        or ".convert_u" in mnem
        or ".promote_f" in mnem
        or ".demote_f" in mnem
        or ".reinterpret_f" in mnem
    )


WASM_RELAXED_SIMD_OPCODES: Dict[int, Tuple[str, bool]] = {
    0x100: ("i8x16.relaxed_swizzle", False),
    0x101: ("i32x4.relaxed_trunc_f32x4_s", True),
    0x102: ("i32x4.relaxed_trunc_f32x4_u", True),
    0x103: ("i32x4.relaxed_trunc_f64x2_s_zero", True),
    0x104: ("i32x4.relaxed_trunc_f64x2_u_zero", True),
    0x105: ("f32x4.relaxed_madd", True),
    0x106: ("f32x4.relaxed_nmadd", True),
    0x107: ("f64x2.relaxed_madd", True),
    0x108: ("f64x2.relaxed_nmadd", True),
    0x109: ("i8x16.relaxed_laneselect", False),
    0x10A: ("i16x8.relaxed_laneselect", False),
    0x10B: ("i32x4.relaxed_laneselect", False),
    0x10C: ("i64x2.relaxed_laneselect", False),
    0x10D: ("f32x4.relaxed_min", True),
    0x10E: ("f32x4.relaxed_max", True),
    0x10F: ("f64x2.relaxed_min", True),
    0x110: ("f64x2.relaxed_max", True),
    0x111: ("i16x8.relaxed_q15mulr_s", False),
    0x112: ("i16x8.relaxed_dot_i8x16_i7x16_s", False),
    0x113: ("i32x4.relaxed_dot_i8x16_i7x16_add_s", False),
}


def _decode_wasm_fd_uleb(raw_hex: List[str]) -> Optional[int]:
    if len(raw_hex) < 2 or int(raw_hex[0], 16) != 0xFD:
        return None
    val = 0
    shift = 0
    for tok in raw_hex[1:]:
        b = int(tok, 16)
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val
        shift += 7
    return None


def parse_wasm_disassembly(dis_text: str) -> Tuple[int, int, int, List[str], List[str]]:
    """Return (total_insns, simd128_insns, swizzle_insns, float_ops, relaxed_ops) from llvm-objdump -d on wasm32."""
    total = 0
    simd = 0
    swizzle = 0
    float_ops: Set[str] = set()
    relaxed_ops: Set[str] = set()
    for raw_line in dis_text.splitlines():
        m = WASM_INSN_LINE_RE.match(raw_line)
        if not m:
            continue
        raw_hex = m.group(1).split()
        mnem = m.group(2)
        total += 1
        first_byte = int(raw_hex[0], 16) if raw_hex else 0
        if first_byte == 0xFD and mnem == "<unknown>":
            sub_op = _decode_wasm_fd_uleb(raw_hex)
            if sub_op is not None and sub_op in WASM_RELAXED_SIMD_OPCODES:
                mnem, is_fp = WASM_RELAXED_SIMD_OPCODES[sub_op]
                if is_fp:
                    float_ops.add(mnem)
        if mnem == "<unknown>":
            relaxed_ops.add(f"<unknown:{' '.join(raw_hex)}>")
        if _is_wasm_float_insn(first_byte, mnem):
            float_ops.add(mnem)
        if ".relaxed_" in mnem:
            relaxed_ops.add(mnem)
        if first_byte == 0xFD or WASM_SIMD128_MNEM_RE.match(mnem):
            simd += 1
            if mnem in ("i8x16.swizzle", "i8x16.relaxed_swizzle"):
                swizzle += 1
    return total, simd, swizzle, sorted(float_ops), sorted(relaxed_ops)


def check_wasm_disassembly_tier(
    label: str,
    tier: str,
    dis_text: str,
    require_swizzle: bool,
    errors: List[str],
    allow_relaxed: bool = False,
) -> Tuple[int, int, int]:
    total, simd, swizzle, float_ops, relaxed_ops = parse_wasm_disassembly(dis_text)
    if total == 0:
        errors.append(f"{label} ({tier}): WASM disassembly produced 0 instructions")
        return 0, 0, 0
    if float_ops:
        errors.append(f"{label} ({tier}): forbidden WASM floating-point opcode(s): {float_ops}")
    if relaxed_ops and not allow_relaxed:
        errors.append(f"{label} ({tier}): relaxed-SIMD opcode(s) without LYNX_WASM_RELAXED_SIMD opt-in: {relaxed_ops}")
    if tier in ("BASELINE", "SCALAR"):
        if simd > 0:
            errors.append(f"{label} ({tier}): non-SIMD WASM object leaked {simd} SIMD128 instruction(s)")
    elif tier == "WASM_SIMD128":
        if simd == 0:
            errors.append(f"{label} ({tier}): WASM_SIMD128 leaf contains 0 v128 SIMD128 instructions")
        if require_swizzle and swizzle == 0:
            errors.append(f"{label} ({tier}): GF WASM_SIMD128 leaf contains 0 i8x16.swizzle instructions")
    else:
        errors.append(f"{label}: unexpected tier '{tier}' for wasm32 object")
    return total, simd, swizzle


def audit_wasm_tu_object(
    obj_path: Path,
    rel_label: str,
    tier: str,
    errors: List[str],
    verbose: bool = False,
    allow_relaxed: bool = False,
) -> Tuple[int, int]:
    if not obj_path.is_file():
        errors.append(f"{rel_label}: missing WASM object {obj_path}")
        return 0, 0
    raw = obj_path.read_bytes()
    try:
        meta = parse_wasm_binary_metadata(raw)
    except ValueError as exc:
        errors.append(f"{rel_label} ({tier}): {exc}")
        return 0, 0
    if meta["comdats"]:
        errors.append(f"{rel_label} ({tier}): forbidden WASM COMDAT group(s): {meta['comdats'][:4]}")
    if meta["init_funcs"] or meta["bad_segments"] or meta["has_start"]:
        errors.append(
            f"{rel_label} ({tier}): forbidden WASM static constructor "
            f"(init_funcs={meta['init_funcs']}, segments={meta['bad_segments']}, start={meta['has_start']})"
        )
    objdump_bin = resolve_llvm_binutil("objdump")
    if objdump_bin is None:
        errors.append(f"{rel_label}: llvm-objdump not found to disassemble WASM object")
        return 0, 0
    dis_text = subprocess.check_output([objdump_bin, "-d", str(obj_path)], text=True, stderr=subprocess.STDOUT)
    require_swizzle = (tier == "WASM_SIMD128") and ("sha256" not in obj_path.name.lower())
    total, simd, swizzle = check_wasm_disassembly_tier(rel_label, tier, dis_text, require_swizzle, errors, allow_relaxed=allow_relaxed)
    if verbose:
        print(f"  [WASM {tier}] {rel_label}: {total} insns, {simd} simd128, {swizzle} swizzle")
    return total, simd


def audit_wasm_linked_module(
    wasm_path: Path,
    expect_simd128: bool,
    expected_c_exports: Set[str],
    errors: List[str],
    verbose: bool = False,
    allow_relaxed: bool = False,
) -> Tuple[int, int, int]:
    label = wasm_path.name
    if not wasm_path.is_file():
        errors.append(f"{label}: missing WASM module {wasm_path}")
        return 0, 0, 0
    raw = wasm_path.read_bytes()
    try:
        meta = parse_wasm_binary_metadata(raw)
    except ValueError as exc:
        errors.append(f"{label}: {exc}")
        return 0, 0, 0
    if meta["imports"]:
        errors.append(f"{label}: expected 0 WASM imports (freestanding reactor), found {len(meta['imports'])}: {meta['imports'][:5]}")
    if meta["has_start"] or meta["init_funcs"] or meta["bad_segments"]:
        errors.append(f"{label}: forbidden WASM start/init constructor metadata")
    if meta["comdats"]:
        errors.append(f"{label}: forbidden WASM COMDAT groups: {meta['comdats'][:4]}")
    mem_flags_list: List[int] = meta["mem_flags"]  # type: ignore[assignment]
    if len(mem_flags_list) != 1 or (mem_flags_list[0] & 0x06) != 0:
        errors.append(f"{label}: expected single unshared 32-bit WASM linear memory, got flags {mem_flags_list}")

    exports_list: List[Tuple[str, int]] = meta["exports"]  # type: ignore[assignment]
    func_exports = {name for name, kind in exports_list if kind == 0}
    mem_exports = {name for name, kind in exports_list if kind == 2}
    if mem_exports != {"memory"}:
        errors.append(f"{label}: expected single memory export 'memory', got {sorted(mem_exports)}")

    required_funcs = set(expected_c_exports) | {"malloc", "free"}
    allowed_optional_funcs = {"_initialize"}
    missing_funcs = sorted(required_funcs - func_exports)
    unexpected_funcs = sorted(func_exports - (required_funcs | allowed_optional_funcs))
    if missing_funcs:
        errors.append(f"{label}: missing required WASM exports: {missing_funcs}")
    if unexpected_funcs:
        errors.append(f"{label}: unexpected leaked WASM exports: {unexpected_funcs}")

    objdump_bin = resolve_llvm_binutil("objdump")
    if objdump_bin is None:
        errors.append(f"{label}: llvm-objdump not found to disassemble WASM module")
        return 0, 0, 0
    dis_text = subprocess.check_output([objdump_bin, "-d", str(wasm_path)], text=True, stderr=subprocess.STDOUT)
    tier = "WASM_SIMD128" if expect_simd128 else "SCALAR"
    total, simd, swizzle = check_wasm_disassembly_tier(label, tier, dis_text, expect_simd128, errors, allow_relaxed=(allow_relaxed and expect_simd128))
    if verbose:
        print(f"  [WASM MODULE {'SIMD128' if expect_simd128 else 'SCALAR'}] {label}: {len(raw)} B, 0 imports, {len(func_exports)} func exports, {total} insns, {simd} simd128, {swizzle} swizzle")
    return total, simd, swizzle


def parse_cmake_wasm_simd128_enabled(build_dir: Path) -> bool:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return True
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("LYNX_WASM_SIMD128:"):
            val = line.split("=", 1)[1].strip().upper()
            return val not in ("OFF", "0", "FALSE", "NO", "N")
    return True


def parse_cmake_wasm_relaxed_enabled(build_dir: Path) -> bool:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return False
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("LYNX_WASM_RELAXED_SIMD:"):
            val = line.split("=", 1)[1].strip().upper()
            return val in ("ON", "1", "TRUE", "YES", "Y")
    return False


def run_self_test() -> int:
    failures: List[str] = []

    # WASM SIMD128 disassembly & binary metadata self-tests
    wasm_good_dis = (
        "00000001 <gf8_mul_wasm_simd128>:\n"
        "       4: fd 00 00 00 \tv128.load\t0:p2align=0\n"
        "       8: fd 0e       \ti8x16.swizzle\n"
        "       a: fd 51       \tv128.xor\n"
        "       c: 0b          \tend\n"
    )
    wasm_noswiz_dis = (
        "00000001 <bad_gf_wasm>:\n"
        "       4: fd 51       \tv128.xor\n"
        "       6: 0b          \tend\n"
    )
    wasm_scalar_dis = (
        "00000001 <gf8_mul_scalar>:\n"
        "       4: 20 00       \tlocal.get\t0\n"
        "       6: 0b          \tend\n"
    )
    w_errs: List[str] = []
    check_wasm_disassembly_tier("good_simd", "WASM_SIMD128", wasm_good_dis, True, w_errs)
    if w_errs:
        failures.append(f"WASM good_simd falsely rejected: {w_errs}")
    w_errs = []
    check_wasm_disassembly_tier("leak_base", "BASELINE", wasm_good_dis, False, w_errs)
    if not w_errs:
        failures.append("WASM BASELINE accepted v128/swizzle leak")
    w_errs = []
    check_wasm_disassembly_tier("missing_swiz", "WASM_SIMD128", wasm_noswiz_dis, True, w_errs)
    if not w_errs:
        failures.append("WASM GF leaf accepted missing i8x16.swizzle")
    w_errs = []
    check_wasm_disassembly_tier("good_scalar", "SCALAR", wasm_scalar_dis, False, w_errs)
    if w_errs:
        failures.append(f"WASM good_scalar falsely rejected: {w_errs}")
    wasm_select_dis = (
        "00000001 <ok_select>:\n"
        "       4: 1b          \tf32.select\n"
        "       5: 0b          \tend\n"
    )
    w_errs = []
    check_wasm_disassembly_tier("ok_untyped_select", "SCALAR", wasm_select_dis, False, w_errs)
    if w_errs:
        failures.append(f"WASM untyped 0x1b select falsely flagged as float: {w_errs}")
    wasm_float_dis = (
        "00000001 <bad_float>:\n"
        "       4: 43 00 00 00 00 \tf32.const\t0x0p0\n"
        "       9: 0b          \tend\n"
    )
    w_errs = []
    check_wasm_disassembly_tier("bad_float", "SCALAR", wasm_float_dis, False, w_errs)
    if not w_errs:
        failures.append("WASM audit accepted f32.const floating-point instruction")
    wasm_relaxed_dis = (
        "00000001 <relaxed_gf>:\n"
        "       4: fd 80 02    \ti8x16.relaxed_swizzle\n"
        "       7: 0b          \tend\n"
    )
    w_errs = []
    check_wasm_disassembly_tier("relaxed_unopted", "WASM_SIMD128", wasm_relaxed_dis, True, w_errs, allow_relaxed=False)
    if not w_errs:
        failures.append("WASM audit accepted relaxed_swizzle without opt-in")
    w_errs = []
    check_wasm_disassembly_tier("relaxed_opted", "WASM_SIMD128", wasm_relaxed_dis, True, w_errs, allow_relaxed=True)
    if w_errs:
        failures.append(f"WASM audit rejected opted-in relaxed_swizzle: {w_errs}")

    # WASM binary linking COMDAT (subsection 7) and WASM_INIT_FUNCS (subsection 6) fail-closed tests
    wasm_comdat_payload = b"\x07linking\x02\x07\x01\x00"
    wasm_comdat_bin = b"\x00asm\x01\x00\x00\x00\x00" + bytes([len(wasm_comdat_payload)]) + wasm_comdat_payload
    if not parse_wasm_binary_metadata(wasm_comdat_bin)["comdats"]:
        failures.append("WASM parser missed empty WASM_COMDAT_INFO subsection 7")
    wasm_ctor_payload = b"\x07linking\x02\x06\x03\x01\x41\x00"
    wasm_ctor_bin = b"\x00asm\x01\x00\x00\x00\x00" + bytes([len(wasm_ctor_payload)]) + wasm_ctor_payload
    if not parse_wasm_binary_metadata(wasm_ctor_bin)["init_funcs"]:
        failures.append("WASM parser missed WASM_INIT_FUNCS subsection 6 static ctor")

    if check_instruction("X86_SHANI", [0x0F, 0x38, 0xCB, 0xD1], "sha256rnds2", "sha256rnds2 %xmm0,%xmm1,%xmm2") is not None:
        failures.append("X86_SHANI rejected sha256rnds2")
    if check_instruction("X86_SHANI", [0x0F, 0x38, 0xCC, 0xC1], "sha256msg1", "sha256msg1 %xmm1,%xmm0") is not None:
        failures.append("X86_SHANI rejected sha256msg1")
    if check_instruction("X86_SHANI", [0x0F, 0x38, 0xCD, 0xC1], "sha256msg2", "sha256msg2 %xmm1,%xmm0") is not None:
        failures.append("X86_SHANI rejected sha256msg2")
    if check_instruction("SSSE3", [0x0F, 0x38, 0xCB, 0xD1], "sha256rnds2", "sha256rnds2 %xmm0,%xmm1,%xmm2") is None:
        failures.append("SSSE3 accepted sha256rnds2")
    if check_instruction("AVX512", [0x0F, 0x38, 0xCB, 0xD1], "sha256rnds2", "sha256rnds2 %xmm0,%xmm1,%xmm2") is None:
        failures.append("AVX512 accepted sha256rnds2")
    if check_instruction("X86_SHANI", [0x0F, 0x3A, 0xCC, 0xC1, 0x00], "sha1rnds4", "sha1rnds4 $0x0,%xmm1,%xmm0") is None:
        failures.append("X86_SHANI accepted sha1rnds4")
    if check_instruction("X86_SHANI", [0xC4, 0xE2, 0x79, 0x00, 0xC1], "vpshufb", "vpshufb %xmm1,%xmm0,%xmm0") is None:
        failures.append("X86_SHANI accepted VEX vpshufb")
    if check_instruction("X86_SHANI", [0x66, 0x0F, 0x3A, 0x22, 0xC0, 0x00], "pinsrd", "pinsrd $0x0,%eax,%xmm0") is None:
        failures.append("X86_SHANI accepted SSE4.1 pinsrd")

    for hdr_bytes, expected in (
        (struct.pack("<II", 0xFEEDFACF, 0x0100000C), True),
        (struct.pack("<II", 0xFEEDFACF, 0x01000007), False),
        (struct.pack("<II", 0xFEEDFACE, 0x0100000C), False),
        (struct.pack(">II", 0xFEEDFACF, 0x0100000C), False),
        (b"\x7fELF" + bytes(16), False),
        (b"\xcf\xfa\xed\xfe", False),
    ):
        if is_mach_arm64(hdr_bytes) != expected:
            failures.append(f"Incorrect Mach-O classification for {hdr_bytes.hex()}")

    for owner, insn in (
        ("NEON", "4e011800 tbl.16b v0, { v0 }, v1"),
        ("ARM_PMULL", "0ee1e020 pmull.1q v0, v1, v2"),
        ("ARM_SHA2", "5e024020 sha256h.4s q0, q1, v2"),
        ("ARM_SHA3", "ce020c20 eor3.16b v0, v1, v2, v3"),
    ):
        fixture = f"0000000000000000 <_kernel>:\n  0: {insn} ; comment"
        for tier in ARM_SIMD_TIERS | {"BASELINE", "SCALAR"}:
            legal = tier == owner or (owner == "NEON" and tier in ARM_SIMD_TIERS)
            errs: List[str] = []
            audit_mach_arm64_disassembly("mach", fixture, "MACH_HOST", errs, {"_kernel": tier})
            if bool(errs) == legal:
                failures.append(f"Mach-O {tier} classification of {insn}: {errs}")
        errs = []
        audit_mach_arm64_disassembly(
            "mach",
            "0000000000000000 <_k>:\n  0: 3dc003e1 ldr q1, [sp]\n  4: 4e211c00 eor.16b v0, v0, v1\n  8: 54ffffc1 b.ne 0x0 ; loop",
            owner,
            errs,
        )
        if len(errs) != 1 or "Q-register stack spill" not in errs[0]:
            failures.append(f"Mach-O {owner} missed loop Q spill: {errs}")

    # Symbolic Mach-O local-label backward branch Q-spill (--macho tab format & standard colon format)
    for sym_fixture in (
        "_k:\nLBB0_1:\n  0: 3dc003e1 ldr q1, [sp]\n  4: 4e211c00 eor.16b v0, v0, v1\n  8: 54ffffc1 b.ne LBB0_1",
        "_k:\nLBB0_1:\n0000000000000000\tldr\tq1, [sp]\n0000000000000004\teor.16b\tv0, v0, v1\n0000000000000008\tb.ne\tLBB0_1",
    ):
        errs = []
        audit_mach_arm64_disassembly("mach_sym", sym_fixture, "NEON", errs)
        if len(errs) != 1 or "Q-register stack spill" not in errs[0]:
            failures.append(f"Mach-O symbolic backward-branch missed Q spill: {errs}")

    # Mixed valid + undecoded .long / .inst / <unknown> directives MUST fail closed across ALL tiers (incl. MACH_HOST)
    for bad_dir in (
        "0000000000000000 <_f>:\n  0: d503201f nop\n  4: 04200000 .long 0x04200000\n  8: d65f03c0 ret",
        "_f:\n0000000000000000\tnop\n0000000000000004\t.long\t0x04200000\n0000000000000008\tret",
        "0000000000000000 <_f>:\n  0: d503201f nop\n  4: 04200000 <unknown>\n  8: d65f03c0 ret",
    ):
        for test_tier in ("BASELINE", "NEON", "MACH_HOST"):
            errs = []
            audit_mach_arm64_disassembly("mach_undec", bad_dir, test_tier, errs)
            if not errs:
                failures.append(f"Mach-O {test_tier} accepted undecoded directive: {bad_dir!r}")

    # Universal/fat Mach-O 32 & 64 big/little-endian detection
    for fat_magic in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf", b"\xbe\xba\xfe\xca", b"\xbf\xba\xfe\xca"):
        if not is_fat_macho(fat_magic + b"\x00" * 4):
            failures.append(f"is_fat_macho missed {fat_magic.hex()}")

    # Live ELF .init_array verification (restricted to 64-bit Linux ELF hosts with compatible toolchain).
    cc_bin = shutil.which("gcc") or shutil.which("cc")
    strip_bin = shutil.which("strip")
    if (
        sys.platform.startswith("linux")
        and sys.maxsize > (1 << 32)
        and cc_bin is not None
        and strip_bin is not None
        and resolve_binutil("readelf") is not None
    ):
        with tempfile.TemporaryDirectory(prefix="lynx_audit_ctor_") as td:
            td_p = Path(td)
            clean_c = td_p / "clean.c"
            clean_c.write_text("int lynx_selftest_clean(int x) { return x + 1; }\n", encoding="utf-8")
            clean_so = td_p / "libclean.so"
            cc_probe = subprocess.run(
                [cc_bin, "-shared", "-fPIC", "-O2", str(clean_c), "-o", str(clean_so)],
                capture_output=True,
            )
            if cc_probe.returncode == 0 and clean_so.is_file() and clean_so.read_bytes()[:5] == b"\x7fELF\x02":
                errs = []
                verify_shared_elf_no_user_ctors(clean_so, errs)
                if errs:
                    failures.append(f"CRT-only shared library falsely rejected: {errs}")

                stripped_so = td_p / "libstripped.so"
                shutil.copy2(clean_so, stripped_so)
                subprocess.check_call([strip_bin, "--strip-all", str(stripped_so)])
                errs = []
                verify_shared_elf_no_user_ctors(stripped_so, errs)
                if not errs:
                    failures.append("Stripped shared library with non-empty .init_array unexpectedly accepted")

                ctor_c = td_p / "ctor.c"
                ctor_c.write_text(
                    "static int g_v; __attribute__((constructor)) static void evil_init(void) { g_v = 1; }\n"
                    "int lynx_selftest_evil(void) { return g_v; }\n",
                    encoding="utf-8",
                )
                for tag, extra_flags in (("with_crt", []), ("nostartfiles_8b", ["-nostartfiles"])):
                    evil_so = td_p / f"libevil_{tag}.so"
                    subprocess.check_call([cc_bin, "-shared", "-fPIC", "-O2", *extra_flags, str(ctor_c), "-o", str(evil_so)])
                    errs = []
                    verify_shared_elf_no_user_ctors(evil_so, errs)
                    if not errs:
                        failures.append(f"Constructor shared library ({tag}) unexpectedly accepted")

                dup_fd_c = td_p / "dup_fd.c"
                dup_fd_c.write_text(
                    "static int g_fd; __attribute__((constructor)) static void frame_dummy(void) { g_fd = 7; }\n"
                    "int lynx_selftest_dup_fd(void) { return g_fd; }\n",
                    encoding="utf-8",
                )
                for tag, extra_flags in (("dup_with_crt", []), ("fake_nostartfiles", ["-nostartfiles"])):
                    dup_so = td_p / f"libfd_{tag}.so"
                    subprocess.check_call([cc_bin, "-shared", "-fPIC", "-O2", *extra_flags, str(dup_fd_c), "-o", str(dup_so)])
                    errs = []
                    verify_shared_elf_no_user_ctors(dup_so, errs)
                    if not errs:
                        failures.append(f"Spoofed frame_dummy shared library ({tag}) unexpectedly accepted")

    for tier, mnemonic, ops, legal in (
        ("BASELINE", "ldr", "d31, [sp]", False),
        ("BASELINE", "mrs", "x0, fpcr", False),
        ("SCALAR", "ptrue", "p1.b", False),
        ("ARM_SHA2", "aese", "v1.16b, v2.16b", False),
        ("SCALAR", "add", "v1.4s, v2.4s, v3.4s", False),
        ("NEON", "sha256h", "q1, q2, v0.4s", False),
        ("NEON", "eor3", "v1.16b, v2.16b, v3.16b, v4.16b", False),
        ("NEON", "pmull", "v0.1q, v1.1d, v2.1d", False),
        ("ARM_PMULL", "pmull", "v0.1q, v1.1d, v2.1d", True),
        ("ARM_PMULL", "pmull2", "v0.1q, v1.2d, v2.2d", True),
        ("ARM_PMULL", "eor3", "v1.16b, v2.16b, v3.16b, v4.16b", False),
        ("ARM_PMULL", "sha256h", "q1, q2, v0.4s", False),
        ("ARM_PMULL", "aese", "v1.16b, v2.16b", False),
        ("ARM_PMULL", "ptrue", "p1.b", False),
        ("ARM_SHA2", "sha256h", "q1, q2, v0.4s", True),
        ("ARM_SHA2", "sha256su1", "v0.4s, v1.4s, v2.4s", True),
        ("ARM_SHA2", "eor3", "v1.16b, v2.16b, v3.16b, v4.16b", False),
        ("ARM_SHA3", "eor3", "v1.16b, v2.16b, v3.16b, v4.16b", True),
        ("ARM_SHA3", "bcax", "v0.16b, v1.16b, v2.16b, v3.16b", True),
        ("ARM_SHA3", "sha256su0", "v1.4s, v2.4s", False),
        ("ARM_SHA3", "eor3", "z1.d, z1.d, z2.d, z3.d", False),
    ):
        if (check_arm64_instruction_for_tier(tier, mnemonic, ops) is None) != legal:
            failures.append(f"{tier} ARM instruction check failed: {mnemonic} {ops}")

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
        "  000:   0 (*local*)       3 (GLIBC_2.2.5)   2 (LYNX_2.0)      2 (LYNX_2.0)\n"
        "  004:   1 (*global*)\n"
        "\n"
        "Version definition section '.gnu.version_d' contains 2 entries:\n"
        "  000000: Rev: 1  Flags: BASE  Index: 1  Cnt: 1  Name: liblynx.so.2\n"
        "  0x001c: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: LYNX_2.0\n"
    )
    re_dynsym_good = (
        "Symbol table '.dynsym' contains 5 entries:\n"
        "   Num:    Value          Size Type    Bind   Vis      Ndx Name\n"
        "     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND\n"
        "     1: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND free@GLIBC_2.2.5 (3)\n"
        "     2: 0000000000000000     0 OBJECT  GLOBAL DEFAULT  ABS LYNX_2.0\n"
        "     3: 0000000000001100    32 FUNC    GLOBAL DEFAULT   15 lynx_abi_version@@LYNX_2.0\n"
        "     4: 0000000000002000     0 NOTYPE  GLOBAL DEFAULT   25 _end\n"
    )
    lynx_syms, non_lynx, bad_undef, has_verdef, ver_errs = parse_shared_readelf(re_dynsym_good, re_ver_good)
    if lynx_syms != ["lynx_abi_version"] or non_lynx or bad_undef or not has_verdef or ver_errs:
        failures.append(
            f"Shared readelf good fixture failed: lynx={lynx_syms} non_lynx={non_lynx} "
            f"bad_undef={bad_undef} has_verdef={has_verdef} ver_errs={ver_errs}"
        )

    if len(EXPECTED_C_EXPORTS) != 40:
        failures.append("Unexpected v2 C export count")
    old_node = "LYNX_1.0"
    old_exports, _, _, old_defined, _ = parse_shared_readelf(
        re_dynsym_good.replace(EXPECTED_ELF_VERSION_NODE, old_node),
        re_ver_good.replace(EXPECTED_ELF_VERSION_NODE, old_node))
    if old_exports or old_defined:
        failures.append("The retired ABI node was accepted as v2")

    # Missing .gnu.version_d / .gnu.version MUST reject literal @@LYNX_2.0 names!
    lynx_syms_nv, non_lynx_nv, _, has_verdef_nv, ver_errs_nv = parse_shared_readelf(re_dynsym_good, "")
    if has_verdef_nv or not ver_errs_nv or lynx_syms_nv or not non_lynx_nv:
        failures.append(
            f"Shared missing-verdef fixture unexpectedly passed: has_verdef={has_verdef_nv} "
            f"lynx={lynx_syms_nv} non_lynx={non_lynx_nv} ver_errs={ver_errs_nv}"
        )

    # STT_OBJECT in .text, IFUNC, WEAK, FUNC _end, hidden @LYNX_2.0, unversioned, bad ABS, forbidden undef.
    re_ver_bad = (
        "Version symbols section '.gnu.version' contains 11 entries:\n"
        "  000:   0 (*local*)       1 (*global*)      2 (LYNX_2.0)      2 (LYNX_2.0)\n"
        "  004:   2 (LYNX_2.0)      2 (LYNX_2.0)      2 (LYNX_2.0)      1 (*global*)\n"
        "  008:   2h(LYNX_2.0)      1 (*global*)      2 (LYNX_2.0)\n"
        "\n"
        "Version definition section '.gnu.version_d' contains 2 entries:\n"
        "  000000: Rev: 1  Flags: BASE  Index: 1  Cnt: 1  Name: liblynx.so.2\n"
        "  0x001c: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: LYNX_2.0\n"
    )
    re_dynsym_bad = (
        "Symbol table '.dynsym' contains 11 entries:\n"
        "   Num:    Value          Size Type    Bind   Vis      Ndx Name\n"
        "     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND\n"
        "     1: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND __gxx_personality_v0\n"
        "     2: 0000000000001100    32 FUNC    GLOBAL DEFAULT   15 lynx_abi_version@@LYNX_2.0\n"
        "     3: 0000000000001200    16 OBJECT  GLOBAL DEFAULT   15 lynx_verify@@LYNX_2.0\n"
        "     4: 0000000000001300    16 IFUNC   GLOBAL DEFAULT   15 lynx_locate@@LYNX_2.0\n"
        "     5: 0000000000001400    16 FUNC    WEAK   DEFAULT   15 lynx_correct_views@@LYNX_2.0\n"
        "     6: 0000000000001500    16 FUNC    GLOBAL DEFAULT   15 LYNX_extra@@LYNX_2.0\n"
        "     7: 0000000000001600    16 FUNC    GLOBAL DEFAULT   15 _end\n"
        "     8: 0000000000001700    16 FUNC    GLOBAL DEFAULT   15 lynx_encode@LYNX_2.0\n"
        "     9: 0000000000001800    16 FUNC    GLOBAL DEFAULT   15 lynx_digest\n"
        "    10: 0000000000000000     0 OBJECT  GLOBAL DEFAULT  ABS LYNX_2.0@@WRONG\n"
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
        ("paciasp", ""),
        ("autiasp", ""),
        ("pacia1716", ""),
        ("autia1716", ""),
        ("pacibsp", ""),
        ("autibsp", ""),
        ("bti", "c"),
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

    fused_evex_spill_fixture = [
        (
            "fused_evex_spill_kernel",
            [
                (0x00, "movq", "movq %rsp,%rbp", "movq %rsp,%rbp", "00: fp_setup"),
                (0x10, "vgf2p8affineqb", "vgf2p8affineqb $0x0,-0x80(%rsp),%zmm2,%zmm1", "vgf2p8affineqb $0x0,-0x80(%rsp),%zmm2,%zmm1", "10: evex_affine_rsp"),
                (0x18, "vpxorq", "vpxorq 0x40(%rbp),%zmm3,%zmm4", "vpxorq 0x40(%rbp),%zmm3,%zmm4", "18: evex_xor_rbp"),
                (0x20, "vpternlogd", "vpternlogd $0x96,0x80(%rsp,%rax,1),%zmm5,%zmm6", "vpternlogd $0x96,0x80(%rsp,%rax,1),%zmm5,%zmm6", "20: evex_tern_idx"),
                (0x28, "vpternlogd", "vpternlogd $0x96,0x20(%rsp){1to8},%zmm7,%zmm8", "vpternlogd $0x96,0x20(%rsp){1to8},%zmm7,%zmm8", "28: scalar_bcast_ok"),
                (0x30, "vpbroadcastq", "vpbroadcastq 0x28(%rsp),%zmm9", "vpbroadcastq 0x28(%rsp),%zmm9", "30: vpbroadcastq_ok"),
                (0x38, "jne", "jne 10", "jne 10 <fused_evex_spill_kernel+0x10>", "38: backedge"),
            ],
        ),
        (
            "rbp_not_frame_ptr_kernel",
            [
                (0x00, "movq", "movq 0x8(%rsp),%rbp", "movq 0x8(%rsp),%rbp", "00: rbp_data_load"),
                (0x10, "vpxorq", "vpxorq %zmm1,%zmm2,%zmm0", "vpxorq %zmm1,%zmm2,%zmm0", "10: xor0"),
                (0x18, "vpxorq", "vpxorq 0x40(%rbp),%zmm3,%zmm4", "vpxorq 0x40(%rbp),%zmm3,%zmm4", "18: rbp_heap_ptr_ok"),
                (0x20, "jne", "jne 10", "jne 10 <rbp_not_frame_ptr_kernel+0x10>", "20: backedge"),
            ],
        ),
    ]
    fe_hits = scan_avx512_hot_loop_zmm_spills(fused_evex_spill_fixture)
    if len(fe_hits) != 3 or [h[1].split(": ")[1] for h in fe_hits] != [
        "evex_affine_rsp",
        "evex_xor_rbp",
        "evex_tern_idx",
    ]:
        failures.append(f"Expected exact 3 fused-EVEX spill hits (exempting {{1to8}}, vpbroadcastq & non-FP %rbp), got {fe_hits}")

    if find_arm64_objdump() is not None:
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

    # ARM64 -mgeneral-regs-only BASELINE/SCALAR purity + hot-loop Q-register spill fixtures
    if check_arm64_instruction_for_tier("BASELINE", "eor", "v0.16b, v1.16b, v2.16b") is None:
        failures.append("ARM64 BASELINE unexpectedly accepted NEON vector operand")
    if check_arm64_instruction_for_tier("SCALAR", "ldr", "q0, [x0]") is None:
        failures.append("ARM64 SCALAR unexpectedly accepted Q-register load")
    if check_arm64_instruction_for_tier("BASELINE", "eor", "x0, x1, x2") is not None:
        failures.append("ARM64 BASELINE rejected pure GPR eor")
    if check_arm64_instruction_for_tier("BASELINE", "cbz", "w0, d10") is not None:
        failures.append("ARM64 BASELINE falsely rejected GNU objdump hex branch target d10")
    if check_arm64_instruction_for_tier("BASELINE", "b.eq", "b14") is not None:
        failures.append("ARM64 BASELINE falsely rejected GNU objdump hex branch target b14")

    arm64_q_spill_fixture = [
        (
            "neon_t16_fwd_strip_spilling",
            [
                (0x4178, "mov", "x29, sp", "x29, sp", "4178: fp_setup"),
                (0x4180, "eor", "v0.16b, v1.16b, v2.16b", "v0.16b, v1.16b, v2.16b", "4180: xor0_single_op"),
                (0x43FC, "stp", "q26, q24, [sp, #368]", "q26, q24, [sp, #368]", "43fc: stp_q_sp"),
                (0x4454, "ldr", "q13, [sp, #368]", "q13, [sp, #368]", "4454: ldr_q13_sp"),
                (0x4480, "str", "q13, [x17, x0]", "q13, [x17, x0]", "4480: heap_store_ok"),
                (0x448C, "ldr", "q8, [x29, #384]", "q8, [x29, #384]", "448c: ldr_q8_fp"),
                (0x4490, "str", "d8, [sp, #96]", "d8, [sp, #96]", "4490: str_d8_sp"),
                (0x4500, "b.lo", "4180", "4180 <neon_t16_fwd_strip_spilling+0x8>", "4500: backedge"),
            ],
        ),
        (
            "r4_p0_1_gf16_outer_loop_sp_alias_ld1",
            [
                (0x9DF0, "movi", "v0.4s, #0x0", "v0.4s, #0x0", "9df0: outer_hdr"),
                (0x9E00, "eor", "v1.16b, v2.16b, v3.16b", "v1.16b, v2.16b, v3.16b", "9e00: inner_c"),
                (0x9E04, "b.ne", "0x9e00", "0x9e00 <r4_p0_1+0x10>", "9e04: inner_backedge"),
                (0x9FB0, "add", "x4, sp, #0xa0", "x4, sp, #0xa0", "9fb0: sp_alias_x4"),
                (0x9FE0, "stp", "q4, q0, [sp, #160]", "q4, q0, [sp, #160]", "9fe0: outer_stp_sp"),
                (0x9FE4, "ld1", "{v0.16b, v1.16b}, [x4]", "{v0.16b, v1.16b}, [x4]", "9fe4: outer_ld1_x4"),
                (0xA024, "b.ne", "0x9df0", "0x9df0 <r4_p0_1>", "a024: outer_backedge"),
            ],
        ),
        (
            "r4_p0_2_loop_with_bl_call_spill",
            [
                (0x1EC0, "eor", "v6.16b, v6.16b, v7.16b", "v6.16b, v6.16b, v7.16b", "1ec0: couple"),
                (0x1F80, "str", "q7, [sp, #48]", "q7, [sp, #48]", "1f80: spill_before_bl"),
                (0x1FC4, "bl", "0x720", "0x720 <neon_plane_rc4>", "1fc4: outlined_bl"),
                (0x1FCC, "ldr", "q1, [sp, #48]", "q1, [sp, #48]", "1fcc: reload_after_bl"),
                (0x2084, "b.hs", "0x1ec0", "0x1ec0 <r4_p0_2>", "2084: loop_backedge"),
            ],
        ),
        (
            "r4_p0_3_sp_alias_postinc_vec_array",
            [
                (0x1FC8, "mov", "x11, sp", "x11, sp", "1fc8: alias_x11_sp"),
                (0x1FE0, "mov", "x8, x11", "x8, x11", "1fe0: alias_x8_x11"),
                (0x1FF8, "ldr", "q0, [x3, x5]", "q0, [x3, x5]", "1ff8: heap_ld_ok"),
                (0x1FFC, "str", "q0, [x8], #16", "q0, [x8], #16", "1ffc: stack_arr_postinc"),
                (0x2004, "b.ne", "0x1ff8", "0x1ff8 <r4_p0_3+0x30>", "2004: copy_loop"),
                (0x2010, "ldr", "q2, [x11, #32]", "q2, [x11, #32]", "2010: outer_alias_ld"),
                (0x2020, "b.lo", "0x1fe0", "0x1fe0 <r4_p0_3+0x18>", "2020: strip_backedge"),
            ],
        ),
        (
            "neon_clean_no_spill",
            [
                (0x0F0, "stp", "d8, d9, [sp, #96]", "d8, d9, [sp, #96]", "0f0: prologue_d_save_ok"),
                (0x0F8, "b", "0x110", "0x110 <neon_clean_no_spill+0x20>", "0f8: jump_past_shared_epilogue"),
                (0x100, "ldp", "d8, d9, [sp, #96]", "d8, d9, [sp, #96]", "100: shared_epilogue_d_restore_ok"),
                (0x104, "ret", "", "", "104: shared_epilogue_ret"),
                (0x110, "ldr", "x29, [sp, #16]", "x29, [sp, #16]", "110: x29_data_ptr"),
                (0x114, "add", "x4, sp, #0x40", "x4, sp, #0x40", "114: dead_sp_alias"),
                (0x118, "ldr", "x4, [x0]", "x4, [x0]", "118: x4_redefined_heap"),
                (0x120, "eor", "v1.16b, v2.16b, v3.16b", "v1.16b, v2.16b, v3.16b", "120: inner0"),
                (0x124, "ldr", "q7, [x29, #32]", "q7, [x29, #32]", "124: non_fp_x29_ok"),
                (0x128, "ldr", "q6, [x4]", "q6, [x4]", "128: killed_alias_x4_ok"),
                (0x12C, "b.ls", "0x100", "0x100 <neon_clean_no_spill+0x10>", "12c: backward_exit_to_ret_ok"),
                (0x130, "b.ne", "0x120", "0x120 <neon_clean_no_spill+0x30>", "130: inner_backedge"),
                (0x134, "b", "0x100", "0x100 <neon_clean_no_spill+0x10>", "134: tail_to_shared_ret"),
            ],
        ),
    ]
    arm_q_hits = scan_arm64_hot_loop_q_spills(arm64_q_spill_fixture)
    expected_arm_q_tags = [
        "stp_q_sp",
        "ldr_q13_sp",
        "ldr_q8_fp",
        "str_d8_sp",
        "outer_stp_sp",
        "outer_ld1_x4",
        "spill_before_bl",
        "reload_after_bl",
        "stack_arr_postinc",
        "outer_alias_ld",
    ]
    if [h[1].split(": ")[1] for h in arm_q_hits] != expected_arm_q_tags:
        failures.append(
            f"Expected exact {len(expected_arm_q_tags)} ARM64 hot-loop Q/D-spill hits {expected_arm_q_tags}, got {arm_q_hits}"
        )

    if find_arm64_objdump() is not None:
        with tempfile.TemporaryDirectory() as td_qsp:
            qsp_text = struct.pack("<IIIII", 0x6E221C20, 0x6E251C83, 0x3D802BE0, 0x54FFFFA1, 0xD65F03C0)
            shstrtab = b"\x00.text\x00.shstrtab\x00.symtab\x00.strtab\x00"
            shstrtab_padded = shstrtab + (b"\x00" * ((8 - (len(shstrtab) % 8)) % 8))
            strtab = b"\x00hot_q_spill\x00"
            strtab_padded = strtab + (b"\x00" * ((8 - (len(strtab) % 8)) % 8))
            sym0 = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
            sym1 = struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(qsp_text))
            symtab = sym0 + sym1
            off_text = 64
            off_shstr = off_text + len(qsp_text)
            off_str = off_shstr + len(shstrtab_padded)
            off_sym = off_str + len(strtab_padded)
            off_shdr = off_sym + len(symtab)
            ehdr = (b"\x7fELF\x02\x01\x01\x00" + (b"\x00" * 8)) + struct.pack(
                "<HHIQQQIHHHHHH", 1, 183, 1, 0, 0, off_shdr, 0, 64, 0, 0, 64, 5, 2
            )
            def _qshdr(name, stype, flags, addr, offset, size, link, info, align, entsize):
                return struct.pack("<IIQQQQIIQQ", name, stype, flags, addr, offset, size, link, info, align, entsize)
            shdrs = (
                _qshdr(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                + _qshdr(1, 1, 6, 0, off_text, len(qsp_text), 0, 0, 4, 0)
                + _qshdr(7, 3, 0, 0, off_shstr, len(shstrtab), 0, 0, 1, 0)
                + _qshdr(25, 3, 0, 0, off_str, len(strtab), 0, 0, 1, 0)
                + _qshdr(17, 2, 0, 0, off_sym, len(symtab), 3, 1, 8, 24)
            )
            qelf_p = Path(td_qsp) / "arm64_q_spill_neg.o"
            qelf_p.write_bytes(ehdr + qsp_text + shstrtab_padded + strtab_padded + symtab + shdrs)
            q_errs: List[str] = []
            q_insns, q_bad = audit_arm64_object(qelf_p, q_errs, False)
            if q_insns != 5 or q_bad != 1 or not any("hot-loop Q-register stack spill" in e for e in q_errs):
                failures.append(
                    f"ARM64 binary Q-spill ELF fixture expected (5 insns, 1 spill violation), "
                    f"got ({q_insns}, {q_bad}), errs={q_errs}"
                )

    # R5-P0-2 regressions:
    # (a) Actual G3 Clay RC4 %zmm caller-saved spill/reload across outlined returning `call` + linked-ELF detection
    rc4_call_spill_fixture = [
        (
            "avx512_encode_rc4_loop_impl",
            [
                (0x92F0, "movq", "movq %rsp,%rbp", "movq %rsp,%rbp", "92f0: fp_setup"),
                (0x9300, "vpxord", "vpxord %zmm1,%zmm2,%zmm8", "vpxord %zmm1,%zmm2,%zmm8", "9300: couple_xor"),
                (0x9320, "vpshufb", "vpshufb %zmm8,%zmm3,%zmm9", "vpshufb %zmm8,%zmm3,%zmm9", "9320: gf_shuf"),
                (0x93A7, "vmovdqa32", "vmovdqa32 %zmm9,-0x130(%rbp)", "vmovdqa32 %zmm9,-0x130(%rbp)", "93a7: rc4_spill_before_call"),
                (0x9438, "call", "call 9100", "call 9100 <avx512_encode_plane_q>", "9438: outlined_plane_call"),
                (0x948E, "vmovdqa32", "vmovdqa32 -0x130(%rbp),%zmm9", "vmovdqa32 -0x130(%rbp),%zmm9", "948e: rc4_reload_after_call"),
                (0x9E6D, "ja", "ja 9300", "ja 9300 <avx512_encode_rc4_loop_impl+0x10>", "9e6d: loop_backedge"),
            ],
        ),
        (
            "contractual_ptr_array_and_l1d_scratch_ok",
            [
                (0x100, "leaq", "leaq 0x80(%rsp),%rdx", "leaq 0x80(%rsp),%rdx", "100: scratch_base"),
                (0x110, "vmovdqa64", "vmovdqa64 (%rdx),%zmm0", "vmovdqa64 (%rdx),%zmm0", "110: stepped_l1d_acc_ok"),
                (0x118, "vpunpcklbw", "vpunpcklbw %zmm1,%zmm0,%zmm2", "vpunpcklbw %zmm1,%zmm0,%zmm2", "118: unpck0"),
                (0x120, "vpunpckhbw", "vpunpckhbw %zmm1,%zmm0,%zmm3", "vpunpckhbw %zmm1,%zmm0,%zmm3", "120: unpck1"),
                (0x128, "addq", "addq $0x40,%rdx", "addq $0x40,%rdx", "128: step_ptr"),
                (0x130, "jne", "jne 110", "jne 110 <contractual+0x10>", "130: acc_backedge"),
                (0x200, "vpbroadcastq", "vpbroadcastq %r13,%zmm0", "vpbroadcastq %r13,%zmm0", "200: ptr_off_bcast"),
                (0x208, "vpaddq", "vpaddq (%rbx),%zmm0,%zmm2", "vpaddq (%rbx),%zmm0,%zmm2", "208: ptr_add0"),
                (0x210, "vpaddq", "vpaddq 0x40(%rbx),%zmm0,%zmm3", "vpaddq 0x40(%rbx),%zmm0,%zmm3", "210: ptr_add1"),
                (0x218, "vmovdqa64", "vmovdqa64 %zmm2,0x140(%rsp)", "vmovdqa64 %zmm2,0x140(%rsp)", "218: ptr_arr_init_ok"),
                (0x220, "leaq", "leaq 0x140(%rsp),%rdi", "leaq 0x140(%rsp),%rdi", "220: pass_ptr_arr"),
                (0x228, "call", "call 500", "call 500 <t16_cauchy145_avx512>", "228: call_leaf"),
                (0x230, "jne", "jne 200", "jne 200 <contractual+0x100>", "230: ptr_loop_backedge"),
            ],
        ),
    ]
    rc4_hits = scan_avx512_hot_loop_zmm_spills(rc4_call_spill_fixture)
    if [h[1].split(": ")[1] for h in rc4_hits] != ["rc4_spill_before_call", "rc4_reload_after_call"]:
        failures.append(f"Expected exact 2 RC4 call-preservation %zmm spill hits, got {rc4_hits}")

    linked_rc4_dis = (
        "Disassembly of section .text:\n"
        "00000000001848f0 <avx512_rc4_linked>:\n"
        "  1848f0:\t48 89 e5\tmov %rsp,%rbp\n"
        "  184900:\t62 f1 75 48 ef c2\tvpxord %zmm2,%zmm1,%zmm0\n"
        "  184910:\t62 f1 75 48 ef db\tvpxord %zmm3,%zmm1,%zmm3\n"
        "  184920:\t62 f1 fd 48 7f 85 10 ff ff ff\tvmovdqa64 %zmm0,-0xf0(%rbp)\n"
        "  184a38:\te8 43 f2 ff ff\tcall 183c80 <plane_q>\n"
        "  184a5a:\t62 f1 fd 48 6f 85 10 ff ff ff\tvmovdqa64 -0xf0(%rbp),%zmm0\n"
        "  18546d:\t0f 87 8d f4 ff ff\tja 184900 <avx512_rc4_linked+0x10>\n"
    )
    linked_rc4_errs: List[str] = []
    _, linked_rc4_leaks = audit_disassembly_by_symbol_tier(
        "selftest_linked_rc4", linked_rc4_dis, {"avx512_rc4_linked": "AVX512"}, linked_rc4_errs
    )
    if linked_rc4_leaks != 2 or not any("hot-loop %zmm stack spill" in e for e in linked_rc4_errs):
        failures.append(f"Expected 2 linked-ELF AVX512 %zmm spill leaks, got ({linked_rc4_leaks}, {linked_rc4_errs})")

    # R5-P1-1 & R5-P2-1 regressions: all 9 adversarial ARM64 alias/CFG probes + real GF8/Clay patterns
    arm64_r6_adv_fixture = [
        (
            "a2_gf8_reg_indexed_add_and_sub",
            [
                (0x6D90, "eor", "v0.16b, v1.16b, v2.16b", "v0.16b, v1.16b, v2.16b", "6d90: hdr"),
                (0x6D98, "add", "x11, sp, #0x10", "x11, sp, #0x10", "6d98: base_sp"),
                (0x6DB0, "add", "x0, x11, x4, lsl #3", "x0, x11, x4, lsl #3", "6db0: reg_idx_add"),
                (0x6DB8, "sub", "x1, x11, x5, lsl #4", "x1, x11, x5, lsl #4", "6db8: reg_idx_sub"),
                (0x6DC0, "str", "q0, [x0]", "q0, [x0]", "6dc0: spill_reg_add"),
                (0x6DC4, "ldr", "q1, [x1, #-16]", "q1, [x1, #-16]", "6dc4: spill_reg_sub"),
                (0x6DC8, "b.ne", "0x6d90", "0x6d90 <a2_gf8>", "6dc8: backedge"),
            ],
        ),
        (
            "a2_clay_saved_reloaded_sp_and_stp_ldp",
            [
                (0x0F30, "eor", "v0.16b, v1.16b, v2.16b", "v0.16b, v1.16b, v2.16b", "0f30: hdr"),
                (0x0F3C, "add", "x28, sp, #0x150", "x28, sp, #0x150", "0f3c: x28_sp"),
                (0x0F58, "add", "x0, x28, w22, uxtb #3", "x0, x28, w22, uxtb #3", "0f58: ext_add"),
                (0x0F6C, "str", "x0, [sp, #72]", "x0, [sp, #72]", "0f6c: save_ptr_str"),
                (0x0F70, "stp", "x19, x28, [sp, #80]", "x19, x28, [sp, #80]", "0f70: save_ptr_stp"),
                (0x0FA0, "bl", "0x2000", "0x2000 <check_abort_flag>", "0fa0: returning_abort_substr_callee"),
                (0x0FDC, "ldr", "x0, [sp, #72]", "x0, [sp, #72]", "0fdc: reload_ptr_ldr"),
                (0x0FE0, "ldp", "x2, x3, [sp, #80]", "x2, x3, [sp, #80]", "0fe0: reload_ptr_ldp"),
                (0x0FEC, "str", "q0, [x0]", "q0, [x0]", "0fec: spill_reloaded_str_ldr"),
                (0x0FF0, "ldr", "q1, [x3]", "q1, [x3]", "0ff0: spill_reloaded_stp_ldp"),
                (0x0FF4, "ldr", "q2, [x2]", "q2, [x2]", "0ff4: non_sp_lane_ldp_ok"),
                (0x0FF8, "b.ne", "0x0f30", "0x0f30 <a2_clay>", "0ff8: backedge"),
            ],
        ),
        (
            "and_align_csel_adr_br_and_reused_x29",
            [
                (0x100, "mov", "x29, sp", "x29, sp", "100: initial_fp"),
                (0x104, "ldr", "x29, [x0]", "x29, [x0]", "104: redefine_x29_heap"),
                (0x108, "add", "x8, sp, #64", "x8, sp, #64", "108: sp_x8"),
                (0x10C, "and", "x9, x8, #-64", "x9, x8, #-64", "10c: align_and"),
                (0x110, "csel", "x10, x19, x9, eq", "x10, x19, x9, eq", "110: csel_sp"),
                (0x114, "adr", "x11, 0x118", "x11, 0x118", "114: adr_hdr"),
                (0x118, "eor", "v0.16b, v1.16b, v2.16b", "v0.16b, v1.16b, v2.16b", "118: loop_hdr"),
                (0x11C, "ldr", "q3, [x29, #16]", "q3, [x29, #16]", "11c: killed_x29_heap_ok"),
                (0x120, "str", "q0, [x9]", "q0, [x9]", "120: spill_and_aligned"),
                (0x124, "ldr", "q1, [x10]", "q1, [x10]", "124: spill_csel"),
                (0x128, "cbz", "w12, 0x130", "w12, 0x130", "128: exit_cond"),
                (0x12C, "br", "x11", "x11", "12c: indirect_br_backedge"),
                (0x130, "str", "q0, [sp, #16]", "q0, [sp, #16]", "130: post_br_no_fallthrough_ok"),
                (0x134, "ret", "", "", "134: ret"),
            ],
        ),
    ]
    adv_hits = scan_arm64_hot_loop_q_spills(arm64_r6_adv_fixture)
    expected_adv_tags = [
        "spill_reg_add",
        "spill_reg_sub",
        "spill_reloaded_str_ldr",
        "spill_reloaded_stp_ldp",
        "spill_and_aligned",
        "spill_csel",
    ]
    if [h[1].split(": ")[1] for h in adv_hits] != expected_adv_tags:
        failures.append(f"Expected exact {expected_adv_tags} on R6 adversarial ARM64 probes, got {adv_hits}")

    if find_arm64_objdump() is not None:
        with tempfile.TemporaryDirectory() as td_adv_bin:
            # Encoded ARM64 ELF negative fixture covering derived SP + reg-indexed add + str/ldr slot reload + bl:
            #  0: 910103fc  add x28, sp, #0x40
            #  4: 4e221c20  and v0.16b, v1.16b, v2.16b
            #  8: 8b040f80  add x0, x28, x4, lsl #3
            #  c: f90027e0  str x0, [sp, #72]
            # 10: 94000004  bl  0x20 (returning local helper)
            # 14: f94027e0  ldr x0, [sp, #72]
            # 18: 3d800000  str q0, [x0]
            # 1c: 54ffff41  b.ne 0x4
            # 20: d65f03c0  ret
            adv_text = struct.pack(
                "<IIIIIIIII",
                0x910103FC,
                0x4E221C20,
                0x8B040F80,
                0xF90027E0,
                0x94000004,
                0xF94027E0,
                0x3D800000,
                0x54FFFF41,
                0xD65F03C0,
            )
            shstrtab = b"\x00.text\x00.shstrtab\x00.symtab\x00.strtab\x00"
            shstrtab_padded = shstrtab + (b"\x00" * ((8 - (len(shstrtab) % 8)) % 8))
            strtab = b"\x00clay_derived_q_spill\x00"
            strtab_padded = strtab + (b"\x00" * ((8 - (len(strtab) % 8)) % 8))
            sym0 = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
            sym1 = struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(adv_text))
            symtab = sym0 + sym1
            off_text = 64
            off_shstr = off_text + len(adv_text)
            off_str = off_shstr + len(shstrtab_padded)
            off_sym = off_str + len(strtab_padded)
            off_shdr = off_sym + len(symtab)
            ehdr = (b"\x7fELF\x02\x01\x01\x00" + (b"\x00" * 8)) + struct.pack(
                "<HHIQQQIHHHHHH", 1, 183, 1, 0, 0, off_shdr, 0, 64, 0, 0, 64, 5, 2
            )
            def _ashdr(name, stype, flags, addr, offset, size, link, info, align, entsize):
                return struct.pack("<IIQQQQIIQQ", name, stype, flags, addr, offset, size, link, info, align, entsize)
            shdrs = (
                _ashdr(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                + _ashdr(1, 1, 6, 0, off_text, len(adv_text), 0, 0, 4, 0)
                + _ashdr(7, 3, 0, 0, off_shstr, len(shstrtab), 0, 0, 1, 0)
                + _ashdr(25, 3, 0, 0, off_str, len(strtab), 0, 0, 1, 0)
                + _ashdr(17, 2, 0, 0, off_sym, len(symtab), 3, 1, 8, 24)
            )
            aelf_p = Path(td_adv_bin) / "arm64_derived_call_spill_neg.o"
            aelf_p.write_bytes(ehdr + adv_text + shstrtab_padded + strtab_padded + symtab + shdrs)
            a_errs: List[str] = []
            a_insns, a_bad = audit_arm64_object(aelf_p, a_errs, False)
            if a_insns != 9 or a_bad != 1 or not any("hot-loop Q-register stack spill" in e for e in a_errs):
                failures.append(
                    f"ARM64 binary derived+bl Q-spill ELF fixture expected (9 insns, 1 spill), "
                    f"got ({a_insns}, {a_bad}), errs={a_errs}"
                )

    # R6-P2-2: Generic numeric ARM64 hint policy (ARMv8.0-A hints 0..5 allowed; PAC/BTI/RAS hints rejected)
    if check_arm64_neon_instruction("hint", "#0") is not None:
        failures.append("ARMv8.0-A generic 'hint #0' (nop) unexpectedly rejected")
    for bad_hint in ("#7", "#8", "#24", "#25", "#0x19", "#29", "#32", "#34", "#38"):
        if check_arm64_neon_instruction("hint", bad_hint) is None:
            failures.append(f"Post-ARMv8.0-A generic 'hint {bad_hint}' unexpectedly passed")

    # R6-P1-1: x86 loop-recomputed frame alias, constant-indexed alias, reg-add alias,
    # single-vector-op call, nested scalar/const-bounded loops, and unrelated stack lea probes
    x86_r7_adv_fixture = [
        (
            "remat_alias_and_reg_add_and_const_idx",
            [
                (0x100, "movq", "movq %rsp,%rbp", "movq %rsp,%rbp", "100: fp"),
                (0x108, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "108: compute"),
                (0x110, "leaq", "leaq 0x0(%rbp),%r10", "leaq 0x0(%rbp),%r10", "110: remat_rbp"),
                (0x118, "vmovdqa32", "vmovdqa32 %zmm0,-0x130(%r10)", "vmovdqa32 %zmm0,-0x130(%r10)", "118: hit_remat_store"),
                (0x120, "call", "call 400", "call 400 <helper_fn>", "120: ret_call"),
                (0x128, "movq", "movq $0x40,%rcx", "movq $0x40,%rcx", "128: const_rcx"),
                (0x130, "movq", "movq %rsp,%r11", "movq %rsp,%r11", "130: copy_rsp"),
                (0x138, "addq", "addq %rcx,%r11", "addq %rcx,%r11", "138: reg_add_r11"),
                (0x140, "vmovdqa32", "vmovdqa32 (%r11),%zmm3", "vmovdqa32 (%r11),%zmm3", "140: hit_reg_add"),
                (0x148, "leaq", "leaq 0x0(%rbp),%r10", "leaq 0x0(%rbp),%r10", "148: remat_rbp2"),
                (0x150, "vmovdqa32", "vmovdqa32 -0x130(%r10,%rcx,1),%zmm4", "vmovdqa32 -0x130(%r10,%rcx,1),%zmm4", "150: hit_const_idx"),
                (0x158, "jne", "jne 108", "jne 108 <remat_alias+0x8>", "158: backedge"),
            ],
        ),
        (
            "nested_scalar_and_small_const_parent",
            [
                (0x200, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "200: parent_vec"),
                (0x208, "vmovdqa64", "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa64 %zmm0,0x40(%rsp)", "208: hit_parent_spill"),
                (0x210, "addq", "addq $0x1,%rax", "addq $0x1,%rax", "210: inner_scalar"),
                (0x218, "cmpq", "cmpq %rbx,%rax", "cmpq %rbx,%rax", "218: inner_cmp"),
                (0x220, "jne", "jne 210", "jne 210 <nested+0x10>", "220: inner_scalar_backedge"),
                (0x228, "jne", "jne 200", "jne 200 <nested>", "228: parent_backedge"),
            ],
        ),
        (
            "qword_payload_with_unrelated_lea",
            [
                (0x300, "leaq", "leaq 0x400(%rsp),%rdi", "leaq 0x400(%rsp),%rdi", "300: unrelated_lea"),
                (0x310, "vpaddq", "vpaddq %zmm1,%zmm2,%zmm0", "vpaddq %zmm1,%zmm2,%zmm0", "310: qword_compute"),
                (0x318, "vmovdqa64", "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa64 %zmm0,0x40(%rsp)", "318: hit_qword_spill"),
                (0x320, "call", "call 500", "call 500 <other_fn>", "320: call"),
                (0x328, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm0", "vmovdqa64 0x40(%rsp),%zmm0", "328: hit_qword_reload"),
                (0x330, "jne", "jne 310", "jne 310 <qword+0x10>", "330: backedge"),
            ],
        ),
        (
            "progressively_indexed_l1d_scratch_ok",
            [
                (0x400, "leaq", "leaq 0x80(%rsp),%r12", "leaq 0x80(%rsp),%r12", "400: l1d_base"),
                (0x408, "xorl", "xorl %eax,%eax", "xorl %eax,%eax", "408: idx0"),
                (0x410, "vmovdqa64", "vmovdqa64 (%r12,%rax,1),%zmm0", "vmovdqa64 (%r12,%rax,1),%zmm0", "410: l1d_indexed_ok"),
                (0x418, "vpxord", "vpxord %zmm1,%zmm0,%zmm0", "vpxord %zmm1,%zmm0,%zmm0", "418: compute"),
                (0x420, "addq", "addq $0x40,%rax", "addq $0x40,%rax", "420: step_idx"),
                (0x428, "cmpq", "cmpq %rbx,%rax", "cmpq %rbx,%rax", "428: cmp"),
                (0x430, "jne", "jne 410", "jne 410 <l1d+0x10>", "430: backedge"),
            ],
        ),
    ]
    x86_r7_hits = scan_avx512_hot_loop_zmm_spills(x86_r7_adv_fixture)
    expected_x86_r7 = [
        "hit_remat_store",
        "hit_reg_add",
        "hit_const_idx",
        "hit_parent_spill",
        "hit_qword_spill",
        "hit_qword_reload",
    ]
    if [h[1].split(": ")[1] for h in x86_r7_hits] != expected_x86_r7:
        failures.append(f"Expected exact {expected_x86_r7} on R7 x86 adversarial probes, got {x86_r7_hits}")

    # R6-P1-1 encoded x86-64 ELF binary negative fixture (rematerialized `lea 0x0(%rbp),%r10` RC4 spill)
    # tested through BOTH `audit_object` AND linked-ELF `audit_disassembly_by_symbol_tier`!
    if resolve_binutil("objdump") is not None and resolve_binutil("readelf") is not None:
        with tempfile.TemporaryDirectory() as td_x86_bin:
            # 0: mov %rsp,%rbp; 3: vpxord %zmm2,%zmm1,%zmm0; 9: lea 0x0(%rbp),%r10;
            # d: vmovdqa32 %zmm0,-0x130(%r10); 17: call 2d; 1c: lea 0x0(%rbp),%r10;
            # 20: vmovdqa32 -0x130(%r10),%zmm0; 2a: jne 3; 2c: ret; 2d: ret
            x86_text = bytes.fromhex(
                "4889e562f17548efc24c8d550062d17d487f82d0feffff"
                "e8110000004c8d550062d17d486f82d0feffff75d7c3c3"
            )
            shstrtab = b"\x00.text\x00.shstrtab\x00.symtab\x00.strtab\x00"
            shstrtab_padded = shstrtab + (b"\x00" * ((8 - (len(shstrtab) % 8)) % 8))
            strtab = b"\x00rc4_remat_alias_spill\x00"
            strtab_padded = strtab + (b"\x00" * ((8 - (len(strtab) % 8)) % 8))
            sym0 = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
            sym1 = struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(x86_text))
            symtab = sym0 + sym1
            off_text = 64
            off_shstr = off_text + len(x86_text)
            off_str = off_shstr + len(shstrtab_padded)
            off_sym = off_str + len(strtab_padded)
            off_shdr = off_sym + len(symtab)
            ehdr = (b"\x7fELF\x02\x01\x01\x00" + (b"\x00" * 8)) + struct.pack(
                "<HHIQQQIHHHHHH", 1, 62, 1, 0, 0, off_shdr, 0, 64, 0, 0, 64, 5, 2
            )
            def _xshdr(name, stype, flags, addr, offset, size, link, info, align, entsize):
                return struct.pack("<IIQQQQIIQQ", name, stype, flags, addr, offset, size, link, info, align, entsize)
            shdrs = (
                _xshdr(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                + _xshdr(1, 1, 6, 0, off_text, len(x86_text), 0, 0, 1, 0)
                + _xshdr(7, 3, 0, 0, off_shstr, len(shstrtab), 0, 0, 1, 0)
                + _xshdr(25, 3, 0, 0, off_str, len(strtab), 0, 0, 1, 0)
                + _xshdr(17, 2, 0, 0, off_sym, len(symtab), 3, 1, 8, 24)
            )
            xelf_p = Path(td_x86_bin) / "x86_remat_rc4_spill_neg.o"
            xelf_p.write_bytes(ehdr + x86_text + shstrtab_padded + strtab_padded + symtab + shdrs)
            x_errs: List[str] = []
            x_insns, x_bad = audit_object(xelf_p, "x86_remat_rc4_spill_neg.o", "AVX512", x_errs, False)
            if x_insns != 10 or x_bad != 2 or not any("hot-loop %zmm stack spill" in e for e in x_errs):
                failures.append(
                    f"x86 binary remat-alias RC4 ELF fixture expected (10 insns, 2 spills), "
                    f"got ({x_insns}, {x_bad}), errs={x_errs}"
                )
            x_dis = run_cmd(["objdump", "-d", "--show-raw-insn", "--insn-width=16", str(xelf_p)])
            xl_errs: List[str] = []
            _, xl_bad = audit_disassembly_by_symbol_tier(
                "selftest_linked_remat_rc4", x_dis, {"rc4_remat_alias_spill": "AVX512"}, xl_errs
            )
            if xl_bad != 2 or not any("hot-loop %zmm stack spill" in e for e in xl_errs):
                failures.append(
                    f"x86 linked remat-alias RC4 fixture expected 2 spills, got ({xl_bad}, {xl_errs})"
                )

    # R6-P1-2 & R6-P2-1: ARM64 canonical frame-relative slot tracking (Clay x27, cross-base mov x29,sp,
    # sub sp #1 lsl #12, reg-held -64 mask, cinc, conservative sub at join, multi-hop adr->b->b->br)
    arm64_r7_adv_fixture = [
        (
            "clay_x27_cross_base_slots",
            [
                (0x100, "add", "x28, sp, #0x150", "x28, sp, #0x150", "100: x28_sp"),
                (0x104, "add", "x27, sp, #0x130", "x27, sp, #0x130", "104: x27_sp"),
                (0x108, "mov", "x29, sp", "x29, sp", "108: x29_sp"),
                (0x110, "eor", "v0.16b, v1.16b, v2.16b", "v0.16b, v1.16b, v2.16b", "110: hdr"),
                (0x114, "add", "x0, x28, w22, uxtb #3", "x0, x28, w22, uxtb #3", "114: derived_x0"),
                (0x118, "stur", "x0, [x27, #-232]", "x0, [x27, #-232]", "118: save_via_x27"),
                (0x11C, "str", "x0, [sp, #80]", "x0, [sp, #80]", "11c: save_via_sp"),
                (0x120, "bl", "0x200", "0x200 <helper>", "120: bl"),
                (0x124, "ldr", "x1, [sp, #72]", "x1, [sp, #72]", "124: reload_x27_via_sp"),
                (0x128, "ldur", "x2, [x27, #-232]", "x2, [x27, #-232]", "128: reload_x27_via_x27"),
                (0x12C, "ldr", "x3, [x29, #80]", "x3, [x29, #80]", "12c: reload_sp_via_x29"),
                (0x130, "str", "q0, [x1]", "q0, [x1]", "130: hit_x27_to_sp"),
                (0x134, "str", "q1, [x2]", "q1, [x2]", "134: hit_x27_to_x27"),
                (0x138, "str", "q2, [x3]", "q2, [x3]", "138: hit_sp_to_x29"),
                (0x13C, "b.ne", "0x110", "0x110 <clay_x27+0x10>", "13c: backedge"),
            ],
        ),
        (
            "sub_lsl12_regmask_cinc_and_join_sub",
            [
                (0x200, "add", "x0, sp, #0x40", "x0, sp, #0x40", "200: x0_sp"),
                (0x204, "str", "x0, [sp, #72]", "x0, [sp, #72]", "204: save_72"),
                (0x208, "sub", "sp, sp, #1, lsl #12", "sp, sp, #1, lsl #12", "208: sub_4096"),
                (0x20C, "mov", "x12, #-64", "x12, #-64", "20c: reg_mask"),
                (0x210, "cbz", "w1, 0x218", "w1, 0x218", "210: branch_join"),
                (0x214, "mov", "x5, x0", "x5, x0", "214: x5_may_sp"),
                (0x218, "eor", "v0.16b, v1.16b, v2.16b", "v0.16b, v1.16b, v2.16b", "218: hdr"),
                (0x21C, "ldr", "x1, [sp, #4168]", "x1, [sp, #4168]", "21c: reload_4168"),
                (0x220, "and", "x2, x1, x12", "x2, x1, x12", "220: and_regmask"),
                (0x224, "cinc", "x3, x2, eq", "x3, x2, eq", "224: cinc_alias"),
                (0x228, "sub", "x4, x1, x5", "x4, x1, x5", "228: sub_may_sp_join"),
                (0x22C, "str", "q0, [x3]", "q0, [x3]", "22c: hit_lsl12_mask_cinc"),
                (0x230, "str", "q1, [x4]", "q1, [x4]", "230: hit_sub_join"),
                (0x234, "b.ne", "0x218", "0x218 <sub_lsl12+0x18>", "234: backedge"),
            ],
        ),
    ]
    arm_r7_hits = scan_arm64_hot_loop_q_spills(arm64_r7_adv_fixture)
    expected_arm_r7 = [
        "hit_x27_to_sp",
        "hit_x27_to_x27",
        "hit_sp_to_x29",
        "hit_lsl12_mask_cinc",
        "hit_sub_join",
    ]
    if [h[1].split(": ")[1] for h in arm_r7_hits] != expected_arm_r7:
        failures.append(f"Expected exact {expected_arm_r7} on R7 ARM64 adversarial probes, got {arm_r7_hits}")

    # R6-P1-2, R6-P2-1, R6-P2-2 encoded ARM64 ELF binary regression fixtures
    if find_arm64_objdump() is not None:
        def _build_arm64_rel_elf(sym_name: str, words: Sequence[int]) -> bytes:
            tb = struct.pack(f"<{len(words)}I", *words)
            shstr = b"\x00.text\x00.shstrtab\x00.symtab\x00.strtab\x00"
            shstr_p = shstr + (b"\x00" * ((8 - (len(shstr) % 8)) % 8))
            strt = b"\x00" + sym_name.encode("ascii") + b"\x00"
            strt_p = strt + (b"\x00" * ((8 - (len(strt) % 8)) % 8))
            st = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0) + struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(tb))
            o_t = 64
            o_shs = o_t + len(tb)
            o_str = o_shs + len(shstr_p)
            o_sym = o_str + len(strt_p)
            o_shdr = o_sym + len(st)
            eh = (b"\x7fELF\x02\x01\x01\x00" + (b"\x00" * 8)) + struct.pack(
                "<HHIQQQIHHHHHH", 1, 183, 1, 0, 0, o_shdr, 0, 64, 0, 0, 64, 5, 2
            )
            def _s(nm, tp, fl, ad, of, sz, lk, inf, al, es):
                return struct.pack("<IIQQQQIIQQ", nm, tp, fl, ad, of, sz, lk, inf, al, es)
            sh = (
                _s(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                + _s(1, 1, 6, 0, o_t, len(tb), 0, 0, 4, 0)
                + _s(7, 3, 0, 0, o_shs, len(shstr), 0, 0, 1, 0)
                + _s(25, 3, 0, 0, o_str, len(strt), 0, 0, 1, 0)
                + _s(17, 2, 0, 0, o_sym, len(st), 3, 1, 8, 24)
            )
            return eh + tb + shstr_p + strt_p + st + sh

        with tempfile.TemporaryDirectory() as td_r7_arm:
            # (1) Clay x27 saved-pointer slot ELF (`stur x0,[x27,#-232]` + `ldr x0,[sp,#72]` + `str q0,[x0]`)
            p_x27 = Path(td_r7_arm) / "clay_x27_slot.o"
            p_x27.write_bytes(_build_arm64_rel_elf("clay_x27_slot_spill", (
                0x910543FC, 0x9104C3FB, 0x6E221C20, 0x8B360F80, 0xF8118360,
                0x94000005, 0xF94027E0, 0x3D800000, 0x54FFFF41, 0xD65F03C0, 0xD65F03C0,
            )))
            e1: List[str] = []
            i1_c, b1_c = audit_arm64_object(p_x27, e1, False)
            if i1_c != 11 or b1_c != 1 or not any("hot-loop Q-register stack spill" in e for e in e1):
                failures.append(f"ARM64 binary Clay x27 ELF expected (11, 1), got ({i1_c}, {b1_c}), errs={e1}")

            # (2) Multi-hop `adr -> b -> b -> br` ELF
            p_hop = Path(td_r7_arm) / "adr_multihop_br.o"
            p_hop.write_bytes(_build_arm64_rel_elf("adr_multihop_br", (
                0x14000006, 0x3D8003E0, 0x34000061, 0xD61F0140, 0x17FFFFFD,
                0xD65F03C0, 0x10FFFF6A, 0x17FFFFFD, 0xD65F03C0,
            )))
            e2: List[str] = []
            i2_c, b2_c = audit_arm64_object(p_hop, e2, False)
            if i2_c != 9 or b2_c != 1 or not any("hot-loop Q-register stack spill" in e for e in e2):
                failures.append(f"ARM64 binary multi-hop adr->br ELF expected (9, 1), got ({i2_c}, {b2_c}), errs={e2}")

            # (3) Encoded `sub sp, sp, #1, lsl #12` + reg-held `-64` mask + `cinc` ELF
            p_lsl = Path(td_r7_arm) / "sub_lsl12_mask_cinc.o"
            p_lsl.write_bytes(_build_arm64_rel_elf("sub_lsl12_mask_cinc", (
                0x910103E0, 0xF90027E0, 0xD14007FF, 0x928007EC, 0x6E221C20,
                0xF94827E1, 0x8A0C0022, 0x9A821443, 0x3D800060, 0x54FFFF61,
                0x914007FF, 0xD65F03C0,
            )))
            e3: List[str] = []
            i3_c, b3_c = audit_arm64_object(p_lsl, e3, False)
            if i3_c != 12 or b3_c != 1 or not any("hot-loop Q-register stack spill" in e for e in e3):
                failures.append(f"ARM64 binary sub-lsl12+mask+cinc ELF expected (12, 1), got ({i3_c}, {b3_c}), errs={e3}")

            # (4) Encoded PAC/BTI hint-space ELF (`paciasp`, `autiasp`, `bti c`, `xpaclri`, `pacia1716`, `autia1716`)
            p_pac = Path(td_r7_arm) / "bad_pac_bti.o"
            p_pac.write_bytes(_build_arm64_rel_elf("bad_pac_bti", (
                0xD503233F, 0xD50323BF, 0xD503245F, 0xD50320FF, 0xD503211F, 0xD503219F,
            )))
            e4: List[str] = []
            i4_c, b4_c = audit_arm64_object(p_pac, e4, False)
            if i4_c != 6 or b4_c != 6:
                failures.append(f"ARM64 binary PAC/BTI ELF expected (6, 6), got ({i4_c}, {b4_c}), errs={e4}")

    # R7-P1-1: x86 synthetic closure fixtures (all 5 residual cases:
    #   (a) latch-recomputed identical frame alias,
    #   (b) saved-slot invariant frame-base reload (`mov %rbp, -0x20(%rsp)` -> `mov -0x20(%rsp), %r10`),
    #   (c) small-constant `dec`/`sub $1` + `jne`/`jnz` inner countdown loop,
    #   (d) per-access pointer-array store exemption catching unrelated spill at `0x240(%rsp)`,
    #   (e) constant-register-indexed reload of the same pointer-array slot (`mov $0x40,%eax; vmovdqu64 (%rsp,%rax,1),%zmm0`))
    x86_r8_adv_fixture = [
        (
            "r8_a_latch_recomputed_alias",
            [
                (0x100, "movq", "movq %rsp,%rbp", "movq %rsp,%rbp", "100: fp"),
                (0x108, "subq", "subq $0x200,%rsp", "subq $0x200,%rsp", "108: alloc"),
                (0x110, "leaq", "leaq -0x130(%rbp),%r10", "leaq -0x130(%rbp),%r10", "110: init_r10"),
                (0x118, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "118: compute"),
                (0x120, "vmovdqa32", "vmovdqa32 %zmm0,(%r10)", "vmovdqa32 %zmm0,(%r10)", "120: hit_latch_store"),
                (0x128, "vmovdqa32", "vmovdqa32 (%r10),%zmm3", "vmovdqa32 (%r10),%zmm3", "128: hit_latch_reload"),
                (0x130, "leaq", "leaq -0x130(%rbp),%r10", "leaq -0x130(%rbp),%r10", "130: latch_remat"),
                (0x138, "jne", "jne 118", "jne 118 <r8_a+0x18>", "138: backedge"),
            ],
        ),
        (
            "r8_b_saved_slot_frame_reload",
            [
                (0x200, "movq", "movq %rsp,%rbp", "movq %rsp,%rbp", "200: fp"),
                (0x208, "subq", "subq $0x100,%rsp", "subq $0x100,%rsp", "208: alloc"),
                (0x210, "movq", "movq %rbp,-0x20(%rsp)", "movq %rbp,-0x20(%rsp)", "210: save_rbp"),
                (0x218, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "218: compute"),
                (0x220, "movq", "movq -0x20(%rsp),%r10", "movq -0x20(%rsp),%r10", "220: reload_r10_1"),
                (0x228, "vmovdqa32", "vmovdqa32 %zmm0,-0x40(%r10)", "vmovdqa32 %zmm0,-0x40(%r10)", "228: hit_slot_store"),
                (0x230, "call", "call 900", "call 900 <helper_fn>", "230: call"),
                (0x238, "movq", "movq -0x20(%rsp),%r10", "movq -0x20(%rsp),%r10", "238: reload_r10_2"),
                (0x240, "vmovdqa32", "vmovdqa32 -0x40(%r10),%zmm0", "vmovdqa32 -0x40(%r10),%zmm0", "240: hit_slot_reload"),
                (0x248, "jne", "jne 218", "jne 218 <r8_b+0x18>", "248: backedge"),
            ],
        ),
        (
            "r8_c_dec_jne_small_countdown",
            [
                (0x300, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "300: outer_vec"),
                (0x308, "vmovdqa64", "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa64 %zmm0,0x40(%rsp)", "308: hit_dec_outer_store"),
                (0x310, "movl", "movl $0x4,%ecx", "movl $0x4,%ecx", "310: trip4"),
                (0x318, "vpxord", "vpxord %zmm3,%zmm4,%zmm5", "vpxord %zmm3,%zmm4,%zmm5", "318: inner1"),
                (0x320, "vpxord", "vpxord %zmm5,%zmm6,%zmm7", "vpxord %zmm5,%zmm6,%zmm7", "320: inner2"),
                (0x328, "decl", "decl %ecx", "decl %ecx", "328: dec_ecx"),
                (0x330, "jne", "jne 318", "jne 318 <r8_c+0x18>", "330: inner_be"),
                (0x338, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm0", "vmovdqa64 0x40(%rsp),%zmm0", "338: hit_dec_outer_reload"),
                (0x340, "decq", "decq %r8", "decq %r8", "340: outer_dec"),
                (0x348, "jnz", "jnz 300", "jnz 300 <r8_c>", "348: outer_be"),
            ],
        ),
        (
            "r8_d_ptr_array_plus_unrelated_spill",
            [
                (0x400, "leaq", "leaq 0x0(%rsp),%rdi", "leaq 0x0(%rsp),%rdi", "400: arg_ptr_arr"),
                (0x408, "vpaddq", "vpaddq %zmm1,%zmm2,%zmm0", "vpaddq %zmm1,%zmm2,%zmm0", "408: ptr_step"),
                (0x410, "vmovdqu64", "vmovdqu64 %zmm0,0x0(%rsp)", "vmovdqu64 %zmm0,0x0(%rsp)", "410: clean_ptr_store_ok"),
                (0x418, "vmovdqa64", "vmovdqa64 %zmm3,0x240(%rsp)", "vmovdqa64 %zmm3,0x240(%rsp)", "418: hit_unrel_store"),
                (0x420, "call", "call 900", "call 900 <kernel_fn>", "420: call"),
                (0x428, "vmovdqa64", "vmovdqa64 0x240(%rsp),%zmm3", "vmovdqa64 0x240(%rsp),%zmm3", "428: hit_unrel_reload"),
                (0x430, "jne", "jne 400", "jne 400 <r8_d>", "430: backedge"),
            ],
        ),
        (
            "r8_e_const_idx_same_slot_reload",
            [
                (0x500, "leaq", "leaq 0x0(%rsp),%rdi", "leaq 0x0(%rsp),%rdi", "500: arg_ptr_arr"),
                (0x508, "vpaddq", "vpaddq %zmm1,%zmm2,%zmm0", "vpaddq %zmm1,%zmm2,%zmm0", "508: ptr_step"),
                (0x510, "vmovdqu64", "vmovdqu64 %zmm0,0x40(%rsp)", "vmovdqu64 %zmm0,0x40(%rsp)", "510: hit_cidx_store"),
                (0x518, "call", "call 900", "call 900 <kernel_fn>", "518: call"),
                (0x520, "movl", "movl $0x40,%eax", "movl $0x40,%eax", "520: const_eax"),
                (0x528, "vmovdqu64", "vmovdqu64 (%rsp,%rax,1),%zmm0", "vmovdqu64 (%rsp,%rax,1),%zmm0", "528: hit_cidx_reload"),
                (0x530, "jne", "jne 500", "jne 500 <r8_e>", "530: backedge"),
            ],
        ),
    ]
    x86_r8_hits = scan_avx512_hot_loop_zmm_spills(x86_r8_adv_fixture)
    expected_x86_r8 = [
        "hit_latch_store",
        "hit_latch_reload",
        "hit_slot_store",
        "hit_slot_reload",
        "hit_dec_outer_store",
        "hit_dec_outer_reload",
        "hit_unrel_store",
        "hit_unrel_reload",
        "hit_cidx_store",
        "hit_cidx_reload",
    ]
    if [h[1].split(": ")[1] for h in x86_r8_hits] != expected_x86_r8:
        failures.append(f"Expected exact {expected_x86_r8} on R8 x86 adversarial probes, got {x86_r8_hits}")

    # R7-P1-2 & R7-P2-1: ARM64 synthetic closure fixtures:
    #   (a) `mov sp, x29` SP restoration after `sub sp, sp, #1, lsl #12` preserving `[x27, #-232]` canonical match,
    #   (b) saving & reloading frame-derived `x27` from a stack slot preserving exact canonical frame offset,
    #   (c) chained `adr x10, L -> br x10 -> L -> br x10` loop without killing `br` operand before propagation!
    arm64_r8_adv_fixture = [
        (
            "r8_arm_mov_sp_x29_restore",
            [
                (0x100, "mov", "x29, sp", "x29, sp", "100: save_fp"),
                (0x104, "add", "x27, sp, #0x130", "x27, sp, #0x130", "104: x27_base"),
                (0x108, "add", "x0, sp, #0x40", "x0, sp, #0x40", "108: sp_ptr"),
                (0x10C, "stur", "x0, [x27, #-232]", "x0, [x27, #-232]", "10c: save_slot_72"),
                (0x110, "sub", "sp, sp, #1, lsl #12", "sp, sp, #1, lsl #12", "110: sub_4096"),
                (0x114, "mov", "sp, x29", "sp, x29", "114: restore_sp_fp"),
                (0x118, "ldr", "x1, [sp, #72]", "x1, [sp, #72]", "118: reload_slot_72"),
                (0x11C, "str", "q0, [x1]", "q0, [x1]", "11c: hit_mov_sp_x29"),
                (0x120, "b.ne", "118", "118 <r8_arm_a+0x18>", "120: backedge"),
            ],
        ),
        (
            "r8_arm_saved_x27_exact_offset",
            [
                (0x200, "add", "x27, sp, #0x130", "x27, sp, #0x130", "200: x27_base"),
                (0x204, "str", "x27, [sp, #16]", "x27, [sp, #16]", "204: save_x27"),
                (0x208, "mov", "x27, #0", "x27, #0", "208: clobber_x27"),
                (0x20C, "ldr", "x27, [sp, #16]", "x27, [sp, #16]", "20c: reload_x27"),
                (0x210, "add", "x0, sp, #0x40", "x0, sp, #0x40", "210: sp_ptr"),
                (0x214, "stur", "x0, [x27, #-232]", "x0, [x27, #-232]", "214: save_slot_72"),
                (0x218, "ldr", "x1, [sp, #72]", "x1, [sp, #72]", "218: reload_slot_72"),
                (0x21C, "str", "q0, [x1]", "q0, [x1]", "21c: hit_saved_x27"),
                (0x220, "b.ne", "218", "218 <r8_arm_b+0x18>", "220: backedge"),
            ],
        ),
        (
            "r8_arm_chained_br_br_loop",
            [
                (0x300, "adr", "x10, 308", "x10, 308 <L>", "300: adr_L"),
                (0x304, "br", "x10", "x10", "304: first_br"),
                (0x308, "str", "q0, [sp, #16]", "q0, [sp, #16]", "308: hit_chained_br"),
                (0x30C, "cbz", "x1, 314", "x1, 314 <exit>", "30c: exit_cond"),
                (0x310, "br", "x10", "x10", "310: second_br"),
                (0x314, "ret", "", "", "314: ret"),
            ],
        ),
    ]
    arm_r8_hits = scan_arm64_hot_loop_q_spills(arm64_r8_adv_fixture)
    expected_arm_r8 = ["hit_mov_sp_x29", "hit_saved_x27", "hit_chained_br"]
    if [h[1].split(": ")[1] for h in arm_r8_hits] != expected_arm_r8:
        failures.append(f"Expected exact {expected_arm_r8} on R8 ARM64 adversarial probes, got {arm_r8_hits}")

    # R8-P1-1 & R8-P2-2: x86 closure probes covering EVERY demonstrated Astra-6.3 R8 equivalent:
    #   (1) 6+ flag-preserving `vpaddd` insns between `dec` and `jne`,
    #   (2) 4-trip countdown via `lea -1(%rcx),%ecx` + `test %ecx,%ecx` + `jne`,
    #   (3) 4-trip count-up from 32-bit `mov $0xfffffffc,%ecx` (`-4`) + `add $1,%ecx` / `inc %ecx`,
    #   (4a) hardware `loop` as 4-trip inner countdown & (4b) hardware `loop` as outer hot loop backedge,
    #   (5) computed constant index `$1` + `shl $6` (`0x40`) for reload,
    #   (6) computed constant index `$1` + `shl $6` when saving an invariant frame pointer `%rbp`,
    #   (7) merge-masked `vpbroadcastq %rbx,%zmm3{%k1}` preserving payload lanes + external `(%r14)` store,
    #   (8) conditional branch bypassing unmasked `vpbroadcastq`,
    #   (9) unmasked non-bypassed `vpbroadcastq` whose reload feeds `vpaddq` -> external `(%r14)` store,
    #   (10) clean control: pure unmasked `vpbroadcastq` save/reload feeding ONLY `vpaddq` -> `0x60(%rsp)` arg array,
    #   (11) R8-P2-2: clean `0x0(%rsp)` ptr-array store + unrelated spills inside 512 B arg region (`0x1c0`, `0x40`).
    x86_r9_adv_fixture = [
        (
            "r9_1_six_vpaddd_between_dec_jne",
            [
                (0x100, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "100: outer_vec"),
                (0x108, "vmovdqa64", "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa64 %zmm0,0x40(%rsp)", "108: hit_r9_1_store"),
                (0x110, "mov", "mov $0x4,%ecx", "mov $0x4,%ecx", "110: trip4"),
                (0x118, "dec", "dec %ecx", "dec %ecx", "118: dec_ecx"),
                (0x120, "vpaddd", "vpaddd %zmm3,%zmm4,%zmm5", "vpaddd %zmm3,%zmm4,%zmm5", "120: vp1"),
                (0x128, "vpaddd", "vpaddd %zmm3,%zmm5,%zmm5", "vpaddd %zmm3,%zmm5,%zmm5", "128: vp2"),
                (0x130, "vpaddd", "vpaddd %zmm3,%zmm5,%zmm5", "vpaddd %zmm3,%zmm5,%zmm5", "130: vp3"),
                (0x138, "vpaddd", "vpaddd %zmm3,%zmm5,%zmm5", "vpaddd %zmm3,%zmm5,%zmm5", "138: vp4"),
                (0x140, "vpaddd", "vpaddd %zmm3,%zmm5,%zmm5", "vpaddd %zmm3,%zmm5,%zmm5", "140: vp5"),
                (0x148, "vpaddd", "vpaddd %zmm3,%zmm5,%zmm5", "vpaddd %zmm3,%zmm5,%zmm5", "148: vp6"),
                (0x150, "vpaddd", "vpaddd %zmm3,%zmm5,%zmm5", "vpaddd %zmm3,%zmm5,%zmm5", "150: vp7"),
                (0x158, "jne", "jne 118", "jne 118 <r9_1+0x18>", "158: inner_be"),
                (0x160, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm0", "vmovdqa64 0x40(%rsp),%zmm0", "160: hit_r9_1_reload"),
                (0x168, "dec", "dec %r8", "dec %r8", "168: outer_dec"),
                (0x170, "jne", "jne 100", "jne 100 <r9_1>", "170: outer_be"),
            ],
        ),
        (
            "r9_2_lea_minus1_test_jne",
            [
                (0x200, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "200: outer_vec"),
                (0x208, "vmovdqa64", "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa64 %zmm0,0x40(%rsp)", "208: hit_r9_2_store"),
                (0x210, "mov", "mov $0x4,%ecx", "mov $0x4,%ecx", "210: trip4"),
                (0x218, "vpxord", "vpxord %zmm3,%zmm4,%zmm5", "vpxord %zmm3,%zmm4,%zmm5", "218: inner"),
                (0x220, "lea", "lea -0x1(%rcx),%ecx", "lea -0x1(%rcx),%ecx", "220: lea_dec"),
                (0x224, "add", "add %r9,%r10", "add %r9,%r10", "224: clobber_flags_unrelated"),
                (0x228, "test", "test %ecx,%ecx", "test %ecx,%ecx", "228: test_ecx"),
                (0x22C, "jne", "jne 218", "jne 218 <r9_2+0x18>", "22c: inner_be"),
                (0x230, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm0", "vmovdqa64 0x40(%rsp),%zmm0", "230: hit_r9_2_reload"),
                (0x238, "dec", "dec %r8", "dec %r8", "238: outer_dec"),
                (0x240, "jne", "jne 200", "jne 200 <r9_2>", "240: outer_be"),
            ],
        ),
        (
            "r9_3_neg4_countup_32bit",
            [
                (0x300, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "300: outer_vec"),
                (0x308, "vmovdqa64", "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa64 %zmm0,0x40(%rsp)", "308: hit_r9_3_store"),
                (0x310, "mov", "mov $0xfffffffc,%ecx", "mov $0xfffffffc,%ecx", "310: init_neg4"),
                (0x318, "vpxord", "vpxord %zmm3,%zmm4,%zmm5", "vpxord %zmm3,%zmm4,%zmm5", "318: inner"),
                (0x320, "add", "add $0x1,%ecx", "add $0x1,%ecx", "320: inc_neg4"),
                (0x328, "jne", "jne 318", "jne 318 <r9_3+0x18>", "328: inner_be"),
                (0x330, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm0", "vmovdqa64 0x40(%rsp),%zmm0", "330: hit_r9_3_reload"),
                (0x338, "dec", "dec %r8", "dec %r8", "338: outer_dec"),
                (0x340, "jne", "jne 300", "jne 300 <r9_3>", "340: outer_be"),
            ],
        ),
        (
            "r9_4a_hw_loop_inner_and_4b_outer",
            [
                (0x400, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "400: outer_vec"),
                (0x408, "vmovdqa64", "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa64 %zmm0,0x40(%rsp)", "408: hit_r9_4a_store"),
                (0x410, "mov", "mov $0x4,%ecx", "mov $0x4,%ecx", "410: trip4"),
                (0x418, "vpxord", "vpxord %zmm3,%zmm4,%zmm5", "vpxord %zmm3,%zmm4,%zmm5", "418: inner"),
                (0x420, "loop", "loop 418", "loop 418 <r9_4a+0x18>", "420: inner_hw_loop"),
                (0x428, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm0", "vmovdqa64 0x40(%rsp),%zmm0", "428: hit_r9_4a_reload"),
                (0x430, "dec", "dec %r8", "dec %r8", "430: outer_dec"),
                (0x438, "jne", "jne 400", "jne 400 <r9_4a>", "438: outer_be"),
                (0x440, "ret", "ret", "ret", "440: ret"),
            ],
        ),
        (
            "r9_4b_hw_loop_single_hot",
            [
                (0x480, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "480: vec"),
                (0x488, "vmovdqa64", "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa64 %zmm0,0x40(%rsp)", "488: hit_r9_4b_store"),
                (0x490, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm3", "vmovdqa64 0x40(%rsp),%zmm3", "490: hit_r9_4b_reload"),
                (0x498, "loop", "loop 480", "loop 480 <r9_4b>", "498: hw_loop_be"),
            ],
        ),
        (
            "r9_5_shl_const_idx_reload",
            [
                (0x500, "leaq", "leaq 0x0(%rsp),%rdi", "leaq 0x0(%rsp),%rdi", "500: arg_ptr_arr"),
                (0x508, "vpaddq", "vpaddq %zmm1,%zmm2,%zmm0", "vpaddq %zmm1,%zmm2,%zmm0", "508: ptr_step"),
                (0x510, "vmovdqu64", "vmovdqu64 %zmm0,0x40(%rsp)", "vmovdqu64 %zmm0,0x40(%rsp)", "510: hit_r9_5_store"),
                (0x518, "call", "call 900", "call 900 <kernel_fn>", "518: call"),
                (0x520, "mov", "mov $0x1,%eax", "mov $0x1,%eax", "520: const_1"),
                (0x524, "shl", "shl $0x6,%eax", "shl $0x6,%eax", "524: shl_6_eq_0x40"),
                (0x528, "vmovdqu64", "vmovdqu64 (%rsp,%rax,1),%zmm0", "vmovdqu64 (%rsp,%rax,1),%zmm0", "528: hit_r9_5_reload"),
                (0x530, "jne", "jne 500", "jne 500 <r9_5>", "530: backedge"),
            ],
        ),
        (
            "r9_6_shl_const_idx_save_rbp",
            [
                (0x600, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "600: fp"),
                (0x608, "sub", "sub $0x100,%rsp", "sub $0x100,%rsp", "608: alloc"),
                (0x610, "mov", "mov $0x1,%eax", "mov $0x1,%eax", "610: const_1"),
                (0x614, "shl", "shl $0x6,%eax", "shl $0x6,%eax", "614: shl_6"),
                (0x618, "mov", "mov %rbp,(%rsp,%rax,1)", "mov %rbp,(%rsp,%rax,1)", "618: save_rbp_shl"),
                (0x620, "vpxord", "vpxord %zmm1,%zmm2,%zmm0", "vpxord %zmm1,%zmm2,%zmm0", "620: compute"),
                (0x628, "mov", "mov 0x40(%rsp),%r10", "mov 0x40(%rsp),%r10", "628: reload_r10_1"),
                (0x630, "vmovdqa32", "vmovdqa32 %zmm0,-0x40(%r10)", "vmovdqa32 %zmm0,-0x40(%r10)", "630: hit_r9_6_store"),
                (0x638, "call", "call 900", "call 900 <helper_fn>", "638: call"),
                (0x640, "mov", "mov 0x40(%rsp),%r10", "mov 0x40(%rsp),%r10", "640: reload_r10_2"),
                (0x648, "vmovdqa32", "vmovdqa32 -0x40(%r10),%zmm0", "vmovdqa32 -0x40(%r10),%zmm0", "648: hit_r9_6_reload"),
                (0x650, "jne", "jne 620", "jne 620 <r9_6+0x20>", "650: backedge"),
            ],
        ),
        (
            "r9_7_masked_bcast_and_ext_store",
            [
                (0x700, "leaq", "leaq 0x0(%rsp),%rdi", "leaq 0x0(%rsp),%rdi", "700: arg_ptr_arr"),
                (0x708, "vpaddq", "vpaddq %zmm1,%zmm2,%zmm0", "vpaddq %zmm1,%zmm2,%zmm0", "708: ptr_step"),
                (0x710, "vmovdqu64", "vmovdqu64 %zmm0,0x0(%rsp)", "vmovdqu64 %zmm0,0x0(%rsp)", "710: clean_ptr_arr_ok"),
                (0x718, "vmovdqu64", "vmovdqu64 (%r12),%zmm3", "vmovdqu64 (%r12),%zmm3", "718: load_payload"),
                (0x720, "vpbroadcastq", "vpbroadcastq %rbx,%zmm3{%k1}", "vpbroadcastq %rbx,%zmm3{%k1}", "720: merge_masked_bcast"),
                (0x728, "vmovdqu64", "vmovdqu64 %zmm3,0x240(%rsp)", "vmovdqu64 %zmm3,0x240(%rsp)", "728: hit_r9_7_store"),
                (0x730, "call", "call 900", "call 900 <helper>", "730: call"),
                (0x738, "vmovdqu64", "vmovdqu64 0x240(%rsp),%zmm4", "vmovdqu64 0x240(%rsp),%zmm4", "738: hit_r9_7_reload"),
                (0x740, "vpaddq", "vpaddq (%r13),%zmm4,%zmm2", "vpaddq (%r13),%zmm4,%zmm2", "740: vpaddq_ext"),
                (0x748, "vmovdqu64", "vmovdqu64 %zmm2,(%r14)", "vmovdqu64 %zmm2,(%r14)", "748: ext_buf_store"),
                (0x750, "jne", "jne 700", "jne 700 <r9_7>", "750: backedge"),
            ],
        ),
        (
            "r9_8_cond_bypassed_bcast",
            [
                (0x800, "leaq", "leaq 0x0(%rsp),%rdi", "leaq 0x0(%rsp),%rdi", "800: arg_ptr_arr"),
                (0x808, "vmovdqu64", "vmovdqu64 (%r12),%zmm3", "vmovdqu64 (%r12),%zmm3", "808: load_payload"),
                (0x810, "test", "test %r8,%r8", "test %r8,%r8", "810: cond"),
                (0x814, "je", "je 820", "je 820 <r9_8+0x20>", "814: bypass_bcast"),
                (0x818, "vpbroadcastq", "vpbroadcastq %rbx,%zmm3", "vpbroadcastq %rbx,%zmm3", "818: unmasked_bcast"),
                (0x820, "vmovdqu64", "vmovdqu64 %zmm3,0x240(%rsp)", "vmovdqu64 %zmm3,0x240(%rsp)", "820: hit_r9_8_store"),
                (0x828, "call", "call 900", "call 900 <helper>", "828: call"),
                (0x830, "vmovdqu64", "vmovdqu64 0x240(%rsp),%zmm4", "vmovdqu64 0x240(%rsp),%zmm4", "830: hit_r9_8_reload"),
                (0x838, "vpaddq", "vpaddq (%r13),%zmm4,%zmm2", "vpaddq (%r13),%zmm4,%zmm2", "838: vpaddq_to_arr"),
                (0x840, "vmovdqu64", "vmovdqu64 %zmm2,0x0(%rsp)", "vmovdqu64 %zmm2,0x0(%rsp)", "840: clean_ptr_arr_ok"),
                (0x848, "call", "call 900", "call 900 <kernel>", "848: call2"),
                (0x850, "jne", "jne 800", "jne 800 <r9_8>", "850: backedge"),
            ],
        ),
        (
            "r9_9_unmasked_bcast_feeds_ext_store",
            [
                (0x900, "leaq", "leaq 0x0(%rsp),%rdi", "leaq 0x0(%rsp),%rdi", "900: arg_ptr_arr"),
                (0x908, "vpaddq", "vpaddq %zmm1,%zmm2,%zmm0", "vpaddq %zmm1,%zmm2,%zmm0", "908: ptr_step"),
                (0x910, "vmovdqu64", "vmovdqu64 %zmm0,0x0(%rsp)", "vmovdqu64 %zmm0,0x0(%rsp)", "910: clean_ptr_arr_ok"),
                (0x918, "vpbroadcastq", "vpbroadcastq %rbx,%zmm3", "vpbroadcastq %rbx,%zmm3", "918: pure_bcast"),
                (0x920, "vmovdqu64", "vmovdqu64 %zmm3,0x240(%rsp)", "vmovdqu64 %zmm3,0x240(%rsp)", "920: hit_r9_9_store"),
                (0x928, "call", "call 990", "call 990 <helper>", "928: call"),
                (0x930, "vmovdqu64", "vmovdqu64 0x240(%rsp),%zmm4", "vmovdqu64 0x240(%rsp),%zmm4", "930: hit_r9_9_reload"),
                (0x938, "vpaddq", "vpaddq (%r13),%zmm4,%zmm2", "vpaddq (%r13),%zmm4,%zmm2", "938: vpaddq_ext"),
                (0x940, "vmovdqu64", "vmovdqu64 %zmm2,(%r14)", "vmovdqu64 %zmm2,(%r14)", "940: ext_buf_store"),
                (0x948, "jne", "jne 900", "jne 900 <r9_9>", "948: backedge"),
            ],
        ),
        (
            "r9_10_clean_pure_bcast_ptr_array_control",
            [
                (0xA00, "vpbroadcastq", "vpbroadcastq %rbx,%zmm3", "vpbroadcastq %rbx,%zmm3", "a00: pure_bcast"),
                (0xA08, "vmovdqu64", "vmovdqu64 %zmm3,0x100(%rsp)", "vmovdqu64 %zmm3,0x100(%rsp)", "a08: clean_bcast_save"),
                (0xA10, "call", "call 990", "call 990 <helper>", "a10: call1"),
                (0xA18, "vmovdqu64", "vmovdqu64 0x100(%rsp),%zmm4", "vmovdqu64 0x100(%rsp),%zmm4", "a18: clean_bcast_reload"),
                (0xA20, "vpaddq", "vpaddq (%r13),%zmm4,%zmm2", "vpaddq (%r13),%zmm4,%zmm2", "a20: ptr_add"),
                (0xA28, "vmovdqu64", "vmovdqu64 %zmm2,0x60(%rsp)", "vmovdqu64 %zmm2,0x60(%rsp)", "a28: clean_ptr_arr"),
                (0xA30, "leaq", "leaq 0x60(%rsp),%rdi", "leaq 0x60(%rsp),%rdi", "a30: pass_ptr_arr"),
                (0xA38, "call", "call 990", "call 990 <kernel>", "a38: call2"),
                (0xA40, "jne", "jne a00", "jne a00 <r9_10>", "a40: backedge"),
            ],
        ),
        (
            "r9_11a_p2_2_unrelated_spill_at_0x1c0",
            [
                (0xB00, "leaq", "leaq 0x0(%rsp),%rdi", "leaq 0x0(%rsp),%rdi", "b00: arg_ptr_arr"),
                (0xB08, "vpaddq", "vpaddq %zmm1,%zmm2,%zmm0", "vpaddq %zmm1,%zmm2,%zmm0", "b08: ptr_step"),
                (0xB10, "vmovdqu64", "vmovdqu64 %zmm0,0x0(%rsp)", "vmovdqu64 %zmm0,0x0(%rsp)", "b10: clean_0x0_ok"),
                (0xB18, "vmovdqa64", "vmovdqa64 %zmm3,0x1c0(%rsp)", "vmovdqa64 %zmm3,0x1c0(%rsp)", "b18: hit_r9_11a_store"),
                (0xB20, "call", "call 990", "call 990 <kernel_fn>", "b20: call"),
                (0xB28, "vmovdqa64", "vmovdqa64 0x1c0(%rsp),%zmm3", "vmovdqa64 0x1c0(%rsp),%zmm3", "b28: hit_r9_11a_reload"),
                (0xB30, "jne", "jne b00", "jne b00 <r9_11a>", "b30: backedge"),
            ],
        ),
        (
            "r9_11b_p2_2_unrelated_spill_at_0x40",
            [
                (0xC00, "leaq", "leaq 0x0(%rsp),%rdi", "leaq 0x0(%rsp),%rdi", "c00: arg_ptr_arr"),
                (0xC08, "vpaddq", "vpaddq %zmm1,%zmm2,%zmm0", "vpaddq %zmm1,%zmm2,%zmm0", "c08: ptr_step"),
                (0xC10, "vmovdqu64", "vmovdqu64 %zmm0,0x0(%rsp)", "vmovdqu64 %zmm0,0x0(%rsp)", "c10: clean_0x0_ok"),
                (0xC18, "vmovdqa64", "vmovdqa64 %zmm3,0x40(%rsp)", "vmovdqa64 %zmm3,0x40(%rsp)", "c18: hit_r9_11b_store"),
                (0xC20, "call", "call 990", "call 990 <kernel_fn>", "c20: call"),
                (0xC28, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm3", "vmovdqa64 0x40(%rsp),%zmm3", "c28: hit_r9_11b_reload"),
                (0xC30, "jne", "jne c00", "jne c00 <r9_11b>", "c30: backedge"),
            ],
        ),
    ]
    x86_r9_hits = scan_avx512_hot_loop_zmm_spills(x86_r9_adv_fixture)
    expected_x86_r9 = [
        "hit_r9_1_store",
        "hit_r9_1_reload",
        "hit_r9_2_store",
        "hit_r9_2_reload",
        "hit_r9_3_store",
        "hit_r9_3_reload",
        "hit_r9_4a_store",
        "hit_r9_4a_reload",
        "hit_r9_4b_store",
        "hit_r9_4b_reload",
        "hit_r9_5_store",
        "hit_r9_5_reload",
        "hit_r9_6_store",
        "hit_r9_6_reload",
        "hit_r9_7_store",
        "hit_r9_7_reload",
        "hit_r9_8_store",
        "hit_r9_8_reload",
        "hit_r9_9_store",
        "hit_r9_9_reload",
        "hit_r9_11a_store",
        "hit_r9_11a_reload",
        "hit_r9_11b_store",
        "hit_r9_11b_reload",
    ]
    if [h[1].split(": ")[1] for h in x86_r9_hits] != expected_x86_r9:
        failures.append(f"Expected exact {expected_x86_r9} on R9 x86 adversarial probes, got {x86_r9_hits}")

    # R8-P1-2 & R8-P2-1: ARM64 closure probes covering EVERY demonstrated Astra-6.3 R8 equivalent:
    #   (1) `mov x9,#16; str x27,[sp,x9]` saving canonical frame offset via reg-offset store,
    #   (2) `mov x9,#16; ldr x27,[sp,x9]` reloading canonical frame offset via reg-offset load,
    #   (3) `mov x9,#0x130; add x27,sp,x9` preserving canonical exact_off on register-form add,
    #   (4) `mov x9,#72; ldr x1,[sp,x9]; str d0,[x1]` reloading canonical slot 72 via reg-offset load,
    #   (5) R8-P2-1 (a): identity `add x10,x10,#0` before chained `br x10`,
    #   (6) R8-P2-1 (b): saving & reloading `adr` target `x10` through stack slot before chained `br x10`.
    arm64_r9_adv_fixture = [
        (
            "r9_arm_1_str_x27_reg_off",
            [
                (0x100, "add", "x27, sp, #0x130", "x27, sp, #0x130", "100: x27_base"),
                (0x104, "mov", "x9, #16", "x9, #16", "104: off_16"),
                (0x108, "str", "x27, [sp, x9]", "x27, [sp, x9]", "108: save_x27_reg"),
                (0x10C, "mov", "x27, #0", "x27, #0", "10c: clobber_x27"),
                (0x110, "ldr", "x27, [sp, #16]", "x27, [sp, #16]", "110: reload_x27"),
                (0x114, "add", "x0, sp, #0x40", "x0, sp, #0x40", "114: sp_ptr"),
                (0x118, "stur", "x0, [x27, #-232]", "x0, [x27, #-232]", "118: save_slot_72"),
                (0x11C, "ldr", "x1, [sp, #72]", "x1, [sp, #72]", "11c: reload_slot_72"),
                (0x120, "str", "q0, [x1]", "q0, [x1]", "120: hit_r9_arm_1"),
                (0x124, "b.ne", "11c", "11c <r9_arm_1+0x1c>", "124: backedge"),
            ],
        ),
        (
            "r9_arm_2_ldr_x27_reg_off",
            [
                (0x200, "add", "x27, sp, #0x130", "x27, sp, #0x130", "200: x27_base"),
                (0x204, "str", "x27, [sp, #16]", "x27, [sp, #16]", "204: save_x27"),
                (0x208, "mov", "x27, #0", "x27, #0", "208: clobber_x27"),
                (0x20C, "mov", "x9, #16", "x9, #16", "20c: off_16"),
                (0x210, "ldr", "x27, [sp, x9]", "x27, [sp, x9]", "210: reload_x27_reg"),
                (0x214, "add", "x0, sp, #0x40", "x0, sp, #0x40", "214: sp_ptr"),
                (0x218, "stur", "x0, [x27, #-232]", "x0, [x27, #-232]", "218: save_slot_72"),
                (0x21C, "ldr", "x1, [sp, #72]", "x1, [sp, #72]", "21c: reload_slot_72"),
                (0x220, "str", "q0, [x1]", "q0, [x1]", "220: hit_r9_arm_2"),
                (0x224, "b.ne", "21c", "21c <r9_arm_2+0x1c>", "224: backedge"),
            ],
        ),
        (
            "r9_arm_3_add_x27_sp_reg",
            [
                (0x300, "mov", "x9, #0x130", "x9, #0x130", "300: off_0x130"),
                (0x304, "add", "x27, sp, x9", "x27, sp, x9", "304: x27_reg_add"),
                (0x308, "add", "x0, sp, #0x40", "x0, sp, #0x40", "308: sp_ptr"),
                (0x30C, "stur", "x0, [x27, #-232]", "x0, [x27, #-232]", "30c: save_slot_72"),
                (0x310, "ldr", "x1, [sp, #72]", "x1, [sp, #72]", "310: reload_slot_72"),
                (0x314, "str", "q0, [x1]", "q0, [x1]", "314: hit_r9_arm_3"),
                (0x318, "b.ne", "310", "310 <r9_arm_3+0x10>", "318: backedge"),
            ],
        ),
        (
            "r9_arm_4_ldr_slot72_reg_off_d0",
            [
                (0x400, "add", "x27, sp, #0x130", "x27, sp, #0x130", "400: x27_base"),
                (0x404, "add", "x0, sp, #0x40", "x0, sp, #0x40", "404: sp_ptr"),
                (0x408, "stur", "x0, [x27, #-232]", "x0, [x27, #-232]", "408: save_slot_72"),
                (0x40C, "mov", "x9, #72", "x9, #72", "40c: off_72"),
                (0x410, "ldr", "x1, [sp, x9]", "x1, [sp, x9]", "410: reload_72_reg"),
                (0x414, "str", "d0, [x1]", "d0, [x1]", "414: hit_r9_arm_4"),
                (0x418, "b.ne", "410", "410 <r9_arm_4+0x10>", "418: backedge"),
            ],
        ),
        (
            "r9_arm_5_p2_1_add_zero_br",
            [
                (0x500, "adr", "x10, 508", "x10, 508 <L>", "500: adr_L"),
                (0x504, "br", "x10", "x10", "504: first_br"),
                (0x508, "str", "q0, [sp, #16]", "q0, [sp, #16]", "508: hit_r9_arm_5"),
                (0x50C, "cbz", "x1, 518", "x1, 518 <exit>", "50c: exit_cond"),
                (0x510, "add", "x10, x10, #0", "x10, x10, #0", "510: id_add_zero"),
                (0x514, "br", "x10", "x10", "514: second_br"),
                (0x518, "ret", "", "", "518: ret"),
            ],
        ),
        (
            "r9_arm_6_p2_1_saved_reloaded_br",
            [
                (0x600, "adr", "x10, 60c", "x10, 60c <L>", "600: adr_L"),
                (0x604, "str", "x10, [sp, #32]", "x10, [sp, #32]", "604: save_x10"),
                (0x608, "br", "x10", "x10", "608: first_br"),
                (0x60C, "str", "q0, [sp, #16]", "q0, [sp, #16]", "60c: hit_r9_arm_6"),
                (0x610, "mov", "x10, #0", "x10, #0", "610: clobber_x10"),
                (0x614, "cbz", "x1, 620", "x1, 620 <exit>", "614: exit_cond"),
                (0x618, "ldr", "x10, [sp, #32]", "x10, [sp, #32]", "618: reload_x10"),
                (0x61C, "br", "x10", "x10", "61c: second_br"),
                (0x620, "ret", "", "", "620: ret"),
            ],
        ),
    ]
    arm_r9_hits = scan_arm64_hot_loop_q_spills(arm64_r9_adv_fixture)
    expected_arm_r9 = [
        "hit_r9_arm_1",
        "hit_r9_arm_2",
        "hit_r9_arm_3",
        "hit_r9_arm_4",
        "hit_r9_arm_5",
        "hit_r9_arm_6",
    ]
    if [h[1].split(": ")[1] for h in arm_r9_hits] != expected_arm_r9:
        failures.append(f"Expected exact {expected_arm_r9} on R9 ARM64 adversarial probes, got {arm_r9_hits}")

    # R9-P1-1: GCC-13 -O2 fixed-distance pointer-stride and scaled byte-offset 4-trip inner SIMD loops:
    #   (A1) Exact GCC-13 -O2 Reproducer A (`lea -0x100(%rbx),%rax; ...; add $0x40,%rax; vpaddd; cmp %rax,%rbx; jne`)
    #        inside an outer loop that also advances `%rbx` (`add $0x140,%rbx`),
    #   (A2) Symmetric end-pointer (`lea 0x100(%rax),%rbx; ...; lea 0x40(%rax),%rax; cmp %rbx,%rax; jne`),
    #   (A3) Count-down pointer-stride (`lea 0x100(%rbx),%rax; ...; sub $0x40,%rax; cmp %rbx,%rax; jne`),
    #   (B1) Exact GCC-13 -O2 Reproducer B (`xor %eax,%eax; ...; add $0x40,%rax; cmp $0x100,%rax; jne`),
    #   (B2) Scaled byte-offset count-down (`mov $0x100,%eax; ...; sub $0x40,%rax; cmp $0x0,%rax; jne`),
    #   (B3) Negative scaled byte-offset count-up (`mov $-0x100,%rax; ...; add $0x40,%rax; jne`),
    #   (C)  Clean control: genuine 64-trip 4 KiB L1D strip inner loop (`0..0x1000` step `0x40`) with outer reload only.
    x86_r10_adv_fixture = [
        (
            "r10_a1_gcc13_o2_ptr_equality_stride",
            [
                (0x10, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "10: fp"),
                (0x18, "sub", "sub $0x100,%rsp", "sub $0x100,%rsp", "18: alloc"),
                (0x40, "vpaddd", "vpaddd (%rsi),%zmm1,%zmm1", "vpaddd (%rsi),%zmm1,%zmm1", "40: outer_hdr"),
                (0x47, "lea", "lea -0x100(%rbx),%rax", "lea -0x100(%rbx),%rax", "47: init_ptr_start"),
                (0x5B, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "5b: inner_hdr"),
                (0x61, "add", "add $0x40,%rax", "add $0x40,%rax", "61: step_64"),
                (0x65, "vpaddd", "vpaddd %zmm0,%zmm1,%zmm0", "vpaddd %zmm0,%zmm1,%zmm0", "65: inner_vec"),
                (0x6B, "cmp", "cmp %rax,%rbx", "cmp %rax,%rbx", "6b: ptr_cmp"),
                (0x6E, "jne", "jne 5b", "jne 5b <r10_a1+0x4b>", "6e: inner_be"),
                (0x70, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "70: hit_r10_a1_store"),
                (0x85, "call", "call 900", "call 900 <sink>", "85: call_sink"),
                (0x8A, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "8a: hit_r10_a1_reload"),
                (0x94, "add", "add $0x140,%rbx", "add $0x140,%rbx", "94: outer_step_rbx"),
                (0x9B, "dec", "dec %r15", "dec %r15", "9b: outer_dec"),
                (0x9F, "jne", "jne 40", "jne 40 <r10_a1+0x30>", "9f: outer_be"),
            ],
        ),
        (
            "r10_a2_sym_end_ptr_lea_step",
            [
                (0x100, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "100: fp"),
                (0x110, "vpaddd", "vpaddd %zmm1,%zmm2,%zmm1", "vpaddd %zmm1,%zmm2,%zmm1", "110: outer_hdr"),
                (0x118, "lea", "lea 0x100(%rax),%rbx", "lea 0x100(%rax),%rbx", "118: init_end"),
                (0x120, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "120: inner_hdr"),
                (0x128, "lea", "lea 0x40(%rax),%rax", "lea 0x40(%rax),%rax", "128: lea_step_64"),
                (0x130, "cmp", "cmp %rbx,%rax", "cmp %rbx,%rax", "130: ptr_cmp"),
                (0x134, "jne", "jne 120", "jne 120 <r10_a2+0x20>", "134: inner_be"),
                (0x138, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "138: hit_r10_a2_store"),
                (0x140, "call", "call 900", "call 900 <sink>", "140: call"),
                (0x148, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "148: hit_r10_a2_reload"),
                (0x150, "jne", "jne 110", "jne 110 <r10_a2+0x10>", "150: outer_be"),
            ],
        ),
        (
            "r10_a3_ptr_countdown_stride",
            [
                (0x200, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "200: fp"),
                (0x210, "vpaddd", "vpaddd %zmm1,%zmm2,%zmm1", "vpaddd %zmm1,%zmm2,%zmm1", "210: outer_hdr"),
                (0x218, "lea", "lea 0x100(%rbx),%rax", "lea 0x100(%rbx),%rax", "218: init_hi"),
                (0x220, "vpshufb", "vpshufb -0x40(%rax),%zmm0,%zmm0", "vpshufb -0x40(%rax),%zmm0,%zmm0", "220: inner_hdr"),
                (0x228, "sub", "sub $0x40,%rax", "sub $0x40,%rax", "228: sub_64"),
                (0x230, "cmp", "cmp %rbx,%rax", "cmp %rbx,%rax", "230: ptr_cmp"),
                (0x234, "jne", "jne 220", "jne 220 <r10_a3+0x20>", "234: inner_be"),
                (0x238, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "238: hit_r10_a3_store"),
                (0x240, "call", "call 900", "call 900 <sink>", "240: call"),
                (0x248, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "248: hit_r10_a3_reload"),
                (0x250, "jne", "jne 210", "jne 210 <r10_a3+0x10>", "250: outer_be"),
            ],
        ),
        (
            "r10_b1_gcc13_o2_byte_offset_bound",
            [
                (0x300, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "300: fp"),
                (0x310, "vpaddd", "vpaddd %zmm1,%zmm2,%zmm2", "vpaddd %zmm1,%zmm2,%zmm2", "310: outer_hdr"),
                (0x318, "xor", "xor %eax,%eax", "xor %eax,%eax", "318: init_0"),
                (0x320, "vpshufb", "vpshufb (%rsi,%rax,1),%zmm0,%zmm0", "vpshufb (%rsi,%rax,1),%zmm0,%zmm0", "320: inner_hdr"),
                (0x328, "add", "add $0x40,%rax", "add $0x40,%rax", "328: step_64"),
                (0x330, "cmp", "cmp $0x100,%rax", "cmp $0x100,%rax", "330: cmp_256"),
                (0x334, "jne", "jne 320", "jne 320 <r10_b1+0x20>", "334: inner_be"),
                (0x338, "vmovdqa32", "vmovdqa32 %zmm2,-0x70(%rbp)", "vmovdqa32 %zmm2,-0x70(%rbp)", "338: hit_r10_b1_store"),
                (0x340, "call", "call 900", "call 900 <sink>", "340: call"),
                (0x348, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm2", "vmovdqa32 -0x70(%rbp),%zmm2", "348: hit_r10_b1_reload"),
                (0x350, "jne", "jne 310", "jne 310 <r10_b1+0x10>", "350: outer_be"),
            ],
        ),
        (
            "r10_b2_byte_offset_countdown",
            [
                (0x400, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "400: fp"),
                (0x410, "vpaddd", "vpaddd %zmm1,%zmm2,%zmm2", "vpaddd %zmm1,%zmm2,%zmm2", "410: outer_hdr"),
                (0x418, "mov", "mov $0x100,%eax", "mov $0x100,%eax", "418: init_256"),
                (0x420, "vpshufb", "vpshufb -0x40(%rsi,%rax,1),%zmm0,%zmm0", "vpshufb -0x40(%rsi,%rax,1),%zmm0,%zmm0", "420: inner_hdr"),
                (0x428, "sub", "sub $0x40,%rax", "sub $0x40,%rax", "428: sub_64"),
                (0x430, "cmp", "cmp $0x0,%rax", "cmp $0x0,%rax", "430: cmp_0"),
                (0x434, "jne", "jne 420", "jne 420 <r10_b2+0x20>", "434: inner_be"),
                (0x438, "vmovdqa32", "vmovdqa32 %zmm2,-0x70(%rbp)", "vmovdqa32 %zmm2,-0x70(%rbp)", "438: hit_r10_b2_store"),
                (0x440, "call", "call 900", "call 900 <sink>", "440: call"),
                (0x448, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm2", "vmovdqa32 -0x70(%rbp),%zmm2", "448: hit_r10_b2_reload"),
                (0x450, "jne", "jne 410", "jne 410 <r10_b2+0x10>", "450: outer_be"),
            ],
        ),
        (
            "r10_b3_neg_byte_offset_countup",
            [
                (0x500, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "500: fp"),
                (0x510, "vpaddd", "vpaddd %zmm1,%zmm2,%zmm2", "vpaddd %zmm1,%zmm2,%zmm2", "510: outer_hdr"),
                (0x518, "mov", "mov $-0x100,%rax", "mov $-0x100,%rax", "518: init_neg256"),
                (0x520, "vpshufb", "vpshufb (%rsi,%rax,1),%zmm0,%zmm0", "vpshufb (%rsi,%rax,1),%zmm0,%zmm0", "520: inner_hdr"),
                (0x528, "add", "add $0x40,%rax", "add $0x40,%rax", "528: add_64"),
                (0x530, "jne", "jne 520", "jne 520 <r10_b3+0x20>", "530: inner_be"),
                (0x538, "vmovdqa32", "vmovdqa32 %zmm2,-0x70(%rbp)", "vmovdqa32 %zmm2,-0x70(%rbp)", "538: hit_r10_b3_store"),
                (0x540, "call", "call 900", "call 900 <sink>", "540: call"),
                (0x548, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm2", "vmovdqa32 -0x70(%rbp),%zmm2", "548: hit_r10_b3_reload"),
                (0x550, "jne", "jne 510", "jne 510 <r10_b3+0x10>", "550: outer_be"),
            ],
        ),
        (
            "r10_c_clean_64trip_l1d_strip_inner_control",
            [
                (0x610, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm0", "vmovdqa64 0x40(%rsp),%zmm0", "610: outer_load_ok"),
                (0x618, "xor", "xor %eax,%eax", "xor %eax,%eax", "618: init_0"),
                (0x620, "vpxord", "vpxord (%rsi,%rax,1),%zmm0,%zmm1", "vpxord (%rsi,%rax,1),%zmm0,%zmm1", "620: strip_hdr"),
                (0x628, "add", "add $0x40,%rax", "add $0x40,%rax", "628: step_64"),
                (0x630, "cmp", "cmp $0x1000,%rax", "cmp $0x1000,%rax", "630: cmp_4096_64trips"),
                (0x634, "jne", "jne 620", "jne 620 <r10_c+0x10>", "634: inner_be"),
                (0x638, "jne", "jne 610", "jne 610 <r10_c>", "638: outer_be"),
            ],
        ),
    ]
    x86_r10_hits = scan_avx512_hot_loop_zmm_spills(x86_r10_adv_fixture)
    expected_x86_r10 = [
        "hit_r10_a1_store",
        "hit_r10_a1_reload",
        "hit_r10_a2_store",
        "hit_r10_a2_reload",
        "hit_r10_a3_store",
        "hit_r10_a3_reload",
        "hit_r10_b1_store",
        "hit_r10_b1_reload",
        "hit_r10_b2_store",
        "hit_r10_b2_reload",
        "hit_r10_b3_store",
        "hit_r10_b3_reload",
    ]
    if [h[1].split(": ")[1] for h in x86_r10_hits] != expected_x86_r10:
        failures.append(f"Expected exact {expected_x86_r10} on R10 x86 GCC-13 -O2 stride probes, got {x86_r10_hits}")

    # R10-P1-1: Fail-closed 3-valued inner-loop suppression + transitive pairwise difference (`diff64`/`diff32`)
    # + reverse copy-before-decrement (`rev_fixed8`):
    #   (1) `sep4`: synchronized outer pointer pair (`rbx` & `r14` both advance by `+0x100`),
    #   (2) `after16`: 16-trip synchronized outer pointer pair (`rbx - r13 == 0x400`, both advance by `+0x440`),
    #   (3) `rev_fixed8`: reverse copy-before-decrement (`mov %rax,%rdx; sub $0x40,%rax; cmp %rdx,%rbx; jne`),
    #   (4) `sliding4`: 32-bit derived index (`lea -0x4(%rbx),%eax; add $1,%eax; cmp %eax,%ebx; jne`),
    #   (5) `fail_closed_uncertain`: opaque inner loop with non-trivial unrecognized bound (MUST NOT suppress outer!),
    #   (6) `clean_17trip_control`: explicitly proven 17-trip inner loop (`0..0x440` step `0x40`) -> 0 hits,
    #   (7) `clean_runtime_len_control`: explicitly proven runtime-length inner loop (`end = ptr + arg:rdx`) -> 0 hits.
    x86_r11_adv_fixture = [
        (
            "r11_1_sep4_sync_outer_pair",
            [
                (0x10, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "10: fp"),
                (0x18, "lea", "lea 0x100(%rdi),%r14", "lea 0x100(%rdi),%r14", "18: init_r14"),
                (0x20, "mov", "mov %rdi,%rcx", "mov %rdi,%rcx", "20: init_rcx"),
                (0x24, "mov", "mov %r14,%rbx", "mov %r14,%rbx", "24: init_rbx"),
                (0x30, "vpaddd", "vpaddd (%rcx),%zmm0,%zmm0", "vpaddd (%rcx),%zmm0,%zmm0", "30: inner_hdr"),
                (0x38, "add", "add $0x40,%rcx", "add $0x40,%rcx", "38: step_64"),
                (0x3C, "cmp", "cmp %rcx,%rbx", "cmp %rcx,%rbx", "3c: ptr_cmp"),
                (0x40, "jne", "jne 30", "jne 30 <r11_1+0x20>", "40: inner_be"),
                (0x44, "add", "add $0x100,%rbx", "add $0x100,%rbx", "44: adv_rbx"),
                (0x4C, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "4c: hit_r11_sep4_store"),
                (0x54, "call", "call 900", "call 900 <sink>", "54: call_sink"),
                (0x5C, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "5c: hit_r11_sep4_reload"),
                (0x64, "mov", "mov %r14,%rcx", "mov %r14,%rcx", "64: reset_rcx"),
                (0x68, "add", "add $0x100,%r14", "add $0x100,%r14", "68: adv_r14"),
                (0x70, "dec", "dec %r15", "dec %r15", "70: outer_dec"),
                (0x74, "jne", "jne 30", "jne 30 <r11_1+0x20>", "74: outer_be"),
            ],
        ),
        (
            "r11_2_after16_sync_pair",
            [
                (0x100, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "100: fp"),
                (0x108, "mov", "mov %rdi,%r13", "mov %rdi,%r13", "108: init_r13"),
                (0x110, "lea", "lea 0x400(%rdi),%rbx", "lea 0x400(%rdi),%rbx", "110: init_rbx"),
                (0x120, "mov", "mov %r13,%rax", "mov %r13,%rax", "120: outer_hdr"),
                (0x128, "vpaddd", "vpaddd (%rax),%zmm0,%zmm0", "vpaddd (%rax),%zmm0,%zmm0", "128: inner_hdr"),
                (0x130, "add", "add $0x40,%rax", "add $0x40,%rax", "130: step_64"),
                (0x134, "cmp", "cmp %rax,%rbx", "cmp %rax,%rbx", "134: ptr_cmp"),
                (0x138, "jne", "jne 128", "jne 128 <r11_2+0x28>", "138: inner_be"),
                (0x13C, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "13c: hit_r11_after16_store"),
                (0x144, "call", "call 900", "call 900 <sink>", "144: call_sink"),
                (0x14C, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "14c: hit_r11_after16_reload"),
                (0x154, "add", "add $0x440,%r13", "add $0x440,%r13", "154: adv_r13"),
                (0x15C, "add", "add $0x440,%rbx", "add $0x440,%rbx", "15c: adv_rbx"),
                (0x164, "dec", "dec %r15", "dec %r15", "164: outer_dec"),
                (0x168, "jne", "jne 120", "jne 120 <r11_2+0x20>", "168: outer_be"),
            ],
        ),
        (
            "r11_3_rev_fixed8_copy_before_dec",
            [
                (0x200, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "200: fp"),
                (0x210, "lea", "lea 0x1c0(%rbx),%rax", "lea 0x1c0(%rbx),%rax", "210: outer_hdr"),
                (0x218, "mov", "mov %rax,%rdx", "mov %rax,%rdx", "218: inner_hdr_copy"),
                (0x21C, "sub", "sub $0x40,%rax", "sub $0x40,%rax", "21c: inner_sub64"),
                (0x220, "vpaddd", "vpaddd (%rdx),%zmm0,%zmm0", "vpaddd (%rdx),%zmm0,%zmm0", "220: inner_vec"),
                (0x228, "cmp", "cmp %rdx,%rbx", "cmp %rdx,%rbx", "228: pre_step_cmp"),
                (0x22C, "jne", "jne 218", "jne 218 <r11_3+0x18>", "22c: inner_be"),
                (0x230, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "230: hit_r11_rev8_store"),
                (0x238, "call", "call 900", "call 900 <sink>", "238: call_sink"),
                (0x240, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "240: hit_r11_rev8_reload"),
                (0x248, "add", "add $0x200,%rbx", "add $0x200,%rbx", "248: outer_adv"),
                (0x250, "dec", "dec %r15", "dec %r15", "250: outer_dec"),
                (0x254, "jne", "jne 210", "jne 210 <r11_3+0x10>", "254: outer_be"),
            ],
        ),
        (
            "r11_4_sliding4_32bit_derived_idx",
            [
                (0x300, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "300: fp"),
                (0x310, "lea", "lea -0x4(%rbx),%eax", "lea -0x4(%rbx),%eax", "310: outer_hdr"),
                (0x318, "vpaddd", "vpaddd (%rsi,%rax,4),%zmm0,%zmm0", "vpaddd (%rsi,%rax,4),%zmm0,%zmm0", "318: inner_hdr"),
                (0x320, "add", "add $0x1,%eax", "add $0x1,%eax", "320: step_1_32"),
                (0x324, "cmp", "cmp %eax,%ebx", "cmp %eax,%ebx", "324: cmp_32"),
                (0x328, "jne", "jne 318", "jne 318 <r11_4+0x18>", "328: inner_be"),
                (0x32C, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "32c: hit_r11_sliding4_store"),
                (0x334, "call", "call 900", "call 900 <sink>", "334: call_sink"),
                (0x33C, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "33c: hit_r11_sliding4_reload"),
                (0x344, "add", "add $0x1,%ebx", "add $0x1,%ebx", "344: outer_adv"),
                (0x348, "dec", "dec %r15", "dec %r15", "348: outer_dec"),
                (0x34C, "jne", "jne 310", "jne 310 <r11_4+0x10>", "34c: outer_be"),
            ],
        ),
        (
            "r11_5_fail_closed_uncertain_inner",
            [
                (0x400, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "400: fp"),
                (0x410, "vpaddd", "vpaddd %zmm1,%zmm2,%zmm1", "vpaddd %zmm1,%zmm2,%zmm1", "410: outer_hdr"),
                (0x414, "mov", "mov %rdi,%rax", "mov %rdi,%rax", "414: init_same_orig"),
                (0x418, "mov", "mov %rdi,%rcx", "mov %rdi,%rcx", "418: end_same_orig"),
                (0x41C, "xor", "xor $0x100,%rcx", "xor $0x100,%rcx", "41c: opaque_end_same_orig"),
                (0x420, "vpaddd", "vpaddd (%rax),%zmm0,%zmm0", "vpaddd (%rax),%zmm0,%zmm0", "420: inner_hdr"),
                (0x428, "add", "add $0x40,%rax", "add $0x40,%rax", "428: step_64"),
                (0x42C, "cmp", "cmp %rcx,%rax", "cmp %rcx,%rax", "42c: cmp_uncertain"),
                (0x430, "jne", "jne 420", "jne 420 <r11_5+0x20>", "430: inner_be"),
                (0x434, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "434: hit_r11_uncertain_store"),
                (0x43C, "call", "call 900", "call 900 <sink>", "43c: call_sink"),
                (0x444, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "444: hit_r11_uncertain_reload"),
                (0x44C, "jne", "jne 410", "jne 410 <r11_5+0x10>", "44c: outer_be"),
            ],
        ),
        (
            "r11_6_clean_17trip_control",
            [
                (0x500, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "500: fp"),
                (0x510, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "510: outer_reload_ok"),
                (0x518, "lea", "lea -0x440(%rbx),%rax", "lea -0x440(%rbx),%rax", "518: init_17trips"),
                (0x520, "vpaddd", "vpaddd (%rax),%zmm1,%zmm0", "vpaddd (%rax),%zmm1,%zmm0", "520: inner_hdr"),
                (0x528, "add", "add $0x40,%rax", "add $0x40,%rax", "528: step_64"),
                (0x52C, "cmp", "cmp %rax,%rbx", "cmp %rax,%rbx", "52c: cmp_17"),
                (0x530, "jne", "jne 520", "jne 520 <r11_6+0x20>", "530: inner_be"),
                (0x534, "add", "add $0x440,%rbx", "add $0x440,%rbx", "534: outer_adv"),
                (0x53C, "jne", "jne 510", "jne 510 <r11_6+0x10>", "53c: outer_be"),
            ],
        ),
        (
            "r11_7_clean_runtime_len_control",
            [
                (0x600, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "600: fp"),
                (0x610, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "610: outer_reload_ok"),
                (0x618, "mov", "mov %rdi,%rax", "mov %rdi,%rax", "618: cur_ptr"),
                (0x61C, "lea", "lea (%rdi,%rdx,1),%rbx", "lea (%rdi,%rdx,1),%rbx", "61c: end_runtime_rdx"),
                (0x61E, "xchg", "xchg %ax,%ax", "xchg %ax,%ax", "61e: align_nop"),
                (0x620, "vpaddd", "vpaddd (%rax),%zmm1,%zmm0", "vpaddd (%rax),%zmm1,%zmm0", "620: inner_hdr"),
                (0x628, "add", "add $0x40,%rax", "add $0x40,%rax", "628: step_64"),
                (0x62C, "cmp", "cmp %rbx,%rax", "cmp %rbx,%rax", "62c: cmp_runtime"),
                (0x630, "jne", "jne 620", "jne 620 <r11_7+0x20>", "630: inner_be"),
                (0x634, "add", "add %rdx,%rdi", "add %rdx,%rdi", "634: outer_adv"),
                (0x638, "jne", "jne 610", "jne 610 <r11_7+0x10>", "638: outer_be"),
            ],
        ),
        (
            "r11_8_irreducible_first_m_then_4",
            [
                (0x700, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "700: fp"),
                (0x704, "test", "test %rcx,%rcx", "test %rcx,%rcx", "704: guard_m"),
                (0x708, "je", "je 72c", "je 72c <r11_8+0x2c>", "708: skip_inner_entry2"),
                (0x710, "xor", "xor %eax,%eax", "xor %eax,%eax", "710: outer_hdr_entry1"),
                (0x714, "vpaddd", "vpaddd (%rdi,%rax,4),%zmm0,%zmm0", "vpaddd (%rdi,%rax,4),%zmm0,%zmm0", "714: inner_hdr"),
                (0x71C, "add", "add $0x1,%rax", "add $0x1,%rax", "71c: step_1"),
                (0x724, "cmp", "cmp %rcx,%rax", "cmp %rcx,%rax", "724: cmp_m_or_4"),
                (0x728, "jb", "jb 714", "jb 714 <r11_8+0x14>", "728: inner_be"),
                (0x72C, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "72c: hit_r11_irred_store"),
                (0x734, "call", "call 900", "call 900 <sink>", "734: call_sink"),
                (0x73C, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "73c: hit_r11_irred_reload"),
                (0x744, "mov", "mov $0x4,%ecx", "mov $0x4,%ecx", "744: set_4_after_iter0"),
                (0x74C, "dec", "dec %r15", "dec %r15", "74c: outer_dec"),
                (0x750, "jne", "jne 710", "jne 710 <r11_8+0x10>", "750: outer_be"),
            ],
        ),
        (
            "r11_9_guarded_bound_le4_spill",
            [
                (0x800, "cmp", "cmp $0x4,%r8d", "cmp $0x4,%r8d", "800: guard_le4"),
                (0x804, "ja", "ja 860", "ja 860 <r11_9+0x60>", "804: exit_gt4"),
                (0x808, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "808: fp"),
                (0x80C, "shl", "shl $0x6,%r8", "shl $0x6,%r8", "80c: scale_m"),
                (0x810, "lea", "lea (%rcx,%r8,1),%r14", "lea (%rcx,%r8,1),%r14", "810: end_ptr"),
                (0x814, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "814: outer_hdr"),
                (0x81C, "mov", "mov %rcx,%rax", "mov %rcx,%rax", "81c: init_p"),
                (0x820, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "820: inner_hdr"),
                (0x828, "add", "add $0x40,%rax", "add $0x40,%rax", "828: step64"),
                (0x82C, "cmp", "cmp %rax,%r14", "cmp %rax,%r14", "82c: cmp_end"),
                (0x830, "jne", "jne 820", "jne 820 <r11_9+0x20>", "830: inner_be"),
                (0x834, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "834: hit_r11_guard4_store"),
                (0x83C, "call", "call 900", "call 900 <sink>", "83c: call_sink"),
                (0x844, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "844: hit_r11_guard4_reload"),
                (0x84C, "dec", "dec %r15", "dec %r15", "84c: outer_dec"),
                (0x850, "jne", "jne 814", "jne 814 <r11_9+0x14>", "850: outer_be"),
                (0x860, "ret", "ret", "ret", "860: ret"),
            ],
        ),
        (
            "r11_10_u16_shr12_nibble_spill",
            [
                (0x900, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "900: fp"),
                (0x904, "movzwl", "movzwl %r8w,%eax", "movzwl %r8w,%eax", "904: u16_zext"),
                (0x908, "shrl", "shrl $0xc,%eax", "shrl $0xc,%eax", "908: shr12_nibble"),
                (0x90C, "shl", "shl $0x6,%rax", "shl $0x6,%rax", "90c: scale_m"),
                (0x910, "lea", "lea (%rcx,%rax,1),%r14", "lea (%rcx,%rax,1),%r14", "910: end_ptr"),
                (0x914, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "914: outer_hdr"),
                (0x91C, "mov", "mov %rcx,%rax", "mov %rcx,%rax", "91c: init_p"),
                (0x920, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "920: inner_hdr"),
                (0x928, "add", "add $0x40,%rax", "add $0x40,%rax", "928: step64"),
                (0x92C, "cmp", "cmp %rax,%r14", "cmp %rax,%r14", "92c: cmp_end"),
                (0x930, "jne", "jne 920", "jne 920 <r11_10+0x20>", "930: inner_be"),
                (0x934, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "934: hit_r11_nibble_store"),
                (0x93C, "call", "call 9f0", "call 9f0 <sink>", "93c: call_sink"),
                (0x944, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "944: hit_r11_nibble_reload"),
                (0x94C, "dec", "dec %r15", "dec %r15", "94c: outer_dec"),
                (0x950, "jne", "jne 914", "jne 914 <r11_10+0x14>", "950: outer_be"),
            ],
        ),
        (
            "r11_11_twostep_unrolled16_spill",
            [
                (0xA00, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "a00: fp"),
                (0xA08, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "a08: outer_hdr"),
                (0xA10, "xor", "xor %eax,%eax", "xor %eax,%eax", "a10: zero_rax"),
                (0xA14, "vpshufb", "vpshufb (%rcx,%rax,1),%zmm0,%zmm0", "vpshufb (%rcx,%rax,1),%zmm0,%zmm0", "a14: inner_hdr"),
                (0xA1C, "add", "add $0x40,%rax", "add $0x40,%rax", "a1c: step1"),
                (0xA20, "vpaddd", "vpaddd (%rcx,%rax,1),%zmm0,%zmm0", "vpaddd (%rcx,%rax,1),%zmm0,%zmm0", "a20: body2"),
                (0xA28, "add", "add $0x40,%rax", "add $0x40,%rax", "a28: step2"),
                (0xA2C, "cmp", "cmp $0x800,%rax", "cmp $0x800,%rax", "a2c: cmp_16x128"),
                (0xA30, "jne", "jne a14", "jne a14 <r11_11+0x14>", "a30: inner_be"),
                (0xA34, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "a34: hit_r11_twostep_store"),
                (0xA3C, "call", "call af0", "call af0 <sink>", "a3c: call_sink"),
                (0xA44, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "a44: hit_r11_twostep_reload"),
                (0xA4C, "dec", "dec %r15", "dec %r15", "a4c: outer_dec"),
                (0xA50, "jne", "jne a08", "jne a08 <r11_11+0x8>", "a50: outer_be"),
            ],
        ),
        (
            "r11_12_bytecount_cl_spill",
            [
                (0xB00, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "b00: fp"),
                (0xB08, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "b08: outer_hdr"),
                (0xB10, "mov", "mov $0x104,%ecx", "mov $0x104,%ecx", "b10: load_0x104"),
                (0xB18, "vpaddd", "vpaddd %zmm1,%zmm0,%zmm0", "vpaddd %zmm1,%zmm0,%zmm0", "b18: inner_hdr"),
                (0xB20, "dec", "dec %cl", "dec %cl", "b20: dec_cl"),
                (0xB24, "jne", "jne b18", "jne b18 <r11_12+0x18>", "b24: inner_be"),
                (0xB28, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "b28: hit_r11_bytecount_store"),
                (0xB30, "call", "call bf0", "call bf0 <sink>", "b30: call_sink"),
                (0xB38, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "b38: hit_r11_bytecount_reload"),
                (0xB40, "dec", "dec %r15", "dec %r15", "b40: outer_dec"),
                (0xB44, "jne", "jne b08", "jne b08 <r11_12+0x8>", "b44: outer_be"),
            ],
        ),
        (
            "r12_1_bytes256_div64_spill",
            [
                (0xC00, "cmp", "cmp $0x100,%r8d", "cmp $0x100,%r8d", "c00: guard_le256"),
                (0xC04, "ja", "ja c60", "ja c60 <r12_1+0x60>", "c04: exit_gt256"),
                (0xC08, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "c08: fp"),
                (0xC0C, "mov", "mov %r8d,%r12d", "mov %r8d,%r12d", "c0c: copy_bytes"),
                (0xC10, "shr", "shr $0x6,%r12d", "shr $0x6,%r12d", "c10: div64_le4"),
                (0xC14, "mov", "mov %r12d,%r14d", "mov %r12d,%r14d", "c14: copy_m"),
                (0xC18, "shl", "shl $0x6,%r14", "shl $0x6,%r14", "c18: scale_m"),
                (0xC1C, "add", "add %rcx,%r14", "add %rcx,%r14", "c1c: end_ptr"),
                (0xC20, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "c20: outer_hdr"),
                (0xC24, "mov", "mov %rcx,%rax", "mov %rcx,%rax", "c24: init_p"),
                (0xC28, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "c28: inner_hdr"),
                (0xC2C, "add", "add $0x40,%rax", "add $0x40,%rax", "c2c: step64"),
                (0xC30, "cmp", "cmp %rax,%r14", "cmp %rax,%r14", "c30: cmp_end"),
                (0xC34, "jne", "jne c28", "jne c28 <r12_1+0x28>", "c34: inner_be"),
                (0xC38, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "c38: hit_r12_bytes256_store"),
                (0xC40, "call", "call cf0", "call cf0 <sink>", "c40: call_sink"),
                (0xC48, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "c48: hit_r12_bytes256_reload"),
                (0xC50, "dec", "dec %r15", "dec %r15", "c50: outer_dec"),
                (0xC54, "jne", "jne c20", "jne c20 <r12_1+0x20>", "c54: outer_be"),
                (0xC60, "ret", "ret", "ret", "c60: ret"),
            ],
        ),
        (
            "r12_2_bytes1024_ceil64_spill",
            [
                (0xD00, "lea", "lea -0x1(%r8),%eax", "lea -0x1(%r8),%eax", "d00: bytes_m1"),
                (0xD04, "cmp", "cmp $0x3ff,%eax", "cmp $0x3ff,%eax", "d04: guard_1_to_1024"),
                (0xD08, "ja", "ja d68", "ja d68 <r12_2+0x68>", "d08: exit_oob"),
                (0xD0C, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "d0c: fp"),
                (0xD10, "lea", "lea 0x3f(%r8),%r12d", "lea 0x3f(%r8),%r12d", "d10: plus_63"),
                (0xD14, "shr", "shr $0x6,%r12d", "shr $0x6,%r12d", "d14: ceil_div64_le16"),
                (0xD18, "shl", "shl $0x6,%r12", "shl $0x6,%r12", "d18: scale_m"),
                (0xD1C, "lea", "lea (%rcx,%r12,1),%r14", "lea (%rcx,%r12,1),%r14", "d1c: end_ptr"),
                (0xD20, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "d20: outer_hdr"),
                (0xD24, "mov", "mov %rcx,%rax", "mov %rcx,%rax", "d24: init_p"),
                (0xD28, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "d28: inner_hdr"),
                (0xD2C, "add", "add $0x40,%rax", "add $0x40,%rax", "d2c: step64"),
                (0xD30, "cmp", "cmp %rax,%r14", "cmp %rax,%r14", "d30: cmp_end"),
                (0xD34, "jne", "jne d28", "jne d28 <r12_2+0x28>", "d34: inner_be"),
                (0xD38, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "d38: hit_r12_ceil1024_store"),
                (0xD40, "call", "call df0", "call df0 <sink>", "d40: call_sink"),
                (0xD48, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "d48: hit_r12_ceil1024_reload"),
                (0xD50, "dec", "dec %r15", "dec %r15", "d50: outer_dec"),
                (0xD54, "jne", "jne d20", "jne d20 <r12_2+0x20>", "d54: outer_be"),
                (0xD68, "ret", "ret", "ret", "d68: ret"),
            ],
        ),
        (
            "r12_3_bytes32_div2_and_span_spill",
            [
                (0xE00, "cmp", "cmp $0x20,%r8d", "cmp $0x20,%r8d", "e00: guard_le32"),
                (0xE04, "ja", "ja e60", "ja e60 <r12_3+0x60>", "e04: exit_gt32"),
                (0xE08, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "e08: fp"),
                (0xE0C, "and", "and $0xfffffffe,%r8d", "and $0xfffffffe,%r8d", "e0c: align2"),
                (0xE0E, "mov", "mov %rcx,%r13", "mov %rcx,%r13", "e0e: save_tbl"),
                (0xE10, "shl", "shl $0x5,%r8", "shl $0x5,%r8", "e10: scale32_le1024"),
                (0xE14, "lea", "lea (%r13,%r8,1),%r14", "lea (%r13,%r8,1),%r14", "e14: end_ptr_span1024"),
                (0xE18, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "e18: outer_hdr"),
                (0xE1C, "mov", "mov %r13,%rax", "mov %r13,%rax", "e1c: init_p"),
                (0xE20, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "e20: inner_hdr"),
                (0xE24, "add", "add $0x40,%rax", "add $0x40,%rax", "e24: step64"),
                (0xE28, "cmp", "cmp %rax,%r14", "cmp %rax,%r14", "e28: cmp_end"),
                (0xE2C, "jne", "jne e20", "jne e20 <r12_3+0x20>", "e2c: inner_be"),
                (0xE30, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "e30: hit_r12_div2_span_store"),
                (0xE38, "call", "call ef0", "call ef0 <sink>", "e38: call_sink"),
                (0xE40, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "e40: hit_r12_div2_span_reload"),
                (0xE48, "dec", "dec %r15", "dec %r15", "e48: outer_dec"),
                (0xE4C, "jne", "jne e18", "jne e18 <r12_3+0x18>", "e4c: outer_be"),
                (0xE60, "ret", "ret", "ret", "e60: ret"),
            ],
        ),
        (
            "r12_4_bytes2048_div64_long_clean",
            [
                (0xF00, "cmp", "cmp $0x800,%r8d", "cmp $0x800,%r8d", "f00: guard_le2048"),
                (0xF04, "ja", "ja f60", "ja f60 <r12_4+0x60>", "f04: exit_gt2048"),
                (0xF08, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "f08: fp"),
                (0xF0C, "mov", "mov %r8d,%r12d", "mov %r8d,%r12d", "f0c: copy_bytes"),
                (0xF0E, "mov", "mov %rcx,%r13", "mov %rcx,%r13", "f0e: save_tbl"),
                (0xF10, "shr", "shr $0x6,%r12d", "shr $0x6,%r12d", "f10: div64_le32_runtime"),
                (0xF14, "shl", "shl $0x6,%r12", "shl $0x6,%r12", "f14: scale_m"),
                (0xF18, "lea", "lea (%r13,%r12,1),%r14", "lea (%r13,%r12,1),%r14", "f18: end_ptr"),
                (0xF1C, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "f1c: outer_hdr"),
                (0xF20, "mov", "mov %r13,%rax", "mov %r13,%rax", "f20: init_p"),
                (0xF24, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "f24: inner_hdr"),
                (0xF28, "add", "add $0x40,%rax", "add $0x40,%rax", "f28: step64"),
                (0xF2C, "cmp", "cmp %rax,%r14", "cmp %rax,%r14", "f2c: cmp_end"),
                (0xF30, "jne", "jne f24", "jne f24 <r12_4+0x24>", "f30: inner_be"),
                (0xF34, "vmovdqa32", "vmovdqa32 %zmm1,-0x70(%rbp)", "vmovdqa32 %zmm1,-0x70(%rbp)", "f34: clean_r12_long_store"),
                (0xF3C, "call", "call ff0", "call ff0 <sink>", "f3c: call_sink"),
                (0xF44, "vmovdqa32", "vmovdqa32 -0x70(%rbp),%zmm1", "vmovdqa32 -0x70(%rbp),%zmm1", "f44: clean_r12_long_reload"),
                (0xF4C, "dec", "dec %r15", "dec %r15", "f4c: outer_dec"),
                (0xF50, "jne", "jne f1c", "jne f1c <r12_4+0x1c>", "f50: outer_be"),
                (0xF60, "ret", "ret", "ret", "f60: ret"),
            ],
        ),
        (
            "r13_1_clang_setb_wrapped_range_spill",
            [
                (0x1000, "mov", "mov %r8d,%ebx", "mov %r8d,%ebx", "1000: copy_bytes"),
                (0x1004, "mov", "mov %rcx,%r14", "mov %rcx,%r14", "1004: save_tbl"),
                (0x1008, "lea", "lea -0x401(%rbx),%eax", "lea -0x401(%rbx),%eax", "1008: sub_1025"),
                (0x100C, "cmp", "cmp $0xfffffc00,%eax", "cmp $0xfffffc00,%eax", "100c: cmp_neg1024"),
                (0x1010, "setb", "setb %al", "setb %al", "1010: setb_oob"),
                (0x1014, "test", "test %edx,%edx", "test %edx,%edx", "1014: test_n"),
                (0x1018, "sete", "sete %cl", "sete %cl", "1018: sete_n0"),
                (0x101C, "or", "or %al,%cl", "or %al,%cl", "101c: or_guard"),
                (0x1020, "jne", "jne 1080", "jne 1080 <r13_1+0x80>", "1020: exit_oob"),
                (0x1024, "add", "add $0x3f,%ebx", "add $0x3f,%ebx", "1024: plus_63"),
                (0x1028, "and", "and $0xffffffc0,%ebx", "and $0xffffffc0,%ebx", "1028: align_64"),
                (0x102C, "add", "add %r14,%rbx", "add %r14,%rbx", "102c: end_ptr"),
                (0x1030, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1030: outer_hdr"),
                (0x1034, "mov", "mov %r14,%rax", "mov %r14,%rax", "1034: init_p"),
                (0x1038, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "1038: inner_hdr"),
                (0x103C, "add", "add $0x200,%rax", "add $0x200,%rax", "103c: step512"),
                (0x1040, "cmp", "cmp %rbx,%rax", "cmp %rbx,%rax", "1040: cmp_end"),
                (0x1044, "jne", "jne 1038", "jne 1038 <r13_1+0x38>", "1044: inner_be"),
                (0x1048, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1048: hit_r13_setb_store"),
                (0x1050, "call", "call 10f0", "call 10f0 <sink>", "1050: call_sink"),
                (0x1058, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1058: hit_r13_setb_reload"),
                (0x1060, "dec", "dec %r15", "dec %r15", "1060: outer_dec"),
                (0x1064, "jne", "jne 1030", "jne 1030 <r13_1+0x30>", "1064: outer_be"),
                (0x1080, "ret", "ret", "ret", "1080: ret"),
            ],
        ),
        (
            "r13_2_clang_ptrrev_step_down_span_spill",
            [
                (0x1100, "cmp", "cmp $0x401,%r8d", "cmp $0x401,%r8d", "1100: guard_le1024"),
                (0x1104, "jae", "jae 1180", "jae 1180 <r13_2+0x80>", "1104: exit_gt1024"),
                (0x1108, "mov", "mov %rcx,%r14", "mov %rcx,%r14", "1108: save_tbl"),
                (0x110C, "and", "and $0xffffffc0,%r8d", "and $0xffffffc0,%r8d", "110c: align64"),
                (0x1110, "add", "add %r14,%r8", "add %r14,%r8", "1110: end_ptr"),
                (0x1114, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1114: outer_hdr"),
                (0x1118, "mov", "mov %r8,%rax", "mov %r8,%rax", "1118: init_p"),
                (0x111C, "add", "add $0xffffffffffffffc0,%rax", "add $0xffffffffffffffc0,%rax", "111c: peel_sub64"),
                (0x1120, "vpshufb", "vpshufb -0x40(%rax),%zmm0,%zmm0", "vpshufb -0x40(%rax),%zmm0,%zmm0", "1120: inner_hdr"),
                (0x1124, "add", "add $0xfffffffffffffe00,%rax", "add $0xfffffffffffffe00,%rax", "1124: step_neg512"),
                (0x1128, "cmp", "cmp %r14,%rax", "cmp %r14,%rax", "1128: cmp_tbl"),
                (0x112C, "jne", "jne 1120", "jne 1120 <r13_2+0x20>", "112c: inner_be"),
                (0x1130, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1130: hit_r13_ptrrev_store"),
                (0x1138, "call", "call 11f0", "call 11f0 <sink>", "1138: call_sink"),
                (0x1140, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1140: hit_r13_ptrrev_reload"),
                (0x1148, "dec", "dec %r15", "dec %r15", "1148: outer_dec"),
                (0x114C, "jne", "jne 1114", "jne 1114 <r13_2+0x14>", "114c: outer_be"),
                (0x1180, "ret", "ret", "ret", "1180: ret"),
            ],
        ),
        (
            "r13_3_clang_bytestep_lea_neg1_spill",
            [
                (0x1200, "cmp", "cmp $0x401,%r8d", "cmp $0x401,%r8d", "1200: guard_le1024"),
                (0x1204, "jae", "jae 1280", "jae 1280 <r13_3+0x80>", "1204: exit_gt1024"),
                (0x1208, "and", "and $0xffffffc0,%r8d", "and $0xffffffc0,%r8d", "1208: align64"),
                (0x120A, "je", "je 1280", "je 1280 <r13_3+0x80>", "120a: exit_zero"),
                (0x120C, "lea", "lea -0x1(%r8),%eax", "lea -0x1(%r8),%eax", "120c: sub1"),
                (0x1210, "shr", "shr $0x6,%eax", "shr $0x6,%eax", "1210: div64"),
                (0x1214, "inc", "inc %eax", "inc %eax", "1214: plus1"),
                (0x1218, "and", "and $0xfffffff8,%eax", "and $0xfffffff8,%eax", "1218: align8"),
                (0x121C, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "121c: outer_hdr"),
                (0x1220, "mov", "mov %eax,%ecx", "mov %eax,%ecx", "1220: init_cnt"),
                (0x1224, "vpshufb", "vpshufb (%rdx),%zmm0,%zmm0", "vpshufb (%rdx),%zmm0,%zmm0", "1224: inner_hdr"),
                (0x1228, "sub", "sub $0x8,%ecx", "sub $0x8,%ecx", "1228: step8"),
                (0x122C, "jne", "jne 1224", "jne 1224 <r13_3+0x24>", "122c: inner_be"),
                (0x1230, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1230: hit_r13_bytestep_store"),
                (0x1238, "call", "call 12f0", "call 12f0 <sink>", "1238: call_sink"),
                (0x1240, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1240: hit_r13_bytestep_reload"),
                (0x1248, "dec", "dec %r15", "dec %r15", "1248: outer_dec"),
                (0x124C, "jne", "jne 121c", "jne 121c <r13_3+0x1c>", "124c: outer_be"),
                (0x1280, "ret", "ret", "ret", "1280: ret"),
            ],
        ),
        (
            "r13_4_clang_u16_wrapped_range_spill",
            [
                (0x1300, "mov", "mov %r8d,%ebx", "mov %r8d,%ebx", "1300: copy_bytes"),
                (0x1304, "mov", "mov %rcx,%r14", "mov %rcx,%r14", "1304: save_tbl"),
                (0x1308, "lea", "lea -0x401(%rbx),%eax", "lea -0x401(%rbx),%eax", "1308: sub_1025"),
                (0x130C, "movzwl", "movzwl %ax,%eax", "movzwl %ax,%eax", "130c: mask_u16"),
                (0x1310, "cmp", "cmp $0xfc00,%eax", "cmp $0xfc00,%eax", "1310: cmp_fc00"),
                (0x1314, "setb", "setb %al", "setb %al", "1314: setb_oob"),
                (0x1318, "test", "test %edx,%edx", "test %edx,%edx", "1318: test_n"),
                (0x131C, "sete", "sete %cl", "sete %cl", "131c: sete_n0"),
                (0x1320, "or", "or %al,%cl", "or %al,%cl", "1320: or_guard"),
                (0x1324, "jne", "jne 1380", "jne 1380 <r13_4+0x80>", "1324: exit_oob"),
                (0x1328, "add", "add $0x3f,%ebx", "add $0x3f,%ebx", "1328: plus_63"),
                (0x132C, "and", "and $0xffc0,%ebx", "and $0xffc0,%ebx", "132c: align64_u16"),
                (0x1330, "add", "add %r14,%rbx", "add %r14,%rbx", "1330: end_ptr"),
                (0x1334, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1334: outer_hdr"),
                (0x1338, "mov", "mov %r14,%rax", "mov %r14,%rax", "1338: init_p"),
                (0x133C, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "133c: inner_hdr"),
                (0x1340, "add", "add $0x200,%rax", "add $0x200,%rax", "1340: step512"),
                (0x1344, "cmp", "cmp %rbx,%rax", "cmp %rbx,%rax", "1344: cmp_end"),
                (0x1348, "jne", "jne 133c", "jne 133c <r13_4+0x3c>", "1348: inner_be"),
                (0x134C, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "134c: hit_r13_u16_store"),
                (0x1354, "call", "call 13f0", "call 13f0 <sink>", "1354: call_sink"),
                (0x135C, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "135c: hit_r13_u16_reload"),
                (0x1364, "dec", "dec %r15", "dec %r15", "1364: outer_dec"),
                (0x1368, "jne", "jne 1334", "jne 1334 <r13_4+0x34>", "1368: outer_be"),
                (0x1380, "ret", "ret", "ret", "1380: ret"),
            ],
        ),
        (
            "r13_5_gcc_u16_shrw_spill",
            [
                (0x1400, "cmp", "cmp $0x400,%r8w", "cmp $0x400,%r8w", "1400: cmp_u16_1024"),
                (0x1404, "ja", "ja 1480", "ja 1480 <r13_5+0x80>", "1404: exit_oob"),
                (0x1408, "shr", "shr $0x6,%r8w", "shr $0x6,%r8w", "1408: shrw_6"),
                (0x140C, "movzwl", "movzwl %r8w,%r12d", "movzwl %r8w,%r12d", "140c: widen_u16"),
                (0x1410, "mov", "mov %rcx,%r14", "mov %rcx,%r14", "1410: save_tbl"),
                (0x1414, "shl", "shl $0x6,%r12", "shl $0x6,%r12", "1414: mul64"),
                (0x1418, "lea", "lea (%rcx,%r12,1),%rbx", "lea (%rcx,%r12,1),%rbx", "1418: end_ptr"),
                (0x1420, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1420: outer_hdr"),
                (0x1424, "mov", "mov %r14,%rax", "mov %r14,%rax", "1424: init_p"),
                (0x1428, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "1428: inner_hdr"),
                (0x142C, "add", "add $0x40,%rax", "add $0x40,%rax", "142c: step64"),
                (0x1430, "cmp", "cmp %rbx,%rax", "cmp %rbx,%rax", "1430: cmp_end"),
                (0x1434, "jne", "jne 1428", "jne 1428 <r13_5+0x28>", "1434: inner_be"),
                (0x1438, "vmovdqa64", "vmovdqa64 %zmm1,0x20(%rsp)", "vmovdqa64 %zmm1,0x20(%rsp)", "1438: hit_r13_shrw_store"),
                (0x1440, "call", "call 14f0", "call 14f0 <sink>", "1440: call_sink"),
                (0x1448, "vmovdqa64", "vmovdqa64 0x20(%rsp),%zmm1", "vmovdqa64 0x20(%rsp),%zmm1", "1448: hit_r13_shrw_reload"),
                (0x1450, "dec", "dec %r15", "dec %r15", "1450: outer_dec"),
                (0x1454, "jne", "jne 1420", "jne 1420 <r13_5+0x20>", "1454: outer_be"),
                (0x1480, "ret", "ret", "ret", "1480: ret"),
            ],
        ),
        (
            "r13_6_clang_u16_stack_reload_spill",
            [
                (0x1500, "push", "push %rbp", "push %rbp", "1500: push_rbp"),
                (0x1502, "mov", "mov %rsp,%rbp", "mov %rsp,%rbp", "1502: set_rbp"),
                (0x1506, "cmp", "cmp $0x400,%r8w", "cmp $0x400,%r8w", "1506: cmp_u16_1024"),
                (0x150A, "ja", "ja 1580", "ja 1580 <r13_6+0x80>", "150a: exit_oob"),
                (0x150E, "mov", "mov %r8w,-0x90(%rbp)", "mov %r8w,-0x90(%rbp)", "150e: spill_u16"),
                (0x1514, "movzwl", "movzwl -0x90(%rbp),%r13d", "movzwl -0x90(%rbp),%r13d", "1514: reload_u16"),
                (0x151A, "shr", "shr $0x6,%r13d", "shr $0x6,%r13d", "151a: div64"),
                (0x1520, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1520: outer_hdr"),
                (0x1524, "mov", "mov %r13d,%ecx", "mov %r13d,%ecx", "1524: init_cnt"),
                (0x1528, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "1528: inner_hdr"),
                (0x152C, "dec", "dec %ecx", "dec %ecx", "152c: dec_cnt"),
                (0x1530, "jne", "jne 1528", "jne 1528 <r13_6+0x28>", "1530: inner_be"),
                (0x1534, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1534: hit_r13_u16stk_store"),
                (0x153C, "call", "call 15f0", "call 15f0 <sink>", "153c: call_sink"),
                (0x1544, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1544: hit_r13_u16stk_reload"),
                (0x154C, "dec", "dec %r15", "dec %r15", "154c: outer_dec"),
                (0x1550, "jne", "jne 1520", "jne 1520 <r13_6+0x20>", "1550: outer_be"),
                (0x1580, "ret", "ret", "ret", "1580: ret"),
            ],
        ),
        (
            "r13_7_clang_u16_store_before_cmp_spill",
            [
                (0x1600, "sub", "sub $0x68,%rsp", "sub $0x68,%rsp", "1600: sub_rsp"),
                (0x1604, "mov", "mov %r8w,0x8(%rsp)", "mov %r8w,0x8(%rsp)", "1604: spill_u16_before_cmp"),
                (0x160A, "cmp", "cmp $0x20,%r8w", "cmp $0x20,%r8w", "160a: cmp_u16_32"),
                (0x160E, "ja", "ja 1680", "ja 1680 <r13_7+0x80>", "160e: exit_oob"),
                (0x1612, "movzwl", "movzwl 0x8(%rsp),%r13d", "movzwl 0x8(%rsp),%r13d", "1612: reload_u16"),
                (0x1618, "shr", "shr $0x1,%r13d", "shr $0x1,%r13d", "1618: div2"),
                (0x1620, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1620: outer_hdr"),
                (0x1624, "mov", "mov %r13d,%ecx", "mov %r13d,%ecx", "1624: init_cnt"),
                (0x1628, "vpshufb", "vpshufb (%rax),%zmm0,%zmm0", "vpshufb (%rax),%zmm0,%zmm0", "1628: inner_hdr"),
                (0x162C, "dec", "dec %ecx", "dec %ecx", "162c: dec_cnt"),
                (0x1630, "jne", "jne 1628", "jne 1628 <r13_7+0x28>", "1630: inner_be"),
                (0x1634, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1634: hit_r13_u16pre_store"),
                (0x163C, "call", "call 16f0", "call 16f0 <sink>", "163c: call_sink"),
                (0x1644, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1644: hit_r13_u16pre_reload"),
                (0x164C, "dec", "dec %r15", "dec %r15", "164c: outer_dec"),
                (0x1650, "jne", "jne 1620", "jne 1620 <r13_7+0x20>", "1650: outer_be"),
                (0x1680, "ret", "ret", "ret", "1680: ret"),
            ],
        ),
        (
            "r13_8_clang_u16_lea_mask_spill",
            [
                (0x1700, "lea", "lea -0x1(%r8),%eax", "lea -0x1(%r8),%eax", "1700: dec_u16"),
                (0x1704, "movzwl", "movzwl %ax,%eax", "movzwl %ax,%eax", "1704: mask_u16"),
                (0x1708, "cmp", "cmp $0x100,%eax", "cmp $0x100,%eax", "1708: cmp_256"),
                (0x170C, "setae", "setae %al", "setae %al", "170c: setae_oob"),
                (0x1710, "test", "test %edx,%edx", "test %edx,%edx", "1710: test_n"),
                (0x1714, "sete", "sete %cl", "sete %cl", "1714: sete_n0"),
                (0x1718, "or", "or %al,%cl", "or %al,%cl", "1718: or_guard"),
                (0x171C, "jne", "jne 1780", "jne 1780 <r13_8+0x80>", "171c: exit_oob"),
                (0x1720, "lea", "lea 0x3c(,%r8,4),%r12d", "lea 0x3c(,%r8,4),%r12d", "1720: scale_u16"),
                (0x1728, "and", "and $0xfc0,%r12d", "and $0xfc0,%r12d", "1728: mask_fc0"),
                (0x1730, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1730: outer_hdr"),
                (0x1734, "mov", "mov %r12d,%eax", "mov %r12d,%eax", "1734: init_b"),
                (0x1738, "vpshufb", "vpshufb (%rbx),%zmm0,%zmm0", "vpshufb (%rbx),%zmm0,%zmm0", "1738: inner_hdr"),
                (0x173C, "add", "add $0xffffffc0,%eax", "add $0xffffffc0,%eax", "173c: step_m64"),
                (0x1740, "jne", "jne 1738", "jne 1738 <r13_8+0x38>", "1740: inner_be"),
                (0x1744, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1744: hit_r13_u16lea_store"),
                (0x174C, "call", "call 17f0", "call 17f0 <sink>", "174c: call_sink"),
                (0x1754, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1754: hit_r13_u16lea_reload"),
                (0x175C, "dec", "dec %r15", "dec %r15", "175c: outer_dec"),
                (0x1760, "jne", "jne 1730", "jne 1730 <r13_8+0x30>", "1760: outer_be"),
                (0x1780, "ret", "ret", "ret", "1780: ret"),
            ],
        ),
        (
            "r13_9_clang_u16_direct_cmpw_inc_spill",
            [
                (0x1800, "lea", "lea -0x21(%r8),%eax", "lea -0x21(%r8),%eax", "1800: sub_33"),
                (0x1804, "cmp", "cmp $0xffe0,%ax", "cmp $0xffe0,%ax", "1804: cmp_ffe0_u16"),
                (0x1808, "setb", "setb %al", "setb %al", "1808: setb_oob"),
                (0x180C, "test", "test %edx,%edx", "test %edx,%edx", "180c: test_n"),
                (0x1810, "sete", "sete %cl", "sete %cl", "1810: sete_n0"),
                (0x1814, "or", "or %al,%cl", "or %al,%cl", "1814: or_guard"),
                (0x1818, "jne", "jne 1880", "jne 1880 <r13_9+0x80>", "1818: exit_oob"),
                (0x181C, "inc", "inc %r8d", "inc %r8d", "181c: inc_u16"),
                (0x1820, "movzwl", "movzwl %r8w,%r12d", "movzwl %r8w,%r12d", "1820: widen_u16"),
                (0x1824, "shr", "shr $0x1,%r12d", "shr $0x1,%r12d", "1824: div2"),
                (0x1828, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1828: outer_hdr"),
                (0x182C, "mov", "mov %r12d,%eax", "mov %r12d,%eax", "182c: init_cnt"),
                (0x1830, "vpshufb", "vpshufb (%rbx),%zmm0,%zmm0", "vpshufb (%rbx),%zmm0,%zmm0", "1830: inner_hdr"),
                (0x1834, "dec", "dec %eax", "dec %eax", "1834: dec_cnt"),
                (0x1838, "jne", "jne 1830", "jne 1830 <r13_9+0x30>", "1838: inner_be"),
                (0x183C, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "183c: hit_r13_cmpw_inc_store"),
                (0x1844, "call", "call 18f0", "call 18f0 <sink>", "1844: call_sink"),
                (0x184C, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "184c: hit_r13_cmpw_inc_reload"),
                (0x1854, "dec", "dec %r15", "dec %r15", "1854: outer_dec"),
                (0x1858, "jne", "jne 1828", "jne 1828 <r13_9+0x28>", "1858: outer_be"),
                (0x1880, "ret", "ret", "ret", "1880: ret"),
            ],
        ),
        (
            "r13_10_clang_u16_shl_add_widened_spill",
            [
                (0x1900, "lea", "lea -0x21(%r8),%eax", "lea -0x21(%r8),%eax", "1900: sub_33"),
                (0x1904, "cmp", "cmp $0xffe0,%ax", "cmp $0xffe0,%ax", "1904: cmp_ffe0_u16"),
                (0x1908, "jb", "jb 1980", "jb 1980 <r13_10+0x80>", "1908: exit_oob"),
                (0x190C, "shl", "shl $0x5,%r8d", "shl $0x5,%r8d", "190c: shl5_u16"),
                (0x1910, "add", "add $0x20,%r8d", "add $0x20,%r8d", "1910: add32_widened"),
                (0x1914, "and", "and $0x1ffc0,%r8d", "and $0x1ffc0,%r8d", "1914: mask_64"),
                (0x191C, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "191c: outer_hdr"),
                (0x1920, "mov", "mov %r8d,%eax", "mov %r8d,%eax", "1920: init_b"),
                (0x1924, "vpshufb", "vpshufb (%rbx),%zmm0,%zmm0", "vpshufb (%rbx),%zmm0,%zmm0", "1924: inner_hdr"),
                (0x1928, "add", "add $0xffffffc0,%eax", "add $0xffffffc0,%eax", "1928: step_m64"),
                (0x192C, "jne", "jne 1924", "jne 1924 <r13_10+0x24>", "192c: inner_be"),
                (0x1930, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1930: hit_r13_shladd_store"),
                (0x1938, "call", "call 19f0", "call 19f0 <sink>", "1938: call_sink"),
                (0x1940, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1940: hit_r13_shladd_reload"),
                (0x1948, "dec", "dec %r15", "dec %r15", "1948: outer_dec"),
                (0x194C, "jne", "jne 191c", "jne 191c <r13_10+0x1c>", "194c: outer_be"),
                (0x1980, "ret", "ret", "ret", "1980: ret"),
            ],
        ),
        (
            "r13_11_clean_underflow_gcc_ctrl",
            [
                (0x1A00, "lea", "lea -0x1(%r8),%eax", "lea -0x1(%r8),%eax", "1a00: sub1"),
                (0x1A04, "cmp", "cmp $0x1f,%ax", "cmp $0x1f,%ax", "1a04: cmp_le32"),
                (0x1A08, "ja", "ja 1a80", "ja 1a80 <r13_11+0x80>", "1a08: exit_oob"),
                (0x1A0C, "movzwl", "movzwl %r8w,%r15d", "movzwl %r8w,%r15d", "1a0c: widen"),
                (0x1A10, "lea", "lea -0x20(%r15),%r14d", "lea -0x20(%r15),%r14d", "1a10: underflow_sub32"),
                (0x1A14, "and", "and $0xfff,%r14d", "and $0xfff,%r14d", "1a14: mask_4095"),
                (0x1A1C, "cmp", "cmp $0x400,%r14d", "cmp $0x400,%r14d", "1a1c: guard_ge1024"),
                (0x1A20, "jb", "jb 1a80", "jb 1a80 <r13_11+0x80>", "1a20: exit_lt1024"),
                (0x1A24, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1a24: outer_hdr"),
                (0x1A28, "mov", "mov %r14d,%eax", "mov %r14d,%eax", "1a28: init_cnt"),
                (0x1A2C, "vpshufb", "vpshufb (%rbx),%zmm0,%zmm0", "vpshufb (%rbx),%zmm0,%zmm0", "1a2c: inner_hdr"),
                (0x1A30, "dec", "dec %eax", "dec %eax", "1a30: dec_cnt"),
                (0x1A34, "jne", "jne 1a2c", "jne 1a2c <r13_11+0x2c>", "1a34: inner_be"),
                (0x1A38, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1a38: clean_underflow_gcc_store"),
                (0x1A40, "call", "call 1af0", "call 1af0 <sink>", "1a40: call_sink"),
                (0x1A48, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1a48: clean_underflow_gcc_reload"),
                (0x1A50, "dec", "dec %r13", "dec %r13", "1a50: outer_dec"),
                (0x1A54, "jne", "jne 1a24", "jne 1a24 <r13_11+0x24>", "1a54: outer_be"),
                (0x1A80, "ret", "ret", "ret", "1a80: ret"),
            ],
        ),
        (
            "r13_12_clean_underflow_clang_u16_ctrl",
            [
                (0x1B00, "lea", "lea -0x21(%r8),%eax", "lea -0x21(%r8),%eax", "1b00: sub33"),
                (0x1B04, "cmp", "cmp $0xffe0,%ax", "cmp $0xffe0,%ax", "1b04: cmp_ffe0"),
                (0x1B08, "jb", "jb 1b80", "jb 1b80 <r13_12+0x80>", "1b08: exit_oob"),
                (0x1B0C, "add", "add $-0x20,%r8d", "add $-0x20,%r8d", "1b0c: underflow_u16_sub32"),
                (0x1B10, "movzwl", "movzwl %r8w,%r14d", "movzwl %r8w,%r14d", "1b10: widen_u16"),
                (0x1B14, "cmp", "cmp $0x11,%r14d", "cmp $0x11,%r14d", "1b14: guard_ge17"),
                (0x1B18, "jb", "jb 1b80", "jb 1b80 <r13_12+0x80>", "1b18: exit_lt17"),
                (0x1B1C, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1b1c: outer_hdr"),
                (0x1B20, "mov", "mov %r14d,%eax", "mov %r14d,%eax", "1b20: init_cnt"),
                (0x1B24, "vpshufb", "vpshufb (%rbx),%zmm0,%zmm0", "vpshufb (%rbx),%zmm0,%zmm0", "1b24: inner_hdr"),
                (0x1B28, "dec", "dec %eax", "dec %eax", "1b28: dec_cnt"),
                (0x1B2C, "jne", "jne 1b24", "jne 1b24 <r13_12+0x24>", "1b2c: inner_be"),
                (0x1B30, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1b30: clean_underflow_clang_store"),
                (0x1B38, "call", "call 1bf0", "call 1bf0 <sink>", "1b38: call_sink"),
                (0x1B40, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1b40: clean_underflow_clang_reload"),
                (0x1B48, "dec", "dec %r13", "dec %r13", "1b48: outer_dec"),
                (0x1B4C, "jne", "jne 1b1c", "jne 1b1c <r13_12+0x1c>", "1b4c: outer_be"),
                (0x1B80, "ret", "ret", "ret", "1b80: ret"),
            ],
        ),
        (
            "r13_13_clang_o2_speculative_lea_before_test_spill",
            [
                (0x1C00, "sub", "sub $0x68,%rsp", "sub $0x68,%rsp", "1c00: sub_rsp"),
                (0x1C04, "mov", "mov %r8d,%ebx", "mov %r8d,%ebx", "1c04: copy_bytes"),
                (0x1C08, "cmp", "cmp $0x400,%ebx", "cmp $0x400,%ebx", "1c08: guard_le1024"),
                (0x1C0E, "ja", "ja 1c90", "ja 1c90 <r13_13+0x90>", "1c0e: exit_gt1024"),
                (0x1C12, "and", "and $0x7c0,%ebx", "and $0x7c0,%ebx", "1c12: align64"),
                (0x1C18, "lea", "lea -0x1(%rbx),%rax", "lea -0x1(%rbx),%rax", "1c18: spec_sub1"),
                (0x1C1C, "shr", "shr $0x6,%rax", "shr $0x6,%rax", "1c1c: div64"),
                (0x1C20, "inc", "inc %rax", "inc %rax", "1c20: plus1"),
                (0x1C24, "and", "and $0xfffffffffffffffc,%rax", "and $0xfffffffffffffffc,%rax", "1c24: align4"),
                (0x1C28, "mov", "mov %rax,(%rsp)", "mov %rax,(%rsp)", "1c28: spill_cnt"),
                (0x1C30, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1c30: outer_hdr"),
                (0x1C36, "test", "test %ebx,%ebx", "test %ebx,%ebx", "1c36: test_nz_late"),
                (0x1C38, "je", "je 1c54", "je 1c54 <r13_13+0x54>", "1c38: skip_zero"),
                (0x1C3C, "mov", "mov (%rsp),%rcx", "mov (%rsp),%rcx", "1c3c: reload_cnt"),
                (0x1C40, "vpshufb", "vpshufb (%rdx),%zmm0,%zmm0", "vpshufb (%rdx),%zmm0,%zmm0", "1c40: inner_hdr"),
                (0x1C46, "add", "add $0xfffffffffffffffc,%rcx", "add $0xfffffffffffffffc,%rcx", "1c46: step_m4"),
                (0x1C4C, "jne", "jne 1c40", "jne 1c40 <r13_13+0x40>", "1c4c: inner_be"),
                (0x1C54, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1c54: hit_r13_speclea_store"),
                (0x1C5C, "call", "call 1cf0", "call 1cf0 <sink>", "1c5c: call_sink"),
                (0x1C64, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1c64: hit_r13_speclea_reload"),
                (0x1C6C, "dec", "dec %r15", "dec %r15", "1c6c: outer_dec"),
                (0x1C70, "jne", "jne 1c30", "jne 1c30 <r13_13+0x30>", "1c70: outer_be"),
                (0x1C90, "ret", "ret", "ret", "1c90: ret"),
            ],
        ),
        (
            "r13_14_clang_o3_andw_nz_movzwl_dec_spill",
            [
                (0x1D00, "cmp", "cmp $0x20,%r8w", "cmp $0x20,%r8w", "1d00: cmp_u16_32"),
                (0x1D06, "ja", "ja 1d90", "ja 1d90 <r13_14+0x90>", "1d06: exit_gt32"),
                (0x1D0A, "shl", "shl $0x5,%r8d", "shl $0x5,%r8d", "1d0a: shl5"),
                (0x1D0E, "and", "and $0x7c0,%r8w", "and $0x7c0,%r8w", "1d0e: andw_7c0"),
                (0x1D14, "je", "je 1d90", "je 1d90 <r13_14+0x90>", "1d14: exit_zero"),
                (0x1D18, "movzwl", "movzwl %r8w,%eax", "movzwl %r8w,%eax", "1d18: widen_u16"),
                (0x1D1C, "dec", "dec %rax", "dec %rax", "1d1c: dec_rax"),
                (0x1D20, "shr", "shr $0x6,%rax", "shr $0x6,%rax", "1d20: div64"),
                (0x1D24, "inc", "inc %rax", "inc %rax", "1d24: plus1"),
                (0x1D28, "and", "and $0xfffffffffffffffc,%rax", "and $0xfffffffffffffffc,%rax", "1d28: align4"),
                (0x1D30, "vpaddd", "vpaddd (%rsi),%zmm2,%zmm1", "vpaddd (%rsi),%zmm2,%zmm1", "1d30: outer_hdr"),
                (0x1D36, "mov", "mov %rax,%rcx", "mov %rax,%rcx", "1d36: init_cnt"),
                (0x1D3A, "vpshufb", "vpshufb (%rdx),%zmm0,%zmm0", "vpshufb (%rdx),%zmm0,%zmm0", "1d3a: inner_hdr"),
                (0x1D40, "add", "add $0xfffffffffffffffc,%rcx", "add $0xfffffffffffffffc,%rcx", "1d40: step_m4"),
                (0x1D46, "jne", "jne 1d3a", "jne 1d3a <r13_14+0x3a>", "1d46: inner_be"),
                (0x1D4C, "vmovdqu64", "vmovdqu64 %zmm1,0x20(%rsp)", "vmovdqu64 %zmm1,0x20(%rsp)", "1d4c: hit_r13_andw_store"),
                (0x1D54, "call", "call 1df0", "call 1df0 <sink>", "1d54: call_sink"),
                (0x1D5C, "vmovdqu64", "vmovdqu64 0x20(%rsp),%zmm1", "vmovdqu64 0x20(%rsp),%zmm1", "1d5c: hit_r13_andw_reload"),
                (0x1D64, "dec", "dec %r15", "dec %r15", "1d64: outer_dec"),
                (0x1D68, "jne", "jne 1d30", "jne 1d30 <r13_14+0x30>", "1d68: outer_be"),
                (0x1D90, "ret", "ret", "ret", "1d90: ret"),
            ],
        ),
    ]
    x86_r11_hits = scan_avx512_hot_loop_zmm_spills(x86_r11_adv_fixture)
    expected_x86_r11 = [
        "hit_r11_sep4_store",
        "hit_r11_sep4_reload",
        "hit_r11_after16_store",
        "hit_r11_after16_reload",
        "hit_r11_rev8_store",
        "hit_r11_rev8_reload",
        "hit_r11_sliding4_store",
        "hit_r11_sliding4_reload",
        "hit_r11_uncertain_store",
        "hit_r11_uncertain_reload",
        "hit_r11_irred_store",
        "hit_r11_irred_reload",
        "hit_r11_guard4_store",
        "hit_r11_guard4_reload",
        "hit_r11_nibble_store",
        "hit_r11_nibble_reload",
        "hit_r11_twostep_store",
        "hit_r11_twostep_reload",
        "hit_r11_bytecount_store",
        "hit_r11_bytecount_reload",
        "hit_r12_bytes256_store",
        "hit_r12_bytes256_reload",
        "hit_r12_ceil1024_store",
        "hit_r12_ceil1024_reload",
        "hit_r12_div2_span_store",
        "hit_r12_div2_span_reload",
        "hit_r13_setb_store",
        "hit_r13_setb_reload",
        "hit_r13_ptrrev_store",
        "hit_r13_ptrrev_reload",
        "hit_r13_bytestep_store",
        "hit_r13_bytestep_reload",
        "hit_r13_u16_store",
        "hit_r13_u16_reload",
        "hit_r13_shrw_store",
        "hit_r13_shrw_reload",
        "hit_r13_u16stk_store",
        "hit_r13_u16stk_reload",
        "hit_r13_u16pre_store",
        "hit_r13_u16pre_reload",
        "hit_r13_u16lea_store",
        "hit_r13_u16lea_reload",
        "hit_r13_cmpw_inc_store",
        "hit_r13_cmpw_inc_reload",
        "hit_r13_shladd_store",
        "hit_r13_shladd_reload",
        "hit_r13_speclea_store",
        "hit_r13_speclea_reload",
        "hit_r13_andw_store",
        "hit_r13_andw_reload",
    ]
    if [h[1].split(": ")[1] for h in x86_r11_hits] != expected_x86_r11:
        failures.append(f"Expected exact {expected_x86_r11} on R11 fail-closed & diff64/32 probes, got {x86_r11_hits}")

    for ok_mach_m, ok_mach_ops in (
        ("pmull.8h", "v0, v1, v2"),
        ("pmull2.8h", "v0, v1, v2"),
        ("pmull.8b", "v3, v4, v5"),
        ("pmull2.16b", "v6, v7, v8"),
        ("fadd.4s", "v0, v1, v2"),
        ("fmul.2d", "v0, v1, v2"),
    ):
        rsn_m = check_arm64_neon_instruction(ok_mach_m, ok_mach_ops)
        if rsn_m is not None:
            failures.append(f"S3-P0-02 Apple Mach-O legal NEON '{ok_mach_m} {ok_mach_ops}' rejected: {rsn_m}")
    for bad_mach_m, bad_mach_ops in (
        ("fadd.8h", "v0, v1, v2"),
        ("fadd.4h", "v0, v1, v2"),
        ("fmul.8h", "v3, v4, v5"),
        ("scvtf.8h", "v0, v1"),
        ("fcvtzs.4h", "v0, v1"),
        ("pmull.1q", "v0, v1, v2"),
        ("pmull2.1q", "v0, v1, v2"),
        ("pmull.1d", "v0, v1, v2"),
        ("pmull2.2d", "v0, v1, v2"),
    ):
        if check_arm64_neon_instruction(bad_mach_m, bad_mach_ops) is None:
            failures.append(f"S3-P0-02 Apple Mach-O illegal '{bad_mach_m} {bad_mach_ops}' unexpectedly accepted")

    s3_p0_03_fixture = [
        (
            "outer_spill_ordered_jb_1trip",
            [
                (0x100, "mov", "mov $0x40,%ecx", "mov $0x40,%ecx", "100: outer_init"),
                (0x108, "vmovdqa64", "vmovdqa64 %zmm1,0x40(%rsp)", "vmovdqa64 %zmm1,0x40(%rsp)", "108: hit_jb1_store"),
                (0x110, "mov", "mov $0x8,%eax", "mov $0x8,%eax", "110: inner_init_8"),
                (0x118, "vpxord", "vpxord %zmm2,%zmm3,%zmm4", "vpxord %zmm2,%zmm3,%zmm4", "118: inner_vec"),
                (0x120, "inc", "inc %eax", "inc %eax", "120: inc_eax"),
                (0x124, "cmp", "cmp $0x4,%eax", "cmp $0x4,%eax", "124: cmp_4"),
                (0x128, "jb", "jb 118", "jb 118 <outer_spill_ordered_jb_1trip+0x18>", "128: jb_1trip"),
                (0x130, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm1", "vmovdqa64 0x40(%rsp),%zmm1", "130: hit_jb1_reload"),
                (0x138, "dec", "dec %ecx", "dec %ecx", "138: outer_dec"),
                (0x13C, "jne", "jne 108", "jne 108 <outer_spill_ordered_jb_1trip+0x8>", "13c: outer_be"),
                (0x140, "ret", "ret", "ret", "140: ret"),
            ],
        ),
        (
            "outer_spill_mem_bound_4trip",
            [
                (0x200, "mov", "mov $0x40,%ecx", "mov $0x40,%ecx", "200: outer_init"),
                (0x208, "vmovdqa64", "vmovdqa64 %zmm1,0x40(%rsp)", "vmovdqa64 %zmm1,0x40(%rsp)", "208: hit_mem_store"),
                (0x210, "xor", "xor %eax,%eax", "xor %eax,%eax", "210: inner_init_0"),
                (0x218, "vpxord", "vpxord %zmm2,%zmm3,%zmm4", "vpxord %zmm2,%zmm3,%zmm4", "218: inner_vec"),
                (0x220, "inc", "inc %eax", "inc %eax", "220: inc_eax"),
                (0x224, "cmp", "cmp 0x10(%rdi),%eax", "cmp 0x10(%rdi),%eax", "224: cmp_mem"),
                (0x228, "jb", "jb 218", "jb 218 <outer_spill_mem_bound_4trip+0x18>", "228: jb_mem"),
                (0x230, "vmovdqa64", "vmovdqa64 0x40(%rsp),%zmm1", "vmovdqa64 0x40(%rsp),%zmm1", "230: hit_mem_reload"),
                (0x238, "dec", "dec %ecx", "dec %ecx", "238: outer_dec"),
                (0x23C, "jne", "jne 208", "jne 208 <outer_spill_mem_bound_4trip+0x8>", "23c: outer_be"),
                (0x240, "ret", "ret", "ret", "240: ret"),
            ],
        ),
    ]
    s3_p0_03_hits = [h[1].split(": ")[1] for h in scan_avx512_hot_loop_zmm_spills(s3_p0_03_fixture)]
    expected_p0_03 = ["hit_jb1_store", "hit_jb1_reload", "hit_mem_store", "hit_mem_reload"]
    if s3_p0_03_hits != expected_p0_03:
        failures.append(f"S3-P0-03 expected {expected_p0_03}, got {s3_p0_03_hits}")

    arm_madd_elf_fixture = [
        (
            "neon_madd_spill",
            [
                (0x00, "mov", "x9, sp", "x9, sp", "0: mov x9, sp"),
                (0x04, "mov", "x10, #0x2", "x10, #0x2", "4: mov x10, #2"),
                (0x08, "mov", "x11, #0x8", "x11, #0x8", "8: mov x11, #8"),
                (0x0C, "madd", "x8, x10, x11, x9", "x8, x10, x11, x9", "c: madd x8, x10, x11, x9"),
                (0x10, "eor", "v0.16b, v1.16b, v2.16b", "v0.16b, v1.16b, v2.16b", "10: loop_hdr"),
                (0x14, "str", "q3, [x8]", "q3, [x8]", "14: hit_madd_str"),
                (0x18, "ldr", "q4, [x8]", "q4, [x8]", "18: hit_madd_ldr"),
                (0x1C, "subs", "x0, x0, #0x1", "x0, x0, #0x1", "1c: subs"),
                (0x20, "b.ne", "10", "10 <neon_madd_spill+0x10>", "20: backedge"),
                (0x24, "ret", "", "", "24: ret"),
            ],
        )
    ]
    arm_madd_hits = scan_arm64_hot_loop_q_spills(arm_madd_elf_fixture)
    if len(arm_madd_hits) != 2:
        failures.append(f"S3-P0-04 ELF madd Q-spill expected 2 hits, got {arm_madd_hits}")

    mach_madd_dis = (
        "probe.o:\n"
        "(__TEXT,__text) section\n"
        "_neon_mach_madd:\n"
        "0000000000000000\tmov\tx9, sp\n"
        "0000000000000004\tmov\tx10, #2\n"
        "0000000000000008\tmov\tx11, #8\n"
        "000000000000000c\tmadd\tx8, x10, x11, x9\n"
        "Lloop0:\n"
        "0000000000000010\tpmull.8h\tv0, v1, v2\n"
        "0000000000000014\tstr\tq3, [x8]\n"
        "0000000000000018\tldr\tq4, [x8]\n"
        "000000000000001c\tsubs\tx0, x0, #1\n"
        "0000000000000020\tb.ne\tLloop0\n"
        "0000000000000024\tret\n"
    )
    mach_madd_errs: List[str] = []
    audit_mach_arm64_disassembly("probe.o", mach_madd_dis, "NEON", mach_madd_errs)
    if len(mach_madd_errs) != 2 or not all("hot-loop Q-register stack spill in _neon_mach_madd" in e for e in mach_madd_errs):
        failures.append(f"S3-P0-04 Mach-O madd Q-spill expected 2 _neon_mach_madd hits, got {mach_madd_errs}")

    # ARM64 baseline/NEON dc/sys/sysreg hardening + Mach-O non-code __TEXT section filtering + LLVM-18 EVEX disp8 guard.
    for bad_arm_m, bad_arm_ops in (
        ("dc", "cvap, x0"),
        ("dc", "cvadp, x0"),
        ("dc", "gva, x0"),
        ("dc", "gzva, x0"),
        ("sys", "#3, c7, c12, #1, x0"),
        ("sysl", "x0, #3, c7, c12, #1"),
        ("mrs", "x0, s3_3_c2_c4_0"),
        ("mrs", "x0, zcr_el1"),
    ):
        if check_arm64_neon_instruction(bad_arm_m, bad_arm_ops) is None:
            failures.append(f"Expected {bad_arm_m} {bad_arm_ops} to be rejected in portable NEON TU")
    if check_arm64_neon_instruction("dc", "civac, x0") is not None:
        failures.append("Expected ARMv8.0-A dc civac, x0 to remain allowed in portable NEON TU")

    mach_multisec_dis = (
        "/tmp/liblynx.dylib:\tfile format mach-o arm64\n"
        "Disassembly of section __TEXT,__text:\n"
        "_ok_fn:\n"
        "0000000000000000\teor\tv0.16b, v1.16b, v2.16b\n"
        "0000000000000004\tret\n"
        "Disassembly of section __TEXT,__unwind_info:\n"
        "0000000000000100\tudf\t#0x1\n"
    )
    mach_ms_errs: List[str] = []
    ms_cnt, ms_bad = audit_mach_arm64_disassembly("multisec.dylib", mach_multisec_dis, "NEON", mach_ms_errs)
    if ms_cnt != 2 or ms_bad != 0 or mach_ms_errs:
        failures.append(f"Mach-O multi-section filter expected (2, 0, []), got ({ms_cnt}, {ms_bad}, {mach_ms_errs})")

    if not is_llvm18_evex_gfni_bcast_disp8_bug(
        [0x62, 0x73, 0xA5, 0x58, 0xCE, 0x53, 0xA8, 0x00],
        "vgf2p8affineqb",
        "vgf2p8affineqb $0x0,-0x2c0(%rbx){1to8},%zmm11,%zmm10",
    ):
        failures.append("Expected LLVM-18 EVEX disp8 {1to8} vgf2p8affineqb bug byte sequence to be flagged")
    if is_llvm18_evex_gfni_bcast_disp8_bug(
        [0x62, 0xF3, 0xFD, 0x58, 0xCE, 0x87, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00],
        "vgf2p8affineqb",
        "vgf2p8affineqb $0x0,0x8(%rdi){1to8},%zmm0,%zmm0",
    ):
        failures.append("Expected disp32 {1to8} vgf2p8affineqb byte sequence NOT to be flagged")

    if failures:
        print(f"FAIL: audit_isa.py --self-test encountered {len(failures)} failure(s):", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print(
        "PASS: audit_isa.py --self-test clean (all 7 ISA tiers, strict 0-SIMD BASELINE/SCALAR, "
        "AVX-512CD/ER/PF/4FMAPS/4VNNIW/FP16-suffixes/AMD-XOP/AMX-tilecfg/emms, stepwise nested clone tiers, "
        "readelf --dyn-syms/-V LYNX_2.0 checks, and config consistency verified)."
    )
    return 0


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
    if build_dir_arg is None and (args.wasm_obj or args.wasm_baseline_obj or args.wasm_module or args.wasm_scalar_module) and not (
        args.arm64_obj or args.config or args.hooks_off or args.require_shared or args.check_linked_elfs
    ):
        problems: List[str] = []
        tot_insns = 0
        for wo in args.wasm_obj:
            tot_insns += audit_wasm_tu_object(wo, wo.name, "WASM_SIMD128", problems, args.verbose, allow_relaxed=args.allow_wasm_relaxed_simd)[0]
        for wb in args.wasm_baseline_obj:
            tot_insns += audit_wasm_tu_object(wb, wb.name, "BASELINE", problems, args.verbose, allow_relaxed=False)[0]
        for wm in args.wasm_module:
            tot_insns += audit_wasm_linked_module(wm, True, EXPECTED_C_EXPORTS, problems, args.verbose, allow_relaxed=args.allow_wasm_relaxed_simd)[0]
        for wsm in args.wasm_scalar_module:
            tot_insns += audit_wasm_linked_module(wsm, False, EXPECTED_C_EXPORTS, problems, args.verbose, allow_relaxed=False)[0]
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        print(f"PASS: Lynx WASM standalone ISA audit clean ({tot_insns:,} WASM insns scanned)")
        return 0
    if build_dir_arg is None and args.arm64_obj and not (
        args.config or args.hooks_off or args.require_shared or args.check_linked_elfs
    ):
        for tool in ("readelf", "nm", "ar"):
            if resolve_binutil(tool) is None:
                print(f"ERROR: required binutils tool '{tool}' not found on PATH", file=sys.stderr)
                return 2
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

    cache_txt = (build_dir / 'CMakeCache.txt').read_text(encoding='utf-8', errors='replace') if (build_dir / 'CMakeCache.txt').is_file() else ''
    manifest_inc_wasm = ('wasm32' in cache_txt) or any(p.read_bytes()[:4] == b'\x00asm' for p in list(build_dir.rglob('*.o'))[:1] + list(build_dir.rglob('*.obj'))[:1] if p.is_file())
    manifest = parse_tu_manifest(source_dir, include_wasm=manifest_inc_wasm)
    disabled_arm_tiers = parse_cmake_optional_arm_tiers(build_dir)
    expected_baseline = sorted(k for k, v in manifest.items() if v == "BASELINE")
    expected_scalar = sorted(k for k, v in manifest.items() if v == "SCALAR")
    expected_x86_simd = sorted(
        k for k, v in manifest.items()
        if v not in ARM_SIMD_TIERS | WASM_SIMD_TIERS | {"BASELINE", "SCALAR"} and v not in disabled_arm_tiers
    )
    expected_arm64_simd = sorted(
        k for k, v in manifest.items() if v in ARM_SIMD_TIERS and v not in disabled_arm_tiers
    )
    wasm_simd_enabled = parse_cmake_wasm_simd128_enabled(build_dir)
    wasm_relaxed_enabled = args.allow_wasm_relaxed_simd or parse_cmake_wasm_relaxed_enabled(build_dir)
    expected_wasm_simd = (
        sorted(k for k, v in manifest.items() if v in WASM_SIMD_TIERS)
        if wasm_simd_enabled
        else []
    )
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

    first_obj = next((o for _r, ol in objs_by_target.values() for o in ol), None)
    first_hdr = first_obj.read_bytes()[:8] if (first_obj is not None and first_obj.is_file()) else b""
    if is_fat_macho(first_hdr):
        print(f"ERROR: universal/fat Mach-O object unsupported (build thin arm64 slice): {first_obj}", file=sys.stderr)
        return 2
    is_mach_build = is_mach_arm64(first_hdr)
    is_wasm_build = first_hdr.startswith(b"\x00asm")
    if first_obj is not None and not is_mach_build and not is_wasm_build and not first_hdr.startswith(b"\x7fELF"):
        print(f"ERROR: expected x86-64/AArch64 ELF, thin arm64 Mach-O, or wasm32 object: {first_obj}", file=sys.stderr)
        return 2
    if is_wasm_build:
        for tool in ("objdump", "nm", "ar"):
            if resolve_llvm_binutil(tool) is None:
                print(f"ERROR: required LLVM WASM tool 'llvm-{tool}' not found on PATH", file=sys.stderr)
                return 2
    else:
        req_tools = ("xcrun", "otool", "nm", "ar") if is_mach_build else ("readelf", "nm", "ar")
        for tool in req_tools:
            if (shutil.which(tool) if is_mach_build else resolve_binutil(tool)) is None:
                print(f"ERROR: required binutils tool '{tool}' not found on PATH", file=sys.stderr)
                return 2
    is_arm64_build = (not is_wasm_build) and (is_mach_build or (first_obj is not None and detect_elf_machine(first_obj) == 183))
    mach_symbols: Dict[str, str] = {}
    if not is_arm64_build and not is_wasm_build and shutil.which("objdump") is None:
        print("ERROR: required binutils tool 'objdump' not found on PATH", file=sys.stderr)
        return 2
    if is_wasm_build and wasm_simd_enabled and len(expected_wasm_simd) < 4:
        print(f"ERROR: expected >=4 WASM_SIMD128 TUs in CMake manifest, parsed {len(expected_wasm_simd)}", file=sys.stderr)
        return 2
    if is_arm64_build and len(expected_arm64_simd) < 1:
        print(
            f"ERROR: expected >=1 ARM64 NEON TU in CMake manifest, parsed {len(expected_arm64_simd)}",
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

    expected_active_simd = (
        expected_wasm_simd if is_wasm_build else (expected_arm64_simd if is_arm64_build else expected_x86_simd)
    )
    if is_arm64_build and not any(v == "NEON" for v in manifest.values()):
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
                errors.append(f"Duplicate object for source {rel_src} in target {target_name}: {obj}")
                continue
            seen_relpaths.add(rel_src)
            tier = manifest.get(rel_src)
            if tier is None:
                errors.append(f"Unclassified library object file ({target_name}, rel={rel_src}): {obj}")
                continue
            if is_wasm_build:
                allowed_wasm_tiers = {"BASELINE", "SCALAR"} | (set(WASM_SIMD_TIERS) if wasm_simd_enabled else set())
                if tier not in allowed_wasm_tiers:
                    errors.append(f"Unexpected {tier} object in wasm32 build (SIMD128={'ON' if wasm_simd_enabled else 'OFF'}, {target_name}): {obj}")
                    continue
                insns, _ = audit_wasm_tu_object(
                    obj, f"{target_name}/{obj.name}", tier, errors, args.verbose,
                    allow_relaxed=(wasm_relaxed_enabled and tier == "WASM_SIMD128"),
                )
            elif is_arm64_build:
                if tier not in ("BASELINE", "SCALAR") and tier not in ARM_SIMD_TIERS:
                    errors.append(f"Unexpected non-ARM64 SIMD object {tier} in ARM64 build ({target_name}): {obj}")
                    continue
                if is_mach_build:
                    insns = audit_mach_arm64(obj, tier, mach_symbols, errors, args.verbose)
                else:
                    insns, _ = audit_arm64_tu_object(
                        obj, f"{target_name}/{obj.name}", tier, errors, args.verbose
                    )
            else:
                if tier in ARM_SIMD_TIERS or tier in WASM_SIMD_TIERS:
                    errors.append(f"Unexpected {tier} object in x86-64 build ({target_name}): {obj}")
                    continue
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
            errors.append(f"Missing expected BASELINE TUs in target {target_name}: {missing_baseline}")
        missing_scalar = sorted(set(expected_scalar) - seen_scalar)
        if missing_scalar:
            errors.append(f"Missing expected SCALAR TUs in target {target_name}: {missing_scalar}")
        missing_simd = sorted(set(expected_active_simd) - seen_simd)
        if missing_simd:
            arch_lbl = "WASM SIMD128" if is_wasm_build else ("ARM64 NEON" if is_arm64_build else "x86-64 SIMD")
            errors.append(f"Missing expected {arch_lbl} leaf TUs in target {target_name}: {missing_simd}")

    # Mandatory static archive liblynx.a presence, 1-to-1 membership & byte-for-byte SHA-256 parity.
    a_path = find_artifact(build_dir, "liblynx.a", resolved_cfg)
    if a_path is None:
        errors.append(f"Required static library liblynx.a not found under {build_dir}")
    elif "lynx" in objs_by_target:
        ar_tool = (resolve_llvm_binutil("ar") if is_wasm_build else resolve_binutil("ar")) or "ar"
        ar_members = [m.strip() for m in subprocess.check_output([ar_tool, "t", str(a_path)], text=True, stderr=subprocess.STDOUT).splitlines() if m.strip()]
        if is_mach_build and ar_members and ar_members[0] in ("__.SYMDEF", "__.SYMDEF SORTED"):
            ar_members.pop(0)
        static_objs = list(objs_by_target["lynx"][1])
        if is_arm64_build and re.search(r"^LYNX_SVE2:BOOL=(?:ON|1|TRUE|YES)$", cache_txt, re.M | re.I) and "lynx_sve2.cpp.o" not in ar_members:
            errors.append("Missing SVE2 object in liblynx.a")
        if is_arm64_build and "lynx_sve2.cpp.o" in ar_members:
            # This object library is shared by the static and shared targets.
            leaf = build_dir / "CMakeFiles/lynx_sve2.dir/src/lynx_sve2.cpp.o"
            if not leaf.is_file():
                errors.append(f"Missing SVE2 archive input {leaf}")
            else:
                errors.extend(audit_sve2_leaf(leaf))
                static_objs.append(leaf)
                all_objs.append(leaf)
                objs_by_tier.setdefault("ARM_SVE2", []).append(leaf)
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
                archived_bytes = subprocess.check_output([ar_tool, "p", str(a_path), member])
                audited_path = static_by_name[member]
                archived_sha = hashlib.sha256(archived_bytes).hexdigest()
                audited_sha = hashlib.sha256(audited_path.read_bytes()).hexdigest()
                if archived_sha != audited_sha:
                    errors.append(
                        f"{a_path.name}: archived member '{member}' bytes differ from audited "
                        f"{audited_path} (archive={archived_sha[:12]} vs obj={audited_sha[:12]})"
                    )

    shared_name = "liblynx.dylib" if is_mach_build else "liblynx.so"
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
    for source, exports in (("lynx.h", header_exports), ("c_api.cmake", cmake_exports)):
        if len(exports) != len(EXPECTED_C_EXPORTS) or set(exports) != EXPECTED_C_EXPORTS:
            errors.append(f"{source} does not match the frozen v2 C export list: "
                          f"missing={sorted(EXPECTED_C_EXPORTS.difference(exports))}, "
                          f"unexpected={sorted(set(exports).difference(EXPECTED_C_EXPORTS))}")
    shared_export_count = 0
    linked_elfs_checked = 0

    sym_to_tier: Dict[str, str] = {}
    if args.check_linked_elfs and not is_mach_build:
        sym_to_tier = build_symbol_tier_map(objs_by_tier, errors)

    linked_targets: List[Tuple[Path, bool]] = []
    seen_linked_paths: Set[Path] = set()

    def add_linked_target(p: Path, is_lib_so: bool) -> None:
        rp = p.resolve()
        if rp not in seen_linked_paths:
            seen_linked_paths.add(rp)
            linked_targets.append((p, is_lib_so))

    if so_path is not None:
        if is_mach_build:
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
            if is_mach_build:
                audit_mach_arm64(elf, None, mach_symbols, errors, args.verbose, is_lib_so)
            elif is_arm64_build:
                audit_arm64_linked_elf(elf, sym_to_tier, errors, args.verbose, is_lib_so)
            else:
                audit_linked_elf(elf, sym_to_tier, errors, args.verbose, is_lib_so)
            linked_elfs_checked += 1
        if linked_elfs_checked == 0:
            errors.append(
                f"--check-linked-elfs requested but 0 linked ELF binaries were found under {build_dir}"
            )

    arm64_insns = 0
    for arm_obj in args.arm64_obj:
        ai, _ = audit_arm64_object(arm_obj, errors, args.verbose)
        arm64_insns += ai
        total_insns += ai

    wasm_mod_msgs: List[str] = []
    for wo in args.wasm_obj:
        wi, _ = audit_wasm_tu_object(wo, wo.name, "WASM_SIMD128", errors, args.verbose, allow_relaxed=wasm_relaxed_enabled)
        total_insns += wi
    for wb in args.wasm_baseline_obj:
        wi, _ = audit_wasm_tu_object(wb, wb.name, "BASELINE", errors, args.verbose, allow_relaxed=False)
        total_insns += wi
    for wm in args.wasm_module:
        wi, ws, wsw = audit_wasm_linked_module(wm, True, EXPECTED_C_EXPORTS, errors, args.verbose, allow_relaxed=wasm_relaxed_enabled)
        total_insns += wi
        wasm_mod_msgs.append(f"{wm.name}=verified(0_imports,40_ABI+malloc/free,0_fp,{ws}_v128,{wsw}_swizzle)")
    for wsm in args.wasm_scalar_module:
        wi, ws, _ = audit_wasm_linked_module(wsm, False, EXPECTED_C_EXPORTS, errors, args.verbose, allow_relaxed=False)
        total_insns += wi
        wasm_mod_msgs.append(f"{wsm.name}=verified(0_imports,40_ABI+malloc/free,{ws}_v128)")

    if errors:
        print(f"FAIL: Lynx ELF ISA audit found {len(errors)} violation(s) in {build_dir}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    hooks_msg = f"hooks_off=verified({hooks_checked_count} artifacts)" if args.hooks_off else "hooks_off=skipped"
    if is_wasm_build:
        wmods = (", " + ", ".join(wasm_mod_msgs)) if wasm_mod_msgs else ""
        print(
            f"PASS: Lynx wasm32 ISA audit clean ({build_dir}, liblynx.a=verified, "
            f"baseline_TUs={len(expected_baseline)}/{len(expected_baseline)} ({baseline_obj_count} objs, 0 SIMD128), "
            f"scalar_TUs={len(expected_scalar)}/{len(expected_scalar)} ({scalar_obj_count} objs, 0 SIMD128), "
            f"wasm_simd128_leaves={len(expected_active_simd)}/{len(expected_active_simd)} ({simd_obj_count} objs, verified v128+i8x16.swizzle), "
            f"0 WASM COMDATs, 0 WASM static ctors, {hooks_msg}{wmods}, {total_insns:,} insns scanned)"
        )
        return 0
    if is_mach_build:
        print(
            f"PASS: Lynx arm64 Mach-O ISA audit clean ({build_dir}, liblynx.a=verified, "
            f"baseline_TUs={len(expected_baseline)}/{len(expected_baseline)} ({baseline_obj_count} objs), "
            f"scalar_TUs={len(expected_scalar)}/{len(expected_scalar)} ({scalar_obj_count} objs), "
            f"simd_leaves={len(expected_active_simd)}/{len(expected_active_simd)} ({simd_obj_count} objs), "
            f"{hooks_msg}, dylib_exports={shared_export_count}/{len(header_exports)}, "
            f"linked_machos={linked_elfs_checked}, {total_insns:,} insns scanned.)"
        )
        return 0
    abi_msg = f"liblynx.so={shared_export_count}/{len(header_exports)} exports (@@LYNX_2.0)" if so_path is not None else "liblynx.so=not_built"
    linked_msg = f"linked_elfs={linked_elfs_checked}" if args.check_linked_elfs else "linked_elfs=skipped"
    arm64_msg = (
        f", arm64_neon={len(args.arm64_obj)} objs ({arm64_insns:,} ARMv8.0-A insns)"
        if args.arm64_obj
        else ""
    )
    targets_msg = ",".join(sorted(objs_by_target.keys()))
    arch_banner = "ARM64" if is_arm64_build else "x86-64"
    base_detail = "strict 0 FP/NEON/SIMD -mgeneral-regs-only" if is_arm64_build else "strict 0 XMM/MMX/SIMD/tzcnt/popcnt"
    scal_detail = "strict 0 FP/NEON/SIMD -mgeneral-regs-only" if is_arm64_build else "strict 0 XMM/MMX/SIMD"
    simd_detail = (
        "0 unauthorized SVE/PMULL64/SHA2/SHA3/EOR3/LSE/PAC/BTI/FP16 outside designated leaves (CRT glue excluded), 0 hot-loop Q spills"
        if is_arm64_build
        else "0 unauthorized AVX-512CD/ER/PF/FP16/vpermb/vaes/sha/popcnt outside designated leaves, 0 hot-loop %zmm spills"
    )
    print(
        f"PASS: Lynx {arch_banner} ELF ISA audit clean ({build_dir}, targets=[{targets_msg}], liblynx.a=verified) — "
        f"baseline_TUs={len(expected_baseline)}/{len(expected_baseline)} "
        f"({baseline_obj_count} objs, {base_detail}), "
        f"scalar_TUs={len(expected_scalar)}/{len(expected_scalar)} "
        f"({scalar_obj_count} objs, {scal_detail}), "
        f"simd_leaves={len(expected_active_simd)}/{len(expected_active_simd)} "
        f"({simd_obj_count} objs, {simd_detail})"
        f"{arm64_msg}, "
        f"0 .text COMDAT & 0 weak FUNC across all TUs, 0 user .init_array ctors (CRT frame_dummy verified), "
        f"{hooks_msg}, {abi_msg}, {linked_msg}, {total_insns:,} insns scanned."
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Lynx x86-64 ELF baseline/scalar/SIMD ISA purity, Hooks-OFF hygiene & C11 ABI."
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
        "--wasm-obj",
        action="append",
        type=Path,
        default=[],
        help="Cross-compiled wasm32 SIMD128 .o/.obj file to audit (repeatable).",
    )
    parser.add_argument(
        "--wasm-baseline-obj",
        action="append",
        type=Path,
        default=[],
        help="Cross-compiled baseline/scalar non-SIMD wasm32 .o/.obj file to audit (repeatable).",
    )
    parser.add_argument(
        "--wasm-module",
        action="append",
        type=Path,
        default=[],
        help="Linked freestanding wasm32 SIMD128 reactor .wasm module to audit (0 imports, exact 40 ABI exports, v128+swizzle).",
    )
    parser.add_argument(
        "--wasm-scalar-module",
        action="append",
        type=Path,
        default=[],
        help="Linked freestanding wasm32 scalar reactor .wasm module to audit (0 imports, exact 40 ABI exports, 0 SIMD128 ops).",
    )
    parser.add_argument(
        "--allow-wasm-relaxed-simd",
        action="store_true",
        help="Permit opted-in WebAssembly Relaxed SIMD instructions in WASM_SIMD128 objects/modules.",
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
