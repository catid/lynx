#!/usr/bin/env node
/**
 * Lynx WebAssembly SIMD128 vs Scalar Verification & Node V8 Benchmark Suite.
 *
 * Usage: node bindings/wasm/test_node.mjs <build_wasm_dir>
 */
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import {
  LYNX_ABI_VERSION,
  LYNX_ALIGNMENT,
  LYNX_EC_MAX_RADIUS,
  LYNX_HASH_BYTES,
  LYNX_MIN_BYTES,
  LYNX_MIN_COST,
  LYNX_MIN_FANOUT,
  LYNX_MIN_TIME,
  LYNX_WIRE_BYTES,
  LynxBuffer,
  LynxCap,
  LynxEcMode,
  LynxError,
  LynxIoPolicyMode,
  LynxIsa,
  LynxLayout,
  LynxNodeKind,
  LynxOp,
  LynxProfile,
  LynxRepairMode,
  LynxRepairObjective,
  LynxWorkloadKind,
  flatT16LogicalToPhysicalSlot,
  flatT16PhysicalToLogicalSlot,
  flatT16DiagonalLogicalToPhysicalSector,
  flatT16DiagonalPhysicalToLogicalSector,
  loadLynxWasm,
  loadLynxWasmAuto,
  lrcLogicalToRingSlot,
  lrcRingSlotToLogical,
} from "./lynx.mjs";

const wasmDir = path.resolve(process.argv[2] ?? "build-wasm");
const simdPath = path.join(wasmDir, "lynx_simd128.wasm");
const scalarPath = path.join(wasmDir, "lynx_scalar.wasm");
const relaxedPath = path.join(wasmDir, "lynx_relaxed_simd128.wasm");

assert.ok(fs.existsSync(simdPath), `Missing ${simdPath}`);
assert.ok(fs.existsSync(scalarPath), `Missing ${scalarPath}`);

const simdBytes = fs.readFileSync(simdPath);
const scalarBytes = fs.readFileSync(scalarPath);
const relaxedBytes = fs.existsSync(relaxedPath) ? fs.readFileSync(relaxedPath) : null;

const simdMod = new WebAssembly.Module(simdBytes);
const scalarMod = new WebAssembly.Module(scalarBytes);
const relaxedMod = relaxedBytes ? new WebAssembly.Module(relaxedBytes) : null;

// 1. Verify zero imports & exact 40 LYNX_2.0 C ABI + malloc + free exports.
assert.deepEqual(WebAssembly.Module.imports(simdMod), [], "lynx_simd128.wasm must have 0 imports");
assert.deepEqual(WebAssembly.Module.imports(scalarMod), [], "lynx_scalar.wasm must have 0 imports");
if (relaxedMod) {
  assert.deepEqual(WebAssembly.Module.imports(relaxedMod), [], "lynx_relaxed_simd128.wasm must have 0 imports");
}

const simdExports = WebAssembly.Module.exports(simdMod).map((e) => e.name).sort();
const scalarExports = WebAssembly.Module.exports(scalarMod).map((e) => e.name).sort();
assert.deepEqual(simdExports, scalarExports, "SIMD128 and Scalar export sets must match identically");
if (relaxedMod) {
  const relaxedExports = WebAssembly.Module.exports(relaxedMod).map((e) => e.name).sort();
  assert.deepEqual(relaxedExports, simdExports, "Relaxed SIMD128 and SIMD128 export sets must match identically");
}
const lynxFnCount = simdExports.filter((n) => n.startsWith("lynx_")).length;
assert.equal(lynxFnCount, 40, `Expected exact 40 lynx_* C ABI exports, got ${lynxFnCount}`);
assert.ok(simdExports.includes("malloc") && simdExports.includes("free") && simdExports.includes("memory"));

const simd = await loadLynxWasm(simdMod);
const scalar = await loadLynxWasm(scalarMod);
const relaxed = relaxedMod ? await loadLynxWasm(relaxedMod) : null;

assert.equal(simd.abiVersion, LYNX_ABI_VERSION);
assert.equal(scalar.abiVersion, LYNX_ABI_VERSION);
assert.equal(simd.detectedIsa, LynxIsa.WASM_SIMD128, "SIMD128 build must detect LYNX_ISA_WASM_SIMD128 (8)");
assert.equal(scalar.detectedIsa, LynxIsa.SCALAR, "Scalar build must detect LYNX_ISA_SCALAR (1)");
if (relaxed) {
  assert.equal(relaxed.abiVersion, LYNX_ABI_VERSION);
  assert.equal(relaxed.detectedIsa, LynxIsa.WASM_SIMD128, "Relaxed SIMD128 build must detect LYNX_ISA_WASM_SIMD128 (8)");
}

// Verify loadLynxWasmAuto tier probe & fallback order
{
  const mapAll = {
    "lynx_relaxed_simd128.wasm": relaxedBytes,
    "lynx_simd128.wasm": simdBytes,
    "lynx_scalar.wasm": scalarBytes,
  };
  const autoBest = await loadLynxWasmAuto((name) => mapAll[name] ?? null);
  assert.equal(autoBest.tier, relaxedBytes ? "relaxed_simd128" : "simd128");
  autoBest.codec.dispose();

  const autoSimd = await loadLynxWasmAuto((name) =>
    name === "lynx_relaxed_simd128.wasm" ? new Uint8Array([0, 1, 2, 3]) : (mapAll[name] ?? null)
  );
  assert.equal(autoSimd.tier, "simd128");
  autoSimd.codec.dispose();

  const autoScalar = await loadLynxWasmAuto((name) => (name === "lynx_scalar.wasm" ? scalarBytes : null));
  assert.equal(autoScalar.tier, "scalar");
  autoScalar.codec.dispose();

  await assert.rejects(() => loadLynxWasmAuto(() => null), WebAssembly.CompileError);
}

console.log(
  `[Lynx WASM] Loaded zero-import modules: lynx_simd128.wasm (${simdBytes.length.toLocaleString()} B, ISA=${simd.detectedIsa})` +
  (relaxedBytes ? `, lynx_relaxed_simd128.wasm (${relaxedBytes.length.toLocaleString()} B, ISA=${relaxed.detectedIsa})` : "") +
  ` & lynx_scalar.wasm (${scalarBytes.length.toLocaleString()} B, ISA=${scalar.detectedIsa}), exports=${lynxFnCount}/40 LYNX_2.0`
);

// Deterministic xorshift32 PRNG for bit-exact parity testing.
function fillDeterministic(u8, seed) {
  let x = (seed >>> 0) || 0x9e3779b9;
  for (let i = 0; i < u8.length; i++) {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    u8[i] = x & 0xff;
  }
}

function assertBytesEqual(a, b, label) {
  assert.equal(a.length, b.length, `${label}: length mismatch`);
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      assert.fail(`${label}: byte mismatch at offset ${i}: simd=0x${a[i].toString(16)} vs scalar=0x${b[i].toString(16)}`);
    }
  }
}

// 2. Bit-Exact Parity Across All Profiles & Kernels
const paritySuites = [
  {
    name: "Clay 16+4 (SHARED16)",
    cfg: { profile: LynxProfile.CLAY_SHARED16, k: 16, r: 4, l: 0, shardBytes: 65536 },
    erasedMulti: [0, 5, 16, 19],
    repairSingle: 3,
    testBdd: false,
  },
  {
    name: "Clay-R6 10+6 (SHARED16_R6)",
    cfg: { profile: LynxProfile.SHARED16_R6, k: 10, r: 6, l: 0, shardBytes: 65536 },
    erasedMulti: [1, 4, 8, 10, 12, 15],
    repairSingle: 2,
    testBdd: false,
  },
  {
    name: "Clay-R6 10+6 (FLAT64_R6)",
    cfg: { profile: LynxProfile.FLAT64_R6, k: 10, r: 6, l: 0, shardBytes: 65536 },
    erasedMulti: [0, 3, 7, 11, 13, 14],
    repairSingle: 1,
    testBdd: false,
  },
  {
    name: "Wide 64+16 (TRANSPOSE_FLAT_T16)",
    cfg: { profile: LynxProfile.TRANSPOSE_FLAT_T16, k: 64, r: 16, l: 0, shardBytes: 16384 },
    erasedMulti: [0, 1, 7, 15, 22, 31, 40, 53, 63, 64, 67, 70, 72, 75, 78, 79],
    repairSingle: 9,
    testBdd: true,
  },
  {
    name: "LRC (16,2,4) MR Sum-Rank GF(2^16)",
    cfg: { profile: LynxProfile.LRC_MR_SUMRANK, k: 16, l: 2, r: 4, shardBytes: 65536 },
    erasedMulti: [0, 1, 8, 9, 16, 18],
    repairSingle: 4,
    testBdd: false,
  },
  {
    name: "LRC (20,2,3) Exact-MR2 GF(2^8)",
    cfg: { profile: LynxProfile.LRC_MR2_GF8, layout: 8, k: 20, l: 2, r: 3, shardBytes: 65536 },
    erasedMulti: [0, 1, 2, 10, 11],
    repairSingle: 5,
    testBdd: false,
  },
  {
    name: "LRC (21,3,3) Exact-MR3 GF(2^8)",
    cfg: { profile: LynxProfile.LRC_MR3_GF8, k: 21, l: 3, r: 3, shardBytes: 65536 },
    erasedMulti: [0, 1, 7, 8, 14, 15],
    repairSingle: 4,
    testBdd: false,
  },
];

for (const suite of paritySuites) {
  const pSimd = simd.createPlan(suite.cfg, LynxIsa.WASM_SIMD128);
  const pScal = scalar.createPlan(suite.cfg, LynxIsa.SCALAR);
  assert.equal(pSimd.info.isa, LynxIsa.WASM_SIMD128);
  assert.equal(pScal.info.isa, LynxIsa.SCALAR);
  assertBytesEqual(pSimd.info.wire, pScal.info.wire, `${suite.name} wire descriptor`);

  const sSimd = pSimd.createStripe();
  const sScal = pScal.createStripe();

  const origData = new Array(pSimd.k);
  for (let i = 0; i < pSimd.k; i++) {
    const buf = new Uint8Array(pSimd.shardBytes);
    fillDeterministic(buf, 0x1000 + i * 97 + suite.cfg.profile);
    origData[i] = buf;
    sSimd.shardView(i).set(buf);
    sScal.shardView(i).set(buf);
  }

  // Encode & compare every parity shard bit-for-bit
  sSimd.encode();
  sScal.encode();
  for (let i = pSimd.k; i < pSimd.n; i++) {
    assertBytesEqual(sSimd.shardView(i), sScal.shardView(i), `${suite.name} encode parity shard ${i}`);
  }
  const origAll = new Array(pSimd.n);
  for (let i = 0; i < pSimd.n; i++) {
    origAll[i] = sSimd.shardView(i).slice();
  }

  // Verify shards & VTC SHA-256 stripe digest
  assert.equal(sSimd.verify(), true, `${suite.name} SIMD128 verify valid`);
  assert.equal(sScal.verify(), true, `${suite.name} Scalar verify valid`);
  const dSimd = sSimd.digest(42n, 7n);
  const dScal = sScal.digest(42n, 7n);
  assertBytesEqual(dSimd, dScal, `${suite.name} VTC SHA-256 digest`);

  // Corrupt 1 byte -> verify must return false
  sSimd.shardView(0)[17] ^= 0x5a;
  sScal.shardView(0)[17] ^= 0x5a;
  assert.equal(sSimd.verify(), false, `${suite.name} SIMD128 must detect corruption`);
  assert.equal(sScal.verify(), false, `${suite.name} Scalar must detect corruption`);

  if (suite.testBdd) {
    // Unknown single-node corruption BDD correction on Wide 64+16
    const repSimd = sSimd.correctErrors([], 1);
    const repScal = sScal.correctErrors([], 1);
    assert.equal(repSimd.errors, 1);
    assert.deepEqual(repSimd.errorNodes, [0]);
    assert.deepEqual(repSimd, repScal);
    assertBytesEqual(sSimd.shardView(0), origAll[0], `${suite.name} BDD corrected shard 0`);
    assertBytesEqual(sScal.shardView(0), origAll[0], `${suite.name} Scalar BDD corrected shard 0`);
  } else {
    sSimd.shardView(0)[17] ^= 0x5a;
    sScal.shardView(0)[17] ^= 0x5a;
  }

  // Sub-shard single-node repair via lynx_schedule_create + lynx_repair_flat
  const rSimd = pSimd.createRepairSchedule([suite.repairSingle], [suite.repairSingle], LynxRepairMode.SINGLE);
  const rScal = pScal.createRepairSchedule([suite.repairSingle], [suite.repairSingle], LynxRepairMode.SINGLE);
  assert.equal(rSimd.physicalBytes, rScal.physicalBytes);
  rSimd.gatherFromStripe(sSimd);
  rScal.gatherFromStripe(sScal);
  rSimd.execute();
  rScal.execute();
  assertBytesEqual(rSimd.dstView, origAll[suite.repairSingle], `${suite.name} SIMD128 single-node sub-shard repair`);
  assertBytesEqual(rSimd.dstView, rScal.dstView, `${suite.name} SIMD128 vs Scalar single-node repair`);
  rSimd.dispose();
  rScal.dispose();

  // Maximum simultaneous multi-erasure recovery
  for (const idx of suite.erasedMulti) {
    sSimd.shardView(idx).fill(0xaa);
    sScal.shardView(idx).fill(0xaa);
  }
  sSimd.recoverErasures(suite.erasedMulti);
  sScal.recoverErasures(suite.erasedMulti);
  for (const idx of suite.erasedMulti) {
    assertBytesEqual(sSimd.shardView(idx), origAll[idx], `${suite.name} SIMD128 multi-erasure shard ${idx}`);
    assertBytesEqual(sSimd.shardView(idx), sScal.shardView(idx), `${suite.name} SIMD128 vs Scalar multi-erasure shard ${idx}`);
  }

  const wireRef = pSimd.info.wire.slice();
  sSimd.dispose();
  sScal.dispose();
  pSimd.dispose();
  pScal.dispose();

  if (relaxed) {
    const sha256Hex = (chunks) => {
      const h = crypto.createHash("sha256");
      for (const c of chunks) h.update(c);
      return h.digest("hex");
    };
    const pRel = relaxed.createPlan(suite.cfg, LynxIsa.WASM_SIMD128);
    assertBytesEqual(pRel.info.wire, wireRef, `${suite.name} relaxed wire`);
    const sRel = pRel.createStripe();
    for (let i = 0; i < pRel.k; i++) sRel.shardView(i).set(origData[i]);
    sRel.encode();
    for (let i = pRel.k; i < pRel.n; i++) {
      assertBytesEqual(sRel.shardView(i), origAll[i], `${suite.name} relaxed encode parity shard ${i}`);
    }
    assert.equal(
      sha256Hex(Array.from({ length: pRel.n - pRel.k }, (_, j) => sRel.shardView(pRel.k + j))),
      sha256Hex(origAll.slice(pRel.k)),
      `${suite.name} relaxed encode SHA-256 parity`
    );
    assert.equal(sRel.verify(), true, `${suite.name} relaxed verify valid`);
    assertBytesEqual(sRel.digest(42n, 7n), dSimd, `${suite.name} relaxed VTC SHA-256 digest`);

    const rRel = pRel.createRepairSchedule([suite.repairSingle], [suite.repairSingle], LynxRepairMode.SINGLE);
    rRel.gatherFromStripe(sRel);
    rRel.execute();
    assertBytesEqual(rRel.dstView, origAll[suite.repairSingle], `${suite.name} relaxed single-node sub-shard repair`);
    rRel.dispose();

    for (const idx of suite.erasedMulti) sRel.shardView(idx).fill(0xaa);
    sRel.recoverErasures(suite.erasedMulti);
    for (const idx of suite.erasedMulti) {
      assertBytesEqual(sRel.shardView(idx), origAll[idx], `${suite.name} relaxed multi-erasure shard ${idx}`);
    }
    sRel.dispose();
    pRel.dispose();
  }
  console.log(`[PASS] Bit-exact parity verified: ${suite.name}`);
}

// Verify lynx_xor_diff parity (including unaligned tail length)
{
  const len = 4119;
  const aS = simd.allocAligned(len), bS = simd.allocAligned(len), dS = simd.allocAligned(len);
  const aC = scalar.allocAligned(len), bC = scalar.allocAligned(len), dC = scalar.allocAligned(len);
  fillDeterministic(aS.view, 0x1234);
  fillDeterministic(bS.view, 0x5678);
  aC.view.set(aS.view);
  bC.view.set(bS.view);
  simd.xorDiff(aS, bS, dS, len);
  scalar.xorDiff(aC, bC, dC, len);
  assertBytesEqual(dS.view, dC.view, "lynx_xor_diff SIMD128 vs Scalar");
  aS.free(); bS.free(); dS.free();
  aC.free(); bC.free(); dC.free();
  console.log("[PASS] Bit-exact parity verified: lynx_xor_diff + VTC SHA-256");
}

// 2b. Hostile Contract, Memory-Safety, Post-Dispose, OOM Rollback & Header-Parity Suite
{
  // (a) C header (include/lynx/lynx.h) vs lynx.mjs vs lynx.d.ts enum/constant parity
  const repoRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname), "../..");
  const lynxH = fs.readFileSync(path.join(repoRoot, "include/lynx/lynx.h"), "utf8");
  const lynxDts = fs.readFileSync(path.join(repoRoot, "bindings/wasm/lynx.d.ts"), "utf8");
  const parseCInt = (sym) => {
    const m = lynxH.match(new RegExp(`\\b${sym}\\s*=\\s*(0x[0-9a-fA-F]+|-?\\d+)u?`));
    assert.ok(m, `Missing ${sym} in include/lynx/lynx.h`);
    return Number(m[1]);
  };
  assert.equal(LYNX_ALIGNMENT, 64);
  assert.equal(LYNX_HASH_BYTES, 32);
  assert.equal(LYNX_WIRE_BYTES, 64);
  assert.equal(LYNX_EC_MAX_RADIUS, 0xFFFFFFFF);
  for (const [k, v] of Object.entries(LynxProfile)) {
    assert.equal(v, parseCInt(`LYNX_PROFILE_${k}`), `LynxProfile.${k} C header parity`);
    assert.match(lynxDts, new RegExp(`\\b${k}:\\s*${v};`), `LynxProfile.${k} d.ts parity`);
  }
  for (const [k, v] of Object.entries(LynxLayout)) {
    assert.equal(v, parseCInt(`LYNX_LAYOUT_${k}`), `LynxLayout.${k} C header parity`);
    assert.match(lynxDts, new RegExp(`\\b${k}:\\s*${v};`), `LynxLayout.${k} d.ts parity`);
  }
  for (const [k, v] of Object.entries(LynxIsa)) {
    assert.equal(v, parseCInt(`LYNX_ISA_${k}`), `LynxIsa.${k} C header parity`);
    assert.match(lynxDts, new RegExp(`\\b${k}:\\s*${v};`), `LynxIsa.${k} d.ts parity`);
  }
  for (const [k, v] of Object.entries(LynxOp)) {
    assert.equal(v, parseCInt(`LYNX_OP_${k}`), `LynxOp.${k} C header parity`);
    assert.match(lynxDts, new RegExp(`\\b${k}:\\s*${v};`), `LynxOp.${k} d.ts parity`);
  }
  for (const [k, v] of Object.entries(LynxEcMode)) {
    assert.equal(v, parseCInt(`LYNX_EC_${k}`), `LynxEcMode.${k} C header parity`);
    assert.match(lynxDts, new RegExp(`\\b${k}:\\s*${v};`), `LynxEcMode.${k} d.ts parity`);
  }

  // (b) TA-L03: allocAligned bounds, post-free LynxBuffer.view throw, and xorDiff bounds/ownership checks
  for (const badLen of [-1, -64, 1.5, NaN, Infinity, 0x7FFFFF01, 0xFFFFFFFF, "64"]) {
    assert.throws(() => simd.allocAligned(badLen), RangeError, `allocAligned(${String(badLen)}) must throw RangeError`);
  }
  const zBuf = simd.allocAligned(0);
  assert.ok(zBuf instanceof LynxBuffer && zBuf.byteLength === 0 && zBuf.view.byteLength === 0);
  zBuf.free();
  zBuf.free(); // idempotent double-free safe
  assert.throws(() => zBuf.view, /LynxBuffer has been freed/);

  const b128a = simd.allocAligned(128);
  const b128b = simd.allocAligned(128);
  const b64d = simd.allocAligned(64);
  const bOther = scalar.allocAligned(128);
  assert.throws(() => simd.xorDiff(b128a, b128b, b64d), RangeError, "default byteLength > diffBuf.byteLength must throw");
  assert.throws(() => simd.xorDiff(b128a, b128b, b64d, 65), RangeError, "byteLength 65 > 64 must throw");
  assert.throws(() => simd.xorDiff(b128a, b128b, b64d, -1), RangeError, "negative byteLength must throw");
  assert.throws(() => simd.xorDiff(b128a, b128b, b64d, 12.5), RangeError, "non-integer byteLength must throw");
  assert.throws(() => simd.xorDiff(b128a, bOther, b64d, 64), TypeError, "cross-module LynxBuffer must throw");
  assert.throws(() => simd.xorDiff({}, b128b, b64d, 64), TypeError, "plain object spoofing LynxBuffer must throw");
  simd.xorDiff(b128a, b128b, b64d, 64);
  b64d.free();
  assert.throws(() => simd.xorDiff(b128a, b128b, b64d, 64), TypeError, "freed diffBuf in xorDiff must throw");
  b128a.free();
  b128b.free();
  bOther.free();

  // (c) TA-L04 & #4606: gatherFromStripe plan/geometry/shardBytes/module validation & post-dispose throws
  const p1 = simd.createPlan({ profile: LynxProfile.CLAY_SHARED16, k: 10, r: 4, shardBytes: 4096 });
  const p1Clone = simd.createPlan({ profile: LynxProfile.CLAY_SHARED16, k: 10, r: 4, shardBytes: 4096 });
  const pWrongBytes = simd.createPlan({ profile: LynxProfile.CLAY_SHARED16, k: 10, r: 4, shardBytes: 8192 });
  const pWrongGeom = simd.createPlan({ profile: LynxProfile.CLAY_SHARED16, k: 16, r: 4, shardBytes: 4096 });
  const pOtherMod = scalar.createPlan({ profile: LynxProfile.CLAY_SHARED16, k: 10, r: 4, shardBytes: 4096 });

  const st1 = p1.createStripe();
  const st1Clone = p1Clone.createStripe();
  const stWrongBytes = pWrongBytes.createStripe();
  const stWrongGeom = pWrongGeom.createStripe();
  const stOtherMod = pOtherMod.createStripe();
  st1.encode();
  st1Clone.encode();

  const sched = p1.createRepairSchedule([0], [0], LynxRepairMode.SINGLE);
  // Distinct LynxPlan handle with identical wireHash succeeds
  sched.gatherFromStripe(st1Clone);
  // Mismatched shardBytes, geometry, or WASM module throws cleanly without OOB memory copy
  assert.throws(() => sched.gatherFromStripe(stWrongBytes), RangeError);
  assert.throws(() => sched.gatherFromStripe(stWrongGeom), RangeError);
  assert.throws(() => sched.gatherFromStripe(stOtherMod), TypeError);
  assert.throws(() => sched.gatherFromStripe({}), TypeError);

  // Parent plan cannot be disposed while schedule is still open (C ABI LYNX_BAD_STATE = -26)
  assert.throws(() => p1.dispose(), (err) => err instanceof LynxError && err.code === -26);
  assert.notEqual(p1.ptr, 0, "Failed plan.dispose() must keep plan.ptr live");

  stWrongBytes.dispose();
  // Disposed stripe rejected in gatherFromStripe
  assert.throws(() => sched.gatherFromStripe(stWrongBytes), TypeError);

  // Post-dispose checks on LynxRepairSchedule (every getter and method)
  sched.dispose();
  sched.dispose(); // idempotent
  assert.throws(() => sched.srcView, /LynxRepairSchedule has been disposed/);
  assert.throws(() => sched.dstView, /LynxRepairSchedule has been disposed/);
  assert.throws(() => sched.gatherFromStripe(st1), /LynxRepairSchedule has been disposed/);
  assert.throws(() => sched.execute(), /LynxRepairSchedule has been disposed/);

  // Post-dispose checks on LynxStripe (every method and shardView)
  st1Clone.dispose();
  st1Clone.dispose(); // idempotent
  assert.throws(() => st1Clone.shardView(0), /LynxStripe has been disposed/);
  assert.throws(() => st1Clone.encode(), /LynxStripe has been disposed/);
  assert.throws(() => st1Clone.verify(), /LynxStripe has been disposed/);
  assert.throws(() => st1Clone.recoverErasures([0]), /LynxStripe has been disposed/);
  assert.throws(() => st1Clone.correctErrors(), /LynxStripe has been disposed/);
  assert.throws(() => st1Clone.digest(), /LynxStripe has been disposed/);

  // Disposing parent LynxPlan invalidates plan methods AND catches use of orphaned LynxStripe
  p1.dispose();
  p1.dispose(); // idempotent
  assert.throws(() => p1.requirements(LynxOp.ENCODE), /LynxPlan has been disposed/);
  assert.throws(() => p1.createStripe(), /LynxPlan has been disposed/);
  assert.throws(() => p1.createRepairSchedule([0]), /LynxPlan has been disposed/);
  assert.throws(() => st1.encode(), /Parent LynxPlan has been disposed/);

  st1.dispose();
  stWrongGeom.dispose();
  stOtherMod.dispose();
  p1Clone.dispose();
  pWrongBytes.dispose();
  pWrongGeom.dispose();
  pOtherMod.dispose();

  // (d) TA-L08: Constructor partial-allocation OOM rollback + post-dispose checks on ephemeral LynxWasm
  {
    const eph = await loadLynxWasm(scalarMod);
    const ep = eph.createPlan({ profile: LynxProfile.TRANSPOSE_FLAT_T16, k: 64, r: 16, shardBytes: 4096 });
    const origAlloc = eph.allocAligned.bind(eph);
    const tracked = [];
    let callIdx = 0;
    let failAt = 5;
    eph.allocAligned = (n) => {
      callIdx += 1;
      if (callIdx === failAt) {
        throw new LynxError(-19, "injected OOM", "allocAligned");
      }
      const b = origAlloc(n);
      tracked.push(b);
      return b;
    };
    assert.throws(() => ep.createStripe(), (err) => err instanceof LynxError && err.code === -19);
    assert.equal(tracked.length, 4);
    assert.ok(tracked.every((b) => b.ptr === 0), "All partially allocated stripe buffers must be freed on OOM");

    tracked.length = 0;
    callIdx = 0;
    failAt = 2; // fail on dstBuffer inside LynxRepairSchedule constructor
    assert.throws(() => ep.createRepairSchedule([0], [0], LynxRepairMode.SINGLE), (err) => err instanceof LynxError && err.code === -19);
    assert.equal(tracked.length, 1);
    assert.ok(tracked.every((b) => b.ptr === 0), "Partially allocated schedule srcBuffer must be freed on OOM");
    eph.allocAligned = origAlloc;
    // If schedPtr had leaked, ep.dispose() would fail with LYNX_BAD_STATE (-26)!
    ep.dispose();

    eph.dispose();
    eph.dispose(); // idempotent
    assert.throws(() => eph.allocAligned(64), /LynxWasm has been disposed/);
    assert.throws(() => eph.describe({ profile: LynxProfile.CLAY_SHARED16, k: 10, r: 4, shardBytes: 4096 }), /LynxWasm has been disposed/);
    assert.throws(() => eph.createPlan({ profile: LynxProfile.CLAY_SHARED16, k: 10, r: 4, shardBytes: 4096 }), /LynxWasm has been disposed/);
  }

  // (e) TA-L07: 16 MiB and 32 MiB LRC plans succeed in actual 32-bit wasm32 (above old UINT32_MAX / 256 cap!)
  for (const [prof, k, l, r, sb] of [
    [LynxProfile.LRC_MR_SUMRANK, 16, 2, 4, 16 * 1024 * 1024],
    [LynxProfile.LRC_MR2_GF8, 20, 2, 3, 16 * 1024 * 1024],
    [LynxProfile.LRC_MR3_GF8, 21, 3, 3, 32 * 1024 * 1024],
  ]) {
    const lp = simd.createPlan({ profile: prof, k, l, r, shardBytes: sb });
    const req = lp.requirements(LynxOp.ENCODE);
    assert.ok(req.workspaceBytes > 0);
    lp.dispose();
  }

  // (f) TA-L12: Hostile integer validation on placement helpers (no silent >>> 0 wrap)
  for (const bad of [-1, -256, 1.5, NaN, Infinity, 0x100000000, "0", null, undefined]) {
    assert.equal(lrcLogicalToRingSlot(20, 2, 3, bad), 0xFFFFFFFF);
    assert.equal(lrcLogicalToRingSlot(bad, 2, 3, 0), 0xFFFFFFFF);
    assert.equal(lrcRingSlotToLogical(20, 2, 3, bad), 0xFFFFFFFF);
    assert.equal(flatT16LogicalToPhysicalSlot(bad, 0), 0xFFFFFFFF);
    assert.equal(flatT16PhysicalToLogicalSlot(bad, 0), 0xFFFFFFFF);
  }
  for (const badStripe of [-1, -1n, 1.25, NaN, Infinity, 1n << 64n, "1", null]) {
    assert.equal(flatT16LogicalToPhysicalSlot(0, badStripe), 0xFFFFFFFF);
    assert.equal(flatT16LogicalToPhysicalSlot(65, badStripe), 0xFFFFFFFF);
  }
  for (let node = 0; node < 25; node++) {
    const slot = lrcLogicalToRingSlot(20, 2, 3, node);
    assert.notEqual(slot, 0xFFFFFFFF);
    assert.equal(lrcRingSlotToLogical(20, 2, 3, slot), node);
  }
  for (let node = 0; node < 80; node++) {
    const pSlot = flatT16LogicalToPhysicalSlot(node, 13n);
    assert.notEqual(pSlot, 0xFFFFFFFF);
    assert.equal(flatT16PhysicalToLogicalSlot(pSlot, 13n), node);
  }


  // (g) WASM workspace & validation edge cases
  {
    // Profile 230 (64+16) at 4 MiB shards uses descriptors=0 in LynxStripe
    // (encodeWsBytes < 4 * shardBytes and stripe._workspaceBytes < 4 * shardBytes, no 81*4MiB bloat!)
    const sb4m = 4 * 1024 * 1024;
    const p230 = simd.createPlan({
      profile: LynxProfile.TRANSPOSE_FLAT_T16,
      k: 64,
      r: 16,
      l: 0,
      shardBytes: sb4m,
    });
    const encodeWsBytes = p230.requirements(LynxOp.ENCODE, 0, 0, 0).workspaceBytes;
    assert.ok(encodeWsBytes < 4 * sb4m, `Expected encodeWsBytes (${encodeWsBytes}) < ${4 * sb4m}`);
    const s230 = p230.createStripe();
    assert.ok(
      s230._workspaceBytes < 4 * sb4m,
      `Expected LynxStripe._workspaceBytes (${s230._workspaceBytes}) < ${4 * sb4m}`,
    );
    s230.dispose();
    p230.dispose();

    // Profile 300 (k=200, l=14, r=4) at 16 MiB and 18 MiB on wasm32:
    // lynx_plan_create + local REPAIR requirements succeed while CORRECT returns LYNX_OVERFLOW (-9)!
    for (const sbWide of [16 * 1024 * 1024, 18 * 1024 * 1024]) {
      const p300w = simd.createPlan({
        profile: LynxProfile.LRC_MR_SUMRANK,
        k: 200,
        l: 14,
        r: 4,
        shardBytes: sbWide,
      });
      assert.ok(p300w.requirements(LynxOp.ENCODE, 0, 0, 0).workspaceBytes > 0);
      const sched0 = p300w.createRepairSchedule([0], [0], LynxRepairMode.SINGLE);
      const repNeed = p300w.requirements(LynxOp.REPAIR, sched0.ptr, 0, 0);
      assert.ok(repNeed.workspaceBytes > 0);
      sched0.dispose();
      assert.throws(
        () => p300w.requirements(LynxOp.CORRECT, 0, 0, 0),
        (err) => err instanceof LynxError && err.code === -14 && err.message.includes("LYNX_OVERFLOW"),
      );
      p300w.dispose();
    }

    // writeMaskAt non-Array/TypedArray -> TypeError; createRepairSchedule bad method -> RangeError
    const pSmall = simd.createPlan({
      profile: LynxProfile.SHARED16_R6,
      k: 10,
      r: 6,
      l: 0,
      shardBytes: 4096,
    });
    const sSmall = pSmall.createStripe();
    for (const badNodes of [new Set([3]), 3, "3", { length: 1, 0: 3 }, new DataView(new ArrayBuffer(4))]) {
      assert.throws(() => sSmall.recoverErasures(badNodes), TypeError);
    }
    for (const badMethod of ["FULL", 1.9, -1, NaN, Infinity, null]) {
      assert.throws(() => pSmall.createRepairSchedule([0], [0], badMethod), RangeError);
    }
    sSmall.dispose();
    pSmall.dispose();
  }

  console.log("[PASS] Hostile contract, post-dispose UAF, OOM rollback, 32-bit 16MiB+ LRC & C-header parity verified");

// Profile 300 (LRC_MR_SUMRANK over GF(2^16)) multi-strip (65536 B > 4096 B) SIMD128 vs Scalar bit-exactness
{
  const cfg300 = {
    profile: LynxProfile.LRC_MR_SUMRANK,
    k: 16,
    l: 2,
    r: 4,
    shardBytes: 65536,
  };
  const pS = simd.createPlan(cfg300, LynxIsa.WASM_SIMD128);
  const pC = scalar.createPlan(cfg300, LynxIsa.SCALAR);
  const sS = pS.createStripe();
  const sC = pC.createStripe();
  for (let i = 0; i < pS.k; i++) {
    fillDeterministic(sS.shardView(i), 0x7700 + i);
    sC.shardView(i).set(sS.shardView(i));
  }
  sS.encode();
  sC.encode();
  for (let i = pS.k; i < pS.n; i++) {
    assertBytesEqual(sS.shardView(i), sC.shardView(i), `LRC300 GF16 64KiB parity[${i}]`);
  }
  const erased = [0, 1, 8, 18];
  const orig0 = new Uint8Array(sS.shardView(0));
  const orig8 = new Uint8Array(sS.shardView(8));
  const rS = pS.createRepairSchedule([0, 8], erased, LynxRepairMode.AUTO);
  const rC = pC.createRepairSchedule([0, 8], erased, LynxRepairMode.AUTO);
  rS.gatherFromStripe(sS);
  rC.gatherFromStripe(sC);
  rS.execute();
  rC.execute();
  assertBytesEqual(rS.dstView.subarray(0, 65536), orig0, "LRC300 GF16 64KiB repair out0");
  assertBytesEqual(rS.dstView.subarray(65536, 131072), orig8, "LRC300 GF16 64KiB repair out1");
  assertBytesEqual(rS.dstView, rC.dstView, "LRC300 GF16 SIMD128 vs Scalar dstView");
  rS.dispose();
  rC.dispose();
  sS.dispose();
  sC.dispose();
  pS.dispose();
  pC.dispose();
  console.log("[PASS] Profile 300 GF(2^16) 64 KiB multi-strip SIMD128 vs Scalar encode & multi-loss repair");
}
}

// 3. Node V8 SIMD128 vs Scalar Throughput & Latency Benchmark Table
function benchOp(warmupIters, measureIters, logicalBytesPerIter, fn) {
  const wStart = performance.now();
  for (let i = 0; i < warmupIters || (performance.now() - wStart) < 15.0; i++) fn();
  const batches = 9;
  const perBatch = Math.max(4, Math.ceil(measureIters / batches));
  const samplesUs = new Float64Array(batches);
  for (let b = 0; b < batches; b++) {
    const t0 = performance.now();
    for (let i = 0; i < perBatch; i++) fn();
    samplesUs[b] = ((performance.now() - t0) * 1000.0) / perBatch;
  }
  samplesUs.sort();
  const medUs = samplesUs[batches >> 1];
  const mbs = logicalBytesPerIter / medUs;
  return { mbs, medUs };
}

const benchSuites = [
  {
    label: "Clay 16+4 (64 KiB/shard, 1 MiB data)",
    cfg: { profile: LynxProfile.CLAY_SHARED16, k: 16, r: 4, l: 0, shardBytes: 65536 },
    erased: [0, 5, 16, 19],
    repairTarget: 3,
    iters: 120,
  },
  {
    label: "Clay-R6 10+6 (64 KiB/shard, 640 KiB)",
    cfg: { profile: LynxProfile.SHARED16_R6, k: 10, r: 6, l: 0, shardBytes: 65536 },
    erased: [1, 4, 8, 10, 12, 15],
    repairTarget: 2,
    iters: 120,
  },
  {
    label: "Wide 64+16 (16 KiB/shard, 1 MiB data)",
    cfg: { profile: LynxProfile.TRANSPOSE_FLAT_T16, k: 64, r: 16, l: 0, shardBytes: 16384 },
    erased: [0, 5, 12, 19, 27, 35, 44, 58, 64, 66, 69, 71, 74, 76, 78, 79],
    repairTarget: 9,
    iters: 80,
  },
  {
    label: "LRC (16,2,4) MR-GF16 (64 KiB, 1 MiB)",
    cfg: { profile: LynxProfile.LRC_MR_SUMRANK, k: 16, l: 2, r: 4, shardBytes: 65536 },
    erased: [0, 1, 8, 9, 16, 18],
    repairTarget: 4,
    iters: 100,
  },
  {
    label: "LRC (20,2,3) Exact-MR2-GF8 (64 KiB, 1.25 MiB)",
    cfg: { profile: LynxProfile.LRC_MR2_GF8, k: 20, l: 2, r: 3, shardBytes: 65536 },
    erased: [0, 1, 2, 10, 11],
    repairTarget: 5,
    iters: 120,
  },
];

const rows = [];

for (const bs of benchSuites) {
  const pS = simd.createPlan(bs.cfg, LynxIsa.WASM_SIMD128);
  const pC = scalar.createPlan(bs.cfg, LynxIsa.SCALAR);
  const sS = pS.createStripe();
  const sC = pC.createStripe();
  for (let i = 0; i < pS.k; i++) {
    fillDeterministic(sS.shardView(i), 0x7000 + i);
    sC.shardView(i).set(sS.shardView(i));
  }
  sS.encode();
  sC.encode();

  const dataBytes = pS.k * pS.shardBytes;

  // Encode benchmark (logical payload bytes = k * S)
  const encS = benchOp(15, bs.iters, dataBytes, () => sS.encode());
  const encC = benchOp(15, bs.iters, dataBytes, () => sC.encode());
  rows.push({
    op: `${bs.label} :: Encode`,
    simdMbs: encS.mbs,
    scalMbs: encC.mbs,
    simdUs: encS.medUs,
    scalUs: encC.medUs,
    speedup: encS.mbs / encC.mbs,
  });

  // Single-node optimal sub-shard repair benchmark (logical payload = k * S; repaired shard = S)
  const rS = pS.createRepairSchedule([bs.repairTarget], [bs.repairTarget], LynxRepairMode.SINGLE);
  const rC = pC.createRepairSchedule([bs.repairTarget], [bs.repairTarget], LynxRepairMode.SINGLE);
  rS.gatherFromStripe(sS);
  rC.gatherFromStripe(sC);
  const repS = benchOp(15, bs.iters, pS.shardBytes, () => rS.execute());
  const repC = benchOp(15, bs.iters, pC.shardBytes, () => rC.execute());
  rows.push({
    op: `${bs.label} :: 1-Node Repair`,
    simdMbs: repS.mbs,
    scalMbs: repC.mbs,
    simdUs: repS.medUs,
    scalUs: repC.medUs,
    speedup: repS.mbs / repC.mbs,
  });
  rS.dispose();
  rC.dispose();

  // Multi-erasure full decode benchmark (logical payload = k * S)
  const decS = benchOp(10, Math.max(40, bs.iters >> 1), dataBytes, () => sS.recoverErasures(bs.erased));
  const decC = benchOp(10, Math.max(40, bs.iters >> 1), dataBytes, () => sC.recoverErasures(bs.erased));
  rows.push({
    op: `${bs.label} :: ${bs.erased.length}-Erasure Decode`,
    simdMbs: decS.mbs,
    scalMbs: decC.mbs,
    simdUs: decS.medUs,
    scalUs: decC.medUs,
    speedup: decS.mbs / decC.mbs,
  });

  sS.dispose();
  sC.dispose();
  pS.dispose();
  pC.dispose();
}

// VTC SHA-256 4-lane SIMD128 vs Scalar digest benchmark on Clay 16+4 (20 * 64 KiB = 1.25 MiB hashed)
{
  const cfg = { profile: LynxProfile.CLAY_SHARED16, k: 16, r: 4, l: 0, shardBytes: 65536 };
  const pS = simd.createPlan(cfg, LynxIsa.WASM_SIMD128);
  const pC = scalar.createPlan(cfg, LynxIsa.SCALAR);
  const sS = pS.createStripe();
  const sC = pC.createStripe();
  for (let i = 0; i < pS.k; i++) {
    fillDeterministic(sS.shardView(i), 0x9000 + i);
    sC.shardView(i).set(sS.shardView(i));
  }
  sS.encode();
  sC.encode();
  const totalBytes = pS.k * pS.shardBytes;
  const digS = benchOp(10, 60, totalBytes, () => sS.digest(1n, 1n));
  const digC = benchOp(10, 60, totalBytes, () => sC.digest(1n, 1n));
  rows.push({
    op: "VTC SHA-256 Stripe Digest (16 x 64 KiB)",
    simdMbs: digS.mbs,
    scalMbs: digC.mbs,
    simdUs: digS.medUs,
    scalUs: digC.medUs,
    speedup: digS.mbs / digC.mbs,
  });
  sS.dispose();
  sC.dispose();
  pS.dispose();
  pC.dispose();
}

console.log("\n=== Lynx Node V8 WebAssembly SIMD128 vs. Scalar Benchmark Table ===");
console.log(
  `${"Operation".padEnd(56)} | ${"SIMD128 (MB/s)".padStart(14)} | ${"Scalar (MB/s)".padStart(13)} | ${"SIMD128 (us)".padStart(12)} | ${"Scalar (us)".padStart(11)} | ${"Speedup".padStart(8)}`
);
console.log("-".repeat(129));
for (const r of rows) {
  console.log(
    `${r.op.padEnd(56)} | ${r.simdMbs.toFixed(1).padStart(14)} | ${r.scalMbs.toFixed(1).padStart(13)} | ${r.simdUs.toFixed(1).padStart(12)} | ${r.scalUs.toFixed(1).padStart(11)} | ${(r.speedup.toFixed(2) + "x").padStart(8)}`
  );
}

// Diagonal-MDS Flat-T16: sector bijection + SIMD128 vs Scalar differential parity & 8.6875S repair
{
  assert.equal(LynxLayout.DIAGONAL_MDS, 9);
  for (const L of [1, 4, 16]) {
    const tot = 16 * L;
    for (const nd of [0, 7, 23, 63, 64, 79]) {
      for (let t = 0; t < 16; t++) {
        for (let u = 0; u < L; u++) {
          const ps = flatT16DiagonalLogicalToPhysicalSector(nd, tot, t, u);
          const inv = flatT16DiagonalPhysicalToLogicalSector(nd, tot, ps);
          assert.deepEqual(inv, { plane: t, sector: u });
        }
      }
    }
  }
  const cfg = {
    profile: LynxProfile.TRANSPOSE_FLAT_T16,
    layout: LynxLayout.DIAGONAL_MDS,
    k: 64,
    r: 16,
    l: 0,
    shardBytes: 65536,
  };
  const pS = simd.createPlan(cfg, LynxIsa.WASM_SIMD128);
  const pC = scalar.createPlan(cfg, LynxIsa.SCALAR);
  const sS = pS.createStripe();
  const sC = pC.createStripe();
  for (let i = 0; i < 64; i++) {
    fillDeterministic(sS.shardView(i), 0xD1A6 + i);
    sC.shardView(i).set(sS.shardView(i));
  }
  sS.encode();
  sC.encode();
  for (let i = 64; i < 80; i++) {
    assert.equal(Buffer.compare(Buffer.from(sS.shardView(i)), Buffer.from(sC.shardView(i))), 0);
  }
  assert.equal(sS.verify(), true);
  assert.equal(sC.verify(), true);

  const schedS = pS.createRepairSchedule([11]);
  assert.equal(schedS.logicalBytes, (139 * 65536) / 16);
  assert.equal(schedS.exactExtents.length, 79);
  schedS.gatherFromStripe(sS);
  schedS.execute();
  assert.equal(Buffer.compare(Buffer.from(schedS.dstView), Buffer.from(sS.shardView(11))), 0);
  schedS.dispose();
  sS.dispose();
  sC.dispose();
  pS.dispose();
  pC.dispose();
}

// Full parity verification: recommendProfile, roundShardBytes, wirePack/wireUnpack,
// inspectWire, createPlanFromWire, nodeInfo, planeInfo, repairSizes, rebindSizes,
// rebindIo, RepairOptions.{slow, objective, maxHelpers}, repairBatch, locate, AUTH_PMDS!
for (const [label, lynx, isa] of [
  ["SIMD128", simd, LynxIsa.WASM_SIMD128],
  ["Scalar", scalar, LynxIsa.SCALAR],
]) {
  assert.equal(LYNX_MIN_COST, 1);
  assert.equal(LYNX_MIN_FANOUT, 2);
  assert.equal(LYNX_MIN_TIME, 3);
  assert.equal(LYNX_MIN_BYTES, 4);
  assert.equal(LynxRepairObjective.MIN_BYTES, 4);

  const recObj = lynx.recommendProfile(
    { profile: LynxProfile.AUTO, k: 10, r: 6, shardBytes: 4096 },
    { workload: LynxWorkloadKind.OBJECT, minDistance: 7 },
  );
  assert.equal(recObj.profile, LynxProfile.SHARED16_R6, `${label} recommendProfile object`);

  const recMut = lynx.recommendProfile(
    { profile: LynxProfile.AUTO, k: 10, r: 6, shardBytes: 4096 },
    { workload: LynxWorkloadKind.MUTABLE, minDistance: 7 },
  );
  assert.equal(recMut.profile, LynxProfile.FLAT64_R6, `${label} recommendProfile mutable`);

  const recLrc = lynx.recommendProfile(
    { profile: LynxProfile.AUTO, k: 12, l: 2, r: 3, shardBytes: 4096 },
    { workload: LynxWorkloadKind.MUTABLE, requireCaps: LynxCap.AUTH_PMDS },
  );
  assert.equal(recLrc.profile, LynxProfile.LRC_MR2_GF8, `${label} recommendProfile LRC_MR2`);
  assert.equal(lynx.roundShardBytes(recLrc, 300), 320, `${label} roundShardBytes`);

  const desc = lynx.describe(recLrc, isa);
  const hdr = lynx.wireUnpack(desc.wire);
  assert.equal(hdr.profile, LynxProfile.LRC_MR2_GF8);
  const repacked = lynx.wirePack(hdr);
  assert.equal(Buffer.compare(Buffer.from(repacked), Buffer.from(desc.wire)), 0, `${label} wirePack`);
  const inspected = lynx.inspectWire(repacked, isa);
  assert.equal(Buffer.compare(Buffer.from(inspected.wireHash), Buffer.from(desc.wireHash)), 0, `${label} inspectWire`);

  const plan = lynx.createPlanFromWire(repacked, isa);
  assert.equal(plan.nodeInfo(0).kind, LynxNodeKind.DATA);
  assert.equal(plan.nodeInfo(12).kind, LynxNodeKind.LOCAL);
  assert.equal(plan.nodeInfo(14).kind, LynxNodeKind.GLOBAL);
  assert.equal(plan.planeInfo(0, 0).length, 4096);

  const st1 = plan.createStripe();
  const st2 = plan.createStripe();
  for (let i = 0; i < 12; i++) {
    fillDeterministic(st1.shardView(i), 0x5100 + i);
    fillDeterministic(st2.shardView(i), 0x6200 + i);
  }
  st1.encode();
  st2.encode();
  const orig1_0 = st1.shardView(0).slice();
  const orig2_0 = st2.shardView(0).slice();

  const rSizes = plan.repairSizes([0], [0], {
    slow: [1],
    objective: LynxRepairObjective.MIN_COST,
    maxHelpers: 6,
  });
  assert.ok(rSizes.storageBytes > 0, `${label} repairSizes`);

  const sched = plan.createRepairSchedule([0], [0], {
    slow: [1],
    objective: LynxRepairObjective.MIN_COST,
    maxHelpers: 6,
  });
  const rbSizes = plan.rebindSizes(sched, { policy: LynxIoPolicyMode.DEVICE, sectorBytes: 4096 });
  assert.ok(rbSizes.storageBytes > 0, `${label} rebindSizes`);
  const rebound = sched.rebindIo({ policy: LynxIoPolicyMode.DEVICE, sectorBytes: 4096 });
  assert.equal(
    Buffer.compare(Buffer.from(rebound.recipeHash), Buffer.from(sched.recipeHash)),
    0,
    `${label} rebindIo preserves recipeHash`,
  );

  // Batch repair across two independent stripes
  const outBuf1 = lynx.allocAligned(4096);
  const outBuf2 = lynx.allocAligned(4096);
  const statuses = plan.repairBatch(rebound, [
    { stripe: st1, outputs: [outBuf1] },
    { stripe: st2, outputs: [outBuf2] },
  ]);
  assert.deepEqual(Array.from(statuses), [0, 0], `${label} repairBatch statuses`);
  assert.equal(Buffer.compare(Buffer.from(outBuf1.view), Buffer.from(orig1_0)), 0, `${label} batch out1`);
  assert.equal(Buffer.compare(Buffer.from(outBuf2.view), Buffer.from(orig2_0)), 0, `${label} batch out2`);
  outBuf1.free();
  outBuf2.free();
  rebound.dispose();
  sched.dispose();

  // locate + verify(auth) + AUTH_PMDS beyond-half-distance recovery (2 erasures + 1 silent error on d=5 MR-LRC)
  const digest = st1.digest(88n, 4n);
  const auth = { stripeId: 88n, generation: 4n, expectedDigest: digest };
  assert.equal(st1.verify(auth), true, `${label} verify(auth)`);

  const orig1_1 = st1.shardView(1).slice();
  const orig1_5 = st1.shardView(5).slice();
  st1.shardView(5)[17] ^= 0x7b;
  assert.equal(st1.verify(auth), false, `${label} verify(auth) detects silent error`);

  const loc = st1.locate([], 1, LynxEcMode.BOUNDED_DISTANCE);
  assert.equal(loc.errors, 1);
  assert.deepEqual(loc.errorNodes, [5]);

  st1.shardView(0).fill(0xee);
  st1.shardView(1).fill(0xdd);
  const rep = st1.correctErrors([0, 1], 1, LynxEcMode.AUTH_PMDS, auth);
  assert.equal(rep.authenticated, true, `${label} AUTH_PMDS authenticated`);
  assert.equal(rep.errors, 1);
  assert.deepEqual(rep.errorNodes, [5]);
  assert.equal(Buffer.compare(Buffer.from(st1.shardView(0)), Buffer.from(orig1_0)), 0);
  assert.equal(Buffer.compare(Buffer.from(st1.shardView(1)), Buffer.from(orig1_1)), 0);
  assert.equal(Buffer.compare(Buffer.from(st1.shardView(5)), Buffer.from(orig1_5)), 0);

  // Adversarial WASM FFI regression checks:
  // 1) Cross-plan stripe with same n (17) but smaller shardBytes (1024 vs 4096) & disposed stripe in repairBatch
  const smallPlan = lynx.createPlan({ profile: LynxProfile.LRC_MR2_GF8, k: 12, l: 2, r: 3, shardBytes: 1024 });
  const smallStripe = smallPlan.createStripe();
  const advSched = plan.createRepairSchedule([0], [0]);
  const advOut = lynx.allocAligned(4096);
  assert.throws(
    () => plan.repairBatch(advSched, [{ stripe: smallStripe, outputs: [advOut] }]),
    RangeError,
    `${label} cross-plan stripe in repairBatch must throw RangeError`
  );
  smallStripe.dispose();
  assert.throws(
    () => plan.repairBatch(advSched, [{ stripe: smallStripe, outputs: [advOut] }]),
    TypeError,
    `${label} disposed stripe in repairBatch must throw TypeError`
  );
  advOut.free();
  advSched.dispose();
  smallPlan.dispose();

  // 2) wirePack strict uint16/uint32 bounds (no silent & 0xffff or >>> 0 wrap)
  const unpacked = lynx.wireUnpack(plan.info.wire);
  assert.throws(() => lynx.wirePack({ ...unpacked, profile: 0x10000 + unpacked.profile }), RangeError);
  assert.throws(() => lynx.wirePack({ ...unpacked, wireVersion: 0x10001 }), RangeError);
  assert.throws(() => lynx.wirePack({ ...unpacked, k: -1 }), RangeError);
  assert.throws(() => lynx.wirePack({ ...unpacked, k: 2 ** 32 }), RangeError);
  assert.throws(() => lynx.wirePack({ ...unpacked, alpha: NaN }), RangeError);

  // 3) createPlanFromWire when wire is a Uint8Array view directly overlapping _scratchPtr + 64..128
  const scratchOverlapView = new Uint8Array(lynx.memory.buffer, lynx._scratchPtr + 64, 64);
  scratchOverlapView.set(plan.info.wire);
  const fromOverlapPlan = lynx.createPlanFromWire(scratchOverlapView);
  assert.equal(fromOverlapPlan.n, plan.n, `${label} createPlanFromWire scratch-overlap resilience`);
  fromOverlapPlan.dispose();

  // 4) Non-plain-object ioPolicy / methodOrOptions rejection
  assert.throws(() => plan.createRepairSchedule([0], [0], { ioPolicy: 123 }), TypeError);
  assert.throws(() => plan.createRepairSchedule([0], [0], [1]), TypeError);

  st1.dispose();
  st2.dispose();
  plan.dispose();
}

simd.dispose();
scalar.dispose();
relaxed?.dispose();
