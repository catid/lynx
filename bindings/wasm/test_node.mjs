#!/usr/bin/env node
/**
 * Lynx WebAssembly SIMD128 vs Scalar Verification & Node V8 Benchmark Suite.
 *
 * Usage: node bindings/wasm/test_node.mjs <build_wasm_dir>
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import {
  LYNX_ABI_VERSION,
  LynxIsa,
  LynxProfile,
  LynxRepairMode,
  loadLynxWasm,
} from "./lynx.mjs";

const wasmDir = path.resolve(process.argv[2] ?? "build-wasm");
const simdPath = path.join(wasmDir, "lynx_simd128.wasm");
const scalarPath = path.join(wasmDir, "lynx_scalar.wasm");

assert.ok(fs.existsSync(simdPath), `Missing ${simdPath}`);
assert.ok(fs.existsSync(scalarPath), `Missing ${scalarPath}`);

const simdBytes = fs.readFileSync(simdPath);
const scalarBytes = fs.readFileSync(scalarPath);

const simdMod = new WebAssembly.Module(simdBytes);
const scalarMod = new WebAssembly.Module(scalarBytes);

// 1. Verify zero imports & exact 40 LYNX_2.0 C ABI + malloc + free exports.
assert.deepEqual(WebAssembly.Module.imports(simdMod), [], "lynx_simd128.wasm must have 0 imports");
assert.deepEqual(WebAssembly.Module.imports(scalarMod), [], "lynx_scalar.wasm must have 0 imports");

const simdExports = WebAssembly.Module.exports(simdMod).map((e) => e.name).sort();
const scalarExports = WebAssembly.Module.exports(scalarMod).map((e) => e.name).sort();
assert.deepEqual(simdExports, scalarExports, "SIMD128 and Scalar export sets must match identically");
const lynxFnCount = simdExports.filter((n) => n.startsWith("lynx_")).length;
assert.equal(lynxFnCount, 40, `Expected exact 40 lynx_* C ABI exports, got ${lynxFnCount}`);
assert.ok(simdExports.includes("malloc") && simdExports.includes("free") && simdExports.includes("memory"));

const simd = await loadLynxWasm(simdMod);
const scalar = await loadLynxWasm(scalarMod);

assert.equal(simd.abiVersion, LYNX_ABI_VERSION);
assert.equal(scalar.abiVersion, LYNX_ABI_VERSION);
assert.equal(simd.detectedIsa, LynxIsa.WASM_SIMD128, "SIMD128 build must detect LYNX_ISA_WASM_SIMD128 (8)");
assert.equal(scalar.detectedIsa, LynxIsa.SCALAR, "Scalar build must detect LYNX_ISA_SCALAR (1)");

console.log(
  `[Lynx WASM] Loaded zero-import modules: lynx_simd128.wasm (${simdBytes.length.toLocaleString()} B, ISA=${simd.detectedIsa}) ` +
  `& lynx_scalar.wasm (${scalarBytes.length.toLocaleString()} B, ISA=${scalar.detectedIsa}), exports=${lynxFnCount}/40 LYNX_2.0`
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

  sSimd.dispose();
  sScal.dispose();
  pSimd.dispose();
  pScal.dispose();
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

simd.dispose();
scalar.dispose();
