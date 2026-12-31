/**
 * Zero-copy WebAssembly ESM bindings for Lynx (LYNX_2.0 C11 ABI).
 *
 * Compatible with Browser, Web Worker, Cloudflare Worker, Deno, Bun, and Node V8.
 * Zero host imports, zero SharedArrayBuffer requirement, zero hot-path allocations.
 */

export const LYNX_ABI_VERSION = 0x00020000;
export const LYNX_ALIGNMENT = 64;
export const LYNX_HASH_BYTES = 32;
export const LYNX_WIRE_BYTES = 64;

export const LynxProfile = Object.freeze({
  AUTO: 0,
  CLAY_SHARED16: 101,
  SHARED16_R6: 105,
  FLAT64_R6: 106,
  TRANSPOSE_FLAT_T16: 230,
  LRC_MR_SUMRANK: 300,
  LRC_MR2_GF8: 311,
  LRC_MR3_GF8: 312,
});

export const LynxLayout = Object.freeze({
  AUTO: 0,
  LINEAR: 1,
  SHARED_ROTATE: 7,
  CIRCULAR_INTERLEAVED: 8,
  DIAGONAL_MDS: 9,
});

function isU16Int(x) {
  return typeof x === "number" && Number.isInteger(x) && x >= 0 && x <= 0xFFFF;
}

function isU32Int(x) {
  return typeof x === "number" && Number.isInteger(x) && x >= 0 && x <= 0xFFFFFFFF;
}

function isPlainObject(x) {
  return typeof x === "object" && x !== null && !Array.isArray(x) && !ArrayBuffer.isView(x);
}

function parseU64BigInt(val, label) {
  if (typeof val === "bigint") {
    if (val < 0n || val > 0xFFFFFFFFFFFFFFFFn) {
      throw new RangeError(`${label} out of uint64 range: ${val}`);
    }
    return val;
  }
  if (typeof val === "number") {
    if (!Number.isSafeInteger(val) || val < 0) {
      throw new RangeError(`${label} must be a non-negative safe integer or bigint: ${val}`);
    }
    return BigInt(val);
  }
  throw new TypeError(`${label} must be a number or bigint`);
}

function parseStripeLow4(stripeId) {
  if (typeof stripeId === "bigint") {
    if (stripeId < 0n || stripeId > 0xFFFFFFFFFFFFFFFFn) return -1;
    return Number(stripeId & 15n) >>> 0;
  }
  if (typeof stripeId === "number") {
    if (!Number.isSafeInteger(stripeId) || stripeId < 0) return -1;
    return Number(BigInt(stripeId) & 15n) >>> 0;
  }
  return -1;
}

export function lrcLogicalToRingSlot(k, l, r, logicalNode) {
  if (!isU32Int(k) || !isU32Int(l) || !isU32Int(r) || !isU32Int(logicalNode)) {
    return 0xFFFFFFFF;
  }
  const ku = k >>> 0, lu = l >>> 0, ru = r >>> 0, nu = logicalNode >>> 0;
  const n = ku + lu + ru;
  if (lu === 0 || ru === 0 || ku < lu || (ku % lu) !== 0 || n > 256 || nu >= n) return 0xFFFFFFFF;
  if (nu < ku) {
    const gData = (ku / lu) >>> 0;
    const g = (nu / gData) >>> 0;
    const pos = nu % gData;
    return (pos * lu + g) >>> 0;
  }
  return nu;
}

export function lrcRingSlotToLogical(k, l, r, ringSlot) {
  if (!isU32Int(k) || !isU32Int(l) || !isU32Int(r) || !isU32Int(ringSlot)) {
    return 0xFFFFFFFF;
  }
  const ku = k >>> 0, lu = l >>> 0, ru = r >>> 0, su = ringSlot >>> 0;
  const n = ku + lu + ru;
  if (lu === 0 || ru === 0 || ku < lu || (ku % lu) !== 0 || n > 256 || su >= n) return 0xFFFFFFFF;
  if (su < ku) {
    const gData = (ku / lu) >>> 0;
    const g = su % lu;
    const pos = (su / lu) >>> 0;
    return (g * gData + pos) >>> 0;
  }
  return su;
}

export function flatT16LogicalToPhysicalSlot(logicalNode, stripeId) {
  if (!isU32Int(logicalNode) || logicalNode >= 80) return 0xFFFFFFFF;
  let s = parseStripeLow4(stripeId);
  if (s < 0) return 0xFFFFFFFF;
  const nu = logicalNode >>> 0;
  if (nu >= 64) return nu;
  let a = (1 + (nu >>> 4)) >>> 0;
  let p = 0;
  for (let bit = 0; bit < 4; bit++) {
    if ((s & 1) !== 0) p ^= a;
    s >>>= 1;
    a <<= 1;
    if ((a & 16) !== 0) a ^= 0x13;
  }
  return ((nu & 0x30) | ((nu & 15) ^ (p & 15))) >>> 0;
}

export function flatT16PhysicalToLogicalSlot(physicalSlot, stripeId) {
  return flatT16LogicalToPhysicalSlot(physicalSlot, stripeId);
}

export function flatT16DiagonalLogicalToPhysicalSector(node, totalSectors, logicalPlane, planeSector) {
  if (!isU32Int(node) || !isU32Int(totalSectors) || !isU32Int(logicalPlane) || !isU32Int(planeSector)) {
    return 0xFFFFFFFF;
  }
  const nu = node >>> 0, tot = totalSectors >>> 0, tu = logicalPlane >>> 0, uu = planeSector >>> 0;
  if (nu >= 80 || tot < 16 || (tot & 15) !== 0 || tu >= 16) return 0xFFFFFFFF;
  const L = tot >>> 4;
  if (uu >= L) return 0xFFFFFFFF;
  const a = nu >= 64 ? 0 : (1 + (nu >>> 4));
  const g = nu & 15;
  const delta = Math.floor((a * L) / 5) >>> 0;
  const pu = uu + delta >= L ? (uu + delta - L) : (uu + delta);
  return (((tu ^ g) * L) + pu) >>> 0;
}

export function flatT16DiagonalPhysicalToLogicalSector(node, totalSectors, physicalSector) {
  if (!isU32Int(node) || !isU32Int(totalSectors) || !isU32Int(physicalSector)) {
    return null;
  }
  const nu = node >>> 0, tot = totalSectors >>> 0, psu = physicalSector >>> 0;
  if (nu >= 80 || tot < 16 || (tot & 15) !== 0 || psu >= tot) return null;
  const L = tot >>> 4;
  const a = nu >= 64 ? 0 : (1 + (nu >>> 4));
  const g = nu & 15;
  const b = (psu / L) >>> 0;
  const pu = (psu % L) >>> 0;
  const delta = Math.floor((a * L) / 5) >>> 0;
  const sector = (pu >= delta ? (pu - delta) : (pu + L - delta)) >>> 0;
  return { plane: (b ^ g) >>> 0, sector };
}

export const LynxIsa = Object.freeze({
  AUTO: 0,
  SCALAR: 1,
  SSSE3: 2,
  AVX2: 3,
  AVX2_GFNI: 4,
  AVX512: 5,
  AVX512_GFNI: 6,
  NEON: 7,
  WASM_SIMD128: 8,
});

export const LynxOp = Object.freeze({
  ENCODE: 1,
  REPAIR: 2,
  VERIFY: 5,
  LOCATE: 6,
  CORRECT: 7,
  DIGEST: 13,
});

export const LynxRepairMode = Object.freeze({
  AUTO: 0,
  SINGLE: 1,
  PAIR: 2,
  FULL: 4,
  LOCAL_GROUP: 6,
  MULTI: 8,
});

export const LynxEcMode = Object.freeze({
  BOUNDED_DISTANCE: 0,
  AUTH_PMDS: 2,
});

export const LYNX_MIN_COST = 1;
export const LYNX_MIN_FANOUT = 2;
export const LYNX_MIN_TIME = 3;
export const LYNX_MIN_BYTES = 4;

export const LynxRepairObjective = Object.freeze({
  AUTO: 0,
  MIN_COST: LYNX_MIN_COST,
  MIN_FANOUT: LYNX_MIN_FANOUT,
  MIN_TIME: LYNX_MIN_TIME,
  MIN_BYTES: LYNX_MIN_BYTES,
});

export const LynxWorkloadKind = Object.freeze({
  AUTO: 0,
  OBJECT: 1,
  MUTABLE: 2,
  ARCHIVE: 3,
});

export const LynxNodeKind = Object.freeze({
  DATA: 1,
  LOCAL: 2,
  GLOBAL: 3,
});

export const LynxIoPolicyMode = Object.freeze({
  EXACT: 0,
  DEVICE: 1,
});

export const LynxTrust = Object.freeze({
  TRUST_INPUTS: 1,
  REQUIRE_LEAVES: 2,
});

export const LynxCap = Object.freeze({
  MDS: 1n << 0n,
  MR: 1n << 1n,
  BDD: 1n << 11n,
  AUTH_PMDS: 1n << 13n,
  LEAVES: 1n << 14n,
});

export const LYNX_EC_MAX_RADIUS = 0xffffffff;

function readCString(memBuf, ptr) {
  const p = ptr >>> 0;
  if (!p) return "";
  const u8 = new Uint8Array(memBuf);
  let end = p;
  while (end < u8.length && u8[end] !== 0) end++;
  let s = "";
  for (let i = p; i < end; i++) s += String.fromCharCode(u8[i]);
  return s;
}

function writeMaskAt(dv, byteOffset, nodes) {
  for (let w = 0; w < 4; w++) dv.setBigUint64(byteOffset + w * 8, 0n, true);
  if (nodes === null || nodes === undefined) return;
  if (!Array.isArray(nodes) && (!ArrayBuffer.isView(nodes) || nodes instanceof DataView)) {
    throw new TypeError("Node list must be an Array or TypedArray");
  }
  for (let i = 0; i < nodes.length; i++) {
    const raw = nodes[i];
    if (!isU32Int(raw) || raw >= 256) {
      throw new RangeError(`Node index out of range: ${raw}`);
    }
    const idx = raw >>> 0;
    const wordOff = byteOffset + ((idx >>> 6) * 8);
    const prev = dv.getBigUint64(wordOff, true);
    dv.setBigUint64(wordOff, prev | (1n << BigInt(idx & 63)), true);
  }
}

function readMaskNodes(dv, byteOffset) {
  const out = [];
  for (let w = 0; w < 4; w++) {
    let word = dv.getBigUint64(byteOffset + w * 8, true);
    let bit = 0;
    while (word !== 0n) {
      if ((word & 1n) !== 0n) out.push(w * 64 + bit);
      word >>= 1n;
      bit++;
    }
  }
  return out;
}

function bytes32Equal(a, b) {
  if (!(a instanceof Uint8Array) || !(b instanceof Uint8Array) || a.length !== 32 || b.length !== 32) {
    return false;
  }
  for (let i = 0; i < 32; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export class LynxError extends Error {
  constructor(code, message, op) {
    super(`Lynx ${op} failed (${code}): ${message}`);
    this.name = "LynxError";
    this.code = code;
  }
}

/**
 * 64-byte aligned zero-copy slice inside WebAssembly linear memory.
 */
export class LynxBuffer {
  constructor(lynx, ptr, byteLength) {
    this._lynx = lynx;
    this.ptr = ptr >>> 0;
    this.byteLength = byteLength >>> 0;
    this._cachedBuf = null;
    this._cachedView = null;
  }

  /** Zero-copy Uint8Array view into wasm.memory.buffer (auto-refreshes if memory grows). */
  get view() {
    if (this.ptr === 0) {
      throw new Error("LynxBuffer has been freed");
    }
    const buf = this._lynx.memory.buffer;
    if (this._cachedBuf !== buf) {
      this._cachedBuf = buf;
      this._cachedView = new Uint8Array(buf, this.ptr, this.byteLength);
    }
    return this._cachedView;
  }

  free() {
    if (this.ptr !== 0) {
      this._lynx.exports.lynx_free_aligned(this.ptr);
      this.ptr = 0;
      this._cachedBuf = null;
      this._cachedView = null;
    }
  }
}

/**
 * Pre-allocated sub-shard repair schedule & zero-copy flat I/O buffers.
 */
export class LynxRepairSchedule {
  constructor(plan, schedPtr, info, workspaceBytes) {
    this.plan = plan;
    this._lynx = plan._lynx;
    this.ptr = schedPtr >>> 0;
    if (this.ptr !== 0) {
      this.plan._openSchedules += 1;
    }
    this.objective = info.objective;
    this.method = info.method;
    this.maxHelpers = info.maxHelpers;
    this.trust = info.trust;
    this.helperCount = info.helperCount;
    this.readCount = info.readCount;
    this.helpers = info.helpers;
    this.logicalBytes = info.logicalBytes;
    this.physicalBytes = info.physicalBytes;
    this.overreadBytes = info.overreadBytes;
    this.outputBytes = info.outputBytes;
    this.exactExtents = info.exactExtents;
    this.sourceExtents = info.sourceExtents;
    this.outputExtents = info.outputExtents;
    this.wireHash = info.wireHash;
    this.recipeHash = info.recipeHash;
    this.bindingHash = info.bindingHash;
    this.srcBuffer = null;
    this.dstBuffer = null;
    this._workspace = null;
    this._workspaceBytes = workspaceBytes >>> 0;
    this._flatIoBuf = null;

    try {
      this.srcBuffer = this._lynx.allocAligned(Math.max(64, this.physicalBytes));
      this.dstBuffer = this._lynx.allocAligned(Math.max(64, this.outputBytes));
      this._workspace = workspaceBytes > 0 ? this._lynx.allocAligned(workspaceBytes) : null;

      // Pre-allocate lynx_flat_io_t (44B at +0), binding_hash (32B at +64),
      // input_pieces (32B each at +96) in LYNX_SOURCE_SLOTS order, and output_pieces (32B each).
      const inCnt = this.sourceExtents.length;
      const outCnt = this.outputExtents.length;
      const bindingOff = 64;
      const inPiecesOff = 96;
      const outPiecesOff = inPiecesOff + inCnt * 32;
      this._flatIoBuf = this._lynx.allocAligned(outPiecesOff + outCnt * 32 + 64);
      const base = this._flatIoBuf.ptr;
      new Uint8Array(this._lynx.memory.buffer, base + bindingOff, LYNX_HASH_BYTES).set(this.bindingHash);
      const dv = this._lynx._dv();
      let inBufOff = 0;
      for (let i = 0; i < inCnt; i++) {
        const pp = base + inPiecesOff + i * 32;
        const len = this.sourceExtents[i].len;
        dv.setUint32(pp + 0, i, true);
        dv.setUint32(pp + 4, 0, true);
        dv.setBigUint64(pp + 8, 0n, true);
        dv.setBigUint64(pp + 16, BigInt(inBufOff), true);
        dv.setBigUint64(pp + 24, BigInt(len), true);
        inBufOff += len;
      }
      let outBufOff = 0;
      for (let i = 0; i < outCnt; i++) {
        const pp = base + outPiecesOff + i * 32;
        const len = this.outputExtents[i].len;
        dv.setUint32(pp + 0, i, true);
        dv.setUint32(pp + 4, 0, true);
        dv.setBigUint64(pp + 8, 0n, true);
        dv.setBigUint64(pp + 16, BigInt(outBufOff), true);
        dv.setBigUint64(pp + 24, BigInt(len), true);
        outBufOff += len;
      }
      dv.setUint32(base + 0, 1, true); // LYNX_SOURCE_SLOTS
      dv.setUint32(base + 4, 0, true);
      dv.setUint32(base + 8, base + bindingOff, true);
      dv.setUint32(base + 12, this.srcBuffer.ptr, true);
      dv.setUint32(base + 16, this.physicalBytes, true);
      dv.setUint32(base + 20, inCnt > 0 ? base + inPiecesOff : 0, true);
      dv.setUint32(base + 24, inCnt, true);
      dv.setUint32(base + 28, this.dstBuffer.ptr, true);
      dv.setUint32(base + 32, this.outputBytes, true);
      dv.setUint32(base + 36, outCnt > 0 ? base + outPiecesOff : 0, true);
      dv.setUint32(base + 40, outCnt, true);
    } catch (err) {
      this.dispose();
      throw err;
    }
  }

  _ensureLive() {
    if (this.ptr === 0 || !this.srcBuffer || !this.dstBuffer || !this._flatIoBuf) {
      throw new Error("LynxRepairSchedule has been disposed");
    }
    if (!this.plan || this.plan.ptr === 0) {
      throw new Error("Parent LynxPlan has been disposed");
    }
    this._lynx._ensureLive();
  }

  get srcView() {
    this._ensureLive();
    return this.srcBuffer.view.subarray(0, this.physicalBytes);
  }

  get dstView() {
    this._ensureLive();
    return this.dstBuffer.view.subarray(0, this.outputBytes);
  }

  /** Gather exact helper sub-shard slices from a LynxStripe into srcBuffer in WASM memory. */
  gatherFromStripe(stripe) {
    this._ensureLive();
    if (
      !(stripe instanceof LynxStripe) ||
      stripe._lynx !== this._lynx ||
      !stripe._shardBufs ||
      !stripe._meta ||
      !stripe.plan ||
      stripe.plan.ptr === 0
    ) {
      throw new TypeError("gatherFromStripe requires a live LynxStripe from the same LynxWasm module");
    }
    if (
      stripe.plan !== this.plan &&
      (stripe.n !== this.plan.n ||
       stripe.k !== this.plan.k ||
       stripe.shardBytes !== this.plan.shardBytes ||
       !bytes32Equal(stripe.plan.info.wireHash, this.plan.info.wireHash))
    ) {
      throw new RangeError("gatherFromStripe stripe plan/geometry/shardBytes mismatch with repair schedule");
    }
    const mem = new Uint8Array(this._lynx.memory.buffer);
    const dstBase = this.srcBuffer.ptr;
    const dstCap = this.srcBuffer.byteLength;
    let writeOff = 0;
    const exts = this.sourceExtents;
    for (let i = 0; i < exts.length; i++) {
      const e = exts[i];
      if (!Number.isInteger(e.node) || e.node < 0 || e.node >= stripe.n) {
        throw new RangeError(`Extent node ${e.node} out of bounds for stripe n=${stripe.n}`);
      }
      const sb = stripe._shardBufs[e.node];
      if (!sb || sb.ptr === 0) {
        throw new Error(`Stripe shard ${e.node} buffer has been freed`);
      }
      if (!Number.isSafeInteger(e.off) || !Number.isSafeInteger(e.len) || e.off < 0 || e.len < 0 || e.off + e.len > sb.byteLength) {
        throw new RangeError(`Extent [${e.off}, ${e.off + e.len}) exceeds shardBytes ${sb.byteLength}`);
      }
      if (writeOff + e.len > dstCap) {
        throw new RangeError(`Extent write [${writeOff}, ${writeOff + e.len}) exceeds srcBuffer capacity ${dstCap}`);
      }
      const shardPtr = sb.ptr + e.off;
      mem.copyWithin(dstBase + writeOff, shardPtr, shardPtr + e.len);
      writeOff += e.len;
    }
  }

  /** Execute sub-shard repair with zero allocations. */
  execute() {
    this._ensureLive();
    const wsPtr = this._workspace ? this._workspace.ptr : 0;
    const rc = this._lynx.exports.lynx_repair_flat(
      this.plan.ptr,
      this.ptr,
      this._flatIoBuf.ptr,
      wsPtr,
      this._workspaceBytes,
      0,
    );
    this._lynx._check(rc, "lynx_repair_flat");
  }

  /** Rebind this schedule's logical repair recipe to a new I/O policy (zero re-solving). */
  rebindIo(ioPolicy = null) {
    this._ensureLive();
    return this.plan._rebindSchedule(this, ioPolicy);
  }

  dispose() {
    if (this._flatIoBuf) { this._flatIoBuf.free(); this._flatIoBuf = null; }
    if (this._workspace) { this._workspace.free(); this._workspace = null; }
    if (this.dstBuffer) { this.dstBuffer.free(); this.dstBuffer = null; }
    if (this.srcBuffer) { this.srcBuffer.free(); this.srcBuffer = null; }
    if (this.ptr !== 0) {
      this._lynx.exports.lynx_schedule_destroy(this.ptr);
      this.ptr = 0;
      if (this.plan && this.plan._openSchedules > 0) {
        this.plan._openSchedules -= 1;
      }
    }
  }
}

/**
 * Zero-copy pre-allocated stripe arena for hot-path encode / verify / recover / correct / digest.
 */
export class LynxStripe {
  constructor(plan) {
    if (!(plan instanceof LynxPlan)) {
      throw new TypeError("LynxStripe requires a live LynxPlan");
    }
    plan._ensureLive();
    this.plan = plan;
    this._lynx = plan._lynx;
    this.k = plan.k;
    this.n = plan.n;
    this.m = plan.n - plan.k;
    this.shardBytes = plan.shardBytes;
    this._shardBufs = null;
    this._workspace = null;
    this._workspaceBytes = 0;
    this._meta = null;

    try {
      // Allocate all N shards as 64-byte aligned buffers inside WASM linear memory.
      this._shardBufs = new Array(this.n).fill(null);
      for (let i = 0; i < this.n; i++) {
        this._shardBufs[i] = this._lynx.allocAligned(this.shardBytes);
      }

      // Query direct-pointer (0-piece) workspace across ENCODE, VERIFY, and DIGEST;
      // size CORRECT lazily on recoverErasures (errorBudget = 0) / correctErrors.
      let maxWs = 64;
      for (const op of [LynxOp.ENCODE, LynxOp.VERIFY, LynxOp.DIGEST]) {
        const ws = plan.requirements(op, 0, 0, 0).workspaceBytes;
        if (ws > maxWs) maxWs = ws;
      }
      this._workspace = this._lynx.allocAligned(maxWs);
      this._workspaceBytes = maxWs;

      // Pre-allocate pointer arrays + scratch ABI structs (supports up to LYNX_MAX_NODES = 256, zero hot-path allocs):
      //   [0..1024):    data_ptrs
      //   [1024..2048): parity_ptrs
      //   [2048..3072): all_ptrs
      //   [3072..3104): lynx_mask_t (32B)
      //   [3136..3176): lynx_ec_request_t (40B)
      //   [3200..3288): lynx_ec_result_t (88B)
      //   [3328..3356): lynx_in_t (28B)
      //   [3360..3392): lynx_exec_t (32B)
      //   [3392..3424): lynx_hash_t (32B)
      //   [3424..3452): lynx_in_t (28B, all n shards for locate)
      //   [3456..3520): lynx_integrity_t (64B for verify / locate / correctErrors)
      //   [3584..3584+n*8): lynx_ro_t[n] (8B each)
      this._meta = this._lynx.allocAligned(3584 + this.n * 8);
      const base = this._meta.ptr;
      const dv = this._lynx._dv();
      for (let i = 0; i < this.k; i++) {
        dv.setUint32(base + i * 4, this._shardBufs[i].ptr, true);
      }
      for (let i = 0; i < this.m; i++) {
        dv.setUint32(base + 1024 + i * 4, this._shardBufs[this.k + i].ptr, true);
      }
      for (let i = 0; i < this.n; i++) {
        dv.setUint32(base + 2048 + i * 4, this._shardBufs[i].ptr, true);
        // lynx_ro_t[i] = { data, bytes }
        dv.setUint32(base + 3584 + i * 8, this._shardBufs[i].ptr, true);
        dv.setUint32(base + 3584 + i * 8 + 4, this.shardBytes, true);
      }
      // Pre-populate lynx_in_t for lynx_digest (EXACT_SLOTS = 0, buffers = ro_t[0..k), count = k)
      dv.setUint32(base + 3328 + 0, 0, true);
      dv.setUint32(base + 3328 + 4, 0, true); // LYNX_EXACT_SLOTS
      dv.setUint32(base + 3328 + 8, base + 3584, true);
      dv.setUint32(base + 3328 + 12, this.k, true);
      dv.setUint32(base + 3328 + 16, 0, true);
      dv.setUint32(base + 3328 + 20, 0, true);
      dv.setUint32(base + 3328 + 24, 0, true);

      // Pre-populate lynx_in_t for lynx_locate (EXACT_SLOTS = 0, buffers = ro_t[0..n), count = n)
      dv.setUint32(base + 3424 + 0, 0, true);
      dv.setUint32(base + 3424 + 4, 0, true);
      dv.setUint32(base + 3424 + 8, base + 3584, true);
      dv.setUint32(base + 3424 + 12, this.n, true);
      dv.setUint32(base + 3424 + 16, 0, true);
      dv.setUint32(base + 3424 + 20, 0, true);
      dv.setUint32(base + 3424 + 24, 0, true);

      // Pre-populate lynx_exec_t for 1-worker workspace execution
      dv.setUint32(base + 3360 + 0, 0, true);
      dv.setUint32(base + 3360 + 4, 1, true); // workers = 1
      dv.setUint32(base + 3360 + 8, this._workspace.ptr, true);
      dv.setUint32(base + 3360 + 12, this._workspaceBytes, true);
      dv.setUint32(base + 3360 + 16, 0, true);
      dv.setUint32(base + 3360 + 20, 0, true);
      dv.setUint32(base + 3360 + 24, 0, true);
      dv.setUint32(base + 3360 + 28, 0, true);
    } catch (err) {
      this.dispose();
      throw err;
    }
  }

  _ensureLive() {
    if (!this._meta || !this._workspace || !this._shardBufs) {
      throw new Error("LynxStripe has been disposed");
    }
    if (!this.plan || this.plan.ptr === 0) {
      throw new Error("Parent LynxPlan has been disposed");
    }
    this._lynx._ensureLive();
  }

  /** Zero-copy Uint8Array view into shard i (0 <= i < n). */
  shardView(index) {
    this._ensureLive();
    if (!Number.isInteger(index) || index < 0 || index >= this.n) {
      throw new RangeError(`Invalid shard index: ${index}`);
    }
    return this._shardBufs[index].view;
  }

  /** Encode k data shards into n-k parity shards (zero allocations). */
  encode() {
    this._ensureLive();
    const base = this._meta.ptr;
    const rc = this._lynx.exports.lynx_encode_shards(
      this.plan.ptr,
      base,
      base + 1024,
      this._workspace.ptr,
      this._workspaceBytes,
      0,
    );
    this._lynx._check(rc, "lynx_encode_shards");
  }

  _bindStripeAuth(auth) {
    const base = this._meta.ptr;
    const dv = this._lynx._dv();
    if (!auth) {
      dv.setUint32(base + 3360 + 24, 0, true);
      return 0;
    }
    if (!isPlainObject(auth) || !(auth.expectedDigest instanceof Uint8Array) || auth.expectedDigest.length !== LYNX_HASH_BYTES) {
      throw new TypeError("StripeAuth requires { stripeId, generation, expectedDigest: Uint8Array(32) }");
    }
    const sid = parseU64BigInt(auth.stripeId ?? 1n, "auth.stripeId");
    const gen = parseU64BigInt(auth.generation ?? 1n, "auth.generation");
    const authPtr = base + 3456;
    dv.setUint32(authPtr + 0, 0, true);
    dv.setUint32(authPtr + 4, 1, true); // LYNX_STRIPE_SHA256
    dv.setBigUint64(authPtr + 8, sid, true);
    dv.setBigUint64(authPtr + 16, gen, true);
    new Uint8Array(this._lynx.memory.buffer, authPtr + 24, LYNX_HASH_BYTES).set(auth.expectedDigest);
    dv.setUint32(authPtr + 56, 0, true);
    dv.setUint32(authPtr + 60, 0, true);
    dv.setUint32(base + 3360 + 24, authPtr, true);
    return base + 3360;
  }

  /** Verify stripe parity consistency (and optional StripeAuth digest); returns true if valid, false if corrupted. */
  verify(auth = null) {
    this._ensureLive();
    const base = this._meta.ptr;
    const execPtr = this._bindStripeAuth(auth);
    let rc;
    try {
      rc = this._lynx.exports.lynx_verify_shards(
        this.plan.ptr,
        base + 2048,
        this._workspace.ptr,
        this._workspaceBytes,
        execPtr,
      );
    } finally {
      this._bindStripeAuth(null);
    }
    if (rc === 0) return true;
    if (rc === -11 || rc === -18) return false; // LYNX_DATA_CORRUPTED / LYNX_INTEGRITY_FAILURE
    this._lynx._check(rc, "lynx_verify_shards");
    return false;
  }

  _ensureEcWorkspace(op, ecReqPtr, descriptors = 0) {
    const needWs = this.plan.requirements(op, 0, ecReqPtr, descriptors).workspaceBytes;
    if (needWs > this._workspaceBytes) {
      const nextWs = this._lynx.allocAligned(needWs);
      this._workspace.free();
      this._workspace = nextWs;
      this._workspaceBytes = needWs;
      const base = this._meta.ptr;
      const edv = this._lynx._dv();
      edv.setUint32(base + 3360 + 8, this._workspace.ptr, true);
      edv.setUint32(base + 3360 + 12, this._workspaceBytes, true);
    }
  }

  /** Recover erased shard indices in-place inside WASM linear memory (lazy-sized once, then zero allocations). */
  recoverErasures(erasedNodes) {
    this._ensureLive();
    const base = this._meta.ptr;
    const dv = this._lynx._dv();
    writeMaskAt(dv, base + 3072, erasedNodes);
    dv.setUint32(base + 3136 + 0, LynxEcMode.BOUNDED_DISTANCE, true);
    dv.setUint32(base + 3136 + 4, 0, true);
    writeMaskAt(dv, base + 3136 + 8, erasedNodes);
    this._ensureEcWorkspace(LynxOp.CORRECT, base + 3136, 0);
    const rc = this._lynx.exports.lynx_recover_erasures(
      this.plan.ptr,
      base + 3072,
      base + 2048,
      this._workspace.ptr,
      this._workspaceBytes,
      0,
    );
    this._lynx._check(rc, "lynx_recover_erasures");
  }

  /** Non-mutating silent-corruption error location via lynx_locate. */
  locate(erasedNodes = [], errorBudget = LYNX_EC_MAX_RADIUS, mode = LynxEcMode.BOUNDED_DISTANCE, auth = null) {
    this._ensureLive();
    if (!isU32Int(errorBudget) || !isU32Int(mode)) {
      throw new RangeError("Invalid errorBudget or EC mode");
    }
    const base = this._meta.ptr;
    const dv = this._lynx._dv();
    dv.setUint32(base + 3136 + 0, mode >>> 0, true);
    dv.setUint32(base + 3136 + 4, errorBudget >>> 0, true);
    writeMaskAt(dv, base + 3136 + 8, erasedNodes);
    this._ensureEcWorkspace(LynxOp.LOCATE, base + 3136, this.n);
    this._bindStripeAuth(auth);
    let rc;
    try {
      rc = this._lynx.exports.lynx_locate(
        this.plan.ptr,
        base + 3136,
        base + 3424,
        base + 3200,
        base + 3360,
      );
    } finally {
      this._bindStripeAuth(null);
    }
    this._lynx._check(rc, "lynx_locate");
    const rdv = this._lynx._dv();
    return {
      mode: rdv.getUint32(base + 3200 + 4, true),
      errors: rdv.getUint32(base + 3200 + 8, true),
      erasures: rdv.getUint32(base + 3200 + 12, true),
      rank: rdv.getUint32(base + 3200 + 16, true),
      authenticated: rdv.getUint32(base + 3200 + 20, true) !== 0,
      errorNodes: readMaskNodes(rdv, base + 3200 + 24),
      erasedNodes: readMaskNodes(rdv, base + 3200 + 56),
    };
  }

  /** Bounded-distance or AUTH_PMDS error + erasure correction in-place. */
  correctErrors(erasedNodes = [], errorBudget = LYNX_EC_MAX_RADIUS, mode = LynxEcMode.BOUNDED_DISTANCE, auth = null) {
    this._ensureLive();
    if (!isU32Int(errorBudget) || !isU32Int(mode)) {
      throw new RangeError("Invalid errorBudget or EC mode");
    }
    const base = this._meta.ptr;
    const dv = this._lynx._dv();
    dv.setUint32(base + 3136 + 0, mode >>> 0, true);
    dv.setUint32(base + 3136 + 4, errorBudget >>> 0, true);
    writeMaskAt(dv, base + 3136 + 8, erasedNodes);
    this._ensureEcWorkspace(LynxOp.CORRECT, base + 3136, 0);
    const execPtr = auth || mode !== LynxEcMode.BOUNDED_DISTANCE ? (this._bindStripeAuth(auth), base + 3360) : 0;
    let rc;
    try {
      rc = this._lynx.exports.lynx_correct_errors(
        this.plan.ptr,
        base + 3136,
        base + 2048,
        this._workspace.ptr,
        this._workspaceBytes,
        base + 3200,
        execPtr,
      );
    } finally {
      this._bindStripeAuth(null);
    }
    this._lynx._check(rc, "lynx_correct_errors");
    const rdv = this._lynx._dv();
    return {
      mode: rdv.getUint32(base + 3200 + 4, true),
      errors: rdv.getUint32(base + 3200 + 8, true),
      erasures: rdv.getUint32(base + 3200 + 12, true),
      rank: rdv.getUint32(base + 3200 + 16, true),
      authenticated: rdv.getUint32(base + 3200 + 20, true) !== 0,
      errorNodes: readMaskNodes(rdv, base + 3200 + 24),
      erasedNodes: readMaskNodes(rdv, base + 3200 + 56),
    };
  }

  /** Compute 32-byte VTC SHA-256 stripe commitment (copied out into a 32-byte Uint8Array). */
  digest(stripeId = 1n, generation = 1n) {
    this._ensureLive();
    const sid = parseU64BigInt(stripeId, "stripeId");
    const gen = parseU64BigInt(generation, "generation");
    const base = this._meta.ptr;
    const rc = this._lynx.exports.lynx_digest(
      this.plan.ptr,
      base + 3328,
      sid,
      gen,
      0,
      base + 3392,
      base + 3360,
    );
    this._lynx._check(rc, "lynx_digest");
    return new Uint8Array(this._lynx.memory.buffer, base + 3392, LYNX_HASH_BYTES).slice();
  }

  dispose() {
    if (this._meta) { this._meta.free(); this._meta = null; }
    if (this._workspace) { this._workspace.free(); this._workspace = null; }
    if (this._shardBufs) {
      for (let i = 0; i < this._shardBufs.length; i++) {
        if (this._shardBufs[i]) this._shardBufs[i].free();
      }
      this._shardBufs = null;
    }
  }
}

export class LynxPlan {
  constructor(lynx, ptr, config, info) {
    this._lynx = lynx;
    this.ptr = ptr >>> 0;
    this.k = config.k >>> 0;
    this.r = config.r >>> 0;
    this.l = (config.l ?? 0) >>> 0;
    this.n = info.n >>> 0;
    this.shardBytes = Number(config.shardBytes);
    this.info = info;
    this._openSchedules = 0;
  }

  _ensureLive() {
    if (this.ptr === 0) {
      throw new Error("LynxPlan has been disposed");
    }
    this._lynx._ensureLive();
  }

  requirements(op, schedulePtr = 0, ecReqPtr = 0, descriptors = 0) {
    this._ensureLive();
    if (!isU32Int(op) || !isU32Int(schedulePtr) || !isU32Int(ecReqPtr) || !isU32Int(descriptors)) {
      throw new RangeError("requirements arguments must be uint32 integers");
    }
    const tmp = this._lynx._scratchPtr;
    const rc = this._lynx.exports.lynx_requirements(
      this.ptr,
      op >>> 0,
      schedulePtr >>> 0,
      ecReqPtr >>> 0,
      1,
      descriptors >>> 0,
      tmp,
    );
    this._lynx._check(rc, "lynx_requirements");
    const dv = new DataView(this._lynx.memory.buffer, tmp, 12);
    return {
      alignment: dv.getUint32(0, true),
      workspaceBytes: dv.getUint32(4, true),
      stagingBytes: dv.getUint32(8, true),
    };
  }

  nodeInfo(nodeIndex) {
    this._ensureLive();
    if (!isU32Int(nodeIndex)) throw new RangeError(`Invalid nodeIndex: ${nodeIndex}`);
    const outPtr = this._lynx._scratchPtr;
    const rc = this._lynx.exports.lynx_node_info(this.ptr, nodeIndex >>> 0, outPtr);
    this._lynx._check(rc, "lynx_node_info");
    const dv = new DataView(this._lynx.memory.buffer, outPtr, 32);
    return {
      node: dv.getUint32(0, true),
      kind: dv.getUint32(4, true),
      localGroup: dv.getUint32(8, true),
      rackGroup: dv.getUint32(12, true),
      repairGroup: dv.getUint32(16, true),
      position: dv.getUint32(20, true),
      caps: dv.getBigUint64(24, true),
    };
  }

  planeInfo(nodeIndex, logicalPlane) {
    this._ensureLive();
    if (!isU32Int(nodeIndex) || !isU32Int(logicalPlane)) {
      throw new RangeError("nodeIndex and logicalPlane must be uint32 integers");
    }
    const outPtr = this._lynx._scratchPtr;
    const rc = this._lynx.exports.lynx_plane_info(this.ptr, nodeIndex >>> 0, logicalPlane >>> 0, outPtr);
    this._lynx._check(rc, "lynx_plane_info");
    const dv = new DataView(this._lynx.memory.buffer, outPtr, 24);
    return {
      offset: Number(dv.getBigUint64(0, true)),
      length: Number(dv.getBigUint64(8, true)),
      component: dv.getUint32(16, true),
      repairGroup: dv.getUint32(20, true),
    };
  }

  createStripe() {
    this._ensureLive();
    return new LynxStripe(this);
  }

  _writeIoPolicy(ptr, ioPolicy) {
    if (ioPolicy === null || ioPolicy === undefined) return 0;
    if (!isPlainObject(ioPolicy)) {
      throw new TypeError("LynxIoPolicy must be an object or null");
    }
    const policy = ioPolicy.policy ?? (ioPolicy.sectorBytes ? LynxIoPolicyMode.DEVICE : LynxIoPolicyMode.EXACT);
    const sectorBytes = ioPolicy.sectorBytes ?? 0;
    const maxExtents = ioPolicy.maxExtentsPerHelper ?? 0;
    if (!isU32Int(policy) || !isU32Int(sectorBytes) || !isU32Int(maxExtents)) {
      throw new RangeError("LynxIoPolicy integer fields must be uint32 integers");
    }
    const maxOverread = parseU64BigInt(ioPolicy.maxOverreadBytes ?? 0, "maxOverreadBytes");
    const maxRead = parseU64BigInt(ioPolicy.maxReadBytes ?? 0, "maxReadBytes");
    const dv = new DataView(this._lynx.memory.buffer, ptr, 56);
    dv.setUint32(0, policy >>> 0, true);
    dv.setUint32(4, sectorBytes >>> 0, true);
    dv.setUint32(8, maxExtents >>> 0, true);
    dv.setUint32(12, 0, true);
    dv.setBigUint64(16, maxOverread, true);
    dv.setBigUint64(24, maxRead, true);
    for (let off = 32; off < 56; off += 4) dv.setUint32(off, 0, true);
    return ptr;
  }

  _parseRepairArgs(wantedNodes, unavailableNodes, methodOrOptions) {
    let unavail = unavailableNodes ?? wantedNodes;
    let slow = [];
    let method = LynxRepairMode.AUTO;
    let objective = 0;
    let trust = 0;
    let maxHelpers = 0;
    let ioPolicy = null;
    if (methodOrOptions !== undefined && methodOrOptions !== null && typeof methodOrOptions === "object") {
      if (!isPlainObject(methodOrOptions)) {
        throw new TypeError("methodOrOptions must be a LynxRepairMode integer or options object");
      }
      if (methodOrOptions.unavailable !== undefined) unavail = methodOrOptions.unavailable;
      if (methodOrOptions.slow !== undefined) slow = methodOrOptions.slow;
      if (methodOrOptions.method !== undefined) method = methodOrOptions.method;
      if (methodOrOptions.objective !== undefined) objective = methodOrOptions.objective;
      if (methodOrOptions.trust !== undefined) trust = methodOrOptions.trust;
      if (methodOrOptions.maxHelpers !== undefined) maxHelpers = methodOrOptions.maxHelpers;
      if (methodOrOptions.ioPolicy !== undefined) ioPolicy = methodOrOptions.ioPolicy;
    } else if (methodOrOptions !== undefined) {
      method = methodOrOptions;
    }
    if (!isU32Int(method) || !isU32Int(objective) || !isU32Int(trust) || !isU32Int(maxHelpers)) {
      throw new RangeError("RepairRequest method, objective, trust, and maxHelpers must be uint32 integers");
    }
    return { unavail, slow, method, objective, trust, maxHelpers, ioPolicy };
  }

  _writeRepairRequest(ptr, wantedNodes, parsed) {
    const dv = this._lynx._dv();
    writeMaskAt(dv, ptr + 0, parsed.unavail);
    writeMaskAt(dv, ptr + 32, wantedNodes);
    writeMaskAt(dv, ptr + 64, parsed.slow);
    dv.setUint32(ptr + 96, parsed.method >>> 0, true);
    dv.setUint32(ptr + 100, parsed.objective >>> 0, true);
    dv.setUint32(ptr + 104, parsed.trust >>> 0, true);
    dv.setUint32(ptr + 108, parsed.maxHelpers >>> 0, true);
  }

  _wrapSchedulePtr(schedPtr) {
    const scratch = this._lynx._scratchPtr;
    const base = scratch + 256;
    const rc = this._lynx.exports.lynx_schedule_info(schedPtr, base);
    if (rc !== 0) {
      this._lynx.exports.lynx_schedule_destroy(schedPtr);
      this._lynx._check(rc, "lynx_schedule_info");
    }
    const dv2 = this._lynx._dv();
    const objective = dv2.getUint32(base + 0, true);
    const method = dv2.getUint32(base + 8, true);
    const helperCount = dv2.getUint32(base + 12, true);
    const readCount = dv2.getUint32(base + 16, true);
    const maxHelpers = dv2.getUint32(base + 20, true);
    const helpers = readMaskNodes(dv2, base + 24);
    const logicalBytes = Number(dv2.getBigUint64(base + 56, true));
    const physicalBytes = Number(dv2.getBigUint64(base + 72, true));
    const overreadBytes = Number(dv2.getBigUint64(base + 80, true));
    const outputBytes = Number(dv2.getBigUint64(base + 88, true));
    const trust = dv2.getUint32(base + 108, true);

    const exactPtr = dv2.getUint32(base + 120, true);
    const exactCount = dv2.getUint32(base + 124, true);
    const exactExtents = [];
    for (let i = 0; i < exactCount; i++) {
      const rp = exactPtr + i * 24;
      exactExtents.push({
        node: dv2.getUint32(rp + 0, true),
        role: dv2.getUint32(rp + 4, true),
        off: Number(dv2.getBigUint64(rp + 8, true)),
        len: Number(dv2.getBigUint64(rp + 16, true)),
      });
    }

    const srcPtr = dv2.getUint32(base + 128, true);
    const srcCount = dv2.getUint32(base + 132, true);
    const sourceExtents = [];
    for (let i = 0; i < srcCount; i++) {
      const sp = srcPtr + i * 32;
      sourceExtents.push({
        kind: dv2.getUint32(sp + 0, true),
        node: dv2.getUint32(sp + 4, true),
        region: dv2.getUint32(sp + 8, true),
        memAlign: dv2.getUint32(sp + 12, true),
        off: Number(dv2.getBigUint64(sp + 16, true)),
        len: Number(dv2.getBigUint64(sp + 24, true)),
      });
    }

    const outPtr = dv2.getUint32(base + 144, true);
    const outCount = dv2.getUint32(base + 148, true);
    const outputExtents = [];
    for (let i = 0; i < outCount; i++) {
      const rp = outPtr + i * 24;
      outputExtents.push({
        node: dv2.getUint32(rp + 0, true),
        role: dv2.getUint32(rp + 4, true),
        off: Number(dv2.getBigUint64(rp + 8, true)),
        len: Number(dv2.getBigUint64(rp + 16, true)),
      });
    }

    const wireHash = new Uint8Array(this._lynx.memory.buffer, base + 160, LYNX_HASH_BYTES).slice();
    const recipeHash = new Uint8Array(this._lynx.memory.buffer, base + 192, LYNX_HASH_BYTES).slice();
    const bindingHash = new Uint8Array(this._lynx.memory.buffer, base + 224, LYNX_HASH_BYTES).slice();

    let need;
    try {
      need = this.requirements(LynxOp.REPAIR, schedPtr, 0, srcCount + outCount + 2);
    } catch (err) {
      this._lynx.exports.lynx_schedule_destroy(schedPtr);
      throw err;
    }
    return new LynxRepairSchedule(
      this,
      schedPtr,
      {
        objective,
        method,
        maxHelpers,
        trust,
        helperCount,
        readCount,
        helpers,
        logicalBytes,
        physicalBytes,
        overreadBytes,
        outputBytes,
        exactExtents,
        sourceExtents,
        outputExtents,
        wireHash,
        recipeHash,
        bindingHash,
      },
      need.workspaceBytes,
    );
  }

  repairSizes(wantedNodes, unavailableNodes = wantedNodes, methodOrOptions = LynxRepairMode.AUTO) {
    this._ensureLive();
    const parsed = this._parseRepairArgs(wantedNodes, unavailableNodes, methodOrOptions);
    const scratch = this._lynx._scratchPtr;
    this._writeRepairRequest(scratch, wantedNodes, parsed);
    const ioPtr = this._writeIoPolicy(scratch + 144, parsed.ioPolicy);
    const outPtr = scratch + 224;
    const rc = this._lynx.exports.lynx_repair_sizes(this.ptr, scratch, ioPtr, outPtr);
    this._lynx._check(rc, "lynx_repair_sizes");
    const dv = new DataView(this._lynx.memory.buffer, outPtr, 8);
    return {
      storageBytes: dv.getUint32(0, true),
      scratchBytes: dv.getUint32(4, true),
    };
  }

  rebindSizes(schedule, ioPolicy = null) {
    this._ensureLive();
    if (!(schedule instanceof LynxRepairSchedule) || schedule.plan !== this || schedule.ptr === 0) {
      throw new TypeError("rebindSizes requires a live LynxRepairSchedule from this LynxPlan");
    }
    const scratch = this._lynx._scratchPtr;
    const ioPtr = this._writeIoPolicy(scratch + 144, ioPolicy);
    const outPtr = scratch + 224;
    const rc = this._lynx.exports.lynx_rebind_sizes(this.ptr, schedule.ptr, ioPtr, outPtr);
    this._lynx._check(rc, "lynx_rebind_sizes");
    const dv = new DataView(this._lynx.memory.buffer, outPtr, 8);
    return {
      storageBytes: dv.getUint32(0, true),
      scratchBytes: dv.getUint32(4, true),
    };
  }

  _rebindSchedule(schedule, ioPolicy) {
    const sizes = this.rebindSizes(schedule, ioPolicy);
    const storageBuf = this._lynx.allocAligned(Math.max(64, sizes.storageBytes));
    const scratchBuf = sizes.scratchBytes > 0 ? this._lynx.allocAligned(sizes.scratchBytes) : null;
    try {
      const scratch = this._lynx._scratchPtr;
      const ioPtr = this._writeIoPolicy(scratch + 144, ioPolicy);
      const outPtr = scratch + 128;
      const rc = this._lynx.exports.lynx_rebind_io(
        this.ptr,
        schedule.ptr,
        ioPtr,
        storageBuf.ptr,
        sizes.storageBytes,
        scratchBuf ? scratchBuf.ptr : 0,
        sizes.scratchBytes,
        outPtr,
      );
      this._lynx._check(rc, "lynx_rebind_io");
      const schedPtr = this._lynx._dv().getUint32(outPtr, true);
      const rebound = this._wrapSchedulePtr(schedPtr);
      // Placement schedule borrows storageBuf; transfer ownership so dispose() frees it AFTER lynx_schedule_destroy!
      rebound._placementArena = storageBuf;
      const origDispose = rebound.dispose.bind(rebound);
      rebound.dispose = () => {
        origDispose();
        if (rebound._placementArena) {
          rebound._placementArena.free();
          rebound._placementArena = null;
        }
      };
      return rebound;
    } catch (err) {
      storageBuf.free();
      throw err;
    } finally {
      if (scratchBuf) scratchBuf.free();
    }
  }

  createRepairSchedule(wantedNodes, unavailableNodes = wantedNodes, methodOrOptions = LynxRepairMode.AUTO) {
    this._ensureLive();
    const parsed = this._parseRepairArgs(wantedNodes, unavailableNodes, methodOrOptions);
    const scratch = this._lynx._scratchPtr;
    this._writeRepairRequest(scratch, wantedNodes, parsed);
    const ioPtr = this._writeIoPolicy(scratch + 144, parsed.ioPolicy);
    const rc = this._lynx.exports.lynx_schedule_create(this.ptr, scratch, ioPtr, scratch + 128);
    this._lynx._check(rc, "lynx_schedule_create");
    const schedPtr = this._lynx._dv().getUint32(scratch + 128, true);
    return this._wrapSchedulePtr(schedPtr);
  }

  /** Execute multiple stripe repairs sharing a LynxRepairSchedule via lynx_repair_batch. */
  repairBatch(schedule, jobs, throwOnError = true) {
    this._ensureLive();
    if (!(schedule instanceof LynxRepairSchedule) || schedule.plan !== this || schedule.ptr === 0) {
      throw new TypeError("repairBatch requires a live LynxRepairSchedule from this LynxPlan");
    }
    if (!Array.isArray(jobs)) {
      throw new TypeError("repairBatch jobs must be an Array");
    }
    const count = jobs.length;
    if (count === 0) return new Int32Array(0);

    const srcExt = schedule.sourceExtents;
    const outExt = schedule.outputExtents;
    const nSrc = srcExt.length;
    const nOut = outExt.length;
    const wsBytes = Math.max(64, schedule._workspaceBytes);

    // Validate all jobs (live stripe, matching plan/wireHash/shardBytes, and extent bounds) before allocating C batch descriptors.
    for (let j = 0; j < count; j++) {
      const jb = jobs[j];
      if (
        !isPlainObject(jb) ||
        !(jb.stripe instanceof LynxStripe) ||
        jb.stripe._lynx !== this._lynx ||
        !jb.stripe._shardBufs ||
        !jb.stripe._meta ||
        !jb.stripe.plan ||
        jb.stripe.plan.ptr === 0
      ) {
        throw new TypeError(`repairBatch job[${j}].stripe must be a live LynxStripe from this LynxWasm module`);
      }
      if (
        jb.stripe.plan !== this &&
        (jb.stripe.n !== this.n ||
         jb.stripe.k !== this.k ||
         jb.stripe.shardBytes !== this.shardBytes ||
         !bytes32Equal(jb.stripe.plan.info.wireHash, this.info.wireHash))
      ) {
        throw new RangeError(`repairBatch job[${j}].stripe plan/geometry/shardBytes mismatch with repair schedule`);
      }
      for (let i = 0; i < nSrc; i++) {
        const se = srcExt[i];
        if (!Number.isInteger(se.node) || se.node < 0 || se.node >= jb.stripe.n) {
          throw new RangeError(`repairBatch job[${j}] extent node ${se.node} out of bounds`);
        }
        const sb = jb.stripe._shardBufs[se.node];
        if (!sb || sb.ptr === 0) {
          throw new Error(`repairBatch job[${j}] shard ${se.node} buffer has been freed`);
        }
        if (!Number.isSafeInteger(se.off) || !Number.isSafeInteger(se.len) || se.off < 0 || se.len < 0 || se.off + se.len > sb.byteLength) {
          throw new RangeError(`repairBatch job[${j}] extent [${se.off}, ${se.off + se.len}) exceeds shardBytes ${sb.byteLength}`);
        }
      }
      if (!Array.isArray(jb.outputs) || jb.outputs.length !== nOut) {
        throw new RangeError(`repairBatch job[${j}].outputs must have length ${nOut}`);
      }
      for (let o = 0; o < nOut; o++) {
        const ob = jb.outputs[o];
        if (!(ob instanceof LynxBuffer) || ob._lynx !== this._lynx || ob.ptr === 0 || ob.byteLength < outExt[o].len) {
          throw new TypeError(`repairBatch job[${j}].outputs[${o}] must be a live LynxBuffer >= ${outExt[o].len} bytes`);
        }
      }
    }

    // Allocate metadata arena + disjoint per-job workspace buffers.
    // Per job metadata: job_ptr(4) + status(4) + lynx_job_t(20) + lynx_in_t(28) + lynx_out_t(24) + lynx_exec_t(32) + ro[nSrc](8*nSrc) + rw[nOut](8*nOut)
    const align64 = (n) => Math.ceil(n / 64) * 64;
    const bindingOff = 0;
    const jobPtrsOff = 64;
    const statusesOff = jobPtrsOff + align64(count * 4);
    const perJobBytes = align64(20 + 28 + 24 + 32 + nSrc * 8 + nOut * 8);
    const jobsMetaOff = statusesOff + align64(count * 4);
    const metaBuf = this._lynx.allocAligned(jobsMetaOff + count * perJobBytes);
    const wsBufs = [];
    try {
      for (let j = 0; j < count; j++) {
        wsBufs.push(this._lynx.allocAligned(wsBytes));
      }
      const mBase = metaBuf.ptr;
      new Uint8Array(this._lynx.memory.buffer, mBase + bindingOff, LYNX_HASH_BYTES).set(schedule.bindingHash);
      const dv = this._lynx._dv();

      for (let j = 0; j < count; j++) {
        const jb = jobs[j];
        const jBase = mBase + jobsMetaOff + j * perJobBytes;
        const jobOff = jBase;
        const inOff = jBase + 20;
        const outOff = jBase + 48;
        const execOff = jBase + 72;
        const roOff = jBase + 104;
        const rwOff = roOff + nSrc * 8;

        for (let i = 0; i < nSrc; i++) {
          const se = srcExt[i];
          const sb = jb.stripe._shardBufs[se.node];
          dv.setUint32(roOff + i * 8 + 0, sb.ptr + se.off, true);
          dv.setUint32(roOff + i * 8 + 4, se.len, true);
        }
        for (let o = 0; o < nOut; o++) {
          const ob = jb.outputs[o];
          dv.setUint32(rwOff + o * 8 + 0, ob.ptr, true);
          dv.setUint32(rwOff + o * 8 + 4, outExt[o].len, true);
        }

        // lynx_in_t (28B): SOURCE_SLOTS = 1, binding = mBase + bindingOff
        dv.setUint32(inOff + 0, 0, true);
        dv.setUint32(inOff + 4, 1, true);
        dv.setUint32(inOff + 8, nSrc > 0 ? roOff : 0, true);
        dv.setUint32(inOff + 12, nSrc, true);
        dv.setUint32(inOff + 16, 0, true);
        dv.setUint32(inOff + 20, 0, true);
        dv.setUint32(inOff + 24, mBase + bindingOff, true);

        // lynx_out_t (24B)
        dv.setUint32(outOff + 0, 0, true);
        dv.setUint32(outOff + 4, 0, true);
        dv.setUint32(outOff + 8, nOut > 0 ? rwOff : 0, true);
        dv.setUint32(outOff + 12, nOut, true);
        dv.setUint32(outOff + 16, 0, true);
        dv.setUint32(outOff + 20, 0, true);

        // lynx_exec_t (32B)
        dv.setUint32(execOff + 0, 0, true);
        dv.setUint32(execOff + 4, 1, true);
        dv.setUint32(execOff + 8, wsBufs[j].ptr, true);
        dv.setUint32(execOff + 12, wsBytes, true);
        dv.setUint32(execOff + 16, 0, true);
        dv.setUint32(execOff + 20, 0, true);
        dv.setUint32(execOff + 24, 0, true);
        dv.setUint32(execOff + 28, 0, true);

        // lynx_job_t (20B)
        dv.setUint32(jobOff + 0, 0, true);
        dv.setUint32(jobOff + 4, 0, true);
        dv.setUint32(jobOff + 8, inOff, true);
        dv.setUint32(jobOff + 12, outOff, true);
        dv.setUint32(jobOff + 16, execOff, true);

        dv.setUint32(mBase + jobPtrsOff + j * 4, jobOff, true);
      }

      const rc = this._lynx.exports.lynx_repair_batch(
        this.ptr,
        schedule.ptr,
        mBase + jobPtrsOff,
        count,
        mBase + statusesOff,
      );
      const outStatuses = new Int32Array(this._lynx.memory.buffer, mBase + statusesOff, count).slice();
      if (throwOnError && rc !== 0) {
        this._lynx._check(rc, "lynx_repair_batch");
      }
      return outStatuses;
    } finally {
      for (const wb of wsBufs) wb.free();
      metaBuf.free();
    }
  }

  dispose() {
    if (this.ptr !== 0) {
      if (this._openSchedules > 0) {
        throw new LynxError(-26, "LynxPlan cannot be disposed while LynxRepairSchedule handles remain open", "dispose");
      }
      this._lynx.exports.lynx_plan_destroy(this.ptr);
      this.ptr = 0;
    }
  }
}

export class LynxWasm {
  constructor(module, instance) {
    this.module = module;
    this.instance = instance;
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
    this._disposed = false;
    if (typeof this.exports._initialize === "function") {
      this.exports._initialize();
    }
    this.abiVersion = this.exports.lynx_abi_version() >>> 0;
    if (this.abiVersion !== LYNX_ABI_VERSION) {
      throw new Error(`Unexpected Lynx ABI version: 0x${this.abiVersion.toString(16)}`);
    }
    this.detectedIsa = this.exports.lynx_detected_isa() >>> 0;
    this._dvBuf = null;
    this._dvInst = null;
    this._scratch = this.allocAligned(1024);
    this._scratchPtr = this._scratch.ptr;
  }

  _ensureLive() {
    if (this._disposed || !this._scratch || this._scratchPtr === 0) {
      throw new Error("LynxWasm has been disposed");
    }
  }

  _dv() {
    const buf = this.memory.buffer;
    if (this._dvBuf !== buf) {
      this._dvBuf = buf;
      this._dvInst = new DataView(buf);
    }
    return this._dvInst;
  }

  _check(rc, op) {
    if (rc === 0) return;
    const msgPtr = this.exports.lynx_result_string(rc);
    const msg = readCString(this.memory.buffer, msgPtr);
    throw new LynxError(rc, msg, op);
  }

  allocAligned(byteLength) {
    if (this._disposed) {
      throw new Error("LynxWasm has been disposed");
    }
    if (!Number.isSafeInteger(byteLength) || byteLength < 0 || byteLength > 0x7FFFFF00) {
      throw new RangeError(`Invalid allocAligned byteLength: ${byteLength}`);
    }
    const n = Math.max(64, byteLength);
    const ptr = this.exports.lynx_alloc_aligned(n) >>> 0;
    if (ptr === 0) throw new LynxError(-19, "lynx_alloc_aligned returned NULL", "allocAligned");
    return new LynxBuffer(this, ptr, byteLength);
  }

  _writeConfig(ptr, cfg) {
    if (!isPlainObject(cfg)) {
      throw new TypeError("LynxConfig object is required");
    }
    const prof = cfg.profile ?? LynxProfile.AUTO;
    const lay = cfg.layout ?? LynxLayout.AUTO;
    const layParam = cfg.layoutParameter ?? 0;
    const lVal = cfg.l ?? 0;
    if (!isU32Int(prof) || !isU32Int(lay) || !isU32Int(layParam) || !isU32Int(cfg.k) || !isU32Int(cfg.r) || !isU32Int(lVal)) {
      throw new RangeError("LynxConfig integer fields must be uint32 integers");
    }
    const sb = parseU64BigInt(cfg.shardBytes ?? 0, "shardBytes");
    const dv = new DataView(this.memory.buffer, ptr, 32);
    dv.setUint32(0, prof >>> 0, true);
    dv.setUint32(4, lay >>> 0, true);
    dv.setUint32(8, layParam >>> 0, true);
    dv.setUint32(12, cfg.k >>> 0, true);
    dv.setUint32(16, cfg.r >>> 0, true);
    dv.setUint32(20, lVal >>> 0, true);
    dv.setBigUint64(24, sb, true);
  }

  _readInfo(ptr) {
    const dv = new DataView(this.memory.buffer, ptr, 160);
    return {
      profile: dv.getUint32(0, true),
      n: dv.getUint32(4, true),
      alpha: dv.getUint32(8, true),
      symbolBytes: dv.getUint32(12, true),
      distance: dv.getUint32(16, true),
      isa: dv.getUint32(20, true),
      caps: dv.getBigUint64(24, true),
      subpacketBytes: Number(dv.getBigUint64(32, true)),
      minShardBytes: Number(dv.getBigUint64(40, true)),
      shardMultiple: Number(dv.getBigUint64(48, true)),
      planBytes: Number(dv.getBigUint64(56, true)),
      wire: new Uint8Array(this.memory.buffer, ptr + 64, LYNX_WIRE_BYTES).slice(),
      wireHash: new Uint8Array(this.memory.buffer, ptr + 128, LYNX_HASH_BYTES).slice(),
    };
  }

  _readConfig(ptr) {
    const dv = new DataView(this.memory.buffer, ptr, 32);
    return {
      profile: dv.getUint32(0, true),
      layout: dv.getUint32(4, true),
      layoutParameter: dv.getUint32(8, true),
      k: dv.getUint32(12, true),
      r: dv.getUint32(16, true),
      l: dv.getUint32(20, true),
      shardBytes: Number(dv.getBigUint64(24, true)),
    };
  }

  _writeWire(ptr, wire) {
    if (!(wire instanceof Uint8Array) || wire.length !== LYNX_WIRE_BYTES) {
      throw new TypeError("wire descriptor must be a 64-byte Uint8Array");
    }
    new Uint8Array(this.memory.buffer, ptr, LYNX_WIRE_BYTES).set(wire);
  }

  recommendProfile(requested, workload = null) {
    this._ensureLive();
    const reqPtr = this._scratchPtr;
    const wlPtr = reqPtr + 64;
    const outPtr = reqPtr + 128;
    this._writeConfig(reqPtr, requested);
    let cWlPtr = 0;
    if (workload !== null && workload !== undefined) {
      if (!isPlainObject(workload)) throw new TypeError("workload must be an object or null");
      const wk = workload.workload ?? 0;
      const minDist = workload.minDistance ?? 0;
      if (!isU32Int(wk) || !isU32Int(minDist)) {
        throw new RangeError("workload and minDistance must be uint32 integers");
      }
      const reqCaps = parseU64BigInt(workload.requireCaps ?? 0n, "requireCaps");
      const wdv = new DataView(this.memory.buffer, wlPtr, 16);
      wdv.setUint32(0, wk >>> 0, true);
      wdv.setUint32(4, minDist >>> 0, true);
      wdv.setBigUint64(8, reqCaps, true);
      cWlPtr = wlPtr;
    }
    const rc = this.exports.lynx_recommend_profile(reqPtr, cWlPtr, outPtr);
    this._check(rc, "lynx_recommend_profile");
    return this._readConfig(outPtr);
  }

  roundShardBytes(cfg, requestedBytes) {
    this._ensureLive();
    const cfgPtr = this._scratchPtr;
    const outPtr = cfgPtr + 64;
    this._writeConfig(cfgPtr, cfg);
    const req64 = parseU64BigInt(requestedBytes, "requestedBytes");
    const rc = this.exports.lynx_round_shard_bytes(cfgPtr, req64, outPtr);
    this._check(rc, "lynx_round_shard_bytes");
    return Number(new DataView(this.memory.buffer, outPtr, 8).getBigUint64(0, true));
  }

  wireUnpack(wire) {
    this._ensureLive();
    const wirePtr = this._scratchPtr;
    const hdrPtr = wirePtr + 64;
    this._writeWire(wirePtr, wire);
    const rc = this.exports.lynx_wire_unpack(wirePtr, hdrPtr);
    this._check(rc, "lynx_wire_unpack");
    const dv = new DataView(this.memory.buffer, hdrPtr, 64);
    return {
      magic: new Uint8Array(this.memory.buffer, hdrPtr, 4).slice(),
      wireVersion: dv.getUint16(4, true),
      family: dv.getUint16(6, true),
      profile: dv.getUint16(8, true),
      layout: dv.getUint16(10, true),
      layoutParameter: dv.getUint32(12, true),
      k: dv.getUint32(16, true),
      r: dv.getUint32(20, true),
      l: dv.getUint32(24, true),
      alpha: dv.getUint32(28, true),
      shardBytes: Number(dv.getBigUint64(32, true)),
      fieldTag: dv.getUint32(40, true),
      ringParam: dv.getUint32(44, true),
      generatorTag: dv.getUint32(48, true),
      groupTag: dv.getUint32(52, true),
      reserved0: dv.getUint32(56, true),
      reserved1: dv.getUint32(60, true),
    };
  }

  wirePack(header) {
    this._ensureLive();
    if (!isPlainObject(header)) throw new TypeError("LynxWireHeader object is required");
    const rawMagic = header.magic ?? new Uint8Array([0x4c, 0x59, 0x4e, 0x58]); // "LYNX"
    if (!(rawMagic instanceof Uint8Array) || rawMagic.length !== 4) {
      throw new TypeError("header.magic must be a 4-byte Uint8Array");
    }
    const magic = rawMagic.buffer === this.memory.buffer ? rawMagic.slice() : rawMagic;
    const wireVersion = header.wireVersion ?? 1;
    const family = header.family;
    const profile = header.profile;
    const layout = header.layout;
    if (!isU16Int(wireVersion) || !isU16Int(family) || !isU16Int(profile) || !isU16Int(layout)) {
      throw new RangeError("wirePack wireVersion, family, profile, and layout must be uint16 integers");
    }
    const layoutParameter = header.layoutParameter ?? 0;
    const k = header.k;
    const r = header.r;
    const l = header.l ?? 0;
    const alpha = header.alpha;
    const fieldTag = header.fieldTag;
    const ringParam = header.ringParam ?? 0;
    const generatorTag = header.generatorTag;
    const groupTag = header.groupTag ?? 0;
    const reserved0 = header.reserved0 ?? 0;
    const reserved1 = header.reserved1 ?? 0;
    if (
      !isU32Int(layoutParameter) || !isU32Int(k) || !isU32Int(r) || !isU32Int(l) || !isU32Int(alpha) ||
      !isU32Int(fieldTag) || !isU32Int(ringParam) || !isU32Int(generatorTag) || !isU32Int(groupTag) ||
      !isU32Int(reserved0) || !isU32Int(reserved1)
    ) {
      throw new RangeError("wirePack 32-bit header fields must be uint32 integers");
    }
    const shardBytes = parseU64BigInt(header.shardBytes, "header.shardBytes");
    const hdrPtr = this._scratchPtr;
    const outPtr = hdrPtr + 64;
    new Uint8Array(this.memory.buffer, hdrPtr, 4).set(magic);
    const dv = new DataView(this.memory.buffer, hdrPtr, 64);
    dv.setUint16(4, wireVersion, true);
    dv.setUint16(6, family, true);
    dv.setUint16(8, profile, true);
    dv.setUint16(10, layout, true);
    dv.setUint32(12, layoutParameter >>> 0, true);
    dv.setUint32(16, k >>> 0, true);
    dv.setUint32(20, r >>> 0, true);
    dv.setUint32(24, l >>> 0, true);
    dv.setUint32(28, alpha >>> 0, true);
    dv.setBigUint64(32, shardBytes, true);
    dv.setUint32(40, fieldTag >>> 0, true);
    dv.setUint32(44, ringParam >>> 0, true);
    dv.setUint32(48, generatorTag >>> 0, true);
    dv.setUint32(52, groupTag >>> 0, true);
    dv.setUint32(56, reserved0 >>> 0, true);
    dv.setUint32(60, reserved1 >>> 0, true);
    const rc = this.exports.lynx_wire_pack(hdrPtr, outPtr);
    this._check(rc, "lynx_wire_pack");
    return new Uint8Array(this.memory.buffer, outPtr, LYNX_WIRE_BYTES).slice();
  }

  describe(cfg, isa = LynxIsa.AUTO) {
    this._ensureLive();
    if (!isU32Int(isa)) throw new RangeError(`Invalid ISA selector: ${isa}`);
    const cfgPtr = this._scratchPtr;
    const infoPtr = cfgPtr + 64;
    this._writeConfig(cfgPtr, cfg);
    const rc = this.exports.lynx_describe(cfgPtr, isa >>> 0, infoPtr);
    this._check(rc, "lynx_describe");
    return this._readInfo(infoPtr);
  }

  inspectWire(wire, isa = LynxIsa.AUTO) {
    this._ensureLive();
    if (!isU32Int(isa)) throw new RangeError(`Invalid ISA selector: ${isa}`);
    const wirePtr = this._scratchPtr;
    const infoPtr = wirePtr + 64;
    this._writeWire(wirePtr, wire);
    const rc = this.exports.lynx_inspect_wire(wirePtr, isa >>> 0, infoPtr);
    this._check(rc, "lynx_inspect_wire");
    return this._readInfo(infoPtr);
  }

  createPlan(cfg, isa = LynxIsa.AUTO) {
    this._ensureLive();
    if (!isU32Int(isa)) throw new RangeError(`Invalid ISA selector: ${isa}`);
    const cfgPtr = this._scratchPtr;
    const outPlanPtr = cfgPtr + 48;
    const infoPtr = cfgPtr + 64;
    this._writeConfig(cfgPtr, cfg);
    let rc = this.exports.lynx_plan_create(cfgPtr, isa >>> 0, outPlanPtr);
    this._check(rc, "lynx_plan_create");
    const dv = new DataView(this.memory.buffer);
    const planPtr = dv.getUint32(outPlanPtr, true);
    rc = this.exports.lynx_plan_info(planPtr, infoPtr);
    if (rc !== 0) {
      this.exports.lynx_plan_destroy(planPtr);
      this._check(rc, "lynx_plan_info");
    }
    return new LynxPlan(this, planPtr, cfg, this._readInfo(infoPtr));
  }

  createPlanFromWire(wire, isa = LynxIsa.AUTO) {
    this._ensureLive();
    if (!isU32Int(isa)) throw new RangeError(`Invalid ISA selector: ${isa}`);
    if (!(wire instanceof Uint8Array) || wire.length !== LYNX_WIRE_BYTES) {
      throw new TypeError("wire descriptor must be a 64-byte Uint8Array");
    }
    const safeWire = wire.buffer === this.memory.buffer ? wire.slice() : wire;
    const hdr = this.wireUnpack(safeWire);
    const wirePtr = this._scratchPtr;
    const outPlanPtr = wirePtr + 64;
    const infoPtr = wirePtr + 128;
    this._writeWire(wirePtr, safeWire);
    let rc = this.exports.lynx_plan_from_wire(wirePtr, isa >>> 0, outPlanPtr);
    this._check(rc, "lynx_plan_from_wire");
    const planPtr = new DataView(this.memory.buffer).getUint32(outPlanPtr, true);
    rc = this.exports.lynx_plan_info(planPtr, infoPtr);
    if (rc !== 0) {
      this.exports.lynx_plan_destroy(planPtr);
      this._check(rc, "lynx_plan_info");
    }
    const cfg = {
      profile: hdr.profile,
      layout: hdr.layout,
      layoutParameter: hdr.layoutParameter,
      k: hdr.k,
      r: hdr.r,
      l: hdr.l,
      shardBytes: hdr.shardBytes,
    };
    return new LynxPlan(this, planPtr, cfg, this._readInfo(infoPtr));
  }

  xorDiff(oldBuf, newBuf, diffBuf, byteLength = oldBuf?.byteLength) {
    this._ensureLive();
    if (
      !(oldBuf instanceof LynxBuffer) || oldBuf._lynx !== this || oldBuf.ptr === 0 ||
      !(newBuf instanceof LynxBuffer) || newBuf._lynx !== this || newBuf.ptr === 0 ||
      !(diffBuf instanceof LynxBuffer) || diffBuf._lynx !== this || diffBuf.ptr === 0
    ) {
      throw new TypeError("xorDiff requires three live LynxBuffer instances from this LynxWasm module");
    }
    const maxLen = Math.min(oldBuf.byteLength, newBuf.byteLength, diffBuf.byteLength);
    if (!Number.isSafeInteger(byteLength) || byteLength < 0 || byteLength > maxLen) {
      throw new RangeError(`Invalid xorDiff byteLength ${byteLength} (max ${maxLen})`);
    }
    const rc = this.exports.lynx_xor_diff(oldBuf.ptr, newBuf.ptr, diffBuf.ptr, byteLength >>> 0);
    this._check(rc, "lynx_xor_diff");
  }

  dispose() {
    this._disposed = true;
    if (this._scratch) {
      this._scratch.free();
      this._scratch = null;
      this._scratchPtr = 0;
    }
  }
}

/**
 * Instantiate a freestanding zero-import Lynx WebAssembly module.
 */
export async function loadLynxWasm(source) {
  let mod;
  if (source instanceof WebAssembly.Module) {
    mod = source;
  } else if (typeof Response !== "undefined" && (source instanceof Response || (source && typeof source.then === "function"))) {
    const resp = await source;
    if (typeof WebAssembly.compileStreaming === "function") {
      mod = await WebAssembly.compileStreaming(resp);
    } else {
      mod = await WebAssembly.compile(await resp.arrayBuffer());
    }
  } else if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    mod = await WebAssembly.compile(source);
  } else {
    throw new TypeError("loadLynxWasm expects BufferSource, WebAssembly.Module, or fetch Response");
  }
  const instance = await WebAssembly.instantiate(mod, {});
  return new LynxWasm(mod, instance);
}

/** readBytes(filename) returns a BufferSource, or null if the variant is absent. */
export async function loadLynxWasmAuto(readBytes) {
  for (const tier of ["relaxed_simd128", "simd128", "scalar"]) {
    const bytes = await readBytes("lynx_" + tier + ".wasm");
    if (bytes != null && WebAssembly.validate(bytes)) {
      return { tier, codec: await loadLynxWasm(bytes) };
    }
  }
  throw new WebAssembly.CompileError("No compatible Lynx module");
}
