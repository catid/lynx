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
});

export function lrcLogicalToRingSlot(k, l, r, logicalNode) {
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
  const nu = logicalNode >>> 0;
  if (nu >= 80) return 0xFFFFFFFF;
  if (nu >= 64) return nu;
  let a = (1 + (nu >>> 4)) >>> 0;
  let s = Number(BigInt(stripeId) & 15n) >>> 0;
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

export const LYNX_EC_MAX_RADIUS = 0xffffffff;

function readCString(memBuf, ptr) {
  if (!ptr) return "";
  const u8 = new Uint8Array(memBuf);
  let end = ptr;
  while (end < u8.length && u8[end] !== 0) end++;
  let s = "";
  for (let i = ptr; i < end; i++) s += String.fromCharCode(u8[i]);
  return s;
}

function writeMaskAt(dv, byteOffset, nodes) {
  for (let w = 0; w < 4; w++) dv.setBigUint64(byteOffset + w * 8, 0n, true);
  if (!nodes) return;
  for (let i = 0; i < nodes.length; i++) {
    const idx = nodes[i] >>> 0;
    if (idx >= 256) throw new RangeError(`Node index out of range: ${idx}`);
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
    this.helperCount = info.helperCount;
    this.readCount = info.readCount;
    this.logicalBytes = info.logicalBytes;
    this.physicalBytes = info.physicalBytes;
    this.outputBytes = info.outputBytes;
    this.exactExtents = info.exactExtents;
    this.outputExtents = info.outputExtents;

    this.srcBuffer = this._lynx.allocAligned(Math.max(64, this.physicalBytes));
    this.dstBuffer = this._lynx.allocAligned(Math.max(64, this.outputBytes));
    this._workspace = workspaceBytes > 0 ? this._lynx.allocAligned(workspaceBytes) : null;
    this._workspaceBytes = workspaceBytes >>> 0;

    // Pre-allocate lynx_flat_io_t (44B at +0) + input_pieces (32B each at +64) + output_pieces (32B each).
    const inCnt = this.exactExtents.length;
    const outCnt = this.outputExtents.length;
    const inPiecesOff = 64;
    const outPiecesOff = inPiecesOff + inCnt * 32;
    this._flatIoBuf = this._lynx.allocAligned(outPiecesOff + outCnt * 32 + 64);
    const base = this._flatIoBuf.ptr;
    const dv = this._lynx._dv();
    let inBufOff = 0;
    for (let i = 0; i < inCnt; i++) {
      const pp = base + inPiecesOff + i * 32;
      const len = this.exactExtents[i].len;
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
    dv.setUint32(base + 0, 0, true); // LYNX_EXACT_SLOTS
    dv.setUint32(base + 4, 0, true);
    dv.setUint32(base + 8, 0, true); // binding = NULL
    dv.setUint32(base + 12, this.srcBuffer.ptr, true);
    dv.setUint32(base + 16, this.physicalBytes, true);
    dv.setUint32(base + 20, inCnt > 0 ? base + inPiecesOff : 0, true);
    dv.setUint32(base + 24, inCnt, true);
    dv.setUint32(base + 28, this.dstBuffer.ptr, true);
    dv.setUint32(base + 32, this.outputBytes, true);
    dv.setUint32(base + 36, outCnt > 0 ? base + outPiecesOff : 0, true);
    dv.setUint32(base + 40, outCnt, true);
  }

  get srcView() {
    return this.srcBuffer.view.subarray(0, this.physicalBytes);
  }

  get dstView() {
    return this.dstBuffer.view.subarray(0, this.outputBytes);
  }

  /** Gather exact helper sub-shard slices from a LynxStripe into srcBuffer in WASM memory. */
  gatherFromStripe(stripe) {
    const mem = new Uint8Array(this._lynx.memory.buffer);
    let writeOff = 0;
    const exts = this.exactExtents;
    for (let i = 0; i < exts.length; i++) {
      const e = exts[i];
      const shardPtr = stripe._shardBufs[e.node].ptr + e.off;
      mem.copyWithin(this.srcBuffer.ptr + writeOff, shardPtr, shardPtr + e.len);
      writeOff += e.len;
    }
  }

  /** Execute sub-shard repair with zero allocations. */
  execute() {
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

  dispose() {
    if (this._flatIoBuf) { this._flatIoBuf.free(); this._flatIoBuf = null; }
    if (this._workspace) { this._workspace.free(); this._workspace = null; }
    if (this.dstBuffer) { this.dstBuffer.free(); this.dstBuffer = null; }
    if (this.srcBuffer) { this.srcBuffer.free(); this.srcBuffer = null; }
    if (this.ptr !== 0) {
      this._lynx.exports.lynx_schedule_destroy(this.ptr);
      this.ptr = 0;
    }
  }
}

/**
 * Zero-copy pre-allocated stripe arena for hot-path encode / verify / recover / correct / digest.
 */
export class LynxStripe {
  constructor(plan) {
    this.plan = plan;
    this._lynx = plan._lynx;
    this.k = plan.k;
    this.n = plan.n;
    this.m = plan.n - plan.k;
    this.shardBytes = plan.shardBytes;

    // Allocate all N shards as 64-byte aligned buffers inside WASM linear memory.
    this._shardBufs = new Array(this.n);
    for (let i = 0; i < this.n; i++) {
      this._shardBufs[i] = this._lynx.allocAligned(this.shardBytes);
    }

    // Query max workspace across ENCODE, VERIFY, REPAIR (full), CORRECT, DIGEST.
    let maxWs = 64;
    for (const op of [LynxOp.ENCODE, LynxOp.VERIFY, LynxOp.REPAIR, LynxOp.DIGEST]) {
      const ws = plan.requirements(op, 0, 0, this.n).workspaceBytes;
      if (ws > maxWs) maxWs = ws;
    }
    if ((plan.info.caps & (1n << 11n)) !== 0n) {
      const ecReqBuf = this._lynx.allocAligned(64);
      const dv = new DataView(this._lynx.memory.buffer, ecReqBuf.ptr, 40);
      dv.setUint32(0, LynxEcMode.BOUNDED_DISTANCE, true);
      dv.setUint32(4, LYNX_EC_MAX_RADIUS, true);
      for (let w = 0; w < 4; w++) dv.setBigUint64(8 + w * 8, 0n, true);
      const ws = plan.requirements(LynxOp.CORRECT, 0, ecReqBuf.ptr, this.n).workspaceBytes;
      if (ws > maxWs) maxWs = ws;
      ecReqBuf.free();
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
    // Pre-populate lynx_in_t for lynx_digest (SOURCE_SLOTS = 1, buffers = ro_t[n], count = n)
    dv.setUint32(base + 3328 + 0, 0, true);
    dv.setUint32(base + 3328 + 4, 0, true); // LYNX_EXACT_SLOTS
    dv.setUint32(base + 3328 + 8, base + 3584, true);
    dv.setUint32(base + 3328 + 12, this.k, true);
    dv.setUint32(base + 3328 + 16, 0, true);
    dv.setUint32(base + 3328 + 20, 0, true);
    dv.setUint32(base + 3328 + 24, 0, true);

    // Pre-populate lynx_exec_t for 1-worker workspace execution
    dv.setUint32(base + 3360 + 0, 0, true);
    dv.setUint32(base + 3360 + 4, 1, true); // workers = 1
    dv.setUint32(base + 3360 + 8, this._workspace.ptr, true);
    dv.setUint32(base + 3360 + 12, this._workspaceBytes, true);
    dv.setUint32(base + 3360 + 16, 0, true);
    dv.setUint32(base + 3360 + 20, 0, true);
    dv.setUint32(base + 3360 + 24, 0, true);
    dv.setUint32(base + 3360 + 28, 0, true);
  }

  /** Zero-copy Uint8Array view into shard i (0 <= i < n). */
  shardView(index) {
    if (index < 0 || index >= this.n) throw new RangeError(`Invalid shard index: ${index}`);
    return this._shardBufs[index].view;
  }

  /** Encode k data shards into n-k parity shards (zero allocations). */
  encode() {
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

  /** Verify stripe parity consistency; returns true if valid, false if corrupted. */
  verify() {
    const base = this._meta.ptr;
    const rc = this._lynx.exports.lynx_verify_shards(
      this.plan.ptr,
      base + 2048,
      this._workspace.ptr,
      this._workspaceBytes,
      0,
    );
    if (rc === 0) return true;
    if (rc === -11 || rc === -18) return false; // LYNX_DATA_CORRUPTED / LYNX_INTEGRITY_FAILURE
    this._lynx._check(rc, "lynx_verify_shards");
    return false;
  }

  /** Recover erased shard indices in-place inside WASM linear memory (zero allocations). */
  recoverErasures(erasedNodes) {
    const base = this._meta.ptr;
    const dv = this._lynx._dv();
    writeMaskAt(dv, base + 3072, erasedNodes);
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

  /** Bounded-distance error + erasure correction in-place. Returns { errors, erasures, errorNodes }. */
  correctErrors(erasedNodes = [], errorBudget = LYNX_EC_MAX_RADIUS) {
    const base = this._meta.ptr;
    const dv = this._lynx._dv();
    dv.setUint32(base + 3136 + 0, LynxEcMode.BOUNDED_DISTANCE, true);
    dv.setUint32(base + 3136 + 4, errorBudget >>> 0, true);
    writeMaskAt(dv, base + 3136 + 8, erasedNodes);

    const rc = this._lynx.exports.lynx_correct_errors(
      this.plan.ptr,
      base + 3136,
      base + 2048,
      this._workspace.ptr,
      this._workspaceBytes,
      base + 3200,
      0,
    );
    this._lynx._check(rc, "lynx_correct_errors");
    const rdv = this._lynx._dv();
    return {
      errors: rdv.getUint32(base + 3200 + 8, true),
      erasures: rdv.getUint32(base + 3200 + 12, true),
      errorNodes: readMaskNodes(rdv, base + 3200 + 24),
    };
  }

  /** Compute 32-byte VTC SHA-256 stripe commitment (copied out into a 32-byte Uint8Array). */
  digest(stripeId = 1n, generation = 1n) {
    const base = this._meta.ptr;
    const rc = this._lynx.exports.lynx_digest(
      this.plan.ptr,
      base + 3328,
      BigInt(stripeId),
      BigInt(generation),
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
        this._shardBufs[i].free();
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
  }

  requirements(op, schedulePtr = 0, ecReqPtr = 0, descriptors = 0) {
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

  createStripe() {
    return new LynxStripe(this);
  }

  createRepairSchedule(wantedNodes, unavailableNodes = wantedNodes, method = LynxRepairMode.AUTO) {
    const scratch = this._lynx._scratchPtr;
    const dv = this._lynx._dv();
    // lynx_repair_request_t at scratch (112 bytes), out schedule* at scratch + 128, info at scratch + 256 (256 bytes)
    writeMaskAt(dv, scratch + 0, unavailableNodes);
    writeMaskAt(dv, scratch + 32, wantedNodes);
    writeMaskAt(dv, scratch + 64, []);
    dv.setUint32(scratch + 96, method >>> 0, true);
    dv.setUint32(scratch + 100, 0, true); // MIN_BYTES
    dv.setUint32(scratch + 104, 0, true); // TRUST_INPUTS
    dv.setUint32(scratch + 108, 0, true); // uncapped

    let rc = this._lynx.exports.lynx_schedule_create(this.ptr, scratch, 0, scratch + 128);
    this._lynx._check(rc, "lynx_schedule_create");
    const dvAfter = this._lynx._dv();
    const schedPtr = dvAfter.getUint32(scratch + 128, true);

    rc = this._lynx.exports.lynx_schedule_info(schedPtr, scratch + 256);
    if (rc !== 0) {
      this._lynx.exports.lynx_schedule_destroy(schedPtr);
      this._lynx._check(rc, "lynx_schedule_info");
    }

    const dv2 = this._lynx._dv();
    const base = scratch + 256;
    const helperCount = dv2.getUint32(base + 12, true);
    const readCount = dv2.getUint32(base + 16, true);
    const logicalBytes = Number(dv2.getBigUint64(base + 56, true));
    const physicalBytes = Number(dv2.getBigUint64(base + 72, true));
    const outputBytes = Number(dv2.getBigUint64(base + 88, true));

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

    const need = this.requirements(LynxOp.REPAIR, schedPtr, 0, exactCount + outCount + 2);
    return new LynxRepairSchedule(
      this,
      schedPtr,
      { helperCount, readCount, logicalBytes, physicalBytes, outputBytes, exactExtents, outputExtents },
      need.workspaceBytes,
    );
  }

  dispose() {
    if (this.ptr !== 0) {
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
    const n = Math.max(64, byteLength >>> 0);
    const ptr = this.exports.lynx_alloc_aligned(n) >>> 0;
    if (ptr === 0) throw new LynxError(-19, "lynx_alloc_aligned returned NULL", "allocAligned");
    return new LynxBuffer(this, ptr, byteLength >>> 0);
  }

  _writeConfig(ptr, cfg) {
    const dv = new DataView(this.memory.buffer, ptr, 32);
    dv.setUint32(0, (cfg.profile ?? LynxProfile.AUTO) >>> 0, true);
    dv.setUint32(4, (cfg.layout ?? LynxLayout.AUTO) >>> 0, true);
    dv.setUint32(8, (cfg.layoutParameter ?? 0) >>> 0, true);
    dv.setUint32(12, cfg.k >>> 0, true);
    dv.setUint32(16, cfg.r >>> 0, true);
    dv.setUint32(20, (cfg.l ?? 0) >>> 0, true);
    dv.setBigUint64(24, BigInt(cfg.shardBytes ?? 0), true);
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

  describe(cfg, isa = LynxIsa.AUTO) {
    const cfgPtr = this._scratchPtr;
    const infoPtr = cfgPtr + 64;
    this._writeConfig(cfgPtr, cfg);
    const rc = this.exports.lynx_describe(cfgPtr, isa >>> 0, infoPtr);
    this._check(rc, "lynx_describe");
    return this._readInfo(infoPtr);
  }

  createPlan(cfg, isa = LynxIsa.AUTO) {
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

  xorDiff(oldBuf, newBuf, diffBuf, byteLength = oldBuf.byteLength) {
    const rc = this.exports.lynx_xor_diff(oldBuf.ptr, newBuf.ptr, diffBuf.ptr, byteLength >>> 0);
    this._check(rc, "lynx_xor_diff");
  }

  dispose() {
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
