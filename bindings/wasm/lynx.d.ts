/**
 * TypeScript declarations for Lynx Zero-Copy WebAssembly Bindings (LYNX_2.0 C11 ABI).
 */

export const LYNX_ABI_VERSION: 0x00020000;
export const LYNX_ALIGNMENT: 64;
export const LYNX_HASH_BYTES: 32;
export const LYNX_WIRE_BYTES: 64;
export const LYNX_EC_MAX_RADIUS: number;

export const LYNX_MIN_COST: 1;
export const LYNX_MIN_FANOUT: 2;
export const LYNX_MIN_TIME: 3;
export const LYNX_MIN_BYTES: 4;

export const LynxProfile: Readonly<{
  AUTO: 0;
  CLAY_SHARED16: 101;
  SHARED16_R6: 105;
  FLAT64_R6: 106;
  TRANSPOSE_FLAT_T16: 230;
  LRC_MR_SUMRANK: 300;
  LRC_MR2_GF8: 311;
  LRC_MR3_GF8: 312;
}>;

export const LynxLayout: Readonly<{
  AUTO: 0;
  LINEAR: 1;
  SHARED_ROTATE: 7;
  CIRCULAR_INTERLEAVED: 8;
  DIAGONAL_MDS: 9;
}>;

export function lrcLogicalToRingSlot(k: number, l: number, r: number, logicalNode: number): number;
export function lrcRingSlotToLogical(k: number, l: number, r: number, ringSlot: number): number;
export function flatT16LogicalToPhysicalSlot(logicalNode: number, stripeId: number | bigint): number;
export function flatT16PhysicalToLogicalSlot(physicalSlot: number, stripeId: number | bigint): number;
export function flatT16DiagonalLogicalToPhysicalSector(
  node: number,
  totalSectors: number,
  logicalPlane: number,
  planeSector: number
): number;
export function flatT16DiagonalPhysicalToLogicalSector(
  node: number,
  totalSectors: number,
  physicalSector: number
): { plane: number; sector: number } | null;

export const LynxIsa: Readonly<{
  AUTO: 0;
  SCALAR: 1;
  SSSE3: 2;
  AVX2: 3;
  AVX2_GFNI: 4;
  AVX512: 5;
  AVX512_GFNI: 6;
  NEON: 7;
  WASM_SIMD128: 8;
}>;

export const LynxOp: Readonly<{
  ENCODE: 1;
  REPAIR: 2;
  VERIFY: 5;
  LOCATE: 6;
  CORRECT: 7;
  DIGEST: 13;
}>;

export const LynxRepairMode: Readonly<{
  AUTO: 0;
  SINGLE: 1;
  PAIR: 2;
  FULL: 4;
  LOCAL_GROUP: 6;
  MULTI: 8;
}>;

export const LynxRepairObjective: Readonly<{
  AUTO: 0;
  MIN_COST: 1;
  MIN_FANOUT: 2;
  MIN_TIME: 3;
  MIN_BYTES: 4;
}>;

export const LynxWorkloadKind: Readonly<{
  AUTO: 0;
  OBJECT: 1;
  MUTABLE: 2;
  ARCHIVE: 3;
}>;

export const LynxNodeKind: Readonly<{
  DATA: 1;
  LOCAL: 2;
  GLOBAL: 3;
}>;

export const LynxIoPolicyMode: Readonly<{
  EXACT: 0;
  DEVICE: 1;
}>;

export const LynxTrust: Readonly<{
  TRUST_INPUTS: 1;
  REQUIRE_LEAVES: 2;
}>;

export const LynxCap: Readonly<{
  MDS: bigint;
  MR: bigint;
  BDD: bigint;
  AUTH_PMDS: bigint;
  LEAVES: bigint;
}>;

export const LynxEcMode: Readonly<{
  BOUNDED_DISTANCE: 0;
  AUTH_PMDS: 2;
}>;

export interface LynxConfig {
  profile?: number;
  layout?: number;
  layoutParameter?: number;
  k: number;
  r: number;
  l?: number;
  shardBytes: number | bigint;
}

export interface LynxResolvedConfig {
  profile: number;
  layout: number;
  layoutParameter: number;
  k: number;
  r: number;
  l: number;
  shardBytes: number;
}

export interface LynxWorkload {
  workload?: number;
  minDistance?: number;
  requireCaps?: number | bigint;
}

export interface LynxWireHeader {
  magic?: Uint8Array;
  wireVersion?: number;
  family: number;
  profile: number;
  layout: number;
  layoutParameter?: number;
  k: number;
  r: number;
  l?: number;
  alpha: number;
  shardBytes: number | bigint;
  fieldTag: number;
  ringParam?: number;
  generatorTag: number;
  groupTag?: number;
  reserved0?: number;
  reserved1?: number;
}

export interface LynxInfo {
  profile: number;
  n: number;
  alpha: number;
  symbolBytes: number;
  distance: number;
  isa: number;
  caps: bigint;
  subpacketBytes: number;
  minShardBytes: number;
  shardMultiple: number;
  planBytes: number;
  wire: Uint8Array;
  wireHash: Uint8Array;
}

export interface LynxNodeInfo {
  node: number;
  kind: number;
  localGroup: number;
  rackGroup: number;
  repairGroup: number;
  position: number;
  caps: bigint;
}

export interface LynxPlaneExtent {
  offset: number;
  length: number;
  component: number;
  repairGroup: number;
}

export interface LynxRangeExtent {
  node: number;
  role: number;
  off: number;
  len: number;
}

export interface LynxSourceExtent {
  kind: number;
  node: number;
  region: number;
  memAlign: number;
  off: number;
  len: number;
}

export interface LynxIoPolicy {
  policy?: number;
  sectorBytes?: number;
  maxExtentsPerHelper?: number;
  maxOverreadBytes?: number | bigint;
  maxReadBytes?: number | bigint;
}

export interface LynxRepairOptions {
  unavailable?: ReadonlyArray<number>;
  slow?: ReadonlyArray<number>;
  method?: number;
  objective?: number;
  trust?: number;
  maxHelpers?: number;
  ioPolicy?: LynxIoPolicy | null;
}

export interface LynxRepairSizes {
  storageBytes: number;
  scratchBytes: number;
}

export interface LynxRequirements {
  alignment: number;
  workspaceBytes: number;
  stagingBytes: number;
}

export interface LynxStripeAuth {
  stripeId?: bigint | number;
  generation?: bigint | number;
  expectedDigest: Uint8Array;
}

export interface LynxEcReport {
  mode: number;
  errors: number;
  erasures: number;
  rank: number;
  authenticated: boolean;
  errorNodes: number[];
  erasedNodes: number[];
}

export interface LynxBatchJob {
  stripe: LynxStripe;
  outputs: ReadonlyArray<LynxBuffer>;
}

export class LynxError extends Error {
  readonly code: number;
  constructor(code: number, message: string, op: string);
}

export class LynxBuffer {
  ptr: number;
  readonly byteLength: number;
  readonly view: Uint8Array;
  free(): void;
}

export class LynxRepairSchedule {
  readonly plan: LynxPlan;
  ptr: number;
  readonly objective: number;
  readonly method: number;
  readonly maxHelpers: number;
  readonly trust: number;
  readonly helperCount: number;
  readonly readCount: number;
  readonly helpers: ReadonlyArray<number>;
  readonly logicalBytes: number;
  readonly physicalBytes: number;
  readonly overreadBytes: number;
  readonly outputBytes: number;
  readonly exactExtents: ReadonlyArray<LynxRangeExtent>;
  readonly sourceExtents: ReadonlyArray<LynxSourceExtent>;
  readonly outputExtents: ReadonlyArray<LynxRangeExtent>;
  readonly wireHash: Uint8Array;
  readonly recipeHash: Uint8Array;
  readonly bindingHash: Uint8Array;
  readonly srcBuffer: LynxBuffer;
  readonly dstBuffer: LynxBuffer;
  readonly srcView: Uint8Array;
  readonly dstView: Uint8Array;
  gatherFromStripe(stripe: LynxStripe): void;
  execute(): void;
  rebindIo(ioPolicy?: LynxIoPolicy | null): LynxRepairSchedule;
  dispose(): void;
}

export class LynxStripe {
  readonly plan: LynxPlan;
  readonly k: number;
  readonly n: number;
  readonly m: number;
  readonly shardBytes: number;
  shardView(index: number): Uint8Array;
  encode(): void;
  verify(auth?: LynxStripeAuth | null): boolean;
  locate(
    erasedNodes?: ReadonlyArray<number>,
    errorBudget?: number,
    mode?: number,
    auth?: LynxStripeAuth | null
  ): LynxEcReport;
  recoverErasures(erasedNodes: ReadonlyArray<number>): void;
  correctErrors(
    erasedNodes?: ReadonlyArray<number>,
    errorBudget?: number,
    mode?: number,
    auth?: LynxStripeAuth | null
  ): LynxEcReport;
  digest(stripeId?: bigint | number, generation?: bigint | number): Uint8Array;
  dispose(): void;
}

export class LynxPlan {
  ptr: number;
  readonly k: number;
  readonly r: number;
  readonly l: number;
  readonly n: number;
  readonly shardBytes: number;
  readonly info: LynxInfo;
  nodeInfo(nodeIndex: number): LynxNodeInfo;
  planeInfo(nodeIndex: number, logicalPlane: number): LynxPlaneExtent;
  requirements(op: number, schedulePtr?: number, ecReqPtr?: number, descriptors?: number): LynxRequirements;
  createStripe(): LynxStripe;
  repairSizes(
    wantedNodes: ReadonlyArray<number>,
    unavailableNodes?: ReadonlyArray<number>,
    methodOrOptions?: number | LynxRepairOptions
  ): LynxRepairSizes;
  rebindSizes(schedule: LynxRepairSchedule, ioPolicy?: LynxIoPolicy | null): LynxRepairSizes;
  createRepairSchedule(
    wantedNodes: ReadonlyArray<number>,
    unavailableNodes?: ReadonlyArray<number>,
    methodOrOptions?: number | LynxRepairOptions
  ): LynxRepairSchedule;
  repairBatch(
    schedule: LynxRepairSchedule,
    jobs: ReadonlyArray<LynxBatchJob>,
    throwOnError?: boolean
  ): Int32Array;
  dispose(): void;
}

export class LynxWasm {
  readonly module: WebAssembly.Module;
  readonly instance: WebAssembly.Instance;
  readonly exports: WebAssembly.Exports;
  readonly memory: WebAssembly.Memory;
  readonly abiVersion: number;
  readonly detectedIsa: number;
  allocAligned(byteLength: number): LynxBuffer;
  recommendProfile(requested: LynxConfig, workload?: LynxWorkload | null): LynxResolvedConfig;
  roundShardBytes(cfg: LynxConfig, requestedBytes: number | bigint): number;
  wirePack(header: LynxWireHeader): Uint8Array;
  wireUnpack(wire: Uint8Array): Required<LynxWireHeader>;
  describe(cfg: LynxConfig, isa?: number): LynxInfo;
  inspectWire(wire: Uint8Array, isa?: number): LynxInfo;
  createPlan(cfg: LynxConfig, isa?: number): LynxPlan;
  createPlanFromWire(wire: Uint8Array, isa?: number): LynxPlan;
  xorDiff(oldBuf: LynxBuffer, newBuf: LynxBuffer, diffBuf: LynxBuffer, byteLength?: number): void;
  dispose(): void;
}

export function loadLynxWasm(
  source: BufferSource | WebAssembly.Module | Response | PromiseLike<Response>
): Promise<LynxWasm>;

/** Return null from readBytes for a tier that is not installed. */
export function loadLynxWasmAuto(
  readBytes: (filename: string) => ArrayBuffer | Uint8Array | null | PromiseLike<ArrayBuffer | Uint8Array | null>
): Promise<{ tier: "relaxed_simd128" | "simd128" | "scalar"; codec: LynxWasm }>;
