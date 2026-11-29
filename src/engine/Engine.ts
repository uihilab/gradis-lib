/**
 * Engine: the GPU shallow-water engine. State stays on the GPU in persistent storage buffers; advancing never reads
 * it back. Reads are explicit (readDepth / readState through persistent staging buffers, sample() for a set of cells,
 * maxima() for the running envelope), and the buffers themselves are exposed for zero-copy use in other WebGPU passes.
 *
 * Grid: row-major, row 0 north, `width` x `height` cells of equal area dx^2 with aspect dy/dx = cellAspect. Terrain [m],
 * depth [m], velocity [m/s] (FluxCell and the CFL schemes; the others store per-step depth fluxes in velX/velY).
 * Cells with mask != 0 are outside the domain (an open sink). The four grid edges are open.
 *
 * Water: initial depth, point inflows [m3/s], river inflow lines with a hydrograph [m3/s] (the discharge spread over the
 * line's cells), uniform rain and per-cell rain [m/s]. Sources are uploaded once and only re-sent when they change.
 */
import { SHADERS } from './shaders.js';
import { FluxCell } from './FluxCell.js';
import { SOLVERS, CFL_SOLVERS, maxSubstep, isSolverName, type SolverName } from './solvers.js';

declare const GPUBufferUsage: Record<'STORAGE' | 'COPY_SRC' | 'COPY_DST' | 'UNIFORM' | 'MAP_READ', number>;
declare const GPUShaderStage: Record<'COMPUTE', number>;
declare const GPUMapMode: Record<'READ', number>;

const WG = 16;
const EXCLUDED = 2;                  // mask value the shaders treat as outside the domain
const MAX_BATCH = 256;               // substeps per GPU submission (explicit schemes), and at most
const CELL_STEPS_PER_SUBMIT = 1e8;   // this many cell-substeps, so a submission stays under the OS GPU watchdog
const MAX_INJECT = 65536;            // source cells injected per substep

export interface EngineOptions {
  /** Terrain [m], row-major, row 0 north. */
  terrain: Float32Array;
  width: number;
  height: number;
  /** Equal-area cell size [m] (sqrt(dx * dy)). */
  dx: number;
  /** Cell aspect dy / dx (1 for square cells). */
  cellAspect?: number;
  /** Cells outside the domain: nonzero = excluded. */
  mask?: Uint8Array;
  solver?: SolverName;
  gravity?: number;
  /** Track the maximum depth and speed of every cell on the GPU (read with maxima()). */
  trackMaxima?: boolean;
}

interface PointSource { id: string; kind: 'point'; cells: number[]; rate: number }
interface RiverSource { id: string; kind: 'river'; cells: number[]; q: number; hydrograph: { t: number; q: number }[] | null; t0: number }
type Source = PointSource | RiverSource;

const INJECT_WGSL = /* wgsl */`
@group(0) @binding(0) var<storage, read>       indices : array<u32>;
@group(0) @binding(1) var<storage, read>       rates   : array<f32>;     // [m/s]
@group(0) @binding(2) var<storage, read_write> water   : array<f32>;
struct Params { dt: f32, dx: f32, width: f32, height: f32, gravity: f32, diffusion: f32, minHeight: f32,
                sx: f32, sy: f32, rate: f32, pad0: f32, alphaMaxGlobal: f32 }
@group(0) @binding(3) var<uniform> params : Params;

// adds rate x the dt this substep's physics took (lax-friedrichs: CFL 0.45 on the reduced wave speed; others: params.dt),
// at most 0.5 m per cell and substep
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&indices)) { return; }
    let a = params.alphaMaxGlobal;
    let dt = select(params.dt, min(params.dt, 0.45 * params.dx / (a + 1e-8)), a > 1e-8);
    let k = indices[i];
    water[k] = max(water[k] + min(rates[i] * dt, 0.5), 0.0);
}`;

// Running maxima: depth and speed per cell (speed only where wet).
const MAXIMA_WGSL = /* wgsl */`
struct P { width: u32, height: u32, velInMs: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> water: array<f32>;
@group(0) @binding(2) var<storage, read> velX: array<f32>;
@group(0) @binding(3) var<storage, read> velY: array<f32>;
@group(0) @binding(4) var<storage, read_write> maxDepth: array<f32>;
@group(0) @binding(5) var<storage, read_write> maxSpeed: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.width || id.y >= p.height) { return; }
    let i = id.y * p.width + id.x;
    let h = water[i];
    if (h > maxDepth[i]) { maxDepth[i] = h; }
    if (p.velInMs == 1u && h > 1e-3) {
        let s = sqrt(velX[i] * velX[i] + velY[i] * velY[i]);
        if (s > maxSpeed[i]) { maxSpeed[i] = s; }
    }
}`;

// Gathers a list of cells (depth, u, v) into a small buffer for readback; velBase: the current velocity slot [cells].
const GATHER_WGSL = /* wgsl */`
struct P { velBase: u32, n: u32, pad0: u32, pad1: u32 }
@group(0) @binding(5) var<uniform> p: P;
@group(0) @binding(0) var<storage, read> cells: array<u32>;
@group(0) @binding(1) var<storage, read> water: array<f32>;
@group(0) @binding(2) var<storage, read> velX: array<f32>;
@group(0) @binding(3) var<storage, read> velY: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x;
    if (k >= p.n) { return; }
    let i = cells[k];
    out[3u * k] = water[i]; out[3u * k + 1u] = velX[p.velBase + i]; out[3u * k + 2u] = velY[p.velBase + i];
}`;

// One substep's dt as lax-friedrichs takes it, appended to a log (exact clock for advance()).
const DT_LOG_WGSL = /* wgsl */`
struct Params { dt: f32, dx: f32, width: f32, height: f32, gravity: f32, diffusion: f32, minHeight: f32,
                sx: f32, sy: f32, rate: f32, pad0: f32, alphaMaxGlobal: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> log: array<f32>;
@compute @workgroup_size(1) fn main() {
    let a = params.alphaMaxGlobal;
    let k = u32(log[0]);
    log[k + 1u] = select(params.dt, min(params.dt, 0.45 * params.dx / (a + 1e-8)), a > 1e-8);
    log[0] = f32(k + 1u);
}`;

export class Engine {
  readonly device: GPUDevice;
  readonly width: number;
  readonly height: number;
  readonly dx: number;
  readonly cellAspect: number;
  readonly gravity: number;

  // GPU state (exposed for zero-copy use; waterA holds the current depth whenever no advance is running).
  terrainBuffer!: GPUBuffer;
  waterA!: GPUBuffer;
  waterB!: GPUBuffer;
  velX!: GPUBuffer;
  velY!: GPUBuffer;
  manningBuffer!: GPUBuffer;
  maskBuffer!: GPUBuffer;
  maxDepthBuffer: GPUBuffer | null = null;
  maxSpeedBuffer: GPUBuffer | null = null;

  private terrain: Float32Array;
  private mask: Uint8Array;
  private solverName: SolverName;
  private fluxcell: FluxCell | null = null;
  private pingPong = 0;
  private time = 0;
  private rainUniform = 0;          // [m/s]
  private rainGrid: Float32Array | null = null;
  private hasRainGrid = false;
  private sources: Source[] = [];
  private dtGuess: number | null = null;
  private sourcesDirty = true;
  private injectCount = 0;
  private injectPrepared = -1;      // simulated time the injection arrays were last filled for

  private paramsBuffer!: GPUBuffer;
  private rainGridBuffer!: GPUBuffer;
  private alphaBuffer!: GPUBuffer;
  private alphaParams!: GPUBuffer;
  private srcIdx!: GPUBuffer; private srcRate!: GPUBuffer;
  private cpuIdx = new Uint32Array(MAX_INJECT); private cpuRate = new Float32Array(MAX_INJECT);
  private paramsScratch = new Float32Array(12);

  private physics: { pipeline: GPUComputePipeline; groups: [GPUBindGroup, GPUBindGroup] } | null = null;
  // face discharges of the local inertial scheme (two slots of qx | qy), allocated only while it is the solver
  private faceQ: GPUBuffer | null = null;
  private faceSlot: [GPUBuffer, GPUBuffer] | null = null;
  private faceDummy: GPUBuffer | null = null;
  private inject!: { pipeline: GPUComputePipeline; groups: [GPUBindGroup, GPUBindGroup] | null };
  private rain!: { pipeline: GPUComputePipeline; groups: [GPUBindGroup, GPUBindGroup] };
  private reduce!: { pipeline: GPUComputePipeline; groups: [GPUBindGroup, GPUBindGroup] };
  private dtLog!: { pipeline: GPUComputePipeline; group: GPUBindGroup; buffer: GPUBuffer; readback: GPUBuffer; bytes: number };
  private maximaPass: { pipeline: GPUComputePipeline; groups: [GPUBindGroup, GPUBindGroup]; params: GPUBuffer } | null = null;
  private staging: { h: GPUBuffer; u: GPUBuffer; v: GPUBuffer } | null = null;

  private constructor(device: GPUDevice, o: EngineOptions) {
    this.device = device;
    this.width = o.width; this.height = o.height;
    this.dx = o.dx; this.cellAspect = o.cellAspect && o.cellAspect > 0 ? o.cellAspect : 1;
    this.gravity = o.gravity ?? 9.81;
    this.terrain = new Float32Array(o.terrain);
    this.mask = o.mask ? Uint8Array.from(o.mask, v => (v ? EXCLUDED : 0)) : new Uint8Array(o.width * o.height);
    this.solverName = o.solver ?? 'fluxcell';
  }

  static async create(device: GPUDevice, o: EngineOptions): Promise<Engine> {
    const n = o.width * o.height;
    if (o.terrain.length !== n) throw new Error(`terrain has ${o.terrain.length} values, expected ${n}`);
    if (o.mask && o.mask.length !== n) throw new Error(`mask has ${o.mask.length} values, expected ${n}`);
    if (!(o.dx > 0)) throw new Error('dx must be > 0');
    if (o.solver && !isSolverName(o.solver)) throw new Error(`unknown solver ${o.solver}`);
    const need = 8 * n;   // the largest buffer: velocity, two slots of f32
    if (need > device.limits.maxStorageBufferBindingSize || need > device.limits.maxBufferSize)
      throw new Error(`grid of ${n} cells needs ${need} B buffers; the device allows ${device.limits.maxStorageBufferBindingSize} B ` +
                      '(request the adapter limits: see requestDevice())');
    const e = new Engine(device, o);
    // non-finite terrain is outside the domain; the shaders need a finite value there
    for (let i = 0; i < n; i++) if (!Number.isFinite(e.terrain[i])) { e.terrain[i] = 0; e.mask[i] = EXCLUDED; }
    await e.init(!!o.trackMaxima);
    return e;
  }

  // ── setup ──────────────────────────────────────────────────────────────────────────────────

  private storage(label: string, data: ArrayBufferView | number): GPUBuffer {
    const size = typeof data === 'number' ? data : data.byteLength;
    const b = this.device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    if (typeof data !== 'number') this.device.queue.writeBuffer(b, 0, data as any);
    return b;
  }

  private async init(trackMaxima: boolean) {
    const d = this.device, n = this.width * this.height, bytes = 4 * n;
    this.paramsBuffer = d.createBuffer({ label: 'params', size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.terrainBuffer = this.storage('terrain', this.terrain);
    this.waterA = this.storage('waterA', bytes);
    this.waterB = this.storage('waterB', bytes);
    this.velX = this.storage('velX', 2 * bytes);          // two slots: some schemes ping-pong their fluxes
    this.velY = this.storage('velY', 2 * bytes);
    this.manningBuffer = this.storage('manning', new Float32Array(n).fill(0.035));
    this.maskBuffer = this.storage('mask', Uint32Array.from(this.mask));
    this.rainGridBuffer = this.storage('rainGrid', bytes);
    this.alphaBuffer = this.storage('alphaMax', 4);
    this.alphaParams = d.createBuffer({ label: 'alphaParams', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(this.alphaParams, 0, new Float32Array([this.width, this.height, this.gravity, 0]));
    this.srcIdx = this.storage('srcIdx', 4 * MAX_INJECT);
    this.srcRate = this.storage('srcRate', 4 * MAX_INJECT);

    const both = (layout: GPUBindGroupLayout, entries: (water: GPUBuffer, other: GPUBuffer) => GPUBindGroupEntry[]): [GPUBindGroup, GPUBindGroup] =>
      [d.createBindGroup({ layout, entries: entries(this.waterA, this.waterB) }), d.createBindGroup({ layout, entries: entries(this.waterB, this.waterA) })];

    const injectPipeline = d.createComputePipeline({ label: 'inject', layout: 'auto', compute: { module: d.createShaderModule({ code: INJECT_WGSL }), entryPoint: 'main' } });
    this.inject = { pipeline: injectPipeline, groups: null };

    const rainPipeline = d.createComputePipeline({ label: 'rain', layout: 'auto', compute: { module: d.createShaderModule({ code: SHADERS['rainfall.wgsl'] }), entryPoint: 'main' } });
    this.rain = { pipeline: rainPipeline, groups: both(rainPipeline.getBindGroupLayout(0), w => [
      { binding: 0, resource: { buffer: this.paramsBuffer } }, { binding: 1, resource: { buffer: w } },
      { binding: 2, resource: { buffer: this.rainGridBuffer } }, { binding: 3, resource: { buffer: this.maskBuffer } }]) };

    const reducePipeline = d.createComputePipeline({ label: 'alpha-max', layout: 'auto', compute: { module: d.createShaderModule({ code: SHADERS['alpha-max-reduce.wgsl'] }), entryPoint: 'main' } });
    this.reduce = { pipeline: reducePipeline, groups: both(reducePipeline.getBindGroupLayout(0), w => [
      { binding: 0, resource: { buffer: this.alphaParams } }, { binding: 1, resource: { buffer: w } },
      { binding: 2, resource: { buffer: this.velX } }, { binding: 3, resource: { buffer: this.velY } }, { binding: 4, resource: { buffer: this.alphaBuffer } }]) };

    const logBytes = 4 * (MAX_BATCH + 1);
    const logBuffer = this.storage('dtLog', logBytes);
    const logPipeline = d.createComputePipeline({ label: 'dt-log', layout: 'auto', compute: { module: d.createShaderModule({ code: DT_LOG_WGSL }), entryPoint: 'main' } });
    this.dtLog = { pipeline: logPipeline, buffer: logBuffer, bytes: logBytes,
      readback: d.createBuffer({ label: 'dtLog readback', size: logBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      group: d.createBindGroup({ layout: logPipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } }, { binding: 1, resource: { buffer: logBuffer } }] }) };

    if (trackMaxima) this.enableMaxima();
    await this.applySolver(this.solverName, true);
  }

  private buildPhysics(shader: string) {
    const d = this.device, ro = 'read-only-storage' as GPUBufferBindingType;
    const layout = d.createBindGroupLayout({ label: 'physics', entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: ro } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: ro } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: ro } },
      { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: ro } },
      { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ] });
    const n = this.width * this.height;
    if (!this.faceSlot) {
      const mk = (s: number) => { const b = d.createBuffer({ label: `faceSlot${s}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
                                  d.queue.writeBuffer(b, 0, new Uint32Array([s, n, 0, 0])); return b; };
      this.faceSlot = [mk(0), mk(1)];
      this.faceDummy = this.storage('faceDummy', 16);
    }
    const inertial = shader === 'diffusive-wave-manning.wgsl';
    if (inertial && !this.faceQ) this.faceQ = this.storage('faceQ', 16 * n);   // zeroed: starts from rest
    if (!inertial && this.faceQ) { this.faceQ.destroy(); this.faceQ = null; }
    const faces = this.faceQ ?? this.faceDummy!;
    const pipeline = d.createComputePipeline({ label: shader, layout: d.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: d.createShaderModule({ label: shader, code: SHADERS[shader] }), entryPoint: 'main' } });
    const group = (a: GPUBuffer, b: GPUBuffer) => d.createBindGroup({ layout, entries: [
      { binding: 0, resource: { buffer: this.paramsBuffer } }, { binding: 1, resource: { buffer: this.terrainBuffer } },
      { binding: 2, resource: { buffer: a } }, { binding: 3, resource: { buffer: b } },
      { binding: 4, resource: { buffer: this.velX } }, { binding: 5, resource: { buffer: this.velY } },
      { binding: 6, resource: { buffer: this.manningBuffer } }, { binding: 7, resource: { buffer: this.maskBuffer } },
      { binding: 8, resource: { buffer: this.faceSlot![a === this.waterA ? 0 : 1] } }, { binding: 9, resource: { buffer: faces } }] });
    this.physics = { pipeline, groups: [group(this.waterA, this.waterB), group(this.waterB, this.waterA)] };
  }

  /** Starts tracking the per-cell maximum depth and speed on the GPU (from now on). */
  enableMaxima() {
    if (this.maximaPass) return;
    const d = this.device, n = this.width * this.height;
    this.maxDepthBuffer = this.storage('maxDepth', 4 * n);
    this.maxSpeedBuffer = this.storage('maxSpeed', 4 * n);
    const params = d.createBuffer({ label: 'maxima params', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const pipeline = d.createComputePipeline({ label: 'maxima', layout: 'auto', compute: { module: d.createShaderModule({ code: MAXIMA_WGSL }), entryPoint: 'main' } });
    const g = (w: GPUBuffer) => d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: params } }, { binding: 1, resource: { buffer: w } },
      { binding: 2, resource: { buffer: this.velX, size: 4 * n } }, { binding: 3, resource: { buffer: this.velY, size: 4 * n } },
      { binding: 4, resource: { buffer: this.maxDepthBuffer! } }, { binding: 5, resource: { buffer: this.maxSpeedBuffer! } }] });
    this.maximaPass = { pipeline, params, groups: [g(this.waterA), g(this.waterB)] };
  }

  // ── solver ─────────────────────────────────────────────────────────────────────────────────

  get solver(): SolverName { return this.solverName; }
  /** Velocity buffers hold m/s (FluxCell, lax-friedrichs) rather than per-step depth fluxes. */
  private get batchCap(): number { return Math.max(1, Math.min(MAX_BATCH, Math.floor(CELL_STEPS_PER_SUBMIT / (this.width * this.height)))); }

  get velocityInMs(): boolean { return this.solverName === 'fluxcell' || CFL_SOLVERS.has(this.solverName); }

  async setSolver(name: SolverName): Promise<void> {
    if (!isSolverName(name)) throw new Error(`unknown solver ${name}`);
    if (name !== this.solverName) await this.applySolver(name, false);
  }

  private async applySolver(name: SolverName, first: boolean) {
    const wasInMs = first ? true : this.velocityInMs, wasFluxCell = !!this.fluxcell;
    this.solverName = name;
    // under FluxCell the explicit pipeline is kept built with lax-friedrichs (its velocities are m/s too)
    this.buildPhysics(SOLVERS[name].shader ?? 'lax-friedrichs.wgsl');
    if (this.fluxcell && name !== 'fluxcell') { this.fluxcell.destroy(); this.fluxcell = null; }
    if (name === 'fluxcell') {
      this.fluxcell?.destroy();
      if (this.pingPong === 1) {
        const enc = this.device.createCommandEncoder();
        enc.copyBufferToBuffer(this.waterB, 0, this.waterA, 0, 4 * this.width * this.height);
        this.device.queue.submit([enc.finish()]);
      }
      this.fluxcell = await FluxCell.create(this, wasInMs);
      this.pingPong = 0;
    } else if (CFL_SOLVERS.has(name) && !wasInMs && !wasFluxCell) {
      // the reduced wave speed reads the previous velocities: start from rest after a flux-storing scheme
      const zeros = new Float32Array(2 * this.width * this.height);
      this.device.queue.writeBuffer(this.velX, 0, zeros);
      this.device.queue.writeBuffer(this.velY, 0, zeros);
    }
    this.dtGuess = null;
  }

  // ── inputs ─────────────────────────────────────────────────────────────────────────────────

  /** Manning's n: one value, or one per cell. */
  setManning(n: number | Float32Array) {
    const N = this.width * this.height;
    const map = typeof n === 'number' ? new Float32Array(N).fill(n) : n;
    if (map.length !== N) throw new Error(`manning has ${map.length} values, expected ${N}`);
    this.device.queue.writeBuffer(this.manningBuffer, 0, map as any);
    this.fluxcell?.setManning(map);
  }

  /** Writes depth [m] (and optionally velocity [m/s]) as the current state. */
  writeState(h: Float32Array, u: Float32Array | null = null, v: Float32Array | null = null) {
    const N = this.width * this.height, q = this.device.queue;
    if (h.length !== N) throw new Error(`depth has ${h.length} values, expected ${N}`);
    q.writeBuffer(this.pingPong === 1 ? this.waterB : this.waterA, 0, h as any);
    if (u) q.writeBuffer(this.velX, 0, u as any);
    if (v) q.writeBuffer(this.velY, 0, v as any);
    if (u || v) this.fluxcell?.markVelocityWritten();
  }

  /** Uniform rain [m/s] over the active cells. */
  setRain(rate: number) { this.rainUniform = Math.max(0, rate || 0); }

  /** Per-cell rain [m/s] (row-major), added to the uniform rate; null removes it. */
  setRainGrid(rate: Float32Array | null) {
    if (rate && rate.length !== this.width * this.height) throw new Error(`rain grid has ${rate.length} values, expected ${this.width * this.height}`);
    this.rainGrid = rate ? new Float32Array(rate) : null;
    this.hasRainGrid = !!rate;
    if (rate) this.device.queue.writeBuffer(this.rainGridBuffer, 0, this.rainGrid as any);
  }

  /** Point inflow [m3/s] spread over the cells within `radius` cells of (col, row). */
  addPointInflow(id: string, col: number, row: number, rate: number, radius = 0): void {
    this.removeSource(id);
    const cells: number[] = [], r = Math.max(0, Math.round(radius)), cx = Math.round(col), cy = Math.round(row);
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const x = cx + dx, y = cy + dy;
      if (dx * dx + dy * dy <= r * r && x >= 0 && x < this.width && y >= 0 && y < this.height && !this.mask[y * this.width + x]) cells.push(y * this.width + x);
    }
    if (!cells.length) throw new Error(`point inflow ${id}: no active cell at (${col}, ${row})`);
    this.sources.push({ id, kind: 'point', cells, rate });
    this.sourcesDirty = true;
  }

  /**
   * River inflow along a line from (col0, row0) to (col1, row1): discharge [m3/s], constant or a hydrograph (t [s] from
   * now, q [m3/s]), spread evenly over the line's active cells as a source. Cells within four cells of an open edge are
   * left out when the line has others.
   */
  addRiverInflow(id: string, col0: number, row0: number, col1: number, row1: number, discharge: number | { t: number; q: number }[]): void {
    this.removeSource(id);
    const W = this.width, H = this.height, raw: [number, number][] = [];
    const dxL = Math.abs(col1 - col0), dyL = Math.abs(row1 - row0), sx = col0 < col1 ? 1 : -1, sy = row0 < row1 ? 1 : -1;
    let err = dxL - dyL, cx = Math.round(col0), cy = Math.round(row0);
    const ex = Math.round(col1), ey = Math.round(row1);
    for (let k = 0; k < 1 << 16; k++) {                      // Bresenham
      if (cx >= 0 && cx < W && cy >= 0 && cy < H) raw.push([cx, cy]);
      if (cx === ex && cy === ey) break;
      const e2 = 2 * err;
      if (e2 > -dyL) { err -= dyL; cx += sx; }
      if (e2 < dxL) { err += dxL; cy += sy; }
    }
    const EDGE = 4, active = ([x, y]: [number, number]) => !this.mask[y * W + x];
    let keep = raw.filter(([x, y]) => x >= EDGE && x < W - EDGE && y >= EDGE && y < H - EDGE && active([x, y]));
    if (!keep.length) keep = raw.filter(active);
    if (!keep.length) throw new Error(`river inflow ${id}: the line has no active cell`);
    const hydro = Array.isArray(discharge) ? discharge.map(p => ({ t: p.t, q: p.q })).sort((a, b) => a.t - b.t) : null;
    this.sources.push({ id, kind: 'river', cells: keep.map(([x, y]) => y * W + x), q: Array.isArray(discharge) ? 0 : discharge, hydrograph: hydro, t0: this.time });
    this.sourcesDirty = true;
  }

  /** Removes an inflow by id. */
  removeSource(id: string) {
    const s = this.sources.find(x => x.id === id);
    if (!s) return;
    this.sources = this.sources.filter(x => x !== s);
    this.sourcesDirty = true;
  }

  get inflowIds(): string[] { return this.sources.map(s => s.id); }

  private riverQ(s: RiverSource, t: number): number {
    const h = s.hydrograph;
    if (!h || h.length === 0) return s.q;
    const tt = t - s.t0;
    if (tt <= h[0].t) return h[0].q;
    if (tt >= h[h.length - 1].t) return h[h.length - 1].q;
    let k = 0;
    while (k < h.length - 2 && tt > h[k + 1].t) k++;
    const a = h[k], b = h[k + 1];
    return a.q + (b.t === a.t ? 0 : (tt - a.t) / (b.t - a.t)) * (b.q - a.q);
  }

  // ── advancing ──────────────────────────────────────────────────────────────────────────────

  /** Simulated time [s]. */
  get t(): number { return this.time; }

  /**
   * Advances exactly `seconds` of simulated time on the GPU and waits for it; nothing is read back. Forcing
   * (hydrographs) is taken at the interval's midpoint, so call it with intervals short against the hydrograph.
   */
  async advance(seconds: number): Promise<{ steps: number; advanced: number }> {
    if (!(seconds > 0)) return { steps: 0, advanced: 0 };
    const tMid = this.time + seconds / 2;
    let result: { steps: number; advanced: number };
    if (this.fluxcell) {
      this.fluxcell.setRain(this.rainUniform, this.hasRainGrid ? this.rainGrid : null);
      this.fluxcell.setContributions(this.contributions(tMid));
      result = await this.fluxcell.advance(seconds);
    } else if (CFL_SOLVERS.has(this.solverName)) {
      result = await this.advanceLogged(seconds, tMid);
    } else {
      result = await this.advanceFixed(seconds, tMid);
    }
    if (this.maximaPass) this.updateMaxima();
    this.time += seconds;
    return result;
  }

  // Point and river inflows as per-cell rates [m/s] (FluxCell).
  private contributions(t: number): Map<number, number> {
    const rates = new Map<number, number>(), area = this.dx * this.dx;
    const add = (i: number, r: number) => { if (r > 0 && Number.isFinite(r)) rates.set(i, (rates.get(i) ?? 0) + r); };
    for (const s of this.sources) {
      if (s.kind === 'point') for (const i of s.cells) add(i, s.rate / s.cells.length / area);
      else { const Q = this.riverQ(s, t); for (const i of s.cells) add(i, Q / (s.cells.length * area)); }
    }
    return rates;
  }

  // CFL schemes (lax-friedrichs, local inertial, kinematic wave): batches of K substeps at dt = remaining / K; each substep takes min(dt, CFL dt) on the GPU and logs
  // it, and the time advanced is the sum of the logged dts, so the interval ends exactly. K follows the dt the previous
  // batch took.
  private async advanceLogged(seconds: number, tMid: number) {
    let remaining = seconds, steps = 0, guess = this.dtGuess ?? seconds;
    for (let guard = 0; remaining > 1e-9 * Math.max(1, seconds); guard++) {
      if (guard > 1e6) throw new Error('advance: no progress');
      const K = Math.min(this.batchCap, Math.max(1, Math.ceil(remaining / guess)));
      const dt = Math.fround(remaining / K);
      if (!(dt > 0)) break;
      this.encodeBatch(dt, K, tMid, true);
      const taken = await this.readDtLog(K);
      let sum = 0, limited = false;
      for (const x of taken) { sum += x; if (x < dt) limited = true; }
      if (!(sum > 0)) throw new Error('advance: the solver took no time (non-finite state?)');
      remaining -= sum; steps += K;
      guess = limited ? sum / K : 2 * dt;
    }
    this.dtGuess = guess;
    return { steps, advanced: seconds - remaining };
  }

  // Fixed-step schemes: every substep takes exactly its dt, at most the scheme's stability cap.
  private async advanceFixed(seconds: number, tMid: number) {
    const cap = maxSubstep(this.solverName, this.dx, this.gravity);
    let remaining = seconds, steps = 0;
    while (remaining > 1e-9 * Math.max(1, seconds)) {
      const K = Math.min(this.batchCap, Math.max(1, Math.ceil(remaining / cap)));
      const dt = Math.fround(Math.min(cap, remaining / K));
      if (!(dt > 0)) break;
      this.encodeBatch(dt, K, tMid, false);
      remaining -= dt * K; steps += K;
    }
    await this.device.queue.onSubmittedWorkDone();
    return { steps, advanced: seconds - remaining };
  }

  // Fills the injection arrays (a depth rate [m/s] per cell, at the hydrograph time t) and uploads them.
  private prepareInjection(t: number) {
    const area = this.dx * this.dx;
    let k = 0;
    for (const s of this.sources) {
      const rate = (s.kind === 'point' ? s.rate : this.riverQ(s, t)) / (s.cells.length * area);
      if (!(rate > 0)) continue;
      for (const i of s.cells) { if (k >= MAX_INJECT) break; this.cpuIdx[k] = i; this.cpuRate[k] = rate; k++; }
    }
    if (!k) { this.injectCount = 0; return; }
    const q = this.device.queue;
    q.writeBuffer(this.srcIdx, 0, this.cpuIdx, 0, k); q.writeBuffer(this.srcRate, 0, this.cpuRate, 0, k);
    if (k !== this.injectCount || !this.inject.groups) {
      // the arrays are bound at exactly k entries: the shader's arrayLength() is the count
      const d = this.device, layout = this.inject.pipeline.getBindGroupLayout(0), s = 4 * k;
      const g = (w: GPUBuffer) => d.createBindGroup({ layout, entries: [
        { binding: 0, resource: { buffer: this.srcIdx, size: s } }, { binding: 1, resource: { buffer: this.srcRate, size: s } },
        { binding: 2, resource: { buffer: w } }, { binding: 3, resource: { buffer: this.paramsBuffer } }] });
      this.inject.groups = [g(this.waterA), g(this.waterB)];
    }
    this.injectCount = k;
  }

  // One submission of K substeps: (rain grid) -> (wave-speed reduction, dt log) -> physics -> injection.
  private encodeBatch(dt: number, K: number, t: number, logged: boolean) {
    const d = this.device, q = d.queue;
    // refilled when the hydrograph time or the sources changed
    if (this.sourcesDirty || this.injectPrepared !== t) { this.prepareInjection(t); this.injectPrepared = t; this.sourcesDirty = false; }
    const p = this.paramsScratch;
    p[0] = dt; p[1] = this.dx; p[2] = this.width; p[3] = this.height; p[4] = this.gravity; p[5] = 1.0; p[6] = 0.001;
    p[7] = 0; p[8] = 0; p[9] = this.rainUniform; p[10] = this.pingPong; p[11] = 0;
    q.writeBuffer(this.paramsBuffer, 0, p);
    const gx = Math.ceil(this.width / WG), gy = Math.ceil(this.height / WG);
    const encoder = d.createCommandEncoder({ label: 'batch' });
    if (logged) encoder.clearBuffer(this.dtLog.buffer, 0, 4);
    let pass = encoder.beginComputePass({ label: 'batch' });
    for (let s = 0; s < K; s++) {
      if (logged) {
        // the domain's maximum wave speed into params.alphaMaxGlobal (GPU-side), then this substep's dt into the log
        pass.end();
        encoder.clearBuffer(this.alphaBuffer, 0, 4);
        const r = encoder.beginComputePass({ label: 'alpha-max' });
        r.setPipeline(this.reduce.pipeline); r.setBindGroup(0, this.reduce.groups[this.pingPong]); r.dispatchWorkgroups(gx, gy); r.end();
        encoder.copyBufferToBuffer(this.alphaBuffer, 0, this.paramsBuffer, 44, 4);
        pass = encoder.beginComputePass({ label: 'substep' });
        pass.setPipeline(this.dtLog.pipeline); pass.setBindGroup(0, this.dtLog.group); pass.dispatchWorkgroups(1);
      }
      if (this.hasRainGrid) {   // after the reduction: adds rain over the dt the physics takes this substep
        pass.setPipeline(this.rain.pipeline); pass.setBindGroup(0, this.rain.groups[this.pingPong]); pass.dispatchWorkgroups(gx, gy);
      }
      pass.setPipeline(this.physics!.pipeline); pass.setBindGroup(0, this.physics!.groups[this.pingPong]); pass.dispatchWorkgroups(gx, gy);
      this.pingPong ^= 1;
      if (this.injectCount > 0) {
        pass.setPipeline(this.inject.pipeline); pass.setBindGroup(0, this.inject.groups![this.pingPong]); pass.dispatchWorkgroups(Math.ceil(this.injectCount / 64));
      }
    }
    pass.end();
    if (logged) encoder.copyBufferToBuffer(this.dtLog.buffer, 0, this.dtLog.readback, 0, this.dtLog.bytes);
    q.submit([encoder.finish()]);
  }

  private async readDtLog(expected: number): Promise<number[]> {
    const rb = this.dtLog.readback;
    await rb.mapAsync(GPUMapMode.READ);
    const words = new Float32Array(rb.getMappedRange().slice(0, 4 * (expected + 1)));
    rb.unmap();
    if (words[0] !== expected) throw new Error(`advance: ${words[0]} substeps logged, ${expected} expected`);
    return Array.from(words.subarray(1, expected + 1));
  }

  private updateMaxima() {
    const m = this.maximaPass!, d = this.device;
    d.queue.writeBuffer(m.params, 0, new Uint32Array([this.width, this.height, this.velocityInMs ? 1 : 0, 0]));
    const enc = d.createCommandEncoder({ label: 'maxima' });
    const pass = enc.beginComputePass();
    pass.setPipeline(m.pipeline); pass.setBindGroup(0, m.groups[this.pingPong]);
    pass.dispatchWorkgroups(Math.ceil(this.width / WG), Math.ceil(this.height / WG)); pass.end();
    d.queue.submit([enc.finish()]);
  }

  // ── reading ────────────────────────────────────────────────────────────────────────────────

  /** The buffer holding the current depth. */
  get depthBuffer(): GPUBuffer { return this.pingPong === 1 ? this.waterB : this.waterA; }
  // schemes that ping-pong their fluxes keep the current ones in the second slot after an odd substep
  private get velOffset(): number {
    return this.solverName === 'slope-proportional' ? this.pingPong * 4 * this.width * this.height : 0;
  }

  private ensureStaging() {
    if (this.staging) return this.staging;
    const bytes = 4 * this.width * this.height, mk = (label: string) =>
      this.device.createBuffer({ label, size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    return (this.staging = { h: mk('read depth'), u: mk('read velX'), v: mk('read velY') });
  }

  private async read(buffers: GPUBuffer[], sources: [GPUBuffer, number][]): Promise<Float32Array[]> {
    const bytes = 4 * this.width * this.height, enc = this.device.createCommandEncoder({ label: 'read' });
    sources.forEach(([b, off], k) => enc.copyBufferToBuffer(b, off, buffers[k], 0, bytes));
    this.device.queue.submit([enc.finish()]);
    return Promise.all(buffers.map(async b => {
      await b.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(b.getMappedRange().slice(0));
      b.unmap();
      return a;
    }));
  }

  /** Depth [m] of every cell. */
  async readDepth(): Promise<Float32Array> {
    const s = this.ensureStaging();
    return (await this.read([s.h], [[this.depthBuffer, 0]]))[0];
  }

  /** Depth [m] and velocity of every cell. */
  async readState(): Promise<{ h: Float32Array; u: Float32Array; v: Float32Array }> {
    const s = this.ensureStaging(), off = this.velOffset;
    const [h, u, v] = await this.read([s.h, s.u, s.v], [[this.depthBuffer, 0], [this.velX, off], [this.velY, off]]);
    return { h, u, v };
  }

  /** Depth and velocity at a list of cells (row-major indices), gathered on the GPU: [h, u, v] per cell. */
  async sample(cells: ArrayLike<number>): Promise<Float32Array> {
    const d = this.device, n = cells.length;
    if (!n) return new Float32Array(0);
    if (!this.gather || this.gather.n < n) {
      this.gather?.cells.destroy(); this.gather?.out.destroy(); this.gather?.rb.destroy();
      const cap = Math.max(64, n);
      const pipeline = this.gather?.pipeline ?? d.createComputePipeline({ label: 'gather', layout: 'auto', compute: { module: d.createShaderModule({ code: GATHER_WGSL }), entryPoint: 'main' } });
      this.gather = { n: cap, pipeline,
        params: this.gather?.params ?? d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
        cells: d.createBuffer({ size: 4 * cap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
        out: d.createBuffer({ size: 12 * cap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
        rb: d.createBuffer({ size: 12 * cap, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) };
    }
    const g = this.gather, N = this.width * this.height;
    d.queue.writeBuffer(g.cells, 0, Uint32Array.from(cells as ArrayLike<number>, c => Math.min(Math.max(0, c | 0), N - 1)));
    d.queue.writeBuffer(g.params, 0, new Uint32Array([this.velOffset / 4, n, 0, 0]));
    const group = d.createBindGroup({ layout: g.pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: g.cells } }, { binding: 1, resource: { buffer: this.depthBuffer } },
      { binding: 2, resource: { buffer: this.velX } }, { binding: 3, resource: { buffer: this.velY } },
      { binding: 4, resource: { buffer: g.out } }, { binding: 5, resource: { buffer: g.params } }] });
    const enc = d.createCommandEncoder({ label: 'sample' });
    const pass = enc.beginComputePass();
    pass.setPipeline(g.pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(n / 64)); pass.end();
    enc.copyBufferToBuffer(g.out, 0, g.rb, 0, 12 * n);
    d.queue.submit([enc.finish()]);
    await g.rb.mapAsync(GPUMapMode.READ, 0, 12 * n);
    const out = new Float32Array(g.rb.getMappedRange(0, 12 * n).slice(0));
    g.rb.unmap();
    return out;
  }
  private gather: { n: number; pipeline: GPUComputePipeline; params: GPUBuffer; cells: GPUBuffer; out: GPUBuffer; rb: GPUBuffer } | null = null;

  /** Per-cell maximum depth [m] and speed [m/s] since enableMaxima() (or trackMaxima at creation). */
  async maxima(): Promise<{ depth: Float32Array; speed: Float32Array }> {
    if (!this.maxDepthBuffer || !this.maxSpeedBuffer) throw new Error('maxima are not tracked: create with trackMaxima or call enableMaxima()');
    const s = this.ensureStaging();
    const [depth, speed] = await this.read([s.h, s.u], [[this.maxDepthBuffer, 0], [this.maxSpeedBuffer, 0]]);
    return { depth, speed };
  }

  /** FluxCell's water budget [m3] (boundary outflow, source volume); null under the other schemes. */
  async budget() { return this.fluxcell ? this.fluxcell.budget() : null; }

  /** Mean FluxCell timestep [s] of the last advance (0 under the other schemes). */
  get meanDt(): number { return this.fluxcell?.meanDt ?? 0; }

  dispose() {
    this.fluxcell?.destroy(); this.fluxcell = null;
    for (const b of [this.paramsBuffer, this.terrainBuffer, this.waterA, this.waterB, this.velX, this.velY, this.manningBuffer, this.maskBuffer,
                     this.faceQ, this.faceSlot?.[0], this.faceSlot?.[1], this.faceDummy,
                     this.rainGridBuffer, this.alphaBuffer, this.alphaParams, this.srcIdx, this.srcRate, this.dtLog?.buffer, this.dtLog?.readback, this.maxDepthBuffer, this.maxSpeedBuffer, this.maximaPass?.params,
                     this.staging?.h, this.staging?.u, this.staging?.v, this.gather?.params, this.gather?.cells, this.gather?.out, this.gather?.rb]) b?.destroy();
    this.staging = null; this.gather = null;
  }
}
