/**
 * FluxCell adapter: runs the FluxCell shallow-water solver (fluxcell-gpu: second-order MUSCL-Hancock / HLLC,
 * fused kernel, GPU timestep with rollback) on the engine's device and keeps the engine's buffers in step with
 * it: water depth in `waterA` [m], velocity in `velX` / `velY` [m/s].
 *
 * Each advance:
 *   1. write-back: depths written into waterA since the last publish (initial depth, edits) enter FluxCell's
 *      state; masked cells are emptied;
 *   2. FluxCell advances exactly the requested time (independent of how its steps are batched);
 *   3. publish: FluxCell's state -> waterA, velX, velY.
 *
 * Sources (points, river sections, uniform rain, rain grids) are per-cell rates [m/s], uploaded sparsely when they
 * change. Grid arrays are row 0 north and are passed as they are. All four edges are open (outflow).
 */
import { compileKernels, createSolver } from 'fluxcell-gpu';
import type { Kernels, FusedMusclSolver } from 'fluxcell-gpu';

declare const GPUBufferUsage: { readonly STORAGE: number; readonly COPY_SRC: number; readonly COPY_DST: number; readonly UNIFORM: number; readonly MAP_READ: number };
declare const GPUMapMode: { readonly READ: number };

const DRY = 1e-3;             // [m]: velocity published as 0 below it
const MANNING_FLOOR = 0.001;  // n at or below this is replaced by the default
const MANNING_DEFAULT = 0.035;
// steps per GPU submission inside advance(): at most 256, and at most ~1.5e8 cell-steps so one submission stays well under
// the OS GPU watchdog (about 2 s on Windows) on large grids and slow GPUs
const BATCH = 256, CELL_STEPS_PER_SUBMIT = 1.5e8;
const manningValue = (n: number) => (n > MANNING_FLOOR ? n : MANNING_DEFAULT);

// Compiled kernels per device (compiling takes seconds); a failed compile is not kept.
const kernelCache = new WeakMap<GPUDevice, Promise<Kernels>>();
function kernelsFor(device: GPUDevice): Promise<Kernels> {
    let kernels = kernelCache.get(device);
    if (!kernels) {
        kernels = compileKernels(device, 'muscl-fused' as any);
        kernelCache.set(device, kernels);
        kernels.catch(() => { if (kernelCache.get(device) === kernels) kernelCache.delete(device); });
    }
    return kernels;
}

// waterA holds a cell's published depth unless it was written since: `published` keeps the value last written,
// so a write is detected and taken into the state by the next write-back.
const ADAPTER_WGSL = /* wgsl */`
struct Params { n : u32, mode : u32, rowWidth : u32, _pad : u32 }   // mode bit 0: velocities from velX/velY; bit 1: publish all
@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read_write> state : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> water : array<f32>;
@group(0) @binding(3) var<storage, read_write> velX : array<f32>;
@group(0) @binding(4) var<storage, read_write> velY : array<f32>;
@group(0) @binding(5) var<storage, read_write> published : array<f32>;
@group(0) @binding(6) var<storage, read> mask : array<u32>;

fn cell(id : vec3<u32>) -> u32 { return id.x + id.y * params.rowWidth; }

@compute @workgroup_size(256) fn publish(@builtin(global_invocation_id) id : vec3<u32>) {
    let i = cell(id);
    if (i >= params.n) { return; }
    if ((params.mode & 2u) == 0u && water[i] != published[i]) { return; }
    let s = state[i];
    let wet = s.x > ${DRY};
    water[i] = s.x;
    published[i] = s.x;
    velX[i] = select(0.0, s.y / s.x, wet);
    velY[i] = select(0.0, s.z / s.x, wet);
}

@compute @workgroup_size(256) fn writeBack(@builtin(global_invocation_id) id : vec3<u32>) {
    let i = cell(id);
    if (i >= params.n) { return; }
    let s = state[i];
    if (mask[i] != 0u) {
        if (s.x != 0.0 || water[i] != 0.0) { state[i] = vec4<f32>(0.0); water[i] = 0.0; published[i] = 0.0; velX[i] = 0.0; velY[i] = 0.0; }
        return;
    }
    let h = water[i];
    if (h == published[i]) { return; }
    let depth = select(0.0, h, h > 0.0);       // also maps NaN to 0
    var u = 0.0; var v = 0.0;
    if ((params.mode & 1u) == 1u) { u = velX[i]; v = velY[i]; }
    else if (s.x > 0.0) { u = s.y / s.x; v = s.z / s.x; }
    if (!(depth > 0.0) || !(abs(u) < 1e3) || !(abs(v) < 1e3)) { u = 0.0; v = 0.0; }
    state[i] = vec4<f32>(depth, depth * u, depth * v, 0.0);
    water[i] = depth;
    published[i] = depth;
}
`;

/** What the adapter reads from the engine. */
export interface FluxCellHost {
    device: GPUDevice; width: number; height: number; dx: number; cellAspect: number;
    waterA: GPUBuffer; velX: GPUBuffer; velY: GPUBuffer; terrainBuffer: GPUBuffer; manningBuffer: GPUBuffer; maskBuffer: GPUBuffer;
}

export class FluxCell {
    private host: FluxCellHost;
    private device: GPUDevice;
    private solver: FusedMusclSolver | null = null;
    private n: number;
    private publishPipeline!: GPUComputePipeline;
    private writeBackPipeline!: GPUComputePipeline;
    private paramsBuffer!: GPUBuffer;
    private published!: GPUBuffer;
    private publishGroups = new Map<GPUBuffer, GPUBindGroup>();
    private writeBackGroups = new Map<GPUBuffer, GPUBindGroup>();
    private dispatch: [number, number] = [1, 1];
    private useVelocityOnce = false;

    private source: Float32Array;                // per-cell rate uploaded [m/s]
    private base: Float32Array;                  // uniform rain + rain grid [m/s]
    private baseDirty = false;
    private contributions = new Map<number, number>();  // points and river sections [m/s]
    private lastContributionCells: number[] = [];
    private masked: Uint8Array;                  // masked cells receive no rain
    private rainUniform = 0;
    private rainGrid: Float32Array | null = null;

    /** Mean timestep [s] of the last advance. */
    meanDt = 0;

    private constructor(host: FluxCellHost) {
        this.host = host;
        this.device = host.device;
        this.n = host.width * host.height;
        this.source = new Float32Array(this.n);
        this.base = new Float32Array(this.n);
        this.masked = new Uint8Array(this.n);
    }

    /** Builds the solver from the engine's current state (depth, velocity if in m/s, terrain, Manning, mask). */
    static async create(host: FluxCellHost, velocityInMs: boolean): Promise<FluxCell> {
        const fc = new FluxCell(host);
        await fc.build(velocityInMs);
        return fc;
    }

    private async readBuffer(buffer: GPUBuffer, bytes: number): Promise<ArrayBuffer> {
        const staging = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, 0, staging, 0, bytes);
        this.device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const copy = staging.getMappedRange().slice(0);
        staging.destroy();
        return copy;
    }

    private async build(velocityInMs: boolean) {
        const h = this.host, n = this.n, bytes = 4 * n;
        const [water, vx, vy, terrain, manning, mask] = await Promise.all([
            this.readBuffer(h.waterA, bytes), this.readBuffer(h.velX, bytes), this.readBuffer(h.velY, bytes),
            this.readBuffer(h.terrainBuffer, bytes), this.readBuffer(h.manningBuffer, bytes), this.readBuffer(h.maskBuffer, bytes),
        ]).then(list => list.map((b, k) => k === 5 ? new Uint32Array(b) : new Float32Array(b))) as [Float32Array, Float32Array, Float32Array, Float32Array, Float32Array, Uint32Array];

        const state = new Float32Array(4 * n);
        for (let i = 0; i < n; i++) {
            const d = water[i];
            if (!(d > 0) || mask[i] !== 0) continue;
            state[4 * i] = d;
            if (velocityInMs && d > DRY && Number.isFinite(vx[i]) && Number.isFinite(vy[i])) {
                state[4 * i + 1] = d * vx[i]; state[4 * i + 2] = d * vy[i];
            }
        }
        for (let i = 0; i < n; i++) {
            if (!Number.isFinite(terrain[i])) throw new Error(`FluxCell: nonfinite terrain at cell ${i}`);
            manning[i] = manningValue(manning[i]);
            this.masked[i] = mask[i] !== 0 ? 1 : 0;
        }
        this.rebuildBase();
        this.source.set(this.base);

        // True cell sizes from the equal-area cell size and the aspect dy/dx.
        const aspect = h.cellAspect > 0 ? h.cellAspect : 1;
        const kernels = await kernelsFor(this.device);
        this.solver = await createSolver(this.device,
            { width: h.width, height: h.height, dx: h.dx / Math.sqrt(aspect), dy: h.dx * Math.sqrt(aspect), boundaryX: 'outflow', boundaryY: 'outflow' },
            { state, bed: terrain, manning, source: this.source }, kernels) as FusedMusclSolver;

        const module = this.device.createShaderModule({ label: 'FluxCell adapter', code: ADAPTER_WGSL });
        this.publishPipeline = this.device.createComputePipeline({ label: 'FluxCell publish', layout: 'auto', compute: { module, entryPoint: 'publish' } });
        this.writeBackPipeline = this.device.createComputePipeline({ label: 'FluxCell write-back', layout: 'auto', compute: { module, entryPoint: 'writeBack' } });
        this.paramsBuffer = this.device.createBuffer({ label: 'FluxCell adapter params', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.published = this.device.createBuffer({ label: 'FluxCell published depth', size: 4 * n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const groups = Math.ceil(n / 256), limit = this.device.limits.maxComputeWorkgroupsPerDimension;
        this.dispatch = [Math.min(groups, limit), Math.ceil(groups / limit)];
        this.writeParams(2);
        this.pass(this.publishPipeline);
        this.writeParams(0);
    }

    private writeParams(mode: number) {
        this.device.queue.writeBuffer(this.paramsBuffer, 0, new Uint32Array([this.n, mode, this.dispatch[0] * 256, 0]));
    }

    // One bind group per pipeline and FluxCell state buffer (it ping-pongs two); publish does not read the mask.
    private group(pipeline: GPUComputePipeline, state: GPUBuffer): GPUBindGroup {
        const writeBack = pipeline === this.writeBackPipeline, cache = writeBack ? this.writeBackGroups : this.publishGroups;
        let group = cache.get(state);
        if (!group) {
            const h = this.host, size = 4 * this.n;
            const entries: GPUBindGroupEntry[] = [
                { binding: 0, resource: { buffer: this.paramsBuffer } },
                { binding: 1, resource: { buffer: state } },
                { binding: 2, resource: { buffer: h.waterA, size } },
                { binding: 3, resource: { buffer: h.velX, size } },
                { binding: 4, resource: { buffer: h.velY, size } },
                { binding: 5, resource: { buffer: this.published } },
            ];
            if (writeBack) entries.push({ binding: 6, resource: { buffer: h.maskBuffer, size } });
            group = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
            cache.set(state, group);
        }
        return group;
    }

    private pass(pipeline: GPUComputePipeline) {
        const encoder = this.device.createCommandEncoder({ label: `FluxCell ${pipeline.label}` });
        const p = encoder.beginComputePass({ label: pipeline.label });
        p.setPipeline(pipeline);
        p.setBindGroup(0, this.group(pipeline, this.solver!.currentState));
        p.dispatchWorkgroups(...this.dispatch);
        p.end();
        this.device.queue.submit([encoder.finish()]);
    }

    /** The next write-back takes velocities from velX/velY (they were written with the depth). */
    markVelocityWritten() { this.useVelocityOnce = true; }

    setManning(manning: Float32Array) { this.solver?.setForcing({ manning: Float32Array.from(manning, manningValue) }); }

    /** Uniform rain [m/s] plus an optional per-cell rain grid [m/s]; masked cells receive none. */
    setRain(uniform: number, grid: Float32Array | null) {
        const u = Math.max(0, uniform || 0);
        if (u === this.rainUniform && grid === this.rainGrid) return;
        this.rainUniform = u; this.rainGrid = grid; this.baseDirty = true;
    }

    private rebuildBase() {
        for (let i = 0; i < this.n; i++) {
            const g = this.rainGrid ? this.rainGrid[i] : 0;
            this.base[i] = this.masked[i] ? 0 : Math.max(0, this.rainUniform + (Number.isFinite(g) ? g : 0));
        }
    }

    /** Point and river-section inflows as per-cell rates [m/s] (summed per cell). */
    setContributions(rates: Map<number, number>) { this.contributions = rates; }

    private applyForcing() {
        const solver = this.solver!;
        if (this.baseDirty) {
            this.rebuildBase(); this.baseDirty = false;
            const full = Float32Array.from(this.base);
            for (const [i, r] of this.contributions) full[i] += r;
            this.source.set(full);
            solver.setForcing({ source: full });
            this.lastContributionCells = [...this.contributions.keys()];
            return;
        }
        // Sparse: cells whose rate changed (inflows added, changed or removed).
        const indices: number[] = [], rates: number[] = [];
        const touched = new Set<number>(this.contributions.keys());
        for (const i of this.lastContributionCells) touched.add(i);
        for (const i of touched) {
            const rate = Math.fround(this.base[i] + (this.contributions.get(i) ?? 0));
            if (rate !== this.source[i]) { indices.push(i); rates.push(rate); this.source[i] = rate; }
        }
        this.lastContributionCells = [...this.contributions.keys()];
        if (indices.length) solver.setSources(indices, rates);
    }

    /** Advances exactly `seconds` of simulated time; returns the steps taken and the time advanced. */
    async advance(seconds: number): Promise<{ steps: number; advanced: number }> {
        if (!this.solver) throw new Error('FluxCell: no solver');
        this.applyForcing();
        const velocity = this.useVelocityOnce;
        this.useVelocityOnce = false;
        if (velocity) this.writeParams(1);
        this.pass(this.writeBackPipeline);
        if (velocity) this.writeParams(0);
        const batch = Math.max(2, Math.min(BATCH, Math.floor(CELL_STEPS_PER_SUBMIT / this.n)));
        const { steps, dts } = await this.solver.advance(seconds, { batch });
        this.pass(this.publishPipeline);
        let advanced = 0;
        for (const dt of dts) advanced += dt;
        if (steps > 0) this.meanDt = advanced / steps;
        return { steps, advanced };
    }

    /** FluxCell's water budget [m3]: V(t) + outflow = V(0) + sourceVolume + stateEditVolume. */
    async budget() {
        const solver = this.solver!;
        return {
            time: solver.time,
            sourceVolume: solver.sourceVolume,
            stateEditVolume: (solver as any).stateEditVolume ?? 0,
            outflow: await solver.readBoundaryOutflow(),
        };
    }

    destroy() {
        if (this.solver && !this.solver.destroyed) this.solver.destroy();
        this.solver = null;
        this.paramsBuffer?.destroy();
        this.published?.destroy();
        this.publishGroups.clear(); this.writeBackGroups.clear();
    }
}
