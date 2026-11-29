/**
 * Simulation: a flood run on a prepared terrain. Thin layer over Engine: it builds the engine from a PreparedDEM (or
 * raw arrays), maps raster coordinates to cells, takes rain in mm/h, and steps in fixed reporting intervals.
 *
 *   const dem = prepareDEM(await readGeoTIFF(bytes));
 *   const sim = await Simulation.create(device, { dem, solver: 'fluxcell', manning: 0.035, trackMaxima: true });
 *   sim.addRiverInflow('river', sim.cellAt(x0, y0), sim.cellAt(x1, y1), [{ t: 0, q: 50 }, { t: 3600, q: 400 }]);
 *   await sim.run(6 * 3600, 600, ({ t }) => console.log(t));
 *   const { depth } = await sim.maxima();
 */
import { Engine } from './engine/Engine.js';
import type { SolverName } from './engine/solvers.js';
import type { PreparedDEM } from './dem/prepare.js';

export interface SimulationOptions {
  /** Terrain from prepareDEM, or raw arrays with the cell size. */
  dem: PreparedDEM | { terrain: Float32Array; width: number; height: number; dx: number; cellAspect?: number; mask?: Uint8Array };
  solver?: SolverName;
  /** Manning's n: one value or one per cell. Default 0.035. */
  manning?: number | Float32Array;
  /** Initial water depth [m] per cell. */
  depth?: Float32Array;
  /** Track the per-cell maximum depth and speed on the GPU. */
  trackMaxima?: boolean;
}

export class Simulation {
  /** The GPU engine (buffers, low-level controls). */
  readonly engine: Engine;
  readonly width: number;
  readonly height: number;
  /** Equal-area cell size [m] and aspect dy/dx. */
  readonly dx: number;
  readonly cellAspect: number;
  private bbox: [number, number, number, number] | null;

  private constructor(engine: Engine, bbox: [number, number, number, number] | null) {
    this.engine = engine;
    this.width = engine.width; this.height = engine.height; this.dx = engine.dx; this.cellAspect = engine.cellAspect;
    this.bbox = bbox;
  }

  static async create(device: GPUDevice, o: SimulationOptions): Promise<Simulation> {
    const d = o.dem;
    const engine = await Engine.create(device, {
      terrain: d.terrain, width: d.width, height: d.height, dx: d.dx, cellAspect: d.cellAspect, mask: d.mask,
      solver: o.solver ?? 'fluxcell', trackMaxima: o.trackMaxima,
    });
    if (o.manning !== undefined) engine.setManning(o.manning);
    if (o.depth) engine.writeState(o.depth);
    return new Simulation(engine, 'bbox' in d ? d.bbox : null);
  }

  // ── geometry ───────────────────────────────────────────────────────────────────────────────

  /** Cell [col, row] holding raster coordinates (x, y) (the terrain's own CRS). */
  cellAt(x: number, y: number): [number, number] {
    if (!this.bbox) throw new Error('the terrain has no georeferencing: use cell indices');
    const [w, s, e, n] = this.bbox;
    return [Math.floor((x - w) / (e - w) * this.width), Math.floor((n - y) / (n - s) * this.height)];
  }

  /** Row-major index of [col, row]. */
  index([col, row]: [number, number]): number { return row * this.width + col; }

  // ── inputs ─────────────────────────────────────────────────────────────────────────────────

  get solver(): SolverName { return this.engine.solver; }
  setSolver(name: SolverName) { return this.engine.setSolver(name); }
  setManning(n: number | Float32Array) { this.engine.setManning(n); }
  setDepth(h: Float32Array) { this.engine.writeState(h); }

  /** Uniform rain [mm/h]. */
  setRain(mmPerHour: number) { this.engine.setRain(mmPerHour / 3.6e6); }
  /** Per-cell rain [mm/h] (row-major), added to the uniform rate; null removes it. */
  setRainGrid(mmPerHour: Float32Array | null) { this.engine.setRainGrid(mmPerHour ? mmPerHour.map(v => v / 3.6e6) : null); }

  /** Point inflow [m3/s] at a cell, spread over `radius` cells. */
  addPointInflow(id: string, [col, row]: [number, number], rate: number, radius = 0) { this.engine.addPointInflow(id, col, row, rate, radius); }

  /** River inflow along the line between two cells: constant discharge [m3/s] or a hydrograph (t [s] from now, q [m3/s]). */
  addRiverInflow(id: string, from: [number, number], to: [number, number], discharge: number | { t: number; q: number }[]) {
    this.engine.addRiverInflow(id, from[0], from[1], to[0], to[1], discharge);
  }

  removeInflow(id: string) { this.engine.removeSource(id); }

  // ── running ────────────────────────────────────────────────────────────────────────────────

  /** Simulated time [s]. */
  get t(): number { return this.engine.t; }

  /** Advances `seconds` on the GPU (no readback). */
  advance(seconds: number) { return this.engine.advance(seconds); }

  /** Runs `total` seconds in intervals of `interval`, calling onInterval after each (nothing is read back unless it asks). */
  async run(total: number, interval: number, onInterval?: (info: { t: number; steps: number }) => void | Promise<void>) {
    let left = total;
    while (left > 1e-9) {
      const dt = Math.min(interval, left);
      const r = await this.engine.advance(dt);
      left -= dt;
      await onInterval?.({ t: this.engine.t, steps: r.steps });
    }
  }

  // ── reading ────────────────────────────────────────────────────────────────────────────────

  readDepth() { return this.engine.readDepth(); }
  readState() { return this.engine.readState(); }
  /** Depth and velocity at cells ([col, row] or row-major indices), gathered on the GPU: one { h, u, v } per cell. */
  async sample(cells: ([number, number] | number)[]): Promise<{ h: number; u: number; v: number }[]> {
    const raw = await this.engine.sample(cells.map(c => (typeof c === 'number' ? c : this.index(c))));
    return cells.map((_, k) => ({ h: raw[3 * k], u: raw[3 * k + 1], v: raw[3 * k + 2] }));
  }
  maxima() { return this.engine.maxima(); }
  budget() { return this.engine.budget(); }

  dispose() { this.engine.dispose(); }
}
