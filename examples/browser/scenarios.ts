/**
 * scenarios.ts: ready-to-run demonstration cases, each with the water it adds:
 *
 *   dam-break   a reservoir lake behind a dam that is gone at t = 0 (initial water depth)
 *   river       a flood hydrograph entering a meandering river (river inflow line)
 *   catchment   a storm over a small basin with a branching stream network (uniform rain, stopped mid-run)
 *   urban       a cloudburst over a block of Uptown New Orleans: measured terrain and real building footprints
 *   ponds       a spring filling a chain of hollows that spill one into the next (point inflow)
 *
 * The four natural cases are synthetic terrain (seeded fractal noise, carved channels, levees), written on a design
 * grid and built FINE times finer (thumbnails use the design grid). Grids: row 0 is north, columns run east. Every grid
 * edge is open; terrain rises toward the closed sides.
 */
import type { SolverName } from '../../src/index.js';
import nola from './data/nola-uptown.json';

export interface Gauge { col: number; row: number; label: string }
export type Inflow =
  | { kind: 'river'; id: string; from: [number, number]; to: [number, number]; hydrograph: { t: number; q: number }[] }
  | { kind: 'point'; id: string; cell: [number, number]; rate: number; radius?: number };
export interface ScenarioCase {
  terrain: Float32Array; width: number; height: number; dx: number;
  /** Initial water depth [m] per cell. */
  depth?: Float32Array;
  inflows: Inflow[];
  /** Water entering the model [m3/s] at time t [s] (for the outflow estimate); null when unknown. */
  inflow: ((t: number) => number) | null;
  /** Uniform rain [mm/h] applied by the runner until `until_s` (then removed). */
  rain?: { mmhr: number; until_s: number };
  gauges: Gauge[];
  /** Land cover for drawing only: 0 ground, 3 building. */
  cover?: Uint8Array;
  /** Structures drawn on the map (a dam line removed at t = 0). */
  features?: { kind: 'dam'; from: [number, number]; to: [number, number] }[];
}
export interface ScenarioDef {
  id: string;
  title: string;
  blurb: string;          // what it is
  look: string;           // what to look for
  solver: SolverName;     // recommended solver
  duration: number;       // s
  interval: number;       // s
  colour?: 'depth' | 'max' | 'speed' | 'wse';
  /** The case; `thumb` builds it on the coarse design grid for the gallery thumbnail. */
  build(thumb?: boolean): ScenarioCase;
}

/** Refinement of the natural cases over their design grid. */
const FINE = 3;
/**
 * A grid `F` times finer than a design grid of Wd x Hd cells of `cell` m. each(fn) visits every fine cell with its
 * position in design cells (c, r) and its index; at(c, r) rounds a design position to a fine cell.
 */
function refine(Wd: number, Hd: number, cell: number, F: number) {
  const W = Wd * F, H = Hd * F;
  return {
    W, H, cell: cell / F, F,
    each(fn: (c: number, r: number, i: number) => void) {
      for (let R = 0; R < H; R++) for (let C = 0; C < W; C++) fn((C + 0.5) / F - 0.5, (R + 0.5) / F - 0.5, R * W + C);
    },
    at: (c: number, r: number): [number, number] => [Math.min(W - 1, Math.round((c + 0.5) * F - 0.5)), Math.min(H - 1, Math.round((r + 0.5) * F - 0.5))],
  };
}

// terrain helpers
/** Seeded value noise with smooth interpolation, summed over octaves (fBm); returns about -1 .. 1. */
function noise(seed: number) {
  const hash = (x: number, y: number) => {
    let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041)) | 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
  };
  const s = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
  const v = (x: number, y: number) => {
    const xi = Math.floor(x), yi = Math.floor(y), fx = s(x - xi), fy = s(y - yi);
    const a = hash(xi, yi), b = hash(xi + 1, yi), c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1);
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
  };
  return (x: number, y: number, octaves = 5, gain = 0.5) => {
    let sum = 0, amp = 1, f = 1, norm = 0;
    for (let o = 0; o < octaves; o++) { sum += amp * (v(x * f + o * 17.3, y * f - o * 9.1) * 2 - 1); norm += amp; amp *= gain; f *= 2.03; }
    return sum / norm;
  };
}
const smooth = (e0: number, e1: number, x: number) => { const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };
const lerpSeries = (pts: [number, number][]) => (t: number) => {
  if (t <= pts[0][0]) return pts[0][1];
  for (let k = 1; k < pts.length; k++) if (t <= pts[k][0]) {
    const [t0, q0] = pts[k - 1], [t1, q1] = pts[k];
    return q0 + (q1 - q0) * (t - t0) / (t1 - t0);
  }
  return pts[pts.length - 1][1];
};
const hydrograph = (pts: [number, number][]) => pts.map(([t, q]) => ({ t, q }));
/** Distance [cells] from (c, r) to the polyline pts (segments in flat arrays, culled by chunk bounding boxes). */
const lineIndex = new WeakMap<[number, number][], { xy: Float64Array; box: Float64Array; chunk: number }>();
function distToLine(c: number, r: number, pts: [number, number][]) {
  let ix = lineIndex.get(pts);
  if (!ix) {
    const n = pts.length, xy = new Float64Array(2 * n), chunk = 8, nc = Math.ceil((n - 1) / chunk), box = new Float64Array(4 * nc);
    pts.forEach(([x, y], k) => { xy[2 * k] = x; xy[2 * k + 1] = y; });
    for (let q = 0; q < nc; q++) {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (let k = q * chunk; k <= Math.min(n - 1, (q + 1) * chunk); k++) {
        x0 = Math.min(x0, xy[2 * k]); x1 = Math.max(x1, xy[2 * k]); y0 = Math.min(y0, xy[2 * k + 1]); y1 = Math.max(y1, xy[2 * k + 1]);
      }
      box.set([x0, y0, x1, y1], 4 * q);
    }
    lineIndex.set(pts, (ix = { xy, box, chunk }));
  }
  const { xy, box, chunk } = ix, n = xy.length / 2;
  let best = Infinity;
  for (let q = 0; q < box.length / 4; q++) {
    const ex = Math.max(box[4 * q] - c, 0, c - box[4 * q + 2]), ey = Math.max(box[4 * q + 1] - r, 0, r - box[4 * q + 3]);
    if (ex * ex + ey * ey >= best) continue;
    for (let k = q * chunk + 1; k <= Math.min(n - 1, (q + 1) * chunk); k++) {
      const x0 = xy[2 * k - 2], y0 = xy[2 * k - 1], dx = xy[2 * k] - x0, dy = xy[2 * k + 1] - y0;
      const t = Math.max(0, Math.min(1, ((c - x0) * dx + (r - y0) * dy) / (dx * dx + dy * dy || 1)));
      const ux = c - x0 - t * dx, uy = r - y0 - t * dy, d2 = ux * ux + uy * uy;
      if (d2 < best) best = d2;
    }
  }
  return Math.sqrt(best);
}

/**
 * Distance [design cells] from every fine cell of `g` to the polyline: exact on the design grid, interpolated to the
 * fine cells, and exact again where it is under `near` (channel profiles stay smooth).
 */
function distField(pts: [number, number][], Wd: number, Hd: number, g: ReturnType<typeof refine>, near: number) {
  const cw = Wd + 2, coarse = new Float32Array(cw * (Hd + 2));
  for (let r = -1; r <= Hd; r++) for (let c = -1; c <= Wd; c++) coarse[(r + 1) * cw + c + 1] = distToLine(c, r, pts);
  const out = new Float32Array(g.W * g.H);
  g.each((c, r, i) => {
    const x = c + 1, y = r + 1, x0 = Math.max(0, Math.min(cw - 2, Math.floor(x))), y0 = Math.max(0, Math.min(Hd, Math.floor(y))), tx = x - x0, ty = y - y0, k = y0 * cw + x0;
    const d = (coarse[k] * (1 - tx) + coarse[k + 1] * tx) * (1 - ty) + (coarse[k + cw] * (1 - tx) + coarse[k + cw + 1] * tx) * ty;
    out[i] = d < near + 1.5 ? distToLine(c, r, pts) : d;
  });
  return out;
}

// 1. dam break in a mountain valley
const damBreak: ScenarioDef = {
  id: 'dam-break', title: 'Dam break',
  blurb: 'A reservoir fills a winding mountain valley; the dam at the narrows is gone at t = 0.',
  look: 'The flood wave racing down the valley and spreading where it widens, while the reservoir drains and its shoreline retreats. Compare solvers on the same case.',
  solver: 'fluxcell', duration: 900, interval: 10, colour: 'depth',
  build(thumb = false) {
    const g = refine(360, 200, 5, thumb ? 1 : FINE), { W, H } = g, n = noise(11), bed = new Float32Array(W * H), water = new Float32Array(W * H);
    const Hd = 200, yc = (c: number) => Hd / 2 + 26 * Math.sin(c / 70) + 10 * Math.sin(c / 23 + 1.3);
    const damCol = 120;
    const half = (c: number) => 9 + 20 * smooth(damCol + 10, damCol + 140, c) + 22 * (1 - smooth(20, damCol - 10, c));
    g.each((c, r, i) => {
      const d = Math.abs(r - yc(c)), w = half(c);
      let z = 120 - 0.03 * c * 5;                                              // valley floor falls 3 % downstream
      const steep = 0.3 + 0.5 * Math.exp(-(((c - damCol) / 18) ** 2));       // the narrows: steep rock walls at the dam
      z += d < w ? 0.6 * (d / w) ** 2 : 0.6 + steep * (d - w) * 5 * (1 + 0.5 * n(c / 40, r / 40, 3));   // valley walls
      z += 2.2 * n(c / 18, r / 18, 5) + 0.35 * n(c / 2.5, r / 2.5, 2);        // rock texture, fine detail
      z += 60 * (1 - smooth(0, 16, c));                                        // closed head of the valley
      bed[i] = z;
    });
    const level = 120 - 0.03 * damCol * 5 + 22;                                // reservoir: 22 m above the floor at the dam
    const [dc] = g.at(damCol, 0);
    for (let R = 0; R < H; R++) for (let C = 2 * g.F; C < dc; C++) { const i = R * W + C; water[i] = Math.max(0, level - bed[i]); }
    let top = H, bottom = 0;
    for (let R = 0; R < H; R++) if (water[R * W + dc - 1] > 0) { top = Math.min(top, R); bottom = Math.max(bottom, R); }
    const gauge = (c: number, label: string) => { const [col, row] = g.at(c, yc(c)); return { col, row, label }; };
    return {
      terrain: bed, width: W, height: H, dx: g.cell, depth: water, inflows: [], inflow: () => 0,
      features: [{ kind: 'dam', from: [dc, top - 2 * g.F], to: [dc, bottom + 2 * g.F] }],
      gauges: [gauge(damCol + 30, 'below the dam'), gauge(260, 'valley, 0.7 km down'), gauge(60, 'reservoir')],
    };
  },
};

// 2. river flood through a meandering valley
const river: ScenarioDef = {
  id: 'river', title: 'River flood wave',
  blurb: 'A meandering river with natural levees and an old cut-off meander; a flood rising from 40 to 520 m³/s and back enters upstream.',
  look: 'Bankfull first, then the levees overtopping on the outside of the bends and the old meander filling; try "Max depth" for the flood map.',
  solver: 'fluxcell', duration: 5 * 3600, interval: 150, colour: 'depth',
  build(thumb = false) {
    const g = refine(420, 220, 8, thumb ? 1 : FINE), { W, H } = g, n = noise(23), bed = new Float32Array(W * H), water = new Float32Array(W * H);
    const Wd = 420, Hd = 220, yAt = (c: number) => Hd / 2 + 34 * Math.sin(c / 46) + 12 * Math.sin(c / 17 + 0.7) + 5 * n(c / 30, 3, 2);
    const pts: [number, number][] = [];
    for (let c = -4; c <= Wd + 4; c += 1) pts.push([c, yAt(c)]);
    const oxbow: [number, number][] = [];
    for (let a = 0.3; a <= 2.9; a += 0.05) oxbow.push([250 + 26 * Math.cos(a + 1.6), Hd / 2 - 52 + 20 * Math.sin(a + 1.6)]);
    const dCh = distField(pts, Wd, Hd, g, 4.5), dOxF = distField(oxbow, Wd, Hd, g, 3);
    g.each((c, r, i) => {
      const d = dCh[i], dOx = dOxF[i], side = Math.abs(r - Hd / 2);
      let z = 40 - 0.0011 * c * 8;                                              // valley slope 1.1 m/km
      z += 0.35 * n(c / 25, r / 25, 4) + 0.12 * n(c / 6, r / 6, 2) + 0.05 * n(c / 1.5, r / 1.5, 2);   // floodplain texture
      z += 0.004 * Math.max(0, side - 40) * 8;                                   // floodplain rising gently to the sides
      z += smooth(70, 105, side) * (9 + 7 * n(c / 45, r / 45, 4));              // hills
      z += 0.7 * Math.exp(-(((d - 6) / 3) ** 2));                                // natural levees
      if (d < 4.5) { const cut = 3.2 * (1 - (d / 4.5) ** 2); z -= cut; water[i] = Math.max(0, cut - 1.9); }   // channel ~70 m wide, 3 m deep; base flow
      if (dOx < 3) { const cut = 1.6 * (1 - (dOx / 3) ** 2); z -= cut; water[i] = Math.max(water[i], cut - 0.6); }   // cut-off meander lake
      bed[i] = z;
    });
    const q: [number, number][] = [[0, 40], [1800, 40], [2.4 * 3600, 520], [4.2 * 3600, 90], [8 * 3600, 40]];
    const a = g.at(6, yAt(6) - 6), b = g.at(6, yAt(6) + 6), at = (c: number, r: number, label: string) => { const [col, row] = g.at(c, r); return { col, row, label }; };
    return {
      terrain: bed, width: W, height: H, dx: g.cell, depth: water,
      inflows: [{ kind: 'river', id: 'upstream', from: a, to: b, hydrograph: hydrograph(q) }],
      inflow: lerpSeries(q),
      gauges: [at(200, yAt(200), 'channel, mid-reach'), at(250 + 26 * Math.cos(3.0), Hd / 2 - 52 + 20 * Math.sin(3.0), 'old meander'), at(380, yAt(380), 'channel, downstream')],
    };
  },
};

// 3. storm over a small catchment
const catchment: ScenarioDef = {
  id: 'catchment', title: 'Storm over a catchment',
  blurb: 'Rolling hills draining through a branching stream network to an outlet; 45 mm/h of rain for 40 minutes, then dry.',
  look: 'Sheet flow on the slopes gathering into the tributaries, and the outlet hydrograph peaking after the rain stops, then receding.',
  solver: 'fluxcell', duration: 2.5 * 3600, interval: 60, colour: 'depth',
  build(thumb = false) {
    const g = refine(300, 220, 6, thumb ? 1 : FINE), { W, H } = g, n = noise(37), bed = new Float32Array(W * H);
    const Wd = 300, Hd = 220, out: [number, number] = [Wd - 1, Hd / 2 + 8];
    // streams: the control points densified and meandered (a perpendicular offset from the noise)
    const wig = (pts: [number, number][]) => {
      const o: [number, number][] = [];
      for (let k = 1; k < pts.length; k++) {
        const [x0, y0] = pts[k - 1], [x1, y1] = pts[k], L = Math.hypot(x1 - x0, y1 - y0), nx = -(y1 - y0) / L, ny = (x1 - x0) / L;
        for (let j = 0; j < 24; j++) {
          const f = j / 24, x = x0 + f * (x1 - x0), y = y0 + f * (y1 - y0), off = 9 * n(x / 24, y / 24, 3) * Math.sin(Math.PI * Math.min(1, f * 2, (1 - f) * 2 + 0.3));
          o.push([x + nx * off, y + ny * off]);
        }
      }
      o.push(pts[pts.length - 1]);
      return o;
    };
    const main = wig([[30, 70], [80, 90], [130, 105], [180, 112], [230, 116], [Wd - 1, out[1]]]);
    const tribs = [wig([[60, 190], [100, 160], [140, 130], [180, 112]]), wig([[150, 25], [175, 60], [200, 90], [230, 116]]),
                   wig([[20, 150], [60, 135], [100, 120], [130, 105]])];
    const dMain = distField(main, Wd, Hd, g, 2.5), dTrib = tribs.map(t => distField(t, Wd, Hd, g, 1.8));
    g.each((c, r, i) => {
      const dm = dMain[i], dt = Math.min(dTrib[0][i], dTrib[1][i], dTrib[2][i]);
      const toOut = Math.hypot((c - out[0]) / Wd, (r - out[1]) / Hd);
      let z = 20 + 28 * toOut;                                                   // the basin falls toward the outlet
      z += 6 * n(c / 55, r / 55, 5) + 0.12 * n(c / 2, r / 2, 2);                 // rolling hills, fine detail
      z += 14 * (1 - Math.exp(-Math.min(dm, dt * 1.3) / 22));                    // valleys cut along the streams
      if (dm < 2.5) z -= 1.2 * (1 - (dm / 2.5) ** 2);
      if (dt < 1.8) z -= 0.7 * (1 - (dt / 1.8) ** 2);
      const edge = Math.min(c, r, Hd - 1 - r) + 4 * n(c / 12, r / 12, 2);
      if (c < Wd - 14) z += 10 * (1 - smooth(0, 16, edge));                      // ridge around the basin
      bed[i] = z;
    });
    const mmhr = 45, until = 40 * 60, area = W * H * g.cell * g.cell;
    const at = (c: number, r: number, label: string) => { const [col, row] = g.at(c, r); return { col, row, label }; };
    return {
      terrain: bed, width: W, height: H, dx: g.cell, inflows: [],
      inflow: t => (t < until ? mmhr / 3.6e6 * area : 0),
      rain: { mmhr, until_s: until },
      gauges: [at(Wd - 20, out[1], 'stream near the outlet'), at(140, 130, 'south tributary'), at(90, 40, 'hillslope')],
    };
  },
};

// 4. cloudburst over a block of Uptown New Orleans (measured terrain, real building footprints)
interface CityData { widthM: number; heightM: number; dem: { cols: number; rows: number; dxM: number; dyM: number; margin: number; z: number[] }; buildings: number[][] }
const urban: ScenarioDef = {
  id: 'urban', title: 'Cloudburst over Uptown New Orleans',
  blurb: `An 890 × 820 m block of Uptown New Orleans on a 1 m grid: measured terrain (about 9 m, refined) and ${(nola as CityData).buildings.length.toLocaleString('en-US')} building footprints. 90 mm/h of rain for 45 minutes.`,
  look: 'Rain running off the roofs into the streets, which sit lower than the blocks, and collecting in the low streets and the trough on the east side. Storm drains and pumps are not modelled.',
  solver: 'fluxcell', duration: 1.5 * 3600, interval: 30, colour: 'depth',
  build(thumb = false) {
    const d = nola as CityData, cell = thumb ? 4 : 1, W = Math.floor(d.widthM / cell), H = Math.floor(d.heightM / cell);
    const { cols, rows, dxM, dyM, margin, z: Z } = d.dem;
    // ground: Catmull-Rom interpolation of the measured grid to the cell centres
    const cr = (p0: number, p1: number, p2: number, p3: number, t: number) =>
      p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
    const zAt = (j: number, k: number) => Z[Math.min(rows - 1, Math.max(0, k)) * cols + Math.min(cols - 1, Math.max(0, j))];
    const bed = new Float32Array(W * H), cover = new Uint8Array(W * H);
    for (let r = 0; r < H; r++) {
      const v = ((r + 0.5) * cell) / dyM - 0.5 + margin, k = Math.floor(v), ty = v - k;
      for (let c = 0; c < W; c++) {
        const u = ((c + 0.5) * cell) / dxM - 0.5 + margin, j = Math.floor(u), tx = u - j, row = [0, 0, 0, 0];
        for (let q = -1; q <= 2; q++) row[q + 1] = cr(zAt(j - 1, k + q), zAt(j, k + q), zAt(j + 1, k + q), zAt(j + 2, k + q), tx);
        bed[r * W + c] = cr(row[0], row[1], row[2], row[3], ty);
      }
    }
    // buildings: cells whose centre is inside a footprint rise by the building's height (even-odd scanline fill)
    const ground = bed.slice();
    for (const b of d.buildings) {
      const ht = b[0], n = (b.length - 1) / 2, xs: number[] = [], ys: number[] = [];
      for (let p = 0; p < n; p++) { xs.push(b[1 + 2 * p] / cell); ys.push(b[2 + 2 * p] / cell); }
      const r0 = Math.max(0, Math.floor(Math.min(...ys))), r1 = Math.min(H - 1, Math.ceil(Math.max(...ys)));
      for (let r = r0; r <= r1; r++) {
        const yc = r + 0.5, cross: number[] = [];
        for (let p = 0, q = n - 1; p < n; q = p++) {
          if ((ys[p] > yc) !== (ys[q] > yc)) cross.push(xs[p] + (yc - ys[p]) / (ys[q] - ys[p]) * (xs[q] - xs[p]));
        }
        cross.sort((a, b2) => a - b2);
        for (let k = 0; k + 1 < cross.length; k += 2) {
          for (let c = Math.max(0, Math.ceil(cross[k] - 0.5)); c <= Math.min(W - 1, Math.floor(cross[k + 1] - 0.5)); c++) {
            const i = r * W + c;
            if (cover[i] !== 3) { cover[i] = 3; bed[i] = ground[i] + ht; }
          }
        }
      }
    }
    // gauges: the lowest open ground in the west, centre and east thirds, away from the edges (15 % in)
    const low = (c0: number, c1: number) => {
      let best = -1;
      const mr = Math.round(0.15 * H), mc = Math.round(0.08 * W);
      for (let r = mr; r < H - mr; r++) for (let c = Math.max(mc, Math.round(c0)); c < Math.min(W - mc, Math.round(c1)); c++) {
        const i = r * W + c;
        if (cover[i] !== 3 && (best < 0 || ground[i] < ground[best])) best = i;
      }
      return { col: best % W, row: Math.floor(best / W) };
    };
    const mmhr = 90, until = 45 * 60, area = W * H * cell * cell;
    return {
      terrain: bed, width: W, height: H, dx: cell, cover, inflows: [],
      inflow: t => (t < until ? mmhr / 3.6e6 * area : 0),
      rain: { mmhr, until_s: until },
      gauges: [{ ...low(0, W / 3), label: 'lowest street, west' }, { ...low(W / 3, 2 * W / 3), label: 'lowest street, centre' },
               { ...low(2 * W / 3, W), label: 'lowest street, east' }],
    };
  },
};

// 5. ponds filling and spilling
const ponds: ScenarioDef = {
  id: 'ponds', title: 'Ponds filling and spilling',
  blurb: 'A spring (5 m³/s) at the head of a hillside valley with four natural hollows.',
  look: 'Each hollow filling to its lip before water spills on to the next; the gauges show the fill-and-spill sequence.',
  solver: 'fluxcell', duration: 2.5 * 3600, interval: 30, colour: 'depth',
  build(thumb = false) {
    const g = refine(320, 170, 4, thumb ? 1 : FINE), { W, H } = g, n = noise(61), bed = new Float32Array(W * H), mid = 170 / 2;
    const yc = (c: number) => mid + 14 * Math.sin(c / 50 + 0.4);
    const hollows: [number, number, number, number][] = [[70, yc(70), 28, 6], [140, yc(140) + 6, 36, 5], [205, yc(205) - 5, 24, 6.5], [262, yc(262), 32, 4.5]];
    g.each((c, r, i) => {
      const d = Math.abs(r - yc(c));
      let z = 28 - 0.012 * c * 4 + 0.05 * d * 4 + 1.2 * n(c / 26, r / 26, 5) + 0.08 * n(c / 2, r / 2, 2);
      for (const [hc, hr, rad, dep] of hollows) z -= dep * Math.exp(-((c - hc) ** 2 + (r - hr) ** 2) / (2 * (rad / 1.6) ** 2));
      z += 8 * smooth(50, 78, d + 6 * n(c / 15, r / 15, 2)) + 8 * (1 - smooth(0, 10, c));   // valley sides, closed head
      bed[i] = z;
    });
    const rate = 5;
    return {
      terrain: bed, width: W, height: H, dx: g.cell,
      inflows: [{ kind: 'point', id: 'spring', cell: g.at(12, yc(12)), rate, radius: g.F }],
      inflow: () => rate,
      gauges: hollows.map(([hc, hr], k) => { const [col, row] = g.at(hc, hr); return { col, row, label: `hollow ${k + 1}` }; }),
    };
  },
};

export const SCENARIOS: ScenarioDef[] = [damBreak, river, catchment, urban, ponds];
