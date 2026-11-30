/**
 * main.ts: the gradis-lib playground. Ready-made scenarios (scenarios.ts) or your own GeoTIFF terrain, run on the GPU
 * with Simulation. The map shows the terrain (elevation tint, multi-directional hillshade, contours) and the water as it
 * runs (depth, maximum depth, speed or water level); gauges are gathered on the GPU; the charts show gauge depths and
 * the water balance.
 *
 *   npm run example:browser      -> http://127.0.0.1:5310/examples/browser/
 */
import { Simulation, SOLVERS, readGeoTIFF, prepareDEM, requestDevice } from '../../src/index.js';
import type { SolverName } from '../../src/index.js';
import { SCENARIOS } from './scenarios.js';
import type { ScenarioDef, ScenarioCase } from './scenarios.js';

type Mode = 'depth' | 'max' | 'speed' | 'wse';
type Case = ScenarioCase & { mask?: Uint8Array; cellAspect?: number; style?: 'urban' | 'natural' };
type RGB = [number, number, number];
/** Terrain image at `up` pixels per cell, with its hillshade (0..1) per pixel. */
type Base = { rgb: Uint8ClampedArray<ArrayBuffer>; shade: Float32Array; up: number; w: number; h: number; exact: boolean };
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const ui = {
  cards: $('cards'), file: $<HTMLInputElement>('file'), drop: $('drop'), title: $('title'), about: $('about'),
  solver: $<HTMLSelectElement>('solver'), duration: $<HTMLInputElement>('duration'), grid: $<HTMLSelectElement>('grid'),
  rain: $<HTMLInputElement>('rain'), run: $<HTMLButtonElement>('run'), stop: $<HTMLButtonElement>('stop'),
  progress: $('progress'), progressT: $('progress-t'), progressRt: $('progress-rt'),
  dlCsv: $<HTMLButtonElement>('dl-csv'), dlPng: $<HTMLButtonElement>('dl-png'), log: $<HTMLPreElement>('log'),
  wrap: $('map-wrap'), map: $<HTMLCanvasElement>('map'), empty: $('empty'), badge: $('badge'), badgeT: $('badge-t'),
  legend: $('legend'), legendTitle: $('legend-title'), legendBar: $('legend-bar'), legendTicks: $('legend-ticks'), tip: $('tip'),
  colour: $('colour'), clear: $<HTMLButtonElement>('clear-gauges'), readout: $('readout'),
  chartG: $<HTMLCanvasElement>('chart-g'), keysG: $('keys-g'), chartF: $<HTMLCanvasElement>('chart-f'), keysF: $('keys-f'),
  chartFTitle: $('chart-f-title'), chartFSub: $('chart-f-sub'),
  st: $('s-t'), sh: $('s-h'), sa: $('s-a'), svol: $('s-vol'), sspeed: $('s-speed'),
  gpuPill: $('gpu-pill'), gpuText: $('gpu-text'),
};

// state
let current: { def: ScenarioDef | null; c: Case | null; name: string } = { def: null, c: null, name: '' };
let sim: Simulation | null = null;
let device: GPUDevice | null = null;
let running = false, stopAsked = false, mode: Mode = 'depth';
let gauges: { col: number; row: number; label: string; series: [number, number][] }[] = [];
let W = 0, H = 0, dx = 1, aspect = 1, duration = 0;
let terrain: Float32Array | null = null, mask: Uint8Array | null = null;
let base: Base | null = null;
let state: { h: Float32Array; u: Float32Array; v: Float32Array } | null = null;
let maxDepth: Float32Array | null = null;
const timing: { adv: number; read: number; draw: number; step: number }[] = [];
let flow: { t: number; inflow: number; outflow: number; volume: number }[] = [];
const built = new Map<string, Case>();

// utilities
function log(msg: string, cls = '') {
  const line = document.createElement('span');
  if (cls) line.className = cls;
  line.textContent = `${new Date().toLocaleTimeString()}  ${msg}\n`;
  ui.log.append(line);
  ui.log.scrollTop = ui.log.scrollHeight;
}
const fmtT = (t: number) => t < 120 ? `${t.toFixed(t < 10 ? 1 : 0)} s` : t < 7200 ? `${(t / 60).toFixed(t < 600 ? 1 : 0)} min` : `${(t / 3600).toFixed(2)} h`;
const fmtClock = (t: number) => { const h = Math.floor(t / 3600), m = Math.floor(t % 3600 / 60), s = Math.floor(t % 60); return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`; };
const fmtV = (v: number) => v < 1e4 ? `${v.toFixed(0)} m³` : v < 1e6 ? `${(v / 1e3).toFixed(1)}k m³` : `${(v / 1e6).toFixed(2)} M m³`;
const fmtA = (a: number) => a < 1e4 ? `${a.toFixed(0)} m²` : a < 1e6 ? `${(a / 1e4).toFixed(2)} ha` : `${(a / 1e6).toFixed(2)} km²`;
const solverName = (s: string | null) => (s && (SOLVERS as Record<string, { label: string }>)[s]?.label) || s || '-';
const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const nextFrame = () => new Promise(r => { requestAnimationFrame(() => r(null)); setTimeout(r, 50); });   // rAF pauses in hidden tabs
function save(blob: Blob, name: string) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}
const setBusy = (busy: boolean) => {
  ui.run.disabled = busy || !current.c; ui.stop.disabled = !busy; ui.file.disabled = busy;
  for (const b of ui.cards.querySelectorAll('button')) (b as HTMLButtonElement).disabled = busy;
};
function niceStep(range: number, count: number) {
  const raw = range / Math.max(1, count), p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}

// colour ramps
const RAMP: Record<string, RGB[]> = {
  land:  [[52, 98, 56], [84, 128, 64], [132, 152, 84], [170, 158, 104], [150, 118, 84], [122, 100, 86], [134, 122, 110]],
  urban: [[176, 182, 178], [204, 206, 198], [228, 225, 214]],
  depth: [[150, 205, 240], [64, 150, 214], [24, 98, 182], [12, 58, 132], [6, 30, 82]],
  speed: [[255, 238, 170], [253, 180, 84], [236, 102, 48], [190, 30, 45], [100, 8, 60]],
  wse:   [[190, 242, 250], [86, 206, 230], [10, 150, 192], [16, 96, 146], [30, 50, 122]],
};
function ramp(stops: RGB[], t: number): RGB {
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k, a = stops[k], b = stops[k + 1];
  return [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])];
}
const rampCss = (stops: RGB[]) => `linear-gradient(90deg, ${stops.map(c => `rgb(${c.map(Math.round).join(',')})`).join(', ')})`;
const LAYER: Record<Mode, { title: string; stops: RGB[]; unit: string }> = {
  depth: { title: 'Water depth', stops: RAMP.depth, unit: 'm' },
  max:   { title: 'Maximum depth so far', stops: RAMP.depth, unit: 'm' },
  speed: { title: 'Flow speed', stops: RAMP.speed, unit: 'm/s' },
  wse:   { title: 'Water level', stops: RAMP.wse, unit: 'm' },
};

const ROOF: RGB = [196, 190, 182];

/** Pixels per cell for a map `cssWidth` wide: the terrain image is drawn at screen resolution (at most 6 M pixels). */
function upFor(cssWidth: number) {
  let up = Math.max(1, Math.min(4, Math.round(cssWidth * (window.devicePixelRatio || 1) / W)));
  while (up > 1 && W * H * up * up > 6e6) up--;
  return up;
}

/** Bilinear sample of a cell field at pixel (px, py) of an image with `up` pixels per cell. */
function bilinear(f: Float32Array, W: number, H: number, up: number, px: number, py: number) {
  const fx = Math.min(W - 1, Math.max(0, (px + 0.5) / up - 0.5)), fy = Math.min(H - 1, Math.max(0, (py + 0.5) / up - 0.5));
  const c0 = Math.min(W - 2, Math.floor(fx)), r0 = Math.min(H - 2, Math.floor(fy)), tx = fx - c0, ty = fy - r0, i = r0 * W + c0;
  return (f[i] * (1 - tx) + f[i + 1] * tx) * (1 - ty) + (f[i + W] * (1 - tx) + f[i + W + 1] * tx) * ty;
}

/**
 * Terrain image at `up` pixels per cell: elevation tint (2nd-98th percentile), hillshade from interpolated slopes (NW
 * light plus light from above), thin contour lines. Cities are drawn cell-exact: the ground shaded without the
 * buildings, roofs outlined, with a short shadow to the south-east.
 */
function renderTerrain(z: Float32Array, W: number, H: number, dx: number, mask: Uint8Array | null, style: 'urban' | 'natural', cover?: Uint8Array, up = 1): Base {
  const N = W * H, sample: number[] = [];
  const isB = (c: number, r: number) => !!cover && c >= 0 && r >= 0 && c < W && r < H && cover[r * W + c] === 3;
  for (let i = 0; i < N; i += Math.max(1, Math.floor(N / 20000))) if (!(mask && mask[i]) && !(cover && cover[i] === 3) && Number.isFinite(z[i])) sample.push(z[i]);
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(sample.length * 0.02)] ?? 0, hi = sample[Math.floor(sample.length * 0.98)] ?? 1, span = Math.max(1e-6, hi - lo);
  const relief = (sample[sample.length - 1] ?? 1) - (sample[0] ?? 0);
  const urban = style === 'urban';
  const ex = urban ? 4 : Math.min(5, Math.max(1.5, 6 * dx / Math.max(relief, 1)));
  const step = niceStep(span, urban ? 4 : 12);
  // slopes of the ground: a building neighbour counts as the cell itself
  const at = (c: number, r: number, c0: number, r0: number) => {
    const cc = Math.min(W - 1, Math.max(0, c)), rr = Math.min(H - 1, Math.max(0, r));
    return isB(cc, rr) && !isB(c0, r0) ? z[r0 * W + c0] : z[rr * W + cc];
  };
  const gx = new Float32Array(N), gy = new Float32Array(N);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    gx[r * W + c] = isB(c, r) ? 0 : ex * (at(c + 1, r, c, r) - at(c - 1, r, c, r)) / (2 * dx);
    gy[r * W + c] = isB(c, r) ? 0 : ex * (at(c, r + 1, c, r) - at(c, r - 1, c, r)) / (2 * dx);
  }
  const w = W * up, h = H * up, rgb = new Uint8ClampedArray(w * h * 4), shade = new Float32Array(w * h);
  const stops = urban ? RAMP.urban : RAMP.land;
  const zRow = new Float32Array(w), zPrev = new Float32Array(w);
  for (let py = 0; py < h; py++) {
    const r = Math.min(H - 1, Math.floor(py / up));
    for (let px = 0; px < w; px++) zRow[px] = urban || up === 1 ? z[r * W + Math.min(W - 1, Math.floor(px / up))] : bilinear(z, W, H, up, px, py);
    for (let px = 0; px < w; px++) {
      const c = Math.min(W - 1, Math.floor(px / up)), i = r * W + c, o = py * w + px;
      if (mask && mask[i]) { rgb[4 * o] = 34; rgb[4 * o + 1] = 38; rgb[4 * o + 2] = 46; rgb[4 * o + 3] = 255; continue; }
      const smooth = !urban && up > 1;
      const sx = smooth ? bilinear(gx, W, H, up, px, py) : gx[i], sy = smooth ? bilinear(gy, W, H, up, px, py) : gy[i];
      const nz = 1 / Math.hypot(sx, sy, 1);
      const nw = Math.max(0, (0.5 * sx + 0.5 * sy + 0.7071) * nz);       // light from the NW at 45 degrees
      const s = Math.min(1.12, 0.75 * nw / 0.7071 + 0.25 * nz);          // flat ground = 1
      shade[o] = s;
      const zz = zRow[px];
      let [R, G, B] = ramp(stops, (zz - lo) / span);
      if (isB(c, r)) {
        // roof, with a darker outline where it meets the ground (at 2+ pixels per cell)
        [R, G, B] = ROOF;
        const fx = px % up, fy = py % up;
        if (up > 1 && ((fx === 0 && !isB(c - 1, r)) || (fx === up - 1 && !isB(c + 1, r)) || (fy === 0 && !isB(c, r - 1)) || (fy === up - 1 && !isB(c, r + 1)))) {
          R *= 0.62; G *= 0.62; B *= 0.62;
        }
      } else {
        const k = (urban ? 0.55 : 0.28) + (urban ? 0.47 : 0.78) * s;
        R *= k; G *= k; B *= k;
        if (cover && (isB(c - 1, r - 1) || isB(c - 2, r - 2) || isB(c - 1, r - 2) || isB(c - 2, r - 1))) { R *= 0.8; G *= 0.8; B *= 0.8; }   // building shadow
        if (px > 0 && py > 0 && !(cover && (isB(Math.min(W - 1, Math.floor((px - 1) / up)), r) || isB(c, Math.min(H - 1, Math.floor((py - 1) / up)))))) {
          const b = Math.floor(zz / step);
          if (Math.floor(zRow[px - 1] / step) !== b || Math.floor(zPrev[px] / step) !== b) {
            const f = urban ? 0.88 : ((b % 5) + 5) % 5 === 0 ? 0.72 : 0.86; R *= f; G *= f; B *= f;
          }
        }
      }
      rgb[4 * o] = R; rgb[4 * o + 1] = G; rgb[4 * o + 2] = B; rgb[4 * o + 3] = 255;
    }
    zPrev.set(zRow);
  }
  return { rgb, shade, up, w, h, exact: urban };
}

// scenario gallery
const getCase = (def: ScenarioDef): Case => {
  let c = built.get(def.id);
  if (!c) { c = { ...def.build(), style: def.id === 'urban' ? 'urban' : 'natural' }; built.set(def.id, c); }
  return c;
};
for (const def of SCENARIOS) {
  const b = document.createElement('button');
  b.className = 'scn'; b.dataset.id = def.id; b.setAttribute('aria-pressed', 'false');
  const cv = document.createElement('canvas'); cv.width = 184; cv.height = 120;
  const txt = document.createElement('div');
  const t = document.createElement('b'); t.textContent = def.title;
  const s = document.createElement('span'); s.textContent = def.blurb;
  txt.append(t, s); b.append(cv, txt);
  b.addEventListener('click', () => loadScenario(def));
  ui.cards.append(b);
}
for (const [name, s] of Object.entries(SOLVERS)) ui.solver.append(new Option(s.label, name));

// thumbnails, drawn after first paint
setTimeout(() => {
  for (const def of SCENARIOS) {
    const c: Case = { ...def.build(true), style: def.id === 'urban' ? 'urban' : 'natural' }, cv = ui.cards.querySelector<HTMLCanvasElement>(`.scn[data-id="${def.id}"] canvas`)!;
    const t = renderTerrain(c.terrain, c.width, c.height, c.dx, null, c.style ?? 'natural', c.cover);
    if (c.depth) paintWater(t, { gw: c.width, gh: c.height, f: 1, zc: c.terrain, dxm: c.dx }, c.depth, null, null, 'depth', c.terrain, c.width, c.height);
    const off = new OffscreenCanvas(t.w, t.h);
    off.getContext('2d')!.putImageData(new ImageData(t.rgb, t.w, t.h), 0, 0);
    const ctx = cv.getContext('2d')!, k = Math.max(cv.width / t.w, cv.height / t.h);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, (cv.width - t.w * k) / 2, (cv.height - t.h * k) / 2, t.w * k, t.h * k);
  }
}, 30);

function markCard(id: string | null) {
  for (const b of ui.cards.querySelectorAll<HTMLButtonElement>('.scn')) b.setAttribute('aria-pressed', String(b.dataset.id === id));
}

function loadScenario(def: ScenarioDef) {
  if (running) return;
  const c = getCase(def);
  markCard(def.id);
  ui.duration.value = String(def.duration);
  for (const o of ui.solver.options) o.text = solverName(o.value) + (o.value === def.solver ? '  (recommended)' : '');
  ui.solver.value = def.solver;
  ui.title.textContent = def.title;
  ui.about.textContent = `${def.blurb} ${def.look}` + (c.rain ? ` Rain: ${c.rain.mmhr} mm/h until ${fmtT(c.rain.until_s)}.` : '');
  if (def.colour) setMode(def.colour);
  setCase(c, def.title, def);
  gauges = c.gauges.map(g => ({ ...g, series: [] }));
  redraw();
}

function setCase(c: Case, name: string, def: ScenarioDef | null) {
  sim?.dispose(); sim = null;
  current = { def, c, name };
  W = c.width; H = c.height; dx = c.dx; aspect = c.cellAspect ?? 1;
  terrain = c.terrain; mask = c.mask ?? null;
  grid = identity(); fillGrids(c);
  base = renderTerrain(terrain, W, H, dx, mask, c.style ?? 'natural', c.cover, upFor(mapSize().cssW));
  gauges = []; flow = []; maxDepth = null;
  state = c.depth ? { h: c.depth, u: new Float32Array(W * H), v: new Float32Array(W * H) } : null;
  for (const el of [ui.st, ui.sh, ui.sa, ui.svol, ui.sspeed]) el.textContent = '-';
  ui.progress.style.width = '0'; ui.progressT.textContent = '\u00a0'; ui.progressRt.textContent = '';
  ui.empty.hidden = true; ui.legend.hidden = false;
  ui.dlCsv.disabled = true; ui.dlPng.disabled = false;
  setBusy(false);
  redraw();
  log(`Loaded ${name} (${W} × ${H} cells, ${dx.toFixed(1)} m)`, 'ok');
}

async function openTerrain(f: File) {
  if (running) return;
  try {
    log(`Reading ${f.name}…`);
    const t0 = performance.now();
    const dem = prepareDEM(await readGeoTIFF(new Uint8Array(await f.arrayBuffer())));
    log(`Read and prepared in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    markCard(null);
    ui.title.textContent = f.name;
    ui.about.textContent = `${dem.width} × ${dem.height} cells at ${dem.dx.toFixed(1)} m. Set the rain on the left, click the map to place gauges, then press Run.`;
    for (const o of ui.solver.options) o.text = solverName(o.value);
    ui.solver.value = 'fluxcell';
    if (!(Number(ui.rain.value) > 0)) ui.rain.value = '50';
    setCase({ terrain: dem.terrain, width: dem.width, height: dem.height, dx: dem.dx, mask: dem.mask, cellAspect: dem.cellAspect,
              inflows: [], inflow: null, gauges: [] }, f.name, null);
  } catch (e: any) { log(`Could not read ${f.name}: ${e.message ?? e}`, 'err'); }
}
ui.file.addEventListener('change', () => { const f = ui.file.files?.[0]; if (f) openTerrain(f); });
ui.drop.addEventListener('dragover', e => { e.preventDefault(); ui.drop.classList.add('over'); });
ui.drop.addEventListener('dragleave', () => ui.drop.classList.remove('over'));
ui.drop.addEventListener('drop', e => { e.preventDefault(); ui.drop.classList.remove('over'); const f = e.dataTransfer?.files?.[0]; if (f) openTerrain(f); });

// model grid: the case runs on a coarser grid than it is drawn on (block-averaged terrain), chosen per device
/** The grid the water lives on: gw x gh cells of f display cells each, its ground zc and cell size dxm [m]. */
type Grid = { gw: number; gh: number; f: number; zc: Float32Array; dxm: number };
const identity = (): Grid => ({ gw: W, gh: H, f: 1, zc: terrain!, dxm: dx });
let grid: Grid | null = null;
const MAX_AUTO_M = 10;          // Auto never runs coarser than this
const URBAN_MAX_M = 4;          // streets need at most this
const BUDGET_S = 20;            // Auto aims to finish a run within this wall time
const PROBE_S = 3;              // ... judged from this much wall time on the coarsest grid
const MARGIN = 1.6;             // ... with this margin when the probe did not see the whole run
const autoCache = new Map<string, number>();

/** Coarsening factors offered for a case: whole multiples of the native cell up to 10 m (4 m for a city). */
function gridFactors(c: Case): number[] {
  const fmax = Math.max(1, Math.floor((c.style === 'urban' ? URBAN_MAX_M : MAX_AUTO_M) * 1.08 / c.dx));
  const nice = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32];
  const fs = nice.filter(f => f < fmax);
  return [...fs, fmax];
}

/** The case on a grid f times coarser: block means of ground (a city cell is a building only when most of it is),
 *  depth averaged (volume kept), inflow lines, cells and gauges moved to the coarse cells. */
function coarsen(c: Case, f: number): Case {
  if (f === 1) return c;
  const gw = Math.floor(c.width / f), gh = Math.floor(c.height / f), N = gw * gh;
  const z = new Float32Array(N), depth = c.depth ? new Float32Array(N) : undefined, mk = c.mask ? new Uint8Array(N) : undefined;
  for (let R = 0; R < gh; R++) for (let C = 0; C < gw; C++) {
    let zs = 0, n = 0, zb = 0, nb = 0, ds = 0, masked = 0;
    for (let r = R * f; r < R * f + f; r++) for (let q = C * f; q < C * f + f; q++) {
      const i = r * c.width + q;
      if (c.mask && c.mask[i]) { masked++; continue; }
      if (c.cover && c.cover[i] === 3) { zb += c.terrain[i]; nb++; } else { zs += c.terrain[i]; n++; }
      if (c.depth) ds += c.depth[i];
    }
    const k = R * gw + C;
    z[k] = nb > n ? zb / nb : n ? zs / n : zb / Math.max(1, nb);
    if (depth) depth[k] = ds / (f * f);
    if (mk) mk[k] = masked * 2 > f * f ? 1 : 0;
  }
  const cell = (p: [number, number]): [number, number] => [Math.min(gw - 1, Math.floor(p[0] / f)), Math.min(gh - 1, Math.floor(p[1] / f))];
  return {
    ...c, terrain: z, width: gw, height: gh, dx: c.dx * f, depth, mask: mk, cover: undefined,
    inflows: c.inflows.map(s => s.kind === 'river' ? { ...s, from: cell(s.from), to: cell(s.to) }
                                                   : { ...s, cell: cell(s.cell), radius: Math.round((s.radius ?? 0) / f) }),
    gauges: c.gauges.map(g => { const [col, row] = cell([g.col, g.row]); return { ...g, col, row }; }),
  };
}

/** The model cell a gauge reads: on a coarser grid, the lowest cell around it (a gauge sits in the channel). */
function gaugeCell(g: { col: number; row: number }, c: Case, f: number): [number, number] {
  const C = Math.min(c.width - 1, Math.floor(g.col / f)), R = Math.min(c.height - 1, Math.floor(g.row / f));
  if (f === 1) return [C, R];
  let best: [number, number] = [C, R];
  for (let r = Math.max(0, R - 1); r <= Math.min(c.height - 1, R + 1); r++) for (let q = Math.max(0, C - 1); q <= Math.min(c.width - 1, C + 1); q++)
    if (c.terrain[r * c.width + q] < c.terrain[best[1] * c.width + best[0]]) best = [q, r];
  return best;
}

async function buildSim(dev: GPUDevice, c: Case, solver: SolverName) {
  const s = await Simulation.create(dev, {
    dem: { terrain: c.terrain, width: c.width, height: c.height, dx: c.dx, cellAspect: c.cellAspect ?? 1, mask: c.mask },
    solver, depth: c.depth, trackMaxima: true,
  });
  for (const f of c.inflows) {
    if (f.kind === 'river') s.addRiverInflow(f.id, f.from, f.to, f.hydrograph);
    else s.addPointInflow(f.id, f.cell, f.rate, f.radius ?? 0);
  }
  if (c.rain) s.setRain(c.rain.mmhr);
  return s;
}

/**
 * Auto: runs the case on its coarsest grid on this GPU for up to PROBE_S of wall time (the whole run when it is
 * that quick), then takes the finest grid whose estimated run fits the budget. Cost grows as 1/dx^3 (cells 1/dx^2,
 * explicit steps 1/dx); the margin covers the deeper, faster water later in a run than the probe saw.
 */
async function autoFactor(dev: GPUDevice, c: Case, solver: SolverName, total: number): Promise<number> {
  const fs = gridFactors(c), key = `${current.name}|${solver}|${total}`;
  if (autoCache.has(key)) return autoCache.get(key)!;
  const fc = fs[fs.length - 1], cc = coarsen(c, fc);
  const s = await buildSim(dev, cc, solver);
  try {
    await s.advance(Math.min(5, total * 0.005));                     // warm-up: pipelines, first batches
    const t0 = performance.now(), s0 = s.t;
    let chunk = total / 200;
    while (s.t < total - 1e-9 && performance.now() - t0 < PROBE_S * 1000) {
      const w = performance.now();
      await s.advance(Math.min(chunk, total - s.t));
      chunk *= Math.min(2, Math.max(0.5, 0.25 / Math.max(1e-3, (performance.now() - w) / 1000)));
    }
    const done = s.t >= total - 1e-9;
    const perSimS = (performance.now() - t0) / 1000 / Math.max(1e-6, s.t - s0) * (done ? 1 : MARGIN);   // wall s per simulated s
    let pick = fc;
    for (const f of fs) {                                             // finest first
      const est = perSimS * total * (fc / f) ** 3;
      if (est <= BUDGET_S) { pick = f; break; }
    }
    log(`Auto grid: ${(c.dx * pick).toFixed(1)} m (on this GPU the ${(c.dx * fc).toFixed(1)} m grid runs ${(1 / perSimS).toFixed(0)}× real time)`);
    autoCache.set(key, pick);
    return pick;
  } finally { s.dispose(); }
}

function fillGrids(c: Case) {
  ui.grid.replaceChildren(new Option('Auto (fits this device)', 'auto'));
  for (const f of gridFactors(c).reverse()) {
    const m = c.dx * f, cells = Math.floor(c.width / f) * Math.floor(c.height / f);
    ui.grid.append(new Option(`${m < 10 ? m.toFixed(1) : m.toFixed(0)} m  (${(cells / 1e3).toFixed(0)}k cells)${f === 1 ? ', full detail' : ''}`, String(f)));
  }
  ui.grid.value = 'auto';
}

// running
async function getDevice(): Promise<GPUDevice> {
  if (device) return device;
  device = await requestDevice();
  device.lost.then(info => { log(`GPU device lost: ${info.message}`, 'err'); device = null; });
  return device;
}

ui.run.addEventListener('click', async () => {
  const c0 = current.c;
  if (!c0 || running) return;
  running = true; stopAsked = false;
  setBusy(true);
  ui.dlCsv.disabled = true;
  try {
    const dev = await getDevice();
    sim?.dispose(); sim = null;
    const solver = (ui.solver.value || 'fluxcell') as SolverName;
    duration = Math.max(0, Number(ui.duration.value));
    if (ui.grid.value === 'auto') log('Timing this GPU to choose the model grid…');
    const f = ui.grid.value === 'auto' ? await autoFactor(dev, c0, solver, duration) : Number(ui.grid.value);
    const c = coarsen(c0, f);
    grid = { gw: c.width, gh: c.height, f, zc: c.terrain, dxm: c.dx };
    sim = await buildSim(dev, c, solver);
    for (const g of gauges) g.series = [];
    log(`Model grid ${c.width} × ${c.height} at ${c.dx.toFixed(1)} m${f > 1 ? ` (drawn on the ${c0.dx.toFixed(1)} m terrain)` : ''}, solver ${solverName(sim.solver)}`);
    if (current.def && solver !== current.def.solver) log(`Recommended for this scenario: ${solverName(current.def.solver)}`, 'warn');

    // forcing the page adds: the scenario's rain (until its stop time) and the extra rain
    const extra = Math.max(0, Number(ui.rain.value) || 0), sRain = c.rain ?? null;
    const rainNow = (t: number) => (sRain && t < sRain.until_s ? sRain.mmhr : 0) + extra;
    let rainOn = rainNow(0);
    sim.setRain(rainOn);
    let active = c.width * c.height; if (c.mask) { active = 0; for (const m of c.mask) if (!m) active++; }
    const cellA = c.dx * c.dx, area = active * cellA;
    const inflowAt = (t: number) => (c.inflow ? c.inflow(t) - (sRain && t < sRain.until_s ? sRain.mmhr / 3.6e6 * c0.width * c0.height * c0.dx * c0.dx : 0) : 0) + rainNow(t) / 3.6e6 * area;
    const knownInflow = !!c.inflow || extra > 0;

    // the simulated time per update adapts so each update takes about FRAME_S of wall time (smooth, few readbacks)
    const FRAME_S = 0.12;
    let chunk = Math.max(0.5, Math.min(duration / 400, current.def?.interval ?? 10));
    const wall0 = performance.now();
    let vPrev = await volumeNow(cellA), tPrev = 0;
    flow = [{ t: 0, inflow: inflowAt(0), outflow: 0, volume: vPrev }];
    while (!stopAsked && sim.t < duration - 1e-9) {
      let step = Math.min(chunk, duration - sim.t);
      if (sRain && sim.t < sRain.until_s) step = Math.min(step, sRain.until_s - sim.t);
      const w0 = performance.now();
      await sim.advance(step);
      const took = (performance.now() - w0) / 1000;
      const tA = performance.now();
      chunk = Math.max(0.05, Math.min(duration / 60, chunk * Math.min(2, Math.max(0.5, FRAME_S / Math.max(1e-3, took)))));
      const t = sim.t, rate = rainNow(t);
      if (rate !== rainOn) { sim.setRain(rate); rainOn = rate; log(`Rain ${rate > 0 ? `now ${rate} mm/h` : 'stopped'} at ${fmtT(t)}`); }

      state = await sim.readState();
      if (mode === 'max' || sim.t >= duration - 1e-9) maxDepth = (await sim.maxima()).depth;
      if (gauges.length) {
        const s = await sim.sample(gauges.map(g => gaugeCell(g, c, f)));
        gauges.forEach((g, k) => g.series.push([t, s[k].h]));
      }
      const tR = performance.now();
      let vol = 0, wet = 0, hmax = 0;
      for (const d of state.h) if (d > 0) { vol += d; if (d > 0.05) wet++; if (d > hmax) hmax = d; }
      vol *= cellA;
      // water balance over the update: what came in, minus what stayed, left through the edges
      const n = 8, hh = (t - tPrev) / n;
      let vin = 0; for (let k = 0; k < n; k++) vin += inflowAt(tPrev + (k + 0.5) * hh) * hh;
      flow.push({ t, inflow: inflowAt(t), outflow: Math.max(0, (vin - (vol - vPrev)) / Math.max(1e-9, t - tPrev)), volume: vol });
      vPrev = vol; tPrev = t;

      const wall = (performance.now() - wall0) / 1000, rt = wall > 0 ? t / wall : 0;
      ui.st.textContent = fmtT(t);
      ui.sh.textContent = `${hmax.toFixed(2)} m`;
      ui.sa.textContent = fmtA(wet * cellA);
      ui.svol.textContent = fmtV(vol);
      ui.sspeed.textContent = rt ? `${rt.toFixed(rt < 10 ? 1 : 0)}× real time` : '-';
      ui.progress.style.width = `${Math.min(100, 100 * t / duration)}%`;
      ui.progressT.textContent = `${fmtT(t)} of ${fmtT(duration)}`;
      ui.progressRt.textContent = rt ? `${rt.toFixed(rt < 10 ? 1 : 0)}× real time` : '';
      const tD0 = performance.now();
      redraw(knownInflow);
      timing.push({ adv: tA - w0, read: tR - tA, draw: performance.now() - tD0, step }); if (timing.length > 500) timing.shift();
      await nextFrame();
    }
    maxDepth = (await sim.maxima()).depth;
    redraw(knownInflow);
    log(stopAsked ? `Stopped at ${fmtT(sim.t)}` : `Done: ${fmtT(sim.t)} simulated in ${((performance.now() - wall0) / 1000).toFixed(1)} s`, stopAsked ? '' : 'ok');
    ui.dlCsv.disabled = !gauges.length;
  } catch (e: any) {
    log(`Run failed: ${e.message ?? e}`, 'err');
    console.error(e);
  } finally {
    running = false;
    setBusy(false);
  }
});

async function volumeNow(cellA: number) {
  const h = await sim!.readDepth();
  let v = 0; for (const d of h) if (d > 0) v += d;
  return v * cellA;
}

ui.stop.addEventListener('click', () => { stopAsked = true; });
ui.dlCsv.addEventListener('click', () => {
  const ts = [...new Set(gauges.flatMap(g => g.series.map(s => s[0])))].sort((a, b) => a - b);
  const rows = [['t_s', ...gauges.map(g => `"${g.label} depth_m"`)].join(',')];
  for (const t of ts) rows.push([t, ...gauges.map(g => g.series.find(s => s[0] === t)?.[1] ?? '')].join(','));
  save(new Blob([rows.join('\n')], { type: 'text/csv' }), 'gauges.csv');
});
ui.dlPng.addEventListener('click', () => ui.map.toBlob(b => b && save(b, `map-${mode}.png`)));

// map interaction
function cellAt(ev: MouseEvent) {
  const rect = ui.map.getBoundingClientRect();
  const col = Math.floor((ev.clientX - rect.left) / rect.width * W), row = Math.floor((ev.clientY - rect.top) / rect.height * H);
  return col >= 0 && col < W && row >= 0 && row < H ? { col, row, i: row * W + col } : null;
}
ui.map.addEventListener('mousemove', ev => {
  const c = cellAt(ev);
  if (!c || !terrain) { ui.tip.style.display = 'none'; return; }
  const g = grid ?? identity(), gi = Math.min(g.gh - 1, Math.floor(c.row / g.f)) * g.gw + Math.min(g.gw - 1, Math.floor(c.col / g.f));
  const ok = !!state && state.h.length === g.gw * g.gh;
  const h = ok ? state!.h[gi] : 0, u = ok ? state!.u[gi] : 0, v = ok ? state!.v[gi] : 0, z = terrain[c.i];
  const lines = [`<b>${(c.col * dx).toFixed(0)} m, ${(c.row * dx * aspect).toFixed(0)} m</b>`, `ground ${z.toFixed(2)} m`];
  if (h > 0.001) lines.push(`depth <b>${h.toFixed(2)} m</b>, level ${(z + h).toFixed(2)} m`, `speed ${Math.hypot(u, v).toFixed(2)} m/s`);
  else lines.push('dry');
  if (maxDepth && maxDepth.length === g.gw * g.gh && maxDepth[gi] > 0.001) lines.push(`max depth ${maxDepth[gi].toFixed(2)} m`);
  ui.tip.innerHTML = lines.join('<br>');
  const wr = ui.wrap.getBoundingClientRect();
  let x = ev.clientX - wr.left + 14, y = ev.clientY - wr.top + 14;
  ui.tip.style.display = 'block';
  if (x + ui.tip.offsetWidth > wr.width - 8) x -= ui.tip.offsetWidth + 28;
  if (y + ui.tip.offsetHeight > wr.height - 8) y -= ui.tip.offsetHeight + 28;
  ui.tip.style.left = `${x}px`; ui.tip.style.top = `${y}px`;
});
ui.map.addEventListener('mouseleave', () => { ui.tip.style.display = 'none'; });
ui.map.addEventListener('click', ev => {
  const c = cellAt(ev);
  if (!c || !terrain) return;
  const g = { col: c.col, row: c.row, label: `gauge ${gauges.length + 1}`, series: [] as [number, number][] };
  gauges.push(g);
  log(`Placed ${g.label} at ${(c.col * dx).toFixed(0)} m, ${(c.row * dx * aspect).toFixed(0)} m${running ? '' : ' (recorded from the next run)'}`);
  redraw();
});
ui.clear.addEventListener('click', () => { gauges = []; redraw(); });

function setMode(m: Mode) {
  mode = m;
  for (const b of ui.colour.querySelectorAll<HTMLButtonElement>('button')) b.setAttribute('aria-pressed', String(b.dataset.mode === m));
}
ui.colour.addEventListener('click', ev => {
  const m = (ev.target as HTMLElement).closest('button')?.dataset.mode as Mode | undefined;
  if (m) { setMode(m); redraw(); }
});

// drawing: map
const GAUGE_COLORS = ['#e8590c', '#0ca678', '#7048e8', '#d6336c', '#1098ad', '#f59f00'];
const gridCanvas = document.createElement('canvas');

/**
 * Paints the water layer over a terrain image; returns the layer's range. The water lives on the model grid `g`
 * (possibly coarser than the terrain): its surface is interpolated from the wet model cells and cut by the drawn
 * terrain z (W x H), so shorelines follow the detailed ground, not the model cells.
 */
function paintWater(b: Base, g: Grid, h: Float32Array | null, mx: Float32Array | null,
                    vel: { u: Float32Array; v: Float32Array } | null, m: Mode, z: Float32Array, zw: number, zh: number) {
  const field = m === 'max' ? mx : h;
  const { gw, gh, zc } = g;
  if (!field || field.length !== gw * gh || (m === 'speed' && !vel)) return { lo: 0, hi: 1 };
  const N = field.length, wetTol = 0.01, val = new Float32Array(N);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < N; i++) {
    if (!(field[i] > wetTol)) continue;
    const v = m === 'speed' ? Math.hypot(vel!.u[i], vel!.v[i]) : m === 'wse' ? zc[i] + field[i] : field[i];
    val[i] = v; if (v < lo) lo = v; if (v > hi) hi = v;
  }
  if (!(hi > lo)) { lo = m === 'wse' ? lo - 1 : 0; hi = m === 'wse' ? lo + 2 : Math.max(0.1, hi); }
  if (m !== 'wse') lo = 0;
  if (m === 'depth' || m === 'max') hi = Math.max(hi, 2);            // shallow water stays light
  const stops = LAYER[m].stops, { rgb, shade, up, w, h: ph } = b, sqrtScale = m === 'depth' || m === 'max';
  const k = up * g.f, cx = Math.max(0, gw - 2), cy = Math.max(0, gh - 2), sx = gw > 1 ? 1 : 0, sy = gh > 1 ? gw : 0;
  for (let py = 0; py < ph; py++) {
    const fy = Math.min(gh - 1, Math.max(0, (py + 0.5) / k - 0.5)), r0 = Math.min(cy, Math.floor(fy)), ty = fy - r0;
    const zr = Math.min(zh - 1, Math.floor(py / up));
    for (let px = 0; px < w; px++) {
      const fx = Math.min(gw - 1, Math.max(0, (px + 0.5) / k - 0.5)), c0 = Math.min(cx, Math.floor(fx)), tx = fx - c0;
      const i = r0 * gw + c0, w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
      // water surface from the wet corners only
      let s = 0, sv = 0, ws = 0;
      if (field[i] > wetTol) { s += (zc[i] + field[i]) * w00; sv += val[i] * w00; ws += w00; }
      if (field[i + sx] > wetTol) { s += (zc[i + sx] + field[i + sx]) * w10; sv += val[i + sx] * w10; ws += w10; }
      if (field[i + sy] > wetTol) { s += (zc[i + sy] + field[i + sy]) * w01; sv += val[i + sy] * w01; ws += w01; }
      if (field[i + sy + sx] > wetTol) { s += (zc[i + sy + sx] + field[i + sy + sx]) * w11; sv += val[i + sy + sx] * w11; ws += w11; }
      if (ws < 0.2) continue;
      const ground = b.exact || up === 1 ? z[zr * zw + Math.min(zw - 1, Math.floor(px / up))] : bilinear(z, zw, zh, up, px, py);
      const d = s / ws - ground;
      if (!(d > wetTol)) continue;
      const v = sv / ws;
      const tt = (v - lo) / (hi - lo), [R, G, B] = ramp(stops, sqrtScale ? Math.sqrt(Math.max(0, tt)) : tt);
      const o = py * w + px, a = Math.min(0.92, 0.55 + 0.37 * Math.sqrt(Math.min(1, d / 0.4))), kk = 0.9 + 0.12 * Math.min(1, shade[o]);
      rgb[4 * o] = rgb[4 * o] * (1 - a) + a * R * kk; rgb[4 * o + 1] = rgb[4 * o + 1] * (1 - a) + a * G * kk; rgb[4 * o + 2] = rgb[4 * o + 2] * (1 - a) + a * B * kk;
    }
  }
  return { lo, hi };
}

function drawMap() {
  if (!base || !terrain) return;
  const img: Base = { ...base, rgb: new Uint8ClampedArray(base.rgb) };
  const range = paintWater(img, grid ?? identity(), state?.h ?? null, maxDepth, state, mode, terrain, W, H);
  gridCanvas.width = img.w; gridCanvas.height = img.h;
  gridCanvas.getContext('2d')!.putImageData(new ImageData(img.rgb, img.w, img.h), 0, 0);

  const dpr = window.devicePixelRatio || 1, { cssW, cssH } = mapSize();
  ui.map.width = Math.round(cssW * dpr); ui.map.height = Math.round(cssH * dpr);
  ui.map.style.width = `${cssW}px`; ui.map.style.height = `${cssH}px`;
  const ctx = ui.map.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(gridCanvas, 0, 0, cssW, cssH);
  const sx = cssW / W, sy = cssH / H;
  const line = (x0: number, y0: number, x1: number, y1: number, col: string, wd: number) => {
    ctx.lineCap = 'butt'; ctx.strokeStyle = col; ctx.lineWidth = wd; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  };

  // structures (the dam, until the run starts)
  if (!sim || sim.t === 0) for (const f of current.c?.features ?? []) {
    const [x0, y0] = [(f.from[0] + 0.5) * sx, (f.from[1] + 0.5) * sy], [x1, y1] = [(f.to[0] + 0.5) * sx, (f.to[1] + 0.5) * sy];
    line(x0, y0, x1, y1, '#ffffff', 6); line(x0, y0, x1, y1, '#1f2937', 3.5);
    label(ctx, 'dam, removed at t = 0', (x0 + x1) / 2, Math.min(y0, y1) - 11, 'center');
  }
  // inflows
  for (const f of current.c?.inflows ?? []) {
    if (f.kind === 'river') {
      const [x0, y0] = [(f.from[0] + 0.5) * sx, (f.from[1] + 0.5) * sy], [x1, y1] = [(f.to[0] + 0.5) * sx, (f.to[1] + 0.5) * sy];
      line(x0, y0, x1, y1, '#ffffff', 5); line(x0, y0, x1, y1, '#1d4ed8', 3);
      const vertical = Math.abs(y1 - y0) > Math.abs(x1 - x0);
      label(ctx, 'inflow', vertical ? Math.max(x0, x1) + 8 : (x0 + x1) / 2, vertical ? (y0 + y1) / 2 : Math.max(y0, y1) + 12, vertical ? 'left' : 'center');
    } else {
      const x = (f.cell[0] + 0.5) * sx, y = (f.cell[1] + 0.5) * sy;
      ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(x, y, 5.5, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = '#1d4ed8'; ctx.beginPath(); ctx.arc(x, y, 3.5, 0, 2 * Math.PI); ctx.fill();
      label(ctx, 'spring', x + 9, y, 'left');
    }
  }
  // gauges
  gauges.forEach((g, k) => {
    const x = (g.col + 0.5) * sx, y = (g.row + 0.5) * sy;
    ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(x, y, 5.5, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = GAUGE_COLORS[k % GAUGE_COLORS.length]; ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI); ctx.fill();
    label(ctx, String(k + 1), x + 9, y, 'left');
  });
  // scale bar
  const metres = niceStep(W * dx * 0.18, 1), px = metres / dx * sx, bx = cssW - px - 16, by = cssH - 14;
  line(bx, by, bx + px, by, 'rgba(255,255,255,.9)', 5); line(bx, by, bx + px, by, '#111827', 2);
  label(ctx, metres >= 1000 ? `${metres / 1000} km` : `${metres} m`, bx + px / 2, by - 10, 'center');

  // legend and clock
  const L = LAYER[mode];
  ui.legendTitle.textContent = `${L.title} (${L.unit})`;
  ui.legendBar.style.background = rampCss(L.stops);
  const mid = mode === 'depth' || mode === 'max' ? range.lo + (range.hi - range.lo) * 0.25 : (range.lo + range.hi) / 2;
  const f = (v: number) => (mode === 'wse' ? v.toFixed(1) : v < 10 ? v.toFixed(2) : v.toFixed(1));
  ui.legendTicks.innerHTML = `<span>${f(range.lo)}</span><span>${f(mid)}</span><span>${f(range.hi)}</span>`;
  ui.badgeT.textContent = sim ? fmtClock(sim.t) : '0:00:00';
}

/** The map's size on screen: the grid fitted inside the map area (by width alone when the page scrolls, on narrow screens). */
function mapSize() {
  const aw = ui.wrap.clientWidth, ah = window.innerWidth <= 1000 ? Infinity : ui.wrap.clientHeight;
  const k = Math.min(aw / W, ah / (H * aspect));
  return { cssW: Math.max(1, Math.floor(W * k)), cssH: Math.max(1, Math.floor(H * aspect * k)) };
}

/** Map text with a light halo, kept inside the map. */
function label(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, align: CanvasTextAlign) {
  ctx.font = '600 11.5px system-ui, sans-serif'; ctx.textAlign = align; ctx.textBaseline = 'middle';
  const w = ctx.measureText(text).width, dpr = window.devicePixelRatio || 1, cw = ctx.canvas.width / dpr, ch = ctx.canvas.height / dpr;
  const left = align === 'left' ? x : align === 'center' ? x - w / 2 : x - w;
  x += Math.min(0, cw - 6 - (left + w)) + Math.max(0, 6 - left); y = Math.min(ch - 9, Math.max(9, y));
  ctx.lineJoin = 'round'; ctx.lineWidth = 3.5; ctx.strokeStyle = 'rgba(255,255,255,.92)'; ctx.strokeText(text, x, y);
  ctx.fillStyle = '#111827'; ctx.fillText(text, x, y);
}
function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

// drawing: charts
type Series = { pts: [number, number][]; color: string; dash?: number[]; fill?: boolean; label: string };
const charts = new Map<HTMLCanvasElement, { series: Series[]; unit: string; hover: number | null }>();

function plot(cv: HTMLCanvasElement, series: Series[], unit: string, empty: string) {
  const prev = charts.get(cv);
  charts.set(cv, { series, unit, hover: prev?.hover ?? null });
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const ctx = cv.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  ctx.font = '11.5px system-ui, sans-serif';
  const muted = css('--muted'), line = css('--line'), ink = css('--ink');
  if (!series.some(s => s.pts.length > 1)) {
    ctx.fillStyle = muted; ctx.textAlign = 'center'; ctx.fillText(empty, w / 2, h / 2); return;
  }
  let t1 = 0, y1 = 0;
  for (const s of series) for (const [t, y] of s.pts) { t1 = Math.max(t1, t); y1 = Math.max(y1, y); }
  t1 = Math.max(t1, duration || 0, 1e-6);
  const ys = niceStep(y1 || 1, 4); y1 = Math.max(ys, Math.ceil((y1 * 1.05) / ys) * ys);
  const tUnit = t1 > 7200 ? 3600 : t1 > 180 ? 60 : 1, tLabel = tUnit === 3600 ? 'h' : tUnit === 60 ? 'min' : 's';
  const ts = niceStep(t1 / tUnit, 6) * tUnit;
  const L = 48, R = 12, T = 10, B = 26, X = (t: number) => L + t / t1 * (w - L - R), Y = (y: number) => h - B - y / y1 * (h - T - B);
  ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.fillStyle = muted;
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let y = 0; y <= y1 + 1e-9; y += ys) {
    ctx.beginPath(); ctx.moveTo(L, Math.round(Y(y)) + 0.5); ctx.lineTo(w - R, Math.round(Y(y)) + 0.5); ctx.stroke();
    ctx.fillText(`${+y.toPrecision(3)}`, L - 8, Y(y));
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (let t = 0; t <= t1 + 1e-9; t += ts) ctx.fillText(`${+(t / tUnit).toPrecision(3)}`, X(t), h - B + 7);
  ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText(unit, 4, 0);
  ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillText(tLabel, w - R, h - 1);
  for (const s of series) {
    if (s.pts.length < 2) continue;
    if (s.fill) {
      const g = ctx.createLinearGradient(0, T, 0, h - B);
      g.addColorStop(0, s.color + '30'); g.addColorStop(1, s.color + '00');
      ctx.fillStyle = g; ctx.beginPath(); ctx.moveTo(X(s.pts[0][0]), Y(0));
      for (const [t, y] of s.pts) ctx.lineTo(X(t), Y(y));
      ctx.lineTo(X(s.pts[s.pts.length - 1][0]), Y(0)); ctx.closePath(); ctx.fill();
    }
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.75; ctx.lineJoin = 'round'; ctx.setLineDash(s.dash ?? []);
    ctx.beginPath(); s.pts.forEach(([t, y], j) => (j ? ctx.lineTo(X(t), Y(y)) : ctx.moveTo(X(t), Y(y)))); ctx.stroke();
  }
  ctx.setLineDash([]);
  // hover readout
  const hv = charts.get(cv)!.hover;
  if (hv !== null && hv >= L && hv <= w - R) {
    const t = (hv - L) / (w - L - R) * t1;
    ctx.strokeStyle = muted; ctx.globalAlpha = 0.6; ctx.beginPath(); ctx.moveTo(hv + 0.5, T); ctx.lineTo(hv + 0.5, h - B); ctx.stroke(); ctx.globalAlpha = 1;
    const rows: [string, string, number][] = [];
    for (const s of series) {
      if (!s.pts.length) continue;
      let best = s.pts[0]; for (const p of s.pts) if (Math.abs(p[0] - t) < Math.abs(best[0] - t)) best = p;
      ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(X(best[0]), Y(best[1]), 3.5, 0, 2 * Math.PI); ctx.fill();
      rows.push([s.label, `${best[1].toPrecision(3)} ${unit}`, rows.length]);
    }
    const bw = 170, bh = 20 + 16 * rows.length, bx = hv + 12 + bw > w ? hv - bw - 12 : hv + 12;
    ctx.fillStyle = css('--panel'); ctx.strokeStyle = css('--line-2'); roundRect(ctx, bx + 0.5, T + 4.5, bw, bh, 3); ctx.fill(); ctx.stroke();
    ctx.fillStyle = ink; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.font = '600 11.5px system-ui, sans-serif';
    ctx.fillText(fmtT(t), bx + 9, T + 10); ctx.font = '11.5px system-ui, sans-serif';
    rows.forEach(([lab, val], k) => {
      ctx.fillStyle = series[k]?.color ?? ink; ctx.fillRect(bx + 9, T + 31 + 16 * k, 8, 3);
      ctx.fillStyle = ink; ctx.fillText(lab.length > 16 ? lab.slice(0, 15) + '…' : lab, bx + 22, T + 26 + 16 * k);
      ctx.textAlign = 'right'; ctx.fillText(val, bx + bw - 9, T + 26 + 16 * k); ctx.textAlign = 'left';
    });
  }
}
for (const cv of [ui.chartG, ui.chartF]) {
  cv.addEventListener('mousemove', ev => { const c = charts.get(cv); if (!c) return; c.hover = ev.offsetX; plot(cv, c.series, c.unit, ''); });
  cv.addEventListener('mouseleave', () => { const c = charts.get(cv); if (!c) return; c.hover = null; plot(cv, c.series, c.unit, ''); });
}

function keys(el: HTMLElement, items: { label: string; color: string; dash?: boolean }[]) {
  el.replaceChildren(...items.map(it => {
    const s = document.createElement('span'), i = document.createElement('i');
    i.style.background = it.dash ? `repeating-linear-gradient(90deg, ${it.color} 0 4px, transparent 4px 7px)` : it.color;
    s.append(i, it.label); return s;
  }));
}

function drawGauges() {
  const series = gauges.map((g, k) => ({ pts: g.series, color: GAUGE_COLORS[k % GAUGE_COLORS.length], fill: true, label: `${k + 1}. ${g.label}` }));
  plot(ui.chartG, series, 'm', gauges.length ? 'Gauge depths appear here while the model runs' : 'Click the map to place a gauge');
  keys(ui.keysG, series.map(s => ({ label: s.label, color: s.color })));
}

function drawFlow(knownInflow: boolean) {
  const accent = css('--accent'), muted = css('--muted');
  if (knownInflow) {
    ui.chartFTitle.textContent = 'Flow'; ui.chartFSub.textContent = 'Water entering, and leaving through the edges (from the water balance)';
    const s = [{ pts: flow.map(f => [f.t, f.inflow] as [number, number]), color: muted, dash: [5, 4], label: 'inflow' },
               { pts: flow.slice(1).map(f => [f.t, f.outflow] as [number, number]), color: accent, fill: true, label: 'outflow' }];
    plot(ui.chartF, s, 'm³/s', 'Inflow and outflow appear here while the model runs');
    keys(ui.keysF, [{ label: 'inflow', color: muted, dash: true }, { label: 'outflow', color: accent }]);
  } else {
    ui.chartFTitle.textContent = 'Water in the model'; ui.chartFSub.textContent = 'Stored volume';
    plot(ui.chartF, [{ pts: flow.map(f => [f.t, f.volume] as [number, number]), color: accent, fill: true, label: 'volume' }], 'm³', 'The stored volume appears here while the model runs');
    keys(ui.keysF, [{ label: 'volume', color: accent }]);
  }
}

function redraw(knownInflow = !!current.c?.inflow) { drawMap(); drawGauges(); drawFlow(knownInflow); }

let lastW = 0;
window.addEventListener('resize', () => {
  const cw = terrain ? mapSize().cssW : 0;
  if (current.c && terrain && Math.abs(cw - lastW) > 80) {
    lastW = cw;
    const up = upFor(cw);
    if (!base || up !== base.up) base = renderTerrain(terrain, W, H, dx, mask, current.c.style ?? 'natural', current.c.cover, up);
  }
  redraw();
});
(async () => {
  const gpu = (navigator as any).gpu;
  const adapter = gpu ? await gpu.requestAdapter().catch(() => null) : null;
  if (adapter) {
    ui.gpuPill.classList.add('ok');
    const info = (adapter as any).info ?? {};
    ui.gpuText.textContent = `WebGPU: ${info.description || info.vendor || 'ready'}`;
  } else {
    ui.gpuPill.classList.add('bad'); ui.gpuText.textContent = 'No WebGPU in this browser (use a recent Chrome or Edge)';
    log('This browser has no WebGPU (use a recent Chrome or Edge).', 'warn');
  }
})();
log('Pick a scenario on the left, or drop a GeoTIFF terrain.');
redraw();

// For the browser console: playground.sim is the Simulation of the last run.
(window as any).playground = { get sim() { return sim; }, get maxDepth() { return maxDepth; }, get flow() { return flow; }, get state() { return state; }, get gauges() { return gauges; }, timing };
