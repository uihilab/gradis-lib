/**
 * Terrain preparation: no-data masking, depression filling (priority flood) and the grid spacing.
 *
 * The fill is the priority-flood of Barnes et al. (2014), 4-connected, from the grid edges inward, on typed arrays
 * (a binary heap of Float32 elevations and Int32 cell indices), so it runs in O(N log N) with ~12 bytes per cell of
 * working memory. Mode 'full' fills every depression to its spill level; the default leaves the terrain as it is.
 */
import type { GeoRaster } from './geotiff.js';

export interface PreparedDEM {
  /** Terrain the solver runs on [m] (row 0 north); excluded cells hold 0. */
  terrain: Float32Array;
  /** 1 = excluded (no data). */
  mask: Uint8Array;
  width: number;
  height: number;
  /** Equal-area cell size sqrt(dx * dy) [m]. */
  dx: number;
  /** dy / dx. */
  cellAspect: number;
  /** Cells raised by the fill and the volume added [m3]. */
  filled: { cells: number; volume: number };
  /** Pixel-edge box [west, south, east, north] in the raster's coordinates, when georeferenced. */
  bbox: [number, number, number, number] | null;
}

export interface PrepareOptions {
  /** 'full' fills every depression to its spill level; false (default) leaves the terrain unchanged. */
  fill?: 'full' | false;
  /** Value marking no data (besides NaN); default: the raster's own. */
  noData?: number | null;
  /** Cell size [m] when the arrays carry no georeferencing. */
  dx?: number;
  dy?: number;
}

/** Cell size [m] of a raster: from degrees at the raster's mid latitude when geographic, else its own units. */
export function cellSize(r: Pick<GeoRaster, 'pixelSize' | 'bbox' | 'geographic'>): { dx: number; dy: number } {
  const [px, py] = r.pixelSize;
  if (!r.geographic && px >= 0.1) return { dx: px, dy: py };
  const lat = ((r.bbox[1] + r.bbox[3]) / 2) * Math.PI / 180;
  const mLat = 111132.92 - 559.82 * Math.cos(2 * lat) + 1.175 * Math.cos(4 * lat);
  const mLon = 111412.84 * Math.cos(lat) - 93.5 * Math.cos(3 * lat);
  return { dx: px * mLon, dy: py * mLat };
}

/** Prepares a raster read with readGeoTIFF (or any elevation grid with its cell size). */
export function prepareDEM(input: GeoRaster | { data: Float32Array; width: number; height: number }, opts: PrepareOptions = {}): PreparedDEM {
  const { data, width: W, height: H } = input;
  const N = W * H;
  if (data.length !== N) throw new Error(`elevation has ${data.length} values, expected ${N}`);
  let dx = opts.dx, dy = opts.dy ?? opts.dx;
  if ('pixelSize' in input && !(dx! > 0)) ({ dx, dy } = cellSize(input));
  if (!(dx! > 0) || !(dy! > 0)) throw new Error('cell size unknown: pass dx (and dy) for arrays without georeferencing');
  const nd = opts.noData !== undefined ? opts.noData : ('noData' in input ? input.noData : null);

  const mask = new Uint8Array(N), z = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const v = data[i];
    if (!Number.isFinite(v) || (nd !== null && Math.abs(v - nd) < 1e-4) || v < -10000 || v > 9000) { mask[i] = 1; continue; }
    z[i] = v;
  }
  const size = Math.sqrt(dx! * dy!);
  const filled = { cells: 0, volume: 0 };
  if (opts.fill === 'full') priorityFlood(z, mask, W, H, filled, dx! * dy!);
  return { terrain: z, mask, width: W, height: H, dx: size, cellAspect: dy! / dx!, filled, bbox: 'bbox' in input ? input.bbox : null };
}

function priorityFlood(z: Float32Array, mask: Uint8Array, W: number, H: number,
                       stats: { cells: number; volume: number }, area: number) {
  const N = W * H, EPS = 1e-4;
  const key = new Float32Array(N), idx = new Int32Array(N);
  let size = 0;
  const push = (e: number, i: number) => {
    let k = size++;
    key[k] = e; idx[k] = i;
    while (k > 0) {
      const p = (k - 1) >> 1;
      if (key[p] <= key[k]) break;
      const te = key[p]; key[p] = key[k]; key[k] = te;
      const ti = idx[p]; idx[p] = idx[k]; idx[k] = ti;
      k = p;
    }
  };
  const popInto = (o: { e: number; i: number }) => {
    o.e = key[0]; o.i = idx[0];
    size--;
    if (size > 0) {
      key[0] = key[size]; idx[0] = idx[size];
      let k = 0;
      for (;;) {
        let s = k; const l = 2 * k + 1, r = l + 1;
        if (l < size && key[l] < key[s]) s = l;
        if (r < size && key[r] < key[s]) s = r;
        if (s === k) break;
        const te = key[k]; key[k] = key[s]; key[s] = te;
        const ti = idx[k]; idx[k] = idx[s]; idx[s] = ti;
        k = s;
      }
    }
  };
  const done = new Uint8Array(N);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if ((x === 0 || y === 0 || x === W - 1 || y === H - 1) && !mask[i]) { done[i] = 1; push(z[i], i); }
  }
  // cells next to no-data drain there too (excluded cells are open sinks)
  for (let i = 0; i < N; i++) {
    if (!mask[i] || done[i]) continue;
    const x = i % W, y = (i / W) | 0;
    for (const j of [x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1, y > 0 ? i - W : -1, y < H - 1 ? i + W : -1])
      if (j >= 0 && !mask[j] && !done[j]) { done[j] = 1; push(z[j], j); }
  }
  const cur = { e: 0, i: 0 };
  while (size > 0) {
    popInto(cur);
    const x = cur.i % W, y = (cur.i / W) | 0;
    for (let d = 0; d < 4; d++) {
      const nx = d === 0 ? x - 1 : d === 1 ? x + 1 : x, ny = d === 2 ? y - 1 : d === 3 ? y + 1 : y;
      if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
      const j = ny * W + nx;
      if (done[j] || mask[j]) continue;
      const v = Math.max(z[j], cur.e + EPS);
      if (v > z[j]) { stats.cells++; stats.volume += (v - z[j]) * area; z[j] = v; }
      done[j] = 1; push(v, j);
    }
  }
}
