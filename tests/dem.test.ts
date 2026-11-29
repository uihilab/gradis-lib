import { describe, it, expect } from 'vitest';
import { readGeoTIFF, prepareDEM, isSolverName, SOLVER_NAMES } from '../src/index';

// Minimal GeoTIFF writer for the tests: Float32, stripped or tiled, optionally Deflate (+ horizontal predictor on u16).
// float predictor (TIFF tech note 3): byte planes most significant first, then byte differences across the row
function floatPredict(b: Uint8Array, rows: number, cols: number) {
  const rowLen = cols * 4, out = new Uint8Array(b.length);
  for (let r = 0; r < rows; r++) {
    const row = b.subarray(r * rowLen, (r + 1) * rowLen), o = out.subarray(r * rowLen, (r + 1) * rowLen);
    for (let c = 0; c < cols; c++) for (let k = 0; k < 4; k++) o[(3 - k) * cols + c] = row[c * 4 + k];
    for (let i = rowLen - 1; i > 0; i--) o[i] = (o[i] - o[i - 1]) & 0xff;
  }
  return out;
}

async function makeTiff(o: { W: number; H: number; data: Float32Array; tile?: number; deflate?: boolean; predictor3?: boolean; bbox: [number, number, number, number]; noData?: string; geographic?: boolean }) {
  const { W, H, data } = o, tw = o.tile ?? W, th = o.tile ?? 1;
  const blocks: Uint8Array[] = [];
  const across = Math.ceil(W / tw), down = Math.ceil(H / th);
  for (let by = 0; by < down; by++) for (let bx = 0; bx < across; bx++) {
    const b = new Float32Array(tw * th);
    for (let r = 0; r < th; r++) for (let c = 0; c < tw; c++) {
      const x = bx * tw + c, y = by * th + r;
      b[r * tw + c] = x < W && y < H ? data[y * W + x] : 0;
    }
    let bytes = new Uint8Array(b.buffer);
    if (o.predictor3) bytes = floatPredict(bytes, th, tw);
    if (o.deflate) bytes = new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer());
    blocks.push(bytes);
  }
  const sx = (o.bbox[2] - o.bbox[0]) / W, sy = (o.bbox[3] - o.bbox[1]) / H;
  const tags: [number, number, number[] | string][] = [
    [256, 4, [W]], [257, 4, [H]], [258, 3, [32]], [259, 3, [o.deflate ? 8 : 1]], [277, 3, [1]], [339, 3, [3]],
    [33550, 12, [sx, sy, 0]], [33922, 12, [0, 0, 0, o.bbox[0], o.bbox[3], 0]],
    [34735, 3, [1, 1, 0, 1, 1024, 0, 1, o.geographic ? 2 : 1]],
  ];
  if (o.tile) tags.push([322, 4, [tw]], [323, 4, [th]], [324, 4, blocks.map(() => 0)], [325, 4, blocks.map(b => b.length)]);
  else tags.push([273, 4, blocks.map(() => 0)], [278, 4, [1]], [279, 4, blocks.map(b => b.length)]);
  if (o.noData) tags.push([42113, 2, o.noData]);
  if (o.predictor3) tags.push([317, 3, [3]]);
  tags.sort((a, b) => a[0] - b[0]);
  const size = (t: number) => (t === 12 ? 8 : t === 4 ? 4 : t === 3 ? 2 : 1);
  const count = (v: number[] | string) => (typeof v === 'string' ? v.length + 1 : v.length);
  let extra = 0; for (const [, t, v] of tags) if (size(t) * count(v) > 4) extra += size(t) * count(v);
  const ifdLen = 2 + 12 * tags.length + 4, dataStart = 8 + ifdLen + extra;
  const total = dataStart + blocks.reduce((s, b) => s + b.length, 0);
  const buf = new ArrayBuffer(total), dv = new DataView(buf), u8 = new Uint8Array(buf);
  dv.setUint16(0, 0x4949); dv.setUint16(2, 42, true); dv.setUint32(4, 8, true);
  let off = dataStart; const blockOff: number[] = [];
  for (const b of blocks) { blockOff.push(off); u8.set(b, off); off += b.length; }
  for (const t of tags) if (t[0] === 273 || t[0] === 324) t[2] = blockOff;
  dv.setUint16(8, tags.length, true);
  let ext = 8 + ifdLen;
  tags.forEach(([tag, type, v], k) => {
    const e = 10 + 12 * k, n = count(v), bytes = size(type) * n;
    dv.setUint16(e, tag, true); dv.setUint16(e + 2, type, true); dv.setUint32(e + 4, n, true);
    const at = bytes <= 4 ? e + 8 : ext;
    if (bytes > 4) { dv.setUint32(e + 8, ext, true); ext += bytes; }
    if (typeof v === 'string') { for (let j = 0; j < v.length; j++) u8[at + j] = v.charCodeAt(j); u8[at + v.length] = 0; }
    else v.forEach((x, j) => type === 12 ? dv.setFloat64(at + 8 * j, x, true) : type === 4 ? dv.setUint32(at + 4 * j, x, true) : dv.setUint16(at + 2 * j, x, true));
  });
  return u8;
}

const ramp = (W: number, H: number) => Float32Array.from({ length: W * H }, (_, i) => 100 + (i % W) * 0.5 + Math.floor(i / W) * 0.25);

describe('readGeoTIFF', () => {
  it('reads stripped, tiled, Deflate and float-predictor rasters identically, with the georeferencing', async () => {
    const W = 37, H = 23, data = ramp(W, H), bbox: [number, number, number, number] = [500000, 4100000, 500370, 4100230];
    for (const opts of [{}, { tile: 16 }, { deflate: true }, { tile: 16, deflate: true }, { deflate: true, predictor3: true },
                        { tile: 16, deflate: true, predictor3: true }]) {
      const r = await readGeoTIFF(await makeTiff({ W, H, data, bbox, noData: '-9999', ...opts }));
      expect(r.width).toBe(W); expect(r.height).toBe(H);
      expect(Array.from(r.data), JSON.stringify(opts)).toEqual(Array.from(data));
      expect(r.bbox).toEqual(bbox);
      expect(r.pixelSize[0]).toBeCloseTo(10); expect(r.noData).toBe(-9999); expect(r.geographic).toBe(false);
    }
  });
});

describe('prepareDEM', () => {
  it('fills a pit (full mode) and leaves a slope untouched', () => {
    const W = 9, H = 9, z = Float32Array.from({ length: W * H }, (_, i) => 10 + (i % W) * 0.1);
    z[4 * W + 4] = 5;                                     // a 5 m pit
    const full = prepareDEM({ data: z, width: W, height: H }, { dx: 10, fill: 'full' });
    expect(full.terrain[4 * W + 4]).toBeGreaterThan(10);
    expect(full.filled.cells).toBe(1);
    const none = prepareDEM({ data: z, width: W, height: H }, { dx: 10 });          // default: unchanged
    expect(none.terrain[4 * W + 4]).toBe(5);
  });

  it('masks no-data and computes geographic cell sizes', async () => {
    const W = 10, H = 10, data = ramp(W, H); data[0] = -9999;
    const r = await readGeoTIFF(await makeTiff({ W, H, data, bbox: [-90.1, 29.9, -90.0, 30.0], noData: '-9999', geographic: true }));
    const p = prepareDEM(r);
    expect(p.mask[0]).toBe(1); expect(p.mask[1]).toBe(0);
    expect(p.dx).toBeGreaterThan(900); expect(p.dx).toBeLessThan(1150);   // 0.01 deg at 30 N
    expect(p.cellAspect).toBeGreaterThan(1.1);                            // degrees of longitude are shorter
  });

  it('handles a large grid', () => {
    const W = 2000, H = 2000, z = Float32Array.from({ length: W * H }, (_, i) => Math.sin(i * 0.001) * 3 + (i % W) * 0.01);
    const t0 = Date.now(), p = prepareDEM({ data: z, width: W, height: H }, { dx: 5, fill: 'full' });
    expect(p.terrain.length).toBe(W * H);
    expect(Date.now() - t0).toBeLessThan(20000);
  });
});

describe('solvers', () => {
  it('lists the seven solvers', () => {
    expect(SOLVER_NAMES).toHaveLength(7);
    expect(isSolverName('fluxcell')).toBe(true);
    expect(isSolverName('lax-friedrichs.wgsl')).toBe(false);
  });
});
