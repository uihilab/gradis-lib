// GeoTIFFs written by GDAL (tests/fixtures, from one 300 x 200 float32 grid): the reader must return the same values.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { readGeoTIFF } from '../src/index';

const dir = new URL('./fixtures/', import.meta.url);
const ref = new Float32Array(readFileSync(new URL('ramp_300x200.f32', dir)).buffer.slice(0));

describe('readGeoTIFF on GDAL files', () => {
  for (const name of ['lzw_tiled', 'lzw_tiled_p3', 'lzw_strip_p2', 'deflate_tiled']) {
    it(name, async () => {
      const r = await readGeoTIFF(new Uint8Array(readFileSync(new URL(`${name}.tif`, dir))));
      expect(r.width).toBe(300); expect(r.height).toBe(200);
      expect(r.bbox).toEqual([500000, 4098000, 503000, 4100000]);
      expect(r.noData).toBe(-9999); expect(r.epsg).toBe(26915); expect(r.geographic).toBe(false);
      let bad = 0; for (let i = 0; i < ref.length; i++) if (r.data[i] !== ref[i]) bad++;
      expect(bad).toBe(0);
    });
  }
});
