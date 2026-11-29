/**
 * GeoTIFF reading for single-band elevation rasters: stripped or tiled, uncompressed, Deflate or LZW, with or
 * without a horizontal / floating-point predictor; 32/64-bit float or 8/16/32-bit integer samples; little or big
 * endian (classic TIFF). Returns the samples as Float32Array (row 0 north) and the georeferencing (ModelTiepoint +
 * ModelPixelScale, PixelIsArea / PixelIsPoint as GDAL reports it, GDAL_NODATA).
 *
 * Deflate uses the platform's DecompressionStream (browsers, Node >= 18).
 */

export interface GeoRaster {
  data: Float32Array;
  width: number;
  height: number;
  /** Pixel-edge box in the raster's own coordinates: [west, south, east, north]. */
  bbox: [number, number, number, number];
  /** Pixel size [x, y] in the raster's units (positive). */
  pixelSize: [number, number];
  noData: number | null;
  /** EPSG code of the model CRS when the GeoKeys give one (4326 = geographic WGS84). */
  epsg: number | null;
  /** True when the CRS is geographic (degrees). */
  geographic: boolean;
}

const T = { width: 256, height: 257, bps: 258, compression: 259, predictor: 317, stripOffsets: 273, rowsPerStrip: 278,
  stripBytes: 279, tileWidth: 322, tileLength: 323, tileOffsets: 324, tileBytes: 325, sampleFormat: 339, spp: 277,
  planar: 284, pixelScale: 33550, tiepoint: 33922, geoKeys: 34735, noData: 42113 } as const;

export async function readGeoTIFF(input: ArrayBuffer | Uint8Array): Promise<GeoRaster> {
  const buf = input instanceof Uint8Array ? input.buffer.slice(input.byteOffset, input.byteOffset + input.byteLength) as ArrayBuffer : input;
  const dv = new DataView(buf);
  const le = dv.getUint16(0) === 0x4949;
  if (!le && dv.getUint16(0) !== 0x4d4d) throw new Error('not a TIFF file');
  const magic = dv.getUint16(2, le);
  if (magic === 43) throw new Error('BigTIFF is not supported; convert with gdal_translate -co BIGTIFF=NO');
  if (magic !== 42) throw new Error('not a TIFF file');

  const typeSize: Record<number, number> = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8 };
  const tags = new Map<number, number[] | string>();
  const ifd = dv.getUint32(4, le), n = dv.getUint16(ifd, le);
  for (let k = 0; k < n; k++) {
    const e = ifd + 2 + 12 * k, tag = dv.getUint16(e, le), type = dv.getUint16(e + 2, le), count = dv.getUint32(e + 4, le);
    const size = (typeSize[type] ?? 1) * count, off = size <= 4 ? e + 8 : dv.getUint32(e + 8, le);
    if (type === 2) { let s = ''; for (let j = 0; j < count; j++) { const c = dv.getUint8(off + j); if (c) s += String.fromCharCode(c); } tags.set(tag, s); continue; }
    const vals: number[] = [];
    for (let j = 0; j < count; j++) {
      const o = off + j * (typeSize[type] ?? 1);
      vals.push(type === 3 ? dv.getUint16(o, le) : type === 4 ? dv.getUint32(o, le) : type === 12 ? dv.getFloat64(o, le)
        : type === 11 ? dv.getFloat32(o, le) : type === 8 ? dv.getInt16(o, le) : type === 9 ? dv.getInt32(o, le)
        : type === 16 ? Number(dv.getBigUint64(o, le)) : dv.getUint8(o));
    }
    tags.set(tag, vals);
  }
  const num = (t: number, d?: number) => { const v = tags.get(t); return Array.isArray(v) ? v[0] : d; };
  const arr = (t: number) => { const v = tags.get(t); return Array.isArray(v) ? v : null; };

  const W = num(T.width)!, H = num(T.height)!;
  const bps = num(T.bps, 1)!, fmt = num(T.sampleFormat, 1)!, compression = num(T.compression, 1)!, predictor = num(T.predictor, 1)!;
  if ((num(T.spp, 1) ?? 1) !== 1) throw new Error('only single-band rasters are read');
  if (![1, 5, 8, 32946].includes(compression)) throw new Error(`TIFF compression ${compression} is not supported (none, LZW, Deflate are)`);
  const bytesPer = bps / 8;

  const tiled = tags.has(T.tileOffsets);
  const bw = tiled ? num(T.tileWidth)! : W, bh = tiled ? num(T.tileLength)! : Math.min(num(T.rowsPerStrip, H)!, H);
  const offsets = arr(tiled ? T.tileOffsets : T.stripOffsets)!, counts = arr(tiled ? T.tileBytes : T.stripBytes)!;
  const across = Math.ceil(W / bw);
  const out = new Float32Array(W * H);

  for (let b = 0; b < offsets.length; b++) {
    let raw: Uint8Array = new Uint8Array(buf, offsets[b], counts[b]);
    if (compression === 5) raw = lzwDecode(raw);
    else if (compression === 8 || compression === 32946) raw = await inflate(raw);
    const rows = tiled ? bh : Math.min(bh, H - b * bh), cols = bw;
    const block = new Uint8Array(raw);       // own copy: predictors work in place
    if (predictor === 2) undoHorizontal(block, rows, cols, bytesPer, le);
    else if (predictor === 3) undoFloat(block, rows, cols, bytesPer);
    const bdv = new DataView(block.buffer, block.byteOffset, block.byteLength);
    const sampleLE = predictor === 3 ? true : le;          // undoFloat rebuilds little-endian samples
    const x0 = tiled ? (b % across) * bw : 0, y0 = tiled ? Math.floor(b / across) * bh : b * bh;
    for (let r = 0; r < rows; r++) {
      const y = y0 + r; if (y >= H) break;
      for (let c = 0; c < cols; c++) {
        const x = x0 + c; if (x >= W) continue;
        const o = (r * cols + c) * bytesPer;
        if (o + bytesPer > block.length) continue;
        out[y * W + x] = sample(bdv, o, bps, fmt, sampleLE);
      }
    }
  }

  const scale = arr(T.pixelScale), tie = arr(T.tiepoint);
  if (!scale || !tie) throw new Error('no georeferencing (ModelPixelScale / ModelTiepoint)');
  const keys = arr(T.geoKeys) ?? [];
  let point = false, epsg: number | null = null, geographic = false;
  for (let k = 4; k + 3 < keys.length; k += 4) {
    const id = keys[k], val = keys[k + 3];
    if (id === 1025 && val === 2) point = true;                 // GTRasterTypeGeoKey = PixelIsPoint
    if (id === 1024) geographic = val === 2;                     // GTModelTypeGeoKey: 2 = geographic
    if ((id === 2048 || id === 3072) && val !== 32767) epsg = val;
  }
  const [sx, sy] = scale;
  let west = tie[3] - tie[0] * sx, north = tie[4] + tie[1] * sy;
  if (point) { west -= sx / 2; north += sy / 2; }
  const nd = tags.get(T.noData), noData = typeof nd === 'string' && Number.isFinite(parseFloat(nd)) ? parseFloat(nd) : null;
  return { data: out, width: W, height: H, bbox: [west, north - H * sy, west + W * sx, north], pixelSize: [sx, sy], noData,
           epsg, geographic: geographic || epsg === 4326 || epsg === 4269 };
}

function sample(dv: DataView, o: number, bps: number, fmt: number, le: boolean): number {
  if (fmt === 3) return bps === 64 ? dv.getFloat64(o, le) : dv.getFloat32(o, le);
  if (fmt === 2) return bps === 8 ? dv.getInt8(o) : bps === 16 ? dv.getInt16(o, le) : dv.getInt32(o, le);
  return bps === 8 ? dv.getUint8(o) : bps === 16 ? dv.getUint16(o, le) : dv.getUint32(o, le);
}

async function inflate(data: Uint8Array): Promise<Uint8Array> {
  const DS = (globalThis as any).DecompressionStream;
  if (!DS) throw new Error('Deflate needs DecompressionStream (browsers, Node >= 18)');
  const stream = new Blob([data as BlobPart]).stream().pipeThrough(new DS('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function lzwDecode(input: Uint8Array): Uint8Array {
  let out = new Uint8Array(Math.max(1024, input.length * 4)), len = 0;
  const emit = (e: Uint8Array) => {
    if (len + e.length > out.length) { const g = new Uint8Array(Math.max(out.length * 2, len + e.length)); g.set(out); out = g; }
    out.set(e, len); len += e.length;
  };
  let dict: Uint8Array[] = [], bitPos = 0, width = 9, prev: Uint8Array | null = null;
  const reset = () => { dict = []; for (let i = 0; i < 256; i++) dict.push(Uint8Array.of(i)); dict.push(new Uint8Array(0), new Uint8Array(0)); width = 9; prev = null; };
  const read = () => {
    let v = 0;
    for (let k = 0; k < width; k++) {
      const byte = input[(bitPos + k) >> 3];
      if (byte === undefined) return 257;
      v = (v << 1) | ((byte >> (7 - ((bitPos + k) & 7))) & 1);
    }
    bitPos += width; return v;
  };
  reset();
  for (;;) {
    const code = read();
    if (code === 257) break;
    if (code === 256) { reset(); continue; }
    let entry: Uint8Array;
    if (code < dict.length) {
      entry = dict[code];
      if (prev) { const e = new Uint8Array(prev.length + 1); e.set(prev); e[prev.length] = entry[0]; dict.push(e); }
    } else if (prev) {
      entry = new Uint8Array(prev.length + 1); entry.set(prev); entry[prev.length] = prev[0]; dict.push(entry);
    } else break;
    emit(entry);
    prev = entry;
    if (dict.length + 1 >= 1 << width && width < 12) width++;   // early change, as TIFF LZW
  }
  return out.subarray(0, len);
}

function undoHorizontal(b: Uint8Array, rows: number, cols: number, bytes: number, le: boolean) {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  for (let r = 0; r < rows; r++) for (let c = 1; c < cols; c++) {
    const o = (r * cols + c) * bytes, p = o - bytes;
    if (o + bytes > b.length) return;
    if (bytes === 1) b[o] = (b[o] + b[p]) & 0xff;
    else if (bytes === 2) dv.setUint16(o, (dv.getUint16(o, le) + dv.getUint16(p, le)) & 0xffff, le);
    else dv.setUint32(o, (dv.getUint32(o, le) + dv.getUint32(p, le)) >>> 0, le);
  }
}

// Floating-point predictor (TIFF tech note 3): bytes are differenced across the row and split by byte plane,
// most significant first. Rebuilds little-endian samples in place.
function undoFloat(b: Uint8Array, rows: number, cols: number, bytes: number) {
  const rowLen = cols * bytes, tmp = new Uint8Array(rowLen);
  for (let r = 0; r < rows; r++) {
    const row = b.subarray(r * rowLen, (r + 1) * rowLen);
    if (row.length < rowLen) return;
    for (let i = 1; i < rowLen; i++) row[i] = (row[i] + row[i - 1]) & 0xff;
    tmp.set(row);
    for (let c = 0; c < cols; c++) for (let k = 0; k < bytes; k++) row[c * bytes + k] = tmp[(bytes - 1 - k) * cols + c];
  }
}
