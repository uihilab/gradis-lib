// src/engine/shaders.ts
var alphaMaxReduceShader = `
// alpha-max-reduce.wgsl: the domain's maximum wave speed alpha = |u| + sqrt(g h) (floored as lax-friedrichs.wgsl
// floors it), for lax-friedrichs.wgsl's CFL step. Two-level reduction: each 16x16 workgroup reduces in shared memory,
// then one atomicMax per workgroup into reduceOut[0] (f32 bits; alpha >= 0, so u32 order is f32 order).
// The caller zeroes reduceOut[0] before each dispatch.

struct ReduceParams {
    width:   f32,
    height:  f32,
    gravity: f32,
    _pad:    f32,
}

@group(0) @binding(0) var<uniform>             params    : ReduceParams;
@group(0) @binding(1) var<storage, read>       water_in  : array<f32>;
@group(0) @binding(2) var<storage, read>       velX      : array<f32>;
@group(0) @binding(3) var<storage, read>       velY      : array<f32>;
@group(0) @binding(4) var<storage, read_write> reduceOut : array<atomic<u32>>;

const ALPHA_FLOOR: f32 = 0.5;
const WG_SIZE: u32 = 256u;

var<workgroup> wgMax: array<f32, WG_SIZE>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32
) {
    let w = u32(params.width);
    let h = u32(params.height);

    var alpha = 0.0;
    if gid.x < w && gid.y < h {
        let idx = gid.y * w + gid.x;
        let depth = max(water_in[idx], 0.0);
        let u = velX[idx];
        let v = velY[idx];
        let speed = sqrt(u * u + v * v);
        // the surface-routing schemes ask for a shorter step through velX's second slot (0 for the others)
        alpha = max(max(speed + sqrt(params.gravity * depth), ALPHA_FLOOR), velX[w * h + idx]);
    }
    wgMax[lidx] = alpha;
    workgroupBarrier();

    var stride: u32 = WG_SIZE / 2u;
    loop {
        if stride == 0u { break; }
        if lidx < stride {
            wgMax[lidx] = max(wgMax[lidx], wgMax[lidx + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    if lidx == 0u {
        atomicMax(&reduceOut[0], bitcast<u32>(wgMax[0]));
    }
}
`;
var diffusiveWaveManningShader = `
// diffusive-wave-manning.wgsl: diffusive wave with Manning friction in the local inertial form (Bates et al. 2010,
// semi-implicit friction after de Almeida et al. 2012). Each face carries a unit discharge q [m2/s], updated from the
// water-surface slope and Manning friction:
//
//     q_new = (q_t - g h_f dt dEta/dx) / (1 + g dt n^2 |q| / h_f^(7/3)),   h_f = max(eta_L, eta_R) - max(z_L, z_R)
//
// with q_t = theta q + (1 - theta) (q_prev + q_next) / 2 averaged with the two faces up- and downstream along the flow
// (de Almeida et al. 2012, theta = 0.7): the small diffusion that stops the checkerboard oscillations of the plain
// scheme on steep, fast flow.
//
// and the depth from the face fluxes, h_new = h + dt/dx (q_in - q_out). Keeping the face discharge (the local
// acceleration term) is what lets an explicit diffusive wave step at the wave CFL limit instead of the diffusion limit
// dt < dx^2 / 4D, which collapses on flat water. The denominator is at least 1, so there is no division by depth.
//
// Mass: each face flux is computed by both cells it separates, from the same inputs, so what one cell loses its
// neighbour gains. A face moves at most a quarter of its donor cell's water per substep (positivity).
// Time step: the CFL step of the reduced wave speed |u| + sqrt(g h) (params.alphaMax), as lax-friedrichs.
//
// Bindings (shared layout): 0 params (dt, dx, width, height, gravity, diffusion, minHeight, -, -, uniform rain
// [m/s], -, max wave speed), 1 terrain [m], 2 depth in, 3 depth out [m], 4/5 velX/velY (cell velocity [m/s]),
// 6 Manning n, 7 cell mask (0 active; 2 excluded: open boundary, kept dry), 8 face slot, 9 face discharges
// [qx | qy | qx | qy], n each: qx[i] is the face east of cell i, qy[i] the face toward row + 1; slot s is read, 1 - s
// written.

struct Params {
    dt:          f32,
    dx:          f32,
    width:       f32,
    height:      f32,
    gravity:     f32,
    diffusion:   f32,
    minHeight:   f32,
    source_x:    f32,
    source_y:    f32,
    source_rate: f32,
    pad0:        f32,
    alphaMax:    f32,
}
struct Slot { s: u32, n: u32, p0: u32, p1: u32 }

@group(0) @binding(0) var<uniform>             params    : Params;
@group(0) @binding(1) var<storage, read>       terrain   : array<f32>;
@group(0) @binding(2) var<storage, read>       water_in  : array<f32>;
@group(0) @binding(3) var<storage, read_write> water_out : array<f32>;
@group(0) @binding(4) var<storage, read_write> velX      : array<f32>;
@group(0) @binding(5) var<storage, read_write> velY      : array<f32>;
@group(0) @binding(6) var<storage, read>       manningMap: array<f32>;
@group(0) @binding(7) var<storage, read>       cellMask  : array<u32>;
@group(0) @binding(8) var<uniform>             slot      : Slot;
@group(0) @binding(9) var<storage, read_write> faceQ     : array<f32>;

const MAX_DEPTH : f32 = 500.0;
const THETA     : f32 = 0.7;
const FR_MAX    : f32 = 1.0;
const MAX_VEL   : f32 = 30.0;

fn stepDt() -> f32 {
    let a = params.alphaMax;
    return select(params.dt, min(params.dt, 0.45 * params.dx / (a + 1e-8)), a > 1e-8);
}
fn nOf(i: u32) -> f32 { let n = manningMap[i]; return select(0.035, n, n > 0.001); }

// Discharge [m2/s] through the face between L and R, positive from L to R. An excluded cell on one side takes the
// other side's bed and no water (open boundary).
fn face(iL: u32, iR: u32, q0: f32, qa: f32, qb: f32, dt: f32) -> f32 {
    let offL = cellMask[iL] == 2u;
    let offR = cellMask[iR] == 2u;
    if offL && offR { return 0.0; }
    var zL = terrain[iL]; var zR = terrain[iR];
    var hL = max(water_in[iL], 0.0); var hR = max(water_in[iR], 0.0);
    if offL { zL = zR; hL = 0.0; }
    if offR { zR = zL; hR = 0.0; }
    let eL = zL + hL;
    let eR = zR + hR;
    let hf = max(eL, eR) - max(zL, zR);
    if hf <= params.minHeight { return 0.0; }
    let nf = 0.5 * (select(nOf(iL), nOf(iR), offL) + select(nOf(iR), nOf(iL), offR));
    let g = params.gravity;
    let hf73 = exp2((7.0 / 3.0) * log2(hf));
    let qt = THETA * q0 + 0.5 * (1.0 - THETA) * (qa + qb);
    let q = (qt - g * hf * dt * (eR - eL) / params.dx) / (1.0 + g * dt * nf * nf * abs(q0) / hf73);
    let donor = select(hR, hL, q > 0.0);
    // Froude limit: without the advection term the scheme over-accelerates rapidly varied flow (a dam release); the
    // face discharge is held at critical flow, |q| <= h_f sqrt(g h_f)
    let cap = min(0.25 * donor * params.dx / dt, FR_MAX * hf * sqrt(g * hf));
    return clamp(q, -cap, cap);
}

// The x face \`d\` faces along from the east face of cell j (column c); the face itself at the grid ends.
fn qx(base: u32, j: u32, c: u32, d: i32) -> f32 {
    let w = u32(params.width);
    if d < 0 { return select(faceQ[base + j], faceQ[base + j - 1u], c > 0u); }
    return select(faceQ[base + j], faceQ[base + j + 1u], c + 2u < w);
}
// The y face \`d\` faces along from the south face of cell j (row r).
fn qy(base: u32, j: u32, r: u32, d: i32) -> f32 {
    let w = u32(params.width); let hgt = u32(params.height);
    if d < 0 { return select(faceQ[base + j], faceQ[base + j - w], r > 0u); }
    return select(faceQ[base + j], faceQ[base + j + w], r + 2u < hgt);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let w = u32(params.width);
    let hgt = u32(params.height);
    if x >= w || y >= hgt { return; }
    let i = y * w + x;
    let n = slot.n;
    let inX = slot.s * 2u * n;
    let inY = inX + n;
    let outX = (1u - slot.s) * 2u * n;
    let outY = outX + n;
    let dt = stepDt();

    // this cell's east and south faces (stored here), and its west and north faces (stored by those neighbours)
    var qE = 0.0; var qS = 0.0; var qW = 0.0; var qN = 0.0;
    if x + 1u < w   { qE = face(i, i + 1u, faceQ[inX + i], qx(inX, i, x, -1), qx(inX, i, x, 1), dt); }
    if y + 1u < hgt { qS = face(i, i + w, faceQ[inY + i], qy(inY, i, y, -1), qy(inY, i, y, 1), dt); }
    if x > 0u       { qW = face(i - 1u, i, faceQ[inX + i - 1u], qx(inX, i - 1u, x - 1u, -1), qx(inX, i - 1u, x - 1u, 1), dt); }
    if y > 0u       { qN = face(i - w, i, faceQ[inY + i - w], qy(inY, i - w, y - 1u, -1), qy(inY, i - w, y - 1u, 1), dt); }
    faceQ[outX + i] = qE;
    faceQ[outY + i] = qS;

    let edge = x == 0u || x == w - 1u || y == 0u || y == hgt - 1u || cellMask[i] == 2u;
    if edge {
        water_out[i] = 0.0; velX[i] = 0.0; velY[i] = 0.0;
        return;
    }
    let H = max(water_in[i], 0.0);
    let newH = min(max(H + dt / params.dx * (qW - qE + qN - qS), 0.0) + params.source_rate * dt, MAX_DEPTH);
    water_out[i] = newH;
    let hv = max(newH, 0.05);
    velX[i] = select(0.0, clamp(0.5 * (qW + qE) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
    velY[i] = select(0.0, clamp(0.5 * (qN + qS) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
}
`;
var diffusiveWaveShader = `
// diffusive-wave.wgsl: diffusive (zero-inertia) wave. Manning discharge through each face from the flow depth at the
// face and the water-surface slope, q = h_f^(5/3) sqrt(S) / n (Bates and De Roo 2000; the no-overshoot limit plays
// the role of Hunter et al. 2005's stable step).
//
// Shared by the surface-routing schemes (diffusive-wave, kinematic-wave-upwind, relaxed-diffusion,
// fast-gravity-driven): each face discharge q [m2/s] is computed by both cells it separates, from the same inputs, so
// what one cell loses its neighbour gains (mass is conserved to rounding). Two limits per face and substep:
//   - no overshoot: water driven by the surface difference moves at most a fifth of that difference (no see-saw);
//   - positivity: at most a quarter of the giving cell's water (four faces cannot drain it below zero).
// Time step (adaptive, after Hunter et al. 2005): each cell reports the step at which its faces would reach the
// no-overshoot limit, as a wave speed 0.45 dx / dt in velX's second slot, at most BOOST x its own |u| + sqrt(g h);
// the engine's GPU reduction takes the largest over the domain, so the step shrinks where the flux needs it instead of
// the limit throttling the flow (on flat water, where the needed step goes to zero, the limit takes over below
// 1 / BOOST of the wave step). There is no division by depth or slope. velX/velY (first slot): cell velocity [m/s].
//
// Bindings (shared layout): 0 params (dt, dx, width, height, gravity, -, minHeight, -, -, uniform rain [m/s], -,
// max wave speed), 1 terrain [m], 2 depth in, 3 depth out [m], 4/5 velX/velY, 6 Manning n, 7 cell mask (0 active;
// 2 excluded: open boundary, kept dry).

struct Params {
    dt:          f32,
    dx:          f32,
    width:       f32,
    height:      f32,
    gravity:     f32,
    diffusion:   f32,
    minHeight:   f32,
    source_x:    f32,
    source_y:    f32,
    source_rate: f32,
    pad0:        f32,
    alphaMax:    f32,
}

@group(0) @binding(0) var<uniform>             params    : Params;
@group(0) @binding(1) var<storage, read>       terrain   : array<f32>;
@group(0) @binding(2) var<storage, read>       water_in  : array<f32>;
@group(0) @binding(3) var<storage, read_write> water_out : array<f32>;
@group(0) @binding(4) var<storage, read_write> velX      : array<f32>;
@group(0) @binding(5) var<storage, read_write> velY      : array<f32>;
@group(0) @binding(6) var<storage, read>       manningMap: array<f32>;
@group(0) @binding(7) var<storage, read>       cellMask  : array<u32>;

const MAX_DEPTH : f32 = 500.0;
const MAX_VEL   : f32 = 30.0;
const NO_OVERSHOOT : f32 = 0.2;   // of the surface difference, per face and substep
const POSITIVITY   : f32 = 0.25;  // of the giving cell's water, per face and substep
const BOOST        : f32 = 50.0;  // the adaptive step goes down to 1 / BOOST of the wave step

fn stepDt() -> f32 {
    let a = params.alphaMax;
    return select(params.dt, min(params.dt, 0.45 * params.dx / (a + 1e-8)), a > 1e-8);
}
fn nOf(i: u32) -> f32 { let n = manningMap[i]; return select(0.035, n, n > 0.001); }
fn pow53(h: f32) -> f32 { return select(0.0, exp2((5.0 / 3.0) * log2(max(h, 1e-6))), h > 0.0); }

// The scheme's discharge magnitude [m2/s] through a face, from L to R when the surface falls that way (x), and 1 when
// it is driven by the surface difference (y; then the no-overshoot limit applies).
// hf: flow depth at the face (max surface - max bed), hd: depth of the giving (higher-surface) cell, S: |surface slope|,
// dEta: |surface difference| [m], dz: bed drop toward the receiving cell [m] (negative: uphill), n: Manning n.
fn rate(hf: f32, hd: f32, S: f32, dEta: f32, dz: f32, n: f32) -> vec2<f32> {
    return vec2<f32>(pow53(hf) * sqrt(S) / n, 1.0);
}

// Discharge [m2/s] through the face between L and R, positive from L to R, and the step [s] at which it would reach
// the no-overshoot limit. An excluded cell on one side takes the other side's bed and no water (open boundary).
fn face(iL: u32, iR: u32, dt: f32) -> vec2<f32> {
    let offL = cellMask[iL] == 2u;
    let offR = cellMask[iR] == 2u;
    if offL && offR { return vec2<f32>(0.0, 1e9); }
    var zL = terrain[iL]; var zR = terrain[iR];
    var hL = max(water_in[iL], 0.0); var hR = max(water_in[iR], 0.0);
    if offL { zL = zR; hL = 0.0; }
    if offR { zR = zL; hR = 0.0; }
    let eL = zL + hL;
    let eR = zR + hR;
    let dEta = abs(eL - eR);
    let fromL = eL > eR;
    let hd = select(hR, hL, fromL);
    let hf = max(eL, eR) - max(zL, zR);
    if hd <= params.minHeight || hf <= params.minHeight || dEta <= 0.0 { return vec2<f32>(0.0, 1e9); }
    let nf = 0.5 * (select(nOf(iL), nOf(iR), offL) + select(nOf(iR), nOf(iL), offR));
    let dz = select(zR - zL, zL - zR, fromL);
    let r = rate(hf, hd, dEta / params.dx, dEta, dz, nf);
    let q0 = max(r.x, 0.0);
    var cap = POSITIVITY * hd * params.dx / dt;
    var need = 1e9;
    if r.y > 0.5 {
        cap = min(cap, NO_OVERSHOOT * dEta * params.dx / dt);
        need = select(1e9, NO_OVERSHOOT * dEta * params.dx / q0, q0 > 0.0);
    }
    let q = min(q0, cap);
    return vec2<f32>(select(-q, q, fromL), need);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let w = u32(params.width);
    let hgt = u32(params.height);
    if x >= w || y >= hgt { return; }
    let i = y * w + x;
    let edge = x == 0u || x == w - 1u || y == 0u || y == hgt - 1u || cellMask[i] == 2u;
    if edge {
        water_out[i] = 0.0; velX[i] = 0.0; velY[i] = 0.0; velX[w * hgt + i] = 0.0;
        return;
    }
    let dt = stepDt();
    let fE = face(i, i + 1u, dt);
    let fW = face(i - 1u, i, dt);
    let fS = face(i, i + w, dt);
    let fN = face(i - w, i, dt);
    let qE = fE.x; let qW = fW.x; let qS = fS.x; let qN = fN.x;
    let H = max(water_in[i], 0.0);
    let newH = min(max(H + dt / params.dx * (qW - qE + qN - qS), 0.0) + params.source_rate * dt, MAX_DEPTH);
    water_out[i] = newH;
    let hv = max(newH, 0.05);
    velX[i] = select(0.0, clamp(0.5 * (qW + qE) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
    velY[i] = select(0.0, clamp(0.5 * (qN + qS) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
    // the step these faces need, as a wave speed for the engine's reduction (second slot of velX)
    let need = min(min(fE.y, fW.y), min(fS.y, fN.y));
    let wave = abs(velX[i]) + abs(velY[i]) + sqrt(params.gravity * newH) + 0.5;
    velX[w * hgt + i] = select(0.0, min(0.45 * params.dx / need, BOOST * wave), need < 1e8);
}
`;
var fastGravityDrivenShader = `
// fast-gravity-driven.wgsl: slope-proportional transfer, fast filling and spilling: the velocity grows in proportion
// to the water-surface slope, u = 100 S m/s (1 m/s at 1 %), at most 5 m/s, q = h_f u.
//
// Shared by the surface-routing schemes (diffusive-wave, kinematic-wave-upwind, relaxed-diffusion,
// fast-gravity-driven): each face discharge q [m2/s] is computed by both cells it separates, from the same inputs, so
// what one cell loses its neighbour gains (mass is conserved to rounding). Two limits per face and substep:
//   - no overshoot: water driven by the surface difference moves at most a fifth of that difference (no see-saw);
//   - positivity: at most a quarter of the giving cell's water (four faces cannot drain it below zero).
// Time step (adaptive, after Hunter et al. 2005): each cell reports the step at which its faces would reach the
// no-overshoot limit, as a wave speed 0.45 dx / dt in velX's second slot, at most BOOST x its own |u| + sqrt(g h);
// the engine's GPU reduction takes the largest over the domain, so the step shrinks where the flux needs it instead of
// the limit throttling the flow (on flat water, where the needed step goes to zero, the limit takes over below
// 1 / BOOST of the wave step). There is no division by depth or slope. velX/velY (first slot): cell velocity [m/s].
//
// Bindings (shared layout): 0 params (dt, dx, width, height, gravity, -, minHeight, -, -, uniform rain [m/s], -,
// max wave speed), 1 terrain [m], 2 depth in, 3 depth out [m], 4/5 velX/velY, 6 Manning n, 7 cell mask (0 active;
// 2 excluded: open boundary, kept dry).

struct Params {
    dt:          f32,
    dx:          f32,
    width:       f32,
    height:      f32,
    gravity:     f32,
    diffusion:   f32,
    minHeight:   f32,
    source_x:    f32,
    source_y:    f32,
    source_rate: f32,
    pad0:        f32,
    alphaMax:    f32,
}

@group(0) @binding(0) var<uniform>             params    : Params;
@group(0) @binding(1) var<storage, read>       terrain   : array<f32>;
@group(0) @binding(2) var<storage, read>       water_in  : array<f32>;
@group(0) @binding(3) var<storage, read_write> water_out : array<f32>;
@group(0) @binding(4) var<storage, read_write> velX      : array<f32>;
@group(0) @binding(5) var<storage, read_write> velY      : array<f32>;
@group(0) @binding(6) var<storage, read>       manningMap: array<f32>;
@group(0) @binding(7) var<storage, read>       cellMask  : array<u32>;

const MAX_DEPTH : f32 = 500.0;
const MAX_VEL   : f32 = 30.0;
const NO_OVERSHOOT : f32 = 0.2;   // of the surface difference, per face and substep
const POSITIVITY   : f32 = 0.25;  // of the giving cell's water, per face and substep
const BOOST        : f32 = 30.0;  // the adaptive step goes down to 1 / BOOST of the wave step

fn stepDt() -> f32 {
    let a = params.alphaMax;
    return select(params.dt, min(params.dt, 0.45 * params.dx / (a + 1e-8)), a > 1e-8);
}
fn nOf(i: u32) -> f32 { let n = manningMap[i]; return select(0.035, n, n > 0.001); }
fn pow53(h: f32) -> f32 { return select(0.0, exp2((5.0 / 3.0) * log2(max(h, 1e-6))), h > 0.0); }

// The scheme's discharge magnitude [m2/s] through a face, from L to R when the surface falls that way (x), and 1 when
// it is driven by the surface difference (y; then the no-overshoot limit applies).
// hf: flow depth at the face (max surface - max bed), hd: depth of the giving (higher-surface) cell, S: |surface slope|,
// dEta: |surface difference| [m], dz: bed drop toward the receiving cell [m] (negative: uphill), n: Manning n.
fn rate(hf: f32, hd: f32, S: f32, dEta: f32, dz: f32, n: f32) -> vec2<f32> {
    return vec2<f32>(hf * min(5.0, 100.0 * S), 1.0);
}

// Discharge [m2/s] through the face between L and R, positive from L to R, and the step [s] at which it would reach
// the no-overshoot limit. An excluded cell on one side takes the other side's bed and no water (open boundary).
fn face(iL: u32, iR: u32, dt: f32) -> vec2<f32> {
    let offL = cellMask[iL] == 2u;
    let offR = cellMask[iR] == 2u;
    if offL && offR { return vec2<f32>(0.0, 1e9); }
    var zL = terrain[iL]; var zR = terrain[iR];
    var hL = max(water_in[iL], 0.0); var hR = max(water_in[iR], 0.0);
    if offL { zL = zR; hL = 0.0; }
    if offR { zR = zL; hR = 0.0; }
    let eL = zL + hL;
    let eR = zR + hR;
    let dEta = abs(eL - eR);
    let fromL = eL > eR;
    let hd = select(hR, hL, fromL);
    let hf = max(eL, eR) - max(zL, zR);
    if hd <= params.minHeight || hf <= params.minHeight || dEta <= 0.0 { return vec2<f32>(0.0, 1e9); }
    let nf = 0.5 * (select(nOf(iL), nOf(iR), offL) + select(nOf(iR), nOf(iL), offR));
    let dz = select(zR - zL, zL - zR, fromL);
    let r = rate(hf, hd, dEta / params.dx, dEta, dz, nf);
    let q0 = max(r.x, 0.0);
    var cap = POSITIVITY * hd * params.dx / dt;
    var need = 1e9;
    if r.y > 0.5 {
        cap = min(cap, NO_OVERSHOOT * dEta * params.dx / dt);
        need = select(1e9, NO_OVERSHOOT * dEta * params.dx / q0, q0 > 0.0);
    }
    let q = min(q0, cap);
    return vec2<f32>(select(-q, q, fromL), need);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let w = u32(params.width);
    let hgt = u32(params.height);
    if x >= w || y >= hgt { return; }
    let i = y * w + x;
    let edge = x == 0u || x == w - 1u || y == 0u || y == hgt - 1u || cellMask[i] == 2u;
    if edge {
        water_out[i] = 0.0; velX[i] = 0.0; velY[i] = 0.0; velX[w * hgt + i] = 0.0;
        return;
    }
    let dt = stepDt();
    let fE = face(i, i + 1u, dt);
    let fW = face(i - 1u, i, dt);
    let fS = face(i, i + w, dt);
    let fN = face(i - w, i, dt);
    let qE = fE.x; let qW = fW.x; let qS = fS.x; let qN = fN.x;
    let H = max(water_in[i], 0.0);
    let newH = min(max(H + dt / params.dx * (qW - qE + qN - qS), 0.0) + params.source_rate * dt, MAX_DEPTH);
    water_out[i] = newH;
    let hv = max(newH, 0.05);
    velX[i] = select(0.0, clamp(0.5 * (qW + qE) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
    velY[i] = select(0.0, clamp(0.5 * (qN + qS) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
    // the step these faces need, as a wave speed for the engine's reduction (second slot of velX)
    let need = min(min(fE.y, fW.y), min(fS.y, fN.y));
    let wave = abs(velX[i]) + abs(velY[i]) + sqrt(params.gravity * newH) + 0.5;
    velX[w * hgt + i] = select(0.0, min(0.45 * params.dx / need, BOOST * wave), need < 1e8);
}
`;
var kinematicWaveUpwindShader = `
// kinematic-wave-upwind.wgsl: kinematic wave, first-order upwind: Manning discharge from the depth of the giving cell
// down the bed slope, q = h_d^(5/3) sqrt(S_bed) / n (stable under the CFL step without the no-overshoot limit). In
// backwater, and where the bed does not fall toward the lower water surface (a hollow, flat ground), the water moves by
// the surface slope under the no-overshoot limit, so hollows fill and spill over their lowest rim.
//
// Shared by the surface-routing schemes (diffusive-wave, kinematic-wave-upwind, relaxed-diffusion,
// fast-gravity-driven): each face discharge q [m2/s] is computed by both cells it separates, from the same inputs, so
// what one cell loses its neighbour gains (mass is conserved to rounding). Two limits per face and substep:
//   - no overshoot: water driven by the surface difference moves at most a fifth of that difference (no see-saw);
//   - positivity: at most a quarter of the giving cell's water (four faces cannot drain it below zero).
// Time step (adaptive, after Hunter et al. 2005): each cell reports the step at which its faces would reach the
// no-overshoot limit, as a wave speed 0.45 dx / dt in velX's second slot, at most BOOST x its own |u| + sqrt(g h);
// the engine's GPU reduction takes the largest over the domain, so the step shrinks where the flux needs it instead of
// the limit throttling the flow (on flat water, where the needed step goes to zero, the limit takes over below
// 1 / BOOST of the wave step). There is no division by depth or slope. velX/velY (first slot): cell velocity [m/s].
//
// Bindings (shared layout): 0 params (dt, dx, width, height, gravity, -, minHeight, -, -, uniform rain [m/s], -,
// max wave speed), 1 terrain [m], 2 depth in, 3 depth out [m], 4/5 velX/velY, 6 Manning n, 7 cell mask (0 active;
// 2 excluded: open boundary, kept dry).

struct Params {
    dt:          f32,
    dx:          f32,
    width:       f32,
    height:      f32,
    gravity:     f32,
    diffusion:   f32,
    minHeight:   f32,
    source_x:    f32,
    source_y:    f32,
    source_rate: f32,
    pad0:        f32,
    alphaMax:    f32,
}

@group(0) @binding(0) var<uniform>             params    : Params;
@group(0) @binding(1) var<storage, read>       terrain   : array<f32>;
@group(0) @binding(2) var<storage, read>       water_in  : array<f32>;
@group(0) @binding(3) var<storage, read_write> water_out : array<f32>;
@group(0) @binding(4) var<storage, read_write> velX      : array<f32>;
@group(0) @binding(5) var<storage, read_write> velY      : array<f32>;
@group(0) @binding(6) var<storage, read>       manningMap: array<f32>;
@group(0) @binding(7) var<storage, read>       cellMask  : array<u32>;

const MAX_DEPTH : f32 = 500.0;
const MAX_VEL   : f32 = 30.0;
const NO_OVERSHOOT : f32 = 0.2;   // of the surface difference, per face and substep
const POSITIVITY   : f32 = 0.25;  // of the giving cell's water, per face and substep
const BOOST        : f32 = 50.0;  // the adaptive step goes down to 1 / BOOST of the wave step

fn stepDt() -> f32 {
    let a = params.alphaMax;
    return select(params.dt, min(params.dt, 0.45 * params.dx / (a + 1e-8)), a > 1e-8);
}
fn nOf(i: u32) -> f32 { let n = manningMap[i]; return select(0.035, n, n > 0.001); }
fn pow53(h: f32) -> f32 { return select(0.0, exp2((5.0 / 3.0) * log2(max(h, 1e-6))), h > 0.0); }

// The scheme's discharge magnitude [m2/s] through a face, from L to R when the surface falls that way (x), and 1 when
// it is driven by the surface difference (y; then the no-overshoot limit applies).
// hf: flow depth at the face (max surface - max bed), hd: depth of the giving (higher-surface) cell, S: |surface slope|,
// dEta: |surface difference| [m], dz: bed drop toward the receiving cell [m] (negative: uphill), n: Manning n.
fn rate(hf: f32, hd: f32, S: f32, dEta: f32, dz: f32, n: f32) -> vec2<f32> {
    // where the bed falls toward the lower surface the slope is the smaller of the bed and surface slopes (continuous
    // at dEta = dz): the kinematic bed slope while the surface is at least as steep, the surface slope in backwater,
    // where the no-overshoot limit applies; elsewhere (a hollow, flat ground) the surface slope spills the water
    if dz > 0.0 && dEta >= dz { return vec2<f32>(pow53(hd) * sqrt(dz / params.dx) / n, 0.0); }
    return vec2<f32>(pow53(hd) * sqrt(S) / n, 1.0);
}

// Discharge [m2/s] through the face between L and R, positive from L to R, and the step [s] at which it would reach
// the no-overshoot limit. An excluded cell on one side takes the other side's bed and no water (open boundary).
fn face(iL: u32, iR: u32, dt: f32) -> vec2<f32> {
    let offL = cellMask[iL] == 2u;
    let offR = cellMask[iR] == 2u;
    if offL && offR { return vec2<f32>(0.0, 1e9); }
    var zL = terrain[iL]; var zR = terrain[iR];
    var hL = max(water_in[iL], 0.0); var hR = max(water_in[iR], 0.0);
    if offL { zL = zR; hL = 0.0; }
    if offR { zR = zL; hR = 0.0; }
    let eL = zL + hL;
    let eR = zR + hR;
    let dEta = abs(eL - eR);
    let fromL = eL > eR;
    let hd = select(hR, hL, fromL);
    let hf = max(eL, eR) - max(zL, zR);
    if hd <= params.minHeight || hf <= params.minHeight || dEta <= 0.0 { return vec2<f32>(0.0, 1e9); }
    let nf = 0.5 * (select(nOf(iL), nOf(iR), offL) + select(nOf(iR), nOf(iL), offR));
    let dz = select(zR - zL, zL - zR, fromL);
    let r = rate(hf, hd, dEta / params.dx, dEta, dz, nf);
    let q0 = max(r.x, 0.0);
    var cap = POSITIVITY * hd * params.dx / dt;
    var need = 1e9;
    if r.y > 0.5 {
        cap = min(cap, NO_OVERSHOOT * dEta * params.dx / dt);
        need = select(1e9, NO_OVERSHOOT * dEta * params.dx / q0, q0 > 0.0);
    }
    let q = min(q0, cap);
    return vec2<f32>(select(-q, q, fromL), need);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let w = u32(params.width);
    let hgt = u32(params.height);
    if x >= w || y >= hgt { return; }
    let i = y * w + x;
    let edge = x == 0u || x == w - 1u || y == 0u || y == hgt - 1u || cellMask[i] == 2u;
    if edge {
        water_out[i] = 0.0; velX[i] = 0.0; velY[i] = 0.0; velX[w * hgt + i] = 0.0;
        return;
    }
    let dt = stepDt();
    let fE = face(i, i + 1u, dt);
    let fW = face(i - 1u, i, dt);
    let fS = face(i, i + w, dt);
    let fN = face(i - w, i, dt);
    let qE = fE.x; let qW = fW.x; let qS = fS.x; let qN = fN.x;
    let H = max(water_in[i], 0.0);
    let newH = min(max(H + dt / params.dx * (qW - qE + qN - qS), 0.0) + params.source_rate * dt, MAX_DEPTH);
    water_out[i] = newH;
    let hv = max(newH, 0.05);
    velX[i] = select(0.0, clamp(0.5 * (qW + qE) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
    velY[i] = select(0.0, clamp(0.5 * (qN + qS) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
    // the step these faces need, as a wave speed for the engine's reduction (second slot of velX)
    let need = min(min(fE.y, fW.y), min(fS.y, fN.y));
    let wave = abs(velX[i]) + abs(velY[i]) + sqrt(params.gravity * newH) + 0.5;
    velX[w * hgt + i] = select(0.0, min(0.45 * params.dx / need, BOOST * wave), need < 1e8);
}
`;
var laxFriedrichsShader = `
// lax-friedrichs.wgsl: 2D shallow-water equations in conservative form, finite volume, local Lax-Friedrichs
// (Rusanov) flux, well balanced by hydrostatic reconstruction (Audusse et al. 2004), Manning bed friction (semi-
// implicit), wet/dry fronts. Each substep takes dt = min(dt, 0.45 dx / alpha) with alpha the domain's maximum wave
// speed |u| + sqrt(g h), reduced on the GPU the same substep (alpha-max-reduce.wgsl). Velocities in m/s.
//
// Bindings (shared layout): 0 params (dt, dx, width, height, gravity, diffusion, minHeight, -, -, uniform rain
// [m/s], ping-pong index, max wave speed), 1 terrain [m], 2 depth in, 3 depth out [m], 4/5 velX/velY, 6 Manning n,
// 7 cell mask (0 active; 2 excluded: treated as an open boundary and kept dry).

struct Params {
    dt:          f32,
    dx:          f32,
    width:       f32,
    height:      f32,
    gravity:     f32,
    diffusion:   f32,
    minHeight:   f32,
    source_x:    f32,
    source_y:    f32,
    source_rate: f32,
    _pad0:       f32,
    alphaMaxGlobal: f32,
}

@group(0) @binding(0) var<uniform>             params      : Params;
@group(0) @binding(1) var<storage, read>       terrain     : array<f32>;
@group(0) @binding(2) var<storage, read>       water_in    : array<f32>;
@group(0) @binding(3) var<storage, read_write> water_out   : array<f32>;
@group(0) @binding(4) var<storage, read_write> velX        : array<f32>;
@group(0) @binding(5) var<storage, read_write> velY        : array<f32>;
@group(0) @binding(6) var<storage, read>       manningMap  : array<f32>;
@group(0) @binding(7) var<storage, read>       cellMask: array<u32>;

const DRY_TOL    : f32 = 0.001;
const MANNING    : f32 = 0.035;
const CFL_MAX    : f32 = 0.45;
const MAX_VEL    : f32 = 100.0;
const DEPTH_EPS  : f32 = 1.0e-6;
const SAFETY_DEPTH_CAP: f32 = 500.0;
const ALPHA_FLOOR: f32 = 0.5;

fn cellIdx(x: u32, y: u32) -> u32 {
    return y * u32(params.width) + x;
}

fn rusanovFlux(
    hL:  f32, uL: f32, vL: f32,
    hR:  f32, uR: f32, vR: f32,
    g:   f32
) -> vec4<f32> {
    let sqgL  = sqrt(g * max(hL, 0.0));
    let sqgR  = sqrt(g * max(hR, 0.0));
    let alpha = max(max(abs(uL) + sqgL, abs(uR) + sqgR), ALPHA_FLOOR);

    let Fh_L  = hL * uL;
    let Fhu_L = hL * uL * uL + 0.5 * g * hL * hL;
    let Fhv_L = hL * uL * vL;

    let Fh_R  = hR * uR;
    let Fhu_R = hR * uR * uR + 0.5 * g * hR * hR;
    let Fhv_R = hR * uR * vR;

    let dh  = hR         - hL;
    let dhu = hR * uR    - hL * uL;
    let dhv = hR * vR    - hL * vL;

    return vec4<f32>(
        0.5 * (Fh_R  + Fh_L)  - 0.5 * alpha * dh,
        0.5 * (Fhu_R + Fhu_L) - 0.5 * alpha * dhu,
        0.5 * (Fhv_R + Fhv_L) - 0.5 * alpha * dhv,
        alpha
    );
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let gx = id.x;
    let gy = id.y;
    let W  = u32(params.width);
    let H  = u32(params.height);
    if gx >= W || gy >= H { return; }

    let g  = params.gravity;
    let dx = params.dx;
    let dt = params.dt;
    let dt_rain = select(dt, min(dt, CFL_MAX * dx / (params.alphaMaxGlobal + 1e-8)), params.alphaMaxGlobal > 1e-8);
    let ci = cellIdx(gx, gy);

    if cellMask[ci] == 2u {
        water_out[ci] = 0.0;
        velX[ci] = 0.0;
        velY[ci] = 0.0;
        return;
    }

    let h_C  = max(water_in[ci], 0.0);

    {
        let _gxw = select(gx, gx - 1u, gx > 0u);
        let _gys = select(gy, gy - 1u, gy > 0u);
        let _he  = select(0.0, max(water_in[cellIdx(gx + 1u, gy )], 0.0), gx + 1u < W);
        let _hw  = select(0.0, max(water_in[cellIdx(_gxw,    gy )], 0.0), gx > 0u);
        let _hn  = select(0.0, max(water_in[cellIdx(gx,  gy + 1u)], 0.0), gy + 1u < H);
        let _hs  = select(0.0, max(water_in[cellIdx(gx,  _gys   )], 0.0), gy > 0u);
        if h_C < DRY_TOL && _he < DRY_TOL && _hw < DRY_TOL && _hn < DRY_TOL && _hs < DRY_TOL {
            water_out[ci] = h_C + params.source_rate * dt_rain;
            velX[ci]      = 0.0;
            velY[ci]      = 0.0;
            return;
        }
    }

    let B_C  = terrain[ci];
    let eta_C = h_C + B_C;
    let vx_raw = velX[ci];
    let vy_raw = velY[ci];
    let vel_ok = select(false, true, h_C > DRY_TOL && abs(vx_raw) < MAX_VEL * 10.0 && abs(vy_raw) < MAX_VEL * 10.0);
    let u_C   = select(0.0, vx_raw, vel_ok);
    let v_C   = select(0.0, vy_raw, vel_ok);

    let is_e = gx + 1u < W;
    let is_w = gx > 0u;
    let is_n = gy + 1u < H;
    let is_s = gy > 0u;

    let xe = select(gx,      gx + 1u, is_e);
    let xw = select(gx,      gx - 1u, is_w);
    let yn = select(gy,      gy + 1u, is_n);
    let ys = select(gy,      gy - 1u, is_s);

    let ie = cellIdx(xe, gy);  let iw = cellIdx(xw, gy);
    let in_ = cellIdx(gx, yn); let is_ = cellIdx(gx, ys);

    var h_E = max(water_in[ie], 0.0);  var B_E = terrain[ie];
    var h_W = max(water_in[iw], 0.0);  var B_W = terrain[iw];
    var h_N = max(water_in[in_], 0.0); var B_N = terrain[in_];
    var h_S = max(water_in[is_], 0.0); var B_S = terrain[is_];

    var eta_E = h_E + B_E;  var eta_W = h_W + B_W;
    var eta_N = h_N + B_N;  var eta_S = h_S + B_S;

    var u_E = clamp(select(0.0, velX[ie], h_E > DRY_TOL), -MAX_VEL, MAX_VEL);
    var v_E = clamp(select(0.0, velY[ie], h_E > DRY_TOL), -MAX_VEL, MAX_VEL);
    var u_W = clamp(select(0.0, velX[iw], h_W > DRY_TOL), -MAX_VEL, MAX_VEL);
    var v_W = clamp(select(0.0, velY[iw], h_W > DRY_TOL), -MAX_VEL, MAX_VEL);
    var u_N = clamp(select(0.0, velX[in_], h_N > DRY_TOL), -MAX_VEL, MAX_VEL);
    var v_N = clamp(select(0.0, velY[in_], h_N > DRY_TOL), -MAX_VEL, MAX_VEL);
    var u_S = clamp(select(0.0, velX[is_], h_S > DRY_TOL), -MAX_VEL, MAX_VEL);
    var v_S = clamp(select(0.0, velY[is_], h_S > DRY_TOL), -MAX_VEL, MAX_VEL);

    if !is_e { u_E = u_C; v_E = v_C; }
    if !is_w { u_W = u_C; v_W = v_C; }
    if !is_n { u_N = u_C; v_N = v_C; }
    if !is_s { u_S = u_C; v_S = v_C; }

    if cellMask[ie] == 2u { h_E = h_C; B_E = B_C; eta_E = eta_C; u_E = u_C; v_E = v_C; }
    if cellMask[iw] == 2u { h_W = h_C; B_W = B_C; eta_W = eta_C; u_W = u_C; v_W = v_C; }
    if cellMask[in_] == 2u { h_N = h_C; B_N = B_C; eta_N = eta_C; u_N = u_C; v_N = v_C; }
    if cellMask[is_] == 2u { h_S = h_C; B_S = B_C; eta_S = eta_C; u_S = u_C; v_S = v_C; }



    let B_east  = max(B_C, B_E);
    let hL_e    = max(0.0, eta_C - B_east);
    let hR_e    = max(0.0, eta_E - B_east);
    let B_west  = max(B_W, B_C);
    let hL_w    = max(0.0, eta_W - B_west);
    let hR_w    = max(0.0, eta_C - B_west);
    let B_north = max(B_C, B_N);
    let hL_n    = max(0.0, eta_C - B_north);
    let hR_n    = max(0.0, eta_N - B_north);
    let B_south = max(B_S, B_C);
    let hL_s    = max(0.0, eta_S - B_south);
    let hR_s    = max(0.0, eta_C - B_south);

    let Fx_R = rusanovFlux(hL_e, u_C, v_C,  hR_e, u_E, v_E,  g);
    let Fx_L = rusanovFlux(hL_w, u_W, v_W,  hR_w, u_C, v_C,  g);
    let Gy_R = rusanovFlux(hL_n, v_C, u_C,  hR_n, v_N, u_N,  g);
    let Gy_L = rusanovFlux(hL_s, v_S, u_S,  hR_s, v_C, u_C,  g);

    let dt_safe = select(dt, min(dt, CFL_MAX * dx / (params.alphaMaxGlobal + 1e-8)), params.alphaMaxGlobal > 1e-8);
    let dt_eff = dt_safe;
    let r = dt_eff / dx;

    let psi_east  = 0.5 * g * (h_C * h_C - hL_e * hL_e);
    let psi_west  = 0.5 * g * (h_C * h_C - hR_w * hR_w);
    let psi_north = 0.5 * g * (h_C * h_C - hL_n * hL_n);
    let psi_south = 0.5 * g * (h_C * h_C - hR_s * hR_s);

    let dh = -r * ((Fx_R.x - Fx_L.x) + (Gy_R.x - Gy_L.x));

    let dhu = -r * ((Fx_R.y - Fx_L.y) + (Gy_R.z - Gy_L.z) + (psi_east - psi_west));

    let dhv = -r * ((Fx_R.z - Fx_L.z) + (Gy_R.y - Gy_L.y) + (psi_north - psi_south));

    let dh_clamped = max(dh, -h_C);
    var h_new = h_C + dh_clamped;

    h_new += params.source_rate * dt_rain;

    h_new = clamp(h_new, 0.0, SAFETY_DEPTH_CAP);

    var u_new = 0.0;
    var v_new = 0.0;

    if h_new > DRY_TOL {
        let h_denom = max(h_new, DEPTH_EPS);
        let hu_new = h_C * u_C + dhu;
        let hv_new = h_C * v_C + dhv;

        u_new = hu_new / h_denom;
        v_new = hv_new / h_denom;

        let speed = sqrt(u_new * u_new + v_new * v_new);
        if speed > MAX_VEL {
            let scale = MAX_VEL / speed;
            u_new *= scale;
            v_new *= scale;
        }

        let n_raw  = manningMap[ci];
        let n_mann = select(MANNING, n_raw, n_raw > 0.001);
        let speed2 = sqrt(u_new * u_new + v_new * v_new);
        if speed2 > 1e-10 {
            let sf      = g * n_mann * n_mann * speed2 / pow(max(h_new, DRY_TOL), 4.0 / 3.0);
            let denom   = 1.0 + sf * dt_eff;
            u_new /= denom;
            v_new /= denom;
        }

        u_new = clamp(u_new, -MAX_VEL, MAX_VEL);
        v_new = clamp(v_new, -MAX_VEL, MAX_VEL);
    }

    let touchesExcluded = cellMask[ie] == 2u || cellMask[iw] == 2u
                        || cellMask[in_] == 2u || cellMask[is_] == 2u;
    if !is_e || !is_w || !is_n || !is_s || cellMask[ci] == 2u || touchesExcluded {
        h_new = 0.0;
        u_new = 0.0;
        v_new = 0.0;
    }

    water_out[ci] = h_new;
    velX[ci]      = u_new;
    velY[ci]      = v_new;

}
`;
var rainfallShader = `
// rainfall.wgsl: per-cell rain, one substep's worth (rate [m/s] x dt), added to the depth of every active cell. dt is the
// step the physics takes this substep: params.dt, or the CFL step of the reduced wave speed when there is one.

struct Params {
    dt: f32,
    dx: f32,
    width: f32,
    height: f32,
    gravity: f32,
    diffusion: f32,
    minHeight: f32,
    src_x: f32,
    src_y: f32,
    src_rate: f32,
    pad0: f32,
    alphaMax: f32,
}

const RAIN_MAX_STEP : f32 = 0.5;     // [m] per substep, a guard for very large dt
const MAX_DEPTH : f32 = 500.0;       // [m] numerical safety cap

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> water: array<f32>;
@group(0) @binding(2) var<storage, read> rainfallGrid: array<f32>;   // [m/s] per cell
@group(0) @binding(3) var<storage, read> cellMask: array<u32>;       // 0 = active

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = u32(params.width);
    let h = u32(params.height);
    if (id.x >= w || id.y >= h) { return; }
    let idx = id.y * w + id.x;
    if (cellMask[idx] != 0u) { return; }
    let rate = rainfallGrid[idx];
    let a = params.alphaMax;
    let dt = select(params.dt, min(params.dt, 0.45 * params.dx / (a + 1e-8)), a > 1e-8);
    if (rate > 0.0) {
        water[idx] = min(max(water[idx], 0.0) + min(rate * dt, RAIN_MAX_STEP), MAX_DEPTH);
    }
}
`;
var relaxedDiffusionShader = `
// relaxed-diffusion.wgsl: frictionless relaxation of the water surface, a fast screening scheme: water crosses each
// face at the free-fall speed of its head difference, q = h_f sqrt(2 g dEta) (no friction, no inertia).
//
// Shared by the surface-routing schemes (diffusive-wave, kinematic-wave-upwind, relaxed-diffusion,
// fast-gravity-driven): each face discharge q [m2/s] is computed by both cells it separates, from the same inputs, so
// what one cell loses its neighbour gains (mass is conserved to rounding). Two limits per face and substep:
//   - no overshoot: water driven by the surface difference moves at most a fifth of that difference (no see-saw);
//   - positivity: at most a quarter of the giving cell's water (four faces cannot drain it below zero).
// Time step (adaptive, after Hunter et al. 2005): each cell reports the step at which its faces would reach the
// no-overshoot limit, as a wave speed 0.45 dx / dt in velX's second slot, at most BOOST x its own |u| + sqrt(g h);
// the engine's GPU reduction takes the largest over the domain, so the step shrinks where the flux needs it instead of
// the limit throttling the flow (on flat water, where the needed step goes to zero, the limit takes over below
// 1 / BOOST of the wave step). There is no division by depth or slope. velX/velY (first slot): cell velocity [m/s].
//
// Bindings (shared layout): 0 params (dt, dx, width, height, gravity, -, minHeight, -, -, uniform rain [m/s], -,
// max wave speed), 1 terrain [m], 2 depth in, 3 depth out [m], 4/5 velX/velY, 6 Manning n, 7 cell mask (0 active;
// 2 excluded: open boundary, kept dry).

struct Params {
    dt:          f32,
    dx:          f32,
    width:       f32,
    height:      f32,
    gravity:     f32,
    diffusion:   f32,
    minHeight:   f32,
    source_x:    f32,
    source_y:    f32,
    source_rate: f32,
    pad0:        f32,
    alphaMax:    f32,
}

@group(0) @binding(0) var<uniform>             params    : Params;
@group(0) @binding(1) var<storage, read>       terrain   : array<f32>;
@group(0) @binding(2) var<storage, read>       water_in  : array<f32>;
@group(0) @binding(3) var<storage, read_write> water_out : array<f32>;
@group(0) @binding(4) var<storage, read_write> velX      : array<f32>;
@group(0) @binding(5) var<storage, read_write> velY      : array<f32>;
@group(0) @binding(6) var<storage, read>       manningMap: array<f32>;
@group(0) @binding(7) var<storage, read>       cellMask  : array<u32>;

const MAX_DEPTH : f32 = 500.0;
const MAX_VEL   : f32 = 30.0;
const NO_OVERSHOOT : f32 = 0.2;   // of the surface difference, per face and substep
const POSITIVITY   : f32 = 0.25;  // of the giving cell's water, per face and substep
const BOOST        : f32 = 30.0;  // the adaptive step goes down to 1 / BOOST of the wave step

fn stepDt() -> f32 {
    let a = params.alphaMax;
    return select(params.dt, min(params.dt, 0.45 * params.dx / (a + 1e-8)), a > 1e-8);
}
fn nOf(i: u32) -> f32 { let n = manningMap[i]; return select(0.035, n, n > 0.001); }
fn pow53(h: f32) -> f32 { return select(0.0, exp2((5.0 / 3.0) * log2(max(h, 1e-6))), h > 0.0); }

// The scheme's discharge magnitude [m2/s] through a face, from L to R when the surface falls that way (x), and 1 when
// it is driven by the surface difference (y; then the no-overshoot limit applies).
// hf: flow depth at the face (max surface - max bed), hd: depth of the giving (higher-surface) cell, S: |surface slope|,
// dEta: |surface difference| [m], dz: bed drop toward the receiving cell [m] (negative: uphill), n: Manning n.
fn rate(hf: f32, hd: f32, S: f32, dEta: f32, dz: f32, n: f32) -> vec2<f32> {
    return vec2<f32>(hf * sqrt(2.0 * params.gravity * dEta), 1.0);
}

// Discharge [m2/s] through the face between L and R, positive from L to R, and the step [s] at which it would reach
// the no-overshoot limit. An excluded cell on one side takes the other side's bed and no water (open boundary).
fn face(iL: u32, iR: u32, dt: f32) -> vec2<f32> {
    let offL = cellMask[iL] == 2u;
    let offR = cellMask[iR] == 2u;
    if offL && offR { return vec2<f32>(0.0, 1e9); }
    var zL = terrain[iL]; var zR = terrain[iR];
    var hL = max(water_in[iL], 0.0); var hR = max(water_in[iR], 0.0);
    if offL { zL = zR; hL = 0.0; }
    if offR { zR = zL; hR = 0.0; }
    let eL = zL + hL;
    let eR = zR + hR;
    let dEta = abs(eL - eR);
    let fromL = eL > eR;
    let hd = select(hR, hL, fromL);
    let hf = max(eL, eR) - max(zL, zR);
    if hd <= params.minHeight || hf <= params.minHeight || dEta <= 0.0 { return vec2<f32>(0.0, 1e9); }
    let nf = 0.5 * (select(nOf(iL), nOf(iR), offL) + select(nOf(iR), nOf(iL), offR));
    let dz = select(zR - zL, zL - zR, fromL);
    let r = rate(hf, hd, dEta / params.dx, dEta, dz, nf);
    let q0 = max(r.x, 0.0);
    var cap = POSITIVITY * hd * params.dx / dt;
    var need = 1e9;
    if r.y > 0.5 {
        cap = min(cap, NO_OVERSHOOT * dEta * params.dx / dt);
        need = select(1e9, NO_OVERSHOOT * dEta * params.dx / q0, q0 > 0.0);
    }
    let q = min(q0, cap);
    return vec2<f32>(select(-q, q, fromL), need);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let w = u32(params.width);
    let hgt = u32(params.height);
    if x >= w || y >= hgt { return; }
    let i = y * w + x;
    let edge = x == 0u || x == w - 1u || y == 0u || y == hgt - 1u || cellMask[i] == 2u;
    if edge {
        water_out[i] = 0.0; velX[i] = 0.0; velY[i] = 0.0; velX[w * hgt + i] = 0.0;
        return;
    }
    let dt = stepDt();
    let fE = face(i, i + 1u, dt);
    let fW = face(i - 1u, i, dt);
    let fS = face(i, i + w, dt);
    let fN = face(i - w, i, dt);
    let qE = fE.x; let qW = fW.x; let qS = fS.x; let qN = fN.x;
    let H = max(water_in[i], 0.0);
    let newH = min(max(H + dt / params.dx * (qW - qE + qN - qS), 0.0) + params.source_rate * dt, MAX_DEPTH);
    water_out[i] = newH;
    let hv = max(newH, 0.05);
    velX[i] = select(0.0, clamp(0.5 * (qW + qE) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
    velY[i] = select(0.0, clamp(0.5 * (qN + qS) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
    // the step these faces need, as a wave speed for the engine's reduction (second slot of velX)
    let need = min(min(fE.y, fW.y), min(fS.y, fN.y));
    let wave = abs(velX[i]) + abs(velY[i]) + sqrt(params.gravity * newH) + 0.5;
    velX[w * hgt + i] = select(0.0, min(0.45 * params.dx / need, BOOST * wave), need < 1e8);
}
`;
var SHADERS = {
  "alpha-max-reduce.wgsl": alphaMaxReduceShader,
  "diffusive-wave-manning.wgsl": diffusiveWaveManningShader,
  "diffusive-wave.wgsl": diffusiveWaveShader,
  "fast-gravity-driven.wgsl": fastGravityDrivenShader,
  "kinematic-wave-upwind.wgsl": kinematicWaveUpwindShader,
  "lax-friedrichs.wgsl": laxFriedrichsShader,
  "rainfall.wgsl": rainfallShader,
  "relaxed-diffusion.wgsl": relaxedDiffusionShader
};

// node_modules/fluxcell-gpu/src/model.mjs
var BOUNDARIES = Object.freeze(["wall", "periodic", "open", "outflow"]);
var boundaryCode = (name) => BOUNDARIES.indexOf(name);
function configuration(options) {
  const p = {
    dx: 1,
    dy: 1,
    gravity: 9.81,
    cfl: 0.4,
    rain: 0,
    datum: "auto",
    boundaryX: "wall",
    boundaryY: "wall",
    tracer: false,
    diffusivity: 0,
    lowFroude: false,
    eddyViscosity: 0,
    smagorinsky: 0,
    bedTurbulence: 0,
    schmidt: 0.7,
    wind: [0, 0],
    windDrag: "wu1982",
    settling: null,
    coriolis: 0,
    ...options
  };
  for (const key of ["width", "height"]) {
    if (!Number.isSafeInteger(p[key]) || p[key] < 1 || p[key] > 65535) {
      throw new RangeError(`${key} must be an integer in [1, 65535]`);
    }
  }
  for (const key of ["dx", "dy", "gravity", "cfl"]) {
    if (!Number.isFinite(p[key]) || p[key] <= 0) throw new RangeError(`${key} must be positive and finite`);
  }
  if (p.cfl > 0.4) throw new RangeError("cfl must not exceed 0.4");
  if (!Number.isFinite(p.rain) || p.rain < 0) throw new RangeError("rain must be finite and nonnegative (m/s)");
  for (const key of ["boundaryX", "boundaryY"]) {
    if (!BOUNDARIES.includes(p[key])) throw new RangeError(`${key} must be wall, periodic, open or outflow`);
  }
  if (p.datum !== "auto" && !Number.isFinite(p.datum)) throw new RangeError("datum must be 'auto' or a finite elevation (m)");
  if (p.width * p.height > 1073741823) throw new RangeError("Grid exceeds the state indexing range");
  if (typeof p.tracer !== "boolean") throw new RangeError("tracer must be true or false");
  if (typeof p.lowFroude !== "boolean") throw new RangeError("lowFroude must be true or false");
  if (!Number.isFinite(p.diffusivity) || p.diffusivity < 0) throw new RangeError("diffusivity must be finite and nonnegative (m\xB2/s)");
  if (p.diffusivity > 0 && !p.tracer) throw new RangeError("diffusivity requires tracer: true");
  if (!Number.isFinite(p.eddyViscosity) || p.eddyViscosity < 0) throw new RangeError("eddyViscosity must be finite and nonnegative (m\xB2/s)");
  if (!Number.isFinite(p.smagorinsky) || p.smagorinsky < 0 || p.smagorinsky > MAX_SMAGORINSKY) {
    throw new RangeError(`smagorinsky must lie in [0, ${MAX_SMAGORINSKY}]`);
  }
  if (!Number.isFinite(p.bedTurbulence) || p.bedTurbulence < 0 || p.bedTurbulence > 1) throw new RangeError("bedTurbulence must lie in [0, 1]");
  if (!Number.isFinite(p.schmidt) || p.schmidt <= 0) throw new RangeError("schmidt must be positive");
  if (!Array.isArray(p.wind) || p.wind.length !== 2 || !p.wind.every(Number.isFinite) || Math.hypot(...p.wind) > MAX_WIND) {
    throw new RangeError(`wind must be [x, y] (m/s at 10 m) with speed at most ${MAX_WIND} m/s`);
  }
  if (p.windDrag !== "wu1982" && !(Number.isFinite(p.windDrag) && p.windDrag > 0 && p.windDrag <= 0.01)) {
    throw new RangeError("windDrag must be 'wu1982' or a drag coefficient in (0, 0.01]");
  }
  p.wind = Object.freeze([...p.wind]);
  if (!Number.isFinite(p.coriolis) || Math.abs(p.coriolis) > 1e-3) throw new RangeError("coriolis (f, 1/s) must be finite with |f| <= 1e-3");
  if (p.settling !== null) {
    const { velocity, exponent = 0 } = p.settling ?? {};
    if (!p.tracer) throw new RangeError("settling requires tracer: true");
    if (!(Number.isFinite(velocity) && velocity >= 0 && velocity <= 1)) throw new RangeError("settling.velocity must lie in [0, 1]");
    if (!(Number.isFinite(exponent) && exponent >= 0 && exponent <= 3)) throw new RangeError("settling.exponent must lie in [0, 3]");
    p.settling = Object.freeze({ velocity, exponent });
  }
  p.hydrographs = validateHydrographs(p, p.hydrographs ?? []);
  return Object.freeze(p);
}
var MAX_WIND = 100;
var AIR_WATER_DENSITY_RATIO = 1.225 / 1e3;
function windDragCoefficient(p, speed) {
  return p.windDrag === "wu1982" ? (0.8 + 0.065 * speed) * 1e-3 : p.windDrag;
}
function windStress(p) {
  const speed = Math.hypot(p.wind[0], p.wind[1]), k = AIR_WATER_DENSITY_RATIO * windDragCoefficient(p, speed) * speed;
  return [k * p.wind[0], k * p.wind[1]];
}
var MAX_SMAGORINSKY = 0.3;
var EDGES = Object.freeze(["west", "east", "south", "north"]);
var HYDROGRAPH_KINDS = Object.freeze(["stage", "discharge", "wave"]);
var MAX_HYDROGRAPH_POINTS = 1 << 20;
function validateHydrographs(p, list) {
  if (!Array.isArray(list)) throw new RangeError("hydrographs must be an array");
  let points = 0;
  const used = /* @__PURE__ */ new Map();
  const segments = list.map((segment, index) => {
    const { edge, kind } = segment ?? {};
    if (!EDGES.includes(edge)) throw new RangeError(`hydrographs[${index}].edge must be west, east, south or north`);
    if (!HYDROGRAPH_KINDS.includes(kind)) throw new RangeError(`hydrographs[${index}].kind must be stage, discharge or wave`);
    const vertical = edge === "west" || edge === "east";
    if ((vertical ? p.boundaryX : p.boundaryY) === "periodic") throw new RangeError(`hydrographs[${index}] lies on a periodic edge`);
    const length = vertical ? p.height : p.width;
    const start = segment.start ?? 0, end = segment.end ?? length;
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end > length || start >= end) {
      throw new RangeError(`hydrographs[${index}] needs integer cells 0 <= start < end <= ${length}`);
    }
    const mask2 = used.get(edge) ?? new Uint8Array(length);
    for (let k = start; k < end; k++) {
      if (mask2[k]) throw new RangeError(`hydrographs[${index}] overlaps another segment on the ${edge} edge`);
      mask2[k] = 1;
    }
    used.set(edge, mask2);
    const series = segment.series ?? (segment.times ? Array.from(segment.times, (t, k) => [t, segment.values[k]]) : void 0);
    if (!Array.isArray(series) || series.length < 1) throw new RangeError(`hydrographs[${index}].series needs at least one [t, value] pair`);
    const times = new Float64Array(series.length), values = new Float64Array(series.length);
    series.forEach((pair, k) => {
      const [t, v] = pair ?? [];
      if (!Number.isFinite(t) || !Number.isFinite(v)) throw new RangeError(`hydrographs[${index}].series[${k}] is not a finite [t, value] pair`);
      if (k > 0 && !(t > times[k - 1])) throw new RangeError(`hydrographs[${index}].series times must increase strictly`);
      if (kind === "discharge" && v < 0) throw new RangeError(`hydrographs[${index}] discharge must be nonnegative`);
      times[k] = t;
      values[k] = v;
    });
    const concentration = segment.concentration ?? 0;
    if (!Number.isFinite(concentration) || concentration < 0) throw new RangeError(`hydrographs[${index}].concentration must be finite and nonnegative`);
    const still = segment.still ?? 0;
    if (kind === "wave" && !Number.isFinite(segment.still)) throw new RangeError(`hydrographs[${index}] (wave) needs a finite still-water level`);
    points += series.length;
    return Object.freeze({ edge, kind, start, end, times, values, concentration, still });
  });
  if (points > MAX_HYDROGRAPH_POINTS) throw new RangeError("hydrograph series exceed 2^20 points in total");
  return Object.freeze(segments);
}
function boundarySlot(p, edge, k) {
  return { west: k, east: p.height + k, south: 2 * p.height + k, north: 2 * p.height + p.width + k }[edge];
}
function hydrographSegments(p, datum, solid, bed) {
  const slots = 2 * (p.width + p.height), faceSegment = new Int32Array(slots).fill(-1);
  let speedX = 0, speedY = 0;
  const segments = p.hydrographs.map((s, index) => {
    const vertical = s.edge === "west" || s.edge === "east";
    let open = 0, lowest = Infinity;
    for (let k = s.start; k < s.end; k++) {
      const x = vertical ? s.edge === "west" ? 0 : p.width - 1 : k;
      const y = vertical ? k : s.edge === "south" ? 0 : p.height - 1;
      if (!solid[y * p.width + x]) {
        open++;
        faceSegment[boundarySlot(p, s.edge, k)] = index;
        lowest = Math.min(lowest, bed[y * p.width + x]);
      }
    }
    if (open === 0) throw new RangeError(`hydrographs[${index}] has no open cells`);
    const kind = { stage: 1, discharge: 2, wave: 3 }[s.kind];
    const scale = kind === 2 ? 1 / (open * (vertical ? p.dy : p.dx)) : 1;
    const values = kind !== 2 ? s.values.map((v) => v - datum) : s.values;
    const cumulative = new Float64Array(values.length);
    for (let k = 1; k < values.length; k++) cumulative[k] = cumulative[k - 1] + (s.times[k] - s.times[k - 1]) * (values[k - 1] + values[k]) / 2;
    const peak = Math.max(...values);
    const speed = kind === 2 ? 3 * Math.cbrt(p.gravity * peak * scale) : (kind === 3 ? 3 : 2) * Math.sqrt(p.gravity * Math.max(0, peak - lowest));
    if (vertical) speedX = Math.max(speedX, speed);
    else speedY = Math.max(speedY, speed);
    return { kind, scale, times: s.times, values, cumulative, concentration: s.concentration, still: s.still - datum };
  });
  return { faceSegment, segments, speedX, speedY };
}
function hydrographTimestepLimit(p, { speedX, speedY }) {
  const rate = speedX / p.dx + speedY / p.dy;
  return rate > 0 ? p.cfl / rate : Infinity;
}
var f32 = Math.fround;
function clockAdvance([hi, lo], dt) {
  const s = f32(hi + dt), bp = f32(s - hi), err = f32(f32(hi - f32(s - bp)) + f32(dt - bp));
  const l = f32(lo + err), h = f32(s + l);
  return [h, f32(l - f32(h - s))];
}
function hydrographTable({ faceSegment, segments }) {
  const slots = faceSegment.length, base2 = 2 * slots;
  const total = slots + 3 * segments.length + segments.reduce((a, s) => a + 2 * s.times.length, 0);
  const table = new Float32Array(2 * total);
  for (let k = 0; k < slots; k++) table[2 * k] = faceSegment[k] + 1;
  let next = base2 + slots + 3 * segments.length;
  segments.forEach((s, k) => {
    table.set([s.kind, s.scale, next, s.times.length, s.concentration, s.still ?? 0], 2 * (slots + 3 * k));
    for (let j = 0; j < s.times.length; j++) table.set([s.times[j], s.values[j], s.cumulative[j], 0], 2 * (next - base2 + 2 * j));
    next += 2 * s.times.length;
  });
  if (next >= 1 << 24) throw new RangeError("hydrograph table exceeds the exact f32 index range");
  return table;
}
var RUNTIME_OPTIONS = Object.freeze(["wind", "windDrag", "coriolis", "settling"]);
function updatedConfiguration(p, changes) {
  for (const key of Object.keys(changes)) {
    if (!RUNTIME_OPTIONS.includes(key) && key !== "hydrographs") throw new RangeError(`${key} cannot change during a run`);
  }
  if ("settling" in changes && changes.settling !== null && p.settling === null && !p.tracer) throw new RangeError("settling requires tracer: true");
  const next = configuration({ ...p, ...changes });
  if (changes.hydrographs) {
    const same = next.hydrographs.length === p.hydrographs.length && next.hydrographs.every((s, k) => s.edge === p.hydrographs[k].edge && s.start === p.hydrographs[k].start && s.end === p.hydrographs[k].end && s.kind === p.hydrographs[k].kind);
    if (!same) throw new RangeError("setHydrographs must keep each segment's edge, cells and kind");
  }
  return next;
}
function forcingData(p, forcing = {}, ArrayType = Float64Array, solid = void 0) {
  const n = p.width * p.height;
  const read = (key, Type) => {
    const values = forcing[key];
    if (values === void 0) return new Type(n);
    if (values?.length !== n) throw new RangeError(`Expected ${key}.length = width*height`);
    return new Type(values);
  };
  const manning = read("manning", ArrayType), source = read("source", ArrayType);
  const sourceConcentration = read("sourceConcentration", ArrayType);
  solid ??= read("solid", Uint8Array);
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(manning[i]) || manning[i] < 0) throw new RangeError(`Invalid Manning n at cell ${i}`);
    if (!Number.isFinite(source[i]) || source[i] < 0) throw new RangeError(`Invalid source rate at cell ${i}`);
    if (!Number.isFinite(sourceConcentration[i]) || sourceConcentration[i] < 0) throw new RangeError(`Invalid source concentration at cell ${i}`);
    if (solid[i] > 1) throw new RangeError(`solid must be 0 or 1 at cell ${i}`);
  }
  if (!p.tracer && forcing.sourceConcentration !== void 0) throw new RangeError("sourceConcentration requires tracer: true");
  return { manning, source, sourceConcentration, solid };
}
function initialData(p, initial, ArrayType = Float64Array) {
  const n = p.width * p.height;
  if (initial.state?.length !== 4 * n || initial.bed?.length !== n) {
    throw new RangeError("Expected state.length = 4*width*height and bed.length = width*height");
  }
  const state2 = new ArrayType(initial.state);
  const forcing = forcingData(p, initial, ArrayType);
  let datum = p.datum === "auto" ? Infinity : p.datum;
  if (p.datum === "auto") {
    for (let i = 0; i < n; i++) if (!forcing.solid[i]) datum = Math.min(datum, initial.bed[i]);
  }
  if (!Number.isFinite(datum)) datum = 0;
  const bed = ArrayType.from(initial.bed, (z) => z - datum);
  for (let i = 0; i < n; i++) if (!Number.isFinite(bed[i])) throw new RangeError(`Nonfinite input or negative depth at cell ${i}`);
  const { tracer } = stateData(p, state2, forcing.solid, initial.concentration);
  return { state: state2, bed, datum, tracer, ...forcing };
}
function stateData(p, state2, solid, concentration = void 0) {
  const n = p.width * p.height;
  if (state2.length !== 4 * n) throw new RangeError("Expected state.length = 4*width*height");
  for (let i = 0; i < n; i++) {
    const k = 4 * i;
    if (![state2[k], state2[k + 1], state2[k + 2]].every(Number.isFinite) || state2[k] < 0) {
      throw new RangeError(`Nonfinite input or negative depth at cell ${i}`);
    }
    if (state2[k] === 0 && (state2[k + 1] !== 0 || state2[k + 2] !== 0)) {
      throw new RangeError(`Dry cell ${i} has nonzero momentum`);
    }
    if (solid[i] && state2[k] !== 0) throw new RangeError(`Solid cell ${i} must be dry`);
    state2[k + 3] = 0;
  }
  let tracer = null;
  if (concentration !== void 0 && !p.tracer) throw new RangeError("concentration requires tracer: true");
  if (p.tracer) {
    const c = concentration ?? new Float64Array(n);
    if (c.length !== n) throw new RangeError("Expected concentration.length = width*height");
    tracer = new state2.constructor(n);
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(c[i]) || c[i] < 0) throw new RangeError(`Invalid concentration at cell ${i}`);
      tracer[i] = state2[4 * i] * c[i];
    }
  }
  return { state: state2, tracer };
}
function sourceUpdates(p, indices, rates, concentrations = void 0) {
  const n = p.width * p.height;
  if (indices.length !== rates.length) throw new RangeError("setSources needs one rate per index");
  if (concentrations !== void 0) {
    if (!p.tracer) throw new RangeError("sourceConcentration requires tracer: true");
    if (concentrations.length !== indices.length) throw new RangeError("setSources needs one concentration per index");
  }
  for (let k = 0; k < indices.length; k++) {
    const i = indices[k];
    if (!Number.isInteger(i) || i < 0 || i >= n) throw new RangeError(`setSources: invalid cell ${i}`);
    if (!Number.isFinite(rates[k]) || rates[k] < 0) throw new RangeError(`Invalid source rate at cell ${i}`);
    if (concentrations !== void 0 && (!Number.isFinite(concentrations[k]) || concentrations[k] < 0)) {
      throw new RangeError(`Invalid source concentration at cell ${i}`);
    }
  }
  return { indices, rates, concentrations };
}
function tracerBounds(p, { state: state2, tracer, source, sourceConcentration, solid }) {
  let lo = Infinity, hi = -Infinity;
  const take = (c) => {
    lo = Math.min(lo, c);
    hi = Math.max(hi, c);
  };
  for (let i = 0; i < solid.length; i++) {
    if (solid[i]) continue;
    if (state2[4 * i] > 0) take(tracer[i] / state2[4 * i]);
    if (source[i] > 0) take(sourceConcentration[i]);
  }
  for (const s of p.hydrographs) take(s.concentration);
  if (p.rain > 0 || p.settling) take(0);
  return hi >= lo ? [lo, hi] : [0, 0];
}
function diffusionTimestepLimit(p) {
  return p.diffusivity > 0 ? 0.25 / (p.diffusivity * (1 / (p.dx * p.dx) + 1 / (p.dy * p.dy))) : Infinity;
}
function tracerSourceRate(p, { source, sourceConcentration, solid }) {
  let rate = 0;
  for (let i = 0; i < solid.length; i++) if (!solid[i]) rate += source[i] * sourceConcentration[i];
  return rate * p.dx * p.dy;
}
function packCells(bed, { manning, source, solid }) {
  const cells = new Float32Array(4 * bed.length);
  for (let i = 0; i < bed.length; i++) cells.set([bed[i], manning[i], source[i], solid[i]], 4 * i);
  return cells;
}
function sourceDischarge(p, { source, solid }) {
  let rate = 0;
  for (let i = 0; i < solid.length; i++) if (!solid[i]) rate += p.rain + source[i];
  return rate * p.dx * p.dy;
}
function maxSource({ source, solid }) {
  let s = 0;
  for (let i = 0; i < solid.length; i++) if (!solid[i]) s = Math.max(s, source[i]);
  return s;
}
function sourceLimitFor(p, largest) {
  const s = largest + p.rain;
  if (!(s > 0)) return Infinity;
  return (p.cfl / (2 * Math.sqrt(p.gravity * s) * (1 / p.dx + 1 / p.dy))) ** (2 / 3);
}
function validateMaxDt(maxDt) {
  if (!Number.isFinite(maxDt) || maxDt <= 0) throw new RangeError("maxDt must be positive and finite");
}

// node_modules/fluxcell-gpu/src/webgpu.mjs
var SCHEMES = Object.freeze(["rusanov", "muscl-hancock", "muscl-fused"]);
var LAYOUTS = {
  "rusanov": { bindings: 8, stages: ["waveSpeeds", "timestep", "faceFluxes", "update"] },
  "muscl-hancock": { bindings: 9, stages: ["waveSpeeds", "timestep", "reconstruct", "faceFluxes", "update"] },
  "muscl-fused": { bindings: 9, stages: ["waveSpeeds", "timestep", "fusedStep"] }
};
var MAX_BATCH = 256;
var LOG_OFFSET = 16;
async function readShader(url) {
  if (url.protocol === "file:" && typeof process !== "undefined" && process.versions?.node) {
    const { readFile } = await import("fs/promises");
    return readFile(url, "utf8");
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Shader fetch failed: HTTP ${response.status}`);
  return response.text();
}
async function compileKernels(device2, scheme = "rusanov") {
  if (!SCHEMES.includes(scheme)) throw new RangeError("Unknown numerical scheme");
  const code = await readShader(new URL(`./shaders/${scheme}.wgsl`, import.meta.url));
  const module = device2.createShaderModule({ label: scheme, code });
  const info = await module.getCompilationInfo();
  const messages = Array.from(info.messages, (m) => ({ type: m.type, line: m.lineNum, message: m.message }));
  if (messages.some((m) => m.type === "error")) throw new Error(JSON.stringify(messages));
  const { bindings, stages } = LAYOUTS[scheme];
  const layout = device2.createBindGroupLayout({ entries: Array.from({ length: bindings }, (_, binding) => ({
    binding,
    visibility: GPUShaderStage.COMPUTE,
    buffer: { type: binding === 0 ? "uniform" : binding <= 2 ? "read-only-storage" : "storage" }
  })) });
  const pipelineLayout = device2.createPipelineLayout({ bindGroupLayouts: [layout] });
  const pipelines = {};
  for (const entryPoint of stages) {
    pipelines[entryPoint] = await device2.createComputePipelineAsync({
      label: entryPoint,
      layout: pipelineLayout,
      compute: { module, entryPoint }
    });
  }
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(code));
  return {
    device: device2,
    scheme,
    stages,
    layout,
    pipelines,
    messages,
    sha256: Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, "0")).join("")
  };
}
async function createSolver(device2, options, initial, kernels) {
  const scheme = kernels?.scheme ?? options.scheme ?? "rusanov";
  return (scheme === "muscl-fused" ? FusedMusclSolver : WebGpuSolver).create(device2, options, initial, kernels);
}
function f32Below(x) {
  const f = new Float32Array([x]), u = new Uint32Array(f.buffer);
  if (f[0] > x) u[0]--;
  return f[0];
}
function f32Bits(x) {
  return new Uint32Array(new Float32Array([x]).buffer)[0];
}
var GpuSolverBase = class {
  async init(device2, options, initial, compiled) {
    if (compiled.device !== device2) throw new Error("Kernels belong to a different GPU device");
    if (options.scheme && options.scheme !== compiled.scheme) throw new Error("Kernel scheme does not match options.scheme");
    if (options.tracer && compiled.scheme !== "muscl-fused") throw new RangeError("Scalar transport (tracer) requires the muscl-fused kernels");
    if (options.lowFroude && compiled.scheme === "rusanov") throw new RangeError("lowFroude applies to the MUSCL-Hancock/HLLC kernels");
    if (compiled.scheme !== "muscl-fused" && (options.eddyViscosity > 0 || options.smagorinsky > 0 || options.bedTurbulence > 0)) {
      throw new RangeError("The turbulence closure requires the muscl-fused kernels");
    }
    this.device = device2;
    this.kernels = compiled;
    this.config = configuration(options);
    this.buffers = [];
    this.time = 0;
    this.clock = [0, 0];
    this.ping = 0;
    this.busy = false;
    this.destroyed = false;
    this.sourceVolume = 0;
    this.stateEditVolume = 0;
    this.counters = { hlleFallbacks: 0, reconstructionFallbacks: 0, retries: 0 };
    const data = initialData(this.config, initial, Float32Array);
    const p = this.config;
    this.bedValues = data.bed;
    this.datum = data.datum;
    this.forcing = { manning: data.manning, source: data.source, sourceConcentration: data.sourceConcentration, solid: data.solid };
    this.discharge = sourceDischarge(p, this.forcing);
    this.maxSource = maxSource(this.forcing);
    this.sourceLimit = sourceLimitFor(p, this.maxSource);
    this.diffusionLimit = diffusionTimestepLimit(p);
    if (p.tracer) {
      this.bounds = tracerBounds(p, data);
      this.tracerSourceAmount = 0;
      this.tracerRate = tracerSourceRate(p, this.forcing);
    }
    for (const key of ["dx", "dy", "gravity", "cfl", "rain", "diffusivity"]) {
      const value = Math.fround(p[key]);
      if (!Number.isFinite(value) || p[key] > 0 && value <= 0) throw new RangeError(`${key} is not representable as positive f32`);
    }
    this.boundarySlots = 2 * (p.width + p.height);
    this.hydrographs = hydrographSegments(p, data.datum, data.solid, data.bed);
    this.hydroLimit = hydrographTimestepLimit(p, this.hydrographs);
    this.hydrographTable = hydrographTable(this.hydrographs);
    return data;
  }
  make(label2, size, usage) {
    const limits = this.device.limits;
    if (size > limits.maxBufferSize || usage & GPUBufferUsage.STORAGE && size > limits.maxStorageBufferBindingSize) {
      throw new RangeError(`${label2} exceeds adapter buffer limits`);
    }
    const buffer = this.device.createBuffer({ label: label2, size, usage });
    this.buffers.push(buffer);
    this.allocatedBytes = (this.allocatedBytes ?? 0) + size;
    return buffer;
  }
  async allocate(build) {
    this.device.pushErrorScope("validation");
    try {
      build();
    } catch (error) {
      this.destroy();
      throw error;
    } finally {
      const error = await this.device.popErrorScope();
      if (error && !this.destroyed) {
        this.destroy();
        throw new Error(error.message);
      }
    }
  }
  commonBuffers(state2) {
    const p = this.config, n = p.width * p.height;
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.states = [this.make("State A", n * 16, storage), this.make("State B", n * 16, storage)];
    this.cells = this.make("Cells [z,n,source,solid]", n * 16, storage);
    const accumulators = 2 * this.boundarySlots * 8;
    this.boundary = this.make("Boundary outflow and hydrographs", accumulators + this.hydrographTable.byteLength, storage);
    this.boundaryCheckpoint = this.make("Outflow checkpoint", accumulators, storage);
    this.boundaryReadback = this.make("Outflow readback", accumulators, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    this.stateReadback = this.make("State readback", n * 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    this.device.queue.writeBuffer(this.states[0], 0, state2);
    this.device.queue.writeBuffer(this.cells, 0, packCells(this.bedValues, this.forcing));
    this.device.queue.writeBuffer(this.boundary, accumulators, this.hydrographTable);
  }
  // parity: fused runner; otherwise words 10 and 11 carry the hydrograph clock (lo, hi). Words 12-15:
  // tracer flag, diffusivity and the concentration range (fused runner only).
  uniform(maxDt, parity = null) {
    const p = this.config;
    const uniform = new ArrayBuffer(128), u = new Uint32Array(uniform), f = new Float32Array(uniform);
    u.set([p.width, p.height, boundaryCode(p.boundaryX), boundaryCode(p.boundaryY)]);
    f.set([p.dx, p.dy, p.gravity, p.cfl, f32Below(Math.min(maxDt, this.sourceLimit, this.hydroLimit, this.diffusionLimit)), p.rain], 4);
    if (parity === null) {
      f[10] = this.clock[1];
      f[11] = this.clock[0];
    } else u[10] = parity;
    if (p.tracer) {
      u[12] = 1;
      f.set([p.diffusivity, this.bounds[0], this.bounds[1]], 13);
    }
    if (p.faultInjection) f.set([p.faultInjection.dt, p.faultInjection.time ?? 0], 16);
    if (p.lowFroude) u[18] = 1;
    f.set([p.eddyViscosity, p.smagorinsky, p.bedTurbulence, 1 / p.schmidt], 20);
    f.set(windStress(p), 24);
    if (p.settling) f.set([p.settling.velocity, p.settling.exponent], 26);
    f[28] = p.coriolis;
    if (!(f[8] > 0) || !Number.isFinite(f[8])) throw new RangeError("maxDt is outside the supported f32 range");
    return uniform;
  }
  assertAvailable() {
    if (this.destroyed) throw new Error("Solver has been destroyed");
    if (this.busy) throw new Error("Await the previous solver operation before starting another");
  }
  async exclusive(operation) {
    this.assertAvailable();
    this.busy = true;
    try {
      return await operation();
    } finally {
      this.busy = false;
    }
  }
  // Change wind, wind drag, Coriolis or settling between steps; they enter the next step's uniform
  // (model.mjs: updatedConfiguration). Turning settling on in a tracer run widens the concentration
  // range to 0, as at creation.
  setParameters(changes) {
    this.assertAvailable();
    if ("settling" in changes && changes.settling && this.kernels.scheme !== "muscl-fused") throw new RangeError("settling requires the muscl-fused kernels");
    this.config = updatedConfiguration(this.config, changes);
    if (this.config.tracer && this.config.settling) this.bounds = [Math.min(0, this.bounds[0]), this.bounds[1]];
  }
  // Replace the hydrograph series between steps: the same segments (edge, cells, kind), new times and
  // values on the solver clock. The table must fit the space allocated at creation.
  setHydrographs(hydrographs) {
    this.assertAvailable();
    const config = updatedConfiguration(this.config, { hydrographs });
    const data = hydrographSegments(config, this.datum, this.forcing.solid, this.bedValues);
    const table = hydrographTable(data);
    if (table.byteLength > this.hydrographTable.byteLength) {
      throw new RangeError(`hydrograph table grows from ${this.hydrographTable.byteLength} to ${table.byteLength} bytes; use at most as many points as at creation`);
    }
    this.config = config;
    this.hydrographs = data;
    this.hydroLimit = hydrographTimestepLimit(config, data);
    if (config.tracer) for (const s of config.hydrographs) this.bounds = [Math.min(this.bounds[0], s.concentration), Math.max(this.bounds[1], s.concentration)];
    this.device.queue.writeBuffer(this.boundary, 2 * this.boundarySlots * 8, table);
  }
  // Replace Manning n and/or per-cell source rates (m/s) between steps.
  setForcing(forcing) {
    this.assertAvailable();
    const current2 = {
      manning: forcing.manning ?? this.forcing.manning,
      source: forcing.source ?? this.forcing.source,
      ...this.config.tracer ? { sourceConcentration: forcing.sourceConcentration ?? this.forcing.sourceConcentration } : {}
    };
    this.forcing = forcingData(this.config, current2, Float32Array, this.forcing.solid);
    this.discharge = sourceDischarge(this.config, this.forcing);
    this.maxSource = maxSource(this.forcing);
    this.sourceLimit = sourceLimitFor(this.config, this.maxSource);
    this.device.queue.writeBuffer(this.cells, 0, packCells(this.bedValues, this.forcing));
    if (this.config.tracer) {
      const { source, sourceConcentration, solid } = this.forcing;
      for (let i = 0; i < solid.length; i++) if (!solid[i] && source[i] > 0) {
        this.bounds = [Math.min(this.bounds[0], sourceConcentration[i]), Math.max(this.bounds[1], sourceConcentration[i])];
      }
      this.tracerRate = tracerSourceRate(this.config, this.forcing);
      this.device.queue.writeBuffer(this.tracerSource, 0, this.forcing.sourceConcentration);
    }
  }
  // Sparse source update between steps: new rates (m/s) and, in tracer runs, optionally new source
  // concentrations for the listed cells (model.mjs: sourceUpdates). Only the records of those cells
  // are uploaded, and the inflow rate and the source timestep bound are updated from the changes,
  // so frequent small updates (moving storms, point inflows) cost O(changed cells).
  setSources(indices, rates, concentrations = void 0) {
    this.assertAvailable();
    const p = this.config, area = p.dx * p.dy;
    sourceUpdates(p, indices, rates, concentrations);
    const { source, sourceConcentration, solid } = this.forcing;
    let rescan = false;
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k], old = source[i], next = Math.fround(rates[k]);
      const oldC = sourceConcentration[i], nextC = concentrations === void 0 ? oldC : Math.fround(concentrations[k]);
      if (!solid[i]) {
        this.discharge += (next - old) * area;
        if (p.tracer) this.tracerRate += (next * nextC - old * oldC) * area;
        if (next < old && old === this.maxSource) rescan = true;
        else if (next > this.maxSource) this.maxSource = next;
        if (p.tracer && next > 0) this.bounds = [Math.min(this.bounds[0], nextC), Math.max(this.bounds[1], nextC)];
      }
      source[i] = next;
      sourceConcentration[i] = nextC;
    }
    if (rescan) this.maxSource = maxSource(this.forcing);
    this.sourceLimit = sourceLimitFor(p, this.maxSource);
    const cells = [...new Set(indices)].sort((a, b) => a - b);
    for (let start = 0; start < cells.length; ) {
      let end = start + 1;
      while (end < cells.length && cells[end] === cells[end - 1] + 1) end++;
      const first = cells[start], count = cells[end - 1] - first + 1, records = new Float32Array(4 * count);
      for (let j = 0; j < count; j++) {
        const i = first + j;
        records.set([this.bedValues[i], this.forcing.manning[i], source[i], solid[i]], 4 * j);
      }
      this.device.queue.writeBuffer(this.cells, 16 * first, records);
      if (p.tracer) this.device.queue.writeBuffer(this.tracerSource, 4 * first, sourceConcentration.subarray(first, first + count));
      start = end;
    }
  }
  // Replace the state [h, hu, hv, 0] per cell between steps (model.mjs: stateData), with the
  // concentration per cell in tracer runs (hotstarts, restored scenarios, batch runs). The previous
  // state is read back so the volume change (m³) can be kept in stateEditVolume.
  setState(state2, { concentration } = {}) {
    this.assertAvailable();
    const p = this.config;
    if (p.tracer && concentration === void 0) throw new RangeError("setState needs concentration in tracer runs");
    const next = new Float32Array(state2);
    const { tracer } = stateData(p, next, this.forcing.solid, concentration);
    return this.exclusive(async () => {
      const old = new Float32Array(await this.readBuffer(this.states[this.ping], this.stateReadback, this.stateReadback.size));
      let change = 0;
      for (let k = 0; k < next.length; k += 4) change += next[k] - old[k];
      this.stateEditVolume += change * p.dx * p.dy;
      this.device.queue.writeBuffer(this.states[this.ping], 0, next);
      if (p.tracer) {
        const packed = new Float32Array(2 * tracer.length);
        for (let i = 0; i < tracer.length; i++) {
          packed[2 * i] = tracer[i];
          if (next[4 * i] > 0) this.bounds = [Math.min(this.bounds[0], concentration[i]), Math.max(this.bounds[1], concentration[i])];
        }
        this.device.queue.writeBuffer(this.tracers[this.ping], 0, packed);
      }
    });
  }
  // State buffer the solver reads next (vec4<f32> [h, hu, hv, compensation] per cell). Between
  // operations a caller may also edit it on the GPU (see docs/API.md, "External state edits").
  get currentState() {
    return this.states[this.ping];
  }
  // Edit the bed (interactive terrain): `indices` are cells, `elevations` the new bed (m, in the
  // datum of the initial bed). Depths are kept, so the water surface moves with the bed. Solid
  // cells and nonfinite values are rejected; bounds derived at creation (hydrograph ghost speeds)
  // are not recomputed.
  setBed(indices, elevations) {
    this.assertAvailable();
    if (indices.length !== elevations.length) throw new RangeError("setBed needs one elevation per index");
    const n = this.config.width * this.config.height, record = new Float32Array(4);
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k];
      if (!Number.isInteger(i) || i < 0 || i >= n) throw new RangeError(`setBed: invalid cell ${i}`);
      if (!Number.isFinite(elevations[k])) throw new RangeError(`setBed: nonfinite elevation at cell ${i}`);
      if (this.forcing.solid[i]) throw new RangeError(`setBed: cell ${i} is solid`);
    }
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k];
      this.bedValues[i] = elevations[k] - this.datum;
      record.set([this.bedValues[i], this.forcing.manning[i], this.forcing.source[i], 0]);
      this.device.queue.writeBuffer(this.cells, 16 * i, record);
    }
  }
  async readBuffer(source, readback, size) {
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, readback, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ, 0, size);
    const copy = readback.getMappedRange(0, size).slice(0);
    readback.unmap();
    return copy;
  }
  readState() {
    return this.exclusive(async () => new Float32Array(
      await this.readBuffer(this.states[this.ping], this.stateReadback, this.stateReadback.size)
    ));
  }
  // Cumulative boundary outflow (positive outward) summed in f64: water volume (m³), or with
  // tracer = true the tracer amount (m³ times concentration).
  readBoundaryOutflow({ tracer = false } = {}) {
    return this.exclusive(async () => {
      const values = new Float32Array(await this.readBuffer(this.boundary, this.boundaryReadback, this.boundaryReadback.size));
      let total = 0;
      const start = tracer ? 2 * this.boundarySlots : 0;
      for (let k = start; k < start + 2 * this.boundarySlots; k += 2) total += values[k] - values[k + 1];
      return total;
    });
  }
  checkpoint(encoder) {
    encoder.copyBufferToBuffer(this.boundary, 0, this.boundaryCheckpoint, 0, this.boundaryCheckpoint.size);
  }
  restore(encoder) {
    encoder.copyBufferToBuffer(this.boundaryCheckpoint, 0, this.boundary, 0, this.boundaryCheckpoint.size);
  }
  accept(dt) {
    this.time += dt;
    this.clock = clockAdvance(this.clock, dt);
    this.sourceVolume += this.discharge * dt;
    if (this.config.tracer) this.tracerSourceAmount += this.tracerRate * dt;
  }
  // Integrate for `duration` seconds (or until maxSteps) with per-step cap maxDt.
  async advance(duration2, { maxDt = duration2, maxSteps = Infinity } = {}) {
    validateMaxDt(duration2);
    validateMaxDt(maxDt);
    const target = this.time + duration2, dts = [];
    while (dts.length < maxSteps && target - this.time > 1e-12 * Math.max(1, Math.abs(target))) {
      dts.push(await this.step(Math.min(maxDt, target - this.time)));
    }
    return { steps: dts.length, dts: Float64Array.from(dts), time: this.time };
  }
  destroy() {
    if (this.busy) throw new Error("Cannot destroy a solver during an operation");
    for (const buffer of this.buffers) buffer.destroy();
    this.destroyed = true;
  }
};
var WebGpuSolver = class _WebGpuSolver extends GpuSolverBase {
  static async create(device2, options, initial, kernels) {
    const compiled = kernels ?? await compileKernels(device2, options.scheme ?? "rusanov");
    if (compiled.scheme === "muscl-fused") throw new Error("Use FusedMusclSolver for muscl-fused kernels");
    const solver = new _WebGpuSolver();
    const { state: state2 } = await solver.init(device2, options, initial, compiled);
    const p = solver.config, n = p.width * p.height;
    const nx = (p.width + 1) * p.height, ny = p.width * (p.height + 1);
    solver.cellGroups = Math.ceil(n / 64);
    solver.faceGroups = Math.ceil(Math.max(nx, ny) / 64);
    if (solver.faceGroups > device2.limits.maxComputeWorkgroupsPerDimension) {
      throw new RangeError("Grid exceeds this runner's one-dimensional dispatch limit");
    }
    await solver.allocate(() => {
      const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      solver.params = solver.make("Numerics parameters", 128, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      solver.commonBuffers(state2);
      solver.fx = solver.make("X face fluxes", nx * 32, storage);
      solver.fy = solver.make("Y face fluxes", ny * 32, storage);
      solver.controlBytes = compiled.scheme === "rusanov" ? 16 : 32;
      solver.control = solver.make("Timestep and errors", solver.controlBytes, storage);
      solver.controlReadback = solver.make("Scalar readback", solver.controlBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      if (compiled.scheme !== "rusanov") solver.traces = solver.make("Predicted W/E/S/N traces", n * 64, storage);
      solver.groups = [0, 1].map((ping) => device2.createBindGroup({
        layout: compiled.layout,
        entries: [
          solver.params,
          solver.states[ping],
          solver.cells,
          solver.fx,
          solver.fy,
          solver.states[1 - ping],
          solver.control,
          ...solver.traces ? [solver.traces] : [],
          solver.boundary
        ].map((buffer, binding) => ({ binding, resource: { buffer } }))
      }));
    });
    return solver;
  }
  // timestamps: optional { querySet, beginningOfPassWriteIndex, endOfPassWriteIndex } written at
  // the start of the first pass and the end of the last pass of the step (GPU kernel time).
  step(maxDt, { timestamps } = {}) {
    validateMaxDt(maxDt);
    return this.exclusive(async () => {
      let cap = maxDt;
      for (let retry = 0; retry <= 8; retry++) {
        try {
          return await this._stepOnce(cap, timestamps);
        } catch (error) {
          if (this.kernels.scheme === "rusanov" || !error.retryable || retry === 8) throw error;
          cap = error.attemptDt / 2;
          this.counters.retries++;
        }
      }
    });
  }
  async _stepOnce(maxDt, timestamps) {
    const uniform = this.uniform(maxDt);
    this.device.pushErrorScope("validation");
    let scopeOpen = true;
    try {
      this.device.queue.writeBuffer(this.params, 0, uniform);
      const encoder = this.device.createCommandEncoder();
      encoder.clearBuffer(this.control);
      this.checkpoint(encoder);
      const stages = this.kernels.stages;
      for (const [index, name] of stages.entries()) {
        const groups = name === "timestep" ? 1 : name === "faceFluxes" ? this.faceGroups : this.cellGroups;
        const timestampWrites = !timestamps ? void 0 : index === 0 && index === stages.length - 1 ? timestamps : index === 0 ? { querySet: timestamps.querySet, beginningOfPassWriteIndex: timestamps.beginningOfPassWriteIndex } : index === stages.length - 1 ? { querySet: timestamps.querySet, endOfPassWriteIndex: timestamps.endOfPassWriteIndex } : void 0;
        const pass = encoder.beginComputePass({ label: name, timestampWrites });
        pass.setPipeline(this.kernels.pipelines[name]);
        pass.setBindGroup(0, this.groups[this.ping]);
        pass.dispatchWorkgroups(groups);
        pass.end();
      }
      encoder.copyBufferToBuffer(this.control, 0, this.controlReadback, 0, this.controlBytes);
      this.device.queue.submit([encoder.finish()]);
      await this.controlReadback.mapAsync(GPUMapMode.READ);
      const scalars = this.controlReadback.getMappedRange().slice(0);
      this.controlReadback.unmap();
      const dt = new Float32Array(scalars)[0], errorBits = new Uint32Array(scalars)[3];
      if (errorBits || !(dt > 0) || !Number.isFinite(dt)) {
        const restore = this.device.createCommandEncoder();
        this.restore(restore);
        this.device.queue.submit([restore.finish()]);
        const error = new Error(`GPU rejected step (error bits ${errorBits}); state/time unchanged`);
        error.retryable = (errorBits & ~5) === 0 && dt > 0 && Number.isFinite(dt);
        error.attemptDt = dt;
        throw error;
      }
      const validation = await this.device.popErrorScope();
      scopeOpen = false;
      if (validation) throw new Error(validation.message);
      this.ping = 1 - this.ping;
      this.accept(dt);
      if (this.traces) {
        this.counters.hlleFallbacks += new Uint32Array(scalars)[4];
        this.counters.reconstructionFallbacks += new Uint32Array(scalars)[5];
      }
      return dt;
    } finally {
      if (scopeOpen) await this.device.popErrorScope();
    }
  }
};
var FusedMusclSolver = class _FusedMusclSolver extends GpuSolverBase {
  static async create(device2, options, initial, kernels) {
    const compiled = kernels ?? await compileKernels(device2, "muscl-fused");
    if (compiled.scheme !== "muscl-fused") throw new Error("FusedMusclSolver requires muscl-fused kernels");
    if (device2.limits.maxComputeWorkgroupStorageSize < 16384 || device2.limits.maxComputeInvocationsPerWorkgroup < 256) {
      throw new RangeError("Adapter workgroup limits are below the fused kernel requirements");
    }
    const solver = new _FusedMusclSolver();
    const { state: state2, tracer } = await solver.init(device2, options, initial, compiled);
    const p = solver.config, n = p.width * p.height;
    const limit = device2.limits.maxComputeWorkgroupsPerDimension;
    solver.tileGroups = [Math.ceil(p.width / 16), Math.ceil(p.height / 16)];
    const speedGroups = Math.ceil(n / 256);
    solver.speedGroups = [Math.min(speedGroups, limit), Math.ceil(speedGroups / limit)];
    if (Math.max(...solver.tileGroups, solver.speedGroups[1]) > limit) throw new RangeError("Grid exceeds dispatch limits");
    solver.lastDt = 0;
    await solver.allocate(() => {
      const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      solver.params = [0, 1].map((k) => solver.make(`Parameters (parity ${k})`, 128, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST));
      solver.commonBuffers(state2);
      solver.stateCheckpoint = solver.make("State checkpoint", n * 16, storage);
      const tracerBytes = p.tracer ? n * 8 : 16;
      solver.tracers = [0, 1].map((k) => solver.make(`Tracer ${"AB"[k]}`, tracerBytes, storage));
      solver.tracerCheckpoint = solver.make("Tracer checkpoint", tracerBytes, storage);
      solver.tracerSource = solver.make("Source concentration", p.tracer ? Math.max(16, n * 4) : 16, storage);
      if (p.tracer) {
        const packed = new Float32Array(2 * n);
        for (let i = 0; i < n; i++) packed[2 * i] = tracer[i];
        device2.queue.writeBuffer(solver.tracers[0], 0, packed);
        device2.queue.writeBuffer(solver.tracerSource, 0, solver.forcing.sourceConcentration);
        solver.tracerReadback = solver.make("Tracer readback", n * 8, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      }
      solver.controlBytes = (LOG_OFFSET + MAX_BATCH) * 4;
      solver.control = solver.make("Timestep control and dt log", solver.controlBytes, storage);
      solver.controlReadback = solver.make("Control readback", solver.controlBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      solver.groups = [0, 1].map((ping) => device2.createBindGroup({
        layout: compiled.layout,
        entries: [
          solver.params[ping],
          solver.states[ping],
          solver.cells,
          solver.states[1 - ping],
          solver.control,
          solver.boundary,
          solver.tracers[ping],
          solver.tracers[1 - ping],
          solver.tracerSource
        ].map((buffer, binding) => ({ binding, resource: { buffer } }))
      }));
    });
    return solver;
  }
  // Records `count` steps (count <= MAX_BATCH) into `encoder`: checkpoint, one wave-speed pass,
  // count x (timestep, fusedStep), and a copy of the control words to the readback buffer.
  _record(encoder, remaining, maxDt, count, timestamps) {
    const start = this.ping, queue = this.device.queue;
    for (const parity of [0, 1]) queue.writeBuffer(this.params[parity], 0, this.uniform(maxDt, parity));
    const header = new Uint32Array(LOG_OFFSET);
    header[9] = f32Bits(f32Below(remaining));
    header[10] = 4294967295;
    header[13] = f32Bits(this.clock[0]);
    header[14] = f32Bits(this.clock[1]);
    queue.writeBuffer(this.control, 0, header);
    encoder.copyBufferToBuffer(this.states[start], 0, this.stateCheckpoint, 0, this.stateCheckpoint.size);
    if (this.config.tracer) encoder.copyBufferToBuffer(this.tracers[start], 0, this.tracerCheckpoint, 0, this.tracerCheckpoint.size);
    this.checkpoint(encoder);
    const pass = encoder.beginComputePass({ label: `fused batch x${count}`, timestampWrites: timestamps });
    const { waveSpeeds, timestep, fusedStep } = this.kernels.pipelines;
    pass.setPipeline(waveSpeeds);
    pass.setBindGroup(0, this.groups[start]);
    pass.dispatchWorkgroups(...this.speedGroups);
    let ping = start;
    for (let k = 0; k < count; k++) {
      pass.setBindGroup(0, this.groups[ping]);
      pass.setPipeline(timestep);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(fusedStep);
      pass.dispatchWorkgroups(...this.tileGroups);
      ping = 1 - ping;
    }
    pass.end();
    const bytes = (LOG_OFFSET + count) * 4;
    encoder.copyBufferToBuffer(this.control, 0, this.controlReadback, 0, bytes);
    return { start, end: ping, count, bytes };
  }
  // Reads the control words of a submitted record. Accepts its dts, or restores the checkpoint.
  async _finish({ start, end, count, bytes }) {
    await this.controlReadback.mapAsync(GPUMapMode.READ, 0, bytes);
    const words = new Uint32Array(this.controlReadback.getMappedRange(0, bytes).slice(0));
    this.controlReadback.unmap();
    const dts = new Float32Array(words.buffer, LOG_OFFSET * 4, count);
    const errorBits = words[5];
    if (errorBits) {
      const restore = this.device.createCommandEncoder();
      restore.copyBufferToBuffer(this.stateCheckpoint, 0, this.states[start], 0, this.stateCheckpoint.size);
      if (this.config.tracer) restore.copyBufferToBuffer(this.tracerCheckpoint, 0, this.tracers[start], 0, this.tracerCheckpoint.size);
      this.restore(restore);
      this.device.queue.submit([restore.finish()]);
      this.ping = start;
      const firstBad = words[10] < count ? words[10] : 0;
      return { ok: false, errorBits, firstBad, firstDt: dts[firstBad] };
    }
    this.ping = end;
    const accepted = [];
    for (const dt of dts) if (dt > 0) {
      this.accept(dt);
      accepted.push(dt);
    }
    this.counters.hlleFallbacks += words[6];
    this.counters.reconstructionFallbacks += words[7];
    if (accepted.length) this.lastDt = accepted.at(-1);
    return { ok: true, dts: accepted, finished: words[9] === 0 };
  }
  // One submitted batch. Returns accepted dts or a rejection.
  async _batch(remaining, maxDt, count, { timestamps } = {}) {
    this.device.pushErrorScope("validation");
    let scopeOpen = true;
    try {
      const encoder = this.device.createCommandEncoder();
      const record = this._record(encoder, remaining, maxDt, count, timestamps);
      this.device.queue.submit([encoder.finish()]);
      const result = await this._finish(record);
      const validation = await this.device.popErrorScope();
      scopeOpen = false;
      if (validation) throw new Error(validation.message);
      return result;
    } finally {
      if (scopeOpen) await this.device.popErrorScope();
    }
  }
  // Non-blocking stepping for render loops (for example an interactive viewer): records up to `steps` steps
  // toward time + duration into the caller's command encoder, which the caller submits with its
  // own work. `currentState` already names the buffer the steps will write, so later passes in
  // the same encoder can read it. Call resolve() after the submission and before any other
  // solver operation; it accepts the steps, or rolls back and redoes them with the retry policy.
  encode(encoder, { duration: duration2, maxDt = duration2, steps = 64 } = {}) {
    validateMaxDt(duration2);
    validateMaxDt(maxDt);
    if (!Number.isSafeInteger(steps) || steps < 1 || steps > MAX_BATCH) throw new RangeError(`steps must be in [1, ${MAX_BATCH}]`);
    this.assertAvailable();
    this.busy = true;
    this.pending = { ...this._record(encoder, duration2, maxDt, steps), duration: duration2, maxDt };
    this.ping = this.pending.end;
    return this.states[this.ping];
  }
  async resolve() {
    const pending = this.pending;
    if (!pending) return null;
    this.pending = null;
    let result;
    try {
      this.ping = pending.start;
      result = await this._finish(pending);
    } finally {
      this.busy = false;
    }
    if (result.ok) return { steps: result.dts.length, dts: Float64Array.from(result.dts), time: this.time, recovered: false };
    const replay = await this.advance(pending.duration, { maxDt: pending.maxDt, batch: pending.count, maxSteps: pending.count });
    return { ...replay, recovered: true };
  }
  // Buffer of [h c, compensation] pairs that the recorded steps write (tracer runs).
  get currentTracer() {
    return this.tracers[this.ping];
  }
  // Conserved tracer amount h c per cell (m), with the compensation folded in.
  readTracer() {
    if (!this.config.tracer) throw new Error("The solver was created without tracer: true");
    return this.exclusive(async () => {
      const pairs = new Float32Array(await this.readBuffer(this.tracers[this.ping], this.tracerReadback, this.tracerReadback.size));
      const amount = new Float32Array(pairs.length / 2);
      for (let i = 0; i < amount.length; i++) amount[i] = pairs[2 * i] - pairs[2 * i + 1];
      return amount;
    });
  }
  async _stepWithRetry(maxDt) {
    let cap = maxDt;
    for (let retry = 0; retry <= 8; retry++) {
      const result = await this._batch(cap, cap, 1);
      if (result.ok) {
        if (!result.dts.length) throw new Error("GPU accepted a zero timestep");
        return result.dts[0];
      }
      const retryable = (result.errorBits & ~5) === 0 && result.firstDt > 0 && Number.isFinite(result.firstDt);
      if (!retryable || retry === 8) {
        throw new Error(`GPU rejected step (error bits ${result.errorBits}); state/time unchanged`);
      }
      cap = result.firstDt / 2;
      this.counters.retries++;
    }
  }
  // Single accepted step, identical semantics to WebGpuSolver.step.
  step(maxDt) {
    validateMaxDt(maxDt);
    return this.exclusive(() => this._stepWithRetry(maxDt));
  }
  advance(duration2, { maxDt = duration2, batch = 64, maxSteps = Infinity, timestamps } = {}) {
    validateMaxDt(duration2);
    validateMaxDt(maxDt);
    if (!Number.isSafeInteger(batch) || batch < 1 || batch > MAX_BATCH) throw new RangeError(`batch must be in [1, ${MAX_BATCH}]`);
    return this.exclusive(async () => {
      const target = this.time + duration2, dts = [];
      let size = Math.min(batch, 16);
      while (dts.length < maxSteps && target - this.time > 1e-12 * Math.max(1, Math.abs(target))) {
        const remaining = target - this.time;
        if (this.lastDt > 0) size = Math.min(batch, Math.max(1, Math.ceil(remaining / Math.min(maxDt, this.lastDt) * 1.05) + 1));
        size = Math.min(size, maxSteps - dts.length);
        const result = await this._batch(remaining, maxDt, size, { timestamps });
        if (result.ok) {
          dts.push(...result.dts);
          if (result.finished && Math.abs(target - this.time) <= 1e-7 * Math.max(1, Math.abs(target))) break;
          continue;
        }
        if (result.firstBad > 0) {
          const prefix = await this._batch(remaining, maxDt, result.firstBad, { timestamps });
          if (!prefix.ok) throw new Error("Replay of a previously valid batch prefix failed");
          dts.push(...prefix.dts);
          if (prefix.finished) continue;
        }
        if (dts.length < maxSteps && target - this.time > 1e-12 * Math.max(1, Math.abs(target))) {
          dts.push(await this._stepWithRetry(Math.min(maxDt, target - this.time)));
        }
      }
      return { steps: dts.length, dts: Float64Array.from(dts), time: this.time };
    });
  }
};

// src/engine/FluxCell.ts
var DRY = 1e-3;
var MANNING_FLOOR = 1e-3;
var MANNING_DEFAULT = 0.035;
var BATCH = 256;
var CELL_STEPS_PER_SUBMIT = 15e7;
var manningValue = (n) => n > MANNING_FLOOR ? n : MANNING_DEFAULT;
var kernelCache = /* @__PURE__ */ new WeakMap();
function kernelsFor(device2) {
  let kernels = kernelCache.get(device2);
  if (!kernels) {
    kernels = compileKernels(device2, "muscl-fused");
    kernelCache.set(device2, kernels);
    kernels.catch(() => {
      if (kernelCache.get(device2) === kernels) kernelCache.delete(device2);
    });
  }
  return kernels;
}
var ADAPTER_WGSL = (
  /* wgsl */
  `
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
`
);
var FluxCell = class _FluxCell {
  host;
  device;
  solver = null;
  n;
  publishPipeline;
  writeBackPipeline;
  paramsBuffer;
  published;
  publishGroups = /* @__PURE__ */ new Map();
  writeBackGroups = /* @__PURE__ */ new Map();
  dispatch = [1, 1];
  useVelocityOnce = false;
  source;
  // per-cell rate uploaded [m/s]
  base;
  // uniform rain + rain grid [m/s]
  baseDirty = false;
  contributions = /* @__PURE__ */ new Map();
  // points and river sections [m/s]
  lastContributionCells = [];
  masked;
  // masked cells receive no rain
  rainUniform = 0;
  rainGrid = null;
  /** Mean timestep [s] of the last advance. */
  meanDt = 0;
  constructor(host) {
    this.host = host;
    this.device = host.device;
    this.n = host.width * host.height;
    this.source = new Float32Array(this.n);
    this.base = new Float32Array(this.n);
    this.masked = new Uint8Array(this.n);
  }
  /** Builds the solver from the engine's current state (depth, velocity if in m/s, terrain, Manning, mask). */
  static async create(host, velocityInMs) {
    const fc = new _FluxCell(host);
    await fc.build(velocityInMs);
    return fc;
  }
  async readBuffer(buffer, bytes) {
    const staging = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, bytes);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.destroy();
    return copy;
  }
  async build(velocityInMs) {
    const h = this.host, n = this.n, bytes = 4 * n;
    const [water, vx, vy, terrain2, manning, mask2] = await Promise.all([
      this.readBuffer(h.waterA, bytes),
      this.readBuffer(h.velX, bytes),
      this.readBuffer(h.velY, bytes),
      this.readBuffer(h.terrainBuffer, bytes),
      this.readBuffer(h.manningBuffer, bytes),
      this.readBuffer(h.maskBuffer, bytes)
    ]).then((list) => list.map((b, k) => k === 5 ? new Uint32Array(b) : new Float32Array(b)));
    const state2 = new Float32Array(4 * n);
    for (let i = 0; i < n; i++) {
      const d = water[i];
      if (!(d > 0) || mask2[i] !== 0) continue;
      state2[4 * i] = d;
      if (velocityInMs && d > DRY && Number.isFinite(vx[i]) && Number.isFinite(vy[i])) {
        state2[4 * i + 1] = d * vx[i];
        state2[4 * i + 2] = d * vy[i];
      }
    }
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(terrain2[i])) throw new Error(`FluxCell: nonfinite terrain at cell ${i}`);
      manning[i] = manningValue(manning[i]);
      this.masked[i] = mask2[i] !== 0 ? 1 : 0;
    }
    this.rebuildBase();
    this.source.set(this.base);
    const aspect2 = h.cellAspect > 0 ? h.cellAspect : 1;
    const kernels = await kernelsFor(this.device);
    this.solver = await createSolver(
      this.device,
      { width: h.width, height: h.height, dx: h.dx / Math.sqrt(aspect2), dy: h.dx * Math.sqrt(aspect2), boundaryX: "outflow", boundaryY: "outflow" },
      { state: state2, bed: terrain2, manning, source: this.source },
      kernels
    );
    const module = this.device.createShaderModule({ label: "FluxCell adapter", code: ADAPTER_WGSL });
    this.publishPipeline = this.device.createComputePipeline({ label: "FluxCell publish", layout: "auto", compute: { module, entryPoint: "publish" } });
    this.writeBackPipeline = this.device.createComputePipeline({ label: "FluxCell write-back", layout: "auto", compute: { module, entryPoint: "writeBack" } });
    this.paramsBuffer = this.device.createBuffer({ label: "FluxCell adapter params", size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.published = this.device.createBuffer({ label: "FluxCell published depth", size: 4 * n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const groups = Math.ceil(n / 256), limit = this.device.limits.maxComputeWorkgroupsPerDimension;
    this.dispatch = [Math.min(groups, limit), Math.ceil(groups / limit)];
    this.writeParams(2);
    this.pass(this.publishPipeline);
    this.writeParams(0);
  }
  writeParams(mode2) {
    this.device.queue.writeBuffer(this.paramsBuffer, 0, new Uint32Array([this.n, mode2, this.dispatch[0] * 256, 0]));
  }
  // One bind group per pipeline and FluxCell state buffer (it ping-pongs two); publish does not read the mask.
  group(pipeline, state2) {
    const writeBack = pipeline === this.writeBackPipeline, cache = writeBack ? this.writeBackGroups : this.publishGroups;
    let group = cache.get(state2);
    if (!group) {
      const h = this.host, size = 4 * this.n;
      const entries = [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: { buffer: state2 } },
        { binding: 2, resource: { buffer: h.waterA, size } },
        { binding: 3, resource: { buffer: h.velX, size } },
        { binding: 4, resource: { buffer: h.velY, size } },
        { binding: 5, resource: { buffer: this.published } }
      ];
      if (writeBack) entries.push({ binding: 6, resource: { buffer: h.maskBuffer, size } });
      group = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
      cache.set(state2, group);
    }
    return group;
  }
  pass(pipeline) {
    const encoder = this.device.createCommandEncoder({ label: `FluxCell ${pipeline.label}` });
    const p = encoder.beginComputePass({ label: pipeline.label });
    p.setPipeline(pipeline);
    p.setBindGroup(0, this.group(pipeline, this.solver.currentState));
    p.dispatchWorkgroups(...this.dispatch);
    p.end();
    this.device.queue.submit([encoder.finish()]);
  }
  /** The next write-back takes velocities from velX/velY (they were written with the depth). */
  markVelocityWritten() {
    this.useVelocityOnce = true;
  }
  setManning(manning) {
    this.solver?.setForcing({ manning: Float32Array.from(manning, manningValue) });
  }
  /** Uniform rain [m/s] plus an optional per-cell rain grid [m/s]; masked cells receive none. */
  setRain(uniform, grid2) {
    const u = Math.max(0, uniform || 0);
    if (u === this.rainUniform && grid2 === this.rainGrid) return;
    this.rainUniform = u;
    this.rainGrid = grid2;
    this.baseDirty = true;
  }
  rebuildBase() {
    for (let i = 0; i < this.n; i++) {
      const g = this.rainGrid ? this.rainGrid[i] : 0;
      this.base[i] = this.masked[i] ? 0 : Math.max(0, this.rainUniform + (Number.isFinite(g) ? g : 0));
    }
  }
  /** Point and river-section inflows as per-cell rates [m/s] (summed per cell). */
  setContributions(rates) {
    this.contributions = rates;
  }
  applyForcing() {
    const solver = this.solver;
    if (this.baseDirty) {
      this.rebuildBase();
      this.baseDirty = false;
      const full = Float32Array.from(this.base);
      for (const [i, r] of this.contributions) full[i] += r;
      this.source.set(full);
      solver.setForcing({ source: full });
      this.lastContributionCells = [...this.contributions.keys()];
      return;
    }
    const indices = [], rates = [];
    const touched = new Set(this.contributions.keys());
    for (const i of this.lastContributionCells) touched.add(i);
    for (const i of touched) {
      const rate = Math.fround(this.base[i] + (this.contributions.get(i) ?? 0));
      if (rate !== this.source[i]) {
        indices.push(i);
        rates.push(rate);
        this.source[i] = rate;
      }
    }
    this.lastContributionCells = [...this.contributions.keys()];
    if (indices.length) solver.setSources(indices, rates);
  }
  /** Advances exactly `seconds` of simulated time; returns the steps taken and the time advanced. */
  async advance(seconds) {
    if (!this.solver) throw new Error("FluxCell: no solver");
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
    const solver = this.solver;
    return {
      time: solver.time,
      sourceVolume: solver.sourceVolume,
      stateEditVolume: solver.stateEditVolume ?? 0,
      outflow: await solver.readBoundaryOutflow()
    };
  }
  destroy() {
    if (this.solver && !this.solver.destroyed) this.solver.destroy();
    this.solver = null;
    this.paramsBuffer?.destroy();
    this.published?.destroy();
    this.publishGroups.clear();
    this.writeBackGroups.clear();
  }
};

// src/engine/solvers.ts
var SOLVERS = {
  "fluxcell": { label: "FluxCell (MUSCL-Hancock / HLLC, second order)", shader: null },
  "lax-friedrichs": { label: "Local Lax-Friedrichs (Rusanov)", shader: "lax-friedrichs.wgsl" },
  "diffusive-wave": { label: "Diffusive wave (zero inertia)", shader: "diffusive-wave.wgsl" },
  "diffusive-wave-manning": { label: "Diffusive wave with Manning friction (local inertial)", shader: "diffusive-wave-manning.wgsl" },
  "kinematic-wave": { label: "Kinematic wave (upwind)", shader: "kinematic-wave-upwind.wgsl" },
  "relaxed-diffusion": { label: "Relaxed diffusion (no friction, screening)", shader: "relaxed-diffusion.wgsl" },
  "slope-proportional": { label: "Slope-proportional transfer", shader: "fast-gravity-driven.wgsl" }
};
var SOLVER_NAMES = Object.keys(SOLVERS);
function isSolverName(name) {
  return typeof name === "string" && Object.prototype.hasOwnProperty.call(SOLVERS, name);
}
var CFL_SOLVERS = /* @__PURE__ */ new Set([
  "lax-friedrichs",
  "diffusive-wave-manning",
  "diffusive-wave",
  "kinematic-wave",
  "relaxed-diffusion",
  "slope-proportional"
]);

// src/engine/Engine.ts
var WG = 16;
var EXCLUDED = 2;
var MAX_BATCH2 = 256;
var CELL_STEPS_PER_SUBMIT2 = 1e8;
var MAX_INJECT = 65536;
var INJECT_WGSL = (
  /* wgsl */
  `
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
}`
);
var MAXIMA_WGSL = (
  /* wgsl */
  `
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
}`
);
var GATHER_WGSL = (
  /* wgsl */
  `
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
}`
);
var DT_LOG_WGSL = (
  /* wgsl */
  `
struct Params { dt: f32, dx: f32, width: f32, height: f32, gravity: f32, diffusion: f32, minHeight: f32,
                sx: f32, sy: f32, rate: f32, pad0: f32, alphaMaxGlobal: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> log: array<f32>;
@compute @workgroup_size(1) fn main() {
    let a = params.alphaMaxGlobal;
    let k = u32(log[0]);
    log[k + 1u] = select(params.dt, min(params.dt, 0.45 * params.dx / (a + 1e-8)), a > 1e-8);
    log[0] = f32(k + 1u);
}`
);
var Engine = class _Engine {
  device;
  width;
  height;
  dx;
  cellAspect;
  gravity;
  // GPU state (exposed for zero-copy use; waterA holds the current depth whenever no advance is running).
  terrainBuffer;
  waterA;
  waterB;
  velX;
  velY;
  manningBuffer;
  maskBuffer;
  maxDepthBuffer = null;
  maxSpeedBuffer = null;
  terrain;
  mask;
  solverName;
  fluxcell = null;
  pingPong = 0;
  time = 0;
  rainUniform = 0;
  // [m/s]
  rainGrid = null;
  hasRainGrid = false;
  sources = [];
  dtGuess = null;
  sourcesDirty = true;
  injectCount = 0;
  injectPrepared = -1;
  // simulated time the injection arrays were last filled for
  paramsBuffer;
  rainGridBuffer;
  alphaBuffer;
  alphaParams;
  srcIdx;
  srcRate;
  cpuIdx = new Uint32Array(MAX_INJECT);
  cpuRate = new Float32Array(MAX_INJECT);
  paramsScratch = new Float32Array(12);
  physics = null;
  // face discharges of the local inertial scheme (two slots of qx | qy), allocated only while it is the solver
  faceQ = null;
  faceSlot = null;
  faceDummy = null;
  inject;
  rain;
  reduce;
  dtLog;
  maximaPass = null;
  staging = null;
  constructor(device2, o) {
    this.device = device2;
    this.width = o.width;
    this.height = o.height;
    this.dx = o.dx;
    this.cellAspect = o.cellAspect && o.cellAspect > 0 ? o.cellAspect : 1;
    this.gravity = o.gravity ?? 9.81;
    this.terrain = new Float32Array(o.terrain);
    this.mask = o.mask ? Uint8Array.from(o.mask, (v) => v ? EXCLUDED : 0) : new Uint8Array(o.width * o.height);
    this.solverName = o.solver ?? "fluxcell";
  }
  static async create(device2, o) {
    const n = o.width * o.height;
    if (o.terrain.length !== n) throw new Error(`terrain has ${o.terrain.length} values, expected ${n}`);
    if (o.mask && o.mask.length !== n) throw new Error(`mask has ${o.mask.length} values, expected ${n}`);
    if (!(o.dx > 0)) throw new Error("dx must be > 0");
    if (o.solver && !isSolverName(o.solver)) throw new Error(`unknown solver ${o.solver}`);
    const need = 8 * n;
    if (need > device2.limits.maxStorageBufferBindingSize || need > device2.limits.maxBufferSize)
      throw new Error(`grid of ${n} cells needs ${need} B buffers; the device allows ${device2.limits.maxStorageBufferBindingSize} B (request the adapter limits: see requestDevice())`);
    const e = new _Engine(device2, o);
    for (let i = 0; i < n; i++) if (!Number.isFinite(e.terrain[i])) {
      e.terrain[i] = 0;
      e.mask[i] = EXCLUDED;
    }
    await e.init(!!o.trackMaxima);
    return e;
  }
  // ── setup ──────────────────────────────────────────────────────────────────────────────────
  storage(label2, data) {
    const size = typeof data === "number" ? data : data.byteLength;
    const b = this.device.createBuffer({ label: label2, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    if (typeof data !== "number") this.device.queue.writeBuffer(b, 0, data);
    return b;
  }
  async init(trackMaxima) {
    const d = this.device, n = this.width * this.height, bytes = 4 * n;
    this.paramsBuffer = d.createBuffer({ label: "params", size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.terrainBuffer = this.storage("terrain", this.terrain);
    this.waterA = this.storage("waterA", bytes);
    this.waterB = this.storage("waterB", bytes);
    this.velX = this.storage("velX", 2 * bytes);
    this.velY = this.storage("velY", 2 * bytes);
    this.manningBuffer = this.storage("manning", new Float32Array(n).fill(0.035));
    this.maskBuffer = this.storage("mask", Uint32Array.from(this.mask));
    this.rainGridBuffer = this.storage("rainGrid", bytes);
    this.alphaBuffer = this.storage("alphaMax", 4);
    this.alphaParams = d.createBuffer({ label: "alphaParams", size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(this.alphaParams, 0, new Float32Array([this.width, this.height, this.gravity, 0]));
    this.srcIdx = this.storage("srcIdx", 4 * MAX_INJECT);
    this.srcRate = this.storage("srcRate", 4 * MAX_INJECT);
    const both = (layout, entries) => [d.createBindGroup({ layout, entries: entries(this.waterA, this.waterB) }), d.createBindGroup({ layout, entries: entries(this.waterB, this.waterA) })];
    const injectPipeline = d.createComputePipeline({ label: "inject", layout: "auto", compute: { module: d.createShaderModule({ code: INJECT_WGSL }), entryPoint: "main" } });
    this.inject = { pipeline: injectPipeline, groups: null };
    const rainPipeline = d.createComputePipeline({ label: "rain", layout: "auto", compute: { module: d.createShaderModule({ code: SHADERS["rainfall.wgsl"] }), entryPoint: "main" } });
    this.rain = { pipeline: rainPipeline, groups: both(rainPipeline.getBindGroupLayout(0), (w) => [
      { binding: 0, resource: { buffer: this.paramsBuffer } },
      { binding: 1, resource: { buffer: w } },
      { binding: 2, resource: { buffer: this.rainGridBuffer } },
      { binding: 3, resource: { buffer: this.maskBuffer } }
    ]) };
    const reducePipeline = d.createComputePipeline({ label: "alpha-max", layout: "auto", compute: { module: d.createShaderModule({ code: SHADERS["alpha-max-reduce.wgsl"] }), entryPoint: "main" } });
    this.reduce = { pipeline: reducePipeline, groups: both(reducePipeline.getBindGroupLayout(0), (w) => [
      { binding: 0, resource: { buffer: this.alphaParams } },
      { binding: 1, resource: { buffer: w } },
      { binding: 2, resource: { buffer: this.velX } },
      { binding: 3, resource: { buffer: this.velY } },
      { binding: 4, resource: { buffer: this.alphaBuffer } }
    ]) };
    const logBytes = 4 * (MAX_BATCH2 + 1);
    const logBuffer = this.storage("dtLog", logBytes);
    const logPipeline = d.createComputePipeline({ label: "dt-log", layout: "auto", compute: { module: d.createShaderModule({ code: DT_LOG_WGSL }), entryPoint: "main" } });
    this.dtLog = {
      pipeline: logPipeline,
      buffer: logBuffer,
      bytes: logBytes,
      readback: d.createBuffer({ label: "dtLog readback", size: logBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      group: d.createBindGroup({ layout: logPipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: { buffer: logBuffer } }
      ] })
    };
    if (trackMaxima) this.enableMaxima();
    await this.applySolver(this.solverName, true);
  }
  buildPhysics(shader) {
    const d = this.device, ro = "read-only-storage";
    const layout = d.createBindGroupLayout({ label: "physics", entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: ro } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: ro } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: ro } },
      { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: ro } },
      { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }
    ] });
    const n = this.width * this.height;
    if (!this.faceSlot) {
      const mk = (s) => {
        const b = d.createBuffer({ label: `faceSlot${s}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        d.queue.writeBuffer(b, 0, new Uint32Array([s, n, 0, 0]));
        return b;
      };
      this.faceSlot = [mk(0), mk(1)];
      this.faceDummy = this.storage("faceDummy", 16);
    }
    const inertial = shader === "diffusive-wave-manning.wgsl";
    if (inertial && !this.faceQ) this.faceQ = this.storage("faceQ", 16 * n);
    if (!inertial && this.faceQ) {
      this.faceQ.destroy();
      this.faceQ = null;
    }
    const faces = this.faceQ ?? this.faceDummy;
    const pipeline = d.createComputePipeline({
      label: shader,
      layout: d.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: d.createShaderModule({ label: shader, code: SHADERS[shader] }), entryPoint: "main" }
    });
    const group = (a, b) => d.createBindGroup({ layout, entries: [
      { binding: 0, resource: { buffer: this.paramsBuffer } },
      { binding: 1, resource: { buffer: this.terrainBuffer } },
      { binding: 2, resource: { buffer: a } },
      { binding: 3, resource: { buffer: b } },
      { binding: 4, resource: { buffer: this.velX } },
      { binding: 5, resource: { buffer: this.velY } },
      { binding: 6, resource: { buffer: this.manningBuffer } },
      { binding: 7, resource: { buffer: this.maskBuffer } },
      { binding: 8, resource: { buffer: this.faceSlot[a === this.waterA ? 0 : 1] } },
      { binding: 9, resource: { buffer: faces } }
    ] });
    this.physics = { pipeline, groups: [group(this.waterA, this.waterB), group(this.waterB, this.waterA)] };
  }
  /** Starts tracking the per-cell maximum depth and speed on the GPU (from now on). */
  enableMaxima() {
    if (this.maximaPass) return;
    const d = this.device, n = this.width * this.height;
    this.maxDepthBuffer = this.storage("maxDepth", 4 * n);
    this.maxSpeedBuffer = this.storage("maxSpeed", 4 * n);
    const params = d.createBuffer({ label: "maxima params", size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const pipeline = d.createComputePipeline({ label: "maxima", layout: "auto", compute: { module: d.createShaderModule({ code: MAXIMA_WGSL }), entryPoint: "main" } });
    const g = (w) => d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: params } },
      { binding: 1, resource: { buffer: w } },
      { binding: 2, resource: { buffer: this.velX, size: 4 * n } },
      { binding: 3, resource: { buffer: this.velY, size: 4 * n } },
      { binding: 4, resource: { buffer: this.maxDepthBuffer } },
      { binding: 5, resource: { buffer: this.maxSpeedBuffer } }
    ] });
    this.maximaPass = { pipeline, params, groups: [g(this.waterA), g(this.waterB)] };
  }
  // ── solver ─────────────────────────────────────────────────────────────────────────────────
  get solver() {
    return this.solverName;
  }
  /** Velocity buffers hold m/s (FluxCell, lax-friedrichs) rather than per-step depth fluxes. */
  get batchCap() {
    return Math.max(1, Math.min(MAX_BATCH2, Math.floor(CELL_STEPS_PER_SUBMIT2 / (this.width * this.height))));
  }
  get velocityInMs() {
    return this.solverName === "fluxcell" || CFL_SOLVERS.has(this.solverName);
  }
  async setSolver(name) {
    if (!isSolverName(name)) throw new Error(`unknown solver ${name}`);
    if (name !== this.solverName) await this.applySolver(name, false);
  }
  async applySolver(name, first) {
    const wasInMs = first ? true : this.velocityInMs, wasFluxCell = !!this.fluxcell;
    this.solverName = name;
    this.buildPhysics(SOLVERS[name].shader ?? "lax-friedrichs.wgsl");
    this.device.queue.writeBuffer(this.velX, 4 * this.width * this.height, new Float32Array(this.width * this.height));
    if (this.fluxcell && name !== "fluxcell") {
      this.fluxcell.destroy();
      this.fluxcell = null;
    }
    if (name === "fluxcell") {
      this.fluxcell?.destroy();
      if (this.pingPong === 1) {
        const enc = this.device.createCommandEncoder();
        enc.copyBufferToBuffer(this.waterB, 0, this.waterA, 0, 4 * this.width * this.height);
        this.device.queue.submit([enc.finish()]);
      }
      this.fluxcell = await FluxCell.create(this, wasInMs);
      this.pingPong = 0;
    } else if (CFL_SOLVERS.has(name) && !wasInMs && !wasFluxCell) {
      const zeros = new Float32Array(2 * this.width * this.height);
      this.device.queue.writeBuffer(this.velX, 0, zeros);
      this.device.queue.writeBuffer(this.velY, 0, zeros);
    }
    this.dtGuess = null;
  }
  // ── inputs ─────────────────────────────────────────────────────────────────────────────────
  /** Manning's n: one value, or one per cell. */
  setManning(n) {
    const N = this.width * this.height;
    const map = typeof n === "number" ? new Float32Array(N).fill(n) : n;
    if (map.length !== N) throw new Error(`manning has ${map.length} values, expected ${N}`);
    this.device.queue.writeBuffer(this.manningBuffer, 0, map);
    this.fluxcell?.setManning(map);
  }
  /** Writes depth [m] (and optionally velocity [m/s]) as the current state. */
  writeState(h, u = null, v = null) {
    const N = this.width * this.height, q = this.device.queue;
    if (h.length !== N) throw new Error(`depth has ${h.length} values, expected ${N}`);
    q.writeBuffer(this.pingPong === 1 ? this.waterB : this.waterA, 0, h);
    if (u) q.writeBuffer(this.velX, 0, u);
    if (v) q.writeBuffer(this.velY, 0, v);
    if (u || v) this.fluxcell?.markVelocityWritten();
  }
  /** Uniform rain [m/s] over the active cells. */
  setRain(rate) {
    this.rainUniform = Math.max(0, rate || 0);
  }
  /** Per-cell rain [m/s] (row-major), added to the uniform rate; null removes it. */
  setRainGrid(rate) {
    if (rate && rate.length !== this.width * this.height) throw new Error(`rain grid has ${rate.length} values, expected ${this.width * this.height}`);
    this.rainGrid = rate ? new Float32Array(rate) : null;
    this.hasRainGrid = !!rate;
    if (rate) this.device.queue.writeBuffer(this.rainGridBuffer, 0, this.rainGrid);
  }
  /** Point inflow [m3/s] spread over the cells within `radius` cells of (col, row). */
  addPointInflow(id, col, row, rate, radius = 0) {
    this.removeSource(id);
    const cells = [], r = Math.max(0, Math.round(radius)), cx = Math.round(col), cy = Math.round(row);
    for (let dy = -r; dy <= r; dy++) for (let dx2 = -r; dx2 <= r; dx2++) {
      const x = cx + dx2, y = cy + dy;
      if (dx2 * dx2 + dy * dy <= r * r && x >= 0 && x < this.width && y >= 0 && y < this.height && !this.mask[y * this.width + x]) cells.push(y * this.width + x);
    }
    if (!cells.length) throw new Error(`point inflow ${id}: no active cell at (${col}, ${row})`);
    this.sources.push({ id, kind: "point", cells, rate });
    this.sourcesDirty = true;
  }
  /**
   * River inflow along a line from (col0, row0) to (col1, row1): discharge [m3/s], constant or a hydrograph (t [s] from
   * now, q [m3/s]), spread evenly over the line's active cells as a source. Cells within four cells of an open edge are
   * left out when the line has others.
   */
  addRiverInflow(id, col0, row0, col1, row1, discharge) {
    this.removeSource(id);
    const W2 = this.width, H2 = this.height, raw = [];
    const dxL = Math.abs(col1 - col0), dyL = Math.abs(row1 - row0), sx = col0 < col1 ? 1 : -1, sy = row0 < row1 ? 1 : -1;
    let err = dxL - dyL, cx = Math.round(col0), cy = Math.round(row0);
    const ex = Math.round(col1), ey = Math.round(row1);
    for (let k = 0; k < 1 << 16; k++) {
      if (cx >= 0 && cx < W2 && cy >= 0 && cy < H2) raw.push([cx, cy]);
      if (cx === ex && cy === ey) break;
      const e2 = 2 * err;
      if (e2 > -dyL) {
        err -= dyL;
        cx += sx;
      }
      if (e2 < dxL) {
        err += dxL;
        cy += sy;
      }
    }
    const EDGE = 4, active = ([x, y]) => !this.mask[y * W2 + x];
    let keep = raw.filter(([x, y]) => x >= EDGE && x < W2 - EDGE && y >= EDGE && y < H2 - EDGE && active([x, y]));
    if (!keep.length) keep = raw.filter(active);
    if (!keep.length) throw new Error(`river inflow ${id}: the line has no active cell`);
    const hydro = Array.isArray(discharge) ? discharge.map((p) => ({ t: p.t, q: p.q })).sort((a, b) => a.t - b.t) : null;
    this.sources.push({ id, kind: "river", cells: keep.map(([x, y]) => y * W2 + x), q: Array.isArray(discharge) ? 0 : discharge, hydrograph: hydro, t0: this.time });
    this.sourcesDirty = true;
  }
  /** Removes an inflow by id. */
  removeSource(id) {
    const s = this.sources.find((x) => x.id === id);
    if (!s) return;
    this.sources = this.sources.filter((x) => x !== s);
    this.sourcesDirty = true;
  }
  get inflowIds() {
    return this.sources.map((s) => s.id);
  }
  riverQ(s, t) {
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
  get t() {
    return this.time;
  }
  /**
   * Advances exactly `seconds` of simulated time on the GPU and waits for it; nothing is read back. Forcing
   * (hydrographs) is taken at the interval's midpoint, so call it with intervals short against the hydrograph.
   */
  async advance(seconds) {
    if (!(seconds > 0)) return { steps: 0, advanced: 0 };
    const tMid = this.time + seconds / 2;
    let result;
    if (this.fluxcell) {
      this.fluxcell.setRain(this.rainUniform, this.hasRainGrid ? this.rainGrid : null);
      this.fluxcell.setContributions(this.contributions(tMid));
      result = await this.fluxcell.advance(seconds);
    } else {
      result = await this.advanceLogged(seconds, tMid);
    }
    if (this.maximaPass) this.updateMaxima();
    this.time += seconds;
    return result;
  }
  // Point and river inflows as per-cell rates [m/s] (FluxCell).
  contributions(t) {
    const rates = /* @__PURE__ */ new Map(), area = this.dx * this.dx;
    const add = (i, r) => {
      if (r > 0 && Number.isFinite(r)) rates.set(i, (rates.get(i) ?? 0) + r);
    };
    for (const s of this.sources) {
      if (s.kind === "point") for (const i of s.cells) add(i, s.rate / s.cells.length / area);
      else {
        const Q = this.riverQ(s, t);
        for (const i of s.cells) add(i, Q / (s.cells.length * area));
      }
    }
    return rates;
  }
  // CFL schemes (lax-friedrichs, local inertial, kinematic wave): batches of K substeps at dt = remaining / K; each substep takes min(dt, CFL dt) on the GPU and logs
  // it, and the time advanced is the sum of the logged dts, so the interval ends exactly. K follows the dt the previous
  // batch took.
  async advanceLogged(seconds, tMid) {
    let remaining = seconds, steps = 0, guess = this.dtGuess ?? seconds;
    for (let guard = 0; remaining > 1e-9 * Math.max(1, seconds); guard++) {
      if (guard > 1e6) throw new Error("advance: no progress");
      const K = Math.min(this.batchCap, Math.max(1, Math.ceil(remaining / guess)));
      const dt = Math.fround(remaining / K);
      if (!(dt > 0)) break;
      this.encodeBatch(dt, K, tMid, true);
      const taken = await this.readDtLog(K);
      let sum = 0, limited = false;
      for (const x of taken) {
        sum += x;
        if (x < dt) limited = true;
      }
      if (!(sum > 0)) throw new Error("advance: the solver took no time (non-finite state?)");
      remaining -= sum;
      steps += K;
      guess = limited ? sum / K : 2 * dt;
    }
    this.dtGuess = guess;
    return { steps, advanced: seconds - remaining };
  }
  // Fills the injection arrays (a depth rate [m/s] per cell, at the hydrograph time t) and uploads them.
  prepareInjection(t) {
    const area = this.dx * this.dx;
    let k = 0;
    for (const s of this.sources) {
      const rate = (s.kind === "point" ? s.rate : this.riverQ(s, t)) / (s.cells.length * area);
      if (!(rate > 0)) continue;
      for (const i of s.cells) {
        if (k >= MAX_INJECT) break;
        this.cpuIdx[k] = i;
        this.cpuRate[k] = rate;
        k++;
      }
    }
    if (!k) {
      this.injectCount = 0;
      return;
    }
    const q = this.device.queue;
    q.writeBuffer(this.srcIdx, 0, this.cpuIdx, 0, k);
    q.writeBuffer(this.srcRate, 0, this.cpuRate, 0, k);
    if (k !== this.injectCount || !this.inject.groups) {
      const d = this.device, layout = this.inject.pipeline.getBindGroupLayout(0), s = 4 * k;
      const g = (w) => d.createBindGroup({ layout, entries: [
        { binding: 0, resource: { buffer: this.srcIdx, size: s } },
        { binding: 1, resource: { buffer: this.srcRate, size: s } },
        { binding: 2, resource: { buffer: w } },
        { binding: 3, resource: { buffer: this.paramsBuffer } }
      ] });
      this.inject.groups = [g(this.waterA), g(this.waterB)];
    }
    this.injectCount = k;
  }
  // One submission of K substeps: (rain grid) -> (wave-speed reduction, dt log) -> physics -> injection.
  encodeBatch(dt, K, t, logged) {
    const d = this.device, q = d.queue;
    if (this.sourcesDirty || this.injectPrepared !== t) {
      this.prepareInjection(t);
      this.injectPrepared = t;
      this.sourcesDirty = false;
    }
    const p = this.paramsScratch;
    p[0] = dt;
    p[1] = this.dx;
    p[2] = this.width;
    p[3] = this.height;
    p[4] = this.gravity;
    p[5] = 1;
    p[6] = 1e-3;
    p[7] = 0;
    p[8] = 0;
    p[9] = this.rainUniform;
    p[10] = this.pingPong;
    p[11] = 0;
    q.writeBuffer(this.paramsBuffer, 0, p);
    const gx = Math.ceil(this.width / WG), gy = Math.ceil(this.height / WG);
    const encoder = d.createCommandEncoder({ label: "batch" });
    if (logged) encoder.clearBuffer(this.dtLog.buffer, 0, 4);
    let pass = encoder.beginComputePass({ label: "batch" });
    for (let s = 0; s < K; s++) {
      if (logged) {
        pass.end();
        encoder.clearBuffer(this.alphaBuffer, 0, 4);
        const r = encoder.beginComputePass({ label: "alpha-max" });
        r.setPipeline(this.reduce.pipeline);
        r.setBindGroup(0, this.reduce.groups[this.pingPong]);
        r.dispatchWorkgroups(gx, gy);
        r.end();
        encoder.copyBufferToBuffer(this.alphaBuffer, 0, this.paramsBuffer, 44, 4);
        pass = encoder.beginComputePass({ label: "substep" });
        pass.setPipeline(this.dtLog.pipeline);
        pass.setBindGroup(0, this.dtLog.group);
        pass.dispatchWorkgroups(1);
      }
      if (this.hasRainGrid) {
        pass.setPipeline(this.rain.pipeline);
        pass.setBindGroup(0, this.rain.groups[this.pingPong]);
        pass.dispatchWorkgroups(gx, gy);
      }
      pass.setPipeline(this.physics.pipeline);
      pass.setBindGroup(0, this.physics.groups[this.pingPong]);
      pass.dispatchWorkgroups(gx, gy);
      this.pingPong ^= 1;
      if (this.injectCount > 0) {
        pass.setPipeline(this.inject.pipeline);
        pass.setBindGroup(0, this.inject.groups[this.pingPong]);
        pass.dispatchWorkgroups(Math.ceil(this.injectCount / 64));
      }
    }
    pass.end();
    if (logged) encoder.copyBufferToBuffer(this.dtLog.buffer, 0, this.dtLog.readback, 0, this.dtLog.bytes);
    q.submit([encoder.finish()]);
  }
  async readDtLog(expected) {
    const rb = this.dtLog.readback;
    await rb.mapAsync(GPUMapMode.READ);
    const words = new Float32Array(rb.getMappedRange().slice(0, 4 * (expected + 1)));
    rb.unmap();
    if (words[0] !== expected) throw new Error(`advance: ${words[0]} substeps logged, ${expected} expected`);
    return Array.from(words.subarray(1, expected + 1));
  }
  updateMaxima() {
    const m = this.maximaPass, d = this.device;
    d.queue.writeBuffer(m.params, 0, new Uint32Array([this.width, this.height, this.velocityInMs ? 1 : 0, 0]));
    const enc = d.createCommandEncoder({ label: "maxima" });
    const pass = enc.beginComputePass();
    pass.setPipeline(m.pipeline);
    pass.setBindGroup(0, m.groups[this.pingPong]);
    pass.dispatchWorkgroups(Math.ceil(this.width / WG), Math.ceil(this.height / WG));
    pass.end();
    d.queue.submit([enc.finish()]);
  }
  // ── reading ────────────────────────────────────────────────────────────────────────────────
  /** The buffer holding the current depth. */
  get depthBuffer() {
    return this.pingPong === 1 ? this.waterB : this.waterA;
  }
  // schemes that ping-pong their fluxes keep the current ones in the second slot after an odd substep
  get velOffset() {
    return 0;
  }
  ensureStaging() {
    if (this.staging) return this.staging;
    const bytes = 4 * this.width * this.height, mk = (label2) => this.device.createBuffer({ label: label2, size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    return this.staging = { h: mk("read depth"), u: mk("read velX"), v: mk("read velY") };
  }
  async read(buffers, sources) {
    const bytes = 4 * this.width * this.height, enc = this.device.createCommandEncoder({ label: "read" });
    sources.forEach(([b, off], k) => enc.copyBufferToBuffer(b, off, buffers[k], 0, bytes));
    this.device.queue.submit([enc.finish()]);
    return Promise.all(buffers.map(async (b) => {
      await b.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(b.getMappedRange().slice(0));
      b.unmap();
      return a;
    }));
  }
  /** Depth [m] of every cell. */
  async readDepth() {
    const s = this.ensureStaging();
    return (await this.read([s.h], [[this.depthBuffer, 0]]))[0];
  }
  /** Depth [m] and velocity of every cell. */
  async readState() {
    const s = this.ensureStaging(), off = this.velOffset;
    const [h, u, v] = await this.read([s.h, s.u, s.v], [[this.depthBuffer, 0], [this.velX, off], [this.velY, off]]);
    return { h, u, v };
  }
  /** Depth and velocity at a list of cells (row-major indices), gathered on the GPU: [h, u, v] per cell. */
  async sample(cells) {
    const d = this.device, n = cells.length;
    if (!n) return new Float32Array(0);
    if (!this.gather || this.gather.n < n) {
      this.gather?.cells.destroy();
      this.gather?.out.destroy();
      this.gather?.rb.destroy();
      const cap = Math.max(64, n);
      const pipeline = this.gather?.pipeline ?? d.createComputePipeline({ label: "gather", layout: "auto", compute: { module: d.createShaderModule({ code: GATHER_WGSL }), entryPoint: "main" } });
      this.gather = {
        n: cap,
        pipeline,
        params: this.gather?.params ?? d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
        cells: d.createBuffer({ size: 4 * cap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
        out: d.createBuffer({ size: 12 * cap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
        rb: d.createBuffer({ size: 12 * cap, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      };
    }
    const g = this.gather, N = this.width * this.height;
    d.queue.writeBuffer(g.cells, 0, Uint32Array.from(cells, (c) => Math.min(Math.max(0, c | 0), N - 1)));
    d.queue.writeBuffer(g.params, 0, new Uint32Array([this.velOffset / 4, n, 0, 0]));
    const group = d.createBindGroup({ layout: g.pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: g.cells } },
      { binding: 1, resource: { buffer: this.depthBuffer } },
      { binding: 2, resource: { buffer: this.velX } },
      { binding: 3, resource: { buffer: this.velY } },
      { binding: 4, resource: { buffer: g.out } },
      { binding: 5, resource: { buffer: g.params } }
    ] });
    const enc = d.createCommandEncoder({ label: "sample" });
    const pass = enc.beginComputePass();
    pass.setPipeline(g.pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(n / 64));
    pass.end();
    enc.copyBufferToBuffer(g.out, 0, g.rb, 0, 12 * n);
    d.queue.submit([enc.finish()]);
    await g.rb.mapAsync(GPUMapMode.READ, 0, 12 * n);
    const out = new Float32Array(g.rb.getMappedRange(0, 12 * n).slice(0));
    g.rb.unmap();
    return out;
  }
  gather = null;
  /** Per-cell maximum depth [m] and speed [m/s] since enableMaxima() (or trackMaxima at creation). */
  async maxima() {
    if (!this.maxDepthBuffer || !this.maxSpeedBuffer) throw new Error("maxima are not tracked: create with trackMaxima or call enableMaxima()");
    const s = this.ensureStaging();
    const [depth, speed] = await this.read([s.h, s.u], [[this.maxDepthBuffer, 0], [this.maxSpeedBuffer, 0]]);
    return { depth, speed };
  }
  /** FluxCell's water budget [m3] (boundary outflow, source volume); null under the other schemes. */
  async budget() {
    return this.fluxcell ? this.fluxcell.budget() : null;
  }
  /** Mean FluxCell timestep [s] of the last advance (0 under the other schemes). */
  get meanDt() {
    return this.fluxcell?.meanDt ?? 0;
  }
  dispose() {
    this.fluxcell?.destroy();
    this.fluxcell = null;
    for (const b of [
      this.paramsBuffer,
      this.terrainBuffer,
      this.waterA,
      this.waterB,
      this.velX,
      this.velY,
      this.manningBuffer,
      this.maskBuffer,
      this.faceQ,
      this.faceSlot?.[0],
      this.faceSlot?.[1],
      this.faceDummy,
      this.rainGridBuffer,
      this.alphaBuffer,
      this.alphaParams,
      this.srcIdx,
      this.srcRate,
      this.dtLog?.buffer,
      this.dtLog?.readback,
      this.maxDepthBuffer,
      this.maxSpeedBuffer,
      this.maximaPass?.params,
      this.staging?.h,
      this.staging?.u,
      this.staging?.v,
      this.gather?.params,
      this.gather?.cells,
      this.gather?.out,
      this.gather?.rb
    ]) b?.destroy();
    this.staging = null;
    this.gather = null;
  }
};

// src/Simulation.ts
var Simulation = class _Simulation {
  /** The GPU engine (buffers, low-level controls). */
  engine;
  width;
  height;
  /** Equal-area cell size [m] and aspect dy/dx. */
  dx;
  cellAspect;
  bbox;
  constructor(engine, bbox) {
    this.engine = engine;
    this.width = engine.width;
    this.height = engine.height;
    this.dx = engine.dx;
    this.cellAspect = engine.cellAspect;
    this.bbox = bbox;
  }
  static async create(device2, o) {
    const d = o.dem;
    const engine = await Engine.create(device2, {
      terrain: d.terrain,
      width: d.width,
      height: d.height,
      dx: d.dx,
      cellAspect: d.cellAspect,
      mask: d.mask,
      solver: o.solver ?? "fluxcell",
      trackMaxima: o.trackMaxima
    });
    if (o.manning !== void 0) engine.setManning(o.manning);
    if (o.depth) engine.writeState(o.depth);
    return new _Simulation(engine, "bbox" in d ? d.bbox : null);
  }
  // ── geometry ───────────────────────────────────────────────────────────────────────────────
  /** Cell [col, row] holding raster coordinates (x, y) (the terrain's own CRS). */
  cellAt(x, y) {
    if (!this.bbox) throw new Error("the terrain has no georeferencing: use cell indices");
    const [w, s, e, n] = this.bbox;
    return [Math.floor((x - w) / (e - w) * this.width), Math.floor((n - y) / (n - s) * this.height)];
  }
  /** Row-major index of [col, row]. */
  index([col, row]) {
    return row * this.width + col;
  }
  // ── inputs ─────────────────────────────────────────────────────────────────────────────────
  get solver() {
    return this.engine.solver;
  }
  setSolver(name) {
    return this.engine.setSolver(name);
  }
  setManning(n) {
    this.engine.setManning(n);
  }
  setDepth(h) {
    this.engine.writeState(h);
  }
  /** Uniform rain [mm/h]. */
  setRain(mmPerHour) {
    this.engine.setRain(mmPerHour / 36e5);
  }
  /** Per-cell rain [mm/h] (row-major), added to the uniform rate; null removes it. */
  setRainGrid(mmPerHour) {
    this.engine.setRainGrid(mmPerHour ? mmPerHour.map((v) => v / 36e5) : null);
  }
  /** Point inflow [m3/s] at a cell, spread over `radius` cells. */
  addPointInflow(id, [col, row], rate, radius = 0) {
    this.engine.addPointInflow(id, col, row, rate, radius);
  }
  /** River inflow along the line between two cells: constant discharge [m3/s] or a hydrograph (t [s] from now, q [m3/s]). */
  addRiverInflow(id, from, to, discharge) {
    this.engine.addRiverInflow(id, from[0], from[1], to[0], to[1], discharge);
  }
  removeInflow(id) {
    this.engine.removeSource(id);
  }
  // ── running ────────────────────────────────────────────────────────────────────────────────
  /** Simulated time [s]. */
  get t() {
    return this.engine.t;
  }
  /** Advances `seconds` on the GPU (no readback). */
  advance(seconds) {
    return this.engine.advance(seconds);
  }
  /** Runs `total` seconds in intervals of `interval`, calling onInterval after each (nothing is read back unless it asks). */
  async run(total, interval, onInterval) {
    let left = total;
    while (left > 1e-9) {
      const dt = Math.min(interval, left);
      const r = await this.engine.advance(dt);
      left -= dt;
      await onInterval?.({ t: this.engine.t, steps: r.steps });
    }
  }
  // ── reading ────────────────────────────────────────────────────────────────────────────────
  readDepth() {
    return this.engine.readDepth();
  }
  readState() {
    return this.engine.readState();
  }
  /** Depth and velocity at cells ([col, row] or row-major indices), gathered on the GPU: one { h, u, v } per cell. */
  async sample(cells) {
    const raw = await this.engine.sample(cells.map((c) => typeof c === "number" ? c : this.index(c)));
    return cells.map((_, k) => ({ h: raw[3 * k], u: raw[3 * k + 1], v: raw[3 * k + 2] }));
  }
  maxima() {
    return this.engine.maxima();
  }
  budget() {
    return this.engine.budget();
  }
  dispose() {
    this.engine.dispose();
  }
};

// src/dem/geotiff.ts
var T = {
  width: 256,
  height: 257,
  bps: 258,
  compression: 259,
  predictor: 317,
  stripOffsets: 273,
  rowsPerStrip: 278,
  stripBytes: 279,
  tileWidth: 322,
  tileLength: 323,
  tileOffsets: 324,
  tileBytes: 325,
  sampleFormat: 339,
  spp: 277,
  planar: 284,
  pixelScale: 33550,
  tiepoint: 33922,
  geoKeys: 34735,
  noData: 42113
};
async function readGeoTIFF(input) {
  const buf = input instanceof Uint8Array ? input.buffer.slice(input.byteOffset, input.byteOffset + input.byteLength) : input;
  const dv = new DataView(buf);
  const le = dv.getUint16(0) === 18761;
  if (!le && dv.getUint16(0) !== 19789) throw new Error("not a TIFF file");
  const magic = dv.getUint16(2, le);
  if (magic === 43) throw new Error("BigTIFF is not supported; convert with gdal_translate -co BIGTIFF=NO");
  if (magic !== 42) throw new Error("not a TIFF file");
  const typeSize = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8 };
  const tags = /* @__PURE__ */ new Map();
  const ifd = dv.getUint32(4, le), n = dv.getUint16(ifd, le);
  for (let k = 0; k < n; k++) {
    const e = ifd + 2 + 12 * k, tag = dv.getUint16(e, le), type = dv.getUint16(e + 2, le), count = dv.getUint32(e + 4, le);
    const size = (typeSize[type] ?? 1) * count, off = size <= 4 ? e + 8 : dv.getUint32(e + 8, le);
    if (type === 2) {
      let s = "";
      for (let j = 0; j < count; j++) {
        const c = dv.getUint8(off + j);
        if (c) s += String.fromCharCode(c);
      }
      tags.set(tag, s);
      continue;
    }
    const vals = [];
    for (let j = 0; j < count; j++) {
      const o = off + j * (typeSize[type] ?? 1);
      vals.push(type === 3 ? dv.getUint16(o, le) : type === 4 ? dv.getUint32(o, le) : type === 12 ? dv.getFloat64(o, le) : type === 11 ? dv.getFloat32(o, le) : type === 8 ? dv.getInt16(o, le) : type === 9 ? dv.getInt32(o, le) : type === 16 ? Number(dv.getBigUint64(o, le)) : dv.getUint8(o));
    }
    tags.set(tag, vals);
  }
  const num = (t, d) => {
    const v = tags.get(t);
    return Array.isArray(v) ? v[0] : d;
  };
  const arr = (t) => {
    const v = tags.get(t);
    return Array.isArray(v) ? v : null;
  };
  const W2 = num(T.width), H2 = num(T.height);
  const bps = num(T.bps, 1), fmt = num(T.sampleFormat, 1), compression = num(T.compression, 1), predictor = num(T.predictor, 1);
  if ((num(T.spp, 1) ?? 1) !== 1) throw new Error("only single-band rasters are read");
  if (![1, 5, 8, 32946].includes(compression)) throw new Error(`TIFF compression ${compression} is not supported (none, LZW, Deflate are)`);
  const bytesPer = bps / 8;
  const tiled = tags.has(T.tileOffsets);
  const bw = tiled ? num(T.tileWidth) : W2, bh = tiled ? num(T.tileLength) : Math.min(num(T.rowsPerStrip, H2), H2);
  const offsets = arr(tiled ? T.tileOffsets : T.stripOffsets), counts = arr(tiled ? T.tileBytes : T.stripBytes);
  const across = Math.ceil(W2 / bw);
  const out = new Float32Array(W2 * H2);
  for (let b = 0; b < offsets.length; b++) {
    let raw = new Uint8Array(buf, offsets[b], counts[b]);
    if (compression === 5) raw = lzwDecode(raw);
    else if (compression === 8 || compression === 32946) raw = await inflate(raw);
    const rows = tiled ? bh : Math.min(bh, H2 - b * bh), cols = bw;
    const block = new Uint8Array(raw);
    if (predictor === 2) undoHorizontal(block, rows, cols, bytesPer, le);
    else if (predictor === 3) undoFloat(block, rows, cols, bytesPer);
    const bdv = new DataView(block.buffer, block.byteOffset, block.byteLength);
    const sampleLE = predictor === 3 ? true : le;
    const x0 = tiled ? b % across * bw : 0, y0 = tiled ? Math.floor(b / across) * bh : b * bh;
    for (let r = 0; r < rows; r++) {
      const y = y0 + r;
      if (y >= H2) break;
      for (let c = 0; c < cols; c++) {
        const x = x0 + c;
        if (x >= W2) continue;
        const o = (r * cols + c) * bytesPer;
        if (o + bytesPer > block.length) continue;
        out[y * W2 + x] = sample(bdv, o, bps, fmt, sampleLE);
      }
    }
  }
  const scale = arr(T.pixelScale), tie = arr(T.tiepoint);
  if (!scale || !tie) throw new Error("no georeferencing (ModelPixelScale / ModelTiepoint)");
  const keys2 = arr(T.geoKeys) ?? [];
  let point = false, epsg = null, geographic = false;
  for (let k = 4; k + 3 < keys2.length; k += 4) {
    const id = keys2[k], val = keys2[k + 3];
    if (id === 1025 && val === 2) point = true;
    if (id === 1024) geographic = val === 2;
    if ((id === 2048 || id === 3072) && val !== 32767) epsg = val;
  }
  const [sx, sy] = scale;
  let west = tie[3] - tie[0] * sx, north = tie[4] + tie[1] * sy;
  if (point) {
    west -= sx / 2;
    north += sy / 2;
  }
  const nd = tags.get(T.noData), noData = typeof nd === "string" && Number.isFinite(parseFloat(nd)) ? parseFloat(nd) : null;
  return {
    data: out,
    width: W2,
    height: H2,
    bbox: [west, north - H2 * sy, west + W2 * sx, north],
    pixelSize: [sx, sy],
    noData,
    epsg,
    geographic: geographic || epsg === 4326 || epsg === 4269
  };
}
function sample(dv, o, bps, fmt, le) {
  if (fmt === 3) return bps === 64 ? dv.getFloat64(o, le) : dv.getFloat32(o, le);
  if (fmt === 2) return bps === 8 ? dv.getInt8(o) : bps === 16 ? dv.getInt16(o, le) : dv.getInt32(o, le);
  return bps === 8 ? dv.getUint8(o) : bps === 16 ? dv.getUint16(o, le) : dv.getUint32(o, le);
}
async function inflate(data) {
  const DS = globalThis.DecompressionStream;
  if (!DS) throw new Error("Deflate needs DecompressionStream (browsers, Node >= 18)");
  const stream = new Blob([data]).stream().pipeThrough(new DS("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
function lzwDecode(input) {
  let out = new Uint8Array(Math.max(1024, input.length * 4)), len = 0;
  const emit = (e) => {
    if (len + e.length > out.length) {
      const g = new Uint8Array(Math.max(out.length * 2, len + e.length));
      g.set(out);
      out = g;
    }
    out.set(e, len);
    len += e.length;
  };
  let dict = [], bitPos = 0, width = 9, prev = null;
  const reset = () => {
    dict = [];
    for (let i = 0; i < 256; i++) dict.push(Uint8Array.of(i));
    dict.push(new Uint8Array(0), new Uint8Array(0));
    width = 9;
    prev = null;
  };
  const read = () => {
    let v = 0;
    for (let k = 0; k < width; k++) {
      const byte = input[bitPos + k >> 3];
      if (byte === void 0) return 257;
      v = v << 1 | byte >> 7 - (bitPos + k & 7) & 1;
    }
    bitPos += width;
    return v;
  };
  reset();
  for (; ; ) {
    const code = read();
    if (code === 257) break;
    if (code === 256) {
      reset();
      continue;
    }
    let entry;
    if (code < dict.length) {
      entry = dict[code];
      if (prev) {
        const e = new Uint8Array(prev.length + 1);
        e.set(prev);
        e[prev.length] = entry[0];
        dict.push(e);
      }
    } else if (prev) {
      entry = new Uint8Array(prev.length + 1);
      entry.set(prev);
      entry[prev.length] = prev[0];
      dict.push(entry);
    } else break;
    emit(entry);
    prev = entry;
    if (dict.length + 1 >= 1 << width && width < 12) width++;
  }
  return out.subarray(0, len);
}
function undoHorizontal(b, rows, cols, bytes, le) {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  for (let r = 0; r < rows; r++) for (let c = 1; c < cols; c++) {
    const o = (r * cols + c) * bytes, p = o - bytes;
    if (o + bytes > b.length) return;
    if (bytes === 1) b[o] = b[o] + b[p] & 255;
    else if (bytes === 2) dv.setUint16(o, dv.getUint16(o, le) + dv.getUint16(p, le) & 65535, le);
    else dv.setUint32(o, dv.getUint32(o, le) + dv.getUint32(p, le) >>> 0, le);
  }
}
function undoFloat(b, rows, cols, bytes) {
  const rowLen = cols * bytes, tmp = new Uint8Array(rowLen);
  for (let r = 0; r < rows; r++) {
    const row = b.subarray(r * rowLen, (r + 1) * rowLen);
    if (row.length < rowLen) return;
    for (let i = 1; i < rowLen; i++) row[i] = row[i] + row[i - 1] & 255;
    tmp.set(row);
    for (let c = 0; c < cols; c++) for (let k = 0; k < bytes; k++) row[c * bytes + k] = tmp[(bytes - 1 - k) * cols + c];
  }
}

// src/dem/prepare.ts
function cellSize(r) {
  const [px, py] = r.pixelSize;
  if (!r.geographic && px >= 0.1) return { dx: px, dy: py };
  const lat = (r.bbox[1] + r.bbox[3]) / 2 * Math.PI / 180;
  const mLat = 111132.92 - 559.82 * Math.cos(2 * lat) + 1.175 * Math.cos(4 * lat);
  const mLon = 111412.84 * Math.cos(lat) - 93.5 * Math.cos(3 * lat);
  return { dx: px * mLon, dy: py * mLat };
}
function prepareDEM(input, opts = {}) {
  const { data, width: W2, height: H2 } = input;
  const N = W2 * H2;
  if (data.length !== N) throw new Error(`elevation has ${data.length} values, expected ${N}`);
  let dx2 = opts.dx, dy = opts.dy ?? opts.dx;
  if ("pixelSize" in input && !(dx2 > 0)) ({ dx: dx2, dy } = cellSize(input));
  if (!(dx2 > 0) || !(dy > 0)) throw new Error("cell size unknown: pass dx (and dy) for arrays without georeferencing");
  const nd = opts.noData !== void 0 ? opts.noData : "noData" in input ? input.noData : null;
  const mask2 = new Uint8Array(N), z = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const v = data[i];
    if (!Number.isFinite(v) || nd !== null && Math.abs(v - nd) < 1e-4 || v < -1e4 || v > 9e3) {
      mask2[i] = 1;
      continue;
    }
    z[i] = v;
  }
  const size = Math.sqrt(dx2 * dy);
  const filled = { cells: 0, volume: 0 };
  if (opts.fill === "full") priorityFlood(z, mask2, W2, H2, filled, dx2 * dy);
  return { terrain: z, mask: mask2, width: W2, height: H2, dx: size, cellAspect: dy / dx2, filled, bbox: "bbox" in input ? input.bbox : null };
}
function priorityFlood(z, mask2, W2, H2, stats, area) {
  const N = W2 * H2, EPS = 1e-4;
  const key = new Float32Array(N), idx = new Int32Array(N);
  let size = 0;
  const push = (e, i) => {
    let k = size++;
    key[k] = e;
    idx[k] = i;
    while (k > 0) {
      const p = k - 1 >> 1;
      if (key[p] <= key[k]) break;
      const te = key[p];
      key[p] = key[k];
      key[k] = te;
      const ti = idx[p];
      idx[p] = idx[k];
      idx[k] = ti;
      k = p;
    }
  };
  const popInto = (o) => {
    o.e = key[0];
    o.i = idx[0];
    size--;
    if (size > 0) {
      key[0] = key[size];
      idx[0] = idx[size];
      let k = 0;
      for (; ; ) {
        let s = k;
        const l = 2 * k + 1, r = l + 1;
        if (l < size && key[l] < key[s]) s = l;
        if (r < size && key[r] < key[s]) s = r;
        if (s === k) break;
        const te = key[k];
        key[k] = key[s];
        key[s] = te;
        const ti = idx[k];
        idx[k] = idx[s];
        idx[s] = ti;
        k = s;
      }
    }
  };
  const done = new Uint8Array(N);
  for (let y = 0; y < H2; y++) for (let x = 0; x < W2; x++) {
    const i = y * W2 + x;
    if ((x === 0 || y === 0 || x === W2 - 1 || y === H2 - 1) && !mask2[i]) {
      done[i] = 1;
      push(z[i], i);
    }
  }
  for (let i = 0; i < N; i++) {
    if (!mask2[i] || done[i]) continue;
    const x = i % W2, y = i / W2 | 0;
    for (const j of [x > 0 ? i - 1 : -1, x < W2 - 1 ? i + 1 : -1, y > 0 ? i - W2 : -1, y < H2 - 1 ? i + W2 : -1])
      if (j >= 0 && !mask2[j] && !done[j]) {
        done[j] = 1;
        push(z[j], j);
      }
  }
  const cur = { e: 0, i: 0 };
  while (size > 0) {
    popInto(cur);
    const x = cur.i % W2, y = cur.i / W2 | 0;
    for (let d = 0; d < 4; d++) {
      const nx = d === 0 ? x - 1 : d === 1 ? x + 1 : x, ny = d === 2 ? y - 1 : d === 3 ? y + 1 : y;
      if (nx < 0 || ny < 0 || nx >= W2 || ny >= H2) continue;
      const j = ny * W2 + nx;
      if (done[j] || mask2[j]) continue;
      const v = Math.max(z[j], cur.e + EPS);
      if (v > z[j]) {
        stats.cells++;
        stats.volume += (v - z[j]) * area;
        z[j] = v;
      }
      done[j] = 1;
      push(v, j);
    }
  }
}

// src/device.ts
async function requestDevice(opts = {}) {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) throw new Error("WebGPU is not available here");
  const adapter = await gpu.requestAdapter({ powerPreference: opts.powerPreference ?? "high-performance" });
  if (!adapter) throw new Error("no WebGPU adapter");
  const l = adapter.limits;
  return adapter.requestDevice({
    requiredFeatures: [...adapter.features],
    requiredLimits: {
      maxStorageBufferBindingSize: l.maxStorageBufferBindingSize,
      maxBufferSize: l.maxBufferSize,
      maxStorageBuffersPerShaderStage: l.maxStorageBuffersPerShaderStage,
      maxComputeWorkgroupsPerDimension: l.maxComputeWorkgroupsPerDimension
    }
  });
}

// examples/browser/data/nola-uptown.json
var nola_uptown_default = { name: "Uptown New Orleans", widthM: 893.3, heightM: 821.9, dem: { cols: 106, rows: 86, dxM: 8.933, dyM: 10.273, margin: 3, z: [-1.29, -1.4, -1.48, -1.46, -1.3, -1.24, -1.35, -1.45, -1.29, -0.99, -0.87, -0.98, -1.14, -1.24, -1.24, -1.3, -1.29, -1.27, -1.27, -1.35, -1.51, -1.52, -1.48, -1.53, -1.56, -1.51, -1.43, -1.34, -1.25, -1.19, -1.2, -1.14, -1.25, -1.29, -1.33, -1.41, -1.62, -1.44, -1.16, -1.13, -1.48, -1.73, -1.71, -1.65, -1.62, -1.64, -1.6, -1.62, -1.68, -1.72, -1.74, -1.73, -1.75, -1.63, -1.54, -1.5, -1.47, -1.56, -1.58, -1.49, -1.44, -1.43, -1.43, -1.62, -1.72, -1.54, -1.42, -1.31, -1.28, -1.32, -1.34, -1.46, -1.65, -1.51, -1.38, -1.4, -1.54, -1.64, -1.79, -2, -1.98, -1.68, -1.47, -1.4, -1.37, -1.36, -1.42, -1.6, -1.83, -1.67, -1.61, -1.9, -1.76, -1.46, -1.45, -1.69, -1.74, -1.48, -1.22, -1.25, -1.15, -1.04, -1.1, -1.11, -1.11, -1.07, -1.11, -1.26, -1.43, -1.44, -1.48, -1.46, -1.47, -1.39, -1.2, -1, -1.01, -1.09, -1.16, -1.2, -1.18, -1.23, -1.25, -1.31, -1.31, -1.4, -1.43, -1.39, -1.34, -1.31, -1.57, -1.66, -1.45, -1.29, -1.22, -1.19, -1.22, -1.19, -1.25, -1.33, -1.4, -1.46, -1.66, -1.45, -1.08, -1.04, -1.36, -1.47, -1.41, -1.32, -1.3, -1.35, -1.36, -1.43, -1.5, -1.51, -1.47, -1.59, -1.83, -1.63, -1.41, -1.29, -1.28, -1.36, -1.44, -1.39, -1.34, -1.39, -1.43, -1.58, -1.69, -1.49, -1.36, -1.3, -1.3, -1.31, -1.35, -1.41, -1.61, -1.66, -1.45, -1.4, -1.59, -1.66, -1.79, -1.95, -2, -1.82, -1.53, -1.43, -1.37, -1.35, -1.36, -1.46, -1.76, -1.76, -1.5, -1.73, -1.87, -1.48, -1.28, -1.43, -1.69, -1.65, -1.45, -1.37, -1.11, -1.1, -1.1, -1.16, -1.1, -1.07, -1.16, -1.37, -1.24, -1.25, -1.44, -1.47, -1.43, -1.35, -1.28, -1.13, -1.09, -1.18, -1.12, -1.12, -1.08, -1.15, -1.08, -1.08, -1.31, -1.36, -1.3, -1.19, -1.24, -1.29, -1.53, -1.64, -1.48, -1.4, -1.33, -1.32, -1.35, -1.27, -1.26, -1.28, -1.37, -1.44, -1.66, -1.48, -0.87, -0.87, -1.29, -1.29, -1.09, -0.99, -1.06, -1.22, -1.32, -1.41, -1.45, -1.42, -1.43, -1.56, -1.81, -1.61, -1.35, -1.3, -1.28, -1.29, -1.36, -1.35, -1.36, -1.43, -1.48, -1.56, -1.66, -1.54, -1.47, -1.43, -1.42, -1.4, -1.37, -1.32, -1.55, -1.76, -1.52, -1.36, -1.54, -1.7, -1.66, -1.77, -1.99, -1.94, -1.65, -1.46, -1.38, -1.35, -1.35, -1.41, -1.62, -1.82, -1.58, -1.54, -1.84, -1.54, -1.29, -1.42, -1.59, -1.72, -1.66, -1.46, -1.31, -1.23, -1.21, -1.27, -1.23, -1.14, -1.43, -1.48, -1.28, -1.27, -1.43, -1.43, -1.37, -1.45, -1.37, -1.25, -1.21, -1.15, -1.12, -1.11, -1.04, -0.99, -1.03, -1.21, -1.33, -1.38, -1.27, -1.2, -1.26, -1.33, -1.49, -1.62, -1.51, -1.45, -1.41, -1.4, -1.47, -1.45, -1.43, -1.35, -1.39, -1.43, -1.58, -1.52, -0.88, -0.8, -1.25, -1.32, -1.11, -1.02, -0.95, -1.15, -1.32, -1.37, -1.39, -1.38, -1.42, -1.56, -1.76, -1.55, -1.25, -1.19, -1.22, -1.25, -1.29, -1.28, -1.3, -1.4, -1.5, -1.54, -1.64, -1.6, -1.49, -1.45, -1.46, -1.46, -1.42, -1.34, -1.49, -1.77, -1.57, -1.32, -1.46, -1.52, -1.44, -1.6, -1.87, -2.03, -1.83, -1.56, -1.43, -1.39, -1.35, -1.36, -1.46, -1.78, -1.74, -1.5, -1.69, -1.72, -1.35, -1.37, -1.47, -1.64, -1.71, -1.55, -1.39, -1.37, -1.36, -1.27, -1.24, -1.17, -1.46, -1.36, -1.41, -1.48, -1.48, -1.28, -1.19, -1.34, -1.41, -1.38, -1.33, -1.27, -1.23, -1.17, -1.1, -1.09, -1.14, -1.29, -1.37, -1.33, -1.31, -1.23, -1.26, -1.43, -1.53, -1.6, -1.51, -1.47, -1.45, -1.44, -1.47, -1.46, -1.41, -1.36, -1.37, -1.43, -1.59, -1.59, -0.95, -0.77, -1.21, -1.37, -1.17, -1.02, -0.94, -1.16, -1.39, -1.37, -1.36, -1.35, -1.35, -1.46, -1.7, -1.58, -1.32, -1.23, -1.18, -1.2, -1.27, -1.28, -1.23, -1.33, -1.45, -1.57, -1.65, -1.63, -1.5, -1.43, -1.44, -1.39, -1.36, -1.36, -1.4, -1.66, -1.65, -1.42, -1.36, -1.46, -1.5, -1.58, -1.85, -2.06, -1.96, -1.65, -1.47, -1.4, -1.35, -1.36, -1.47, -1.79, -1.84, -1.53, -1.48, -1.76, -1.48, -1.31, -1.41, -1.5, -1.62, -1.61, -1.46, -1.45, -1.33, -1.23, -1.17, -1.1, -1.6, -1.57, -1.59, -1.57, -1.45, -1.24, -1.21, -1.21, -1.23, -1.34, -1.35, -1.38, -1.34, -1.24, -1.17, -1.23, -1.33, -1.37, -1.38, -1.32, -1.33, -1.28, -1.33, -1.42, -1.49, -1.56, -1.45, -1.43, -1.42, -1.45, -1.42, -1.41, -1.37, -1.32, -1.34, -1.44, -1.62, -1.64, -1.02, -0.74, -1.19, -1.35, -1.09, -1, -0.99, -1.17, -1.36, -1.3, -1.33, -1.39, -1.36, -1.41, -1.65, -1.62, -1.43, -1.35, -1.32, -1.29, -1.19, -1.15, -1.23, -1.32, -1.43, -1.54, -1.67, -1.64, -1.56, -1.46, -1.39, -1.39, -1.31, -1.31, -1.36, -1.54, -1.65, -1.38, -1.22, -1.34, -1.62, -1.72, -1.82, -2.03, -2.05, -1.75, -1.51, -1.42, -1.33, -1.37, -1.49, -1.68, -1.85, -1.69, -1.4, -1.63, -1.69, -1.4, -1.39, -1.43, -1.49, -1.6, -1.59, -1.42, -1.2, -1.21, -1.21, -1.18, -1.62, -1.55, -1.5, -1.51, -1.38, -1.32, -1.28, -1.22, -1.19, -1.22, -1.2, -1.27, -1.37, -1.34, -1.3, -1.34, -1.32, -1.29, -1.3, -1.24, -1.3, -1.3, -1.35, -1.38, -1.41, -1.53, -1.4, -1.37, -1.38, -1.44, -1.34, -1.36, -1.37, -1.33, -1.37, -1.44, -1.58, -1.65, -1.09, -0.73, -1.13, -1.32, -1.07, -1.03, -1.06, -1.25, -1.36, -1.31, -1.32, -1.34, -1.32, -1.38, -1.61, -1.65, -1.53, -1.46, -1.44, -1.35, -1.22, -1.14, -1.22, -1.36, -1.53, -1.63, -1.73, -1.67, -1.63, -1.49, -1.39, -1.4, -1.36, -1.34, -1.32, -1.47, -1.64, -1.45, -1.26, -1.29, -1.5, -1.5, -1.58, -1.9, -2.05, -1.87, -1.58, -1.44, -1.36, -1.41, -1.4, -1.51, -1.77, -1.79, -1.47, -1.46, -1.72, -1.6, -1.46, -1.44, -1.5, -1.59, -1.63, -1.53, -1.3, -1.27, -1.25, -1.31, -1.54, -1.51, -1.47, -1.43, -1.34, -1.3, -1.29, -1.33, -1.2, -1.18, -1.12, -1.18, -1.33, -1.32, -1.35, -1.33, -1.2, -1.25, -1.29, -1.21, -1.24, -1.23, -1.26, -1.3, -1.37, -1.55, -1.36, -1.25, -1.25, -1.32, -1.33, -1.36, -1.38, -1.39, -1.45, -1.51, -1.62, -1.66, -1.15, -0.73, -1.08, -1.39, -1.26, -1.15, -1.17, -1.27, -1.33, -1.31, -1.34, -1.33, -1.29, -1.35, -1.56, -1.6, -1.47, -1.39, -1.39, -1.36, -1.28, -1.25, -1.27, -1.38, -1.57, -1.72, -1.77, -1.68, -1.71, -1.58, -1.5, -1.53, -1.52, -1.53, -1.57, -1.64, -1.67, -1.54, -1.37, -1.37, -1.39, -1.4, -1.52, -1.81, -2.01, -1.95, -1.7, -1.52, -1.4, -1.39, -1.38, -1.36, -1.58, -1.78, -1.62, -1.36, -1.61, -1.77, -1.64, -1.54, -1.55, -1.53, -1.64, -1.68, -1.56, -1.37, -1.38, -1.41, -1.49, -1.47, -1.44, -1.32, -1.29, -1.31, -1.31, -1.3, -1.15, -1.1, -1.11, -1.14, -1.3, -1.36, -1.39, -1.36, -1.3, -1.33, -1.3, -1.2, -1.18, -1.17, -1.19, -1.26, -1.33, -1.57, -1.45, -1.27, -1.3, -1.32, -1.38, -1.41, -1.45, -1.49, -1.5, -1.53, -1.57, -1.62, -1.2, -0.75, -1.02, -1.39, -1.35, -1.27, -1.26, -1.33, -1.37, -1.36, -1.39, -1.34, -1.29, -1.38, -1.53, -1.57, -1.35, -1.36, -1.46, -1.48, -1.42, -1.38, -1.46, -1.57, -1.66, -1.77, -1.75, -1.61, -1.71, -1.8, -1.76, -1.67, -1.62, -1.59, -1.6, -1.56, -1.6, -1.63, -1.41, -1.41, -1.37, -1.4, -1.46, -1.73, -1.93, -2, -1.85, -1.62, -1.47, -1.38, -1.37, -1.38, -1.49, -1.71, -1.72, -1.47, -1.51, -1.73, -1.74, -1.6, -1.48, -1.43, -1.49, -1.63, -1.66, -1.58, -1.53, -1.42, -1.34, -1.45, -1.37, -1.31, -1.35, -1.33, -1.32, -1.24, -1.26, -1.23, -1.23, -1.23, -1.34, -1.37, -1.43, -1.35, -1.4, -1.4, -1.34, -1.17, -1.15, -1.19, -1.21, -1.25, -1.32, -1.61, -1.56, -1.37, -1.36, -1.36, -1.35, -1.43, -1.49, -1.44, -1.4, -1.42, -1.48, -1.59, -1.22, -0.8, -0.98, -1.38, -1.41, -1.35, -1.34, -1.43, -1.44, -1.44, -1.47, -1.48, -1.43, -1.47, -1.54, -1.55, -1.49, -1.55, -1.63, -1.66, -1.66, -1.66, -1.69, -1.73, -1.73, -1.75, -1.72, -1.57, -1.63, -1.69, -1.59, -1.42, -1.36, -1.36, -1.4, -1.41, -1.51, -1.67, -1.43, -1.33, -1.32, -1.39, -1.42, -1.61, -1.86, -2.04, -1.98, -1.77, -1.54, -1.38, -1.36, -1.41, -1.5, -1.71, -1.76, -1.59, -1.44, -1.65, -1.81, -1.65, -1.44, -1.3, -1.31, -1.44, -1.59, -1.61, -1.58, -1.48, -1.3, -1.47, -1.37, -1.26, -1.37, -1.34, -1.35, -1.3, -1.36, -1.31, -1.31, -1.33, -1.39, -1.4, -1.51, -1.38, -1.4, -1.39, -1.3, -1.17, -1.19, -1.26, -1.25, -1.3, -1.36, -1.66, -1.65, -1.43, -1.43, -1.4, -1.41, -1.43, -1.51, -1.47, -1.46, -1.5, -1.52, -1.59, -1.32, -1.01, -1.01, -1.32, -1.56, -1.55, -1.56, -1.59, -1.56, -1.54, -1.59, -1.6, -1.61, -1.63, -1.6, -1.55, -1.48, -1.51, -1.49, -1.53, -1.58, -1.5, -1.42, -1.45, -1.38, -1.41, -1.6, -1.58, -1.57, -1.55, -1.38, -1.26, -1.25, -1.3, -1.35, -1.35, -1.39, -1.6, -1.51, -1.31, -1.28, -1.34, -1.42, -1.51, -1.75, -2.01, -2.04, -1.85, -1.57, -1.42, -1.38, -1.44, -1.53, -1.69, -1.75, -1.73, -1.49, -1.51, -1.78, -1.8, -1.48, -1.14, -1.09, -1.27, -1.54, -1.62, -1.57, -1.42, -1.32, -1.54, -1.38, -1.25, -1.36, -1.32, -1.32, -1.29, -1.36, -1.36, -1.33, -1.31, -1.37, -1.43, -1.53, -1.34, -1.4, -1.43, -1.37, -1.32, -1.34, -1.37, -1.44, -1.48, -1.47, -1.64, -1.72, -1.68, -1.71, -1.68, -1.69, -1.7, -1.72, -1.74, -1.76, -1.8, -1.77, -1.65, -1.36, -1.04, -1.01, -1.29, -1.48, -1.34, -1.25, -1.27, -1.34, -1.37, -1.39, -1.41, -1.37, -1.4, -1.48, -1.54, -1.37, -1.36, -1.35, -1.35, -1.31, -1.27, -1.25, -1.27, -1.26, -1.25, -1.49, -1.62, -1.52, -1.57, -1.38, -1.26, -1.23, -1.27, -1.29, -1.26, -1.27, -1.5, -1.56, -1.35, -1.31, -1.34, -1.39, -1.46, -1.65, -1.9, -2.02, -1.88, -1.6, -1.52, -1.52, -1.49, -1.6, -1.8, -1.91, -1.87, -1.61, -1.41, -1.63, -1.79, -1.6, -1.2, -1.17, -1.29, -1.38, -1.56, -1.63, -1.49, -1.33, -1.55, -1.47, -1.41, -1.4, -1.39, -1.41, -1.4, -1.39, -1.43, -1.38, -1.32, -1.44, -1.48, -1.57, -1.53, -1.63, -1.65, -1.64, -1.64, -1.6, -1.61, -1.67, -1.67, -1.62, -1.64, -1.78, -1.8, -1.75, -1.7, -1.62, -1.63, -1.6, -1.52, -1.51, -1.59, -1.57, -1.62, -1.43, -0.8, -0.82, -1.24, -1.25, -0.96, -0.88, -0.91, -1.07, -1.21, -1.22, -1.25, -1.22, -1.18, -1.39, -1.52, -1.44, -1.32, -1.3, -1.24, -1.21, -1.22, -1.23, -1.22, -1.22, -1.25, -1.47, -1.61, -1.5, -1.59, -1.44, -1.3, -1.25, -1.24, -1.26, -1.24, -1.28, -1.39, -1.58, -1.49, -1.34, -1.31, -1.36, -1.42, -1.59, -1.77, -1.99, -1.94, -1.63, -1.54, -1.56, -1.58, -1.67, -1.66, -1.68, -1.76, -1.74, -1.5, -1.54, -1.75, -1.7, -1.34, -1.2, -1.22, -1.3, -1.44, -1.61, -1.54, -1.32, -1.55, -1.64, -1.63, -1.59, -1.57, -1.58, -1.58, -1.58, -1.6, -1.61, -1.61, -1.6, -1.48, -1.6, -1.66, -1.65, -1.59, -1.52, -1.49, -1.46, -1.43, -1.49, -1.48, -1.38, -1.53, -1.83, -1.69, -1.54, -1.37, -1.36, -1.39, -1.44, -1.43, -1.43, -1.51, -1.56, -1.68, -1.52, -0.77, -0.71, -1.19, -1.25, -0.95, -0.89, -0.91, -1.03, -1.13, -1.15, -1.18, -1.21, -1.25, -1.39, -1.53, -1.44, -1.24, -1.18, -1.2, -1.2, -1.23, -1.26, -1.29, -1.31, -1.34, -1.42, -1.57, -1.45, -1.54, -1.44, -1.29, -1.21, -1.2, -1.27, -1.26, -1.22, -1.28, -1.53, -1.59, -1.35, -1.31, -1.39, -1.42, -1.55, -1.75, -1.94, -1.97, -1.73, -1.51, -1.51, -1.59, -1.58, -1.44, -1.39, -1.51, -1.74, -1.65, -1.47, -1.67, -1.76, -1.44, -1.21, -1.19, -1.21, -1.32, -1.51, -1.58, -1.35, -1.56, -1.47, -1.41, -1.37, -1.36, -1.38, -1.42, -1.45, -1.44, -1.37, -1.42, -1.61, -1.5, -1.61, -1.58, -1.38, -1.32, -1.32, -1.3, -1.29, -1.27, -1.34, -1.33, -1.32, -1.47, -1.75, -1.59, -1.4, -1.28, -1.3, -1.36, -1.45, -1.49, -1.53, -1.6, -1.62, -1.68, -1.58, -0.88, -0.67, -1.16, -1.26, -0.9, -0.77, -0.83, -1.04, -1.14, -1.14, -1.1, -1.13, -1.21, -1.33, -1.55, -1.45, -1.23, -1.18, -1.21, -1.19, -1.23, -1.27, -1.21, -1.22, -1.28, -1.38, -1.55, -1.51, -1.51, -1.43, -1.31, -1.25, -1.26, -1.29, -1.31, -1.26, -1.24, -1.45, -1.64, -1.41, -1.3, -1.29, -1.32, -1.42, -1.61, -1.87, -1.99, -1.79, -1.53, -1.5, -1.55, -1.53, -1.39, -1.28, -1.35, -1.63, -1.73, -1.51, -1.55, -1.78, -1.58, -1.25, -1.21, -1.29, -1.36, -1.35, -1.42, -1.43, -1.54, -1.45, -1.37, -1.29, -1.31, -1.29, -1.27, -1.32, -1.34, -1.24, -1.26, -1.55, -1.48, -1.56, -1.5, -1.29, -1.22, -1.27, -1.3, -1.3, -1.21, -1.31, -1.31, -1.26, -1.42, -1.66, -1.4, -1.28, -1.31, -1.35, -1.42, -1.43, -1.41, -1.47, -1.57, -1.59, -1.63, -1.64, -0.97, -0.64, -1.11, -1.13, -0.75, -0.72, -0.75, -0.95, -1.16, -1.17, -1.14, -1.16, -1.26, -1.37, -1.57, -1.5, -1.32, -1.28, -1.22, -1.2, -1.24, -1.32, -1.28, -1.25, -1.27, -1.36, -1.54, -1.62, -1.54, -1.46, -1.28, -1.26, -1.24, -1.26, -1.24, -1.19, -1.2, -1.38, -1.65, -1.44, -1.26, -1.23, -1.29, -1.38, -1.51, -1.79, -2, -1.96, -1.69, -1.48, -1.46, -1.46, -1.32, -1.26, -1.31, -1.52, -1.75, -1.65, -1.46, -1.69, -1.67, -1.46, -1.38, -1.3, -1.22, -1.17, -1.14, -1.5, -1.55, -1.47, -1.35, -1.28, -1.24, -1.23, -1.15, -1.25, -1.24, -1.21, -1.33, -1.58, -1.46, -1.54, -1.44, -1.29, -1.25, -1.28, -1.29, -1.32, -1.31, -1.39, -1.42, -1.31, -1.43, -1.61, -1.36, -1.26, -1.24, -1.27, -1.43, -1.49, -1.39, -1.36, -1.42, -1.51, -1.59, -1.67, -1.05, -0.63, -1.06, -1.25, -0.94, -0.79, -0.73, -0.8, -1.06, -1.24, -1.25, -1.25, -1.3, -1.34, -1.56, -1.56, -1.41, -1.37, -1.29, -1.27, -1.3, -1.39, -1.41, -1.28, -1.24, -1.33, -1.53, -1.65, -1.58, -1.56, -1.45, -1.34, -1.25, -1.27, -1.29, -1.34, -1.43, -1.56, -1.67, -1.47, -1.26, -1.24, -1.26, -1.35, -1.47, -1.74, -1.98, -2.04, -1.82, -1.54, -1.46, -1.41, -1.3, -1.29, -1.35, -1.47, -1.69, -1.78, -1.48, -1.54, -1.75, -1.69, -1.45, -1.15, -0.98, -1.04, -1.04, -1.58, -1.56, -1.44, -1.33, -1.25, -1.23, -1.23, -1.21, -1.21, -1.23, -1.22, -1.38, -1.59, -1.45, -1.55, -1.5, -1.34, -1.33, -1.3, -1.3, -1.32, -1.37, -1.42, -1.38, -1.4, -1.53, -1.64, -1.4, -1.25, -1.28, -1.32, -1.38, -1.39, -1.34, -1.34, -1.42, -1.54, -1.57, -1.68, -1.13, -0.63, -1.03, -1.29, -0.87, -0.7, -0.69, -0.76, -0.99, -1.21, -1.26, -1.25, -1.26, -1.33, -1.6, -1.69, -1.5, -1.37, -1.34, -1.33, -1.36, -1.45, -1.5, -1.4, -1.3, -1.37, -1.57, -1.64, -1.59, -1.55, -1.64, -1.61, -1.51, -1.52, -1.55, -1.64, -1.71, -1.73, -1.7, -1.57, -1.33, -1.27, -1.31, -1.41, -1.48, -1.66, -1.88, -2.03, -1.92, -1.63, -1.49, -1.4, -1.3, -1.26, -1.35, -1.44, -1.59, -1.8, -1.64, -1.5, -1.69, -1.68, -1.38, -1.15, -1.01, -1.03, -1.04, -1.56, -1.53, -1.34, -1.28, -1.31, -1.32, -1.23, -1.15, -1.21, -1.28, -1.29, -1.39, -1.57, -1.47, -1.57, -1.55, -1.41, -1.32, -1.3, -1.3, -1.32, -1.27, -1.32, -1.43, -1.42, -1.51, -1.72, -1.5, -1.35, -1.36, -1.39, -1.36, -1.36, -1.32, -1.37, -1.41, -1.45, -1.55, -1.67, -1.22, -0.64, -0.97, -1.32, -0.82, -0.67, -0.66, -0.72, -1.07, -1.25, -1.3, -1.36, -1.46, -1.55, -1.71, -1.73, -1.55, -1.48, -1.48, -1.49, -1.49, -1.55, -1.6, -1.55, -1.53, -1.57, -1.57, -1.57, -1.59, -1.53, -1.6, -1.58, -1.48, -1.38, -1.42, -1.6, -1.62, -1.63, -1.62, -1.64, -1.45, -1.35, -1.38, -1.45, -1.49, -1.62, -1.75, -1.98, -2.02, -1.72, -1.5, -1.4, -1.3, -1.29, -1.35, -1.44, -1.51, -1.72, -1.77, -1.47, -1.55, -1.73, -1.45, -1.2, -1.03, -0.98, -1.04, -1.54, -1.46, -1.25, -1.28, -1.32, -1.34, -1.27, -1.18, -1.26, -1.26, -1.29, -1.4, -1.59, -1.41, -1.52, -1.54, -1.31, -1.29, -1.31, -1.29, -1.31, -1.28, -1.36, -1.46, -1.48, -1.6, -1.81, -1.66, -1.52, -1.49, -1.48, -1.48, -1.44, -1.36, -1.33, -1.39, -1.42, -1.51, -1.67, -1.33, -0.8, -0.96, -1.34, -1.15, -1.05, -1.09, -1.09, -1.38, -1.52, -1.61, -1.7, -1.81, -1.85, -1.82, -1.72, -1.72, -1.71, -1.68, -1.64, -1.59, -1.53, -1.49, -1.47, -1.5, -1.5, -1.52, -1.58, -1.54, -1.54, -1.47, -1.31, -1.23, -1.24, -1.35, -1.57, -1.56, -1.54, -1.52, -1.6, -1.54, -1.38, -1.36, -1.54, -1.49, -1.57, -1.69, -1.91, -2.07, -1.88, -1.57, -1.4, -1.35, -1.34, -1.32, -1.36, -1.42, -1.6, -1.82, -1.61, -1.43, -1.68, -1.61, -1.26, -1.11, -1.05, -1.08, -1.58, -1.46, -1.23, -1.23, -1.32, -1.32, -1.26, -1.22, -1.3, -1.31, -1.36, -1.51, -1.65, -1.39, -1.48, -1.67, -1.42, -1.36, -1.37, -1.36, -1.39, -1.41, -1.46, -1.55, -1.56, -1.51, -1.78, -1.74, -1.66, -1.68, -1.66, -1.6, -1.61, -1.65, -1.71, -1.72, -1.75, -1.75, -1.75, -1.44, -1.1, -1.03, -1.37, -1.64, -1.65, -1.65, -1.64, -1.71, -1.72, -1.69, -1.68, -1.69, -1.73, -1.73, -1.77, -1.54, -1.14, -0.99, -0.91, -0.86, -0.78, -0.76, -0.84, -1.09, -1.24, -1.46, -1.63, -1.5, -1.48, -1.49, -1.26, -1.23, -1.29, -1.43, -1.51, -1.58, -1.52, -1.38, -1.52, -1.59, -1.37, -1.28, -1.37, -1.46, -1.57, -1.74, -1.89, -2.06, -2.01, -1.67, -1.46, -1.41, -1.34, -1.28, -1.29, -1.28, -1.4, -1.7, -1.75, -1.42, -1.5, -1.65, -1.34, -1.07, -1.04, -1.05, -1.63, -1.55, -1.27, -1.26, -1.32, -1.35, -1.31, -1.25, -1.29, -1.34, -1.32, -1.49, -1.66, -1.45, -1.46, -1.67, -1.57, -1.55, -1.57, -1.56, -1.57, -1.62, -1.65, -1.69, -1.77, -1.73, -1.75, -1.79, -1.89, -1.96, -1.92, -1.88, -1.81, -1.8, -1.87, -1.89, -1.95, -1.9, -1.8, -1.46, -1.03, -0.96, -1.3, -1.34, -1.27, -1.32, -1.35, -1.54, -1.57, -1.45, -1.44, -1.43, -1.5, -1.61, -1.75, -1.45, -0.89, -0.7, -0.64, -0.53, -0.49, -0.52, -0.63, -0.9, -1.07, -1.36, -1.56, -1.46, -1.49, -1.55, -1.36, -1.33, -1.34, -1.5, -1.5, -1.54, -1.39, -1.33, -1.47, -1.61, -1.47, -1.32, -1.32, -1.42, -1.46, -1.58, -1.75, -1.96, -2.03, -1.77, -1.51, -1.4, -1.36, -1.29, -1.27, -1.27, -1.37, -1.62, -1.81, -1.56, -1.37, -1.6, -1.51, -1.16, -0.99, -1.02, -1.66, -1.59, -1.49, -1.45, -1.41, -1.4, -1.39, -1.41, -1.4, -1.38, -1.42, -1.52, -1.68, -1.6, -1.59, -1.69, -1.77, -1.82, -1.81, -1.76, -1.76, -1.75, -1.75, -1.78, -1.81, -1.73, -1.75, -1.79, -1.8, -1.85, -1.84, -1.8, -1.67, -1.59, -1.64, -1.64, -1.68, -1.68, -1.77, -1.51, -0.86, -0.85, -1.26, -1.27, -1.01, -0.98, -0.99, -1.27, -1.43, -1.36, -1.34, -1.3, -1.39, -1.57, -1.71, -1.48, -0.93, -0.7, -0.59, -0.48, -0.5, -0.58, -0.6, -0.78, -0.93, -1.28, -1.52, -1.45, -1.45, -1.57, -1.4, -1.21, -1.27, -1.43, -1.5, -1.52, -1.36, -1.31, -1.48, -1.6, -1.57, -1.35, -1.27, -1.32, -1.4, -1.46, -1.56, -1.78, -2.01, -1.93, -1.68, -1.45, -1.33, -1.34, -1.36, -1.38, -1.44, -1.59, -1.81, -1.75, -1.4, -1.46, -1.58, -1.38, -1.23, -1.28, -1.65, -1.69, -1.68, -1.63, -1.6, -1.58, -1.55, -1.56, -1.57, -1.61, -1.67, -1.68, -1.76, -1.71, -1.71, -1.79, -1.67, -1.68, -1.71, -1.59, -1.61, -1.63, -1.62, -1.65, -1.68, -1.65, -1.72, -1.79, -1.65, -1.64, -1.66, -1.64, -1.56, -1.47, -1.43, -1.44, -1.46, -1.44, -1.68, -1.57, -0.86, -0.78, -1.18, -1.31, -1.07, -0.9, -0.8, -0.99, -1.25, -1.3, -1.3, -1.35, -1.39, -1.58, -1.67, -1.52, -1.04, -0.73, -0.62, -0.52, -0.53, -0.52, -0.46, -0.65, -0.9, -1.22, -1.48, -1.42, -1.35, -1.53, -1.49, -1.31, -1.27, -1.32, -1.34, -1.41, -1.34, -1.36, -1.48, -1.56, -1.62, -1.32, -1.26, -1.3, -1.41, -1.43, -1.52, -1.68, -1.95, -2.03, -1.84, -1.57, -1.37, -1.35, -1.37, -1.41, -1.47, -1.59, -1.72, -1.84, -1.55, -1.33, -1.53, -1.48, -1.38, -1.48, -1.68, -1.62, -1.52, -1.43, -1.43, -1.39, -1.31, -1.35, -1.39, -1.46, -1.49, -1.52, -1.74, -1.65, -1.63, -1.77, -1.62, -1.61, -1.65, -1.55, -1.49, -1.54, -1.53, -1.58, -1.58, -1.58, -1.67, -1.72, -1.5, -1.47, -1.48, -1.55, -1.54, -1.44, -1.36, -1.34, -1.47, -1.6, -1.72, -1.61, -0.91, -0.7, -1.13, -1.26, -0.9, -0.77, -0.69, -0.79, -1.07, -1.23, -1.32, -1.25, -1.3, -1.44, -1.63, -1.52, -1.12, -0.79, -0.67, -0.56, -0.48, -0.47, -0.44, -0.64, -0.91, -1.18, -1.47, -1.43, -1.36, -1.5, -1.56, -1.56, -1.37, -1.26, -1.26, -1.32, -1.3, -1.38, -1.51, -1.59, -1.69, -1.53, -1.4, -1.35, -1.39, -1.43, -1.46, -1.64, -1.92, -2.08, -1.96, -1.71, -1.51, -1.39, -1.42, -1.43, -1.43, -1.37, -1.52, -1.76, -1.71, -1.33, -1.4, -1.51, -1.49, -1.44, -1.7, -1.53, -1.41, -1.38, -1.37, -1.28, -1.23, -1.23, -1.31, -1.33, -1.31, -1.43, -1.72, -1.65, -1.59, -1.65, -1.57, -1.57, -1.57, -1.45, -1.41, -1.44, -1.31, -1.36, -1.44, -1.53, -1.61, -1.66, -1.42, -1.41, -1.39, -1.5, -1.53, -1.42, -1.36, -1.33, -1.45, -1.52, -1.63, -1.64, -1.01, -0.67, -1.09, -1.23, -0.91, -0.77, -0.67, -0.74, -1, -1.2, -1.23, -1.19, -1.25, -1.42, -1.6, -1.54, -1.09, -0.71, -0.6, -0.5, -0.43, -0.38, -0.41, -0.67, -0.99, -1.28, -1.53, -1.49, -1.37, -1.5, -1.58, -1.57, -1.41, -1.31, -1.28, -1.3, -1.32, -1.45, -1.59, -1.7, -1.71, -1.63, -1.43, -1.34, -1.38, -1.41, -1.42, -1.59, -1.86, -2.05, -2.02, -1.83, -1.54, -1.37, -1.35, -1.42, -1.36, -1.28, -1.4, -1.63, -1.75, -1.51, -1.36, -1.4, -1.29, -1.2, -1.69, -1.5, -1.33, -1.26, -1.29, -1.22, -1.17, -1.19, -1.24, -1.2, -1.24, -1.45, -1.71, -1.6, -1.51, -1.56, -1.62, -1.6, -1.55, -1.49, -1.38, -1.34, -1.27, -1.31, -1.37, -1.47, -1.59, -1.65, -1.45, -1.3, -1.33, -1.39, -1.48, -1.46, -1.4, -1.42, -1.47, -1.57, -1.59, -1.64, -1.11, -0.68, -1.05, -1.25, -0.93, -0.74, -0.64, -0.7, -0.98, -1.14, -1.14, -1.15, -1.24, -1.39, -1.57, -1.55, -1.03, -0.66, -0.61, -0.6, -0.68, -0.64, -0.65, -0.85, -1.12, -1.32, -1.55, -1.58, -1.47, -1.56, -1.6, -1.63, -1.52, -1.45, -1.47, -1.48, -1.58, -1.64, -1.62, -1.63, -1.66, -1.66, -1.4, -1.27, -1.29, -1.34, -1.46, -1.68, -1.85, -1.97, -2.04, -1.85, -1.48, -1.39, -1.37, -1.4, -1.26, -1.23, -1.31, -1.51, -1.73, -1.66, -1.38, -1.34, -1.37, -1.49, -1.66, -1.48, -1.32, -1.26, -1.25, -1.2, -1.2, -1.17, -1.15, -1.16, -1.21, -1.44, -1.69, -1.55, -1.52, -1.59, -1.55, -1.52, -1.44, -1.38, -1.35, -1.36, -1.35, -1.3, -1.34, -1.46, -1.5, -1.68, -1.57, -1.39, -1.36, -1.37, -1.41, -1.42, -1.32, -1.28, -1.27, -1.44, -1.53, -1.6, -1.19, -0.67, -0.99, -1.21, -0.94, -0.77, -0.66, -0.69, -0.92, -1.09, -1.15, -1.14, -1.23, -1.35, -1.53, -1.58, -1.17, -0.82, -0.83, -0.96, -1.13, -1.12, -1.1, -1.2, -1.29, -1.38, -1.52, -1.61, -1.61, -1.67, -1.58, -1.56, -1.59, -1.54, -1.53, -1.49, -1.49, -1.49, -1.34, -1.4, -1.59, -1.68, -1.42, -1.23, -1.22, -1.34, -1.44, -1.55, -1.68, -1.94, -2.1, -2, -1.73, -1.49, -1.38, -1.33, -1.24, -1.2, -1.35, -1.59, -1.78, -1.75, -1.49, -1.39, -1.54, -1.65, -1.66, -1.5, -1.35, -1.27, -1.26, -1.23, -1.2, -1.21, -1.22, -1.24, -1.26, -1.44, -1.66, -1.52, -1.48, -1.58, -1.56, -1.43, -1.33, -1.25, -1.29, -1.38, -1.35, -1.34, -1.36, -1.41, -1.41, -1.67, -1.58, -1.42, -1.35, -1.36, -1.36, -1.35, -1.26, -1.17, -1.16, -1.35, -1.51, -1.61, -1.26, -0.71, -0.94, -1.26, -0.94, -0.83, -0.65, -0.64, -0.9, -1.08, -1.24, -1.24, -1.32, -1.44, -1.55, -1.62, -1.55, -1.52, -1.47, -1.49, -1.57, -1.54, -1.54, -1.57, -1.61, -1.64, -1.59, -1.59, -1.6, -1.59, -1.55, -1.51, -1.37, -1.27, -1.28, -1.27, -1.31, -1.36, -1.34, -1.34, -1.54, -1.7, -1.51, -1.29, -1.24, -1.27, -1.34, -1.42, -1.64, -1.88, -2.12, -2.08, -1.88, -1.57, -1.41, -1.4, -1.39, -1.45, -1.68, -1.82, -1.86, -1.82, -1.66, -1.38, -1.5, -1.7, -1.59, -1.48, -1.37, -1.27, -1.27, -1.22, -1.13, -1.17, -1.23, -1.25, -1.3, -1.49, -1.66, -1.5, -1.43, -1.54, -1.54, -1.31, -1.23, -1.18, -1.19, -1.27, -1.29, -1.35, -1.33, -1.4, -1.43, -1.68, -1.59, -1.34, -1.32, -1.34, -1.42, -1.41, -1.37, -1.34, -1.3, -1.5, -1.57, -1.58, -1.37, -0.97, -0.96, -1.2, -1.06, -0.95, -0.82, -0.87, -1.1, -1.3, -1.41, -1.47, -1.5, -1.53, -1.51, -1.55, -1.58, -1.63, -1.59, -1.55, -1.51, -1.47, -1.45, -1.47, -1.48, -1.48, -1.5, -1.57, -1.41, -1.4, -1.46, -1.54, -1.37, -1.3, -1.22, -1.19, -1.27, -1.3, -1.3, -1.29, -1.43, -1.61, -1.59, -1.36, -1.24, -1.22, -1.35, -1.51, -1.64, -1.83, -2.04, -2.08, -1.96, -1.65, -1.54, -1.65, -1.73, -1.78, -1.78, -1.73, -1.73, -1.69, -1.73, -1.48, -1.36, -1.7, -1.54, -1.42, -1.38, -1.35, -1.29, -1.25, -1.18, -1.2, -1.21, -1.18, -1.29, -1.54, -1.71, -1.53, -1.43, -1.52, -1.57, -1.36, -1.27, -1.23, -1.23, -1.26, -1.33, -1.41, -1.44, -1.5, -1.57, -1.68, -1.65, -1.48, -1.54, -1.58, -1.68, -1.7, -1.66, -1.68, -1.69, -1.76, -1.74, -1.7, -1.46, -1.12, -0.98, -1.18, -1.12, -0.86, -0.79, -0.84, -1.03, -1.23, -1.21, -1.28, -1.28, -1.34, -1.39, -1.56, -1.46, -1.46, -1.47, -1.4, -1.36, -1.36, -1.34, -1.34, -1.35, -1.37, -1.45, -1.55, -1.36, -1.38, -1.47, -1.57, -1.42, -1.24, -1.15, -1.17, -1.22, -1.25, -1.26, -1.29, -1.41, -1.54, -1.63, -1.41, -1.26, -1.27, -1.33, -1.51, -1.55, -1.73, -1.96, -2.04, -1.99, -1.92, -1.94, -1.92, -1.76, -1.62, -1.53, -1.48, -1.54, -1.56, -1.72, -1.66, -1.38, -1.57, -1.51, -1.39, -1.37, -1.38, -1.35, -1.32, -1.31, -1.28, -1.28, -1.25, -1.27, -1.54, -1.71, -1.52, -1.45, -1.54, -1.59, -1.54, -1.52, -1.52, -1.55, -1.62, -1.67, -1.67, -1.71, -1.75, -1.76, -1.75, -1.71, -1.7, -1.73, -1.72, -1.7, -1.71, -1.77, -1.77, -1.71, -1.73, -1.62, -1.7, -1.49, -0.9, -0.84, -1.18, -0.96, -0.57, -0.55, -0.64, -0.81, -1.06, -1.07, -1.07, -1.14, -1.24, -1.39, -1.59, -1.47, -1.4, -1.4, -1.34, -1.31, -1.33, -1.3, -1.28, -1.27, -1.31, -1.4, -1.51, -1.37, -1.36, -1.38, -1.56, -1.55, -1.27, -1.11, -1.16, -1.18, -1.23, -1.29, -1.26, -1.39, -1.5, -1.64, -1.47, -1.29, -1.32, -1.33, -1.48, -1.48, -1.6, -1.84, -1.97, -1.95, -1.99, -1.93, -1.76, -1.56, -1.45, -1.37, -1.3, -1.32, -1.38, -1.59, -1.71, -1.54, -1.48, -1.49, -1.4, -1.4, -1.44, -1.41, -1.35, -1.37, -1.37, -1.34, -1.26, -1.16, -1.5, -1.72, -1.68, -1.61, -1.59, -1.6, -1.61, -1.6, -1.57, -1.6, -1.57, -1.66, -1.69, -1.64, -1.64, -1.59, -1.74, -1.74, -1.56, -1.55, -1.55, -1.47, -1.45, -1.55, -1.63, -1.56, -1.58, -1.56, -1.68, -1.51, -0.84, -0.75, -1.16, -1.11, -0.66, -0.54, -0.58, -0.69, -0.94, -0.96, -1.02, -1.1, -1.21, -1.34, -1.58, -1.52, -1.45, -1.41, -1.3, -1.28, -1.28, -1.24, -1.21, -1.22, -1.26, -1.38, -1.53, -1.37, -1.27, -1.32, -1.5, -1.58, -1.31, -1.22, -1.2, -1.23, -1.22, -1.25, -1.27, -1.37, -1.5, -1.61, -1.61, -1.42, -1.49, -1.53, -1.6, -1.6, -1.74, -1.88, -1.91, -1.97, -2.03, -1.89, -1.74, -1.61, -1.48, -1.4, -1.28, -1.27, -1.31, -1.41, -1.61, -1.68, -1.46, -1.49, -1.54, -1.56, -1.57, -1.55, -1.51, -1.51, -1.53, -1.56, -1.53, -1.54, -1.65, -1.65, -1.54, -1.54, -1.6, -1.56, -1.41, -1.27, -1.2, -1.26, -1.26, -1.32, -1.41, -1.38, -1.33, -1.48, -1.72, -1.72, -1.49, -1.44, -1.45, -1.43, -1.42, -1.45, -1.57, -1.55, -1.56, -1.58, -1.64, -1.52, -0.91, -0.72, -1.11, -1.14, -0.68, -0.48, -0.52, -0.65, -0.85, -0.93, -1.02, -1.08, -1.12, -1.27, -1.55, -1.53, -1.44, -1.38, -1.31, -1.27, -1.27, -1.24, -1.2, -1.2, -1.28, -1.4, -1.59, -1.42, -1.32, -1.33, -1.45, -1.61, -1.45, -1.37, -1.31, -1.3, -1.25, -1.27, -1.39, -1.5, -1.62, -1.67, -1.71, -1.62, -1.59, -1.62, -1.74, -1.72, -1.71, -1.63, -1.69, -1.94, -2.04, -1.94, -1.77, -1.67, -1.55, -1.47, -1.32, -1.26, -1.31, -1.35, -1.55, -1.76, -1.52, -1.45, -1.28, -1.32, -1.33, -1.3, -1.33, -1.33, -1.45, -1.57, -1.48, -1.57, -1.68, -1.63, -1.45, -1.47, -1.57, -1.51, -1.4, -1.23, -1.18, -1.18, -1.17, -1.22, -1.29, -1.35, -1.32, -1.41, -1.63, -1.68, -1.48, -1.4, -1.39, -1.38, -1.39, -1.44, -1.56, -1.44, -1.42, -1.49, -1.65, -1.58, -0.97, -0.67, -1.08, -1.27, -0.75, -0.49, -0.5, -0.67, -0.93, -1.02, -1.06, -1.09, -1.11, -1.26, -1.54, -1.52, -1.4, -1.36, -1.32, -1.27, -1.29, -1.31, -1.33, -1.35, -1.35, -1.44, -1.64, -1.51, -1.39, -1.37, -1.45, -1.63, -1.58, -1.44, -1.42, -1.41, -1.4, -1.46, -1.64, -1.77, -1.77, -1.75, -1.69, -1.7, -1.72, -1.72, -1.68, -1.55, -1.53, -1.5, -1.58, -1.89, -2.01, -1.97, -1.86, -1.8, -1.65, -1.52, -1.36, -1.25, -1.28, -1.4, -1.59, -1.76, -1.7, -1.41, -1.27, -1.24, -1.25, -1.19, -1.2, -1.21, -1.31, -1.43, -1.33, -1.38, -1.64, -1.64, -1.45, -1.43, -1.5, -1.49, -1.41, -1.26, -1.15, -1.14, -1.16, -1.24, -1.3, -1.35, -1.37, -1.37, -1.59, -1.62, -1.4, -1.23, -1.27, -1.26, -1.3, -1.34, -1.43, -1.42, -1.46, -1.55, -1.67, -1.61, -1.02, -0.66, -1.04, -1.3, -0.77, -0.47, -0.51, -0.73, -1, -1.09, -1.16, -1.19, -1.23, -1.37, -1.61, -1.59, -1.41, -1.36, -1.36, -1.35, -1.35, -1.39, -1.41, -1.49, -1.46, -1.47, -1.66, -1.57, -1.42, -1.46, -1.51, -1.66, -1.69, -1.64, -1.67, -1.66, -1.66, -1.68, -1.74, -1.8, -1.81, -1.77, -1.66, -1.59, -1.51, -1.49, -1.5, -1.5, -1.55, -1.51, -1.64, -1.86, -1.98, -1.98, -1.92, -1.78, -1.58, -1.44, -1.32, -1.18, -1.3, -1.41, -1.5, -1.69, -1.8, -1.45, -1.36, -1.28, -1.23, -1.18, -1.19, -1.19, -1.23, -1.28, -1.27, -1.27, -1.58, -1.64, -1.46, -1.4, -1.45, -1.56, -1.41, -1.29, -1.2, -1.12, -1.13, -1.18, -1.24, -1.29, -1.29, -1.27, -1.45, -1.63, -1.44, -1.19, -1.2, -1.27, -1.29, -1.3, -1.35, -1.43, -1.49, -1.46, -1.57, -1.63, -1.08, -0.68, -1, -1.28, -0.85, -0.51, -0.55, -0.84, -1.06, -1.21, -1.34, -1.37, -1.37, -1.46, -1.69, -1.68, -1.5, -1.54, -1.52, -1.52, -1.52, -1.54, -1.58, -1.69, -1.72, -1.74, -1.74, -1.73, -1.72, -1.76, -1.76, -1.74, -1.83, -1.91, -1.88, -1.87, -1.82, -1.71, -1.67, -1.68, -1.63, -1.6, -1.58, -1.55, -1.32, -1.27, -1.33, -1.42, -1.47, -1.47, -1.56, -1.71, -1.95, -1.97, -1.95, -1.79, -1.53, -1.37, -1.29, -1.22, -1.28, -1.29, -1.39, -1.55, -1.77, -1.48, -1.4, -1.33, -1.31, -1.3, -1.21, -1.24, -1.24, -1.23, -1.24, -1.3, -1.58, -1.63, -1.42, -1.38, -1.44, -1.6, -1.43, -1.3, -1.23, -1.12, -1.12, -1.21, -1.29, -1.31, -1.31, -1.31, -1.44, -1.66, -1.51, -1.19, -1.23, -1.37, -1.39, -1.28, -1.3, -1.49, -1.53, -1.47, -1.55, -1.64, -1.18, -0.73, -0.94, -1.26, -1.06, -0.84, -0.83, -1.04, -1.24, -1.44, -1.56, -1.62, -1.62, -1.66, -1.72, -1.72, -1.74, -1.77, -1.74, -1.71, -1.68, -1.67, -1.69, -1.73, -1.74, -1.71, -1.77, -1.79, -1.62, -1.56, -1.53, -1.58, -1.83, -1.92, -1.82, -1.79, -1.73, -1.59, -1.55, -1.54, -1.51, -1.49, -1.5, -1.58, -1.45, -1.33, -1.32, -1.38, -1.34, -1.28, -1.36, -1.53, -1.85, -1.99, -1.96, -1.77, -1.55, -1.4, -1.28, -1.18, -1.17, -1.25, -1.36, -1.49, -1.72, -1.47, -1.43, -1.34, -1.3, -1.38, -1.26, -1.33, -1.3, -1.23, -1.2, -1.29, -1.65, -1.66, -1.46, -1.43, -1.47, -1.63, -1.46, -1.22, -1.15, -1.14, -1.14, -1.26, -1.36, -1.38, -1.42, -1.37, -1.47, -1.68, -1.52, -1.24, -1.44, -1.56, -1.56, -1.49, -1.54, -1.69, -1.73, -1.7, -1.71, -1.62, -1.29, -0.98, -0.95, -1.33, -1.53, -1.51, -1.46, -1.45, -1.48, -1.52, -1.5, -1.46, -1.57, -1.63, -1.61, -1.66, -1.51, -1.52, -1.51, -1.53, -1.54, -1.51, -1.52, -1.52, -1.48, -1.51, -1.75, -1.82, -1.52, -1.43, -1.52, -1.62, -1.77, -1.86, -1.72, -1.64, -1.57, -1.46, -1.4, -1.41, -1.36, -1.32, -1.32, -1.51, -1.56, -1.38, -1.29, -1.28, -1.28, -1.24, -1.28, -1.42, -1.7, -1.97, -1.99, -1.9, -1.62, -1.43, -1.35, -1.27, -1.14, -1.23, -1.33, -1.45, -1.57, -1.44, -1.35, -1.32, -1.26, -1.26, -1.24, -1.32, -1.33, -1.31, -1.24, -1.32, -1.68, -1.64, -1.48, -1.42, -1.46, -1.66, -1.51, -1.43, -1.45, -1.43, -1.42, -1.52, -1.63, -1.67, -1.7, -1.69, -1.7, -1.7, -1.66, -1.68, -1.76, -1.76, -1.7, -1.7, -1.74, -1.76, -1.76, -1.76, -1.63, -1.46, -1.26, -0.99, -0.93, -1.28, -1.54, -1.57, -1.51, -1.36, -1.35, -1.4, -1.36, -1.37, -1.53, -1.64, -1.63, -1.68, -1.42, -1.37, -1.37, -1.45, -1.48, -1.44, -1.41, -1.44, -1.41, -1.44, -1.65, -1.79, -1.61, -1.56, -1.63, -1.71, -1.72, -1.79, -1.6, -1.52, -1.45, -1.35, -1.34, -1.36, -1.3, -1.27, -1.27, -1.45, -1.53, -1.37, -1.26, -1.26, -1.29, -1.21, -1.26, -1.39, -1.64, -1.91, -2.02, -1.97, -1.71, -1.52, -1.41, -1.31, -1.13, -1.15, -1.19, -1.28, -1.41, -1.46, -1.34, -1.38, -1.33, -1.27, -1.24, -1.33, -1.37, -1.42, -1.41, -1.52, -1.71, -1.65, -1.61, -1.65, -1.66, -1.67, -1.65, -1.71, -1.73, -1.67, -1.64, -1.66, -1.68, -1.69, -1.7, -1.69, -1.63, -1.57, -1.55, -1.56, -1.62, -1.65, -1.66, -1.64, -1.64, -1.67, -1.73, -1.74, -1.63, -1.5, -1.27, -0.99, -0.93, -1.29, -1.63, -1.64, -1.64, -1.6, -1.57, -1.56, -1.57, -1.59, -1.59, -1.62, -1.68, -1.76, -1.47, -1.38, -1.36, -1.39, -1.45, -1.43, -1.38, -1.39, -1.38, -1.43, -1.59, -1.71, -1.55, -1.47, -1.55, -1.69, -1.74, -1.73, -1.47, -1.34, -1.29, -1.25, -1.29, -1.29, -1.22, -1.2, -1.23, -1.39, -1.52, -1.47, -1.3, -1.24, -1.27, -1.26, -1.26, -1.32, -1.46, -1.73, -2.02, -2.01, -1.84, -1.6, -1.42, -1.28, -1.16, -1.16, -1.15, -1.21, -1.32, -1.42, -1.24, -1.33, -1.38, -1.3, -1.26, -1.34, -1.36, -1.38, -1.34, -1.54, -1.67, -1.6, -1.6, -1.61, -1.59, -1.57, -1.54, -1.53, -1.54, -1.53, -1.51, -1.51, -1.57, -1.62, -1.66, -1.67, -1.64, -1.61, -1.6, -1.65, -1.7, -1.71, -1.7, -1.67, -1.66, -1.71, -1.74, -1.74, -1.71, -1.7, -1.37, -0.93, -0.86, -1.22, -1.47, -1.46, -1.49, -1.46, -1.44, -1.43, -1.38, -1.36, -1.35, -1.43, -1.65, -1.81, -1.6, -1.5, -1.44, -1.4, -1.38, -1.4, -1.35, -1.35, -1.39, -1.41, -1.54, -1.66, -1.51, -1.45, -1.46, -1.48, -1.59, -1.68, -1.47, -1.38, -1.34, -1.26, -1.2, -1.18, -1.2, -1.24, -1.31, -1.45, -1.54, -1.51, -1.3, -1.23, -1.27, -1.28, -1.26, -1.28, -1.36, -1.6, -1.93, -2.03, -1.87, -1.5, -1.3, -1.29, -1.28, -1.22, -1.15, -1.19, -1.32, -1.4, -1.27, -1.32, -1.37, -1.31, -1.3, -1.43, -1.5, -1.48, -1.44, -1.64, -1.67, -1.57, -1.59, -1.63, -1.63, -1.63, -1.62, -1.67, -1.72, -1.73, -1.7, -1.68, -1.7, -1.7, -1.67, -1.67, -1.59, -1.6, -1.66, -1.54, -1.52, -1.51, -1.48, -1.41, -1.38, -1.44, -1.44, -1.48, -1.38, -1.6, -1.42, -0.76, -0.71, -1.14, -1.36, -1.29, -1.26, -1.26, -1.28, -1.3, -1.3, -1.27, -1.29, -1.36, -1.6, -1.76, -1.66, -1.54, -1.48, -1.43, -1.37, -1.38, -1.3, -1.31, -1.34, -1.33, -1.46, -1.65, -1.5, -1.41, -1.37, -1.36, -1.41, -1.61, -1.55, -1.38, -1.35, -1.3, -1.27, -1.26, -1.3, -1.35, -1.43, -1.55, -1.57, -1.51, -1.36, -1.25, -1.25, -1.28, -1.29, -1.32, -1.4, -1.62, -1.87, -2.01, -1.9, -1.6, -1.45, -1.42, -1.39, -1.28, -1.23, -1.22, -1.29, -1.48, -1.49, -1.49, -1.52, -1.52, -1.54, -1.62, -1.65, -1.67, -1.68, -1.69, -1.68, -1.65, -1.64, -1.67, -1.65, -1.69, -1.69, -1.63, -1.6, -1.54, -1.5, -1.41, -1.48, -1.47, -1.32, -1.28, -1.16, -1.38, -1.63, -1.39, -1.32, -1.33, -1.33, -1.24, -1.18, -1.28, -1.28, -1.31, -1.38, -1.57, -1.46, -0.79, -0.65, -1.05, -1.34, -1.3, -1.2, -1.18, -1.19, -1.2, -1.22, -1.24, -1.29, -1.25, -1.46, -1.63, -1.66, -1.59, -1.45, -1.4, -1.38, -1.35, -1.3, -1.3, -1.37, -1.33, -1.37, -1.65, -1.56, -1.43, -1.37, -1.38, -1.42, -1.57, -1.64, -1.4, -1.38, -1.38, -1.41, -1.38, -1.36, -1.41, -1.53, -1.61, -1.59, -1.52, -1.39, -1.23, -1.27, -1.32, -1.34, -1.31, -1.37, -1.56, -1.8, -1.99, -1.96, -1.81, -1.61, -1.44, -1.32, -1.28, -1.32, -1.25, -1.22, -1.4, -1.32, -1.36, -1.36, -1.4, -1.45, -1.5, -1.45, -1.45, -1.41, -1.52, -1.61, -1.49, -1.37, -1.41, -1.5, -1.58, -1.66, -1.45, -1.31, -1.25, -1.31, -1.21, -1.2, -1.21, -1.22, -1.19, -1.15, -1.4, -1.61, -1.5, -1.35, -1.24, -1.2, -1.15, -1.13, -1.27, -1.37, -1.38, -1.43, -1.53, -1.52, -0.86, -0.64, -1.02, -1.32, -1.25, -1.16, -1.19, -1.22, -1.28, -1.25, -1.21, -1.24, -1.23, -1.31, -1.53, -1.64, -1.54, -1.45, -1.36, -1.37, -1.35, -1.35, -1.37, -1.42, -1.42, -1.44, -1.68, -1.6, -1.37, -1.34, -1.38, -1.46, -1.55, -1.68, -1.49, -1.41, -1.45, -1.53, -1.56, -1.57, -1.6, -1.64, -1.67, -1.65, -1.56, -1.44, -1.32, -1.3, -1.29, -1.29, -1.26, -1.34, -1.42, -1.65, -1.98, -2.04, -1.9, -1.65, -1.47, -1.34, -1.31, -1.32, -1.3, -1.28, -1.38, -1.21, -1.24, -1.32, -1.3, -1.36, -1.3, -1.21, -1.22, -1.14, -1.4, -1.57, -1.42, -1.3, -1.34, -1.4, -1.53, -1.66, -1.45, -1.22, -1.15, -1.18, -1.11, -1.12, -1.14, -1.18, -1.14, -1.1, -1.28, -1.59, -1.51, -1.36, -1.28, -1.18, -1.08, -1.13, -1.28, -1.39, -1.41, -1.38, -1.49, -1.55, -0.94, -0.64, -0.97, -1.28, -1.18, -1.14, -1.2, -1.23, -1.31, -1.3, -1.29, -1.29, -1.35, -1.4, -1.55, -1.62, -1.53, -1.49, -1.42, -1.39, -1.42, -1.43, -1.47, -1.48, -1.48, -1.51, -1.69, -1.62, -1.47, -1.48, -1.56, -1.65, -1.69, -1.67, -1.7, -1.72, -1.68, -1.62, -1.54, -1.53, -1.52, -1.48, -1.47, -1.52, -1.54, -1.49, -1.38, -1.3, -1.25, -1.25, -1.23, -1.33, -1.48, -1.61, -1.88, -2.06, -1.96, -1.67, -1.46, -1.33, -1.3, -1.34, -1.38, -1.33, -1.33, -1.16, -1.16, -1.29, -1.3, -1.36, -1.24, -1.19, -1.19, -1.23, -1.38, -1.54, -1.44, -1.38, -1.38, -1.44, -1.59, -1.69, -1.46, -1.21, -1.2, -1.16, -1.09, -1.13, -1.12, -1.11, -1.08, -1.06, -1.23, -1.58, -1.53, -1.36, -1.26, -1.19, -1.14, -1.17, -1.31, -1.42, -1.47, -1.47, -1.48, -1.56, -1.03, -0.65, -0.94, -1.28, -1.14, -1.23, -1.24, -1.2, -1.35, -1.39, -1.35, -1.38, -1.4, -1.41, -1.59, -1.67, -1.61, -1.64, -1.6, -1.59, -1.6, -1.6, -1.62, -1.67, -1.69, -1.72, -1.72, -1.64, -1.58, -1.6, -1.64, -1.79, -1.76, -1.64, -1.59, -1.52, -1.46, -1.39, -1.34, -1.33, -1.28, -1.25, -1.24, -1.25, -1.33, -1.46, -1.41, -1.31, -1.26, -1.24, -1.24, -1.31, -1.4, -1.55, -1.76, -2, -2.01, -1.81, -1.52, -1.34, -1.35, -1.36, -1.42, -1.37, -1.28, -1.15, -1.15, -1.27, -1.35, -1.38, -1.24, -1.22, -1.22, -1.27, -1.36, -1.53, -1.47, -1.47, -1.45, -1.51, -1.51, -1.66, -1.55, -1.3, -1.24, -1.21, -1.19, -1.17, -1.14, -1.12, -1.1, -1.14, -1.31, -1.59, -1.49, -1.31, -1.26, -1.21, -1.19, -1.21, -1.36, -1.5, -1.57, -1.57, -1.5, -1.59, -1.18, -0.83, -0.89, -1.26, -1.4, -1.46, -1.52, -1.49, -1.54, -1.57, -1.55, -1.55, -1.58, -1.6, -1.6, -1.65, -1.68, -1.68, -1.65, -1.63, -1.61, -1.59, -1.62, -1.65, -1.59, -1.53, -1.61, -1.59, -1.39, -1.35, -1.44, -1.63, -1.58, -1.59, -1.6, -1.44, -1.38, -1.28, -1.3, -1.28, -1.19, -1.16, -1.15, -1.14, -1.2, -1.42, -1.47, -1.32, -1.23, -1.23, -1.33, -1.36, -1.39, -1.44, -1.59, -1.86, -2.01, -1.95, -1.71, -1.45, -1.38, -1.39, -1.37, -1.27, -1.26, -1.2, -1.21, -1.25, -1.33, -1.28, -1.18, -1.19, -1.27, -1.33, -1.43, -1.52, -1.47, -1.45, -1.45, -1.53, -1.58, -1.71, -1.67, -1.49, -1.39, -1.33, -1.27, -1.26, -1.22, -1.24, -1.23, -1.3, -1.39, -1.6, -1.52, -1.44, -1.48, -1.52, -1.56, -1.62, -1.66, -1.74, -1.77, -1.84, -1.84, -1.69, -1.27, -0.96, -0.9, -1.24, -1.5, -1.59, -1.53, -1.45, -1.45, -1.48, -1.42, -1.31, -1.36, -1.37, -1.51, -1.65, -1.62, -1.55, -1.5, -1.47, -1.45, -1.49, -1.52, -1.5, -1.46, -1.46, -1.56, -1.6, -1.38, -1.25, -1.35, -1.49, -1.41, -1.5, -1.63, -1.54, -1.36, -1.23, -1.28, -1.26, -1.2, -1.21, -1.15, -1.13, -1.19, -1.35, -1.52, -1.42, -1.22, -1.22, -1.29, -1.33, -1.37, -1.35, -1.45, -1.72, -2, -2.01, -1.79, -1.48, -1.34, -1.31, -1.31, -1.24, -1.29, -1.21, -1.19, -1.16, -1.21, -1.21, -1.16, -1.18, -1.12, -1.19, -1.41, -1.52, -1.38, -1.42, -1.47, -1.54, -1.58, -1.73, -1.71, -1.66, -1.65, -1.61, -1.6, -1.62, -1.63, -1.65, -1.66, -1.68, -1.72, -1.68, -1.64, -1.63, -1.6, -1.63, -1.67, -1.65, -1.65, -1.66, -1.64, -1.7, -1.79, -1.75, -1.28, -0.78, -0.8, -1.15, -1.24, -1.26, -1.17, -1.15, -1.22, -1.33, -1.33, -1.2, -1.23, -1.35, -1.52, -1.6, -1.51, -1.45, -1.43, -1.41, -1.39, -1.47, -1.47, -1.46, -1.42, -1.4, -1.52, -1.59, -1.4, -1.2, -1.26, -1.43, -1.44, -1.48, -1.58, -1.53, -1.34, -1.25, -1.28, -1.25, -1.21, -1.22, -1.2, -1.18, -1.19, -1.32, -1.5, -1.46, -1.3, -1.27, -1.3, -1.29, -1.27, -1.3, -1.39, -1.61, -1.89, -2.05, -1.82, -1.45, -1.34, -1.32, -1.34, -1.31, -1.32, -1.22, -1.11, -1.06, -1.14, -1.21, -1.18, -1.18, -1.19, -1.24, -1.42, -1.57, -1.58, -1.62, -1.69, -1.7, -1.73, -1.73, -1.74, -1.76, -1.76, -1.69, -1.6, -1.62, -1.67, -1.65, -1.62, -1.63, -1.66, -1.77, -1.68, -1.47, -1.27, -1.27, -1.29, -1.2, -1.23, -1.31, -1.39, -1.44, -1.63, -1.75, -1.3, -0.68, -0.76, -1.13, -1.28, -1.16, -1.1, -1.12, -1.2, -1.29, -1.3, -1.19, -1.16, -1.3, -1.49, -1.56, -1.46, -1.36, -1.32, -1.31, -1.34, -1.38, -1.35, -1.25, -1.24, -1.31, -1.49, -1.57, -1.39, -1.19, -1.2, -1.31, -1.4, -1.4, -1.51, -1.52, -1.31, -1.23, -1.25, -1.28, -1.23, -1.19, -1.31, -1.23, -1.18, -1.29, -1.5, -1.51, -1.38, -1.33, -1.3, -1.31, -1.23, -1.25, -1.36, -1.51, -1.78, -2.03, -1.94, -1.64, -1.41, -1.33, -1.36, -1.4, -1.44, -1.28, -1.14, -1.1, -1.19, -1.26, -1.29, -1.31, -1.3, -1.32, -1.48, -1.65, -1.57, -1.54, -1.52, -1.47, -1.45, -1.65, -1.69, -1.48, -1.41, -1.38, -1.31, -1.37, -1.47, -1.44, -1.41, -1.49, -1.57, -1.69, -1.62, -1.23, -1.14, -1.17, -1.16, -1.16, -1.15, -1.15, -1.27, -1.38, -1.5, -1.66, -1.35, -0.69, -0.74, -1.1, -1.35, -1.26, -1.14, -1.1, -1.19, -1.27, -1.25, -1.2, -1.23, -1.29, -1.47, -1.54, -1.43, -1.37, -1.33, -1.24, -1.3, -1.28, -1.25, -1.05, -0.98, -1.08, -1.4, -1.56, -1.43, -1.31, -1.27, -1.26, -1.32, -1.35, -1.46, -1.58, -1.42, -1.32, -1.29, -1.32, -1.3, -1.22, -1.27, -1.28, -1.23, -1.3, -1.44, -1.53, -1.39, -1.29, -1.27, -1.28, -1.27, -1.34, -1.44, -1.54, -1.68, -1.93, -2, -1.83, -1.59, -1.45, -1.43, -1.45, -1.37, -1.27, -1.2, -1.18, -1.2, -1.24, -1.36, -1.43, -1.37, -1.43, -1.6, -1.69, -1.48, -1.42, -1.3, -1.26, -1.32, -1.56, -1.65, -1.42, -1.34, -1.33, -1.33, -1.35, -1.38, -1.35, -1.35, -1.43, -1.5, -1.61, -1.49, -1.1, -1.04, -1.09, -1.19, -1.21, -1.21, -1.21, -1.34, -1.4, -1.42, -1.6, -1.41, -0.74, -0.7, -1.1, -1.32, -1.19, -1.1, -1.09, -1.23, -1.3, -1.27, -1.24, -1.28, -1.31, -1.43, -1.55, -1.43, -1.42, -1.37, -1.31, -1.27, -1.1, -1.14, -1.04, -1.05, -1.14, -1.36, -1.56, -1.49, -1.42, -1.4, -1.3, -1.27, -1.32, -1.45, -1.61, -1.48, -1.43, -1.36, -1.38, -1.38, -1.26, -1.34, -1.4, -1.29, -1.34, -1.38, -1.51, -1.44, -1.28, -1.32, -1.34, -1.36, -1.4, -1.44, -1.5, -1.54, -1.77, -1.99, -1.93, -1.72, -1.59, -1.5, -1.41, -1.45, -1.46, -1.5, -1.49, -1.47, -1.5, -1.59, -1.61, -1.61, -1.61, -1.67, -1.63, -1.48, -1.36, -1.26, -1.24, -1.34, -1.51, -1.58, -1.39, -1.29, -1.28, -1.2, -1.21, -1.32, -1.33, -1.32, -1.4, -1.37, -1.52, -1.43, -1.01, -0.98, -1.06, -1.17, -1.23, -1.29, -1.4, -1.47, -1.5, -1.43, -1.56, -1.45, -0.81, -0.66, -1.05, -1.3, -1.15, -1.06, -1.08, -1.21, -1.3, -1.32, -1.31, -1.31, -1.34, -1.46, -1.59, -1.5, -1.41, -1.34, -1.35, -1.27, -1.15, -1.16, -1.09, -1.06, -1.12, -1.35, -1.58, -1.46, -1.37, -1.36, -1.35, -1.21, -1.26, -1.44, -1.61, -1.53, -1.42, -1.36, -1.38, -1.44, -1.37, -1.4, -1.46, -1.43, -1.46, -1.49, -1.5, -1.5, -1.33, -1.34, -1.37, -1.41, -1.35, -1.37, -1.46, -1.57, -1.71, -1.94, -1.99, -1.85, -1.65, -1.45, -1.34, -1.53, -1.38, -1.39, -1.42, -1.46, -1.41, -1.41, -1.52, -1.66, -1.63, -1.62, -1.64, -1.53, -1.39, -1.33, -1.29, -1.37, -1.43, -1.53, -1.43, -1.28, -1.25, -1.18, -1.13, -1.21, -1.37, -1.42, -1.41, -1.38, -1.42, -1.39, -1.1, -1.06, -1.08, -1.17, -1.2, -1.36, -1.4, -1.46, -1.46, -1.52, -1.62, -1.53, -0.89, -0.65, -0.98, -1.29, -1.15, -1.07, -1.06, -1.18, -1.28, -1.34, -1.42, -1.35, -1.41, -1.51, -1.63, -1.58, -1.45, -1.37, -1.36, -1.31, -1.23, -1.24, -1.18, -1.13, -1.16, -1.34, -1.59, -1.54, -1.4, -1.36, -1.35, -1.3, -1.37, -1.43, -1.53, -1.51, -1.48, -1.52, -1.52, -1.51, -1.46, -1.4, -1.36, -1.34, -1.32, -1.3, -1.38, -1.52, -1.44, -1.32, -1.34, -1.33, -1.25, -1.27, -1.39, -1.52, -1.64, -1.88, -2.02, -1.94, -1.63, -1.43, -1.33, -1.54, -1.35, -1.23, -1.23, -1.27, -1.19, -1.13, -1.26, -1.32, -1.4, -1.57, -1.62, -1.46, -1.38, -1.37, -1.33, -1.24, -1.24, -1.44, -1.28, -1.19, -1.22, -1.25, -1.21, -1.22, -1.19, -1.23, -1.17, -1.23, -1.28, -1.41, -1.23, -1.1, -1.09, -1.15, -1.2, -1.36, -1.41, -1.42, -1.42, -1.52, -1.6, -1.53, -0.97, -0.66, -0.94, -1.29, -1.18, -1.15, -1.15, -1.18, -1.27, -1.32, -1.44, -1.4, -1.45, -1.46, -1.63, -1.63, -1.52, -1.47, -1.43, -1.39, -1.35, -1.34, -1.41, -1.44, -1.44, -1.53, -1.61, -1.63, -1.63, -1.62, -1.56, -1.54, -1.58, -1.59, -1.56, -1.56, -1.58, -1.55, -1.51, -1.38, -1.32, -1.28, -1.25, -1.22, -1.2, -1.18, -1.25, -1.47, -1.43, -1.3, -1.31, -1.34, -1.37, -1.28, -1.35, -1.48, -1.6, -1.81, -2.04, -2.01, -1.78, -1.57, -1.53, -1.34, -1.24, -1.1, -1.15, -1.17, -1.09, -1.07, -1.1, -1.11, -1.14, -1.57, -1.54, -1.32, -1.34, -1.38, -1.34, -1.23, -1.17, -1.4, -1.16, -1.03, -1.18, -1.29, -1.24, -1.11, -1.09, -1.13, -1.1, -1.17, -1.26, -1.45, -1.26, -1.03, -1.04, -1.16, -1.19, -1.32, -1.55, -1.56, -1.45, -1.44, -1.54, -1.6, -1.03, -0.66, -0.89, -1.27, -1.17, -1.25, -1.33, -1.3, -1.34, -1.38, -1.55, -1.56, -1.6, -1.54, -1.65, -1.67, -1.66, -1.7, -1.7, -1.69, -1.66, -1.65, -1.7, -1.69, -1.65, -1.64, -1.61, -1.62, -1.64, -1.59, -1.49, -1.43, -1.42, -1.39, -1.43, -1.6, -1.48, -1.4, -1.42, -1.31, -1.29, -1.3, -1.23, -1.17, -1.15, -1.14, -1.22, -1.42, -1.46, -1.35, -1.38, -1.43, -1.41, -1.29, -1.35, -1.47, -1.56, -1.69, -1.98, -2.1, -2.01, -1.82, -1.78, -1.29, -1.27, -1.24, -1.21, -1.2, -1.19, -1.18, -1.09, -1.11, -1.21, -1.55, -1.54, -1.33, -1.2, -1.28, -1.28, -1.24, -1.23, -1.47, -1.21, -1.05, -1.14, -1.27, -1.27, -0.99, -1.01, -1.09, -1.13, -1.18, -1.3, -1.51, -1.33, -1.06, -1.12, -1.27, -1.34, -1.39, -1.6, -1.66, -1.59, -1.61, -1.66, -1.62, -1.15, -0.84, -0.89, -1.25, -1.43, -1.49, -1.49, -1.53, -1.57, -1.59, -1.6, -1.62, -1.59, -1.59, -1.65, -1.73, -1.66, -1.63, -1.6, -1.5, -1.48, -1.47, -1.47, -1.4, -1.39, -1.37, -1.54, -1.59, -1.41, -1.34, -1.28, -1.22, -1.23, -1.22, -1.34, -1.61, -1.56, -1.43, -1.37, -1.29, -1.26, -1.24, -1.21, -1.15, -1.13, -1.14, -1.2, -1.35, -1.46, -1.4, -1.4, -1.39, -1.41, -1.39, -1.38, -1.44, -1.56, -1.64, -1.88, -2.07, -2.05, -2, -1.95, -1.36, -1.33, -1.31, -1.31, -1.26, -1.26, -1.28, -1.25, -1.24, -1.3, -1.59, -1.55, -1.34, -1.2, -1.24, -1.3, -1.34, -1.27, -1.5, -1.36, -1.17, -1.28, -1.36, -1.37, -1.26, -1.28, -1.32, -1.32, -1.37, -1.42, -1.51, -1.5, -1.47, -1.52, -1.53, -1.54, -1.56, -1.6, -1.67, -1.72, -1.77, -1.71, -1.62, -1.22, -0.89, -0.86, -1.2, -1.27, -1.24, -1.22, -1.34, -1.28, -1.33, -1.26, -1.27, -1.2, -1.31, -1.59, -1.74, -1.62, -1.46, -1.39, -1.27, -1.37, -1.33, -1.28, -1.23, -1.27, -1.07, -1.37, -1.56, -1.32, -1.22, -1.13, -1.18, -1.25, -1.25, -1.33, -1.55, -1.57, -1.42, -1.37, -1.31, -1.22, -1.18, -1.14, -1.14, -1.15, -1.14, -1.2, -1.3, -1.46, -1.43, -1.35, -1.29, -1.33, -1.42, -1.4, -1.49, -1.63, -1.76, -1.92, -1.99, -1.97, -1.95, -1.75, -1.31, -1.31, -1.32, -1.29, -1.24, -1.2, -1.24, -1.27, -1.36, -1.4, -1.61, -1.57, -1.44, -1.34, -1.36, -1.43, -1.47, -1.41, -1.48, -1.5, -1.58, -1.68, -1.61, -1.54, -1.51, -1.47, -1.49, -1.49, -1.53, -1.54, -1.53, -1.51, -1.49, -1.5, -1.44, -1.41, -1.33, -1.36, -1.35, -1.43, -1.4, -1.3, -1.58, -1.25, -0.76, -0.77, -1.16, -1.15, -1, -1.02, -1.19, -1.2, -1.19, -1.14, -1.21, -1.23, -1.27, -1.51, -1.61, -1.6, -1.47, -1.39, -1.3, -1.32, -1.27, -1.17, -1.12, -1.21, -1.23, -1.42, -1.56, -1.38, -1.21, -1.14, -1.22, -1.3, -1.3, -1.36, -1.53, -1.58, -1.37, -1.31, -1.29, -1.23, -1.09, -1.08, -1.1, -1.11, -1.1, -1.16, -1.25, -1.43, -1.5, -1.39, -1.33, -1.37, -1.43, -1.49, -1.68, -1.84, -1.96, -1.97, -1.96, -1.98, -1.92, -1.66, -1.31, -1.37, -1.33, -1.2, -1.22, -1.19, -1.11, -1.08, -1.2, -1.32, -1.55, -1.61, -1.58, -1.45, -1.41, -1.41, -1.41, -1.45, -1.47, -1.52, -1.53, -1.54, -1.44, -1.34, -1.31, -1.26, -1.23, -1.24, -1.27, -1.31, -1.5, -1.45, -1.22, -1.14, -1.09, -1.08, -1.14, -1.15, -1.07, -1.13, -1.17, -1.25, -1.6, -1.35, -0.8, -0.74, -1.09, -1.15, -1.02, -1.07, -1.18, -1.11, -1.02, -0.97, -1.11, -1.11, -1.22, -1.39, -1.53, -1.56, -1.45, -1.39, -1.34, -1.33, -1.33, -1.33, -1.28, -1.23, -1.25, -1.4, -1.57, -1.49, -1.36, -1.26, -1.18, -1.25, -1.31, -1.36, -1.49, -1.58, -1.28, -1.23, -1.25, -1.17, -1.08, -1.15, -1.11, -1.07, -1.14, -1.2, -1.23, -1.39, -1.56, -1.43, -1.36, -1.43, -1.59, -1.72, -1.78, -1.73, -1.71, -1.75, -1.88, -1.99, -1.93, -1.66, -1.32, -1.36, -1.33, -1.22, -1.28, -1.15, -1.09, -1.09, -1.17, -1.34, -1.6, -1.51, -1.32, -1.18, -1.22, -1.23, -1.17, -1.17, -1.37, -1.51, -1.39, -1.25, -1.14, -1.04, -1.09, -1.04, -1.02, -1.06, -1.11, -1.17, -1.43, -1.44, -1.15, -1.01, -1.05, -1.03, -1.11, -1.08, -1.06, -1.11, -1.17, -1.16, -1.47, -1.41, -0.82, -0.7, -1.04, -1.1, -1.02, -1, -1.12, -1.16, -1.09, -1.05, -1.18, -1.27, -1.26, -1.39, -1.52, -1.58, -1.48, -1.37, -1.31, -1.34, -1.38, -1.34, -1.22, -1.22, -1.24, -1.39, -1.58, -1.45, -1.28, -1.21, -1.19, -1.3, -1.35, -1.37, -1.45, -1.58, -1.42, -1.29, -1.2, -1.12, -1.14, -1.27, -1.23, -1.17, -1.2, -1.29, -1.33, -1.39, -1.57, -1.47, -1.5, -1.63, -1.66, -1.58, -1.53, -1.46, -1.49, -1.6, -1.72, -1.9, -1.94, -1.78, -1.3, -1.29, -1.29, -1.25, -1.32, -1.17, -1.16, -1.17, -1.22, -1.34, -1.59, -1.45, -1.17, -1.08, -1.12, -1.11, -1.07, -1.07, -1.28, -1.4, -1.2, -1.08, -1.04, -1, -0.99, -0.96, -0.95, -0.99, -1.02, -1.09, -1.37, -1.43, -1.2, -1.09, -1.03, -1.03, -1.1, -1.1, -1.07, -1.17, -1.26, -1.2, -1.44, -1.47, -0.84, -0.68, -1, -1.12, -1.04, -1.04, -1.11, -1.24, -1.27, -1.2, -1.16, -1.22, -1.28, -1.39, -1.52, -1.58, -1.38, -1.25, -1.29, -1.31, -1.35, -1.37, -1.3, -1.2, -1.25, -1.43, -1.62, -1.44, -1.24, -1.26, -1.3, -1.32, -1.36, -1.35, -1.42, -1.57, -1.55, -1.31, -1.2, -1.19, -1.27, -1.33, -1.41, -1.35, -1.39, -1.52, -1.56, -1.57, -1.56, -1.57, -1.49, -1.4, -1.34, -1.41, -1.46, -1.4, -1.39, -1.47, -1.56, -1.78, -1.91, -1.84, -1.44, -1.42, -1.41, -1.38, -1.41, -1.36, -1.34, -1.33, -1.39, -1.46, -1.51, -1.38, -1.2, -1.12, -1.09, -1.1, -1.01, -1.01, -1.16, -1.27, -1.01, -0.93, -0.94, -0.95, -0.88, -0.88, -0.94, -0.98, -1.03, -1.11, -1.31, -1.42, -1.27, -1.14, -1.07, -1.09, -1.07, -1.1, -1.13, -1.2, -1.26, -1.19, -1.42, -1.5, -0.88, -0.68, -0.96, -1.12, -0.99, -1, -1.09, -1.21, -1.31, -1.24, -1.17, -1.24, -1.25, -1.45, -1.54, -1.62, -1.45, -1.25, -1.31, -1.34, -1.38, -1.37, -1.32, -1.28, -1.34, -1.48, -1.65, -1.54, -1.41, -1.41, -1.41, -1.41, -1.4, -1.47, -1.51, -1.58, -1.63, -1.41, -1.39, -1.41, -1.46, -1.56, -1.61, -1.6, -1.65, -1.62, -1.6, -1.52, -1.49, -1.55, -1.37, -1.3, -1.34, -1.39, -1.41, -1.38, -1.32, -1.39, -1.44, -1.62, -1.84, -1.87, -1.13, -1.18, -1.19, -1.24, -1.28, -1.25, -1.26, -1.35, -1.39, -1.39, -1.48, -1.35, -1.21, -1.17, -1.08, -1.03, -0.98, -1.06, -1.14, -1.2, -1.03, -0.93, -0.87, -0.88, -0.88, -0.86, -0.9, -0.94, -1.02, -1.08, -1.19, -1.38, -1.28, -1.1, -1.02, -1.06, -1.06, -1.07, -1.14, -1.2, -1.12, -1.01, -1.3, -1.53, -0.96, -0.69, -0.92, -1.15, -1.02, -1.05, -1.07, -1.17, -1.32, -1.27, -1.26, -1.3, -1.35, -1.52, -1.63, -1.59, -1.44, -1.34, -1.33, -1.38, -1.41, -1.42, -1.42, -1.39, -1.41, -1.48, -1.65, -1.62, -1.5, -1.54, -1.57, -1.7, -1.66, -1.74, -1.74, -1.69, -1.69, -1.69, -1.72, -1.71, -1.63, -1.58, -1.54, -1.43, -1.37, -1.36, -1.35, -1.33, -1.42, -1.54, -1.5, -1.4, -1.3, -1.28, -1.28, -1.38, -1.35, -1.36, -1.36, -1.47, -1.73, -1.86, -1.04, -1.05, -1.04, -1.09, -1.07, -1.04, -1.03, -1.05, -1.07, -1.14, -1.45, -1.25, -1.09, -1.03, -0.98, -0.92, -0.93, -1, -1.07, -1.19, -1.12, -0.98, -0.88, -0.91, -0.94, -0.91, -0.89, -0.85, -0.93, -1.02, -1.16, -1.39, -1.26, -1.05, -0.99, -1.01, -1.07, -1.13, -1.15, -1.09, -0.95, -0.88, -1.22, -1.57, -1.05, -0.68, -0.87, -1.19, -1.12, -1.14, -1.25, -1.39, -1.46, -1.41, -1.36, -1.41, -1.39, -1.51, -1.73, -1.65, -1.53, -1.55, -1.54, -1.58, -1.59, -1.62, -1.66, -1.71, -1.71, -1.7, -1.75, -1.79, -1.85, -1.85, -1.79, -1.73, -1.71, -1.75, -1.78, -1.69, -1.68, -1.63, -1.52, -1.45, -1.38, -1.35, -1.35, -1.22, -1.17, -1.26, -1.25, -1.28, -1.31, -1.47, -1.52, -1.38, -1.26, -1.25, -1.31, -1.37, -1.32, -1.29, -1.31, -1.44, -1.62, -1.79, -1.08, -1.03, -1.03, -1.06, -1.04, -1.04, -1.04, -1.05, -1.05, -1.19, -1.41, -1.21, -1.1, -1.05, -1.02, -0.97, -0.95, -0.99, -1, -1.19, -1.11, -0.97, -0.93, -0.93, -0.94, -0.9, -0.89, -0.89, -0.92, -1.02, -1.17, -1.42, -1.27, -1.08, -1.04, -1.06, -1.14, -1.22, -1.24, -1.25, -1.05, -1.01, -1.32, -1.62, -1.19, -0.76, -0.84, -1.15, -1.25, -1.42, -1.53, -1.66, -1.72, -1.69, -1.62, -1.75, -1.79, -1.82, -1.81, -1.8, -1.75, -1.76, -1.75, -1.69, -1.67, -1.65, -1.62, -1.65, -1.64, -1.61, -1.71, -1.7, -1.55, -1.51, -1.4, -1.3, -1.3, -1.36, -1.4, -1.43, -1.59, -1.6, -1.41, -1.35, -1.33, -1.26, -1.25, -1.19, -1.19, -1.27, -1.23, -1.24, -1.25, -1.4, -1.53, -1.42, -1.32, -1.17, -1.1, -1.21, -1.29, -1.26, -1.3, -1.39, -1.56, -1.71, -1.12, -1.07, -1.01, -1, -1.01, -1.03, -1.01, -1.03, -1.06, -1.2, -1.39, -1.17, -1.09, -1.09, -1.13, -1.06, -1, -0.99, -0.99, -1.21, -1.16, -1, -0.99, -0.98, -0.96, -0.92, -0.88, -0.96, -0.97, -1.05, -1.18, -1.41, -1.35, -1.26, -1.23, -1.33, -1.42, -1.48, -1.54, -1.68, -1.7, -1.72, -1.76, -1.68, -1.34, -0.99, -0.85, -1.16, -1.38, -1.54, -1.62, -1.64, -1.74, -1.79, -1.8, -1.78, -1.7, -1.67, -1.71, -1.73, -1.57, -1.63, -1.61, -1.51, -1.49, -1.45, -1.39, -1.43, -1.47, -1.47, -1.63, -1.64, -1.28, -1.27, -1.27, -1.27, -1.29, -1.23, -1.32, -1.43, -1.51, -1.58, -1.39, -1.35, -1.33, -1.31, -1.29, -1.23, -1.25, -1.31, -1.32, -1.28, -1.29, -1.38, -1.52, -1.49, -1.35, -1.11, -1.02, -1.21, -1.24, -1.22, -1.27, -1.29, -1.44, -1.67, -1.11, -1.06, -1, -1.02, -1.09, -1.06, -1.05, -1.07, -1.05, -1.2, -1.4, -1.21, -1.08, -1.08, -1.11, -1.02, -1.02, -0.99, -0.97, -1.17, -1.15, -1.02, -1.1, -1.14, -1.1, -1.15, -1.16, -1.23, -1.27, -1.38, -1.4, -1.4, -1.43, -1.49, -1.54, -1.59, -1.68, -1.68, -1.62, -1.73, -1.86, -1.82, -1.77, -1.68, -1.34, -0.89, -0.79, -1.08, -1.18, -1.13, -1.18, -1.21, -1.48, -1.57, -1.56, -1.53, -1.43, -1.38, -1.53, -1.62, -1.63, -1.61, -1.59, -1.51, -1.49, -1.44, -1.38, -1.4, -1.39, -1.39, -1.55, -1.6, -1.25, -1.2, -1.24, -1.27, -1.21, -1.18, -1.23, -1.27, -1.42, -1.57, -1.41, -1.32, -1.3, -1.31, -1.27, -1.25, -1.25, -1.27, -1.33, -1.32, -1.32, -1.36, -1.51, -1.53, -1.37, -1.17, -1.16, -1.24, -1.2, -1.18, -1.24, -1.23, -1.23, -1.53, -1.09, -1.04, -1.03, -1.02, -1.06, -1.04, -1.05, -1.06, -1.09, -1.24, -1.43, -1.27, -1.21, -1.2, -1.19, -1.22, -1.21, -1.24, -1.2, -1.16, -1.15, -1.16, -1.27, -1.31, -1.25, -1.26, -1.28, -1.3, -1.27, -1.28, -1.26, -1.35, -1.39, -1.25, -1.34, -1.38, -1.35, -1.34, -1.23, -1.27, -1.43, -1.5, -1.6, -1.74, -1.37, -0.75, -0.72, -1.07, -1.13, -0.99, -1.03, -1.12, -1.34, -1.41, -1.38, -1.39, -1.33, -1.22, -1.4, -1.53, -1.58, -1.55, -1.55, -1.41, -1.46, -1.46, -1.44, -1.44, -1.41, -1.4, -1.52, -1.58, -1.34, -1.25, -1.22, -1.19, -1.19, -1.16, -1.15, -1.22, -1.42, -1.57, -1.46, -1.3, -1.27, -1.27, -1.21, -1.21, -1.26, -1.24, -1.22, -1.29, -1.3, -1.3, -1.44, -1.58, -1.35, -1.14, -1.11, -1.08, -1.02, -1.06, -1.05, -1.11, -1.16, -1.37, -1.07, -1.06, -1.03, -1.06, -1.05, -1.06, -1.11, -1.11, -1.12, -1.27, -1.39, -1.3, -1.28, -1.22, -1.21, -1.2, -1.23, -1.18, -1.09, -1.13, -1.11, -0.96, -1.07, -1.05, -0.97, -0.98, -1, -1.07, -1, -1, -1.07, -1.31, -1.39, -1.19, -1.2, -1.28, -1.31, -1.25, -1.23, -1.21, -1.32, -1.49, -1.6, -1.74, -1.42, -0.76, -0.68, -1.01, -1.18, -1.15, -1.13, -1.15, -1.26, -1.32, -1.38, -1.32, -1.24, -1.32, -1.46, -1.51, -1.56, -1.54, -1.51, -1.4, -1.5, -1.51, -1.52, -1.43, -1.41, -1.44, -1.54, -1.58, -1.34, -1.21, -1.15, -1.14, -1.12, -1.22, -1.3, -1.34, -1.42, -1.53, -1.53, -1.29, -1.24, -1.23, -1.19, -1.16, -1.27, -1.25, -1.2, -1.23, -1.26, -1.29, -1.37, -1.55, -1.45, -1.19, -1.05, -1, -0.96, -0.99, -1.08, -1.13, -1.13, -1.21, -1.03, -1.02, -1.05, -1.12, -1.11, -1.08, -1.09, -1.17, -1.15, -1.28, -1.34, -1.06, -0.99, -0.93, -0.98, -1, -0.99, -0.94, -0.9, -1.11, -1.16, -0.95, -0.98, -1.01, -0.9, -0.95, -0.96, -0.94, -0.91, -0.94, -1.05, -1.27, -1.36, -1.16, -1.13, -1.21, -1.2, -1.18, -1.22, -1.31, -1.35, -1.42, -1.41, -1.61, -1.48, -0.8, -0.63, -1, -1.18, -1.09, -1.03, -1.11, -1.17, -1.27, -1.35, -1.28, -1.19, -1.32, -1.47, -1.54, -1.47, -1.39, -1.31, -1.29, -1.34, -1.33, -1.46, -1.38, -1.35, -1.44, -1.55, -1.61, -1.32, -1.09, -1.04, -1.02, -1.06, -1.15, -1.26, -1.35, -1.4, -1.46, -1.58, -1.35, -1.3, -1.29, -1.25, -1.21, -1.27, -1.24, -1.21, -1.31, -1.35, -1.38, -1.42, -1.47, -1.47, -1.2, -1.02, -1, -1.04, -1.01, -1.01, -1.04, -1.06, -1.12, -1.09, -0.99, -1.07, -1.18, -1.16, -1.05, -1.06, -1.11, -1.08, -1.31, -1.32, -1.05, -1, -0.91, -0.98, -0.97, -0.93, -0.93, -0.91, -1.15, -1.15, -0.97, -1.01, -0.99, -0.88, -0.93, -0.94, -0.78, -0.79, -0.84, -0.94, -1.19, -1.31, -1.11, -1.05, -1.08, -1.13, -1.21, -1.18, -1.29, -1.32, -1.27, -1.36, -1.58, -1.53, -0.86, -0.57, -0.94, -1.2, -1.01, -0.9, -1.01, -1.09, -1.24, -1.31, -1.23, -1.1, -1.25, -1.44, -1.51, -1.53, -1.41, -1.31, -1.32, -1.26, -1.18, -1.4, -1.39, -1.36, -1.41, -1.53, -1.63, -1.34, -1.11, -1.06, -1.05, -1.04, -1.1, -1.2, -1.32, -1.36, -1.4, -1.59, -1.43, -1.35, -1.31, -1.3, -1.31, -1.29, -1.36, -1.39, -1.46, -1.49, -1.49, -1.45, -1.47, -1.55, -1.3, -1.11, -1.12, -1.09, -1.06, -1.03, -0.99, -1.01, -1.03, -1.27, -1.19, -1.23, -1.25, -1.24, -1.19, -1.16, -1.13, -1.1, -1.28, -1.27, -1.05, -1.03, -0.93, -0.91, -0.9, -0.96, -0.96, -0.96, -1.11, -1.15, -0.98, -0.94, -0.89, -0.88, -0.9, -0.92, -0.86, -0.85, -0.89, -0.95, -1.13, -1.26, -1.11, -1.06, -1.02, -1.01, -0.99, -0.98, -1.11, -1.22, -1.25, -1.34, -1.56, -1.55, -0.96, -0.57, -0.88, -1.17, -0.97, -0.84, -0.84, -0.91, -1.05, -1.2, -1.23, -1.24, -1.31, -1.36, -1.46, -1.54, -1.43, -1.39, -1.43, -1.3, -1.17, -1.34, -1.38, -1.35, -1.36, -1.48, -1.65, -1.4, -1.19, -1.2, -1.18, -1.08, -1.13, -1.23, -1.33, -1.44, -1.48, -1.57, -1.52, -1.51, -1.5, -1.48, -1.45, -1.43, -1.43, -1.36, -1.35, -1.33, -1.28, -1.21, -1.33, -1.57, -1.39, -1.19, -1.13, -1.14, -1.09, -1, -0.97, -0.98, -1.03, -1.27, -1.24, -1.2, -1.21, -1.16, -1.12, -1.17, -1.21, -1.2, -1.27, -1.25, -1.04, -1.04, -1, -0.99, -0.94, -0.92, -0.94, -0.98, -1.09, -1.15, -1, -0.91, -0.87, -0.85, -0.83, -0.79, -0.85, -0.89, -0.92, -0.97, -1.07, -1.22, -1.12, -1.05, -1.02, -1.03, -0.92, -0.85, -0.96, -1.12, -1.15, -1.2, -1.49, -1.59, -1.05, -0.57, -0.82, -1.13, -0.97, -0.81, -0.79, -0.91, -1.03, -1.19, -1.28, -1.35, -1.39, -1.41, -1.49, -1.54, -1.43, -1.37, -1.33, -1.29, -1.2, -1.32, -1.41, -1.46, -1.47, -1.53, -1.61, -1.55, -1.53, -1.51, -1.44, -1.36, -1.4, -1.44, -1.5, -1.58, -1.63, -1.57, -1.54, -1.53, -1.43, -1.33, -1.35, -1.33, -1.31, -1.21, -1.19, -1.18, -1.06, -1.14, -1.25, -1.46, -1.49, -1.29, -1.19, -1.17, -1.14, -1.04, -0.95, -0.98, -1.04, -1.24, -1.13, -1.03, -1.03, -0.88, -0.82, -0.92, -0.99, -0.97, -1.18, -1.24, -1.08, -1.02, -1.02, -1.02, -0.9, -0.89, -0.91, -0.94, -1.06, -1.16, -1.03, -0.9, -0.88, -0.86, -0.83, -0.79, -0.84, -0.92, -0.94, -0.98, -1.07, -1.25, -1.12, -1.06, -1, -1, -0.91, -0.82, -0.92, -1.04, -1.06, -1.18, -1.49, -1.62, -1.13, -0.61, -0.83, -1.17, -1.07, -0.99, -0.98, -1.11, -1.15, -1.26, -1.38, -1.48, -1.47, -1.52, -1.59, -1.61, -1.57, -1.54, -1.5, -1.49, -1.46, -1.49, -1.54, -1.59, -1.63, -1.63, -1.58, -1.6, -1.66, -1.59, -1.52, -1.43, -1.39, -1.31, -1.25, -1.23, -1.23, -1.4, -1.5, -1.32, -1.27, -1.21, -1.32, -1.29, -1.26, -1.17, -1.12, -1.15, -1.11, -1.12, -1.14, -1.35, -1.52, -1.37, -1.18, -1.1, -1.04, -0.99, -0.99, -1.08, -1.1, -1.13, -1.04, -0.95, -0.87, -0.81, -0.85, -0.95, -0.98, -0.94, -1.16, -1.24, -1.05, -0.98, -1, -0.97, -0.84, -0.82, -0.85, -0.9, -1.04, -1.22, -1.13, -0.94, -0.92, -0.88, -0.87, -0.85, -0.87, -0.92, -0.95, -0.97, -1.05, -1.28, -1.19, -1.09, -0.97, -0.93, -0.88, -0.87, -1, -1.04, -1.15, -1.23, -1.47, -1.61, -1.3, -0.87, -0.84, -1.2, -1.35, -1.33, -1.34, -1.38, -1.42, -1.45, -1.53, -1.58, -1.59, -1.59, -1.67, -1.71, -1.69, -1.65, -1.6, -1.55, -1.47, -1.44, -1.47, -1.46, -1.43, -1.39, -1.68, -1.66, -1.39, -1.26, -1.25, -1.26, -1.2, -1.11, -1, -1.05, -1.11, -1.29, -1.51, -1.34, -1.22, -1.18, -1.25, -1.3, -1.3, -1.13, -1.03, -1.03, -1.06, -1.1, -1.15, -1.28, -1.47, -1.44, -1.24, -1.16, -1.11, -1.1, -1.11, -1.09, -1.08, -0.9, -0.9, -0.85, -0.82, -0.83, -0.89, -0.92, -0.94, -0.96, -1.16, -1.24, -1.06, -1.01, -0.96, -0.93, -0.92, -0.89, -0.88, -0.93, -1.01, -1.22, -1.15, -0.97, -0.92, -0.89, -0.9, -0.87, -0.93, -0.97, -1.1, -1.13, -1.18, -1.3, -1.24, -1.17, -1.13, -1.14, -1.13, -1.2, -1.28, -1.33, -1.4, -1.45, -1.61, -1.65, -1.41, -1.03, -0.86, -1.22, -1.4, -1.34, -1.32, -1.24, -1.25, -1.32, -1.37, -1.34, -1.29, -1.31, -1.53, -1.64, -1.44, -1.38, -1.4, -1.39, -1.36, -1.33, -1.29, -1.27, -1.23, -1.31, -1.64, -1.73, -1.32, -1.14, -1.14, -1.24, -1.2, -1.14, -1.05, -1.03, -1.07, -1.22, -1.45, -1.37, -1.14, -1.05, -1.05, -1.09, -1.11, -0.97, -0.86, -0.89, -1.01, -1.02, -1.06, -1.18, -1.4, -1.48, -1.4, -1.22, -1.05, -1, -0.97, -1.03, -1.07, -0.84, -0.82, -0.83, -0.81, -0.79, -0.85, -0.91, -0.96, -1.03, -1.19, -1.21, -1.1, -0.99, -0.96, -0.95, -0.93, -0.95, -0.96, -0.99, -1.06, -1.16, -1.11, -1.01, -0.98, -0.99, -1.03, -1.04, -1.08, -1.12, -1.16, -1.18, -1.21, -1.28, -1.29, -1.24, -1.2, -1.18, -1.16, -1.12, -1.13, -1.15, -1.09, -1.09, -1.33, -1.59, -1.39, -0.81, -0.75, -1.15, -1.17, -1.11, -1.12, -1.07, -1.06, -1.2, -1.21, -1.19, -1.15, -1.17, -1.35, -1.43, -1.41, -1.32, -1.28, -1.26, -1.27, -1.28, -1.18, -1.11, -1.11, -1.25, -1.52, -1.66, -1.32, -1.11, -1.06, -1.14, -1.14, -1.2, -1.11, -1.11, -1.19, -1.24, -1.41, -1.42, -1.19, -1.07, -1.01, -1.02, -0.88, -0.83, -0.86, -0.87, -0.98, -1.03, -1.04, -1.1, -1.29, -1.44, -1.29, -1.14, -1.13, -1.04, -0.97, -1.04, -1.09, -0.95, -0.93, -0.86, -0.83, -0.8, -0.8, -0.85, -0.91, -1.07, -1.21, -1.23, -1.13, -1.07, -1.06, -1.06, -1.03, -1.02, -1.05, -1.06, -1.1, -1.11, -1.12, -1.07, -1.04, -0.99, -0.98, -0.97, -0.96, -0.91, -1.03, -1, -0.96, -1.19, -1.27, -1.17, -1.15, -1.08, -1.06, -0.81, -0.8, -0.92, -0.8, -0.78, -1.14, -1.57, -1.43, -0.73, -0.68, -1.08, -1.14, -1, -0.99, -1, -0.98, -1.14, -1.22, -1.19, -1.12, -1.12, -1.29, -1.42, -1.46, -1.39, -1.28, -1.23, -1.21, -1.13, -1.08, -1.11, -1.14, -1.11, -1.42, -1.63, -1.35, -1.2, -0.94, -0.77, -0.79, -0.92, -1.12, -1.27, -1.35, -1.3, -1.43, -1.48, -1.16, -1.03, -0.95, -0.94, -0.72, -0.67, -0.83, -0.85, -0.82, -0.84, -0.84, -0.86, -1.05, -1.4, -1.31, -1.18, -1.17, -1.1, -0.99, -1.04, -1.14, -0.95, -0.86, -0.84, -0.83, -0.79, -0.76, -0.8, -0.87, -0.97, -1.2, -1.22, -1.18, -1.12, -1.06, -1.01, -0.99, -0.99, -0.97, -0.92, -0.92, -1.11, -1.14, -0.92, -0.84, -0.72, -0.72, -0.77, -0.77, -0.78, -0.82, -0.75, -0.78, -1.17, -1.35, -1.14, -1.15, -1.14, -1.03, -0.8, -0.8, -0.78, -0.77, -0.72, -0.96, -1.49, -1.47, -0.78, -0.66, -1.03, -1.07, -0.94, -0.96, -0.97, -0.95, -1.02, -1.18, -1.09, -1.09, -1.21, -1.32, -1.5, -1.49, -1.32, -1.23, -1.23, -1.18, -1.19, -1.27, -1.21, -1.17, -1.18, -1.39, -1.56, -1.32, -1.16, -0.81, -0.48, -0.45, -0.75, -1.14, -1.16, -1.3, -1.22, -1.29, -1.49, -1.26, -1.09, -0.97, -0.88, -0.73, -0.75, -0.89, -0.83, -0.43, -0.3, -0.51, -0.68, -0.9, -1.29, -1.32, -1.11, -1.12, -1.18, -1.13, -1.12, -1.11, -0.95, -0.85, -0.8, -0.88, -0.84, -0.78, -0.79, -0.9, -1.02, -1.29, -1.24, -1.1, -1.01, -0.91, -0.87, -0.91, -0.91, -0.9, -0.87, -0.93, -1.14, -1.14, -0.75, -0.63, -0.58, -0.62, -0.67, -0.73, -0.72, -0.73, -0.71, -0.79, -1.11, -1.27, -1.14, -1.11, -0.96, -0.95, -0.85, -0.84, -0.81, -0.86, -0.82, -1.05, -1.51, -1.51, -0.82, -0.63, -1.05, -1.18, -0.99, -0.95, -1.02, -0.97, -1.08, -1.14, -1.09, -1.14, -1.25, -1.34, -1.56, -1.41, -1.18, -1.16, -1.19, -1.23, -1.26, -1.28, -1.2, -1.16, -1.17, -1.32, -1.48, -1.31, -1.12, -0.77, -0.4, -0.51, -0.96, -1.16, -0.95, -1.14, -1.22, -1.24, -1.44, -1.31, -1.06, -1.01, -0.88, -0.89, -0.93, -0.9, -0.87, -0.4, -0.5, -0.79, -0.93, -1.02, -1.21, -1.28, -1.15, -1.17, -1.16, -1.08, -0.99, -0.89, -1.04, -0.84, -0.79, -0.81, -0.78, -0.8, -0.86, -0.91, -0.98, -1.3, -1.2, -1, -0.97, -0.89, -0.85, -0.86, -0.88, -0.86, -0.89, -0.9, -1.1, -1.12, -0.83, -0.7, -0.69, -0.74, -0.73, -0.75, -0.71, -0.69, -0.7, -0.8, -1.06, -1.19, -1.11, -1.06, -0.9, -0.83, -0.79, -0.77, -0.86, -0.85, -0.86, -1.12, -1.5, -1.54, -0.87, -0.63, -0.99, -1.15, -0.94, -0.89, -0.9, -0.96, -1.04, -1.08, -1.06, -1, -1.04, -1.17, -1.57, -1.43, -1.19, -1.21, -1.28, -1.27, -1.27, -1.25, -1.21, -1.25, -1.23, -1.3, -1.49, -1.31, -1.14, -0.86, -0.54, -0.55, -0.78, -0.95, -0.97, -1.12, -1.17, -1.21, -1.35, -1.4, -1.11, -1.05, -1.07, -1.1, -1.11, -1.06, -1.08, -0.96, -1.05, -1.11, -1.12, -1.15, -1.12, -1.12, -1.1, -1.06, -0.97, -0.87, -0.79, -0.73, -1.03, -0.85, -0.76, -0.77, -0.82, -0.86, -0.9, -0.9, -0.97, -1.26, -1.15, -1.03, -1, -0.91, -0.91, -0.89, -0.88, -0.84, -0.84, -0.85, -1.03, -1.12, -0.95, -0.84, -0.85, -0.84, -0.76, -0.73, -0.69, -0.65, -0.67, -0.77, -1, -1.26, -1.25, -1.08, -0.89, -0.79, -0.78, -0.75, -0.78, -0.73, -0.79, -1.08, -1.37, -1.51, -0.91, -0.61, -0.93, -1.07, -0.92, -0.85, -0.8, -0.87, -1, -1.08, -1.06, -0.92, -0.91, -0.92, -1.41, -1.5, -1.3, -1.27, -1.31, -1.27, -1.25, -1.26, -1.23, -1.21, -1.23, -1.31, -1.51, -1.36, -1.21, -1.08, -0.93, -0.73, -0.78, -0.91, -1.14, -1.22, -1.22, -1.21, -1.22, -1.28, -1.24, -1.25, -1.24, -1.23, -1.22, -1.22, -1.19, -1.14, -1.12, -1.09, -1.05, -1.01, -0.95, -0.89, -0.84, -0.76, -0.73, -0.73, -0.78, -0.85, -1.13, -0.94, -0.84, -0.89, -0.89, -0.88, -0.93, -0.94, -1.01, -1.23, -1.11, -1.05, -1.07, -0.93, -0.86, -0.83, -0.79, -0.79, -0.78, -0.82, -0.96, -1.12, -0.99, -0.88, -0.86, -0.82, -0.78, -0.68, -0.67, -0.66, -0.69, -0.79, -1, -1.28, -1.13, -1, -0.84, -0.73, -0.74, -0.76, -0.77, -0.8, -0.86, -1.15, -1.4, -1.52, -0.96, -0.62, -0.89, -1.09, -0.94, -0.89, -0.79, -0.89, -1.02, -1.05, -1.06, -0.99, -1.04, -1.08, -1.33, -1.44, -1.31, -1.33, -1.36, -1.3, -1.28, -1.31, -1.31, -1.29, -1.31, -1.32, -1.33, -1.28, -1.26, -1.24, -1.21, -1.17, -1.16, -1.15, -1.14, -1.12, -1.09, -1.06, -1.02, -1.02, -1.01, -1, -1, -1.01, -1, -0.97, -0.91, -0.86, -0.84, -0.8, -0.78, -0.76, -0.68, -0.6, -0.63, -0.57, -0.67, -0.82, -0.96, -1.11, -1.32, -1.17, -1.07, -1.09, -1.06, -1.02, -1.02, -1.03, -1.05, -1.27, -1.08, -0.94, -0.8, -0.68, -0.73, -0.76, -0.78, -0.78, -0.81, -0.83, -0.95, -1.15, -1.02, -0.92, -0.96, -0.96, -0.9, -0.8, -0.83, -0.83, -0.85, -0.85, -1.04, -1.36, -1.18, -1.03, -0.88, -0.78, -0.77, -0.79, -0.81, -0.92, -1.1, -1.29, -1.37, -1.46, -0.98, -0.63, -0.82, -1.11, -1.02, -1.01, -0.98, -1.05, -1.14, -1.14, -1.2, -1.22, -1.24, -1.23, -1.29, -1.34, -1.3, -1.29, -1.26, -1.22, -1.2, -1.17, -1.15, -1.13, -1.12, -1.08, -1.04, -1.03, -1, -0.98, -0.96, -0.93, -0.91, -0.87, -0.83, -0.81, -0.79, -0.78, -0.75, -0.82, -0.76, -0.74, -0.79, -0.83, -0.82, -0.79, -0.76, -0.72, -0.71, -0.69, -0.69, -0.7, -0.64, -0.64, -0.79, -0.83, -0.95, -1.09, -1.21, -1.25] }, buildings: [[10, 150.4, 7.9, 151.8, 8.9, 154, 5.5, 161.6, 10.4, 158.7, 14.9, 151.9, 20.1, 145.3, 15.8, 150.4, 7.9], [10, 136.8, 31.6, 145, 30.8, 146.5, 47, 138.4, 47.8, 136.8, 31.6], [10, 114, 45.8, 117.7, 45.5, 117.7, 44.9, 122, 44.6, 122.1, 45.1, 124.6, 44.9, 125.5, 56.1, 115, 56.9, 114, 45.8], [10, 26.3, 57.5, 21.3, 65.3, 15.9, 61.9, 14.3, 64.5, 3.7, 63.9, 8.5, 55.2, 7.4, 54.6, 10.7, 49.4, 12.9, 50.8, 13.7, 49.5, 26.3, 57.5], [10, 44.1, 505, 44.3, 499.7, 40.6, 499.6, 40.8, 494.5, 49.8, 494.9, 49.9, 494.3, 56, 494.6, 55.9, 495.1, 63, 495.4, 62.8, 501.8, 61, 501.8, 60.9, 505.7, 44.1, 505], [10, 62.7, 491.9, 55.1, 491.6, 55.1, 492.5, 50.6, 492.4, 50.6, 491.4, 43.3, 491.2, 43.4, 488.8, 40.9, 488.7, 41, 484.1, 43.6, 484.2, 43.7, 482, 46.7, 482.1, 46.7, 480.7, 55.8, 481, 55.8, 482.3, 63.2, 482.7, 62.7, 491.9], [10, 48.9, 461.9, 48.9, 463.2, 43.1, 463, 43.1, 461.1, 43.8, 461.1, 44.1, 451.4, 49.4, 451.6, 49.4, 450.9, 55.2, 451.1, 55.2, 451.9, 65.3, 452.2, 65.1, 462.4, 48.9, 461.9], [10, 48.2, 447.2, 48.4, 441, 47.6, 441, 47.9, 435.6, 49.2, 435.6, 49.4, 429.8, 61.4, 430.2, 61.4, 431, 62, 431, 61.9, 433.3, 61.2, 433.3, 60.9, 444.6, 61.3, 444.6, 61.3, 446.6, 60.7, 446.6, 60.7, 447.6, 48.2, 447.2], [10, 9.4, 475.1, 9.2, 483.9, -21.2, 483.1, -21, 474.2, 9.4, 475.1], [10, 11.5, 464.9, 11.4, 468, 13.5, 468.1, 13.3, 473.1, 11.1, 473, 11.1, 473.8, -18, 472.5, -18, 472.2, -20.3, 472.1, -20, 463.5, 11.5, 464.9], [10, 33.8, 407.5, 33.8, 406.8, 33.2, 406.8, 33.5, 394.5, 37.5, 394.6, 37.5, 394, 50.1, 394.3, 50.1, 395.2, 54.7, 395.3, 54.7, 396.2, 57.8, 396.3, 57.6, 406.9, 54.4, 406.9, 54.4, 407.8, 49.4, 407.7, 49.4, 408.2, 33.8, 407.5], [10, 315.9, 429.4, 315.9, 429.1, 326.9, 428.2, 327.2, 432.5, 330, 432.3, 330.3, 436.7, 327, 437, 327.4, 441.6, 316, 442.5, 316, 442.7, 310.1, 443.2, 310.1, 442.8, 305.8, 443.2, 305.3, 437.7, 303.1, 437.9, 302.5, 430.5, 315.9, 429.4], [10, 56.2, 364.5, 55.9, 369.6, 59, 369.8, 58.5, 378.8, 55.6, 378.6, 55.3, 383.8, 51.5, 383.6, 51.5, 385.2, 44.7, 384.8, 44.8, 383.6, 39.6, 383.3, 39.9, 378.2, 37.2, 378, 37.8, 367.5, 38.1, 367.5, 38.5, 360.6, 43.4, 360.8, 43.2, 363.8, 56.2, 364.5], [10, -1.2, 369.1, -1.2, 368.6, 1.2, 368.7, 1.2, 369.2, 4.6, 369.3, 4.3, 376.8, -7, 376.4, -6.9, 373.4, -13.2, 373.2, -13, 368.7, -1.2, 369.1], [10, 4.1, 355.4, 3.9, 359.2, 1.3, 359.1, 1.1, 364.5, -2.4, 364.3, -2.3, 363.7, -8.7, 363.5, -8.6, 360.5, -13.6, 360.4, -13.5, 355.6, -12.5, 355.7, -12.5, 354.8, 4.1, 355.4], [10, 3.3, 342.1, 3.2, 345.3, 1.3, 345.2, 1.2, 351.4, -6.2, 351.1, -6.2, 351.8, -8.5, 351.7, -8.4, 351.2, -9.6, 351.1, -9.5, 348, -12.5, 347.9, -12.3, 341.7, 3.3, 342.1], [10, 65.8, 327.4, 65.7, 332.6, 68.1, 332.7, 68, 337.6, 65.3, 337.5, 65.3, 338.2, 60.4, 338, 60.4, 337.4, 51.5, 337.1, 51.8, 327, 65.8, 327.4], [10, 91, 317.4, 102.9, 316.5, 103.6, 325.6, 102.9, 325.6, 103.5, 333.4, 97.9, 333.8, 98, 335.1, 92.2, 335.5, 91, 317.4], [10, 55.5, 298.8, 55.5, 298.2, 61, 298.3, 61, 299.3, 66.2, 299.4, 66.1, 300.2, 69, 300.3, 68.9, 306.6, 65.7, 306.5, 65.6, 310.6, 60.8, 310.4, 60.7, 311.4, 54.7, 311.2, 54.7, 310.3, 48.2, 310.1, 48.3, 306.8, 46.3, 306.7, 46.5, 298.6, 55.5, 298.8], [10, 320.7, 360.2, 314.8, 360.8, 314.5, 358.3, 307.8, 359.1, 306.5, 359.9, 303.9, 360, 304, 362.4, 294.9, 363.2, 294, 348.6, 303.9, 347.8, 304.9, 346.5, 308.8, 346.2, 309.7, 347, 315.4, 346.6, 315.3, 344.4, 319.3, 344.2, 320.7, 360.2], [10, 49.3, 292.3, 49.7, 283.9, 68.9, 284.8, 68.8, 287.9, 71.3, 288, 71.1, 293.3, 49.3, 292.3], [10, 108.2, 272.8, 104, 273.1, 104.1, 273.9, 100.4, 274.2, 100.3, 273.6, 93.8, 274.2, 93.4, 269.3, 94.7, 269.1, 94.1, 261.9, 92.9, 262, 92.5, 256.9, 106.8, 255.7, 108.2, 272.8], [10, 293.3, 318.6, 304.2, 318, 304.2, 316.6, 310.6, 316.4, 310.7, 316.9, 318.6, 316.6, 318.9, 325.1, 316.3, 325.2, 316.4, 329.5, 308.2, 329.8, 308.2, 330.9, 302.1, 331.1, 302.1, 330.8, 293.8, 331.2, 293.3, 318.6], [10, 71.5, 275.1, 71.4, 280.1, 68.8, 280.1, 68.7, 283.5, 51.3, 282.9, 51.5, 274.8, 71.5, 275.1], [10, 235.1, 337, 234.3, 326.3, 245.6, 325.4, 246.4, 336.2, 235.1, 337], [10, 56, 272.1, 56.1, 270.1, 53.3, 270, 53.4, 268.1, 52, 268, 52.1, 264.6, 56.5, 264.7, 56.6, 262.8, 70.6, 263.2, 70.5, 267.5, 71.3, 267.5, 71.1, 272.6, 56, 272.1], [10, 51.6, 261, 51.8, 255.9, 56.7, 256.1, 56.9, 249.4, 70.7, 249.8, 70.6, 252.8, 72.2, 252.8, 72, 257.7, 70.5, 257.7, 70.4, 261.7, 51.6, 261], [10, 73, 237, 72.8, 243, 69.9, 242.9, 69.7, 246.7, 49.2, 245.9, 49.6, 236, 73, 237], [10, 192.2, 288.6, 191.7, 281.3, 192.4, 281.3, 192.1, 277.8, 208.7, 276.7, 209, 281.8, 211.5, 281.6, 211.8, 287.2, 192.2, 288.6], [10, 73.5, 198.3, 73.1, 208.1, 64.2, 207.8, 64.1, 210.2, 59, 210, 59.1, 207.4, 54.6, 207.2, 54.9, 197.6, 73.5, 198.3], [10, 187.9, 275.3, 187.1, 264.9, 197.7, 264, 197.7, 264.9, 209, 264, 209.1, 264.8, 212.8, 264.5, 213.2, 270.6, 209.6, 270.8, 209.8, 273.6, 187.9, 275.3], [10, 186.4, 264.2, 186, 259.7, 189.3, 259.5, 188.9, 255.2, 190.9, 255, 190.9, 254.5, 209.8, 252.8, 210.1, 256.3, 208.8, 256.4, 209, 259.1, 210.4, 259, 210.7, 262.1, 186.4, 264.2], [10, 56.5, 197, 56.8, 187.7, 74.1, 188.2, 74, 190.8, 74.4, 190.8, 74.2, 197.5, 56.5, 197], [10, 49.1, 168.8, 55.4, 169, 55.4, 167.9, 62.3, 168.1, 62.4, 166.9, 68.2, 167.1, 68.1, 169.9, 75.3, 170.1, 75, 180.8, 67.8, 180.6, 67.7, 183.2, 63.3, 183.1, 63.4, 181.3, 54.3, 181.1, 54.4, 180.1, 48.8, 180, 49.1, 168.8], [10, 184.1, 252.6, 183.4, 244.9, 185.2, 244.7, 185.1, 244.1, 207.3, 242.1, 208, 250.4, 184.1, 252.6], [10, 305.4, 249.8, 305.4, 251.2, 300.1, 251.4, 300, 250.7, 296.2, 250.9, 296, 246.3, 293.6, 246.4, 293.5, 243.6, 295.6, 243.5, 295.5, 241.5, 300.4, 241.3, 300.4, 240.4, 307.8, 240.1, 307.8, 240.4, 312.6, 240.2, 312.8, 244.3, 316.3, 244.2, 316.5, 249.4, 305.4, 249.8], [10, 143.2, 247.2, 144, 256.7, 125.4, 258.4, 124.5, 248.9, 143.2, 247.2], [10, 251.7, 237.2, 252.4, 245.6, 234.1, 247.1, 233.4, 238.7, 251.7, 237.2], [10, 12, 152.9, 12, 153.5, 14.8, 153.6, 14.6, 160.9, 11.7, 160.8, 11.7, 161.3, -4.9, 160.7, -4.9, 160.2, -7.4, 160.1, -7.2, 155.5, -5.5, 155.5, -5.4, 152.3, 12, 152.9], [10, 233.9, 225, 225.3, 225.7, 224.9, 220.6, 224, 220.7, 223.4, 212, 223.9, 212, 223.6, 208.4, 224.7, 208.3, 224.7, 207.8, 232.5, 207.2, 233.9, 225], [10, 208.7, 228.1, 204.8, 228.4, 204.6, 225.8, 201.9, 226, 201.8, 224.8, 198.4, 225.1, 198.5, 226.4, 196.4, 226.6, 196.2, 223.7, 196.9, 223.6, 195.5, 208.8, 208.3, 207.8, 208.7, 212.2, 207.4, 212.3, 208.7, 228.1], [10, 80.9, 96.1, 80.5, 106.2, 61.3, 105.5, 61.6, 95.4, 80.9, 96.1], [10, 288.6, 182, 288.2, 171.9, 289.3, 171.8, 288.7, 165.2, 295, 164.8, 295.1, 165.2, 299.2, 165, 299.3, 167.5, 300.7, 167.5, 300.7, 167.7, 305.9, 167.5, 306, 171.3, 301.9, 171.4, 302.4, 181.4, 288.6, 182], [10, 53.4, 92.7, 53.7, 82, 69.7, 82.4, 69.7, 83.6, 81.8, 83.9, 81.6, 92.4, 69.4, 92.1, 69.4, 93.1, 53.4, 92.7], [10, 286.7, 151.1, 291.5, 150.8, 291.4, 150.1, 296, 149.8, 296.1, 150.3, 299.8, 150.1, 299.8, 149.5, 305.2, 149.1, 305.5, 152.3, 307.8, 152.1, 308.1, 156.6, 305.8, 156.7, 306.1, 159.9, 301.8, 160.1, 301.8, 160.7, 292.4, 161.3, 292.3, 160.3, 287.3, 160.6, 286.7, 151.1], [10, 117.1, 178, 116, 161.7, 125.7, 161, 126.8, 177.4, 117.1, 178], [10, 198.7, 143.3, 199.3, 151.8, 193.8, 152.3, 193.9, 152.7, 176.9, 154, 176.3, 145.6, 179.9, 145.3, 179.9, 144.7, 198.7, 143.3], [10, 232.9, 149.9, 232.6, 146.1, 228.1, 146.4, 228.4, 150.4, 221.9, 150.9, 221.4, 145.4, 222.9, 145.3, 222.7, 141.9, 234.1, 141, 234.4, 145.3, 239.6, 144.9, 239.3, 140.5, 248.4, 139.8, 248.7, 144.3, 249.9, 144.2, 250.3, 148.6, 232.9, 149.9], [10, 141.3, 148.7, 142, 156.8, 134.1, 157.5, 134, 156.1, 125.8, 156.8, 126, 158.4, 116, 159.3, 115.3, 151, 141.3, 148.7], [10, 188.4, 142.8, 188.2, 140.4, 188.8, 140.3, 188.3, 134.8, 189.5, 134.7, 189.8, 134.3, 193.9, 134, 193.8, 133.1, 197.9, 132.8, 198.1, 135.3, 198.6, 135.3, 199, 140.3, 198, 140.3, 198.1, 141.4, 196, 141.5, 196.1, 142.2, 188.4, 142.8], [10, 279.9, 145.5, 279.9, 144.4, 274.3, 144.9, 273.4, 133.5, 278.8, 133, 278.7, 132.4, 305, 130.2, 306, 143.3, 279.9, 145.5], [10, 111.6, 147.1, 110.7, 137.7, 123.1, 136.7, 123.9, 146, 111.6, 147.1], [10, 302.7, 116.2, 303.2, 122.8, 300.8, 123, 301.1, 127.4, 281.6, 129, 281.1, 122.7, 283.2, 122.5, 282.8, 117.9, 302.7, 116.2], [10, 300.5, 80.8, 295.1, 81, 295.1, 81.8, 291.1, 82, 291.1, 82.9, 282.1, 83.3, 282.1, 83.1, 277.1, 83.3, 277, 79.7, 275.7, 79.8, 275.6, 77.4, 276.8, 77.4, 276.6, 73.4, 281.1, 73.2, 281.1, 72.4, 284.1, 72.3, 284.1, 71.2, 293.3, 70.9, 293.3, 71.4, 300.1, 71.1, 300.5, 80.8], [10, 297.1, 52.7, 297.6, 59.4, 294.9, 59.6, 295.2, 63.6, 292.8, 63.8, 292.9, 65.1, 283.9, 65.8, 283.8, 64.4, 275.8, 65.1, 274.9, 54.5, 297.1, 52.7], [10, 168.6, 55.3, 168.6, 54.9, 165, 55.2, 164.4, 48.5, 168.2, 48.1, 168, 45.9, 187.8, 44.1, 187.8, 44.8, 190.8, 44.5, 191.6, 53.2, 168.6, 55.3], [10, 289.2, 35.4, 289.2, 34.6, 297.5, 33.9, 298.4, 44.3, 297.5, 44.4, 297.8, 48.5, 287.5, 49.3, 287.4, 47.9, 285.3, 48, 285.3, 48.7, 279, 49.3, 279, 48.6, 270.5, 49.3, 269.5, 37, 289.2, 35.4], [10, 167.7, 44, 167.6, 42.5, 164.4, 42.8, 163.9, 37.4, 167.3, 37.1, 167.1, 34.8, 186.8, 33.1, 186.8, 33.9, 189.8, 33.6, 190.6, 41.9, 167.7, 44], [10, 235.3, 31.3, 209.7, 33.3, 209, 24.9, 234.6, 22.8, 235.3, 31.3], [10, 176.9, 30.3, 176.9, 31, 166.3, 31.8, 166.2, 31.4, 156.4, 32.1, 155.8, 23, 159.5, 22.8, 159.4, 22.3, 165.5, 21.9, 165.4, 21.2, 176.2, 20.4, 176.3, 20.8, 187.6, 20, 187.7, 20.8, 189.2, 20.7, 189.6, 26.1, 188.2, 26.2, 188.5, 29.5, 176.9, 30.3], [10, 273.2, 28.8, 272.3, 18.7, 290, 17.2, 290.3, 20.5, 293.4, 20.2, 294, 27, 273.2, 28.8], [10, 210, 22.8, 209.6, 18.1, 212.5, 17.9, 212.3, 15.9, 233.8, 14.1, 234.3, 20.7, 210, 22.8], [10, 292, 1, 292.7, 9, 290.1, 9.2, 290.5, 13.7, 267.7, 15.5, 267.2, 11.1, 265.6, 11.3, 264.8, 3.5, 292, 1], [10, 208.2, 13.6, 207.3, 4.4, 233.8, 2.1, 234.6, 11.5, 208.2, 13.6], [10, 229.1, -10.8, 230, -0.2, 213.2, 1.2, 212.8, -2.7, 211.2, -2.5, 210.7, -9.2, 229.1, -10.8], [10, 166.1, 18.8, 165.5, 11.4, 168.8, 11.1, 168.6, 8.8, 187.1, 7.3, 187.3, 9, 187.7, 9, 188, 12.3, 187.4, 12.3, 187.8, 17.1, 166.1, 18.8], [10, 171.8, -4.5, 178.2, -14.6, 179.1, -14.1, 180.2, -15.8, 187.3, -11.1, 179.7, 0.5, 171.8, -4.5], [10, 167.1, 1.3, 159, -4, 160.2, -5.7, 158.7, -6.7, 171.1, -25.3, 180.6, -19, 167.1, 1.3], [10, 56.7, 55.7, 65.9, 41.2, 74.5, 46.7, 76, 44.3, 83.5, 49.1, 80.5, 53.7, 82.8, 55.1, 82.2, 68.9, 77.1, 68.7, 56.7, 55.7], [10, 59.5, 48.2, 56.2, 45.9, 55, 47.7, 50.4, 44.5, 53, 40.8, 52.3, 40.3, 54.4, 37.2, 53.7, 36.7, 57, 31.9, 59.5, 33.6, 60.5, 32, 67, 36.5, 63.7, 41.3, 64.1, 41.6, 59.5, 48.2], [10, 45.3, 22.9, 51.7, 27, 53.6, 24, 57.1, 26.2, 53.9, 31.2, 53.2, 30.7, 45.5, 43.4, 36.2, 37.4, 45.3, 22.9], [10, 32.7, 36.4, 27.6, 32.9, 28.9, 30.9, 27.2, 29.8, 37.2, 14.2, 44.1, 18.8, 32.7, 36.4], [10, 28.3, 9.6, 32.4, 12.3, 30, 16, 33.1, 18, 29.7, 23.3, 27.2, 21.7, 24.3, 26.3, 25.2, 26.8, 21, 33.4, 15.6, 30, 28.3, 9.6], [10, 325.6, 405.1, 326.8, 417.2, 309.7, 418.7, 309.5, 416.9, 302.1, 417.6, 301.5, 411.3, 305.3, 411, 305, 406.9, 325.6, 405.1], [10, 317.6, 305.7, 313.4, 305.9, 313.3, 304.6, 307.5, 304.9, 307.5, 305.7, 302, 306, 302, 305.7, 297.2, 306, 297.2, 305.3, 293.6, 305.5, 293.2, 297.3, 296.7, 297.1, 296.7, 296.3, 301.7, 296.1, 301.6, 295.3, 307, 295.1, 307, 295.5, 317.1, 294.8, 317.6, 305.7], [10, 331.3, 452.7, 332.3, 464.9, 320.9, 465.8, 320.9, 466.1, 309.1, 467, 308.1, 454.9, 308.8, 454.9, 308.5, 451, 317.3, 450.3, 317.6, 453.8, 331.3, 452.7], [10, 269.9, 206, 270.4, 206, 270.2, 203.7, 278.5, 202.9, 278.7, 205.4, 279.4, 205.3, 279.6, 207.9, 281.4, 207.7, 281.9, 213.2, 280, 213.4, 281.6, 229.9, 272.4, 230.8, 269.9, 206], [10, 277.6, 324.9, 274, 325.2, 274.1, 326.6, 266.8, 327.3, 266.4, 322.6, 265.7, 322.6, 264.4, 308.3, 270.3, 307.8, 269.9, 303.5, 277.1, 302.8, 277.7, 309.1, 276.1, 309.3, 277.6, 324.9], [10, 284.8, 267.7, 285.2, 267.7, 285.7, 276.6, 276.2, 277.1, 276, 273.6, 275.1, 273.7, 274.8, 268.1, 274.9, 268.1, 274.7, 262.8, 274, 262.8, 273.6, 254.6, 284.1, 254, 284.8, 267.7], [10, 295.8, 429.5, 285.6, 430.4, 283.8, 411, 294, 410.1, 295.8, 429.5], [10, 260.1, 205.7, 268.2, 205, 269.8, 224.1, 261.7, 224.7, 260.1, 205.7], [10, 262.8, 68.2, 263.5, 68.1, 264.3, 76.7, 263.6, 76.8, 263.9, 80, 259.5, 80.4, 259.8, 83.1, 253.1, 83.7, 252.4, 75.8, 251.9, 75.9, 251.3, 69.5, 251.8, 69.5, 250.7, 57.2, 256.1, 56.7, 256, 54.8, 261.5, 54.3, 262.8, 68.2], [10, 256.8, 108.7, 260.5, 108.4, 260.3, 106, 266.8, 105.5, 268.5, 126, 265.4, 126.3, 265.6, 129.1, 258.6, 129.7, 256.8, 108.7], [10, 300.2, 456.9, 299.4, 457, 300, 463.7, 293.5, 464.3, 293.3, 462.1, 289.8, 462.4, 289, 453.9, 293.9, 453.5, 293.7, 451.7, 295.5, 451.5, 295.1, 446.7, 299.3, 446.3, 300.2, 456.9], [10, 269.8, 266.2, 270.2, 266.1, 270.6, 269.9, 270, 270, 270.8, 278.3, 266.2, 278.8, 266.1, 278.1, 261.1, 278.6, 260.3, 270.5, 259.9, 270.6, 259.3, 264.6, 259.7, 264.6, 259, 257.7, 262.3, 257.4, 262.1, 255.6, 268.7, 255, 269.8, 266.2], [10, 248.5, 162.8, 260.1, 161.7, 261.7, 180.7, 250.3, 181.8, 248.5, 162.8], [10, 269.8, 411.7, 276.3, 411, 276.6, 413.3, 280.2, 412.9, 280.7, 417.9, 281.1, 417.8, 281.6, 423.6, 281, 423.7, 281.9, 432.3, 270.5, 433.5, 270.1, 429, 271.5, 428.9, 269.8, 411.7], [10, 265.1, 322.4, 253.6, 323.4, 251.9, 304.3, 256.5, 303.9, 256.2, 300.8, 263.1, 300.2, 265.1, 322.4], [10, 244.6, 81, 244, 81, 244.1, 82.7, 240, 83.1, 240.2, 84.5, 233.4, 85.1, 232.7, 77.6, 232, 77.6, 231.5, 71.4, 232.2, 71.4, 231.5, 64.2, 242.9, 63.2, 244.6, 81], [10, 241.3, 105.6, 251.8, 104.8, 252.5, 113.4, 253, 113.3, 253.5, 118.6, 252.7, 118.7, 253.3, 126.4, 243, 127.2, 241.3, 105.6], [10, 283, 363.8, 271.5, 364.8, 270.4, 349.6, 268.5, 349.8, 268.3, 346.7, 270.2, 346.6, 269.9, 342, 281.1, 341.1, 283, 363.8], [10, 233.3, 317.9, 232.1, 305.3, 248.2, 303.9, 249.3, 316.5, 233.3, 317.9], [10, 228.2, 107.2, 235.6, 106.5, 235.8, 109.1, 238, 108.9, 238.9, 119.5, 239.7, 119.4, 239.9, 122.2, 239.2, 122.3, 239.7, 127.6, 230.1, 128.4, 228.2, 107.2], [10, 255, 258.1, 255.5, 264, 255, 264, 255.5, 270, 256.1, 269.9, 256.6, 276, 256.2, 276, 256.4, 278.9, 246.9, 279.7, 246.6, 276.3, 245.4, 276.4, 244.9, 270.3, 245.4, 270.2, 245.1, 265.8, 244.7, 265.9, 244.1, 259.1, 255, 258.1], [10, 236.4, 207.3, 245.5, 207.1, 245.7, 215.8, 245.2, 215.9, 245.3, 221.1, 236.7, 221.3, 236.4, 207.3], [10, 255.4, 339, 260.8, 338.6, 261.1, 342.1, 266.4, 341.7, 266.9, 348.4, 268, 348.3, 268.4, 354.5, 267.6, 354.5, 268.3, 364, 264.5, 364.3, 264.5, 364.6, 259.2, 365, 259, 362.3, 257.3, 362.4, 257, 358.2, 256.1, 358.3, 255.6, 351.4, 256.3, 351.4, 255.4, 339], [10, 258.6, 412.2, 266.2, 411.6, 266.4, 414.1, 268.8, 413.9, 270, 429.8, 260, 430.6, 258.6, 412.2], [10, 217.9, 166.8, 226.5, 166, 227.9, 182, 225.7, 182.2, 225.8, 184.3, 219.5, 184.9, 217.9, 166.8], [10, 225.8, 130.1, 224.8, 130.2, 225.1, 133.9, 217.5, 134.6, 217.2, 130.8, 216.2, 130.9, 214.2, 108.4, 223.7, 107.5, 225.8, 130.1], [10, 216.7, 84.9, 216.5, 83.1, 214.8, 83.3, 214.1, 75.3, 213.4, 75.3, 213, 70.5, 213.7, 70.4, 213.5, 68.2, 212.4, 68.3, 211.9, 63.1, 217.2, 62.6, 217.1, 62.1, 220.5, 61.8, 220.6, 62.5, 223.9, 62.2, 224.4, 67.4, 223.3, 67.5, 223.6, 70.9, 224.4, 70.8, 225, 76.8, 224.2, 76.8, 224.9, 84.1, 216.7, 84.9], [10, 249.6, 366.3, 242.6, 366.7, 242.5, 364, 237, 364.3, 236.3, 352.1, 237.4, 352, 237.1, 344.7, 247.7, 344.2, 247.9, 347.3, 248.2, 347.3, 249.6, 366.3], [10, 256.7, 433.7, 244.2, 434.9, 243, 421.7, 243.8, 421.7, 243.2, 415.3, 245.7, 415, 245.6, 413.4, 254.7, 412.5, 256.7, 433.7], [10, 255.5, 467.4, 253.3, 467.5, 253.4, 469.5, 247.1, 469.9, 246.7, 463.8, 245.2, 463.9, 244.3, 451.2, 247.4, 451, 247.1, 447.4, 253.6, 446.9, 253.9, 450.4, 254.3, 450.3, 255.5, 467.4], [10, 211.1, 433.6, 210.8, 430.4, 209.4, 430.5, 208.6, 421.4, 210.1, 421.3, 210, 420.3, 212.8, 420, 212.5, 417.2, 220.1, 416.4, 220.4, 419.3, 223.1, 419, 223.5, 423.2, 224.8, 423.1, 225.3, 428.9, 223.8, 429, 224.1, 432.4, 211.1, 433.6], [10, 206.4, 309.4, 207.3, 309.3, 207, 306.7, 216.1, 305.8, 216.4, 308.5, 217.2, 308.4, 219.7, 333.9, 209, 335, 206.4, 309.4], [10, 198.1, 123.8, 187, 125, 186.5, 120, 187.5, 119.8, 186.6, 111, 191.5, 110.5, 191.3, 109.3, 196.5, 108.8, 198.1, 123.8], [10, 229.4, 449.3, 230.1, 459.8, 230.7, 459.8, 231.2, 466.1, 229.6, 466.2, 229.9, 470.4, 220, 471.1, 219.4, 464.4, 218.5, 464.5, 218, 457.9, 218.6, 457.8, 218, 450.1, 229.4, 449.3], [10, 183.8, 71.9, 184.6, 71.9, 184.2, 66.4, 187, 66.2, 186.7, 62, 193.2, 61.5, 193.5, 67, 194.1, 67, 194.5, 73.1, 195.2, 73.1, 195.7, 79.8, 195.3, 79.9, 195.8, 87.2, 190, 87.6, 189.8, 85.2, 185.7, 85.5, 185.3, 80.9, 184.4, 81, 183.8, 71.9], [10, 190.1, 161.5, 196.1, 161.1, 196.4, 164.9, 202.7, 164.5, 203.1, 170.3, 205.1, 170.1, 205.5, 175.7, 203.4, 175.8, 203.8, 181.9, 202.2, 182, 202.4, 184.1, 200.2, 184.3, 200.2, 185, 196.1, 185.2, 196.1, 184.6, 194, 184.8, 193.8, 182.7, 191.5, 182.8, 190.1, 161.5], [10, 206.3, 356.3, 207.8, 356.2, 207.6, 353.1, 209.9, 353, 209.7, 349, 217.4, 348.5, 217.6, 352.3, 218.3, 352.3, 218.6, 356.4, 221.4, 356.2, 221.8, 362.7, 219.5, 362.8, 219.8, 366.9, 216, 367.2, 216.3, 370.4, 213, 370.6, 212.8, 367.4, 208.8, 367.7, 208.6, 365.2, 206.9, 365.3, 206.3, 356.3], [10, 204.1, 326.5, 195.5, 327, 194.4, 310.5, 196.6, 310.3, 196.4, 308.1, 202.7, 307.6, 204.1, 326.5], [10, 194.6, 327.2, 191.8, 327.5, 192.2, 331.7, 187.7, 332.1, 187.3, 327.8, 186.3, 327.9, 184.7, 311.3, 186.6, 311.1, 186.4, 309, 192.9, 308.4, 194.6, 327.2], [10, 194.9, 228.7, 183.5, 229.4, 182.5, 214.1, 184.1, 214, 184, 211.4, 191.9, 210.8, 192, 213.2, 193.9, 213.1, 194.9, 228.7], [10, 206.2, 368.9, 205.6, 368.9, 205.8, 371.4, 196.8, 372.2, 196.5, 369.5, 196.2, 369.6, 194.7, 352.1, 204.6, 351.2, 206.2, 368.9], [10, 216.3, 468.5, 213.8, 468.7, 214.1, 472.2, 207.5, 472.7, 207.2, 469.4, 204.4, 469.6, 203, 452, 214.9, 451, 216.3, 468.5], [10, 189.2, 185.7, 185.4, 186, 185.6, 188.4, 178.8, 189, 177.4, 172.9, 178.2, 172.9, 177.6, 166, 187.4, 165.2, 189.2, 185.7], [10, 206.6, 441.8, 199.4, 442.3, 199.2, 440.1, 196.3, 440.2, 195.7, 430.4, 194.9, 430.4, 194.5, 425.2, 195.1, 425.2, 194.9, 421.9, 196, 421.8, 195.8, 418.7, 203.3, 418.2, 203.5, 421.1, 204.8, 421, 205, 425.3, 206.3, 425.2, 206.7, 431.6, 206, 431.6, 206.6, 441.8], [10, 185.8, 328.3, 177.3, 329.2, 176, 312.2, 178.3, 311.9, 178.1, 309.9, 183.9, 309.3, 185.8, 328.3], [10, 173.2, 111.3, 177.4, 110.9, 177.5, 112.3, 184.1, 111.7, 185.2, 123.5, 186.2, 123.4, 186.8, 129.4, 174.9, 130.5, 173.2, 111.3], [10, 163.8, 162.1, 174.4, 161.3, 175.5, 177.8, 175.2, 177.8, 176, 189.7, 166.6, 190.4, 165.8, 178.6, 165, 178.7, 163.8, 162.1], [10, 172.4, 131.3, 158.7, 132.4, 158.2, 125.7, 161.1, 125.5, 160.3, 115.7, 163.4, 115.4, 163.3, 113.4, 170.9, 112.8, 172.4, 131.3], [10, 178.9, 229.4, 179.3, 232.9, 171.8, 233.7, 171.5, 230.4, 169.8, 230.6, 168.4, 215, 172.2, 214.7, 172, 212.4, 179.2, 211.7, 180.9, 229.2, 178.9, 229.4], [10, 189.7, 452.1, 196.3, 451.6, 196.6, 455.2, 200.6, 454.9, 201.1, 461.1, 201.6, 461, 202.5, 473.1, 195.9, 473.6, 195.9, 472.4, 191.2, 472.7, 189.7, 452.1], [10, 172, 259.4, 173.2, 259.3, 172.9, 256.1, 180.6, 255.5, 180.8, 258.6, 183, 258.4, 184.4, 275.2, 183.9, 275.2, 184.8, 286.1, 183.6, 286.2, 183.6, 286.9, 177, 287.5, 177, 286.9, 175, 287.1, 174, 276.2, 173.4, 276.2, 172, 259.4], [10, 165.3, 75.9, 166.1, 75.9, 166.5, 81.1, 165.9, 81.1, 166.5, 89.6, 156.9, 90.3, 156.7, 87.5, 155.8, 87.5, 155.4, 81.6, 154.5, 81.6, 154.2, 76.9, 154.6, 76.8, 153.8, 65, 164.5, 64.3, 165.3, 75.9], [10, 176.3, 329.2, 167.9, 329.9, 166.5, 313, 168.7, 312.8, 168.5, 310.6, 174.7, 310.1, 176.3, 329.2], [10, 187.8, 472.2, 187.1, 472.2, 187.3, 475, 180.7, 475.4, 180.6, 472.9, 179.1, 472.9, 178.9, 469, 178, 469, 177.7, 462.7, 178.2, 462.6, 177.4, 453.8, 185.9, 453.2, 186.5, 461.6, 187.3, 461.6, 187.8, 472.2], [10, 191.7, 367.7, 192.5, 367.7, 192.6, 370.4, 178.9, 371, 178.6, 365.2, 181.3, 365.1, 180.9, 355.8, 177.9, 355.9, 177.7, 351.1, 180.3, 351, 180.2, 350, 190.9, 349.3, 191.7, 367.7], [10, 165.6, 465.2, 169.9, 464.9, 169.7, 462.9, 174.6, 462.5, 174.7, 463.5, 176.2, 463.4, 176.7, 468.9, 176.1, 469, 176.6, 476, 170.3, 476.5, 170.1, 474.2, 166.3, 474.5, 165.6, 465.2], [10, 170, 275.1, 170.7, 275.1, 171, 278.9, 170.6, 278.9, 171.3, 286.5, 161.5, 287.3, 160.8, 279.6, 160.3, 279.7, 159.8, 273.9, 160.4, 273.9, 159.8, 265.2, 162.9, 264.9, 162.3, 258.7, 168.6, 258.1, 170, 275.1], [10, 162.7, 190.1, 153.2, 191.1, 150.7, 168.3, 151.2, 168.2, 151, 166.5, 160, 165.5, 162.7, 190.1], [10, 178.8, 443.6, 172.5, 444.1, 172.4, 442.6, 165.8, 443.2, 164.6, 429.5, 167.4, 429.3, 166.7, 421.6, 171.8, 421.1, 171.8, 421.9, 176.7, 421.5, 178.8, 443.6], [10, 167.5, 328.9, 158.4, 329.7, 158.1, 327.3, 156, 327.5, 154.9, 314.3, 156.9, 314.1, 156.8, 312.2, 164.9, 311.5, 165, 313.5, 166.1, 313.4, 167.5, 328.9], [10, 156.9, 353.5, 163.6, 352.9, 163.9, 356.6, 166.8, 356.3, 166.5, 352.8, 173.6, 352.2, 174.4, 361.1, 172.6, 361.3, 173.4, 370.9, 168.6, 371.3, 168.7, 372.7, 167.2, 372.8, 167.3, 373.7, 165.6, 373.8, 165.5, 372.7, 158.6, 373.3, 156.9, 353.5], [10, 142.5, 213.8, 148.6, 213.2, 148.8, 215.9, 153.1, 215.5, 154.4, 230.5, 143.5, 231.3, 142.5, 213.8], [10, 145.1, 265.7, 150.5, 265.3, 150.8, 269.4, 155.2, 269.1, 156.6, 286.7, 152, 287.1, 152.2, 289.2, 146.9, 289.6, 145.1, 265.7], [10, 140.5, 66.2, 152.7, 65.1, 153.3, 72.8, 152.8, 72.9, 153.2, 77.6, 151.1, 77.8, 152.1, 89.1, 142.5, 89.9, 140.5, 66.2], [10, 148, 189.9, 138.1, 190.8, 137.1, 179.5, 137.7, 179.5, 136.2, 162.8, 145.5, 161.9, 148, 189.9], [10, 145.9, 117.5, 147.7, 117.4, 147.4, 114.4, 153.3, 113.9, 153.5, 116.8, 155.5, 116.6, 156.8, 132.7, 154.1, 133, 154.4, 136.3, 147.7, 136.9, 145.9, 117.5], [10, 152.3, 334.1, 150.9, 334.2, 151.1, 338.7, 144.9, 338.9, 144.7, 334.5, 141.9, 334.6, 141.5, 325.2, 142.9, 325.2, 142.4, 313.6, 145.1, 313.5, 145.2, 315.5, 145.7, 315.5, 145.7, 315, 146.4, 315, 146.3, 313.1, 150.8, 313, 151, 317.7, 151.6, 317.7, 152.3, 334.1], [10, 132.3, 237.2, 130.8, 214.5, 141, 213.9, 142.5, 236.6, 132.3, 237.2], [10, 140.3, 91.6, 132.8, 92.2, 130.4, 62.3, 137.8, 61.7, 140.3, 91.6], [10, 127.4, 171.3, 135.2, 170.7, 136.8, 191.4, 129, 192.1, 127.4, 171.3], [10, 135, 127.5, 136, 127.5, 135.3, 115.7, 141.9, 115.4, 142.4, 125.6, 143.9, 125.5, 144.5, 137.2, 144.1, 137.2, 144.4, 142.8, 135.9, 143.3, 135, 127.5], [10, 130.4, 81.3, 130.9, 81.3, 131.3, 85.3, 130.7, 85.3, 131.4, 92.8, 121.8, 93.8, 121.6, 91.4, 121, 91.5, 119.9, 80.6, 120.3, 80.6, 119.7, 74.2, 122.9, 73.9, 122.6, 70.8, 129.2, 70.2, 130.4, 81.3], [10, 129.8, 217.5, 130.5, 225.2, 130.9, 225.2, 131.4, 231.2, 130.8, 231.2, 131.3, 236, 121.5, 236.9, 121.1, 231.9, 120.7, 232, 120.3, 226.5, 120.7, 226.5, 120, 218.4, 129.8, 217.5], [10, 134.3, 354.4, 146.7, 353.5, 147.8, 368.4, 143.6, 368.6, 143.7, 371.6, 137.5, 371.9, 137.4, 369.3, 135.1, 369.4, 134.3, 354.4], [10, 129.7, 343.1, 127.2, 315.2, 137.2, 314.2, 140.1, 342.2, 129.7, 343.1], [10, 121.6, 117.3, 125.2, 117, 125.1, 116.8, 130.6, 116.2, 131.8, 127.7, 134.2, 127.5, 135.1, 136.7, 128.6, 137.4, 128.5, 136.4, 123.6, 136.9, 121.6, 117.3], [10, 149.5, 478.9, 142.7, 479.3, 142.6, 477.4, 141.7, 477.4, 141.4, 472, 140.3, 472.1, 140.1, 469.5, 140.6, 469.4, 140.5, 466.7, 141.1, 466.7, 140.7, 460.6, 143.4, 460.5, 143.2, 456.1, 145.7, 455.9, 145.8, 458.2, 148.5, 458.1, 148.8, 463.4, 149.7, 463.3, 150.1, 469.7, 149, 469.7, 149.5, 478.9], [10, 114.7, 91.8, 114.9, 94.6, 108.3, 95.2, 107.3, 83.4, 105.9, 83.6, 105.3, 77, 109.9, 76.6, 109.6, 73.9, 116.3, 73.3, 118, 91.5, 114.7, 91.8], [10, 97.1, 222, 97, 221.3, 103.9, 221, 104.4, 228.3, 105.6, 228.3, 105.9, 235.1, 105.3, 235.2, 105.6, 243.1, 95.5, 243.6, 94.5, 222.1, 97.1, 222], [10, 103.5, 355.6, 114.2, 354.7, 114.6, 360.5, 115.6, 361.1, 115.9, 364.2, 115.2, 365.4, 115.9, 374.2, 111, 374.6, 111.1, 376.3, 105.6, 376.8, 105.4, 373.3, 104.9, 373.3, 103.5, 355.6], [10, 125.7, 465.7, 125.9, 469.7, 125.4, 469.8, 125.9, 478, 121.2, 478.3, 121.4, 481.5, 115.7, 481.9, 115.5, 478.9, 111.8, 479.1, 111.1, 466.6, 125.7, 465.7], [10, 91.1, 278.3, 96, 277.8, 96, 276.7, 98.8, 276.5, 98.9, 277.6, 100, 277.5, 100.4, 281.7, 101.4, 281.6, 101, 276.8, 102, 276.8, 102, 276.1, 104.3, 275.9, 104.4, 276.8, 107.8, 276.5, 107.8, 277, 109.8, 276.8, 111.5, 296.7, 105.4, 297.3, 105.3, 296, 98.9, 296.6, 99, 297.8, 92.8, 298.4, 91.1, 278.3], [10, 104.5, 323.9, 104.1, 324, 103.6, 316.8, 112.5, 316.2, 113, 322.3, 113.6, 322.3, 114.6, 335.6, 114.2, 335.6, 114.4, 337.8, 105.6, 338.4, 104.5, 323.9], [10, 87.4, 364.1, 97.6, 363.2, 99.2, 382.4, 89.2, 383.2, 87.4, 364.1], [10, 97.2, 463.8, 106.8, 463.5, 107, 469.5, 108.2, 469.5, 108.6, 480.7, 97.8, 481.1, 97.2, 463.8], [10, 88.6, 451.8, 87.7, 442, 87.4, 442, 86.3, 429.2, 97.4, 428.3, 97.4, 429, 100.7, 428.7, 101.4, 436.6, 96.4, 437, 96.7, 440.4, 102.2, 440, 102.8, 446.4, 102.3, 446.4, 102.7, 450.6, 88.6, 451.8], [10, 83.2, 463, 91.9, 462.3, 92.2, 465.7, 93.6, 465.6, 95.2, 483.9, 85, 484.8, 83.2, 463], [10, 25.5, 287.9, 35.7, 288.1, 35.2, 306.9, 31.1, 306.8, 31.1, 309.6, 24.9, 309.4, 25.5, 287.9], [10, 20, 435.1, 20.7, 435.1, 20.8, 432.9, 29.1, 433.2, 29, 435.4, 29.7, 435.5, 29, 451.5, 19.4, 451.1, 20, 435.1], [10, 35.7, 343.8, 34.9, 343.8, 34.9, 346.9, 28.8, 346.7, 28.8, 343.8, 27.5, 343.8, 27.4, 345.5, 23.6, 345.4, 23.9, 338.8, 27.3, 339, 27.6, 330.5, 35.9, 330.7, 35.7, 343.8], [10, 17.1, 393.2, 23.4, 393.5, 23.2, 397.6, 29.4, 397.9, 29.4, 399, 31.7, 399.1, 31.4, 404.5, 30.2, 404.4, 30, 410.8, 16.4, 410.4, 17.1, 393.2], [10, 20.7, 495.7, 29.8, 495.8, 29.5, 504.1, 29.9, 504.1, 29.7, 509.8, 29.2, 509.8, 29.2, 511.5, 25.7, 511.3, 25.6, 513.8, 20.1, 513.6, 20.7, 495.7], [10, 7, 394.3, 15.8, 394.7, 15.1, 410.3, 11.9, 410.2, 11.9, 410.7, 9.3, 410.6, 9.3, 410.2, 6.3, 410, 7, 394.3], [10, 9.3, 498.2, 18.3, 498.7, 17.8, 509.3, 17.5, 509.3, 17.3, 513.4, 8.6, 513, 9.3, 498.2], [10, 21.7, 309.7, 12.8, 309.4, 13.4, 289.9, 17.1, 290, 17.1, 288.1, 22.5, 288.3, 21.7, 309.7], [10, 44.2, 101.9, 38.5, 101.7, 38.6, 100.1, 34.5, 100, 35, 81.9, 44.8, 82.2, 44.2, 101.9], [10, 5.9, 434.2, 9.6, 434.3, 9.6, 433.9, 15.6, 434.1, 15.5, 439.7, 16.3, 439.8, 16.1, 445.7, 14.1, 445.7, 14, 448.2, 10.6, 448.1, 10.5, 451.5, 5.4, 451.4, 5.9, 434.2], [10, 28.9, 138.6, 24.7, 138.5, 24.7, 139.7, 18.8, 139.5, 19.1, 130.7, 18.6, 130.7, 18.7, 126.7, 19.1, 126.8, 19.3, 122.3, 22.3, 122.4, 22.3, 120, 29.5, 120.2, 28.9, 138.6], [10, 26.3, 225.4, 38.1, 225.7, 37.9, 232.9, 40.9, 233, 40.5, 245.8, 36.7, 245.6, 36.6, 249.6, 27.3, 249.3, 27.4, 245.2, 25.8, 245.2, 26.3, 225.4], [10, 14.1, 224.9, 19.9, 225.2, 19.7, 230.4, 24.5, 230.6, 23.5, 251.3, 12.9, 250.8, 14.1, 224.9], [10, -2.1, 497.7, -0.1, 497.8, 0.1, 492.9, 0.6, 492.9, 0.7, 491.2, 4.9, 491.4, 4.8, 493, 6.8, 493.1, 6.4, 502.4, 7, 502.4, 6.8, 508.6, 6.2, 508.6, 6.1, 511.2, 4, 511.1, 4, 512.9, -1, 512.6, -1, 511, -2.6, 511, -2.1, 497.7], [10, -5.4, 392.7, 3.2, 393, 2.9, 403.1, 3.1, 403.2, 2.9, 409.7, -6.7, 409.5, -6.5, 403.3, -5.7, 403.4, -5.4, 392.7], [10, 8.5, 308.9, -0.6, 308.6, 0.1, 289.3, 3.9, 289.4, 4, 287.6, 9.3, 287.8, 8.5, 308.9], [10, 10.2, 203.7, 9.3, 203.6, 9.2, 206.5, 1, 206.3, 1.1, 203.3, 0.6, 203.3, 0.9, 189.3, 4.6, 189.4, 4.7, 185, 5.5, 185, 5.5, 183.4, 6, 183.4, 6.2, 177.6, 10.8, 177.7, 10.2, 203.7], [10, 4.1, 451.4, -2.7, 451.2, -2.7, 452.4, -8.2, 452.3, -7.8, 439.3, -4.9, 439.4, -4.8, 433.4, 4.6, 433.7, 4.1, 451.4], [10, 10.1, 326.2, 9.6, 338.6, -12.2, 337.7, -11.7, 325.3, 10.1, 326.2], [10, 17.9, 101, 14.8, 100.9, 14.8, 100.5, 8.3, 100.3, 8.6, 90.5, 8.1, 90.5, 8.5, 80.5, 9.1, 80.5, 9.4, 72.5, 18.9, 72.8, 18.6, 80.8, 19.4, 80.8, 19, 90.9, 18.3, 90.8, 17.9, 101], [10, 5.8, 119.5, 11.5, 119.8, 11.4, 122.1, 15.6, 122.3, 14.9, 136.1, 10.2, 135.9, 10.1, 138.9, 4.8, 138.7, 5.8, 119.5], [10, -7.3, 81.5, -6.9, 81.5, -6.6, 73.7, 5.2, 74.2, 4.7, 85.8, 5.4, 85.9, 5.4, 87.4, 3.7, 87.3, 3.3, 98.2, -8, 97.7, -7.3, 81.5], [10, 310.3, 199, 311.1, 210.3, 302.5, 210.9, 302.6, 211.6, 284.2, 212.9, 283.4, 201.4, 294.5, 200.7, 294.8, 205.6, 296.8, 205.4, 296.4, 200, 310.3, 199], [10, 228.4, 259.1, 229.2, 259, 229, 256.7, 236.2, 256.1, 236.4, 258.2, 240.5, 257.9, 242.3, 280.1, 238.2, 280.4, 238.4, 282.2, 230.4, 282.9, 228.4, 259.1], [10, 123.1, 272.7, 132.8, 271.8, 133.6, 280.5, 136.5, 280.3, 137.2, 287.9, 134.1, 288.1, 134.2, 289.5, 130.2, 289.9, 130.4, 291.7, 124.9, 292.2, 123.1, 272.7], [10, -0.7, 249.4, -11, 249, -10.7, 238.7, -12.1, 238.7, -11.9, 232.1, -10.3, 232.1, -10, 221.6, -4.2, 221.8, -4.2, 222.1, 0.3, 222.3, -0.7, 249.4], [10, 273, 464.6, 269.2, 465, 269.4, 467.3, 262.8, 468, 262.6, 465.6, 262.1, 465.7, 260.5, 450.1, 267.4, 449.4, 267.3, 448.1, 271.3, 447.7, 273, 464.6], [10, 180.4, 86.9, 173.2, 87.5, 173.2, 87.1, 170.3, 87.4, 170, 84.5, 169.3, 84.6, 167.9, 69.3, 171.8, 68.9, 171.8, 68.1, 175.8, 67.8, 175.9, 68.6, 178.7, 68.4, 180.4, 86.9], [10, 43.4, 140.5, 42.6, 140.5, 42.4, 146.8, 31.9, 146.3, 32.2, 138.4, 31.6, 138.4, 32, 127, 32.5, 127, 32.8, 120.1, 43.5, 120.6, 43.2, 127.5, 43.9, 127.6, 43.4, 140.5], [10, 272.1, 446.4, 272.5, 446.4, 272.5, 445.8, 277, 445.4, 277, 445.8, 281.1, 445.5, 281.3, 448.4, 283.2, 448.3, 284.2, 462.6, 281.7, 462.8, 281.9, 465.5, 273.6, 466.1, 272.1, 446.4], [10, 76.7, 132.4, 76.3, 142.1, 71, 141.8, 71, 142.4, 65.3, 142.2, 65.3, 141.6, 58.9, 141.3, 58.9, 140.8, 55.3, 140.6, 55.7, 132.3, 59.3, 132.5, 59.3, 131.7, 76.7, 132.4], [10, 139.1, 424.2, 143.4, 423.8, 143.3, 423.3, 147.3, 423, 147.4, 424.7, 152.4, 424.2, 152.2, 421.8, 159.6, 421.1, 160.6, 431.4, 163.8, 431.1, 164.7, 441.6, 149.9, 442.9, 150.3, 447.1, 141.2, 447.9, 139.1, 424.2], [10, 290, 227.9, 297.8, 227.2, 297.8, 226.5, 304.1, 226, 304.2, 226.7, 312.8, 226, 313.2, 230.2, 311.5, 230.4, 312, 235.7, 305, 236.3, 305.1, 237.1, 298.8, 237.6, 298.7, 236.8, 290.8, 237.5, 290, 227.9], [10, 274.1, 178.9, 266.7, 179.5, 266.6, 177.3, 261.9, 177.6, 261.6, 173.4, 261.3, 173.4, 260.8, 167.1, 261, 167.1, 260.5, 160.5, 262.1, 160.4, 261.9, 157.5, 267.7, 157.1, 267.9, 159.5, 270.6, 159.3, 271.2, 168.1, 273.3, 168, 274.1, 178.9], [10, 37, 517.5, 37.1, 515.3, 36.1, 515.3, 36.2, 511, 37.2, 511, 37.3, 508.5, 50.5, 509, 50.4, 513.1, 53.4, 513.2, 53.5, 511.5, 60.8, 511.6, 60.7, 518.4, 53.4, 518.3, 53.4, 517.2, 51.4, 517.1, 51.4, 517.7, 37, 517.5], [10, 73.6, 119.2, 73.6, 119.9, 76, 120, 75.9, 121.8, 78.5, 121.9, 78.3, 127.8, 78, 127.8, 77.9, 129.3, 71.7, 129.1, 71.7, 129.8, 64.4, 129.5, 64.5, 128.9, 60.1, 128.7, 60.4, 119.5, 63.2, 119.6, 63.2, 118.8, 73.6, 119.2], [10, 63.5, 468.6, 63.2, 474.2, 60.7, 474.1, 60.6, 478, 56.8, 477.8, 56.7, 478.4, 51.6, 478.2, 51.6, 477.5, 43.5, 477.1, 43.6, 475.1, 43.2, 475.1, 43.6, 467.6, 50.8, 468, 50.8, 467.5, 54.9, 467.7, 54.9, 468.2, 63.5, 468.6], [10, 15.2, 180.5, 19.7, 180.7, 19.4, 187, 24.5, 187.2, 24.3, 191.6, 24.6, 191.7, 24.5, 195, 23.9, 195, 23.8, 198.5, 24.1, 198.6, 23.9, 203.3, 21.4, 203.2, 21.3, 203.5, 16.3, 203.3, 16.3, 202.2, 14.4, 202.1, 15.2, 180.5], [10, 279.8, 106, 278.3, 106, 278.2, 101.4, 279.2, 101.4, 279.1, 98.9, 286.5, 98.8, 286.5, 97.8, 292.7, 97.7, 292.7, 98, 300, 97.8, 300.1, 105.3, 298.4, 105.3, 298.4, 109, 297.8, 109, 297.8, 111.1, 291.6, 111.2, 291.6, 110.1, 279.8, 110.2, 279.8, 106], [10, 109.7, 447.6, 109.5, 442.7, 107.8, 442.9, 107, 441.7, 106.7, 439.4, 107.2, 438.9, 106.7, 431.9, 108.6, 431.7, 108.4, 428.3, 113.6, 428, 113.5, 427.3, 117, 427, 117.1, 427.7, 121.6, 427.3, 122, 433.6, 121.1, 433.6, 121.5, 440.7, 122.5, 440.6, 122.8, 446.3, 109.7, 447.6], [10, 73.2, 234, 62.2, 233.5, 62.2, 234, 56.6, 233.8, 56.6, 233.3, 54.3, 233.2, 54.3, 233.8, 50.4, 233.6, 50.4, 233.1, 43, 232.8, 43.5, 221.9, 51.1, 222.3, 51.1, 221.7, 54.7, 221.8, 54.7, 222.3, 57.2, 222.4, 57.2, 221.9, 62.6, 222.1, 62.6, 222.3, 73.7, 222.8, 73.2, 234], [10, 127.3, 35.8, 134.3, 35.2, 136.2, 55.8, 129.1, 56.4, 127.3, 35.8], [10, 32.9, 179.6, 28, 179.4, 28.3, 172.5, 33.1, 172.6, 32.9, 179.6], [10, 88, 356.9, 87.8, 350.9, 96.2, 350.7, 96.4, 356.6, 88, 356.9], [10, 115.6, 180.7, 126.1, 179.8, 127.3, 193.4, 116.9, 194.3, 115.6, 180.7], [10, 236.3, 231.8, 241.3, 231.5, 241.7, 237.6, 236.8, 237.9, 236.3, 231.8], [10, 38.1, 179.2, 38.1, 171.7, 41.7, 171.7, 41.8, 179.1, 38.1, 179.2], [10, 220, 52.1, 220.5, 59.5, 211.9, 60.1, 211.3, 52.8, 220, 52.1], [10, 180.6, 425.4, 193.4, 424.4, 194.8, 440.4, 182, 441.4, 180.6, 425.4], [10, 23.9, 483.3, 24, 479.3, 31.4, 479.5, 31.3, 483.6, 23.9, 483.3], [10, 5, 389.9, 5.1, 383.3, 10.1, 383.3, 10.1, 389.9, 5, 389.9], [10, 260.1, 257.2, 256.6, 257.3, 256.3, 251.1, 259.8, 250.9, 260.1, 257.2], [10, 10.2, 242.2, 0.9, 241.9, 1.6, 223, 10.9, 223.3, 10.2, 242.2], [10, 75.6, 158.2, 75.1, 165.9, 58.3, 164.9, 58.7, 157.3, 75.6, 158.2], [10, 19.4, 176.9, 19.7, 171.4, 27.6, 171.8, 27.3, 177.3, 19.4, 176.9], [10, 196.3, 335.6, 204.3, 335, 204.5, 340.4, 196.7, 340.9, 196.3, 335.6], [10, 188.4, 127.2, 195.4, 126.6, 196, 132.6, 188.9, 133.3, 188.4, 127.2], [10, -7.6, 169.6, -7.3, 161.8, 21.4, 163.2, 21, 170.9, -7.6, 169.6], [10, -2.3, 73.4, -2.2, 67.4, 6.2, 67.6, 6.1, 73.6, -2.3, 73.4], [10, 52.8, 355, 53.1, 344.2, 67.7, 344.7, 67.4, 355.5, 52.8, 355], [10, 23.8, 357.5, 20.6, 361, 16.6, 357.4, 19.8, 353.9, 23.8, 357.5], [10, 48.1, 267.5, 48.1, 274.3, 41.3, 274.3, 41.3, 267.5, 48.1, 267.5], [10, 155.8, 344.8, 155.2, 338.4, 162.4, 337.8, 162.9, 344.2, 155.8, 344.8], [10, 236.2, 150.7, 236.6, 156.2, 229.3, 156.6, 228.9, 151.1, 236.2, 150.7], [10, 32.5, 447.5, 39.5, 447.8, 39.2, 454.4, 32.3, 454.1, 32.5, 447.5], [10, 262.7, 29.7, 269, 29.4, 269.2, 33.5, 263, 33.8, 262.7, 29.7], [10, 139, 54.9, 143.8, 54.6, 144.1, 59.2, 139.3, 59.5, 139, 54.9], [10, 290.9, 280.2, 289.8, 267, 315.6, 264.7, 316.8, 277.9, 290.9, 280.2], [10, 43.3, 340.6, 43.2, 346.7, 37, 346.5, 37.2, 340.5, 43.3, 340.6], [10, 98, 349.7, 90.6, 350.3, 89.7, 339.4, 97.1, 338.8, 98, 349.7], [10, 33.2, 436.3, 33.4, 430, 45.4, 430.4, 45.2, 436.7, 33.2, 436.3], [10, 30.1, 508.1, 35.2, 508.4, 34.8, 514.8, 29.8, 514.5, 30.1, 508.1], [10, 116.3, 67.9, 116.1, 61.5, 120.3, 61.4, 120.5, 67.8, 116.3, 67.9], [10, 265.4, 58.5, 265, 52.7, 270.4, 52.3, 270.8, 58.1, 265.4, 58.5], [10, 4.4, 280.6, -2.2, 280.3, -1.9, 273.8, 4.7, 274.1, 4.4, 280.6], [10, 235.5, 226.5, 236.3, 238.1, 229.9, 238.6, 229.1, 226.9, 235.5, 226.5], [10, 224.6, 151.5, 225.4, 159, 219.8, 159.6, 219.1, 152.1, 224.6, 151.5], [10, 152.4, 51.7, 148.5, 51.9, 148.3, 47.3, 152.2, 47.2, 152.4, 51.7], [10, 136.2, 262.9, 143.1, 262.3, 145.6, 290.8, 138.6, 291.4, 136.2, 262.9], [10, 270.1, 114.6, 269.7, 108.3, 275.6, 107.9, 276, 114.3, 270.1, 114.6], [10, 105.7, 69.3, 105.1, 62.8, 115.4, 61.8, 116, 68.4, 105.7, 69.3], [10, 177, 448.2, 177.4, 453.9, 174.1, 454.1, 173.7, 448.4, 177, 448.2], [10, 219.4, 140.3, 219, 135.3, 229.3, 134.2, 229.8, 139.2, 219.4, 140.3], [10, 4.3, 378.7, 4.2, 383.2, 1.1, 383.1, 1.2, 378.6, 4.3, 378.7], [10, 160.4, 55.4, 155.9, 55.5, 155.8, 50.8, 160.3, 50.7, 160.4, 55.4], [10, 278.3, 297.4, 283.2, 297.1, 283.6, 303.9, 278.7, 304.1, 278.3, 297.4], [10, 246.4, 149.6, 251.3, 149.2, 251.9, 155.5, 246.9, 156, 246.4, 149.6], [10, 121.7, 259.7, 128.5, 259.1, 128.9, 264.5, 122.2, 265.1, 121.7, 259.7], [10, 21.7, 474.4, 21.4, 477.9, 15.6, 477.5, 15.8, 474, 21.7, 474.4], [10, 276.3, 159.1, 275.8, 152, 283.1, 151.4, 283.7, 158.6, 276.3, 159.1], [10, 44, 154.8, 44.3, 147.7, 50.8, 147.9, 50.5, 155, 44, 154.8], [10, 22.9, 489.2, 18.7, 489, 18.9, 483.5, 23.1, 483.6, 22.9, 489.2], [10, 118.7, 129.5, 109.5, 130.1, 108.7, 117.8, 117.9, 117.2, 118.7, 129.5], [10, 267, 71, 272.5, 70.7, 272.9, 76.5, 267.3, 76.8, 267, 71], [10, 175, 351.1, 168.6, 351.8, 167.9, 344.1, 174.3, 343.5, 175, 351.1], [10, 117.7, 147.2, 123.6, 146.8, 123.8, 149.5, 117.9, 149.9, 117.7, 147.2], [10, 192.7, 336, 193, 341.5, 189.1, 341.7, 188.7, 336.2, 192.7, 336], [10, 249.2, 223.5, 248.2, 207.5, 251.8, 207.3, 251.7, 206.4, 256.6, 206, 257.7, 222.9, 249.2, 223.5], [10, 15.6, 145.8, 19.6, 145.8, 19.6, 147.7, 21.4, 147.7, 21.4, 151.9, 15.5, 151.8, 15.6, 145.8], [10, 7.6, 485.8, 13.1, 486, 12.9, 491.1, 11.2, 492.7, 11, 497.2, 7.2, 497, 7.6, 485.8], [10, 154.2, 212.4, 164.5, 211.4, 166.2, 227.8, 165.4, 227.9, 165.8, 231.2, 156.2, 232.1, 154.2, 212.4], [10, 253.1, 338.3, 253.2, 343.3, 253.9, 343.3, 254.2, 349.2, 249.5, 349.3, 249.2, 338.4, 253.1, 338.3], [10, 8.7, 351.6, 8.7, 354.5, 4.3, 354.4, 4.3, 354, 3, 354, 3.1, 351.5, 8.7, 351.6], [10, 231, 36.8, 231.8, 46, 212.4, 47.7, 212.4, 47.4, 209, 47.7, 208.2, 38.8, 231, 36.8], [10, 47.8, 79.4, 43.3, 79.3, 43.5, 72.4, 40.6, 72.3, 40.7, 68.7, 48.1, 68.9, 47.8, 79.4], [10, 38.4, 301.4, 40.6, 301.5, 40.6, 303.4, 42, 303.4, 41.8, 310.1, 38.1, 310, 38.4, 301.4], [10, 237, 0.8, 242.7, 0.2, 243.7, 9.1, 241.7, 9.3, 242.1, 12.8, 238.4, 13.2, 237, 0.8], [10, 32, 68.1, 32.1, 57.6, 38.7, 57.7, 38.6, 60.7, 45.9, 60.8, 45.8, 68.3, 32, 68.1], [10, 237.8, 164.9, 246.3, 164.3, 247.5, 180.3, 245.5, 180.4, 245.6, 182.6, 239.2, 183, 237.8, 164.9], [10, 204.4, 340.5, 211.5, 340.1, 211.5, 340.6, 212.8, 340.5, 213.3, 345.7, 204.7, 346.5, 204.4, 340.5], [10, 157.8, 0.8, 163, 4.2, 162.1, 5.5, 164.4, 7, 162.2, 10.3, 154.8, 5.4, 157.8, 0.8], [10, 228, 165.8, 236.4, 165.2, 237.6, 181.1, 235.7, 181.3, 235.8, 183.5, 229.3, 184, 228, 165.8], [10, 76.8, 145.2, 76.5, 150.6, 75.8, 150.6, 75.7, 154.1, 57.7, 153.3, 58.1, 144.4, 76.8, 145.2], [10, 20.6, 84.9, 30, 85.3, 29.7, 92.4, 30.4, 92.4, 30.1, 100, 20, 99.6, 20.6, 84.9], [10, 122.3, 135.5, 116.2, 136, 115.8, 130.9, 119.5, 130.6, 119, 124.5, 121.4, 124.3, 122.3, 135.5], [10, 260.8, 137.2, 260.7, 134.2, 267.9, 133.9, 267.8, 130.7, 270.8, 130.6, 271, 136.8, 260.8, 137.2], [10, 2, 143, -7.6, 142.7, -7.3, 135.8, -8.9, 135.8, -8.7, 130.1, -7, 130.2, -6.5, 117.5, 3, 117.8, 2, 143], [10, 8.4, 260.9, 7.9, 270, -8.2, 269.2, -8.2, 268.6, -10.4, 268.5, -10.1, 261.6, -7.9, 261.7, -7.8, 260, 8.4, 260.9], [10, 240.1, 248.4, 246, 248, 246.1, 249.9, 248, 249.8, 248.2, 253.2, 246.2, 253.4, 246.3, 254.7, 240.6, 255.1, 240.1, 248.4], [10, 53.9, 79.9, 54.3, 69.6, 70.2, 70.2, 70.2, 71.3, 82.1, 71.7, 81.8, 80.3, 69.8, 79.8, 69.8, 80.6, 53.9, 79.9], [10, 23.3, 388.6, 18.8, 388.4, 18.6, 393.1, 16.1, 393, 16.3, 388.3, 16.9, 388.3, 17.2, 381.4, 23.6, 381.7, 23.3, 388.6], [10, 13.5, 45, 19, 36.7, 33.1, 46.1, 32.9, 46.3, 37.7, 49.5, 33.3, 56, 31.6, 54.9, 30.6, 56.5, 13.5, 45], [10, 30.9, 183.2, 37.3, 183.5, 37.3, 186.1, 40.1, 186.2, 39.3, 204, 34, 203.7, 33.9, 204.7, 30.1, 204.6, 30.9, 183.2], [10, 100.2, 19.5, 102.1, 16.4, 100.6, 15.5, 103.8, 10.4, 107.5, 12.6, 107.7, 12.2, 110.3, 13.8, 110, 14.2, 112.8, 15.9, 114.7, 12.7, 120.4, 16.2, 113.4, 27.6, 100.2, 19.5], [10, 92, 30.2, 97.6, 21.1, 107.2, 27, 101.6, 36.1, 92, 30.2], [10, 36.9, -4.4, 42.4, -12.8, 56, -3.9, 55.7, -3.4, 58.2, -1.8, 55.9, 1.7, 61.2, 5.2, 58.3, 9.6, 36.9, -4.4], [10, 80, 19.2, 75.4, 16.2, 76, 15.2, 72.9, 13.2, 79.8, 2.7, 79.3, 2.4, 81.4, -0.9, 81.9, -0.6, 82.5, -1.5, 83, -1.2, 84.6, -3.7, 87.8, -1.6, 86.3, 0.7, 90.2, 3.1, 80, 19.2], [10, 133.2, -2.6, 131.1, 0.6, 132.9, 1.8, 130.1, 6.1, 124.5, 2.5, 124.2, 2.9, 119.6, -0.1, 119.8, -0.4, 114.1, -4, 119, -11.7, 133.2, -2.6], [10, 7.1, 12.1, 5.2, 10.8, 0.3, 18.4, -5.4, 14.7, -1.7, 9.1, -2.2, 8.8, -0.3, 5.9, 0.2, 6.2, 5.3, -1.6, 5.7, -1.4, 6.5, -2.5, 13.6, 2.1, 7.1, 12.1], [10, 83.5, 23.4, 87.2, 17.6, 92, 20.7, 88.3, 26.5, 83.5, 23.4], [10, 98.7, 2.5, 103.4, 5.7, 100.6, 9.8, 95.9, 6.5, 98.7, 2.5], [10, 46, -12.8, 51, -20.5, 72.8, -6.5, 67.8, 1.2, 46, -12.8], [10, 125.6, 8.1, 120.8, 15.7, 103, 4.6, 107.8, -3.1, 125.6, 8.1], [10, 868.3, 128.5, 861.9, 118.3, 874.9, 110.2, 881.2, 120.4, 868.3, 128.5], [10, 877.4, 157.7, 891.8, 148.3, 907.2, 172.3, 888.8, 184.3, 877.4, 157.7], [10, 869.1, 85, 867.7, 85.8, 864.6, 80.7, 865.8, 80, 865.3, 79.2, 879.2, 70.8, 883.4, 77.8, 869.7, 86.1, 869.1, 85], [10, 911.3, 27.4, 902.8, 32.9, 902.1, 31.8, 892.4, 38.1, 893, 39, 889.3, 41.4, 882.4, 30.7, 886, 28.4, 886.3, 28.8, 893.6, 24, 892, 21.6, 895.5, 19.3, 895.2, 19, 902.7, 14.2, 911.3, 27.4], [10, 858.5, 83.5, 859.4, 85.1, 863.4, 82.8, 865.4, 86.3, 863.7, 87.4, 863.9, 87.7, 861.7, 88.9, 862.7, 90.6, 853.3, 96.1, 849.1, 88.8, 858.5, 83.5], [10, 890.4, 95.7, 876.2, 104.5, 872, 97.8, 886.2, 88.9, 890.4, 95.7], [10, 895, 117.6, 887.9, 122.1, 882, 112.7, 889.1, 108.2, 895, 117.6], [10, 835.3, 57.6, 852.6, 47, 856.2, 52.9, 838.9, 63.5, 835.3, 57.6], [10, 855.9, 72.9, 849.9, 76.6, 845.6, 69.7, 841.2, 72.5, 836.8, 65.4, 847.2, 58.9, 855.9, 72.9], [10, 878.5, 70.2, 864.6, 78.5, 864.3, 78, 862.7, 79, 858.8, 72.6, 874.3, 63.3, 878.5, 70.2], [10, 805.1, -14.9, 818.2, -23.2, 846.2, 21.1, 846.9, 20.6, 852.5, 29.2, 831.2, 43.2, 825.6, 34.4, 805.1, -14.9], [10, 855.1, 75.2, 856.4, 77.2, 858.1, 76.2, 860, 79.3, 858.2, 80.4, 859.3, 82.1, 849, 88.4, 844.8, 81.5, 855.1, 75.2], [10, 192.1, 820.9, 192.3, 823.3, 195.1, 823, 195.7, 829, 192.1, 829.4, 192.2, 831.1, 176.5, 832.6, 176.1, 827.9, 174, 828.1, 173.4, 822.5, 192.1, 820.9], [10, 297.3, 806.5, 297.4, 807.7, 300.4, 807.4, 301.1, 814.4, 298.2, 814.7, 298.3, 815.7, 288.3, 816.6, 288.2, 815.6, 281.2, 816.3, 281, 813.2, 279, 813.4, 278.5, 808.7, 280.7, 808.5, 280.6, 808, 297.3, 806.5], [10, 51.3, 815.5, 51, 824.1, 32.7, 823.5, 32.9, 820.2, 31.8, 820.1, 31.9, 814.8, 51.3, 815.5], [10, 52.4, 805, 52.2, 809.5, 51.8, 809.5, 51.7, 813.4, 50.9, 813.3, 50.9, 814.7, 45.9, 814.5, 46, 812.9, 36, 812.6, 35.9, 813.4, 24.9, 813, 25.3, 802.8, 36.4, 803.2, 36.4, 804.4, 52.4, 805], [10, 279.7, 804.4, 279.6, 803.9, 277.4, 804, 276.9, 795.2, 279.2, 795.1, 279.2, 794.3, 299.2, 792.7, 299.8, 802.9, 279.7, 804.4], [10, 184.6, 793.5, 184.7, 794, 192.8, 793.3, 193.5, 801.2, 191.3, 801.4, 191.6, 804.6, 187.4, 805, 187.1, 802, 175.9, 803.1, 175.6, 799.4, 173.4, 799.6, 172.9, 794.6, 184.6, 793.5], [10, 279.4, 793.2, 278.8, 787.2, 280, 787.1, 279.7, 783.4, 294.1, 782, 294.4, 784.9, 298, 784.6, 298.6, 791.3, 279.4, 793.2], [10, 358.5, 778.2, 358.6, 778.6, 359.8, 778.5, 360.1, 782, 360.5, 782, 361, 788.3, 359.6, 788.4, 359.6, 788.8, 355.8, 789.1, 355.8, 789.5, 349.5, 790.1, 349.4, 789.4, 337.4, 790.5, 337.7, 793.9, 330.9, 794.5, 329.7, 781.4, 336.4, 780.8, 336.4, 780.2, 358.5, 778.2], [10, 50.9, 788.3, 50.6, 795.1, 45.5, 794.9, 45.4, 798.3, 40, 798, 40.1, 796.1, 36.8, 796, 36.8, 794.7, 33.2, 794.5, 33.2, 793.8, 29.7, 793.7, 29.6, 797.2, 26.6, 797.1, 26.5, 800.7, 20.1, 800.5, 20.3, 794.2, 13.3, 794, 13.5, 789.5, 17.1, 789.7, 17.2, 786.9, 50.9, 788.3], [10, 53.7, 764.4, 53.3, 773.8, 27.6, 772.7, 27.8, 768.8, 25.3, 768.8, 25.4, 767, 27.9, 767.1, 28, 763.3, 53.7, 764.4], [10, 53.8, 762.4, 28.9, 761.4, 29.3, 751.8, 54.1, 752.8, 53.8, 762.4], [10, 54.3, 750.5, 29.5, 749.5, 29.8, 740, 54.6, 740.9, 54.3, 750.5], [10, 357.2, 747.6, 357.4, 749.6, 358.2, 749.5, 359.3, 761.2, 350.9, 762, 351, 762.8, 341.4, 763.7, 341.3, 763.1, 334.2, 763.8, 333.6, 757.3, 327.7, 757.9, 327, 750.7, 341.9, 749.5, 341.8, 749.1, 357.2, 747.6], [10, 281.2, 769.4, 281.1, 768.2, 278, 768.5, 277.9, 766.8, 276.3, 766.9, 275.9, 763, 277.4, 762.8, 277.2, 761.2, 281.7, 760.8, 281.6, 759.4, 294.8, 758.3, 295.6, 768.2, 281.2, 769.4], [10, 32.9, 725.8, 33, 724.5, 29.4, 724.4, 29.7, 717.4, 33.2, 717.5, 33.3, 716.4, 51.3, 717.1, 51.2, 718.3, 53.5, 718.4, 53.2, 726.6, 32.9, 725.8], [10, 56.1, 704.1, 55.9, 710.7, 53.1, 710.6, 52.9, 714, 34.2, 713.4, 34.4, 707.5, 35.4, 707.5, 35.5, 703.5, 56.1, 704.1], [10, 275.2, 759.5, 274.9, 755.8, 277.6, 755.5, 277.5, 754.4, 274.8, 754.7, 274.5, 751, 305.2, 748.4, 305.9, 756.9, 275.2, 759.5], [10, 91.7, 747, 92.4, 755.5, 90, 755.7, 90, 756, 76.7, 757, 76.6, 756, 74.4, 756.2, 73.7, 748.4, 91.7, 747], [10, 142.2, 742.4, 142.4, 744.4, 145.1, 744.1, 145.7, 750.8, 136, 751.8, 136.2, 753.3, 126, 754.3, 125.8, 752.4, 122, 752.8, 121.2, 744.8, 125.3, 744.4, 125.3, 744.1, 142.2, 742.4], [10, 340.6, 746.3, 340.3, 742.9, 337.6, 743.1, 337.1, 737, 342.6, 736.6, 342.5, 736, 345, 735.9, 344.9, 735.2, 350.8, 734.8, 350.9, 735.6, 358.4, 735.1, 358.9, 740.5, 356.1, 740.7, 356.4, 744.7, 352.7, 744.9, 352.8, 745.3, 340.6, 746.3], [10, 301, 738.9, 301.8, 747.7, 274.5, 750.1, 274.4, 748.6, 272.5, 748.8, 272, 743.4, 273.7, 743.2, 273.6, 741.4, 301, 738.9], [10, 355.4, 724.5, 355.9, 729.1, 357.4, 728.9, 357.8, 732.7, 349.3, 733.5, 349.4, 733.9, 332.8, 735.5, 331.9, 726.8, 355.4, 724.5], [10, 28.8, 698.2, 29.1, 689.1, 54.2, 689.9, 54.2, 690.2, 55.9, 690.3, 55.8, 693.3, 56.9, 693.3, 56.7, 699.2, 28.8, 698.2], [10, 187.6, 734, 188.5, 742.6, 163.3, 745.3, 162.3, 736.4, 187.6, 734], [10, 297.8, 733.8, 295.5, 734, 295.6, 734.4, 284.6, 735.4, 284.7, 736.7, 279, 737.2, 278.8, 736, 272.2, 736.6, 271.4, 727.1, 278, 726.6, 277.9, 725.3, 283.8, 724.8, 283.9, 726.1, 290.3, 725.6, 289.9, 721.3, 296.7, 720.7, 297.8, 733.8], [10, 74.6, 745.9, 73.8, 736.8, 89.9, 735.4, 89.9, 735.8, 93.9, 735.5, 94.7, 744, 74.6, 745.9], [10, 144.2, 730.6, 144.9, 739.7, 130.3, 740.9, 130.3, 740.6, 127.8, 740.8, 127.1, 731.9, 144.2, 730.6], [10, 225, 739.8, 224.9, 739.2, 222.5, 739.4, 221.6, 730, 224.4, 729.7, 224.3, 729.3, 253.2, 726.5, 254.3, 737, 225, 739.8], [10, 162, 735.6, 161.3, 726.8, 186.5, 724.8, 187.3, 733.6, 162, 735.6], [10, 294.6, 708.4, 295.5, 718.2, 274.6, 720.3, 273.6, 710.4, 294.6, 708.4], [10, 99.9, 723.3, 100.4, 728.9, 93.5, 729.4, 93.8, 732.8, 75.3, 734.2, 74.7, 726.6, 77, 726.4, 76.9, 725, 99.9, 723.3], [10, 129.8, 729.5, 129.7, 727.4, 126.7, 727.6, 126.1, 721.2, 128.6, 721, 128.5, 720.6, 140.4, 719.7, 140.5, 721, 143.2, 720.8, 143.9, 728.4, 129.8, 729.5], [10, 335.6, 703.1, 340, 702.8, 340, 702.4, 347.2, 701.9, 347.2, 702.4, 355.4, 701.8, 355.8, 707.4, 354, 707.5, 354.3, 711.7, 349.2, 712, 349.2, 712.9, 340.7, 713.5, 340.6, 712.7, 336.3, 713, 335.6, 703.1], [10, 28, 683.7, 28.2, 675.5, 56.2, 676.8, 56.1, 680.1, 56.8, 680.2, 56.5, 685.1, 28, 683.7], [10, 295.1, 704.1, 270.5, 706, 269.8, 697.3, 294.4, 695.3, 295.1, 704.1], [10, 99.2, 711.9, 99.9, 719.7, 104.9, 719.3, 105.2, 722.5, 99.5, 723, 99.3, 721, 75.6, 723, 74.8, 714, 99.2, 711.9], [10, 143, 708.2, 143.7, 716.9, 133.2, 717.7, 133.3, 719.5, 123.7, 720.3, 123, 710.4, 127.8, 710, 127.7, 709.4, 143, 708.2], [10, 158, 694.1, 169, 693.1, 171, 715.8, 160, 716.8, 158, 694.1], [10, 272.2, 694.3, 271.6, 688.9, 272.3, 688.8, 271.9, 684.9, 273.6, 684.8, 273.6, 684.1, 289.3, 682.4, 289.4, 683.1, 291.9, 682.8, 292.8, 691.7, 289.9, 692, 290, 692.4, 272.2, 694.3], [10, 76.6, 711.4, 75.6, 702.7, 90.9, 701.3, 90.9, 701.8, 98.1, 701.1, 99.1, 710.7, 91.7, 711.5, 91.6, 709.8, 76.6, 711.4], [10, 123.7, 709, 122.8, 698.2, 141.2, 696.7, 142.1, 707.5, 123.7, 709], [10, 247.3, 692.1, 248, 700.9, 233.7, 702.2, 233.9, 705, 222, 706.1, 220.8, 691.6, 232.6, 690.5, 232.9, 693.4, 247.3, 692.1], [10, 31.3, 670.9, 31.4, 668.8, 28.9, 668.7, 29, 664.5, 31.3, 664.6, 31.4, 662.5, 57.6, 663.5, 57.3, 671.9, 31.3, 670.9], [10, 338.7, 697.3, 338.4, 695.4, 332.7, 696, 331.7, 686.7, 334.5, 686.4, 334.4, 685.7, 339.5, 685.1, 340.6, 684, 343, 683.8, 344.6, 684.8, 352.3, 683.9, 353.1, 691.5, 350.2, 691.8, 350.6, 696, 338.7, 697.3], [10, 31.5, 659.8, 31.6, 657.6, 29.3, 657.6, 29.5, 653.1, 31.9, 653.2, 31.9, 651, 58.2, 651.8, 57.9, 660.6, 31.5, 659.8], [10, 32.7, 648.4, 32.8, 642.9, 37.9, 643.1, 38, 639.3, 45.3, 639.5, 45.3, 639, 51.1, 639.1, 51.1, 639.9, 57.9, 640, 57.7, 647.1, 55.2, 647.1, 55.2, 649, 32.7, 648.4], [10, 57.8, 615.3, 57.5, 624.1, 51.7, 623.9, 51.7, 624.6, 44, 624.4, 44, 623.6, 37.1, 623.3, 37.4, 614.6, 57.8, 615.3], [10, 244.3, 655.6, 244.5, 658.7, 245.5, 658.6, 245.9, 662.9, 245.1, 663, 245.3, 665.9, 227.1, 667.5, 227.2, 669.3, 218.1, 670.1, 217.8, 666.4, 217, 666.5, 216.4, 660, 217.2, 659.9, 216.9, 656.3, 225.8, 655.5, 226, 657.3, 244.3, 655.6], [10, 79.3, 686.1, 78.5, 677.7, 93.7, 676.2, 94.5, 684.6, 79.3, 686.1], [10, 322.2, 653.5, 321.6, 646.5, 322.9, 646.4, 322.3, 639, 330.7, 638.3, 331.7, 637.5, 334.8, 637.3, 334.6, 635.1, 343.7, 634.3, 344.3, 641.1, 345, 641, 345.5, 646.6, 345, 646.6, 345.6, 654.4, 336.5, 655.2, 336.2, 652.3, 322.2, 653.5], [10, 42.2, 610.3, 42.2, 609.9, 38.8, 609.8, 39, 605.7, 36.9, 605.6, 37, 602.4, 40.6, 602.5, 40.7, 601.7, 42.5, 601.7, 42.5, 600.2, 58.3, 600.7, 58, 610.8, 42.2, 610.3], [10, 141.2, 650.3, 141.5, 656, 139.1, 656.2, 139.2, 659.2, 127.4, 660, 127.5, 661.1, 113.7, 661.9, 113.1, 651.8, 118.2, 651.5, 118.2, 650.6, 120.1, 650.5, 120.1, 651, 126.5, 650.7, 126.5, 651.1, 141.2, 650.3], [10, 225.4, 654.6, 224.9, 649.5, 227.6, 649.3, 227.3, 645.5, 244.3, 644.1, 244.8, 650.2, 242.9, 650.3, 243.2, 653.2, 225.4, 654.6], [10, 38.4, 596.1, 38.5, 590.5, 42.4, 590.5, 42.5, 585.9, 59, 586.3, 58.8, 596.6, 38.4, 596.1], [10, 80.3, 670.4, 79.9, 667, 77.8, 667.2, 77.3, 661.8, 90.6, 660.5, 90.4, 658.5, 99.7, 657.6, 100.8, 668.4, 80.3, 670.4], [10, 112.3, 647.4, 111.7, 639.2, 115.2, 638.9, 115.2, 638.3, 137.6, 636.5, 138.3, 645.4, 112.3, 647.4], [10, 158.6, 641.4, 157.8, 632.8, 184, 630.4, 184.7, 639, 158.6, 641.4], [10, 95.3, 644.7, 96.1, 653.1, 80.5, 654.5, 79.7, 646.2, 95.3, 644.7], [10, 241.6, 629.3, 242.4, 638.8, 219.7, 640.8, 219.6, 640.2, 217.2, 640.5, 216.5, 632.3, 218.9, 632.1, 218.9, 631.3, 241.6, 629.3], [10, 344.8, 610.2, 344.9, 610.9, 347.6, 610.6, 348.7, 622.2, 346, 622.5, 346.2, 624.9, 339.3, 625.6, 339.1, 623.1, 329.5, 624.1, 329.6, 624.5, 323.9, 625.1, 323.8, 623.3, 320.8, 623.5, 320.1, 615.4, 315, 615.8, 314.4, 609.6, 320.5, 609.1, 321, 614.6, 321.9, 614.5, 321.7, 612.4, 326.8, 611.9, 326.7, 610.7, 331.6, 610.2, 331.7, 611.5, 344.8, 610.2], [10, 78.4, 637.7, 78, 633.3, 80, 633.1, 79.8, 631.2, 77.7, 631.4, 77.3, 627.2, 83.1, 626.7, 82.9, 624.3, 90.4, 623.7, 90.6, 625.8, 98.4, 625.1, 99.3, 635.9, 78.4, 637.7], [10, 263.1, 619.4, 262.3, 610.5, 290.5, 608, 291.3, 616.9, 263.1, 619.4], [10, 323.5, 596.9, 333.8, 596.1, 333.7, 595.3, 343.8, 594.5, 344.3, 600.3, 346.7, 600.1, 347.1, 605.1, 340.8, 605.7, 340.8, 606.5, 334.8, 607, 334.7, 606.3, 331.7, 606.6, 331.7, 607.3, 324.4, 607.9, 323.5, 596.9], [10, 55.1, 558.2, 54.9, 561.3, 56.5, 561.4, 56.3, 565.3, 54.9, 565.2, 54.9, 566.8, 57.6, 567, 57.4, 571, 50.9, 570.7, 50.9, 569.3, 37.2, 568.9, 37.3, 564.8, 36.4, 564.7, 36.5, 562.1, 37.4, 562.2, 37.6, 557.5, 55.1, 558.2], [10, 263, 604.6, 262.1, 595.4, 279.9, 593.8, 280.8, 603, 263, 604.6], [10, 41.9, 554.8, 42.3, 546.5, 58.3, 547.2, 58.3, 548.8, 60.6, 548.9, 60.3, 554.9, 58.2, 554.8, 58.2, 555.5, 41.9, 554.8], [10, 33.7, 543.7, 34, 535.2, 36.1, 535.3, 36.1, 534.8, 63.2, 535.8, 62.8, 544.8, 33.7, 543.7], [10, 338.1, 545.2, 322.5, 546.6, 321.5, 536.5, 337.2, 535, 338.1, 545.2], [10, 236.9, 539, 237.8, 549.7, 234.3, 550, 234.2, 549.2, 232.7, 549.3, 232.8, 550.5, 225.2, 551.2, 224.3, 540, 236.9, 539], [10, 339.1, 526.2, 339.7, 532.5, 338.7, 532.6, 338.8, 534.5, 315.4, 536.9, 314.7, 528.4, 339.1, 526.2], [10, 315.4, 526.1, 314.3, 514.2, 322.1, 513.6, 322, 512.4, 328, 511.9, 328.1, 512.7, 336.4, 512, 336.7, 515.2, 337.2, 515.2, 337.6, 519.4, 336, 519.5, 336.4, 524.3, 315.4, 526.1], [10, 337.3, 501.1, 337.9, 508.6, 317.3, 510.3, 317.2, 509.6, 305, 510.6, 304.3, 501.9, 311.9, 501.3, 312.1, 503.8, 316.6, 503.4, 316.5, 502.9, 337.3, 501.1], [10, 319.1, 552.5, 319.6, 559.8, 312.3, 560.3, 311.5, 553.1, 319.1, 552.5], [10, 318.3, 485.8, 319.7, 499.9, 304.5, 501.2, 303.3, 487.1, 318.3, 485.8], [10, 310.6, 659.3, 307.9, 659.5, 308.2, 662.3, 301.7, 662.9, 299.7, 641.4, 303.9, 641, 303.4, 636.2, 308.4, 635.8, 310.6, 659.3], [10, 322.4, 703, 314.6, 703.8, 313.2, 689.1, 313.9, 689.1, 313.7, 687.1, 320, 686.5, 320.2, 688.4, 321, 688.3, 322.4, 703], [10, 295.6, 588.6, 305.6, 587.9, 306.2, 595.5, 309.7, 595.2, 310.2, 601.7, 307.1, 601.9, 307.8, 609.7, 301.2, 610.3, 301.2, 609.6, 297.2, 609.9, 295.6, 588.6], [10, 323.3, 760.9, 313.3, 761.8, 312.3, 750.5, 311, 750.6, 310.5, 745, 307.8, 745.3, 307.1, 737.5, 311.1, 737.1, 311.1, 736.8, 321.1, 735.9, 323.3, 760.9], [10, 290, 489.1, 301, 488.1, 302.8, 509.5, 291.8, 510.5, 290, 489.1], [10, 290.4, 545.6, 299.3, 544.8, 299.4, 545.6, 304.9, 545.3, 305.6, 557.5, 300.9, 557.7, 301.1, 561.7, 295.9, 562, 295.8, 560.3, 291.7, 560.5, 290.4, 545.6], [10, 303, 687.5, 308.5, 687.1, 308.7, 689.4, 310.8, 689.3, 311.9, 703.7, 304.3, 704.3, 303, 687.5], [10, 287.5, 643.3, 298.3, 642.5, 299.7, 661, 297.6, 661.2, 297.8, 663.8, 289.8, 664.4, 289.6, 662, 289, 662, 287.5, 643.3], [10, 289.5, 564.5, 288.8, 564.5, 288.9, 565.3, 281.4, 566.1, 281.3, 565.2, 280.4, 565.3, 277.7, 538.4, 277.1, 538.5, 276.7, 534.4, 287, 533.4, 287.4, 537.3, 287.1, 537.4, 289.5, 564.5], [10, 258.7, 594.8, 257.8, 585.4, 264.3, 584.8, 264.6, 587.7, 283.9, 585.9, 283.7, 583.2, 290, 582.7, 290.8, 591.9, 258.7, 594.8], [10, 286.2, 662.5, 279.7, 663.1, 279.5, 661.3, 277.4, 661.5, 276.2, 648.2, 275, 648.3, 274.3, 640.1, 284.1, 639.2, 286.2, 662.5], [10, 280.6, 510.3, 280, 503.4, 279.4, 503.4, 279, 498.3, 279.6, 498.2, 279, 491.4, 288.4, 490.5, 289, 497.8, 290, 497.7, 290.4, 501.7, 289.7, 501.7, 290.4, 509.4, 280.6, 510.3], [10, 278, 565.9, 268.7, 566.6, 267.8, 555.4, 268, 555.4, 267.5, 548.2, 268.9, 548.1, 268.8, 547.4, 272.7, 547.1, 272.3, 542.9, 276.5, 542.6, 278, 565.9], [10, 265.1, 649.7, 272.4, 649.1, 272.9, 656.4, 265.7, 656.9, 265.1, 649.7], [10, 267.9, 566.1, 259.9, 566.7, 259.8, 564.9, 255.4, 565.3, 253.8, 544.4, 266.1, 543.4, 267.9, 566.1], [10, 261.7, 495.2, 265.2, 495.1, 265.1, 491.9, 272.7, 491.7, 272.8, 496.3, 273.9, 496.2, 274.2, 506.3, 274, 506.3, 274.2, 512.6, 273.8, 512.6, 273.9, 515.9, 266, 516.2, 266, 515.2, 263.2, 515.2, 263, 510.1, 262.1, 510.2, 261.7, 495.2], [10, 247.6, 496.6, 250.9, 496.4, 250.7, 494.1, 257.4, 493.8, 257.5, 495.6, 258.3, 495.5, 258.6, 499.8, 259.1, 499.7, 259.5, 507.1, 261.2, 507, 262, 521.5, 252.5, 522, 251.9, 512.5, 248.6, 512.7, 247.6, 496.6], [10, 230.9, 592.2, 239.8, 591.6, 240.2, 598.2, 241.2, 598.1, 241.5, 602.3, 241, 602.3, 241.3, 606.8, 239.9, 606.9, 240.2, 610.8, 232.3, 611.3, 230.9, 592.2], [10, 257.8, 769.2, 255.7, 769.5, 255.7, 769.7, 250.6, 770.2, 250.5, 769.5, 247.9, 769.8, 247.6, 766.8, 247, 766.9, 245.5, 752.2, 249.3, 751.9, 249.2, 751, 253.4, 750.6, 253.5, 751.4, 256.1, 751.1, 257.8, 769.2], [10, 227.3, 557.5, 232.8, 557, 232.9, 558.6, 238.6, 558.1, 239.9, 572.7, 228.7, 573.7, 227.3, 557.5], [10, 216.3, 495.3, 226, 494.7, 225.8, 492.3, 231.4, 492, 231.6, 496.6, 229.7, 496.7, 230.2, 505.2, 233.3, 505, 233.5, 509, 230.6, 509.1, 230.8, 512.9, 219.8, 513.6, 219.6, 511.1, 217.2, 511.3, 216.3, 495.3], [10, 244.3, 770.3, 237.5, 770.9, 237.5, 770.7, 234.5, 770.9, 234.2, 768.1, 233.3, 768.2, 232.3, 753.4, 236.2, 753, 236.2, 752.4, 240.1, 752.1, 240.2, 752.7, 242.9, 752.5, 244.3, 770.3], [10, 222, 549.6, 222.7, 556.2, 223, 556.2, 223.6, 562.5, 223.2, 562.5, 223.6, 566, 219.5, 566.4, 219.7, 568, 214, 568.6, 213.3, 562, 212.9, 562.1, 212.4, 557, 212.8, 556.9, 212.1, 550.6, 222, 549.6], [10, 230, 617.6, 220.9, 618.3, 220.4, 611.9, 219.8, 611.9, 218.3, 592.8, 224.1, 592.3, 224.1, 591.9, 227.9, 591.6, 230, 617.6], [10, 231.8, 771.4, 221.2, 772.3, 219.8, 754.5, 223.7, 754.1, 223.6, 753.3, 227.5, 753, 227.5, 753.8, 230.3, 753.5, 231.8, 771.4], [10, 201, 496.8, 212, 495.8, 213.6, 512.7, 211.6, 512.9, 211.8, 515.2, 202.8, 516, 201, 496.8], [10, 206, 596.2, 216, 595.4, 217.7, 615, 214.6, 615.2, 214.7, 616.5, 213.4, 616.6, 213.8, 620.8, 208.2, 621.3, 206, 596.2], [10, 200.5, 597.3, 201.1, 604.8, 201.7, 604.8, 202.4, 613.7, 202.1, 613.8, 202.4, 618.2, 196.4, 618.6, 196.4, 617.6, 191, 618, 190.6, 612, 189.8, 612.1, 189.3, 605.2, 190, 605.1, 189.5, 598.1, 200.5, 597.3], [10, 201.2, 547.1, 209.8, 546.5, 211.5, 567.7, 207.9, 568, 208, 569.8, 203.1, 570.2, 201.2, 547.1], [10, 222.3, 815.8, 213.9, 816.8, 212.6, 805.1, 212.4, 805.1, 211.5, 797.6, 215.3, 797.1, 215.1, 794.9, 220, 794.4, 222.3, 815.8], [10, 189.4, 498.8, 200.5, 497.8, 202.1, 516.1, 191.1, 517.1, 189.4, 498.8], [10, 206.1, 696.2, 210.7, 695.8, 210.8, 696.1, 214.5, 695.8, 216.8, 722.7, 208.4, 723.4, 206.1, 696.2], [10, 202.7, 743.4, 215, 742.4, 216.2, 757.1, 215.5, 757.2, 215.8, 761.2, 216.8, 761.1, 217.2, 766.6, 216.3, 766.7, 216.8, 773, 210.5, 773.5, 210.4, 773, 206.3, 773.4, 205.8, 768, 204.8, 768.1, 204.4, 762.4, 204.9, 762.4, 204.6, 758.5, 204, 758.5, 202.7, 743.4], [10, 186.4, 550, 188.8, 549.8, 188.6, 546.6, 195, 546.1, 195.2, 548.8, 197.4, 548.7, 197.7, 552.5, 198.8, 552.4, 199.2, 557.1, 198.4, 557.1, 198.8, 561.3, 197.4, 561.4, 197.9, 568.3, 190.9, 568.9, 190.3, 562.1, 187.4, 562.3, 186.4, 550], [10, 200.8, 806.3, 199.9, 806.3, 199.6, 798.9, 203, 798.8, 202.9, 796.1, 208, 795.8, 208.3, 804.2, 211.7, 804, 212, 811.3, 209.3, 811.4, 209.6, 817, 201.2, 817.4, 200.8, 806.3], [10, 183.6, 518.2, 171.9, 519.1, 170.6, 501.5, 174.6, 501.2, 174.4, 499.1, 182.1, 498.6, 183.6, 518.2], [10, 207, 723.4, 198.6, 724.1, 196.1, 697.3, 204.5, 696.6, 207, 723.4], [10, 199, 647.3, 207.8, 646.5, 210, 672.4, 201.3, 673.2, 199, 647.3], [10, 186.6, 710.9, 185.2, 695.1, 194.2, 694.3, 195.6, 710.1, 186.6, 710.9], [10, 202.6, 774.8, 192.9, 775.6, 192.8, 773.7, 192.1, 773.8, 190.4, 752.5, 190.9, 752.5, 190.7, 749.2, 199.9, 748.5, 200.1, 751.5, 200.7, 751.4, 202.6, 774.8], [10, 186.9, 616.5, 181.1, 616.9, 181, 615.4, 177, 615.7, 176, 602.9, 176.9, 602.9, 176.6, 599.1, 185.6, 598.4, 186.9, 616.5], [10, 173.1, 552.8, 182.3, 552.2, 183.4, 568, 182.4, 568, 182.6, 570.6, 176.2, 571.1, 176.1, 568.8, 174.3, 568.9, 173.1, 552.8], [10, 196.4, 673.8, 187.6, 674.6, 185.5, 651.3, 187.3, 651.2, 186.8, 644.2, 193.4, 643.6, 193.9, 648.4, 192.4, 648.5, 192.6, 650.7, 194.3, 650.6, 196.4, 673.8], [10, 176.2, 614.7, 175.4, 614.8, 175.5, 616.3, 170.4, 616.8, 170.3, 615.2, 166.7, 615.6, 165.2, 599.5, 168.4, 599.2, 168.2, 597.1, 174.5, 596.5, 176.2, 614.7], [10, 172.9, 693.3, 182.3, 692.6, 184.1, 716.8, 174.8, 717.5, 172.9, 693.3], [10, 171.9, 653.9, 170.2, 654.1, 169.5, 646.6, 181.2, 645.6, 181.9, 653.1, 180.7, 653.3, 182.7, 674.9, 173.9, 675.7, 171.9, 653.9], [10, 163.7, 573.5, 150.4, 574.8, 148.1, 552.3, 150.1, 552.1, 149.4, 545.4, 159.2, 544.4, 159.9, 551.1, 161.4, 551, 163.7, 573.5], [10, 155.7, 501, 161.8, 500.5, 161.9, 501.3, 163.7, 501.1, 163.8, 503, 166.7, 502.7, 168.1, 520.8, 157.3, 521.6, 155.7, 501], [10, 151.7, 611.1, 151.1, 611.1, 150.6, 605.7, 151.1, 605.6, 150.7, 601.1, 151.5, 601.1, 151.2, 598.7, 157.4, 598.1, 157.7, 600.5, 161.4, 600.2, 161.8, 604.3, 162.1, 604.3, 162.7, 609.7, 162.2, 609.7, 162.9, 617.3, 157.2, 617.8, 157.5, 621.4, 153.7, 621.8, 153.5, 619.5, 152.5, 619.6, 151.7, 611.1], [10, 157.3, 647.3, 166.7, 646.6, 168.7, 674.7, 159.5, 675.5, 157.3, 647.3], [10, 143.5, 505.7, 147, 505.3, 146.7, 502.9, 154, 502.1, 155.6, 516.2, 156.5, 516.1, 157.1, 522.3, 145.4, 523.6, 143.5, 505.7], [10, 130.6, 522.7, 128.2, 522.9, 128.4, 525.5, 121.4, 526.1, 121.2, 523.8, 117.8, 524.1, 117, 515.5, 118.8, 515.3, 117.8, 504, 128.8, 503, 130.6, 522.7], [10, 126.5, 601.2, 136.6, 600.4, 138.2, 622.2, 128.2, 623, 126.5, 601.2], [10, 125.5, 682.8, 124.7, 670.9, 139.9, 669.9, 140, 670.7, 141.2, 670.6, 141.6, 677.4, 140.9, 677.5, 141.2, 681.7, 125.5, 682.8], [10, 146.3, 777.6, 138.4, 778.3, 138.1, 775.9, 137.4, 776, 136, 758.9, 140.2, 758.6, 140.3, 760.3, 144.8, 759.9, 146.3, 777.6], [10, 149.8, 799.1, 151.3, 817.1, 142.7, 817.8, 141.2, 799.8, 149.8, 799.1], [10, 116.3, 622.4, 114.9, 604, 118, 603.8, 117.8, 601.4, 125, 600.8, 126.5, 618.5, 125.7, 618.6, 126.5, 629.6, 119, 630.2, 118.6, 622.2, 116.3, 622.4], [10, 123.9, 759.3, 135.2, 758.5, 135.6, 763.8, 132.9, 764, 133.8, 779, 125.2, 779.5, 123.9, 759.3], [10, 131.6, 817.6, 130.3, 800.6, 137.6, 800, 138.8, 817, 131.6, 817.6], [10, 120.4, 780.2, 113.6, 780.7, 113.4, 778.1, 111.4, 778.3, 110.1, 762.5, 118.9, 761.8, 120.4, 780.2], [10, 117.8, 801.5, 124.6, 801, 124.9, 803.8, 127, 803.6, 127.9, 815.2, 126.4, 815.3, 126.7, 818.4, 119.2, 819, 117.8, 801.5], [10, 104.1, 532.8, 101.5, 505.8, 104.3, 505.6, 104.3, 505.3, 109.8, 504.8, 112.5, 532, 104.1, 532.8], [10, 103, 605.8, 103.6, 605.7, 103.5, 604, 111.7, 603.5, 111.9, 605, 112.7, 605, 113.8, 621.7, 104.2, 622.4, 103, 605.8], [10, 96.4, 762.1, 107.1, 761.3, 108.2, 775.7, 106.1, 775.8, 106.5, 781.4, 98, 782, 96.4, 762.1], [10, 119.3, 680.6, 110, 681.4, 109.4, 672.8, 118.6, 672, 119.3, 680.6], [10, 106.1, 803.2, 115, 802.6, 116.1, 819.1, 111.7, 819.4, 111.9, 822.2, 108.1, 822.5, 108, 819.6, 107.2, 819.7, 106.1, 803.2], [10, 102.4, 532.8, 94.1, 533.5, 91.9, 506.4, 100.1, 505.8, 102.4, 532.8], [10, 104.1, 702.8, 112.7, 702.1, 113.5, 713.9, 115.6, 713.7, 116.1, 720.4, 113.8, 720.6, 113.9, 722.7, 113.3, 722.8, 113.6, 727.1, 107.5, 727.6, 107.2, 723.2, 106.3, 723.3, 105.9, 718.3, 105.3, 718.3, 104.1, 702.8], [10, 102, 581.2, 95.1, 581.8, 94.9, 578.9, 92.1, 579.2, 90.6, 562.4, 100.2, 561.5, 102, 581.2], [10, 82.9, 763.4, 90.4, 762.8, 90.8, 767.4, 93.8, 767.1, 95.1, 782.3, 88.9, 782.9, 88.6, 780.4, 84.3, 780.8, 82.9, 763.4], [10, 104, 823.6, 95.3, 824.2, 94.1, 806.5, 94.6, 806.4, 94.5, 804.1, 100.8, 803.6, 100.9, 805.9, 102.7, 805.8, 104, 823.6], [10, 93.9, 602.1, 95.5, 618.4, 88.2, 619.1, 87.9, 616, 85.9, 616.2, 86.2, 619.3, 79, 620, 77.4, 603.7, 93.9, 602.1], [10, 93.2, 523.5, 92.7, 523.5, 93, 527.2, 90.1, 527.5, 90, 526.2, 86.3, 526.5, 86.2, 524.4, 83.9, 524.6, 83.2, 516.4, 81.8, 516.5, 81.3, 509.8, 82.5, 509.7, 82.4, 508.8, 91.8, 508, 93.2, 523.5], [10, 83.4, 783.4, 74.8, 784.4, 73.2, 769.6, 71.9, 769.7, 71.3, 764.2, 76.9, 763.5, 77.2, 765.7, 81.5, 765.2, 83.4, 783.4], [10, 78.8, 561.4, 82.3, 561.1, 82, 557.9, 87.5, 557.5, 87.9, 563.5, 89, 563.4, 90.2, 579.3, 87.3, 579.5, 87.5, 582.4, 80.4, 583, 78.8, 561.4], [10, 91.7, 822.7, 86.4, 823.1, 86.3, 821.9, 82.7, 822.2, 81.4, 804.6, 90.3, 804, 91.7, 822.7], [10, 69.2, 805.7, 78.1, 805, 79.2, 819.9, 78.8, 819.9, 79.1, 822.7, 70.5, 823.4, 69.2, 805.7], [10, 15, 639.6, 23.3, 639.8, 22.5, 665.6, 21.9, 665.5, 21.8, 669.3, 14.2, 669.1, 15, 639.6], [10, 16.4, 772.4, 15.5, 772.4, 15.4, 775.4, 12, 775.3, 12.1, 772.3, 5.3, 772, 5.4, 771.5, 0.4, 771.3, 1.1, 754.7, 5.9, 754.9, 5.9, 754.4, 6.9, 754.5, 7.3, 744.8, 16.5, 745.2, 16.1, 754.8, 17.1, 754.8, 16.4, 772.4], [10, 27, 562.7, 22, 562.6, 22.2, 554.9, 14, 554.6, 14.1, 549.9, 14, 549.9, 14.4, 535.5, 16.7, 535.5, 16.8, 533.4, 23.7, 533.6, 23.4, 545, 27.4, 545.1, 27, 562.7], [10, 4.7, 664.9, 5.6, 639.2, 13.9, 639.5, 13, 665.2, 12.2, 665.2, 12.1, 668.5, 5.1, 668.3, 5.2, 664.9, 4.7, 664.9], [10, -0.1, 814.1, 7.4, 814.5, 7.2, 818.2, 5.9, 818.1, 5.6, 822.6, 7.3, 822.7, 7.7, 814.4, 12.6, 814.7, 11.5, 835.6, -1.2, 835, -0.1, 814.1], [10, 22.1, 621.3, 13.6, 621, 14.5, 596.8, 14.7, 596.8, 14.8, 594.3, 23.1, 594.6, 22.1, 621.3], [10, 10.1, 724.6, 2.6, 724.3, 3.4, 701.4, 4, 701.4, 4.1, 698.4, 11, 698.6, 10.1, 724.6], [10, 11.1, 553.8, 2.2, 553.5, 2.7, 539.9, 2.9, 539.9, 3.2, 533.1, 8.3, 533.3, 8.3, 534.7, 11.8, 534.8, 11.1, 553.8], [10, -1.2, 600.1, 8.7, 600.6, 8.7, 602.2, 11.6, 602.3, 11.5, 607.8, 8.4, 607.7, 8.2, 618.9, 2.1, 618.8, 2.2, 616.2, -1.7, 616.1, -1.2, 600.1], [10, 342.8, 804.7, 342, 795.3, 347.7, 794.8, 347.6, 794.2, 350.2, 794, 350.2, 794.4, 361, 793.5, 361.2, 796.5, 363.9, 796.2, 364.5, 802.8, 342.8, 804.7], [10, 234.8, 808.2, 232.3, 808.4, 232.3, 809.2, 228, 809.6, 227.9, 808.9, 224.1, 809.2, 222.9, 794.5, 223.3, 794.5, 223.1, 791.5, 226.2, 791.2, 226.1, 790.7, 233.3, 790.1, 234.8, 808.2], [10, 224.7, 725.5, 224.3, 721.2, 223.3, 721.2, 222.7, 713.6, 223.5, 713.5, 223.2, 709.9, 230.6, 709.3, 231.3, 716.9, 239.1, 716.2, 238.5, 708.4, 249.7, 707.4, 250.2, 713.8, 248.1, 714, 249, 723.4, 224.7, 725.5], [10, 319.3, 552.6, 321.8, 552.4, 321.8, 551.9, 327.8, 551.3, 327.8, 551.9, 333.3, 551.4, 333.3, 551.1, 339.7, 550.5, 339.8, 551.6, 341.9, 551.4, 342.6, 558.3, 340.6, 558.5, 340.9, 561.5, 336.8, 561.9, 337, 564, 330, 564.7, 329.8, 562.3, 320.3, 563.2, 319.3, 552.6], [10, 121.8, 553.1, 126.2, 552.8, 126.1, 551.6, 127.2, 551.5, 127, 548.1, 124.1, 548.3, 123.9, 544.6, 120.3, 544.9, 120, 541.2, 131, 540, 131.5, 547.5, 128.2, 547.7, 128.4, 551.2, 129.9, 551.1, 129.9, 551.9, 131.6, 551.8, 131.7, 552.4, 133.3, 552.3, 133.9, 561.4, 134.6, 561.3, 134.9, 566.5, 134.5, 566.5, 134.9, 571.9, 134.6, 572, 134.8, 574.6, 123.4, 575.4, 121.8, 553.1], [10, 217.2, 543.1, 217, 538.1, 223.4, 537.9, 223.6, 542.9, 217.2, 543.1], [10, 342.9, 719.4, 342.8, 716.1, 347.1, 716, 347.2, 719.2, 342.9, 719.4], [10, 220, 616.9, 220.6, 627, 217.4, 627.2, 216.7, 617.1, 220, 616.9], [10, 142.7, 818.6, 143.2, 825.4, 139.6, 825.6, 139.1, 818.8, 142.7, 818.6], [10, 269.6, 534.2, 269.2, 530.5, 275.8, 529.9, 276.2, 533.5, 269.6, 534.2], [10, 118.1, 734.2, 118.9, 744, 113.3, 744.4, 112.5, 734.6, 118.1, 734.2], [10, 130.6, 820.7, 131.2, 827.2, 127, 827.6, 126.5, 821.1, 130.6, 820.7], [10, 1.2, 567.9, 6.5, 568, 6.5, 571, 1.1, 570.9, 1.2, 567.9], [10, 295.4, 604.9, 288.7, 605.3, 288.5, 601.8, 295.2, 601.4, 295.4, 604.9], [10, 331.3, 702.4, 325.7, 702.9, 325.4, 699.6, 331, 699.1, 331.3, 702.4], [10, 161.1, 631.4, 160.9, 626.8, 165.3, 626.6, 165.5, 631.2, 161.1, 631.4], [10, 138, 626.8, 138.5, 633.8, 130.6, 634.5, 130.1, 627.5, 138, 626.8], [10, 168, 524.6, 172.1, 524.4, 172.4, 530.8, 168.4, 531.1, 168, 524.6], [10, 24.9, 611.7, 30.6, 611.7, 30.2, 623.2, 24.7, 623, 24.9, 611.7], [10, 30.2, 638.7, 30, 644.7, 23.9, 644.6, 24.1, 638.5, 30.2, 638.7], [10, 305.7, 738.1, 298.5, 738.3, 298.3, 732.4, 305.5, 732.2, 305.7, 738.1], [10, 4, 658.4, 3.8, 664.5, 0.8, 664.4, 1, 658.3, 4, 658.4], [10, -1.5, 586.6, 2.5, 586.8, 2, 597.4, -2, 597.2, -1.5, 586.6], [10, 337, 800.9, 337.5, 806.9, 331.5, 807.4, 330.9, 801.4, 337, 800.9], [10, 186.6, 648.9, 183.1, 649.1, 182.8, 643.6, 186.3, 643.4, 186.6, 648.9], [10, 176.4, 751.9, 185.4, 751.2, 187.5, 776.8, 178.5, 777.5, 176.4, 751.9], [10, 255.8, 740, 256.2, 745.1, 249.4, 745.6, 249, 740.5, 255.8, 740], [10, 13.3, 701.7, 21.1, 702.3, 19.5, 725.1, 11.7, 724.6, 13.3, 701.7], [10, 277.8, 522.7, 278.1, 527.3, 269.1, 528, 268.8, 523.4, 277.8, 522.7], [10, 182.2, 718.1, 189.8, 717.7, 190.1, 723.3, 182.4, 723.6, 182.2, 718.1], [10, 320.7, 707.8, 321.1, 713.6, 311.3, 714.4, 310.9, 708.6, 320.7, 707.8], [10, 25.5, 749.8, 25.3, 754.4, 19.4, 754.2, 19.5, 749.6, 25.5, 749.8], [10, 238.4, 741.5, 239.1, 751.1, 232.1, 751.6, 231.4, 742, 238.4, 741.5], [10, 31.8, 533.3, 31.7, 539.5, 28.5, 539.5, 28.5, 533.3, 31.8, 533.3], [10, 229.4, 521.8, 235.7, 521.4, 236, 526.1, 229.6, 526.5, 229.4, 521.8], [10, 212.1, 740.1, 205.5, 740.6, 205, 733.2, 211.6, 732.7, 212.1, 740.1], [10, 328.9, 783.6, 330.1, 798.9, 316.2, 799.7, 315.3, 784.6, 328.9, 783.6], [10, 193.5, 743, 193.1, 736.9, 199.5, 736.5, 199.9, 742.6, 193.5, 743], [10, 3.9, 667.4, 3.6, 675, -3.4, 674.7, -3.1, 667.1, 3.9, 667.4], [10, 11.7, 593.6, 7.6, 593.5, 7.8, 586.3, 11.9, 586.5, 11.7, 593.6], [10, 12.2, 586.9, 15.4, 586.9, 15.4, 592, 12.1, 592, 12.2, 586.9], [10, 215.7, 634.4, 209.7, 634.6, 209.4, 628.4, 215.3, 628.2, 215.7, 634.4], [10, 311.1, 817.2, 301.7, 817.8, 301.4, 813.8, 310.8, 813.2, 311.1, 817.2], [10, 252.3, 534.9, 252.1, 531.8, 258.4, 531.3, 258.7, 534.4, 252.3, 534.9], [10, 106.9, 636.7, 102.7, 636.9, 102.6, 631, 106.8, 630.9, 106.9, 636.7], [10, 108.8, 639.8, 103.8, 640.2, 103.5, 637.1, 108.5, 636.7, 108.8, 639.8], [10, 296, 690.7, 295.8, 682.5, 302.3, 682.3, 302.5, 690.5, 296, 690.7], [10, 190.5, 629.7, 183.9, 630.1, 183.5, 623.5, 190.1, 623.1, 190.5, 629.7], [10, 305, 624.4, 310.6, 624.1, 310.9, 630.5, 305.4, 630.8, 305, 624.4], [10, 28.6, 689.4, 28.3, 700.4, 23, 700.2, 23.3, 689.2, 28.6, 689.4], [10, 81.3, 760, 81.3, 763.5, 74.6, 763.4, 74.7, 759.9, 81.3, 760], [10, 212.6, 645.2, 218.6, 644.7, 219.4, 653.1, 213.4, 653.7, 212.6, 645.2], [10, 106.3, 751, 106.7, 756.7, 102.3, 757, 101.9, 751.3, 106.3, 751], [10, 94.7, 537.7, 101.6, 537.1, 102, 541.9, 95.1, 542.5, 94.7, 537.7], [10, 169.1, 620.5, 170, 631.1, 166.1, 631.4, 165.2, 620.8, 169.1, 620.5], [10, 21.5, 716.3, 25.9, 716.5, 25.5, 724.8, 21.1, 724.5, 21.5, 716.3], [10, 238.2, 621.6, 238.5, 625.4, 233.3, 625.9, 233, 622.1, 238.2, 621.6], [10, 314, 608.7, 314.7, 614.4, 308.8, 615.1, 308.1, 609.4, 314, 608.7], [10, 176.5, 745.3, 176.9, 750.1, 173.7, 750.3, 173.4, 745.6, 176.5, 745.3], [10, 217.2, 722.4, 221.8, 722.2, 222.1, 726.8, 217.5, 727, 217.2, 722.4], [10, 53.2, 777, 52.9, 786.2, 27.2, 785.2, 27.6, 776, 53.2, 777], [10, 122.3, 540.4, 121.8, 534.4, 128.4, 533.8, 128.9, 539.8, 122.3, 540.4], [10, 18.8, 761.4, 18.9, 757, 25.3, 757.1, 25.2, 761.5, 18.8, 761.4], [10, 95.3, 758, 96, 763.6, 92.3, 764, 91.7, 758.4, 95.3, 758], [10, 219.3, 746.8, 222.8, 746.6, 223.1, 752.4, 219.6, 752.6, 219.3, 746.8], [10, 104.8, 654.7, 107.5, 654.7, 107.7, 660.8, 110.9, 660.7, 111, 664.3, 105.1, 664.5, 104.8, 654.7], [10, 283, 619.8, 283.8, 628.9, 264.8, 630.6, 264.5, 628.1, 263.7, 628.1, 263.2, 621.5, 283, 619.8], [10, 104.8, 556.2, 114, 555.4, 115.7, 576.8, 113.6, 576.9, 113.8, 579.2, 106.8, 579.8, 104.8, 556.2], [10, 18, 773.7, 23.4, 773.9, 23.3, 780.1, 19.8, 780, 19.5, 785.2, 17.5, 785.1, 18, 773.7], [10, 338.7, 578, 339.2, 583.9, 341.8, 583.7, 342, 587.4, 339.3, 587.6, 339.3, 588.1, 320.6, 589.3, 319.9, 579.3, 338.7, 578], [10, 163.9, 753.2, 164.6, 753.1, 164.4, 751.1, 172.3, 750.5, 172.4, 752.5, 173.2, 752.4, 175.3, 778.2, 166.1, 778.9, 163.9, 753.2], [10, 60.4, 571.6, 60.1, 582, 53.9, 581.9, 53.9, 582.3, 47.3, 582.1, 47.3, 581.6, 40.8, 581.5, 41, 571.1, 60.4, 571.6], [10, 202.6, 824.8, 201.4, 824.9, 200.9, 818.6, 207, 818.1, 207.9, 828.6, 208.4, 828.5, 209, 836.5, 203.5, 836.9, 202.6, 824.8], [10, 4.4, 655.8, -1, 655.7, -0.9, 652.7, 1.3, 652.7, 1.4, 647.2, -0.5, 647.2, -0.3, 635, 4.7, 635, 4.4, 655.8], [10, 95.5, 644.9, 95.4, 643.9, 94.5, 644, 94.3, 640.1, 97.2, 639.9, 97.2, 638.7, 103, 638.4, 103.4, 644.4, 95.5, 644.9], [10, 765.2, 615.1, 763.2, 606.9, 786.7, 601.4, 786.5, 601.8, 788.8, 601.3, 790.6, 609.1, 765.2, 615.1], [10, 850.9, 584.9, 845.6, 573.5, 856.6, 568.4, 857.9, 571.2, 870.7, 565.3, 873.1, 570.3, 871.1, 571.2, 872.8, 574.8, 850.9, 584.9], [10, 831.1, 584.3, 834.9, 592.8, 810.2, 603.9, 806.4, 595.4, 831.1, 584.3], [10, 700.9, 630, 699, 621.8, 720.5, 616.9, 722.2, 625.2, 700.9, 630], [10, 826.1, 577.3, 829.1, 584.1, 809.6, 593, 806.6, 586.2, 826.1, 577.3], [10, 698.8, 620.3, 697, 612.1, 718.3, 607.3, 720.1, 615.4, 698.8, 620.3], [10, 756.9, 595, 786.1, 588.6, 786.8, 591.8, 787.1, 591.8, 788.3, 597.1, 758.8, 603.6, 756.9, 595], [10, 862.6, 546.4, 843.8, 555, 840.1, 547.1, 859, 538.5, 862.6, 546.4], [10, 827.4, 565.8, 831.2, 573.7, 807.1, 585.1, 803.4, 577.2, 827.4, 565.8], [10, 765.4, 588.4, 763.2, 578.8, 779.2, 575.1, 779.6, 576.5, 782.2, 575.9, 782.7, 578.2, 783.1, 578.1, 784.5, 583.9, 765.4, 588.4], [10, 804.1, 575.6, 800.7, 568.4, 818.8, 560, 818.8, 560.4, 821.9, 558.9, 824.8, 565.1, 822, 566.4, 822.3, 567, 804.1, 575.6], [10, 721.2, 595.9, 723, 604.6, 699, 609.8, 698.2, 605.9, 695.4, 606.5, 694.4, 601.8, 721.2, 595.9], [10, 715.1, 580.5, 715.9, 584, 716.5, 583.9, 718, 590.6, 717.4, 590.7, 718.2, 594.3, 707, 596.8, 706.6, 595.1, 703.7, 595.7, 703.8, 596.3, 700.6, 597.1, 700.4, 596.4, 694.2, 597.8, 693.5, 594.6, 695.3, 594.2, 694.5, 590.5, 692.6, 591, 691.8, 587.7, 693.8, 587.2, 693.7, 586.8, 704.3, 584.4, 704, 583.1, 715.1, 580.5], [10, 849, 510.3, 852.5, 517.9, 850.6, 518.7, 852, 521.8, 834.2, 530.1, 831.7, 524.6, 829, 525.9, 827.3, 522.3, 829.9, 521.1, 829.1, 519.5, 849, 510.3], [10, 778.6, 561.5, 780.6, 570.6, 752.7, 576.7, 750.7, 567.6, 778.6, 561.5], [10, 843, 499.8, 844.2, 502.3, 846.7, 501.1, 849.6, 507.2, 847.2, 508.3, 847.5, 509.1, 830.8, 517, 829.4, 514, 828.2, 514.6, 826.8, 511.7, 828, 511.1, 826.4, 507.7, 843, 499.8], [10, 800, 558.1, 796.5, 550.6, 798.1, 549.8, 798, 549.6, 802.3, 547.6, 802.5, 548, 817.3, 541.1, 817.4, 541.3, 820.1, 540.1, 823.4, 547.2, 800, 558.1], [10, 718.8, 568.1, 720.8, 576.7, 690.4, 583.1, 688.6, 574.7, 718.8, 568.1], [10, 841.2, 483.6, 845.3, 492.4, 844.6, 492.7, 845.1, 493.8, 841.4, 495.5, 840.9, 494.4, 839.1, 495.3, 839.4, 495.9, 836.7, 497.1, 836.4, 496.6, 830.8, 499, 830.5, 498.3, 825.5, 500.7, 822.1, 493.8, 827.2, 491.3, 826.8, 490.3, 841.2, 483.6], [10, 793.9, 541.1, 819.5, 529.3, 823.3, 537.6, 797.7, 549.4, 793.9, 541.1], [10, 689.1, 573.3, 687.3, 564.7, 714, 559, 715.9, 567.5, 689.1, 573.3], [10, 894, 395, 893.7, 394.5, 891.7, 395.4, 888.6, 388.8, 890.9, 387.7, 890.8, 387.5, 918.7, 374.4, 922.1, 381.8, 894, 395], [10, 812.6, 529.6, 803.7, 533.7, 804.7, 535.8, 793.7, 541, 792.5, 538.2, 791.4, 538.7, 789.6, 534.8, 791.6, 533.8, 791.2, 533.1, 810.2, 524.3, 812.6, 529.6], [10, 903, 468, 907.2, 477.1, 888.7, 485.6, 888.4, 484.9, 886, 486, 884.4, 482.4, 883.2, 482.9, 881.2, 478.6, 884.7, 477, 884.5, 476.5, 903, 468], [10, 889, 367.1, 885.4, 359.4, 908.7, 348.5, 910.7, 352.8, 912, 352.2, 913.5, 355.5, 889, 367.1], [10, 788.9, 524.7, 785.2, 517.1, 809.3, 505.4, 810.2, 507.3, 812.9, 506, 814.8, 509.9, 812, 511.2, 812.9, 513.1, 788.9, 524.7], [10, 746, 540.3, 744.3, 532.7, 746.6, 532.1, 746.6, 531.8, 769.3, 526.6, 769.9, 529.3, 770.5, 529.2, 771.7, 534.5, 746, 540.3], [10, 903.5, 342.6, 906.3, 348.8, 887.5, 357.4, 884.7, 351.2, 903.5, 342.6], [10, 801.2, 506.9, 793.5, 510.5, 793.9, 511.3, 789, 513.7, 788.3, 512.4, 786.7, 513.2, 786.3, 512.3, 785.7, 512.6, 785.2, 511.6, 783.9, 512.3, 782.2, 508.8, 783.8, 508.1, 783.4, 507.3, 798.1, 500.4, 801.2, 506.9], [10, 901.4, 331.6, 904.8, 339.1, 879.7, 350.5, 876.3, 343.1, 901.4, 331.6], [10, 801.8, 485.8, 805.8, 494.4, 783.8, 504.7, 779.8, 496.1, 801.8, 485.8], [10, 827.5, 483.5, 825, 478.3, 826.3, 477.6, 823.4, 471.5, 834.1, 466.4, 837.2, 473.1, 836, 473.6, 838.3, 478.4, 827.5, 483.5], [10, 756.2, 487.6, 757.5, 493.2, 732.5, 498.8, 731.2, 493.2, 756.2, 487.6], [10, 798.8, 472.7, 802.5, 480.5, 778.2, 492.1, 774.5, 484.3, 798.8, 472.7], [10, 872.4, 449.1, 870.7, 445.2, 873.6, 443.9, 872, 440.2, 888.2, 433.2, 891.5, 440.8, 872.4, 449.1], [10, 872, 323.5, 869, 317, 877.7, 313, 878, 313.6, 880.6, 312.4, 880.4, 312, 888, 308.5, 890.9, 314.8, 872, 323.5], [10, 795.9, 461.6, 797.7, 465.5, 792.2, 468.1, 793.8, 471.6, 788.9, 473.9, 789.1, 474.2, 785.1, 476.1, 785, 475.8, 776.2, 480, 772.6, 472.5, 795.9, 461.6], [10, 790.7, 453.8, 794.3, 461.4, 773.9, 471.2, 770.2, 463.6, 790.7, 453.8], [10, 885.9, 298.2, 886.1, 298.4, 888.3, 297.4, 890.6, 302.3, 869.8, 311.9, 870.3, 312.9, 863.8, 315.9, 861, 309.7, 885.9, 298.2], [10, 806.6, 441.7, 804.3, 436.5, 807, 435.3, 805.2, 431.4, 819.4, 425, 821.6, 429.8, 822.7, 429.2, 824.6, 433.5, 806.6, 441.7], [10, 769.6, 463.3, 765.9, 455.6, 785.7, 446.1, 785.9, 446.6, 789, 445.1, 792.2, 451.7, 789.1, 453.2, 789.4, 453.8, 769.6, 463.3], [10, 675.8, 485.4, 676, 486, 671.5, 486.9, 669.9, 478.7, 673.8, 477.9, 673.8, 478, 688.6, 475.1, 689.2, 478.2, 690.7, 477.9, 691.6, 482.3, 675.8, 485.4], [10, 882.4, 290.6, 884.5, 295.3, 876, 300.1, 875.1, 298.6, 865.2, 306.2, 862.2, 299.8, 882.4, 290.6], [10, 870, 391, 872.4, 396.2, 869.5, 397.5, 871.6, 402, 858.5, 408.2, 853.9, 398.6, 870, 391], [10, 883.1, 285.3, 868.2, 292.3, 869, 294, 862.4, 297.1, 861.6, 295.3, 859.8, 296.1, 858.6, 293.4, 859.5, 293, 858.6, 291.2, 860.9, 290.2, 860.6, 289.7, 880.8, 280.3, 883.1, 285.3], [10, 762.5, 444.8, 784.6, 434.3, 788.5, 442.7, 766.5, 453.1, 762.5, 444.8], [10, 693.9, 463.8, 695.3, 470, 690.4, 471.1, 690.2, 470.2, 688.3, 470.7, 688.8, 473, 685.4, 473.8, 684.9, 471.4, 682.7, 471.9, 682.9, 472.7, 680, 473.4, 680.3, 474.8, 676.7, 475.6, 676.3, 473.4, 668.6, 475.1, 667.4, 469.7, 693.9, 463.8], [10, 813.6, 399.6, 815.4, 403.3, 814.8, 403.6, 817, 408.2, 802.9, 415.1, 801.8, 412.7, 800.7, 413.3, 799.1, 410.1, 800.3, 409.5, 799, 406.8, 813.6, 399.6], [10, 762.7, 442.8, 760.3, 437.8, 780.3, 428.3, 780.4, 428.6, 782.6, 427.6, 784.6, 431.7, 782.5, 432.8, 782.7, 433.2, 762.7, 442.8], [10, 664.3, 468.9, 662.7, 461.6, 670.8, 459.8, 670.7, 459.4, 673.4, 458.9, 673.5, 459.2, 682.4, 457.3, 684, 464.6, 664.3, 468.9], [10, 857.7, 288.7, 856, 289.4, 853.5, 283.8, 855.1, 283.1, 854.4, 281.6, 876.3, 271.5, 880.1, 279.8, 858.2, 289.8, 857.7, 288.7], [10, 854.6, 392.1, 852.7, 388, 851.3, 388.6, 848.5, 382.3, 854.2, 379.8, 854.5, 380.4, 861, 377.4, 862, 379.4, 865, 378.1, 866.8, 382, 863.7, 383.5, 865.3, 387.2, 854.6, 392.1], [10, 782.7, 417.6, 786.2, 424.7, 763.5, 435.8, 760, 428.6, 782.7, 417.6], [10, 779.9, 408.6, 781.8, 412.5, 781.3, 412.8, 782.9, 416.3, 761.2, 426.9, 761, 426.4, 759.8, 427, 756.4, 420, 779.9, 408.6], [10, 758.8, 418, 755.1, 410.5, 778.8, 398.8, 780.4, 402.1, 783, 400.9, 784.3, 403.5, 781.9, 404.7, 782.6, 406.3, 758.8, 418], [10, 727.3, 391, 728.6, 396.7, 726.4, 397.2, 727.1, 400, 713.4, 403.2, 713.5, 403.8, 710.5, 404.5, 710.3, 403.7, 709.6, 403.8, 709.5, 403.3, 708.9, 403.5, 707.2, 396.4, 708.2, 396.2, 708, 395.5, 727.3, 391], [10, 860.2, 230.5, 862.4, 235.4, 841.2, 245.2, 840.2, 243, 838, 244.1, 836.9, 241.9, 839.1, 240.8, 838.9, 240.4, 860.2, 230.5], [10, 746, 384.8, 767, 374.7, 770.7, 382.5, 749.7, 392.6, 746, 384.8], [10, 855.7, 220.4, 857.9, 225, 856.5, 225.7, 858.1, 229.1, 841.8, 236.9, 838, 228.9, 855.7, 220.4], [10, 754.6, 306.4, 754.4, 306.7, 754.6, 307.5, 749.4, 309.1, 749.2, 308.3, 748.7, 308.5, 746.5, 301.5, 744.7, 302, 742.7, 295.4, 750.4, 293, 754.6, 306.4], [10, 763.9, 366.5, 764.1, 366.8, 766.6, 365.6, 768.7, 369.9, 766, 371.2, 767.3, 373.9, 747.4, 383.4, 743.9, 376.2, 763.9, 366.5], [10, 743.6, 374.8, 740.1, 367.4, 760.1, 357.9, 761.1, 360.1, 763, 359.2, 764.5, 362.3, 762.6, 363.2, 763.6, 365.3, 743.6, 374.8], [10, 670.4, 385.6, 671.5, 390.1, 669.4, 390.6, 669.5, 391, 667.2, 391.5, 667.7, 393.6, 649.4, 397.8, 649.5, 398.2, 647, 398.8, 645.1, 390.8, 647.5, 390.2, 647.6, 390.8, 670.4, 385.6], [10, 751, 334.4, 758.8, 330.4, 761.5, 335.7, 761.1, 335.9, 763, 339.6, 755.5, 343.4, 751, 334.4], [10, 741.9, 365.8, 738.1, 358, 754.7, 349.8, 751.9, 344.1, 754.8, 342.7, 757.6, 348.3, 759.4, 347.5, 760.5, 349.9, 762.2, 349, 764.2, 353.2, 762.8, 354, 763.4, 355.2, 741.9, 365.8], [10, 844.1, 197.5, 847, 203.6, 845.8, 204.2, 846.3, 205.4, 825.5, 215.2, 822, 207.9, 844.1, 197.5], [10, 838, 190.1, 841.4, 197.1, 826.8, 204.2, 823.4, 197.2, 838, 190.1], [10, 739.3, 352.1, 734.3, 342.2, 743.6, 337.4, 748.6, 347.3, 739.3, 352.1], [10, 788.6, 324.3, 790.2, 327.9, 789.5, 328.2, 791.1, 331.6, 780.1, 336.6, 779.7, 335.8, 779, 336.1, 777.9, 333.7, 775.5, 334.8, 773.8, 331.1, 788.6, 324.3], [10, 836.2, 180.7, 838.1, 185, 836.3, 185.9, 837.8, 189.2, 824.5, 195.3, 823, 191.9, 820.4, 193.1, 818.6, 189.2, 820.8, 188.2, 820.6, 187.8, 836.2, 180.7], [10, 832.6, 292.3, 837.3, 302.6, 821.9, 309.8, 817.1, 299.6, 832.6, 292.3], [10, 832.3, 172.8, 834.1, 176.6, 817, 184.8, 816.8, 184.4, 814.5, 185.5, 813, 182.3, 815.2, 181.2, 815.1, 181, 832.3, 172.8], [10, 825, 156, 825.9, 155.5, 827.2, 158.5, 828.2, 158, 828.8, 159.3, 829.8, 158.8, 831, 161.3, 828, 162.7, 828.2, 163.1, 810.9, 171.2, 809.6, 168.5, 807.6, 169.4, 805.6, 165.1, 807.6, 164.2, 807.4, 163.8, 824.8, 155.7, 825, 156], [10, 729.9, 321.7, 726, 314, 740.5, 306.6, 740.9, 307.3, 743, 306.2, 746.6, 313.1, 729.9, 321.7], [10, 658.1, 138.3, 649.3, 140.6, 647.9, 135.3, 647.4, 135.5, 644.8, 125.5, 645.9, 125.2, 642.7, 113.5, 649.9, 111.8, 650.7, 115.4, 652, 115.1, 658.1, 138.3], [10, 636.8, 126.8, 644.3, 125.1, 648, 141.5, 640.4, 143.2, 636.8, 126.8], [10, 638.3, 158.4, 642.1, 157.5, 642.8, 160.5, 646, 159.8, 649.9, 176.9, 643, 178.5, 638.3, 158.4], [10, 627.7, 128.9, 635.2, 127.1, 639.2, 143.4, 631.7, 145.2, 627.7, 128.9], [10, 772.4, 275.7, 761.3, 282.2, 759.1, 278.4, 758.9, 278.6, 755.9, 273.4, 756.8, 272.8, 756.3, 272, 757.9, 271, 756.6, 268.7, 765.4, 263.6, 772.4, 275.7], [10, 654.4, 260.7, 658, 259.9, 656.8, 255.1, 661.1, 254, 664.8, 268.6, 661.1, 269.5, 663.3, 278.3, 659.1, 279.4, 654.4, 260.7], [10, 656.8, 235.7, 651.7, 236.9, 650.2, 230.7, 647.2, 231.4, 645, 221.8, 648.1, 221.1, 647.8, 219.8, 652.8, 218.6, 656.8, 235.7], [10, 626.3, 309.7, 624.9, 303.5, 632.3, 301.8, 633.7, 308, 626.3, 309.7], [10, 762.8, 245.6, 765.9, 251.7, 763.6, 252.9, 765.8, 257.3, 759.3, 260.6, 759.7, 261.4, 754.8, 263.9, 754.5, 263.3, 750, 265.6, 744.6, 254.9, 762.8, 245.6], [10, 742.3, 274.1, 732.7, 278.8, 732, 277.3, 719.6, 283.4, 717.1, 278.4, 739.1, 267.5, 742.3, 274.1], [10, 647.7, 237.2, 641.3, 238.6, 638.1, 223, 636, 223.4, 634.8, 217.5, 643.3, 215.7, 647.7, 237.2], [10, 649.3, 284.5, 645, 285.4, 644.5, 283.4, 642.5, 283.9, 640.8, 276.2, 641.4, 276.1, 637.9, 258.6, 643.7, 257.3, 645.7, 266.6, 645.2, 266.6, 649.3, 284.5], [10, 610.6, 139.9, 612.4, 148.7, 606.5, 149.9, 605.6, 145.3, 601.9, 146, 601.1, 141.8, 610.6, 139.9], [10, 736.8, 220.2, 752, 212.9, 753.3, 215.6, 754.3, 215.1, 756.7, 220, 740.5, 227.8, 736.8, 220.2], [10, 735.4, 218.2, 732.9, 213.1, 733.6, 212.8, 731.9, 209.2, 746.2, 202.1, 746.5, 202.6, 747.7, 202, 748.9, 204.4, 750.1, 203.8, 752.9, 209.5, 735.4, 218.2], [10, 615.2, 261.7, 625.2, 259.5, 632, 289.3, 622.1, 291.6, 615.2, 261.7], [10, 768.3, 80.3, 791.1, 70, 793.2, 74.6, 770.4, 84.9, 768.3, 80.3], [10, 746.9, 195.7, 743, 197.7, 744.4, 200.4, 733.9, 205.8, 733.3, 204.6, 730.2, 206.2, 728.1, 201.9, 731.4, 200.2, 730.1, 197.7, 744.3, 190.5, 746.9, 195.7], [10, 784.1, 53.1, 786.5, 58, 774, 64.1, 774.9, 65.9, 765.8, 70.3, 762.5, 63.6, 784.1, 53.1], [10, 607.5, 215.8, 606.7, 212.4, 609.6, 211.7, 608.8, 208.1, 626.4, 204, 628.1, 211, 607.5, 215.8], [10, 766.8, 50.6, 763.3, 43.5, 774.3, 38.1, 776.1, 41.8, 780.7, 39.5, 782.3, 43, 766.8, 50.6], [10, 738.9, 171.6, 731, 175.6, 732.3, 178.3, 723.3, 182.9, 719, 174.3, 720.8, 173.3, 720.1, 171.8, 723.9, 169.9, 724.7, 171.4, 736, 165.7, 738.9, 171.6], [10, 683.6, 163.6, 681.1, 158.9, 696.6, 150.8, 695.3, 148.3, 702.8, 144.3, 705.4, 149.2, 704.8, 149.4, 706.1, 151.8, 683.6, 163.6], [10, 757, 5.2, 757.2, 5.8, 762.5, 3.1, 766.1, 10.1, 760.3, 13, 760.1, 12.8, 747.4, 19.2, 743.7, 11.8, 757, 5.2], [10, 677.1, 146.1, 673.8, 139.8, 693.8, 129.2, 697.1, 135.5, 677.1, 146.1], [10, 720.1, 120.7, 723.9, 128.4, 715, 132.8, 716.4, 135.6, 710.6, 138.4, 708.6, 134.3, 706.5, 135.4, 703.4, 129, 720.1, 120.7], [10, 716.4, 109.1, 720.7, 117.3, 707.5, 124.4, 705.7, 120.9, 704.3, 121.7, 701.7, 116.6, 716.4, 109.1], [10, 709.8, 317.3, 704.9, 318.6, 704.4, 316.5, 702.1, 317.1, 700.5, 311.4, 702.9, 310.7, 699, 296.5, 703.8, 295.2, 709.8, 317.3], [10, 688, 295.5, 695.5, 293.7, 699.9, 311.5, 692.4, 313.3, 688, 295.5], [10, 605.9, 112.6, 607.8, 121, 585.2, 126, 583.4, 117.5, 605.9, 112.6], [10, 739, 80.7, 736.6, 75.8, 737.5, 75.4, 735.9, 72.1, 748.7, 65.8, 752.7, 73.9, 739, 80.7], [10, 622, 83.6, 613.2, 85.5, 608.8, 65.1, 617.6, 63.2, 622, 83.6], [10, 679.5, 299.1, 687.9, 297.4, 689.9, 307.2, 687.3, 307.7, 689.8, 319.8, 684.1, 320.9, 679.5, 299.1], [10, 611.5, 86.8, 604.5, 88.3, 604.7, 89.1, 614, 87.1, 614.9, 91.4, 601.6, 94.2, 600.5, 89.1, 602.8, 88.6, 598, 66.2, 606.7, 64.3, 611.5, 86.8], [10, 701.5, 444.8, 706.4, 443.6, 706.9, 445.8, 710.3, 445, 714.7, 463.7, 706.4, 465.7, 701.5, 444.8], [10, 665.2, 102.2, 661.2, 94.6, 673.3, 88.1, 669.4, 80.7, 680.8, 74.6, 683.7, 80.2, 678.3, 83.1, 679.4, 85.3, 678.9, 85.6, 682.7, 92.8, 665.2, 102.2], [10, 740.7, 43.2, 743.5, 49, 742.5, 49.4, 743.2, 50.8, 740.5, 52.1, 740.8, 52.9, 730.5, 57.9, 728.3, 53.2, 730, 52.4, 728.4, 49.1, 740.7, 43.2], [10, 692.4, 405.8, 693.4, 405.6, 692.8, 402.7, 699.7, 401.2, 700.4, 404.2, 700.8, 404.1, 705, 423, 696.7, 424.8, 692.4, 405.8], [10, 692.1, 445.6, 698.9, 444, 705, 469.4, 704.6, 469.5, 705.6, 473.8, 700.2, 475.1, 699.3, 471.2, 698.2, 471.5, 692.1, 445.6], [10, 740, 28.9, 745, 39.5, 729.2, 46.9, 727.3, 43, 725.2, 44, 722.1, 37.3, 740, 28.9], [10, 694.9, 425.1, 686.8, 426.9, 682.7, 408, 690.8, 406.3, 694.9, 425.1], [10, 652.2, 304, 657.9, 302.8, 662.9, 325.6, 657.2, 326.9, 652.2, 304], [10, 712.5, 525, 707.8, 526.3, 705.6, 518.1, 702.2, 519, 700.4, 512.4, 708.5, 510.2, 712.5, 525], [10, 737.5, 600.8, 741.3, 616.4, 737.7, 617.2, 738.2, 619.4, 733.8, 620.5, 729.5, 602.7, 737.5, 600.8], [10, 717.4, 539.1, 726, 537.1, 732.5, 564.9, 730.8, 565.3, 731.4, 567.9, 725.1, 569.3, 724.5, 566.9, 723.9, 567, 717.4, 539.1], [10, 735, 16, 735.2, 16.6, 736.9, 15.8, 738, 18.4, 736.6, 19, 739.1, 24.5, 738.3, 24.9, 739, 26.3, 734.7, 28.3, 734.1, 26.9, 721.5, 32.7, 718.7, 26.4, 721.5, 25.1, 720.4, 22.7, 735, 16], [10, 644.5, 307.2, 647.8, 306.5, 648, 307.3, 651.9, 306.6, 655.1, 322.9, 647.8, 324.3, 644.5, 307.2], [10, 662.1, 367.1, 665.5, 366.3, 669.2, 381.4, 665.8, 382.2, 662.1, 367.1], [10, 702.3, 543.1, 715, 540.5, 717.5, 552.4, 710.6, 553.8, 711.1, 556, 705.3, 557.2, 702.3, 543.1], [10, 662.9, 52.7, 667, 60.5, 658, 65.2, 654, 57.4, 662.9, 52.7], [10, 665.7, 30.9, 669.6, 38.1, 663.3, 41.5, 663.5, 41.9, 653.3, 47.3, 651.7, 44.3, 651.2, 44.6, 648.8, 40, 665.7, 30.9], [10, 597, 47.6, 596.6, 47.6, 597.1, 49.8, 591, 51.2, 590.5, 49.3, 590, 49.4, 587.3, 37.7, 586.9, 37.8, 586, 34, 593.4, 32.2, 597, 47.6], [10, 610, 47.6, 608.8, 41.8, 610.3, 41.5, 609.8, 39.2, 612.8, 38.5, 613.1, 40.1, 618.6, 38.9, 618.3, 37.7, 624.1, 36.5, 624.5, 38.1, 625.2, 38, 626.2, 42.7, 625.7, 42.8, 626, 44.2, 610, 47.6], [10, 575.1, 56.8, 574.9, 56.2, 572.6, 56.8, 571, 50.4, 573.6, 49.7, 573.5, 49.2, 582.3, 47, 581.9, 45.4, 587.2, 44.1, 589.3, 52.2, 584.1, 53.5, 584.4, 54.5, 575.1, 56.8], [10, 573.5, 47.1, 573.3, 46.3, 570.5, 47, 569, 40.9, 571.8, 40.3, 571, 37.2, 577.4, 35.6, 577.8, 37.4, 583.5, 36, 585.3, 43.2, 582.1, 44, 582.3, 45, 573.5, 47.1], [10, 684.8, 11.7, 678.5, 13.9, 678.9, 15.2, 673.5, 17, 673, 15.7, 668.5, 17.3, 663.9, 3.8, 670.3, 1.6, 669.8, -0, 679.7, -3.4, 684.8, 11.7], [10, 589, 32.3, 568.6, 37, 566.7, 28.8, 587.1, 24, 589, 32.3], [10, 665.9, 1.2, 661.6, -7, 674.9, -14.3, 679.3, -6.4, 665.9, 1.2], [10, 637.2, 4.9, 636.9, 4.4, 636.3, 4.7, 634.6, 1.5, 635.1, 1.2, 633.2, -2.5, 647.2, -10, 647.5, -9.5, 649.8, -10.7, 650.7, -8.9, 651.7, -9.5, 653.9, -5.4, 650.8, -3.8, 651.4, -2.7, 637.2, 4.9], [10, 874.1, 406.4, 877.9, 414.8, 874, 416.6, 874.2, 417, 871.7, 418.1, 871.4, 417.6, 863.5, 421.3, 859.2, 411.8, 863.7, 409.7, 864.3, 411, 874.1, 406.4], [10, 763.2, 334.9, 759.5, 327.6, 765.7, 324.5, 765.4, 324, 768.6, 322.3, 768.4, 322, 779.9, 316.3, 780.1, 316.8, 786.2, 313.7, 790.1, 321.3, 763.2, 334.9], [10, 687.8, 82.6, 685.5, 78.3, 687.5, 77.2, 686.7, 75.5, 690.5, 73.5, 689.3, 71.2, 697, 67.1, 697.4, 67.8, 699.9, 66.4, 703.9, 74, 687.8, 82.6], [10, 850.5, 567.1, 850.1, 566.2, 846.8, 567.7, 843.1, 559.7, 846.4, 558.3, 846, 557.4, 861.8, 550.2, 863.2, 553.3, 866, 552.1, 869, 558.6, 850.5, 567.1], [10, 670.1, 404.7, 670.5, 406.4, 671.8, 406.2, 672.4, 409.1, 671.2, 409.3, 671.7, 411.9, 653.5, 415.5, 653.7, 416.2, 650.7, 416.8, 649.1, 409.1, 670.1, 404.7], [10, 663.3, 383.4, 660.4, 384.1, 660.9, 386.3, 659, 386.7, 658.6, 384.5, 655.2, 385.2, 652.1, 370.6, 652.4, 370.6, 652.1, 369.2, 659.9, 367.5, 663.3, 383.4], [10, 744.2, 237.7, 745.2, 239.9, 741.4, 241.8, 739.5, 238, 743.1, 236.2, 740.1, 230.3, 754.3, 223.2, 755.9, 226.4, 756.7, 226, 758.9, 230.4, 744.2, 237.7], [10, 704.8, 376.7, 704, 372.7, 703, 372.9, 702.5, 370.5, 703.6, 370.3, 703.2, 368.5, 719.2, 365.2, 719.6, 367.3, 720.8, 367.1, 722.1, 373.1, 704.8, 376.7], [10, 691.7, 519.6, 693.3, 527.3, 687.2, 528.5, 687.1, 528, 684.1, 528.6, 684.2, 529.3, 681.2, 530, 680.8, 528.2, 677.4, 528.9, 676.2, 522.8, 691.7, 519.6], [10, 896.1, 441.4, 900.6, 451.7, 899.8, 452, 900.2, 452.8, 888.5, 458, 887.9, 456.7, 879.1, 460.6, 875.1, 451.7, 884, 447.8, 883.6, 446.9, 896.1, 441.4], [10, 726.1, 197.8, 724.5, 194.8, 726.7, 193.7, 723.8, 188.1, 724.2, 187.8, 723.9, 187.2, 732.1, 182.9, 732.4, 183.5, 738.9, 180.2, 743.4, 188.9, 726.1, 197.8], [10, 819.6, 418.1, 818.5, 418.6, 819.9, 421.7, 806.2, 428.2, 805, 425.8, 801.9, 427.3, 799.4, 422.1, 802.6, 420.6, 802.5, 420.2, 817.2, 413.2, 819.6, 418.1], [10, 793.6, 342.6, 796.1, 347.7, 794.8, 348.4, 796, 351, 782, 357.8, 781.2, 356.3, 779.1, 357.3, 777.4, 353.9, 779.7, 352.8, 778.3, 350.1, 793.6, 342.6], [10, 691.1, 189.7, 687.5, 182.5, 702.5, 174.9, 702.6, 175.2, 706.2, 173.3, 707.9, 176.7, 709.3, 176, 710.3, 178, 705.5, 180.4, 706.3, 182, 691.1, 189.7], [10, 685.6, 443.2, 685.7, 444, 686.6, 443.8, 688.4, 451.5, 687.6, 451.7, 687.7, 452.2, 680.8, 453.8, 681, 454.5, 672.8, 456.4, 672.6, 455.7, 660.5, 458.5, 658.4, 449.5, 685.6, 443.2], [10, 731.5, 255, 732.9, 254.3, 737, 262.8, 727.7, 267.4, 729.4, 271, 720, 275.6, 718.3, 272.1, 715.3, 273.6, 711.1, 265, 718.2, 261.5, 716.8, 258.5, 730, 252, 731.5, 255], [10, 711.9, 98.6, 714.3, 103.2, 712.2, 104.3, 713.5, 106.9, 712.2, 107.6, 712.5, 108.2, 709.6, 109.7, 709.3, 109.1, 699, 114.4, 697.1, 110.8, 698.6, 110, 696.9, 106.7, 711.9, 98.6], [10, 764.1, 505, 766.1, 514.4, 755.9, 516.6, 755.9, 517, 747.5, 518.9, 747.4, 518.6, 743.4, 519.5, 743, 518, 741.7, 518.3, 740.5, 512.9, 741.9, 512.6, 741.4, 510, 764.1, 505], [10, 815.5, 199.3, 812.3, 200.5, 810.9, 197.2, 808.1, 198.3, 807.7, 197.3, 805.6, 198.1, 803.6, 193.1, 805.3, 192.4, 804.7, 190.9, 808.2, 189.6, 809.4, 192.7, 812.3, 191.5, 815.5, 199.3], [10, 696.6, 52.1, 698.1, 55, 697.9, 55.1, 700.3, 59.7, 698.1, 60.8, 698.6, 61.7, 690.5, 65.9, 689.2, 63.4, 685.5, 65.3, 684.8, 63.9, 682.7, 65, 680.3, 60.5, 696.6, 52.1], [10, 858.3, 359.3, 862.6, 368.8, 858.4, 370.8, 858.9, 372, 851.7, 375.3, 851.2, 374.2, 847.5, 375.9, 847, 374.8, 845, 375.7, 841.7, 368.5, 843.8, 367.5, 843.2, 366.2, 858.3, 359.3], [10, 726.7, 303.7, 726.4, 303.2, 725.2, 303.8, 721.5, 296.9, 722.9, 296.2, 722.8, 296, 740.3, 286.7, 740.6, 287.3, 743, 286.1, 746.1, 291.9, 743.7, 293.2, 744.3, 294.3, 726.7, 303.7], [10, 872.5, 354.9, 877.5, 352.9, 879.2, 357.4, 880.7, 356.8, 882.1, 360.5, 880.7, 361, 885.4, 372.9, 887, 372.3, 889.1, 377.7, 885.3, 379.2, 887, 383.6, 884, 384.7, 872.5, 354.9], [10, 892.5, 462.2, 893.3, 461.9, 895.4, 466.8, 894.8, 467.1, 895.3, 468.2, 894.5, 468.5, 895.6, 470.9, 891, 472.9, 890, 470.6, 880.9, 474.7, 878.5, 469.3, 880, 468.7, 878.6, 465.6, 891.5, 459.9, 892.5, 462.2], [10, 870.9, 433.7, 869.2, 429.9, 867.8, 430.5, 867, 428.9, 865.9, 429.4, 863.7, 424.5, 871.5, 421, 871.8, 421.7, 880.3, 417.8, 882.6, 422.6, 883.9, 422, 885.8, 426.4, 883.9, 427.2, 884.1, 427.7, 870.9, 433.7], [10, 726.7, -10.3, 728, -7.8, 729.9, -8.7, 731.5, -5.3, 729.8, -4.4, 731, -1.9, 726.9, 0.2, 726.3, 1.3, 720.8, 4.1, 719.6, 3.9, 715.1, 6.2, 713.7, 3.5, 711.4, 4.7, 708.4, -1.1, 726.7, -10.3], [10, 729.4, 3.8, 730.6, 6.2, 734.5, 4.3, 736.4, 8.2, 732.6, 10.1, 733.8, 12.5, 729.9, 14.4, 731.1, 16.8, 719.4, 22.6, 718.2, 20, 719.4, 19.4, 717.6, 16, 716.3, 16.6, 713.7, 11.4, 729.4, 3.8], [10, 829, 323.2, 826.5, 318, 824.1, 319.2, 821.8, 314.4, 829.8, 310.6, 830.2, 311.4, 836, 308.5, 838, 312.7, 839.3, 312.1, 839.5, 312.5, 844.7, 310, 847.2, 315.1, 841.4, 317.9, 841.1, 317.3, 829, 323.2], [10, 748, 460.8, 750.4, 460.3, 752.5, 469.1, 750, 469.7, 749.8, 469.1, 739, 471.6, 740.1, 476, 728.7, 478.7, 727.6, 473.8, 732.7, 472.6, 732.4, 471.1, 728.2, 472.1, 727.2, 467.8, 732.1, 466.6, 731.8, 465.1, 748.1, 461.3, 748, 460.8], [10, 650.3, 37.1, 648.4, 33.4, 648.8, 33.1, 646, 27.9, 645.6, 28.2, 643.4, 24, 655.9, 17.4, 657.1, 19.7, 659.7, 18.3, 661.2, 21.1, 660, 21.7, 661.4, 24.4, 662.3, 23.9, 664.4, 27.9, 662.2, 29.1, 662.9, 30.4, 650.3, 37.1], [10, 755.8, 89.4, 756.2, 90.1, 758.4, 89.1, 759.6, 91.7, 757.7, 92.6, 758.1, 93.3, 757.8, 93.5, 759.2, 96.3, 760.5, 95.6, 762.2, 99.2, 757.1, 101.6, 757.4, 102.2, 755.4, 103.2, 755.1, 102.6, 751.3, 104.4, 751.2, 104.2, 750, 104.7, 749.4, 103.3, 748.7, 103.7, 744.5, 94.8, 755.8, 89.4], [10, 801.4, 153.5, 795.4, 156.3, 792.5, 150.1, 790.9, 150.9, 789.9, 148.7, 791.8, 147.8, 791, 146.3, 788.6, 147.4, 790.1, 150.6, 787.1, 152, 784.1, 145.4, 790.1, 142.7, 790.4, 143.3, 795.8, 140.9, 797, 144, 794.5, 145.2, 795, 146.3, 797.9, 145, 797, 143.1, 817.3, 133.8, 820.7, 141.3, 800.1, 150.8, 801.4, 153.5], [10, 822.4, 225.7, 824.7, 230.5, 819.1, 233.1, 816.8, 228.3, 822.4, 225.7], [10, 699.7, 561.4, 698.7, 556.1, 704.5, 555, 705.5, 560.3, 699.7, 561.4], [10, 751.9, 608.7, 757.5, 607.5, 759.3, 616.4, 753.7, 617.5, 751.9, 608.7], [10, 735.3, 408.7, 737.3, 417.5, 711.4, 423.3, 709.4, 414.6, 735.3, 408.7], [10, 770.2, 91.8, 773.6, 98.9, 767.2, 101.9, 763.9, 94.7, 770.2, 91.8], [10, 666.1, 366.3, 672.8, 364.7, 676.3, 379.8, 669.7, 381.4, 666.1, 366.3], [10, 763.9, 395.4, 761.4, 389.2, 768.5, 386.3, 771.1, 392.5, 763.9, 395.4], [10, 648.6, 297, 629.4, 301.5, 627.5, 293.3, 646.7, 288.8, 648.6, 297], [10, 882.7, 401.8, 888.6, 399.3, 892.4, 407.9, 886.5, 410.5, 882.7, 401.8], [10, 727, 590.5, 727.8, 594.5, 720.4, 596, 719.6, 592, 727, 590.5], [10, 662.2, 294.3, 656.9, 295.6, 654.8, 287.2, 660.1, 285.9, 662.2, 294.3], [10, 760.6, 47.7, 762.8, 52.8, 757.5, 55.1, 755.3, 50, 760.6, 47.7], [10, 718.8, 580.5, 718.4, 577.6, 723.6, 576.8, 724, 579.7, 718.8, 580.5], [10, 617.7, 0.6, 619.4, 8.5, 599.2, 12.8, 597.5, 5, 617.7, 0.6], [10, 861.6, 344.4, 863.2, 348.1, 856.6, 351, 855, 347.3, 861.6, 344.4], [10, 626.5, 263.3, 634.8, 261.4, 639.3, 282.1, 631, 283.9, 626.5, 263.3], [10, 687.3, 88.8, 685.3, 84.7, 689.9, 82.3, 692, 86.4, 687.3, 88.8], [10, 811.6, 232.5, 815.1, 240.2, 800.2, 247, 796.7, 239.4, 811.6, 232.5], [10, 699.2, 286.2, 677.2, 291.3, 675.2, 282.9, 697.3, 277.8, 699.2, 286.2], [10, 670.8, 302.7, 678.8, 301.2, 683.4, 323.5, 675.1, 325.1, 670.8, 302.7], [10, 686.2, 172.1, 682.7, 165.3, 697.4, 157.7, 700.9, 164.5, 686.2, 172.1], [10, 774.5, 88.6, 795.6, 78.5, 799, 85.7, 778, 95.8, 774.5, 88.6], [10, 674.2, 49.2, 672.3, 45.2, 676.9, 42.9, 678.8, 46.9, 674.2, 49.2], [10, 645.7, 198.8, 643.8, 190.5, 666.2, 185.3, 668.1, 193.6, 645.7, 198.8], [10, 717.5, 458.9, 747, 452.1, 748.8, 460.2, 719.3, 467, 717.5, 458.9], [10, 597.9, 41.9, 605.9, 40.1, 607.6, 47.2, 599.5, 49.1, 597.9, 41.9], [10, 660.3, 301.4, 669, 299.5, 673.9, 321.9, 665.1, 323.8, 660.3, 301.4], [10, 733.5, 483.6, 754.3, 478.8, 756.1, 486.8, 735.3, 491.5, 733.5, 483.6], [10, 784.1, 129, 789.5, 126.3, 791.1, 129.6, 785.7, 132.3, 784.1, 129], [10, 640.6, 176.2, 633.2, 177.9, 629.1, 160.1, 636.5, 158.4, 640.6, 176.2], [10, 723.1, 600.9, 728.6, 600.1, 729.3, 604.6, 723.9, 605.4, 723.1, 600.9], [10, 647.8, 199.2, 665.6, 195.1, 667.4, 202.8, 649.6, 206.8, 647.8, 199.2], [10, 812.4, 219.3, 809.9, 213.7, 816.1, 210.9, 818.6, 216.6, 812.4, 219.3], [10, 762.3, -1.6, 743.3, 7.9, 741.1, 3.4, 760, -6, 762.3, -1.6], [10, 803.4, 174, 801.8, 170.5, 805.4, 168.9, 807, 172.4, 803.4, 174], [10, 729.9, 580.1, 730.7, 583.4, 725.9, 584.4, 725.2, 581.1, 729.9, 580.1], [10, 729.6, 3.2, 728.1, 0.1, 733.7, -2.7, 735.3, 0.4, 729.6, 3.2], [10, 866.9, 247.5, 870.3, 254.6, 847.5, 265.4, 844.2, 258.3, 866.9, 247.5], [10, 814.4, 473.8, 810.1, 475.8, 808, 471.2, 812.2, 469.2, 814.4, 473.8], [10, 657.7, 75.2, 654, 67.9, 672.4, 58.5, 676.1, 65.8, 657.7, 75.2], [10, 688.4, 181, 685.1, 173.9, 699.9, 166.8, 703.3, 173.5, 688.4, 181], [10, 681.5, 402.9, 680.1, 396.5, 689.3, 394.4, 690.7, 400.8, 681.5, 402.9], [10, 722.2, 518.8, 713.4, 521.1, 706.9, 496.2, 715.7, 494, 722.2, 518.8], [10, 605, 207, 603.3, 199.3, 623.4, 194.8, 625.1, 202.5, 605, 207], [10, 744.1, 576.6, 725, 580.9, 723.8, 575.6, 742.9, 571.3, 744.1, 576.6], [10, 744, 618.1, 738.1, 590.9, 746.6, 589, 752.4, 616.3, 744, 618.1], [10, 657.9, 281.2, 650.1, 283, 644.4, 258.5, 652.2, 256.7, 657.9, 281.2], [10, 815.3, 189.2, 809.8, 191.9, 808.5, 189.3, 814, 186.6, 815.3, 189.2], [10, 892.9, 425.5, 890.9, 420.3, 896, 418.3, 898, 423.6, 892.9, 425.5], [10, 647.7, 102.8, 649.6, 111.3, 629.9, 115.9, 627.9, 107.4, 647.7, 102.8], [10, 755.1, 597.4, 749.8, 598.6, 748.9, 595, 754.2, 593.7, 755.1, 597.4], [10, 743.9, 268.9, 749.7, 266.1, 752.1, 271.2, 746.4, 273.9, 743.9, 268.9], [10, 753.6, 50.5, 756.8, 57, 751.3, 59.7, 748.2, 53.2, 753.6, 50.5], [10, 827.3, 531.3, 832.4, 528.9, 834.3, 533, 829.2, 535.4, 827.3, 531.3], [10, 741.7, 432.6, 743.9, 442, 717.1, 448.3, 714.9, 438.9, 741.7, 432.6], [10, 643.1, 310.5, 635.5, 312.2, 633.4, 302.6, 640.9, 300.9, 643.1, 310.5], [10, 638.6, 329.9, 630.4, 331.8, 626.3, 313.6, 634.4, 311.7, 638.6, 329.9], [10, 881.7, 391.6, 885.5, 390.1, 887, 394.1, 883.2, 395.5, 881.7, 391.6], [10, 822.1, 144.6, 826.4, 153.8, 802, 165.1, 797.8, 156, 822.1, 144.6], [10, 845.8, 568.7, 847.3, 572.1, 841.7, 574.5, 840.2, 571.2, 845.8, 568.7], [10, 706.9, 182.4, 711.1, 190.1, 694.4, 199.1, 690.2, 191.3, 706.9, 182.4], [10, 685.9, 384.1, 678.4, 385.8, 673.9, 366, 681.4, 364.3, 685.9, 384.1], [10, 565.5, 9, 563.7, 0.8, 577.7, -2.3, 579.5, 5.8, 565.5, 9], [10, 708.5, 156.6, 714.4, 153.6, 718.4, 161.9, 712.5, 164.8, 708.5, 156.6], [10, 770.8, 77.8, 768.3, 72.5, 771.2, 71.1, 773.8, 76.4, 770.8, 77.8], [10, 726.5, 624.1, 722.6, 625, 721.6, 620.9, 725.5, 620, 726.5, 624.1], [10, 587.7, 2.8, 588.5, 6.5, 583.4, 7.6, 582.6, 3.9, 587.7, 2.8], [10, 825.3, 437.3, 828.6, 446, 812.3, 453.8, 809.1, 445.1, 825.3, 437.3], [10, 785.7, 132.6, 788.7, 139.6, 784, 141.9, 780.7, 135, 785.7, 132.6], [10, 704.5, 234.5, 725.6, 223.7, 729.3, 231, 708.2, 241.8, 704.5, 234.5], [10, 719.2, 354, 721.2, 363.9, 700, 368.2, 698, 358.4, 719.2, 354], [10, 859.5, 533.6, 836.4, 544.8, 831.8, 535.2, 855, 524.1, 859.5, 533.6], [10, 596.6, 16.5, 618.9, 11.7, 621, 20.8, 598.7, 25.7, 596.6, 16.5], [10, 765.4, 11.6, 769.1, 18.9, 750.6, 28.3, 747, 21, 765.4, 11.6], [10, 667.7, 40.1, 671.8, 48, 653.1, 57.7, 649, 49.8, 667.7, 40.1], [10, 674.4, 514.9, 672.5, 506.2, 697.6, 500.7, 699.4, 509.4, 674.4, 514.9], [10, 770.1, 19.4, 773.9, 27, 755.9, 36, 752.1, 28.4, 770.1, 19.4], [10, 696.5, 207.4, 692.9, 200.5, 712.8, 190.2, 716.3, 197.1, 696.5, 207.4], [10, 802.9, 441, 805.3, 446.2, 799.8, 448.8, 797.4, 443.6, 802.9, 441], [10, 610.8, 164.3, 618.4, 162.5, 623.4, 184, 615.8, 185.8, 610.8, 164.3], [10, 694.3, 125.6, 692.2, 118.6, 695.5, 117.5, 697.7, 124.6, 694.3, 125.6], [10, 694.6, 380.7, 686.7, 382.5, 682.9, 366.1, 690.9, 364.3, 694.6, 380.7], [10, 776.1, 278.9, 779.3, 285.6, 762.2, 293.8, 759, 287.1, 776.1, 278.9], [10, 652.8, 213.1, 661, 211.3, 666.2, 234.3, 658, 236.2, 652.8, 213.1], [10, 577.8, 86.8, 594.4, 83.1, 596.6, 92.9, 580, 96.6, 577.8, 86.8], [10, 698.6, 369.4, 693.4, 370.6, 691.2, 361.3, 696.5, 360.1, 698.6, 369.4], [10, 723.1, 590.3, 721.3, 583, 725, 582, 726.8, 589.3, 723.1, 590.3], [10, 634, 116.2, 642.3, 114.3, 643.4, 119.4, 635.1, 121.2, 634, 116.2], [10, 602.9, 103.7, 604.5, 111.6, 582.7, 116.2, 581, 108.3, 602.9, 103.7], [10, 776.3, 347, 773.2, 340.6, 791.6, 331.7, 794.7, 338.1, 776.3, 347], [10, 704.5, 233.1, 700.7, 225.8, 719.8, 215.8, 723.6, 223, 704.5, 233.1], [10, 830, 452.5, 832.6, 457.9, 831.6, 458.3, 833.2, 461.8, 818.5, 468.7, 814.3, 459.8, 830, 452.5], [10, 853.1, 346.1, 857.2, 354.9, 841.5, 362.3, 840.2, 359.5, 838.8, 360.2, 835.9, 354.1, 853.1, 346.1], [10, 790.8, 163.8, 793.9, 170.2, 791.9, 171.2, 792.9, 173.2, 776.4, 181.3, 772.3, 172.9, 790.8, 163.8], [10, 795.7, 187.2, 800, 195.8, 786.5, 202.6, 785.1, 199.7, 783.5, 200.5, 780.6, 194.7, 795.7, 187.2], [10, 672.3, 414.3, 673.8, 421.4, 655.4, 425.2, 655.5, 425.7, 652.6, 426.3, 651, 418.7, 672.3, 414.3], [10, 673.8, 127.7, 671.8, 123.9, 673.2, 123.1, 671.7, 120, 688.6, 111.2, 692.1, 117.9, 673.8, 127.7], [10, 807.9, 268.1, 804.2, 259.8, 821.3, 252, 822.8, 255.6, 825.7, 254.3, 827.9, 259, 807.9, 268.1], [10, 735.3, 234.5, 737.5, 240.3, 739.1, 239.6, 740.4, 242.8, 735.9, 244.5, 732.4, 235.7, 735.3, 234.5], [10, 794.8, 226.7, 791.8, 220.7, 792.7, 220.2, 791.5, 217.8, 806.6, 210.1, 810.9, 218.6, 794.8, 226.7], [10, 620.8, 98.7, 619.2, 91.3, 621.4, 90.9, 621.3, 90.2, 641.9, 85.8, 643.6, 93.8, 620.8, 98.7], [10, 846.5, 289.9, 850, 297.1, 843.3, 300.3, 842.3, 298.3, 839.3, 299.8, 836.8, 294.6, 846.5, 289.9], [10, 694.3, 269.8, 685.7, 271.8, 682, 255.7, 686.5, 254.7, 686.4, 253.9, 690.4, 253, 694.3, 269.8], [10, 654, 385.3, 643.9, 387.6, 642.3, 379.7, 644.3, 379.3, 643.2, 372.9, 651.4, 371.4, 654, 385.3], [10, 743.8, 274.5, 745.8, 278.3, 745, 278.8, 746.9, 282.5, 723.8, 294.3, 720, 286.8, 743.8, 274.5], [10, 747.6, 551.1, 745.8, 543.2, 771.7, 537.5, 772.3, 540.1, 772.9, 540, 774, 545.3, 747.6, 551.1], [10, 650.4, 298, 651.9, 305.1, 644, 306.8, 643.1, 302.6, 642.2, 302.8, 641.6, 299.9, 650.4, 298], [10, 777.6, 288.5, 779.9, 293, 779.3, 293.3, 780.9, 296.5, 761.9, 305.9, 758.1, 298.1, 777.6, 288.5], [10, 799.5, 200.2, 803.7, 209, 790.8, 215.2, 789.4, 212.4, 787.7, 213.2, 784.8, 207.2, 799.5, 200.2], [10, 670.9, 118.7, 667.4, 112, 683.9, 103.1, 685.7, 106.4, 687.6, 105.4, 689.4, 109, 670.9, 118.7], [10, 809, 389.4, 811.2, 394.1, 811, 394.2, 813, 398.5, 798.4, 405.3, 794.2, 396.3, 809, 389.4], [10, 757, 74.1, 761, 82.2, 743.4, 90.9, 741.8, 87.8, 741.2, 88.1, 738.8, 83.1, 757, 74.1], [10, 660.1, 84.5, 658.1, 80.6, 658.6, 80.4, 656.8, 76.9, 674.9, 67.6, 678.6, 75, 660.1, 84.5], [10, 692.4, 41.2, 696.4, 48.8, 685.8, 54.5, 683.9, 50.8, 677.8, 54.1, 675.7, 50.1, 692.4, 41.2], [10, 778.1, 144.8, 782.1, 153, 769, 159.4, 767.6, 156.5, 767, 156.7, 764.4, 151.4, 778.1, 144.8], [10, 688.5, 29.1, 692.6, 36.7, 681.8, 42.5, 679.9, 38.9, 673.9, 42.1, 671.8, 38.1, 688.5, 29.1], [10, 743.6, 542.9, 743.9, 544.1, 743.1, 544.3, 743.9, 548.3, 739, 549.3, 738, 544, 743.6, 542.9], [10, 599.7, 38.7, 598.1, 30.6, 600.8, 30.1, 600.6, 29.2, 624.4, 24.5, 626.2, 33.4, 599.7, 38.7], [10, 839.9, 258.1, 837.9, 253.7, 841.4, 252.1, 840, 249.1, 863.1, 238.3, 866.5, 245.6, 839.9, 258.1], [10, 687.9, 512.5, 689.3, 519, 681, 520.8, 680.5, 518.4, 674.5, 519.7, 673.6, 515.6, 687.9, 512.5], [10, 693.7, 138.4, 697.7, 146.5, 696.2, 147.3, 696.3, 147.5, 678.9, 156.3, 674.8, 148.2, 693.7, 138.4], [10, 809.6, 208.1, 808.5, 205.6, 810.2, 204.9, 809.6, 203.4, 813, 202, 814.7, 206, 809.6, 208.1], [10, 760.1, 137.3, 758.2, 133.5, 760.5, 132.4, 757.9, 127.3, 769.9, 121.4, 774.3, 130.2, 760.1, 137.3], [10, 876.6, 366.3, 869, 369.6, 864.5, 359, 861.9, 360.1, 860.1, 355.9, 870.3, 351.5, 876.6, 366.3], [10, 797.1, 235.7, 794.6, 230.7, 795.2, 230.3, 794, 227.9, 808.9, 220.5, 812.6, 228, 797.1, 235.7], [10, 864.8, 353.3, 863.4, 350.3, 865.9, 349.1, 864.7, 346.7, 867.7, 345.2, 870.3, 350.7, 864.8, 353.3], [10, 682.7, 410.7, 676.7, 412.1, 675.8, 408.2, 678.8, 407.5, 677.6, 402.1, 680.7, 401.5, 682.7, 410.7], [10, 733.1, 510.9, 731.3, 503, 733.9, 502.4, 733.8, 501.9, 760.3, 496.1, 762.1, 504.7, 733.1, 510.9], [10, 630.1, 144.3, 626.5, 145.1, 625.8, 142.1, 622.7, 142.8, 618.8, 125.6, 625.5, 124, 630.1, 144.3], [10, 787.1, 153, 790.1, 159.3, 788.2, 160.2, 789.2, 162.3, 772.8, 170.2, 768.8, 161.9, 787.1, 153], [10, 799.7, 167.1, 794, 169.5, 791.4, 163.5, 794, 162.3, 791.5, 156.4, 794.5, 155.1, 799.7, 167.1], [10, 764.6, 148.6, 762.3, 143.8, 763.3, 143.3, 761.7, 140, 774.3, 133.9, 778.2, 142, 764.6, 148.6], [10, 804.7, 376.5, 807, 381.1, 806.6, 381.3, 808.7, 385.4, 794.5, 392.5, 790.2, 383.8, 804.7, 376.5], [10, 743.3, 247.2, 746, 245.8, 744.3, 242.7, 760, 234.3, 764.1, 242, 745.8, 251.8, 743.3, 247.2], [10, 609.6, 129.2, 613.1, 128.5, 613.3, 129.1, 617.3, 128.2, 621.5, 147.1, 613.7, 148.9, 609.6, 129.2], [10, 620.4, 162.3, 623.9, 161.5, 624.6, 164.3, 627.9, 163.5, 631.9, 181, 625, 182.5, 620.4, 162.3], [10, 756.4, 409.2, 752.8, 402.2, 764.6, 396.1, 766.1, 399.1, 766.3, 399, 768.3, 403, 756.4, 409.2], [10, 797.3, 355.1, 800, 360.5, 798.9, 361, 800.3, 363.9, 784.3, 371.9, 780.2, 363.5, 797.3, 355.1], [10, 801.3, 366, 803.8, 370.9, 803.2, 371.2, 804.5, 373.8, 784.7, 383.8, 780.9, 376.3, 801.3, 366], [10, 793.8, 175.2, 795.9, 179.9, 793.9, 180.8, 795.6, 184.5, 790.3, 186.9, 789.8, 185.9, 779.6, 190.6, 776.2, 183.2, 793.8, 175.2], [10, 746.5, 45.1, 751.6, 43.1, 751.8, 43.5, 754.6, 42.3, 755.8, 45.4, 752.9, 46.5, 754.2, 49.7, 749.1, 51.7, 746.5, 45.1], [10, 596.4, 3.7, 596, 2.2, 594, 2.7, 593, -2, 595, -2.4, 594.6, -4.4, 615.1, -9, 616.9, -0.9, 596.4, 3.7], [10, 813.3, 492.9, 814.1, 492.5, 811.4, 486.8, 817.9, 483.7, 820.6, 489.3, 819.5, 489.8, 824.9, 501.5, 818.6, 504.4, 813.3, 492.9], [10, 723.3, 133.3, 726, 138.3, 725.5, 138.5, 727.3, 141.9, 715.1, 148, 712, 142, 710.1, 142.9, 709, 140.8, 723.3, 133.3], [10, 735.6, 70.9, 731.8, 62.9, 741.7, 58.2, 742, 58.9, 744.7, 57.6, 745.3, 58.9, 746.3, 58.4, 749.2, 64.5, 735.6, 70.9], [10, 680.5, 94.5, 684.6, 102.3, 669.8, 110.1, 669.5, 109.5, 667.6, 110.5, 664, 103.8, 665.7, 102.9, 665.5, 102.5, 680.5, 94.5], [10, 715.8, 151.1, 727.9, 145, 730.1, 149.2, 729, 149.8, 732.1, 155.9, 732.4, 155.7, 734.1, 159.1, 722.7, 164.8, 715.8, 151.1], [10, 742.2, 567.2, 747.6, 565.9, 748.4, 569.1, 747.7, 569.3, 749.5, 576.8, 750, 576.7, 750.8, 580, 745.6, 581.2, 742.2, 567.2], [10, 604.5, 180.9, 603.9, 181, 605.2, 187.4, 600, 188.5, 598.8, 182.7, 597.7, 182.9, 594.6, 167.1, 601.5, 165.7, 604.5, 180.9], [10, 762.3, 63.1, 758.7, 55.9, 764.6, 53, 764.4, 52.5, 774.9, 47.3, 775.1, 47.7, 780.3, 45.1, 783.9, 52.4, 762.3, 63.1], [10, 722.4, 373.7, 723.5, 378.6, 721.4, 379, 722.1, 382.5, 705.3, 386.2, 704.2, 381.2, 703.2, 381.4, 702.5, 378, 722.4, 373.7], [10, 694, 489.2, 696.7, 488.6, 698.8, 497.7, 695.2, 498.5, 695, 497.8, 670.3, 503.4, 668.2, 494, 693.8, 488.3, 694, 489.2], [10, 581.5, 10.9, 583.4, 19, 569.8, 22.2, 569.6, 21.3, 567.3, 21.8, 566.7, 19.2, 565.4, 19.5, 564.3, 14.9, 581.5, 10.9], [10, 587.5, 128.4, 593.6, 127, 593.8, 128.1, 606.9, 125.2, 609.3, 135.7, 596.3, 138.5, 596.6, 139.8, 590.3, 141.2, 587.5, 128.4], [10, 694.6, 106.5, 692.4, 102.4, 697.8, 99.6, 697.1, 98.3, 698.4, 97.6, 697.1, 95.2, 707.9, 89.5, 712, 97.3, 694.6, 106.5], [10, 690.6, 95.1, 688.5, 91.1, 693.7, 88.2, 693, 86.9, 694.4, 86.2, 693.1, 83.8, 703.6, 78.1, 707.8, 85.8, 690.6, 95.1], [10, 627.6, 61, 635.9, 59.1, 640.7, 79.4, 640.2, 79.5, 641, 82.9, 638.7, 83.4, 638.4, 82.4, 632.9, 83.7, 627.6, 61], [10, 812, 180.6, 808.8, 173.9, 828, 164.7, 827.8, 164.4, 830.2, 163.3, 833.8, 170.8, 831.5, 171.9, 831.3, 171.4, 812, 180.6], [10, 675.8, 137.2, 671.9, 129.8, 686.7, 121.8, 687.9, 124.1, 689, 123.5, 691, 127.2, 689.8, 127.8, 690.6, 129.3, 675.8, 137.2], [10, 743.9, 443.1, 745.6, 451.2, 718.6, 457.1, 718.4, 455.7, 713.9, 456.7, 712.6, 450.8, 716.9, 449.9, 716.7, 449, 743.9, 443.1], [10, 835.2, 349.1, 830.6, 339, 838.4, 335.5, 838.7, 336.2, 844.6, 333.5, 846.6, 337.8, 847.7, 337.3, 850, 342.4, 835.2, 349.1], [10, 705.2, 490.5, 703.1, 481.4, 706.1, 480.7, 705.3, 477, 708.7, 476.3, 710.1, 482.3, 718.2, 480.4, 719.8, 487.1, 705.2, 490.5], [10, 809.2, 182.7, 806.2, 184, 806.5, 184.9, 801.3, 187.2, 799.6, 183.3, 804.9, 181, 802.7, 175.9, 805.7, 174.6, 809.2, 182.7], [10, 793, 125.4, 791.7, 122.5, 787.9, 124.2, 785.9, 119.9, 789.9, 118, 789.7, 117.6, 808.9, 108.7, 812.4, 116.4, 793, 125.4], [10, 811.5, 279.7, 809, 280.8, 806, 274.2, 808.7, 272.9, 807.8, 270.9, 826.1, 262.6, 830.9, 273.2, 812.4, 281.6, 811.5, 279.7], [10, 905.5, 481.6, 908.6, 488.4, 906.1, 489.5, 907, 491.5, 892, 498.3, 890.4, 494.7, 890, 494.9, 887.7, 489.7, 905.5, 481.6], [10, 608.5, 164.9, 611.5, 180.1, 612.9, 179.8, 614.1, 186, 606.5, 187.5, 605.3, 181.3, 606.5, 181, 603.5, 165.9, 608.5, 164.9], [10, 711.5, 260.1, 707.7, 252.5, 726.6, 243, 726.7, 243.4, 728.9, 242.3, 732.4, 249.3, 730.3, 250.3, 730.5, 250.6, 711.5, 260.1], [10, 767.4, 30.4, 767.6, 30.8, 772.9, 28.2, 776.5, 35.6, 771, 38.3, 770.8, 37.8, 760, 43.2, 756.4, 35.9, 767.4, 30.4], [10, 818.3, 241.3, 821.9, 249.1, 804.6, 257.2, 804.6, 257, 802.6, 257.9, 799.8, 251.8, 801.1, 251.2, 800.3, 249.7, 818.3, 241.3], [10, 915.5, 365.9, 918.8, 373.3, 895.1, 384.2, 893.5, 380.9, 892, 381.6, 890.9, 379.1, 892.5, 378.4, 891.7, 376.8, 915.5, 365.9], [10, 816.8, 126.9, 794.3, 137.6, 795.7, 140.7, 790.4, 142.9, 787.7, 136.9, 792.2, 134.9, 790.1, 130.5, 813.3, 119.5, 816.8, 126.9], [10, 603, 94.3, 603.4, 96.2, 607.6, 95.3, 608.6, 99.8, 604.6, 100.6, 605, 102.5, 582.9, 107.2, 581.2, 99, 603, 94.3], [10, 648.7, 407.8, 647.2, 400.6, 668.2, 396.2, 668.6, 398.5, 669.8, 398.3, 670.4, 401, 669.3, 401.2, 669.8, 403.5, 648.7, 407.8], [10, 848.3, 205.1, 851.9, 213, 832.4, 222, 832.2, 221.5, 829.1, 222.9, 826, 216, 828.4, 214.9, 828.2, 214.4, 848.3, 205.1], [10, 765, 117.1, 756.2, 121.3, 754.7, 118.1, 752.5, 119.1, 750.8, 115.6, 752.9, 114.5, 751.3, 111.2, 760.1, 107, 765, 117.1], [10, 833.8, 776.3, 833.7, 775.8, 838.1, 774.9, 839.8, 783.4, 835.6, 784.2, 835.5, 783.8, 814.7, 788.1, 814.3, 786.2, 810.7, 787, 809.9, 783.2, 813.4, 782.5, 813, 780.6, 833.8, 776.3], [10, 810.7, 779.6, 810.4, 777.9, 803.3, 779.5, 802.8, 777.1, 806.4, 776.3, 805.9, 774.4, 808.5, 773.8, 808.3, 772.8, 809.3, 772.6, 809.2, 772.1, 831.5, 767.2, 831.4, 766.7, 835.2, 765.9, 837, 773.9, 835.2, 774.3, 835.3, 774.8, 833.3, 775.2, 833.2, 774.6, 810.7, 779.6], [10, 861.5, 766.5, 859.4, 761.6, 856.3, 762.9, 855.5, 761, 858.6, 759.6, 858.2, 758.7, 876.9, 750.4, 880.3, 758.1, 861.5, 766.5], [10, 534.1, 812.6, 533, 800.2, 557.1, 798.2, 558.1, 810.6, 534.1, 812.6], [10, 503.4, 800.2, 504.6, 813.7, 482, 815.9, 481.3, 810.8, 479.4, 811, 478.5, 802.2, 503.4, 800.2], [10, 609.6, 793.2, 610.1, 801.4, 591.5, 802.7, 591, 794.4, 609.6, 793.2], [10, 762.5, 778.4, 764.7, 787.5, 757.3, 789.3, 757.8, 791.4, 754.9, 792.1, 754.4, 790.1, 736.2, 794.4, 734.1, 785.1, 762.5, 778.4], [10, 835.6, 762.9, 829.1, 764.2, 829.6, 766.5, 822.7, 767.9, 822.3, 765.7, 810.9, 768, 811.1, 769.2, 804, 770.6, 802.5, 763.4, 809.1, 762.1, 809, 761.7, 834.3, 756.6, 835.6, 762.9], [10, 590.4, 792.7, 589.6, 784.6, 609, 782.8, 609.1, 784.2, 610.6, 784.1, 611.1, 789.5, 609.7, 789.6, 609.8, 790.9, 590.4, 792.7], [10, 828.4, 743.6, 829.7, 749.8, 828.2, 750.2, 829.2, 754.8, 813.1, 758.2, 813, 757.7, 808.9, 758.6, 806.8, 748.8, 811.1, 747.9, 810.9, 747.3, 828.4, 743.6], [10, 753.1, 766.1, 755.6, 777.2, 740.3, 780.7, 737.8, 769.6, 753.1, 766.1], [10, 801.1, 737, 826.7, 731.8, 828.6, 741.2, 803, 746.4, 801.1, 737], [10, 608.4, 774.4, 608.9, 779.3, 594.3, 780.8, 594.5, 781.9, 586.2, 782.6, 585.8, 776.6, 608.4, 774.4], [10, 646.6, 771.4, 647.3, 778.9, 628.9, 780.6, 628.2, 773.1, 646.6, 771.4], [10, 695.2, 773, 694.8, 768.8, 694.1, 768.8, 693.8, 765.4, 694.7, 765.3, 694.6, 764.1, 707.7, 762.9, 707.8, 764.5, 709.2, 764.3, 709.4, 766.7, 709.7, 766.7, 709.8, 768.5, 710.4, 768.4, 710.5, 769.9, 709.9, 770, 710, 771.7, 695.2, 773], [10, 630, 770.8, 629.3, 763.1, 647.5, 761.4, 648.3, 769, 630, 770.8], [10, 438.7, 770.8, 439.5, 780.1, 419, 781.9, 419, 781.3, 416.5, 781.5, 415.8, 773.7, 418.3, 773.4, 418.3, 772.7, 438.7, 770.8], [10, 804.5, 724.5, 811.9, 723.1, 811.8, 722.6, 816.7, 721.6, 816.8, 722.1, 822.5, 721, 823.5, 726.1, 821.4, 726.5, 822.1, 730.4, 806.3, 733.5, 804.5, 724.5], [10, 724.5, 752.1, 727.1, 751.5, 727.2, 751.9, 744.9, 747.8, 746.9, 756.5, 726.6, 761.1, 724.5, 752.1], [10, 724.4, 744.8, 726.8, 741.7, 737.9, 739.3, 739.8, 748.1, 725.8, 751.2, 724.4, 744.8], [10, 892.9, 696.2, 909.4, 688.9, 910.2, 690.8, 912.7, 689.7, 915.7, 696.8, 896.8, 705.1, 892.9, 696.2], [10, 815.9, 697.5, 817.7, 705.6, 791.2, 711.5, 789.4, 703.4, 815.9, 697.5], [10, 700.9, 721.8, 701, 722.5, 702.7, 722.3, 703.7, 730.7, 701.9, 730.9, 701.9, 731.2, 682.6, 733.4, 681.5, 724, 700.9, 721.8], [10, 739.8, 713.8, 740.9, 718.2, 739, 718.6, 740.3, 723.8, 729.4, 726.4, 729.2, 725.8, 725.2, 726.7, 724.3, 722.9, 721.8, 723.5, 720.6, 718.4, 739.8, 713.8], [10, 430.3, 741.7, 431.1, 751.4, 421.5, 752.2, 421.6, 753.6, 413.3, 754.3, 412.5, 744, 415.4, 743.9, 415.3, 743, 430.3, 741.7], [10, 813.8, 688, 815.8, 696.8, 788.2, 702.9, 786.2, 694.1, 813.8, 688], [10, 692.4, 713.4, 693, 721.8, 674.1, 723.3, 673.5, 714.9, 692.4, 713.4], [10, 740, 704.7, 740.1, 705.1, 745.5, 703.9, 746.4, 707.7, 746.1, 707.8, 746.9, 711.7, 740.3, 713.2, 740.3, 713.1, 720.6, 717.5, 718.8, 709.5, 740, 704.7], [10, 841.9, 701, 840.8, 701.5, 839.9, 699.5, 841.1, 699, 840.2, 697, 859.1, 688.5, 860.9, 692.6, 842, 701.1, 841.9, 701], [10, 518.5, 732.6, 517.7, 723.3, 541.8, 721.3, 542.6, 730.6, 518.5, 732.6], [10, 809.1, 679.3, 809.2, 679.7, 811.3, 679.2, 813.2, 687.4, 811, 687.9, 811.1, 688.3, 784.4, 694.3, 782.4, 685.4, 809.1, 679.3], [10, 695.4, 703.2, 695.5, 703.9, 696.3, 703.9, 697.1, 711.4, 696.2, 711.5, 696.2, 712.1, 671.6, 714.5, 670.8, 705.6, 695.4, 703.2], [10, 744.7, 691.9, 746.5, 700.6, 742, 701.5, 742.1, 702.2, 718.6, 707, 716.7, 697.6, 744.7, 691.9], [10, 900, 659.5, 902.7, 665.6, 900.7, 666.5, 902.1, 669.6, 886, 676.8, 884.4, 673.3, 881.4, 674.6, 879, 669.3, 882.2, 667.9, 882.1, 667.6, 900, 659.5], [10, 517.2, 722.7, 516.2, 713.4, 534.5, 711.6, 534.8, 715.2, 537.2, 715.1, 537.3, 715.5, 541.7, 715.1, 542.2, 719.7, 537.8, 720.2, 537.8, 720.6, 517.2, 722.7], [10, 649.6, 715.3, 655.3, 714.8, 655.7, 720, 647.1, 720.7, 646.8, 716.2, 622.4, 718.2, 621.7, 710.3, 649, 708.1, 649.6, 715.3], [10, 809.4, 670, 811.3, 678.2, 783.8, 684.4, 781.9, 676.1, 809.4, 670], [10, 621.7, 709.2, 620.9, 701.1, 645.1, 698.8, 645.1, 699.2, 649.1, 698.9, 649.1, 699.5, 650.2, 699.4, 650.3, 700.7, 649.5, 700.8, 650, 706.5, 621.7, 709.2], [10, 668.5, 696.5, 694.2, 694.3, 694.9, 702.6, 669.2, 704.8, 668.5, 696.5], [10, 429.6, 712.2, 430.6, 724.4, 417.2, 725.6, 417.1, 724.9, 413.8, 725.2, 412.9, 714.3, 416.3, 714, 416.2, 713.3, 429.6, 712.2], [10, 516.1, 710.3, 515.8, 707.1, 515.5, 707.2, 514.9, 700.8, 528.8, 699.7, 528.6, 697.2, 537.7, 696.5, 537.8, 697.5, 539.3, 697.3, 539.5, 699.2, 533.5, 699.7, 533.6, 701.7, 537, 701.4, 537.1, 702, 540, 701.7, 540.5, 707.7, 534.3, 708.2, 534.3, 708.8, 516.1, 710.3], [10, 715.2, 692.8, 713.3, 683.8, 740.1, 678.1, 740.6, 680.2, 743.5, 679.5, 744.4, 684, 741.5, 684.7, 742, 687.1, 715.2, 692.8], [10, 620.8, 700, 620, 691.6, 645.3, 689.4, 646.1, 697.8, 620.8, 700], [10, 580.3, 704.6, 580.3, 703.7, 577.5, 704, 576.6, 696.2, 579.3, 695.9, 579.2, 695.4, 584.6, 694.8, 584.6, 694.5, 599.3, 692.8, 600.4, 702.3, 580.3, 704.6], [10, 805.3, 661, 806.4, 665.8, 785.1, 670.7, 784, 665.8, 805.3, 661], [10, 642.5, 683, 642.8, 688.8, 618.2, 690.4, 617.8, 684.6, 642.5, 683], [10, 433.4, 707, 429.1, 707.3, 429.1, 708.3, 417.6, 709, 417.6, 708.3, 414.4, 708.5, 414.2, 704.9, 411, 705.1, 410.6, 697.5, 413.3, 697.4, 413.3, 697, 418.1, 696.7, 418.1, 695.6, 428, 695, 428, 695.6, 432.6, 695.3, 433.4, 707], [10, 802, 654.1, 802.5, 656.4, 804.6, 655.9, 805.6, 660.6, 786.2, 664.8, 786.1, 664.3, 780.3, 665.5, 778.9, 659.1, 802, 654.1], [10, 660.6, 682.4, 663.4, 682.2, 663.1, 678.6, 686.8, 676.5, 687.4, 684.4, 661, 686.7, 660.6, 682.4], [10, 890.8, 634.9, 892.7, 634.1, 894.7, 638.6, 893.5, 639.2, 895.1, 642.9, 885.3, 647.2, 886.3, 649.6, 880.6, 652.1, 879.3, 649.1, 880.2, 648.6, 878.3, 644.1, 875.3, 645.4, 873.9, 642.1, 890.7, 634.8, 890.8, 634.9], [10, 726.1, 667, 727.2, 671.7, 725, 672.2, 725.8, 675.9, 711.4, 679.2, 710.6, 675.5, 709.7, 675.7, 708.6, 671, 726.1, 667], [10, 495.7, 709.8, 496.5, 718.9, 491.1, 719.3, 491.7, 726.2, 486.1, 726.7, 485.5, 719.9, 476.7, 720.6, 476.2, 714.4, 478.9, 714.2, 478.6, 711.2, 495.7, 709.8], [10, 688.6, 666.5, 689.4, 674.9, 664.8, 677.1, 664.7, 676.5, 662.6, 676.7, 661.9, 668.9, 688.6, 666.5], [10, 642.9, 679.2, 617.6, 681.1, 617.1, 673, 642.3, 671.2, 642.9, 679.2], [10, 784.6, 650.9, 786.9, 650.4, 786.2, 647.2, 800.3, 644.4, 800.9, 647.7, 801.8, 647.5, 802.6, 651.6, 785.5, 655.1, 784.6, 650.9], [10, 491.5, 698.4, 492.3, 706.8, 471.6, 708.8, 471.5, 708.1, 466.9, 708.6, 466.5, 704.4, 468.6, 704.2, 468.3, 701.2, 470.3, 701, 470.2, 700.5, 491.5, 698.4], [10, 685.6, 657.6, 686.3, 665.7, 658.4, 667.9, 657.8, 659.8, 685.6, 657.6], [10, 723.2, 653.5, 724.2, 658, 725.1, 657.8, 726.1, 662, 715.5, 664.4, 716, 666.6, 711.7, 667.6, 711.2, 665.2, 708.5, 665.8, 707.7, 662.3, 706.8, 662.5, 705.6, 657.4, 723.2, 653.5], [10, 617.2, 671.7, 616.6, 663.3, 641.5, 661.5, 641.7, 663.9, 645.6, 663.6, 645.9, 667.4, 642.1, 667.6, 642.3, 669.9, 617.2, 671.7], [10, 770.1, 648.5, 768.3, 640.6, 798.3, 633.8, 800.1, 641.8, 770.1, 648.5], [10, 656.4, 649.8, 685.6, 647, 686.5, 656.4, 657.3, 659.2, 656.4, 649.8], [10, 795.9, 623.1, 797.8, 631.8, 781.2, 635.5, 779.3, 626.7, 795.9, 623.1], [10, 720.1, 640, 721.3, 645, 719.1, 645.5, 719.9, 649, 705.6, 652.4, 704.7, 648.8, 703.7, 649.1, 702.6, 644.2, 720.1, 640], [10, 613.1, 653.6, 634.4, 651.9, 635, 660.1, 613.7, 661.8, 613.1, 653.6], [10, 592.4, 630.8, 592.9, 640, 586.2, 640.4, 586.3, 641.3, 580.4, 641.6, 580.3, 640.1, 576.3, 640.3, 576.1, 637.5, 572.3, 637.8, 572, 633.6, 575.7, 633.4, 575.6, 631.8, 592.4, 630.8], [10, 616.5, 637.4, 615.6, 627.3, 617, 627.1, 617, 626.7, 632.5, 625.3, 632.7, 627.6, 633.6, 627.5, 634.2, 634, 633.3, 634, 633.4, 634.9, 639.2, 634.4, 639.5, 637.4, 633.2, 637.9, 633.1, 635.9, 616.5, 637.4], [10, 676.4, 624, 676.8, 633.3, 670.7, 633.6, 670.8, 634.5, 666.7, 634.7, 666.7, 634.2, 662.1, 634.4, 662, 633.6, 658, 633.8, 657.6, 625.5, 665.2, 625.1, 665.2, 624.5, 676.4, 624], [10, 426, 644.3, 426, 644.9, 429.2, 644.6, 429.9, 651.5, 427.9, 651.7, 428.3, 656.5, 419.5, 657.4, 419.4, 655.6, 418.4, 655.7, 418.5, 656.4, 409, 657.4, 409, 656.7, 406.5, 656.9, 405.7, 648.9, 408.3, 648.6, 408.1, 646.1, 426, 644.3], [10, 673.8, 612.5, 674.3, 618.3, 672.3, 618.5, 672.7, 622.1, 655.2, 623.7, 654.4, 614.2, 673.8, 612.5], [10, 636, 608, 636.7, 616.7, 629.3, 617.3, 629.3, 617.5, 624.9, 617.9, 624.9, 618.7, 621.7, 618.9, 621.6, 618.4, 617.1, 618.8, 616.9, 616.5, 614.5, 616.7, 613.9, 609.9, 636, 608], [10, 424.6, 611.9, 425.4, 623.4, 421.7, 623.6, 421.6, 622.5, 412.5, 623.1, 412.6, 623.8, 403.9, 624.4, 403.2, 613.2, 410.8, 612.7, 410.8, 612.8, 424.6, 611.9], [10, 590.6, 610.2, 591, 615.9, 589.2, 616, 589.5, 620.1, 579.5, 620.8, 579.4, 619.5, 575.5, 619.8, 574.9, 611.4, 590.6, 610.2], [10, 589.5, 599.8, 589.9, 608.4, 588.5, 608.5, 588.5, 610, 574.1, 610.7, 573.9, 605.8, 574.4, 605.8, 574.2, 600.9, 589.5, 599.8], [10, 613.7, 608.2, 613.6, 606.5, 612.8, 606.5, 612.5, 600.6, 612.8, 600.6, 612.7, 598.4, 627.5, 597.6, 627.5, 598, 631.4, 597.8, 632, 606.7, 628.5, 606.9, 628.6, 607.3, 613.7, 608.2], [10, 588.8, 588.2, 589.5, 597.3, 587, 597.5, 587.2, 598.9, 577.6, 599.7, 577.4, 597.3, 575, 597.5, 574.3, 589.5, 588.8, 588.2], [10, 587.6, 588.1, 572, 589.3, 571.2, 580.4, 586.9, 579.1, 587.6, 588.1], [10, 614.7, 582.3, 614.3, 578.1, 612.3, 578.3, 611.8, 572.5, 628.6, 571.2, 628.7, 572.3, 633.9, 571.9, 634.7, 580.6, 614.7, 582.3], [10, 650, 571.4, 649.8, 569.5, 647.8, 569.7, 647.5, 566.3, 649.6, 566.2, 649.2, 561.7, 664.1, 560.4, 664.5, 563.8, 665.3, 563.7, 665.8, 570, 650, 571.4], [10, 587.2, 567.8, 587.8, 576.6, 580.5, 577.1, 580.6, 578.3, 568.6, 579.2, 568.6, 578.7, 564.8, 579, 564.1, 570.3, 568.7, 570, 568.6, 569.3, 587.2, 567.8], [10, 631.6, 553, 631.6, 554.4, 635.8, 554.2, 636.2, 560.8, 632.7, 561, 632.8, 563.5, 626.8, 564, 626, 565.1, 622, 565.4, 621, 565, 609.9, 565.8, 609.4, 560.9, 607.6, 561, 607.3, 554.8, 615.2, 554.3, 615.6, 553.6, 619.4, 553.4, 619.8, 553.9, 631.6, 553], [10, 643.9, 560.3, 643.3, 552.1, 645.4, 552, 645.4, 550.8, 663.3, 549.5, 663.9, 558.8, 643.9, 560.3], [10, 586, 556.2, 586.3, 560.9, 584.4, 561, 584.8, 565.6, 570.4, 566.7, 570.3, 565.4, 566.8, 565.6, 566.5, 562.1, 569.8, 561.8, 569.8, 561.4, 570.6, 561.4, 570.3, 557.5, 586, 556.2], [10, 396.7, 541.8, 396.5, 539.7, 395.5, 539.8, 394.8, 532.2, 398, 532, 397.9, 530.5, 410.5, 529.4, 410.7, 532.2, 414.7, 531.8, 415.2, 537.8, 412.6, 538, 412.8, 540.4, 396.7, 541.8], [10, 623.8, 506.1, 628.9, 505.6, 629.4, 510.9, 623.7, 511.4, 623.2, 506.2, 613.6, 507.1, 613.4, 504.6, 602.7, 505.6, 602.2, 500.5, 623.3, 498.9, 623.8, 506.1], [10, 407.7, 524, 407.7, 524.5, 401.9, 524.8, 401.9, 524.4, 395, 524.8, 394.8, 521.6, 394.2, 521.6, 393.7, 513.5, 400.7, 513.2, 400.6, 512.4, 406.2, 512, 406.2, 512.4, 415.3, 511.7, 415.6, 516.6, 414, 516.6, 414.1, 517.9, 418.6, 517.6, 419, 523.4, 407.7, 524], [10, 628.6, 494.9, 628.1, 487.1, 636.5, 486.6, 636.6, 488.4, 649.1, 487.6, 649.5, 493.6, 628.6, 494.9], [10, 387.5, 447, 396.6, 446.3, 396.6, 445.8, 403.3, 445.3, 403.4, 445.4, 408.8, 445.1, 409, 447.6, 410.6, 447.5, 411, 452.6, 409.6, 452.7, 409.9, 456.4, 404.4, 456.8, 404.6, 458.6, 396.1, 459.2, 396, 457.9, 388.3, 458.4, 387.5, 447], [10, 596.6, 423.6, 621.1, 421.2, 621.8, 428.4, 597.3, 430.8, 596.6, 423.6], [10, 405.9, 425.8, 405.9, 426.1, 409.7, 425.9, 410.6, 437.7, 406.6, 438, 406.7, 439.6, 398.9, 440.2, 398.7, 437.5, 385.5, 438.5, 384.6, 427.4, 405.9, 425.8], [10, 616.2, 402.8, 616.9, 410.9, 597.8, 412.6, 597.6, 409.5, 595.3, 409.7, 594.9, 404.7, 616.2, 402.8], [10, 910.6, 788.3, 897.7, 792.9, 890.1, 771.2, 903, 766.7, 910.6, 788.3], [10, 508.1, 400.6, 509, 410.7, 507.6, 410.8, 507.8, 412.2, 494, 413.4, 493.6, 409.7, 488.8, 410.2, 488.1, 402.5, 508.1, 400.6], [10, 489.4, 399.6, 488.9, 394.8, 486.6, 395, 486.1, 390, 488.5, 389.8, 488.4, 388.6, 493.5, 388.2, 493.6, 388.8, 498.3, 388.4, 498.2, 387.8, 505.5, 387.2, 505.9, 392.1, 508.5, 391.8, 508.9, 396.1, 506.4, 396.3, 506.5, 398, 489.4, 399.6], [10, 607.5, 366.4, 608, 374.5, 591.8, 375.5, 591.6, 371.9, 589.6, 372.1, 589.3, 367.5, 607.5, 366.4], [10, 399.7, 285.8, 400.4, 294.5, 399.4, 294.6, 399.8, 299.1, 374.9, 301.3, 373.8, 288, 399.7, 285.8], [10, 369.9, 259.9, 377.6, 259.3, 377.5, 258.8, 384.3, 258.3, 384.3, 258.7, 393.3, 258, 393.6, 262.5, 397.1, 262.2, 397.7, 269.8, 390.7, 270.4, 390.8, 271, 384.7, 271.4, 384.7, 271.1, 379, 271.5, 379.1, 272.8, 370.9, 273.5, 369.9, 259.9], [10, 390, 243.2, 390.2, 245.3, 392.2, 245.2, 392.3, 245.7, 394.2, 245.6, 394.8, 252.3, 391.1, 252.6, 391.3, 254.8, 386.8, 255.3, 386.8, 256.1, 377.8, 256.9, 377.7, 256, 372.7, 256.5, 372.2, 250.7, 370.9, 250.8, 370.4, 245.5, 372.3, 245.3, 372.3, 244.8, 390, 243.2], [10, 368.3, 242.8, 367.8, 235.8, 368.3, 235.8, 368, 232.8, 370.3, 232.6, 370.2, 231.6, 379.2, 230.9, 379.2, 230.3, 384, 229.9, 384, 230.5, 388.2, 230.1, 388.6, 234.9, 391.8, 234.6, 392.3, 240.8, 368.3, 242.8], [10, 433.6, 234.1, 432.8, 226.7, 435.2, 226.5, 435.1, 226, 449.3, 224.6, 449.8, 229.5, 448.8, 229.6, 449.1, 232.6, 433.6, 234.1], [10, 453.1, 213.2, 454, 222, 442.1, 223.2, 441.9, 220.5, 439.1, 220.8, 438.7, 216.2, 441.3, 215.9, 441.2, 214.3, 453.1, 213.2], [10, 389.3, 215.5, 390.2, 225.9, 386.8, 226.2, 386.9, 228.2, 378.8, 228.9, 378.6, 227.5, 366.8, 228.5, 365.9, 217.5, 389.3, 215.5], [10, 452.5, 205.4, 453.2, 212.6, 441.3, 214, 441.2, 213.5, 438.1, 213.9, 437.8, 212, 435.9, 212.2, 435.5, 208.8, 438.8, 208.4, 438.6, 206.9, 452.5, 205.4], [10, 382.5, 204, 382.6, 204.6, 383.9, 204.4, 384.7, 212.1, 368.6, 213.7, 368.3, 210.6, 365.8, 210.8, 365.3, 205.7, 382.5, 204], [10, 386.2, 188.2, 387.2, 199.7, 367.6, 201.4, 367.5, 200.6, 364.5, 200.9, 363.6, 191, 366.5, 190.8, 366.4, 189.9, 386.2, 188.2], [10, 383.7, 161.2, 384.8, 173.6, 371.6, 174.8, 371.5, 174.1, 366, 174.6, 365.8, 172.2, 362.8, 172.5, 361.9, 163.1, 383.7, 161.2], [10, 427.6, 159.2, 427.5, 158.4, 426, 158.6, 425.2, 151.2, 426.8, 151, 426.8, 150.4, 446.2, 148.3, 447.1, 157.2, 427.6, 159.2], [10, 445.4, 137.5, 446, 143.9, 443.5, 144.1, 443.7, 146.7, 429.2, 148, 428.9, 144.7, 423.3, 145.2, 422.8, 139.9, 428.4, 139.5, 428.3, 139, 445.4, 137.5], [10, 444.5, 126.7, 445.2, 135.4, 428.1, 137, 427.7, 132.1, 424.7, 132.4, 424.3, 128.6, 444.5, 126.7], [10, 489.7, 124.6, 490.5, 133.3, 464.1, 135.6, 463.4, 126.9, 489.7, 124.6], [10, 765.2, 638, 767.8, 649.6, 757, 652, 757.4, 653.6, 752.9, 654.7, 749.9, 641.4, 765.2, 638], [10, 753, 666.5, 744.2, 668.5, 738.3, 641.6, 747, 639.7, 753, 666.5], [10, 384.9, 136.3, 385.5, 143.5, 382.7, 143.8, 383.7, 154.2, 377.8, 154.8, 377.5, 150.9, 367.9, 151.8, 368.2, 155.7, 362.8, 156.2, 362.8, 155.4, 359.5, 155.7, 359.1, 150.9, 357.8, 151, 357.5, 147.7, 359.2, 147.6, 358.4, 138.7, 384.9, 136.3], [10, 486.5, 92.8, 487.4, 102.2, 461.1, 104.6, 460.7, 100.8, 460.5, 100.8, 460, 95.3, 486.5, 92.8], [10, 779.7, 790.9, 782.4, 803.1, 767.8, 806.4, 765, 794.2, 779.7, 790.9], [10, 356.3, 137.2, 355.9, 129.6, 357.4, 129.5, 357.1, 123.8, 362.5, 123.5, 362.5, 123.9, 374.4, 123.2, 375, 134, 368.1, 134.4, 368.2, 136.6, 356.3, 137.2], [10, 377.9, 104.1, 378.6, 110.3, 379.4, 110.3, 379.9, 115.2, 359.5, 117.2, 358.7, 111, 357.6, 111.1, 357.1, 106.5, 377.9, 104.1], [10, 471.1, 93.9, 470.8, 91, 462.9, 91.8, 462, 82.7, 478.1, 81.1, 478.2, 82, 480.6, 81.8, 480.6, 82.2, 486.8, 81.6, 487.8, 92.2, 471.1, 93.9], [10, 422.5, 69.2, 421.8, 59.4, 436.5, 58.3, 436.7, 61.3, 439, 61.1, 439.5, 67.9, 422.5, 69.2], [10, 482.6, 50.4, 483.1, 57.6, 482, 57.6, 482.3, 62.3, 477.8, 62.6, 477.8, 63.7, 468, 64.3, 468, 65.5, 460.6, 65.9, 460, 56.8, 461.8, 56.7, 461.6, 52.8, 471.2, 52.2, 471.1, 51.1, 482.6, 50.4], [10, 352.8, 62.3, 359.9, 62, 359.9, 61, 365.5, 60.8, 365.5, 61.1, 373.6, 60.8, 373.8, 65.5, 372.3, 65.6, 372.3, 66.8, 376.1, 66.7, 376.3, 73, 366.9, 73.3, 366.9, 74.5, 360.8, 74.7, 360.8, 74.4, 357, 74.5, 356.9, 72.6, 353.3, 72.7, 352.8, 62.3], [10, 437.6, 53, 435, 53.2, 435.1, 53.9, 430.4, 54.2, 430.4, 53.8, 423.8, 54.2, 423.4, 48.5, 426.5, 48.3, 426.2, 43.8, 429.5, 43.5, 429.5, 42.6, 434, 42.3, 434, 43.1, 437, 42.9, 437.6, 53], [10, 458.4, 36, 457.7, 27.9, 463.7, 27.4, 463.6, 25.5, 476.5, 24.5, 476.6, 26.2, 481.8, 25.8, 482.4, 33.3, 477.3, 33.7, 477.4, 34.5, 458.4, 36], [10, 459.6, 23.3, 459.5, 22.1, 457.1, 22.2, 456.6, 14.9, 458.8, 14.7, 458.7, 13.4, 474.9, 12.2, 475.1, 14.9, 479.3, 14.6, 479.8, 21.8, 459.6, 23.3], [10, 456.4, 11.5, 456.2, 9.6, 455.7, 9.7, 455.4, 6.2, 456.2, 6.1, 455.9, 2.4, 457.5, 2.2, 457.4, 1.5, 473.6, 0.2, 473.7, 2.1, 477.2, 1.8, 477.8, 9.7, 456.4, 11.5], [10, 368.5, 16.9, 369.4, 27.2, 350.9, 28.9, 350.6, 25.1, 348.1, 25.3, 347.6, 18.7, 368.5, 16.9], [10, 418, 23.5, 417.6, 14.7, 431.6, 13.8, 431.7, 16.7, 434.1, 16.6, 434.3, 22.1, 432.4, 22.2, 432.4, 22.9, 418, 23.5], [10, 368.4, 3.3, 369.2, 13.5, 360.4, 14.2, 360.4, 15.1, 356.1, 15.4, 356, 14.7, 350.5, 15.1, 350.3, 12.8, 347.3, 13.1, 346.9, 7.5, 349.7, 7.2, 349.5, 4.9, 368.4, 3.3], [10, 783, 734.6, 790.8, 732.9, 794.1, 748.2, 793.4, 748.4, 793.8, 750.3, 788.1, 751.5, 787.7, 749.8, 786.3, 750.1, 783, 734.6], [10, 784.8, 750.6, 776.4, 752.4, 773, 736.6, 781.4, 734.7, 784.8, 750.6], [10, 766.5, 688, 766, 686, 773.5, 684.4, 773.9, 686.4, 774.3, 686.3, 776.8, 698, 780.3, 697.2, 783.4, 711.2, 779.9, 712, 780.1, 713, 771.7, 714.9, 766, 688.2, 766.5, 688], [10, 758.6, 737.4, 770.2, 734.7, 772.3, 744, 767.9, 745, 768.9, 749.4, 761.7, 751, 758.6, 737.4], [10, 766.7, 715.8, 758.4, 717.5, 756.7, 709.1, 753.4, 709.8, 751.2, 698.7, 751.9, 698.6, 750, 689.2, 760.5, 687.1, 762.3, 695.9, 762.7, 695.8, 766.7, 715.8], [10, 752.7, 736.8, 753.1, 738.7, 756.9, 737.9, 761, 758, 751.9, 759.8, 747.5, 737.8, 752.7, 736.8], [10, 628, 418.4, 633.9, 417.1, 636.2, 426.9, 634.6, 427.2, 636.6, 436.3, 632.2, 437.2, 628, 418.4], [10, 648.9, 516.4, 657.8, 515.6, 658.3, 521.5, 659.2, 521.5, 659.5, 524.7, 658.8, 524.8, 659.2, 529.7, 655.6, 530, 655.8, 532, 650.4, 532.5, 648.9, 516.4], [10, 629, 430, 630.2, 438.8, 625.2, 439.5, 625.2, 439, 619.1, 439.8, 618.5, 435.5, 618.2, 435.5, 617.7, 431.5, 629, 430], [10, 679.3, 768.7, 671.2, 769.2, 670, 751.2, 674.2, 750.9, 674.1, 748.4, 677.9, 748.1, 679.3, 768.7], [10, 663.7, 705.2, 665.4, 725.1, 657.4, 725.8, 655.8, 705.9, 663.7, 705.2], [10, 630.8, 533.8, 626.8, 534.1, 626.9, 535.1, 621.8, 535.4, 621.8, 534.7, 618.6, 534.9, 618.1, 528.4, 621.2, 528.2, 620.9, 523.2, 619.1, 523.3, 618.8, 518.3, 620.3, 518.2, 620.2, 516.5, 629.7, 515.9, 630.8, 533.8], [10, 659.6, 749.6, 661.3, 770.1, 653.1, 770.8, 651.4, 750.3, 659.6, 749.6], [10, 612.6, 535.3, 602.6, 536.2, 601.3, 521.4, 602.9, 521.3, 602.5, 516.7, 607.3, 516.3, 607.6, 519, 611.1, 518.7, 612.6, 535.3], [10, 599, 472.1, 600.7, 472, 600.3, 467, 598.6, 467.1, 598.1, 461.4, 604.7, 460.9, 605.5, 470.5, 604.1, 470.6, 604.3, 473, 605.7, 472.9, 606.5, 482.6, 599.9, 483.2, 599, 472.1], [10, 584.2, 476.3, 580.8, 476.5, 580.9, 477.8, 576.9, 478.1, 576.8, 476.9, 573, 477.1, 572.6, 469.3, 573.5, 469.2, 573.2, 462.6, 576.8, 462.4, 576.8, 461.7, 581.9, 461.4, 582.3, 468.2, 583.7, 468.2, 584.2, 476.3], [10, 532.7, 89.6, 532.9, 91.7, 526, 92.4, 525.8, 90.2, 521.4, 90.7, 520.4, 81, 527.5, 80.3, 527.6, 81.1, 534.1, 80.4, 534, 79.5, 537, 79.2, 537.1, 80.1, 545.6, 79.2, 546.1, 84.3, 543.7, 84.6, 544.1, 88.4, 532.7, 89.6], [10, 598.4, 678.9, 587.7, 679.7, 586.4, 661.9, 590.9, 661.6, 590.8, 659.2, 596.9, 658.7, 598.4, 678.9], [10, 582.3, 758.6, 583.5, 758.4, 583.4, 758, 588.4, 757.5, 588.6, 758.7, 589.5, 758.6, 591, 774.1, 583.9, 774.8, 582.3, 758.6], [10, 562, 465.5, 565.6, 465.2, 565.4, 462.8, 570.2, 462.4, 570.7, 469.2, 572, 469.1, 572.5, 477, 568.7, 477.3, 568.8, 478.2, 565.9, 478.4, 565.8, 477.6, 562.9, 477.8, 562, 465.5], [10, 577.5, 661, 585.4, 660.4, 586.6, 675.8, 585.3, 675.9, 585.6, 680.3, 579.1, 680.8, 577.5, 661], [10, 548.6, 466.8, 552, 466.5, 551.8, 464.2, 556.7, 463.8, 557.2, 470.6, 558.2, 470.5, 559, 480.6, 549.8, 481.4, 548.6, 466.8], [10, 590.3, 738.7, 582.8, 739.3, 581.2, 720.2, 581.7, 720.1, 581.4, 716.7, 584.1, 716.4, 584.1, 715.7, 588.2, 715.4, 590.3, 738.7], [10, 574.8, 779.2, 568.3, 779.7, 566.8, 762.1, 573.3, 761.5, 574.8, 779.2], [10, 562.6, 665.1, 573.6, 664.4, 573.9, 668.7, 572, 668.8, 572.5, 676.7, 563.3, 677.3, 562.6, 665.1], [10, 546.9, 337.9, 543.1, 338.2, 543.3, 341.1, 537.6, 341.6, 536.7, 332.2, 536.1, 332.3, 535.8, 328.3, 536.2, 328.3, 535.8, 323.5, 535.2, 323.5, 534.7, 318.4, 545.1, 317.5, 546.9, 337.9], [10, 549.1, 525.3, 550.6, 525.2, 551.7, 539.1, 550.2, 539.3, 550.4, 542.1, 542.4, 542.7, 541.8, 535.6, 541.1, 535.7, 540.6, 529.7, 541.2, 529.7, 540.2, 517, 535.1, 517.4, 534.1, 505.6, 540.7, 505.1, 541.1, 510.2, 543.9, 510, 543.4, 503.5, 547.3, 503.2, 549.1, 525.3], [10, 566.3, 789.8, 558.4, 790.5, 557.8, 783.3, 557.4, 783.3, 557, 778.9, 557.4, 778.9, 556, 763, 563.9, 762.3, 566.3, 789.8], [10, 578.2, 739.8, 569.3, 740.6, 567, 715, 567.7, 714.9, 567.4, 712.2, 571.3, 711.8, 570.9, 707.2, 577.8, 706.5, 578.2, 710.5, 575.6, 710.7, 578.2, 739.8], [10, 522, 319.4, 531.3, 318.5, 533.1, 342.1, 523.9, 342.8, 522, 319.4], [10, 495.1, -22, 497.3, 3.9, 488.2, 4.7, 486, -21.3, 495.1, -22], [10, 533.6, 384.5, 523.9, 385.4, 522.1, 366.8, 531.9, 365.9, 533.6, 384.5], [10, 505.5, 82.4, 513, 81.8, 514.5, 99.8, 511.7, 100, 511.9, 103.2, 507.3, 103.6, 505.5, 82.4], [10, 549.1, 670.9, 548.5, 671, 548.2, 666.2, 558.4, 665.5, 558.7, 670.1, 557.8, 670.2, 558.7, 683.1, 550.1, 683.9, 549.1, 670.9], [10, 556.4, 788.4, 547.3, 789.1, 545.4, 765, 549.2, 764.8, 549, 762.1, 554.4, 761.7, 556.4, 788.4], [10, 509.2, 325, 513.7, 324.6, 513.2, 319.4, 511.3, 319.6, 511.1, 317.1, 513, 317, 512.8, 315.4, 518.1, 314.9, 519.1, 325.2, 518.4, 325.3, 520.1, 344.2, 517.3, 344.4, 517.4, 345.6, 511.1, 346.2, 509.2, 325], [10, 490.5, 31, 498.2, 30.5, 500.2, 59.4, 498, 59.5, 498.2, 62, 492.6, 62.4, 490.5, 31], [10, 553.5, 723.6, 563.6, 722.9, 564.5, 736.6, 561.8, 736.8, 561.9, 738.3, 559.5, 738.5, 559.5, 737.3, 554.4, 737.6, 553.5, 723.6], [10, 531.5, 772.2, 533.7, 772, 533.4, 766.7, 534, 766.6, 533.8, 764.2, 540.1, 763.8, 540.2, 765.8, 542.7, 765.7, 542.9, 769, 543.6, 769, 544, 775.1, 543.5, 775.2, 543.9, 781.6, 540.2, 781.8, 540.3, 783.6, 536.1, 783.8, 536.5, 789.3, 538.8, 789.1, 539.2, 793, 532.9, 793.5, 531.5, 772.2], [10, 509.7, 368.1, 518.4, 367.4, 518.5, 369, 519.5, 369, 521.2, 391, 511.6, 391.7, 509.7, 368.1], [10, 494.4, 319.2, 503.5, 318.4, 506, 344.8, 505.6, 344.5, 505.8, 347, 502.7, 347.3, 502.5, 345.1, 500, 345.4, 500.2, 347.5, 497.3, 347.8, 497.1, 345.7, 496.9, 345.7, 494.4, 319.2], [10, 551.4, 639.4, 541.8, 640, 540.1, 614.2, 541.4, 614.1, 541.1, 609.3, 549.3, 608.7, 551.4, 639.4], [10, 548, 817.3, 553.3, 816.9, 552.9, 812.1, 559, 811.7, 559.3, 816.7, 553.4, 817.2, 553.5, 819.9, 556.1, 819.7, 558.6, 821.4, 559.5, 837.5, 558, 837.6, 558.4, 843.6, 550, 844.1, 548, 817.3], [10, 525.8, 583.5, 525.4, 583.5, 526, 590.4, 517.4, 591.1, 516.8, 584.4, 516.1, 584.5, 515.9, 581.7, 515.5, 581.7, 515.1, 577, 515.5, 577, 514.6, 565.7, 524.3, 564.9, 525.8, 583.5], [10, 545.6, 681.3, 543.8, 681.4, 544.1, 685.3, 537.7, 685.8, 537.5, 683.5, 536.1, 683.6, 534.7, 666.4, 537, 666.2, 536.8, 663.6, 544.1, 663, 545.6, 681.3], [10, 523.5, 544.8, 517.5, 545.3, 517.3, 542.7, 514.1, 542.9, 513.9, 539.9, 513.4, 540, 513, 534.3, 513.4, 534.2, 512.9, 527.9, 517, 527.5, 516.9, 526.2, 522, 525.8, 523.5, 544.8], [10, 530.2, 619.2, 539, 618.5, 541, 643.1, 532.2, 643.9, 530.2, 619.2], [10, 501.5, 422.3, 510.5, 421.8, 510.5, 422.4, 511.4, 422.4, 511.6, 426.1, 512.4, 426.1, 513.3, 442.2, 509.5, 442.4, 509.7, 445.6, 502.9, 446.1, 501.5, 422.3], [10, 462, 141.6, 469.6, 140.9, 469.3, 136.5, 471.9, 136.3, 472.4, 142, 470.4, 142.1, 472.4, 164.8, 464.1, 165.6, 462, 141.6], [10, 533.2, 682.3, 523.7, 683.2, 522.1, 664.7, 531.6, 663.9, 533.2, 682.3], [10, 530.2, 642, 520.6, 642.6, 520.2, 635.4, 519.4, 635.5, 519.2, 631.3, 519.7, 631.3, 519.2, 624.4, 528.4, 623.8, 528.8, 630.8, 529.6, 630.8, 530.2, 642], [10, 474.6, 282.2, 484, 281.4, 485, 293.1, 486.6, 292.9, 487.2, 300.7, 484, 301, 484.3, 305.1, 476.6, 305.7, 474.6, 282.2], [10, 520.5, 683.6, 515.8, 684, 516, 686, 511.7, 686.3, 511.5, 684.3, 510.9, 684.3, 509.5, 666.1, 519, 665.3, 520.5, 683.6], [10, 489.4, 343.1, 483.3, 343.7, 483.1, 340.7, 480.4, 341, 478.9, 324.2, 487.7, 323.4, 489.4, 343.1], [10, 488.5, 425.6, 498.2, 424.9, 499.6, 443.3, 496.5, 443.5, 496.7, 446.5, 490.2, 447, 488.5, 425.6], [10, 517, 643.1, 507.4, 643.9, 506.9, 637.6, 506.3, 637.6, 505.9, 632.4, 506.2, 632.4, 505.6, 625.4, 515.4, 624.6, 517, 643.1], [10, 523.4, 821.5, 530.9, 821.1, 531.8, 835.7, 533.1, 835.6, 533.6, 844, 525, 844.8, 523.4, 821.5], [10, 520, 747.3, 519.8, 745.8, 518.7, 745.9, 518.1, 737.8, 534.9, 736.5, 534.7, 734.3, 540.6, 733.9, 540.6, 733.6, 552.3, 732.7, 552.9, 740.9, 547.3, 741.4, 547.5, 743, 542.1, 743.5, 542.2, 745.5, 520, 747.3], [10, 492.7, 766, 497.9, 765.7, 498, 766.8, 502.8, 766.6, 503.6, 781.3, 500, 781.5, 500.1, 784.3, 493.7, 784.7, 492.7, 766], [10, 456.7, 395.9, 461.2, 395.5, 461, 393.5, 465.1, 393.1, 465.3, 395.2, 470.2, 394.8, 471.5, 408.5, 468, 408.8, 468.1, 410.4, 458.1, 411.3, 456.7, 395.9], [10, 461.6, 432, 471.7, 431.2, 472.3, 440.7, 473.2, 440.7, 473.4, 443.6, 474.2, 443.5, 474.6, 449.4, 471.4, 449.6, 471.5, 452.2, 466.1, 452.6, 466, 450.2, 462.5, 450.4, 462.2, 444.7, 462.6, 444.7, 461.6, 432], [10, 462.4, 304.7, 456.4, 305.2, 456.3, 303.5, 455.1, 303.6, 453.4, 284.1, 460.5, 283.5, 462.4, 304.7], [10, 473.1, 698.3, 472.3, 689, 475.8, 688.7, 476.4, 695.5, 479.6, 695.2, 479, 690.8, 486.7, 690, 486.7, 690.7, 487.8, 690.6, 487.6, 688.6, 482.3, 689.1, 481.5, 679.4, 484.8, 679.1, 484.8, 678.2, 485.3, 678.2, 484.5, 670, 488.6, 669.6, 488.6, 668.8, 494.6, 668.3, 495.3, 676.2, 496, 676.1, 496.6, 682.2, 495.8, 682.2, 496.4, 687.9, 490.2, 688.4, 490.3, 690.3, 492.2, 690.1, 492.6, 696.2, 473.1, 698.3], [10, 479.7, 621.5, 481.1, 621.4, 481.1, 620.8, 490.8, 620, 491.5, 628.9, 492.2, 628.9, 492.7, 635.3, 492.1, 635.3, 492.9, 645.4, 483.3, 646.1, 482.7, 639.1, 482.1, 639.1, 481.6, 633, 480.6, 633.1, 479.7, 621.5], [10, 476.4, 769, 485.9, 768.2, 486.3, 775.4, 487, 775.4, 488, 793.3, 477.9, 793.9, 476.4, 769], [10, 442.1, 284.9, 447.7, 284.4, 447.8, 286.5, 450.3, 286.3, 452.3, 310.3, 454.2, 310.1, 454.7, 316.5, 450.7, 316.8, 450.3, 312.7, 447.9, 312.9, 447.7, 310.5, 444.3, 310.8, 442.1, 284.9], [10, 435.2, 185.5, 443.9, 184.8, 444.6, 193.9, 445, 193.9, 445.4, 199.6, 451.4, 199.2, 451.8, 204.6, 445.7, 205, 445.4, 201.3, 444, 201.4, 444.2, 206.1, 439.7, 206.6, 439.6, 206.1, 434.8, 206.6, 434.4, 201.4, 436.4, 201.3, 435.2, 185.5], [10, 428.3, 236.6, 440.5, 235.5, 440.8, 239.8, 443.3, 239.6, 443.7, 244.2, 444.1, 244.1, 444.7, 251.1, 444.3, 251.1, 444.7, 255.6, 442.2, 255.8, 442.9, 264.1, 430.7, 265.1, 428.3, 236.6], [10, 472.7, 625.2, 472.8, 626.5, 478.7, 626, 480.4, 643.4, 477.1, 643.7, 477.4, 646.3, 471.1, 646.9, 469.2, 625.5, 472.7, 625.2], [10, 456.9, 404.6, 457.2, 404.5, 457.8, 409.7, 457.2, 409.8, 458, 416.9, 455.6, 417.2, 455.8, 419.7, 450.3, 420.3, 450, 417.8, 448, 418, 447.3, 409.2, 446.6, 409.2, 446.1, 404, 446.9, 403.9, 446.4, 399.4, 449.4, 399, 449.1, 396.3, 455.9, 395.6, 456.9, 404.6], [10, 425.7, 188.1, 433.2, 187.5, 434.3, 201.3, 433.2, 201.4, 433.6, 206.7, 429, 207, 428.7, 203, 426.9, 203.2, 425.7, 188.1], [10, 439.5, 300, 439.1, 300, 439.2, 301.9, 442.8, 301.6, 443.3, 308.3, 439.4, 308.6, 438.9, 302.2, 432.8, 302.7, 432.6, 300.5, 430.4, 300.7, 429.8, 294.2, 428.9, 294.3, 428.6, 290.7, 429.4, 290.7, 429.2, 288, 432.8, 287.7, 432.6, 285.9, 438.2, 285.4, 439.5, 300], [10, 472.9, 592.2, 472, 592.3, 472.2, 594.7, 463.2, 595.4, 463, 593.3, 462.5, 593.3, 462.2, 589, 461.6, 589.1, 460.9, 580.6, 461.3, 580.6, 460.6, 572.4, 467.5, 571.8, 467.7, 574.4, 471.4, 574.1, 472.9, 592.2], [10, 491.7, 848.2, 476.3, 849.5, 474.5, 824.8, 480.8, 824.3, 480.3, 819, 489.4, 818.1, 491.7, 848.2], [10, 473.4, 728, 483.1, 727.1, 484, 736.8, 486.3, 736.6, 486.7, 740.1, 484, 740.4, 484.6, 747.3, 475, 748, 473.4, 728], [10, 439.4, 328.4, 444.1, 328, 443.6, 321.7, 450, 321.3, 450.6, 329.3, 449.4, 329.4, 449.6, 332.9, 450.6, 332.8, 450.8, 336.1, 450, 336.2, 451.1, 348.8, 443.9, 349.3, 443.8, 347.2, 440.9, 347.4, 439.4, 328.4], [10, 451.3, 522, 460.8, 521.1, 461.8, 531.9, 463.1, 531.8, 463.6, 537.7, 462.3, 537.8, 463.3, 548.5, 453.9, 549.4, 452.8, 538.6, 451.7, 538.7, 451.1, 532.9, 452.3, 532.8, 451.3, 522], [10, 454.8, 621.4, 460.5, 621, 460.9, 625.1, 464, 624.8, 464.2, 627.2, 464.8, 627.2, 465.5, 635.9, 466.5, 635.8, 467, 643, 466.3, 643, 466.7, 647.4, 457.1, 648.2, 454.8, 621.4], [10, 474.5, 791, 465.6, 791.7, 465.4, 788.8, 462.4, 789, 462, 784.2, 464.9, 783.9, 463.9, 771.9, 466.5, 771.6, 466.4, 770.3, 472.7, 769.8, 474.5, 791], [10, 447.2, 575.2, 451.4, 574.8, 451.2, 572.9, 456.9, 572.4, 457.2, 575.8, 458.2, 575.7, 458.8, 582.3, 458, 582.3, 458.8, 591.8, 458.6, 591.8, 458.8, 594.4, 455.1, 594.7, 455.1, 595.4, 452.6, 595.6, 452.3, 592.8, 448.8, 593.1, 447.2, 575.2], [10, 442.5, 406.6, 443, 406.6, 443.4, 411, 442.9, 411, 443.3, 418.8, 439.4, 419, 439.2, 417.1, 433.5, 417.6, 433, 412.3, 432.6, 412.3, 432.1, 407.5, 432.5, 407.5, 431.9, 400.3, 436, 399.9, 435.8, 397.5, 441.6, 396.9, 442.5, 406.6], [10, 439.4, 475.7, 448.5, 475, 450, 494, 441, 494.8, 439.4, 475.7], [10, 418.3, 307, 416.7, 289.1, 421.3, 288.6, 421.1, 286.1, 426.8, 285.6, 428.7, 306.1, 418.3, 307], [10, 473.5, 746.2, 465.3, 746.8, 463.1, 718.5, 471.4, 717.8, 473.5, 746.2], [10, 436.6, 349.2, 436.7, 351.8, 427.8, 352.4, 427.7, 349.8, 426.9, 349.9, 426.8, 347.4, 426.2, 347.4, 425.6, 338.5, 426, 338.5, 425.6, 332.9, 436.1, 332.2, 437.2, 349.2, 436.6, 349.2], [10, 445.5, 449.8, 442.8, 450, 443, 453, 436.3, 453.6, 436, 450.6, 433.4, 450.8, 432.1, 435.4, 435.5, 435.1, 435.3, 432.8, 440.5, 432.4, 440.7, 434.6, 444.2, 434.3, 445.5, 449.8], [10, 415.2, 65.9, 408.3, 66.6, 408, 63.1, 404.2, 63.5, 403.4, 54.6, 407.1, 54.2, 406.9, 51.5, 413.9, 50.9, 415.2, 65.9], [10, 458.4, 672, 461.7, 671.7, 461.5, 669.9, 465.5, 669.6, 465.7, 671.9, 468.1, 671.7, 469.7, 689.6, 465.5, 690, 465.6, 690.9, 460.1, 691.4, 458.4, 672], [10, 454.9, 727.6, 460.7, 727.2, 460.9, 730.1, 463.6, 729.9, 465, 748.5, 461.5, 748.8, 461.6, 749.5, 456.5, 749.8, 454.9, 727.6], [10, 424.1, 351.4, 413.5, 352.1, 412.8, 341.5, 413.9, 341.4, 413.3, 333.3, 422.3, 332.7, 422.5, 336.4, 423, 336.4, 424.1, 351.4], [10, 420.8, 261.5, 419.2, 261.7, 419.4, 264.5, 412.4, 265.1, 412.1, 261.5, 408.3, 261.8, 407.6, 254, 404.4, 254.3, 403.5, 244, 419.1, 242.7, 420.8, 261.5], [10, 399.7, 67.7, 394.6, 68.1, 394.8, 71, 389.6, 71.4, 389, 63, 387.9, 63.1, 387.6, 59.3, 388.6, 59.2, 387.6, 47.9, 398.2, 47, 399.7, 67.7], [10, 410.3, 169.2, 407, 169.4, 407, 169, 403.9, 169.2, 401.8, 140.9, 408.2, 140.4, 410.3, 169.2], [10, 383.5, -9.9, 394.8, -10.7, 395.2, -5.8, 396.4, -5.9, 397.3, 7, 384.8, 7.9, 383.5, -9.9], [10, 455.1, 692.3, 444, 693.2, 442.6, 674.8, 445.6, 674.6, 445.4, 672, 453.5, 671.4, 455.1, 692.3], [10, 455.6, 850.8, 452.5, 817.3, 461.7, 816.5, 464.8, 849.9, 455.6, 850.8], [10, 455.3, 749.7, 446.8, 750.4, 445.3, 731.6, 447.8, 731.4, 447.6, 728.3, 453.3, 727.8, 455.3, 749.7], [10, 458.6, 791.8, 451, 792.4, 449.5, 774.2, 450.1, 774.2, 450, 773.4, 452.2, 773.2, 452.1, 771.7, 456.9, 771.3, 458.6, 791.8], [10, 441.3, 650.4, 441, 642.8, 440.1, 642.9, 439.8, 636.3, 440, 636.3, 439.7, 628.7, 450.8, 628.1, 450.8, 629.1, 453.1, 629, 453.5, 635.7, 453.1, 635.7, 453.3, 641.2, 454.1, 641.2, 454.3, 645.9, 452.5, 646, 452.6, 650, 441.3, 650.4], [10, 432, 575.5, 436.1, 575.1, 436, 573.4, 441.7, 573, 442.2, 579.2, 443, 579.1, 443.5, 585.6, 442.8, 585.7, 443.3, 592.2, 433.3, 592.9, 432, 575.5], [10, 434.3, 533, 436.6, 532.8, 436.4, 530.4, 445.1, 529.7, 445.7, 536.8, 444.2, 536.9, 445.2, 550.2, 439.6, 550.7, 439.4, 548.7, 435.6, 549, 434.3, 533], [10, 378.3, 101.3, 370.9, 101.9, 371, 102.8, 364.3, 103.2, 364.2, 102.7, 359, 103, 358.9, 102.3, 357.1, 102.4, 356.9, 99.5, 356.2, 99.6, 355.7, 92.4, 363.9, 91.9, 363.8, 91.2, 368.8, 90.9, 368.8, 91.2, 377.5, 90.6, 378.3, 101.3], [10, 400.6, 584, 399.7, 573.3, 413.7, 572.1, 413.8, 572.6, 417.7, 572.3, 417.8, 573.1, 421.3, 572.8, 422.1, 583.4, 417.5, 583.7, 417.4, 582.6, 400.6, 584], [10, 498.2, 528.9, 504.1, 528.4, 504.2, 530.2, 507.9, 529.9, 508.8, 542, 507.2, 542.1, 507.3, 543.5, 505.3, 543.7, 505.4, 544.9, 499.5, 545.3, 498.2, 528.9], [10, 448.6, 435.7, 449, 435.7, 448.9, 434.7, 450.9, 434.5, 451, 435.5, 457.2, 434.9, 458.7, 450.6, 454.8, 450.9, 454.9, 452, 450.1, 452.4, 448.6, 435.7], [10, 548.7, 56.3, 542.7, 56.7, 542.4, 53.7, 539.3, 53.9, 538, 37.4, 538.7, 37.3, 538.6, 36.3, 541.7, 36, 541.8, 37.1, 547.1, 36.7, 548.7, 56.3], [10, 838.1, 686.2, 835.8, 687.2, 834.1, 683.2, 836.2, 682.3, 835, 679.5, 847.2, 674.1, 848.4, 676.7, 851.1, 675.6, 853.1, 680.1, 838.2, 686.6, 838.1, 686.2], [3, 542, 411.3, 542.3, 416.7, 536.4, 417, 536.3, 414.5, 529.4, 414.9, 529.5, 417.6, 523.3, 418, 523, 412.9, 529.8, 412.5, 529.8, 411.9, 542, 411.3], [10, 529.5, 311.8, 532.6, 311.6, 532.5, 310.5, 537.2, 310.2, 537.2, 310.6, 539, 310.5, 539.2, 315.4, 534.5, 315.6, 534.6, 317.1, 529.8, 317.3, 529.5, 311.8], [10, 452.5, 474, 458.9, 473.5, 459.1, 476.1, 462.2, 475.8, 462.8, 483.3, 463.8, 483.2, 464.2, 489, 463.4, 489.1, 463.8, 494.6, 454.2, 495.4, 452.5, 474], [10, 518.3, 419.8, 518.1, 417.7, 521.4, 417.4, 521.7, 419.7, 524.8, 419.4, 526.9, 443.8, 526.7, 443.9, 526.9, 446.6, 518.2, 447.3, 515.8, 420, 518.3, 419.8], [10, 401.5, 605.4, 400.7, 594.7, 408.8, 594.1, 408.7, 593, 416.7, 592.4, 416.7, 593.2, 425.7, 592.5, 426.4, 601.6, 422.6, 601.9, 422.8, 603.8, 401.5, 605.4], [10, 608, 767.3, 604.1, 767.6, 603.9, 766.3, 596, 767, 595.2, 757.2, 598.4, 756.9, 598.3, 755.7, 602.9, 755.3, 603, 756.4, 607, 756.1, 608, 767.3], [10, 885.3, 802.9, 868.2, 808.8, 867.1, 805.6, 868.7, 805, 861.4, 784.3, 860.3, 784.7, 859.6, 782.6, 860.6, 782.3, 859.6, 779.4, 875.2, 773.9, 885.3, 802.9], [10, 532.6, 824.2, 533.3, 824.1, 532.8, 817.9, 540.5, 817.2, 541.1, 823.7, 541.5, 823.6, 542, 830.5, 542.3, 830.5, 543.3, 843.4, 534.2, 844.1, 532.6, 824.2], [10, 499.8, 296.7, 499.2, 296.8, 499.4, 299.1, 499, 299.2, 499.4, 303.4, 493.6, 304, 493, 297.3, 490.2, 297.6, 488.5, 280.6, 498.1, 279.7, 499.8, 296.7], [10, 867.7, 704.8, 867.9, 705.3, 870.4, 704.1, 873.4, 710.6, 870.9, 711.7, 871, 711.9, 847.7, 722.5, 847.6, 722.1, 845.7, 723, 842.6, 716.2, 867.7, 704.8], [10, 374, 46.5, 374.6, 56.2, 365.8, 56.7, 365.8, 56.4, 364.5, 56.5, 364.5, 57.6, 358.9, 57.9, 358.8, 57.1, 354.2, 57.4, 353.6, 47.7, 374, 46.5], [10, 583.7, 303.3, 589.3, 302.8, 589.5, 305.5, 592.8, 305.2, 593.3, 310.5, 591, 310.7, 591.1, 311.9, 589.3, 312.1, 589.1, 310.5, 584.4, 310.9, 583.7, 303.3], [10, 585.7, 817, 594.2, 816.5, 594, 812.8, 606.3, 812, 607.6, 832.3, 609.5, 832.2, 609.9, 839.3, 596, 840.2, 595.9, 838.7, 587.1, 839.3, 585.7, 817], [10, 659.3, 830.4, 658.3, 819.2, 652.9, 819.6, 652, 808.8, 653.9, 806.9, 677.1, 805, 677.6, 811.9, 688.5, 811, 688.9, 816.6, 683.3, 817, 684.2, 828.4, 659.3, 830.4], [10, 404.8, 115, 404.2, 115, 404.4, 118.4, 394.8, 119.1, 394.6, 115.8, 393.7, 115.8, 393, 107.1, 392.7, 107.2, 391.5, 91.1, 398, 90.6, 398.1, 92.6, 403.1, 92.2, 404.8, 115], [10, 896, 647, 900.1, 656.1, 893.5, 659.1, 894, 660.1, 885.8, 663.8, 885.4, 662.8, 881, 664.8, 879.6, 661.8, 878.8, 662.2, 876.4, 656.8, 877.2, 656.4, 876.9, 655.7, 896, 647], [10, 530.8, 788.3, 520.6, 789.1, 519.9, 779.9, 519.3, 780, 518.8, 773.6, 519.3, 773.5, 518.8, 765.9, 524.8, 765.5, 524.9, 767.8, 528.3, 767.6, 529.1, 777.9, 530, 777.9, 530.8, 788.3], [10, 530.6, 13.6, 530.7, 14.4, 537.7, 13.9, 538.5, 23.9, 531.5, 24.5, 531.5, 25.3, 511.9, 26.9, 511.8, 26.1, 508.4, 26.4, 507.6, 16.5, 510.9, 16.2, 510.8, 15.1, 530.6, 13.6], [10, 624.7, 480.4, 625.4, 480.4, 625.6, 483.3, 621, 483.6, 620.9, 482.8, 619.1, 483, 618.7, 478.1, 618.5, 478.1, 617.1, 457.4, 621, 457.1, 621, 457.6, 623, 457.5, 624.7, 480.4], [10, 579.4, 227.8, 578.9, 224.3, 577.6, 224.5, 576.9, 218.9, 587.1, 217.6, 587.2, 218.5, 589.9, 218.1, 590.1, 219.8, 591.4, 219.6, 591.7, 222.6, 591.4, 222.6, 591.8, 226.3, 579.4, 227.8], [10, 542.1, 418, 544.9, 417.7, 544.8, 416.1, 547.7, 415.8, 547.8, 417.4, 551, 417.1, 553.2, 441.4, 552.4, 441.4, 552.6, 443.3, 550.1, 443.6, 550.2, 444.3, 544.6, 444.8, 542.1, 418], [10, 425.1, 93.9, 428.2, 93.7, 427.7, 87.7, 438.6, 86.9, 438.9, 90.7, 441.9, 90.5, 442.7, 100.7, 439.8, 100.9, 440, 102.7, 430.4, 103.4, 430.6, 106.1, 426, 106.4, 425.1, 93.9], [10, 584.8, 497.5, 585.5, 506.2, 558.4, 508.4, 558.3, 507.9, 557.4, 508, 557.3, 506.7, 555.7, 506.9, 555.3, 501.5, 556.8, 501.4, 556.7, 500.3, 557.6, 500.2, 557.6, 499.7, 584.8, 497.5], [10, 510.5, 14.6, 510.4, 13.6, 506.7, 13.9, 505.9, 4.2, 509.7, 3.8, 509.6, 2.6, 529.2, 1, 529.3, 2, 536.5, 1.4, 537.3, 11.4, 530.4, 12, 530.5, 13, 510.5, 14.6], [10, 859.1, 678.1, 861.3, 682.8, 858.7, 684, 859.9, 686.6, 858.1, 687.4, 858.6, 688.3, 838.2, 697.6, 837.2, 695.5, 836.4, 695.9, 834.5, 691.7, 835.3, 691.4, 834.4, 689.4, 859.1, 678.1], [10, 617.5, 483.1, 609.8, 483.6, 609.7, 481.2, 607.7, 481.3, 607.5, 477.7, 609, 477.6, 608.8, 474.1, 607.3, 474.2, 607.1, 471, 608.2, 470.9, 607.4, 458.4, 615.9, 457.9, 617.5, 483.1], [10, 430.2, 109.4, 440.5, 108.4, 440.8, 112.2, 443.6, 112, 444.5, 122.1, 441.8, 122.3, 441.9, 124.1, 433.1, 124.9, 433.3, 126.2, 427.6, 126.7, 427.4, 124.7, 431.6, 124.3, 430.2, 109.4], [10, 394, 492.5, 393.5, 486.6, 391.4, 486.8, 390.5, 476.4, 392.7, 476.3, 392.6, 475.4, 404.8, 474.4, 404.9, 475.6, 409.6, 475.2, 410.6, 486.7, 409.5, 486.8, 409.8, 491.2, 394, 492.5], [10, 848.2, 733, 847, 730.3, 845.6, 731, 844.6, 728.8, 846.2, 728.1, 844.7, 724.9, 869.8, 713.5, 870.1, 714.1, 873.3, 712.6, 876.4, 719.4, 873.1, 720.9, 873.3, 721.5, 848.2, 733], [10, 487.4, 589.5, 486.4, 589.6, 486.9, 594.6, 478.4, 595.4, 478, 590.5, 477.4, 590.6, 476.2, 577.3, 475.7, 577.4, 475.2, 571.3, 486.2, 570.3, 486.8, 576.2, 486.2, 576.3, 487.4, 589.5], [10, 415.8, -13.6, 430.3, -15, 430.8, -10.2, 428.2, -9.9, 428.8, -3.4, 431.4, -3.6, 432.1, 6.2, 425, 6.8, 425.6, 13.5, 417.4, 14.3, 416.7, 7.5, 417.8, 7.4, 415.8, -13.6], [10, 571.5, 397, 571.6, 397.5, 573.7, 397.3, 574.4, 405.1, 572.5, 405.2, 572.5, 405.9, 568.8, 406.2, 569, 408.5, 562.8, 409, 562.7, 407.1, 546.9, 408.5, 546, 399.2, 571.5, 397], [10, 393.1, 336.2, 388.6, 336.6, 388.7, 337.3, 380.4, 338.1, 380, 333.2, 379, 333.3, 378.6, 329.3, 380.3, 329.1, 380.2, 328.2, 387.4, 327.6, 387.5, 328.4, 392.5, 327.9, 393.1, 336.2], [10, 592.7, 269.5, 602.1, 268.7, 603.3, 283, 604.3, 282.9, 604.6, 286.8, 603.8, 286.9, 604.6, 296.6, 601.3, 296.8, 601.4, 297.4, 598.4, 297.7, 598.3, 297.1, 595.1, 297.3, 592.7, 269.5], [10, 451.4, 331.1, 454.9, 330.8, 454.9, 330.2, 459.4, 329.9, 459.8, 336.8, 464.2, 336.5, 464.9, 345.8, 462.1, 346, 462.3, 348.3, 455.5, 348.8, 455.3, 346.8, 452.5, 347, 451.4, 331.1], [10, 583.4, 486.3, 584.2, 494.9, 557.4, 497.2, 557.3, 496.4, 556, 496.5, 555.9, 495.3, 554.6, 495.4, 554.2, 490.5, 556.1, 490.3, 556, 489.2, 556.7, 489.1, 556.7, 488.7, 583.4, 486.3], [10, 433.3, 26.7, 433.7, 36.3, 433.4, 36.3, 433.4, 37.4, 430.8, 37.5, 430.8, 36.7, 422.7, 37, 422.7, 37.8, 417.2, 38, 417.2, 37.9, 407, 38.3, 406.5, 28.9, 416.2, 28.3, 416.2, 27.3, 433.3, 26.7], [10, 641, 504.5, 641.3, 507.8, 634.5, 508.4, 634.1, 505.2, 632.3, 505.4, 631.9, 501.1, 626.8, 501.6, 626.2, 495.5, 632.9, 494.9, 633.1, 496.8, 640.5, 496.1, 640.6, 496.9, 652.2, 495.7, 652.9, 503.4, 641, 504.5], [10, 505.1, 366.4, 505.6, 372, 509.3, 371.6, 510.4, 382, 504.7, 382.6, 504.4, 379.7, 498.9, 380.2, 499.1, 382.2, 495.2, 382.6, 494.9, 380.5, 486.7, 381.3, 486, 374.7, 485.3, 374.8, 484.7, 368.4, 505.1, 366.4], [10, 408.3, 408.2, 404.8, 408.5, 404.9, 409.2, 403, 409.3, 403.6, 416.3, 398, 416.7, 397.7, 409.7, 394.2, 410, 394.1, 409.4, 383.9, 410.2, 382.9, 397.8, 392.8, 397, 392.8, 396.5, 399.1, 396, 399.2, 396.5, 407.4, 395.9, 408.3, 408.2], [10, 711.6, 806.4, 712.3, 814, 713.7, 813.9, 714.3, 821.1, 719.6, 820.6, 720.3, 827.6, 704.9, 828.9, 704.3, 821.9, 706.8, 821.7, 706.3, 816.2, 704.4, 816.4, 704.5, 817.4, 702, 817.6, 701.9, 816.5, 694.9, 817.1, 694.1, 808, 711.6, 806.4], [10, 478.8, 519.7, 479.6, 529.4, 480.6, 529.3, 480.9, 533.5, 483.6, 533.3, 484.1, 539.2, 480.6, 539.5, 481.2, 546.9, 470.7, 547.9, 470, 540.4, 466.4, 540.8, 465.9, 534.9, 468.6, 534.6, 468.2, 530.5, 469, 530.5, 468.1, 520.7, 478.8, 519.7], [10, 437.3, 791.7, 438.2, 802.3, 432.8, 802.8, 432.8, 802.5, 430.5, 802.7, 430.5, 803.2, 425, 803.5, 425, 803.4, 421.4, 803.7, 421.2, 800.9, 418.3, 801, 417.7, 790.4, 423.5, 790.1, 423.6, 791.9, 424.3, 791.8, 424.4, 792.5, 437.3, 791.7], [10, 446.6, 818.1, 441.1, 818.5, 441.2, 819, 435.5, 819.5, 435.5, 818.7, 433.3, 818.9, 433.4, 819.6, 427.7, 820.1, 427.6, 819, 421, 819.6, 420, 808, 427.4, 807.3, 427.3, 806.9, 433.4, 806.4, 433.2, 803.3, 439.1, 802.8, 439.4, 806.1, 445.5, 805.6, 446.6, 818.1], [10, 403.4, 507.6, 403.5, 509.4, 397.1, 509.8, 397, 507.9, 389.8, 508.4, 389.7, 505.7, 388.7, 505.8, 388.4, 501.7, 389.3, 501.6, 389.1, 499.2, 396.2, 498.7, 396.1, 497, 402.5, 496.6, 402.6, 498.1, 416.4, 497.4, 416.6, 502, 420.6, 501.7, 420.7, 503.9, 417, 504.2, 417.1, 506.7, 403.4, 507.6], [10, 514.4, 584.8, 513.6, 584.8, 513.8, 588.2, 511.2, 588.4, 511.4, 591.4, 506.4, 591.8, 506.2, 588.7, 504.1, 588.9, 503.9, 585.8, 503.5, 585.8, 503.2, 581.7, 501.2, 581.8, 501, 578.9, 502.4, 578.8, 502, 574.5, 502.8, 574.5, 502.2, 567.3, 511.2, 566.6, 511.4, 568.7, 512.2, 568.6, 512.6, 573.6, 513.5, 573.5, 514.4, 584.8], [10, 697.1, 763.8, 695, 763.9, 693.7, 763.1, 688.4, 763.5, 688.3, 762.2, 680.2, 762.8, 679.8, 756.5, 685.4, 756.1, 685.1, 752.9, 688.2, 752.6, 688.5, 755.8, 692.8, 755.5, 692.4, 750.2, 695.1, 750, 696, 749.3, 697.9, 749.1, 698.9, 749.7, 705.8, 749.2, 706.4, 756.6, 708.2, 758.2, 708.4, 760.5, 707, 761.9, 698.5, 762.5, 697.1, 763.8], [10, 679.4, 805.7, 678.8, 799.1, 676, 799.3, 675.9, 797.4, 655.4, 799.3, 654.6, 791.6, 652.4, 791.8, 652.1, 788.2, 651.3, 788.3, 651.2, 787.3, 649.1, 787.5, 648.7, 782.7, 653.2, 782.3, 653.2, 781.5, 658.9, 781, 658.8, 780.6, 678.4, 778.8, 679.3, 788.8, 710, 786, 710.2, 788, 711.5, 787.9, 712.3, 796.3, 713.5, 796.2, 714.1, 802.6, 679.4, 805.7], [10, 885.5, 725.8, 890.8, 723.4, 892.2, 726.5, 886.9, 728.9, 885.5, 725.8], [10, 622.5, 392.9, 623.2, 400.7, 595.7, 403.1, 595.1, 395.4, 622.5, 392.9], [10, 552.3, 308.8, 552.8, 315.2, 545.3, 315.9, 544.7, 309.4, 552.3, 308.8], [10, 460.8, 809.4, 461.4, 815.2, 452.6, 816.1, 452, 810.3, 460.8, 809.4], [10, 389.1, 118.4, 389.4, 125.1, 384.8, 125.4, 384.4, 118.7, 389.1, 118.4], [10, 602.1, 498.6, 601.3, 489.8, 622.4, 487.9, 623.2, 496.7, 602.1, 498.6], [10, 404.1, 324.3, 404.5, 330.6, 397.9, 331, 397.6, 324.7, 404.1, 324.3], [10, 566.5, 442.8, 557.8, 443.6, 555.4, 416.2, 564.1, 415.5, 566.5, 442.8], [10, 374.3, 16.1, 380.7, 15.7, 381.1, 21.7, 374.8, 22.2, 374.3, 16.1], [10, 430.8, 425.2, 430.4, 419.6, 435, 419.3, 435.4, 424.9, 430.8, 425.2], [10, 510.3, 519.3, 509.9, 513.8, 517.1, 513.2, 517.6, 518.6, 510.3, 519.3], [10, 775, 628.6, 776.4, 634.4, 765.2, 637.1, 763.8, 631.3, 775, 628.6], [10, 462.5, 312, 462.7, 315.4, 456.2, 315.9, 456, 312.6, 462.5, 312], [10, 438.4, 741.3, 438.8, 748, 431.3, 748.4, 430.9, 741.8, 438.4, 741.3], [10, 544.7, 407.4, 544.8, 410.7, 538.7, 411, 538.6, 407.7, 544.7, 407.4], [10, 536.6, 58, 527.9, 58.8, 525.6, 32, 534.3, 31.3, 536.6, 58], [10, 586, 312.6, 593.8, 311.8, 596.4, 340.1, 588.6, 340.8, 586, 312.6], [10, 426.5, 115.2, 429, 115, 429.5, 120.8, 426.7, 120.9, 426.5, 115.2], [10, 441.1, 426.7, 444.9, 426.4, 445.4, 432.5, 441.6, 432.9, 441.1, 426.7], [10, 579.1, 217.9, 578.6, 213.8, 589.3, 212.6, 589.7, 216.6, 579.1, 217.9], [10, 534.7, 303.9, 525, 304.7, 522.5, 276.7, 532.3, 275.9, 534.7, 303.9], [10, 891.4, 742.6, 889.9, 739.2, 895.7, 736.6, 897.2, 740.1, 891.4, 742.6], [10, 583.8, 212.8, 583.3, 209.4, 588.3, 208.7, 588.8, 212.1, 583.8, 212.8], [10, 652.1, 735.4, 651.7, 729.8, 657.7, 729.4, 658, 735, 652.1, 735.4], [10, 506.7, 2, 505.9, -9.1, 537.4, -11.4, 538.3, -0.6, 506.7, 2], [10, 412, 446.7, 417.7, 446.6, 417.8, 452.1, 412.1, 452.3, 412, 446.7], [10, 781.9, 691.2, 779.1, 691.5, 778.4, 686.6, 781.3, 686.2, 781.9, 691.2], [10, 395.3, 243.2, 401.3, 242.8, 401.8, 248.9, 395.7, 249.3, 395.3, 243.2], [10, 527.6, 619.4, 521, 620.1, 520.6, 616, 527.1, 615.3, 527.6, 619.4], [10, 857.1, 633.8, 862.1, 631.9, 863.2, 634.8, 858.2, 636.7, 857.1, 633.8], [10, 742.5, 738.8, 744.3, 746.9, 740.1, 747.8, 738.3, 739.8, 742.5, 738.8], [10, 581, 441.6, 572.1, 442.4, 569.7, 415, 578.5, 414.2, 581, 441.6], [10, 558.1, 272, 567.5, 271.2, 569.9, 297.6, 560.4, 298.4, 558.1, 272], [10, 502, 466.7, 510.6, 466, 512.9, 493.2, 504.3, 493.9, 502, 466.7], [10, 415.8, 312.9, 416, 319.9, 409.8, 320.1, 409.6, 313.1, 415.8, 312.9], [10, 566.2, 707.5, 565.8, 704.3, 572.3, 703.6, 572.5, 706.8, 566.2, 707.5], [10, 438.2, 792.8, 437.9, 788.7, 449.1, 787.7, 449.5, 791.8, 438.2, 792.8], [10, 590.8, 684.7, 601.6, 683.8, 602.1, 690.3, 591.4, 691.2, 590.8, 684.7], [10, 614, 338.3, 604.6, 339.3, 601.5, 311.1, 610.8, 310, 614, 338.3], [10, 533.2, 389.6, 536.7, 389.3, 537.2, 395.1, 533.7, 395.4, 533.2, 389.6], [10, 446.2, 802, 450.5, 801.7, 450.9, 806, 446.6, 806.3, 446.2, 802], [10, 543.4, 708, 542.9, 703, 549.2, 702.4, 549.7, 707.4, 543.4, 708], [10, 587.4, 253.3, 579.2, 254.1, 577.3, 233, 585.2, 232.2, 587.4, 253.3], [10, 596, 803.3, 596.3, 806.9, 585.4, 807.9, 585.1, 804.3, 596, 803.3], [10, 558.7, 313.6, 568.4, 312.9, 570.4, 340.8, 560.7, 341.5, 558.7, 313.6], [10, 524.5, 692.4, 525, 697.9, 518.9, 698.6, 518.4, 693, 524.5, 692.4], [10, 383.8, 118, 384, 122.9, 378.1, 123.3, 377.8, 118.3, 383.8, 118], [10, 654.4, 698.5, 654.9, 705.8, 652.6, 706, 652, 698.7, 654.4, 698.5], [10, 536.4, 798.7, 536.2, 793.7, 540.8, 793.5, 540.9, 798.6, 536.4, 798.7], [10, 524, 518.6, 533.4, 517.8, 535.7, 543.9, 526.3, 544.7, 524, 518.6], [10, 414.5, 221.3, 417.4, 221.1, 417.8, 226.7, 414.9, 226.9, 414.5, 221.3], [10, 501.1, 747.4, 488.8, 748.4, 487.3, 729.7, 499.6, 728.7, 501.1, 747.4], [10, 643, 564.9, 637.1, 565.3, 636.9, 561.7, 642.7, 561.3, 643, 564.9], [10, 444.9, 520.8, 444.2, 513.3, 450.3, 512.7, 451, 520.3, 444.9, 520.8], [10, 499.9, 36.6, 510.5, 35.7, 512.7, 60.2, 502.1, 61.2, 499.9, 36.6], [10, 563.3, 693.9, 558.5, 694.2, 557.9, 683.2, 562.7, 683, 563.3, 693.9], [10, 399.8, 190.8, 411.2, 189.8, 413.5, 214.1, 402.1, 215.1, 399.8, 190.8], [10, 879.4, 678.1, 881.1, 682.1, 874.6, 684.9, 872.9, 680.8, 879.4, 678.1], [10, 630.8, 564, 636.6, 563.6, 637.1, 570.1, 631.3, 570.5, 630.8, 564], [10, 523.4, 501.4, 524.1, 510.1, 496.8, 512.5, 496.1, 503.8, 523.4, 501.4], [10, 572.4, 621.8, 582.6, 621.2, 583, 627.2, 572.7, 627.8, 572.4, 621.8], [10, 432.8, 679, 432.2, 673.6, 438.3, 672.8, 439, 678.2, 432.8, 679], [10, 842.8, 622.9, 846, 630.5, 820.8, 641.3, 817.6, 633.7, 842.8, 622.9], [10, 467.5, 698.6, 467.1, 692.3, 471.6, 692, 471.9, 698.3, 467.5, 698.6], [10, 477.8, 609.8, 488.7, 608.5, 489.6, 616.2, 478.6, 617.4, 477.8, 609.8], [10, 549.2, 102.6, 550, 111, 520.3, 113.9, 519.5, 105.5, 549.2, 102.6], [10, 750.9, 698.1, 747.3, 698.9, 746.1, 693.6, 749.7, 692.8, 750.9, 698.1], [10, 684.6, 747.5, 685.1, 755.3, 679.1, 755.8, 678.5, 747.9, 684.6, 747.5], [10, 386.1, 146.3, 385.7, 139.9, 392, 139.4, 392.5, 145.8, 386.1, 146.3], [10, 634.7, 416.8, 627.1, 418.1, 625.8, 411.5, 633.6, 410.9, 634.7, 416.8], [10, 391.5, 215.2, 398.5, 214.6, 399, 220.6, 392, 221.2, 391.5, 215.2], [10, 574.2, 482.6, 573.8, 478.8, 582.4, 477.9, 582.8, 481.7, 574.2, 482.6], [10, 537.7, 397.8, 543.6, 397.3, 543.8, 400.6, 538, 401, 537.7, 397.8], [10, 430.3, 491, 430.9, 496.8, 424, 497.6, 423.3, 491.8, 430.3, 491], [10, 551.5, 709.3, 550.9, 703.2, 558.8, 702.4, 559.4, 708.5, 551.5, 709.3], [10, 472.3, 616.4, 468, 616.7, 467.6, 611.6, 471.9, 611.3, 472.3, 616.4], [10, 650.4, 652.6, 651.1, 660.2, 647.2, 660.6, 646.5, 653, 650.4, 652.6], [10, 898.2, 746, 899.8, 749.7, 894, 752.3, 892.3, 748.6, 898.2, 746], [10, 487.9, 22.8, 482.1, 23.2, 481.8, 18.9, 487.6, 18.5, 487.9, 22.8], [10, 535, 275.4, 544.5, 274.6, 546.9, 302.9, 537.4, 303.7, 535, 275.4], [10, 409.3, 134.8, 405.8, 135, 405.5, 129.3, 409, 129.2, 409.3, 134.8], [10, 666.5, 570.5, 667.1, 578.4, 641.7, 580.6, 641, 572.7, 666.5, 570.5], [10, 893.6, 733.7, 895, 736.7, 889.5, 739.3, 888.1, 736.3, 893.6, 733.7], [10, 422.2, 326.4, 421.8, 320.6, 428.6, 320.3, 428.9, 326, 422.2, 326.4], [10, 849.4, 632.9, 852.6, 640.2, 825.3, 652.3, 822.1, 645.1, 849.4, 632.9], [10, 403.1, 228.6, 403.4, 235.8, 400.3, 235.9, 399.9, 228.8, 403.1, 228.6], [10, 591.9, 774.4, 591.5, 769.4, 602.5, 768.6, 602.9, 773.6, 591.9, 774.4], [10, 508.1, 513.9, 508.6, 519.7, 499.4, 520.6, 498.8, 514.8, 508.1, 513.9], [10, 561.5, 386.4, 552.8, 387.2, 550.9, 366.2, 559.7, 365.4, 561.5, 386.4], [10, 374.7, 15.7, 374.3, 10.2, 380.3, 9.8, 380.7, 15.3, 374.7, 15.7], [10, 490.1, 313.3, 489.6, 307.4, 494.7, 307, 495.1, 312.9, 490.1, 313.3], [10, 561.9, 718.5, 561.6, 713.2, 564.5, 713, 564.9, 718.2, 561.9, 718.5], [10, 631.9, 598.3, 631.3, 591.9, 640.3, 591, 640.9, 597.4, 631.9, 598.3], [10, 578.9, 512, 586.5, 511.3, 589, 538.8, 581.4, 539.5, 578.9, 512], [10, 400, 19.6, 416.9, 18.1, 417.5, 25.4, 400.6, 27, 400, 19.6], [10, 440.3, 754.9, 439.4, 747.7, 445.6, 746.9, 446.6, 754.1, 440.3, 754.9], [10, 455, 500.3, 455.7, 511.4, 452.4, 511.6, 451.7, 500.5, 455, 500.3], [10, 546.8, 274.4, 556.5, 273.6, 558.8, 301.7, 549.1, 302.5, 546.8, 274.4], [10, 875.4, 670.2, 870, 672.4, 866.9, 664.8, 872.3, 662.6, 875.4, 670.2], [10, 351.7, 43.2, 350.8, 32.1, 371.1, 30.4, 372.1, 41.4, 351.7, 43.2], [10, 535, 24.9, 543.8, 24.2, 544.4, 30.7, 535.6, 31.4, 535, 24.9], [10, 648.6, 730.5, 649.1, 736.1, 623.7, 738.6, 623.2, 733, 648.6, 730.5], [10, 597.9, 251.6, 591.6, 253, 586.6, 230.1, 592.9, 228.7, 597.9, 251.6], [10, 392.3, 426.3, 391.8, 420.7, 408.8, 419.2, 409.3, 424.8, 392.3, 426.3], [10, 500.7, 792.3, 501.1, 797.4, 492.7, 798, 492.4, 792.9, 500.7, 792.3], [10, 905, 672.4, 909.5, 682.1, 892, 690.1, 887.6, 680.4, 905, 672.4], [10, 427.1, 609.4, 432.5, 609.2, 432.6, 613.5, 427.3, 613.6, 427.1, 609.4], [10, 596.6, 310.4, 595.9, 304.6, 602, 303.9, 602.7, 309.7, 596.6, 310.4], [10, 764.4, 670.3, 766.1, 678, 756.7, 680.1, 755, 672.4, 764.4, 670.3], [10, 563.6, 561.3, 563.8, 569.2, 559, 569.3, 558.8, 561.4, 563.6, 561.3], [10, 450.6, 603.3, 446.9, 603.6, 446.4, 597.2, 450.1, 596.9, 450.6, 603.3], [10, 569.3, 598.2, 569.5, 601.6, 563.7, 602, 563.5, 598.6, 569.3, 598.2], [10, 494.9, 102, 491.8, 102.2, 491.4, 96.7, 494.5, 96.5, 494.9, 102], [10, 450, 786.8, 442.8, 787.5, 441.9, 777.4, 449, 776.7, 450, 786.8], [10, 494.7, 83.6, 503.1, 82.8, 505.8, 113.8, 497.4, 114.5, 494.7, 83.6], [10, 565.6, 364.8, 574.2, 364, 575.9, 382.9, 567.3, 383.7, 565.6, 364.8], [10, 404.3, 345.9, 403.9, 340, 409.8, 339.6, 410.2, 345.5, 404.3, 345.9], [10, 378.8, 353.6, 377.7, 342.1, 403.2, 339.8, 404.3, 351.3, 378.8, 353.6], [10, 580.3, 685.9, 581.1, 692.2, 577.6, 692.7, 576.8, 686.3, 580.3, 685.9], [10, 764.6, 756.3, 765.8, 760.7, 762.2, 761.6, 761.1, 757.2, 764.6, 756.3], [10, 480.9, 6.1, 486.8, 5.4, 487.4, 11, 481.5, 11.7, 480.9, 6.1], [10, 841.2, 707.3, 869.8, 694.1, 872.9, 700.7, 844.3, 713.9, 841.2, 707.3], [10, 537.4, 183.6, 538.7, 197.1, 507.7, 199.4, 511.5, 242.5, 532.6, 240.6, 529.5, 205.6, 535.1, 205.1, 535.2, 205.6, 540.7, 205.1, 540.9, 207.1, 542.3, 206.9, 542.4, 207.2, 557.6, 205.8, 558.7, 218.2, 557.7, 218.3, 560, 243.5, 560.7, 243.5, 561.5, 252.1, 535.8, 253.7, 535.8, 253.2, 528.7, 253.7, 528.7, 255.7, 513.8, 257.1, 513.7, 256, 504.2, 256.9, 504.3, 258, 487.9, 259.5, 486.6, 243.4, 486.1, 243.4, 485.1, 233.8, 486.2, 233.7, 486.2, 231.2, 482.6, 231.5, 482.3, 228.2, 483.4, 228.1, 482.3, 215.5, 481.3, 215.6, 481, 212.5, 484.8, 212.2, 484.4, 207.8, 482.9, 207.9, 482.3, 200.5, 483.5, 200.3, 482.2, 188.6, 537.4, 183.6], [10, 879.7, 595.7, 879.4, 595.9, 880.6, 598.6, 864.9, 605.6, 861.1, 597.2, 877.1, 590, 879.7, 595.7], [10, 892.7, 711.5, 890.4, 712.6, 891.3, 714.5, 888.1, 716, 885.8, 710.9, 891.3, 708.4, 892.7, 711.5], [10, 836.7, 608.2, 840.8, 617.4, 836.8, 619.2, 836.3, 618, 815.9, 627.1, 812.4, 619.1, 836.7, 608.2], [10, 425.1, 628.8, 426.2, 639.5, 408.5, 641.2, 408.1, 637.8, 405.2, 638.1, 404.5, 630.8, 425.1, 628.8], [10, 581.9, 190.9, 576.2, 191.4, 575, 176.9, 578.4, 176.6, 578.2, 174.3, 580.5, 174.2, 581.9, 190.9], [10, 548.9, 323.6, 557.1, 323, 558.3, 339, 554.9, 339.3, 555, 341, 550.2, 341.3, 548.9, 323.6], [10, 508.3, 132.2, 516.1, 131.6, 516.3, 134.1, 516.9, 134.1, 519, 160.7, 510.6, 161.4, 508.3, 132.2], [10, 643.1, 590.4, 642.6, 583, 646.8, 582.7, 646.7, 582, 668.7, 580.4, 669.3, 588.5, 643.1, 590.4], [10, 416.8, 319.8, 416.2, 312.4, 420, 312.1, 420.3, 315.7, 425.9, 315.2, 426.2, 319, 416.8, 319.8], [10, 887.7, 622.2, 890.1, 627.6, 889.1, 628.1, 890.5, 631.2, 875.7, 637.8, 871.9, 629.3, 887.7, 622.2], [10, 410.4, 139.9, 418.9, 139.4, 419, 141.7, 419.7, 141.6, 422, 168.3, 413.1, 169.1, 410.4, 139.9], [10, 488.4, 138.3, 496.2, 137.6, 496.5, 141.6, 497.1, 141.5, 498.8, 162.5, 490.4, 163.1, 488.4, 138.3], [10, 513.3, 40.1, 522.3, 39.3, 523.8, 56.9, 521.4, 57.1, 521.6, 59.3, 515, 59.9, 513.3, 40.1], [10, 889, 718.1, 892.3, 716.6, 893.2, 718.6, 895.4, 717.6, 896.8, 720.7, 891.3, 723.1, 889, 718.1], [10, 419.3, 139.6, 418.9, 133.7, 422.1, 133.5, 422.3, 136.2, 425.4, 136, 425.6, 139.2, 419.3, 139.6], [10, 535.9, 151.2, 535.4, 143.4, 551.3, 142.4, 551.5, 145.2, 553.9, 145.1, 554.3, 150, 535.9, 151.2], [10, 397.7, 310.5, 398.6, 320.2, 379.7, 321.8, 379.5, 318.8, 376.3, 319.1, 375.7, 312.4, 397.7, 310.5], [10, 644.5, 532.8, 637.7, 533.4, 637.5, 530.7, 635, 531, 633.7, 517.4, 643.1, 516.6, 644.5, 532.8], [10, 504.5, 501.1, 504.3, 498.5, 512, 497.8, 511.8, 494.9, 514.8, 494.7, 515.2, 500.2, 504.5, 501.1], [10, 510.2, 400, 509.9, 396.6, 511.3, 396.5, 511.2, 395.1, 518.1, 394.5, 518.5, 399.3, 510.2, 400], [10, 405.7, 266.4, 403.1, 266.6, 403, 264, 399.5, 264.3, 399, 257.3, 405.1, 256.9, 405.7, 266.4], [10, 511.4, 277.6, 520.7, 276.8, 522.8, 303.5, 521.1, 303.6, 521.2, 305, 513.5, 305.6, 511.4, 277.6], [10, 648.4, 476.3, 639.5, 478.3, 635.6, 460.8, 637, 460.5, 636.3, 457.3, 643.8, 455.6, 648.4, 476.3], [10, 397.6, -15.2, 402.8, -15.7, 403, -13, 405.2, -13.2, 406.9, 6.2, 399.5, 6.9, 397.6, -15.2], [10, 570.3, 579.6, 570.8, 587.3, 566.5, 587.5, 566.6, 590.1, 560.6, 590.5, 560, 580.2, 570.3, 579.6], [10, 446, 597.7, 443.4, 597.8, 443.3, 597.1, 442.8, 597.1, 442.6, 593.4, 445.9, 593.3, 446, 597.7], [10, 587.6, 301.6, 587.4, 298.3, 583.4, 298.6, 581.1, 270.5, 590.4, 269.8, 592.7, 301.2, 587.6, 301.6], [10, 538.2, 585.9, 528.4, 586.6, 527.5, 574.4, 533.1, 574, 533, 572.8, 537.2, 572.5, 538.2, 585.9], [10, 513.7, 81.6, 518.7, 81.4, 518.7, 82.5, 520.1, 82.5, 520.3, 88.9, 513.9, 89.1, 513.7, 81.6], [10, 544.5, 489.9, 542.7, 490.1, 542.9, 494, 538.4, 494.2, 538.3, 490.4, 536.3, 490.6, 534.1, 463.9, 542.4, 463.2, 544.5, 489.9], [10, 482.6, 135.1, 485.1, 134.9, 485.6, 140.2, 483.1, 140.4, 485.7, 163.6, 477.3, 164.3, 474.7, 137.8, 482.7, 137, 482.6, 135.1], [10, 687.8, 784.9, 687.1, 776.9, 708, 775, 708, 774.7, 712.5, 774.2, 713.3, 783, 709.1, 783.4, 709, 782.9, 687.8, 784.9], [10, 458.2, 423.4, 458.6, 429.6, 455.9, 429.7, 455.7, 426.8, 448, 427.3, 448.2, 430.6, 445.5, 430.8, 445.1, 424.2, 458.2, 423.4], [10, 415.1, 192, 422.6, 191.1, 423.8, 200.9, 422.5, 201, 423.2, 206.6, 418.6, 207.2, 418.3, 205.1, 416.8, 205.3, 415.1, 192], [10, 420.6, 740.4, 420.1, 734.8, 417.8, 735, 417.1, 727.8, 428.2, 726.8, 428.8, 732.6, 431.4, 732.4, 431.9, 739.6, 420.6, 740.4], [10, 420.5, 544.5, 421.6, 555.9, 409.6, 557.1, 409.6, 557.6, 401.8, 558.4, 401.7, 557.7, 398.3, 558, 397.3, 546.7, 420.5, 544.5], [10, 511.9, 615, 511.7, 612.8, 509.3, 612.9, 508.9, 606.2, 528.7, 605, 528.8, 606.8, 533.4, 606.5, 533.9, 613.7, 511.9, 615], [10, 528.9, 418.7, 538.2, 418, 540.1, 442.8, 539.8, 442.8, 539.9, 444.6, 537.1, 444.8, 537.2, 445.6, 531.1, 446, 528.9, 418.7], [10, 412.2, 686.4, 412.1, 685.7, 409.5, 686, 408.5, 675.9, 411.5, 675.6, 411.5, 675.2, 422.5, 674.1, 423.5, 685.2, 412.2, 686.4], [10, 885.3, 606.1, 889.1, 614.2, 873, 621.7, 873.7, 623.3, 863.8, 627.9, 858.9, 617.3, 867.9, 613.1, 868.3, 614, 885.3, 606.1], [10, 407, 91.9, 415.3, 91.4, 417.2, 118.7, 417, 118.8, 417.2, 121.4, 415, 121.6, 415.1, 122.5, 409.1, 123, 407, 91.9], [10, 576.8, 208.4, 576.7, 201.6, 577.7, 201.6, 577.6, 199.1, 586.4, 198.9, 586.5, 202.4, 587.5, 202.4, 587.7, 208.1, 576.8, 208.4], [10, 523.9, 492.1, 515.4, 492.9, 512.8, 465.7, 514.5, 465.5, 514.4, 464.6, 519.1, 464.1, 519.2, 465, 521.3, 464.8, 523.9, 492.1], [10, 538.2, 365.6, 543.5, 365.1, 543.5, 364.6, 547.3, 364.3, 548.9, 382.6, 548.2, 382.6, 548.5, 385.4, 540.1, 386.3, 538.2, 365.6], [10, 559.1, 585.3, 558.2, 585.3, 558.4, 588.5, 551.5, 589.2, 551.2, 586, 550.4, 586.1, 548.3, 562.4, 557, 561.7, 559.1, 585.3], [10, 509.9, 161.5, 501.2, 162.2, 499.1, 135.5, 499.7, 135.4, 499.4, 132.8, 506.7, 132.2, 506.9, 134.6, 507.7, 134.6, 509.9, 161.5], [10, 428.9, 417.6, 419.1, 418.3, 417.7, 399.5, 418, 399.4, 417.8, 397, 426.8, 396.4, 426.9, 398.4, 427.7, 398.3, 428.9, 417.6], [10, 453.3, 238.6, 454.1, 248.1, 454.8, 248, 455.2, 251.7, 454.2, 251.8, 454.6, 256.4, 445.7, 257.2, 444.1, 239.4, 453.3, 238.6], [10, 508, 306.3, 508.3, 309.2, 504.6, 309.6, 504.3, 306.6, 501.3, 306.9, 498.8, 279, 508.4, 278.1, 510.9, 306, 508, 306.3], [10, 804.3, 819.9, 796.4, 785.9, 810.8, 794.3, 841.1, 787.2, 843.2, 796.5, 846.8, 795.7, 847.9, 800.4, 812.6, 808.6, 804.3, 819.9], [10, 742.4, 821, 739.7, 807.1, 747.3, 805.6, 745.1, 794.6, 761.3, 791.4, 765.2, 811.7, 766.5, 811.4, 767.4, 816.1, 742.4, 821], [10, 523.4, 464.9, 531.8, 464.2, 534.2, 491, 533.8, 491, 534.2, 496.7, 526.9, 497.3, 526.4, 491.8, 525.8, 491.9, 523.4, 464.9], [10, 562.9, 542.5, 554.2, 543.3, 551.9, 516.5, 549.6, 516.7, 549.3, 513, 553.5, 512.7, 553.8, 516.1, 560.6, 515.5, 562.9, 542.5], [10, 551.3, 132.4, 552, 141.1, 529.1, 143, 529, 142.7, 525.8, 142.9, 525.1, 135.3, 528.4, 135, 528.4, 134.2, 551.3, 132.4], [10, 671.7, 590, 672.3, 595.4, 669.6, 595.7, 670.1, 600.5, 653.9, 602.1, 653.8, 600.4, 651, 600.7, 650.2, 592, 671.7, 590], [10, 641.7, 751, 641.9, 753, 644.3, 752.8, 644.7, 758, 642.1, 758.2, 642.3, 760.5, 622.8, 762, 622.1, 752.5, 641.7, 751], [10, 593.2, 394.5, 592.4, 386.2, 615.7, 383.9, 615.9, 386.1, 620, 385.7, 620.4, 389.8, 616.5, 390.1, 616.7, 392.1, 593.2, 394.5], [10, 466.3, 473, 476.1, 472.1, 476.9, 482.2, 477.7, 482.1, 478.2, 487.7, 477.5, 487.8, 478, 493.2, 468.4, 494, 466.3, 473], [10, 527.6, 124.5, 527.4, 121.8, 530.3, 121.6, 529.9, 115.7, 548.7, 114.3, 549.1, 119.8, 546.6, 120, 546.8, 123, 527.6, 124.5], [10, 728.2, 653.1, 723.6, 654.1, 723.1, 651.5, 721.3, 651.9, 720.7, 649, 724, 648.3, 722.8, 642.2, 725.9, 641.6, 728.2, 653.1], [10, 392.8, 145.9, 393.3, 145.8, 393.1, 143.6, 400.5, 142.9, 400.7, 145, 401.2, 145, 403.5, 169.9, 395.1, 170.7, 392.8, 145.9], [10, 438.3, 852.3, 453.3, 851, 450.6, 820.9, 440.8, 821.7, 441.2, 826.4, 436.1, 826.8, 438.3, 852.3], [10, 854.6, 96.4, 858.1, 103.1, 864.8, 99.5, 861.2, 92.9, 854.6, 96.4], [10, 463.3, 121.9, 477.8, 121.4, 477.6, 114.7, 463.1, 115.2, 463.3, 121.9], [10, 661.4, 180.1, 667.6, 178.8, 662.3, 153.1, 656.1, 154.3, 661.4, 180.1], [10, 654.3, 6.4, 650.4, -1, 635.4, 6.8, 639.3, 14.2, 654.3, 6.4], [10, 519.4, 93.6, 520.1, 102.9, 547.9, 100.5, 547.2, 91.3, 519.4, 93.6], [10, 646.8, 158.1, 651.4, 177.2, 658.9, 175.4, 657.1, 167.6, 655.6, 167.9, 652.9, 156.6, 646.8, 158.1], [10, 551.1, 158, 550.9, 151.4, 526.2, 152.2, 526.4, 158.8, 551.1, 158], [10, 758.7, -7.4, 756.1, -13.2, 737.5, -4.5, 740.1, 1.2, 758.7, -7.4], [10, 856, 748.8, 858.4, 755.4, 881.4, 747.2, 879.1, 740.6, 856, 748.8], [10, 874.8, 381.9, 869.9, 371, 863.4, 374, 868.4, 384.8, 874.8, 381.9], [10, 827.3, 659.7, 846.2, 651.8, 843.5, 645.4, 824.6, 653.4, 827.3, 659.7], [10, 742, 663.3, 737.4, 641.4, 729.2, 643, 730.4, 648.9, 728.4, 649.3, 731.8, 665.4, 742, 663.3], [10, 623.1, 730.4, 647.2, 729.6, 646.9, 722.3, 622.9, 723.1, 623.1, 730.4], [10, 434.4, 706.9, 434.7, 713.5, 440.9, 713.2, 440.6, 706.6, 434.4, 706.9], [10, 674.2, 231.5, 666.9, 233, 662.8, 217.6, 670, 215.5, 674.2, 231.5], [10, 706.8, 202.1, 718.2, 197.4, 721.3, 203.6, 709.9, 208.8, 706.8, 202.1], [10, 590.9, 357.8, 607.4, 357.3, 607.9, 364, 590.9, 364.5, 590.9, 357.8], [10, 594, 413, 620.4, 411.5, 620.4, 418.7, 594, 419.7, 594, 413], [10, 597.6, 432.1, 612.1, 430.5, 612.6, 437.8, 598.1, 439.3, 597.6, 432.1], [10, 752.3, 552.3, 773, 549.2, 774.1, 556.4, 769.9, 557.4, 769.9, 560, 753.4, 562.1, 752.3, 552.3], [10, 666.9, 749.3, 667.5, 772.5, 661.8, 772.5, 661.3, 749.3, 666.9, 749.3], [10, 252.9, 790.5, 258.6, 790, 259.1, 806.5, 255, 807, 255.5, 811.7, 249.8, 811.7, 249.3, 800.3, 253.4, 800.3, 252.9, 790.5], [10, 243.6, 812.2, 243.6, 806, 238.9, 806, 238.4, 791.6, 244.6, 791.1, 245.2, 800.9, 248.8, 800.9, 249.3, 812.2, 243.6, 812.2], [10, 171.7, 817.4, 171.7, 806.5, 186.7, 806, 187.2, 816.8, 171.7, 817.4], [10, 592, 71, 594.3, 70.5, 595.1, 74.3, 598.3, 73.7, 599.6, 79.8, 586, 82.6, 585.7, 81.1, 576.4, 82.9, 574.5, 73.1, 579.3, 72.1, 579.1, 71.1, 591.5, 68.6, 592, 71], [10, 595.5, 75.8, 593.2, 76.4, 593.8, 78.5, 596.1, 77.9, 595.5, 75.8]] };

// examples/browser/scenarios.ts
var FINE = 3;
function refine(Wd, Hd, cell, F) {
  const W2 = Wd * F, H2 = Hd * F;
  return {
    W: W2,
    H: H2,
    cell: cell / F,
    F,
    each(fn) {
      for (let R = 0; R < H2; R++) for (let C = 0; C < W2; C++) fn((C + 0.5) / F - 0.5, (R + 0.5) / F - 0.5, R * W2 + C);
    },
    at: (c, r) => [Math.min(W2 - 1, Math.round((c + 0.5) * F - 0.5)), Math.min(H2 - 1, Math.round((r + 0.5) * F - 0.5))]
  };
}
function noise(seed) {
  const hash = (x, y) => {
    let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041) | 0;
    h = Math.imul(h ^ h >>> 13, 1274126177);
    return ((h ^ h >>> 16) >>> 0) / 4294967295;
  };
  const s = (t) => t * t * t * (t * (t * 6 - 15) + 10);
  const v = (x, y) => {
    const xi = Math.floor(x), yi = Math.floor(y), fx = s(x - xi), fy = s(y - yi);
    const a = hash(xi, yi), b = hash(xi + 1, yi), c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1);
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
  };
  return (x, y, octaves = 5, gain = 0.5) => {
    let sum = 0, amp = 1, f = 1, norm = 0;
    for (let o = 0; o < octaves; o++) {
      sum += amp * (v(x * f + o * 17.3, y * f - o * 9.1) * 2 - 1);
      norm += amp;
      amp *= gain;
      f *= 2.03;
    }
    return sum / norm;
  };
}
var smooth = (e0, e1, x) => {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
};
var lerpSeries = (pts) => (t) => {
  if (t <= pts[0][0]) return pts[0][1];
  for (let k = 1; k < pts.length; k++) if (t <= pts[k][0]) {
    const [t0, q0] = pts[k - 1], [t1, q1] = pts[k];
    return q0 + (q1 - q0) * (t - t0) / (t1 - t0);
  }
  return pts[pts.length - 1][1];
};
var hydrograph = (pts) => pts.map(([t, q]) => ({ t, q }));
var lineIndex = /* @__PURE__ */ new WeakMap();
function distToLine(c, r, pts) {
  let ix = lineIndex.get(pts);
  if (!ix) {
    const n2 = pts.length, xy2 = new Float64Array(2 * n2), chunk2 = 8, nc = Math.ceil((n2 - 1) / chunk2), box2 = new Float64Array(4 * nc);
    pts.forEach(([x, y], k) => {
      xy2[2 * k] = x;
      xy2[2 * k + 1] = y;
    });
    for (let q = 0; q < nc; q++) {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (let k = q * chunk2; k <= Math.min(n2 - 1, (q + 1) * chunk2); k++) {
        x0 = Math.min(x0, xy2[2 * k]);
        x1 = Math.max(x1, xy2[2 * k]);
        y0 = Math.min(y0, xy2[2 * k + 1]);
        y1 = Math.max(y1, xy2[2 * k + 1]);
      }
      box2.set([x0, y0, x1, y1], 4 * q);
    }
    lineIndex.set(pts, ix = { xy: xy2, box: box2, chunk: chunk2 });
  }
  const { xy, box, chunk } = ix, n = xy.length / 2;
  let best = Infinity;
  for (let q = 0; q < box.length / 4; q++) {
    const ex = Math.max(box[4 * q] - c, 0, c - box[4 * q + 2]), ey = Math.max(box[4 * q + 1] - r, 0, r - box[4 * q + 3]);
    if (ex * ex + ey * ey >= best) continue;
    for (let k = q * chunk + 1; k <= Math.min(n - 1, (q + 1) * chunk); k++) {
      const x0 = xy[2 * k - 2], y0 = xy[2 * k - 1], dx2 = xy[2 * k] - x0, dy = xy[2 * k + 1] - y0;
      const t = Math.max(0, Math.min(1, ((c - x0) * dx2 + (r - y0) * dy) / (dx2 * dx2 + dy * dy || 1)));
      const ux = c - x0 - t * dx2, uy = r - y0 - t * dy, d2 = ux * ux + uy * uy;
      if (d2 < best) best = d2;
    }
  }
  return Math.sqrt(best);
}
function distField(pts, Wd, Hd, g, near) {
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
var damBreak = {
  id: "dam-break",
  title: "Dam break",
  blurb: "A reservoir fills a winding mountain valley; the dam at the narrows is gone at t = 0.",
  look: "The flood wave racing down the valley and spreading where it widens, while the reservoir drains and its shoreline retreats. Compare solvers on the same case.",
  solver: "fluxcell",
  duration: 900,
  interval: 10,
  colour: "depth",
  build(thumb = false) {
    const g = refine(360, 200, 5, thumb ? 1 : FINE), { W: W2, H: H2 } = g, n = noise(11), bed = new Float32Array(W2 * H2), water = new Float32Array(W2 * H2);
    const Hd = 200, yc = (c) => Hd / 2 + 26 * Math.sin(c / 70) + 10 * Math.sin(c / 23 + 1.3);
    const damCol = 120;
    const half = (c) => 9 + 20 * smooth(damCol + 10, damCol + 140, c) + 22 * (1 - smooth(20, damCol - 10, c));
    g.each((c, r, i) => {
      const d = Math.abs(r - yc(c)), w = half(c);
      let z = 120 - 0.03 * c * 5;
      const steep = 0.3 + 0.5 * Math.exp(-(((c - damCol) / 18) ** 2));
      z += d < w ? 0.6 * (d / w) ** 2 : 0.6 + steep * (d - w) * 5 * (1 + 0.5 * n(c / 40, r / 40, 3));
      z += 2.2 * n(c / 18, r / 18, 5) + 0.35 * n(c / 2.5, r / 2.5, 2);
      z += 60 * (1 - smooth(0, 16, c));
      bed[i] = z;
    });
    const level = 120 - 0.03 * damCol * 5 + 22;
    const [dc] = g.at(damCol, 0);
    for (let R = 0; R < H2; R++) for (let C = 2 * g.F; C < dc; C++) {
      const i = R * W2 + C;
      water[i] = Math.max(0, level - bed[i]);
    }
    let top = H2, bottom = 0;
    for (let R = 0; R < H2; R++) if (water[R * W2 + dc - 1] > 0) {
      top = Math.min(top, R);
      bottom = Math.max(bottom, R);
    }
    const gauge = (c, label2) => {
      const [col, row] = g.at(c, yc(c));
      return { col, row, label: label2 };
    };
    return {
      terrain: bed,
      width: W2,
      height: H2,
      dx: g.cell,
      depth: water,
      inflows: [],
      inflow: () => 0,
      features: [{ kind: "dam", from: [dc, top - 2 * g.F], to: [dc, bottom + 2 * g.F] }],
      gauges: [gauge(damCol + 30, "below the dam"), gauge(260, "valley, 0.7 km down"), gauge(60, "reservoir")]
    };
  }
};
var river = {
  id: "river",
  title: "River flood wave",
  blurb: "A meandering river with natural levees and an old cut-off meander; a flood rising from 40 to 520 m\xB3/s and back enters upstream.",
  look: 'Bankfull first, then the levees overtopping on the outside of the bends and the old meander filling; try "Max depth" for the flood map.',
  solver: "fluxcell",
  duration: 5 * 3600,
  interval: 150,
  colour: "depth",
  build(thumb = false) {
    const g = refine(420, 220, 8, thumb ? 1 : FINE), { W: W2, H: H2 } = g, n = noise(23), bed = new Float32Array(W2 * H2), water = new Float32Array(W2 * H2);
    const Wd = 420, Hd = 220, yAt = (c) => Hd / 2 + 34 * Math.sin(c / 46) + 12 * Math.sin(c / 17 + 0.7) + 5 * n(c / 30, 3, 2);
    const pts = [];
    for (let c = -4; c <= Wd + 4; c += 1) pts.push([c, yAt(c)]);
    const oxbow = [];
    for (let a2 = 0.3; a2 <= 2.9; a2 += 0.05) oxbow.push([250 + 26 * Math.cos(a2 + 1.6), Hd / 2 - 52 + 20 * Math.sin(a2 + 1.6)]);
    const dCh = distField(pts, Wd, Hd, g, 4.5), dOxF = distField(oxbow, Wd, Hd, g, 3);
    g.each((c, r, i) => {
      const d = dCh[i], dOx = dOxF[i], side = Math.abs(r - Hd / 2);
      let z = 40 - 11e-4 * c * 8;
      z += 0.35 * n(c / 25, r / 25, 4) + 0.12 * n(c / 6, r / 6, 2) + 0.05 * n(c / 1.5, r / 1.5, 2);
      z += 4e-3 * Math.max(0, side - 40) * 8;
      z += smooth(70, 105, side) * (9 + 7 * n(c / 45, r / 45, 4));
      z += 0.7 * Math.exp(-(((d - 6) / 3) ** 2));
      if (d < 4.5) {
        const cut = 3.2 * (1 - (d / 4.5) ** 2);
        z -= cut;
        water[i] = Math.max(0, cut - 1.9);
      }
      if (dOx < 3) {
        const cut = 1.6 * (1 - (dOx / 3) ** 2);
        z -= cut;
        water[i] = Math.max(water[i], cut - 0.6);
      }
      bed[i] = z;
    });
    const q = [[0, 40], [1800, 40], [2.4 * 3600, 520], [4.2 * 3600, 90], [8 * 3600, 40]];
    const a = g.at(6, yAt(6) - 6), b = g.at(6, yAt(6) + 6), at = (c, r, label2) => {
      const [col, row] = g.at(c, r);
      return { col, row, label: label2 };
    };
    return {
      terrain: bed,
      width: W2,
      height: H2,
      dx: g.cell,
      depth: water,
      inflows: [{ kind: "river", id: "upstream", from: a, to: b, hydrograph: hydrograph(q) }],
      inflow: lerpSeries(q),
      gauges: [at(200, yAt(200), "channel, mid-reach"), at(250 + 26 * Math.cos(3), Hd / 2 - 52 + 20 * Math.sin(3), "old meander"), at(380, yAt(380), "channel, downstream")]
    };
  }
};
var catchment = {
  id: "catchment",
  title: "Storm over a catchment",
  blurb: "Rolling hills draining through a branching stream network to an outlet; 45 mm/h of rain for 40 minutes, then dry.",
  look: "Sheet flow on the slopes gathering into the tributaries, and the outlet hydrograph peaking after the rain stops, then receding.",
  solver: "fluxcell",
  duration: 2.5 * 3600,
  interval: 60,
  colour: "depth",
  build(thumb = false) {
    const g = refine(300, 220, 6, thumb ? 1 : FINE), { W: W2, H: H2 } = g, n = noise(37), bed = new Float32Array(W2 * H2);
    const Wd = 300, Hd = 220, out = [Wd - 1, Hd / 2 + 8];
    const wig = (pts) => {
      const o = [];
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
    const tribs = [
      wig([[60, 190], [100, 160], [140, 130], [180, 112]]),
      wig([[150, 25], [175, 60], [200, 90], [230, 116]]),
      wig([[20, 150], [60, 135], [100, 120], [130, 105]])
    ];
    const dMain = distField(main, Wd, Hd, g, 2.5), dTrib = tribs.map((t) => distField(t, Wd, Hd, g, 1.8));
    g.each((c, r, i) => {
      const dm = dMain[i], dt = Math.min(dTrib[0][i], dTrib[1][i], dTrib[2][i]);
      const toOut = Math.hypot((c - out[0]) / Wd, (r - out[1]) / Hd);
      let z = 20 + 28 * toOut;
      z += 6 * n(c / 55, r / 55, 5) + 0.12 * n(c / 2, r / 2, 2);
      z += 14 * (1 - Math.exp(-Math.min(dm, dt * 1.3) / 22));
      if (dm < 2.5) z -= 1.2 * (1 - (dm / 2.5) ** 2);
      if (dt < 1.8) z -= 0.7 * (1 - (dt / 1.8) ** 2);
      const edge = Math.min(c, r, Hd - 1 - r) + 4 * n(c / 12, r / 12, 2);
      if (c < Wd - 14) z += 10 * (1 - smooth(0, 16, edge));
      bed[i] = z;
    });
    const mmhr = 45, until = 40 * 60, area = W2 * H2 * g.cell * g.cell;
    const at = (c, r, label2) => {
      const [col, row] = g.at(c, r);
      return { col, row, label: label2 };
    };
    return {
      terrain: bed,
      width: W2,
      height: H2,
      dx: g.cell,
      inflows: [],
      inflow: (t) => t < until ? mmhr / 36e5 * area : 0,
      rain: { mmhr, until_s: until },
      gauges: [at(Wd - 20, out[1], "stream near the outlet"), at(140, 130, "south tributary"), at(90, 40, "hillslope")]
    };
  }
};
var urban = {
  id: "urban",
  title: "Cloudburst over Uptown New Orleans",
  blurb: `An 890 \xD7 820 m block of Uptown New Orleans on a 1 m grid: measured terrain (about 9 m, refined) and ${nola_uptown_default.buildings.length.toLocaleString("en-US")} building footprints. 90 mm/h of rain for 45 minutes.`,
  look: "Rain running off the roofs into the streets, which sit lower than the blocks, and collecting in the low streets and the trough on the east side. Storm drains and pumps are not modelled.",
  solver: "fluxcell",
  duration: 1.5 * 3600,
  interval: 30,
  colour: "depth",
  build(thumb = false) {
    const d = nola_uptown_default, cell = thumb ? 4 : 1, W2 = Math.floor(d.widthM / cell), H2 = Math.floor(d.heightM / cell);
    const { cols, rows, dxM, dyM, margin, z: Z } = d.dem;
    const cr = (p0, p1, p2, p3, t) => p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
    const zAt = (j, k) => Z[Math.min(rows - 1, Math.max(0, k)) * cols + Math.min(cols - 1, Math.max(0, j))];
    const bed = new Float32Array(W2 * H2), cover = new Uint8Array(W2 * H2);
    for (let r = 0; r < H2; r++) {
      const v = (r + 0.5) * cell / dyM - 0.5 + margin, k = Math.floor(v), ty = v - k;
      for (let c = 0; c < W2; c++) {
        const u = (c + 0.5) * cell / dxM - 0.5 + margin, j = Math.floor(u), tx = u - j, row = [0, 0, 0, 0];
        for (let q = -1; q <= 2; q++) row[q + 1] = cr(zAt(j - 1, k + q), zAt(j, k + q), zAt(j + 1, k + q), zAt(j + 2, k + q), tx);
        bed[r * W2 + c] = cr(row[0], row[1], row[2], row[3], ty);
      }
    }
    const ground = bed.slice();
    for (const b of d.buildings) {
      const ht = b[0], n = (b.length - 1) / 2, xs = [], ys = [];
      for (let p = 0; p < n; p++) {
        xs.push(b[1 + 2 * p] / cell);
        ys.push(b[2 + 2 * p] / cell);
      }
      const r0 = Math.max(0, Math.floor(Math.min(...ys))), r1 = Math.min(H2 - 1, Math.ceil(Math.max(...ys)));
      for (let r = r0; r <= r1; r++) {
        const yc = r + 0.5, cross = [];
        for (let p = 0, q = n - 1; p < n; q = p++) {
          if (ys[p] > yc !== ys[q] > yc) cross.push(xs[p] + (yc - ys[p]) / (ys[q] - ys[p]) * (xs[q] - xs[p]));
        }
        cross.sort((a, b2) => a - b2);
        for (let k = 0; k + 1 < cross.length; k += 2) {
          for (let c = Math.max(0, Math.ceil(cross[k] - 0.5)); c <= Math.min(W2 - 1, Math.floor(cross[k + 1] - 0.5)); c++) {
            const i = r * W2 + c;
            if (cover[i] !== 3) {
              cover[i] = 3;
              bed[i] = ground[i] + ht;
            }
          }
        }
      }
    }
    const low = (c0, c1) => {
      let best = -1;
      const mr = Math.round(0.15 * H2), mc = Math.round(0.08 * W2);
      for (let r = mr; r < H2 - mr; r++) for (let c = Math.max(mc, Math.round(c0)); c < Math.min(W2 - mc, Math.round(c1)); c++) {
        const i = r * W2 + c;
        if (cover[i] !== 3 && (best < 0 || ground[i] < ground[best])) best = i;
      }
      return { col: best % W2, row: Math.floor(best / W2) };
    };
    const mmhr = 90, until = 45 * 60, area = W2 * H2 * cell * cell;
    return {
      terrain: bed,
      width: W2,
      height: H2,
      dx: cell,
      cover,
      inflows: [],
      inflow: (t) => t < until ? mmhr / 36e5 * area : 0,
      rain: { mmhr, until_s: until },
      gauges: [
        { ...low(0, W2 / 3), label: "lowest street, west" },
        { ...low(W2 / 3, 2 * W2 / 3), label: "lowest street, centre" },
        { ...low(2 * W2 / 3, W2), label: "lowest street, east" }
      ]
    };
  }
};
var ponds = {
  id: "ponds",
  title: "Ponds filling and spilling",
  blurb: "A spring (5 m\xB3/s) at the head of a hillside valley with four natural hollows.",
  look: "Each hollow filling to its lip before water spills on to the next; the gauges show the fill-and-spill sequence.",
  solver: "fluxcell",
  duration: 2.5 * 3600,
  interval: 30,
  colour: "depth",
  build(thumb = false) {
    const g = refine(320, 170, 4, thumb ? 1 : FINE), { W: W2, H: H2 } = g, n = noise(61), bed = new Float32Array(W2 * H2), mid = 170 / 2;
    const yc = (c) => mid + 14 * Math.sin(c / 50 + 0.4);
    const hollows = [[70, yc(70), 28, 6], [140, yc(140) + 6, 36, 5], [205, yc(205) - 5, 24, 6.5], [262, yc(262), 32, 4.5]];
    g.each((c, r, i) => {
      const d = Math.abs(r - yc(c));
      let z = 28 - 0.012 * c * 4 + 0.05 * d * 4 + 1.2 * n(c / 26, r / 26, 5) + 0.08 * n(c / 2, r / 2, 2);
      for (const [hc, hr, rad, dep] of hollows) z -= dep * Math.exp(-((c - hc) ** 2 + (r - hr) ** 2) / (2 * (rad / 1.6) ** 2));
      z += 8 * smooth(50, 78, d + 6 * n(c / 15, r / 15, 2)) + 8 * (1 - smooth(0, 10, c));
      bed[i] = z;
    });
    const rate = 5;
    return {
      terrain: bed,
      width: W2,
      height: H2,
      dx: g.cell,
      inflows: [{ kind: "point", id: "spring", cell: g.at(12, yc(12)), rate, radius: g.F }],
      inflow: () => rate,
      gauges: hollows.map(([hc, hr], k) => {
        const [col, row] = g.at(hc, hr);
        return { col, row, label: `hollow ${k + 1}` };
      })
    };
  }
};
var SCENARIOS = [damBreak, river, catchment, urban, ponds];

// examples/browser/main.ts
var $ = (id) => document.getElementById(id);
var ui = {
  cards: $("cards"),
  file: $("file"),
  drop: $("drop"),
  title: $("title"),
  about: $("about"),
  solver: $("solver"),
  duration: $("duration"),
  grid: $("grid"),
  rain: $("rain"),
  run: $("run"),
  stop: $("stop"),
  progress: $("progress"),
  progressT: $("progress-t"),
  progressRt: $("progress-rt"),
  dlCsv: $("dl-csv"),
  dlPng: $("dl-png"),
  log: $("log"),
  wrap: $("map-wrap"),
  map: $("map"),
  empty: $("empty"),
  badge: $("badge"),
  badgeT: $("badge-t"),
  legend: $("legend"),
  legendTitle: $("legend-title"),
  legendBar: $("legend-bar"),
  legendTicks: $("legend-ticks"),
  tip: $("tip"),
  colour: $("colour"),
  clear: $("clear-gauges"),
  readout: $("readout"),
  chartG: $("chart-g"),
  keysG: $("keys-g"),
  chartF: $("chart-f"),
  keysF: $("keys-f"),
  chartFTitle: $("chart-f-title"),
  chartFSub: $("chart-f-sub"),
  st: $("s-t"),
  sh: $("s-h"),
  sa: $("s-a"),
  svol: $("s-vol"),
  sspeed: $("s-speed"),
  gpuPill: $("gpu-pill"),
  gpuText: $("gpu-text")
};
var current = { def: null, c: null, name: "" };
var sim = null;
var device = null;
var running = false;
var stopAsked = false;
var mode = "depth";
var gauges = [];
var W = 0;
var H = 0;
var dx = 1;
var aspect = 1;
var duration = 0;
var terrain = null;
var mask = null;
var base = null;
var state = null;
var maxDepth = null;
var timing = [];
var flow = [];
var built = /* @__PURE__ */ new Map();
function log(msg, cls = "") {
  const line = document.createElement("span");
  if (cls) line.className = cls;
  line.textContent = `${(/* @__PURE__ */ new Date()).toLocaleTimeString()}  ${msg}
`;
  ui.log.append(line);
  ui.log.scrollTop = ui.log.scrollHeight;
}
var fmtT = (t) => t < 120 ? `${t.toFixed(t < 10 ? 1 : 0)} s` : t < 7200 ? `${(t / 60).toFixed(t < 600 ? 1 : 0)} min` : `${(t / 3600).toFixed(2)} h`;
var fmtClock = (t) => {
  const h = Math.floor(t / 3600), m = Math.floor(t % 3600 / 60), s = Math.floor(t % 60);
  return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
};
var fmtV = (v) => v < 1e4 ? `${v.toFixed(0)} m\xB3` : v < 1e6 ? `${(v / 1e3).toFixed(1)}k m\xB3` : `${(v / 1e6).toFixed(2)} M m\xB3`;
var fmtA = (a) => a < 1e4 ? `${a.toFixed(0)} m\xB2` : a < 1e6 ? `${(a / 1e4).toFixed(2)} ha` : `${(a / 1e6).toFixed(2)} km\xB2`;
var solverName = (s) => s && SOLVERS[s]?.label || s || "-";
var css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
var nextFrame = () => new Promise((r) => {
  requestAnimationFrame(() => r(null));
  setTimeout(r, 50);
});
function save(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
}
var setBusy = (busy) => {
  ui.run.disabled = busy || !current.c;
  ui.stop.disabled = !busy;
  ui.file.disabled = busy;
  for (const b of ui.cards.querySelectorAll("button")) b.disabled = busy;
};
function niceStep(range, count) {
  const raw = range / Math.max(1, count), p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
var RAMP = {
  land: [[52, 98, 56], [84, 128, 64], [132, 152, 84], [170, 158, 104], [150, 118, 84], [122, 100, 86], [134, 122, 110]],
  urban: [[176, 182, 178], [204, 206, 198], [228, 225, 214]],
  depth: [[150, 205, 240], [64, 150, 214], [24, 98, 182], [12, 58, 132], [6, 30, 82]],
  speed: [[255, 238, 170], [253, 180, 84], [236, 102, 48], [190, 30, 45], [100, 8, 60]],
  wse: [[190, 242, 250], [86, 206, 230], [10, 150, 192], [16, 96, 146], [30, 50, 122]]
};
function ramp(stops, t) {
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k, a = stops[k], b = stops[k + 1];
  return [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])];
}
var rampCss = (stops) => `linear-gradient(90deg, ${stops.map((c) => `rgb(${c.map(Math.round).join(",")})`).join(", ")})`;
var LAYER = {
  depth: { title: "Water depth", stops: RAMP.depth, unit: "m" },
  max: { title: "Maximum depth so far", stops: RAMP.depth, unit: "m" },
  speed: { title: "Flow speed", stops: RAMP.speed, unit: "m/s" },
  wse: { title: "Water level", stops: RAMP.wse, unit: "m" }
};
var ROOF = [196, 190, 182];
function upFor(cssWidth) {
  let up = Math.max(1, Math.min(4, Math.round(cssWidth * (window.devicePixelRatio || 1) / W)));
  while (up > 1 && W * H * up * up > 6e6) up--;
  return up;
}
function bilinear(f, W2, H2, up, px, py) {
  const fx = Math.min(W2 - 1, Math.max(0, (px + 0.5) / up - 0.5)), fy = Math.min(H2 - 1, Math.max(0, (py + 0.5) / up - 0.5));
  const c0 = Math.min(W2 - 2, Math.floor(fx)), r0 = Math.min(H2 - 2, Math.floor(fy)), tx = fx - c0, ty = fy - r0, i = r0 * W2 + c0;
  return (f[i] * (1 - tx) + f[i + 1] * tx) * (1 - ty) + (f[i + W2] * (1 - tx) + f[i + W2 + 1] * tx) * ty;
}
function renderTerrain(z, W2, H2, dx2, mask2, style, cover, up = 1) {
  const N = W2 * H2, sample2 = [];
  const isB = (c, r) => !!cover && c >= 0 && r >= 0 && c < W2 && r < H2 && cover[r * W2 + c] === 3;
  for (let i = 0; i < N; i += Math.max(1, Math.floor(N / 2e4))) if (!(mask2 && mask2[i]) && !(cover && cover[i] === 3) && Number.isFinite(z[i])) sample2.push(z[i]);
  sample2.sort((a, b) => a - b);
  const lo = sample2[Math.floor(sample2.length * 0.02)] ?? 0, hi = sample2[Math.floor(sample2.length * 0.98)] ?? 1, span = Math.max(1e-6, hi - lo);
  const relief = (sample2[sample2.length - 1] ?? 1) - (sample2[0] ?? 0);
  const urban2 = style === "urban";
  const ex = urban2 ? 4 : Math.min(5, Math.max(1.5, 6 * dx2 / Math.max(relief, 1)));
  const step = niceStep(span, urban2 ? 4 : 12);
  const at = (c, r, c0, r0) => {
    const cc = Math.min(W2 - 1, Math.max(0, c)), rr = Math.min(H2 - 1, Math.max(0, r));
    return isB(cc, rr) && !isB(c0, r0) ? z[r0 * W2 + c0] : z[rr * W2 + cc];
  };
  const gx = new Float32Array(N), gy = new Float32Array(N);
  for (let r = 0; r < H2; r++) for (let c = 0; c < W2; c++) {
    gx[r * W2 + c] = isB(c, r) ? 0 : ex * (at(c + 1, r, c, r) - at(c - 1, r, c, r)) / (2 * dx2);
    gy[r * W2 + c] = isB(c, r) ? 0 : ex * (at(c, r + 1, c, r) - at(c, r - 1, c, r)) / (2 * dx2);
  }
  const w = W2 * up, h = H2 * up, rgb = new Uint8ClampedArray(w * h * 4), shade = new Float32Array(w * h);
  const stops = urban2 ? RAMP.urban : RAMP.land;
  const zRow = new Float32Array(w), zPrev = new Float32Array(w);
  for (let py = 0; py < h; py++) {
    const r = Math.min(H2 - 1, Math.floor(py / up));
    for (let px = 0; px < w; px++) zRow[px] = urban2 || up === 1 ? z[r * W2 + Math.min(W2 - 1, Math.floor(px / up))] : bilinear(z, W2, H2, up, px, py);
    for (let px = 0; px < w; px++) {
      const c = Math.min(W2 - 1, Math.floor(px / up)), i = r * W2 + c, o = py * w + px;
      if (mask2 && mask2[i]) {
        rgb[4 * o] = 34;
        rgb[4 * o + 1] = 38;
        rgb[4 * o + 2] = 46;
        rgb[4 * o + 3] = 255;
        continue;
      }
      const smooth2 = !urban2 && up > 1;
      const sx = smooth2 ? bilinear(gx, W2, H2, up, px, py) : gx[i], sy = smooth2 ? bilinear(gy, W2, H2, up, px, py) : gy[i];
      const nz = 1 / Math.hypot(sx, sy, 1);
      const nw = Math.max(0, (0.5 * sx + 0.5 * sy + 0.7071) * nz);
      const s = Math.min(1.12, 0.75 * nw / 0.7071 + 0.25 * nz);
      shade[o] = s;
      const zz = zRow[px];
      let [R, G, B] = ramp(stops, (zz - lo) / span);
      if (isB(c, r)) {
        [R, G, B] = ROOF;
        const fx = px % up, fy = py % up;
        if (up > 1 && (fx === 0 && !isB(c - 1, r) || fx === up - 1 && !isB(c + 1, r) || fy === 0 && !isB(c, r - 1) || fy === up - 1 && !isB(c, r + 1))) {
          R *= 0.62;
          G *= 0.62;
          B *= 0.62;
        }
      } else {
        const k = (urban2 ? 0.55 : 0.28) + (urban2 ? 0.47 : 0.78) * s;
        R *= k;
        G *= k;
        B *= k;
        if (cover && (isB(c - 1, r - 1) || isB(c - 2, r - 2) || isB(c - 1, r - 2) || isB(c - 2, r - 1))) {
          R *= 0.8;
          G *= 0.8;
          B *= 0.8;
        }
        if (px > 0 && py > 0 && !(cover && (isB(Math.min(W2 - 1, Math.floor((px - 1) / up)), r) || isB(c, Math.min(H2 - 1, Math.floor((py - 1) / up)))))) {
          const b = Math.floor(zz / step);
          if (Math.floor(zRow[px - 1] / step) !== b || Math.floor(zPrev[px] / step) !== b) {
            const f = urban2 ? 0.88 : (b % 5 + 5) % 5 === 0 ? 0.72 : 0.86;
            R *= f;
            G *= f;
            B *= f;
          }
        }
      }
      rgb[4 * o] = R;
      rgb[4 * o + 1] = G;
      rgb[4 * o + 2] = B;
      rgb[4 * o + 3] = 255;
    }
    zPrev.set(zRow);
  }
  return { rgb, shade, up, w, h, exact: urban2 };
}
var getCase = (def) => {
  let c = built.get(def.id);
  if (!c) {
    c = { ...def.build(), style: def.id === "urban" ? "urban" : "natural" };
    built.set(def.id, c);
  }
  return c;
};
for (const def of SCENARIOS) {
  const b = document.createElement("button");
  b.className = "scn";
  b.dataset.id = def.id;
  b.setAttribute("aria-pressed", "false");
  const cv = document.createElement("canvas");
  cv.width = 184;
  cv.height = 120;
  const txt = document.createElement("div");
  const t = document.createElement("b");
  t.textContent = def.title;
  const s = document.createElement("span");
  s.textContent = def.blurb;
  txt.append(t, s);
  b.append(cv, txt);
  b.addEventListener("click", () => loadScenario(def));
  ui.cards.append(b);
}
for (const [name, s] of Object.entries(SOLVERS)) ui.solver.append(new Option(s.label, name));
setTimeout(() => {
  for (const def of SCENARIOS) {
    const c = { ...def.build(true), style: def.id === "urban" ? "urban" : "natural" }, cv = ui.cards.querySelector(`.scn[data-id="${def.id}"] canvas`);
    const t = renderTerrain(c.terrain, c.width, c.height, c.dx, null, c.style ?? "natural", c.cover);
    if (c.depth) paintWater(t, { gw: c.width, gh: c.height, f: 1, zc: c.terrain, dxm: c.dx }, c.depth, null, null, "depth", c.terrain, c.width, c.height);
    const off = new OffscreenCanvas(t.w, t.h);
    off.getContext("2d").putImageData(new ImageData(t.rgb, t.w, t.h), 0, 0);
    const ctx = cv.getContext("2d"), k = Math.max(cv.width / t.w, cv.height / t.h);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(off, (cv.width - t.w * k) / 2, (cv.height - t.h * k) / 2, t.w * k, t.h * k);
  }
}, 30);
function markCard(id) {
  for (const b of ui.cards.querySelectorAll(".scn")) b.setAttribute("aria-pressed", String(b.dataset.id === id));
}
function loadScenario(def) {
  if (running) return;
  const c = getCase(def);
  markCard(def.id);
  ui.duration.value = String(def.duration);
  for (const o of ui.solver.options) o.text = solverName(o.value) + (o.value === def.solver ? "  (recommended)" : "");
  ui.solver.value = def.solver;
  ui.title.textContent = def.title;
  ui.about.textContent = `${def.blurb} ${def.look}` + (c.rain ? ` Rain: ${c.rain.mmhr} mm/h until ${fmtT(c.rain.until_s)}.` : "");
  if (def.colour) setMode(def.colour);
  setCase(c, def.title, def);
  gauges = c.gauges.map((g) => ({ ...g, series: [] }));
  redraw();
}
function setCase(c, name, def) {
  sim?.dispose();
  sim = null;
  current = { def, c, name };
  W = c.width;
  H = c.height;
  dx = c.dx;
  aspect = c.cellAspect ?? 1;
  terrain = c.terrain;
  mask = c.mask ?? null;
  grid = identity();
  fillGrids(c);
  base = renderTerrain(terrain, W, H, dx, mask, c.style ?? "natural", c.cover, upFor(mapSize().cssW));
  gauges = [];
  flow = [];
  maxDepth = null;
  state = c.depth ? { h: c.depth, u: new Float32Array(W * H), v: new Float32Array(W * H) } : null;
  for (const el of [ui.st, ui.sh, ui.sa, ui.svol, ui.sspeed]) el.textContent = "-";
  ui.progress.style.width = "0";
  ui.progressT.textContent = "\xA0";
  ui.progressRt.textContent = "";
  ui.empty.hidden = true;
  ui.legend.hidden = false;
  ui.dlCsv.disabled = true;
  ui.dlPng.disabled = false;
  setBusy(false);
  redraw();
  log(`Loaded ${name} (${W} \xD7 ${H} cells, ${dx.toFixed(1)} m)`, "ok");
}
async function openTerrain(f) {
  if (running) return;
  try {
    log(`Reading ${f.name}\u2026`);
    const t0 = performance.now();
    const dem = prepareDEM(await readGeoTIFF(new Uint8Array(await f.arrayBuffer())));
    log(`Read and prepared in ${((performance.now() - t0) / 1e3).toFixed(1)} s`);
    markCard(null);
    ui.title.textContent = f.name;
    ui.about.textContent = `${dem.width} \xD7 ${dem.height} cells at ${dem.dx.toFixed(1)} m. Set the rain on the left, click the map to place gauges, then press Run.`;
    for (const o of ui.solver.options) o.text = solverName(o.value);
    ui.solver.value = "fluxcell";
    if (!(Number(ui.rain.value) > 0)) ui.rain.value = "50";
    setCase({
      terrain: dem.terrain,
      width: dem.width,
      height: dem.height,
      dx: dem.dx,
      mask: dem.mask,
      cellAspect: dem.cellAspect,
      inflows: [],
      inflow: null,
      gauges: []
    }, f.name, null);
  } catch (e) {
    log(`Could not read ${f.name}: ${e.message ?? e}`, "err");
  }
}
ui.file.addEventListener("change", () => {
  const f = ui.file.files?.[0];
  if (f) openTerrain(f);
});
ui.drop.addEventListener("dragover", (e) => {
  e.preventDefault();
  ui.drop.classList.add("over");
});
ui.drop.addEventListener("dragleave", () => ui.drop.classList.remove("over"));
ui.drop.addEventListener("drop", (e) => {
  e.preventDefault();
  ui.drop.classList.remove("over");
  const f = e.dataTransfer?.files?.[0];
  if (f) openTerrain(f);
});
var identity = () => ({ gw: W, gh: H, f: 1, zc: terrain, dxm: dx });
var grid = null;
var MAX_AUTO_M = 10;
var URBAN_MAX_M = 4;
var BUDGET_S = 20;
var PROBE_S = 3;
var MARGIN = 1.6;
var autoCache = /* @__PURE__ */ new Map();
function gridFactors(c) {
  const fmax = Math.max(1, Math.floor((c.style === "urban" ? URBAN_MAX_M : MAX_AUTO_M) * 1.08 / c.dx));
  const nice = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32];
  const fs = nice.filter((f) => f < fmax);
  return [...fs, fmax];
}
function coarsen(c, f) {
  if (f === 1) return c;
  const gw = Math.floor(c.width / f), gh = Math.floor(c.height / f), N = gw * gh;
  const z = new Float32Array(N), depth = c.depth ? new Float32Array(N) : void 0, mk = c.mask ? new Uint8Array(N) : void 0;
  for (let R = 0; R < gh; R++) for (let C = 0; C < gw; C++) {
    let zs = 0, n = 0, zb = 0, nb = 0, ds = 0, masked = 0;
    for (let r = R * f; r < R * f + f; r++) for (let q = C * f; q < C * f + f; q++) {
      const i = r * c.width + q;
      if (c.mask && c.mask[i]) {
        masked++;
        continue;
      }
      if (c.cover && c.cover[i] === 3) {
        zb += c.terrain[i];
        nb++;
      } else {
        zs += c.terrain[i];
        n++;
      }
      if (c.depth) ds += c.depth[i];
    }
    const k = R * gw + C;
    z[k] = nb > n ? zb / nb : n ? zs / n : zb / Math.max(1, nb);
    if (depth) depth[k] = ds / (f * f);
    if (mk) mk[k] = masked * 2 > f * f ? 1 : 0;
  }
  const cell = (p) => [Math.min(gw - 1, Math.floor(p[0] / f)), Math.min(gh - 1, Math.floor(p[1] / f))];
  return {
    ...c,
    terrain: z,
    width: gw,
    height: gh,
    dx: c.dx * f,
    depth,
    mask: mk,
    cover: void 0,
    inflows: c.inflows.map((s) => s.kind === "river" ? { ...s, from: cell(s.from), to: cell(s.to) } : { ...s, cell: cell(s.cell), radius: Math.round((s.radius ?? 0) / f) }),
    gauges: c.gauges.map((g) => {
      const [col, row] = cell([g.col, g.row]);
      return { ...g, col, row };
    })
  };
}
function gaugeCell(g, c, f) {
  const C = Math.min(c.width - 1, Math.floor(g.col / f)), R = Math.min(c.height - 1, Math.floor(g.row / f));
  if (f === 1) return [C, R];
  let best = [C, R];
  for (let r = Math.max(0, R - 1); r <= Math.min(c.height - 1, R + 1); r++) for (let q = Math.max(0, C - 1); q <= Math.min(c.width - 1, C + 1); q++)
    if (c.terrain[r * c.width + q] < c.terrain[best[1] * c.width + best[0]]) best = [q, r];
  return best;
}
async function buildSim(dev, c, solver) {
  const s = await Simulation.create(dev, {
    dem: { terrain: c.terrain, width: c.width, height: c.height, dx: c.dx, cellAspect: c.cellAspect ?? 1, mask: c.mask },
    solver,
    depth: c.depth,
    trackMaxima: true
  });
  for (const f of c.inflows) {
    if (f.kind === "river") s.addRiverInflow(f.id, f.from, f.to, f.hydrograph);
    else s.addPointInflow(f.id, f.cell, f.rate, f.radius ?? 0);
  }
  if (c.rain) s.setRain(c.rain.mmhr);
  return s;
}
async function autoFactor(dev, c, solver, total) {
  const fs = gridFactors(c), key = `${current.name}|${solver}|${total}`;
  if (autoCache.has(key)) return autoCache.get(key);
  const fc = fs[fs.length - 1], cc = coarsen(c, fc);
  const s = await buildSim(dev, cc, solver);
  try {
    await s.advance(Math.min(5, total * 5e-3));
    const t0 = performance.now(), s0 = s.t;
    let chunk = total / 200;
    while (s.t < total - 1e-9 && performance.now() - t0 < PROBE_S * 1e3) {
      const w = performance.now();
      await s.advance(Math.min(chunk, total - s.t));
      chunk *= Math.min(2, Math.max(0.5, 0.25 / Math.max(1e-3, (performance.now() - w) / 1e3)));
    }
    const done = s.t >= total - 1e-9;
    const perSimS = (performance.now() - t0) / 1e3 / Math.max(1e-6, s.t - s0) * (done ? 1 : MARGIN);
    let pick = fc;
    for (const f of fs) {
      const est = perSimS * total * (fc / f) ** 3;
      if (est <= BUDGET_S) {
        pick = f;
        break;
      }
    }
    log(`Auto grid: ${(c.dx * pick).toFixed(1)} m (on this GPU the ${(c.dx * fc).toFixed(1)} m grid runs ${(1 / perSimS).toFixed(0)}\xD7 real time)`);
    autoCache.set(key, pick);
    return pick;
  } finally {
    s.dispose();
  }
}
function fillGrids(c) {
  ui.grid.replaceChildren(new Option("Auto (fits this device)", "auto"));
  for (const f of gridFactors(c).reverse()) {
    const m = c.dx * f, cells = Math.floor(c.width / f) * Math.floor(c.height / f);
    ui.grid.append(new Option(`${m < 10 ? m.toFixed(1) : m.toFixed(0)} m  (${(cells / 1e3).toFixed(0)}k cells)${f === 1 ? ", full detail" : ""}`, String(f)));
  }
  ui.grid.value = "auto";
}
async function getDevice() {
  if (device) return device;
  device = await requestDevice();
  device.lost.then((info) => {
    log(`GPU device lost: ${info.message}`, "err");
    device = null;
  });
  return device;
}
ui.run.addEventListener("click", async () => {
  const c0 = current.c;
  if (!c0 || running) return;
  running = true;
  stopAsked = false;
  setBusy(true);
  ui.dlCsv.disabled = true;
  try {
    const dev = await getDevice();
    sim?.dispose();
    sim = null;
    const solver = ui.solver.value || "fluxcell";
    duration = Math.max(0, Number(ui.duration.value));
    if (ui.grid.value === "auto") log("Timing this GPU to choose the model grid\u2026");
    const f = ui.grid.value === "auto" ? await autoFactor(dev, c0, solver, duration) : Number(ui.grid.value);
    const c = coarsen(c0, f);
    grid = { gw: c.width, gh: c.height, f, zc: c.terrain, dxm: c.dx };
    sim = await buildSim(dev, c, solver);
    for (const g of gauges) g.series = [];
    log(`Model grid ${c.width} \xD7 ${c.height} at ${c.dx.toFixed(1)} m${f > 1 ? ` (drawn on the ${c0.dx.toFixed(1)} m terrain)` : ""}, solver ${solverName(sim.solver)}`);
    if (current.def && solver !== current.def.solver) log(`Recommended for this scenario: ${solverName(current.def.solver)}`, "warn");
    const extra = Math.max(0, Number(ui.rain.value) || 0), sRain = c.rain ?? null;
    const rainNow = (t) => (sRain && t < sRain.until_s ? sRain.mmhr : 0) + extra;
    let rainOn = rainNow(0);
    sim.setRain(rainOn);
    let active = c.width * c.height;
    if (c.mask) {
      active = 0;
      for (const m of c.mask) if (!m) active++;
    }
    const cellA = c.dx * c.dx, area = active * cellA;
    const inflowAt = (t) => (c.inflow ? c.inflow(t) - (sRain && t < sRain.until_s ? sRain.mmhr / 36e5 * c0.width * c0.height * c0.dx * c0.dx : 0) : 0) + rainNow(t) / 36e5 * area;
    const knownInflow = !!c.inflow || extra > 0;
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
      const took = (performance.now() - w0) / 1e3;
      const tA = performance.now();
      chunk = Math.max(0.05, Math.min(duration / 60, chunk * Math.min(2, Math.max(0.5, FRAME_S / Math.max(1e-3, took)))));
      const t = sim.t, rate = rainNow(t);
      if (rate !== rainOn) {
        sim.setRain(rate);
        rainOn = rate;
        log(`Rain ${rate > 0 ? `now ${rate} mm/h` : "stopped"} at ${fmtT(t)}`);
      }
      state = await sim.readState();
      if (mode === "max" || sim.t >= duration - 1e-9) maxDepth = (await sim.maxima()).depth;
      if (gauges.length) {
        const s = await sim.sample(gauges.map((g) => gaugeCell(g, c, f)));
        gauges.forEach((g, k) => g.series.push([t, s[k].h]));
      }
      const tR = performance.now();
      let vol = 0, wet = 0, hmax = 0;
      for (const d of state.h) if (d > 0) {
        vol += d;
        if (d > 0.05) wet++;
        if (d > hmax) hmax = d;
      }
      vol *= cellA;
      const n = 8, hh = (t - tPrev) / n;
      let vin = 0;
      for (let k = 0; k < n; k++) vin += inflowAt(tPrev + (k + 0.5) * hh) * hh;
      flow.push({ t, inflow: inflowAt(t), outflow: Math.max(0, (vin - (vol - vPrev)) / Math.max(1e-9, t - tPrev)), volume: vol });
      vPrev = vol;
      tPrev = t;
      const wall = (performance.now() - wall0) / 1e3, rt = wall > 0 ? t / wall : 0;
      ui.st.textContent = fmtT(t);
      ui.sh.textContent = `${hmax.toFixed(2)} m`;
      ui.sa.textContent = fmtA(wet * cellA);
      ui.svol.textContent = fmtV(vol);
      ui.sspeed.textContent = rt ? `${rt.toFixed(rt < 10 ? 1 : 0)}\xD7 real time` : "-";
      ui.progress.style.width = `${Math.min(100, 100 * t / duration)}%`;
      ui.progressT.textContent = `${fmtT(t)} of ${fmtT(duration)}`;
      ui.progressRt.textContent = rt ? `${rt.toFixed(rt < 10 ? 1 : 0)}\xD7 real time` : "";
      const tD0 = performance.now();
      redraw(knownInflow);
      timing.push({ adv: tA - w0, read: tR - tA, draw: performance.now() - tD0, step });
      if (timing.length > 500) timing.shift();
      await nextFrame();
    }
    maxDepth = (await sim.maxima()).depth;
    redraw(knownInflow);
    log(stopAsked ? `Stopped at ${fmtT(sim.t)}` : `Done: ${fmtT(sim.t)} simulated in ${((performance.now() - wall0) / 1e3).toFixed(1)} s`, stopAsked ? "" : "ok");
    ui.dlCsv.disabled = !gauges.length;
  } catch (e) {
    log(`Run failed: ${e.message ?? e}`, "err");
    console.error(e);
  } finally {
    running = false;
    setBusy(false);
  }
});
async function volumeNow(cellA) {
  const h = await sim.readDepth();
  let v = 0;
  for (const d of h) if (d > 0) v += d;
  return v * cellA;
}
ui.stop.addEventListener("click", () => {
  stopAsked = true;
});
ui.dlCsv.addEventListener("click", () => {
  const ts = [...new Set(gauges.flatMap((g) => g.series.map((s) => s[0])))].sort((a, b) => a - b);
  const rows = [["t_s", ...gauges.map((g) => `"${g.label} depth_m"`)].join(",")];
  for (const t of ts) rows.push([t, ...gauges.map((g) => g.series.find((s) => s[0] === t)?.[1] ?? "")].join(","));
  save(new Blob([rows.join("\n")], { type: "text/csv" }), "gauges.csv");
});
ui.dlPng.addEventListener("click", () => ui.map.toBlob((b) => b && save(b, `map-${mode}.png`)));
function cellAt(ev) {
  const rect = ui.map.getBoundingClientRect();
  const col = Math.floor((ev.clientX - rect.left) / rect.width * W), row = Math.floor((ev.clientY - rect.top) / rect.height * H);
  return col >= 0 && col < W && row >= 0 && row < H ? { col, row, i: row * W + col } : null;
}
ui.map.addEventListener("mousemove", (ev) => {
  const c = cellAt(ev);
  if (!c || !terrain) {
    ui.tip.style.display = "none";
    return;
  }
  const g = grid ?? identity(), gi = Math.min(g.gh - 1, Math.floor(c.row / g.f)) * g.gw + Math.min(g.gw - 1, Math.floor(c.col / g.f));
  const ok = !!state && state.h.length === g.gw * g.gh;
  const h = ok ? state.h[gi] : 0, u = ok ? state.u[gi] : 0, v = ok ? state.v[gi] : 0, z = terrain[c.i];
  const lines = [`<b>${(c.col * dx).toFixed(0)} m, ${(c.row * dx * aspect).toFixed(0)} m</b>`, `ground ${z.toFixed(2)} m`];
  if (h > 1e-3) lines.push(`depth <b>${h.toFixed(2)} m</b>, level ${(z + h).toFixed(2)} m`, `speed ${Math.hypot(u, v).toFixed(2)} m/s`);
  else lines.push("dry");
  if (maxDepth && maxDepth.length === g.gw * g.gh && maxDepth[gi] > 1e-3) lines.push(`max depth ${maxDepth[gi].toFixed(2)} m`);
  ui.tip.innerHTML = lines.join("<br>");
  const wr = ui.wrap.getBoundingClientRect();
  let x = ev.clientX - wr.left + 14, y = ev.clientY - wr.top + 14;
  ui.tip.style.display = "block";
  if (x + ui.tip.offsetWidth > wr.width - 8) x -= ui.tip.offsetWidth + 28;
  if (y + ui.tip.offsetHeight > wr.height - 8) y -= ui.tip.offsetHeight + 28;
  ui.tip.style.left = `${x}px`;
  ui.tip.style.top = `${y}px`;
});
ui.map.addEventListener("mouseleave", () => {
  ui.tip.style.display = "none";
});
ui.map.addEventListener("click", (ev) => {
  const c = cellAt(ev);
  if (!c || !terrain) return;
  const g = { col: c.col, row: c.row, label: `gauge ${gauges.length + 1}`, series: [] };
  gauges.push(g);
  log(`Placed ${g.label} at ${(c.col * dx).toFixed(0)} m, ${(c.row * dx * aspect).toFixed(0)} m${running ? "" : " (recorded from the next run)"}`);
  redraw();
});
ui.clear.addEventListener("click", () => {
  gauges = [];
  redraw();
});
function setMode(m) {
  mode = m;
  for (const b of ui.colour.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.mode === m));
}
ui.colour.addEventListener("click", (ev) => {
  const m = ev.target.closest("button")?.dataset.mode;
  if (m) {
    setMode(m);
    redraw();
  }
});
var GAUGE_COLORS = ["#e8590c", "#0ca678", "#7048e8", "#d6336c", "#1098ad", "#f59f00"];
var gridCanvas = document.createElement("canvas");
function paintWater(b, g, h, mx, vel, m, z, zw, zh) {
  const field = m === "max" ? mx : h;
  const { gw, gh, zc } = g;
  if (!field || field.length !== gw * gh || m === "speed" && !vel) return { lo: 0, hi: 1 };
  const N = field.length, wetTol = 0.01, val = new Float32Array(N);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < N; i++) {
    if (!(field[i] > wetTol)) continue;
    const v = m === "speed" ? Math.hypot(vel.u[i], vel.v[i]) : m === "wse" ? zc[i] + field[i] : field[i];
    val[i] = v;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!(hi > lo)) {
    lo = m === "wse" ? lo - 1 : 0;
    hi = m === "wse" ? lo + 2 : Math.max(0.1, hi);
  }
  if (m !== "wse") lo = 0;
  if (m === "depth" || m === "max") hi = Math.max(hi, 2);
  const stops = LAYER[m].stops, { rgb, shade, up, w, h: ph } = b, sqrtScale = m === "depth" || m === "max";
  const k = up * g.f, cx = Math.max(0, gw - 2), cy = Math.max(0, gh - 2), sx = gw > 1 ? 1 : 0, sy = gh > 1 ? gw : 0;
  for (let py = 0; py < ph; py++) {
    const fy = Math.min(gh - 1, Math.max(0, (py + 0.5) / k - 0.5)), r0 = Math.min(cy, Math.floor(fy)), ty = fy - r0;
    const zr = Math.min(zh - 1, Math.floor(py / up));
    for (let px = 0; px < w; px++) {
      const fx = Math.min(gw - 1, Math.max(0, (px + 0.5) / k - 0.5)), c0 = Math.min(cx, Math.floor(fx)), tx = fx - c0;
      const i = r0 * gw + c0, w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
      let s = 0, sv = 0, ws = 0;
      if (field[i] > wetTol) {
        s += (zc[i] + field[i]) * w00;
        sv += val[i] * w00;
        ws += w00;
      }
      if (field[i + sx] > wetTol) {
        s += (zc[i + sx] + field[i + sx]) * w10;
        sv += val[i + sx] * w10;
        ws += w10;
      }
      if (field[i + sy] > wetTol) {
        s += (zc[i + sy] + field[i + sy]) * w01;
        sv += val[i + sy] * w01;
        ws += w01;
      }
      if (field[i + sy + sx] > wetTol) {
        s += (zc[i + sy + sx] + field[i + sy + sx]) * w11;
        sv += val[i + sy + sx] * w11;
        ws += w11;
      }
      if (ws < 0.2) continue;
      const ground = b.exact || up === 1 ? z[zr * zw + Math.min(zw - 1, Math.floor(px / up))] : bilinear(z, zw, zh, up, px, py);
      const d = s / ws - ground;
      if (!(d > wetTol)) continue;
      const v = sv / ws;
      const tt = (v - lo) / (hi - lo), [R, G, B] = ramp(stops, sqrtScale ? Math.sqrt(Math.max(0, tt)) : tt);
      const o = py * w + px, a = Math.min(0.92, 0.55 + 0.37 * Math.sqrt(Math.min(1, d / 0.4))), kk = 0.9 + 0.12 * Math.min(1, shade[o]);
      rgb[4 * o] = rgb[4 * o] * (1 - a) + a * R * kk;
      rgb[4 * o + 1] = rgb[4 * o + 1] * (1 - a) + a * G * kk;
      rgb[4 * o + 2] = rgb[4 * o + 2] * (1 - a) + a * B * kk;
    }
  }
  return { lo, hi };
}
function drawMap() {
  if (!base || !terrain) return;
  const img = { ...base, rgb: new Uint8ClampedArray(base.rgb) };
  const range = paintWater(img, grid ?? identity(), state?.h ?? null, maxDepth, state, mode, terrain, W, H);
  gridCanvas.width = img.w;
  gridCanvas.height = img.h;
  gridCanvas.getContext("2d").putImageData(new ImageData(img.rgb, img.w, img.h), 0, 0);
  const dpr = window.devicePixelRatio || 1, { cssW, cssH } = mapSize();
  ui.map.width = Math.round(cssW * dpr);
  ui.map.height = Math.round(cssH * dpr);
  ui.map.style.width = `${cssW}px`;
  ui.map.style.height = `${cssH}px`;
  const ctx = ui.map.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(gridCanvas, 0, 0, cssW, cssH);
  const sx = cssW / W, sy = cssH / H;
  const line = (x0, y0, x1, y1, col, wd) => {
    ctx.lineCap = "butt";
    ctx.strokeStyle = col;
    ctx.lineWidth = wd;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  };
  if (!sim || sim.t === 0) for (const f2 of current.c?.features ?? []) {
    const [x0, y0] = [(f2.from[0] + 0.5) * sx, (f2.from[1] + 0.5) * sy], [x1, y1] = [(f2.to[0] + 0.5) * sx, (f2.to[1] + 0.5) * sy];
    line(x0, y0, x1, y1, "#ffffff", 6);
    line(x0, y0, x1, y1, "#1f2937", 3.5);
    label(ctx, "dam, removed at t = 0", (x0 + x1) / 2, Math.min(y0, y1) - 11, "center");
  }
  for (const f2 of current.c?.inflows ?? []) {
    if (f2.kind === "river") {
      const [x0, y0] = [(f2.from[0] + 0.5) * sx, (f2.from[1] + 0.5) * sy], [x1, y1] = [(f2.to[0] + 0.5) * sx, (f2.to[1] + 0.5) * sy];
      line(x0, y0, x1, y1, "#ffffff", 5);
      line(x0, y0, x1, y1, "#1d4ed8", 3);
      const vertical = Math.abs(y1 - y0) > Math.abs(x1 - x0);
      label(ctx, "inflow", vertical ? Math.max(x0, x1) + 8 : (x0 + x1) / 2, vertical ? (y0 + y1) / 2 : Math.max(y0, y1) + 12, vertical ? "left" : "center");
    } else {
      const x = (f2.cell[0] + 0.5) * sx, y = (f2.cell[1] + 0.5) * sy;
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(x, y, 5.5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillStyle = "#1d4ed8";
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, 2 * Math.PI);
      ctx.fill();
      label(ctx, "spring", x + 9, y, "left");
    }
  }
  gauges.forEach((g, k) => {
    const x = (g.col + 0.5) * sx, y = (g.row + 0.5) * sy;
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(x, y, 5.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = GAUGE_COLORS[k % GAUGE_COLORS.length];
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, 2 * Math.PI);
    ctx.fill();
    label(ctx, String(k + 1), x + 9, y, "left");
  });
  const metres = niceStep(W * dx * 0.18, 1), px = metres / dx * sx, bx = cssW - px - 16, by = cssH - 14;
  line(bx, by, bx + px, by, "rgba(255,255,255,.9)", 5);
  line(bx, by, bx + px, by, "#111827", 2);
  label(ctx, metres >= 1e3 ? `${metres / 1e3} km` : `${metres} m`, bx + px / 2, by - 10, "center");
  const L = LAYER[mode];
  ui.legendTitle.textContent = `${L.title} (${L.unit})`;
  ui.legendBar.style.background = rampCss(L.stops);
  const mid = mode === "depth" || mode === "max" ? range.lo + (range.hi - range.lo) * 0.25 : (range.lo + range.hi) / 2;
  const f = (v) => mode === "wse" ? v.toFixed(1) : v < 10 ? v.toFixed(2) : v.toFixed(1);
  ui.legendTicks.innerHTML = `<span>${f(range.lo)}</span><span>${f(mid)}</span><span>${f(range.hi)}</span>`;
  ui.badgeT.textContent = sim ? fmtClock(sim.t) : "0:00:00";
}
function mapSize() {
  const aw = ui.wrap.clientWidth, ah = window.innerWidth <= 1e3 ? Infinity : ui.wrap.clientHeight;
  const k = Math.min(aw / W, ah / (H * aspect));
  return { cssW: Math.max(1, Math.floor(W * k)), cssH: Math.max(1, Math.floor(H * aspect * k)) };
}
function label(ctx, text, x, y, align) {
  ctx.font = "600 11.5px system-ui, sans-serif";
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  const w = ctx.measureText(text).width, dpr = window.devicePixelRatio || 1, cw = ctx.canvas.width / dpr, ch = ctx.canvas.height / dpr;
  const left = align === "left" ? x : align === "center" ? x - w / 2 : x - w;
  x += Math.min(0, cw - 6 - (left + w)) + Math.max(0, 6 - left);
  y = Math.min(ch - 9, Math.max(9, y));
  ctx.lineJoin = "round";
  ctx.lineWidth = 3.5;
  ctx.strokeStyle = "rgba(255,255,255,.92)";
  ctx.strokeText(text, x, y);
  ctx.fillStyle = "#111827";
  ctx.fillText(text, x, y);
}
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
var charts = /* @__PURE__ */ new Map();
function plot(cv, series, unit, empty) {
  const prev = charts.get(cv);
  charts.set(cv, { series, unit, hover: prev?.hover ?? null });
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "11.5px system-ui, sans-serif";
  const muted = css("--muted"), line = css("--line"), ink = css("--ink");
  if (!series.some((s) => s.pts.length > 1)) {
    ctx.fillStyle = muted;
    ctx.textAlign = "center";
    ctx.fillText(empty, w / 2, h / 2);
    return;
  }
  let t1 = 0, y1 = 0;
  for (const s of series) for (const [t, y] of s.pts) {
    t1 = Math.max(t1, t);
    y1 = Math.max(y1, y);
  }
  t1 = Math.max(t1, duration || 0, 1e-6);
  const ys = niceStep(y1 || 1, 4);
  y1 = Math.max(ys, Math.ceil(y1 * 1.05 / ys) * ys);
  const tUnit = t1 > 7200 ? 3600 : t1 > 180 ? 60 : 1, tLabel = tUnit === 3600 ? "h" : tUnit === 60 ? "min" : "s";
  const ts = niceStep(t1 / tUnit, 6) * tUnit;
  const L = 48, R = 12, T2 = 10, B = 26, X = (t) => L + t / t1 * (w - L - R), Y = (y) => h - B - y / y1 * (h - T2 - B);
  ctx.strokeStyle = line;
  ctx.lineWidth = 1;
  ctx.fillStyle = muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let y = 0; y <= y1 + 1e-9; y += ys) {
    ctx.beginPath();
    ctx.moveTo(L, Math.round(Y(y)) + 0.5);
    ctx.lineTo(w - R, Math.round(Y(y)) + 0.5);
    ctx.stroke();
    ctx.fillText(`${+y.toPrecision(3)}`, L - 8, Y(y));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let t = 0; t <= t1 + 1e-9; t += ts) ctx.fillText(`${+(t / tUnit).toPrecision(3)}`, X(t), h - B + 7);
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(unit, 4, 0);
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText(tLabel, w - R, h - 1);
  for (const s of series) {
    if (s.pts.length < 2) continue;
    if (s.fill) {
      const g = ctx.createLinearGradient(0, T2, 0, h - B);
      g.addColorStop(0, s.color + "30");
      g.addColorStop(1, s.color + "00");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.moveTo(X(s.pts[0][0]), Y(0));
      for (const [t, y] of s.pts) ctx.lineTo(X(t), Y(y));
      ctx.lineTo(X(s.pts[s.pts.length - 1][0]), Y(0));
      ctx.closePath();
      ctx.fill();
    }
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.75;
    ctx.lineJoin = "round";
    ctx.setLineDash(s.dash ?? []);
    ctx.beginPath();
    s.pts.forEach(([t, y], j) => j ? ctx.lineTo(X(t), Y(y)) : ctx.moveTo(X(t), Y(y)));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  const hv = charts.get(cv).hover;
  if (hv !== null && hv >= L && hv <= w - R) {
    const t = (hv - L) / (w - L - R) * t1;
    ctx.strokeStyle = muted;
    ctx.globalAlpha = 0.6;
    ctx.beginPath();
    ctx.moveTo(hv + 0.5, T2);
    ctx.lineTo(hv + 0.5, h - B);
    ctx.stroke();
    ctx.globalAlpha = 1;
    const rows = [];
    for (const s of series) {
      if (!s.pts.length) continue;
      let best = s.pts[0];
      for (const p of s.pts) if (Math.abs(p[0] - t) < Math.abs(best[0] - t)) best = p;
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(X(best[0]), Y(best[1]), 3.5, 0, 2 * Math.PI);
      ctx.fill();
      rows.push([s.label, `${best[1].toPrecision(3)} ${unit}`, rows.length]);
    }
    const bw = 170, bh = 20 + 16 * rows.length, bx = hv + 12 + bw > w ? hv - bw - 12 : hv + 12;
    ctx.fillStyle = css("--panel");
    ctx.strokeStyle = css("--line-2");
    roundRect(ctx, bx + 0.5, T2 + 4.5, bw, bh, 3);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = ink;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.font = "600 11.5px system-ui, sans-serif";
    ctx.fillText(fmtT(t), bx + 9, T2 + 10);
    ctx.font = "11.5px system-ui, sans-serif";
    rows.forEach(([lab, val], k) => {
      ctx.fillStyle = series[k]?.color ?? ink;
      ctx.fillRect(bx + 9, T2 + 31 + 16 * k, 8, 3);
      ctx.fillStyle = ink;
      ctx.fillText(lab.length > 16 ? lab.slice(0, 15) + "\u2026" : lab, bx + 22, T2 + 26 + 16 * k);
      ctx.textAlign = "right";
      ctx.fillText(val, bx + bw - 9, T2 + 26 + 16 * k);
      ctx.textAlign = "left";
    });
  }
}
for (const cv of [ui.chartG, ui.chartF]) {
  cv.addEventListener("mousemove", (ev) => {
    const c = charts.get(cv);
    if (!c) return;
    c.hover = ev.offsetX;
    plot(cv, c.series, c.unit, "");
  });
  cv.addEventListener("mouseleave", () => {
    const c = charts.get(cv);
    if (!c) return;
    c.hover = null;
    plot(cv, c.series, c.unit, "");
  });
}
function keys(el, items) {
  el.replaceChildren(...items.map((it) => {
    const s = document.createElement("span"), i = document.createElement("i");
    i.style.background = it.dash ? `repeating-linear-gradient(90deg, ${it.color} 0 4px, transparent 4px 7px)` : it.color;
    s.append(i, it.label);
    return s;
  }));
}
function drawGauges() {
  const series = gauges.map((g, k) => ({ pts: g.series, color: GAUGE_COLORS[k % GAUGE_COLORS.length], fill: true, label: `${k + 1}. ${g.label}` }));
  plot(ui.chartG, series, "m", gauges.length ? "Gauge depths appear here while the model runs" : "Click the map to place a gauge");
  keys(ui.keysG, series.map((s) => ({ label: s.label, color: s.color })));
}
function drawFlow(knownInflow) {
  const accent = css("--accent"), muted = css("--muted");
  if (knownInflow) {
    ui.chartFTitle.textContent = "Flow";
    ui.chartFSub.textContent = "Water entering, and leaving through the edges (from the water balance)";
    const s = [
      { pts: flow.map((f) => [f.t, f.inflow]), color: muted, dash: [5, 4], label: "inflow" },
      { pts: flow.slice(1).map((f) => [f.t, f.outflow]), color: accent, fill: true, label: "outflow" }
    ];
    plot(ui.chartF, s, "m\xB3/s", "Inflow and outflow appear here while the model runs");
    keys(ui.keysF, [{ label: "inflow", color: muted, dash: true }, { label: "outflow", color: accent }]);
  } else {
    ui.chartFTitle.textContent = "Water in the model";
    ui.chartFSub.textContent = "Stored volume";
    plot(ui.chartF, [{ pts: flow.map((f) => [f.t, f.volume]), color: accent, fill: true, label: "volume" }], "m\xB3", "The stored volume appears here while the model runs");
    keys(ui.keysF, [{ label: "volume", color: accent }]);
  }
}
function redraw(knownInflow = !!current.c?.inflow) {
  drawMap();
  drawGauges();
  drawFlow(knownInflow);
}
var lastW = 0;
window.addEventListener("resize", () => {
  const cw = terrain ? mapSize().cssW : 0;
  if (current.c && terrain && Math.abs(cw - lastW) > 80) {
    lastW = cw;
    const up = upFor(cw);
    if (!base || up !== base.up) base = renderTerrain(terrain, W, H, dx, mask, current.c.style ?? "natural", current.c.cover, up);
  }
  redraw();
});
(async () => {
  const gpu = navigator.gpu;
  const adapter = gpu ? await gpu.requestAdapter().catch(() => null) : null;
  if (adapter) {
    ui.gpuPill.classList.add("ok");
    const info = adapter.info ?? {};
    ui.gpuText.textContent = `WebGPU: ${info.description || info.vendor || "ready"}`;
  } else {
    ui.gpuPill.classList.add("bad");
    ui.gpuText.textContent = "No WebGPU in this browser (use a recent Chrome or Edge)";
    log("This browser has no WebGPU (use a recent Chrome or Edge).", "warn");
  }
})();
log("Pick a scenario on the left, or drop a GeoTIFF terrain.");
redraw();
window.playground = { get sim() {
  return sim;
}, get maxDepth() {
  return maxDepth;
}, get flow() {
  return flow;
}, get state() {
  return state;
}, get gauges() {
  return gauges;
}, timing };
//# sourceMappingURL=main.js.map