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

// The x face `d` faces along from the east face of cell j (column c); the face itself at the grid ends.
fn qx(base: u32, j: u32, c: u32, d: i32) -> f32 {
    let w = u32(params.width);
    if d < 0 { return select(faceQ[base + j], faceQ[base + j - 1u], c > 0u); }
    return select(faceQ[base + j], faceQ[base + j + 1u], c + 2u < w);
}
// The y face `d` faces along from the south face of cell j (row r).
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
