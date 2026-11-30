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
