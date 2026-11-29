// kinematic-wave-upwind.wgsl: kinematic wave for steep terrain, dh/dt + div(q) = S with Manning discharge driven by
// the bed slope, q = h^(5/3) sqrt(Sb) / n, first-order upwind (the higher bed gives the water). Water in a hollow or on
// flat ground stays put: the kinematic wave has no surface-slope term.
//
// Mass: each face flux is computed by both cells it separates, from the same inputs, so what one cell loses its
// neighbour gains. A face moves at most a quarter of its donor cell's water per substep (positivity). There is no
// division by depth or slope.
// Time step: the CFL step of the reduced wave speed |u| + sqrt(g h) (params.alphaMax), which bounds the kinematic
// celerity 5/3 u.
//
// Bindings (shared layout): 0 params (dt, dx, width, height, gravity, diffusion, minHeight, -, -, uniform rain
// [m/s], -, max wave speed), 1 terrain [m], 2 depth in, 3 depth out [m], 4/5 velX/velY (cell velocity [m/s]),
// 6 Manning n, 7 cell mask (0 active; 2 excluded: open boundary, kept dry).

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
const EDGE_SLOPE: f32 = 0.01;   // an excluded neighbour sits this slope below: water drains out of the domain there

fn stepDt() -> f32 {
    let a = params.alphaMax;
    return select(params.dt, min(params.dt, 0.45 * params.dx / (a + 1e-8)), a > 1e-8);
}
fn nOf(i: u32) -> f32 { let n = manningMap[i]; return select(0.035, n, n > 0.001); }

// Discharge [m2/s] through the face between L and R, positive from L to R.
fn face(iL: u32, iR: u32, dt: f32) -> f32 {
    let offL = cellMask[iL] == 2u;
    let offR = cellMask[iR] == 2u;
    if offL && offR { return 0.0; }
    var zL = terrain[iL]; var zR = terrain[iR];
    var hL = max(water_in[iL], 0.0); var hR = max(water_in[iR], 0.0);
    if offL { zL = zR - EDGE_SLOPE * params.dx; hL = 0.0; }
    if offR { zR = zL - EDGE_SLOPE * params.dx; hR = 0.0; }
    if zL == zR { return 0.0; }
    let fromL = zL > zR;
    let hd = select(hR, hL, fromL);
    if hd <= params.minHeight { return 0.0; }
    let nd = select(select(nOf(iR), nOf(iL), offR), select(nOf(iL), nOf(iR), offL), fromL);
    let S = abs(zL - zR) / params.dx;
    let q = exp2((5.0 / 3.0) * log2(hd)) * sqrt(S) / nd;
    let qd = min(q, 0.25 * hd * params.dx / dt);
    return select(-qd, qd, fromL);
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
        water_out[i] = 0.0; velX[i] = 0.0; velY[i] = 0.0;
        return;
    }
    let dt = stepDt();
    let qE = face(i, i + 1u, dt);
    let qW = face(i - 1u, i, dt);
    let qS = face(i, i + w, dt);
    let qN = face(i - w, i, dt);
    let H = max(water_in[i], 0.0);
    let newH = min(max(H + dt / params.dx * (qW - qE + qN - qS), 0.0) + params.source_rate * dt, MAX_DEPTH);
    water_out[i] = newH;
    let hv = max(newH, 0.05);
    velX[i] = select(0.0, clamp(0.5 * (qW + qE) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
    velY[i] = select(0.0, clamp(0.5 * (qN + qS) / hv, -MAX_VEL, MAX_VEL), newH > params.minHeight);
}
