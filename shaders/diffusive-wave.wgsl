// diffusive-wave.wgsl: diffusive (zero-inertia) wave. Water moves down the water-surface gradient between the four
// neighbours, explicit, with each face's transfer limited to keep the scheme stable and mass conserving. velX/velY
// hold the net depth flux [m per substep].
//
// Bindings (shared layout): 0 params (dt, dx, width, height, gravity, diffusion, minHeight, -, -, uniform rain
// [m/s], ping-pong index, max wave speed), 1 terrain [m], 2 depth in, 3 depth out [m], 4/5 velX/velY, 6 Manning n,
// 7 cell mask (0 active; 2 excluded: treated as an open boundary and kept dry).

struct Params {
    dt: f32,
    dx: f32,
    width: f32,
    height: f32,
    diffusion: f32,
    gravity: f32,
    minHeight: f32,
    source_x: f32,
    source_y: f32,
    source_rate: f32
}

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read> terrain : array<f32>;
@group(0) @binding(2) var<storage, read> water_in : array<f32>;
@group(0) @binding(3) var<storage, read_write> water_out : array<f32>;
@group(0) @binding(4) var<storage, read_write> velX : array<f32>;
@group(0) @binding(5) var<storage, read_write> velY : array<f32>;
@group(0) @binding(7) var<storage, read> cellMask : array<u32>;

const MAX_VEL_DW2 : f32 = 10.0;


fn getIdx(x: u32, y: u32) -> u32 {
    let w = u32(params.width);
    return y * w + x;
}

fn limitedDiff(surfaceDiff: f32, hHere: f32, hThere: f32) -> f32 {
    return select(-min(-surfaceDiff, hThere), min(surfaceDiff, hHere), surfaceDiff > 0.0);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let w = u32(params.width);
    let h = u32(params.height);

    if x >= w || y >= h {
        return;
    }

    let idx = getIdx(x, y);

    if cellMask[idx] == 2u {
        water_out[idx] = 0.0;
        velX[idx] = 0.0;
        velY[idx] = 0.0;
        return;
    }

    let H = water_in[idx];
    let B = terrain[idx];

    let rainfall = params.source_rate * params.dt;

    let _he = select(0.0, water_in[getIdx(min(x + 1u, w - 1u), y)], x + 1u < w);
    let _hw = select(0.0, water_in[getIdx(max(x, 1u) - 1u, y)], x > 0u);
    let _hs = select(0.0, water_in[getIdx(x, min(y + 1u, h - 1u))], y + 1u < h);
    let _hn = select(0.0, water_in[getIdx(x, max(y, 1u) - 1u)], y > 0u);
    if H < params.minHeight && _he < params.minHeight && _hw < params.minHeight
                            && _hn < params.minHeight && _hs < params.minHeight {
        let isEdge = x == 0u || x == w - 1u || y == 0u || y == h - 1u || cellMask[idx] == 2u;
        water_out[idx] = select(max(H + rainfall, 0.0), 0.0, isEdge);
        velX[idx] = 0.0;
        velY[idx] = 0.0;
        return;
    }

    var flux = 0.0;
    var flow_e = 0.0;
    var flow_w = 0.0;
    var flow_s = 0.0;
    var flow_n = 0.0;

    if x + 1u < w && cellMask[getIdx(x + 1u, y)] != 2u {
        let idx_r = getIdx(x + 1u, y);
        let H_r = water_in[idx_r];
        let B_r = terrain[idx_r];
        let surface_diff = (H + B) - (H_r + B_r);

        let flow = params.diffusion * limitedDiff(surface_diff, H, H_r) / (params.dx * params.dx);
        flux += flow;
        flow_e = flow;
    } else {
        let flow = params.diffusion * H / (params.dx * params.dx);
        flux += flow;
        flow_e = flow;
    }

    if x > 0u && cellMask[getIdx(x - 1u, y)] != 2u {
        let idx_l = getIdx(x - 1u, y);
        let H_l = water_in[idx_l];
        let B_l = terrain[idx_l];
        let surface_diff = (H + B) - (H_l + B_l);

        let flow = params.diffusion * limitedDiff(surface_diff, H, H_l) / (params.dx * params.dx);
        flux += flow;
        flow_w = flow;
    } else {
        let flow = params.diffusion * H / (params.dx * params.dx);
        flux += flow;
        flow_w = flow;
    }

    if y + 1u < h && cellMask[getIdx(x, y + 1u)] != 2u {
        let idx_d = getIdx(x, y + 1u);
        let H_d = water_in[idx_d];
        let B_d = terrain[idx_d];
        let surface_diff = (H + B) - (H_d + B_d);

        let flow = params.diffusion * limitedDiff(surface_diff, H, H_d) / (params.dx * params.dx);
        flux += flow;
        flow_s = flow;
    } else {
        let flow = params.diffusion * H / (params.dx * params.dx);
        flux += flow;
        flow_s = flow;
    }

    if y > 0u && cellMask[getIdx(x, y - 1u)] != 2u {
        let idx_u = getIdx(x, y - 1u);
        let H_u = water_in[idx_u];
        let B_u = terrain[idx_u];
        let surface_diff = (H + B) - (H_u + B_u);

        let flow = params.diffusion * limitedDiff(surface_diff, H, H_u) / (params.dx * params.dx);
        flux += flow;
        flow_n = flow;
    } else {
        let flow = params.diffusion * H / (params.dx * params.dx);
        flux += flow;
        flow_n = flow;
    }

    var H_new = H - flux * params.dt + rainfall;

    if x == u32(params.source_x) && y == u32(params.source_y) {
    }

    var H_final = clamp(H_new, 0.0, 200.0);

    var velXOut = clamp((flow_e - flow_w) * params.dt, -MAX_VEL_DW2, MAX_VEL_DW2);
    var velYOut = clamp((flow_s - flow_n) * params.dt, -MAX_VEL_DW2, MAX_VEL_DW2);

    if x == 0u || x == w - 1u || y == 0u || y == h - 1u || cellMask[idx] == 2u {
        H_final = 0.0;
        velXOut = 0.0;
        velYOut = 0.0;
    }

    water_out[idx] = H_final;
    velX[idx] = velXOut;
    velY[idx] = velYOut;
}
