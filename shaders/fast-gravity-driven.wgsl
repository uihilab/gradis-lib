// fast-gravity-driven.wgsl: slope-proportional transfer. Each cell distributes water to its lower neighbours in
// proportion to the surface drop, limited so no cell drains below zero. A fast routing scheme for filling and
// spilling terrain; velX/velY hold the net depth flux (two ping-pong slots).
//
// Bindings (shared layout): 0 params (dt, dx, width, height, gravity, diffusion, minHeight, -, -, uniform rain
// [m/s], ping-pong index, max wave speed), 1 terrain [m], 2 depth in, 3 depth out [m], 4/5 velX/velY, 6 Manning n,
// 7 cell mask (0 active; 2 excluded: treated as an open boundary and kept dry).

struct Params {
    dt: f32,
    dx: f32,
    width: f32,
    height: f32,
    gravity: f32,
    diffusion: f32,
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


fn getIdx(x: i32, y: i32) -> i32 {
    let w = i32(params.width);
    let h = i32(params.height);
    return clamp(y,0,h-1) * w + clamp(x,0,w-1);
}

const MAX_DEPTH_FG : f32 = 500.0;
const MAX_VEL_FG   : f32 = 50.0;

@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {

    let x = i32(id.x);
    let y = i32(id.y);
    let w = i32(params.width);
    let h = i32(params.height);

    if x >= w || y >= h { return; }

    let idx = getIdx(x, y);

    if cellMask[idx] == 2u {
        water_out[idx] = 0.0;
        velX[idx] = 0.0;
        velY[idx] = 0.0;
        return;
    }

    let B = terrain[idx];
    var H = max(water_in[idx], 0.0);
    let surface = B + H;

    let neighbors = array<vec2<i32>,4>(
        vec2<i32>(1,0),
        vec2<i32>(-1,0),
        vec2<i32>(0,1),
        vec2<i32>(0,-1)
    );

    var deltas = array<f32,4>(0.0, 0.0, 0.0, 0.0);
    var totalSlope = 0.0;

    for (var n=0u; n<4u; n++) {
        let nx = x + neighbors[n].x;
        let ny = y + neighbors[n].y;
        if nx < 0 || ny < 0 || nx >= w || ny >= h { continue; }

        let nidx = getIdx(nx, ny);
        if cellMask[nidx] == 2u { continue; }

        let Hn = max(water_in[nidx], 0.0);
        let Bn = terrain[nidx];
        let sN = Hn + Bn;

        let diff = surface - sN;
        let delta = max(diff, 0.0);
        deltas[n] = delta;
        totalSlope += delta;
    }

    var outflow = array<f32,4>(0.0, 0.0, 0.0, 0.0);

    if totalSlope > 0.0 {
        let K = min(params.gravity * params.dt / params.dx, 0.25);
        for (var n=0u; n<4u; n++) {
            let maxEqualize = deltas[n] * 0.5;
            let requested = H * deltas[n] / totalSlope * K;
            outflow[n] = min(requested, maxEqualize);
        }
    }

    var H_new = H;
    var vel = vec2<f32>(0.0, 0.0);
    for (var n=0u; n<4u; n++) {
        let nx = x + neighbors[n].x;
        let ny = y + neighbors[n].y;
        if nx < 0 || ny < 0 || nx >= w || ny >= h { continue; }

        let nidx = getIdx(nx, ny);

        H_new -= outflow[n];

        vel += vec2<f32>(f32(neighbors[n].x), f32(neighbors[n].y)) * outflow[n];
    }

    for (var n=0u; n<4u; n++) {
        let nx = x + neighbors[n].x;
        let ny = y + neighbors[n].y;
        if nx < 0 || ny < 0 || nx >= w || ny >= h { continue; }

        let nidx = getIdx(nx, ny);
        if cellMask[nidx] == 2u { continue; }

        let Hn = max(water_in[nidx], 0.0);
        let Bn = terrain[nidx];
        let sN = Hn + Bn;
        let diff = sN - surface;
        let slope = max(diff, 0.0);
        var totalNeighborSlope = 0.0;

        let n_neighbors = array<vec2<i32>,4>(
            vec2<i32>(1,0),
            vec2<i32>(-1,0),
            vec2<i32>(0,1),
            vec2<i32>(0,-1)
        );
        for (var k=0u; k<4u; k++) {
            let nnx = nx + n_neighbors[k].x;
            let nny = ny + n_neighbors[k].y;
            if nnx < 0 || nny < 0 || nnx >= w || nny >= h { continue; }
            let nnidx = getIdx(nnx,nny);
            if cellMask[nnidx] == 2u { continue; }
            let Hnn = max(water_in[nnidx],0.0);
            let Bnn = terrain[nnidx];
            totalNeighborSlope += max(Hn+Bn - (Hnn+Bnn),0.0);
        }

        if totalNeighborSlope > 0.0 {
            let n_K = min(params.gravity*params.dt/params.dx, 0.25);
            let n_maxEqualize = slope * 0.5;
            let n_requested = Hn * slope / totalNeighborSlope * n_K;
            let inflow = min(n_requested, n_maxEqualize);

            H_new += inflow;
            vel -= vec2<f32>(f32(neighbors[n].x), f32(neighbors[n].y)) * inflow;
        }
    }

    H_new += params.source_rate * params.dt;

    var H_out = clamp(H_new, 0.0, MAX_DEPTH_FG);
    var velOut = vec2<f32>(clamp(vel.x, -MAX_VEL_FG, MAX_VEL_FG), clamp(vel.y, -MAX_VEL_FG, MAX_VEL_FG));

    if x == 0 || x == w - 1 || y == 0 || y == h - 1 || cellMask[idx] == 2u {
        H_out = 0.0;
        velOut = vec2<f32>(0.0, 0.0);
    }

    water_out[idx] = H_out;
    velX[idx] = velOut.x;
    velY[idx] = velOut.y;
}
