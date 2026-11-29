// relaxed-diffusion.wgsl: gravity relaxation of the water surface. Each cell passes water to lower neighbours in
// proportion to g dt / dx times the surface difference (stable for g dt / dx <= 0.25), limited to half the surface
// difference and a quarter of the depth. velX/velY hold the net depth flux.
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


fn getIdx(x: u32, y: u32) -> u32 {
    return y * u32(params.width) + x;
}

const MAX_DEPTH_RD : f32 = 500.0;
const MAX_VEL_RD   : f32 = 50.0;

@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let w = u32(params.width);
    let h = u32(params.height);
    if x >= w || y >= h { return; }

    let idx = getIdx(x, y);

    if cellMask[idx] == 2u {
        water_out[idx] = 0.0;
        velX[idx] = 0.0;
        velY[idx] = 0.0;
        return;
    }

    let B = terrain[idx];
    let H = max(water_in[idx], 0.0);
    let surface = B + H;

    let K = min(params.gravity * params.dt / params.dx, 0.25) * params.diffusion;

    let neighbors = array<vec2<i32>,4>(
        vec2<i32>( 1,  0),
        vec2<i32>(-1,  0),
        vec2<i32>( 0,  1),
        vec2<i32>( 0, -1)
    );

    var amounts = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var total_inflow = 0.0;

    for (var n = 0u; n < 4u; n++) {
        let nx = i32(x) + neighbors[n].x;
        let ny = i32(y) + neighbors[n].y;

        var Hn = 0.0;
        var Bn = B - 1.0;
        if nx >= 0 && ny >= 0 && nx < i32(w) && ny < i32(h) {
            let nidx = getIdx(u32(nx), u32(ny));
            if cellMask[nidx] != 2u {
                Hn = max(water_in[nidx], 0.0);
                Bn = terrain[nidx];
            }
        }
        let surfaceN = Bn + Hn;

        let diff = surface - surfaceN;

        let wave_speed = sqrt(2.0 * params.gravity * max(abs(diff), 0.001));
        let K_slope = clamp(wave_speed * params.dt / params.dx, 0.0, 0.45) * params.diffusion;

        var amount = diff * K_slope;

        if amount > 0.0 {
            let equalize_cap = diff * 0.5;
            let mass_cap     = H * 0.25;
            amount = min(amount, min(equalize_cap, mass_cap));
        } else {
            let equalize_cap = diff * 0.5;
            let mass_cap     = -Hn * 0.25;
            amount = max(amount, max(equalize_cap, mass_cap));
        }

        amounts[n] = amount;
        if amount < 0.0 {
            total_inflow += -amount;
        }
    }

    let max_total_inflow = max(H * 0.5, 0.1);
    var inflow_scale = 1.0;
    if total_inflow > max_total_inflow {
        inflow_scale = max_total_inflow / total_inflow;
    }

    var net_change = 0.0;
    var vel = vec2<f32>(0.0, 0.0);
    for (var n = 0u; n < 4u; n++) {
        var amount = amounts[n];
        if amount < 0.0 {
            amount *= inflow_scale;
        }
        net_change -= amount;

        vel += vec2<f32>(f32(neighbors[n].x), f32(neighbors[n].y)) * amount;
    }

    var newH = max(H + net_change, 0.0);

    newH += params.source_rate * params.dt;

    newH = clamp(newH, 0.0, MAX_DEPTH_RD);

    var velOut = vec2<f32>(clamp(vel.x, -MAX_VEL_RD, MAX_VEL_RD), clamp(vel.y, -MAX_VEL_RD, MAX_VEL_RD));

    if x == 0u || x == w - 1u || y == 0u || y == h - 1u || cellMask[idx] == 2u {
        newH = 0.0;
        velOut = vec2<f32>(0.0, 0.0);
    }

    water_out[idx] = newH;
    velX[idx] = velOut.x;
    velY[idx] = velOut.y;
}
