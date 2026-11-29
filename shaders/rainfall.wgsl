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
