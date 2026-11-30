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
