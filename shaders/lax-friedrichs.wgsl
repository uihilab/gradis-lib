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
