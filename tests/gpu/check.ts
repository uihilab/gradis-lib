/**
 * GPU checks (run in a WebGPU browser: npm run test:gpu, then open http://127.0.0.1:5310/tests/gpu/).
 * For every solver: no non-finite values, mass conservation on a closed dam break, a point inflow's volume, a river
 * inflow's volume, the maxima envelope, sample() against readState(), Manning normal depth in a uniform channel. Then a solver switch mid-run and large grids.
 */
import { Simulation, requestDevice, SOLVER_NAMES, prepareDEM } from '../../src/index.js';
import type { SolverName } from '../../src/index.js';

const out = document.getElementById('out')!;
const results: any[] = [];
const say = (s: string) => { out.textContent += s + '\n'; console.log(s); };
const vol = (h: Float32Array, dx: number) => { let v = 0; for (const d of h) if (d > 0) v += d; return v * dx * dx; };
const finite = (a: Float32Array) => { for (const x of a) if (!Number.isFinite(x)) return false; return true; };

function box(W: number, H: number, z0 = 10) {      // flat floor, walls 6 m high two cells in from every edge
  const z = new Float32Array(W * H);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) z[r * W + c] = (r < 2 || r >= H - 2 || c < 2 || c >= W - 2) ? z0 + 6 : z0;
  return z;
}

async function check(device: GPUDevice, solver: SolverName) {
  const r: any = { solver };
  // 1. closed dam break: volume conserved
  {
    const W = 200, H = 40, dx = 1, z = box(W, H), h = new Float32Array(W * H);
    for (let row = 2; row < H - 2; row++) for (let c = 2; c < 60; c++) h[row * W + c] = 2;
    const sim = await Simulation.create(device, { dem: { terrain: z, width: W, height: H, dx }, solver, depth: h, trackMaxima: true });
    const v0 = vol(await sim.readDepth(), dx);
    await sim.run(20, 2);
    const s = await sim.readState();
    r.damFinite = finite(s.h) && finite(s.u) && finite(s.v);
    r.damMassErr = +((vol(s.h, dx) - v0) / v0).toExponential(2);
    r.damFrontMoved = s.h[20 * W + 100] > 0.01;
    const m = await sim.maxima();
    r.maximaOk = m.depth[20 * W + 30] >= s.h[20 * W + 30] - 1e-6 && m.depth[20 * W + 30] >= 1.9;
    const smp = await sim.sample([[100, 20], 20 * W + 30]);
    r.sampleOk = Math.abs(smp[0].h - s.h[20 * W + 100]) < 1e-6 && Math.abs(smp[1].u - s.u[20 * W + 30]) < 1e-6;
    sim.dispose();
  }
  // 2. point inflow into a closed box: volume = rate x time
  {
    const W = 120, H = 120, dx = 5, z = box(W, H);
    const sim = await Simulation.create(device, { dem: { terrain: z, width: W, height: H, dx }, solver });
    sim.addPointInflow('p', [60, 60], 10, 2);
    await sim.run(300, 30);
    const h = await sim.readDepth();
    r.pointFinite = finite(h);
    r.pointVolErr = +((vol(h, dx) - 3000) / 3000).toExponential(2);
    sim.dispose();
  }
  // 3. river inflow into a closed sloping channel: volume = integral of the hydrograph
  {
    const W = 200, H = 60, dx = 5, z = new Float32Array(W * H);
    for (let row = 0; row < H; row++) for (let c = 0; c < W; c++)
      z[row * W + c] = (row < 2 || row >= H - 2 || c < 2 || c >= W - 2) ? 30 : 10 - 0.002 * c * dx + 0.02 * Math.abs(row - 30) * dx;
    const sim = await Simulation.create(device, { dem: { terrain: z, width: W, height: H, dx }, solver });
    sim.addRiverInflow('r', [8, 22], [8, 38], [{ t: 0, q: 5 }, { t: 600, q: 25 }]);
    await sim.run(600, 30);
    const h = await sim.readDepth();
    r.riverFinite = finite(h);
    r.riverVolErr = +((vol(h, dx) - 9000) / 9000).toExponential(2);     // (5 + 25) / 2 x 600 s
    sim.dispose();
  }
  // 4. steady flow down a uniform channel (slope 0.002, 100 m wide, n 0.035, open downstream): Manning normal depth
  {
    const W = 300, H = 24, dx = 5, S = 0.002, Q = 50, z = new Float32Array(W * H);
    for (let row = 0; row < H; row++) for (let c = 0; c < W; c++)
      z[row * W + c] = (row < 2 || row >= H - 2 || c < 2) ? 40 : 20 - S * c * dx;
    const sim = await Simulation.create(device, { dem: { terrain: z, width: W, height: H, dx }, solver });
    sim.addRiverInflow('r', [3, 2], [3, H - 3], Q);
    await sim.run(5400, 600);
    const h = await sim.readDepth();
    let d = 0; for (let row = 4; row < H - 4; row++) d += h[row * W + 150]; d /= H - 8;
    const hn = ((Q / ((H - 4) * dx)) * 0.035 / Math.sqrt(S)) ** 0.6;
    r.normalDepth = +d.toFixed(3); r.normalDepthErr = +((d - hn) / hn).toFixed(3);
    sim.dispose();
  }
  return r;
}

async function switching(device: GPUDevice) {
  const W = 100, H = 40, dx = 2, z = box(W, H), h = new Float32Array(W * H);
  for (let row = 2; row < H - 2; row++) for (let c = 2; c < 30; c++) h[row * W + c] = 1;
  const sim = await Simulation.create(device, { dem: { terrain: z, width: W, height: H, dx }, solver: 'lax-friedrichs', depth: h });
  const v0 = vol(await sim.readDepth(), dx);
  await sim.run(5, 1); await sim.setSolver('fluxcell'); await sim.run(5, 1); await sim.setSolver('diffusive-wave'); await sim.run(5, 1); await sim.setSolver('diffusive-wave-manning'); await sim.run(5, 1);
  await sim.setSolver('kinematic-wave'); await sim.run(5, 1);
  await sim.setSolver('lax-friedrichs'); await sim.run(5, 1);
  const hh = await sim.readDepth();
  sim.dispose();
  return { finite: finite(hh), massErr: +((vol(hh, dx) - v0) / v0).toExponential(2) };
}

async function large(device: GPUDevice, W: number, H: number) {
  const z = new Float32Array(W * H);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) z[r * W + c] = 100 - 0.004 * c + 3 * Math.sin(r / 40) * Math.cos(c / 55) + 0.01 * Math.abs(r - H / 2);
  const t0 = performance.now();
  const dem = prepareDEM({ data: z, width: W, height: H }, { dx: 2 });
  const tPrep = performance.now() - t0;
  const sim = await Simulation.create(device, { dem, solver: 'fluxcell', trackMaxima: true });
  sim.setRain(50);
  sim.addRiverInflow('r', [10, H / 2 - 40], [10, H / 2 + 40], 200);
  await sim.advance(10);                                     // warm-up (kernel compile, first batch)
  const t1 = performance.now();
  const res = await sim.advance(120);
  await device.queue.onSubmittedWorkDone();
  const tRun = performance.now() - t1;
  const t2 = performance.now(); const smp = await sim.sample([[W / 2, H / 2], [20, H / 2]]); const tSample = performance.now() - t2;
  const t3 = performance.now(); const h = await sim.readDepth(); const tRead = performance.now() - t3;
  const o = { cells: W * H, prepare_s: +(tPrep / 1000).toFixed(2), run120s_wall_s: +(tRun / 1000).toFixed(2), steps: res.steps,
    cellSteps_per_s: Math.round(W * H * res.steps / (tRun / 1000)), sample_ms: +tSample.toFixed(1), readDepth_ms: +tRead.toFixed(0),
    finite: finite(h), riverCellDepth: +smp[1].h.toFixed(3) };
  sim.dispose();
  return o;
}

(async () => {
  try {
    const device = await requestDevice();
    say('device: maxStorageBufferBindingSize ' + device.limits.maxStorageBufferBindingSize);
    const only = new URLSearchParams(location.search).get('only');
    if (only !== 'large') {
      for (const s of SOLVER_NAMES) {
        const r = await check(device, s);
        results.push(r);
        say(JSON.stringify(r));
      }
      const sw = await switching(device); results.push({ switching: sw }); say('switching ' + JSON.stringify(sw));
    }
    if (only !== 'small') for (const [W, H] of [[2048, 2048], [4096, 4096]]) {
      const L = await large(device, W, H); results.push({ large: L }); say('large ' + JSON.stringify(L));
    }
    say('DONE');
  } catch (e: any) { say('ERROR ' + (e?.stack ?? e)); }
  (window as any).results = results;
})();
