/** Solver names, labels and the largest substep each explicit scheme takes. */

export type SolverName =
  | 'fluxcell'
  | 'lax-friedrichs'
  | 'diffusive-wave'
  | 'diffusive-wave-manning'
  | 'kinematic-wave'
  | 'relaxed-diffusion'
  | 'slope-proportional';

export const SOLVERS: Record<SolverName, { label: string; shader: string | null }> = {
  'fluxcell':               { label: 'FluxCell (MUSCL-Hancock / HLLC, second order)', shader: null },
  'lax-friedrichs':         { label: 'Local Lax-Friedrichs (Rusanov)',                shader: 'lax-friedrichs.wgsl' },
  'diffusive-wave':         { label: 'Diffusive wave',                                shader: 'diffusive-wave.wgsl' },
  'diffusive-wave-manning': { label: 'Diffusive wave with Manning friction (local inertial)', shader: 'diffusive-wave-manning.wgsl' },
  'kinematic-wave':         { label: 'Kinematic wave (upwind, bed slope)',            shader: 'kinematic-wave-upwind.wgsl' },
  'relaxed-diffusion':      { label: 'Relaxed diffusion',                             shader: 'relaxed-diffusion.wgsl' },
  'slope-proportional':     { label: 'Slope-proportional transfer',                   shader: 'fast-gravity-driven.wgsl' },
};

export const SOLVER_NAMES = Object.keys(SOLVERS) as SolverName[];

export function isSolverName(name: unknown): name is SolverName {
  return typeof name === 'string' && Object.prototype.hasOwnProperty.call(SOLVERS, name);
}

/** Schemes that take the CFL step of the GPU-reduced wave speed each substep (velocities in m/s). */
export const CFL_SOLVERS: ReadonlySet<SolverName> = new Set<SolverName>(['lax-friedrichs', 'diffusive-wave-manning', 'kinematic-wave']);

/** Largest substep [s] of a fixed-step scheme (the CFL_SOLVERS and FluxCell choose their own CFL step). */
export function maxSubstep(solver: SolverName, dx: number, gravity: number): number {
  switch (solver) {
    case 'relaxed-diffusion':
    case 'slope-proportional':     return (0.25 * dx) / gravity;   // K = g dt / dx <= 0.25
    case 'diffusive-wave':         return (0.5 * dx) / gravity;    // the shader bounds the diffusivity
    default:                       return (0.45 * dx) / Math.sqrt(gravity * 5);
  }
}
