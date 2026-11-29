/**
 * gradis-lib: GPU (WebGPU) 2D flood simulation.
 *
 *   import { requestDevice, readGeoTIFF, prepareDEM, Simulation } from 'gradis-lib';
 */
export { Simulation } from './Simulation.js';
export type { SimulationOptions } from './Simulation.js';

export { Engine } from './engine/Engine.js';
export type { EngineOptions } from './engine/Engine.js';
export { SOLVERS, SOLVER_NAMES, isSolverName } from './engine/solvers.js';
export type { SolverName } from './engine/solvers.js';

export { readGeoTIFF } from './dem/geotiff.js';
export type { GeoRaster } from './dem/geotiff.js';
export { prepareDEM, cellSize } from './dem/prepare.js';
export type { PreparedDEM, PrepareOptions } from './dem/prepare.js';

export { requestDevice, maxCells } from './device.js';
