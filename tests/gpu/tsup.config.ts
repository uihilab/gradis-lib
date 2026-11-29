// Bundles the GPU checks into tests/gpu/dist/check.js:  npm run test:gpu
import { defineConfig } from 'tsup';
import { cpSync } from 'node:fs';

export default defineConfig({
  entry: { check: 'tests/gpu/check.ts' },
  outDir: 'tests/gpu/dist',
  format: ['esm'],
  platform: 'browser',
  target: 'es2022',
  noExternal: [/.*/],
  dts: false,
  sourcemap: false,
  clean: true,
  splitting: false,
  onSuccess: async () => {
    cpSync('node_modules/fluxcell-gpu/src/shaders', 'tests/gpu/dist/shaders', { recursive: true });
  },
});
