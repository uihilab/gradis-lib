// Bundles the browser example (library source and fluxcell-gpu included) into
// examples/browser/dist/main.js:  npm run example:browser
import { defineConfig } from 'tsup';
import { cpSync } from 'node:fs';

export default defineConfig({
  entry: { main: 'examples/browser/main.ts' },
  outDir: 'examples/browser/dist',
  format: ['esm'],
  platform: 'browser',
  target: 'es2022',
  noExternal: [/.*/],
  dts: false,
  sourcemap: true,
  clean: true,
  splitting: false,
  // fluxcell-gpu fetches its WGSL next to its own module (new URL('./shaders/…', import.meta.url)),
  // which in a bundle is the bundle's folder: ship them there.
  onSuccess: async () => {
    cpSync('node_modules/fluxcell-gpu/src/shaders', 'examples/browser/dist/shaders', { recursive: true });
  },
});
