// Runs the GPU checks page in headless system Chrome with WebGPU and prints its output.
//   node tests/gpu/headless.mjs [small|large]        (needs the example server on :5310 and playwright-core)
// PLAYWRIGHT_CORE: path to a playwright-core install when it is not resolvable from here.
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_CORE ?? 'playwright-core');
const only = process.argv[2] ?? 'small';
const browser = await chromium.launch({
  channel: 'chrome', headless: true,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPUDeveloperFeatures', '--ignore-gpu-blocklist',
         '--disable-background-timer-throttling', '--disable-renderer-backgrounding'],
});
const page = await browser.newPage();
page.on('console', m => console.log(m.text()));
page.on('pageerror', e => console.log('[page error] ' + e.message));
await page.goto(`http://127.0.0.1:5310/tests/gpu/?only=${only}`);
await page.waitForFunction(() => /DONE|ERROR/.test(document.getElementById('out')?.textContent ?? ''), null, { timeout: 30 * 60e3 });
await browser.close();
