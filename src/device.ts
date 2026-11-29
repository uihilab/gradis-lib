/**
 * A WebGPU device for large grids: the adapter's full buffer limits and its optional features (FluxCell uses
 * subgroups and timestamp queries when present). The engine's largest buffer is 8 bytes per cell.
 */
export async function requestDevice(opts: { powerPreference?: 'high-performance' | 'low-power' } = {}): Promise<GPUDevice> {
  const gpu = (globalThis as any).navigator?.gpu;
  if (!gpu) throw new Error('WebGPU is not available here');
  const adapter: GPUAdapter | null = await gpu.requestAdapter({ powerPreference: opts.powerPreference ?? 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  const l = adapter.limits;
  return adapter.requestDevice({
    requiredFeatures: [...adapter.features] as GPUFeatureName[],
    requiredLimits: {
      maxStorageBufferBindingSize: l.maxStorageBufferBindingSize,
      maxBufferSize: l.maxBufferSize,
      maxStorageBuffersPerShaderStage: l.maxStorageBuffersPerShaderStage,
      maxComputeWorkgroupsPerDimension: l.maxComputeWorkgroupsPerDimension,
    },
  });
}

/** Largest grid [cells] the device's buffer limits allow. */
export function maxCells(device: GPUDevice): number {
  return Math.floor(Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / 8);
}
