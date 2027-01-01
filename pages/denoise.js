import { EDGE, PIXELS, fromHalf, openSequence } from './exr.js';
import { automaticExposure, displayRGBA, featureTensor, finishFrame, frameInputs } from './temporal.js';

const MODEL = new URL('./models/luminart_512_fp16.onnx', import.meta.url).href;
const WASM = new URL('./vendor/ort-wasm-simd-threaded.asyncify.wasm.gz', import.meta.url);
const MJS = new URL('./vendor/ort-wasm-simd-threaded.asyncify.mjs', import.meta.url).href;
const INPUT = [1, 14, EDGE, EDGE];
let runtime;

async function loadRuntime() {
  const ort = await import('./vendor/ort.webgpu.min.mjs');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = { mjs: MJS };
  const response = await fetch(WASM);
  if (!response.ok || !response.body) throw new Error('Browser compute runtime could not be loaded.');
  ort.env.wasm.wasmBinary = new Uint8Array(await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  return ort;
}

function toHalf(features) {
  if (typeof Float16Array === 'function') return new Uint16Array(Float16Array.from(features).buffer);
  const bits = new Uint32Array(features.buffer, features.byteOffset, features.length);
  const encoded = new Uint16Array(features.length);
  for (let index = 0; index < bits.length; index++) {
    const word = bits[index], sign = (word >>> 16) & 0x8000;
    const exponent = ((word >>> 23) & 255) - 112, mantissa = word & 0x7fffff;
    if (exponent >= 31) {
      encoded[index] = sign | (((word >>> 23) & 255) === 255 && mantissa ? 0x7e00 : 0x7c00);
    } else if (exponent < -10) {
      encoded[index] = sign;
    } else if (exponent <= 0) {
      const shift = 14 - exponent, sub = mantissa | 0x800000;
      encoded[index] = sign | ((sub + (1 << (shift - 1)) - 1 + ((sub >>> shift) & 1)) >>> shift);
    } else {
      encoded[index] = sign | ((exponent << 10) + ((mantissa + 0xfff + ((mantissa >>> 13) & 1)) >>> 13));
    }
  }
  return encoded;
}

export async function denoiseArchive(bytes, { prefer = 'auto', status = () => {}, onFrame = () => {}, onLinear } = {}) {
  const sequence = await openSequence(bytes);
  const { labels, rotations, cutFrames } = sequence;
  status({ phase: 'loading', frames: labels.length });
  const ort = await (runtime ??= loadRuntime().catch(error => { runtime = null; throw error; }));
  let session, provider = 'wasm', previous = null, exposure = null;
  const timings = [], resets = [];
  const create = backend => ort.InferenceSession.create(MODEL, { executionProviders: [backend] });
  if (prefer !== 'wasm' && globalThis.navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter?.features.has('shader-f16')) {
        session = await create('webgpu');
        provider = 'webgpu';
      }
    } catch {
      session = null;
    }
  }
  if (!session) session = await create('wasm');
  status({ phase: 'running', provider, frames: labels.length });
  try {
    for (const [index, label] of labels.entries()) {
      const start = performance.now();
      if (index && (cutFrames.has(label) || label !== labels[index - 1] + 1)) {
        resets.push(label);
        previous = null;
      }
      const frame = frameInputs(await sequence.read(index), rotations[index]);
      const input = new ort.Tensor('float16', toHalf(featureTensor(frame, previous)), INPUT);
      const kernelStart = performance.now();
      let values;
      try {
        const output = await session.run({ features: input });
        values = fromHalf(await output.denoised_log.getData());
        output.denoised_log.dispose();
        if (provider === 'webgpu' && !ort.env.webgpu.device) throw new Error('No WebGPU device ran the graph.');
      } catch (error) {
        if (provider !== 'webgpu') throw error;
        await session.release().catch(() => {});
        session = await create('wasm');
        provider = 'wasm';
        status({ phase: 'running', provider, frames: labels.length, fallback: true });
        const output = await session.run({ features: input });
        values = fromHalf(await output.denoised_log.getData());
        output.denoised_log.dispose();
      } finally {
        input.dispose();
      }
      const kernelMs = performance.now() - kernelStart;
      if (values.length !== 3 * PIXELS) throw new Error('Unexpected model output shape.');
      const result = finishFrame(values, frame, Boolean(previous));
      previous = result.previous;
      exposure ??= automaticExposure(frame.noisy, result.linear);
      if (onLinear) await onLinear(label, result.linear, exposure ?? 1);
      const noisy = displayRGBA(frame.noisy, exposure ?? 1), clean = displayRGBA(result.linear, exposure ?? 1);
      const ms = performance.now() - start;
      timings.push({ label, ms, kernelMs, provider });
      await onFrame({ index, label, frames: labels.length, noisy, clean, ms, kernelMs, provider, cut: resets.includes(label) });
    }
  } finally {
    await session.release().catch(() => {});
  }
  return { labels, resets, timings, provider, exposure: exposure ?? 1 };
}