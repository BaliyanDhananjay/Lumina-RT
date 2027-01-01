import { EDGE } from './exr.js';
import { denoiseArchive } from './denoise.js';

const canvases = [new OffscreenCanvas(EDGE, EDGE), new OffscreenCanvas(EDGE, EDGE)];

function encode(canvas, rgba) {
  canvas.getContext('2d').putImageData(new ImageData(rgba, EDGE, EDGE), 0, 0);
  return canvas.convertToBlob({ type: 'image/png' });
}

self.onmessage = async ({ data }) => {
  try {
    const bytes = new Uint8Array(await data.file.arrayBuffer());
    const result = await denoiseArchive(bytes, {
      prefer: data.prefer,
      status: value => self.postMessage({ type: 'status', ...value }),
      onFrame: async ({ noisy, clean, ...frame }) => {
        const [left, right] = await Promise.all([encode(canvases[0], noisy), encode(canvases[1], clean)]);
        self.postMessage({ type: 'frame', ...frame, left, right });
      },
    });
    self.postMessage({ type: 'done', ...result });
  } catch (error) {
    self.postMessage({ type: 'error', message: error instanceof Error ? error.message : String(error) });
  }
};