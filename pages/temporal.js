import { EDGE, PIXELS } from './exr.js';

const EPSILON = 0.001;
const ALBEDO_FLOOR = 0.01;
const RADIANCE_FLOOR = 100;
const RUNAWAY_LOG = Math.log(16);
const RADIUS = 4;
const round = Math.fround;
const colors = ['R', 'G', 'B'];

const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const finite = (value, fill = 0) => Number.isFinite(value) ? value : fill;
const halfRound = Math.f16round || (value => {
  if (!Number.isFinite(value) || !value) return value;
  const magnitude = Math.abs(value);
  if (magnitude >= 65520) return Math.sign(value) * Infinity;
  const quantum = 2 ** Math.max(-24, Math.floor(Math.log2(magnitude)) - 10);
  const scaled = magnitude / quantum, lower = Math.floor(scaled);
  return Math.sign(value) * quantum * (scaled === lower + 0.5 ? lower + (lower % 2) : Math.round(scaled));
});

export function frameInputs(passes, rotation) {
  const noisy = new Float32Array(3 * PIXELS), samples = new Float32Array(3 * PIXELS);
  const albedo = new Float32Array(3 * PIXELS), denominator = new Float32Array(3 * PIXELS);
  const normal = new Float32Array(3 * PIXELS), depth = new Float32Array(PIXELS);
  const flowX = new Float32Array(PIXELS), flowY = new Float32Array(PIXELS);
  for (const [index, name] of colors.entries()) {
    const rgb = passes[`Combined.${name}`], diff = passes[`Diffuse Color.${name}`], gloss = passes[`Glossy Color.${name}`];
    const roundSum = passes.halfChannels?.has(`Diffuse Color.${name}`) && passes.halfChannels.has(`Glossy Color.${name}`) ? halfRound : round;
    const base = index * PIXELS;
    for (let pixel = 0; pixel < PIXELS; pixel++) {
      const offset = base + pixel;
      const reflectance = finite(roundSum(diff[pixel] + gloss[pixel]));
      const radiance = Math.min(1e30, finite(rgb[pixel]));
      const factor = round((reflectance < ALBEDO_FLOOR ? 1 : reflectance) + EPSILON);
      noisy[offset] = radiance;
      albedo[offset] = reflectance;
      denominator[offset] = factor;
      samples[offset] = Math.log1p(Math.max(0, round(radiance / factor)));
    }
  }
  const worldX = passes['Normal.X'], worldY = passes['Normal.Y'], worldZ = passes['Normal.Z'];
  const depths = passes['Depth.Z'], motionX = passes['Vector.X'], motionY = passes['Vector.Y'];
  for (let pixel = 0; pixel < PIXELS; pixel++) {
    for (let band = 0; band < 3; band++) {
      const row = rotation[band];
      normal[band * PIXELS + pixel] = finite((band === 1 ? -1 : 1) *
        (row[0] * worldX[pixel] + row[1] * worldY[pixel] + row[2] * worldZ[pixel]));
    }
    depth[pixel] = finite(clamp(depths[pixel], 0, 30) / 30, 1);
    const sky = depth[pixel] >= 1 - 1e-6 &&
      normal[pixel] ** 2 + normal[PIXELS + pixel] ** 2 + normal[2 * PIXELS + pixel] ** 2 < 0.25;
    flowX[pixel] = sky ? 1e4 : clamp(finite(motionX[pixel]), -1e5, 1e5);
    flowY[pixel] = sky ? 1e4 : clamp(finite(-motionY[pixel]), -1e5, 1e5);
  }
  return { noisy, samples, albedo, denominator, normal, depth, flowX, flowY };
}

export function featureTensor(frame, previous) {
  const features = new Float32Array(14 * PIXELS);
  features.set(frame.samples);
  features.set(frame.normal, 7 * PIXELS);
  features.set(frame.depth, 10 * PIXELS);
  features.set(frame.albedo, 11 * PIXELS);
  if (!previous) {
    features.set(frame.samples, 3 * PIXELS);
    return features;
  }

  const delta = new Float32Array(PIXELS), normalWeight = new Float32Array(PIXELS);
  const validDifferences = new Float32Array(PIXELS);
  let count = 0;
  for (let row = 0; row < EDGE; row++) {
    for (let col = 0; col < EDGE; col++) {
      const pos = row * EDGE + col;
      const gridX = round(2 * round(col + 0.5 + frame.flowX[pos]) / EDGE - 1);
      const gridY = round(2 * round(row + 0.5 + frame.flowY[pos]) / EDGE - 1);
      const sampleX = clamp(round(round(round(gridX + 1) * EDGE - 1) / 2), 0, EDGE - 1);
      const sampleY = clamp(round(round(round(gridY + 1) * EDGE - 1) / 2), 0, EDGE - 1);
      const left = Math.floor(sampleX), top = Math.floor(sampleY);
      const right = Math.min(left + 1, EDGE - 1), bottom = Math.min(top + 1, EDGE - 1);
      const east = sampleX - left, south = sampleY - top;
      const weights = [round((1 - east) * (1 - south)), round(east * (1 - south)), round((1 - east) * south), round(east * south)];
      const northwest = top * EDGE + left, northeast = top * EDGE + right;
      const southwest = bottom * EDGE + left, southeast = bottom * EDGE + right;
      const sample = (array, base = 0) => round(array[base + northwest] * weights[0] + array[base + northeast] * weights[1] +
        array[base + southwest] * weights[2] + array[base + southeast] * weights[3]);
      for (let band = 0; band < 3; band++) features[(3 + band) * PIXELS + pos] = sample(previous.log, band * PIXELS);
      if (Math.abs(gridX) > 1 || Math.abs(gridY) > 1) continue;
      const normalX = frame.normal[pos], normalY = frame.normal[PIXELS + pos], normalZ = frame.normal[2 * PIXELS + pos];
      const warpedX = sample(previous.normal), warpedY = sample(previous.normal, PIXELS), warpedZ = sample(previous.normal, 2 * PIXELS);
      const sky = normalX ** 2 + normalY ** 2 + normalZ ** 2 < 0.25;
      const warpedLength = Math.sqrt(warpedX ** 2 + warpedY ** 2 + warpedZ ** 2);
      const warpedSky = warpedLength < 0.5;
      delta[pos] = frame.depth[pos] - sample(previous.depth);
      if (sky || warpedSky) {
        normalWeight[pos] = sky && warpedSky ? 1 : 0;
      } else {
        validDifferences[count++] = delta[pos];
        normalWeight[pos] = Math.max(0, (normalX * warpedX + normalY * warpedY + normalZ * warpedZ) / warpedLength) ** 2;
      }
    }
  }
  const shift = count ? validDifferences.subarray(0, count).sort()[(count - 1) >> 1] : 0;
  for (let pixel = 0; pixel < PIXELS; pixel++) {
    features[6 * PIXELS + pixel] = normalWeight[pixel] * Math.exp(-10 * Math.abs(delta[pixel] - shift) / (frame.depth[pixel] + EPSILON));
  }
  return features;
}

export function finishFrame(prediction, frame, recurrent) {
  const log = new Float32Array(prediction);
  const linear = new Float32Array(log.length);
  const horizontal = recurrent ? new Float32Array(PIXELS) : null;
  const runaway = recurrent ? new Uint8Array(PIXELS) : null;
  let nonfinite = false, runawayCount = 0;
  for (let band = 0; band < 3; band++) {
    const start = band * PIXELS;
    if (recurrent) {
      for (let row = 0; row < EDGE; row++) {
        const base = row * EDGE;
        for (let col = 0; col < EDGE; col++) {
          let peak = 0;
          for (let tap = Math.max(0, col - RADIUS); tap <= Math.min(EDGE - 1, col + RADIUS); tap++) {
            peak = Math.max(peak, frame.samples[start + base + tap]);
          }
          horizontal[base + col] = peak;
        }
      }
    }
    for (let pixel = 0; pixel < PIXELS; pixel++) {
      const offset = start + pixel;
      let ceiling = Infinity;
      if (recurrent) {
        ceiling = round(Math.log1p(round(RADIANCE_FLOOR / frame.denominator[offset])));
        const row = Math.floor(pixel / EDGE), col = pixel % EDGE;
        for (let tap = Math.max(0, row - RADIUS); tap <= Math.min(EDGE - 1, row + RADIUS); tap++) {
          ceiling = Math.max(ceiling, horizontal[tap * EDGE + col]);
        }
      }
      const result = log[offset];
      if (!Number.isFinite(result)) {
        nonfinite = true;
        log[offset] = Math.min(ceiling, clamp(finite(frame.samples[offset]), 0, 88));
      } else {
        if (recurrent && !runaway[pixel] && result - ceiling > RUNAWAY_LOG) {
          runaway[pixel] = 1;
          runawayCount++;
        }
        log[offset] = Math.min(ceiling, result);
      }
      const radiance = round(round(Math.expm1(log[offset])) * frame.denominator[offset]);
      linear[offset] = Math.max(0, finite(radiance, clamp(frame.noisy[offset], 0, RADIANCE_FLOOR)));
    }
  }
  return { linear, previous: nonfinite || runawayCount > 0.05 * PIXELS ? null : { log, depth: frame.depth, normal: frame.normal } };
}

function luma(linear, pixel) {
  return 0.2126 * linear[pixel] + 0.7152 * linear[PIXELS + pixel] + 0.0722 * linear[2 * PIXELS + pixel];
}

export function automaticExposure(noisy, linear) {
  let lit = 0;
  for (let pixel = 0; pixel < PIXELS; pixel++) lit += clamp(luma(noisy, pixel), 0, 1);
  if (lit / PIXELS <= 1e-4) return null;
  let logs = 0;
  for (let pixel = 0; pixel < PIXELS; pixel++) logs += Math.log(Math.max(0, luma(linear, pixel)) + 1e-4);
  return 0.18 / Math.exp(logs / PIXELS);
}

export function displayRGBA(linear, exposure) {
  const data = new Uint8ClampedArray(4 * PIXELS);
  for (let pixel = 0; pixel < PIXELS; pixel++) {
    for (let band = 0; band < 3; band++) {
      const value = clamp(linear[band * PIXELS + pixel], 0, 1e6) * exposure;
      const aces = clamp(value * (2.51 * value + 0.03) / (value * (2.43 * value + 0.59) + 0.14), 0, 1);
      data[4 * pixel + band] = 255 * (aces <= 0.0031308 ? 12.92 * aces : 1.055 * aces ** (1 / 2.4) - 0.055);
    }
    data[4 * pixel + 3] = 255;
  }
  return data;
}