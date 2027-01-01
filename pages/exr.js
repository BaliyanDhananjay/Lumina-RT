export const EDGE = 512;
export const PIXELS = EDGE * EDGE;
export const MAX_ARCHIVE = 100_000_000;
export const MAX_FRAMES = 120;

const utf8 = new TextDecoder('utf-8', { fatal: true });
const required = [
  'Combined.R', 'Combined.G', 'Combined.B', 'Depth.Z', 'Normal.X', 'Normal.Y', 'Normal.Z',
  'Vector.X', 'Vector.Y', 'Vector.Z', 'Vector.W', 'Diffuse Color.R', 'Diffuse Color.G', 'Diffuse Color.B',
  'Glossy Color.R', 'Glossy Color.G', 'Glossy Color.B',
];
const needed = new Set(required.filter(name => name !== 'Vector.Z' && name !== 'Vector.W'));

function requireThat(ok, message) {
  if (!ok) throw new Error(message);
}

class Reader {
  constructor(bytes, position = 0) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.position = position;
  }

  take(size) {
    requireThat(Number.isSafeInteger(size) && size >= 0 && this.position >= 0 &&
      this.position + size <= this.bytes.length, 'Truncated binary data.');
    const start = this.position;
    this.position += size;
    return this.bytes.subarray(start, this.position);
  }

  u8() { return this.take(1)[0]; }
  u16() { return this.view.getUint16(this.take(2).byteOffset - this.bytes.byteOffset, true); }
  u32() { return this.view.getUint32(this.take(4).byteOffset - this.bytes.byteOffset, true); }
  i32() { return this.u32() | 0; }
  offset() {
    const low = this.u32();
    requireThat(this.u32() === 0, 'EXR offsets larger than 4 GiB are unsupported.');
    return low;
  }

  name() {
    const end = this.bytes.indexOf(0, this.position);
    requireThat(end >= this.position && end - this.position <= 255, 'Invalid EXR string.');
    const value = utf8.decode(this.take(end - this.position));
    this.take(1);
    return value;
  }
}

async function inflate(payload, size, format) {
  const stream = new Blob([payload]).stream().pipeThrough(new DecompressionStream(format)).getReader();
  const result = new Uint8Array(size);
  let length = 0;
  try {
    for (;;) {
      const { done, value } = await stream.read();
      if (done) break;
      requireThat(length + value.length <= size, 'Compressed data exceeds its declared size.');
      result.set(value, length);
      length += value.length;
    }
  } finally {
    await stream.cancel().catch(() => {});
  }
  requireThat(length === size, 'Compressed data is incomplete.');
  return result;
}

const crcTable = Uint32Array.from({ length: 256 }, (_, byte) => {
  let value = byte;
  for (let bit = 0; bit < 8; bit++) value = (value >>> 1) ^ ((value & 1) ? 0xedb88320 : 0);
  return value;
});

function crc32(bytes) {
  let value = 0xffffffff;
  for (const byte of bytes) value = crcTable[(value ^ byte) & 255] ^ (value >>> 8);
  return (~value) >>> 0;
}

function zipDirectory(bytes) {
  requireThat(bytes.length <= MAX_ARCHIVE && bytes.length >= 22, 'Choose a ZIP under 100 MB.');
  const directory = new Reader(bytes);
  let end = bytes.length - 22;
  for (; end >= Math.max(0, bytes.length - 65557); end--) {
    if (directory.view.getUint32(end, true) === 0x06054b50 && end + 22 + directory.view.getUint16(end + 20, true) === bytes.length) break;
  }
  requireThat(end >= Math.max(0, bytes.length - 65557), 'ZIP end-of-directory record is missing.');
  directory.position = end + 4;
  requireThat(directory.u32() === 0, 'Split ZIP archives are not supported.');
  const count = directory.u16();
  requireThat(directory.u16() === count && count <= 512, 'Use a regular ZIP with at most 512 entries.');
  const directoryLength = directory.u32();
  const start = directory.u32();
  requireThat(start + directoryLength === end, 'Invalid ZIP directory bounds.');
  directory.position = start;
  const files = new Map();
  let unpacked = 0;
  for (let index = 0; index < count; index++) {
    requireThat(directory.u32() === 0x02014b50, 'Invalid ZIP directory entry.');
    directory.take(4);
    const flags = directory.u16(), method = directory.u16();
    directory.take(4);
    const crc = directory.u32(), packed = directory.u32(), size = directory.u32();
    const nameLength = directory.u16(), extra = directory.u16(), comment = directory.u16();
    requireThat(directory.u16() === 0, 'Split ZIP archives are not supported.');
    directory.take(2);
    const attributes = directory.u32(), offset = directory.u32();
    const nameBytes = directory.take(nameLength);
    const name = utf8.decode(nameBytes);
    directory.take(extra + comment);
    const parts = name.replace(/\/$/, '').split('/');
    requireThat(!/[:\\\x00-\x1f]/.test(name) && parts.every(part => part && part !== '..' && part !== '.') &&
      (attributes >>> 28) !== 0xa && !(flags & 1), 'Unsafe or encrypted ZIP entry.');
    const key = parts.at(-1);
    if (name.endsWith('/') || !/^(?:meta\.json|frame_\d{4}_seedA\.exr)$/.test(key)) continue;
    requireThat(!files.has(key) && (method === 0 || method === 8) && size <= (key === 'meta.json' ? 1_000_000 : 26_000_000),
      `Unsupported or duplicate ZIP entry: ${key}.`);
    unpacked += size;
    requireThat(unpacked <= 640_000_000 && offset + 30 <= start, 'ZIP exceeds the unpacked-size limit.');
    const local = new Reader(bytes.subarray(0, start), offset);
    requireThat(local.u32() === 0x04034b50, 'Invalid local ZIP header.');
    local.take(2);
    requireThat(local.u16() === flags && local.u16() === method, 'ZIP headers disagree.');
    local.take(16);
    const localNameLength = local.u16(), localExtraLength = local.u16();
    requireThat(utf8.decode(local.take(localNameLength)) === name, 'ZIP filenames disagree.');
    local.take(localExtraLength);
    const payload = local.take(packed);
    files.set(key, async () => {
      const contents = method === 0 ? payload : await inflate(payload, size, 'deflate-raw');
      requireThat(contents.length === size && crc32(contents) === crc, `ZIP checksum mismatch: ${key}.`);
      return contents;
    });
  }
  requireThat(directory.position === end, 'Invalid ZIP directory size.');
  return files;
}

export async function openSequence(bytes) {
  const files = zipDirectory(bytes);
  requireThat(files.has('meta.json'), 'Add the bridge-exported meta.json to the ZIP.');
  const meta = JSON.parse(utf8.decode(await files.get('meta.json')()));
  const count = meta.frames_rendered ?? meta.seq_len;
  requireThat(Number.isInteger(count) && count > 0 && count <= MAX_FRAMES && files.size === count + 1,
    `The ZIP must contain 1-${MAX_FRAMES} numbered EXRs and their matching meta.json.`);
  requireThat((meta.working_space ?? 'Linear Rec.709').trim().toLowerCase() === 'linear rec.709', 'Use Linear Rec.709 EXRs.');
  const labels = meta.blender_frames ?? Array.from({ length: count }, (_, index) => index);
  const rotations = meta.camera_world_to_view;
  requireThat(Array.isArray(labels) && labels.length === count && labels.every(Number.isSafeInteger) &&
    new Set(labels).size === count, 'Invalid Blender frame labels.');
  requireThat(Array.isArray(rotations) && rotations.length >= count && rotations.slice(0, count).every(matrix =>
    Array.isArray(matrix) && matrix.length === 3 && matrix.every(row => Array.isArray(row) && row.length === 3 &&
      row.every(value => Number.isFinite(value) && Math.abs(value) <= 1.001))), 'Camera rotations are missing or invalid.');
  requireThat((meta.width ?? EDGE) === EDGE && (meta.height ?? EDGE) === EDGE, 'Only 512 x 512 passes are supported in the browser.');
  const cutFrames = new Set(Array.isArray(meta.auto_cut_frames) ? meta.auto_cut_frames.filter(Number.isSafeInteger) : []);
  const names = labels.map((_, index) => `frame_${String(index).padStart(4, '0')}_seedA.exr`);
  requireThat(names.every(name => files.has(name)), 'EXR filenames must start at frame_0000_seedA.exr and be consecutive.');
  return {
    labels, cutFrames, rotations,
    read: async index => decodeExr(await files.get(names[index])()),
  };
}

const halfValues = Float32Array.from({ length: 65536 }, (_, bits) => {
  const sign = bits & 32768 ? -1 : 1;
  const exponent = (bits >> 10) & 31;
  const mantissa = bits & 1023;
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  return exponent === 0 ? sign * mantissa * 2 ** -24 : sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
});

export function fromHalf(values) {
  return values instanceof Uint16Array ? Float32Array.from(values, value => halfValues[value]) : Float32Array.from(values);
}

function exrHeader(reader) {
  const channels = [], attributes = new Set();
  let window, compression, chunkCount, type;
  for (let name; (name = reader.name());) {
    requireThat(!attributes.has(name) && attributes.size < 128, 'Invalid EXR header attributes.');
    attributes.add(name);
    const valueType = reader.name();
    const size = reader.u32();
    requireThat(size <= 1_000_000, 'EXR header attribute exceeds the size limit.');
    const entry = new Reader(reader.take(size));
    if (name === 'channels' && valueType === 'chlist') {
      for (let channel; (channel = entry.name());) {
        const pixelType = entry.u32();
        entry.take(4);
        requireThat([0, 1, 2].includes(pixelType) && entry.u32() === 1 && entry.u32() === 1 && channels.length < 64,
          'Unsupported EXR pixel format or subsampling.');
        const key = channel.split('.').slice(-2).join('.');
        channels.push({ key, pixelType, size: pixelType === 1 ? 2 : 4 });
      }
    } else if (name === 'dataWindow' && valueType === 'box2i') {
      window = Array.from({ length: 4 }, () => entry.i32());
    } else if (name === 'compression') {
      compression = entry.u8();
    } else if (name === 'chunkCount') {
      chunkCount = entry.u32();
    } else if (name === 'type') {
      type = utf8.decode(entry.bytes);
    }
  }
  requireThat(window && window[2] - window[0] + 1 === EDGE && window[3] - window[1] + 1 === EDGE,
    'Every EXR part must have a 512 x 512 data window.');
  requireThat(channels.length && [0, 2, 3].includes(compression) && (!type || type === 'scanlineimage'),
    'Use scanline OpenEXR with NONE, ZIPS or ZIP compression.');
  const lines = compression === 3 ? 16 : 1;
  requireThat(chunkCount == null || chunkCount === EDGE / lines, 'Invalid EXR chunk count.');
  return { channels, window, compression, lines, offsets: [] };
}

async function decodeBlock(payload, size, compression) {
  if (payload.length === size) return payload;
  requireThat(compression && payload.length < size, 'Invalid EXR scanline size.');
  const shuffled = await inflate(payload, size, 'deflate');
  for (let index = 1; index < size; index++) shuffled[index] += shuffled[index - 1] - 128;
  const raw = new Uint8Array(size);
  const middle = Math.ceil(size / 2);
  for (let index = 0; index < size; index++) raw[index] = shuffled[(index >> 1) + (index & 1 ? middle : 0)];
  return raw;
}

export async function decodeExr(bytes) {
  const reader = new Reader(bytes);
  requireThat(reader.u32() === 20000630, 'Not an OpenEXR file.');
  const version = reader.u32();
  requireThat((version & 255) === 2 && !(version & ~0x14ff), 'Use non-deep scanline OpenEXR version 2.');
  const multipart = (version & 0x1000) !== 0;
  const parts = [exrHeader(reader)];
  if (multipart) {
    while (reader.bytes[reader.position]) {
      requireThat(parts.length < 16, 'Too many EXR parts.');
      parts.push(exrHeader(reader));
    }
    reader.take(1);
  }
  const pixels = {}, seen = new Set();
  const halfChannels = new Set();
  for (const part of parts) {
    requireThat(part.window.every((value, index) => value === parts[0].window[index]), 'EXR part windows do not align.');
    for (const channel of part.channels) {
      if (!required.includes(channel.key)) continue;
      requireThat(!seen.has(channel.key) && channel.pixelType > 0, `Unsupported EXR channel: ${channel.key}.`);
      seen.add(channel.key);
      if (channel.pixelType === 1) halfChannels.add(channel.key);
      if (needed.has(channel.key)) pixels[channel.key] = new Float32Array(PIXELS);
    }
    for (let row = 0; row < EDGE; row += part.lines) part.offsets.push(reader.offset());
  }
  requireThat(required.every(name => seen.has(name)), 'EXR is missing required Combined, Depth, Normal, Vector or albedo passes.');
  const headerEnd = reader.position;
  for (const [index, part] of parts.entries()) {
    if (!part.channels.some(channel => needed.has(channel.key))) continue;
    const bytesPerRow = EDGE * part.channels.reduce((sum, channel) => sum + channel.size, 0);
    const rows = new Set();
    for (const offset of part.offsets) {
      requireThat(offset >= headerEnd, 'Invalid EXR scanline offset.');
      const block = new Reader(bytes, offset);
      requireThat(!multipart || block.i32() === index, 'EXR chunk belongs to another part.');
      const row = block.i32() - part.window[1];
      requireThat(row >= 0 && row < EDGE && row % part.lines === 0 && !rows.has(row), 'Invalid EXR scanline index.');
      rows.add(row);
      const raw = await decodeBlock(block.take(block.u32()), bytesPerRow * part.lines, part.compression);
      const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
      let cursor = 0;
      for (let line = 0; line < part.lines; line++) {
        for (const channel of part.channels) {
          const dest = pixels[channel.key];
          if (dest) {
            const base = (row + line) * EDGE;
            for (let col = 0; col < EDGE; col++) dest[base + col] = channel.size === 2
              ? halfValues[view.getUint16(cursor + 2 * col, true)] : view.getFloat32(cursor + 4 * col, true);
          }
          cursor += channel.size * EDGE;
        }
      }
    }
  }
  return Object.defineProperty(pixels, 'halfChannels', { value: halfChannels });
}