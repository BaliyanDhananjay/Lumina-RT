import { MAX_ARCHIVE } from './exr.js';

const byId = id => document.getElementById(id);
const sampleURL = new URL('./samples/dog_exr_6f.zip', import.meta.url);
const workerURL = new URL('./denoise.worker.js', import.meta.url);
const picture = byId('picture'), scrub = byId('scrub'), clip = byId('clip');
const status = byId('status'), progress = byId('progress');
const state = { demo: null, local: null, sequence: null, index: 0, fps: 24, playing: false, paint: 0, animation: 0, last: 0, task: null };
const images = new Map();

const labelText = label => String(label).padStart(3, '0');
const providerName = name => name === 'webgpu' ? 'WebGPU' : 'WASM (1 thread)';

function showError(message) {
  const element = byId('viewer-error');
  element.textContent = message || '';
  element.hidden = !message;
}

function decode(url) {
  if (!images.has(url)) {
    const image = new Image();
    image.src = url;
    images.set(url, image.decode().catch(error => { images.delete(url); throw error; }));
    if (images.size > 24) images.delete(images.keys().next().value);
  }
  return images.get(url);
}

function updateTransport() {
  const { sequence, index } = state;
  if (!sequence?.frames.length) return;
  const frame = sequence.frames[index];
  scrub.max = sequence.frames.length - 1;
  scrub.value = index;
  scrub.setAttribute('aria-valuetext', `Frame ${frame.label}`);
  byId('frame-label').textContent = `${labelText(frame.label)} / ${labelText(sequence.frames.at(-1).label)}`;
  const cut = sequence.frames.findIndex(item => item.cut);
  const marker = byId('cut');
  marker.hidden = byId('cut-label').hidden = cut < 0;
  if (cut >= 0) {
    byId('track').style.setProperty('--cut', `${100 * cut / Math.max(1, sequence.frames.length - 1)}%`);
    marker.title = `Camera cut or gap at frame ${sequence.frames[cut].label}`;
    byId('cut-label').textContent = `CUT AT ${labelText(sequence.frames[cut].label)}`;
  }
}

async function showFrame(index) {
  const sequence = state.sequence;
  if (!sequence?.frames.length) return;
  state.index = Math.max(0, Math.min(sequence.frames.length - 1, index));
  updateTransport();
  const target = sequence.frames[state.index];
  const paint = ++state.paint;
  try {
    await Promise.all([decode(target.left), decode(target.right)]);
    if (paint !== state.paint) return;
    byId('before').src = target.left;
    byId('after').src = target.right;
    picture.dataset.frame = target.label;
    for (let offset = 1; offset <= 2 && offset < sequence.frames.length; offset++) {
      const next = sequence.frames[(index + offset) % sequence.frames.length];
      void Promise.allSettled([decode(next.left), decode(next.right)]);
    }
  } catch {
    if (paint === state.paint) showError(`Frame ${target.label} could not be displayed.`);
  }
}

function animate(timestamp) {
  if (!state.playing) return;
  const interval = 1000 / state.fps;
  const steps = Math.floor((timestamp - state.last) / interval);
  if (steps > 0) {
    state.last += steps * interval;
    void showFrame((state.index + steps) % state.sequence.frames.length);
  }
  state.animation = requestAnimationFrame(animate);
}

function setPlayback(playing) {
  state.playing = playing && (state.sequence?.frames.length || 0) > 1;
  const button = byId('play');
  button.querySelector('use').setAttribute('href', state.playing ? '#pause-icon' : '#play-icon');
  button.title = state.playing ? 'Pause' : 'Play';
  button.setAttribute('aria-label', button.title);
  cancelAnimationFrame(state.animation);
  if (state.playing) {
    state.last = performance.now();
    state.animation = requestAnimationFrame(animate);
  }
}

function switchView(fullClip) {
  setPlayback(false);
  byId('wipe-view').hidden = fullClip;
  byId('clip-view').hidden = !fullClip;
  byId('wipe-tab').setAttribute('aria-pressed', !fullClip);
  byId('clip-tab').setAttribute('aria-pressed', fullClip);
  if (fullClip && !clip.getAttribute('src')) clip.src = new URL('./dog/compare.mp4', import.meta.url).href;
  if (!fullClip) clip.pause();
}

function setSequence(sequence) {
  switchView(false);
  state.sequence = sequence;
  byId('sequence-name').textContent = sequence.name;
  byId('back-demo').hidden = sequence === state.demo;
  void showFrame(0);
}

function clearLocal() {
  for (const frame of state.local?.frames || []) {
    URL.revokeObjectURL(frame.left);
    URL.revokeObjectURL(frame.right);
    images.delete(frame.left);
    images.delete(frame.right);
  }
  state.local = null;
}

function setJob(text, { error = false, phase = '', enabled = Boolean(state.task) } = {}) {
  const job = byId('job');
  job.hidden = false;
  job.dataset.phase = phase;
  job.dataset.error = String(error);
  status.textContent = text;
  byId('choose').disabled = byId('try-sample').disabled = byId('backend').disabled = enabled;
  byId('cancel').hidden = !enabled;
}

function finishJob(task, message, options) {
  if (state.task !== task) return;
  task.worker?.terminate();
  task.abort.abort();
  state.task = null;
  setJob(message, options);
}

async function startJob(file) {
  if (state.task) return;
  progress.value = 0;
  delete byId('job').dataset.provider;
  if (file && (!/\.zip$/i.test(file.name) || file.size > MAX_ARCHIVE)) {
    setJob('Choose an EXR ZIP under 100 MB.', { error: true, phase: 'error' });
    return;
  }
  const task = { abort: new AbortController(), worker: null, ms: 0 };
  state.task = task;
  setJob(file ? 'Opening EXR ZIP…' : 'Getting the six-frame dog sample…', { phase: 'loading' });
  showError('');
  try {
    if (!file) {
      const response = await fetch(sampleURL, { signal: task.abort.signal });
      if (!response.ok) throw new Error('The dog sample could not be loaded.');
      file = await response.blob();
    }
    if (state.task !== task) return;
    const local = { name: 'On-device result', frames: [] };
    const worker = task.worker = new Worker(workerURL, { type: 'module' });
    worker.onerror = () => finishJob(task, 'This browser could not start the denoiser.', { phase: 'error', error: true });
    worker.onmessage = ({ data }) => {
      if (state.task !== task) return;
      if (data.provider) byId('job').dataset.provider = data.provider;
      switch (data.type) {
        case 'status':
          progress.max = data.frames;
          setJob(data.phase === 'running' ? `0 / ${data.frames} · ${providerName(data.provider)}` : 'Loading the browser compute runtime…', { phase: data.phase });
          break;
        case 'frame': {
          const first = !local.frames.length;
          if (first) {
            clearLocal();
            state.local = local;
          }
          local.frames.push({ label: data.label, left: URL.createObjectURL(data.left), right: URL.createObjectURL(data.right), blob: data.right, cut: data.cut });
          task.ms += data.ms;
          progress.value = local.frames.length;
          setJob(`${local.frames.length} / ${data.frames} · ${providerName(data.provider)} · ${Math.round(data.ms)} ms/frame`, { phase: 'running' });
          if (first) setSequence(local);
          else if (state.sequence === local) updateTransport();
          break;
        }
        case 'done':
          finishJob(task, `${local.frames.length} / ${data.labels.length} · ${providerName(data.provider)} · ${Math.round(task.ms / local.frames.length)} ms/frame mean`, { phase: 'done' });
          break;
        case 'error':
          finishJob(task, data.message, { phase: 'error', error: true });
          break;
      }
    };
    worker.postMessage({ file, prefer: byId('backend').value });
  } catch (error) {
    finishJob(task, error.message || 'Could not open the ZIP.', { phase: 'error', error: true });
  }
}

function downloadFrame() {
  const frame = state.sequence?.frames[state.index];
  if (!frame) return;
  const save = blob => {
    if (!blob) return;
    const link = document.createElement('a');
    const url = URL.createObjectURL(blob);
    link.href = url;
    link.download = `denoised_${String(frame.label).padStart(4, '0')}.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 15000);
  };
  if (frame.blob) save(frame.blob);
  else {
    const image = new Image();
    image.src = frame.right;
    void image.decode().then(() => {
      const canvas = document.createElement('canvas');
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      canvas.getContext('2d').drawImage(image, 0, 0);
      canvas.toBlob(save, 'image/png');
    }).catch(() => showError('Could not make a PNG from the selected frame.'));
  }
}

function atmosphere() {
  const canvas = byId('ambience'), context = canvas.getContext('2d');
  if (!context) return;
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let last = 0;
  function draw(time) {
    if (time - last >= 95) {
      last = time;
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.fillStyle = '#a7e8bc16';
      for (let index = 0; index < 105; index++) {
        const col = (index * 137.3) % canvas.width;
        const row = (index * 91.7 + (motion.matches ? 0 : time / 260)) % canvas.height;
        context.fillRect(col, row, 1, 1);
      }
    }
    if (!motion.matches && !document.hidden) requestAnimationFrame(draw);
  }
  function resize() {
    canvas.width = innerWidth;
    canvas.height = innerHeight;
    last = 0;
    if (motion.matches) draw(100);
  }
  resize();
  addEventListener('resize', resize);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && !motion.matches) requestAnimationFrame(draw); });
  if (!motion.matches) requestAnimationFrame(draw);
}

byId('wipe').addEventListener('input', event => picture.style.setProperty('--wipe', `${event.target.value}%`));
scrub.addEventListener('input', () => { setPlayback(false); void showFrame(Number(scrub.value)); });
byId('play').addEventListener('click', () => setPlayback(!state.playing));
byId('wipe-tab').addEventListener('click', () => switchView(false));
byId('clip-tab').addEventListener('click', () => switchView(true));
clip.addEventListener('error', () => showError('The full comparison video could not be played.'));
byId('save-frame').addEventListener('click', downloadFrame);
for (const selector of ['[data-fps]', '[data-zoom]']) {
  const group = document.querySelectorAll(selector);
  for (const button of group) button.addEventListener('click', () => {
    group.forEach(peer => peer.setAttribute('aria-pressed', peer === button));
    if (button.dataset.fps) state.fps = Number(button.dataset.fps);
    if (button.dataset.zoom) {
      picture.style.setProperty('--zoom', button.dataset.zoom);
      picture.dataset.zoomed = button.dataset.zoom !== '1';
    }
  });
}

const fileInput = byId('file-input'), drop = byId('drop-zone');
byId('choose').addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  if (fileInput.files?.length) void startJob(fileInput.files[0]);
  fileInput.value = '';
});
drop.addEventListener('dragover', event => { event.preventDefault(); if (!state.task) drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', event => {
  event.preventDefault();
  drop.classList.remove('over');
  if (event.dataTransfer.files.length) void startJob(event.dataTransfer.files[0]);
});
byId('try-sample').addEventListener('click', () => void startJob());
byId('cancel').addEventListener('click', () => { if (state.task) finishJob(state.task, 'Cancelled. Files stayed in this tab.', { phase: 'cancelled' }); });
byId('back-demo').addEventListener('click', () => { if (state.demo) setSequence(state.demo); });
addEventListener('pagehide', () => { state.task?.worker?.terminate(); state.task?.abort.abort(); clearLocal(); });

atmosphere();
try {
  const response = await fetch(new URL('./dog/report.json', import.meta.url));
  if (!response.ok) throw new Error('Could not load the Oak Track report.');
  const report = await response.json();
  const cuts = new Set(report.history_resets.map(item => item.frame));
  const paths = report.frame_numbers.map(label => {
    const number = String(label).padStart(4, '0');
    return { label, left: `dog/noisy_${number}.webp`, right: `dog/denoised_${number}.webp`, cut: cuts.has(label) };
  });
  state.demo = { name: 'Oak Track · demo', frames: paths };
  if (!state.local) setSequence(state.demo);
  const { noisy, denoised } = report.metrics;
  byId('psnr').textContent = `${noisy.psnr.toFixed(2)} → ${denoised.psnr.toFixed(2)} dB`;
  byId('ssim').textContent = `${noisy.ssim.toFixed(3)} → ${denoised.ssim.toFixed(3)}`;
} catch (error) {
  showError(error.message);
}