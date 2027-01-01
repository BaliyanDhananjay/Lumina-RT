/* LuminaRT local studio (v3.1): one classic script, no framework, no network except this server.
   Every piece of text that comes from the server or the user (file names, log lines, warnings, errors) reaches the page through textContent only.
   The server sends a strict Content-Security-Policy: no inline scripts or styles, so styling is done with classes and the CSSOM. */
(function () {
  'use strict';

  // ---------------------------------------------------------------------------------------------------------------- helpers
  const $ = function (id) { return document.getElementById(id); };
  const clamp = function (v, lo, hi) { return Math.min(hi, Math.max(lo, v)); };
  const nf = new Intl.NumberFormat('en-US');

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) { node.className = cls; }
    if (text !== undefined && text !== null) { node.textContent = text; }
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) { node.removeChild(node.firstChild); }
  }

  function fmtBytes(n) {
    if (typeof n !== 'number' || !isFinite(n)) { return '-'; }
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0;
    let v = n;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
    return (i === 0 ? String(Math.round(v)) : v.toFixed(v >= 100 ? 0 : 1)) + ' ' + units[i];
  }

  function fmtDuration(s) {
    if (typeof s !== 'number' || !isFinite(s)) { return ''; }
    const t = Math.max(0, Math.round(s));
    const h = Math.floor(t / 3600);
    const m = Math.floor((t % 3600) / 60);
    const sec = t % 60;
    if (h) { return h + 'h ' + String(m).padStart(2, '0') + 'm'; }
    if (m) { return m + 'm ' + String(sec).padStart(2, '0') + 's'; }
    return sec + 's';
  }

  // 3 significant digits below 1000, thousands separators above
  function num(n, digits) {
    if (typeof n !== 'number' || !isFinite(n)) { return '-'; }
    const a = Math.abs(n);
    if (a >= 1000) { return nf.format(Math.round(n)); }
    if (a === 0) { return '0'; }
    return String(Number(n.toPrecision(digits || 3)));
  }

  function count(n) {
    return typeof n === 'number' && isFinite(n) ? nf.format(n) : '-';
  }

  // the name of a frame file: denoised_{label:04d}.png, a negative Blender frame prints as -001
  function padFrame(label) {
    const neg = label < 0;
    return (neg ? '-' : '') + String(Math.abs(label)).padStart(neg ? 3 : 4, '0');
  }

  const STAGE_LABEL = {
    uploading: 'Uploading', preparing: 'Preparing', rendering: 'Blender Rendering', denoising: 'LuminaRT Denoising',
    packaging: 'Packaging', done: 'Done', queued: 'Queued', failed: 'Failed', cancelled: 'Cancelled'
  };
  const STEP_ORDER = ['uploading', 'preparing', 'rendering', 'denoising', 'packaging', 'done'];
  const TERMINAL = ['done', 'failed', 'cancelled'];

  const metaToken = document.querySelector('meta[name="luminart-token"]');
  const TOKEN = metaToken ? metaToken.getAttribute('content') : '';

  // ---------------------------------------------------------------------------------------------------------------- state
  const S = {
    health: null, healthTimer: 0, online: null,
    file: null, kind: null,
    job: null, jobId: null,
    es: null, esOpened: false, esFailures: 0, pollTimer: 0, attach: 0, since: 0, logLast: 0,
    xhr: null, upload: null, shown: null
  };

  // ---------------------------------------------------------------------------------------------------------------- api
  async function api(method, path, body) {
    const headers = {};
    if (method !== 'GET') { headers['X-LuminaRT-Token'] = TOKEN; }
    const res = await fetch(path, { method: method, headers: headers, body: body, cache: 'no-store' });
    let data = null;
    const ctype = res.headers.get('Content-Type') || '';
    if (ctype.indexOf('application/json') >= 0) {
      try { data = await res.json(); } catch (e) { data = null; }
    }
    if (!res.ok) {
      const err = new Error((data && data.error) || ('HTTP ' + res.status));
      err.status = res.status;
      err.code = data && data.code;
      throw err;
    }
    return data;
  }

  // ---------------------------------------------------------------------------------------------------------------- messages
  function showError(message) {
    const box = $('error-box');
    box.textContent = message;
    box.hidden = false;
  }

  function clearError() {
    const box = $('error-box');
    box.textContent = '';
    box.hidden = true;
  }

  // ---------------------------------------------------------------------------------------------------------------- server health
  function setPill(cls, text, title) {
    const pill = $('server-status');
    pill.className = 'status ' + cls;
    pill.textContent = text;
    pill.title = title || text;
  }

  function scheduleHealth(ms) {
    if (S.healthTimer) { clearTimeout(S.healthTimer); }
    S.healthTimer = setTimeout(refreshHealth, ms);
  }

  async function refreshHealth() {
    try {
      const h = await api('GET', '/api/health');
      S.health = h;
      S.online = true;
      applyHealth(h);
      scheduleHealth(h.gpu && h.gpu.checked ? 15000 : 2000);
    } catch (e) {
      S.online = false;
      setPill('is-offline', 'offline', 'The local LuminaRT server does not answer: is runtime\\web_ui.py still running?');
      scheduleHealth(3000);
    }
    updateStartState();
  }

  // 'NVIDIA GeForce RTX 3060 Laptop GPU' reads as 'RTX 3060'
  function shortGpu(name) {
    return name ? String(name).replace(/^NVIDIA\s+(GeForce\s+)?/i, '').replace(/\s+Laptop GPU$/i, '') : '';
  }

  function applyHealth(h) {
    const gpu = h.gpu || {};
    const parts = [];
    if (gpu.checked) {
      parts.push(shortGpu(gpu.device) || (gpu.cuda === false ? 'no CUDA GPU' : 'GPU'));
      const providers = gpu.providers || [];
      const ep = providers.indexOf('CUDAExecutionProvider') >= 0 ? 'CUDAExecutionProvider' : providers[0];     // the engine registers CUDA first (ONNX Runtime may list TensorRT before it)
      if (ep) { parts.push(String(ep).replace('ExecutionProvider', '')); }
    } else {
      parts.push('probing the GPU...');
    }
    const b = h.blender || {};
    parts.push(b.present ? ('Blender ' + (b.version || '')).trim() : 'no Blender');
    const tip = ['online'];
    tip.push('LuminaRT UI ' + h.version + ' on ' + (h.server ? h.server.host + ':' + h.server.port : ''));
    if (gpu.checked) { tip.push('providers: ' + (gpu.providers || []).join(', ')); }
    if (gpu.vram_total_gb) { tip.push('VRAM: ' + gpu.vram_total_gb + ' GB'); }
    tip.push('ffmpeg: ' + (h.ffmpeg && h.ffmpeg.present ? 'yes' : 'no'));
    setPill('is-online', parts.join(' · '), tip.join('\n'));

    const sel = $('setting-resolution');
    Array.prototype.forEach.call(sel.options, function (opt) {
      const p = h.presets ? h.presets[opt.value] : null;
      if (!p) { return; }
      if (!opt.dataset.label) { opt.dataset.label = opt.text; }       // applyHealth runs on every poll: always rebuild the text from the original label
      opt.disabled = !p.graph_present;
      opt.text = opt.dataset.label + (p.graph_present ? '' : ' (graph not exported)');
    });
    const demo = h.demo || {};
    const btn = $('btn-demo');
    btn.textContent = demo.available ? 'Load demo (' + demo.frames + ' f)' : 'Load demo (unavailable)';
    btn.dataset.tip = demo.available
      ? 'Opens ' + demo.name + ' in under a second: scrub, wipe, play, read the report.'
      : 'No demo output found. Start the server with --demo-dir pointing at a finished output folder.';
    updateDemoButton();
    const lim = h.limits || {};
    $('footer-info').textContent = 'v' + h.version + ' · uploads up to ' + lim.max_upload_mb + ' MB · finished jobs are removed after ' + lim.job_ttl_hours + ' h';
    if (lim.autoexec_allowed === false) {
      $('setting-autoexec').checked = false;
      $('setting-autoexec').disabled = true;
    }
    updateVram();
  }

  function updateVram() {
    const box = $('vram-warning');
    const res = $('setting-resolution').value;
    if (res !== '1080p') { box.hidden = true; return; }
    const preset = S.health && S.health.presets ? S.health.presets['1080p'] : null;
    const total = S.health && S.health.gpu ? S.health.gpu.vram_total_gb : null;
    const small = total === null || total === undefined || total <= 6.5;
    let text = (preset && preset.warning) || '1080p needs ~4.4 GB of VRAM for ONNX Runtime alone.';
    if (small) {
      text += ' This GPU has ' + (total ? total.toFixed(1) + ' GB' : 'about 6 GB') + ': it will not fit next to a browser or a game.';
    }
    box.textContent = text;
    box.classList.toggle('is-strong', small);
    box.hidden = false;
  }

  // ---------------------------------------------------------------------------------------------------------------- input and settings
  function fileKind(name) {
    const lower = String(name || '').toLowerCase();
    if (lower.endsWith('.blend')) { return 'blend'; }
    if (lower.endsWith('.zip')) { return 'zip'; }
    return null;
  }

  // the chosen file waits on the landing (its chip and the Denoise button) only when the job cannot start by itself
  function showStaged(on) {
    $('file-chip').hidden = !on;
    $('run-row').hidden = !on;
  }

  function setFile(file) {
    if (!file) { return false; }
    const kind = fileKind(file.name);
    if (!kind) { portalReject('Only .blend scenes and .zip EXR sequences are accepted (not ' + (file.name || 'this file') + ').'); return false; }
    const maxMb = S.health && S.health.limits ? S.health.limits.max_upload_mb : 500;
    if (file.size > maxMb * 1024 * 1024) {
      portalReject(file.name + ' is ' + fmtBytes(file.size) + ': the upload limit is ' + maxMb + ' MB (the server option --max-upload-mb raises it).');
      return false;
    }
    if (file.size === 0) { portalReject('This file is empty.'); return false; }
    S.file = file;
    S.kind = kind;
    clearError();
    showStaged(true);
    $('file-kind').textContent = kind === 'blend' ? 'blend' : 'exr zip';
    $('file-name').textContent = file.name;
    $('file-name').title = file.name;
    $('file-size').textContent = fmtBytes(file.size);
    $('dropzone').classList.add('has-file');
    $('mode-blend').classList.toggle('is-active', kind === 'blend');
    $('mode-zip').classList.toggle('is-active', kind === 'zip');
    onKindChange();
    updateStartState();
    showStaged(!!startBlocker(collectSettings()));                      // a job that starts by itself needs no chip (it would push the page about for a moment)
    return true;
  }

  function clearFile() {
    S.file = null;
    S.kind = null;
    $('file-input').value = '';
    showStaged(false);
    $('dropzone').classList.remove('has-file');
    $('mode-blend').classList.remove('is-active');
    $('mode-zip').classList.remove('is-active');
    onKindChange();
    updateStartState();
  }

  // a scene has real resolution / frames / spp / seed / keep-passes / autoexec settings, an EXR zip detects its resolution and ignores the others
  function onKindChange() {
    const zip = S.kind === 'zip';
    const sel = $('setting-resolution');
    const autoOpt = sel.querySelector('option[value="auto"]');
    autoOpt.disabled = !zip;
    if (zip) { sel.value = 'auto'; } else if (sel.value === 'auto') { sel.value = '512'; }
    ['setting-frames', 'setting-spp', 'setting-seed', 'setting-keep-passes'].forEach(function (id) {
      const node = $(id);
      node.disabled = zip;
      const holder = node.closest('.field, .check');
      if (holder) { holder.classList.toggle('is-disabled', zip); }
    });
    const auto = $('setting-autoexec');
    const lim = S.health && S.health.limits ? S.health.limits : {};
    auto.disabled = zip || lim.autoexec_allowed === false;
    const holder = auto.closest('.check');
    if (holder) { holder.classList.toggle('is-disabled', auto.disabled); }
    if (zip) { auto.checked = false; $('setting-keep-passes').checked = false; }
    $('autoexec-warning').classList.toggle('is-armed', auto.checked);
    updateVram();
  }

  function setFieldError(name, message) {
    const node = document.querySelector('[data-error-for="' + name + '"]');
    if (node) { node.textContent = message || ''; }
  }

  function collectSettings() {
    const errors = {};
    const zip = S.kind === 'zip';
    const s = {
      resolution: $('setting-resolution').value, frames: '', spp: 1, seed: 42, cut_frames: '',
      sky_history: $('setting-sky').value, spatial_only: $('setting-spatial').checked, keep_passes: false, allow_autoexec: false
    };
    if (!zip) {
      const frames = $('setting-frames').value.trim();
      if (frames) {
        const m = /^(-?\d+)\s*(?::\s*(-?\d+))?$/.exec(frames);
        if (!m) { errors.frames = 'Use START:END, e.g. 1:24 (or one frame number)'; }
        else {
          const a = Number(m[1]);
          const b = m[2] === undefined ? a : Number(m[2]);
          if (b < a) { errors.frames = 'The end must not be before the start'; } else { s.frames = frames; }
        }
      }
      const spp = $('setting-spp').value.trim();
      if (!/^\d+$/.test(spp) || Number(spp) < 1 || Number(spp) > 4096) { errors.spp = 'A whole number from 1 to 4096'; } else { s.spp = Number(spp); }
      const seed = $('setting-seed').value.trim();
      if (!/^\d+$/.test(seed) || Number(seed) > 2147483647) { errors.seed = 'A whole number from 0'; } else { s.seed = Number(seed); }
      s.keep_passes = $('setting-keep-passes').checked;
      s.allow_autoexec = $('setting-autoexec').checked;
    }
    const cuts = $('setting-cuts').value.trim();
    if (cuts) {
      const toks = cuts.split(/[\s,]+/).filter(Boolean);
      if (toks.every(function (t) { return /^-?\d+$/.test(t); })) { s.cut_frames = toks.join(', '); }
      else { errors.cuts = 'Frame numbers separated by commas'; }
    }
    return { ok: Object.keys(errors).length === 0, settings: s, errors: errors };
  }

  function isBusy() {
    return !!S.xhr || !!(S.job && (S.job.state === 'running' || S.job.state === 'queued'));
  }

  // the demo replaces the job on screen: not while a job is uploading, queued or running (it would be detached from the page, though it keeps running on the server)
  function updateDemoButton() {
    const demo = S.health && S.health.demo ? S.health.demo : {};
    const btn = $('btn-demo');
    const busy = isBusy();
    btn.disabled = !demo.available || busy;
    btn.title = busy && demo.available ? 'Wait for the running job, or cancel it, to open the demo.' : (btn.dataset.tip || '');
  }

  // why a job cannot start now ('' = nothing stands in the way)
  function startBlocker(v) {
    const preset = S.health && S.health.presets ? S.health.presets[v.settings.resolution] : null;
    const blender = S.health && S.health.blender ? S.health.blender : {};
    if (S.xhr) { return 'Uploading...'; }
    if (isBusy()) { return 'A job is running: wait for it or cancel it.'; }
    if (S.online === false) { return 'The server is offline.'; }
    if (!S.file) { return 'Choose a file to begin.'; }
    if (S.kind === 'blend' && S.health && !blender.present) { return 'Blender was not found on this machine: only EXR zips can be denoised.'; }
    if (preset && preset.graph_present === false) { return 'The ' + v.settings.resolution + ' graph is not exported (run src/export_onnx.py).'; }
    if (!v.ok) { return Object.keys(v.errors).map(function (k) { return v.errors[k]; })[0]; }
    return '';
  }

  function updateStartState() {
    const btn = $('btn-start');
    const hint = $('start-hint');
    const v = collectSettings();
    ['frames', 'cuts', 'spp', 'seed'].forEach(function (name) { setFieldError(name, v.errors[name] || ''); });
    if (!v.ok) { toggleSettings(true); }                     // a field that is wrong must be seen
    updateSettingsSummary();
    updateDemoButton();
    const preset = S.health && S.health.presets ? S.health.presets[v.settings.resolution] : null;
    const reason = startBlocker(v);
    btn.disabled = !!reason;
    if (reason) { hint.textContent = reason; }
    else {
      const res = v.settings.resolution === 'auto' ? 'the resolution of the frames' : (preset ? preset.width + 'x' + preset.height : v.settings.resolution);
      hint.textContent = 'Ready: ' + S.file.name + ' → ' + res + (S.kind === 'blend' ? ', ' + v.settings.spp + ' SPP' : '') + '.';
    }
  }

  // a file was dropped or chosen: when nothing stands in the way the job starts at once, with the settings that are on the page
  function autoStart() {
    if (startBlocker(collectSettings())) { return false; }
    startUpload();
    return true;
  }

  // ---------------------------------------------------------------------------------------------------------------- upload
  function startUpload() {
    const v = collectSettings();
    if (!v.ok || !S.file || S.xhr) { return; }
    materialize('burst');
    clearError();
    detachJob();
    closeStudio();
    resetLog();
    renderReport(null);
    renderDownloads(null);
    S.job = null;
    S.shown = null;
    HUD.total = 0;
    hudReport(null);
    $('hud-note').hidden = true;
    $('btn-return').hidden = true;
    $('log-tail').textContent = '';
    if (LIVE) { LIVE.restart(); }
    $('btn-delete').hidden = true;
    const cancelBtn = $('btn-cancel');                      // during the upload, Cancel aborts it (the server removes what it had received)
    cancelBtn.textContent = 'Cancel upload';
    cancelBtn.hidden = false;
    const fd = new FormData();
    fd.append('settings', JSON.stringify(v.settings));      // settings first: the server validates them before it stores the file
    fd.append('file', S.file, S.file.name);
    const xhr = new XMLHttpRequest();
    S.xhr = xhr;
    S.upload = { t0: performance.now(), last: performance.now(), loaded: 0, speed: 0 };
    xhr.open('POST', '/api/jobs');
    xhr.setRequestHeader('X-LuminaRT-Token', TOKEN);
    xhr.upload.onprogress = function (ev) {
      const now = performance.now();
      const u = S.upload;
      if (!u) { return; }
      if (now - u.last >= 250 || ev.loaded === ev.total) {
        const inst = (ev.loaded - u.loaded) / Math.max(0.001, (now - u.last) / 1000);
        u.speed = u.speed ? u.speed * 0.6 + inst * 0.4 : inst;
        u.loaded = ev.loaded;
        u.last = now;
      }
      renderUpload(ev.lengthComputable ? ev.loaded / ev.total : null, ev.loaded, ev.total, u.speed);
    };
    xhr.upload.onload = function () {
      $('progress-text').textContent = 'Uploaded: the server is checking the file...';
    };
    xhr.onload = function () {
      endUploadUi();
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch (e) { data = null; }
      if (xhr.status === 202 && data && data.job_id) {
        attachJob(data.job_id, data.job);
      } else {
        uploadRefused((data && data.error) || ('The server answered HTTP ' + xhr.status + '.'));
      }
      updateStartState();
    };
    xhr.onerror = function () {
      endUploadUi();
      uploadRefused('The upload failed: the connection was closed (the file may be larger than the server accepts, or the server stopped).');
      updateStartState();
    };
    xhr.onabort = function () {
      endUploadUi();
      renderUploadFailed(true);
      if (S.file) { showStaged(true); }
      showView('landing');
      toast('Upload cancelled: nothing was kept on the server.');
      updateStartState();
    };
    renderUpload(0, 0, S.file.size, 0);
    updateStartState();
    showView('processing', { delay: fxOn() ? 260 : 0 });     // the burst plays at the portal first, then the hologram view fades in
    xhr.send(fd);
  }

  // the server (or the network) refused the upload: back to the portal, which shakes, with the reason written out
  function uploadRefused(message) {
    if (S.file) { showStaged(true); }
    renderUploadFailed();
    showView('landing');
    portalReject(message);
  }

  function endUploadUi() {
    S.xhr = null;
    S.upload = null;
    const cancelBtn = $('btn-cancel');
    cancelBtn.textContent = 'Cancel';
    cancelBtn.hidden = true;
  }

  function renderUpload(frac, loaded, total, speed) {
    $('job-name').textContent = S.file ? S.file.name : '';
    const st = $('job-state');
    st.textContent = 'uploading';
    st.className = 'state is-running';
    renderStepper(null, true);
    const bar = $('progress-bar');
    bar.classList.remove('is-failed', 'is-done');
    const fill = bar.querySelector('.progress-fill');
    if (frac === null) { bar.classList.add('is-indeterminate'); fill.style.width = ''; }       // an inline width would hide the sliding bar of the stylesheet
    else {
      bar.classList.remove('is-indeterminate');
      fill.style.width = (frac * 100).toFixed(1) + '%';
      bar.setAttribute('aria-valuenow', String(Math.round(frac * 100)));
    }
    $('progress-text').textContent = 'Uploading ' + fmtBytes(loaded) + ' of ' + fmtBytes(total) +
      (frac !== null ? ' (' + Math.round(frac * 100) + '%)' : '') + (speed ? ' · ' + fmtBytes(speed) + '/s' : '');
    $('job-meta').textContent = 'uploading';
    hudRender(null, { frac: frac, loaded: loaded, total: total, speed: speed });
    holoApply(null, { frac: frac });
  }

  function renderUploadFailed(cancelled) {
    const st = $('job-state');
    st.textContent = cancelled ? 'cancelled' : 'failed';
    st.className = 'state ' + (cancelled ? 'is-cancelled' : 'is-failed');
    const bar = $('progress-bar');
    bar.classList.remove('is-indeterminate');
    if (cancelled) { bar.querySelector('.progress-fill').style.width = '0%'; } else { bar.classList.add('is-failed'); }
    $('progress-text').textContent = cancelled ? 'Upload cancelled: nothing was kept on the server.' : 'The upload did not complete.';
    renderStepper(null, false);
  }

  // ---------------------------------------------------------------------------------------------------------------- following a job
  function attachJob(id, snapshot) {
    detachJob();
    S.jobId = id;
    try { sessionStorage.setItem('luminart.job', id); } catch (e) { /* private mode */ }
    S.since = 0;
    S.shown = null;
    resetLog();
    if (snapshot) { renderJob(snapshot); }
    openEvents(id);
  }

  function detachJob() {
    S.attach += 1;
    if (S.es) { S.es.close(); S.es = null; }
    if (S.pollTimer) { clearInterval(S.pollTimer); S.pollTimer = 0; }
  }

  // the server no longer knows the job (deleted, expired by the TTL, or the server was restarted): nothing of it can be shown or followed any more
  function jobGone() {
    resetToLanding();
    showError('This job no longer exists on the server (it was deleted, it expired, or the server was restarted).');
  }

  function openEvents(id) {
    if (!('EventSource' in window)) { startPolling(id); return; }
    const es = new EventSource('/api/jobs/' + id + '/events');
    S.es = es;
    S.esOpened = false;
    S.esFailures = 0;
    es.onopen = function () { S.esOpened = true; S.esFailures = 0; };
    ['snapshot', 'state', 'progress', 'log', 'end'].forEach(function (type) {
      es.addEventListener(type, function (ev) {
        let data = null;
        try { data = JSON.parse(ev.data); } catch (e) { return; }
        if (ev.lastEventId) { S.since = Number(ev.lastEventId) || S.since; }
        handleEvent(type, data);
      });
    });
    es.onerror = function () {
      if (S.es !== es) { return; }
      S.esFailures += 1;
      // CLOSED: the browser gave up (the server answered the stream with an error: a restarted server does not know the job, and says 404). CONNECTING: it retries by itself,
      // which is right for a dropped connection but not for a stream that never opened. Either way the status endpoint takes over.
      if (es.readyState === EventSource.CLOSED || (!S.esOpened && S.esFailures >= 3)) {
        es.close();
        S.es = null;
        startPolling(id);
      }
    };
  }

  function handleEvent(type, data) {
    if (type === 'snapshot') {
      renderJob(data);
    } else if (type === 'state') {
      if (S.job) { renderJob(Object.assign({}, S.job, { state: data.state, stage: data.stage, queue_position: data.queue_position, error: data.error,
        cancellable: data.state === 'queued' || data.state === 'running', deletable: TERMINAL.indexOf(data.state) >= 0 })); }
    } else if (type === 'progress') {
      if (S.job) { renderJob(Object.assign({}, S.job, { progress: data })); }
    } else if (type === 'log') {
      appendLog(data.i, data.line);
    } else if (type === 'end') {
      if (S.es) { S.es.close(); S.es = null; }
      finalizeJob(S.jobId);
    }
  }

  function startPolling(id) {
    if (S.pollTimer) { clearInterval(S.pollTimer); }
    const mine = S.attach;
    const tick = async function () {
      try {
        const job = await api('GET', '/api/jobs/' + id + '?since=' + S.since);
        if (mine !== S.attach) { return; }                 // another job (or the demo) was opened while this request was in flight
        (job.events || []).forEach(function (ev) {
          S.since = Math.max(S.since, ev.id);
          if (ev.type === 'log') { appendLog(ev.data.i, ev.data.line); }
        });
        delete job.events;
        renderJob(job);
        if (TERMINAL.indexOf(job.state) >= 0) {
          clearInterval(S.pollTimer);
          S.pollTimer = 0;
          onFinished(job);
        }
      } catch (e) {
        if (mine === S.attach && e.status === 404) { jobGone(); }
      }
    };
    S.pollTimer = setInterval(tick, 1000);
    tick();
  }

  async function finalizeJob(id) {
    const mine = S.attach;
    try {
      const job = await api('GET', '/api/jobs/' + id);
      if (mine !== S.attach) { return; }
      renderJob(job);
      onFinished(job);
    } catch (e) {
      if (mine !== S.attach) { return; }
      if (e.status === 404) { jobGone(); } else { showError('Could not read the final job status: ' + e.message); }
    }
  }

  function onFinished(job) {
    if (S.shown === job.id) { return; }                      // the stream's end and a poll can both report it: the hand-over happens once
    S.shown = job.id;
    renderReport(job);
    renderDownloads(job);
    if (job.state === 'done') { openStudio(job); hudReport(job); completeJob(job); }
    else if (job.error) { showError(job.error); }
    updateStartState();
  }

  // ---------------------------------------------------------------------------------------------------------------- job view
  function stateLabel(job) {
    if (job.state === 'queued') { return 'queued · position ' + (job.queue_position || 1); }
    if (job.state === 'running') { return (STAGE_LABEL[job.stage] || job.stage).toLowerCase(); }
    return job.state;
  }

  function renderJob(job) {
    S.job = job;
    if (!job) { return; }
    const name = $('job-name');
    name.textContent = job.name || job.id;
    name.title = job.name || '';
    const st = $('job-state');
    st.textContent = stateLabel(job);
    st.className = 'state is-' + job.state;
    renderStepper(job, false);
    renderProgress(job);
    $('btn-cancel').textContent = 'Cancel';
    $('btn-cancel').hidden = !job.cancellable;
    $('btn-delete').hidden = !job.deletable;
    $('btn-return').hidden = !(job.state === 'failed' || job.state === 'cancelled');
    $('job-meta').textContent = jobMeta(job);
    hudRender(job, null);
    holoApply(job, null);
    hudNote(job);
    if (job.state === 'failed' && job.error) { showError(job.error); toggleLog(true); }
    if (job.state !== 'done' && job.kind !== 'demo') { showView('processing'); }
    updateStartState();
  }

  function renderStepper(job, uploading) {
    const list = $('stage-stepper');
    list.hidden = !!(job && job.kind === 'demo');
    const items = list.querySelectorAll('li');
    const stages = job && job.stages ? job.stages : ['preparing', 'rendering', 'denoising', 'packaging'];
    let current = -1;
    if (uploading) { current = 0; }
    else if (job) {
      let stage = job.stage;
      if (job.state === 'failed' || job.state === 'cancelled') { stage = job.progress && STEP_ORDER.indexOf(job.progress.stage) >= 0 ? job.progress.stage : 'preparing'; }
      current = stage === 'queued' ? 1 : STEP_ORDER.indexOf(stage);
    }
    Array.prototype.forEach.call(items, function (li) {
      const name = li.getAttribute('data-stage');
      const idx = STEP_ORDER.indexOf(name);
      const present = name === 'uploading' || name === 'done' || stages.indexOf(name) >= 0 || !job;
      li.hidden = !present && name === 'rendering';
      li.className = '';
      if (current < 0) { return; }
      if (idx < current) { li.classList.add('is-done'); }
      else if (idx === current) {
        if (uploading) { li.classList.add('is-active'); }
        else if (job.state === 'done') { li.classList.add('is-done'); }
        else if (job.state === 'failed') { li.classList.add('is-failed'); }
        else if (job.state === 'cancelled') { li.classList.add('is-cancelled'); }
        else if (job.state === 'running') { li.classList.add('is-active'); }
      }
    });
  }

  function renderProgress(job) {
    const p = job.progress || {};
    const bar = $('progress-bar');
    const fill = bar.querySelector('.progress-fill');
    const text = $('progress-text');
    bar.classList.remove('is-indeterminate', 'is-failed', 'is-done');
    let pct = 0;
    let line = '';
    const elapsed = job.started_at && job.finished_at ? job.finished_at - job.started_at : null;
    if (job.kind === 'demo') {
      pct = 100;
      bar.classList.add('is-done');
      line = 'Demo output · ' + count(p.total) + ' frames, no rendering needed';
    } else if (job.state === 'done') {
      pct = 100;
      bar.classList.add('is-done');
      line = 'Done' + (elapsed ? ' in ' + fmtDuration(elapsed) : '');
    } else if (job.state === 'failed') {
      bar.classList.add('is-failed');
      pct = 100;
      line = 'Failed: the reason is below, the log has the rest.';
    } else if (job.state === 'cancelled') {
      pct = 0;
      line = 'Cancelled';
    } else if (job.state === 'queued') {
      bar.classList.add('is-indeterminate');
      line = 'Queued · position ' + (job.queue_position || 1) + ': one GPU job runs at a time.';
    } else if (p.total && typeof p.fraction === 'number') {
      pct = clamp(p.fraction * 100, 0, 100);
      line = EXPLAIN[p.stage || job.stage] || ((STAGE_LABEL[p.stage] || p.stage) + ' · frame ' + p.frame + ' / ' + p.total);
    } else {
      bar.classList.add('is-indeterminate');
      line = (p.message && p.message !== job.stage ? p.message + '. ' : '') + (EXPLAIN[p.stage || job.stage] || ((STAGE_LABEL[p.stage] || STAGE_LABEL[job.stage] || job.stage) + '...'));
    }
    if (bar.classList.contains('is-indeterminate')) { fill.style.width = ''; }        // the stylesheet animates it (an inline 0% would hide it)
    else { fill.style.width = pct.toFixed(1) + '%'; }
    bar.setAttribute('aria-valuenow', String(Math.round(pct)));
    text.textContent = line;
  }

  // ---------------------------------------------------------------------------------------------------------------- log
  function resetLog() {
    clearNode($('log'));
    $('log-jump').hidden = true;
    S.logLast = 0;
  }

  function lineClass(line) {
    if (/\b(error|failed|traceback|exception)\b/i.test(line)) { return ' err'; }
    if (/\bwarn(ing)?\b/i.test(line)) { return ' warn'; }
    if (/^(\[export\]|phase [AB]|render_and_denoise|denoise_seq)/.test(line)) { return ' info'; }
    if (/^\$/.test(line)) { return ' dim'; }
    return '';
  }

  function appendLog(i, line) {
    if (typeof i === 'number') {
      if (i <= S.logLast) { return; }
      S.logLast = i;
    }
    const box = $('log');
    const nearBottom = box.scrollTop + box.clientHeight >= box.scrollHeight - 28;
    box.appendChild(el('span', 'line' + lineClass(line), line));
    $('log-tail').textContent = line;
    while (box.childNodes.length > 500) { box.removeChild(box.firstChild); }
    if (nearBottom) { box.scrollTop = box.scrollHeight; $('log-jump').hidden = true; }
    else { $('log-jump').hidden = false; }
  }

  // ---------------------------------------------------------------------------------------------------------------- report and downloads
  function stat(label, value, sub, cls) {
    const d = el('div', 'stat' + (cls ? ' ' + cls : ''));
    d.appendChild(el('span', 'k', label));
    d.appendChild(el('span', 'v', value));
    if (sub) { d.appendChild(el('span', 's', sub)); }
    return d;
  }

  function group(title, stats) {
    const wrap = el('div');
    wrap.appendChild(el('h3', null, title));
    const grid = el('div', 'stat-grid');
    stats.forEach(function (s) { grid.appendChild(s); });
    wrap.appendChild(grid);
    return wrap;
  }

  function badge(text, cls) { return el('span', 'badge' + (cls ? ' ' + cls : ''), text); }

  // the reasons report.json gives for a history reset and the colour class of each tick: the guard's own resets share one colour, anything unknown reads as a cut
  const RESET_CLASS = { cut: 'cut', camera_change: 'camera_change', gap: 'gap', nonfinite_reset: 'guard', runaway_reset: 'guard' };

  function resetClass(reason) {
    return RESET_CLASS[reason] || 'cut';
  }

  function renderReport(job) {
    const panel = $('health-panel');
    const warnBox = $('report-warnings');
    clearNode(panel);
    clearNode(warnBox);
    warnBox.hidden = true;
    const r = job && job.report;
    $('report-sum').textContent = r ? reportSummary(r) : '';
    if (!r) {
      panel.appendChild(el('p', 'muted', "The run's report.json appears here."));
      return;
    }
    const top = el('div', 'health-top');
    top.appendChild(badge('status: ' + (r.status || 'unknown'), r.status === 'ok' ? 'badge-ok' : 'badge-warning'));
    if (r.mode) { top.appendChild(badge(r.mode)); }
    if (r.resolution) { top.appendChild(badge(r.resolution.width + 'x' + r.resolution.height)); }
    if (r.execution_provider) { top.appendChild(badge(String(r.execution_provider).replace('ExecutionProvider', '') + (r.precision ? ' ' + r.precision : ''))); }
    if (typeof r.frames === 'number') { top.appendChild(badge(r.frames + (r.frames === 1 ? ' frame' : ' frames'))); }
    if (r.sky_history && r.mode === 'temporal') { top.appendChild(badge('sky history ' + r.sky_history)); }
    if (r.working_space) { top.appendChild(badge(r.working_space, r.working_space === 'Linear Rec.709' ? '' : 'badge-warning')); }
    panel.appendChild(top);

    const t = r.timing_ms && r.timing_ms.engine_total_per_frame;
    const st = r.stability || {};
    const lo = r.linear_output || {};
    const perf = [];
    if (t) {
      perf.push(stat('ms / frame', num(t.mean, 3), 'median ' + num(t.median, 3) + ' · p95 ' + num(t.p95, 3)));
      perf.push(stat('engine FPS', num(t.mean > 0 ? 1000 / t.mean : null, 3), 'mean of the ONNX Runtime engine'));
    }
    if (r.vram_gb && typeof r.vram_gb.process_gb === 'number') { perf.push(stat('VRAM (process)', r.vram_gb.process_gb.toFixed(2) + ' GB', 'peak ' + (r.vram_gb.peak_process_gb || r.vram_gb.process_gb).toFixed(2) + ' GB')); }
    if (perf.length) { panel.appendChild(group('Speed', perf)); }

    panel.appendChild(group('Radiance', [
      stat('max written', num(st.max_written_radiance, 4), 'largest value in the linear EXRs', st.max_written_radiance > 1e4 ? 'is-bad' : ''),
      stat('min raw', num(st.min_raw_radiance, 3), 'before the clamp to 0'),
      stat('raw negative values', count(lo.raw_negative_values), (lo.frames_with_negative_values !== undefined ? 'in ' + count(lo.frames_with_negative_values) + ' frame(s) · ' : '') + 'clamped to 0 in the EXR')
    ]));

    const bad = function (n) { return n > 0 ? 'is-bad' : 'is-good'; };
    panel.appendChild(group('Stability guard', [
      stat('held by the ceiling', count(st.ceiling_limited_pixels), 'px in ' + count(st.ceiling_limited_frames) + ' frame(s) · routine for HDR highlights', st.ceiling_limited_pixels > 0 ? 'is-warn' : ''),
      stat('runaway pixels', count(st.runaway_clamped_pixels), (st.runaway_frames || []).length ? 'frames ' + st.runaway_frames.slice(0, 6).join(', ') : 'none', bad(st.runaway_clamped_pixels)),
      stat('non-finite input replaced', count(st.nonfinite_input_replaced), '', bad(st.nonfinite_input_replaced)),
      stat('non-finite output replaced', count(st.nonfinite_network_replaced), '', bad(st.nonfinite_network_replaced)),
      stat('non-finite in EXRs', count(st.nonfinite_written_exr), '', bad(st.nonfinite_written_exr))
    ]));

    const resets = Array.isArray(r.history_resets) ? r.history_resets : [];
    const wrap = el('div');
    wrap.appendChild(el('h3', null, 'History resets (' + resets.length + ')'));
    if (!resets.length) { wrap.appendChild(el('p', 'muted', 'None: one continuous shot.')); }
    else {
      const list = el('ul', 'reset-list');
      resets.slice(0, 60).forEach(function (rs) {
        list.appendChild(el('li', 'r-' + resetClass(rs.reason), 'frame ' + rs.frame + ' · ' + rs.reason + (rs.after_this_frame ? ' (after)' : '')));
      });
      wrap.appendChild(list);
      if (resets.length > 60) { wrap.appendChild(el('p', 'hint', '+ ' + (resets.length - 60) + ' more in report.json')); }
    }
    panel.appendChild(wrap);

    const more = [];
    if (r.exposure) { more.push(stat('exposure', typeof r.exposure.value === 'number' ? num(r.exposure.value, 3) : String(r.exposure.mode), r.exposure.mode + (r.exposure.locked_on_frame !== null && r.exposure.locked_on_frame !== undefined ? ' · locked on frame ' + r.exposure.locked_on_frame : ''))); }
    if (r.metrics && r.metrics.denoised) {
      more.push(stat('PSNR vs reference', num(r.metrics.noisy && r.metrics.noisy.psnr, 3) + ' → ' + num(r.metrics.denoised.psnr, 3) + ' dB', r.metrics.frames_scored + ' reference frame(s)'));
      more.push(stat('SSIM vs reference', num(r.metrics.noisy && r.metrics.noisy.ssim, 3) + ' → ' + num(r.metrics.denoised.ssim, 3)));
    }
    const b = r.bridge;
    if (b) {
      more.push(stat('Blender', String(b.blender_version || '-'), (b.gpu_backend || 'CPU') + ' · ' + (b.seconds ? 'render ' + num(b.seconds.blender, 3) + ' s' : '')));
      more.push(stat('.blend unchanged', b.blend_unchanged ? 'yes' : 'NO', 'SHA-256 compared before and after', b.blend_unchanged ? 'is-good' : 'is-bad'));
    }
    if (more.length) { panel.appendChild(group('Run', more)); }

    if (Array.isArray(r.notes) && r.notes.length) {
      const nw = el('div');
      nw.appendChild(el('h3', null, 'Notes'));
      const ul = el('ul', 'notes');
      r.notes.slice(0, 12).forEach(function (n) { ul.appendChild(el('li', null, String(n))); });
      nw.appendChild(ul);
      panel.appendChild(nw);
    }

    const warnings = (Array.isArray(r.warnings) ? r.warnings : []).slice();
    if (b && Array.isArray(b.export_warnings)) { b.export_warnings.forEach(function (w) { warnings.push('Blender export: ' + w); }); }
    warnings.forEach(function (w) { warnBox.appendChild(el('li', null, String(w))); });
    warnBox.hidden = warnings.length === 0;
  }

  function renderDownloads(job) {
    const a = job && job.artifacts ? job.artifacts : {};
    const base = job ? '/api/jobs/' + job.id + '/download/' : '';
    let any = false;
    [['download-exrs', 'exrs'], ['download-pngs', 'pngs'], ['download-video', 'video'], ['download-report', 'report'], ['download-passes', 'passes']].forEach(function (d) {
      const link = $(d[0]);
      if (a[d[1]]) {
        link.setAttribute('href', base + d[1]);
        link.setAttribute('download', '');
        link.hidden = false;
        any = true;
      } else {
        link.removeAttribute('href');
        link.hidden = true;
      }
    });
    if (a.video) { $('download-video').textContent = String(a.video); }
    $('downloads-empty').hidden = any;
    $('video-hint').hidden = !(job && job.state === 'done' && !a.video);
  }

  // ---------------------------------------------------------------------------------------------------------------- the studio: viewer, player, timeline
  const V = {};          // DOM handles of the studio
  const P = {            // the player
    id: null, labels: [], n: 0, w: 0, h: 0, hasNoisy: false, resets: [],
    index: 0, playing: false, fps: 24, speed: 1, loop: true,
    cache: new Map(), pending: new Map(), failed: new Set(), active: 0, gen: 0, bytes: 0,
    raf: 0, last: 0, acc: 0, buffering: false, drawn: -1,
    zoom: 1, panX: 0, panY: 0, wipe: 0.5, fitW: 0, fitH: 0, x0: 0, sw: 0,
    ahead: 24, budget: 320 * 1024 * 1024, stripTimer: 0, scrub: false, wiping: false, panning: null
  };

  function frameUrl(kind, i) {
    return '/api/jobs/' + P.id + '/frames/' + kind + '/' + kind + '_' + padFrame(P.labels[i]) + '.png';
  }

  function openStudio(job) {
    closeStudio();
    const f = job.frames;
    if (!f || !f.labels || !f.labels.length || !f.denoised) {
      $('studio-empty').hidden = false;
      $('studio-main').hidden = true;
      return;
    }
    P.id = job.id;
    P.labels = f.labels.slice();
    P.n = P.labels.length;
    P.w = f.width || 512;
    P.h = f.height || 512;
    P.hasNoisy = !!f.noisy;
    P.index = 0;
    P.wipe = P.hasNoisy ? 0.5 : 0;
    P.resets = buildResets(job.report);
    const perFrame = P.w * P.h * 4 * (P.hasNoisy ? 2 : 1);
    P.ahead = clamp(Math.floor(P.budget / perFrame) - 4, 8, 96);
    P.gen += 1;
    V.cd.width = P.w; V.cd.height = P.h;
    V.cn.width = P.w; V.cn.height = P.h;
    $('studio-empty').hidden = true;
    $('studio-main').hidden = false;
    V.handle.hidden = !P.hasNoisy;
    V.labelLeft.hidden = !P.hasNoisy;
    V.note.hidden = P.hasNoisy;
    if (!P.hasNoisy) { V.note.textContent = 'No 1-SPP frames in this output: showing the denoised frames only.'; }
    $('btn-play').disabled = P.n < 2;
    $('btn-prev').disabled = P.n < 2;
    $('btn-next').disabled = P.n < 2;
    setZoom(1);
    renderTicks();
    updateTransport();
    layout();
    pump();
  }

  function closeStudio() {
    pause();
    P.gen += 1;
    P.pending.forEach(function (ctl) { ctl.abort(); });
    P.pending.clear();
    P.cache.forEach(function (e) { releaseEntry(e); });
    P.cache.clear();
    P.failed.clear();
    P.bytes = 0;
    P.active = 0;
    P.drawn = -1;
    P.id = null;
    $('studio-main').hidden = true;
    $('studio-empty').hidden = false;
  }

  function releaseEntry(e) {
    if (e.denoised && e.denoised.close) { e.denoised.close(); }
    if (e.noisy && e.noisy.close) { e.noisy.close(); }
  }

  function buildResets(report) {
    const out = [];
    const list = report && Array.isArray(report.history_resets) ? report.history_resets : [];
    list.forEach(function (r) {
      let idx = P.labels.indexOf(r.frame);
      if (idx < 0) { return; }
      if (r.after_this_frame) { idx = Math.min(P.n - 1, idx + 1); }
      out.push({ index: idx, frame: r.frame, reason: r.reason, cls: resetClass(r.reason) });
    });
    return out;
  }

  // ---- frames: fetch, decode, cache
  function windowIndices() {
    const out = [];
    for (let k = 0; k <= P.ahead && k < P.n; k += 1) {
      let i = P.index + k;
      if (i >= P.n) {
        if (!P.loop) { break; }
        i -= P.n;
      }
      out.push(i);
    }
    if (P.index > 0) { out.push(P.index - 1); }
    return out;
  }

  function pump() {
    if (!P.id) { return; }
    const want = windowIndices();
    P.pending.forEach(function (ctl, i) {
      if (want.indexOf(i) < 0) { ctl.abort(); P.pending.delete(i); }
    });
    for (let k = 0; k < want.length; k += 1) {
      if (P.active >= 4) { break; }
      const i = want[k];
      if (P.cache.has(i) || P.pending.has(i) || P.failed.has(i)) { continue; }
      fetchFrame(i);
    }
  }

  async function fetchFrame(i) {
    const ctl = new AbortController();
    const gen = P.gen;
    P.pending.set(i, ctl);
    P.active += 1;
    try {
      const get = async function (kind) {
        const res = await fetch(frameUrl(kind, i), { signal: ctl.signal });
        if (!res.ok) { throw new Error('frame ' + P.labels[i] + ' (' + kind + '): HTTP ' + res.status); }
        return createImageBitmap(await res.blob());
      };
      const jobs = [get('denoised')];
      if (P.hasNoisy) { jobs.push(get('noisy')); }
      const settled = await Promise.allSettled(jobs);
      const bitmaps = settled.map(function (s) { return s.status === 'fulfilled' ? s.value : null; });
      const failure = settled.find(function (s) { return s.status === 'rejected'; });
      if (failure || gen !== P.gen || ctl.signal.aborted) {          // (an aborted request can still have finished decoding: it must not fill the cache)
        bitmaps.forEach(function (b) { if (b && b.close) { b.close(); } });
        if (failure) { throw failure.reason; }
        return;
      }
      const entry = { denoised: bitmaps[0], noisy: bitmaps[1] || null, bytes: P.w * P.h * 4 * (P.hasNoisy ? 2 : 1) };
      const old = P.cache.get(i);
      if (old) { releaseEntry(old); P.bytes -= old.bytes; }
      P.cache.set(i, entry);
      P.bytes += entry.bytes;
      evict();
      if (i === P.index && P.drawn !== i && draw()) { setBuffering(false); updateTransport(); }     // the frame the viewer was waiting for
      scheduleStrip();
    } catch (e) {
      if ((!e || e.name !== 'AbortError') && gen === P.gen) {
        P.failed.add(i);                                        // playback skips it; seeking onto it tries again
        V.note.hidden = false;
        V.note.textContent = 'Some frames could not be loaded (' + (e && e.message ? e.message : 'network error') + '): playback skips them, seek onto one to try again.';
        if (i === P.index) { setBuffering(false); }
      }
    } finally {
      if (gen === P.gen) { P.active -= 1; }                     // closeStudio() reset the count: requests of an older generation must not take it below zero
      if (P.pending.get(i) === ctl) { P.pending.delete(i); }
      if (gen === P.gen) { pump(); }
    }
  }

  function evict() {
    if (P.bytes <= P.budget) { return; }
    const keep = windowIndices();
    const victims = Array.from(P.cache.keys()).filter(function (i) { return keep.indexOf(i) < 0; });
    victims.sort(function (a, b) { return Math.abs(b - P.index) - Math.abs(a - P.index); });
    for (let k = 0; k < victims.length && P.bytes > P.budget; k += 1) {
      const e = P.cache.get(victims[k]);
      releaseEntry(e);
      P.bytes -= e.bytes;
      P.cache.delete(victims[k]);
    }
    scheduleStrip();
  }

  function draw() {
    const e = P.cache.get(P.index);
    if (!e) { return false; }
    V.ctxD.drawImage(e.denoised, 0, 0);
    if (e.noisy) { V.ctxN.drawImage(e.noisy, 0, 0); }
    P.drawn = P.index;
    return true;
  }

  function setBuffering(on) {
    if (P.buffering === on) { return; }
    P.buffering = on;
    $('buffering').hidden = !on;
  }

  function setIndex(i) {
    if (!P.id) { return; }
    P.index = clamp(i, 0, P.n - 1);
    P.acc = 0;
    P.failed.delete(P.index);                                   // seeking onto a frame that failed to load is a retry
    if (draw()) { setBuffering(false); } else { setBuffering(true); }
    updateTransport();
    pump();
  }

  function step(delta) {
    if (!P.id || P.n < 2) { return; }
    let i = P.index + delta;
    if (P.loop) { i = ((i % P.n) + P.n) % P.n; } else { i = clamp(i, 0, P.n - 1); }
    setIndex(i);
  }

  // the frame after `from` that playback can show: failed frames are skipped, the end of a non-looping shot (or nothing else to show) is -1
  function nextIndex(from) {
    for (let k = 1; k < P.n; k += 1) {
      let i = from + k;
      if (i >= P.n) {
        if (!P.loop) { return -1; }
        i -= P.n;
      }
      if (!P.failed.has(i)) { return i; }
    }
    return -1;
  }

  function play() {
    if (!P.id || P.playing || P.n < 2) { return; }
    if (!P.loop && P.index >= P.n - 1) { setIndex(0); }         // Play on the last frame of a non-looping shot starts it over
    P.playing = true;
    P.last = 0;
    P.acc = 0;
    const b = $('btn-play');
    b.textContent = 'Pause';
    b.setAttribute('aria-label', 'Pause');
    P.raf = requestAnimationFrame(frameLoop);
  }

  function pause() {
    P.playing = false;
    if (P.raf) { cancelAnimationFrame(P.raf); P.raf = 0; }
    setBuffering(false);
    const b = $('btn-play');
    b.textContent = 'Play';
    b.setAttribute('aria-label', 'Play');
  }

  function togglePlay() {
    if (P.playing) { pause(); } else { play(); }
  }

  // the playback clock: time advances the frame index at fps x speed; if the next frame is not decoded yet the current one is held
  // (and the clock does not run ahead), so frames are never skipped and the page never stalls
  function frameLoop(ts) {
    if (!P.playing) { P.raf = 0; return; }
    P.raf = requestAnimationFrame(frameLoop);
    if (!P.last) { P.last = ts; }
    const dt = Math.min(0.2, (ts - P.last) / 1000);
    P.last = ts;
    P.acc += dt * P.fps * P.speed;
    let moved = false;
    while (P.acc >= 1) {
      const next = nextIndex(P.index);
      if (next < 0) { pause(); P.acc = 0; break; }
      if (!P.cache.has(next)) { setBuffering(true); P.acc = Math.min(P.acc, 1); pump(); break; }
      setBuffering(false);
      P.index = next;
      P.acc -= 1;
      moved = true;
    }
    if (moved) { draw(); updateTransport(); pump(); }
  }

  function updateTransport() {
    const frac = P.n > 1 ? P.index / (P.n - 1) : 0;
    V.thumb.style.left = (frac * 100) + '%';
    V.fill.style.width = (frac * 100) + '%';
    V.tl.setAttribute('aria-valuemax', String(Math.max(0, P.n - 1)));
    V.tl.setAttribute('aria-valuenow', String(P.index));
    V.tl.setAttribute('aria-valuetext', 'frame ' + P.labels[P.index]);
    $('frame-label').textContent = 'Frame ' + P.labels[P.index] + ' (' + (P.index + 1) + '/' + P.n + ')';
  }

  // ---- timeline: reset ticks, cached strip, scrubbing
  function renderTicks() {
    clearNode(V.ticks);
    P.resets.forEach(function (r) {
      const t = el('div', 'tick tick-' + r.cls);
      t.style.left = (P.n > 1 ? (r.index / (P.n - 1)) * 100 : 0) + '%';
      t.title = 'frame ' + r.frame + ' - ' + r.reason;
      V.ticks.appendChild(t);
    });
  }

  function scheduleStrip() {
    if (P.stripTimer) { return; }
    P.stripTimer = setTimeout(function () {
      P.stripTimer = 0;
      clearNode(V.cached);
      if (!P.id || P.n < 1) { return; }
      let start = -1;
      for (let i = 0; i <= P.n; i += 1) {
        const has = i < P.n && P.cache.has(i);
        if (has && start < 0) { start = i; }
        if (!has && start >= 0) {
          const seg = document.createElement('i');
          seg.style.left = (start / P.n) * 100 + '%';
          seg.style.width = ((i - start) / P.n) * 100 + '%';
          V.cached.appendChild(seg);
          start = -1;
        }
      }
    }, 200);
  }

  function timelineIndex(ev) {
    const r = V.tl.getBoundingClientRect();
    const f = clamp((ev.clientX - r.left) / Math.max(1, r.width), 0, 1);
    return Math.round(f * (P.n - 1));
  }

  function showTip(ev) {
    if (!P.id) { return; }
    const r = V.tl.getBoundingClientRect();
    const i = timelineIndex(ev);
    const tick = P.resets.find(function (x) { return x.index === i; });
    V.tip.textContent = 'frame ' + P.labels[i] + (tick ? ' · ' + tick.reason : '');
    V.tip.style.left = clamp(ev.clientX - r.left, 30, r.width - 30) + 'px';
    V.tip.hidden = false;
  }

  // ---- layout, zoom, pan, wipe
  function layout() {
    if (!P.id) { return; }
    const availW = V.wrap.clientWidth;
    const availH = V.wrap.clientHeight;
    if (availW <= 0 || availH <= 0) { return; }
    const scale = Math.min(availW / P.w, availH / P.h);       // the whole frame fits the open stage: the studio fits one screen
    P.fitW = Math.max(40, Math.floor(P.w * scale));
    P.fitH = Math.max(40, Math.floor(P.h * scale));
    V.viewer.style.width = P.fitW + 'px';
    V.viewer.style.height = P.fitH + 'px';
    const vw = P.fitW;
    const z = P.zoom;
    const sw = P.fitW * z;
    const sh = P.fitH * z;
    const maxPanX = Math.max(0, (sw - vw) / 2);
    const maxPanY = Math.max(0, (sh - P.fitH) / 2);
    P.panX = clamp(P.panX, -maxPanX, maxPanX);
    P.panY = clamp(P.panY, -maxPanY, maxPanY);
    const x0 = (vw - sw) / 2 + P.panX;
    const y0 = (P.fitH - sh) / 2 + P.panY;
    V.stage.style.width = P.fitW + 'px';
    V.stage.style.height = P.fitH + 'px';
    V.stage.style.transform = 'translate(' + x0 + 'px,' + y0 + 'px) scale(' + z + ')';
    P.x0 = x0;
    P.sw = sw;
    placeWipe();
  }

  function placeWipe() {
    const hx = clamp(P.x0 + P.wipe * P.sw, 0, V.viewer.clientWidth);
    V.handle.style.left = hx + 'px';
    V.cn.style.clipPath = 'inset(0 ' + ((1 - P.wipe) * 100).toFixed(3) + '% 0 0)';
    V.handle.setAttribute('aria-valuenow', String(Math.round(P.wipe * 100)));
  }

  function setZoom(z) {
    const old = P.zoom;
    P.zoom = z;
    if (old > 0) { P.panX = P.panX * (z / old); P.panY = P.panY * (z / old); }
    if (z === 1) { P.panX = 0; P.panY = 0; }
    [1, 2, 4].forEach(function (k) {
      const b = $('zoom-' + k);
      b.classList.toggle('is-active', k === z);
      b.setAttribute('aria-pressed', k === z ? 'true' : 'false');
    });
    V.viewer.classList.toggle('is-zoomed', z > 1);
    V.viewer.classList.toggle('pixelated', z > 1);
    layout();
  }

  // ---------------------------------------------------------------------------------------------------------------- actions
  async function loadDemo() {
    if (isBusy()) { showError('A job is running: wait for it or cancel it before opening the demo.'); return; }
    try {
      const d = await api('GET', '/api/demo');
      if (!d.available) { showError(d.reason || 'No demo output is configured.'); return; }
      detachJob();
      closeStudio();
      resetLog();
      clearError();
      S.jobId = 'demo';
      S.shown = null;
      renderJob(d.job);
      appendLog(1, 'Demo output loaded: ' + d.job.name + ' (' + count(d.job.frames && d.job.frames.labels ? d.job.frames.labels.length : 0) + ' frames).');
      onFinished(d.job);
    } catch (e) {
      showError(e.message);
    }
  }

  async function cancelJob() {
    if (S.xhr) { S.xhr.abort(); return; }
    if (!S.job || !S.job.cancellable) { return; }
    if (!window.confirm('Cancel this job? Its temporary files are removed.')) { return; }
    try {
      const job = await api('POST', '/api/jobs/' + S.job.id + '/cancel');
      detachJob();
      renderJob(job);
      onFinished(job);
    } catch (e) {
      showError(e.message);
    }
  }

  async function deleteJob() {
    if (!S.job || !S.job.deletable || S.job.kind === 'demo') { return; }
    if (!window.confirm('Delete this job and its temporary files (uploads, frames, EXRs)?')) { return; }
    try {
      await api('DELETE', '/api/jobs/' + S.job.id);
      resetToLanding();
    } catch (e) {
      showError(e.message);
    }
  }

  async function restoreJob() {
    let id = null;
    try { id = sessionStorage.getItem('luminart.job'); } catch (e) { id = null; }
    try {
      if (id) {
        const job = await api('GET', '/api/jobs/' + id);
        adopt(job);
        return;
      }
    } catch (e) {
      try { sessionStorage.removeItem('luminart.job'); } catch (err) { /* ignore */ }
    }
    try {
      const list = await api('GET', '/api/jobs');
      const active = (list.jobs || []).find(function (j) { return j.state === 'running' || j.state === 'queued'; });
      if (active) { attachJob(active.id, active); }
    } catch (e) { /* the server may still be starting */ }
  }

  // a running job is followed live; a finished one is attached too, its event stream replays the log and ends at once
  function adopt(job) {
    attachJob(job.id, job);
  }

  // ---------------------------------------------------------------------------------------------------------------- FX: one frame loop for every decorative layer
  // #bg-canvas (the particle backdrop) and #holo-canvas (the figure) share ONE requestAnimationFrame loop: about 60 fps while idle, about 30 while a GPU job runs, nothing at all
  // while the tab is hidden. FX off (the header toggle, remembered in localStorage; prefers-reduced-motion starts there) is the minimal version: a still backdrop and a figure that
  // only follows the job. Every listener of these layers is registered with FXC.ac.signal, so destroyFx() removes them all. None of it draws on the GPU beyond a 2D canvas: no WebGL.
  const FXC = { mode: 'on', busy: null, raf: 0, last: 0, frames: 0, t0: 0, layers: [], ac: new AbortController(), reduce: null, ready: false };
  const PTR = { x: 0, y: 0, inside: false };      // the pointer, shared by the backdrop and the figure
  let BG = null;       // the particle backdrop
  let LIVE = null;     // the figure

  function fxOn() { return FXC.mode === 'on'; }

  function fxTargetFps() {
    if (document.hidden) { return 0; }
    const busy = isBusy();
    if (FXC.busy !== busy) { FXC.busy = busy; document.body.dataset.busy = busy ? '1' : '0'; }       // CSS: the page stops its decorative pulses while a job runs (the GPU is the job's)
    return fxOn() ? (busy ? 30 : 60) : (busy ? 15 : 24);
  }

  function fxTick(ts) {
    FXC.raf = 0;
    const fps = fxTargetFps();
    if (!fps) { return; }                                   // a hidden tab: the loop ends here, visibilitychange starts it again
    FXC.raf = requestAnimationFrame(fxTick);
    if (FXC.last && ts - FXC.last < 900 / fps) { return; }
    const dt = FXC.last ? Math.min(0.08, (ts - FXC.last) / 1000) : 1 / 60;
    FXC.last = ts;
    for (let i = 0; i < FXC.layers.length; i += 1) { FXC.layers[i].frame(dt, ts / 1000); }
    FXC.frames += 1;
    if (!FXC.t0) { FXC.t0 = ts; }
    if (ts - FXC.t0 >= 1000) {
      document.documentElement.dataset.fxFps = String(Math.round(FXC.frames * 1000 / (ts - FXC.t0)));
      FXC.frames = 0;
      FXC.t0 = ts;
    }
  }

  function fxKick() {
    if (FXC.raf || document.hidden || !FXC.ready) { return; }
    FXC.last = 0;
    FXC.t0 = 0;
    FXC.raf = requestAnimationFrame(fxTick);
  }

  function fxStop() {
    if (FXC.raf) { cancelAnimationFrame(FXC.raf); FXC.raf = 0; }
  }

  function destroyFx() {
    fxStop();
    FXC.ready = false;
    FXC.ac.abort();
    FXC.layers.length = 0;
  }

  function setFxMode(mode, remember) {
    FXC.mode = mode === 'minimal' ? 'minimal' : 'on';
    document.body.dataset.fx = FXC.mode;
    const btn = $('fx-toggle');
    btn.setAttribute('aria-pressed', FXC.mode === 'on' ? 'true' : 'false');
    $('fx-label').textContent = FXC.mode === 'on' ? 'FX on' : 'FX off';
    btn.title = FXC.mode === 'on' ? 'Background and figure effects: on. Click for off (a still, low-power version).' : 'Effects off: a still backdrop, and a figure that only follows the job. Click to switch them on.';
    if (remember) { try { localStorage.setItem('luminart.fx', FXC.mode); } catch (e) { /* private mode */ } }
    FXC.layers.forEach(function (layer) { if (layer.setMode) { layer.setMode(FXC.mode); } });
    fxKick();
  }

  function initFxMode() {
    let stored = null;
    try { stored = localStorage.getItem('luminart.fx'); } catch (e) { stored = null; }
    FXC.reduce = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
    const given = stored === 'on' || stored === 'minimal';
    setFxMode(given ? stored : (FXC.reduce && FXC.reduce.matches ? 'minimal' : 'on'), false);
    if (FXC.reduce && FXC.reduce.addEventListener) {
      FXC.reduce.addEventListener('change', function () {        // the system setting wins only while the user has not chosen
        let chosen = null;
        try { chosen = localStorage.getItem('luminart.fx'); } catch (e) { chosen = null; }
        if (chosen !== 'on' && chosen !== 'minimal') { setFxMode(FXC.reduce.matches ? 'minimal' : 'on', false); }
      }, { signal: FXC.ac.signal });
    }
  }

  // ---------------------------------------------------------------------------------------------------------------- FX: the particle backdrop (#bg-canvas)
  // 70-110 fine points by window area, drifting slowly with a little depth parallax. The cursor lights the field softly and draws the nearby points to it on springs (they overshoot and
  // settle), with razor-thin links between the points inside its halo. A click sends a ring through them; a file over the window bends them towards the drop area; a drop snaps them
  // inward and sends one thin pulse ring out; Load Demo sweeps a line across.
  function createBackdrop(canvas) {
    const ctx = canvas.getContext('2d');
    const B = { w: 0, h: 0, dpr: 1, nodes: [], seed: 7, mode: 'on', lx: 0, ly: 0, have: false, ripples: [], pull: null, snap: null, pulse: null, sweepAge: -1, dim: 1, dimT: 1, parx: 0, pary: 0, dirty: true };
    const pool = document.createElement('canvas');              // the cursor's soft light, painted once
    pool.width = 256;
    pool.height = 256;
    (function () {
      const g = pool.getContext('2d');
      const grad = g.createRadialGradient(128, 128, 0, 128, 128, 128);
      grad.addColorStop(0, 'rgba(244,244,245,0.9)');
      grad.addColorStop(0.4, 'rgba(244,244,245,0.26)');
      grad.addColorStop(1, 'rgba(244,244,245,0)');
      g.fillStyle = grad;
      g.fillRect(0, 0, 256, 256);
    }());

    function rnd() { B.seed = (B.seed * 1664525 + 1013904223) >>> 0; return B.seed / 4294967296; }       // a fixed seed: the same field on every load

    function want() {
      const n = Math.round(clamp(B.w * B.h / 15000, 70, 110));
      return B.mode === 'on' ? n : Math.max(24, Math.round(n * 0.4));
    }

    function fit() {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const w = Math.max(1, window.innerWidth);
      const h = Math.max(1, window.innerHeight);
      if (w !== B.w || h !== B.h || dpr !== B.dpr) {
        B.w = w;
        B.h = h;
        B.dpr = dpr;
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        B.dirty = true;
      }
      const n = want();
      while (B.nodes.length < n) {
        B.nodes.push({ hx: rnd() * B.w, hy: rnd() * B.h, z: 0.3 + rnd() * 0.7, vx: (rnd() - 0.5) * 14, vy: (rnd() - 0.5) * 14, ph: rnd() * 6.2832, ux: 0, uy: 0, wx: 0, wy: 0, glow: 0 });
        B.dirty = true;
      }
      if (B.nodes.length > n) { B.nodes.length = n; B.dirty = true; }
    }

    B.setMode = function (mode) {
      B.mode = mode;
      B.dirty = true;
      if (mode !== 'on') {                                      // the still version: whatever was moving stops where it is not drawn half-way
        B.ripples.length = 0;
        B.pull = null;
        B.snap = null;
        B.pulse = null;
        B.sweepAge = -1;
        B.have = false;
        B.nodes.forEach(function (p) { p.ux = 0; p.uy = 0; p.wx = 0; p.wy = 0; p.glow = 0; });
      }
      fit();
    };
    B.setDim = function (v) { B.dimT = v; B.dirty = true; };
    B.ripple = function (x, y) { if (B.mode === 'on' && B.ripples.length < 3) { B.ripples.push({ x: x, y: y, age: 0 }); } };
    B.attract = function (x, y) { B.pull = x === null ? null : { x: x, y: y }; };
    B.impulse = function (x, y) { if (B.mode === 'on') { B.snap = { x: x, y: y, age: 0 }; B.pulse = { x: x, y: y, age: 0 }; } };
    B.sweep = function () { if (B.mode === 'on') { B.sweepAge = 0; } };

    B.frame = function (dt, t) {
      fit();
      const on = B.mode === 'on';
      if (!on && !B.dirty && Math.abs(B.dim - B.dimT) < 0.01) { return; }
      B.dirty = false;
      B.dim += (B.dimT - B.dim) * (1 - Math.exp(-dt * 3));
      const w = B.w;
      const h = B.h;
      const nodes = B.nodes;
      const n = nodes.length;
      const dim = B.dim;
      ctx.globalCompositeOperation = 'source-over';
      ctx.clearRect(0, 0, w, h);
      const pointer = on && PTR.inside;
      if (pointer) {
        if (!B.have) { B.lx = PTR.x; B.ly = PTR.y; B.have = true; }
        const k = 1 - Math.exp(-dt * 6.5);                      // the light follows the cursor with a soft ease
        B.lx += (PTR.x - B.lx) * k;
        B.ly += (PTR.y - B.ly) * k;
        ctx.globalAlpha = 0.085 * dim;
        ctx.drawImage(pool, B.lx - 230, B.ly - 230, 460, 460);
      } else { B.have = false; }
      const kp = 1 - Math.exp(-dt * 2.4);
      B.parx += ((pointer ? PTR.x / w - 0.5 : 0) - B.parx) * kp;
      B.pary += ((pointer ? PTR.y / h - 0.5 : 0) - B.pary) * kp;

      for (let r = B.ripples.length - 1; r >= 0; r -= 1) {
        B.ripples[r].age += dt;
        if (B.ripples[r].age > 1.3) { B.ripples.splice(r, 1); }
      }
      if (B.snap) { B.snap.age += dt; if (B.snap.age > 0.3) { B.snap = null; } }
      if (B.pulse) { B.pulse.age += dt; if (B.pulse.age > 0.95) { B.pulse = null; } }
      ctx.strokeStyle = 'rgb(244,244,245)';
      ctx.lineWidth = 1;
      for (let r = 0; r < B.ripples.length; r += 1) {           // the click's ring: crisp, quiet, monochrome
        const rp = B.ripples[r];
        ctx.globalAlpha = 0.3 * (1 - rp.age / 1.3) * dim;
        ctx.beginPath();
        ctx.arc(rp.x, rp.y, rp.age * 520, 0, 6.2832);
        ctx.stroke();
      }
      if (B.pulse) {                                            // the drop's single pulse ring
        const q = B.pulse.age / 0.95;
        ctx.globalAlpha = 0.5 * (1 - q);
        ctx.lineWidth = 0.9;
        ctx.beginPath();
        ctx.arc(B.pulse.x, B.pulse.y, 24 + (1 - Math.pow(1 - q, 3)) * 560, 0, 6.2832);
        ctx.stroke();
      }
      if (B.sweepAge >= 0) {                                    // Load Demo: a thin line crosses the window in a quarter of a second
        B.sweepAge += dt;
        const p = Math.min(1, B.sweepAge / 0.26);
        const x = (1 - Math.pow(1 - p, 3)) * (w + 120) - 60;
        const g = ctx.createLinearGradient(x - 120, 0, x, 0);
        g.addColorStop(0, 'rgba(244,244,245,0)');
        g.addColorStop(1, 'rgba(244,244,245,0.16)');
        ctx.globalAlpha = 1 - Math.max(0, (B.sweepAge - 0.2) / 0.1);
        ctx.fillStyle = g;
        ctx.fillRect(x - 120, 0, 120, h);
        ctx.fillStyle = 'rgb(244,244,245)';
        ctx.fillRect(x, 0, 1, h);
        if (B.sweepAge > 0.32) { B.sweepAge = -1; }
      }

      const damp = 3.6;
      const spr = 4.2;
      const px = B.parx * 16;
      const py = B.pary * 12;
      for (let i = 0; i < n; i += 1) {
        const p = nodes[i];
        if (on) {
          p.hx += (p.vx + Math.sin(t * 0.21 + p.ph) * 5 * p.z) * dt;
          p.hy += (p.vy + Math.cos(t * 0.17 + p.ph * 1.3) * 5 * p.z) * dt;
          if (p.hx < -24) { p.hx = w + 24; } else if (p.hx > w + 24) { p.hx = -24; }
          if (p.hy < -24) { p.hy = h + 24; } else if (p.hy > h + 24) { p.hy = -24; }
          const x = p.hx + p.ux + px * p.z;
          const y = p.hy + p.uy + py * p.z;
          let fx = -spr * p.ux;
          let fy = -spr * p.uy;
          if (pointer) {                                        // the cursor draws the points near it in, with a spring: they overshoot a little and settle
            const dx = B.lx - x;
            const dy = B.ly - y;
            const d = Math.sqrt(dx * dx + dy * dy) + 0.01;
            if (d < 200) {
              const f = Math.pow(1 - d / 200, 2) * 560 * Math.min(1, d / 70);
              fx += dx / d * f;
              fy += dy / d * f;
              p.glow = Math.max(p.glow, 0.5 * (1 - d / 200));
            }
          }
          if (B.pull) {                                         // a file is over the window: the points bend inward, towards the drop area
            const dx = B.pull.x - x;
            const dy = B.pull.y - y;
            const d = Math.sqrt(dx * dx + dy * dy) + 0.01;
            if (d < 720 && d > 150) {
              const s = (1 - d / 720) * 300;
              fx += dx / d * s;
              fy += dy / d * s;
              p.glow = Math.max(p.glow, 0.3 * (1 - d / 720));
            }
          }
          if (B.snap && B.snap.age < 0.24) {                    // the drop: a brief calm inward snap
            const dx = B.snap.x - x;
            const dy = B.snap.y - y;
            const d = Math.sqrt(dx * dx + dy * dy) + 0.01;
            if (d < 560) {
              const s = (1 - d / 560) * 2400;
              fx += dx / d * s;
              fy += dy / d * s;
              p.glow = Math.max(p.glow, 0.6 * (1 - d / 560));
            }
          }
          for (let r = 0; r < B.ripples.length; r += 1) {       // the click's ring pushes the points it passes
            const rp = B.ripples[r];
            const dx = x - rp.x;
            const dy = y - rp.y;
            const d = Math.sqrt(dx * dx + dy * dy) + 0.01;
            const e = Math.abs(d - rp.age * 520);
            if (e < 34) {
              const k = (1 - e / 34) * (1 - rp.age / 1.3);
              fx += dx / d * 1500 * k;
              fy += dy / d * 1500 * k;
              p.glow = Math.max(p.glow, k);
            }
          }
          p.wx += (fx - damp * p.wx) * dt;
          p.wy += (fy - damp * p.wy) * dt;
          p.ux += p.wx * dt;
          p.uy += p.wy * dt;
          p.glow *= Math.exp(-dt * 3);
        }
      }

      if (pointer) {                                            // razor-thin links between the points inside the cursor's halo
        const halo = [];
        for (let i = 0; i < n; i += 1) {
          const p = nodes[i];
          const x = p.hx + p.ux + px * p.z;
          const y = p.hy + p.uy + py * p.z;
          const d = Math.hypot(x - B.lx, y - B.ly);
          if (d < 250) { halo.push({ x: x, y: y, f: Math.pow(1 - d / 250, 1.1) }); }
        }
        ctx.strokeStyle = 'rgb(228,228,231)';
        ctx.lineWidth = 0.7;
        for (let i = 0; i < halo.length; i += 1) {
          for (let j = i + 1; j < halo.length; j += 1) {
            const dd = Math.hypot(halo[i].x - halo[j].x, halo[i].y - halo[j].y);
            if (dd > 150) { continue; }
            ctx.globalAlpha = Math.min(0.8, (1 - dd / 150) * Math.sqrt(halo[i].f * halo[j].f) * 0.9) * dim;
            ctx.beginPath();
            ctx.moveTo(halo[i].x, halo[i].y);
            ctx.lineTo(halo[j].x, halo[j].y);
            ctx.stroke();
          }
        }
      }
      ctx.fillStyle = 'rgb(228,228,231)';
      for (let i = 0; i < n; i += 1) {
        const p = nodes[i];
        const x = p.hx + p.ux + px * p.z;
        const y = p.hy + p.uy + py * p.z;
        const s = 1 + p.z * 1.1 + p.glow * 1.8;
        ctx.globalAlpha = Math.min(1, (0.16 + p.z * 0.34 + p.glow * 0.5) * dim);
        ctx.fillRect(x - s * 0.5, y - s * 0.5, s, s);
      }
      ctx.globalAlpha = 1;
    };
    return B;
  }

  // ---------------------------------------------------------------------------------------------------------------- FX: the figure (#holo-canvas)
  // A human figure of 7.5 heads (1.75 m) on a plain 2D canvas with a perspective projection (no WebGL). It is lofted from elliptical rings: a 12-point chain from the pelvis through waist,
  // ribcage, collarbones, neck and jaw to the crown (the chest deeper in front, the glutes and shoulder blades behind; the hips tilted one way, the shoulders the other), a nose and two ears so
  // that the turn of the head can be read, arms bent at the elbow with a relaxed hand each, legs in a contrapposto stance (the weight on one leg, the other knee soft) with a foot each.
  // Rings are joined by meridians (the front and back midlines are the bold ones); ring vertices are dots. The figure is built once; every frame animates it.
  const FIG = (function () {
    const TAU = Math.PI * 2;
    const V = { x: [], y: [], z: [], key: [], reg: [], hw: [], arm: [], dot: [] };
    const E = [];                                              // [a, b, kind]: 0 the faint axis, 1 a ring or meridian, 2 a contour that draws the silhouette
    const Q = [];                                              // [a, b, c, d]: the faces between two rings
    let seed = 11;

    function rnd() { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }
    function vert(x, y, z, key, reg, hw, arm, dot) {
      V.x.push(x); V.y.push(y); V.z.push(z); V.key.push(key); V.reg.push(reg); V.hw.push(hw); V.arm.push(arm); V.dot.push(dot);
      return V.x.length - 1;
    }
    function loop(ids, kind) { for (let i = 0; i < ids.length; i += 1) { E.push([ids[i], ids[(i + 1) % ids.length], kind]); } }
    function line(a, b, kind) { E.push([a, b, kind]); }
    function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
    function len(a) { return Math.hypot(a[0], a[1], a[2]); }
    function norm(a) { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
    function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
    function at(p, d, k) { return [p[0] + d[0] * k, p[1] + d[1] * k, p[2] + d[2] * k]; }

    // ---- the axial chain. y, half width, half depth in front, half depth behind, centre x and z, roll (hips one way, shoulders the other), twist, super-ellipse exponent, bold contour
    const AXIAL = [
      [0.940, 0.174, 0.092, 0.116, -0.026, -0.006, -0.072, 0.052, 2.3, 1],         // hips and glutes
      [1.010, 0.160, 0.090, 0.106, -0.020, -0.002, -0.056, 0.040, 2.2, 0],
      [1.080, 0.142, 0.087, 0.090, -0.012, 0.004, -0.034, 0.024, 2.1, 0],
      [1.140, 0.128, 0.083, 0.080, -0.006, 0.006, -0.014, 0.006, 2.0, 1],          // waist
      [1.210, 0.146, 0.092, 0.084, -0.002, 0.004, 0.006, -0.014, 2.1, 0],
      [1.280, 0.170, 0.106, 0.090, 0.002, 0.002, 0.026, -0.034, 2.2, 0],           // chest
      [1.340, 0.184, 0.110, 0.090, 0.006, 0.000, 0.040, -0.048, 2.3, 0],
      [1.390, 0.186, 0.092, 0.082, 0.010, -0.006, 0.054, -0.058, 2.5, 1],          // collarbones, the broadest contour
      [1.430, 0.126, 0.076, 0.076, 0.012, -0.004, 0.046, -0.050, 2.2, 0],          // trapezius slope
      [1.465, 0.070, 0.062, 0.066, 0.014, 0.002, 0.034, -0.040, 2.0, 0],           // neck
      [1.522, 0.030, 0.062, 0.018, 0.018, 0.022, 0.020, -0.024, 2.0, 1],           // chin
      [1.552, 0.056, 0.082, 0.058, 0.019, 0.017, 0.020, -0.024, 2.1, 1],           // jaw line
      [1.595, 0.069, 0.094, 0.080, 0.020, 0.010, 0.020, -0.024, 2.0, 0],           // cheeks
      [1.640, 0.076, 0.098, 0.094, 0.020, 0.004, 0.020, -0.024, 2.0, 0],           // eyes and ears
      [1.685, 0.073, 0.092, 0.098, 0.020, 0.002, 0.020, -0.024, 2.0, 0],           // brow
      [1.725, 0.056, 0.074, 0.084, 0.020, 0.004, 0.020, -0.024, 2.0, 0]
    ];
    // build order (0 = first): the legs from the feet up take 0..0.34, then pelvis and torso, then the arms (0.70..0.88), and last the neck and the head
    const AXKEY = [0.34, 0.39, 0.44, 0.49, 0.54, 0.585, 0.625, 0.66, 0.70, 0.88, 0.90, 0.915, 0.935, 0.955, 0.975, 0.99];
    const ROW = { shoulder: 7, neck: 9, cheek: 11, eyes: 12 };
    const rings = [];
    const axis = [];
    AXIAL.forEach(function (r, k) {
      const ids = [];
      const reg = k < 9 ? 0 : (k < 10 ? 1 : 2);
      const hw = k < 9 ? 0 : (k === 9 ? 0.3 : 1);
      const e = 2 / r[8];
      for (let i = 0; i < 12; i += 1) {
        const th = i * TAU / 12;
        const c = Math.cos(th);
        const s = Math.sin(th);
        let x = r[1] * Math.sign(c) * Math.pow(Math.abs(c), e);
        const z = (s >= 0 ? r[2] : r[3]) * Math.sign(s) * Math.pow(Math.abs(s), e);
        const dy = x * Math.sin(r[6]);
        x *= Math.cos(r[6]);
        const xr = x * Math.cos(r[7]) + z * Math.sin(r[7]);
        const zr = -x * Math.sin(r[7]) + z * Math.cos(r[7]);
        ids.push(vert(r[4] + xr, r[0] + dy, r[5] + zr, AXKEY[k] + 0.006 * i / 12, reg, hw, 0, 1));
      }
      rings.push(ids);
      loop(ids, r[9] ? 2 : 1);
      if (k > 0) {
        for (let i = 0; i < 12; i += 1) {
          line(rings[k - 1][i], ids[i], i % 3 === 0 ? 2 : 1);                           // the front, back and side lines are the bold meridians
          Q.push([rings[k - 1][i], rings[k - 1][(i + 1) % 12], ids[(i + 1) % 12], ids[i]]);
        }
      }
      axis.push(vert(r[4], r[0], r[5], AXKEY[k], reg, hw, 0, 0));
    });
    for (let k = 1; k < axis.length; k += 1) { line(axis[k - 1], axis[k], 0); }             // the spine, a hairline
    const last = rings.length - 1;
    const apex = vert(0.020, 1.752, 0.0, 1.0, 2, 1, 0, 1);                                  // the crown
    rings[last].forEach(function (id) { line(id, apex, 1); });
    line(axis[last], apex, 0);
    line(rings[ROW.shoulder][2], rings[ROW.neck][3], 2);                                    // the collarbones meet at the notch of the neck
    line(rings[ROW.shoulder][4], rings[ROW.neck][3], 2);

    // the face: a nose (so that the turn of the head can be read) and two ears
    const cheek = rings[ROW.cheek];
    const eyes = rings[ROW.eyes];
    const noseTip = vert(AXIAL[ROW.cheek][4], 1.608, AXIAL[ROW.cheek][5] + AXIAL[ROW.cheek][2] + 0.034, 0.97, 2, 1, 0, 1);
    line(eyes[3], noseTip, 1);
    [2, 3, 4].forEach(function (i) { line(cheek[i], noseTip, 1); });
    [[0, 1], [6, -1]].forEach(function (side) {
      const base = V.x[eyes[side[0]]];
      const y0 = V.y[eyes[side[0]]];
      const z0 = V.z[eyes[side[0]]];
      const top = vert(base + side[1] * 0.012, y0 + 0.020, z0 - 0.004, 0.965, 2, 1, 0, 1);
      const lobe = vert(base + side[1] * 0.008, y0 - 0.034, z0 + 0.004, 0.965, 2, 1, 0, 1);
      const back = vert(base + side[1] * 0.020, y0 - 0.008, z0 - 0.022, 0.965, 2, 1, 0, 1);
      loop([top, back, lobe], 1);
      line(eyes[side[0]], top, 1);
      line(eyes[side[0]], lobe, 1);
    });

    // ---- limbs: rings of 6 points perpendicular to the limb, centres on a bent path (a joint ring takes the direction between the two segments)
    function frameOf(d) {
      const r = Math.abs(d[2]) > 0.85 ? [1, 0, 0] : [0, 0, 1];
      const u = norm(cross(r, d));
      return { u: u, v: cross(d, u) };
    }
    function limb(P, spec, reg, armId, keyFn, boldRings) {
      const d0 = norm(sub(P[1], P[0]));
      const d1 = norm(sub(P[2], P[1]));
      const l0 = len(sub(P[1], P[0]));
      const l1 = len(sub(P[2], P[1]));
      const out = [];
      spec.forEach(function (s, k) {
        const A = P[s[0]];
        const B = P[s[0] + 1];
        const c = [A[0] + (B[0] - A[0]) * s[1], A[1] + (B[1] - A[1]) * s[1], A[2] + (B[2] - A[2]) * s[1]];
        const d = s[0] === 1 && s[1] === 0 ? norm([d0[0] + d1[0], d0[1] + d1[1], d0[2] + d1[2]]) : (s[0] === 0 ? d0 : d1);
        const fr = frameOf(d);
        const dist = Math.max(0, (s[0] === 0 ? s[1] * l0 : l0 + s[1] * l1) / (l0 + l1));
        const ids = [];
        for (let i = 0; i < 6; i += 1) {
          const th = i * TAU / 6;
          const ca = Math.cos(th) * s[2];
          const sa = Math.sin(th) * s[3];
          const p = [c[0] + ca * fr.u[0] + sa * fr.v[0], c[1] + ca * fr.u[1] + sa * fr.v[1], c[2] + ca * fr.u[2] + sa * fr.v[2] + s[4]];
          ids.push(vert(p[0], p[1], p[2], keyFn(p, dist) + 0.004 * i / 6, reg, 0, armId, 1));
        }
        out.push(ids);
        loop(ids, boldRings.indexOf(k) >= 0 ? 2 : 1);
        if (k > 0) {
          for (let i = 0; i < 6; i += 1) {
            line(out[k - 1][i], ids[i], 1);
            Q.push([out[k - 1][i], out[k - 1][(i + 1) % 6], ids[(i + 1) % 6], ids[i]]);
          }
        }
      });
      return out;
    }

    // a relaxed hand: the palm turned a little towards the viewer so that it reads from the front, the fingers curled, the thumb forward
    function hand(W, dh, sgn, armId) {
      const fr = frameOf(dh);
      const rho = 0.55;
      const wv = [fr.v[0] * Math.cos(rho) + fr.u[0] * sgn * Math.sin(rho), fr.v[1] * Math.cos(rho) + fr.u[1] * sgn * Math.sin(rho), fr.v[2] * Math.cos(rho) + fr.u[2] * sgn * Math.sin(rho)];
      const tv = [fr.u[0] * sgn * Math.cos(rho) - fr.v[0] * Math.sin(rho), fr.u[1] * sgn * Math.cos(rho) - fr.v[1] * Math.sin(rho), fr.u[2] * sgn * Math.cos(rho) - fr.v[2] * Math.sin(rho)];
      function pt(f, w, th) { return [W[0] + dh[0] * f + wv[0] * w + tv[0] * th, W[1] + dh[1] * f + wv[1] * w + tv[1] * th, W[2] + dh[2] * f + wv[2] * w + tv[2] * th]; }
      const spec = [[0, -0.022, 0], [0, 0.022, 0], [0.095, -0.038, 0.004], [0.095, 0.038, 0.004], [0.172, -0.030, -0.014], [0.166, 0.030, -0.014], [0.040, 0.044, -0.004], [0.092, 0.066, -0.012]];
      const ids = spec.map(function (s, i) { const p = pt(s[0], s[1], s[2]); return vert(p[0], p[1], p[2], 0.87 + 0.01 * i / spec.length, 3, 0, armId, 1); });
      [[0, 2], [2, 4], [4, 5], [5, 3], [3, 1], [1, 0], [2, 3], [1, 6], [6, 7], [7, 3]].forEach(function (e) { line(ids[e[0]], ids[e[1]], 1); });
      return ids;
    }

    function foot(A, ankleRing, psi, sgn) {
      const f = [Math.sin(psi), 0, Math.cos(psi)];
      const l = [Math.cos(psi), 0, -Math.sin(psi)];
      function pt(ff, ll, y) { return [A[0] + f[0] * ff + l[0] * ll * sgn, y, A[2] + f[2] * ff + l[2] * ll * sgn]; }
      const spec = [[-0.070, 0, 0.002], [0.040, 0.044, 0], [0.120, 0.050, 0], [0.190, 0.014, 0], [0.122, -0.034, 0], [0.058, 0, 0.066]];
      const ids = spec.map(function (s, i) { const p = pt(s[0], s[1], s[2]); return vert(p[0], p[1], p[2], 0.01 * i / spec.length, 4, 0, 0, 1); });
      loop(ids.slice(0, 5), 1);
      [[5, 2], [5, 4], [5, 3], [5, 1]].forEach(function (e) { line(ids[e[0]], ids[e[1]], 1); });
      line(ankleRing[1], ids[5], 1);
      line(ankleRing[2], ids[5], 1);
      line(ankleRing[4], ids[0], 1);
      line(ankleRing[5], ids[0], 1);
      return ids;
    }

    // the arms: shoulder, elbow, wrist. The right of the picture (x > 0) is the free side: more bent, a little away from the body
    const SH = [[0.206, 1.385, -0.004], [-0.206, 1.367, -0.004]];
    const armPath = function (sh, d1, d2) { const e = at(sh, norm(d1), 0.312); return [sh, e, at(e, norm(d2), 0.256)]; };
    const PA = [armPath(SH[0], [0.12, -0.985, 0.12], [0.07, -0.86, 0.51]), armPath(SH[1], [-0.08, -0.99, 0.07], [-0.02, -0.94, 0.34])];
    const ARM_SPEC = [[0, -0.09, 0.034, 0.034, 0], [0, 0.04, 0.056, 0.054, 0], [0, 0.40, 0.047, 0.047, 0], [0, 0.80, 0.037, 0.037, 0], [1, 0, 0.034, 0.034, 0], [1, 0.20, 0.039, 0.037, 0], [1, 0.62, 0.029, 0.027, 0], [1, 1, 0.022, 0.019, 0]];
    [0, 1].forEach(function (a) {
      const P = PA[a];
      const rg = limb(P, ARM_SPEC, 3, a + 1, function (p, dist) { return 0.70 + 0.16 * dist; }, [4, 7]);
      line(rings[ROW.shoulder][a === 0 ? 0 : 6], rg[1][a === 0 ? 3 : 0], 2);                           // the deltoid joins the shoulder contour
      hand(P[2], norm(a === 0 ? [0.06, -0.93, 0.36] : [-0.04, -0.95, 0.30]), a === 0 ? 1 : -1, a + 1);
    });

    // the legs: the weight on the one at the left of the picture (straight), the other relaxed (the knee forward, the foot turned out)
    const LEG_SPEC = [[0, 0.08, 0.094, 0.098, 0], [0, 0.30, 0.090, 0.094, 0], [0, 0.52, 0.078, 0.082, 0], [0, 0.80, 0.062, 0.066, 0], [1, 0, 0.056, 0.058, 0], [1, 0.24, 0.058, 0.064, -0.010], [1, 0.66, 0.040, 0.042, -0.004], [1, 0.96, 0.031, 0.031, 0]];
    const legKey = function (p) { return 0.34 * Math.min(1, Math.max(0, p[1] / 0.9)); };
    const PL = [[[-0.092, 0.935, -0.002], [-0.090, 0.488, 0.010], [-0.084, 0.088, -0.004]], [[0.096, 0.925, 0.000], [0.116, 0.492, 0.085], [0.150, 0.094, 0.018]]];
    const legTop = [];
    PL.forEach(function (P, k) {
      const rg = limb(P, LEG_SPEC, 4, 0, legKey, [4, 7]);
      foot(P[2], rg[7], k === 0 ? -0.20 : 0.30, k === 0 ? -1 : 1);
      legTop.push(rg[0]);
    });
    // the hips run down into the legs: each vertex of the hip ring is joined to the nearest vertex of a thigh, and the band between them is a face
    const nearLeg = rings[0].map(function (h) {
      let best = -1;
      let bd = 1e9;
      legTop[0].concat(legTop[1]).forEach(function (l) {
        const d = Math.hypot(V.x[h] - V.x[l], V.y[h] - V.y[l], V.z[h] - V.z[l]);
        if (d < bd) { bd = d; best = l; }
      });
      line(h, best, 1);
      return best;
    });
    for (let i = 0; i < 12; i += 1) { Q.push([rings[0][i], rings[0][(i + 1) % 12], nearLeg[(i + 1) % 12], nearLeg[i]]); }

    // ---- points along the edges: the grain that makes the noisy cloud and the residual noise of the scan
    const solid = [];
    E.forEach(function (e, i) { if (e[2] > 0) { solid.push(i); } });
    const ns = 380;
    const sa = new Uint16Array(ns);
    const su = new Float32Array(ns);
    for (let i = 0; i < ns; i += 1) { sa[i] = solid[Math.floor(rnd() * solid.length)]; su[i] = rnd(); }

    const n = V.x.length;
    const F = {
      n: n, ne: E.length, ns: ns,
      bx: Float32Array.from(V.x), by: Float32Array.from(V.y), bz: Float32Array.from(V.z), key: Float32Array.from(V.key),
      reg: Uint8Array.from(V.reg), hw: Float32Array.from(V.hw), arm: Uint8Array.from(V.arm), dot: Uint8Array.from(V.dot),
      ea: Uint16Array.from(E.map(function (e) { return e[0]; })), eb: Uint16Array.from(E.map(function (e) { return e[1]; })), ek: Uint8Array.from(E.map(function (e) { return e[2]; })),
      sa: sa, su: su, rnd: rnd, nq: Q.length,
      qa: Uint16Array.from(Q.map(function (q) { return q[0]; })), qb: Uint16Array.from(Q.map(function (q) { return q[1]; })),
      qc: Uint16Array.from(Q.map(function (q) { return q[2]; })), qd: Uint16Array.from(Q.map(function (q) { return q[3]; })),
      neck: [0.016, 1.505, 0.010], sh: SH, sternum: [0.004, 1.30, 0.10], headIdx: axis[ROW.eyes]
    };
    F.dots = 0;
    for (let i = 0; i < n; i += 1) { F.dots += F.dot[i]; }
    return F;
  }());
  // ---------------------------------------------------------------------------------------------------------------- FX: the figure layer
  // The targets (set from the real state of the job) are eased into the current values, so the figure glides whatever the cadence of the server's events:
  //   gather  0..1  the noisy dots converge on the body (the upload's byte fraction)        build  0..1  the wireframe is drawn feet to head (frame k / N of the render)
  //   scan    0..1  the scan plane goes from the head down (frame k / N of the denoiser)     tint   0 ice, 1 amber (cancelled), 2 rose (failed)       motion 1 alive, 0 still
  // Above the scan plane the lines are crisp and still, below it the vertices still jitter (the residual noise). The pulse and the dissolve at the end belong to a finished job.
  const FIG_SILVER = [232, 236, 244];
  const FIG_ICE = [170, 200, 238];
  const FIG_AMBER = [217, 155, 56];
  const FIG_ROSE = [212, 101, 114];

  function mixRgb(a, b, k) { return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k]; }
  function rgbaCss(c, a) { return 'rgba(' + Math.round(c[0]) + ',' + Math.round(c[1]) + ',' + Math.round(c[2]) + ',' + a.toFixed(3) + ')'; }
  function smooth01(x) { return x <= 0 ? 0 : (x >= 1 ? 1 : x * x * (3 - 2 * x)); }
  function spring(s, target, w, dt) { s.v += (w * w * (target - s.x) - 2 * w * s.v) * dt; s.x += s.v * dt; }

  function createHolo(canvas) {
    const ctx = canvas.getContext('2d');
    const F = FIG;
    const TAU = Math.PI * 2;
    const n = F.n;
    const ne = F.ne;
    const nt = n + F.ns;                                         // every dot: the vertices first, then the points along the edges
    const NB = 6;                                                // depth buckets, drawn far to near (the painter's order)
    const YC = 0.9;                                              // the height the figure turns about
    const YTOP = 1.8;
    const YBOT = -0.02;
    const ARC0 = Math.PI / 2;
    const LAY = { w: 0, h: 0, dpr: 1, mode: 'on', view: 'landing', visible: true, moving: true, redraw: true, pulseCb: null, noiseT: 0, statT: 0, cbDone: false };
    const IDLE = { phase: 'idle', gather: 1, build: 1, scanMode: 'done', scan: 1, jit: 0, tint: 0, motion: 1, alpha: 0.1, ring: null };
    const TG = Object.assign({}, IDLE);
    const CU = { gather: 1, build: 1, scan: 1, plane: 0, noise: 0, tint: 0, motion: 1, alpha: 0.1, ring: 0, ringOn: 0, pulse: -1, dissolve: 0, shift: 0 };
    const PL = { cx: 0, cy: 0, pxm: 300, D: 3.3, f: 990, cyw: 1, syw: 0, cpt: 1, spt: 0, hx: 0, hy: 0 };
    const gazeYaw = { x: 0, v: 0 };
    const gazePit = { x: 0, v: 0 };
    const parYaw = { x: 0, v: 0 };
    const parPit = { x: 0, v: 0 };
    const orbit = { yaw: 0, pit: 0, vyaw: 0, drag: null };
    const PJ = { x: 0, y: 0, d: 1 };
    const rnd = F.rnd;

    // per-dot constants: where it floats when it is far from the body, how fast it turns, when it joins the body, its build key
    const dR = new Float32Array(nt);
    const dTh = new Float32Array(nt);
    const dPh = new Float32Array(nt);
    const dOm = new Float32Array(nt);
    const dDl = new Float32Array(nt);
    const dKey = new Float32Array(nt);
    for (let j = 0; j < nt; j += 1) {
      dR[j] = 0.25 + 1.0 * Math.pow(rnd(), 1.4);
      dTh[j] = rnd() * TAU;
      dPh[j] = Math.acos(1 - 2 * rnd());
      dOm[j] = (0.06 + 0.2 * rnd()) * (rnd() < 0.5 ? -1 : 1);
      dDl[j] = rnd();
      if (j < n) { dKey[j] = F.key[j]; }
      else { const e = F.sa[j - n]; dKey[j] = F.key[F.ea[e]] + (F.key[F.eb[e]] - F.key[F.ea[e]]) * F.su[j - n]; }
    }
    const px = new Float32Array(nt);
    const py = new Float32Array(nt);
    const pz = new Float32Array(nt);
    const qx = new Float32Array(nt);
    const qy = new Float32Array(nt);
    const qz = new Float32Array(nt);
    const sx = new Float32Array(nt);
    const sy = new Float32Array(nt);
    const sd = new Float32Array(nt);
    const dLock = new Float32Array(nt);
    const dE = new Float32Array(nt);
    const dNa = new Float32Array(nt);
    const dB = new Uint8Array(nt);                              // the depth bucket of each dot (a dot far from the body is judged over a wider range of depth)
    const dPb = new Float32Array(nt);
    const jx = new Float32Array(nt);
    const jy = new Float32Array(nt);
    const jz = new Float32Array(nt);
    const segX0 = new Float32Array(ne);
    const segY0 = new Float32Array(ne);
    const segX1 = new Float32Array(ne);
    const segY1 = new Float32Array(ne);
    const segG = new Uint8Array(ne);
    const segP = new Float32Array(ne);
    const tips = new Float32Array(ne * 2);
    const gcount = new Uint16Array(NB * 3);
    const ringX = new Float32Array(66);
    const ringY = new Float32Array(66);
    const ringD = new Float32Array(66);

    const glow = document.createElement('canvas');               // a soft white dot, drawn additively where the figure is being drawn or scanned
    glow.width = 48;
    glow.height = 48;
    (function () {
      const g = glow.getContext('2d');
      const grad = g.createRadialGradient(24, 24, 0, 24, 24, 24);
      grad.addColorStop(0, 'rgba(255,255,255,1)');
      grad.addColorStop(0.25, 'rgba(235,242,255,0.55)');
      grad.addColorStop(1, 'rgba(220,232,255,0)');
      g.fillStyle = grad;
      g.fillRect(0, 0, 48, 48);
    }());

    function fit() {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const w = Math.max(1, window.innerWidth);
      const h = Math.max(1, window.innerHeight);
      if (w === LAY.w && h === LAY.h && dpr === LAY.dpr) { return; }
      LAY.w = w;
      LAY.h = h;
      LAY.dpr = dpr;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      PL.pxm = clamp(h - 96 - 124, 230, 860) / (1.75 * 1.055);   // the head stands about 96 px under the top of the window, the floor ring 124 px above its bottom (the telemetry strip)
      PL.f = PL.pxm * PL.D;
      PL.cy = (h - 124) - YC * PL.pxm;
      LAY.redraw = true;
    }

    function project(x, y, z) {
      const x1 = x * PL.cyw + z * PL.syw;
      const z1 = -x * PL.syw + z * PL.cyw;
      const dy = y - YC;
      const y2 = dy * PL.cpt - z1 * PL.spt;
      const z2 = dy * PL.spt + z1 * PL.cpt;
      const depth = PL.D - z2;
      const k = PL.f / depth;
      PJ.x = PL.cx + x1 * k;
      PJ.y = PL.cy - y2 * k;
      PJ.d = depth;
    }

    function bucketOf(depth) {
      const t = 0.5 + (depth - PL.D) / 0.34;                     // the body is about 0.2 m deep: the front side is bucket 0, the far side bucket 5
      return t <= 0 ? 0 : (t >= 1 ? NB - 1 : Math.floor(t * NB));
    }

    LAY.setMode = function (mode) { LAY.mode = mode; LAY.redraw = true; LAY.moving = true; };
    LAY.setView = function (view) { LAY.view = view; LAY.visible = view !== 'results'; canvas.style.visibility = LAY.visible ? '' : 'hidden'; LAY.redraw = true; };
    LAY.setShift = function (px) { LAY.shiftT = px; LAY.moving = true; };
    LAY.shiftT = 0;
    LAY.setState = function (s) {
      Object.keys(s).forEach(function (k) { TG[k] = s[k]; });
      if (s.phase && s.phase !== 'idle' && s.alpha === undefined) { TG.alpha = 1; }
      canvas.dataset.phase = TG.phase;
      LAY.moving = true;
    };
    LAY.idle = function () { LAY.setState(Object.assign({}, IDLE)); };
    LAY.restart = function () {                                  // a new job (or the start): the pulse, the dissolve, the scan and the tint of the last one are gone; the shape eases on its own
      CU.pulse = -1;
      CU.dissolve = 0;
      LAY.pulseCb = null;
      CU.plane = 0;
      CU.noise = 0;
      CU.tint = 0;
      CU.ring = 0;
      CU.motion = 1;
      LAY.moving = true;
    };
    LAY.pulse = function (done) { CU.pulse = 0; CU.dissolve = 0; LAY.pulseCb = done || null; LAY.moving = true; };
    LAY.bind = function (isOpen) {                               // a drag on the open window turns the figure; it settles back by itself
      const opt = { signal: FXC.ac.signal };
      window.addEventListener('pointerdown', function (ev) {
        if (ev.button !== 0 || !LAY.visible || LAY.view === 'results' || !isOpen(ev)) { return; }
        orbit.drag = { x: ev.clientX, y: ev.clientY, t: ev.timeStamp };
        orbit.vyaw = 0;
      }, opt);
      window.addEventListener('pointermove', function (ev) {
        const d = orbit.drag;
        if (!d) { return; }
        orbit.yaw = clamp(orbit.yaw + (ev.clientX - d.x) * 0.0062, -3.2, 3.2);
        orbit.pit = clamp(orbit.pit + (ev.clientY - d.y) * 0.0032, -0.4, 0.4);
        const dtE = Math.max(0.008, (ev.timeStamp - d.t) / 1000);
        orbit.vyaw = clamp(orbit.vyaw * 0.5 + (ev.clientX - d.x) * 0.0062 / dtE * 0.5, -4, 4);       // let go while moving and it keeps turning, then settles
        d.x = ev.clientX;
        d.y = ev.clientY;
        d.t = ev.timeStamp;
        LAY.moving = true;
      }, opt);
      ['pointerup', 'pointercancel'].forEach(function (type) { window.addEventListener(type, function () { orbit.drag = null; }, opt); });
    };

    function ease(cur, target, rate, dt) { return cur + (target - cur) * (1 - Math.exp(-rate * dt)); }

    function step(dt) {
      CU.gather = ease(CU.gather, TG.gather, TG.gather < CU.gather ? 4.5 : 2.4, dt);
      CU.build = ease(CU.build, TG.build, TG.build < CU.build ? 4.5 : 2.2, dt);
      const scanning = TG.scanMode === 'value' || TG.scanMode === 'sweep';
      if (TG.scanMode === 'value') { CU.scan = ease(CU.scan, TG.scan, 2.6, dt); }
      else if (TG.scanMode === 'done') { CU.scan = ease(CU.scan, 1, 2.4, dt); }
      else if (TG.scanMode === 'none') { CU.scan = ease(CU.scan, 0, 4, dt); }
      CU.plane = ease(CU.plane, scanning ? 1 : 0, 3, dt);
      CU.noise = ease(CU.noise, scanning ? TG.jit : 0, 2.2, dt);
      CU.tint = ease(CU.tint, TG.tint, 2.4, dt);
      CU.motion = ease(CU.motion, LAY.mode === 'on' ? TG.motion : 0, 1.8, dt);
      CU.alpha = ease(CU.alpha, LAY.mode === 'on' || TG.phase !== 'idle' ? TG.alpha : 0, 2.4, dt);
      CU.ring = ease(CU.ring, TG.ring === null ? 0 : TG.ring, 5, dt);
      CU.ringOn = ease(CU.ringOn, TG.ring === null ? 0 : 1, 4, dt);
      CU.shift = ease(CU.shift, LAY.shiftT, 3, dt);
      LAY.moving = Math.abs(CU.gather - TG.gather) > 0.002 || Math.abs(CU.build - TG.build) > 0.002 || Math.abs(CU.plane - (scanning ? 1 : 0)) > 0.002 || Math.abs(CU.tint - TG.tint) > 0.002 ||
        Math.abs(CU.alpha - TG.alpha) > 0.002 || Math.abs(CU.ring - (TG.ring === null ? 0 : TG.ring)) > 0.002 || Math.abs(CU.shift - LAY.shiftT) > 0.5 || CU.motion > 0.01 || CU.pulse >= 0 || scanning ||
        Math.abs(CU.scan - (TG.scanMode === 'done' ? 1 : (TG.scanMode === 'value' ? TG.scan : CU.scan))) > 0.002 || !!orbit.drag || LAY.redraw;
    }

    LAY.frame = function (dt, t) {
      if (!LAY.visible) { return; }
      fit();
      step(dt);
      if (LAY.mode === 'minimal' && !LAY.moving) { return; }
      LAY.redraw = false;
      const on = LAY.mode === 'on';
      const m = CU.motion;
      const W = LAY.w;
      const Ht = LAY.h;

      // ---- the pointer: the head turns towards it (within a human range), the whole figure turns a little with it, a drag turns it freely and it settles back
      let tgY = 0;
      let tgP = 0;
      let pgY = 0;
      let pgP = 0;
      if (on && PTR.inside && m > 0.01) {
        tgY = clamp((PTR.x - PL.hx) / (0.45 * W), -1, 1) * 0.314;      // up to 18 degrees of yaw
        tgP = clamp((PTR.y - PL.hy) / (0.45 * Ht), -1, 1) * 0.175;     // up to 10 degrees of pitch
        pgY = clamp((PTR.x - W * 0.5) / (W * 0.5), -1, 1) * 0.16;
        pgP = clamp((PTR.y - Ht * 0.5) / (Ht * 0.5), -1, 1) * 0.08;
      }
      spring(gazeYaw, tgY * m, 7, dt);
      spring(gazePit, tgP * m, 7, dt);
      spring(parYaw, pgY * m, 3.2, dt);
      spring(parPit, pgP * m, 3.2, dt);
      if (!orbit.drag) {
        orbit.yaw += orbit.vyaw * dt;
        orbit.vyaw *= Math.exp(-dt * 2.6);
        orbit.yaw += (0 - orbit.yaw) * (1 - Math.exp(-dt / 2.0));
        orbit.pit += (0 - orbit.pit) * (1 - Math.exp(-dt / 2.0));
      }
      const yaw = parYaw.x + orbit.yaw + Math.sin(t * TAU / 13) * 0.045 * m;
      const pitch = 0.18 + parPit.x + orbit.pit;
      PL.cx = W * 0.5 + CU.shift;
      PL.cyw = Math.cos(yaw);
      PL.syw = Math.sin(yaw);
      PL.cpt = Math.cos(pitch);
      PL.spt = Math.sin(pitch);

      // ---- the pose: a 4 s breath, a weight shift over 9 s, the head's micro-motion and the cursor, arms that hang and sway
      const br = Math.sin(t * TAU / 4) * m;
      const swayX = 0.011 * Math.sin(t * TAU / 9 + 0.7) * m;
      const hyaw = gazeYaw.x + Math.sin(t * TAU / 7.3 + 0.4) * 0.02 * m;
      const hpit = gazePit.x + Math.sin(t * TAU / 11.1 + 1.3) * 0.012 * m;
      const chy = Math.cos(hyaw);
      const shy = Math.sin(hyaw);
      const chp = Math.cos(hpit);
      const shp = Math.sin(hpit);
      const armZ = [0.024 * Math.sin(t * TAU / 6.1) * m, -0.02 * Math.sin(t * TAU / 6.9 + 1.1) * m];
      const armX = [0.032 * Math.sin(t * TAU / 7.7 + 0.5) * m, 0.026 * Math.sin(t * TAU / 8.3 + 2.0) * m];
      const nk = F.neck;
      for (let i = 0; i < n; i += 1) {
        let x = F.bx[i];
        let y = F.by[i];
        let z = F.bz[i];
        const reg = F.reg[i];
        if (reg === 0) {
          const k = 1 + 0.017 * br * Math.exp(-Math.pow((y - 1.25) / 0.14, 2));
          x *= k;
          z *= k;
          y += 0.0045 * br * Math.exp(-Math.pow((y - 1.38) / 0.1, 2));
        } else if (reg === 3) {
          const a = F.arm[i] - 1;
          const sh = F.sh[a];
          let dx = x - sh[0];
          let dy = y - sh[1];
          let dz = z - sh[2];
          const cz = Math.cos(armZ[a]);
          const sz = Math.sin(armZ[a]);
          const cx = Math.cos(armX[a]);
          const sxn = Math.sin(armX[a]);
          const t1 = dx * cz - dy * sz;
          dy = dx * sz + dy * cz;
          dx = t1;
          const t2 = dy * cx - dz * sxn;
          dz = dy * sxn + dz * cx;
          dy = t2;
          x = sh[0] + dx;
          y = sh[1] + dy + 0.0045 * br;
          z = sh[2] + dz;
        }
        const hw = F.hw[i];
        if (hw > 0) {
          let cy = chy;
          let sy1 = shy;
          let cp = chp;
          let sp = shp;
          if (hw < 1) { cy = Math.cos(hyaw * hw); sy1 = Math.sin(hyaw * hw); cp = Math.cos(hpit * hw); sp = Math.sin(hpit * hw); }
          const dx = x - nk[0];
          const dy = y - nk[1];
          const dz = z - nk[2];
          const rx = dx * cy + dz * sy1;
          const rz = -dx * sy1 + dz * cy;
          const ry = dy * cp - rz * sp;
          const rz2 = dy * sp + rz * cp;
          x = nk[0] + rx;
          y = nk[1] + ry + 0.003 * br;
          z = nk[2] + rz2;
        }
        const by0 = F.by[i];
        x += swayX * (smooth01((by0 - 0.12) / 0.83) - 0.85 * smooth01((by0 - 0.95) / 0.5));       // the hips shift, the shoulders answer, the feet stay planted
        px[i] = x;
        py[i] = y;
        pz[i] = z;
      }
      for (let j = n; j < nt; j += 1) {
        const e = F.sa[j - n];
        const a = F.ea[e];
        const b = F.eb[e];
        const u = F.su[j - n];
        px[j] = px[a] + (px[b] - px[a]) * u;
        py[j] = py[a] + (py[b] - py[a]) * u;
        pz[j] = pz[a] + (pz[b] - pz[a]) * u;
      }

      // ---- assembly: far dots float on a slow orbit and join the body as `gather` grows; a dot locks in place when the build front reaches its key; below the scan plane they jitter
      if (t - LAY.noiseT > 0.07) {                               // the noise is held for a few frames, like a 1-SPP image, not redrawn at every one
        LAY.noiseT = t;
        for (let j = 0; j < nt; j += 1) { jx[j] = rnd() * 2 - 1; jy[j] = rnd() * 2 - 1; jz[j] = rnd() * 2 - 1; }
      }
      const g = CU.gather;
      const bd = CU.build > 0.992 ? 2 : CU.build;                // a build that has all but arrived is complete (the easing never quite reaches 1)
      let sv = CU.scan;
      if (TG.scanMode === 'sweep') { sv = 0.5 + 0.5 * Math.sin(t * 0.85 - 1.0); CU.scan = sv; }
      const ys = YTOP + (YBOT - YTOP) * sv;
      const dis = CU.dissolve;
      const pr = CU.pulse;
      const st = F.sternum;
      for (let j = 0; j < nt; j += 1) {
        const lock = smooth01((bd - dKey[j]) / 0.05 + 1);
        dLock[j] = lock;
        let ox = 0;
        let oy = 0;
        let oz = 0;
        let e = 1;
        if (lock < 1) {
          e = smooth01((g - 0.5 * dDl[j]) * 2);
          const th = dTh[j] + dOm[j] * t;
          const sp = Math.sin(dPh[j]);
          const far = 1 - e;
          const lm = 0.12 * m;
          ox = (far * (dR[j] * sp * Math.cos(th) - px[j]) + e * lm * Math.sin(t * 0.7 + dTh[j])) * (1 - lock);
          oy = (far * (0.95 + 0.86 * dR[j] * Math.cos(dPh[j]) - py[j]) + e * lm * Math.cos(t * 0.6 + dPh[j] * 2)) * (1 - lock);
          oz = (far * (dR[j] * sp * Math.sin(th) * 0.8 - pz[j]) + e * lm * Math.sin(t * 0.5 + dTh[j] * 1.7 + dPh[j])) * (1 - lock);
        }
        dE[j] = e;
        let na = 0;
        if (CU.noise > 0.002) { na = CU.noise * smooth01((ys - py[j]) / 0.09 + 0.3); }
        dNa[j] = na;
        if (na > 0) { ox += jx[j] * 0.016 * na; oy += jy[j] * 0.016 * na; oz += jz[j] * 0.016 * na; }
        if (dis > 0) {                                          // the figure opens outward as one body (its lines stay clean) while it fades; only the grain scatters on its own
          const k = 0.55 * dis * dis;
          ox += px[j] * k;
          oy += 0.22 * dis * dis;
          oz += pz[j] * k;
          if (j >= n) {
            ox += Math.cos(dTh[j]) * 0.25 * dis * dis;
            oy += (dPh[j] / Math.PI - 0.5) * 0.4 * dis * dis;
            oz += Math.sin(dTh[j]) * 0.25 * dis * dis;
          }
        }
        dPb[j] = 0;
        if (pr >= 0) {
          const d = Math.hypot(px[j] - st[0], py[j] - st[1], pz[j] - st[2]);
          dPb[j] = Math.exp(-Math.pow((d - pr) / 0.12, 2));
        }
        qx[j] = px[j] + ox;
        qy[j] = py[j] + oy;
        qz[j] = pz[j] + oz;
      }
      for (let j = 0; j < nt; j += 1) {
        const x1 = qx[j] * PL.cyw + qz[j] * PL.syw;
        const z1 = -qx[j] * PL.syw + qz[j] * PL.cyw;
        const dy = qy[j] - YC;
        const y2 = dy * PL.cpt - z1 * PL.spt;
        const z2 = dy * PL.spt + z1 * PL.cpt;
        const depth = PL.D - z2;
        const k = PL.f / depth;
        sx[j] = PL.cx + x1 * k;
        sy[j] = PL.cy - y2 * k;
        sd[j] = depth;
        const range = 0.34 + 1.4 * (1 - dE[j]) * (1 - dLock[j]);
        const tb = 0.5 + (depth - PL.D) / range;
        dB[j] = tb <= 0 ? 0 : (tb >= 1 ? NB - 1 : Math.floor(tb * NB));
      }
      PL.hx = sx[F.headIdx];                                     // where the head is on screen now: the cursor is measured from it
      PL.hy = sy[F.headIdx];

      // ---- draw
      const col = CU.tint <= 1 ? mixRgb(FIG_SILVER, FIG_AMBER, CU.tint) : mixRgb(FIG_AMBER, FIG_ROSE, CU.tint - 1);
      const colFar = CU.tint <= 0.02 ? FIG_ICE : mixRgb(FIG_ICE, col, Math.min(1, CU.tint));
      const alpha = CU.alpha * (1 - dis);
      const eFade = 1 - smooth01(dis * 1.6);                      // the lines go first, the dots a little later
      ctx.globalCompositeOperation = 'source-over';
      ctx.clearRect(0, 0, W, Ht);
      if (alpha < 0.004) { return; }

      drawFloor(alpha, col);
      if (CU.plane > 0.01) { drawPlane(ys, alpha); }

      // faces: a very faint fill between the rings, so that the figure reads as a volume (the overlap of the near and far sides makes the middle denser)
      const nq = F.nq;
      for (let b = NB - 1; b >= 0; b -= 1) {
        ctx.fillStyle = rgbaCss(mixRgb(col, colFar, (b + 0.5) / NB), 1);
        ctx.globalAlpha = 0.032 * alpha * (1 - dis);
        ctx.beginPath();
        let any = false;
        for (let q = 0; q < nq; q += 1) {
          const a = F.qa[q];
          const bb = F.qb[q];
          const c = F.qc[q];
          const d = F.qd[q];
          if (dKey[a] > bd || dKey[bb] > bd || dKey[c] > bd || dKey[d] > bd) { continue; }
          if (bucketOf((sd[a] + sd[bb] + sd[c] + sd[d]) * 0.25) !== b) { continue; }
          ctx.moveTo(sx[a], sy[a]);
          ctx.lineTo(sx[bb], sy[bb]);
          ctx.lineTo(sx[c], sy[c]);
          ctx.lineTo(sx[d], sy[d]);
          ctx.closePath();
          any = true;
        }
        if (any) { ctx.fill(); }
      }

      // edges: each is drawn from its first-built end towards the second, as far as the build front has got
      gcount.fill(0);
      let nseg = 0;
      let ntip = 0;
      let npb = 0;
      for (let e = 0; e < ne; e += 1) {
        const a = F.ea[e];
        const b = F.eb[e];
        const ka = dKey[a];
        const kb = dKey[b];
        const lo = ka <= kb ? a : b;
        const hi = ka <= kb ? b : a;
        const klo = ka <= kb ? ka : kb;
        const khi = ka <= kb ? kb : ka;
        const f = clamp((bd - klo) / (khi - klo + 0.003), 0, 1);
        if (f <= 0) { continue; }
        let x1 = sx[lo];
        let y1 = sy[lo];
        let x2;
        let y2;
        let depth;
        if (f >= 1) { x2 = sx[hi]; y2 = sy[hi]; depth = (sd[lo] + sd[hi]) * 0.5; }
        else {
          project(qx[lo] + (px[hi] - qx[lo]) * f, qy[lo] + (py[hi] - qy[lo]) * f, qz[lo] + (pz[hi] - qz[lo]) * f);
          x2 = PJ.x;
          y2 = PJ.y;
          depth = (sd[lo] + PJ.d) * 0.5;
          if (f > 0.04 && f < 0.96 && ntip < ne) { tips[ntip * 2] = x2; tips[ntip * 2 + 1] = y2; ntip += 1; }
        }
        const kind = F.ek[e];
        const gi = bucketOf(depth) * 3 + kind;
        segX0[nseg] = x1;
        segY0[nseg] = y1;
        segX1[nseg] = x2;
        segY1[nseg] = y2;
        segG[nseg] = gi;
        segP[nseg] = (dPb[lo] + dPb[hi]) * 0.5;
        gcount[gi] += 1;
        if (segP[nseg] > 0.2) { npb += 1; }
        nseg += 1;
      }
      const edgeA = [0.30, 0.66, 0.96];
      const edgeW = [0.8, 1.0, 1.25];
      for (let b = NB - 1; b >= 0; b -= 1) {
        const tt = (b + 0.5) / NB;
        const da = 1 - 0.86 * smooth01((tt - 0.12) / 0.72);
        const dw = 1.2 - 0.65 * tt;
        ctx.strokeStyle = rgbaCss(mixRgb(col, colFar, tt), 1);
        for (let cls = 0; cls < 3; cls += 1) {
          const gi = b * 3 + cls;
          if (!gcount[gi]) { continue; }
          ctx.globalAlpha = Math.min(1, edgeA[cls] * da * alpha * eFade);
          ctx.lineWidth = dw * edgeW[cls];
          ctx.beginPath();
          for (let s = 0; s < nseg; s += 1) {
            if (segG[s] !== gi) { continue; }
            ctx.moveTo(segX0[s], segY0[s]);
            ctx.lineTo(segX1[s], segY1[s]);
          }
          ctx.stroke();
        }
      }
      ctx.strokeStyle = rgbaCss(col, 1);                         // a faint halo under the bold contours of the near side only: they read as light, not as thin wire
      ctx.lineWidth = 3.4;
      for (let b = 0; b < 3; b += 1) {
        const gi = b * 3 + 2;
        if (!gcount[gi]) { continue; }
        ctx.globalAlpha = 0.05 * (1 - b * 0.28) * alpha * eFade;
        ctx.beginPath();
        for (let s = 0; s < nseg; s += 1) {
          if (segG[s] !== gi) { continue; }
          ctx.moveTo(segX0[s], segY0[s]);
          ctx.lineTo(segX1[s], segY1[s]);
        }
        ctx.stroke();
      }
      if (npb > 0) {                                             // the pulse lights the lines it crosses
        ctx.strokeStyle = 'rgb(255,255,255)';
        ctx.lineWidth = 1.2;
        ctx.globalAlpha = Math.min(1, 0.85 * eFade);
        ctx.beginPath();
        for (let s = 0; s < nseg; s += 1) {
          if (segP[s] > 0.2) { ctx.moveTo(segX0[s], segY0[s]); ctx.lineTo(segX1[s], segY1[s]); }
        }
        ctx.stroke();
      }

      // dots: the vertices of the figure, and the grain along the edges (a cloud while the file uploads, speckle in the part the scan has not cleaned yet)
      ctx.fillStyle = rgbaCss(col, 1);
      for (let b = NB - 1; b >= 0; b -= 1) {
        const tt = (b + 0.5) / NB;
        const da = 1 - 0.86 * smooth01((tt - 0.12) / 0.72);
        const size = 2.3 - 1.2 * tt;
        for (let j = 0; j < nt; j += 1) {
          if (j < n && !F.dot[j]) { continue; }
          if (dB[j] !== b) { continue; }
          let a;
          const lock = dLock[j];
          if (j < n) {
            a = lock >= 1 ? 0.9 : (0.3 + 0.55 * dE[j]) * (0.7 + 0.3 * Math.sin(t * 9 + dTh[j] * 5));
          } else {
            a = lock >= 1 ? 0.8 * dNa[j] : (0.24 + 0.5 * dE[j]) * (0.65 + 0.35 * Math.sin(t * 11 + dTh[j] * 7));
          }
          a = a * da * alpha + dPb[j] * 0.9;
          if (a < 0.02) { continue; }
          ctx.globalAlpha = Math.min(1, a);
          const s = size * (1 + dPb[j] * 0.9);
          ctx.fillRect(sx[j] - s * 0.5, sy[j] - s * 0.5, s, s);
        }
      }

      // the tips of the lines being drawn, the glints where the scan plane crosses the figure, the pulse
      ctx.globalCompositeOperation = 'lighter';
      ctx.globalAlpha = 0.9 * alpha;
      for (let i = 0; i < ntip; i += 1) { ctx.drawImage(glow, tips[i * 2] - 7, tips[i * 2 + 1] - 7, 14, 14); }
      if (CU.plane > 0.01) {
        ctx.globalAlpha = 0.7 * CU.plane * alpha;
        let glints = 0;
        for (let e = 0; e < ne && glints < 70; e += 1) {
          if (F.ek[e] === 0) { continue; }
          const a = F.ea[e];
          const b = F.eb[e];
          if ((qy[a] - ys) * (qy[b] - ys) >= 0 || dLock[a] < 1 || dLock[b] < 1) { continue; }
          const u = (ys - qy[a]) / (qy[b] - qy[a]);
          project(qx[a] + (qx[b] - qx[a]) * u, ys, qz[a] + (qz[b] - qz[a]) * u);
          ctx.drawImage(glow, PJ.x - 9, PJ.y - 9, 18, 18);
          glints += 1;
        }
      }
      if (pr >= 0) {
        project(st[0], st[1], st[2]);
        const rad = pr * PL.f / PJ.d;
        ctx.globalCompositeOperation = 'source-over';
        ctx.globalAlpha = Math.max(0, 0.5 * (1 - pr / 1.5)) * (1 - dis);
        ctx.strokeStyle = 'rgb(240,244,255)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.ellipse(PJ.x, PJ.y, rad, rad * 0.97, 0, 0, TAU);
        ctx.stroke();
        CU.pulse += dt * 1.2;
        if (CU.pulse > 1.5) { CU.dissolve = Math.min(1, CU.dissolve + dt / 0.75); }
        if (CU.dissolve >= 1 && !LAY.cbDone) { LAY.cbDone = true; if (LAY.pulseCb) { const cb = LAY.pulseCb; LAY.pulseCb = null; cb(); } }
      } else { LAY.cbDone = false; }
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 1;
      if (t - LAY.statT > 0.25) {
        LAY.statT = t;
        canvas.dataset.tilt = [gazeYaw.x.toFixed(3), gazePit.x.toFixed(3), parYaw.x.toFixed(3), orbit.yaw.toFixed(3)].join(' ');
        canvas.dataset.stage = [CU.gather.toFixed(2), CU.build.toFixed(2), CU.scan.toFixed(2), CU.alpha.toFixed(2)].join(' ');
      }
    };

    function drawFloor(alpha, col) {                             // one whisper-thin ring under the feet: it also shows the upload, as an arc that closes with the real byte fraction
      const Rf = 0.56;
      const N = 64;
      for (let i = 0; i <= N; i += 1) {
        const th = i / N * TAU;
        project(Rf * Math.cos(th), 0, Rf * Math.sin(th));
        ringX[i] = PJ.x;
        ringY[i] = PJ.y;
        ringD[i] = PJ.d;
      }
      ctx.strokeStyle = rgbaCss(col, 1);
      ctx.lineWidth = 0.8;
      for (let pass = 0; pass < 2; pass += 1) {
        ctx.globalAlpha = alpha * (pass === 0 ? 0.12 : 0.3);
        ctx.beginPath();
        for (let i = 0; i < N; i += 1) {
          const front = ringD[i] + ringD[i + 1] < 2 * PL.D;
          if ((pass === 1) !== front) { continue; }
          ctx.moveTo(ringX[i], ringY[i]);
          ctx.lineTo(ringX[i + 1], ringY[i + 1]);
        }
        ctx.stroke();
      }
      for (let i = 0; i < 24; i += 1) {                          // delicate coordinate ticks
        const th = i / 24 * TAU;
        const long = i % 6 === 0;
        project(Rf * Math.cos(th), 0, Rf * Math.sin(th));
        const x0 = PJ.x;
        const y0 = PJ.y;
        project((Rf + (long ? 0.05 : 0.028)) * Math.cos(th), 0, (Rf + (long ? 0.05 : 0.028)) * Math.sin(th));
        ctx.globalAlpha = alpha * (long ? 0.3 : 0.14);
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(PJ.x, PJ.y);
        ctx.stroke();
      }
      if (CU.ringOn > 0.01) {
        const arcEnd = ARC0 + TAU * CU.ring;
        const steps = Math.max(1, Math.round(CU.ring * N));
        ctx.lineWidth = 1.3;
        ctx.globalAlpha = alpha * 0.85 * CU.ringOn;
        ctx.beginPath();
        let lx = 0;
        let ly = 0;
        for (let i = 0; i <= steps; i += 1) {
          const th = ARC0 + (arcEnd - ARC0) * i / steps;
          project(Rf * Math.cos(th), 0, Rf * Math.sin(th));
          if (i === 0) { ctx.moveTo(PJ.x, PJ.y); } else { ctx.lineTo(PJ.x, PJ.y); }
          lx = PJ.x;
          ly = PJ.y;
        }
        ctx.stroke();
        ctx.globalCompositeOperation = 'lighter';
        ctx.globalAlpha = alpha * 0.9 * CU.ringOn;
        ctx.drawImage(glow, lx - 8, ly - 8, 16, 16);
        ctx.globalCompositeOperation = 'source-over';
      }
    }

    function drawPlane(ys, alpha) {                              // the scan plane: a frosted disc at the height of the denoiser's progress
      const Rp = 0.58;
      ctx.beginPath();
      for (let i = 0; i < 48; i += 1) {
        const th = i / 48 * TAU;
        project(Rp * Math.cos(th), ys, Rp * Math.sin(th));
        if (i === 0) { ctx.moveTo(PJ.x, PJ.y); } else { ctx.lineTo(PJ.x, PJ.y); }
      }
      ctx.closePath();
      ctx.globalAlpha = 0.07 * CU.plane * alpha;
      ctx.fillStyle = 'rgb(226,236,255)';
      ctx.fill();
      ctx.globalAlpha = 0.55 * CU.plane * alpha;
      ctx.strokeStyle = 'rgb(238,244,255)';
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }

    return LAY;
  }
  // ---------------------------------------------------------------------------------------------------------------- views: landing, processing, results
  // One of three views is shown, chosen from the REAL state of the page: no job = landing (a calm column over the particle backdrop); an upload, or a queued / running / failed /
  // cancelled job = processing (the figure fills the window, a quiet strip at the bottom edge has the telemetry); a finished job or the demo = results (the wipe studio).
  const VIEW_ID = { landing: 'view-landing', processing: 'view-processing', results: 'view-results' };
  const VW = { current: 'landing', timer: 0, delay: 0, rejectTimer: 0, toastTimer: 0, finishTimer: 0 };
  const HUD = { ref: null, acc: 0, total: 0 };
  const HUD_STAGE = { uploading: 'Uploading', preparing: 'Preparing', rendering: 'Rendering', denoising: 'Denoising', packaging: 'Packaging', done: 'Done', queued: 'Queued', failed: 'Failed', cancelled: 'Cancelled' };
  const EXPLAIN = {
    uploading: 'Sending the file to the local server. Nothing leaves this machine.',
    queued: 'One GPU job runs at a time: this one starts when the running job ends.',
    preparing: 'Unpacking and checking the input, then loading what the next stage needs.',
    rendering: 'Blender renders the 1-SPP passes: noisy colour, albedo, normals, depth and motion vectors.',
    denoising: 'The recurrent network denoises frame by frame and reuses the previous result through the motion vectors.',
    packaging: 'Writing the EXRs, the PNGs, the compare frames and report.json.'
  };
  const INTERACTIVE = 'button, a, input, select, textarea, summary, label, [role="slider"], .viewer, .timeline, .topbar, .jobbar, .landing-col, .hud, .log-drawer, .pop, .dock, .sheet, .footer, .transport, .empty';

  function setViewState(name, state) {
    const node = $(VIEW_ID[name]);
    node.dataset.state = state;
    node.hidden = state === 'idle';
  }

  function showView(name, opts) {
    const o = opts || {};
    if (VW.delay) { clearTimeout(VW.delay); VW.delay = 0; }
    if (o.delay) {
      VW.delay = setTimeout(function () { VW.delay = 0; showView(name, { quick: o.quick, sweep: o.sweep }); }, o.delay);
      return;
    }
    if (VW.current === name) { return; }
    const prev = VW.current;
    const quick = !!o.quick || !fxOn();
    VW.current = name;
    document.body.dataset.view = name;
    Object.keys(VIEW_ID).forEach(function (key) {
      if (key === name) { setViewState(key, 'active'); }
      else if (key === prev && !quick) { setViewState(key, 'leaving'); }
      else { setViewState(key, 'idle'); }
    });
    if (VW.timer) { clearTimeout(VW.timer); }
    VW.timer = setTimeout(function () {
      VW.timer = 0;
      Object.keys(VIEW_ID).forEach(function (key) { if (key !== VW.current) { setViewState(key, 'idle'); } });
    }, 420);
    $('jobbar').hidden = name === 'landing';
    const drawer = $('log-drawer');
    drawer.hidden = name === 'landing';
    if (name === 'results') { document.querySelector('.studio').appendChild(drawer); }
    else { document.querySelector('main').after(drawer); }
    document.body.classList.toggle('has-log', name !== 'landing');
    if (name === 'landing') { toggleLog(false); }
    togglePanel(null, false);
    placeLog();
    if (BG) { BG.setDim(name === 'processing' ? 0.55 : 1); }
    if (LIVE) { LIVE.setView(name); if (name === 'landing') { LIVE.idle(); } }          // back at the start the figure is a ghost again, whatever the way back
    if (o.sweep && fxOn() && BG) { BG.sweep(); }
    window.scrollTo(0, 0);
    if (name === 'results') { layout(); pump(); }
    fxKick();
  }

  function toast(message, tone) {
    const box = $('toast');
    box.textContent = message;
    box.className = 'toast' + (tone ? ' is-' + tone : '');
    box.hidden = false;
    if (VW.toastTimer) { clearTimeout(VW.toastTimer); }
    VW.toastTimer = setTimeout(function () { VW.toastTimer = 0; box.hidden = true; }, 4200);
  }

  // a refused file: the drop area shakes and its outline turns rose, and the reason is written out (never a stuck drop state)
  function portalReject(message) {
    const zone = $('dropzone');
    zone.classList.remove('is-rejected');
    void zone.offsetWidth;                                      // restarts the animation when it is hit twice in a row
    zone.classList.add('is-rejected');
    if (VW.rejectTimer) { clearTimeout(VW.rejectTimer); }
    VW.rejectTimer = setTimeout(function () { VW.rejectTimer = 0; zone.classList.remove('is-rejected'); }, 900);
    if (message) { showError(message); }
  }

  // the drop (or the press of Denoise): the points snap inward and one thin ring leaves the drop area; the demo gets a fast sweep instead
  function materialize(kind) {
    if (!fxOn() || !BG) { return; }
    if (kind === 'sweep') { BG.sweep(); return; }
    const r = $('dropzone').getBoundingClientRect();
    if (r.width) { BG.impulse(r.left + r.width / 2, r.top + r.height / 2); }
  }

  function toggleLog(force) {
    const drawer = $('log-drawer');
    const open = force === undefined ? drawer.dataset.open !== '1' : !!force;
    if (open && VW.current === 'results') { togglePanel(null, false); }
    drawer.dataset.open = open ? '1' : '0';
    document.body.classList.toggle('log-open', open);
    ['log-toggle', 'btn-log'].forEach(function (id) { $(id).setAttribute('aria-expanded', open ? 'true' : 'false'); });
    if (LIVE) { LIVE.setShift(open && window.innerWidth >= 1100 ? -Math.min(230, window.innerWidth * 0.16) : 0); }      // the figure steps aside for the drawer
    placeLog();
    if (open) { const box = $('log'); box.scrollTop = box.scrollHeight; }
    if (VW.current === 'results') { layout(); }
  }

  // the log drawer sits just above the telemetry strip (or the dock), whatever height that has
  function placeLog() {
    const hud = document.querySelector('.hud');
    const h = VW.current === 'processing' && hud ? hud.offsetHeight : 64;
    document.documentElement.style.setProperty('--log-bottom', (h + 8) + 'px');
  }

  function togglePanel(name, force) {
    let changed = false;
    ['report', 'export'].forEach(function (key) {
      const panel = $('panel-' + key);
      const open = key === name ? (force === undefined ? panel.hidden : !!force) : false;
      if (open && $('log-drawer').dataset.open === '1') { toggleLog(false); }
      changed = changed || panel.hidden === open;
      panel.hidden = !open;
      $('btn-' + key).setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    if (changed && VW.current === 'results') { layout(); }
  }

  function toggleSettings(force) {
    const box = $('settings-panel');
    const open = force === undefined ? box.dataset.open !== '1' : !!force;
    box.dataset.open = open ? '1' : '0';
    $('settings-toggle').setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  function openLimits() {
    const d = $('limits-banner');
    if (typeof d.showModal === 'function') { if (!d.open) { d.showModal(); } } else { d.setAttribute('open', ''); }
  }

  function closeLimits() {
    const d = $('limits-banner');
    if (typeof d.close === 'function') { d.close(); } else { d.removeAttribute('open'); }
  }

  // the one-line state of the settings, shown while the panel is closed
  function updateSettingsSummary() {
    const v = collectSettings().settings;
    const bits = [v.resolution === 'auto' ? 'auto size' : v.resolution, v.sky_history];
    if (S.kind !== 'zip') { bits.push(v.spp + ' spp'); }
    if (v.spatial_only) { bits.push('spatial'); }
    if (v.cut_frames) { bits.push(v.cut_frames.split(',').length + ' cut' + (v.cut_frames.indexOf(',') >= 0 ? 's' : '')); }
    $('settings-sum').textContent = bits.join(' · ');
  }

  function reportSummary(r) {
    const t = r.timing_ms && r.timing_ms.engine_total_per_frame;
    const bits = ['status ' + (r.status || '-')];
    if (typeof r.frames === 'number') { bits.push(r.frames + ' frames'); }
    if (t && typeof t.mean === 'number') { bits.push(num(t.mean, 3) + ' ms/frame'); }
    return bits.join(' · ');
  }

  function dragHasFiles(ev) {
    const types = ev.dataTransfer && ev.dataTransfer.types;
    return !!types && Array.prototype.indexOf.call(types, 'Files') >= 0;
  }

  // a file is over the window: the drop area brightens and tightens, and the background points bend inward towards it
  function setDragging(on) {
    document.body.classList.toggle('is-dragging', on);
    if (!BG) { return; }
    if (!on) { BG.attract(null, null); return; }
    const r = $('dropzone').getBoundingClientRect();
    if (VW.current === 'landing' && r.width) { BG.attract(r.left + r.width / 2, r.top + r.height / 2); }
    else { BG.attract(window.innerWidth / 2, window.innerHeight / 2); }
  }

  // ---------------------------------------------------------------------------------------------------------------- telemetry (the strip at the bottom edge)
  function jobMeta(job) {
    if (!job) { return ''; }
    if (job.kind === 'demo') { return 'demo output'; }
    const s = job.settings || {};
    const bits = [job.kind === 'zip' ? 'exr zip' : 'blend'];
    if (s.resolution) { bits.push(s.resolution === 'auto' ? 'auto size' : s.resolution); }
    if (job.kind === 'blend' && s.spp) { bits.push(s.spp + ' SPP'); }
    return bits.join(' · ');
  }

  // the stage, the counters and the clock read the same job fields as the progress bar: nothing here is a timer that runs on its own
  function hudRender(job, up) {
    let stage = '';
    let frame = '- / -';
    let eta = '-';
    HUD.ref = null;
    if (up) {
      stage = HUD_STAGE.uploading;
      frame = fmtBytes(up.loaded) + ' / ' + fmtBytes(up.total);
      if (up.speed && up.frac !== null && up.frac < 1) { eta = fmtDuration((up.total - up.loaded) / up.speed); }
      HUD.ref = { perf: S.upload ? S.upload.t0 : performance.now() };
    } else if (job) {
      const p = job.progress || {};
      const total = p.total || 0;
      if (job.state === 'queued') {
        stage = HUD_STAGE.queued;
        frame = 'position ' + (job.queue_position || 1);
        HUD.ref = { epoch: job.created_at };
      } else if (job.state === 'running') {
        stage = HUD_STAGE[job.stage] || STAGE_LABEL[job.stage] || job.stage;
        if (total) { frame = (p.frame || 0) + ' / ' + total; HUD.total = total; }
        if (typeof p.eta_seconds === 'number' && p.frame > 0) { eta = fmtDuration(p.eta_seconds); }
        HUD.ref = { epoch: job.started_at || job.created_at };
      } else {
        stage = HUD_STAGE[job.state] || job.state;
        const all = (job.report && job.report.frames) || total || HUD.total;      // the server forgets the total when the last stage starts: the report and the page remember it
        frame = (job.state === 'done' ? all : (p.frame || 0)) + ' / ' + (all || '-');
        if (job.state === 'done') { eta = '0s'; }
        HUD.ref = { fixed: job.started_at && job.finished_at ? job.finished_at - job.started_at : null };
      }
    }
    $('hud-stage').textContent = stage;
    $('hud-frame').textContent = frame;
    $('hud-eta').textContent = eta;
    hudTick();
    placeLog();
  }

  function hudTick() {
    const r = HUD.ref;
    let text = '-';
    if (r && r.perf !== undefined) { text = fmtDuration((performance.now() - r.perf) / 1000); }
    else if (r && r.epoch) { text = fmtDuration(Date.now() / 1000 - r.epoch); }
    else if (r && r.fixed !== undefined && r.fixed !== null) { text = fmtDuration(r.fixed); }
    $('hud-elapsed').textContent = text;
  }

  function hudNote(job) {
    const note = $('hud-note');
    let text = '';
    let cls = '';
    if (job.state === 'failed') { text = job.error || 'The job failed.'; cls = ' is-bad'; }
    else if (job.state === 'cancelled') { text = 'Cancelled: the temporary files were removed.'; cls = ' is-warn'; }
    note.hidden = !text;
    note.textContent = text.length > 600 ? text.slice(0, 600) + '…' : text;
    note.className = 'hud-note' + cls;
    placeLog();
  }

  // the report highlights, as soon as the report exists (while the completion pulse plays)
  function hudReport(job) {
    const box = $('hud-report');
    clearNode(box);
    const r = job && job.report;
    if (!r) { box.hidden = true; return; }
    const t = r.timing_ms && r.timing_ms.engine_total_per_frame;
    const st = r.stability || {};
    box.appendChild(stat('status', String(r.status || '-'), '', r.status === 'ok' ? 'is-good' : 'is-warn'));
    if (t) { box.appendChild(stat('ms / frame', num(t.mean, 3), 'p95 ' + num(t.p95, 3))); }
    box.appendChild(stat('max radiance', num(st.max_written_radiance, 4), '', st.max_written_radiance > 1e4 ? 'is-bad' : ''));
    box.appendChild(stat('history resets', count(Array.isArray(r.history_resets) ? r.history_resets.length : null)));
    box.hidden = false;
  }

  // what the figure does, from the real state: the upload fraction, the stage, the frame k / N of the stage
  function holoApply(job, up) {
    if (!LIVE) { return; }
    if (up) {
      LIVE.setState({ phase: 'scatter', gather: up.frac === null ? 0.15 : clamp(up.frac, 0, 1), build: 0, scanMode: 'none', jit: 1, tint: 0, motion: 1, ring: up.frac === null ? null : clamp(up.frac, 0, 1) });
      return;
    }
    if (!job || job.kind === 'demo') { return; }
    const p = job.progress || {};
    const frac = p.total && typeof p.fraction === 'number' ? clamp(p.fraction, 0, 1) : null;
    if (job.state === 'queued') {
      LIVE.setState({ phase: 'scatter', gather: 1, build: 0, scanMode: 'none', jit: 0.85, tint: 0, motion: 1, ring: null });
    } else if (job.state === 'failed') {
      LIVE.setState({ phase: 'fail', jit: 0, tint: 2, motion: 0, ring: null });
    } else if (job.state === 'cancelled') {
      LIVE.setState({ phase: 'cancel', jit: 0, tint: 1, motion: 0, ring: null });
    } else if (job.state === 'done') {
      LIVE.setState({ phase: 'done', gather: 1, build: 1, scanMode: 'done', jit: 0, tint: 0, motion: 1, ring: null });
    } else if (job.stage === 'preparing') {
      LIVE.setState({ phase: 'lock', gather: 1, build: 0, scanMode: 'none', jit: 0.7, tint: 0, motion: 1, ring: null });
    } else if (job.stage === 'rendering') {
      const t = { phase: 'build', gather: 1, scanMode: 'none', jit: 0.5, tint: 0, motion: 1, ring: null };
      if (frac !== null) { t.build = frac; }
      LIVE.setState(t);
    } else if (job.stage === 'denoising') {
      const t = { phase: 'scan', gather: 1, build: 1, jit: 0.8, tint: 0, motion: 1, ring: null };
      if (frac === null) { t.scanMode = 'sweep'; } else { t.scanMode = 'value'; t.scan = frac; }
      LIVE.setState(t);
    } else if (job.stage === 'packaging') {
      LIVE.setState({ phase: 'finish', gather: 1, build: 1, scanMode: 'done', jit: 0, tint: 0, motion: 1, ring: null });
    }
  }

  // a job finished well (or the demo was opened): the pulse runs through the figure and it dissolves, then the studio takes over
  function completeJob(job) {
    const mine = S.attach;
    const demo = job.kind === 'demo';
    if (VW.finishTimer) { clearTimeout(VW.finishTimer); VW.finishTimer = 0; }
    if (!demo && VW.current === 'processing' && fxOn() && LIVE && !document.hidden) {
      holoApply(job, null);
      LIVE.pulse(function () { if (mine === S.attach) { showView('results'); } });
      VW.finishTimer = setTimeout(function () {                 // a hidden tab draws nothing, so a pulse could never end: change the view anyway
        VW.finishTimer = 0;
        if (mine === S.attach && VW.current === 'processing') { showView('results'); }
      }, 3400);
    } else {
      showView('results', { sweep: demo && VW.current === 'landing' });
    }
  }

  // back to the start: nothing of the job stays on the page (the server keeps a finished job until its time-to-live, or until it is deleted)
  function resetToLanding() {
    detachJob();
    closeStudio();
    S.job = null;
    S.jobId = null;
    S.shown = null;
    if (VW.finishTimer) { clearTimeout(VW.finishTimer); VW.finishTimer = 0; }
    try { sessionStorage.removeItem('luminart.job'); } catch (e) { /* ignore */ }
    resetLog();
    renderReport(null);
    renderDownloads(null);
    hudReport(null);
    $('hud-note').hidden = true;
    $('btn-cancel').hidden = true;
    $('btn-delete').hidden = true;
    $('btn-return').hidden = true;
    $('job-name').textContent = 'No job yet';
    $('job-name').title = '';
    $('job-meta').textContent = '';
    const st = $('job-state');
    st.textContent = 'idle';
    st.className = 'state';
    $('progress-text').textContent = '';
    const bar = $('progress-bar');
    bar.classList.remove('is-indeterminate', 'is-failed', 'is-done');
    bar.querySelector('.progress-fill').style.width = '0%';
    renderStepper(null, false);
    clearError();
    clearFile();
    $('log-tail').textContent = '';
    toggleLog(false);
    if (LIVE) { LIVE.restart(); LIVE.idle(); }
    showView('landing');
    updateStartState();
  }

  function pickFile(accept) {
    const input = $('file-input');
    input.accept = accept;
    input.click();
    input.accept = '.blend,.zip';
  }

  // the effect layers: the backdrop and the figure, and every global listener they need (all removed by destroyFx)
  function bindFx() {
    const opt = { signal: FXC.ac.signal };
    BG = createBackdrop($('bg-canvas'));
    LIVE = createHolo($('holo-canvas'));
    LIVE.bind(function (ev) { return !!ev.target && !!ev.target.closest && !ev.target.closest(INTERACTIVE); });
    const clock = { frame: function (dt) { HUD.acc += dt; if (HUD.acc >= 0.5) { HUD.acc = 0; if (VW.current === 'processing') { hudTick(); } } } };
    FXC.layers.push(BG, LIVE, clock);
    window.addEventListener('pointermove', function (ev) { PTR.x = ev.clientX; PTR.y = ev.clientY; PTR.inside = ev.pointerType !== 'touch'; }, { passive: true, signal: FXC.ac.signal });
    document.documentElement.addEventListener('mouseleave', function () { PTR.inside = false; }, opt);
    window.addEventListener('pointerdown', function (ev) {      // a click on the open window sends a ring through the points
      if (ev.button !== 0 || !ev.target || !ev.target.closest) { return; }
      if (ev.target.closest(INTERACTIVE)) { return; }
      BG.ripple(ev.clientX, ev.clientY);
    }, opt);
    window.addEventListener('dragenter', function (ev) { if (dragHasFiles(ev)) { setDragging(true); } }, opt);
    window.addEventListener('dragover', function (ev) { if (dragHasFiles(ev)) { setDragging(true); } }, opt);
    window.addEventListener('dragleave', function (ev) { if (!ev.relatedTarget) { setDragging(false); } }, opt);
    window.addEventListener('dragend', function () { setDragging(false); }, opt);
    window.addEventListener('drop', function () { setDragging(false); }, opt);
    document.addEventListener('visibilitychange', function () { if (document.hidden) { fxStop(); } else { fxKick(); } }, opt);
    window.addEventListener('pagehide', destroyFx, { once: true });
    FXC.ready = true;
    initFxMode();
    LIVE.setView(VW.current);
    LIVE.idle();
    $('fx-toggle').addEventListener('click', function () { setFxMode(FXC.mode === 'on' ? 'minimal' : 'on', true); }, opt);
    fxKick();
  }

  // ---------------------------------------------------------------------------------------------------------------- wiring
  function isTypingTarget(t) {
    if (!t || !t.tagName) { return false; }
    const tag = t.tagName.toLowerCase();
    return tag === 'input' || tag === 'select' || tag === 'textarea' || t.isContentEditable === true;
  }

  function init() {
    V.viewer = $('viewer');
    V.wrap = $('stage-wrap');
    V.stage = V.viewer.querySelector('.stage');
    V.cd = $('viewer-canvas-denoised');
    V.cn = $('viewer-canvas-noisy');
    V.ctxD = V.cd.getContext('2d');
    V.ctxN = V.cn.getContext('2d');
    V.handle = $('wipe-handle');
    V.labelLeft = V.viewer.querySelector('.wipe-label-left');
    V.note = $('viewer-note');
    V.tl = $('timeline');
    V.fill = V.tl.querySelector('.tl-fill');
    V.thumb = V.tl.querySelector('.tl-thumb');
    V.ticks = V.tl.querySelector('.tl-ticks');
    V.cached = V.tl.querySelector('.tl-cached');
    V.tip = V.tl.querySelector('.tl-tip');

    // input: drag and drop, click, keyboard
    const dz = $('dropzone');
    const input = $('file-input');
    dz.addEventListener('click', function () { input.click(); });
    dz.addEventListener('keydown', function (ev) {
      if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); input.click(); }
    });
    input.addEventListener('change', function () { if (input.files && input.files[0]) { if (setFile(input.files[0])) { autoStart(); } } });
    ['dragenter', 'dragover'].forEach(function (type) {
      dz.addEventListener(type, function (ev) { ev.preventDefault(); dz.classList.add('is-over'); });
    });
    ['dragleave', 'dragend'].forEach(function (type) {
      dz.addEventListener(type, function () { dz.classList.remove('is-over'); });
    });
    // a file dropped on the drop area, or anywhere beside it, is taken; it never makes the browser navigate away
    window.addEventListener('dragover', function (ev) { ev.preventDefault(); });
    window.addEventListener('drop', function (ev) {
      if (!dragHasFiles(ev)) { return; }
      ev.preventDefault();
      dz.classList.remove('is-over');
      if (VW.current !== 'landing') { toast('A job is on screen: return to the start first (a running job can be cancelled).', 'warn'); return; }
      const files = ev.dataTransfer && ev.dataTransfer.files;
      if (!files || !files.length) { portalReject('Drop a file (a .blend or a .zip), not a folder.'); return; }
      if (files.length > 1) { portalReject('Drop one file at a time.'); return; }
      if (setFile(files[0])) { autoStart(); }
    });
    $('btn-clear-file').addEventListener('click', clearFile);
    $('btn-demo').addEventListener('click', loadDemo);
    $('mode-blend').addEventListener('click', function () { pickFile('.blend'); });
    $('mode-zip').addEventListener('click', function () { pickFile('.zip'); });
    $('btn-return').addEventListener('click', function () {
      const gone = S.job && S.job.deletable && S.job.kind !== 'demo' ? S.job.id : null;
      resetToLanding();
      if (gone) { api('DELETE', '/api/jobs/' + gone).catch(function () { /* the time-to-live clears it anyway */ }); }
    });
    $('btn-new-job').addEventListener('click', resetToLanding);
    $('log-toggle').addEventListener('click', function () { toggleLog(); });
    $('btn-log').addEventListener('click', function () { toggleLog(); });
    $('btn-report').addEventListener('click', function () { togglePanel('report'); });
    $('btn-export').addEventListener('click', function () { togglePanel('export'); });
    $('settings-toggle').addEventListener('click', function () { toggleSettings(); });
    $('btn-limits').addEventListener('click', openLimits);
    $('btn-limits-close').addEventListener('click', closeLimits);
    $('limits-banner').addEventListener('click', function (ev) {           // a click on the dimmed window outside the sheet closes it
      const r = $('limits-banner').getBoundingClientRect();
      if (ev.clientX < r.left || ev.clientX > r.right || ev.clientY < r.top || ev.clientY > r.bottom) { closeLimits(); }
    });
    document.addEventListener('pointerdown', function (ev) {                 // a click outside the report / export panel closes it
      if (ev.target && ev.target.closest && !ev.target.closest('.pop, .dock, .studio-main, .log-drawer')) { togglePanel(null, false); }
    });
    $('btn-start').addEventListener('click', startUpload);
    $('btn-cancel').addEventListener('click', cancelJob);
    $('btn-delete').addEventListener('click', deleteJob);

    ['setting-frames', 'setting-cuts', 'setting-spp', 'setting-seed'].forEach(function (id) { $(id).addEventListener('input', updateStartState); });
    ['setting-sky', 'setting-spatial', 'setting-keep-passes'].forEach(function (id) { $(id).addEventListener('change', updateStartState); });
    $('setting-resolution').addEventListener('change', function () { updateVram(); updateStartState(); });
    $('setting-autoexec').addEventListener('change', function () {
      $('autoexec-warning').classList.toggle('is-armed', $('setting-autoexec').checked);
      updateStartState();
    });

    // player controls
    $('btn-play').addEventListener('click', togglePlay);
    $('btn-prev').addEventListener('click', function () { step(-1); });
    $('btn-next').addEventListener('click', function () { step(1); });
    $('fps-select').addEventListener('change', function () { P.fps = Number($('fps-select').value) || 24; });
    $('speed-select').addEventListener('change', function () { P.speed = Number($('speed-select').value) || 1; });
    $('loop-toggle').addEventListener('change', function () { P.loop = $('loop-toggle').checked; pump(); });
    [1, 2, 4].forEach(function (z) { $('zoom-' + z).addEventListener('click', function () { setZoom(z); }); });
    P.fps = Number($('fps-select').value) || 24;                  // browsers restore form values on a soft reload: the player must start with what the controls show
    P.speed = Number($('speed-select').value) || 1;
    P.loop = $('loop-toggle').checked;

    // timeline: click / drag to scrub
    V.tl.addEventListener('pointerdown', function (ev) {
      if (!P.id) { return; }
      V.tl.setPointerCapture(ev.pointerId);
      P.scrub = true;
      setIndex(timelineIndex(ev));
    });
    V.tl.addEventListener('pointermove', function (ev) {
      if (P.scrub) { setIndex(timelineIndex(ev)); }
      showTip(ev);
    });
    ['pointerup', 'pointercancel'].forEach(function (type) {
      V.tl.addEventListener(type, function () { P.scrub = false; });
    });
    V.tl.addEventListener('pointerleave', function () { V.tip.hidden = true; });

    // wipe handle: drag, or the arrow keys when it has the focus
    V.handle.addEventListener('pointerdown', function (ev) {
      ev.preventDefault();
      ev.stopPropagation();
      V.handle.setPointerCapture(ev.pointerId);
      P.wiping = true;
    });
    V.handle.addEventListener('pointermove', function (ev) {
      if (!P.wiping) { return; }
      const r = V.viewer.getBoundingClientRect();
      P.wipe = clamp((ev.clientX - r.left - P.x0) / Math.max(1, P.sw), 0, 1);
      placeWipe();
    });
    ['pointerup', 'pointercancel'].forEach(function (type) {
      V.handle.addEventListener(type, function () { P.wiping = false; });
    });
    V.handle.addEventListener('keydown', function (ev) {
      const stepSize = ev.shiftKey ? 0.1 : 0.02;
      let used = true;
      if (ev.key === 'ArrowLeft') { P.wipe = clamp(P.wipe - stepSize, 0, 1); }
      else if (ev.key === 'ArrowRight') { P.wipe = clamp(P.wipe + stepSize, 0, 1); }
      else if (ev.key === 'Home') { P.wipe = 0; }
      else if (ev.key === 'End') { P.wipe = 1; }
      else { used = false; }
      if (used) { ev.preventDefault(); ev.stopPropagation(); placeWipe(); }
    });

    // pan a zoomed image by dragging it
    V.viewer.addEventListener('pointerdown', function (ev) {
      if (P.zoom <= 1 || ev.target === V.handle || V.handle.contains(ev.target)) { return; }
      V.viewer.setPointerCapture(ev.pointerId);
      P.panning = { x: ev.clientX, y: ev.clientY, px: P.panX, py: P.panY };
      V.viewer.classList.add('is-panning');
    });
    V.viewer.addEventListener('pointermove', function (ev) {
      if (!P.panning) { return; }
      P.panX = P.panning.px + (ev.clientX - P.panning.x);
      P.panY = P.panning.py + (ev.clientY - P.panning.y);
      layout();
    });
    ['pointerup', 'pointercancel'].forEach(function (type) {
      V.viewer.addEventListener(type, function () { P.panning = null; V.viewer.classList.remove('is-panning'); });
    });

    // keyboard shortcuts: Space play / pause, ArrowLeft / ArrowRight step (Shift = 10), Home / End, 1 2 4 zoom, L loop; Escape closes the report / export panel
    document.addEventListener('keydown', function (ev) {
      if (ev.key === 'Escape') { togglePanel(null, false); }
      if (!P.id || ev.defaultPrevented || ev.ctrlKey || ev.metaKey || ev.altKey || isTypingTarget(ev.target)) { return; }
      const tag = ev.target && ev.target.tagName ? ev.target.tagName.toLowerCase() : '';
      if (ev.key === ' ' || ev.code === 'Space') {
        if (tag === 'button' || tag === 'a' || tag === 'summary') { return; }   // let the focused control act on Space
        ev.preventDefault();
        togglePlay();
      } else if (ev.key === 'ArrowLeft') { ev.preventDefault(); step(ev.shiftKey ? -10 : -1); }
      else if (ev.key === 'ArrowRight') { ev.preventDefault(); step(ev.shiftKey ? 10 : 1); }
      else if (ev.key === 'Home') { ev.preventDefault(); setIndex(0); }
      else if (ev.key === 'End') { ev.preventDefault(); setIndex(P.n - 1); }
      else if (ev.key === '1') { setZoom(1); }
      else if (ev.key === '2') { setZoom(2); }
      else if (ev.key === '4') { setZoom(4); }
      else if (ev.key === 'l' || ev.key === 'L') {
        const box = $('loop-toggle');
        box.checked = !box.checked;
        P.loop = box.checked;
        pump();
      }
    });
    document.addEventListener('visibilitychange', function () { if (document.hidden && P.playing) { pause(); } });
    let resizeTimer = 0;
    window.addEventListener('resize', function () {
      if (resizeTimer) { return; }
      resizeTimer = requestAnimationFrame(function () { resizeTimer = 0; layout(); placeLog(); });
    });

    // log: follow the tail unless the reader scrolled up
    const log = $('log');
    log.addEventListener('scroll', function () {
      if (log.scrollTop + log.clientHeight >= log.scrollHeight - 28) { $('log-jump').hidden = true; }
    });
    $('log-jump').addEventListener('click', function () { log.scrollTop = log.scrollHeight; $('log-jump').hidden = true; });

    renderStepper(null, false);
    onKindChange();
    refreshHealth();
    updateStartState();
    bindFx();
    // a link such as /?demo&frame=161 opens the instant demo (and lands on that frame); otherwise re-attach to the last job
    const link = new URLSearchParams(window.location.search);
    if (link.has('demo')) {
      loadDemo().then(function () {
        const want = link.get('frame');
        const idx = P.id && want !== null && want.trim() !== '' ? P.labels.indexOf(Number(want)) : -1;
        if (idx >= 0) { setIndex(idx); }
      });
    } else {
      restoreJob();
    }
  }

  init();
}());
