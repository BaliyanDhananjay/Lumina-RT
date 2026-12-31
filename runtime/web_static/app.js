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
    xhr: null, upload: null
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
    pill.className = 'pill pill-status ' + cls;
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

  function applyHealth(h) {
    const gpu = h.gpu || {};
    const parts = ['online'];
    if (gpu.checked) {
      parts.push(gpu.device || (gpu.cuda === false ? 'no CUDA GPU' : 'GPU'));
      const providers = gpu.providers || [];
      const ep = providers.indexOf('CUDAExecutionProvider') >= 0 ? 'CUDAExecutionProvider' : providers[0];     // the engine registers CUDA first (ONNX Runtime may list TensorRT before it)
      if (ep) { parts.push(String(ep).replace('ExecutionProvider', '')); }
    } else {
      parts.push('probing the GPU...');
    }
    const b = h.blender || {};
    parts.push(b.present ? ('Blender ' + (b.version || '')).trim() : 'no Blender');
    const tip = [];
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
    btn.textContent = demo.available ? 'Instant demo · ' + demo.frames + ' frames' : 'Instant demo (not available)';
    updateDemoButton();
    $('demo-hint').textContent = demo.available
      ? 'Opens ' + demo.name + ' in under a second: scrub, wipe, play, read the report.'
      : 'No demo output found. Start the server with --demo-dir pointing at a finished output folder.';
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

  function setFile(file) {
    if (!file) { return; }
    const kind = fileKind(file.name);
    if (!kind) { showError('Only .blend scenes and .zip EXR sequences are accepted (not ' + (file.name || 'this file') + ').'); return; }
    const maxMb = S.health && S.health.limits ? S.health.limits.max_upload_mb : 500;
    if (file.size > maxMb * 1024 * 1024) {
      showError(file.name + ' is ' + fmtBytes(file.size) + ': the upload limit is ' + maxMb + ' MB (the server option --max-upload-mb raises it).');
      return;
    }
    if (file.size === 0) { showError('This file is empty.'); return; }
    S.file = file;
    S.kind = kind;
    clearError();
    $('file-chip').hidden = false;
    $('file-kind').textContent = kind === 'blend' ? 'blend' : 'exr zip';
    $('file-name').textContent = file.name;
    $('file-name').title = file.name;
    $('file-size').textContent = fmtBytes(file.size);
    $('dropzone').classList.add('has-file');
    onKindChange();
    updateStartState();
  }

  function clearFile() {
    S.file = null;
    S.kind = null;
    $('file-input').value = '';
    $('file-chip').hidden = true;
    $('dropzone').classList.remove('has-file');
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
    btn.title = busy && demo.available ? 'Wait for the running job, or cancel it, to open the demo.' : '';
  }

  function updateStartState() {
    const btn = $('btn-start');
    const hint = $('start-hint');
    const v = collectSettings();
    ['frames', 'cuts', 'spp', 'seed'].forEach(function (name) { setFieldError(name, v.errors[name] || ''); });
    const busy = isBusy();
    updateDemoButton();
    const preset = S.health && S.health.presets ? S.health.presets[v.settings.resolution] : null;
    const blender = S.health && S.health.blender ? S.health.blender : {};
    let reason = '';
    if (S.xhr) { reason = 'Uploading...'; }
    else if (busy) { reason = 'A job is running: wait for it or cancel it.'; }
    else if (S.online === false) { reason = 'The server is offline.'; }
    else if (!S.file) { reason = 'Choose a file to begin.'; }
    else if (S.kind === 'blend' && S.health && !blender.present) { reason = 'Blender was not found on this machine: only EXR zips can be denoised.'; }
    else if (preset && preset.graph_present === false) { reason = 'The ' + v.settings.resolution + ' graph is not exported (run src/export_onnx.py).'; }
    else if (!v.ok) { reason = Object.keys(v.errors).map(function (k) { return v.errors[k]; })[0]; }
    btn.disabled = !!reason;
    if (reason) { hint.textContent = reason; }
    else {
      const res = v.settings.resolution === 'auto' ? 'the resolution of the frames' : (preset ? preset.width + 'x' + preset.height : v.settings.resolution);
      hint.textContent = 'Ready: ' + S.file.name + ' → ' + res + (S.kind === 'blend' ? ', ' + v.settings.spp + ' SPP' : '') + '.';
    }
  }

  // ---------------------------------------------------------------------------------------------------------------- upload
  function startUpload() {
    const v = collectSettings();
    if (!v.ok || !S.file || S.xhr) { return; }
    clearError();
    detachJob();
    closeStudio();
    resetLog();
    renderReport(null);
    renderDownloads(null);
    S.job = null;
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
        showError((data && data.error) || ('The server answered HTTP ' + xhr.status + '.'));
        renderUploadFailed();
      }
      updateStartState();
    };
    xhr.onerror = function () {
      endUploadUi();
      showError('The upload failed: the connection was closed (the file may be larger than the server accepts, or the server stopped).');
      renderUploadFailed();
      updateStartState();
    };
    xhr.onabort = function () {
      endUploadUi();
      renderUploadFailed(true);
      updateStartState();
    };
    renderUpload(0, 0, S.file.size, 0);
    updateStartState();
    xhr.send(fd);
  }

  function endUploadUi() {
    S.xhr = null;
    S.upload = null;
    const cancelBtn = $('btn-cancel');
    cancelBtn.textContent = 'Cancel job';
    cancelBtn.hidden = true;
  }

  function renderUpload(frac, loaded, total, speed) {
    $('job-name').textContent = S.file ? S.file.name : '';
    const st = $('job-state');
    st.textContent = 'uploading';
    st.className = 'pill pill-state is-running';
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
  }

  function renderUploadFailed(cancelled) {
    const st = $('job-state');
    st.textContent = cancelled ? 'cancelled' : 'failed';
    st.className = 'pill pill-state ' + (cancelled ? 'is-cancelled' : 'is-failed');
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
    detachJob();
    closeStudio();
    renderReport(null);
    renderDownloads(null);
    S.job = null;
    S.jobId = null;
    try { sessionStorage.removeItem('luminart.job'); } catch (e) { /* ignore */ }
    $('btn-cancel').hidden = true;
    $('btn-delete').hidden = true;
    const st = $('job-state');
    st.textContent = 'gone';
    st.className = 'pill pill-state is-failed';
    const bar = $('progress-bar');
    bar.classList.remove('is-indeterminate', 'is-done');
    bar.classList.add('is-failed');
    $('progress-text').textContent = 'The server no longer has this job.';
    renderStepper(null, false);
    showError('This job no longer exists on the server (it was deleted, it expired, or the server was restarted).');
    updateStartState();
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
    renderReport(job);
    renderDownloads(job);
    if (job.state === 'done') { openStudio(job); }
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
    st.className = 'pill pill-state is-' + job.state;
    renderStepper(job, false);
    renderProgress(job);
    $('btn-cancel').textContent = 'Cancel job';
    $('btn-cancel').hidden = !job.cancellable;
    $('btn-delete').hidden = !job.deletable;
    if (job.state === 'failed' && job.error) { showError(job.error); }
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
      line = 'Failed' + (job.error ? ': ' + job.error.split('\n')[0] : '');
    } else if (job.state === 'cancelled') {
      pct = 0;
      line = 'Cancelled: the temporary files were removed.';
    } else if (job.state === 'queued') {
      bar.classList.add('is-indeterminate');
      line = 'Queued · position ' + (job.queue_position || 1) + ': one GPU job runs at a time.';
    } else if (p.total && typeof p.fraction === 'number') {
      pct = clamp(p.fraction * 100, 0, 100);
      line = (STAGE_LABEL[p.stage] || p.stage) + ' · frame ' + p.frame + ' / ' + p.total + (typeof p.eta_seconds === 'number' && p.frame > 0 ? ' · ETA ' + fmtDuration(p.eta_seconds) : '');
    } else {
      bar.classList.add('is-indeterminate');
      line = (STAGE_LABEL[p.stage] || STAGE_LABEL[job.stage] || job.stage) + (p.message && p.message !== job.stage ? ' · ' + p.message : '') + '...';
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
    b.textContent = '❚❚';
    b.setAttribute('aria-label', 'Pause');
    P.raf = requestAnimationFrame(frameLoop);
  }

  function pause() {
    P.playing = false;
    if (P.raf) { cancelAnimationFrame(P.raf); P.raf = 0; }
    setBuffering(false);
    const b = $('btn-play');
    b.textContent = '▶';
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
    const vw = V.viewer.clientWidth;
    if (vw <= 0) { return; }
    const maxH = Math.max(240, window.innerHeight - 400);     // leave room for the header, the transport and the timeline: the whole studio fits one screen
    const scale = Math.min(vw / P.w, maxH / P.h);
    P.fitW = P.w * scale;
    P.fitH = P.h * scale;
    V.viewer.style.height = Math.round(P.fitH) + 'px';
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
      detachJob();
      closeStudio();
      S.job = null;
      S.jobId = null;
      try { sessionStorage.removeItem('luminart.job'); } catch (e) { /* ignore */ }
      resetLog();
      renderReport(null);
      renderDownloads(null);
      $('btn-cancel').hidden = true;
      $('btn-delete').hidden = true;
      $('job-name').textContent = 'No job yet';
      $('job-name').title = '';
      const st = $('job-state');
      st.textContent = 'idle';
      st.className = 'pill pill-state';
      $('progress-text').textContent = '';
      $('progress-bar').querySelector('.progress-fill').style.width = '0%';
      renderStepper(null, false);
      clearError();
      updateStartState();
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

  // ---------------------------------------------------------------------------------------------------------------- wiring
  function isTypingTarget(t) {
    if (!t || !t.tagName) { return false; }
    const tag = t.tagName.toLowerCase();
    return tag === 'input' || tag === 'select' || tag === 'textarea' || t.isContentEditable === true;
  }

  function init() {
    V.viewer = $('viewer');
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
    input.addEventListener('change', function () { if (input.files && input.files[0]) { setFile(input.files[0]); } });
    ['dragenter', 'dragover'].forEach(function (type) {
      dz.addEventListener(type, function (ev) { ev.preventDefault(); dz.classList.add('is-over'); });
    });
    ['dragleave', 'dragend'].forEach(function (type) {
      dz.addEventListener(type, function () { dz.classList.remove('is-over'); });
    });
    dz.addEventListener('drop', function (ev) {
      ev.preventDefault();
      dz.classList.remove('is-over');
      const files = ev.dataTransfer && ev.dataTransfer.files;
      if (!files || !files.length) { showError('Drop a file (a .blend or a .zip), not a folder.'); return; }
      if (files.length > 1) { showError('Drop one file at a time.'); return; }
      setFile(files[0]);
    });
    // a file dropped beside the zone must not make the browser navigate away
    window.addEventListener('dragover', function (ev) { ev.preventDefault(); });
    window.addEventListener('drop', function (ev) { ev.preventDefault(); });
    $('btn-clear-file').addEventListener('click', clearFile);
    $('btn-demo').addEventListener('click', loadDemo);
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

    // keyboard shortcuts: Space play / pause, ArrowLeft / ArrowRight step (Shift = 10), Home / End, 1 2 4 zoom, L loop
    document.addEventListener('keydown', function (ev) {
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
      resizeTimer = requestAnimationFrame(function () { resizeTimer = 0; layout(); });
    });

    // log: follow the tail unless the reader scrolled up
    const log = $('log');
    log.addEventListener('scroll', function () {
      if (log.scrollTop + log.clientHeight >= log.scrollHeight - 28) { $('log-jump').hidden = true; }
    });
    $('log-jump').addEventListener('click', function () { log.scrollTop = log.scrollHeight; $('log-jump').hidden = true; });

    // the limits banner: open the first time, remembered as read afterwards
    const banner = $('limits-banner');
    try { if (localStorage.getItem('luminart.limits.seen') === '1') { banner.open = false; } } catch (e) { /* ignore */ }
    banner.addEventListener('toggle', function () {
      try { localStorage.setItem('luminart.limits.seen', banner.open ? '0' : '1'); } catch (e) { /* ignore */ }
    });

    renderStepper(null, false);
    onKindChange();
    refreshHealth();
    updateStartState();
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
