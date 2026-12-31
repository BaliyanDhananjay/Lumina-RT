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
    btn.textContent = demo.available ? 'Load Demo · ' + demo.frames + ' frames' : 'Load Demo (not available)';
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
    $('file-chip').hidden = false;
    $('file-kind').textContent = kind === 'blend' ? 'blend' : 'exr zip';
    $('file-name').textContent = file.name;
    $('file-name').title = file.name;
    $('file-size').textContent = fmtBytes(file.size);
    $('dropzone').classList.add('has-file');
    $('mode-blend').classList.toggle('is-active', kind === 'blend');
    $('mode-zip').classList.toggle('is-active', kind === 'zip');
    onKindChange();
    updateStartState();
    $('file-chip').hidden = !startBlocker(collectSettings());           // a job that starts by itself needs no chip (it would push the page about for a moment)
    return true;
  }

  function clearFile() {
    S.file = null;
    S.kind = null;
    $('file-input').value = '';
    $('file-chip').hidden = true;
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
    btn.title = busy && demo.available ? 'Wait for the running job, or cancel it, to open the demo.' : '';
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
      if (S.file) { $('file-chip').hidden = false; }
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
    if (S.file) { $('file-chip').hidden = false; }
    renderUploadFailed();
    showView('landing');
    portalReject(message);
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
    $('job-meta').textContent = 'uploading';
    hudRender(null, { frac: frac, loaded: loaded, total: total, speed: speed });
    holoApply(null, { frac: frac });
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
    st.className = 'pill pill-state is-' + job.state;
    renderStepper(job, false);
    renderProgress(job);
    $('btn-cancel').textContent = 'Cancel job';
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
    const maxH = Math.max(260, window.innerHeight - 330);     // leave room for the header, the job bar, the transport and the timeline: the whole studio fits one screen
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
  // #bg-canvas (particles), #fx-canvas (burst, sweep) and the two holograms share ONE requestAnimationFrame loop: about 60 fps while idle, about 30 while a GPU job runs, nothing at all
  // while the tab is hidden. FX: Minimal (the header toggle, remembered in localStorage; prefers-reduced-motion starts there) cuts particles, motion and blur. Every listener of these
  // layers is registered with FXC.ac.signal, so destroyFx() removes them all. None of it draws on the GPU beyond a 2D canvas: no WebGL, no video memory to speak of.
  const FXC = { mode: 'on', busy: null, raf: 0, last: 0, frames: 0, t0: 0, layers: [], ac: new AbortController(), reduce: null, ready: false };
  let BG = null;       // the particle backdrop
  let OVL = null;      // the overlay: drop burst and demo sweep
  let AMB = null;      // the ambient hologram of the landing view
  let LIVE = null;     // the live hologram of the processing view

  function fxOn() { return FXC.mode === 'on'; }

  function fxTargetFps() {
    if (document.hidden) { return 0; }
    const busy = isBusy();
    if (FXC.busy !== busy) { FXC.busy = busy; document.body.dataset.busy = busy ? '1' : '0'; }       // CSS: no glass blur while a job runs (the GPU is the job's)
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
    $('fx-label').textContent = FXC.mode === 'on' ? 'FX: On' : 'FX: Minimal';
    btn.title = FXC.mode === 'on' ? 'Background and hologram effects: on. Click for minimal (fewer particles, slower motion, no blur).' : 'Effects: minimal. Click to switch them on.';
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
  // 60-110 nodes by viewport area, a slow organic drift with depth, a spring-eased light pool and constellation rays that follow the cursor, a photon ripple on a click on the open
  // backdrop, and a pull towards the drop portal while a file is dragged over the window.
  function createBackdrop(canvas) {
    const ctx = canvas.getContext('2d');
    const B = { w: 0, h: 0, dpr: 1, nodes: [], seed: 7, mode: 'on', px: 0, py: 0, lx: 0, ly: 0, inside: false, ripples: [], pull: null };

    function rnd() { B.seed = (B.seed * 1664525 + 1013904223) >>> 0; return B.seed / 4294967296; }       // a fixed seed: the same constellation on every load

    function want() {
      const n = Math.round(clamp(B.w * B.h / 15000, 60, 110));
      return B.mode === 'on' ? n : Math.max(18, Math.round(n * 0.28));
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
      }
      const n = want();
      while (B.nodes.length < n) {
        B.nodes.push({ x: rnd() * B.w, y: rnd() * B.h, z: 0.3 + rnd() * 0.7, vx: (rnd() - 0.5) * 16, vy: (rnd() - 0.5) * 16, ix: 0, iy: 0, ph: rnd() * 6.2832, glow: 0 });
      }
      if (B.nodes.length > n) { B.nodes.length = n; }
    }

    B.setMode = function (mode) { B.mode = mode; fit(); };
    B.point = function (x, y, inside) { B.px = x; B.py = y; B.inside = inside; if (inside && !B.lx && !B.ly) { B.lx = x; B.ly = y; } };
    B.ripple = function (x, y) { if (B.mode === 'on' && B.ripples.length < 4) { B.ripples.push({ x: x, y: y, age: 0 }); } };
    B.attract = function (x, y) { B.pull = x === null ? null : { x: x, y: y }; };
    B.count = function () { return B.nodes.length; };

    B.frame = function (dt, t) {
      fit();
      const on = B.mode === 'on';
      const w = B.w;
      const h = B.h;
      const nodes = B.nodes;
      const n = nodes.length;
      ctx.globalCompositeOperation = 'source-over';
      ctx.clearRect(0, 0, w, h);
      ctx.globalCompositeOperation = 'lighter';
      const pointer = on && B.inside;
      if (pointer) {                                            // the light pool follows the cursor with a spring ease
        const k = 1 - Math.exp(-dt * 7);
        B.lx += (B.px - B.lx) * k;
        B.ly += (B.py - B.ly) * k;
        const g = ctx.createRadialGradient(B.lx, B.ly, 0, B.lx, B.ly, 300);
        g.addColorStop(0, 'rgba(56,189,248,0.13)');
        g.addColorStop(0.45, 'rgba(129,140,248,0.055)');
        g.addColorStop(1, 'rgba(129,140,248,0)');
        ctx.globalAlpha = 1;
        ctx.fillStyle = g;
        ctx.fillRect(B.lx - 300, B.ly - 300, 600, 600);
      }
      for (let r = B.ripples.length - 1; r >= 0; r -= 1) {
        B.ripples[r].age += dt;
        if (B.ripples[r].age > 1.5) { B.ripples.splice(r, 1); }
      }
      ctx.lineWidth = 1.4;                                      // the wave itself, faint: a ring of light that fades as it spreads
      ctx.strokeStyle = '#38bdf8';
      for (let r = 0; r < B.ripples.length; r += 1) {
        const rp = B.ripples[r];
        ctx.globalAlpha = 0.22 * (1 - rp.age / 1.5);
        ctx.beginPath();
        ctx.arc(rp.x, rp.y, rp.age * 560, 0, 6.2832);
        ctx.stroke();
      }
      const damp = Math.exp(-dt * 1.9);
      const wob = on ? 1 : 0.35;
      for (let i = 0; i < n; i += 1) {
        const p = nodes[i];
        p.x += (p.vx + Math.sin(t * 0.21 + p.ph) * 5 * p.z) * dt * wob + p.ix * dt;
        p.y += (p.vy + Math.cos(t * 0.17 + p.ph * 1.3) * 5 * p.z) * dt * wob + p.iy * dt;
        p.ix *= damp;
        p.iy *= damp;
        p.glow *= Math.exp(-dt * 3);
        if (on) {
          if (pointer) {                                        // gentle repulsion with a slight swirl
            const dx = p.x - B.lx;
            const dy = p.y - B.ly;
            const d2 = dx * dx + dy * dy;
            if (d2 < 22500 && d2 > 0.01) {
              const d = Math.sqrt(d2);
              const f = (1 - d / 150) * (1 - d / 150) * 520 * dt;
              p.ix += dx / d * f - dy / d * f * 0.25;
              p.iy += dy / d * f + dx / d * f * 0.25;
            }
          }
          if (B.pull) {                                         // a file is over the window: converge on a ring around the portal
            const dx = B.pull.x - p.x;
            const dy = B.pull.y - p.y;
            const d = Math.sqrt(dx * dx + dy * dy) + 0.01;
            if (d < 640) {
              const s = (1 - d / 640) * 520 * dt * (d > 110 ? 1 : -0.6);
              p.ix += dx / d * s;
              p.iy += dy / d * s;
              p.glow = Math.max(p.glow, 0.35 * (1 - d / 640));
            }
          }
          for (let r = 0; r < B.ripples.length; r += 1) {
            const rp = B.ripples[r];
            const dx = p.x - rp.x;
            const dy = p.y - rp.y;
            const d = Math.sqrt(dx * dx + dy * dy) + 0.01;
            const e = Math.abs(d - rp.age * 560);
            if (e < 36) {
              const k = (1 - e / 36) * (1 - rp.age / 1.5);
              p.ix += dx / d * 900 * k * dt;
              p.iy += dy / d * 900 * k * dt;
              p.glow = Math.max(p.glow, k);
            }
          }
        }
        if (p.x < -24) { p.x = w + 24; } else if (p.x > w + 24) { p.x = -24; }
        if (p.y < -24) { p.y = h + 24; } else if (p.y > h + 24) { p.y = -24; }
      }
      if (on) {
        ctx.lineWidth = 0.8;
        for (let i = 0; i < n; i += 1) {                        // constellation rays between nearby nodes (brighter where a ripple crosses them)
          const a = nodes[i];
          for (let j = i + 1; j < n; j += 1) {
            const b = nodes[j];
            const dx = a.x - b.x;
            const dy = a.y - b.y;
            const zz = (a.z + b.z) * 0.5;
            const reach = 150 * (0.55 + 0.45 * zz);
            const d2 = dx * dx + dy * dy;
            if (d2 > reach * reach) { continue; }
            let alpha = Math.pow(1 - Math.sqrt(d2) / reach, 1.3) * 0.4 * (0.45 + 0.55 * zz);
            for (let r = 0; r < B.ripples.length; r += 1) {
              const rp = B.ripples[r];
              const mx = (a.x + b.x) * 0.5 - rp.x;
              const my = (a.y + b.y) * 0.5 - rp.y;
              const e = Math.abs(Math.sqrt(mx * mx + my * my) - rp.age * 560);
              if (e < 46) { alpha += (1 - e / 46) * 0.55 * (1 - rp.age / 1.5); }
            }
            ctx.globalAlpha = Math.min(0.9, alpha);
            ctx.strokeStyle = zz > 0.62 ? '#38bdf8' : '#818cf8';
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }
        }
        if (pointer) {                                          // rays from the cursor to the nodes inside a soft radius
          ctx.lineWidth = 1;
          ctx.strokeStyle = '#38bdf8';
          for (let i = 0; i < n; i += 1) {
            const a = nodes[i];
            const dx = a.x - B.lx;
            const dy = a.y - B.ly;
            const d = Math.sqrt(dx * dx + dy * dy);
            if (d < 190) {
              ctx.globalAlpha = Math.pow(1 - d / 190, 1.3) * 0.55;
              ctx.beginPath();
              ctx.moveTo(B.lx, B.ly);
              ctx.lineTo(a.x, a.y);
              ctx.stroke();
            }
          }
        }
      }
      for (let i = 0; i < n; i += 1) {
        const p = nodes[i];
        ctx.globalAlpha = Math.min(1, 0.2 + p.z * 0.45 + p.glow * 0.5);
        ctx.fillStyle = p.z > 0.62 ? '#38bdf8' : '#818cf8';
        ctx.beginPath();
        ctx.arc(p.x, p.y, 0.7 + p.z * 1.4 + p.glow * 2.2, 0, 6.2832);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    };
    return B;
  }

  // ---------------------------------------------------------------------------------------------------------------- FX: the overlay (#fx-canvas): drop burst and demo sweep
  // The materialisation of a drop: streaks implode into the portal, a flash, an expanding cyan shockwave. The demo gets a fast light sweep. It draws only while an effect is alive.
  function createOverlay(canvas) {
    const ctx = canvas.getContext('2d');
    const O = { w: 0, h: 0, dpr: 1, list: [], dirty: false };

    function fit() {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.25);
      const w = Math.max(1, window.innerWidth);
      const h = Math.max(1, window.innerHeight);
      if (w !== O.w || h !== O.h || dpr !== O.dpr) {
        O.w = w;
        O.h = h;
        O.dpr = dpr;
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
    }

    O.burst = function (cx, cy) {
      const parts = [];
      for (let i = 0; i < 46; i += 1) { parts.push({ a: Math.random() * 6.2832, r: 90 + Math.random() * 170, l: 8 + Math.random() * 14 }); }
      O.list.push({ kind: 'burst', cx: cx, cy: cy, age: 0, parts: parts });
    };
    O.sweep = function () { O.list.push({ kind: 'sweep', age: 0 }); };
    O.busy = function () { return O.list.length > 0; };

    function drawBurst(f) {
      const implode = 0.26;
      const age = f.age;
      if (age < implode + 0.04) {                               // 1. streaks rush into the centre
        const p = Math.min(1, age / implode);
        ctx.lineWidth = 1.6;
        for (let i = 0; i < f.parts.length; i += 1) {
          const q = f.parts[i];
          const rr = q.r * (1 - p * p);
          const tail = rr + q.l * (1 - p);
          ctx.globalAlpha = 0.3 + 0.65 * p;
          ctx.strokeStyle = i % 2 ? '#818cf8' : '#38bdf8';
          ctx.beginPath();
          ctx.moveTo(f.cx + Math.cos(q.a) * rr, f.cy + Math.sin(q.a) * rr);
          ctx.lineTo(f.cx + Math.cos(q.a) * tail, f.cy + Math.sin(q.a) * tail);
          ctx.stroke();
        }
      }
      const flash = Math.exp(-Math.pow((age - implode - 0.02) / 0.07, 2));      // 2. a brief radial flash
      if (flash > 0.02) {
        const g = ctx.createRadialGradient(f.cx, f.cy, 0, f.cx, f.cy, 200);
        g.addColorStop(0, 'rgba(224,247,255,0.95)');
        g.addColorStop(0.3, 'rgba(56,189,248,0.45)');
        g.addColorStop(1, 'rgba(56,189,248,0)');
        ctx.globalAlpha = flash;
        ctx.fillStyle = g;
        ctx.fillRect(f.cx - 200, f.cy - 200, 400, 400);
      }
      if (age > implode - 0.02) {                               // 3. the shockwave rings
        const q = (age - implode) / 0.72;
        for (let k = 0; k < 2; k += 1) {
          const qq = q - k * 0.12;
          if (qq > 0 && qq < 1) {
            ctx.globalAlpha = (1 - qq) * (k ? 0.35 : 0.85);
            ctx.lineWidth = (k ? 1.4 : 3.2) * (1 - qq * 0.6);
            ctx.strokeStyle = k ? '#818cf8' : '#38bdf8';
            ctx.beginPath();
            ctx.arc(f.cx, f.cy, 14 + (1 - Math.pow(1 - qq, 3)) * 460, 0, 6.2832);
            ctx.stroke();
          }
        }
      }
    }

    function drawSweep(f) {
      const p = Math.min(1, f.age / 0.26);
      const x = (1 - Math.pow(1 - p, 3)) * (O.w + 160) - 80;
      const g = ctx.createLinearGradient(x - 90, 0, x + 6, 0);
      g.addColorStop(0, 'rgba(129,140,248,0)');
      g.addColorStop(0.7, 'rgba(56,189,248,0.22)');
      g.addColorStop(1, 'rgba(224,247,255,0.8)');
      ctx.globalAlpha = 1 - Math.max(0, (f.age - 0.2) / 0.12);
      ctx.fillStyle = g;
      ctx.fillRect(x - 90, 0, 96, O.h);
    }

    O.frame = function (dt) {
      if (!O.list.length) {
        if (O.dirty) { fit(); ctx.clearRect(0, 0, O.w, O.h); O.dirty = false; }
        return;
      }
      fit();
      ctx.globalCompositeOperation = 'source-over';
      ctx.clearRect(0, 0, O.w, O.h);
      ctx.globalCompositeOperation = 'lighter';
      O.dirty = true;
      for (let i = O.list.length - 1; i >= 0; i -= 1) {
        const f = O.list[i];
        f.age += dt;
        if (f.kind === 'burst') { drawBurst(f); if (f.age > 1.05) { O.list.splice(i, 1); } }
        else { drawSweep(f); if (f.age > 0.34) { O.list.splice(i, 1); } }
      }
      ctx.globalAlpha = 1;
    };
    return O;
  }

  // ---------------------------------------------------------------------------------------------------------------- FX: the 3D hologram (a 2D canvas, a perspective projection, no WebGL)
  // A procedural scene that echoes what LuminaRT denoises: a room prism, a perspective floor grid, a chamfered pedestal, a floating geodesic sphere, orbital rings and light glyphs.
  // The same geometry serves the ambient preview of the landing view (finished, turning calmly) and the live view of a job, where it is built from the REAL state of the job:
  //   uploading / queued  vertices float around like noisy 1-SPP samples and drift inwards with the uploaded fraction
  //   preparing           they settle towards their places
  //   Blender rendering   they lock on and are joined dot to dot by laser-drawn edges, edge by edge as the rendered frames arrive (frame k / N)
  //   LuminaRT denoising  a vertical scan plane sweeps across the finished wireframe, frame k / N (a back-and-forth sweep while N is not known yet): behind it the jitter calms
  //                       and the edges turn emerald
  //   packaging / done    a completion pulse expands over every vertex and ring
  //   cancelled / failed  everything decelerates, amber or rose
  const HG = (function () {
    const COLOR = { floor: 0, room: 1, pedestal: 2, sphere: 3, ring: 4, glyph: 5, tick: 6 };
    const verts = [];
    const index = {};
    const edges = [];
    let seed = 20271;

    function rnd() { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }

    // flag: 'core' = a dot of the inner cloud (never linked), 'quiet' = an end point of an edge that gets no dot of its own
    function vtx(x, y, z, flag) {
      const key = flag === 'core' ? null : Math.round(x * 500) + ',' + Math.round(y * 500) + ',' + Math.round(z * 500);
      if (key !== null && index[key] !== undefined) { return index[key]; }
      verts.push({ x: x, y: y - 0.85, z: z, ang: rnd() * 6.2832, rad: 1.5 + rnd() * 2.0, hy: (rnd() - 0.35) * 2.8, ph: rnd() * 6.2832, spd: 0.1 + rnd() * 0.22, core: flag === 'core', quiet: flag === 'quiet' });
      if (key !== null) { index[key] = verts.length - 1; }
      return verts.length - 1;
    }

    // sort: the order in which the laser traces the groups (a tick belongs to the room), k: the order inside a group
    function edge(a, b, color, sort, dash, k) { edges.push({ a: a, b: b, g: color, dash: !!dash, sort: sort, k: k === undefined ? edges.length : k, o: 0 }); }

    function icosphere() {
      const t = (1 + Math.sqrt(5)) / 2;
      const base = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]];
      const faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
        [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
      const pts = base.map(function (p) { const l = Math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]); return [p[0] / l, p[1] / l, p[2] / l]; });
      const mid = {};
      function midpoint(a, b) {
        const key = a < b ? a + '_' + b : b + '_' + a;
        if (mid[key] === undefined) {
          const m = [(pts[a][0] + pts[b][0]) / 2, (pts[a][1] + pts[b][1]) / 2, (pts[a][2] + pts[b][2]) / 2];
          const l = Math.sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
          pts.push([m[0] / l, m[1] / l, m[2] / l]);
          mid[key] = pts.length - 1;
        }
        return mid[key];
      }
      const tris = [];
      faces.forEach(function (f) {
        const ab = midpoint(f[0], f[1]);
        const bc = midpoint(f[1], f[2]);
        const ca = midpoint(f[2], f[0]);
        tris.push([f[0], ab, ca], [f[1], bc, ab], [f[2], ca, bc], [ab, bc, ca]);
      });
      const seen = {};
      const links = [];
      tris.forEach(function (tr) {
        for (let k = 0; k < 3; k += 1) {
          const a = tr[k];
          const b = tr[(k + 1) % 3];
          const key = a < b ? a + '_' + b : b + '_' + a;
          if (!seen[key]) { seen[key] = true; links.push([a, b]); }
        }
      });
      return { pts: pts, links: links };
    }

    function ringPoints(radius, tiltX, tiltZ, n) {
      const out = [];
      for (let i = 0; i < n; i += 1) {
        const a = i * 6.2832 / n;
        const x = radius * Math.cos(a);
        const z = radius * Math.sin(a);
        const y1 = -z * Math.sin(tiltX);
        const z1 = z * Math.cos(tiltX);
        out.push([x * Math.cos(tiltZ) - y1 * Math.sin(tiltZ), x * Math.sin(tiltZ) + y1 * Math.cos(tiltZ), z1]);
      }
      return out;
    }

    // 1. the floor grid: x lines and z lines woven together
    const SIDE = 1.2;
    for (let i = 0; i <= 8; i += 1) {
      const u = -SIDE + i * 0.3;
      edge(vtx(u, 0, -SIDE), vtx(u, 0, SIDE), COLOR.floor, 0, false);
      edge(vtx(-SIDE, 0, u), vtx(SIDE, 0, u), COLOR.floor, 0, false);
    }
    // 2. the room prism: the ceiling loop, four dashed vertical ribs, two dashed depth ribs at mid height, and ticks at the eight corners
    const corners = [[-SIDE, -SIDE], [SIDE, -SIDE], [SIDE, SIDE], [-SIDE, SIDE]];
    for (let i = 0; i < 4; i += 1) {
      const a = corners[i];
      const b = corners[(i + 1) % 4];
      edge(vtx(a[0], 1.7, a[1]), vtx(b[0], 1.7, b[1]), COLOR.room, 1, false);
    }
    for (let i = 0; i < 4; i += 1) { edge(vtx(corners[i][0], 0, corners[i][1]), vtx(corners[i][0], 1.7, corners[i][1]), COLOR.room, 1, true); }
    edge(vtx(-SIDE, 0.85, -SIDE), vtx(-SIDE, 0.85, SIDE), COLOR.room, 1, true);
    edge(vtx(SIDE, 0.85, -SIDE), vtx(SIDE, 0.85, SIDE), COLOR.room, 1, true);
    for (let i = 0; i < 4; i += 1) {
      [0, 1.7].forEach(function (cy) {
        const cx = corners[i][0];
        const cz = corners[i][1];
        const c = vtx(cx, cy, cz);
        const down = cy === 0 ? 1 : -1;
        edge(c, vtx(cx - Math.sign(cx) * 0.2, cy, cz, 'quiet'), COLOR.tick, 1, false, 100 + edges.length);
        edge(c, vtx(cx, cy + down * 0.2, cz, 'quiet'), COLOR.tick, 1, false, 100 + edges.length);
        edge(c, vtx(cx, cy, cz - Math.sign(cz) * 0.2, 'quiet'), COLOR.tick, 1, false, 100 + edges.length);
      });
    }
    // 3. the chamfered pedestal: four octagons joined by ribs
    const ringY = [0, 0.07, 0.5, 0.58];
    const ringR = [0.56, 0.5, 0.5, 0.43];
    const octs = [];
    for (let r = 0; r < 4; r += 1) {
      const ids = [];
      for (let k = 0; k < 8; k += 1) {
        const a = (k + 0.5) * Math.PI / 4;
        ids.push(vtx(Math.cos(a) * ringR[r], ringY[r], Math.sin(a) * ringR[r]));
      }
      octs.push(ids);
    }
    for (let r = 0; r < 4; r += 1) { for (let k = 0; k < 8; k += 1) { edge(octs[r][k], octs[r][(k + 1) % 8], COLOR.pedestal, 2); } }
    for (let r = 0; r < 3; r += 1) { for (let k = 0; k < 8; k += 1) { edge(octs[r][k], octs[r + 1][k], COLOR.pedestal, 2); } }
    // 4. the geodesic sphere above the pedestal (traced from the bottom up) and the cloud of dots in its core
    const ico = icosphere();
    const R0 = 0.44;
    const sphere = ico.pts.map(function (p) { return vtx(p[0] * R0, 1.12 + p[1] * R0, p[2] * R0); });
    ico.links.forEach(function (l) { edge(sphere[l[0]], sphere[l[1]], COLOR.sphere, 3, false, Math.min(verts[sphere[l[0]]].y, verts[sphere[l[1]]].y) * 1000 + edges.length * 0.001); });
    for (let i = 0; i < 30; i += 1) {
      const u = rnd() * 2 - 1;
      const a = rnd() * 6.2832;
      const s = Math.sqrt(1 - u * u);
      const rr = 0.24 * Math.pow(rnd(), 0.33);
      vtx(rr * s * Math.cos(a), 1.12 + rr * u, rr * s * Math.sin(a), 'core');
    }
    // 5. the orbital calibration rings (with tick marks on the first) and the light glyphs
    [[0.78, 1.2566, 0, 48, true], [1.0, 0.21, -0.436, 48, false]].forEach(function (cfg) {
      const pts = ringPoints(cfg[0], cfg[1], cfg[2], cfg[3]);
      const ids = pts.map(function (p) { return vtx(p[0], 1.12 + p[1], p[2]); });
      for (let i = 0; i < ids.length; i += 1) { edge(ids[i], ids[(i + 1) % ids.length], COLOR.ring, 4, false); }
      if (cfg[4]) {
        for (let i = 0; i < ids.length; i += 4) {
          const p = pts[i];
          edge(ids[i], vtx(p[0] * 1.09, 1.12 + p[1] * 1.09, p[2] * 1.09, 'quiet'), COLOR.tick, 4, false, 100 + edges.length);
        }
      }
    });
    const panel = [[-0.45, -0.3], [0.45, -0.3], [0.45, 0.3], [-0.45, 0.3]];
    for (let i = 0; i < 4; i += 1) { edge(vtx(panel[i][0], 1.66, panel[i][1]), vtx(panel[(i + 1) % 4][0], 1.66, panel[(i + 1) % 4][1]), COLOR.glyph, 5, false); }
    [[-0.95, 1.3, -0.85], [0.95, 1.3, -0.85]].forEach(function (c) {
      const hub = vtx(c[0], c[1], c[2]);
      [[0.12, 0, 0], [-0.12, 0, 0], [0, 0.12, 0], [0, -0.12, 0], [0, 0, 0.12], [0, 0, -0.12]].forEach(function (d) {
        edge(hub, vtx(c[0] + d[0], c[1] + d[1], c[2] + d[2], 'quiet'), COLOR.glyph, 5, false);
      });
    });
    edges.sort(function (p, q) { return p.sort - q.sort || p.k - q.k; });
    edges.forEach(function (e, i) { e.o = i / edges.length; });
    return { verts: verts, edges: edges };
  }());

  const HOLO_RGB = [[56, 189, 248], [150, 215, 255], [129, 140, 248], [118, 178, 255], [56, 189, 248], [255, 232, 170], [226, 244, 255]];     // floor, room, pedestal, sphere, ring, glyph, tick
  const HOLO_ALPHA = [0.3, 0.5, 0.8, 0.9, 0.62, 0.95, 0.9];
  const RGB_EMERALD = [52, 211, 153];
  const RGB_AMBER = [251, 191, 36];
  const RGB_ROSE = [251, 113, 133];

  function mixRgb(a, b, k) { return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k]; }
  function rgbCss(c) { return 'rgb(' + Math.round(c[0]) + ',' + Math.round(c[1]) + ',' + Math.round(c[2]) + ')'; }

  function createHolo(canvas, ambient) {
    const ctx = canvas.getContext('2d');
    const V = HG.verts;
    const E = HG.edges;
    const nV = V.length;
    const nE = E.length;
    const H = {
      ambient: ambient, mode: 'on', w: 0, h: 0, dpr: 1, t: 0, stamp: 0, phase: 'idle', scanMode: 'none', pulseDone: null,
      yaw: 0.55, offYaw: 0, velYaw: 0, offPitch: 0, velPitch: 0, spin: 0, dragging: false, lastX: 0, tx: 0, ty: 0, inside: false,
      cur: { gather: 1, lock: 1, build: 1, scan: 0, jit: 0.08, amber: 0, rose: 0, motion: 1, pulse: -1 },
      tgt: { gather: 1, lock: 1, build: 1, scan: 0, jit: 0.08, amber: 0, rose: 0, motion: 1 }
    };
    const sx = new Float32Array(nV);
    const sy = new Float32Array(nV);
    const sz = new Float32Array(nV);
    const wx = new Float32Array(nV);
    const wy = new Float32Array(nV);
    const wz = new Float32Array(nV);
    const clean = new Float32Array(nV);
    const prog = new Float32Array(nE);
    const buckets = [];
    for (let i = 0; i < 7 * 2 * 2 * 4; i += 1) { buckets.push([]); }
    const nodeOrder = [];
    for (let i = 0; i < nV; i += 1) { nodeOrder.push(i); }

    function fit() {
      const cap = ambient || H.mode !== 'on' || isBusy() ? 1.5 : 2;
      const dpr = Math.min(window.devicePixelRatio || 1, cap);
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w !== H.w || h !== H.h || dpr !== H.dpr) {
        H.w = w;
        H.h = h;
        H.dpr = dpr;
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(H.dpr, 0, 0, H.dpr, 0, 0);
    }

    H.setMode = function (mode) { H.mode = mode; };

    H.setState = function (s) {
      const t = H.tgt;
      ['gather', 'lock', 'build', 'jit', 'motion', 'scan'].forEach(function (key) { if (s[key] !== undefined) { t[key] = s[key]; } });
      if (s.tint !== undefined) { t.amber = s.tint === 1 ? 1 : 0; t.rose = s.tint === 2 ? 1 : 0; }
      if (s.scanMode !== undefined) { H.scanMode = s.scanMode; }
      if (s.phase !== undefined) { H.phase = s.phase; canvas.dataset.phase = s.phase; }
    };

    H.restart = function () {                                   // a new job: everything floats loose again
      const c = H.cur;
      c.gather = 0; c.lock = 0; c.build = 0; c.scan = 0; c.jit = 1; c.amber = 0; c.rose = 0; c.motion = 1; c.pulse = -1;
      clean.fill(0);
      H.pulseDone = null;
      H.scanMode = 'none';
      H.setState({ phase: 'scatter', gather: 0, lock: 0, build: 0, scan: 0, jit: 1, tint: 0, motion: 1 });
    };

    H.pulse = function (done) { H.cur.pulse = 0; H.pulseDone = done || null; };
    H.pulsing = function () { return H.cur.pulse >= 0; };

    H.bind = function () {
      const opt = { signal: FXC.ac.signal };
      canvas.addEventListener('pointerenter', function () { H.inside = true; }, opt);
      canvas.addEventListener('pointerleave', function () { H.inside = false; }, opt);
      canvas.addEventListener('pointermove', function (ev) {
        const r = canvas.getBoundingClientRect();
        H.tx = clamp((ev.clientX - r.left) / Math.max(1, r.width) * 2 - 1, -1, 1);
        H.ty = clamp((ev.clientY - r.top) / Math.max(1, r.height) * 2 - 1, -1, 1);
        if (H.dragging) {                                       // click-drag spins the scene, and it keeps turning for a moment
          const dx = ev.clientX - H.lastX;
          H.lastX = ev.clientX;
          H.yaw += dx * 0.009;
          H.spin = clamp(dx * 0.6, -5, 5);
        }
      }, opt);
      canvas.addEventListener('pointerdown', function (ev) {
        H.dragging = true;
        H.lastX = ev.clientX;
        canvas.setPointerCapture(ev.pointerId);
        canvas.classList.add('is-dragging');
      }, opt);
      ['pointerup', 'pointercancel'].forEach(function (type) {
        canvas.addEventListener(type, function () { H.dragging = false; canvas.classList.remove('is-dragging'); }, opt);
      });
    };

    H.frame = function (dt) {
      if (!canvas.clientWidth || !canvas.clientHeight) { return; }          // not on screen (an ancestor is display: none)
      fit();
      const cur = H.cur;
      const tgt = H.tgt;
      const on = H.mode === 'on';
      H.t += dt;
      const T = H.t;
      const ease = function (rate) { return 1 - Math.exp(-dt * rate); };
      cur.gather += (tgt.gather - cur.gather) * ease(2.2);
      cur.lock += (tgt.lock - cur.lock) * ease(2.0);
      cur.build += (tgt.build - cur.build) * ease(2.6);
      cur.jit += (tgt.jit - cur.jit) * ease(3.0);
      cur.amber += (tgt.amber - cur.amber) * ease(3.0);
      cur.rose += (tgt.rose - cur.rose) * ease(3.0);
      cur.motion += (tgt.motion - cur.motion) * ease(2.2);
      let scanVal = 0;
      if (H.scanMode === 'sweep') { scanVal = 0.5 - 0.5 * Math.cos(T * 1.25); cur.scan = scanVal; }      // N is not known: a smooth back-and-forth sweep
      else if (H.scanMode === 'value') { cur.scan += (tgt.scan - cur.scan) * ease(4.5); scanVal = cur.scan; }

      // the camera: a calm turn, a spring-damped tilt that follows the cursor, a drag spin
      const turn = (ambient ? 0.12 : 0.19) * cur.motion * (on ? 1 : 0.35);
      H.yaw += (turn + H.spin) * dt;
      H.spin *= Math.exp(-dt * 2.2);
      const aimYaw = H.inside && on ? H.tx * 0.55 : 0;
      const aimPitch = H.inside && on ? -H.ty * 0.24 : 0;
      H.velYaw += (aimYaw - H.offYaw) * 46 * dt;
      H.velYaw *= Math.exp(-dt * 8);
      H.offYaw += H.velYaw * dt;
      H.velPitch += (aimPitch - H.offPitch) * 46 * dt;
      H.velPitch *= Math.exp(-dt * 8);
      H.offPitch += H.velPitch * dt;
      const yaw = H.yaw + H.offYaw;
      const pitch = 0.32 + H.offPitch;
      if (T - H.stamp > 0.4) { H.stamp = T; canvas.dataset.tilt = H.offYaw.toFixed(2) + ' ' + H.offPitch.toFixed(2) + ' ' + H.spin.toFixed(2); }      // read by the browser checks
      const cyw = Math.cos(yaw);
      const syw = Math.sin(yaw);
      const cp = Math.cos(pitch);
      const sp = Math.sin(pitch);
      const w = H.w;
      const h = H.h;
      const D = 6.2;
      const F = 0.27 * Math.min(w, h * 1.15) * D / 1.25;
      const cx = w * 0.5;
      const cy = h * 0.52;

      // every vertex: its orbit, its loose place, its exact place, the jitter; then the perspective projection
      let x0 = 1e9;
      let x1 = -1e9;
      let y0 = 1e9;
      let y1 = -1e9;
      let zmin = 1e9;
      let zmax = -1e9;
      for (let i = 0; i < nV; i += 1) {
        const v = V[i];
        const a = v.ang + T * v.spd * cur.motion;
        const ox = Math.cos(a) * v.rad;
        const oz = Math.sin(a) * v.rad;
        const oy = v.hy + Math.sin(T * 0.4 + v.ph) * 0.12;
        const bx = ox + (v.x + (ox - v.x) * 0.32 - ox) * cur.gather;
        const by = oy + (v.y + (oy - v.y) * 0.32 - oy) * cur.gather;
        const bz = oz + (v.z + (oz - v.z) * 0.32 - oz) * cur.gather;
        const amp = cur.jit * 0.09 * (1 - 0.85 * clean[i]);
        const px = bx + (v.x - bx) * cur.lock + Math.sin(T * 2.3 + v.ph * 3.1) * amp;
        const py = by + (v.y - by) * cur.lock + Math.sin(T * 1.9 + v.ph * 5.3) * amp;
        const pz = bz + (v.z - bz) * cur.lock + Math.cos(T * 2.7 + v.ph * 2.1) * amp;
        wx[i] = px;
        wy[i] = py;
        wz[i] = pz;
        const rx = cyw * px + syw * pz;
        const rz = -syw * px + cyw * pz;
        const ry = cp * py - sp * rz;
        const zc = sp * py + cp * rz + D;
        const s = F / zc;
        sx[i] = cx + rx * s;
        sy[i] = cy - ry * s;
        sz[i] = zc;
        if (!v.core) {
          if (sx[i] < x0) { x0 = sx[i]; }
          if (sx[i] > x1) { x1 = sx[i]; }
          if (sy[i] < y0) { y0 = sy[i]; }
          if (sy[i] > y1) { y1 = sy[i]; }
        }
        if (zc < zmin) { zmin = zc; }
        if (zc > zmax) { zmax = zc; }
      }
      const zspan = Math.max(0.001, zmax - zmin);
      const scanning = H.scanMode === 'sweep' || H.scanMode === 'value';
      const allClean = H.scanMode === 'done';                                    // the scan is over: no plane, everything calm and emerald
      const scanX = x0 - 16 + (x1 - x0 + 32) * scanVal;
      for (let i = 0; i < nV; i += 1) {                         // what the plane has passed is calm and emerald
        const behind = allClean || (scanning && sx[i] < scanX) ? 1 : 0;
        clean[i] += (behind - clean[i]) * ease(behind ? 6 : 3);
      }

      // the backdrop glow
      ctx.globalCompositeOperation = 'source-over';
      ctx.clearRect(0, 0, w, h);
      const glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, Math.min(w, h) * 0.62);
      glow.addColorStop(0, 'rgba(56,189,248,0.10)');
      glow.addColorStop(0.55, 'rgba(129,140,248,0.04)');
      glow.addColorStop(1, 'rgba(129,140,248,0)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);
      ctx.globalCompositeOperation = 'lighter';
      ctx.lineCap = 'round';

      // edges: the laser has drawn those whose turn has come, the one in hand only part of the way
      const seg = 0.05;
      const gate = clamp((cur.lock - 0.6) / 0.35, 0, 1);                      // edges join vertices that have found their places
      const front = cur.build * gate * (1 + seg);
      for (let i = 0; i < buckets.length; i += 1) { buckets[i].length = 0; }
      const sparks = [];
      prog.fill(0);
      for (let i = 0; i < nE; i += 1) {
        const e = E[i];
        const p = clamp((front - e.o) / seg, 0, 1);
        prog[i] = p;
        if (p <= 0) { break; }                                  // sorted by turn: nothing later has started
        if (p < 1) { sparks.push(i); if (sparks.length > 3) { sparks.shift(); } }
        const near = 1 - ((sz[e.a] + sz[e.b]) * 0.5 - zmin) / zspan;
        const cleaned = (clean[e.a] + clean[e.b]) * 0.5 > 0.5 ? 1 : 0;
        buckets[((e.g * 2 + (e.dash ? 1 : 0)) * 2 + cleaned) * 4 + Math.min(3, Math.floor(near * 4))].push(i);
      }
      const dim = 1 - 0.4 * (cur.amber + cur.rose);
      const lockGain = 0.45 + 0.55 * cur.lock;
      for (let bi = 0; bi < buckets.length; bi += 1) {
        const list = buckets[bi];
        if (!list.length) { continue; }
        const d = bi % 4;
        const cleaned = Math.floor(bi / 4) % 2;
        const dash = Math.floor(bi / 8) % 2;
        const g = Math.floor(bi / 16);
        let rgb = HOLO_RGB[g];
        if (cleaned) { rgb = mixRgb(rgb, RGB_EMERALD, 0.72); }
        if (cur.amber > 0.01) { rgb = mixRgb(rgb, RGB_AMBER, cur.amber); }
        if (cur.rose > 0.01) { rgb = mixRgb(rgb, RGB_ROSE, cur.rose); }
        const alpha = HOLO_ALPHA[g] * (0.32 + 0.68 * (d + 0.5) / 4) * lockGain * dim;
        ctx.setLineDash(dash ? [5, 6] : []);
        ctx.strokeStyle = rgbCss(rgb);
        ctx.beginPath();
        for (let k = 0; k < list.length; k += 1) {
          const e = E[list[k]];
          const p = prog[list[k]];
          ctx.moveTo(sx[e.a], sy[e.a]);
          ctx.lineTo(sx[e.a] + (sx[e.b] - sx[e.a]) * p, sy[e.a] + (sy[e.b] - sy[e.a]) * p);
        }
        ctx.lineWidth = 1.15;
        ctx.globalAlpha = Math.min(1, alpha);
        ctx.stroke();
        if (on) {
          ctx.lineWidth = 3.6;
          ctx.globalAlpha = Math.min(1, alpha) * 0.16;
          ctx.stroke();
        }
      }
      ctx.setLineDash([]);

      // nodes, far to near
      nodeOrder.sort(function (p, q) { return sz[q] - sz[p]; });
      const loose = 1 - cur.lock;
      const colNormal = rgbCss(mixRgb(mixRgb([56, 189, 248], RGB_AMBER, cur.amber), RGB_ROSE, cur.rose));
      const colPale = rgbCss(mixRgb(mixRgb([196, 226, 255], RGB_AMBER, cur.amber), RGB_ROSE, cur.rose));
      const colClean = rgbCss(mixRgb(mixRgb([110, 231, 183], RGB_AMBER, cur.amber), RGB_ROSE, cur.rose));
      const pulsing = cur.pulse >= 0;
      const wave = cur.pulse * 3.4;
      for (let n = 0; n < nV; n += 1) {
        const i = nodeOrder[n];
        const v = V[i];
        if (v.quiet) { continue; }
        const near = 1 - (sz[i] - zmin) / zspan;
        let size = (v.core ? 1.2 : 1.7) + 1.4 * loose + near * 0.9;
        let alpha = ((v.core ? 0.32 : 0.55) + 0.4 * near) * dim;
        let col = v.core ? colPale : (clean[i] > 0.5 ? colClean : (loose > 0.35 ? colPale : colNormal));
        if (pulsing) {
          const dist = Math.sqrt(wx[i] * wx[i] + wy[i] * wy[i] + wz[i] * wz[i]);
          const b = Math.exp(-Math.pow((dist - wave) / 0.42, 2));
          if (b > 0.05) { alpha = Math.min(1, alpha + b); size += b * 2.6; col = 'rgb(209,250,229)'; }
        }
        ctx.globalAlpha = Math.min(1, alpha);
        ctx.fillStyle = col;
        ctx.fillRect(sx[i] - size * 0.5, sy[i] - size * 0.5, size, size);
      }

      // the laser tips
      for (let k = 0; k < sparks.length && cur.amber + cur.rose < 0.5; k += 1) {      // a cancelled or failed job draws no more
        const e = E[sparks[k]];
        const p = prog[sparks[k]];
        const tx = sx[e.a] + (sx[e.b] - sx[e.a]) * p;
        const ty = sy[e.a] + (sy[e.b] - sy[e.a]) * p;
        const g = ctx.createRadialGradient(tx, ty, 0, tx, ty, 11);
        g.addColorStop(0, 'rgba(236,250,255,0.95)');
        g.addColorStop(0.35, 'rgba(56,189,248,0.5)');
        g.addColorStop(1, 'rgba(56,189,248,0)');
        ctx.globalAlpha = 1;
        ctx.fillStyle = g;
        ctx.fillRect(tx - 11, ty - 11, 22, 22);
      }

      // the scan plane: a trail behind it, the bright cyan-to-emerald line, a bloom
      if (scanning && x1 > x0) {
        const top = y0 - 22;
        const bottom = y1 + 22;
        const trail = ctx.createLinearGradient(scanX - 150, 0, scanX, 0);
        trail.addColorStop(0, 'rgba(52,211,153,0)');
        trail.addColorStop(1, 'rgba(52,211,153,0.16)');
        ctx.globalAlpha = 1;
        ctx.fillStyle = trail;
        ctx.fillRect(scanX - 150, top, 150, bottom - top);
        const line = ctx.createLinearGradient(0, top, 0, bottom);
        line.addColorStop(0, 'rgba(56,189,248,0)');
        line.addColorStop(0.18, 'rgba(56,189,248,0.95)');
        line.addColorStop(0.82, 'rgba(52,211,153,0.95)');
        line.addColorStop(1, 'rgba(52,211,153,0)');
        ctx.fillStyle = line;
        ctx.fillRect(scanX - 1.2, top, 2.4, bottom - top);
        ctx.globalAlpha = 0.2;
        ctx.fillRect(scanX - 5, top, 10, bottom - top);
      }

      // the completion pulse: a ring on the floor and a wave through the edges
      if (pulsing) {
        const u = cur.pulse;
        ctx.strokeStyle = 'rgb(167,243,208)';
        ctx.lineWidth = 2;
        ctx.globalAlpha = Math.max(0, 1 - u) * 0.9;
        ctx.beginPath();
        for (let k = 0; k <= 64; k += 1) {
          const a = k * 6.2832 / 64;
          const px = Math.cos(a) * wave * 0.72;
          const pz = Math.sin(a) * wave * 0.72;
          const py = -0.85;
          const rx = cyw * px + syw * pz;
          const rz = -syw * px + cyw * pz;
          const zc = sp * py + cp * rz + D;
          const s = F / zc;
          if (k === 0) { ctx.moveTo(cx + rx * s, cy - (cp * py - sp * rz) * s); } else { ctx.lineTo(cx + rx * s, cy - (cp * py - sp * rz) * s); }
        }
        ctx.stroke();
        ctx.lineWidth = 1.8;
        for (let i = 0; i < nE; i += 1) {
          const e = E[i];
          if (prog[i] < 0.99) { continue; }
          const mx = (wx[e.a] + wx[e.b]) * 0.5;
          const my = (wy[e.a] + wy[e.b]) * 0.5;
          const mz = (wz[e.a] + wz[e.b]) * 0.5;
          const b = Math.exp(-Math.pow((Math.sqrt(mx * mx + my * my + mz * mz) - wave) / 0.42, 2));
          if (b < 0.12) { continue; }
          ctx.globalAlpha = Math.min(1, b * 0.9);
          ctx.beginPath();
          ctx.moveTo(sx[e.a], sy[e.a]);
          ctx.lineTo(sx[e.b], sy[e.b]);
          ctx.stroke();
        }
        cur.pulse += dt / 0.95;
        if (cur.pulse > 1.12) {
          cur.pulse = -1;
          const done = H.pulseDone;
          H.pulseDone = null;
          if (done) { done(); }
        }
      }
      ctx.globalAlpha = 1;
    };
    return H;
  }

  // ---------------------------------------------------------------------------------------------------------------- views: landing, processing, results
  // One of three views is shown, chosen from the REAL state of the page: no job = landing (the portal, the settings, an ambient hologram); an upload, or a queued / running / failed /
  // cancelled job = processing (the live hologram and the telemetry); a finished job or the demo = results (the wipe studio). The outgoing view fades out as the incoming one fades in.
  const VIEW_ID = { landing: 'view-landing', processing: 'view-processing', results: 'view-results' };
  const VW = { current: 'landing', timer: 0, delay: 0, rejectTimer: 0, toastTimer: 0, finishTimer: 0 };
  const HUD = { ref: null, acc: 0, total: 0 };
  const EXPLAIN = {
    uploading: 'Sending the file to the local server. Nothing leaves this machine.',
    queued: 'One GPU job runs at a time: this one starts when the running job ends.',
    preparing: 'Unpacking and checking the input, then loading what the next stage needs.',
    rendering: 'Blender renders the 1-SPP passes: noisy colour, albedo, normals, depth and motion vectors.',
    denoising: 'The recurrent network denoises frame by frame and reuses the previous result through the motion vectors.',
    packaging: 'Writing the EXRs, the PNGs, the compare frames and report.json.'
  };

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
    }, 340);
    $('jobbar').hidden = name === 'landing';
    $('log-drawer').hidden = name === 'landing';
    document.body.classList.toggle('has-log', name !== 'landing');
    if (o.sweep && fxOn() && OVL) { OVL.sweep(); }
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

  // a refused file: the portal shakes and glows rose, and the reason is written out (never a stuck drop state)
  function portalReject(message) {
    const zone = $('dropzone');
    zone.classList.remove('is-rejected');
    void zone.offsetWidth;                                      // restarts the animation when it is hit twice in a row
    zone.classList.add('is-rejected');
    if (VW.rejectTimer) { clearTimeout(VW.rejectTimer); }
    VW.rejectTimer = setTimeout(function () { VW.rejectTimer = 0; zone.classList.remove('is-rejected'); }, 900);
    if (message) { showError(message); }
  }

  // the drop (or the press of Denoise): streaks implode into the portal and a shockwave leaves it; the demo gets a fast sweep instead
  function materialize(kind) {
    if (!fxOn() || !OVL) { return; }
    if (kind === 'sweep') { OVL.sweep(); return; }
    const r = $('dropzone').getBoundingClientRect();
    if (r.width) { OVL.burst(r.left + r.width / 2, r.top + r.height / 2); }
  }

  function toggleLog(force) {
    const drawer = $('log-drawer');
    const open = force === undefined ? drawer.dataset.open !== '1' : !!force;
    drawer.dataset.open = open ? '1' : '0';
    document.body.classList.toggle('log-open', open);
    $('log-toggle').setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) { const box = $('log'); box.scrollTop = box.scrollHeight; }
  }

  function dragHasFiles(ev) {
    const types = ev.dataTransfer && ev.dataTransfer.types;
    return !!types && Array.prototype.indexOf.call(types, 'Files') >= 0;
  }

  // a file is over the window: the portal lights up and the background particles converge on it
  function setDragging(on) {
    document.body.classList.toggle('is-dragging', on);
    if (!BG) { return; }
    if (!on) { BG.attract(null, null); return; }
    const r = $('dropzone').getBoundingClientRect();
    if (VW.current === 'landing' && r.width) { BG.attract(r.left + r.width / 2, r.top + r.height / 2); }
    else { BG.attract(window.innerWidth / 2, window.innerHeight / 2); }
  }

  // ---------------------------------------------------------------------------------------------------------------- telemetry (the HUD next to the hologram)
  function jobMeta(job) {
    if (!job) { return ''; }
    if (job.kind === 'demo') { return 'demo output'; }
    const s = job.settings || {};
    const bits = [job.kind === 'zip' ? 'exr zip' : 'blend'];
    if (s.resolution) { bits.push(s.resolution === 'auto' ? 'auto size' : s.resolution); }
    if (job.kind === 'blend' && s.spp) { bits.push(s.spp + ' SPP'); }
    return bits.join(' · ');
  }

  // the ring, the stage and the counters read the same job fields as the progress bar: nothing here is a timer that runs on its own
  function hudRender(job, up) {
    const ring = $('hud-ring');
    const fg = $('hud-ring-fg');
    let frac = null;
    let sub = '';
    let stage = '';
    let frame = '- / -';
    let eta = '-';
    let tone = 'ok';
    HUD.ref = null;
    if (up) {
      frac = up.frac;
      sub = 'uploading';
      stage = 'Uploading';
      frame = fmtBytes(up.loaded) + ' / ' + fmtBytes(up.total);
      if (up.speed && up.frac !== null && up.frac < 1) { eta = fmtDuration((up.total - up.loaded) / up.speed); }
      HUD.ref = { perf: S.upload ? S.upload.t0 : performance.now() };
    } else if (job) {
      const p = job.progress || {};
      const total = p.total || 0;
      if (job.state === 'queued') {
        sub = 'queued';
        stage = 'Queued';
        frame = 'position ' + (job.queue_position || 1);
        HUD.ref = { epoch: job.created_at };
      } else if (job.state === 'running') {
        stage = STAGE_LABEL[job.stage] || job.stage;
        sub = job.stage;
        if (total) { frame = (p.frame || 0) + ' / ' + total; HUD.total = total; }
        if (total && typeof p.fraction === 'number') { frac = clamp(p.fraction, 0, 1); }
        if (typeof p.eta_seconds === 'number' && p.frame > 0) { eta = fmtDuration(p.eta_seconds); }
        HUD.ref = { epoch: job.started_at || job.created_at };
      } else {
        stage = STAGE_LABEL[job.state] || job.state;
        sub = job.state;
        const all = (job.report && job.report.frames) || total || HUD.total;      // the server forgets the total when the last stage starts: the report and the page remember it
        frame = (job.state === 'done' ? all : (p.frame || 0)) + ' / ' + (all || '-');
        if (job.state === 'done') { frac = 1; tone = 'done'; eta = '0s'; }
        else if (job.state === 'failed') { frac = 1; tone = 'bad'; }
        else { frac = 0; tone = 'warn'; }
        HUD.ref = { fixed: job.started_at && job.finished_at ? job.finished_at - job.started_at : null };
      }
    }
    ring.dataset.tone = tone;
    ring.classList.toggle('is-indeterminate', frac === null);
    fg.style.strokeDashoffset = frac === null ? '' : String(326.7 * (1 - frac));
    $('hud-percent').textContent = job && job.state === 'failed' ? '!' : (job && job.state === 'cancelled' ? '—' : (frac === null ? '…' : Math.round(frac * 100) + '%'));
    $('hud-ring-sub').textContent = sub;
    $('hud-stage').textContent = stage;
    $('hud-frame').textContent = frame;
    $('hud-eta').textContent = eta;
    const why = up ? EXPLAIN.uploading : (job ? (job.state === 'queued' ? EXPLAIN.queued : (job.state === 'running' ? EXPLAIN[job.stage] || '' : '')) : '');
    $('hud-explain').textContent = why;
    $('hud-explain').hidden = !why;
    hudTick();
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

  // what the hologram does, from the real state: the upload fraction, the stage, the frame k / N of the stage
  function holoApply(job, up) {
    if (!LIVE) { return; }
    if (up) {
      LIVE.setState({ phase: 'scatter', gather: up.frac === null ? 0.15 : clamp(up.frac, 0, 1), lock: 0, build: 0, scanMode: 'none', jit: 1, tint: 0, motion: 1 });
      return;
    }
    if (!job || job.kind === 'demo') { return; }
    const p = job.progress || {};
    const frac = p.total && typeof p.fraction === 'number' ? clamp(p.fraction, 0, 1) : null;
    if (job.state === 'queued') {
      LIVE.setState({ phase: 'scatter', gather: 1, lock: 0.05, build: 0, scanMode: 'none', jit: 0.85, tint: 0, motion: 1 });
    } else if (job.state === 'failed') {
      LIVE.setState({ phase: 'fail', jit: 0, tint: 2, motion: 0 });
    } else if (job.state === 'cancelled') {
      LIVE.setState({ phase: 'cancel', jit: 0, tint: 1, motion: 0 });
    } else if (job.state === 'done') {
      LIVE.setState({ phase: 'done', gather: 1, lock: 1, build: 1, scanMode: 'done', jit: 0.03, tint: 0, motion: 1 });
    } else if (job.stage === 'preparing') {
      LIVE.setState({ phase: 'lock', gather: 1, lock: 0.55, build: 0, scanMode: 'none', jit: 0.7, tint: 0, motion: 1 });
    } else if (job.stage === 'rendering') {
      const t = { phase: 'build', gather: 1, lock: 1, scanMode: 'none', jit: 0.5, tint: 0, motion: 1 };
      if (frac !== null) { t.build = frac; }
      LIVE.setState(t);
    } else if (job.stage === 'denoising') {
      const t = { phase: 'scan', gather: 1, lock: 1, build: 1, jit: 0.55, tint: 0, motion: 1 };
      if (frac === null) { t.scanMode = 'sweep'; } else { t.scanMode = 'value'; t.scan = frac; }
      LIVE.setState(t);
    } else if (job.stage === 'packaging') {
      LIVE.setState({ phase: 'finish', gather: 1, lock: 1, build: 1, scanMode: 'done', jit: 0.03, tint: 0, motion: 1 });
    }
  }

  // a job finished well (or the demo was opened): the pulse runs through the hologram, then the studio takes over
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
      }, 2400);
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
    st.className = 'pill pill-state';
    $('progress-text').textContent = '';
    const bar = $('progress-bar');
    bar.classList.remove('is-indeterminate', 'is-failed', 'is-done');
    bar.querySelector('.progress-fill').style.width = '0%';
    renderStepper(null, false);
    clearError();
    clearFile();
    $('log-tail').textContent = '';
    toggleLog(false);
    showView('landing');
    updateStartState();
  }

  function pickFile(accept) {
    const input = $('file-input');
    input.accept = accept;
    input.click();
    input.accept = '.blend,.zip';
  }

  // the effect layers: the backdrop, the overlay, the two holograms, and every global listener they need (all removed by destroyFx)
  function bindFx() {
    const opt = { signal: FXC.ac.signal };
    BG = createBackdrop($('bg-canvas'));
    OVL = createOverlay($('fx-canvas'));
    AMB = createHolo($('holo-ambient'), true);
    LIVE = createHolo($('holo-canvas'), false);
    AMB.bind();
    LIVE.bind();
    const clock = { frame: function (dt) { HUD.acc += dt; if (HUD.acc >= 0.5) { HUD.acc = 0; if (VW.current === 'processing') { hudTick(); } } } };
    FXC.layers.push(BG, OVL, AMB, LIVE, clock);
    window.addEventListener('pointermove', function (ev) { BG.point(ev.clientX, ev.clientY, ev.pointerType !== 'touch'); }, { passive: true, signal: FXC.ac.signal });
    document.documentElement.addEventListener('mouseleave', function () { BG.point(0, 0, false); }, opt);
    window.addEventListener('pointerdown', function (ev) {      // a click on the open backdrop sends a ripple through the constellation
      if (ev.button !== 0 || !ev.target || !ev.target.closest) { return; }
      if (ev.target.closest('.glass, button, a, input, select, textarea, summary, canvas, [role="slider"], .viewer, .timeline, .topbar, .jobbar, .portal')) { return; }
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
    // a file dropped on the portal, or anywhere beside it, is taken; it never makes the browser navigate away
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
