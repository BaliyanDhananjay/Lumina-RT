"""Web UI tests (v3.1): runtime/web_ui.py (stdlib server, single-worker queue, uploads, zips, SSE, downloads), runtime/web_static/* (the page), and the small CLI additions the UI relies
on (denoise_seq --save-noisy-png / compare_panels, the bridge's --sky-history and --save-noisy-png).

Usage (from the project root):  RT\\Scripts\\python.exe tests\\test_ui.py
Nearly everything needs nothing but this repository: a stand-in child process plays the denoiser and the HTTP-layer tests serve a fixture page. Only TestRealPipeline and
TestRealBlenderJobs need CUDA, checkpoints/luminart_512_fp16.onnx and dataset/val/seq_0019 (the second also Blender); they are skipped, with the reason, when those are absent.

Classes:  TestMultipart, TestZipHandling, TestSettings, TestProgressAndText, TestJobsDirAndCommands, TestCliAdditions, TestOutputView   pure functions / classes, no server
          TestServerSecurity     a real server on a free port: host / token / origin guards, upload and zip abuse, frame names, XSS, the demo endpoints, health
          TestQueueAndCancel     stand-in child processes: SSE lifecycle, one job at a time, cancel kills the tree and removes the folder, TTL, orphans
          TestStaticCheckers, TestStaticAssets   the page: CSP-clean HTML, no dangerous JS, every API path and id of the contract (node --check when node exists, else a scanner)
          TestProcessSmoke       runtime/web_ui.py as a process: starts, serves, stops cleanly, refuses bad folders and a busy port
          TestRealPipeline, TestRealBlenderJobs   real EXR zip / .blend jobs through the whole stack (GPU, Blender)
Early-rejected requests in these tests carry no body (the server answers before it reads one); a body that is not read can turn the close of the connection into a reset on Windows.
"""
import contextlib
import glob
import hashlib
import http.client
import io
import json
import os
import queue
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
import warnings
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock

import numpy as np
import OpenEXR
import torch  # the CUDA probe of the real-pipeline classes; denoise_seq.side_by_side imports train (torch) anyway
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for sub in ("data_gen", "src", "runtime", "scripts"):
    sys.path.insert(0, str(ROOT / sub))
import denoise_seq as S  # noqa: E402
import render_and_denoise as R  # noqa: E402
import web_ui as W  # noqa: E402

STATIC = ROOT / "runtime" / "web_static"
CFG = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
SEQ19 = ROOT / CFG["data"]["dataset_dir"] / "val" / "seq_0019"
ONNX512 = ROOT / "checkpoints" / S.PRESETS["512"][2]
HAVE_GPU = torch.cuda.is_available() and ONNX512.is_file() and (SEQ19 / "meta.json").is_file()
NEED_GPU = "needs CUDA, checkpoints/luminart_512_fp16.onnx and dataset/val/seq_0019"
IS_WINDOWS = os.name == "nt"


def find_blender():
    """Like data_gen/generate_dataset.find_blender, but None instead of an exit when there is no Blender."""
    for candidate in (os.environ.get("LUMINART_BLENDER"), shutil.which("blender")):
        if candidate and Path(candidate).exists():
            return candidate
    found = sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe"))
    return found[-1] if found else None


BLENDER = find_blender()
HAVE_BLENDER = HAVE_GPU and BLENDER is not None
NEED_BLENDER = NEED_GPU + " and Blender (LUMINART_BLENDER, PATH or C:\\Program Files\\Blender Foundation)"
ALL_STATES = ("done", "failed", "cancelled")
CONTRACT_IDS = ("dropzone file-input btn-demo btn-start btn-cancel btn-delete stage-stepper progress-bar progress-text log viewer viewer-canvas-noisy viewer-canvas-denoised "
                "wipe-handle timeline btn-play btn-prev btn-next fps-select speed-select loop-toggle zoom-1 zoom-2 zoom-4 frame-label health-panel report-warnings downloads "
                "download-exrs download-pngs download-video download-report download-passes vram-warning autoexec-warning limits-banner setting-resolution setting-frames "
                "setting-spp setting-seed setting-cuts setting-sky setting-spatial setting-keep-passes setting-autoexec job-name job-state error-box server-status").split()
# what the redesigned page adds: the two decorative canvases, the three views, the telemetry strip, the log drawer, the settings drawer, the report / export panels, the limits sheet, the header toggle
FX_IDS = ("bg-canvas holo-canvas fx-toggle fx-label jobbar main-stage view-landing view-processing view-results btn-return btn-new-job log-drawer log-toggle log-tail log-jump toast "
          "hud-stage hud-frame hud-elapsed hud-eta hud-report hud-note mode-blend mode-zip settings-panel settings-toggle settings-body settings-sum run-row stage-wrap "
          "btn-limits btn-limits-close btn-report btn-export btn-log panel-report panel-export report-sum job-meta").split()


# --------------------------------------------------------------------------- #
# helpers: synthetic EXR sequences (copied from test_phase6 so this file stands alone), zips, multipart bodies
# --------------------------------------------------------------------------- #
def write_pass_exr(path, noisy, albedo, normal, depth, vector):
    """A Blender-layout multi-part EXR (parts ViewLayer.Combined, .Depth, .Normal, .Vector, .Diffuse Color, .Glossy Color) from float32 arrays."""
    h, w = depth.shape
    ones = np.ones((h, w), np.float32)
    comps = {"Combined": {"R": noisy[..., 0], "G": noisy[..., 1], "B": noisy[..., 2], "A": ones}, "Depth": {"Z": depth},
             "Normal": {"X": normal[..., 0], "Y": normal[..., 1], "Z": normal[..., 2]},
             "Vector": {"X": vector[..., 0], "Y": vector[..., 1], "Z": vector[..., 2], "W": vector[..., 3]},
             "Diffuse Color": {"R": albedo[..., 0], "G": albedo[..., 1], "B": albedo[..., 2]},
             "Glossy Color": {"R": 0 * ones, "G": 0 * ones, "B": 0 * ones}}
    parts = [OpenEXR.Part({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage},
                          {f"ViewLayer.{part}.{c}": np.ascontiguousarray(a, np.float32) for c, a in chans.items()}, f"ViewLayer.{part}") for part, chans in comps.items()]
    with OpenEXR.File(parts) as f:
        f.write(str(path))


def flat_frame(h=512, w=512, depth=5.0):
    return dict(noisy=np.full((h, w, 3), 0.5, np.float32), albedo=np.full((h, w, 3), 0.5, np.float32),
                normal=np.broadcast_to(np.array([0, 0, 1], np.float32), (h, w, 3)).copy(), depth=np.full((h, w), depth, np.float32), vector=np.zeros((h, w, 4), np.float32))


IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
_ZIPS = {}


def sequence_zip(h=512, w=512, frames=2, prefix="", with_meta=True):
    """The bytes of a zip holding a synthetic frame_XXXX_seedA.exr sequence + meta.json (cached: writing EXRs is the slow part)."""
    key = (h, w, frames, prefix, with_meta)
    if key not in _ZIPS:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            names = []
            for i in range(frames):
                write_pass_exr(Path(d) / f"frame_{i:04d}_seedA.exr", **flat_frame(h, w))
                names.append(f"frame_{i:04d}_seedA.exr")
            if with_meta:
                (Path(d) / "meta.json").write_text(json.dumps({"seq_len": frames, "frames_rendered": frames, "camera_world_to_view": [IDENTITY] * frames}))
                names.append("meta.json")
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
                for name in names:
                    zf.write(Path(d) / name, prefix + name)
            _ZIPS[key] = buf.getvalue()
    return _ZIPS[key]


def zip_of(entries):
    """A zip from [(name or ZipInfo, bytes)]; duplicate names are allowed (the point of some tests)."""
    buf = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        warnings.simplefilter("ignore")
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


def flag_encrypted(zip_bytes, member):
    """The same zip with the 'encrypted' general-purpose flag set on `member` in the central directory (zipfile resets that flag when it writes, so it is patched in afterwards)."""
    data, pos = bytearray(zip_bytes), 0
    while (pos := data.find(b"PK\x01\x02", pos)) >= 0:
        name_len = int.from_bytes(data[pos + 28:pos + 30], "little")
        if bytes(data[pos + 46:pos + 46 + name_len]) == member.encode():
            data[pos + 8] |= 0x01
            return bytes(data)
        pos += 4
    raise AssertionError(f"{member} is not in the central directory")


BOUND = "----LuminaBoundary0123456789"


def multipart(fields, filename, content, *, boundary=BOUND):
    """(body, content type) of a multipart/form-data form: the text fields first (settings before the file, like the page), then the file part."""
    out = bytearray()

    def part(name, value, fname=None):
        head = f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
        if fname is not None:
            head += '; filename="' + fname.replace("\\", "\\\\").replace('"', '\\"') + '"'
        out.extend(head.encode("utf-8") + b"\r\n" + (b"Content-Type: application/octet-stream\r\n" if fname is not None else b"") + b"\r\n")
        out.extend(value if isinstance(value, bytes) else value.encode("utf-8"))
        out.extend(b"\r\n")

    for key, value in fields.items():
        part(key, value)
    if filename is not None:
        part("file", content, filename)
    out.extend(f"--{boundary}--\r\n".encode())
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def png_array(path_or_bytes):
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    return np.asarray(Image.open(src).convert("RGB"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# helpers: the stand-in denoiser, the fake demo output, the server harness
# --------------------------------------------------------------------------- #
STAND_IN = r'''
import json, os, subprocess, sys, time
out, mode, heartbeat = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
print("denoise_seq: 3 frame(s) 512x512 from input -> output | luminart_512_fp16.onnx FP16 on CUDAExecutionProvider | temporal", flush=True)
if mode == "fail":
    print("denoise_seq: error: boom", file=sys.stderr, flush=True)
    sys.exit(3)
if mode == "tree":      # a grandchild that touches a heartbeat file every 0.1 s: it proves that the whole process tree is killed
    subprocess.Popen([sys.executable, "-c", "import sys, time\nwhile True:\n    open(sys.argv[1], 'w').write(repr(time.time()))\n    time.sleep(0.1)", heartbeat],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
pause = {"fast": 0.0, "steady": 0.12, "slow": 60.0, "tree": 60.0}[mode]
for k in range(1, 4):
    print(f"  [ {k}/3] frame {k}: engine 9.0 ms, wall 20 ms", flush=True)
    time.sleep(pause)
from PIL import Image
for label in (1, 2, 3):
    Image.new("RGB", (8, 8), (label * 40, 90, 200)).save(os.path.join(out, f"denoised_{label:04d}.png"))
    Image.new("RGB", (8, 8), (200, label * 40, 90)).save(os.path.join(out, f"noisy_{label:04d}.png"))
    open(os.path.join(out, f"denoised_{label:04d}.exr"), "wb").write(b"fake exr %d" % label)
report = {"tool": "runtime/denoise_seq.py", "status": "ok", "warnings": [], "frames": 3, "frame_numbers": [1, 2, 3], "resolution": {"width": 512, "height": 512},
          "mode": "temporal", "history_resets": [], "stability": {"min_raw_radiance": float("nan"), "max_written_radiance": float("inf")}}
open(os.path.join(out, "report.json"), "w").write(json.dumps(report))
print("done: 3 frame(s) in 0.1 s", flush=True)
'''
FIXTURE_PAGE = {"index.html": '<!doctype html><html><head><meta charset="utf-8"><meta name="luminart-token" content="__LUMINART_TOKEN__">'
                              '<link rel="stylesheet" href="/static/styles.css"></head><body><script src="/static/app.js" defer></script></body></html>',
                "app.js": "// fixture\nconsole.log('fixture');\n", "styles.css": "body { margin: 0; }\n",
                "favicon.svg": '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>'}


def stand_in_factory(script, heartbeat):
    def factory(job, cfg):
        mode = job.name.split(".")[0]
        mode = mode if mode in ("fast", "steady", "slow", "tree", "fail") else "fast"      # the job name picks the behaviour of the stand-in
        return [sys.executable, "-u", str(script), str(job.path("output")), mode, str(heartbeat)]
    return factory


def compare_image(left, right):
    """The compare_XXXX.png layout of denoise_seq.side_by_side without the title text: a bar of max(24, h // 24) rows, the 1-SPP panel on the left, LuminaRT on the right."""
    h, w = left.shape[:2]
    bar = max(24, h // 24)
    canvas = np.full((h + bar, 2 * w, 3), 18, np.uint8)
    canvas[bar:, :w], canvas[bar:, w:] = left, right
    return Image.fromarray(canvas)


def make_demo(d, *, noisy="mixed", gif=True, exr=True, labels=(1, 2, 3), w=32, h=24):
    """A tiny finished output folder. noisy: 'files' = noisy_XXXX.png for every frame, 'compare' = only compare_XXXX.png, 'mixed' = a noisy file for the first frame and compare
    images for the others, 'none' = no 1-SPP images at all. -> {label: (noisy panel, denoised panel)}"""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    panels = {}
    for lab in labels:
        left, right = rng.integers(0, 256, (h, w, 3), dtype=np.uint8), rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        panels[lab] = (left, right)
        Image.fromarray(right).save(d / f"denoised_{lab:04d}.png")
        if exr:
            (d / f"denoised_{lab:04d}.exr").write_bytes(b"EXR%d" % lab + bytes([lab]) * 50)
        if noisy == "files" or (noisy == "mixed" and lab == labels[0]):
            Image.fromarray(left).save(d / f"noisy_{lab:04d}.png")
        if noisy in ("compare", "mixed") and not (noisy == "mixed" and lab == labels[0]):
            compare_image(left, right).save(d / f"compare_{lab:04d}.png")
    report = {"tool": "runtime/denoise_seq.py", "status": "ok", "warnings": [], "frames": len(labels), "frame_numbers": list(labels), "resolution": {"width": w, "height": h},
              "mode": "temporal", "execution_provider": "CUDAExecutionProvider", "precision": "FP16", "history_resets": [{"frame": labels[-1], "reason": "camera_change"}],
              "stability": {"max_written_radiance": 12.5, "min_raw_radiance": -0.25, "ceiling_limited_pixels": 3}, "exposure": {"mode": "auto", "value": 0.4}}
    (d / "report.json").write_text(json.dumps(report))
    if gif:
        frames = [Image.fromarray(panels[lab][1]) for lab in labels]
        frames[0].save(d / "compare.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
    return panels


class Resp:
    def __init__(self, status, headers, body):
        self.status, self.headers, self.body = status, headers, body

    def json(self):
        return json.loads(self.body.decode("utf-8"))

    @property
    def code(self):
        return self.json().get("code")


class UI:
    """A real server on a free port, served from a thread, plus a small http.client wrapper (mutating requests carry the token unless token=False)."""

    def __init__(self, tmp, *, stand_in=False, static=True, **overrides):
        self.tmp = Path(tmp)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.heartbeat = self.tmp / "heartbeat.txt"
        opts = dict(port=0, jobs_dir=self.tmp / "jobs", probe=False)
        if stand_in:
            script = self.tmp / "stand_in.py"
            script.write_text(STAND_IN, encoding="utf-8")
            opts.update(require_graph=False, command_factory=stand_in_factory(script, self.heartbeat))
        opts.update(overrides)
        self.patch = None
        if static:                                                       # the HTTP-layer tests serve a fixture page, whatever runtime/web_static holds
            page = self.tmp / "page"
            page.mkdir()
            for name, text in FIXTURE_PAGE.items():
                (page / name).write_text(text, encoding="utf-8")
            self.patch = mock.patch.object(W, "STATIC_DIR", page)
            self.patch.start()
        self.cfg = W.UIConfig(**opts)
        try:
            with mock.patch.object(W, "default_demo_dir", return_value=None):      # a server without --demo-dir must not find the developer's real demo folder
                self.srv = W.create_server(self.cfg)
        except BaseException:
            if self.patch:
                self.patch.stop()
            raise
        self.thread = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.port = self.srv.server_address[1]

    @property
    def jobs_dir(self):
        return Path(self.cfg.jobs_dir)

    def job_dirs(self):
        return sorted(p.name for p in self.jobs_dir.iterdir()) if self.jobs_dir.is_dir() else []

    def stop(self):
        try:
            self.srv.shutdown()
            self.srv.close_all()
            self.thread.join(10)
        finally:
            if self.patch:
                self.patch.stop()

    def request(self, method, path, body=None, headers=None, *, token=None, host=None, timeout=60):
        h = {"Host": f"127.0.0.1:{self.port}" if host is None else host}
        if method in ("POST", "DELETE") and token is not False:
            h["X-LuminaRT-Token"] = self.cfg.token if token is None else token
        h.update(headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=h)
            r = conn.getresponse()
            data = r.read()
            return Resp(r.status, {k.lower(): v for k, v in r.getheaders()}, data)
        finally:
            conn.close()

    def get_json(self, path, **kw):
        r = self.request("GET", path, **kw)
        return r.status, (r.json() if r.body else None)

    def upload(self, content, filename, settings=None, *, fields=None, **kw):
        form = {}
        if settings is not None:
            form["settings"] = json.dumps(settings)
        form.update(fields or {})
        body, ctype = multipart(form, filename, content)
        return self.request("POST", "/api/jobs", body=body, headers={"Content-Type": ctype}, **kw)

    def submit(self, content, filename, settings=None):
        r = self.upload(content, filename, {} if settings is None else settings)
        assert r.status == 202, (r.status, r.body[:300])
        return r.json()["job_id"]

    def wait_for(self, job_id, *, states=None, stage=None, timeout=40.0):
        end, last = time.time() + timeout, None
        while time.time() < end:
            r = self.request("GET", f"/api/jobs/{job_id}")
            last = r.json() if r.status == 200 else {"http": r.status}
            if (states and last.get("state") in states) or (stage and last.get("stage") == stage):
                return last
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for state {states} / stage {stage}; last: {json.dumps(last)[:400]}")

    def sse(self, job_id, last_id=None, timeout=60.0):
        """The events of /events up to and including 'end' (or the end of the stream) -> [(id, type, data)]."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        headers = {"Host": f"127.0.0.1:{self.port}", "Accept": "text/event-stream"}
        if last_id is not None:
            headers["Last-Event-ID"] = str(last_id)
        events, cur, deadline = [], {}, time.time() + timeout
        try:
            conn.request("GET", f"/api/jobs/{job_id}/events", headers=headers)
            resp = conn.getresponse()
            assert resp.status == 200, resp.status
            assert resp.getheader("Content-Type", "").startswith("text/event-stream"), resp.getheader("Content-Type")
            while time.time() < deadline:
                line = resp.readline()
                if not line:
                    break
                line = line.decode("utf-8").rstrip("\r\n")
                if line == "":
                    if cur:
                        events.append((int(cur["id"]), cur["event"], json.loads(cur["data"])))
                        if cur["event"] == "end":
                            break
                    cur = {}
                elif not line.startswith(":"):
                    key, _, value = line.partition(": ")
                    cur[key] = value
        finally:
            conn.close()
        return events


class UIMixin:
    """A per-test temp folder and make_ui() whose servers are stopped before the folder is removed."""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory(prefix="luminart_ui_test_", ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.tmp, self._n = Path(self._tmp.name), 0

    def make_ui(self, **kw):
        self._n += 1
        ui = UI(self.tmp / f"ui{self._n}", **kw)
        self.addCleanup(ui.stop)
        return ui


# =========================================================================== #
# A) pure functions and classes
# =========================================================================== #
def mp(parts, boundary=BOUND, tail=b"", head=b""):
    """A multipart body from [(name, filename | None, content)] with CRLF framing; `head` before the first boundary (a preamble), `tail` after the closing one (an epilogue)."""
    out = bytearray(head)
    for name, fname, content in parts:
        out += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'.encode()
        out += (f'; filename="{fname}"'.encode() if fname is not None else b"") + b"\r\n\r\n" + content + b"\r\n"
    out += f"--{boundary}--\r\n".encode() + tail
    return bytes(out)


class TestMultipart(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.dest = Path(self._tmp.name)

    def parse(self, body, *, length=None, content_type=f"multipart/form-data; boundary={BOUND}", **kw):
        stream = io.BytesIO(body)
        kw.setdefault("max_file_bytes", 1 << 30)
        return W.parse_multipart(stream, content_type, len(body) if length is None else length, dest=self.dest, **kw), stream

    def error(self, body, status, **kw):
        with self.assertRaises(W.HTTPError) as caught:
            self.parse(body, **kw)
        self.assertEqual(caught.exception.status, status, caught.exception.message)
        return caught.exception

    @staticmethod
    def decoys():
        """Bytes that look like the start of a delimiter without being one (the real delimiter is CRLF + '--' + BOUND)."""
        return [b"\r\n--", b"\r\n----LuminaBoundary012345", b"\r\n----LuminaBoundary012345678", b"--" + BOUND.encode(), b"\r\n\r\n", b"\r\n-", b"\r"]

    def test_a_large_binary_file_with_boundary_like_bytes_inside_arrives_intact_next_to_its_fields(self):
        rng, decoys = random.Random(7), self.decoys()
        data = b"".join(rng.randbytes(rng.randint(1000, 60_000)) + decoys[k % len(decoys)] + b"X" for k in range(60))   # the X after a decoy keeps it from becoming a real delimiter
        data += rng.randbytes(max(0, 3 * (1 << 20) - len(data)))
        self.assertGreaterEqual(len(data), 3 * (1 << 20))
        (fields, files), stream = self.parse(mp([("settings", None, b'{"a": 1}'), ("note", None, "h\u00e9llo".encode()), ("file", "scene one.blend", data)]))
        self.assertEqual(fields, {"settings": '{"a": 1}', "note": "h\u00e9llo"})
        up = files["file"]
        self.assertEqual((up.filename, up.size, up.path.name), ("scene one.blend", len(data), "upload.part"))
        self.assertEqual(up.path.read_bytes(), data)
        self.assertEqual(stream.tell(), len(stream.getvalue()), "every byte of the body was consumed")

    def test_a_delimiter_split_across_reads_is_still_found_for_every_read_size(self):
        decoys = self.decoys()
        data = b"".join(b"abc" + d + b"X" for d in decoys) + b"tail"
        body = mp([("a", None, b"alpha"), ("file", "x.zip", data), ("z", None, b"")])
        for size in (1, 2, 3, 5, 7, 11, 64):
            with self.subTest(read_size=size), mock.patch.object(W, "CHUNK", size):
                (fields, files), _ = self.parse(body)
                self.assertEqual(fields, {"a": "alpha", "z": ""})
                self.assertEqual(files["file"].path.read_bytes(), data)

    def test_the_size_caps_are_enforced_while_reading_for_files_and_for_fields(self):
        self.parse(mp([("file", "a.zip", b"x" * 1000)]), max_file_bytes=1000)         # exactly at the cap is fine
        self.assertEqual(self.error(mp([("file", "a.zip", b"x" * 1001)]), 413, max_file_bytes=1000).code, "too_large")
        self.assertEqual(self.error(mp([("settings", None, b"y" * 100)]), 413, max_field_bytes=10).code, "too_large")

    def test_malformed_bodies_are_400_and_say_what_is_wrong(self):
        ok = [("settings", None, b"{}"), ("file", "a.zip", b"data")]
        self.error(mp(ok), 400, content_type="multipart/form-data")                                       # no boundary
        self.error(mp(ok), 400, content_type="application/json")
        self.error(mp(ok).replace(f"--{BOUND}".encode(), f"--{BOUND}XY".encode(), 1), 400)               # garbage after the opening boundary
        self.error(mp([("file", "a.zip", b"1"), ("file2", "b.zip", b"2")]), 400)                         # a second file part
        self.error(mp([("settings", None, b"1"), ("settings", None, b"2")]), 400)                        # a field given twice
        self.error(mp([("", None, b"1")]), 400)                                                          # a part without a name
        self.error(mp([("a", None, b"1"), ("b", None, b"2"), ("c", None, b"3")]), 400, max_parts=2)
        self.error(mp([("bad", None, b"\xff\xfe\x80")]), 400)                                            # a text field that is not UTF-8
        huge = f'--{BOUND}\r\nContent-Disposition: form-data; name="a"\r\nX-Long: {"a" * 60000}\r\n\r\nv\r\n--{BOUND}--\r\n'.encode()
        with mock.patch.object(W, "CHUNK", 4096):                                                        # read in small steps: the limit applies while the header end has not been seen
            self.error(huge, 400)                                                                        # part headers over 16 KiB
        unfinished = f'--{BOUND}\r\nContent-Disposition: form-data; name="a"\r\n\r\nvalue'.encode()
        self.assertIn("closing boundary", self.error(unfinished, 400).message)                           # the body ends where the part should
        body = mp(ok)
        self.assertIn("closed", self.error(body[:len(body) // 2], 400, length=len(body)).message)         # fewer bytes than Content-Length: the client hung up

    def test_a_preamble_is_ignored_an_epilogue_is_consumed_and_the_client_name_never_becomes_a_path(self):
        body = mp([("file", "..\\\\..\\\\evil.zip", b"payload")], head=b"This is the preamble\r\n", tail=b"epilogue " * 500)      # the header carries ..\\..\\evil.zip: quoted-pair escapes
        (fields, files), stream = self.parse(body)
        self.assertEqual(files["file"].filename, "evil.zip")
        self.assertEqual(files["file"].path.parent, self.dest)
        self.assertEqual(files["file"].path.read_bytes(), b"payload")
        self.assertEqual(stream.tell(), len(body))
        raw = mp([("file", "..\\..\\evil.zip", b"x"), ("note", None, b"n")])                 # an unescaped backslash is read as an escape: still no path separator in the name
        (_, files), _ = self.parse(raw)
        self.assertTrue(files["file"].filename.endswith("evil.zip"))
        self.assertFalse({"\\", "/"} & set(files["file"].filename))
        self.assertEqual(files["file"].path.name, "upload.part")


class TestZipHandling(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def zip_file(self, entries, name="a.zip"):
        path = self.tmp / name
        path.write_bytes(zip_of(entries))
        return path

    def inspect(self, entries, **kw):
        return W.inspect_zip(self.zip_file(entries), max_files=kw.pop("max_files", 100), max_bytes=kw.pop("max_bytes", 1 << 30))

    def test_member_names_that_climb_out_are_absolute_drive_stream_or_windows_reserved_are_rejected(self):
        bad = ["../evil.exr", "a/../../evil", "..\\evil.exr", "a\\..\\..\\evil", "/abs.exr", "\\abs.exr", "C:\\x.exr", "C:x.exr", "c:/x", "con", "CON.txt", "dir/aux.exr", "nul", "COM1",
               "lpt9.x", "a:b", "file.exr:stream", "bad\x00name", "trail.", "trail ", "dir /x", "x/y.", 'q?.exr', "a|b", "a<b", "a>b", 'a"b', "star*", "ctl\x01.exr"]
        for name in bad:
            with self.subTest(name=name), self.assertRaises(W.HTTPError) as caught:
                W.clean_member_name(name)
            self.assertEqual((caught.exception.status, caught.exception.code), (400, "zip_unsafe"))
            if ".." in name.replace("\\", "/").split("/"):                # a '..' part is also a name ending in a dot: the answer must still be the one about zip slip
                self.assertIn("zip slip", caught.exception.message, name)
        for name, want in (("frame_0000_seedA.exr", "frame_0000_seedA.exr"), ("passes/frame_0000_seedA.exr", "passes/frame_0000_seedA.exr"), ("./a/./b", "a/b"), ("dir//x", "dir/x"),
                           ("a\\b\\c", "a/b/c"), ("my passes/meta.json", "my passes/meta.json"), ("__MACOSX/._x", "__MACOSX/._x"), ("", "")):
            with self.subTest(name=name):
                self.assertEqual(W.clean_member_name(name), want)

    def test_inspect_zip_keeps_only_the_sequence_files_flattens_folders_and_skips_the_rest(self):
        path = self.zip_file([("passes/meta.json", b"{}"), ("passes/frame_0000_seedA.exr", b"a"), ("passes/frame_0001_seedA.exr", b"b"), ("passes/frame_0000_ref.exr", b"r"),
                              ("passes/notes.txt", b"n"), ("passes/Thumbs.db", b"t"), ("__MACOSX/._frame_0000_seedA.exr", b"m"), ("passes/sub/", b""),
                              ("passes/frame_0002_partial.exr", b"p"), ("passes\\frame_0003_seedA.exr", b"w")])      # (on Windows zipfile itself turns the backslash into a slash)
        plan = W.inspect_zip(path, max_files=100, max_bytes=1 << 30)
        self.assertEqual([base for _, base in plan], ["meta.json", "frame_0000_seedA.exr", "frame_0001_seedA.exr", "frame_0000_ref.exr", "frame_0003_seedA.exr"])
        self.assertEqual(plan[0][0], "passes/meta.json")
        with zipfile.ZipFile(path) as zf:
            for member, _ in plan:
                self.assertEqual(zf.getinfo(member).filename, member, "the archive's own spelling is kept: it is what zipfile opens")

    def test_inspect_zip_rejects_duplicates_links_encryption_caps_and_incomplete_sequences(self):
        base = [("meta.json", b"{}"), ("frame_0000_seedA.exr", b"a")]
        with self.subTest("the same base name in two folders"), self.assertRaises(W.HTTPError) as caught:
            self.inspect([("a/meta.json", b"{}"), ("b/meta.json", b"{}"), ("a/frame_0000_seedA.exr", b"x")])
        self.assertEqual((caught.exception.status, caught.exception.code), (400, "bad_zip"))
        with self.subTest("the same name twice"), self.assertRaises(W.HTTPError) as caught:
            self.inspect(base + [("meta.json", b"{}")])
        self.assertEqual(caught.exception.code, "zip_unsafe")
        link = zipfile.ZipInfo("frame_0001_seedA.exr")
        link.external_attr = 0o120777 << 16
        with self.subTest("symlink"), self.assertRaises(W.HTTPError) as caught:
            self.inspect(base + [(link, b"target")])
        self.assertEqual(caught.exception.code, "zip_unsafe")
        enc_path = self.tmp / "enc.zip"
        enc_path.write_bytes(flag_encrypted(zip_of(base + [("frame_0001_seedA.exr", b"x")]), "frame_0001_seedA.exr"))
        with self.subTest("encrypted flag"), self.assertRaises(W.HTTPError) as caught:
            W.inspect_zip(enc_path, max_files=100, max_bytes=1 << 30)
        self.assertEqual(caught.exception.code, "zip_encrypted")
        with self.subTest("too many entries"), self.assertRaises(W.HTTPError) as caught:
            self.inspect(base + [(f"x{i}.txt", b"") for i in range(5)], max_files=3)
        self.assertEqual((caught.exception.status, caught.exception.code), (413, "zip_too_many_files"))
        with self.subTest("declared size over the cap"), self.assertRaises(W.HTTPError) as caught:
            self.inspect([("meta.json", b"m" * 600), ("frame_0000_seedA.exr", b"f" * 600)], max_bytes=1000)
        self.assertEqual((caught.exception.status, caught.exception.code), (413, "zip_too_large"))
        self.inspect([("meta.json", b"m" * 500), ("frame_0000_seedA.exr", b"f" * 500)], max_bytes=1000)      # exactly at the cap is fine
        for name, entries in (("no meta.json", [("frame_0000_seedA.exr", b"a")]), ("no frames", [("meta.json", b"{}")]), ("nothing usable", [("readme.txt", b"hi")])):
            with self.subTest(name), self.assertRaises(W.HTTPError) as caught:
                self.inspect(entries)
            self.assertEqual((caught.exception.status, caught.exception.code), (400, "bad_zip"))
        junk = self.tmp / "junk.zip"
        junk.write_bytes(os.urandom(4096))
        for path in (junk, self.tmp / "missing.zip"):
            with self.subTest(path=path.name), self.assertRaises(W.HTTPError) as caught:
                W.inspect_zip(path, max_files=10, max_bytes=1 << 20)
            self.assertEqual((caught.exception.status, caught.exception.code), (400, "bad_zip"))

    def test_extraction_writes_flat_files_counts_the_bytes_it_really_writes_and_honours_cancel(self):
        entries = [("passes/meta.json", b"{}" * 10), ("passes/frame_0000_seedA.exr", b"E" * 3000), ("passes\\frame_0001_seedA.exr", b"F" * 3000), ("passes/readme.txt", b"skip me")]
        path = self.zip_file(entries)
        plan = W.inspect_zip(path, max_files=10, max_bytes=1 << 20)
        dest = self.tmp / "input"
        written = W.extract_sequence(path, plan, dest, max_bytes=1 << 20)
        self.assertEqual(written, 20 + 6000)
        self.assertEqual(sorted(p.name for p in dest.iterdir()), ["frame_0000_seedA.exr", "frame_0001_seedA.exr", "meta.json"])
        self.assertEqual((dest / "frame_0001_seedA.exr").read_bytes(), b"F" * 3000)
        with self.assertRaises(W.JobError) as caught:                     # the plan (declared sizes) passed with the big cap; what is WRITTEN is what counts
            W.extract_sequence(path, plan, self.tmp / "small", max_bytes=1000)
        self.assertIn("zip bomb", str(caught.exception))
        with self.assertRaises(W.Cancelled):
            W.extract_sequence(path, plan, self.tmp / "cancelled", max_bytes=1 << 20, cancelled=lambda: True)
        data = bytearray(path.read_bytes())                                # a corrupted member: zipfile's CRC check stops it (a BadZipFile or the job's own error, never a silent file)
        at = bytes(data).find(b"E" * 3000) + 100
        data[at] ^= 0xFF
        corrupt = self.tmp / "corrupt.zip"
        corrupt.write_bytes(bytes(data))
        with self.assertRaises((zipfile.BadZipFile, W.JobError)):
            W.extract_sequence(corrupt, plan, self.tmp / "corrupt_out", max_bytes=1 << 20)


class TestSettings(unittest.TestCase):
    def bad(self, kind, raw, code="bad_settings", **kw):
        with self.assertRaises(W.HTTPError) as caught:
            W.validate_settings(kind, raw, **kw)
        self.assertEqual((caught.exception.status, caught.exception.code), (400, code), caught.exception.message)

    def test_defaults_for_a_scene_and_for_an_exr_zip(self):
        scene = W.validate_settings("blend", {})
        self.assertEqual(scene, {"resolution": "512", "frames": None, "spp": 1, "seed": 42, "cut_frames": [], "sky_history": "reset", "spatial_only": False,
                                 "keep_passes": False, "allow_autoexec": False})
        zipped = W.validate_settings("zip", {})
        self.assertEqual((zipped["resolution"], zipped["frames"], zipped["keep_passes"], zipped["allow_autoexec"]), ("auto", None, False, False))
        ignored = W.validate_settings("zip", {"spp": 99999, "seed": "x", "frames": "1:5", "keep_passes": True, "allow_autoexec": True, "resolution": "720p"})
        self.assertEqual((ignored["spp"], ignored["seed"], ignored["frames"], ignored["keep_passes"], ignored["allow_autoexec"], ignored["resolution"]),
                         (1, 42, None, False, False, "720p"))                # scene-only settings mean nothing for a zip: ignored, never an error and never enabled

    def test_a_full_scene_request_is_normalised_and_echoed_back(self):
        s = W.validate_settings("blend", {"resolution": "720p", "frames": " 3 : 9 ", "spp": "4", "seed": 7, "cut_frames": "9, 5 5", "sky_history": "keep", "spatial_only": True,
                                          "keep_passes": True, "allow_autoexec": True})
        self.assertEqual((s["resolution"], s["frames"], s["spp"], s["seed"], s["cut_frames"], s["sky_history"], s["spatial_only"], s["keep_passes"], s["allow_autoexec"]),
                         ("720p", [3, 9], 4, 7, [5, 9], "keep", True, True, True))
        self.assertEqual(W.settings_echo(s), {"resolution": "720p", "frames": "3:9", "spp": 4, "seed": 7, "cut_frames": "5, 9", "sky_history": "keep", "spatial_only": True,
                                              "keep_passes": True, "allow_autoexec": True})
        self.assertEqual(W.validate_settings("blend", {"frames": "5"})["frames"], [5, 5])
        self.assertEqual(W.validate_settings("blend", {"frames": "-3:2"})["frames"], [-3, 2])
        self.assertEqual(W.validate_settings("blend", {"frames": "0:99999"})["frames"], [0, 99999])

    def test_out_of_range_malformed_and_unknown_settings_are_400(self):
        for raw in ({"frames": "9:3"}, {"frames": "abc"}, {"frames": "1:2:3"}, {"frames": "0:100000"}, {"frames": "99999999:100000001"}, {"spp": 0}, {"spp": 4097}, {"spp": "x"},
                    {"seed": -1}, {"seed": 2 ** 31}, {"resolution": "4k"}, {"resolution": "auto"}, {"sky_history": "maybe"}, {"cut_frames": "a b"}, {"cut_frames": "1, 2.5"},
                    {"cut_frames": "100000000"}, {"cut_frames": " ".join(map(str, range(1001)))}, {"frames": "1:24", "cut_frames": "30"}, {"nope": 1}, {"Spp": 2}):
            with self.subTest(raw=raw):
                self.bad("blend", raw)
        for raw in ({"resolution": "4k"}, {"sky_history": "x"}, {"cut_frames": "x"}, {"unknown": True}):
            with self.subTest(zip=raw):
                self.bad("zip", raw)
        for raw in ([], "text", 5, None):
            with self.subTest(not_an_object=raw):
                self.bad("blend", raw)
        self.assertEqual(W.validate_settings("zip", {"resolution": "auto"})["resolution"], "auto")
        self.assertEqual(W.validate_settings("blend", {"frames": "1:24", "cut_frames": "12"})["cut_frames"], [12])

    def test_running_the_scenes_own_python_can_be_refused_by_the_server(self):
        self.bad("blend", {"allow_autoexec": True}, code="autoexec_disabled", allow_autoexec_option=False)
        self.assertFalse(W.validate_settings("blend", {"allow_autoexec": False}, allow_autoexec_option=False)["allow_autoexec"])
        self.assertFalse(W.validate_settings("blend", {}, allow_autoexec_option=False)["allow_autoexec"])
        self.assertTrue(W.validate_settings("blend", {"allow_autoexec": True})["allow_autoexec"])


class TestProgressAndText(unittest.TestCase):
    def running_job(self, frames="1:24"):
        job = W.Job("blend", "scene.blend", W.validate_settings("blend", {"frames": frames}), Path(tempfile.gettempdir()) / "luminart_unused")
        self.assertTrue(job.start())
        return job

    def test_the_lines_of_both_clis_drive_stage_frame_fraction_and_eta(self):
        job = self.running_job()
        self.assertEqual((job.progress["total"], job.stage), (24, "preparing"))
        W.parse_progress(job, "render_and_denoise: scene.blend (sha256 abc...) -> out | 512 = 512x512 | spp 1 | Blender frames 1:24")
        self.assertEqual(job.stage, "preparing")
        W.parse_progress(job, "phase A: Blender pass export (Cycles, built-in denoiser off) ...")
        self.assertEqual(job.stage, "rendering")
        job.stage_started = time.monotonic() - 30
        W.parse_progress(job, "[export] frame 3/24 (Blender frame 3) done in 1.2 s")
        p = job.progress
        self.assertEqual((p["stage"], p["frame"], p["total"], p["message"]), ("rendering", 3, 24, "frame 3/24"))
        self.assertAlmostEqual(p["fraction"], 3 / 24)
        self.assertAlmostEqual(p["eta_seconds"], 30 / 3 * 21, delta=2.0)
        W.parse_progress(job, "[export] done: 24 frame(s) in 30.0 s -> out")
        self.assertEqual(job.progress["frame"], 3)                          # not a progress line: nothing changes
        W.parse_progress(job, "phase B: LuminaRT denoising ...")
        self.assertEqual((job.stage, job.progress["frame"], job.progress["total"]), ("denoising", 0, None))
        W.parse_progress(job, "denoise_seq: 24 frame(s) 512x512 from X -> Y | luminart_512_fp16.onnx FP16 on CUDAExecutionProvider | temporal, sky history reset")
        self.assertEqual((job.progress["frame"], job.progress["total"]), (0, 24))
        self.assertIn("engine loaded", job.progress["message"])
        job.stage_started = time.monotonic() - 10
        W.parse_progress(job, "  [ 5/24] frame 5: engine 11.3 ms, wall 40 ms")
        p = job.progress
        self.assertEqual((p["stage"], p["frame"], p["total"]), ("denoising", 5, 24))
        self.assertAlmostEqual(p["fraction"], 5 / 24)
        self.assertAlmostEqual(p["eta_seconds"], 10 / 5 * 19, delta=1.0)
        W.parse_progress(job, "[  1/240] frame 1: engine 139.7 ms, wall 764 ms")
        self.assertEqual((job.progress["frame"], job.progress["total"]), (1, 240))
        for noise in ("  history reset at frame 161: camera_change", "note: no ffmpeg on PATH", "done: 24 frame(s) in 3.1 s | engine 11.1 ms", "x [export] frame 1/2", "WARNING: 1080p"):
            before = dict(job.progress)
            W.parse_progress(job, noise)
            self.assertEqual(job.progress, before, noise)
        types = [t for _, t, _ in job.events_since(0)]
        self.assertIn("progress", types)
        self.assertIn("state", types)

    def test_a_job_that_is_not_running_ignores_stage_changes(self):
        job = W.Job("zip", "a.zip", W.validate_settings("zip", {}), Path(tempfile.gettempdir()) / "luminart_unused")
        W.parse_progress(job, "phase A: Blender pass export ...")
        self.assertEqual(job.stage, "queued")
        self.assertTrue(job.start())
        self.assertFalse(job.start())                                          # starting twice is refused
        job.finish("cancelled")
        W.parse_progress(job, "phase B: LuminaRT denoising ...")
        self.assertEqual((job.state, job.stage), ("cancelled", "cancelled"))

    def test_failure_text_prefers_the_clis_own_error_line_and_its_continuation(self):
        tail = ["phase A: Blender pass export ...", "render_and_denoise: error: Blender pass export failed: boom", "(full log: C:\\x\\blender.log)"]
        self.assertEqual(W.failure_text(tail, 1), "Blender pass export failed: boom (full log: C:\\x\\blender.log)")
        self.assertEqual(W.failure_text(["x", "denoise_seq: error: the frames are 32x24", "", "y"], 1), "the frames are 32x24 y")
        self.assertEqual(W.failure_text(["a", "LUMINART_ERROR: no camera in the scene"], 2), "no camera in the scene")
        self.assertEqual(W.failure_text(["denoise_seq: error: old", "more", "denoise_seq: error: newest"], 1), "newest")
        self.assertEqual(W.failure_text(["one", "two", "three", "four"], 9), "the process exited with code 9: two | three | four")
        self.assertEqual(W.failure_text([], 7), "the process exited with code 7")
        self.assertLessEqual(len(W.failure_text(["denoise_seq: error: " + "x" * 5000], 1)), 900)

    def test_json_never_carries_nan_or_infinity_and_stays_ascii(self):
        data = {"a": float("nan"), "b": [float("inf"), -float("inf"), 1.5], "c": {"d": float("nan")}, "e": "caf\u00e9 \u4e2d\u6587", "f": (1, 2)}
        self.assertEqual(W.json_safe(data), {"a": None, "b": [None, None, 1.5], "c": {"d": None}, "e": "caf\u00e9 \u4e2d\u6587", "f": [1, 2]})
        raw = W.dumps(data)
        self.assertTrue(raw.isascii())
        self.assertNotIn(b"NaN", raw)
        self.assertNotIn(b"Infinity", raw)
        self.assertEqual(json.loads(raw)["e"], "caf\u00e9 \u4e2d\u6587")

    def test_display_names_never_keep_a_directory_or_control_characters(self):
        for raw, want in (("scene.blend", "scene.blend"), ("C:\\Users\\x\\evil.blend", "evil.blend"), ("../../a.zip", "a.zip"), ("/etc/passwd", "passwd"), ("a\x00b\x1f.zip", "ab.zip"),
                          ("  spaced.zip  ", "spaced.zip"), ("", "upload"), ("/", "upload"), ("dir\\", "upload"), ("x" * 500 + ".zip", ("x" * 500 + ".zip")[:120])):
            with self.subTest(raw=raw[:30]):
                self.assertEqual(W.display_name(raw), want)
        self.assertEqual(W.display_name('<img src=x onerror=alert(1)>.zip'), '<img src=x onerror=alert(1)>.zip')      # shown, never interpreted: the page uses textContent


class TestJobsDirAndCommands(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_the_jobs_folder_cannot_be_inside_protected_folders(self):
        refused = [ROOT, ROOT / "ui_jobs", ROOT / "dataset", ROOT / "dataset" / "x" / "y", ROOT / "checkpoints", ROOT / "runs" / "z", self.tmp / "work_passes",
                   self.tmp / "work_passes" / "jobs", self.tmp / "keep" / "Work_Passes" / "j"]
        for path in refused:
            with self.subTest(path=str(path)), self.assertRaises(ValueError):
                W.check_jobs_dir(path)
        demo = self.tmp / "demo"
        demo.mkdir()
        for path in (demo, demo / "jobs"):
            with self.subTest(demo=str(path)), self.assertRaises(ValueError):
                W.check_jobs_dir(path, demo_dir=demo)
        a_file = self.tmp / "afile"
        a_file.write_text("x")
        with self.assertRaises(ValueError):
            W.check_jobs_dir(a_file)
        fine = self.tmp / "fine" / "jobs"
        self.assertEqual(W.check_jobs_dir(fine), fine.resolve())
        with self.assertRaises(ValueError):                               # create_server refuses before it creates or starts anything
            W.create_server(W.UIConfig(port=0, jobs_dir=ROOT / "dataset" / "ui_jobs_refused", probe=False))
        self.assertFalse((ROOT / "dataset" / "ui_jobs_refused").exists())

    @unittest.skipUnless(IS_WINDOWS, "a junction needs Windows")
    def test_an_alias_of_a_protected_folder_is_refused_too(self):
        alias = self.tmp / "alias"
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(alias), str(ROOT / "src")], capture_output=True, text=True)
        if done.returncode != 0:
            self.skipTest("could not create a junction: " + done.stderr.strip()[:100])
        self.addCleanup(lambda: os.path.isdir(alias) and os.rmdir(alias))   # removes the link only; registered after the temp folder's cleanup, so it runs BEFORE it
        with self.assertRaises(ValueError):
            W.check_jobs_dir(alias / "jobs")

    def make_job(self, kind="blend", name="scene.blend", settings=None, preset="512"):
        job = W.Job(kind, name, W.validate_settings(kind, settings or {}), self.tmp / "jobdir")
        job.preset = preset if job.preset is None else job.preset
        return job

    @staticmethod
    def value(argv, flag):
        return argv[argv.index(flag) + 1]

    def test_the_command_of_a_scene_is_a_shell_free_list_with_safe_defaults(self):
        cfg = W.UIConfig(blender=None, probe=False)
        job = self.make_job(name='x"; calc & echo pwned.blend')
        argv = W.build_command(job, cfg)
        self.assertTrue(all(isinstance(a, str) for a in argv))
        self.assertEqual(argv[0], cfg.python)
        self.assertEqual(Path(argv[1]), ROOT / "scripts" / "render_and_denoise.py")
        self.assertEqual(Path(self.value(argv, "--blend")), job.dir / "scene.blend")
        self.assertEqual(Path(self.value(argv, "--output")), job.dir / "output")
        self.assertEqual(Path(self.value(argv, "--work-dir")), job.dir / "work")
        self.assertEqual([self.value(argv, f) for f in ("--res", "--spp", "--seed", "--timeout")], ["512", "1", "42", "7200"])
        for flag in ("--save-compare", "--save-noisy-png"):
            self.assertIn(flag, argv)
        for flag in ("--blender", "--allow-autoexec", "--keep-passes", "--frames", "--cut-frames", "--spatial-only", "--sky-history"):
            self.assertNotIn(flag, argv, f"{flag} only when asked for")
        self.assertFalse(any("calc" in a or "pwned" in a for a in argv), "the client's file name never reaches the command line")

    def test_optional_flags_of_a_scene_appear_only_when_they_are_set(self):
        cfg = W.UIConfig(blender="C:\\Blender\\blender.exe", probe=False)
        argv = W.build_command(self.make_job(settings={"resolution": "720p", "frames": "2:9", "spp": 3, "seed": 5, "cut_frames": "4, 6", "sky_history": "keep", "spatial_only": True,
                                                       "keep_passes": True, "allow_autoexec": True}), cfg)
        self.assertEqual(self.value(argv, "--blender"), "C:\\Blender\\blender.exe")
        self.assertEqual([self.value(argv, f) for f in ("--res", "--frames", "--spp", "--seed", "--cut-frames", "--sky-history")], ["720p", "2:9", "3", "5", "4,6", "keep"])
        for flag in ("--keep-passes", "--allow-autoexec", "--spatial-only"):
            self.assertIn(flag, argv)
        quiet = W.build_command(self.make_job(settings={"allow_autoexec": False, "keep_passes": False}), cfg)
        self.assertNotIn("--allow-autoexec", quiet)
        self.assertNotIn("--keep-passes", quiet)

    def test_the_command_of_an_exr_zip_runs_the_denoiser_on_the_detected_preset(self):
        job = self.make_job("zip", "frames.zip", {"cut_frames": "3", "spatial_only": True, "sky_history": "keep"}, preset="720p")
        argv = W.build_command(job, W.UIConfig(probe=False))
        self.assertEqual(Path(argv[1]), ROOT / "runtime" / "denoise_seq.py")
        self.assertEqual(Path(self.value(argv, "--input")), job.dir / "input")
        self.assertEqual(Path(self.value(argv, "--output")), job.dir / "output")
        self.assertEqual(self.value(argv, "--onnx"), "720p")
        self.assertEqual(self.value(argv, "--cut-frames"), "3")
        self.assertEqual(self.value(argv, "--sky-history"), "keep")
        for flag in ("--spatial-only", "--save-compare", "--save-noisy-png"):
            self.assertIn(flag, argv)
        for flag in ("--blend", "--work-dir", "--allow-autoexec", "--blender"):
            self.assertNotIn(flag, argv)

    def test_sweep_orphans_removes_only_marked_old_uuid_named_folders(self):
        jobs = self.tmp / "jobs"
        jobs.mkdir()
        old = time.time() - 3 * 86400
        made = {}
        for label, name, marked, age in (("old marked", uuid.uuid4().hex, True, old), ("fresh marked", uuid.uuid4().hex, True, time.time()), ("old unmarked", uuid.uuid4().hex, False, old),
                                         ("old marked but not a job name", "my_notes", True, old)):
            d = jobs / name
            d.mkdir()
            (d / "payload.txt").write_text("x")
            if marked:
                marker = d / W.MARKER
                marker.write_text("{}")
                os.utime(marker, (age, age))
            made[label] = d
        self.assertEqual(W.sweep_orphans(jobs, 24.0), 1)
        self.assertFalse(made["old marked"].exists())
        for label in ("fresh marked", "old unmarked", "old marked but not a job name"):
            self.assertTrue(made[label].exists(), label)
        self.assertEqual(W.sweep_orphans(jobs, 0), 0, "a TTL of 0 keeps everything")


class TestCliAdditions(unittest.TestCase):
    def test_the_denoiser_has_an_off_by_default_noisy_png_flag(self):
        self.assertFalse(S.parse_args(["--input", "a", "--output", "b"]).save_noisy_png)
        self.assertTrue(S.parse_args(["--input", "a", "--output", "b", "--save-noisy-png"]).save_noisy_png)

    def test_the_bridge_takes_sky_history_and_noisy_png_and_forwards_them_only_when_set(self):
        defaults = R.parse_args(["--blend", "x.blend", "--output", "out"])
        self.assertEqual((defaults.sky_history, defaults.save_noisy_png), ("reset", False))
        asked = R.parse_args(["--blend", "x.blend", "--output", "out", "--sky-history", "keep", "--save-noisy-png"])
        self.assertEqual((asked.sky_history, asked.save_noisy_png), ("keep", True))
        seen = []

        def fake_run_logged(cmd, *, timeout, log_path, echo=None, env=None):
            seen.append(list(cmd))
            return 0, []

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, mock.patch.object(R, "run_logged", fake_run_logged):
            for args in (defaults, asked):
                R.denoise_passes(args, Path(d), Path(d) / "work", [], lambda m: None)
        plain, forwarded = seen
        for flag in ("--sky-history", "--save-noisy-png", "--save-compare"):
            self.assertNotIn(flag, plain)
        self.assertEqual(forwarded[forwarded.index("--sky-history") + 1], "keep")
        self.assertIn("--save-noisy-png", forwarded)

    def test_compare_panels_inverts_side_by_side_exactly_for_several_sizes(self):
        rng = np.random.default_rng(5)
        for h, w in ((24, 32), (30, 40), (17, 23), (96, 128), (512, 512), (720, 1280), (1080, 1920)):
            with self.subTest(size=f"{w}x{h}"):
                left, right = rng.integers(0, 256, (h, w, 3), dtype=np.uint8), rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                image = S.side_by_side(left, right, ("1-SPP input", "LuminaRT"), 7)
                for source in (image, Image.open(self.png_roundtrip(image))):
                    got_left, got_right = S.compare_panels(source, w, h)
                    # Exact wherever the title font fits its bar. At 1080p the 37 px title overhangs the 45 px bar by a pixel row (the descender of the 'p' in '1-SPP input'
                    # lands on row 0 of the left panel), so only the rows from 2 on are required to be identical there.
                    skip = 2 if h >= 1080 else 0
                    self.assertTrue(np.array_equal(got_left[skip:], left[skip:]) and np.array_equal(got_right[skip:], right[skip:]))
                    self.assertEqual((got_left.shape, got_left.dtype), (left.shape, np.uint8))
                with self.assertRaises(S.InputError):
                    S.compare_panels(image, w + 1, h)
                with self.assertRaises(S.InputError):
                    S.compare_panels(image, w, h + 100)

    @staticmethod
    def png_roundtrip(image):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)
        return buf


class TestOutputView(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_labels_flags_and_artifacts_come_from_the_folder(self):
        panels = make_demo(self.tmp / "o", noisy="mixed")
        view = W.OutputView(self.tmp / "o")
        report = view.report()
        self.assertEqual(view.labels(report), [1, 2, 3])
        info = view.frames_info(report)
        self.assertEqual((info["labels"], info["width"], info["height"], info["noisy"], info["denoised"], info["compare"]), ([1, 2, 3], 32, 24, True, True, False))
        self.assertEqual(view.artifacts(), {"exrs": True, "pngs": True, "video": "compare.gif", "report": True, "passes": False})
        self.assertEqual([p.name for p in view.files_for("exrs")], ["denoised_0001.exr", "denoised_0002.exr", "denoised_0003.exr"])
        self.assertEqual(view.files_for("report"), [])
        self.assertTrue(np.array_equal(png_array(view.frame("noisy", "noisy_0001.png")[0]), panels[1][0]))
        bare = self.tmp / "bare"
        make_demo(bare, noisy="none", gif=False, exr=False)
        self.assertEqual(W.OutputView(bare).artifacts(), {"exrs": False, "pngs": True, "video": None, "report": True, "passes": False})
        self.assertFalse(W.OutputView(bare).frames_info(W.OutputView(bare).report())["noisy"])
        self.assertIsNone(W.OutputView(self.tmp / "missing").report())

    def test_labels_fall_back_to_the_png_names_including_negative_frames(self):
        d = self.tmp / "neg"
        d.mkdir()
        for lab in (5, -1, 0):
            Image.new("RGB", (4, 4)).save(d / f"denoised_{lab:04d}.png")
        self.assertEqual(W.OutputView(d).labels(None), [-1, 0, 5])
        self.assertTrue(W.FRAME_NAME.match("denoised_-001.png"))

    def test_a_missing_noisy_png_is_cut_out_of_the_compare_image_exactly_and_cached(self):
        panels = make_demo(self.tmp / "o", noisy="mixed")
        view = W.OutputView(self.tmp / "o")
        data, etag = view.frame("noisy", "noisy_0002.png")
        self.assertIsInstance(data, bytes)
        self.assertTrue(etag.endswith('-n"'))
        self.assertTrue(np.array_equal(png_array(data), panels[2][0]))
        again, _ = view.frame("noisy", "noisy_0002.png")
        self.assertIs(again, data, "the second request is served from the cache")
        path, _ = view.frame("denoised", "denoised_0002.png")
        self.assertTrue(np.array_equal(png_array(path), panels[2][1]))
        for kind, name in (("denoised", "noisy_0002.png"), ("noisy", "noisy_9999.png"), ("noisy", "noisy_2.png"), ("compare", "compare_0001.png"), ("noisy", "..\\noisy_0001.png")):
            with self.subTest(kind=kind, name=name), self.assertRaises(W.HTTPError) as caught:
                view.frame(kind, name)
            self.assertEqual(caught.exception.status, 404)

    def test_the_byte_budget_cache_drops_the_oldest_entries_first(self):
        cache = W.LRU(budget=25)
        for key in "abc":
            cache.put(key, b"x" * 10)
        self.assertIsNone(cache.get("a"))
        self.assertEqual((cache.get("b"), cache.get("c")), (b"x" * 10, b"x" * 10))
        cache.get("b")
        cache.put("d", b"y" * 10)                                          # c is now the least recently used
        self.assertIsNone(cache.get("c"))
        self.assertIsNotNone(cache.get("b"))
        cache.put("b", b"z" * 5)
        self.assertLessEqual(cache.size, 25)


# =========================================================================== #
# B) the server: guards, uploads, zips, names, XSS, the demo
# =========================================================================== #
class TestServerSecurity(UIMixin, unittest.TestCase):
    def test_the_page_carries_the_per_process_token_a_strict_csp_and_nosniff(self):
        ui = self.make_ui()
        r = ui.request("GET", "/")
        self.assertEqual(r.status, 200)
        page = r.body.decode("utf-8")
        self.assertIn(f'content="{ui.cfg.token}"', page)
        self.assertNotIn(W.TOKEN_PLACEHOLDER, page)
        self.assertTrue(r.headers["content-type"].startswith("text/html"))
        csp = r.headers["content-security-policy"]
        for needle in ("default-src 'none'", "script-src 'self'", "style-src 'self'", "frame-ancestors 'none'", "base-uri 'none'"):
            self.assertIn(needle, csp)
        self.assertNotIn("unsafe-inline", csp)
        self.assertNotIn("unsafe-eval", csp)
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")
        self.assertEqual(r.headers["cache-control"], "no-store")
        other = self.make_ui()                                            # every server process has its own secret
        self.assertNotEqual(other.cfg.token, ui.cfg.token)

    def test_static_files_come_from_a_fixed_list_and_nothing_else_is_reachable(self):
        ui = self.make_ui()
        for path, ctype in (("/static/app.js", "text/javascript"), ("/static/styles.css", "text/css"), ("/static/favicon.svg", "image/svg+xml"), ("/favicon.ico", "image/svg+xml")):
            r = ui.request("GET", path)
            self.assertEqual(r.status, 200, path)
            self.assertTrue(r.headers["content-type"].startswith(ctype), (path, r.headers["content-type"]))
        self.assertIn("content-security-policy", ui.request("GET", "/static/app.js").headers)
        for path in ("/static/secret.txt", "/static/index.html", "/static/../README.md", "/static/..%2fREADME.md", "/static/%2e%2e/README.md", "/static/app.js/", "/static/", "/static",
                     "/static/app.js%00.txt", "/README.md", "/api", "/nope"):
            with self.subTest(path=path):
                self.assertEqual(ui.request("GET", path).status, 404)

    def test_a_request_with_a_foreign_host_header_is_refused(self):
        ui = self.make_ui()
        for host in ("evil.example", "evil.example:80", f"127.0.0.1:{ui.port + 1}", "127.0.0.1", f"127.0.0.2:{ui.port}", f"localhost.evil.example:{ui.port}", ""):
            with self.subTest(host=host):
                r = ui.request("GET", "/api/health", host=host)
                self.assertEqual((r.status, r.code), (403, "bad_host"))
        self.assertEqual(ui.request("GET", "/api/health", host=f"localhost:{ui.port}").status, 200)
        self.assertEqual(ui.request("GET", "/api/health", host=f"LOCALHOST:{ui.port}").status, 200)
        self.assertEqual(ui.request("GET", "/api/health", host=f"[::1]:{ui.port}").status, 200)
        with socket.create_connection(("127.0.0.1", ui.port), timeout=10) as s:            # HTTP/1.0 without any Host header at all
            s.sendall(b"GET /api/health HTTP/1.0\r\n\r\n")
            data = b""
            while chunk := s.recv(4096):
                data += chunk
        self.assertTrue(data.startswith(b"HTTP/1.0 403"), data[:60])
        self.assertEqual(ui.request("GET", "/", host="evil.example").status, 403, "the page itself, which carries the token, is protected as well")

    def test_state_changing_requests_need_the_token_and_a_same_origin(self):
        ui = self.make_ui(demo_dir=None)
        target = "/api/jobs/" + "0" * 32 + "/cancel"
        for method, path in (("POST", target), ("DELETE", "/api/jobs/" + "0" * 32), ("POST", "/api/jobs")):
            with self.subTest(method=method, path=path):
                for token in (False, "", "wrong-token", ui.cfg.token[:-1], ui.cfg.token + "x"):
                    r = ui.request(method, path, token=token)
                    self.assertEqual((r.status, r.code), (403, "bad_token"), (token, r.body))
                for origin in ("http://evil.example", "http://127.0.0.1:1", "https://127.0.0.1:%d" % ui.port, "null", "http://127.0.0.1.evil.example"):
                    r = ui.request(method, path, headers={"Origin": origin})                # the right token, but from another site
                    self.assertEqual((r.status, r.code), (403, "bad_origin"), (origin, r.body))
        for origin in (f"http://127.0.0.1:{ui.port}", f"http://localhost:{ui.port}", None):  # the page's own origin (or a non-browser client without one) gets through to the handler
            r = ui.request("POST", target, headers={"Origin": origin} if origin else None)
            self.assertEqual((r.status, r.code), (404, "no_such_job"), origin)
        self.assertEqual(ui.request("GET", "/api/health", headers={"Origin": "http://evil.example"}).status, 200, "reads need no token (and a foreign page cannot read the answer: no CORS)")

    def test_no_cors_headers_are_ever_sent_and_other_methods_are_405(self):
        ui = self.make_ui()
        responses = [ui.request("GET", "/api/health", headers={"Origin": "http://evil.example"}), ui.request("GET", "/nope"), ui.request("GET", "/api/health", host="evil.example"),
                     ui.request("OPTIONS", "/api/jobs", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"}), ui.request("PUT", "/api/jobs"),
                     ui.request("POST", "/api/jobs", token=False)]
        for r in responses:
            self.assertFalse([h for h in r.headers if h.startswith("access-control-")], (r.status, r.headers))
        for method in ("PUT", "PATCH", "HEAD", "OPTIONS"):
            with self.subTest(method=method):
                self.assertEqual(ui.request(method, "/api/jobs").status, 405)
        self.assertEqual(ui.request("POST", "/api/health").status, 405, "a known path with the wrong method")
        self.assertEqual(ui.request("GET", "/api/jobs/" + "0" * 32 + "/cancel").status, 405)
        r = ui.request("GET", "/nope")
        self.assertEqual((r.status, r.code), (404, "not_found"))
        self.assertTrue(r.headers["content-type"].startswith("application/json"))

    def test_the_default_bind_is_loopback_and_the_loopback_test_is_exact(self):
        self.assertEqual(W.parse_args([]).host, "127.0.0.1")
        self.assertEqual(W.UIConfig().host, "127.0.0.1")
        self.assertEqual(W.parse_args(["--port", "0"]).port, 0)
        for host, want in (("127.0.0.1", True), ("127.9.9.9", True), ("localhost", True), ("::1", True), ("0.0.0.0", False), ("::", False), ("192.168.1.5", False), ("10.0.0.1", False),
                           ("example.com", False), ("", False), ("127.0.0.1.evil.example", False)):
            with self.subTest(host=host):
                self.assertEqual(W.is_loopback(host), want)
        ui = self.make_ui()
        self.assertEqual(ui.srv.server_address[0], "127.0.0.1")
        self.assertTrue(ui.get_json("/api/health")[1]["server"]["loopback"])

    def test_main_warns_loudly_when_asked_to_bind_a_non_loopback_host_and_stays_quiet_on_loopback(self):
        class FakeServer:
            url = "http://10.255.255.1:1/"
            demo_dir = None
            manager = mock.Mock(jobs_dir=Path("jobs"))

            def serve_forever(self, poll_interval=0.5):
                raise KeyboardInterrupt

            def close_all(self):
                pass

        saved = {name: signal.getsignal(getattr(signal, name)) for name in ("SIGBREAK", "SIGTERM") if hasattr(signal, name)}

        def restore():
            for name, handler in saved.items():
                with contextlib.suppress(TypeError, ValueError, OSError):
                    signal.signal(getattr(signal, name), handler)

        self.addCleanup(restore)                                          # main() installs its own CTRL_BREAK / SIGTERM handlers in this process
        outputs = {}
        for host in ("10.255.255.1", "127.0.0.1"):
            buf = io.StringIO()
            with mock.patch.object(W, "create_server", return_value=FakeServer()), contextlib.redirect_stdout(buf):
                W.main(["--host", host, "--port", "0", "--no-probe"])
            outputs[host] = buf.getvalue()
        self.assertIn("WARNING", outputs["10.255.255.1"])
        self.assertIn("reachable from the network", outputs["10.255.255.1"])
        self.assertNotIn("WARNING", outputs["127.0.0.1"])
        self.assertIn("stopping", outputs["127.0.0.1"])

    def test_uploads_with_the_wrong_extension_or_content_are_rejected_before_anything_is_kept(self):
        ui = self.make_ui(stand_in=True)
        for name in ("notes.txt", "scene.blend.exe", "archive.tar.gz", "noext", "photo.png", "x.BLEND1", ".zip.txt"):
            with self.subTest(name=name):
                r = ui.upload(b"x", name, {})
                self.assertEqual((r.status, r.code), (415, "bad_extension"))
        r = ui.upload(b"hello world, not a blender file", "scene.blend", {})
        self.assertEqual((r.status, r.code), (400, "not_a_blend"))
        r = ui.upload(b"", "frames.zip", {})
        self.assertEqual((r.status, r.code), (400, "empty_file"))
        r = ui.upload(b"this is not a zip", "frames.zip", {})
        self.assertEqual((r.status, r.code), (400, "bad_zip"))
        r = ui.upload(sequence_zip(frames=1, with_meta=False), "frames.zip", {})
        self.assertEqual((r.status, r.code), (400, "bad_zip"))
        body, ctype = multipart({"settings": "{}"}, None, b"")
        r = ui.request("POST", "/api/jobs", body=body, headers={"Content-Type": ctype})
        self.assertEqual((r.status, r.code), (400, "no_file"))
        for settings_text in ("{not json", '["list"]', '{"nope": 1}', '{"resolution": "9k"}'):
            with self.subTest(settings=settings_text):
                body, ctype = multipart({"settings": settings_text}, "frames.zip", sequence_zip())
                r = ui.request("POST", "/api/jobs", body=body, headers={"Content-Type": ctype})
                self.assertEqual((r.status, r.code), (400, "bad_settings"))
        r = ui.request("POST", "/api/jobs", headers={"Content-Type": "application/json"})
        self.assertEqual((r.status, r.code), (415, "unsupported_media_type"))
        self.assertEqual(ui.job_dirs(), [], "every refused upload removed its folder")

    def test_a_chunked_upload_is_411(self):
        ui = self.make_ui()
        conn = http.client.HTTPConnection("127.0.0.1", ui.port, timeout=30)
        try:
            conn.putrequest("POST", "/api/jobs", skip_host=True)
            for k, v in (("Host", f"127.0.0.1:{ui.port}"), ("Content-Type", f"multipart/form-data; boundary={BOUND}"), ("Transfer-Encoding", "chunked"), ("X-LuminaRT-Token", ui.cfg.token)):
                conn.putheader(k, v)
            conn.endheaders()                                              # no body at all: nothing is left unread when the server answers
            r = conn.getresponse()
            self.assertEqual((r.status, json.loads(r.read())["code"]), (411, "length_required"))
        finally:
            conn.close()

    def test_a_scene_with_a_blender_header_needs_blender_and_the_scenes_own_python_can_be_forbidden(self):
        with mock.patch.object(W, "find_blender", side_effect=SystemExit("no blender here")):
            ui = self.make_ui(stand_in=True)
        self.assertFalse(ui.get_json("/api/health")[1]["blender"]["present"])
        for head in (b"BLENDER-v305REND" + b"\0" * 20, b"\x1f\x8b\x08\x00" + b"\0" * 20, b"\x28\xb5\x2f\xfd" + b"\0" * 20):      # plain, gzip and zstd .blend files
            with self.subTest(head=head[:4]):
                r = ui.upload(head, "scene.blend", {})
                self.assertEqual((r.status, r.code), (400, "no_blender"), "it passed the header check and then needed a Blender")
        locked = self.make_ui(stand_in=True, allow_autoexec_option=False)
        r = locked.upload(b"BLENDER-v305REND", "scene.blend", {"allow_autoexec": True})
        self.assertEqual((r.status, r.code), (400, "autoexec_disabled"))
        self.assertFalse(locked.get_json("/api/health")[1]["limits"]["autoexec_allowed"])
        self.assertTrue(ui.get_json("/api/health")[1]["limits"]["autoexec_allowed"])

    def test_an_upload_over_the_size_cap_is_413_by_content_length_and_while_streaming(self):
        ui = self.make_ui(stand_in=True, max_upload_mb=0.001)              # 1048 bytes
        r = ui.upload(b"z" * (1 << 20) + b"z" * 300_000, "frames.zip", {})                        # over cap + 1 MiB: refused from the header, the body is drained and dropped
        self.assertEqual((r.status, r.code), (413, "too_large"))
        self.assertEqual(ui.job_dirs(), [])
        r = ui.upload(b"z" * 600_000, "frames.zip", {})                                           # under the header limit: refused while the file is streamed to disk
        self.assertEqual((r.status, r.code), (413, "too_large"))
        self.assertEqual(ui.job_dirs(), [], "the half-written upload was removed")
        self.assertEqual(ui.request("GET", "/api/health").status, 200, "and the server carries on")

    def test_a_full_queue_answers_429_and_keeps_nothing(self):
        ui = self.make_ui(stand_in=True, max_queue=1)
        running = ui.submit(sequence_zip(), "slow.zip")
        ui.wait_for(running, stage="denoising")
        r = ui.upload(sequence_zip(), "fast.zip", {})
        self.assertEqual((r.status, r.code), (429, "queue_full"))
        self.assertEqual(ui.job_dirs(), [running])

    def test_zip_slip_archives_are_rejected_with_400_and_leave_nothing_behind(self):
        ui = self.make_ui(stand_in=True)
        before = sorted(p.name for p in ui.tmp.iterdir())
        sentinel = ui.tmp / "evil.exr"
        for evil in ("../evil.exr", "..\\..\\evil.exr", "a/../../evil.exr", "/abs.exr", "C:\\x.exr", "C:/x.exr"):
            with self.subTest(member=evil):
                entries = [("meta.json", b"{}"), ("frame_0000_seedA.exr", b"x"), (evil, b"pwned")]
                r = ui.upload(zip_of(entries), "frames.zip", {})
                self.assertEqual((r.status, r.code), (400, "zip_unsafe"), r.body)
                self.assertEqual(ui.job_dirs(), [])
        self.assertFalse(sentinel.exists())
        self.assertEqual(sorted(p.name for p in ui.tmp.iterdir()), before, "nothing appeared next to the jobs folder")
        self.assertEqual(sorted(p.name for p in ui.tmp.parent.glob("evil*")), [])

    def test_a_zip_that_is_too_big_or_holds_too_many_files_is_413(self):
        ui = self.make_ui(stand_in=True, max_unzip_mb=0.001, max_zip_files=4)
        big = zip_of([("meta.json", b"{}"), ("frame_0000_seedA.exr", b"\0" * 200_000)])               # compresses well, declares 200 KB
        r = ui.upload(big, "frames.zip", {})
        self.assertEqual((r.status, r.code), (413, "zip_too_large"))
        many = zip_of([("meta.json", b"{}"), ("frame_0000_seedA.exr", b"x")] + [(f"x{i}.txt", b"") for i in range(6)])
        r = ui.upload(many, "frames.zip", {})
        self.assertEqual((r.status, r.code), (413, "zip_too_many_files"))
        self.assertEqual(ui.job_dirs(), [])

    def test_unknown_or_malformed_job_ids_and_frame_urls_are_404(self):
        ui = self.make_ui(demo_dir=None)
        ids = ["z" * 32, "0" * 31, "0" * 33, "A" * 32, "..", "%2e%2e", "demo/..", "demo%00", "0" * 32 + "/x"]
        for job_id in ids:
            for tail in ("", "/events", "/frames/noisy/noisy_0001.png", "/download/report"):
                with self.subTest(id=job_id, tail=tail):
                    self.assertEqual(ui.request("GET", f"/api/jobs/{job_id}{tail}").status, 404)
        r = ui.request("GET", "/api/jobs/" + "0" * 32)
        self.assertEqual((r.status, r.code), (404, "no_such_job"))
        r = ui.request("GET", "/api/jobs/demo")
        self.assertEqual((r.status, r.code), (404, "no_demo"), "no demo output is configured here")
        self.assertEqual(ui.request("POST", "/api/jobs/" + "0" * 32 + "/cancel").status, 404)
        self.assertEqual(ui.request("DELETE", "/api/jobs/" + "0" * 32).status, 404)

    def test_frame_urls_only_accept_the_strict_name_pattern(self):
        make_demo(self.tmp / "demo")
        ui = self.make_ui(demo_dir=self.tmp / "demo")
        (self.tmp / "secret.png").write_bytes(b"not for you")
        base = "/api/jobs/demo/frames"
        for path in (f"{base}/noisy/..%5C..%5Csecret.png", f"{base}/noisy/../../secret.png", f"{base}/noisy/noisy_0001.png%2e%2e", f"{base}/noisy/noisy_0001.png%00",
                     f"{base}/denoised/noisy_0001.png", f"{base}/noisy/denoised_0001.png", f"{base}/noisy/noisy_1.png", f"{base}/noisy/noisy_0001.PNG", f"{base}/noisy/noisy_0001.png/",
                     f"{base}/other/noisy_0001.png", f"{base}/noisy/noisy_000001.png", f"{base}/noisy/noisy_abcd.png", f"{base}/compare/compare_0001.png",
                     f"{base}/noisy/%2e%2e%2fnoisy_0001.png", f"{base}/noisy/noisy_0001.pngx"):
            with self.subTest(path=path):
                self.assertEqual(ui.request("GET", path).status, 404)
        self.assertEqual(ui.request("GET", f"{base}/noisy/noisy_0001.png").status, 200)
        self.assertEqual(ui.request("GET", f"{base}/noisy/noisy_0001.png?x=1").status, 200, "a query string is not part of the name")
        self.assertEqual(ui.request("GET", f"{base}/denoised/denoised_0003.png").status, 200)

    def test_file_names_are_shown_as_data_never_used_as_paths_and_never_executed(self):
        ui = self.make_ui(stand_in=True)
        names = ['<img src=x onerror=alert(1)>.zip', 'x"y<b>\'.zip', "\u00fcn\u00ef-\u4e2d\u6587 \U0001F600.zip", "..\\..\\..\\Windows\\system32\\evil.zip", "a;b&c|d`e$(calc).zip"]
        shown = {}
        for name in names:
            with self.subTest(name=name):
                r = ui.upload(sequence_zip(), name, {})
                self.assertEqual(r.status, 202, r.body)
                self.assertEqual(r.headers["content-type"], "application/json; charset=utf-8")
                self.assertEqual(r.headers["x-content-type-options"], "nosniff")
                self.assertTrue(r.body.isascii(), "JSON is ASCII-escaped: no raw markup or non-ASCII bytes in the answer")
                job = r.json()["job"]
                shown[name] = job["name"]
                self.assertRegex(r.json()["job_id"], r"^[0-9a-f]{32}$")
                self.assertTrue((ui.jobs_dir / r.json()["job_id"]).exists(), "the folder is named after the job id, never after the client's name")
                self.assertEqual(job["kind"], "zip")
                ui.wait_for(r.json()["job_id"], states=ALL_STATES)
        self.assertEqual(shown[names[0]], names[0])
        self.assertEqual(shown[names[1]], names[1])
        self.assertEqual(shown[names[2]], names[2])
        self.assertEqual(shown[names[3]], "evil.zip")
        self.assertEqual(sorted(p.name for p in ui.jobs_dir.iterdir() if not re.fullmatch(r"[0-9a-f]{32}", p.name)), [])
        for r in (ui.request("GET", "/api/jobs"), ui.request("GET", "/api/health")):
            self.assertEqual(r.headers["content-type"], "application/json; charset=utf-8")
            self.assertEqual(r.headers["x-content-type-options"], "nosniff")

    def test_the_demo_endpoints_serve_frames_downloads_and_conditional_requests(self):
        panels = make_demo(self.tmp / "demo", noisy="mixed")
        ui = self.make_ui(demo_dir=self.tmp / "demo")
        status, demo = ui.get_json("/api/demo")
        self.assertEqual((status, demo["available"]), (200, True))
        job = demo["job"]
        self.assertEqual((job["id"], job["kind"], job["state"], job["stage"], job["deletable"], job["cancellable"]), ("demo", "demo", "done", "done", False, False))
        self.assertEqual((job["frames"]["labels"], job["frames"]["width"], job["frames"]["height"], job["frames"]["noisy"], job["frames"]["denoised"]), ([1, 2, 3], 32, 24, True, True))
        self.assertEqual(job["artifacts"], {"exrs": True, "pngs": True, "video": "compare.gif", "report": True, "passes": False})
        self.assertEqual((job["report"]["status"], job["report"]["history_resets"]), ("ok", [{"frame": 3, "reason": "camera_change"}]))
        self.assertEqual(ui.get_json("/api/jobs/demo")[1]["name"], f"Demo: demo")
        base = "/api/jobs/demo/frames"
        r = ui.request("GET", f"{base}/denoised/denoised_0002.png")
        self.assertEqual((r.status, r.headers["content-type"]), (200, "image/png"))
        self.assertTrue(np.array_equal(png_array(r.body), panels[2][1]))
        self.assertTrue(np.array_equal(png_array(ui.request("GET", f"{base}/noisy/noisy_0001.png").body), panels[1][0]), "a real noisy file")
        derived = ui.request("GET", f"{base}/noisy/noisy_0003.png")
        self.assertEqual(derived.status, 200)
        self.assertTrue(np.array_equal(png_array(derived.body), panels[3][0]), "cut out of compare_0003.png")
        self.assertEqual(ui.request("GET", f"{base}/denoised/noisy_0001.png").status, 404)
        self.assertEqual(ui.request("GET", f"{base}/compare/compare_0001.png").status, 404, "frame 1 has no compare image in this fixture")
        etag = r.headers["etag"]
        again = ui.request("GET", f"{base}/denoised/denoised_0002.png", headers={"If-None-Match": etag})
        self.assertEqual((again.status, again.body), (304, b""))
        self.assertEqual(ui.request("GET", f"{base}/denoised/denoised_0002.png", headers={"If-None-Match": '"other"'}).status, 200)
        report = ui.request("GET", "/api/jobs/demo/download/report")
        self.assertEqual(report.status, 200)
        self.assertIn('attachment; filename="luminart_demo_report.json"', report.headers["content-disposition"])
        self.assertEqual(json.loads(report.body)["frames"], 3)
        video = ui.request("GET", "/api/jobs/demo/download/video")
        self.assertEqual((video.status, video.headers["content-type"]), (200, "image/gif"))
        self.assertTrue(video.body.startswith(b"GIF8"))
        for artifact, ext in (("pngs", "png"), ("exrs", "exr")):
            z = ui.request("GET", f"/api/jobs/demo/download/{artifact}")
            self.assertEqual((z.status, z.headers["content-type"]), (200, "application/zip"))
            self.assertIn(f'filename="luminart_demo_{artifact}.zip"', z.headers["content-disposition"])
            with zipfile.ZipFile(io.BytesIO(z.body)) as zf:
                self.assertIsNone(zf.testzip())
                self.assertEqual(zf.namelist(), [f"denoised_000{i}.{ext}" for i in (1, 2, 3)])
                if ext == "exr":
                    self.assertEqual(zf.read("denoised_0002.exr"), (self.tmp / "demo" / "denoised_0002.exr").read_bytes())
        self.assertEqual(ui.request("GET", "/api/jobs/demo/download/passes").status, 404)
        self.assertEqual(ui.request("GET", "/api/jobs/demo/download/other").status, 404)
        self.assertEqual(ui.request("GET", "/api/jobs/demo/events").status, 404)
        for method in ("POST", "DELETE"):
            suffix = "/cancel" if method == "POST" else ""
            r = ui.request(method, "/api/jobs/demo" + suffix)
            self.assertEqual(r.status, 409, method)
        self.assertEqual(ui.request("GET", "/api/jobs/demo").status, 200, "still there")

    def test_the_demo_works_when_only_compare_images_exist_and_degrades_when_there_are_no_1spp_images(self):
        panels = make_demo(self.tmp / "old", noisy="compare", gif=False, exr=False)
        make_demo(self.tmp / "bare", noisy="none", gif=False, exr=False)
        old = self.make_ui(demo_dir=self.tmp / "old")
        job = old.get_json("/api/demo")[1]["job"]
        self.assertTrue(job["frames"]["noisy"] and job["frames"]["compare"])
        self.assertEqual(job["artifacts"]["video"], None)
        self.assertTrue(np.array_equal(png_array(old.request("GET", "/api/jobs/demo/frames/noisy/noisy_0001.png").body), panels[1][0]))
        self.assertEqual(old.request("GET", "/api/jobs/demo/download/video").status, 404)
        self.assertEqual(old.request("GET", "/api/jobs/demo/download/exrs").status, 404)
        bare = self.make_ui(demo_dir=self.tmp / "bare")
        job = bare.get_json("/api/demo")[1]["job"]
        self.assertEqual((job["frames"]["noisy"], job["frames"]["denoised"]), (False, True))
        self.assertEqual(bare.request("GET", "/api/jobs/demo/frames/noisy/noisy_0001.png").status, 404)
        nothing = self.make_ui(demo_dir=self.tmp / "empty_folder")
        self.assertEqual(nothing.get_json("/api/demo")[1]["available"], False)
        self.assertIn("reason", nothing.get_json("/api/demo")[1])

    def test_health_reports_presets_limits_tools_demo_and_the_active_job(self):
        make_demo(self.tmp / "demo")
        ui = self.make_ui(demo_dir=self.tmp / "demo", max_queue=3, max_upload_mb=7, job_ttl_hours=5)
        status, health = ui.get_json("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual((health["ok"], health["version"]), (True, W.VERSION))
        self.assertEqual(set(health["presets"]), {"512", "720p", "1080p"})
        for name, (w, h, graph) in S.PRESETS.items():
            p = health["presets"][name]
            self.assertEqual((p["width"], p["height"], p["graph"], p["graph_present"]), (w, h, graph, (ROOT / "checkpoints" / graph).is_file()))
            self.assertGreater(p["vram_gb"], 0)
            self.assertGreater(p["fps"], 0)
        self.assertIn("4.4 GB", health["presets"]["1080p"]["warning"])
        self.assertEqual(health["limits"], {"max_upload_mb": 7, "max_unzip_mb": 2048, "job_ttl_hours": 5, "max_queue": 3, "autoexec_allowed": True})
        self.assertFalse(health["gpu"]["checked"], "the GPU probe is off here")
        self.assertEqual(set(health["ffmpeg"]), {"present", "path"})
        self.assertEqual(set(health["blender"]), {"present", "path", "version"})
        self.assertEqual(health["demo"], {"available": True, "name": "demo", "frames": 3})
        self.assertEqual((health["active_job"], health["queue_length"]), (None, 0))
        self.assertEqual(health["server"], {"host": "127.0.0.1", "port": ui.port, "loopback": True})

    def test_the_job_list_starts_empty_and_lists_newest_first_without_reports(self):
        ui = self.make_ui(stand_in=True)
        self.assertEqual(ui.get_json("/api/jobs"), (200, {"jobs": []}))
        first = ui.submit(sequence_zip(), "fast.zip")
        ui.wait_for(first, states=ALL_STATES)
        second = ui.submit(sequence_zip(), "fast.zip")
        ui.wait_for(second, states=ALL_STATES)
        jobs = ui.get_json("/api/jobs")[1]["jobs"]
        self.assertEqual([j["id"] for j in jobs], [second, first])
        self.assertTrue(all(j["report"] is None for j in jobs), "the list is light: the report comes with the single job")
        self.assertIsNotNone(ui.get_json(f"/api/jobs/{first}")[1]["report"])


# =========================================================================== #
# C) the queue, SSE, cancel, TTL (stand-in child processes, no GPU)
# =========================================================================== #
class TestQueueAndCancel(UIMixin, unittest.TestCase):
    def test_a_job_streams_snapshot_state_progress_and_log_events_in_order_and_replays_after_last_event_id(self):
        ui = self.make_ui(stand_in=True)
        r = ui.upload(sequence_zip(), "steady.zip", {})
        self.assertEqual(r.status, 202, r.body)
        body = r.json()
        job_id = body["job_id"]
        self.assertIn(body["job"]["state"], ("queued", "running"))
        self.assertEqual((body["job"]["kind"], body["job"]["stages"]), ("zip", ["preparing", "denoising", "packaging"]))
        self.assertEqual(body["job"]["settings"]["resolution"], "auto")
        events = ui.sse(job_id)
        types = [t for _, t, _ in events]
        self.assertEqual((types[0], types[-1]), ("snapshot", "end"))
        self.assertEqual(events[-1][2], {"state": "done"})
        self.assertEqual((events[0][2]["id"], events[0][2]["kind"], events[0][2]["report"]), (job_id, "zip", None))
        ids = [i for i, t, _ in events if t != "snapshot"]
        self.assertEqual(ids, sorted(set(ids)), "event ids strictly increase")
        steps = [(d["state"], d["stage"]) for _, t, d in events if t == "state"]
        wanted = [("running", "preparing"), ("running", "denoising"), ("running", "packaging"), ("done", "done")]
        it = iter(steps)
        self.assertTrue(all(any(step == s for s in it) for step in wanted), steps)       # the wanted steps occur, in this order
        progress = [d for _, t, d in events if t == "progress" and d["stage"] == "denoising" and d["total"] == 3]
        self.assertEqual([p["frame"] for p in progress if p["frame"] > 0], [1, 2, 3])
        self.assertEqual([round(p["fraction"], 3) for p in progress if p["frame"] > 0], [0.333, 0.667, 1.0])
        self.assertTrue(all(p["eta_seconds"] is not None for p in progress if p["frame"] > 0))
        logs = [d for _, t, d in events if t == "log"]
        self.assertEqual([d["i"] for d in logs], list(range(1, len(logs) + 1)))
        text = "\n".join(d["line"] for d in logs)
        self.assertIn("denoise_seq: 3 frame(s) 512x512", text)
        self.assertIn("[ 2/3] frame 2: engine 9.0 ms, wall 20 ms", text)
        job = ui.get_json(f"/api/jobs/{job_id}")[1]
        self.assertEqual((job["state"], job["stage"], job["queue_position"], job["error"]), ("done", "done", 0, None))
        self.assertEqual((job["report"]["status"], job["frames"]["labels"], job["frames"]["noisy"], job["frames"]["denoised"]), ("ok", [1, 2, 3], True, True))
        self.assertEqual(job["artifacts"], {"exrs": True, "pngs": True, "video": None, "report": True, "passes": False})
        self.assertEqual((job["deletable"], job["cancellable"], job["progress"]["fraction"]), (True, False, 1.0))
        self.assertTrue(job["started_at"] and job["finished_at"] and job["finished_at"] >= job["started_at"] >= job["created_at"])
        mid = ids[len(ids) // 2]
        replay = ui.sse(job_id, last_id=mid)
        self.assertEqual(replay[0][1], "snapshot")
        self.assertEqual([(i, t, d) for i, t, d in replay if t != "snapshot"], [(i, t, d) for i, t, d in events if t != "snapshot" and i > mid])
        polled = ui.get_json(f"/api/jobs/{job_id}?since={mid}")[1]
        self.assertEqual([(e["id"], e["type"], e["data"]) for e in polled["events"]], [(i, t, d) for i, t, d in events if t != "snapshot" and i > mid])
        self.assertEqual(ui.get_json(f"/api/jobs/{job_id}?since=999999")[1]["events"], [])
        self.assertEqual(ui.request("GET", f"/api/jobs/{job_id}?since=abc").status, 400)
        self.assertNotIn("events", ui.get_json(f"/api/jobs/{job_id}")[1])

    def test_the_frames_and_downloads_of_a_finished_job_are_served_from_its_output_folder(self):
        ui = self.make_ui(stand_in=True)
        job_id = ui.submit(sequence_zip(), "fast.zip")
        ui.wait_for(job_id, states=("done",))
        for kind in ("denoised", "noisy"):
            r = ui.request("GET", f"/api/jobs/{job_id}/frames/{kind}/{kind}_0002.png")
            self.assertEqual((r.status, r.headers["content-type"], Image.open(io.BytesIO(r.body)).size), (200, "image/png", (8, 8)))
        self.assertEqual(ui.request("GET", f"/api/jobs/{job_id}/frames/compare/compare_0002.png").status, 404)
        for artifact, members in (("pngs", ["denoised_0001.png", "denoised_0002.png", "denoised_0003.png"]), ("exrs", ["denoised_0001.exr", "denoised_0002.exr", "denoised_0003.exr"])):
            z = ui.request("GET", f"/api/jobs/{job_id}/download/{artifact}")
            self.assertIn(f'luminart_{job_id[:8]}_{artifact}.zip', z.headers["content-disposition"])
            with zipfile.ZipFile(io.BytesIO(z.body)) as zf:
                self.assertEqual((zf.testzip(), zf.namelist()), (None, members))
        self.assertEqual(ui.request("GET", f"/api/jobs/{job_id}/download/video").status, 404)
        self.assertEqual(ui.request("GET", f"/api/jobs/{job_id}/download/passes").status, 404)
        report = ui.request("GET", f"/api/jobs/{job_id}/download/report")
        self.assertEqual(report.status, 200)
        self.assertIn(b"NaN", report.body, "the download is the file exactly as written")

    def test_report_values_that_json_cannot_hold_reach_the_browser_as_null(self):
        ui = self.make_ui(stand_in=True)
        job_id = ui.submit(sequence_zip(), "fast.zip")
        ui.wait_for(job_id, states=("done",))
        for path in (f"/api/jobs/{job_id}", "/api/jobs"):
            text = ui.request("GET", path).body.decode("utf-8")
            self.assertNotIn("NaN", text)
            self.assertNotIn("Infinity", text)
            json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        stability = ui.get_json(f"/api/jobs/{job_id}")[1]["report"]["stability"]
        self.assertEqual(stability, {"min_raw_radiance": None, "max_written_radiance": None})

    def test_jobs_run_one_at_a_time_in_order_and_the_queue_limit_is_enforced(self):
        ui = self.make_ui(stand_in=True, max_queue=2)
        a = ui.submit(sequence_zip(), "slow.zip")
        ui.wait_for(a, stage="denoising")
        r = ui.upload(sequence_zip(), "fast.zip", {})
        self.assertEqual(r.status, 202)
        b = r.json()["job_id"]
        self.assertEqual((r.json()["job"]["state"], r.json()["job"]["queue_position"]), ("queued", 1))
        health = ui.get_json("/api/health")[1]
        self.assertEqual((health["active_job"]["id"], health["active_job"]["state"], health["queue_length"]), (a, "running", 1))
        self.assertEqual(ui.get_json(f"/api/jobs/{b}")[1]["state"], "queued")
        third = ui.upload(sequence_zip(), "fast.zip", {})
        self.assertEqual((third.status, third.code), (429, "queue_full"))
        self.assertEqual([j["id"] for j in ui.get_json("/api/jobs")[1]["jobs"]], [b, a])
        ui.request("POST", f"/api/jobs/{a}/cancel")
        self.assertEqual(ui.wait_for(b, states=("done",))["state"], "done", "the queued job runs once the first one is gone")
        self.assertEqual(ui.wait_for(a, states=ALL_STATES)["state"], "cancelled")

    def test_cancelling_a_queued_job_removes_it_from_the_queue_renumbers_the_rest_and_deletes_its_folder(self):
        ui = self.make_ui(stand_in=True, max_queue=3)
        a = ui.submit(sequence_zip(), "slow.zip")
        ui.wait_for(a, stage="denoising")
        b, c = ui.submit(sequence_zip(), "fast.zip"), ui.submit(sequence_zip(), "fast.zip")
        self.assertEqual([ui.get_json(f"/api/jobs/{j}")[1]["queue_position"] for j in (b, c)], [1, 2])
        self.assertEqual(ui.job_dirs(), sorted([a, b, c]))
        r = ui.request("POST", f"/api/jobs/{b}/cancel")
        self.assertEqual((r.status, r.json()["state"], r.json()["queue_position"]), (200, "cancelled", 0))
        self.assertEqual(ui.get_json(f"/api/jobs/{c}")[1]["queue_position"], 1)
        self.assertEqual(ui.job_dirs(), sorted([a, c]), "the cancelled job's folder is gone, the others are untouched")
        self.assertEqual(ui.get_json("/api/health")[1]["queue_length"], 1)
        end = [t for _, t, _ in ui.sse(b)][-1]
        self.assertEqual(end, "end")

    def test_cancelling_a_running_job_kills_the_whole_process_tree_and_removes_its_folder(self):
        ui = self.make_ui(stand_in=True, max_queue=3)
        a = ui.submit(sequence_zip(), "tree.zip")
        follower = ui.submit(sequence_zip(), "fast.zip")
        deadline = time.time() + 40
        while time.time() < deadline and not ui.heartbeat.exists():
            time.sleep(0.05)
        self.assertTrue(ui.heartbeat.exists(), "the grandchild of the stand-in started")
        self.assertEqual(ui.get_json(f"/api/jobs/{a}")[1]["stage"], "denoising")
        first = ui.heartbeat.stat().st_mtime_ns
        time.sleep(0.5)
        self.assertGreater(ui.heartbeat.stat().st_mtime_ns, first, "the grandchild is alive and beating")
        r = ui.request("POST", f"/api/jobs/{a}/cancel")
        self.assertEqual((r.status, r.json()["state"], r.json()["stage"]), (200, "cancelled", "cancelled"))
        stopped = ui.heartbeat.stat().st_mtime_ns
        time.sleep(1.2)
        self.assertEqual(ui.heartbeat.stat().st_mtime_ns, stopped, "the grandchild is dead too: the whole tree was killed")
        self.assertNotIn(a, ui.job_dirs())
        self.assertEqual(ui.wait_for(follower, states=("done",))["state"], "done", "the next queued job started")
        d = ui.request("DELETE", f"/api/jobs/{a}")
        self.assertEqual((d.status, d.json()["deleted"]), (200, True))
        self.assertEqual(ui.request("GET", f"/api/jobs/{a}").status, 404)
        self.assertEqual(ui.request("POST", f"/api/jobs/{a}/cancel").status, 404)

    def test_posix_kill_signals_the_process_group(self):
        proc = mock.Mock(pid=1234, **{"poll.return_value": None})
        with mock.patch.object(W.os, "name", "posix"), mock.patch.object(W.os, "getpgid", return_value=5678, create=True) as group, \
                mock.patch.object(W.os, "killpg", create=True) as kill, mock.patch.object(W.signal, "SIGKILL", 9, create=True):
            W.kill_tree(proc)
        group.assert_called_once_with(proc.pid)
        kill.assert_called_once_with(5678, 9)
        proc.kill.assert_not_called()

    def test_posix_kill_falls_back_to_the_child_when_group_signal_fails(self):
        for error in (ProcessLookupError, PermissionError):
            with self.subTest(error=error):
                proc = mock.Mock(pid=1234, **{"poll.return_value": None})
                with mock.patch.object(W.os, "name", "posix"), mock.patch.object(W.os, "getpgid", return_value=5678, create=True), \
                    mock.patch.object(W.os, "killpg", side_effect=error, create=True), mock.patch.object(W.signal, "SIGKILL", 9, create=True):
                    W.kill_tree(proc)
                proc.kill.assert_called_once_with()

    def test_cancel_and_delete_are_refused_in_the_wrong_state(self):
        ui = self.make_ui(stand_in=True)
        slow = ui.submit(sequence_zip(), "slow.zip")
        ui.wait_for(slow, stage="denoising")
        r = ui.request("DELETE", f"/api/jobs/{slow}")
        self.assertEqual((r.status, r.code), (409, "not_deletable"))
        self.assertIn(slow, ui.job_dirs(), "a running job is not touched")
        ui.request("POST", f"/api/jobs/{slow}/cancel")
        fast = ui.submit(sequence_zip(), "fast.zip")
        ui.wait_for(fast, states=("done",))
        r = ui.request("POST", f"/api/jobs/{fast}/cancel")
        self.assertEqual((r.status, r.code), (409, "not_cancellable"))
        self.assertEqual(ui.get_json(f"/api/jobs/{fast}")[1]["state"], "done")
        r = ui.request("DELETE", f"/api/jobs/{fast}")
        self.assertEqual((r.status, r.json()), (200, {"deleted": True, "files_removed": True}))
        self.assertNotIn(fast, ui.job_dirs())
        self.assertEqual(ui.request("DELETE", f"/api/jobs/{fast}").status, 404)

    def test_a_failing_child_fails_the_job_with_its_own_message_and_frees_the_inputs(self):
        ui = self.make_ui(stand_in=True)
        job_id = ui.submit(sequence_zip(), "fail.zip")
        job = ui.wait_for(job_id, states=ALL_STATES)
        self.assertEqual((job["state"], job["stage"], job["error"], job["deletable"], job["cancellable"]), ("failed", "failed", "boom", True, False))
        self.assertIsNone(job["report"])
        self.assertFalse((ui.jobs_dir / job_id / "input").exists(), "the unpacked passes are freed")
        self.assertFalse((ui.jobs_dir / job_id / "upload.zip").exists())
        self.assertEqual([t for _, t, _ in ui.sse(job_id)][-1], "end")
        self.assertEqual(ui.request("DELETE", f"/api/jobs/{job_id}").status, 200)

    def test_a_zip_of_the_wrong_size_fails_with_the_static_graph_message_before_anything_runs(self):
        ui = self.make_ui(stand_in=True)
        job_id = ui.submit(sequence_zip(h=24, w=32), "fast.zip")
        job = ui.wait_for(job_id, states=ALL_STATES)
        self.assertEqual(job["state"], "failed")
        self.assertIn("32x24", job["error"])
        self.assertIn("static graphs", job["error"])
        self.assertIn("never resized", job["error"])
        self.assertFalse(ui.heartbeat.exists())
        self.assertEqual(ui.wait_for(ui.submit(sequence_zip(), "fast.zip"), states=ALL_STATES)["state"], "done", "the failure did not wedge the queue")

    def test_a_chosen_resolution_that_does_not_match_the_frames_and_unknown_cut_frames_fail_clearly(self):
        ui = self.make_ui(stand_in=True)
        job = ui.wait_for(ui.submit(sequence_zip(), "fast.zip", {"resolution": "720p"}), states=ALL_STATES)
        self.assertEqual(job["state"], "failed")
        self.assertIn("512", job["error"])
        self.assertIn("720p", job["error"])
        job = ui.wait_for(ui.submit(sequence_zip(), "fast.zip", {"cut_frames": "7"}), states=ALL_STATES)
        self.assertEqual(job["state"], "failed")
        self.assertIn("not frames of this sequence", job["error"])
        ok = ui.wait_for(ui.submit(sequence_zip(), "fast.zip", {"resolution": "512", "cut_frames": "1", "spatial_only": True, "sky_history": "keep"}), states=ALL_STATES)
        self.assertEqual(ok["state"], "done")
        self.assertEqual((ok["settings"]["resolution"], ok["settings"]["cut_frames"], ok["settings"]["spatial_only"], ok["settings"]["sky_history"]), ("512", "1", True, "keep"))

    def test_a_zip_whose_limit_shrinks_before_the_job_starts_fails_with_the_limit_in_the_message(self):
        ui = self.make_ui(stand_in=True, max_queue=3)
        blocker = ui.submit(sequence_zip(), "slow.zip")
        ui.wait_for(blocker, stage="denoising")
        queued = ui.submit(sequence_zip(), "fast.zip")                      # accepted under the normal limit ...
        ui.cfg.max_unzip_mb = 0.0001                                        # ... the limit shrinks while it waits
        ui.request("POST", f"/api/jobs/{blocker}/cancel")
        job = ui.wait_for(queued, states=ALL_STATES)
        self.assertEqual(job["state"], "failed")
        self.assertIn("limit", job["error"])
        self.assertFalse((ui.jobs_dir / queued / "input").exists(), "nothing was unpacked")

    def test_finished_jobs_expire_after_the_ttl_but_running_ones_never_do(self):
        ui = self.make_ui(stand_in=True, max_queue=3, job_ttl_hours=1)
        done = ui.submit(sequence_zip(), "fast.zip")
        ui.wait_for(done, states=("done",))
        failed = ui.submit(sequence_zip(), "fail.zip")
        ui.wait_for(failed, states=("failed",))
        running = ui.submit(sequence_zip(), "slow.zip")
        ui.wait_for(running, stage="denoising")
        manager = ui.srv.manager
        self.assertEqual(manager.clean_expired(now=time.time() + 30 * 60), 0, "not yet old enough")
        self.assertEqual(manager.clean_expired(now=time.time() + 3 * 3600), 2)
        self.assertEqual(ui.job_dirs(), [running])
        for gone in (done, failed):
            self.assertEqual(ui.request("GET", f"/api/jobs/{gone}").status, 404)
        self.assertEqual(ui.get_json(f"/api/jobs/{running}")[1]["state"], "running")
        keep = self.make_ui(stand_in=True, job_ttl_hours=0)
        kept = keep.submit(sequence_zip(), "fast.zip")
        keep.wait_for(kept, states=("done",))
        self.assertEqual(keep.srv.manager.clean_expired(now=time.time() + 10 ** 7), 0, "a TTL of 0 keeps finished jobs")

    def test_a_server_started_after_a_crash_removes_the_old_marked_folders_only(self):
        jobs = self.tmp / "ui1" / "jobs"
        jobs.mkdir(parents=True)
        old = time.time() - 3 * 86400
        stale, other = jobs / uuid.uuid4().hex, jobs / "somebody_elses_folder"
        for d in (stale, other):
            d.mkdir()
            (d / "x.txt").write_text("x")
        marker = stale / W.MARKER
        marker.write_text("{}")
        os.utime(marker, (old, old))
        self.make_ui(stand_in=True)
        self.assertFalse(stale.exists())
        self.assertTrue(other.exists())

    def test_the_job_folder_is_removed_only_when_it_is_a_marked_child_of_the_jobs_root(self):
        ui = self.make_ui(stand_in=True)
        job_id = ui.submit(sequence_zip(), "fast.zip")
        ui.wait_for(job_id, states=("done",))
        job = ui.srv.manager.get(job_id)
        outside = self.tmp / "precious"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep")
        job.dir = outside                                                   # as if a bug pointed the job at a folder that is not ours
        self.assertFalse(ui.srv.manager._discard_dir(job))
        self.assertTrue((outside / "keep.txt").exists())
        job.dir = ui.jobs_dir / "not_marked"
        job.dir.mkdir()
        self.assertFalse(ui.srv.manager._discard_dir(job))
        self.assertTrue(job.dir.exists())


class TestHostProbe(UIMixin, unittest.TestCase):
    """The GPU / Blender probe is a child process that imports torch (seconds, or much longer on a stuck CUDA initialisation): stopping the server must stop it too."""

    SLOW_PROBE = "import time\nprint('{}', flush=True)\ntime.sleep(300)\n"

    def test_stopping_the_server_kills_a_probe_that_is_still_running_and_starts_no_other(self):
        cfg = W.UIConfig(port=0, jobs_dir=self.tmp / "jobs", probe=True)
        with mock.patch.object(W, "PROBE_CODE", self.SLOW_PROBE), mock.patch.object(W, "default_demo_dir", return_value=None):
            srv = W.create_server(cfg)                                     # starts the probe thread, whose child sleeps for five minutes
            end = time.time() + 30
            while srv.probe._proc is None and time.time() < end:
                time.sleep(0.05)
            proc = srv.probe._proc
            self.assertIsNotNone(proc, "the probe never started its child")
            self.addCleanup(W.kill_tree, proc)                             # whatever the assertions below say, the sleeping child must not outlive the test
            self.assertIsNone(proc.poll(), "the probe child should be running")
            srv.close_all()
            proc.wait(timeout=20)                                          # killed by the server's shutdown (it would sleep for 300 s otherwise)
            self.assertIsNotNone(proc.poll())
            end = time.time() + 20
            while srv.probe._proc is not None and time.time() < end:       # the probe thread has noticed and ended
                time.sleep(0.05)
            self.assertIsNone(srv.probe._proc)
            srv.probe.run()                                                # a probe asked to run after the shutdown starts nothing
            self.assertIsNone(srv.probe._proc)
            self.assertFalse(srv.probe.gpu["checked"], "a stopped probe must not report a GPU it never looked at")


# =========================================================================== #
# D) the page
# =========================================================================== #
JS_REGEX_AFTER = set("(,=:[!&|?{};+-*%<>~^")
JS_WORDS_BEFORE_REGEX = {"return", "typeof", "case", "in", "of", "new", "delete", "void", "throw", "await", "yield", "else", "do", "instanceof"}
OPENER = {")": "(", "]": "[", "}": "{"}


def scan_js(src):
    """A small JavaScript scanner for the checks below (Node is not required): -> (errors, source without comments, source with comments removed AND strings / templates /
    regex bodies blanked). It tracks line / block comments, '..' and ".." strings, template literals with nested ${...}, regular-expression literals and the (), [], {} balance.
    It is no parser: it catches unbalanced brackets and unterminated strings / templates / comments, which is what an unfinished edit leaves behind."""
    n, st = len(src), {"i": 0, "line": 1}
    errors, nc, code = [], [], []

    def err(msg):
        errors.append(f"line {st['line']}: {msg}")

    def string(quote):
        i0, j, ok = st["i"], st["i"] + 1, False
        while j < n:
            ch = src[j]
            if ch == "\\":
                st["line"] += src[j + 1:j + 2] == "\n"
                j += 2
                continue
            if ch == quote:
                ok = True
                break
            if ch == "\n":
                break
            j += 1
        if not ok:
            err("unterminated string literal")
        end = j + 1 if ok else j
        raw = src[i0:end]
        nc.append(raw)
        code.append(quote + " " * (len(raw) - 2) + quote if ok else " " * len(raw))
        st["i"] = end

    def regex():
        i0, j, in_class, ok = st["i"], st["i"] + 1, False, False
        while j < n:
            ch = src[j]
            if ch == "\\":
                j += 2
                continue
            if ch == "\n":
                break
            if in_class:
                in_class = ch != "]"
            elif ch == "[":
                in_class = True
            elif ch == "/":
                ok = True
                break
            j += 1
        if not ok:
            err("unterminated regular expression literal")
            end = j
        else:
            end = j + 1
            while end < n and src[end].isalpha():
                end += 1
        raw = src[i0:end]
        nc.append(raw)
        code.append("/" + " " * max(0, len(raw) - 2) + "/" if ok else " " * len(raw))
        st["i"] = end

    def template():
        start = st["line"]
        st["i"] += 1
        nc.append("`")
        code.append("`")
        while st["i"] < n:
            c = src[st["i"]]
            if c == "\\":
                piece = src[st["i"]:st["i"] + 2]
                st["line"] += piece.count("\n")
                nc.append(piece)
                code.append(" " * len(piece))
                st["i"] += 2
            elif c == "`":
                nc.append("`")
                code.append("`")
                st["i"] += 1
                return
            elif c == "$" and src[st["i"] + 1:st["i"] + 2] == "{":
                nc.append("${")
                code.append("${")
                st["i"] += 2
                scan_block("}")
                nc.append("}")
                code.append("}")
            else:
                st["line"] += c == "\n"
                nc.append(c)
                code.append(c if c == "\n" else " ")
                st["i"] += 1
        errors.append(f"line {start}: unterminated template literal")

    def scan_block(closer):
        stack, prev = [], ""
        while st["i"] < n:
            i, c = st["i"], src[st["i"]]
            nxt = src[i + 1] if i + 1 < n else ""
            if c == "\n":
                st["line"] += 1
                nc.append(c)
                code.append(c)
                st["i"] += 1
            elif c in " \t\r":
                nc.append(c)
                code.append(c)
                st["i"] += 1
            elif c == "/" and nxt == "/":
                j = src.find("\n", i)
                st["i"] = n if j < 0 else j
            elif c == "/" and nxt == "*":
                j = src.find("*/", i + 2)
                if j < 0:
                    err("unterminated block comment")
                    st["i"] = n
                else:
                    lines = src.count("\n", i, j)
                    st["line"] += lines
                    nc.append(" " + "\n" * lines)
                    code.append(" " + "\n" * lines)
                    st["i"] = j + 2
            elif c in "'\"":
                string(c)
                prev = "str"
            elif c == "`":
                template()
                prev = "str"
            elif c == "/":
                if prev == "" or (len(prev) == 1 and prev in JS_REGEX_AFTER) or (prev.startswith("word:") and prev[5:] in JS_WORDS_BEFORE_REGEX):
                    regex()
                    prev = "str"
                else:
                    nc.append(c)
                    code.append(c)
                    st["i"] += 1
                    prev = c
            elif c in "([{":
                stack.append((")]}"["([{".index(c)], st["line"]))
                nc.append(c)
                code.append(c)
                st["i"] += 1
                prev = c
            elif c in ")]}":
                if not stack:
                    if closer == "}" and c == "}":
                        st["i"] += 1
                        return
                    err(f"unbalanced {c!r}")
                elif stack[-1][0] != c:
                    err(f"{c!r} closes the {stack[-1][0]!r} opened at line {stack[-1][1]}")
                    stack.pop()
                else:
                    stack.pop()
                nc.append(c)
                code.append(c)
                st["i"] += 1
                prev = ")" if c != "}" else "}"
            elif c.isalnum() or c in "_$":
                j = i
                while j < n and (src[j].isalnum() or src[j] in "_$"):
                    j += 1
                word = src[i:j]
                nc.append(word)
                code.append(word)
                st["i"] = j
                prev = "word:" + word
            elif c in "+-" and nxt == c:
                nc.append(c + c)
                code.append(c + c)
                st["i"] += 2
                prev = ")"                                                   # x++ / 2 is a division
            else:
                nc.append(c)
                code.append(c)
                st["i"] += 1
                prev = c
        for opener, line in stack:
            errors.append(f"line {line}: unclosed {OPENER[opener]!r}")
        if closer == "}":
            err("unterminated template expression")

    scan_block(None)
    return errors, "".join(nc), "".join(code)


class PageParser(HTMLParser):
    """Collects what the CSP rules care about in the page: elements, attributes, ids, inline scripts / styles, external URLs."""

    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.problems, self.ids, self.scripts, self.links, self.metas, self._open = [], [], [], [], [], []
        self.text_of = {"script": "", "style": ""}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag not in self.VOID:
            self._open.append(tag)
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "style":
            self.problems.append("a <style> element")
        for name, value in attrs:
            if name == "style":
                self.problems.append(f"a style attribute on <{tag}>")
            if name.startswith("on"):
                self.problems.append(f"the {name} handler on <{tag}>")
            if name in ("src", "href", "action", "poster", "data", "formaction") and value:
                v = value.strip().lower()
                if v.startswith(("http:", "https:", "//", "javascript:", "data:text/html")) and not v.startswith("http://www.w3.org/"):
                    self.problems.append(f"{name}={value[:50]!r} on <{tag}>")
        if tag == "script":
            self.scripts.append(a)
        if tag == "link":
            self.links.append(a)
        if tag == "meta":
            self.metas.append(a)
        if tag in ("iframe", "object", "embed", "applet"):
            self.problems.append(f"an <{tag}> element")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if self._open and self._open[-1] == tag:
            self._open.pop()

    def handle_endtag(self, tag):
        if self._open and self._open[-1] == tag:
            self._open.pop()

    def handle_data(self, data):
        if self._open and self._open[-1] in self.text_of:
            self.text_of[self._open[-1]] += data


def check_page(html):
    """The CSP problems of an HTML page -> (list of problems, PageParser)."""
    p = PageParser()
    p.feed(html)
    problems = list(p.problems)
    if any(s.get("src") is None for s in p.scripts) or p.text_of["script"].strip():
        problems.append("an inline <script>")
    if p.text_of["style"].strip():
        problems.append("an inline <style>")
    return problems, p


def check_js_syntax(path):
    """node --check when Node is installed, else the scanner -> list of problems."""
    node = shutil.which("node")
    if node:
        done = subprocess.run([node, "--check", str(path)], capture_output=True, text=True, timeout=60)
        return [] if done.returncode == 0 else [done.stderr.strip()[:400]]
    return scan_js(Path(path).read_text(encoding="utf-8"))[0]


def css_problems(css):
    """Unbalanced braces / unterminated comments / external URLs of a stylesheet."""
    problems, depth, i, n = [], 0, 0, len(css)
    stripped = []
    while i < n:
        if css.startswith("/*", i):
            j = css.find("*/", i + 2)
            if j < 0:
                problems.append("unterminated comment")
                break
            i = j + 2
        elif css[i] in "'\"":
            quote, j = css[i], i + 1
            while j < n and css[j] != quote:
                j += 2 if css[j] == "\\" else 1
            stripped.append(" " * (j + 1 - i))
            i = j + 1
        else:
            stripped.append(css[i])
            i += 1
    text = "".join(stripped)
    for k, ch in enumerate(text):
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            problems.append(f"an unmatched '}}' at offset {k}")
            depth = 0
    if depth:
        problems.append(f"{depth} unclosed '{{'")
    if re.search(r"@import|https?://(?!www\.w3\.org)|//cdn", text):
        problems.append("an @import or an external URL")
    return problems


class TestStaticCheckers(unittest.TestCase):
    """The checkers that guard the page, tested on small snippets (and on real hand-written JS that happens to be installed)."""

    def test_the_js_scanner_accepts_valid_code_with_awkward_literals(self):
        good = [
            "const a = { b: [1, 2, (3 + 4) / 2], c: () => { return /ab+c\\/[/]x/gi.test('}'); } };\n",
            "const s = `a ${ x ? `b ${ y }` : '}' } c ${ {k: 1}.k } \\` d`;\nconst t = 'it\\'s' + \"say \\\"hi\\\"\";\n",
            "// a comment with 'quotes' and ( brackets\n/* block ' \" ` ( [ { */ let i = 0; i++ / 2; const r = i / 2 / 3;\n",
            "label: for (const x of y) { if (x) /re/.test(x) ; }\nconst f = function () { return [1, 2].map((v) => v * 2) }\n",
            "const re = /[\\]/]+/; const d = a / b; const e = (a) / (b);\n",
            "async function f() { await fetch('/api/jobs', { method: 'POST', headers: { 'X-LuminaRT-Token': t } }); }\n",
        ]
        for src in good:
            with self.subTest(src=src[:40]):
                self.assertEqual(scan_js(src)[0], [], src)

    def test_the_js_scanner_reports_unbalanced_brackets_and_unterminated_literals(self):
        for src, needle in (("function f() { if (x) { return 1; }\n", "unclosed '{'"), ("const a = (1 + 2));\n", "unbalanced ')'"), ("const a = [1, 2);\n", "closes"),
                            ("const s = 'abc;\nlet x = 1;\n", "unterminated string"), ("const t = `abc ${ 1 + 2 ;\n", "unterminated"), ("/* never closed\nlet a;\n", "unterminated block comment"),
                            ("const r = /abc\nlet y = 2;\n", "unterminated regular expression"), ("}\n", "unbalanced '}'"), ("foo(bar[1, {a: 2});\n", "closes")):
            with self.subTest(src=src[:30]):
                errors = scan_js(src)[0]
                self.assertTrue(any(needle in e for e in errors), (src, errors))

    def test_the_js_scanner_hides_comments_and_blanks_string_contents_in_its_two_views(self):
        errors, no_comments, code = scan_js("// innerHTML in a comment\nel.textContent = 'innerHTML in a string'; /* eval( */ run(`x ${ a.innerHTML } y`);\n")
        self.assertEqual(errors, [])
        self.assertNotIn("in a comment", no_comments)
        self.assertIn("'innerHTML in a string'", no_comments)
        self.assertEqual(code.count("innerHTML"), 1, "only the real property access remains in the code-only view")
        self.assertNotIn("eval", code)
        self.assertEqual(len(code.splitlines()), len(no_comments.splitlines()))

    def test_the_js_scanner_finds_no_problem_in_real_hand_written_javascript(self):
        found = [p for p in (ROOT / "RT" / "Lib" / "site-packages" / "werkzeug" / "debug" / "shared" / "debugger.js", ROOT / "RT" / "Lib" / "site-packages" / "torch" / "utils" / "model_dump" / "code.js",
                             ROOT / "RT" / "Lib" / "site-packages" / "imgui_bundle" / "demos_cpp" / "coi-serviceworker.js") if p.is_file()]
        if not found:
            self.skipTest("no installed JavaScript files to try the scanner on")
        for path in found:
            with self.subTest(file=path.name):
                self.assertEqual(scan_js(path.read_text(encoding="utf-8", errors="replace"))[0], [])

    def test_the_html_checker_finds_inline_scripts_styles_handlers_and_external_urls(self):
        clean = ('<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="/static/styles.css"></head><body><button id="a" class="x">ok</button>'
                 '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg><script src="/static/app.js" defer></script></body></html>')
        problems, parser = check_page(clean)
        self.assertEqual(problems, [])
        self.assertEqual(parser.ids, ["a"])
        for bad, needle in (("<script>alert(1)</script>", "inline <script>"), ("<style>a{}</style>", "<style>"), ('<p style="color:red">x</p>', "style attribute"),
                            ('<button onclick="go()">x</button>', "onclick"), ('<script src="https://cdn.example/x.js"></script>', "https://cdn"), ('<link rel="stylesheet" href="//cdn.x/a.css">', "//cdn"),
                            ('<a href="javascript:alert(1)">x</a>', "javascript:"), ('<iframe src="/x"></iframe>', "<iframe>"), ('<img src="http://evil.example/p.png">', "http://evil")):
            with self.subTest(bad=bad[:30]):
                self.assertTrue(any(needle in p for p in check_page(f"<html><body>{bad}</body></html>")[0]), bad)

    def test_the_css_checker_finds_unbalanced_braces_comments_and_external_urls(self):
        self.assertEqual(css_problems("a { color: red; } /* } */ b::after { content: '}'; } /* ok */"), [])
        self.assertEqual(css_problems("a { color: red; }\n/* } { */ b::after { content: '}{'; }\n"), [])
        self.assertTrue(css_problems("a { color: red;"))
        self.assertTrue(css_problems("a { } }"))
        self.assertTrue(css_problems("/* open"))
        self.assertTrue(css_problems("@import url(x.css);"))
        self.assertTrue(css_problems("a { background: url(https://evil.example/x.png); }"))


class TestStaticAssets(UIMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (STATIC / "index.html").read_text(encoding="utf-8")
        cls.js = (STATIC / "app.js").read_text(encoding="utf-8")
        cls.css = (STATIC / "styles.css").read_text(encoding="utf-8")
        cls.js_errors, cls.js_no_comments, cls.js_code = scan_js(cls.js)

    def test_index_html_is_csp_clean_references_the_assets_and_carries_the_token_placeholder_once(self):
        problems, p = check_page(self.html)
        self.assertEqual(problems, [])
        self.assertEqual(self.html.count(W.TOKEN_PLACEHOLDER), 1)
        tokens = [m for m in p.metas if m.get("name") == "luminart-token"]
        self.assertEqual([m.get("content") for m in tokens], [W.TOKEN_PLACEHOLDER])
        self.assertIn("/static/app.js", [s.get("src") for s in p.scripts])
        self.assertIn("/static/styles.css", [l.get("href") for l in p.links if l.get("rel") == "stylesheet"])
        self.assertEqual([s.get("src") for s in p.scripts], ["/static/app.js"], "one script, and it is ours")
        self.assertTrue(all(s.get("type") != "module" for s in p.scripts), "a classic script, no modules")

    def test_every_id_of_the_contract_exists_exactly_once_and_no_id_is_repeated(self):
        ids = check_page(self.html)[1].ids
        missing = [i for i in CONTRACT_IDS if ids.count(i) == 0]
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        self.assertEqual((missing, repeated), ([], []))

    def test_app_js_has_no_dangerous_apis_external_urls_or_inline_style_and_uses_textcontent(self):
        code, text = self.js_code, self.js_no_comments
        for pattern, why in ((r"\beval\s*\(", "eval("), (r"\bnew\s+Function\b", "new Function"), (r"\bdocument\s*\.\s*write(ln)?\b", "document.write"), (r"\binnerHTML\b", "innerHTML"),
                             (r"\binsertAdjacentHTML\b", "insertAdjacentHTML"), (r"\bouterHTML\b", "outerHTML"), (r"\bsrcdoc\b", "srcdoc"), (r"\bimportScripts\b", "importScripts"),
                             (r"\bsetTimeout\s*\(\s*['\"`]", "setTimeout with a string"), (r"\bsetInterval\s*\(\s*['\"`]", "setInterval with a string")):
            self.assertIsNone(re.search(pattern, code), f"app.js uses {why}")
        self.assertIsNone(re.search(r"setAttribute\s*\(\s*['\"]style['\"]", text), "inline style attributes are blocked by the CSP")
        self.assertIsNone(re.search(r"javascript:", text), "javascript: URLs")
        external = [u for u in re.findall(r"https?://[^\s'\"`)\\]+", text) if not u.startswith("http://www.w3.org/")]
        self.assertEqual(external, [], "no external URLs (the page works offline)")
        self.assertEqual(re.findall(r"""['"`]//[A-Za-z0-9]""", text), [], "no protocol-relative URLs")
        self.assertIn("textContent", code)
        self.assertEqual(re.findall(r"\bimport\s*[({'\"]|\bexport\s+(?:default|const|function|class)\b", code), [], "a classic script: no import / export")

    def test_app_js_speaks_the_whole_api_contract(self):
        text = self.js_no_comments
        for needle in ("/api/health", "/api/demo", "/api/jobs", "/events", "/cancel", "/frames/", "/download/", "since=", "X-LuminaRT-Token", "luminart-token", "EventSource",
                       "XMLHttpRequest", "createImageBitmap", "requestAnimationFrame", "AbortController"):
            self.assertIn(needle, text, f"app.js never mentions {needle}")
        for method in ("POST", "DELETE"):
            self.assertIn(method, text)
        for artifact in ("exrs", "pngs", "video", "report", "passes"):
            self.assertIn(artifact, text)
        for reason in ("cut", "camera_change", "gap", "nonfinite_reset", "runaway_reset"):
            self.assertIn(reason, text, f"the timeline ticks know the reset reason {reason}")
        for key in ("Space", "ArrowLeft", "ArrowRight"):
            self.assertTrue(key in text or key.lower() in text.lower(), f"keyboard shortcut {key}")

    def test_app_js_keeps_the_guards_that_only_a_real_browser_run_can_show(self):
        """No JavaScript engine is available here, so these are signatures of the fixes a review of the page found (each one misbehaved in a real browser, none shows in the
        contract above): the polling fallback when the browser gives up on the event stream, the request counter that closeStudio() resets, failed frames that playback skips, the
        health poll that must not relabel presets again and again, an inline width that hides the indeterminate bar, aborting an upload, and stale answers of a job that was left."""
        text = self.js_no_comments
        for pattern, why in (
                (r"readyState\s*===\s*EventSource\.CLOSED", "a stream the browser closed (a restarted server answers 404) must fall back to polling the status"),
                (r"if\s*\(\s*gen\s*===\s*P\.gen\s*\)\s*\{\s*P\.active\s*-=\s*1", "an aborted request of an older studio must not decrement the request count that closeStudio() reset"),
                (r"if\s*\(\s*!P\.failed\.has\(i\)\s*\)\s*\{\s*return i;", "playback skips the frames that failed to load instead of waiting for them for ever"),
                (r"opt\.dataset\.label", "the preset labels are rebuilt from the original text on every health poll"),
                (r"S\.xhr\.abort\(\)", "the Cancel button aborts a running upload"),
                (r"ctl\.signal\.aborted", "a request that was aborted after it finished decoding must not fill the cache"),
                (r"ev\.defaultPrevented", "a key that a control already used (Space on the drop zone) does not also toggle playback"),
        ):
            self.assertRegex(text, pattern, why)
        self.assertGreaterEqual(len(re.findall(r"style\.width\s*=\s*''", text)), 2, "the indeterminate bar has no inline width (an inline 0% would hide it), while uploading and while running")
        self.assertGreaterEqual(len(re.findall(r"mine\s*!==\s*S\.attach", text)), 3, "answers that arrive after the job was left (poll, final status) must be dropped")

    def test_app_js_only_looks_up_ids_that_exist_in_the_page(self):
        page_ids = set(check_page(self.html)[1].ids)
        looked_up = set(re.findall(r"getElementById\(\s*['\"]([\w-]+)['\"]", self.js_no_comments)) | set(re.findall(r"""['"]#([A-Za-z][\w-]*)['"]""", self.js_no_comments))
        created = set(re.findall(r"\.id\s*=\s*['\"]([\w-]+)['\"]", self.js_no_comments)) | set(re.findall(r"setAttribute\(\s*['\"]id['\"]\s*,\s*['\"]([\w-]+)['\"]", self.js_no_comments))
        self.assertEqual(sorted(looked_up - page_ids - created), [], "ids that app.js asks for but index.html does not have")

    def test_app_js_and_styles_css_are_syntactically_balanced(self):
        self.assertEqual(self.js_errors, [], "bracket / string / template / comment balance of app.js")
        self.assertEqual(check_js_syntax(STATIC / "app.js"), [], "node --check when Node is installed, else the scanner")
        self.assertEqual(css_problems(self.css), [])
        self.assertGreater(len(self.js.splitlines()), 100)
        self.assertGreater(len(self.css.splitlines()), 50)

    def test_the_effect_layers_the_views_and_the_telemetry_exist_once_and_decorations_never_take_pointer_events(self):
        ids = check_page(self.html)[1].ids
        self.assertEqual([i for i in FX_IDS if ids.count(i) != 1], [], "the ids of the effect layers, the three views, the telemetry and the log drawer")
        views = dict(re.findall(r'<section id="(view-\w+)"[^>]*data-state="(\w+)"', self.html))
        self.assertEqual(views, {"view-landing": "active", "view-processing": "idle", "view-results": "idle"}, "the page starts on the landing view only")
        for canvas in ("bg-canvas", "holo-canvas"):
            self.assertRegex(self.html, rf'<canvas id="{canvas}" class="fx-layer [^"]*" aria-hidden="true">', f"{canvas} is decoration: hidden from assistive technology")
        self.assertEqual(re.findall(r'<canvas id="([\w-]+)" class="fx-layer', self.html), ["bg-canvas", "holo-canvas"], "two full-window layers, the backdrop and the figure, and no others")
        rule = re.search(r"\.fx-layer\s*\{([^}]*)\}", self.css)
        self.assertIsNotNone(rule)
        self.assertIn("pointer-events: none", rule.group(1), "the decorative canvases must never block a click")
        for gone in ("fx-canvas", "holo-ambient", "holo-card", "holo-tags", "room prism", "pedestal", "geodesic sphere", "light rig"):
            self.assertNotIn(gone, self.html.lower(), f"the boxed room hologram ({gone}) is gone: the figure fills the window behind the page")

    def test_the_page_is_a_calm_monochrome_studio_tool_not_a_template(self):
        """The visual contract of the redesign, so that it cannot drift back: obsidian and off-white with colour only where it means something, no pill badges, no boxed hologram, one
        hairline drop area over an open window, the settings and the limits out of the way until they are asked for."""
        bare = re.sub(r"/\*.*?\*/", "", self.css, flags=re.S).lower()
        for colour in ("#09090b", "#f4f4f5", "#8e8e96", "#d99b38", "#d46572", "#52a37a"):
            self.assertIn(colour, bare, f"the palette needs {colour}")
        for neon in ("#38bdf8", "#818cf8", "#34d399", "#fbbf24", "#fb7185", "#05080f", "#0b1220"):
            for name, source in (("styles.css", bare), ("app.js", self.js.lower()), ("index.html", self.html.lower())):
                self.assertNotIn(neon, source, f"{name} still uses the old glow colour {neon}")
        self.assertNotRegex(self.html, r'class="[^"]*\bpill', "no pill badges in the header or anywhere")
        self.assertIn('<h1 id="h-hero">Denoise Cycles renders</h1>', self.html)
        self.assertIn('id="settings-panel" class="settings" data-open="0"', self.html, "the settings are closed until they are asked for")
        self.assertIn('<dialog id="limits-banner"', self.html, "the limits open as a sheet, not as an accordion on the page")
        self.assertEqual(self.html.count("<footer"), 1)
        self.assertIn("-apple-system", bare, "the system sans")
        self.assertRegex(bare, r"font-variant-numeric:\s*tabular-nums", "numbers are tabular")
        for gone in ("local studio", "honest limits", "lineargradient"):
            self.assertNotIn(gone, self.html.lower(), f"the old template element {gone!r} is gone")

    def test_app_js_runs_every_effect_from_one_frame_loop_and_keeps_the_gpu_and_accessibility_guardrails(self):
        text, css = self.js_no_comments, self.css
        core = text[text.index("const FXC = "):text.index("function createBackdrop(")]
        self.assertEqual(re.findall(r"requestAnimationFrame\(([\w.]*)\)", core), ["fxTick", "fxTick"], "one controller starts and continues the loop")
        effects = text[text.index("function createBackdrop("):text.index("function isTypingTarget(")]
        self.assertNotIn("requestAnimationFrame", effects, "the layers run no loops of their own")
        self.assertNotIn("setInterval", effects, "no timer drives an effect: the hologram follows the real state of the job")
        self.assertIn("return fxOn() ? (busy ? 30 : 60) : (busy ? 15 : 24);", text, "about 60 fps idle, about 30 while a job runs, less in Minimal")
        self.assertIn("if (document.hidden) { return 0; }", text, "nothing is drawn in a hidden tab")
        self.assertRegex(text, r"document\.addEventListener\('visibilitychange', function \(\) \{ if \(document\.hidden\) \{ fxStop\(\); \} else \{ fxKick\(\); \} \}")
        self.assertIn("matchMedia('(prefers-reduced-motion: reduce)')", text)
        self.assertIn("FXC.reduce && FXC.reduce.matches ? 'minimal' : 'on'", text, "reduced motion starts in Minimal")
        self.assertIn("localStorage.setItem('luminart.fx'", text, "the FX choice is remembered")
        self.assertGreaterEqual(text.count("FXC.ac.signal"), 4, "the listeners of the effects can all be removed at once")
        self.assertIn("FXC.ac.abort()", text)
        self.assertIn("window.addEventListener('pagehide', destroyFx", text)
        self.assertIn("@media (prefers-reduced-motion: reduce)", css)
        self.assertIn('body[data-fx="minimal"]', css, "FX off has rules of its own")
        self.assertIn("document.body.dataset.busy = busy ? '1' : '0'", text, "the page tells its stylesheet that a job is running")
        self.assertRegex(css, r'body\[data-busy="1"\][^{]*\{[^}]*animation: none', "while a job runs the page stops its decorative pulses: the GPU is the job's")
        bare = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
        self.assertEqual(re.findall(r"backdrop-filter\s*:\s*(?!none)[^;]*;", bare), [], "no surface blurs its backdrop: the blur was about 70% of the page's 3D-engine time")

    def test_the_hologram_and_the_telemetry_follow_the_jobs_real_state_stage_by_stage(self):
        text = self.js_no_comments
        apply = text[text.index("function holoApply("):text.index("function completeJob(")]
        for needle in ("up.frac", "job.state === 'queued'", "job.state === 'failed'", "job.state === 'cancelled'", "job.state === 'done'", "job.stage === 'preparing'", "job.stage === 'rendering'",
                       "t.build = frac", "job.stage === 'denoising'", "t.scanMode = 'sweep'", "t.scan = frac", "job.stage === 'packaging'", "p.fraction"):
            self.assertIn(needle, apply, f"holoApply no longer reads {needle}: the hologram would stop following the job")
        render = text[text.index("function renderJob("):text.index("function renderStepper(")]
        for call in ("hudRender(job, null)", "holoApply(job, null)", "hudNote(job)", "showView('processing')"):
            self.assertIn(call, render)
        self.assertIn("holoApply(null, { frac: frac })", text, "the uploaded fraction draws the scattered vertices together")
        self.assertIn("hudRender(null, { frac: frac, loaded: loaded, total: total, speed: speed })", text, "the ring shows the real bytes")
        hud = text[text.index("function hudRender("):text.index("function hudTick(")]
        for needle in ("p.eta_seconds", "job.queue_position", "fmtBytes(up.loaded)"):
            self.assertIn(needle, hud, f"the telemetry no longer reads {needle}")
        self.assertIn("p.fraction", text[text.index("function renderProgress("):text.index("function resetLog(")], "the hairline bar reads the job's fraction")
        self.assertIn("const arcEnd = ARC0 + TAU * CU.ring;", text, "the ring under the figure closes with the real byte fraction of the upload")
        self.assertIn("portalReject('Only .blend scenes and .zip EXR sequences are accepted (not '", text, "a wrong extension is refused on the portal")
        self.assertRegex(text, r"(?s)function uploadRefused\(message\) \{.*?showView\('landing'\);\s*portalReject\(message\);\s*\}", "a refused upload returns to the portal, which shakes")

    def test_every_state_class_and_attribute_the_script_switches_has_a_rule_in_the_stylesheet(self):
        text, css = self.js_no_comments, self.css
        for cls in ("is-rejected", "is-over", "is-dragging", "has-file", "is-active", "is-indeterminate", "is-armed", "log-open", "has-log", "is-panning", "is-zoomed", "pixelated"):
            self.assertIn(cls, text, f"the script no longer uses .{cls}")
            self.assertRegex(css, rf"\.{cls}\b", f"no rule for .{cls}")
        for key in ('.view[data-state="active"]', '.view[data-state="leaving"]', 'body[data-fx="minimal"]', '.log-drawer[data-open="1"]', ".progress.is-indeterminate", '.settings[data-open="1"]',
                    'body:not([data-view="landing"]) .footer'):
            self.assertIn(key, css)
        for state in ("active", "leaving", "idle"):
            self.assertIn(f"'{state}'", text)

    def test_every_dollar_lookup_of_the_script_finds_its_element_in_the_page(self):
        page_ids = set(check_page(self.html)[1].ids)
        looked_up = set(re.findall(r"\$\(\s*['\"]([\w-]+)['\"]\s*\)", self.js_no_comments))
        self.assertGreater(len(looked_up), 60)
        self.assertEqual(sorted(looked_up - page_ids), [], "$('id') lookups that index.html cannot answer (a null that would throw at run time)")

    def test_results_panels_share_studio_space_without_overlaying_controls(self):
        studio = self.html.split('<div class="studio">', 1)[1].split('<div class="dock">', 1)[0]
        for panel in ("panel-report", "panel-export"):
            self.assertIn(f'id="{panel}"', studio)
        self.assertIn("document.querySelector('.studio').appendChild(drawer)", self.js_no_comments)
        self.assertRegex(self.css, r"\.studio \.pop, \.studio \.log-drawer\s*\{[^}]*position:\s*static")

    def test_the_real_server_serves_the_real_assets_with_the_token_substituted(self):
        ui = self.make_ui(static=False)                                      # no fixture page: the files of runtime/web_static
        patch = mock.patch.object(W, "STATIC_DIR", STATIC)
        patch.start()
        self.addCleanup(patch.stop)
        page = ui.request("GET", "/")
        self.assertEqual(page.status, 200)
        body = page.body.decode("utf-8")
        self.assertIn(f'content="{ui.cfg.token}"', body)
        self.assertNotIn(W.TOKEN_PLACEHOLDER, body)
        self.assertEqual(body, self.html.replace(W.TOKEN_PLACEHOLDER, ui.cfg.token))
        self.assertIn("script-src 'self'", page.headers["content-security-policy"])
        for name, ctype in (("app.js", "text/javascript"), ("styles.css", "text/css")):
            r = ui.request("GET", f"/static/{name}")
            self.assertEqual(r.status, 200)
            self.assertTrue(r.headers["content-type"].startswith(ctype))
            self.assertEqual(r.body, (STATIC / name).read_bytes())
        favicon = ui.request("GET", "/favicon.ico")
        self.assertEqual(favicon.status, 200 if (STATIC / "favicon.svg").is_file() else 204)


# =========================================================================== #
# E) the command line
# =========================================================================== #
class TestProcessSmoke(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="luminart_ui_cli_", ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.jobs = Path(self._tmp.name) / "jobs"

    def start(self, *args, port=0):
        kwargs = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT),
                      env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
        if IS_WINDOWS:
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP         # so that CTRL_BREAK reaches this child only
        proc = subprocess.Popen([sys.executable, str(ROOT / "runtime" / "web_ui.py"), "--port", str(port), "--no-probe", "--jobs-dir", str(self.jobs), *args], **kwargs)
        proc.lines, proc.lines_q = [], queue.Queue()

        def pump():
            for line in proc.stdout:
                proc.lines.append(line.rstrip("\r\n"))
                proc.lines_q.put(line.rstrip("\r\n"))
            proc.lines_q.put(None)

        threading.Thread(target=pump, daemon=True).start()
        self.addCleanup(self.kill, proc)
        return proc

    @staticmethod
    def kill(proc):
        if proc.poll() is None:
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(10)

    @staticmethod
    def output(proc, timeout=15):
        """All the output of a finished process: waits for the reader thread to see the end of the pipe, then joins the lines."""
        end = time.time() + timeout
        while time.time() < end:
            try:
                if proc.lines_q.get(timeout=0.2) is None:
                    break
            except queue.Empty:
                continue
        return "\n".join(proc.lines)

    @staticmethod
    def port_of(proc, timeout=40):
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = proc.lines_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if line is None:
                break
            m = re.match(r"LuminaRT UI \S+ on http://127\.0\.0\.1:(\d+)/", line)
            if m:
                return int(m.group(1))
        raise AssertionError("no banner from web_ui.py:\n" + "\n".join(proc.lines))

    @staticmethod
    def get(port, path):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request("GET", path)
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def test_the_cli_starts_serves_and_stops_cleanly_leaving_the_port_free(self):
        proc = self.start()
        port = self.port_of(proc)
        status, body = self.get(port, "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["version"], W.VERSION)
        self.assertEqual(self.get(port, "/")[0], 200 if (ROOT / "runtime" / "web_static" / "index.html").is_file() else 503)       # the process serves the real folder
        self.assertEqual(self.get(port, "/api/jobs")[0], 200)
        clean = True
        try:
            proc.send_signal(signal.CTRL_BREAK_EVENT if IS_WINDOWS else signal.SIGTERM)
        except (OSError, ValueError):
            clean = False                                                         # no console to deliver CTRL_BREAK to: fall back to a hard stop, check the port only
            proc.terminate()
        code = proc.wait(timeout=30)
        out = self.output(proc)
        if clean:
            self.assertEqual(code, 0, out)
            self.assertIn("stopping", out)
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=10).close()

    def test_a_jobs_folder_inside_a_protected_folder_exits_with_a_clear_message_and_creates_nothing(self):
        target = ROOT / "dataset" / "ui_jobs_cli_refused"
        proc = self.start("--jobs-dir", str(target))
        code = proc.wait(timeout=60)
        out = self.output(proc)
        self.assertNotEqual(code, 0, out)
        self.assertIn("web_ui: error", out)
        self.assertIn("refusing to keep jobs", out)
        self.assertFalse(target.exists())

    def test_a_second_instance_on_the_same_port_exits_with_a_cannot_listen_message(self):
        first = self.start()
        port = self.port_of(first)
        second = self.start(port=port)
        code = second.wait(timeout=60)
        out = self.output(second)
        self.assertNotEqual(code, 0, out)
        self.assertIn("cannot listen", out)
        self.assertEqual(self.get(port, "/api/health")[0], 200, "the first instance is unaffected")


# =========================================================================== #
# F) the real pipeline (GPU, checkpoints, dataset; Blender for the scene jobs)
# =========================================================================== #
def real_zip(indices=(0, 1, 2), labels=(1, 2, 3), prefix="passes/"):
    """A zip of real validation frames of seq_0019 (renumbered from 0, their camera rotations come along) inside a SUBFOLDER, with blender_frames = labels."""
    meta = json.loads((SEQ19 / "meta.json").read_text())
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for i, t in enumerate(indices):
            zf.write(SEQ19 / f"frame_{t % 8:04d}_seedA.exr", f"{prefix}frame_{i:04d}_seedA.exr")
        body = {"seq_len": len(indices), "frames_rendered": len(indices), "camera_world_to_view": [meta["camera_world_to_view"][t % 8] for t in indices], "blender_frames": list(labels)}
        zf.writestr(f"{prefix}meta.json", json.dumps(body))
    return buf.getvalue()


def pycache_listing():
    cache = ROOT / "data_gen" / "__pycache__"
    return sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in cache.glob("*.pyc")) if cache.is_dir() else []


@unittest.skipUnless(HAVE_GPU, NEED_GPU)
class TestRealPipeline(UIMixin, unittest.TestCase):
    def run_job(self, ui, content, name, settings, timeout=600):
        t0 = time.time()
        r = ui.upload(content, name, settings)
        self.assertEqual(r.status, 202, r.body[:400])
        job_id = r.json()["job_id"]
        events = ui.sse(job_id, timeout=timeout)
        self.assertEqual(events[-1][1], "end", [e[:2] for e in events[-5:]])
        job = ui.get_json(f"/api/jobs/{job_id}")[1]
        return job_id, job, time.time() - t0

    def test_a_real_exr_zip_in_a_subfolder_is_denoised_served_downloaded_and_deleted(self):
        ui = self.make_ui()
        job_id, job, seconds = self.run_job(ui, real_zip(), "passes.zip", {})
        print(f"\n  real EXR zip job: {seconds:.1f} s")
        self.assertEqual((job["state"], job["error"]), ("done", None), job.get("error"))
        report = job["report"]
        self.assertEqual((report["status"], report["frames"], report["mode"], report["resolution"]), ("ok", 3, "temporal", {"width": 512, "height": 512}))
        self.assertEqual((job["frames"]["labels"], job["frames"]["width"], job["frames"]["height"], job["frames"]["noisy"], job["frames"]["denoised"], job["frames"]["compare"]),
                         ([1, 2, 3], 512, 512, True, True, True))
        self.assertEqual(job["settings"]["resolution"], "auto")
        noisy = ui.request("GET", f"/api/jobs/{job_id}/frames/noisy/noisy_0001.png")
        denoised = ui.request("GET", f"/api/jobs/{job_id}/frames/denoised/denoised_0001.png")
        compare = ui.request("GET", f"/api/jobs/{job_id}/frames/compare/compare_0001.png")
        self.assertEqual((noisy.status, denoised.status, compare.status), (200, 200, 200))
        a_noisy, a_denoised = png_array(noisy.body), png_array(denoised.body)
        self.assertEqual((a_noisy.shape, a_denoised.shape), ((512, 512, 3), (512, 512, 3)))
        self.assertFalse(np.array_equal(a_noisy, a_denoised))
        left, right = S.compare_panels(Image.open(io.BytesIO(compare.body)), 512, 512)
        self.assertTrue(np.array_equal(left, a_noisy), "noisy_XXXX.png is the left panel of compare_XXXX.png: same pixels, same exposure")
        self.assertTrue(np.array_equal(right, a_denoised))
        for artifact, ext in (("pngs", "png"), ("exrs", "exr")):
            z = ui.request("GET", f"/api/jobs/{job_id}/download/{artifact}")
            self.assertEqual(z.status, 200)
            with zipfile.ZipFile(io.BytesIO(z.body)) as zf:
                self.assertEqual((zf.testzip(), zf.namelist()), (None, [f"denoised_000{i}.{ext}" for i in (1, 2, 3)]))
        self.assertEqual(json.loads(ui.request("GET", f"/api/jobs/{job_id}/download/report").body)["frames"], 3)
        deadline = time.time() + 15
        while ui.get_json("/api/health")[1]["active_job"] is not None and time.time() < deadline:
            time.sleep(0.1)
        self.assertIsNone(ui.get_json("/api/health")[1]["active_job"])
        d = ui.request("DELETE", f"/api/jobs/{job_id}")
        self.assertEqual((d.status, d.json()["deleted"]), (200, True))
        self.assertEqual(ui.job_dirs(), [], "the job's temp folder is gone")
        self.assertEqual(ui.request("GET", f"/api/jobs/{job_id}").status, 404)

    def test_cut_frames_and_spatial_only_reach_the_real_run(self):
        ui = self.make_ui()
        _, cut, seconds = self.run_job(ui, real_zip(), "passes.zip", {"cut_frames": "2"})
        print(f"\n  real EXR zip job with a cut: {seconds:.1f} s")
        self.assertEqual(cut["state"], "done", cut.get("error"))
        self.assertIn({"frame": 2, "reason": "cut"}, cut["report"]["history_resets"])
        self.assertEqual(cut["report"]["stability"]["history_resets"]["cut"], 1)
        _, spatial, seconds = self.run_job(ui, real_zip(), "passes.zip", {"spatial_only": True})
        print(f"\n  real EXR zip job, spatial only: {seconds:.1f} s")
        self.assertEqual(spatial["state"], "done", spatial.get("error"))
        self.assertEqual(spatial["report"]["mode"], "spatial-only")
        self.assertTrue(spatial["settings"]["spatial_only"])


@unittest.skipUnless(HAVE_BLENDER, NEED_BLENDER)
class TestRealBlenderJobs(UIMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._scenes = tempfile.TemporaryDirectory(prefix="luminart_ui_scene_", ignore_cleanup_errors=True)
        cls.addClassCleanup(cls._scenes.cleanup)
        cls.scene = Path(cls._scenes.name) / "main.blend"
        done = subprocess.run([BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(ROOT / "tests" / "make_unseen_scene.py"), "--", "--out", str(cls.scene),
                               "--variant", "main", "--frames", "24"], capture_output=True, text=True, timeout=300, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        assert done.returncode == 0 and cls.scene.is_file(), done.stdout[-800:] + done.stderr[-800:]

    def run_scene(self, ui, settings, timeout=900):
        t0 = time.time()
        r = ui.upload(self.scene.read_bytes(), "main.blend", settings)
        self.assertEqual(r.status, 202, r.body[:400])
        job_id = r.json()["job_id"]
        events = ui.sse(job_id, timeout=timeout)
        self.assertEqual(events[-1][1], "end")
        return job_id, ui.get_json(f"/api/jobs/{job_id}")[1], time.time() - t0

    def test_a_real_scene_is_rendered_and_denoised_without_touching_the_source_or_leaving_bytecode(self):
        ui = self.make_ui(blender=BLENDER)
        source_sha, pyc_before = sha256(self.scene), pycache_listing()
        job_id, job, seconds = self.run_scene(ui, {"resolution": "512", "frames": "1:3", "spp": 1, "seed": 42, "keep_passes": False, "allow_autoexec": False})
        print(f"\n  real .blend job (3 frames, 512, 1 SPP): {seconds:.1f} s")
        self.assertEqual((job["state"], job["error"]), ("done", None), job.get("error"))
        report = job["report"]
        self.assertEqual(job["frames"]["labels"], [1, 2, 3])
        self.assertEqual((report["status"], report["frames"]), ("ok", 3))
        self.assertTrue(report["bridge"]["blend_unchanged"])
        self.assertEqual(report["bridge"]["blend_sha256_before"], source_sha, "the uploaded copy is byte-identical to the original")
        self.assertEqual(report["bridge"]["blend_sha256_after"], source_sha)
        self.assertEqual(sha256(self.scene), source_sha, "the original file is untouched")
        self.assertIn("--disable-autoexec", report["bridge"]["commands"]["blender"], "the scene's own Python is off unless a job asks for it")
        self.assertNotIn("--allow-autoexec", report["bridge"]["commands"]["blender"])
        self.assertFalse((ui.jobs_dir / job_id / "work").exists(), "the pass files are removed")
        self.assertEqual(job["artifacts"]["passes"], False)
        self.assertEqual(pycache_listing(), pyc_before, "no .pyc was written into data_gen/__pycache__")
        self.assertEqual([n for n, _, _ in pycache_listing() if "cpython-313" in n], [])
        self.assertEqual(ui.request("GET", f"/api/jobs/{job_id}/frames/noisy/noisy_0002.png").status, 200)
        d = ui.request("DELETE", f"/api/jobs/{job_id}")
        self.assertEqual(d.status, 200)
        self.assertEqual(ui.job_dirs(), [], "the temp folder is deleted")

    def test_kept_passes_are_offered_as_a_zip_and_the_scenes_own_python_runs_only_when_asked(self):
        ui = self.make_ui(blender=BLENDER)
        job_id, job, seconds = self.run_scene(ui, {"resolution": "512", "frames": "1:2", "spp": 1, "keep_passes": True, "allow_autoexec": True})
        print(f"\n  real .blend job (2 frames, kept passes): {seconds:.1f} s")
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertTrue(job["artifacts"]["passes"])
        self.assertTrue(job["settings"]["allow_autoexec"])
        z = ui.request("GET", f"/api/jobs/{job_id}/download/passes")
        self.assertEqual(z.status, 200)
        with zipfile.ZipFile(io.BytesIO(z.body)) as zf:
            names = zf.namelist()
        self.assertIn("meta.json", names)
        self.assertIn("frame_0000_seedA.exr", names)
        self.assertIn("frame_0001_seedA.exr", names)
        cmd = job["report"]["bridge"]["commands"]["blender"]
        self.assertNotIn("--disable-autoexec", cmd)
        self.assertIn("--allow-autoexec", cmd)

    @unittest.skipUnless(IS_WINDOWS, "the process listing uses PowerShell")
    def test_cancelling_a_real_render_kills_blender_and_removes_the_folder(self):
        ui = self.make_ui(blender=BLENDER)
        r = ui.upload(self.scene.read_bytes(), "main.blend", {"resolution": "512", "frames": "1:24", "spp": 1})
        self.assertEqual(r.status, 202, r.body[:300])
        job_id = r.json()["job_id"]

        def processes():
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process | Select-Object Name,CommandLine | ConvertTo-Json -Compress"],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60).stdout
            rows = json.loads(out) if out.strip() else []
            rows = rows if isinstance(rows, list) else [rows]
            return [((p.get("Name") or ""), (p.get("CommandLine") or "")) for p in rows]

        deadline = time.time() + 120
        while time.time() < deadline:
            job = ui.get_json(f"/api/jobs/{job_id}")[1]
            if job["stage"] == "rendering" and any(n.lower() == "blender.exe" and job_id in c for n, c in processes()):
                break
            self.assertNotIn(job["state"], ("failed", "done"), job)
            time.sleep(1.0)
        else:
            self.fail("Blender never started for the job")
        c = ui.request("POST", f"/api/jobs/{job_id}/cancel", timeout=120)
        self.assertEqual((c.status, c.json()["state"]), (200, "cancelled"))
        deadline = time.time() + 30
        while time.time() < deadline and [n for n, cmd in processes() if job_id in cmd]:
            time.sleep(0.5)
        self.assertEqual([n for n, cmd in processes() if job_id in cmd], [], "Blender, the bridge and the denoiser are all gone")
        self.assertNotIn(job_id, ui.job_dirs())


if __name__ == "__main__":
    unittest.main(verbosity=2)
