"""LuminaRT local web UI: drag a Blender scene (.blend) or a multi-layer EXR sequence (.zip) onto the page, watch it denoise with live progress, scrub a
before / after wipe at 12 / 24 fps, read the health report and download the results. Standard library only (http.server, threading, zipfile, subprocess, json); the page is
static HTML / CSS / JS from runtime/web_static/ with no CDN, so it works offline.

    RT\\Scripts\\python.exe runtime\\web_ui.py --open            (then http://127.0.0.1:8765/)

What runs (ONE job at a time, each in a child process, so this server never imports torch / onnxruntime and never holds GPU memory):
  .blend  scripts/render_and_denoise.py  headless Blender (--disable-autoexec unless the job opts in), then runtime/denoise_seq.py
  .zip    runtime/denoise_seq.py         a folder of frame_XXXX_seedA.exr + meta.json written by the bridge (unzipped here, validated from the headers)
A job lives in <jobs-dir>/<uuid>/ (upload, input, work, output); jobs wait in a small FIFO queue; Cancel kills the whole process tree (taskkill /T /F) and removes the folder.

Security model (this server can run Blender and read your disk, so it is closed by default):
  * binds 127.0.0.1; a non-loopback --host prints a warning (anyone who can reach the port can then submit jobs)
  * every request's Host header must be this server's own (DNS-rebinding), every POST / DELETE needs the per-process secret token the page carries (X-LuminaRT-Token)
    and, when a browser sends one, a same-origin Origin header (cross-site forms); no CORS headers are ever sent
  * uploads: .blend / .zip only, size capped while streaming, the client's file name is never used for a path or a command (fixed names, list-form subprocess calls)
  * zips: member names are checked (no .., absolute, drive or stream names), only frame_XXXX_seedA.exr / _ref.exr / meta.json are extracted, flattened into input/, with
    caps on the file count, on the declared sizes (checked at upload, zipfile itself never yields more than a member declares) and on the bytes actually written
  * .blend jobs run with --disable-autoexec; running the scene's own Python needs an explicit per-job opt-in (and --no-autoexec-option removes it)
  * served files: a fixed list of static assets, frames by a strict name pattern, downloads by a fixed artifact list; a Content-Security-Policy without inline scripts / styles
  * the jobs folder must not be inside dataset/, checkpoints/, runs/, the repository or a work_passes folder; only folders this server marked are ever deleted
  * Windows: child processes are put in a job object that is killed with this server (best effort), so a crashed UI cannot leave Blender holding the GPU

REST API (JSON; errors are {"error": text, "code": slug}):
  GET  /api/health                      presets / VRAM, GPU + execution providers, ffmpeg, Blender, demo, limits, active job
  GET  /api/demo                        the local demo output (--demo-dir) as a finished job with id "demo"
  GET  /api/jobs                        all jobs, newest first
  POST /api/jobs                        multipart: settings (JSON) then file (.blend | .zip) -> 202 {job_id, job}
  GET  /api/jobs/{id}[?since=N]         status, progress, report, frames, artifacts (+ the events after N for polling)
  GET  /api/jobs/{id}/events            Server-Sent Events: snapshot, state, progress, log, end (Last-Event-ID replays)
  POST /api/jobs/{id}/cancel            kill the process tree, remove the job's folder
  DELETE /api/jobs/{id}                 remove a finished job and its folder
  GET  /api/jobs/{id}/frames/{kind}/{name}      noisy | denoised | compare PNGs, e.g. denoised_0240.png
  GET  /api/jobs/{id}/download/{artifact}       exrs | pngs (streamed zips), video (compare.mp4 | .gif), report, passes
Everything that is not the HTTP layer (multipart, zip checks, settings, progress parsing, the job queue) is a plain function / class so the tests drive it directly.
"""
import argparse
import collections
import contextlib
import io
import ipaddress
import json
import math
import os
import re
import secrets
import shutil
import signal
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
import zipfile
import zlib
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "web_static"
sys.path.insert(0, str(ROOT / "data_gen"))
sys.path.insert(0, str(ROOT / "runtime"))
import denoise_seq as S  # noqa: E402  (importing it needs no GPU and no torch)
from generate_dataset import find_blender  # noqa: E402

VERSION = "3.1.0"
MiB = 1 << 20
CHUNK = MiB
JOB_ID = r"[0-9a-f]{32}"
FRAME_NAME = re.compile(r"^(noisy|denoised|compare)_(-?\d{3,9})\.png$")      # the output names: denoised_{label:04d}.png (a negative Blender frame prints as -001)
MEMBER_NAME = re.compile(r"^(meta\.json|frame_\d{4}_seedA\.exr|frame_\d{4}_ref\.exr)$")   # the only zip members that are extracted
WINDOWS_RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?$", re.I)
STATIC_FILES = {"app.js": "text/javascript; charset=utf-8", "styles.css": "text/css; charset=utf-8", "favicon.svg": "image/svg+xml"}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; media-src 'self' blob:; font-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
TOKEN_PLACEHOLDER = "__LUMINART_TOKEN__"
MARKER = ".luminart_job"
LOG_KEEP, EVENT_KEEP, LINE_MAX = 3000, 20000, 2000
STAGES = {"blend": ["preparing", "rendering", "denoising", "packaging"], "zip": ["preparing", "denoising", "packaging"]}
TERMINAL = ("done", "failed", "cancelled")
PRESET_INFO = {  # the README's measurements on the RTX 3060 Laptop (6 GB): what the settings panel shows
    "512": {"vram_gb": 0.81, "fps": 90},
    "720p": {"vram_gb": 1.72, "fps": 31},
    "1080p": {"vram_gb": 4.4, "fps": 16,
             "warning": "1080p needs ~4.4 GB of VRAM for ONNX Runtime alone: on a 6 GB GPU close browsers and games first, or use 720p (~1.7 GB)."},
}
PROBE_CODE = """
import json
out = {"cuda": None, "providers": [], "device": None, "vram_total_gb": None}
try:
    import torch  # before onnxruntime: ONNX Runtime then binds torch's CUDA DLLs
    out["cuda"] = bool(torch.cuda.is_available())
    if out["cuda"]:
        p = torch.cuda.get_device_properties(0)
        out["device"], out["vram_total_gb"] = p.name, round(p.total_memory / 1e9, 2)
    import onnxruntime as ort
    out["providers"] = ort.get_available_providers()
except Exception as exc:
    out["error"] = type(exc).__name__ + ": " + str(exc)
print(json.dumps(out))
"""


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
class HTTPError(Exception):
    """An error the client is told about: status code, a short slug and a sentence."""

    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class JobError(Exception):
    """A job failed for a reason worth showing (a clear sentence, no traceback)."""


class Cancelled(Exception):
    """The user cancelled the job."""


def json_safe(obj):
    """`obj` with every non-finite float replaced by None: JSON.parse rejects the NaN / Infinity that json.dump writes (report.json can hold them)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def dumps(obj):
    return json.dumps(json_safe(obj), ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def display_name(raw, limit=120):
    """A client file name reduced to something safe to SHOW (never to use as a path): no directories, no control characters, at most `limit` characters."""
    name = re.split(r"[\\/]", str(raw))[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name[:limit] or "upload"


def is_loopback(host):
    if host in ("localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def kill_tree(proc):
    """Kill `proc` and everything it started (Blender, the denoiser): taskkill /T /F on Windows, the process group elsewhere."""
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                proc.kill()


def remove_tree(path, attempts=40, delay=0.25):
    """shutil.rmtree with retries (a killed Blender / ORT process can hold a file for a moment on Windows). True when the folder is gone."""
    path = Path(path)
    for _ in range(attempts):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            time.sleep(delay)
    return not path.exists()


def check_jobs_dir(path, demo_dir=None):
    """The resolved jobs folder, or ValueError when it lies in dataset/, checkpoints/, runs/, the repository, a work_passes folder or the demo output (identity checks
    through denoise_seq, so aliases such as junctions and \\\\?\\ prefixes do not slip past)."""
    p = Path(path).resolve()
    if p.exists() and not p.is_dir():
        raise ValueError(f"the jobs folder {p} exists and is not a directory")
    protected = [Path(d).resolve() for d in (*S.protected_dirs(), ROOT)]
    if demo_dir:
        protected.append(Path(demo_dir).resolve())
    for prot in protected:
        if S._inside(p, prot):
            raise ValueError(f"refusing to keep jobs in {p}: it lies inside {prot} (dataset / checkpoints / runs / the repository / the demo output are never written to)")
    if any(part.lower() == "work_passes" for part in p.parts):
        raise ValueError(f"refusing to keep jobs in {p}: a work_passes folder holds kept pass files")
    return p


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #
def parse_int_list(text, what, limit=1000):
    try:
        values = sorted({int(tok) for tok in str(text).replace(",", " ").split()})
    except ValueError:
        raise HTTPError(400, "bad_settings", f"{what}: expected a comma-separated list of integers, got {str(text)[:40]!r}") from None
    if len(values) > limit or any(abs(v) > 10_000_000 for v in values):
        raise HTTPError(400, "bad_settings", f"{what}: at most {limit} frame numbers, each within +-10,000,000")
    return values


def validate_settings(kind, raw, *, allow_autoexec_option=True):
    """The job settings from the client's JSON -> a normalised dict (HTTPError 400 for anything unknown or out of range). .blend and .zip jobs share cut frames, sky
    history and spatial-only; resolution / frames / spp / seed / keep-passes / autoexec only mean something for a scene (the others are ignored for a zip)."""
    if not isinstance(raw, dict):
        raise HTTPError(400, "bad_settings", "settings must be a JSON object")
    known = {"resolution", "frames", "spp", "seed", "cut_frames", "sky_history", "spatial_only", "keep_passes", "allow_autoexec"}
    extra = sorted(set(raw) - known)
    if extra:
        raise HTTPError(400, "bad_settings", f"unknown setting(s): {extra}")
    res = str(raw.get("resolution", "512" if kind == "blend" else "auto"))
    if res not in (*S.PRESETS, "auto") or (kind == "blend" and res == "auto"):
        raise HTTPError(400, "bad_settings", f"resolution must be one of {list(S.PRESETS)}" + (" or auto (from the frames)" if kind == "zip" else ""))
    frames = None
    text = str(raw.get("frames") or "").strip()
    if text and kind == "blend":
        m = re.fullmatch(r"(-?\d+)\s*(?::\s*(-?\d+))?", text)
        if not m:
            raise HTTPError(400, "bad_settings", f"frames: expected START:END (e.g. 1:24, or 1 for one frame), got {text[:40]!r}")
        first, last = int(m.group(1)), int(m.group(2) if m.group(2) is not None else m.group(1))
        if last < first or abs(first) > 10_000_000 or abs(last) > 10_000_000 or last - first >= 100_000:
            raise HTTPError(400, "bad_settings", f"frames: the end must not be before the start and the range at most 100,000 frames, got {text[:40]!r}")
        frames = [first, last]
    out = {"resolution": res, "frames": frames, "spp": 1, "seed": 42, "cut_frames": parse_int_list(raw.get("cut_frames") or "", "cut frames"),
           "sky_history": str(raw.get("sky_history", "reset")), "spatial_only": bool(raw.get("spatial_only", False)),
           "keep_passes": False, "allow_autoexec": False}
    if out["sky_history"] not in ("reset", "keep"):
        raise HTTPError(400, "bad_settings", "sky_history must be 'reset' or 'keep'")
    if kind == "blend":
        for key, lo, hi, default in (("spp", 1, 4096, 1), ("seed", 0, 2**31 - 1, 42)):
            try:
                value = int(raw.get(key, default))
            except (TypeError, ValueError):
                raise HTTPError(400, "bad_settings", f"{key} must be an integer") from None
            if not lo <= value <= hi:
                raise HTTPError(400, "bad_settings", f"{key} must be between {lo} and {hi}")
            out[key] = value
        out["keep_passes"] = bool(raw.get("keep_passes", False))
        out["allow_autoexec"] = bool(raw.get("allow_autoexec", False))
        if out["allow_autoexec"] and not allow_autoexec_option:
            raise HTTPError(400, "autoexec_disabled", "this server was started with --no-autoexec-option: scene scripts and drivers cannot be enabled")
        if frames and any(not frames[0] <= c <= frames[1] for c in out["cut_frames"]):
            raise HTTPError(400, "bad_settings", f"cut frames {out['cut_frames']} lie outside the frame range {frames[0]}:{frames[1]}")
    return out


def settings_echo(s):
    """The normalised settings in the shape the client sent them."""
    return {"resolution": s["resolution"], "frames": f"{s['frames'][0]}:{s['frames'][1]}" if s["frames"] else "", "spp": s["spp"], "seed": s["seed"],
            "cut_frames": ", ".join(map(str, s["cut_frames"])), "sky_history": s["sky_history"], "spatial_only": s["spatial_only"],
            "keep_passes": s["keep_passes"], "allow_autoexec": s["allow_autoexec"]}


# --------------------------------------------------------------------------- #
# uploads: a streaming multipart parser and the zip checks
# --------------------------------------------------------------------------- #
@dataclass
class UploadedFile:
    filename: str   # what the client called it: for display only
    path: Path
    size: int


def _disposition(value):
    """('form-data; name="file"; filename="a b.blend"') -> {'name': 'file', 'filename': 'a b.blend'}"""
    out = {}
    for key, quoted, bare in re.findall(r'(\w+)\*?=(?:"((?:[^"\\]|\\.)*)"|([^;]*))', value):
        out[key.lower()] = re.sub(r"\\(.)", r"\1", quoted) if quoted or not bare else bare.strip()
    return out


def parse_multipart(rfile, content_type, length, *, dest, max_file_bytes, max_field_bytes=MiB, max_parts=8):
    """Read a multipart/form-data body of `length` bytes from `rfile` -> ({field: text}, {field: UploadedFile}). File parts are streamed into `dest` (a folder; one fixed
    name each, never the client's) with the size capped WHILE reading, text fields are capped too; memory stays at about one chunk. HTTPError 400 / 413 on any violation."""
    m = re.search(r'boundary="?([^";\s]+)"?', content_type or "", re.I)
    if not m or len(m.group(1)) > 200:
        raise HTTPError(400, "bad_multipart", "multipart/form-data with a boundary is required")
    delim = b"\r\n--" + m.group(1).encode("latin-1")
    state = {"remaining": length}
    buf = bytearray(b"\r\n")      # the body starts like a part that follows a delimiter: one search handles the opening boundary too

    def more():
        if state["remaining"] <= 0:
            raise HTTPError(400, "bad_multipart", "the upload ended before its closing boundary")
        data = rfile.read(min(CHUNK, state["remaining"]))
        if not data:
            raise HTTPError(400, "bad_multipart", "the connection closed during the upload")
        state["remaining"] -= len(data)
        buf.extend(data)

    while (i := buf.find(delim)) < 0:                            # the preamble: anything before the first boundary is ignored
        if len(buf) > len(delim):
            del buf[:len(buf) - len(delim)]
        more()
    del buf[:i + len(delim)]
    fields, files = {}, {}
    parts = 0
    while True:
        while len(buf) < 2:
            more()
        if bytes(buf[:2]) == b"--":                              # the closing boundary
            break
        if bytes(buf[:2]) != b"\r\n":
            raise HTTPError(400, "bad_multipart", "malformed boundary line")
        del buf[:2]
        while (j := buf.find(b"\r\n\r\n")) < 0:
            if len(buf) > 16 * 1024:
                raise HTTPError(400, "bad_multipart", "part headers are too long")
            more()
        if j > 16 * 1024:                                        # the whole block can arrive in one read: the cap holds either way
            raise HTTPError(400, "bad_multipart", "part headers are too long")
        header_blob = bytes(buf[:j]).decode("utf-8", errors="replace")
        del buf[:j + 4]
        headers = {}
        for line in header_blob.split("\r\n"):
            key, sep, value = line.partition(":")
            if sep:
                headers[key.strip().lower()] = value.strip()
        info = _disposition(headers.get("content-disposition", ""))
        name = info.get("name")
        if not name or len(name) > 60:
            raise HTTPError(400, "bad_multipart", "a part without a (short) name")
        parts += 1
        if parts > max_parts:
            raise HTTPError(400, "bad_multipart", f"more than {max_parts} parts")
        is_file = "filename" in info
        if is_file and files:
            raise HTTPError(400, "bad_multipart", "exactly one file is expected")
        if name in fields or name in files:
            raise HTTPError(400, "bad_multipart", f"the field {name!r} is given twice")
        cap = max_file_bytes if is_file else max_field_bytes
        size = 0
        sink = open(Path(dest) / "upload.part", "wb") if is_file else io.BytesIO()
        try:
            while True:
                i = buf.find(delim)
                end = i if i >= 0 else max(0, len(buf) - (len(delim) - 1))     # up to the delimiter, else all but a tail that could be its start
                if end:
                    size += end
                    if size > cap:
                        raise HTTPError(413, "too_large", f"{'the file' if is_file else 'the field ' + name} is larger than the limit of {cap // MiB} MiB")
                    sink.write(bytes(buf[:end]))
                    del buf[:end]
                if i >= 0:
                    del buf[:len(delim)]
                    break
                more()
            value = None if is_file else sink.getvalue()
        finally:
            sink.close()
        if is_file:
            files[name] = UploadedFile(display_name(info.get("filename", "")), Path(dest) / "upload.part", size)
        else:
            try:
                fields[name] = value.decode("utf-8")
            except UnicodeDecodeError:
                raise HTTPError(400, "bad_multipart", f"the field {name!r} is not valid UTF-8") from None
    while state["remaining"] > 0:                                # the epilogue (normally nothing): consume it so the connection closes cleanly
        data = rfile.read(min(CHUNK, state["remaining"]))
        if not data:
            break
        state["remaining"] -= len(data)
    return fields, files


def clean_member_name(raw):
    """A zip member name -> its '/'-separated parts joined, or HTTPError 400 for a traversal (..), an absolute / drive / stream name or a Windows-reserved one (zip slip)."""
    name = str(raw).replace("\\", "/")
    if "\x00" in name or name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        raise HTTPError(400, "zip_unsafe", f"the zip holds an absolute or drive-relative path ({raw[:60]!r})")
    parts = [p for p in name.split("/") if p not in ("", ".")]
    for p in parts:
        if p == "..":
            raise HTTPError(400, "zip_unsafe", f"the zip holds a path that climbs out of its folder ({raw[:60]!r}): zip slip")
        if re.search(r'[<>:"|?*\x00-\x1f]', p) or p.endswith((".", " ")) or WINDOWS_RESERVED.match(p):
            raise HTTPError(400, "zip_unsafe", f"the zip holds a name Windows treats specially ({raw[:60]!r})")
    return "/".join(parts)


def inspect_zip(path, *, max_files, max_bytes):
    """A zip's central directory -> [(member name in the archive, file name to extract it as)] for the EXR passes and meta.json it holds, or HTTPError 400 / 413. Nothing is
    extracted: names, flags and declared sizes only. Members that are not frame_XXXX_seedA.exr / frame_XXXX_ref.exr / meta.json are skipped, folders are flattened."""
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise HTTPError(400, "bad_zip", f"not a valid zip file ({exc})") from None
    with zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise HTTPError(413, "zip_too_many_files", f"the zip holds {len(infos)} entries; the limit is {max_files}")
        plan, seen, total = [], set(), 0
        for zi in infos:
            name = clean_member_name(zi.filename)
            if zi.is_dir() or not name:
                continue
            if zi.flag_bits & 0x1:
                raise HTTPError(400, "zip_encrypted", "encrypted zips are not supported")
            if stat.S_ISLNK((zi.external_attr >> 16) & 0xFFFF):
                raise HTTPError(400, "zip_unsafe", f"the zip holds a symbolic link ({zi.filename[:60]!r})")
            if name in seen:
                raise HTTPError(400, "zip_unsafe", f"the zip lists {name!r} twice")
            seen.add(name)
            total += zi.file_size
            base = name.rsplit("/", 1)[-1]
            if MEMBER_NAME.match(base):
                plan.append((zi.filename, base))
        if total > max_bytes:
            raise HTTPError(413, "zip_too_large", f"the zip would unpack to {total / MiB:.0f} MiB; the limit is {max_bytes // MiB} MiB")
    names = [base for _, base in plan]
    if len(set(names)) != len(names):
        raise HTTPError(400, "bad_zip", "the zip holds two files with the same name in different folders")
    if "meta.json" not in names or not any(n.endswith("_seedA.exr") for n in names):
        raise HTTPError(400, "bad_zip", "expected meta.json and frame_XXXX_seedA.exr files (what scripts/render_and_denoise.py --keep-passes writes), found "
                                        f"{len(names)} usable file(s)")
    return plan


def extract_sequence(zip_path, plan, dest, *, max_bytes, cancelled=lambda: False):
    """Write the planned members into `dest` (flat, under the planned names) counting the bytes ACTUALLY written, on top of the declared-size cap of inspect_zip:
    the total is stopped at `max_bytes` whatever the headers say. A damaged member (bad CRC, unsupported compression) is a JobError. -> number of bytes written."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for member, base in plan:
                with zf.open(member) as src, open(dest / base, "wb") as out:
                    while chunk := src.read(CHUNK):
                        written += len(chunk)
                        if written > max_bytes:
                            raise JobError(f"the zip unpacks to more than the limit of {max_bytes // MiB} MiB (a zip bomb?)")
                        if cancelled():
                            raise Cancelled()
                        out.write(chunk)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:
        raise JobError(f"the zip is damaged or uses an unsupported compression ({type(exc).__name__}: {exc})") from None
    return written


class ZipSink(io.RawIOBase):
    """A write-only, non-seekable file object over the response: zipfile then writes data descriptors and the zip streams out without a temporary file."""

    def __init__(self, wfile):
        self._w, self._pos = wfile, 0

    def writable(self):
        return True

    def seekable(self):
        return False

    def write(self, data):
        self._w.write(data)
        self._pos += len(data)
        return len(data)

    def tell(self):
        return self._pos

    def flush(self):
        self._w.flush()


def stream_zip(wfile, files):
    """Stored (the EXRs / PNGs are compressed already) zip of `files` written straight to `wfile`."""
    with zipfile.ZipFile(ZipSink(wfile), "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        for p in files:
            zf.write(p, Path(p).name)


# --------------------------------------------------------------------------- #
# progress parsing (the CLIs' own output lines)
# --------------------------------------------------------------------------- #
PHASE_A = re.compile(r"^phase A:")
PHASE_B = re.compile(r"^phase B:")
EXPORT_FRAME = re.compile(r"^\[export\] frame (\d+)/(\d+)\b")
SEQ_FRAME = re.compile(r"^\s*\[\s*(\d+)/(\d+)\] frame\b")
DENOISE_START = re.compile(r"^denoise_seq: (\d+) frame")


def parse_progress(job, line):
    """Update `job` (stage / frame k of N / ETA) from one output line of render_and_denoise.py or denoise_seq.py."""
    if PHASE_A.match(line):
        job.set_stage("rendering")
    elif PHASE_B.match(line):
        job.set_stage("denoising")
    elif (m := EXPORT_FRAME.match(line)):
        job.set_stage("rendering")
        job.set_progress(int(m.group(1)), int(m.group(2)))
    elif (m := DENOISE_START.match(line)):
        job.set_stage("denoising")
        with job.lock:
            job.stage_started = time.monotonic()      # the engine is loaded: the ETA of the frames must not include its start-up
        job.set_progress(0, int(m.group(1)), message="engine loaded, denoising")
    elif (m := SEQ_FRAME.match(line)):
        job.set_stage("denoising")
        job.set_progress(int(m.group(1)), int(m.group(2)))


def failure_text(tail, code):
    """The reason a CLI failed: its own 'tool: error: ...' / LUMINART_ERROR text (with the lines that continue it), else the last lines."""
    lines = [ln for ln in tail if ln.strip()]
    for i in range(len(lines) - 1, -1, -1):
        m = re.search(r"(?:render_and_denoise|denoise_seq): error: (.*)$", lines[i]) or re.search(r"LUMINART_ERROR: (.*)$", lines[i])
        if m:
            return " ".join([m.group(1), *lines[i + 1:i + 5]])[:900]
    return f"the process exited with code {code}: " + " | ".join(lines[-3:])[:600] if lines else f"the process exited with code {code}"


# --------------------------------------------------------------------------- #
# results on disk: frames, artifacts, the derived 'before' frames
# --------------------------------------------------------------------------- #
class LRU:
    """A small byte-budget cache (the 'before' frames derived from compare panels)."""

    def __init__(self, budget=96 * MiB):
        self.budget, self.size, self.items, self.lock = budget, 0, collections.OrderedDict(), threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        return None

    def put(self, key, value):
        with self.lock:
            if key in self.items:
                self.size -= len(self.items.pop(key))
            self.items[key] = value
            self.size += len(value)
            while self.size > self.budget and len(self.items) > 1:
                _, dropped = self.items.popitem(last=False)
                self.size -= len(dropped)


class OutputView:
    """What a finished output folder offers the UI: its report, the frame labels, the artifacts and the frame PNGs (also for old folders without noisy_XXXX.png: the
    exposure-exact 1-SPP panel is cut out of compare_XXXX.png)."""

    def __init__(self, directory, cache=None):
        self.dir, self.cache = Path(directory), cache or LRU()

    def report(self):
        path = self.dir / "report.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def labels(self, report):
        if report and isinstance(report.get("frame_numbers"), list):
            return [int(x) for x in report["frame_numbers"]]
        return sorted(int(m.group(2)) for p in self.dir.glob("denoised_*.png") if (m := FRAME_NAME.match(p.name)))

    def _any(self, pattern):
        return next(self.dir.glob(pattern), None) is not None

    def video(self):
        for name in ("compare.mp4", "compare.gif"):
            if (self.dir / name).is_file():
                return name
        for pattern in ("compare*.mp4", "compare*.gif"):
            found = sorted(self.dir.glob(pattern))
            if found:
                return found[0].name
        return None

    def frames_info(self, report):
        labels = self.labels(report)
        res = (report or {}).get("resolution") or {}
        first = labels[0] if labels else 0
        noisy = (self.dir / f"noisy_{first:04d}.png").is_file() or (self.dir / f"compare_{first:04d}.png").is_file()
        return {"labels": labels, "width": res.get("width"), "height": res.get("height"), "noisy": bool(labels) and noisy,
                "denoised": bool(labels) and (self.dir / f"denoised_{first:04d}.png").is_file(), "compare": bool(labels) and (self.dir / f"compare_{first:04d}.png").is_file()}

    def artifacts(self):
        return {"exrs": self._any("denoised_*.exr"), "pngs": self._any("denoised_*.png"), "video": self.video(), "report": (self.dir / "report.json").is_file(), "passes": False}

    def files_for(self, artifact):
        if artifact == "exrs":
            return sorted(self.dir.glob("denoised_*.exr"))
        if artifact == "pngs":
            return sorted(self.dir.glob("denoised_*.png"))
        return []

    def frame(self, kind, name):
        """(bytes-or-path, etag) of a frame PNG; HTTPError 404 when it does not exist. `name` has to match FRAME_NAME and its prefix has to be `kind`."""
        m = FRAME_NAME.match(name)
        if not m or m.group(1) != kind:
            raise HTTPError(404, "not_found", "no such frame")
        path = self.dir / name
        if path.is_file():
            st = path.stat()
            return path, f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
        if kind == "noisy":                                      # an older output: cut the 1-SPP panel out of the compare image
            compare = self.dir / f"compare_{m.group(2)}.png"
            if compare.is_file():
                st = compare.stat()
                key = (str(compare), st.st_mtime_ns)
                data = self.cache.get(key)
                if data is None:
                    data = self._derive_noisy(compare)
                    self.cache.put(key, data)
                return data, f'"{st.st_mtime_ns:x}-{st.st_size:x}-n"'
        raise HTTPError(404, "not_found", "no such frame")

    def _derive_noisy(self, compare):
        from PIL import Image
        report = self.report() or {}
        res = report.get("resolution") or {}
        try:
            left, _ = S.compare_panels(Image.open(compare), int(res["width"]), int(res["height"]))
        except (KeyError, TypeError, ValueError, S.InputError) as exc:
            raise HTTPError(404, "not_found", f"the 1-SPP panel cannot be cut out of {compare.name}: {exc}") from None
        buf = io.BytesIO()
        Image.fromarray(left).save(buf, format="PNG", compress_level=1)
        return buf.getvalue()


# --------------------------------------------------------------------------- #
# jobs
# --------------------------------------------------------------------------- #
class Job:
    """One upload and everything that follows. All mutable state is guarded by `lock`; `cond` wakes the SSE streams."""

    def __init__(self, kind, name, settings, directory):
        self.kind, self.name, self.settings, self.dir = kind, name, settings, Path(directory)
        self.id = self.dir.name if re.fullmatch(JOB_ID, self.dir.name) else uuid.uuid4().hex     # the folder is named by the id (JobManager.create_dir)
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.state, self.stage, self.queue_position = "queued", "queued", 0
        self.progress = {"stage": "queued", "frame": 0, "total": None, "fraction": None, "eta_seconds": None, "message": ""}
        self.created_at, self.started_at, self.finished_at = time.time(), None, None
        self.error, self.report, self.frames, self.artifacts = None, None, None, {"exrs": False, "pngs": False, "video": None, "report": False, "passes": False}
        self.preset = settings["resolution"] if settings["resolution"] != "auto" else None
        self.proc, self.cancel_requested, self.dir_removed = None, False, False
        self.events, self.next_event, self.log, self.log_count = [], 1, collections.deque(maxlen=LOG_KEEP), 0
        self.stage_started = time.monotonic()
        if settings.get("frames"):
            self.progress["total"] = settings["frames"][1] - settings["frames"][0] + 1

    @property
    def stages(self):
        return STAGES[self.kind]

    def path(self, name):
        return self.dir / name

    # ---- events
    def emit(self, type_, data):
        with self.lock:
            eid = self.next_event
            self.next_event += 1
            self.events.append((eid, type_, data))
            if len(self.events) > EVENT_KEEP:
                del self.events[:len(self.events) - EVENT_KEEP]
            self.cond.notify_all()
            return eid

    def add_log(self, line):
        line = str(line).rstrip("\r\n")[:LINE_MAX]
        with self.lock:
            self.log_count += 1
            self.log.append(line)
            i = self.log_count
        self.emit("log", {"i": i, "line": line})

    def _state_event(self):
        self.emit("state", {"state": self.state, "stage": self.stage, "queue_position": self.queue_position, "error": self.error})

    def _progress_event(self):
        self.emit("progress", dict(self.progress))

    # ---- transitions
    def start(self):
        """queued -> running; False when the job was cancelled in the meantime (it must not start then)."""
        with self.lock:
            if self.state != "queued" or self.cancel_requested:
                return False
            self.state, self.stage, self.queue_position, self.started_at = "running", "preparing", 0, time.time()
            self.stage_started = time.monotonic()
            self.progress = {"stage": "preparing", "frame": 0, "total": self.progress.get("total"), "fraction": None, "eta_seconds": None, "message": "preparing"}
        self._state_event()
        self._progress_event()
        return True

    def set_stage(self, stage):
        with self.lock:
            if self.stage == stage or self.state != "running":
                return
            self.stage, self.stage_started = stage, time.monotonic()
            self.progress = {"stage": stage, "frame": 0, "total": None, "fraction": None, "eta_seconds": None, "message": stage}
        self._state_event()
        self._progress_event()

    def set_progress(self, frame, total, message=None):
        with self.lock:
            elapsed = time.monotonic() - self.stage_started
            eta = elapsed / frame * (total - frame) if frame > 0 and total >= frame else None
            self.progress = {"stage": self.stage, "frame": frame, "total": total, "fraction": (frame / total) if total else None,
                             "eta_seconds": eta, "message": message or f"frame {frame}/{total}"}
        self._progress_event()

    def finish(self, state, error=None):
        with self.lock:
            self.state, self.stage, self.error, self.finished_at, self.queue_position, self.proc = state, state, error, time.time(), 0, None
            if state == "done":
                self.progress = {"stage": "done", "frame": self.progress.get("total") or 0, "total": self.progress.get("total"), "fraction": 1.0, "eta_seconds": 0.0, "message": "done"}
        self._state_event()
        self._progress_event()
        self.emit("end", {"state": state})

    def wait_terminal(self, timeout):
        end = time.monotonic() + timeout
        with self.cond:
            while self.state not in TERMINAL and time.monotonic() < end:
                self.cond.wait(0.2)
            return self.state in TERMINAL

    # ---- views
    def to_json(self, with_report=True):
        with self.lock:
            return {"id": self.id, "kind": self.kind, "name": self.name, "state": self.state, "stage": self.stage, "stages": list(self.stages),
                    "queue_position": self.queue_position, "progress": dict(self.progress), "settings": settings_echo(self.settings),
                    "created_at": self.created_at, "started_at": self.started_at, "finished_at": self.finished_at, "error": self.error,
                    "frames": self.frames, "artifacts": dict(self.artifacts), "report": self.report if with_report else None,
                    "event_id": self.next_event - 1, "deletable": self.state in TERMINAL, "cancellable": self.state in ("queued", "running")}

    def events_since(self, last):
        with self.lock:
            return [(eid, typ, data) for eid, typ, data in self.events if eid > last]


class DemoJob:
    """The local demo output as a finished, read-only 'job' with the id demo."""

    id, kind, name, state = "demo", "demo", "demo", "done"

    def __init__(self, directory, cache):
        self.dir, self.view = Path(directory), OutputView(directory, cache)
        self.name = f"Demo: {self.dir.name}"

    def to_json(self, with_report=True):
        report = self.view.report()
        info = self.view.frames_info(report)
        n = len(info["labels"])
        return {"id": "demo", "kind": "demo", "name": self.name, "state": "done", "stage": "done", "stages": [], "queue_position": 0,
                "progress": {"stage": "done", "frame": n, "total": n, "fraction": 1.0, "eta_seconds": 0.0, "message": "demo output"},
                "settings": {}, "created_at": None, "started_at": None, "finished_at": None, "error": None, "frames": info,
                "artifacts": self.view.artifacts(), "report": report if with_report else None, "event_id": 0, "deletable": False, "cancellable": False}


@dataclass
class UIConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    jobs_dir: object = None
    demo_dir: object = None
    max_upload_mb: float = 500
    max_unzip_mb: float = 2048
    max_zip_files: int = 4096
    max_queue: int = 4
    job_ttl_hours: float = 24.0
    job_timeout_min: float = 120.0
    blender: object = None
    allow_autoexec_option: bool = True
    probe: bool = True
    verbose: bool = False
    require_graph: bool = True                                  # False: do not check that the preset's .onnx exists (tests with a stand-in child process)
    command_factory: object = None                              # tests: callable(job, cfg) -> argv instead of the real command
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    python: str = sys.executable

    @property
    def max_upload_bytes(self):
        return int(self.max_upload_mb * MiB)

    @property
    def max_unzip_bytes(self):
        return int(self.max_unzip_mb * MiB)


def build_command(job, cfg):
    """The child process of a job: the bridge for a scene, the sequence denoiser for an EXR zip. List-form argv only; nothing the client sent is interpreted."""
    s = job.settings
    if job.kind == "blend":
        cmd = [cfg.python, str(ROOT / "scripts" / "render_and_denoise.py"), "--blend", str(job.path("scene.blend")), "--output", str(job.path("output")),
               "--res", job.preset, "--spp", str(s["spp"]), "--seed", str(s["seed"]), "--work-dir", str(job.path("work")), "--save-compare", "--save-noisy-png",
               "--timeout", f"{cfg.job_timeout_min * 60:g}"]
        if cfg.blender:
            cmd += ["--blender", str(cfg.blender)]
        if s["frames"]:
            cmd += ["--frames", f"{s['frames'][0]}:{s['frames'][1]}"]
        if s["keep_passes"]:
            cmd.append("--keep-passes")
        if s["allow_autoexec"]:
            cmd.append("--allow-autoexec")
    else:
        cmd = [cfg.python, str(ROOT / "runtime" / "denoise_seq.py"), "--input", str(job.path("input")), "--output", str(job.path("output")), "--onnx", job.preset,
               "--save-compare", "--save-noisy-png"]
    if s["cut_frames"]:
        cmd += ["--cut-frames", ",".join(map(str, s["cut_frames"]))]
    if s["spatial_only"]:
        cmd.append("--spatial-only")
    if s["sky_history"] != "reset":
        cmd += ["--sky-history", s["sky_history"]]
    return cmd


class WindowsJob:
    """Windows only: a job object with KILL_ON_JOB_CLOSE. Every child we start joins it, so Blender and the denoiser die with this server even when it is killed or crashes
    (best effort: any failure is ignored, Cancel and shutdown use taskkill /T /F anyway)."""

    def __init__(self):
        self.handle = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount",
                                                              "WriteTransferCount", "OtherTransferCount")]

            class BASIC(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER), ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER), ("LimitFlags", wintypes.DWORD),
                            ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

            class EXTENDED(ctypes.Structure):
                _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.OpenProcess.restype = wintypes.HANDLE
            handle = k32.CreateJobObjectW(None, None)
            info = EXTENDED()
            info.BasicLimitInformation.LimitFlags = 0x2000                      # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if handle and k32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
                self.handle, self._k32 = handle, k32
        except Exception:  # noqa: BLE001
            self.handle = None

    def adopt(self, proc):
        if not self.handle:
            return
        try:
            process = self._k32.OpenProcess(0x0100 | 0x0001, False, proc.pid)   # PROCESS_SET_QUOTA | PROCESS_TERMINATE
            if process:
                self._k32.AssignProcessToJobObject(self.handle, process)
                self._k32.CloseHandle(process)
        except Exception:  # noqa: BLE001
            pass


class JobManager:
    """The single-worker queue: jobs run strictly one at a time (two Blender / ONNX Runtime sessions would fight for a 6 GB GPU)."""

    def __init__(self, cfg, jobs_dir):
        self.cfg, self.jobs_dir = cfg, Path(jobs_dir)
        self.jobs, self.queue, self.active = {}, collections.deque(), None
        self.cond = threading.Condition(threading.RLock())
        self.stop = threading.Event()
        self.os_job = WindowsJob()
        self.worker = threading.Thread(target=self._loop, name="luminart-worker", daemon=True)
        self.cleaner = threading.Thread(target=self._clean_loop, name="luminart-cleaner", daemon=True)

    def start(self):
        self.worker.start()
        self.cleaner.start()

    # ---- bookkeeping
    def occupied(self):
        with self.cond:
            return len(self.queue) + (1 if self.active else 0)

    def has_room(self):
        return self.occupied() < self.cfg.max_queue

    def create_dir(self):
        """A fresh, marked job folder under the jobs root."""
        d = self.jobs_dir / uuid.uuid4().hex
        d.mkdir(parents=True)
        (d / MARKER).write_text(json.dumps({"created": time.time()}), encoding="utf-8")
        return d

    def submit(self, job):
        with self.cond:
            if not self.has_room():
                raise HTTPError(429, "queue_full", f"{self.occupied()} jobs are already queued or running (the limit is {self.cfg.max_queue}); try again when one has finished")
            self.jobs[job.id] = job
            self.queue.append(job)
            self._renumber()
            self.cond.notify_all()
            position = job.queue_position
        job._state_event()
        return position

    def _renumber(self):
        for i, queued in enumerate(self.queue, start=1):
            if queued.queue_position != i:
                queued.queue_position = i
                queued._state_event()

    def get(self, job_id):
        with self.cond:
            return self.jobs.get(job_id)

    def listing(self):
        with self.cond:
            return sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)

    # ---- cancel / delete
    def cancel(self, job):
        with self.cond:
            if job.state == "queued":
                with contextlib.suppress(ValueError):
                    self.queue.remove(job)
                self._renumber()
                job.cancel_requested = True
                job.finish("cancelled")
                queued = True
            elif job.state == "running":
                job.cancel_requested = True
                queued = False
            else:
                raise HTTPError(409, "not_cancellable", f"the job is {job.state}: only queued or running jobs can be cancelled")
        if queued:
            self._discard_dir(job)
        else:
            kill_tree(job.proc)
            job.wait_terminal(60)

    def delete(self, job):
        with self.cond:
            if job.state not in TERMINAL:
                raise HTTPError(409, "not_deletable", f"the job is {job.state}: cancel it first")
            self.jobs.pop(job.id, None)
        return self._discard_dir(job)

    def _discard_dir(self, job):
        """Remove the job's own folder (checked to be a direct, marked child of the jobs root)."""
        d = job.dir
        if d.parent.resolve() != self.jobs_dir.resolve() or not (d / MARKER).exists():
            if d.exists():
                job.add_log(f"refusing to delete {d}: it is not a marked folder of this server")
            return False
        job.dir_removed = remove_tree(d)
        return job.dir_removed

    def shutdown(self):
        self.stop.set()
        with self.cond:
            active = self.active
            self.cond.notify_all()
        if active is not None:
            active.cancel_requested = True
            kill_tree(active.proc)
        self.worker.join(30)

    # ---- the worker
    def _loop(self):
        while not self.stop.is_set():
            with self.cond:
                while not self.queue and not self.stop.is_set():
                    self.cond.wait(0.5)
                if self.stop.is_set():
                    return
                job = self.queue.popleft()
                self.active = job
                self._renumber()
            try:
                self.run_job(job)
            except BaseException as exc:  # noqa: BLE001  (a bug must not kill the worker)
                if job.state not in TERMINAL:
                    job.add_log(traceback.format_exc())
                    job.finish("failed", f"internal error: {type(exc).__name__}: {exc}")
            finally:
                with self.cond:
                    self.active = None
                    self.cond.notify_all()

    def _clean_loop(self):
        while not self.stop.wait(30):
            self.clean_expired()

    def clean_expired(self, now=None):
        """Delete the finished jobs that are older than the TTL (and their folders). -> how many."""
        ttl = self.cfg.job_ttl_hours * 3600
        now = time.time() if now is None else now
        removed = 0
        if ttl <= 0:
            return 0
        for job in self.listing():
            if job.state in TERMINAL and job.finished_at and now - job.finished_at > ttl:
                with contextlib.suppress(HTTPError):
                    self.delete(job)
                    removed += 1
        return removed

    def run_job(self, job):
        cfg = self.cfg
        if not job.start():
            return
        try:
            self._prepare(job)
            if job.cancel_requested:
                raise Cancelled()
            argv = cfg.command_factory(job, cfg) if cfg.command_factory else build_command(job, cfg)
            job.set_stage("rendering" if job.kind == "blend" else "denoising")
            self._run_process(job, argv)
            job.set_stage("packaging")
            self._package(job)
            job.finish("done")
        except Cancelled:
            self._discard_dir(job)
            job.finish("cancelled")
        except (JobError, HTTPError) as exc:
            self._free_inputs(job)
            job.finish("failed", getattr(exc, "message", None) or str(exc))

    # ---- the stages
    def _prepare(self, job):
        cfg = self.cfg
        if job.kind == "zip":
            plan = inspect_zip(job.path("upload.zip"), max_files=cfg.max_zip_files, max_bytes=cfg.max_unzip_bytes)
            job.add_log(f"unpacking {len(plan)} file(s) from {job.name} ...")
            extract_sequence(job.path("upload.zip"), plan, job.path("input"), max_bytes=cfg.max_unzip_bytes, cancelled=lambda: job.cancel_requested)
            job.path("upload.zip").unlink(missing_ok=True)
            try:
                info = S.read_sequence(job.path("input"))
                S.resolve_cuts(job.settings["cut_frames"], info.labels)
            except S.InputError as exc:
                raise JobError(str(exc)) from None
            match = [name for name, (w, h, _) in S.PRESETS.items() if (w, h) == (info.width, info.height)]
            if not match:
                raise JobError(f"the frames are {info.width}x{info.height}; the static graphs are " + ", ".join(f"{n} = {w}x{h}" for n, (w, h, _) in S.PRESETS.items()) +
                               ". Frames are never resized: render at one of those sizes (scripts/render_and_denoise.py --res does).")
            if job.preset and job.preset != match[0]:
                raise JobError(f"the frames are {info.width}x{info.height} ({match[0]}) but resolution {job.preset} was chosen: use Auto or {match[0]}")
            job.preset = match[0]
            job.progress["total"] = info.n
            job.add_log(f"{info.n} frame(s) {info.width}x{info.height} -> preset {job.preset}")
        graph = ROOT / "checkpoints" / S.PRESETS[job.preset][2]
        if cfg.require_graph and not graph.is_file():
            raise JobError(f"the {job.preset} graph {graph.name} is not exported ({S.available_graphs()}): run src/export_onnx.py")
        if job.kind == "blend" and not cfg.blender:
            raise JobError("Blender was not found (pass --blender, set LUMINART_BLENDER or put blender on PATH)")

    def _run_process(self, job, argv):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL, "text": True, "encoding": "utf-8", "errors": "replace",
                  "bufsize": 1, "env": env, "cwd": str(ROOT)}
        if os.name != "nt":
            kwargs["start_new_session"] = True
        tail = collections.deque(maxlen=60)
        with job.lock:
            if job.cancel_requested:
                raise Cancelled()
            try:
                proc = subprocess.Popen(argv, **kwargs)
            except OSError as exc:
                raise JobError(f"could not start {Path(argv[0]).name}: {exc}") from exc
            job.proc = proc
        self.os_job.adopt(proc)
        job.add_log("$ " + " ".join(Path(a).name if os.sep in a else a for a in argv[1:4]) + " ...")

        def pump():
            for line in proc.stdout:
                tail.append(line.rstrip("\r\n"))
                job.add_log(line)
                parse_progress(job, line.rstrip("\r\n"))

        reader = threading.Thread(target=pump, name="luminart-log", daemon=True)
        reader.start()
        deadline = time.monotonic() + self.cfg.job_timeout_min * 60 * 2 if self.cfg.job_timeout_min else None
        timed_out = False
        while True:
            try:
                code = proc.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if job.cancel_requested:
                    kill_tree(proc)
                elif deadline and time.monotonic() > deadline:
                    timed_out = True
                    kill_tree(proc)
        reader.join(15)
        with contextlib.suppress(Exception):
            proc.stdout.close()
        with job.lock:
            job.proc = None
        if job.cancel_requested:
            raise Cancelled()
        if timed_out:
            raise JobError("the job did not finish within its time limit and was killed")
        if code != 0:
            raise JobError(failure_text(list(tail), code))

    def _package(self, job):
        view = OutputView(job.path("output"))
        report = view.report()
        if report is None:
            raise JobError("the run finished but wrote no readable report.json")
        job.report = report
        job.frames = view.frames_info(report)
        job.artifacts = view.artifacts()
        if job.kind == "blend" and job.settings["keep_passes"] and job.path("work").joinpath("meta.json").is_file():
            job.artifacts["passes"] = True
        if job.kind == "zip":
            remove_tree(job.path("input"))                      # the uploaded passes are big and no longer needed
        if job.kind == "blend" and not job.settings["keep_passes"]:
            remove_tree(job.path("work"))
        job.add_log("results are ready")

    def _free_inputs(self, job):
        for name in ("upload.zip", "input", "scene.blend", "work"):
            p = job.path(name)
            if p.is_dir():
                remove_tree(p)
            elif p.exists():
                with contextlib.suppress(OSError):
                    p.unlink()


def sweep_orphans(jobs_dir, ttl_hours, known=()):
    """At startup: remove marked job folders of an earlier run that are older than the TTL. Unmarked folders are never touched."""
    removed = 0
    ttl = ttl_hours * 3600
    for d in Path(jobs_dir).iterdir() if Path(jobs_dir).is_dir() else ():
        if d.is_dir() and d.name not in known and re.fullmatch(JOB_ID, d.name) and (d / MARKER).exists():
            if ttl > 0 and time.time() - (d / MARKER).stat().st_mtime > ttl:
                removed += bool(remove_tree(d))
    return removed


# --------------------------------------------------------------------------- #
# probes (GPU / Blender), run once in the background so the server itself never imports torch
# --------------------------------------------------------------------------- #
class HostProbe:
    def __init__(self, cfg):
        self.cfg = cfg
        self.gpu = {"checked": False, "cuda": None, "providers": [], "device": None, "vram_total_gb": None}
        self.blender = {"present": False, "path": None, "version": None}
        path = None
        if cfg.blender:
            path = str(cfg.blender)
        else:
            with contextlib.suppress(SystemExit):
                path = find_blender(None)
        present = bool(path) and (Path(path).is_file() or bool(shutil.which(path)))
        self.blender = {"present": present, "path": path if present else None, "version": None}
        self.ffmpeg = shutil.which("ffmpeg")
        self.adopt = lambda proc: None              # create_server hands the children to the server's Windows job object
        self._closed = threading.Event()
        self._proc = None

    def _child(self, argv, timeout, **kw):
        """stdout of a short-lived child that close() can kill: importing torch takes seconds (a stuck CUDA initialisation much longer) and the probe must not outlive the server."""
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True, **kw)
        self._proc = proc
        self.adopt(proc)
        if self._closed.is_set():                   # close() ran between the Popen and the line above
            kill_tree(proc)
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(proc)
            proc.communicate()
            raise
        finally:
            self._proc = None
        return out

    def close(self):
        """Stop probing: kill the child that is running now (and its children) and start no other."""
        self._closed.set()
        proc = self._proc
        if proc is not None:
            kill_tree(proc)

    def run(self):
        if self._closed.is_set():
            return
        try:
            out = self._child([self.cfg.python, "-I", "-c", PROBE_CODE], 120, cwd=str(ROOT))
            if self._closed.is_set():                   # killed by close(): there is no answer, and an empty one must not read as "no CUDA"
                return
            data = json.loads((out.strip().splitlines() or ["{}"])[-1])
            self.gpu = {"checked": True, "cuda": data.get("cuda"), "providers": data.get("providers", []), "device": data.get("device"),
                        "vram_total_gb": data.get("vram_total_gb"), **({"error": data["error"]} if "error" in data else {})}
        except Exception as exc:  # noqa: BLE001
            self.gpu = {"checked": True, "cuda": None, "providers": [], "device": None, "vram_total_gb": None, "error": f"{type(exc).__name__}: {exc}"}
        if self.blender["present"] and not self._closed.is_set():
            try:
                m = re.search(r"Blender\s+(\d+(?:\.\d+)*)", self._child([self.blender["path"], "--version"], 60))
                self.blender["version"] = m.group(1) if m else None
            except Exception:  # noqa: BLE001
                pass


# --------------------------------------------------------------------------- #
# the HTTP layer
# --------------------------------------------------------------------------- #
class LuminaUI(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"          # on Windows SO_REUSEADDR would let a second server steal the port: SO_EXCLUSIVEADDRUSE instead

    def __init__(self, cfg, manager, probe, demo_dir, cache):
        self.cfg, self.manager, self.probe, self.demo_dir, self.cache = cfg, manager, probe, demo_dir, cache
        self.stopping = threading.Event()
        self.allowed_hosts = None
        if ":" in cfg.host:
            self.address_family = socket.AF_INET6
        super().__init__((cfg.host, cfg.port), Handler)
        port = self.server_address[1]
        self.allow_any_host = cfg.host in ("0.0.0.0", "::", "")
        names = {"127.0.0.1", "localhost", "[::1]"} | ({f"[{cfg.host}]" if ":" in cfg.host else cfg.host} if not self.allow_any_host else set())
        self.allowed_hosts = {f"{n}:{port}" for n in names}
        self.allowed_origins = {f"http://{h}" for h in self.allowed_hosts}

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)       # not HTTPServer.server_bind: its getfqdn() reverse lookup can take seconds on a misconfigured resolver
        host, port = self.server_address[:2]
        self.server_name, self.server_port = host, port

    @property
    def url(self):
        return f"http://{'127.0.0.1' if self.cfg.host in ('0.0.0.0', '') else self.cfg.host}:{self.server_address[1]}/"

    def demo(self):
        return DemoJob(self.demo_dir, self.cache) if self.demo_dir else None

    def close_all(self):
        self.stopping.set()
        self.probe.close()
        self.manager.shutdown()
        self.server_close()


ROUTES = [
    ("GET", r"^/$", "index"),
    ("GET", r"^/favicon\.ico$", "favicon"),
    ("GET", r"^/static/([A-Za-z0-9_.-]+)$", "static"),
    ("GET", r"^/api/health$", "health"),
    ("GET", r"^/api/demo$", "demo"),
    ("GET", r"^/api/jobs$", "jobs_list"),
    ("POST", r"^/api/jobs$", "jobs_create"),
    ("GET", rf"^/api/jobs/({JOB_ID}|demo)$", "job_get"),
    ("DELETE", rf"^/api/jobs/({JOB_ID}|demo)$", "job_delete"),
    ("GET", rf"^/api/jobs/({JOB_ID}|demo)/events$", "job_events"),
    ("POST", rf"^/api/jobs/({JOB_ID}|demo)/cancel$", "job_cancel"),
    ("GET", rf"^/api/jobs/({JOB_ID}|demo)/frames/(noisy|denoised|compare)/([^/]+)$", "job_frame"),
    ("GET", rf"^/api/jobs/({JOB_ID}|demo)/download/(exrs|pngs|video|report|passes)$", "job_download"),
]
COMPILED = [(m, re.compile(p), name) for m, p, name in ROUTES]


class Handler(BaseHTTPRequestHandler):
    server_version = "LuminaRT-UI"
    sys_version = ""
    protocol_version = "HTTP/1.0"                   # one request per connection: streams (SSE, zips) end by closing it
    timeout = 120

    def log_message(self, fmt, *args):
        if self.server.cfg.verbose:
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---- plumbing
    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def _other(self):
        self._dispatch(self.command)

    do_HEAD = do_PUT = do_PATCH = do_OPTIONS = _other

    def _dispatch(self, method):
        self._sent, self._unread = False, 0
        try:
            self._check_host()
            if method not in ("GET", "POST", "DELETE"):
                raise HTTPError(405, "method_not_allowed", f"{method} is not supported")
            url = urlsplit(self.path)
            allowed = []
            for m, rx, name in COMPILED:
                hit = rx.match(url.path)
                if hit:
                    if m == method:
                        if method != "GET":
                            self._check_origin_and_token()
                        return getattr(self, "h_" + name)(*hit.groups(), query=parse_qs(url.query)) or None
                    allowed.append(m)
            if allowed:
                raise HTTPError(405, "method_not_allowed", f"{method} is not allowed here (use {', '.join(sorted(set(allowed)))})")
            raise HTTPError(404, "not_found", "no such endpoint")
        except HTTPError as exc:
            self._send_error(exc)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            self.close_connection = True
        except Exception:  # noqa: BLE001
            if self.server.cfg.verbose:
                traceback.print_exc()
            if not self._sent:
                self._send_error(HTTPError(500, "internal_error", "internal server error"))
            self.close_connection = True

    def _check_host(self):
        if self.server.allow_any_host:
            return
        if (self.headers.get("Host") or "").lower() not in self.server.allowed_hosts:
            raise HTTPError(403, "bad_host", "unexpected Host header (this server only answers to its own address)")

    def _check_origin_and_token(self):
        origin = self.headers.get("Origin")
        if origin is not None and not self.server.allow_any_host and origin.lower() not in self.server.allowed_origins:
            raise HTTPError(403, "bad_origin", "cross-origin requests are not accepted")
        token = self.headers.get("X-LuminaRT-Token") or ""
        if not secrets.compare_digest(token.encode("utf-8", "replace"), self.server.cfg.token.encode("utf-8")):
            raise HTTPError(403, "bad_token", "missing or wrong X-LuminaRT-Token (open the page from this server)")

    def _headers(self, status, ctype, length=None, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self._sent = True

    def _json(self, obj, status=200, extra=None):
        body = dumps(obj)
        self._headers(status, "application/json; charset=utf-8", len(body), {"Cache-Control": "no-store", **(extra or {})})
        self.wfile.write(body)

    def _drain(self, limit=64 * MiB):
        """Read (and drop) the unread part of a request body before answering an error, so the client sees the answer instead of a reset connection."""
        left = min(self._unread, limit)
        while left > 0:
            data = self.rfile.read(min(CHUNK, left))
            if not data:
                break
            left -= len(data)
        self._unread = 0

    def _drain_unknown(self, limit=4 * MiB):
        """The length of a chunked body is unknown: take what is already on its way (a few MiB, a short timeout) before answering."""
        with contextlib.suppress(OSError, ValueError):
            self.connection.settimeout(0.5)
            left = limit
            while left > 0:
                data = self.rfile.read1(min(CHUNK, left))
                if not data:
                    break
                left -= len(data)

    def _send_error(self, exc):
        with contextlib.suppress(OSError):
            if self._unread:
                self._drain()
        if not self._sent:
            self._json({"error": exc.message, "code": exc.code}, exc.status)

    def _file(self, path, ctype, etag, extra=None):
        if self.headers.get("If-None-Match") == etag:
            self._headers(304, ctype, 0, {"ETag": etag})
            return
        if isinstance(path, (bytes, bytearray)):
            self._headers(200, ctype, len(path), {"ETag": etag, "Cache-Control": "private, max-age=300", **(extra or {})})
            self.wfile.write(path)
            return
        path = Path(path)
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            self._headers(200, ctype, size, {"ETag": etag, "Cache-Control": "private, max-age=300", **(extra or {})})
            while chunk := f.read(CHUNK):
                self.wfile.write(chunk)

    def _job(self, job_id):
        if job_id == "demo":
            demo = self.server.demo()
            if demo is None:
                raise HTTPError(404, "no_demo", "no demo output is configured (--demo-dir)")
            return demo
        job = self.server.manager.get(job_id)
        if job is None:
            raise HTTPError(404, "no_such_job", "no such job (it may have been deleted or expired)")
        return job

    def _view(self, job):
        if isinstance(job, DemoJob):
            return job.view
        return OutputView(job.path("output"), self.server.cache)

    # ---- pages
    def h_index(self, query=None):
        path = STATIC_DIR / "index.html"
        if not path.is_file():
            raise HTTPError(503, "ui_missing", "runtime/web_static/index.html is missing")
        body = path.read_text(encoding="utf-8").replace(TOKEN_PLACEHOLDER, self.server.cfg.token).encode("utf-8")
        self._headers(200, "text/html; charset=utf-8", len(body), {"Cache-Control": "no-store", "Content-Security-Policy": CSP})
        self.wfile.write(body)

    def h_favicon(self, query=None):
        path = STATIC_DIR / "favicon.svg"
        if not path.is_file():
            self._headers(204, "image/x-icon", 0)
            return
        self._file(path, "image/svg+xml", f'"{path.stat().st_mtime_ns:x}"')

    def h_static(self, name, query=None):
        ctype = STATIC_FILES.get(name)
        path = STATIC_DIR / name
        if ctype is None or not path.is_file():
            raise HTTPError(404, "not_found", "no such file")
        body = path.read_bytes()
        self._headers(200, ctype, len(body), {"Cache-Control": "no-cache", "Content-Security-Policy": CSP})
        self.wfile.write(body)

    # ---- api
    def h_health(self, query=None):
        srv, cfg = self.server, self.server.cfg
        presets = {}
        for name, (w, h, graph) in S.PRESETS.items():
            presets[name] = {"width": w, "height": h, "graph": graph, "graph_present": (ROOT / "checkpoints" / graph).is_file(), **PRESET_INFO[name]}
        active = srv.manager.active
        demo = srv.demo()
        demo_info = {"available": False, "name": None, "frames": 0}
        if demo is not None:
            labels = demo.view.labels(demo.view.report())
            demo_info = {"available": bool(labels), "name": demo.dir.name, "frames": len(labels)}
        self._json({"ok": True, "version": VERSION, "server": {"host": cfg.host, "port": srv.server_address[1], "loopback": is_loopback(cfg.host)},
                    "presets": presets, "gpu": srv.probe.gpu, "ffmpeg": {"present": bool(srv.probe.ffmpeg), "path": srv.probe.ffmpeg}, "blender": srv.probe.blender,
                    "demo": demo_info, "limits": {"max_upload_mb": cfg.max_upload_mb, "max_unzip_mb": cfg.max_unzip_mb, "job_ttl_hours": cfg.job_ttl_hours,
                                                  "max_queue": cfg.max_queue, "autoexec_allowed": cfg.allow_autoexec_option},
                    "active_job": {"id": active.id, "state": active.state, "stage": active.stage} if active else None,
                    "queue_length": len(srv.manager.queue)})

    def h_demo(self, query=None):
        demo = self.server.demo()
        if demo is None or not demo.view.labels(demo.view.report()):
            self._json({"available": False, "reason": "no demo output found: pass --demo-dir with a denoise_seq / render_and_denoise output folder"})
            return
        self._json({"available": True, "job": demo.to_json()})

    def h_jobs_list(self, query=None):
        self._json({"jobs": [j.to_json(with_report=False) for j in self.server.manager.listing()]})

    def h_job_get(self, job_id, query=None):
        job = self._job(job_id)
        body = job.to_json()
        since = (query or {}).get("since")
        if since and isinstance(job, Job):
            try:
                last = int(since[0])
            except ValueError:
                raise HTTPError(400, "bad_request", "since must be an integer") from None
            body["events"] = [{"id": eid, "type": typ, "data": data} for eid, typ, data in job.events_since(last)]
        self._json(body)

    def h_job_cancel(self, job_id, query=None):
        job = self._job(job_id)
        if not isinstance(job, Job):
            raise HTTPError(409, "not_cancellable", "the demo output cannot be cancelled")
        self.server.manager.cancel(job)
        self._json(job.to_json())

    def h_job_delete(self, job_id, query=None):
        job = self._job(job_id)
        if not isinstance(job, Job):
            raise HTTPError(409, "not_deletable", "the demo output cannot be deleted")
        removed = self.server.manager.delete(job)
        self._json({"deleted": True, "files_removed": bool(removed)})

    def h_job_frame(self, job_id, kind, name, query=None):
        data, etag = self._view(self._job(job_id)).frame(kind, name)
        self._file(data, "image/png", etag)

    def h_job_download(self, job_id, artifact, query=None):
        job = self._job(job_id)
        view = self._view(job)
        tag = "demo" if job_id == "demo" else job_id[:8]
        if artifact == "report":
            path = view.dir / "report.json"
            if not path.is_file():
                raise HTTPError(404, "not_found", "no report.json")
            self._file(path, "application/json", f'"{path.stat().st_mtime_ns:x}-{path.stat().st_size:x}"', {"Content-Disposition": f'attachment; filename="luminart_{tag}_report.json"'})
            return
        if artifact == "video":
            name = view.video()
            if not name:
                raise HTTPError(404, "not_found", "no compare video was written (MP4 needs ffmpeg on PATH; a GIF is written for up to 120 frames)")
            path = view.dir / name
            self._file(path, "video/mp4" if name.endswith(".mp4") else "image/gif", f'"{path.stat().st_mtime_ns:x}-{path.stat().st_size:x}"',
                       {"Content-Disposition": f'attachment; filename="luminart_{tag}_{name}"'})
            return
        if artifact == "passes":
            work = job.path("work") if isinstance(job, Job) else None
            files = sorted(p for p in work.glob("*") if p.is_file() and MEMBER_NAME.match(p.name)) if work and work.is_dir() and job.artifacts.get("passes") else []
        else:
            files = view.files_for(artifact)
        if not files:
            raise HTTPError(404, "not_found", f"nothing to download for {artifact!r}")
        self._headers(200, "application/zip", None, {"Content-Disposition": f'attachment; filename="luminart_{tag}_{artifact}.zip"', "Cache-Control": "no-store"})
        stream_zip(self.wfile, files)
        self.close_connection = True

    def h_job_events(self, job_id, query=None):
        job = self._job(job_id)
        if not isinstance(job, Job):
            raise HTTPError(404, "no_events", "the demo output has no event stream")
        try:
            last = int(self.headers.get("Last-Event-ID") or 0)
        except ValueError:
            last = 0
        self._headers(200, "text/event-stream; charset=utf-8", None, {"Cache-Control": "no-store", "X-Accel-Buffering": "no", "Connection": "close"})

        def write(eid, typ, data):
            payload = json.dumps(json_safe(data), ensure_ascii=True, separators=(",", ":"))
            self.wfile.write(f"id: {eid}\nevent: {typ}\ndata: {payload}\n\n".encode("ascii"))
            self.wfile.flush()

        write(job.next_event - 1, "snapshot", job.to_json(with_report=False))
        idle = 0
        while not self.server.stopping.is_set():
            with job.cond:
                if not job.events_since(last) and job.state not in TERMINAL:
                    job.cond.wait(1.0)
                batch = job.events_since(last)
                done = job.state in TERMINAL
            for eid, typ, data in batch:
                write(eid, typ, data)
                last = eid
                idle = 0
                if typ == "end":
                    return
            if not batch:
                idle += 1
                if idle >= 15:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    idle = 0
                if done:
                    return

    def h_jobs_create(self, query=None):
        srv, cfg, mgr = self.server, self.server.cfg, self.server.manager
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = None
        if length is not None:
            self._unread = max(0, length)                # from here on every rejection drains the body first, so the client reads the answer instead of a reset
        ctype = self.headers.get("Content-Type", "")
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            self._drain_unknown()
            raise HTTPError(411, "length_required", "chunked uploads are not supported: send a Content-Length")
        if length is None:
            raise HTTPError(411, "length_required", "a Content-Length header is required")
        if not ctype.lower().startswith("multipart/form-data"):
            raise HTTPError(415, "unsupported_media_type", "send multipart/form-data with the fields settings (JSON) and file (.blend or .zip)")
        if length > cfg.max_upload_bytes + MiB:
            raise HTTPError(413, "too_large", f"the upload is larger than the limit of {cfg.max_upload_mb} MiB")
        if not mgr.has_room():
            raise HTTPError(429, "queue_full", f"{mgr.occupied()} jobs are already queued or running (the limit is {cfg.max_queue}); try again when one has finished")
        free = shutil.disk_usage(mgr.jobs_dir).free
        if free < 3 * length:
            raise HTTPError(507, "no_space", f"not enough free disk space for this upload ({free / MiB:.0f} MiB free)")
        directory = mgr.create_dir()
        try:
            class Counting:   # keep self._unread honest while the parser reads
                def __init__(inner, rfile):
                    inner.rfile = rfile

                def read(inner, n):
                    data = inner.rfile.read(n)
                    self._unread -= len(data)
                    return data

            fields, files = parse_multipart(Counting(self.rfile), ctype, length, dest=directory, max_file_bytes=cfg.max_upload_bytes)
            self._unread = 0
            upload = files.get("file")
            if upload is None:
                raise HTTPError(400, "no_file", "the form has no file part")
            ext = Path(upload.filename).suffix.lower()
            if ext not in (".blend", ".zip"):
                raise HTTPError(415, "bad_extension", f"only .blend and .zip files are accepted, not {ext or 'a file without an extension'}")
            kind = "blend" if ext == ".blend" else "zip"
            try:
                raw = json.loads(fields.get("settings") or "{}")
            except ValueError:
                raise HTTPError(400, "bad_settings", "settings is not valid JSON") from None
            settings = validate_settings(kind, raw, allow_autoexec_option=cfg.allow_autoexec_option)
            if upload.size == 0:
                raise HTTPError(400, "empty_file", "the uploaded file is empty")
            if kind == "blend":
                with open(upload.path, "rb") as f:
                    head = f.read(8)
                if not (head.startswith(b"BLENDER") or head[:2] == b"\x1f\x8b" or head[:4] == b"\x28\xb5\x2f\xfd"):     # plain, gzip, zstd .blend
                    raise HTTPError(400, "not_a_blend", "this is not a Blender file (it does not start with a .blend header)")
                if not cfg.blender:
                    raise HTTPError(400, "no_blender", "Blender was not found on this machine (start the UI with --blender PATH or set LUMINART_BLENDER)")
                if cfg.require_graph and not (ROOT / "checkpoints" / S.PRESETS[settings["resolution"]][2]).is_file():
                    raise HTTPError(400, "graph_missing", f"the {settings['resolution']} graph is not exported: {S.available_graphs()}")
                os.replace(upload.path, directory / "scene.blend")
            else:
                if not zipfile.is_zipfile(upload.path):
                    raise HTTPError(400, "bad_zip", "this is not a zip file")
                inspect_zip(upload.path, max_files=cfg.max_zip_files, max_bytes=cfg.max_unzip_bytes)       # names, flags and declared sizes: zip slip, bombs
                os.replace(upload.path, directory / "upload.zip")
            job = Job(kind, upload.filename, settings, directory)
            mgr.submit(job)
        except BaseException:
            remove_tree(directory, attempts=8, delay=0.1)
            raise
        self._json({"job_id": job.id, "job": job.to_json(with_report=False)}, 202)


# --------------------------------------------------------------------------- #
# assembly and the command line
# --------------------------------------------------------------------------- #
def default_demo_dir():
    """$LUMINART_DEMO_DIR, else the v3.0.1 replay of the 10 s test shot in the user's Downloads (the developer's scratch folder), if either exists."""
    for candidate in (os.environ.get("LUMINART_DEMO_DIR"), Path.home() / "Downloads" / "luminart_demo_10s" / "outputs_512_v301"):
        if candidate and (Path(candidate) / "report.json").is_file():
            return Path(candidate)
    return None


def create_server(cfg):
    """Validate the configuration, prepare the jobs folder, start the worker and (optionally) the host probe -> a LuminaUI that is bound but not yet serving."""
    jobs_dir = check_jobs_dir(cfg.jobs_dir or Path(tempfile.gettempdir()) / "luminart_ui_jobs", cfg.demo_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    sweep_orphans(jobs_dir, cfg.job_ttl_hours)
    manager = JobManager(cfg, jobs_dir)
    probe = HostProbe(cfg)
    probe.adopt = manager.os_job.adopt
    demo_dir = Path(cfg.demo_dir).resolve() if cfg.demo_dir else default_demo_dir()
    if cfg.blender is None and probe.blender["present"]:
        cfg.blender = probe.blender["path"]
    srv = LuminaUI(cfg, manager, probe, demo_dir, LRU())
    manager.start()
    if cfg.probe:
        threading.Thread(target=probe.run, name="luminart-probe", daemon=True).start()
    return srv


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="LuminaRT local web UI: drag a .blend or an EXR sequence (.zip) onto the page, denoise it, scrub before / after.")
    ap.add_argument("--host", default="127.0.0.1", help="address to bind (default %(default)s: this machine only)")
    ap.add_argument("--port", type=int, default=8765, help="port (default %(default)s; 0 picks a free one)")
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    ap.add_argument("--demo-dir", default=None, help="a finished output folder for the instant demo (default: $LUMINART_DEMO_DIR or ~/Downloads/luminart_demo_10s/outputs_512_v301)")
    ap.add_argument("--jobs-dir", default=None, help="where uploads and results live (default %%TEMP%%\\luminart_ui_jobs); never inside dataset/, checkpoints/, runs/ or the repository")
    ap.add_argument("--max-upload-mb", type=int, default=500, help="largest upload (default %(default)s MiB)")
    ap.add_argument("--max-unzip-mb", type=int, default=2048, help="largest unpacked EXR zip (default %(default)s MiB)")
    ap.add_argument("--max-queue", type=int, default=4, help="jobs allowed to be queued or running at once (default %(default)s)")
    ap.add_argument("--job-ttl-hours", type=float, default=24.0, help="finished jobs are deleted after this many hours (0 = keep them; default %(default)s)")
    ap.add_argument("--job-timeout-min", type=float, default=120.0, help="minutes each phase of a job may take (default %(default)s)")
    ap.add_argument("--blender", default=None, help="blender executable (default: $LUMINART_BLENDER, PATH, the newest C:\\Program Files install)")
    ap.add_argument("--no-autoexec-option", action="store_true", help="refuse jobs that ask to run the scene's own Python (drivers, scripts)")
    ap.add_argument("--no-probe", action="store_true", help="do not probe the GPU / Blender at startup")
    ap.add_argument("--open-delay", type=float, default=0.6, help=argparse.SUPPRESS)
    ap.add_argument("-v", "--verbose", action="store_true", help="log every request")
    args = ap.parse_args(argv)
    if not 0 <= args.port <= 65535:
        ap.error("--port must be between 0 and 65535")
    return args


def main(argv=None):
    args = parse_args(argv)
    cfg = UIConfig(host=args.host, port=args.port, jobs_dir=args.jobs_dir, demo_dir=args.demo_dir, max_upload_mb=args.max_upload_mb, max_unzip_mb=args.max_unzip_mb,
                   max_queue=args.max_queue, job_ttl_hours=args.job_ttl_hours, job_timeout_min=args.job_timeout_min, blender=args.blender,
                   allow_autoexec_option=not args.no_autoexec_option, probe=not args.no_probe, verbose=args.verbose)
    try:
        srv = create_server(cfg)
    except ValueError as exc:
        sys.exit(f"web_ui: error: {exc}")
    except OSError as exc:
        sys.exit(f"web_ui: error: cannot listen on {cfg.host}:{cfg.port}: {exc} (is another UI running? pass --port)")
    print(f"LuminaRT UI {VERSION} on {srv.url}  (jobs in {srv.manager.jobs_dir}; Ctrl-C to stop)", flush=True)
    if not is_loopback(cfg.host):
        print(f"WARNING: --host {cfg.host} makes this server reachable from the network: anyone who can reach the port can upload scenes, run Blender and read results. "
              "The page token only stops other websites, not other machines. Use it on a trusted network only.", flush=True)
    if srv.demo_dir:
        print(f"demo output: {srv.demo_dir}", flush=True)
    if args.open:
        threading.Timer(args.open_delay, webbrowser.open, args=(srv.url,)).start()

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    for name in ("SIGBREAK", "SIGTERM"):                        # CTRL_BREAK / a termination request take the same clean path as Ctrl-C: the job tree is killed, the port freed
        if hasattr(signal, name):
            with contextlib.suppress(ValueError, OSError):
                signal.signal(getattr(signal, name), interrupt)
    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nstopping ...", flush=True)
    finally:
        srv.close_all()


if __name__ == "__main__":
    main()
