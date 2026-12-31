"""One command from a Blender scene to denoised frames: a 1-SPP Cycles pass export in headless Blender, then LuminaRT.

    RT\\Scripts\\python.exe scripts\\render_and_denoise.py --blend scene.blend --output clean --frames 1:24 --save-compare
    RT\\Scripts\\python.exe scripts\\render_and_denoise.py --blend still.blend --output clean --frames 1:1 --res 720p

Two phases in two processes, so every byte of Blender's OptiX / CUDA memory is released before inference starts (the ONNX Runtime session
alone takes ~1.1 GB at 720p and ~4.4 GB at 1080p of a 6 GB laptop GPU):
  A  headless Blender (--background --factory-startup --disable-autoexec --python-exit-code 1, with a timeout) runs
     scripts/blender_export_passes.py: Cycles, built-in denoiser off, the dataset's multi-layer EXR passes, meta.json.
  B  runtime/denoise_seq.py on those passes: linear EXRs, ACES + sRGB PNGs, optional side-by-side PNG / MP4 / GIF, report.json.
The .blend is opened read-only by design: nothing saves it, and its SHA-256 is compared before and after (it is recorded in report.json).
Ctrl-C stops Blender / the denoiser (the whole process tree) and removes the pass files this run wrote (exit code 130); with --keep-passes
the passes of a FINISHED export stay.

Frame numbers (--frames, --cut-frames, --ref-frames) are Blender frame numbers; the outputs are named by them (denoised_0001.exr for
Blender frame 1). The scene's own compositor tree, extra view layers, motion blur and render border are bypassed (the export prints what it
changed); the resolution is the preset's (--res), the lens is untouched.
"""
import argparse
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_gen"))
sys.path.insert(0, str(ROOT / "runtime"))
from generate_dataset import blender_command, find_blender  # noqa: E402
import denoise_seq as S  # noqa: E402  (importing it needs no GPU)

WORKER = Path(__file__).resolve().parent / "blender_export_passes.py"
DENOISER = ROOT / "runtime" / "denoise_seq.py"
EXR_BYTES_512 = 9.8e6  # one 512x512 multi-part ZIP frame as Cycles writes it (dataset: 31.1 GB / 3,360 files)
TAIL_LINES = 40
POLL_SECONDS = 0.1  # how often a running child is looked at: a blocking Popen.wait() is not interrupted by Ctrl-C on Windows until it returns
VRAM_WARNING = ("1080p VRAM warning: the ONNX Runtime session alone uses ~4.4 GB of a 6 GB laptop GPU (plus PyTorch's buffers and the "
                "desktop); close other GPU applications (browser, games), or use --res 720p (~1.1 GB).")


class BridgeError(Exception):
    """A failure with a clear message (printed without a traceback, exit code 1)."""


# --------------------------------------------------------------------------- #
# arguments
# --------------------------------------------------------------------------- #
def parse_range(text):
    a, sep, b = text.partition(":")
    try:
        first, last = int(a), int(b if sep else a)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected START:END (e.g. 1:24, or 1:1 for one frame), got {text!r}") from None
    if last < first:
        raise argparse.ArgumentTypeError(f"the end frame {last} is before the start frame {first}")
    return first, last


def parse_ref_frames(text):
    return text if text in ("auto", "all") else S.parse_frame_list(text)


def positive(kind):
    def parse(text):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
        if not value > 0:
            raise argparse.ArgumentTypeError(f"must be positive, got {text!r}")
        return value
    return parse


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Render a .blend with Cycles at low SPP and denoise it with LuminaRT (read the module docstring).")
    ap.add_argument("--blend", required=True, help="the scene; it is never modified")
    ap.add_argument("--output", required=True, help="folder for the denoised frames and report.json (created)")
    ap.add_argument("--res", choices=list(S.PRESETS), default="512",
                    help="graph preset = render size: 512 = 512x512, 720p = 1280x720, 1080p = 1920x1080 (VRAM warning); default %(default)s")
    ap.add_argument("--frames", type=parse_range, default=None, metavar="START:END",
                    help="Blender frames, inclusive: 1:1 a still, 1:24 an animation; default the scene's frame range")
    ap.add_argument("--spp", type=positive(int), default=1, help="Cycles samples per pixel (LuminaRT is trained on 1; default %(default)s)")
    ap.add_argument("--seed", type=int, default=0, help="Cycles noise seed; frame k uses seed + 2k (default %(default)s)")
    ap.add_argument("--cut-frames", type=S.parse_frame_list, default=[], metavar="LIST",
                    help="Blender frame numbers that start a new shot (history reset); camera changes are detected automatically")
    ap.add_argument("--ref-spp", type=positive(int), default=None, help="also render a high-SPP reference (diagnostic) and report PSNR / SSIM")
    ap.add_argument("--ref-frames", type=parse_ref_frames, default="auto", metavar="LIST|auto|all",
                    help="frames that get a reference (default auto: first, middle, last)")
    ap.add_argument("--work-dir", default=None, help="where the temporary pass EXRs go (must be empty or new; default a temp folder, or "
                                                      "<output>/passes with --keep-passes)")
    ap.add_argument("--keep-passes", action="store_true", help="keep the pass EXRs + meta.json (re-run runtime/denoise_seq.py on them)")
    ap.add_argument("--timeout", type=positive(float), default=3600.0, help="seconds each phase (Blender, then the denoiser) may run (default %(default)s)")
    ap.add_argument("--blender", default=None, help="blender executable (default: $LUMINART_BLENDER, PATH, newest C:\\Program Files install)")
    ap.add_argument("--cpu-fallback", action="store_true", help="render on the CPU when Cycles finds no OptiX / CUDA GPU (default: error)")
    ap.add_argument("--allow-autoexec", action="store_true", help="let the .blend run its own Python (drivers, scripts); off by default")
    ap.add_argument("--spatial-only", action="store_true", help="denoise every frame without history")
    ap.add_argument("--sky-history", choices=("reset", "keep"), default="reset",
                    help="world-background pixels: 'reset' (default) never reprojects them, 'keep' uses the history there too (see runtime/denoise_seq.py)")
    ap.add_argument("--save-compare", action="store_true", help="side-by-side 1-SPP | LuminaRT PNGs and an MP4 (ffmpeg) or GIF")
    ap.add_argument("--save-noisy-png", action="store_true", help="also noisy_XXXX.png: the 1-SPP input at the exposure of the denoised PNGs (the web UI's wipe)")
    ap.add_argument("--exposure", type=S.exposure_arg, default="auto", help="exposure of the PNGs: 'auto' or a multiplier (default auto)")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def say(message):
    print(message, flush=True)


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def kill_tree(proc):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def stop_tree(proc):
    """Kill the process tree of an interrupted child and reap it. A second Ctrl-C can land inside taskkill itself, so that is repeated:
    Blender and the denoiser hold GPU memory and must not outlive this process."""
    for _ in range(3):
        try:
            kill_tree(proc)
            break
        except KeyboardInterrupt:
            continue
    try:
        proc.wait(timeout=30)
    except (subprocess.TimeoutExpired, OSError):
        pass


def run_logged(cmd, *, timeout, log_path, echo=lambda line: False, env=None):
    """Run `cmd` with stdout + stderr merged into log_path (lines for which echo(line) is true also go to the console).
    -> (return code, last lines); the return code is None when the timeout expired (the whole process tree was killed).
    Ctrl-C (any BaseException) kills the process tree too before it propagates."""
    tail = collections.deque(maxlen=TAIL_LINES)
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                                    encoding="utf-8", errors="replace", bufsize=1, env=env)
        except OSError as exc:
            raise BridgeError(f"could not start {cmd[0]}: {exc}") from exc

        def pump():
            for line in proc.stdout:
                log.write(line)
                log.flush()
                tail.append(line.rstrip("\r\n"))
                if echo(line):
                    print(line, end="", flush=True)

        with proc:  # closes the pipe on every path
            reader = threading.Thread(target=pump, name="log", daemon=True)
            reader.start()
            deadline = time.monotonic() + timeout
            try:
                while (code := proc.poll()) is None:  # polled, not proc.wait(): Ctrl-C reaches the loop within POLL_SECONDS
                    if time.monotonic() >= deadline:
                        kill_tree(proc)
                        proc.wait()
                        reader.join(10)
                        return None, list(tail)
                    time.sleep(POLL_SECONDS)
            except BaseException:  # Ctrl-C and the like: the child must not keep running (and holding the GPU) after we are gone
                stop_tree(proc)
                reader.join(10)
                raise
            reader.join(30)
    return code, list(tail)


def failure_message(label, code, tail, log_path):
    """The headline of a failed phase: the worker's own LUMINART_ERROR line if there is one, else the last output lines."""
    own = [line.split("LUMINART_ERROR:", 1)[1].strip() for line in tail if "LUMINART_ERROR:" in line]
    if own:
        return f"{label} failed: {own[-1]}\n(full log: {log_path})"
    return f"{label} failed with exit code {code}; last output:\n  " + "\n  ".join(tail[-25:]) + f"\n(full log: {log_path})"


def merge_cuts(explicit, auto):
    """The history resets: the requested Blender frame numbers plus the frames where the active camera changes."""
    return sorted(set(explicit) | set(auto))


def blender_env():
    """Blender runs its own Python: no inherited PYTHONHOME / PYTHONPATH, and no bytecode written into data_gen/."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONEXECUTABLE")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def looks_like_blend(path):
    with open(path, "rb") as f:
        head = f.read(8)
    return head.startswith(b"BLENDER") or head[:2] == b"\x1f\x8b" or head[:4] == b"\x28\xb5\x2f\xfd"  # plain, gzip, zstd


def passes_complete(work, meta):
    """The names of the EXRs a finished export must contain but that are missing."""
    n = int(meta["frames_rendered"])
    names = [f"frame_{i:04d}_seedA.exr" for i in range(n)] + [f"frame_{i:04d}_ref.exr" for i in meta.get("reference_frames", [])]
    return [name for name in names if not (Path(work) / name).is_file()]


def remove_passes(work, created):
    """Delete the files the export created (never anything else); the folder too if this run created it and it is empty."""
    work = Path(work)
    for pattern in ("frame_*_seedA.exr", "frame_*_ref.exr", "frame_*_partial.exr", "meta.json", "meta.json.tmp"):
        for p in work.glob(pattern):
            p.unlink()
    if created:
        try:
            work.rmdir()
        except OSError:
            pass


def discard_passes(args, work, created, log):
    """The pass files of a run that was interrupted (Ctrl-C, SystemExit, a bug) -> one honest sentence, which run() attaches to the exception.
    A FINISHED export (meta.json is written last) stays with --keep-passes; otherwise only the files the export wrote are removed
    (remove_passes: the folder itself only when this run created it, a --work-dir of the user's is never removed)."""
    if args.keep_passes and (work / "meta.json").is_file():
        log(f"passes kept in {work} (denoise them again with: RT\\Scripts\\python.exe runtime\\denoise_seq.py --input {work} --output <dir>)")
        return f"the finished passes were kept in {work} (--keep-passes)"
    try:
        remove_passes(work, created)
    except OSError as exc:
        return f"some pass files in {work} could not be removed ({exc})"
    if not work.exists():
        return f"the pass files and the folder {work} were removed"
    if created:
        return f"the pass files were removed from {work}, but the folder still holds other files"
    return f"the pass files were removed from {work} (the folder is yours and was kept)"


def estimate_pass_bytes(args, width, height):
    """Disk the pass EXRs need, or None when the frame count is only known to Blender (no --frames)."""
    if args.frames is None:
        return None
    n = args.frames[1] - args.frames[0] + 1
    n_ref = 0 if not args.ref_spp else (3 if args.ref_frames == "auto" else n if args.ref_frames == "all" else len(args.ref_frames))
    return (n + n_ref) * EXR_BYTES_512 * width * height / (512 * 512)


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #
def prepare(args, log):
    """Everything that can be checked before Blender starts -> (blend, out, work, work_created, blender, width, height)."""
    blend = Path(args.blend).resolve()
    if not blend.is_file():
        raise BridgeError(f"--blend {blend} does not exist")
    if not looks_like_blend(blend):
        raise BridgeError(f"--blend {blend} is not a Blender file (it does not start with a .blend header)")
    width, height, graph_name = S.PRESETS[args.res]
    onnx = ROOT / "checkpoints" / graph_name
    if not onnx.is_file():
        raise BridgeError(f"{onnx} not found: export the graphs first (RT\\Scripts\\python.exe src\\export_onnx.py)")
    try:
        out = S.check_output_dir(args.output)
        work_choice = S.check_output_dir(args.work_dir, what="--work-dir") if args.work_dir else None
    except S.InputError as exc:
        raise BridgeError(str(exc)) from exc
    if args.ref_spp is not None and args.ref_spp <= args.spp:
        log(f"warning: --ref-spp {args.ref_spp} is not above --spp {args.spp}: the reference is no cleaner than the input")
    if args.res == "1080p":
        log(f"warning: {VRAM_WARNING}")
    if args.frames is not None:
        outside = [c for c in args.cut_frames if not args.frames[0] <= c <= args.frames[1]]
        if outside:
            raise BridgeError(f"--cut-frames {outside} lie outside --frames {args.frames[0]}:{args.frames[1]}")
    blender = find_blender(args.blender)
    if not (Path(blender).is_file() or shutil.which(blender)):
        raise BridgeError(f"Blender executable not found: {blender} (pass --blender, set LUMINART_BLENDER, or put blender on PATH)")
    if work_choice is not None:
        work, created = work_choice, not work_choice.exists()
    elif args.keep_passes:
        work, created = out / "passes", not (out / "passes").exists()
    else:
        work, created = Path(tempfile.mkdtemp(prefix="luminart_passes_")), True
    try:
        if work.exists() and any(work.iterdir()):
            raise BridgeError(f"the pass folder {work} is not empty; use an empty or new --work-dir (to denoise passes that are already "
                              f"there run runtime/denoise_seq.py --input {work})")
        need = estimate_pass_bytes(args, width, height)
        work.mkdir(parents=True, exist_ok=True)
        if need is not None and shutil.disk_usage(work).free < 1.2 * need:
            raise BridgeError(f"not enough free disk space for the pass EXRs in {work}: ~{need / 1e9:.1f} GB needed, "
                              f"{shutil.disk_usage(work).free / 1e9:.1f} GB free (use --work-dir on another drive, or fewer frames)")
        out.mkdir(parents=True, exist_ok=True)
    except BaseException:  # a BridgeError above, or Ctrl-C while the folder was being checked
        if created and work.exists() and not any(work.iterdir()):
            work.rmdir()  # a folder this run made and nothing was written to
        raise
    return blend, out, work, created, blender, width, height


def export_passes(args, blend, out, work, blender, width, height, log):
    """Phase A. -> (meta dict, seconds, command)."""
    worker_args = ["--blend", blend, "--out", work, "--width", width, "--height", height, "--spp", args.spp, "--seed", args.seed]
    if args.frames is not None:
        worker_args += ["--frames", f"{args.frames[0]}:{args.frames[1]}"]
    if args.ref_spp:
        refs = args.ref_frames if isinstance(args.ref_frames, str) else ",".join(map(str, args.ref_frames))
        worker_args += ["--ref-spp", args.ref_spp, "--ref-frames", refs]
    if args.cut_frames:
        worker_args += ["--cut-frames", ",".join(map(str, args.cut_frames))]
    if args.cpu_fallback:
        worker_args.append("--cpu-fallback")
    if args.allow_autoexec:
        worker_args.append("--allow-autoexec")
    cmd = blender_command(blender, WORKER, *worker_args, flags=() if args.allow_autoexec else ("--disable-autoexec",))
    log("phase A: Blender pass export (Cycles, built-in denoiser off) ...")
    t0 = time.perf_counter()
    blender_log = out / "blender.log"
    code, tail = run_logged(cmd, timeout=args.timeout, log_path=blender_log, env=blender_env(),
                            echo=lambda line: line.startswith(("[export]", "LUMINART_")))
    if code is None:
        raise BridgeError(f"Blender did not finish within --timeout {args.timeout:g} s and was killed (full log: {blender_log}); "
                          "raise --timeout, or render fewer frames / a lower resolution")
    if code != 0:
        raise BridgeError(failure_message("Blender pass export", code, tail, blender_log))
    meta_path = work / "meta.json"
    if not meta_path.is_file():
        raise BridgeError(f"Blender exited with 0 but wrote no meta.json: the export did not finish (log: {blender_log})")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    missing = passes_complete(work, meta)
    if missing:
        raise BridgeError(f"Blender exported an incomplete pass folder, missing {missing[:4]} (log: {blender_log})")
    return meta, time.perf_counter() - t0, cmd


def denoise_passes(args, out, work, cuts, log):
    """Phase B. -> (seconds, command)."""
    cmd = [sys.executable, str(DENOISER), "--input", str(work), "--output", str(out), "--onnx", args.res]
    if cuts:
        cmd += ["--cut-frames", ",".join(map(str, cuts))]
    if args.spatial_only:
        cmd.append("--spatial-only")
    if args.sky_history != "reset":
        cmd += ["--sky-history", args.sky_history]
    if args.save_compare:
        cmd.append("--save-compare")
    if args.save_noisy_png:
        cmd.append("--save-noisy-png")
    cmd += ["--exposure", str(args.exposure)]
    log("phase B: LuminaRT denoising ...")
    t0 = time.perf_counter()
    code, tail = run_logged(cmd, timeout=args.timeout, log_path=out / "denoise.log", echo=lambda line: True)
    if code is None:
        raise BridgeError(f"the denoiser did not finish within --timeout {args.timeout:g} s and was killed")
    if code != 0:
        raise BridgeError(failure_message("LuminaRT denoising", code, tail, out / "denoise.log"))
    return time.perf_counter() - t0, cmd


def run(args, log=say):
    t_run = time.perf_counter()
    blend, out, work, created, blender, width, height = prepare(args, log)
    try:  # everything from here on can be interrupted: the pass folder prepare() made (or filled) must not be left behind
        sha_before = sha256_file(blend)
        log(f"render_and_denoise: {blend.name} (sha256 {sha_before[:12]}...) -> {out} | {args.res} = {width}x{height} | spp {args.spp} | " +
            (f"Blender frames {args.frames[0]}:{args.frames[1]}" if args.frames else "the scene's frame range"))
        meta, t_a, cmd_a = export_passes(args, blend, out, work, blender, width, height, log)
        sha_after = sha256_file(blend)
        if sha_after != sha_before:
            raise BridgeError(f"the .blend changed while Blender had it open ({sha_before[:12]} -> {sha_after[:12]}); this must never happen: "
                              "restore it from a backup and report the problem")
        auto_cuts = [int(c) for c in meta.get("auto_cut_frames", [])]
        cuts = merge_cuts(args.cut_frames, auto_cuts)
        labels = meta["blender_frames"]
        log(f"phase A done in {t_a:.1f} s: {meta['frames_rendered']} frame(s) {meta['width']}x{meta['height']} (Blender {meta['blender_version']}, "
            f"{meta['gpu_backend'] or 'CPU'}, frames {labels[0]}..{labels[-1]}); Blender has exited, its GPU memory is free")
        for w in meta.get("export", {}).get("warnings", []):
            log(f"  warning: {w}")
        t_b, cmd_b = denoise_passes(args, out, work, cuts, log)

        # the report: denoise_seq's report.json plus the bridge's own section
        report_path = out / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["bridge"] = {
            "tool": "scripts/render_and_denoise.py", "blend": str(blend), "blend_sha256_before": sha_before, "blend_sha256_after": sha_after,
            "blend_unchanged": sha_before == sha_after, "blender": str(blender), "blender_version": meta["blender_version"],
            "gpu_backend": meta["gpu_backend"], "preset": args.res, "spp": args.spp, "render_seed": args.seed,
            "blender_frames": labels, "cut_frames_requested": list(args.cut_frames), "cut_frames_auto_camera_change": auto_cuts,
            "cut_frames_used": cuts, "reference_spp": args.ref_spp, "reference_blender_frames": [labels[i] for i in meta.get("reference_frames", [])],
            "scene": meta["blend_file"], "export_warnings": meta.get("export", {}).get("warnings", []),
            "scene_before": meta.get("export", {}).get("original"), "seconds": {"blender": round(t_a, 2), "denoise": round(t_b, 2)},
            "passes_kept": str(work) if args.keep_passes else None, "commands": {"blender": cmd_a, "denoise": cmd_b}}
        tmp = Path(str(report_path) + ".tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp, report_path)

        if args.keep_passes:
            log(f"passes kept in {work} (denoise them again with: RT\\Scripts\\python.exe runtime\\denoise_seq.py --input {work} --output <dir>)")
        else:
            remove_passes(work, created)
        log(f"render_and_denoise: done in {time.perf_counter() - t_run:.1f} s | frames {labels[0]}..{labels[-1]} -> {out}")
        return report
    except BridgeError as exc:
        if created and work.exists() and not any(work.iterdir()):
            work.rmdir()  # nothing worth keeping
        elif work.exists():
            exc.args = (f"{exc.args[0]}\n(the pass folder is kept for inspection: {work})",)
        raise
    except BaseException as exc:  # Ctrl-C, SystemExit or a bug: run_logged has already stopped Blender / the denoiser
        note = discard_passes(args, work, created, log)
        if hasattr(exc, "add_note"):  # Python 3.11+; main() prints it for Ctrl-C
            exc.add_note(note)
        raise


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except (BridgeError, S.InputError) as exc:
        sys.exit(f"render_and_denoise: error: {exc}")
    except KeyboardInterrupt as exc:  # run_logged stopped the child process; run() dealt with the pass files and attached what it did
        notes = " ".join(getattr(exc, "__notes__", []))
        print("render_and_denoise: interrupted (Ctrl-C)" + (f": {notes}" if notes else ""), file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
