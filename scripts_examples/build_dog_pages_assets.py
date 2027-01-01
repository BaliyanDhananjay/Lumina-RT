"""Package an already rendered dog run for the static Pages site."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw


def compact_exr(source, output):
    parts = []
    with OpenEXR.File(str(source), separate_channels=True) as original:
        for part in original.parts:
            name = part.header["name"]
            if name.endswith(".Environment"):
                continue
            channels = {}
            for key, channel in part.channels.items():
                if key.endswith("Combined.A"):
                    continue
                pixels = channel.pixels
                if not key.endswith("Depth.Z"):
                    if np.any(np.isfinite(pixels) & (np.abs(pixels) > 65504)):
                        raise ValueError(f"{source.name}: {key} exceeds finite HALF range")
                    pixels = pixels.astype(np.float16)
                channels[key] = pixels
            parts.append(OpenEXR.Part({"type": OpenEXR.scanlineimage, "compression": OpenEXR.ZIP_COMPRESSION}, channels, name))
    OpenEXR.File(parts).write(str(output))


def subset(meta, frames):
    source = meta["blender_frames"]
    indices = [source.index(frame) for frame in frames]
    return indices, {"frames_rendered": len(indices), "seq_len": len(indices), "width": 512, "height": 512,
                     "working_space": meta["working_space"], "blender_frames": frames,
                     "camera_world_to_view": [meta["camera_world_to_view"][index] for index in indices],
                     "auto_cut_frames": [frame for frame in meta["auto_cut_frames"] if frame in frames]}


def contact_sheet(output, review):
    labels = (1, 15, 45, 60, 61, 62, 75, 105)
    side = 300
    canvas = Image.new("RGB", (side * 4, (side + 24) * 2), "#09090b")
    draw = ImageDraw.Draw(canvas)
    for index, label in enumerate(labels):
        xpos, ypos = (index % 4) * side, (index // 4) * (side + 24)
        with Image.open(output / f"denoised_{label:04d}.png") as image:
            canvas.paste(image.resize((side, side), Image.Resampling.LANCZOS), (xpos, ypos))
        draw.text((xpos + 8, ypos + side + 5), f"FRAME {label:03d}" + (" / CAMERA CUT" if label == 61 else ""), fill="#e4e4e7")
    canvas.save(review / "dog_frame_contact.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path.home() / "Downloads/dog_tree_anim")
    parser.add_argument("--pages", type=Path, default=Path(__file__).resolve().parents[1] / "pages")
    args = parser.parse_args()
    source, output = args.run / "work_passes", args.run / "outputs_512_reset"
    pack, samples, review = args.pages / "dog", args.pages / "samples", args.run / "review"
    for folder in (pack, samples, review):
        folder.mkdir(parents=True, exist_ok=True)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    if report["status"] != "ok" or report["frames"] != 120 or meta["reference_spp"] != 32:
        raise ValueError("expected a completed 120-frame run with 32-SPP references")
    labels, side = list(range(45, 81)), 384
    for label in labels:
        for kind in ("noisy", "denoised"):
            with Image.open(output / f"{kind}_{label:04d}.png") as image:
                image.resize((side, side), Image.Resampling.LANCZOS).save(pack / f"{kind}_{label:04d}.webp", quality=80, method=6)
    metrics = {key: report["metrics"][key] for key in ("frames_scored", "noisy", "denoised", "per_frame")}
    demo = {"title": "Oak Track", "fps": 24, "resolution": {"width": side, "height": side}, "frames": len(labels), "frame_numbers": labels,
            "source_frame_count": 120, "source_resolution": report["resolution"], "reference_spp": 32, "metrics": metrics,
            "engine_ms": report["timing_ms"]["engine_total_per_frame"]["mean"], "max_written_radiance": report["stability"]["max_written_radiance"],
            "history_resets": [reset for reset in report["history_resets"] if reset["frame"] in labels]}
    (pack / "report.json").write_text(json.dumps(demo, indent=2) + "\n", encoding="utf-8")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(output / "compare.mp4"), "-an", "-vf",
                    "scale=768:-2:flags=lanczos", "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(pack / "compare.mp4")], check=True)
    indices, sample_meta = subset(meta, list(range(58, 64)))
    with tempfile.TemporaryDirectory(dir=args.run) as directory, ZipFile(samples / "dog_exr_6f.zip", "w", ZIP_STORED) as archive:
        archive.writestr("meta.json", json.dumps(sample_meta))
        for number, index in enumerate(indices):
            frame = Path(directory) / f"frame_{number:04d}_seedA.exr"
            compact_exr(source / f"frame_{index:04d}_seedA.exr", frame)
            archive.write(frame, frame.name)
    shutil.copy2(args.run / "dog_runs_tree_120f.blend", samples)
    shutil.copyfile(Path(__file__).with_name("make_dog_tree_scene.py"), samples / "make_dog_tree_scene.py")
    contact_sheet(output, review)
    print(f"Packaged {len(labels)} wipe pairs, full MP4, six EXRs and the Blender scene.")


if __name__ == "__main__":
    main()