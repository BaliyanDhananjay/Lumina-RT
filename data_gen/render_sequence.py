"""LuminaRT multi-pass EXR sequence renderer (Blender Cycles, headless GPU).

For every frame of a procedurally generated sequence renders the SAME viewpoint twice at
1 SPP with two independent seeds (Noise2Noise pair) and stores a multi-part OpenEXR (ZIP, 32-bit float) with the
parts ViewLayer.Combined / Depth / Normal / Vector / Diffuse Color / Glossy Color / Environment
(meta.json lists them by their short pass names Combined, DiffCol, GlossCol, Normal, Depth, Vector, Env):

    <out>/frame_0000_seedA.exr, frame_0000_seedB.exr, ... , meta.json

Seeds follow the blueprint: seedA = frame*2, seedB = frame*2 + 1 (frame index starting at 0).

Usage:
    blender --background --factory-startup --python-exit-code 1 --python data_gen/render_sequence.py -- --seed 0 --out dataset/seq_0000
    blender --background --factory-startup --python-exit-code 1 --python data_gen/render_sequence.py -- --seed 0 --out dataset_test --frames 1   # 1-frame test
    ... --reference-spp 512   # additionally renders frame_0000_ref.exr (validation sequences)
"""
import argparse
import glob
import json
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_scenes  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="scene seed (layout/materials/animation)")
    ap.add_argument("--out", required=True, help="output directory for this sequence")
    ap.add_argument("--seq-len", type=int, default=8, help="frames in the animation")
    ap.add_argument("--frames", type=int, default=None, help="render only the first N frames (test mode)")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--reference-spp", type=int, default=0, help=">0: also render a high-SPP reference of frame 0")
    ap.add_argument("--save-blend", default=None)
    return ap.parse_args(argv)


PASSES = ["Combined", "DiffCol", "GlossCol", "Normal", "Depth", "Vector", "Env"]  # meta.json names of the EXR parts
VECTOR_CONVENTION = "Blender: (prev_dx, prev_dy, next_dx, next_dy) pixels, y bottom-up"


def enable_gpu(allow_cpu=True):
    """Enable OPTIX (fallback CUDA) and switch on every device that Cycles reports; no device: CPU, or RuntimeError if not allow_cpu."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen = None
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.refresh_devices()
        except Exception as exc:  # backend not available in this build
            print(f"[render] {dev_type} unavailable: {exc}")
            continue
        gpus = [d for d in prefs.get_devices_for_type(dev_type) if d.type != "CPU"]
        if gpus:
            chosen = dev_type
            break
    if chosen is None:
        if not allow_cpu:
            raise RuntimeError("no OPTIX / CUDA device found for Cycles")
        print("[render] WARNING: no OPTIX/CUDA device found, falling back to CPU")
        bpy.context.scene.cycles.device = "CPU"
        return None
    for d in prefs.get_devices_for_type(chosen):
        d.use = d.type != "CPU"
        print(f"[render] device {d.name} ({d.type}) use={d.use}")
    bpy.context.scene.cycles.device = "GPU"
    return chosen


def configure_render(resolution):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    cy.samples = 1
    cy.use_adaptive_sampling = False
    cy.use_denoising = False
    cy.max_bounces = 6
    cy.seed = 0
    cy.use_animated_seed = False
    scene.render.use_motion_blur = False  # Vector pass is not produced with motion blur on
    scene.render.use_persistent_data = True
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    configure_exr_output(scene)
    enable_passes(bpy.context.view_layer)


def configure_exr_output(scene):
    """32-bit ZIP multilayer OpenEXR, one file per render, written by Blender straight from the render result."""
    img = scene.render.image_settings
    if hasattr(img, "media_type"):  # Blender 5.x: multilayer is selected through media_type first
        img.media_type = "MULTI_LAYER_IMAGE"
    img.file_format = "OPEN_EXR_MULTILAYER"
    if img.file_format != "OPEN_EXR_MULTILAYER":
        raise RuntimeError(f"could not select the multilayer EXR format (file_format = {img.file_format})")
    print(f"[render] EXR file_format = {img.file_format}")
    img.color_depth = "32"
    img.exr_codec = "ZIP"
    scene.render.use_file_extension = True


def enable_passes(vl):
    """The seven passes of the EXR contract (data_gen/verify_exr.load_exr, runtime/denoiser_engine.py) on one view layer; Cycles
    denoising and its denoising passes off."""
    vl.use_pass_combined = True
    vl.use_pass_diffuse_color = True
    vl.use_pass_glossy_color = True
    vl.use_pass_normal = True
    vl.use_pass_z = True
    vl.use_pass_vector = True
    vl.use_pass_environment = True  # keeps world/sky lighting identifiable
    try:
        vl.cycles.use_denoising = False
        vl.cycles.denoising_store_passes = False
    except AttributeError:
        pass


def render_to(final_path, seed, samples):
    """Render to final_path (.exr) atomically; skip if it already exists so an interrupted run can resume.

    Blender writes <name>_partial.exr, which is renamed only after the render returned, so a file under its
    final name is always complete. A missing output raises instead of passing silently.
    """
    if os.path.exists(final_path):
        print(f"[render] skip existing {os.path.basename(final_path)}")
        return False
    scene = bpy.context.scene
    scene.cycles.samples = samples
    scene.cycles.seed = seed
    partial = final_path[:-len(".exr")] + "_partial"
    scene.render.filepath = partial
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    if not os.path.exists(partial + ".exr"):
        raise RuntimeError(f"Blender reported success but wrote no file: {partial}.exr")
    os.replace(partial + ".exr", final_path)
    print(f"[render] {os.path.basename(final_path)} seed={seed} spp={samples} {time.time() - t0:.2f}s")
    return True


def main():
    if hasattr(sys.stdout, "reconfigure"):  # Blender's stdout is block-buffered when redirected: keep log lines in order
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    args.out = os.path.abspath(args.out)  # Blender resolves relative filepaths unpredictably; always pass absolute
    if args.save_blend:
        args.save_blend = os.path.abspath(args.save_blend)
    os.makedirs(args.out, exist_ok=True)
    for stale in glob.glob(os.path.join(args.out, "*_partial.exr")):  # left behind by an interrupted run
        os.remove(stale)
    meta = generate_scenes.build_scene(args.seed, args.seq_len, args.resolution)
    configure_render(args.resolution)
    meta["gpu_backend"] = enable_gpu()
    scene = bpy.context.scene
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=args.save_blend)

    n = args.frames if args.frames is not None else args.seq_len
    for t in range(n):
        scene.frame_set(t + 1)  # Blender frames are 1-based; file index t is 0-based
        out = os.path.join(args.out, f"frame_{t:04d}")
        render_to(out + "_seedA.exr", t * 2, 1)
        render_to(out + "_seedB.exr", t * 2 + 1, 1)
        if args.reference_spp > 0 and t == 0:  # one clean reference per validation scene (denoiser stays off)
            render_to(out + "_ref.exr", 0, args.reference_spp)
    scene.cycles.samples = 1

    meta.update({"frames_rendered": n, "reference_spp": args.reference_spp, "passes": PASSES, "vector_convention": VECTOR_CONVENTION})
    path = os.path.join(args.out, "meta.json")  # written last and atomically: its presence marks a finished sequence
    with open(path + ".tmp", "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(path + ".tmp", path)
    print("[render] done", args.out)


if __name__ == "__main__":
    main()
