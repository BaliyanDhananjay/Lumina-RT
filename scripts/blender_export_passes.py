"""LuminaRT pass export for the Blender bridge: runs INSIDE headless Blender (start it through scripts/render_and_denoise.py).

Opens the user's .blend, switches the IN-MEMORY scene to what LuminaRT needs and renders every requested frame as one multi-part
Cycles EXR with exactly the dataset's pass layout (data_gen/render_sequence.enable_passes: Combined, Diffuse Color, Glossy Color,
Normal (world space), Depth, Vector, Environment; 32-bit ZIP), plus meta.json with the per-frame world->camera rotation
(data_gen/generate_scenes.view_rotation, the function the dataset renderer uses). The .blend is never saved: no operator of this file
writes it, and scripts/render_and_denoise.py compares its SHA-256 before and after.

Forced for the render (all in memory): Cycles, built-in denoiser off, adaptive sampling / time limit off, motion blur off (the Vector pass
needs it), no transparent film, no render border, no stereo views, square pixels (pixel aspect 1 : 1), compositor and sequencer
post-processing off so the passes are written raw (a scene's own compositor tree, including its File Output nodes, is bypassed), one view
layer named "ViewLayer" without a sample override, persistent data off, resolution = the chosen graph preset at 100 %. Everything else
(lights, light paths, bounces, clamping, filter, world, materials, camera) is the artist's. Reported but NOT changed (LUMINART_WARNING): a
working space other than Linear Rec.709 (the passes are exported as they are), Freestyle, orthographic and panoramic cameras. Outputs:
<out>/frame_0000_seedA.exr ... (file index = Blender frame - first frame), optional frame_XXXX_ref.exr, meta.json.

Predictable user errors print  LUMINART_ERROR: <message>  and exit 2; anything unexpected raises (exit code 1 via --python-exit-code).
"""
import argparse
import json
import os
import sys
import time

import bpy

# Blender's embedded Python (3.13) ignores PYTHONDONTWRITEBYTECODE, which the bridge sets, so it is said here, BEFORE the repo's data_gen helpers are
# imported: otherwise every export leaves cpython-313 .pyc files in the repository's data_gen/__pycache__.
sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "data_gen"))
import generate_scenes  # noqa: E402
import render_sequence as RS  # noqa: E402

WARNINGS = []
LINEAR_REC709 = "Linear Rec.709"  # the scene-linear space of Blender's default colour management, and of the training data
CAMERA_KINDS = {"ORTHO": "orthographic", "PANO": "panoramic"}


def fail(message):
    print(f"LUMINART_ERROR: {message}", file=sys.stderr, flush=True)
    sys.exit(2)


def warn(message):
    WARNINGS.append(message)
    print(f"LUMINART_WARNING: {message}", flush=True)


def int_list(text):
    return [int(tok) for tok in text.replace(",", " ").split()]


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--frames", default=None, help="START:END (Blender frame numbers, inclusive); default: the scene's frame range")
    ap.add_argument("--spp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref-spp", type=int, default=0)
    ap.add_argument("--ref-frames", default="auto", help="'auto' (first, middle, last), 'all' or a list of Blender frame numbers")
    ap.add_argument("--cut-frames", default="", help="only validated here, before anything is rendered")
    ap.add_argument("--cpu-fallback", action="store_true", help="render on the CPU when no OptiX / CUDA device is found (default: error)")
    ap.add_argument("--allow-autoexec", action="store_true", help="let the .blend run its own Python scripts / drivers")
    return ap.parse_args(argv)


def frame_list(spec, scene):
    if spec is None:
        first, last = scene.frame_start, scene.frame_end
    else:
        a, _, b = spec.partition(":")
        first, last = int(a), int(b or a)
    if last < first:
        fail(f"--frames {spec}: the end frame is before the start frame")
    return list(range(first, last + 1))


def compositor_node_count(scene):
    """Nodes of the scene's compositor tree (Blender 5.x: compositing_node_group; before: node_tree when use_nodes), 0 if there is none."""
    tree = getattr(scene, "compositing_node_group", None)
    if tree is None and getattr(scene, "use_nodes", False):
        tree = getattr(scene, "node_tree", None)
    return len(tree.nodes) if tree is not None else 0


def working_space():
    """-> (name, interop id) of the file's scene-linear working space. Blender 5.x keeps one per file (bpy.data.colorspace.working_space:
    Linear Rec.709, Linear Rec.2020 or ACEScg) and Cycles writes the same space into every EXR as colorInteropID (lin_rec709_scene,
    lin_rec2020_scene, lin_ap1_scene). Older Blender has no such setting and works in Linear Rec.709; ("unknown", None) when it cannot be read."""
    colorspace = getattr(bpy.data, "colorspace", None)
    if colorspace is None:
        return LINEAR_REC709, None
    try:
        return str(colorspace.working_space), str(colorspace.working_space_interop_id)
    except (AttributeError, RuntimeError, TypeError):
        return "unknown", None


def pick_ref_frames(spec, frames):
    if spec == "auto":
        return sorted({frames[0], frames[len(frames) // 2], frames[-1]})
    if spec == "all":
        return list(frames)
    chosen = int_list(spec)
    unknown = [f for f in chosen if f not in frames]
    if unknown:
        fail(f"--ref-frames {unknown} are not among the rendered frames {frames[0]}..{frames[-1]}")
    return sorted(set(chosen))


def main():
    if hasattr(sys.stdout, "reconfigure"):  # Blender's stdout is block-buffered when redirected: keep the log lines in order
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    blend, out = os.path.abspath(args.blend), os.path.abspath(args.out)
    if not os.path.isfile(blend):
        fail(f"{blend} does not exist")
    os.makedirs(out, exist_ok=True)
    stale = [n for n in os.listdir(out) if n.startswith("frame_") or n == "meta.json"]
    if stale:  # render_to() skips files that exist: stale frames from another run would be mixed in silently
        fail(f"the output folder {out} already holds an export ({stale[:3]}...); use an empty folder")
    bpy.ops.wm.open_mainfile(filepath=blend, load_ui=False, use_scripts=args.allow_autoexec)
    if os.path.normcase(os.path.abspath(bpy.data.filepath)) != os.path.normcase(blend):  # a failed load would leave the factory scene
        fail(f"Blender did not load {blend} (it is open: {bpy.data.filepath or 'nothing'})")
    scene = bpy.context.scene
    r = scene.render
    space, space_id = working_space()
    original = {"scene": scene.name, "engine": r.engine, "resolution": [r.resolution_x, r.resolution_y, r.resolution_percentage],
                "view_layers": [vl.name for vl in scene.view_layers], "compositor_nodes": compositor_node_count(scene),
                "frame_range": [scene.frame_start, scene.frame_end], "film_transparent": r.film_transparent, "motion_blur": r.use_motion_blur,
                "pixel_aspect": [r.pixel_aspect_x, r.pixel_aspect_y], "working_space": space, "working_space_interop_id": space_id}
    print(f"[export] {os.path.basename(blend)}: scene {scene.name!r}, {original['engine']}, {original['resolution'][0]}x{original['resolution'][1]} "
          f"@{original['resolution'][2]}%, frames {scene.frame_start}..{scene.frame_end}, working space {space}, Blender {bpy.app.version_string}")
    if space == "unknown":
        warn(f"the working space of the file could not be read: nothing is converted, the passes are exported as they are (LuminaRT was "
             f"trained on {LINEAR_REC709} images)")
    elif space != LINEAR_REC709:
        warn(f"the file's working space is {space!r}, not {LINEAR_REC709!r}: nothing is converted, the passes are exported as they are, but "
             f"LuminaRT was trained on {LINEAR_REC709} images, so colour and brightness of the result may be off (switch the file to "
             f"{LINEAR_REC709} in Scene Properties > Color Management > Working Space to avoid this)")

    # ---- frames, cameras and rotations: everything that can fail is checked before the first render ----
    frames = frame_list(args.frames, scene)
    if args.frames is None and len(frames) > 1000:
        warn(f"the scene's frame range has {len(frames)} frames; pass --frames START:END for a part of it")
    cuts = int_list(args.cut_frames) if args.cut_frames else []
    unknown = [c for c in cuts if c not in frames]
    if unknown:
        fail(f"--cut-frames {unknown} are not among the rendered frames {frames[0]}..{frames[-1]}")
    ref_frames = pick_ref_frames(args.ref_frames, frames) if args.ref_spp > 0 else []
    rotations, cameras = [], []
    for f in frames:
        scene.frame_set(f)
        cam = scene.camera
        if cam is None or cam.type != "CAMERA":
            fail(f"the scene {scene.name!r} has no active camera at frame {f}: set Scene Properties > Camera (or add a camera and bind "
                 "it to the timeline), then save the .blend and run again")
        if cam.name not in cameras and cam.data.type in CAMERA_KINDS:  # the first frame a camera is active; depth / normals / vectors are fine
            warn(f"camera {cam.name!r} is {CAMERA_KINDS[cam.data.type]} ({cam.data.type}): LuminaRT was trained on perspective images, so this "
                 "input is out of distribution (depth, normals and motion vectors are still exported; nothing is changed)")
        rotations.append(generate_scenes.view_rotation(cam.evaluated_get(bpy.context.evaluated_depsgraph_get())))
        cameras.append(cam.name)
    scene.frame_set(frames[0])
    auto_cuts = [frames[i] for i in range(1, len(frames)) if cameras[i] != cameras[i - 1]]
    if auto_cuts:
        warn(f"the active camera changes at frame(s) {auto_cuts}: the history is reset there (a cut)")

    # ---- the render settings LuminaRT needs ----
    if original["engine"] != "CYCLES":
        warn(f"render engine {original['engine']} -> CYCLES (the passes and the 1-SPP noise LuminaRT was trained on come from Cycles)")
    r.engine = "CYCLES"
    target_aspect, scene_aspect = args.width / args.height, (original["resolution"][0] / original["resolution"][1])
    r.resolution_x, r.resolution_y, r.resolution_percentage = args.width, args.height, 100
    if abs(target_aspect - scene_aspect) > 0.01:
        warn(f"aspect ratio {scene_aspect:.3f} ({original['resolution'][0]}x{original['resolution'][1]}) -> {target_aspect:.3f} "
             f"({args.width}x{args.height}): the camera keeps its lens but shows a different part of the scene, nothing is stretched")
    elif (original["resolution"][0], original["resolution"][1]) != (args.width, args.height) or original["resolution"][2] != 100:
        print(f"[export] resolution {original['resolution'][0]}x{original['resolution'][1]} @{original['resolution'][2]}% -> "
              f"{args.width}x{args.height} @100% (same aspect ratio)")
    if (r.pixel_aspect_x, r.pixel_aspect_y) != (1.0, 1.0):  # non-square pixels change the camera's field of view, not just the display
        warn(f"the pixel aspect ratio was {r.pixel_aspect_x:g} : {r.pixel_aspect_y:g}: reset to 1 : 1 (the passes are rendered with square pixels, "
             "nothing is stretched)")
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    if r.film_transparent:
        warn("film_transparent was on: switched off (the denoiser expects the world background in the Combined pass)")
    r.film_transparent = False
    if r.use_motion_blur:
        warn("motion blur was on: switched off (the Vector pass is not produced with motion blur, and the output is not blurred)")
    r.use_motion_blur = False
    if r.use_border:
        warn("the render border was on: switched off (a border would change the frame size)")
    r.use_border = False
    if getattr(r, "use_multiview", False):
        warn("stereoscopy (multiview) was on: switched off, one view is exported")
        r.use_multiview = False
    r.use_compositing = False  # the passes are written raw; the scene's own compositor tree (if any) is bypassed
    r.use_sequencer = False
    r.use_persistent_data = False
    if original["compositor_nodes"]:
        warn(f"the scene has a compositor tree ({original['compositor_nodes']} nodes): bypassed, the raw passes are exported "
             "(composite the denoised EXRs afterwards)")
    cy = scene.cycles
    cy.samples, cy.seed = args.spp, args.seed
    cy.use_adaptive_sampling = False
    cy.use_animated_seed = False
    cy.use_denoising = False
    if hasattr(cy, "time_limit"):
        cy.time_limit = 0.0
    layers = list(scene.view_layers)
    active = getattr(bpy.context, "view_layer", None)
    keep = next((vl for vl in layers if vl.use and active is not None and vl.name == active.name), None) or \
        next((vl for vl in layers if vl.use), layers[0])
    if len(layers) > 1:
        warn(f"the scene has {len(layers)} view layers {[vl.name for vl in layers]}: only {keep.name!r} is exported")
    for vl in layers:
        if vl != keep:
            scene.view_layers.remove(vl)
    keep.use = True
    keep.name = "ViewLayer"  # the EXR parts are named <layer>.<pass>; the loaders split at the first dot
    if keep.name != "ViewLayer":
        fail(f"could not name the view layer ViewLayer (got {keep.name!r})")
    if getattr(keep, "samples", 0):  # Cycles would render this layer with its own sample count instead of --spp / --ref-spp
        warn(f"the view layer overrides the render samples ({keep.samples}): switched off, --spp {args.spp} is used")
        keep.samples = 0
    if r.use_freestyle and keep.use_freestyle:  # a view layer's own switch is on by default; strokes are drawn only when the scene's is on too
        if keep.freestyle_settings.as_render_pass:
            warn("Freestyle is on as a separate render pass: its lines are not part of the Combined pass, so they will be missing from the "
                 "denoised frames (nothing is changed)")
        else:
            warn("Freestyle is on: its line art lands in the Combined pass without matching albedo, normals or depth, so the denoiser may "
                 "soften the lines (nothing is changed)")
    RS.configure_exr_output(scene)
    RS.enable_passes(keep)
    try:
        backend = RS.enable_gpu(allow_cpu=args.cpu_fallback)
    except RuntimeError:
        fail("no OptiX / CUDA GPU is available to Cycles; install / update the NVIDIA driver, or pass --cpu-fallback to render on the CPU (slow)")

    # ---- render ----
    n = len(frames)
    t_start = time.time()
    for idx, f in enumerate(frames):
        scene.frame_set(f)
        t0 = time.time()
        RS.render_to(os.path.join(out, f"frame_{idx:04d}_seedA.exr"), args.seed + 2 * idx, args.spp)
        if f in ref_frames:
            RS.render_to(os.path.join(out, f"frame_{idx:04d}_ref.exr"), args.seed + 2 * idx + 1, args.ref_spp)  # another noise realization
        print(f"[export] frame {idx + 1}/{n} (Blender frame {f}) done in {time.time() - t0:.2f} s", flush=True)

    meta = {"source": "scripts/render_and_denoise.py", "seq_len": n, "frames_rendered": n, "resolution": args.width,
            "width": args.width, "height": args.height, "blender_frames": frames, "samples_per_pixel": args.spp, "render_seed": args.seed,
            "gpu_backend": backend, "reference_spp": args.ref_spp, "reference_frames": [frames.index(f) for f in ref_frames],
            "passes": RS.PASSES, "vector_convention": RS.VECTOR_CONVENTION, "camera_world_to_view": rotations,
            "normal_convention": generate_scenes.NORMAL_CONVENTION, "cameras": cameras, "auto_cut_frames": auto_cuts,
            "working_space": space, "blender_version": bpy.app.version_string, "blend_file": os.path.basename(blend),
            "export": {"original": original, "warnings": WARNINGS, "seconds": round(time.time() - t_start, 2)}}
    path = os.path.join(out, "meta.json")  # written last and atomically: its presence marks a finished export
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(path + ".tmp", path)
    print(f"[export] done: {n} frame(s) in {time.time() - t_start:.1f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
