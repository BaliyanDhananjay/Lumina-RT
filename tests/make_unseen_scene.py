"""Builds the 'unseen' scenes used to test scripts/render_and_denoise.py. Runs inside Blender and SAVES a .blend (the one thing in this
repository that is meant to write one). Nothing here is related to the 20 validation rooms: the main scene is an open-air still life.

    blender --background --factory-startup --python-exit-code 1 --python tests/make_unseen_scene.py -- --out scene.blend [--variant V] [--frames 24]

variant main        open-air scene, 1280x720 and 64 SPP with Cycles' own denoiser on and motion blur on (like an artist's file): a checker floor,
                    a pure-black Diffuse cube (albedo 0, 0, 0), a visible emissive panel, a chrome sphere, a gold torus that moves, a diffuse
                    box and cylinder, a gradient sky that is visible behind them, and a camera that orbits the set (keyframed for
                    frames 0 .. frames + 1)
        no-camera   a tiny scene without any camera
        compositor  a tiny scene whose compositor tree inverts the image
        two-cameras a tiny scene with two cameras bound to the timeline (the second from frame 5)
        layers      a tiny scene whose view layer is called "My.Layer" next to a second layer
        layer-samples  a tiny scene whose view layer overrides the render samples (16)
        plain       a tiny scene with an orbiting camera and nothing else changed: the baseline of the five variants below
        pixel-aspect   plain, with non-square pixels (pixel aspect 2 : 1)
        working-space  plain, with the ACEScg working space instead of Linear Rec.709
        freestyle   plain, with Freestyle switched on (scene and view layer)
        ortho-camera   plain, with an orthographic camera
        pano-camera plain, with a panoramic (equisolid fisheye) camera
"""
import argparse
import math
import sys

import bpy
from mathutils import Vector


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="main", choices=("main", "no-camera", "compositor", "two-cameras", "layers", "layer-samples", "plain",
                                                          "pixel-aspect", "working-space", "freestyle", "ortho-camera", "pano-camera"))
    ap.add_argument("--frames", type=int, default=24)
    return ap.parse_args(argv)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def smooth(obj):
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()


def shader(name, builder):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    builder(nodes, links, nodes.get("Principled BSDF"))
    return mat


def principled(name, color, metallic=0.0, roughness=0.5):
    def build(nodes, links, bsdf):
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
    return shader(name, build)


def black_diffuse(name):
    """A Diffuse BSDF with colour (0, 0, 0): albedo (Diffuse + Glossy colour passes) is exactly 0 here."""
    def build(nodes, links, bsdf):
        nodes.remove(bsdf)
        d = nodes.new("ShaderNodeBsdfDiffuse")
        d.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        out = nodes.get("Material Output")
        links.new(d.outputs["BSDF"], out.inputs["Surface"])
    return shader(name, build)


def emissive(name, color, strength):
    def build(nodes, links, bsdf):
        nodes.remove(bsdf)
        e = nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*color, 1.0)
        e.inputs["Strength"].default_value = strength
        links.new(e.outputs["Emission"], nodes.get("Material Output").inputs["Surface"])
    return shader(name, build)


def checker(name, c1, c2, scale):
    def build(nodes, links, bsdf):
        coord, tex = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeTexChecker")
        tex.inputs["Scale"].default_value = scale
        tex.inputs["Color1"].default_value = (*c1, 1.0)
        tex.inputs["Color2"].default_value = (*c2, 1.0)
        links.new(coord.outputs["Object"], tex.inputs["Vector"])
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.55
    return shader(name, build)


def add(kind, name, material, **kw):
    getattr(bpy.ops.mesh, f"primitive_{kind}_add")(**kw)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(material)
    if kind in ("uv_sphere", "torus", "cylinder"):
        smooth(obj)
    return obj


def sky(strength=1.0):
    world = bpy.data.worlds.new("Sky")
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    bg = nodes.get("Background")
    try:  # a visible gradient sky, no sun disc (the sun is a lamp)
        tex = nodes.new("ShaderNodeTexSky")
        if hasattr(tex, "sun_disc"):
            tex.sun_disc = False
        links.new(tex.outputs["Color"], bg.inputs["Color"])
    except Exception:  # noqa: BLE001 - older / newer node API: a flat sky colour is still a visible world
        bg.inputs["Color"].default_value = (0.45, 0.62, 0.9, 1.0)
    bg.inputs["Strength"].default_value = strength
    bpy.context.scene.world = world


def sun(rotation, energy=3.0):
    data = bpy.data.lights.new("Sun", "SUN")
    data.energy = energy
    data.angle = math.radians(1.5)
    obj = bpy.data.objects.new("Sun", data)
    obj.rotation_euler = rotation
    link(obj)


def look_at(location, target, prev=None):
    """Euler rotation that points -Z at the target; `prev` keeps consecutive keyframes continuous (no 360-degree flips)."""
    quat = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y")
    return quat.to_euler("XYZ", prev) if prev is not None else quat.to_euler("XYZ")


def new_camera(name="Camera", lens=35.0):
    data = bpy.data.cameras.new(name)
    data.lens = lens
    data.clip_start, data.clip_end = 0.1, 100.0
    return link(bpy.data.objects.new(name, data))


def orbit_camera(cam, frames, target=(0.3, 1.8, 1.0), radius=8.5):
    """Keyframes for frames 0 .. frames + 1 (one extra on each side, so the Vector pass is valid on the first / last frame)."""
    prev = None
    for f in range(0, frames + 2):
        theta = math.radians(-35.0 + 1.3 * (f - 1))
        loc = (target[0] + radius * math.sin(theta), target[1] - radius * math.cos(theta), 2.4 + 0.02 * (f - 1))
        cam.location = loc
        prev = look_at(loc, target, prev)
        cam.rotation_euler = prev
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)


def render_settings(scene, frames, artist_defaults):
    scene.render.engine = "CYCLES"
    scene.frame_start, scene.frame_end = 1, frames
    if artist_defaults:  # what an artist's file looks like, so the bridge's overrides have something to override
        scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 1280, 720, 100
        scene.cycles.samples = 64
        scene.cycles.use_denoising = True
        scene.render.use_motion_blur = True
    else:
        scene.render.resolution_x = scene.render.resolution_y = 128
        scene.cycles.samples = 8
    scene.render.use_persistent_data = True  # the bridge turns it off


def main_scene(frames):
    scene = reset()
    render_settings(scene, frames, True)
    ground = add("plane", "Ground", checker("Checker", (0.85, 0.85, 0.8), (0.12, 0.14, 0.16), 0.6), size=60.0, location=(0, 0, 0))
    add("cube", "BlackCube", black_diffuse("PureBlack"), size=1.2, location=(-2.4, 1.2, 0.6))
    panel = add("plane", "EmissivePanel", emissive("Panel", (1.0, 0.85, 0.6), 8.0), size=1.0, location=(2.2, 4.2, 1.5),
                rotation=(math.radians(90), 0, 0))
    panel.scale = (2.4, 1.4, 1.0)
    add("uv_sphere", "ChromeSphere", principled("Chrome", (0.9, 0.9, 0.95), metallic=1.0, roughness=0.05), radius=0.9,
        location=(0.4, 0.2, 0.9), segments=64, ring_count=32)
    torus = add("torus", "GoldTorus", principled("Gold", (1.0, 0.72, 0.28), metallic=1.0, roughness=0.2), major_radius=0.7,
                minor_radius=0.22, location=(1.9, 1.6, 0.8), rotation=(math.radians(70), 0, math.radians(25)))
    add("cube", "RedBox", principled("Red", (0.75, 0.1, 0.08), roughness=0.6), size=1.0, location=(-0.7, 3.0, 0.5),
        rotation=(0, 0, math.radians(30)))
    add("cylinder", "TealCylinder", principled("Teal", (0.1, 0.55, 0.5), roughness=0.35), radius=0.5, depth=1.5, location=(3.7, 0.8, 0.75))
    sky(1.0)
    sun((math.radians(48), 0.0, math.radians(-28)))
    cam = new_camera()
    scene.camera = cam
    orbit_camera(cam, frames)
    for f in range(0, frames + 2):  # the torus slides and turns
        torus.location = (1.9 - 0.07 * (f - 1), 1.6, 0.8)
        torus.rotation_euler = (math.radians(70), 0, math.radians(25 + 4 * (f - 1)))
        torus.keyframe_insert("location", frame=f)
        torus.keyframe_insert("rotation_euler", frame=f)
    return scene


def tiny_scene(frames=8):
    scene = reset()
    render_settings(scene, frames, False)
    add("plane", "Ground", checker("Checker", (0.85, 0.85, 0.8), (0.12, 0.14, 0.16), 0.6), size=30.0, location=(0, 0, 0))
    add("cube", "Cube", principled("Red", (0.75, 0.1, 0.08)), size=1.0, location=(0, 2.0, 0.5))
    sky(1.0)
    sun((math.radians(48), 0.0, math.radians(-28)))
    return scene


def build(variant, frames):
    if variant == "main":
        return main_scene(frames)
    scene = tiny_scene()
    if variant == "no-camera":
        return scene
    cam = new_camera()
    scene.camera = cam
    orbit_camera(cam, 8, target=(0, 2.0, 0.5), radius=6.0)
    if variant == "compositor":
        tree = bpy.data.node_groups.new("Compositing", "CompositorNodeTree")
        scene.compositing_node_group = tree
        rl, inv = tree.nodes.new("CompositorNodeRLayers"), tree.nodes.new("CompositorNodeInvert")
        tree.links.new(rl.outputs["Image"], inv.inputs["Color"])
        try:
            comp = tree.nodes.new("CompositorNodeComposite")
            tree.links.new(inv.outputs["Color"], comp.inputs["Image"])
        except RuntimeError:  # Blender 5: the output of the compositing tree is a Group Output
            tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            out = tree.nodes.new("NodeGroupOutput")
            tree.links.new(inv.outputs["Color"], out.inputs["Image"])
    elif variant == "two-cameras":
        second = new_camera("Camera.B", lens=50.0)
        orbit_camera(second, 8, target=(0, 2.0, 0.5), radius=4.0)
        m1, m2 = scene.timeline_markers.new("A", frame=1), scene.timeline_markers.new("B", frame=5)
        m1.camera, m2.camera = cam, second
    elif variant == "layers":
        scene.view_layers[0].name = "My.Layer"
        scene.view_layers.new("Layer.001")
    elif variant == "layer-samples":
        scene.view_layers[0].samples = 16  # Cycles renders this layer with 16 samples, whatever the scene's sample count
    elif variant == "pixel-aspect":
        scene.render.pixel_aspect_x = 2.0  # an anamorphic 2 : 1 pixel: the camera frames a picture twice as wide
    elif variant == "working-space":
        bpy.ops.wm.set_working_color_space(working_space="ACEScg")  # the file's scene-linear space: a read-only property, changed by this operator
    elif variant == "freestyle":
        scene.render.use_freestyle = True  # the master switch; the view layer's own one is on by default, but be explicit
        scene.view_layers[0].use_freestyle = True
        settings = scene.view_layers[0].freestyle_settings
        lineset = settings.linesets[0] if len(settings.linesets) else settings.linesets.new("LineSet")
        lineset.linestyle = bpy.data.linestyles.new("LineStyle")  # the empty startup file has none, and without a line style nothing is drawn
    elif variant == "ortho-camera":
        cam.data.type, cam.data.ortho_scale = "ORTHO", 7.0
    elif variant == "pano-camera":
        cam.data.type, cam.data.panorama_type = "PANO", "FISHEYE_EQUISOLID"
    return scene


def main():
    a = args()
    scene = build(a.variant, a.frames)
    if a.variant == "no-camera":
        scene.camera = None
    bpy.ops.wm.save_as_mainfile(filepath=a.out, compress=False)
    print(f"[scene] {a.variant}: saved {a.out} (camera {scene.camera.name if scene.camera else None}, frames {scene.frame_start}..{scene.frame_end})")


main()
