"""LuminaRT scene generator (Blender / bpy).

Procedurally builds an indoor architectural room (walls, floor, window, glossy
spheres, metallic pillars, rough wooden crates, area light + colored spotlights),
a smooth camera fly-through and one moving element (object or light) so that the
Cycles Vector pass carries genuine motion.

Animation keyframes are written for frames 0..seq_len+1 (one extra on each side)
so Cycles can evaluate the previous/next frame transforms for the Vector pass on
the first and last rendered frame as well.

Usage (standalone, mostly for debugging):
    blender --background --factory-startup --python-exit-code 1 --python data_gen/generate_scenes.py -- --seed 3 --save-blend scene.blend
"""
import math
import random
import sys

import bpy
from mathutils import Vector

ROOM_W = 8.0   # x extent
ROOM_D = 8.0   # y extent
ROOM_H = 3.5   # z extent
WALL_T = 0.2

NORMAL_CONVENTION = ("Normal pass is world-space; camera_world_to_view[t] @ n gives Blender camera space "
                     "(+X right, +Y up, +Z towards the viewer)")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
        for block in list(coll):
            coll.remove(block)


def _link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _smooth(obj):
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def make_material(name, color=(0.8, 0.8, 0.8), metallic=0.0, roughness=0.5, texture=None, rng=None):
    """Principled BSDF with optional procedural texture ('checker' | 'wood')."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)

    if texture is not None:
        coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        links.new(coord.outputs["Object"], mapping.inputs["Vector"])
        if texture == "checker":
            tex = nodes.new("ShaderNodeTexChecker")
            tex.inputs["Scale"].default_value = 1.5
            tex.inputs["Color1"].default_value = (*color, 1.0)
            tex.inputs["Color2"].default_value = tuple(min(1.0, c * 0.25 + 0.02) for c in color) + (1.0,)
            links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        elif texture == "wood":
            tex = nodes.new("ShaderNodeTexWave")
            tex.wave_type = "BANDS"
            tex.inputs["Scale"].default_value = 6.0
            tex.inputs["Distortion"].default_value = 6.0
            tex.inputs["Detail"].default_value = 3.0
            ramp = nodes.new("ShaderNodeValToRGB")
            dark = tuple(c * 0.45 for c in color)
            ramp.color_ramp.elements[0].color = (*dark, 1.0)
            ramp.color_ramp.elements[1].color = (*color, 1.0)
            links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
            links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def add_box(name, center, size, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    obj.data.materials.append(mat)
    return obj


def add_sphere(name, center, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=center, segments=64, ring_count=32)
    obj = bpy.context.active_object
    obj.name = name
    _smooth(obj)
    obj.data.materials.append(mat)
    return obj


def add_cylinder(name, center, radius, height, mat):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=height, location=center, vertices=64)
    obj = bpy.context.active_object
    obj.name = name
    _smooth(obj)
    obj.data.materials.append(mat)
    return obj


def look_at_euler(location, target, prev=None):
    """Euler rotation that points an object's -Z axis (camera/spot) at target."""
    quat = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y")
    return quat.to_euler("XYZ", prev) if prev is not None else quat.to_euler("XYZ")


def add_light(name, kind, location, energy, color, rotation=(0.0, 0.0, 0.0), size=1.0, spot_deg=None):
    data = bpy.data.lights.new(name, kind)
    data.energy = energy
    data.color = color
    if kind == "AREA":
        data.shape = "SQUARE"
        data.size = size
    elif kind == "SPOT":
        data.spot_size = math.radians(spot_deg or 50.0)
        data.spot_blend = 0.3
        data.shadow_soft_size = size
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = rotation
    _link(obj)
    try:  # keep emitters out of the camera view (they have no albedo)
        obj.visible_camera = False
    except AttributeError:
        pass
    return obj


# --------------------------------------------------------------------------- #
# scene construction
# --------------------------------------------------------------------------- #
def build_room(rng):
    hx, hy = ROOM_W / 2, ROOM_D / 2

    def pastel():
        return tuple(rng.uniform(0.35, 0.9) for _ in range(3))

    wall_mat = make_material("Wall", pastel(), roughness=rng.uniform(0.6, 0.95))
    wall_mat2 = make_material("WallAccent", pastel(), roughness=rng.uniform(0.5, 0.9))
    floor_mat = make_material("Floor", pastel(), roughness=rng.uniform(0.15, 0.4), texture="checker")
    ceil_mat = make_material("Ceiling", (0.9, 0.9, 0.9), roughness=0.9)

    add_box("Floor", (0, 0, -WALL_T / 2), (ROOM_W + 2 * WALL_T, ROOM_D + 2 * WALL_T, WALL_T), floor_mat)
    add_box("Ceiling", (0, 0, ROOM_H + WALL_T / 2), (ROOM_W + 2 * WALL_T, ROOM_D + 2 * WALL_T, WALL_T), ceil_mat)
    add_box("Wall_-X", (-hx - WALL_T / 2, 0, ROOM_H / 2), (WALL_T, ROOM_D + 2 * WALL_T, ROOM_H), wall_mat)
    add_box("Wall_+X", (hx + WALL_T / 2, 0, ROOM_H / 2), (WALL_T, ROOM_D + 2 * WALL_T, ROOM_H), wall_mat)
    add_box("Wall_-Y", (0, -hy - WALL_T / 2, ROOM_H / 2), (ROOM_W + 2 * WALL_T, WALL_T, ROOM_H), wall_mat2)

    # +Y wall with a window opening (x in [-win_w/2, win_w/2], z in [sill, head])
    win_w, sill, head = rng.uniform(2.0, 3.2), rng.uniform(0.7, 1.0), rng.uniform(2.4, 2.9)
    yc = hy + WALL_T / 2
    side_w = (ROOM_W + 2 * WALL_T - win_w) / 2
    add_box("Wall_+Y_below", (0, yc, sill / 2), (ROOM_W + 2 * WALL_T, WALL_T, sill), wall_mat2)
    add_box("Wall_+Y_above", (0, yc, (head + ROOM_H) / 2), (ROOM_W + 2 * WALL_T, WALL_T, ROOM_H - head), wall_mat2)
    mid_z, mid_h = (sill + head) / 2, head - sill
    add_box("Wall_+Y_left", (-(win_w / 2 + side_w / 2), yc, mid_z), (side_w, WALL_T, mid_h), wall_mat2)
    add_box("Wall_+Y_right", ((win_w / 2 + side_w / 2), yc, mid_z), (side_w, WALL_T, mid_h), wall_mat2)
    return {"win_w": win_w, "sill": sill, "head": head}


def build_world(rng):
    world = bpy.data.worlds.new("Sky")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    tint = rng.uniform(0.0, 1.0)
    bg.inputs["Color"].default_value = (0.45 + 0.3 * (1 - tint), 0.6, 0.85 + 0.15 * tint, 1.0)
    bg.inputs["Strength"].default_value = rng.uniform(0.6, 1.6)
    bpy.context.scene.world = world
    return float(bg.inputs["Strength"].default_value)


def build_lights(rng, window):
    hy = ROOM_D / 2
    lights = {}
    # sunlight-like area light just outside the window, shining inwards (-Y)
    lights["window"] = add_light(
        "WindowLight", "AREA", (0.0, hy + 1.5, (window["sill"] + window["head"]) / 2),
        energy=rng.uniform(800, 2500), color=(1.0, 0.95, 0.85), rotation=(-math.pi / 2, 0, 0),
        size=max(window["win_w"], 2.0))
    # ceiling panel
    lights["ceiling"] = add_light(
        "CeilingLight", "AREA", (rng.uniform(-1, 1), rng.uniform(-1, 1), ROOM_H - 0.05),
        energy=rng.uniform(150, 450), color=(1.0, 0.97, 0.9), size=rng.uniform(1.0, 2.0))
    # colored spotlights aimed at the floor
    lights["spots"] = []
    for i in range(rng.randint(1, 2)):
        hue = rng.random()
        color = _hsv_to_rgb(hue, rng.uniform(0.5, 0.95), 1.0)
        loc = (rng.uniform(-3, 3), rng.uniform(-3, 3), ROOM_H - 0.3)
        tgt = (rng.uniform(-2.5, 2.5), rng.uniform(-2.5, 2.5), 0.0)
        spot = add_light(f"Spot{i}", "SPOT", loc, energy=rng.uniform(300, 900), color=color,
                         rotation=look_at_euler(loc, tgt), size=0.1, spot_deg=rng.uniform(35, 65))
        spot["target"] = tgt
        lights["spots"].append(spot)
    return lights


def _hsv_to_rgb(h, s, v):
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]


def camera_path(rng, seq_len):
    """Return fn(frame) -> (position, target); linear fly-through with a gentle sweep."""
    p0 = Vector((rng.uniform(-2.2, 0.0), rng.uniform(-3.3, -2.6), rng.uniform(1.2, 1.8)))
    p1 = Vector((p0.x + rng.uniform(-0.6, 1.8), p0.y + rng.uniform(1.0, 1.8), p0.z + rng.uniform(-0.15, 0.15)))
    t0 = Vector((rng.uniform(-1.5, 0.5), ROOM_D / 2, rng.uniform(0.9, 1.6)))
    t1 = Vector((t0.x + rng.uniform(-1.5, 1.5), ROOM_D / 2, t0.z + rng.uniform(-0.2, 0.2)))

    def at(frame):
        u = (frame - 1) / max(seq_len - 1, 1)  # u=0 at first frame, 1 at last; extrapolates linearly
        return p0.lerp(p1, u), t0.lerp(t1, u)

    return at, (p0, p1)


def build_camera(rng, seq_len, resolution):
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 28.0
    cam_data.clip_start, cam_data.clip_end = 0.05, 30.0
    cam = bpy.data.objects.new("Camera", cam_data)
    _link(cam)
    bpy.context.scene.camera = cam

    path, ends = camera_path(rng, seq_len)
    prev = None
    for frame in range(0, seq_len + 2):
        pos, tgt = path(frame)
        cam.location = pos
        prev = look_at_euler(pos, tgt, prev)
        cam.rotation_euler = prev
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_euler", frame=frame)
    return cam, ends


def _animate_linear(obj, a, b, seq_len, prop="location"):
    a, b = Vector(a), Vector(b)
    for frame in range(0, seq_len + 2):
        u = (frame - 1) / max(seq_len - 1, 1)
        setattr(obj, prop, a.lerp(b, u))
        obj.keyframe_insert(prop, frame=frame)


def build_props(rng, cam_ends):
    """Scatter glossy spheres, metallic pillars and rough wooden crates; return movable candidates."""
    placed = []  # (x, y, radius)
    cam_pts = [Vector((cam_ends[0].x, cam_ends[0].y, 0)), Vector((cam_ends[1].x, cam_ends[1].y, 0))]

    def free_spot(radius):
        for _ in range(200):
            x, y = rng.uniform(-3.3, 3.3), rng.uniform(-3.3, 3.0)
            if any(math.hypot(x - px, y - py) < radius + pr + 0.15 for px, py, pr in placed):
                continue
            if any(math.hypot(x - c.x, y - c.y) < radius + 0.9 for c in cam_pts):
                continue
            placed.append((x, y, radius))
            return x, y
        return None

    movers = []
    for i in range(rng.randint(2, 4)):  # glossy spheres
        r = rng.uniform(0.3, 0.55)
        spot = free_spot(r)
        if spot is None:
            continue
        col = _hsv_to_rgb(rng.random(), rng.uniform(0.3, 0.9), rng.uniform(0.5, 0.95))
        mat = make_material(f"Glossy{i}", col, metallic=rng.choice([0.0, 0.0, 1.0]), roughness=rng.uniform(0.03, 0.2))
        movers.append(add_sphere(f"Sphere{i}", (spot[0], spot[1], r), r, mat))
    for i in range(rng.randint(1, 2)):  # metallic pillars
        r, h = rng.uniform(0.2, 0.35), ROOM_H
        spot = free_spot(r)
        if spot is None:
            continue
        mat = make_material(f"Metal{i}", (0.85, 0.85, 0.9), metallic=1.0, roughness=rng.uniform(0.1, 0.3))
        add_cylinder(f"Pillar{i}", (spot[0], spot[1], h / 2), r, h, mat)
    for i in range(rng.randint(2, 3)):  # rough wooden crates
        s = rng.uniform(0.4, 0.8)
        spot = free_spot(s * 0.8)
        if spot is None:
            continue
        mat = make_material(f"Wood{i}", (0.55, 0.33, 0.15), roughness=rng.uniform(0.6, 0.9), texture="wood")
        crate = add_box(f"Crate{i}", (spot[0], spot[1], s / 2), (s, s, s), mat)
        crate.rotation_euler.z = rng.uniform(0, math.pi)
        movers.append(crate)
    return movers


def view_rotation(cam):
    """The 3x3 rotation taking world-space vectors (the Normal pass) to Blender camera space, for the scene's CURRENT frame.

    Camera space: +X right, +Y up, +Z towards the viewer (the camera looks down -Z). src/dataset.py flips Y on top of this to get
    the image-aligned frame (+Y down). Shared by the dataset renderer and scripts/blender_export_passes.py.
    """
    r = cam.matrix_world.to_quaternion().to_matrix()  # camera -> world, exactly orthonormal
    return [list(row) for row in r.transposed()]


def camera_world_to_view(cam, seq_len):
    """Per rendered frame, view_rotation(cam). Entry t belongs to file frame t (Blender frame t + 1)."""
    scene = bpy.context.scene
    out = []
    for frame in range(1, seq_len + 1):
        scene.frame_set(frame)
        out.append(view_rotation(cam))
    scene.frame_set(scene.frame_start)
    return out


def build_scene(seed, seq_len=8, resolution=512):
    """Build a full randomized scene; returns a metadata dict. Frames are 1..seq_len."""
    rng = random.Random(seed)
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, seq_len
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100

    window = build_room(rng)
    sky_strength = build_world(rng)
    lights = build_lights(rng, window)
    cam, cam_ends = build_camera(rng, seq_len, resolution)
    movers = build_props(rng, cam_ends)

    # exactly one moving element: an object (or a spotlight when no mover was placed / by coin flip)
    kind = "object" if movers and rng.random() < 0.6 else "light"
    if kind == "object":
        obj = rng.choice(movers)
        a = Vector(obj.location)
        d = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0)).normalized() * rng.uniform(0.8, 1.6)
        b = a + d
        b.x, b.y = max(-3.4, min(3.4, b.x)), max(-3.4, min(3.4, b.y))
        _animate_linear(obj, a, b, seq_len)
        mover_name = obj.name
    else:
        spot = lights["spots"][0]
        a = Vector(spot.location)
        b = a + Vector((rng.uniform(-2, 2), rng.uniform(-2, 2), 0))
        _animate_linear(spot, a, b, seq_len)
        mover_name = spot.name

    return {"seed": seed, "seq_len": seq_len, "resolution": resolution, "window": window,
            "sky_strength": sky_strength, "mover_kind": kind, "mover": mover_name,
            "camera_world_to_view": camera_world_to_view(cam, seq_len), "normal_convention": NORMAL_CONVENTION}


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--save-blend", default=None)
    args = ap.parse_args(argv)
    print(build_scene(args.seed, args.frames, args.resolution))
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=args.save_blend)
