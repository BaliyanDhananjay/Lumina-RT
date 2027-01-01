"""Generate an original, self-contained dog animation in Blender 5.3.

blender --background --factory-startup --python make_dog_tree_scene.py -- --out dog.blend
"""

import argparse
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector


TAU = math.tau
RADIUS = 2.12


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", "--output", type=Path, required=True)
    parser.add_argument("--frames", default="1:120")
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    try:
        args.first, args.last = map(int, args.frames.split(":"))
    except ValueError:
        parser.error("--frames must be START:END")
    if not 1 <= args.first < args.last or args.samples < 1:
        parser.error("provide at least two frames and a positive sample count")
    args.out = args.out.resolve()
    if args.out.suffix.lower() != ".blend":
        parser.error("--out must end in .blend")
    if args.out.exists():
        parser.error(f"will not overwrite {args.out}")
    return args


def link(obj, parent=None):
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent
    return obj


def empty(name, xyz=(0, 0, 0), parent=None):
    obj = link(bpy.data.objects.new(name, None), parent)
    obj.location = xyz
    return obj


def material(name, color, roughness=.65, variation=None):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    surface = nodes.get("Principled BSDF")
    surface.inputs["Base Color"].default_value = (*color, 1)
    surface.inputs["Roughness"].default_value = roughness
    if variation:
        high, scale, bump_strength = variation
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = 2
        links.new(nodes.new("ShaderNodeTexCoord").outputs["Object"], noise.inputs["Vector"])
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*color, 1)
        ramp.color_ramp.elements[1].color = (*high, 1)
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], surface.inputs["Base Color"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = .035
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], surface.inputs["Normal"])
    return mat


def mesh(name, vertices, faces, mat):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    obj = link(bpy.data.objects.new(name, data))
    obj.data.materials.append(mat)
    return obj


def ellipsoid(name, xyz, radii, mat, parent=None, *, faceted=False):
    if faceted:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2)
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12)
    obj = bpy.context.object
    obj.name, obj.parent = name, parent
    obj.location, obj.scale = xyz, radii
    obj.data.materials.append(mat)
    if not faceted:
        for poly in obj.data.polygons:
            poly.use_smooth = True
    return obj


def tube(name, points, radii, mat, parent=None):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth, data.bevel_resolution = 1, 3
    data.use_fill_caps = True
    spline = data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for point, xyz, radius in zip(spline.points, points, radii):
        point.co = (*xyz, 1)
        point.radius = radius
    obj = link(bpy.data.objects.new(name, data), parent)
    data.materials.append(mat)
    return obj


def plank(name, xyz, dimensions, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=xyz)
    obj = bpy.context.object
    obj.name, obj.dimensions = name, dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    modifier = obj.modifiers.new("Soft planed edges", "BEVEL")
    modifier.width, modifier.segments = .025, 2
    obj.data.materials.append(mat)
    return obj


def surroundings(rng):
    lawn = material("Meadow - procedural moss", (.054, .114, .034), variation=((.20, .29, .073), 9, .35))
    track = material("Packed golden gravel", (.21, .142, .072), variation=((.44, .35, .21), 45, .44))
    rock = material("Pale fieldstone", (.35, .31, .23))
    bark = material("Warm oak bark", (.095, .046, .022), variation=((.26, .125, .050), 6, .30))
    wood = material("Weathered cedar", (.25, .119, .047), variation=((.44, .25, .102), 7, .19))
    greens = [material(f"Leaf crown tone {i}", color, .84) for i, color in enumerate([
        (.065, .19, .074), (.115, .30, .085), (.20, .38, .10), (.26, .44, .13), (.091, .23, .13)])]
    mesh("Textured field", [(-22, -22, 0), (22, -22, 0), (22, 22, 0), (-22, 22, 0)], [(0, 1, 2, 3)], lawn)
    divisions = 120
    vertices = [(radius * math.cos(TAU * index / divisions), radius * math.sin(TAU * index / divisions), .013)
                for radius in (1.55, 2.68) for index in range(divisions)]
    mesh("Circular running track", vertices, [(index, divisions + index, divisions + (index + 1) % divisions, (index + 1) % divisions)
                                                for index in range(divisions)], track)
    for index in range(42):
        angle = (index + rng.uniform(-.18, .18)) * TAU / 42
        radius = rng.uniform(2.65, 2.78)
        ellipsoid("Track edging stone", (radius * math.cos(angle), radius * math.sin(angle), .045),
                  (rng.uniform(.11, .22), .10, .07), rock, faceted=True).rotation_euler.z = angle
    tuft_points, tuft_faces = [], []
    for _ in range(710):
        radius, angle = rng.uniform(.7, 9), rng.uniform(0, TAU)
        if 1.47 < radius < 2.79:
            continue
        xpos, ypos = radius * math.cos(angle), radius * math.sin(angle)
        for _ in range(rng.randint(3, 6)):
            lean_x, lean_y = rng.uniform(-.12, .12), rng.uniform(-.12, .12)
            base = len(tuft_points)
            tuft_points.extend([(xpos, ypos, .004), (xpos + .027, ypos + .016, .004),
                                (xpos + .016 + lean_x, ypos + lean_y, rng.uniform(.10, .31))])
            tuft_faces.append((base, base + 1, base + 2))
    grass = mesh("Scattered meadow blades", tuft_points, tuft_faces, greens[2])
    for green in greens[:2]:
        grass.data.materials.append(green)
    for face in grass.data.polygons:
        face.material_index = rng.randrange(3)
    for index in range(17):
        angle = TAU * index / 17
        radius = rng.uniform(4.0, 6.9)
        ellipsoid("Low violet-green shrub", (radius * math.cos(angle), radius * math.sin(angle), .15),
                  (rng.uniform(.32, .65), rng.uniform(.22, .42), rng.uniform(.19, .38)), rng.choice(greens), faceted=True)
    for index in range(7):
        plank("Cedar fence post", (index * 1.13 - 3.4, 4.75, .47), (.15, .16, .98), wood)
    for height in (.37, .72):
        plank("Cedar fence rail", (0, 4.75, height), (6.85, .09, .13), wood)
    for xpos in (-4.1, -2.75):
        plank("Bench leg", (xpos, -.93, .21), (.13, .43, .42), wood)
        plank("Bench upright", (xpos, -.73, .56), (.095, .095, .64), wood)
    for ypos in (-1.12, -.96, -.80):
        plank("Bench seat slat", (-3.42, ypos, .42), (1.65, .13, .08), wood)
    for height in (.64, .81):
        plank("Bench back slat", (-3.42, -.72, height), (1.65, .085, .13), wood)

    tube("Oak - curved trunk", [(0, 0, -.04), (-.08, .02, .43), (-.12, .08, 1.10), (.02, .10, 1.90), (.18, .12, 2.95)],
         [.42, .32, .26, .21, .064], bark)
    for index in range(7):
        angle = index * TAU / 7
        direction = Vector((math.cos(angle), math.sin(angle), 0))
        tube("Oak - exposed root", [(0, 0, .20), tuple(direction * .47 + Vector((0, 0, .12))), tuple(direction * rng.uniform(.67, 1.02))],
             [.14, .10, .018], bark)
    crown = []
    for index in range(8):
        angle = index * TAU / 8 + .16
        xpos, ypos = math.cos(angle), math.sin(angle)
        top = (1.38 * xpos, 1.38 * ypos, rng.uniform(2.80, 3.48))
        tube("Oak - curved fork", [(0, .09, rng.uniform(1.52, 1.95)), (.52 * xpos, .52 * ypos, 2.31), top], [.15, .11, .028], bark)
        for offset in (.77, 1.12):
            leaf = ellipsoid("Oak - faceted leaves", (top[0] * offset, top[1] * offset, top[2] + rng.uniform(.06, .40)),
                             (rng.uniform(.53, .80), rng.uniform(.55, .79), rng.uniform(.37, .63)), rng.choice(greens), faceted=True)
            crown.append(leaf)
    crown.append(ellipsoid("Oak - top crown", (.1, .1, 3.58), (1.05, .92, .62), greens[3], faceted=True))
    return crown


def dog():
    gold = material("Honey coat", (.61, .243, .072), .53)
    chest = material("Apricot cream", (.87, .63, .33), .67)
    ears = material("Copper ears", (.32, .106, .036), .63)
    ink = material("Nose and eyes", (.018, .012, .014), .29)
    ivory = material("Eye catchlights", (.96, .96, .88), .28)
    accent = material("Lake-blue collar and scarf", (.026, .43, .48), .57)
    root = empty("DOG - orbit root")
    body = empty("DOG - chest pitch and inward roll", parent=root)
    ellipsoid("DOG - torso", (-.075, 0, 0), (.525, .205, .223), gold, body)
    ellipsoid("DOG - shoulder and breast", (.25, 0, -.028), (.235, .212, .225), gold, body)
    ellipsoid("DOG - cream chest bib", (.357, 0, -.051), (.149, .154, .187), chest, body)
    ellipsoid("DOG - rising neck", (.415, 0, .117), (.236, .147, .188), gold, body).rotation_euler.y = -.38
    head = empty("DOG - forward head tracking", (.551, 0, .233), body)
    ellipsoid("DOG - head", (.067, 0, .035), (.218, .149, .154), gold, head)
    ellipsoid("DOG - snout", (.239, 0, -.020), (.159, .104, .082), chest, head)
    ellipsoid("DOG - nose", (.351, 0, -.009), (.047, .075, .052), ink, head)
    ellipsoid("DOG - lower jaw", (.209, 0, -.075), (.132, .087, .043), gold, head)
    flaps = []
    for side in (-1, 1):
        ellipsoid("DOG - eye", (.169, side * .129, .063), (.036, .022, .040), ink, head)
        ellipsoid("DOG - eye glint", (.183, side * .146, .078), (.011, .009, .011), ivory, head)
        flap = empty(f"DOG - ear hinge {side:+d}", (.00, side * .110, .101), head)
        ellipsoid("DOG - floppy ear", (-.041, side * .027, -.102), (.098, .049, .160), ears, flap)
        flaps.append(flap)
    bpy.ops.mesh.primitive_torus_add(major_segments=36, minor_segments=10, major_radius=.143, minor_radius=.023)
    collar = bpy.context.object
    collar.name, collar.parent = "DOG - turquoise collar", body
    collar.location, collar.rotation_euler.y = (.44, 0, .133), 1.18
    collar.data.materials.append(accent)
    scarf = mesh("DOG - pointed scarf", [(.46, -.13, .059), (.56, -.045, .02), (.39, -.073, -.135), (.425, -.118, .007)],
                 [(0, 1, 2), (2, 3, 0)], accent)
    scarf.parent = body
    scarf.modifiers.new("Fabric thickness", "SOLIDIFY").thickness = .008
    tail = empty("DOG - wag hinge", (-.49, 0, .068), body)
    tube("DOG - lifted tail", [(0, 0, 0), (-.13, 0, .09), (-.31, 0, .18), (-.45, .01, .285), (-.49, .018, .34)],
         [.080, .070, .055, .029, .009], gold, tail)
    legs = []
    for fore in (True, False):
        for side in (-1, 1):
            name = f"DOG - {'fore' if fore else 'hind'} {'left' if side > 0 else 'right'}"
            shoulder = Vector((.33 if fore else -.37, side * .151, -.068 if fore else -.027))
            upper = ellipsoid(name + " upper", (0, 0, 0), (.085 if fore else .117, .077 if fore else .101, .17), gold, root)
            lower = ellipsoid(name + " lower", (0, 0, 0), (.058, .062, .17), gold, root)
            paw = ellipsoid(name + " paw", (0, 0, 0), (.101, .069, .061), chest, root)
            legs.append((fore, side, shoulder, upper, lower, paw))
    return root, body, head, flaps, tail, legs


def segment(obj, start, end, frame):
    direction = end - start
    obj.location = (start + end) / 2
    rotation = direction.to_track_quat("Z", "Y")
    obj.rotation_mode = "QUATERNION"
    if obj.rotation_quaternion.dot(rotation) < 0:
        rotation.negate()
    obj.rotation_quaternion = rotation
    obj.scale.z = direction.length * .58
    for path in ("location", "rotation_quaternion", "scale"):
        obj.keyframe_insert(path, frame=frame)


def animate(scene, first, last, crown, rig):
    root, body, head, flaps, tail, legs = rig
    sun = link(bpy.data.objects.new("Late afternoon - warm soft sun", bpy.data.lights.new("Sun", "SUN")))
    sun.data.energy, sun.data.angle, sun.data.color = 2.35, math.radians(5), (1, .78, .51)
    world = bpy.data.worlds.new("Afternoon sky")
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    sky = nodes.new("ShaderNodeTexSky")
    sky.sun_disc = False
    sky.sun_elevation = math.radians(36)
    background = nodes.get("Background")
    background.inputs["Strength"].default_value = .24
    links.new(sky.outputs["Color"], background.inputs["Color"])
    scene.world = world

    cameras = [link(bpy.data.objects.new(name, bpy.data.cameras.new(name))) for name in ("01 - Courtyard orbit", "02 - Low tracking")]
    cameras[0].data.lens, cameras[1].data.lens = 35, 40
    previous = [None, None]
    rate = 1.7 * TAU / max(119, last - first)
    period, stance = 9.7, .35

    def path(frame):
        angle = -1.4 + (frame - first) * rate
        return angle, Vector((RADIUS * math.cos(angle), RADIUS * math.sin(angle), 0))

    def plant(frame, shoulder):
        angle, center = path(frame)
        center += Euler((0, 0, angle + math.pi / 2)).to_matrix() @ Vector((shoulder.x, shoulder.y, 0))
        center.z = .075
        return center

    for frame in range(first - 1, last + 2):
        angle, center = path(frame)
        yaw = Euler((0, 0, angle + math.pi / 2))
        to_root = yaw.to_matrix().transposed()
        gait = TAU * (frame - first) / period
        root.location, root.rotation_euler = center, yaw
        body.location.z = .605 + .031 * math.sin(2 * gait)
        body.rotation_euler = (.18, .068 * math.cos(2 * gait), -.02)
        head.rotation_euler = (-.13, -.059 * math.cos(2 * gait), .08)
        tail.rotation_euler = (0, .12 * math.cos(gait), .36 * math.sin(gait + .65))
        for index, flap in enumerate(flaps):
            flap.rotation_euler = ((index * 2 - 1) * .27 + .19 * math.sin(gait + index), .28 * math.sin(gait - .8), 0)
        for obj, paths in ((root, ("location", "rotation_euler")), (body, ("location", "rotation_euler")),
                           (head, ("rotation_euler",)), (tail, ("rotation_euler",)), *((flap, ("rotation_euler",)) for flap in flaps)):
            for key in paths:
                obj.keyframe_insert(key, frame=frame)
        body_matrix = body.rotation_euler.to_matrix()
        for fore, side, shoulder, upper, lower, paw in legs:
            offset = (0 if (side > 0) == fore else .5) + (0 if fore else .07)
            phase = ((frame - first) / period + offset) % 1
            midstance = frame + (stance / 2 - phase) * period
            heel = plant(midstance, shoulder)
            swing = max(0, (phase - stance) / (1 - stance))
            if swing:
                heel = heel.lerp(plant(midstance + period, shoulder), swing * swing * (3 - 2 * swing))
                heel.z += .27 * math.sin(math.pi * swing) ** 1.4
            foot = to_root @ (heel - center)
            hip = body.location + body_matrix @ shoulder
            axis = (foot - hip).normalized()
            bend = Vector((-1 if fore else 1, 0, 0))
            bend = (bend - axis * bend.dot(axis)).normalized()
            distance = (foot - hip).length
            knee = (hip + foot) / 2 + bend * math.sqrt(max(.017 ** 2, .335 ** 2 - (distance / 2) ** 2))
            segment(upper, hip, knee, frame)
            segment(lower, knee, foot + Vector((0, 0, .037)), frame)
            paw.location, paw.rotation_euler.y = foot, -.62 * math.sin(TAU * swing) if swing else 0
            paw.keyframe_insert("location", frame=frame)
            paw.keyframe_insert("rotation_euler", frame=frame)
        for index, (camera, distance, elevation, lag, follow, aim) in enumerate(zip(cameras, (7.15, 5.7), (2.95, 1.35), (.51, .95), (.21, .80), (1.53, .91))):
            orbit = angle + lag
            camera.location = (distance * math.cos(orbit), distance * math.sin(orbit), elevation)
            target = center * follow + Vector((0, 0, aim))
            quaternion = (target - camera.location).to_track_quat("-Z", "Y")
            angles = quaternion.to_euler("XYZ", previous[index]) if previous[index] is not None else quaternion.to_euler("XYZ")
            camera.rotation_euler, previous[index] = angles, angles
            camera.keyframe_insert("location", frame=frame)
            camera.keyframe_insert("rotation_euler", frame=frame)
        if (frame - first + 1) % 6 == 0 or frame == last + 1:
            azimuth = -.66 + .60 * (frame - first) / max(1, last - first)
            sun.rotation_euler = Vector((-math.cos(azimuth), -math.sin(azimuth), -.67)).to_track_quat("-Z", "Y").to_euler()
            sun.keyframe_insert("rotation_euler", frame=frame)
            for index, leaf in enumerate(crown):
                breeze = .030 * math.sin(frame / 9.5 + index * .35)
                leaf.rotation_euler = (breeze, .71 * breeze, .03 * index)
                leaf.keyframe_insert("rotation_euler", frame=frame)
    scene.timeline_markers.new("Courtyard orbit", frame=first).camera = cameras[0]
    scene.timeline_markers.new("Cut: low follow", frame=(first + last + 1) // 2).camera = cameras[1]
    scene.camera = cameras[0]


def main():
    args = arguments()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Oak Track - LuminaRT outdoor stress test"
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = scene.cycles.use_adaptive_sampling = False
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.fps, scene.render.fps_base = 24, 1
    scene.render.use_motion_blur = False
    scene.frame_start, scene.frame_end = args.first, args.last
    animate(scene, args.first, args.last, surroundings(random.Random(1701)), dog())
    scene.frame_set(args.first)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out), compress=True)
    print(f"Created {args.out} ({args.first}:{args.last}, {args.samples} samples)")


if __name__ == "__main__":
    main()