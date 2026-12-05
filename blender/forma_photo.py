# Forma -> Blender photoreal render bridge.
#
# Usage: blender --background --factory-startup --python forma_photo.py -- scene.glb out.png
#
# Shared by the native bridge (`forma_core::export::render_photo_from_glb_bytes`, embedded via
# include_str!) and the npm bridge (`bin/blend-bridge.mjs`).
#
# Imports a Forma scene .glb, rebuilds cameras / lights / world exactly from the lossless
# `extras.forma_staging` block (Z-up metres == Blender world space), then renders one still.
# Prints `FORMA_OK: ...` on success or `FORMA_ERR: ...` and exits 1 on failure.

import json
import math
import os
import struct
import sys
import time
import traceback

import bpy
from mathutils import Vector


def fail(msg):
    print("FORMA_ERR: " + msg, flush=True)
    sys.exit(1)


def read_glb_json(path):
    with open(path, "rb") as f:
        head = f.read(20)
        if len(head) < 20 or head[:4] != b"glTF":
            fail("not a binary glTF file: " + path)
        (json_len,) = struct.unpack("<I", head[12:16])
        return json.loads(f.read(json_len).decode("utf-8"))


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def lin3(rgb):
    return tuple(srgb_to_linear(float(c)) for c in rgb[:3])


def aim(obj, pos, target):
    obj.location = Vector(pos)
    d = Vector(target) - Vector(pos)
    if d.length < 1e-9:
        d = Vector((0.0, 0.0, -1.0))
    obj.rotation_mode = "QUATERNION"
    up = "Y" if abs(d.normalized().z) < 0.999 else "X"
    obj.rotation_quaternion = d.to_track_quat("-Z", up)


def first_ok(setter, candidates):
    for c in candidates:
        try:
            setter(c)
            return c
        except Exception:
            continue
    return None


def scene_bounds(objs):
    lo = Vector((math.inf,) * 3)
    hi = Vector((-math.inf,) * 3)
    for o in objs:
        if o.type != "MESH":
            continue
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    if lo.x == math.inf:
        return Vector((-1, -1, -1)), Vector((1, 1, 1))
    return lo, hi


def setup_gpu(scene):
    if os.environ.get("FORMA_RENDER_DEVICE", "").lower() == "cpu":
        return "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except Exception:
        return "CPU"
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except Exception:
            continue
        devs = [d for d in prefs.devices if d.type == kind]
        if devs:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return kind
    return "CPU"


# Glass thinner than this (smallest object dimension, metres) is rendered as an architectural
# thin pane; thicker glass keeps real refraction.
THIN_GLASS_MAX_M = 0.03
# Clear glass only: rougher (frosted) glass keeps the principled BSDF for its blur.
THIN_GLASS_MAX_ROUGHNESS = 0.1


def material_min_thickness():
    """Largest 'smallest dimension' among mesh objects using each material (a material counts
    as thin only if every object using it is thin)."""
    out = {}
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        d = min(o.dimensions) if o.dimensions else 0.0
        for slot in o.material_slots:
            if slot.material is not None:
                m = slot.material.name
                out[m] = max(out.get(m, 0.0), d)
    return out


def thin_glass_pane(mat, bsdf, out):
    """Thin architectural glass (each face of a pane): Fresnel-weighted mirror reflection +
    straight transparent transmission tinted by sqrt(colour), so a two-faced pane transmits
    colour x (1-F)^2 (~0.86-0.90 for clear float glass), exactly like Lucerna's thin glass.
    Transparent transmission is not a bounce, so views through windows are neither refracted
    nor clamped by sample_clamp_indirect (with principled glass, exteriors seen through glass
    came out ~2x too dark, flattened at the clamp value)."""
    nt = mat.node_tree
    base = bsdf.inputs["Base Color"].default_value
    tint = tuple(max(0.0, float(c)) ** 0.5 for c in base[:3])
    rough = float(bsdf.inputs["Roughness"].default_value)
    ior = float(bsdf.inputs["IOR"].default_value) if bsdf.inputs.get("IOR") else 1.5
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (tint[0], tint[1], tint[2], 1.0)
    gl = nt.nodes.new("ShaderNodeBsdfGlossy")
    first_ok(lambda v: setattr(gl, "distribution", v), ("GGX", "MULTI_GGX"))
    gl.inputs["Roughness"].default_value = rough
    # Symmetric Schlick Fresnel F0 + (1-F0)(1-|cos|)^5 on both faces. (The Fresnel node uses
    # 1/IOR on back faces, i.e. total internal reflection above ~41 deg on the second face of a
    # non-refracting pane, which would wrongly block low sun.) Layer Weight "Facing" at blend
    # 0.5 is exactly 1 - |N.I|.
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    p5 = nt.nodes.new("ShaderNodeMath")
    p5.operation = "POWER"
    p5.inputs[1].default_value = 5.0
    fr = nt.nodes.new("ShaderNodeMath")
    fr.operation = "MULTIPLY_ADD"
    fr.inputs[1].default_value = 1.0 - f0
    fr.inputs[2].default_value = f0
    nt.links.new(lw.outputs["Facing"], p5.inputs[0])
    nt.links.new(p5.outputs[0], fr.inputs[0])
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fr.outputs[0], mix.inputs["Fac"])
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(gl.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def thin_glass_light_paths():
    """Glass handling for interiors.

    Thin clear panes (windows, table tops, shelves) become architectural thin glass
    (`thin_glass_pane`). Other transmissive materials (solid glass objects, frosted glass) keep
    their principled BSDF for camera rays but let shadow and diffuse rays straight through,
    so daylight reaches interiors behind them without (noisy) caustics."""
    n = 0
    thickness = material_min_thickness()
    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.node_tree is None:
            continue
        nt = mat.node_tree
        bsdf = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
        out = next((x for x in nt.nodes if x.type == "OUTPUT_MATERIAL"), None)
        if bsdf is None or out is None:
            continue
        tw = bsdf.inputs.get("Transmission Weight") or bsdf.inputs.get("Transmission")
        if tw is None or tw.is_linked or tw.default_value < 0.5:
            continue
        rough = bsdf.inputs.get("Roughness")
        clear = rough is not None and not rough.is_linked and rough.default_value <= THIN_GLASS_MAX_ROUGHNESS
        if clear and 0.0 < thickness.get(mat.name, 1.0) <= THIN_GLASS_MAX_M:
            thin_glass_pane(mat, bsdf, out)
            n += 1
            continue
        lp = nt.nodes.new("ShaderNodeLightPath")
        mx = nt.nodes.new("ShaderNodeMath")
        mx.operation = "MAXIMUM"
        nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs[0])
        nt.links.new(lp.outputs["Is Diffuse Ray"], mx.inputs[1])
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(mx.outputs[0], mix.inputs["Fac"])
        nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
        nt.links.new(tr.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        n += 1
    return n


def build_world(scene, env):
    world = bpy.data.worlds.new("forma_world")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    if env is None:
        bg.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        bg.inputs["Strength"].default_value = 1.0
        return "studio"
    kind = env.get("kind")
    bg.inputs["Strength"].default_value = float(env.get("strength", 1.0))
    if kind == "color":
        c = lin3(env.get("color", [0.8, 0.8, 0.8]))
        bg.inputs["Color"].default_value = (c[0], c[1], c[2], 1.0)
        return "color"
    if kind == "hdri":
        path = os.path.abspath(env.get("path", ""))
        if not os.path.isfile(path):
            fail("env hdri file not found: " + path)
        tex = nt.nodes.new("ShaderNodeTexEnvironment")
        tex.image = bpy.data.images.load(path)
        mapping = nt.nodes.new("ShaderNodeMapping")
        coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping.inputs["Rotation"].default_value[2] = math.radians(float(env.get("rotation_deg", 0.0)))
        nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bg.inputs["Color"])
        return "hdri"
    # Physical sky.
    sky = nt.nodes.new("ShaderNodeTexSky")
    first_ok(lambda t: setattr(sky, "sky_type", t), ("MULTIPLE_SCATTERING", "NISHITA", "HOSEK_WILKIE"))
    try:
        sky.sun_disc = bool(env.get("sun_disc", True))
        sky.sun_elevation = math.radians(float(env.get("sun_elevation", 35.0)))
        # Blender's sun_rotation runs clockwise from +Y (0 = north, 90 = east); Forma's azimuth
        # runs counter-clockwise from +X, so rotation = 90° - azimuth (verified by shadow probe).
        sky.sun_rotation = math.radians(90.0 - float(env.get("sun_azimuth", 135.0)))
    except Exception:
        pass
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    return "sky"


def build_camera(name, c):
    data = bpy.data.cameras.new(name)
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.lens = float(c.get("lens_mm", 24.0))
    shift = c.get("shift", [0.0, 0.0])
    data.shift_x = float(shift[0])
    data.shift_y = float(shift[1])
    data.clip_start = 0.01
    data.clip_end = 2000.0
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    aim(obj, c["pos"], c["target"])
    return obj


def build_light(name, l):
    kind = l["kind"]
    btype = {"point": "POINT", "spot": "SPOT", "sun": "SUN", "area": "AREA"}[kind]
    data = bpy.data.lights.new(name, btype)
    data.color = lin3(l.get("color", [1, 1, 1]))
    data.energy = float(l.get("power", 100.0))
    if kind in ("point", "spot"):
        data.shadow_soft_size = float(l.get("radius", 0.05))
    if kind == "spot":
        data.spot_size = math.radians(float(l.get("angle_deg", 45.0)))
        data.spot_blend = float(l.get("blend", 0.15))
    if kind == "sun":
        data.angle = math.radians(float(l.get("angle_deg", 0.53)))
    if kind == "area":
        size = l.get("size", [1.0, 1.0])
        data.shape = "RECTANGLE"
        data.size = float(size[0])
        data.size_y = float(size[1])
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    aim(obj, l["pos"], l["target"])
    return obj


def auto_camera(scene):
    lo, hi = scene_bounds(scene.objects)
    center = (lo + hi) * 0.5
    radius = max((hi - lo).length * 0.5, 1e-3)
    d = Vector((1.0, -1.25, 0.8)).normalized()
    hfov = math.radians(40.0)
    dist = radius / math.sin(hfov * 0.5) * 1.05
    return build_camera("forma_auto_camera", {
        "pos": list(center + d * dist), "target": list(center),
        "lens_mm": 18.0 / math.tan(hfov * 0.5), "shift": [0.0, 0.0],
    })


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        fail("usage: blender -b -P forma_photo.py -- scene.glb out.png")
    glb, out = argv[0], argv[1]
    t0 = time.time()
    gltf = read_glb_json(glb)
    st = (gltf.get("extras") or {}).get("forma_staging") or {}
    rs = st.get("render") or {}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=glb)

    # Drop glTF cameras/lights/placeholders: staging rebuilds them with exact Blender parameters.
    staged = set((st.get("cameras") or {}).keys()) | set((st.get("lights") or {}).keys())
    for o in list(scene.objects):
        if o.type in ("CAMERA", "LIGHT") or (o.type == "EMPTY" and o.name in staged and not o.children):
            bpy.data.objects.remove(o, do_unlink=True)

    glass = thin_glass_light_paths()
    cams = {n: build_camera(n, c) for n, c in (st.get("cameras") or {}).items()}
    for n, l in (st.get("lights") or {}).items():
        build_light(n, l)
    env = st.get("environment")
    if env is None and not st.get("lights"):
        world_kind = build_world(scene, None)
    else:
        world_kind = build_world(scene, env) if env is not None else None
        if world_kind is None:
            # Lights only: dim neutral ambient so shadows are not pitch black.
            build_world(scene, {"kind": "color", "color": [0.05, 0.05, 0.05], "strength": 1.0})
            world_kind = "ambient"

    want = rs.get("camera") or st.get("active_camera")
    if want and want in cams:
        scene.camera = cams[want]
    elif want:
        fail("render camera '%s' is not defined (cameras: %s)" % (want, ", ".join(sorted(cams)) or "none"))
    elif cams:
        scene.camera = list(cams.values())[-1]
    else:
        scene.camera = auto_camera(scene)

    engine = str(rs.get("engine", "cycles")).lower()
    if engine == "lucerna":
        fail('render(engine="lucerna") is the built-in Rust path tracer (native forma built with '
             '`--features lucerna`); use engine="cycles" or "eevee" for the Blender bridge')
    device = "CPU"
    if engine == "eevee":
        scene.render.engine = "BLENDER_EEVEE"
        first_ok(lambda v: setattr(scene.eevee, "taa_render_samples", v), (int(rs.get("samples", 64)),))
        first_ok(lambda v: setattr(scene.eevee, "use_raytracing", v), (True,))
    else:
        scene.render.engine = "CYCLES"
        cy = scene.cycles
        device = setup_gpu(scene)
        cy.samples = int(rs.get("samples", 128))
        cy.use_adaptive_sampling = True
        cy.max_bounces = int(rs.get("bounces", 8))
        # Full interior GI. Measured on examples/photoreal (Cycles vs itself): capping diffuse
        # bounces at 6 and disabling reflective caustics removed 12-18 % of the indirect light
        # in a daylit room (sun reflected off lacquered floors, stone and mirrors onto walls and
        # ceiling) for a ~20 % speed gain and no visible noise change after OIDN. Refractive
        # caustics stay off: windows are thin panes (see thin_glass_pane) and need none.
        cy.diffuse_bounces = cy.max_bounces
        cy.glossy_bounces = cy.max_bounces
        cy.transmission_bounces = max(cy.max_bounces, 8)
        cy.transparent_max_bounces = 16
        # Scene-linear clamp. Forma lights are physical (a sunlit floor is ~35 W/sr/m2), so the
        # usual 10 removed 13-16 % of a daylit room's bounce light; 100 is bias-free there and
        # still catches sun-disc fireflies. FORMA_CLAMP_INDIRECT overrides (0 = off).
        cy.sample_clamp_indirect = float(os.environ.get("FORMA_CLAMP_INDIRECT", "100"))
        cy.caustics_reflective = True
        cy.caustics_refractive = False
        cy.use_denoising = bool(rs.get("denoise", True))
        if cy.use_denoising:
            first_ok(lambda v: setattr(cy, "denoiser", v), ("OPENIMAGEDENOISE", "OPTIX"))

    scene.render.resolution_x = int(rs.get("width", 1280))
    scene.render.resolution_y = int(rs.get("height", 720))
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False

    vs = scene.view_settings
    first_ok(lambda v: setattr(vs, "view_transform", v), ("AgX", "Filmic", "Standard"))
    look = str(rs.get("look", "medium_high_contrast")).strip().lower()
    if look not in ("", "none"):
        pretty = " ".join(w.capitalize() for w in look.split("_"))
        first_ok(lambda v: setattr(vs, "look", v), ("AgX - " + pretty, pretty, "Filmic - " + pretty))
    vs.exposure = float(rs.get("exposure", 0.0))

    ext = os.path.splitext(out)[1].lower()
    img = scene.render.image_settings
    if ext in (".jpg", ".jpeg"):
        img.file_format = "JPEG"
        img.color_mode = "RGB"
        img.quality = 92
    elif ext == ".exr":
        img.file_format = "OPEN_EXR"
        img.color_mode = "RGB"
    else:
        img.file_format = "PNG"
        img.color_mode = "RGB"
        img.color_depth = "8"
        img.compression = 15
    scene.render.filepath = out

    bpy.ops.render.render(write_still=True)
    print("FORMA_OK: %s %dx%d spp=%s device=%s world=%s camera=%s glass=%d [%.1fs]" % (
        engine, scene.render.resolution_x, scene.render.resolution_y,
        rs.get("samples", 128), device, world_kind, scene.camera.name, glass, time.time() - t0), flush=True)


try:
    main()
except SystemExit:
    raise
except Exception:
    fail(traceback.format_exc().strip().splitlines()[-1])
