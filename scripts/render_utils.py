"""Multi-angle EEVEE preview rendering utility for visual inspection."""

import math
import os
import bpy
from mathutils import Vector


def setup_studio_lighting(scene):
    """Set up clean 3-point soft lighting + bright neutral backdrop for figure inspection."""
    world = bpy.data.worlds.get("StudioWorld") or bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs[0].default_value = (0.28, 0.27, 0.33, 1.0)
        bg.inputs[1].default_value = 0.42

    light_col = bpy.data.collections.get("Studio_Lights")
    if light_col is None:
        light_col = bpy.data.collections.new("Studio_Lights")
        scene.collection.children.link(light_col)

    def add_area_light(name, loc, target, energy, size, color=(1, 1, 1)):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(loc)
        direction = Vector(target) - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        light_col.objects.link(lobj)
        return lobj

    target = (-2.0, 0.0, 52.0)
    # Key front-left warm-neutral
    add_area_light("KeyLight", (-140.0, -210.0, 175.0), target, energy=360000.0, size=120.0, color=(1.0, 0.98, 0.96))
    # Fill front-right cool-soft
    add_area_light("FillLight", (165.0, -170.0, 110.0), target, energy=140000.0, size=160.0, color=(0.90, 0.94, 1.0))
    # Rim back light to pop silhouette & hair strands
    add_area_light("RimLight", (30.0, 190.0, 165.0), target, energy=260000.0, size=120.0, color=(0.96, 0.92, 1.0))


def render_views(output_dir, views, resolution=(900, 900), samples=32):
    """Render a dictionary of camera viewpoints to PNG files and return paths."""
    os.makedirs(output_dir, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = samples
    scene.render.resolution_x = resolution[0]
    scene.render.resolution_y = resolution[1]
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Base Contrast"

    setup_studio_lighting(scene)

    cam_data = bpy.data.cameras.get("PreviewCam") or bpy.data.cameras.new("PreviewCam")
    cam_data.clip_start = 1.0
    cam_data.clip_end = 5000.0
    cam_obj = bpy.data.objects.get("PreviewCam")
    if cam_obj is None:
        cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
        scene.collection.children["Studio_Lights"].objects.link(cam_obj)
    scene.camera = cam_obj

    rendered = []
    for tag, cfg in views.items():
        cam_data.lens = cfg.get("lens", 65.0)
        cam_obj.location = Vector(cfg["loc"])
        target = Vector(cfg["target"])
        direction = target - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        filepath = os.path.join(output_dir, f"{tag}.png")
        scene.render.filepath = filepath
        bpy.ops.render.render(write_still=True)
        rendered.append(filepath)
    return rendered


DEFAULT_FULL_VIEWS = {
    "01_front": {"loc": (-2.0, -250.0, 62.0), "target": (-2.0, 0.0, 52.0), "lens": 65.0},
    "02_three_quarter_left": {"loc": (-165.0, -190.0, 82.0), "target": (-2.0, 0.0, 52.0), "lens": 65.0},
    "03_three_quarter_right": {"loc": (165.0, -190.0, 82.0), "target": (-2.0, 0.0, 52.0), "lens": 65.0},
    "04_back": {"loc": (-2.0, 250.0, 72.0), "target": (-2.0, 0.0, 52.0), "lens": 65.0},
    "05_closeup_face": {"loc": (8.0, -125.0, 74.0), "target": (8.0, -10.0, 72.0), "lens": 85.0},
    "06_closeup_creature": {"loc": (-32.0, -120.0, 40.0), "target": (-26.0, -8.0, 32.0), "lens": 85.0},
    "07_closeup_outfit": {"loc": (2.0, -120.0, 38.0), "target": (6.0, -4.0, 30.0), "lens": 85.0},
}
