"""Master assembly script for Castorice Chibi 3D Printable Figure."""

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import bpy
from mesh_utils import get_or_create_collection, make_uv_sphere, reset_scene_mm
from parts_base import build_display_base
from parts_body import build_body_blockout
from parts_head_hair import build_head_and_hair
from render_utils import DEFAULT_FULL_VIEWS, render_views


def build_companion_placeholder(root_col):
    """Temporary companion volume placeholder until Step 5."""
    col = get_or_create_collection("99_Blockout_Placeholders", root_col)
    comp_body = make_uv_sphere(
        "Placeholder_Companion_Body",
        location=(-25.5, -5.5, 24.5),
        radii=(10.5, 9.5, 9.8),
        collection=col,
        color_key="creature_lavender",
    )
    comp_head = make_uv_sphere(
        "Placeholder_Companion_Head",
        location=(-25.5, -6.5, 41.5),
        radii=(11.8, 10.8, 10.4),
        collection=col,
        color_key="creature_lavender",
    )
    return [comp_body, comp_head]


def main():
    reset_scene_mm()
    root_col = get_or_create_collection("Castorice_Figure")

    build_display_base(root_col)
    build_body_blockout(root_col)
    build_head_and_hair(root_col)
    build_companion_placeholder(root_col)

    out_dir = os.path.join(ROOT_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    blend_path = os.path.join(out_dir, "castorice_stage3_head_hair.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

    render_dir = os.path.join(out_dir, "renders", "stage3_head_hair")
    views = {
        "01_front": DEFAULT_FULL_VIEWS["01_front"],
        "02_three_quarter_left": DEFAULT_FULL_VIEWS["02_three_quarter_left"],
        "03_three_quarter_right": DEFAULT_FULL_VIEWS["03_three_quarter_right"],
        "04_back": DEFAULT_FULL_VIEWS["04_back"],
        "05_closeup_face": DEFAULT_FULL_VIEWS["05_closeup_face"],
    }
    rendered = render_views(render_dir, views, resolution=(800, 800), samples=28)
    print("Stage 3 build complete:", blend_path)
    print("Rendered:", rendered)


if __name__ == "__main__":
    main()
