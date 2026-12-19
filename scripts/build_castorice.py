"""Master assembly script for Castorice Chibi 3D Printable Figure."""

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import bpy
from mathutils import Vector
from mesh_utils import (
    get_or_create_collection,
    make_quad_sphere,
    make_uv_sphere,
    reset_scene_mm,
)
from parts_base import build_display_base
from parts_body import HEAD_CENTER, build_body_blockout
from render_utils import DEFAULT_FULL_VIEWS, render_views


def build_stage2_placeholders(root_col):
    """Temporary head & companion volume placeholders for Stage 2 proportion check."""
    col = get_or_create_collection("99_Blockout_Placeholders", root_col)
    # Sculpted chibi head blockout
    head = make_quad_sphere(
        "Placeholder_Head",
        location=HEAD_CENTER,
        radii=(22.0, 20.5, 21.5),
        cuts=4,
        collection=col,
        color_key="skin",
    )
    # Companion creature rough volume check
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
    return [head, comp_body, comp_head]


def main():
    reset_scene_mm()
    root_col = get_or_create_collection("Castorice_Figure")

    build_display_base(root_col)
    build_body_blockout(root_col)
    build_stage2_placeholders(root_col)

    out_dir = os.path.join(ROOT_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    blend_path = os.path.join(out_dir, "castorice_stage2_blockout.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

    render_dir = os.path.join(out_dir, "renders", "stage2_blockout")
    views = {
        "01_front": DEFAULT_FULL_VIEWS["01_front"],
        "02_three_quarter_left": DEFAULT_FULL_VIEWS["02_three_quarter_left"],
        "03_three_quarter_right": DEFAULT_FULL_VIEWS["03_three_quarter_right"],
        "04_back": DEFAULT_FULL_VIEWS["04_back"],
    }
    rendered = render_views(render_dir, views, resolution=(768, 768), samples=24)
    print("Stage 2 build complete:", blend_path)
    print("Rendered:", rendered)


if __name__ == "__main__":
    main()
