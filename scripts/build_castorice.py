"""Master assembly script for Castorice Chibi 3D Printable Figure."""

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import bpy
from mesh_utils import get_or_create_collection, reset_scene_mm
from parts_base import build_display_base
from parts_body import build_body_blockout
from parts_companion import build_companion_creature
from parts_head_hair import build_head_and_hair
from render_utils import DEFAULT_FULL_VIEWS, render_views


def build_colored_assembly():
    """Build the full colored multi-object figurine assembly in millimeters."""
    reset_scene_mm()
    root_col = get_or_create_collection("Castorice_Figure")

    build_display_base(root_col)
    build_body_blockout(root_col)
    build_head_and_hair(root_col)
    build_companion_creature(root_col)
    return root_col


def main():
    build_colored_assembly()

    out_dir = os.path.join(ROOT_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    blend_path = os.path.join(out_dir, "castorice_stage5_full_colored.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

    render_dir = os.path.join(out_dir, "renders", "stage5_full")
    rendered = render_views(render_dir, DEFAULT_FULL_VIEWS, resolution=(900, 900), samples=32)
    print("Stage 5 build complete:", blend_path)
    print("Rendered:", rendered)


if __name__ == "__main__":
    main()
