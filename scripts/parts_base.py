"""Display pedestal & cushioned cloud seat builder (FDM flat-bottom base)."""

import math
import bmesh
import bpy
from mathutils import Matrix, Vector
from mesh_utils import (
    add_bevel,
    add_subsurf,
    apply_modifiers,
    create_mesh_object,
    get_or_create_collection,
    make_quad_sphere,
    make_uv_sphere,
)


def _make_chamfered_cloud_plinth(name, center_x, center_y, rx, ry, height,
                                 n_lobes=14, lobe_amp=4.2, chamfer=0.9,
                                 collection=None, color_key="base_cloud"):
    """Build a scalloped cloud-contour pedestal with flat Z=0 bottom and anti-elephant-foot chamfer."""
    bm = bmesh.new()
    segs = n_lobes * 6

    def radius_at(theta):
        # Smooth scalloped cloud lobes around an oval
        ex = math.cos(theta)
        ey = math.sin(theta)
        base_r = (rx * ry) / math.hypot(ry * ex, rx * ey)
        scallop = lobe_amp * abs(math.sin(0.5 * n_lobes * theta)) ** 0.78
        return base_r + scallop

    # Z profile rings: Z=0 (chamfered in), Z=chamfer (full), Z=height-1.4 (full), Z=height (top inset)
    profile = [
        (0.0, -chamfer, 0.0),
        (chamfer, 0.0, 0.0),
        (height - 1.5, 0.0, 0.0),
        (height - 0.5, -0.7, 0.0),
        (height, -1.8, 0.0),
    ]

    rings = []
    for z_val, r_off, _ in profile:
        ring = []
        for i in range(segs):
            th = 2.0 * math.pi * i / segs
            r = radius_at(th) + r_off
            x = center_x + r * math.cos(th)
            y = center_y + r * math.sin(th)
            ring.append(bm.verts.new((x, y, z_val)))
        rings.append(ring)

    # Bottom and top center fan vertices
    v_bot = bm.verts.new((center_x, center_y, 0.0))
    v_top = bm.verts.new((center_x, center_y, height))

    # Bottom cap (normals pointing -Z)
    r_b = rings[0]
    for i in range(segs):
        inext = (i + 1) % segs
        bm.faces.new((v_bot, r_b[inext], r_b[i]))

    # Side walls
    for k in range(len(rings) - 1):
        ra = rings[k]
        rb = rings[k + 1]
        for i in range(segs):
            inext = (i + 1) % segs
            bm.faces.new((ra[i], ra[inext], rb[inext], rb[i]))

    # Top cap (normals pointing +Z)
    r_t = rings[-1]
    for i in range(segs):
        inext = (i + 1) % segs
        bm.faces.new((v_top, r_t[i], r_t[inext]))

    obj = create_mesh_object(name, bm, collection, color_key)
    return obj


def _make_cloud_puff_cluster(name, lobes, collection=None, color_key="base_cloud"):
    """Create a sculpted cluster of soft overlapping cloud puffs flattened cleanly inside base."""
    bm = bmesh.new()
    for cx, cy, cz, rx, ry, rz in lobes:
        res = bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=1.0)
        for v in res["verts"]:
            # Flatten bottom half softly so it integrates into deck cleanly
            z_local = v.co.z
            if z_local < -0.2:
                z_local = -0.2 + (z_local + 0.2) * 0.45
            v.co = Vector((cx + v.co.x * rx, cy + v.co.y * ry, cz + z_local * rz))
    obj = create_mesh_object(name, bm, collection, color_key)
    return obj


def build_display_base(root_col=None):
    """Build the unified cloud display base, raised Castorice seat cushion, and creature puff."""
    col = get_or_create_collection("01_Display_Base", root_col)
    objs = []

    # Main scalloped pedestal: Z = 0.0 to 8.5 mm
    plinth = _make_chamfered_cloud_plinth(
        "Base_Cloud_Plinth",
        center_x=-1.5,
        center_y=1.5,
        rx=45.0,
        ry=30.0,
        height=8.5,
        n_lobes=14,
        lobe_amp=3.6,
        chamfer=0.85,
        collection=col,
        color_key="base_cloud",
    )
    objs.append(plinth)

    # Subtle recessed/stepped inner trim ring on top of deck for crisp 3D print styling
    inner_trim = _make_chamfered_cloud_plinth(
        "Base_Inner_Trim",
        center_x=-1.5,
        center_y=1.5,
        rx=40.5,
        ry=26.0,
        height=9.4,
        n_lobes=14,
        lobe_amp=2.6,
        chamfer=0.4,
        collection=col,
        color_key="base_trim",
    )
    # Keep bottom embedded inside plinth at Z=5.0 so there is zero seam gap
    for v in inner_trim.data.vertices:
        if v.co.z < 5.0:
            v.co.z = 5.0
    objs.append(inner_trim)

    # Castorice cushioned seat mound (supports seated coat hem, hips & thighs cleanly without overhangs)
    seat_lobes = [
        # Main seat pillow under hips/coat
        (10.0, 6.0, 12.8, 16.5, 13.5, 8.8),
        # Left & right supporting cloud puffs under flared coat hem
        (-2.5, 4.5, 11.2, 9.5, 9.5, 5.8),
        (22.5, 5.0, 11.2, 9.5, 9.5, 5.8),
        # Front stepped cloud cushion supporting knees/calves/socks (stays below Z=12.5 so shoes sit on top!)
        (12.8, -8.5, 8.5, 11.5, 10.0, 3.6),
        (5.5, -8.0, 8.4, 8.0, 8.5, 3.4),
        # Back support puff where twin tails drape down
        (10.0, 15.0, 11.2, 14.0, 9.5, 6.4),
    ]
    seat = _make_cloud_puff_cluster("Base_Castorice_CloudSeat", seat_lobes, col, "base_cloud")
    objs.append(seat)

    # Creature cloud mound on viewer's left (-X)
    creature_lobes = [
        (-26.5, -5.5, 10.5, 14.0, 12.5, 6.0),
        (-33.5, -3.5, 9.6, 8.5, 8.5, 4.6),
        (-19.0, -8.5, 9.4, 8.2, 8.2, 4.5),
    ]
    c_mound = _make_cloud_puff_cluster("Base_Creature_CloudMound", creature_lobes, col, "base_cloud")
    objs.append(c_mound)

    # Decorative small star/cloud border accents along front rim (gives charming figure base silhouette)
    rim_puffs = [
        (-40.0, -10.0, 8.5, 5.5, 5.0, 3.2),
        (-10.0, -24.0, 8.4, 6.0, 4.8, 3.0),
        (26.0, -20.5, 8.4, 6.2, 4.8, 3.0),
        (38.0, 6.0, 8.5, 5.8, 5.2, 3.2),
    ]
    rim_obj = _make_cloud_puff_cluster("Base_Rim_Puffs", rim_puffs, col, "base_cloud")
    objs.append(rim_obj)

    return objs
