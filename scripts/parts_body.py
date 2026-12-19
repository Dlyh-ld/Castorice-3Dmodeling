"""Castorice seated chibi body, detailed trench coat, sweater, scarf, skirt, deer buckle, bag, and hands."""

import math
import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mesh_utils import (
    add_subsurf,
    create_mesh_object,
    get_or_create_collection,
    make_bow,
    make_capsule,
    make_sculpted_strand,
    make_uv_sphere,
)


# Central anchor coordinates (in mm) matching Image 1 seated composition
BODY_CENTER_X = 10.0
BODY_CENTER_Y = 3.5
HEAD_CENTER = Vector((10.0, -1.5, 75.5))


def _make_lathe_profile(name, profile_rz, segments=32, location=(0, 0, 0),
                        tilt_deg=(0, 0, 0), scale_xy=(1.0, 1.0),
                        collection=None, color_key="coat_beige",
                        front_opening_rad=0.0, pleat_amp=0.0, pleat_count=10):
    """
    Create a closed solid revolved garment shell (skirt, sweater, open trench coat).
    Supports optional front opening gap and sculpted vertical skirt pleats.
    """
    bm = bmesh.new()
    is_open = callable(front_opening_rad) or front_opening_rad > 0.0
    n_rows = len(profile_rz)

    if not is_open:
        rings = []
        for row_idx, (r_outer, _r_inner, z) in enumerate(profile_rz):
            t_h = row_idx / max(1, n_rows - 1)
            ring = []
            for i in range(segments):
                th = 2.0 * math.pi * i / segments
                # Pleats fade smoothly toward top waistband
                pleat = pleat_amp * (1.0 - t_h * 0.75) * (0.5 + 0.5 * math.cos(pleat_count * th))
                r_use = r_outer + pleat
                x = r_use * scale_xy[0] * math.cos(th)
                y = r_use * scale_xy[1] * math.sin(th)
                ring.append(bm.verts.new((x, y, z)))
            rings.append(ring)

        v_bot = bm.verts.new((0.0, 0.0, profile_rz[0][2]))
        v_top = bm.verts.new((0.0, 0.0, profile_rz[-1][2]))

        for i in range(segments):
            inext = (i + 1) % segments
            bm.faces.new((v_bot, rings[0][inext], rings[0][i]))
        for k in range(len(rings) - 1):
            ra, rb = rings[k], rings[k + 1]
            for i in range(segments):
                inext = (i + 1) % segments
                bm.faces.new((ra[i], ra[inext], rb[inext], rb[i]))
        for i in range(segments):
            inext = (i + 1) % segments
            bm.faces.new((v_top, rings[-1][i], rings[-1][inext]))
    else:
        open_fn = front_opening_rad
        outer_grid = []
        inner_grid = []
        for row_idx, (r_out, r_in, z) in enumerate(profile_rz):
            t_h = row_idx / max(1, n_rows - 1)
            half_gap = open_fn(t_h) if callable(open_fn) else open_fn
            th_start = -math.pi / 2.0 + half_gap
            th_end = 1.5 * math.pi - half_gap
            row_o, row_i = [], []
            for j in range(segments + 1):
                u = j / segments
                th = th_start + (th_end - th_start) * u
                ripple = 1.0 + 0.04 * (1.0 - t_h) * math.cos(5.0 * th)
                xo = r_out * ripple * scale_xy[0] * math.cos(th)
                yo = r_out * ripple * scale_xy[1] * math.sin(th)
                xi = r_in * ripple * scale_xy[0] * math.cos(th)
                yi = r_in * ripple * scale_xy[1] * math.sin(th)
                row_o.append(bm.verts.new((xo, yo, z)))
                row_i.append(bm.verts.new((xi, yi, z)))
            outer_grid.append(row_o)
            inner_grid.append(row_i)

        for r in range(n_rows - 1):
            for c in range(segments):
                bm.faces.new((
                    outer_grid[r][c], outer_grid[r][c + 1],
                    outer_grid[r + 1][c + 1], outer_grid[r + 1][c]
                ))
                bm.faces.new((
                    inner_grid[r][c + 1], inner_grid[r][c],
                    inner_grid[r + 1][c], inner_grid[r + 1][c + 1]
                ))

        for c in range(segments):
            bm.faces.new((
                inner_grid[0][c], inner_grid[0][c + 1],
                outer_grid[0][c + 1], outer_grid[0][c]
            ))
            bm.faces.new((
                outer_grid[-1][c], outer_grid[-1][c + 1],
                inner_grid[-1][c + 1], inner_grid[-1][c]
            ))

        for r in range(n_rows - 1):
            bm.faces.new((
                inner_grid[r][0], outer_grid[r][0],
                outer_grid[r + 1][0], inner_grid[r + 1][0]
            ))
            bm.faces.new((
                outer_grid[r][-1], inner_grid[r][-1],
                inner_grid[r + 1][-1], outer_grid[r + 1][-1]
            ))

    rot = Euler([math.radians(a) for a in tilt_deg], "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=Matrix.Translation(location) @ rot, verts=bm.verts)
    return create_mesh_object(name, bm, collection, color_key)


def _build_deer_buckle_and_pins(cx, cy, collection):
    """Build gold deer-head belt buckle, skirt chain, and lower coat deer pins."""
    objs = []

    # 1. Waist belt band wrapping snugly around top of skirt
    belt_pts = []
    belt_rads = []
    for i in range(17):
        th = -math.pi * 0.85 + 1.7 * math.pi * i / 16.0 - math.pi / 2.0
        bx = cx + 0.5 + 8.7 * math.cos(th)
        by = cy - 0.5 + 7.6 * math.sin(th)
        bz = 32.8 + 0.4 * math.sin(th)
        belt_pts.append((bx, by, bz))
        belt_rads.append(1.25)
    belt = make_sculpted_strand(
        "Castorice_WaistBelt",
        belt_pts,
        belt_rads,
        aspect=(0.75, 1.15),
        resolution_u=12,
        collection=collection,
        color_key="eye_dark",
        min_radius_fdm=1.1,
    )
    objs.append(belt)

    # 2. Ornate Gold Deer-Head & Antlers Belt Buckle (center front waist)
    bm = bmesh.new()
    # Rectangular buckle frame base
    res_f = bmesh.ops.create_cube(bm, size=1.0)
    for v in res_f["verts"]:
        v.co = Vector((v.co.x * 4.4, v.co.y * 1.4, v.co.z * 3.0))
    # Small central deer head shield
    res_h = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=10, radius=1.0)
    for v in res_h["verts"]:
        v.co = Vector((v.co.x * 1.25, -0.6 + v.co.y * 0.9, -0.2 + v.co.z * 1.45))
    # Left & right branching antler tines
    for sgn in (-1.0, 1.0):
        res_a = bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=8, radius=1.0)
        for v in res_a["verts"]:
            v.co = Vector((sgn * 1.45 + v.co.x * 0.95, -0.65 + v.co.y * 0.7, 1.45 + v.co.z * 1.15))

    bmesh.ops.transform(
        bm,
        matrix=Matrix.Translation((cx + 0.6, cy - 8.2, 32.6)) @ Euler((math.radians(-8.0), 0.0, math.radians(10.0)), "XYZ").to_matrix().to_4x4(),
        verts=bm.verts,
    )
    buckle = create_mesh_object("Castorice_BeltBuckle_Deer", bm, collection, "gold")
    objs.append(buckle)

    # Delicate hanging silver/gold skirt chain loop below buckle (matching Image 1)
    chain = make_sculpted_strand(
        "Castorice_Skirt_Chain",
        [
            (cx + 1.2, cy - 8.4, 31.8),
            (cx + 4.8, cy - 8.0, 29.2),
            (cx + 8.5, cy - 5.2, 29.6),
        ],
        radii=[0.85, 0.85, 0.85],
        aspect=(1.0, 0.9),
        resolution_u=10,
        collection=collection,
        color_key="ribbon_white",
        min_radius_fdm=0.85,
    )
    objs.append(chain)

    # 3. Two cute brown/gold deer pins near lower-left coat hem (Image 1 detail!)
    for idx, (px, py, pz) in enumerate(((cx - 13.8, cy - 7.8, 22.8), (cx - 15.2, cy - 7.5, 18.8))):
        pin = make_uv_sphere(
            f"Castorice_CoatPin_{idx}",
            location=(px, py, pz),
            radii=(1.3, 0.9, 1.5),
            segments=14,
            rings=10,
            collection=collection,
            color_key="gold",
        )
        objs.append(pin)

    return objs


def _build_crossbody_bag(cx, cy, collection):
    """Build royal-blue crossbody bag with blue gem, gold clasp, bow, and shoulder strap."""
    objs = []

    # 1. Crossbody bag pouch nestled snugly against right coat flap (viewer's left)
    bag_center = Vector((cx - 16.5, cy - 7.2, 25.2))
    bag_rot = Euler((math.radians(-6.0), math.radians(16.0), math.radians(-32.0)), "XYZ").to_matrix().to_4x4()

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=3, use_grid_fill=True)
    for v in bm.verts:
        # Soft pillowed square pouch (~8.8 x 5.0 x 9.2 mm)
        n = v.co.copy()
        v.co = Vector((n.x * 4.4, n.y * 2.5, n.z * 4.6))
        # Slightly round corners using normalized coordinates
        v.co *= 1.0 - 0.14 * (n.x * n.x * n.z * n.z)
    bmesh.ops.transform(bm, matrix=Matrix.Translation(bag_center) @ bag_rot, verts=bm.verts)
    bag_body = create_mesh_object("Castorice_Bag_Body", bm, collection, "bag_royal")
    objs.append(bag_body)

    # Top flap & gold buckle trim on bag
    bm_flap = bmesh.new()
    res_fl = bmesh.ops.create_cube(bm_flap, size=1.0)
    for v in res_fl["verts"]:
        v.co = Vector((v.co.x * 8.6, -1.0 + v.co.y * 3.6, 1.8 + v.co.z * 3.6))
    bmesh.ops.subdivide_edges(bm_flap, edges=bm_flap.edges, cuts=2, use_grid_fill=True)
    bmesh.ops.transform(bm_flap, matrix=Matrix.Translation(bag_center) @ bag_rot, verts=bm_flap.verts)
    flap = create_mesh_object("Castorice_Bag_Flap", bm_flap, collection, "skirt_navy")
    objs.append(flap)

    # Blue crystal gem medallion on bag front
    gem_pos = bag_center + (bag_rot.to_3x3() @ Vector((0.0, -2.7, 0.8)))
    gem = make_uv_sphere(
        "Castorice_Bag_Gem",
        location=gem_pos,
        radii=(2.0, 1.2, 2.2),
        segments=16,
        rings=12,
        collection=collection,
        color_key="gem_blue",
    )
    gem.rotation_euler = (math.radians(-6.0), math.radians(16.0), math.radians(-32.0))
    objs.append(gem)

    # Gold trim clasps flanking gem
    for sgn in (-1.0, 1.0):
        g_pos = bag_center + (bag_rot.to_3x3() @ Vector((sgn * 2.8, -2.2, 2.4)))
        g_dot = make_uv_sphere(
            f"Castorice_Bag_GoldTrim_{int(sgn)}",
            location=g_pos,
            radii=(0.95, 0.85, 1.25),
            segments=12,
            rings=10,
            collection=collection,
            color_key="gold",
        )
        objs.append(g_dot)

    # Cute light-blue & white bow attached to front bottom of bag
    bow_pos = bag_center + (bag_rot.to_3x3() @ Vector((0.2, -2.9, -2.0)))
    bag_bow = make_bow(
        "Castorice_Bag_Bow",
        center=bow_pos,
        rotation_deg=(-6.0, 16.0, -32.0),
        scale=1.15,
        collection=collection,
        color_key="headband_blue",
    )
    objs.append(bag_bow)

    # Diagonal crossbody strap hugging sweater/coat smoothly from left shoulder to top center of bag
    strap_top_bag = bag_center + (bag_rot.to_3x3() @ Vector((0.0, 0.2, 4.0)))
    strap_pts = [
        (cx + 6.5, cy - 3.6, 46.8),
        (cx + 1.5, cy - 6.4, 40.5),
        (cx - 5.5, cy - 7.4, 34.0),
        (cx - 11.5, cy - 7.2, 30.2),
        (strap_top_bag.x, strap_top_bag.y, strap_top_bag.z),
    ]
    strap = make_sculpted_strand(
        "Castorice_Bag_Strap",
        strap_pts,
        radii=[1.45, 1.45, 1.45, 1.45, 1.45],
        aspect=(1.2, 0.65),
        resolution_u=14,
        collection=collection,
        color_key="skirt_navy",
        min_radius_fdm=1.15,
    )
    objs.append(strap)

    return objs


def build_body_blockout(root_col=None):
    """Build detailed seated Castorice body: coat lapels, sweater ribs, scarf, skirt, belt, bag, legs, and hands."""
    col = get_or_create_collection("02_Castorice_Body", root_col)
    objs = []

    cx, cy = BODY_CENTER_X, BODY_CENTER_Y

    # 1. Neck (strong FDM head-to-body support)
    neck = make_capsule(
        "Castorice_Neck",
        (cx, cy - 0.5, 46.0),
        (cx, cy - 1.2, 59.0),
        r0=5.8,
        r1=5.2,
        segments=24,
        collection=col,
        color_key="skin",
    )
    objs.append(neck)

    # 2. Inner White Turtleneck Sweater Torso + Ribbed Collar Rings
    sweater_prof = [
        (7.2, 0.0, 31.0),
        (7.5, 0.0, 35.0),
        (8.8, 0.0, 40.5),
        (9.6, 0.0, 45.0),
        (6.8, 0.0, 48.2),
        (6.4, 0.0, 52.0),
        (5.4, 0.0, 52.5),
    ]
    sweater = _make_lathe_profile(
        "Castorice_Sweater_Torso",
        sweater_prof,
        segments=32,
        location=(cx, cy, 0.0),
        tilt_deg=(-4.0, 0.0, 0.0),
        scale_xy=(1.08, 0.88),
        collection=col,
        color_key="sweater_white",
        pleat_amp=0.22,
        pleat_count=16,
    )
    objs.append(sweater)

    # Sky-blue plaid scarf collar draped diagonally inside coat lapels (Image 1)
    scarf_pts = [
        (cx - 5.0, cy - 3.6, 46.6),
        (cx - 1.2, cy - 5.8, 44.0),
        (cx + 3.0, cy - 6.4, 41.0),
        (cx + 5.6, cy - 6.0, 37.2),
    ]
    scarf = make_sculpted_strand(
        "Castorice_Scarf_Blue",
        scarf_pts,
        radii=[2.2, 2.5, 2.3, 1.6],
        aspect=(1.3, 0.58),
        resolution_u=12,
        collection=col,
        color_key="scarf_blue",
        min_radius_fdm=1.2,
    )
    objs.append(scarf)

    # 3. High-waisted Pleated Navy Skirt (short A-line wrap skirt resting above knees)
    skirt_prof = [
        (11.6, 0.0, 24.0),
        (10.8, 0.0, 26.8),
        (9.2, 0.0, 29.8),
        (7.8, 0.0, 32.5),
        (7.5, 0.0, 34.2),
    ]
    skirt = _make_lathe_profile(
        "Castorice_Skirt_Base",
        skirt_prof,
        segments=44,
        location=(cx + 0.5, cy - 0.5, 0.0),
        tilt_deg=(-10.0, -3.0, 10.0),
        scale_xy=(1.10, 0.96),
        collection=col,
        color_key="skirt_navy",
        pleat_amp=0.55,
        pleat_count=12,
    )
    objs.append(skirt)

    # Purple butterfly hem motifs along lower front skirt edge (4-wing sculpted butterflies!)
    for idx, ang_deg in enumerate((-116, -92, -68)):
        th = math.radians(ang_deg)
        bx = cx + 0.5 + 12.2 * math.cos(th)
        by = cy - 0.5 + 10.9 * math.sin(th)
        bm_b = bmesh.new()
        for dx, dz, wrx, wrz in ((-0.75, 0.55, 0.8, 0.65), (0.75, 0.55, 0.8, 0.65),
                                 (-0.6, -0.5, 0.65, 0.55), (0.6, -0.5, 0.65, 0.55)):
            res = bmesh.ops.create_uvsphere(bm_b, u_segments=10, v_segments=8, radius=1.0)
            for v in res["verts"]:
                v.co = Vector((dx + v.co.x * wrx, v.co.y * 0.7, dz + v.co.z * wrz))
        rot_b = Euler((math.radians(-10.0), 0.0, th + math.pi / 2.0), "XYZ").to_matrix().to_4x4()
        bmesh.ops.transform(bm_b, matrix=Matrix.Translation((bx, by, 25.5)) @ rot_b, verts=bm_b.verts)
        accent = create_mesh_object(f"Castorice_Skirt_ButterflyAccent_{idx}", bm_b, col, "eye_violet")
        objs.append(accent)

    # 4. Open Beige Trench Coat Shell + Wide Notched Lapels + Epaulettes + Back Belt
    coat_prof = [
        (19.2, 15.2, 15.5),
        (17.4, 13.5, 19.5),
        (14.5, 10.8, 25.5),
        (12.2, 8.8, 33.5),
        (11.8, 8.4, 41.5),
        (10.8, 7.6, 46.2),
        (8.4, 5.6, 48.0),
    ]
    coat = _make_lathe_profile(
        "Castorice_Coat_Shell",
        coat_prof,
        segments=32,
        location=(cx, cy + 0.8, 0.0),
        tilt_deg=(-3.0, 0.0, 0.0),
        scale_xy=(1.18, 0.94),
        collection=col,
        color_key="coat_beige",
        front_opening_rad=lambda t: math.radians(56.0 - 20.0 * t),
    )
    add_subsurf(coat, levels=1, apply_now=True)
    objs.append(coat)

    # Coat notched lapels & shoulder epaulettes
    for side, sgn in (("Right", -1.0), ("Left", 1.0)):
        lapel = make_sculpted_strand(
            f"Castorice_Coat_Lapel_{side}",
            [
                (cx + sgn * 5.8, cy - 4.8, 48.2),
                (cx + sgn * 8.2, cy - 6.8, 43.2),
                (cx + sgn * 8.8, cy - 7.6, 37.5),
                (cx + sgn * 10.2, cy - 7.2, 31.0),
                (cx + sgn * 12.2, cy - 6.2, 22.0),
            ],
            radii=[2.4, 2.8, 2.5, 2.1, 1.8],
            tilts=[0.0, sgn * 0.25, sgn * 0.3, sgn * 0.2, 0.0],
            aspect=(1.45, 0.55),
            resolution_u=12,
            collection=col,
            color_key="coat_beige",
            min_radius_fdm=1.4,
        )
        epaulette = make_sculpted_strand(
            f"Castorice_Coat_Epaulette_{side}",
            [
                (cx + sgn * 5.6, cy + 0.2, 47.6),
                (cx + sgn * 8.8, cy + 0.2, 46.8),
                (cx + sgn * 11.4, cy + 0.0, 45.2),
            ],
            radii=[1.6, 1.7, 1.5],
            aspect=(1.1, 0.55),
            resolution_u=8,
            collection=col,
            color_key="coat_trim",
            min_radius_fdm=1.1,
        )
        ep_btn = make_uv_sphere(
            f"Castorice_Coat_ShoulderButton_{side}",
            location=(cx + sgn * 7.0, cy - 0.6, 47.8),
            radii=(0.95, 0.95, 0.65),
            segments=12,
            rings=8,
            collection=col,
            color_key="gold",
        )
        objs.extend([lapel, epaulette, ep_btn])

    # Back coat waist belt strap (clean back detail)
    back_belt_pts = [
        (cx - 11.5, cy + 5.5, 33.8),
        (cx - 6.0, cy + 10.6, 33.6),
        (cx, cy + 11.8, 33.5),
        (cx + 6.0, cy + 10.6, 33.6),
        (cx + 11.5, cy + 5.5, 33.8),
    ]
    back_belt = make_sculpted_strand(
        "Castorice_Coat_BackBelt",
        back_belt_pts,
        radii=[1.4, 1.5, 1.55, 1.5, 1.4],
        aspect=(0.75, 1.25),
        resolution_u=10,
        collection=col,
        color_key="coat_trim",
        min_radius_fdm=1.15,
    )
    objs.append(back_belt)

    # Belt buckle, skirt chain, coat pins, and royal-blue crossbody bag
    objs.extend(_build_deer_buckle_and_pins(cx, cy, col))
    objs.extend(_build_crossbody_bag(cx, cy, col))

    # 5. Seated Thighs, Knees, Calves, Socks (with top cuff rims!) & Shoes
    leg_defs = [
        (
            "Right",
            Vector((cx - 2.6, cy - 1.5, 22.8)),
            Vector((cx + 2.2, cy - 14.5, 20.5)),
            Vector((cx + 1.0, cy - 14.8, 12.8)),
            Vector((cx - 0.8, cy - 17.6, 12.2)),
        ),
        (
            "Left",
            Vector((cx + 3.4, cy - 0.4, 22.8)),
            Vector((cx + 8.4, cy - 13.0, 20.2)),
            Vector((cx + 6.8, cy - 13.4, 12.8)),
            Vector((cx + 5.0, cy - 16.4, 12.2)),
        ),
    ]
    for side, hip, knee, ankle, toe in leg_defs:
        thigh = make_capsule(
            f"Castorice_Thigh_{side}",
            hip,
            knee,
            r0=4.5,
            r1=3.9,
            segments=22,
            collection=col,
            color_key="skin",
        )
        sock_top = knee.lerp(ankle, 0.30)
        shin_skin = make_capsule(
            f"Castorice_Knee_{side}",
            knee,
            sock_top,
            r0=3.8,
            r1=3.5,
            segments=22,
            collection=col,
            color_key="skin",
        )
        sock_rim = make_capsule(
            f"Castorice_SockRim_{side}",
            sock_top + Vector((0, 0, 0.6)),
            sock_top + Vector((0, 0, -0.8)),
            r0=3.95,
            r1=3.85,
            segments=22,
            collection=col,
            color_key="sock_white",
        )
        sock = make_capsule(
            f"Castorice_Sock_{side}",
            sock_top,
            ankle,
            r0=3.7,
            r1=3.1,
            segments=22,
            collection=col,
            color_key="sock_white",
        )
        shoe = make_capsule(
            f"Castorice_Shoe_{side}",
            ankle + Vector((0, 0.6, -0.4)),
            toe,
            r0=3.2,
            r1=2.6,
            segments=20,
            collection=col,
            color_key="shoe_grey",
        )
        objs.extend([thigh, shin_skin, sock_rim, sock, shoe])

    # 6. Coat Sleeves + Cuff Strap Tabs + Sweater Cuffs + Detailed Raised L-Pose Hands
    arm_defs = [
        (
            "Right",
            -1.0,
            Vector((cx - 10.2, cy - 0.2, 44.2)),
            Vector((cx - 13.2, cy - 4.2, 35.0)),
            Vector((cx - 7.5, cy - 12.2, 44.5)),
            Vector((cx - 6.6, cy - 13.2, 47.0)),
        ),
        (
            "Left",
            1.0,
            Vector((cx + 10.2, cy - 0.2, 44.2)),
            Vector((cx + 13.2, cy - 4.2, 35.0)),
            Vector((cx + 7.5, cy - 12.2, 44.5)),
            Vector((cx + 6.6, cy - 13.2, 47.0)),
        ),
    ]
    for side, sgn, sh, el, wr, palm in arm_defs:
        upper_sleeve = make_capsule(
            f"Castorice_SleeveUpper_{side}",
            sh,
            el,
            r0=4.2,
            r1=4.5,
            segments=22,
            collection=col,
            color_key="coat_beige",
        )
        sleeve_end = el.lerp(wr, 0.72)
        fore_sleeve = make_capsule(
            f"Castorice_SleeveFore_{side}",
            el,
            sleeve_end,
            r0=4.6,
            r1=4.9,
            segments=22,
            collection=col,
            color_key="coat_beige",
        )
        # Sleeve cuff strap button detail (Image 1 sleeve button!)
        cuff_btn = make_uv_sphere(
            f"Castorice_SleeveButton_{side}",
            location=sleeve_end + Vector((sgn * 3.8, -1.5, -1.0)),
            radii=(0.9, 0.9, 0.9),
            segments=12,
            rings=8,
            collection=col,
            color_key="coat_trim",
        )
        cuff = make_capsule(
            f"Castorice_SweaterCuff_{side}",
            el.lerp(wr, 0.65),
            wr,
            r0=3.7,
            r1=3.5,
            segments=22,
            collection=col,
            color_key="sweater_white",
        )
        hand_palm = make_uv_sphere(
            f"Castorice_HandPalm_{side}",
            location=palm,
            radii=(2.6, 2.0, 2.8),
            segments=20,
            rings=14,
            collection=col,
            color_key="skin",
        )
        # Index finger pointing up cleanly
        idx_f = make_capsule(
            f"Castorice_FingerIndex_{side}",
            palm + Vector((-sgn * 0.9, -0.2, 1.8)),
            palm + Vector((-sgn * 0.9, -0.4, 7.6)),
            r0=1.22,
            r1=1.02,
            segments=16,
            collection=col,
            color_key="skin",
        )
        # Thumb pointing inward cleanly
        thumb_f = make_capsule(
            f"Castorice_FingerThumb_{side}",
            palm + Vector((-sgn * 1.4, -0.5, -0.5)),
            palm + Vector((-sgn * 5.0, -0.8, -0.8)),
            r0=1.22,
            r1=1.02,
            segments=16,
            collection=col,
            color_key="skin",
        )
        # Three cute curled chibi fingers folded against palm
        for f_idx in range(3):
            curled = make_uv_sphere(
                f"Castorice_FingerCurled_{side}_{f_idx}",
                location=palm + Vector((sgn * (0.4 + 0.85 * f_idx), -1.35, 0.7 - 0.8 * f_idx)),
                radii=(1.05, 1.15, 0.95),
                segments=12,
                rings=10,
                collection=col,
                color_key="skin",
            )
            objs.append(curled)

        objs.extend([upper_sleeve, fore_sleeve, cuff_btn, cuff, hand_palm, idx_f, thumb_f])

    return objs
