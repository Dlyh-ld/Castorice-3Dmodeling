"""Castorice seated chibi body, coat, sweater, scarf, skirt, bag, legs, and arms."""

import math
import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mesh_utils import (
    add_bevel,
    add_subsurf,
    apply_modifiers,
    create_mesh_object,
    get_or_create_collection,
    make_bow,
    make_capsule,
    make_quad_sphere,
    make_sculpted_strand,
    make_uv_sphere,
    project_relief_onto_mesh,
)


# Central anchor coordinates (in mm) matching Image 1 seated composition
BODY_CENTER_X = 10.0
BODY_CENTER_Y = 3.5
HEAD_CENTER = Vector((10.0, -1.5, 75.5))


def _make_lathe_profile(name, profile_rz, segments=32, location=(0, 0, 0),
                        tilt_deg=(0, 0, 0), scale_xy=(1.0, 1.0),
                        collection=None, color_key="coat_beige",
                        front_opening_rad=0.0):
    """
    Create a closed solid revolved garment shell (skirt, sweater, open trench coat).
    If front_opening_rad > 0, leaves a sculpted V/gap centered at front (-Y) with solid wall thickness!
    """
    bm = bmesh.new()
    is_open = callable(front_opening_rad) or front_opening_rad > 0.0
    if not is_open:
        # Full closed solid lathe
        rings = []
        for r_outer, _r_inner, z in profile_rz:
            ring = []
            for i in range(segments):
                th = 2.0 * math.pi * i / segments
                x = r_outer * scale_xy[0] * math.cos(th)
                y = r_outer * scale_xy[1] * math.sin(th)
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
        # Open-front thick coat shell spanning from (-pi/2 + open) around back (+Y) to (3pi/2 - open)
        # Note: -Y is angle -pi/2
        open_fn = front_opening_rad
        outer_grid = []
        inner_grid = []
        n_rows = len(profile_rz)
        for row_idx, (r_out, r_in, z) in enumerate(profile_rz):
            # Allow slightly wider opening at bottom if needed
            t_h = row_idx / max(1, n_rows - 1)
            half_gap = open_fn(t_h) if callable(open_fn) else open_fn
            th_start = -math.pi / 2.0 + half_gap
            th_end = 1.5 * math.pi - half_gap
            row_o, row_i = [], []
            for j in range(segments + 1):
                u = j / segments
                th = th_start + (th_end - th_start) * u
                # Add subtle coat-hem ripple around back/sides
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
                # Outer wall
                bm.faces.new((
                    outer_grid[r][c], outer_grid[r][c + 1],
                    outer_grid[r + 1][c + 1], outer_grid[r + 1][c]
                ))
                # Inner wall (reversed winding)
                bm.faces.new((
                    inner_grid[r][c + 1], inner_grid[r][c],
                    inner_grid[r + 1][c], inner_grid[r + 1][c + 1]
                ))

        # Cap bottom & top rims
        for c in range(segments):
            bm.faces.new((
                inner_grid[0][c], inner_grid[0][c + 1],
                outer_grid[0][c + 1], outer_grid[0][c]
            ))
            bm.faces.new((
                outer_grid[-1][c], outer_grid[-1][c + 1],
                inner_grid[-1][c + 1], inner_grid[-1][c]
            ))

        # Cap front left & right vertical cut edges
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


def build_body_blockout(root_col=None):
    """Build seated body blockout: neck, sweater torso, skirt, trench coat, legs, and raised arms."""
    col = get_or_create_collection("02_Castorice_Body", root_col)
    objs = []

    cx, cy = BODY_CENTER_X, BODY_CENTER_Y

    # 1. Neck (thickened slightly for strong FDM head-to-body support)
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

    # 2. Inner White Turtleneck Sweater Torso (Z = 31 to 52 mm)
    sweater_prof = [
        (7.2, 0.0, 31.0),
        (7.5, 0.0, 35.0),
        (8.8, 0.0, 40.5),
        (9.6, 0.0, 45.0),
        (6.8, 0.0, 48.2),
        (6.4, 0.0, 52.0),  # Turtleneck collar rim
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
    )
    objs.append(sweater)

    # 3. High-waisted Navy Skirt (short A-line wrap skirt resting ABOVE knees per Image 1)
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
        segments=36,
        location=(cx + 0.5, cy - 0.5, 0.0),
        tilt_deg=(-10.0, -3.0, 10.0),
        scale_xy=(1.10, 0.96),
        collection=col,
        color_key="skirt_navy",
    )
    objs.append(skirt)

    # 4. Open Beige Trench Coat Shell (flares onto base cushion around Z=15..19 mm)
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

    # 5. Seated Thighs, Knees, Calves, Socks & Shoes (emerging below skirt toward +X, -Y)
    leg_defs = [
        (
            "Right",
            Vector((cx - 2.6, cy - 1.5, 22.8)),
            Vector((cx + 2.2, cy - 14.5, 20.5)),   # knee cleanly in front of skirt
            Vector((cx + 1.0, cy - 14.8, 12.8)),   # ankle resting atop cloud step
            Vector((cx - 0.8, cy - 17.6, 12.2)),   # shoe toe
        ),
        (
            "Left",
            Vector((cx + 3.4, cy - 0.4, 22.8)),
            Vector((cx + 8.4, cy - 13.0, 20.2)),   # knee
            Vector((cx + 6.8, cy - 13.4, 12.8)),   # ankle
            Vector((cx + 5.0, cy - 16.4, 12.2)),   # shoe toe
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
        objs.extend([thigh, shin_skin, sock, shoe])

    # 6. Coat Sleeves + Sweater Cuffs + Raised L-Pose Arms
    arm_defs = [
        (
            "Right",
            -1.0,
            Vector((cx - 10.2, cy - 0.2, 44.2)),  # shoulder
            Vector((cx - 13.2, cy - 4.2, 35.0)),  # elbow
            Vector((cx - 7.5, cy - 12.2, 44.5)),  # cuff/wrist
            Vector((cx - 6.6, cy - 13.2, 47.0)),  # hand palm base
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
        fore_sleeve = make_capsule(
            f"Castorice_SleeveFore_{side}",
            el,
            el.lerp(wr, 0.72),
            r0=4.6,
            r1=4.8,
            segments=22,
            collection=col,
            color_key="coat_beige",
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
        # Hand blockout (detailed fingers added in Step 4)
        hand_palm = make_uv_sphere(
            f"Castorice_HandPalm_{side}",
            location=palm,
            radii=(2.8, 2.2, 3.0),
            segments=20,
            rings=14,
            collection=col,
            color_key="skin",
        )
        # L-gesture preview fingers (index up, thumb inward)
        idx_f = make_capsule(
            f"Castorice_FingerIndex_{side}",
            palm + Vector((-sgn * 0.8, -0.2, 1.8)),
            palm + Vector((-sgn * 0.9, -0.4, 7.6)),
            r0=1.25,
            r1=1.05,
            segments=16,
            collection=col,
            color_key="skin",
        )
        thumb_f = make_capsule(
            f"Castorice_FingerThumb_{side}",
            palm + Vector((-sgn * 1.4, -0.4, -0.6)),
            palm + Vector((-sgn * 5.2, -0.8, -1.0)),
            r0=1.25,
            r1=1.05,
            segments=16,
            collection=col,
            color_key="skin",
        )
        objs.extend([upper_sleeve, fore_sleeve, cuff, hand_palm, idx_f, thumb_f])

    return objs
