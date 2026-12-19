"""Purple unicorn/chimera companion creature hugging a deer-logo coffee cup."""

import math
import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mesh_utils import (
    create_mesh_object,
    get_or_create_collection,
    make_bow,
    make_capsule,
    make_quad_sphere,
    make_sculpted_strand,
    make_uv_sphere,
    project_relief_onto_mesh,
)


COMP_CENTER = Vector((-26.2, -5.8, 0.0))


def _build_coffee_cup(center, rot_deg, collection):
    """Build tapered blue coffee cup, stepped white travel lid, and raised deer-head relief."""
    objs = []
    rot_m = Euler([math.radians(a) for a in rot_deg], "XYZ").to_matrix().to_4x4()
    xform = Matrix.Translation(center) @ rot_m

    # 1. Cup body (Z local: -6.0 to +5.0, r=4.1 -> 5.5 mm)
    bm_cup = bmesh.new()
    segs = 28
    rings_def = [(-6.0, 4.1), (-5.4, 4.25), (4.5, 5.45), (5.2, 5.5)]
    rings = []
    for z_l, r_l in rings_def:
        ring = [bm_cup.verts.new((r_l * math.cos(2 * math.pi * i / segs),
                                  r_l * math.sin(2 * math.pi * i / segs), z_l))
                for i in range(segs)]
        rings.append(ring)
    v_b = bm_cup.verts.new((0, 0, -6.0))
    v_t = bm_cup.verts.new((0, 0, 5.2))
    for i in range(segs):
        inext = (i + 1) % segs
        bm_cup.faces.new((v_b, rings[0][inext], rings[0][i]))
        bm_cup.faces.new((v_t, rings[-1][i], rings[-1][inext]))
    for k in range(len(rings) - 1):
        for i in range(segs):
            inext = (i + 1) % segs
            bm_cup.faces.new((rings[k][i], rings[k][inext], rings[k + 1][inext], rings[k + 1][i]))
    bmesh.ops.transform(bm_cup, matrix=xform, verts=bm_cup.verts)
    cup_obj = create_mesh_object("Companion_CoffeeCup_Body", bm_cup, collection, "cup_blue")
    objs.append(cup_obj)

    # 2. Stepped white travel lid (Z local: +4.8 to +7.8)
    bm_lid = bmesh.new()
    lid_def = [(4.8, 5.65), (5.3, 6.05), (6.3, 6.05), (6.6, 5.65), (7.6, 5.25), (7.8, 4.65)]
    l_rings = []
    for z_l, r_l in lid_def:
        ring = [bm_lid.verts.new((r_l * math.cos(2 * math.pi * i / segs),
                                  r_l * math.sin(2 * math.pi * i / segs), z_l))
                for i in range(segs)]
        l_rings.append(ring)
    vl_b = bm_lid.verts.new((0, 0, 4.8))
    vl_t = bm_lid.verts.new((0, 0, 7.6))
    for i in range(segs):
        inext = (i + 1) % segs
        bm_lid.faces.new((vl_b, l_rings[0][inext], l_rings[0][i]))
        bm_lid.faces.new((vl_t, l_rings[-1][i], l_rings[-1][inext]))
    for k in range(len(l_rings) - 1):
        for i in range(segs):
            inext = (i + 1) % segs
            bm_lid.faces.new((l_rings[k][i], l_rings[k][inext], l_rings[k + 1][inext], l_rings[k + 1][i]))
    # Sipper bump at front rim
    res_sip = bmesh.ops.create_cube(bm_lid, size=1.0)
    for v in res_sip["verts"]:
        v.co = Vector((v.co.x * 2.2, -3.5 + v.co.y * 1.4, 7.7 + v.co.z * 0.9))
    bmesh.ops.transform(bm_lid, matrix=xform, verts=bm_lid.verts)
    lid_obj = create_mesh_object("Companion_CoffeeCup_Lid", bm_lid, collection, "cup_lid")
    objs.append(lid_obj)

    # 3. Raised white Luckin-style deer head + branching antlers relief on cup front
    bm_deer = bmesh.new()
    # Deer head silhouette
    res_dh = bmesh.ops.create_uvsphere(bm_deer, u_segments=14, v_segments=10, radius=1.0)
    for v in res_dh["verts"]:
        v.co = Vector((v.co.x * 1.35, -5.0 + v.co.y * 0.75, -1.2 + v.co.z * 1.75))
    # Symmetrical branching antlers
    for sgn in (-1.0, 1.0):
        for ax, az, rx, rz, rot_y in (
            (sgn * 1.35, 1.15, 0.55, 1.45, sgn * 24.0),
            (sgn * 2.25, 2.25, 0.45, 0.95, sgn * 38.0),
            (sgn * 1.15, 2.35, 0.42, 0.85, sgn * 10.0),
        ):
            res_a = bmesh.ops.create_uvsphere(bm_deer, u_segments=10, v_segments=8, radius=1.0)
            rm = Matrix.Rotation(math.radians(rot_y), 3, "Y")
            for v in res_a["verts"]:
                p = rm @ Vector((v.co.x * rx, v.co.y * 0.65, v.co.z * rz))
                v.co = p + Vector((ax, -5.1, az))
    bmesh.ops.transform(bm_deer, matrix=xform, verts=bm_deer.verts)
    deer_obj = create_mesh_object("Companion_CoffeeCup_DeerLogo", bm_deer, collection, "cup_lid")
    objs.append(deer_obj)

    return objs


def build_companion_creature(root_col=None):
    """Build the chubby lavender unicorn creature, spiral horn, cheek tufts, paws, eyes, and coffee cup."""
    col = get_or_create_collection("04_Companion_Creature", root_col)
    objs = []

    cx, cy = COMP_CENTER.x, COMP_CENTER.y
    head_center = Vector((cx + 0.5, cy - 0.8, 39.2))
    body_center = Vector((cx, cy + 0.4, 23.0))

    # 1. Chubby pear-shaped sitting body resting firmly on cloud mound (Z = 14.5..33)
    body = make_quad_sphere(
        "Companion_Body",
        location=(0, 0, 0),
        radii=(9.8, 8.8, 9.6),
        cuts=5,
        collection=col,
        color_key="creature_lavender",
    )
    for v in body.data.vertices:
        # Pear shape: plumper hips at bottom, narrower neck at top
        nz = v.co.z / 9.6
        if nz < 0:
            v.co.x *= 1.0 + 0.14 * (-nz)
            v.co.y *= 1.0 + 0.10 * (-nz)
        else:
            v.co.x *= 1.0 - 0.16 * nz
            v.co.y *= 1.0 - 0.12 * nz
        v.co += body_center
    objs.append(body)

    # 2. Curved tail wrapping around left hip ending in heart/spade tip (Image 1)
    tail_pts = [
        (cx - 2.0, cy + 7.5, 19.0),
        (cx - 10.5, cy + 4.5, 18.0),
        (cx - 13.8, cy - 2.5, 18.2),
        (cx - 12.0, cy - 7.5, 20.5),
    ]
    tail = make_sculpted_strand(
        "Companion_Tail",
        tail_pts,
        radii=[3.2, 2.8, 2.5, 2.3],
        aspect=(1.0, 0.9),
        resolution_u=14,
        collection=col,
        color_key="hair_purple",
        min_radius_fdm=1.6,
    )
    objs.append(tail)

    # Sculpted spade/heart tip at end of tail (tapered tip, smooth lobes)
    bm_tip = bmesh.new()
    bmesh.ops.create_cube(bm_tip, size=2.0)
    bmesh.ops.subdivide_edges(bm_tip, edges=bm_tip.edges, cuts=4, use_grid_fill=True)
    for v in bm_tip.verts:
        p = v.co.normalized()
        # Heart/spade deformation in XZ plane
        sx = p.x * 3.1
        sz = p.z * 3.2
        if sz > 0:
            # Taper nicely toward spade point at top
            sx *= max(0.18, 1.0 - 0.72 * (sz / 3.2))
        else:
            # Double heart lobes at bottom
            sz += 0.9 * math.exp(-((abs(p.x) - 0.55) / 0.35) ** 2) * (-p.z)
        sy = p.y * 1.65
        v.co = Vector((sx, sy, sz))
    bmesh.ops.transform(
        bm_tip,
        matrix=Matrix.Translation((cx - 11.4, cy - 8.6, 21.8)) @ Euler((math.radians(8.0), math.radians(-22.0), math.radians(-26.0)), "XYZ").to_matrix().to_4x4(),
        verts=bm_tip.verts,
    )
    tail_tip = create_mesh_object("Companion_Tail_HeartTip", bm_tip, col, "hair_deep")
    objs.append(tail_tip)

    # 3. Round chubby head
    head = make_quad_sphere(
        "Companion_Head",
        location=(0, 0, 0),
        radii=(12.2, 10.8, 10.2),
        cuts=6,
        collection=col,
        color_key="creature_lavender",
    )
    for v in head.data.vertices:
        # Chubby lower cheeks
        if v.co.z < 0 and v.co.y < 0:
            v.co.x *= 1.06
            v.co.y *= 1.05
        v.co += head_center
    objs.append(head)

    # 4. Spiraled Tan Unicorn Horn on top forehead
    bm_horn = bmesh.new()
    h_rings = []
    segs = 20
    n_h = 16
    for i in range(n_h):
        t = i / (n_h - 1)
        z_l = t * 9.2
        r_base = 3.1 * (1.0 - 0.65 * t)
        ring = []
        for s in range(segs):
            th = 2.0 * math.pi * s / segs
            # Ribbed spiral rings
            rib = 0.28 * math.sin(4.0 * 2.0 * math.pi * t + th) * (1.0 - 0.4 * t)
            r = max(0.85, r_base + rib)
            ring.append(bm_horn.verts.new((r * math.cos(th), r * math.sin(th), z_l)))
        h_rings.append(ring)
    vh_b = bm_horn.verts.new((0, 0, 0.0))
    vh_t = bm_horn.verts.new((0, 0, 9.8))
    for i in range(segs):
        inext = (i + 1) % segs
        bm_horn.faces.new((vh_b, h_rings[0][inext], h_rings[0][i]))
        bm_horn.faces.new((vh_t, h_rings[-1][i], h_rings[-1][inext]))
    for k in range(n_h - 1):
        for i in range(segs):
            inext = (i + 1) % segs
            bm_horn.faces.new((h_rings[k][i], h_rings[k][inext], h_rings[k + 1][inext], h_rings[k + 1][i]))
    bmesh.ops.transform(
        bm_horn,
        matrix=Matrix.Translation(head_center + Vector((0.0, -2.5, 8.8))) @ Euler((math.radians(-16.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4(),
        verts=bm_horn.verts,
    )
    horn = create_mesh_object("Companion_Horn", bm_horn, col, "creature_horn")
    objs.append(horn)

    # 5. Symmetrical Round Ears + Fluffy 3-Lobed Cheek Tufts (Image 1!)
    for side, sgn in (("Left", -1.0), ("Right", 1.0)):
        ear = make_uv_sphere(
            f"Companion_Ear_{side}",
            location=head_center + Vector((sgn * 8.6, 0.2, 8.6)),
            radii=(3.4, 2.5, 3.6),
            segments=20,
            rings=14,
            collection=col,
            color_key="creature_lavender",
        )
        ear_in = make_uv_sphere(
            f"Companion_EarInner_{side}",
            location=head_center + Vector((sgn * 8.6, -1.3, 8.4)),
            radii=(2.0, 1.4, 2.2),
            segments=16,
            rings=12,
            collection=col,
            color_key="creature_fluff",
        )
        objs.extend([ear, ear_in])

        # 3-lobed fluffy cheek tufts fanning out symmetrically on both cheeks!
        bm_fl = bmesh.new()
        lobe_defs = [
            (sgn * 11.4, -1.2, 0.8, 3.2, 2.6, 2.6, 18.0),
            (sgn * 13.4, -0.8, -1.6, 3.6, 2.8, 2.7, -4.0),
            (sgn * 11.0, -0.5, -4.2, 3.1, 2.6, 2.5, -24.0),
        ]
        for lx, ly, lz, rx, ry, rz, tilt_d in lobe_defs:
            res = bmesh.ops.create_uvsphere(bm_fl, u_segments=16, v_segments=12, radius=1.0)
            rm = Matrix.Rotation(math.radians(tilt_d), 3, "Y")
            for v in res["verts"]:
                p = rm @ Vector((v.co.x * rx, v.co.y * ry, v.co.z * rz))
                v.co = head_center + Vector((lx, ly, lz)) + p
        tuft = create_mesh_object(f"Companion_CheekFluff_{side}", bm_fl, col, "creature_fluff")
        objs.append(tuft)

    # 6. Giant Glossy Round Violet Eyes + Blushes + Cute Smile (Conformal 3D relief!)
    hx, hy, hz = head_center.x, head_center.y, head_center.z
    ey = hy - 11.0

    def c_oval(ox, oz, w, h, n=22):
        return [(ox + w * math.cos(2 * math.pi * i / n), ey, oz + h * math.sin(2 * math.pi * i / n))
                for i in range(n)]

    for side, sgn in (("Left", -1.0), ("Right", 1.0)):
        ex = hx + sgn * 4.5
        ez = hz - 0.6
        objs.append(project_relief_onto_mesh(
            f"Companion_Eye_Rim_{side}", head, c_oval(ex, ez, 3.15, 3.45),
            thickness=0.50, inset=0.25, projection_dir=(0, 1, 0),
            collection=col, color_key="eye_dark",
        ))
        objs.append(project_relief_onto_mesh(
            f"Companion_Eye_Iris_{side}", head, c_oval(ex, ez, 2.65, 2.95),
            thickness=0.68, inset=0.20, projection_dir=(0, 1, 0),
            collection=col, color_key="eye_violet",
        ))
        objs.append(project_relief_onto_mesh(
            f"Companion_Eye_Glow_{side}", head, c_oval(ex, ez - 0.95, 1.85, 1.35),
            thickness=0.82, inset=0.15, projection_dir=(0, 1, 0),
            collection=col, color_key="eye_glow",
        ))
        objs.append(project_relief_onto_mesh(
            f"Companion_Eye_Pupil_{side}", head, c_oval(ex, ez + 0.1, 0.9, 1.0),
            thickness=0.88, inset=0.15, projection_dir=(0, 1, 0),
            collection=col, color_key="eye_dark",
        ))
        objs.append(project_relief_onto_mesh(
            f"Companion_Eye_Highlight_{side}", head, c_oval(ex - 0.9, ez + 1.15, 0.85, 0.85),
            thickness=1.05, inset=0.15, projection_dir=(0, 1, 0),
            collection=col, color_key="eye_white",
        ))
        objs.append(project_relief_onto_mesh(
            f"Companion_Blush_{side}", head, c_oval(ex + sgn * 1.4, ez - 3.6, 1.8, 1.0),
            thickness=0.35, inset=0.15, projection_dir=(0, 1, 0),
            collection=col, color_key="blush",
        ))

    # Cute open smile curve
    c_smile_pts = [(hx + (-1.0 + 2.0 * i / 8.0) * 1.6, ey, hz - 4.4 + 0.45 * ((-1.0 + 2.0 * i / 8.0) ** 2))
                   for i in range(9)]
    objs.append(project_relief_onto_mesh(
        "Companion_Smile", head, c_smile_pts,
        thickness=0.45, inset=0.20, projection_dir=(0, 1, 0),
        closed_fill=False, strip_half_width=0.28,
        collection=col, color_key="eye_dark",
    ))

    # 7. Blue Coffee Cup + White Travel Lid + Deer Logo (tilted snugly against chest, paws & cloud base!)
    cup_center = Vector((cx + 0.6, cy - 8.6, 22.0))
    cup_rot = (-12.0, -14.0, 10.0)
    objs.extend(_build_coffee_cup(cup_center, cup_rot, col))

    # 8. Front Paws hugging Coffee Cup + Hind Paws with cute Toe Pads resting on Cloud Mound
    for side, sgn in (("Left", -1.0), ("Right", 1.0)):
        # Front arm hugging side of coffee cup
        arm = make_capsule(
            f"Companion_FrontArm_{side}",
            body_center + Vector((sgn * 7.8, -2.5, 4.5)),
            cup_center + Vector((sgn * 5.2, -1.2, 1.2)),
            r0=3.1,
            r1=2.6,
            segments=18,
            collection=col,
            color_key="creature_lavender",
        )
        objs.append(arm)

        # Hind paw resting solidly onto cloud mound (Z = 15..19)
        hind = make_uv_sphere(
            f"Companion_HindPaw_{side}",
            location=Vector((cx + sgn * 7.2, cy - 6.8, 17.5)),
            radii=(3.4, 3.6, 2.8),
            segments=18,
            rings=12,
            collection=col,
            color_key="creature_lavender",
        )
        objs.append(hind)

        # Cute dark-purple central paw pad + 3 tiny toe beans facing front
        pad_pos = Vector((cx + sgn * 7.5, cy - 9.8, 17.2))
        pad = make_uv_sphere(
            f"Companion_PawPad_{side}",
            location=pad_pos,
            radii=(1.35, 0.85, 1.25),
            segments=12,
            rings=8,
            collection=col,
            color_key="creature_paw",
        )
        objs.append(pad)
        for t_idx, dx in enumerate((-1.1, 0.0, 1.1)):
            toe = make_uv_sphere(
                f"Companion_PawToe_{side}_{t_idx}",
                location=pad_pos + Vector((dx, -0.1, 1.35 - 0.2 * abs(dx))),
                radii=(0.55, 0.55, 0.55),
                segments=10,
                rings=8,
                collection=col,
                color_key="creature_paw",
            )
            objs.append(toe)

    # 9. Little Sky-Blue Ribbon/Wing Accent on companion's right side (Image 1!)
    side_bow = make_bow(
        "Companion_SideRibbon",
        center=(cx + 7.6, cy - 3.6, 26.8),
        rotation_deg=(12.0, -18.0, 42.0),
        scale=1.08,
        collection=col,
        color_key="headband_blue",
    )
    objs.append(side_bow)

    return objs
