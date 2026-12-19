"""Castorice sculpted chibi head, 3D relief face/eyes, elf ears, earrings, headband, and layered hair."""

import math
import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mesh_utils import (
    add_subsurf,
    create_mesh_object,
    get_or_create_collection,
    make_bow,
    make_braid_along_points,
    make_capsule,
    make_quad_sphere,
    make_sculpted_strand,
    make_uv_sphere,
    project_relief_onto_mesh,
)
from parts_body import HEAD_CENTER


def _sculpt_chibi_head(collection):
    """Create a smooth sculpted anime chibi head with plump cheeks, soft jaw, and gentle facial plane."""
    obj = make_quad_sphere(
        "Castorice_Head",
        location=(0, 0, 0),
        radii=(1.0, 1.0, 1.0),
        cuts=9,
        collection=collection,
        color_key="skin",
    )
    mesh = obj.data
    n_verts = len(mesh.vertices)
    coords = np.empty(n_verts * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape((n_verts, 3))

    nx, ny, nz = coords[:, 0], coords[:, 1], coords[:, 2]

    rx, ry, rz = 22.6, 20.2, 20.4
    x = nx * rx
    y = ny * ry
    z = nz * rz

    # 1. Plump marshmallow lower cheeks
    front_mask = np.clip(-ny, 0.0, 1.0)
    cheek_z = np.exp(-((nz + 0.34) / 0.24) ** 2)
    cheek_x = np.exp(-((np.abs(nx) - 0.56) / 0.32) ** 2)
    x += np.sign(nx) * 1.9 * cheek_z * cheek_x * (0.45 + 0.55 * front_mask)
    y -= 1.3 * cheek_z * np.exp(-((np.abs(nx) - 0.35) / 0.40) ** 2) * front_mask

    # 2. Softly rounded chin & clean chibi jawline
    chin_mask = np.clip((-nz - 0.54) / 0.46, 0.0, 1.0)
    x *= 1.0 - 0.14 * (chin_mask ** 1.45)
    y *= 1.0 - 0.08 * (chin_mask ** 1.55) * (1.0 - front_mask * 0.25)

    # 3. Gentle recessed anime eye pockets
    eye_l = np.exp(-(((nx + 0.38) / 0.24) ** 2 + ((nz + 0.10) / 0.20) ** 2))
    eye_r = np.exp(-(((nx - 0.38) / 0.24) ** 2 + ((nz + 0.10) / 0.20) ** 2))
    eye_pocket = np.clip(eye_l + eye_r, 0.0, 1.0) * (front_mask ** 1.6)
    y += 0.85 * eye_pocket

    # 4. Very delicate tiny chibi nose bump
    nose_bump = np.exp(-((nx / 0.06) ** 2 + ((nz + 0.27) / 0.065) ** 2)) * (front_mask ** 2.2)
    y -= 0.72 * nose_bump

    out = np.column_stack((x + HEAD_CENTER.x, y + HEAD_CENTER.y, z + HEAD_CENTER.z))
    mesh.vertices.foreach_set("co", out.ravel())
    mesh.update()
    return obj


def _build_face_relief(head_obj, collection):
    """Build gentle half-lidded Castorice 3D relief eyes, brows, and delicate smile."""
    objs = []
    cx, cy, cz = HEAD_CENTER.x, HEAD_CENTER.y, HEAD_CENTER.z

    for side, sgn in (("Right", -1.0), ("Left", 1.0)):
        ex = cx + sgn * 8.4
        ez = cz - 2.6
        ey = cy - 20.5

        def oval_pts(ox, oz, w, h, n=24, top_clip=None, bot_clip=None):
            pts = []
            for i in range(n):
                th = 2.0 * math.pi * i / n
                px = ox + w * math.cos(th)
                pz = oz + h * math.sin(th)
                if top_clip is not None and pz > top_clip:
                    pz = top_clip + (pz - top_clip) * 0.12
                if bot_clip is not None and pz < bot_clip:
                    pz = bot_clip
                pts.append((px, ey, pz))
            return pts

        # 1. Sclera base dome (slightly wider horizontally, gently cropped at top by upper lid)
        sclera_pts = oval_pts(ex, ez, 4.4, 3.25, n=26, top_clip=ez + 2.05)
        sclera = project_relief_onto_mesh(
            f"Face_Eye_Sclera_{side}",
            head_obj,
            sclera_pts,
            thickness=0.38,
            inset=0.30,
            projection_dir=(0.0, 1.0, 0.0),
            collection=collection,
            color_key="eye_white",
        )
        objs.append(sclera)

        # 2. Outer dark-violet iris ring (cropped cleanly under the upper eyelid!)
        ix = ex - sgn * 0.25
        iz = ez - 0.35
        iris_outer = project_relief_onto_mesh(
            f"Face_Eye_IrisRim_{side}",
            head_obj,
            oval_pts(ix, iz, 3.25, 3.05, n=24, top_clip=ez + 2.02),
            thickness=0.58,
            inset=0.25,
            projection_dir=(0.0, 1.0, 0.0),
            collection=collection,
            color_key="eye_dark",
        )
        objs.append(iris_outer)

        # 3. Main violet iris
        iris = project_relief_onto_mesh(
            f"Face_Eye_Iris_{side}",
            head_obj,
            oval_pts(ix, iz, 2.85, 2.75, n=22, top_clip=ez + 1.98),
            thickness=0.72,
            inset=0.20,
            projection_dir=(0.0, 1.0, 0.0),
            collection=collection,
            color_key="eye_violet",
        )
        objs.append(iris)

        # 4. Lower bright lilac iris glow (signature luminous bottom crescent!)
        glow = project_relief_onto_mesh(
            f"Face_Eye_Glow_{side}",
            head_obj,
            oval_pts(ix, iz - 1.15, 2.05, 1.35, n=18),
            thickness=0.84,
            inset=0.15,
            projection_dir=(0.0, 1.0, 0.0),
            collection=collection,
            color_key="eye_glow",
        )
        objs.append(glow)

        # 5. Soft pupil core
        pupil = project_relief_onto_mesh(
            f"Face_Eye_Pupil_{side}",
            head_obj,
            oval_pts(ix, iz + 0.15, 0.95, 1.05, n=16),
            thickness=0.88,
            inset=0.15,
            projection_dir=(0.0, 1.0, 0.0),
            collection=collection,
            color_key="eye_dark",
        )
        objs.append(pupil)

        # 6. Crisp white specular highlight (upper-left corner of iris, nestled under lash)
        hi = project_relief_onto_mesh(
            f"Face_Eye_Highlight_{side}",
            head_obj,
            oval_pts(ix - 1.10, ez + 0.95, 0.88, 0.80, n=14),
            thickness=1.06,
            inset=0.15,
            projection_dir=(0.0, 1.0, 0.0),
            collection=collection,
            color_key="eye_white",
        )
        objs.append(hi)

        # Tiny bright inner glow dot at bottom of iris (matching Image 1)
        hi2 = project_relief_onto_mesh(
            f"Face_Eye_BottomGlowDot_{side}",
            head_obj,
            oval_pts(ix + 0.15, iz - 1.25, 0.55, 0.48, n=12),
            thickness=1.00,
            inset=0.15,
            projection_dir=(0.0, 1.0, 0.0),
            collection=collection,
            color_key="eye_white",
        )
        objs.append(hi2)

        # 7. Signature gentle sleepy/calm upper eyelid + dark lash resting RIGHT across top of iris!
        lash_pts = [
            (ex - sgn * 4.5, ey, ez + 1.15),
            (ex - sgn * 2.5, ey, ez + 2.15),
            (ex, ey, ez + 2.35),
            (ex + sgn * 2.8, ey, ez + 2.10),
            (ex + sgn * 4.6, ey, ez + 1.45),
            (ex + sgn * 5.4, ey, ez + 1.55),
        ]
        lash = project_relief_onto_mesh(
            f"Face_Eyelash_{side}",
            head_obj,
            lash_pts,
            thickness=1.10,
            inset=0.35,
            projection_dir=(0.0, 1.0, 0.0),
            closed_fill=False,
            strip_half_width=0.68,
            collection=collection,
            color_key="eye_dark",
        )
        objs.append(lash)

        # Subtle upper eyelid crease line
        lid_pts = [
            (ex - sgn * 3.4, ey, ez + 3.45),
            (ex, ey, ez + 3.95),
            (ex + sgn * 3.5, ey, ez + 3.35),
        ]
        lid = project_relief_onto_mesh(
            f"Face_EyelidCrease_{side}",
            head_obj,
            lid_pts,
            thickness=0.38,
            inset=0.18,
            projection_dir=(0.0, 1.0, 0.0),
            closed_fill=False,
            strip_half_width=0.22,
            collection=collection,
            color_key="coat_trim",
        )
        objs.append(lid)

        # 8. Delicate arched brow (partially visible below wispy bangs)
        brow_pts = [
            (ex - sgn * 3.0, ey, ez + 5.2),
            (ex, ey, ez + 5.8),
            (ex + sgn * 3.2, ey, ez + 5.1),
        ]
        brow = project_relief_onto_mesh(
            f"Face_Eyebrow_{side}",
            head_obj,
            brow_pts,
            thickness=0.45,
            inset=0.20,
            projection_dir=(0.0, 1.0, 0.0),
            closed_fill=False,
            strip_half_width=0.32,
            collection=collection,
            color_key="hair_deep",
        )
        objs.append(brow)

    # 9. Delicate small cute chibi smile (thin & gentle, matching Image 1!)
    smile_pts = []
    for i in range(9):
        t = -1.0 + 2.0 * i / 8.0
        sx = cx + t * 2.5
        sz = cz - 9.4 + 0.52 * (t * t)
        smile_pts.append((sx, cy - 20.0, sz))
    smile = project_relief_onto_mesh(
        "Face_Smile",
        head_obj,
        smile_pts,
        thickness=0.38,
        inset=0.22,
        projection_dir=(0.0, 1.0, 0.0),
        closed_fill=False,
        strip_half_width=0.24,
        collection=collection,
        color_key="coat_trim",
    )
    objs.append(smile)
    return objs


def _build_elf_ears_and_earrings(collection):
    """Build pointed elf ears (clearly peeking past side hair) and supported butterfly earrings."""
    objs = []
    cx, cy, cz = HEAD_CENTER.x, HEAD_CENTER.y, HEAD_CENTER.z

    for side, sgn in (("Right", -1.0), ("Left", 1.0)):
        # Pointed elf ear extending outward beneath the side-sweep hair so tip is clearly visible!
        ear_pts = [
            (cx + sgn * 19.5, cy - 0.5, cz - 5.5),
            (cx + sgn * 25.5, cy + 0.2, cz - 5.2),
            (cx + sgn * 31.2, cy + 1.2, cz - 4.6),
        ]
        ear = make_sculpted_strand(
            f"Castorice_ElfEar_{side}",
            ear_pts,
            radii=[4.4, 3.0, 1.45],
            tilts=[0.1, 0.12, 0.15],
            aspect=(1.0, 0.58),
            resolution_u=12,
            collection=collection,
            color_key="skin",
            min_radius_fdm=1.35,
        )
        objs.append(ear)

        # Cute sky-blue 4-wing butterfly earring tucked just below ear & inside cheek lock
        bx = cx + sgn * 16.8
        by = cy - 6.8
        bz = cz - 13.8
        bm = bmesh.new()
        wing_specs = [
            (-1.35, 1.25, 1.55, 1.15, 22.0),
            (1.35, 1.25, 1.55, 1.15, -22.0),
            (-1.05, -1.05, 1.20, 0.95, -20.0),
            (1.05, -1.05, 1.20, 0.95, 20.0),
        ]
        for dx, dz, wrx, wrz, tilt_d in wing_specs:
            res = bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=1.0)
            rot_w = Matrix.Rotation(math.radians(tilt_d), 3, "Y")
            for v in res["verts"]:
                p = Vector((v.co.x * wrx, v.co.y * 1.1, v.co.z * wrz))
                v.co = (rot_w @ p) + Vector((dx, 0.0, dz))
        res_c = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=10, radius=0.90)
        for v in res_c["verts"]:
            v.co.z *= 1.8

        rot_e = Euler((0.0, 0.0, math.radians(-sgn * 24.0)), "XYZ").to_matrix().to_4x4()
        bmesh.ops.transform(bm, matrix=Matrix.Translation((bx, by, bz)) @ rot_e, verts=bm.verts)
        bf_obj = create_mesh_object(f"Castorice_ButterflyEarring_{side}", bm, collection, "ear_butterfly")
        objs.append(bf_obj)

    return objs


def _build_headband(collection):
    """Build Castorice's prominent sky-blue headband with 4-petal flower, right braid twist, and side scallops."""
    objs = []
    cx, cy, cz = HEAD_CENTER.x, HEAD_CENTER.y, HEAD_CENTER.z

    # Prominent headband arching forward over the upper forehead (visible right between crown & bangs!)
    hb_pts = []
    hb_rads = []
    steps = 19
    for i in range(steps):
        t = -1.0 + 2.0 * i / (steps - 1)
        ang = t * math.radians(78.0)
        x = cx + 23.0 * math.sin(ang)
        y = cy - 17.8 * math.cos(ang) + 2.5
        z = cz + 14.5 * math.cos(ang) + 3.2
        hb_pts.append((x, y, z))
        hb_rads.append(3.6 - 0.65 * (t * t))

    band = make_sculpted_strand(
        "Castorice_Headband_Arch",
        hb_pts,
        hb_rads,
        aspect=(1.20, 0.68),
        resolution_u=14,
        collection=collection,
        color_key="headband_blue",
        min_radius_fdm=1.4,
    )
    objs.append(band)

    # Braided twist segment on the right side (proud on front-right surface of headband)
    braid_pts = [(p[0], p[1] - 1.8, p[2] - 0.6) for p in hb_pts[9:16]]
    braid_rads = [2.4, 2.7, 2.8, 2.7, 2.5, 2.2, 1.9]
    hb_braid = make_braid_along_points(
        "Castorice_Headband_BraidTwist",
        braid_pts,
        braid_rads,
        link_spacing=2.3,
        collection=collection,
        color_key="headband_blue",
    )
    if hb_braid:
        objs.append(hb_braid)

    # Crisp white 4-petal flower motif on left-center of headband (proud on front surface!)
    fl_center = Vector((cx - 4.4, cy - 17.5, cz + 15.6))
    fl_rot = Euler((math.radians(-30.0), math.radians(-10.0), math.radians(-10.0)), "XYZ").to_matrix().to_4x4()
    bm = bmesh.new()
    for k in range(4):
        ang = math.radians(45.0 + 90.0 * k)
        px = 1.95 * math.cos(ang)
        pz = 1.95 * math.sin(ang)
        res = bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=1.0)
        for v in res["verts"]:
            v.co = Vector((px + v.co.x * 1.48, v.co.y * 1.10, pz + v.co.z * 1.48))
    res_c = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=10, radius=1.05)
    for v in res_c["verts"]:
        v.co.y -= 0.55
    bmesh.ops.transform(bm, matrix=Matrix.Translation(fl_center) @ fl_rot, verts=bm.verts)
    flower = create_mesh_object("Castorice_Headband_Flower", bm, collection, "flower_white")
    objs.append(flower)

    # Side ruffled blue scallops peeking beside temple hair (kept tucked inside hair silhouette, NOT poking out back!)
    for side, sgn in (("Right", -1.0), ("Left", 1.0)):
        bm_s = bmesh.new()
        for k in range(4):
            u = k / 3.0
            sx = cx + sgn * (22.8 - 1.2 * u)
            sy = cy - 7.5 + 2.2 * u
            sz = cz + 5.0 - 4.6 * u
            res = bmesh.ops.create_uvsphere(bm_s, u_segments=14, v_segments=10, radius=1.0)
            for v in res["verts"]:
                v.co = Vector((sx + v.co.x * 2.0, sy + v.co.y * 2.2, sz + v.co.z * 2.0))
        scallop = create_mesh_object(f"Castorice_Headband_Scallop_{side}", bm_s, collection, "headband_blue")
        objs.append(scallop)

    return objs


def _build_hair_and_twintails(collection):
    """Build Castorice's lavender hair cap, tight crown arches, wispy bangs, back hair, and bow-tied tails."""
    objs = []
    cx, cy, cz = HEAD_CENTER.x, HEAD_CENTER.y, HEAD_CENTER.z

    # 1. Cranial Hair Cap (wraps back & top of skull seamlessly)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=6, use_grid_fill=True)
    for v in bm.verts:
        n = v.co.normalized()
        px = n.x * 24.4
        py = n.y * 22.8
        pz = n.z * 23.0
        # Open the front face cleanly AND leave slight front-crown recess so headband shows prominently!
        if n.y < -0.10 and n.z < 0.72:
            pull = np.clip((-n.y - 0.10) / 0.90, 0.0, 1.0) * np.clip((0.72 - n.z) / 1.25, 0.0, 1.0)
            py += pull * 16.0
            px *= 1.0 + 0.04 * pull
        if n.z > 0.65:
            dip = math.exp(-((n.x) / 0.18) ** 2) * 1.5
            pz -= dip
        v.co = Vector((cx + px, cy + 1.4 + py, cz + 1.4 + pz))
    hair_cap = create_mesh_object("Castorice_Hair_Cap", bm, collection, "hair_light")
    objs.append(hair_cap)

    # 2. Twin Parted Crown Framing Strands (sleek rounded dome hugging headband & framing cheeks!)
    for side, sgn in (("Right", -1.0), ("Left", 1.0)):
        arch_pts = [
            (cx + sgn * 1.2, cy - 5.5, cz + 21.8),
            (cx + sgn * 9.5, cy - 6.5, cz + 21.8),
            (cx + sgn * 18.8, cy - 7.0, cz + 14.5),
            (cx + sgn * 23.2, cy - 8.2, cz + 1.5),
            (cx + sgn * 21.8, cy - 9.8, cz - 12.0),
            (cx + sgn * 18.0, cy - 11.5, cz - 19.5),
        ]
        arch = make_sculpted_strand(
            f"Castorice_Hair_CrownSweep_{side}",
            arch_pts,
            radii=[3.0, 3.8, 4.1, 3.9, 3.1, 1.35],
            tilts=[0.0, sgn * 0.18, sgn * 0.28, sgn * 0.2, sgn * 0.1, 0.0],
            aspect=(1.15, 0.56),
            resolution_u=14,
            collection=collection,
            color_key="hair_light",
            min_radius_fdm=1.25,
        )
        objs.append(arch)

        # Outer side flare below elf ear (leaves space around Z = cz - 5 so elf ear tip peeks out cleanly!)
        outer_pts = [
            (cx + sgn * 19.5, cy + 4.5, cz + 8.5),
            (cx + sgn * 25.0, cy + 4.8, cz - 6.5),
            (cx + sgn * 28.8, cy + 3.2, cz - 17.5),
            (cx + sgn * 25.8, cy - 0.5, cz - 24.5),
        ]
        outer = make_sculpted_strand(
            f"Castorice_Hair_OuterFlare_{side}",
            outer_pts,
            radii=[4.2, 4.6, 3.7, 1.65],
            tilts=[sgn * 0.25, sgn * 0.35, sgn * 0.2, 0.0],
            aspect=(1.18, 0.54),
            resolution_u=12,
            collection=collection,
            color_key="hair_purple",
            min_radius_fdm=1.35,
        )
        objs.append(outer)

        # Cheek-hugging inner lock curling gracefully toward chin
        cheek_lock = make_sculpted_strand(
            f"Castorice_Hair_CheekLock_{side}",
            [
                (cx + sgn * 15.0, cy - 11.2, cz + 11.5),
                (cx + sgn * 17.8, cy - 13.8, cz + 0.5),
                (cx + sgn * 16.5, cy - 14.2, cz - 10.5),
                (cx + sgn * 12.8, cy - 13.2, cz - 17.5),
            ],
            radii=[2.9, 2.9, 2.3, 1.25],
            tilts=[sgn * 0.2, sgn * 0.25, sgn * 0.15, 0.0],
            aspect=(1.08, 0.52),
            resolution_u=12,
            collection=collection,
            color_key="hair_light",
            min_radius_fdm=1.15,
        )
        objs.append(cheek_lock)

    # 3. Pointed Layered Front Bangs (smooth monotonic sweep with crisp V-tapered tips!)
    bang_specs = [
        # (name, x_top, x_mid, x_tip, z_tip, r_root, r_mid, r_tip, y_push)
        ("Bang_Center", 0.2, -0.1, -0.4, cz - 1.0, 2.1, 2.3, 0.92, -0.2),
        ("Bang_InnerL", 4.0, 3.6, 2.9, cz + 2.2, 2.2, 2.5, 0.95, 0.0),
        ("Bang_InnerR", -3.8, -3.5, -2.8, cz + 2.2, 2.2, 2.5, 0.95, 0.0),
        ("Bang_MidL", 8.2, 9.1, 9.6, cz + 2.4, 2.4, 2.7, 1.00, -0.2),
        ("Bang_MidR", -8.0, -9.0, -9.6, cz + 2.4, 2.4, 2.7, 1.00, -0.2),
        ("Bang_SideL", 12.2, 13.8, 14.5, cz - 0.5, 2.5, 2.8, 1.05, -0.1),
        ("Bang_SideR", -12.0, -13.8, -14.5, cz - 0.5, 2.5, 2.8, 1.05, -0.1),
    ]
    for bname, xt, xm, xtip, ztip, rroot, rmid, rtip, yp in bang_specs:
        def y_forehead(px, pz):
            dx = px / 22.6
            dz = (pz - cz) / 20.4
            val = max(0.08, 1.0 - dx * dx - dz * dz)
            return cy - 20.2 * math.sqrt(val) - 0.9 + yp

        p0 = (cx + xt, y_forehead(xt, cz + 15.8) + 2.8, cz + 16.5)
        p1 = (cx + xt * 0.95, y_forehead(xt, cz + 10.5), cz + 10.5)
        p2 = (cx + xm, y_forehead(xm, cz + 5.0), cz + 5.0)
        p3 = (cx + xtip, y_forehead(xtip, ztip) + 0.15, ztip)
        strand = make_sculpted_strand(
            f"Castorice_{bname}",
            [p0, p1, p2, p3],
            radii=[rroot, rmid, rmid * 0.65, rtip],
            aspect=(0.95, 0.58),
            resolution_u=14,
            collection=collection,
            color_key="hair_light",
            min_radius_fdm=0.95,
        )
        objs.append(strand)

    # 4. Flowing Back Hair Curtain (smooth continuous drape matching crown color into coat back)
    back_angles = [-54, -36, -18, 0, 18, 36, 54]
    for idx, deg in enumerate(back_angles):
        rad = math.radians(deg)
        x0 = cx + 8.0 * math.sin(rad)
        y0 = cy + 9.0 * math.cos(rad)
        x1 = cx + 20.0 * math.sin(rad)
        y1 = cy + 20.6 * math.cos(rad)
        x2 = cx + 21.8 * math.sin(rad)
        y2 = cy + 17.5 * math.cos(rad)
        strand = make_sculpted_strand(
            f"Castorice_Hair_BackCurtain_{idx}",
            [
                (x0, y0, cz + 20.0),
                (x1, y1, cz - 2.0),
                (x2, y2, cz - 20.0),
                (x2 * 0.92 + cx * 0.08, y2 - 2.5, 42.0),
            ],
            radii=[4.2, 5.6, 5.0, 2.8],
            aspect=(1.38, 0.58),
            resolution_u=12,
            collection=collection,
            color_key="hair_light",
            min_radius_fdm=1.6,
        )
        objs.append(strand)

    # 5. Twin Long Pigtails anchored onto Display Base with Prominent White Ribbon Bows!
    left_tail_pts = [
        (cx - 17.5, cy + 11.5, cz - 14.0),
        (cx - 24.5, cy + 12.5, 46.0),
        (-23.0, 11.5, 32.0),
        (-31.5, 9.2, 20.5),
        (-35.2, 4.8, 15.6),
        (-38.5, 1.0, 11.5),
    ]
    left_tail_rads = [4.0, 3.8, 3.4, 2.8, 2.4, 3.1]
    tail_l = make_sculpted_strand(
        "Castorice_Pigtail_RightSide",
        left_tail_pts,
        left_tail_rads,
        aspect=(1.1, 0.85),
        resolution_u=16,
        collection=collection,
        color_key="hair_purple",
        min_radius_fdm=1.8,
    )
    tail_l_braid = make_braid_along_points(
        "Castorice_PigtailBraid_RightSide",
        left_tail_pts[:5],
        left_tail_rads[:5],
        link_spacing=3.4,
        collection=collection,
        color_key="hair_purple",
    )
    bow_l = make_bow(
        "Castorice_PigtailBow_RightSide",
        center=(-35.2, 2.6, 16.4),
        rotation_deg=(16.0, -10.0, -18.0),
        scale=1.78,
        collection=collection,
        color_key="ribbon_white",
    )
    objs.extend([tail_l, bow_l])
    if tail_l_braid:
        objs.append(tail_l_braid)

    right_tail_pts = [
        (cx + 17.5, cy + 11.5, cz - 14.0),
        (cx + 22.0, cy + 11.0, 44.0),
        (33.5, 10.5, 30.0),
        (36.0, 7.5, 20.5),
        (34.5, 4.0, 15.0),
        (37.5, 1.0, 11.4),
    ]
    right_tail_rads = [4.0, 3.8, 3.4, 2.8, 2.4, 3.1]
    tail_r = make_sculpted_strand(
        "Castorice_Pigtail_LeftSide",
        right_tail_pts,
        right_tail_rads,
        aspect=(1.1, 0.85),
        resolution_u=16,
        collection=collection,
        color_key="hair_purple",
        min_radius_fdm=1.8,
    )
    tail_r_braid = make_braid_along_points(
        "Castorice_PigtailBraid_LeftSide",
        right_tail_pts[:5],
        right_tail_rads[:5],
        link_spacing=3.4,
        collection=collection,
        color_key="hair_purple",
    )
    bow_r = make_bow(
        "Castorice_PigtailBow_LeftSide",
        center=(34.5, 1.8, 15.8),
        rotation_deg=(14.0, 10.0, 22.0),
        scale=1.75,
        collection=collection,
        color_key="ribbon_white",
    )
    objs.extend([tail_r, bow_r])
    if tail_r_braid:
        objs.append(tail_r_braid)

    return objs


def build_head_and_hair(root_col=None):
    """Build complete sculpted head, 3D relief face, elf ears, headband, and layered hair."""
    col = get_or_create_collection("03_Castorice_HeadHair", root_col)
    head_obj = _sculpt_chibi_head(col)
    face_objs = _build_face_relief(head_obj, col)
    ear_objs = _build_elf_ears_and_earrings(col)
    hb_objs = _build_headband(col)
    hair_objs = _build_hair_and_twintails(col)
    return [head_obj] + face_objs + ear_objs + hb_objs + hair_objs
