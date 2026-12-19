"""Shared Blender 4.5 geometry, material, curve-strand, conformal relief, and manifold check utilities."""

import math
import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree


# Reference-accurate RGBA palette (used for inspection renders and colored .blend)
PALETTE = {
    "skin": (1.00, 0.84, 0.77, 1.0),
    "blush": (0.98, 0.67, 0.67, 1.0),
    "hair_light": (0.87, 0.78, 0.95, 1.0),
    "hair_purple": (0.68, 0.48, 0.84, 1.0),
    "hair_deep": (0.48, 0.31, 0.68, 1.0),
    "headband_blue": (0.56, 0.68, 0.91, 1.0),
    "flower_white": (0.98, 0.98, 1.00, 1.0),
    "eye_dark": (0.19, 0.11, 0.22, 1.0),
    "eye_violet": (0.67, 0.24, 0.92, 1.0),
    "eye_glow": (0.92, 0.62, 1.00, 1.0),
    "eye_white": (1.00, 1.00, 1.00, 1.0),
    "ear_butterfly": (0.62, 0.76, 0.96, 1.0),
    "coat_beige": (0.82, 0.76, 0.69, 1.0),
    "coat_trim": (0.68, 0.60, 0.52, 1.0),
    "sweater_white": (0.95, 0.95, 0.97, 1.0),
    "scarf_blue": (0.53, 0.66, 0.89, 1.0),
    "skirt_navy": (0.20, 0.22, 0.33, 1.0),
    "bag_royal": (0.12, 0.21, 0.52, 1.0),
    "gem_blue": (0.30, 0.55, 0.98, 1.0),
    "gold": (0.86, 0.69, 0.31, 1.0),
    "ribbon_white": (0.94, 0.95, 0.98, 1.0),
    "sock_white": (0.93, 0.92, 0.96, 1.0),
    "shoe_grey": (0.58, 0.58, 0.63, 1.0),
    "creature_lavender": (0.76, 0.65, 0.90, 1.0),
    "creature_fluff": (0.89, 0.84, 0.96, 1.0),
    "creature_horn": (0.85, 0.72, 0.58, 1.0),
    "creature_paw": (0.39, 0.27, 0.52, 1.0),
    "cup_blue": (0.10, 0.28, 0.64, 1.0),
    "cup_lid": (0.95, 0.96, 0.98, 1.0),
    "base_cloud": (0.91, 0.89, 0.96, 1.0),
    "base_trim": (0.68, 0.62, 0.84, 1.0),
    "clay": (0.82, 0.81, 0.84, 1.0),
}


def reset_scene_mm():
    """Reset Blender scene cleanly and configure millimeter units (1 BU = 1 mm)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001
    scene.unit_settings.length_unit = "MILLIMETERS"
    return scene


def get_or_create_collection(name, parent=None):
    """Return an existing collection or link a new one under parent/scene root."""
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def get_material(name, roughness=0.55, metallic=0.0):
    """Create or reuse a simple Principled BSDF material from PALETTE."""
    mat_name = f"Mat_{name}"
    if mat_name in bpy.data.materials:
        return bpy.data.materials[mat_name]
    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    rgba = PALETTE.get(name, (0.8, 0.8, 0.8, 1.0))
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def assign_material(obj, color_key, roughness=0.55, metallic=0.0):
    """Assign a palette material to a mesh or curve object."""
    mat = get_material(color_key, roughness=roughness, metallic=metallic)
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)
    return obj


def link_object(obj, collection=None):
    """Link object exclusively into target collection."""
    target = collection or bpy.context.scene.collection
    if obj.name not in target.objects:
        target.objects.link(obj)
    for col in list(obj.users_collection):
        if col != target:
            col.objects.unlink(obj)
    return obj


def set_smooth_shading(obj, auto_smooth_deg=None):
    """Apply smooth shading to all faces of a mesh."""
    if obj.type != "MESH":
        return
    for poly in obj.data.polygons:
        poly.use_smooth = True


def apply_modifiers(obj):
    """Apply all modifiers on a mesh object cleanly using depsgraph evaluation."""
    if obj.type != "MESH" or not obj.modifiers:
        return obj
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    new_mesh = bpy.data.meshes.new_from_object(eval_obj)
    old_mesh = obj.data
    obj.modifiers.clear()
    obj.data = new_mesh
    if old_mesh.users == 0:
        bpy.data.meshes.remove(old_mesh)
    return obj


def add_subsurf(obj, levels=2, apply_now=False):
    """Add Subdivision Surface modifier."""
    mod = obj.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    if apply_now:
        apply_modifiers(obj)
    return obj


def add_bevel(obj, width=0.5, segments=2, angle_limit_deg=35.0, apply_now=False):
    """Add Bevel modifier with clamp overlap for crisp printable edges."""
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle_limit_deg)
    mod.use_clamp_overlap = True
    if apply_now:
        apply_modifiers(obj)
    return obj


def create_mesh_object(name, bm, collection=None, color_key="clay", smooth=True):
    """Create a mesh object from a BMesh, recompute normals, and link it."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    link_object(obj, collection)
    if smooth:
        set_smooth_shading(obj)
    assign_material(obj, color_key)
    return obj


def make_uv_sphere(name, location=(0, 0, 0), radii=(10, 10, 10),
                   segments=32, rings=20, collection=None, color_key="clay"):
    """Create an ellipsoid UV sphere."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings, radius=1.0)
    for v in bm.verts:
        v.co.x *= radii[0]
        v.co.y *= radii[1]
        v.co.z *= radii[2]
    obj = create_mesh_object(name, bm, collection, color_key)
    obj.location = location
    return obj


def make_quad_sphere(name, location=(0, 0, 0), radii=(10, 10, 10),
                     cuts=4, collection=None, color_key="clay"):
    """Create a smooth quad-topology sphere (subdivided cube projected to sphere)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=cuts, use_grid_fill=True)
    for v in bm.verts:
        n = v.co.normalized()
        v.co = Vector((n.x * radii[0], n.y * radii[1], n.z * radii[2]))
    obj = create_mesh_object(name, bm, collection, color_key)
    obj.location = location
    return obj


def make_capsule(name, p0, p1, r0=2.0, r1=2.0, segments=24, rings=10,
                 collection=None, color_key="clay"):
    """Create a smooth tapered capsule connecting p0 to p1 with spherical end caps."""
    p0 = Vector(p0)
    p1 = Vector(p1)
    axis = p1 - p0
    length = axis.length
    if length < 1e-4:
        return make_uv_sphere(name, p0, (r0, r0, r0), collection=collection, color_key=color_key)

    z_dir = axis.normalized()
    up = Vector((0, 0, 1)) if abs(z_dir.z) < 0.95 else Vector((1, 0, 0))
    x_dir = up.cross(z_dir).normalized()
    y_dir = z_dir.cross(x_dir).normalized()
    rot = Matrix((x_dir, y_dir, z_dir)).transposed()

    bm = bmesh.new()
    ring_verts = []
    # Bottom hemisphere + shaft + top hemisphere
    cap_steps = max(4, rings // 2)
    # Bottom pole
    v_bot = bm.verts.new(p0 - z_dir * r0)

    for i in range(1, cap_steps + 1):
        ang = -math.pi / 2.0 + (math.pi / 2.0) * (i / cap_steps)
        rad = r0 * math.cos(ang)
        z_off = r0 * math.sin(ang)
        ring = []
        for s in range(segments):
            th = 2.0 * math.pi * s / segments
            pt = p0 + rot @ Vector((rad * math.cos(th), rad * math.sin(th), z_off))
            ring.append(bm.verts.new(pt))
        ring_verts.append(ring)

    shaft_steps = max(2, rings // 2)
    for i in range(1, shaft_steps):
        t = i / shaft_steps
        c = p0.lerp(p1, t)
        rad = r0 + (r1 - r0) * t
        ring = []
        for s in range(segments):
            th = 2.0 * math.pi * s / segments
            pt = c + rot @ Vector((rad * math.cos(th), rad * math.sin(th), 0.0))
            ring.append(bm.verts.new(pt))
        ring_verts.append(ring)

    for i in range(0, cap_steps):
        ang = (math.pi / 2.0) * (i / cap_steps)
        rad = r1 * math.cos(ang)
        z_off = r1 * math.sin(ang)
        ring = []
        for s in range(segments):
            th = 2.0 * math.pi * s / segments
            pt = p1 + rot @ Vector((rad * math.cos(th), rad * math.sin(th), z_off))
            ring.append(bm.verts.new(pt))
        ring_verts.append(ring)

    v_top = bm.verts.new(p1 + z_dir * r1)

    # Stitch faces
    first_ring = ring_verts[0]
    for s in range(segments):
        s_next = (s + 1) % segments
        bm.faces.new((v_bot, first_ring[s_next], first_ring[s]))

    for idx in range(len(ring_verts) - 1):
        r_a = ring_verts[idx]
        r_b = ring_verts[idx + 1]
        for s in range(segments):
            s_next = (s + 1) % segments
            bm.faces.new((r_a[s], r_a[s_next], r_b[s_next], r_b[s]))

    last_ring = ring_verts[-1]
    for s in range(segments):
        s_next = (s + 1) % segments
        bm.faces.new((last_ring[s], last_ring[s_next], v_top))

    return create_mesh_object(name, bm, collection, color_key)


def make_almond_profile_curve(name="Profile_Almond", width=1.0, thickness=0.55,
                              ridge=0.18, collection=None):
    """Create a sculpted almond/lens cross-section curve for anime hair strands."""
    curve_data = bpy.data.curves.new(name, type="CURVE")
    curve_data.dimensions = "2D"
    spline = curve_data.splines.new("BEZIER")
    pts = [
        (-width, 0.0),
        (0.0, thickness),
        (width, 0.0),
        (0.0, -thickness * (1.0 - ridge)),
    ]
    spline.bezier_points.add(len(pts) - 1)
    for i, (x, y) in enumerate(pts):
        bp = spline.bezier_points[i]
        bp.co = (x, y, 0.0)
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    spline.use_cyclic_u = True
    curve_data.resolution_u = 6
    obj = bpy.data.objects.new(name, curve_data)
    if collection:
        link_object(obj, collection)
    return obj


def make_sculpted_strand(
    name,
    points,
    radii,
    tilts=None,
    aspect=(1.0, 0.52),
    resolution_u=12,
    collection=None,
    color_key="hair_purple",
    min_radius_fdm=0.85,
):
    """Sweep a solid, closed, FDM-safe almond-profile hair/ribbon strand along 3D points."""
    assert len(points) == len(radii) and len(points) >= 2
    pts = [Vector(p) for p in points]
    rads = [max(float(r), min_radius_fdm) for r in radii]
    if tilts is None:
        tilts = [0.0] * len(pts)

    # Build interpolated dense spine via Catmull-Rom / quadratic-like smoothing
    dense_pts = []
    dense_rads = []
    dense_tilts = []
    sub_steps = max(4, resolution_u // 2)
    n = len(pts)

    def catmull(a, b, c, d, t):
        t2 = t * t
        t3 = t2 * t
        return 0.5 * (
            (2.0 * b)
            + (-a + c) * t
            + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
            + (-a + 3.0 * b - 3.0 * c + d) * t3
        )

    for i in range(n - 1):
        p_prev = pts[max(0, i - 1)]
        p_curr = pts[i]
        p_next = pts[i + 1]
        p_next2 = pts[min(n - 1, i + 2)]
        r_prev = rads[max(0, i - 1)]
        r_curr = rads[i]
        r_next = rads[i + 1]
        r_next2 = rads[min(n - 1, i + 2)]
        t_curr = tilts[i]
        t_next = tilts[i + 1]

        steps = sub_steps if i < n - 2 else sub_steps + 1
        for s in range(steps):
            u = s / sub_steps
            pt = catmull(p_prev, p_curr, p_next, p_next2, u)
            rad = max(min_radius_fdm * 0.85, catmull(r_prev, r_curr, r_next, r_next2, u))
            tl = t_curr + (t_next - t_curr) * u
            dense_pts.append(pt)
            dense_rads.append(rad)
            dense_tilts.append(tl)

    # Construct almond cross-section ring in 2D
    ring_n = 14
    profile_2d = []
    wx, wy = aspect
    for k in range(ring_n):
        ang = 2.0 * math.pi * k / ring_n
        cx = math.cos(ang)
        cy = math.sin(ang)
        # Slight crisp ridge on front (+y) and softer back (-y)
        pinch = 1.0 - 0.18 * (cx * cx)
        px = cx * wx
        py = cy * wy * pinch
        profile_2d.append((px, py))

    # Build sweep mesh with parallel transport frames + smooth spherical end caps
    bm = bmesh.new()
    rings = []
    tangents = []
    m = len(dense_pts)
    for i in range(m):
        if i == 0:
            tan = (dense_pts[1] - dense_pts[0]).normalized()
        elif i == m - 1:
            tan = (dense_pts[-1] - dense_pts[-2]).normalized()
        else:
            tan = (dense_pts[i + 1] - dense_pts[i - 1]).normalized()
        tangents.append(tan)

    # Initial frame aligned so local +Y faces roughly outward (-Y front or radial)
    t0 = tangents[0]
    ref = Vector((0, -1, 0)) if abs(t0.dot(Vector((0, -1, 0)))) < 0.9 else Vector((1, 0, 0))
    norm = (ref - t0 * ref.dot(t0)).normalized()
    binorm = t0.cross(norm).normalized()

    frames = []
    for i in range(m):
        ti = tangents[i]
        if i > 0:
            rot_q = tangents[i - 1].rotation_difference(ti)
            norm = (rot_q @ norm).normalized()
            binorm = ti.cross(norm).normalized()
        frames.append((ti, binorm, norm))

    # Start hemispherical cap
    p_start = dense_pts[0]
    t_s, b_s, n_s = frames[0]
    r_s = dense_rads[0]
    rot_s = Matrix.Rotation(dense_tilts[0], 3, t_s)
    b_sr = rot_s @ b_s
    n_sr = rot_s @ n_s
    v_start_pole = bm.verts.new(p_start - t_s * (r_s * min(wx, wy) * 0.75))

    start_cap_ring = []
    for px, py in profile_2d:
        pt = p_start - t_s * (r_s * 0.35 * min(wx, wy)) + b_sr * (px * r_s * 0.65) + n_sr * (py * r_s * 0.65)
        start_cap_ring.append(bm.verts.new(pt))
    rings.append(start_cap_ring)

    # Main body rings
    for i in range(m):
        pt_c = dense_pts[i]
        t_i, b_i, n_i = frames[i]
        r_i = dense_rads[i]
        rot_i = Matrix.Rotation(dense_tilts[i], 3, t_i)
        b_ir = rot_i @ b_i
        n_ir = rot_i @ n_i
        ring = []
        for px, py in profile_2d:
            v_pos = pt_c + b_ir * (px * r_i) + n_ir * (py * r_i)
            ring.append(bm.verts.new(v_pos))
        rings.append(ring)

    # End hemispherical cap (rounded FDM-safe tip)
    p_end = dense_pts[-1]
    t_e, b_e, n_e = frames[-1]
    r_e = dense_rads[-1]
    rot_e = Matrix.Rotation(dense_tilts[-1], 3, t_e)
    b_er = rot_e @ b_e
    n_er = rot_e @ n_e
    end_cap_ring = []
    for px, py in profile_2d:
        pt = p_end + t_e * (r_e * 0.45 * min(wx, wy)) + b_er * (px * r_e * 0.60) + n_er * (py * r_e * 0.60)
        end_cap_ring.append(bm.verts.new(pt))
    rings.append(end_cap_ring)
    v_end_pole = bm.verts.new(p_end + t_e * (r_e * min(wx, wy) * 0.85))

    # Stitch cap + rings
    r0 = rings[0]
    for k in range(ring_n):
        kn = (k + 1) % ring_n
        bm.faces.new((v_start_pole, r0[kn], r0[k]))

    for idx in range(len(rings) - 1):
        ra = rings[idx]
        rb = rings[idx + 1]
        for k in range(ring_n):
            kn = (k + 1) % ring_n
            bm.faces.new((ra[k], ra[kn], rb[kn], rb[k]))

    rl = rings[-1]
    for k in range(ring_n):
        kn = (k + 1) % ring_n
        bm.faces.new((rl[k], rl[kn], v_end_pole))

    return create_mesh_object(name, bm, collection, color_key)


def make_braid_along_points(
    name,
    points,
    radii,
    link_spacing=3.0,
    collection=None,
    color_key="hair_purple",
):
    """Generate a solid chain of overlapping angled braid plait lobes along a curve."""
    pts = [Vector(p) for p in points]
    # Compute cumulative arc length
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + (pts[i] - pts[i - 1]).length)
    total_len = cum[-1]
    if total_len < 1.0:
        return None

    num_links = max(4, int(total_len / link_spacing))
    bm = bmesh.new()

    def sample_at(s_val):
        s_val = max(0.0, min(total_len, s_val))
        for i in range(len(pts) - 1):
            if cum[i] <= s_val <= cum[i + 1]:
                seg = cum[i + 1] - cum[i]
                t = (s_val - cum[i]) / seg if seg > 1e-5 else 0.0
                pos = pts[i].lerp(pts[i + 1], t)
                rad = radii[i] + (radii[i + 1] - radii[i]) * t
                tan = (pts[i + 1] - pts[i]).normalized()
                return pos, rad, tan
        tan = (pts[-1] - pts[-2]).normalized()
        return pts[-1], radii[-1], tan

    # Create a single central core spine + alternating left/right plait lobes
    for idx in range(num_links):
        s = (idx + 0.5) * total_len / num_links
        pos, rad, tan = sample_at(s)
        up = Vector((0, -1, 0)) if abs(tan.y) < 0.9 else Vector((1, 0, 0))
        side = tan.cross(up).normalized()
        fwd = side.cross(tan).normalized()

        sign = 1.0 if idx % 2 == 0 else -1.0
        lobe_center = pos + side * (sign * rad * 0.42)
        rot_m = Matrix((side, fwd, tan)).transposed()
        tilt = Matrix.Rotation(sign * math.radians(32.0), 3, fwd)
        xform = Matrix.Translation(lobe_center) @ (rot_m @ tilt).to_4x4()

        # Squashed ellipsoid lobe
        res = bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=1.0)
        for v in res["verts"]:
            v.co.x *= rad * 0.72
            v.co.y *= rad * 0.62
            v.co.z *= rad * 1.15
            v.co = xform @ v.co

    return create_mesh_object(name, bm, collection, color_key)


def make_bow(name, center, rotation_deg=(0, 0, 0), scale=1.0,
             collection=None, color_key="ribbon_white"):
    """Build a crisp FDM-safe sculpted 3D ribbon bow (left/right loops + knot + two tails)."""
    bm = bmesh.new()

    def add_loop(sign):
        # Torus-like pinched bow loop
        u_seg, v_seg = 16, 12
        verts = []
        for iu in range(u_seg):
            u = 2.0 * math.pi * iu / u_seg
            # Teardrop loop centerline
            cx = sign * (1.2 + 2.6 * (0.5 - 0.5 * math.cos(u)))
            cz = 1.45 * math.sin(u) * (0.45 + 0.55 * (0.5 - 0.5 * math.cos(u)))
            cy = 0.35 * math.sin(u)
            ring = []
            for iv in range(v_seg):
                v = 2.0 * math.pi * iv / v_seg
                r_ribbon = 0.85 * (0.55 + 0.45 * (0.5 - 0.5 * math.cos(u)))
                dy = math.cos(v) * r_ribbon * 0.72
                dz = math.sin(v) * r_ribbon * 1.05
                ring.append(bm.verts.new(Vector((cx, cy + dy, cz + dz))))
            verts.append(ring)
        for iu in range(u_seg):
            iun = (iu + 1) % u_seg
            for iv in range(v_seg):
                ivn = (iv + 1) % v_seg
                bm.faces.new((verts[iu][iv], verts[iun][iv], verts[iun][ivn], verts[iu][ivn]))

    add_loop(-1.0)
    add_loop(1.0)

    # Center knot
    res = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=1.0)
    for v in res["verts"]:
        v.co.x *= 1.35
        v.co.y *= 1.05
        v.co.z *= 1.25

    # Two ribbon tails hanging down
    for sign in (-1.0, 1.0):
        res_t = bmesh.ops.create_cube(bm, size=1.0)
        for v in res_t["verts"]:
            # Taper wider at bottom, flared out
            t = 0.5 - v.co.z  # 0 top -> 1 bottom
            v.co.x = v.co.x * (0.75 + 0.65 * t) + sign * (0.6 + 1.4 * t)
            v.co.y = v.co.y * 0.85 - 0.15 * t
            v.co.z = -0.3 - 3.6 * t
        bmesh.ops.subdivide_edges(
            bm,
            edges=[e for e in bm.edges if all(vert in res_t["verts"] for vert in e.verts)],
            cuts=1,
            use_grid_fill=True,
        )

    rot_m = Euler([math.radians(a) for a in rotation_deg], "XYZ").to_matrix().to_4x4()
    xform = Matrix.Translation(Vector(center)) @ rot_m @ Matrix.Scale(scale, 4)
    bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
    return create_mesh_object(name, bm, collection, color_key)


def project_relief_onto_mesh(
    name,
    target_obj,
    uv_or_xy_points,
    thickness=0.8,
    inset=0.25,
    projection_dir=(0.0, 1.0, 0.0),
    ray_origin_offset=35.0,
    closed_fill=True,
    strip_half_width=0.65,
    collection=None,
    color_key="eye_dark",
):
    """
    Project a closed polygon or open stroke along projection_dir onto target_obj's surface,
    returning a conformal, solid, watertight 3D relief badge/line embedded by `inset` mm
    and protruding by `thickness` mm along local surface normals!
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_target = target_obj.evaluated_get(depsgraph)
    bvh = BVHTree.FromObject(eval_target, depsgraph)
    inv_mat = target_obj.matrix_world.inverted()
    world_mat = target_obj.matrix_world
    norm_mat = world_mat.to_3x3().inverted().transposed()
    ray_d_world = Vector(projection_dir).normalized()

    def hit_surface(pt_world):
        orig_w = Vector(pt_world) - ray_d_world * ray_origin_offset
        orig_l = inv_mat @ orig_w
        dir_l = (inv_mat.to_3x3() @ ray_d_world).normalized()
        loc_l, norm_l, _idx, _dist = bvh.ray_cast(orig_l, dir_l, ray_origin_offset * 3.0)
        if loc_l is None:
            loc_l, norm_l, _idx, _dist = bvh.find_nearest(inv_mat @ Vector(pt_world))
        loc_w = world_mat @ loc_l
        norm_w = (norm_mat @ norm_l).normalized()
        # Ensure normal faces opposite ray_dir (outward toward viewer)
        if norm_w.dot(-ray_d_world) < 0:
            norm_w = -norm_w
        return loc_w, norm_w

    bm = bmesh.new()

    if closed_fill:
        pts_3d = [Vector(p) for p in uv_or_xy_points]
        # Resample + centroid fan for smooth curved conformity
        center_in = sum(pts_3d, Vector((0, 0, 0))) / len(pts_3d)
        c_loc, c_norm = hit_surface(center_in)

        outer_bot = []
        outer_top = []
        mid_bot = []
        mid_top = []
        for p in pts_3d:
            loc, norm = hit_surface(p)
            outer_bot.append(bm.verts.new(loc - norm * inset))
            outer_top.append(bm.verts.new(loc + norm * thickness))
            mid_p = p.lerp(center_in, 0.45)
            mloc, mnorm = hit_surface(mid_p)
            mid_bot.append(bm.verts.new(mloc - mnorm * inset))
            mid_top.append(bm.verts.new(mloc + mnorm * thickness))

        vc_bot = bm.verts.new(c_loc - c_norm * inset)
        vc_top = bm.verts.new(c_loc + c_norm * thickness)

        n = len(pts_3d)
        for i in range(n):
            inext = (i + 1) % n
            # Top cap
            bm.faces.new((vc_top, mid_top[i], mid_top[inext]))
            bm.faces.new((mid_top[i], outer_top[i], outer_top[inext], mid_top[inext]))
            # Bottom cap
            bm.faces.new((vc_bot, mid_bot[inext], mid_bot[i]))
            bm.faces.new((mid_bot[i], mid_bot[inext], outer_bot[inext], outer_bot[i]))
            # Outer side wall
            bm.faces.new((outer_bot[i], outer_bot[inext], outer_top[inext], outer_top[i]))
    else:
        # Open stroke ribbon with rounded ends
        pts = [Vector(p) for p in uv_or_xy_points]
        n = len(pts)
        top_l, top_r, bot_l, bot_r = [], [], [], []
        for i, p in enumerate(pts):
            loc, norm = hit_surface(p)
            if i == 0:
                tan = (pts[1] - pts[0]).normalized()
            elif i == n - 1:
                tan = (pts[-1] - pts[-2]).normalized()
            else:
                tan = (pts[i + 1] - pts[i - 1]).normalized()
            side = tan.cross(norm).normalized()
            w = strip_half_width
            if i == 0 or i == n - 1:
                w *= 0.55
            for sign, b_list, t_list in ((-1.0, bot_l, top_l), (1.0, bot_r, top_r)):
                p_edge = loc + side * (sign * w)
                eloc, enorm = hit_surface(p_edge)
                b_list.append(bm.verts.new(eloc - enorm * inset))
                t_list.append(bm.verts.new(eloc + enorm * thickness))

        for i in range(n - 1):
            bm.faces.new((top_l[i], top_r[i], top_r[i + 1], top_l[i + 1]))
            bm.faces.new((bot_r[i], bot_l[i], bot_l[i + 1], bot_r[i + 1]))
            bm.faces.new((bot_l[i], top_l[i], top_l[i + 1], bot_l[i + 1]))
            bm.faces.new((top_r[i], bot_r[i], bot_r[i + 1], top_r[i + 1]))
        bm.faces.new((bot_l[0], bot_r[0], top_r[0], top_l[0]))
        bm.faces.new((top_l[-1], top_r[-1], bot_r[-1], bot_l[-1]))

    return create_mesh_object(name, bm, collection, color_key)


def analyze_manifold(obj):
    """Audit mesh watertightness, connected components, volume, and bounding box."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()

    non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold)
    boundary_edges = sum(1 for e in bm.edges if e.is_boundary)
    wire_edges = sum(1 for e in bm.edges if e.is_wire)
    degenerate_faces = sum(1 for f in bm.faces if f.calc_area() < 1e-8)
    volume_mm3 = bm.calc_volume(signed=True)

    # Connected components via BFS on vertices
    visited = set()
    islands = 0
    for v in bm.verts:
        if v.index in visited:
            continue
        islands += 1
        stack = [v]
        visited.add(v.index)
        while stack:
            curr = stack.pop()
            for e in curr.link_edges:
                other = e.other_vert(curr)
                if other.index not in visited:
                    visited.add(other.index)
                    stack.append(other)

    zs = [v.co.z for v in bm.verts]
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    report = {
        "verts": len(bm.verts),
        "faces": len(bm.faces),
        "non_manifold_edges": non_manifold_edges,
        "boundary_edges": boundary_edges,
        "wire_edges": wire_edges,
        "degenerate_faces": degenerate_faces,
        "islands": islands,
        "volume_cm3": round(volume_mm3 / 1000.0, 2),
        "bbox_x": (round(min(xs), 2), round(max(xs), 2)),
        "bbox_y": (round(min(ys), 2), round(max(ys), 2)),
        "bbox_z": (round(min(zs), 2), round(max(zs), 2)),
        "height_mm": round(max(zs) - min(zs), 2),
    }
    bm.free()
    return report
