"""Headless Blender 4.2+ / 5.2+ acceptance test suite for CageSkin v0.2.0.

Covers Phase 1 requirements from SPEC.md section 5.2:
1. Register / unregister cycle & version (0, 2, 0) + Phase 1 properties/operators
2. Detached eyes & open-back 3D shell protection + single-island safety (with/without armature)
3. Rigid accessory uniform binding (std == 0.0, UVs bit-exact, non-deform group preserved)
4. Inter-island zero bleed (detached cloak, sword, arm/torso across 1.5 cm gap)
5. Intra-island fused-limb anti-bleed (single-sided & double-sided cape + hanging arm)
6. UV-split seam stability (glTF-style split seams not shattered, UVs 0.0 delta)
7. CAGESKIN_OT_bind_rigid_islands operator (Edit/Pose mode safety), 0 leaked proxies, EEVEE check

Run with:
    blender --background --factory-startup --python tests/test_cageskin_v02_islands_antibleed.py
"""

from __future__ import annotations

import math
import os
import statistics
import subprocess
import sys
import tempfile

import bmesh
import bpy
from mathutils import Euler, Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cageskin  # noqa: E402
from cageskin.cageskin_audit import audit_mesh, find_face_islands  # noqa: E402
from cageskin.cageskin_clean import clean_ai_mesh  # noqa: E402
from cageskin.cageskin_islands import (  # noqa: E402
    classify_islands,
    segment_mesh_islands,
)
from cageskin.cageskin_proxy_skin import proxy_skin_mesh  # noqa: E402


PASSED = 0
FAILED = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  [PASS] {name}")
    else:
        FAILED += 1
        print(f"  [FAIL] {name} :: {detail}")


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def snapshot_uvs(mesh_obj: bpy.types.Object) -> list[list[tuple[float, float]]]:
    return [
        [(round(d.uv.x, 6), round(d.uv.y, 6)) for d in layer.data]
        for layer in mesh_obj.data.uv_layers
    ]


def max_uv_delta(
    uvs_before: list[list[tuple[float, float]]],
    uvs_after: list[list[tuple[float, float]]],
) -> float:
    if len(uvs_before) != len(uvs_after):
        return math.inf
    delta = 0.0
    for layer_a, layer_b in zip(uvs_before, uvs_after):
        if len(layer_a) != len(layer_b):
            return math.inf
        for (ax, ay), (bx, by) in zip(layer_a, layer_b):
            d = max(abs(ax - bx), abs(ay - by))
            if d > delta:
                delta = d
    return delta


def make_detailed_rig(name: str = "Rig_v02", arms_down: bool = False) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(f"{name}_Data")
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    if arms_down:
        arm_l = [
            ("DEF_UpperArm.L", (0.18, 0.0, 1.35), (0.18, 0.0, 1.08), "DEF_Spine", True),
            ("DEF_Forearm.L", (0.18, 0.0, 1.08), (0.18, 0.0, 0.80), "DEF_UpperArm.L", True),
            ("DEF_UpperArm.R", (-0.18, 0.0, 1.35), (-0.18, 0.0, 1.08), "DEF_Spine", True),
            ("DEF_Forearm.R", (-0.18, 0.0, 1.08), (-0.18, 0.0, 0.80), "DEF_UpperArm.R", True),
        ]
    else:
        arm_l = [
            ("DEF_UpperArm.L", (0.22, 0.0, 1.35), (0.42, 0.0, 1.35), "DEF_Spine", True),
            ("DEF_Forearm.L", (0.42, 0.0, 1.35), (0.64, 0.0, 1.35), "DEF_UpperArm.L", True),
            ("DEF_UpperArm.R", (-0.22, 0.0, 1.35), (-0.42, 0.0, 1.35), "DEF_Spine", True),
            ("DEF_Forearm.R", (-0.42, 0.0, 1.35), (-0.64, 0.0, 1.35), "DEF_UpperArm.R", True),
        ]

    specs = [
        ("DEF_Hips", (0.0, 0.0, 0.80), (0.0, 0.0, 1.00), None, True),
        ("DEF_Spine", (0.0, 0.0, 1.00), (0.0, 0.0, 1.42), "DEF_Hips", True),
        ("DEF_Head", (0.0, 0.0, 1.42), (0.0, 0.0, 1.72), "DEF_Spine", True),
        *arm_l,
        ("DEF_Thigh.L", (0.11, 0.0, 0.78), (0.11, 0.0, 0.42), "DEF_Hips", True),
        ("DEF_Shin.L", (0.11, 0.0, 0.42), (0.11, 0.0, 0.05), "DEF_Thigh.L", True),
        ("DEF_Thigh.R", (-0.11, 0.0, 0.78), (-0.11, 0.0, 0.42), "DEF_Hips", True),
        ("DEF_Shin.R", (-0.11, 0.0, 0.42), (-0.11, 0.0, 0.05), "DEF_Thigh.R", True),
        ("CTRL_Root", (0.0, 0.0, 0.0), (0.0, 0.3, 0.0), None, False),
    ]

    created = {}
    for bname, head, tail, parent, deform in specs:
        bone = eb.new(bname)
        bone.head = Vector(head)
        bone.tail = Vector(tail)
        bone.use_deform = deform
        if parent:
            bone.parent = created[parent]
        created[bname] = bone

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _add_box(bm: bmesh.types.BMesh, center: tuple[float, float, float], dims: tuple[float, float, float], cuts: int = 2) -> list[bmesh.types.BMVert]:
    tmp = bmesh.new()
    try:
        ret = bmesh.ops.create_cube(tmp, size=1.0)
        for v in ret["verts"]:
            v.co.x = v.co.x * dims[0] + center[0]
            v.co.y = v.co.y * dims[1] + center[1]
            v.co.z = v.co.z * dims[2] + center[2]
        if cuts > 0:
            bmesh.ops.subdivide_edges(tmp, edges=list(tmp.edges), cuts=cuts, use_grid_fill=True)
        bmesh.ops.triangulate(tmp, faces=list(tmp.faces))
        tmp.verts.index_update()
        vmap: dict[int, bmesh.types.BMVert] = {}
        new_verts: list[bmesh.types.BMVert] = []
        for v in tmp.verts:
            nv = bm.verts.new(v.co)
            vmap[v.index] = nv
            new_verts.append(nv)
        for f in tmp.faces:
            bm.faces.new([vmap[v.index] for v in f.verts])
        return new_verts
    finally:
        tmp.free()


def _bridge_vert_sets(
    bm: bmesh.types.BMesh,
    verts_a: list[bmesh.types.BMVert],
    verts_b: list[bmesh.types.BMVert],
    filter_a,
    filter_b,
) -> None:
    """Connect two topological parts at an anatomical joint with quad/tri bridge faces."""
    cand_a = [v for v in verts_a if v.is_valid and filter_a(v)]
    cand_b = [v for v in verts_b if v.is_valid and filter_b(v)]
    if not cand_a or not cand_b:
        return
    best_pair = min(
        ((a, b) for a in cand_a for b in cand_b),
        key=lambda ab: (ab[0].co - ab[1].co).length_squared,
    )
    a0, b0 = best_pair
    a_neighbors = [e.other_vert(a0) for e in a0.link_edges if e.other_vert(a0) in cand_a]
    b_neighbors = [e.other_vert(b0) for e in b0.link_edges if e.other_vert(b0) in cand_b]
    a1 = a_neighbors[0] if a_neighbors else None
    b1 = b_neighbors[0] if b_neighbors else None
    if a1 is not None and b1 is not None:
        if (a0.co - b1.co).length_squared + (a1.co - b0.co).length_squared < (a0.co - b0.co).length_squared + (a1.co - b1.co).length_squared:
            b0, b1 = b1, b0
        try:
            bm.faces.new((a0, a1, b0))
        except ValueError:
            pass
        try:
            bm.faces.new((a1, b1, b0))
        except ValueError:
            pass
    elif a1 is not None:
        try:
            bm.faces.new((a0, a1, b0))
        except ValueError:
            pass
    elif b1 is not None:
        try:
            bm.faces.new((a0, b0, b1))
        except ValueError:
            pass


def _add_uv_and_mat(mesh_obj: bpy.types.Object, bm: bmesh.types.BMesh, mat_name: str = "Mat_v02") -> None:
    uv_layer = bm.loops.layers.uv.new("UVMap_Main")
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 0.5 + 0.5, lp.vert.co.z * 0.5)
    bm.to_mesh(mesh_obj.data)
    bm.free()
    mat = bpy.data.materials.new(mat_name)
    mesh_obj.data.materials.append(mat)
    mesh_obj.data.update()


def _deform_weights_for_vert(mesh_obj: bpy.types.Object, v_idx: int, deform_names: set[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    v = mesh_obj.data.vertices[v_idx]
    for g in v.groups:
        vg = mesh_obj.vertex_groups[g.group]
        if vg.name in deform_names and g.weight > 1e-6:
            out[vg.name] = float(g.weight)
    return out


def _world_bbox_diag(obj: bpy.types.Object) -> float:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    mn = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    mx = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return max((mx - mn).length, 1e-4)


def test_1_register_and_version() -> None:
    print("Suite 1: Register / Unregister & v0.2.0 Metadata")
    cageskin.register()
    check("bl_info version >= (0, 2, 0)", cageskin.bl_info.get("version", (0, 0, 0)) >= (0, 2, 0), str(cageskin.bl_info.get("version")))
    check("scene.cageskin registered", hasattr(bpy.types.Scene, "cageskin"))

    reset_scene()
    props = bpy.context.scene.cageskin
    for pname in (
        "protect_small_parts",
        "dust_volume_ratio",
        "rigid_island_mode",
        "anti_bleed",
        "anti_bleed_normal_angle",
        "anti_bleed_detour_ratio",
    ):
        check(f"property {pname} exists", hasattr(props, pname))

    check("operator bind_rigid_islands registered", hasattr(bpy.ops.cageskin, "bind_rigid_islands"))
    cageskin.unregister()
    check("scene.cageskin unregistered cleanly", not hasattr(bpy.types.Scene, "cageskin"))
    cageskin.register()


def test_2_detached_eyes_and_single_island_safety() -> None:
    print("Suite 2: Detached Eyes & Open-Back Shell Protection + Single-Island Safety")
    reset_scene()
    arm = make_detailed_rig()

    def build_highpoly_with_eyes_and_dust(name: str) -> tuple[bpy.types.Object, int, int, int]:
        mesh = bpy.data.meshes.new(f"{name}_Data")
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        bm = bmesh.new()

        # Main body > 5,000 faces (6 parts * 6 faces * 9^2 quads * 2 tris = 5,832 faces)
        parts = [
            ((0.0, 0.0, 1.12), (0.28, 0.18, 0.60)),
            ((0.0, 0.0, 1.58), (0.20, 0.20, 0.26)),
            ((0.36, 0.0, 1.35), (0.48, 0.11, 0.11)),
            ((-0.36, 0.0, 1.35), (0.48, 0.11, 0.11)),
            ((0.11, 0.0, 0.42), (0.13, 0.13, 0.76)),
            ((-0.11, 0.0, 0.42), (0.13, 0.13, 0.76)),
        ]
        for center, dims in parts:
            _add_box(bm, center, dims, cuts=8)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        body_faces = len(bm.faces)

        # Two 20-face closed icosphere eyes (< 0.1% volume, 20 faces <= 32 dust cap)
        eye_faces = 0
        for sx in (-0.05, 0.05):
            ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.025)
            for v in ret["verts"]:
                v.co += Vector((sx, -0.11, 1.60))
            eye_faces += 20

        # Open-back 3D shell (hemisphere visor/teeth cup >= 12 faces, min bbox dim > 1e-4)
        ret_shell = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.03)
        for v in ret_shell["verts"]:
            v.co += Vector((0.0, -0.12, 1.50))
        shell_verts = set(ret_shell["verts"])
        back_faces = [
            f for f in bm.faces
            if all(v in shell_verts for v in f.verts) and f.calc_center_median().y > -0.115
        ]
        if back_faces:
            bmesh.ops.delete(bm, geom=back_faces, context="FACES")
        shell_faces = sum(
            1 for f in bm.faces
            if all(v in shell_verts for v in f.verts)
        )

        # 3 real 1-face dust triangles far from bones
        for i in range(3):
            off = Vector((1.2 + i * 0.15, 0.8, 1.0))
            v1 = bm.verts.new(off)
            v2 = bm.verts.new(off + Vector((0.005, 0.0, 0.0)))
            v3 = bm.verts.new(off + Vector((0.0, 0.005, 0.0)))
            bm.faces.new((v1, v2, v3))

        _add_uv_and_mat(obj, bm, f"{name}_Mat")
        return obj, body_faces, eye_faces, shell_faces

    obj_no_arm, body_f, eye_f, shell_f = build_highpoly_with_eyes_and_dust("Char_NoArm")
    check("main body > 5,000 faces", body_f > 5000, f"body_f={body_f}")
    check("open-back 3D shell >= 12 faces", shell_f >= 12, f"shell_f={shell_f}")

    rep = audit_mesh(obj_no_arm, arm)
    check("audit detects exactly 3 dust islands", rep.dust_island_count == 3, str(rep))
    check("audit protects >= 3 small parts", rep.protected_small_count >= 3, str(rep))

    faces_before_a = len(obj_no_arm.data.polygons)
    clean_no_arm = clean_ai_mesh(obj_no_arm, armature_obj=None, remove_dust=True, protect_small_parts=True)
    faces_after_a = len(obj_no_arm.data.polygons)
    check("clean (no armature) deletes ONLY 3 dust triangles", clean_no_arm.removed_dust_islands == 3 and clean_no_arm.removed_dust_faces == 3, str(clean_no_arm))
    check("clean (no armature) keeps 100% eye & open shell faces", faces_after_a == faces_before_a - 3, f"{faces_after_a} vs {faces_before_a - 3}")

    obj_with_arm, _, _, _ = build_highpoly_with_eyes_and_dust("Char_WithArm")
    faces_before_b = len(obj_with_arm.data.polygons)
    clean_with_arm = clean_ai_mesh(obj_with_arm, armature_obj=arm, remove_dust=True, protect_small_parts=True)
    faces_after_b = len(obj_with_arm.data.polygons)
    check("clean (with armature) deletes ONLY 3 dust triangles", clean_with_arm.removed_dust_islands == 3 and clean_with_arm.removed_dust_faces == 3, str(clean_with_arm))
    check("clean (with armature) keeps 100% eye & open shell faces", faces_after_b == faces_before_b - 3, f"{faces_after_b} vs {faces_before_b - 3}")

    # Single-island safety: small 20-face single connected mesh must NEVER be deleted as dust
    single_mesh = bpy.data.meshes.new("SingleMesh_Data")
    single_obj = bpy.data.objects.new("SingleMesh", single_mesh)
    bpy.context.scene.collection.objects.link(single_obj)
    bm_s = bmesh.new()
    bmesh.ops.create_icosphere(bm_s, subdivisions=1, radius=0.05)
    bm_s.to_mesh(single_mesh)
    bm_s.free()
    single_res = clean_ai_mesh(single_obj, remove_dust=True, protect_small_parts=False)
    check("single-island mesh never deleted as dust", single_res.removed_dust_islands == 0 and len(single_obj.data.polygons) == 20, str(single_res))


def test_3_rigid_accessory_uniform_binding() -> None:
    print("Suite 3: Rigid Accessory Uniform Binding + UV / Non-Deform Preservation")
    reset_scene()
    arm = make_detailed_rig(arms_down=False)
    deform_names = {b.name for b in arm.data.bones if b.use_deform}

    mesh = bpy.data.meshes.new("Hero_Data")
    obj = bpy.data.objects.new("Hero", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()

    # Main body (connected or main torso+head+legs+left arm)
    _add_box(bm, (0.0, 0.0, 1.12), (0.28, 0.18, 0.60), cuts=3)
    _add_box(bm, (0.0, 0.0, 1.56), (0.20, 0.20, 0.24), cuts=3)
    _add_box(bm, (0.36, 0.0, 1.35), (0.48, 0.11, 0.11), cuts=3)
    _add_box(bm, (0.11, 0.0, 0.42), (0.13, 0.13, 0.76), cuts=3)
    _add_box(bm, (-0.11, 0.0, 0.42), (0.13, 0.13, 0.76), cuts=3)

    # Detached multi-bone soft right arm (spans UpperArm.R + Forearm.R -> dominant_bone_ratio < 0.75)
    soft_arm_verts = _add_box(bm, (-0.42, 0.0, 1.35), (0.44, 0.11, 0.11), cuts=4)

    # Detached Helmet above DEF_Head
    helmet_verts = _add_box(bm, (0.0, 0.0, 1.72), (0.23, 0.23, 0.12), cuts=2)

    # Detached Eyes near DEF_Head
    eye_l_ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.025)
    for v in eye_l_ret["verts"]:
        v.co += Vector((0.05, -0.13, 1.60))
    eye_r_ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.025)
    for v in eye_r_ret["verts"]:
        v.co += Vector((-0.05, -0.13, 1.60))

    # Detached Sword held near DEF_Forearm.L
    sword_hilt = _add_box(bm, (0.60, 0.0, 1.35), (0.06, 0.06, 0.18), cuts=2)
    sword_blade = _add_box(bm, (0.60, -0.12, 1.35), (0.02, 0.20, 0.04), cuts=1)
    _bridge_vert_sets(bm, sword_hilt, sword_blade, lambda v: v.co.y <= 0.0, lambda v: v.co.y >= -0.05)

    bmesh.ops.triangulate(bm, faces=list(bm.faces))

    # Tag indices via temporary coordinate lookup after to_mesh
    bm.verts.index_update()
    helmet_cos = {tuple(round(c, 5) for c in v.co) for v in helmet_verts}
    eye_l_cos = {tuple(round(c, 5) for c in v.co) for v in eye_l_ret["verts"]}
    eye_r_cos = {tuple(round(c, 5) for c in v.co) for v in eye_r_ret["verts"]}
    sword_cos = {tuple(round(c, 5) for c in v.co) for v in (sword_hilt + sword_blade)}
    soft_arm_cos = {tuple(round(c, 5) for c in v.co) for v in soft_arm_verts}

    _add_uv_and_mat(obj, bm, "Hero_Mat")

    def _find_indices(co_set: set[tuple[float, float, float]]) -> list[int]:
        return [
            v.index for v in obj.data.vertices
            if (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5)) in co_set
        ]

    helmet_idx = _find_indices(helmet_cos)
    eye_l_idx = _find_indices(eye_l_cos)
    eye_r_idx = _find_indices(eye_r_cos)
    sword_idx = _find_indices(sword_cos)
    soft_arm_idx = _find_indices(soft_arm_cos)

    # Non-deform vertex group across rigid + soft verts
    pin_vg = obj.vertex_groups.new(name="Cloth_Pin")
    pin_verts = helmet_idx[:10] + sword_idx[:8] + eye_l_idx[:5] + [0, 1, 2]
    pin_vg.add(pin_verts, 0.65, "REPLACE")

    uvs_before = snapshot_uvs(obj)
    objs_before = len(bpy.data.objects)
    meshes_before = len(bpy.data.meshes)

    res = proxy_skin_mesh(
        bpy.context,
        obj,
        arm,
        voxel_resolution=48,
        max_influences=4,
        rigid_island_mode="AUTO",
        anti_bleed=True,
    )

    uvs_after = snapshot_uvs(obj)
    check("rigid_islands_bound >= 4 (helmet, sword, 2 eyes)", res.rigid_islands_bound >= 4, str(res))
    check("0 orphans", res.qa.orphans_after == 0, str(res.qa))
    check("max_influences <= 4", res.qa.max_influences_after <= 4, str(res.qa))
    check("UVs 100% bit-exact preserved", max_uv_delta(uvs_before, uvs_after) == 0.0)
    check("0 leaked objects", len(bpy.data.objects) == objs_before)
    check("0 leaked meshes", len(bpy.data.meshes) == meshes_before)

    # Verify non-deform group Cloth_Pin preserved verbatim
    pin_after = obj.vertex_groups.get("Cloth_Pin")
    check("Cloth_Pin group preserved", pin_after is not None)
    if pin_after is not None:
        pin_ok = all(abs(pin_after.weight(vi) - 0.65) < 1e-5 for vi in pin_verts)
        check("Cloth_Pin weights exact (0.65)", pin_ok)

    # Check uniform 1.0 weight (std == 0.0) on each rigid accessory and 0.0 on all other deform bones
    for label, idxs, expected_bone in [
        ("Helmet", helmet_idx, "DEF_Head"),
        ("EyeLeft", eye_l_idx, "DEF_Head"),
        ("EyeRight", eye_r_idx, "DEF_Head"),
        ("Sword", sword_idx, "DEF_Forearm.L"),
    ]:
        weights_per_bone: dict[str, list[float]] = {}
        for vi in idxs:
            wmap = _deform_weights_for_vert(obj, vi, deform_names)
            for bname, wval in wmap.items():
                weights_per_bone.setdefault(bname, []).append(wval)
        active_bones = set(weights_per_bone.keys())
        target_ws = weights_per_bone.get(expected_bone, [])
        w_std = statistics.pstdev(target_ws) if len(target_ws) > 1 else 0.0
        w_min = min(target_ws) if target_ws else 0.0
        w_max = max(target_ws) if target_ws else 0.0
        check(
            f"{label} rigid uniform 1.0 on {expected_bone}",
            active_bones == {expected_bone}
            and len(target_ws) == len(idxs)
            and abs(w_min - 1.0) < 1e-5
            and abs(w_max - 1.0) < 1e-5
            and w_std <= 1e-6,
            f"bones={active_bones}, min={w_min}, max={w_max}, std={w_std}",
        )

    # Detached multi-bone soft right arm should still bend across UpperArm.R + Forearm.R
    soft_bones_seen: set[str] = set()
    for vi in soft_arm_idx:
        soft_bones_seen.update(_deform_weights_for_vert(obj, vi, deform_names).keys())
    check(
        "detached multi-bone arm stays soft (UpperArm.R & Forearm.R)",
        "DEF_UpperArm.R" in soft_bones_seen and "DEF_Forearm.R" in soft_bones_seen,
        f"seen={soft_bones_seen}",
    )


def test_4_inter_island_zero_bleed() -> None:
    print("Suite 4: Inter-Island Zero Bleed (1.5 cm Gaps)")
    reset_scene()
    arm = make_detailed_rig(arms_down=True)
    deform_names = {b.name for b in arm.data.bones if b.use_deform}

    mesh = bpy.data.meshes.new("InterBleed_Data")
    obj = bpy.data.objects.new("InterBleed", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()

    # Main body: torso (x in [-0.08, 0.08]) + head + legs (y in [-0.065, 0.065])
    torso_verts = _add_box(bm, (0.0, 0.0, 1.12), (0.16, 0.16, 0.60), cuts=4)
    _add_box(bm, (0.0, 0.0, 1.56), (0.20, 0.20, 0.24), cuts=3)
    _add_box(bm, (0.11, 0.0, 0.42), (0.13, 0.13, 0.76), cuts=4)
    _add_box(bm, (-0.11, 0.0, 0.42), (0.13, 0.13, 0.76), cuts=4)

    # Detached left arm hanging 1.5 cm from torso (torso x=0.08, arm x in [0.095, 0.255], gap=0.015m)
    _add_box(bm, (0.175, 0.0, 1.08), (0.16, 0.11, 0.56), cuts=4)

    # Detached sword 1.5 cm from Thigh.L (single island: hilt dense near DEF_Forearm.L bridged to blade near Thigh.L)
    sword_hilt = _add_box(bm, (0.19, -0.06, 0.94), (0.05, 0.05, 0.22), cuts=3)
    sword_blade = _add_box(bm, (0.19, -0.06, 0.70), (0.015, 0.03, 0.26), cuts=1)
    _bridge_vert_sets(bm, sword_hilt, sword_blade, lambda v: v.co.z <= 0.85, lambda v: v.co.z >= 0.80)

    # Detached upper/mid cloak 1.5 cm behind legs (single island, bbox_diag <= 0.45 * mesh_diag)
    cloak_collar = _add_box(bm, (0.0, 0.095, 1.22), (0.26, 0.03, 0.28), cuts=4)
    cloak_tail = _add_box(bm, (0.0, 0.0875, 0.90), (0.26, 0.015, 0.36), cuts=1)
    _bridge_vert_sets(bm, cloak_collar, cloak_tail, lambda v: v.co.z <= 1.10, lambda v: v.co.z >= 1.05)

    bmesh.ops.triangulate(bm, faces=list(bm.faces))

    torso_cos = {tuple(round(c, 5) for c in v.co) for v in torso_verts}
    sword_cos = {tuple(round(c, 5) for c in v.co) for v in (sword_hilt + sword_blade)}
    cloak_cos = {tuple(round(c, 5) for c in v.co) for v in (cloak_collar + cloak_tail)}

    _add_uv_and_mat(obj, bm, "InterBleed_Mat")

    def _find(co_set: set[tuple[float, float, float]]) -> list[int]:
        return [v.index for v in obj.data.vertices if (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5)) in co_set]

    torso_idx = _find(torso_cos)
    sword_idx = _find(sword_cos)
    cloak_idx = _find(cloak_cos)

    res = proxy_skin_mesh(
        bpy.context,
        obj,
        arm,
        voxel_resolution=48,  # voxel_size ~ 0.038m > 0.015m gap!
        max_influences=4,
        rigid_island_mode="AUTO",
        anti_bleed=True,
    )

    leg_bones = {"DEF_Thigh.L", "DEF_Thigh.R", "DEF_Shin.L", "DEF_Shin.R"}
    arm_bones = {"DEF_UpperArm.L", "DEF_Forearm.L", "DEF_UpperArm.R", "DEF_Forearm.R"}

    sword_leg_bleed = max(
        (w for vi in sword_idx for b, w in _deform_weights_for_vert(obj, vi, deform_names).items() if b in leg_bones),
        default=0.0,
    )
    cloak_leg_bleed = max(
        (w for vi in cloak_idx for b, w in _deform_weights_for_vert(obj, vi, deform_names).items() if b in leg_bones),
        default=0.0,
    )
    torso_arm_bleed = max(
        (w for vi in torso_idx for b, w in _deform_weights_for_vert(obj, vi, deform_names).items() if b in arm_bones),
        default=0.0,
    )

    check("0 orphans", res.qa.orphans_after == 0, str(res.qa))
    check("0 leg bleed onto detached sword (1.5 cm gap)", sword_leg_bleed <= 1e-4, f"max_bleed={sword_leg_bleed}")
    check("0 leg bleed onto detached cloak (1.5 cm gap)", cloak_leg_bleed <= 1e-4, f"max_bleed={cloak_leg_bleed}")
    check("0 arm bleed onto detached torso (1.5 cm gap)", torso_arm_bleed <= 1e-4, f"max_bleed={torso_arm_bleed}")


def _build_fused_cape_character(double_sided_cape: bool) -> tuple[bpy.types.Object, bpy.types.Object, list[int], list[int]]:
    """Build single connected mesh: torso + legs + hanging arm (1.5 cm gap) + shoulder-welded cape (1.5 cm behind legs)."""
    arm = make_detailed_rig(arms_down=True)
    mesh = bpy.data.meshes.new("FusedCape_Data")
    obj = bpy.data.objects.new("FusedCape", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()

    # Torso (x in [-0.08, 0.08], y in [-0.065, 0.065], z in [0.80, 1.42])
    torso_verts = _add_box(bm, (0.0, 0.0, 1.11), (0.16, 0.13, 0.62), cuts=5)

    # Hanging left arm (x in [0.095, 0.245], z in [0.81, 1.37] -> 1.5 cm gap from torso x=0.08)
    arm_verts = _add_box(bm, (0.17, 0.0, 1.09), (0.15, 0.10, 0.56), cuts=4)

    # Legs (y in [-0.065, 0.065], z in [0.05, 0.78])
    leg_l_verts = _add_box(bm, (0.11, 0.0, 0.415), (0.12, 0.13, 0.73), cuts=5)
    leg_r_verts = _add_box(bm, (-0.11, 0.0, 0.415), (0.12, 0.13, 0.73), cuts=5)

    # Head (z in [1.44, 1.68])
    head_verts = _add_box(bm, (0.0, 0.0, 1.56), (0.18, 0.18, 0.24), cuts=2)

    # Cape hanging down from z=1.39 to z=0.10 at y=0.082 (1.5 cm behind legs y_max=0.065!)
    if double_sided_cape:
        cape_verts = _add_box(bm, (0.0, 0.090, 0.745), (0.34, 0.020, 1.29), cuts=8)
    else:
        prev_v = set(bm.verts)
        ret_g = bmesh.ops.create_grid(bm, x_segments=10, y_segments=24, size=1.0)
        for v in ret_g["verts"]:
            v.co.x = v.co.x * 0.17
            v.co.z = (v.co.y + 1.0) * 0.5 * 1.29 + 0.10
            v.co.y = 0.082
        cape_verts = [v for v in bm.verts if v.is_valid and v not in prev_v]

    # Explicitly bridge every limb/cape to torso at its anatomical joint so island_count == 1
    _bridge_vert_sets(bm, arm_verts, torso_verts, lambda v: v.co.z >= 1.32, lambda v: v.co.z >= 1.32 and v.co.x >= 0.06)
    _bridge_vert_sets(bm, leg_l_verts, torso_verts, lambda v: v.co.z >= 0.74, lambda v: v.co.z <= 0.84 and v.co.x >= 0.02)
    _bridge_vert_sets(bm, leg_r_verts, torso_verts, lambda v: v.co.z >= 0.74, lambda v: v.co.z <= 0.84 and v.co.x <= -0.02)
    _bridge_vert_sets(bm, head_verts, torso_verts, lambda v: v.co.z <= 1.46, lambda v: v.co.z >= 1.38)
    _bridge_vert_sets(bm, cape_verts, torso_verts, lambda v: v.co.z >= 1.35 and abs(v.co.x) <= 0.10, lambda v: v.co.z >= 1.35 and v.co.y >= 0.04)

    bmesh.ops.triangulate(bm, faces=list(bm.faces))

    # Identify cape hem vertices (z < 0.45 and y > 0.072) and torso ribcage wall facing arm across 1.5 cm gap
    hem_cos = {
        (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5))
        for v in bm.verts
        if v.is_valid and v.co.z < 0.45 and v.co.y > 0.072
    }
    rib_cos = {
        (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5))
        for v in bm.verts
        if v.is_valid and 0.075 <= v.co.x <= 0.085 and -0.055 <= v.co.y <= 0.055 and 0.85 <= v.co.z <= 1.22
    }

    _add_uv_and_mat(obj, bm, "FusedCape_Mat")

    hem_idx = [
        v.index for v in obj.data.vertices
        if (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5)) in hem_cos
    ]
    rib_idx = [
        v.index for v in obj.data.vertices
        if (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5)) in rib_cos
    ]
    return obj, arm, hem_idx, rib_idx


def test_5_intra_island_fused_limb_antibleed() -> None:
    print("Suite 5: Intra-Island Fused-Limb Anti-Bleed (Single & Double-Sided Cape + Arm)")
    for variant, double_sided in [("single-sided cape", False), ("double-sided cape", True)]:
        reset_scene()
        obj, arm, hem_idx, rib_idx = _build_fused_cape_character(double_sided_cape=double_sided)
        deform_names = {b.name for b in arm.data.bones if b.use_deform}

        analysis = segment_mesh_islands(obj, arm)
        check(f"{variant}: single connected mesh (1 island)", len(analysis.islands) == 1, f"got {len(analysis.islands)}")
        check(f"{variant}: hem_idx & rib_idx populated", len(hem_idx) > 0 and len(rib_idx) > 0, f"{len(hem_idx)}, {len(rib_idx)}")

        res = proxy_skin_mesh(
            bpy.context,
            obj,
            arm,
            voxel_resolution=48,  # voxel_size ~ 0.036m > 0.015m gap, forcing proxy bridge before anti-bleed!
            max_influences=4,
            rigid_island_mode="AUTO",
            anti_bleed=True,
        )

        leg_bones = {"DEF_Thigh.L", "DEF_Thigh.R", "DEF_Shin.L", "DEF_Shin.R"}
        arm_bones = {"DEF_UpperArm.L", "DEF_Forearm.L"}

        hem_leg_bleed = max(
            (w for vi in hem_idx for b, w in _deform_weights_for_vert(obj, vi, deform_names).items() if b in leg_bones),
            default=0.0,
        )
        rib_arm_bleed = max(
            (w for vi in rib_idx for b, w in _deform_weights_for_vert(obj, vi, deform_names).items() if b in arm_bones),
            default=0.0,
        )

        # Verify normalization == 1.0 across all verts
        max_norm_err = 0.0
        for v in obj.data.vertices:
            s = sum(_deform_weights_for_vert(obj, v.index, deform_names).values())
            max_norm_err = max(max_norm_err, abs(s - 1.0))

        check(f"{variant}: 0 residual Shin/Leg bleed on cape hem", hem_leg_bleed <= 1e-4, f"max_bleed={hem_leg_bleed}")
        check(f"{variant}: 0 residual Arm bleed on torso ribcage", rib_arm_bleed <= 1e-4, f"max_bleed={rib_arm_bleed}")
        check(f"{variant}: 0 orphan verts", res.qa.orphans_after == 0, str(res.qa))
        check(f"{variant}: max influences <= 4", res.qa.max_influences_after <= 4, str(res.qa))
        check(f"{variant}: weights normalized to 1.0", max_norm_err <= 1e-4, f"max_err={max_norm_err}")

        # Verify cape hem still moves when DEF_Spine rotates!
        deps = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(deps)
        rest_hem = [eval_obj.data.vertices[vi].co.copy() for vi in hem_idx]

        pb_spine = arm.pose.bones["DEF_Spine"]
        pb_spine.rotation_mode = "XYZ"
        pb_spine.rotation_euler = Euler((math.radians(25.0), 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()

        deps = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(deps)
        cape_disp = max((eval_obj.data.vertices[vi].co - r).length for vi, r in zip(hem_idx, rest_hem))
        check(f"{variant}: cape hem deforms with Spine pose", cape_disp > 0.05, f"disp={cape_disp:.4f}")


def test_6_uv_split_seam_stability() -> None:
    print("Suite 6: UV-Split Seam Stability (glTF-style Split Edges)")
    reset_scene()
    arm = make_detailed_rig()
    deform_names = {b.name for b in arm.data.bones if b.use_deform}

    mesh = bpy.data.meshes.new("UVSplit_Data")
    obj = bpy.data.objects.new("UVSplit", mesh)
    bpy.context.scene.collection.objects.link(obj)

    bm = bmesh.new()
    # Tall cylinder spanning Hips -> Spine -> Head
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=True,
        segments=16,
        radius1=0.18,
        radius2=0.18,
        depth=1.4,
    )
    for v in bm.verts:
        v.co.z += 0.95
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=3, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))

    # Split edges along UV seams (horizontal rings + vertical seam) exactly like glTF imports
    uv_layer = bm.loops.layers.uv.new("UVMap_Split")
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 0.5 + 0.5, lp.vert.co.z * 0.5)

    seam_edges = [
        e for e in bm.edges
        if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4 or (e.verts[0].co.x > 0.16 and e.verts[1].co.x > 0.16)
    ]
    bmesh.ops.split_edges(bm, edges=seam_edges)
    raw_islands = find_face_islands(bm)

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    check("raw topological islands > 1 after UV seam split", len(raw_islands) > 1, f"got {len(raw_islands)}")

    analysis = segment_mesh_islands(obj, arm)
    classify_islands(analysis, _world_bbox_diag(obj), rigid_island_mode="AUTO")
    check("seam-welded physical island count == 1", len(analysis.islands) == 1, f"got {len(analysis.islands)}")
    check("not shattered into rigid accessories", len(analysis.rigid_accessory_ids) == 0, str(analysis.rigid_accessory_ids))

    uvs_before = snapshot_uvs(obj)
    verts_before = len(obj.data.vertices)
    res = proxy_skin_mesh(bpy.context, obj, arm, voxel_resolution=48, max_influences=4)
    uvs_after = snapshot_uvs(obj)

    check("UV-split vertex count preserved", len(obj.data.vertices) == verts_before)
    check("UVs 0.0 delta after skinning", max_uv_delta(uvs_before, uvs_after) == 0.0)
    check("0 orphans", res.qa.orphans_after == 0, str(res.qa))

    # Must deform across multiple bones (Hips, Spine, Head), not rigid 1.0
    bones_used: set[str] = set()
    for v in obj.data.vertices:
        bones_used.update(_deform_weights_for_vert(obj, v.index, deform_names).keys())
    check("soft multi-bone weights across cylinder", len(bones_used) >= 2, f"bones={bones_used}")


def eevee_engine_id() -> str:
    """EEVEE identifier exposed by this build: BLENDER_EEVEE_NEXT on 4.2, BLENDER_EEVEE on 5.x."""
    for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items:
        if "EEVEE" in item.identifier:
            return item.identifier
    return ""


def gpu_render_available() -> bool:
    """Probe one EEVEE render in a throw-away Blender process.

    Hosts without an OpenGL driver (windows-latest runners) abort while creating
    the GPU context, and an EXCEPTION_ACCESS_VIOLATION cannot be caught from
    Python, so the probe has to run out of process. CAGESKIN_GPU_RENDER=1 forces
    the render attempt, CAGESKIN_GPU_RENDER=0 skips it.
    """
    mode = os.environ.get("CAGESKIN_GPU_RENDER", "auto").strip().lower()
    if mode in {"0", "off", "no", "false"}:
        return False
    if mode in {"1", "on", "yes", "true"}:
        return True
    binary = bpy.app.binary_path
    if not binary or not os.path.isfile(binary):
        return False
    probe = (
        "import bpy, os, tempfile\n"
        "probe_scene = bpy.context.scene\n"
        "probe_scene.render.resolution_x = 16\n"
        "probe_scene.render.resolution_y = 16\n"
        "probe_scene.render.filepath = os.path.join(tempfile.gettempdir(), 'cageskin_gpu_probe.png')\n"
        "bpy.ops.render.render(write_still=True)\n"
        "print('CAGESKIN_GPU_PROBE_OK')\n"
    )
    try:
        proc = subprocess.run(
            [binary, "--background", "--factory-startup", "--python-expr", probe],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and b"CAGESKIN_GPU_PROBE_OK" in (proc.stdout or b"")


def test_7_bind_rigid_operator_and_eevee() -> None:
    print("Suite 7: CAGESKIN_OT_bind_rigid_islands (Edit/Pose Mode), Cleanup & EEVEE Check")
    reset_scene()
    arm = make_detailed_rig()
    deform_names = {b.name for b in arm.data.bones if b.use_deform}

    mesh = bpy.data.meshes.new("OpTest_Data")
    obj = bpy.data.objects.new("OpTest", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    _add_box(bm, (0.0, 0.0, 1.12), (0.28, 0.18, 0.60), cuts=3)
    _add_box(bm, (0.0, 0.0, 1.56), (0.20, 0.20, 0.24), cuts=3)
    _add_box(bm, (0.11, 0.0, 0.42), (0.13, 0.13, 0.76), cuts=3)
    _add_box(bm, (-0.11, 0.0, 0.42), (0.13, 0.13, 0.76), cuts=3)
    helmet_verts = _add_box(bm, (0.0, 0.0, 1.74), (0.22, 0.22, 0.12), cuts=2)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    helmet_cos = {tuple(round(c, 5) for c in v.co) for v in helmet_verts}
    _add_uv_and_mat(obj, bm, "OpTest_Mat")

    helmet_idx = [
        v.index for v in obj.data.vertices
        if (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5)) in helmet_cos
    ]

    # First skin with rigid_island_mode="OFF" so helmet gets mixed soft weights
    proxy_skin_mesh(bpy.context, obj, arm, voxel_resolution=40, rigid_island_mode="OFF")

    # Invoke CAGESKIN_OT_bind_rigid_islands from EDIT mode
    bpy.context.scene.cageskin.target_mesh = obj
    bpy.context.scene.cageskin.target_armature = arm
    bpy.context.scene.cageskin.rigid_island_mode = "AUTO"
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    objs_before = len(bpy.data.objects)
    meshes_before = len(bpy.data.meshes)
    ret = bpy.ops.cageskin.bind_rigid_islands()
    check("bind_rigid_islands succeeds from Edit Mode", ret == {"FINISHED"}, str(ret))
    check("0 leaked objects after operator", len(bpy.data.objects) == objs_before)
    check("0 leaked meshes after operator", len(bpy.data.meshes) == meshes_before)

    # Also test from POSE mode
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    ret_pose = bpy.ops.cageskin.bind_rigid_islands()
    check("bind_rigid_islands succeeds from Pose Mode", ret_pose == {"FINISHED"}, str(ret_pose))
    bpy.ops.object.mode_set(mode="OBJECT")

    helmet_bones = {
        b for vi in helmet_idx for b in _deform_weights_for_vert(obj, vi, deform_names).keys()
    }
    helmet_ws = [
        _deform_weights_for_vert(obj, vi, deform_names).get("DEF_Head", 0.0)
        for vi in helmet_idx
    ]
    check(
        "operator binds helmet uniformly to DEF_Head (1.0)",
        helmet_bones == {"DEF_Head"} and all(abs(w - 1.0) < 1e-5 for w in helmet_ws),
        f"bones={helmet_bones}, min={min(helmet_ws) if helmet_ws else 0}",
    )

    # EEVEE visual render smoke check (identifier and GPU availability vary per host)
    scene = bpy.context.scene
    engine = eevee_engine_id()
    if not engine or not gpu_render_available():
        print(f"SKIP: EEVEE render not available on this host (engine={engine or 'none'})")
        return
    scene.render.engine = engine
    scene.render.resolution_x = 320
    scene.render.resolution_y = 320
    cam_data = bpy.data.cameras.new("Cam")
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.4, -2.8, 1.05))
    cam_obj.rotation_euler = (Vector((0.0, 0.0, 0.95)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj
    light_data = bpy.data.lights.new("Sun", type="SUN")
    light_obj = bpy.data.objects.new("Sun", light_data)
    scene.collection.objects.link(light_obj)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_png = os.path.join(tmpdir, "cageskin_v02_check.png")
        scene.render.filepath = out_png
        bpy.ops.render.render(write_still=True)
        check("EEVEE render saved", os.path.exists(out_png) and os.path.getsize(out_png) > 1000)


def test_8_tiny_scale_boost_origin_offset_regression() -> None:
    print("Suite 8: Tiny-Scale Boost Origin-Offset Regression (mesh_diag < 0.3)")
    reset_scene()

    arm_data = bpy.data.armatures.new("TinyRig_Data")
    arm = bpy.data.objects.new("TinyRig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    b_spine = eb.new("DEF_Spine")
    b_spine.head = Vector((0.0, 0.0, 0.0))
    b_spine.tail = Vector((0.0, 0.0, 0.1))
    b_spine.use_deform = True
    b_head = eb.new("DEF_Head")
    b_head.head = Vector((0.0, 0.0, 0.1))
    b_head.tail = Vector((0.0, 0.0, 0.2))
    b_head.use_deform = True
    b_head.parent = b_spine
    bpy.ops.object.mode_set(mode="OBJECT")

    # 0.08m radius icosphere (subdivisions=3 -> 162 verts, mesh_diag ~ 0.16 < 0.3)
    # Local vertices centered at (0,0,0), object offset at location=(0,0,0.10)
    mesh = bpy.data.meshes.new("TinySphere_Data")
    obj = bpy.data.objects.new("TinySphere", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.08)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector((0.0, 0.0, 0.10))
    bpy.context.view_layer.update()

    res = proxy_skin_mesh(bpy.context, obj, arm, voxel_resolution=48, max_influences=4)

    vg_head = obj.vertex_groups.get("DEF_Head")
    head_weighted_count = 0
    if vg_head is not None:
        gid = vg_head.index
        head_weighted_count = sum(
            1 for v in obj.data.vertices
            if any(g.group == gid and g.weight > 1e-4 for g in v.groups)
        )

    check("tiny-scale boost: 0 orphans", res.qa.orphans_after == 0, str(res.qa))
    check("tiny-scale boost: max_influences <= 4", res.qa.max_influences_after <= 4, str(res.qa))
    check("tiny-scale boost: DEF_Head weighted verts > 50", head_weighted_count > 50, f"got {head_weighted_count}")
    check("tiny-scale boost: object location preserved", (obj.location - Vector((0.0, 0.0, 0.10))).length < 1e-5, str(obj.location))


def main() -> int:
    test_1_register_and_version()
    test_2_detached_eyes_and_single_island_safety()
    test_3_rigid_accessory_uniform_binding()
    test_4_inter_island_zero_bleed()
    test_5_intra_island_fused_limb_antibleed()
    test_6_uv_split_seam_stability()
    test_7_bind_rigid_operator_and_eevee()
    test_8_tiny_scale_boost_origin_offset_regression()

    total = PASSED + FAILED
    print(f"\nRISULTATO passati={PASSED} falliti={FAILED} totale={total}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
