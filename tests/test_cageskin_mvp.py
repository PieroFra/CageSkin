"""Headless Blender 5.2+ test suite for CageSkin MVP.

Run with:
    blender --background --factory-startup --python tests/test_cageskin_mvp.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import bmesh
import bpy
from mathutils import Euler, Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cageskin  # noqa: E402
from cageskin.cageskin_audit import audit_mesh  # noqa: E402
from cageskin.cageskin_clean import clean_ai_mesh  # noqa: E402
from cageskin.cageskin_proxy_skin import proxy_skin_mesh  # noqa: E402
from cageskin.cageskin_weight_qa import run_weight_qa  # noqa: E402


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


def make_humanoid_armature(name: str = "TestRig", scale: float = 1.0) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(f"{name}_Data")
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)

    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    specs = [
        ("Hips", (0.0, 0.0, 0.8), (0.0, 0.0, 1.0), None),
        ("Spine", (0.0, 0.0, 1.0), (0.0, 0.0, 1.4), "Hips"),
        ("Head", (0.0, 0.0, 1.4), (0.0, 0.0, 1.7), "Spine"),
        ("Arm.L", (0.12, 0.0, 1.35), (0.55, 0.0, 1.35), "Spine"),
        ("Arm.R", (-0.12, 0.0, 1.35), (-0.55, 0.0, 1.35), "Spine"),
        ("Leg.L", (0.12, 0.0, 0.8), (0.12, 0.0, 0.05), "Hips"),
        ("Leg.R", (-0.12, 0.0, 0.8), (-0.12, 0.0, 0.05), "Hips"),
    ]
    created = {}
    for bname, head, tail, parent in specs:
        bone = eb.new(bname)
        bone.head = Vector(head) * scale
        bone.tail = Vector(tail) * scale
        bone.use_deform = True
        if parent:
            bone.parent = created[parent]
        created[bname] = bone

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def make_nasty_ai_mesh(
    name: str = "AIMesh_Soup",
    scale: float = 1.0,
    add_dust: bool = True,
    add_non_manifold: bool = True,
    add_zero_area: bool = True,
) -> bpy.types.Object:
    """Build a synthetic AI-like humanoid mesh with non-manifold fins, dust shells, UVs, and material."""
    mesh = bpy.data.meshes.new(f"{name}_Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    bm = bmesh.new()
    # Torso + limbs made of overlapping boxes (typical AI triangle soup)
    parts = [
        ((0.0, 0.0, 1.15), (0.28, 0.18, 0.65)),   # torso
        ((0.0, 0.0, 1.60), (0.20, 0.20, 0.24)),   # head
        ((0.36, 0.0, 1.35), (0.48, 0.12, 0.12)),  # left arm
        ((-0.36, 0.0, 1.35), (0.48, 0.12, 0.12)), # right arm
        ((0.12, 0.0, 0.42), (0.14, 0.14, 0.78)),  # left leg
        ((-0.12, 0.0, 0.42), (0.14, 0.14, 0.78)), # right leg
    ]
    for center, dims in parts:
        ret = bmesh.ops.create_cube(bm, size=1.0)
        verts = ret["verts"]
        for v in verts:
            v.co.x = (v.co.x * dims[0] + center[0]) * scale
            v.co.y = (v.co.y * dims[1] + center[1]) * scale
            v.co.z = (v.co.z * dims[2] + center[2]) * scale

    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=2, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))

    # Add non-manifold internal fin (3 faces sharing one edge)
    if add_non_manifold:
        bm.edges.ensure_lookup_table()
        e0 = bm.edges[0]
        extra_v = bm.verts.new(Vector((0.0, 0.0, 1.1)) * scale)
        bm.faces.new((e0.verts[0], e0.verts[1], extra_v))

    # Add detached floating dust triangles
    if add_dust:
        for i in range(3):
            off = Vector((0.8 + i * 0.1, 0.5, 1.0)) * scale
            v1 = bm.verts.new(off)
            v2 = bm.verts.new(off + Vector((0.01, 0.0, 0.0)) * scale)
            v3 = bm.verts.new(off + Vector((0.0, 0.01, 0.0)) * scale)
            bm.faces.new((v1, v2, v3))

    # Add degenerate zero-area triangle attached to body edge (collinear verts)
    if add_zero_area:
        bm.edges.ensure_lookup_table()
        e1 = bm.edges[1]
        mid = (e1.verts[0].co + e1.verts[1].co) * 0.5
        vm = bm.verts.new(mid)
        bm.faces.new((e1.verts[0], e1.verts[1], vm))

    # Create explicit UV coordinates so we can assert 0.0 delta after skinning
    uv_layer = bm.loops.layers.uv.new("UVMap_AI")
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (co.x * 0.5 + 0.5, co.z * 0.5)

    bm.to_mesh(mesh)
    bm.free()

    mat = bpy.data.materials.new(name="AI_PBR_Mat")
    mesh.materials.append(mat)
    mesh.update()
    return obj


def snapshot_uvs(mesh_obj: bpy.types.Object) -> list[tuple[float, float]]:
    uv_layer = mesh_obj.data.uv_layers.active.data
    return [(round(d.uv.x, 6), round(d.uv.y, 6)) for d in uv_layer]


def test_1_register_cycle() -> None:
    print("Suite 1: Register / Unregister")
    cageskin.register()
    check("scene.cageskin registered", hasattr(bpy.types.Scene, "cageskin"))
    check("operator prep_and_skin registered", hasattr(bpy.ops.cageskin, "prep_and_skin"))
    check("panel CAGESKIN_PT_main registered", hasattr(bpy.types, "CAGESKIN_PT_main"))
    cageskin.unregister()
    check("scene.cageskin unregistered", not hasattr(bpy.types.Scene, "cageskin"))
    cageskin.register()


def test_2_audit_and_clean_preserve_uv() -> None:
    print("Suite 2: Audit & Conservative Clean (UV preservation)")
    reset_scene()
    arm = make_humanoid_armature()
    mesh_obj = make_nasty_ai_mesh(add_dust=True, add_non_manifold=True, add_zero_area=True)

    rep = audit_mesh(mesh_obj, arm)
    check("audit detects non-manifold edges", rep.non_manifold_edges > 0, f"got {rep.non_manifold_edges}")
    check("audit detects dust islands", rep.dust_island_count == 3, f"got {rep.dust_island_count}")
    check("audit detects zero-area face", rep.zero_area_faces >= 1, f"got {rep.zero_area_faces}")
    check("audit flags HIGH risk", rep.bone_heat_risk.startswith("HIGH"), rep.bone_heat_risk)
    check("audit detects UV layer & material", rep.uv_layer_count == 1 and rep.material_count == 1)

    clean_res = clean_ai_mesh(mesh_obj, remove_dust=True, remove_zero_area=True, merge_distance=0.0)
    check("clean removed 3 dust islands", clean_res.removed_dust_islands == 3, str(clean_res))
    check("clean removed zero-area face", clean_res.removed_zero_area_faces >= 1, str(clean_res))
    check("clean preserved UV layer", len(mesh_obj.data.uv_layers) == 1)
    check("clean preserved material", len(mesh_obj.data.materials) == 1)


def test_3_proxy_skin_uv_and_deformation() -> None:
    print("Suite 3: Watertight Proxy Skin + UV Exact Match + Pose Deformation")
    reset_scene()
    arm = make_humanoid_armature()
    mesh_obj = make_nasty_ai_mesh(add_dust=False, add_non_manifold=True, add_zero_area=False)

    uvs_before = snapshot_uvs(mesh_obj)
    verts_before = len(mesh_obj.data.vertices)
    objs_before = len(bpy.data.objects)
    meshes_before = len(bpy.data.meshes)

    res = proxy_skin_mesh(bpy.context, mesh_obj, arm, voxel_resolution=48, max_influences=4)

    uvs_after = snapshot_uvs(mesh_obj)
    check("proxy generated faces", res.proxy_faces > 50, str(res))
    check("0 orphan vertices after proxy skin", res.qa.orphans_after == 0, str(res.qa))
    check("max influences <= 4", res.qa.max_influences_after <= 4, str(res.qa))
    check("original vertex count untouched", len(mesh_obj.data.vertices) == verts_before)
    check("UVs 100% bit-exact preserved", uvs_before == uvs_after)
    check("material preserved", len(mesh_obj.data.materials) == 1)
    check("no leaked proxy objects", len(bpy.data.objects) == objs_before, f"{len(bpy.data.objects)} vs {objs_before}")
    check("no leaked proxy meshes", len(bpy.data.meshes) == meshes_before, f"{len(bpy.data.meshes)} vs {meshes_before}")

    # Verify real deformation when posing Arm.L by 45 degrees
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(deps)
    rest_cos = [v.co.copy() for v in eval_obj.data.vertices]

    pb = arm.pose.bones["Arm.L"]
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = Euler((0.0, 0.0, math.radians(45.0)), "XYZ")
    bpy.context.view_layer.update()

    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(deps)
    max_disp = max((v.co - r).length for v, r in zip(eval_obj.data.vertices, rest_cos))
    check("mesh deforms under Arm.L 45 deg pose", max_disp > 0.05, f"max_disp={max_disp:.4f}")


def test_4_distance_fallback_and_tiny_scale() -> None:
    print("Suite 4: Numpy Distance Fallback & Tiny Scale Guard")
    reset_scene()
    arm = make_humanoid_armature(scale=0.05)
    mesh_obj = make_nasty_ai_mesh(scale=0.05, add_dust=False, add_non_manifold=True, add_zero_area=False)

    res = proxy_skin_mesh(
        bpy.context,
        mesh_obj,
        arm,
        voxel_resolution=36,
        max_influences=4,
        force_distance_fallback=True,
    )
    check("fallback method recorded", res.skin_method == "DISTANCE_FALLBACK", res.skin_method)
    check("fallback 0 orphans", res.qa.orphans_after == 0, str(res.qa))
    check("fallback max influences <= 4", res.qa.max_influences_after <= 4, str(res.qa))
    check("tiny armature scale restored", abs(arm.scale.x - 1.0) < 1e-4, str(arm.scale))


def test_5_weight_qa_orphan_and_cap() -> None:
    print("Suite 5: Weight QA Orphan Rescue & 4-Influence Cap")
    reset_scene()
    arm = make_humanoid_armature()
    mesh_obj = make_nasty_ai_mesh(add_dust=False, add_non_manifold=False, add_zero_area=False)
    proxy_skin_mesh(bpy.context, mesh_obj, arm, voxel_resolution=36, max_influences=4)

    # Corrupt 10 vertices to 0 weight and 10 vertices to 6 bone influences
    deform_vgs = [mesh_obj.vertex_groups[b.name] for b in arm.data.bones if b.use_deform]
    for v_idx in range(10):
        for vg in deform_vgs:
            vg.remove([v_idx])
    for v_idx in range(10, 20):
        for i, vg in enumerate(deform_vgs[:6]):
            vg.add([v_idx], 0.25 + i * 0.05, "REPLACE")

    qa = run_weight_qa(mesh_obj, arm, max_influences=4, rescue_orphans=True)
    check("QA detected 10 orphans", qa.orphans_before == 10, str(qa))
    check("QA rescued all 10 orphans", qa.orphans_rescued == 10 and qa.orphans_after == 0, str(qa))
    check("QA detected 10 over-limit verts", qa.over_limit_before == 10, str(qa))
    check("QA capped all verts to <= 4", qa.over_limit_after == 0 and qa.max_influences_after <= 4, str(qa))


def test_6_one_click_operator_and_gltf() -> None:
    print("Suite 6: 1-Click Operator & glTF Export")
    reset_scene()
    arm = make_humanoid_armature()
    mesh_obj = make_nasty_ai_mesh(add_dust=True, add_non_manifold=True, add_zero_area=True)

    bpy.context.scene.cageskin.target_mesh = mesh_obj
    bpy.context.scene.cageskin.target_armature = arm
    bpy.context.scene.cageskin.voxel_resolution = 44

    ret = bpy.ops.cageskin.prep_and_skin()
    check("prep_and_skin finished", ret == {"FINISHED"}, str(ret))
    check("audit summary populated", "Verts:" in bpy.context.scene.cageskin.last_audit_summary)
    check("status populated", "orphans=0" in bpy.context.scene.cageskin.last_status, bpy.context.scene.cageskin.last_status)

    # Real glTF export smoke check
    with tempfile.TemporaryDirectory() as tmpdir:
        glb_path = os.path.join(tmpdir, "cageskin_test.glb")
        bpy.ops.object.select_all(action="DESELECT")
        arm.select_set(True)
        mesh_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm
        exp = bpy.ops.export_scene.gltf(filepath=glb_path, use_selection=True, export_format="GLB")
        check("glTF export finished", exp == {"FINISHED"})
        check("glTF file non-empty", os.path.exists(glb_path) and os.path.getsize(glb_path) > 1000)


def main() -> int:
    test_1_register_cycle()
    test_2_audit_and_clean_preserve_uv()
    test_3_proxy_skin_uv_and_deformation()
    test_4_distance_fallback_and_tiny_scale()
    test_5_weight_qa_orphan_and_cap()
    test_6_one_click_operator_and_gltf()

    total = PASSED + FAILED
    print(f"\nRISULTATO passati={PASSED} falliti={FAILED} totale={total}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
