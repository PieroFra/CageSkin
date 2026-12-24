"""Headless acceptance & benchmark test suite for CageSkin v0.4.0 (Phase 3).

Covers:
1. Version (0, 4, 0), manifest, register/unregister lifecycle
2. 1-Click Source Presets (HUNYUAN_RODIN, MESHY_TRIPO, HIGH_DENSITY_SCULPT) & UV/weight safety
3. High-Density Stress Benchmark (>= 100k tris, ~136k tris multi-part < 1.5s) & chunked BVHTree
4. Zero-Dependency Suite Synergy (absent vs mock/stubbed siblings + ACTD Pose-Mode handoff)
5. Bilingual EN/IT I18N parity, operator tooltips, layout draw, and v0.1 token preservation

Run with:
    blender --background --factory-startup --python-exit-code 1 --python tests/test_cageskin_v04_presets_i18n.py
"""

from __future__ import annotations

import math
import os
import statistics
import sys
import time

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cageskin  # noqa: E402
from cageskin import cageskin_synergy  # noqa: E402
from cageskin.cageskin_audit import audit_mesh  # noqa: E402
from cageskin.cageskin_clean import clean_ai_mesh  # noqa: E402
from cageskin.cageskin_i18n import _I18N, resolve_language, tr  # noqa: E402
from cageskin.cageskin_presets import (  # noqa: E402
    SOURCE_PRESETS,
    apply_source_preset,
    get_source_preset,
    list_source_preset_ids,
    source_preset_enum_items,
)
from cageskin.cageskin_proxy_skin import proxy_skin_mesh  # noqa: E402
from cageskin.cageskin_synergy import detect_sibling_addons, handoff_to_sibling  # noqa: E402
from cageskin.cageskin_ui import CAGESKIN_PT_main  # noqa: E402
from cageskin.cageskin_weight_qa import inspect_weights  # noqa: E402


PASSED = 0
FAILED = 0

# Regression-guard budget for the high-density pipeline. Local machines finish in
# ~1.2 s; shared CI runners are slower, so CI raises it through the environment.
PERF_BUDGET_S = float(os.environ.get("CAGESKIN_PERF_BUDGET_S", "1.5"))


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


def snapshot_uvs(mesh_obj: bpy.types.Object) -> list[dict[tuple[int, int], tuple[float, float]]]:
    loops = mesh_obj.data.loops
    polys = mesh_obj.data.polygons
    out: list[dict[tuple[int, int], tuple[float, float]]] = []
    for layer in mesh_obj.data.uv_layers:
        uvd = layer.data
        out.append({
            (p.index, loops[li].vertex_index): (round(uvd[li].uv.x, 6), round(uvd[li].uv.y, 6))
            for p in polys
            for li in p.loop_indices
        })
    return out


def max_uv_delta(
    uvs_before: list[dict[tuple[int, int], tuple[float, float]]],
    uvs_after: list[dict[tuple[int, int], tuple[float, float]]],
) -> float:
    if len(uvs_before) != len(uvs_after):
        return math.inf
    delta = 0.0
    for la, lb in zip(uvs_before, uvs_after):
        if len(la) != len(lb):
            return math.inf
        for k, (ax, ay) in la.items():
            other = lb.get(k)
            if other is None:
                return math.inf
            d = max(abs(ax - other[0]), abs(ay - other[1]))
            if d > delta:
                delta = d
    return delta


def make_humanoid_rig(name: str = "RigV04") -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(f"{name}_Data")
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    specs = [
        ("DEF_Hips", (0.0, 0.0, 0.80), (0.0, 0.0, 1.00), None, True),
        ("DEF_Spine", (0.0, 0.0, 1.00), (0.0, 0.0, 1.45), "DEF_Hips", True),
        ("DEF_Head", (0.0, 0.0, 1.45), (0.0, 0.0, 1.85), "DEF_Spine", True),
        ("DEF_UpperArm.L", (0.18, 0.0, 1.38), (0.48, 0.0, 1.38), "DEF_Spine", True),
        ("DEF_UpperArm.R", (-0.18, 0.0, 1.38), (-0.48, 0.0, 1.38), "DEF_Spine", True),
        ("DEF_Thigh.L", (0.12, 0.0, 0.78), (0.12, 0.0, 0.10), "DEF_Hips", True),
        ("DEF_Thigh.R", (-0.12, 0.0, 0.78), (-0.12, 0.0, 0.10), "DEF_Hips", True),
        ("CTRL_Root", (0.0, 0.0, 0.0), (0.0, 0.3, 0.0), None, False),
    ]
    created = {}
    for bname, h, t, parent, deform in specs:
        b = eb.new(bname)
        b.head = Vector(h)
        b.tail = Vector(t)
        b.use_deform = deform
        if parent:
            b.parent = created[parent]
        created[bname] = b
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def make_preset_test_mesh(name: str = "PresetChar") -> tuple[bpy.types.Object, list[int]]:
    mesh = bpy.data.meshes.new(f"{name}_Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()

    def _add_part(center: tuple[float, float, float], dims: tuple[float, float, float], cuts: int = 2) -> list[int]:
        tmp = bmesh.new()
        ret = bmesh.ops.create_cube(tmp, size=1.0)
        for v in ret["verts"]:
            v.co.x = v.co.x * dims[0] + center[0]
            v.co.y = v.co.y * dims[1] + center[1]
            v.co.z = v.co.z * dims[2] + center[2]
        bmesh.ops.subdivide_edges(tmp, edges=list(tmp.edges), cuts=cuts, use_grid_fill=True)
        bmesh.ops.triangulate(tmp, faces=list(tmp.faces))
        tmp.verts.index_update()
        vmap = {v.index: bm.verts.new(v.co) for v in tmp.verts}
        for f in tmp.faces:
            bm.faces.new([vmap[v.index] for v in f.verts])
        tmp.free()
        return [nv.index for nv in vmap.values()]

    _add_part((0.0, 0.0, 0.90), (0.36, 0.22, 1.45), cuts=3)
    _add_part((0.35, 0.0, 1.38), (0.36, 0.12, 0.12), cuts=2)
    _add_part((-0.35, 0.0, 1.38), (0.36, 0.12, 0.12), cuts=2)
    _add_part((0.0, 0.0, 1.88), (0.20, 0.20, 0.14), cuts=2)

    bm.verts.index_update()
    helmet_idx = [v.index for v in bm.verts if v.co.z > 1.78]
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 0.5 + 0.5, lp.vert.co.z * 0.5)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj, helmet_idx


def make_high_density_sculpt(
    name: str = "HighDensitySculpt",
    u_seg: int = 264,
    v_seg: int = 264,
) -> tuple[bpy.types.Object, list[int]]:
    """Build a >= 135k-tri multi-part sculpt (body + detached rigid helmet) with UVs."""
    mesh = bpy.data.meshes.new(f"{name}_Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()

    ret = bmesh.ops.create_uvsphere(bm, u_segments=u_seg, v_segments=v_seg, radius=0.5)
    for v in ret["verts"]:
        v.co.x *= 0.90
        v.co.y *= 0.55
        v.co.z = v.co.z * 1.65 + 0.90

    # Detached rigid helmet near DEF_Head (z ~ 1.88)
    ret_h = bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=0.14)
    for v in ret_h["verts"]:
        v.co.z += 1.88

    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.verts.index_update()
    helmet_set = set(ret_h["verts"])
    helmet_idx = [v.index for v in bm.verts if v in helmet_set]

    uv_layer = bm.loops.layers.uv.new("UVMap_Sculpt")
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = (lp.vert.co.x + 0.5, lp.vert.co.z * 0.5)

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj, helmet_idx


def test_1_version_manifest_and_register() -> None:
    print("Suite 1: v0.4.0 Metadata, Manifest & Register/Unregister")
    cageskin.register()
    check("bl_info version == (1, 0, 0)", cageskin.bl_info.get("version") == (1, 0, 0), str(cageskin.bl_info.get("version")))

    manifest_path = os.path.join(REPO_ROOT, "cageskin", "blender_manifest.toml")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_txt = f.read()
    check('manifest version = "1.0.0"', 'version = "1.0.0"' in manifest_txt, manifest_txt)

    reset_scene()
    props = bpy.context.scene.cageskin
    check("prop ui_language default AUTO", props.ui_language == "AUTO", props.ui_language)
    check("prop source_preset default MESHY_TRIPO", props.source_preset == "MESHY_TRIPO", props.source_preset)
    check("prop high_density_mode default False", props.high_density_mode is False)
    check("preserve v0.1 default voxel_resolution == 64", props.voxel_resolution == 64)
    check("preserve v0.2 default rigid_island_mode == AUTO", props.rigid_island_mode == "AUTO")
    check("op cageskin.apply_preset registered", hasattr(bpy.ops.cageskin, "apply_preset"))
    check("op cageskin.synergy_handoff registered", hasattr(bpy.ops.cageskin, "synergy_handoff"))

    cageskin.unregister()
    check("scene.cageskin unregistered cleanly", not hasattr(bpy.types.Scene, "cageskin"))
    cageskin.register()


def test_2_source_presets() -> None:
    print("Suite 2: 1-Click Source Presets (HUNYUAN_RODIN, MESHY_TRIPO, HIGH_DENSITY_SCULPT)")
    check(
        "preset catalog IDs exact",
        list_source_preset_ids() == ("HUNYUAN_RODIN", "MESHY_TRIPO", "HIGH_DENSITY_SCULPT"),
        str(list_source_preset_ids()),
    )
    raised = False
    try:
        get_source_preset("INVALID_PRESET")
    except ValueError:
        raised = True
    check("get_source_preset raises ValueError on unknown", raised)

    reset_scene()
    props = bpy.context.scene.cageskin
    for pid in ("HUNYUAN_RODIN", "MESHY_TRIPO", "HIGH_DENSITY_SCULPT"):
        res = bpy.ops.cageskin.apply_preset(preset_id=pid)
        expected = SOURCE_PRESETS[pid]
        all_match = True
        mismatches = {}
        for k, v in expected.items():
            cur = getattr(props, k)
            if isinstance(v, float):
                if not math.isclose(float(cur), v, rel_tol=1e-5, abs_tol=1e-6):
                    all_match = False
                    mismatches[k] = (cur, v)
            elif cur != v:
                all_match = False
                mismatches[k] = (cur, v)
        check(f"op apply_preset {pid} sets all fields", res == {"FINISHED"} and all_match, str(mismatches))

    # Dropdown assignment triggers update without infinite recursion
    props.source_preset = "HUNYUAN_RODIN"
    check("dropdown source_preset=HUNYUAN_RODIN applies voxel=72 & rigid=OFF", props.voxel_resolution == 72 and props.rigid_island_mode == "OFF")

    cancelled = False
    try:
        cancelled = bpy.ops.cageskin.apply_preset(preset_id="NONEXISTENT") == {"CANCELLED"}
    except RuntimeError:
        cancelled = True
    check("op apply_preset invalid ID cancels cleanly", cancelled)

    # End-to-end prep_and_skin under HUNYUAN_RODIN vs MESHY_TRIPO
    for pid in ("HUNYUAN_RODIN", "MESHY_TRIPO", "HIGH_DENSITY_SCULPT"):
        reset_scene()
        arm = make_humanoid_rig()
        obj, helmet_idx = make_preset_test_mesh()
        uvs_before = snapshot_uvs(obj)
        props = bpy.context.scene.cageskin
        props.target_mesh = obj
        props.target_armature = arm
        apply_source_preset(props, pid)

        op_res = bpy.ops.cageskin.prep_and_skin()
        orphans, over_limit, max_inf = inspect_weights(obj, arm, max_influences=4)
        uv_d = max_uv_delta(uvs_before, snapshot_uvs(obj))
        check(f"{pid} prep_and_skin FINISHED, 0 orphans, <=4 weights, UV 0.0", op_res == {"FINISHED"} and len(orphans) == 0 and over_limit == 0 and max_inf <= 4 and uv_d == 0.0)

        if pid == "MESHY_TRIPO":
            head_ws = [
                next((g.weight for g in obj.data.vertices[vi].groups if obj.vertex_groups[g.group].name == "DEF_Head"), 0.0)
                for vi in helmet_idx
            ]
            std_h = statistics.pstdev(head_ws) if len(head_ws) > 1 else 0.0
            check("MESHY_TRIPO binds detached helmet rigidly (std == 0.0)", std_h <= 1e-6 and all(abs(w - 1.0) < 1e-5 for w in head_ws), str(std_h))


def test_3_high_density_benchmark() -> None:
    print("Suite 3: High-Density Sculpt Benchmark (>= 100k tris, < 1.5s) & Chunked BVHTree")
    reset_scene()
    arm = make_humanoid_rig()
    obj, helmet_idx = make_high_density_sculpt(u_seg=264, v_seg=264)
    n_faces = len(obj.data.polygons)
    n_verts = len(obj.data.vertices)

    pin_vg = obj.vertex_groups.new(name="Cloth_Pin")
    pin_verts = [0, 5, 10, 50, 100]
    pin_vg.add(pin_verts, 0.85, "REPLACE")

    uvs_before = snapshot_uvs(obj) if n_faces < 10_000 else None
    # Fast raw UV array snapshot for 140k+ tris
    n_loops = len(obj.data.loops)
    import numpy as np
    uv_buf_before = np.empty(n_loops * 2, dtype=np.float32)
    obj.data.uv_layers[0].data.foreach_get("uv", uv_buf_before)

    objs_before = len(bpy.data.objects)
    meshes_before = len(bpy.data.meshes)

    props = bpy.context.scene.cageskin
    apply_source_preset(props, "HIGH_DENSITY_SCULPT")

    t0 = time.perf_counter()
    rep = audit_mesh(
        obj,
        armature_obj=arm,
        dust_face_ratio=props.dust_face_ratio,
        dust_min_faces=props.dust_min_faces,
        protect_small_parts=props.protect_small_parts,
        dust_volume_ratio=props.dust_volume_ratio,
    )
    t1 = time.perf_counter()
    clean_res = clean_ai_mesh(
        obj,
        remove_dust=props.remove_dust,
        dust_face_ratio=props.dust_face_ratio,
        dust_min_faces=props.dust_min_faces,
        remove_zero_area=props.remove_zero_area,
        merge_distance=props.merge_distance,
        recalc_normals=props.recalc_normals,
        armature_obj=arm,
        protect_small_parts=props.protect_small_parts,
        dust_volume_ratio=props.dust_volume_ratio,
    )
    t2 = time.perf_counter()
    skin_res = proxy_skin_mesh(
        bpy.context,
        obj,
        arm,
        voxel_resolution=props.voxel_resolution,
        max_influences=props.max_influences,
        rigid_island_mode=props.rigid_island_mode,
        anti_bleed=props.anti_bleed,
        high_density_mode=props.high_density_mode,
    )
    t3 = time.perf_counter()

    audit_s = t1 - t0
    clean_s = t2 - t1
    skin_s = t3 - t2
    total_s = t3 - t0

    uv_buf_after = np.empty(len(obj.data.loops) * 2, dtype=np.float32)
    obj.data.uv_layers[0].data.foreach_get("uv", uv_buf_after)
    uv_max_diff = float(np.max(np.abs(uv_buf_before - uv_buf_after)))

    head_vg_idx = obj.vertex_groups["DEF_Head"].index
    helmet_ws = [
        next((g.weight for g in obj.data.vertices[vi].groups if g.group == head_vg_idx), 0.0)
        for vi in helmet_idx
    ]
    helmet_std = statistics.pstdev(helmet_ws) if len(helmet_ws) > 1 else 0.0

    print(
        f"    [BENCH-HD] {n_verts:,} verts / {n_faces:,} tris: "
        f"audit={audit_s * 1000:.1f}ms | clean={clean_s * 1000:.1f}ms | "
        f"proxy_skin={skin_s * 1000:.1f}ms | total={total_s * 1000:.1f}ms | "
        f"method={skin_res.skin_method}"
    )

    check("high-density mesh >= 100,000 tris", n_faces >= 100_000, f"faces={n_faces}")
    check(f"high-density pipeline < {PERF_BUDGET_S:.2f}s", total_s < PERF_BUDGET_S, f"total={total_s:.3f}s (budget {PERF_BUDGET_S:.2f}s)")
    check("high-density 0 dust falsely removed", clean_res.removed_dust_islands == 0, str(clean_res))
    check("high-density 0 orphans & <=4 weights", skin_res.qa.orphans_after == 0 and skin_res.qa.over_limit_after == 0 and skin_res.qa.max_influences_after <= 4, str(skin_res.qa))
    check("high-density UV delta == 0.0", uv_max_diff == 0.0, str(uv_max_diff))
    check("high-density rigid helmet std == 0.0", helmet_std <= 1e-6 and all(abs(w - 1.0) < 1e-5 for w in helmet_ws), str(helmet_std))
    check("high-density Cloth_Pin preserved", all(abs(obj.vertex_groups["Cloth_Pin"].weight(vi) - 0.85) < 1e-5 for vi in pin_verts))
    check("high-density 0 leaked objects/meshes", len(bpy.data.objects) == objs_before and len(bpy.data.meshes) == meshes_before)

    # Also exercise chunked BVHTree transfer explicitly via shape key path
    reset_scene()
    arm_sk = make_humanoid_rig()
    obj_sk, _ = make_preset_test_mesh("ShapeKeyChar")
    obj_sk.shape_key_add(name="Basis", from_mix=False)
    sk = obj_sk.shape_key_add(name="Smile", from_mix=False)
    sk.data[0].co.z += 0.02
    uvs_sk_before = snapshot_uvs(obj_sk)
    res_sk = proxy_skin_mesh(bpy.context, obj_sk, arm_sk, voxel_resolution=48, max_influences=4, high_density_mode=True)
    check(
        "chunked BVHTree with shape_keys: 0 orphans, <=4 weights, UV 0.0",
        res_sk.qa.orphans_after == 0 and res_sk.qa.max_influences_after <= 4 and max_uv_delta(uvs_sk_before, snapshot_uvs(obj_sk)) == 0.0,
    )


def test_4_suite_synergy() -> None:
    print("Suite 4: Zero-Dependency Suite Synergy (Absent & Stubbed Siblings)")
    reset_scene()
    arm = make_humanoid_rig()
    obj, _ = make_preset_test_mesh()
    props = bpy.context.scene.cageskin
    props.target_mesh = obj
    props.target_armature = arm

    # 1. Absent siblings under --factory-startup
    absent = detect_sibling_addons()
    check(
        "absent siblings all installed=False",
        set(absent.keys()) == {"CTRL_DEF", "ACTD", "IUV", "FLEXFORGE"} and all(not s.installed for s in absent.values()),
        str(absent),
    )
    ok_abs, msg_abs = handoff_to_sibling(bpy.context, "CTRL_DEF", mesh_obj=obj, arm_obj=arm)
    check("handoff_to_sibling returns (False, msg) when absent", ok_abs is False and len(msg_abs) > 0, msg_abs)

    res_abs = bpy.ops.cageskin.synergy_handoff(target="ACTD")
    check("op synergy_handoff CANCELLED cleanly when absent", res_abs == {"CANCELLED"}, str(res_abs))

    # 2. Stubbed sibling operators in bpy.types + active_addon_keys
    calls: list[tuple[str, str, str]] = []

    class CTRL_DEF_OT_auto_rig_template(bpy.types.Operator):
        bl_idname = "ctrl_def.auto_rig_template"
        bl_label = "Stub CTRL_DEF"

        def execute(self, context):
            calls.append(("CTRL_DEF", context.mode, context.active_object.name if context.active_object else ""))
            return {"FINISHED"}

    class ACTD_OT_apply_transforms(bpy.types.Operator):
        bl_idname = "actd.apply_transforms"
        bl_label = "Stub ACTD"

        @classmethod
        def poll(cls, context):
            return context.active_object is not None and context.active_object.type == "ARMATURE" and context.mode == "POSE"

        def execute(self, context):
            calls.append(("ACTD", context.mode, context.active_object.name if context.active_object else ""))
            return {"FINISHED"}

    class INTELLIGENT_UV_OT_check(bpy.types.Operator):
        bl_idname = "intelligent_uv.check"
        bl_label = "Stub IUV"

        def execute(self, context):
            calls.append(("IUV", context.mode, context.active_object.name if context.active_object else ""))
            return {"FINISHED"}

    class FLEXFORGE_OT_apply_full_body(bpy.types.Operator):
        bl_idname = "flexforge.apply_full_body"
        bl_label = "Stub FlexForge"

        def execute(self, context):
            calls.append(("FLEXFORGE", context.mode, context.active_object.name if context.active_object else ""))
            return {"FINISHED"}

    stub_classes = (
        CTRL_DEF_OT_auto_rig_template,
        ACTD_OT_apply_transforms,
        INTELLIGENT_UV_OT_check,
        FLEXFORGE_OT_apply_full_body,
    )
    orig_reader = cageskin_synergy._read_active_addon_keys
    for cls in stub_classes:
        bpy.utils.register_class(cls)
    try:
        # Pure dynamic check: only CTRL_DEF & ACTD in active_addon_keys (including Extension prefix)
        partial = detect_sibling_addons(active_addon_keys=["bl_ext.user_default.ctrl_def", "auto_copy_transforms_def"])
        check(
            "detect_sibling_addons requires BOTH addon key AND bpy.types op",
            partial["CTRL_DEF"].installed and partial["ACTD"].installed and not partial["IUV"].installed and not partial["FLEXFORGE"].installed,
            str(partial),
        )

        # Monkeypatch active addon reader for full end-to-end operator handoff test
        cageskin_synergy._read_active_addon_keys = lambda: (
            "bl_ext.user_default.ctrl_def",
            "auto_copy_transforms_def",
            "intelligent_uv",
            "flexforge",
        )
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        arm.select_set(False)

        res_actd = bpy.ops.cageskin.synergy_handoff(target="ACTD")
        check(
            "ACTD handoff switches to POSE mode on armature & restores active mesh/OBJECT mode",
            res_actd == {"FINISHED"}
            and ("ACTD", "POSE", arm.name) in calls
            and bpy.context.active_object == obj
            and obj.mode == "OBJECT"
            and arm.mode == "OBJECT",
            f"res={res_actd}, calls={calls}, active={bpy.context.active_object}",
        )

        res_ctrl = bpy.ops.cageskin.synergy_handoff(target="CTRL_DEF")
        res_iuv = bpy.ops.cageskin.synergy_handoff(target="IUV")
        res_ff = bpy.ops.cageskin.synergy_handoff(target="FLEXFORGE")
        check(
            "CTRL_DEF, IUV, FLEXFORGE handoffs execute cleanly",
            res_ctrl == {"FINISHED"}
            and res_iuv == {"FINISHED"}
            and res_ff == {"FINISHED"}
            and ("CTRL_DEF", "OBJECT", arm.name) in calls
            and ("IUV", "OBJECT", obj.name) in calls
            and ("FLEXFORGE", "OBJECT", arm.name) in calls,
            str(calls),
        )
    finally:
        cageskin_synergy._read_active_addon_keys = orig_reader
        for cls in reversed(stub_classes):
            bpy.utils.unregister_class(cls)


class _MockLayout:
    """Minimal UILayout recorder to verify CAGESKIN_PT_main.draw() in EN and IT."""

    def __init__(self, records: list[tuple[str, str]]) -> None:
        self._records = records
        self.scale_y = 1.0

    def box(self) -> "_MockLayout":
        return _MockLayout(self._records)

    def row(self, align: bool = False) -> "_MockLayout":
        return _MockLayout(self._records)

    def column(self, align: bool = False) -> "_MockLayout":
        return _MockLayout(self._records)

    def label(self, text: str = "", icon: str = "NONE") -> None:
        self._records.append(("label", text))

    def prop(self, data, property_name: str, text: str | None = None) -> None:
        val = text if text is not None else property_name
        self._records.append(("prop", val))

    def operator(self, operator: str, text: str | None = None, icon: str = "NONE", depress: bool = False):
        self._records.append(("operator", text or operator))
        return _MockOpProps()


class _MockOpProps:
    target: str = ""


class _MockPanel:
    def __init__(self, layout: _MockLayout) -> None:
        self.layout = layout


def test_5_bilingual_i18n_and_v01_tokens() -> None:
    print("Suite 5: Bilingual EN/IT I18N, Dynamic Tooltips, Draw & v0.1 Token Preservation")
    en_keys = set(_I18N["en"].keys())
    it_keys = set(_I18N["it"].keys())
    check("EN & IT key sets 100% identical", en_keys == it_keys, f"en-it={en_keys - it_keys}, it-en={it_keys - en_keys}")

    # _RestrictContext safety when scene.cageskin is absent
    cageskin.unregister()
    check("tr() safe without Scene.cageskin", tr("panel.label", lang="it") == "CageSkin" and resolve_language() in ("en", "it"))
    cageskin.register()

    reset_scene()
    props = bpy.context.scene.cageskin

    props.ui_language = "EN"
    en_sec = tr("sec.clean")
    en_tip = cageskin.cageskin_ops.CAGESKIN_OT_prep_and_skin.description(bpy.context, None)
    en_presets = {item[0]: item[1] for item in source_preset_enum_items()}

    props.ui_language = "IT"
    it_sec = tr("sec.clean")
    it_tip = cageskin.cageskin_ops.CAGESKIN_OT_prep_and_skin.description(bpy.context, None)
    it_presets = {item[0]: item[1] for item in source_preset_enum_items()}

    check("ui_language EN vs IT translates section labels", en_sec != it_sec and "Clean" in en_sec and "Pulizia" in it_sec, f"{en_sec} vs {it_sec}")
    check("operator description() translates dynamically", en_tip != it_tip and "Audit" in en_tip and "Analisi" in it_tip, f"{en_tip} vs {it_tip}")
    check("preset enum labels translate EN vs IT", en_presets["HUNYUAN_RODIN"] != it_presets["HUNYUAN_RODIN"], f"{en_presets} vs {it_presets}")

    # Panel draw() in both EN and IT
    for lang_code, expected_text in [("EN", "1. Audit"), ("IT", "1. Analisi")]:
        props.ui_language = lang_code
        props.last_audit_summary = "Verts: 100 | Faces: 196\nRisk: HIGH"
        props.last_pose_qa_summary = "Pose QA (4 poses, 6 bones)\nSpikes: 0 -> 0"
        props.last_status = "Done (BONE_HEAT_PROXY): orphans=0, maxW=4"
        recs: list[tuple[str, str]] = []
        CAGESKIN_PT_main.draw(_MockPanel(_MockLayout(recs)), bpy.context)
        texts = [t for _, t in recs]
        check(f"CAGESKIN_PT_main.draw() succeeds in {lang_code}", expected_text in texts and len(recs) > 20, str(texts[:8]))

    # v0.1 token preservation in EN
    reset_scene()
    arm = make_humanoid_rig()
    obj, _ = make_preset_test_mesh()
    props = bpy.context.scene.cageskin
    props.ui_language = "EN"
    props.target_mesh = obj
    props.target_armature = arm
    bpy.ops.cageskin.prep_and_skin()
    check("v0.1 token 'Verts:' preserved in last_audit_summary", "Verts:" in props.last_audit_summary, props.last_audit_summary)
    check("v0.1 token 'orphans=0' preserved in last_status", "orphans=0" in props.last_status, props.last_status)


def test_6_single_island_cloth_pin_and_overwrite_false() -> None:
    print("Suite 6: Single-Island Cloth_Pin & overwrite_weights=False Preservation")

    def _make_single_island(name: str = "SingleIslandChar") -> bpy.types.Object:
        mesh = bpy.data.meshes.new(f"{name}_Data")
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        bm = bmesh.new()
        ret = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=0.35)
        for v in ret["verts"]:
            v.co.z = v.co.z * 2.2 + 0.90
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        uv_layer = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for lp in f.loops:
                lp[uv_layer].uv = (lp.vert.co.x + 0.5, lp.vert.co.z * 0.5)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        return obj

    # 1. Single-island mesh (shape_keys is None) with Cloth_Pin=0.9 under overwrite_weights=True
    reset_scene()
    arm1 = make_humanoid_rig()
    obj1 = _make_single_island("SingleOverwriteTrue")
    pin1 = obj1.vertex_groups.new(name="Cloth_Pin")
    pin1.add([0, 1], 0.9, "REPLACE")
    proxy_skin_mesh(
        bpy.context,
        obj1,
        arm1,
        voxel_resolution=48,
        max_influences=4,
        overwrite_weights=True,
        rigid_island_mode="AUTO",
    )
    orph1, over1, max_inf1 = inspect_weights(obj1, arm1, max_influences=4)
    pin1_ok = all(abs(obj1.vertex_groups["Cloth_Pin"].weight(vi) - 0.9) < 1e-5 for vi in (0, 1))
    check(
        "single-island overwrite_weights=True preserves Cloth_Pin=0.9 & 0 orphans / <=4 weights",
        obj1.data.shape_keys is None and pin1_ok and len(orph1) == 0 and over1 == 0 and max_inf1 <= 4,
        f"pin1_ok={pin1_ok}, orph={len(orph1)}, over={over1}, max_inf={max_inf1}",
    )

    # 2. Single-island mesh (shape_keys is None) with Cloth_Pin=0.9 & pre-existing deform weights under overwrite_weights=False
    reset_scene()
    arm2 = make_humanoid_rig()
    obj2 = _make_single_island("SingleOverwriteFalse")
    pin2 = obj2.vertex_groups.new(name="Cloth_Pin")
    pin2.add([0, 1], 0.9, "REPLACE")
    vg_head = obj2.vertex_groups.new(name="DEF_Head")
    vg_spine = obj2.vertex_groups.new(name="DEF_Spine")
    v_keep = 2
    vg_head.add([v_keep], 0.75, "REPLACE")
    vg_spine.add([v_keep], 0.25, "REPLACE")

    proxy_skin_mesh(
        bpy.context,
        obj2,
        arm2,
        voxel_resolution=48,
        max_influences=4,
        overwrite_weights=False,
        rigid_island_mode="AUTO",
    )
    orph2, over2, max_inf2 = inspect_weights(obj2, arm2, max_influences=4)
    pin2_ok = all(abs(obj2.vertex_groups["Cloth_Pin"].weight(vi) - 0.9) < 1e-5 for vi in (0, 1))
    keep_head = next((g.weight for g in obj2.data.vertices[v_keep].groups if g.group == vg_head.index), 0.0)
    keep_spine = next((g.weight for g in obj2.data.vertices[v_keep].groups if g.group == vg_spine.index), 0.0)
    keep_ok = abs(keep_head - 0.75) < 1e-5 and abs(keep_spine - 0.25) < 1e-5
    check(
        "single-island overwrite_weights=False preserves Cloth_Pin=0.9, existing deform weights, 0 orphans / <=4 weights",
        obj2.data.shape_keys is None and pin2_ok and keep_ok and len(orph2) == 0 and over2 == 0 and max_inf2 <= 4,
        f"pin2_ok={pin2_ok}, keep=({keep_head:.4f}, {keep_spine:.4f}), orph={len(orph2)}, max_inf={max_inf2}",
    )


def main() -> int:
    test_1_version_manifest_and_register()
    test_2_source_presets()
    test_3_high_density_benchmark()
    test_4_suite_synergy()
    test_5_bilingual_i18n_and_v01_tokens()
    test_6_single_island_cloth_pin_and_overwrite_false()

    total = PASSED + FAILED
    print(f"\nRISULTATO passati={PASSED} falliti={FAILED} totale={total}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())