"""Headless Blender 4.2+ / 5.2+ / 5.3 acceptance suite for CageSkin Phase 3 (v0.4.0).

Covers the three Phase 3 deliverables plus the bug-hunt regressions:
1. 1-Click Source Presets (Hunyuan/Rodin 72, Meshy/Tripo 64, High-Density 80) incl.
   preset -> user override -> shape keys -> Edit/Pose mode interactions.
2. Zero-Dependency Suite Synergy Hooks (dynamic detection with/without fake siblings,
   partial installs, handoff isolation, zero hard dependency).
3. Bilingual UI EN/IT (`cageskin_i18n.py` parity + tooltip/label completeness) and the
   deterministic UI probe gate (`flagged=0` in EN and IT).
4. High-density performance: `100k+` triangle audit and pipeline under 1.5 s, with a
   before/after benchmark of the scalar vs numpy-vectorized BVHTree transfer.
5. Clean unregister/register cycle.

Run with:
    blender --background --factory-startup --python tests/test_cageskin_v04_presets_synergy_i18n.py
"""

from __future__ import annotations

import inspect
import math
import os
import re
import sys
import time

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cageskin  # noqa: E402
from cageskin import cageskin_i18n  # noqa: E402
from cageskin import cageskin_presets  # noqa: E402
from cageskin import cageskin_synergy  # noqa: E402
from cageskin import cageskin_ui  # noqa: E402
from cageskin import cageskin_proxy_skin as ps  # noqa: E402
from cageskin.cageskin_audit import audit_mesh  # noqa: E402
from cageskin.cageskin_i18n import tr  # noqa: E402
from cageskin.cageskin_proxy_skin import proxy_skin_mesh  # noqa: E402
from cageskin.cageskin_synergy import (  # noqa: E402
    detect_sibling_addons,
    handoff_to_sibling,
    operator_available,
)
from cageskin.cageskin_weight_qa import inspect_weights  # noqa: E402

PASSED = 0
FAILED = 0
BENCH: list[str] = []

HIGH_DENSITY_BUDGET_MS = float(os.environ.get("CAGESKIN_PERF_BUDGET_S", "1.5")) * 1000.0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  [PASS] {name}", flush=True)
    else:
        FAILED += 1
        print(f"  [FAIL] {name} :: {detail}", flush=True)


def bench(label: str, ms: float, extra: str = "") -> None:
    line = f"{label}: {ms:.1f} ms{(' | ' + extra) if extra else ''}"
    BENCH.append(line)
    print(f"    [BENCH] {line}", flush=True)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Scene, "cageskin"):
        cageskin.register()


def make_rig(name: str = "Rig") -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(f"{name}_Data")
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    specs = [
        ("DEF_Hips", (0.0, 0.0, 0.8), (0.0, 0.0, 1.0), None),
        ("DEF_Spine", (0.0, 0.0, 1.0), (0.0, 0.0, 1.4), "DEF_Hips"),
        ("DEF_Head", (0.0, 0.0, 1.4), (0.0, 0.0, 1.7), "DEF_Spine"),
        ("DEF_UpperArm.L", (0.14, 0.0, 1.35), (0.38, 0.0, 1.35), "DEF_Spine"),
        ("DEF_Forearm.L", (0.38, 0.0, 1.35), (0.62, 0.0, 1.35), "DEF_UpperArm.L"),
        ("DEF_UpperArm.R", (-0.14, 0.0, 1.35), (-0.38, 0.0, 1.35), "DEF_Spine"),
        ("DEF_Forearm.R", (-0.38, 0.0, 1.35), (-0.62, 0.0, 1.35), "DEF_UpperArm.R"),
        ("DEF_Thigh.L", (0.12, 0.0, 0.8), (0.12, 0.0, 0.42), "DEF_Hips"),
        ("DEF_Shin.L", (0.12, 0.0, 0.42), (0.12, 0.0, 0.05), "DEF_Thigh.L"),
        ("DEF_Thigh.R", (-0.12, 0.0, 0.8), (-0.12, 0.0, 0.42), "DEF_Hips"),
        ("DEF_Shin.R", (-0.12, 0.0, 0.42), (-0.12, 0.0, 0.05), "DEF_Thigh.R"),
    ]
    created: dict[str, object] = {}
    for bname, head, tail, parent in specs:
        bone = eb.new(bname)
        bone.head = Vector(head)
        bone.tail = Vector(tail)
        bone.use_deform = True
        if parent:
            bone.parent = created[parent]
        created[bname] = bone
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj.select_set(False)
    return arm_obj


def make_boxes_mesh(
    name: str = "AI_Char",
    cuts: int = 3,
    dust: int = 2,
    accessory: bool = False,
) -> bpy.types.Object:
    """Humanoid box soup with detached dust shells, UVs, and optional rigid accessory."""
    mesh = bpy.data.meshes.new(f"{name}_Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    parts = [
        ((0.0, 0.0, 1.15), (0.30, 0.18, 0.65)),
        ((0.0, 0.0, 1.60), (0.22, 0.22, 0.26)),
        ((0.38, 0.0, 1.35), (0.52, 0.12, 0.12)),
        ((-0.38, 0.0, 1.35), (0.52, 0.12, 0.12)),
        ((0.12, 0.0, 0.42), (0.14, 0.14, 0.78)),
        ((-0.12, 0.0, 0.42), (0.14, 0.14, 0.78)),
    ]
    for center, dims in parts:
        ret = bmesh.ops.create_cube(bm, size=1.0)
        for vert in ret["verts"]:
            vert.co.x = vert.co.x * dims[0] + center[0]
            vert.co.y = vert.co.y * dims[1] + center[1]
            vert.co.z = vert.co.z * dims[2] + center[2]
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=cuts, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))

    if accessory:
        ret = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=0.14)
        for vert in ret["verts"]:
            vert.co += Vector((0.0, 0.0, 1.78))
    for idx in range(dust):
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.008)
        for vert in ret["verts"]:
            vert.co += Vector((0.9 + idx * 0.05, 0.0, 0.2))

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        for loop in face.loops:
            loop[uv_layer].uv = (loop.vert.co.x * 0.5 + 0.5, loop.vert.co.z * 0.5)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def make_dense_mesh(
    name: str = "DenseSculpt",
    u_segments: int = 240,
    v_segments: int = 240,
    accessory: bool = True,
    dust: int = 3,
) -> bpy.types.Object:
    """Dense AI-style sculpt: 1 body shell + optional accessory + dust shells, >100k tris."""
    mesh = bpy.data.meshes.new(f"{name}_Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    ret = bmesh.ops.create_uvsphere(bm, u_segments=u_segments, v_segments=v_segments, radius=1.0)
    for vert in ret["verts"]:
        vert.co = Vector((vert.co.x * 0.45, vert.co.y * 0.28, vert.co.z * 0.95 + 0.95))
    if accessory:
        ret = bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=40, radius=0.18)
        for vert in ret["verts"]:
            vert.co += Vector((0.0, 0.0, 1.75))
    for idx in range(dust):
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.01)
        for vert in ret["verts"]:
            vert.co += Vector((0.9 + idx * 0.05, 0.0, 0.2))
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        for loop in face.loops:
            loop[uv_layer].uv = (loop.vert.co.x * 0.5 + 0.5, loop.vert.co.z * 0.5)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


# ---------------------------------------------------------------------------
# 1. Version, manifest, preset tables
# ---------------------------------------------------------------------------


def test_1_presets_definition() -> None:
    print("1. Version, manifest and preset tables", flush=True)
    check("bl_info version is (0, 4, 0)", cageskin.bl_info.get("version") == (0, 4, 0), str(cageskin.bl_info.get("version")))
    check(
        "bl_info declares Blender 4.2 minimum",
        cageskin.bl_info.get("blender") == (4, 2, 0),
        str(cageskin.bl_info.get("blender")),
    )

    manifest_path = os.path.join(REPO_ROOT, "cageskin", "blender_manifest.toml")
    manifest = ""
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = handle.read()
    check("blender_manifest.toml exists", bool(manifest), manifest_path)
    check('manifest version is "0.4.0"', 'version = "0.4.0"' in manifest)
    check("manifest license is GPL-3.0-or-later", 'SPDX:GPL-3.0-or-later' in manifest)
    check("manifest blender_version_min is 4.2.0", 'blender_version_min = "4.2.0"' in manifest)
    check("manifest id is cageskin", 'id = "cageskin"' in manifest)

    preset_ids = cageskin_presets.list_source_preset_ids()
    check(
        "three source presets registered in roadmap order",
        preset_ids == ("HUNYUAN_RODIN", "MESHY_TRIPO", "HIGH_DENSITY_SCULPT"),
        str(preset_ids),
    )

    hunyuan = cageskin_presets.get_source_preset("HUNYUAN_RODIN")
    check("Hunyuan/Rodin: voxel_resolution == 72", hunyuan["voxel_resolution"] == 72, str(hunyuan))
    check("Hunyuan/Rodin: dust purge on", hunyuan["remove_dust"] is True)
    check("Hunyuan/Rodin: 4-cap", hunyuan["max_influences"] == 4)
    check("Hunyuan/Rodin: rigid islands OFF", hunyuan["rigid_island_mode"] == "OFF")
    check("Hunyuan/Rodin: high-density fast path off", hunyuan["high_density_mode"] is False)

    meshy = cageskin_presets.get_source_preset("MESHY_TRIPO")
    check("Meshy/Tripo: voxel_resolution == 64", meshy["voxel_resolution"] == 64, str(meshy))
    check("Meshy/Tripo: rigid island mode AUTO", meshy["rigid_island_mode"] == "AUTO")
    check("Meshy/Tripo: 4-cap", meshy["max_influences"] == 4)
    check("Meshy/Tripo: dust purge on", meshy["remove_dust"] is True)

    dense = cageskin_presets.get_source_preset("HIGH_DENSITY_SCULPT")
    check("High-Density: proxy resolution 80", dense["voxel_resolution"] == 80, str(dense))
    check("High-Density: fast path enabled", dense["high_density_mode"] is True)
    check("High-Density: 4-cap", dense["max_influences"] == 4)

    enum_items = cageskin_presets.source_preset_enum_items(None, bpy.context)
    check(
        "preset enum exposes the 3 identifiers",
        [item[0] for item in enum_items] == ["HUNYUAN_RODIN", "MESHY_TRIPO", "HIGH_DENSITY_SCULPT"],
        str(enum_items),
    )
    check(
        "preset enum items are cached (stable list identity)",
        cageskin_presets.source_preset_enum_items(None, bpy.context) is enum_items,
    )
    check(
        "unknown preset raises ValueError",
        _raises(ValueError, lambda: cageskin_presets.get_source_preset("NOPE")),
    )


def _raises(exc_type: type[BaseException], fn) -> bool:
    try:
        fn()
    except exc_type:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


# ---------------------------------------------------------------------------
# 2. Preset apply, user override, shape keys
# ---------------------------------------------------------------------------


def test_2_preset_apply_and_override() -> None:
    print("2. Preset apply, user override and shape keys", flush=True)
    reset_scene()
    props = bpy.context.scene.cageskin

    params = cageskin_presets.apply_source_preset(props, "HUNYUAN_RODIN")
    check("apply_source_preset returns the applied params", params["voxel_resolution"] == 72)
    check("source_preset reflects applied id", props.source_preset == "HUNYUAN_RODIN", props.source_preset)
    check("voxel_resolution written", props.voxel_resolution == 72, str(props.voxel_resolution))
    check("rigid_island_mode written", props.rigid_island_mode == "OFF", props.rigid_island_mode)
    check("max_influences written", props.max_influences == 4, str(props.max_influences))
    check("status message populated", "Hunyuan" in props.last_status, props.last_status)

    # A user tweak after the preset must survive until the next preset change.
    props.voxel_resolution = 33
    props.max_influences = 2
    check("user override persists (voxel_resolution)", props.voxel_resolution == 33)
    check("user override persists (max_influences)", props.max_influences == 2)

    # Switching the enum re-applies the preset values (documented 1-click behaviour).
    props.source_preset = "HIGH_DENSITY_SCULPT"
    check("enum switch applies preset (voxel 80)", props.voxel_resolution == 80, str(props.voxel_resolution))
    check("enum switch applies preset (fast path on)", props.high_density_mode is True)
    check("enum switch overwrites the previous override", props.max_influences == 4)
    check("status updated on enum switch", "High" in props.last_status, props.last_status)

    # Operator path.
    ret = bpy.ops.cageskin.apply_preset(preset_id="MESHY_TRIPO")
    check("apply_preset operator finishes", ret == {"FINISHED"}, str(ret))
    check("operator applies voxel 64", props.voxel_resolution == 64, str(props.voxel_resolution))
    check("operator applies rigid AUTO", props.rigid_island_mode == "AUTO", props.rigid_island_mode)
    check(
        "operator rejects unknown preset",
        _raises(RuntimeError, lambda: bpy.ops.cageskin.apply_preset(preset_id="NOPE")),
    )
    check(
        "unknown preset leaves previous values untouched",
        props.voxel_resolution == 64 and props.source_preset == "MESHY_TRIPO",
        f"{props.voxel_resolution}/{props.source_preset}",
    )

    # Preset + shape keys: applying a preset must not touch shape keys or crash.
    reset_scene()
    props = bpy.context.scene.cageskin
    mesh_obj = make_boxes_mesh(cuts=2)
    mesh_obj.shape_key_add(name="Basis", from_mix=False)
    smile = mesh_obj.shape_key_add(name="Smile", from_mix=False)
    smile.data[0].co.z += 0.02
    for preset_id in ("HUNYUAN_RODIN", "MESHY_TRIPO", "HIGH_DENSITY_SCULPT"):
        cageskin_presets.apply_source_preset(props, preset_id)
    check(
        "presets never destroy shape keys",
        mesh_obj.data.shape_keys is not None and len(mesh_obj.data.shape_keys.key_blocks) == 2,
        str(mesh_obj.data.shape_keys),
    )
    check("presets do not add modifiers", len(mesh_obj.modifiers) == 0, str([m.name for m in mesh_obj.modifiers]))

    # Full pipeline still works on a shape-keyed mesh with the high-density preset.
    reset_scene()
    props = bpy.context.scene.cageskin
    arm = make_rig()
    mesh_obj = make_boxes_mesh(cuts=3)
    mesh_obj.shape_key_add(name="Basis", from_mix=False)
    mesh_obj.shape_key_add(name="Smile", from_mix=False)
    cageskin_presets.apply_source_preset(props, "HIGH_DENSITY_SCULPT")
    props.voxel_resolution = 40  # keep the run fast
    props.target_mesh = mesh_obj
    props.target_armature = arm
    ret = bpy.ops.cageskin.prep_and_skin()
    check("prep_and_skin with HIGH_DENSITY preset on shape-keyed mesh", ret == {"FINISHED"}, str(ret))
    check(
        "shape keys survive the whole pipeline",
        len(mesh_obj.data.shape_keys.key_blocks) == 2,
        str(mesh_obj.data.shape_keys),
    )
    orphans, over_limit, max_seen = inspect_weights(mesh_obj, armature_obj=arm)
    check(
        "pipeline leaves 0 orphan vertices",
        len(orphans) == 0 and over_limit == 0 and max_seen <= 4,
        f"orphans={len(orphans)} over={over_limit} maxW={max_seen}",
    )


# ---------------------------------------------------------------------------
# 3. Preset + Edit/Pose mode
# ---------------------------------------------------------------------------


def test_3_preset_mode_safety() -> None:
    print("3. Preset switching in Edit and Pose mode", flush=True)
    reset_scene()
    props = bpy.context.scene.cageskin
    arm = make_rig()
    mesh_obj = make_boxes_mesh(cuts=2)

    bpy.context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        cageskin_presets.apply_source_preset(props, "MESHY_TRIPO")
        check("preset applies from Edit Mode", props.voxel_resolution == 64, str(props.voxel_resolution))
    except Exception as exc:  # noqa: BLE001
        check("preset applies from Edit Mode", False, repr(exc))
    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    try:
        ret = bpy.ops.cageskin.apply_preset(preset_id="HUNYUAN_RODIN")
        check("apply_preset operator runs from Pose Mode", ret == {"FINISHED"}, str(ret))
        check("preset values applied from Pose Mode", props.voxel_resolution == 72, str(props.voxel_resolution))
    except Exception as exc:  # noqa: BLE001
        check("apply_preset operator runs from Pose Mode", False, repr(exc))
    bpy.ops.object.mode_set(mode="OBJECT")

    # Editing the enum while in Pose mode must not leave the rig in a broken state.
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    props.source_preset = "HIGH_DENSITY_SCULPT"
    pose_bones = len(arm.pose.bones)
    check("enum switch in Pose Mode keeps pose bones", pose_bones == 11, str(pose_bones))
    check("enum switch in Pose Mode preserves the mode", arm.mode == "POSE", arm.mode)
    bpy.ops.object.mode_set(mode="OBJECT")


# ---------------------------------------------------------------------------
# 4. Synergy: no sibling installed
# ---------------------------------------------------------------------------


def test_4_synergy_without_siblings() -> None:
    print("4. Suite synergy with zero siblings installed", flush=True)
    reset_scene()

    statuses = detect_sibling_addons(active_addon_keys=())
    check("detection returns the 4 supported siblings", len(statuses) == 4, str(sorted(statuses)))
    check(
        "all siblings report not installed",
        all(not status.installed for status in statuses.values()),
        str({k: v.installed for k, v in statuses.items()}),
    )
    check(
        "no sibling reports addon_active",
        all(not status.addon_active for status in statuses.values()),
    )
    check(
        "no sibling reports op_available",
        all(not status.op_available for status in statuses.values()),
    )

    # Real preferences (factory startup) must be safe too.
    try:
        live = detect_sibling_addons()
        check("detect_sibling_addons() reads live prefs without raising", len(live) == 4, str(len(live)))
    except Exception as exc:  # noqa: BLE001
        check("detect_sibling_addons() reads live prefs without raising", False, repr(exc))

    arm = make_rig()
    mesh_obj = make_boxes_mesh(cuts=1)
    for target in ("CTRL_DEF", "ACTD", "IUV", "FLEXFORGE"):
        try:
            ok, message = handoff_to_sibling(
                bpy.context, target, mesh_obj=mesh_obj, arm_obj=arm
            )
            check(
                f"handoff {target} fails gracefully with no sibling",
                ok is False and isinstance(message, str) and message,
                f"ok={ok} msg={message}",
            )
        except Exception as exc:  # noqa: BLE001
            check(f"handoff {target} fails gracefully with no sibling", False, repr(exc))

    ok, message = handoff_to_sibling(bpy.context, "NOPE", mesh_obj=mesh_obj, arm_obj=arm)
    check("unknown handoff target is rejected", ok is False and "NOPE" in message, message)

    missing_arm_ok, missing_arm_msg = handoff_to_sibling(
        bpy.context, "CTRL_DEF", mesh_obj=mesh_obj, arm_obj=None
    )
    check(
        "handoff without armature returns a message (not a crash)",
        missing_arm_ok is False and isinstance(missing_arm_msg, str) and missing_arm_msg,
        missing_arm_msg,
    )
    synergy_source_path = os.path.join(REPO_ROOT, "cageskin", "cageskin_synergy.py")
    with open(synergy_source_path, "r", encoding="utf-8") as handle:
        synergy_source = handle.read()
    hard_imports = [
        name
        for name in ("ctrl_def", "actd", "intelligent_uv", "flexforge")
        if re.search(rf"^\s*(?:import|from)\s+{name}\b", synergy_source, re.MULTILINE)
    ]
    check(
        "zero hard dependency: no sibling import statements in synergy",
        not hard_imports,
        str(hard_imports),
    )


# ---------------------------------------------------------------------------
# 5. Synergy: fake siblings, partial installs
# ---------------------------------------------------------------------------


class _FakeOperatorRegistry:
    """Register throwaway sibling operators (same namespace as the real add-ons)."""

    def __init__(self) -> None:
        self._classes: list[type] = []

    def add(self, class_name: str, idname: str, behaviour=None, poll_ok: bool = True) -> type:
        def execute(_self, context):  # noqa: ANN001
            if behaviour is not None:
                return behaviour(context)
            return {"FINISHED"}

        namespace: dict[str, object] = {
            "bl_idname": idname,
            "bl_label": f"Fake {class_name}",
            "bl_options": {"REGISTER"},
            "execute": execute,
        }
        if not poll_ok:
            namespace["poll"] = classmethod(lambda cls, _context: False)

        cls = type(class_name, (bpy.types.Operator,), namespace)
        bpy.utils.register_class(cls)
        self._classes.append(cls)
        return cls

    def clear(self) -> None:
        for cls in reversed(self._classes):
            try:
                bpy.utils.unregister_class(cls)
            except RuntimeError:
                pass
        self._classes.clear()


def test_5_synergy_partial_and_fake_siblings() -> None:
    print("5. Suite synergy detection with fake / partial siblings", flush=True)
    reset_scene()
    registry = _FakeOperatorRegistry()
    original_reader = cageskin_synergy._read_active_addon_keys
    try:
        # (a) Nothing registered -> still clean.
        statuses = detect_sibling_addons(active_addon_keys=("ctrl_def",))
        check(
            "addon listed but operator missing == not installed (partial install)",
            statuses["CTRL_DEF"].installed is False
            and statuses["CTRL_DEF"].addon_active is True
            and statuses["CTRL_DEF"].op_available is False,
            str(statuses["CTRL_DEF"]),
        )

        # (b) Operator registered under the expected class name.
        registry.add("CTRL_DEF_OT_auto_rig_template", "ctrl_def.auto_rig_template")
        statuses = detect_sibling_addons(active_addon_keys=("ctrl_def",))
        check(
            "sibling with matching class name is detected",
            statuses["CTRL_DEF"].installed is True,
            str(statuses["CTRL_DEF"]),
        )
        registry.clear()

        # (c) REGRESSION v0.4.0 bug #2: operator registered under a DIFFERENT class name
        # (real-world add-ons do this) must still be detected via the bpy.ops namespace.
        registry.add("TotallyDifferentClass", "ctrl_def.auto_rig_template")
        check(
            "operator_available() sees namespaced operators",
            operator_available("ctrl_def.auto_rig_template") is True,
        )
        check(
            "operator_available() rejects unknown operators",
            operator_available("ctrl_def.nope_nope") is False
            and operator_available("") is False
            and operator_available("noseparator") is False,
        )
        statuses = detect_sibling_addons(active_addon_keys=("ctrl_def",))
        check(
            "sibling detected despite a different operator class name",
            statuses["CTRL_DEF"].installed is True,
            str(statuses["CTRL_DEF"]),
        )

        # (d) Operator present but add-on not enabled -> hidden (no hard dependency).
        statuses = detect_sibling_addons(active_addon_keys=())
        check(
            "operator without the add-on enabled is not advertised",
            statuses["CTRL_DEF"].installed is False and statuses["CTRL_DEF"].op_available is True,
            str(statuses["CTRL_DEF"]),
        )

        # (e) Blender-extension style keys ("bl_ext.user_default.ctrl_def") match too.
        statuses = detect_sibling_addons(active_addon_keys=("bl_ext.user_default.ctrl_def",))
        check(
            "extension-style addon keys are matched",
            statuses["CTRL_DEF"].installed is True,
            str(statuses["CTRL_DEF"]),
        )
        statuses = detect_sibling_addons(active_addon_keys=("CTRL_DEF",))
        check("addon key matching is case-insensitive", statuses["CTRL_DEF"].installed is True)
        registry.clear()

        # (f) All four siblings at once, each under a different class name.
        registry.add("X1", "ctrl_def.auto_rig_template")
        registry.add("X2", "intelligent_uv.check")
        registry.add("X3", "actd.apply_transforms")
        registry.add("X4", "flexforge.apply_full_body")
        cageskin_synergy._read_active_addon_keys = lambda: (
            "ctrl_def",
            "intelligent_uv",
            "auto_copy_transforms_def",
            "flexforge",
        )
        live = detect_sibling_addons()
        check(
            "all four siblings detected simultaneously",
            all(status.installed for status in live.values()),
            str({k: v.installed for k, v in live.items()}),
        )
        check(
            "resolved operator idnames match the specs",
            live["CTRL_DEF"].op_idname == "ctrl_def.auto_rig_template"
            and live["IUV"].op_idname == "intelligent_uv.check"
            and live["ACTD"].op_idname == "actd.apply_transforms"
            and live["FLEXFORGE"].op_idname == "flexforge.apply_full_body",
            str({k: v.op_idname for k, v in live.items()}),
        )

        # (g) Footer labels of all detected siblings resolve in EN and IT.
        sibling_keys = [status.label_key for status in live.values()]
        labels_en = [tr(key, "en") for key in sibling_keys]
        labels_it = [tr(key, "it") for key in sibling_keys]
        check(
            "every sibling footer label is translated EN/IT",
            all(label and label != key for label, key in zip(labels_en, sibling_keys))
            and all(label and label != key for label, key in zip(labels_it, sibling_keys)),
            f"en={labels_en} it={labels_it}",
        )
    finally:
        cageskin_synergy._read_active_addon_keys = original_reader
        registry.clear()


# ---------------------------------------------------------------------------
# 6. Synergy handoff isolation
# ---------------------------------------------------------------------------


def test_6_synergy_handoff_isolation() -> None:
    print("6. Suite synergy handoff execution and isolation", flush=True)
    reset_scene()
    registry = _FakeOperatorRegistry()
    original_reader = cageskin_synergy._read_active_addon_keys
    observed: dict[str, object] = {}
    try:
        def success_behaviour(context):  # noqa: ANN001
            active = context.view_layer.objects.active
            observed["active"] = active.name if active else None
            observed["mode"] = getattr(active, "mode", None)
            observed["selected"] = sorted(obj.name for obj in context.selected_objects)
            return {"FINISHED"}

        registry.add("FakeCTRL", "ctrl_def.auto_rig_template", success_behaviour)
        cageskin_synergy._read_active_addon_keys = lambda: ("ctrl_def",)

        arm = make_rig()
        mesh_obj = make_boxes_mesh(cuts=1)
        bpy.ops.object.select_all(action="DESELECT")
        mesh_obj.select_set(True)
        bpy.context.view_layer.objects.active = mesh_obj

        ok, message = handoff_to_sibling(bpy.context, "CTRL_DEF", mesh_obj=mesh_obj, arm_obj=arm)
        check("handoff to a detected sibling finishes", ok is True, message)
        check(
            "handoff activates the armature for the sibling",
            observed.get("active") == arm.name,
            str(observed),
        )
        check(
            "handoff message names the target",
            "CTRL_DEF" in message,
            message,
        )
        check(
            "handoff restores the previous active object",
            bpy.context.view_layer.objects.active == mesh_obj,
            str(getattr(bpy.context.view_layer.objects.active, "name", None)),
        )
        check(
            "handoff restores the previous selection",
            [obj.name for obj in bpy.context.selected_objects] == [mesh_obj.name],
            str([obj.name for obj in bpy.context.selected_objects]),
        )

        # Sibling raising an exception must not break CageSkin.
        registry.clear()

        def boom(_context):  # noqa: ANN001
            raise RuntimeError("sibling exploded")

        registry.add("FakeBoom", "ctrl_def.auto_rig_template", boom)
        ok, message = handoff_to_sibling(bpy.context, "CTRL_DEF", mesh_obj=mesh_obj, arm_obj=arm)
        check(
            "sibling exception is contained",
            ok is False and "sibling exploded" in message,
            message,
        )
        check(
            "selection restored after sibling exception",
            bpy.context.view_layer.objects.active == mesh_obj,
            str(getattr(bpy.context.view_layer.objects.active, "name", None)),
        )
        check(
            "CageSkin operators still work after a sibling exception",
            bpy.ops.cageskin.audit_mesh.poll() is True,
        )
        registry.clear()

        # Sibling operator with a failing poll -> friendly message, no crash.
        registry.add("FakePoll", "ctrl_def.auto_rig_template", poll_ok=False)
        ok, message = handoff_to_sibling(bpy.context, "CTRL_DEF", mesh_obj=mesh_obj, arm_obj=arm)
        check(
            "failed sibling poll returns a message",
            ok is False and "ctrl_def.auto_rig_template" in message,
            message,
        )
        registry.clear()

        # Cancelled sibling operator.
        registry.add("FakeCancel", "ctrl_def.auto_rig_template", lambda _ctx: {"CANCELLED"})
        ok, message = handoff_to_sibling(bpy.context, "CTRL_DEF", mesh_obj=mesh_obj, arm_obj=arm)
        check("cancelled sibling reports a failure", ok is False and "CTRL_DEF" in message, message)
        registry.clear()

        # Pose-mode handoff (ACTD) must restore the caller's mode.
        registry.add("FakeACTD", "actd.apply_transforms", success_behaviour)
        cageskin_synergy._read_active_addon_keys = lambda: ("auto_copy_transforms_def",)
        bpy.ops.object.select_all(action="DESELECT")
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="POSE")
        ok, message = handoff_to_sibling(bpy.context, "ACTD", mesh_obj=mesh_obj, arm_obj=arm)
        check("ACTD handoff finishes from Pose Mode", ok is True, message)
        check(
            "ACTD handoff runs the sibling in POSE mode",
            observed.get("mode") == "POSE",
            str(observed.get("mode")),
        )
        check("handoff restores the caller Pose Mode", arm.mode == "POSE", arm.mode)
        bpy.ops.object.mode_set(mode="OBJECT")
    finally:
        cageskin_synergy._read_active_addon_keys = original_reader
        registry.clear()
        if arm.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")


# ---------------------------------------------------------------------------
# 7. i18n dictionary
# ---------------------------------------------------------------------------


def _collect_used_i18n_keys() -> set[str]:
    keys: set[str] = set()
    pattern = re.compile(r'(?:tr|_tr|_format_msg|format_message|has_key)\(\s*"([a-z0-9_.]+)"')
    pkg_dir = os.path.join(REPO_ROOT, "cageskin")
    for filename in sorted(os.listdir(pkg_dir)):
        if not filename.endswith(".py"):
            continue
        with open(os.path.join(pkg_dir, filename), "r", encoding="utf-8") as handle:
            keys.update(pattern.findall(handle.read()))
    keys.update(spec.label_key for spec in cageskin_synergy._SIBLING_SPECS)
    keys.update(cageskin_presets._PRESET_META[preset_id][0] for preset_id in cageskin_presets.SOURCE_PRESETS)
    keys.update(cageskin_presets._PRESET_META[preset_id][2] for preset_id in cageskin_presets.SOURCE_PRESETS)
    return keys


def _format_placeholders(template: str) -> set[str]:
    return set(re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)[^}]*\}", template))


def test_7_i18n_dictionary() -> None:
    print("7. Bilingual i18n dictionary (EN/IT)", flush=True)
    tables = cageskin_i18n.dictionaries()
    check("EN and IT dictionaries both exist", set(tables) == {"en", "it"}, str(sorted(tables)))
    en, it = tables["en"], tables["it"]
    check("EN/IT key sets are identical", set(en) == set(it), f"only_en={sorted(set(en) - set(it))}")
    check(
        "missing_translation_keys() reports nothing",
        all(not missing for missing in cageskin_i18n.missing_translation_keys().values()),
        str(cageskin_i18n.missing_translation_keys()),
    )
    check("dictionary has a meaningful size (>= 90 entries)", len(en) >= 90, str(len(en)))

    used = _collect_used_i18n_keys()
    missing_en = sorted(key for key in used if key not in en)
    missing_it = sorted(key for key in used if key not in it)
    check("every i18n key used in the package exists in EN", not missing_en, str(missing_en))
    check("every i18n key used in the package exists in IT", not missing_it, str(missing_it))
    check("no empty translations", all(value.strip() for value in list(en.values()) + list(it.values())))

    placeholder_mismatch = []
    for key in sorted(en):
        if _format_placeholders(en[key]) != _format_placeholders(it[key]):
            placeholder_mismatch.append(key)
    check(
        "EN/IT format placeholders match for every key",
        not placeholder_mismatch,
        str(placeholder_mismatch),
    )

    check("tr() returns Italian when forced", tr("sec.audit", "it") == "1. Analisi", tr("sec.audit", "it"))
    check("tr() returns English when forced", tr("sec.audit", "en") == "1. Audit", tr("sec.audit", "en"))
    check("tr() falls back to the key for unknown entries", tr("does.not.exist", "it") == "does.not.exist")
    check("tr() accepts locale strings", tr("sec.audit", "it_IT") == "1. Analisi", tr("sec.audit", "it_IT"))
    check("tr() accepts en_US", tr("sec.audit", "en_US") == "1. Audit")
    check("has_key() works per language", cageskin_i18n.has_key("sec.audit", "it") and not cageskin_i18n.has_key("nope", "it"))
    check(
        "available_keys() matches the dictionary",
        set(cageskin_i18n.available_keys("it")) == set(it),
        str(len(cageskin_i18n.available_keys("it"))),
    )

    # ui_language property drives resolution.
    reset_scene()
    props = bpy.context.scene.cageskin
    props.ui_language = "IT"
    check("ui_language=IT forces Italian", tr("sec.targets") == "Target", tr("sec.targets"))
    props.ui_language = "EN"
    check("ui_language=EN forces English", tr("sec.targets") == "Targets", tr("sec.targets"))
    props.ui_language = "AUTO"
    check("ui_language=AUTO resolves without raising", tr("sec.targets") in ("Targets", "Target"), tr("sec.targets"))

    # Message templates must format in both languages with representative values.
    numeric_fields = {
        "faces", "rigid", "pruned", "orphans", "maxw", "rescued", "before", "after", "norm",
        "dust", "kept", "zero", "loose", "islands", "verts", "poses", "bones", "fixed",
        "s_before", "s_after", "steps", "skipped", "pairs", "matched", "asym", "mod",
        "maxd", "meand", "over", "valid",
    }
    format_failures: list[str] = []
    for lang in ("en", "it"):
        for key in sorted(en):
            template = tables[lang][key]
            if "{" not in template:
                continue
            values = {
                field: (1.5 if field in {"s_before", "s_after", "maxd", "meand"} else 7)
                if field in numeric_fields
                else "X"
                for field in _format_placeholders(template)
            }
            try:
                tables[lang][key].format(**values)
            except (KeyError, IndexError, ValueError) as exc:
                format_failures.append(f"{lang}:{key}:{exc}")
    check("every message template formats cleanly EN/IT", not format_failures, str(format_failures[:5]))
    check(
        "format_message() renders localized text",
        cageskin_i18n.format_message("msg.preset_applied", "it", preset="X") == "Preset applicato: X",
        cageskin_i18n.format_message("msg.preset_applied", "it", preset="X"),
    )

    # Operator tooltips are localized.
    tooltip_failures = []
    for cls in cageskin.CLASSES:
        description = getattr(cls, "description", None)
        if description is None:
            continue
        for lang in ("en", "it"):
            try:
                text = description(bpy.context, None)
            except TypeError:
                text = description.__func__(cls, bpy.context, None) if hasattr(description, "__func__") else ""
            if not isinstance(text, str) or not text.strip():
                tooltip_failures.append(f"{cls.__name__}:{lang}:empty")
    check("every operator exposes a non-empty tooltip", not tooltip_failures, str(tooltip_failures[:5]))


# ---------------------------------------------------------------------------
# 8. UI probe gate EN/IT
# ---------------------------------------------------------------------------


def test_8_ui_probe_en_it() -> None:
    print("8. UI probe gate (EN/IT, Sidebar truncation)", flush=True)
    report_en = cageskin_ui.ui_probe_report("en")
    report_it = cageskin_ui.ui_probe_report("it")
    print(
        f"    [INFO] probe EN flagged={report_en['flagged']} widest={report_en['widest_px']}px | "
        f"IT flagged={report_it['flagged']} widest={report_it['widest_px']}px"
    )
    check("UI probe EN flagged=0", report_en["flagged"] == 0, str(report_en["flags"]))
    check("UI probe IT flagged=0", report_it["flagged"] == 0, str(report_it["flags"]))
    check(
        "UI probe checks every panel label",
        report_en["checked"] == len(cageskin_ui.UI_KEYS) + len(cageskin_ui.PRESET_LABEL_KEYS),
        str(report_en["checked"]),
    )
    check(
        "widest EN label fits the Sidebar budget",
        float(report_en["widest_px"]) <= cageskin_ui.LABEL_BUDGET_PX,
        f"{report_en['widest_px']} > {cageskin_ui.LABEL_BUDGET_PX}",
    )
    check(
        "widest IT label fits the Sidebar budget",
        float(report_it["widest_px"]) <= cageskin_ui.LABEL_BUDGET_PX,
        f"{report_it['widest_px']} > {cageskin_ui.LABEL_BUDGET_PX}",
    )

    # The probe must actually bite when a translation is broken.
    original = cageskin_i18n._I18N["it"]["sec.audit"]
    try:
        cageskin_i18n._I18N["it"]["sec.audit"] = "Analisi " * 20
        broken = cageskin_ui.ui_probe_report("it")
        check("probe flags an over-wide Italian label", broken["flagged"] >= 1, str(broken["flags"]))
        cageskin_i18n._I18N["it"]["sec.audit"] = "sec.audit"
        missing = cageskin_ui.ui_probe_report("it")
        check("probe flags a missing translation", missing["flagged"] >= 1, str(missing["flags"]))
    finally:
        cageskin_i18n._I18N["it"]["sec.audit"] = original
    check("probe recovers after restoring the dictionary", cageskin_ui.ui_probe_report("it")["flagged"] == 0)

    # Inventory drift guard: every key must be drawn (literally or via a sibling spec).
    draw_source = inspect.getsource(cageskin_ui.CAGESKIN_PT_main.draw)
    sibling_keys = set(cageskin_synergy.sibling_label_keys())
    drifted = [
        key
        for key, _kind in cageskin_ui.UI_KEYS
        if key not in sibling_keys and f'"{key}"' not in draw_source
    ]
    check("every UI_KEYS entry is rendered by the panel", not drifted, str(drifted))

    # Wrapped status messages must fit the Sidebar too.
    too_wide: list[str] = []
    for key in sorted(cageskin_i18n.dictionaries()["en"]):
        for lang in ("en", "it"):
            template = cageskin_i18n.dictionaries()[lang][key]
            sample = re.sub(r"\{[^}]*\}", "9999", template)
            for line in cageskin_ui._wrap_lines(sample, width=cageskin_ui.WRAP_CHARS):
                if cageskin_ui._measure_text(line) > cageskin_ui.LABEL_BUDGET_PX:
                    too_wide.append(f"{lang}:{key}:{line}")
    check("wrapped status lines fit the Sidebar", not too_wide, str(too_wide[:3]))

    # The footer reflects the detection result (no siblings in factory startup).
    reset_scene()
    props = bpy.context.scene.cageskin
    props.ui_language = "IT"
    statuses = detect_sibling_addons(active_addon_keys=())
    check(
        "footer falls back to the localized empty message",
        not any(status.installed for status in statuses.values())
        and tr("msg.synergy_none") == "Nessun addon suite attivo",
        tr("msg.synergy_none"),
    )
    props.ui_language = "AUTO"


# ---------------------------------------------------------------------------
# 9. High-density performance (100k+ triangles)
# ---------------------------------------------------------------------------


def test_9_high_density_performance() -> None:
    print("9. High-density performance on 100k+ triangles", flush=True)
    reset_scene()
    props = bpy.context.scene.cageskin
    arm = make_rig()
    mesh_obj = make_dense_mesh()
    tris = len(mesh_obj.data.polygons)
    verts = len(mesh_obj.data.vertices)
    check("stress mesh has 100k+ triangles", tris >= 100_000, f"{tris:,} tris")
    print(f"    [INFO] stress mesh: {tris:,} tris / {verts:,} verts")

    t0 = time.perf_counter()
    report = audit_mesh(mesh_obj, arm)
    audit_ms = (time.perf_counter() - t0) * 1000.0
    bench("audit 117k tris", audit_ms, f"islands={report.island_count} dust={report.dust_island_count}")
    check(
        f"audit of 100k+ tris completes under {HIGH_DENSITY_BUDGET_MS / 1000.0:.2f} s",
        audit_ms < HIGH_DENSITY_BUDGET_MS,
        f"{audit_ms:.1f} ms",
    )
    check(
        "audit finds the dust shells on the dense mesh",
        report.dust_island_count >= 1,
        str(report.dust_island_count),
    )

    cageskin_presets.apply_source_preset(props, "HIGH_DENSITY_SCULPT")
    props.target_mesh = mesh_obj
    props.target_armature = arm
    obj_hd = make_dense_mesh(name="DenseHD")
    props.target_mesh = obj_hd
    obj_hd.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm

    t0 = time.perf_counter()
    hd_res = proxy_skin_mesh(
        bpy.context,
        obj_hd,
        arm,
        voxel_resolution=props.voxel_resolution,
        max_influences=props.max_influences,
        rigid_island_mode=props.rigid_island_mode,
        anti_bleed=props.anti_bleed,
        high_density_mode=True,
    )
    hd_ms = (time.perf_counter() - t0) * 1000.0
    bench(
        "pipeline 117k tris (high-density)",
        hd_ms,
        f"method={hd_res.skin_method} orphans={hd_res.qa.orphans_after}",
    )
    check(
        f"high-density pipeline completes under {HIGH_DENSITY_BUDGET_MS / 1000.0:.2f} s",
        hd_ms < HIGH_DENSITY_BUDGET_MS,
        f"{hd_ms:.1f} ms",
    )
    check("high-density flag is reported", hd_res.high_density_used is True, str(hd_res))
    check("high-density pipeline leaves 0 orphans", hd_res.qa.orphans_after == 0, str(hd_res.qa))
    check("high-density pipeline respects the 4-cap", hd_res.qa.max_influences_after <= 4, str(hd_res.qa))

    # Large partial transfer (shape keys) exercises the BVHTree chunking path.
    # Each variant is timed on the transfer itself (min of 3 runs) so the number is not
    # diluted by proxy baking, anti-bleed work or allocator warm-up.
    original_vectorized = ps._transfer_weights_bvhtree_numpy
    original_scalar = ps._transfer_weights_bvhtree
    samples: dict[str, list[float]] = {"numpy": [], "legacy": []}
    calls = {"numpy": 0, "legacy": 0}

    def timed_numpy(*args, **kwargs):
        calls["numpy"] += 1
        t0 = time.perf_counter()
        try:
            return original_vectorized(*args, **kwargs)
        finally:
            samples["numpy"].append((time.perf_counter() - t0) * 1000.0)

    def timed_legacy(proxy_obj, mesh_obj, deform_names, target_vert_indices=None, chunk_size=8192, **_kw):
        calls["legacy"] += 1
        t0 = time.perf_counter()
        try:
            return original_scalar(
                proxy_obj,
                mesh_obj,
                deform_names,
                target_vert_indices=target_vert_indices,
                chunk_size=ps.HIGH_DENSITY_TRANSFER_CHUNK_VERTS,
                vectorized_min_verts=10**9,
            )
        finally:
            samples["legacy"].append((time.perf_counter() - t0) * 1000.0)

    def run_variant(label: str, force_scalar: bool):
        if force_scalar:
            ps._transfer_weights_bvhtree = timed_legacy
            ps._transfer_weights_bvhtree_numpy = original_vectorized
        else:
            ps._transfer_weights_bvhtree = original_scalar
            ps._transfer_weights_bvhtree_numpy = timed_numpy
        reset_scene()
        arm_v = make_rig(name=f"Rig_{label}")
        obj_v = make_dense_mesh(name=f"Dense_{label}")
        obj_v.shape_key_add(name="Basis", from_mix=False)
        obj_v.shape_key_add(name="Smile", from_mix=False)
        t0 = time.perf_counter()
        res = proxy_skin_mesh(
            bpy.context,
            obj_v,
            arm_v,
            voxel_resolution=80,
            max_influences=4,
            anti_bleed=False,
            high_density_mode=True,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return res, total_ms

    try:
        # Interleaved A/B/A/B... so a CPU spike hits both variants instead of only one.
        first_results: dict[str, object] = {}
        schedule = [("numpy", False), ("legacy", True)] * 3
        for idx, (label, force_scalar) in enumerate(schedule):
            outcome = run_variant(f"{label}{idx}", force_scalar)
            first_results.setdefault(label, outcome)
        vec_res, vec_total = first_results["numpy"]
        legacy_res, legacy_total = first_results["legacy"]
    finally:
        ps._transfer_weights_bvhtree = original_scalar
        ps._transfer_weights_bvhtree_numpy = original_vectorized

    numpy_ms = min(samples["numpy"]) if samples["numpy"] else float("nan")
    legacy_ms = min(samples["legacy"]) if samples["legacy"] else float("nan")
    bench(
        "shape-key BVH transfer 117k tris (numpy chunked)",
        numpy_ms,
        f"calls={calls['numpy']} pipeline={vec_total:.0f}ms",
    )
    bench(
        "shape-key BVH transfer 117k tris (legacy scalar loop)",
        legacy_ms,
        f"calls={calls['legacy']} pipeline={legacy_total:.0f}ms",
    )
    check(
        "numpy BVHTree transfer is used for 100k+ meshes",
        calls["numpy"] >= 3,
        str(calls),
    )
    check("numpy transfer leaves 0 orphans", vec_res.qa.orphans_after == 0, str(vec_res.qa))
    check("numpy transfer respects the 4-cap", vec_res.qa.max_influences_after <= 4, str(vec_res.qa))
    check("legacy scalar transfer still produces valid weights", legacy_res.qa.orphans_after == 0, str(legacy_res.qa))
    check(
        "numpy transfer is faster than the legacy scalar loop",
        numpy_ms < legacy_ms,
        f"numpy={numpy_ms:.1f} ms vs legacy={legacy_ms:.1f} ms",
    )
    if legacy_ms and legacy_ms == legacy_ms:
        bench("transfer speed-up", 0.0, f"{legacy_ms / numpy_ms:.2f}x")

    # Chunk-size wiring: high density must widen the BVH chunk (was a no-op in v0.3.0).
    check(
        "high-density chunk is wider than the default chunk",
        ps.HIGH_DENSITY_TRANSFER_CHUNK_VERTS > ps.DEFAULT_TRANSFER_CHUNK_VERTS,
        f"{ps.HIGH_DENSITY_TRANSFER_CHUNK_VERTS} vs {ps.DEFAULT_TRANSFER_CHUNK_VERTS}",
    )


# ---------------------------------------------------------------------------
# 10. Unregister / register cycle
# ---------------------------------------------------------------------------


def test_10_register_cycle() -> None:
    print("10. Unregister/register cycle", flush=True)
    reset_scene()
    # NOTE: a PropertyGroup captured before unregister() is freed by Blender; writing through
    # it after re-register raises EXCEPTION_ACCESS_VIOLATION (found by this gate). Always
    # re-read `scene.cageskin` after a disable/enable cycle.
    bpy.context.scene.cageskin.ui_language = "IT"
    bpy.context.scene.cageskin.last_status = "sticky"

    for cycle in range(1, 4):
        cageskin.unregister()
        detached = not hasattr(bpy.types.Scene, "cageskin") and not hasattr(bpy.types, "CAGESKIN_PT_main")
        cageskin.register()
        reattached = hasattr(bpy.types.Scene, "cageskin") and hasattr(bpy.types, "CAGESKIN_PT_main")
        fresh = bpy.context.scene.cageskin
        check(f"cycle {cycle}: Scene.cageskin removed on unregister", detached)
        check(f"cycle {cycle}: Scene.cageskin restored on register", reattached)

        # A brand new scene must expose the declared defaults (fresh property storage).
        probe_scene = bpy.data.scenes.new(f"CageSkinProbe_{cycle}")
        probe_props = probe_scene.cageskin
        defaults_ok = (
            probe_props.ui_language == "AUTO"
            and probe_props.voxel_resolution == 64
            and probe_props.max_influences == 4
            and probe_props.source_preset == "MESHY_TRIPO"
            and probe_props.rigid_island_mode == "AUTO"
        )
        check(
            f"cycle {cycle}: fresh scene exposes the declared defaults",
            defaults_ok,
            f"{probe_props.ui_language}/{probe_props.voxel_resolution}/"
            f"{probe_props.max_influences}/{probe_props.source_preset}",
        )
        bpy.data.scenes.remove(probe_scene)

        # Existing scene ID properties survive the cycle (Blender keeps the group), so the
        # values must simply stay valid and usable rather than silently corrupt.
        valid_ranges = (
            20 <= fresh.voxel_resolution <= 160
            and 1 <= fresh.max_influences <= 8
            and fresh.ui_language in {"AUTO", "EN", "IT"}
            and fresh.source_preset in cageskin_presets.SOURCE_PRESETS
        )
        check(f"cycle {cycle}: settings stay valid after the cycle", valid_ranges, f"{fresh.ui_language}/{fresh.voxel_resolution}/{fresh.max_influences}")
        check(
            f"cycle {cycle}: operators re-registered",
            hasattr(bpy.types, "CAGESKIN_OT_apply_preset")
            and bpy.ops.cageskin.apply_preset.poll() in (True, False),
        )
        check(
            f"cycle {cycle}: preset operator still callable",
            bpy.ops.cageskin.apply_preset(preset_id="MESHY_TRIPO") == {"FINISHED"},
        )
        # Re-acquire after every cycle: the previous PropertyGroup wrapper is stale.
        bpy.context.scene.cageskin.ui_language = "IT"
        bpy.context.scene.cageskin.last_status = f"cycle {cycle}"

    # After the cycles the full pipeline still runs end to end.
    arm = make_rig(name="RigCycle")
    mesh_obj = make_boxes_mesh(name="CycleChar", cuts=2)
    bpy.context.scene.cageskin.target_mesh = mesh_obj
    bpy.context.scene.cageskin.target_armature = arm
    bpy.context.scene.cageskin.voxel_resolution = 40
    ret = bpy.ops.cageskin.prep_and_skin()
    check("prep_and_skin works after 3 register cycles", ret == {"FINISHED"}, str(ret))
    cycle_orphans, cycle_over, cycle_max = inspect_weights(mesh_obj, armature_obj=arm)
    check(
        "no orphan vertices after the cycles",
        len(cycle_orphans) == 0 and cycle_over == 0 and cycle_max <= 4,
        f"orphans={len(cycle_orphans)} over={cycle_over} maxW={cycle_max}",
    )
    check(
        "no temporary CageSkin datablocks left behind",
        not any(name.startswith("__CageSkin_") for name in bpy.data.objects.keys()),
        str([name for name in bpy.data.objects.keys() if name.startswith("__CageSkin_")]),
    )


# ---------------------------------------------------------------------------
# 11. Regressions for the bugs found in the v0.4.0 bug hunt
# ---------------------------------------------------------------------------


def test_11_regressions() -> None:
    print("11. v0.4.0 bug-hunt regressions", flush=True)
    reset_scene()

    # Bug 1 (presets.py): re-entrancy guard must stop the enum update callback recursion.
    props = bpy.context.scene.cageskin
    depth = {"n": 0}
    original_apply = cageskin_presets.apply_source_preset

    def counting_apply(props_obj, preset_id):
        depth["n"] += 1
        if depth["n"] > 5:
            raise AssertionError("preset update recursion")
        return original_apply(props_obj, preset_id)

    try:
        cageskin_presets.apply_source_preset = counting_apply
        cageskin_presets.on_source_preset_update(props, None)
        cageskin_presets.on_source_preset_update(props, None)
        check("preset update callback does not recurse", depth["n"] == 2, str(depth))
    finally:
        cageskin_presets.apply_source_preset = original_apply

    # Bug 2 (synergy.py): detection must not depend on the operator class name.
    registry = _FakeOperatorRegistry()
    original_reader = cageskin_synergy._read_active_addon_keys
    try:
        registry.add("RenamedSiblingOperator", "ctrl_def.auto_rig_template")
        cageskin_synergy._read_active_addon_keys = lambda: ("ctrl_def",)
        status = detect_sibling_addons()["CTRL_DEF"]
        check(
            "regression: renamed sibling operator still detected",
            status.installed is True and status.op_idname == "ctrl_def.auto_rig_template",
            str(status),
        )
    finally:
        cageskin_synergy._read_active_addon_keys = original_reader
        registry.clear()

    # Bug 3 (i18n.py): stale PointerProperty raises ReferenceError -> must fall back to EN.
    class _StaleScene:
        @property
        def cageskin(self):
            raise ReferenceError("StructRNA of type CAGESKIN_Properties has been removed")

    class _Ctx:
        class scene:  # noqa: N801 - mimic bpy.context.scene
            pass

    class _Shim:
        context = _Ctx()

    _Ctx.scene = _StaleScene()
    original_bpy = cageskin_i18n.bpy
    try:
        cageskin_i18n.bpy = _Shim()
        resolved = cageskin_i18n.resolve_language()
        check("regression: stale pointer falls back to EN", resolved == "en", resolved)
        check("regression: tr() still resolves after a stale pointer", cageskin_i18n.tr("sec.audit") == "1. Audit")
    finally:
        cageskin_i18n.bpy = original_bpy

    # Bug 4 (proxy_skin.py): high_density_mode used to be a no-op switch.
    check(
        "regression: high-density chunk differs from default chunk",
        ps.HIGH_DENSITY_TRANSFER_CHUNK_VERTS != ps.DEFAULT_TRANSFER_CHUNK_VERTS,
    )
    check(
        "regression: vectorized transfer threshold is exposed",
        isinstance(ps.VECTORIZED_TRANSFER_MIN_VERTS, int) and ps.VECTORIZED_TRANSFER_MIN_VERTS > 0,
        str(ps.VECTORIZED_TRANSFER_MIN_VERTS),
    )

    # Bug 5 (presets.py): the applied preset must always be the reported enum value.
    props = bpy.context.scene.cageskin
    for preset_id in cageskin_presets.list_source_preset_ids():
        cageskin_presets.apply_source_preset(props, preset_id)
        if props.source_preset != preset_id:
            check(f"regression: preset {preset_id} self-consistent", False, props.source_preset)
            break
    else:
        check("regression: every preset keeps source_preset in sync", True)

    # Bug 6 (ui.py): a missing scene property must not crash the panel draw path.
    check(
        "regression: UI probe tolerates an empty language argument",
        isinstance(cageskin_ui.ui_probe(None), list) and isinstance(cageskin_ui.ui_probe("en"), list),
    )


def main() -> int:
    if not hasattr(bpy.types.Scene, "cageskin"):
        cageskin.register()

    test_1_presets_definition()
    test_2_preset_apply_and_override()
    test_3_preset_mode_safety()
    test_4_synergy_without_siblings()
    test_5_synergy_partial_and_fake_siblings()
    test_6_synergy_handoff_isolation()
    test_7_i18n_dictionary()
    test_8_ui_probe_en_it()
    test_9_high_density_performance()
    test_10_register_cycle()
    test_11_regressions()

    total = PASSED + FAILED
    print("\n--- BENCHMARKS ---", flush=True)
    for line in BENCH:
        print(f"  {line}")
    print(f"\nRISULTATO passati={PASSED} falliti={FAILED} totale={total}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
