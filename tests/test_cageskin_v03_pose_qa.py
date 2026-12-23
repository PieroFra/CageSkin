"""Headless Blender 4.2+ / 5.2+ acceptance test suite for CageSkin Phase 2 (v0.3.0).

Covers Pose QA, Weight Smoothing, L/R Symmetry, and Interactive Heatmap Preview
per SPEC.md sections 3 and 5:
1. Register / unregister cycle, bl_info["version"] == (0, 3, 0), Phase 2 props & ops
2. Synthetic spike detection & auto-fix (non-rest user pose, SUBSURF, action, constraints, 0.01 scale)
3. Boundary weight smooth (L1 jump reduced, rigid protected, 0 cross-island bleed, Cloth_Pin intact)
4. L/R mirror symmetry (pair_symmetric_bones false-token safety, CHECK/AVERAGE/L_TO_R, offset/rot/0.01 scale)
5. Interactive weight heatmap toggle (Red/Yellow/Green, preserves user color attr, double-ON safe, clean OFF)
6. Operators execution & ValueError -> CANCELLED handling

Run with:
    blender --background --factory-startup --python tests/test_cageskin_v03_pose_qa.py
"""

from __future__ import annotations

import math
import os
import statistics
import sys

import bmesh
import bpy
from mathutils import Euler, Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cageskin  # noqa: E402
from cageskin.cageskin_islands import build_mesh_seam_adjacency  # noqa: E402
from cageskin.cageskin_pose_qa import (  # noqa: E402
    HEATMAP_ATTR_NAME,
    _classify_stress_bones,
    check_or_symmetrize_weights,
    detect_and_fix_pose_spikes,
    pair_symmetric_bones,
    smooth_deform_weights,
    toggle_weight_heatmap,
)
from cageskin.cageskin_proxy_skin import proxy_skin_mesh  # noqa: E402
from cageskin.cageskin_weight_qa import inspect_weights  # noqa: E402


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


def make_sym_rig(name: str = "SymRig", scale: float = 1.0) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(f"{name}_Data")
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    specs = [
        ("DEF_Hips", (0.0, 0.0, 0.80), (0.0, 0.0, 1.00), None, True),
        ("DEF_Spine", (0.0, 0.0, 1.00), (0.0, 0.0, 1.42), "DEF_Hips", True),
        ("DEF_Head", (0.0, 0.0, 1.42), (0.0, 0.0, 1.72), "DEF_Spine", True),
        ("DEF_UpperArm.L", (0.14, 0.0, 1.35), (0.38, 0.0, 1.35), "DEF_Spine", True),
        ("DEF_Forearm.L", (0.38, 0.0, 1.35), (0.62, 0.0, 1.35), "DEF_UpperArm.L", True),
        ("DEF_UpperArm.R", (-0.14, 0.0, 1.35), (-0.38, 0.0, 1.35), "DEF_Spine", True),
        ("DEF_Forearm.R", (-0.38, 0.0, 1.35), (-0.62, 0.0, 1.35), "DEF_UpperArm.R", True),
        ("DEF_Thigh.L", (0.11, 0.0, 0.78), (0.11, 0.0, 0.42), "DEF_Hips", True),
        ("DEF_Shin.L", (0.11, 0.0, 0.42), (0.11, 0.0, 0.05), "DEF_Thigh.L", True),
        ("DEF_Thigh.R", (-0.11, 0.0, 0.78), (-0.11, 0.0, 0.42), "DEF_Hips", True),
        ("DEF_Shin.R", (-0.11, 0.0, 0.42), (-0.11, 0.0, 0.05), "DEF_Thigh.R", True),
        ("CTRL_Root", (0.0, 0.0, 0.0), (0.0, 0.3, 0.0), None, False),
    ]
    created = {}
    for bname, h, t, parent, deform in specs:
        b = eb.new(bname)
        b.head = Vector(h) * scale
        b.tail = Vector(t) * scale
        b.use_deform = deform
        if parent:
            b.parent = created[parent]
        created[bname] = b
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _add_box_sym(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    dims: tuple[float, float, float],
    cuts: int = 3,
    scale: float = 1.0,
) -> list[bmesh.types.BMVert]:
    tmp = bmesh.new()
    try:
        ret = bmesh.ops.create_cube(tmp, size=1.0)
        for v in ret["verts"]:
            v.co.x = (v.co.x * dims[0] + center[0]) * scale
            v.co.y = (v.co.y * dims[1] + center[1]) * scale
            v.co.z = (v.co.z * dims[2] + center[2]) * scale
        if cuts > 0:
            bmesh.ops.subdivide_edges(tmp, edges=list(tmp.edges), cuts=cuts, use_grid_fill=True)
        bmesh.ops.triangulate(tmp, faces=list(tmp.faces))
        tmp.verts.index_update()
        vmap: dict[int, bmesh.types.BMVert] = {}
        out: list[bmesh.types.BMVert] = []
        for v in tmp.verts:
            nv = bm.verts.new(v.co)
            vmap[v.index] = nv
            out.append(nv)
        for f in tmp.faces:
            bm.faces.new([vmap[v.index] for v in f.verts])
        return out
    finally:
        tmp.free()


def make_sym_humanoid(
    name: str = "SymChar",
    scale: float = 1.0,
    add_helmet: bool = False,
    cuts: int = 3,
) -> tuple[bpy.types.Object, list[int]]:
    """Create a strictly X-symmetric humanoid mesh with UVs, material, and optional detached helmet."""
    mesh = bpy.data.meshes.new(f"{name}_Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()

    _add_box_sym(bm, (0.0, 0.0, 1.12), (0.26, 0.16, 0.62), cuts=cuts, scale=scale)
    _add_box_sym(bm, (0.0, 0.0, 1.56), (0.18, 0.18, 0.24), cuts=cuts, scale=scale)
    _add_box_sym(bm, (0.37, 0.0, 1.35), (0.48, 0.11, 0.11), cuts=cuts, scale=scale)
    _add_box_sym(bm, (-0.37, 0.0, 1.35), (0.48, 0.11, 0.11), cuts=cuts, scale=scale)
    _add_box_sym(bm, (0.11, 0.0, 0.42), (0.13, 0.13, 0.76), cuts=cuts, scale=scale)
    _add_box_sym(bm, (-0.11, 0.0, 0.42), (0.13, 0.13, 0.76), cuts=cuts, scale=scale)

    helmet_cos: set[tuple[float, float, float]] = set()
    if add_helmet:
        hv = _add_box_sym(bm, (0.0, 0.0, 1.74), (0.22, 0.22, 0.12), cuts=2, scale=scale)
        helmet_cos = {(round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5)) for v in hv}

    uv_layer = bm.loops.layers.uv.new("UVMap_Main")
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 0.5 + 0.5, lp.vert.co.z * 0.5)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    helmet_idx = [
        v.index for v in mesh.vertices
        if (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5)) in helmet_cos
    ]
    return obj, helmet_idx


def _deform_map(mesh_obj: bpy.types.Object, v_idx: int, deform_names: set[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for g in mesh_obj.data.vertices[v_idx].groups:
        vg = mesh_obj.vertex_groups[g.group]
        if vg.name in deform_names and g.weight > 1e-6:
            out[vg.name] = float(g.weight)
    return out


def _max_norm_error(mesh_obj: bpy.types.Object, deform_names: set[str]) -> float:
    err = 0.0
    for v in mesh_obj.data.vertices:
        s = sum(_deform_map(mesh_obj, v.index, deform_names).values())
        err = max(err, abs(s - 1.0))
    return err


def test_1_register_and_version() -> None:
    print("Suite 1: Register / Unregister & v0.3.0 Metadata")
    cageskin.register()
    check("bl_info version >= (0, 3, 0)", tuple(cageskin.bl_info.get("version", (0, 0, 0))) >= (0, 3, 0), str(cageskin.bl_info.get("version")))
    reset_scene()
    props = bpy.context.scene.cageskin
    for pname in (
        "spike_threshold",
        "pose_test_angle",
        "smooth_iterations",
        "smooth_factor",
        "mirror_mode",
        "mirror_tolerance",
        "last_pose_qa_summary",
    ):
        check(f"property {pname} exists", hasattr(props, pname))
    check("mirror_tolerance default == 0.0", abs(props.mirror_tolerance) < 1e-6, str(props.mirror_tolerance))

    for op_name in ("pose_spike_qa", "smooth_weights", "symmetrize_weights", "toggle_heatmap"):
        check(f"operator cageskin.{op_name} registered", hasattr(bpy.ops.cageskin, op_name))

    cageskin.unregister()
    check("scene.cageskin unregistered cleanly", not hasattr(bpy.types.Scene, "cageskin"))
    cageskin.register()


def test_2_pose_spike_detection_and_autofix() -> None:
    print("Suite 2: Synthetic Spike Detection & Auto-Fix (State Preservation + 0.01 Scale)")
    for label, scale in [("1.0x scale", 1.0), ("0.01x scale", 0.01)]:
        reset_scene()
        arm = make_sym_rig(scale=scale)
        obj, _ = make_sym_humanoid(scale=scale, cuts=5)
        deform_names = {b.name for b in arm.data.bones if b.use_deform}

        # Non-deform vertex group & UVs
        pin_vg = obj.vertex_groups.new(name="Cloth_Pin")
        pin_verts = [0, 1, 2, 10, 20]
        pin_vg.add(pin_verts, 0.72, "REPLACE")

        proxy_skin_mesh(bpy.context, obj, arm, voxel_resolution=48, max_influences=4)
        clean_res = detect_and_fix_pose_spikes(
            bpy.context, obj, arm, spike_threshold=3.0, pose_angle_deg=45.0, auto_fix=False, max_influences=4
        )
        clean_max_stretch = clean_res.max_stretch_before

        # Pick a vertex well inside Forearm.L (high +X, near forearm midpoint) so its neighbors are valid arm verts
        _, adj = build_mesh_seam_adjacency(obj.data, obj.matrix_world)
        v_spike = max(
            range(len(obj.data.vertices)),
            key=lambda i: obj.data.vertices[i].co.x if abs(obj.data.vertices[i].co.z - 1.35 * scale) < 0.06 * scale and obj.data.vertices[i].co.x < 0.56 * scale else -1e9,
        )
        neighbors = sorted(adj[v_spike].keys())

        # Inject severe spike weight: bind v_spike 100% to DEF_Shin.R (opposite leg!)
        for vg in obj.vertex_groups:
            if vg.name in deform_names:
                vg.remove([v_spike])
        obj.vertex_groups["DEF_Shin.R"].add([v_spike], 1.0, "REPLACE")
        obj.data.update()

        # Add user pose, Action, LIMIT_ROTATION constraint, and SUBSURF modifier (only for 1.0x full state test)
        sub_mod = obj.modifiers.new(name="TestSubsurf", type="SUBSURF")
        sub_mod.levels = 1
        sub_mod.show_viewport = True

        pb_spine = arm.pose.bones["DEF_Spine"]
        pb_spine.rotation_mode = "XYZ"
        pb_spine.rotation_euler = Euler((0.20, 0.10, -0.15), "XYZ")

        pb_arm = arm.pose.bones["DEF_UpperArm.L"]
        con = pb_arm.constraints.new(type="LIMIT_ROTATION")
        con.use_limit_z = True
        con.min_z = 0.0
        con.max_z = 0.0
        con.mute = False

        act = bpy.data.actions.new("UserAction")
        arm.animation_data_create()
        arm.animation_data.action = act
        bpy.context.view_layer.update()

        uvs_before = snapshot_uvs(obj)
        saved_spine_euler = pb_spine.rotation_euler.copy()
        saved_pose_pos = arm.data.pose_position

        # Read-only check (auto_fix=False)
        res_ro = detect_and_fix_pose_spikes(
            bpy.context,
            obj,
            arm,
            spike_threshold=3.0,
            pose_angle_deg=45.0,
            auto_fix=False,
            max_influences=4,
        )
        check(f"{label} auto_fix=False detects v_spike", v_spike in res_ro.spike_indices_before, str(res_ro))
        check(f"{label} auto_fix=False leaves fixed_verts == 0", res_ro.fixed_verts == 0, str(res_ro))
        check(f"{label} auto_fix=False parity after==before", res_ro.spikes_after == res_ro.spikes_before and abs(res_ro.max_stretch_after - res_ro.max_stretch_before) < 1e-5, str(res_ro))
        check(f"{label} auto_fix=False keeps neighbors unflagged", all(nb not in res_ro.spike_indices_before for nb in neighbors), f"spike_indices={res_ro.spike_indices_before}, nbs={neighbors}")

        # Auto-fix run (auto_fix=True)
        res_fix = detect_and_fix_pose_spikes(
            bpy.context,
            obj,
            arm,
            spike_threshold=3.0,
            pose_angle_deg=45.0,
            auto_fix=True,
            max_influences=4,
        )
        uvs_after = snapshot_uvs(obj)
        orphans_after, over_after, max_inf_after = inspect_weights(obj, arm, max_influences=4)

        check(f"{label} auto_fix=True detects v_spike", v_spike in res_fix.spike_indices_before, str(res_fix))
        check(f"{label} auto_fix=True keeps neighbors unflagged", all(nb not in res_fix.spike_indices_before for nb in neighbors), f"spikes={res_fix.spike_indices_before}")
        check(f"{label} spikes_after == 0", res_fix.spikes_after == 0, str(res_fix))
        check(f"{label} max_stretch_after matches clean baseline (< 1.75)", res_fix.max_stretch_after <= max(1.5, clean_max_stretch + 0.25) and res_fix.max_stretch_after < 1.75, f"after={res_fix.max_stretch_after:.4f}, clean={clean_max_stretch:.4f}")
        check(f"{label} fixed_verts >= 1", res_fix.fixed_verts >= 1, str(res_fix))
        check(f"{label} 0 orphans & <=4 weights", len(orphans_after) == 0 and over_after == 0 and max_inf_after <= 4)
        check(f"{label} weights normalized to 1.0", _max_norm_error(obj, deform_names) <= 1e-4)
        check(f"{label} UVs 0.0 delta", max_uv_delta(uvs_before, uvs_after) == 0.0)
        check(f"{label} Cloth_Pin preserved", all(abs(obj.vertex_groups["Cloth_Pin"].weight(vi) - 0.72) < 1e-5 for vi in pin_verts))
        check(f"{label} user pose restored bit-exact", (Vector(pb_spine.rotation_euler) - Vector(saved_spine_euler)).length < 1e-5)
        check(f"{label} pose_position, subsurf, action, constraint restored", arm.data.pose_position == saved_pose_pos and sub_mod.show_viewport is True and arm.animation_data.action == act and con.mute is False)


def test_3_boundary_weight_smooth() -> None:
    print("Suite 3: Boundary Weight Smooth (L1 Jump, Rigid Safety, Island Isolation)")
    reset_scene()
    arm = make_sym_rig()
    obj, helmet_idx = make_sym_humanoid(add_helmet=True, cuts=3)
    deform_names = {b.name for b in arm.data.bones if b.use_deform}

    pin_vg = obj.vertex_groups.new(name="Cloth_Pin")
    pin_verts = helmet_idx[:5] + [0, 1, 2]
    pin_vg.add(pin_verts, 0.55, "REPLACE")

    proxy_skin_mesh(bpy.context, obj, arm, voxel_resolution=48, max_influences=4, rigid_island_mode="AUTO")
    _, adj = build_mesh_seam_adjacency(obj.data, obj.matrix_world)

    # Inject a sharp L1 jump at UpperArm.L / Forearm.L boundary + stale <1e-4 weight
    v_sharp = min(
        range(len(obj.data.vertices)),
        key=lambda i: (obj.data.vertices[i].co - Vector((0.38, 0.0, 1.35))).length_squared,
    )
    for vg in obj.vertex_groups:
        if vg.name in deform_names:
            vg.remove([v_sharp])
    obj.vertex_groups["DEF_Forearm.L"].add([v_sharp], 1.0, "REPLACE")
    obj.vertex_groups["DEF_Spine"].add([v_sharp], 5e-5, "REPLACE")  # stale < 1e-4 weight
    for nb in adj[v_sharp]:
        for vg in obj.vertex_groups:
            if vg.name in deform_names:
                vg.remove([nb])
        obj.vertex_groups["DEF_UpperArm.L"].add([nb], 1.0, "REPLACE")
    obj.data.update()

    def _mean_l1_jump(vi: int) -> float:
        w0 = _deform_map(obj, vi, deform_names)
        diffs = []
        for nb in adj[vi]:
            w1 = _deform_map(obj, nb, deform_names)
            keys = set(w0) | set(w1)
            diffs.append(sum(abs(w0.get(k, 0.0) - w1.get(k, 0.0)) for k in keys))
        return sum(diffs) / len(diffs)

    l1_before = _mean_l1_jump(v_sharp)
    res = smooth_deform_weights(
        obj,
        armature_obj=arm,
        iterations=2,
        factor=0.5,
        max_influences=4,
        boundary_only=True,
        protect_rigid=True,
    )
    l1_after = _mean_l1_jump(v_sharp)

    orphans, over_limit, max_inf = inspect_weights(obj, arm, max_influences=4)
    helmet_head_ws = [_deform_map(obj, vi, deform_names).get("DEF_Head", 0.0) for vi in helmet_idx]
    helmet_std = statistics.pstdev(helmet_head_ws) if len(helmet_head_ws) > 1 else 0.0
    helmet_bones = {b for vi in helmet_idx for b in _deform_map(obj, vi, deform_names)}

    check("smooth_deform_weights smoothed >= 1 vert", res.smoothed_verts >= 1, str(res))
    check("rigid_skipped_verts >= helmet vert count", res.rigid_skipped_verts >= len(helmet_idx), str(res))
    check("L1 weight transition strictly smoothed", l1_after < l1_before * 0.85, f"{l1_before:.4f} -> {l1_after:.4f}")
    check("0 orphans & <=4 influences", len(orphans) == 0 and over_limit == 0 and max_inf <= 4)
    check("weights normalized to 1.0", _max_norm_error(obj, deform_names) <= 1e-4)
    check("stale < 1e-4 weight removed", _deform_map(obj, v_sharp, deform_names).get("DEF_Spine", 0.0) == 0.0)
    check("rigid helmet preserved (std == 0.0, DEF_Head only)", helmet_bones == {"DEF_Head"} and helmet_std <= 1e-6, f"bones={helmet_bones}, std={helmet_std}")
    check("Cloth_Pin untouched", all(abs(obj.vertex_groups["Cloth_Pin"].weight(vi) - 0.55) < 1e-5 for vi in pin_verts))


def test_4_lr_mirror_symmetry() -> None:
    print("Suite 4: L/R Mirror Symmetry (Pairing, False-Token Safety, Offset/Rot, 0.01 Scale)")
    pairs = pair_symmetric_bones([
        "DEF_Arm.L", "DEF_Arm.R",
        "mixamorig:LeftArm", "mixamorig:RightArm",
        "left_hand", "right_hand",
        "Spine", "Cleft", "Bright",
    ])
    check("pairs .L/.R", pairs["DEF_Arm.L"] == "DEF_Arm.R" and pairs["DEF_Arm.R"] == "DEF_Arm.L")
    check("pairs mixamorig:Left/Right", pairs["mixamorig:LeftArm"] == "mixamorig:RightArm")
    check("pairs snake_case left_/right_", pairs["left_hand"] == "right_hand")
    check("does NOT corrupt Cleft / Bright", pairs["Cleft"] == "Cleft" and pairs["Bright"] == "Bright", str(pairs))

    for label, scale, offset, rot in [
        ("offset+rotated 1.0x", 1.0, Vector((2.0, -1.5, 0.3)), Euler((0.1, -0.2, 0.6), "XYZ")),
        ("0.01x tiny scale", 0.01, Vector((0.0, 0.0, 0.0)), Euler((0.0, 0.0, 0.0), "XYZ")),
    ]:
        reset_scene()
        arm = make_sym_rig(scale=scale)
        obj, _ = make_sym_humanoid(scale=scale, cuts=3)
        deform_names = {b.name for b in arm.data.bones if b.use_deform}

        for o in (arm, obj):
            o.location = offset
            o.rotation_euler = rot
        bpy.context.view_layer.update()

        pin_vg = obj.vertex_groups.new(name="Cloth_Pin")
        pin_vg.add([0, 1, 2], 0.88, "REPLACE")

        proxy_skin_mesh(bpy.context, obj, arm, voxel_resolution=44, max_influences=4)

        # Inject asymmetry on +X vertex and centerline x==0 vertex
        v_pos_x = max(range(len(obj.data.vertices)), key=lambda i: obj.data.vertices[i].co.x)
        v_center = min(range(len(obj.data.vertices)), key=lambda i: abs(obj.data.vertices[i].co.x))

        def _inject_asym() -> None:
            for vg in obj.vertex_groups:
                if vg.name in deform_names:
                    vg.remove([v_pos_x, v_center])
            obj.vertex_groups["DEF_Head"].add([v_pos_x], 0.85, "REPLACE")
            obj.vertex_groups["DEF_Forearm.L"].add([v_pos_x], 0.15, "REPLACE")
            obj.vertex_groups["DEF_Spine"].add([v_center], 0.70, "REPLACE")
            obj.vertex_groups["DEF_UpperArm.L"].add([v_center], 0.30, "REPLACE")
            obj.data.update()

        _inject_asym()
        chk = check_or_symmetrize_weights(obj, arm, mirror_mode="CHECK", max_influences=4)
        check(f"{label} CHECK detects paired_bones >= 4", chk.paired_bones >= 4, str(chk))
        check(f"{label} CHECK detects asymmetry", chk.asymmetric_verts >= 1 and chk.max_weight_diff > 0.2 and chk.modified_verts == 0, str(chk))

        l2r = check_or_symmetrize_weights(obj, arm, mirror_mode="L_TO_R", max_influences=4)
        chk_after_l2r = check_or_symmetrize_weights(obj, arm, mirror_mode="CHECK", max_influences=4)
        center_w = _deform_map(obj, v_center, deform_names)
        check(f"{label} L_TO_R achieves max_weight_diff < 1e-4", chk_after_l2r.max_weight_diff < 1e-4 and chk_after_l2r.asymmetric_verts == 0 and l2r.modified_verts >= 1, str(chk_after_l2r))
        check(f"{label} L_TO_R mirrors centerline L->R", abs(center_w.get("DEF_UpperArm.L", 0.0) - center_w.get("DEF_UpperArm.R", 0.0)) < 1e-4, str(center_w))

        _inject_asym()
        avg = check_or_symmetrize_weights(obj, arm, mirror_mode="AVERAGE", max_influences=4)
        chk_after_avg = check_or_symmetrize_weights(obj, arm, mirror_mode="CHECK", max_influences=4)
        orphans, over_limit, max_inf = inspect_weights(obj, arm, max_influences=4)
        check(f"{label} AVERAGE achieves max_weight_diff < 1e-4", chk_after_avg.max_weight_diff < 1e-4 and chk_after_avg.asymmetric_verts == 0 and avg.modified_verts >= 1, str(chk_after_avg))
        check(f"{label} 0 orphans, <=4 weights, normalized 1.0", len(orphans) == 0 and over_limit == 0 and max_inf <= 4 and _max_norm_error(obj, deform_names) <= 1e-4)
        check(f"{label} Cloth_Pin untouched", all(abs(obj.vertex_groups["Cloth_Pin"].weight(vi) - 0.88) < 1e-5 for vi in (0, 1, 2)))


def test_5_interactive_heatmap_toggle() -> None:
    print("Suite 5: Interactive Weight Heatmap Toggle (Preserves User Color Attr & Clean OFF)")
    reset_scene()
    arm = make_sym_rig()
    obj, _ = make_sym_humanoid(cuts=2)
    deform_names = {b.name for b in arm.data.bones if b.use_deform}

    # Pre-existing user color attribute
    user_attr = obj.data.color_attributes.new(name="UserCol", type="FLOAT_COLOR", domain="POINT")
    obj.data.color_attributes.active_color = user_attr
    obj.data.color_attributes.render_color_index = 0

    proxy_skin_mesh(bpy.context, obj, arm, voxel_resolution=36, max_influences=4)

    # Inject 1 orphan (v0) and 1 over-limit (v1 with 5 weights)
    v_orphan = 0
    v_over = 1
    v_valid = 2
    for vg in obj.vertex_groups:
        if vg.name in deform_names:
            vg.remove([v_orphan])
    for bname in ("DEF_Hips", "DEF_Spine", "DEF_Head", "DEF_UpperArm.L", "DEF_UpperArm.R"):
        obj.vertex_groups[bname].add([v_over], 0.2, "REPLACE")
    obj.data.update()

    on1 = toggle_weight_heatmap(bpy.context, obj, arm, max_influences=4, force_state=None)
    check("heatmap toggled ON", on1.active is True and on1.attribute_name == HEATMAP_ATTR_NAME)
    check("heatmap counts 1 orphan, 1 over-limit", on1.orphan_verts == 1 and on1.over_limit_verts == 1 and on1.valid_verts == len(obj.data.vertices) - 2, str(on1))

    hm_attr = obj.data.color_attributes.get(HEATMAP_ATTR_NAME)
    check("heatmap attr exists with POINT / FLOAT_COLOR", hm_attr is not None and hm_attr.domain == "POINT" and hm_attr.data_type == "FLOAT_COLOR")
    check("pre-existing UserCol preserved", obj.data.color_attributes.get("UserCol") is not None)
    if hm_attr is not None:
        c_orph = tuple(round(x, 2) for x in hm_attr.data[v_orphan].color)
        c_over = tuple(round(x, 2) for x in hm_attr.data[v_over].color)
        c_val = tuple(round(x, 2) for x in hm_attr.data[v_valid].color)
        check("orphan colored Red", c_orph == (1.0, 0.1, 0.1, 1.0), str(c_orph))
        check("over-limit colored Yellow", c_over == (1.0, 0.85, 0.1, 1.0), str(c_over))
        check("valid colored Green", c_val == (0.15, 0.75, 0.3, 1.0), str(c_val))

    # Double toggle ON must NOT clobber saved state
    on2 = toggle_weight_heatmap(bpy.context, obj, arm, max_influences=4, force_state=True)
    check("double toggle ON keeps active & saved prev_color=='UserCol'", on2.active is True and obj.data.get("__cageskin_prev_color") == "UserCol", str(obj.data.get("__cageskin_prev_color")))

    # Toggle OFF
    off = toggle_weight_heatmap(bpy.context, obj, arm, max_influences=4, force_state=None)
    check("heatmap toggled OFF", off.active is False)
    check("heatmap attr removed & UserCol restored active", obj.data.color_attributes.get(HEATMAP_ATTR_NAME) is None and obj.data.color_attributes.active_color.name == "UserCol" and obj.data.color_attributes.render_color_index == 0)
    leftover_idprops = [k for k in obj.data.keys() if k.startswith("__cageskin_")]
    check("0 leftover __cageskin_* IDProps", len(leftover_idprops) == 0, str(leftover_idprops))


def test_6_operators_and_error_handling() -> None:
    print("Suite 6: Operators Execution & ValueError -> CANCELLED Handling")
    reset_scene()
    arm = make_sym_rig()
    obj, _ = make_sym_humanoid(cuts=2)
    proxy_skin_mesh(bpy.context, obj, arm, voxel_resolution=36, max_influences=4)

    props = bpy.context.scene.cageskin
    props.target_mesh = obj
    props.target_armature = arm

    check("op pose_spike_qa FINISHED", bpy.ops.cageskin.pose_spike_qa() == {"FINISHED"})
    check("last_pose_qa_summary populated", len(props.last_pose_qa_summary) > 0, props.last_pose_qa_summary)
    check("op smooth_weights FINISHED", bpy.ops.cageskin.smooth_weights() == {"FINISHED"})
    check("op symmetrize_weights FINISHED", bpy.ops.cageskin.symmetrize_weights() == {"FINISHED"})
    check("op toggle_heatmap ON FINISHED", bpy.ops.cageskin.toggle_heatmap() == {"FINISHED"} and obj.data.color_attributes.get(HEATMAP_ATTR_NAME) is not None)
    check("op toggle_heatmap OFF FINISHED", bpy.ops.cageskin.toggle_heatmap() == {"FINISHED"} and obj.data.color_attributes.get(HEATMAP_ATTR_NAME) is None)

    # Error handling: armature with 0 deform bones -> RuntimeError / CANCELLED
    for b in arm.data.bones:
        b.use_deform = False
    for op_name, op_fn in [
        ("pose_spike_qa", bpy.ops.cageskin.pose_spike_qa),
        ("smooth_weights", bpy.ops.cageskin.smooth_weights),
        ("symmetrize_weights", bpy.ops.cageskin.symmetrize_weights),
    ]:
        cancelled = False
        try:
            cancelled = op_fn() == {"CANCELLED"}
        except RuntimeError:
            cancelled = True
        check(f"{op_name} CANCELLED on 0 deform bones", cancelled)


def test_7_gate2_regressions() -> None:
    print("Suite 7: Gate 2 Regressions (Centerline Opposite, 4mm Micro-Edge, Threshold/Passes, Leg+Shin)")

    # 1. L_TO_R / R_TO_L Centerline Opposite-Weight Preservation (0 Orphans)
    for mode, keep_bone in [("L_TO_R", "DEF_UpperArm.R"), ("R_TO_L", "DEF_UpperArm.L")]:
        reset_scene()
        arm = make_sym_rig()
        obj, _ = make_sym_humanoid(cuts=3)
        deform_names = {b.name for b in arm.data.bones if b.use_deform}
        proxy_skin_mesh(bpy.context, obj, arm, voxel_resolution=40, max_influences=4)

        v_center = min(range(len(obj.data.vertices)), key=lambda i: abs(obj.data.vertices[i].co.x))
        for vg in obj.vertex_groups:
            if vg.name in deform_names:
                vg.remove([v_center])
        obj.vertex_groups[keep_bone].add([v_center], 1.0, "REPLACE")
        obj.data.update()

        check_or_symmetrize_weights(obj, arm, mirror_mode=mode, max_influences=4)
        orphans, over_limit, _ = inspect_weights(obj, arm, max_influences=4)
        w_after = _deform_map(obj, v_center, deform_names)
        check(
            f"{mode} centerline opposite-weight 0 orphans",
            len(orphans) == 0 and over_limit == 0 and len(w_after) >= 1 and abs(w_after.get(keep_bone, 0.0) - 1.0) < 1e-4,
            f"orphans={len(orphans)}, w_after={w_after}",
        )

    # 2. Dense-Mesh Micro-Edge Spike Detection (local_diag ~ 2.0, 4mm edge, disp < 0.02)
    reset_scene()
    arm_data = bpy.data.armatures.new("MicroRig_Data")
    arm_obj = bpy.data.objects.new("MicroRig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for bname, h, t, parent in [
        ("DEF_Spine", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None),
        ("DEF_UpperArm.L", (0.0, 0.0, 1.0), (0.5, 0.0, 1.0), "DEF_Spine"),
        ("DEF_UpperArm.R", (-0.02, 0.0, 1.0), (-0.52, 0.0, 1.0), "DEF_Spine"),
    ]:
        b = arm_data.edit_bones.new(bname)
        b.head = Vector(h)
        b.tail = Vector(t)
        b.use_deform = True
        if parent:
            b.parent = arm_data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")

    mesh_data = bpy.data.meshes.new("MicroChar_Data")
    mesh_obj = bpy.data.objects.new("MicroChar", mesh_data)
    bpy.context.scene.collection.objects.link(mesh_obj)
    bm = bmesh.new()
    # Outer frame spanning x=[-0.5,0.5], y=[-0.5,0.5], z=[0.0,1.65] (local_diag ~ 2.17)
    box_verts = _add_box_sym(bm, (0.0, 0.0, 0.825), (1.0, 1.0, 1.65), cuts=0, scale=1.0)
    # 5x5 dense 4mm (0.004) grid centered at (0.02, 0.0, 1.0) -> disp ~ 0.0153 < 0.02 at 45 deg
    step = 0.004
    grid_verts: list[list[bmesh.types.BMVert]] = []
    for ix in range(5):
        row = []
        for iy in range(5):
            co = (0.02 + (ix - 2) * step, (iy - 2) * step, 1.0)
            row.append(bm.verts.new(co))
        grid_verts.append(row)
    for ix in range(4):
        for iy in range(4):
            v00 = grid_verts[ix][iy]
            v10 = grid_verts[ix + 1][iy]
            v11 = grid_verts[ix + 1][iy + 1]
            v01 = grid_verts[ix][iy + 1]
            bm.faces.new([v00, v10, v11])
            bm.faces.new([v00, v11, v01])
    # Connect 4mm grid to outer box so the mesh is a single connected island (local_diag ~ 2.17)
    bm.faces.new([box_verts[0], grid_verts[0][0], grid_verts[4][0]])
    bm.faces.new([box_verts[1], grid_verts[4][0], grid_verts[4][4]])
    bm.verts.index_update()
    center_co = Vector((0.02, 0.0, 1.0))
    bm.to_mesh(mesh_data)
    bm.free()
    mesh_data.update()

    arm_mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_vertex_groups = True

    vg_spine = mesh_obj.vertex_groups.new(name="DEF_Spine")
    vg_arm_l = mesh_obj.vertex_groups.new(name="DEF_UpperArm.L")
    mesh_obj.vertex_groups.new(name="DEF_UpperArm.R")
    v_micro_spike = min(
        range(len(mesh_data.vertices)),
        key=lambda i: (mesh_data.vertices[i].co - center_co).length_squared,
    )
    spine_verts = [v.index for v in mesh_data.vertices if v.index != v_micro_spike]
    vg_spine.add(spine_verts, 1.0, "REPLACE")
    vg_arm_l.add([v_micro_spike], 1.0, "REPLACE")
    mesh_data.update()

    ro_micro = detect_and_fix_pose_spikes(
        bpy.context, mesh_obj, arm_obj, spike_threshold=3.0, pose_angle_deg=45.0, auto_fix=False
    )
    fx_micro = detect_and_fix_pose_spikes(
        bpy.context, mesh_obj, arm_obj, spike_threshold=3.0, pose_angle_deg=45.0, auto_fix=True
    )
    check(
        "4mm micro-edge auto_fix=False detects exact spike (>3.5x)",
        v_micro_spike in ro_micro.spike_indices_before and ro_micro.spikes_before >= 1 and ro_micro.max_stretch_before > 3.5,
        str(ro_micro),
    )
    check(
        "4mm micro-edge auto_fix=True fixes spike (spikes_after==0)",
        fx_micro.spikes_after == 0 and fx_micro.max_stretch_after < 1.5 and fx_micro.fixed_verts >= 1,
        str(fx_micro),
    )

    # 3. Caller spike_threshold Respect & max_fix_passes > 2 Loop
    reset_scene()
    arm = make_sym_rig()
    obj, _ = make_sym_humanoid(cuts=5)
    deform_names = {b.name for b in arm.data.bones if b.use_deform}
    proxy_skin_mesh(bpy.context, obj, arm, voxel_resolution=48, max_influences=4)

    # Pick a vertex inside UpperArm.L near pivot (x ~ 0.21) with sub-threshold stretch (2.2..3.9) and a >4.0 spike on Forearm.R
    v_sub = min(
        range(len(obj.data.vertices)),
        key=lambda i: (obj.data.vertices[i].co - Vector((0.21, 0.0, 1.35))).length_squared,
    )
    for vg in obj.vertex_groups:
        if vg.name in deform_names:
            vg.remove([v_sub])
    obj.vertex_groups["DEF_Spine"].add([v_sub], 0.55, "REPLACE")
    obj.vertex_groups["DEF_UpperArm.L"].add([v_sub], 0.45, "REPLACE")

    v_high = max(
        range(len(obj.data.vertices)),
        key=lambda i: -obj.data.vertices[i].co.x if abs(obj.data.vertices[i].co.z - 1.35) < 0.06 and obj.data.vertices[i].co.x > -0.56 else -1e9,
    )
    for vg in obj.vertex_groups:
        if vg.name in deform_names:
            vg.remove([v_high])
    obj.vertex_groups["DEF_Shin.L"].add([v_high], 1.0, "REPLACE")
    obj.data.update()

    w_sub_before = _deform_map(obj, v_sub, deform_names)
    res_thresh = detect_and_fix_pose_spikes(
        bpy.context,
        obj,
        arm,
        spike_threshold=4.0,
        pose_angle_deg=45.0,
        auto_fix=True,
        max_influences=4,
        max_fix_passes=3,
    )
    w_sub_after = _deform_map(obj, v_sub, deform_names)
    sub_unchanged = (
        set(w_sub_before.keys()) == set(w_sub_after.keys())
        and all(abs(w_sub_before[k] - w_sub_after[k]) < 1e-5 for k in w_sub_before)
    )
    check(
        "spike_threshold=4.0 detects >4.0 spike & max_fix_passes=3 finishes clean",
        v_high in res_thresh.spike_indices_before and v_sub not in res_thresh.spike_indices_before and res_thresh.spikes_after == 0,
        str(res_thresh),
    )
    check(
        "spike_threshold=4.0 preserves sub-threshold (2.2..3.9x) vertices unmutated",
        sub_unchanged and 2.15 <= res_thresh.max_stretch_after < 4.0,
        f"sub_unchanged={sub_unchanged}, before={w_sub_before}, after={w_sub_after}, stretch_after={res_thresh.max_stretch_after:.3f}",
    )

    # 4. Distal/Proximal Bone Classification (Leg.L + Shin.L without Thigh)
    reset_scene()
    leg_arm_data = bpy.data.armatures.new("LegShinRig_Data")
    leg_arm = bpy.data.objects.new("LegShinRig", leg_arm_data)
    bpy.context.scene.collection.objects.link(leg_arm)
    bpy.context.view_layer.objects.active = leg_arm
    leg_arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for bname, h, t, parent in [
        ("DEF_Hips", (0.0, 0.0, 0.80), (0.0, 0.0, 1.00), None),
        ("DEF_Spine", (0.0, 0.0, 1.00), (0.0, 0.0, 1.42), "DEF_Hips"),
        ("DEF_Leg.L", (0.11, 0.0, 0.78), (0.11, 0.0, 0.42), "DEF_Hips"),
        ("DEF_Shin.L", (0.11, 0.0, 0.42), (0.11, 0.0, 0.05), "DEF_Leg.L"),
        ("DEF_Leg.R", (-0.11, 0.0, 0.78), (-0.11, 0.0, 0.42), "DEF_Hips"),
        ("DEF_Shin.R", (-0.11, 0.0, 0.42), (-0.11, 0.0, 0.05), "DEF_Leg.R"),
    ]:
        b = leg_arm_data.edit_bones.new(bname)
        b.head = Vector(h)
        b.tail = Vector(t)
        b.use_deform = True
        if parent:
            b.parent = leg_arm_data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")

    leg_mesh, _ = make_sym_humanoid(name="LegShinChar", cuts=2)
    proxy_skin_mesh(bpy.context, leg_mesh, leg_arm, voxel_resolution=32, max_influences=4)
    leg_deform_names = [b.name for b in leg_arm.data.bones if b.use_deform]
    prox, dist, axial, tested = _classify_stress_bones(leg_mesh, leg_deform_names)
    check(
        "Leg.L/R classified proximal & Shin.L/R classified distal without Thigh",
        set(prox) == {"DEF_Leg.L", "DEF_Leg.R"} and set(dist) == {"DEF_Shin.L", "DEF_Shin.R"} and len(axial) == 1,
        f"prox={prox}, dist={dist}, axial={axial}",
    )
    leg_res = detect_and_fix_pose_spikes(bpy.context, leg_mesh, leg_arm, spike_threshold=3.0, auto_fix=False)
    check(
        "Leg+Shin stress poses execute cleanly",
        leg_res.tested_bones == len(tested) and leg_res.poses_tested >= 6,
        str(leg_res),
    )


def main() -> int:
    test_1_register_and_version()
    test_2_pose_spike_detection_and_autofix()
    test_3_boundary_weight_smooth()
    test_4_lr_mirror_symmetry()
    test_5_interactive_heatmap_toggle()
    test_6_operators_and_error_handling()
    test_7_gate2_regressions()

    total = PASSED + FAILED
    print(f"\nRISULTATO passati={PASSED} falliti={FAILED} totale={total}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
