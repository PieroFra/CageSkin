"""Real-asset Pose QA & Weight Polishing benchmark suite for CageSkin v0.3.0.

Runs the full Phase 2 workflow:
    clean -> proxy_skin -> detect_and_fix_pose_spikes -> smooth_deform_weights
    -> check_or_symmetrize_weights(CHECK) -> toggle_weight_heatmap(ON/OFF)
on real .glb assets. The folder is read from CAGESKIN_REAL_ASSETS_DIR (default:
the local FlexForge demo folder); when it or one of the assets is missing the
suite prints a SKIP line and still exits 0 with a zero-count verdict, so CI stays
green without the .glb files.

Run with:
    blender --background --factory-startup --python tests/test_cageskin_real_assets_v03.py
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import statistics
import sys
import time
from typing import Optional

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cageskin  # noqa: E402
from cageskin.cageskin_clean import clean_ai_mesh  # noqa: E402
from cageskin.cageskin_pose_qa import (  # noqa: E402
    HEATMAP_ATTR_NAME,
    check_or_symmetrize_weights,
    detect_and_fix_pose_spikes,
    smooth_deform_weights,
    toggle_weight_heatmap,
)
from cageskin.cageskin_proxy_skin import proxy_skin_mesh  # noqa: E402
from cageskin.cageskin_weight_qa import inspect_weights  # noqa: E402


DL_DIR = os.environ.get(
    "CAGESKIN_REAL_ASSETS_DIR",
    r"c:\Users\checc\Desktop\BLENDER ADDONS\FlexForge\_esperimenti\demo_hq\dl",
)
REQUIRED_ASSETS = ("readyplayer_me.glb", "soldier.glb", "Michelle.glb", "Xbot.glb")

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


@dataclass
class PoseQARow:
    asset: str
    verts: int
    spikes_before: int
    spikes_after: int
    max_stretch_before: float
    max_stretch_after: float
    smoothed_verts: int
    paired_bones: int
    asymmetric_verts: int
    qa_ms: float


ROWS: list[PoseQARow] = []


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


def _load_glb_clean(
    glb_name: str,
    keep_mesh_names: Optional[set[str]] = None,
    join_parts: bool = True,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    path = os.path.join(DL_DIR, glb_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing real test asset: {path}")

    bpy.ops.import_scene.gltf(filepath=path)
    arm_obj = next(o for o in bpy.data.objects if o.type == "ARMATURE")

    if arm_obj.animation_data:
        arm_obj.animation_data_clear()
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    char_meshes = [
        o for o in bpy.data.objects
        if o.type == "MESH"
        and (
            o.parent == arm_obj
            or any(m.type == "ARMATURE" and m.object == arm_obj for m in o.modifiers)
        )
    ]
    if keep_mesh_names is not None:
        to_remove = [o for o in char_meshes if o.name not in keep_mesh_names]
        char_meshes = [o for o in char_meshes if o.name in keep_mesh_names]
        for o in to_remove:
            bpy.data.objects.remove(o, do_unlink=True)

    keep_set = set(char_meshes) | {arm_obj}
    for o in list(bpy.data.objects):
        if o not in keep_set and o.type == "MESH":
            bpy.data.objects.remove(o, do_unlink=True)

    for o in char_meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
        o.vertex_groups.clear()
        vg = o.vertex_groups.new(name=f"_PART_{o.name}")
        vg.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")

    bpy.context.view_layer.update()

    if join_parts and len(char_meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in char_meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = char_meshes[0]
        bpy.ops.object.join()
        mesh_obj = bpy.context.view_layer.objects.active
    else:
        mesh_obj = char_meshes[0]

    bpy.context.view_layer.update()
    return mesh_obj, arm_obj


def _part_vertex_indices(mesh_obj: bpy.types.Object, part_name: str) -> list[int]:
    vg = mesh_obj.vertex_groups.get(f"_PART_{part_name}")
    if vg is None:
        return []
    gid = vg.index
    return [
        v.index for v in mesh_obj.data.vertices
        if any(g.group == gid and g.weight > 0.5 for g in v.groups)
    ]


def _measure_rigid_std(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    vert_indices: list[int],
) -> float:
    if not vert_indices:
        return 0.0
    deform_names = {b.name for b in arm_obj.data.bones if b.use_deform}
    vg_by_id = {vg.index: vg.name for vg in mesh_obj.vertex_groups if vg.name in deform_names}
    per_bone_counts: dict[str, int] = {}
    per_vert_maps: list[dict[str, float]] = []
    for vi in vert_indices:
        wmap: dict[str, float] = {}
        for g in mesh_obj.data.vertices[vi].groups:
            bname = vg_by_id.get(g.group)
            if bname and g.weight > 1e-6:
                wmap[bname] = float(g.weight)
                per_bone_counts[bname] = per_bone_counts.get(bname, 0) + 1
        per_vert_maps.append(wmap)
    if not per_bone_counts:
        return 1.0
    primary = max(per_bone_counts, key=lambda b: per_bone_counts[b])
    primary_ws = [wm.get(primary, 0.0) for wm in per_vert_maps]
    other_max = max(
        (w for wm in per_vert_maps for b, w in wm.items() if b != primary),
        default=0.0,
    )
    std_val = statistics.pstdev(primary_ws) if len(primary_ws) > 1 else 0.0
    return max(std_val, other_max)


def _run_v03_workflow(
    label: str,
    glb_name: str,
    keep_mesh_names: Optional[set[str]] = None,
    join_parts: bool = True,
    rigid_part_names: tuple[str, ...] = (),
) -> None:
    print(f"Testing {label}...")
    mesh_obj, arm_obj = _load_glb_clean(glb_name, keep_mesh_names=keep_mesh_names, join_parts=join_parts)
    uvs_before = snapshot_uvs(mesh_obj)

    clean_ai_mesh(mesh_obj, armature_obj=arm_obj, remove_dust=True, protect_small_parts=True)
    proxy_skin_mesh(bpy.context, mesh_obj, arm_obj, voxel_resolution=64, max_influences=4)

    t0 = time.perf_counter()
    spike_res = detect_and_fix_pose_spikes(
        bpy.context,
        mesh_obj,
        arm_obj,
        spike_threshold=3.0,
        pose_angle_deg=45.0,
        auto_fix=True,
        max_influences=4,
    )
    smooth_res = smooth_deform_weights(
        mesh_obj,
        arm_obj,
        iterations=2,
        factor=0.5,
        max_influences=4,
        protect_rigid=True,
    )
    sym_res = check_or_symmetrize_weights(
        mesh_obj,
        arm_obj,
        mirror_mode="CHECK",
        max_influences=4,
    )
    hm_on = toggle_weight_heatmap(bpy.context, mesh_obj, arm_obj, max_influences=4, force_state=True)
    hm_off = toggle_weight_heatmap(bpy.context, mesh_obj, arm_obj, max_influences=4, force_state=False)
    qa_ms = (time.perf_counter() - t0) * 1000.0

    uvs_after = snapshot_uvs(mesh_obj)
    orphans, over_limit, max_inf = inspect_weights(mesh_obj, arm_obj, max_influences=4)
    leftover_idprops = [k for k in mesh_obj.data.keys() if k.startswith("__cageskin_")]

    check(f"{label}: spikes_after == 0", spike_res.spikes_after == 0, str(spike_res))
    check(f"{label}: max_stretch_after < 2.2", spike_res.max_stretch_after < 2.2, f"got {spike_res.max_stretch_after}")
    check(f"{label}: 0 orphans & <=4 weights", len(orphans) == 0 and over_limit == 0 and max_inf <= 4, f"orphans={len(orphans)}, max_inf={max_inf}")
    check(f"{label}: UV delta == 0.0", max_uv_delta(uvs_before, uvs_after) == 0.0)
    check(f"{label}: heatmap ON->OFF clean", hm_on.active is True and hm_off.active is False and mesh_obj.data.color_attributes.get(HEATMAP_ATTR_NAME) is None and len(leftover_idprops) == 0)

    for pn in rigid_part_names:
        r_std = _measure_rigid_std(mesh_obj, arm_obj, _part_vertex_indices(mesh_obj, pn))
        check(f"{label}: rigid {pn} std == 0.0", r_std <= 1e-5, f"std={r_std}")

    ROWS.append(
        PoseQARow(
            asset=label,
            verts=len(mesh_obj.data.vertices),
            spikes_before=spike_res.spikes_before,
            spikes_after=spike_res.spikes_after,
            max_stretch_before=spike_res.max_stretch_before,
            max_stretch_after=spike_res.max_stretch_after,
            smoothed_verts=smooth_res.smoothed_verts,
            paired_bones=sym_res.paired_bones,
            asymmetric_verts=sym_res.asymmetric_verts,
            qa_ms=qa_ms,
        )
    )


def print_table() -> None:
    print("\n=== POSE QA BENCHMARK TABLE (CageSkin v0.3.0) ===")
    hdr = (
        f"{'Asset':<24} | {'Verts':>6} | {'SpkBef':>6} | {'SpkAft':>6} | "
        f"{'StrBef':>6} | {'StrAft':>6} | {'Smooth':>6} | {'Pairs':>5} | {'Asym':>5} | {'QA(ms)':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in ROWS:
        print(
            f"{r.asset:<24} | {r.verts:>6} | {r.spikes_before:>6} | {r.spikes_after:>6} | "
            f"{r.max_stretch_before:>6.2f} | {r.max_stretch_after:>6.2f} | {r.smoothed_verts:>6} | "
            f"{r.paired_bones:>5} | {r.asymmetric_verts:>5} | {r.qa_ms:>7.1f}"
        )


def missing_real_assets() -> list[str]:
    return [name for name in REQUIRED_ASSETS if not os.path.isfile(os.path.join(DL_DIR, name))]


def main() -> int:
    cageskin.register()

    missing = missing_real_assets()
    if missing:
        print(f"SKIP: real assets not available in {DL_DIR} (missing: {', '.join(missing)})")
        print("Set CAGESKIN_REAL_ASSETS_DIR to the folder holding the .glb assets to run this suite.")
        total = PASSED + FAILED
        print(f"\nREAL_ASSETS_V03_RISULTATO passati={PASSED} falliti={FAILED} totale={total} skipped=1")
        return 0

    _run_v03_workflow("readyplayer_me (joined)", "readyplayer_me.glb", join_parts=True, rigid_part_names=("EyeLeft", "EyeRight"))
    _run_v03_workflow("soldier (joined)", "soldier.glb", keep_mesh_names={"vanguard_Mesh", "vanguard_visor"}, join_parts=True, rigid_part_names=("vanguard_visor",))
    _run_v03_workflow("Michelle (Ch03)", "Michelle.glb", join_parts=False)
    _run_v03_workflow("Xbot (joined)", "Xbot.glb", join_parts=True)

    print_table()
    total = PASSED + FAILED
    print(f"\nREAL_ASSETS_V03_RISULTATO passati={PASSED} falliti={FAILED} totale={total}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
