"""Real-asset bug-hunt and Before/After benchmark suite for CageSkin v0.2.0.

Compares Blender Native ARMATURE_AUTO vs CageSkin v0.2.0 on real .glb rigs. The
folder is read from CAGESKIN_REAL_ASSETS_DIR (default: the local FlexForge demo
folder); when it or one of the assets is missing the suite prints a SKIP line and
still exits 0 with a zero-count verdict, so CI stays green without the .glb files.

Run with:
    blender --background --factory-startup --python tests/test_cageskin_real_assets_v02.py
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
from mathutils import Euler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cageskin  # noqa: E402
from cageskin.cageskin_audit import audit_mesh  # noqa: E402
from cageskin.cageskin_clean import clean_ai_mesh  # noqa: E402
from cageskin.cageskin_islands import segment_mesh_islands  # noqa: E402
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
class BenchRow:
    asset: str
    method: str
    status: str
    orphans: int
    max_influences: int
    uv_delta: float
    rigid_std: Optional[float]
    inter_bleed: Optional[float]
    runtime_ms: float
    pose_disp: float


BENCH_ROWS: list[BenchRow] = []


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
        for key, (ax, ay) in la.items():
            other = lb.get(key)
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
) -> tuple[bpy.types.Object, bpy.types.Object, list[str]]:
    """Import .glb, strip helper meshes & pre-existing skinning, tag parts, optionally join."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    path = os.path.join(DL_DIR, glb_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing real test asset: {path}")

    bpy.ops.import_scene.gltf(filepath=path)
    arm_obj = next(o for o in bpy.data.objects if o.type == "ARMATURE")

    # Reset animation / pose to rest
    if arm_obj.animation_data:
        arm_obj.animation_data_clear()
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    # Filter real character meshes (excludes glTF custom bone shape Icosphere helpers)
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

    # Also remove glTF bone helper meshes from scene data to keep object counts clean
    keep_set = set(char_meshes) | {arm_obj}
    for o in list(bpy.data.objects):
        if o not in keep_set and o.type == "MESH":
            bpy.data.objects.remove(o, do_unlink=True)

    part_names: list[str] = []
    for o in char_meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
        o.vertex_groups.clear()
        tag_name = f"_PART_{o.name}"
        vg = o.vertex_groups.new(name=tag_name)
        vg.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
        part_names.append(o.name)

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
    return mesh_obj, arm_obj, part_names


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
    """Measure weight std on the dominant deform bone of a rigid part (0.0 = uniform rigid)."""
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
        return 1.0  # completely unskinned / failed
    primary_bone = max(per_bone_counts, key=lambda b: per_bone_counts[b])
    primary_ws = [wm.get(primary_bone, 0.0) for wm in per_vert_maps]
    other_max = max(
        (w for wm in per_vert_maps for b, w in wm.items() if b != primary_bone),
        default=0.0,
    )
    std_val = statistics.pstdev(primary_ws) if len(primary_ws) > 1 else 0.0
    return max(std_val, other_max)


def _measure_bleed(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    vert_indices: list[int],
    forbidden_substrings: tuple[str, ...],
) -> float:
    if not vert_indices:
        return 0.0
    deform_names = {b.name for b in arm_obj.data.bones if b.use_deform}
    forbidden_ids = {
        vg.index for vg in mesh_obj.vertex_groups
        if vg.name in deform_names and any(sub in vg.name.lower() for sub in forbidden_substrings)
    }
    max_w = 0.0
    for vi in vert_indices:
        for g in mesh_obj.data.vertices[vi].groups:
            if g.group in forbidden_ids and g.weight > max_w:
                max_w = float(g.weight)
    return max_w


def _measure_pose_displacement(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
) -> float:
    deps = bpy.context.evaluated_depsgraph_get()
    rest_cos = [v.co.copy() for v in mesh_obj.evaluated_get(deps).data.vertices]

    def _find_bone(candidates: tuple[str, ...]) -> Optional[bpy.types.PoseBone]:
        for cand in candidates:
            for pb in arm_obj.pose.bones:
                if pb.bone.use_deform and pb.name.lower().endswith(cand):
                    return pb
        return None

    for cand, ang in [
        (("spine", "spine1"), (0.35, 0.0, 0.25)),
        (("leftarm", "upperarm.l"), (0.0, 0.0, 0.55)),
        (("leftupleg", "thigh.l"), (-0.50, 0.0, 0.0)),
    ]:
        pb = _find_bone(cand)
        if pb is not None:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler(ang, "XYZ")
    bpy.context.view_layer.update()

    deps = bpy.context.evaluated_depsgraph_get()
    eval_mesh = mesh_obj.evaluated_get(deps).data
    return max((v.co - r).length for v, r in zip(eval_mesh.vertices, rest_cos))


def _benchmark_pair(
    label: str,
    glb_name: str,
    keep_mesh_names: Optional[set[str]] = None,
    join_parts: bool = True,
    rigid_part_names: tuple[str, ...] = (),
    bleed_part_names: tuple[str, ...] = (),
    bleed_forbidden_bones: tuple[str, ...] = ("upleg", "leg", "foot", "thigh", "shin"),
) -> dict[str, BenchRow]:
    results: dict[str, BenchRow] = {}

    # 1. Blender Native ARMATURE_AUTO
    mesh_nat, arm_nat, _ = _load_glb_clean(glb_name, keep_mesh_names=keep_mesh_names, join_parts=join_parts)
    uvs_nat_before = snapshot_uvs(mesh_nat)
    t0 = time.perf_counter()
    nat_status = "OK"
    try:
        bpy.ops.object.select_all(action="DESELECT")
        mesh_nat.select_set(True)
        arm_nat.select_set(True)
        bpy.context.view_layer.objects.active = arm_nat
        ret = bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        if ret != {"FINISHED"}:
            nat_status = str(ret)
    except RuntimeError as exc:
        nat_status = f"ERR:{exc}"
    nat_ms = (time.perf_counter() - t0) * 1000.0
    uvs_nat_after = snapshot_uvs(mesh_nat)
    orphans_nat, _over_nat, max_inf_nat = inspect_weights(mesh_nat, arm_nat, max_influences=4)

    nat_rigid = (
        max(_measure_rigid_std(mesh_nat, arm_nat, _part_vertex_indices(mesh_nat, pn)) for pn in rigid_part_names)
        if rigid_part_names else None
    )
    nat_bleed = (
        max(_measure_bleed(mesh_nat, arm_nat, _part_vertex_indices(mesh_nat, pn), bleed_forbidden_bones) for pn in bleed_part_names)
        if bleed_part_names else None
    )
    nat_disp = _measure_pose_displacement(mesh_nat, arm_nat)
    row_nat = BenchRow(
        asset=label,
        method="Native AUTO",
        status=nat_status,
        orphans=len(orphans_nat),
        max_influences=max_inf_nat,
        uv_delta=max_uv_delta(uvs_nat_before, uvs_nat_after),
        rigid_std=nat_rigid,
        inter_bleed=nat_bleed,
        runtime_ms=nat_ms,
        pose_disp=nat_disp,
    )
    BENCH_ROWS.append(row_nat)
    results["native"] = row_nat

    # 2. CageSkin v0.2.0
    mesh_cs, arm_cs, _ = _load_glb_clean(glb_name, keep_mesh_names=keep_mesh_names, join_parts=join_parts)
    uvs_cs_before = snapshot_uvs(mesh_cs)
    faces_before = len(mesh_cs.data.polygons)
    objs_before = len(bpy.data.objects)
    meshes_before = len(bpy.data.meshes)

    t1 = time.perf_counter()
    clean_res = clean_ai_mesh(
        mesh_cs,
        armature_obj=arm_cs,
        remove_dust=True,
        protect_small_parts=True,
        remove_zero_area=True,
        recalc_normals=True,
    )
    skin_res = proxy_skin_mesh(
        bpy.context,
        mesh_cs,
        arm_cs,
        voxel_resolution=64,
        max_influences=4,
        rigid_island_mode="AUTO",
        anti_bleed=True,
    )
    cs_ms = (time.perf_counter() - t1) * 1000.0
    uvs_cs_after = snapshot_uvs(mesh_cs)

    cs_rigid = (
        max(_measure_rigid_std(mesh_cs, arm_cs, _part_vertex_indices(mesh_cs, pn)) for pn in rigid_part_names)
        if rigid_part_names else None
    )
    cs_bleed = (
        max(_measure_bleed(mesh_cs, arm_cs, _part_vertex_indices(mesh_cs, pn), bleed_forbidden_bones) for pn in bleed_part_names)
        if bleed_part_names else None
    )
    cs_disp = _measure_pose_displacement(mesh_cs, arm_cs)

    check(f"{label} CageSkin: 0 dust removed from real asset", clean_res.removed_dust_islands == 0 and len(mesh_cs.data.polygons) == faces_before, str(clean_res))
    check(f"{label} CageSkin: 0 leaked objects/meshes", len(bpy.data.objects) == objs_before and len(bpy.data.meshes) == meshes_before)

    row_cs = BenchRow(
        asset=label,
        method=f"CageSkin ({skin_res.skin_method[:4]})",
        status="OK",
        orphans=skin_res.qa.orphans_after,
        max_influences=skin_res.qa.max_influences_after,
        uv_delta=max_uv_delta(uvs_cs_before, uvs_cs_after),
        rigid_std=cs_rigid,
        inter_bleed=cs_bleed,
        runtime_ms=cs_ms,
        pose_disp=cs_disp,
    )
    BENCH_ROWS.append(row_cs)
    results["cageskin"] = row_cs
    return results


def test_real_assets() -> None:
    print("Real-Asset Benchmark & Bug-Hunt (CageSkin v0.2.0 vs Blender Native ARMATURE_AUTO)")

    # 1. readyplayer_me.glb (Joined 10-mesh character, excluding glTF Icosphere bone shape)
    rpm = _benchmark_pair(
        "readyplayer_me (joined)",
        "readyplayer_me.glb",
        join_parts=True,
        rigid_part_names=("EyeLeft", "EyeRight"),
        bleed_part_names=("EyeLeft", "EyeRight", "Wolf3D_Teeth"),
        bleed_forbidden_bones=("upleg", "leg", "foot", "toe", "arm", "hand"),
    )["cageskin"]
    check("RPM joined: 0 orphans", rpm.orphans == 0, str(rpm))
    check("RPM joined: max_influences <= 4", rpm.max_influences <= 4, str(rpm))
    check("RPM joined: UV delta == 0.0", rpm.uv_delta == 0.0, str(rpm))
    check("RPM joined: EyeLeft/EyeRight rigid std == 0.0", rpm.rigid_std is not None and rpm.rigid_std <= 1e-5, str(rpm))
    check("RPM joined: 0 limb bleed on Eyes/Teeth", rpm.inter_bleed is not None and rpm.inter_bleed <= 1e-4, str(rpm))
    check("RPM joined: pose deformation > 0.05", rpm.pose_disp > 0.05, str(rpm))

    # 2. readyplayer_me.glb individual multi-island meshes (Wolf3D_Head & Wolf3D_Teeth)
    # Note: raw topological UV islands are [5, 4], seam-welded physical islands are [1, 3]
    for part_name, expected_islands in [("Wolf3D_Head", 1), ("Wolf3D_Teeth", 3)]:
        mesh_p, arm_p, _ = _load_glb_clean("readyplayer_me.glb", keep_mesh_names={part_name}, join_parts=False)
        seg = segment_mesh_islands(mesh_p, arm_p)
        rep = audit_mesh(mesh_p, arm_p)
        check(f"RPM {part_name}: seam-welded island count == {expected_islands}", len(seg.islands) == expected_islands, f"got {len(seg.islands)}")
        check(f"RPM {part_name}: audit dust_island_count == 0", rep.dust_island_count == 0, str(rep))
        p_res = _benchmark_pair(
            f"RPM:{part_name}",
            "readyplayer_me.glb",
            keep_mesh_names={part_name},
            join_parts=False,
        )["cageskin"]
        check(f"RPM {part_name}: 0 orphans & <=4 weights & UV 0.0", p_res.orphans == 0 and p_res.max_influences <= 4 and p_res.uv_delta == 0.0, str(p_res))

    # 3. soldier.glb (Joined vanguard_Mesh + vanguard_visor)
    sol = _benchmark_pair(
        "soldier (joined)",
        "soldier.glb",
        keep_mesh_names={"vanguard_Mesh", "vanguard_visor"},
        join_parts=True,
        rigid_part_names=("vanguard_visor",),
        bleed_part_names=("vanguard_visor",),
        bleed_forbidden_bones=("upleg", "leg", "foot", "arm", "hand", "spine"),
    )["cageskin"]
    check("Soldier joined: 0 orphans", sol.orphans == 0, str(sol))
    check("Soldier joined: max_influences <= 4", sol.max_influences <= 4, str(sol))
    check("Soldier joined: UV delta == 0.0 across 7 UV layers", sol.uv_delta == 0.0, str(sol))
    check("Soldier joined: vanguard_visor rigid std == 0.0", sol.rigid_std is not None and sol.rigid_std <= 1e-5, str(sol))
    check("Soldier joined: 0 non-head bleed on visor", sol.inter_bleed is not None and sol.inter_bleed <= 1e-4, str(sol))
    check("Soldier joined: pose deformation > 0.05", sol.pose_disp > 0.05, str(sol))

    # 4. Michelle.glb (Ch03, 28,106 faces, 81 UV-split islands stitched into 16 physical shells)
    mesh_m, arm_m, _ = _load_glb_clean("Michelle.glb", join_parts=False)
    seg_m = segment_mesh_islands(mesh_m, arm_m)
    check("Michelle Ch03: UV-split islands seam-welded to 16 physical islands (< 81 raw)", len(seg_m.islands) == 16, f"got {len(seg_m.islands)}")
    mic = _benchmark_pair("Michelle (Ch03)", "Michelle.glb", join_parts=False)["cageskin"]
    check("Michelle Ch03: 0 orphans & <=4 weights & UV 0.0", mic.orphans == 0 and mic.max_influences <= 4 and mic.uv_delta == 0.0, str(mic))
    check("Michelle Ch03: pose deformation > 0.05", mic.pose_disp > 0.05, str(mic))

    # 5. Xbot.glb (Joined Beta_Surface + Beta_Joints)
    xb = _benchmark_pair("Xbot (joined)", "Xbot.glb", join_parts=True)["cageskin"]
    check("Xbot joined: 0 orphans & <=4 weights & UV 0.0", xb.orphans == 0 and xb.max_influences <= 4 and xb.uv_delta == 0.0, str(xb))
    check("Xbot joined: pose deformation > 0.05", xb.pose_disp > 0.05, str(xb))


def print_benchmark_table() -> None:
    print("\n=== BEFORE / AFTER BENCHMARK TABLE (Native ARMATURE_AUTO vs CageSkin v0.2.0) ===")
    header = (
        f"{'Asset':<24} | {'Method':<16} | {'Orph':>5} | {'MaxInf':>6} | "
        f"{'UVDelta':>7} | {'RigidStd':>8} | {'Bleed':>7} | {'Time(ms)':>8} | {'PoseDisp':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in BENCH_ROWS:
        r_std = f"{r.rigid_std:.4f}" if r.rigid_std is not None else "n/a"
        r_bleed = f"{r.inter_bleed:.4f}" if r.inter_bleed is not None else "n/a"
        print(
            f"{r.asset:<24} | {r.method:<16} | {r.orphans:>5} | {r.max_influences:>6} | "
            f"{r.uv_delta:>7.4f} | {r_std:>8} | {r_bleed:>7} | {r.runtime_ms:>8.1f} | {r.pose_disp:>8.4f}"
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
        print(f"\nREAL_ASSETS_RISULTATO passati={PASSED} falliti={FAILED} totale={total} skipped=1")
        return 0

    test_real_assets()
    print_benchmark_table()

    total = PASSED + FAILED
    print(f"\nREAL_ASSETS_RISULTATO passati={PASSED} falliti={FAILED} totale={total}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
