"""Before/After benchmark harness: Blender Native `ARMATURE_AUTO` vs CageSkin v1.0.0.

Not part of the CI glob (`tests/test_cageskin_*.py`): it is the reproducible
source of `docs/benchmarks_v100.md`. Run it with any supported Blender:

    blender --factory-startup --background --python-exit-code 1 --python tests/bench_cageskin_v100.py

Every asset is measured twice, each from a clean scene:

1. `Blender Native Automatic Weights` - `bpy.ops.object.parent_set(type="ARMATURE_AUTO")`
   on the imported/generated mesh (this is the operator that prints
   "Bone Heat Weighting: failed to find solution for one or more bones" and, in
   newer Blender releases, silently falls back to distance weights).
2. `CageSkin v1.0.0` - conservative clean (UV preserving) + watertight proxy skin
   + weight QA (4-cap, orphan rescue), then the optional Pose QA repair.

Metrics:

* `uv_delta` - max UV difference per vertex position, computed on a
  `(rounded world position) -> sorted UV corners` snapshot, so face and vertex
  removal (dust purge) cannot shift indices and fake a difference.
* `loops removed` - how many vertex positions lost geometry (dust purge).
* `orphans` / `>4 infl` / `max infl` - engine-readiness of the weights.
* `pose spikes` / `max edge stretch` - the Pose QA detector (shared-edge metric).
* `max tri stretch` - worst per-triangle edge stretch, which also works on meshes
  without shared edges; complements the edge metric.
* `skin time` / `total time` - wall clock of the weight transfer alone, and of the
  whole measured flow (CageSkin `total` includes the optional Pose QA repair).

Real assets come from `CAGESKIN_REAL_ASSETS_DIR` (default: the local FlexForge
demo folder); a missing file prints a `SKIP` row with the reason and keeps the
exit code at 0.
"""

from __future__ import annotations

import math
import os
import sys
import time

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cageskin  # noqa: E402
from cageskin.cageskin_clean import clean_ai_mesh  # noqa: E402
from cageskin.cageskin_pose_qa import detect_and_fix_pose_spikes  # noqa: E402
from cageskin.cageskin_proxy_skin import proxy_skin_mesh  # noqa: E402
from cageskin.cageskin_weight_qa import inspect_weights  # noqa: E402

ASSETS_DIR = os.environ.get(
    "CAGESKIN_REAL_ASSETS_DIR",
    r"c:\Users\checc\Desktop\BLENDER ADDONS\FlexForge\_esperimenti\demo_hq\dl",
)
XBOT = os.path.join(ASSETS_DIR, "Xbot.glb")
MAX_INFLUENCES = 4
SPIKE_THRESHOLD = 3.0
POSE_ANGLE = 45.0
ROWS: list[dict[str, object]] = []


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Scene, "cageskin"):
        cageskin.register()


# ---------------------------------------------------------------------------
# Rig and mesh builders
# ---------------------------------------------------------------------------


def make_rig(name: str = "BenchRig") -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(f"{name}_Data")
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    specs = (
        ("DEF_Hips", (0.0, 0.0, 0.80), (0.0, 0.0, 1.00), None),
        ("DEF_Spine", (0.0, 0.0, 1.00), (0.0, 0.0, 1.45), "DEF_Hips"),
        ("DEF_Head", (0.0, 0.0, 1.45), (0.0, 0.0, 1.85), "DEF_Spine"),
        ("DEF_UpperArm.L", (0.18, 0.0, 1.38), (0.48, 0.0, 1.38), "DEF_Spine"),
        ("DEF_UpperArm.R", (-0.18, 0.0, 1.38), (-0.48, 0.0, 1.38), "DEF_Spine"),
        ("DEF_Forearm.L", (0.48, 0.0, 1.38), (0.74, 0.0, 1.38), "DEF_UpperArm.L"),
        ("DEF_Forearm.R", (-0.48, 0.0, 1.38), (-0.74, 0.0, 1.38), "DEF_UpperArm.R"),
        ("DEF_Thigh.L", (0.12, 0.0, 0.78), (0.12, 0.0, 0.45), "DEF_Hips"),
        ("DEF_Thigh.R", (-0.12, 0.0, 0.78), (-0.12, 0.0, 0.45), "DEF_Hips"),
        ("DEF_Shin.L", (0.12, 0.0, 0.45), (0.12, 0.0, 0.10), "DEF_Thigh.L"),
        ("DEF_Shin.R", (-0.12, 0.0, 0.45), (-0.12, 0.0, 0.10), "DEF_Thigh.R"),
    )
    for bone_name, head, tail, parent in specs:
        bone = arm_data.edit_bones.new(bone_name)
        bone.head = head
        bone.tail = tail
        bone.use_deform = True
        if parent is not None:
            bone.parent = arm_data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj.select_set(False)
    return arm_obj


_CHARACTER_PARTS = (
    # (center, radius, x squash, segments)
    ((0.0, 0.0, 1.20), 0.24, 0.75, 240),   # torso
    ((0.0, 0.0, 1.72), 0.17, 1.00, 120),   # head
    ((0.34, 0.0, 1.38), 0.09, 0.45, 64),   # upper arm L
    ((-0.34, 0.0, 1.38), 0.09, 0.45, 64),  # upper arm R
    ((0.62, 0.0, 1.38), 0.075, 0.45, 64),  # forearm L
    ((-0.62, 0.0, 1.38), 0.075, 0.45, 64),  # forearm R
    ((0.12, 0.0, 0.62), 0.09, 0.45, 64),   # thigh L
    ((-0.12, 0.0, 0.62), 0.09, 0.45, 64),  # thigh R
    ((0.12, 0.0, 0.25), 0.075, 0.45, 64),  # shin L
    ((-0.12, 0.0, 0.25), 0.075, 0.45, 64),  # shin R
    ((0.075, 0.15, 1.74), 0.035, 1.0, 16),  # eye L
    ((-0.075, 0.15, 1.74), 0.035, 1.0, 16),  # eye R
    ((0.0, 0.0, 1.62), 0.20, 1.0, 80),     # helmet (rigid accessory)
)


def make_humanoid(
    name: str,
    segments_scale: float = 1.0,
    with_defects: bool = False,
    with_dust: bool = False,
) -> bpy.types.Object:
    """Multi-part AI-style humanoid; `segments_scale` raises the density."""
    mesh = bpy.data.meshes.new(f"{name}_Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    for center, radius, squash, segments in _CHARACTER_PARTS:
        seg = max(8, int(segments * segments_scale))
        res = bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=max(6, seg // 2), radius=radius)
        for vert in res["verts"]:
            vert.co.x *= squash
            vert.co += Vector(center)
    if with_dust:
        for idx in range(3):
            res = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.01)
            for vert in res["verts"]:
                vert.co += Vector((1.1 + idx * 0.05, 0.0, 0.2))
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.faces.ensure_lookup_table()
    if with_defects:
        # Degenerate collinear triangles (zero-area) scattered near the surface: the
        # classic AI-generator defect that breaks Bone Heat without fragmenting the body.
        for idx in range(20):
            base = Vector((0.0, 0.05, 0.15 + idx * 0.08))
            v1 = bm.verts.new(base)
            v2 = bm.verts.new(base + Vector((0.01, 0.0, 0.0)))
            v3 = bm.verts.new(base + Vector((0.02, 0.0, 0.0)))
            bm.faces.new((v1, v2, v3))
        bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        for loop in face.loops:
            loop[uv_layer].uv = (loop.vert.co.x * 0.5 + 0.5, loop.vert.co.z * 0.5)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    mesh.materials.append(bpy.data.materials.new(f"{name}Mat"))
    return obj


def make_multipart(name: str = "MultiPartChar") -> bpy.types.Object:
    return make_humanoid(name, segments_scale=0.2)


def make_dense_ai_mesh(name: str = "DenseAIMesh117k") -> bpy.types.Object:
    return make_humanoid(name, segments_scale=1.05, with_defects=True, with_dust=True)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def uv_snapshot(mesh_obj: bpy.types.Object) -> dict[tuple[int, int, int], tuple[tuple[float, float], ...]]:
    """`(rounded position) -> sorted UV corners`; index-free, survives dust purges."""
    mesh = mesh_obj.data
    if not mesh.uv_layers:
        return {}
    layer = mesh.uv_layers[0]
    uvs = layer.data
    loops = mesh.loops
    collected: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vert = mesh.vertices[loops[li].vertex_index].co
            key = (round(vert.x, 5), round(vert.y, 5), round(vert.z, 5))
            collected.setdefault(key, []).append((round(uvs[li].uv.x, 6), round(uvs[li].uv.y, 6)))
    return {key: tuple(sorted(values)) for key, values in collected.items()}


def uv_delta(
    before: dict[tuple[int, int, int], tuple[tuple[float, float], ...]],
    after: dict[tuple[int, int, int], tuple[tuple[float, float], ...]],
) -> tuple[float, int]:
    """Max UV delta on surviving positions + how many positions lost geometry."""
    removed = len(set(before) - set(after))
    delta = 0.0
    for key, corners_before in before.items():
        corners_after = after.get(key)
        if corners_after is None:
            continue
        if len(corners_before) != len(corners_after):
            delta = math.inf
            continue
        for (ax, ay), (bx, by) in zip(corners_before, corners_after):
            delta = max(delta, abs(ax - bx), abs(ay - by))
    return delta, removed


def weights_report(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> tuple[int, int, int]:
    orphans, over, max_inf = inspect_weights(mesh_obj, arm_obj, max_influences=MAX_INFLUENCES)
    return len(orphans), over, max_inf


def pose_spikes(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> tuple[int, float]:
    try:
        res = detect_and_fix_pose_spikes(
            bpy.context,
            mesh_obj,
            arm_obj,
            spike_threshold=SPIKE_THRESHOLD,
            pose_angle_deg=POSE_ANGLE,
            auto_fix=False,
            max_influences=MAX_INFLUENCES,
            rigid_island_mode="AUTO",
        )
    except ValueError:
        return -1, math.inf
    return res.spikes_before, res.max_stretch_before


def max_triangle_stretch(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, angle_deg: float = POSE_ANGLE) -> float:
    """Worst per-triangle edge stretch in a stress pose (needs no shared edges)."""
    deps = bpy.context.evaluated_depsgraph_get()
    rest = [v.co.copy() for v in mesh_obj.evaluated_get(deps).data.vertices]
    tris = [
        (poly.vertices[0], poly.vertices[1], poly.vertices[2])
        for poly in mesh_obj.data.polygons
        if len(poly.vertices) == 3
    ]
    posed_bones = 0
    for pb in arm_obj.pose.bones:
        if not pb.bone.use_deform:
            continue
        name = pb.name.lower()
        if any(token in name for token in ("spine", "upperarm", "forearm", "thigh", "shin")):
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, 0.0, math.radians(angle_deg))
            posed_bones += 1
    if posed_bones == 0:
        return 1.0
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    posed = [v.co.copy() for v in mesh_obj.evaluated_get(deps).data.vertices]
    worst = 1.0
    for a, b, c in tris:
        for i, j in ((a, b), (b, c), (c, a)):
            rest_len = (rest[i] - rest[j]).length
            if rest_len <= 1e-9:
                continue
            worst = max(worst, (posed[i] - posed[j]).length / rest_len)
    for pb in arm_obj.pose.bones:
        pb.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    return worst


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------


def load_glb(path: str) -> tuple[bpy.types.Object | None, bpy.types.Object | None]:
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    arms = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    if not meshes or not arms:
        return None, None
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in meshes:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
    mesh_obj = bpy.context.view_layer.objects.active
    return mesh_obj, arms[0]


# ---------------------------------------------------------------------------
# Benchmark drivers
# ---------------------------------------------------------------------------


def _record(
    asset: str,
    method: str,
    status: str,
    faces: int,
    verts: int,
    orphans: int,
    over: int,
    max_inf: int,
    uv: float,
    removed: int,
    spikes_pre: int,
    stretch_pre: float,
    tri_pre: float,
    spikes_post: int,
    stretch_post: float,
    skin_ms: float,
    total_ms: float,
) -> None:
    ROWS.append(
        {
            "asset": asset,
            "method": method,
            "status": status,
            "faces": faces,
            "verts": verts,
            "orphans": orphans,
            "over": over,
            "max_inf": max_inf,
            "uv": uv,
            "removed": removed,
            "spikes_pre": spikes_pre,
            "stretch_pre": stretch_pre,
            "tri": tri_pre,
            "spikes_post": spikes_post,
            "stretch_post": stretch_post,
            "skin_ms": skin_ms,
            "total_ms": total_ms,
        }
    )
    print(
        f"ROW | {asset} | {method} | {status} | faces={faces:,} | verts={verts:,} | "
        f"orphans={orphans} | over={over} | max_inf={max_inf} | uv_delta={uv:.6f} | "
        f"positions_removed={removed} | spikes_pre={spikes_pre} | stretch_pre={stretch_pre:.2f}x | "
        f"tri_stretch_pre={tri_pre:.2f}x | spikes_post={spikes_post} | "
        f"stretch_post={stretch_post:.2f}x | skin={skin_ms:.1f} ms | total={total_ms:.1f} ms",
        flush=True,
    )


def bench_native(asset: str, mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    uv_before = uv_snapshot(mesh_obj)
    status = "PASS"
    detail = ""
    t0 = time.perf_counter()
    try:
        bpy.ops.object.select_all(action="DESELECT")
        mesh_obj.select_set(True)
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        ret = bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        if ret != {"FINISHED"}:
            status = "FAIL"
            detail = str(ret)
    except RuntimeError as exc:
        status = "FAIL"
        detail = str(exc).strip().splitlines()[0]
    skin_ms = (time.perf_counter() - t0) * 1000.0
    if status == "FAIL":
        print(f"    [INFO] native AUTO error: {detail}")
    uv, removed = uv_delta(uv_before, uv_snapshot(mesh_obj))
    orphans, over, max_inf = weights_report(mesh_obj, arm_obj)
    tri = max_triangle_stretch(mesh_obj, arm_obj)
    spikes, stretch = pose_spikes(mesh_obj, arm_obj)
    _record(
        asset,
        "Blender Native Automatic Weights",
        status,
        len(mesh_obj.data.polygons),
        len(mesh_obj.data.vertices),
        orphans,
        over,
        max_inf,
        uv,
        removed,
        spikes,
        stretch,
        tri,
        spikes,
        stretch,
        skin_ms,
        skin_ms,
    )


def bench_cageskin(asset: str, mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    uv_before = uv_snapshot(mesh_obj)
    t0 = time.perf_counter()
    clean_ai_mesh(
        mesh_obj,
        armature_obj=arm_obj,
        remove_dust=True,
        protect_small_parts=True,
        remove_zero_area=True,
        recalc_normals=True,
    )
    proxy_skin_mesh(
        bpy.context,
        mesh_obj,
        arm_obj,
        voxel_resolution=64,
        max_influences=MAX_INFLUENCES,
        rigid_island_mode="AUTO",
        anti_bleed=True,
        high_density_mode=len(mesh_obj.data.polygons) > 80_000,
    )
    skin_ms = (time.perf_counter() - t0) * 1000.0
    uv, removed = uv_delta(uv_before, uv_snapshot(mesh_obj))
    orphans, over, max_inf = weights_report(mesh_obj, arm_obj)
    status = "PASS" if (orphans == 0 and over == 0 and max_inf <= MAX_INFLUENCES and uv == 0.0) else "FAIL"
    tri = max_triangle_stretch(mesh_obj, arm_obj)
    spikes_pre, stretch_pre = pose_spikes(mesh_obj, arm_obj)
    fix = detect_and_fix_pose_spikes(
        bpy.context,
        mesh_obj,
        arm_obj,
        spike_threshold=SPIKE_THRESHOLD,
        pose_angle_deg=POSE_ANGLE,
        auto_fix=True,
        max_influences=MAX_INFLUENCES,
        rigid_island_mode="AUTO",
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"    [INFO] {asset}: clean+skin={skin_ms:.1f} ms | pose QA repair={total_ms - skin_ms:.1f} ms "
        f"({spikes_pre} -> {fix.spikes_after} spikes)",
        flush=True,
    )
    _record(
        asset,
        "CageSkin v1.0.0",
        status,
        len(mesh_obj.data.polygons),
        len(mesh_obj.data.vertices),
        orphans,
        over,
        max_inf,
        uv,
        removed,
        spikes_pre,
        stretch_pre,
        tri,
        fix.spikes_after,
        fix.max_stretch_after,
        skin_ms,
        total_ms,
    )


def run_asset(asset: str, build) -> None:
    print(f"\n=== {asset} ===", flush=True)
    reset_scene()
    arm_obj = make_rig(f"{asset}Rig")
    mesh_obj, reason = build(arm_obj)
    if mesh_obj is None:
        print(f"SKIP | {asset} | reason={reason}", flush=True)
        return
    print(
        f"    [INFO] {asset}: faces={len(mesh_obj.data.polygons):,} "
        f"verts={len(mesh_obj.data.vertices):,} uv_layers={len(mesh_obj.data.uv_layers)}",
        flush=True,
    )
    bench_native(asset, mesh_obj, arm_obj)

    reset_scene()
    arm_obj = make_rig(f"{asset}Rig")
    mesh_obj, reason = build(arm_obj)
    if mesh_obj is None:
        print(f"SKIP | {asset} | reason={reason}", flush=True)
        return
    bench_cageskin(asset, mesh_obj, arm_obj)


def build_xbot(_arm_obj: bpy.types.Object):
    if not os.path.isfile(XBOT):
        return None, f"missing asset {XBOT}"
    mesh_obj, _arm = load_glb(XBOT)
    if mesh_obj is None:
        return None, "glb has no skinned mesh"
    return mesh_obj, ""


def build_dense(_arm_obj: bpy.types.Object):
    return make_dense_ai_mesh(), ""


def build_multipart(_arm_obj: bpy.types.Object):
    return make_multipart(), ""


def main() -> int:
    print(f"CageSkin v1.0.0 before/after benchmark | real assets: {ASSETS_DIR}")
    run_asset("Xbot (real AI asset)", build_xbot)
    run_asset("Dense AI mesh 117k tris", build_dense)
    run_asset("Multi-part character (13 shells)", build_multipart)

    print("\n=== MARKDOWN: WEIGHTS & TIMING ===")
    print("| Asset | Method | Operator status | Tris | Verts | Orphans | >4 infl | Max infl | UV delta | Positions removed | Skin time | Total time |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in ROWS:
        print(
            f"| {row['asset']} | {row['method']} | {row['status']} | {row['faces']:,} | "
            f"{row['verts']:,} | {row['orphans']} | {row['over']} | {row['max_inf']} | "
            f"{row['uv']:.6f} | {row['removed']} | {row['skin_ms']:.1f} ms | {row['total_ms']:.1f} ms |"
        )

    print("\n=== MARKDOWN: POSE QA ===")
    print("| Asset | Method | Pose spikes (pre-fix) | Max edge stretch (pre-fix) | Max tri stretch | Pose spikes (post-fix) | Max edge stretch (post-fix) |")
    print("|---|---|---|---|---|---|---|")
    for row in ROWS:
        print(
            f"| {row['asset']} | {row['method']} | {row['spikes_pre']} | "
            f"{row['stretch_pre']:.2f}x | {row['tri']:.2f}x | {row['spikes_post']} | "
            f"{row['stretch_post']:.2f}x |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
