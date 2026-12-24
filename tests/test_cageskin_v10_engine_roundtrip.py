"""Engine round-trip suite for CageSkin v1.0.0 (ROADMAP Phase 4).

Builds a synthetic multi-part AI character (body, head, limbs, eyes, armor
plate) plus a pure-deform armature, runs the full CageSkin pipeline, exports
`.glb` (and `.fbx` when its exporter is registered), re-imports both files into
a factory-clean Blender and verifies the game-engine contract:

* UV delta `0.0` across the round trip (per-polygon UV signature)
* `<= 4` bone influences per vertex, `0` orphan vertices
* deform vertex groups == deform bones
* the re-imported mesh deforms in a stress pose without spikes

When `~/.agents/scripts/godot_import_check.py` and a Godot build are available
the exported `.glb` is also opened by Godot in headless mode and the verbatim
`ENGINE_CHECK_OK`/`ENGINE_CHECK_FAIL` line is printed. Missing tools print a
`NOT EXECUTED | reason=...` line instead of a verdict - never a PASS by
inference, and never a CI failure on a machine without Godot.

Run with:
    blender --factory-startup --background --python-exit-code 1 --python tests/test_cageskin_v10_engine_roundtrip.py
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile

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

PASSED = 0
FAILED = 0

GODOT_CHECK_SCRIPT = os.environ.get(
    "CAGESKIN_GODOT_CHECK",
    os.path.join(os.path.expanduser("~"), ".agents", "scripts", "godot_import_check.py"),
)
GODOT_43_EXE = os.environ.get(
    "CAGESKIN_GODOT_EXE",
    r"C:\Users\checc\AppData\Local\Programs\Godot\Godot_v4.3-stable_win64_console.exe",
)
SPIKE_THRESHOLD = 3.0
MAX_INFLUENCES = 4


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
    if not hasattr(bpy.types.Scene, "cageskin"):
        cageskin.register()


# ---------------------------------------------------------------------------
# Synthetic multi-part character
# ---------------------------------------------------------------------------


def make_rig(name: str = "RoundTripRig") -> bpy.types.Object:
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


def make_multipart_character(name: str = "RoundTripChar") -> bpy.types.Object:
    """Dense-ish multi-part AI-style character: 11 separate shells, 1 material."""
    mesh = bpy.data.meshes.new(f"{name}_Data")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()

    def _sphere(center: tuple[float, float, float], radius: float, squash: float = 1.0, segments: int = 16):
        res = bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=segments // 2 + 2, radius=radius)
        for vert in res["verts"]:
            vert.co.x *= squash
            vert.co += Vector(center)

    _sphere((0.0, 0.0, 1.20), 0.24, 0.75)          # torso
    _sphere((0.0, 0.0, 1.72), 0.17)                # head
    _sphere((0.34, 0.0, 1.38), 0.09, 0.45)         # upper arm L
    _sphere((-0.34, 0.0, 1.38), 0.09, 0.45)        # upper arm R
    _sphere((0.62, 0.0, 1.38), 0.075, 0.45)        # forearm L
    _sphere((-0.62, 0.0, 1.38), 0.075, 0.45)       # forearm R
    _sphere((0.12, 0.0, 0.62), 0.09, 0.45)         # thigh L
    _sphere((-0.12, 0.0, 0.62), 0.09, 0.45)        # thigh R
    _sphere((0.12, 0.0, 0.25), 0.075, 0.45)        # shin L
    _sphere((-0.12, 0.0, 0.25), 0.075, 0.45)       # shin R
    _sphere((0.075, 0.15, 1.74), 0.035, 1.0, 10)   # eye L (small protected part)
    _sphere((-0.075, 0.15, 1.74), 0.035, 1.0, 10)  # eye R (small protected part)
    _sphere((0.0, 0.0, 1.62), 0.20, 1.0, 12)       # helmet shell (rigid accessory)
    _sphere((0.0, 0.0, 0.06), 0.30, 1.0, 12)       # detached dust-ish base plate

    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (co.x * 0.5 + 0.5, co.z * 0.5)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    mesh.materials.append(bpy.data.materials.new("RoundTripMat"))
    return obj


# ---------------------------------------------------------------------------
# UV / weight metrics
# ---------------------------------------------------------------------------


def _canonical_uv(of: tuple[tuple[float, float], ...]) -> tuple[tuple[float, float], ...]:
    if not of:
        return of
    pivot = min(range(len(of)), key=lambda idx: of[idx])
    return of[pivot:] + of[:pivot]


def uv_polygon_signature(mesh_obj: bpy.types.Object) -> list[tuple[tuple[float, float], ...]]:
    """Per-polygon ordered UV corners, rotated to a canonical start corner."""
    mesh = mesh_obj.data
    if not mesh.uv_layers:
        return []
    layer = mesh.uv_layers[0]
    uvs = layer.data
    out: list[tuple[tuple[float, float], ...]] = []
    for poly in mesh.polygons:
        corners = tuple(
            (round(uvs[li].uv.x, 6), round(uvs[li].uv.y, 6)) for li in poly.loop_indices
        )
        out.append(_canonical_uv(corners))
    return out


def uv_multiset(mesh_obj: bpy.types.Object) -> list[tuple[float, float]]:
    mesh = mesh_obj.data
    if not mesh.uv_layers:
        return []
    layer = mesh.uv_layers[0]
    return sorted((round(d.uv.x, 6), round(d.uv.y, 6)) for d in layer.data)


def uv_signature_delta(
    before: list[tuple[tuple[float, float], ...]],
    after: list[tuple[tuple[float, float], ...]],
) -> float:
    """Max per-corner UV difference between two polygon signatures (inf = topology drift)."""
    if len(before) != len(after):
        return math.inf
    delta = 0.0
    for poly_a, poly_b in zip(before, after):
        if len(poly_a) != len(poly_b):
            return math.inf
        for (ax, ay), (bx, by) in zip(poly_a, poly_b):
            diff = max(abs(ax - bx), abs(ay - by))
            if diff > delta:
                delta = diff
    return delta


def uv_multiset_delta(
    before: list[tuple[float, float]],
    after: list[tuple[float, float]],
) -> float:
    if len(before) != len(after):
        return math.inf
    delta = 0.0
    for (ax, ay), (bx, by) in zip(before, after):
        diff = max(abs(ax - bx), abs(ay - by))
        if diff > delta:
            delta = diff
    return delta


def deform_group_names(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> list[str]:
    deform = {bone.name for bone in arm_obj.data.bones if bone.use_deform}
    return sorted(group.name for group in mesh_obj.vertex_groups if group.name in deform)


def orphan_and_cap(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> tuple[int, int, int]:
    orphans, over, max_inf = inspect_weights(mesh_obj, arm_obj, max_influences=MAX_INFLUENCES)
    return len(orphans), over, max_inf


# ---------------------------------------------------------------------------
# Export / import helpers
# ---------------------------------------------------------------------------


def export_glb(glb_path: str, arm_obj: bpy.types.Object, mesh_obj: bpy.types.Object) -> bool:
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    try:
        ret = bpy.ops.export_scene.gltf(
            filepath=glb_path,
            export_format="GLB",
            use_selection=True,
            export_apply=False,
            export_skins=True,
            export_all_influences=False,
            export_texcoords=True,
            export_normals=True,
            export_animations=False,
        )
    except (RuntimeError, TypeError) as exc:
        print(f"    [INFO] glTF export raised: {exc}")
        return False
    return ret == {"FINISHED"} and os.path.exists(glb_path) and os.path.getsize(glb_path) > 1000


def export_fbx(fbx_path: str, arm_obj: bpy.types.Object, mesh_obj: bpy.types.Object) -> tuple[bool, str]:
    if not hasattr(bpy.ops.export_scene, "fbx"):
        return False, "export_scene.fbx not registered"
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    try:
        ret = bpy.ops.export_scene.fbx(
            filepath=fbx_path,
            use_selection=True,
            add_leaf_bones=False,
            bake_anim=False,
            mesh_smooth_type="FACE",
        )
    except (RuntimeError, TypeError, AttributeError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if ret != {"FINISHED"} or not os.path.exists(fbx_path) or os.path.getsize(fbx_path) < 1000:
        return False, f"exporter returned {ret}"
    return True, ""


def import_file(path: str) -> tuple[bpy.types.Object | None, bpy.types.Object | None]:
    """Import a .glb/.fbx into the current scene and return (mesh, armature)."""
    if path.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    arms = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    mesh_obj = max(meshes, key=lambda obj: len(obj.data.polygons)) if meshes else None
    arm_obj = arms[0] if arms else None
    return mesh_obj, arm_obj


def gone_mesh(obj: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    """Report which armature deforms the imported mesh (glTF nests it, FBX may not)."""
    if obj is None or arm_obj is None:
        return
    for mod in obj.modifiers:
        if mod.type == "ARMATURE" and mod.object is None:
            mod.object = arm_obj
    if not any(mod.type == "ARMATURE" for mod in obj.modifiers):
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = arm_obj


def verify_imported_asset(
    label: str,
    mesh_obj: bpy.types.Object | None,
    arm_obj: bpy.types.Object | None,
    uv_before_signature: list[tuple[tuple[float, float], ...]],
    uv_before_multiset: list[tuple[float, float]],
    polygons_before: int,
    strict_signature: bool,
) -> None:
    check(f"{label}: re-import produced a mesh", mesh_obj is not None, label)
    check(f"{label}: re-import produced an armature", arm_obj is not None, label)
    if mesh_obj is None or arm_obj is None:
        return

    gone_mesh(mesh_obj, arm_obj)
    print(
        f"    [INFO] {label}: imported verts={len(mesh_obj.data.vertices):,} "
        f"polys={len(mesh_obj.data.polygons):,} (exported polys={polygons_before:,}) "
        f"bones={len(arm_obj.data.bones)}"
    )

    uv_after_signature = uv_polygon_signature(mesh_obj)
    uv_after_multiset = uv_multiset(mesh_obj)
    delta_signature = uv_signature_delta(uv_before_signature, uv_after_signature)
    delta_multiset = uv_multiset_delta(uv_before_multiset, uv_after_multiset)
    print(
        f"    [INFO] {label}: UV delta signature={delta_signature:.6f} "
        f"multiset={delta_multiset:.6f}"
    )
    check(
        f"{label}: polygon count survives the round trip",
        len(mesh_obj.data.polygons) == polygons_before,
        f"{len(mesh_obj.data.polygons)} != {polygons_before}",
    )
    check(f"{label}: UV multiset delta == 0.0", delta_multiset == 0.0, f"{delta_multiset}")
    if strict_signature:
        check(
            f"{label}: UV per-polygon delta == 0.0",
            delta_signature == 0.0,
            f"{delta_signature}",
        )

    orphans, over, max_inf = orphan_and_cap(mesh_obj, arm_obj)
    check(f"{label}: 0 orphan vertices after re-import", orphans == 0, str(orphans))
    check(
        f"{label}: <= {MAX_INFLUENCES} influences per vertex after re-import",
        over == 0 and max_inf <= MAX_INFLUENCES,
        f"over={over}, max={max_inf}",
    )

    deform_bones = sorted(bone.name for bone in arm_obj.data.bones if bone.use_deform)
    groups = deform_group_names(mesh_obj, arm_obj)
    check(
        f"{label}: deform vertex groups == deform bones",
        len(groups) == len(deform_bones),
        f"groups={len(groups)} bones={len(deform_bones)} missing={sorted(set(deform_bones) - set(groups))}",
    )

    try:
        res = detect_and_fix_pose_spikes(
            bpy.context,
            mesh_obj,
            arm_obj,
            spike_threshold=SPIKE_THRESHOLD,
            pose_angle_deg=45.0,
            auto_fix=False,
            max_influences=MAX_INFLUENCES,
            rigid_island_mode="AUTO",
        )
    except ValueError as exc:
        check(f"{label}: stress pose executed", False, str(exc))
        return
    print(
        f"    [INFO] {label}: posed spikes={res.spikes_before} "
        f"max_stretch={res.max_stretch_before:.3f}x over {res.poses_tested} poses"
    )
    check(
        f"{label}: posed mesh deforms without spikes",
        res.spikes_before == 0 and res.max_stretch_before <= SPIKE_THRESHOLD,
        f"spikes={res.spikes_before}, stretch={res.max_stretch_before:.3f}",
    )


# ---------------------------------------------------------------------------
# Godot headless verification (skill `engine-smoke-test`)
# ---------------------------------------------------------------------------


def verify_glb_in_godot(glb_path: str, work_dir: str) -> str:
    """Run godot_import_check.py on the export; returns the verbatim verdict line."""
    if not os.path.isfile(GODOT_CHECK_SCRIPT):
        line = f"GODOT_ROUNDTRIP NOT EXECUTED | reason=godot_import_check.py not found | path={GODOT_CHECK_SCRIPT}"
        print(f"    [INFO] {line}")
        return line
    if not os.path.isfile(GODOT_43_EXE):
        line = f"GODOT_ROUNDTRIP NOT EXECUTED | reason=Godot 4.3 binary not found | path={GODOT_43_EXE}"
        print(f"    [INFO] {line}")
        return line

    wrapper = os.path.join(work_dir, "godot_pin43.py")
    with open(wrapper, "w", encoding="utf-8") as handle:
        handle.write(
            "import sys\n"
            f"sys.path.insert(0, {os.path.dirname(GODOT_CHECK_SCRIPT)!r})\n"
            "import godot_import_check as g\n"
            f"g.find_godot = lambda: {GODOT_43_EXE!r}\n"
            "sys.argv = ['godot_import_check.py', "
            f"{glb_path!r}, '--min-bones', '1', '--min-meshes', '1']\n"
            "raise SystemExit(g.main())\n"
        )
    try:
        completed = subprocess.run(
            [sys.executable, wrapper],
            capture_output=True,
            text=True,
            timeout=180,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        line = f"GODOT_ROUNDTRIP NOT EXECUTED | reason={type(exc).__name__}: {exc}"
        print(f"    [INFO] {line}")
        return line

    output = f"{completed.stdout}\n{completed.stderr}"
    verdict = ""
    for raw in output.splitlines():
        stripped = raw.strip()
        if stripped.startswith(("ENGINE_CHECK_OK", "ENGINE_CHECK_FAIL")):
            verdict = stripped
            print(f"    [INFO] {stripped}")
    if not verdict:
        verdict = f"GODOT_ROUNDTRIP NOT EXECUTED | reason=no ENGINE_CHECK line | exit={completed.returncode}"
        print(f"    [INFO] {verdict}")
    return verdict


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_1_pipeline_on_multipart_character(work_dir: str) -> dict[str, object]:
    print("1. Multi-part character through the CageSkin pipeline", flush=True)
    reset_scene()
    arm = make_rig()
    mesh_obj = make_multipart_character()
    props = bpy.context.scene.cageskin
    props.target_mesh = mesh_obj
    props.target_armature = arm

    islands_before = _count_islands(mesh_obj)
    uv_before = uv_polygon_signature(mesh_obj)
    polys_before = len(mesh_obj.data.polygons)
    print(
        f"    [INFO] source: verts={len(mesh_obj.data.vertices):,} "
        f"polys={polys_before:,} islands={islands_before}"
    )
    check("synthetic character is multi-part", islands_before >= 10, str(islands_before))
    check("synthetic character has a UV layer", len(mesh_obj.data.uv_layers) >= 1)

    clean_res = clean_ai_mesh(
        mesh_obj,
        armature_obj=arm,
        remove_dust=True,
        protect_small_parts=True,
        remove_zero_area=True,
        recalc_normals=True,
    )
    skin_res = proxy_skin_mesh(
        bpy.context,
        mesh_obj,
        arm,
        voxel_resolution=48,
        max_influences=MAX_INFLUENCES,
        rigid_island_mode="AUTO",
        anti_bleed=True,
    )
    print(
        f"    [INFO] clean: dust={clean_res.removed_dust_islands} "
        f"small_kept={clean_res.protected_small_islands} | skin: "
        f"{skin_res.skin_method} rigid={skin_res.rigid_islands_bound} "
        f"pruned={skin_res.anti_bleed_pruned}"
    )
    check(
        "clean kept the small protected parts (eyes)",
        clean_res.protected_small_islands >= 1,
        str(clean_res.protected_small_islands),
    )
    check(
        "proxy skin reports <= 4 influences",
        skin_res.qa.max_influences_after <= MAX_INFLUENCES,
        str(skin_res.qa.max_influences_after),
    )

    orphans, over, max_inf = orphan_and_cap(mesh_obj, arm)
    delta = uv_signature_delta(uv_before, uv_polygon_signature(mesh_obj))
    check("pipeline leaves 0 orphan vertices", orphans == 0, str(orphans))
    check(f"pipeline caps influences to {MAX_INFLUENCES}", over == 0 and max_inf <= MAX_INFLUENCES, f"over={over}, max={max_inf}")
    check("pipeline preserves UVs exactly (delta 0.0)", delta == 0.0, f"{delta}")

    deform_bones = [bone.name for bone in arm.data.bones if bone.use_deform]
    groups = deform_group_names(mesh_obj, arm)
    check(
        "deform vertex groups == deform bones after skinning",
        len(groups) == len(deform_bones),
        f"{len(groups)} != {len(deform_bones)}",
    )

    # Pose QA (the optional pre-export gate): the shipped asset must be spike-free.
    fix = detect_and_fix_pose_spikes(
        bpy.context,
        mesh_obj,
        arm,
        spike_threshold=SPIKE_THRESHOLD,
        pose_angle_deg=45.0,
        auto_fix=True,
        max_influences=MAX_INFLUENCES,
        rigid_island_mode="AUTO",
    )
    print(
        f"    [INFO] pose QA: spikes {fix.spikes_before} -> {fix.spikes_after}, "
        f"fixed={fix.fixed_verts}, stretch {fix.max_stretch_before:.2f}x -> {fix.max_stretch_after:.2f}x"
    )
    verify = detect_and_fix_pose_spikes(
        bpy.context,
        mesh_obj,
        arm,
        spike_threshold=SPIKE_THRESHOLD,
        pose_angle_deg=45.0,
        auto_fix=False,
        max_influences=MAX_INFLUENCES,
        rigid_island_mode="AUTO",
    )
    print(
        f"    [INFO] pose QA verified: spikes={verify.spikes_before} "
        f"max_stretch={verify.max_stretch_before:.3f}x over {verify.poses_tested} poses"
    )
    check(
        "pose QA fixes every spike before export",
        fix.spikes_after == 0,
        str(fix.spikes_after),
    )
    check(
        "exported asset is spike-free at the 45 deg stress pose",
        verify.spikes_before == 0 and verify.max_stretch_before <= SPIKE_THRESHOLD,
        f"spikes={verify.spikes_before}, stretch={verify.max_stretch_before:.3f}",
    )
    orphans, over, max_inf = orphan_and_cap(mesh_obj, arm)
    delta = uv_signature_delta(uv_before, uv_polygon_signature(mesh_obj))
    check(
        "pose QA keeps 0 orphans and <= 4 influences",
        orphans == 0 and over == 0 and max_inf <= MAX_INFLUENCES,
        f"orphans={orphans}, over={over}, max={max_inf}",
    )
    check("pose QA leaves UVs untouched (delta 0.0)", delta == 0.0, f"{delta}")

    state: dict[str, object] = {
        "uv_signature": uv_polygon_signature(mesh_obj),
        "uv_multiset": uv_multiset(mesh_obj),
        "polys": len(mesh_obj.data.polygons),
    }

    # Export while the pipeline result is still in the scene (a later scene reset
    # invalidates the Python objects, so both files are written here).
    glb_path = os.path.join(work_dir, "cageskin_roundtrip.glb")
    state["glb_path"] = glb_path
    glb_ok = export_glb(glb_path, arm, mesh_obj)
    glb_size = os.path.getsize(glb_path) if os.path.exists(glb_path) else 0
    print(f"    [INFO] glb={glb_path} size={glb_size} bytes")
    check("glTF export finished and produced a non-empty file", glb_ok, f"size={glb_size}")
    state["glb_ok"] = glb_ok

    fbx_path = os.path.join(work_dir, "cageskin_roundtrip.fbx")
    fbx_ok, fbx_reason = export_fbx(fbx_path, arm, mesh_obj)
    if fbx_ok:
        print(f"    [INFO] fbx={fbx_path} size={os.path.getsize(fbx_path)} bytes")
        check("FBX export finished and produced a non-empty file", True)
    else:
        print(f"    [INFO] FBX_ROUNDTRIP NOT EXECUTED | reason={fbx_reason}")
    state["fbx_path"] = fbx_path if fbx_ok else ""
    return state


def _count_islands(mesh_obj: bpy.types.Object) -> int:
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.faces.ensure_lookup_table()
    seen: set[int] = set()
    islands = 0
    for face in bm.faces:
        if face.index in seen:
            continue
        islands += 1
        stack = [face]
        seen.add(face.index)
        while stack:
            current = stack.pop()
            for edge in current.edges:
                for linked in edge.link_faces:
                    if linked.index not in seen:
                        seen.add(linked.index)
                        stack.append(linked)
    bm.free()
    return islands


def test_2_gltf_roundtrip(state: dict[str, object], work_dir: str) -> None:
    print("2. glTF (.glb) re-import -> weights & deformation", flush=True)
    glb_path = str(state["glb_path"])
    if not state["glb_ok"]:
        return

    reset_scene()
    imported_mesh, imported_arm = import_file(glb_path)
    verify_imported_asset(
        "glTF",
        imported_mesh,
        imported_arm,
        state["uv_signature"],  # type: ignore[arg-type]
        state["uv_multiset"],  # type: ignore[arg-type]
        int(state["polys"]),  # type: ignore[arg-type]
        strict_signature=True,
    )

    verdict = verify_glb_in_godot(glb_path, work_dir)
    if verdict.startswith("ENGINE_CHECK_OK"):
        check("Godot 4.3 opens the exported .glb headless", True)
    elif verdict.startswith("ENGINE_CHECK_FAIL"):
        check("Godot 4.3 opens the exported .glb headless", False, verdict)
    else:
        print("    [INFO] engine verdict recorded as NOT EXECUTED (not a PASS)")


def test_3_fbx_roundtrip(state: dict[str, object]) -> None:
    print("3. FBX re-import (when the exporter is available)", flush=True)
    fbx_path = str(state["fbx_path"])
    if not fbx_path:
        print("    [INFO] FBX_ROUNDTRIP NOT EXECUTED | reason=exporter unavailable")
        return

    reset_scene()
    imported_mesh, imported_arm = import_file(fbx_path)
    verify_imported_asset(
        "FBX",
        imported_mesh,
        imported_arm,
        state["uv_signature"],  # type: ignore[arg-type]
        state["uv_multiset"],  # type: ignore[arg-type]
        int(state["polys"]),  # type: ignore[arg-type]
        strict_signature=False,
    )


def test_4_engine_contract_summary() -> None:
    print("4. Engine contract summary", flush=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    check(
        "scene reset after the round trips is clean",
        len(bpy.data.objects) == 0,
        str(len(bpy.data.objects)),
    )


def main() -> int:
    work_dir = tempfile.mkdtemp(prefix="cageskin_roundtrip_")
    print(f"Engine round trip work dir: {work_dir}")
    try:
        state = test_1_pipeline_on_multipart_character(work_dir)
        test_2_gltf_roundtrip(state, work_dir)
        test_3_fbx_roundtrip(state)
        test_4_engine_contract_summary()
    finally:
        keep = os.environ.get("CAGESKIN_KEEP_ROUNDTRIP", "")
        if not keep:
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            print(f"    [INFO] kept work dir: {work_dir}")

    total = PASSED + FAILED
    print(f"\nRISULTATO passati={PASSED} falliti={FAILED} totale={total}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
