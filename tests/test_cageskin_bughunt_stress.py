"""Deep bug-hunt, real-world stress tests, benchmarks, and EEVEE visual check for CageSkin.

Run with:
    blender --background --factory-startup --python tests/test_cageskin_bughunt_stress.py
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time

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
from cageskin.cageskin_weight_qa import inspect_weights  # noqa: E402


PASSED = 0
FAILED = 0
BUGS_FOUND: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  [PASS] {name}")
    else:
        FAILED += 1
        msg = f"{name} :: {detail}"
        BUGS_FOUND.append(msg)
        print(f"  [FAIL] {msg}")


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_rig(name: str = "Rig", include_ctrl_bones: bool = True) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(f"{name}_Data")
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    specs = [
        ("DEF_Hips", (0.0, 0.0, 0.8), (0.0, 0.0, 1.0), None, True),
        ("DEF_Spine", (0.0, 0.0, 1.0), (0.0, 0.0, 1.4), "DEF_Hips", True),
        ("DEF_Head", (0.0, 0.0, 1.4), (0.0, 0.0, 1.7), "DEF_Spine", True),
        ("DEF_UpperArm.L", (0.14, 0.0, 1.35), (0.38, 0.0, 1.35), "DEF_Spine", True),
        ("DEF_Forearm.L", (0.38, 0.0, 1.35), (0.62, 0.0, 1.35), "DEF_UpperArm.L", True),
        ("DEF_UpperArm.R", (-0.14, 0.0, 1.35), (-0.38, 0.0, 1.35), "DEF_Spine", True),
        ("DEF_Forearm.R", (-0.38, 0.0, 1.35), (-0.62, 0.0, 1.35), "DEF_UpperArm.R", True),
        ("DEF_Thigh.L", (0.12, 0.0, 0.8), (0.12, 0.0, 0.42), "DEF_Hips", True),
        ("DEF_Shin.L", (0.12, 0.0, 0.42), (0.12, 0.0, 0.05), "DEF_Thigh.L", True),
        ("DEF_Thigh.R", (-0.12, 0.0, 0.8), (-0.12, 0.0, 0.42), "DEF_Hips", True),
        ("DEF_Shin.R", (-0.12, 0.0, 0.42), (-0.12, 0.0, 0.05), "DEF_Thigh.R", True),
    ]
    if include_ctrl_bones:
        specs.append(("CTRL_Root", (0.0, 0.0, 0.0), (0.0, 0.3, 0.0), None, False))
        specs.append(("IK_Hand.L", (0.65, 0.0, 1.35), (0.75, 0.0, 1.35), "CTRL_Root", False))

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


def make_humanoid_soup(name: str = "AI_Char", cuts: int = 3, add_eyes: bool = False) -> bpy.types.Object:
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
        for v in ret["verts"]:
            v.co.x = v.co.x * dims[0] + center[0]
            v.co.y = v.co.y * dims[1] + center[1]
            v.co.z = v.co.z * dims[2] + center[2]

    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=cuts, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))

    # Non-manifold fin + internal wall
    bm.edges.ensure_lookup_table()
    e0 = bm.edges[0]
    ev = bm.verts.new(Vector((0.0, 0.0, 1.1)))
    bm.faces.new((e0.verts[0], e0.verts[1], ev))

    if add_eyes:
        # Two small detached spheres (eyes) with ~32 tris each
        for sx in (-0.05, 0.05):
            ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.025)
            for v in ret["verts"]:
                v.co += Vector((sx, -0.11, 1.62))

    uv1 = bm.loops.layers.uv.new("UVMap_Primary")
    uv2 = bm.loops.layers.uv.new("UVMap_Lightmap")
    for f in bm.faces:
        for lp in f.loops:
            lp[uv1].uv = (lp.vert.co.x * 0.5 + 0.5, lp.vert.co.z * 0.5)
            lp[uv2].uv = (lp.vert.co.y * 0.5 + 0.5, lp.vert.co.z * 0.25)

    bm.to_mesh(mesh)
    bm.free()

    # Checker material for visual verification
    mat = bpy.data.materials.new("AI_Checker_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexChecker")
    tex.inputs["Scale"].default_value = 18.0
    tex.inputs["Color1"].default_value = (0.15, 0.45, 0.85, 1.0)
    tex.inputs["Color2"].default_value = (0.92, 0.92, 0.92, 1.0)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(mat)
    mesh.update()
    return obj


def test_case_a_unapplied_transforms_and_nonuniform_scale() -> None:
    print("Case A: Unapplied Non-Uniform Scale + Offset + Rotation")
    reset_scene()
    arm = make_rig()
    mesh_obj = make_humanoid_soup(cuts=2)
    # Apply matching world transform to both mesh and rig (offset + rotated + scaled)
    offset = Vector((3.5, -2.0, 0.5))
    rot = Euler((0.0, 0.0, math.radians(35.0)), "XYZ")
    scale = Vector((1.5, 1.2, 1.8))
    for o in (arm, mesh_obj):
        o.location = offset
        o.rotation_euler = rot
        o.scale = scale
    bpy.context.view_layer.update()

    uvs_before = [(round(d.uv.x, 6), round(d.uv.y, 6)) for d in mesh_obj.data.uv_layers["UVMap_Primary"].data]
    res = proxy_skin_mesh(bpy.context, mesh_obj, arm, voxel_resolution=48, max_influences=4)
    uvs_after = [(round(d.uv.x, 6), round(d.uv.y, 6)) for d in mesh_obj.data.uv_layers["UVMap_Primary"].data]

    check("Case A: 0 orphans under offset/rot/scale", res.qa.orphans_after == 0, str(res.qa))
    check("Case A: UVs exact preserved", uvs_before == uvs_after)
    check("Case A: world location preserved", (mesh_obj.matrix_world.translation - offset).length < 1e-4, str(mesh_obj.matrix_world.translation))


def test_case_b_non_deform_groups_and_shape_keys() -> None:
    print("Case B: Preserve Non-Deform Vertex Groups, Multi-UV, Shape Keys, Existing Modifiers")
    reset_scene()
    arm = make_rig(include_ctrl_bones=True)
    mesh_obj = make_humanoid_soup(cuts=2)

    # Add a custom non-deform vertex group (e.g., Cloth_Pin)
    pin_vg = mesh_obj.vertex_groups.new(name="Cloth_Pin")
    pin_verts = list(range(min(25, len(mesh_obj.data.vertices))))
    pin_vg.add(pin_verts, 0.75, "REPLACE")

    # Add Shape Keys (Basis + Smile)
    mesh_obj.shape_key_add(name="Basis", from_mix=False)
    sk = mesh_obj.shape_key_add(name="Smile", from_mix=False)
    sk.data[0].co.z += 0.02

    # Add existing Subdivision modifier
    sub = mesh_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    sub.levels = 1

    res = proxy_skin_mesh(bpy.context, mesh_obj, arm, voxel_resolution=44, max_influences=4)
    check("Case B: 0 orphans", res.qa.orphans_after == 0, str(res.qa))
    check("Case B: both UV layers preserved", len(mesh_obj.data.uv_layers) == 2)
    check("Case B: Shape Keys preserved", mesh_obj.data.shape_keys is not None and len(mesh_obj.data.shape_keys.key_blocks) == 2)
    check("Case B: Cloth_Pin group preserved", mesh_obj.vertex_groups.get("Cloth_Pin") is not None)
    if mesh_obj.vertex_groups.get("Cloth_Pin") is not None:
        w0 = mesh_obj.vertex_groups["Cloth_Pin"].weight(0)
        check("Case B: Cloth_Pin weight intact (0.75)", abs(w0 - 0.75) < 1e-5, f"got {w0}")
    check("Case B: CTRL_Root not given weights", mesh_obj.vertex_groups.get("CTRL_Root") is None)
    check("Case B: existing Subsurf modifier kept", mesh_obj.modifiers.get("Subsurf") is not None)


def test_case_c_pose_mode_and_edit_mode_invocation() -> None:
    print("Case C: Invoking Operators from Edit Mode / Pose Mode")
    reset_scene()
    arm = make_rig()
    mesh_obj = make_humanoid_soup(cuts=2)

    # Enter Edit Mode on mesh, then call prep_and_skin
    bpy.context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    bpy.context.scene.cageskin.target_mesh = mesh_obj
    bpy.context.scene.cageskin.target_armature = arm
    bpy.context.scene.cageskin.voxel_resolution = 40

    try:
        ret = bpy.ops.cageskin.prep_and_skin()
        check("Case C: prep_and_skin succeeds from Edit Mode", ret == {"FINISHED"}, str(ret))
    except Exception as exc:
        check("Case C: prep_and_skin succeeds from Edit Mode", False, repr(exc))

    # Enter Pose Mode on armature, then call proxy_skin
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    try:
        ret2 = bpy.ops.cageskin.proxy_skin()
        check("Case C: proxy_skin succeeds from Pose Mode", ret2 == {"FINISHED"}, str(ret2))
    except Exception as exc:
        check("Case C: proxy_skin succeeds from Pose Mode", False, repr(exc))


def test_case_d_detached_eyes_dust_safety() -> None:
    print("Case D: Detached Eyes (20-face spheres) vs Dust Threshold")
    reset_scene()
    arm = make_rig()
    mesh_obj = make_humanoid_soup(cuts=3, add_eyes=True)
    # Check if default clean_ai_mesh deletes 20-face detached eyes!
    faces_before = len(mesh_obj.data.polygons)
    res = clean_ai_mesh(mesh_obj, remove_dust=True)
    faces_after = len(mesh_obj.data.polygons)
    print(f"    [INFO] Detached eyes test: faces {faces_before} -> {faces_after}, removed_dust_islands={res.removed_dust_islands}")
    # Note: 20-face icosphere eyes have >0 volume; let's see if default dust_min_faces=32 eats them!
    check("Case D: eyes not deleted as dust (or flagged)", res.removed_dust_islands == 0, f"deleted {res.removed_dust_islands} islands ({res.removed_dust_faces} faces)!")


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


def test_case_e_benchmarks_and_visual_render() -> None:
    print("Case E: Density Benchmarks & EEVEE Visual Render")
    for label, cuts in [("~3k tris", 3), ("~14k tris", 7), ("~55k tris", 15)]:
        reset_scene()
        arm = make_rig()
        mesh_obj = make_humanoid_soup(cuts=cuts)
        n_faces = len(mesh_obj.data.polygons)

        t0 = time.perf_counter()
        _rep = audit_mesh(mesh_obj, arm)
        t_audit = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        res = proxy_skin_mesh(bpy.context, mesh_obj, arm, voxel_resolution=56, max_influences=4)
        t_skin = (time.perf_counter() - t1) * 1000.0

        print(f"    [BENCH] {label} ({n_faces:,} tris): audit={t_audit:.1f}ms | proxy_skin={t_skin:.1f}ms | method={res.skin_method} | orphans={res.qa.orphans_after}")
        check(f"Bench {label}: 0 orphans & <=4 weights", res.qa.orphans_after == 0 and res.qa.max_influences_after <= 4)

    # Render EEVEE visual proof of posed character
    reset_scene()
    arm = make_rig()
    mesh_obj = make_humanoid_soup(cuts=4)
    proxy_skin_mesh(bpy.context, mesh_obj, arm, voxel_resolution=56, max_influences=4)

    # Action pose: raise left arm, bend elbow, kick right leg, twist spine
    poses = {
        "DEF_Spine": (math.radians(10), 0.0, math.radians(15)),
        "DEF_UpperArm.L": (0.0, math.radians(-35), math.radians(30)),
        "DEF_Forearm.L": (0.0, 0.0, math.radians(55)),
        "DEF_UpperArm.R": (0.0, math.radians(25), math.radians(-20)),
        "DEF_Thigh.R": (math.radians(-40), 0.0, 0.0),
        "DEF_Shin.R": (math.radians(45), 0.0, 0.0),
    }
    for bname, rot in poses.items():
        pb = arm.pose.bones[bname]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = Euler(rot, "XYZ")
    bpy.context.view_layer.update()

    # Setup camera + light + EEVEE render
    scene = bpy.context.scene
    engine = eevee_engine_id()
    if not engine or not gpu_render_available():
        print(f"SKIP: EEVEE render not available on this host (engine={engine or 'none'})")
        return
    scene.render.engine = engine
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.render.film_transparent = False
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.color = (0.08, 0.09, 0.11)

    cam_data = bpy.data.cameras.new("Cam")
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.4, -3.2, 1.05))
    direction = Vector((0.0, 0.0, 0.95)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    light_data = bpy.data.lights.new("KeyLight", type="SUN")
    light_data.energy = 3.0
    light_obj = bpy.data.objects.new("KeyLight", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.rotation_euler = Euler((math.radians(50), math.radians(15), math.radians(-25)), "XYZ")

    out_png = os.environ.get("CAGESKIN_RENDER_PNG", os.path.join(REPO_ROOT, "docs", "cageskin_pose_check.png"))
    scene.render.filepath = out_png
    bpy.ops.render.render(write_still=True)
    check("EEVEE visual pose render saved", os.path.exists(out_png) and os.path.getsize(out_png) > 5000, out_png)


def main() -> int:
    cageskin.register()
    test_case_a_unapplied_transforms_and_nonuniform_scale()
    test_case_b_non_deform_groups_and_shape_keys()
    test_case_c_pose_mode_and_edit_mode_invocation()
    test_case_d_detached_eyes_dust_safety()
    test_case_e_benchmarks_and_visual_render()

    total = PASSED + FAILED
    print(f"\nBUGHUNT_RISULTATO passati={PASSED} falliti={FAILED} totale={total}")
    if BUGS_FOUND:
        print("BUGS_FOUND:")
        for b in BUGS_FOUND:
            print(f"  - {b}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
