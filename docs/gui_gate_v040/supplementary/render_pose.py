# -*- coding: utf-8 -*-
"""Supplementary class-(a) visual check: EEVEE render of the posed CageSkin mesh."""
import bpy, os, sys, math
import numpy as np
from mathutils import Vector, Matrix

ROOT = r"c:\Users\checc\Desktop\BLENDER ADDONS\CageSkin"
DL = r"c:\Users\checc\Desktop\BLENDER ADDONS\FlexForge\_esperimenti\demo_hq\dl"
OUT = os.path.join(os.environ["TEMP"], "opencode", "cageskin_vista")
sys.path.insert(0, ROOT)
import cageskin
cageskin.register()

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(DL, "Xbot.glb"))
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
meshes = [o for o in bpy.data.objects
          if o.type == "MESH" and (o.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers))]
for o in list(bpy.data.objects):
    if o not in meshes and o is not arm and o.type == "MESH":
        bpy.data.objects.remove(o, do_unlink=True)
for o in meshes:
    mw = o.matrix_world.copy(); o.parent = None; o.matrix_world = mw
    for m in list(o.modifiers):
        if m.type == "ARMATURE":
            o.modifiers.remove(m)
    o.vertex_groups.clear()
bpy.context.view_layer.update()
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.join()
mesh = bpy.context.view_layer.objects.active
props = bpy.context.scene.cageskin
props.target_mesh = mesh
props.target_armature = arm

for op in ("audit_mesh", "clean_mesh", "proxy_skin", "weight_qa", "pose_spike_qa"):
    print("OP", op, getattr(bpy.ops.cageskin, op)())
print("STATUS", props.last_status)
print("POSE_SUMMARY", props.last_pose_qa_summary.replace("\n", " | "))

angle = 45.0
for name in ("mixamorig:LeftArm", "mixamorig:RightArm"):
    pb = arm.pose.bones.get(name)
    if pb is not None:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, math.radians(angle))
pb = arm.pose.bones.get("mixamorig:Spine")
if pb is not None:
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (0.0, math.radians(angle * 0.2), 0.0)
bpy.context.view_layer.update()

# hide the armature so the bone octahedra do not cover the mesh (this rig's bones are 13x the mesh)
arm.hide_render = True
arm.hide_viewport = True

dg = bpy.context.evaluated_depsgraph_get()
ev = mesh.evaluated_get(dg)
me = ev.to_mesh()
n = len(me.vertices)
buf = np.empty(n * 3)
me.vertices.foreach_get("co", buf)
co = buf.reshape(-1, 3)
m = np.array(ev.matrix_world)
world = co @ m[:3, :3].T + m[:3, 3]
ev.to_mesh_clear()
lo, hi = world.min(0), world.max(0)
center = Vector(((lo + hi) / 2.0).tolist())
extent = float(max((hi - lo)[0], (hi - lo)[2], (hi - lo)[1]))
print("POSED_BBOX lo=%s hi=%s extent=%.3f" % (tuple(round(v, 3) for v in lo), tuple(round(v, 3) for v in hi), extent))

scene = bpy.context.scene
try:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
except Exception:
    scene.render.engine = "BLENDER_EEVEE"
print("ENGINE", scene.render.engine)

world_data = bpy.data.worlds.new("W")
scene.world = world_data
world_data.use_nodes = True
world_data.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.05, 0.06, 1.0)
world_data.node_tree.nodes["Background"].inputs[1].default_value = 0.6

sun_data = bpy.data.lights.new("Sun", "SUN")
sun_data.energy = 3.5
sun = bpy.data.objects.new("Sun", sun_data)
scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(55), math.radians(10), math.radians(35))

fill_data = bpy.data.lights.new("Fill", "AREA")
fill_data.energy = 400.0
fill_data.size = 4.0
fill = bpy.data.objects.new("Fill", fill_data)
scene.collection.objects.link(fill)
fill.location = center + Vector((-3.0, -4.0, 2.0))
fill.rotation_euler = (math.radians(65), 0.0, math.radians(-35))

cam_data = bpy.data.cameras.new("Cam")
cam_data.type = "ORTHO"
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam


def place(scale_factor: float, target: Vector, azimuth_deg: float = 30.0, elev_deg: float = 8.0) -> None:
    cam_data.ortho_scale = extent * scale_factor
    dist = extent * 3.0
    az = math.radians(azimuth_deg)
    el = math.radians(elev_deg)
    offset = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * dist
    cam.location = target + offset
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


scene.render.resolution_x = 1200
scene.render.resolution_y = 1400
scene.render.film_transparent = False
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "Standard"

place(1.25, center)
scene.render.filepath = os.path.join(OUT, "render_pose_full.png")
bpy.ops.render.render(write_still=True)
print("RENDER full", scene.render.filepath)

# close-up of the right shoulder / armpit area (where spikes would show)
shoulder = None
for pb in arm.pose.bones:
    if pb.name.endswith("RightArm"):
        shoulder = pb
        break
if shoulder is not None:
    target = arm.matrix_world @ ((shoulder.head + shoulder.tail) * 0.5)
    place(0.35, target, azimuth_deg=25.0, elev_deg=12.0)
    scene.render.filepath = os.path.join(OUT, "render_pose_shoulder.png")
    bpy.ops.render.render(write_still=True)
    print("RENDER shoulder", scene.render.filepath, "target", tuple(round(v, 3) for v in target))
print("VISTA_DONE")
