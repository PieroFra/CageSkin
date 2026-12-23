# -*- coding: utf-8 -*-
"""CageSkin 0.4.0 - real GUI gate driver (evidence class b).

One shot, one Blender GUI process. Every fact the gate needs is printed with
`print` on stdout (the GATE_STDOUT redirect is the only source of truth).

Run:
    blender --factory-startup --no-window-focus --python gate_driver.py
"""

from __future__ import annotations

import importlib
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

import bpy
import addon_utils
import mathutils
import numpy as np

BASE = Path(os.environ["GATE_BASE"])
EVID = Path(os.environ["GATE_EVIDENCE"])
SHOTS = Path(os.environ["GATE_SHOTS"])
ZIP = Path(os.environ["GATE_ZIP"])
ASSET = Path(os.environ["GATE_ASSET"])
ROOT = Path(os.environ["GATE_ROOT"])
CAPTURE = EVID / "gate_python_capture.txt"

for _p in (EVID, SHOTS):
    _p.mkdir(parents=True, exist_ok=True)

LOG: list[str] = []
HEADLESS = bool(bpy.app.background)


class _Tee:
    """Mirror stdout/stderr into a capture file so the driver can scan itself."""

    def __init__(self, stream, path: Path) -> None:
        self.stream = stream
        self.path = path

    def write(self, text: str) -> int:
        try:
            self.stream.write(text)
        except Exception:
            pass
        try:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(text)
        except Exception:
            pass
        return len(text)

    def flush(self) -> None:
        try:
            self.stream.flush()
        except Exception:
            pass


CAPTURE.write_text("", encoding="utf-8")
sys.stdout = _Tee(sys.stdout, CAPTURE)
sys.stderr = _Tee(sys.stderr, CAPTURE)


def say(line: str) -> None:
    LOG.append(line)
    print(line, flush=True)


RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    say(f"CHECK {'OK  ' if ok else 'FAIL'} {name} :: {detail}")
    return bool(ok)


STATE: dict[str, object] = {
    "MOD": "",
    "METHOD": "",
    "MESH": "",
    "ARM": "",
    "UV_BEFORE": None,
    "PROPS": None,
    "CYCLE_TRACEBACKS": 0,
    "INTERNAL_ERRORS": 0,
}


# --------------------------------------------------------------------------- #
# module / context helpers
# --------------------------------------------------------------------------- #
def cm() -> str:
    return str(STATE["MOD"])


def cmod(suffix: str):
    return importlib.import_module(f"{cm()}.{suffix}")


def props():
    return bpy.context.scene.cageskin


def mesh_obj():
    return bpy.data.objects.get(str(STATE["MESH"]))


def arm_obj():
    return bpy.data.objects.get(str(STATE["ARM"]))


def find_area():
    if HEADLESS:
        return None, None
    win = bpy.context.window_manager.windows[0]
    for area in win.screen.areas:
        if area.type == "VIEW_3D":
            return win, area
    return win, None


def regions(area):
    ui = None
    win_reg = None
    for reg in area.regions:
        if reg.type == "UI":
            ui = reg
        elif reg.type == "WINDOW":
            win_reg = reg
    return ui, win_reg


def ctx_override():
    win, area = find_area()
    if area is None:
        return {}
    ui, win_reg = regions(area)
    return dict(window=win, screen=win.screen, area=area, region=win_reg or area.regions[0])


def redraw(n: int = 2) -> None:
    try:
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=n)
    except Exception:
        pass


def activate_panel() -> bool:
    win, area = find_area()
    if area is None:
        return False
    space = area.spaces.active
    try:
        space.show_region_ui = True
    except Exception:
        pass
    redraw(2)
    ui, _win = regions(area)
    if ui is None:
        return False
    for _ in range(3):
        try:
            ui.active_panel_category = "CageSkin"
        except Exception:
            pass
        redraw(2)
        try:
            if ui.active_panel_category == "CageSkin":
                return True
        except Exception:
            pass
        time.sleep(0.15)
    return False


# --------------------------------------------------------------------------- #
# mesh measurements
# --------------------------------------------------------------------------- #
def deform_vg_indices(obj) -> set[int]:
    arm = arm_obj()
    if arm is None:
        return {vg.index for vg in obj.vertex_groups}
    names = {b.name for b in arm.data.bones if b.use_deform}
    return {vg.index for vg in obj.vertex_groups if vg.name in names}


def weight_stats() -> tuple[int, int]:
    obj = mesh_obj()
    if obj is None:
        return (-1, -1)
    idx = deform_vg_indices(obj)
    orphans = 0
    maxw = 0
    for vert in obj.data.vertices:
        count = sum(1 for g in vert.groups if g.group in idx and g.weight > 1e-6)
        if count == 0:
            orphans += 1
        if count > maxw:
            maxw = count
    return orphans, maxw


def uv_snapshot():
    obj = mesh_obj()
    if obj is None:
        return None
    me = obj.data
    loops = me.loops
    out: dict[str, dict[tuple[int, int], tuple[float, float]]] = {}
    for layer in me.uv_layers:
        data = layer.data
        out[layer.name] = {
            (poly.index, loops[li].vertex_index): (round(data[li].uv.x, 6), round(data[li].uv.y, 6))
            for poly in me.polygons
            for li in poly.loop_indices
        }
    return out


def uv_delta(before, after) -> float:
    if before is None or after is None:
        return -1.0
    if len(before) != len(after):
        return math.inf
    worst = 0.0
    for name, la in before.items():
        lb = after.get(name)
        if lb is None or len(la) != len(lb):
            return math.inf
        for key, (x, y) in la.items():
            other = lb.get(key)
            if other is None:
                return math.inf
            worst = max(worst, abs(x - other[0]), abs(y - other[1]))
    return worst


def heatmap_present() -> bool:
    obj = mesh_obj()
    if obj is None:
        return False
    return "__CageSkin_Heatmap" in [a.name for a in obj.data.color_attributes]


# --------------------------------------------------------------------------- #
# operator runner
# --------------------------------------------------------------------------- #
def run_op(label: str, idname: str, track_uv: bool = True, **kwargs) -> tuple[object, str]:
    t0 = time.perf_counter()
    before = uv_snapshot() if track_uv else None
    result = None
    error = ""
    ctx = ctx_override()
    try:
        with bpy.context.temp_override(**ctx):
            result = getattr(bpy.ops.cageskin, idname)(**kwargs)
    except Exception as exc:  # noqa: BLE001 - the gate must record, not crash
        error = f"{type(exc).__name__}: {exc}"
        STATE["INTERNAL_ERRORS"] = int(STATE["INTERNAL_ERRORS"]) + 1
        print(traceback.format_exc(), flush=True)
    dt = time.perf_counter() - t0
    after = uv_snapshot() if track_uv else None
    delta = uv_delta(before, after) if track_uv else None
    orphans, maxw = weight_stats()
    status = getattr(props(), "last_status", "")
    say(
        f"OP {label} id=cageskin.{idname} result={result} dt={dt:.2f}s "
        f"error={error or 'none'}"
    )
    say(f"   last_status={status!r}")
    say(
        f"   orphans={orphans} max_influences={maxw} "
        f"uv_delta={('n/a' if delta is None else ('%.6f' % delta if delta not in (math.inf,) else 'inf'))}"
    )
    return result, error


def op_finished(result) -> bool:
    return result == {"FINISHED"}


# --------------------------------------------------------------------------- #
# fake layout: catches draw-time exceptions without touching the real UI
# --------------------------------------------------------------------------- #
class FakeLayout:
    def __init__(self, sink: list, name: str = "root") -> None:
        self.sink = sink
        self.name = name
        self.scale_y = 1.0
        self.use_property_split = False
        self.use_property_decorate = False

    def box(self):
        return FakeLayout(self.sink, self.name + ".box")

    def row(self, align: bool = False):
        return FakeLayout(self.sink, self.name + ".row")

    def column(self, align: bool = False):
        return FakeLayout(self.sink, self.name + ".col")

    def label(self, text: str = "", icon: str = "NONE") -> None:
        if text:
            self.sink.append(("label", text))

    def prop(self, data, prop_name: str, text=None, **kwargs) -> None:
        self.sink.append(("prop", text if text is not None else prop_name))

    def operator(self, opname: str, text=None, icon: str = "NONE", **kwargs):
        self.sink.append(("op", text or opname))
        return type("OpProps", (), {})()

    def separator(self, *args, **kwargs) -> None:
        pass


class FakePanel:
    def __init__(self, layout) -> None:
        self.layout = layout


def panel_draw_probe() -> tuple[bool, int, str]:
    ui = cmod("cageskin_ui")
    panel_cls = getattr(bpy.types, "CAGESKIN_PT_main", None) or ui.CAGESKIN_PT_main
    sink: list = []
    err = ""
    try:
        panel_cls.draw(FakePanel(FakeLayout(sink)), bpy.context)
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        print(traceback.format_exc(), flush=True)
    return (not err), len(sink), err


# --------------------------------------------------------------------------- #
# screenshots
# --------------------------------------------------------------------------- #
_SHOT_CACHE: dict[str, tuple[int, int, float]] = {}


def image_std(path: Path) -> tuple[int, int, float]:
    key = path.name
    if key in _SHOT_CACHE:
        return _SHOT_CACHE[key]
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        px = buf.reshape(h, w, 4)[:, :, :3]
        std = float(np.std(px * 255.0))
    finally:
        bpy.data.images.remove(img)
    _SHOT_CACHE[key] = (w, h, std)
    return w, h, std


def frame_on_evaluated() -> tuple[float, float] | None:
    """Re-frame the 3D view on the evaluated (deformed) mesh in world space."""
    obj = mesh_obj()
    win, area = find_area()
    if obj is None or area is None:
        return None
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        n = len(me.vertices)
        buf = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", buf)
    finally:
        ev.to_mesh_clear()
    co = buf.reshape(-1, 3)
    m = np.array(obj.matrix_world, dtype=np.float64)
    world = co @ m[:3, :3].T + m[:3, 3]
    lo, hi = world.min(axis=0), world.max(axis=0)
    center = (lo + hi) / 2.0
    diag = float(np.linalg.norm(hi - lo))
    r3d = area.spaces.active.region_3d
    r3d.view_perspective = "ORTHO"
    r3d.view_location = tuple(float(v) for v in center)
    r3d.view_distance = diag * 1.45
    say(
        f"VIEW_REFIT diag={diag:.3f} center={tuple(round(float(v), 3) for v in center)} "
        f"dist={r3d.view_distance:.3f} scale={tuple(round(v, 5) for v in obj.matrix_world.to_scale())}"
    )
    return diag, float(r3d.view_distance)


def shot_area(name: str, hide_sidebar: bool = False) -> Path | None:
    win, area = find_area()
    if area is None:
        say(f"SHOT_FAIL name={name} reason=no_view3d_area")
        return None
    space = area.spaces.active
    frame_on_evaluated()
    redraw(2)
    original = space.show_region_ui
    if hide_sidebar:
        space.show_region_ui = False
    redraw(2)
    ui, win_reg = regions(area)
    path = SHOTS / f"{name}.png"
    if path.exists():
        path.unlink()
    ctx = dict(window=win, screen=win.screen, area=area)
    if win_reg is not None:
        ctx["region"] = win_reg
    ok = False
    try:
        with bpy.context.temp_override(**ctx):
            bpy.ops.screen.screenshot_area(filepath=str(path))
        ok = path.exists()
    except Exception as exc:  # noqa: BLE001
        say(f"SHOT_ERROR name={name} {type(exc).__name__}: {exc}")
    if not ok:
        try:
            with bpy.context.temp_override(window=win, screen=win.screen):
                bpy.ops.screen.screenshot(filepath=str(path))
            ok = path.exists()
            say(f"SHOT_FALLBACK name={name} used=screen.screenshot")
        except Exception as exc:  # noqa: BLE001
            say(f"SHOT_FAIL name={name} {type(exc).__name__}: {exc}")
    if hide_sidebar:
        space.show_region_ui = original
        redraw(2)
    if not ok:
        return None
    w, h, std = image_std(path)
    ui_w = int(ui.width) if ui is not None else 0
    say(
        f"SHOT name={name} file={path.name} size={w}x{h} std={std:.2f} "
        f"sidebar_w={ui_w} area={int(area.width)}x{int(area.height)}"
    )
    return path


# --------------------------------------------------------------------------- #
# steps
# --------------------------------------------------------------------------- #
def step_install() -> None:
    say(f"BLENDER_VERSION={bpy.app.version_string} OSL={bpy.app.version_cycle} BUILD_HASH={bpy.app.build_hash}")
    say(f"ZIP={ZIP} exists={ZIP.exists()}")
    say(f"ASSET={ASSET} exists={ASSET.exists()}")
    method = ""
    module = ""
    try:
        res = bpy.ops.extensions.package_install_files(
            filepath=str(ZIP), repo="user_default", enable_on_install=True
        )
        say(f"EXTENSION_INSTALL result={res}")
        if "bl_ext.user_default.cageskin" in bpy.context.preferences.addons:
            method = "extension_install_file"
            module = "bl_ext.user_default.cageskin"
    except Exception as exc:  # noqa: BLE001
        say(f"EXTENSION_INSTALL_ERROR {type(exc).__name__}: {exc}")

    if not module and "bl_ext.user_default.cageskin" in [
        mod.__name__ for mod in addon_utils.modules() if "cageskin" in mod.__name__
    ]:
        try:
            addon_utils.enable("bl_ext.user_default.cageskin", default_set=False, persistent=False)
            if "bl_ext.user_default.cageskin" in bpy.context.preferences.addons:
                method = "extension_install_file_enable_retry"
                module = "bl_ext.user_default.cageskin"
                say("EXTENSION_ENABLE_RETRY ok")
        except Exception as exc:  # noqa: BLE001
            say(f"EXTENSION_ENABLE_RETRY failed {type(exc).__name__}: {exc}")

    if not module:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import cageskin  # noqa: F401

        cageskin.register()
        module = "cageskin"
        method = "path_register"

    STATE["MOD"] = module
    STATE["METHOD"] = method
    say(f"ADDON_MODULE={module}")
    say(f"INSTALL_METHOD={method}")
    try:
        mod = importlib.import_module(module)
        info = dict(getattr(mod, "bl_info", {}) or {})
        manifest_ver = "n/a"
        manifest_min = "n/a"
        mod_file = getattr(mod, "__file__", None)
        if mod_file:
            man = Path(mod_file).parent / "blender_manifest.toml"
            if man.exists():
                text = man.read_text(encoding="utf-8")
                mv = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
                mm = re.search(r'^blender_version_min\s*=\s*"([^"]+)"', text, re.M)
                manifest_ver = mv.group(1) if mv else "n/a"
                manifest_min = mm.group(1) if mm else "n/a"
        say(
            f"ADDON_VERSION={info.get('version', manifest_ver)} "
            f"MANIFEST_VERSION={manifest_ver} BLENDER_MIN={info.get('blender', manifest_min)} "
            f"ADDON_FILE={mod_file}"
        )
    except Exception as exc:  # noqa: BLE001
        say(f"ADDON_INFO_ERROR {type(exc).__name__}: {exc}")

    enabled = module in bpy.context.preferences.addons and hasattr(bpy.types.Scene, "cageskin")
    check("addon_enabled", enabled, f"module={module} method={method} scene_prop={hasattr(bpy.types.Scene, 'cageskin')}")
    panel_cls = getattr(bpy.types, "CAGESKIN_PT_main", None)
    check(
        "panel_registered",
        panel_cls is not None and panel_cls.bl_category == "CageSkin",
        f"class={panel_cls} bl_category={getattr(panel_cls, 'bl_category', None)} space={getattr(panel_cls, 'bl_space_type', None)}",
    )

    queue.extend(
        [
            step_panel,
            step_scene,
            make_op_step("audit", "audit_mesh", False),
            make_op_step("clean", "clean_mesh", True),
            make_op_step("proxy_skin", "proxy_skin", True),
            make_op_step("weight_qa", "weight_qa", True),
            make_op_step("pose_qa", "pose_spike_qa", True),
            make_op_step("heatmap_on", "toggle_heatmap", False),
            make_op_step("heatmap_off", "toggle_heatmap", False),
            make_op_step("preset_hunyuan_rodin", "apply_preset", False, preset_id="HUNYUAN_RODIN"),
            make_op_step("preset_meshy_tripo", "apply_preset", False, preset_id="MESHY_TRIPO"),
            make_op_step("preset_high_density", "apply_preset", False, preset_id="HIGH_DENSITY_SCULPT"),
            step_verify_ops,
            step_edit_mode,
            step_pose_mode,
            step_lang_probe,
            step_shots_lang,
            step_shots_scrolled,
            step_pose_shot,
            step_cycle,
            step_finish,
        ]
    )


def step_panel() -> None:
    ok = activate_panel()
    win, area = find_area()
    ui, _ = regions(area) if area is not None else (None, None)
    category = getattr(ui, "active_panel_category", None) if ui is not None else None
    check("sidebar_panel_category", ok and category == "CageSkin", f"active_panel_category={category!r}")
    draw_ok, count, err = panel_draw_probe()
    check("panel_draw_no_error", draw_ok and count > 0, f"items={count} error={err or 'none'}")


def step_scene() -> None:
    # factory scene cleanup (no read_homefile: it would reset the enabled add-on)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    try:
        bpy.context.preferences.view.show_splash = False
    except Exception:
        pass

    t0 = time.perf_counter()
    bpy.ops.import_scene.gltf(filepath=str(ASSET))
    say(f"ASSET_IMPORTED file={ASSET.name} dt={time.perf_counter() - t0:.2f}s")

    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [
        o
        for o in bpy.data.objects
        if o.type == "MESH"
        and (o.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers))
    ]
    say(f"IMPORT arm={arm.name} bones={len(arm.data.bones)} deform={sum(1 for b in arm.data.bones if b.use_deform)} parts={[o.name for o in meshes]}")
    for obj in list(bpy.data.objects):
        if obj is not arm and obj not in meshes and obj.type == "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)
    for obj in meshes:
        mw = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = mw
        for mod in list(obj.modifiers):
            if mod.type == "ARMATURE":
                obj.modifiers.remove(mod)
        obj.vertex_groups.clear()
    if arm.animation_data:
        arm.animation_data_clear()
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    mesh = bpy.context.view_layer.objects.active
    mesh.name = "Xbot_GateMesh"
    mesh.data.name = "Xbot_GateMesh_Data"
    STATE["MESH"] = mesh.name
    STATE["ARM"] = arm.name

    p = props()
    p.target_mesh = mesh
    p.target_armature = arm
    p.ui_language = "AUTO"
    STATE["PROPS"] = p

    verts = len(mesh.data.vertices)
    polys = len(mesh.data.polygons)
    uvs = [layer.name for layer in mesh.data.uv_layers]
    say(f"SCENE mesh={mesh.name} verts={verts} polys={polys} uv_layers={uvs} vgroups={len(mesh.vertex_groups)}")
    check(
        "scene_real_asset",
        verts > 5000 and polys > 5000 and len(uvs) >= 1 and sum(1 for b in arm.data.bones if b.use_deform) > 10,
        f"verts={verts} polys={polys} uv={uvs} deform_bones={sum(1 for b in arm.data.bones if b.use_deform)}",
    )

    # maximise the 3D view for readable shots
    win, area = find_area()
    if area is not None:
        try:
            with bpy.context.temp_override(window=win, screen=win.screen, area=area):
                bpy.ops.screen.screen_full_area(use_hide_panels=False)
            say("VIEW_MAXIMIZED ok")
        except Exception as exc:  # noqa: BLE001
            say(f"VIEW_MAXIMIZED skip {type(exc).__name__}: {exc}")
    bone_bbox_diag()
    STATE["UV_BEFORE"] = uv_snapshot()
    say(f"UV_BASELINE keys={sum(len(v) for v in STATE['UV_BEFORE'].values())} layers={list(STATE['UV_BEFORE'])}")
    frame_view()
    activate_panel()
    redraw(2)


def world_bounds(obj) -> tuple[tuple[float, float, float], float]:
    mw = obj.matrix_world
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(mw, dtype=np.float64)
    world = co @ m[:3, :3].T + m[:3, 3]
    lo = world.min(axis=0)
    hi = world.max(axis=0)
    center = tuple(float(v) for v in ((lo + hi) / 2.0))
    size = float(np.linalg.norm(hi - lo))
    return center, size


def frame_view() -> None:
    win, area = find_area()
    obj = mesh_obj()
    arm = arm_obj()
    if area is None or obj is None:
        return
    center, size = world_bounds(obj)
    say(
        f"VIEW_BOUNDS center={tuple(round(v, 3) for v in center)} diag={size:.3f} "
        f"bound_box_diag={float((mathutils.Vector(obj.bound_box[6]) - mathutils.Vector(obj.bound_box[0])).length):.3f} "
        f"obj_scale={tuple(round(v, 5) for v in obj.scale)}"
    )
    space = area.spaces.active
    try:
        r3d = space.region_3d
        r3d.view_perspective = "ORTHO"
        r3d.view_rotation = mathutils.Euler((math.radians(78), 0.0, math.radians(22))).to_quaternion()
        r3d.view_location = center
        r3d.view_distance = size * 1.35
        space.shading.type = "SOLID"
        space.shading.light = "STUDIO"
        space.shading.color_type = "MATERIAL"
        space.overlay.show_relationship_lines = False
    except Exception as exc:  # noqa: BLE001
        say(f"FRAME_VIEW_ERROR {type(exc).__name__}: {exc}")

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    _, win_reg = regions(area)
    try:
        ctx = dict(window=win, screen=win.screen, area=area)
        if win_reg is not None:
            ctx["region"] = win_reg
        with bpy.context.temp_override(**ctx):
            bpy.ops.view3d.view_selected(use_all_regions=False)
        say("VIEW_SELECTED ok")
    except Exception as exc:  # noqa: BLE001
        say(f"VIEW_SELECTED failed {type(exc).__name__}: {exc}")
    r3d = space.region_3d
    say(
        f"VIEW_STATE perspective={r3d.view_perspective} dist={r3d.view_distance:.3f} "
        f"loc={tuple(round(v, 3) for v in r3d.view_location)}"
    )
    redraw(2)


def bone_bbox_diag() -> None:
    arm = arm_obj()
    obj = mesh_obj()
    if arm is None or obj is None:
        return
    mw = arm.matrix_world
    mids = [
        mw @ ((b.head_local + b.tail_local) * 0.5)
        for b in arm.data.bones
        if b.use_deform
    ]
    if not mids:
        return
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(obj.matrix_world, dtype=np.float64)
    world = co @ m[:3, :3].T + m[:3, 3]
    lo, hi = world.min(axis=0), world.max(axis=0)
    pad = max(float(np.linalg.norm(hi - lo)) * 0.05, 1e-3)
    inside = sum(
        1
        for mid in mids
        if lo[0] - pad <= mid.x <= hi[0] + pad
        and lo[1] - pad <= mid.y <= hi[1] + pad
        and lo[2] - pad <= mid.z <= hi[2] + pad
    )
    bx = np.array([[v.x, v.y, v.z] for v in mids])
    say(
        f"BONE_BBOX deform_bones={len(mids)} inside_mesh_bbox={inside} outside={len(mids) - inside} "
        f"mesh_bbox_min={tuple(round(float(v), 3) for v in lo)} mesh_bbox_max={tuple(round(float(v), 3) for v in hi)} "
        f"bone_bbox_min={tuple(round(float(v), 3) for v in bx.min(axis=0))} bone_bbox_max={tuple(round(float(v), 3) for v in bx.max(axis=0))} "
        f"arm_mw_scale={tuple(round(v, 5) for v in arm.matrix_world.to_scale())} "
        f"mesh_mw_scale={tuple(round(v, 5) for v in obj.matrix_world.to_scale())}"
    )


def make_op_step(label: str, idname: str, track_uv: bool, **kwargs):
    def _step() -> None:
        result, error = run_op(label, idname, track_uv=track_uv, **kwargs)
        STATE.setdefault("RESULTS", {})[label] = result
        if label == "audit":
            summary = getattr(props(), "last_audit_summary", "")
            say(f"AUDIT_SUMMARY={summary!r}")
            check(
                "audit_finished",
                op_finished(result) and bool(summary),
                f"result={result} error={error or 'none'} summary_len={len(summary)}",
            )
        elif label == "clean":
            st = getattr(props(), "last_status", "")
            check("clean_finished", op_finished(result) and bool(st), f"result={result} status={st!r}")
        elif label == "proxy_skin":
            orphans, maxw = weight_stats()
            obj = mesh_obj()
            mods = [m.type for m in obj.modifiers]
            check(
                "proxy_skin_finished",
                op_finished(result) and orphans == 0 and maxw <= 4 and "ARMATURE" in mods,
                f"result={result} orphans={orphans} max_influences={maxw} modifiers={mods}",
            )
        elif label == "weight_qa":
            orphans, maxw = weight_stats()
            check(
                "weight_qa_finished",
                op_finished(result) and orphans == 0 and maxw <= 4,
                f"result={result} orphans={orphans} max_influences={maxw}",
            )
        elif label == "pose_qa":
            summary = getattr(props(), "last_pose_qa_summary", "")
            m = re.search(r"(?:Spikes:\s*|spikes\s*)(\d+)\s*->\s*(\d+)", summary)
            after = int(m.group(2)) if m else -1
            say(f"POSE_QA_SUMMARY={summary!r}")
            check(
                "pose_qa_finished",
                op_finished(result) and after == 0,
                f"result={result} spikes_after={after} summary={summary!r}",
            )
        elif label == "heatmap_on":
            present = heatmap_present()
            check(
                "heatmap_on_finished",
                op_finished(result) and present,
                f"result={result} attribute_present={present}",
            )
        elif label == "heatmap_off":
            present = heatmap_present()
            check(
                "heatmap_off_finished",
                op_finished(result) and not present,
                f"result={result} attribute_present={present}",
            )
        elif label.startswith("preset_"):
            ui = cmod("cageskin_presets")
            pid = kwargs["preset_id"]
            expected = ui.get_source_preset(pid)
            p = props()
            def _matches(actual, want) -> bool:
                if isinstance(want, float) and isinstance(actual, float):
                    return math.isclose(actual, want, rel_tol=0.0, abs_tol=1e-6)
                return actual == want

            mismatched = {
                key: (getattr(p, key), value)
                for key, value in expected.items()
                if hasattr(p, key) and not _matches(getattr(p, key), value)
            }
            say(f"PRESET_STATE {pid} voxel={p.voxel_resolution} rigid={p.rigid_island_mode} high_density={p.high_density_mode} maxw={p.max_influences}")
            check(
                f"{label}_applied",
                op_finished(result) and not mismatched,
                f"result={result} mismatched={mismatched}",
            )

    _step.__name__ = f"step_{label}"
    return _step


def step_verify_ops() -> None:
    p = props()
    say(f"STATUS_FINAL last_status={p.last_status!r}")
    say(f"AUDIT_FINAL={p.last_audit_summary!r}")
    say(f"POSE_QA_FINAL={p.last_pose_qa_summary!r}")
    orphans, maxw = weight_stats()
    obj = mesh_obj()
    uv_after = uv_snapshot()
    say(f"MESH_FINAL verts={len(obj.data.vertices)} polys={len(obj.data.polygons)} orphans={orphans} max_influences={maxw}")
    say(f"UV_LAYERS_FINAL={[l.name for l in obj.data.uv_layers]} uv_keys={sum(len(v) for v in uv_after.values())}")
    if STATE["UV_BEFORE"] is not None:
        say(f"UV_DELTA_TOTAL={uv_delta(STATE['UV_BEFORE'], uv_after):.6f}")
    check("uv_preserved_total", uv_delta(STATE["UV_BEFORE"], uv_after) == 0.0, f"delta={uv_delta(STATE['UV_BEFORE'], uv_after)}")
    check("heatmap_attribute_clean", not heatmap_present(), f"attr={[a.name for a in obj.data.color_attributes]}")


def step_edit_mode() -> None:
    obj = mesh_obj()
    err = ""
    mode_before = ""
    mode_after = ""
    result = None
    try:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        ctx = ctx_override()
        with bpy.context.temp_override(**ctx):
            bpy.ops.object.mode_set(mode="EDIT")
            mode_before = bpy.context.mode
            result = bpy.ops.cageskin.audit_mesh()
            mode_after = bpy.context.mode
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        print(traceback.format_exc(), flush=True)
    say(f"EDIT_MODE op=cageskin.audit_mesh mode_before={mode_before} result={result} mode_after={mode_after} error={err or 'none'}")
    check(
        "edit_mode_operator",
        op_finished(result) and mode_before.startswith("EDIT") and not err,
        f"mode_before={mode_before} result={result} error={err or 'none'}",
    )
    try:
        ctx = ctx_override()
        with bpy.context.temp_override(**ctx):
            if bpy.context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
    except Exception as exc:  # noqa: BLE001
        say(f"EDIT_MODE_RESTORE_ERROR {type(exc).__name__}: {exc}")
    redraw(2)


def step_pose_mode() -> None:
    arm = arm_obj()
    err = ""
    mode_before = ""
    result = None
    try:
        bpy.ops.object.select_all(action="DESELECT")
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        ctx = ctx_override()
        with bpy.context.temp_override(**ctx):
            bpy.ops.object.mode_set(mode="POSE")
            mode_before = bpy.context.mode
            result = bpy.ops.cageskin.weight_qa()
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        print(traceback.format_exc(), flush=True)
    orphans, maxw = weight_stats()
    say(f"POSE_MODE op=cageskin.weight_qa mode_before={mode_before} result={result} orphans={orphans} max_influences={maxw} error={err or 'none'}")
    check(
        "pose_mode_operator",
        op_finished(result) and mode_before == "POSE" and not err,
        f"mode_before={mode_before} result={result} error={err or 'none'}",
    )
    try:
        ctx = ctx_override()
        with bpy.context.temp_override(**ctx):
            if bpy.context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
    except Exception as exc:  # noqa: BLE001
        say(f"POSE_MODE_RESTORE_ERROR {type(exc).__name__}: {exc}")
    redraw(2)


def step_lang_probe() -> None:
    ui = cmod("cageskin_ui")
    view = bpy.context.preferences.view
    view.use_translate_interface = True
    for pref_lang, short in (("it_IT", "it"), ("en_US", "en")):
        view.language = pref_lang
        redraw(2)
        try:
            report = ui.ui_probe_report(short)
        except Exception as exc:  # noqa: BLE001
            say(f"PROBE_ERROR lang={short} {type(exc).__name__}: {exc}")
            check(f"ui_probe_{short}", False, f"error={exc}")
            continue
        say(
            f"UI_PROBE lang={short} view_language={view.language} flagged={report['flagged']} "
            f"checked={report['checked']} widest_px={report['widest_px']} "
            f"flags={[f['key'] for f in report['flags']]}"
        )
        check(
            f"ui_probe_{short}",
            int(report["flagged"]) == 0,
            f"flagged={report['flagged']} checked={report['checked']} widest_px={report['widest_px']}",
        )
    activate_panel()


def step_shots_lang() -> None:
    view = bpy.context.preferences.view
    for pref_lang, short in (("en_US", "en"), ("it_IT", "it")):
        view.language = pref_lang
        activate_panel()
        redraw(3)
        path = shot_area(f"view3d_{short}")
        if path is None:
            check(f"shot_sidebar_{short}", False, "screenshot not produced")
            continue
        w, h, std = image_std(path)
        check(
            f"shot_sidebar_{short}",
            std > 8.0 and w > 400 and h > 200,
            f"file={path.name} size={w}x{h} std={std:.2f}",
        )
    view.language = "en_US"
    activate_panel()
    redraw(2)


def eval_coords(obj) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.vertices)
    buf = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", buf)
    ev.to_mesh_clear()
    return buf.reshape(n, 3)


def scroll_sidebar(direction: str, steps: int = 6) -> int:
    win, area = find_area()
    if area is None:
        return 0
    ui, _win = regions(area)
    if ui is None:
        return 0
    done = 0
    op = bpy.ops.view2d.scroll_down if direction == "down" else bpy.ops.view2d.scroll_up
    for _ in range(steps):
        try:
            with bpy.context.temp_override(window=win, screen=win.screen, area=area, region=ui):
                op()
            done += 1
        except Exception as exc:  # noqa: BLE001
            say(f"SCROLL_FAIL direction={direction} {type(exc).__name__}: {exc}")
            break
    redraw(2)
    return done


def step_shots_scrolled() -> None:
    view = bpy.context.preferences.view
    for pref_lang, short in (("en_US", "en"), ("it_IT", "it")):
        view.language = pref_lang
        activate_panel()
        redraw(2)
        moved = scroll_sidebar("down", steps=7)
        say(f"SCROLL lang={short} steps={moved}")
        path = shot_area(f"view3d_{short}_scrolled")
        if path is None:
            check(f"shot_sidebar_{short}_scrolled", False, "screenshot not produced")
        else:
            w, h, std = image_std(path)
            check(
                f"shot_sidebar_{short}_scrolled",
                std > 8.0 and w > 400,
                f"file={path.name} size={w}x{h} std={std:.2f} scrolled_steps={moved}",
            )
        scroll_sidebar("up", steps=moved or 7)
    view.language = "en_US"
    activate_panel()
    redraw(2)


def step_pose_shot() -> None:
    arm = arm_obj()
    obj = mesh_obj()
    pq = cmod("cageskin_pose_qa")
    err = ""
    targets: list[str] = []
    try:
        names = [b.name for b in arm.data.bones]
        targets = [n for n in names if re.search(r"(upper_?arm|(left|right)arm$)", n, re.I)][:2]
        if not targets:
            targets = [n for n in names if re.search(r"shoulder", n, re.I)][:2]
        if not targets:
            targets = [b.name for b in arm.data.bones if b.use_deform][:2]
        spine = next((n for n in names if re.search("spine", n, re.I)), None)
        say(f"POSE_TARGETS={targets} spine={spine}")
        ctx = ctx_override()
        with bpy.context.temp_override(**ctx):
            bpy.ops.object.select_all(action="DESELECT")
            arm.select_set(True)
            bpy.context.view_layer.objects.active = arm
            bpy.ops.object.mode_set(mode="POSE")

        mesh = obj.data
        n_verts = len(mesh.vertices)
        arm.data.pose_position = "REST"
        bpy.context.view_layer.update()
        rest = eval_coords(obj)
        diag = float(np.linalg.norm(rest.max(axis=0) - rest.min(axis=0)))
        min_edge_len = max(1e-7, diag * 1e-5)
        e_buf = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", e_buf)
        e_pairs = e_buf.reshape((len(mesh.edges), 2))
        rest_lens = np.linalg.norm(rest[e_pairs[:, 1]] - rest[e_pairs[:, 0]], axis=1)
        valid = rest_lens >= min_edge_len
        valid_edges = e_pairs[valid]
        valid_rest = np.maximum(rest_lens[valid], 1e-7)

        arm.data.pose_position = "POSE"
        threshold = float(getattr(props(), "spike_threshold", 3.0))
        protocol_angle = float(getattr(props(), "pose_test_angle", 45.0))

        def measure(angle_deg: float) -> tuple[float, int]:
            for name in targets:
                pb = arm.pose.bones.get(name)
                if pb is not None:
                    pb.rotation_mode = "XYZ"
                    pb.rotation_euler = (0.0, 0.0, math.radians(angle_deg))
            if spine is not None:
                pb = arm.pose.bones.get(spine)
                if pb is not None:
                    pb.rotation_mode = "XYZ"
                    pb.rotation_euler = (0.0, math.radians(angle_deg * 0.2), 0.0)
            bpy.context.view_layer.update()
            posed = eval_coords(obj)
            lens = np.linalg.norm(posed[valid_edges[:, 1]] - posed[valid_edges[:, 0]], axis=1)
            ratio = lens / valid_rest
            flagged_set, reported = pq._isolate_spike_vertices(
                valid_edges, ratio, n_verts, threshold
            )
            say(
                f"POSE_VISUAL angle={angle_deg:g} edges={len(valid_edges)}/{len(mesh.edges)} "
                f"diag={diag:.3f} max_stretch={float(np.max(ratio)):.3f} "
                f"reported_max={float(reported):.3f} p999={float(np.percentile(ratio, 99.9)):.3f} "
                f"spike_vertices={len(flagged_set)} threshold={threshold}"
            )
            return float(np.max(ratio)), len(flagged_set)

        max_protocol, spikes_protocol = measure(protocol_angle)
        redraw(2)
        check(
            "pose_visual_no_spike",
            spikes_protocol == 0,
            f"angle={protocol_angle:g} spike_vertices={spikes_protocol} "
            f"max_stretch={max_protocol:.3f} threshold={threshold}",
        )
        max_harsh, spikes_harsh = measure(62.0)
        say(
            f"POSE_VISUAL_OBSERVATION angle=62 spike_vertices={spikes_harsh} "
            f"max_stretch={max_harsh:.3f} (not a gate criterion: harsher than the add-on protocol)"
        )
        redraw(3)
        path = shot_area("viewport_pose")
        if path is None:
            check("shot_viewport_pose", False, "screenshot not produced")
        else:
            w, h, std = image_std(path)
            check(
                "shot_viewport_pose",
                std > 8.0 and w > 400 and h > 200,
                f"file={path.name} size={w}x{h} std={std:.2f}",
            )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        print(traceback.format_exc(), flush=True)
        check("shot_viewport_pose", False, f"error={err}")
    finally:
        try:
            ctx = ctx_override()
            with bpy.context.temp_override(**ctx):
                arm.data.pose_position = "POSE"
                for pb in arm.pose.bones:
                    pb.rotation_mode = "XYZ"
                    pb.rotation_euler = (0.0, 0.0, 0.0)
                    pb.location = (0.0, 0.0, 0.0)
                bpy.context.view_layer.update()
                if bpy.context.mode != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
        except Exception as exc:  # noqa: BLE001
            say(f"POSE_RESET_ERROR {type(exc).__name__}: {exc}")
        redraw(2)


def step_cycle() -> None:
    module = cm()
    tracebacks = 0
    cycles_ok = 0
    for idx in range(1, 4):
        try:
            before_on = hasattr(bpy.types.Scene, "cageskin")
            addon_utils.disable(module, default_set=False)
            off = not hasattr(bpy.types.Scene, "cageskin")
            panel_off = not hasattr(bpy.types, "CAGESKIN_PT_main")
            addon_utils.enable(module, default_set=False, persistent=False)
            on = hasattr(bpy.types.Scene, "cageskin")
            panel_on = hasattr(bpy.types, "CAGESKIN_PT_main")
            ok = before_on and off and panel_off and on and panel_on
            cycles_ok += 1 if ok else 0
            say(
                f"CYCLE {idx} before_on={before_on} unregistered={off} panel_unregistered={panel_off} "
                f"re_registered={on} panel_re_registered={panel_on} ok={ok}"
            )
        except Exception as exc:  # noqa: BLE001
            tracebacks += 1
            say(f"CYCLE {idx} ERROR {type(exc).__name__}: {exc}")
            print(traceback.format_exc(), flush=True)
    STATE["CYCLE_TRACEBACKS"] = tracebacks
    check(
        "disable_enable_cycle_3x",
        tracebacks == 0 and cycles_ok == 3,
        f"tracebacks={tracebacks} cycles_ok={cycles_ok}/3",
    )

    p = props()
    p.target_mesh = mesh_obj()
    p.target_armature = arm_obj()
    ok_panel = activate_panel()
    draw_ok, count, err = panel_draw_probe()
    check(
        "panel_after_cycle",
        ok_panel and draw_ok and count > 0,
        f"category_ok={ok_panel} items={count} error={err or 'none'}",
    )
    result, error = run_op("post_cycle_audit", "audit_mesh", track_uv=False)
    check("operator_after_cycle", op_finished(result), f"result={result} error={error or 'none'}")
    path = shot_area("view3d_after_cycle")
    if path is not None:
        w, h, std = image_std(path)
        say(f"SHOT_AFTER_CYCLE file={path.name} size={w}x{h} std={std:.2f}")


def step_finish() -> None:
    captured = CAPTURE.read_text(encoding="utf-8", errors="replace") if CAPTURE.exists() else ""
    tracebreaks = captured.count("Traceback (most recent call last)")
    check("no_python_traceback", tracebreaks == 0, f"tracebacks_in_capture={tracebreaks}")
    warn_lines = [
        line
        for line in captured.splitlines()
        if line.lstrip().startswith("Warning:") or line.lstrip().startswith("Avviso:") or "Warning: " in line
    ]
    harness = [l for l in warn_lines if "Draw window and swap" in l]
    addon_warn = [l for l in warn_lines if "Draw window and swap" not in l]
    say(
        f"CONSOLE_WARNINGS total={len(warn_lines)} harness_redraw_timer={len(harness)} "
        f"addon={len(addon_warn)} sample_addon={addon_warn[:5]}"
    )
    check("no_addon_console_warning", len(addon_warn) == 0, f"addon_warnings={len(addon_warn)} harness_ignored={len(harness)}")

    passed = sum(1 for _n, ok, _d in RESULTS if ok)
    failed = len(RESULTS) - passed
    say("GATE_STEPS_BEGIN")
    for name, ok, detail in RESULTS:
        say(f"  {'OK  ' if ok else 'FAIL'} {name} :: {detail}")
    say("GATE_STEPS_END")
    log_path = EVID / "gate_log.txt"
    log_path.write_text("\n".join(LOG) + "\n", encoding="utf-8")
    say(f"GATE_LOG={log_path}")
    say(f"GUI_GATE_RISULTATO passati={passed} falliti={failed} totale={len(RESULTS)}")
    print("GATE_END", flush=True)
    try:
        bpy.ops.wm.quit_blender()
    except Exception:
        os._exit(0)


# --------------------------------------------------------------------------- #
# timer loop
# --------------------------------------------------------------------------- #
queue: list = [step_install]
_tick_count = 0


def run_step(step) -> None:
    say(f"--- STEP {step.__name__} ---")
    try:
        step()
    except Exception as exc:  # noqa: BLE001
        STATE["INTERNAL_ERRORS"] = int(STATE["INTERNAL_ERRORS"]) + 1
        say(f"STEP_ERROR {step.__name__} {type(exc).__name__}: {exc}")
        print(traceback.format_exc(), flush=True)
        check(f"step_{step.__name__}_no_exception", False, f"{type(exc).__name__}: {exc}")


def tick() -> float | None:
    global _tick_count
    _tick_count += 1
    if not queue:
        return None
    run_step(queue.pop(0))
    return 0.25 if queue else None


say("GATE_DRIVER_START")
say(f"BASE={BASE}")
say(f"ZIP={ZIP}")
say(f"ASSET={ASSET}")
say(f"ROOT={ROOT}")
if HEADLESS:
    # rehearsal path: same steps, no GUI. Never used by the real gate run.
    while queue:
        run_step(queue.pop(0))
else:
    bpy.app.timers.register(tick, first_interval=0.8)
