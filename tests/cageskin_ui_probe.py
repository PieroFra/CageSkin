# -*- coding: utf-8 -*-
"""Deterministic real-GUI UI probe for CageSkin (EN + IT) inside Blender 5.2+.

Runs standalone inside Blender GUI:
    blender --factory-startup --no-window-focus --python tests/cageskin_ui_probe.py

Outputs to %TEMP%\\cageskin_gui (or CAGESKIN_GUI_OUT):
  - ui_report.txt (UI_REGION, UI_TEXT, UI_SUMMARY per language)
  - cageskin-ui-en.png, cageskin-ui-it.png (cropped Sidebar screenshots)
Exits cleanly via bpy.ops.wm.quit_blender().
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cageskin  # noqa: E402
from cageskin.cageskin_i18n import tr  # noqa: E402
from cageskin.cageskin_presets import source_preset_enum_items  # noqa: E402
from cageskin.cageskin_ui import CAGESKIN_PT_main  # noqa: E402

OUT_DIR = os.environ.get("CAGESKIN_GUI_OUT") or str(
    Path(tempfile.gettempdir()) / "cageskin_gui"
)
LANGS = ("en", "it")
_LANG_CODES = {"en": "en_US", "it": "it_IT"}
MARGIN = 20.0
MAX_WIDTH = 1024

_CONTAINERS = {
    "full": (1.00, 22.0),
    "full_icon": (1.00, 38.0),
    "prop_check": (1.00, 34.0),
    "prop_num": (0.62, 18.0),
    "split_prop": (0.40, 8.0),
    "enum_val": (0.60, 30.0),
    "non_split_prop": (0.21, 8.0),
    "non_split_enum_val": (0.79, 30.0),
    "enum_full": (1.00, 32.0),
    "half_op": (0.50, 30.0),
}

REPORT: list[str] = []
_DONE = False


def _say(line: str) -> None:
    REPORT.append(line)
    print(line, flush=True)


class _ProbeOpProps:
    target: str = ""


class _ProbeContainer:
    def __init__(
        self,
        collector: list[tuple[str, str, str]],
        is_row: bool = False,
        use_property_split: bool = False,
    ) -> None:
        self._collector = collector
        self._is_row = is_row
        self.use_property_split = use_property_split
        self.use_property_decorate = False
        self._ops: list[tuple[str, str]] = []
        self._sub: list[_ProbeContainer] = []
        self.scale_y = 1.0

    def box(self) -> "_ProbeContainer":
        child = _ProbeContainer(
            self._collector, is_row=False, use_property_split=self.use_property_split
        )
        self._sub.append(child)
        return child

    def row(self, align: bool = False) -> "_ProbeContainer":
        child = _ProbeContainer(
            self._collector, is_row=True, use_property_split=self.use_property_split
        )
        self._sub.append(child)
        return child

    def column(self, align: bool = False) -> "_ProbeContainer":
        child = _ProbeContainer(
            self._collector, is_row=False, use_property_split=self.use_property_split
        )
        self._sub.append(child)
        return child

    def label(self, text: str = "", icon: str = "NONE") -> None:
        if text:
            box_kind = "full_icon" if (icon and icon != "NONE") else "full"
            self._collector.append(("label", str(text), box_kind))

    def prop(self, data, prop_name: str, text: str | None = None) -> None:
        label_txt = text if text is not None else prop_name
        prop_rna = data.bl_rna.properties.get(prop_name)
        ptype = getattr(prop_rna, "type", "") if prop_rna else ""
        prop_box = "split_prop" if self.use_property_split else "non_split_prop"
        val_box = "enum_val" if self.use_property_split else "non_split_enum_val"

        if ptype == "BOOLEAN":
            if label_txt:
                self._collector.append(("prop", label_txt, "prop_check"))
        elif ptype in ("INT", "FLOAT"):
            if label_txt:
                self._collector.append(("prop", label_txt, "prop_num"))
        elif ptype == "ENUM":
            if label_txt:
                self._collector.append(("prop", label_txt, prop_box))
                item_box = val_box
            else:
                item_box = "enum_full"
            if prop_name == "source_preset":
                for _id, name, _desc in source_preset_enum_items():
                    self._collector.append(("enum", str(name), item_box))
            elif prop_rna is not None:
                for item in prop_rna.enum_items:
                    self._collector.append(("enum", str(item.name), item_box))
        else:
            if label_txt:
                self._collector.append(("prop", label_txt, prop_box))

    def operator(self, operator: str, text: str | None = None, icon: str = "NONE", depress: bool = False):
        self._ops.append((str(text or operator), str(icon)))
        return _ProbeOpProps()

    def flush_rows(self) -> None:
        if self._is_row and self._ops:
            n = len(self._ops)
            box_kind = "half_op" if n >= 2 else "full_icon"
            for txt, _icon in self._ops:
                self._collector.append(("op", txt, box_kind))
            self._ops.clear()
        elif self._ops:
            for txt, _icon in self._ops:
                self._collector.append(("op", txt, "full_icon"))
            self._ops.clear()
        for child in self._sub:
            child.flush_rows()


class _ProbePanel:
    def __init__(self, layout: _ProbeContainer) -> None:
        self.layout = layout


def _ensure_demo_scene() -> tuple[bpy.types.Object, bpy.types.Object]:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    arm_data = bpy.data.armatures.new("ProbeRig_Data")
    arm_obj = bpy.data.objects.new("ProbeRig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for bname, h, t in [
        ("DEF_Spine", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("DEF_Head", (0.0, 0.0, 1.0), (0.0, 0.0, 1.6)),
    ]:
        b = arm_data.edit_bones.new(bname)
        b.head = Vector(h)
        b.tail = Vector(t)
        b.use_deform = True
    bpy.ops.object.mode_set(mode="OBJECT")

    mesh_data = bpy.data.meshes.new("ProbeMesh_Data")
    mesh_obj = bpy.data.objects.new("ProbeMesh", mesh_data)
    bpy.context.scene.collection.objects.link(mesh_obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bm.to_mesh(mesh_data)
    bm.free()

    bpy.context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    return mesh_obj, arm_obj


def _text_width(text: str, scale: float) -> float:
    import blf

    w, _h = blf.dimensions(0, text)
    return float(w) * scale


def _ui_scale() -> float:
    try:
        return float(getattr(bpy.context.preferences.view, "ui_scale", 1.0) or 1.0)
    except Exception:
        return 1.0


def _sidebar_region():
    win = bpy.context.window_manager.windows[0]
    for area in win.screen.areas:
        if area.type != "VIEW_3D":
            continue
        try:
            area.spaces.active.show_region_ui = True
        except Exception:
            pass
        region = None
        for reg in area.regions:
            if reg.type == "UI":
                region = reg
                break
        return win, area, region
    return win, None, None


def _activate_cageskin_tab(region) -> None:
    if region is None:
        return
    for _ in range(3):
        try:
            region.active_panel_category = "CageSkin"
        except Exception:
            pass
        try:
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)
        except Exception:
            pass
        time.sleep(0.15)
        try:
            if region.active_panel_category == "CageSkin":
                return
        except Exception:
            pass


def _region_box(region, area=None):
    if region is None:
        return None
    x = int(region.x)
    y = int(region.y)
    if area is not None:
        x += int(area.x)
        y += int(area.y)
    return (x, y, int(region.width), int(region.height))


def _capture_sidebar_png(lang: str, win, area, region, box) -> tuple[str, int, int, float]:
    os.makedirs(OUT_DIR, exist_ok=True)
    full_path = os.path.join(OUT_DIR, f"cageskin-full-{lang}.png")
    crop_path = os.path.join(OUT_DIR, f"cageskin-ui-{lang}.png")

    captured = False
    if area is not None:
        try:
            ctx = dict(window=win, screen=win.screen, area=area)
            if region is not None:
                ctx["region"] = region
            with bpy.context.temp_override(**ctx):
                bpy.ops.screen.screenshot_area(filepath=full_path)
            captured = os.path.exists(full_path)
        except Exception:
            captured = False
    if not captured:
        with bpy.context.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.screenshot(filepath=full_path)

    img = bpy.data.images.load(full_path, check_existing=False)
    w, h = img.size
    pixels = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    bpy.data.images.remove(img)

    if box is not None:
        x0, y0, bw, bh = box
        # screenshot_area may already be cropped to area; only sub-crop if full window size matches or exceeds box
        if w >= x0 + bw and h >= y0 + bh:
            pixels = pixels[y0 : y0 + bh, x0 : x0 + bw, :]
        elif w >= int(region.width) and h >= int(region.height):
            rx = max(0, min(int(region.x), w - 1))
            ry = max(0, min(int(region.y), h - 1))
            rw = max(1, min(int(region.width), w - rx))
            rh = max(1, min(int(region.height), h - ry))
            pixels = pixels[ry : ry + rh, rx : rx + rw, :]

    ch, cw = pixels.shape[0], pixels.shape[1]
    if cw > MAX_WIDTH:
        factor = int(cw // MAX_WIDTH) + 1
        nh, nw = ch // factor, cw // factor
        pixels = pixels[: nh * factor, : nw * factor, :].reshape(nh, factor, nw, factor, 4).mean(axis=(1, 3))
        ch, cw = pixels.shape[0], pixels.shape[1]

    out = bpy.data.images.new(f"cageskin_crop_{lang}", width=cw, height=ch, alpha=True)
    out.pixels = pixels.ravel().tolist()
    out.filepath_raw = crop_path
    out.file_format = "PNG"
    out.save()
    bpy.data.images.remove(out)

    std_val = float(np.std(pixels[:, :, :3] * 255.0))
    return crop_path, cw, ch, std_val


def _probe_lang(lang: str) -> tuple[int, int, int, float]:
    view = bpy.context.preferences.view
    view.language = _LANG_CODES[lang]
    view.use_translate_interface = True

    props = bpy.context.scene.cageskin
    props.ui_language = lang.upper()
    props.last_audit_summary = "Verts: 16,340 | Faces: 32,680\nRisk: HIGH"
    props.last_pose_qa_summary = tr("msg.pose_summary").format(
        poses=10, bones=18, before=0, after=0, fixed=0, s_before=1.82, s_after=1.82
    )
    props.last_status = tr("msg.prep_done").format(
        method="BONE_HEAT_PROXY", dust=0, rigid=2, pruned=4, orphans=0, maxw=4
    )

    win, area, region = _sidebar_region()
    _activate_cageskin_tab(region)
    try:
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)
    except Exception:
        pass

    box = _region_box(region, area)
    width = int(getattr(region, "width", 0) or (box[2] if box else 0))
    scale = _ui_scale()
    available = max(0.0, float(width) - MARGIN)
    _say(f"UI_REGION lang={lang} width={width} available={available:.0f} scale={scale:g}")

    collected: list[tuple[str, str, str]] = []
    root = _ProbeContainer(collected)
    CAGESKIN_PT_main.draw(_ProbePanel(root), bpy.context)
    root.flush_rows()

    seen: set[tuple[str, str, str]] = set()
    uniq: list[tuple[str, str, str]] = []
    for item in collected:
        if item not in seen:
            seen.add(item)
            uniq.append(item)

    flagged = 0
    tight = 0
    widest_req = 0.0
    for kind, text, container in uniq:
        factor, pad = _CONTAINERS.get(container, (1.0, 22.0))
        eff_avail = max(0.0, available * factor - pad * scale)
        w = _text_width(text, scale)
        widest_req = max(widest_req, (w + pad * scale) / factor)
        if available <= 0 or eff_avail <= 0:
            status = "NOWIDTH"
            flagged += 1
        elif w > eff_avail:
            status = "TRUNC?"
            flagged += 1
        elif w > eff_avail * 0.92:
            status = "TIGHT"
            tight += 1
        else:
            status = "OK"
        _say(f'UI_TEXT {status} kind={kind} box={container} w={w:.0f} avail={eff_avail:.0f} "{text}"')

    min_safe = widest_req + MARGIN
    _say(
        f"UI_SUMMARY lang={lang} labels={len(uniq)} flagged={flagged} tight={tight} "
        f"region_width={width} min_safe_width={min_safe:.0f}"
    )

    crop_path, cw, ch, std_val = _capture_sidebar_png(lang, win, area, region, box)
    _say(f"UI_SHOT lang={lang} file={crop_path} size={cw}x{ch} std={std_val:.2f}")
    return width, len(uniq), flagged, min_safe


def _run_probe_once() -> float | None:
    global _DONE
    if _DONE:
        return None
    _DONE = True
    try:
        if not hasattr(bpy.types.Scene, "cageskin"):
            cageskin.register()
        mesh_obj, arm_obj = _ensure_demo_scene()
        props = bpy.context.scene.cageskin
        props.target_mesh = mesh_obj
        props.target_armature = arm_obj

        for lang in LANGS:
            try:
                _probe_lang(lang)
            except Exception as exc:
                _say(f"PROBE_ERROR {lang} {type(exc).__name__}: {exc}")

        os.makedirs(OUT_DIR, exist_ok=True)
        report_path = os.path.join(OUT_DIR, "ui_report.txt")
        with open(report_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(REPORT) + "\n")
        print(f"REPORT_FILE {report_path}", flush=True)
    finally:
        try:
            bpy.ops.wm.quit_blender()
        except Exception:
            os._exit(0)
    return None


def main() -> None:
    if bpy.app.background:
        _run_probe_once()
    else:
        bpy.app.timers.register(_run_probe_once, first_interval=0.5)


if __name__ == "__main__":
    main()