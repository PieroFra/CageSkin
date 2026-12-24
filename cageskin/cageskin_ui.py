"""Compact Sidebar UI panel for CageSkin."""

from __future__ import annotations

import textwrap
from typing import Optional

import bpy

from .cageskin_i18n import tr
from .cageskin_pose_qa import HEATMAP_ATTR_NAME
from .cageskin_synergy import detect_sibling_addons, sibling_label_keys

# Pixel budgets measured at the Blender default UI font size (11 pt).
# The Sidebar column is ~250 px wide at 1x scale; a boxed label loses ~24 px to
# padding/icon, and a property label shares its row with the widget column.
LABEL_BUDGET_PX = 186.0
PROP_BUDGET_PX = 150.0
UI_FONT_SIZE = 11
_FALLBACK_CHAR_PX = 6.0
# Character width used to wrap summary/status lines; at the default font the widest
# 30-character line stays inside LABEL_BUDGET_PX (proved by the ui_probe gate).
WRAP_CHARS = 30

# (i18n key, kind) for every visible label rendered by CAGESKIN_PT_main.draw.
# `kind` selects the width budget: "prop" labels share the row with a widget.
UI_KEYS: tuple[tuple[str, str], ...] = (
    ("prop.ui_language", "prop"),
    ("sec.preset", "label"),
    ("op.apply_preset", "label"),
    ("sec.targets", "label"),
    ("prop.target_mesh", "prop"),
    ("prop.target_armature", "prop"),
    ("op.prep_and_skin", "label"),
    ("sec.audit", "label"),
    ("op.audit_mesh", "label"),
    ("sec.clean", "label"),
    ("prop.remove_dust", "prop"),
    ("prop.protect_small_parts", "prop"),
    ("prop.remove_zero_area", "prop"),
    ("prop.recalc_normals", "prop"),
    ("prop.merge_distance", "prop"),
    ("op.clean_mesh", "label"),
    ("sec.skin", "label"),
    ("prop.voxel_resolution", "prop"),
    ("prop.max_influences", "prop"),
    ("prop.rigid_island_mode", "prop"),
    ("prop.anti_bleed", "prop"),
    ("prop.high_density_mode", "prop"),
    ("prop.overwrite_weights", "prop"),
    ("prop.parent_to_armature", "prop"),
    ("op.proxy_skin", "label"),
    ("op.bind_rigid_islands", "label"),
    ("op.weight_qa", "label"),
    ("sec.pose_qa", "label"),
    ("prop.spike_threshold", "prop"),
    ("prop.smooth_iterations", "prop"),
    ("prop.smooth_factor", "prop"),
    ("prop.mirror_mode", "prop"),
    ("op.pose_spike_qa", "label"),
    ("op.smooth_weights", "label"),
    ("op.symmetrize_weights", "label"),
    ("op.toggle_heatmap", "label"),
    ("op.toggle_heatmap_on", "label"),
    ("sec.synergy", "label"),
    ("msg.synergy_none", "label"),
    *((key, "label") for key in sibling_label_keys()),
)

# Preset enum labels live in a full-width dropdown, so they get the label budget.
PRESET_LABEL_KEYS: tuple[str, ...] = (
    "preset.hunyuan_rodin",
    "preset.meshy_tripo",
    "preset.high_density",
)


def _measure_text(text: str, font_size: int = UI_FONT_SIZE) -> float:
    """Measured pixel width of `text` using the Blender UI font (char fallback offline)."""
    try:
        import blf

        blf.size(0, font_size)
        return float(blf.dimensions(0, text)[0])
    except Exception:  # noqa: BLE001 - blf is GUI-only in some contexts
        return _FALLBACK_CHAR_PX * float(len(text))


def ui_probe(lang: Optional[str] = None) -> list[dict[str, object]]:
    """Deterministic UI gate: missing translations and labels wider than the Sidebar.

    Returns one entry per flagged label (empty list == flagged=0 == clean).
    """
    flags: list[dict[str, object]] = []
    entries = list(UI_KEYS) + [(key, "label") for key in PRESET_LABEL_KEYS]
    for key, kind in entries:
        text = tr(key, lang)
        budget = PROP_BUDGET_PX if kind == "prop" else LABEL_BUDGET_PX
        reason = ""
        if not text or text == key:
            reason = "missing_translation"
        elif "{" in text or "}" in text:
            reason = "unresolved_placeholder"
        if reason:
            flags.append(
                {
                    "key": key,
                    "kind": kind,
                    "lang": lang,
                    "text": text,
                    "width_px": 0.0,
                    "budget_px": budget,
                    "reason": reason,
                }
            )
            continue
        width = _measure_text(text)
        if width > budget:
            flags.append(
                {
                    "key": key,
                    "kind": kind,
                    "lang": lang,
                    "text": text,
                    "width_px": round(width, 1),
                    "budget_px": budget,
                    "reason": "truncated",
                }
            )
    return flags


def ui_probe_report(lang: Optional[str] = None) -> dict[str, object]:
    """Aggregate ui_probe output into a verbatim gate line."""
    flags = ui_probe(lang)
    widest = 0.0
    for key, _kind in UI_KEYS:
        widest = max(widest, _measure_text(tr(key, lang)))
    for key in PRESET_LABEL_KEYS:
        widest = max(widest, _measure_text(tr(key, lang)))
    return {
        "lang": lang,
        "flagged": len(flags),
        "checked": len(UI_KEYS) + len(PRESET_LABEL_KEYS),
        "widest_px": round(widest, 1),
        "flags": flags,
    }


def _wrap_lines(text: str, width: int = WRAP_CHARS) -> list[str]:
    out: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        wrapped = textwrap.wrap(
            stripped,
            width=width,
            break_long_words=True,
            break_on_hyphens=False,
        )
        out.extend(wrapped or [stripped])
    return out


class CAGESKIN_PT_main(bpy.types.Panel):
    bl_label = "CageSkin"
    bl_idname = "CAGESKIN_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CageSkin"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = context.scene.cageskin

        # Top Bar: Language + 1-Click Source Preset
        box = layout.box()
        box.use_property_split = True
        box.use_property_decorate = False
        box.prop(props, "ui_language", text=tr("prop.ui_language"))
        box.label(text=tr("sec.preset"), icon="PRESET")
        box.prop(props, "source_preset", text="")
        box.operator(
            "cageskin.apply_preset",
            text=tr("op.apply_preset"),
            icon="CHECKMARK",
        )

        # Targets
        box = layout.box()
        box.use_property_split = True
        box.use_property_decorate = False
        box.label(text=tr("sec.targets"), icon="OUTLINER_OB_ARMATURE")
        box.prop(props, "target_mesh", text=tr("prop.target_mesh"))
        box.prop(props, "target_armature", text=tr("prop.target_armature"))

        row = layout.row(align=True)
        row.scale_y = 1.35
        row.operator(
            "cageskin.prep_and_skin",
            text=tr("op.prep_and_skin"),
            icon="MOD_SKIN",
        )

        # Step 1: Audit
        box = layout.box()
        box.label(text=tr("sec.audit"), icon="VIEWZOOM")
        box.operator(
            "cageskin.audit_mesh",
            text=tr("op.audit_mesh"),
            icon="CHECKMARK",
        )
        if props.last_audit_summary:
            col = box.column(align=True)
            for line in _wrap_lines(props.last_audit_summary, width=WRAP_CHARS):
                col.label(text=line)

        # Step 2: Clean
        box = layout.box()
        box.label(text=tr("sec.clean"), icon="BRUSH_DATA")
        box.prop(props, "remove_dust", text=tr("prop.remove_dust"))
        box.prop(props, "protect_small_parts", text=tr("prop.protect_small_parts"))
        box.prop(props, "remove_zero_area", text=tr("prop.remove_zero_area"))
        box.prop(props, "recalc_normals", text=tr("prop.recalc_normals"))
        row = box.row()
        row.use_property_split = True
        row.use_property_decorate = False
        row.prop(props, "merge_distance", text=tr("prop.merge_distance"))
        box.operator(
            "cageskin.clean_mesh",
            text=tr("op.clean_mesh"),
            icon="MESH_DATA",
        )

        # Step 3: Proxy Skin & Weight QA
        box = layout.box()
        box.label(text=tr("sec.skin"), icon="MOD_ARMATURE")
        split_col = box.column()
        split_col.use_property_split = True
        split_col.use_property_decorate = False
        split_col.prop(props, "voxel_resolution", text=tr("prop.voxel_resolution"))
        split_col.prop(props, "max_influences", text=tr("prop.max_influences"))
        split_col.prop(props, "rigid_island_mode", text=tr("prop.rigid_island_mode"))
        box.prop(props, "anti_bleed", text=tr("prop.anti_bleed"))
        box.prop(props, "high_density_mode", text=tr("prop.high_density_mode"))
        box.prop(props, "overwrite_weights", text=tr("prop.overwrite_weights"))
        box.prop(props, "parent_to_armature", text=tr("prop.parent_to_armature"))

        row = box.row(align=True)
        row.operator("cageskin.proxy_skin", text=tr("op.proxy_skin"), icon="MOD_REMESH")
        row = box.row(align=True)
        row.operator(
            "cageskin.bind_rigid_islands",
            text=tr("op.bind_rigid_islands"),
            icon="LOCKED",
        )
        row.operator("cageskin.weight_qa", text=tr("op.weight_qa"), icon="WPAINT_HLT")

        # Step 4: Pose QA, Smooth & Symmetry
        box = layout.box()
        box.label(text=tr("sec.pose_qa"), icon="ARMATURE_DATA")
        split_col = box.column()
        split_col.use_property_split = True
        split_col.use_property_decorate = False
        split_col.prop(props, "spike_threshold", text=tr("prop.spike_threshold"))
        split_col.prop(props, "smooth_iterations", text=tr("prop.smooth_iterations"))
        split_col.prop(props, "smooth_factor", text=tr("prop.smooth_factor"))
        split_col.prop(props, "mirror_mode", text=tr("prop.mirror_mode"))

        mesh_obj = props.target_mesh
        if mesh_obj is None and context.active_object and context.active_object.type == "MESH":
            mesh_obj = context.active_object
        heatmap_on = bool(
            mesh_obj is not None
            and mesh_obj.data is not None
            and HEATMAP_ATTR_NAME in mesh_obj.data.color_attributes
        )

        row1 = box.row(align=True)
        row1.operator(
            "cageskin.pose_spike_qa",
            text=tr("op.pose_spike_qa"),
            icon="BONE_DATA",
        )
        row1.operator(
            "cageskin.smooth_weights",
            text=tr("op.smooth_weights"),
            icon="MOD_SMOOTH",
        )

        row2 = box.row(align=True)
        row2.operator(
            "cageskin.symmetrize_weights",
            text=tr("op.symmetrize_weights"),
            icon="MOD_MIRROR",
        )
        row2.operator(
            "cageskin.toggle_heatmap",
            text=tr("op.toggle_heatmap_on") if heatmap_on else tr("op.toggle_heatmap"),
            icon="COLOR",
            depress=heatmap_on,
        )

        if props.last_heatmap_summary:
            col = box.column(align=True)
            for line in _wrap_lines(props.last_heatmap_summary, width=WRAP_CHARS):
                col.label(text=line)

        if props.last_pose_qa_summary:
            col = box.column(align=True)
            for line in _wrap_lines(props.last_pose_qa_summary, width=WRAP_CHARS):
                col.label(text=line)

        if props.last_status:
            status_box = layout.box()
            col = status_box.column(align=True)
            for idx, line in enumerate(_wrap_lines(props.last_status, width=WRAP_CHARS)):
                col.label(text=line, icon="INFO" if idx == 0 else "NONE")

        # Footer: Suite Synergy
        synergy_box = layout.box()
        synergy_box.label(text=tr("sec.synergy"), icon="LINKED")
        siblings = detect_sibling_addons()
        active_siblings = [s for s in siblings.values() if s.installed]
        if active_siblings:
            for idx in range(0, len(active_siblings), 2):
                row = synergy_box.row(align=True)
                for sib in active_siblings[idx : idx + 2]:
                    op = row.operator(
                        "cageskin.synergy_handoff",
                        text=tr(sib.label_key),
                        icon=sib.icon,
                    )
                    op.target = sib.key
        else:
            synergy_box.label(text=tr("msg.synergy_none"))


CLASSES = (CAGESKIN_PT_main,)
