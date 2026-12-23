"""1-click source presets for CageSkin."""

from __future__ import annotations

import bpy
from bpy.props import StringProperty

SOURCE_PRESETS: dict[str, dict[str, object]] = {
    "HUNYUAN_RODIN": {
        "voxel_resolution": 72,
        "remove_dust": True,
        "protect_small_parts": True,
        "dust_face_ratio": 0.01,
        "dust_min_faces": 32,
        "dust_volume_ratio": 0.001,
        "remove_zero_area": True,
        "recalc_normals": True,
        "merge_distance": 0.0,
        "max_influences": 4,
        "rigid_island_mode": "OFF",
        "anti_bleed": True,
        "high_density_mode": False,
    },
    "MESHY_TRIPO": {
        "voxel_resolution": 64,
        "remove_dust": True,
        "protect_small_parts": True,
        "dust_face_ratio": 0.01,
        "dust_min_faces": 32,
        "dust_volume_ratio": 0.001,
        "remove_zero_area": True,
        "recalc_normals": True,
        "merge_distance": 0.0,
        "max_influences": 4,
        "rigid_island_mode": "AUTO",
        "anti_bleed": True,
        "high_density_mode": False,
    },
    "HIGH_DENSITY_SCULPT": {
        "voxel_resolution": 80,
        "remove_dust": True,
        "protect_small_parts": True,
        "dust_face_ratio": 0.01,
        "dust_min_faces": 32,
        "dust_volume_ratio": 0.001,
        "remove_zero_area": True,
        "recalc_normals": True,
        "merge_distance": 0.0,
        "max_influences": 4,
        "rigid_island_mode": "AUTO",
        "anti_bleed": True,
        "high_density_mode": True,
    },
}

_PRESET_META: dict[str, tuple[str, str, str, str]] = {
    "HUNYUAN_RODIN": (
        "preset.hunyuan_rodin",
        "Hunyuan / Rodin Static",
        "tip.preset.hunyuan_rodin",
        "High-detail single/static AI mesh preset (voxel_resolution=72, rigid_island_mode=OFF)",
    ),
    "MESHY_TRIPO": (
        "preset.meshy_tripo",
        "Meshy / Tripo Character",
        "tip.preset.meshy_tripo",
        "Balanced character preset with auto rigid accessory binding (voxel_resolution=64)",
    ),
    "HIGH_DENSITY_SCULPT": (
        "preset.high_density",
        "High-Density Sculpt (150k+)",
        "tip.preset.high_density",
        "Chunked BVHTree + numpy fast path for 100k-150k+ triangle sculpts",
    ),
}

_APPLYING_PRESET: bool = False
_ENUM_ITEMS_CACHE: dict[tuple[tuple[str, str, str], ...], list[tuple[str, str, str]]] = {}


def _tr(key: str, default: str = "") -> str:
    try:
        from .cageskin_i18n import tr

        val = tr(key)
        if val != key or not default:
            return val
    except ImportError:
        pass
    return default or key


def list_source_preset_ids() -> tuple[str, ...]:
    return tuple(SOURCE_PRESETS.keys())


def get_source_preset(preset_id: str) -> dict[str, object]:
    if preset_id not in SOURCE_PRESETS:
        raise ValueError(f"Unknown source preset: {preset_id!r}")
    return dict(SOURCE_PRESETS[preset_id])


def source_preset_enum_items(
    _self=None,
    _context=None,
) -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    for preset_id in SOURCE_PRESETS:
        label_key, default_label, desc_key, default_desc = _PRESET_META[preset_id]
        items.append((preset_id, _tr(label_key, default_label), _tr(desc_key, default_desc)))
    cache_key = tuple(items)
    cached = _ENUM_ITEMS_CACHE.get(cache_key)
    if cached is None:
        cached = list(items)
        _ENUM_ITEMS_CACHE[cache_key] = cached
    return cached


def apply_source_preset(props: object, preset_id: str) -> dict[str, object]:
    global _APPLYING_PRESET

    params = get_source_preset(preset_id)
    was_applying = _APPLYING_PRESET
    _APPLYING_PRESET = True
    try:
        if hasattr(props, "source_preset") and getattr(props, "source_preset", None) != preset_id:
            props.source_preset = preset_id
        for field_name, value in params.items():
            if hasattr(props, field_name):
                setattr(props, field_name, value)
        if hasattr(props, "last_status"):
            label_key, default_label, _, _ = _PRESET_META[preset_id]
            label = _tr(label_key, default_label)
            msg_tpl = _tr("msg.preset_applied", "Preset applied: {preset}")
            props.last_status = (
                msg_tpl.format(preset=label) if "{preset}" in msg_tpl else f"{msg_tpl}: {label}"
            )
    finally:
        _APPLYING_PRESET = was_applying
    return params


def on_source_preset_update(props: object, _context=None) -> None:
    if _APPLYING_PRESET:
        return
    preset_id = getattr(props, "source_preset", "")
    if preset_id in SOURCE_PRESETS:
        apply_source_preset(props, preset_id)


_on_source_preset_update = on_source_preset_update


class CAGESKIN_OT_apply_preset(bpy.types.Operator):
    bl_idname = "cageskin.apply_preset"
    bl_label = "Apply Source Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset_id: StringProperty(
        name="Preset ID",
        default="",
        options={"SKIP_SAVE"},
    )

    @classmethod
    def description(cls, _context, _properties) -> str:
        return _tr(
            "tip.op.apply_preset",
            "Apply the selected 1-click CageSkin preset for AI or high-density sculpt meshes",
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = getattr(context, "scene", None)
        props = getattr(scene, "cageskin", None) if scene is not None else None
        if props is None:
            self.report({"ERROR"}, _tr("msg.no_scene_props", "CageSkin properties unavailable."))
            return {"CANCELLED"}

        pid = (self.preset_id or getattr(props, "source_preset", "") or "").strip()
        try:
            apply_source_preset(props, pid)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        self.report({"INFO"}, getattr(props, "last_status", pid))
        return {"FINISHED"}


CLASSES = (CAGESKIN_OT_apply_preset,)
