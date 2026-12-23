"""Zero-dependency suite synergy hooks for sibling Blender add-ons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import bpy


@dataclass
class SiblingStatus:
    key: str
    label_key: str
    installed: bool
    op_idname: str
    icon: str
    addon_active: bool = False
    op_available: bool = False


@dataclass(frozen=True)
class _SiblingSpec:
    key: str
    label_key: str
    addon_ids: tuple[str, ...]
    op_candidates: tuple[tuple[str, str], ...]
    icon: str


_SIBLING_SPECS: tuple[_SiblingSpec, ...] = (
    _SiblingSpec(
        key="CTRL_DEF",
        label_key="synergy.ctrl_def",
        addon_ids=("ctrl_def",),
        op_candidates=(
            ("CTRL_DEF_OT_auto_rig_template", "ctrl_def.auto_rig_template"),
            ("CTRLDEF_OT_auto_rig_template", "ctrl_def.auto_rig_template"),
            ("CTRL_DEF_OT_generate", "ctrl_def.generate"),
            ("CTRLDEF_OT_generate", "ctrl_def.generate"),
        ),
        icon="CONSTRAINT_BONE",
    ),
    _SiblingSpec(
        key="ACTD",
        label_key="synergy.actd",
        addon_ids=("auto_copy_transforms_def", "actd"),
        op_candidates=(
            ("ACTD_OT_apply_transforms", "actd.apply_transforms"),
            ("ACTD_OT_apply", "actd.apply_transforms"),
        ),
        icon="CONSTRAINT",
    ),
    _SiblingSpec(
        key="IUV",
        label_key="synergy.iuv",
        addon_ids=("intelligent_uv", "iuv"),
        op_candidates=(
            ("INTELLIGENT_UV_OT_check", "intelligent_uv.check"),
            ("IntelligentUV_OT_Check", "intelligent_uv.check"),
            ("INTELLIGENT_UV_OT_run", "intelligent_uv.run"),
            ("IntelligentUV_OT_Run", "intelligent_uv.run"),
        ),
        icon="UV",
    ),
    _SiblingSpec(
        key="FLEXFORGE",
        label_key="synergy.flexforge",
        addon_ids=("flexforge",),
        op_candidates=(("FLEXFORGE_OT_apply_full_body", "flexforge.apply_full_body"),),
        icon="BONE_DATA",
    ),
)

_DEFAULT_LABELS: dict[str, str] = {
    "synergy.ctrl_def": "CTRL_DEF Auto-Rig",
    "synergy.actd": "ACTD Constraints",
    "synergy.iuv": "IntelligentUV Check",
    "synergy.flexforge": "FlexForge Muscles",
}


def _tr(key: str, default: str = "") -> str:
    try:
        from .cageskin_i18n import tr

        val = tr(key)
        if val != key or not default:
            return val
    except ImportError:
        pass
    return default or _DEFAULT_LABELS.get(key, key)


def _format_msg(key: str, default: str, **kwargs: str) -> str:
    tpl = _tr(key, default)
    try:
        return tpl.format(**kwargs)
    except Exception:
        return default.format(**kwargs)


def _read_active_addon_keys() -> tuple[str, ...]:
    try:
        addons = bpy.context.preferences.addons
        return tuple(str(k) for k in addons.keys())
    except (AttributeError, RuntimeError, ReferenceError):
        return ()


def _matches_addon_id(active_keys_lower: tuple[str, ...], candidates: tuple[str, ...]) -> bool:
    for key in active_keys_lower:
        for cid in candidates:
            cid_low = cid.lower()
            if key == cid_low or key.endswith(f".{cid_low}"):
                return True
    return False


def sibling_label_keys() -> tuple[str, ...]:
    """i18n label keys of every supported sibling add-on (footer button labels)."""
    return tuple(spec.label_key for spec in _SIBLING_SPECS)


def _namespace_ops(namespace: str) -> frozenset[str]:
    """Operator names registered in a `bpy.ops` namespace (empty when unknown)."""
    if not namespace:
        return frozenset()
    try:
        return frozenset(dir(getattr(bpy.ops, namespace)))
    except (AttributeError, TypeError, RuntimeError):
        return frozenset()


def operator_available(op_idname: str) -> bool:
    """True when `namespace.operator` is really registered (bpy.ops stubs never raise)."""
    namespace, _, op_name = (op_idname or "").strip().partition(".")
    if not namespace or not op_name:
        return False
    return op_name in _namespace_ops(namespace)


def detect_sibling_addons(
    active_addon_keys: Optional[Iterable[str]] = None,
) -> dict[str, SiblingStatus]:
    if active_addon_keys is None:
        raw_keys = _read_active_addon_keys()
    else:
        raw_keys = tuple(str(k) for k in active_addon_keys)

    active_keys_lower = tuple(k.strip().lower() for k in raw_keys if str(k).strip())
    results: dict[str, SiblingStatus] = {}

    for spec in _SIBLING_SPECS:
        addon_active = _matches_addon_id(active_keys_lower, spec.addon_ids)
        resolved_op = spec.op_candidates[0][1]
        op_available = False
        for op_cls_name, op_idname in spec.op_candidates:
            # `bpy.types` only exposes Python-registered operator classes, so a sibling
            # whose class name differs must still be found through its `bpy.ops` namespace.
            if hasattr(bpy.types, op_cls_name) or operator_available(op_idname):
                resolved_op = op_idname
                op_available = True
                break

        results[spec.key] = SiblingStatus(
            key=spec.key,
            label_key=spec.label_key,
            installed=bool(addon_active and op_available),
            op_idname=resolved_op,
            icon=spec.icon,
            addon_active=addon_active,
            op_available=op_available,
        )

    return results


def _resolve_targets(
    context: bpy.types.Context,
    mesh_obj: Optional[bpy.types.Object],
    arm_obj: Optional[bpy.types.Object],
) -> tuple[Optional[bpy.types.Object], Optional[bpy.types.Object]]:
    scene = getattr(context, "scene", None)
    props = getattr(scene, "cageskin", None) if scene is not None else None
    active_obj = getattr(context, "active_object", None)
    selected = list(getattr(context, "selected_objects", ()))

    if mesh_obj is None and props is not None:
        mesh_obj = getattr(props, "target_mesh", None)
    if mesh_obj is None:
        if active_obj is not None and getattr(active_obj, "type", None) == "MESH":
            mesh_obj = active_obj
        else:
            for obj in selected:
                if getattr(obj, "type", None) == "MESH":
                    mesh_obj = obj
                    break

    if arm_obj is None and props is not None:
        arm_obj = getattr(props, "target_armature", None)
    if arm_obj is None:
        if active_obj is not None and getattr(active_obj, "type", None) == "ARMATURE":
            arm_obj = active_obj
        else:
            for obj in selected:
                if getattr(obj, "type", None) == "ARMATURE":
                    arm_obj = obj
                    break
        if arm_obj is None and mesh_obj is not None:
            for mod in getattr(mesh_obj, "modifiers", ()):
                if getattr(mod, "type", None) == "ARMATURE" and getattr(mod, "object", None) is not None:
                    arm_obj = mod.object
                    break

    return mesh_obj, arm_obj


def _set_active_and_selection(
    context: bpy.types.Context,
    active_obj: bpy.types.Object,
    extra_select: Optional[bpy.types.Object] = None,
    mode: str = "OBJECT",
) -> None:
    view_layer = getattr(context, "view_layer", None)
    cur_active = view_layer.objects.active if view_layer is not None else getattr(context, "active_object", None)
    if cur_active is not None and getattr(cur_active, "mode", "OBJECT") != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    for obj in list(getattr(context, "selected_objects", ())):
        try:
            obj.select_set(False)
        except Exception:
            pass

    active_obj.select_set(True)
    if extra_select is not None and extra_select != active_obj:
        extra_select.select_set(True)

    if view_layer is not None:
        view_layer.objects.active = active_obj

    if mode != "OBJECT":
        bpy.ops.object.mode_set(mode=mode)


def handoff_to_sibling(
    context: bpy.types.Context,
    target: str,
    mesh_obj: Optional[bpy.types.Object] = None,
    arm_obj: Optional[bpy.types.Object] = None,
) -> tuple[bool, str]:
    target_key = (target or "").strip().upper()
    statuses = detect_sibling_addons()
    if target_key not in statuses:
        return (
            False,
            _format_msg("msg.synergy_unknown", "Unknown synergy target: {target}", target=target_key),
        )

    status = statuses[target_key]
    if not status.installed:
        return (
            False,
            _format_msg("msg.synergy_unavailable", "Add-on unavailable: {target}", target=target_key),
        )

    mesh_obj, arm_obj = _resolve_targets(context, mesh_obj, arm_obj)

    if target_key in ("ACTD", "CTRL_DEF", "FLEXFORGE") and (
        arm_obj is None or getattr(arm_obj, "type", None) != "ARMATURE"
    ):
        return (False, _tr("msg.no_armature", "Select or assign a target Armature object."))
    if target_key == "IUV" and (mesh_obj is None or getattr(mesh_obj, "type", None) != "MESH"):
        return (False, _tr("msg.no_mesh", "Select or assign a target Mesh object."))

    view_layer = getattr(context, "view_layer", None)
    prev_active = view_layer.objects.active if view_layer is not None else getattr(context, "active_object", None)
    prev_mode = getattr(prev_active, "mode", "OBJECT") if prev_active is not None else "OBJECT"
    prev_selected = list(getattr(context, "selected_objects", ()))

    try:
        if target_key == "ACTD":
            assert arm_obj is not None
            _set_active_and_selection(context, arm_obj, mode="POSE")
        elif target_key == "CTRL_DEF":
            assert arm_obj is not None
            _set_active_and_selection(context, arm_obj, mode="OBJECT")
        elif target_key == "IUV":
            assert mesh_obj is not None
            _set_active_and_selection(context, mesh_obj, mode="OBJECT")
        elif target_key == "FLEXFORGE":
            assert arm_obj is not None
            _set_active_and_selection(context, arm_obj, extra_select=mesh_obj, mode="OBJECT")

        ns, op_name = status.op_idname.split(".", 1)
        op_mod = getattr(bpy.ops, ns, None)
        op_fn = getattr(op_mod, op_name, None) if op_mod is not None else None
        if op_fn is None:
            return (
                False,
                _format_msg("msg.synergy_unavailable", "Add-on unavailable: {target}", target=target_key),
            )

        if hasattr(op_fn, "poll") and not op_fn.poll():
            return (
                False,
                _format_msg(
                    "msg.synergy_poll_failed",
                    "Cannot run {op} in current context.",
                    op=status.op_idname,
                ),
            )

        op_res = op_fn()
        if isinstance(op_res, set) and "CANCELLED" in op_res and "FINISHED" not in op_res:
            return (
                False,
                _format_msg("msg.synergy_failed", "Handoff cancelled: {target}", target=target_key),
            )
        return (
            True,
            _format_msg("msg.synergy_ok", "Handoff OK: {target}", target=target_key),
        )
    except Exception as exc:
        return (False, f"{status.op_idname}: {exc}")
    finally:
        try:
            cur_active = (
                view_layer.objects.active
                if view_layer is not None
                else getattr(context, "active_object", None)
            )
            if cur_active is not None and getattr(cur_active, "mode", "OBJECT") != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass
        try:
            for obj in list(getattr(context, "selected_objects", ())):
                try:
                    obj.select_set(False)
                except Exception:
                    pass
            for obj in prev_selected:
                if obj is not None and getattr(obj, "name", None) in bpy.data.objects:
                    try:
                        obj.select_set(True)
                    except Exception:
                        pass
            if (
                view_layer is not None
                and prev_active is not None
                and getattr(prev_active, "name", None) in bpy.data.objects
            ):
                view_layer.objects.active = prev_active
                if prev_mode != "OBJECT":
                    bpy.ops.object.mode_set(mode=prev_mode)
        except Exception:
            pass
