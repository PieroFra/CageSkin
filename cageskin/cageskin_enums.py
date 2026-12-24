"""Localized enum item lists for the CageSkin property group.

`EnumProperty` labels are static strings in the property definition, so every
translatable enum resolves its items through these callables instead: Blender
calls the callable on each draw, which keeps the displayed labels in sync with
the active UI language while the identifiers (`AUTO`, `AVERAGE`, ...) stay
untouched for presets, saved scenes and the operator code.
"""

from __future__ import annotations

from typing import Optional

from .cageskin_i18n import tr

# (identifier, label key, description key) - identifiers must never change.
_RIGID_ISLAND_SPECS: tuple[tuple[str, str, str], ...] = (
    ("AUTO", "enum.rigid.auto", "desc.enum.rigid.auto"),
    ("ALL_SECONDARY", "enum.rigid.secondary", "desc.enum.rigid.secondary"),
    ("OFF", "enum.rigid.off", "desc.enum.rigid.off"),
)

_MIRROR_MODE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("CHECK", "enum.mirror.check", "desc.enum.mirror.check"),
    ("AVERAGE", "enum.mirror.average", "desc.enum.mirror.average"),
    ("L_TO_R", "enum.mirror.l_to_r", "desc.enum.mirror.l_to_r"),
    ("R_TO_L", "enum.mirror.r_to_l", "desc.enum.mirror.r_to_l"),
)

# Blender keeps raw pointers into the returned item list, so each distinct list
# must outlive the draw call (same guard as cageskin_presets).
_ENUM_ITEMS_CACHE: dict[tuple[tuple[str, str, str], ...], list[tuple[str, str, str]]] = {}


def _build_items(
    specs: tuple[tuple[str, str, str], ...],
    lang: Optional[str] = None,
) -> list[tuple[str, str, str]]:
    items = [(ident, tr(label_key, lang), tr(desc_key, lang)) for ident, label_key, desc_key in specs]
    cache_key = tuple(items)
    cached = _ENUM_ITEMS_CACHE.get(cache_key)
    if cached is None:
        cached = list(items)
        _ENUM_ITEMS_CACHE[cache_key] = cached
    return cached


def rigid_island_enum_items(_self=None, _context=None) -> list[tuple[str, str, str]]:
    """Localized items for `CAGESKIN_Properties.rigid_island_mode`."""
    return _build_items(_RIGID_ISLAND_SPECS)


def mirror_mode_enum_items(_self=None, _context=None) -> list[tuple[str, str, str]]:
    """Localized items for `CAGESKIN_Properties.mirror_mode`."""
    return _build_items(_MIRROR_MODE_SPECS)
