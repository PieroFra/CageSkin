"""Bilingual EN/IT localization helpers for CageSkin."""

from __future__ import annotations

from typing import Optional

import bpy

_I18N: dict[str, dict[str, str]] = {
    "en": {
        # Panel & Sections
        "panel.label": "CageSkin",
        "sec.preset": "Source Preset",
        "sec.targets": "Targets",
        "sec.audit": "1. Audit",
        "sec.clean": "2. Clean (Keep UVs)",
        "sec.skin": "3. Proxy Skin & QA",
        "sec.pose_qa": "4. Pose QA & Smooth",
        "sec.synergy": "Suite Synergy",
        # Properties (short labels for Sidebar width safety)
        "prop.ui_language": "Language",
        "prop.source_preset": "Preset",
        "prop.target_mesh": "Mesh",
        "prop.target_armature": "Armature",
        "prop.remove_dust": "Remove Dust Shells",
        "prop.protect_small_parts": "Protect Small Parts",
        "prop.remove_zero_area": "Remove Zero-Area",
        "prop.recalc_normals": "Recalculate Normals",
        "prop.merge_distance": "Merge Dist",
        "prop.voxel_resolution": "Proxy Res",
        "prop.max_influences": "Max Weights",
        "prop.rigid_island_mode": "Rigid Islands",
        "prop.anti_bleed": "Anti-Bleed Guard",
        "prop.high_density_mode": "High-Density Fast",
        "prop.overwrite_weights": "Overwrite Weights",
        "prop.parent_to_armature": "Parent Armature",
        "prop.spike_threshold": "Spike Limit",
        "prop.smooth_iterations": "Smooth Steps",
        "prop.smooth_factor": "Smooth Factor",
        "prop.mirror_mode": "Symmetry",
        # Enum items (matched to cageskin_enums.py keys)
        "enum.rigid.auto": "Auto Accessories",
        "enum.rigid.secondary": "All Secondary Rigid",
        "enum.rigid.off": "Off (All Soft)",
        "desc.enum.rigid.auto": "Bind detached rigid accessories uniformly (1.0) to nearest bone",
        "desc.enum.rigid.secondary": "Bind all non-main islands uniformly (1.0) to nearest bone",
        "desc.enum.rigid.off": "Skin all islands softly",
        "enum.mirror.check": "Check Only",
        "enum.mirror.average": "Average L/R",
        "enum.mirror.l_to_r": "Copy +X to -X",
        "enum.mirror.r_to_l": "Copy -X to +X",
        "desc.enum.mirror.check": "Inspect L/R weight asymmetry without modifying weights",
        "desc.enum.mirror.average": "Average mirrored L/R weights across symmetric vertices",
        "desc.enum.mirror.l_to_r": "Copy left (+X) weights onto right (-X) vertices",
        "desc.enum.mirror.r_to_l": "Copy right (-X) weights onto left (+X) vertices",
        # Risk levels (canonical English labels reported by the audit)
        "risk.high": "HIGH (Bone Heat likely fails - use CageSkin Proxy)",
        "risk.medium": "MEDIUM (Scale/density warning - CageSkin recommended)",
        "risk.low": "LOW (Clean manifold mesh)",
        # Audit summary lines (matched to cageskin_audit.py to_summary_lines)
        "sum.verts_faces": "Verts: {verts} | Faces: {faces}",
        "sum.nonmanifold": "Non-manifold edges: {edges} | Zero-area: {zero}",
        "sum.islands": "Islands: {islands} (dust: {dust}, {dust_faces} faces)",
        "sum.uv_materials": "UV layers: {uv} | Materials: {mats}",
        "sum.risk": "Risk: {risk}",
        "sum.protected": "Protected parts: {protected} | Rigid accessories: {rigid}",
        "sum.transforms": "Unapplied transforms: {flags}",
        "sum.bones": "Deform bones: {bones} (outside bbox: {outside})",
        # Presets (matched to cageskin_presets.py keys)
        "preset.hunyuan_rodin": "Hunyuan / Rodin Static",
        "preset.meshy_tripo": "Meshy / Tripo Character",
        "preset.high_density": "High-Density Sculpt (150k+)",
        "tip.preset.hunyuan_rodin": "High-detail single/static AI mesh preset (voxel_resolution=72, rigid_island_mode=OFF)",
        "tip.preset.meshy_tripo": "Balanced character preset with auto rigid accessory binding (voxel_resolution=64)",
        "tip.preset.high_density": "Chunked BVHTree + numpy fast path for 100k-150k+ triangle sculpts",
        # Operators
        "op.apply_preset": "Apply Preset",
        "op.prep_and_skin": "1-Click Prep & Cage Skin",
        "op.audit_mesh": "Audit AI Mesh",
        "op.clean_mesh": "Clean Mesh (Keep UVs)",
        "op.proxy_skin": "Cage Skin",
        "op.bind_rigid_islands": "Bind Rigid",
        "op.weight_qa": "Weight QA",
        "op.pose_spike_qa": "Spike Fix",
        "op.smooth_weights": "Smooth",
        "op.symmetrize_weights": "L/R Symm",
        "op.toggle_heatmap": "Heatmap",
        "op.toggle_heatmap_on": "Heatmap On",
        # Synergy sibling buttons (matched to cageskin_synergy.py keys)
        "synergy.ctrl_def": "CTRL_DEF Rig",
        "synergy.actd": "ACTD Bind",
        "synergy.iuv": "IUV Check",
        "synergy.flexforge": "FlexForge",
        # Dynamic tooltips
        "tip.op.apply_preset": "Apply the selected 1-click CageSkin preset for AI or high-density sculpt meshes",
        "tip.op.prep_and_skin": "Run Audit, Conservative Clean, Watertight Proxy Skin, and Weight QA in one step",
        "tip.op.audit_mesh": "Inspect non-manifold edges, dust islands, UV layers, and Bone Heat risk",
        "tip.op.clean_mesh": "Remove detached dust shells and degenerate faces without altering UVs",
        "tip.op.proxy_skin": "Skin via watertight voxel proxy and transfer weights keeping UVs untouched",
        "tip.op.bind_rigid_islands": "Bind detached rigid accessories uniformly (1.0) to their nearest deform bone",
        "tip.op.weight_qa": "Rescue 0-weight orphan vertices, cap influences per vertex, and normalize",
        "tip.op.pose_spike_qa": "Run automated stress poses to detect and fix edge-stretching skinning spikes",
        "tip.op.smooth_weights": "Smooth deform weights within same physical islands preserving rigid accessories",
        "tip.op.symmetrize_weights": "Check or symmetrize L/R deform weights in armature space",
        "tip.op.toggle_heatmap": "Toggle non-destructive vertex color QA heatmap (Red=orphan, Yellow=>cap, Green=OK)",
        "tip.op.synergy_handoff": "Hand off current mesh/armature to the detected sibling add-on",
        # Error & Info Messages
        "err.no_mesh": "Select or assign a target Mesh object.",
        "err.no_armature": "Select or assign a target Armature object.",
        "err.no_deform_bones": "Armature '{name}' has no deform bones (use_deform=True).",
        "msg.no_mesh": "Select or assign a target Mesh object.",
        "msg.no_armature": "Select or assign a target Armature object.",
        "msg.no_scene_props": "CageSkin properties unavailable.",
        "msg.preset_applied": "Preset applied: {preset}",
        "msg.audit_done": "CageSkin Audit: {risk}",
        "msg.clean_done": "Cleaned: -{dust} dust ({faces} faces), kept {kept} small, -{zero} zero-area, -{loose} loose.",
        "msg.skin_done": "Skinned ({method}, proxy {faces:,}, rigid={rigid}, pruned={pruned}) | orphans={orphans} | maxW={maxw}",
        "msg.rigid_done": "Rigid bind: {islands} islands ({verts} verts) bound (1.0).",
        "msg.qa_done": "Weight QA: rescued {rescued}/{before}, orphans={after}, maxW={maxw}, norm={norm}",
        "msg.prep_done": "Done ({method}): -{dust} dust, rigid={rigid}, pruned={pruned}, orphans={orphans}, maxW={maxw}",
        "msg.pose_summary": "Pose QA ({poses} poses, {bones} bones)\nSpikes: {before} -> {after} (fixed {fixed})\nMax stretch: {s_before:.2f}x -> {s_after:.2f}x",
        "msg.pose_done": "Pose QA: spikes {before}->{after}, fixed {fixed}, stretch {s_after:.2f}x",
        "msg.smooth_summary": "Smooth: {verts} verts ({steps} steps)\nRigid skipped: {skipped} | MaxW: {maxw}",
        "msg.smooth_done": "Smoothed {verts} verts ({steps} steps, rigid={skipped}).",
        "msg.symm_summary": "Symmetry ({mode}): {pairs} pairs\nMatched: {matched} | Asym: {asym} | Mod: {mod}\nMax diff: {maxd:.4f} (mean {meand:.4f})",
        "msg.symm_done": "Symmetry ({mode}): pairs={pairs}, asym={asym}, mod={mod}, maxDiff={maxd:.4f}",
        "msg.heatmap_summary": "Heatmap: {state} ({attr})\nOrphans: {orphans} | Over-cap: {over} | Valid: {valid}",
        "msg.heatmap_done": "Heatmap {state}: orphans={orphans}, over={over}, valid={valid}",
        "msg.synergy_none": "No sibling add-ons active",
        "msg.synergy_unavailable": "Add-on unavailable: {target}",
        "msg.synergy_unknown": "Unknown synergy target: {target}",
        "msg.synergy_poll_failed": "Cannot run {op} in current context.",
        "msg.synergy_ok": "Handoff OK: {target}",
        "msg.synergy_failed": "Handoff cancelled: {target}",
        "state.on": "ON",
        "state.off": "OFF",
    },
    "it": {
        # Panel & Sections
        "panel.label": "CageSkin",
        "sec.preset": "Preset Sorgente",
        "sec.targets": "Target",
        "sec.audit": "1. Analisi",
        "sec.clean": "2. Pulizia (Tieni UV)",
        "sec.skin": "3. Skin Proxy & QA",
        "sec.pose_qa": "4. QA Posa & Smooth",
        "sec.synergy": "Sinergia Suite",
        # Properties (short labels for Sidebar width safety)
        "prop.ui_language": "Lingua",
        "prop.source_preset": "Preset",
        "prop.target_mesh": "Mesh",
        "prop.target_armature": "Armatura",
        "prop.remove_dust": "Rimuovi Polvere",
        "prop.protect_small_parts": "Proteggi Parti Piccole",
        "prop.remove_zero_area": "Rimuovi Facce Nulle",
        "prop.recalc_normals": "Ricalcola Normali",
        "prop.merge_distance": "Soglia Fusione",
        "prop.voxel_resolution": "Ris. Proxy",
        "prop.max_influences": "Max Pesi",
        "prop.rigid_island_mode": "Isole Rigide",
        "prop.anti_bleed": "Anti-Sbavatura",
        "prop.high_density_mode": "Alta Densità Rapida",
        "prop.overwrite_weights": "Sovrascrivi Pesi",
        "prop.parent_to_armature": "Collega Armatura",
        "prop.spike_threshold": "Limite Picchi",
        "prop.smooth_iterations": "Passi Smooth",
        "prop.smooth_factor": "Fattore Smooth",
        "prop.mirror_mode": "Simmetria",
        # Enum items (matched to cageskin_enums.py keys)
        "enum.rigid.auto": "Accessori Auto",
        "enum.rigid.secondary": "Tutte Secondarie",
        "enum.rigid.off": "Off (Morbido)",
        "desc.enum.rigid.auto": "Vincola gli accessori rigidi staccati in modo uniforme (1.0) all'osso più vicino",
        "desc.enum.rigid.secondary": "Vincola tutte le isole non principali in modo uniforme (1.0) all'osso più vicino",
        "desc.enum.rigid.off": "Skinna tutte le isole in modo morbido",
        "enum.mirror.check": "Solo Verifica",
        "enum.mirror.average": "Media L/R",
        "enum.mirror.l_to_r": "Copia +X a -X",
        "enum.mirror.r_to_l": "Copia -X a +X",
        "desc.enum.mirror.check": "Ispeziona l'asimmetria dei pesi L/R senza modificarli",
        "desc.enum.mirror.average": "Media i pesi L/R specchiati sui vertici simmetrici",
        "desc.enum.mirror.l_to_r": "Copia i pesi sinistri (+X) sui vertici destri (-X)",
        "desc.enum.mirror.r_to_l": "Copia i pesi destri (-X) sui vertici sinistri (+X)",
        # Risk levels (canonical English labels reported by the audit)
        "risk.high": "ALTO (Bone Heat probabilmente fallisce - usa CageSkin Proxy)",
        "risk.medium": "MEDIO (Avviso scala/densità - CageSkin consigliato)",
        "risk.low": "BASSO (Mesh manifold pulita)",
        # Audit summary lines (matched to cageskin_audit.py to_summary_lines)
        "sum.verts_faces": "Vertici: {verts} | Facce: {faces}",
        "sum.nonmanifold": "Bordi non-manifold: {edges} | Facce nulle: {zero}",
        "sum.islands": "Isole: {islands} (polvere: {dust}, {dust_faces} facce)",
        "sum.uv_materials": "Livelli UV: {uv} | Materiali: {mats}",
        "sum.risk": "Rischio: {risk}",
        "sum.protected": "Parti protette: {protected} | Accessori rigidi: {rigid}",
        "sum.transforms": "Trasformazioni non applicate: {flags}",
        "sum.bones": "Ossa deformanti: {bones} (fuori bbox: {outside})",
        # Presets (matched to cageskin_presets.py keys)
        "preset.hunyuan_rodin": "Hunyuan / Rodin Statico",
        "preset.meshy_tripo": "Meshy / Tripo Personaggio",
        "preset.high_density": "Sculpt Alta Densità (150k+)",
        "tip.preset.hunyuan_rodin": "Preset alta precisione per mesh statiche AI (voxel=72, isole rigide=OFF)",
        "tip.preset.meshy_tripo": "Preset bilanciato per personaggi con accessori rigidi automatici (voxel=64)",
        "tip.preset.high_density": "Percorso rapido BVHTree a blocchi + numpy per sculpt da 100k-150k+ triangoli",
        # Operators
        "op.apply_preset": "Applica Preset",
        "op.prep_and_skin": "Prep & Cage Skin 1-Click",
        "op.audit_mesh": "Analizza Mesh AI",
        "op.clean_mesh": "Pulisci Mesh (Tieni UV)",
        "op.proxy_skin": "Cage Skin",
        "op.bind_rigid_islands": "Vincola Rigide",
        "op.weight_qa": "QA Pesi",
        "op.pose_spike_qa": "Fix Picchi",
        "op.smooth_weights": "Leviga",
        "op.symmetrize_weights": "Simm. L/R",
        "op.toggle_heatmap": "Heatmap",
        "op.toggle_heatmap_on": "Heatmap On",
        # Synergy sibling buttons (matched to cageskin_synergy.py keys)
        "synergy.ctrl_def": "Rig CTRL_DEF",
        "synergy.actd": "Vincola ACTD",
        "synergy.iuv": "Verifica IUV",
        "synergy.flexforge": "FlexForge",
        # Dynamic tooltips
        "tip.op.apply_preset": "Applica i parametri del preset sorgente AI selezionato",
        "tip.op.prep_and_skin": "Esegue Analisi, Pulizia conservativa, Skin Proxy stagno e QA Pesi in un passo",
        "tip.op.audit_mesh": "Ispeziona bordi non-manifold, isole polvere, livelli UV e rischio Bone Heat",
        "tip.op.clean_mesh": "Rimuove gusci polvere staccati e facce degenerate senza alterare le UV",
        "tip.op.proxy_skin": "Skinning tramite proxy voxel stagno e trasferimento pesi preservando le UV",
        "tip.op.bind_rigid_islands": "Vincola accessori rigidi staccati (1.0) all'osso deformante più vicino",
        "tip.op.weight_qa": "Recupera vertici orfani (peso 0), limita le influenze per vertice e normalizza",
        "tip.op.pose_spike_qa": "Esegue pose di stress per rilevare e correggere picchi da stretching",
        "tip.op.smooth_weights": "Leviga i pesi dentro le stesse isole fisiche preservando gli accessori rigidi",
        "tip.op.symmetrize_weights": "Verifica o simmetrizza i pesi L/R nello spazio dell'armatura",
        "tip.op.toggle_heatmap": "Attiva/disattiva heatmap QA non distruttiva (Rosso=orfano, Giallo=>limite, Verde=OK)",
        "tip.op.synergy_handoff": "Passa mesh/armatura correnti all'addon della suite rilevato",
        # Error & Info Messages
        "err.no_mesh": "Seleziona o assegna un oggetto Mesh.",
        "err.no_armature": "Seleziona o assegna un oggetto Armatura.",
        "err.no_deform_bones": "L'armatura '{name}' non ha bone deformanti (use_deform=True).",
        "msg.no_mesh": "Seleziona o assegna un oggetto Mesh.",
        "msg.no_armature": "Seleziona o assegna un oggetto Armatura.",
        "msg.no_scene_props": "Proprietà CageSkin non disponibili.",
        "msg.preset_applied": "Preset applicato: {preset}",
        "msg.audit_done": "Analisi CageSkin: {risk}",
        "msg.clean_done": "Pulizia: -{dust} polvere ({faces} facce), {kept} piccole protette, -{zero} nulle, -{loose} isolati.",
        "msg.skin_done": "Skinnato ({method}, proxy {faces:,}, rigide={rigid}, potati={pruned}) | orfani={orphans} | maxW={maxw}",
        "msg.rigid_done": "Vincolo rigido: {islands} isole ({verts} vertici) al 100%.",
        "msg.qa_done": "QA Pesi: recuperati {rescued}/{before}, orfani={after}, maxW={maxw}, norm={norm}",
        "msg.prep_done": "Fatto ({method}): -{dust} polvere, rigide={rigid}, potati={pruned}, orfani={orphans}, maxW={maxw}",
        "msg.pose_summary": "QA Posa ({poses} pose, {bones} bone)\nPicchi: {before} -> {after} (corretti {fixed})\nStretch max: {s_before:.2f}x -> {s_after:.2f}x",
        "msg.pose_done": "QA Posa: picchi {before}->{after}, corretti {fixed}, stretch {s_after:.2f}x",
        "msg.smooth_summary": "Smooth: {verts} vertici ({steps} passi)\nRigide saltate: {skipped} | MaxW: {maxw}",
        "msg.smooth_done": "Levigati {verts} vertici ({steps} passi, rigide={skipped}).",
        "msg.symm_summary": "Simmetria ({mode}): {pairs} coppie\nAbbinati: {matched} | Asimm: {asym} | Mod: {mod}\nDiff max: {maxd:.4f} (media {meand:.4f})",
        "msg.symm_done": "Simmetria ({mode}): coppie={pairs}, asimm={asym}, mod={mod}, maxDiff={maxd:.4f}",
        "msg.heatmap_summary": "Heatmap: {state} ({attr})\nOrfani: {orphans} | Oltre limite: {over} | Validi: {valid}",
        "msg.heatmap_done": "Heatmap {state}: orfani={orphans}, oltre={over}, validi={valid}",
        "msg.synergy_none": "Nessun addon suite attivo",
        "msg.synergy_unavailable": "Addon non disponibile: {target}",
        "msg.synergy_unknown": "Target sinergia sconosciuto: {target}",
        "msg.synergy_poll_failed": "Impossibile eseguire {op} nel contesto attuale.",
        "msg.synergy_ok": "Inviato a {target}.",
        "msg.synergy_failed": "Invio annullato: {target}",
        "state.on": "ON",
        "state.off": "OFF",
    },
}


def resolve_language(lang: Optional[str] = None) -> str:
    """Resolve active UI language ('en' or 'it') safely across _RestrictContext."""
    if lang is not None:
        norm = str(lang).strip().lower()
        if norm in ("en", "it"):
            return norm
        if norm.startswith("it"):
            return "it"
        if norm.startswith("en"):
            return "en"

    try:
        scene = getattr(bpy.context, "scene", None)
        props = getattr(scene, "cageskin", None) if scene is not None else None
        ui_lang = getattr(props, "ui_language", None)
        if ui_lang == "IT":
            return "it"
        if ui_lang == "EN":
            return "en"
    except (AttributeError, RuntimeError, ReferenceError):
        pass

    try:
        prefs = getattr(bpy.context, "preferences", None)
        view = getattr(prefs, "view", None) if prefs is not None else None
        view_lang = str(getattr(view, "language", "") or "").lower()
        if view_lang.startswith("it"):
            return "it"
        if view_lang.startswith("en"):
            return "en"
    except (AttributeError, RuntimeError, ReferenceError):
        pass

    try:
        locale = str(getattr(bpy.app.translations, "locale", "") or "").lower()
        if locale.startswith("it"):
            return "it"
    except (AttributeError, RuntimeError, ReferenceError):
        pass

    return "en"


def tr(key: str, lang: Optional[str] = None) -> str:
    """Return localized string for `key` in resolved language (falls back to EN, then key)."""
    resolved = resolve_language(lang)
    table = _I18N.get(resolved, _I18N["en"])
    if key in table:
        return table[key]
    return _I18N["en"].get(key, key)


def has_key(key: str, lang: Optional[str] = None) -> bool:
    """True when `key` is present in the dictionary for the resolved (or forced) language."""
    resolved = resolve_language(lang)
    return key in _I18N.get(resolved, _I18N["en"])


def available_keys(lang: Optional[str] = None) -> tuple[str, ...]:
    """Sorted dictionary keys for the resolved (or forced) language."""
    resolved = resolve_language(lang)
    return tuple(sorted(_I18N.get(resolved, _I18N["en"]).keys()))


def dictionaries() -> dict[str, dict[str, str]]:
    """Read-only view of the raw EN/IT tables (used by the i18n parity checks)."""
    return {lang: dict(table) for lang, table in _I18N.items()}


def missing_translation_keys() -> dict[str, list[str]]:
    """Keys missing per language relative to the union of all languages."""
    all_keys = {key for table in _I18N.values() for key in table}
    return {
        lang: sorted(all_keys - set(table.keys())) for lang, table in _I18N.items()
    }


# Canonical audit risk levels (always English in `MeshAuditReport.bone_heat_risk`).
_RISK_KEYS: dict[str, str] = {
    "HIGH": "risk.high",
    "MEDIUM": "risk.medium",
    "LOW": "risk.low",
}


def localized_risk(risk: str, lang: Optional[str] = None) -> str:
    """Localized display text for a canonical `bone_heat_risk` value (unknown = unchanged)."""
    level = str(risk).split(" ", 1)[0].strip().upper()
    key = _RISK_KEYS.get(level)
    if key is None:
        return risk
    return tr(key, lang)


def format_message(key: str, lang: Optional[str] = None, **kwargs: object) -> str:
    """Localized message with `str.format` substitution and an English fallback on error."""
    template = tr(key, lang)
    try:
        return template.format(**kwargs)
    except (KeyError, IndexError, ValueError):
        return _I18N["en"].get(key, key).format(**kwargs)

