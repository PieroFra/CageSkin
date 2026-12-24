"""Regression suite for the v0.4.0 GUI-gate discrepancies fixed in v1.0.0.

Covers (one test per gate finding, each one fails on the v0.4.0 code):
1. `MeshAuditReport.to_summary_lines` is localized in IT, EN tokens unchanged
2. `rigid_island_mode` / `mirror_mode` enum labels are localized, identifiers frozen
3. The heatmap writes its own summary and never clobbers `last_pose_qa_summary`
4. `cageskin.audit_mesh` updates `last_status` like every other operator
5. i18n parity (key sets + `str.format` placeholders) for the new keys
6. `ui_probe` stays `flagged=0` in EN and IT
7. `tests/_run_all.sh` covers every suite, including the v0.4 presets/i18n one

Run with:
    blender --factory-startup --background --python-exit-code 1 --python tests/test_cageskin_v10_gate_fixes.py
"""

from __future__ import annotations

import inspect
import os
import sys

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cageskin  # noqa: E402
from cageskin import cageskin_enums, cageskin_i18n, cageskin_ui  # noqa: E402
from cageskin.cageskin_audit import audit_mesh  # noqa: E402
from cageskin.cageskin_i18n import dictionaries, format_message, localized_risk, tr  # noqa: E402
from cageskin.cageskin_presets import apply_source_preset  # noqa: E402
from cageskin.cageskin_proxy_skin import proxy_skin_mesh  # noqa: E402
from cageskin.cageskin_ui import CAGESKIN_PT_main  # noqa: E402
from cageskin.cageskin_weight_qa import inspect_weights  # noqa: E402

PASSED = 0
FAILED = 0

# Canonical English tokens asserted by the v0.1 suite (`test_cageskin_mvp.py`).
V01_SUMMARY_TOKENS = (
    "Verts:",
    "Non-manifold edges:",
    "Islands:",
    "UV layers:",
    "Risk:",
)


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


def _new_object(name: str, mesh: bpy.types.Mesh) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_rig(name: str = "GateRig") -> bpy.types.Object:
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
        ("DEF_Thigh.L", (0.12, 0.0, 0.78), (0.12, 0.0, 0.10), "DEF_Hips"),
        ("DEF_Thigh.R", (-0.12, 0.0, 0.78), (-0.12, 0.0, 0.10), "DEF_Hips"),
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


def make_character_mesh(name: str = "GateMesh", with_defects: bool = True) -> bpy.types.Object:
    """Multi-part synthetic AI-style character: body, head, limbs, dust shell."""
    mesh = bpy.data.meshes.new(f"{name}_Data")
    obj = _new_object(name, mesh)
    bm = bmesh.new()

    def _add_sphere(center: Vector, radius: float, scale_z: float = 1.0) -> None:
        res = bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=radius)
        for vert in res["verts"]:
            vert.co.z = vert.co.z * scale_z
            vert.co += center

    _add_sphere(Vector((0.0, 0.0, 1.22)), 0.22, 1.7)      # torso
    _add_sphere(Vector((0.0, 0.0, 1.72)), 0.16)            # head
    _add_sphere(Vector((0.36, 0.0, 1.38)), 0.10, 3.0)      # left arm
    _add_sphere(Vector((-0.36, 0.0, 1.38)), 0.10, 3.0)     # right arm
    _add_sphere(Vector((0.12, 0.0, 0.44)), 0.10, 3.4)      # left leg
    _add_sphere(Vector((-0.12, 0.0, 0.44)), 0.10, 3.4)     # right leg
    if with_defects:
        _add_sphere(Vector((1.30, 0.0, 0.05)), 0.03)       # detached dust shell

    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (co.x * 0.5 + 0.5, co.z * 0.5)
    if with_defects:
        # Open boundary -> non-manifold edges -> audit Risk HIGH.
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[0]], context="FACES_ONLY")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    mesh.materials.append(bpy.data.materials.new("GateMat"))
    return obj


def _enum_items(prop_name: str) -> list[tuple[str, str]]:
    """Labels Blender draws for a dynamic enum.

    `EnumProperty.items` is a callable here (that is what makes the labels
    translatable), and Blender does not materialize `enum_items` for dynamic
    enumerators in background mode, so the callable is the source of truth -
    exactly what the panel dropdown renders.
    """
    builder = {
        "rigid_island_mode": cageskin_enums.rigid_island_enum_items,
        "mirror_mode": cageskin_enums.mirror_mode_enum_items,
    }[prop_name]
    return [(ident, label) for ident, label, _desc in builder()]


def _placeholders(template: str) -> set[str]:
    out: set[str] = set()
    depth = 0
    current = ""
    for char in template:
        if char == "{":
            depth += 1
            current = ""
        elif char == "}" and depth:
            depth -= 1
            out.add(current.split(":")[0].strip())
        elif depth:
            current += char
    return out


# ---------------------------------------------------------------------------
# 1. Audit summary localization
# ---------------------------------------------------------------------------


def test_1_audit_summary_localization() -> None:
    print("1. Audit summary localization (EN verbatim, IT translated)", flush=True)
    reset_scene()
    arm = make_rig()
    mesh_obj = make_character_mesh()
    props = bpy.context.scene.cageskin
    props.target_mesh = mesh_obj
    props.target_armature = arm

    report = audit_mesh(mesh_obj, armature_obj=arm)
    summary_en = "\n".join(report.to_summary_lines("en"))
    summary_it = "\n".join(report.to_summary_lines("it"))
    print(f"    [INFO] EN summary: {summary_en!r}")
    print(f"    [INFO] IT summary: {summary_it!r}")

    check("audit report still flags HIGH risk", report.bone_heat_risk.startswith("HIGH"), report.bone_heat_risk)
    check(
        "EN summary keeps every v0.1 token verbatim",
        all(token in summary_en for token in V01_SUMMARY_TOKENS),
        summary_en,
    )
    check(
        "EN risk line keeps the canonical English risk label",
        f"Risk: {report.bone_heat_risk}" in summary_en,
        summary_en,
    )
    check(
        "IT summary is fully translated",
        "Vertici:" in summary_it
        and "Rischio:" in summary_it
        and "Bordi non-manifold:" in summary_it
        and "Verts:" not in summary_it
        and "Risk:" not in summary_it,
        summary_it,
    )
    check(
        "IT risk line shows the localized risk level",
        "Rischio: ALTO" in summary_it and "ALTO (Bone Heat" in summary_it,
        summary_it,
    )
    check(
        "summary has no unresolved placeholders in EN or IT",
        "{" not in summary_en and "{" not in summary_it,
        f"{summary_en!r} / {summary_it!r}",
    )
    check(
        "localized_risk() maps every canonical level and keeps unknown ones",
        localized_risk("HIGH (x)", "it").startswith("ALTO")
        and localized_risk("MEDIUM (x)", "it").startswith("MEDIO")
        and localized_risk("LOW (x)", "it").startswith("BASSO")
        and localized_risk("custom", "it") == "custom",
        f"{localized_risk('HIGH (x)', 'it')!r}",
    )

    # Operator path: props.ui_language drives the stored summary.
    props.ui_language = "IT"
    bpy.ops.cageskin.audit_mesh()
    check(
        "audit operator stores the Italian summary when ui_language=IT",
        "Vertici:" in props.last_audit_summary and "Rischio:" in props.last_audit_summary,
        props.last_audit_summary,
    )
    props.ui_language = "EN"
    bpy.ops.cageskin.audit_mesh()
    check(
        "audit operator stores the English summary when ui_language=EN",
        "Verts:" in props.last_audit_summary and "Risk:" in props.last_audit_summary,
        props.last_audit_summary,
    )
    props.ui_language = "AUTO"


# ---------------------------------------------------------------------------
# 2. Enum label localization
# ---------------------------------------------------------------------------


def test_2_enum_label_localization() -> None:
    print("2. Enum labels localized in IT, identifiers frozen", flush=True)
    reset_scene()
    props = bpy.context.scene.cageskin

    expected = {
        "rigid_island_mode": {
            "ids": ["AUTO", "ALL_SECONDARY", "OFF"],
            "en": ["Auto Accessories", "All Secondary Rigid", "Off (All Soft)"],
            "it": ["Accessori Auto", "Tutte Secondarie", "Off (Morbido)"],
        },
        "mirror_mode": {
            "ids": ["CHECK", "AVERAGE", "L_TO_R", "R_TO_L"],
            "en": ["Check Only", "Average L/R", "Copy +X to -X", "Copy -X to +X"],
            "it": ["Solo Verifica", "Media L/R", "Copia +X a -X", "Copia -X a +X"],
        },
    }

    for prop_name, spec in expected.items():
        props.ui_language = "EN"
        items_en = _enum_items(prop_name)
        props.ui_language = "IT"
        items_it = _enum_items(prop_name)
        print(f"    [INFO] {prop_name} EN={items_en} IT={items_it}")
        check(
            f"{prop_name} identifiers unchanged after localization",
            [ident for ident, _ in items_en] == spec["ids"]
            and [ident for ident, _ in items_it] == spec["ids"],
            f"{[i for i, _ in items_en]} / {[i for i, _ in items_it]}",
        )
        check(
            f"{prop_name} EN labels unchanged (v0.4 parity)",
            [label for _, label in items_en] == spec["en"],
            str([label for _, label in items_en]),
        )
        check(
            f"{prop_name} IT labels translated",
            [label for _, label in items_it] == spec["it"],
            str([label for _, label in items_it]),
        )
        widest_en = max(cageskin_ui._measure_text(label) for _, label in items_en)
        widest_it = max(cageskin_ui._measure_text(label) for _, label in items_it)
        check(
            f"{prop_name} IT labels are not wider than the widest EN label",
            widest_it <= widest_en,
            f"{widest_it} > {widest_en}",
        )

    # Dynamic enum callables resolve per language and keep a live list for Blender.
    check(
        "enum item callables translate per language",
        cageskin_enums.rigid_island_enum_items()[0][1] == tr("enum.rigid.auto")
        and cageskin_enums.mirror_mode_enum_items()[1][1] == tr("enum.mirror.average"),
        str(cageskin_enums.rigid_island_enum_items()),
    )
    props.ui_language = "EN"
    first = cageskin_enums.rigid_island_enum_items()
    check(
        "dynamic enum item list is cached (stable pointers for Blender)",
        cageskin_enums.rigid_island_enum_items() is first,
    )

    # Defaults and preset writes still address identifiers, not labels.
    reset_scene()
    props = bpy.context.scene.cageskin
    check(
        "enum defaults survive the switch to callable items",
        props.rigid_island_mode == "AUTO" and props.mirror_mode == "AVERAGE",
        f"{props.rigid_island_mode!r} / {props.mirror_mode!r}",
    )
    # RNA-level proof that the identifiers (not the labels) back the property.
    for prop_name, identifiers in (
        ("rigid_island_mode", expected["rigid_island_mode"]["ids"]),
        ("mirror_mode", expected["mirror_mode"]["ids"]),
    ):
        assignable = []
        for ident in identifiers:
            try:
                setattr(props, prop_name, ident)
                assignable.append(getattr(props, prop_name) == ident)
            except (TypeError, ValueError):
                assignable.append(False)
        check(
            f"{prop_name} accepts every documented identifier through RNA",
            all(assignable),
            str(assignable),
        )
        rejected = False
        try:
            setattr(props, prop_name, "Renamed_Label_Should_Fail")
        except (TypeError, ValueError):
            rejected = True
        check(f"{prop_name} rejects unknown identifiers", rejected)
    props.rigid_island_mode = "AUTO"
    props.mirror_mode = "AVERAGE"

    apply_source_preset(props, "HUNYUAN_RODIN")
    check(
        "preset still writes rigid_island_mode=OFF by identifier",
        props.rigid_island_mode == "OFF",
        props.rigid_island_mode,
    )
    props.ui_language = "AUTO"


# ---------------------------------------------------------------------------
# 3. Heatmap must not clobber the Pose QA summary
# ---------------------------------------------------------------------------


class _MockOpProps:
    target: str = ""


class _MockLayout:
    def __init__(self, records: list[tuple[str, str]]) -> None:
        self._records = records
        self.scale_y = 1.0

    def box(self) -> "_MockLayout":
        return _MockLayout(self._records)

    def row(self, align: bool = False) -> "_MockLayout":
        return _MockLayout(self._records)

    def column(self, align: bool = False) -> "_MockLayout":
        return _MockLayout(self._records)

    def label(self, text: str = "", icon: str = "NONE") -> None:
        self._records.append(("label", text))

    def prop(self, data, property_name: str, text: str | None = None) -> None:
        self._records.append(("prop", text if text is not None else property_name))

    def operator(self, operator: str, text: str | None = None, icon: str = "NONE", depress: bool = False):
        self._records.append(("operator", text or operator))
        return _MockOpProps()


class _MockPanel:
    def __init__(self, layout: _MockLayout) -> None:
        self.layout = layout


POSE_SUMMARY = "Pose QA (10 poses, 13 bones)\nSpikes: 1270 -> 0 (fixed 3681)\nMax stretch: 32.16x -> 2.14x"


def test_3_heatmap_keeps_pose_qa_summary() -> None:
    print("3. Heatmap keeps its own summary (POSE QA summary preserved)", flush=True)
    reset_scene()
    arm = make_rig()
    mesh_obj = make_character_mesh("HeatmapMesh", with_defects=False)
    props = bpy.context.scene.cageskin
    props.ui_language = "EN"
    props.target_mesh = mesh_obj
    props.target_armature = arm
    proxy_skin_mesh(
        bpy.context,
        mesh_obj,
        arm,
        voxel_resolution=48,
        max_influences=4,
        rigid_island_mode="AUTO",
    )

    props.last_pose_qa_summary = POSE_SUMMARY
    ret_on = bpy.ops.cageskin.toggle_heatmap()
    heatmap_on_summary = props.last_heatmap_summary
    check("heatmap ON finished", ret_on == {"FINISHED"}, str(ret_on))
    check(
        "heatmap ON keeps last_pose_qa_summary untouched",
        props.last_pose_qa_summary == POSE_SUMMARY,
        props.last_pose_qa_summary,
    )
    check(
        "heatmap ON writes the dedicated last_heatmap_summary",
        "Heatmap: ON" in heatmap_on_summary and "Orphans:" in heatmap_on_summary,
        heatmap_on_summary,
    )

    ret_off = bpy.ops.cageskin.toggle_heatmap()
    check("heatmap OFF finished", ret_off == {"FINISHED"}, str(ret_off))
    check(
        "heatmap OFF keeps last_pose_qa_summary untouched",
        props.last_pose_qa_summary == POSE_SUMMARY,
        props.last_pose_qa_summary,
    )
    check(
        "heatmap OFF overwrites only the heatmap summary",
        "Heatmap: OFF" in props.last_heatmap_summary and "Orphans:" in props.last_heatmap_summary,
        props.last_heatmap_summary,
    )
    check(
        "heatmap still updates last_status",
        props.last_status.startswith("Heatmap OFF:") and "orphans=" in props.last_status,
        props.last_status,
    )

    # Panel shows both boxes: the Pose QA result and the heatmap state.
    records: list[tuple[str, str]] = []
    CAGESKIN_PT_main.draw(_MockPanel(_MockLayout(records)), bpy.context)
    texts = [text for _kind, text in records]
    check(
        "panel draws the preserved Pose QA result",
        "Spikes: 1270 -> 0 (fixed" in texts or any("Spikes: 1270" in t for t in texts),
        str([t for t in texts if "Spikes" in t]),
    )
    check(
        "panel draws the heatmap summary",
        any("Heatmap: OFF" in t for t in texts),
        str([t for t in texts if "Heatmap" in t]),
    )

    # Static guard: no operator other than the heatmap writes its own field.
    ops_source = inspect.getsource(cageskin.cageskin_ops)
    heatmap_start = ops_source.index("class CAGESKIN_OT_toggle_heatmap")
    heatmap_end = ops_source.index("class CAGESKIN_OT_synergy_handoff")
    heatmap_body = ops_source[heatmap_start:heatmap_end]
    check(
        "toggle_heatmap() never writes last_pose_qa_summary",
        "last_pose_qa_summary" not in heatmap_body,
        heatmap_body[:200],
    )


# ---------------------------------------------------------------------------
# 4. audit_mesh updates last_status
# ---------------------------------------------------------------------------


def test_4_audit_updates_last_status() -> None:
    print("4. cageskin.audit_mesh updates last_status", flush=True)
    reset_scene()
    arm = make_rig()
    mesh_obj = make_character_mesh("AuditStatusMesh")
    props = bpy.context.scene.cageskin
    props.ui_language = "EN"
    props.target_mesh = mesh_obj
    props.target_armature = arm

    props.last_status = ""
    ret = bpy.ops.cageskin.audit_mesh()
    status_en = props.last_status
    check("audit operator finished", ret == {"FINISHED"}, str(ret))
    check(
        "audit sets last_status with the console token 'CageSkin Audit: <risk>'",
        status_en.startswith("CageSkin Audit: HIGH"),
        status_en,
    )
    check(
        "audit status matches the localized risk detail",
        status_en == f"CageSkin Audit: {localized_risk('HIGH (x)')}",
        status_en,
    )

    props.ui_language = "IT"
    bpy.ops.cageskin.audit_mesh()
    check(
        "audit status is localized in Italian",
        props.last_status.startswith("Analisi CageSkin: ALTO"),
        props.last_status,
    )
    props.ui_language = "AUTO"

    # Every operator now writes last_status: static guard over the module.
    ops_source = inspect.getsource(cageskin.cageskin_ops)
    audit_start = ops_source.index("class CAGESKIN_OT_audit")
    audit_end = ops_source.index("class CAGESKIN_OT_clean")
    check(
        "CAGESKIN_OT_audit.execute() assigns props.last_status",
        "props.last_status = " in ops_source[audit_start:audit_end],
    )


# ---------------------------------------------------------------------------
# 5. i18n parity for the new keys
# ---------------------------------------------------------------------------


def test_5_i18n_parity_new_keys() -> None:
    print("5. i18n parity for the new gate-fix keys", flush=True)
    tables = dictionaries()
    en, it = tables["en"], tables["it"]
    check("EN/IT key sets identical after the fix", set(en) == set(it), f"diff={sorted(set(en) ^ set(it))}")
    check("dictionary grew past the v0.4 91 keys", len(en) >= 116, str(len(en)))

    new_keys = [
        key
        for key in en
        if key.startswith("sum.") or key.startswith("risk.") or key.startswith("enum.") or key.startswith("desc.enum.")
    ]
    print(f"    [INFO] {len(new_keys)} new keys, dictionary={len(en)}")
    check(
        "all 25 summary/risk/enum keys present in both languages",
        len(new_keys) == 25 and all(key in it for key in new_keys),
        str(sorted(new_keys)),
    )
    mismatch = [key for key in new_keys if _placeholders(en[key]) != _placeholders(it[key])]
    check("new keys keep identical str.format placeholders", not mismatch, str(mismatch))
    check(
        "localized strings differ from English",
        all(en[key] != it[key] for key in new_keys if key.startswith(("sum.", "risk.", "enum."))),
        str([key for key in new_keys if key.startswith(("sum.", "risk.", "enum.")) and en[key] == it[key]]),
    )

    sample = {
        "verts": "1,234",
        "faces": "2,468",
        "edges": "7,366",
        "zero": "0",
        "islands": 94,
        "dust": 0,
        "dust_faces": 0,
        "uv": 1,
        "mats": 2,
        "risk": "HIGH",
        "protected": 42,
        "rigid": 51,
        "flags": "scale",
        "bones": 67,
        "outside": 67,
    }
    failures = []
    for key in new_keys:
        for lang in ("en", "it"):
            try:
                format_message(key, lang, **sample)
            except (KeyError, IndexError, ValueError) as exc:
                failures.append(f"{lang}:{key}:{exc}")
    check("every new key formats cleanly in EN and IT", not failures, str(failures[:3]))

    wide = []
    for key in new_keys:
        for lang in ("en", "it"):
            for line in cageskin_ui._wrap_lines(tables[lang][key], width=cageskin_ui.WRAP_CHARS):
                if cageskin_ui._measure_text(line) > cageskin_ui.LABEL_BUDGET_PX:
                    wide.append(f"{lang}:{key}:{line}")
    check("new keys wrap inside the Sidebar budget", not wide, str(wide[:3]))


# ---------------------------------------------------------------------------
# 6. UI probe gate
# ---------------------------------------------------------------------------


def test_6_ui_probe_gate() -> None:
    print("6. ui_probe gate stays flagged=0 in EN and IT", flush=True)
    for lang in ("en", "it"):
        report = cageskin_ui.ui_probe_report(lang)
        print(f"    [INFO] probe {lang.upper()} flagged={report['flagged']} widest={report['widest_px']}px")
        check(f"ui_probe {lang.upper()} flagged=0", report["flagged"] == 0, str(report["flags"]))
        check(
            f"ui_probe {lang.upper()} still checks every label",
            report["checked"] == len(cageskin_ui.UI_KEYS) + len(cageskin_ui.PRESET_LABEL_KEYS),
            str(report["checked"]),
        )


# ---------------------------------------------------------------------------
# 7. Suite inventory
# ---------------------------------------------------------------------------


def test_7_suite_inventory() -> None:
    print("7. tests/_run_all.sh covers every suite", flush=True)
    runner = os.path.join(REPO_ROOT, "tests", "_run_all.sh")
    with open(runner, "r", encoding="utf-8") as handle:
        runner_text = handle.read()
    on_disk = sorted(
        name
        for name in os.listdir(os.path.join(REPO_ROOT, "tests"))
        if name.startswith("test_cageskin_") and name.endswith(".py")
    )
    missing = [name for name in on_disk if name not in runner_text]
    check("every test_cageskin_*.py suite is listed in _run_all.sh", not missing, str(missing))
    check(
        "the v0.4 presets/i18n suite is registered",
        "test_cageskin_v04_presets_i18n.py" in runner_text,
    )
    check(
        "the v1.0 gate-fix and round-trip suites are registered",
        "test_cageskin_v10_gate_fixes.py" in runner_text
        and "test_cageskin_v10_engine_roundtrip.py" in runner_text,
    )


def main() -> int:
    test_1_audit_summary_localization()
    test_2_enum_label_localization()
    test_3_heatmap_keeps_pose_qa_summary()
    test_4_audit_updates_last_status()
    test_5_i18n_parity_new_keys()
    test_6_ui_probe_gate()
    test_7_suite_inventory()

    total = PASSED + FAILED
    print(f"\nRISULTATO passati={PASSED} falliti={FAILED} totale={total}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
