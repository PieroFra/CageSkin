"""CageSkin: Clean AI meshes, rescue failed automatic weights, and transfer skinning without losing UVs."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import (
    cageskin_i18n,
    cageskin_ops,
    cageskin_presets,
    cageskin_synergy,
    cageskin_ui,
)

bl_info = {
    "name": "CageSkin",
    "author": "Pierfrancesco Diodato",
    "version": (0, 4, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > CageSkin",
    "description": "Clean AI meshes, rescue failed automatic weights, and transfer skinning without losing UVs",
    "category": "Rigging",
}


def _poll_mesh(_self, obj: bpy.types.Object) -> bool:
    return obj.type == "MESH"


def _poll_armature(_self, obj: bpy.types.Object) -> bool:
    return obj.type == "ARMATURE"


class CAGESKIN_Properties(bpy.types.PropertyGroup):
    ui_language: EnumProperty(
        name="Language",
        items=[
            ("AUTO", "Auto", "Follow Blender interface language"),
            ("EN", "English", "Force English UI"),
            ("IT", "Italiano", "Force Italian UI"),
        ],
        default="AUTO",
        description="UI language override for CageSkin panel and tooltips",
    )
    source_preset: EnumProperty(
        name="Source Preset",
        items=cageskin_presets.source_preset_enum_items,
        default=1,  # MESHY_TRIPO
        update=cageskin_presets.on_source_preset_update,
        description="1-click parameter preset for AI generators or high-density sculpts",
    )
    target_mesh: PointerProperty(
        name="Mesh",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Target AI or non-manifold mesh (falls back to active/selected mesh)",
    )
    target_armature: PointerProperty(
        name="Armature",
        type=bpy.types.Object,
        poll=_poll_armature,
        description="Target deform armature (falls back to active/selected armature)",
    )
    remove_dust: BoolProperty(
        name="Remove Dust Shells",
        default=True,
        description="Delete tiny detached floating islands while preserving main body",
    )
    dust_face_ratio: FloatProperty(
        name="Dust Ratio",
        default=0.01,
        min=0.0001,
        max=0.25,
        description="Max fraction of total faces for an island to be treated as dust",
    )
    dust_min_faces: IntProperty(
        name="Dust Max Faces",
        default=32,
        min=1,
        max=5000,
        description="Upper face cap for dust island removal",
    )
    protect_small_parts: BoolProperty(
        name="Protect Small Parts",
        default=True,
        description="Keep volumetric/bone-near small parts (eyes, teeth, buttons) during dust clean",
    )
    dust_volume_ratio: FloatProperty(
        name="Dust Volume Ratio",
        default=0.001,
        min=0.0,
        max=0.05,
        precision=5,
        description="Max volume ratio vs main body for an island to be classified as dust",
    )
    remove_zero_area: BoolProperty(
        name="Remove Zero-Area Faces",
        default=True,
        description="Delete degenerate zero-area triangles that break Bone Heat",
    )
    recalc_normals: BoolProperty(
        name="Recalculate Normals",
        default=True,
        description="Make face normals consistent outside",
    )
    merge_distance: FloatProperty(
        name="Merge Distance",
        default=0.0,
        min=0.0,
        max=0.05,
        precision=5,
        description="Optional weld threshold (0.0 preserves UV seams strictly)",
    )
    voxel_resolution: IntProperty(
        name="Proxy Resolution",
        default=64,
        min=20,
        max=160,
        description="Watertight proxy voxel resolution along bounding-box diagonal",
    )
    override_voxel_size: FloatProperty(
        name="Override Voxel Size",
        default=0.0,
        min=0.0,
        max=1.0,
        precision=4,
        description="Explicit voxel size in meters (0.0 = auto from bounding box)",
    )
    max_influences: IntProperty(
        name="Max Weights/Vert",
        default=4,
        min=1,
        max=8,
        description="Maximum deform bone influences per vertex (4 for Unity/UE5/Godot)",
    )
    high_density_mode: BoolProperty(
        name="High-Density Fast Path",
        default=False,
        description="Enable chunked BVHTree + numpy fast path for 100k+ triangle sculpts",
    )
    overwrite_weights: BoolProperty(
        name="Overwrite Deform Weights",
        default=True,
        description="Clear existing deform vertex groups before transferring proxy weights",
    )
    parent_to_armature: BoolProperty(
        name="Parent to Armature",
        default=True,
        description="Parent target mesh to armature keeping world transform",
    )
    rigid_island_mode: EnumProperty(
        name="Rigid Islands",
        items=[
            (
                "AUTO",
                "Auto Accessories",
                "Bind detached rigid accessories uniformly (1.0) to nearest bone",
            ),
            (
                "ALL_SECONDARY",
                "All Secondary Rigid",
                "Bind all non-main islands uniformly (1.0) to nearest bone",
            ),
            ("OFF", "Off (All Soft)", "Skin all islands softly"),
        ],
        default="AUTO",
    )
    anti_bleed: BoolProperty(
        name="Anti-Bleed Guard",
        default=True,
        description="Prevent weight bleeding across separate islands and tight spatial gaps",
    )
    anti_bleed_normal_angle: FloatProperty(
        name="Anti-Bleed Angle",
        default=110.0,
        min=45.0,
        max=179.0,
        description="Surface normal opposition threshold (degrees) for tight-gap bleed pruning",
    )
    anti_bleed_detour_ratio: FloatProperty(
        name="Anti-Bleed Detour",
        default=2.8,
        min=1.2,
        max=10.0,
        description="Geodesic-to-Euclidean detour ratio threshold for tight-gap bleed pruning",
    )
    last_audit_summary: StringProperty(name="Audit Summary", default="")
    last_status: StringProperty(name="Status", default="")
    spike_threshold: FloatProperty(
        name="Spike Limit",
        default=3.0,
        min=1.2,
        max=20.0,
        description="Edge stretch ratio threshold above rest length to flag pose spikes",
    )
    pose_test_angle: FloatProperty(
        name="Pose Angle",
        default=45.0,
        min=10.0,
        max=90.0,
        description="Stress pose test rotation angle in degrees",
    )
    smooth_iterations: IntProperty(
        name="Smooth Steps",
        default=2,
        min=1,
        max=20,
        description="Number of same-island Laplacian weight smoothing iterations",
    )
    smooth_factor: FloatProperty(
        name="Smooth Factor",
        default=0.5,
        min=0.05,
        max=1.0,
        description="Blend factor toward same-island neighbor weights per iteration",
    )
    mirror_mode: EnumProperty(
        name="Symmetry",
        items=[
            ("CHECK", "Check Only", "Inspect L/R weight asymmetry without modifying weights"),
            ("AVERAGE", "Average L/R", "Average mirrored L/R weights across symmetric vertices"),
            ("L_TO_R", "Copy +X to -X", "Copy left (+X) weights onto right (-X) vertices"),
            ("R_TO_L", "Copy -X to +X", "Copy right (-X) weights onto left (+X) vertices"),
        ],
        default="AVERAGE",
    )
    mirror_tolerance: FloatProperty(
        name="Mirror Tol",
        default=0.0,
        min=0.0,
        max=0.25,
        precision=4,
        description="Max vertex matching distance for L/R symmetry (0.0 = Auto)",
    )
    last_pose_qa_summary: StringProperty(name="Pose QA Summary", default="")


CLASSES = (
    CAGESKIN_Properties,
    *cageskin_presets.CLASSES,
    *cageskin_ops.CLASSES,
    *cageskin_ui.CLASSES,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cageskin = PointerProperty(type=CAGESKIN_Properties)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "cageskin"):
        del bpy.types.Scene.cageskin
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
