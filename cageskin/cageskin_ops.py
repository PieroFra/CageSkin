"""Blender operators for CageSkin."""

from __future__ import annotations

import bpy
from bpy.props import EnumProperty

from .cageskin_audit import audit_mesh
from .cageskin_clean import clean_ai_mesh
from .cageskin_i18n import localized_risk, tr
from .cageskin_islands import bind_rigid_islands, classify_islands, segment_mesh_islands
from .cageskin_pose_qa import (
    HEATMAP_ATTR_NAME,
    check_or_symmetrize_weights,
    detect_and_fix_pose_spikes,
    smooth_deform_weights,
    toggle_weight_heatmap,
)
from .cageskin_proxy_skin import _ensure_object_mode, _world_bbox_diagonal, proxy_skin_mesh
from .cageskin_synergy import handoff_to_sibling
from .cageskin_weight_qa import run_weight_qa


def _resolve_mesh_and_armature(
    context: bpy.types.Context,
) -> tuple[bpy.types.Object | None, bpy.types.Object | None]:
    props = context.scene.cageskin
    mesh_obj = props.target_mesh
    arm_obj = props.target_armature

    if mesh_obj is None:
        if context.active_object and context.active_object.type == "MESH":
            mesh_obj = context.active_object
        else:
            for obj in context.selected_objects:
                if obj.type == "MESH":
                    mesh_obj = obj
                    break

    if arm_obj is None:
        if context.active_object and context.active_object.type == "ARMATURE":
            arm_obj = context.active_object
        else:
            for obj in context.selected_objects:
                if obj.type == "ARMATURE":
                    arm_obj = obj
                    break
        if arm_obj is None and mesh_obj is not None:
            for mod in mesh_obj.modifiers:
                if mod.type == "ARMATURE" and mod.object is not None:
                    arm_obj = mod.object
                    break

    return mesh_obj, arm_obj


class CAGESKIN_OT_audit(bpy.types.Operator):
    bl_idname = "cageskin.audit_mesh"
    bl_label = "Audit AI Mesh"
    bl_description = "Inspect non-manifold edges, dust islands, UV layers, and Bone Heat risk"
    bl_options = {"REGISTER"}

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.audit_mesh")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        if mesh_obj is None:
            self.report({"ERROR"}, tr("err.no_mesh"))
            return {"CANCELLED"}

        _ensure_object_mode(context)
        props = context.scene.cageskin
        report = audit_mesh(
            mesh_obj,
            armature_obj=arm_obj,
            dust_face_ratio=props.dust_face_ratio,
            dust_min_faces=props.dust_min_faces,
            protect_small_parts=props.protect_small_parts,
            dust_volume_ratio=props.dust_volume_ratio,
        )
        props.last_audit_summary = "\n".join(report.to_summary_lines())
        props.last_status = tr("msg.audit_done").format(risk=localized_risk(report.bone_heat_risk))
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class CAGESKIN_OT_clean(bpy.types.Operator):
    bl_idname = "cageskin.clean_mesh"
    bl_label = "Clean AI Mesh (Keep UVs)"
    bl_description = "Remove detached dust shells and degenerate faces without altering UVs"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.clean_mesh")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        if mesh_obj is None:
            self.report({"ERROR"}, tr("err.no_mesh"))
            return {"CANCELLED"}

        _ensure_object_mode(context)
        props = context.scene.cageskin
        res = clean_ai_mesh(
            mesh_obj,
            remove_dust=props.remove_dust,
            dust_face_ratio=props.dust_face_ratio,
            dust_min_faces=props.dust_min_faces,
            remove_zero_area=props.remove_zero_area,
            merge_distance=props.merge_distance,
            recalc_normals=props.recalc_normals,
            armature_obj=arm_obj,
            protect_small_parts=props.protect_small_parts,
            dust_volume_ratio=props.dust_volume_ratio,
        )
        props.last_status = tr("msg.clean_done").format(
            dust=res.removed_dust_islands,
            faces=res.removed_dust_faces,
            kept=res.protected_small_islands,
            zero=res.removed_zero_area_faces,
            loose=res.removed_loose_verts,
        )
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class CAGESKIN_OT_proxy_skin(bpy.types.Operator):
    bl_idname = "cageskin.proxy_skin"
    bl_label = "Cage Skin (Rescue Weights)"
    bl_description = "Skin via watertight voxel proxy and transfer weights keeping UVs untouched"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.proxy_skin")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        if mesh_obj is None:
            self.report({"ERROR"}, tr("err.no_mesh"))
            return {"CANCELLED"}
        if arm_obj is None:
            self.report({"ERROR"}, tr("err.no_armature"))
            return {"CANCELLED"}
        if not any(b.use_deform for b in arm_obj.data.bones):
            self.report({"ERROR"}, tr("err.no_deform_bones").format(name=arm_obj.name))
            return {"CANCELLED"}

        props = context.scene.cageskin
        try:
            res = proxy_skin_mesh(
                context,
                mesh_obj,
                arm_obj,
                voxel_resolution=props.voxel_resolution,
                override_voxel_size=props.override_voxel_size,
                max_influences=props.max_influences,
                overwrite_weights=props.overwrite_weights,
                parent_to_armature=props.parent_to_armature,
                rigid_island_mode=props.rigid_island_mode,
                anti_bleed=props.anti_bleed,
                anti_bleed_normal_angle=props.anti_bleed_normal_angle,
                anti_bleed_detour_ratio=props.anti_bleed_detour_ratio,
                protect_small_parts=props.protect_small_parts,
                dust_volume_ratio=props.dust_volume_ratio,
                high_density_mode=getattr(props, "high_density_mode", False),
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        props.last_status = tr("msg.skin_done").format(
            method=res.skin_method,
            faces=res.proxy_faces,
            rigid=res.rigid_islands_bound,
            pruned=res.anti_bleed_pruned,
            orphans=res.qa.orphans_after,
            maxw=res.qa.max_influences_after,
        )
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class CAGESKIN_OT_bind_rigid_islands(bpy.types.Operator):
    bl_idname = "cageskin.bind_rigid_islands"
    bl_label = "Bind Rigid Islands"
    bl_description = "Bind detached rigid accessories uniformly (1.0) to their nearest deform bone"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.bind_rigid_islands")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        if mesh_obj is None:
            self.report({"ERROR"}, tr("err.no_mesh"))
            return {"CANCELLED"}
        if arm_obj is None:
            self.report({"ERROR"}, tr("err.no_armature"))
            return {"CANCELLED"}
        if not any(b.use_deform for b in arm_obj.data.bones):
            self.report({"ERROR"}, tr("err.no_deform_bones").format(name=arm_obj.name))
            return {"CANCELLED"}

        _ensure_object_mode(context)
        props = context.scene.cageskin
        mesh_diag = _world_bbox_diagonal(mesh_obj)
        analysis = segment_mesh_islands(mesh_obj, armature_obj=arm_obj)
        classify_islands(
            analysis,
            mesh_diag,
            dust_face_ratio=props.dust_face_ratio,
            dust_min_faces=props.dust_min_faces,
            dust_volume_ratio=props.dust_volume_ratio,
            protect_small_parts=props.protect_small_parts,
            rigid_island_mode=props.rigid_island_mode,
        )
        res = bind_rigid_islands(
            mesh_obj,
            arm_obj,
            analysis,
            overwrite_weights=True,
        )
        props.last_status = tr("msg.rigid_done").format(
            islands=res.rigid_islands_bound,
            verts=res.rigid_verts_bound,
        )
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class CAGESKIN_OT_weight_qa(bpy.types.Operator):
    bl_idname = "cageskin.weight_qa"
    bl_label = "Weight QA & 4-Cap"
    bl_description = "Rescue 0-weight orphan vertices, cap influences per vertex, and normalize"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.weight_qa")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        if mesh_obj is None:
            self.report({"ERROR"}, tr("err.no_mesh"))
            return {"CANCELLED"}

        _ensure_object_mode(context)
        props = context.scene.cageskin
        analysis = segment_mesh_islands(mesh_obj, armature_obj=arm_obj)
        qa = run_weight_qa(
            mesh_obj,
            armature_obj=arm_obj,
            max_influences=props.max_influences,
            rescue_orphans=True,
            vert_to_island=analysis.vert_to_island,
        )
        props.last_status = tr("msg.qa_done").format(
            rescued=qa.orphans_rescued,
            before=qa.orphans_before,
            after=qa.orphans_after,
            maxw=qa.max_influences_after,
            norm=qa.normalized_verts,
        )
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class CAGESKIN_OT_prep_and_skin(bpy.types.Operator):
    bl_idname = "cageskin.prep_and_skin"
    bl_label = "1-Click Prep & Cage Skin"
    bl_description = "Run Audit, Conservative Clean, Watertight Proxy Skin, and Weight QA in one step"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.prep_and_skin")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        if mesh_obj is None:
            self.report({"ERROR"}, tr("err.no_mesh"))
            return {"CANCELLED"}
        if arm_obj is None:
            self.report({"ERROR"}, tr("err.no_armature"))
            return {"CANCELLED"}
        if not any(b.use_deform for b in arm_obj.data.bones):
            self.report({"ERROR"}, tr("err.no_deform_bones").format(name=arm_obj.name))
            return {"CANCELLED"}

        _ensure_object_mode(context)
        props = context.scene.cageskin
        clean_res = clean_ai_mesh(
            mesh_obj,
            remove_dust=props.remove_dust,
            dust_face_ratio=props.dust_face_ratio,
            dust_min_faces=props.dust_min_faces,
            remove_zero_area=props.remove_zero_area,
            merge_distance=props.merge_distance,
            recalc_normals=props.recalc_normals,
            armature_obj=arm_obj,
            protect_small_parts=props.protect_small_parts,
            dust_volume_ratio=props.dust_volume_ratio,
        )
        try:
            skin_res = proxy_skin_mesh(
                context,
                mesh_obj,
                arm_obj,
                voxel_resolution=props.voxel_resolution,
                override_voxel_size=props.override_voxel_size,
                max_influences=props.max_influences,
                overwrite_weights=props.overwrite_weights,
                parent_to_armature=props.parent_to_armature,
                rigid_island_mode=props.rigid_island_mode,
                anti_bleed=props.anti_bleed,
                anti_bleed_normal_angle=props.anti_bleed_normal_angle,
                anti_bleed_detour_ratio=props.anti_bleed_detour_ratio,
                protect_small_parts=props.protect_small_parts,
                dust_volume_ratio=props.dust_volume_ratio,
                high_density_mode=getattr(props, "high_density_mode", False),
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        report = audit_mesh(
            mesh_obj,
            armature_obj=arm_obj,
            dust_face_ratio=props.dust_face_ratio,
            dust_min_faces=props.dust_min_faces,
            protect_small_parts=props.protect_small_parts,
            dust_volume_ratio=props.dust_volume_ratio,
        )
        props.last_audit_summary = "\n".join(report.to_summary_lines())
        props.last_status = tr("msg.prep_done").format(
            method=skin_res.skin_method,
            dust=clean_res.removed_dust_islands,
            rigid=skin_res.rigid_islands_bound,
            pruned=skin_res.anti_bleed_pruned,
            orphans=skin_res.qa.orphans_after,
            maxw=skin_res.qa.max_influences_after,
        )
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class CAGESKIN_OT_pose_spike_qa(bpy.types.Operator):
    bl_idname = "cageskin.pose_spike_qa"
    bl_label = "Pose Spike Fix"
    bl_description = "Run automated stress poses to detect and fix edge-stretching skinning spikes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.pose_spike_qa")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        if mesh_obj is None:
            self.report({"ERROR"}, tr("err.no_mesh"))
            return {"CANCELLED"}
        if arm_obj is None:
            self.report({"ERROR"}, tr("err.no_armature"))
            return {"CANCELLED"}
        if not any(b.use_deform for b in arm_obj.data.bones):
            self.report({"ERROR"}, tr("err.no_deform_bones").format(name=arm_obj.name))
            return {"CANCELLED"}

        _ensure_object_mode(context)
        props = context.scene.cageskin
        try:
            res = detect_and_fix_pose_spikes(
                context,
                mesh_obj,
                arm_obj,
                spike_threshold=props.spike_threshold,
                pose_angle_deg=props.pose_test_angle,
                auto_fix=True,
                max_influences=props.max_influences,
                rigid_island_mode=props.rigid_island_mode,
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        props.last_pose_qa_summary = tr("msg.pose_summary").format(
            poses=res.poses_tested,
            bones=res.tested_bones,
            before=res.spikes_before,
            after=res.spikes_after,
            fixed=res.fixed_verts,
            s_before=res.max_stretch_before,
            s_after=res.max_stretch_after,
        )
        props.last_status = tr("msg.pose_done").format(
            before=res.spikes_before,
            after=res.spikes_after,
            fixed=res.fixed_verts,
            s_after=res.max_stretch_after,
        )
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class CAGESKIN_OT_smooth_weights(bpy.types.Operator):
    bl_idname = "cageskin.smooth_weights"
    bl_label = "Smooth Weights"
    bl_description = "Smooth deform weights within same physical islands preserving rigid accessories"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.smooth_weights")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        if mesh_obj is None:
            self.report({"ERROR"}, tr("err.no_mesh"))
            return {"CANCELLED"}
        if arm_obj is not None and not any(b.use_deform for b in arm_obj.data.bones):
            self.report({"ERROR"}, tr("err.no_deform_bones").format(name=arm_obj.name))
            return {"CANCELLED"}

        _ensure_object_mode(context)
        props = context.scene.cageskin
        try:
            res = smooth_deform_weights(
                mesh_obj,
                armature_obj=arm_obj,
                iterations=props.smooth_iterations,
                factor=props.smooth_factor,
                max_influences=props.max_influences,
                rigid_island_mode=props.rigid_island_mode,
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        props.last_pose_qa_summary = tr("msg.smooth_summary").format(
            verts=res.smoothed_verts,
            steps=res.iterations_run,
            skipped=res.rigid_skipped_verts,
            maxw=res.max_influences_after,
        )
        props.last_status = tr("msg.smooth_done").format(
            verts=res.smoothed_verts,
            steps=res.iterations_run,
            skipped=res.rigid_skipped_verts,
        )
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class CAGESKIN_OT_symmetrize_weights(bpy.types.Operator):
    bl_idname = "cageskin.symmetrize_weights"
    bl_label = "L/R Symmetry"
    bl_description = "Check or symmetrize L/R deform weights in armature space"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.symmetrize_weights")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        if mesh_obj is None:
            self.report({"ERROR"}, tr("err.no_mesh"))
            return {"CANCELLED"}
        if arm_obj is None:
            self.report({"ERROR"}, tr("err.no_armature"))
            return {"CANCELLED"}
        if not any(b.use_deform for b in arm_obj.data.bones):
            self.report({"ERROR"}, tr("err.no_deform_bones").format(name=arm_obj.name))
            return {"CANCELLED"}

        _ensure_object_mode(context)
        props = context.scene.cageskin
        try:
            res = check_or_symmetrize_weights(
                mesh_obj,
                arm_obj,
                mirror_mode=props.mirror_mode,
                mirror_tolerance=props.mirror_tolerance,
                max_influences=props.max_influences,
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        props.last_pose_qa_summary = tr("msg.symm_summary").format(
            mode=props.mirror_mode,
            pairs=res.paired_bones,
            matched=res.matched_verts,
            asym=res.asymmetric_verts,
            mod=res.modified_verts,
            maxd=res.max_weight_diff,
            meand=res.mean_weight_diff,
        )
        props.last_status = tr("msg.symm_done").format(
            mode=props.mirror_mode,
            pairs=res.paired_bones,
            asym=res.asymmetric_verts,
            mod=res.modified_verts,
            maxd=res.max_weight_diff,
        )
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class CAGESKIN_OT_toggle_heatmap(bpy.types.Operator):
    bl_idname = "cageskin.toggle_heatmap"
    bl_label = "Weight Heatmap"
    bl_description = "Toggle non-destructive vertex color QA heatmap (Red=orphan, Yellow=>cap, Green=OK)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.toggle_heatmap")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        if mesh_obj is None:
            self.report({"ERROR"}, tr("err.no_mesh"))
            return {"CANCELLED"}

        _ensure_object_mode(context)
        props = context.scene.cageskin
        try:
            res = toggle_weight_heatmap(
                context,
                mesh_obj,
                armature_obj=arm_obj,
                max_influences=props.max_influences,
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        state_txt = tr("state.on") if res.active else tr("state.off")
        props.last_heatmap_summary = tr("msg.heatmap_summary").format(
            state=state_txt,
            attr=HEATMAP_ATTR_NAME,
            orphans=res.orphan_verts,
            over=res.over_limit_verts,
            valid=res.valid_verts,
        )
        props.last_status = tr("msg.heatmap_done").format(
            state=state_txt,
            orphans=res.orphan_verts,
            over=res.over_limit_verts,
            valid=res.valid_verts,
        )
        self.report({"INFO"}, props.last_status)
        return {"FINISHED"}


class CAGESKIN_OT_synergy_handoff(bpy.types.Operator):
    bl_idname = "cageskin.synergy_handoff"
    bl_label = "Suite Synergy Handoff"
    bl_description = "Hand off current mesh/armature to a detected sibling add-on"
    bl_options = {"REGISTER"}

    target: EnumProperty(
        name="Target Add-on",
        items=[
            ("CTRL_DEF", "CTRL_DEF", "Auto-Rig controller layers"),
            ("ACTD", "ACTD", "Auto Copy Transforms Def"),
            ("IUV", "IUV", "IntelligentUV Check"),
            ("FLEXFORGE", "FlexForge", "FlexForge Muscle Rig"),
        ],
        default="CTRL_DEF",
    )

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties) -> str:
        return tr("tip.op.synergy_handoff")

    def execute(self, context: bpy.types.Context) -> set[str]:
        mesh_obj, arm_obj = _resolve_mesh_and_armature(context)
        ok, msg = handoff_to_sibling(
            context,
            self.target,
            mesh_obj=mesh_obj,
            arm_obj=arm_obj,
        )
        scene = getattr(context, "scene", None)
        props = getattr(scene, "cageskin", None) if scene is not None else None
        if props is not None:
            props.last_status = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


CLASSES = (
    CAGESKIN_OT_audit,
    CAGESKIN_OT_clean,
    CAGESKIN_OT_proxy_skin,
    CAGESKIN_OT_bind_rigid_islands,
    CAGESKIN_OT_weight_qa,
    CAGESKIN_OT_prep_and_skin,
    CAGESKIN_OT_pose_spike_qa,
    CAGESKIN_OT_smooth_weights,
    CAGESKIN_OT_symmetrize_weights,
    CAGESKIN_OT_toggle_heatmap,
    CAGESKIN_OT_synergy_handoff,
)
