"""AI-mesh topology and skinning readiness audit (pure Python / bmesh)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional

import bmesh
import bpy
from mathutils import Vector
import numpy as np

from .cageskin_i18n import format_message, localized_risk
from .cageskin_islands import classify_islands, segment_mesh_islands


@dataclass
class MeshAuditReport:
    object_name: str
    vert_count: int
    edge_count: int
    face_count: int
    non_manifold_edges: int
    wire_edges: int
    zero_area_faces: int
    island_count: int
    dust_island_count: int
    dust_face_count: int
    uv_layer_count: int
    material_count: int
    unapplied_scale: bool
    unapplied_rotation: bool
    bbox_diagonal: float
    deform_bone_count: int
    bones_outside_bbox: int
    bone_heat_risk: str
    protected_small_count: int = 0
    rigid_accessory_count: int = 0

    def to_summary_lines(self, lang: Optional[str] = None) -> list[str]:
        """Localized multi-line summary (EN tokens stay byte-identical to v0.1)."""
        lines = [
            format_message(
                "sum.verts_faces", lang, verts=f"{self.vert_count:,}", faces=f"{self.face_count:,}"
            ),
            format_message(
                "sum.nonmanifold",
                lang,
                edges=f"{self.non_manifold_edges:,}",
                zero=f"{self.zero_area_faces:,}",
            ),
            format_message(
                "sum.islands",
                lang,
                islands=self.island_count,
                dust=self.dust_island_count,
                dust_faces=self.dust_face_count,
            ),
            format_message(
                "sum.uv_materials", lang, uv=self.uv_layer_count, mats=self.material_count
            ),
            format_message("sum.risk", lang, risk=localized_risk(self.bone_heat_risk, lang)),
        ]
        if self.protected_small_count > 0 or self.rigid_accessory_count > 0:
            lines.append(
                format_message(
                    "sum.protected",
                    lang,
                    protected=self.protected_small_count,
                    rigid=self.rigid_accessory_count,
                )
            )
        if self.unapplied_scale or self.unapplied_rotation:
            flags = []
            if self.unapplied_scale:
                flags.append("scale")
            if self.unapplied_rotation:
                flags.append("rotation")
            lines.append(format_message("sum.transforms", lang, flags=", ".join(flags)))
        if self.deform_bone_count > 0:
            lines.append(
                format_message(
                    "sum.bones",
                    lang,
                    bones=self.deform_bone_count,
                    outside=self.bones_outside_bbox,
                )
            )
        return lines


def find_face_islands(bm: bmesh.types.BMesh) -> list[list[bmesh.types.BMFace]]:
    """Return connected components of faces using edge adjacency."""
    visited: set[int] = set()
    islands: list[list[bmesh.types.BMFace]] = []
    bm.faces.ensure_lookup_table()
    for face in bm.faces:
        if face.index in visited:
            continue
        comp: list[bmesh.types.BMFace] = []
        queue: deque[bmesh.types.BMFace] = deque([face])
        visited.add(face.index)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for edge in cur.edges:
                for linked in edge.link_faces:
                    if linked.index not in visited:
                        visited.add(linked.index)
                        queue.append(linked)
        islands.append(comp)
    return islands


def _world_bbox(obj: bpy.types.Object) -> tuple[Vector, Vector, float]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    if not corners:
        z = Vector((0.0, 0.0, 0.0))
        return z, z, 0.0
    mn = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    mx = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return mn, mx, (mx - mn).length


def audit_mesh(
    mesh_obj: bpy.types.Object,
    armature_obj: Optional[bpy.types.Object] = None,
    dust_face_ratio: float = 0.01,
    dust_min_faces: int = 32,
    protect_small_parts: bool = True,
    dust_volume_ratio: float = 0.001,
) -> MeshAuditReport:
    """Inspect a mesh for AI-generation defects that break Blender Automatic Weights."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")

    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    n_edges = len(mesh.edges)
    total_faces = len(mesh.polygons)
    n_loops = len(mesh.loops)

    edge_face_counts = None
    loop_verts = None
    if n_edges > 0:
        if n_loops > 0 and total_faces > 0:
            loop_edges = np.empty(n_loops, dtype=np.int32)
            mesh.loops.foreach_get("edge_index", loop_edges)
            loop_verts = np.empty(n_loops, dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", loop_verts)

            if n_loops == 3 * total_faces:
                tri_lv = loop_verts.reshape((total_faces, 3))
                v_next = np.empty_like(tri_lv)
                v_next[:, 0] = tri_lv[:, 1]
                v_next[:, 1] = tri_lv[:, 2]
                v_next[:, 2] = tri_lv[:, 0]
                u = loop_verts
                v = v_next.ravel()
            else:
                loop_start = np.empty(total_faces, dtype=np.int32)
                mesh.polygons.foreach_get("loop_start", loop_start)
                loop_total = np.empty(total_faces, dtype=np.int32)
                mesh.polygons.foreach_get("loop_total", loop_total)

                next_loop = np.arange(n_loops, dtype=np.int32) + 1
                next_loop[loop_start + loop_total - 1] = loop_start
                u = loop_verts
                v = loop_verts[next_loop]

            edge_face_counts = np.bincount(loop_edges, minlength=n_edges)
            wire_edges = int(np.count_nonzero(edge_face_counts == 0))
            fwd_cnt = np.bincount(loop_edges[u < v], minlength=n_edges)
            bwd_cnt = np.bincount(loop_edges[u > v], minlength=n_edges)
            is_manifold = (edge_face_counts == 2) & (fwd_cnt == 1) & (bwd_cnt == 1)
            non_manifold = int(n_edges - np.count_nonzero(is_manifold))
        else:
            wire_edges = n_edges
            non_manifold = n_edges
    else:
        wire_edges = 0
        non_manifold = 0

    if total_faces > 0:
        areas = np.empty(total_faces, dtype=np.float32)
        mesh.polygons.foreach_get("area", areas)
        zero_area = int(np.count_nonzero(areas <= 1e-10))
    else:
        zero_area = 0

    mn, mx, diag = _world_bbox(mesh_obj)
    analysis = segment_mesh_islands(
        mesh_obj,
        armature_obj=armature_obj,
        _need_vert_to_island=False,
        _edge_face_counts=edge_face_counts,
        _loop_verts=loop_verts,
    )
    classify_islands(
        analysis,
        diag,
        dust_face_ratio=dust_face_ratio,
        dust_min_faces=dust_min_faces,
        dust_volume_ratio=dust_volume_ratio,
        protect_small_parts=protect_small_parts,
    )
    dust_island_count = len(analysis.dust_ids)
    dust_faces = sum(analysis.islands[idx].face_count for idx in analysis.dust_ids)
    protected_small_count = len(analysis.protected_small_ids)
    rigid_accessory_count = len(analysis.rigid_accessory_ids)
    scale = mesh_obj.scale
    unapplied_scale = any(abs(s - 1.0) > 1e-4 for s in (scale.x, scale.y, scale.z))
    rot = mesh_obj.rotation_euler
    unapplied_rot = any(abs(r) > 1e-4 for r in (rot.x, rot.y, rot.z))

    pad = max(diag * 0.05, 1e-3)

    deform_bones = 0
    bones_outside = 0
    if armature_obj is not None and armature_obj.type == "ARMATURE":
        arm_mw = armature_obj.matrix_world
        for bone in armature_obj.data.bones:
            if not bone.use_deform:
                continue
            deform_bones += 1
            mid = arm_mw @ ((bone.head_local + bone.tail_local) * 0.5)
            if (
                mid.x < mn.x - pad
                or mid.x > mx.x + pad
                or mid.y < mn.y - pad
                or mid.y > mx.y + pad
                or mid.z < mn.z - pad
                or mid.z > mx.z + pad
            ):
                bones_outside += 1

    if non_manifold > 0 or dust_island_count > 0 or zero_area > 0 or bones_outside > 0:
        risk = "HIGH (Bone Heat likely fails - use CageSkin Proxy)"
    elif unapplied_scale or total_faces > 80_000:
        risk = "MEDIUM (Scale/density warning - CageSkin recommended)"
    else:
        risk = "LOW (Clean manifold mesh)"

    return MeshAuditReport(
        object_name=mesh_obj.name,
        vert_count=n_verts,
        edge_count=n_edges,
        face_count=total_faces,
        non_manifold_edges=non_manifold,
        wire_edges=wire_edges,
        zero_area_faces=zero_area,
        island_count=len(analysis.islands),
        dust_island_count=dust_island_count,
        dust_face_count=dust_faces,
        uv_layer_count=len(mesh.uv_layers),
        material_count=len(mesh.materials),
        unapplied_scale=unapplied_scale,
        unapplied_rotation=unapplied_rot,
        bbox_diagonal=round(diag, 4) if math.isfinite(diag) else 0.0,
        deform_bone_count=deform_bones,
        bones_outside_bbox=bones_outside,
        bone_heat_risk=risk,
        protected_small_count=protected_small_count,
        rigid_accessory_count=rigid_accessory_count,
    )
