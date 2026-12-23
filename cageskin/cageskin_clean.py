"""Conservative AI-mesh cleanup preserving UVs, seams, and materials."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import bmesh
import bpy
import numpy as np

from .cageskin_islands import (
    _segment_mesh_islands_ex,
    classify_islands,
    segment_bmesh_islands,
)


@dataclass
class CleanResult:
    removed_dust_islands: int
    removed_dust_faces: int
    removed_loose_verts: int
    removed_zero_area_faces: int
    merged_verts: int
    normals_recalculated: bool
    protected_small_islands: int = 0


def _mesh_world_diag(mesh: bpy.types.Mesh, matrix_world) -> float:
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return 0.0
    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    verts_local = coords.astype(np.float64).reshape((n_verts, 3))
    mw = np.asarray(matrix_world, dtype=np.float64)
    verts_w = verts_local @ mw[:3, :3].T + mw[:3, 3]
    d = np.max(verts_w, axis=0) - np.min(verts_w, axis=0)
    return float(math.sqrt(float(np.dot(d, d))))


def _bmesh_world_diag(bm: bmesh.types.BMesh, mesh_obj: bpy.types.Object) -> float:
    n_verts = len(bm.verts)
    if n_verts == 0:
        return 0.0
    verts_local = np.asarray([(v.co.x, v.co.y, v.co.z) for v in bm.verts], dtype=np.float64)
    mw = np.asarray(mesh_obj.matrix_world, dtype=np.float64)
    verts_w = verts_local @ mw[:3, :3].T + mw[:3, 3]
    d = np.max(verts_w, axis=0) - np.min(verts_w, axis=0)
    return float(math.sqrt(float(np.dot(d, d))))


def clean_ai_mesh(
    mesh_obj: bpy.types.Object,
    remove_dust: bool = True,
    dust_face_ratio: float = 0.01,
    dust_min_faces: int = 32,
    remove_zero_area: bool = True,
    merge_distance: float = 0.0,
    recalc_normals: bool = True,
    armature_obj: Optional[bpy.types.Object] = None,
    protect_small_parts: bool = True,
    dust_volume_ratio: float = 0.001,
) -> CleanResult:
    """Clean detached dust shells and degenerate geometry without touching UVs or materials.

    By default `merge_distance=0.0` avoids collapsing UV seams unless explicitly requested.
    """
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")

    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    n_edges = len(mesh.edges)
    n_faces = len(mesh.polygons)
    n_loops = len(mesh.loops)

    zero_area_count = 0
    if remove_zero_area and n_faces > 0:
        areas = np.empty(n_faces, dtype=np.float32)
        mesh.polygons.foreach_get("area", areas)
        zero_area_count = int(np.count_nonzero(areas <= 1e-10))

    loop_verts = None
    if n_verts > 0:
        if n_loops > 0:
            loop_verts = np.empty(n_loops, dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", loop_verts)
            loose_verts_count = int(
                np.count_nonzero(np.bincount(loop_verts, minlength=n_verts) == 0)
            )
        else:
            loose_verts_count = n_verts
    else:
        loose_verts_count = 0

    edge_face_counts = None
    all_manifold_consistent = False
    if (
        recalc_normals
        and n_faces > 0
        and n_edges > 0
        and n_loops > 0
        and loop_verts is not None
        and zero_area_count == 0
        and merge_distance <= 0.0
        and loose_verts_count == 0
    ):
        loop_edges = np.empty(n_loops, dtype=np.int32)
        mesh.loops.foreach_get("edge_index", loop_edges)
        if n_loops == 3 * n_faces:
            tri_lv = loop_verts.reshape((n_faces, 3))
            v_next = np.empty_like(tri_lv)
            v_next[:, 0] = tri_lv[:, 1]
            v_next[:, 1] = tri_lv[:, 2]
            v_next[:, 2] = tri_lv[:, 0]
            u = loop_verts
            v = v_next.ravel()
        else:
            loop_start = np.empty(n_faces, dtype=np.int32)
            mesh.polygons.foreach_get("loop_start", loop_start)
            loop_total = np.empty(n_faces, dtype=np.int32)
            mesh.polygons.foreach_get("loop_total", loop_total)
            next_loop = np.arange(n_loops, dtype=np.int32) + 1
            next_loop[loop_start + loop_total - 1] = loop_start
            u = loop_verts
            v = loop_verts[next_loop]

        edge_face_counts = np.bincount(loop_edges, minlength=n_edges)
        fwd_cnt = np.bincount(loop_edges[u < v], minlength=n_edges)
        bwd_cnt = np.bincount(loop_edges[u > v], minlength=n_edges)
        all_manifold_consistent = bool(
            np.all(edge_face_counts == 2)
            and np.all(fwd_cnt == 1)
            and np.all(bwd_cnt == 1)
        )

    pre_analysis = None
    all_outward_closed = False
    protected_small_islands = 0
    has_dust = False
    if (remove_dust or all_manifold_consistent) and n_faces > 0 and zero_area_count == 0:
        diag = _mesh_world_diag(mesh, mesh_obj.matrix_world)
        pre_analysis, all_outward_closed = _segment_mesh_islands_ex(
            mesh_obj,
            armature_obj=armature_obj,
            _need_vert_to_island=False,
            _edge_face_counts=edge_face_counts,
            _loop_verts=loop_verts,
        )
        if remove_dust:
            classify_islands(
                pre_analysis,
                diag,
                dust_face_ratio=dust_face_ratio,
                dust_min_faces=dust_min_faces,
                dust_volume_ratio=dust_volume_ratio,
                protect_small_parts=protect_small_parts,
                rigid_island_mode="OFF",
            )
            protected_small_islands = len(pre_analysis.protected_small_ids)
            has_dust = bool(pre_analysis.dust_ids)

    det_mw3 = float(np.linalg.det(np.asarray(mesh_obj.matrix_world, dtype=np.float64)[:3, :3]))
    normals_noop = (
        recalc_normals
        and n_faces > 0
        and all_manifold_consistent
        and all_outward_closed
        and det_mw3 > 0.0
    )
    needs_normals_edit = recalc_normals and n_faces > 0 and not normals_noop
    if (
        not needs_normals_edit
        and zero_area_count == 0
        and not has_dust
        and merge_distance <= 0.0
        and loose_verts_count == 0
    ):
        return CleanResult(
            removed_dust_islands=0,
            removed_dust_faces=0,
            removed_loose_verts=0,
            removed_zero_area_faces=0,
            merged_verts=0,
            normals_recalculated=bool(recalc_normals and n_faces > 0),
            protected_small_islands=protected_small_islands,
        )

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        removed_zero_area = 0
        if remove_zero_area and zero_area_count > 0:
            deg_faces = [f for f in bm.faces if f.is_valid and f.calc_area() <= 1e-10]
            if deg_faces:
                removed_zero_area = len(deg_faces)
                bmesh.ops.delete(bm, geom=deg_faces, context="FACES")

        normals_done = False
        if recalc_normals and len(bm.faces) > 0:
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            normals_done = True

        removed_dust_islands = 0
        removed_dust_faces = 0
        if remove_dust and len(bm.faces) > 0:
            if removed_zero_area > 0 or pre_analysis is None:
                bm.verts.ensure_lookup_table()
                bm.faces.ensure_lookup_table()
                diag = _bmesh_world_diag(bm, mesh_obj)
                analysis = segment_bmesh_islands(
                    bm,
                    mesh_obj.matrix_world,
                    armature_obj=armature_obj,
                )
                classify_islands(
                    analysis,
                    diag,
                    dust_face_ratio=dust_face_ratio,
                    dust_min_faces=dust_min_faces,
                    dust_volume_ratio=dust_volume_ratio,
                    protect_small_parts=protect_small_parts,
                    rigid_island_mode="OFF",
                )
            else:
                analysis = pre_analysis

            protected_small_islands = len(analysis.protected_small_ids)
            if analysis.dust_ids:
                bm.faces.ensure_lookup_table()
                dust_faces = []
                for isl_id in analysis.dust_ids:
                    isl = analysis.islands[isl_id]
                    removed_dust_islands += 1
                    for f_idx in isl.face_indices:
                        face = bm.faces[f_idx]
                        if face.is_valid:
                            dust_faces.append(face)
                if dust_faces:
                    removed_dust_faces = len(dust_faces)
                    bmesh.ops.delete(bm, geom=dust_faces, context="FACES")

        merged_verts = 0
        if merge_distance > 0.0 and len(bm.verts) > 0:
            before = len(bm.verts)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=merge_distance)
            merged_verts = max(0, before - len(bm.verts))

        removed_loose = 0
        if (
            loose_verts_count > 0
            or removed_zero_area > 0
            or removed_dust_faces > 0
            or merged_verts > 0
        ):
            loose_verts = [v for v in bm.verts if v.is_valid and len(v.link_faces) == 0]
            removed_loose = len(loose_verts)
            if loose_verts:
                bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

        if bpy.context is not None and bpy.context.mode != "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
            except RuntimeError:
                pass
        bm.to_mesh(mesh)
        mesh.update()

        return CleanResult(
            removed_dust_islands=removed_dust_islands,
            removed_dust_faces=removed_dust_faces,
            removed_loose_verts=removed_loose,
            removed_zero_area_faces=removed_zero_area,
            merged_verts=merged_verts,
            normals_recalculated=normals_done,
            protected_small_islands=protected_small_islands,
        )
    finally:
        bm.free()
