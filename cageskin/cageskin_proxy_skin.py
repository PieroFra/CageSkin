"""Watertight proxy skinning and UV-preserving weight transfer (Bone Heat Rescue)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from .cageskin_islands import (
    IslandInfo,
    bind_rigid_islands,
    classify_islands,
    collect_deform_bone_segments_world,
    filter_fused_limb_bleed,
    segment_mesh_islands,
)
from .cageskin_weight_qa import WeightQAResult, run_weight_qa


@dataclass
class ProxySkinResult:
    proxy_verts: int
    proxy_faces: int
    voxel_size_used: float
    skin_method: str  # "BONE_HEAT_PROXY" or "DISTANCE_FALLBACK"
    armature_modifier_name: str
    qa: WeightQAResult
    rigid_islands_bound: int = 0
    anti_bleed_pruned: int = 0
    high_density_used: bool = False


def _world_bbox_diagonal(obj: bpy.types.Object) -> float:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    if not corners:
        return 1.0
    mn = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    mx = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return max((mx - mn).length, 1e-4)


def _ensure_object_mode(context: bpy.types.Context) -> None:
    if context.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except RuntimeError:
            pass


_collect_deform_bone_segments_world = collect_deform_bone_segments_world

# Target-vertex threshold above which the numpy-vectorized BVHTree transfer is used
# instead of the per-vertex Python loop (high-density / 100k+ triangle sculpts).
VECTORIZED_TRANSFER_MIN_VERTS = 4096
# Points evaluated per BVHTree chunk; the high-density fast path uses wider chunks.
DEFAULT_TRANSFER_CHUNK_VERTS = 8192
HIGH_DENSITY_TRANSFER_CHUNK_VERTS = 16384


def _apply_distance_weights_numpy(
    target_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    max_influences: int = 4,
    falloff_power: float = 4.0,
) -> None:
    """Vectorized point-to-bone-segment inverse-distance skinning fallback in numpy."""
    mesh = target_obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return

    names, heads, tails = _collect_deform_bone_segments_world(armature_obj)
    n_bones = len(names)
    if n_bones == 0:
        return

    # Vertex positions in world space [V, 3]
    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    verts_local = coords.astype(np.float64).reshape((n_verts, 3))
    mw = np.asarray(target_obj.matrix_world, dtype=np.float64)
    verts_world = verts_local @ mw[:3, :3].T + mw[:3, 3]

    # Segment vectors [B, 3]
    seg = tails - heads
    seg_len_sq = np.sum(seg * seg, axis=1)  # [B]
    seg_len_sq_safe = np.where(seg_len_sq > 1e-12, seg_len_sq, 1.0)

    # Create vertex groups for deform bones before bmesh round-trip
    vg_ids: list[int] = []
    for name in names:
        vg = target_obj.vertex_groups.get(name)
        if vg is None:
            vg = target_obj.vertex_groups.new(name=name)
        vg_ids.append(vg.index)

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        dlayer = bm.verts.layers.deform.verify()
        bm.verts.ensure_lookup_table()

        chunk_size = 4096
        k = min(max_influences, n_bones)
        eps = 1e-6

        for start in range(0, n_verts, chunk_size):
            end = min(start + chunk_size, n_verts)
            pts = verts_world[start:end]  # [C, 3]
            diff = pts[:, None, :] - heads[None, :, :]
            t = np.sum(diff * seg[None, :, :], axis=2) / seg_len_sq_safe[None, :]
            t = np.clip(t, 0.0, 1.0)
            closest = heads[None, :, :] + t[:, :, None] * seg[None, :, :]
            dist_sq = np.sum((pts[:, None, :] - closest) ** 2, axis=2)
            dist = np.sqrt(np.maximum(dist_sq, 0.0))

            inv_w = 1.0 / ((dist + eps) ** falloff_power)

            if k < n_bones:
                top_idx = np.argpartition(inv_w, -k, axis=1)[:, -k:]
                row_idx = np.arange(end - start)[:, None]
                top_w = inv_w[row_idx, top_idx]
            else:
                top_idx = np.broadcast_to(np.arange(n_bones), (end - start, n_bones))
                top_w = inv_w

            sums = np.sum(top_w, axis=1, keepdims=True)
            sums = np.where(sums > 1e-12, sums, 1.0)
            norm_w = top_w / sums

            for local_i in range(end - start):
                dv = bm.verts[start + local_i][dlayer]
                for slot in range(k):
                    w = float(norm_w[local_i, slot])
                    if w > 1e-4:
                        dv[vg_ids[int(top_idx[local_i, slot])]] = w

        if bpy.context is not None:
            _ensure_object_mode(bpy.context)
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def _weighted_vertex_ratio(mesh_obj: bpy.types.Object, deform_names: set[str]) -> float:
    n_verts = len(mesh_obj.data.vertices)
    if n_verts == 0:
        return 0.0
    deform_ids = {vg.index for vg in mesh_obj.vertex_groups if vg.name in deform_names}
    if not deform_ids:
        return 0.0
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh_obj.data)
        dlayer = bm.verts.layers.deform.active
        if dlayer is None:
            return 0.0
        weighted = 0
        for v in bm.verts:
            if any(gid in deform_ids and w > 1e-5 for gid, w in v[dlayer].items()):
                weighted += 1
        return weighted / n_verts
    finally:
        bm.free()


def _bake_scale_into_mesh_data(mesh_data: bpy.types.Mesh, scale: Vector) -> None:
    """Multiply mesh vertex coordinates componentwise by object scale."""
    n_verts = len(mesh_data.vertices)
    if n_verts == 0:
        return
    if (
        abs(scale.x - 1.0) <= 1e-6
        and abs(scale.y - 1.0) <= 1e-6
        and abs(scale.z - 1.0) <= 1e-6
    ):
        return
    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh_data.vertices.foreach_get("co", coords)
    coords_3 = coords.reshape((n_verts, 3))
    coords_3[:, 0] *= scale.x
    coords_3[:, 1] *= scale.y
    coords_3[:, 2] *= scale.z
    mesh_data.vertices.foreach_set("co", coords)
    mesh_data.update()


def _build_watertight_proxy(
    context: bpy.types.Context,
    mesh_obj: bpy.types.Object,
    voxel_resolution: int,
    override_voxel_size: float = 0.0,
) -> tuple[bpy.types.Object, float]:
    """Create a temporary watertight voxel-remeshed proxy matching mesh_obj world transform."""
    diag = _world_bbox_diagonal(mesh_obj)
    voxel_size = (
        override_voxel_size
        if override_voxel_size > 0.0
        else max(0.002, min(0.08, diag / max(16, voxel_resolution)))
    )

    loc, rot, scale = mesh_obj.matrix_world.decompose()
    unit_scale_mw = Matrix.LocRotScale(loc, rot, Vector((1.0, 1.0, 1.0)))

    proxy_mesh = mesh_obj.data.copy()
    proxy_mesh.name = f"__CageSkin_ProxyData_{mesh_obj.name}"
    _bake_scale_into_mesh_data(proxy_mesh, scale)

    proxy_obj = bpy.data.objects.new(f"__CageSkin_Proxy_{mesh_obj.name}", proxy_mesh)
    proxy_obj.matrix_world = unit_scale_mw

    # Link to active collection
    col = context.collection or context.scene.collection
    col.objects.link(proxy_obj)

    # Clear vertex groups and shape keys on proxy so remesh & automatic weights start clean
    proxy_obj.vertex_groups.clear()
    if proxy_obj.data.shape_keys is not None:
        proxy_obj.shape_key_clear()

    # Apply Voxel Remesh modifier (retry slightly coarser if empty)
    for attempt in range(3):
        mod = proxy_obj.modifiers.new(name="__CageSkin_Voxel", type="REMESH")
        mod.mode = "VOXEL"
        mod.voxel_size = voxel_size
        mod.adaptivity = 0.0
        mod.use_smooth_shade = False

        bpy.ops.object.select_all(action="DESELECT")
        proxy_obj.select_set(True)
        context.view_layer.objects.active = proxy_obj
        bpy.ops.object.modifier_apply(modifier=mod.name)

        if len(proxy_obj.data.polygons) > 0:
            break
        voxel_size *= 1.8
        # Restore scaled geometry from source before retry
        old_data = proxy_obj.data
        retry_data = mesh_obj.data.copy()
        _bake_scale_into_mesh_data(retry_data, scale)
        proxy_obj.data = retry_data
        bpy.data.meshes.remove(old_data)

    return proxy_obj, voxel_size


def _transfer_weights_bvhtree(
    proxy_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    deform_names: set[str],
    target_vert_indices: Optional[Iterable[int]] = None,
    chunk_size: int = 8192,
    vectorized_min_verts: int = VECTORIZED_TRANSFER_MIN_VERTS,
    overwrite_weights: bool = True,
) -> None:
    """Shape-key-safe weight transfer from proxy_obj to mesh_obj via chunked BVHTree + single-pass bmesh."""
    p_mesh = proxy_obj.data
    m_mesh = mesh_obj.data
    n_pverts = len(p_mesh.vertices)
    n_mverts = len(m_mesh.vertices)
    if len(p_mesh.polygons) == 0 or n_mverts == 0 or n_pverts == 0:
        return

    target_list = None if target_vert_indices is None else list(target_vert_indices)
    n_targets = n_mverts if target_list is None else len(target_list)
    if n_targets >= max(1, int(vectorized_min_verts)):
        _transfer_weights_bvhtree_numpy(
            proxy_obj,
            mesh_obj,
            deform_names,
            target_list,
            chunk_size=chunk_size,
            overwrite_weights=overwrite_weights,
        )
        return

    existing_deform_gids = (
        set()
        if overwrite_weights
        else {vg.index for vg in mesh_obj.vertex_groups if vg.name in deform_names}
    )

    # Map proxy group index -> target VertexGroup index (deform bones only, pre-created before bmesh)
    p_gid_to_t_gid: dict[int, int] = {}
    for pvg in proxy_obj.vertex_groups:
        if pvg.name in deform_names:
            tvg = mesh_obj.vertex_groups.get(pvg.name)
            if tvg is None:
                tvg = mesh_obj.vertex_groups.new(name=pvg.name)
            p_gid_to_t_gid[pvg.index] = tvg.index

    if not p_gid_to_t_gid:
        return

    # Pre-cache proxy vertex deform weights via bmesh deform layer
    p_vert_weights: list[list[tuple[int, float]]] = [[] for _ in range(n_pverts)]
    bm_p = bmesh.new()
    try:
        bm_p.from_mesh(p_mesh)
        dlayer_p = bm_p.verts.layers.deform.active
        if dlayer_p is None:
            return
        for pv in bm_p.verts:
            dv = pv[dlayer_p]
            if dv:
                entries = [
                    (p_gid_to_t_gid[pg_idx], float(gw))
                    for pg_idx, gw in dv.items()
                    if pg_idx in p_gid_to_t_gid and gw > 1e-5
                ]
                if entries:
                    p_vert_weights[pv.index] = entries
    finally:
        bm_p.free()

    # Build BVHTree from proxy world coords
    p_coords = np.empty(n_pverts * 3, dtype=np.float32)
    p_mesh.vertices.foreach_get("co", p_coords)
    p_local = p_coords.astype(np.float64).reshape((n_pverts, 3))
    p_mw = np.asarray(proxy_obj.matrix_world, dtype=np.float64)
    p_verts_w_np = p_local @ p_mw[:3, :3].T + p_mw[:3, 3]
    p_verts_w = [Vector((float(x), float(y), float(z))) for x, y, z in p_verts_w_np.tolist()]
    p_polys = [tuple(poly.vertices) for poly in p_mesh.polygons]
    bvh = BVHTree.FromPolygons(p_verts_w, p_polys)

    if target_list is None:
        t_indices = np.arange(n_mverts, dtype=np.int32)
    else:
        t_indices = np.asarray(target_list, dtype=np.int32)
    if len(t_indices) == 0:
        return

    m_coords = np.empty(n_mverts * 3, dtype=np.float32)
    m_mesh.vertices.foreach_get("co", m_coords)
    m_local = m_coords.astype(np.float64).reshape((n_mverts, 3))
    m_mw = np.asarray(mesh_obj.matrix_world, dtype=np.float64)
    m_mw3 = m_mw[:3, :3].T
    m_mw_t = m_mw[:3, 3]

    csize = max(1, int(chunk_size))
    bm_m = bmesh.new()
    try:
        bm_m.from_mesh(m_mesh)
        dlayer_m = bm_m.verts.layers.deform.verify()
        bm_m.verts.ensure_lookup_table()
        bm_verts = bm_m.verts
        bvh_find = bvh.find_nearest
        changed = False

        for start in range(0, len(t_indices), csize):
            end = min(start + csize, len(t_indices))
            idx_chunk = t_indices[start:end]
            pts_w = m_local[idx_chunk] @ m_mw3 + m_mw_t

            for v_idx_np, pt in zip(idx_chunk.tolist(), pts_w.tolist()):
                dv = bm_verts[v_idx_np][dlayer_m]
                if existing_deform_gids and any(
                    gid in existing_deform_gids and w > 1e-5 for gid, w in dv.items()
                ):
                    continue
                loc, _norm, poly_idx, _dist = bvh_find(pt)
                if poly_idx is None:
                    continue
                poly_verts = p_polys[poly_idx]
                acc: dict[int, float] = {}
                w_sum = 0.0
                for pv_idx in poly_verts:
                    d = (loc - p_verts_w[pv_idx]).length
                    inv_d = 1.0 / (d + 1e-5)
                    w_sum += inv_d
                    for t_gid, gw in p_vert_weights[pv_idx]:
                        acc[t_gid] = acc.get(t_gid, 0.0) + gw * inv_d
                if w_sum > 0.0 and acc:
                    inv_total = 1.0 / w_sum
                    for t_gid, val in acc.items():
                        w = val * inv_total
                        if w > 1e-5:
                            dv[t_gid] = w
                            changed = True

        if changed:
            if bpy.context is not None:
                _ensure_object_mode(bpy.context)
            bm_m.to_mesh(m_mesh)
            m_mesh.update()
    finally:
        bm_m.free()


def _dense_proxy_weight_matrix(
    proxy_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    deform_names: set[str],
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Return (target_group_ids, dense (n_verts, n_groups) proxy deform weight matrix)."""
    p_gid_to_t_gid: dict[int, int] = {}
    for pvg in proxy_obj.vertex_groups:
        if pvg.name in deform_names:
            tvg = mesh_obj.vertex_groups.get(pvg.name)
            if tvg is None:
                tvg = mesh_obj.vertex_groups.new(name=pvg.name)
            p_gid_to_t_gid[pvg.index] = tvg.index
    if not p_gid_to_t_gid:
        return None

    n_pverts = len(proxy_obj.data.vertices)
    gids = np.asarray(sorted(set(p_gid_to_t_gid.values())), dtype=np.int32)
    col_of_gid = {int(gid): col for col, gid in enumerate(gids.tolist())}
    p_col = {pg: col_of_gid[tg] for pg, tg in p_gid_to_t_gid.items()}
    wmat = np.zeros((n_pverts, len(gids)), dtype=np.float32)

    bm_p = bmesh.new()
    try:
        bm_p.from_mesh(proxy_obj.data)
        dlayer_p = bm_p.verts.layers.deform.active
        if dlayer_p is None:
            return None
        for pv in bm_p.verts:
            dv = pv[dlayer_p]
            if not dv:
                continue
            row = wmat[pv.index]
            for pg_idx, gw in dv.items():
                col = p_col.get(pg_idx)
                if col is not None and gw > 1e-5:
                    row[col] = gw
    finally:
        bm_p.free()
    return gids, wmat


def _transfer_weights_bvhtree_numpy(
    proxy_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    deform_names: set[str],
    target_vert_indices: Optional[list[int]] = None,
    chunk_size: int = 16384,
    overwrite_weights: bool = True,
) -> None:
    """Chunked numpy BVHTree weight transfer for high-density meshes (shape-key safe).

    Same inverse-distance result as `_transfer_weights_bvhtree`, but the per-vertex face
    blend is evaluated as padded numpy arrays instead of Python dicts, which keeps 100k+
    triangle sculpts inside the 1.5 s budget.
    """
    p_mesh = proxy_obj.data
    m_mesh = mesh_obj.data
    n_pverts = len(p_mesh.vertices)
    n_mverts = len(m_mesh.vertices)
    if len(p_mesh.polygons) == 0 or n_mverts == 0 or n_pverts == 0:
        return

    existing_deform_gids = (
        set()
        if overwrite_weights
        else {vg.index for vg in mesh_obj.vertex_groups if vg.name in deform_names}
    )

    dense = _dense_proxy_weight_matrix(proxy_obj, mesh_obj, deform_names)
    if dense is None:
        return
    gids, wmat = dense
    n_groups = wmat.shape[1]
    if n_groups == 0:
        return

    p_coords = np.empty(n_pverts * 3, dtype=np.float32)
    p_mesh.vertices.foreach_get("co", p_coords)
    p_local = p_coords.astype(np.float64).reshape((n_pverts, 3))
    p_mw = np.asarray(proxy_obj.matrix_world, dtype=np.float64)
    p_verts_w_np = p_local @ p_mw[:3, :3].T + p_mw[:3, 3]
    p_verts_w = [Vector((float(x), float(y), float(z))) for x, y, z in p_verts_w_np.tolist()]
    p_polys = [tuple(poly.vertices) for poly in p_mesh.polygons]
    bvh = BVHTree.FromPolygons(p_verts_w, p_polys)
    bvh_find = bvh.find_nearest

    max_loop = max(len(poly_verts) for poly_verts in p_polys)
    face_idx_arr = np.zeros((len(p_polys), max_loop), dtype=np.int32)
    face_mask = np.zeros((len(p_polys), max_loop), dtype=np.float64)
    for fidx, poly_verts in enumerate(p_polys):
        n_l = len(poly_verts)
        face_idx_arr[fidx, :n_l] = poly_verts
        face_mask[fidx, :n_l] = 1.0

    if target_vert_indices is None:
        t_indices = np.arange(n_mverts, dtype=np.int32)
    else:
        t_indices = np.asarray(target_vert_indices, dtype=np.int32)
    if len(t_indices) == 0:
        return

    m_coords = np.empty(n_mverts * 3, dtype=np.float32)
    m_mesh.vertices.foreach_get("co", m_coords)
    m_local = m_coords.astype(np.float64).reshape((n_mverts, 3))
    m_mw = np.asarray(mesh_obj.matrix_world, dtype=np.float64)
    m_mw3 = m_mw[:3, :3].T
    m_mw_t = m_mw[:3, 3]

    # Per-face arrays are built once, so every chunk is pure numpy gathers.
    face_pts_all = p_verts_w_np[face_idx_arr]
    face_w_all = wmat[face_idx_arr].astype(np.float64)

    csize = max(1, int(chunk_size))
    bm_m = bmesh.new()
    try:
        bm_m.from_mesh(m_mesh)
        dlayer_m = bm_m.verts.layers.deform.verify()
        bm_m.verts.ensure_lookup_table()
        if existing_deform_gids:
            keep_idx = [
                vi
                for vi in t_indices.tolist()
                if not any(
                    gid in existing_deform_gids and w > 1e-5
                    for gid, w in bm_m.verts[vi][dlayer_m].items()
                )
            ]
            if not keep_idx:
                return
            t_indices = np.asarray(keep_idx, dtype=np.int32)

        changed = False
        for start in range(0, len(t_indices), csize):
            idx_chunk = t_indices[start : start + csize]
            pts_w = m_local[idx_chunk] @ m_mw3 + m_mw_t
            n_pts = len(idx_chunk)
            locs = np.zeros((n_pts, 3), dtype=np.float64)
            polys = np.full(n_pts, -1, dtype=np.int64)
            for pt_i, pt in enumerate(pts_w.tolist()):
                loc, _norm, poly_idx, _dist = bvh_find(pt)
                if poly_idx is None or loc is None:
                    continue
                polys[pt_i] = poly_idx
                locs[pt_i, 0] = loc[0]
                locs[pt_i, 1] = loc[1]
                locs[pt_i, 2] = loc[2]

            valid = np.nonzero(polys >= 0)[0]
            if len(valid) == 0:
                continue

            face_i = polys[valid]
            delta = locs[valid][:, None, :] - face_pts_all[face_i]
            dists = np.sqrt(np.einsum("mld,mld->ml", delta, delta))
            inv_d = face_mask[face_i] / (dists + 1e-5)
            w_sum = inv_d.sum(axis=1)
            ok_rows = w_sum > 0.0
            if not np.any(ok_rows):
                continue

            blended = np.einsum("ml,mlg->mg", inv_d, face_w_all[face_i])
            blended /= np.where(ok_rows, w_sum, 1.0)[:, None]

            vert_ids = idx_chunk[valid]
            hot_mask = blended > 1e-5
            row_counts = np.count_nonzero(hot_mask, axis=1)
            hot_rows, hot_cols = np.nonzero(hot_mask)
            if len(hot_rows) == 0:
                continue
            hot_values = blended[hot_rows, hot_cols]
            ends = np.cumsum(row_counts)
            starts = ends - row_counts
            value_list = hot_values.tolist()
            col_list = hot_cols.tolist()
            bm_verts = bm_m.verts
            gids_l = gids.tolist()
            for row_i, s_i, e_i in zip(range(len(vert_ids)), starts.tolist(), ends.tolist()):
                if s_i == e_i:
                    continue
                dv = bm_verts[int(vert_ids[row_i])][dlayer_m]
                for entry in range(s_i, e_i):
                    dv[gids_l[col_list[entry]]] = value_list[entry]
                changed = True

        if changed:
            if bpy.context is not None:
                _ensure_object_mode(bpy.context)
            bm_m.to_mesh(m_mesh)
            m_mesh.update()
    finally:
        bm_m.free()


def _copy_batch_weights_direct(
    batch_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    batch_verts_sorted: list[int],
    deform_names: set[str],
) -> None:
    """Copy deform weights 1:1 from batch_obj vertices to mesh_obj batch_verts_sorted."""
    b_to_t_gid: dict[int, int] = {}
    for bvg in batch_obj.vertex_groups:
        if bvg.name in deform_names:
            tvg = mesh_obj.vertex_groups.get(bvg.name)
            if tvg is None:
                tvg = mesh_obj.vertex_groups.new(name=bvg.name)
            b_to_t_gid[bvg.index] = tvg.index

    if not b_to_t_gid or not batch_verts_sorted:
        return

    bm_b = bmesh.new()
    bm_m = bmesh.new()
    try:
        bm_b.from_mesh(batch_obj.data)
        dlayer_b = bm_b.verts.layers.deform.active
        if dlayer_b is None:
            return
        bm_b.verts.ensure_lookup_table()

        bm_m.from_mesh(mesh_obj.data)
        dlayer_m = bm_m.verts.layers.deform.verify()
        bm_m.verts.ensure_lookup_table()

        for local_idx, orig_idx in enumerate(batch_verts_sorted):
            src_dv = bm_b.verts[local_idx][dlayer_b]
            if not src_dv:
                continue
            dst_dv = bm_m.verts[orig_idx][dlayer_m]
            for bg_idx, w in src_dv.items():
                t_gid = b_to_t_gid.get(bg_idx)
                if t_gid is not None and w > 1e-5:
                    dst_dv[t_gid] = float(w)

        if bpy.context is not None:
            _ensure_object_mode(bpy.context)
        bm_m.to_mesh(mesh_obj.data)
        mesh_obj.data.update()
    finally:
        bm_m.free()
        bm_b.free()


def _transfer_weights_from_proxy(
    context: bpy.types.Context,
    proxy_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    deform_names: set[str],
    overwrite_weights: bool = True,
    target_vert_indices: Optional[Iterable[int]] = None,
) -> None:
    """Transfer deform vertex groups from proxy_obj to mesh_obj without altering UVs/topology."""
    if overwrite_weights:
        for vg in list(mesh_obj.vertex_groups):
            if vg.name in deform_names:
                mesh_obj.vertex_groups.remove(vg)

    # Pre-create target vertex groups matching proxy deform groups
    for pvg in proxy_obj.vertex_groups:
        if pvg.name in deform_names and mesh_obj.vertex_groups.get(pvg.name) is None:
            mesh_obj.vertex_groups.new(name=pvg.name)

    # Blender forbids modifier_apply on meshes with Shape Keys or partial vertex subsets,
    # and DATA_TRANSFER wipes non-deform vertex groups or existing deform weights -> BVHTree
    has_non_deform = any(vg.name not in deform_names for vg in mesh_obj.vertex_groups)
    if (
        mesh_obj.data.shape_keys is not None
        or target_vert_indices is not None
        or has_non_deform
        or not overwrite_weights
    ):
        _transfer_weights_bvhtree(
            proxy_obj,
            mesh_obj,
            deform_names,
            target_vert_indices=target_vert_indices,
            overwrite_weights=overwrite_weights,
        )
        return

    mod = mesh_obj.modifiers.new(name="__CageSkin_Transfer", type="DATA_TRANSFER")
    mod.object = proxy_obj
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"
    mod.layers_vgroup_select_src = "ALL"
    mod.layers_vgroup_select_dst = "NAME"

    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    context.view_layer.objects.active = mesh_obj
    if len(mesh_obj.modifiers) > 1:
        bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def _bind_armature_modifier(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    parent_to_armature: bool = True,
) -> str:
    """Ensure mesh_obj has an Armature modifier targeting armature_obj."""
    arm_mod = None
    for mod in mesh_obj.modifiers:
        if mod.type == "ARMATURE":
            arm_mod = mod
            break
    if arm_mod is None:
        arm_mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = armature_obj
    arm_mod.use_vertex_groups = True

    if parent_to_armature and mesh_obj.parent != armature_obj:
        world_mat = mesh_obj.matrix_world.copy()
        mesh_obj.parent = armature_obj
        mesh_obj.parent_type = "OBJECT"
        mesh_obj.matrix_parent_inverse = armature_obj.matrix_world.inverted_safe()
        mesh_obj.matrix_world = world_mat

    return arm_mod.name


def _bboxes_overlap_expanded(a: IslandInfo, b: IslandInfo, pad: float) -> bool:
    return (
        a.bbox_max.x + pad >= b.bbox_min.x - pad
        and b.bbox_max.x + pad >= a.bbox_min.x - pad
        and a.bbox_max.y + pad >= b.bbox_min.y - pad
        and b.bbox_max.y + pad >= a.bbox_min.y - pad
        and a.bbox_max.z + pad >= b.bbox_min.z - pad
        and b.bbox_max.z + pad >= a.bbox_min.z - pad
    )


def _group_soft_islands_into_batches(
    soft_islands: list[IslandInfo],
    pad: float,
) -> list[list[IslandInfo]]:
    """Greedy bbox-proximity batching: islands share a batch only if expanded AABBs do not overlap."""
    batches: list[list[IslandInfo]] = []
    for isl in soft_islands:
        placed = False
        for batch in batches:
            if not any(_bboxes_overlap_expanded(isl, other, pad) for other in batch):
                batch.append(isl)
                placed = True
                break
        if not placed:
            batches.append([isl])
    return batches


def _create_batch_source_object(
    mesh_obj: bpy.types.Object,
    batch_islands: list[IslandInfo],
    batch_idx: int,
) -> tuple[bpy.types.Object, bpy.types.Mesh, list[int]]:
    """Create a temporary Mesh/Object containing ONLY vertices and faces from batch_islands."""
    batch_verts = sorted({v_idx for isl in batch_islands for v_idx in isl.vert_indices})
    src_mesh = mesh_obj.data
    n_src_verts = len(src_mesh.vertices)

    if len(batch_verts) == n_src_verts and n_src_verts > 0:
        batch_mesh = src_mesh.copy()
        batch_mesh.name = f"__CageSkin_BatchData_{mesh_obj.name}_{batch_idx}"
    else:
        batch_faces = sorted({f_idx for isl in batch_islands for f_idx in isl.face_indices})
        batch_mesh = bpy.data.meshes.new(
            f"__CageSkin_BatchData_{mesh_obj.name}_{batch_idx}"
        )
        if batch_verts:
            v_arr = np.asarray(batch_verts, dtype=np.int32)
            coords = np.empty(n_src_verts * 3, dtype=np.float32)
            src_mesh.vertices.foreach_get("co", coords)
            sub_coords = np.ascontiguousarray(coords.reshape((n_src_verts, 3))[v_arr])

            batch_mesh.vertices.add(len(v_arr))
            batch_mesh.vertices.foreach_set("co", sub_coords.ravel())

            if batch_faces:
                n_src_polys = len(src_mesh.polygons)
                n_src_loops = len(src_mesh.loops)
                loop_start = np.empty(n_src_polys, dtype=np.int32)
                loop_total = np.empty(n_src_polys, dtype=np.int32)
                src_mesh.polygons.foreach_get("loop_start", loop_start)
                src_mesh.polygons.foreach_get("loop_total", loop_total)
                src_loop_verts = np.empty(n_src_loops, dtype=np.int32)
                src_mesh.loops.foreach_get("vertex_index", src_loop_verts)

                orig_to_local = np.full(n_src_verts, -1, dtype=np.int32)
                orig_to_local[v_arr] = np.arange(len(v_arr), dtype=np.int32)

                face_arr = np.asarray(batch_faces, dtype=np.int32)
                sub_starts_src = loop_start[face_arr]
                sub_totals = loop_total[face_arr]

                if int(sub_totals.min()) == 3 and int(sub_totals.max()) == 3:
                    n_f = len(face_arr)
                    sub_loop_start = np.arange(0, n_f * 3, 3, dtype=np.int32)
                    src_idx = (
                        sub_starts_src[:, None] + np.arange(3, dtype=np.int32)[None, :]
                    ).ravel()
                    total_sub_loops = n_f * 3
                else:
                    sub_loop_start = np.empty(len(face_arr), dtype=np.int32)
                    sub_loop_start[0] = 0
                    if len(face_arr) > 1:
                        np.cumsum(sub_totals[:-1], out=sub_loop_start[1:])
                    total_sub_loops = int(sub_loop_start[-1] + sub_totals[-1])
                    src_idx = np.repeat(
                        sub_starts_src - sub_loop_start, sub_totals
                    ) + np.arange(total_sub_loops, dtype=np.int32)

                sub_loop_verts = orig_to_local[src_loop_verts[src_idx]]

                batch_mesh.loops.add(total_sub_loops)
                batch_mesh.loops.foreach_set("vertex_index", sub_loop_verts)
                batch_mesh.polygons.add(len(face_arr))
                batch_mesh.polygons.foreach_set("loop_start", sub_loop_start)
                batch_mesh.polygons.foreach_set("loop_total", sub_totals)

            batch_mesh.update(calc_edges=False)

    batch_obj = bpy.data.objects.new(
        f"__CageSkin_Batch_{mesh_obj.name}_{batch_idx}", batch_mesh
    )
    batch_obj.matrix_world = mesh_obj.matrix_world.copy()
    return batch_obj, batch_mesh, batch_verts


def proxy_skin_mesh(
    context: bpy.types.Context,
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    voxel_resolution: int = 64,
    override_voxel_size: float = 0.0,
    max_influences: int = 4,
    overwrite_weights: bool = True,
    parent_to_armature: bool = True,
    force_distance_fallback: bool = False,
    rigid_island_mode: str = "AUTO",
    anti_bleed: bool = True,
    anti_bleed_normal_angle: float = 110.0,
    anti_bleed_detour_ratio: float = 2.8,
    protect_small_parts: bool = True,
    dust_volume_ratio: float = 0.001,
    high_density_mode: bool = False,
) -> ProxySkinResult:
    """Skin a messy/non-manifold AI mesh via watertight proxy + UV-preserving weight transfer."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")
    if armature_obj is None or armature_obj.type != "ARMATURE":
        raise ValueError("armature_obj must be a valid ARMATURE object")

    deform_names = {b.name for b in armature_obj.data.bones if b.use_deform}
    if not deform_names:
        raise ValueError(f"Armature '{armature_obj.name}' has no deform bones (use_deform=True)")

    prev_active = context.view_layer.objects.active
    prev_selected = [obj for obj in context.selected_objects]
    _ensure_object_mode(context)

    temp_object_names: list[str] = []
    temp_mesh_names: list[str] = []
    try:
        use_high_density = bool(
            high_density_mode or len(mesh_obj.data.polygons) >= 50_000
        )
        mesh_diag = _world_bbox_diagonal(mesh_obj)
        voxel_size = (
            override_voxel_size
            if override_voxel_size > 0.0
            else max(0.002, min(0.08, mesh_diag / max(16, voxel_resolution)))
        )
        boost = mesh_diag < 0.3

        analysis = segment_mesh_islands(mesh_obj, armature_obj=armature_obj)
        classify_islands(
            analysis,
            mesh_diag,
            dust_volume_ratio=dust_volume_ratio,
            protect_small_parts=protect_small_parts,
            rigid_island_mode=rigid_island_mode,
        )

        has_non_deform_groups = any(
            vg.name not in deform_names for vg in mesh_obj.vertex_groups
        )
        if overwrite_weights:
            for vg in list(mesh_obj.vertex_groups):
                if vg.name in deform_names:
                    mesh_obj.vertex_groups.remove(vg)

        soft_islands = [
            isl for isl in analysis.islands if isl.classification in ("MAIN", "PROTECTED_SMALL")
        ]
        if soft_islands:
            if anti_bleed and len(soft_islands) > 1:
                batches = _group_soft_islands_into_batches(
                    soft_islands, pad=3.0 * voxel_size
                )
            else:
                batches = [soft_islands]
        else:
            batches = []

        can_use_full_data_transfer = bool(
            overwrite_weights
            and not has_non_deform_groups
            and mesh_obj.data.shape_keys is None
            and len(batches) == 1
        )

        rigid_islands_bound = 0
        if not can_use_full_data_transfer and analysis.rigid_accessory_ids:
            rigid_res = bind_rigid_islands(
                mesh_obj,
                armature_obj,
                analysis,
                overwrite_weights=overwrite_weights,
            )
            rigid_islands_bound = rigid_res.rigid_islands_bound

        total_proxy_verts = 0
        total_proxy_faces = 0
        voxel_used_report = voxel_size
        skin_method = "DISTANCE_FALLBACK" if (force_distance_fallback or not batches) else "BONE_HEAT_PROXY"
        total_mesh_verts = len(mesh_obj.data.vertices)
        chunk_sz = (
            HIGH_DENSITY_TRANSFER_CHUNK_VERTS
            if use_high_density
            else DEFAULT_TRANSFER_CHUNK_VERTS
        )

        for batch_idx, batch_islands in enumerate(batches):
            batch_obj, batch_mesh, batch_verts = _create_batch_source_object(
                mesh_obj, batch_islands, batch_idx
            )
            temp_object_names.append(batch_obj.name)
            temp_mesh_names.append(batch_mesh.name)

            proxy_obj, batch_voxel_used = _build_watertight_proxy(
                context,
                batch_obj,
                voxel_resolution=voxel_resolution,
                override_voxel_size=voxel_size,
            )
            temp_object_names.append(proxy_obj.name)
            if proxy_obj.data is not None:
                temp_mesh_names.append(proxy_obj.data.name)

            p_verts = len(proxy_obj.data.vertices)
            p_faces = len(proxy_obj.data.polygons)
            total_proxy_verts += p_verts
            total_proxy_faces += p_faces

            batch_method = "BONE_HEAT_PROXY"
            bone_heat_ok = False
            if not force_distance_fallback and p_faces > 0:
                arm_orig_scale = armature_obj.scale.copy()
                proxy_orig_scale = proxy_obj.scale.copy()
                proxy_orig_mw = proxy_obj.matrix_world.copy()
                try:
                    if boost:
                        arm_loc = armature_obj.matrix_world.translation.copy()
                        proxy_loc = proxy_orig_mw.translation
                        armature_obj.scale = arm_orig_scale * 10.0
                        proxy_obj.scale = proxy_orig_scale * 10.0
                        proxy_obj.location = arm_loc + (proxy_loc - arm_loc) * 10.0
                        context.view_layer.update()

                    bpy.ops.object.select_all(action="DESELECT")
                    proxy_obj.select_set(True)
                    armature_obj.select_set(True)
                    context.view_layer.objects.active = armature_obj
                    try:
                        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
                    except RuntimeError:
                        pass
                finally:
                    if boost:
                        proxy_obj.parent = None
                        armature_obj.scale = arm_orig_scale
                        proxy_obj.matrix_world = proxy_orig_mw
                        context.view_layer.update()

                ratio = _weighted_vertex_ratio(proxy_obj, deform_names)
                bone_heat_ok = ratio >= 0.85

            if not bone_heat_ok:
                batch_method = "DISTANCE_FALLBACK"
                if p_faces > 0:
                    proxy_obj.vertex_groups.clear()
                    _apply_distance_weights_numpy(
                        proxy_obj,
                        armature_obj,
                        max_influences=max_influences,
                    )
                else:
                    batch_obj.vertex_groups.clear()
                    _apply_distance_weights_numpy(
                        batch_obj,
                        armature_obj,
                        max_influences=max_influences,
                    )

            is_main_batch = any(
                isl.island_id == analysis.main_island_id for isl in batch_islands
            )
            if is_main_batch or batch_idx == 0:
                voxel_used_report = batch_voxel_used
            if is_main_batch and not force_distance_fallback:
                skin_method = batch_method

            is_strict_subset = len(batch_verts) < total_mesh_verts
            if p_faces > 0:
                if can_use_full_data_transfer:
                    _transfer_weights_from_proxy(
                        context,
                        proxy_obj,
                        mesh_obj,
                        deform_names=deform_names,
                        overwrite_weights=True,
                        target_vert_indices=None,
                    )
                else:
                    _transfer_weights_bvhtree(
                        proxy_obj,
                        mesh_obj,
                        deform_names=deform_names,
                        target_vert_indices=(batch_verts if is_strict_subset else None),
                        chunk_size=chunk_sz,
                        overwrite_weights=overwrite_weights,
                    )
            else:
                _copy_batch_weights_direct(
                    batch_obj,
                    mesh_obj,
                    batch_verts,
                    deform_names=deform_names,
                )

        if can_use_full_data_transfer and analysis.rigid_accessory_ids:
            rigid_res = bind_rigid_islands(
                mesh_obj,
                armature_obj,
                analysis,
                overwrite_weights=True,
            )
            rigid_islands_bound = rigid_res.rigid_islands_bound

        anti_bleed_pruned = 0
        if anti_bleed and soft_islands:
            ab_res = filter_fused_limb_bleed(
                mesh_obj,
                armature_obj,
                analysis,
                voxel_size=voxel_size,
                normal_angle_deg=anti_bleed_normal_angle,
                detour_ratio=anti_bleed_detour_ratio,
            )
            anti_bleed_pruned = ab_res.pruned_entries

        arm_mod_name = _bind_armature_modifier(
            mesh_obj,
            armature_obj,
            parent_to_armature=parent_to_armature,
        )

        qa = run_weight_qa(
            mesh_obj,
            armature_obj=armature_obj,
            max_influences=max_influences,
            rescue_orphans=True,
            vert_to_island=analysis.vert_to_island,
        )

        return ProxySkinResult(
            proxy_verts=total_proxy_verts,
            proxy_faces=total_proxy_faces,
            voxel_size_used=round(voxel_used_report, 5),
            skin_method=skin_method,
            armature_modifier_name=arm_mod_name,
            qa=qa,
            rigid_islands_bound=rigid_islands_bound,
            anti_bleed_pruned=anti_bleed_pruned,
            high_density_used=use_high_density,
        )
    finally:
        # Always destroy temporary batch/proxy objects and their mesh datablocks
        for obj_name in temp_object_names:
            tmp_obj = bpy.data.objects.get(obj_name)
            if tmp_obj is not None:
                p_data = tmp_obj.data
                bpy.data.objects.remove(tmp_obj, do_unlink=True)
                if p_data is not None and p_data.users == 0:
                    bpy.data.meshes.remove(p_data)
        for mesh_name in temp_mesh_names:
            tmp_mesh = bpy.data.meshes.get(mesh_name)
            if tmp_mesh is not None and tmp_mesh.users == 0:
                bpy.data.meshes.remove(tmp_mesh)

        # Restore selection and active object
        try:
            bpy.ops.object.select_all(action="DESELECT")
            for obj in prev_selected:
                if obj is not None and obj.name in bpy.data.objects:
                    obj.select_set(True)
            if prev_active is not None and prev_active.name in bpy.data.objects:
                context.view_layer.objects.active = prev_active
        except RuntimeError:
            pass
