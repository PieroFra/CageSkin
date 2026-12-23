"""Post-skinning weight QA: orphan rescue, 4-influence cap, normalization."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import bmesh
import bpy
from mathutils.kdtree import KDTree
import numpy as np

from .cageskin_islands import _build_mesh_seam_csr


@dataclass
class WeightQAResult:
    total_verts: int
    orphans_before: int
    orphans_rescued: int
    orphans_after: int
    over_limit_before: int
    over_limit_after: int
    max_influences_after: int
    normalized_verts: int


def _deform_group_indices(
    mesh_obj: bpy.types.Object,
    armature_obj: Optional[bpy.types.Object] = None,
) -> set[int]:
    if armature_obj is not None and armature_obj.type == "ARMATURE":
        deform_names = {b.name for b in armature_obj.data.bones if b.use_deform}
        return {vg.index for vg in mesh_obj.vertex_groups if vg.name in deform_names}
    return {vg.index for vg in mesh_obj.vertex_groups}


def _ensure_object_mode_safe() -> None:
    try:
        if bpy.context is not None and bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
    except (AttributeError, RuntimeError):
        pass


def _find_orphan_sources(
    mesh: bpy.types.Mesh,
    matrix_world,
    weighted_indices: list[int],
    orphan_indices: list[int],
    vert_to_island: Optional[dict[int, int]],
    seam_weld_eps: float,
) -> dict[int, int]:
    orphan_source: dict[int, int] = {}
    if vert_to_island is not None:
        pos_w_np, indptr, nbrs, _dists = _build_mesh_seam_csr(
            mesh, matrix_world, seam_weld_eps=seam_weld_eps
        )
        indptr_l = indptr.tolist()
        nbrs_l = nbrs.tolist()

        # 1) Topological multi-source BFS along same-island seam-stitched edges
        src_map: dict[int, int] = {w_idx: w_idx for w_idx in weighted_indices}
        queue: deque[int] = deque(weighted_indices)
        while queue:
            cur = queue.popleft()
            cur_isl = vert_to_island.get(cur)
            cur_src = src_map[cur]
            for k in range(indptr_l[cur], indptr_l[cur + 1]):
                nb = nbrs_l[k]
                if nb not in src_map and vert_to_island.get(nb) == cur_isl:
                    src_map[nb] = cur_src
                    queue.append(nb)

        remaining_by_island: dict[int, list[int]] = {}
        for o_idx in orphan_indices:
            src = src_map.get(o_idx)
            if src is not None:
                orphan_source[o_idx] = src
            else:
                remaining_by_island.setdefault(vert_to_island.get(o_idx, -1), []).append(o_idx)

        # 2) Per-island KDTree for disconnected patches on the same island
        global_fallback_orphans: list[int] = []
        if remaining_by_island:
            weighted_by_island: dict[int, list[int]] = {}
            for w_idx in weighted_indices:
                weighted_by_island.setdefault(vert_to_island.get(w_idx, -1), []).append(w_idx)

            for isl_id, isl_orphans in remaining_by_island.items():
                isl_weighted = weighted_by_island.get(isl_id)
                if not isl_weighted:
                    global_fallback_orphans.extend(isl_orphans)
                    continue
                isl_kd = KDTree(len(isl_weighted))
                for w_idx in isl_weighted:
                    isl_kd.insert(pos_w_np[w_idx], w_idx)
                isl_kd.balance()
                for o_idx in isl_orphans:
                    _co, nearest_w, _dist = isl_kd.find(pos_w_np[o_idx])
                    orphan_source[o_idx] = nearest_w

        # 3) Global KDTree fallback ONLY for islands with 0 weighted vertices
        if global_fallback_orphans:
            global_kd = KDTree(len(weighted_indices))
            for w_idx in weighted_indices:
                global_kd.insert(pos_w_np[w_idx], w_idx)
            global_kd.balance()
            for o_idx in global_fallback_orphans:
                _co, nearest_w, _dist = global_kd.find(pos_w_np[o_idx])
                orphan_source[o_idx] = nearest_w
    else:
        n_verts = len(mesh.vertices)
        coords = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        coords_list = coords.astype(np.float64).reshape((n_verts, 3)).tolist()
        kd = KDTree(len(weighted_indices))
        for v_idx in weighted_indices:
            kd.insert(coords_list[v_idx], v_idx)
        kd.balance()
        for o_idx in orphan_indices:
            _co, nearest_v_idx, _dist = kd.find(coords_list[o_idx])
            orphan_source[o_idx] = nearest_v_idx

    return orphan_source


def inspect_weights(
    mesh_obj: bpy.types.Object,
    armature_obj: Optional[bpy.types.Object] = None,
    max_influences: int = 4,
    eps: float = 1e-4,
) -> tuple[list[int], int, int]:
    """Return (orphan_vert_indices, over_limit_count, max_influences_seen)."""
    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return [], 0, 0

    deform_ids = _deform_group_indices(mesh_obj, armature_obj)
    if not deform_ids:
        return list(range(n_verts)), 0, 0

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        dlayer = bm.verts.layers.deform.active
        if dlayer is None:
            return list(range(n_verts)), 0, 0

        orphans: list[int] = []
        over_limit = 0
        max_seen = 0
        for v in bm.verts:
            dv = v[dlayer]
            count = 0
            for gid, w in dv.items():
                if gid in deform_ids and w >= eps:
                    count += 1
            if count == 0:
                orphans.append(v.index)
            else:
                if count > max_influences:
                    over_limit += 1
                if count > max_seen:
                    max_seen = count
        return orphans, over_limit, max_seen
    finally:
        bm.free()


def rescue_orphan_vertices(
    mesh_obj: bpy.types.Object,
    armature_obj: Optional[bpy.types.Object] = None,
    eps: float = 1e-4,
    vert_to_island: Optional[dict[int, int]] = None,
    seam_weld_eps: float = 1e-5,
) -> int:
    """Copy deform weights from topological same-island neighbors first, then per-island KDTree."""
    mesh = mesh_obj.data
    deform_ids = _deform_group_indices(mesh_obj, armature_obj)
    if not deform_ids or len(mesh.vertices) == 0:
        return 0

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        dlayer = bm.verts.layers.deform.active
        if dlayer is None:
            return 0
        bm.verts.ensure_lookup_table()

        weighted_indices: list[int] = []
        orphan_indices: list[int] = []
        for v in bm.verts:
            dv = v[dlayer]
            if any(gid in deform_ids and w >= eps for gid, w in dv.items()):
                weighted_indices.append(v.index)
            else:
                orphan_indices.append(v.index)

        if not orphan_indices or not weighted_indices:
            return 0

        orphan_source = _find_orphan_sources(
            mesh,
            mesh_obj.matrix_world,
            weighted_indices,
            orphan_indices,
            vert_to_island=vert_to_island,
            seam_weld_eps=seam_weld_eps,
        )

        rescued = 0
        for o_idx in orphan_indices:
            nearest_v_idx = orphan_source.get(o_idx)
            if nearest_v_idx is None:
                continue
            src_dv = bm.verts[nearest_v_idx][dlayer]
            dst_dv = bm.verts[o_idx][dlayer]
            copied = False
            for gid, w in src_dv.items():
                if gid in deform_ids and w >= eps:
                    dst_dv[gid] = float(w)
                    copied = True
            if copied:
                rescued += 1

        if rescued > 0:
            _ensure_object_mode_safe()
            bm.to_mesh(mesh)
            mesh.update()

        return rescued
    finally:
        bm.free()


def clamp_and_normalize_weights(
    mesh_obj: bpy.types.Object,
    armature_obj: Optional[bpy.types.Object] = None,
    max_influences: int = 4,
    min_weight: float = 1e-4,
) -> int:
    """Cap deform influences per vertex to `max_influences` and normalize sum to 1.0."""
    mesh = mesh_obj.data
    deform_ids = _deform_group_indices(mesh_obj, armature_obj)
    if not deform_ids or len(mesh.vertices) == 0:
        return 0

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        dlayer = bm.verts.layers.deform.active
        if dlayer is None:
            return 0

        normalized = 0
        changed = False

        for v in bm.verts:
            dv = v[dlayer]
            if not dv:
                continue
            entries: list[tuple[int, float]] = []
            tiny: Optional[list[int]] = None
            total = 0.0
            for gid, w in dv.items():
                if gid in deform_ids:
                    if w >= min_weight:
                        wf = float(w)
                        entries.append((gid, wf))
                        total += wf
                    else:
                        if tiny is None:
                            tiny = [gid]
                        else:
                            tiny.append(gid)
            if tiny is not None:
                for gid in tiny:
                    del dv[gid]
                changed = True

            if not entries:
                continue

            dropped = False
            if len(entries) > max_influences:
                entries.sort(key=lambda item: item[1], reverse=True)
                for gid, _ in entries[max_influences:]:
                    del dv[gid]
                entries = entries[:max_influences]
                total = sum(w for _, w in entries)
                dropped = True
                changed = True

            if total <= 0.0:
                continue

            needs_norm = abs(total - 1.0) > 1e-5
            if needs_norm or tiny is not None or dropped:
                inv = 1.0 / total
                for gid, w in entries:
                    dv[gid] = w * inv
                normalized += 1
                changed = True

        if changed:
            _ensure_object_mode_safe()
            bm.to_mesh(mesh)
            mesh.update()
        return normalized
    finally:
        bm.free()


def run_weight_qa(
    mesh_obj: bpy.types.Object,
    armature_obj: Optional[bpy.types.Object] = None,
    max_influences: int = 4,
    rescue_orphans: bool = True,
    vert_to_island: Optional[dict[int, int]] = None,
    seam_weld_eps: float = 1e-5,
) -> WeightQAResult:
    """Run full post-skinning QA: rescue 0-weight orphans, cap influences, normalize."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")

    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return WeightQAResult(0, 0, 0, 0, 0, 0, 0, 0)

    deform_ids = _deform_group_indices(mesh_obj, armature_obj)
    if not deform_ids:
        return WeightQAResult(n_verts, n_verts, 0, n_verts, 0, 0, 0, 0)

    eps = 1e-4
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        dlayer = bm.verts.layers.deform.active
        if dlayer is None:
            return WeightQAResult(n_verts, n_verts, 0, n_verts, 0, 0, 0, 0)

        bm.verts.ensure_lookup_table()
        weighted_indices: list[int] = []
        orphan_indices: list[int] = []
        over_before = 0
        normalized = 0
        over_after = 0
        max_after = 0
        changed = False

        for v in bm.verts:
            dv = v[dlayer]
            if not dv:
                orphan_indices.append(v.index)
                continue

            entries: list[tuple[int, float]] = []
            tiny: Optional[list[int]] = None
            total = 0.0
            for gid, w in dv.items():
                if gid in deform_ids:
                    if w >= eps:
                        wf = float(w)
                        entries.append((gid, wf))
                        total += wf
                    else:
                        if tiny is None:
                            tiny = [gid]
                        else:
                            tiny.append(gid)

            if tiny is not None:
                for gid in tiny:
                    del dv[gid]
                changed = True

            count = len(entries)
            if count == 0:
                orphan_indices.append(v.index)
                continue

            weighted_indices.append(v.index)
            if count > max_influences:
                over_before += 1

            dropped = False
            if count > max_influences:
                entries.sort(key=lambda item: item[1], reverse=True)
                for gid, _ in entries[max_influences:]:
                    del dv[gid]
                entries = entries[:max_influences]
                total = sum(w for _, w in entries)
                dropped = True
                changed = True

            if total > 0.0 and (abs(total - 1.0) > 1e-5 or tiny is not None or dropped):
                inv = 1.0 / total
                for gid, w in entries:
                    dv[gid] = w * inv
                normalized += 1
                changed = True

            cnt = len(entries)
            if cnt > max_influences:
                over_after += 1
            if cnt > max_after:
                max_after = cnt

        orphans_before = len(orphan_indices)
        rescued = 0

        if rescue_orphans and orphan_indices and weighted_indices:
            orphan_source = _find_orphan_sources(
                mesh,
                mesh_obj.matrix_world,
                weighted_indices,
                orphan_indices,
                vert_to_island=vert_to_island,
                seam_weld_eps=seam_weld_eps,
            )
            for o_idx in orphan_indices:
                nearest_v_idx = orphan_source.get(o_idx)
                if nearest_v_idx is None:
                    continue
                src_dv = bm.verts[nearest_v_idx][dlayer]
                dst_dv = bm.verts[o_idx][dlayer]
                copied_cnt = 0
                for gid, w in src_dv.items():
                    if gid in deform_ids and w >= eps:
                        dst_dv[gid] = float(w)
                        copied_cnt += 1
                if copied_cnt > 0:
                    rescued += 1
                    changed = True
                    if copied_cnt > max_influences:
                        over_after += 1
                    if copied_cnt > max_after:
                        max_after = copied_cnt

        orphans_after = orphans_before - rescued

        if changed:
            _ensure_object_mode_safe()
            bm.to_mesh(mesh)
            mesh.update()

        return WeightQAResult(
            total_verts=n_verts,
            orphans_before=orphans_before,
            orphans_rescued=rescued,
            orphans_after=orphans_after,
            over_limit_before=over_before,
            over_limit_after=over_after,
            max_influences_after=max_after,
            normalized_verts=normalized,
        )
    finally:
        bm.free()
