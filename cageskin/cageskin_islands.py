"""Physical island segmentation, rigid accessory binding, and geodesic anti-bleed."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
import statistics
from typing import Optional

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree
import numpy as np


@dataclass
class IslandInfo:
    island_id: int
    vert_indices: tuple[int, ...]
    face_indices: tuple[int, ...]
    vert_count: int
    face_count: int
    volume: float
    surface_area: float
    bbox_min: Vector
    bbox_max: Vector
    bbox_diagonal: float
    centroid: Vector
    is_closed: bool
    nearest_bone_name: Optional[str]
    nearest_bone_distance: float
    dominant_bone_name: Optional[str]
    dominant_bone_ratio: float
    classification: str  # "MAIN" | "DUST" | "PROTECTED_SMALL" | "RIGID_ACCESSORY"
    reason: str


@dataclass
class IslandAnalysisResult:
    islands: list[IslandInfo]
    vert_to_island: dict[int, int]
    total_volume: float
    total_faces: int
    main_island_id: int
    dust_ids: tuple[int, ...]
    protected_small_ids: tuple[int, ...]
    rigid_accessory_ids: tuple[int, ...]


@dataclass
class RigidBindResult:
    rigid_islands_bound: int
    rigid_verts_bound: int
    assigned_bones: dict[int, str]


@dataclass
class AntiBleedResult:
    pruned_entries: int
    pruned_by_topology: int
    pruned_by_geodesic_normal: int
    affected_verts: int


class _UnionFind:
    __slots__ = ("parent", "rank")

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        rank = self.rank
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1


def collect_deform_bone_segments_world(
    armature_obj: Optional[bpy.types.Object],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (bone_names, heads_world [B,3], tails_world [B,3]) for all deform bones."""
    if armature_obj is None or armature_obj.type != "ARMATURE":
        return [], np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    deform_bones = [b for b in armature_obj.data.bones if b.use_deform]
    if not deform_bones:
        return [], np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    arm_mw = armature_obj.matrix_world
    head_by_name: dict[str, Vector] = {
        b.name: (arm_mw @ b.head_local) for b in deform_bones
    }
    head_vecs = [head_by_name[b.name] for b in deform_bones]

    head_diag = _compute_mesh_diag(head_vecs)
    if head_diag <= 1e-6:
        head_diag = 1.0

    spacings: list[float] = []
    for b in deform_bones:
        if b.parent is not None and b.parent.use_deform:
            d = (head_by_name[b.name] - head_by_name[b.parent.name]).length
            if d > 1e-5:
                spacings.append(d)
    median_joint_spacing = statistics.median(spacings) if spacings else 0.2 * head_diag

    names: list[str] = []
    heads: list[tuple[float, float, float]] = []
    tails: list[tuple[float, float, float]] = []

    for b, h in zip(deform_bones, head_vecs):
        raw_t = arm_mw @ b.tail_local
        raw_vec = raw_t - h
        raw_len = raw_vec.length
        deform_children = [c for c in b.children if c.use_deform]
        if deform_children:
            child_heads = [head_by_name[c.name] for c in deform_children]
            child_dist = max((c - h).length for c in child_heads)
            if child_dist > 1e-5 and raw_len > max(2.2 * child_dist, 0.75 * head_diag):
                t = sum(child_heads, Vector((0.0, 0.0, 0.0))) / len(child_heads)
            else:
                t = raw_t
        else:
            if raw_len > max(4.0 * median_joint_spacing, 0.85 * head_diag):
                clamp_len = max(median_joint_spacing, 0.08 * head_diag, 1e-3)
                t = h + raw_vec.normalized() * clamp_len
            else:
                t = raw_t

        names.append(b.name)
        heads.append((h.x, h.y, h.z))
        tails.append((t.x, t.y, t.z))

    return (
        names,
        np.asarray(heads, dtype=np.float64),
        np.asarray(tails, dtype=np.float64),
    )


def _compute_mesh_diag(coords_world: list[Vector]) -> float:
    if not coords_world:
        return 0.0
    min_x = min(c.x for c in coords_world)
    min_y = min(c.y for c in coords_world)
    min_z = min(c.z for c in coords_world)
    max_x = max(c.x for c in coords_world)
    max_y = max(c.y for c in coords_world)
    max_z = max(c.z for c in coords_world)
    return math.sqrt((max_x - min_x) ** 2 + (max_y - min_y) ** 2 + (max_z - min_z) ** 2)


def _compute_coords_diag_np(coords_world: np.ndarray) -> float:
    if len(coords_world) == 0:
        return 0.0
    mn = np.min(coords_world, axis=0)
    mx = np.max(coords_world, axis=0)
    d = mx - mn
    return float(math.sqrt(float(np.dot(d, d))))


def _spatial_hash_close_pairs(
    verts_world_np: np.ndarray,
    eps: float,
) -> list[tuple[int, int, float]]:
    """Find all vertex pairs (u < v) within Euclidean distance <= eps using 8 shifted grids."""
    n_verts = len(verts_world_np)
    if n_verts <= 1 or eps <= 0.0:
        return []

    h = 2.01 * eps
    inv_h = 1.0 / h
    origin = np.min(verts_world_np, axis=0)
    rel = verts_world_np - origin
    half_h = 0.5 * h
    eps_sq = eps * eps
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int, float]] = []

    max_cell = float(np.max(rel) * inv_h) + 2.0
    use_packed = max_cell < 2_000_000.0

    base_cells = rel * inv_h
    for sx in (0.0, 0.5):
        for sy in (0.0, 0.5):
            for sz in (0.0, 0.5):
                cells = np.floor(base_cells + (sx, sy, sz)).astype(np.int64)
                if use_packed:
                    keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
                    order = np.argsort(keys)
                    s_keys = keys[order]
                    diffs = np.nonzero(s_keys[1:] == s_keys[:-1])[0]
                    if len(diffs) == 0:
                        continue
                    run_mask = np.zeros(n_verts, dtype=bool)
                    run_mask[diffs] = True
                    run_mask[diffs + 1] = True
                    run_indices = np.nonzero(run_mask)[0]
                    k_sub = s_keys[run_indices]
                    splits = np.nonzero(k_sub[1:] != k_sub[:-1])[0] + 1
                else:
                    order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
                    s_cells = cells[order]
                    eq = np.all(s_cells[1:] == s_cells[:-1], axis=1)
                    diffs = np.nonzero(eq)[0]
                    if len(diffs) == 0:
                        continue
                    run_mask = np.zeros(n_verts, dtype=bool)
                    run_mask[diffs] = True
                    run_mask[diffs + 1] = True
                    run_indices = np.nonzero(run_mask)[0]
                    c_sub = s_cells[run_indices]
                    splits = np.nonzero(np.any(c_sub[1:] != c_sub[:-1], axis=1))[0] + 1

                groups = np.split(order[run_indices], splits)
                for grp in groups:
                    m = len(grp)
                    if m < 2:
                        continue
                    if m <= 32:
                        pts = verts_world_np[grp]
                        diff_mat = pts[:, None, :] - pts[None, :, :]
                        d2_mat = np.sum(diff_mat * diff_mat, axis=2)
                        ii, jj = np.nonzero(np.triu(d2_mat <= eps_sq, k=1))
                        for a_k, b_k in zip(ii.tolist(), jj.tolist()):
                            u = int(grp[a_k])
                            v = int(grp[b_k])
                            if u > v:
                                u, v = v, u
                            pair = (u, v)
                            if pair not in seen:
                                seen.add(pair)
                                out.append((u, v, float(math.sqrt(d2_mat[a_k, b_k]))))
                    else:
                        sub_kd = KDTree(m)
                        for v_id in grp:
                            vi = int(v_id)
                            sub_kd.insert(verts_world_np[vi], vi)
                        sub_kd.balance()
                        for v_id in grp:
                            vi = int(v_id)
                            for _co, vj, dist in sub_kd.find_range(verts_world_np[vi], eps):
                                if vj > vi:
                                    pair = (vi, vj)
                                    if pair not in seen:
                                        seen.add(pair)
                                        out.append((vi, vj, float(dist)))
    return out


def _sorted_sweep_close_pairs(
    verts_world_np: np.ndarray,
    eps: float,
) -> list[tuple[int, int, float]]:
    """1-pass sorted diagonal sweep finding all vertex pairs (u < v) within distance <= eps."""
    n_verts = len(verts_world_np)
    if n_verts <= 1 or eps <= 0.0:
        return []
    proj_vec = np.array([1.0, 0.713, 0.371], dtype=np.float64)
    max_proj_diff = 1.284 * eps
    eps_sq = eps * eps
    proj = verts_world_np @ proj_vec
    order = np.argsort(proj)
    sp = proj[order]
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int, float]] = []
    for k in range(1, 33):
        if k >= n_verts:
            break
        hits = np.flatnonzero((sp[k:] - sp[:-k]) <= max_proj_diff)
        if len(hits) == 0:
            break
        if k == 32:
            return _spatial_hash_close_pairs(verts_world_np, eps)
        u_arr = order[hits]
        v_arr = order[hits + k]
        diff = verts_world_np[u_arr] - verts_world_np[v_arr]
        d2 = np.sum(diff * diff, axis=1)
        ok = np.flatnonzero(d2 <= eps_sq)
        for idx_ok in ok.tolist():
            u = int(u_arr[idx_ok])
            v = int(v_arr[idx_ok])
            if u > v:
                u, v = v, u
            pair = (u, v)
            if pair not in seen:
                seen.add(pair)
                out.append((u, v, float(math.sqrt(float(d2[idx_ok])))))
    return out


def _find_seam_weld_pairs(
    verts_world_np: np.ndarray,
    edge_verts: np.ndarray,
    edge_face_counts: np.ndarray,
    mesh_diag: float,
    seam_weld_eps: float,
) -> list[tuple[int, int, float]]:
    """Return deduplicated (u < v, dist) pairs within seam welding epsilon."""
    n_verts = len(verts_world_np)
    if seam_weld_eps <= 0.0 or n_verts <= 1:
        return []

    eps = min(seam_weld_eps, max(1e-6, mesh_diag * 1e-5))
    if n_verts <= 15_000:
        kd = KDTree(n_verts)
        for i in range(n_verts):
            kd.insert(verts_world_np[i], i)
        kd.balance()
        pairs: list[tuple[int, int, float]] = []
        for i in range(n_verts):
            for _nb_co, j, dist in kd.find_range(verts_world_np[i], eps):
                if j > i:
                    pairs.append((i, j, float(dist)))
        return pairs

    # > 15k verts: filter to seam_verts when edge_face_counts is available and small,
    # plus 1-pass sorted diagonal sweep (handles touching closed shells cleanly).
    if len(edge_face_counts) == len(edge_verts) and len(edge_verts) > 0:
        vert_deg = np.bincount(edge_verts.ravel(), minlength=n_verts)
        is_seam = vert_deg == 0
        non2 = edge_verts[edge_face_counts != 2]
        if len(non2) > 0:
            is_seam[non2.ravel()] = True
        seam_verts = np.flatnonzero(is_seam)
        if 1 < len(seam_verts) <= 8_000:
            seen: set[tuple[int, int]] = set()
            pairs = []
            kd = KDTree(len(seam_verts))
            for idx in seam_verts.tolist():
                kd.insert(verts_world_np[idx], idx)
            kd.balance()
            for idx in seam_verts.tolist():
                for _nb_co, j, dist in kd.find_range(verts_world_np[idx], eps):
                    if j > idx:
                        pair = (idx, j)
                        if pair not in seen:
                            seen.add(pair)
                            pairs.append((idx, j, float(dist)))
            for u, v, dist in _sorted_sweep_close_pairs(verts_world_np, eps):
                pair = (u, v)
                if pair not in seen:
                    seen.add(pair)
                    pairs.append((u, v, dist))
            return pairs

    return _sorted_sweep_close_pairs(verts_world_np, eps)


def _compute_nearest_bones_numpy(
    verts_world_np: np.ndarray,
    heads: np.ndarray,
    tails: np.ndarray,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (min_dist [V], nearest_bone_idx [V]) for world vertices against bone segments."""
    n_verts = verts_world_np.shape[0]
    n_bones = heads.shape[0]
    min_dists = np.empty(n_verts, dtype=np.float64)
    nearest_idx = np.empty(n_verts, dtype=np.int32)
    if n_verts == 0 or n_bones == 0:
        return min_dists, nearest_idx

    seg = tails - heads  # [B, 3]
    seg_len_sq = np.sum(seg * seg, axis=1)  # [B]
    seg_len_sq_safe = np.where(seg_len_sq > 1e-12, seg_len_sq, 1.0)

    for start in range(0, n_verts, chunk_size):
        end = min(start + chunk_size, n_verts)
        pts = verts_world_np[start:end]  # [C, 3]
        diff = pts[:, None, :] - heads[None, :, :]  # [C, B, 3]
        t = np.sum(diff * seg[None, :, :], axis=2) / seg_len_sq_safe[None, :]
        t = np.clip(t, 0.0, 1.0)
        closest = heads[None, :, :] + t[:, :, None] * seg[None, :, :]
        dist_sq = np.sum((pts[:, None, :] - closest) ** 2, axis=2)
        best = np.argmin(dist_sq, axis=1)
        row = np.arange(end - start)
        min_dists[start:end] = np.sqrt(np.maximum(dist_sq[row, best], 0.0))
        nearest_idx[start:end] = best

    return min_dists, nearest_idx


def _point_to_segment_distances_numpy(
    pts: np.ndarray,
    head: np.ndarray,
    tail: np.ndarray,
) -> np.ndarray:
    """Return Euclidean distance from [N, 3] points to a single segment (head, tail)."""
    seg = tail - head
    seg_len_sq = float(np.dot(seg, seg))
    diff = pts - head[None, :]
    if seg_len_sq > 1e-12:
        t = np.clip(np.sum(diff * seg[None, :], axis=1) / seg_len_sq, 0.0, 1.0)
        closest = head[None, :] + t[:, None] * seg[None, :]
    else:
        closest = np.broadcast_to(head[None, :], pts.shape)
    return np.sqrt(np.maximum(np.sum((pts - closest) ** 2, axis=1), 0.0))


def _segment_arrays_islands(
    verts_world_np: np.ndarray,
    edge_verts: np.ndarray,
    edge_face_counts: np.ndarray,
    tri_verts: np.ndarray,
    poly_first_vert: np.ndarray,
    loop_u: np.ndarray,
    loop_v: np.ndarray,
    armature_obj: Optional[bpy.types.Object] = None,
    seam_weld_eps: float = 1e-5,
    _need_vert_to_island: bool = True,
    _return_outward: bool = False,
):
    """Fast numpy-backed island segmentation from extracted mesh/bmesh arrays."""
    n_verts = len(verts_world_np)
    if n_verts == 0:
        res = IslandAnalysisResult(
            islands=[],
            vert_to_island={},
            total_volume=0.0,
            total_faces=0,
            main_island_id=0,
            dust_ids=(),
            protected_small_ids=(),
            rigid_accessory_ids=(),
        )
        return (res, False) if _return_outward else res

    mesh_diag = _compute_coords_diag_np(verts_world_np)
    weld_pairs = _find_seam_weld_pairs(
        verts_world_np, edge_verts, edge_face_counts, mesh_diag, seam_weld_eps
    )

    edges_u_list: list[np.ndarray] = []
    edges_v_list: list[np.ndarray] = []
    if len(edge_verts) > 0:
        edges_u_list.append(edge_verts[:, 0])
        edges_v_list.append(edge_verts[:, 1])

    if weld_pairs:
        wu = np.asarray([p[0] for p in weld_pairs], dtype=np.int32)
        wv = np.asarray([p[1] for p in weld_pairs], dtype=np.int32)
        rep_np = np.arange(n_verts, dtype=np.int32)
        for _ in range(64):
            cu = rep_np[wu]
            cv = rep_np[wv]
            diff = cu != cv
            if not np.any(diff):
                break
            cu_d = cu[diff]
            cv_d = cv[diff]
            np.minimum.at(rep_np, np.maximum(cu_d, cv_d), np.minimum(cu_d, cv_d))
            rep_np = rep_np[rep_np]
            rep_np = rep_np[rep_np]
        while True:
            nxt = rep_np[rep_np]
            if np.array_equal(nxt, rep_np):
                break
            rep_np = nxt
        edges_u_list.append(wu)
        edges_v_list.append(wv)
    else:
        rep_np = np.arange(n_verts, dtype=np.int32)

    if edges_u_list:
        eu_all = np.concatenate(edges_u_list)
        ev_all = np.concatenate(edges_v_list)
        comp_root_np = np.arange(n_verts, dtype=np.int32)
        for _ in range(64):
            cu = comp_root_np[eu_all]
            cv = comp_root_np[ev_all]
            diff = cu != cv
            if not np.any(diff):
                break
            cu_d = cu[diff]
            cv_d = cv[diff]
            np.minimum.at(
                comp_root_np, np.maximum(cu_d, cv_d), np.minimum(cu_d, cv_d)
            )
            comp_root_np = comp_root_np[comp_root_np]
            comp_root_np = comp_root_np[comp_root_np]
        while True:
            nxt = comp_root_np[comp_root_np]
            if np.array_equal(nxt, comp_root_np):
                break
            comp_root_np = nxt
    else:
        comp_root_np = np.arange(n_verts, dtype=np.int32)

    if np.all(comp_root_np == comp_root_np[0]):
        vert_comp_id = np.zeros(n_verts, dtype=np.int32)
        n_comps = 1
    else:
        _, vert_comp_id = np.unique(comp_root_np, return_inverse=True)
        vert_comp_id = vert_comp_id.astype(np.int32, copy=False)
        n_comps = int(vert_comp_id.max()) + 1

    if n_comps == 1:
        vert_groups = [np.arange(n_verts, dtype=np.int32)]
        v_counts = np.array([n_verts], dtype=np.int64)
    elif n_comps <= 16:
        vert_groups = [np.nonzero(vert_comp_id == c)[0].astype(np.int32) for c in range(n_comps)]
        v_counts = np.array([len(g) for g in vert_groups], dtype=np.int64)
    else:
        v_order = np.argsort(vert_comp_id, kind="mergesort")
        v_counts = np.bincount(vert_comp_id, minlength=n_comps)
        v_splits = np.cumsum(v_counts[:-1])
        vert_groups = np.split(v_order, v_splits)

    n_polys = len(poly_first_vert)
    if n_polys > 0:
        poly_comp_id = vert_comp_id[poly_first_vert]
        if n_comps == 1:
            face_groups = [np.arange(n_polys, dtype=np.int32)]
            f_counts = np.array([n_polys], dtype=np.int64)
        elif n_comps <= 16:
            face_groups = [np.nonzero(poly_comp_id == c)[0].astype(np.int32) for c in range(n_comps)]
            f_counts = np.array([len(g) for g in face_groups], dtype=np.int64)
        else:
            f_order = np.argsort(poly_comp_id, kind="mergesort")
            f_counts = np.bincount(poly_comp_id, minlength=n_comps)
            f_splits = np.cumsum(f_counts[:-1])
            face_groups = np.split(f_order, f_splits)
    else:
        f_counts = np.zeros(n_comps, dtype=np.int64)
        face_groups = [np.empty(0, dtype=np.int32) for _ in range(n_comps)]

    bbox_mins = np.full((n_comps, 3), np.inf, dtype=np.float64)
    bbox_maxs = np.full((n_comps, 3), -np.inf, dtype=np.float64)
    np.minimum.at(bbox_mins, vert_comp_id, verts_world_np)
    np.maximum.at(bbox_maxs, vert_comp_id, verts_world_np)

    v_counts_safe = np.maximum(v_counts, 1).astype(np.float64)
    sum_x = np.bincount(vert_comp_id, weights=verts_world_np[:, 0], minlength=n_comps)
    sum_y = np.bincount(vert_comp_id, weights=verts_world_np[:, 1], minlength=n_comps)
    sum_z = np.bincount(vert_comp_id, weights=verts_world_np[:, 2], minlength=n_comps)
    centroids = np.column_stack((sum_x, sum_y, sum_z)) / v_counts_safe[:, None]

    if len(tri_verts) > 0:
        p0 = verts_world_np[tri_verts[:, 0]]
        p1 = verts_world_np[tri_verts[:, 1]]
        p2 = verts_world_np[tri_verts[:, 2]]
        tri_comp = vert_comp_id[tri_verts[:, 0]]
        e1 = p1 - p0
        e2 = p2 - p0
        cx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
        cy = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
        cz = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        tri_areas = 0.5 * np.sqrt(cx * cx + cy * cy + cz * cz)
        area_per_comp = np.bincount(tri_comp, weights=tri_areas, minlength=n_comps)

        c_tri = centroids[tri_comp]
        a0 = p0 - c_tri
        a1 = p1 - c_tri
        a2 = p2 - c_tri
        vx = a1[:, 1] * a2[:, 2] - a1[:, 2] * a2[:, 1]
        vy = a1[:, 2] * a2[:, 0] - a1[:, 0] * a2[:, 2]
        vz = a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]
        vol6 = a0[:, 0] * vx + a0[:, 1] * vy + a0[:, 2] * vz
        signed_vol_per_comp = np.bincount(tri_comp, weights=vol6, minlength=n_comps) / 6.0
        vol_per_comp = np.abs(signed_vol_per_comp)
    else:
        area_per_comp = np.zeros(n_comps, dtype=np.float64)
        signed_vol_per_comp = np.zeros(n_comps, dtype=np.float64)
        vol_per_comp = np.zeros(n_comps, dtype=np.float64)

    if not weld_pairs and len(edge_face_counts) == len(edge_verts):
        if len(edge_verts) > 0:
            edge_comp = vert_comp_id[edge_verts[:, 0]]
            has_edges = np.bincount(edge_comp, minlength=n_comps) > 0
            bad_edges = np.bincount(edge_comp[edge_face_counts != 2], minlength=n_comps)
            is_closed_arr = (f_counts >= 4) & has_edges & (bad_edges == 0)
        else:
            is_closed_arr = np.zeros(n_comps, dtype=bool)
    elif len(loop_u) > 0:
        u_loop = rep_np[loop_u]
        v_loop = rep_np[loop_v]
        a_loop = np.minimum(u_loop, v_loop)
        b_loop = np.maximum(u_loop, v_loop)
        keys = a_loop.astype(np.int64) * np.int64(n_verts) + b_loop.astype(np.int64)
        _, uniq_idx, counts = np.unique(keys, return_index=True, return_counts=True)
        edge_comp = vert_comp_id[loop_u[uniq_idx]]
        has_edges = np.bincount(edge_comp, minlength=n_comps) > 0
        bad_edges = np.bincount(edge_comp[counts != 2], minlength=n_comps)
        is_closed_arr = (f_counts >= 4) & has_edges & (bad_edges == 0)
    else:
        is_closed_arr = np.zeros(n_comps, dtype=bool)

    bone_names, heads, tails = collect_deform_bone_segments_world(armature_obj)
    n_bones = len(bone_names)
    if n_bones > 0:
        vert_min_dist, vert_nearest_bone = _compute_nearest_bones_numpy(
            verts_world_np, heads, tails
        )
    else:
        vert_min_dist = np.empty(0, dtype=np.float64)
        vert_nearest_bone = np.empty(0, dtype=np.int32)

    raw_islands: list[IslandInfo] = []
    for c_id in range(n_comps):
        v_idx_arr = vert_groups[c_id]
        f_idx_arr = face_groups[c_id]
        v_tuple = tuple(v_idx_arr.tolist())
        f_tuple = tuple(f_idx_arr.tolist())

        mn = bbox_mins[c_id]
        mx = bbox_maxs[c_id]
        bbox_min = Vector((float(mn[0]), float(mn[1]), float(mn[2])))
        bbox_max = Vector((float(mx[0]), float(mx[1]), float(mx[2])))
        bbox_diag = (bbox_max - bbox_min).length
        ctr = centroids[c_id]
        centroid = Vector((float(ctr[0]), float(ctr[1]), float(ctr[2])))

        if n_bones > 0 and len(v_idx_arr) > 0:
            d_isl = vert_min_dist[v_idx_arr]
            b_isl = vert_nearest_bone[v_idx_arr]
            min_pos = int(np.argmin(d_isl))
            nearest_bone_distance = float(d_isl[min_pos])
            nearest_bone_name: Optional[str] = bone_names[int(b_isl[min_pos])]
            counts_b = np.bincount(b_isl, minlength=n_bones)
            dom_idx = int(np.argmax(counts_b))
            dominant_bone_name: Optional[str] = bone_names[dom_idx]
            dominant_bone_ratio = float(counts_b[dom_idx]) / float(len(v_idx_arr))
        else:
            nearest_bone_name = None
            nearest_bone_distance = math.inf
            dominant_bone_name = None
            dominant_bone_ratio = 0.0

        raw_islands.append(
            IslandInfo(
                island_id=c_id,
                vert_indices=v_tuple,
                face_indices=f_tuple,
                vert_count=len(v_tuple),
                face_count=len(f_tuple),
                volume=float(vol_per_comp[c_id]),
                surface_area=float(area_per_comp[c_id]),
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                bbox_diagonal=bbox_diag,
                centroid=centroid,
                is_closed=bool(is_closed_arr[c_id]),
                nearest_bone_name=nearest_bone_name,
                nearest_bone_distance=nearest_bone_distance,
                dominant_bone_name=dominant_bone_name,
                dominant_bone_ratio=dominant_bone_ratio,
                classification="MAIN",
                reason="unclassified",
            )
        )

    raw_islands.sort(
        key=lambda isl: (
            -isl.volume,
            -isl.surface_area,
            -isl.face_count,
            isl.vert_indices[0] if isl.vert_indices else 0,
        )
    )

    old_to_new = np.empty(n_comps, dtype=np.int32)
    total_volume = 0.0
    total_faces = 0
    for idx, isl in enumerate(raw_islands):
        old_to_new[isl.island_id] = idx
        isl.island_id = idx
        total_volume += isl.volume
        total_faces += isl.face_count

    if _need_vert_to_island:
        final_vert_isl_id = old_to_new[vert_comp_id]
        vert_to_island = dict(enumerate(final_vert_isl_id.tolist()))
    else:
        vert_to_island = {}

    res = IslandAnalysisResult(
        islands=raw_islands,
        vert_to_island=vert_to_island,
        total_volume=total_volume,
        total_faces=total_faces,
        main_island_id=0,
        dust_ids=(),
        protected_small_ids=(),
        rigid_accessory_ids=(),
    )
    if _return_outward:
        all_outward_closed = bool(
            n_comps > 0
            and np.all(is_closed_arr)
            and np.all(signed_vol_per_comp > 0.0)
        )
        return res, all_outward_closed
    return res


def segment_bmesh_islands(
    bm: bmesh.types.BMesh,
    matrix_world: Matrix,
    armature_obj: Optional[bpy.types.Object] = None,
    seam_weld_eps: float = 1e-5,
    _need_vert_to_island: bool = True,
) -> IslandAnalysisResult:
    """Partition a live BMesh into seam-welded physical islands with world-space metrics."""
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()

    n_verts = len(bm.verts)
    if n_verts == 0:
        return _segment_arrays_islands(
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 2), dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            armature_obj=armature_obj,
            seam_weld_eps=seam_weld_eps,
            _need_vert_to_island=_need_vert_to_island,
        )

    verts_local = np.asarray([(v.co.x, v.co.y, v.co.z) for v in bm.verts], dtype=np.float64)
    mw = np.asarray(matrix_world, dtype=np.float64)
    verts_world_np = verts_local @ mw[:3, :3].T + mw[:3, 3]

    n_edges = len(bm.edges)
    if n_edges > 0:
        edge_verts = np.asarray(
            [(e.verts[0].index, e.verts[1].index) for e in bm.edges], dtype=np.int32
        )
    else:
        edge_verts = np.zeros((0, 2), dtype=np.int32)

    poly_first: list[int] = []
    tri_list: list[tuple[int, int, int]] = []
    loop_u_list: list[int] = []
    loop_v_list: list[int] = []
    loop_edge_list: list[int] = []
    for face in bm.faces:
        f_verts = face.verts
        n_fv = len(f_verts)
        if n_fv == 0:
            continue
        i0 = f_verts[0].index
        poly_first.append(i0)
        if n_fv >= 3:
            for k in range(1, n_fv - 1):
                tri_list.append((i0, f_verts[k].index, f_verts[k + 1].index))
        for edge in face.edges:
            loop_u_list.append(edge.verts[0].index)
            loop_v_list.append(edge.verts[1].index)
            loop_edge_list.append(edge.index)

    poly_first_vert = np.asarray(poly_first, dtype=np.int32)
    tri_verts = (
        np.asarray(tri_list, dtype=np.int32)
        if tri_list
        else np.zeros((0, 3), dtype=np.int32)
    )
    loop_u = np.asarray(loop_u_list, dtype=np.int32)
    loop_v = np.asarray(loop_v_list, dtype=np.int32)
    loop_edges = np.asarray(loop_edge_list, dtype=np.int32)
    edge_face_counts = (
        np.bincount(loop_edges, minlength=n_edges)
        if len(loop_edges) > 0 and n_edges > 0
        else np.zeros(n_edges, dtype=np.int32)
    )

    return _segment_arrays_islands(
        verts_world_np,
        edge_verts,
        edge_face_counts,
        tri_verts,
        poly_first_vert,
        loop_u,
        loop_v,
        armature_obj=armature_obj,
        seam_weld_eps=seam_weld_eps,
        _need_vert_to_island=_need_vert_to_island,
    )


def _segment_mesh_islands_ex(
    mesh_obj: bpy.types.Object,
    armature_obj: Optional[bpy.types.Object] = None,
    seam_weld_eps: float = 1e-5,
    _need_vert_to_island: bool = True,
    _edge_face_counts: Optional[np.ndarray] = None,
    _loop_verts: Optional[np.ndarray] = None,
) -> tuple[IslandAnalysisResult, bool]:
    """Segment a Blender MESH object and also report whether all shells are closed outward."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")

    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return _segment_arrays_islands(
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 2), dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            armature_obj=armature_obj,
            seam_weld_eps=seam_weld_eps,
            _need_vert_to_island=_need_vert_to_island,
            _return_outward=True,
        )

    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    verts_local = coords.astype(np.float64).reshape((n_verts, 3))
    mw = np.asarray(mesh_obj.matrix_world, dtype=np.float64)
    verts_world_np = verts_local @ mw[:3, :3].T + mw[:3, 3]

    n_edges = len(mesh.edges)
    if n_edges > 0:
        e_buf = np.empty(n_edges * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", e_buf)
        edge_verts = e_buf.reshape((n_edges, 2))
    else:
        edge_verts = np.zeros((0, 2), dtype=np.int32)

    n_polys = len(mesh.polygons)
    n_loops = len(mesh.loops)
    if n_polys > 0 and n_loops > 0:
        if _loop_verts is not None and len(_loop_verts) == n_loops:
            loop_verts = _loop_verts
        else:
            loop_verts = np.empty(n_loops, dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", loop_verts)

        if n_loops == 3 * n_polys:
            tri_verts = loop_verts.reshape((n_polys, 3))
            poly_first_vert = tri_verts[:, 0]
            loop_u = loop_verts
            loop_v = np.empty_like(tri_verts)
            loop_v[:, 0] = tri_verts[:, 1]
            loop_v[:, 1] = tri_verts[:, 2]
            loop_v[:, 2] = tri_verts[:, 0]
            loop_v = loop_v.ravel()
        else:
            loop_start = np.empty(n_polys, dtype=np.int32)
            mesh.polygons.foreach_get("loop_start", loop_start)
            loop_total = np.empty(n_polys, dtype=np.int32)
            mesh.polygons.foreach_get("loop_total", loop_total)
            poly_first_vert = loop_verts[loop_start]
            next_loop = np.arange(n_loops, dtype=np.int32) + 1
            next_loop[loop_start + loop_total - 1] = loop_start
            loop_u = loop_verts
            loop_v = loop_verts[next_loop]

            mesh.calc_loop_triangles()
            n_tris = len(mesh.loop_triangles)
            if n_tris > 0:
                t_buf = np.empty(n_tris * 3, dtype=np.int32)
                mesh.loop_triangles.foreach_get("vertices", t_buf)
                tri_verts = t_buf.reshape((n_tris, 3))
            else:
                tri_verts = np.zeros((0, 3), dtype=np.int32)

        if _edge_face_counts is not None:
            edge_face_counts = _edge_face_counts
        else:
            edge_face_counts = np.zeros(0, dtype=np.int32)
    else:
        poly_first_vert = np.zeros(0, dtype=np.int32)
        loop_u = np.zeros(0, dtype=np.int32)
        loop_v = np.zeros(0, dtype=np.int32)
        edge_face_counts = np.zeros(n_edges, dtype=np.int32)
        tri_verts = np.zeros((0, 3), dtype=np.int32)

    return _segment_arrays_islands(
        verts_world_np,
        edge_verts,
        edge_face_counts,
        tri_verts,
        poly_first_vert,
        loop_u,
        loop_v,
        armature_obj=armature_obj,
        seam_weld_eps=seam_weld_eps,
        _need_vert_to_island=_need_vert_to_island,
        _return_outward=True,
    )


def segment_mesh_islands(
    mesh_obj: bpy.types.Object,
    armature_obj: Optional[bpy.types.Object] = None,
    seam_weld_eps: float = 1e-5,
    _need_vert_to_island: bool = True,
    _edge_face_counts: Optional[np.ndarray] = None,
    _loop_verts: Optional[np.ndarray] = None,
) -> IslandAnalysisResult:
    """Segment a Blender MESH object into seam-welded physical islands."""
    res, _ = _segment_mesh_islands_ex(
        mesh_obj,
        armature_obj=armature_obj,
        seam_weld_eps=seam_weld_eps,
        _need_vert_to_island=_need_vert_to_island,
        _edge_face_counts=_edge_face_counts,
        _loop_verts=_loop_verts,
    )
    return res


def classify_islands(
    analysis: IslandAnalysisResult,
    mesh_diag: float,
    dust_face_ratio: float = 0.01,
    dust_min_faces: int = 32,
    dust_volume_ratio: float = 0.001,
    protect_small_parts: bool = True,
    rigid_island_mode: str = "AUTO",
    rigid_max_volume_ratio: float = 0.15,
    rigid_bone_dominance: float = 0.75,
) -> IslandAnalysisResult:
    """Classify segmented islands into MAIN, DUST, PROTECTED_SMALL, or RIGID_ACCESSORY."""
    islands = analysis.islands
    if not islands:
        analysis.dust_ids = ()
        analysis.protected_small_ids = ()
        analysis.rigid_accessory_ids = ()
        return analysis

    if len(islands) <= 1:
        islands[0].classification = "MAIN"
        islands[0].reason = "single_island"
        analysis.dust_ids = ()
        analysis.protected_small_ids = ()
        analysis.rigid_accessory_ids = ()
        return analysis

    main_isl = islands[analysis.main_island_id]
    main_isl.classification = "MAIN"
    main_isl.reason = "main_largest_volume"

    diag_safe = max(mesh_diag, 1e-4)
    use_area_fallback = main_isl.volume <= 1e-9
    if use_area_fallback:
        total_area = sum(i.surface_area for i in islands)
        ref_size = max(total_area, 1e-12)
    else:
        ref_size = max(main_isl.volume, analysis.total_volume, 1e-12)

    face_thresh = max(1, min(dust_min_faces, int(analysis.total_faces * dust_face_ratio)))

    dust_ids: list[int] = []
    protected_ids: list[int] = []
    rigid_ids: list[int] = []

    for isl in islands:
        if isl.island_id == analysis.main_island_id:
            continue

        size_val = isl.surface_area if use_area_fallback else isl.volume
        size_ratio = size_val / ref_size

        protect_reason = ""
        is_dust = False

        if protect_small_parts:
            if isl.face_count <= face_thresh and size_ratio < dust_volume_ratio:
                dims = isl.bbox_max - isl.bbox_min
                min_dim = min(dims.x, dims.y, dims.z)
                if (
                    isl.is_closed
                    and isl.face_count >= 12
                    and isl.volume > 0.0
                    and isl.bbox_diagonal >= 0.015 * diag_safe
                ):
                    protect_reason = "protected_closed_3d"
                elif (
                    isl.face_count >= 12
                    and isl.surface_area > 0.0
                    and isl.bbox_diagonal >= 0.015 * diag_safe
                    and min_dim > 1e-4
                ):
                    protect_reason = "protected_open_3d_shell"
                elif (
                    math.isfinite(isl.nearest_bone_distance)
                    and isl.face_count >= 8
                    and isl.volume > 0.0
                    and isl.nearest_bone_distance <= 0.15 * diag_safe
                ):
                    protect_reason = "protected_bone_proximal"
                else:
                    is_dust = True
        else:
            if isl.face_count <= face_thresh:
                is_dust = True

        if is_dust:
            isl.classification = "DUST"
            isl.reason = (
                "dust_small_unstructured" if protect_small_parts else "dust_face_threshold"
            )
            dust_ids.append(isl.island_id)
            continue

        target_bone = isl.dominant_bone_name or isl.nearest_bone_name
        if rigid_island_mode == "OFF":
            isl.classification = "PROTECTED_SMALL"
            isl.reason = protect_reason or "soft_rigid_mode_off"
            protected_ids.append(isl.island_id)
        elif rigid_island_mode == "ALL_SECONDARY":
            if target_bone is not None:
                isl.classification = "RIGID_ACCESSORY"
                isl.reason = "rigid_all_secondary"
                rigid_ids.append(isl.island_id)
            else:
                isl.classification = "PROTECTED_SMALL"
                isl.reason = protect_reason or "soft_no_deform_bone"
                protected_ids.append(isl.island_id)
        else:
            # "AUTO"
            if (
                target_bone is not None
                and size_ratio <= rigid_max_volume_ratio
                and isl.dominant_bone_ratio >= rigid_bone_dominance
                and isl.bbox_diagonal <= 0.45 * diag_safe
            ):
                isl.classification = "RIGID_ACCESSORY"
                isl.reason = "rigid_auto_accessory"
                rigid_ids.append(isl.island_id)
            else:
                isl.classification = "PROTECTED_SMALL"
                isl.reason = protect_reason or "soft_multi_bone_or_large"
                protected_ids.append(isl.island_id)

    analysis.dust_ids = tuple(dust_ids)
    analysis.protected_small_ids = tuple(protected_ids)
    analysis.rigid_accessory_ids = tuple(rigid_ids)
    return analysis


def bind_rigid_islands(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    analysis: IslandAnalysisResult,
    overwrite_weights: bool = True,
    use_dominant_bone: bool = True,
) -> RigidBindResult:
    """Bind RIGID_ACCESSORY islands with uniform 1.0 weight to a single deform bone."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")
    if armature_obj is None or armature_obj.type != "ARMATURE":
        raise ValueError("armature_obj must be a valid ARMATURE object")

    deform_names = {b.name for b in armature_obj.data.bones if b.use_deform}
    if not deform_names:
        return RigidBindResult(0, 0, {})

    deform_vgs = [vg for vg in mesh_obj.vertex_groups if vg.name in deform_names]
    deform_vg_ids = {vg.index for vg in deform_vgs}
    verts = mesh_obj.data.vertices

    islands_bound = 0
    verts_bound = 0
    assigned_bones: dict[int, str] = {}

    for isl in analysis.islands:
        if isl.classification != "RIGID_ACCESSORY":
            continue

        bone_name = (
            isl.dominant_bone_name
            if (use_dominant_bone and isl.dominant_bone_name)
            else isl.nearest_bone_name
        )
        if not bone_name or bone_name not in deform_names:
            continue

        vert_list = list(isl.vert_indices)
        if not vert_list:
            continue

        if not overwrite_weights and deform_vg_ids:
            has_existing = any(
                g.group in deform_vg_ids and g.weight > 1e-5
                for v_idx in vert_list
                for g in verts[v_idx].groups
            )
            if has_existing:
                continue

        for vg in deform_vgs:
            vg.remove(vert_list)

        target_vg = mesh_obj.vertex_groups.get(bone_name)
        if target_vg is None:
            target_vg = mesh_obj.vertex_groups.new(name=bone_name)
            deform_vgs.append(target_vg)
            deform_vg_ids.add(target_vg.index)

        target_vg.add(vert_list, 1.0, "REPLACE")
        islands_bound += 1
        verts_bound += len(vert_list)
        assigned_bones[isl.island_id] = bone_name

    if islands_bound > 0:
        mesh_obj.data.update()

    return RigidBindResult(
        rigid_islands_bound=islands_bound,
        rigid_verts_bound=verts_bound,
        assigned_bones=assigned_bones,
    )


def _build_mesh_seam_csr(
    mesh: bpy.types.Mesh,
    matrix_world: Matrix,
    seam_weld_eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build world-space vertex positions and symmetric CSR seam-stitched adjacency."""
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
        )

    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    verts_local = coords.astype(np.float64).reshape((n_verts, 3))
    mw = np.asarray(matrix_world, dtype=np.float64)
    pos_w_np = verts_local @ mw[:3, :3].T + mw[:3, 3]

    n_edges = len(mesh.edges)
    if n_edges > 0:
        e_buf = np.empty(n_edges * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", e_buf)
        edge_verts = e_buf.reshape((n_edges, 2))
        valid_e = edge_verts[:, 0] != edge_verts[:, 1]
        e_valid = edge_verts[valid_e]
        eu = e_valid[:, 0]
        ev = e_valid[:, 1]
        diff = pos_w_np[eu] - pos_w_np[ev]
        edists = np.sqrt(np.sum(diff * diff, axis=1))
    else:
        edge_verts = np.zeros((0, 2), dtype=np.int32)
        eu = np.zeros(0, dtype=np.int32)
        ev = np.zeros(0, dtype=np.int32)
        edists = np.zeros(0, dtype=np.float64)

    edge_face_counts = np.zeros(0, dtype=np.int32)

    mesh_diag = _compute_coords_diag_np(pos_w_np)
    weld_pairs = _find_seam_weld_pairs(
        pos_w_np, edge_verts, edge_face_counts, mesh_diag, seam_weld_eps
    )
    if weld_pairs:
        wu = np.asarray([p[0] for p in weld_pairs], dtype=np.int32)
        wv = np.asarray([p[1] for p in weld_pairs], dtype=np.int32)
        wd = np.asarray([p[2] for p in weld_pairs], dtype=np.float64)
        all_u = np.concatenate((eu, ev, wu, wv))
        all_v = np.concatenate((ev, eu, wv, wu))
        all_d = np.concatenate((edists, edists, wd, wd))
    else:
        all_u = np.concatenate((eu, ev))
        all_v = np.concatenate((ev, eu))
        all_d = np.concatenate((edists, edists))

    if len(all_u) == 0:
        return (
            pos_w_np,
            np.zeros(n_verts + 1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
        )

    if not weld_pairs:
        order = np.argsort(all_u)
        u_final = all_u[order]
        nbrs = all_v[order].astype(np.int32, copy=False)
        dists = all_d[order].astype(np.float64, copy=False)
    else:
        # Sort by (u, v, dist) and deduplicate parallel (u, v) keeping minimum dist
        n_verts_i64 = np.int64(n_verts)
        uv_keys = all_u.astype(np.int64) * n_verts_i64 + all_v.astype(np.int64)
        order = np.lexsort((all_d, uv_keys))
        s_keys = uv_keys[order]
        keep = np.empty(len(s_keys), dtype=bool)
        keep[0] = True
        keep[1:] = s_keys[1:] != s_keys[:-1]
        chosen = order[keep]

        u_final = all_u[chosen]
        nbrs = all_v[chosen].astype(np.int32, copy=False)
        dists = all_d[chosen].astype(np.float64, copy=False)

    deg = np.bincount(u_final, minlength=n_verts)
    indptr = np.empty(n_verts + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(deg, out=indptr[1:])
    return pos_w_np, indptr, nbrs, dists


def build_mesh_seam_adjacency(
    mesh: bpy.types.Mesh,
    matrix_world: Matrix,
    seam_weld_eps: float = 1e-5,
) -> tuple[list[Vector], list[dict[int, float]]]:
    """Build read-only world-space vertex positions and seam-stitched edge-length graph."""
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return [], []

    pos_w_np, indptr, nbrs, dists = _build_mesh_seam_csr(
        mesh, matrix_world, seam_weld_eps=seam_weld_eps
    )
    pos_w = [Vector((float(x), float(y), float(z))) for x, y, z in pos_w_np.tolist()]
    nbrs_list = nbrs.tolist()
    dists_list = dists.tolist()
    indptr_list = indptr.tolist()
    adj: list[dict[int, float]] = [
        dict(zip(nbrs_list[indptr_list[i] : indptr_list[i + 1]], dists_list[indptr_list[i] : indptr_list[i + 1]]))
        for i in range(n_verts)
    ]
    return pos_w, adj


def filter_fused_limb_bleed(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    analysis: IslandAnalysisResult,
    voxel_size: float,
    normal_angle_deg: float = 110.0,
    detour_ratio: float = 2.8,
    min_geodesic_mult: float = 2.5,
    seam_weld_eps: float = 1e-5,
) -> AntiBleedResult:
    """Prune cross-gap weight bleed inside soft islands via topology and geodesic detour."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")
    if armature_obj is None or armature_obj.type != "ARMATURE":
        raise ValueError("armature_obj must be a valid ARMATURE object")

    soft_islands = [
        isl for isl in analysis.islands if isl.classification in ("MAIN", "PROTECTED_SMALL")
    ]
    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    if not soft_islands or n_verts == 0:
        return AntiBleedResult(0, 0, 0, 0)

    bone_names, heads, tails = collect_deform_bone_segments_world(armature_obj)
    if not bone_names:
        return AntiBleedResult(0, 0, 0, 0)

    bone_name_to_idx = {name: i for i, name in enumerate(bone_names)}
    vg_by_bone: dict[str, bpy.types.VertexGroup] = {}
    vg_idx_to_bone_idx: dict[int, int] = {}
    for name in bone_names:
        vg = mesh_obj.vertex_groups.get(name)
        if vg is not None:
            vg_by_bone[name] = vg
            vg_idx_to_bone_idx[vg.index] = bone_name_to_idx[name]

    if not vg_by_bone:
        return AntiBleedResult(0, 0, 0, 0)

    pos_w_np, indptr, nbrs, dists = _build_mesh_seam_csr(
        mesh, mesh_obj.matrix_world, seam_weld_eps=seam_weld_eps
    )

    v_norms = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("normal", v_norms)
    v_norms = v_norms.astype(np.float64).reshape((n_verts, 3))
    norm_mat = np.asarray(
        mesh_obj.matrix_world.to_3x3().inverted_safe().transposed(), dtype=np.float64
    )
    norm_w_np = v_norms @ norm_mat.T
    n_sq = np.sum(norm_w_np * norm_w_np, axis=1)
    n_mask = n_sq > 1e-12
    norm_w_np[n_mask] /= np.sqrt(n_sq[n_mask])[:, None]

    _, closest_bone_idx = _compute_nearest_bones_numpy(pos_w_np, heads, tails)

    # Vectorized radial-normal check per vertex against its closest bone segment
    b_h = heads[closest_bone_idx]
    b_t = tails[closest_bone_idx]
    b_seg = b_t - b_h
    b_seg_len_sq = np.sum(b_seg * b_seg, axis=1)
    safe_len_sq = np.where(b_seg_len_sq > 1e-12, b_seg_len_sq, 1.0)
    t_proj = np.sum((pos_w_np - b_h) * b_seg, axis=1) / safe_len_sq
    t_proj = np.where(b_seg_len_sq > 1e-12, np.clip(t_proj, 0.0, 1.0), 0.0)
    proj = b_h + b_seg * t_proj[:, None]
    radial = pos_w_np - proj
    r_len_sq = np.sum(radial * radial, axis=1)
    r_len = np.sqrt(np.maximum(r_len_sq, 1e-12))
    dot_rn = np.sum(radial * norm_w_np, axis=1) / r_len
    radial_ok = (r_len_sq <= 1e-12) | (dot_rn > -0.1)

    n_bones = len(bone_names)
    use_dense_w = (n_verts >= 2000) and (n_verts * n_bones <= 10_000_000)

    # Read per-vertex deform weights > 1e-4 via bmesh deform layer
    W_dense = None
    seed_eligible_bone_np = None
    vert_weights: list[dict[int, float]] = []
    seed_eligible_bone: list[int] = []

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        dlayer = bm.verts.layers.deform.active
        if dlayer is None:
            return AntiBleedResult(0, 0, 0, 0)
        if use_dense_w:
            w_rows: list[int] = []
            w_cols: list[int] = []
            w_vals: list[float] = []
            vg_get = vg_idx_to_bone_idx.get
            r_app = w_rows.append
            c_app = w_cols.append
            v_app = w_vals.append
            for v in bm.verts:
                dv = v[dlayer]
                if not dv:
                    continue
                vi = v.index
                for gid, w in dv.items():
                    if w > 1e-4:
                        b_i = vg_get(gid)
                        if b_i is not None:
                            r_app(vi)
                            c_app(b_i)
                            v_app(w)
            if not w_rows:
                return AntiBleedResult(0, 0, 0, 0)
            W_dense = np.zeros((n_verts, n_bones), dtype=np.float32)
            W_dense[
                np.asarray(w_rows, dtype=np.int32),
                np.asarray(w_cols, dtype=np.int32),
            ] = np.asarray(w_vals, dtype=np.float32)
        else:
            vert_weights = [{} for _ in range(n_verts)]
            vert_max_w = [0.0] * n_verts
            vg_get = vg_idx_to_bone_idx.get
            for v in bm.verts:
                dv = v[dlayer]
                if not dv:
                    continue
                vw: dict[int, float] = {}
                max_w = 0.0
                for gid, w in dv.items():
                    if w > 1e-4:
                        b_i = vg_get(gid)
                        if b_i is not None:
                            wf = float(w)
                            vw[b_i] = wf
                            if wf > max_w:
                                max_w = wf
                if vw:
                    vert_weights[v.index] = vw
                    vert_max_w[v.index] = max_w
    finally:
        bm.free()

    if use_dense_w:
        assert W_dense is not None
        vert_max_w_np = W_dense.max(axis=1).astype(np.float64)
        cb_w_np = W_dense[
            np.arange(n_verts, dtype=np.int32), closest_bone_idx
        ].astype(np.float64)
        seed_ok_np = (
            radial_ok
            & (cb_w_np > 0.0)
            & ((cb_w_np >= 0.5) | (cb_w_np + 1e-5 >= vert_max_w_np))
        )
        seed_eligible_bone_np = np.where(seed_ok_np, closest_bone_idx, -1).astype(
            np.int32
        )
    else:
        closest_bone_idx_l = closest_bone_idx.tolist()
        radial_ok_l = radial_ok.tolist()
        seed_eligible_bone = [-1] * n_verts
        for vi in range(n_verts):
            if radial_ok_l[vi]:
                cb = closest_bone_idx_l[vi]
                vw = vert_weights[vi]
                w_b = vw.get(cb, 0.0)
                if w_b > 0.0 and (w_b >= 0.5 or w_b + 1e-5 >= vert_max_w[vi]):
                    seed_eligible_bone[vi] = cb

    voxel_eff = max(voxel_size, 1e-3)
    cos_thresh = math.cos(math.radians(normal_angle_deg))
    geo_floor = max(min_geodesic_mult * voxel_eff, 1e-3)
    extreme_geo_floor = max(6.0 * voxel_eff, 1e-3)
    min_trigger_geo = min(
        max(geo_floor, detour_ratio * voxel_eff),
        max(extreme_geo_floor, 6.0 * voxel_eff),
    )
    max_detour_mult = max(detour_ratio, 6.0)

    # Lazy Python adjacency/coord lists (only materialized if scalar Dijkstra fallback runs)
    adj_nbrs: list[list[int]] | None = None
    adj_dists: list[list[float]] | None = None
    pos_list: list[list[float]] | None = None
    nx_l: list[float] | None = None
    ny_l: list[float] | None = None
    nz_l: list[float] | None = None
    in_weighted: list[int] | None = None
    in_comp: list[int] | None = None
    in_seed: list[int] | None = None
    dist_arr: list[float] | None = None
    seed_eligible_bone_l: list[int] | None = None

    def _ensure_scalar_state() -> None:
        nonlocal adj_nbrs, adj_dists, pos_list, nx_l, ny_l, nz_l
        nonlocal in_weighted, in_comp, in_seed, dist_arr, seed_eligible_bone_l
        if adj_nbrs is not None:
            return
        indptr_l = indptr.tolist()
        nbrs_l = nbrs.tolist()
        dists_l = dists.tolist()
        adj_nbrs = [
            nbrs_l[indptr_l[i] : indptr_l[i + 1]] for i in range(n_verts)
        ]
        adj_dists = [
            dists_l[indptr_l[i] : indptr_l[i + 1]] for i in range(n_verts)
        ]
        pos_list = pos_w_np.tolist()
        nx_l = norm_w_np[:, 0].tolist()
        ny_l = norm_w_np[:, 1].tolist()
        nz_l = norm_w_np[:, 2].tolist()
        in_weighted = [0] * n_verts
        in_comp = [0] * n_verts
        in_seed = [0] * n_verts
        dist_arr = [math.inf] * n_verts
        seed_eligible_bone_l = (
            seed_eligible_bone_np.tolist()
            if seed_eligible_bone_np is not None
            else seed_eligible_bone
        )

    stamp = 0

    # Reusable numpy buffers for large components (>= 2000 verts)
    use_np_spfa = n_verts >= 2000
    if use_np_spfa:
        u_csr = np.repeat(np.arange(n_verts, dtype=np.int32), np.diff(indptr))
        lt_mask = u_csr < nbrs
        eu_base = u_csr[lt_mask]
        ev_base = nbrs[lt_mask]
        in_weighted_np = np.zeros(n_verts, dtype=np.int32)
        in_comp_np = np.zeros(n_verts, dtype=bool)
        in_seed_np = np.zeros(n_verts, dtype=bool)
        dist_arr_np = np.full(n_verts, np.inf, dtype=np.float64)
        parent_w_np = np.arange(n_verts, dtype=np.int32)
        g2l_np = np.full(n_verts, -1, dtype=np.int32)
        in_wave_np = np.zeros(n_verts, dtype=bool)
    else:
        eu_base = ev_base = in_weighted_np = in_comp_np = in_seed_np = dist_arr_np = parent_w_np = g2l_np = in_wave_np = None

    to_remove: dict[int, list[int]] = {}
    affected_verts: set[int] = set()
    pruned_by_topology = 0
    pruned_by_geodesic_normal = 0

    for isl in soft_islands:
        if not isl.vert_indices:
            continue

        if use_dense_w:
            assert W_dense is not None
            isl_verts_np = np.asarray(isl.vert_indices, dtype=np.int32)
            W_isl = W_dense[isl_verts_np]
            active_bones = np.flatnonzero(np.any(W_isl > 0.0, axis=0))
            if len(active_bones) <= 1:
                continue
            bone_items: list[tuple[int, np.ndarray | list[int]]] = []
            for b_i in active_bones.tolist():
                w_col = W_isl[:, b_i]
                w_arr_b = isl_verts_np[w_col > 0.0]
                bone_items.append((b_i, (w_arr_b, w_col[w_col > 0.0])))
        else:
            bone_to_verts_lists: list[list[int]] = [[] for _ in range(n_bones)]
            for v_idx in isl.vert_indices:
                vw = vert_weights[v_idx]
                if vw:
                    for b_i in vw:
                        bone_to_verts_lists[b_i].append(v_idx)

            bone_to_verts: dict[int, list[int]] = {
                b_i: vl for b_i, vl in enumerate(bone_to_verts_lists) if vl
            }
            if len(bone_to_verts) <= 1:
                continue
            bone_items = list(bone_to_verts.items())

        isl_removals: dict[int, list[int]] = {}
        isl_topo_counts: dict[int, int] = {}
        isl_geo_counts: dict[int, int] = {}
        isl_anchor_dists: dict[int, float] = {}

        for b_idx, w_payload in bone_items:
            head_np = heads[b_idx]
            tail_np = tails[b_idx]

            if use_dense_w:
                w_arr, w_vals = w_payload  # type: ignore[misc]
                if len(w_arr) == 0:
                    continue
                strong_mask = w_vals > 0.1
                cand_seed_arr = w_arr[strong_mask] if np.any(strong_mask) else w_arr
                cand_seed_arr = np.sort(cand_seed_arr)
                cand_pts = pos_w_np[cand_seed_arr]
                cand_dists = _point_to_segment_distances_numpy(
                    cand_pts, head_np, tail_np
                )
                min_cand_i = int(np.argmin(cand_dists))
                v_anchor = int(cand_seed_arr[min_cand_i])
                isl_anchor_dists[b_idx] = float(cand_dists[min_cand_i])
                weighted_count_b = len(w_arr)
            else:
                weighted_list = w_payload  # type: ignore[assignment]
                if not weighted_list:
                    continue
                strong = [v for v in weighted_list if vert_weights[v][b_idx] > 0.1]
                candidates = sorted(strong if strong else weighted_list)
                cand_pts = pos_w_np[np.asarray(candidates, dtype=np.int32)]
                cand_dists = _point_to_segment_distances_numpy(
                    cand_pts, head_np, tail_np
                )
                min_cand_i = int(np.argmin(cand_dists))
                v_anchor = candidates[min_cand_i]
                isl_anchor_dists[b_idx] = float(cand_dists[min_cand_i])
                weighted_count_b = len(weighted_list)

            stamp += 1
            cur_stamp = stamp

            if use_np_spfa and weighted_count_b >= 2000:
                assert (
                    in_weighted_np is not None
                    and in_comp_np is not None
                    and in_seed_np is not None
                    and dist_arr_np is not None
                    and parent_w_np is not None
                    and in_wave_np is not None
                    and eu_base is not None
                    and ev_base is not None
                )
                if not use_dense_w:
                    w_arr = np.asarray(weighted_list, dtype=np.int32)
                in_weighted_np[w_arr] = cur_stamp
                if len(w_arr) == isl.vert_count:
                    comp_arr = w_arr
                else:
                    w_edges = (in_weighted_np[eu_base] == cur_stamp) & (
                        in_weighted_np[ev_base] == cur_stamp
                    )
                    eu_w = eu_base[w_edges]
                    ev_w = ev_base[w_edges]
                    parent_w_np[w_arr] = w_arr
                    if len(eu_w) > 0:
                        for _ in range(32):
                            cu = parent_w_np[eu_w]
                            cv = parent_w_np[ev_w]
                            diff = cu != cv
                            if not np.any(diff):
                                break
                            cu_d = cu[diff]
                            cv_d = cv[diff]
                            np.minimum.at(
                                parent_w_np,
                                np.maximum(cu_d, cv_d),
                                np.minimum(cu_d, cv_d),
                            )
                            parent_w_np[w_arr] = parent_w_np[parent_w_np[w_arr]]
                            parent_w_np[w_arr] = parent_w_np[parent_w_np[w_arr]]
                        while True:
                            nxt_p = parent_w_np[parent_w_np[w_arr]]
                            if np.array_equal(nxt_p, parent_w_np[w_arr]):
                                break
                            parent_w_np[w_arr] = nxt_p
                    comp_root = parent_w_np[v_anchor]
                    comp_arr = w_arr[parent_w_np[w_arr] == comp_root]

                in_comp_np[comp_arr] = True
                if len(comp_arr) < len(w_arr):
                    topo_arr = w_arr[~in_comp_np[w_arr]]
                    rem = isl_removals.setdefault(b_idx, [])
                    rem.extend(topo_arr.tolist())
                    isl_topo_counts[b_idx] = isl_topo_counts.get(b_idx, 0) + len(
                        topo_arr
                    )

                in_seed_np[v_anchor] = True
                if seed_eligible_bone_np is not None:
                    s_front = np.array([v_anchor], dtype=np.int32)
                    seed_chunks = [s_front]
                    while len(s_front) > 0:
                        f_starts = indptr[s_front]
                        f_ends = indptr[s_front + 1]
                        f_counts = f_ends - f_starts
                        tot_fe = int(f_counts.sum())
                        if tot_fe == 0:
                            break
                        f_off = np.empty(len(s_front), dtype=np.int32)
                        f_off[0] = 0
                        if len(s_front) > 1:
                            np.cumsum(f_counts[:-1], out=f_off[1:])
                        fe_idx = np.repeat(f_starts - f_off, f_counts) + np.arange(
                            tot_fe, dtype=np.int32
                        )
                        fv_e = nbrs[fe_idx]
                        s_valid = (
                            in_comp_np[fv_e]
                            & (~in_seed_np[fv_e])
                            & (seed_eligible_bone_np[fv_e] == b_idx)
                        )
                        if not np.any(s_valid):
                            break
                        sv_cand = fv_e[s_valid]
                        if len(sv_cand) >= 64:
                            in_wave_np[sv_cand] = True
                            s_front = np.flatnonzero(in_wave_np)
                            in_wave_np[s_front] = False
                        elif len(sv_cand) > 1:
                            s_front = np.unique(sv_cand)
                        else:
                            s_front = sv_cand
                        in_seed_np[s_front] = True
                        seed_chunks.append(s_front)
                    seed_arr = (
                        np.concatenate(seed_chunks)
                        if len(seed_chunks) > 1
                        else seed_chunks[0]
                    )
                else:
                    _ensure_scalar_state()
                    assert adj_nbrs is not None
                    seed_list_s = [v_anchor]
                    sq_s: deque[int] = deque([v_anchor])
                    sq_pop_s = sq_s.popleft
                    sq_push_s = sq_s.append
                    while sq_s:
                        cur = sq_pop_s()
                        for nb in adj_nbrs[cur]:
                            if (
                                in_comp_np[nb]
                                and not in_seed_np[nb]
                                and seed_eligible_bone[nb] == b_idx
                            ):
                                in_seed_np[nb] = True
                                seed_list_s.append(nb)
                                sq_push_s(nb)
                    seed_arr = np.asarray(seed_list_s, dtype=np.int32)

                if len(seed_arr) == len(comp_arr):
                    in_seed_np[comp_arr] = False
                    in_comp_np[comp_arr] = False
                    continue

                cand_arr = comp_arr[~in_seed_np[comp_arr]]
                if len(cand_arr) == 0:
                    in_seed_np[comp_arr] = False
                    in_comp_np[comp_arr] = False
                    continue

                # Tight upper bound on max Euclidean distance from cand_arr to seed_arr (since v_anchor in seed_arr)
                c_diff = pos_w_np[cand_arr] - pos_w_np[v_anchor]
                max_anchor_euclid = float(np.sqrt(np.max(np.sum(c_diff * c_diff, axis=1))))
                dist_arr_np[seed_arr] = 0.0
                r_cap = max(
                    geo_floor,
                    extreme_geo_floor,
                    max_detour_mult * max(max_anchor_euclid, voxel_eff),
                ) + 1e-6

                # 1-hop seed boundary expansion into comp - seeds
                s_starts = indptr[seed_arr]
                s_ends = indptr[seed_arr + 1]
                s_counts = s_ends - s_starts
                tot_se = int(s_counts.sum())
                if tot_se > 0:
                    s_off = np.empty(len(seed_arr), dtype=np.int32)
                    s_off[0] = 0
                    if len(seed_arr) > 1:
                        np.cumsum(s_counts[:-1], out=s_off[1:])
                    se_idx = np.repeat(s_starts - s_off, s_counts) + np.arange(
                        tot_se, dtype=np.int32
                    )
                    sv_e = nbrs[se_idx]
                    s_valid = in_comp_np[sv_e] & (~in_seed_np[sv_e])
                    if np.any(s_valid):
                        sv_u = sv_e[s_valid]
                        sd_u = dists[se_idx[s_valid]]
                        np.minimum.at(dist_arr_np, sv_u, sd_u)
                        if len(sv_u) >= 64:
                            in_wave_np[sv_u] = True
                            frontier = np.flatnonzero(in_wave_np)
                            in_wave_np[frontier] = False
                        elif len(sv_u) > 1:
                            frontier = np.unique(sv_u)
                        else:
                            frontier = sv_u
                        frontier = frontier[dist_arr_np[frontier] <= r_cap]
                    else:
                        frontier = np.empty(0, dtype=np.int32)
                else:
                    frontier = np.empty(0, dtype=np.int32)

                while len(frontier) > 0:
                    f_starts = indptr[frontier]
                    f_ends = indptr[frontier + 1]
                    f_counts = f_ends - f_starts
                    tot_fe = int(f_counts.sum())
                    if tot_fe == 0:
                        break
                    f_off = np.empty(len(frontier), dtype=np.int32)
                    f_off[0] = 0
                    if len(frontier) > 1:
                        np.cumsum(f_counts[:-1], out=f_off[1:])
                    fe_idx = np.repeat(f_starts - f_off, f_counts) + np.arange(
                        tot_fe, dtype=np.int32
                    )
                    fu_e = np.repeat(frontier, f_counts)
                    fv_e = nbrs[fe_idx]
                    f_nd = dist_arr_np[fu_e] + dists[fe_idx]
                    f_valid = (
                        in_comp_np[fv_e]
                        & (f_nd < dist_arr_np[fv_e])
                        & (f_nd <= r_cap)
                    )
                    if not np.any(f_valid):
                        break
                    fv_u = fv_e[f_valid]
                    fnd_u = f_nd[f_valid]
                    np.minimum.at(dist_arr_np, fv_u, fnd_u)
                    if len(fv_u) >= 64:
                        in_wave_np[fv_u] = True
                        frontier = np.flatnonzero(in_wave_np)
                        in_wave_np[frontier] = False
                    elif len(fv_u) > 1:
                        frontier = np.unique(fv_u)
                    else:
                        frontier = fv_u

                d_geo_cand = dist_arr_np[cand_arr]
                far_mask = d_geo_cand > min_trigger_geo
                if np.any(far_mask):
                    far_cands = cand_arr[far_mask]
                    far_d_geo = d_geo_cand[far_mask]
                    over_cap = far_d_geo > r_cap
                    rem = isl_removals.setdefault(b_idx, [])
                    geo_cnt = 0
                    if np.any(over_cap):
                        oc_arr = far_cands[over_cap]
                        rem.extend(oc_arr.tolist())
                        geo_cnt += len(oc_arr)

                    check_arr = far_cands[~over_cap]
                    check_d_geo = far_d_geo[~over_cap]
                    if len(check_arr) > 0:
                        # Exact AABB lower bound on Euclidean distance to seed_arr
                        seed_pts = pos_w_np[seed_arr]
                        s_min = seed_pts.min(axis=0)
                        s_max = seed_pts.max(axis=0)
                        c_pts = pos_w_np[check_arr]
                        d_box_vec = np.maximum(
                            np.maximum(s_min - c_pts, 0.0), c_pts - s_max
                        )
                        box_denom = np.maximum(
                            np.sqrt(np.sum(d_box_vec * d_box_vec, axis=1)), voxel_eff
                        )
                        maybe_bleed = (
                            (check_d_geo > extreme_geo_floor)
                            & (check_d_geo > 6.0 * box_denom)
                        ) | (
                            (check_d_geo > geo_floor)
                            & (check_d_geo > detour_ratio * box_denom)
                        )
                        check_arr = check_arr[maybe_bleed]
                        check_d_geo = check_d_geo[maybe_bleed]
                    if len(check_arr) > 0:
                        if pos_list is None:
                            pos_list = pos_w_np.tolist()
                        seed_kd = KDTree(len(seed_arr))
                        seed_kd_insert = seed_kd.insert
                        for s in seed_arr.tolist():
                            seed_kd_insert(pos_list[s], s)
                        seed_kd.balance()
                        seed_kd_find = seed_kd.find
                        kd_res = [
                            (sn, float(de))
                            for _, sn, de in map(
                                seed_kd_find, (pos_list[v] for v in check_arr.tolist())
                            )
                        ]
                        s_near_np = np.asarray(
                            [r[0] for r in kd_res], dtype=np.int32
                        )
                        denom_np = np.maximum(
                            np.asarray([r[1] for r in kd_res], dtype=np.float64),
                            voxel_eff,
                        )
                        dot_ns = np.sum(
                            norm_w_np[check_arr] * norm_w_np[s_near_np], axis=1
                        )
                        bleed_mask = (
                            (check_d_geo > extreme_geo_floor)
                            & (check_d_geo > 6.0 * denom_np)
                        ) | (
                            (check_d_geo > geo_floor)
                            & (check_d_geo > detour_ratio * denom_np)
                            & (dot_ns < cos_thresh)
                        )
                        if np.any(bleed_mask):
                            b_verts = check_arr[bleed_mask]
                            rem.extend(b_verts.tolist())
                            geo_cnt += len(b_verts)
                    if geo_cnt > 0:
                        isl_geo_counts[b_idx] = isl_geo_counts.get(b_idx, 0) + geo_cnt

                dist_arr_np[comp_arr] = np.inf
                in_seed_np[comp_arr] = False
                in_comp_np[comp_arr] = False
                continue

            _ensure_scalar_state()
            assert (
                adj_nbrs is not None
                and adj_dists is not None
                and pos_list is not None
                and nx_l is not None
                and ny_l is not None
                and nz_l is not None
                and in_weighted is not None
                and in_comp is not None
                and in_seed is not None
                and dist_arr is not None
                and seed_eligible_bone_l is not None
            )
            w_iter = w_arr.tolist() if use_dense_w else weighted_list
            for v in w_iter:
                in_weighted[v] = cur_stamp

            # Connected weighted component C_{I,B} containing v_anchor
            in_comp[v_anchor] = cur_stamp
            comp_list: list[int] = [v_anchor]
            q: deque[int] = deque([v_anchor])
            q_pop = q.popleft
            q_push = q.append
            while q:
                cur = q_pop()
                for nb in adj_nbrs[cur]:
                    if in_weighted[nb] == cur_stamp and in_comp[nb] != cur_stamp:
                        in_comp[nb] = cur_stamp
                        comp_list.append(nb)
                        q_push(nb)

            # Step 1: Prune disconnected weighted patches outside C_{I,B}
            if len(comp_list) < len(w_iter):
                rem = isl_removals.setdefault(b_idx, [])
                topo_cnt = 0
                for v in w_iter:
                    if in_comp[v] != cur_stamp:
                        rem.append(v)
                        topo_cnt += 1
                isl_topo_counts[b_idx] = isl_topo_counts.get(b_idx, 0) + topo_cnt

            # Primary seed set S_{I,B} strictly within C_{I,B}
            in_seed[v_anchor] = cur_stamp
            seed_list = [v_anchor]
            sq = deque([v_anchor])
            sq_pop = sq.popleft
            sq_push = sq.append
            while sq:
                cur = sq_pop()
                for nb in adj_nbrs[cur]:
                    if (
                        in_comp[nb] == cur_stamp
                        and in_seed[nb] != cur_stamp
                        and seed_eligible_bone_l[nb] == b_idx
                    ):
                        in_seed[nb] = cur_stamp
                        seed_list.append(nb)
                        sq_push(nb)

            if len(seed_list) == len(comp_list):
                continue

            targets = [v for v in comp_list if in_seed[v] != cur_stamp]
            if not targets:
                continue

            seed_kd = KDTree(len(seed_list))
            seed_kd_insert = seed_kd.insert
            for s in seed_list:
                seed_kd_insert(pos_list[s], s)
            seed_kd.balance()
            seed_kd_find = seed_kd.find

            t_s_near: list[int] = [0] * len(targets)
            t_d_euclid: list[float] = [0.0] * len(targets)
            max_cand_euclid = 0.0
            for idx_t, v in enumerate(targets):
                _s_co, s_near, d_euclid = seed_kd_find(pos_list[v])
                de = float(d_euclid)
                t_s_near[idx_t] = s_near
                t_d_euclid[idx_t] = de
                if de > max_cand_euclid:
                    max_cand_euclid = de

            r_cap = max(
                geo_floor,
                extreme_geo_floor,
                max_detour_mult * max(max_cand_euclid, voxel_eff),
            ) + 1e-6

            # Step 2: Exact bounded-radius CSR Dijkstra on subgraph C_{I,B}
            pq: list[tuple[float, int]] = []
            for s in seed_list:
                dist_arr[s] = 0.0
                ds_s = adj_dists[s]
                for idx_e, nb in enumerate(adj_nbrs[s]):
                    if in_comp[nb] == cur_stamp and in_seed[nb] != cur_stamp:
                        elen = ds_s[idx_e]
                        if elen < dist_arr[nb]:
                            dist_arr[nb] = elen
                            pq.append((elen, nb))
            heapq.heapify(pq)

            remaining_targets = len(targets)
            heappop = heapq.heappop
            heappush = heapq.heappush
            while pq:
                d_cur, u = heappop(pq)
                if d_cur > dist_arr[u]:
                    continue
                if d_cur > r_cap:
                    break
                remaining_targets -= 1
                if remaining_targets <= 0:
                    break
                ds_u = adj_dists[u]
                for idx_e, nb in enumerate(adj_nbrs[u]):
                    if in_comp[nb] != cur_stamp:
                        continue
                    nd = d_cur + ds_u[idx_e]
                    if nd < dist_arr[nb]:
                        dist_arr[nb] = nd
                        heappush(pq, (nd, nb))

            rem = isl_removals.setdefault(b_idx, [])
            geo_cnt = 0
            for idx_t, v in enumerate(targets):
                d_geo = dist_arr[v]
                if d_geo > r_cap:
                    rem.append(v)
                    geo_cnt += 1
                    continue
                d_euclid = t_d_euclid[idx_t]
                denom = d_euclid if d_euclid > voxel_eff else voxel_eff
                if d_geo > extreme_geo_floor and d_geo > 6.0 * denom:
                    rem.append(v)
                    geo_cnt += 1
                elif d_geo > geo_floor and d_geo > detour_ratio * denom:
                    s_near = t_s_near[idx_t]
                    dot_ns = (
                        nx_l[v] * nx_l[s_near]
                        + ny_l[v] * ny_l[s_near]
                        + nz_l[v] * nz_l[s_near]
                    )
                    if dot_ns < cos_thresh:
                        rem.append(v)
                        geo_cnt += 1

            for v in comp_list:
                dist_arr[v] = math.inf

            if geo_cnt > 0:
                isl_geo_counts[b_idx] = isl_geo_counts.get(b_idx, 0) + geo_cnt

        # Island-wipe safety guard: never strip an entire island to 0 weighted vertices
        if isl_removals:
            total_rem_entries = sum(len(vl) for vl in isl_removals.values())
            if use_dense_w:
                assert W_dense is not None and g2l_np is not None
                w_isl_mask = np.any(W_isl > 0.0, axis=1)
                weighted_isl_cnt = int(np.count_nonzero(w_isl_mask))
                if total_rem_entries >= weighted_isl_cnt:
                    g2l_np[isl_verts_np] = np.arange(len(isl_verts_np), dtype=np.int32)
                    rem_mask_isl = np.zeros((len(isl_verts_np), n_bones), dtype=bool)
                    for b_i, v_list in isl_removals.items():
                        if v_list:
                            loc = g2l_np[np.asarray(v_list, dtype=np.int32)]
                            rem_mask_isl[loc[loc >= 0], b_i] = True
                    g2l_np[isl_verts_np] = -1
                    surviving_verts = int(
                        np.count_nonzero(
                            np.any((W_isl[w_isl_mask] > 0.0) & (~rem_mask_isl[w_isl_mask]), axis=1)
                        )
                    )
                else:
                    surviving_verts = 1
            else:
                weighted_in_isl = [
                    v_idx for v_idx in isl.vert_indices if vert_weights[v_idx]
                ]
                if total_rem_entries >= len(weighted_in_isl):
                    removed_bones_by_vert: dict[int, set[int]] = {}
                    for b_i, v_list in isl_removals.items():
                        for v_idx in v_list:
                            removed_bones_by_vert.setdefault(v_idx, set()).add(b_i)

                    surviving_verts = sum(
                        1
                        for v_idx in weighted_in_isl
                        if any(
                            b not in removed_bones_by_vert.get(v_idx, ())
                            for b in vert_weights[v_idx]
                        )
                    )
                else:
                    surviving_verts = 1
            if surviving_verts == 0:
                dom_idx = (
                    bone_name_to_idx.get(isl.dominant_bone_name)
                    if isl.dominant_bone_name
                    else None
                )
                if use_dense_w:
                    active_set = {b for b, _ in bone_items}
                    if dom_idx is not None and dom_idx in active_set:
                        spare_bone = dom_idx
                    else:
                        spare_bone = min(
                            active_set,
                            key=lambda b: (
                                isl_anchor_dists.get(b, math.inf),
                                -int(np.count_nonzero(W_isl[:, b] > 0.0)),
                                bone_names[b],
                            ),
                        )
                else:
                    if dom_idx is not None and dom_idx in bone_to_verts:
                        spare_bone = dom_idx
                    else:
                        spare_bone = min(
                            bone_to_verts.keys(),
                            key=lambda b: (
                                isl_anchor_dists.get(b, math.inf),
                                -len(bone_to_verts[b]),
                                bone_names[b],
                            ),
                        )
                isl_removals.pop(spare_bone, None)
                isl_topo_counts.pop(spare_bone, None)
                isl_geo_counts.pop(spare_bone, None)

            for b_i, v_list in isl_removals.items():
                if not v_list:
                    continue
                vg_idx = vg_by_bone[bone_names[b_i]].index
                to_remove.setdefault(vg_idx, []).extend(v_list)
                affected_verts.update(v_list)
            pruned_by_topology += sum(isl_topo_counts.values())
            pruned_by_geodesic_normal += sum(isl_geo_counts.values())

    if to_remove:
        vgroups = mesh_obj.vertex_groups
        for vg_idx, v_list in to_remove.items():
            if v_list:
                vgroups[vg_idx].remove(v_list)
        mesh.update()

    total_pruned = pruned_by_topology + pruned_by_geodesic_normal
    return AntiBleedResult(
        pruned_entries=total_pruned,
        pruned_by_topology=pruned_by_topology,
        pruned_by_geodesic_normal=pruned_by_geodesic_normal,
        affected_verts=len(affected_verts),
    )
