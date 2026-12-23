"""Automated pose-spike QA, same-island weight smoothing, L/R symmetry, and heatmap preview."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import re
import statistics
from typing import Iterable, Optional

import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree
import numpy as np

from .cageskin_islands import (
    build_mesh_seam_adjacency,
    classify_islands,
    collect_deform_bone_segments_world,
    segment_mesh_islands,
)
from .cageskin_proxy_skin import _ensure_object_mode, _world_bbox_diagonal
from .cageskin_weight_qa import (
    _deform_group_indices,
    clamp_and_normalize_weights,
    inspect_weights,
)

HEATMAP_ATTR_NAME = "__CageSkin_Heatmap"
_HEATMAP_PREV_COLOR_PROP = "__cageskin_prev_color"
_HEATMAP_PREV_SHADING_PROP = "__cageskin_prev_shading"
_HEATMAP_PREV_RENDER_IDX_PROP = "__cageskin_prev_render_idx"

_ALLOWED_EVAL_MODS = frozenset(
    {"ARMATURE", "CORRECTIVE_SMOOTH", "LAPLACIANSMOOTH", "SMOOTH"}
)
_DISTAL_TOKENS = (
    "forearm",
    "elbow",
    "hand",
    "shin",
    "knee",
    "calf",
    "lowerleg",
)
_PROXIMAL_TOKENS = (
    "upperarm",
    "shoulder",
    "thigh",
    "upleg",
)
_AXIAL_TOKENS = (
    "spine",
    "chest",
    "torso",
    "waist",
    "neck",
    "head",
)
_SUB_BONE_EXCLUDE_TOKENS = (
    "thumb",
    "index",
    "middle",
    "ring",
    "pinky",
    "toe",
    "end",
    "nub",
    "twist",
    "roll",
    "eye",
    "jaw",
)
_SUFFIX_SIDE_RE = re.compile(r"([._-])([LlRr])$")
_WORD_SIDE_RE = re.compile(
    r"(?:(?<=^)|(?<=[^A-Za-z]))(left|right)(?=$|[A-Z0-9_.\-:])",
    flags=re.IGNORECASE,
)


@dataclass
class PoseSpikeResult:
    tested_bones: int
    poses_tested: int
    spikes_before: int
    spike_indices_before: tuple[int, ...]
    max_stretch_before: float
    spikes_after: int
    spike_indices_after: tuple[int, ...]
    max_stretch_after: float
    fixed_verts: int


@dataclass
class WeightSmoothResult:
    smoothed_verts: int
    iterations_run: int
    rigid_skipped_verts: int
    max_influences_after: int


@dataclass
class SymmetryResult:
    paired_bones: int
    matched_verts: int
    unmatched_verts: int
    asymmetric_verts: int
    max_weight_diff: float
    mean_weight_diff: float
    modified_verts: int


@dataclass
class HeatmapResult:
    active: bool
    orphan_verts: int
    over_limit_verts: int
    valid_verts: int
    attribute_name: str


def _bone_side(name: str) -> str:
    m_suf = _SUFFIX_SIDE_RE.search(name)
    if m_suf:
        return "L" if m_suf.group(2).upper() == "L" else "R"
    m_word = _WORD_SIDE_RE.search(name)
    if m_word:
        return "L" if m_word.group(1).lower() == "left" else "R"
    return ""


def _swap_side_token(name: str) -> Optional[str]:
    m_suf = _SUFFIX_SIDE_RE.search(name)
    if m_suf:
        sep, ch = m_suf.group(1), m_suf.group(2)
        if ch == "L":
            swapped = "R"
        elif ch == "R":
            swapped = "L"
        elif ch == "l":
            swapped = "r"
        else:
            swapped = "l"
        return name[: m_suf.start()] + sep + swapped

    matches = list(_WORD_SIDE_RE.finditer(name))
    if not matches:
        return None
    # Replace the last Left/Right boundary match so prefixed paths stay intact
    m = matches[-1]
    tok = m.group(1)
    if tok.lower() == "left":
        if tok.isupper():
            rep = "RIGHT"
        elif tok.islower():
            rep = "right"
        else:
            rep = "Right"
    else:
        if tok.isupper():
            rep = "LEFT"
        elif tok.islower():
            rep = "left"
        else:
            rep = "Left"
    return name[: m.start(1)] + rep + name[m.end(1) :]


def pair_symmetric_bones(deform_names: Iterable[str]) -> dict[str, str]:
    """Return strict bijective L/R bone mapping (unpaired bones map to themselves)."""
    names = list(deform_names)
    name_set = set(names)
    tentative: dict[str, str] = {}
    for name in names:
        cand = _swap_side_token(name)
        if cand is not None and cand != name and cand in name_set:
            tentative[name] = cand
        else:
            tentative[name] = name

    pairs: dict[str, str] = {}
    for name in names:
        cand = tentative[name]
        if cand != name and tentative.get(cand) == name:
            pairs[name] = cand
        else:
            pairs[name] = name
    return pairs


def _classify_stress_bones(
    mesh_obj: bpy.types.Object,
    deform_names: list[str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Classify deform bones into (proximal, distal, axial, tested_all) without chain coiling."""
    has_thigh = any(
        any(tok in n.lower() for tok in ("upleg", "thigh"))
        for n in deform_names
    )

    proximal_slots: dict[tuple[str, str], tuple[int, str]] = {}
    distal_slots: dict[tuple[str, str], tuple[int, str]] = {}
    axial: list[str] = []

    for name in deform_names:
        nl = name.lower()
        if any(tok in nl for tok in _SUB_BONE_EXCLUDE_TOKENS):
            continue

        side = _bone_side(name)

        # Distal limb slots (max 1 primary bone per segment per side)
        if "forearm" in nl:
            key = ("forearm", side)
            cand = (0, name)
            if key not in distal_slots or cand[0] < distal_slots[key][0]:
                distal_slots[key] = cand
            continue
        if any(tok in nl for tok in ("elbow", "hand")):
            key = ("forearm", side)
            cand = (1, name)
            if key not in distal_slots or cand[0] < distal_slots[key][0]:
                distal_slots[key] = cand
            continue
        if any(tok in nl for tok in ("shin", "calf", "lowerleg")) or (
            "leg" in nl
            and has_thigh
            and "upleg" not in nl
            and "thigh" not in nl
        ):
            key = ("shin", side)
            cand = (0, name)
            if key not in distal_slots or cand[0] < distal_slots[key][0]:
                distal_slots[key] = cand
            continue
        if "knee" in nl:
            key = ("shin", side)
            cand = (1, name)
            if key not in distal_slots or cand[0] < distal_slots[key][0]:
                distal_slots[key] = cand
            continue

        # Proximal limb slots (max 1 primary bone per segment per side)
        if "upperarm" in nl or "arm" in nl:
            key = ("upperarm", side)
            cand = (0 if "upperarm" in nl else 1, name)
            if key not in proximal_slots or cand[0] < proximal_slots[key][0]:
                proximal_slots[key] = cand
            continue
        if "shoulder" in nl:
            key = ("upperarm", side)
            cand = (2, name)
            if key not in proximal_slots or cand[0] < proximal_slots[key][0]:
                proximal_slots[key] = cand
            continue
        if "upleg" in nl or "thigh" in nl:
            key = ("thigh", side)
            cand = (0, name)
            if key not in proximal_slots or cand[0] < proximal_slots[key][0]:
                proximal_slots[key] = cand
            continue
        if "leg" in nl and not has_thigh:
            key = ("thigh", side)
            cand = (1, name)
            if key not in proximal_slots or cand[0] < proximal_slots[key][0]:
                proximal_slots[key] = cand
            continue

        if any(tok in nl for tok in _AXIAL_TOKENS):
            axial.append(name)

    proximal = [val[1] for val in proximal_slots.values()]
    distal = [val[1] for val in distal_slots.values()]
    tested = proximal + distal + axial

    if len(tested) < 2:
        active_vg = [
            name for name in deform_names if mesh_obj.vertex_groups.get(name) is not None
        ]
        fallback = (active_vg if active_vg else deform_names)[:8]
        proximal = fallback[0::2]
        distal = fallback[1::2]
        axial = []
        tested = list(fallback)

    return proximal, distal, axial, tested


def _build_stress_poses(
    proximal: list[str],
    distal: list[str],
    axial: list[str],
    pose_angle_deg: float,
) -> list[dict[str, tuple[float, float, float]]]:
    rad = math.radians(pose_angle_deg)
    poses: list[dict[str, tuple[float, float, float]]] = []

    if proximal:
        poses.append({b: (rad, 0.0, 0.0) for b in proximal})
        poses.append({b: (-rad, 0.0, 0.0) for b in proximal})
        poses.append({b: (0.0, 0.0, rad) for b in proximal})
        poses.append({b: (0.0, 0.0, -rad) for b in proximal})

    # Keep Opposing L vs R strictly to proximal limbs to avoid parent+child coiling
    left_prox = [b for b in proximal if _bone_side(b) == "L"]
    right_prox = [b for b in proximal if _bone_side(b) == "R"]
    if left_prox and right_prox:
        opposing_x = {b: (rad, 0.0, 0.0) for b in left_prox}
        opposing_x.update({b: (-rad, 0.0, 0.0) for b in right_prox})
        poses.append(opposing_x)

        opposing_z = {b: (0.0, 0.0, rad) for b in left_prox}
        opposing_z.update({b: (0.0, 0.0, -rad) for b in right_prox})
        poses.append(opposing_z)
    elif proximal and distal:
        opposing_x = {b: (rad, 0.0, 0.0) for b in proximal}
        opposing_x.update({b: (-rad, 0.0, 0.0) for b in distal})
        poses.append(opposing_x)

    if distal:
        poses.append({b: (rad, 0.0, 0.0) for b in distal})
        poses.append({b: (0.0, 0.0, rad) for b in distal})

    if axial:
        axial_rad = rad / max(1, len(axial))
        poses.append({b: (axial_rad, 0.0, 0.0) for b in axial})
        poses.append({b: (0.0, 0.0, axial_rad) for b in axial})

    if not poses and (proximal or distal):
        all_l = proximal + distal
        poses.append({b: (rad, 0.0, 0.0) for b in all_l})
        poses.append({b: (-rad, 0.0, 0.0) for b in all_l})

    return poses


def _isolate_spike_vertices(
    valid_edges: np.ndarray,
    edge_stretch: np.ndarray,
    n_verts: int,
    spike_threshold: float,
) -> tuple[set[int], float]:
    """Identify primary spike vertices via per-vertex median stretch + residual edge tie-breaker."""
    if len(valid_edges) == 0:
        return set(), 1.0

    v_stretches: list[list[float]] = [[] for _ in range(n_verts)]
    for e_idx in range(len(valid_edges)):
        u = int(valid_edges[e_idx, 0])
        v = int(valid_edges[e_idx, 1])
        s = float(edge_stretch[e_idx])
        v_stretches[u].append(s)
        v_stretches[v].append(s)

    mean_stretch = [0.0] * n_verts
    max_stretch_v = [1.0] * n_verts
    flagged: set[int] = set()

    for v_idx, vals in enumerate(v_stretches):
        if not vals:
            continue
        mean_stretch[v_idx] = sum(vals) / len(vals)
        max_stretch_v[v_idx] = max(vals)
        if statistics.median(vals) > spike_threshold:
            flagged.add(v_idx)

    for e_idx in range(len(valid_edges)):
        s = float(edge_stretch[e_idx])
        if s <= spike_threshold:
            continue
        u = int(valid_edges[e_idx, 0])
        v = int(valid_edges[e_idx, 1])
        if u in flagged or v in flagged:
            continue
        key_u = (mean_stretch[u], max_stretch_v[u], -u)
        key_v = (mean_stretch[v], max_stretch_v[v], -v)
        flagged.add(u if key_u >= key_v else v)

    overall_max = float(np.max(edge_stretch)) if len(edge_stretch) > 0 else 1.0
    return flagged, overall_max


def detect_and_fix_pose_spikes(
    context: bpy.types.Context,
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    spike_threshold: float = 3.0,
    pose_angle_deg: float = 45.0,
    auto_fix: bool = True,
    max_influences: int = 4,
    max_fix_passes: int = 2,
    protect_rigid: bool = True,
    rigid_island_mode: str = "AUTO",
    seam_weld_eps: float = 1e-5,
) -> PoseSpikeResult:
    """Stress-pose an armature and detect/fix extreme edge-stretching skinning spikes."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")
    if armature_obj is None or armature_obj.type != "ARMATURE":
        raise ValueError("armature_obj must be a valid ARMATURE object")

    deform_names = [b.name for b in armature_obj.data.bones if b.use_deform]
    if not deform_names:
        raise ValueError(
            f"Armature '{armature_obj.name}' has no deform bones (use_deform=True)"
        )

    arm_mod = None
    for mod in mesh_obj.modifiers:
        if mod.type == "ARMATURE" and mod.object == armature_obj:
            arm_mod = mod
            break
    if arm_mod is None or not arm_mod.use_vertex_groups:
        raise ValueError(
            f"Mesh '{mesh_obj.name}' requires an Armature modifier targeting "
            f"'{armature_obj.name}' with use_vertex_groups=True"
        )

    _ensure_object_mode(context)

    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)

    orig_pose_position = armature_obj.data.pose_position
    orig_mod_viewports = [(mod, mod.show_viewport) for mod in mesh_obj.modifiers]

    saved_anim = None
    anim_data = armature_obj.animation_data
    if anim_data is not None:
        has_slot = hasattr(anim_data, "action_slot")
        saved_anim = (
            anim_data.action,
            getattr(anim_data, "action_slot", None) if has_slot else None,
            has_slot,
            anim_data.use_nla,
        )

    saved_pose_bones = []
    saved_constraints = []
    if armature_obj.pose is not None:
        for pb in armature_obj.pose.bones:
            saved_pose_bones.append(
                (
                    pb,
                    pb.rotation_mode,
                    pb.rotation_euler.copy(),
                    pb.rotation_quaternion.copy(),
                    tuple(pb.rotation_axis_angle),
                    pb.location.copy(),
                    pb.scale.copy(),
                )
            )
            for con in pb.constraints:
                saved_constraints.append((con, con.mute))

    try:
        if anim_data is not None:
            anim_data.action = None
            anim_data.use_nla = False
        for con, _ in saved_constraints:
            con.mute = True
        for mod, _ in orig_mod_viewports:
            if mod is arm_mod:
                mod.show_viewport = True
            elif mod.type not in _ALLOWED_EVAL_MODS:
                mod.show_viewport = False

        def _get_eval_coords() -> np.ndarray:
            deps = context.evaluated_depsgraph_get()
            eval_obj = mesh_obj.evaluated_get(deps)
            eval_mesh = eval_obj.data
            if len(eval_mesh.vertices) != n_verts:
                raise ValueError(
                    f"Evaluated vertex count mismatch ({len(eval_mesh.vertices)} vs {n_verts})"
                )
            buf = np.empty(n_verts * 3, dtype=np.float64)
            eval_mesh.vertices.foreach_get("co", buf)
            return buf.reshape((n_verts, 3))

        # Capture rest baseline
        armature_obj.data.pose_position = "REST"
        context.view_layer.update()

        if n_verts == 0 or len(mesh.edges) == 0:
            return PoseSpikeResult(0, 0, 0, (), 1.0, 0, (), 1.0, 0)

        rest_coords = _get_eval_coords()
        local_diag = float(
            np.linalg.norm(np.max(rest_coords, axis=0) - np.min(rest_coords, axis=0))
        )
        min_edge_len = max(1e-7, local_diag * 1e-5)

        e_buf = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", e_buf)
        e_pairs = e_buf.reshape((len(mesh.edges), 2))
        rest_lens = np.linalg.norm(
            rest_coords[e_pairs[:, 1]] - rest_coords[e_pairs[:, 0]], axis=1
        )
        valid_mask = rest_lens >= min_edge_len
        valid_edges = e_pairs[valid_mask]
        valid_rest_lens = np.maximum(rest_lens[valid_mask], 1e-7)

        proximal, distal, axial, tested_bones = _classify_stress_bones(
            mesh_obj, deform_names
        )
        if len(valid_edges) == 0:
            return PoseSpikeResult(
                tested_bones=len(tested_bones),
                poses_tested=0,
                spikes_before=0,
                spike_indices_before=(),
                max_stretch_before=1.0,
                spikes_after=0,
                spike_indices_after=(),
                max_stretch_after=1.0,
                fixed_verts=0,
            )

        poses = _build_stress_poses(proximal, distal, axial, pose_angle_deg)
        deform_pbones = [
            armature_obj.pose.bones[n]
            for n in deform_names
            if armature_obj.pose is not None and n in armature_obj.pose.bones
        ]

        def _measure_edge_stretches() -> np.ndarray:
            armature_obj.data.pose_position = "POSE"
            max_stretch = np.ones(len(valid_edges), dtype=np.float64)
            for pose_rot in poses:
                for pb in deform_pbones:
                    pb.rotation_mode = "XYZ"
                    pb.rotation_euler = pose_rot.get(pb.name, (0.0, 0.0, 0.0))
                    pb.location = (0.0, 0.0, 0.0)
                    pb.scale = (1.0, 1.0, 1.0)
                context.view_layer.update()
                coords = _get_eval_coords()
                eval_lens = np.linalg.norm(
                    coords[valid_edges[:, 1]] - coords[valid_edges[:, 0]], axis=1
                )
                pose_stretch = eval_lens / valid_rest_lens
                max_stretch = np.maximum(max_stretch, pose_stretch)
            return max_stretch

        edge_stretch_before = _measure_edge_stretches()
        flagged, max_stretch_before = _isolate_spike_vertices(
            valid_edges, edge_stretch_before, n_verts, spike_threshold
        )
        spike_indices_before = tuple(sorted(flagged))
        spikes_before = len(spike_indices_before)

        if not auto_fix or spikes_before == 0:
            return PoseSpikeResult(
                tested_bones=len(tested_bones),
                poses_tested=len(poses),
                spikes_before=spikes_before,
                spike_indices_before=spike_indices_before,
                max_stretch_before=max_stretch_before,
                spikes_after=spikes_before,
                spike_indices_after=spike_indices_before,
                max_stretch_after=max_stretch_before,
                fixed_verts=0,
            )

        analysis = segment_mesh_islands(
            mesh_obj, armature_obj=armature_obj, seam_weld_eps=seam_weld_eps
        )
        classify_islands(
            analysis,
            mesh_diag=_world_bbox_diagonal(mesh_obj),
            rigid_island_mode=rigid_island_mode,
        )
        _, adj = build_mesh_seam_adjacency(
            mesh, mesh_obj.matrix_world, seam_weld_eps=seam_weld_eps
        )
        v_to_isl = analysis.vert_to_island
        rigid_ids = set(analysis.rigid_accessory_ids) if protect_rigid else set()
        deform_ids = _deform_group_indices(mesh_obj, armature_obj)

        fixed_set: set[int] = set()
        current_flagged = set(flagged)
        edge_stretch_cur = edge_stretch_before
        spikes_after = spikes_before
        spike_indices_after = spike_indices_before
        max_stretch_after = max_stretch_before

        bone_names_seg: list[str] = []
        heads_seg: Optional[np.ndarray] = None
        tails_seg: Optional[np.ndarray] = None
        verts_world_np: Optional[np.ndarray] = None
        name_to_vg_idx: dict[str, int] = {}
        vg_idx_to_bone_idx: dict[int, int] = {}
        bone_family: list[set[int]] = []

        def _ensure_bone_seg_cache() -> None:
            nonlocal bone_names_seg, heads_seg, tails_seg, verts_world_np, name_to_vg_idx, vg_idx_to_bone_idx, bone_family
            if heads_seg is not None:
                return
            bone_names_seg, heads_seg, tails_seg = collect_deform_bone_segments_world(
                armature_obj
            )
            mw = np.asarray(mesh_obj.matrix_world, dtype=np.float64)
            v_local = np.empty(n_verts * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", v_local)
            v_local = v_local.reshape((n_verts, 3))
            verts_world_np = v_local @ mw[:3, :3].T + mw[:3, 3]
            bone_name_to_idx: dict[str, int] = {}
            for b_i, b_name in enumerate(bone_names_seg):
                bone_name_to_idx[b_name] = b_i
                vg = mesh_obj.vertex_groups.get(b_name)
                if vg is None:
                    vg = mesh_obj.vertex_groups.new(name=b_name)
                name_to_vg_idx[b_name] = vg.index
                vg_idx_to_bone_idx[vg.index] = b_i
                deform_ids.add(vg.index)
            bone_family = [{i} for i in range(len(bone_names_seg))]
            for b_i, b_name in enumerate(bone_names_seg):
                b = armature_obj.data.bones.get(b_name)
                if b is None:
                    continue
                cur_p = b.parent
                while cur_p is not None and cur_p.name not in bone_name_to_idx:
                    cur_p = cur_p.parent
                if cur_p is not None:
                    p_i = bone_name_to_idx[cur_p.name]
                    bone_family[b_i].add(p_i)
                    bone_family[p_i].add(b_i)

        def _point_to_all_bones(pt_world: np.ndarray) -> np.ndarray:
            seg = tails_seg - heads_seg
            seg_len_sq = np.sum(seg * seg, axis=1)
            seg_len_sq_safe = np.where(seg_len_sq > 1e-12, seg_len_sq, 1.0)
            diff = pt_world[None, :] - heads_seg
            t = np.clip(
                np.sum(diff * seg, axis=1) / seg_len_sq_safe, 0.0, 1.0
            )
            closest = heads_seg + t[:, None] * seg
            return np.sqrt(np.maximum(np.sum((pt_world[None, :] - closest) ** 2, axis=1), 0.0))

        world_diag = max(_world_bbox_diagonal(mesh_obj), 1e-4)

        twin_eps = max(seam_weld_eps, 1e-6 * world_diag)
        allow_sub_relax = spike_threshold <= 3.0
        for _pass in range(max(1, max_fix_passes)):
            if (
                not current_flagged
                and (not allow_sub_relax or max_stretch_after < 2.15)
            ) or not deform_ids:
                break

            if _pass == 0:
                # Pass 0: Pure same-island non-spike neighbor averaging
                vert_w: list[dict[int, float]] = [{} for _ in range(n_verts)]
                for v in mesh.vertices:
                    vw = vert_w[v.index]
                    for g in v.groups:
                        if g.group in deform_ids and g.weight > 1e-5:
                            vw[g.group] = float(g.weight)

                to_remove: dict[int, list[int]] = {}
                to_set: dict[int, list[tuple[int, float]]] = {}
                pass_modified = 0
                min_p0_d = max(1e-4 * world_diag, 1e-7)
                twin_p0_w = 1.0 / max(0.008 * world_diag, 1e-6)

                for v_idx in sorted(current_flagged):
                    isl_id = v_to_isl.get(v_idx, -1)
                    if protect_rigid and isl_id in rigid_ids:
                        continue

                    direct_donors: list[int] = [
                        u
                        for u in adj[v_idx]
                        if v_to_isl.get(u, -2) == isl_id and u not in current_flagged
                    ]
                    avg_w: dict[int, float] = {}
                    if direct_donors:
                        w_tot = 0.0
                        for u in direct_donors:
                            d_uv = adj[v_idx][u]
                            w_u = twin_p0_w if d_uv <= twin_eps else (1.0 / max(d_uv, min_p0_d))
                            w_tot += w_u
                            for gid, gw in vert_w[u].items():
                                avg_w[gid] = avg_w.get(gid, 0.0) + gw * w_u
                        if w_tot > 0.0:
                            inv_wt = 1.0 / w_tot
                            for gid in avg_w:
                                avg_w[gid] *= inv_wt
                    else:
                        donors: list[int] = []
                        visited: set[int] = {v_idx}
                        frontier: deque[int] = deque([v_idx])
                        while frontier:
                            next_frontier: deque[int] = deque()
                            hop_donors: list[int] = []
                            while frontier:
                                cur = frontier.popleft()
                                for nb in adj[cur]:
                                    if nb in visited or v_to_isl.get(nb, -2) != isl_id:
                                        continue
                                    visited.add(nb)
                                    if nb not in current_flagged:
                                        hop_donors.append(nb)
                                    else:
                                        next_frontier.append(nb)
                            if hop_donors:
                                donors = hop_donors
                                break
                            frontier = next_frontier

                        if not donors:
                            continue

                        inv_d = 1.0 / len(donors)
                        for u in donors:
                            for gid, gw in vert_w[u].items():
                                avg_w[gid] = avg_w.get(gid, 0.0) + gw * inv_d

                    if not avg_w:
                        continue

                    cur_gids = set(vert_w[v_idx].keys()) | set(avg_w.keys())
                    for gid in cur_gids:
                        new_val = avg_w.get(gid, 0.0)
                        if new_val < 1e-4:
                            if gid in vert_w[v_idx]:
                                to_remove.setdefault(gid, []).append(v_idx)
                        else:
                            to_set.setdefault(gid, []).append((v_idx, new_val))

                    fixed_set.add(v_idx)
                    pass_modified += 1

                if pass_modified == 0:
                    continue

                vgroups = mesh_obj.vertex_groups
                for gid, v_list in to_remove.items():
                    if v_list:
                        vgroups[gid].remove(v_list)
                for gid, pairs in to_set.items():
                    vg = vgroups[gid]
                    for v_i, w in pairs:
                        vg.add([v_i], w, "REPLACE")

                clamp_and_normalize_weights(
                    mesh_obj, armature_obj, max_influences=max_influences
                )

                edge_stretch_cur = _measure_edge_stretches()
                current_flagged, max_stretch_after = _isolate_spike_vertices(
                    valid_edges, edge_stretch_cur, n_verts, spike_threshold
                )
                spike_indices_after = tuple(sorted(current_flagged))
                spikes_after = len(spike_indices_after)
                if spikes_after == 0 and (
                    not allow_sub_relax or max_stretch_after < 2.15
                ):
                    break
            else:
                # Pass 1+: Two-stage repair (Stage B1: distant-bone patch decontamination
                # only while spikes_after > 0, Stage B2: monotonic local stretch-zone relaxation)
                pass_b1_modified = 0
                if current_flagged:
                    _ensure_bone_seg_cache()
                if current_flagged and bone_names_seg:
                    relax_thresh = min(spike_threshold, 2.15)

                    # Stage B1: Decontaminate distant-bone / wrong-side patches (up to 6 wavefronts)
                    for _wave in range(6):
                        if not current_flagged:
                            break

                        vert_w = [{} for _ in range(n_verts)]
                        for v in mesh.vertices:
                            vw = vert_w[v.index]
                            for g in v.groups:
                                if g.group in deform_ids and g.weight > 1e-5:
                                    vw[g.group] = float(g.weight)

                        dist_cache: dict[int, tuple[np.ndarray, float, int]] = {}

                        def _get_dists(vi: int) -> tuple[np.ndarray, float, int]:
                            cached = dist_cache.get(vi)
                            if cached is None:
                                d_arr = _point_to_all_bones(verts_world_np[vi])
                                best_i = int(np.argmin(d_arr))
                                cached = (d_arr, float(d_arr[best_i]), best_i)
                                dist_cache[vi] = cached
                            return cached

                        def _has_distant_bone(
                            vi: int, check_opp: bool = False, is_seed: bool = False
                        ) -> bool:
                            d_arr, min_d_v, best_i = _get_dists(vi)
                            thresh = max(1.85 * min_d_v, min_d_v + 0.015 * world_diag)
                            non_adj_thresh = max(1.55 * min_d_v, min_d_v + 0.025 * world_diag)
                            adj_thresh = max(3.0 * min_d_v, min_d_v + 0.08 * world_diag)
                            best_side = _bone_side(bone_names_seg[best_i])
                            opp_side = (
                                "R"
                                if best_side == "L"
                                else ("L" if best_side == "R" else "")
                            )
                            if opp_side:
                                opp_min = min(
                                    (
                                        float(d_arr[bi])
                                        for bi in range(len(bone_names_seg))
                                        if _bone_side(bone_names_seg[bi]) == opp_side
                                    ),
                                    default=math.inf,
                                )
                                if opp_min <= 1.25 * min_d_v:
                                    opp_side = ""

                            fam = bone_family[best_i]
                            for gid, gw in vert_w[vi].items():
                                if gw <= 0.05 or gid not in vg_idx_to_bone_idx:
                                    continue
                                b_i = vg_idx_to_bone_idx[gid]
                                b_side = _bone_side(bone_names_seg[b_i])
                                d_b = float(d_arr[b_i])
                                if b_i in fam:
                                    if d_b > adj_thresh:
                                        return True
                                else:
                                    if d_b > thresh:
                                        return True
                                    if is_seed and d_b > non_adj_thresh:
                                        return True
                                if (
                                    check_opp
                                    and opp_side
                                    and b_side == opp_side
                                    and d_b > max(1.35 * min_d_v, min_d_v + 0.015 * world_diag)
                                ):
                                    return True
                            return False

                        seeds_wave: set[int] = set(current_flagged)
                        stretch_edge_verts: set[int] = set(current_flagged)
                        for e_idx in range(len(valid_edges)):
                            if float(edge_stretch_cur[e_idx]) >= relax_thresh:
                                u_e = int(valid_edges[e_idx, 0])
                                v_e = int(valid_edges[e_idx, 1])
                                stretch_edge_verts.add(u_e)
                                stretch_edge_verts.add(v_e)
                                if _has_distant_bone(
                                    u_e, check_opp=(u_e in current_flagged), is_seed=True
                                ):
                                    seeds_wave.add(u_e)
                                if _has_distant_bone(
                                    v_e, check_opp=(v_e in current_flagged), is_seed=True
                                ):
                                    seeds_wave.add(v_e)

                        bfs_q: deque[int] = deque()
                        distant_patch: set[int] = set()
                        for sv in sorted(seeds_wave):
                            isl_sv = v_to_isl.get(sv, -1)
                            if protect_rigid and isl_sv in rigid_ids:
                                continue
                            if (
                                _has_distant_bone(
                                    sv,
                                    check_opp=(sv in current_flagged),
                                    is_seed=(sv in stretch_edge_verts),
                                )
                                or not vert_w[sv]
                            ):
                                if sv not in distant_patch:
                                    distant_patch.add(sv)
                                    bfs_q.append(sv)

                        while bfs_q:
                            cur = bfs_q.popleft()
                            isl_cur = v_to_isl.get(cur, -1)
                            for nb in adj[cur]:
                                if nb in distant_patch:
                                    continue
                                if v_to_isl.get(nb, -2) != isl_cur:
                                    continue
                                if protect_rigid and isl_cur in rigid_ids:
                                    continue
                                if _has_distant_bone(
                                    nb,
                                    check_opp=False,
                                    is_seed=(nb in stretch_edge_verts),
                                ):
                                    distant_patch.add(nb)
                                    bfs_q.append(nb)

                        if not distant_patch:
                            break

                        to_remove = {}
                        to_set = {}
                        wave_modified = 0

                        for v_idx in sorted(distant_patch):
                            dists, min_d, best_i = _get_dists(v_idx)

                            order = np.argsort(dists)
                            primary_side = _bone_side(bone_names_seg[best_i])
                            opp_side = (
                                "R"
                                if primary_side == "L"
                                else ("L" if primary_side == "R" else "")
                            )
                            if opp_side:
                                opp_dists = [
                                    float(dists[b_i])
                                    for b_i in order[:6]
                                    if _bone_side(bone_names_seg[int(b_i)]) == opp_side
                                ]
                                if opp_dists and opp_dists[0] <= 1.25 * min_d:
                                    opp_side = ""

                            radius_lim = max(min_d * 1.8, min_d + 0.02 * world_diag)
                            chosen = [
                                int(b_i)
                                for b_i in order
                                if float(dists[int(b_i)]) <= radius_lim
                                and (
                                    not opp_side
                                    or _bone_side(bone_names_seg[int(b_i)]) != opp_side
                                )
                            ][:max_influences]
                            if not chosen:
                                chosen = [best_i]

                            inv_weights = [
                                1.0 / ((float(dists[b_i]) + 1e-4) ** 4.0)
                                for b_i in chosen
                            ]
                            w_sum = sum(inv_weights)
                            new_map = {
                                name_to_vg_idx[bone_names_seg[b_i]]: (iw / w_sum)
                                for b_i, iw in zip(chosen, inv_weights)
                            }

                            cur_gids = set(vert_w[v_idx].keys()) | set(new_map.keys())
                            changed = any(
                                abs(vert_w[v_idx].get(gid, 0.0) - new_map.get(gid, 0.0)) > 1e-4
                                for gid in cur_gids
                            )
                            if not changed:
                                continue

                            for gid in cur_gids:
                                new_val = new_map.get(gid, 0.0)
                                if new_val < 1e-4:
                                    if gid in vert_w[v_idx]:
                                        to_remove.setdefault(gid, []).append(v_idx)
                                else:
                                    to_set.setdefault(gid, []).append((v_idx, new_val))

                            fixed_set.add(v_idx)
                            wave_modified += 1

                        if wave_modified == 0:
                            break

                        pass_b1_modified += wave_modified
                        vgroups = mesh_obj.vertex_groups
                        for gid, v_list in to_remove.items():
                            if v_list:
                                vgroups[gid].remove(v_list)
                        for gid, pairs in to_set.items():
                            vg = vgroups[gid]
                            for v_i, w in pairs:
                                vg.add([v_i], w, "REPLACE")

                        clamp_and_normalize_weights(
                            mesh_obj, armature_obj, max_influences=max_influences
                        )

                        edge_stretch_cur = _measure_edge_stretches()
                        current_flagged, max_stretch_after = _isolate_spike_vertices(
                            valid_edges, edge_stretch_cur, n_verts, spike_threshold
                        )
                        spike_indices_after = tuple(sorted(current_flagged))
                        spikes_after = len(spike_indices_after)
                        if spikes_after == 0:
                            break

                # Stage B2: Monotonic local stretch-zone relaxation (never re-snaps to 1.0)
                _ensure_bone_seg_cache()
                min_smooth_d = max(2e-4 * world_diag, 1e-6)
                twin_w = 1.0 / max(0.008 * world_diag, 1e-5)
                relax_seed_thresh = min(spike_threshold, 2.05)
                pass_b2_modified = 0
                pruned_extreme_once = False

                for _relax_round in range(12):
                    if spikes_after == 0 and (
                        not allow_sub_relax or max_stretch_after < 2.15
                    ):
                        break

                    stretch_seeds: set[int] = set(current_flagged)
                    stretched_pairs: set[tuple[int, int]] = set()
                    for e_idx in range(len(valid_edges)):
                        if float(edge_stretch_cur[e_idx]) >= relax_seed_thresh:
                            eu = int(valid_edges[e_idx, 0])
                            ev = int(valid_edges[e_idx, 1])
                            stretch_seeds.add(eu)
                            stretch_seeds.add(ev)
                            stretched_pairs.add((eu, ev) if eu < ev else (ev, eu))

                    relax_zone: set[int] = set()
                    for sv in stretch_seeds:
                        isl_sv = v_to_isl.get(sv, -1)
                        if not (protect_rigid and isl_sv in rigid_ids):
                            relax_zone.add(sv)
                    n_rings = 2 if _relax_round < 3 else (3 if _relax_round < 6 else 4)
                    for _ring in range(n_rings):
                        for v_idx in list(relax_zone):
                            isl_id = v_to_isl.get(v_idx, -1)
                            for u in adj[v_idx]:
                                if (
                                    v_to_isl.get(u, -2) == isl_id
                                    and not (protect_rigid and isl_id in rigid_ids)
                                ):
                                    relax_zone.add(u)

                    if not relax_zone:
                        break

                    vert_w = [{} for _ in range(n_verts)]
                    for v in mesh.vertices:
                        vw = vert_w[v.index]
                        for g in v.groups:
                            if g.group in deform_ids and g.weight > 1e-5:
                                vw[g.group] = float(g.weight)

                    smooth_w: dict[int, dict[int, float]] = {}
                    for v_idx in relax_zone:
                        smooth_w[v_idx] = dict(vert_w[v_idx])
                        isl_id = v_to_isl.get(v_idx, -1)
                        for u in adj[v_idx]:
                            if v_to_isl.get(u, -2) == isl_id and u not in smooth_w:
                                smooth_w[u] = dict(vert_w[u])

                    # If pure smoothing plateaued above 2.15x, prune extreme (>5x) stray bones once across the whole patch
                    if _relax_round >= 8 and not pruned_extreme_once and bone_names_seg:
                        pruned_extreme_once = True
                        patch_all = set(smooth_w.keys())
                        for pv in patch_all:
                            isl_pv = v_to_isl.get(pv, -1)
                            if (protect_rigid and isl_pv in rigid_ids) or not smooth_w[pv]:
                                continue
                            d_arr = _point_to_all_bones(verts_world_np[pv])
                            best_i = int(np.argmin(d_arr))
                            min_dv = float(d_arr[best_i])
                            stray_lim = max(5.0 * min_dv, min_dv + 0.10 * world_diag)
                            fam = bone_family[best_i]
                            kept = {
                                gid: gw
                                for gid, gw in smooth_w[pv].items()
                                if gid not in vg_idx_to_bone_idx
                                or vg_idx_to_bone_idx[gid] in fam
                                or float(d_arr[vg_idx_to_bone_idx[gid]]) <= stray_lim
                            }
                            if kept and len(kept) < len(smooth_w[pv]):
                                ksum = sum(kept.values())
                                if ksum > 1e-6:
                                    smooth_w[pv] = {g: w / ksum for g, w in kept.items()}

                    for _s_step in range(6):
                        next_sw: dict[int, dict[int, float]] = {}
                        for v_idx in relax_zone:
                            isl_id = v_to_isl.get(v_idx, -1)
                            nbs = [
                                u
                                for u in adj[v_idx]
                                if v_to_isl.get(u, -2) == isl_id
                            ]
                            if not nbs:
                                continue
                            nb_mean: dict[int, float] = {}
                            w_tot = 0.0
                            for u in nbs:
                                d_uv = adj[v_idx][u]
                                w_e = twin_w if d_uv <= twin_eps else (1.0 / max(d_uv, min_smooth_d))
                                pair_uv = (v_idx, u) if v_idx < u else (u, v_idx)
                                if pair_uv in stretched_pairs:
                                    w_e *= 8.0
                                w_tot += w_e
                                for gid, gw in smooth_w[u].items():
                                    nb_mean[gid] = nb_mean.get(gid, 0.0) + gw * w_e
                            if w_tot <= 0.0 or not nb_mean:
                                continue
                            inv_wt = 1.0 / w_tot
                            for gid in nb_mean:
                                nb_mean[gid] *= inv_wt
                            cur_map = smooth_w[v_idx]
                            next_map: dict[int, float] = {}
                            for gid in set(cur_map.keys()) | set(nb_mean.keys()):
                                val = 0.5 * cur_map.get(gid, 0.0) + 0.5 * nb_mean.get(gid, 0.0)
                                if val >= 1e-4:
                                    next_map[gid] = val
                            next_sw[v_idx] = next_map
                        smooth_w.update(next_sw)

                    to_remove = {}
                    to_set = {}
                    round_modified = 0
                    for v_idx in sorted(relax_zone):
                        new_map = smooth_w[v_idx]
                        old_map = vert_w[v_idx]
                        if not new_map:
                            continue
                        cur_gids = set(old_map.keys()) | set(new_map.keys())
                        if not any(abs(old_map.get(gid, 0.0) - new_map.get(gid, 0.0)) > 1e-4 for gid in cur_gids):
                            continue
                        for gid in cur_gids:
                            val = new_map.get(gid, 0.0)
                            if val < 1e-4:
                                if gid in old_map:
                                    to_remove.setdefault(gid, []).append(v_idx)
                            else:
                                to_set.setdefault(gid, []).append((v_idx, val))
                        fixed_set.add(v_idx)
                        round_modified += 1

                    if round_modified == 0:
                        break

                    pass_b2_modified += round_modified
                    vgroups = mesh_obj.vertex_groups
                    for gid, v_list in to_remove.items():
                        if v_list:
                            vgroups[gid].remove(v_list)
                    for gid, pairs in to_set.items():
                        vg = vgroups[gid]
                        for v_i, w in pairs:
                            vg.add([v_i], w, "REPLACE")

                    clamp_and_normalize_weights(
                        mesh_obj, armature_obj, max_influences=max_influences
                    )

                    edge_stretch_cur = _measure_edge_stretches()
                    current_flagged, max_stretch_after = _isolate_spike_vertices(
                        valid_edges, edge_stretch_cur, n_verts, spike_threshold
                    )
                    spike_indices_after = tuple(sorted(current_flagged))
                    spikes_after = len(spike_indices_after)

                if spikes_after == 0 and (
                    not allow_sub_relax or max_stretch_after < 2.15
                ):
                    break
                if pass_b1_modified == 0 and pass_b2_modified == 0:
                    break

        return PoseSpikeResult(
            tested_bones=len(tested_bones),
            poses_tested=len(poses),
            spikes_before=spikes_before,
            spike_indices_before=spike_indices_before,
            max_stretch_before=max_stretch_before,
            spikes_after=spikes_after,
            spike_indices_after=spike_indices_after,
            max_stretch_after=max_stretch_after,
            fixed_verts=len(fixed_set),
        )
    finally:
        for mod, vp in orig_mod_viewports:
            mod.show_viewport = vp
        for con, mute_val in saved_constraints:
            con.mute = mute_val
        for pb, r_mode, r_eul, r_quat, r_aa, loc, scl in saved_pose_bones:
            pb.rotation_mode = r_mode
            pb.rotation_euler = r_eul
            pb.rotation_quaternion = r_quat
            pb.rotation_axis_angle = r_aa
            pb.location = loc
            pb.scale = scl
        if saved_anim is not None and armature_obj.animation_data is not None:
            orig_action, orig_slot, has_slot, orig_nla = saved_anim
            armature_obj.animation_data.action = orig_action
            if has_slot:
                try:
                    armature_obj.animation_data.action_slot = orig_slot
                except Exception:
                    pass
            armature_obj.animation_data.use_nla = orig_nla
        armature_obj.data.pose_position = orig_pose_position
        context.view_layer.update()


def smooth_deform_weights(
    mesh_obj: bpy.types.Object,
    armature_obj: Optional[bpy.types.Object] = None,
    iterations: int = 2,
    factor: float = 0.5,
    max_influences: int = 4,
    boundary_only: bool = False,
    protect_rigid: bool = True,
    rigid_island_mode: str = "AUTO",
    seam_weld_eps: float = 1e-5,
) -> WeightSmoothResult:
    """Apply same-island Jacobi Laplacian smoothing to deform weights."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")

    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    deform_ids = _deform_group_indices(mesh_obj, armature_obj)
    if n_verts == 0 or not deform_ids:
        return WeightSmoothResult(0, 0, 0, 0)

    analysis = segment_mesh_islands(
        mesh_obj, armature_obj=armature_obj, seam_weld_eps=seam_weld_eps
    )
    classify_islands(
        analysis,
        mesh_diag=_world_bbox_diagonal(mesh_obj),
        rigid_island_mode=rigid_island_mode,
    )
    v_to_isl = analysis.vert_to_island
    rigid_ids = set(analysis.rigid_accessory_ids) if protect_rigid else set()
    rigid_skipped_verts = sum(
        1 for v_idx in range(n_verts) if v_to_isl.get(v_idx, -1) in rigid_ids
    )

    if iterations <= 0 or factor <= 0.0:
        _, _, max_after = inspect_weights(
            mesh_obj, armature_obj, max_influences=max_influences
        )
        return WeightSmoothResult(0, 0, rigid_skipped_verts, max_after)

    _, adj = build_mesh_seam_adjacency(
        mesh, mesh_obj.matrix_world, seam_weld_eps=seam_weld_eps
    )
    same_adj: list[list[int]] = [
        [u for u in adj[v_idx] if v_to_isl.get(u, -2) == v_to_isl.get(v_idx, -1)]
        for v_idx in range(n_verts)
    ]

    w_cur: list[dict[int, float]] = [{} for _ in range(n_verts)]
    for v in mesh.vertices:
        vw = w_cur[v.index]
        for g in v.groups:
            if g.group in deform_ids and g.weight > 1e-5:
                vw[g.group] = float(g.weight)

    soft_verts = [
        v_idx
        for v_idx in range(n_verts)
        if v_to_isl.get(v_idx, -1) not in rigid_ids and same_adj[v_idx]
    ]

    if boundary_only:
        dom_bone: list[Optional[int]] = [
            max(vw.items(), key=lambda item: item[1])[0] if vw else None
            for vw in w_cur
        ]
        target_verts: list[int] = []
        for v_idx in soft_verts:
            dv = dom_bone[v_idx]
            vw = w_cur[v_idx]
            is_boundary = False
            for u in same_adj[v_idx]:
                if dom_bone[u] != dv:
                    is_boundary = True
                    break
                uw = w_cur[u]
                l1 = sum(
                    abs(vw.get(g, 0.0) - uw.get(g, 0.0))
                    for g in (set(vw.keys()) | set(uw.keys()))
                )
                if l1 > 0.05:
                    is_boundary = True
                    break
            if is_boundary:
                target_verts.append(v_idx)
    else:
        target_verts = soft_verts

    if not target_verts:
        _, _, max_after = inspect_weights(
            mesh_obj, armature_obj, max_influences=max_influences
        )
        return WeightSmoothResult(0, 0, rigid_skipped_verts, max_after)

    initial_w = [dict(vw) for vw in w_cur]
    one_minus_f = 1.0 - factor
    smoothed_set: set[int] = set()

    for _it in range(iterations):
        w_next = list(w_cur)
        for v_idx in target_verts:
            nbs = same_adj[v_idx]
            inv_deg = 1.0 / len(nbs)
            nb_mean: dict[int, float] = {}
            for u in nbs:
                for gid, gw in w_cur[u].items():
                    nb_mean[gid] = nb_mean.get(gid, 0.0) + gw * inv_deg
            all_gids = set(w_cur[v_idx].keys()) | set(nb_mean.keys())
            blended: dict[int, float] = {}
            for gid in all_gids:
                val = one_minus_f * w_cur[v_idx].get(gid, 0.0) + factor * nb_mean.get(
                    gid, 0.0
                )
                if val >= 1e-4:
                    blended[gid] = val
            w_next[v_idx] = blended
            smoothed_set.add(v_idx)
        w_cur = w_next

    to_remove: dict[int, list[int]] = {}
    to_set: dict[int, list[tuple[int, float]]] = {}
    for v_idx in smoothed_set:
        old_vw = initial_w[v_idx]
        new_vw = w_cur[v_idx]
        for gid in set(old_vw.keys()) | set(new_vw.keys()):
            val = new_vw.get(gid, 0.0)
            if val < 1e-4:
                if gid in old_vw:
                    to_remove.setdefault(gid, []).append(v_idx)
            else:
                to_set.setdefault(gid, []).append((v_idx, val))

    vgroups = mesh_obj.vertex_groups
    for gid, v_list in to_remove.items():
        if v_list:
            vgroups[gid].remove(v_list)
    for gid, pairs in to_set.items():
        vg = vgroups[gid]
        for v_i, w in pairs:
            vg.add([v_i], w, "REPLACE")

    clamp_and_normalize_weights(
        mesh_obj, armature_obj, max_influences=max_influences
    )
    _, _, max_after = inspect_weights(
        mesh_obj, armature_obj, max_influences=max_influences
    )
    return WeightSmoothResult(
        smoothed_verts=len(smoothed_set),
        iterations_run=iterations,
        rigid_skipped_verts=rigid_skipped_verts,
        max_influences_after=max_after,
    )


def check_or_symmetrize_weights(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    mirror_mode: str = "CHECK",
    mirror_tolerance: float = 0.0,
    diff_threshold: float = 0.05,
    max_influences: int = 4,
) -> SymmetryResult:
    """Inspect or enforce L/R mirror weight symmetry in armature local space."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")
    if armature_obj is None or armature_obj.type != "ARMATURE":
        raise ValueError("armature_obj must be a valid ARMATURE object")
    if mirror_mode not in {"CHECK", "AVERAGE", "L_TO_R", "R_TO_L"}:
        raise ValueError(
            f"Unsupported mirror_mode '{mirror_mode}'; expected CHECK, AVERAGE, L_TO_R, or R_TO_L"
        )

    deform_names = [b.name for b in armature_obj.data.bones if b.use_deform]
    if not deform_names:
        raise ValueError(
            f"Armature '{armature_obj.name}' has no deform bones (use_deform=True)"
        )

    pairs = pair_symmetric_bones(deform_names)
    paired_bones = sum(1 for b, p in pairs.items() if p != b) // 2

    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return SymmetryResult(paired_bones, 0, 0, 0, 0.0, 0.0, 0)

    try:
        arm_inv = armature_obj.matrix_world.inverted_safe()
        mirror_mat = arm_inv @ mesh_obj.matrix_world
    except Exception:
        mirror_mat = Matrix.Identity(4)

    coords_m = [mirror_mat @ v.co for v in mesh.vertices]
    xs = [c.x for c in coords_m]
    ys = [c.y for c in coords_m]
    zs = [c.z for c in coords_m]
    diag = math.sqrt(
        (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2
    )
    tol = mirror_tolerance if mirror_tolerance > 0.0 else max(1e-5, diag * 0.005)

    kd = KDTree(n_verts)
    for i, co in enumerate(coords_m):
        kd.insert(co, i)
    kd.balance()

    match: list[Optional[int]] = [None] * n_verts
    matched_verts = 0
    unmatched_verts = 0
    for i, co in enumerate(coords_m):
        mir_co = Vector((-co.x, co.y, co.z))
        _nb_co, j, dist = kd.find(mir_co)
        if float(dist) <= tol:
            match[i] = int(j)
            matched_verts += 1
        else:
            unmatched_verts += 1

    deform_name_set = set(deform_names)
    vg_idx_to_name: dict[int, str] = {}
    for vg in mesh_obj.vertex_groups:
        if vg.name in deform_name_set:
            vg_idx_to_name[vg.index] = vg.name

    snap: list[dict[str, float]] = [{} for _ in range(n_verts)]
    for v in mesh.vertices:
        sw = snap[v.index]
        for g in v.groups:
            b_name = vg_idx_to_name.get(g.group)
            if b_name is not None and g.weight > 1e-5:
                sw[b_name] = float(g.weight)

    asymmetric_verts = 0
    max_weight_diff = 0.0
    sum_weight_diff = 0.0

    for v_idx in range(n_verts):
        u_idx = match[v_idx]
        if u_idx is None:
            continue
        sv = snap[v_idx]
        su = snap[u_idx]
        check_bones = set(sv.keys()) | {pairs[k] for k in su.keys()}
        v_diff = 0.0
        for b in check_bones:
            pb = pairs[b]
            d = abs(sv.get(b, 0.0) - su.get(pb, 0.0))
            if d > v_diff:
                v_diff = d
        if v_diff > diff_threshold:
            asymmetric_verts += 1
        if v_diff > max_weight_diff:
            max_weight_diff = v_diff
        sum_weight_diff += v_diff

    mean_weight_diff = (sum_weight_diff / matched_verts) if matched_verts > 0 else 0.0

    if mirror_mode == "CHECK":
        return SymmetryResult(
            paired_bones=paired_bones,
            matched_verts=matched_verts,
            unmatched_verts=unmatched_verts,
            asymmetric_verts=asymmetric_verts,
            max_weight_diff=max_weight_diff,
            mean_weight_diff=mean_weight_diff,
            modified_verts=0,
        )

    center_eps = 1e-5
    target_weights: dict[int, dict[str, float]] = {}

    for v_idx in range(n_verts):
        u_idx = match[v_idx]
        if u_idx is None:
            continue
        sv = snap[v_idx]
        su = snap[u_idx]
        x = coords_m[v_idx].x
        nw: dict[str, float] = {}

        if mirror_mode == "AVERAGE":
            all_b = set(sv.keys()) | {pairs[k] for k in su.keys()}
            for b in all_b:
                pb = pairs[b]
                val = 0.5 * (sv.get(b, 0.0) + su.get(pb, 0.0))
                if val >= 1e-4:
                    nw[b] = val
            if nw:
                target_weights[v_idx] = nw
        elif mirror_mode == "L_TO_R":
            if x < -center_eps and u_idx != v_idx:
                for k, w in su.items():
                    if w >= 1e-4:
                        nw[pairs[k]] = w
                if nw:
                    target_weights[v_idx] = nw
            elif u_idx == v_idx or abs(x) <= center_eps:
                for b, w in sv.items():
                    pb = pairs[b]
                    if pb == b:
                        if w >= 1e-4:
                            nw[b] = w
                    elif _bone_side(b) == "L":
                        if w >= 1e-4:
                            nw[b] = w
                            nw[pb] = w
                if nw:
                    target_weights[v_idx] = nw
        elif mirror_mode == "R_TO_L":
            if x > center_eps and u_idx != v_idx:
                for k, w in su.items():
                    if w >= 1e-4:
                        nw[pairs[k]] = w
                if nw:
                    target_weights[v_idx] = nw
            elif u_idx == v_idx or abs(x) <= center_eps:
                for b, w in sv.items():
                    pb = pairs[b]
                    if pb == b:
                        if w >= 1e-4:
                            nw[b] = w
                    elif _bone_side(b) == "R":
                        if w >= 1e-4:
                            nw[b] = w
                            nw[pb] = w
                if nw:
                    target_weights[v_idx] = nw

    to_remove: dict[str, list[int]] = {}
    to_set: dict[str, list[tuple[int, float]]] = {}
    modified_verts = 0

    for v_idx, nw in target_weights.items():
        sv = snap[v_idx]
        all_b = set(sv.keys()) | set(nw.keys())
        changed = any(abs(sv.get(b, 0.0) - nw.get(b, 0.0)) > 1e-5 for b in all_b)
        if not changed:
            continue
        modified_verts += 1
        for b in all_b:
            val = nw.get(b, 0.0)
            if val < 1e-4:
                if b in sv:
                    to_remove.setdefault(b, []).append(v_idx)
            else:
                to_set.setdefault(b, []).append((v_idx, val))

    if modified_verts > 0:
        for b_name, v_list in to_remove.items():
            vg = mesh_obj.vertex_groups.get(b_name)
            if vg is not None and v_list:
                vg.remove(v_list)
        for b_name, pairs_list in to_set.items():
            vg = mesh_obj.vertex_groups.get(b_name)
            if vg is None:
                vg = mesh_obj.vertex_groups.new(name=b_name)
            for v_i, w in pairs_list:
                vg.add([v_i], w, "REPLACE")

        clamp_and_normalize_weights(
            mesh_obj, armature_obj, max_influences=max_influences
        )

    return SymmetryResult(
        paired_bones=paired_bones,
        matched_verts=matched_verts,
        unmatched_verts=unmatched_verts,
        asymmetric_verts=asymmetric_verts,
        max_weight_diff=max_weight_diff,
        mean_weight_diff=mean_weight_diff,
        modified_verts=modified_verts,
    )


def toggle_weight_heatmap(
    context: Optional[bpy.types.Context],
    mesh_obj: bpy.types.Object,
    armature_obj: Optional[bpy.types.Object] = None,
    max_influences: int = 4,
    force_state: Optional[bool] = None,
) -> HeatmapResult:
    """Toggle non-destructive vertex color heatmap (Red=orphan, Yellow=>cap, Green=OK)."""
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("mesh_obj must be a valid MESH object")

    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    deform_ids = _deform_group_indices(mesh_obj, armature_obj)

    orphan_count = 0
    over_count = 0
    valid_count = 0

    is_present = HEATMAP_ATTR_NAME in mesh.color_attributes
    enable = (not is_present) if force_state is None else bool(force_state)

    color_buf = np.empty(n_verts * 4, dtype=np.float32) if enable and n_verts > 0 else None

    for v in mesh.vertices:
        count = sum(1 for g in v.groups if g.group in deform_ids and g.weight >= 1e-4)
        if count == 0:
            orphan_count += 1
            rgba = (1.0, 0.1, 0.1, 1.0)
        elif count > max_influences:
            over_count += 1
            rgba = (1.0, 0.85, 0.1, 1.0)
        else:
            valid_count += 1
            rgba = (0.15, 0.75, 0.3, 1.0)

        if color_buf is not None:
            base = v.index * 4
            color_buf[base : base + 4] = rgba

    if enable:
        if _HEATMAP_PREV_COLOR_PROP not in mesh:
            prev_color = mesh.color_attributes.active_color
            mesh[_HEATMAP_PREV_COLOR_PROP] = (
                prev_color.name if prev_color is not None else ""
            )
            mesh[_HEATMAP_PREV_RENDER_IDX_PROP] = int(
                mesh.color_attributes.render_color_index
            )

        attr = mesh.color_attributes.get(HEATMAP_ATTR_NAME)
        if attr is not None and (attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR"):
            mesh.color_attributes.remove(attr)
            attr = None
        if attr is None:
            attr = mesh.color_attributes.new(
                name=HEATMAP_ATTR_NAME,
                type="FLOAT_COLOR",
                domain="POINT",
            )

        if color_buf is not None:
            attr.data.foreach_set("color", color_buf)
        mesh.color_attributes.active_color = attr

        if context is not None and getattr(context, "screen", None) is not None:
            for area in context.screen.areas:
                if area.type == "VIEW_3D":
                    for space in area.spaces:
                        if space.type == "VIEW_3D" and space.shading.type == "SOLID":
                            color_items = {
                                item.identifier
                                for item in space.shading.bl_rna.properties[
                                    "color_type"
                                ].enum_items
                            }
                            target_type = (
                                "VERTEX"
                                if "VERTEX" in color_items
                                else ("ATTRIBUTE" if "ATTRIBUTE" in color_items else None)
                            )
                            if target_type is not None:
                                if _HEATMAP_PREV_SHADING_PROP not in mesh:
                                    mesh[_HEATMAP_PREV_SHADING_PROP] = str(
                                        space.shading.color_type
                                    )
                                space.shading.color_type = target_type

        mesh.update()
        return HeatmapResult(
            active=True,
            orphan_verts=orphan_count,
            over_limit_verts=over_count,
            valid_verts=valid_count,
            attribute_name=HEATMAP_ATTR_NAME,
        )

    attr = mesh.color_attributes.get(HEATMAP_ATTR_NAME)
    if attr is not None:
        mesh.color_attributes.remove(attr)

    if _HEATMAP_PREV_COLOR_PROP in mesh:
        prev_name = str(mesh[_HEATMAP_PREV_COLOR_PROP])
        if prev_name:
            prev_attr = mesh.color_attributes.get(prev_name)
            if prev_attr is not None:
                mesh.color_attributes.active_color = prev_attr
        del mesh[_HEATMAP_PREV_COLOR_PROP]

    if _HEATMAP_PREV_RENDER_IDX_PROP in mesh:
        prev_idx = int(mesh[_HEATMAP_PREV_RENDER_IDX_PROP])
        if 0 <= prev_idx < len(mesh.color_attributes):
            mesh.color_attributes.render_color_index = prev_idx
        del mesh[_HEATMAP_PREV_RENDER_IDX_PROP]

    if _HEATMAP_PREV_SHADING_PROP in mesh:
        prev_shading = str(mesh[_HEATMAP_PREV_SHADING_PROP])
        if context is not None and getattr(context, "screen", None) is not None:
            for area in context.screen.areas:
                if area.type == "VIEW_3D":
                    for space in area.spaces:
                        if space.type == "VIEW_3D" and space.shading.type == "SOLID":
                            try:
                                space.shading.color_type = prev_shading
                            except Exception:
                                pass
        del mesh[_HEATMAP_PREV_SHADING_PROP]

    mesh.update()
    return HeatmapResult(
        active=False,
        orphan_verts=orphan_count,
        over_limit_verts=over_count,
        valid_verts=valid_count,
        attribute_name=HEATMAP_ATTR_NAME,
    )
