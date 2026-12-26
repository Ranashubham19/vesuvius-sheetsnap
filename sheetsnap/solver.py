"""Loopy 2D MRF solver with exact O(HWLK) banded min-convolution & biharmonic IRLS."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .ct_profile import SheetProfileConfig, compute_normals, compute_sheet_response, extract_ct_profiles
from .intersections import veto_crossings
from .omezarr import OmeZarrVolume
from .tifxyz_io import TifxyzMesh


@dataclass
class SnapConfig:
    """Parameters controlling global MRF sheet locking, soft winding barriers, and sub-voxel IRLS."""

    profile: SheetProfileConfig = None  # initialized in __post_init__
    # Unary anchor prior preventing drift when signal is ambiguous
    anchor_weight: float = 0.025
    # Pairwise smoothness weight in discrete 2D MRF (per grid step, scaled by offset units)
    mrf_smooth_weight: float = 0.35
    # Maximum allowed step jump in voxels between 4-adjacent grid cells before hard/steep penalty
    mrf_max_step_vx: float = 3.0
    mrf_jump_penalty: float = 4.0
    mrf_iterations: int = 8
    # Multi-winding soft winding constraint (when neighbor meshes are provided)
    min_winding_separation_vx: float = 5.0
    winding_barrier_weight: float = 8.0
    # Sub-voxel sparse thin-plate (biharmonic + membrane) IRLS refinement
    membrane_weight: float = 0.8
    biharmonic_weight: float = 1.5
    irls_iterations: int = 3
    huber_delta_vx: float = 1.0
    # Optional displacement clamp in voxels
    max_displacement_vx: Optional[float] = None
    # Automatically normalize voxel-unit penalties to physical micrometers (reference = 8.0 um)
    resolution_invariant: bool = True
    # Blend weight for optional neural surface-prediction volume (e.g. surface_m7 / surface_recto Zarr)
    surface_pred_weight: float = 0.55

    def __post_init__(self) -> None:
        if self.profile is None:
            self.profile = SheetProfileConfig()


@dataclass
class SnapResult:
    """Output bundle from snap_surface_global()."""

    mesh: TifxyzMesh
    offsets_vx: np.ndarray          # (H, W) final smooth sub-voxel normal displacement
    discrete_offsets_vx: np.ndarray # (H, W) discrete MRF sheet lock displacement
    confidence: np.ndarray          # (H, W) CT sheet SNR confidence
    normals: np.ndarray             # (H, W, 3) unit surface normals used
    runtime_sec: float
    stats: Dict[str, float]


def _min_conv_quad_1d_batch(cost: np.ndarray, lam: float, max_step_idx: int, jump_penalty: float) -> np.ndarray:
    """Exact 1D min-convolution along the last axis for batch of arrays (N, L):

        out[n, j] = min_i ( cost[n, i] + psi(i - j) )

    where psi(d) = lam * d^2 for |d| <= max_step_idx, and a flat emergency-recovery tail
    psi(d) = lam * (max_step_idx + 1)^2 + jump_penalty for |d| > max_step_idx.

    Vectorized across N using shifted banded evaluation for |d| <= max_step_idx (O(N * L * K))
    plus a global-min jump tail in O(N * L). For typical K = max_step_idx <= 10 and L <= 41,
    this executes in milliseconds in pure NumPy.
    """
    n, L = cost.shape
    out = np.full((n, L), np.inf, dtype=np.float32)

    # Exact local band |i - j| <= max_step_idx (no jump penalty)
    k_max = min(int(max_step_idx), L - 1)
    for d in range(-k_max, k_max + 1):
        pen = np.float32(lam * (d * d))
        if d == 0:
            np.minimum(out, cost + pen, out=out)
        elif d > 0:
            # j = i - d -> i = j + d
            np.minimum(out[:, :-d], cost[:, d:] + pen, out=out[:, :-d])
        else:
            s = -d
            np.minimum(out[:, s:], cost[:, :-s] + pen, out=out[:, s:])

    # Tail |i - j| > max_step_idx (rare emergency recovery with steep jump penalty)
    if k_max < L - 1 and np.isfinite(jump_penalty):
        global_min = np.min(cost, axis=-1, keepdims=True)
        tail_bound = global_min + np.float32(lam * ((k_max + 1) ** 2) + jump_penalty)
        np.minimum(out, tail_bound, out=out)

    return out


def solve_mrf_2d_minsum(
    unary: np.ndarray,
    valid: np.ndarray,
    step_vx: float,
    smooth_weight: float,
    max_step_vx: float,
    jump_penalty: float,
    iterations: int = 8,
    damping: float = 0.5,
) -> np.ndarray:
    """Estimate grid labels by a finite number of damped loopy min-sum iterations.

    Args:
        unary: (H, W, L) float32 unary energy (lower is better).
        valid: (H, W) bool mask of active grid nodes.
        step_vx: spacing in voxels between adjacent discrete offset labels.
    Returns:
        best_idx: (H, W) int32 estimated discrete offset index per node.
    """
    h, w, L = unary.shape
    lam = float(smooth_weight) * (step_vx ** 2)
    max_step_idx = max(1, int(round(max_step_vx / max(step_vx, 1e-6))))

    # Directional messages: msg_R[r, c] = message from (r, c) -> (r, c+1), etc.
    msg_r = np.zeros((h, w, L), dtype=np.float32)
    msg_l = np.zeros((h, w, L), dtype=np.float32)
    msg_d = np.zeros((h, w, L), dtype=np.float32)
    msg_u = np.zeros((h, w, L), dtype=np.float32)

    valid_h_edge = valid[:, :-1] & valid[:, 1:]  # (H, W-1)
    valid_v_edge = valid[:-1, :] & valid[1:, :]  # (H-1, W)

    # Zero-out unary on invalid nodes so they never inject NaNs
    u_clean = np.where(valid[..., None], unary, 0.0).astype(np.float32)

    for _ in range(max(1, iterations)):
        # 1. Rightward pass: (r, c) -> (r, c+1)
        # Directional message indexing:
        #   msg_r[r, c] = incoming message at (r, c) from (r, c-1)
        #   msg_l[r, c] = incoming message at (r, c) from (r, c+1)
        #   msg_d[r, c] = incoming message at (r, c) from (r-1, c)
        #   msg_u[r, c] = incoming message at (r, c) from (r+1, c)
        if w > 1:
            belief_exc_right = u_clean[:, :-1] + msg_r[:, :-1] + msg_d[:, :-1] + msg_u[:, :-1]
            flat = belief_exc_right.reshape(-1, L)
            new_m = _min_conv_quad_1d_batch(flat, lam, max_step_idx, jump_penalty).reshape(h, w - 1, L)
            new_m -= np.min(new_m, axis=-1, keepdims=True)
            new_m = np.where(valid_h_edge[..., None], new_m, 0.0)
            msg_r[:, 1:] = damping * msg_r[:, 1:] + (1.0 - damping) * new_m

            # 2. Leftward pass: (r, c+1) -> (r, c)
            belief_exc_left = u_clean[:, 1:] + msg_l[:, 1:] + msg_d[:, 1:] + msg_u[:, 1:]
            flat = belief_exc_left.reshape(-1, L)
            new_m = _min_conv_quad_1d_batch(flat, lam, max_step_idx, jump_penalty).reshape(h, w - 1, L)
            new_m -= np.min(new_m, axis=-1, keepdims=True)
            new_m = np.where(valid_h_edge[..., None], new_m, 0.0)
            msg_l[:, :-1] = damping * msg_l[:, :-1] + (1.0 - damping) * new_m

        # 3. Downward pass: (r, c) -> (r+1, c)
        if h > 1:
            belief_exc_down = u_clean[:-1, :] + msg_r[:-1, :] + msg_l[:-1, :] + msg_d[:-1, :]
            flat = belief_exc_down.reshape(-1, L)
            new_m = _min_conv_quad_1d_batch(flat, lam, max_step_idx, jump_penalty).reshape(h - 1, w, L)
            new_m -= np.min(new_m, axis=-1, keepdims=True)
            new_m = np.where(valid_v_edge[..., None], new_m, 0.0)
            msg_d[1:, :] = damping * msg_d[1:, :] + (1.0 - damping) * new_m

            # 4. Upward pass: (r+1, c) -> (r, c)
            belief_exc_up = u_clean[1:, :] + msg_r[1:, :] + msg_l[1:, :] + msg_u[1:, :]
            flat = belief_exc_up.reshape(-1, L)
            new_m = _min_conv_quad_1d_batch(flat, lam, max_step_idx, jump_penalty).reshape(h - 1, w, L)
            new_m -= np.min(new_m, axis=-1, keepdims=True)
            new_m = np.where(valid_v_edge[..., None], new_m, 0.0)
            msg_u[:-1, :] = damping * msg_u[:-1, :] + (1.0 - damping) * new_m

    total_belief = u_clean + msg_r + msg_l + msg_d + msg_u
    return np.argmin(total_belief, axis=-1).astype(np.int32)


def _subvoxel_quadratic_refine(
    response: np.ndarray,
    best_idx: np.ndarray,
    offsets: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Parabolic sub-voxel peak refinement around each discrete MRF offset lock."""
    h, w, L = response.shape
    step = float(offsets[1] - offsets[0]) if L > 1 else 0.5
    out = offsets[best_idx].astype(np.float64)

    interior = valid & (best_idx > 0) & (best_idx < L - 1)
    if not np.any(interior):
        return out

    rr, cc = np.where(interior)
    kk = best_idx[rr, cc]
    y_m = response[rr, cc, kk - 1].astype(np.float64)
    y_0 = response[rr, cc, kk].astype(np.float64)
    y_p = response[rr, cc, kk + 1].astype(np.float64)

    # Only refine when k is a genuine local maximum (concave: y_m - 2*y_0 + y_p < 0)
    denom = y_m - 2.0 * y_0 + y_p
    concave = denom < -1e-6
    delta_idx = np.where(concave, 0.5 * (y_m - y_p) / np.where(concave, denom, -1.0), 0.0)
    delta_idx = np.clip(delta_idx, -0.5, 0.5)
    out[rr, cc] += delta_idx * step
    return out


def _build_grid_regularization_matrices(valid: np.ndarray) -> Tuple[sparse.csc_matrix, sparse.csc_matrix, np.ndarray]:
    """Build sparse 1st-order (membrane) and 2nd-order (biharmonic/thin-plate) matrices on valid grid nodes."""
    h, w = valid.shape
    idx_map = np.full((h, w), -1, dtype=np.int32)
    valid_rc = np.argwhere(valid)
    n_valid = len(valid_rc)
    idx_map[valid] = np.arange(n_valid, dtype=np.int32)

    # First-order finite differences (membrane energy ||grad delta||^2)
    rows_g: List[np.ndarray] = []
    cols_g: List[np.ndarray] = []
    vals_g: List[np.ndarray] = []
    eq = 0

    for (r0, c0, r1, c1) in [
        (slice(None), slice(None, -1), slice(None), slice(1, None)),
        (slice(None, -1), slice(None), slice(1, None), slice(None)),
    ]:
        ok = valid[r0, c0] & valid[r1, c1]
        if np.any(ok):
            a = idx_map[r0, c0][ok]
            b = idx_map[r1, c1][ok]
            m = len(a)
            e = np.arange(eq, eq + m, dtype=np.int32)
            rows_g.extend([e, e])
            cols_g.extend([a, b])
            vals_g.extend([np.full(m, -1.0), np.full(m, 1.0)])
            eq += m

    if eq > 0:
        G = sparse.coo_matrix(
            (np.concatenate(vals_g), (np.concatenate(rows_g), np.concatenate(cols_g))),
            shape=(eq, n_valid),
        ).tocsc()
        L1 = (G.T @ G).tocsc()
    else:
        L1 = sparse.csc_matrix((n_valid, n_valid), dtype=np.float64)

    # Second-order curvature stencils (thin-plate biharmonic energy: d_uu^2 + d_vv^2 + 2*d_uv^2)
    rows_b: List[np.ndarray] = []
    cols_b: List[np.ndarray] = []
    vals_b: List[np.ndarray] = []
    beq = 0

    # d_uu: (r, c-1) - 2*(r, c) + (r, c+1)
    if w >= 3:
        ok = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
        if np.any(ok):
            a = idx_map[:, :-2][ok]
            b = idx_map[:, 1:-1][ok]
            c = idx_map[:, 2:][ok]
            m = len(a)
            e = np.arange(beq, beq + m, dtype=np.int32)
            rows_b.extend([e, e, e])
            cols_b.extend([a, b, c])
            vals_b.extend([np.ones(m), np.full(m, -2.0), np.ones(m)])
            beq += m

    # d_vv: (r-1, c) - 2*(r, c) + (r+1, c)
    if h >= 3:
        ok = valid[:-2, :] & valid[1:-1, :] & valid[2:, :]
        if np.any(ok):
            a = idx_map[:-2, :][ok]
            b = idx_map[1:-1, :][ok]
            c = idx_map[2:, :][ok]
            m = len(a)
            e = np.arange(beq, beq + m, dtype=np.int32)
            rows_b.extend([e, e, e])
            cols_b.extend([a, b, c])
            vals_b.extend([np.ones(m), np.full(m, -2.0), np.ones(m)])
            beq += m

    # Mixed twist term sqrt(2) * [(r,c) - (r,c+1) - (r+1,c) + (r+1,c+1)]
    if h >= 2 and w >= 2:
        ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
        if np.any(ok):
            p00 = idx_map[:-1, :-1][ok]
            p01 = idx_map[:-1, 1:][ok]
            p10 = idx_map[1:, :-1][ok]
            p11 = idx_map[1:, 1:][ok]
            m = len(p00)
            e = np.arange(beq, beq + m, dtype=np.int32)
            s = np.sqrt(2.0)
            rows_b.extend([e, e, e, e])
            cols_b.extend([p00, p01, p10, p11])
            vals_b.extend([np.full(m, s), np.full(m, -s), np.full(m, -s), np.full(m, s)])
            beq += m

    if beq > 0:
        B = sparse.coo_matrix(
            (np.concatenate(vals_b), (np.concatenate(rows_b), np.concatenate(cols_b))),
            shape=(beq, n_valid),
        ).tocsc()
        L2 = (B.T @ B).tocsc()
    else:
        L2 = sparse.csc_matrix((n_valid, n_valid), dtype=np.float64)

    return L1, L2, idx_map


def smooth_displacement_irls(
    target_offsets: np.ndarray,
    confidence: np.ndarray,
    valid: np.ndarray,
    membrane_weight: float = 0.8,
    biharmonic_weight: float = 1.5,
    iterations: int = 3,
    huber_delta: float = 1.0,
    fixed_mask: Optional[np.ndarray] = None,
    fixed_values: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve robust thin-plate (biharmonic + membrane) IRLS for smooth sub-voxel displacements."""
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return np.zeros_like(target_offsets, dtype=np.float64)

    L1, L2, _ = _build_grid_regularization_matrices(valid)
    reg = membrane_weight * L1 + biharmonic_weight * L2

    t = target_offsets[valid].astype(np.float64)
    base_w = np.clip(confidence[valid].astype(np.float64), 0.02, 1.0)

    is_fixed = np.zeros(n_valid, dtype=bool)
    if fixed_mask is not None:
        is_fixed = fixed_mask[valid].astype(bool)
        t[is_fixed] = 0 if fixed_values is None else fixed_values[valid][is_fixed]

    x = t.copy()
    for _ in range(max(1, iterations)):
        resid = np.abs(x - t)
        huber_w = np.where(resid <= huber_delta, 1.0, huber_delta / np.maximum(resid, 1e-8))
        huber_w = np.where(is_fixed, 1.0, huber_w)
        w_eff = base_w * huber_w

        A = sparse.diags(w_eff + 1e-9, format="csc") + reg
        rhs = w_eff * t
        free = ~is_fixed
        if free.any():
            rhs_free = rhs[free] - A[free][:, is_fixed] @ t[is_fixed]
            x[free] = spsolve(A[free][:, free], rhs_free)

    out = np.zeros_like(target_offsets, dtype=np.float64)
    out[valid] = x
    return out


def compute_neighbor_winding_barrier(
    mesh: TifxyzMesh,
    normals: np.ndarray,
    normal_valid: np.ndarray,
    offsets: np.ndarray,
    neighbor_meshes: Sequence[TifxyzMesh],
    min_separation_vx: float = 5.0,
    barrier_weight: float = 8.0,
) -> np.ndarray:
    """Compute soft winding barrier penalty keeping snapped vertices away from adjacent windings."""
    h, w = mesh.shape
    L = len(offsets)
    barrier = np.zeros((h, w, L), dtype=np.float32)
    if not neighbor_meshes or not np.any(normal_valid):
        return barrier

    # Gather neighbor winding points restricted to an expanded bounding box of the target mesh
    bbox = mesh.compute_bbox()
    margin = float(np.max(np.abs(offsets))) + min_separation_vx + 20.0
    lo = np.array(bbox[0], dtype=np.float64) - margin
    hi = np.array(bbox[1], dtype=np.float64) + margin

    nbr_pts_list = []
    for nm in neighbor_meshes:
        if not np.any(nm.valid):
            continue
        p = nm.xyz[nm.valid].astype(np.float64)
        in_box = np.all((p >= lo) & (p <= hi), axis=-1)
        if np.any(in_box):
            nbr_pts_list.append(p[in_box])
    if not nbr_pts_list:
        return barrier

    tree = cKDTree(np.concatenate(nbr_pts_list, axis=0))
    pts = mesh.xyz[normal_valid].astype(np.float64)
    nv = normals[normal_valid]
    cand = pts[:, None, :] + offsets[None, :, None] * nv[:, None, :]  # (N, L, 3)

    dists, _ = tree.query(cand.reshape(-1, 3), k=1, workers=1)
    dists = dists.reshape(pts.shape[0], L)
    violation = np.maximum(0.0, min_separation_vx - dists) / max(min_separation_vx, 1e-6)
    barrier[normal_valid] = (barrier_weight * (violation ** 2)).astype(np.float32)
    return barrier


def snap_surface_global(
    mesh: TifxyzMesh,
    volume: OmeZarrVolume,
    config: Optional[SnapConfig] = None,
    neighbor_meshes: Optional[Sequence[TifxyzMesh]] = None,
    fixed_mask: Optional[np.ndarray] = None,
    fixed_offsets: Optional[np.ndarray] = None,
    surface_pred_volume: Optional[OmeZarrVolume] = None,
) -> SnapResult:
    """Estimate normal displacements from CT profiles with a grid MRF and robust smoothing.

    Args:
        mesh: Input TifxyzMesh (read via read_tifxyz / fetch_s3_tifxyz).
        volume: Streaming OmeZarrVolume aligned with mesh coordinates.
        config: SnapConfig hyperparameters.
        neighbor_meshes: Optional adjacent winding meshes (e.g. wNNN-1, wNNN+1) to discourage close approaches.
        fixed_mask: Optional bool (H, W) mask of vertices whose displacement should stay anchored (used by inpainting).
        fixed_offsets: Optional float (H, W) displacements for fixed_mask vertices (defaults to 0).
        surface_pred_volume: Optional neural surface-prediction OME-Zarr (e.g., surface_m7_nnunet or
            surface_recto_3dunet) fused into the unary sheet-ridge score alongside raw CT.
    """
    t0 = time.perf_counter()
    cfg = config or SnapConfig()
    pcfg = cfg.profile

    if getattr(volume, "level", 0) != 0 or getattr(surface_pred_volume, "level", 0) != 0:
        raise ValueError("Snapping requires level-0 volumes in the mesh coordinate frame")
    if surface_pred_volume is not None and surface_pred_volume.shape != volume.shape:
        raise ValueError("Prediction and CT shapes must match")
    normals, n_valid = compute_normals(mesh, smooth_sigma=pcfg.normal_smooth_sigma)
    offsets, profiles = extract_ct_profiles(
        mesh,
        volume,
        normals,
        n_valid,
        search_radius_vx=pcfg.search_radius_vx,
        step_vx=pcfg.step_vx,
    )
    response, valley_pen, confidence = compute_sheet_response(
        profiles,
        offsets,
        n_valid,
        voxel_size_um=volume.voxel_size_um,
        config=pcfg,
    )

    used_neural_pred = False
    if surface_pred_volume is not None and cfg.surface_pred_weight > 0.0:
        from scipy.ndimage import gaussian_filter1d

        _, pred_profiles = extract_ct_profiles(
            mesh,
            surface_pred_volume,
            normals,
            n_valid,
            search_radius_vx=pcfg.search_radius_vx,
            step_vx=pcfg.step_vx,
        )
        # Normalize neural probability volume (typically uint8 0..255 or float 0..1) to [0, 1]
        p_max = float(np.max(pred_profiles[n_valid])) if np.any(n_valid) else 0.0
        if p_max > 1e-4:
            dtype = getattr(surface_pred_volume, "dtype", None)
            if dtype is not None and dtype.kind in "ui":
                divisor = float(np.iinfo(dtype).max)
            else:
                divisor = 255.0 if p_max > 1.5 else 1.0
            p_norm = pred_profiles.astype(np.float32) / divisor
            p_sm = gaussian_filter1d(p_norm, sigma=1.0, axis=-1, mode="nearest")
            # Zero-centered standardized neural response matched to CT ridge amplitude
            p_centered = (p_sm - np.mean(p_sm, axis=-1, keepdims=True)) * 3.0
            w_nn = float(np.clip(cfg.surface_pred_weight, 0.0, 1.0))
            response = (1.0 - w_nn) * response + w_nn * p_centered
            # Boost confidence in compressed/foggy CT regions where neural surface prediction is strong
            nn_peak = np.max(p_sm, axis=-1)
            confidence = np.where(n_valid, np.clip(np.maximum(confidence, 0.85 * nn_peak), 0.05, 1.0), 0.0).astype(
                np.float32
            )
            used_neural_pred = True

    # Physical-resolution normalization so identical physical (um) drifts carry identical energy
    # across 1.1 um, 2.4 um, 7.91 um, and 9.36 um synchrotron scans (reference: 8.0 um).
    # Keep min_winding_separation_vx in explicit user-specified voxel units.
    res_scale = float(np.clip(8.0 / max(volume.voxel_size_um, 1.0), 0.5, 4.0)) if cfg.resolution_invariant else 1.0
    eff_anchor_weight = cfg.anchor_weight / (res_scale ** 2)
    eff_mrf_smooth_weight = cfg.mrf_smooth_weight / (res_scale ** 2)
    eff_mrf_max_step_vx = cfg.mrf_max_step_vx * res_scale
    eff_min_winding_sep_vx = cfg.min_winding_separation_vx
    eff_huber_delta_vx = cfg.huber_delta_vx * res_scale

    # Assemble unary energy (lower = preferred):
    #   E_u(d) = -confidence * response(d) + valley_weight * valley(d) + anchor_weight * d^2 + winding_barrier(d)
    anchor_term = (eff_anchor_weight * (offsets ** 2)).astype(np.float32)[None, None, :]
    unary = -(confidence[..., None] * response) + pcfg.valley_barrier_weight * valley_pen + anchor_term

    if neighbor_meshes:
        unary += compute_neighbor_winding_barrier(
            mesh,
            normals,
            n_valid,
            offsets,
            neighbor_meshes,
            min_separation_vx=eff_min_winding_sep_vx,
            barrier_weight=cfg.winding_barrier_weight,
        )

    if fixed_mask is not None and np.any(fixed_mask & n_valid):
        fm = fixed_mask & n_valid
        fvals = np.zeros(mesh.shape, dtype=np.float64) if fixed_offsets is None else fixed_offsets
        dist2 = (offsets[None, None, :] - fvals[..., None]) ** 2
        unary = np.where(fm[..., None], 100.0 * dist2.astype(np.float32), unary)

    best_idx = solve_mrf_2d_minsum(
        unary=unary,
        valid=n_valid,
        step_vx=float(offsets[1] - offsets[0]),
        smooth_weight=eff_mrf_smooth_weight,
        max_step_vx=eff_mrf_max_step_vx,
        jump_penalty=cfg.mrf_jump_penalty,
        iterations=cfg.mrf_iterations,
    )
    discrete_offsets = np.where(n_valid, offsets[best_idx], 0.0)
    subvoxel_target = _subvoxel_quadratic_refine(response, best_idx, offsets, n_valid)

    smooth_offsets = smooth_displacement_irls(
        target_offsets=subvoxel_target,
        confidence=confidence,
        valid=n_valid,
        membrane_weight=cfg.membrane_weight,
        biharmonic_weight=cfg.biharmonic_weight,
        iterations=cfg.irls_iterations,
        huber_delta=eff_huber_delta_vx,
        fixed_mask=fixed_mask,
        fixed_values=fixed_offsets,
    )

    max_disp = cfg.max_displacement_vx if cfg.max_displacement_vx is not None else pcfg.search_radius_vx
    smooth_offsets = np.clip(smooth_offsets, -max_disp, max_disp)
    smooth_offsets = np.where(n_valid, smooth_offsets, 0.0)

    out_mesh = mesh.copy()
    disp_xyz = smooth_offsets[..., None] * normals
    sz, sy, sx = volume.shape
    for k, (axis, size) in enumerate(zip("xyz", (sx, sy, sz))):
        src = getattr(mesh, axis)
        if np.any(mesh.valid & ((src < 0) | (src > size - 1))):
            raise ValueError("Mesh lies outside the volume. Check coordinate frame and pyramid level.")
        coords = np.clip(src + disp_xyz[..., k], 0., size - 1.)
        setattr(out_mesh, axis, np.where(mesh.valid, coords, -1.).astype(np.float32))
    blocked = veto_crossings(mesh, out_mesh, neighbor_meshes)
    smooth_offsets[blocked] = 0
    out_mesh.name = f"{mesh.name}_sheetsnap"
    out_mesh.update_metadata()

    dt = time.perf_counter() - t0
    abs_d = np.abs(smooth_offsets[n_valid]) if np.any(n_valid) else np.array([0.0])
    stats = {
        "vetoed_moves": int(blocked.sum()),
        "n_valid_vertices": int(np.sum(n_valid)),
        "mean_abs_disp_vx": float(np.mean(abs_d)),
        "median_abs_disp_vx": float(np.median(abs_d)),
        "p95_abs_disp_vx": float(np.percentile(abs_d, 95)),
        "max_abs_disp_vx": float(np.max(abs_d)),
        "mean_confidence": float(np.mean(confidence[n_valid])) if np.any(n_valid) else 0.0,
        "used_neural_pred": bool(used_neural_pred),
        "chunks_fetched": int(volume.chunks_fetched),
        "runtime_sec": float(dt),
    }

    return SnapResult(
        mesh=out_mesh,
        offsets_vx=smooth_offsets,
        discrete_offsets_vx=discrete_offsets,
        confidence=confidence,
        normals=normals,
        runtime_sec=dt,
        stats=stats,
    )
