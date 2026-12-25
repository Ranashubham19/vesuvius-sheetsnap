"""Fair, steelmanned, honestly labeled reference baselines for side-by-side comparison against SheetSnap.

All baselines here are pure Python implementations (not compiled VC3D C++ binaries):
  1. `local_peak_snap`: Unregularized per-vertex CT intensity argmax along normals.
  2. `local_peak_snap_smoothed`: Steelman local baseline using a tighter search window plus
     normalized-convolution spatial Gaussian smoothing of displacements.
  3. `geometric_harmonic_inpaint`: 1st-order Laplacian PDE fill (same PDE as `harmonicFill`
     used to initialize VC3D `InpaintSurface.cpp`, zero CT/neural input).
  4. `geometric_dist_straight_inpaint`: Faithful Python `scipy.optimize.least_squares` port of
     the purely geometric `DistLoss + StraightLoss` nonlinear least-squares objective from VC3D
     `volume-cartographer/core/src/InpaintSurface.cpp` (seeded with `harmonicFill`, zero CT input).
  5. `geometric_biharmonic_inpaint`: Pure geometric C1 thin-plate biharmonic fill (zero CT input).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, gaussian_filter1d
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .ct_profile import compute_normals, extract_ct_profiles
from .omezarr import OmeZarrVolume
from .repair import RepairResult, biharmonic_3d_bridge, find_fillable_holes
from .solver import SnapResult
from .tifxyz_io import TifxyzMesh


def local_peak_snap(
    mesh: TifxyzMesh,
    volume: OmeZarrVolume,
    search_radius_vx: float = 8.0,
    step_vx: float = 0.5,
    smooth_profile_sigma: float = 1.0,
) -> SnapResult:
    """Baseline 1: Independent per-vertex local CT intensity peak snapping (no global MRF or valley barrier)."""
    t0 = time.perf_counter()
    normals, n_valid = compute_normals(mesh, smooth_sigma=1.0)
    offsets, profiles = extract_ct_profiles(
        mesh, volume, normals, n_valid, search_radius_vx=search_radius_vx, step_vx=step_vx
    )
    sm = gaussian_filter1d(profiles.astype(np.float32), sigma=smooth_profile_sigma, axis=-1, mode="nearest")
    best_idx = np.argmax(sm, axis=-1)
    disp = np.where(n_valid, offsets[best_idx], 0.0)

    out = mesh.copy()
    dxyz = disp[..., None] * normals
    out.x = np.where(mesh.valid, mesh.x + dxyz[..., 0], -1.0).astype(np.float32)
    out.y = np.where(mesh.valid, mesh.y + dxyz[..., 1], -1.0).astype(np.float32)
    out.z = np.where(mesh.valid, mesh.z + dxyz[..., 2], -1.0).astype(np.float32)
    out.name = f"{mesh.name}_local_peak"
    out.update_metadata()

    dt = time.perf_counter() - t0
    abs_d = np.abs(disp[n_valid]) if np.any(n_valid) else np.array([0.0])
    stats: Dict[str, float] = {
        "n_valid_vertices": int(np.sum(n_valid)),
        "mean_abs_disp_vx": float(np.mean(abs_d)),
        "p95_abs_disp_vx": float(np.percentile(abs_d, 95)),
        "max_abs_disp_vx": float(np.max(abs_d)),
        "runtime_sec": float(dt),
    }
    return SnapResult(
        mesh=out,
        offsets_vx=disp,
        discrete_offsets_vx=disp,
        confidence=np.ones(mesh.shape, dtype=np.float32),
        normals=normals,
        runtime_sec=dt,
        stats=stats,
    )


def local_peak_snap_smoothed(
    mesh: TifxyzMesh,
    volume: OmeZarrVolume,
    search_radius_vx: float = 5.0,
    step_vx: float = 0.5,
    smooth_profile_sigma: float = 1.0,
    spatial_smooth_sigma: float = 1.2,
) -> SnapResult:
    """Baseline 2 (Steelman): Conservative-radius local CT peak snap + spatial Gaussian smoothing of offsets."""
    t0 = time.perf_counter()
    normals, n_valid = compute_normals(mesh, smooth_sigma=1.5)
    offsets, profiles = extract_ct_profiles(
        mesh, volume, normals, n_valid, search_radius_vx=search_radius_vx, step_vx=step_vx
    )
    sm = gaussian_filter1d(profiles.astype(np.float32), sigma=smooth_profile_sigma, axis=-1, mode="nearest")
    raw_disp = np.where(n_valid, offsets[np.argmax(sm, axis=-1)], 0.0).astype(np.float64)

    # Normalized-convolution Gaussian smoothing over valid cells
    w = n_valid.astype(np.float64)
    w_sm = gaussian_filter(w, sigma=spatial_smooth_sigma, mode="nearest")
    disp = np.where(
        n_valid,
        gaussian_filter(raw_disp, sigma=spatial_smooth_sigma, mode="nearest") / np.maximum(w_sm, 1e-8),
        0.0,
    )

    out = mesh.copy()
    dxyz = disp[..., None] * normals
    out.x = np.where(mesh.valid, mesh.x + dxyz[..., 0], -1.0).astype(np.float32)
    out.y = np.where(mesh.valid, mesh.y + dxyz[..., 1], -1.0).astype(np.float32)
    out.z = np.where(mesh.valid, mesh.z + dxyz[..., 2], -1.0).astype(np.float32)
    out.name = f"{mesh.name}_local_peak_smoothed"
    out.update_metadata()

    dt = time.perf_counter() - t0
    abs_d = np.abs(disp[n_valid]) if np.any(n_valid) else np.array([0.0])
    stats: Dict[str, float] = {
        "n_valid_vertices": int(np.sum(n_valid)),
        "mean_abs_disp_vx": float(np.mean(abs_d)),
        "p95_abs_disp_vx": float(np.percentile(abs_d, 95)),
        "max_abs_disp_vx": float(np.max(abs_d)),
        "runtime_sec": float(dt),
    }
    return SnapResult(
        mesh=out,
        offsets_vx=disp,
        discrete_offsets_vx=raw_disp,
        confidence=np.ones(mesh.shape, dtype=np.float32),
        normals=normals,
        runtime_sec=dt,
        stats=stats,
    )


def geometric_harmonic_inpaint(
    mesh: TifxyzMesh,
    fill_mask: Optional[np.ndarray] = None,
    max_hole_radius_cells: int = 12,
) -> RepairResult:
    """Baseline 3: Pure geometric harmonic fill (1st-order Laplacian PDE; same PDE as InpaintSurface.cpp seed)."""
    t0 = time.perf_counter()
    mask = fill_mask if fill_mask is not None else find_fillable_holes(mesh.valid, max_hole_radius_cells)
    filled = biharmonic_3d_bridge(mesh, mask, membrane_weight=1.0, biharmonic_weight=0.0)
    filled.name = f"{mesh.name}_harmonic_geom"
    dt = time.perf_counter() - t0
    return RepairResult(
        mesh=filled,
        repaired_mask=mask,
        bridge_mesh=filled,
        runtime_sec=dt,
        stats={"repaired_cells": int(np.sum(mask)), "ct_snapped": 0, "runtime_sec": dt},
    )


def geometric_biharmonic_inpaint(
    mesh: TifxyzMesh,
    fill_mask: Optional[np.ndarray] = None,
    max_hole_radius_cells: int = 12,
) -> RepairResult:
    """Baseline 4: Pure geometric C1 biharmonic fill (no CT or neural guidance)."""
    t0 = time.perf_counter()
    mask = fill_mask if fill_mask is not None else find_fillable_holes(mesh.valid, max_hole_radius_cells)
    filled = biharmonic_3d_bridge(mesh, mask, membrane_weight=0.02, biharmonic_weight=1.0)
    filled.name = f"{mesh.name}_biharmonic_geom"
    dt = time.perf_counter() - t0
    return RepairResult(
        mesh=filled,
        repaired_mask=mask,
        bridge_mesh=filled,
        runtime_sec=dt,
        stats={"repaired_cells": int(np.sum(mask)), "ct_snapped": 0, "runtime_sec": dt},
    )


def geometric_dist_straight_inpaint(
    mesh: TifxyzMesh,
    fill_mask: Optional[np.ndarray] = None,
    max_hole_radius_cells: int = 12,
    unit: Optional[float] = None,
    max_nfev: int = 60,
) -> RepairResult:
    """Baseline 5 (Steelman): Faithful Python port of VC3D InpaintSurface.cpp's DistLoss + StraightLoss objective.

    Matches the exact mathematical formulation in `volume-cartographer/core/src/InpaintSurface.cpp`:
      - Seed unknowns with harmonic fill (`harmonicFill`)
      - Optimize unknown 3D coordinates keeping known halo (2-ring) fixed, minimizing:
          * DistLoss(a, b, d=unit):  (d / ||a-b|| - 1) if ||a-b|| < d else (||a-b|| / d - 1)
          * StraightLoss(a, b, c):   1 - dot(b-a, c-b) / (||b-a|| * ||c-b||)
      - Purely geometric (zero CT volume or neural prediction input).
    """
    t0 = time.perf_counter()
    mask = fill_mask.astype(bool) if fill_mask is not None else find_fillable_holes(mesh.valid, max_hole_radius_cells)
    if not np.any(mask):
        return RepairResult(
            mesh=mesh.copy(),
            repaired_mask=mask,
            bridge_mesh=mesh.copy(),
            runtime_sec=time.perf_counter() - t0,
            stats={"repaired_cells": 0, "ct_snapped": 0},
        )

    # 1. Harmonic seed (matching InpaintSurface.cpp step 5)
    seed = biharmonic_3d_bridge(mesh, mask, membrane_weight=1.0, biharmonic_weight=0.0)
    h, w = mesh.shape
    known = mesh.valid & (~mask)
    active = known | mask
    halo = binary_dilation(mask, iterations=2) & known
    dom = mask | halo

    # Compute median known edge spacing inside ROI (matching medianKnownSpacing)
    if unit is None or unit <= 0.0:
        unit_d = mesh.median_grid_spacing()
    else:
        unit_d = float(unit)

    unk_rc = np.argwhere(mask)
    n_unk = len(unk_rc)
    unk_id = np.full((h, w), -1, dtype=np.int32)
    unk_id[mask] = np.arange(n_unk, dtype=np.int32)

    pts_base = seed.xyz.astype(np.float64)

    # Collect all 4-neighbor DistLoss edges touching at least one unknown
    edges: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    for r in range(h):
        for c in range(w):
            if not dom[r, c]:
                continue
            if c + 1 < w and dom[r, c + 1] and (mask[r, c] or mask[r, c + 1]):
                edges.append(((r, c), (r, c + 1)))
            if r + 1 < h and dom[r + 1, c] and (mask[r, c] or mask[r + 1, c]):
                edges.append(((r, c), (r + 1, c)))

    # Collect all horizontal & vertical StraightLoss triples touching at least one unknown
    triples: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = []
    for r in range(h):
        for c in range(1, w - 1):
            if dom[r, c - 1] and dom[r, c] and dom[r, c + 1] and (mask[r, c - 1] or mask[r, c] or mask[r, c + 1]):
                triples.append(((r, c - 1), (r, c), (r, c + 1)))
    for c in range(w):
        for r in range(1, h - 1):
            if dom[r - 1, c] and dom[r, c] and dom[r + 1, c] and (mask[r - 1, c] or mask[r, c] or mask[r + 1, c]):
                triples.append(((r - 1, c), (r, c), (r + 1, c)))

    n_e = len(edges)
    n_t = len(triples)
    n_res = n_e + n_t

    # Vectorized index arrays for fast residual evaluation
    e_a_r = np.array([e[0][0] for e in edges], dtype=np.int32)
    e_a_c = np.array([e[0][1] for e in edges], dtype=np.int32)
    e_b_r = np.array([e[1][0] for e in edges], dtype=np.int32)
    e_b_c = np.array([e[1][1] for e in edges], dtype=np.int32)

    t_a_r = np.array([t[0][0] for t in triples], dtype=np.int32)
    t_a_c = np.array([t[0][1] for t in triples], dtype=np.int32)
    t_b_r = np.array([t[1][0] for t in triples], dtype=np.int32)
    t_b_c = np.array([t[1][1] for t in triples], dtype=np.int32)
    t_c_r = np.array([t[2][0] for t in triples], dtype=np.int32)
    t_c_c = np.array([t[2][1] for t in triples], dtype=np.int32)

    # Build exact Jacobian sparsity structure for fast Trust Region Reflective sparse solve
    sparsity = lil_matrix((n_res, 3 * n_unk), dtype=np.int8)
    for idx_e, ((ra, ca), (rb, cb)) in enumerate(edges):
        for r_, c_ in ((ra, ca), (rb, cb)):
            u = unk_id[r_, c_]
            if u >= 0:
                sparsity[idx_e, 3 * u : 3 * u + 3] = 1
    for idx_t, ((ra, ca), (rb, cb), (rc, cc)) in enumerate(triples):
        row_i = n_e + idx_t
        for r_, c_ in ((ra, ca), (rb, cb), (rc, cc)):
            u = unk_id[r_, c_]
            if u >= 0:
                sparsity[row_i, 3 * u : 3 * u + 3] = 1

    unk_r = unk_rc[:, 0]
    unk_c = unk_rc[:, 1]
    x0 = pts_base[unk_r, unk_c].ravel().copy()
    d_sq_target = unit_d * unit_d

    def _residuals(x_vec: np.ndarray) -> np.ndarray:
        pts = pts_base.copy()
        pts[unk_r, unk_c] = x_vec.reshape(n_unk, 3)
        res = np.empty(n_res, dtype=np.float64)

        if n_e > 0:
            diff = pts[e_a_r, e_a_c] - pts[e_b_r, e_b_c]
            dist_sq = np.sum(diff * diff, axis=-1)
            safe_dist = np.sqrt(np.maximum(dist_sq, 1e-24))
            res[:n_e] = np.where(
                dist_sq < d_sq_target,
                unit_d / safe_dist - 1.0,
                safe_dist / unit_d - 1.0,
            )

        if n_t > 0:
            d1 = pts[t_b_r, t_b_c] - pts[t_a_r, t_a_c]
            d2 = pts[t_c_r, t_c_c] - pts[t_b_r, t_b_c]
            l1 = np.sqrt(np.maximum(np.sum(d1 * d1, axis=-1), 1e-24))
            l2 = np.sqrt(np.maximum(np.sum(d2 * d2, axis=-1), 1e-24))
            dot = np.sum(d1 * d2, axis=-1) / (l1 * l2)
            res[n_e:] = 1.0 - np.clip(dot, -1.0, 1.0)

        return res

    opt = least_squares(
        _residuals,
        x0,
        jac_sparsity=sparsity.tocsc(),
        method="trf",
        tr_solver="lsmr",
        ftol=1e-5,
        xtol=1e-5,
        max_nfev=max_nfev,
    )

    final_pts = pts_base.copy()
    final_pts[unk_r, unk_c] = opt.x.reshape(n_unk, 3)

    out = mesh.copy()
    out.valid = active.copy()
    out.x = np.where(out.valid, final_pts[..., 0], -1.0).astype(np.float32)
    out.y = np.where(out.valid, final_pts[..., 1], -1.0).astype(np.float32)
    out.z = np.where(out.valid, final_pts[..., 2], -1.0).astype(np.float32)
    out.name = f"{mesh.name}_dist_straight_geom"
    out.update_metadata()

    dt = time.perf_counter() - t0
    return RepairResult(
        mesh=out,
        repaired_mask=mask,
        bridge_mesh=seed,
        runtime_sec=dt,
        stats={
            "repaired_cells": int(n_unk),
            "ct_snapped": 0,
            "cost_init": float(0.5 * np.sum(_residuals(x0) ** 2)),
            "cost_final": float(opt.cost),
            "nfev": int(opt.nfev),
            "runtime_sec": float(dt),
        },
    )
