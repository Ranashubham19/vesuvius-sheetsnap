"""CT profile peaks and geometric comparators implemented with NumPy and SciPy."""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
from scipy.ndimage import label, find_objects, gaussian_filter, gaussian_filter1d
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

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
    """Baseline 2: Conservative-radius local CT peak snap + spatial Gaussian smoothing of offsets."""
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
    if mesh.hidden is not None:
        mask = mask & ~mesh.protected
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
    """Baseline 4: Pure geometric discrete biharmonic fill (no CT or neural guidance)."""
    t0 = time.perf_counter()
    mask = fill_mask if fill_mask is not None else find_fillable_holes(mesh.valid, max_hole_radius_cells)
    if mesh.hidden is not None:
        mask = mask & ~mesh.protected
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


def _grid_terms(shape):
    i = np.arange(np.prod(shape)).reshape(shape)
    edges = np.vstack([np.column_stack((a[:, :-1].ravel(), a[:, 1:].ravel())) for a in (i, i.T)])
    triples = np.vstack([np.column_stack((a[:, :-2].ravel(), a[:, 1:-1].ravel(), a[:, 2:].ravel()))
                         for a in (i, i.T)])
    return edges, triples


def _losses(points, edges, triples, unit):
    """Unit-weight Villa residuals and their XYZ derivatives, including degenerate branches."""
    a, b = points[edges.T]
    v = a - b
    d = np.linalg.norm(v, axis=1)
    safe = np.where(d > 0, d, 1.)
    dist = np.where(d < unit, unit / safe - 1, d / unit - 1)
    dist[d == 0] = -1.
    grad = (np.where(d < unit, -unit / safe**3, 1. / (safe * unit)))[:, None] * v
    a, b, c = points[triples.T]
    u, v = b - a, c - b
    nu, nv = (np.linalg.norm(x, axis=1, keepdims=True) for x in (u, v))
    ok = (nu > 1e-12) & (nv > 1e-12)
    nu, nv = np.where(ok, nu, 1.), np.where(ok, nv, 1.)
    u, v = u / nu, v / nv
    dot = (u * v).sum(axis=1, keepdims=True)
    straight = np.where(ok, 1. - dot, 0.)
    ga = np.where(ok, (v - u * dot) / nu, 0.)
    gc = np.where(ok, (v * dot - u) / nv, 0.)
    return np.r_[dist, straight.ravel()], (grad, -grad, ga, -ga-gc, gc)


def _solve_roi(points, unknown, unit, max_nfev):
    edges, triples = _grid_terms(unknown.shape)
    ids = np.flatnonzero(unknown)
    lookup = np.full(unknown.size, -1)
    lookup[ids] = np.arange(ids.size)
    fixed = (lookup[edges] < 0).all(axis=1)
    if unit is None or unit <= 0:
        a, b = points[edges[fixed].T]
        lengths = np.linalg.norm(a-b, axis=1)
        mid = len(lengths) // 2
        unit = float(np.partition(lengths, mid)[mid]) if lengths.size else 1.
        if unit <= 0:
            unit = 1.
    edges = edges[~fixed]
    triples = triples[(lookup[triples] >= 0).any(axis=1)]
    # Solve the four-neighbor harmonic seed directly in double precision.
    a, b = edges.T
    incidence = coo_matrix((np.tile([1., -1.], len(a)),
                            (np.repeat(np.arange(len(a)), 2), edges.ravel())),
                           shape=(len(a), len(points))).tocsc()
    lap = (incidence.T @ incidence)[ids]
    points[ids] = 0
    seed = spsolve(lap[:, ids], -(lap @ points))
    if not np.isfinite(seed).all():
        raise ValueError("Insufficient anchors for Dist+Straight")
    x0 = np.zeros(seed.size)
    er = np.arange(len(a))
    tr = np.arange(len(triples)) + len(a)
    rows = np.repeat(np.concatenate((er, er, tr, tr, tr)), 3)
    idx = lookup[np.concatenate((*edges.T, *triples.T))]
    cols = (idx[:, None] * 3 + np.arange(3)).ravel()
    keep = cols >= 0

    def evaluate(x, jac=False):
        points[ids] = seed + x.reshape(-1, 3)
        residual, grads = _losses(points, edges, triples, unit)
        if not jac:
            return residual
        return coo_matrix((np.vstack(grads).ravel()[keep], (rows[keep], cols[keep])),
                          shape=(residual.size, x0.size)).tocsr()

    initial = float(0.5 * np.sum(evaluate(x0)**2))
    opt = least_squares(evaluate, x0, jac=lambda x: evaluate(x, True), method="trf", tr_solver="lsmr",
                        ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=max_nfev)
    if opt.status < 0 or not np.isfinite(opt.cost) or opt.cost > initial + 1e-12:
        raise RuntimeError(opt.message)
    return seed, seed + opt.x.reshape(-1, 3), dict(
        unit_vx=unit, cost_init=initial, cost_final=float(opt.cost), nfev=int(opt.nfev),
        status=int(opt.status), converged=bool(opt.success), optimality=float(opt.optimality))


def geometric_dist_straight_inpaint(
    mesh: TifxyzMesh, fill_mask: Optional[np.ndarray] = None,
    max_hole_radius_cells: int = 12, unit: Optional[float] = None, max_nfev: int = 200,
) -> RepairResult:
    """SciPy implementation of Villa's geometric objective with an explicit target mask.

    Unlike inpaintSurfaceHoles we allow requested stripes that meet the ROI border.
    Constant residuals involving only known points are omitted from the costs.
    """
    t0 = time.perf_counter()
    mask = (fill_mask.astype(bool) if fill_mask is not None
            else find_fillable_holes(mesh.valid, max_hole_radius_cells))
    if mesh.hidden is not None:
        mask &= ~mesh.protected
    comp, _ = label(mask, structure=np.ones((3, 3)))
    out, bridge = mesh.copy(), mesh.copy()
    out.valid[mask] = bridge.valid[mask] = False
    details = []
    for n, box in enumerate(find_objects(comp), start=1):
        roi = tuple(slice(max(0, r.start - 2), r.stop + 2) for r in box)
        pts = np.stack([a[roi] for a in (out.x, out.y, out.z)], axis=-1)
        unknown = ~out.valid[roi]
        target = comp[roi] == n
        seed, solved, info = _solve_roi(pts.reshape(-1, 3).astype(float), unknown, unit, max_nfev)
        details.append(info)
        for m, coords in ((bridge, seed), (out, solved)):
            for axis, values in zip((m.x, m.y, m.z), coords.T):
                axis[roi][target] = values[target[unknown]]
            m.valid[roi][target] = True
    for m in (bridge, out):
        m.update_metadata()
    dt = time.perf_counter() - t0
    stats = {key: sum(d[key] for d in details) for key in ("cost_init", "cost_final", "nfev")}
    stats.update(components=details, repaired_cells=int(mask.sum()), ct_snapped=0, runtime_sec=dt)
    return RepairResult(mesh=out, repaired_mask=mask, bridge_mesh=bridge, runtime_sec=dt, stats=stats)
