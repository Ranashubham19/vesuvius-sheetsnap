"""Fair reference baselines for quantitative and visual side-by-side comparison against SheetSnap."""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .ct_profile import compute_normals, extract_ct_profiles
from .omezarr import OmeZarrVolume
from .repair import RepairConfig, RepairResult, biharmonic_3d_bridge, find_fillable_holes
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


def geometric_harmonic_inpaint(
    mesh: TifxyzMesh,
    fill_mask: Optional[np.ndarray] = None,
    max_hole_radius_cells: int = 12,
) -> RepairResult:
    """Baseline 2: Pure geometric harmonic fill (equivalent to VC3D InpaintSurface.cpp harmonicFill, zero CT)."""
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
    """Baseline 3: Pure geometric C1 biharmonic fill (no CT snapping)."""
    t0 = time.perf_counter()
    mask = fill_mask if fill_mask is not None else find_fillable_holes(mesh.valid, max_hole_radius_cells)
    filled = biharmonic_3d_bridge(mesh, mask, membrane_weight=0.25, biharmonic_weight=1.0)
    filled.name = f"{mesh.name}_biharmonic_geom"
    dt = time.perf_counter() - t0
    return RepairResult(
        mesh=filled,
        repaired_mask=mask,
        bridge_mesh=filled,
        runtime_sec=dt,
        stats={"repaired_cells": int(np.sum(mask)), "ct_snapped": 0, "runtime_sec": dt},
    )
