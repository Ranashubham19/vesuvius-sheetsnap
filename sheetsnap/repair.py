"""CT-guided biharmonic hole/stripe inpainting and automatic sheet-switch detection & un-jumping."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, label as cc_label
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .ct_profile import compute_normals
from .omezarr import OmeZarrVolume
from .solver import SnapConfig, snap_surface_global
from .tifxyz_io import TifxyzMesh


@dataclass
class RepairConfig:
    """Configuration for hole/stripe inpainting and sheet-switch un-jumping."""

    # Only fill interior holes / stripes whose max distance to valid boundary <= max_hole_radius_cells
    max_hole_radius_cells: int = 12
    # Blend ratio between membrane (1st order) and biharmonic (2nd order) for initial 3D bridge.
    # Keeping membrane small preserves tangential arc-length spacing across curved gaps.
    bridge_membrane_weight: float = 0.02
    bridge_biharmonic_weight: float = 1.0
    # Whether to run CT-guided global MRF snapping on the bridged region (False = pure geometric baseline)
    use_ct_snap: bool = True
    # Boundary ring thickness (in UV cells) kept anchored around filled holes during CT snapping
    anchor_ring_cells: int = 2
    snap_config: Optional[SnapConfig] = None
    # Sheet-switch detector thresholds
    normal_step_jump_threshold_vx: float = 4.0
    min_neighbor_winding_dist_vx: float = 4.0
    max_switch_patch_cells: int = 2500

    def __post_init__(self) -> None:
        if self.snap_config is None:
            self.snap_config = SnapConfig()


@dataclass
class RepairResult:
    """Result from inpaint_holes_ct_guided or detect_and_fix_sheet_switches."""

    mesh: TifxyzMesh
    repaired_mask: np.ndarray
    bridge_mesh: TifxyzMesh
    runtime_sec: float
    stats: Dict[str, float]


def find_fillable_holes(valid: np.ndarray, max_hole_radius_cells: int = 12) -> np.ndarray:
    """Identify interior invalid holes and cross-mesh stripes (e.g. Issue #2923 8-col stripes).

    Handles both:
      1. Closed interior holes enclosed by valid cells (`binary_fill_holes`), and
      2. Through-stripes / narrow gaps spanning top-to-bottom or left-to-right that have valid
         surface on BOTH opposite sides within `2 * max_hole_radius_cells`.
    Never hallucinates outside the exterior silhouette of the scroll patch.
    """
    h, w = valid.shape
    invalid = ~valid
    if not np.any(invalid):
        return np.zeros_like(valid, dtype=bool)

    # 1. Enclosed interior holes
    enclosed = binary_fill_holes(valid) & invalid

    # 2. Narrow horizontal or vertical stripes bounded on both sides by valid cells
    # Compute distance to nearest valid cell on left/right and top/bottom
    inf = h + w + 1
    d_left = np.full((h, w), inf, dtype=np.int32)
    d_right = np.full((h, w), inf, dtype=np.int32)
    d_up = np.full((h, w), inf, dtype=np.int32)
    d_down = np.full((h, w), inf, dtype=np.int32)

    for c in range(w):
        if c == 0:
            d_left[:, c] = np.where(valid[:, c], 0, inf)
        else:
            d_left[:, c] = np.where(valid[:, c], 0, d_left[:, c - 1] + 1)
    for c in range(w - 1, -1, -1):
        if c == w - 1:
            d_right[:, c] = np.where(valid[:, c], 0, inf)
        else:
            d_right[:, c] = np.where(valid[:, c], 0, d_right[:, c + 1] + 1)
    for r in range(h):
        if r == 0:
            d_up[r, :] = np.where(valid[r, :], 0, inf)
        else:
            d_up[r, :] = np.where(valid[r, :], 0, d_up[r - 1, :] + 1)
    for r in range(h - 1, -1, -1):
        if r == h - 1:
            d_down[r, :] = np.where(valid[r, :], 0, inf)
        else:
            d_down[r, :] = np.where(valid[r, :], 0, d_down[r + 1, :] + 1)

    max_span = 2 * max_hole_radius_cells + 1
    h_stripe = invalid & (d_left < inf) & (d_right < inf) & ((d_left + d_right) <= max_span)
    v_stripe = invalid & (d_up < inf) & (d_down < inf) & ((d_up + d_down) <= max_span)

    candidate = enclosed | h_stripe | v_stripe
    if not np.any(candidate):
        return candidate

    # Keep only connected components whose maximum EDT radius <= max_hole_radius_cells
    dist_to_valid = distance_transform_edt(invalid)
    comp, n_comp = cc_label(candidate)
    fillable = np.zeros_like(valid, dtype=bool)
    for cid in range(1, n_comp + 1):
        cmask = comp == cid
        if float(np.max(dist_to_valid[cmask])) <= float(max_hole_radius_cells):
            fillable |= cmask

    return fillable


def biharmonic_3d_bridge(
    mesh: TifxyzMesh,
    fill_mask: np.ndarray,
    membrane_weight: float = 0.02,
    biharmonic_weight: float = 1.0,
) -> TifxyzMesh:
    """Solve C1-smooth 3D biharmonic + membrane surface interpolation over `fill_mask` cells.

    Strictly generalizes VC3D's `harmonicFill` (InpaintSurface.cpp):
      - Harmonic-only (`biharmonic_weight=0`) cuts straight chords across curved papyrus wraps.
      - Biharmonic (`biharmonic_weight>0`) preserves boundary tangent slopes across the gap,
        producing a physically curved initial surface bridge before CT snapping!
    """
    if not np.any(fill_mask):
        return mesh.copy()

    h, w = mesh.shape
    known = mesh.valid & (~fill_mask)
    active = known | fill_mask

    # Only include a 3-cell boundary halo of known cells around fill_mask in the sparse solve
    halo = binary_dilation(fill_mask, iterations=3) & known
    solve_domain = fill_mask | halo

    dom_rc = np.argwhere(solve_domain)
    n_dom = len(dom_rc)
    idx_map = np.full((h, w), -1, dtype=np.int32)
    idx_map[solve_domain] = np.arange(n_dom, dtype=np.int32)

    is_known = known[solve_domain]
    rows_l: List[np.ndarray] = []
    cols_l: List[np.ndarray] = []
    vals_l: List[np.ndarray] = []
    eq = 0

    # 1st-order edges (membrane)
    w1 = np.sqrt(max(membrane_weight, 1e-6))
    for (r0, c0, r1, c1) in [
        (slice(None), slice(None, -1), slice(None), slice(1, None)),
        (slice(None, -1), slice(None), slice(1, None), slice(None)),
    ]:
        ok = solve_domain[r0, c0] & solve_domain[r1, c1] & (fill_mask[r0, c0] | fill_mask[r1, c1])
        if np.any(ok):
            a = idx_map[r0, c0][ok]
            b = idx_map[r1, c1][ok]
            m = len(a)
            e = np.arange(eq, eq + m, dtype=np.int32)
            rows_l.extend([e, e])
            cols_l.extend([a, b])
            vals_l.extend([np.full(m, -w1), np.full(m, w1)])
            eq += m

    # 2nd-order stencils (biharmonic / curvature continuity across boundary into gap)
    if biharmonic_weight > 0:
        w2 = np.sqrt(biharmonic_weight)
        if w >= 3:
            ok = solve_domain[:, :-2] & solve_domain[:, 1:-1] & solve_domain[:, 2:] & (
                fill_mask[:, :-2] | fill_mask[:, 1:-1] | fill_mask[:, 2:]
            )
            if np.any(ok):
                a, b, c = idx_map[:, :-2][ok], idx_map[:, 1:-1][ok], idx_map[:, 2:][ok]
                m = len(a)
                e = np.arange(eq, eq + m, dtype=np.int32)
                rows_l.extend([e, e, e])
                cols_l.extend([a, b, c])
                vals_l.extend([np.full(m, w2), np.full(m, -2.0 * w2), np.full(m, w2)])
                eq += m
        if h >= 3:
            ok = solve_domain[:-2, :] & solve_domain[1:-1, :] & solve_domain[2:, :] & (
                fill_mask[:-2, :] | fill_mask[1:-1, :] | fill_mask[2:, :]
            )
            if np.any(ok):
                a, b, c = idx_map[:-2, :][ok], idx_map[1:-1, :][ok], idx_map[2:, :][ok]
                m = len(a)
                e = np.arange(eq, eq + m, dtype=np.int32)
                rows_l.extend([e, e, e])
                cols_l.extend([a, b, c])
                vals_l.extend([np.full(m, w2), np.full(m, -2.0 * w2), np.full(m, w2)])
                eq += m
        if h >= 2 and w >= 2:
            ok = (
                solve_domain[:-1, :-1]
                & solve_domain[:-1, 1:]
                & solve_domain[1:, :-1]
                & solve_domain[1:, 1:]
                & (fill_mask[:-1, :-1] | fill_mask[:-1, 1:] | fill_mask[1:, :-1] | fill_mask[1:, 1:])
            )
            if np.any(ok):
                p00 = idx_map[:-1, :-1][ok]
                p01 = idx_map[:-1, 1:][ok]
                p10 = idx_map[1:, :-1][ok]
                p11 = idx_map[1:, 1:][ok]
                m = len(p00)
                e = np.arange(eq, eq + m, dtype=np.int32)
                s = w2 * np.sqrt(2.0)
                rows_l.extend([e, e, e, e])
                cols_l.extend([p00, p01, p10, p11])
                vals_l.extend([np.full(m, s), np.full(m, -s), np.full(m, -s), np.full(m, s)])
                eq += m

    R = sparse.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(eq, n_dom),
    ).tocsc()
    H_mat = (R.T @ R).tocsc()

    # Exact Dirichlet elimination for known boundary halo vertices
    unk_idx = np.flatnonzero(~is_known)
    kno_idx = np.flatnonzero(is_known)
    A_uu = H_mat[unk_idx][:, unk_idx] + sparse.eye(len(unk_idx), format="csc") * 1e-10
    A_uk = H_mat[unk_idx][:, kno_idx]

    out = mesh.copy()
    out.valid = active.copy()
    for ch_name in ("x", "y", "z"):
        arr = getattr(mesh, ch_name).astype(np.float64)
        xk = arr[solve_domain][kno_idx]
        rhs = -(A_uk @ xk)
        xu = spsolve(A_uu, rhs)
        new_arr = arr.copy()
        dom_vals = arr[solve_domain].copy()
        dom_vals[unk_idx] = xu
        new_arr[solve_domain] = dom_vals
        setattr(out, ch_name, np.where(out.valid, new_arr, -1.0).astype(np.float32))

    out.name = f"{mesh.name}_bridge"
    out.update_metadata()
    return out


def inpaint_holes_ct_guided(
    mesh: TifxyzMesh,
    volume: Optional[OmeZarrVolume],
    config: Optional[RepairConfig] = None,
    fill_mask: Optional[np.ndarray] = None,
    neighbor_meshes: Optional[Sequence[TifxyzMesh]] = None,
    surface_pred_volume: Optional[OmeZarrVolume] = None,
    snap_whole_mesh: bool = False,
) -> RepairResult:
    """Inpaint invalid holes/stripes via C1 biharmonic bridging followed by CT-guided global MRF snapping."""
    t0 = time.perf_counter()
    cfg = config or RepairConfig()

    target_mask = (
        fill_mask.astype(bool)
        if fill_mask is not None
        else find_fillable_holes(mesh.valid, max_hole_radius_cells=cfg.max_hole_radius_cells)
    )
    if not np.any(target_mask):
        return RepairResult(
            mesh=mesh.copy(),
            repaired_mask=target_mask,
            bridge_mesh=mesh.copy(),
            runtime_sec=time.perf_counter() - t0,
            stats={"repaired_cells": 0, "ct_snapped": 0},
        )

    bridge = biharmonic_3d_bridge(
        mesh,
        target_mask,
        membrane_weight=cfg.bridge_membrane_weight,
        biharmonic_weight=cfg.bridge_biharmonic_weight,
    )

    if not cfg.use_ct_snap or volume is None:
        dt = time.perf_counter() - t0
        return RepairResult(
            mesh=bridge,
            repaired_mask=target_mask,
            bridge_mesh=bridge,
            runtime_sec=dt,
            stats={"repaired_cells": int(np.sum(target_mask)), "ct_snapped": 0, "runtime_sec": dt},
        )

    if snap_whole_mesh:
        snap_res = snap_surface_global(
            bridge,
            volume,
            config=cfg.snap_config,
            neighbor_meshes=neighbor_meshes,
            surface_pred_volume=surface_pred_volume,
        )
        out_mesh = snap_res.mesh
    else:
        # Restrict CT snapping to a tight ROI around the filled holes while anchoring the valid boundary ring
        ring = binary_dilation(target_mask, iterations=max(2, cfg.anchor_ring_cells + 2)) & bridge.valid
        rr, cc = np.where(ring)
        r0, r1 = int(np.min(rr)), int(np.max(rr)) + 1
        c0, c1 = int(np.min(cc)), int(np.max(cc)) + 1
        sub_bridge = bridge.crop(r0, r1, c0, c1)
        sub_fill = target_mask[r0:r1, c0:c1]
        # Keep original known vertices fixed at 0 offset so the repaired fill blends seamlessly into the mesh
        fixed_mask = sub_bridge.valid & (~sub_fill)
        snap_res = snap_surface_global(
            sub_bridge,
            volume,
            config=cfg.snap_config,
            neighbor_meshes=neighbor_meshes,
            fixed_mask=fixed_mask,
            fixed_offsets=np.zeros(sub_bridge.shape, dtype=np.float64),
            surface_pred_volume=surface_pred_volume,
        )
        out_mesh = bridge.copy()
        out_mesh.x[r0:r1, c0:c1] = np.where(sub_fill, snap_res.mesh.x, out_mesh.x[r0:r1, c0:c1])
        out_mesh.y[r0:r1, c0:c1] = np.where(sub_fill, snap_res.mesh.y, out_mesh.y[r0:r1, c0:c1])
        out_mesh.z[r0:r1, c0:c1] = np.where(sub_fill, snap_res.mesh.z, out_mesh.z[r0:r1, c0:c1])
        out_mesh.name = f"{mesh.name}_inpainted"
        out_mesh.update_metadata()

    dt = time.perf_counter() - t0
    bridge_shift = np.linalg.norm(out_mesh.xyz[target_mask] - bridge.xyz[target_mask], axis=-1)
    return RepairResult(
        mesh=out_mesh,
        repaired_mask=target_mask,
        bridge_mesh=bridge,
        runtime_sec=dt,
        stats={
            "repaired_cells": int(np.sum(target_mask)),
            "ct_snapped": 1,
            "mean_ct_correction_over_bridge_vx": float(np.mean(bridge_shift)),
            "max_ct_correction_over_bridge_vx": float(np.max(bridge_shift)),
            "runtime_sec": dt,
        },
    )


def detect_sheet_switch_suspects(
    mesh: TifxyzMesh,
    normal_step_threshold_vx: float = 4.0,
    neighbor_meshes: Optional[Sequence[TifxyzMesh]] = None,
    min_neighbor_dist_vx: float = 4.0,
) -> np.ndarray:
    """Detect localized sheet-switch discontinuities and adjacent-winding collisions on a tifxyz mesh.

    Combines two physical geometric invariants:
      1. Out-of-plane normal-step residual: |(p_neighbor - p) . n| exceeding `normal_step_threshold_vx`
         (a smooth papyrus sheet moves tangentially, whereas a sheet switch exhibits an abrupt jump
         along the surface normal!), and
      2. Adjacent-winding collision: vertices within `min_neighbor_dist_vx` of an adjacent winding mesh
         (directly targeting Issue #3060 / #3076).
    """
    h, w = mesh.shape
    pts = mesh.xyz.astype(np.float64)
    normals, n_valid = compute_normals(mesh, smooth_sigma=3.0)
    suspects = np.zeros((h, w), dtype=bool)

    # 1. Normal-direction step jumps between 4-neighbors
    if w >= 2:
        ok = n_valid[:, :-1] & n_valid[:, 1:]
        diff = pts[:, 1:] - pts[:, :-1]
        n_avg = 0.5 * (normals[:, :-1] + normals[:, 1:])
        n_avg /= np.maximum(np.linalg.norm(n_avg, axis=-1, keepdims=True), 1e-8)
        n_jump = np.abs(np.sum(diff * n_avg, axis=-1))
        jump = ok & (n_jump > normal_step_threshold_vx)
        suspects[:, :-1] |= jump
        suspects[:, 1:] |= jump

    if h >= 2:
        ok = n_valid[:-1, :] & n_valid[1:, :]
        diff = pts[1:, :] - pts[:-1, :]
        n_avg = 0.5 * (normals[:-1, :] + normals[1:, :])
        n_avg /= np.maximum(np.linalg.norm(n_avg, axis=-1, keepdims=True), 1e-8)
        n_jump = np.abs(np.sum(diff * n_avg, axis=-1))
        jump = ok & (n_jump > normal_step_threshold_vx)
        suspects[:-1, :] |= jump
        suspects[1:, :] |= jump

    # 2. Adjacent-winding collision check (e.g. w045/w046 overlap in Issue #3060)
    if neighbor_meshes and np.any(mesh.valid):
        bbox = mesh.compute_bbox()
        margin = min_neighbor_dist_vx + 10.0
        lo = np.array(bbox[0], dtype=np.float64) - margin
        hi = np.array(bbox[1], dtype=np.float64) + margin
        nbr_pts = []
        for nm in neighbor_meshes:
            p = nm.xyz[nm.valid].astype(np.float64)
            in_b = np.all((p >= lo) & (p <= hi), axis=-1)
            if np.any(in_b):
                nbr_pts.append(p[in_b])
        if nbr_pts:
            tree = cKDTree(np.concatenate(nbr_pts, axis=0))
            d, _ = tree.query(pts[mesh.valid], k=1)
            coll = np.zeros((h, w), dtype=bool)
            coll[mesh.valid] = d < min_neighbor_dist_vx
            suspects |= coll

    return suspects & mesh.valid


def detect_and_fix_sheet_switches(
    mesh: TifxyzMesh,
    volume: OmeZarrVolume,
    config: Optional[RepairConfig] = None,
    neighbor_meshes: Optional[Sequence[TifxyzMesh]] = None,
    surface_pred_volume: Optional[OmeZarrVolume] = None,
) -> RepairResult:
    """Detect sheet-switch / collision patches, excise them, and re-bridge + CT-snap onto the continuous sheet."""
    cfg = config or RepairConfig()
    suspects = detect_sheet_switch_suspects(
        mesh,
        normal_step_threshold_vx=cfg.normal_step_jump_threshold_vx,
        neighbor_meshes=neighbor_meshes,
        min_neighbor_dist_vx=cfg.min_neighbor_winding_dist_vx,
    )
    if not np.any(suspects):
        return RepairResult(
            mesh=mesh.copy(),
            repaired_mask=suspects,
            bridge_mesh=mesh.copy(),
            runtime_sec=0.0,
            stats={"repaired_cells": 0, "suspect_components": 0},
        )

    # Dilate by 1 cell to excise transition shoulders cleanly, keeping bounded components
    excised = binary_dilation(suspects, iterations=1) & mesh.valid
    comp, n_comp = cc_label(excised)
    clean_excise = np.zeros_like(excised)
    kept = 0
    for cid in range(1, n_comp + 1):
        cmask = comp == cid
        if int(np.sum(cmask)) <= cfg.max_switch_patch_cells:
            clean_excise |= cmask
            kept += 1

    if not np.any(clean_excise):
        return RepairResult(
            mesh=mesh.copy(),
            repaired_mask=clean_excise,
            bridge_mesh=mesh.copy(),
            runtime_sec=0.0,
            stats={"repaired_cells": 0, "suspect_components": kept},
        )

    masked_mesh = mesh.copy()
    masked_mesh.valid = mesh.valid & (~clean_excise)
    res = inpaint_holes_ct_guided(
        masked_mesh,
        volume,
        config=cfg,
        fill_mask=clean_excise,
        neighbor_meshes=neighbor_meshes,
        surface_pred_volume=surface_pred_volume,
        snap_whole_mesh=False,
    )
    res.stats["suspect_components"] = kept
    return res
