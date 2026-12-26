"""CT-guided biharmonic hole/stripe inpainting and experimental sheet-switch review."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.ndimage import (
    binary_dilation,
    binary_fill_holes,
    distance_transform_edt,
    find_objects,
    label as cc_label,
    maximum as ndi_maximum,
)
from scipy.sparse.linalg import splu

from .ct_profile import compute_normals
from .omezarr import OmeZarrVolume
from .intersections import neighbor_distances
from .solver import SnapConfig, snap_surface_global
from .tifxyz_io import TifxyzMesh


@dataclass
class RepairConfig:
    """Configuration for hole/stripe inpainting and sheet-switch un-jumping."""

    # Only fill interior holes / stripes whose max distance to valid boundary <= max_hole_radius_cells
    max_hole_radius_cells: int = 12
    # Blend ratio between membrane (1st order) and biharmonic (2nd order) for initial 3D bridge.
    # A small membrane weight lets the curvature penalty dominate.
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
    # Original detector output, distinct from the proposed edit region.
    suspect_mask: Optional[np.ndarray] = None


def recurring_stripes(valid: np.ndarray, width: int = 8, min_support: float = 0.1):
    """Return flanked horizontal gaps of exactly width at recurring column starts.

    Each counted row must have a valid vertex immediately on both sides.
    A start must occur in at least min_support of all rows.
    """
    h, w = valid.shape
    if width < 1 or not 0 < min_support <= 1:
        raise ValueError("Expected a positive width and support in (0,1]")
    result = np.zeros_like(valid)
    if w < width + 2:
        return result, []
    candidates = valid[:, :-(width+1)] & valid[:, width+1:]
    for k in range(1, width+1):
        candidates &= ~valid[:, k:k+candidates.shape[1]]
    starts = np.flatnonzero(candidates.sum(axis=0) >= h * min_support)
    for col in starts:
        result[:, col+1:col+1+width] |= candidates[:, col, None]
    return result, (starts + 1).tolist()


def find_fillable_holes(valid: np.ndarray, max_hole_radius_cells: int = 12) -> np.ndarray:
    """Identify interior invalid holes and cross-mesh stripes (e.g. Issue #2923 8-col stripes).

    Handles both:
      1. Closed interior holes enclosed by valid cells (`binary_fill_holes`), and
      2. Through-stripes / narrow gaps spanning top-to-bottom or left-to-right that have valid
         surface on BOTH opposite sides within `2 * max_hole_radius_cells`.
    This heuristic can also select exterior notches. Inspect the proposed mask.
    """
    h, w = valid.shape
    invalid = ~valid
    if not np.any(invalid):
        return np.zeros_like(valid, dtype=bool)

    # 1. Enclosed interior holes
    enclosed = binary_fill_holes(valid) & invalid

    # 2. Vectorized narrow horizontal or vertical stripes bounded on both sides by valid cells
    cols = np.arange(w, dtype=np.int32)[None, :]
    last_valid_left = np.maximum.accumulate(np.where(valid, cols, -1), axis=1)
    next_valid_right = np.minimum.accumulate(
        np.where(valid[:, ::-1], np.arange(w - 1, -1, -1, dtype=np.int32)[None, :], w), axis=1
    )[:, ::-1]

    rows = np.arange(h, dtype=np.int32)[:, None]
    last_valid_up = np.maximum.accumulate(np.where(valid, rows, -1), axis=0)
    next_valid_down = np.minimum.accumulate(
        np.where(valid[::-1, :], np.arange(h - 1, -1, -1, dtype=np.int32)[:, None], h), axis=0
    )[::-1, :]

    max_span = 2 * max_hole_radius_cells + 1
    h_stripe = invalid & (last_valid_left >= 0) & (next_valid_right < w) & ((next_valid_right - last_valid_left) <= max_span)
    v_stripe = invalid & (last_valid_up >= 0) & (next_valid_down < h) & ((next_valid_down - last_valid_up) <= max_span)

    candidate = enclosed | h_stripe | v_stripe
    if not np.any(candidate):
        return candidate

    # Keep only connected components whose maximum EDT radius <= max_hole_radius_cells (single vectorized pass)
    dist_to_valid = distance_transform_edt(invalid)
    comp, n_comp = cc_label(candidate)
    if n_comp == 0:
        return np.zeros_like(valid, dtype=bool)
    comp_max = ndi_maximum(dist_to_valid, labels=comp, index=np.arange(1, n_comp + 1))
    keep_lut = np.zeros(n_comp + 1, dtype=bool)
    keep_lut[1:] = np.asarray(comp_max, dtype=np.float64) <= float(max_hole_radius_cells)
    return keep_lut[comp]


def _solve_biharmonic_subgrid(
    sub_x: np.ndarray,
    sub_y: np.ndarray,
    sub_z: np.ndarray,
    sub_known: np.ndarray,
    sub_fill: np.ndarray,
    membrane_weight: float,
    biharmonic_weight: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact local sparse discrete biharmonic + membrane solve reusing a single SuperLU factorization across (x, y, z)."""
    if not np.any(sub_fill):
        return sub_x.copy(), sub_y.copy(), sub_z.copy()

    # Tight-crop to sub_fill bbox + 3-cell halo so sparse windows (e.g. a narrow 8-col stripe) don't scan empty space
    hs_full, ws_full = sub_fill.shape
    fr, fc = np.where(sub_fill)
    tr0, tr1 = max(0, int(fr.min()) - 3), min(hs_full, int(fr.max()) + 4)
    tc0, tc1 = max(0, int(fc.min()) - 3), min(ws_full, int(fc.max()) + 4)
    if (tr0 > 0) or (tr1 < hs_full) or (tc0 > 0) or (tc1 < ws_full):
        cx, cy, cz = _solve_biharmonic_subgrid(
            sub_x[tr0:tr1, tc0:tc1],
            sub_y[tr0:tr1, tc0:tc1],
            sub_z[tr0:tr1, tc0:tc1],
            sub_known[tr0:tr1, tc0:tc1],
            sub_fill[tr0:tr1, tc0:tc1],
            membrane_weight=membrane_weight,
            biharmonic_weight=biharmonic_weight,
        )
        ox_full = sub_x.astype(np.float64, copy=True)
        oy_full = sub_y.astype(np.float64, copy=True)
        oz_full = sub_z.astype(np.float64, copy=True)
        ox_full[tr0:tr1, tc0:tc1] = cx
        oy_full[tr0:tr1, tc0:tc1] = cy
        oz_full[tr0:tr1, tc0:tc1] = cz
        return ox_full, oy_full, oz_full

    hs, ws = sub_fill.shape
    halo = binary_dilation(sub_fill, iterations=3) & sub_known
    if not np.any(halo):
        return sub_x.copy(), sub_y.copy(), sub_z.copy()

    solve_domain = sub_fill | halo
    n_dom = int(np.sum(solve_domain))
    idx_map = np.full((hs, ws), -1, dtype=np.int32)
    idx_map[solve_domain] = np.arange(n_dom, dtype=np.int32)

    is_known = sub_known[solve_domain]
    rows_l: List[np.ndarray] = []
    cols_l: List[np.ndarray] = []
    vals_l: List[np.ndarray] = []
    eq = 0

    w1 = np.sqrt(max(membrane_weight, 1e-6))
    for (r0, c0, r1, c1) in [
        (slice(None), slice(None, -1), slice(None), slice(1, None)),
        (slice(None, -1), slice(None), slice(1, None), slice(None)),
    ]:
        ok = solve_domain[r0, c0] & solve_domain[r1, c1] & (sub_fill[r0, c0] | sub_fill[r1, c1])
        if np.any(ok):
            a = idx_map[r0, c0][ok]
            b = idx_map[r1, c1][ok]
            m = len(a)
            e = np.arange(eq, eq + m, dtype=np.int32)
            rows_l.extend([e, e])
            cols_l.extend([a, b])
            vals_l.extend([np.full(m, -w1), np.full(m, w1)])
            eq += m

    if biharmonic_weight > 0:
        w2 = np.sqrt(biharmonic_weight)
        if ws >= 3:
            ok = solve_domain[:, :-2] & solve_domain[:, 1:-1] & solve_domain[:, 2:] & (
                sub_fill[:, :-2] | sub_fill[:, 1:-1] | sub_fill[:, 2:]
            )
            if np.any(ok):
                a, b, c = idx_map[:, :-2][ok], idx_map[:, 1:-1][ok], idx_map[:, 2:][ok]
                m = len(a)
                e = np.arange(eq, eq + m, dtype=np.int32)
                rows_l.extend([e, e, e])
                cols_l.extend([a, b, c])
                vals_l.extend([np.full(m, w2), np.full(m, -2.0 * w2), np.full(m, w2)])
                eq += m
        if hs >= 3:
            ok = solve_domain[:-2, :] & solve_domain[1:-1, :] & solve_domain[2:, :] & (
                sub_fill[:-2, :] | sub_fill[1:-1, :] | sub_fill[2:, :]
            )
            if np.any(ok):
                a, b, c = idx_map[:-2, :][ok], idx_map[1:-1, :][ok], idx_map[2:, :][ok]
                m = len(a)
                e = np.arange(eq, eq + m, dtype=np.int32)
                rows_l.extend([e, e, e])
                cols_l.extend([a, b, c])
                vals_l.extend([np.full(m, w2), np.full(m, -2.0 * w2), np.full(m, w2)])
                eq += m
        if hs >= 2 and ws >= 2:
            ok = (
                solve_domain[:-1, :-1]
                & solve_domain[:-1, 1:]
                & solve_domain[1:, :-1]
                & solve_domain[1:, 1:]
                & (sub_fill[:-1, :-1] | sub_fill[:-1, 1:] | sub_fill[1:, :-1] | sub_fill[1:, 1:])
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

    unk_idx = np.flatnonzero(~is_known)
    kno_idx = np.flatnonzero(is_known)
    A_uu = (H_mat[unk_idx][:, unk_idx] + sparse.eye(len(unk_idx), format="csc") * 1e-10).tocsc()
    A_uk = H_mat[unk_idx][:, kno_idx]

    # Single LU factorization solved simultaneously for [x, y, z]
    lu = splu(A_uu)
    dom_xyz = np.stack(
        [
            sub_x[solve_domain].astype(np.float64),
            sub_y[solve_domain].astype(np.float64),
            sub_z[solve_domain].astype(np.float64),
        ],
        axis=-1,
    )
    rhs_xyz = -(A_uk @ dom_xyz[kno_idx])
    dom_xyz[unk_idx] = lu.solve(rhs_xyz)

    ox = sub_x.astype(np.float64, copy=True)
    oy = sub_y.astype(np.float64, copy=True)
    oz = sub_z.astype(np.float64, copy=True)
    ox[solve_domain] = dom_xyz[:, 0]
    oy[solve_domain] = dom_xyz[:, 1]
    oz[solve_domain] = dom_xyz[:, 2]
    return ox, oy, oz


def biharmonic_3d_bridge(
    mesh: TifxyzMesh,
    fill_mask: np.ndarray,
    membrane_weight: float = 0.02,
    biharmonic_weight: float = 1.0,
    max_direct_component_cells: int = 2500,
) -> TifxyzMesh:
    """Minimize first and second differences with known coordinates fixed.

    Large components use blended window solves. Boundary tangents are soft.
    """
    if mesh.hidden is not None and np.any(fill_mask & mesh.protected):
        raise ValueError("Fill mask intersects vertices excluded by mask.tif")
    if not np.any(fill_mask):
        return mesh.copy()

    h, w = mesh.shape
    known = mesh.valid & (~fill_mask)
    active = known | fill_mask

    out = mesh.copy()
    out.valid = active.copy()
    out.x = np.where(known, mesh.x, -1.0).astype(np.float32)
    out.y = np.where(known, mesh.y, -1.0).astype(np.float32)
    out.z = np.where(known, mesh.z, -1.0).astype(np.float32)

    comp, n_comp = cc_label(fill_mask)
    slices = find_objects(comp)
    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        r0 = max(0, sl[0].start - 3)
        r1 = min(h, sl[0].stop + 3)
        c0 = max(0, sl[1].start - 3)
        c1 = min(w, sl[1].stop + 3)

        cmask = comp[r0:r1, c0:c1] == cid
        sub_known = known[r0:r1, c0:c1]
        if not np.any(cmask) or not np.any(sub_known):
            continue

        n_unk = int(np.sum(cmask))
        hs, ws = r1 - r0, c1 - c0
        if n_unk <= max_direct_component_cells:
            ox, oy, oz = _solve_biharmonic_subgrid(
                mesh.x[r0:r1, c0:c1],
                mesh.y[r0:r1, c0:c1],
                mesh.z[r0:r1, c0:c1],
                sub_known,
                cmask,
                membrane_weight=membrane_weight,
                biharmonic_weight=biharmonic_weight,
            )
            out.x[r0:r1, c0:c1] = np.where(cmask, ox, out.x[r0:r1, c0:c1]).astype(np.float32)
            out.y[r0:r1, c0:c1] = np.where(cmask, oy, out.y[r0:r1, c0:c1]).astype(np.float32)
            out.z[r0:r1, c0:c1] = np.where(cmask, oz, out.z[r0:r1, c0:c1]).astype(np.float32)
        else:
            # Sub-window large merged stripe/hole networks with 96x96 windows (20-cell raised-cosine overlap)
            # keeping SuperLU N <= ~1500 so 22M-cell whole-scroll solves finish in seconds with flat RAM
            win, ov = 96, 20
            step = win - ov
            acc_x = np.zeros((hs, ws), dtype=np.float32)
            acc_y = np.zeros((hs, ws), dtype=np.float32)
            acc_z = np.zeros((hs, ws), dtype=np.float32)
            acc_w = np.zeros((hs, ws), dtype=np.float32)
            for wr0 in range(0, hs, step):
                wr1 = min(hs, wr0 + win)
                for wc0 in range(0, ws, step):
                    wc1 = min(ws, wc0 + win)
                    w_fill = cmask[wr0:wr1, wc0:wc1]
                    if not np.any(w_fill):
                        continue
                    # Pad window by 3 cells inside component bbox so boundary halo vertices are always visible
                    pr0 = max(0, wr0 - 3)
                    pr1 = min(hs, wr1 + 3)
                    pc0 = max(0, wc0 - 3)
                    pc1 = min(ws, wc1 + 3)
                    p_known = sub_known[pr0:pr1, pc0:pc1]
                    if not np.any(p_known):
                        continue
                    p_fill = cmask[pr0:pr1, pc0:pc1]
                    ox, oy, oz = _solve_biharmonic_subgrid(
                        mesh.x[r0 + pr0 : r0 + pr1, c0 + pc0 : c0 + pc1],
                        mesh.y[r0 + pr0 : r0 + pr1, c0 + pc0 : c0 + pc1],
                        mesh.z[r0 + pr0 : r0 + pr1, c0 + pc0 : c0 + pc1],
                        p_known,
                        p_fill,
                        membrane_weight=membrane_weight,
                        biharmonic_weight=biharmonic_weight,
                    )
                    ir0, ir1 = wr0 - pr0, (wr0 - pr0) + (wr1 - wr0)
                    ic0, ic1 = wc0 - pc0, (wc0 - pc0) + (wc1 - wc0)
                    wy = np.ones(wr1 - wr0, dtype=np.float32)
                    wx = np.ones(wc1 - wc0, dtype=np.float32)
                    rl = min(ov, (wr1 - wr0) // 2)
                    cl = min(ov, (wc1 - wc0) // 2)
                    if rl > 0:
                        ramp_r = (0.5 - 0.5 * np.cos(np.pi * (np.arange(rl, dtype=np.float32) + 0.5) / rl)).astype(np.float32)
                        if wr0 > 0:
                            wy[:rl] *= ramp_r
                        if wr1 < hs:
                            wy[-rl:] *= ramp_r[::-1]
                    if cl > 0:
                        ramp_c = (0.5 - 0.5 * np.cos(np.pi * (np.arange(cl, dtype=np.float32) + 0.5) / cl)).astype(np.float32)
                        if wc0 > 0:
                            wx[:cl] *= ramp_c
                        if wc1 < ws:
                            wx[-cl:] *= ramp_c[::-1]
                    w2d = (wy[:, None] * wx[None, :]) * w_fill.astype(np.float32)
                    acc_x[wr0:wr1, wc0:wc1] += w2d * ox[ir0:ir1, ic0:ic1].astype(np.float32)
                    acc_y[wr0:wr1, wc0:wc1] += w2d * oy[ir0:ir1, ic0:ic1].astype(np.float32)
                    acc_z[wr0:wr1, wc0:wc1] += w2d * oz[ir0:ir1, ic0:ic1].astype(np.float32)
                    acc_w[wr0:wr1, wc0:wc1] += w2d
            hit = cmask & (acc_w > 0)
            den = np.where(hit, acc_w, 1.0)
            out.x[r0:r1, c0:c1] = np.where(hit, acc_x / den, out.x[r0:r1, c0:c1]).astype(np.float32)
            out.y[r0:r1, c0:c1] = np.where(hit, acc_y / den, out.y[r0:r1, c0:c1]).astype(np.float32)
            out.z[r0:r1, c0:c1] = np.where(hit, acc_z / den, out.z[r0:r1, c0:c1]).astype(np.float32)

    out.x = np.where(out.valid, out.x, -1.0).astype(np.float32)
    out.y = np.where(out.valid, out.y, -1.0).astype(np.float32)
    out.z = np.where(out.valid, out.z, -1.0).astype(np.float32)
    for axis in (out.x, out.y, out.z):
        if np.any(out.valid & (~np.isfinite(axis) | (axis < 0))):
            raise ValueError("Unanchored or invalid bridge. Inspect the requested fill region.")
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
    """Inpaint invalid holes/stripes via discrete biharmonic bridging followed by CT-guided global MRF snapping."""
    t0 = time.perf_counter()
    cfg = config or RepairConfig()

    target_mask = (
        fill_mask.astype(bool)
        if fill_mask is not None
        else find_fillable_holes(mesh.valid, max_hole_radius_cells=cfg.max_hole_radius_cells)
    )
    if mesh.hidden is not None:
        target_mask &= ~mesh.protected
    if not np.any(target_mask):
        return RepairResult(
            mesh=mesh.copy(),
            repaired_mask=target_mask,
            bridge_mesh=mesh.copy(),
            runtime_sec=time.perf_counter() - t0,
            stats={"repaired_cells": 0, "ct_snapped": 0, "vetoed_moves": 0},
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
            stats={"repaired_cells": int(np.sum(target_mask)), "ct_snapped": 0, "vetoed_moves": 0, "runtime_sec": dt},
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
        vetoed_moves = snap_res.stats["vetoed_moves"]
    else:
        vetoed_moves = 0
        # Restrict CT snapping to tight per-cluster ROIs around filled holes while anchoring valid boundary rings
        pad = max(2, cfg.anchor_ring_cells + 2)
        ring = binary_dilation(target_mask, iterations=pad) & bridge.valid
        roi_comp, _ = cc_label(ring)
        roi_slices = find_objects(roi_comp)
        out_mesh = bridge.copy()
        for cid, sl in enumerate(roi_slices, start=1):
            if sl is None:
                continue
            r0, r1 = sl[0].start, sl[0].stop
            c0, c1 = sl[1].start, sl[1].stop
            cluster_fill = target_mask[r0:r1, c0:c1] & (roi_comp[r0:r1, c0:c1] == cid)
            if not np.any(cluster_fill):
                continue
            sub_bridge = bridge.crop(r0, r1, c0, c1)
            sub_all_fill = target_mask[r0:r1, c0:c1]
            # Anchor only genuine originally known vertices (never other nearby holes)
            fixed_mask = sub_bridge.valid & (~sub_all_fill)
            snap_res = snap_surface_global(
                sub_bridge,
                volume,
                config=cfg.snap_config,
                neighbor_meshes=neighbor_meshes,
                fixed_mask=fixed_mask,
                fixed_offsets=np.zeros(sub_bridge.shape, dtype=np.float64),
                surface_pred_volume=surface_pred_volume,
            )
            vetoed_moves += int(np.count_nonzero(snap_res.vetoed_mask & cluster_fill))
            out_mesh.x[r0:r1, c0:c1] = np.where(cluster_fill, snap_res.mesh.x, out_mesh.x[r0:r1, c0:c1])
            out_mesh.y[r0:r1, c0:c1] = np.where(cluster_fill, snap_res.mesh.y, out_mesh.y[r0:r1, c0:c1])
            out_mesh.z[r0:r1, c0:c1] = np.where(cluster_fill, snap_res.mesh.z, out_mesh.z[r0:r1, c0:c1])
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
            "vetoed_moves": vetoed_moves,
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

    Combines two geometric heuristics:
      1. Out-of-plane normal-step residual: |(p_neighbor - p) . n| exceeding `normal_step_threshold_vx`
         (a smooth papyrus sheet moves tangentially, whereas a sheet switch exhibits an abrupt jump
         along the surface normal!), and
      2. Adjacent-winding collision: vertices within `min_neighbor_dist_vx` of neighbor vertices or faces
         (directly targeting Issue #3060 / #3076).
    """
    h, w = mesh.shape
    pts = mesh.xyz.astype(np.float64)
    normals_local, n_valid = compute_normals(mesh, smooth_sigma=1.0)
    normals_wide, _ = compute_normals(mesh, smooth_sigma=2.5)
    suspects = np.zeros((h, w), dtype=bool)

    # Adapt threshold gently on very coarse UV grids (e.g. ~20-30 vx spacing) so smooth wrap curvature is not flagged
    spacing = mesh.median_grid_spacing() if np.any(mesh.valid) else 1.0
    eff_thr = max(float(normal_step_threshold_vx), 0.22 * spacing)
    local_thr = 0.70 * eff_thr

    # 1. Dual-scale normal-direction step jumps between 4-neighbors (requires abrupt local cliff, not wide smooth fold)
    if w >= 2:
        ok = n_valid[:, :-1] & n_valid[:, 1:]
        diff = pts[:, 1:] - pts[:, :-1]
        nw_avg = 0.5 * (normals_wide[:, :-1] + normals_wide[:, 1:])
        nw_avg /= np.maximum(np.linalg.norm(nw_avg, axis=-1, keepdims=True), 1e-8)
        nl_avg = 0.5 * (normals_local[:, :-1] + normals_local[:, 1:])
        nl_avg /= np.maximum(np.linalg.norm(nl_avg, axis=-1, keepdims=True), 1e-8)
        jw = np.abs(np.sum(diff * nw_avg, axis=-1))
        jl = np.abs(np.sum(diff * nl_avg, axis=-1))
        jump = ok & (jw > eff_thr) & (jl > local_thr)
        suspects[:, :-1] |= jump
        suspects[:, 1:] |= jump

    if h >= 2:
        ok = n_valid[:-1, :] & n_valid[1:, :]
        diff = pts[1:, :] - pts[:-1, :]
        nw_avg = 0.5 * (normals_wide[:-1, :] + normals_wide[1:, :])
        nw_avg /= np.maximum(np.linalg.norm(nw_avg, axis=-1, keepdims=True), 1e-8)
        nl_avg = 0.5 * (normals_local[:-1, :] + normals_local[1:, :])
        nl_avg /= np.maximum(np.linalg.norm(nl_avg, axis=-1, keepdims=True), 1e-8)
        jw = np.abs(np.sum(diff * nw_avg, axis=-1))
        jl = np.abs(np.sum(diff * nl_avg, axis=-1))
        jump = ok & (jw > eff_thr) & (jl > local_thr)
        suspects[:-1, :] |= jump
        suspects[1:, :] |= jump

    # 2. Adjacent-winding collision check (e.g. w045/w046 overlap in Issue #3060)
    if neighbor_meshes and np.any(mesh.valid):
        d = neighbor_distances(pts[mesh.valid], neighbor_meshes, min_neighbor_dist_vx)
        suspects[mesh.valid] |= d < min_neighbor_dist_vx

    return suspects & mesh.valid


def detect_and_fix_sheet_switches(
    mesh: TifxyzMesh,
    volume: Optional[OmeZarrVolume] = None,
    config: Optional[RepairConfig] = None,
    neighbor_meshes: Optional[Sequence[TifxyzMesh]] = None,
    surface_pred_volume: Optional[OmeZarrVolume] = None,
    tile_config: Optional[object] = None,
    *,
    propose_repair: bool = False,
) -> RepairResult:
    """Flag possible switches without changing geometry by default.

    Set propose_repair=True for experimental edits to small interior patches.
    A smooth transition can still connect distinct windings. Never use the
    absence of new flags to validate a proposed correction.
    """
    started = time.perf_counter()
    cfg = config or RepairConfig()
    if propose_repair and cfg.use_ct_snap and volume is None:
        raise ValueError("CT repair proposals require a volume")
    suspects = detect_sheet_switch_suspects(
        mesh,
        normal_step_threshold_vx=cfg.normal_step_jump_threshold_vx,
        neighbor_meshes=neighbor_meshes,
        min_neighbor_dist_vx=cfg.min_neighbor_winding_dist_vx,
    )

    # Group nearby flags before reporting counts or making any proposal.
    excised = binary_dilation(suspects, iterations=1) & mesh.valid
    comp, count = cc_label(excised)

    def unchanged() -> RepairResult:
        return RepairResult(
            mesh=mesh.copy(),
            repaired_mask=np.zeros_like(suspects),
            bridge_mesh=mesh.copy(),
            runtime_sec=time.perf_counter() - started,
            stats={"repaired_cells": 0, "suspect_cells": int(suspects.sum()),
                   "suspect_components": int(count), "proposed_components": 0,
                   "skipped_components": int(count)},
            suspect_mask=suspects,
        )

    if not propose_repair or not np.any(suspects):
        return unchanged()

    slices = find_objects(comp)
    clean_excise = np.zeros_like(excised)
    kept = 0
    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        # Never smooth a transition that continues beyond the observed grid.
        # Require a complete one-cell ring of valid anchors around the patch.
        if any(axis.start == 0 or axis.stop == size for axis, size in zip(sl, mesh.shape)):
            continue
        r0, r1 = sl[0].start - 1, sl[0].stop + 1
        c0, c1 = sl[1].start - 1, sl[1].stop + 1
        candidate = binary_fill_holes(comp[r0:r1, c0:c1] == cid)
        ring = binary_dilation(candidate, structure=np.ones((3, 3), dtype=bool))
        if not np.all(mesh.valid[r0:r1, c0:c1][ring]):
            continue
        if int(np.sum(candidate)) <= cfg.max_switch_patch_cells:
            clean_excise[r0:r1, c0:c1] |= candidate
            kept += 1

    if not np.any(clean_excise):
        return unchanged()

    masked_mesh = mesh.copy()
    masked_mesh.valid = mesh.valid & (~clean_excise)
    if tile_config is not None:
        from .tiled import inpaint_holes_tiled

        res = inpaint_holes_tiled(
            masked_mesh,
            volume,
            config=cfg,
            tile_config=tile_config,  # type: ignore[arg-type]
            fill_mask=clean_excise,
            neighbor_meshes=neighbor_meshes,
            surface_pred_volume=surface_pred_volume,
            snap_whole_mesh=False,
        )
    else:
        res = inpaint_holes_ct_guided(
            masked_mesh,
            volume,
            config=cfg,
            fill_mask=clean_excise,
            neighbor_meshes=neighbor_meshes,
            surface_pred_volume=surface_pred_volume,
            snap_whole_mesh=False,
        )
    res.suspect_mask = suspects
    res.stats.update(suspect_cells=int(suspects.sum()), suspect_components=int(count),
                     proposed_components=kept, skipped_components=int(count) - kept)
    res.runtime_sec = time.perf_counter() - started
    return res
