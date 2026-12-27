"""Overlapping tiled whole-scroll processing with raised-cosine overlap blending for low-RAM CPU execution."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .intersections import veto_crossings
from .omezarr import OmeZarrVolume
from .repair import RepairConfig, RepairResult, biharmonic_3d_bridge, find_fillable_holes, inpaint_holes_ct_guided
from .solver import SnapConfig, SnapResult, snap_surface_global
from .tifxyz_io import TifxyzMesh


@dataclass
class TileConfig:
    """Tiling settings for whole-scroll tifxyz grids (e.g. 2376x9268 or 10000x10000)."""

    tile_size: int = 96
    overlap: int = 16
    evict_cache_between_tiles: bool = True
    max_cache_chunks_per_tile: int = 96

    def __post_init__(self):
        if self.tile_size < 3 or not 0 <= self.overlap < self.tile_size:
            raise ValueError("Need tile_size >= 3 and 0 <= overlap < tile_size")


def _tile_ranges(length: int, tile_size: int, overlap: int) -> List[Tuple[int, int]]:
    """Generate covering [start, end) ranges with guaranteed overlap and clean tail alignment."""
    if length <= tile_size:
        return [(0, length)]
    step = tile_size - overlap
    n = int(np.ceil((length - tile_size) / step))
    starts = np.linspace(0, length - tile_size, n + 1, dtype=int)
    return [(int(i), int(i + tile_size)) for i in starts]


def _tile_blend_weights_1d(length: int, start: int, end: int, full_len: int, overlap: int) -> np.ndarray:
    """Raised-cosine (Hann) feather weights on interior tile seams; 1.0 on global mesh boundaries."""
    w = np.ones(length, dtype=np.float64)
    if overlap <= 0:
        return w
    ramp_len = min(overlap, length // 2)
    if ramp_len <= 0:
        return w
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ramp_len, dtype=np.float64) + 0.5) / ramp_len)
    if start > 0:
        w[:ramp_len] *= ramp
    if end < full_len:
        w[-ramp_len:] *= ramp[::-1]
    return np.maximum(w, 1e-4)


def snap_surface_tiled(
    mesh: TifxyzMesh,
    volume: OmeZarrVolume,
    config: Optional[SnapConfig] = None,
    tile_config: Optional[TileConfig] = None,
    neighbor_meshes: Optional[Sequence[TifxyzMesh]] = None,
    surface_pred_volume: Optional[OmeZarrVolume] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> SnapResult:
    """Run CT (or Hybrid CT + Neural) snapping across an entire full-scroll tifxyz mesh.

    Processes overlapping UV tiles sequentially, blends tile displacements with raised-cosine
    feathering across overlap bands (reducing seams), and optionally evicts
    in-memory OME-Zarr chunks between tiles to bound the decoded chunk cache.
    """
    t0 = time.perf_counter()
    cfg = config or SnapConfig()
    tcfg = tile_config or TileConfig()

    h, w = mesh.shape
    if h <= tcfg.tile_size and w <= tcfg.tile_size:
        return snap_surface_global(
            mesh,
            volume,
            config=cfg,
            neighbor_meshes=neighbor_meshes,
            surface_pred_volume=surface_pred_volume,
        )

    r_ranges = _tile_ranges(h, tcfg.tile_size, tcfg.overlap)
    c_ranges = _tile_ranges(w, tcfg.tile_size, tcfg.overlap)
    total_tiles = len(r_ranges) * len(c_ranges)

    acc_dx = np.zeros((h, w), dtype=np.float32)
    acc_dy = np.zeros((h, w), dtype=np.float32)
    acc_dz = np.zeros((h, w), dtype=np.float32)
    acc_off = np.zeros((h, w), dtype=np.float32)
    acc_doff = np.zeros((h, w), dtype=np.float32)
    acc_conf = np.zeros((h, w), dtype=np.float32)
    acc_nx = np.zeros((h, w), dtype=np.float32)
    acc_ny = np.zeros((h, w), dtype=np.float32)
    acc_nz = np.zeros((h, w), dtype=np.float32)
    acc_w = np.zeros((h, w), dtype=np.float32)

    vetoed = np.zeros(mesh.shape, dtype=bool)
    tiles_processed = 0
    tiles_skipped = 0
    idx = 0

    for r0, r1 in r_ranges:
        wr = _tile_blend_weights_1d(r1 - r0, r0, r1, h, tcfg.overlap)
        for c0, c1 in c_ranges:
            idx += 1
            sub_valid = mesh.valid[r0:r1, c0:c1]
            if int(np.sum(sub_valid)) < 9:
                tiles_skipped += 1
                continue

            sub = mesh.crop(r0, r1, c0, c1)
            if tcfg.evict_cache_between_tiles:
                volume.trim_cache(tcfg.max_cache_chunks_per_tile)
                if surface_pred_volume is not None:
                    surface_pred_volume.trim_cache(tcfg.max_cache_chunks_per_tile)

            res = snap_surface_global(
                sub,
                volume,
                config=cfg,
                neighbor_meshes=neighbor_meshes,
                surface_pred_volume=surface_pred_volume,
            )

            wc = _tile_blend_weights_1d(c1 - c0, c0, c1, w, tcfg.overlap)
            w2d = (wr[:, None] * wc[None, :]) * sub.valid.astype(np.float64)

            dx = (res.mesh.x - sub.x).astype(np.float64)
            dy = (res.mesh.y - sub.y).astype(np.float64)
            dz = (res.mesh.z - sub.z).astype(np.float64)

            vetoed[r0:r1, c0:c1] |= res.vetoed_mask
            acc_dx[r0:r1, c0:c1] += w2d * dx
            acc_dy[r0:r1, c0:c1] += w2d * dy
            acc_dz[r0:r1, c0:c1] += w2d * dz
            acc_off[r0:r1, c0:c1] += w2d * res.offsets_vx
            acc_doff[r0:r1, c0:c1] += w2d * res.discrete_offsets_vx
            acc_conf[r0:r1, c0:c1] += w2d * res.confidence
            acc_nx[r0:r1, c0:c1] += w2d * res.normals[..., 0]
            acc_ny[r0:r1, c0:c1] += w2d * res.normals[..., 1]
            acc_nz[r0:r1, c0:c1] += w2d * res.normals[..., 2]
            acc_w[r0:r1, c0:c1] += w2d
            tiles_processed += 1

            if progress_cb is not None:
                progress_cb(idx, total_tiles, f"tile [{r0}:{r1}, {c0}:{c1}]")

    covered = mesh.valid & (acc_w > 0)
    denom = np.where(covered, acc_w, 1.0)
    out_mesh = mesh.copy()
    out_mesh.x = np.where(covered, mesh.x + acc_dx / denom, np.where(mesh.valid, mesh.x, -1.0)).astype(np.float32)
    out_mesh.y = np.where(covered, mesh.y + acc_dy / denom, np.where(mesh.valid, mesh.y, -1.0)).astype(np.float32)
    out_mesh.z = np.where(covered, mesh.z + acc_dz / denom, np.where(mesh.valid, mesh.z, -1.0)).astype(np.float32)
    blocked = veto_crossings(mesh, out_mesh, neighbor_meshes)
    vetoed |= blocked
    acc_off[blocked] = 0.
    acc_doff[blocked] = 0.
    out_mesh.name = f"{mesh.name}_sheetsnap_tiled"
    out_mesh.update_metadata()

    offsets_vx = np.where(covered, acc_off / denom, 0.0)
    discrete_offsets_vx = np.where(covered, acc_doff / denom, 0.0)
    confidence = np.where(covered, acc_conf / denom, 0.0).astype(np.float32)
    normals = np.stack([acc_nx / denom, acc_ny / denom, acc_nz / denom], axis=-1)
    n_len = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.where(covered[..., None], np.divide(normals, np.maximum(n_len, 1e-8)), 0.0)

    dt = time.perf_counter() - t0
    abs_d = np.abs(offsets_vx[covered]) if np.any(covered) else np.array([0.0])
    stats: Dict[str, float] = {
        "n_valid_vertices": int(np.sum(covered)),
        "tiles_total": int(total_tiles),
        "vetoed_moves": int(vetoed.sum()),
        "post_blend_vetoes": int(blocked.sum()),
        "tiles_processed": int(tiles_processed),
        "tiles_skipped": int(tiles_skipped),
        "tile_size": int(tcfg.tile_size),
        "overlap": int(tcfg.overlap),
        "mean_abs_disp_vx": float(np.mean(abs_d)),
        "median_abs_disp_vx": float(np.median(abs_d)),
        "p95_abs_disp_vx": float(np.percentile(abs_d, 95)),
        "max_abs_disp_vx": float(np.max(abs_d)),
        "mean_confidence": float(np.mean(confidence[covered])) if np.any(covered) else 0.0,
        "chunks_fetched": int(volume.chunks_fetched),
        "runtime_sec": float(dt),
    }

    return SnapResult(
        mesh=out_mesh,
        offsets_vx=offsets_vx,
        discrete_offsets_vx=discrete_offsets_vx,
        confidence=confidence,
        normals=normals,
        runtime_sec=dt,
        stats=stats,
        vetoed_mask=vetoed,
    )


def inpaint_holes_tiled(
    mesh: TifxyzMesh,
    volume: Optional[OmeZarrVolume],
    config: Optional[RepairConfig] = None,
    tile_config: Optional[TileConfig] = None,
    fill_mask: Optional[np.ndarray] = None,
    neighbor_meshes: Optional[Sequence[TifxyzMesh]] = None,
    surface_pred_volume: Optional[OmeZarrVolume] = None,
    snap_whole_mesh: bool = False,
) -> RepairResult:
    """Whole-scroll tiled CT-guided biharmonic hole/stripe inpainting.

    Detects fillable holes/stripes globally across the full mesh, bridges each connected hole
    component via localized discrete biharmonic solves, and CT-snaps repaired regions per tile with
    bounded memory.
    """
    t0 = time.perf_counter()
    cfg = config or RepairConfig()
    tcfg = tile_config or TileConfig()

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
            stats={"repaired_cells": 0, "ct_snapped": 0, "vetoed_moves": 0, "tiles_repaired": 0},
        )

    h, w = mesh.shape
    if h <= tcfg.tile_size and w <= tcfg.tile_size:
        return inpaint_holes_ct_guided(
            mesh,
            volume,
            config=cfg,
            fill_mask=target_mask,
            neighbor_meshes=neighbor_meshes,
            surface_pred_volume=surface_pred_volume,
            snap_whole_mesh=snap_whole_mesh,
        )

    # 1. Global discrete biharmonic bridge across the sparse halo of holes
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
        snap_res = snap_surface_tiled(
            bridge,
            volume,
            config=cfg.snap_config,
            tile_config=tcfg,
            neighbor_meshes=neighbor_meshes,
            surface_pred_volume=surface_pred_volume,
        )
        out_mesh = snap_res.mesh
        vetoed_moves = snap_res.stats["vetoed_moves"]
        tiles_repaired = int(snap_res.stats.get("tiles_processed", 1))
        post_blend_vetoes = snap_res.stats.get("post_blend_vetoes", 0)
    else:
        # 2. Tiled CT snapping restricted only to tiles containing repaired hole cells
        r_ranges = _tile_ranges(h, tcfg.tile_size, tcfg.overlap)
        c_ranges = _tile_ranges(w, tcfg.tile_size, tcfg.overlap)
        acc_dx = np.zeros((h, w), dtype=np.float32)
        acc_dy = np.zeros((h, w), dtype=np.float32)
        acc_dz = np.zeros((h, w), dtype=np.float32)
        acc_w = np.zeros((h, w), dtype=np.float32)
        vetoed = np.zeros(mesh.shape, dtype=bool)
        tiles_repaired = 0

        for r0, r1 in r_ranges:
            wr = _tile_blend_weights_1d(r1 - r0, r0, r1, h, tcfg.overlap)
            for c0, c1 in c_ranges:
                sub_fill = target_mask[r0:r1, c0:c1]
                if not np.any(sub_fill):
                    continue
                sub_bridge = bridge.crop(r0, r1, c0, c1)
                fixed_mask = sub_bridge.valid & (~sub_fill)
                if tcfg.evict_cache_between_tiles:
                    volume.trim_cache(tcfg.max_cache_chunks_per_tile)
                    if surface_pred_volume is not None:
                        surface_pred_volume.trim_cache(tcfg.max_cache_chunks_per_tile)

                sres = snap_surface_global(
                    sub_bridge,
                    volume,
                    config=cfg.snap_config,
                    neighbor_meshes=neighbor_meshes,
                    fixed_mask=fixed_mask,
                    fixed_offsets=np.zeros(sub_bridge.shape, dtype=np.float64),
                    surface_pred_volume=surface_pred_volume,
                )
                wc = _tile_blend_weights_1d(c1 - c0, c0, c1, w, tcfg.overlap)
                w2d = (wr[:, None] * wc[None, :]) * sub_fill.astype(np.float64)
                vetoed[r0:r1, c0:c1] |= sres.vetoed_mask & sub_fill
                acc_dx[r0:r1, c0:c1] += w2d * (sres.mesh.x - sub_bridge.x).astype(np.float64)
                acc_dy[r0:r1, c0:c1] += w2d * (sres.mesh.y - sub_bridge.y).astype(np.float64)
                acc_dz[r0:r1, c0:c1] += w2d * (sres.mesh.z - sub_bridge.z).astype(np.float64)
                acc_w[r0:r1, c0:c1] += w2d
                tiles_repaired += 1

        out_mesh = bridge.copy()
        upd = target_mask & (acc_w > 0)
        denom = np.where(upd, acc_w, 1.0)
        out_mesh.x = np.where(upd, bridge.x + acc_dx / denom, bridge.x).astype(np.float32)
        out_mesh.y = np.where(upd, bridge.y + acc_dy / denom, bridge.y).astype(np.float32)
        out_mesh.z = np.where(upd, bridge.z + acc_dz / denom, bridge.z).astype(np.float32)
        blocked = veto_crossings(bridge, out_mesh, neighbor_meshes)
        post_blend_vetoes = int(blocked.sum())
        vetoed_moves = int(np.count_nonzero(vetoed | blocked))
        out_mesh.name = f"{mesh.name}_inpainted_tiled"
        out_mesh.update_metadata()

    dt = time.perf_counter() - t0
    shift = np.linalg.norm(out_mesh.xyz[target_mask] - bridge.xyz[target_mask], axis=-1)
    return RepairResult(
        mesh=out_mesh,
        repaired_mask=target_mask,
        bridge_mesh=bridge,
        runtime_sec=dt,
        stats={
            "repaired_cells": int(np.sum(target_mask)),
            "ct_snapped": 1,
            "vetoed_moves": vetoed_moves,
            "post_blend_vetoes": post_blend_vetoes,
            "tiles_repaired": int(tiles_repaired),
            "mean_ct_correction_over_bridge_vx": float(np.mean(shift)),
            "max_ct_correction_over_bridge_vx": float(np.max(shift)),
            "runtime_sec": float(dt),
        },
    )
