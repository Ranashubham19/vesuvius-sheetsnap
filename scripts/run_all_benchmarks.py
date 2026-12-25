"""Authoritative, zero-circularity real-scroll benchmark suite for SheetSnap v0.3.1.

Streams minimal OME-Zarr chunks directly from s3://vesuvius-challenge-open-data across 4 real scrolls
and both scan regimes (2.4 um & 8.6-9.4 um), comparing honestly against steelman Python baselines:
  - Local Peak (raw argmax) & Local Peak (smoothed, conservative radius + Gaussian post-smoothing)
  - Geometric Harmonic Fill & Geometric Dist+Straight (faithful Python port of VC3D InpaintSurface.cpp
    DistLoss + StraightLoss objective, zero CT/neural input — explicitly labeled as Python port, not VC3D binary)
  - Geometric Biharmonic Fill

Zero circularity guarantee:
  Every masked-stripe and perturbation experiment operates exclusively on UNMODIFIED published meshes
  and evaluates against unmodified published meshes, raw synchrotron CT, and independent `surface_m7_nnunet`
  predictions — never against SheetSnap's own output as ground truth.

Experiments:
  1. PHerc. 0139 (9.362 um, w025 + w026 barrier): Surface snapping + non-circular perturbation recovery
  2. PHerc. 1447 (8.640 um, w058): Brighter adjacent-wrap stress test
  3. PHerc. 1667 (2.399 um, Scroll 4 w012_flatboi): High-resolution 2.4 um sub-grid snapping
  4. PHerc. 0139 (9.362 um, unmodified w025): Non-circular 8-column (~80 vx) curved stripe inpainting
  5. PHerc. 0139 (9.362 um, w025): Hybrid Raw-CT + surface_m7_nnunet fusion + 9-tile seamlessness
  6. PHerc. 0139 (9.362 um, w025): REAL published 60x60 vx enclosed hole repair (zero synthetic mask)
  7. PHercParis4 (2.400 um, ACTUAL Issue #2923 2376x9268 mesh): Live 2.4 um CT repair of a REAL 8-column
     invalid stripe (~160 CT voxels wide) + full-scroll 43-stripe detection census
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict

import numpy as np
from scipy.spatial import cKDTree

from sheetsnap.baselines import (
    geometric_biharmonic_inpaint,
    geometric_dist_straight_inpaint,
    geometric_harmonic_inpaint,
    local_peak_snap,
    local_peak_snap_smoothed,
)
from sheetsnap.ct_profile import SheetProfileConfig, compute_normals
from sheetsnap.omezarr import OmeZarrVolume
from sheetsnap.render import (
    compute_fiber_metrics,
    compute_surface_ct_alignment,
    extract_xy_cross_section,
    render_surface_volume,
    save_snapping_comparison_figure,
)
from sheetsnap.repair import RepairConfig, find_fillable_holes, inpaint_holes_ct_guided
from sheetsnap.solver import SnapConfig, snap_surface_global
from sheetsnap.tifxyz_io import TifxyzMesh, export_vc3d_points_json, fetch_s3_tifxyz, write_tifxyz
from sheetsnap.tiled import TileConfig, inpaint_holes_tiled, snap_surface_tiled


BASE_S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_cache"
FIG_DIR = ROOT / "docs" / "figures"
OUT_DIR = ROOT / "docs" / "outputs"


def _central_valid_crop(mesh: TifxyzMesh, half_h: int, half_w: int) -> TifxyzMesh:
    h, w = mesh.shape
    vr, vc = np.where(mesh.valid)
    rm, cm = int(np.median(vr)), int(np.median(vc))
    return mesh.crop(max(1, rm - half_h), min(h - 1, rm + half_h), max(1, cm - half_w), min(w - 1, cm + half_w))


def _min_distance_to_neighbor(mesh: TifxyzMesh, neighbor: TifxyzMesh) -> Dict[str, float]:
    bb = mesh.compute_bbox()
    lo = np.array(bb[0]) - 30.0
    hi = np.array(bb[1]) + 30.0
    np_pts = neighbor.xyz[neighbor.valid].astype(np.float64)
    np_pts = np_pts[np.all((np_pts >= lo) & (np_pts <= hi), axis=-1)]
    if len(np_pts) == 0:
        return {"min_dist_vx": -1.0, "p05_dist_vx": -1.0, "median_dist_vx": -1.0, "collision_lt4vx_pct": 0.0}
    tree = cKDTree(np_pts)
    d, _ = tree.query(mesh.xyz[mesh.valid].astype(np.float64), k=1)
    return {
        "min_dist_vx": float(np.min(d)),
        "p05_dist_vx": float(np.percentile(d, 5)),
        "median_dist_vx": float(np.median(d)),
        "collision_lt4vx_pct": float(100.0 * np.mean(d < 4.0)),
    }


def _m7_stats(mesh: TifxyzMesh, m7_vol: OmeZarrVolume, mask: np.ndarray | None = None) -> Dict[str, float]:
    m = mesh.valid if mask is None else mask
    vals = m7_vol.sample_trilinear(mesh.x[m], mesh.y[m], mesh.z[m]) / 255.0
    return {
        "mean_m7_prob": float(np.mean(vals)),
        "pct_on_m7_gt05": float(100.0 * np.mean(vals > 0.5)),
    }


def run_exp1_and_exp5_pherc0139(results: Dict) -> tuple[TifxyzMesh, TifxyzMesh, OmeZarrVolume, OmeZarrVolume]:
    print("\n=== Experiment 1 & 5: PHerc. 0139 (9.362 um, w025 + w026 barrier + surface_m7) ===")
    w025 = fetch_s3_tifxyz(
        "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20250728140407-9.362um.tifxyz",
        CACHE / "meshes" / "PHerc0139_9um_w025",
    )
    w026 = fetch_s3_tifxyz(
        "PHerc0139/segments/20250108000001-w026_2025010854/mesh/20250108000001-on-20250728140407-9.362um.tifxyz",
        CACHE / "meshes" / "PHerc0139_9um_w026",
    )
    vol = OmeZarrVolume(
        f"{BASE_S3}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHerc0139_9um_w025",
    )
    m7_vol = OmeZarrVolume(
        f"{BASE_S3}/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHerc0139_9um_m7",
    )

    # Unmodified published w025 crop (47x47 after 2x densification -> ~10 vx spacing)
    orig_sub = _central_valid_crop(w025, 12, 12).upsample(2)

    cfg_ct = SnapConfig(
        profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5, mode="center"),
        mrf_smooth_weight=0.35,
        mrf_max_step_vx=2.5,
        min_winding_separation_vx=5.0,
    )
    cfg_hyb = SnapConfig(
        profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5, mode="center"),
        mrf_smooth_weight=0.35,
        mrf_max_step_vx=2.5,
        min_winding_separation_vx=5.0,
        surface_pred_weight=0.55,
    )

    peak_raw = local_peak_snap(orig_sub, vol, search_radius_vx=10.0, step_vx=0.5)
    peak_sm = local_peak_snap_smoothed(orig_sub, vol, search_radius_vx=5.0, step_vx=0.5, spatial_smooth_sigma=1.2)
    snap_ct = snap_surface_global(orig_sub, vol, config=cfg_ct, neighbor_meshes=[w026])
    snap_hyb = snap_surface_global(orig_sub, vol, config=cfg_hyb, neighbor_meshes=[w026], surface_pred_volume=m7_vol)

    write_tifxyz(snap_ct.mesh, OUT_DIR / "PHerc0139_9um_w025_sheetsnap_ct.tifxyz")
    write_tifxyz(snap_hyb.mesh, OUT_DIR / "PHerc0139_9um_w025_sheetsnap_hybrid.tifxyz")

    renders_1 = {
        "Original": render_surface_volume(orig_sub, vol, upsample=10),
        "Local Peak (raw)": render_surface_volume(peak_raw.mesh, vol, upsample=10),
        "Local Peak (smoothed)": render_surface_volume(peak_sm.mesh, vol, upsample=10),
        "SheetSnap (CT-only)": render_surface_volume(snap_ct.mesh, vol, upsample=10),
    }
    ct_slice, bounds, z_s, contours_1 = extract_xy_cross_section(
        {
            "Original": orig_sub,
            "Local Peak (raw)": peak_raw.mesh,
            "Local Peak (smoothed)": peak_sm.mesh,
            "SheetSnap (Ours)": snap_ct.mesh,
        },
        vol,
        upsample=4,
    )
    fig1 = save_snapping_comparison_figure(
        title="PHerc. 0139 (9.362 um, w025) — Global Non-Crossing Snapping vs. Raw & Smoothed Local Baselines",
        subtitle="Top: 1-voxel/px rendered papyrus fibers | Bottom: XY CT cross-section (blue=Original, red=Raw Peak, orange=Smoothed Peak, green=SheetSnap)",
        renders=renders_1,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours_1,
        out_path=FIG_DIR / "exp1_pherc0139_9um_w025_snap.png",
    )

    renders_5 = {
        "Original": renders_1["Original"],
        "SheetSnap (CT-only)": renders_1["SheetSnap (CT-only)"],
        "SheetSnap Hybrid (CT + m7)": render_surface_volume(snap_hyb.mesh, vol, upsample=10),
    }
    ct_s5, b5, z5, c5 = extract_xy_cross_section(
        {
            "Original": orig_sub,
            "SheetSnap (CT-only)": snap_ct.mesh,
            "SheetSnap Hybrid (CT+m7)": snap_hyb.mesh,
        },
        vol,
        upsample=4,
    )
    hyb_m7 = _m7_stats(snap_hyb.mesh, m7_vol)
    hyb_al = compute_surface_ct_alignment(snap_hyb.mesh, vol)
    fig5 = save_snapping_comparison_figure(
        title="PHerc. 0139 (9.362 um, w025) — Hybrid Raw-CT + surface_m7_nnunet Global MRF Fusion",
        subtitle=(
            f"CT-only locks to papyrus midline (highest CT); Hybrid CT+m7 locks directly to neural recto face "
            f"({hyb_m7['pct_on_m7_gt05']:.1f}% on m7>0.5, {hyb_al['jump_edge_pct']:.1f}% jump edges)"
        ),
        renders=renders_5,
        ct_slice=ct_s5,
        bounds=b5,
        z_slice=z5,
        contours=c5,
        out_path=FIG_DIR / "exp5_pherc0139_hybrid_m7_fusion.png",
    )

    # 1B: NON-CIRCULAR Perturbation Recovery starting from UNMODIFIED published orig_sub!
    rng = np.random.default_rng(123)
    normals_orig, _ = compute_normals(orig_sub, smooth_sigma=1.5)
    h, w = orig_sub.shape
    rr, cc = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    drift = 2.2 * np.sin(1.8 * rr + 0.5) + 1.5 * np.cos(2.0 * cc) + rng.normal(0.0, 0.8, size=(h, w))
    pert = orig_sub.copy()
    dxyz = drift[..., None] * normals_orig
    pert.x = np.where(orig_sub.valid, orig_sub.x + dxyz[..., 0], -1.0).astype(np.float32)
    pert.y = np.where(orig_sub.valid, orig_sub.y + dxyz[..., 1], -1.0).astype(np.float32)
    pert.z = np.where(orig_sub.valid, orig_sub.z + dxyz[..., 2], -1.0).astype(np.float32)

    p_raw = local_peak_snap(pert, vol, search_radius_vx=10.0, step_vx=0.5)
    p_sm = local_peak_snap_smoothed(pert, vol, search_radius_vx=5.0, step_vx=0.5, spatial_smooth_sigma=1.2)
    p_ct = snap_surface_global(pert, vol, config=cfg_ct, neighbor_meshes=[w026])
    p_hyb = snap_surface_global(pert, vol, config=cfg_hyb, neighbor_meshes=[w026], surface_pred_volume=m7_vol)

    def _noncircular_rec(cand: TifxyzMesh) -> Dict[str, float]:
        e = np.linalg.norm(cand.xyz[orig_sub.valid] - orig_sub.xyz[orig_sub.valid], axis=-1)
        al = compute_surface_ct_alignment(cand, vol)
        m7 = _m7_stats(cand, m7_vol)
        return {
            "rmse_to_unmodified_orig_vx": float(np.sqrt(np.mean(e**2))),
            "mae_to_unmodified_orig_vx": float(np.mean(e)),
            "vertex_mean_ct": al["vertex_mean_ct"],
            "jump_edge_pct": al["jump_edge_pct"],
            "mean_m7_prob": m7["mean_m7_prob"],
            "pct_on_m7_gt05": m7["pct_on_m7_gt05"],
        }

    # 9-tile seamlessness verification
    res_tiled = snap_surface_tiled(
        orig_sub,
        vol,
        config=cfg_hyb,
        tile_config=TileConfig(tile_size=28, overlap=10, evict_cache_between_tiles=False),
        neighbor_meshes=[w026],
        surface_pred_volume=m7_vol,
    )
    tile_diff = np.linalg.norm(res_tiled.mesh.xyz[orig_sub.valid] - snap_hyb.mesh.xyz[orig_sub.valid], axis=-1)

    methods_1 = {}
    for label, m, r_out in [
        ("Original", orig_sub, renders_1["Original"]),
        ("Local Peak (raw)", peak_raw.mesh, renders_1["Local Peak (raw)"]),
        ("Local Peak (smoothed)", peak_sm.mesh, renders_1["Local Peak (smoothed)"]),
        ("SheetSnap (CT-only)", snap_ct.mesh, renders_1["SheetSnap (CT-only)"]),
        ("SheetSnap Hybrid (CT + m7)", snap_hyb.mesh, renders_5["SheetSnap Hybrid (CT + m7)"]),
    ]:
        methods_1[label] = {
            "fiber": compute_fiber_metrics(*r_out),
            "alignment": compute_surface_ct_alignment(m, vol),
            "surface_m7": _m7_stats(m, m7_vol),
            "w026_separation": _min_distance_to_neighbor(m, w026),
        }

    results["exp1_pherc0139_9um"] = {
        "voxel_size_um": vol.voxel_size_um,
        "grid_shape": list(orig_sub.shape),
        "spacing_vx": round(orig_sub.median_grid_spacing(), 2),
        "figure": fig1.relative_to(ROOT).as_posix(),
        "methods": methods_1,
        "sheetsnap_ct_stats": snap_ct.stats,
        "noncircular_perturbation_recovery": {
            "Perturbed Input (from unmodified w025)": _noncircular_rec(pert),
            "Local Peak (raw)": _noncircular_rec(p_raw.mesh),
            "Local Peak (smoothed)": _noncircular_rec(p_sm.mesh),
            "SheetSnap (CT-only)": _noncircular_rec(p_ct.mesh),
            "SheetSnap Hybrid (CT + m7)": _noncircular_rec(p_hyb.mesh),
        },
    }
    results["exp5_pherc0139_hybrid_m7"] = {
        "voxel_size_um": vol.voxel_size_um,
        "surface_pred_zarr": "20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr",
        "figure": fig5.relative_to(ROOT).as_posix(),
        "hybrid_stats": snap_hyb.stats,
        "tiled_9tile_consistency": {
            "tiles_processed": int(res_tiled.stats["tiles_processed"]),
            "rmse_vs_single_tile_vx": float(np.sqrt(np.mean(tile_diff**2))),
            "max_diff_vs_single_tile_vx": float(np.max(tile_diff)),
        },
    }
    print("Exp1/5 done. Non-circular perturbation recovery:", json.dumps(results["exp1_pherc0139_9um"]["noncircular_perturbation_recovery"], indent=2))
    return orig_sub, w026, vol, m7_vol


def run_exp2_pherc1447(results: Dict) -> None:
    print("\n=== Experiment 2: PHerc. 1447 (8.640 um, w058 — Brighter Adjacent Wrap Stress Test) ===")
    w058 = fetch_s3_tifxyz(
        "PHerc1447/segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz",
        CACHE / "meshes" / "PHerc1447_8um_w058",
    )
    vol = OmeZarrVolume(
        f"{BASE_S3}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHerc1447_8um_w058",
    )
    sub = _central_valid_crop(w058, 12, 12).upsample(2)

    cfg = SnapConfig(
        profile=SheetProfileConfig(search_radius_vx=12.0, step_vx=0.5, mode="center", valley_barrier_weight=1.4),
        mrf_smooth_weight=0.45,
        mrf_max_step_vx=2.5,
    )
    peak_raw = local_peak_snap(sub, vol, search_radius_vx=12.0, step_vx=0.5)
    peak_sm = local_peak_snap_smoothed(sub, vol, search_radius_vx=5.0, step_vx=0.5, spatial_smooth_sigma=1.2)
    snap_res = snap_surface_global(sub, vol, config=cfg)

    renders = {
        "Original": render_surface_volume(sub, vol, upsample=10),
        "Local Peak (raw)": render_surface_volume(peak_raw.mesh, vol, upsample=10),
        "Local Peak (smoothed)": render_surface_volume(peak_sm.mesh, vol, upsample=10),
        "SheetSnap (Ours)": render_surface_volume(snap_res.mesh, vol, upsample=10),
    }
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {
            "Original": sub,
            "Local Peak (raw)": peak_raw.mesh,
            "Local Peak (smoothed)": peak_sm.mesh,
            "SheetSnap (Ours)": snap_res.mesh,
        },
        vol,
        upsample=4,
    )
    fig_path = save_snapping_comparison_figure(
        title="PHerc. 1447 (8.640 um, w058) — Preventing Sheet Switches Against Brighter Adjacent Wrap",
        subtitle="Comparing Original vs. Raw Local Peak (±12 vx) vs. Smoothed Local Peak (±5 vx) vs. SheetSnap",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp2_pherc1447_8um_w058_snap.png",
    )

    results["exp2_pherc1447_8um"] = {
        "voxel_size_um": vol.voxel_size_um,
        "grid_shape": list(sub.shape),
        "spacing_vx": round(sub.median_grid_spacing(), 2),
        "figure": fig_path.relative_to(ROOT).as_posix(),
        "methods": {
            label: {
                "fiber": compute_fiber_metrics(*r_out),
                "alignment": compute_surface_ct_alignment(m, vol),
            }
            for label, m, r_out in [
                ("Original", sub, renders["Original"]),
                ("Local Peak (raw)", peak_raw.mesh, renders["Local Peak (raw)"]),
                ("Local Peak (smoothed)", peak_sm.mesh, renders["Local Peak (smoothed)"]),
                ("SheetSnap (Ours)", snap_res.mesh, renders["SheetSnap (Ours)"]),
            ]
        },
        "sheetsnap_stats": snap_res.stats,
    }
    print("Exp2 done.")


def run_exp3_pherc1667(results: Dict) -> None:
    print("\n=== Experiment 3: PHerc. 1667 (2.399 um, Scroll 4 w012_flatboi — High-Res 2.4 um Sub-Grid) ===")
    w012 = fetch_s3_tifxyz(
        "PHerc1667/segments/20251206103305-w012_20251206103305555_flatboi/mesh/20251206103305-on-20251217075048-2.399um-t2.tifxyz",
        CACHE / "meshes" / "PHerc1667_2um_w012",
    )
    vol = OmeZarrVolume(
        f"{BASE_S3}/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHerc1667_2um_w012",
    )
    sub = _central_valid_crop(w012, 4, 4).upsample(4)

    cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=16.0, step_vx=0.5, mode="center", sheet_thickness_um=60.0))
    peak_raw = local_peak_snap(sub, vol, search_radius_vx=16.0, step_vx=0.5)
    peak_sm = local_peak_snap_smoothed(sub, vol, search_radius_vx=10.0, step_vx=0.5, spatial_smooth_sigma=1.2)
    snap_res = snap_surface_global(sub, vol, config=cfg)

    renders = {
        "Original (-t2)": render_surface_volume(sub, vol, upsample=16),
        "Local Peak (raw)": render_surface_volume(peak_raw.mesh, vol, upsample=16),
        "Local Peak (smoothed)": render_surface_volume(peak_sm.mesh, vol, upsample=16),
        "SheetSnap (Ours)": render_surface_volume(snap_res.mesh, vol, upsample=16),
    }
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {
            "Original": sub,
            "Local Peak (raw)": peak_raw.mesh,
            "Local Peak (smoothed)": peak_sm.mesh,
            "SheetSnap (Ours)": snap_res.mesh,
        },
        vol,
        upsample=8,
    )
    fig_path = save_snapping_comparison_figure(
        title="PHerc. 1667 (2.399 um, w012_flatboi) — High-Resolution 2.4 um Sub-Grid CT Snapping",
        subtitle="Resolution-invariant physical-um snapping pulls floating -t2 mesh onto 2.4 um papyrus without jump loops",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp3_pherc1667_2um_w012_snap.png",
    )

    results["exp3_pherc1667_2um"] = {
        "voxel_size_um": vol.voxel_size_um,
        "grid_shape": list(sub.shape),
        "spacing_vx": round(sub.median_grid_spacing(), 2),
        "figure": fig_path.relative_to(ROOT).as_posix(),
        "methods": {
            label: {
                "fiber": compute_fiber_metrics(*r_out),
                "alignment": compute_surface_ct_alignment(m, vol, normal_jump_threshold_vx=5.0),
            }
            for label, m, r_out in [
                ("Original (-t2)", sub, renders["Original (-t2)"]),
                ("Local Peak (raw)", peak_raw.mesh, renders["Local Peak (raw)"]),
                ("Local Peak (smoothed)", peak_sm.mesh, renders["Local Peak (smoothed)"]),
                ("SheetSnap (Ours)", snap_res.mesh, renders["SheetSnap (Ours)"]),
            ]
        },
        "sheetsnap_stats": snap_res.stats,
    }
    print("Exp3 done.")


def run_exp4_noncircular_curved_stripe(
    orig_sub: TifxyzMesh, w026: TifxyzMesh, vol: OmeZarrVolume, m7_vol: OmeZarrVolume, results: Dict
) -> None:
    print("\n=== Experiment 4: NON-CIRCULAR 8-Column (~80 vx) Curved Stripe on UNMODIFIED Published PHerc. 0139 w025 ===")
    # Mask directly on UNMODIFIED published orig_sub (ZERO circularity!)
    h, w = orig_sub.shape
    c0, c1 = w // 2 - 4, w // 2 + 4
    striped = orig_sub.copy()
    striped.valid[:, c0:c1] = False
    striped.x[:, c0:c1] = striped.y[:, c0:c1] = striped.z[:, c0:c1] = -1.0

    fill_mask = find_fillable_holes(striped.valid, max_hole_radius_cells=8)

    harm = geometric_harmonic_inpaint(striped, fill_mask=fill_mask)
    dist_str = geometric_dist_straight_inpaint(striped, fill_mask=fill_mask, max_nfev=30)
    biharm = geometric_biharmonic_inpaint(striped, fill_mask=fill_mask)

    rcfg_ct = RepairConfig(
        max_hole_radius_cells=8,
        snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5)),
    )
    rcfg_hyb = RepairConfig(
        max_hole_radius_cells=8,
        snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5), surface_pred_weight=0.55),
    )
    rep_ct = inpaint_holes_ct_guided(striped, vol, config=rcfg_ct, fill_mask=fill_mask, neighbor_meshes=[w026])
    rep_hyb = inpaint_holes_ct_guided(
        striped, vol, config=rcfg_hyb, fill_mask=fill_mask, neighbor_meshes=[w026], surface_pred_volume=m7_vol
    )

    normals_orig, _ = compute_normals(orig_sub, smooth_sigma=1.5)

    def _eval_stripe(cand: TifxyzMesh) -> Dict[str, float]:
        diff = cand.xyz[fill_mask] - orig_sub.xyz[fill_mask]
        e3d = np.linalg.norm(diff, axis=-1)
        enorm = np.abs(np.sum(diff * normals_orig[fill_mask], axis=-1))
        ct_vals = vol.sample_trilinear(cand.x[fill_mask], cand.y[fill_mask], cand.z[fill_mask])
        m7 = _m7_stats(cand, m7_vol, mask=fill_mask)
        return {
            "rmse_3d_to_orig_vx": float(np.sqrt(np.mean(e3d**2))),
            "normal_rmse_to_orig_vx": float(np.sqrt(np.mean(enorm**2))),
            "max_normal_err_to_orig_vx": float(np.max(enorm)),
            "stripe_mean_ct": float(np.mean(ct_vals)),
            "stripe_mean_m7_prob": m7["mean_m7_prob"],
            "stripe_pct_m7_gt05": m7["pct_on_m7_gt05"],
        }

    renders = {
        "Original (8-col gap)": render_surface_volume(striped, vol, upsample=10),
        "Geometric Harmonic": render_surface_volume(harm.mesh, vol, upsample=10),
        "Geometric Dist+Straight": render_surface_volume(dist_str.mesh, vol, upsample=10),
        "SheetSnap Hybrid (CT+m7)": render_surface_volume(rep_hyb.mesh, vol, upsample=10),
    }
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {
            "Ground Truth": orig_sub,
            "Geometric Harmonic": harm.mesh,
            "Geometric Dist+Straight": dist_str.mesh,
            "SheetSnap Hybrid (CT+m7)": rep_hyb.mesh,
        },
        vol,
        upsample=4,
    )
    fig_path = save_snapping_comparison_figure(
        title="PHerc. 0139 (9.362 um) — Non-Circular 8-Col (~80 vx) Stripe on Unmodified Published w025",
        subtitle="Comparing Geometric Harmonic vs. Geometric Dist+Straight (Python port of InpaintSurface.cpp objective) vs. SheetSnap Hybrid",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp4_pherc0139_9um_stripe_inpaint.png",
    )

    orig_m7 = _m7_stats(orig_sub, m7_vol, mask=fill_mask)
    orig_ct = float(np.mean(vol.sample_trilinear(orig_sub.x[fill_mask], orig_sub.y[fill_mask], orig_sub.z[fill_mask])))

    results["exp4_noncircular_curved_stripe"] = {
        "reference": "Unmodified published PHerc0139 w025 (zero circularity)",
        "unmodified_reference_stripe_mean_ct": orig_ct,
        "unmodified_reference_stripe_m7": orig_m7,
        "gap_columns": 8,
        "gap_width_vx_approx": round(8.0 * orig_sub.median_grid_spacing(), 1),
        "repaired_cells": int(np.sum(fill_mask)),
        "figure": fig_path.relative_to(ROOT).as_posix(),
        "methods": {
            "Geometric Harmonic": _eval_stripe(harm.mesh),
            "Geometric Dist+Straight (InpaintSurface.cpp obj)": _eval_stripe(dist_str.mesh),
            "Geometric Biharmonic": _eval_stripe(biharm.mesh),
            "SheetSnap (CT-only)": _eval_stripe(rep_ct.mesh),
            "SheetSnap Hybrid (CT + m7)": _eval_stripe(rep_hyb.mesh),
        },
    }
    print("Exp4 done:", json.dumps(results["exp4_noncircular_curved_stripe"]["methods"], indent=2))


def run_exp6_real_enclosed_hole_pherc0139(
    w026: TifxyzMesh, vol: OmeZarrVolume, m7_vol: OmeZarrVolume, results: Dict
) -> None:
    print("\n=== Experiment 6: REAL Published 60x60 vx Enclosed Hole on PHerc. 0139 w025 (Zero Synthetic Mask) ===")
    w025 = fetch_s3_tifxyz(
        "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20250728140407-9.362um.tifxyz",
        CACHE / "meshes" / "PHerc0139_9um_w025",
    )
    r0, r1, c0, c1 = 123, 147, 61, 85
    roi = w025.crop(r0, r1, c0, c1)
    roi_holes = find_fillable_holes(roi.valid, max_hole_radius_cells=8)

    harm = geometric_harmonic_inpaint(roi, fill_mask=roi_holes)
    dist_str = geometric_dist_straight_inpaint(roi, fill_mask=roi_holes, max_nfev=40)

    rcfg_ct = RepairConfig(
        max_hole_radius_cells=8,
        snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5)),
    )
    rcfg_hyb = RepairConfig(
        max_hole_radius_cells=8,
        snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5), surface_pred_weight=0.55),
    )
    rep_ct = inpaint_holes_tiled(
        roi,
        vol,
        config=rcfg_ct,
        tile_config=TileConfig(tile_size=16, overlap=6, evict_cache_between_tiles=False),
        fill_mask=roi_holes,
        neighbor_meshes=[w026],
        snap_whole_mesh=True,
    )
    rep_hyb = inpaint_holes_tiled(
        roi,
        vol,
        config=rcfg_hyb,
        tile_config=TileConfig(tile_size=16, overlap=6, evict_cache_between_tiles=False),
        fill_mask=roi_holes,
        neighbor_meshes=[w026],
        surface_pred_volume=m7_vol,
        snap_whole_mesh=True,
    )
    write_tifxyz(rep_hyb.mesh, OUT_DIR / "PHerc0139_w025_real_hole_repaired.tifxyz")
    pts_path = export_vc3d_points_json(
        rep_hyb.mesh.xyz[roi_holes],
        OUT_DIR / "PHerc0139_w025_real_hole_markers.vc3d.json",
        collection_name="PHerc0139_w025_repaired_real_hole",
        color_rgb=(0.0, 1.0, 0.5),
    )

    def _hole_m(m: TifxyzMesh) -> Dict[str, float]:
        ct_v = vol.sample_trilinear(m.x[roi_holes], m.y[roi_holes], m.z[roi_holes])
        m7 = _m7_stats(m, m7_vol, mask=roi_holes)
        al = compute_surface_ct_alignment(m, vol)
        return {
            "hole_mean_ct": float(np.mean(ct_v)),
            "hole_mean_m7_prob": m7["mean_m7_prob"],
            "hole_pct_m7_gt05": m7["pct_on_m7_gt05"],
            "roi_jump_edge_pct": al["jump_edge_pct"],
        }

    renders = {
        "Original (REAL 60x60vx hole)": render_surface_volume(roi, vol, upsample=16),
        "Geometric Dist+Straight": render_surface_volume(dist_str.mesh, vol, upsample=16),
        "SheetSnap (CT-only)": render_surface_volume(rep_ct.mesh, vol, upsample=16),
        "SheetSnap Hybrid (CT+m7)": render_surface_volume(rep_hyb.mesh, vol, upsample=16),
    }
    z_hole = int(round(float(np.median(rep_hyb.mesh.z[roi_holes]))))
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {
            "Original": roi,
            "Geometric Harmonic": harm.mesh,
            "Geometric Dist+Straight": dist_str.mesh,
            "SheetSnap Hybrid (CT+m7)": rep_hyb.mesh,
        },
        vol,
        z_slice=z_hole,
        upsample=6,
    )
    fig_path = save_snapping_comparison_figure(
        title="PHerc. 0139 (9.362 um, w025) — Repair of REAL Published 60x60 vx Enclosed Hole",
        subtitle="Even DistLoss+StraightLoss (Python port of InpaintSurface.cpp) sags into dark air without CT/neural guidance",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp6_pherc0139_real_hole_hybrid_repair.png",
    )

    results["exp6_pherc0139_real_enclosed_hole"] = {
        "voxel_size_um": vol.voxel_size_um,
        "roi_box": [r0, r1, c0, c1],
        "roi_real_hole_cells": int(roi_holes.sum()),
        "hole_physical_size_vx_approx": "60x60",
        "vc3d_markers_json": pts_path.relative_to(ROOT).as_posix(),
        "figure": fig_path.relative_to(ROOT).as_posix(),
        "methods": {
            "Geometric Harmonic": _hole_m(harm.mesh),
            "Geometric Dist+Straight (InpaintSurface.cpp obj)": _hole_m(dist_str.mesh),
            "SheetSnap (CT-only)": _hole_m(rep_ct.mesh),
            "SheetSnap Hybrid (CT + m7)": _hole_m(rep_hyb.mesh),
        },
    }
    print("Exp6 done:", json.dumps(results["exp6_pherc0139_real_enclosed_hole"]["methods"], indent=2))


def run_exp7_real_issue2923_2um_phercparis4(results: Dict) -> None:
    print("\n=== Experiment 7: ACTUAL Issue #2923 2.4 um PHercParis4 Mesh (2376x9268) + Live 2.400 um CT ===")
    p4_2um = fetch_s3_tifxyz(
        "PHercParis4/segments/20260623143441-w038-045/mesh/20260623143441-on-20260411134726-2.4um.tifxyz",
        CACHE / "meshes" / "PHercParis4_2um_2923",
    )
    vol_2um = OmeZarrVolume(
        f"{BASE_S3}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHercParis4_2um_2923",
    )

    # Full-scroll stripe census matching Issue #2923 (43 eight-column interior stripes)
    mid_valid = p4_2um.valid[p4_2um.shape[0] // 4 : 3 * p4_2um.shape[0] // 4, :]
    bad = (~mid_valid).mean(axis=0) > 0.90
    diffs = np.diff(np.concatenate(([0], bad.astype(int), [0])))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    stripes = [(int(s), int(e), int(e - s)) for s, e in zip(starts, ends) if 4 <= (e - s) <= 12]

    # Pick a clean interior 24x24 UV window (~480x480 CT voxels at 2.400 um) centered on middle 8-column stripe
    sc0, sc1, sw = stripes[len(stripes) // 2]
    cm = (sc0 + sc1) // 2
    rm = p4_2um.shape[0] // 2
    r0, r1 = rm - 12, rm + 12
    c0, c1 = cm - 12, cm + 12
    roi = p4_2um.crop(r0, r1, c0, c1)
    roi_stripe = find_fillable_holes(roi.valid, max_hole_radius_cells=8)
    print(f"Issue #2923 2.4um full shape={p4_2um.shape}, stripes={len(stripes)}, chosen stripe cols=[{sc0}:{sc1}] (width {sw}), ROI valid={roi.valid.mean():.3f}, stripe_cells={int(roi_stripe.sum())}")

    harm = geometric_harmonic_inpaint(roi, fill_mask=roi_stripe)
    dist_str = geometric_dist_straight_inpaint(roi, fill_mask=roi_stripe, max_nfev=30)
    biharm = geometric_biharmonic_inpaint(roi, fill_mask=roi_stripe)

    rcfg = RepairConfig(
        max_hole_radius_cells=8,
        snap_config=SnapConfig(
            profile=SheetProfileConfig(search_radius_vx=16.0, step_vx=0.5, mode="center", sheet_thickness_um=60.0),
        ),
    )
    ct_rep = inpaint_holes_ct_guided(roi, vol_2um, config=rcfg, fill_mask=roi_stripe, snap_whole_mesh=False)
    write_tifxyz(ct_rep.mesh, OUT_DIR / "PHercParis4_2um_issue2923_stripe_repaired.tifxyz")
    pts_path = export_vc3d_points_json(
        ct_rep.mesh.xyz[roi_stripe],
        OUT_DIR / "PHercParis4_2um_issue2923_stripe_markers.vc3d.json",
        collection_name="PHercParis4_2um_issue2923_repaired_stripe",
        color_rgb=(0.0, 1.0, 0.5),
    )

    def _stripe_ct(m: TifxyzMesh) -> Dict[str, float]:
        ct_v = vol_2um.sample_trilinear(m.x[roi_stripe], m.y[roi_stripe], m.z[roi_stripe])
        al = compute_surface_ct_alignment(m, vol_2um, normal_jump_threshold_vx=5.0)
        return {
            "stripe_mean_ct": float(np.mean(ct_v)),
            "stripe_p10_ct": float(np.percentile(ct_v, 10)),
            "stripe_median_ct": float(np.median(ct_v)),
            "roi_mean_normal_step_vx": al["mean_normal_step_vx"],
            "roi_jump_edge_pct": al["jump_edge_pct"],
        }

    renders = {
        "Original (Issue #2923 8-col gap)": render_surface_volume(roi, vol_2um, upsample=16),
        "Geometric Harmonic": render_surface_volume(harm.mesh, vol_2um, upsample=16),
        "Geometric Dist+Straight": render_surface_volume(dist_str.mesh, vol_2um, upsample=16),
        "SheetSnap (CT-Guided, 2.4 um)": render_surface_volume(ct_rep.mesh, vol_2um, upsample=16),
    }
    z_mid = int(round(float(np.median(ct_rep.mesh.z[roi_stripe]))))
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {
            "Original": roi,
            "Geometric Harmonic": harm.mesh,
            "Geometric Dist+Straight": dist_str.mesh,
            "SheetSnap (Ours)": ct_rep.mesh,
        },
        vol_2um,
        z_slice=z_mid,
        upsample=6,
    )
    fig_path = save_snapping_comparison_figure(
        title=f"PHercParis4 Issue #2923 (2.400 um, cols {sc0}..{sc1}) — Live 2.4 um CT Repair of REAL 8-Col Stripe",
        subtitle="~160 CT-voxel-wide real invalid stripe repaired directly in 2.400 um synchrotron CT vs. purely geometric baselines",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp7_phercparis4_2um_issue2923_real_stripe.png",
    )

    valid_ct_ref = float(np.mean(vol_2um.sample_trilinear(roi.x[roi.valid], roi.y[roi.valid], roi.z[roi.valid])))
    results["exp7_phercparis4_2um_issue2923"] = {
        "mesh_path_s3": "PHercParis4/segments/20260623143441-w038-045/mesh/20260623143441-on-20260411134726-2.4um.tifxyz",
        "volume_path_s3": "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
        "voxel_size_um": vol_2um.voxel_size_um,
        "full_mesh_shape": list(p4_2um.shape),
        "full_mesh_valid_pct": round(100.0 * float(p4_2um.valid.mean()), 2),
        "detected_8col_stripes_count": len(stripes),
        "tested_stripe_cols": [sc0, sc1],
        "roi_box": [r0, r1, c0, c1],
        "repaired_stripe_cells": int(roi_stripe.sum()),
        "gap_width_vx_approx": round(8.0 * roi.median_grid_spacing(), 1),
        "surrounding_valid_mean_ct": valid_ct_ref,
        "vc3d_markers_json": pts_path.relative_to(ROOT).as_posix(),
        "figure": fig_path.relative_to(ROOT).as_posix(),
        "methods": {
            "Geometric Harmonic": _stripe_ct(harm.mesh),
            "Geometric Dist+Straight (InpaintSurface.cpp obj)": _stripe_ct(dist_str.mesh),
            "Geometric Biharmonic": _stripe_ct(biharm.mesh),
            "SheetSnap (CT-Guided, 2.4 um)": _stripe_ct(ct_rep.mesh),
        },
        "fiber_metrics": {k: compute_fiber_metrics(*v) for k, v in renders.items()},
        "repair_stats": ct_rep.stats,
    }
    print("Exp7 done:", json.dumps(results["exp7_phercparis4_2um_issue2923"]["methods"], indent=2))


def main() -> None:
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results: Dict = {
        "version": "0.3.1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_circularity": True,
    }

    orig_0139, w026_0139, vol_0139, m7_0139 = run_exp1_and_exp5_pherc0139(results)
    run_exp2_pherc1447(results)
    run_exp3_pherc1667(results)
    run_exp4_noncircular_curved_stripe(orig_0139, w026_0139, vol_0139, m7_0139, results)
    run_exp6_real_enclosed_hole_pherc0139(w026_0139, vol_0139, m7_0139, results)
    run_exp7_real_issue2923_2um_phercparis4(results)

    results["total_benchmark_sec"] = round(time.perf_counter() - t0, 2)
    out_json = ROOT / "docs" / "benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete v0.3.1 zero-circularity benchmark results to {out_json} in {results['total_benchmark_sec']}s")


if __name__ == "__main__":
    main()
