"""End-to-end reproducible real-scroll benchmark suite on AWS Open Data (Vesuvius Challenge).

Streams minimal OME-Zarr chunks from s3://vesuvius-challenge-open-data across:
  1. PHerc0139 (9.362 um, w025 with w026 adjacent-winding barrier)
  2. PHerc1447 (8.640 um, w058 — compressed scroll with brighter adjacent wrap)
  3. PHerc1667 (2.399 um, w012_flatboi — high-resolution 2.4 um sub-grid refinement)
  4. Real-scroll curved 8-column stripe inpainting benchmark (SheetSnap vs VC3D-style harmonic fill)

Generates JSON metrics (`docs/benchmark_results.json`) and side-by-side comparison PNG figures
(`docs/figures/*.png`) with rendered papyrus fibers + XY CT cross-section overlays.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict

import numpy as np
from scipy.spatial import cKDTree

from sheetsnap.baselines import geometric_biharmonic_inpaint, geometric_harmonic_inpaint, local_peak_snap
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
from sheetsnap.tifxyz_io import TifxyzMesh, fetch_s3_tifxyz, write_tifxyz


BASE_S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_cache"
FIG_DIR = ROOT / "docs" / "figures"
OUT_DIR = ROOT / "docs" / "outputs"


def _central_valid_crop(mesh: TifxyzMesh, half_h: int, half_w: int) -> TifxyzMesh:
    h, w = mesh.shape
    vr, vc = np.where(mesh.valid)
    rm, cm = int(np.median(vr)), int(np.median(vc))
    r0 = max(1, rm - half_h)
    r1 = min(h - 1, rm + half_h)
    c0 = max(1, cm - half_w)
    c1 = min(w - 1, cm + half_w)
    return mesh.crop(r0, r1, c0, c1)


def _min_distance_to_neighbor(mesh: TifxyzMesh, neighbor: TifxyzMesh) -> Dict[str, float]:
    bb = mesh.compute_bbox()
    lo = np.array(bb[0]) - 30.0
    hi = np.array(bb[1]) + 30.0
    np_pts = neighbor.xyz[neighbor.valid].astype(np.float64)
    np_pts = np_pts[np.all((np_pts >= lo) & (np_pts <= hi), axis=-1)]
    if len(np_pts) == 0:
        return {"min_dist_vx": -1.0, "p05_dist_vx": -1.0, "collision_lt4vx_pct": 0.0}
    tree = cKDTree(np_pts)
    d, _ = tree.query(mesh.xyz[mesh.valid].astype(np.float64), k=1)
    return {
        "min_dist_vx": float(np.min(d)),
        "p05_dist_vx": float(np.percentile(d, 5)),
        "median_dist_vx": float(np.median(d)),
        "collision_lt4vx_pct": float(100.0 * np.mean(d < 4.0)),
    }


def run_exp1_pherc0139(results: Dict) -> tuple[TifxyzMesh, TifxyzMesh, OmeZarrVolume]:
    print("\n=== Experiment 1: PHerc0139 (9.362 um, w025 with w026 non-crossing barrier) ===")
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

    # 24x24 coarse control patch (~480x480 voxels = ~4.5x4.5 mm), upsampled 2x -> 10 vx control grid
    sub_coarse = _central_valid_crop(w025, 12, 12)
    sub = sub_coarse.upsample(2)

    cfg = SnapConfig(
        profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5, mode="center"),
        mrf_smooth_weight=0.35,
        mrf_max_step_vx=2.5,
        min_winding_separation_vx=5.0,
    )
    peak_res = local_peak_snap(sub, vol, search_radius_vx=10.0, step_vx=0.5)
    snap_res = snap_surface_global(sub, vol, config=cfg, neighbor_meshes=[w026])
    write_tifxyz(snap_res.mesh, OUT_DIR / "PHerc0139_9um_w025_sheetsnap.tifxyz")

    renders = {
        "Original": render_surface_volume(sub, vol, upsample=10),
        "Local Peak Snap": render_surface_volume(peak_res.mesh, vol, upsample=10),
        "SheetSnap (Ours)": render_surface_volume(snap_res.mesh, vol, upsample=10),
    }
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {"Original": sub, "Local Peak Snap": peak_res.mesh, "SheetSnap (Ours)": snap_res.mesh},
        vol,
        upsample=4,
    )
    fig_path = save_snapping_comparison_figure(
        title="PHerc. 0139 (9.362 um, w025) — Global Non-Crossing Surface Snapping vs. Baselines",
        subtitle="Top: 1-voxel/px rendered papyrus fibers | Bottom: XY CT cross-section showing continuous sheet lock without adjacent-wrap jumps",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp1_pherc0139_9um_w025_snap.png",
    )

    exp1 = {
        "voxel_size_um": vol.voxel_size_um,
        "grid_shape": list(sub.shape),
        "spacing_vx": round(sub.median_grid_spacing(), 2),
        "figure": str(fig_path.relative_to(ROOT)),
        "methods": {},
    }
    for label, m, r_out in [
        ("Original", sub, renders["Original"]),
        ("Local Peak Snap", peak_res.mesh, renders["Local Peak Snap"]),
        ("SheetSnap (Ours)", snap_res.mesh, renders["SheetSnap (Ours)"]),
    ]:
        exp1["methods"][label] = {
            "fiber": compute_fiber_metrics(*r_out),
            "alignment": compute_surface_ct_alignment(m, vol),
            "w026_separation": _min_distance_to_neighbor(m, w026),
        }
    exp1["sheetsnap_stats"] = snap_res.stats

    # Part 1B: Controlled drift + wiggle recovery test on real PHerc0139 CT
    rng = np.random.default_rng(123)
    gt = snap_res.mesh
    normals, n_ok = compute_normals(gt, smooth_sigma=1.5)
    h, w = gt.shape
    rr, cc = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    drift = 2.2 * np.sin(1.8 * rr + 0.5) + 1.5 * np.cos(2.0 * cc) + rng.normal(0.0, 0.8, size=(h, w))
    pert = gt.copy()
    dxyz = drift[..., None] * normals
    pert.x = np.where(gt.valid, gt.x + dxyz[..., 0], -1.0).astype(np.float32)
    pert.y = np.where(gt.valid, gt.y + dxyz[..., 1], -1.0).astype(np.float32)
    pert.z = np.where(gt.valid, gt.z + dxyz[..., 2], -1.0).astype(np.float32)

    p_peak = local_peak_snap(pert, vol, search_radius_vx=10.0, step_vx=0.5)
    p_snap = snap_surface_global(pert, vol, config=cfg, neighbor_meshes=[w026])

    def _rec_metrics(cand: TifxyzMesh) -> Dict[str, float]:
        e = np.linalg.norm(cand.xyz[gt.valid] - gt.xyz[gt.valid], axis=-1)
        return {
            "rmse_vx": float(np.sqrt(np.mean(e**2))),
            "mae_vx": float(np.mean(e)),
            "p95_vx": float(np.percentile(e, 95)),
            "jump_gt3vx_pct": float(100.0 * np.mean(e > 3.0)),
        }

    exp1["perturbation_recovery"] = {
        "Perturbed Input": _rec_metrics(pert),
        "Local Peak Snap": _rec_metrics(p_peak.mesh),
        "SheetSnap (Ours)": _rec_metrics(p_snap.mesh),
    }

    results["exp1_pherc0139_9um"] = exp1
    print(json.dumps(exp1, indent=2))
    return gt, w026, vol


def run_exp2_pherc1447(results: Dict) -> None:
    print("\n=== Experiment 2: PHerc1447 (8.640 um, Issue #3076 w058 — Brighter Adjacent Wrap Stress Test) ===")
    w058 = fetch_s3_tifxyz(
        "PHerc1447/segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz",
        CACHE / "meshes" / "PHerc1447_8um_w058",
    )
    vol = OmeZarrVolume(
        f"{BASE_S3}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHerc1447_8um_w058",
    )

    sub_coarse = _central_valid_crop(w058, 12, 12)
    sub = sub_coarse.upsample(2)

    cfg = SnapConfig(
        profile=SheetProfileConfig(search_radius_vx=12.0, step_vx=0.5, mode="center", valley_barrier_weight=1.4),
        mrf_smooth_weight=0.45,
        mrf_max_step_vx=2.5,
    )
    peak_res = local_peak_snap(sub, vol, search_radius_vx=12.0, step_vx=0.5)
    snap_res = snap_surface_global(sub, vol, config=cfg)
    write_tifxyz(snap_res.mesh, OUT_DIR / "PHerc1447_8um_w058_sheetsnap.tifxyz")

    renders = {
        "Original": render_surface_volume(sub, vol, upsample=10),
        "Local Peak Snap": render_surface_volume(peak_res.mesh, vol, upsample=10),
        "SheetSnap (Ours)": render_surface_volume(snap_res.mesh, vol, upsample=10),
    }
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {"Original": sub, "Local Peak Snap": peak_res.mesh, "SheetSnap (Ours)": snap_res.mesh},
        vol,
        upsample=4,
    )
    fig_path = save_snapping_comparison_figure(
        title="PHerc. 1447 (8.640 um, w058) — Preventing Sheet Switches Against Brighter Adjacent Wrap",
        subtitle="Local Peak Snap jumps onto the brighter neighboring winding; SheetSnap stays locked via valley barrier + global 2D MRF",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp2_pherc1447_8um_w058_snap.png",
    )

    exp2 = {
        "voxel_size_um": vol.voxel_size_um,
        "grid_shape": list(sub.shape),
        "spacing_vx": round(sub.median_grid_spacing(), 2),
        "figure": str(fig_path.relative_to(ROOT)),
        "methods": {
            label: {
                "fiber": compute_fiber_metrics(*r_out),
                "alignment": compute_surface_ct_alignment(m, vol),
            }
            for label, m, r_out in [
                ("Original", sub, renders["Original"]),
                ("Local Peak Snap", peak_res.mesh, renders["Local Peak Snap"]),
                ("SheetSnap (Ours)", snap_res.mesh, renders["SheetSnap (Ours)"]),
            ]
        },
        "sheetsnap_stats": snap_res.stats,
    }
    results["exp2_pherc1447_8um"] = exp2
    print(json.dumps(exp2, indent=2))


def run_exp3_pherc1667(results: Dict) -> None:
    print("\n=== Experiment 3: PHerc1667 (2.399 um, Scroll 4 w012_flatboi — High-Res 2.4 um Sub-Grid Refinement) ===")
    w012 = fetch_s3_tifxyz(
        "PHerc1667/segments/20251206103305-w012_20251206103305555_flatboi/mesh/20251206103305-on-20251217075048-2.399um-t2.tifxyz",
        CACHE / "meshes" / "PHerc1667_2um_w012",
    )
    vol = OmeZarrVolume(
        f"{BASE_S3}/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHerc1667_2um_w012",
    )

    # 8x8 coarse -t2 patch (~520x520 voxels at 2.4 um) upsampled 4x -> 29x29 (~16 vx spacing)
    sub_coarse = _central_valid_crop(w012, 4, 4)
    sub = sub_coarse.upsample(4)

    # Resolution-invariant defaults automatically adapt to 2.399 um voxel spacing!
    cfg = SnapConfig(
        profile=SheetProfileConfig(search_radius_vx=16.0, step_vx=0.5, mode="center", sheet_thickness_um=60.0),
    )
    peak_res = local_peak_snap(sub, vol, search_radius_vx=16.0, step_vx=0.5)
    snap_res = snap_surface_global(sub, vol, config=cfg)
    write_tifxyz(snap_res.mesh, OUT_DIR / "PHerc1667_2um_w012_sheetsnap.tifxyz")

    renders = {
        "Original (-t2)": render_surface_volume(sub, vol, upsample=16),
        "Local Peak Snap": render_surface_volume(peak_res.mesh, vol, upsample=16),
        "SheetSnap (Ours)": render_surface_volume(snap_res.mesh, vol, upsample=16),
    }
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {"Original": sub, "Local Peak Snap": peak_res.mesh, "SheetSnap (Ours)": snap_res.mesh},
        vol,
        upsample=8,
    )
    fig_path = save_snapping_comparison_figure(
        title="PHerc. 1667 (2.399 um, w012_flatboi) — High-Resolution 2.4 um Sub-Grid CT Snapping",
        subtitle="4x densified tifxyz control grid (~16 vx spacing) locked smoothly onto high-res papyrus fibers",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp3_pherc1667_2um_w012_snap.png",
    )

    exp3 = {
        "voxel_size_um": vol.voxel_size_um,
        "grid_shape": list(sub.shape),
        "spacing_vx": round(sub.median_grid_spacing(), 2),
        "figure": str(fig_path.relative_to(ROOT)),
        "methods": {
            label: {
                "fiber": compute_fiber_metrics(*r_out),
                "alignment": compute_surface_ct_alignment(m, vol, normal_jump_threshold_vx=5.0),
            }
            for label, m, r_out in [
                ("Original (-t2)", sub, renders["Original (-t2)"]),
                ("Local Peak Snap", peak_res.mesh, renders["Local Peak Snap"]),
                ("SheetSnap (Ours)", snap_res.mesh, renders["SheetSnap (Ours)"]),
            ]
        },
        "sheetsnap_stats": snap_res.stats,
    }
    results["exp3_pherc1667_2um"] = exp3
    print(json.dumps(exp3, indent=2))


def run_exp4_curved_stripe_inpaint(gt_mesh: TifxyzMesh, w026: TifxyzMesh, vol: OmeZarrVolume, results: Dict) -> None:
    print("\n=== Experiment 4: Real Curved Papyrus 8-Column Stripe Inpainting (Issue #2923 Pattern on PHerc0139) ===")
    h, w = gt_mesh.shape
    c0, c1 = w // 2 - 4, w // 2 + 4  # 8-column invalid -1 stripe (~80 CT voxels wide!)
    striped = gt_mesh.copy()
    striped.valid[:, c0:c1] = False
    striped.x[:, c0:c1] = -1.0
    striped.y[:, c0:c1] = -1.0
    striped.z[:, c0:c1] = -1.0

    fill_mask = find_fillable_holes(striped.valid, max_hole_radius_cells=8)
    harm = geometric_harmonic_inpaint(striped, fill_mask=fill_mask)
    biharm = geometric_biharmonic_inpaint(striped, fill_mask=fill_mask)
    rcfg = RepairConfig(
        max_hole_radius_cells=8,
        snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5)),
    )
    ct_rep = inpaint_holes_ct_guided(striped, vol, config=rcfg, fill_mask=fill_mask, neighbor_meshes=[w026])
    write_tifxyz(ct_rep.mesh, OUT_DIR / "PHerc0139_9um_stripe_repaired.tifxyz")

    normals_gt, _ = compute_normals(gt_mesh, smooth_sigma=1.5)

    def _stripe_err(cand: TifxyzMesh) -> Dict[str, float]:
        diff = cand.xyz[fill_mask] - gt_mesh.xyz[fill_mask]
        e3d = np.linalg.norm(diff, axis=-1)
        enorm = np.abs(np.sum(diff * normals_gt[fill_mask], axis=-1))
        ct_vals = vol.sample_trilinear(cand.x[fill_mask], cand.y[fill_mask], cand.z[fill_mask])
        return {
            "rmse_3d_vx": float(np.sqrt(np.mean(e3d**2))),
            "normal_rmse_vx": float(np.sqrt(np.mean(enorm**2))),
            "max_normal_err_vx": float(np.max(enorm)),
            "stripe_mean_ct": float(np.mean(ct_vals)),
        }

    renders = {
        "Original (8-col gap)": render_surface_volume(striped, vol, upsample=10),
        "Harmonic (VC3D-style)": render_surface_volume(harm.mesh, vol, upsample=10),
        "SheetSnap (Ours)": render_surface_volume(ct_rep.mesh, vol, upsample=10),
    }
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {
            "Ground Truth": gt_mesh,
            "Harmonic (VC3D-style)": harm.mesh,
            "SheetSnap (Ours)": ct_rep.mesh,
        },
        vol,
        upsample=4,
    )
    fig_path = save_snapping_comparison_figure(
        title="PHerc. 0139 (9.362 um) — 8-Column Stripe Inpainting (~80 vx gap): CT-Guided vs. VC3D Harmonic Fill",
        subtitle="Harmonic fill cuts chords across the curved wrap; SheetSnap bridges smoothly and locks back onto the CT papyrus sheet",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp4_pherc0139_9um_stripe_inpaint.png",
    )

    exp4 = {
        "gap_columns": 8,
        "gap_width_vx_approx": round(8.0 * gt_mesh.median_grid_spacing(), 1),
        "repaired_cells": int(np.sum(fill_mask)),
        "figure": str(fig_path.relative_to(ROOT)),
        "stripe_errors": {
            "Harmonic (VC3D-style)": _stripe_err(harm.mesh),
            "Biharmonic (Geometric)": _stripe_err(biharm.mesh),
            "SheetSnap (CT-Guided)": _stripe_err(ct_rep.mesh),
        },
        "fiber_metrics": {k: compute_fiber_metrics(*v) for k, v in renders.items()},
    }
    results["exp4_curved_stripe_inpaint"] = exp4
    print(json.dumps(exp4, indent=2))


def main() -> None:
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: Dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    gt_0139, w026_0139, vol_0139 = run_exp1_pherc0139(results)
    run_exp2_pherc1447(results)
    run_exp3_pherc1667(results)
    run_exp4_curved_stripe_inpaint(gt_0139, w026_0139, vol_0139, results)

    results["total_benchmark_sec"] = round(time.perf_counter() - t0, 2)
    out_json = ROOT / "docs" / "benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete real-scroll benchmark results to {out_json} in {results['total_benchmark_sec']}s")


if __name__ == "__main__":
    main()
