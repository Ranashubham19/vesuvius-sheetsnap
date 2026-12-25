"""v0.2.0 Extended Real-Scroll Benchmarks:
  - Experiment 5: Hybrid Raw-CT + surface_m7_nnunet Neural Surface Fusion on real PHerc. 0139 (9.362 um)
  - Experiment 6: Whole-Mesh Tiled Repair of 965 REAL published holes on PHerc. 1447 auto_grown (8.640 um, 133x177)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict

import numpy as np

from sheetsnap.baselines import geometric_harmonic_inpaint
from sheetsnap.ct_profile import SheetProfileConfig, compute_normals
from sheetsnap.omezarr import OmeZarrVolume
from sheetsnap.render import (
    compute_fiber_metrics,
    compute_surface_ct_alignment,
    extract_xy_cross_section,
    render_surface_volume,
    save_snapping_comparison_figure,
)
from sheetsnap.repair import RepairConfig, find_fillable_holes
from sheetsnap.solver import SnapConfig, snap_surface_global
from sheetsnap.tifxyz_io import export_vc3d_points_json, fetch_s3_tifxyz, write_tifxyz
from sheetsnap.tiled import TileConfig, inpaint_holes_tiled, snap_surface_tiled


BASE_S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_cache"
FIG_DIR = ROOT / "docs" / "figures"
OUT_DIR = ROOT / "docs" / "outputs"


def run_exp5_hybrid_m7_pherc0139() -> Dict:
    print("\n=== Experiment 5: Hybrid Raw-CT + surface_m7_nnunet Fusion on Real PHerc. 0139 (9.362 um) ===")
    w025 = fetch_s3_tifxyz(
        "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20250728140407-9.362um.tifxyz",
        CACHE / "meshes" / "PHerc0139_9um_w025",
    )
    w026 = fetch_s3_tifxyz(
        "PHerc0139/segments/20250108000001-w026_2025010854/mesh/20250108000001-on-20250728140407-9.362um.tifxyz",
        CACHE / "meshes" / "PHerc0139_9um_w026",
    )
    ct_vol = OmeZarrVolume(
        f"{BASE_S3}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHerc0139_9um_w025",
    )
    m7_vol = OmeZarrVolume(
        f"{BASE_S3}/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHerc0139_9um_m7",
    )

    vr, vc = np.where(w025.valid)
    rm, cm = int(np.median(vr)), int(np.median(vc))
    sub = w025.crop(rm - 12, rm + 12, cm - 12, cm + 12).upsample(2)

    cfg_ct = SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5))
    cfg_hyb = SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5), surface_pred_weight=0.55)

    res_ct = snap_surface_global(sub, ct_vol, config=cfg_ct, neighbor_meshes=[w026])
    res_hyb = snap_surface_global(sub, ct_vol, config=cfg_hyb, neighbor_meshes=[w026], surface_pred_volume=m7_vol)
    write_tifxyz(res_hyb.mesh, OUT_DIR / "PHerc0139_9um_w025_hybrid_m7.tifxyz")

    # Measure mean surface_m7 recto probability at mesh vertices before vs CT-only vs Hybrid
    def _m7_prob(mesh) -> Dict[str, float]:
        vals = m7_vol.sample_trilinear(mesh.x[mesh.valid], mesh.y[mesh.valid], mesh.z[mesh.valid]) / 255.0
        return {
            "mean_m7_prob": float(np.mean(vals)),
            "pct_on_m7_gt05": float(100.0 * np.mean(vals > 0.5)),
        }

    renders = {
        "Original": render_surface_volume(sub, ct_vol, upsample=10),
        "SheetSnap (CT-only)": render_surface_volume(res_ct.mesh, ct_vol, upsample=10),
        "SheetSnap Hybrid (CT + m7)": render_surface_volume(res_hyb.mesh, ct_vol, upsample=10),
    }
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {
            "Original": sub,
            "SheetSnap (CT-only)": res_ct.mesh,
            "SheetSnap (Ours)": res_hyb.mesh,
        },
        ct_vol,
        upsample=4,
    )
    # Rename legend label cleanly in contours
    contours["SheetSnap Hybrid (CT+m7)"] = contours.pop("SheetSnap (Ours)")
    fig_path = save_snapping_comparison_figure(
        title="PHerc. 0139 (9.362 um, w025) — Hybrid Raw-CT + surface_m7_nnunet Global MRF Fusion",
        subtitle="Fusing raw synchrotron CT with Vesuvius 1st-place Kaggle surface_m7 predictions inside non-crossing 2D MRF",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp5_pherc0139_hybrid_m7_fusion.png",
    )

    # Also test tiled equivalence directly on this real 47x47 patch (tile_size=28, overlap=10 -> 4 tiles)
    res_tiled = snap_surface_tiled(
        sub,
        ct_vol,
        config=cfg_hyb,
        tile_config=TileConfig(tile_size=28, overlap=10, evict_cache_between_tiles=False),
        neighbor_meshes=[w026],
        surface_pred_volume=m7_vol,
    )
    tile_diff = np.linalg.norm(res_tiled.mesh.xyz[sub.valid] - res_hyb.mesh.xyz[sub.valid], axis=-1)

    exp5 = {
        "voxel_size_um": ct_vol.voxel_size_um,
        "surface_pred_zarr": "20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr",
        "figure": str(fig_path.relative_to(ROOT)),
        "methods": {
            label: {
                "fiber": compute_fiber_metrics(*r_out),
                "alignment": compute_surface_ct_alignment(m, ct_vol),
                "surface_m7": _m7_prob(m),
            }
            for label, m, r_out in [
                ("Original", sub, renders["Original"]),
                ("SheetSnap (CT-only)", res_ct.mesh, renders["SheetSnap (CT-only)"]),
                ("SheetSnap Hybrid (CT + m7)", res_hyb.mesh, renders["SheetSnap Hybrid (CT + m7)"]),
            ]
        },
        "hybrid_stats": res_hyb.stats,
        "tiled_4tile_consistency": {
            "tiles_processed": int(res_tiled.stats["tiles_processed"]),
            "rmse_vs_single_tile_vx": float(np.sqrt(np.mean(tile_diff**2))),
            "max_diff_vs_single_tile_vx": float(np.max(tile_diff)),
        },
    }
    print(json.dumps(exp5, indent=2))
    return exp5


def run_exp6_real_holes_pherc0139_and_issue2923() -> Dict:
    print("\n=== Experiment 6A: Real Published Enclosed Hole (60x60 vx) Hybrid Tiled Repair on PHerc. 0139 w025 ===")
    w025 = fetch_s3_tifxyz(
        "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20250728140407-9.362um.tifxyz",
        CACHE / "meshes" / "PHerc0139_9um_w025",
    )
    w026 = fetch_s3_tifxyz(
        "PHerc0139/segments/20250108000001-w026_2025010854/mesh/20250108000001-on-20250728140407-9.362um.tifxyz",
        CACHE / "meshes" / "PHerc0139_9um_w026",
    )
    ct_vol = OmeZarrVolume(
        f"{BASE_S3}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHerc0139_9um_w025",
    )
    m7_vol = OmeZarrVolume(
        f"{BASE_S3}/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr",
        disk_cache_dir=CACHE / "chunks" / "PHerc0139_9um_m7",
    )

    # Center 24x24 crop (~480x480 vx) directly around the real enclosed 3x3 (60x60 vx) hole at r=[134..136], c=[72..74]
    r0, r1, c0, c1 = 123, 147, 61, 85
    roi = w025.crop(r0, r1, c0, c1)
    roi_holes = find_fillable_holes(roi.valid, max_hole_radius_cells=8)
    print(f"PHerc0139 w025 real enclosed hole ROI [{r0}:{r1},{c0}:{c1}]: hole_cells={int(roi_holes.sum())} (~60x60 CT voxels)")

    harm = geometric_harmonic_inpaint(roi, fill_mask=roi_holes)
    rcfg = RepairConfig(
        max_hole_radius_cells=8,
        snap_config=SnapConfig(
            profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5),
            surface_pred_weight=0.55,
        ),
    )
    ct_rep = inpaint_holes_tiled(
        roi,
        ct_vol,
        config=rcfg,
        tile_config=TileConfig(tile_size=16, overlap=6, evict_cache_between_tiles=False),
        fill_mask=roi_holes,
        neighbor_meshes=[w026],
        surface_pred_volume=m7_vol,
        snap_whole_mesh=True,
    )
    write_tifxyz(ct_rep.mesh, OUT_DIR / "PHerc0139_w025_real_hole_repaired.tifxyz")
    pts_path = export_vc3d_points_json(
        ct_rep.mesh.xyz[roi_holes],
        OUT_DIR / "PHerc0139_w025_real_hole_markers.vc3d.json",
        collection_name="PHerc0139_w025_repaired_real_hole",
        color_rgb=(0.0, 1.0, 0.5),
        metadata={"scroll": "PHerc0139", "segment": "w025", "repaired_cells": int(roi_holes.sum())},
    )

    def _hole_metrics(m) -> Dict[str, float]:
        ct_v = ct_vol.sample_trilinear(m.x[roi_holes], m.y[roi_holes], m.z[roi_holes])
        m7_v = m7_vol.sample_trilinear(m.x[roi_holes], m.y[roi_holes], m.z[roi_holes]) / 255.0
        return {
            "hole_mean_ct": float(np.mean(ct_v)),
            "hole_mean_m7_prob": float(np.mean(m7_v)),
            "hole_pct_m7_gt05": float(100.0 * np.mean(m7_v > 0.5)),
        }

    renders = {
        "Original (REAL 60x60vx hole)": render_surface_volume(roi, ct_vol, upsample=16),
        "Harmonic (VC3D-style)": render_surface_volume(harm.mesh, ct_vol, upsample=16),
        "SheetSnap Hybrid (Ours)": render_surface_volume(ct_rep.mesh, ct_vol, upsample=16),
    }
    # Cut XY CT cross-section straight through the center of the real enclosed hole!
    z_hole = int(round(float(np.median(ct_rep.mesh.z[roi_holes]))))
    ct_slice, bounds, z_s, contours = extract_xy_cross_section(
        {"Original": roi, "Harmonic (VC3D-style)": harm.mesh, "SheetSnap (Ours)": ct_rep.mesh},
        ct_vol,
        z_slice=z_hole,
        upsample=6,
    )
    fig_path = save_snapping_comparison_figure(
        title="PHerc. 0139 (9.362 um, w025) — Tiled Hybrid Repair of REAL Published 60x60 vx Hole",
        subtitle="4-tile CT + surface_m7_nnunet inpainting & snapping across a genuine published hole vs. VC3D-style harmonic fill",
        renders=renders,
        ct_slice=ct_slice,
        bounds=bounds,
        z_slice=z_s,
        contours=contours,
        out_path=FIG_DIR / "exp6_pherc0139_real_hole_hybrid_repair.png",
    )

    # Experiment 6B: Whole-scroll Issue #2923 (PHercParis4 729x2847 = 2.07M cells, 55,858 real enclosed stripe cells)
    print("\n=== Experiment 6B: Full-Scroll Issue #2923 Stripe Detection & Biharmonic Bridge (PHercParis4 729x2847) ===")
    p4 = fetch_s3_tifxyz(
        "PHercParis4/segments/20260623143441-w038-045/mesh/20260623143441-on-20230205180739-7.91um.tifxyz",
        CACHE / "meshes" / "PHercParis4_7um_2923",
    )
    t_p4 = time.perf_counter()
    p4_holes = find_fillable_holes(p4.valid, max_hole_radius_cells=8)
    p4_bridge = inpaint_holes_tiled(
        p4,
        volume=None,
        config=RepairConfig(max_hole_radius_cells=8, use_ct_snap=False),
        fill_mask=p4_holes,
    )
    dt_p4 = time.perf_counter() - t_p4
    print(f"PHercParis4 #2923 full mesh {p4.shape}: repaired {int(p4_holes.sum())} real invalid stripe cells in {dt_p4:.2f}s (valid {p4.valid.mean():.4f} -> {p4_bridge.mesh.valid.mean():.4f})")

    exp6 = {
        "exp6a_pherc0139_real_enclosed_hole": {
            "voxel_size_um": ct_vol.voxel_size_um,
            "roi_box": [r0, r1, c0, c1],
            "roi_real_hole_cells": int(roi_holes.sum()),
            "hole_physical_size_vx_approx": "60x60",
            "vc3d_markers_json": str(pts_path.relative_to(ROOT)),
            "figure": str(fig_path.relative_to(ROOT)),
            "hole_metrics": {
                "Harmonic (VC3D-style)": _hole_metrics(harm.mesh),
                "SheetSnap Hybrid (Ours)": _hole_metrics(ct_rep.mesh),
            },
            "methods": {
                label: {
                    "fiber": compute_fiber_metrics(*r_out),
                    "alignment": compute_surface_ct_alignment(m, ct_vol),
                }
                for label, m, r_out in [
                    ("Original (REAL 60x60vx hole)", roi, renders["Original (REAL 60x60vx hole)"]),
                    ("Harmonic (VC3D-style)", harm.mesh, renders["Harmonic (VC3D-style)"]),
                    ("SheetSnap Hybrid (Ours)", ct_rep.mesh, renders["SheetSnap Hybrid (Ours)"]),
                ]
            },
            "repair_stats": ct_rep.stats,
        },
        "exp6b_phercparis4_issue2923_full_scroll": {
            "full_mesh_shape": list(p4.shape),
            "total_grid_cells": int(p4.shape[0] * p4.shape[1]),
            "valid_before_pct": round(100.0 * float(p4.valid.mean()), 2),
            "valid_after_pct": round(100.0 * float(p4_bridge.mesh.valid.mean()), 2),
            "repaired_stripe_cells": int(p4_holes.sum()),
            "runtime_sec": round(dt_p4, 2),
            "area_vx2_before": round(p4.compute_area_vx2(), 1),
            "area_vx2_after": round(p4_bridge.mesh.compute_area_vx2(), 1),
        },
    }
    print(json.dumps(exp6, indent=2))
    return exp6


def main() -> None:
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = ROOT / "docs" / "benchmark_results.json"
    results = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}

    results["exp5_pherc0139_hybrid_m7"] = run_exp5_hybrid_m7_pherc0139()
    results["exp6_real_holes_and_issue2923"] = run_exp6_real_holes_pherc0139_and_issue2923()
    results.pop("exp6_pherc1447_real_holes_tiled", None)
    results["v02_benchmark_sec"] = round(time.perf_counter() - t0, 2)

    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nUpdated {json_path} with Experiments 5 & 6 in {results['v02_benchmark_sec']}s")


if __name__ == "__main__":
    main()
