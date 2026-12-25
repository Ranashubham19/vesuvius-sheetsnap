"""Command-line interface for SheetSnap (VC3D / Vesuvius tifxyz + OME-Zarr surface refinement)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .baselines import geometric_harmonic_inpaint, local_peak_snap
from .ct_profile import SheetProfileConfig
from .omezarr import OmeZarrVolume
from .render import (
    compute_fiber_metrics,
    compute_surface_ct_alignment,
    extract_xy_cross_section,
    render_surface_volume,
    save_snapping_comparison_figure,
)
from .repair import RepairConfig, detect_and_fix_sheet_switches
from .solver import SnapConfig
from .tifxyz_io import export_obj, export_vc3d_points_json, read_tifxyz, write_tifxyz
from .tiled import TileConfig, inpaint_holes_tiled, snap_surface_tiled


def _parse_crop(crop_str: Optional[str]) -> Optional[tuple[int, int, int, int]]:
    if not crop_str:
        return None
    parts = [int(p.strip()) for p in crop_str.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--crop must be 'r0,r1,c0,c1'")
    return (parts[0], parts[1], parts[2], parts[3])


def _load_mesh(path: str, crop: Optional[tuple[int, int, int, int]], upsample: int = 1):
    mesh = read_tifxyz(path)
    if crop is not None:
        mesh = mesh.crop(*crop)
    if upsample > 1:
        mesh = mesh.upsample(upsample)
    return mesh


def _add_common_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--mesh", required=True, help="Input tifxyz directory.")
    subparser.add_argument("--volume", required=True, help="OME-Zarr directory or HTTPS S3 URL.")
    subparser.add_argument("--out", required=True, help="Output tifxyz directory.")
    subparser.add_argument("--neighbor", action="append", default=[], help="Optional adjacent winding tifxyz directory (repeatable).")
    subparser.add_argument("--surface-pred", type=str, default=None, help="Optional neural surface-prediction OME-Zarr (e.g. surface_m7 / surface_recto).")
    subparser.add_argument("--surface-pred-weight", type=float, default=0.55, help="Fusion weight for --surface-pred in [0, 1] (default: 0.55).")
    subparser.add_argument("--level", type=int, default=0, help="OME-Zarr multiscale pyramid level (default: 0).")
    subparser.add_argument("--voxel-size-um", type=float, default=None, help="Override physical voxel size in micrometers (auto-inferred from OME-Zarr metadata/URL by default).")
    subparser.add_argument("--crop", type=str, default=None, help="Optional UV crop 'r0,r1,c0,c1'.")
    subparser.add_argument("--upsample", type=int, default=1, help="Optional integer UV sub-grid densification factor (default: 1).")
    subparser.add_argument("--tile-size", type=int, default=96, help="Tile size in UV cells for whole-scroll processing (default: 96).")
    subparser.add_argument("--overlap", type=int, default=16, help="Overlap in UV cells for raised-cosine tile blending (default: 16).")
    subparser.add_argument("--cache-dir", type=str, default=None, help="Optional local chunk cache directory.")
    subparser.add_argument("--write-mask", action="store_true", help="Also write VC3D mask.tif.")
    subparser.add_argument("--export-obj", type=str, default=None, help="Optional Wavefront .obj export path.")
    subparser.add_argument("--vc3d-points", type=str, default=None, help="Optional VC3D point-collection JSON output path for markers.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sheetsnap",
        description="CPU-only CT-guided (and Hybrid CT + Neural) global non-crossing surface snapping & whole-scroll hole/stripe inpainting for Vesuvius tifxyz meshes.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. snap
    s_snap = sub.add_parser("snap", help="Globally snap a tifxyz surface (single-tile or tiled whole-scroll) to the continuous papyrus sheet.")
    _add_common_args(s_snap)
    s_snap.add_argument("--radius", type=float, default=8.0, help="Normal search radius in voxels (default: 8.0).")
    s_snap.add_argument("--step", type=float, default=0.5, help="Normal sampling step in voxels (default: 0.5).")
    s_snap.add_argument("--mode", choices=["center", "recto_pos", "recto_neg"], default="center")
    s_snap.add_argument("--compare-fig", type=str, default=None, help="Optional side-by-side comparison PNG path.")

    # 2. inpaint
    s_inp = sub.add_parser("inpaint", help="Inpaint invalid -1 holes/stripes via C1 biharmonic bridge + CT/Hybrid snapping (supports tiled whole-scroll).")
    _add_common_args(s_inp)
    s_inp.add_argument("--max-hole-radius", type=int, default=12, help="Max fillable hole/stripe radius in UV cells.")
    s_inp.add_argument("--radius", type=float, default=8.0, help="CT snapping normal search radius in voxels.")
    s_inp.add_argument("--snap-whole", action="store_true", help="Also globally snap the entire mesh after bridging.")
    s_inp.add_argument("--compare-fig", type=str, default=None)

    # 3. fix-switches
    s_sw = sub.add_parser("fix-switches", help="Detect localized sheet-switch jumps/collisions and repair via CT/Hybrid bridging.")
    _add_common_args(s_sw)
    s_sw.add_argument("--jump-threshold", type=float, default=4.0, help="Normal-step jump threshold in voxels.")
    s_sw.add_argument("--min-winding-dist", type=float, default=4.0, help="Min allowed distance to neighbor winding in voxels.")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    crop = _parse_crop(args.crop)
    mesh = _load_mesh(args.mesh, crop, upsample=args.upsample)
    vol = OmeZarrVolume(args.volume, level=args.level, voxel_size_um=args.voxel_size_um, disk_cache_dir=args.cache_dir)
    pred_cache = (Path(args.cache_dir) / "surface_pred") if args.cache_dir else None
    pred_vol = (
        OmeZarrVolume(args.surface_pred, level=args.level, voxel_size_um=args.voxel_size_um, disk_cache_dir=pred_cache)
        if args.surface_pred
        else None
    )
    neighbors = [read_tifxyz(n) for n in args.neighbor]
    tcfg = TileConfig(tile_size=args.tile_size, overlap=args.overlap)

    if args.cmd == "snap":
        cfg = SnapConfig(
            profile=SheetProfileConfig(search_radius_vx=args.radius, step_vx=args.step, mode=args.mode),
            surface_pred_weight=args.surface_pred_weight,
        )
        res = snap_surface_tiled(
            mesh,
            vol,
            config=cfg,
            tile_config=tcfg,
            neighbor_meshes=neighbors or None,
            surface_pred_volume=pred_vol,
        )
        write_tifxyz(res.mesh, args.out, write_mask=args.write_mask)
        if args.export_obj:
            export_obj(res.mesh, args.export_obj)
        if args.vc3d_points:
            # Export largest displacement hotspots (> p95) for quick VC3D visual QA
            import numpy as np
            abs_d = np.abs(res.offsets_vx)
            thr = float(np.percentile(abs_d[res.mesh.valid], 98)) if np.any(res.mesh.valid) else 0.0
            hot = res.mesh.valid & (abs_d >= max(thr, 1.0))
            export_vc3d_points_json(
                res.mesh.xyz[hot],
                args.vc3d_points,
                collection_name="sheetsnap_large_shifts",
                metadata={"threshold_vx": thr, "mesh": res.mesh.name},
            )

        orig_align = compute_surface_ct_alignment(mesh, vol)
        snap_align = compute_surface_ct_alignment(res.mesh, vol)
        summary = {"snap_stats": res.stats, "before": orig_align, "after": snap_align}

        if args.compare_fig:
            peak_res = local_peak_snap(mesh, vol, search_radius_vx=args.radius, step_vx=args.step)
            renders = {
                "Original": render_surface_volume(mesh, vol),
                "Local Peak Snap": render_surface_volume(peak_res.mesh, vol),
                "SheetSnap (Ours)": render_surface_volume(res.mesh, vol),
            }
            ct_slice, bounds, z_s, contours = extract_xy_cross_section(
                {"Original": mesh, "Local Peak Snap": peak_res.mesh, "SheetSnap (Ours)": res.mesh},
                vol,
            )
            save_snapping_comparison_figure(
                title=f"SheetSnap Comparison: {mesh.name}",
                renders=renders,
                ct_slice=ct_slice,
                bounds=bounds,
                z_slice=z_s,
                contours=contours,
                out_path=args.compare_fig,
            )
            summary["fiber_metrics"] = {k: compute_fiber_metrics(*v) for k, v in renders.items()}

        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "inpaint":
        rcfg = RepairConfig(
            max_hole_radius_cells=args.max_hole_radius,
            snap_config=SnapConfig(
                profile=SheetProfileConfig(search_radius_vx=args.radius),
                surface_pred_weight=args.surface_pred_weight,
            ),
        )
        res = inpaint_holes_tiled(
            mesh,
            vol,
            config=rcfg,
            tile_config=tcfg,
            neighbor_meshes=neighbors or None,
            surface_pred_volume=pred_vol,
            snap_whole_mesh=args.snap_whole,
        )
        write_tifxyz(res.mesh, args.out, write_mask=args.write_mask)
        if args.export_obj:
            export_obj(res.mesh, args.export_obj)
        if args.vc3d_points:
            import numpy as np
            pts = res.mesh.xyz[res.repaired_mask] if res.repaired_mask.any() else np.zeros((0, 3), dtype=np.float32)
            export_vc3d_points_json(
                pts,
                args.vc3d_points,
                collection_name="sheetsnap_inpainted_cells",
                color_rgb=(0.0, 1.0, 0.5),
                metadata={"repaired_cells": int(res.repaired_mask.sum()), "mesh": res.mesh.name},
            )
        if args.compare_fig:
            harm = geometric_harmonic_inpaint(mesh, fill_mask=res.repaired_mask)
            renders = {
                "Original (with gaps)": render_surface_volume(mesh, vol),
                "Geometric Harmonic": render_surface_volume(harm.mesh, vol),
                "SheetSnap (Ours)": render_surface_volume(res.mesh, vol),
            }
            ct_slice, bounds, z_s, contours = extract_xy_cross_section(
                {"Original": mesh, "Geometric Harmonic": harm.mesh, "SheetSnap (Ours)": res.mesh},
                vol,
            )
            save_snapping_comparison_figure(
                title=f"SheetSnap Hole/Stripe Inpainting: {mesh.name}",
                renders=renders,
                ct_slice=ct_slice,
                bounds=bounds,
                z_slice=z_s,
                contours=contours,
                out_path=args.compare_fig,
            )
        print(json.dumps(res.stats, indent=2))
        return 0

    if args.cmd == "fix-switches":
        rcfg = RepairConfig(
            normal_step_jump_threshold_vx=args.jump_threshold,
            min_neighbor_winding_dist_vx=args.min_winding_dist,
            snap_config=SnapConfig(surface_pred_weight=args.surface_pred_weight),
        )
        res = detect_and_fix_sheet_switches(
            mesh,
            vol,
            config=rcfg,
            neighbor_meshes=neighbors or None,
            surface_pred_volume=pred_vol,
            tile_config=tcfg,
        )
        write_tifxyz(res.mesh, args.out, write_mask=args.write_mask)
        if args.export_obj:
            export_obj(res.mesh, args.export_obj)
        if args.vc3d_points:
            import numpy as np
            pts = res.mesh.xyz[res.repaired_mask] if res.repaired_mask.any() else np.zeros((0, 3), dtype=np.float32)
            export_vc3d_points_json(
                pts,
                args.vc3d_points,
                collection_name="sheetsnap_fixed_switches",
                color_rgb=(1.0, 0.25, 0.25),
                metadata={"repaired_cells": int(res.repaired_mask.sum()), "mesh": res.mesh.name},
            )
        print(json.dumps(res.stats, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
