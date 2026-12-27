"""Command-line interface for SheetSnap (VC3D / Vesuvius tifxyz + OME-Zarr surface refinement)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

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
from .repair import recurring_stripes, RepairConfig, detect_and_fix_sheet_switches
from .review import priority_switch_mask
from .stripe_guard import screen_stripes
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
        if mesh.valid.size * upsample**2 > 1_000_000:
            raise ValueError("Apply --crop before large untiled upsampling")
        mesh = mesh.upsample(upsample)
    return mesh


def _add_common_args(subparser: argparse.ArgumentParser, require_volume: bool = True) -> None:
    subparser.add_argument("--mesh", required=True, help="Input tifxyz directory.")
    subparser.add_argument("--volume", required=require_volume, help="OME-Zarr directory or HTTPS S3 URL.")
    subparser.add_argument("--out", required=True, help="Output tifxyz directory.")
    subparser.add_argument("--neighbor", action="append", default=[], help="Optional adjacent winding tifxyz directory (repeatable).")
    subparser.add_argument("--surface-pred", type=str, default=None, help="Optional neural surface-prediction OME-Zarr (e.g. surface_m7 / surface_recto).")
    subparser.add_argument("--surface-pred-weight", type=float, default=0.55, help="Fusion weight for --surface-pred in [0, 1] (default: 0.55).")
    subparser.add_argument("--level", type=int, default=0, help="Mesh CLI accepts level 0 only.")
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
        description="CPU-only CT-guided (and Hybrid CT + Neural) surface refinement and hole/stripe inpainting for Vesuvius tifxyz meshes.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. snap
    s_snap = sub.add_parser("snap", help="Refine a tifxyz surface along its normals using an approximate grid solver.")
    _add_common_args(s_snap)
    s_snap.add_argument("--radius", type=float, default=8.0, help="Normal search radius in voxels (default: 8.0).")
    s_snap.add_argument("--step", type=float, default=0.5, help="Normal sampling step in voxels (default: 0.5).")
    s_snap.add_argument("--mode", choices=["center", "recto_pos", "recto_neg"], default="center")
    s_snap.add_argument("--compare-fig", type=str, default=None, help="Optional side-by-side comparison PNG path.")

    # 2. inpaint
    s_inp = sub.add_parser("inpaint", help="Inpaint invalid -1 holes/stripes via discrete biharmonic bridge + CT/Hybrid snapping (supports tiled whole-scroll).")
    _add_common_args(s_inp, require_volume=False)
    s_inp.add_argument("--max-hole-radius", type=int, default=12, help="Max fillable hole/stripe radius in UV cells.")
    s_inp.add_argument("--stripe-width", type=int, help="Only fill recurring flanked horizontal gaps of exactly this width.")
    s_inp.add_argument("--guard-stripes", action="store_true",
                        help="Defer suspicious geometry-only stripe rows and save stripe_review.csv.")
    s_inp.add_argument("--geometry-only", action="store_true", help="Bridge only. No volume or CT sampling.")
    s_inp.add_argument("--sheet-thickness-um", type=float, default=55.0)
    s_inp.add_argument("--radius", type=float, default=8.0, help="CT snapping normal search radius in voxels.")
    s_inp.add_argument("--snap-whole", action="store_true", help="Also refine known vertices after bridging.")
    s_inp.add_argument("--compare-fig", type=str, default=None)

    # 3. fix-switches
    s_sw = sub.add_parser("fix-switches", allow_abbrev=False,
                          help="Mark possible sheet switches for review. Default leaves coordinates unchanged.")
    _add_common_args(s_sw, require_volume=False)
    s_sw.add_argument("--propose-repair", action="store_true",
                      help="Experimentally edit interior patches using --volume. Inspect every change.")
    s_sw.add_argument("--priority-points", action="store_true",
                      help="Export only strong, coherent steps as VC3D markers. Can miss true switches.")
    s_sw.add_argument("--jump-threshold", type=float, default=4.0, help="Normal-step jump threshold in voxels.")
    s_sw.add_argument("--min-winding-dist", type=float, default=4.0, help="Flag proximity to neighbor vertices or faces below this distance in voxels.")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    geom = getattr(args, "geometry_only", False)
    review = args.cmd == "fix-switches" and not args.propose_repair
    if args.cmd == "fix-switches":
        if args.priority_points and not args.vc3d_points:
            parser.error("--priority-points requires --vc3d-points")
        if args.upsample != 1:
            parser.error("Switch review requires the native grid. Omit --upsample.")
        if args.propose_repair and not args.volume:
            parser.error("--propose-repair requires --volume")
        if review and (args.volume or args.surface_pred):
            print("Review only. CT and predictions are ignored. No repairs requested.", file=sys.stderr)
    if getattr(args, "guard_stripes", False) and (not geom or not args.stripe_width or args.upsample != 1):
        parser.error("--guard-stripes requires --geometry-only and --stripe-width on a native grid")
    if not review and not geom and not args.volume:
        parser.error("--volume is required unless using --geometry-only")
    if geom and (args.compare_fig or args.surface_pred or args.snap_whole or args.neighbor):
        parser.error("--geometry-only cannot use CT comparisons, snapping or neighbor constraints")
    if args.level != 0:
        parser.error("Only level 0 is supported for level-0 mesh coordinates. Resample explicitly before use.")
    if Path(args.mesh).resolve() == Path(args.out).resolve():
        parser.error("Use a separate output directory to preserve the original")
    if Path(args.out).is_dir() and any(Path(args.out).iterdir()):
        parser.error("Choose a new or empty output directory")
    if args.upsample < 1 or not 0 <= args.surface_pred_weight <= 1:
        parser.error("Expected positive upsampling and prediction weight between 0 and 1")
    crop = _parse_crop(args.crop)
    mesh = _load_mesh(args.mesh, crop, upsample=args.upsample)
    large = mesh.valid.size > 1_000_000
    if large and (getattr(args, "compare_fig", None) or args.cmd == "fix-switches"):
        parser.error("Full-grid rendering and switch detection require a smaller --crop")
    vol = None if geom or review else OmeZarrVolume(args.volume, level=args.level, voxel_size_um=args.voxel_size_um, disk_cache_dir=args.cache_dir)
    pred_cache = (Path(args.cache_dir) / "surface_pred") if args.cache_dir else None
    pred_vol = (
        OmeZarrVolume(args.surface_pred, level=args.level, voxel_size_um=args.voxel_size_um, disk_cache_dir=pred_cache)
        if args.surface_pred and not review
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
            abs_d = np.abs(res.offsets_vx)
            thr = float(np.percentile(abs_d[res.mesh.valid], 98)) if np.any(res.mesh.valid) else 0.0
            hot = res.mesh.valid & (abs_d >= max(thr, 1.0))
            export_vc3d_points_json(
                res.mesh.xyz[hot],
                args.vc3d_points,
                collection_name="sheetsnap_large_shifts",
                metadata={"threshold_vx": thr, "mesh": res.mesh.name},
            )

        orig_align = None if large else compute_surface_ct_alignment(mesh, vol)
        snap_align = None if large else compute_surface_ct_alignment(res.mesh, vol)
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
        mask, starts = (recurring_stripes(mesh.valid, args.stripe_width)
                        if args.stripe_width is not None else (None, None))
        rcfg = RepairConfig(
            use_ct_snap=not geom,
            max_hole_radius_cells=args.max_hole_radius,
            snap_config=SnapConfig(
                profile=SheetProfileConfig(search_radius_vx=args.radius, sheet_thickness_um=args.sheet_thickness_um),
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
            fill_mask=mask,
            snap_whole_mesh=args.snap_whole,
        )
        if args.guard_stripes:
            rejected, records = screen_stripes(mesh, res.mesh, mask, starts, args.stripe_width)
            res.repaired_mask[rejected] = False
            res.mesh.valid[rejected] = False
            for axis in (res.mesh.x, res.mesh.y, res.mesh.z):
                axis[rejected] = -1
            res.stats.update(repaired_cells=int(res.repaired_mask.sum()),
                             deferred_runs=len(records), deferred_cells=int(rejected.sum()))
        write_tifxyz(res.mesh, args.out, write_mask=args.write_mask)
        if args.guard_stripes:
            with (Path(args.out) / "stripe_review.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(("uv_row", "start_column", "end_column_exclusive", "reasons"))
                writer.writerows(records)
        if args.export_obj:
            export_obj(res.mesh, args.export_obj)
        if args.vc3d_points:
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
        if starts is not None:
            res.stats["stripe_starts"] = starts
        if vol is not None:
            res.stats.update(source_reads=vol.source_reads, bytes_read=vol.bytes_read, disk_hits=vol.disk_hits)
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
            propose_repair=args.propose_repair,
        )
        if res.suspect_mask is None:
            raise RuntimeError("Missing switch review mask")
        changed = mesh.valid & np.any(res.mesh.xyz != mesh.xyz, axis=-1)
        if not np.array_equal(mesh.valid, res.mesh.valid) or np.any(changed & ~res.repaired_mask):
            raise RuntimeError("Switch proposal changed geometry outside the proposed region")
        if review and np.any(changed):
            raise RuntimeError("Review mode cannot change coordinates")
        priority = priority_switch_mask(mesh, res.suspect_mask)
        markers = priority if args.priority_points else res.suspect_mask
        report = dict(res.stats, priority_cells=int(priority.sum()),
                      marker_mode=("priority" if args.priority_points else "raw") if args.vc3d_points else None,
                      mode="review" if review else "experimental_proposal",
                      changed_cells=int(changed.sum()), crop=crop,
                      warning="Raw flags can be false alarms. No flags does not establish winding identity.")
        report["proposed_cells"] = report.pop("repaired_cells", int(res.repaired_mask.sum()))
        out = write_tifxyz(res.mesh, args.out, write_mask=args.write_mask)
        np.save(out / "switch_suspects.npy", res.suspect_mask, allow_pickle=False)
        np.save(out / "switch_priority.npy", priority, allow_pickle=False)
        np.save(out / "switch_changed.npy", changed, allow_pickle=False)
        (out / "switch_review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.export_obj:
            export_obj(res.mesh, args.export_obj)
        if args.vc3d_points:
            export_vc3d_points_json(
                mesh.xyz[markers],
                args.vc3d_points,
                collection_name="sheetsnap_priority" if args.priority_points else "sheetsnap_original_suspects",
                color_rgb=(1.0, 0.25, 0.25),
                metadata={"suspect_cells": int(res.suspect_mask.sum()), "mesh": mesh.name},
            )
        print(json.dumps(report, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
