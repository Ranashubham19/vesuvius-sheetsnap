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
from .repair import RepairConfig, detect_and_fix_sheet_switches, inpaint_holes_ct_guided
from .solver import SnapConfig, snap_surface_global
from .tifxyz_io import export_obj, read_tifxyz, write_tifxyz


def _parse_crop(crop_str: Optional[str]) -> Optional[tuple[int, int, int, int]]:
    if not crop_str:
        return None
    parts = [int(p.strip()) for p in crop_str.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--crop must be 'r0,r1,c0,c1'")
    return (parts[0], parts[1], parts[2], parts[3])


def _load_mesh(path: str, crop: Optional[tuple[int, int, int, int]]):
    mesh = read_tifxyz(path)
    if crop is not None:
        mesh = mesh.crop(*crop)
    return mesh


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sheetsnap",
        description="CPU-only CT-guided global non-crossing surface snapping & hole/stripe inpainting for Vesuvius tifxyz meshes.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. snap
    s_snap = sub.add_parser("snap", help="Globally snap a tifxyz surface to the continuous CT papyrus sheet.")
    s_snap.add_argument("--mesh", required=True, help="Input tifxyz directory.")
    s_snap.add_argument("--volume", required=True, help="OME-Zarr directory or HTTPS S3 URL.")
    s_snap.add_argument("--out", required=True, help="Output tifxyz directory.")
    s_snap.add_argument("--neighbor", action="append", default=[], help="Optional adjacent winding tifxyz directory (repeatable).")
    s_snap.add_argument("--crop", type=str, default=None, help="Optional UV crop 'r0,r1,c0,c1'.")
    s_snap.add_argument("--radius", type=float, default=8.0, help="Normal search radius in voxels (default: 8.0).")
    s_snap.add_argument("--step", type=float, default=0.5, help="Normal sampling step in voxels (default: 0.5).")
    s_snap.add_argument("--mode", choices=["center", "recto_pos", "recto_neg"], default="center")
    s_snap.add_argument("--cache-dir", type=str, default=None, help="Optional local chunk cache directory.")
    s_snap.add_argument("--write-mask", action="store_true", help="Also write VC3D mask.tif.")
    s_snap.add_argument("--export-obj", type=str, default=None, help="Optional Wavefront .obj export path.")
    s_snap.add_argument("--compare-fig", type=str, default=None, help="Optional side-by-side comparison PNG path.")

    # 2. inpaint
    s_inp = sub.add_parser("inpaint", help="Inpaint invalid -1 holes/stripes via biharmonic bridge + CT-guided snapping.")
    s_inp.add_argument("--mesh", required=True, help="Input tifxyz directory.")
    s_inp.add_argument("--volume", required=True, help="OME-Zarr directory or HTTPS S3 URL.")
    s_inp.add_argument("--out", required=True, help="Output tifxyz directory.")
    s_inp.add_argument("--neighbor", action="append", default=[], help="Optional adjacent winding tifxyz directory.")
    s_inp.add_argument("--crop", type=str, default=None, help="Optional UV crop 'r0,r1,c0,c1'.")
    s_inp.add_argument("--max-hole-radius", type=int, default=12, help="Max fillable hole/stripe radius in UV cells.")
    s_inp.add_argument("--radius", type=float, default=8.0, help="CT snapping normal search radius in voxels.")
    s_inp.add_argument("--snap-whole", action="store_true", help="Also globally snap the entire mesh after bridging.")
    s_inp.add_argument("--cache-dir", type=str, default=None)
    s_inp.add_argument("--compare-fig", type=str, default=None)

    # 3. fix-switches
    s_sw = sub.add_parser("fix-switches", help="Detect localized sheet-switch jumps/collisions and repair via CT-guided bridging.")
    s_sw.add_argument("--mesh", required=True)
    s_sw.add_argument("--volume", required=True)
    s_sw.add_argument("--out", required=True)
    s_sw.add_argument("--neighbor", action="append", default=[])
    s_sw.add_argument("--crop", type=str, default=None)
    s_sw.add_argument("--jump-threshold", type=float, default=4.0, help="Normal-step jump threshold in voxels.")
    s_sw.add_argument("--min-winding-dist", type=float, default=4.0, help="Min allowed distance to neighbor winding in voxels.")
    s_sw.add_argument("--cache-dir", type=str, default=None)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    crop = _parse_crop(getattr(args, "crop", None))
    mesh = _load_mesh(args.mesh, crop)
    vol = OmeZarrVolume(args.volume, disk_cache_dir=getattr(args, "cache_dir", None))
    neighbors = [read_tifxyz(n) for n in getattr(args, "neighbor", [])]

    if args.cmd == "snap":
        cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=args.radius, step_vx=args.step, mode=args.mode))
        res = snap_surface_global(mesh, vol, config=cfg, neighbor_meshes=neighbors or None)
        write_tifxyz(res.mesh, args.out, write_mask=args.write_mask)
        if args.export_obj:
            export_obj(res.mesh, args.export_obj)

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
            snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=args.radius)),
        )
        res = inpaint_holes_ct_guided(mesh, vol, config=rcfg, neighbor_meshes=neighbors or None, snap_whole_mesh=args.snap_whole)
        write_tifxyz(res.mesh, args.out)
        if args.compare_fig:
            harm = geometric_harmonic_inpaint(mesh, fill_mask=res.repaired_mask)
            renders = {
                "Original (with gaps)": render_surface_volume(mesh, vol),
                "Harmonic (VC3D-style)": render_surface_volume(harm.mesh, vol),
                "SheetSnap (Ours)": render_surface_volume(res.mesh, vol),
            }
            ct_slice, bounds, z_s, contours = extract_xy_cross_section(
                {"Original": mesh, "Harmonic (VC3D-style)": harm.mesh, "SheetSnap (Ours)": res.mesh},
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
        )
        res = detect_and_fix_sheet_switches(mesh, vol, config=rcfg, neighbor_meshes=neighbors or None)
        write_tifxyz(res.mesh, args.out)
        print(json.dumps(res.stats, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
