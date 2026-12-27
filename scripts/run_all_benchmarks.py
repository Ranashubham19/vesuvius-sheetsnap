"""Recompute the seven local experiments. Published meshes are geometric proxies."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json
import os
import time
import tempfile

import numpy as np
from scipy.spatial import cKDTree

from sheetsnap import __version__
from sheetsnap.baselines import (geometric_dist_straight_inpaint, geometric_harmonic_inpaint,
                                  local_peak_snap, local_peak_snap_smoothed)
from sheetsnap.ct_profile import SheetProfileConfig, compute_normals
from sheetsnap.omezarr import OmeZarrVolume
from sheetsnap.render import (compute_fiber_metrics, compute_surface_ct_alignment,
                              extract_xy_cross_section, render_surface_volume,
                              save_snapping_comparison_figure)
from sheetsnap.repair import RepairConfig, inpaint_holes_ct_guided, recurring_stripes
from sheetsnap.solver import SnapConfig, snap_surface_global
from sheetsnap.tifxyz_io import export_vc3d_points_json, fetch_s3_tifxyz, write_tifxyz
from sheetsnap.tiled import TileConfig, inpaint_holes_tiled, snap_surface_tiled

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"
CACHE = Path(os.environ.get("SHEETSNAP_CACHE", ROOT / "data_cache"))
OUT = DOC / "outputs"
INPUTS = json.loads((DOC / "inputs.json").read_text(encoding='utf-8'))
FIGURES = [
    "pherc0139_9um_w025_snap", "pherc1447_8um_w058_snap", "pherc1667_2um_w012_snap",
    "pherc0139_9um_stripe_inpaint", "pherc0139_hybrid_m7_fusion",
    "pherc0139_real_hole_hybrid_repair", "phercparis4_2um_issue2923_real_stripe",
]


def load_mesh(name):
    return fetch_s3_tifxyz(INPUTS["meshes"][name], CACHE / "meshes" / name, INPUTS["bucket"])


def volume(name):
    return OmeZarrVolume(INPUTS["bucket"] + "/" + INPUTS["volumes"][name],
                         disk_cache_dir=CACHE / "chunks", max_cache_chunks=64)


def rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a.astype(float) - b)**2, axis=-1))))


def sample(vol, mesh, mask):
    return vol.sample_trilinear(mesh.x[mask], mesh.y[mask], mesh.z[mask])


def hide(ref, start, end):
    """Erase native coordinates before fitting, computing normals, or measuring spacing."""
    assert ref.valid.all() and 0 < start < end < ref.shape[1]
    mesh = ref.copy()
    mesh.valid[:, start:end] = False
    for a in (mesh.x, mesh.y, mesh.z):
        a[~mesh.valid] = -1
    mesh.meta = {}
    mesh.update_metadata()
    return mesh


def check_support(mesh, result, target):
    assert np.array_equal(result.valid, mesh.valid | target)
    assert np.array_equal(result.xyz[~target].view("u4"), mesh.xyz[~target].view("u4"))
    assert np.isfinite(result.xyz[target]).all() and (result.xyz[target] >= 0).all()


def figure(number, title, subtitle, methods, vol, factor, z=None):
    renders = {k: render_surface_volume(m, vol, upsample=factor) for k, m in methods.items()}
    image, bounds, z, contours = extract_xy_cross_section(methods, vol, z_slice=z, upsample=6)
    path = DOC / "figures" / f"exp{number}_{FIGURES[number-1]}.png"
    save_snapping_comparison_figure(title, renders, image, bounds, z, contours, path, subtitle=subtitle)
    return dict(figure=path.relative_to(ROOT).as_posix(), z_slice=z, render_factor=factor,
                texture={k: compute_fiber_metrics(*v) for k, v in renders.items()})


def unary(config):
    # Retain profile filtering, confidence, anchor, valley and neighbor terms.
    return replace(config, mrf_smooth_weight=0., mrf_jump_penalty=0.,
                   membrane_weight=0., biharmonic_weight=0.)


def snap_methods(mesh, vol, cfg, neighbors, sm_radius, pred=None):
    radius = cfg.profile.search_radius_vx
    methods = {
        "Input": mesh,
        "Profile peak": local_peak_snap(mesh, vol, radius).mesh,
        "Smoothed peak": local_peak_snap_smoothed(mesh, vol, sm_radius, spatial_smooth_sigma=1.2).mesh,
        "CT": snap_surface_global(mesh, vol, cfg, neighbor_meshes=neighbors).mesh,
    }
    if pred is not None:
        for name, option in [("CT+m7 unary", unary(cfg)), ("CT+m7", cfg)]:
            methods[name] = snap_surface_global(mesh, vol, option, neighbor_meshes=neighbors,
                                                surface_pred_volume=pred).mesh
    return methods


def perturb(mesh):
    rng = np.random.default_rng(123)
    normals, _ = compute_normals(mesh)
    h, w = mesh.shape
    r, c = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    drift = 2.2*np.sin(1.8*r+0.5) + 1.5*np.cos(2*c) + rng.normal(0., 0.8, size=(h, w))
    noisy = mesh.copy()
    for i, axis in enumerate("xyz"):
        a = getattr(noisy, axis)
        a[mesh.valid] = (a + drift * normals[..., i])[mesh.valid]
    return noisy


def snapping(number, key, name, half, densify, config, sm_radius, neighbors=None, pred=None):
    source = load_mesh(key)
    vol = volume(key)
    r, c = (int(np.median(i)) for i in np.where(source.valid))
    box = [r-half, r+half, c-half, c+half]
    native = source.crop(*box)
    mesh = native.upsample(densify)
    methods = snap_methods(mesh, vol, config, neighbors, sm_radius, pred)
    info = dict(source=key, roi=box, grid=list(mesh.shape), densify=densify, config=asdict(config),
                voxel_um=vol.voxel_size_um, smoothed_peak_radius=sm_radius, methods={})
    factor = 16 if number == 3 else 10
    info.update(figure(number, name + "  /  CT surface refinement",
                       f"Profile search ±{config.profile.search_radius_vx:g} vx   ·   Smoothed peak ±{sm_radius:g} vx   ·   Normal step threshold 3 vx",
                       dict(list(methods.items())[:4]), vol, factor))
    tree = cKDTree(neighbors[0].xyz[neighbors[0].valid]) if neighbors else None
    for label, m in methods.items():
        row = compute_surface_ct_alignment(m, vol)
        if pred is not None:
            score = sample(pred, m, m.valid) / 255.
            row.update(m7_mean=float(score.mean()), m7_over_half_pct=float(100*(score > 0.5).mean()))
        if tree:
            d = tree.query(m.xyz[m.valid])[0]
            row.update(nearest_vertex_min_vx=float(d.min()), vertex_under4_pct=float(100*(d < 4).mean()))
        info["methods"][label] = row
    print(f"Exp {number}  {name}  {box}", flush=True)
    return info, native, vol, methods


def hybrid_check(mesh, vol, methods, cfg, neighbors, pred):
    trial = snap_methods(perturb(mesh), vol, cfg, neighbors, 5., pred)
    recovery = {k: rmse(m.xyz[mesh.valid], mesh.xyz[mesh.valid]) for k, m in trial.items()}
    tiles = TileConfig(tile_size=23, overlap=11, evict_cache_between_tiles=False)
    tiled = snap_surface_tiled(mesh, vol, config=cfg, tile_config=tiles, neighbor_meshes=neighbors,
                               surface_pred_volume=pred)
    assert tiled.stats["tiles_processed"] == 9 and mesh.shape == (47, 47)
    err = np.linalg.norm(tiled.mesh.xyz - methods["CT+m7"].xyz, axis=-1)
    # Midpoints of adjacent tile overlaps [12,23), [24,35).
    r, c = np.indices(mesh.shape)
    seam = mesh.valid & (np.isin(r, [17, 29]) | np.isin(c, [17, 29]))
    info = figure(5, "PHerc0139 w025  /  CT and surface m7",
                  "m7 is an input to both hybrid variants. Agreement measures alignment with that input.",
                  {k: methods[k] for k in ("Input", "CT", "CT+m7 unary", "CT+m7")}, vol, 10)
    info.update(tile=asdict(tiles), tiles=9, starts=[0, 12, 24],
                seam_n=int(seam.sum()), seam_rmse_vx=float(np.sqrt(np.mean(err[seam]**2))),
                all_rmse_vx=float(np.sqrt(np.mean(err[mesh.valid]**2))), max_vx=float(err[mesh.valid].max()))
    return recovery, info


def holdout(ref, start, end, vol, cfg, neighbors=None):
    masked = hide(ref, start, end)
    target = ~masked.valid
    rep = inpaint_holes_ct_guided(masked, vol, config=RepairConfig(snap_config=cfg),
                                  fill_mask=target, neighbor_meshes=neighbors)
    row = dict(hidden_columns=[start, end], n=int(target.sum()))
    for name, m in [("bridge", rep.bridge_mesh), ("ct", rep.mesh)]:
        check_support(masked, m, target)
        row[name+"_rmse"] = rmse(m.xyz[target], ref.xyz[target])
        row[name+"_brightness"] = float(sample(vol, m, target).mean())
    return row


def repair(number, title, mesh, vol, config, roi, neighbors=None, pred=None, reference=None):
    target = ~mesh.valid
    assert int(target.sum()) == {4: 96, 6: 9, 7: 192}[number]
    cfg = RepairConfig(max_hole_radius_cells=8, snap_config=config)
    options = dict(fill_mask=target, neighbor_meshes=neighbors, snap_whole_mesh=False)
    solve = inpaint_holes_ct_guided
    if number == 6:
        solve = inpaint_holes_tiled
        options["tile_config"] = TileConfig(tile_size=16, overlap=6, evict_cache_between_tiles=False)
    ds = geometric_dist_straight_inpaint(mesh, target, max_nfev=400)
    ct = solve(mesh, vol, config=cfg, **options)
    methods = {"Harmonic": geometric_harmonic_inpaint(mesh, target).mesh,
               "Dist+Straight": ds.mesh, "Thin plate": ct.bridge_mesh, "CT": ct.mesh}
    if pred is not None:
        for key, option in [("CT+m7 unary", unary(config)), ("CT+m7", config)]:
            methods[key] = solve(mesh, vol, config=replace(cfg, snap_config=option),
                                 surface_pred_volume=pred, **options).mesh
    info = dict(roi=roi, config=asdict(cfg), dist_straight=ds.stats["components"],
                filled=int(target.sum()), changed_known=0, methods={}, voxel_um=vol.voxel_size_um)
    threshold = 5. if number == 7 else 3.
    info["jump_threshold_vx"] = threshold
    for label, m in methods.items():
        check_support(mesh, m, target)
        values = sample(vol, m, target)
        row = dict(ct_mean=float(values.mean()), ct_p10=float(np.percentile(values, 10)),
                   ct_median=float(np.median(values)),
                   jump_pct=compute_surface_ct_alignment(m, vol, threshold)["jump_edge_pct"])
        if pred is not None:
            m7 = sample(pred, m, target) / 255.
            row.update(m7_mean=float(m7.mean()), m7_over_half_pct=float(100*(m7 > .5).mean()))
        if reference is not None:
            normals, _ = compute_normals(reference)
            diff = m.xyz[target] - reference.xyz[target]
            row.update(rmse_vx=rmse(m.xyz[target], reference.xyz[target]),
                       normal_rmse_vx=float(np.sqrt(np.mean(np.sum(diff*normals[target], axis=1)**2))))
        info["methods"][label] = row
    shift = np.linalg.norm(ct.mesh.xyz[target] - ct.bridge_mesh.xyz[target], axis=1)
    info.update(ct_shift_mean_vx=float(shift.mean()), ct_shift_max_vx=float(shift.max()))
    panels = {"Input": mesh, **{key: methods[key] for key in ("Dist+Straight", "Thin plate", "CT")}}
    if pred is not None:
        panels["CT+m7"] = methods["CT+m7"]
    z = int(round(float(np.median(ct.bridge_mesh.z[target]))))
    info.update(figure(number, title, "Shared contrast   ·   Fixed known coordinates   ·   Slice selected from the geometric bridge",
                       panels, vol, 20, z=z))
    if number in (6, 7):
        chosen = methods["CT+m7"] if pred is not None else ct.mesh
        if number == 7:
            write_tifxyz(ct.bridge_mesh, OUT / "exp7-bridge.tifxyz")
        write_tifxyz(chosen, OUT / f"exp{number}.tifxyz")
        export_vc3d_points_json(chosen.xyz[target], OUT / f"exp{number}.vc3d.json",
                                collection_name=f"SheetSnap_exp{number}", metadata={"roi": roi})
    print(f"Exp {number}  {info['filled']} targets  {info['dist_straight']}", flush=True)
    return info


def paris():
    source, vol = load_mesh("paris4"), volume("paris4")
    mask, starts = recurring_stripes(source.valid, 8)
    assert len(starts) == 43 and mask.sum() == 715536
    box = [1176, 1200, 6398, 6422]
    roi = source.crop(*box)
    assert np.array_equal(~roi.valid, mask[1176:1200, 6398:6422])
    cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=16., sheet_thickness_um=60.))
    info = repair(7, "PHercParis4  /  Issue #2923  /  Columns [6406, 6414) at 2.400 µm",
                  roi, vol, cfg, box)
    info.update(shape=list(source.shape), starts=starts, stripe_cells=int(mask.sum()),
                flank_distance_vx=float(np.median(np.linalg.norm(roi.xyz[:, 7]-roi.xyz[:, 16], axis=1))),
                approximate_gap_vx=float(8*roi.median_grid_spacing()))
    controls = []
    for r in [1120, 1144, 1168, 1192]:
        for c in [6340, 6364, 6382, 6414, 6438, 6462]:
            ref = source.crop(r, r+24, c, c+24)
            controls.append(dict(row=r, column=c, **holdout(ref, 8, 16, vol, cfg)))
    info["controls"] = controls
    return info, vol


def run():
    t0 = time.perf_counter()
    global OUT
    OUT.mkdir(exist_ok=True, parents=True)
    OUT = Path(tempfile.mkdtemp(prefix="run-", dir=OUT))
    print("Writing run artifacts to", OUT, flush=True)
    pred = volume("m7")
    nbr = [load_mesh("w026")]
    cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.), mrf_max_step_vx=2.5)
    one, ref, vol, methods = snapping(1, "w025", "PHerc0139 w025", 12, 2, cfg, 5., nbr, pred)
    one["perturbation_rmse_vx"], five = hybrid_check(methods["Input"], vol, methods, cfg, nbr, pred)
    two_cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=12., valley_barrier_weight=1.4),
                         mrf_smooth_weight=.45, mrf_max_step_vx=2.5)
    three_cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=16., sheet_thickness_um=60.))
    two, ref2, vol2, _ = snapping(2, "w058", "PHerc1447 w058", 12, 2, two_cfg, 5.)
    three, ref3, vol3, _ = snapping(3, "w012", "PHerc1667 w012", 4, 4, three_cfg, 10.)
    two["holdout"] = holdout(ref2, 10, 14, vol2, two_cfg)
    three["holdout"] = holdout(ref3, 3, 5, vol3, three_cfg)
    rep_cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.))
    four = repair(4, "PHerc0139 w025  /  Four withheld native columns", hide(ref, 10, 14),
                  vol, rep_cfg, one["roi"], nbr, pred, ref)
    box = [123, 147, 61, 85]
    six = repair(6, "PHerc0139 w025  /  Enclosed 3 × 3 gap", load_mesh("w025").crop(*box),
                 vol, rep_cfg, box, nbr, pred)
    seven, vol7 = paris()
    rows = [one, two, three, four, five, six, seven]
    results = dict(version=__version__, experiments=rows)
    files = [p for key in INPUTS["meshes"] for p in (CACHE / "meshes" / key).glob("*")
             if p.suffix in (".json", ".tif")]
    results["mesh_sha256"] = {p.relative_to(CACHE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(files)}
    timings = {"elapsed_s": time.perf_counter()-t0}
    for name, v in zip(["w025", "m7", "w058", "w012", "paris4"], [vol, pred, vol2, vol3, vol7]):
        timings[name] = dict(reads=v.source_reads, bytes=v.bytes_read, disk_hits=v.disk_hits)
    for path, obj in [(OUT/"timings.json", timings), (DOC/"benchmark_results.json", results)]:
        path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT.parent/"latest.txt").write_text(OUT.name, encoding="utf-8")
    print(timings, flush=True)


if __name__ == "__main__":
    run()
