"""Unit and physics-based verification tests for SheetSnap."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from sheetsnap.baselines import (
    geometric_dist_straight_inpaint,
    geometric_harmonic_inpaint,
    local_peak_snap,
    local_peak_snap_smoothed,
)
from sheetsnap.ct_profile import SheetProfileConfig
from sheetsnap.omezarr import OmeZarrVolume
from sheetsnap.repair import RepairConfig, detect_and_fix_sheet_switches, find_fillable_holes, inpaint_holes_ct_guided
from sheetsnap.solver import SnapConfig, snap_surface_global
from sheetsnap.tifxyz_io import TifxyzMesh, export_obj, export_vc3d_points_json, read_tifxyz, write_tifxyz
from sheetsnap.tiled import TileConfig, inpaint_holes_tiled, snap_surface_tiled


def _make_synthetic_zarr_scroll(
    tmp_path: Path,
    brighter_neighbor: bool = True,
    add_mineral_specks: bool = True,
) -> tuple[OmeZarrVolume, TifxyzMesh, TifxyzMesh]:
    """Create a local OME-Zarr v2 curved 3-winding cylindrical papyrus scroll with ground-truth surface."""
    vol_dir = tmp_path / "synth-8.0um.zarr"
    (vol_dir / "0").mkdir(parents=True)

    sz, sy, sx = 96, 128, 128
    zz, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    cx, cy = 64.0, 64.0
    r_grid = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    # True target papyrus sheet at radius R0 = 36 + subtle organic ripple 1.5*sin(z/10)
    r_true = 36.0 + 1.5 * np.sin(zz / 10.0)
    # Adjacent inner wrap at R0 - 10 (10 voxels away) and brighter outer wrap at R0 + 10
    r_inner = r_true - 10.0
    r_outer = r_true + 10.0

    # Background air ~55, target papyrus sheet peak ~155, outer wrap intentionally brighter (~195)
    vol_arr = np.full((sz, sy, sx), 55.0, dtype=np.float32)
    vol_arr += 100.0 * np.exp(-0.5 * ((r_grid - r_true) / 1.8) ** 2)
    vol_arr += 95.0 * np.exp(-0.5 * ((r_grid - r_inner) / 1.8) ** 2)
    outer_amp = 140.0 if brighter_neighbor else 95.0
    vol_arr += outer_amp * np.exp(-0.5 * ((r_grid - r_outer) / 1.8) ** 2)

    rng = np.random.default_rng(42)
    vol_arr += rng.normal(0.0, 4.0, size=vol_arr.shape).astype(np.float32)

    if add_mineral_specks:
        # Inject bright 1-voxel mineral grains scattered near the target sheet
        for _ in range(180):
            sz_i = int(rng.integers(4, sz - 4))
            sy_i = int(rng.integers(4, sy - 4))
            sx_i = int(rng.integers(4, sx - 4))
            vol_arr[sz_i, sy_i, sx_i] = 250.0

    vol_u8 = np.clip(vol_arr, 0, 255).astype(np.uint8)

    # Write minimal uncompressed Zarr v2 with 64^3 chunks
    ch = 64
    meta = {
        "shape": [sz, sy, sx],
        "chunks": [ch, ch, ch],
        "dtype": "|u1",
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
        "compressor": None,
        "zarr_format": 2,
    }
    (vol_dir / "0" / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
    (vol_dir / ".zattrs").write_text(json.dumps({"multiscales": [{"axes": [{"name": "z"}, {"name": "y"}, {"name": "x"}], "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]}]}]}), encoding="utf-8")

    for cz in range((sz + ch - 1) // ch):
        for cy_i in range((sy + ch - 1) // ch):
            for cx_i in range((sx + ch - 1) // ch):
                block = np.zeros((ch, ch, ch), dtype=np.uint8)
                sub = vol_u8[cz * ch : (cz + 1) * ch, cy_i * ch : (cy_i + 1) * ch, cx_i * ch : (cx_i + 1) * ch]
                block[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                p = vol_dir / "0" / str(cz) / str(cy_i) / str(cx_i)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(block.tobytes(order="C"))

    # Construct ground-truth target tifxyz mesh (24 x 36 grid covering an arc of the cylinder)
    h, w = 24, 36
    z_lin = np.linspace(12.0, 84.0, h, dtype=np.float64)
    theta_lin = np.linspace(-0.75, 0.75, w, dtype=np.float64)
    zg, tg = np.meshgrid(z_lin, theta_lin, indexing="ij")
    rg = 36.0 + 1.5 * np.sin(zg / 10.0)
    xg = cx + rg * np.cos(tg)
    yg = cy + rg * np.sin(tg)

    gt_mesh = TifxyzMesh(
        x=xg.astype(np.float32),
        y=yg.astype(np.float32),
        z=zg.astype(np.float32),
        valid=np.ones((h, w), dtype=bool),
        scale=(0.3, 0.3),
        name="gt_target",
    )
    gt_mesh.update_metadata()

    # Construct outer neighbor winding mesh at R0 + 10
    rg_out = rg + 10.0
    nbr_mesh = TifxyzMesh(
        x=(cx + rg_out * np.cos(tg)).astype(np.float32),
        y=(cy + rg_out * np.sin(tg)).astype(np.float32),
        z=zg.astype(np.float32),
        valid=np.ones((h, w), dtype=bool),
        scale=(0.3, 0.3),
        name="outer_neighbor",
    )
    nbr_mesh.update_metadata()

    volume = OmeZarrVolume(vol_dir)
    return volume, gt_mesh, nbr_mesh


def test_tifxyz_roundtrip_and_metadata(tmp_path: Path) -> None:
    h, w = 16, 20
    x = np.tile(np.linspace(10.0, 50.0, w, dtype=np.float32), (h, 1))
    y = np.tile(np.linspace(20.0, 60.0, h, dtype=np.float32)[:, None], (1, w))
    z = np.full((h, w), 100.0, dtype=np.float32)
    valid = np.ones((h, w), dtype=bool)
    valid[5:8, 6:10] = False

    mesh = TifxyzMesh(x=x, y=y, z=z, valid=valid, scale=(0.5, 0.5), name="unit_patch")
    out_dir = write_tifxyz(mesh, tmp_path / "out.tifxyz", write_mask=True)
    loaded = read_tifxyz(out_dir)

    assert loaded.shape == (h, w)
    assert np.array_equal(loaded.valid, valid)
    assert np.allclose(loaded.x[valid], x[valid])
    assert loaded.meta["format"] == "tifxyz"
    assert loaded.meta["bbox"][0][0] == pytest.approx(10.0)
    assert loaded.meta["bbox"][1][0] == pytest.approx(50.0)
    assert loaded.meta["area_vx2"] > 0.0

    obj_path = export_obj(loaded, tmp_path / "out.obj")
    assert obj_path.exists() and "f " in obj_path.read_text(encoding="utf-8")


def test_sheetsnap_beats_local_peak_with_brighter_adjacent_winding(tmp_path: Path) -> None:
    vol, gt, outer_nbr = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=True, add_mineral_specks=True)
    assert vol.voxel_size_um == pytest.approx(8.0)

    # Perturb ground-truth mesh radially by smooth drift + high-freq wiggle (~2.0 vx error)
    h, w = gt.shape
    cx, cy = 64.0, 64.0
    dx = gt.x - cx
    dy = gt.y - cy
    r_gt = np.sqrt(dx**2 + dy**2)
    ux, uy = dx / r_gt, dy / r_gt

    rng = np.random.default_rng(7)
    rr_idx, cc_idx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    drift = 1.8 * np.cos(1.5 * rr_idx) - 1.2 * np.sin(2.0 * cc_idx) + rng.normal(0.0, 0.7, size=(h, w))

    pert = gt.copy()
    pert.x = (gt.x + drift * ux).astype(np.float32)
    pert.y = (gt.y + drift * uy).astype(np.float32)

    # Search radius 12 voxels reaches the BRIGHTER adjacent wrap at +10 vx!
    peak_res = local_peak_snap(pert, vol, search_radius_vx=12.0, step_vx=0.5)
    snap_cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=12.0, step_vx=0.5))
    snap_res = snap_surface_global(pert, vol, config=snap_cfg, neighbor_meshes=[outer_nbr])

    pert_err = np.linalg.norm(pert.xyz - gt.xyz, axis=-1)
    peak_err = np.linalg.norm(peak_res.mesh.xyz - gt.xyz, axis=-1)
    snap_err = np.linalg.norm(snap_res.mesh.xyz - gt.xyz, axis=-1)

    pert_rmse = float(np.sqrt(np.mean(pert_err**2)))
    peak_rmse = float(np.sqrt(np.mean(peak_err**2)))
    snap_rmse = float(np.sqrt(np.mean(snap_err**2)))

    # Local peak snap jumps onto the brighter outer wrap (>4 vx error), whereas SheetSnap recovers <0.6 vx RMSE!
    assert peak_rmse > 5.0, f"Expected local peak snap to jump to brighter neighbor, got {peak_rmse}"
    assert snap_rmse < 0.75, f"Expected sub-voxel SheetSnap accuracy, got {snap_rmse}"
    assert snap_rmse < pert_rmse * 0.45
    assert float(np.mean(snap_err > 3.0)) == 0.0


def test_ct_guided_stripe_inpainting_beats_harmonic(tmp_path: Path) -> None:
    vol, gt, outer_nbr = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=True, add_mineral_specks=False)

    # Mask an 8-column stripe (mirroring Issue #2923 PHercParis4 stripes) across curved cylinder!
    striped = gt.copy()
    stripe_cols = slice(14, 22)
    striped.valid[:, stripe_cols] = False
    striped.x[:, stripe_cols] = -1.0
    striped.y[:, stripe_cols] = -1.0
    striped.z[:, stripe_cols] = -1.0

    fill_mask = find_fillable_holes(striped.valid, max_hole_radius_cells=8)
    assert np.array_equal(fill_mask[:, stripe_cols], np.ones((gt.shape[0], 8), dtype=bool))

    harm_res = geometric_harmonic_inpaint(striped, fill_mask=fill_mask)
    ct_cfg = RepairConfig(
        max_hole_radius_cells=8,
        snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5)),
    )
    ct_res = inpaint_holes_ct_guided(striped, vol, config=ct_cfg, fill_mask=fill_mask, neighbor_meshes=[outer_nbr])

    harm_err = np.linalg.norm(harm_res.mesh.xyz[fill_mask] - gt.xyz[fill_mask], axis=-1)
    ct_err = np.linalg.norm(ct_res.mesh.xyz[fill_mask] - gt.xyz[fill_mask], axis=-1)

    harm_rad = np.abs(np.sqrt((harm_res.mesh.x[fill_mask] - 64.0) ** 2 + (harm_res.mesh.y[fill_mask] - 64.0) ** 2)
                      - np.sqrt((gt.x[fill_mask] - 64.0) ** 2 + (gt.y[fill_mask] - 64.0) ** 2))
    ct_rad = np.abs(np.sqrt((ct_res.mesh.x[fill_mask] - 64.0) ** 2 + (ct_res.mesh.y[fill_mask] - 64.0) ** 2)
                    - np.sqrt((gt.x[fill_mask] - 64.0) ** 2 + (gt.y[fill_mask] - 64.0) ** 2))

    harm_rmse = float(np.sqrt(np.mean(harm_err**2)))
    ct_rmse = float(np.sqrt(np.mean(ct_err**2)))
    harm_rad_rmse = float(np.sqrt(np.mean(harm_rad**2)))
    ct_rad_rmse = float(np.sqrt(np.mean(ct_rad**2)))

    # Harmonic fill cuts a flat chord across the curved cylinder; CT-guided inpainting snaps onto the curved sheet!
    assert ct_rmse < harm_rmse * 0.4, f"Expected CT-guided 3D ({ct_rmse:.3f}) << harmonic ({harm_rmse:.3f})"
    assert ct_rad_rmse < harm_rad_rmse * 0.3, f"Expected CT-guided radial ({ct_rad_rmse:.3f}) << harmonic ({harm_rad_rmse:.3f})"
    assert ct_rad_rmse < 0.25
    assert ct_rmse < 0.75


def test_sheet_switch_detection_and_unjumping(tmp_path: Path) -> None:
    vol, gt, outer_nbr = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=True, add_mineral_specks=False)

    # Inject a localized sheet switch: push a 5x5 interior patch +10 voxels onto the outer wrap
    cx, cy = 64.0, 64.0
    dx, dy = gt.x - cx, gt.y - cy
    r_gt = np.sqrt(dx**2 + dy**2)
    ux, uy = dx / r_gt, dy / r_gt

    jumped = gt.copy()
    patch = (slice(9, 14), slice(15, 20))
    jumped.x[patch] = (gt.x[patch] + 10.0 * ux[patch]).astype(np.float32)
    jumped.y[patch] = (gt.y[patch] + 10.0 * uy[patch]).astype(np.float32)

    rcfg = RepairConfig(
        normal_step_jump_threshold_vx=4.0,
        min_neighbor_winding_dist_vx=4.0,
        snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5)),
    )
    fixed = detect_and_fix_sheet_switches(jumped, vol, config=rcfg, neighbor_meshes=[outer_nbr], propose_repair=True)

    before_rmse = float(np.sqrt(np.mean(np.linalg.norm(jumped.xyz[patch] - gt.xyz[patch], axis=-1) ** 2)))
    after_rmse = float(np.sqrt(np.mean(np.linalg.norm(fixed.mesh.xyz[patch] - gt.xyz[patch], axis=-1) ** 2)))

    assert before_rmse > 9.5
    assert after_rmse < 0.85, f"Expected sheet-switch un-jump < 0.85 vx RMSE, got {after_rmse:.3f}"


def test_profile_alignment_at_2um(tmp_path: Path) -> None:
    """Verify physical-resolution normalization allows larger voxel displacements at 2.4 um without over-anchoring."""
    vol, gt, outer_nbr = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=True, add_mineral_specks=False)
    # Simulate 2.4 um scan label with a 3.5-voxel drift (~8.4 um)
    vol.voxel_size_um = 2.4
    cx, cy = 64.0, 64.0
    dx, dy = gt.x - cx, gt.y - cy
    r_gt = np.sqrt(dx**2 + dy**2)
    ux, uy = dx / r_gt, dy / r_gt

    pert = gt.copy()
    pert.x = (gt.x - 3.5 * ux).astype(np.float32)
    pert.y = (gt.y - 3.5 * uy).astype(np.float32)

    res = snap_surface_global(
        pert,
        vol,
        config=SnapConfig(
            profile=SheetProfileConfig(search_radius_vx=12.0, step_vx=0.5, sheet_thickness_um=14.0),
            min_winding_separation_vx=4.0,
        ),
        neighbor_meshes=[outer_nbr],
    )
    err = np.linalg.norm(res.mesh.xyz - gt.xyz, axis=-1)
    rmse = float(np.sqrt(np.mean(err**2)))
    assert rmse < 0.85, f"Expected resolution-invariant 2.4 um recovery < 0.85 vx, got {rmse:.3f}"


def test_tiled_snapping_agreement(tmp_path: Path) -> None:
    """Verify multi-tile raised-cosine snapping matches single-tile accuracy without seam artifacts."""
    vol, gt, outer_nbr = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=True, add_mineral_specks=True)
    cx, cy = 64.0, 64.0
    dx, dy = gt.x - cx, gt.y - cy
    r_gt = np.sqrt(dx**2 + dy**2)
    ux, uy = dx / r_gt, dy / r_gt

    pert = gt.copy()
    pert.x = (gt.x + 1.8 * ux).astype(np.float32)
    pert.y = (gt.y + 1.8 * uy).astype(np.float32)

    cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5))
    single = snap_surface_global(pert, vol, config=cfg, neighbor_meshes=[outer_nbr])
    tiled = snap_surface_tiled(
        pert,
        vol,
        config=cfg,
        tile_config=TileConfig(tile_size=14, overlap=6),
        neighbor_meshes=[outer_nbr],
    )

    assert tiled.stats["tiles_processed"] >= 6
    tiled_rmse = float(np.sqrt(np.mean(np.linalg.norm(tiled.mesh.xyz - gt.xyz, axis=-1) ** 2)))
    diff_between = float(np.sqrt(np.mean(np.linalg.norm(tiled.mesh.xyz - single.mesh.xyz, axis=-1) ** 2)))
    assert tiled_rmse < 0.75, f"Expected tiled RMSE < 0.75 vx, got {tiled_rmse:.3f}"
    assert diff_between < 0.35, f"Expected tiled vs single-tile agreement < 0.35 vx, got {diff_between:.3f}"


def test_hybrid_ct_plus_neural_pred_fusion(tmp_path: Path) -> None:
    """Verify fusing an aligned neural surface-prediction Zarr locks onto true sheet even in foggy low-SNR CT."""
    vol, gt, outer_nbr = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=True, add_mineral_specks=False)

    # Create a neural surface-prediction Zarr peaking sharply (255) on the true target sheet
    pred_dir = tmp_path / "pred-8.0um.zarr"
    (pred_dir / "0").mkdir(parents=True)
    sz, sy, sx = 96, 128, 128
    zz, yy, xx = np.meshgrid(
        np.arange(sz, dtype=np.float32),
        np.arange(sy, dtype=np.float32),
        np.arange(sx, dtype=np.float32),
        indexing="ij",
    )
    r_grid = np.sqrt((xx - 64.0) ** 2 + (yy - 64.0) ** 2)
    r_true = 36.0 + 1.5 * np.sin(zz / 10.0)
    pred_arr = np.clip(255.0 * np.exp(-0.5 * ((r_grid - r_true) / 1.4) ** 2), 0, 255).astype(np.uint8)

    ch = 64
    meta = {
        "shape": [sz, sy, sx],
        "chunks": [ch, ch, ch],
        "dtype": "|u1",
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
        "compressor": None,
        "zarr_format": 2,
    }
    (pred_dir / "0" / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
    for cz in range(2):
        for cy_i in range(2):
            for cx_i in range(2):
                block = np.zeros((ch, ch, ch), dtype=np.uint8)
                sub = pred_arr[cz * ch : (cz + 1) * ch, cy_i * ch : (cy_i + 1) * ch, cx_i * ch : (cx_i + 1) * ch]
                block[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                p = pred_dir / "0" / str(cz) / str(cy_i) / str(cx_i)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(block.tobytes(order="C"))

    pred_vol = OmeZarrVolume(pred_dir)

    cx, cy = 64.0, 64.0
    dx, dy = gt.x - cx, gt.y - cy
    r_gt = np.sqrt(dx**2 + dy**2)
    ux, uy = dx / r_gt, dy / r_gt
    pert = gt.copy()
    pert.x = (gt.x - 2.5 * ux).astype(np.float32)
    pert.y = (gt.y - 2.5 * uy).astype(np.float32)

    cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5), surface_pred_weight=0.6)
    res = snap_surface_global(pert, vol, config=cfg, neighbor_meshes=[outer_nbr], surface_pred_volume=pred_vol)
    assert res.stats["used_neural_pred"] is True
    rmse = float(np.sqrt(np.mean(np.linalg.norm(res.mesh.xyz - gt.xyz, axis=-1) ** 2)))
    assert rmse < 0.50, f"Expected hybrid CT+neural RMSE < 0.50 vx, got {rmse:.3f}"


def test_tiled_inpaint_and_vc3d_points_export(tmp_path: Path) -> None:
    """Verify tiled hole inpainting across multiple tiles and VC3D point-collection JSON schema."""
    vol, gt, outer_nbr = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=True, add_mineral_specks=False)
    holed = gt.copy()
    holed.valid[8:15, 14:21] = False
    holed.x[8:15, 14:21] = holed.y[8:15, 14:21] = holed.z[8:15, 14:21] = -1.0

    res = inpaint_holes_tiled(
        holed,
        vol,
        config=RepairConfig(
            max_hole_radius_cells=8,
            snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5)),
        ),
        tile_config=TileConfig(tile_size=16, overlap=6),
        neighbor_meshes=[outer_nbr],
    )
    assert res.stats["repaired_cells"] == 49
    assert res.stats["tiles_repaired"] >= 2
    rad_err = np.abs(
        np.sqrt((res.mesh.x[res.repaired_mask] - 64.0) ** 2 + (res.mesh.y[res.repaired_mask] - 64.0) ** 2)
        - np.sqrt((gt.x[res.repaired_mask] - 64.0) ** 2 + (gt.y[res.repaired_mask] - 64.0) ** 2)
    )
    assert float(np.sqrt(np.mean(rad_err**2))) < 0.30

    pts_path = export_vc3d_points_json(res.mesh.xyz[res.repaired_mask], tmp_path / "markers.json", collection_name="test_holes")
    doc = json.loads(pts_path.read_text(encoding="utf-8"))
    assert doc["vc_pointcollections_json_version"] == "1"
    col1 = doc["collections"]["1"]
    assert col1["name"] == "test_holes"
    assert len(col1["uuid"]) == 36
    assert col1["metadata"]["winding_is_absolute"] is False
    assert col1["tags"]["source"] == "vesuvius-sheetsnap"
    assert len(col1["points"]) == 49
    assert "creation_time" in col1["points"]["1"] and "wind_a" in col1["points"]["1"]


def test_geometric_baselines_dist_straight_and_smoothed_peak(tmp_path: Path) -> None:
    """Verify SciPy DistLoss+StraightLoss comparator and smoothed local peak baseline run cleanly."""
    vol, gt, outer_nbr = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=True, add_mineral_specks=False)

    # 1. Test DistLoss+StraightLoss on a curved 6-column stripe vs SheetSnap CT-guided (cropped for fast CI)
    sub_gt = gt.crop(4, 18, 8, 28)
    striped = sub_gt.copy()
    striped.valid[:, 7:13] = False
    striped.x[:, 7:13] = striped.y[:, 7:13] = striped.z[:, 7:13] = -1.0
    m = find_fillable_holes(striped.valid, max_hole_radius_cells=8)

    ds_res = geometric_dist_straight_inpaint(striped, fill_mask=m, max_nfev=25)
    assert ds_res.stats["cost_final"] <= ds_res.stats["cost_init"]
    ct_res = inpaint_holes_ct_guided(
        striped,
        vol,
        config=RepairConfig(
            max_hole_radius_cells=8,
            snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5)),
        ),
        fill_mask=m,
        neighbor_meshes=[outer_nbr],
    )
    ds_rad = np.abs(np.sqrt((ds_res.mesh.x[m] - 64.0) ** 2 + (ds_res.mesh.y[m] - 64.0) ** 2)
                    - np.sqrt((sub_gt.x[m] - 64.0) ** 2 + (sub_gt.y[m] - 64.0) ** 2))
    ct_rad = np.abs(np.sqrt((ct_res.mesh.x[m] - 64.0) ** 2 + (ct_res.mesh.y[m] - 64.0) ** 2)
                    - np.sqrt((sub_gt.x[m] - 64.0) ** 2 + (sub_gt.y[m] - 64.0) ** 2))
    assert float(np.sqrt(np.mean(ct_rad**2))) < float(np.sqrt(np.mean(ds_rad**2)))

    # 2. Test smoothed local peak baseline executes cleanly
    sm_peak = local_peak_snap_smoothed(gt, vol, search_radius_vx=5.0, step_vx=0.5)
    assert sm_peak.mesh.shape == gt.shape


def test_vc3d_multipage_2x_mask_and_negative_coord_validity(tmp_path: Path) -> None:
    """Check supported vc_reader cases: multi-page 2x mask.tif, negative coordinate invalidation, and border clamping."""
    import tifffile
    from sheetsnap.cli import main as cli_main

    vol, gt, _ = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=False, add_mineral_specks=False)
    h, w = 10, 12
    sub = gt.crop(0, h, 0, w)
    sub.meta["area"] = 123.0
    sub.x[2, 3] = -0.25  # vc_reader marks any negative coordinate invalid
    sub.x[0, 0] = 0.25   # near-zero valid border coordinate
    out_dir = tmp_path / "vc_rules.tifxyz"
    write_tifxyz(sub, out_dir, write_mask=False)

    # Write a 2-page VC3D mask.tif: page 0 at 2x grid resolution, page 1 at unrelated render size (5, 7)
    mask_p0 = np.full((2 * h, 2 * w), 255, dtype=np.uint8)
    mask_p0[9, 11] = 0  # invalidates grid cell (4, 5)
    with tifffile.TiffWriter(out_dir / "mask.tif") as tw:
        tw.write(mask_p0, photometric="minisblack")
        tw.write(np.full((5, 7), 9, dtype=np.uint8), photometric="minisblack")

    loaded = read_tifxyz(out_dir, use_mask=True)
    assert not loaded.valid[2, 3], "Negative coordinate must be marked invalid matching vc_reader::vertexValid"
    assert not loaded.valid[4, 5], "2x multi-page mask.tif zero pixel must invalidate covered vertex (4, 5)"
    assert loaded.valid[0, 0]
    assert loaded.meta["area"] == pytest.approx(loaded.meta["area_vx2"])

    # Push near-zero vertex toward negative X and verify solver clamps >= 0 so vc_reader never drops it
    snapped = snap_surface_global(loaded, vol, config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=6.0)))
    assert np.all(snapped.mesh.x[snapped.mesh.valid] >= 0.0)
    assert np.all(snapped.mesh.y[snapped.mesh.valid] >= 0.0)
    assert np.all(snapped.mesh.z[snapped.mesh.valid] >= 0.0)

    # Verify CLI end-to-end with --voxel-size-um and --level flags
    cli_out = tmp_path / "cli_snapped.tifxyz"
    cli_pts = tmp_path / "cli_pts.vc3d.json"
    rc = cli_main([
        "snap",
        "--mesh", str(out_dir),
        "--volume", str(tmp_path / "synth-8.0um.zarr"),
        "--voxel-size-um", "8.0",
        "--level", "0",
        "--write-mask",
        "--vc3d-points", str(cli_pts),
        "--out", str(cli_out),
    ])
    assert rc == 0 and (cli_out / "mask.tif").exists() and cli_pts.exists()


def test_sheet_switch_unjumping_without_neighbor_and_coarse_curvature_safety(tmp_path: Path) -> None:
    """Verify sheet-switch un-jumping works WITHOUT --neighbor and flags 0 false positives on smooth coarse curves."""
    from sheetsnap.repair import detect_sheet_switch_suspects

    vol, gt, _ = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=True, add_mineral_specks=False)

    # 1. Smooth coarse-grid cylindrical wrap (~20 vx isotropic spacing) must produce 0 false-positive suspects
    hc, wc = 20, 24
    zc, tc = np.meshgrid(np.linspace(10.0, 390.0, hc), np.linspace(-1.1, 1.1, wc), indexing="ij")
    rc_rad = 210.0
    coarse = TifxyzMesh(
        x=(200.0 + rc_rad * np.cos(tc)).astype(np.float32),
        y=(200.0 + rc_rad * np.sin(tc)).astype(np.float32),
        z=zc.astype(np.float32),
        valid=np.ones((hc, wc), dtype=bool),
        scale=(0.05, 0.05),
        name="coarse_smooth_wrap",
    )
    assert coarse.median_grid_spacing() > 15.0
    assert int(np.sum(detect_sheet_switch_suspects(coarse, normal_step_threshold_vx=4.0))) == 0

    # 2. Un-jump a 5x5 +10 vx island WITHOUT providing neighbor_meshes (closed jump-ring interior fill + tiled path)
    cx, cy = 64.0, 64.0
    dx, dy = gt.x - cx, gt.y - cy
    r_gt = np.sqrt(dx**2 + dy**2)
    ux, uy = dx / r_gt, dy / r_gt

    jumped = gt.copy()
    patch = (slice(9, 14), slice(15, 20))
    jumped.x[patch] = (gt.x[patch] + 10.0 * ux[patch]).astype(np.float32)
    jumped.y[patch] = (gt.y[patch] + 10.0 * uy[patch]).astype(np.float32)

    fixed = detect_and_fix_sheet_switches(
        jumped,
        vol,
        propose_repair=True,
        config=RepairConfig(
            normal_step_jump_threshold_vx=4.0,
            snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, step_vx=0.5)),
        ),
        neighbor_meshes=None,
        tile_config=TileConfig(tile_size=18, overlap=6),
    )
    after_rmse = float(np.sqrt(np.mean(np.linalg.norm(fixed.mesh.xyz[patch] - gt.xyz[patch], axis=-1) ** 2)))
    assert after_rmse < 0.90, f"Expected neighbor-free tiled sheet-switch un-jump < 0.90 vx, got {after_rmse:.3f}"


def test_lru_tile_cache_reuse_and_scattered_hole_clusters(tmp_path: Path) -> None:
    """Verify TileConfig LRU trimming reuses overlapping chunks (no full cache wipe) and scattered holes solve locally."""
    vol, gt, outer_nbr = _make_synthetic_zarr_scroll(tmp_path, brighter_neighbor=False, add_mineral_specks=False)
    total_vol_chunks = ((96 + 63) // 64) * ((128 + 63) // 64) * ((128 + 63) // 64)  # 8 chunks total in synthetic volume

    vol.chunks_fetched = 0
    _ = snap_surface_tiled(
        gt,
        vol,
        config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=6.0, step_vx=0.5)),
        tile_config=TileConfig(tile_size=14, overlap=6, evict_cache_between_tiles=True, max_cache_chunks_per_tile=16),
        neighbor_meshes=[outer_nbr],
    )
    # With LRU trim_cache (instead of _cache.clear()), 6+ overlapping tiles fetch each intersecting chunk only ONCE!
    assert vol.chunks_fetched <= total_vol_chunks

    # Scattered corner holes: verify per-cluster ROI inpainting repairs both accurately
    scattered = gt.copy()
    scattered.valid[2:5, 2:5] = False
    scattered.valid[19:22, 31:34] = False
    scattered.x[~scattered.valid] = scattered.y[~scattered.valid] = scattered.z[~scattered.valid] = -1.0
    rep = inpaint_holes_ct_guided(
        scattered,
        vol,
        config=RepairConfig(
            max_hole_radius_cells=6,
            snap_config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=8.0, step_vx=0.5)),
        ),
    )
    assert rep.stats["repaired_cells"] == 18
    err = np.linalg.norm(rep.mesh.xyz[rep.repaired_mask] - gt.xyz[rep.repaired_mask], axis=-1)
    assert float(np.sqrt(np.mean(err**2))) < 0.75



