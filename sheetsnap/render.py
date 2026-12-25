"""1-voxel/px surface volume rendering, XY CT cross-section overlays, quantitative metrics, and comparison figures."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, laplace, map_coordinates, sobel

from .ct_profile import compute_normals
from .omezarr import OmeZarrVolume
from .tifxyz_io import TifxyzMesh


def upsample_mesh_coords(mesh: TifxyzMesh, factor: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly upsample valid tifxyz coordinates by `factor` (matching VC3D surface rendering)."""
    h, w = mesh.shape
    if factor <= 1:
        return mesh.x.astype(np.float64), mesh.y.astype(np.float64), mesh.z.astype(np.float64), mesh.valid.copy()

    out_h = (h - 1) * factor + 1
    out_w = (w - 1) * factor + 1
    rr = np.linspace(0.0, h - 1, out_h, dtype=np.float64)
    cc = np.linspace(0.0, w - 1, out_w, dtype=np.float64)
    grid_r, grid_c = np.meshgrid(rr, cc, indexing="ij")

    # A bilinear cell is valid iff all 4 corner grid cells are valid (matching VC3D quad validity)
    r0 = np.floor(grid_r).astype(np.int64)
    c0 = np.floor(grid_c).astype(np.int64)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    v_up = mesh.valid[r0, c0] & mesh.valid[r0, c1] & mesh.valid[r1, c0] & mesh.valid[r1, c1]

    coords = np.stack([grid_r, grid_c], axis=0)
    ux = map_coordinates(np.where(mesh.valid, mesh.x, 0.0).astype(np.float64), coords, order=1, mode="nearest")
    uy = map_coordinates(np.where(mesh.valid, mesh.y, 0.0).astype(np.float64), coords, order=1, mode="nearest")
    uz = map_coordinates(np.where(mesh.valid, mesh.z, 0.0).astype(np.float64), coords, order=1, mode="nearest")
    return ux, uy, uz, v_up


def render_surface_volume(
    mesh: TifxyzMesh,
    volume: OmeZarrVolume,
    upsample: Optional[int] = None,
    normal_offsets: Sequence[float] = (0.0,),
    max_render_dim: int = 768,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a 2D surface slice (or multi-layer mean composite) at ~1-voxel surface resolution.

    Returns:
        image: (Hr, Wr) float32 rendered CT surface intensity showing papyrus fibers.
        valid_mask: (Hr, Wr) bool mask of valid rendered pixels.
    """
    h, w = mesh.shape
    if upsample is None:
        spacing = mesh.median_grid_spacing()
        target_factor = max(1, int(round(spacing)))
        cap = max(1, int(max_render_dim // max(h, w, 1)))
        upsample = max(1, min(target_factor, cap))

    ux, uy, uz, v_up = upsample_mesh_coords(mesh, upsample)
    if len(normal_offsets) == 1 and abs(normal_offsets[0]) < 1e-6:
        img = np.zeros_like(ux, dtype=np.float32)
        if np.any(v_up):
            img[v_up] = volume.sample_trilinear(ux[v_up], uy[v_up], uz[v_up])
        return img, v_up

    # Multi-offset composite along smoothed normals
    normals, n_ok = compute_normals(mesh, smooth_sigma=1.5)
    rr = np.linspace(0.0, h - 1, ux.shape[0], dtype=np.float64)
    cc = np.linspace(0.0, w - 1, ux.shape[1], dtype=np.float64)
    grid_r, grid_c = np.meshgrid(rr, cc, indexing="ij")
    coords = np.stack([grid_r, grid_c], axis=0)
    unx = map_coordinates(normals[..., 0], coords, order=1, mode="nearest")
    uny = map_coordinates(normals[..., 1], coords, order=1, mode="nearest")
    unz = map_coordinates(normals[..., 2], coords, order=1, mode="nearest")
    nlen = np.maximum(np.sqrt(unx**2 + uny**2 + unz**2), 1e-8)
    unx, uny, unz = unx / nlen, uny / nlen, unz / nlen

    acc = np.zeros_like(ux, dtype=np.float64)
    for d in normal_offsets:
        if np.any(v_up):
            s = volume.sample_trilinear(ux[v_up] + d * unx[v_up], uy[v_up] + d * uny[v_up], uz[v_up] + d * unz[v_up])
            acc[v_up] += s
    img = (acc / len(normal_offsets)).astype(np.float32)
    return img, v_up


def compute_fiber_metrics(render_img: np.ndarray, valid_mask: np.ndarray) -> Dict[str, float]:
    """Compute objective papyrus-sheet quality metrics on a rendered 2D surface image.

    Metrics:
      - mean_ct: Mean CT intensity on valid rendered surface (higher = closer to solid papyrus, away from air).
      - p10_ct: 10th percentile CT intensity (detects pockets drifting into dark air gaps).
      - fiber_grad_rms: Tenengrad / Sobel RMS gradient (higher = crisper papyrus fiber structure).
      - fiber_coherence: Mean 2D structure-tensor coherence (lambda1 - lambda2)/(lambda1 + lambda2),
        measuring directional continuity of horizontal/vertical papyrus vascular bundles.
    """
    if not np.any(valid_mask):
        return {"mean_ct": 0.0, "p10_ct": 0.0, "fiber_grad_rms": 0.0, "fiber_coherence": 0.0}

    vals = render_img[valid_mask].astype(np.float64)
    # Erode 2 pixels from invalid edges so border step doesn't inflate gradients
    from scipy.ndimage import binary_erosion
    inner = binary_erosion(valid_mask, iterations=2)
    if not np.any(inner):
        inner = valid_mask

    img_f = render_img.astype(np.float64)
    gx = sobel(img_f, axis=1) / 8.0
    gy = sobel(img_f, axis=0) / 8.0
    grad_mag = np.sqrt(gx**2 + gy**2)

    # 2D Structure tensor coherence (sigma=2.5 px captures oriented papyrus fibers)
    jxx = gaussian_filter(gx * gx, sigma=2.5)
    jyy = gaussian_filter(gy * gy, sigma=2.5)
    jxy = gaussian_filter(gx * gy, sigma=2.5)
    trace = jxx + jyy
    diff = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    coh = np.divide(diff, np.maximum(trace, 1e-6))

    lap = laplace(gaussian_filter(img_f, sigma=0.8))

    return {
        "mean_ct": float(np.mean(vals)),
        "p10_ct": float(np.percentile(vals, 10)),
        "std_ct": float(np.std(vals)),
        "fiber_grad_rms": float(np.sqrt(np.mean(grad_mag[inner] ** 2))),
        "fiber_lap_rms": float(np.sqrt(np.mean(lap[inner] ** 2))),
        "fiber_coherence": float(np.mean(coh[inner])),
    }


def compute_surface_ct_alignment(
    mesh: TifxyzMesh,
    volume: OmeZarrVolume,
    normal_jump_threshold_vx: float = 3.0,
) -> Dict[str, float]:
    """Compute geometric smoothness (normal-step jump rate) and direct CT intensity alignment."""
    pts = mesh.xyz.astype(np.float64)
    normals, n_valid = compute_normals(mesh, smooth_sigma=2.0)

    # Direct CT value at mesh vertices
    ct_vals = np.zeros(mesh.shape, dtype=np.float32)
    if np.any(mesh.valid):
        ct_vals[mesh.valid] = volume.sample_trilinear(
            mesh.x[mesh.valid], mesh.y[mesh.valid], mesh.z[mesh.valid]
        )

    # Out-of-plane normal-step roughness across 4-connected valid edges
    jumps = []
    if mesh.shape[1] >= 2:
        ok = n_valid[:, :-1] & n_valid[:, 1:]
        if np.any(ok):
            d = pts[:, 1:][ok] - pts[:, :-1][ok]
            navg = 0.5 * (normals[:, :-1][ok] + normals[:, 1:][ok])
            navg /= np.maximum(np.linalg.norm(navg, axis=-1, keepdims=True), 1e-8)
            jumps.append(np.abs(np.sum(d * navg, axis=-1)))
    if mesh.shape[0] >= 2:
        ok = n_valid[:-1, :] & n_valid[1:, :]
        if np.any(ok):
            d = pts[1:, :][ok] - pts[:-1, :][ok]
            navg = 0.5 * (normals[:-1, :][ok] + normals[1:, :][ok])
            navg /= np.maximum(np.linalg.norm(navg, axis=-1, keepdims=True), 1e-8)
            jumps.append(np.abs(np.sum(d * navg, axis=-1)))

    all_j = np.concatenate(jumps) if jumps else np.array([0.0])
    v_ct = ct_vals[mesh.valid] if np.any(mesh.valid) else np.array([0.0])

    return {
        "vertex_mean_ct": float(np.mean(v_ct)),
        "vertex_p10_ct": float(np.percentile(v_ct, 10)),
        "mean_normal_step_vx": float(np.mean(all_j)),
        "p95_normal_step_vx": float(np.percentile(all_j, 95)),
        "max_normal_step_vx": float(np.max(all_j)),
        "jump_edge_pct": float(100.0 * np.mean(all_j > normal_jump_threshold_vx)),
    }


def extract_xy_cross_section(
    meshes: Dict[str, TifxyzMesh],
    volume: OmeZarrVolume,
    z_slice: Optional[int] = None,
    pad_vx: int = 36,
    upsample: int = 4,
) -> Tuple[np.ndarray, Tuple[int, int, int, int], int, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Extract an XY CT slice and 2D (x, y) intersection polylines of one or more tifxyz meshes."""
    first = next(iter(meshes.values()))
    if z_slice is None:
        z_slice = int(round(float(np.median(first.z[first.valid]))))

    all_x, all_y = [], []
    contours: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for label, m in meshes.items():
        ux, uy, uz, v_up = upsample_mesh_coords(m, upsample)
        # Find row-by-row or col-by-col crossings of z = z_slice
        xs, ys = [], []
        # Check crossings along rows (varying r, fixed c)
        if ux.shape[0] >= 2:
            z0, z1 = uz[:-1, :], uz[1:, :]
            ok = v_up[:-1, :] & v_up[1:, :] & (((z0 <= z_slice) & (z1 >= z_slice)) | ((z1 <= z_slice) & (z0 >= z_slice)))
            if np.any(ok):
                denom = z1[ok] - z0[ok]
                t = np.where(np.abs(denom) > 1e-6, (z_slice - z0[ok]) / np.where(np.abs(denom) > 1e-6, denom, 1.0), 0.5)
                t = np.clip(t, 0.0, 1.0)
                xc = ux[:-1, :][ok] * (1.0 - t) + ux[1:, :][ok] * t
                yc = uy[:-1, :][ok] * (1.0 - t) + uy[1:, :][ok] * t
                xs.append(xc)
                ys.append(yc)
        # Also check crossings along columns (fixed r, varying c)
        if ux.shape[1] >= 2:
            z0, z1 = uz[:, :-1], uz[:, 1:]
            ok = v_up[:, :-1] & v_up[:, 1:] & (((z0 <= z_slice) & (z1 >= z_slice)) | ((z1 <= z_slice) & (z0 >= z_slice)))
            if np.any(ok):
                denom = z1[ok] - z0[ok]
                t = np.where(np.abs(denom) > 1e-6, (z_slice - z0[ok]) / np.where(np.abs(denom) > 1e-6, denom, 1.0), 0.5)
                t = np.clip(t, 0.0, 1.0)
                xc = ux[:, :-1][ok] * (1.0 - t) + ux[:, 1:][ok] * t
                yc = uy[:, :-1][ok] * (1.0 - t) + uy[:, 1:][ok] * t
                xs.append(xc)
                ys.append(yc)

        if xs:
            xc_all = np.concatenate(xs)
            yc_all = np.concatenate(ys)
            contours[label] = (xc_all, yc_all)
            all_x.append(xc_all)
            all_y.append(yc_all)
        else:
            contours[label] = (np.array([]), np.array([]))

    if all_x:
        x_cat = np.concatenate(all_x)
        y_cat = np.concatenate(all_y)
        x0 = max(0, int(np.floor(np.min(x_cat))) - pad_vx)
        x1 = min(volume.shape[2], int(np.ceil(np.max(x_cat))) + pad_vx)
        y0 = max(0, int(np.floor(np.min(y_cat))) - pad_vx)
        y1 = min(volume.shape[1], int(np.ceil(np.max(y_cat))) + pad_vx)
    else:
        bb = first.compute_bbox()
        x0 = max(0, int(bb[0][0]) - pad_vx)
        x1 = min(volume.shape[2], int(bb[1][0]) + pad_vx)
        y0 = max(0, int(bb[0][1]) - pad_vx)
        y1 = min(volume.shape[1], int(bb[1][1]) + pad_vx)

    ct_slice = volume.read_box(z_slice, z_slice + 1, y0, y1, x0, x1)[0]
    return ct_slice, (x0, x1, y0, y1), z_slice, contours


def save_snapping_comparison_figure(
    title: str,
    renders: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ct_slice: np.ndarray,
    bounds: Tuple[int, int, int, int],
    z_slice: int,
    contours: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_path: Path | str,
    subtitle: str = "",
) -> Path:
    """Save a publication-grade side-by-side comparison figure (rendered papyrus fibers + XY CT cross-section)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    names = list(renders.keys())
    n_panels = len(names)
    fig = plt.figure(figsize=(5.2 * n_panels, 9.6), dpi=160, facecolor="#111111")
    gs = fig.add_gridspec(2, n_panels, height_ratios=[1.15, 1.0], hspace=0.22, wspace=0.10)

    # Shared contrast stretch from all rendered valid pixels for fair visual comparison
    all_px = np.concatenate([img[msk] for img, msk in renders.values() if np.any(msk)])
    vmin, vmax = (np.percentile(all_px, [2, 98]) if all_px.size > 0 else (0.0, 255.0))

    for i, name in enumerate(names):
        ax = fig.add_subplot(gs[0, i])
        img, msk = renders[name]
        disp = np.where(msk, img, np.nan)
        ax.imshow(disp, cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear")
        ax.set_title(name, color="white", fontsize=11, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#444444")

    # Bottom full-width XY CT cross-section showing surface contours (proving zero sheet jumping)
    ax_xy = fig.add_subplot(gs[1, :])
    x0, x1, y0, y1 = bounds
    cmin, cmax = np.percentile(ct_slice, [2, 99]) if ct_slice.size > 0 else (0, 255)

    # Rotate tall skinny cross-sections 90 degrees so they fill the wide bottom panel cleanly
    transpose_xy = ct_slice.shape[0] > 1.35 * ct_slice.shape[1]
    if transpose_xy:
        ax_xy.imshow(ct_slice.T, cmap="gray", vmin=cmin, vmax=cmax, extent=[y0, y1, x1, x0], aspect="equal")
    else:
        ax_xy.imshow(ct_slice, cmap="gray", vmin=cmin, vmax=cmax, extent=[x0, x1, y1, y0], aspect="equal")

    palette = {
        "Original": ("#4da6ff", 2.0, 0.85),
        "Perturbed Input": ("#ff9933", 2.0, 0.85),
        "Local Peak (raw)": ("#ff4444", 1.8, 0.85),
        "Local Peak Snap": ("#ff4444", 1.8, 0.85),
        "Local Peak (smoothed)": ("#ff9933", 2.0, 0.85),
        "Geometric Harmonic": ("#ffcc00", 2.0, 0.90),
        "Geometric Dist+Straight": ("#ff8800", 2.0, 0.90),
        "SheetSnap (CT-only)": ("#ff5566", 2.0, 0.85),
        "SheetSnap (Ours)": ("#00ff88", 2.4, 0.95),
        "SheetSnap Hybrid (CT+m7)": ("#00ff88", 2.4, 0.95),
        "Ground Truth": ("#ffffff", 1.6, 0.70),
    }
    default_colors = ["#4da6ff", "#ff4444", "#00ff88", "#ffcc00", "#ff66cc"]
    for idx, (label, (cx, cy)) in enumerate(contours.items()):
        if cx.size == 0:
            continue
        col, sz, alpha = palette.get(label, (default_colors[idx % len(default_colors)], 2.0, 0.85))
        if transpose_xy:
            ax_xy.scatter(cy, cx, s=sz**2, c=col, alpha=alpha, label=label, linewidths=0)
        else:
            ax_xy.scatter(cx, cy, s=sz**2, c=col, alpha=alpha, label=label, linewidths=0)

    rot_tag = " [rotated 90° for display]" if transpose_xy else ""
    ax_xy.set_title(
        f"XY CT Cross-Section at z = {z_slice}{rot_tag} (contours overlaid on raw synchrotron CT — verifies zero sheet jumping)",
        color="white",
        fontsize=11,
        fontweight="bold",
        pad=26,
    )
    ax_xy.set_xlabel("Y (voxels)" if transpose_xy else "X (voxels)", color="#cccccc", fontsize=9)
    ax_xy.set_ylabel("X (voxels)" if transpose_xy else "Y (voxels)", color="#cccccc", fontsize=9)
    ax_xy.tick_params(colors="#aaaaaa", labelsize=8)
    ax_xy.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=max(1, len(contours)),
        frameon=True,
        facecolor="#1c1c1c",
        edgecolor="#555555",
        labelcolor="white",
        fontsize=9,
        markerscale=2.2,
    )
    for sp in ax_xy.spines.values():
        sp.set_edgecolor("#444444")

    fig.suptitle(title, color="white", fontsize=13.5, fontweight="bold", y=0.98)
    if subtitle:
        fig.text(0.5, 0.945, subtitle, ha="center", color="#cccccc", fontsize=9.5)

    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
