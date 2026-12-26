"""Physically grounded CT normal-profile extraction and multi-scale papyrus sheet-ridge response."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from .omezarr import OmeZarrVolume
from .tifxyz_io import TifxyzMesh


TargetMode = Literal["center", "recto_pos", "recto_neg"]


@dataclass
class SheetProfileConfig:
    """Configuration for sampling CT normal profiles and computing sheet responses."""

    search_radius_vx: float = 8.0
    step_vx: float = 0.5
    normal_smooth_sigma: float = 1.5
    sheet_thickness_um: float = 55.0
    lateral_coherence_sigma: float = 1.0
    mode: TargetMode = "center"
    recto_offset_fraction: float = 0.35
    valley_barrier_weight: float = 1.25
    ridge_weight: float = 0.55
    intensity_weight: float = 0.45


def _masked_gaussian_smooth(arr: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized convolution smoothing over valid cells only (ignores invalid -1 regions)."""
    if sigma <= 0:
        return arr.copy()
    w = valid.astype(np.float64)
    w_smooth = gaussian_filter(w, sigma=sigma, mode="nearest")
    out = np.zeros_like(arr, dtype=np.float64)
    if arr.ndim == 2:
        num = gaussian_filter(np.where(valid, arr, 0.0), sigma=sigma, mode="nearest")
        out = np.divide(num, np.maximum(w_smooth, 1e-8))
    else:
        for ch in range(arr.shape[-1]):
            num = gaussian_filter(np.where(valid, arr[..., ch], 0.0), sigma=sigma, mode="nearest")
            out[..., ch] = np.divide(num, np.maximum(w_smooth, 1e-8))
    return out


def compute_normals(mesh: TifxyzMesh, smooth_sigma: float = 1.5) -> Tuple[np.ndarray, np.ndarray]:
    """Compute smoothly varying unit surface normals (H, W, 3) and normal validity mask (H, W).

    Uses centered finite differences in the interior and one-sided differences along boundaries
    and hole edges, followed by normalized-convolution smoothing so localized mesh wiggle does
    not tilt sampling rays sideways.
    """
    h, w = mesh.shape
    pts = mesh.xyz.astype(np.float64)
    valid = mesh.valid

    du = np.zeros((h, w, 3), dtype=np.float64)
    dv = np.zeros((h, w, 3), dtype=np.float64)
    has_du = np.zeros((h, w), dtype=bool)
    has_dv = np.zeros((h, w), dtype=bool)

    # Interior centered differences along columns (u)
    if w >= 3:
        c_ok = valid[:, :-2] & valid[:, 2:] & valid[:, 1:-1]
        du[:, 1:-1] = np.where(c_ok[..., None], 0.5 * (pts[:, 2:] - pts[:, :-2]), 0.0)
        has_du[:, 1:-1] = c_ok
    # Fallback forward / backward along u
    if w >= 2:
        fwd = valid[:, :-1] & valid[:, 1:] & (~has_du[:, :-1])
        du[:, :-1] = np.where(fwd[..., None], pts[:, 1:] - pts[:, :-1], du[:, :-1])
        has_du[:, :-1] |= fwd
        bwd = valid[:, 1:] & valid[:, :-1] & (~has_du[:, 1:])
        du[:, 1:] = np.where(bwd[..., None], pts[:, 1:] - pts[:, :-1], du[:, 1:])
        has_du[:, 1:] |= bwd

    # Interior centered differences along rows (v)
    if h >= 3:
        r_ok = valid[:-2, :] & valid[2:, :] & valid[1:-1, :]
        dv[1:-1, :] = np.where(r_ok[..., None], 0.5 * (pts[2:, :] - pts[:-2, :]), 0.0)
        has_dv[1:-1, :] = r_ok
    if h >= 2:
        fwd = valid[:-1, :] & valid[1:, :] & (~has_dv[:-1, :])
        dv[:-1, :] = np.where(fwd[..., None], pts[1:, :] - pts[:-1, :], dv[:-1, :])
        has_dv[:-1, :] |= fwd
        bwd = valid[1:, :] & valid[:-1, :] & (~has_dv[1:, :])
        dv[1:, :] = np.where(bwd[..., None], pts[1:, :] - pts[:-1, :], dv[1:, :])
        has_dv[1:, :] |= bwd

    raw_n = np.cross(du, dv)
    norms = np.linalg.norm(raw_n, axis=-1, keepdims=True)
    n_ok = valid & has_du & has_dv & (norms[..., 0] > 1e-6)
    unit_n = np.where(n_ok[..., None], np.divide(raw_n, np.maximum(norms, 1e-8)), 0.0)

    if smooth_sigma > 0 and np.any(n_ok):
        sm_n = _masked_gaussian_smooth(unit_n, n_ok, sigma=smooth_sigma)
        sm_len = np.linalg.norm(sm_n, axis=-1, keepdims=True)
        # Allow valid vertices near hole borders to inherit smoothed neighbor normals
        n_ok = valid & (sm_len[..., 0] > 1e-4)
        unit_n = np.where(n_ok[..., None], np.divide(sm_n, np.maximum(sm_len, 1e-8)), 0.0)

    return unit_n, n_ok


def extract_ct_profiles(
    mesh: TifxyzMesh,
    volume: OmeZarrVolume,
    normals: np.ndarray,
    normal_valid: np.ndarray,
    search_radius_vx: float = 8.0,
    step_vx: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample CT intensities along surface normals for all valid vertices.

    Returns:
        offsets: (L,) float64 array of normal offsets in voxels from -R to +R.
        profiles: (H, W, L) float32 array of CT intensities (0 on invalid cells).
    """
    if not np.isfinite(search_radius_vx) or not np.isfinite(step_vx) or not 0 < step_vx <= search_radius_vx:
        raise ValueError("Expected 0 < step <= finite search radius")
    n_steps = int(round(2.0 * search_radius_vx / step_vx)) + 1
    if n_steps % 2 == 0:
        n_steps += 1
    offsets = np.linspace(-search_radius_vx, search_radius_vx, n_steps, dtype=np.float64)

    h, w = mesh.shape
    profiles = np.zeros((h, w, n_steps), dtype=np.float32)
    if not np.any(normal_valid):
        return offsets, profiles

    pts = mesh.xyz[normal_valid].astype(np.float64)  # (N, 3)
    nv = normals[normal_valid]  # (N, 3)

    q = pts[:, None, :] + offsets[None, :, None] * nv[:, None, :]  # (N, L, 3)
    sampled = volume.sample_trilinear(q[..., 0], q[..., 1], q[..., 2])
    profiles[normal_valid] = sampled
    return offsets, profiles


def compute_valley_barrier(profiles: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Compute air-gap valley-crossing depth between offset 0 and every candidate offset d.

    Physical motivation (SCROLL_ANATOMY.md): adjacent windings are separated by darker air gaps.
    If candidate offset d requires crossing a deep intensity trough relative to min(I(0), I(d)),
    penalizing that trough discourages jumps across an air gap onto a brighter neighboring winding
    while allowing free movement within the same papyrus sheet.
    """
    zero_idx = int(np.argmin(np.abs(offsets)))
    n_off = len(offsets)
    barrier = np.zeros_like(profiles, dtype=np.float32)

    i0 = profiles[..., zero_idx]
    # Forward scan: d > 0
    running_min = i0.copy()
    for k in range(zero_idx + 1, n_off):
        running_min = np.minimum(running_min, profiles[..., k])
        endpoint_floor = np.minimum(i0, profiles[..., k])
        barrier[..., k] = np.maximum(0.0, endpoint_floor - running_min)

    # Backward scan: d < 0
    running_min = i0.copy()
    for k in range(zero_idx - 1, -1, -1):
        running_min = np.minimum(running_min, profiles[..., k])
        endpoint_floor = np.minimum(i0, profiles[..., k])
        barrier[..., k] = np.maximum(0.0, endpoint_floor - running_min)

    return barrier


def compute_sheet_response(
    profiles: np.ndarray,
    offsets: np.ndarray,
    valid: np.ndarray,
    voxel_size_um: float,
    config: Optional[SheetProfileConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized sheet-ridge response, valley barrier, and per-vertex SNR confidence.

    Returns:
        response: (H, W, L) float32 normalized score (higher = stronger papyrus sheet match).
        valley_penalty: (H, W, L) float32 normalized air-gap crossing penalty (>= 0).
        confidence: (H, W) float32 in [0.05, 1.0] indicating local CT sheet SNR.
    """
    cfg = config or SheetProfileConfig()
    step = float(offsets[1] - offsets[0]) if len(offsets) > 1 else 0.5

    # Physical papyrus sheet half-thickness in profile-index units
    sheet_vx = np.clip(cfg.sheet_thickness_um / max(voxel_size_um, 0.5), 2.5, 24.0)
    sigma_fine = max(0.8, (0.22 * sheet_vx) / step)
    sigma_coarse = max(1.6, (0.55 * sheet_vx) / step)

    prof_f = profiles.astype(np.float32)

    # 1. Local profile normalization (robust per-vertex contrast scaling so dark/bright scroll regions balance)
    p_med = np.median(prof_f, axis=-1, keepdims=True)
    p_std = np.std(prof_f, axis=-1, keepdims=True)
    global_std = float(np.median(p_std[valid])) if np.any(valid) else 10.0
    scale_denom = np.maximum(p_std, max(global_std * 0.35, 3.0))
    norm_prof = (prof_f - p_med) / scale_denom

    # 2. Multi-scale 1D Difference-of-Gaussians (bandpass sheet ridge matched to papyrus thickness)
    # Suppresses 1-voxel bright mineral debris grains AND slow background shading gradients.
    g_fine = gaussian_filter1d(norm_prof, sigma=sigma_fine, axis=-1, mode="nearest")
    g_coarse = gaussian_filter1d(norm_prof, sigma=sigma_coarse, axis=-1, mode="nearest")
    dog_ridge = g_fine - 0.65 * g_coarse

    # 3. Combine scale-matched ridge + smoothed intensity
    if cfg.mode == "center":
        raw_resp = cfg.ridge_weight * dog_ridge + cfg.intensity_weight * g_fine
    else:
        # Oriented recto surface: positive gradient edge on the chosen side of the sheet center
        grad = np.gradient(g_fine, step, axis=-1)
        sign = 1.0 if cfg.mode == "recto_pos" else -1.0
        # Shift sheet-center response toward the chosen outer face by recto_offset_fraction * half-thickness
        shift_idx = int(round(sign * cfg.recto_offset_fraction * 0.5 * sheet_vx / step))
        shifted_center = np.roll(dog_ridge, shift_idx, axis=-1)
        if shift_idx > 0:
            shifted_center[..., :shift_idx] = dog_ridge[..., :1]
        elif shift_idx < 0:
            shifted_center[..., shift_idx:] = dog_ridge[..., -1:]
        # Edge score favors the outer face transition (air -> papyrus) aligned with sheet ridge
        edge_term = np.maximum(0.0, -sign * grad) * 0.35
        raw_resp = cfg.ridge_weight * shifted_center + cfg.intensity_weight * g_fine + edge_term

    # 4. Lateral coherence across UV neighbors (suppresses isolated specks/noise spikes)
    if cfg.lateral_coherence_sigma > 0 and np.any(valid):
        w_mask = valid.astype(np.float32)
        w_sm = gaussian_filter(w_mask, sigma=cfg.lateral_coherence_sigma, mode="nearest")
        coh = np.empty_like(raw_resp)
        for k in range(raw_resp.shape[-1]):
            num = gaussian_filter(np.where(valid, raw_resp[..., k], 0.0), sigma=cfg.lateral_coherence_sigma, mode="nearest")
            coh[..., k] = num / np.maximum(w_sm, 1e-6)
        response = 0.65 * raw_resp + 0.35 * coh
    else:
        response = raw_resp

    # 5. Normalized valley-crossing barrier (scaled by local contrast)
    raw_valley = compute_valley_barrier(gaussian_filter1d(prof_f, sigma=max(0.6, sigma_fine * 0.6), axis=-1, mode="nearest"), offsets)
    valley_penalty = (raw_valley / scale_denom).astype(np.float32)

    # 6. Per-vertex SNR confidence (high when a crisp sheet contrast exists, low in uniform fog/air)
    peak_to_trough = np.max(g_fine, axis=-1) - np.min(g_fine, axis=-1)
    snr_raw = peak_to_trough * np.clip(p_std[..., 0] / max(global_std, 1e-3), 0.0, 2.0)
    snr_ref = float(np.percentile(snr_raw[valid], 75)) if np.any(valid) else 1.0
    confidence = np.clip(snr_raw / max(snr_ref, 1e-4), 0.05, 1.0).astype(np.float32)
    confidence = np.where(valid, confidence, 0.0)

    return response.astype(np.float32), valley_penalty, confidence
