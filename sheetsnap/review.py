"""Rank a subset of raw geometric switch flags for human review."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from .ct_profile import compute_normals
from .tifxyz_io import TifxyzMesh


def priority_switch_mask(mesh: TifxyzMesh, suspects: np.ndarray) -> np.ndarray:
    """Keep strong, spatially coherent steps, then suppress redundant UV markers.

    Does not modify the input or authorize repairs. Small/gradual jumps, isolated
    proximity flags and a second defect close to a stronger one may be omitted.
    """
    if suspects.shape != mesh.shape:
        raise ValueError("Suspect mask must match the native grid")
    result = np.zeros(mesh.shape, dtype=bool)
    if not np.any(suspects):
        return result
    points = mesh.xyz.astype(float)
    normals, valid = compute_normals(mesh, smooth_sigma=2.5)
    valid = valid & mesh.valid & suspects
    score = np.zeros(mesh.shape)
    threshold = 0.5 * mesh.median_grid_spacing()
    # Sweep once along columns and once along rows. Both edges must be
    # flagged and agree in direction on at least two adjacent scan lines.
    for axis in (0, 1):
        pts = np.swapaxes(points, 0, axis)
        n = np.swapaxes(normals, 0, axis)
        use = np.swapaxes(valid, 0, axis)
        target = np.swapaxes(score, 0, axis)
        if min(use.shape) < 2:
            continue
        direction = n[:, 1:] + n[:, :-1]
        length = np.linalg.norm(direction, axis=-1)
        residual = np.sum(np.diff(pts, axis=1) * direction, axis=-1) / np.maximum(length, 1e-8)
        supported = use[:, :-1] & use[:, 1:] & (length > 1)
        for sign in (-1, 1):
            step = np.where(supported & (sign * residual >= threshold), sign * residual, 0.0)
            # Permit a one-column stagger between neighboring scan lines.
            near = maximum_filter1d(step, 3, axis=1, mode="constant")
            partner = np.zeros_like(step)
            partner[1:] = near[:-1]
            np.maximum(partner[:-1], near[1:], out=partner[:-1])
            strength = np.minimum(step, partner)
            np.maximum(target[:, :-1], strength, out=target[:, :-1])
            np.maximum(target[:, 1:], strength, out=target[:, 1:])
    # Greedy suppression, strongest first, row-major order on ties.
    rows, cols = np.nonzero(score)
    suppressed = np.zeros_like(result)
    for i in np.argsort(-score[rows, cols], kind="stable"):
        r, c = rows[i], cols[i]
        if not suppressed[r, c]:
            result[r, c] = True
            suppressed[max(0, r - 5) : r + 6, max(0, c - 5) : c + 6] = True
    return result
