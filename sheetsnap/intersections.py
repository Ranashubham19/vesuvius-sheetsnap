"""Veto transverse vertex moves through supplied neighboring triangle meshes."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _intersects(p, delta, triangles):
    """Two-sided Möller–Trumbore test. Degenerate and coplanar cases are skipped."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b - a, c - a
    h, q = np.cross(delta, v), np.cross(p - a, u)

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    det = dot(u, h)
    eps = 1e-9
    ok = np.abs(det) > 1e-12
    inv = np.divide(1., det, out=np.zeros_like(det), where=ok)
    s = dot(p - a, h) * inv
    t = dot(delta, q) * inv
    along = dot(v, q) * inv
    return ok & (s >= -eps) & (t >= -eps) & (s + t <= 1+eps) & (along >= -eps) & (along <= 1+eps)


def _triangles(mesh, lo, hi):
    """Filter complete triangles by bounding boxes, including partial quads."""
    h, w = mesh.shape
    step = max(1, 131072 // w)
    for start in range(0, h-1, step):
        rows = slice(start, start+step+1)
        valid = mesh.valid[rows]
        pts = np.stack([axis[rows] for axis in (mesh.x, mesh.y, mesh.z)], axis=-1)
        a, c = pts[:-1, :-1], pts[1:, 1:]
        for b, mask in ((pts[:-1, 1:], valid[:-1, 1:]), (pts[1:, :-1], valid[1:, :-1])):
            keep = valid[:-1, :-1] & valid[1:, 1:] & mask
            keep &= np.all(np.maximum(np.maximum(a, b), c) >= lo, axis=-1)
            keep &= np.all(np.minimum(np.minimum(a, b), c) <= hi, axis=-1)
            if keep.any():
                yield np.stack((a[keep], b[keep], c[keep]), axis=1).astype(float)


def veto_crossings(original, proposed, neighbors):
    """Restore vertices if the straight segment to the final position crosses a triangle."""
    blocked = np.zeros_like(original.valid)
    if not neighbors:
        return blocked
    before = (original.x, original.y, original.z)
    after = (proposed.x, proposed.y, proposed.z)
    moving = original.valid & proposed.valid
    moving &= (before[0] != after[0]) | (before[1] != after[1]) | (before[2] != after[2])
    if not moving.any():
        return blocked
    p = np.column_stack([a[moving] for a in before]).astype(float)
    b = np.column_stack([a[moving] for a in after]).astype(float)
    delta = b - p
    lo = np.minimum(p.min(0), b.min(0))
    hi = np.maximum(p.max(0), b.max(0))
    tree = cKDTree((p+b) * 0.5)
    max_half = np.linalg.norm(delta, axis=1).max() * 0.5
    hit = np.zeros(len(p), bool)
    for mesh in neighbors:
        for triangles in _triangles(mesh, lo, hi):
            centers = triangles.mean(axis=1)
            radius = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
            groups = tree.query_ball_point(centers, radius + max_half + 1e-8)
            counts = np.fromiter(map(len, groups), dtype=int)
            if counts.sum():
                i = np.concatenate(groups).astype(np.intp)
                tri = np.repeat(triangles, counts, axis=0)
                hit[i[_intersects(p[i], delta[i], tri)]] = True
    blocked[moving] = hit
    for source, dest in zip(before, after):
        dest[blocked] = source[blocked]
    return blocked
