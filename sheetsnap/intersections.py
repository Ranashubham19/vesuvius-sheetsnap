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


def _point_triangle_squared(p, triangles):
    """Squared distance to closed triangles, including edges and collapsed faces."""
    a, b, c = triangles.transpose(1, 0, 2)

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    n = np.cross(b-a, c-a)
    area2 = dot(n, n)
    inside = area2 > 0
    closest = np.full(len(p), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        e, delta = v-u, p-u
        inside &= dot(np.cross(e, delta), n) >= 0
        length2 = dot(e, e)
        t = np.divide(dot(delta, e), length2, out=np.zeros_like(length2), where=length2 > 0)
        offset = delta - np.clip(t, 0, 1)[:, None]*e
        closest = np.minimum(closest, dot(offset, offset))
    closest[inside] = dot(p-a, n)[inside]**2 / area2[inside]
    return closest


def neighbor_distances(points, neighbors, radius):
    """Minimum distance to vertices and complete triangles, capped at radius.

    Retain isolated vertices even when no triangle can be formed. Chunk the
    surface scan to avoid allocating a dense copy of every neighboring grid.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    squared = np.full(len(points), float(radius)**2)
    if not neighbors or radius <= 0 or not len(points):
        return np.sqrt(squared)
    tree = cKDTree(points)
    lo, hi = points.min(axis=0)-radius, points.max(axis=0)+radius

    def check(faces):
        centers = faces.mean(axis=1)
        bounds = np.linalg.norm(faces-centers[:, None], axis=2).max(axis=1) + radius
        # Split dense neighborhoods before materializing candidate pairs.
        counts = tree.query_ball_point(centers, bounds, return_length=True)
        if not counts.any():
            return
        if counts.sum() > 65536 and len(faces) > 1:
            mid = len(faces)//2
            check(faces[:mid])
            check(faces[mid:])
            return
        indices = np.concatenate(tree.query_ball_point(centers, bounds)).astype(np.intp)
        ids = np.repeat(np.arange(len(faces)), counts)
        for start in range(0, len(ids), 65536):
            sl = slice(start, start+65536)
            i = indices[sl]
            d2 = _point_triangle_squared(points[i], faces[ids[sl]])
            np.minimum.at(squared, i, d2)

    for neighbor in neighbors:
        step = max(1, 131072 // neighbor.shape[1])
        for start in range(0, neighbor.shape[0], step):
            rows = slice(start, start+step)
            a = np.stack([v[rows] for v in (neighbor.x, neighbor.y, neighbor.z)], axis=-1)
            keep = neighbor.valid[rows] & np.all((a >= lo) & (a <= hi), axis=-1)
            if keep.any():
                local = cKDTree(a[keep])
                d, _ = local.query(points, distance_upper_bound=radius)
                np.minimum(squared, d*d, out=squared)
        for faces in _triangles(neighbor, lo, hi):
            check(faces)
    return np.sqrt(squared)
