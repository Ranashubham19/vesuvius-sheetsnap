"""Post-fit checks for recurring horizontal gaps on a native UV grid."""

from __future__ import annotations

import numpy as np


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _row_checks(xyz, width):
    """Check flanking pitch, chord, proposed step lengths and tangent direction."""
    delta = np.diff(xyz, axis=1)
    length = np.linalg.norm(delta, axis=-1)
    pitch = np.median(length[:, [0, 1, -2, -1]], axis=1)
    chord = xyz[:, -3] - xyz[:, 2]
    distance = np.linalg.norm(chord, axis=-1)
    expected = (width + 1) * pitch
    bad_span = (pitch <= 0) | (distance < 0.9 * expected) | (distance > 1.1 * expected)
    steps = length[:, 2:-2]
    bad_step = ((steps < 0.8 * pitch[:, None]) | (steps > 1.2 * pitch[:, None])).any(axis=1)
    # Include both visible edges immediately outside the proposed strip.
    unit = delta / np.maximum(length[..., None], 1e-12)
    turns = _dot(unit[:, 1:-2], unit[:, 2:-1])
    flanks = _dot(unit[:, 1], unit[:, -2])
    backwards = (_dot(unit[:, 1:-1], chord[:, None]) <= 0).any(axis=1)
    bad_turn = (turns < np.cos(np.pi / 4)).any(axis=1) | (flanks < 0.5) | backwards
    return bad_span, bad_step, bad_turn


def _folded_rows(points, valid):
    """Flag both rows for each complete quad with degenerate or opposing normals."""
    out = np.zeros(len(points), dtype=bool)
    # Check each quad in the fitted mesh. The neighboring row may have a
    # different gap start or a missing vertex elsewhere in the strip.
    vertical = valid[:-1] & valid[1:]
    r, col = np.nonzero(vertical[:, :-1] & vertical[:, 1:])
    a, b = points[r, col], points[r, col + 1]
    d, c = points[r + 1, col], points[r + 1, col + 1]
    # Same upper-left to lower-right split as the surface writer.
    n1, n2 = np.cross(b - a, c - a), np.cross(c - a, d - a)
    failed = r[_dot(n1, n2) <= 0]
    out[failed] = out[failed + 1] = True
    return out


def screen_stripes(original, candidate, targets, starts, width):
    """Return a rejection mask and row-level reasons without changing either mesh.

    Inputs use the exact mask and starts returned by recurring_stripes. The
    thresholds are review heuristics. A pass cannot establish winding identity.
    """
    if width < 1 or original.shape != candidate.shape or targets.shape != original.shape:
        raise ValueError("Expected a matching native grid and positive stripe width")
    if np.any(targets & original.valid):
        raise ValueError("A stripe cannot replace known vertices")
    rejected = np.zeros_like(original.valid)
    records = []
    h, w = original.shape
    for start in starts:
        end = start + width
        if start < 1 or end >= w:
            raise ValueError("Expected flanked stripes")
        # Check original flanks as nearby recurring starts can overlap in projection.
        rows = np.flatnonzero(
            targets[:, start]
            & original.valid[:, start - 1]
            & original.valid[:, end]
            & targets[:, start:end].all(axis=1)
        )
        if not len(rows):
            continue
        supported = np.zeros(h, dtype=bool)
        span, step, turn, fold = (np.zeros(h, dtype=bool) for _ in range(4))
        if start >= 3 and end + 3 <= w:
            section = slice(start - 3, end + 3)
            supported[rows] = (
                original.valid[rows, start - 3 : start].all(axis=1)
                & original.valid[rows, end : end + 3].all(axis=1)
                & candidate.valid[rows, section].all(axis=1)
            )
            points = np.stack(
                [axis[:, section] for axis in (candidate.x, candidate.y, candidate.z)], axis=-1
            ).astype(float)
            supported &= np.isfinite(points).all(axis=(1, 2))
            span[supported], step[supported], turn[supported] = _row_checks(
                points[supported], width
            )
            fold = _folded_rows(points[:, 2:-2], candidate.valid[:, start - 1 : end + 1])
        checks = {"support": ~supported, "span": span, "step": step, "turn": turn, "fold": fold}
        failed = rows[(~supported | span | step | turn | fold)[rows]]
        rejected[failed, start:end] = True
        for r in failed:
            records.append(
                (int(r), start, end, "|".join(k for k, flag in checks.items() if flag[r]))
            )
    return rejected, records
