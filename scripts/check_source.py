"""Evaluate already-written #2923 repairs against the public June flattened intermediate.

The orientation and pixel-centre map follow the analysis linked in Villa #2923
by ate0339-rgb (vesuvius-seamcheck, 133390980db2879479f259e8ca47b35d73d6302b).
This module is never imported by a solver.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_replay import compare
from run_all_benchmarks import CACHE, DOC, INPUTS, OUT
from sheetsnap.repair import recurring_stripes
from sheetsnap.tifxyz_io import fetch_s3_tifxyz, read_tifxyz

PARENT = "PHercParis4/segments/20260623143441-w038-045/mesh/intermediate/tifxyz_flattened"
SNAPSHOT = DOC / "source_comparison.json"


def coords(mesh, rows, cols):
    return np.stack([a[rows, cols] for a in (mesh.x, mesh.y, mesh.z)], axis=-1).astype(float)


def projected(parent, rows, cols):
    """Sample a quarter-resolution UV grid reversed on both axes, with a one-cell margin."""
    h, w = parent.shape
    r = (h - 2) - np.clip((rows + 0.5)/4 - 0.5, 0, h - 3)
    c = (w - 2) - np.clip((cols + 0.5)/4 - 0.5, 0, w - 3)
    i, j = r.astype(int), c.astype(int)
    dy, dx = r - i, c - j
    result = np.zeros((*r.shape, 3), dtype=float)
    for y, wy in enumerate((1-dy, dy)):
        for x, wx in enumerate((1-dx, dx)):
            weight = wy * wx
            if np.any((weight > 0) & ~parent.valid[i+y, j+x]):
                raise ValueError("Missing support in flattened intermediate")
            result += weight[..., None] * coords(parent, i+y, j+x)
    return 4 * result


def stats(distances):
    d = np.asarray(distances)
    if not d.size or not np.isfinite(d).all():
        raise ValueError("Missing or nonfinite distances")
    return dict(n=int(d.size), rms=float(np.sqrt(np.mean(d**2))), median=float(np.median(d)),
                p95=float(np.percentile(d, 95)), maximum=float(d.max()))


def verify_frame(parent, original):
    """Verify the fixed map on all known points in bounded row blocks."""
    count, total, maximum = 0, 0., 0.
    for start in range(0, original.shape[0], 32):
        r, c = np.where(original.valid[start:start+32])
        if not r.size:
            continue
        r += start
        differences = projected(parent, r, c) - coords(original, r, c)
        squared = (differences**2).sum(axis=1)
        total += float(squared.sum())
        maximum = max(maximum, float(squared.max())**0.5)
        count += len(r)
    if count != 19_554_616 or maximum > 0.05:
        raise ValueError(f"Source map disagrees with June native mesh at known vertices ({count}, {maximum})")
    return dict(n=count, rms=(total/count)**0.5, maximum=maximum)


def spacing(original, bridge, mask):
    # Nine steps from left anchor to right anchor and four original steps on each side.
    r, c = np.where(mask & ~np.roll(mask, 1, axis=1))
    offsets = np.arange(-5, 13)
    if np.any(c < 5) or np.any(c+12 >= original.shape[1]):
        raise ValueError("Unexpected stripe near border")
    valid = original.valid[r[:, None], c[:, None] + offsets]
    complete = valid[:, :5].all(1) & valid[:, -5:].all(1)
    points = coords(bridge, r[complete, None], c[complete, None] + offsets)
    lengths = np.linalg.norm(np.diff(points, axis=1), axis=-1)
    local = np.median(lengths[:, [0, 1, 2, 3, 13, 14, 15, 16]], axis=1)
    ratio = lengths[:, 4:13].mean(1) / local
    if not np.isfinite(ratio).all():
        raise ValueError("Nonfinite spacing ratio")
    return dict(runs=len(r), complete=int(complete.sum()), p05=float(np.percentile(ratio, 5)),
                median=float(np.median(ratio)), p95=float(np.percentile(ratio, 95)),
                outside_10pct=int(((ratio < .90) | (ratio > 1.10)).sum()))


def measure(geometry):
    # Read completed candidates first. Neither fit receives the flattened coordinates.
    original = read_tifxyz(CACHE/"meshes/paris4")
    bridge = read_tifxyz(geometry)
    latest = OUT / (OUT/"latest.txt").read_text(encoding='utf-8').strip()
    ct = read_tifxyz(latest/"exp7.tifxyz")
    mask, starts = recurring_stripes(original.valid)
    assert len(starts) == 43 and int(mask.sum()) == 715536
    assert np.array_equal(bridge.valid, original.valid | mask)
    for key in "xyz":
        a, b = getattr(original, key), getattr(bridge, key)
        assert np.all((a.view("u4") == b.view("u4")) | ~original.valid)
    _, after = recurring_stripes(bridge.valid)
    assert not after

    folder = CACHE/"meshes/june-parent"
    parent = fetch_s3_tifxyz(PARENT, folder, INPUTS["bucket"])
    if parent.shape != (596, 2319):
        raise ValueError("Unexpected flattened grid")
    frame = verify_frame(parent, original)
    r, c = np.where(mask)
    reference = projected(parent, r, c)
    errors = np.linalg.norm(coords(bridge, r, c) - reference, axis=-1)
    worst = int(errors.argmax())
    # Same flanking anchors for all 89,442 runs. No source coordinates enter the chord.
    runs_r, starts_c = r[::8], c[::8]
    assert np.array_equal(c.reshape(-1, 8), starts_c[:, None] + np.arange(8))
    t = np.arange(1, 9)[None, :, None] / 9
    chord = ((1-t) * coords(original, runs_r, starts_c-1)[:, None, :]
             + t * coords(original, runs_r, starts_c+8)[:, None, :])
    chord_err = np.linalg.norm(chord.reshape(-1, 3) - reference, axis=-1)

    by_column = []
    for start in starts:
        subset = (c >= start) & (c < start + 8)
        by_column.append(dict(start=start, bridge=stats(errors[subset]), chord=stats(chord_err[subset])))
    assert sum(item["bridge"]["n"] for item in by_column) == len(r)

    roi = original.crop(1176, 1200, 6398, 6422)
    assert ct.valid.all() and np.array_equal(ct.xyz[roi.valid], roi.xyz[roi.valid])
    target = ~roi.valid
    assert target.sum() == 192
    local_r, local_c = np.where(target)
    ref = projected(parent, local_r+1176, local_c+6398)
    # The local bridge can differ from the full-grid bridge near the cropped boundary.
    local = read_tifxyz(latest/"exp7-bridge.tifxyz")
    assert local.valid.all() and np.array_equal(local.xyz[roi.valid], roi.xyz[roi.valid])
    return dict(parent=PARENT,
                files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(folder.glob("*")) if p.suffix in (".tif", ".json")},
                known=frame, remaining_recurring=len(after), spacing=spacing(original, bridge, mask),
                bridge=stats(errors), chord=stats(chord_err),
                per_stripe=by_column,
                worst_bridge_rc=[int(r[worst]), int(c[worst])],
                crop_bridge=stats(np.linalg.norm(local.xyz[target] - ref, axis=-1)),
                crop_ct=stats(np.linalg.norm(ct.xyz[target] - ref, axis=-1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path, help="Output directory of scripts/check_whole.py")
    parser.add_argument("--write", action="store_true", help="Replace the reference snapshot")
    args = parser.parse_args()
    result = measure(args.geometry)
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(rendered)
    if args.write:
        SNAPSHOT.write_text(rendered, encoding="utf-8")
    else:
        compare(json.loads(SNAPSHOT.read_text(encoding='utf-8')), result)
