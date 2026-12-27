"""Verify the saved PHercParis4 guard output after check_source.py has checked the parent."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from check_source import coords, projected, stats
from run_all_benchmarks import CACHE
from sheetsnap.repair import recurring_stripes
from sheetsnap.tifxyz_io import read_tifxyz


def review_mask(path, target, starts):
    deferred = np.zeros_like(target)
    with path.open(encoding="utf-8", newline="") as source:
        for item in csv.DictReader(source):
            r, c, end = (int(item[k]) for k in ("uv_row", "start_column", "end_column_exclusive"))
            if not (0 <= r < target.shape[0] and c in starts and end == c + 8
                    and target[r, c:end].all() and not deferred[r, c:end].any()
                    and item["reasons"]):
                raise ValueError(f"Invalid or duplicate review row {item}")
            deferred[r, c:end] = True
    return deferred


def verify(geometry, guarded):
    original = read_tifxyz(CACHE / "meshes/paris4")
    full = read_tifxyz(geometry)
    saved = read_tifxyz(guarded)
    target, starts = recurring_stripes(original.valid, 8)
    deferred = review_mask(guarded / "stripe_review.csv", target, starts)
    kept = target & ~deferred
    if (len(starts), int(kept.sum()), int(deferred.sum())) != (43, 709488, 6048):
        raise ValueError("The June stripe counts changed")
    if not (np.array_equal(full.valid, original.valid | target)
            and np.array_equal(saved.valid, original.valid | kept)):
        raise ValueError("Mesh coverage disagrees with the review file")
    for axis in "xyz":
        a, b, c = (getattr(m, axis).view("u4") for m in (original, saved, full))
        if not np.array_equal(a[original.valid], b[original.valid]):
            raise ValueError("A known coordinate changed")
        if not np.array_equal(b[kept], c[kept]):
            raise ValueError("A retained proposal changed")

    # Evaluate only after checking coverage. Deferred coordinates exist only in the full fit.
    parent = read_tifxyz(CACHE / "meshes/june-parent")
    result = dict(known=int(original.valid.sum()), known_bit_identical=True,
                  valid_after=int(saved.valid.sum()), review_runs=int(deferred.sum() // 8),
                  unchanged_retained=True)
    for name, mesh, mask in (("retained", saved, kept), ("deferred", full, deferred)):
        r, c = np.where(mask)
        delta = np.linalg.norm(coords(mesh, r, c) - projected(parent, r, c), axis=1)
        result[name] = stats(delta)
        worst = delta.argmax()
        result[name]["worst_row_column"] = [int(r[worst]), int(c[worst])]
    printed = [f"{result[group][stat]:.3f}" for group, stat in
               (("retained", "rms"), ("retained", "maximum"), ("deferred", "rms"))]
    if printed != ["1.560", "40.796", "7.289"]:
        raise ValueError(f"Review results disagree with the README {printed}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path, help="Output of check_whole.py")
    parser.add_argument("guarded", type=Path, help="Output of inpaint --guard-stripes")
    args = parser.parse_args()
    print(json.dumps(verify(args.geometry, args.guarded), indent=2, allow_nan=False))
