"""Compare built-in geometric baselines and unmodified PR 3120 on the June grid.

Run after check_source.py. Arguments: geometry.tifxyz path/to/stripe_repair.py
"""

import csv
import json
import sys
from pathlib import Path
from dataclasses import asdict
import numpy as np

from sheetsnap import export_vc3d_points_json
from villa_comparator import COMMIT, DIGEST, load_pr
from check_source import CACHE, coords, projected, stats, recurring_stripes, read_tifxyz

mesh = read_tifxyz(CACHE / "meshes/paris4")
pr = load_pr(sys.argv[2])
assert np.array_equal(mesh.valid, pr.valid_mask_from_xyz(mesh.x, mesh.y, mesh.z))
px, py, pz, run = pr.repair_tifxyz_arrays(mesh.x, mesh.y, mesh.z)
for key, arr in zip("xyz", (px, py, pz)):
    assert np.array_equal(getattr(mesh, key)[mesh.valid].view("u4"), arr[mesh.valid].view("u4"))
bridge = read_tifxyz(Path(sys.argv[1]))
mask, starts = recurring_stripes(mesh.valid)
assert int(mask.sum()) == 715536 and len(starts) == 43
assert np.array_equal(bridge.valid, mesh.valid | mask)
for k in "xyz":
    assert np.array_equal(getattr(bridge, k)[mesh.valid], getattr(mesh, k)[mesh.valid])
row, col = np.where(mask)
assert np.all(row.reshape(-1, 8) == row[::8, None])
assert np.all(col.reshape(-1, 8) == col[::8, None] + np.arange(8))
r, c = row[::8], col[::8]
# Require three valid samples on each flank. Use the identical rows and columns for all methods.
ok = mesh.valid[r[:, None], c[:, None] + np.array([-3, -2, -1, 8, 9, 10])].all(axis=1)
r, c = r[ok], c[ok]
a, b, L, R, e, f = [coords(mesh, r, c + delta)[:, None, :] for delta in [-3, -2, -1, 8, 9, 10]]
t = np.arange(1, 9)[None, :, None] / 9.0


def hermite(left_slope, right_slope):
    return (
        (2 * t**3 - 3 * t**2 + 1) * L
        + (t**3 - 2 * t**2 + t) * 9 * left_slope
        + (-2 * t**3 + 3 * t**2) * R
        + (t**3 - t**2) * 9 * right_slope
    )


rows, cols = np.broadcast_arrays(r[:, None], c[:, None] + np.arange(8))
# No fitted parameters. Round each alternative to the same float32 coordinate precision.
pred = {
    "SheetSnap": coords(bridge, rows, cols),
    "linear": (1 - t) * L + t * R,
    "cubic_2pt": hermite(L - b, e - R),
    "cubic_3pt": hermite((3 * L - 4 * b + a) / 2, (-3 * R + 4 * e - f) / 2),
}
pr_points = np.stack([axis[rows, cols] for axis in (px, py, pz)], axis=-1)
accepted = pr.valid_mask_from_xyz(*np.moveaxis(pr_points, -1, 0))
assert accepted.any() and np.all(accepted == accepted[:, :1])
# Record runs where the two proposals disagree about whether to fill at all.
# No parent coordinates or score thresholds are used to choose these runs.
if len(sys.argv) > 3:
    folder = Path(sys.argv[3])
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "deferred.csv").open("w", newline="", encoding="utf-8") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(["uv_row", "start_column", "end_column_exclusive"])
        writer.writerows(
            (int(y), int(x), int(x) + 8) for y, x in zip(r[~accepted[:, 0]], c[~accepted[:, 0]])
        )
    export_vc3d_points_json(
        pred["SheetSnap"][~accepted],
        folder / "review.vc3d.json",
        collection_name="SheetSnap_proposals_deferred_by_PR3120",
        metadata={
            "source": "June PHercParis4 w038-045",
            "status": "Review only, no winding labels",
        },
    )
parent = read_tifxyz(CACHE / "meshes/june-parent")
ref = projected(parent, rows, cols)
err = {k: np.linalg.norm(v.astype("f4").astype(float) - ref, axis=-1) for k, v in pred.items()}
results = dict(
    total_runs=int(ok.size),
    complete_runs=int(ok.sum()),
    excluded_runs=int((~ok).sum()),
    stripes=len(starts),
    vertices=int(rows.size),
    stats={k: stats(v) for k, v in err.items()},
)
per_stripe = {
    str(start): {k: float(np.sqrt((v[c == start] ** 2).mean())) for k, v in err.items()}
    for start in starts
}
results["stripes_with_lower_rmse_than_SheetSnap"] = {
    k: sum(v[k] < v["SheetSnap"] for v in per_stripe.values()) for k in err if k != "SheetSnap"
}
results["per_stripe_rmse"] = per_stripe
common = {k: stats(v[accepted]) for k, v in err.items()}
common["villa_pr3120"] = stats(np.linalg.norm(pr_points[accepted] - ref[accepted], axis=1))
per_shared = {}
for start in starts:
    keep = accepted & (cols >= start) & (cols < start + 8)
    if keep.any():
        per_shared[str(start)] = dict(
            n=int(keep.sum()),
            bridge=stats(err["SheetSnap"][keep])["rms"],
            villa_pr3120=stats(np.linalg.norm(pr_points[keep] - ref[keep], axis=1))["rms"],
        )
pr_stats = asdict(run)
pr_stats.pop("elapsed_seconds")
results["matched"] = dict(
    commit=COMMIT,
    sha256=DIGEST,
    pr_full_grid=pr_stats,
    common_vertices=int(accepted.sum()),
    abstained_vertices=int((~accepted).sum()),
    stats=common,
    per_stripe=per_shared,
    bridge_on_abstentions=stats(err["SheetSnap"][~accepted]) if (~accepted).any() else None,
)
assert sum(row["n"] for row in per_shared.values()) == int(accepted.sum())
print(json.dumps(results, indent=2, allow_nan=False))
