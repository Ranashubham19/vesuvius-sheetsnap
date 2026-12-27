"""Exercise geometry checks without PR masks, external references or CT data."""

import csv
import json

import numpy as np
import pytest

from sheetsnap import TifxyzMesh, read_tifxyz, write_tifxyz
from sheetsnap.cli import main
from sheetsnap.repair import recurring_stripes
from sheetsnap.stripe_guard import screen_stripes


def plane(start=5, size=4):
    y, x = np.indices((12, 18), dtype=np.float32) * 20 + 30
    candidate = TifxyzMesh(x, y, np.full_like(x, 100), np.ones_like(x, dtype=bool))
    src = candidate.copy()
    src.valid[:, start : start + size] = False
    for a in (src.x, src.y, src.z):
        a[~src.valid] = -1
    return src, candidate


def check(src, candidate):
    mask, starts = recurring_stripes(src.valid, 4)
    return screen_stripes(src, candidate, mask, starts, 4)


def test_flat_passes_and_missing_flanks_defer_whole_runs():
    src, candidate = plane()
    skip, rows = check(src, candidate)
    assert not skip.any() and not rows
    src, candidate = plane(start=2)
    skip, rows = check(src, candidate)
    np.testing.assert_array_equal(skip, ~src.valid)
    assert len(rows) == 12 and all(row[-1] == "support" for row in rows)


@pytest.mark.parametrize("reason", ["step", "span", "turn", "fold", "support"])
def test_flagged_run_keeps_no_partial_proposals(reason):
    src, candidate = plane()
    if reason == "step":
        candidate.x[4, 6] += 10
    elif reason == "span":
        for a in (src, candidate):
            a.x[4, 9:] += 50
    elif reason == "turn":
        candidate.z[4, 6] += 10
    elif reason == "fold":
        candidate.y[4, 6] = candidate.y[5, 6]
    else:
        candidate.valid[4, 6] = False
    before = candidate.xyz.copy()
    skip, rows = check(src, candidate)
    assert skip[4, 5:9].all() and not (skip & src.valid).any()
    assert any(r == 4 and reason in failures.split("|") for r, _, _, failures in rows)
    np.testing.assert_array_equal(candidate.xyz, before)


def test_cli_guard_reports_only_actual_repairs(tmp_path, capsys):
    src, _ = plane()
    src.x[4, 9:] += 80
    path = write_tifxyz(src, tmp_path / "src")
    out, pts = tmp_path / "out", tmp_path / "review.vc3d.json"
    args = [
        "inpaint",
        "--geometry-only",
        "--stripe-width",
        "4",
        "--mesh",
        str(path),
        "--out",
        str(out),
    ]
    assert main([*args, "--guard-stripes", "--vc3d-points", str(pts)]) == 0
    stats = json.loads(capsys.readouterr().out)
    result = read_tifxyz(out)
    np.testing.assert_array_equal(result.xyz[src.valid], src.xyz[src.valid])
    assert not result.valid[4, 5:9].any()
    with (out / "stripe_review.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert any(r["uv_row"] == "4" and "span" in r["reasons"] for r in rows)
    assert stats["deferred_runs"] == len(rows)
    repaired = result.valid & ~src.valid
    assert stats["deferred_cells"] + stats["repaired_cells"] == 48
    assert repaired.sum() == stats["repaired_cells"] > 0
    points = json.loads(pts.read_text(encoding="utf-8"))["collections"]["1"]["points"]
    np.testing.assert_array_equal([v["p"] for v in points.values()], result.xyz[repaired])


def test_guard_requires_native_stripes():
    with pytest.raises(SystemExit):
        main(
            [
                "inpaint",
                "--geometry-only",
                "--guard-stripes",
                "--mesh",
                "unused",
                "--out",
                "unused2",
            ]
        )


def test_review_csv_rejects_duplicate_and_negative_rows(monkeypatch, tmp_path):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_stripe_review import review_mask

    target = np.zeros((3, 14), bool)
    target[:, 3:11] = True
    header = "uv_row,start_column,end_column_exclusive,reasons\n"
    entry = "1,3,11,step\n"
    path = tmp_path / "stripe_review.csv"
    path.write_text(header + entry, encoding="utf-8")
    seen = review_mask(path, target, [3])
    assert seen.sum() == 8 and seen[1, 3:11].all()
    for bad in (entry + entry, "-1,3,11,turn\n", "1,3,11,\n", "1,3,10,span\n"):
        path.write_text(header + bad, encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid or duplicate"):
            review_mask(path, target, [3])


def test_cli_detects_fold_where_eight_column_gaps_shift(tmp_path, capsys):
    # The intact surface is a sheared plane with positive row spacing everywhere.
    r, c = np.indices((12, 18), dtype=np.float32)
    mesh = TifxyzMesh(30 + 20*c, 100 + 4*r - 12*(c >= 5).astype(np.float32),
                      np.full_like(r, 100), np.ones_like(r, dtype=bool))
    mesh.valid[:6, 5:13] = False
    mesh.valid[6:, 6:14] = False
    for axis in (mesh.x, mesh.y, mesh.z):
        axis[~mesh.valid] = -1

    src = write_tifxyz(mesh, tmp_path / "src")
    out = tmp_path / "out"
    assert main(["inpaint", "--mesh", str(src), "--out", str(out),
                 "--geometry-only", "--stripe-width", "8", "--guard-stripes"]) == 0
    summary = json.loads(capsys.readouterr().out)
    saved = read_tifxyz(out)
    with (out / "stripe_review.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    # Both sides of the offset seam contain a proposed vertex on a folded quad.
    assert {(row["uv_row"], row["start_column"]) for row in rows
            if "fold" in row["reasons"].split("|")} == {("5", "5"), ("6", "6")}
    assert summary["deferred_cells"] == 16 and summary["repaired_cells"] == 80
    assert not saved.valid[5, 5:13].any() and not saved.valid[6, 6:14].any()
    np.testing.assert_array_equal(saved.xyz[mesh.valid], mesh.xyz[mesh.valid])


def test_fold_check_uses_only_the_four_vertices_of_each_quad():
    src, candidate = plane()
    # A missing vertex on the neighboring row cannot hide a different complete quad.
    candidate.valid[5, 5] = False
    candidate.y[4, 7] = candidate.y[5, 7]
    _, records = check(src, candidate)
    assert any(row == 4 and "fold" in reasons for row, _, _, reasons in records)
    # Once the degenerate edge itself is missing it contributes no complete quad.
    candidate.valid[5, 7] = False
    _, records = check(src, candidate)
    assert not any(row == 4 and "fold" in reasons for row, _, _, reasons in records)
