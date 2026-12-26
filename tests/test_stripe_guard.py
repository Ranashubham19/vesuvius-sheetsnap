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
