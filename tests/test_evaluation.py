"""Check published denominators and offline review behavior without network access."""

import csv
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from sheetsnap import TifxyzMesh


DATA = Path(__file__).resolve().parents[1] / "docs" / "evaluation"


apply = runpy.run_path(str(DATA.parents[1] / "scripts" / "june_review.py"))["apply"]


def test_stripe_overlap_and_deferred_runs():
    d = json.loads((DATA / "stripes.json").read_text(encoding='utf-8'))
    match = d["matched"]
    with (DATA / "deferred.csv").open(encoding="utf-8") as f:
        rows = [tuple(map(int, row)) for row in list(csv.reader(f))[1:]]
    assert len(set(rows)) == len(rows) == 190
    series = match["per_stripe"]
    assert all(end - x == 8 and str(x) in series and 0 <= y < 2376 for y, x, end in rows)
    assert len(series) == d["stripes"] == 43
    n = sum(v["n"] for v in series.values())
    assert n == match["common_vertices"] == 714016
    assert 8 * len(rows) == match["abstained_vertices"] == match["bridge_on_abstentions"]["n"]
    assert n + 8 * len(rows) == d["vertices"] == 715536
    assert all(v["bridge"] < v["villa_pr3120"] for v in series.values())
    for metric, key in (("SheetSnap", "bridge"), ("villa_pr3120", "villa_pr3120")):
        score = match["stats"][metric]
        assert score["n"] == n
        assert sum(v["n"] * v[key] ** 2 for v in series.values()) / n == pytest.approx(
            score["rms"] ** 2
        )
    s = match["bridge_on_abstentions"]
    pooled = (s["n"] * s["rms"] ** 2 + n * match["stats"]["SheetSnap"]["rms"] ** 2) / d["vertices"]
    assert pooled == pytest.approx(d["stats"]["SheetSnap"]["rms"] ** 2)


def test_ink_totals_and_matched_windows():
    ink = json.loads((DATA / "ink.json").read_text(encoding='utf-8'))
    assert len(ink["real"]) == 43
    assert all(
        r["before_nonzero"] == 0 and r["after_nonzero"] == r["pixels"] == 5120 for r in ink["real"]
    )
    assert {r["start"] + shift for r in ink["real"] for shift in (-20, 20)} == {
        r["start"] for r in ink["controls"]
    }
    matched = [r for r in ink["controls"] if "villa_pr3120" in r["metrics"]]
    assert len(matched) == ink["matched_count"] == 84
    assert (
        sum(r["metrics"]["bridge"]["mae"] < r["metrics"]["villa_pr3120"]["mae"] for r in matched)
        == 39
    )
    for name, rows in (("all_controls", ink["controls"]), ("matched", matched)):
        for method, stats in ink[name].items():
            for field in ("pixels", "exact", "absolute_sum", "above_16"):
                assert stats[field] == sum(row["metrics"][method][field] for row in rows)
            assert stats["mae"] == stats["absolute_sum"] / stats["pixels"]
            assert stats["exact_fraction"] == stats["exact"] / stats["pixels"]


def test_switchbench_support():
    sb = json.loads((DATA / "switchbench.json").read_text(encoding='utf-8'))
    assert sb["priority"]["flags"] == sb["random_same_count"]["flags"] < sb["raw"]["flags"]
    for mode in ("raw", "priority", "random_same_count"):
        record = sb[mode]
        assert record["patches"] == 237
        assert record["geometry_sha256"] == sb["raw"]["geometry_sha256"]
        recall = record["recall"]
        assert recall["events"] == 213 and recall["recall"] == pytest.approx(recall["hits"] / 213)
        fa = record["false_alarms"]
        assert fa["per_100mm"] == pytest.approx(100 * fa["count"] / fa["negative_mm"])


def test_review_patch_selection_and_validation():
    target = np.array([[False, True, True, False], [False, True, True, False]])
    defer = np.zeros_like(target)
    defer[0, 2] = True

    def make():
        return TifxyzMesh(*(np.ones(target.shape, dtype="f4") for _ in range(3)), ~target)

    xyz = np.arange(12, dtype="f4").reshape(4, 3) + 2
    mesh = make()
    with pytest.raises(ValueError):
        apply(mesh, target, xyz[:-1], defer)
    with pytest.raises(ValueError):
        apply(mesh, target, xyz, ~target)
    assert np.array_equal(apply(mesh, target, xyz, defer), target & ~defer)
    assert np.array_equal(mesh.xyz[mesh.valid & target], xyz[[0, 2, 3]])
    assert (mesh.xyz[~target] == 1).all()
    assert np.array_equal(mesh.valid, ~defer)
    mesh = make()
    apply(mesh, target, xyz, defer, True)
    assert np.array_equal(mesh.xyz[target], xyz)
