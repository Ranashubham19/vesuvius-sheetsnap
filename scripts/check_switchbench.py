"""Compare raw flags and a shorter review list using SwitchBench-natural v1."""

from pathlib import Path
import argparse
import json
import subprocess
import sys
import numpy as np
from sheetsnap import read_tifxyz, detect_sheet_switch_suspects
from sheetsnap.review import priority_switch_mask

COMMIT = "db465df24eaba9372f106f81aaba27579e13307c"


def run(kit, patches, out):
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=kit, text=True).strip() == COMMIT
    )
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "tools/switchbench_kit", "results"],
        cwd=kit,
        check=True,
    )
    sys.path.insert(0, str(kit.resolve()))
    from tools.switchbench_kit.corpus import load_benchmark
    from tools.switchbench_kit.scoring import score
    from tools.switchbench_kit.alarms import load_alarms
    from tools.switchbench_kit.leaderboard import load_strata, strata_recall
    from tools.switchbench_kit.geometry import load_tifxyz

    out.mkdir(exist_ok=True, parents=True)
    alerts = {"raw": {}, "priority": {}, "random_same_count": {}}
    rng = np.random.default_rng(20261226)
    total = 0
    for path in sorted(patches.iterdir()):
        if not (path / "x.tif").exists():
            continue
        mesh = read_tifxyz(path)
        assert np.array_equal(mesh.valid, np.isfinite(load_tifxyz(path)).all(-1))
        total += int(mesh.valid.sum())
        raw = detect_sheet_switch_suspects(mesh)
        priority = priority_switch_mask(mesh, raw)
        assert not np.any(priority & ~raw)
        for key, mask in (("raw", raw), ("priority", priority)):
            alerts[key][path.name] = np.argwhere(mask).tolist()
        # Single deterministic comparison, matching the number of markers per patch.
        ids = rng.choice(int(raw.sum()), size=int(priority.sum()), replace=False)
        alerts["random_same_count"][path.name] = np.argwhere(raw)[np.sort(ids)].tolist()
    # The benchmark labels are only accessed after generating the predictions.
    bench = load_benchmark(kit / "results/switchbench_natural_v1_events.json", patches)
    strata = load_strata(kit / "results/switchbench_natural_v1_leaderboard/strata_sf.json")
    assert sorted(alerts["raw"]) == sorted(bench.patches) and len(bench.patches) == 237
    result = dict(kit_commit=COMMIT, valid_vertices=total)
    for label, points in alerts.items():
        filename = out / (label + ".json")
        filename.write_text(json.dumps(points) + "\n", encoding="utf-8")
        s = score(bench, load_alarms(filename, bench, fmt="grid", detector=label))
        assert s["corpus"]["geometry_check"] == "match"
        assert not s["detector"]["dropped_invalid_vertices"]
        result[label] = dict(
            corpus_sha256=s["corpus"]["sha256"],
            geometry_sha256=s["corpus"]["geometry_sha256"],
            alarms_sha256=s["detector"]["sha256"],
            flags=s["detector"]["alarms_on_scored_patches"],
            patches=s["detector"]["patches_with_verdict"],
            settings=s["settings"],
            recall=s["recall"],
            false_alarms=s["false_alarms"],
            strata=strata_recall(s, strata),
        )
        print(label, result[label]["flags"], s["recall"]["hits"], s["false_alarms"]["per_100mm"])
    (out / "switchbench.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "patches", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
