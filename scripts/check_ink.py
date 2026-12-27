"""Score existing public L2 ink predictions on native-grid strip holdouts.

Requires the pinned Seamcheck projection code on PYTHONPATH. This is a replay
of a model output, not a letter annotation or evidence of improved legibility.
"""

import argparse
from pathlib import Path
import json
import subprocess

import numpy as np
from addendum import projection
from sheetsnap.repair import biharmonic_3d_bridge, recurring_stripes
from sheetsnap import read_tifxyz
from run_all_benchmarks import CACHE
from villa_comparator import load_pr, COMMIT

SEAMCHECK = "133390980db2879479f259e8ca47b35d73d6302b"
TOP, BOTTOM = 1177, 1205
START, STOP = 12, 20


def controls(mesh, start, pr):
    crop = mesh.crop(TOP, BOTTOM, start - START, start + STOP)
    if not crop.valid.all():
        return None
    original = crop.xyz.copy()
    hidden = np.zeros(crop.shape, bool)
    hidden[:, START:STOP] = True
    crop.valid[hidden] = False
    for axis in (crop.x, crop.y, crop.z):
        axis[hidden] = -1
    # Both algorithms receive only the visible flanks. The original grid
    # below is used solely for replaying the already published image.
    bridge = biharmonic_3d_bridge(crop, hidden)
    linear = crop.xyz.copy()
    t = np.arange(1, 9, dtype=float)[None, :, None] / 9
    linear[:, START:STOP] = (1 - t) * linear[:, START - 1 : START] + t * linear[:, STOP : STOP + 1]
    x, y, z, _ = pr.repair_tifxyz_arrays(crop.x, crop.y, crop.z)
    methods = dict(original=original, linear=linear, bridge=bridge.xyz)
    if pr.valid_mask_from_xyz(x, y, z).all():
        methods["villa_pr3120"] = np.stack([x, y, z], axis=-1)
    for candidate in methods.values():
        assert np.array_equal(original[~hidden], candidate[~hidden])
    return methods


def measure(images, target):
    delta = np.abs(images.astype(np.int16) - target.astype(np.int16))
    return dict(
        pixels=delta.size,
        exact=int((delta == 0).sum()),
        absolute_sum=int(delta.sum()),
        mae=float(delta.mean()),
        above_16=int((delta > 16).sum()),
    )


def run(args):
    ext = Path(projection.__file__).resolve().parents[1]
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ext, text=True).strip()
        == SEAMCHECK
    )
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "addendum", "seamcheck"], cwd=ext, check=True
    )
    pr = load_pr(args.pr)
    mesh = read_tifxyz(CACHE / "meshes/paris4")
    bridge = read_tifxyz(args.geometry)
    mask, starts = recurring_stripes(mesh.valid)
    assert len(starts) == 43 and np.array_equal(mask | mesh.valid, bridge.valid)
    refs = {}
    ref, read = projection.readers(args.cache, refs)
    assert projection.FIRST == 5888
    samples, actual, frames, skipped = [], [], [], []
    for c in starts:
        c = int(c)
        assert mask[TOP:BOTTOM, c : c + 8].all()
        # Same 128 rows and 40 core columns for each actual stripe.
        cols = 5 * c + np.arange(-70, 110)
        patch = bridge.crop(TOP, BOTTOM, c - 17, c + 25)
        assert patch.valid.all()
        image = projection.project(patch.xyz, c - 17, TOP, cols, read)
        core = slice(70, 110)
        actual.append(
            dict(
                start=c,
                pixels=image[:, core].size,
                before_nonzero=int(np.count_nonzero(ref[:, cols[core]])),
                after_nonzero=int(np.count_nonzero(image[:, core])),
            )
        )
        frames.append((ref[:, cols], image))
        for shift in [-20, 20]:
            start = c + shift
            patches = controls(mesh, start, pr)
            if patches is None:
                skipped.append(start)
                continue
            target = 5 * start + np.arange(40)
            images = {
                name: projection.project(pts, start - START, TOP, target, read)
                for name, pts in patches.items()
            }
            samples.append(
                dict(
                    start=start,
                    metrics={
                        name: measure(values, ref[:, target]) for name, values in images.items()
                    },
                )
            )
        print(c, len(samples), len(refs), flush=True)

    def pooled(rows):
        keys = set.intersection(*(set(s["metrics"]) for s in rows))
        out = {}
        for name in sorted(keys):
            m = [v["metrics"][name] for v in rows]
            stats = {
                k: sum(v[k] for v in m) for k in ["pixels", "exact", "absolute_sum", "above_16"]
            }
            stats.update(
                mae=stats["absolute_sum"] / stats["pixels"],
                exact_fraction=stats["exact"] / stats["pixels"],
            )
            out[name] = stats
        return out

    matched = [s for s in samples if "villa_pr3120" in s["metrics"]]
    result = dict(
        projection_commit=SEAMCHECK,
        pr_commit=COMMIT,
        model=projection.MODEL,
        shard=46,
        first_row=projection.FIRST,
        rows=128,
        core_cols=40,
        shift=[-20, 20],
        real=actual,
        controls=samples,
        skipped=skipped,
        all_controls=pooled(samples),
        matched_count=len(matched),
        matched=pooled(matched) if matched else {},
        inputs=refs,
    )
    args.out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(args.frames, images=np.stack(frames), starts=np.array(starts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "pr", "cache", "out", "frames"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
