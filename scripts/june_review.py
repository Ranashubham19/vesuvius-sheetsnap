"""Apply the release's proposed XYZ coordinates to an exact copy of the June mesh."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from sheetsnap import read_tifxyz, write_tifxyz
from sheetsnap.repair import recurring_stripes

DOC = Path(__file__).resolve().parents[1] / "docs"
DATA = DOC / "evaluation"
PATCH_SHA256 = "f2bd31747b047239aa88c6d09a748bd0fac7af67ff1437ac353958869a47dd8c"


def load_source(folder):
    expected = json.loads((DOC / "benchmark_results.json").read_text(encoding='utf-8'))["mesh_sha256"]
    if (folder / "mask.tif").exists():
        raise ValueError("Unexpected mask on the June source")
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if actual != expected["meshes/paris4/" + name]:
            raise ValueError("June input hash mismatch for " + name)
    mesh = read_tifxyz(folder)
    target, starts = recurring_stripes(mesh.valid)
    if len(starts) != 43 or target.sum() != 715536 or (mesh.valid & target).any():
        raise ValueError("Unexpected target selection")
    return mesh, target


def build(mesh, target, candidate, destination):
    full = read_tifxyz(candidate)
    if not np.array_equal(full.valid, mesh.valid | target):
        raise ValueError("Candidate has an unexpected validity mask")
    for s, t in zip((mesh.x, mesh.y, mesh.z), (full.x, full.y, full.z)):
        if not np.array_equal(s[mesh.valid].view("u4"), t[mesh.valid].view("u4")):
            raise ValueError("Candidate moved known vertices")
    xyz = np.column_stack([v[target] for v in (full.x, full.y, full.z)]).astype("<f4")
    with destination.open("xb") as out:
        np.savez_compressed(out, xyz=xyz)
    print("Patch SHA-256", hashlib.sha256(destination.read_bytes()).hexdigest())


def apply(mesh, target, xyz, deferred, include_deferred=False):
    if xyz.shape != (int(target.sum()), 3) or not np.isfinite(xyz).all() or (xyz < 0).any():
        raise ValueError("Invalid candidate coordinates")
    if (mesh.valid & target).any() or (deferred & ~target).any():
        raise ValueError("Mask includes positions outside the requested gaps")
    selected = target if include_deferred else target & ~deferred
    for k, axis in enumerate((mesh.x, mesh.y, mesh.z)):
        axis[selected] = xyz[selected[target], k]
    mesh.valid[selected] = True
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("patch", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="Separate review tifxyz directory")
    group.add_argument(
        "--build-from", type=Path, help="Pack a locally reproduced full bridge instead"
    )
    parser.add_argument(
        "--include-deferred", action="store_true", help="Include all 190 runs left open by PR 3120"
    )
    args = parser.parse_args()
    mesh, target = load_source(args.source)
    if args.build_from:
        if args.include_deferred:
            parser.error("Packing always includes every target")
        return build(mesh, target, args.build_from, args.patch)
    if hashlib.sha256(args.patch.read_bytes()).hexdigest() != PATCH_SHA256:
        raise ValueError("Use the v0.5.0 release patch. SHA-256 mismatch.")
    with np.load(args.patch, allow_pickle=False) as data:
        xyz = data["xyz"]
    deferred = np.zeros(mesh.shape, dtype=bool)
    with (DATA / "deferred.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            y, x, end = (
                int(row[field]) for field in ("uv_row", "start_column", "end_column_exclusive")
            )
            deferred[y, x:end] = True
    if deferred.sum() != 1520:
        raise ValueError("Incomplete review list")
    selected = apply(mesh, target, xyz, deferred, args.include_deferred)
    write_tifxyz(mesh, args.out)
    print(
        f"Wrote {selected.sum():,} proposals to {args.out}. Verify winding continuity before use."
    )


if __name__ == "__main__":
    main()
