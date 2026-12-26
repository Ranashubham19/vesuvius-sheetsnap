"""Run selected upstream sources on synthetic fixtures or the saved Exp 6 and 7 outputs."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from sheetsnap.baselines import geometric_dist_straight_inpaint
from sheetsnap.tifxyz_io import (TifxyzMesh, export_vc3d_points_json, read_tifxyz, write_tifxyz)
from run_all_benchmarks import CACHE, OUT


def verify_io(build, surface, markers):
    out = build / "roundtrip.json"
    subprocess.run([build/"io", surface/"meta.json", markers, out], check=True)
    original, restored = (json.loads(p.read_text(encoding='utf-8'))["collections"]["1"] for p in (markers, out))
    for key in ("uuid", "name", "tags", "metadata"):
        assert original[key] == restored[key]
    assert original["points"].keys() == restored["points"].keys()
    for pid, point in original["points"].items():
        assert point["p"] == restored["points"][pid]["p"]
    print(surface.name, "native metadata and marker round trip passed", len(original["points"]))


def compare(build, mesh, border=False):
    xyz = mesh.xyz
    xyz[~mesh.valid] = -1
    raw = subprocess.run([build/"inpaint", *map(str, mesh.shape)], input=xyz.tobytes(),
                         stdout=subprocess.PIPE, check=True).stdout
    native = np.frombuffer(raw, np.float32).reshape(xyz.shape)
    assert np.array_equal(native[mesh.valid], xyz[mesh.valid])
    if border:
        assert np.array_equal(native, xyz)
        print("Native implementation skipped the border stripe")
        return
    target = ~mesh.valid
    assert np.all(native[target] >= 0)
    ours = geometric_dist_straight_inpaint(mesh, target, max_nfev=400)
    deviation = np.linalg.norm(ours.mesh.xyz[target] - native[target], axis=1)
    print("SciPy vs Ceres, max vertex distance (vx)", float(deviation.max()))
    assert deviation.max() < 0.1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    y, x = np.indices((10, 10), dtype="f4")
    mesh = TifxyzMesh(x + 1, y + 1, np.ones_like(x), np.ones_like(x, bool), scale=(0.1, 0.2))
    mesh.valid[4:6, 4:6] = False
    surface = write_tifxyz(mesh, args.build/"surface")
    pts = export_vc3d_points_json(mesh.xyz[mesh.valid], args.build/"fixture.json")
    verify_io(args.build, surface, pts)
    compare(args.build, mesh)
    mesh.valid[:, 4:6] = False
    compare(args.build, mesh, border=True)
    if args.real:
        latest = OUT / (OUT/"latest.txt").read_text(encoding='utf-8')
        for n in [6, 7]:
            verify_io(args.build, latest/f"exp{n}.tifxyz", latest/f"exp{n}.vc3d.json")
        compare(args.build, read_tifxyz(CACHE/"meshes/w025").crop(123, 147, 61, 85))
        compare(args.build, read_tifxyz(CACHE/"meshes/paris4").crop(1176, 1200, 6398, 6422), border=True)


if __name__ == "__main__":
    main()
