"""Check package, tests, generated report, image integrity, markers and optional S3 CLI runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

import sheetsnap
from report import sync
from sheetsnap.cli import main as cli_main
from sheetsnap.ct_profile import compute_normals
from sheetsnap.tifxyz_io import export_vc3d_points_json, fetch_s3_tifxyz, read_tifxyz, write_tifxyz


ROOT = Path(__file__).resolve().parent.parent


def _check_uuid(val: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", val))


def validate_vc3d_points_schema(path: Path) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc.get("vc_pointcollections_json_version") == "1", f"{path}: missing vc_pointcollections_json_version == '1'"
    cols = doc.get("collections")
    assert isinstance(cols, dict) and len(cols) >= 1, f"{path}: missing collections object"
    for cid_str, col in cols.items():
        assert cid_str.isdigit() and int(cid_str) >= 1, f"{path}: collection key must be >= 1 uint64 string, got {cid_str}"
        assert _check_uuid(col.get("uuid", "")), f"{path}: invalid RFC-4122 uuid {col.get('uuid')}"
        assert isinstance(col.get("name"), str) and len(col["name"]) > 0
        assert isinstance(col.get("color"), list) and len(col["color"]) == 3
        assert isinstance(col.get("metadata"), dict) and isinstance(col["metadata"].get("winding_is_absolute"), bool)
        if "tags" in col:
            assert all(isinstance(k, str) and isinstance(v, str) for k, v in col["tags"].items())
        pts = col.get("points")
        assert isinstance(pts, dict)
        for pid_str, pt in pts.items():
            assert pt.get("id") == int(pid_str)
            assert pt.get("wind_a") is None and pt["creation_time"] > 0
            assert pid_str.isdigit() and int(pid_str) >= 1
            assert isinstance(pt.get("p"), list) and len(pt["p"]) == 3
            assert all(np.isfinite(v) for v in pt["p"])


def main() -> int:
    if not __debug__:
        raise RuntimeError("Run validation with assertions enabled")
    parser = argparse.ArgumentParser(description="Run end-to-end SheetSnap repository & VC3D compatibility audit.")
    parser.add_argument("--live-s3", action="store_true", help="Also run all 3 CLI subcommands against live AWS S3 data.")
    args = parser.parse_args()

    print("=== [1/6] Checking version & packaging metadata ===")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    bench = json.loads((ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))
    ver = sheetsnap.__version__
    assert f'version = "{ver}"' in pyproject, f"pyproject.toml version mismatch vs {ver}"
    assert f"v{ver}" in readme, f"README.md missing v{ver}"
    assert bench.get("version") == ver, f"benchmark_results.json version {bench.get('version')} != {ver}"
    assert bench["experiments"][3]["filled"] == 96
    assert len(bench["experiments"][6]["controls"]) == 24
    print(f"OK: version={ver} synchronized across pyproject.toml, sheetsnap, README.md, and benchmark_results.json")

    print("\n=== [2/6] Running pytest verification suite ===")
    rc = subprocess.call([sys.executable, "-m", "pytest", "-v"], cwd=str(ROOT))
    if rc != 0:
        raise SystemExit(rc)

    print("[3/6] Checking README, issue correction and seven figure hashes")
    sync()
    assert len(bench["experiments"]) == 7
    for row in bench["experiments"]:
        if "filled" in row:
            assert row["changed_known"] == 0 and all(d["converged"] for d in row["dist_straight"])
    assert (ROOT / "LICENSE").read_text(encoding='utf-8').startswith("MIT License")
    links = re.findall(r"\]\((?!https?://)([^)#]+)", readme)
    for lnk in links:
        p = ROOT / lnk
        assert p.exists(), f"Broken relative link in README.md: {lnk}"
    print(f"Verified generated reports and {len(links)} relative links")

    print("\n=== [4/6] Validating VC3D PointCollections::loadFromJSON v1 schema ===")
    with tempfile.TemporaryDirectory() as td:
        p_json = export_vc3d_points_json(
            np.array([[10.5, 20.25, 30.75], [40.0, 50.0, 60.0]]),
            Path(td) / "test.vc3d.json",
            collection_name="audit_markers",
            metadata={"mesh": "audit", "count": 2},
        )
        validate_vc3d_points_schema(p_json)
    print("OK: VC3D PointCollections v1 JSON contract verified")

    print("\n=== [5/6] Auditing tracked git file hygiene ===")
    if (ROOT / ".git").exists():
        tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
        for rel in tracked:
            fp = ROOT / rel
            assert fp.exists() and fp.stat().st_size < 5 * 1024**2, rel
            assert not set(fp.relative_to(ROOT).parts).intersection(
                {"data_cache", "chunk_cache", ".venv", "outputs", "__pycache__", ".pytest_cache"}), rel
            assert fp.suffix not in {".raw", ".pyc", ".tif", ".npy", ".env"}, rel
            if fp.suffix != ".png":
                assert not re.search(r"(?:/home/|/Users/|/workspace/)[A-Za-z0-9]|@gmail[.]com", fp.read_text(encoding='utf-8')), rel
        print(f"Checked {len(tracked)} paths for caches, oversized files and local paths")
    else:
        print("Git file inventory skipped outside a checkout")

    if args.live_s3:
        print("\n=== [6/6] Running live AWS Open Data S3 CLI end-to-end test (snap, inpaint, fix-switches) ===")
        sources = json.loads((ROOT/"docs/inputs.json").read_text(encoding='utf-8'))
        vol_url = sources["bucket"] + "/" + sources["volumes"]["w025"]
        m7_url = sources["bucket"] + "/" + sources["volumes"]["m7"]
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            w025_dir, w026_dir = tdir / "w025", tdir / "w026"
            fetch_s3_tifxyz(sources["meshes"]["w025"], w025_dir)
            fetch_s3_tifxyz(sources["meshes"]["w026"], w026_dir)
            shared_cache = tdir / "chunk_cache"

            # 1. snap (without disk cache first on 1st command or shared across all 3 CLI runs)
            assert cli_main([
                "snap", "--mesh", str(w025_dir), "--volume", vol_url, "--surface-pred", m7_url,
                "--neighbor", str(w026_dir), "--crop", "123,139,61,77", "--tile-size", "12", "--overlap", "4",
                "--cache-dir", str(shared_cache),
                "--write-mask", "--out", str(tdir / "snap.tifxyz"), "--export-obj", str(tdir / "snap.obj"),
                "--vc3d-points", str(tdir / "snap.vc3d.json"),
            ]) == 0
            snapped = read_tifxyz(tdir / "snap.tifxyz")
            assert np.all(snapped.xyz[snapped.valid] >= 0.0)
            validate_vc3d_points_schema(tdir / "snap.vc3d.json")

            # 2. inpaint (real hole at r=[134..136], c=[72..74])
            assert cli_main([
                "inpaint", "--mesh", str(w025_dir), "--volume", vol_url, "--surface-pred", m7_url,
                "--neighbor", str(w026_dir), "--crop", "123,147,61,85", "--tile-size", "16", "--overlap", "6",
                "--cache-dir", str(shared_cache),
                "--out", str(tdir / "inp.tifxyz"), "--vc3d-points", str(tdir / "inp.vc3d.json"),
            ]) == 0
            inpainted = read_tifxyz(tdir / "inp.tifxyz")
            assert int(np.sum(~inpainted.valid)) == 0, "Expected real interior 3x3 hole to be completely filled"
            validate_vc3d_points_schema(tdir / "inp.vc3d.json")

            # 3. fix-switches (displace 4x4 interior island +9 vx along surface normal)
            sub = read_tifxyz(w025_dir).crop(123, 147, 61, 85)
            assert np.array_equal(inpainted.xyz[sub.valid], sub.xyz[sub.valid])
            ref = sub.copy()
            n_sub, _ = compute_normals(sub, smooth_sigma=1.5)
            # The original injection has a missing diagonal anchor at [11, 11].
            # Keep that case and shift one column left for a fully supported proposal.
            for col in (6, 5):
                sub = ref.copy()
                inj = np.zeros(sub.shape, dtype=bool)
                inj[6:10, col:col+4] = True
                for i, axis in enumerate((sub.x, sub.y, sub.z)):
                    axis[inj] += (9.0 * n_sub[inj, i]).astype(np.float32)
                sw_in = write_tifxyz(sub, tdir / f"sw_in_{col}.tifxyz")
                review = tdir / f"sw_review_{col}.tifxyz"
                assert cli_main(["fix-switches", "--mesh", str(sw_in), "--out", str(review)]) == 0
                assert np.array_equal(read_tifxyz(review).xyz, sub.xyz)
                assert not np.load(review / "switch_changed.npy").any()
                flags = np.load(review / "switch_suspects.npy")
                assert flags[inj].any()
                output = tdir / f"sw_out_{col}.tifxyz"
                markers = tdir / f"sw_{col}.vc3d.json"
                assert cli_main([
                    "fix-switches", "--propose-repair", "--mesh", str(sw_in), "--volume", vol_url,
                    "--tile-size", "16", "--overlap", "6", "--cache-dir", str(shared_cache),
                    "--jump-threshold", "4.0", "--out", str(output), "--vc3d-points", str(markers),
                ]) == 0
                validate_vc3d_points_schema(markers)
                fixed = read_tifxyz(output)
                assert np.array_equal(fixed.valid, ref.valid)
                changed = np.any(fixed.xyz != sub.xyz, axis=-1)
                assert np.array_equal(changed, np.load(output / "switch_changed.npy"))
                assert np.array_equal(flags, np.load(output / "switch_suspects.npy"))
                report = json.loads((output / "switch_review.json").read_text(encoding='utf-8'))
                if col == 6:
                    assert report["skipped_components"] == 1 and not changed.any()
                    print("Original injection next to invalid anchor: skipped, retained flags", flags.sum())
                    continue
                errors = np.linalg.norm(fixed.xyz[inj] - ref.xyz[inj], axis=-1)
                collateral = int((changed & ~inj & ref.valid).sum())
                print("Supported injection one column left, RMSE (vx)", float(np.sqrt(np.mean(errors**2))),
                      "additional vertices changed", collateral)
                assert report["proposed_components"] == 1
                assert changed[inj].all() and np.max(errors) < 9.
                assert collateral <= 48
        print("OK: All 3 CLI subcommands verified end-to-end against live AWS S3 OME-Zarr streams!")
    else:
        print("\n=== [6/6] Skipped live S3 streaming test (pass --live-s3 to run) ===")

    print("\nSelected checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
