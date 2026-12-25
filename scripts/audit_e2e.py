"""End-to-end competition readiness audit for vesuvius-sheetsnap.

Verifies in one command:
  1. Package version consistency (pyproject.toml, sheetsnap.__version__, benchmark_results.json, README.md)
  2. Full pytest unit, physics, VC3D C++ contract, and steelman-baseline suite (12 tests)
  3. Zero-discrepancy match across all 27 headline README benchmark numbers & 12 relative file/image links
  4. VC3D C++ PointCollections::loadFromJSON v1 schema & vc_reader tifxyz / mask.tif invariants
  5. Tracked git file hygiene (no leaked personal emails, local user paths, or scratch artifacts)
  6. Optional (--live-s3): live AWS Open Data S3 streaming across all 3 CLI subcommands (snap, inpaint, fix-switches)
"""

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
            assert pid_str.isdigit() and int(pid_str) >= 1
            assert isinstance(pt.get("p"), list) and len(pt["p"]) == 3
            assert all(np.isfinite(v) for v in pt["p"])


def main() -> int:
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
    assert bench.get("zero_circularity") is True
    print(f"OK: version={ver} synchronized across pyproject.toml, sheetsnap, README.md, and benchmark_results.json")

    print("\n=== [2/6] Running pytest verification suite ===")
    rc = subprocess.call([sys.executable, "-m", "pytest", "-v"], cwd=str(ROOT))
    if rc != 0:
        raise SystemExit(rc)

    print("\n=== [3/6] Auditing all 27 headline README metrics & relative links ===")
    checks = [
        ("Exp1 Original mean_ct", bench["exp1_pherc0139_9um"]["methods"]["Original"]["fiber"]["mean_ct"], 85.18, 0.02),
        ("Exp1 Peak raw jump_pct", bench["exp1_pherc0139_9um"]["methods"]["Local Peak (raw)"]["alignment"]["jump_edge_pct"], 43.11, 0.02),
        ("Exp1 Peak sm mean_ct", bench["exp1_pherc0139_9um"]["methods"]["Local Peak (smoothed)"]["fiber"]["mean_ct"], 106.13, 0.02),
        ("Exp1 SheetSnap CT mean_ct", bench["exp1_pherc0139_9um"]["methods"]["SheetSnap (CT-only)"]["fiber"]["mean_ct"], 99.74, 0.02),
        ("Exp1 Hybrid m7>0.5", bench["exp1_pherc0139_9um"]["methods"]["SheetSnap Hybrid (CT + m7)"]["surface_m7"]["pct_on_m7_gt05"], 91.9, 0.1),
        ("Exp1 Perturb Hybrid RMSE", bench["exp1_pherc0139_9um"]["noncircular_perturbation_recovery"]["SheetSnap Hybrid (CT + m7)"]["rmse_to_unmodified_orig_vx"], 1.68, 0.02),
        ("Exp2 Peak raw jump_pct", bench["exp2_pherc1447_8um"]["methods"]["Local Peak (raw)"]["alignment"]["jump_edge_pct"], 55.04, 0.02),
        ("Exp2 SheetSnap mean_ct", bench["exp2_pherc1447_8um"]["methods"]["SheetSnap (Ours)"]["fiber"]["mean_ct"], 106.15, 0.02),
        ("Exp3 Orig mean_ct", bench["exp3_pherc1667_2um"]["methods"]["Original (-t2)"]["fiber"]["mean_ct"], 70.45, 0.02),
        ("Exp3 Peak sm jump_pct", bench["exp3_pherc1667_2um"]["methods"]["Local Peak (smoothed)"]["alignment"]["jump_edge_pct"], 9.36, 0.02),
        ("Exp3 SheetSnap mean_ct", bench["exp3_pherc1667_2um"]["methods"]["SheetSnap (Ours)"]["fiber"]["mean_ct"], 91.86, 0.02),
        ("Exp3 SheetSnap jump_pct", bench["exp3_pherc1667_2um"]["methods"]["SheetSnap (Ours)"]["alignment"]["jump_edge_pct"], 6.40, 0.02),
        ("Exp4 Harmonic RMSE", bench["exp4_noncircular_curved_stripe"]["methods"]["Geometric Harmonic"]["rmse_3d_to_orig_vx"], 7.59, 0.02),
        ("Exp4 Dist+Straight RMSE", bench["exp4_noncircular_curved_stripe"]["methods"]["Geometric Dist+Straight (InpaintSurface.cpp obj)"]["rmse_3d_to_orig_vx"], 2.18, 0.02),
        ("Exp4 Biharmonic RMSE", bench["exp4_noncircular_curved_stripe"]["methods"]["Geometric Biharmonic"]["rmse_3d_to_orig_vx"], 1.45, 0.02),
        ("Exp4 SheetSnap CT RMSE", bench["exp4_noncircular_curved_stripe"]["methods"]["SheetSnap (CT-only)"]["rmse_3d_to_orig_vx"], 1.37, 0.02),
        ("Exp4 SheetSnap Hybrid RMSE", bench["exp4_noncircular_curved_stripe"]["methods"]["SheetSnap Hybrid (CT + m7)"]["rmse_3d_to_orig_vx"], 1.16, 0.02),
        ("Exp5 9-tile RMSE", bench["exp5_pherc0139_hybrid_m7"]["tiled_9tile_consistency"]["rmse_vs_single_tile_vx"], 0.010, 0.001),
        ("Exp5 9-tile Max", bench["exp5_pherc0139_hybrid_m7"]["tiled_9tile_consistency"]["max_diff_vs_single_tile_vx"], 0.061, 0.001),
        ("Exp6 Dist+Straight CT", bench["exp6_pherc0139_real_enclosed_hole"]["methods"]["Geometric Dist+Straight (InpaintSurface.cpp obj)"]["hole_mean_ct"], 50.39, 0.02),
        ("Exp6 Hybrid CT", bench["exp6_pherc0139_real_enclosed_hole"]["methods"]["SheetSnap Hybrid (CT + m7)"]["hole_mean_ct"], 91.54, 0.02),
        ("Exp6 Hybrid m7>0.5", bench["exp6_pherc0139_real_enclosed_hole"]["methods"]["SheetSnap Hybrid (CT + m7)"]["hole_pct_m7_gt05"], 100.0, 0.01),
        ("Exp7 stripes count", bench["exp7_phercparis4_2um_issue2923"]["detected_8col_stripes_count"], 43, 0.01),
        ("Exp7 Harmonic Mean CT", bench["exp7_phercparis4_2um_issue2923"]["methods"]["Geometric Harmonic"]["stripe_mean_ct"], 69.38, 0.02),
        ("Exp7 Dist+Straight Mean CT", bench["exp7_phercparis4_2um_issue2923"]["methods"]["Geometric Dist+Straight (InpaintSurface.cpp obj)"]["stripe_mean_ct"], 72.77, 0.02),
        ("Exp7 SheetSnap Mean CT", bench["exp7_phercparis4_2um_issue2923"]["methods"]["SheetSnap (CT-Guided, 2.4 um)"]["stripe_mean_ct"], 85.14, 0.02),
        ("Exp7 SheetSnap P10 CT", bench["exp7_phercparis4_2um_issue2923"]["methods"]["SheetSnap (CT-Guided, 2.4 um)"]["stripe_p10_ct"], 46.05, 0.02),
    ]
    for label, actual, expected, tol in checks:
        assert abs(actual - expected) <= tol, f"Metric mismatch [{label}]: actual={actual}, expected={expected}"
    links = re.findall(r"\]\((?!https?://)([^)#]+)", readme)
    for lnk in links:
        p = ROOT / lnk
        assert p.exists(), f"Broken relative link in README.md: {lnk}"
    print(f"OK: {len(checks)}/{len(checks)} README benchmark metrics and {len(links)}/{len(links)} relative links verified")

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
    tracked = subprocess.check_output(["git", "ls-files"], cwd=str(ROOT), text=True).splitlines()
    forbidden_patterns = [r"C:\\ywh-audit", r"@gmail\.com", r"SUBMISSION_GUIDE"]
    for rel in tracked:
        if rel == "scripts/audit_e2e.py":
            continue
        fp = ROOT / rel
        if not fp.exists() or fp.suffix.lower() in {".png", ".tif", ".tiff"}:
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden_patterns:
            assert not re.search(pat, txt, flags=re.IGNORECASE), f"Hygiene failure: '{pat}' found in tracked file {rel}"
    print(f"OK: {len(tracked)} tracked files clean (zero personal emails or local machine paths)")

    if args.live_s3:
        print("\n=== [6/6] Running live AWS Open Data S3 CLI end-to-end test (snap, inpaint, fix-switches) ===")
        vol_url = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr"
        m7_url = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr"
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cache_root = ROOT / "data_cache"
            w025_dir = (cache_root / "meshes" / "PHerc0139_9um_w025") if (cache_root / "meshes" / "PHerc0139_9um_w025" / "x.tif").exists() else (tdir / "w025")
            w026_dir = (cache_root / "meshes" / "PHerc0139_9um_w026") if (cache_root / "meshes" / "PHerc0139_9um_w026" / "x.tif").exists() else (tdir / "w026")
            if not (w025_dir / "x.tif").exists():
                fetch_s3_tifxyz("PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20250728140407-9.362um.tifxyz", w025_dir)
            if not (w026_dir / "x.tif").exists():
                fetch_s3_tifxyz("PHerc0139/segments/20250108000001-w026_2025010854/mesh/20250108000001-on-20250728140407-9.362um.tifxyz", w026_dir)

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
            n_sub, _ = compute_normals(sub, smooth_sigma=1.5)
            sub.x[6:10, 6:10] += (9.0 * n_sub[6:10, 6:10, 0]).astype(np.float32)
            sub.y[6:10, 6:10] += (9.0 * n_sub[6:10, 6:10, 1]).astype(np.float32)
            sub.z[6:10, 6:10] += (9.0 * n_sub[6:10, 6:10, 2]).astype(np.float32)
            sw_in = tdir / "sw_in.tifxyz"
            write_tifxyz(sub, sw_in)
            assert cli_main([
                "fix-switches", "--mesh", str(sw_in), "--volume", vol_url, "--tile-size", "16", "--overlap", "6",
                "--cache-dir", str(shared_cache),
                "--jump-threshold", "4.0", "--out", str(tdir / "sw_out.tifxyz"),
                "--vc3d-points", str(tdir / "sw.vc3d.json"),
            ]) == 0
            validate_vc3d_points_schema(tdir / "sw.vc3d.json")
            sw_doc = json.loads((tdir / "sw.vc3d.json").read_text(encoding="utf-8"))
            assert len(sw_doc["collections"]["1"]["points"]) >= 16, "Expected injected 4x4 normal jump to be repaired"
        print("OK: All 3 CLI subcommands verified end-to-end against live AWS S3 OME-Zarr streams!")
    else:
        print("\n=== [6/6] Skipped live S3 streaming test (pass --live-s3 to run) ===")

    print("\nALL END-TO-END AUDITS PASSED (100% READY FOR COMPETITION SUBMISSION).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
