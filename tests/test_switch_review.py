"""Review should retain evidence even when a candidate appears smooth."""

import json

import numpy as np
import pytest

from sheetsnap import (
    RepairConfig,
    TifxyzMesh,
    detect_and_fix_sheet_switches,
    detect_sheet_switch_suspects,
    read_tifxyz,
    write_tifxyz,
)
from sheetsnap.cli import main


def plane():
    y, x = np.indices((40, 60), dtype=np.float32) * 20 + 40
    return TifxyzMesh(x, y, np.full_like(x, 40), np.ones_like(x, dtype=bool))


def test_review_default_does_not_rewrite_interior_or_read_ct(tmp_path):
    mesh = plane()
    mesh.z[15:22, 24:31] = 70
    mesh.valid[4, 5] = False
    src = write_tifxyz(mesh, tmp_path / "src")
    original = read_tifxyz(src)
    suspects = detect_sheet_switch_suspects(original)
    assert suspects.any()
    for i, extra in enumerate(([], ["--volume", str(tmp_path / "missing.zarr")])):
        dest, points = tmp_path / f"out{i}", tmp_path / f"flags{i}.vc3d.json"
        assert (
            main(
                [
                    "fix-switches",
                    "--mesh",
                    str(src),
                    "--out",
                    str(dest),
                    "--vc3d-points",
                    str(points),
                    *extra,
                ]
            )
            == 0
        )
        copy = read_tifxyz(dest)
        assert np.array_equal(copy.xyz.view("u4"), original.xyz.view("u4"))
        assert np.array_equal(copy.valid, original.valid)
        assert np.array_equal(np.load(dest / "switch_suspects.npy"), suspects)
        assert not np.load(dest / "switch_changed.npy").any()
        report = json.loads((dest / "switch_review.json").read_text(encoding='utf-8'))
        assert report["mode"] == "review"
        assert report["suspect_cells"] == int(suspects.sum())
        assert report["proposed_cells"] == report["changed_cells"] == 0
        markers = json.loads(points.read_text(encoding='utf-8'))["collections"]["1"]["points"]
        assert np.array_equal([pt["p"] for pt in markers.values()], original.xyz[suspects])


def test_persistent_jump_at_boundary_stays_flagged_even_with_opt_in():
    mesh = plane()
    mesh.z[:, 30:] = 70
    for opt_in in [False, True]:
        result = detect_and_fix_sheet_switches(
            mesh,
            config=RepairConfig(use_ct_snap=False),
            propose_repair=opt_in,
        )
        assert result.suspect_mask.sum() == 80
        assert result.stats["skipped_components"] == 1
        assert not result.repaired_mask.any()
        assert np.array_equal(result.mesh.xyz, mesh.xyz)
        assert np.array_equal(detect_sheet_switch_suspects(result.mesh), result.suspect_mask)


def test_invalid_anchor_or_enclosed_hole_blocks_proposal():
    for cell in [(12, 25), (18, 28)]:
        mesh = plane()
        mesh.z[15:22, 24:31] = 70
        mesh.valid[cell] = False
        result = detect_and_fix_sheet_switches(
            mesh,
            config=RepairConfig(use_ct_snap=False),
            propose_repair=True,
        )
        assert result.suspect_mask.any()
        assert not result.repaired_mask.any()
        assert np.array_equal(result.mesh.xyz, mesh.xyz)


def test_interior_proposal_keeps_raw_flags_separate():
    mesh = plane()
    mesh.z[15:22, 24:31] = 70
    before = mesh.xyz.copy()
    flags = detect_sheet_switch_suspects(mesh)
    result = detect_and_fix_sheet_switches(
        mesh,
        config=RepairConfig(use_ct_snap=False),
        propose_repair=True,
    )
    assert result.repaired_mask.sum() > flags.sum() > 0
    assert np.array_equal(result.suspect_mask, flags)
    assert np.array_equal(mesh.xyz, before)
    assert np.array_equal(result.mesh.xyz[~result.repaired_mask], before[~result.repaired_mask])
    assert np.max(np.abs(result.mesh.z - 40)) < 0.01


@pytest.mark.parametrize("extra", [["--propose-repair"], ["--propose"], ["--upsample", "2"]])
def test_no_implicit_repair_or_resampling(extra, tmp_path):
    with pytest.raises(SystemExit) as err:
        main(["fix-switches", "--mesh", "unused", "--out", str(tmp_path / "out"), *extra])
    assert err.value.code == 2


def test_interior_distance_does_not_depend_on_sample_alignment():
    from sheetsnap.intersections import neighbor_distances

    original = plane()
    neighbor = plane()
    neighbor.x += 5
    neighbor.z += 1
    # Nearest vertex distance sqrt(26), nearest face distance 1 except at the left edge.
    expected = np.ones_like(original.valid)
    expected[:, 0] = False
    assert np.array_equal(
        detect_sheet_switch_suspects(original, neighbor_meshes=[neighbor]), expected
    )
    assert np.all(neighbor_distances(original.xyz, [neighbor], 1) == 1)
    neighbor.valid[:] = False
    assert not detect_sheet_switch_suspects(original, neighbor_meshes=[neighbor]).any()


def test_point_triangle_interior_edge_vertex_and_degenerate():
    from sheetsnap.intersections import _point_triangle_squared

    triangles = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], float), (4, 1, 1))
    triangles[-1, 2] = [1, 0, 0]
    points = np.array([[0.25, 0.25, 2], [2, 2, 0], [-1, -1, 0], [1, 2, 0]], float)
    np.testing.assert_allclose(_point_triangle_squared(points, triangles), [4, 2, 2, 4])


def test_short_marker_list_preserves_raw_flags(tmp_path):
    mesh = plane()
    mesh.z[:, 30:] = 70
    src = write_tifxyz(mesh, tmp_path / "src")
    dest, markers = tmp_path / "review", tmp_path / "review.vc3d.json"
    assert (
        main(
            [
                "fix-switches",
                "--mesh",
                str(src),
                "--out",
                str(dest),
                "--vc3d-points",
                str(markers),
                "--priority-points",
            ]
        )
        == 0
    )
    raw = np.load(dest / "switch_suspects.npy")
    priority = np.load(dest / "switch_priority.npy")
    assert raw.sum() == 80 and 0 < priority.sum() < raw.sum() and not (priority & ~raw).any()
    assert not np.load(dest / "switch_changed.npy").any()
    pts = json.loads(markers.read_text(encoding='utf-8'))["collections"]["1"]["points"]
    np.testing.assert_array_equal([pt["p"] for pt in pts.values()], mesh.xyz[priority])


def test_soft_barrier_between_samples_and_isolated_neighbor():
    from sheetsnap.solver import compute_neighbor_winding_barrier

    src, other = plane(), plane()
    other.x += 5
    other.z += 1
    normals = np.zeros_like(src.xyz)
    normals[..., 2] = 1
    use = np.zeros_like(src.valid)
    use[2, 2] = True
    offsets = np.array([-4, 0, 1, 2, 6])
    values = compute_neighbor_winding_barrier(src, normals, use, offsets, [other])
    np.testing.assert_allclose(values[2, 2], [0, 5.12, 8, 5.12, 0])
    assert not values[~use].any()
    other.valid[:] = False
    other.valid[2, 2] = True
    other.x -= 5
    isolated = compute_neighbor_winding_barrier(src, normals, use, offsets, [other])
    np.testing.assert_allclose(isolated, values)
