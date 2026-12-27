"""Counterexamples from the December audit."""
import json
from urllib.error import HTTPError

import numpy as np
import pytest
import tifffile
from scipy.ndimage import map_coordinates

from sheetsnap.baselines import _grid_terms, _losses, geometric_dist_straight_inpaint
from sheetsnap.cli import main
from sheetsnap.ct_profile import SheetProfileConfig
from sheetsnap.omezarr import OmeZarrVolume
from sheetsnap.repair import recurring_stripes
from sheetsnap.solver import SnapConfig, _min_conv_quad_1d_batch, snap_surface_global
from sheetsnap.tifxyz_io import TifxyzMesh, read_tifxyz, write_tifxyz
from sheetsnap.tiled import TileConfig, _tile_ranges, inpaint_holes_tiled, snap_surface_tiled


def plane(start=30, stop=190, z=100):
    y, x = np.mgrid[start:stop:20, start:stop:20].astype("f4")
    return TifxyzMesh(x, y, np.full_like(x, z), np.ones_like(x, bool))


class Ridge:
    shape = (256, 256, 256)
    voxel_size_um = 2.4
    chunks_fetched = 0

    def sample_trilinear(self, x, y, z):
        return (160*np.exp(-.5*((z-109)/5)**2)).astype("f4")


def test_half_cell_neighbor_transverse_crossing():
    source = plane()
    neighbor = plane(20, 210, 106)
    cfg = SnapConfig(profile=SheetProfileConfig(search_radius_vx=16, sheet_thickness_um=60))
    assert (snap_surface_global(source, Ridge(), cfg).mesh.z > 106).all()
    result = snap_surface_global(source, Ridge(), cfg, neighbor_meshes=[neighbor])
    assert result.stats["vetoed_moves"] == 64
    assert np.array_equal(result.mesh.xyz, source.xyz)
    tiled = snap_surface_tiled(source, Ridge(), cfg, tile_config=TileConfig(5, 2, False),
                               neighbor_meshes=[neighbor])
    assert np.array_equal(tiled.mesh.xyz, source.xyz)
    assert tiled.stats["vetoed_moves"] == 64  # overlapping tiles counted once
    assert tiled.stats["post_blend_vetoes"] == 0
    for check in (result, tiled):
        assert check.vetoed_mask.all()
        assert not check.discrete_offsets_vx.any() and not check.offsets_vx.any()


def test_exact_anchors_and_tile_spacing():
    source = plane()
    fixed = np.eye(8, dtype=bool)
    result = snap_surface_global(source, Ridge(), fixed_mask=fixed)
    np.testing.assert_array_equal(result.mesh.xyz[fixed], source.xyz[fixed])
    assert _tile_ranges(47, 28, 10) == [(0, 28), (9, 37), (19, 47)]
    with pytest.raises(ValueError):
        TileConfig(8, 8)


def test_stripe_width_support_and_notches():
    valid = np.ones((12, 26), bool)
    valid[1:10, 2:10] = False
    valid[0, 11:19] = False
    valid[:, 20:] = False
    target, starts = recurring_stripes(valid, 8)
    assert starts == [2] and target.sum() == 72 and not target[0].any()


def test_irregular_area_origin_mask_roundtrip(tmp_path):
    m = plane().crop(0, 2, 0, 2)
    m.x[:] = [[0, 1], [0, 1]]
    m.y[:] = [[0, 0], [1, 1]]
    m.z[:] = [[1, 1], [1, 2]]
    assert m.compute_area_vx2() == pytest.approx(np.sqrt(2))
    src = write_tifxyz(m, tmp_path/"src")
    page = np.full((4, 6), 255, "u1")
    page[2, 2] = 0
    render = np.arange(35, dtype="u1").reshape(5, 7)
    with tifffile.TiffWriter(src/"mask.tif") as writer:
        for arr in (page, render):
            writer.write(arr, photometric="minisblack")
    loaded = read_tifxyz(src)
    assert loaded.compute_area_vx2() == pytest.approx(np.sqrt(.5))
    assert loaded.valid.sum() == 3
    result = inpaint_holes_tiled(loaded, None, fill_mask=~loaded.valid)
    assert not result.repaired_mask.any()
    result.mesh.x[~loaded.valid] = -1
    out = write_tifxyz(result.mesh, tmp_path/"out")
    with tifffile.TiffFile(out/"mask.tif") as tf:
        assert len(tf.pages) == 2
        np.testing.assert_array_equal(tf.pages[0].asarray(), page)
        np.testing.assert_array_equal(tf.pages[1].asarray(), render)
    np.testing.assert_array_equal(read_tifxyz(out, use_mask=False).xyz, m.xyz)
    with pytest.raises(FileExistsError):
        write_tifxyz(m, out)
    tifffile.imwrite(src/"mask.tif", np.zeros((3, 3), "u1"))
    with pytest.raises(ValueError, match="mask"):
        read_tifxyz(src)
    m.z[0, 0] = 0
    assert read_tifxyz(write_tifxyz(m, tmp_path/"zero")).valid[0, 0]


@pytest.mark.parametrize("scale", [None, [0., 1.], [1., float("inf")], [True, 1.], ["2", 1.]])
def test_scale_validation(tmp_path, scale):
    src = write_tifxyz(plane(), tmp_path/"mesh")
    (src/"meta.json").write_text(json.dumps({"scale": scale}), encoding="utf-8")
    with pytest.raises(ValueError, match="scale"):
        read_tifxyz(src)


def store(root, values):
    arr = root/"0"
    arr.mkdir(parents=True)
    meta = dict(zarr_format=2, shape=values.shape, chunks=[2]*3, order="C", dtype="|u1",
                filters=None, compressor=None, fill_value=0)
    (arr/".zarray").write_text(json.dumps(meta), encoding="utf-8")
    for k in np.ndindex(*(n//2 for n in values.shape)):
        cut = tuple(slice(i*2, i*2+2) for i in k)
        (arr/".".join(map(str, k))).write_bytes(values[cut].tobytes())
    return root


def test_source_isolation_truncation_and_403(tmp_path, monkeypatch):
    cache = tmp_path/"cache"
    for i in [11, 99]:
        root = store(tmp_path/str(i), np.full((2, 2, 2), i, "u1"))
        v = OmeZarrVolume(root, disk_cache_dir=cache)
        assert v.get_chunk(0, 0, 0).mean() == i
    path = next(v.disk_cache_dir.glob("*.raw"))
    path.write_bytes(b"corrupt")
    assert OmeZarrVolume(root, disk_cache_dir=cache).get_chunk(0, 0, 0).mean() == 99
    with pytest.raises(ValueError, match="length"):
        v._decode_chunk(b"x")
    v.is_remote = True

    def forbidden(*args, **kwargs):
        raise HTTPError("https://example.invalid", 403, "denied", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    v.source = "https://example.invalid"
    with pytest.raises(HTTPError):
        v._load_chunk_uncached((0, 1, 0))
    assert len(list(v.disk_cache_dir.glob("*"))) == 1


def test_trilinear_hard_lru_cap_and_volume_boundary(tmp_path):
    values = np.arange(216, dtype="u1").reshape(6, 6, 6)
    v = OmeZarrVolume(store(tmp_path, values), max_cache_chunks=2,
                      disk_cache_dir=tmp_path/"cache", max_disk_cache_bytes=40)
    xyz = np.random.default_rng(9).uniform(0, 5, (3, 400))
    xyz[:, 0] = 5
    np.testing.assert_allclose(v.sample_trilinear(*xyz),
                               map_coordinates(values.astype(float), xyz[::-1], order=1), atol=3e-5)
    assert len(v._cache) == v.max_cache_chunks == 2 and v.source_reads == 27
    assert sum(p.stat().st_size for p in v.disk_cache_dir.glob("*")) <= 40
    np.testing.assert_array_equal(v.read_box(0, 6, 0, 6, 0, 6), values)


@pytest.mark.parametrize("encoding,key", [("default", "c.0.0.0"), ("v2", "0.0.0")])
def test_big_endian_v3_and_rejected_codecs(tmp_path, encoding, key):
    root = tmp_path/"0"
    root.mkdir()
    meta = dict(zarr_format=3, shape=[2]*3, data_type="uint16", fill_value=0,
                chunk_grid=dict(name="regular", configuration=dict(chunk_shape=[2]*3)),
                chunk_key_encoding=dict(name=encoding, configuration=dict(separator=".")),
                codecs=[dict(name="bytes", configuration=dict(endian="big"))])
    (root/"zarr.json").write_text(json.dumps(meta), encoding="utf-8")
    (root/key).write_bytes(np.full(8, 513, ">u2").tobytes())
    assert OmeZarrVolume(tmp_path).get_chunk(0, 0, 0).mean() == 513
    meta["codecs"].insert(0, dict(name="transpose"))
    (root/"zarr.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        OmeZarrVolume(tmp_path)


def test_reject_implicit_pyramid_reprojection():
    with pytest.raises(SystemExit) as err:
        main(["snap", "--mesh", "unused", "--out", "unused2", "--volume", "unused", "--level", "1"])
    assert err.value.code == 2


def test_dist_straight_limits_and_derivatives():
    edges, triples = _grid_terms((1, 3))
    points = np.array([[1., 1, 1], [1., 1, 1], [2., 1, 1]])
    res, _ = _losses(points, edges, triples, 20.)
    np.testing.assert_array_equal(res, [-1., 19., 0.])
    points[1] += [.01, .7, -.1]
    _, (a, b, c, d, e) = _losses(points, edges, triples, 1.)
    direction = np.random.default_rng(4).normal(size=points.shape)
    analytic = np.r_[(direction[:-1]*a + direction[1:]*b).sum(1), (np.vstack([c, d, e])*direction).sum()]
    delta = 1e-6 * direction
    fd = (_losses(points+delta, edges, triples, 1.)[0] - _losses(points-delta, edges, triples, 1.)[0])/2e-6
    np.testing.assert_allclose(analytic, fd, atol=1e-8)


def test_masked_spacing_and_reference_independence():
    mesh = plane()
    mask = np.zeros(mesh.shape, bool)
    mask[3:5, 3:5] = True
    mesh.x[:, 0] = 5000
    a = geometric_dist_straight_inpaint(mesh, mask)
    mesh.z[mask] = 30000
    b = geometric_dist_straight_inpaint(mesh, mask)
    assert a.stats["components"][0]["unit_vx"] == 20.
    np.testing.assert_array_equal(a.mesh.xyz, b.mesh.xyz)


def test_banded_message_matches_dense_energy():
    cost = np.random.default_rng(5).normal(size=(16, 31)).astype("f4")
    delta = np.abs(np.subtract.outer(np.arange(31), np.arange(31)))
    penalty = np.where(delta <= 5, .125*delta**2, .125*36 + 1.5)
    expected = (cost[:, :, None]+penalty).min(1)
    np.testing.assert_allclose(_min_conv_quad_1d_batch(cost, .125, 5, 1.5), expected, atol=1e-6)


def test_lzw_float32_input_and_multipage_rejection(tmp_path):
    from PIL import Image
    src = plane()
    mesh_dir = write_tifxyz(src, tmp_path/"mesh")
    for axis in "xyz":
        Image.fromarray(getattr(src, axis)).save(mesh_dir/f"{axis}.tif", compression="tiff_lzw")
    np.testing.assert_array_equal(read_tifxyz(mesh_dir).xyz, src.xyz)
    with tifffile.TiffWriter(mesh_dir/"z.tif") as writer:
        writer.write(src.z)
        writer.write(src.z)
    with pytest.raises(ValueError, match="single grayscale"):
        read_tifxyz(mesh_dir)


def test_empty_output_commit_and_bad_metadata(tmp_path):
    src = plane()
    src.valid[:] = False
    dest = tmp_path/"empty"
    dest.mkdir()
    write_tifxyz(src, dest, write_mask=True)
    empty = read_tifxyz(dest)
    assert empty.meta["area"] == 0 and empty.meta["bbox"] == [[0., 0., 0.]]*2
    (dest/"meta.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="metadata object"):
        read_tifxyz(dest)


def test_failed_write_does_not_publish_partial_mesh(tmp_path, monkeypatch):
    original = tifffile.imwrite

    def fail_second(path, *args, **kwargs):
        if path.name == "y.tif":
            raise OSError("out of space")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(tifffile, "imwrite", fail_second)
    with pytest.raises(OSError):
        write_tifxyz(plane(), tmp_path/"new")
    assert not (tmp_path/"new").exists()


def test_lzw_multipage_mask_preserves_hidden_points(tmp_path):
    from PIL import Image
    mesh = plane()
    folder = write_tifxyz(mesh, tmp_path/"input")
    mask = np.full(tuple(2*n for n in mesh.shape), 255, dtype="u1")
    mask[5, 7] = 0
    other = np.zeros_like(mask)
    Image.fromarray(mask).save(folder/"mask.tif", compression="tiff_lzw",
                               save_all=True, append_images=[Image.fromarray(other)])
    loaded = read_tifxyz(folder)
    assert loaded.valid.sum() == mesh.valid.size - 1
    assert not loaded.valid[2, 3]
    out = write_tifxyz(loaded, tmp_path/"output")
    reread = read_tifxyz(out)
    np.testing.assert_array_equal(reread.mask_pages, (mask, other))
    np.testing.assert_array_equal(read_tifxyz(out, use_mask=False).xyz, mesh.xyz)


def test_windows_empty_directory_retry(tmp_path, monkeypatch):
    import os

    dest = tmp_path / "café"
    dest.mkdir()

    def windows_replace(src, dst):
        assert dst == dest and dest.is_dir()
        error = PermissionError("Existing directory")
        error.winerror = 5
        raise error

    monkeypatch.setattr(os, "replace", windows_replace)
    src = plane()
    write_tifxyz(src, dest)
    np.testing.assert_array_equal(read_tifxyz(dest).xyz, src.xyz)


def test_windows_retry_preserves_concurrent_file(tmp_path, monkeypatch):
    import os

    dest = tmp_path / "new"
    dest.mkdir()

    def busy_replace(src, dst):
        (dst / "keep").write_bytes(b"untouched")
        error = PermissionError("Existing directory")
        error.winerror = 5
        raise error

    monkeypatch.setattr(os, "replace", busy_replace)
    with pytest.raises(PermissionError):
        write_tifxyz(plane(), dest)
    assert (dest / "keep").read_bytes() == b"untouched"
    assert len(list(dest.iterdir())) == 1


def test_veto_after_blending_clears_both_offsets(monkeypatch):
    import sheetsnap.tiled as tiled

    source = plane()

    def block_one(original, proposed, neighbors):
        blocked = np.zeros_like(original.valid)
        blocked[3, 3] = True
        assert proposed.z[3, 3] > original.z[3, 3]
        proposed.z[blocked] = original.z[blocked]
        return blocked

    monkeypatch.setattr(tiled, "veto_crossings", block_one)
    result = snap_surface_tiled(source, Ridge(), tile_config=TileConfig(5, 2, False))
    assert result.stats["vetoed_moves"] == result.stats["post_blend_vetoes"] == 1
    assert result.offsets_vx[3, 3] == result.discrete_offsets_vx[3, 3] == 0
    assert result.vetoed_mask[3, 3]


@pytest.mark.parametrize("tile_size", [5, 16])
@pytest.mark.parametrize("snap_whole", [False, True])
def test_inpaint_counts_unique_vetoes_across_tiles(monkeypatch, tile_size, snap_whole):
    from sheetsnap import solver
    src = plane()
    src.valid[:, 3:5] = False

    def reject_all(original, proposed, neighbors):
        hit = original.valid & (original.z != proposed.z)
        for key in "xyz":
            getattr(proposed, key)[hit] = getattr(original, key)[hit]
        return hit

    monkeypatch.setattr(solver, "veto_crossings", reject_all)
    result = inpaint_holes_tiled(src, Ridge(), tile_config=TileConfig(tile_size, 2, False),
                                 fill_mask=~src.valid, snap_whole_mesh=snap_whole)
    assert result.stats["vetoed_moves"] == (64 if snap_whole else 16)
    np.testing.assert_array_equal(result.mesh.xyz, result.bridge_mesh.xyz)
