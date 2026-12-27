"""Native VC3D / vesuvius tifxyz mesh I/O with triangulated area and S3 download support."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
import os
import tempfile
from typing import Any, Dict, Optional, Tuple
import urllib.error
import urllib.request
import uuid

import numpy as np
import tifffile


INVALID_SENTINEL = -1.0


@dataclass
class TifxyzMesh:
    """Grid-topology surface mesh matching VC3D QuadSurface / vesuvius tifxyz semantics.

    Attributes:
        x, y, z: float32 arrays of shape (H, W) storing 3D volume voxel coordinates.
            Invalid cells are encoded as -1.0 (or < 0 / non-finite when read).
        valid: bool array of shape (H, W) marking valid surface cells.
        scale: (scale_x, scale_y) UV grid scale from meta.json (cells per voxel, 1 / step_vx).
        meta: Raw metadata dictionary preserved and updated on write.
        name: Human-readable mesh identifier.
    """

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    valid: np.ndarray
    scale: Tuple[float, float] = (0.05, 0.05)
    meta: Dict[str, Any] = field(default_factory=dict)
    name: str = "surface"

    # Immutable original pages and hidden geometry survive solver copies.
    mask_pages: tuple[np.ndarray, ...] = field(default_factory=tuple, repr=False)
    hidden: Optional[tuple[np.ndarray, np.ndarray]] = field(default=None, repr=False)

    @property
    def protected(self) -> np.ndarray:
        if self.hidden is None:
            return np.zeros_like(self.valid)
        return self.hidden[0]

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.x.shape[0]), int(self.x.shape[1]))

    @property
    def xyz(self) -> np.ndarray:
        """Return stacked (H, W, 3) float32 coordinate array [x, y, z]."""
        return np.stack([self.x, self.y, self.z], axis=-1)

    def copy(self) -> "TifxyzMesh":
        return TifxyzMesh(
            x=self.x.copy(),
            y=self.y.copy(),
            z=self.z.copy(),
            valid=self.valid.copy(),
            scale=tuple(self.scale),
            meta=json.loads(json.dumps(self.meta)),
            name=self.name, mask_pages=self.mask_pages, hidden=self.hidden,
        )

    def crop(self, r0: int, r1: int, c0: int, c1: int) -> "TifxyzMesh":
        """Extract a UV sub-grid [r0:r1, c0:c1] as a standalone TifxyzMesh."""
        h, w = self.shape
        if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
            raise ValueError("Crop outside mesh")
        sub = TifxyzMesh(
            x=self.x[r0:r1, c0:c1].copy(),
            y=self.y[r0:r1, c0:c1].copy(),
            z=self.z[r0:r1, c0:c1].copy(),
            valid=self.valid[r0:r1, c0:c1].copy(),
            scale=self.scale,
            meta=json.loads(json.dumps(self.meta)),
            name=f"{self.name}_r{r0}_{r1}_c{c0}_{c1}",
        )
        if self.mask_pages:
            page = self.mask_pages[0]
            fy, fx = page.shape[0] // h, page.shape[1] // w
            # Render pages need not share UV geometry. Keep them only on full grids.
            sub.mask_pages = (page[r0*fy:r1*fy, c0*fx:c1*fx],)
            mask, values = self.hidden
            part = mask[r0:r1, c0:c1]
            first = mask[:r0].sum()
            count = mask[r0:r1].sum()
            cols = np.nonzero(mask[r0:r1])[1]
            sub.hidden = (part, values[first:first+count][(cols >= c0) & (cols < c1)])
        sub.update_metadata()
        return sub

    def upsample(self, factor: int) -> "TifxyzMesh":
        """Bilinearly densify UV grid by integer `factor`, scaling meta.json `scale` proportionally for VC3D."""
        if factor <= 1:
            return self.copy()
        if self.mask_pages:
            raise ValueError("Upsampling masked meshes requires explicit mask resampling")
        from scipy.ndimage import map_coordinates

        h, w = self.shape
        out_h = (h - 1) * factor + 1
        out_w = (w - 1) * factor + 1
        rr = np.linspace(0.0, h - 1, out_h, dtype=np.float64)
        cc = np.linspace(0.0, w - 1, out_w, dtype=np.float64)
        grid_r, grid_c = np.meshgrid(rr, cc, indexing="ij")

        r0 = np.floor(grid_r).astype(np.int64)
        c0 = np.floor(grid_c).astype(np.int64)
        r1 = np.ceil(grid_r).astype(np.int64)
        c1 = np.ceil(grid_c).astype(np.int64)
        v_up = self.valid[r0, c0] & self.valid[r0, c1] & self.valid[r1, c0] & self.valid[r1, c1]

        coords = np.stack([grid_r, grid_c], axis=0)
        ux = map_coordinates(np.where(self.valid, self.x, 0.0).astype(np.float64), coords, order=1, mode="nearest")
        uy = map_coordinates(np.where(self.valid, self.y, 0.0).astype(np.float64), coords, order=1, mode="nearest")
        uz = map_coordinates(np.where(self.valid, self.z, 0.0).astype(np.float64), coords, order=1, mode="nearest")

        out = TifxyzMesh(
            x=np.where(v_up, ux, INVALID_SENTINEL).astype(np.float32),
            y=np.where(v_up, uy, INVALID_SENTINEL).astype(np.float32),
            z=np.where(v_up, uz, INVALID_SENTINEL).astype(np.float32),
            valid=v_up,
            scale=(self.scale[0] * factor, self.scale[1] * factor),
            meta=json.loads(json.dumps(self.meta)),
            name=f"{self.name}_x{factor}",
        )
        out.update_metadata()
        return out

    def compute_bbox(self) -> list[list[float]]:
        """Recompute exact [[xmin, ymin, zmin], [xmax, ymax, zmax]] over valid cells."""
        if not np.any(self.valid):
            return [[0.0] * 3, [0.0] * 3]
        axes = (self.x, self.y, self.z)
        return [[float(op(a, where=self.valid, initial=init)) for a in axes]
                for op, init in ((np.min, np.inf), (np.max, -np.inf))]

    def compute_area_vx2(self) -> float:
        """vc_object_store Geometry.hpp diagonal. Count each valid triangle independently."""
        area = 0.0
        h, w = self.shape
        step = max(1, 262144 // w)
        for start in range(0, h - 1, step):
            rows = slice(start, start + step + 1)
            v = self.valid[rows] & (self.z[rows] > 0)
            diagonal = v[:-1, :-1] & v[1:, 1:]
            pts = np.stack([axis[rows] for axis in (self.x, self.y, self.z)], axis=-1).astype(float)
            for middle, valid in ((pts[:-1, 1:], v[:-1, 1:]), (pts[1:, :-1], v[1:, :-1])):
                m = diagonal & valid
                a = pts[:-1, :-1][m]
                cross = np.cross(middle[m] - a, pts[1:, 1:][m] - a)
                area += 0.5 * np.linalg.norm(cross, axis=1).sum()
        return float(area)

    def median_grid_spacing(self) -> float:
        """Median 4-neighbor Euclidean spacing in voxels across valid edges."""
        pts = self.xyz.astype(np.float64)
        dists = []
        h_ok = self.valid[:, :-1] & self.valid[:, 1:]
        if np.any(h_ok):
            dists.append(np.linalg.norm(pts[:, 1:][h_ok] - pts[:, :-1][h_ok], axis=-1))
        v_ok = self.valid[:-1, :] & self.valid[1:, :]
        if np.any(v_ok):
            dists.append(np.linalg.norm(pts[1:, :][v_ok] - pts[:-1, :][v_ok], axis=-1))
        if not dists:
            return 1.0 / max(self.scale[0], 1e-6)
        all_d = np.concatenate(dists)
        all_d = all_d[np.isfinite(all_d) & (all_d > 0)]
        return float(np.median(all_d)) if all_d.size > 0 else 1.0

    def update_metadata(self) -> Dict[str, Any]:
        """Synchronize meta.json fields (bbox, area_vx2, format, scale, type, uuid)."""
        meta = dict(self.meta)
        meta["format"] = "tifxyz"
        meta.setdefault("type", "seg")
        meta.setdefault("uuid", str(uuid.uuid4()))
        _scale(self.scale)
        meta["scale"] = [float(self.scale[0]), float(self.scale[1])]
        meta["bbox"] = self.compute_bbox()
        area = self.compute_area_vx2()
        meta["area_vx2"] = area
        meta["area"] = area
        self.meta = meta
        return meta


def _scale(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(isinstance(x, bool) or not isinstance(x, (float, int, np.number))
                   or not np.isfinite(x) or x <= 0 for x in value)):
        raise ValueError("Expected two finite positive scale values")
    return tuple(map(float, value))


def _valid_coordinates(x, y, z):
    # vc_reader accepts the origin. Some QuadSurface paths also require z > 0.
    return np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x >= 0) & (y >= 0) & (z >= 0)


def _read_page(path, page, index):
    """Read pixels without requiring imagecodecs for Villa's LZW masks and XYZ planes."""
    if page.compression != tifffile.COMPRESSION.LZW:
        return page.asarray()
    from PIL import Image
    # Pillow uses libtiff for LZW. Refuse implicit photometric conversions.
    with Image.open(path) as img:
        img.seek(index)
        if page.photometric not in (tifffile.PHOTOMETRIC.MINISBLACK, tifffile.PHOTOMETRIC.RGB):
            raise ValueError(f"Unsupported LZW photometric interpretation in {path}")
        pixels = np.array(img)
    if pixels.shape != page.shape or pixels.dtype != page.dtype:
        raise ValueError(f"LZW decoder changed pixel shape or data type in {path}")
    return pixels


def _read_plane(path):
    """Decode a single scalar plane, including the LZW public normalized intermediates."""
    with tifffile.TiffFile(path) as tif:
        if len(tif.pages) != 1 or len(tif.pages[0].shape) != 2:
            raise ValueError(f"Expected a single grayscale coordinate plane in {path}")
        return _read_page(path, tif.pages[0], 0).astype(np.float32, copy=False)


def read_tifxyz(path: Path | str, use_mask: bool = True) -> TifxyzMesh:
    """Read a VC3D / vesuvius tifxyz directory into a TifxyzMesh."""
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"tifxyz directory not found: {root}")

    x = _read_plane(root / "x.tif")
    y = _read_plane(root / "y.tif")
    z = _read_plane(root / "z.tif")
    if not (x.shape == y.shape == z.shape and x.ndim == 2):
        raise ValueError(f"Coordinate TIFF shape mismatch in {root}: {x.shape}, {y.shape}, {z.shape}")

    meta_path = root / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("Expected a JSON metadata object")
    scale = _scale(meta.get("scale"))
    valid = _valid_coordinates(x, y, z)
    mesh = TifxyzMesh(x=x, y=y, z=z, valid=valid, scale=scale, meta=meta, name=root.name)
    mask_path = root / "mask.tif"
    if use_mask and mask_path.exists():
        with tifffile.TiffFile(mask_path) as tf:
            mesh.mask_pages = tuple(_read_page(mask_path, page, i) for i, page in enumerate(tf.pages))
        mask = mesh.mask_pages[0]
        h, w = mesh.shape
        if mask.ndim != 2 or mask.shape[0] % h or mask.shape[1] % w or mask.dtype != np.uint8:
            raise ValueError("Expected uint8 mask page 0 at integer multiples of mesh dimensions")
        blocks = mask.reshape(h, mask.shape[0] // h, w, mask.shape[1] // w)
        hidden = np.any(blocks == 0, axis=(1, 3))
        mesh.hidden = (hidden, np.column_stack([a[hidden] for a in (x, y, z)]))
        mesh.valid = valid & ~hidden
    return mesh


def write_tifxyz(mesh: TifxyzMesh, output_dir: Path | str, write_mask: bool = False) -> Path:
    """Write a TifxyzMesh in VC3D-compatible float32 tifxyz format with updated meta.json."""
    out = Path(output_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory to preserve existing files in {out}")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".sheetsnap-") as tmp:
        _write_surface(mesh, Path(tmp), write_mask)
        try:
            os.replace(tmp, out)
        except OSError as error:
            # Windows cannot replace an existing directory, even if empty.
            # Only retry for an empty directory. rmdir refuses concurrent files.
            if getattr(error, "winerror", None) not in (5, 183):
                raise
            if out.is_symlink() or not out.is_dir() or any(out.iterdir()):
                raise
            out.rmdir()
            try:
                os.rename(tmp, out)
            except OSError:
                out.mkdir(exist_ok=True)
                raise
    return out


def _write_surface(mesh: TifxyzMesh, out: Path, write_mask: bool):

    import copy

    obj = copy.copy(mesh)
    obj.valid = mesh.valid & _valid_coordinates(mesh.x, mesh.y, mesh.z)
    if mesh.hidden is not None and np.any(mesh.protected & obj.valid):
        raise ValueError("Refusing to overwrite vertices excluded by mask.tif")
    meta = obj.update_metadata()
    meta["uuid"] = str(uuid.uuid4())
    metadata = json.dumps(meta, indent=2, allow_nan=False) + "\n"
    for i, (key, arr) in enumerate(zip("xyz", (mesh.x, mesh.y, mesh.z))):
        values = np.where(obj.valid, arr, INVALID_SENTINEL).astype(np.float32)
        if mesh.hidden is not None:
            mask, hidden_xyz = mesh.hidden
            values[mask] = hidden_xyz[:, i]
        tifffile.imwrite(out / f"{key}.tif", values, compression="zlib")
    if mesh.mask_pages:
        with tifffile.TiffWriter(out / "mask.tif") as writer:
            for page in mesh.mask_pages:
                writer.write(page, compression="zlib", photometric="minisblack" if page.ndim == 2 else None)
    elif write_mask:
        tifffile.imwrite(out / "mask.tif", obj.valid.astype(np.uint8) * 255, compression="zlib")
    (out / "meta.json").write_text(metadata, encoding="utf-8")
    mesh.meta = meta


def export_obj(mesh: TifxyzMesh, obj_path: Path | str) -> Path:
    """Export a TifxyzMesh to Wavefront .obj with UV coordinates for MeshLab/Blender/VC3D inspection."""
    out = Path(obj_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = mesh.shape

    vid = np.cumsum(mesh.valid, dtype=np.int64).reshape(h, w)
    with out.open("w", encoding="utf-8") as f:
        f.write(f"# Exported by SheetSnap ({mesh.name})\n")
        for r in range(h):
            for c in np.flatnonzero(mesh.valid[r]):
                f.write(f"v {mesh.x[r,c]:.4f} {mesh.y[r,c]:.4f} {mesh.z[r,c]:.4f}\n")
        for r in range(h):
            for c in np.flatnonzero(mesh.valid[r]):
                f.write(f"vt {c/max(w-1,1):.6f} {1-r/max(h-1,1):.6f}\n")
        for r in range(h-1):
            for c in np.flatnonzero(mesh.valid[r,:-1] & mesh.valid[r+1,1:]):
                a, b, d, e = vid[r,c], vid[r,c+1], vid[r+1,c+1], vid[r+1,c]
                if mesh.valid[r,c+1]:
                    f.write(f"f {a}/{a} {b}/{b} {d}/{d}\n")
                if mesh.valid[r+1,c]:
                    f.write(f"f {a}/{a} {d}/{d} {e}/{e}\n")
    return out


def export_vc3d_points_json(
    points_xyz: np.ndarray,
    output_path: Path | str,
    collection_name: str = "sheetsnap_markers",
    color_rgb: Tuple[float, float, float] = (1.0, 0.3, 0.2),
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export 3D (x, y, z) voxel markers as a VC3D-compatible point-collection JSON file.

    Allows the Vesuvius Annotation Team to inspect detected sheet-switches, winding collisions,
    or repaired hole centers directly inside Volume Cartographer 3D (VC3D).
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    creation_ms = int(time.time() * 1000)

    raw_tags = metadata if metadata is not None else {"source": "vesuvius-sheetsnap"}
    tags_dict: Dict[str, str] = {str(k): str(v) for k, v in raw_tags.items()}

    # Matches volume-cartographer PointCollections::loadFromJSON schema (version "1", RFC-4122 uuid, 1-based IDs)
    header = {
        "id": 1, "uuid": str(uuid.uuid4()), "name": collection_name,
        "color": list(map(float, color_rgb)),
        "metadata": {"winding_is_absolute": False}, "tags": tags_dict,
    }
    with out.open("w", encoding="utf-8") as stream:
        stream.write('{"vc_pointcollections_json_version":"1","collections":{"1":')
        stream.write(json.dumps(header, allow_nan=False)[:-1] + ',"points":{')
        pt_id = 0
        for point in pts:
            if not np.isfinite(point).all():
                continue
            if pt_id:
                stream.write(",")
            pt_id += 1
            stream.write(f'\n"{pt_id}": ')
            json.dump(dict(id=pt_id, p=point.tolist(), creation_time=creation_ms, wind_a=None), stream)
        stream.write("}}}}\n")
    return out


def _download_with_retry(url: str, timeout: int = 60, retries: int = 3, allow_missing: bool = False) -> Optional[bytes]:
    last_err: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-sheetsnap/0.5.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if allow_missing and exc.code == 404:
                return None
            if exc.code >= 500 or exc.code == 429:
                last_err = exc
            else:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
        if attempt + 1 < retries:
            time.sleep(0.5 * (2 ** attempt))
    if last_err is not None:
        raise last_err
    return None


def fetch_s3_tifxyz(
    s3_prefix: str,
    dest_dir: Path | str,
    bucket_url: str = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com",
    force: bool = False,
) -> TifxyzMesh:
    """Download a public tifxyz directory from Vesuvius Challenge Open Data S3 (cached locally)."""
    prefix = s3_prefix.strip("/")
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    origin = f"{bucket_url.rstrip('/')}/{prefix}"
    stamp = dest / ".source"
    if stamp.exists() and stamp.read_text(encoding='utf-8') != origin:
        raise ValueError("Mesh cache belongs to a different source. Use a separate directory.")
    if not stamp.exists() and any(dest.iterdir()):
        raise FileExistsError("Cannot verify existing mesh cache. Choose an empty directory.")
    stamp.write_text(origin, encoding="utf-8")

    def publish(file, data):
        with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, file)

    for fname in ("meta.json", "x.tif", "y.tif", "z.tif"):
        local_file = dest / fname
        if force or not local_file.exists():
            url = f"{bucket_url.rstrip('/')}/{prefix}/{fname}"
            data = _download_with_retry(url, timeout=60, retries=3, allow_missing=False)
            if data is None:
                raise FileNotFoundError(f"Failed to download {url}")
            publish(local_file, data)

    # Optional mask.tif (ignore 404 cleanly, retry transient timeouts)
    mask_file = dest / "mask.tif"
    if force or not mask_file.exists():
        url = f"{bucket_url.rstrip('/')}/{prefix}/mask.tif"
        mask_data = _download_with_retry(url, timeout=30, retries=3, allow_missing=True)
        if mask_data is not None:
            publish(mask_file, mask_data)
        elif force and mask_file.exists():
            mask_file.unlink()

    return read_tifxyz(dest)
