"""Native VC3D / vesuvius tifxyz mesh I/O with exact metadata recomputation and S3 download support."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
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
            Invalid cells are encoded as -1.0 (or <= 0 / non-finite when read).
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
            name=self.name,
        )

    def crop(self, r0: int, r1: int, c0: int, c1: int) -> "TifxyzMesh":
        """Extract a UV sub-grid [r0:r1, c0:c1] as a standalone TifxyzMesh."""
        sub = TifxyzMesh(
            x=self.x[r0:r1, c0:c1].copy(),
            y=self.y[r0:r1, c0:c1].copy(),
            z=self.z[r0:r1, c0:c1].copy(),
            valid=self.valid[r0:r1, c0:c1].copy(),
            scale=self.scale,
            meta=json.loads(json.dumps(self.meta)),
            name=f"{self.name}_r{r0}_{r1}_c{c0}_{c1}",
        )
        sub.update_metadata()
        return sub

    def upsample(self, factor: int) -> "TifxyzMesh":
        """Bilinearly densify UV grid by integer `factor`, scaling meta.json `scale` proportionally for VC3D."""
        if factor <= 1:
            return self.copy()
        from scipy.ndimage import map_coordinates

        h, w = self.shape
        out_h = (h - 1) * factor + 1
        out_w = (w - 1) * factor + 1
        rr = np.linspace(0.0, h - 1, out_h, dtype=np.float64)
        cc = np.linspace(0.0, w - 1, out_w, dtype=np.float64)
        grid_r, grid_c = np.meshgrid(rr, cc, indexing="ij")

        r0 = np.floor(grid_r).astype(np.int64)
        c0 = np.floor(grid_c).astype(np.int64)
        r1 = np.minimum(r0 + 1, h - 1)
        c1 = np.minimum(c0 + 1, w - 1)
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
            return [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
        vx = self.x[self.valid]
        vy = self.y[self.valid]
        vz = self.z[self.valid]
        return [
            [float(np.min(vx)), float(np.min(vy)), float(np.min(vz))],
            [float(np.max(vx)), float(np.max(vy)), float(np.max(vz))],
        ]

    def compute_area_vx2(self) -> float:
        """Compute exact triangulated surface area in voxel^2 across valid quads."""
        v00 = self.valid[:-1, :-1]
        v01 = self.valid[:-1, 1:]
        v10 = self.valid[1:, :-1]
        v11 = self.valid[1:, 1:]
        quad_ok = v00 & v01 & v10 & v11
        if not np.any(quad_ok):
            return 0.0

        pts = self.xyz.astype(np.float64)
        p00 = pts[:-1, :-1][quad_ok]
        p01 = pts[:-1, 1:][quad_ok]
        p10 = pts[1:, :-1][quad_ok]
        p11 = pts[1:, 1:][quad_ok]

        tri1 = 0.5 * np.linalg.norm(np.cross(p01 - p00, p10 - p00), axis=-1)
        tri2 = 0.5 * np.linalg.norm(np.cross(p10 - p11, p01 - p11), axis=-1)
        return float(np.sum(tri1 + tri2))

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
        meta.setdefault("uuid", self.name)
        meta["scale"] = [float(self.scale[0]), float(self.scale[1])]
        meta["bbox"] = self.compute_bbox()
        area = self.compute_area_vx2()
        meta["area_vx2"] = area
        if "area" in meta:
            meta["area"] = area
        self.meta = meta
        return meta


def read_tifxyz(path: Path | str, use_mask: bool = True) -> TifxyzMesh:
    """Read a VC3D / vesuvius tifxyz directory into a TifxyzMesh."""
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"tifxyz directory not found: {root}")

    x = tifffile.imread(root / "x.tif").astype(np.float32)
    y = tifffile.imread(root / "y.tif").astype(np.float32)
    z = tifffile.imread(root / "z.tif").astype(np.float32)
    if not (x.shape == y.shape == z.shape and x.ndim == 2):
        raise ValueError(f"Coordinate TIFF shape mismatch in {root}: {x.shape}, {y.shape}, {z.shape}")

    meta_path = root / "meta.json"
    meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    raw_scale = meta.get("scale", [0.05, 0.05])
    scale = (float(raw_scale[0]), float(raw_scale[1]))

    # Exact vc_reader / VC3D QuadSurface validity semantics: finite, non-negative, not -1 sentinel, not all-zero
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (x >= 0.0)
        & (y >= 0.0)
        & (z >= 0.0)
        & (x != INVALID_SENTINEL)
        & (y != INVALID_SENTINEL)
        & (z != INVALID_SENTINEL)
        & ((x > 0.0) | (y > 0.0) | (z > 0.0))
    )

    mask_path = root / "mask.tif"
    if use_mask and mask_path.exists():
        # Support single-page and VC3D multi-page / integer-upsampled (e.g. 2x) mask.tif (page 0 = validity)
        with tifffile.TiffFile(mask_path) as tf:
            mask = tf.pages[0].asarray()
        if mask.ndim == 3:
            mask = mask[0]
        if (
            mask.ndim == 2
            and mask.shape[0] >= valid.shape[0]
            and mask.shape[1] >= valid.shape[1]
            and (mask.shape[0] % valid.shape[0] == 0)
            and (mask.shape[1] % valid.shape[1] == 0)
        ):
            fy = mask.shape[0] // valid.shape[0]
            fx = mask.shape[1] // valid.shape[1]
            if fy == 1 and fx == 1:
                valid = valid & (mask != 0)
            else:
                blocks = mask.reshape(valid.shape[0], fy, valid.shape[1], fx)
                valid = valid & np.all(blocks != 0, axis=(1, 3))

    return TifxyzMesh(x=x, y=y, z=z, valid=valid, scale=scale, meta=meta, name=root.name)


def write_tifxyz(mesh: TifxyzMesh, output_dir: Path | str, write_mask: bool = False) -> Path:
    """Write a TifxyzMesh in VC3D-compatible float32 tifxyz format with updated meta.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    x_out = np.where(mesh.valid, mesh.x, INVALID_SENTINEL).astype(np.float32)
    y_out = np.where(mesh.valid, mesh.y, INVALID_SENTINEL).astype(np.float32)
    z_out = np.where(mesh.valid, mesh.z, INVALID_SENTINEL).astype(np.float32)

    tifffile.imwrite(out / "x.tif", x_out, compression="zlib")
    tifffile.imwrite(out / "y.tif", y_out, compression="zlib")
    tifffile.imwrite(out / "z.tif", z_out, compression="zlib")

    if write_mask:
        tifffile.imwrite(out / "mask.tif", (mesh.valid.astype(np.uint8) * 255), compression="zlib")

    meta = mesh.update_metadata()
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out


def export_obj(mesh: TifxyzMesh, obj_path: Path | str) -> Path:
    """Export a TifxyzMesh to Wavefront .obj with UV coordinates for MeshLab/Blender/VC3D inspection."""
    out = Path(obj_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = mesh.shape

    vid = np.full((h, w), -1, dtype=np.int64)
    valid_rc = np.argwhere(mesh.valid)
    vid[mesh.valid] = np.arange(1, len(valid_rc) + 1, dtype=np.int64)

    lines = [f"# Exported by SheetSnap ({mesh.name})\n"]
    for r, c in valid_rc:
        lines.append(f"v {mesh.x[r, c]:.4f} {mesh.y[r, c]:.4f} {mesh.z[r, c]:.4f}\n")
    for r, c in valid_rc:
        u = c / max(w - 1, 1)
        v = 1.0 - (r / max(h - 1, 1))
        lines.append(f"vt {u:.6f} {v:.6f}\n")

    quad_ok = mesh.valid[:-1, :-1] & mesh.valid[:-1, 1:] & mesh.valid[1:, :-1] & mesh.valid[1:, 1:]
    for r, c in np.argwhere(quad_ok):
        a = vid[r, c]
        b = vid[r, c + 1]
        d = vid[r + 1, c + 1]
        e = vid[r + 1, c]
        lines.append(f"f {a}/{a} {b}/{b} {e}/{e}\n")
        lines.append(f"f {b}/{b} {d}/{d} {e}/{e}\n")

    out.write_text("".join(lines), encoding="utf-8")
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

    points_dict: Dict[str, Any] = {}
    pt_id = 1
    for px, py, pz in pts:
        if not (np.isfinite(px) and np.isfinite(py) and np.isfinite(pz)):
            continue
        points_dict[str(pt_id)] = {
            "id": pt_id,
            "p": [float(px), float(py), float(pz)],
            "creation_time": creation_ms,
            "wind_a": None,
        }
        pt_id += 1

    raw_tags = metadata if metadata is not None else {"source": "vesuvius-sheetsnap"}
    tags_dict: Dict[str, str] = {str(k): str(v) for k, v in raw_tags.items()}

    # Matches volume-cartographer PointCollections::loadFromJSON schema (version "1", RFC-4122 uuid, 1-based IDs)
    payload: Dict[str, Any] = {
        "vc_pointcollections_json_version": "1",
        "collections": {
            "1": {
                "id": 1,
                "uuid": str(uuid.uuid4()),
                "name": collection_name,
                "color": [float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2])],
                "points": points_dict,
                "metadata": {"winding_is_absolute": False},
                "tags": tags_dict,
            }
        },
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def _download_with_retry(url: str, timeout: int = 60, retries: int = 3, allow_missing: bool = False) -> Optional[bytes]:
    last_err: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-sheetsnap/0.3.1"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if allow_missing and exc.code in (403, 404):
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

    for fname in ("meta.json", "x.tif", "y.tif", "z.tif"):
        local_file = dest / fname
        if force or not local_file.exists():
            url = f"{bucket_url.rstrip('/')}/{prefix}/{fname}"
            data = _download_with_retry(url, timeout=60, retries=3, allow_missing=False)
            if data is None:
                raise FileNotFoundError(f"Failed to download {url}")
            local_file.write_bytes(data)

    # Optional mask.tif (ignore 403/404 cleanly, retry transient timeouts)
    mask_file = dest / "mask.tif"
    if force or not mask_file.exists():
        url = f"{bucket_url.rstrip('/')}/{prefix}/mask.tif"
        mask_data = _download_with_retry(url, timeout=30, retries=3, allow_missing=True)
        if mask_data is not None:
            mask_file.write_bytes(mask_data)

    return read_tifxyz(dest)
