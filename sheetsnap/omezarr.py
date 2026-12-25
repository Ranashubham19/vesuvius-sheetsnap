"""Cloud-native OME-Zarr streaming volume reader (local + HTTPS S3) with LRU chunk cache and trilinear sampling."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import zlib

import numpy as np


class OmeZarrVolume:
    """Lightweight, low-RAM streaming reader for Vesuvius Challenge OME-Zarr v2/v3 CT volumes.

    Supports both local `.zarr` directories and remote HTTPS S3 URLs
    (e.g. `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/...zarr`).
    Streams only the chunks touched by queries, with an in-memory LRU cache and optional on-disk chunk cache.
    """

    def __init__(
        self,
        source: str | Path,
        level: int = 0,
        voxel_size_um: Optional[float] = None,
        max_cache_chunks: int = 128,
        disk_cache_dir: Optional[Path | str] = None,
        max_workers: int = 6,
    ) -> None:
        self.source = str(source).rstrip("/")
        self.is_remote = self.source.startswith("http://") or self.source.startswith("https://")
        self.level = int(level)
        self.max_cache_chunks = int(max_cache_chunks)
        self.max_workers = int(max_workers)
        self.disk_cache_dir = Path(disk_cache_dir) if disk_cache_dir is not None else None
        if self.disk_cache_dir is not None:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)

        self._cache: "OrderedDict[Tuple[int, int, int], np.ndarray]" = OrderedDict()
        self.chunks_fetched = 0
        self.cache_hits = 0

        self._load_metadata(voxel_size_um)

    def _read_bytes(self, rel_path: str, timeout: int = 30, retries: int = 3) -> Optional[bytes]:
        if self.is_remote:
            import time

            url = f"{self.source}/{rel_path.lstrip('/')}"
            last_err: Optional[Exception] = None
            for attempt in range(max(1, retries)):
                req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-sheetsnap/0.3.1"})
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        return resp.read()
                except urllib.error.HTTPError as exc:
                    if exc.code in (403, 404):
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
        p = Path(self.source) / rel_path
        return p.read_bytes() if p.exists() else None

    def _load_metadata(self, voxel_size_um: Optional[float]) -> None:
        zarray_bytes = self._read_bytes(f"{self.level}/.zarray")
        if zarray_bytes is not None:
            meta = json.loads(zarray_bytes.decode("utf-8"))
            self.zarr_format = 2
            self.shape = tuple(int(s) for s in meta["shape"])
            self.chunks = tuple(int(c) for c in meta["chunks"])
            self.dtype = np.dtype(meta["dtype"])
            self.fill_value = meta.get("fill_value", 0) or 0
            self.order = meta.get("order", "C")
            self.dimension_separator = meta.get("dimension_separator", ".")
            self.compressor = meta.get("compressor", None)
        else:
            # Zarr v3 fallback
            z3_bytes = self._read_bytes(f"{self.level}/zarr.json")
            if z3_bytes is None:
                raise FileNotFoundError(f"Could not find OME-Zarr metadata at {self.source}/{self.level}")
            meta = json.loads(z3_bytes.decode("utf-8"))
            self.zarr_format = 3
            self.shape = tuple(int(s) for s in meta["shape"])
            self.chunks = tuple(int(c) for c in meta["chunk_grid"]["configuration"]["chunk_shape"])
            self.dtype = np.dtype(meta["data_type"])
            self.fill_value = meta.get("fill_value", 0) or 0
            self.order = "C"
            self.dimension_separator = "/"
            self.compressor = None
            for codec in meta.get("codecs", []):
                if codec.get("name") in ("gzip", "zstd", "blosc"):
                    self.compressor = {"id": codec["name"], **codec.get("configuration", {})}

        if len(self.shape) != 3:
            raise ValueError(f"Expected 3D (z, y, x) OME-Zarr volume, got shape {self.shape}")

        self.voxel_size_um = voxel_size_um
        if self.voxel_size_um is None:
            self.voxel_size_um = self._infer_voxel_size_um()

    def _infer_voxel_size_um(self) -> float:
        import re

        # 1. Check .zattrs multiscale coordinateTransformations & axis units
        pyramid_factor = float(2 ** self.level)
        zattrs_bytes = self._read_bytes(".zattrs")
        if zattrs_bytes is not None:
            try:
                attrs = json.loads(zattrs_bytes.decode("utf-8"))
                ms = attrs.get("multiscales", [])
                if ms:
                    axes = ms[0].get("axes", [])
                    has_um_unit = any(
                        str(ax.get("unit", "")).lower() in ("micrometer", "micrometers", "um", "µm")
                        for ax in axes
                    )
                    for ds in ms[0].get("datasets", []):
                        if str(ds.get("path")) == str(self.level):
                            for tf in ds.get("coordinateTransformations", []):
                                if tf.get("type") == "scale" and tf.get("scale"):
                                    val = float(tf["scale"][0])
                                    if has_um_unit and val > 0.1:
                                        return val
                                    if val >= 1.0:
                                        pyramid_factor = val
            except Exception:
                pass

        # 2. Parse physical voxel size (e.g. "-2.403um-" or "-9.362um-") from path/URL
        m = re.search(r"(\d+(?:\.\d+)?)um", self.source)
        if m:
            return float(m.group(1)) * pyramid_factor
        return 7.91 * pyramid_factor

    def _chunk_rel_path(self, cz: int, cy: int, cx: int) -> str:
        if self.zarr_format == 3:
            return f"{self.level}/c/{cz}/{cy}/{cx}"
        sep = self.dimension_separator
        return f"{self.level}/{cz}{sep}{cy}{sep}{cx}"

    def _decode_chunk(self, raw: Optional[bytes]) -> np.ndarray:
        if raw is None:
            return np.full(self.chunks, self.fill_value, dtype=self.dtype)

        data = raw
        if self.compressor is not None:
            cid = self.compressor.get("id")
            if cid == "gzip":
                data = gzip.decompress(raw)
            elif cid == "zlib":
                data = zlib.decompress(raw)
            elif cid == "blosc":
                import numcodecs
                codec = numcodecs.get_codec(self.compressor)
                data = codec.decode(raw)
            elif cid == "zstd":
                import numcodecs
                codec = numcodecs.get_codec(self.compressor)
                data = codec.decode(raw)
            else:
                import numcodecs
                codec = numcodecs.get_codec(self.compressor)
                data = codec.decode(raw)

        arr = np.frombuffer(data, dtype=self.dtype)
        expected = int(np.prod(self.chunks))
        if arr.size != expected:
            # Handle partial edge chunks gracefully if truncated
            padded = np.full(expected, self.fill_value, dtype=self.dtype)
            padded[: min(arr.size, expected)] = arr[: min(arr.size, expected)]
            arr = padded
        return arr.reshape(self.chunks, order=self.order)

    def _load_chunk_uncached(self, key: Tuple[int, int, int]) -> np.ndarray:
        cz, cy, cx = key
        disk_path: Optional[Path] = None
        if self.disk_cache_dir is not None:
            disk_path = self.disk_cache_dir / f"L{self.level}_{cz}_{cy}_{cx}.raw"
            if disk_path.exists():
                raw = disk_path.read_bytes()
                return self._decode_chunk(raw if len(raw) > 0 else None)

        raw = self._read_bytes(self._chunk_rel_path(cz, cy, cx))
        if disk_path is not None:
            disk_path.write_bytes(raw if raw is not None else b"")
        return self._decode_chunk(raw)

    def get_chunk(self, cz: int, cy: int, cx: int) -> np.ndarray:
        key = (int(cz), int(cy), int(cx))
        if key in self._cache:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            return self._cache[key]

        arr = self._load_chunk_uncached(key)
        self.chunks_fetched += 1
        self._cache[key] = arr
        if len(self._cache) > self.max_cache_chunks:
            self._cache.popitem(last=False)
        return arr

    def trim_cache(self, max_chunks: Optional[int] = None) -> None:
        """Bound in-memory LRU cache size while preserving hot overlapping-tile chunks."""
        if max_chunks is not None:
            self.max_cache_chunks = max(1, int(max_chunks))
        while len(self._cache) > self.max_cache_chunks:
            self._cache.popitem(last=False)

    def prefetch_chunks(self, chunk_keys: Sequence[Tuple[int, int, int]]) -> None:
        missing = [k for k in dict.fromkeys(chunk_keys) if k not in self._cache]
        if not missing:
            return
        if self.is_remote and self.max_workers > 1 and len(missing) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(missing))) as pool:
                results = list(pool.map(self._load_chunk_uncached, missing))
            for k, arr in zip(missing, results):
                self.chunks_fetched += 1
                self._cache[k] = arr
                if len(self._cache) > self.max_cache_chunks:
                    self._cache.popitem(last=False)
        else:
            for k in missing:
                self.get_chunk(*k)

    def read_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Read a 3D subvolume [z0:z1, y0:y1, x0:x1] (zero-padded outside bounds)."""
        sz, sy, sx = self.shape
        cz_s, cy_s, cx_s = self.chunks
        out = np.full((max(0, z1 - z0), max(0, y1 - y0), max(0, x1 - x0)), self.fill_value, dtype=self.dtype)
        if out.size == 0:
            return out

        vz0, vz1 = max(0, z0), min(sz, z1)
        vy0, vy1 = max(0, y0), min(sy, y1)
        vx0, vx1 = max(0, x0), min(sx, x1)
        if vz0 >= vz1 or vy0 >= vy1 or vx0 >= vx1:
            return out

        keys = [
            (cz, cy, cx)
            for cz in range(vz0 // cz_s, (vz1 - 1) // cz_s + 1)
            for cy in range(vy0 // cy_s, (vy1 - 1) // cy_s + 1)
            for cx in range(vx0 // cx_s, (vx1 - 1) // cx_s + 1)
        ]
        self.prefetch_chunks(keys)

        for cz, cy, cx in keys:
            chunk = self.get_chunk(cz, cy, cx)
            gz0, gz1 = cz * cz_s, (cz + 1) * cz_s
            gy0, gy1 = cy * cy_s, (cy + 1) * cy_s
            gx0, gx1 = cx * cx_s, (cx + 1) * cx_s

            iz0, iz1 = max(vz0, gz0), min(vz1, gz1)
            iy0, iy1 = max(vy0, gy0), min(vy1, gy1)
            ix0, ix1 = max(vx0, gx0), min(vx1, gx1)

            out[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = chunk[
                iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0
            ]
        return out

    def sample_trilinear(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Sample float32 CT intensities via trilinear interpolation at arbitrary (x, y, z) coordinates.

        Streams only the exact chunks touched by the query coordinates (chunk-grouped so
        even scattered curved surfaces spanning large bboxes only fetch intersecting chunks).
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        orig_shape = x.shape

        xf = x.ravel()
        yf = y.ravel()
        zf = z.ravel()
        out = np.zeros(xf.shape, dtype=np.float32)

        sz, sy, sx = self.shape
        in_bounds = (
            np.isfinite(xf)
            & np.isfinite(yf)
            & np.isfinite(zf)
            & (xf >= 0.0)
            & (xf <= sx - 1.0001)
            & (yf >= 0.0)
            & (yf <= sy - 1.0001)
            & (zf >= 0.0)
            & (zf <= sz - 1.0001)
        )
        if not np.any(in_bounds):
            return out.reshape(orig_shape)

        idx = np.flatnonzero(in_bounds)
        xv, yv, zv = xf[idx], yf[idx], zf[idx]

        x0 = np.floor(xv).astype(np.int64)
        y0 = np.floor(yv).astype(np.int64)
        z0 = np.floor(zv).astype(np.int64)
        dx = (xv - x0).astype(np.float32)
        dy = (yv - y0).astype(np.float32)
        dz = (zv - z0).astype(np.float32)

        cz_s, cy_s, cx_s = self.chunks

        # Collect all unique chunks required across the 8 corners of trilinear interpolation
        needed_chunks: set[Tuple[int, int, int]] = set()
        for oz in (0, 1):
            cz_arr = (z0 + oz) // cz_s
            for oy in (0, 1):
                cy_arr = (y0 + oy) // cy_s
                for ox in (0, 1):
                    cx_arr = (x0 + ox) // cx_s
                    packed = np.unique(
                        np.stack([cz_arr, cy_arr, cx_arr], axis=-1), axis=0
                    )
                    for row in packed:
                        needed_chunks.add((int(row[0]), int(row[1]), int(row[2])))

        # Ensure cache is large enough to hold the active working set without thrashing
        if len(needed_chunks) > self.max_cache_chunks:
            self.max_cache_chunks = len(needed_chunks) + 16
        self.prefetch_chunks(sorted(needed_chunks))

        def _gather_corner(zz: np.ndarray, yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
            vals = np.empty(zz.shape[0], dtype=np.float32)
            cz_a = zz // cz_s
            cy_a = yy // cy_s
            cx_a = xx // cx_s
            lz = zz - cz_a * cz_s
            ly = yy - cy_a * cy_s
            lx = xx - cx_a * cx_s

            # Group points by chunk key via lexicographical sort
            key_code = (cz_a * 1000003 + cy_a) * 1000003 + cx_a
            order = np.argsort(key_code)
            sorted_codes = key_code[order]
            splits = np.flatnonzero(np.diff(sorted_codes)) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [len(order)]))
            for s, e in zip(starts, ends):
                grp = order[s:e]
                c_arr = self.get_chunk(int(cz_a[grp[0]]), int(cy_a[grp[0]]), int(cx_a[grp[0]]))
                vals[grp] = c_arr[lz[grp], ly[grp], lx[grp]]
            return vals

        c000 = _gather_corner(z0, y0, x0)
        c001 = _gather_corner(z0, y0, x0 + 1)
        c010 = _gather_corner(z0, y0 + 1, x0)
        c011 = _gather_corner(z0, y0 + 1, x0 + 1)
        c100 = _gather_corner(z0 + 1, y0, x0)
        c101 = _gather_corner(z0 + 1, y0, x0 + 1)
        c110 = _gather_corner(z0 + 1, y0 + 1, x0)
        c111 = _gather_corner(z0 + 1, y0 + 1, x0 + 1)

        c00 = c000 * (1.0 - dx) + c001 * dx
        c01 = c010 * (1.0 - dx) + c011 * dx
        c10 = c100 * (1.0 - dx) + c101 * dx
        c11 = c110 * (1.0 - dx) + c111 * dx
        c0 = c00 * (1.0 - dy) + c01 * dy
        c1 = c10 * (1.0 - dy) + c11 * dy
        out[idx] = c0 * (1.0 - dz) + c1 * dz
        return out.reshape(orig_shape)
