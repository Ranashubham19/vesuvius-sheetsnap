"""Cloud-native OME-Zarr streaming volume reader (local + HTTPS S3) with LRU chunk cache and trilinear sampling."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import os
import tempfile
from threading import Lock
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
        max_disk_cache_bytes: int = 4 * 1024**3,
    ) -> None:
        self.source = str(source).rstrip("/")
        self.is_remote = self.source.startswith("http://") or self.source.startswith("https://")
        self.level = int(level)
        self.max_cache_chunks = int(max_cache_chunks)
        self.max_workers = int(max_workers)
        if self.level < 0 or min(self.max_workers, self.max_cache_chunks) < 1:
            raise ValueError("Level must be nonnegative and cache and worker limits positive")
        if not self.is_remote:
            self.source = str(Path(source).resolve())
        self._lock = Lock()
        self.disk_hits = self.bytes_read = self.source_reads = 0
        self.max_disk_cache_bytes = max_disk_cache_bytes
        self._load_metadata(voxel_size_um)
        digest = hashlib.sha256(f"{self.source}/{self.level}".encode() + self._header).hexdigest()
        self.disk_cache_dir = Path(disk_cache_dir) / digest if disk_cache_dir is not None else None
        if self.disk_cache_dir is not None:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)
            self._disk_used = sum(f.stat().st_size for f in self.disk_cache_dir.glob("*.raw"))

        self._cache: "OrderedDict[Tuple[int, int, int], np.ndarray]" = OrderedDict()
        self.chunks_fetched = 0
        self.cache_hits = 0

    def _read_bytes(self, rel_path: str, timeout: int = 30, retries: int = 3) -> Optional[bytes]:
        if self.is_remote:
            import time

            url = f"{self.source}/{rel_path.lstrip('/')}"
            last_err: Optional[Exception] = None
            for attempt in range(max(1, retries)):
                req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-sheetsnap/0.4.0"})
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        return resp.read()
                except urllib.error.HTTPError as exc:
                    if exc.code == 404:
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
            self._header = zarray_bytes
            if meta.get("filters") or meta.get("zarr_format") != 2:
                raise ValueError("Expected unfiltered Zarr v2 metadata")
            self._key_prefix = ""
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
            self._header = z3_bytes
            if meta["chunk_grid"]["name"] != "regular" or meta.get("zarr_format") != 3:
                raise ValueError("Expected regular Zarr v3 grid")
            self.zarr_format = 3
            self.shape = tuple(int(s) for s in meta["shape"])
            self.chunks = tuple(int(c) for c in meta["chunk_grid"]["configuration"]["chunk_shape"])
            self.dtype = np.dtype(meta["data_type"])
            self.fill_value = meta.get("fill_value", 0) or 0
            self.order = "C"
            enc = meta.get("chunk_key_encoding", {"name": "default"})
            if enc["name"] not in ("default", "v2"):
                raise ValueError("Unsupported Zarr v3 key encoding")
            default = enc["name"] == "default"
            self.dimension_separator = enc.get("configuration", {}).get("separator", "/" if default else ".")
            self._key_prefix = "c" + self.dimension_separator if default else ""
            codecs = meta["codecs"]
            if not codecs or codecs[0]["name"] != "bytes" or len(codecs) > 2:
                raise ValueError("Expected bytes and at most one compression codec")
            endian = codecs[0].get("configuration", {}).get("endian", "little")
            if endian not in ("big", "little"):
                raise ValueError("Unknown byte order")
            self.dtype = self.dtype.newbyteorder(">" if endian == "big" else "<")
            self.compressor = None
            if len(codecs) == 2:
                self.compressor = {"id": codecs[1]["name"], **codecs[1].get("configuration", {})}

        if self.compressor and self.compressor.get("id") not in ("blosc", "zstd", "gzip", "zlib"):
            raise ValueError("Unsupported compression")
        if (len(self.shape) != 3 or len(self.chunks) != 3 or min(*self.shape, *self.chunks) < 1
                or self.dtype.kind not in "uif" or self.order not in ("C", "F")
                or self.dimension_separator not in ("/", ".")):
            raise ValueError("Expected numeric 3D ZYX CT volume")
        self.voxel_size_um = voxel_size_um if voxel_size_um is not None else self._infer_voxel_size_um()
        if not np.isfinite(self.voxel_size_um) or self.voxel_size_um <= 0:
            raise ValueError("Expected finite positive voxel size")

    def _infer_voxel_size_um(self) -> float:
        import re

        raw = self._read_bytes(".zattrs" if self.zarr_format == 2 else "zarr.json")
        attrs = json.loads(raw) if raw else {}
        if self.zarr_format == 3:
            attrs = attrs.get("attributes", {})
            attrs = attrs.get("ome", attrs)
        ms = attrs.get("multiscales", [{}])[0]
        axes = ms.get("axes", [])
        units = ("micrometer", "micrometers", "um", "µm")
        for ds in ms.get("datasets", []):
            if str(ds.get("path")) != str(self.level):
                continue
            for tf in ds.get("coordinateTransformations", []):
                if tf["type"] == "scale" and axes and all(isinstance(a, dict) and a.get("unit") in units for a in axes):
                    if not np.allclose(tf["scale"], tf["scale"][0]):
                        raise ValueError("Expected isotropic CT voxels")
                    return float(tf["scale"][0])
        m = re.search(r"(\d+(?:\.\d+)?)um", self.source)
        return (float(m.group(1)) if m else 7.91) * (2 ** self.level)

    def _chunk_rel_path(self, cz: int, cy: int, cx: int) -> str:
        sep = self.dimension_separator
        return f"{self.level}/{self._key_prefix}{cz}{sep}{cy}{sep}{cx}"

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
                from numcodecs import Blosc
                data = Blosc().decode(raw)
            elif cid == "zstd":
                from numcodecs import Zstd
                data = Zstd().decode(raw)
            else:
                raise ValueError("Unsupported compression")

        arr = np.frombuffer(data, dtype=self.dtype)
        if arr.size != int(np.prod(self.chunks)):
            raise ValueError(f"Invalid decoded chunk length {arr.size} for {self.chunks}")
        return arr.reshape(self.chunks, order=self.order)

    def _load_chunk_uncached(self, key: Tuple[int, int, int]) -> np.ndarray:
        path = None
        if self.disk_cache_dir is not None:
            path = self.disk_cache_dir / ("%d_%d_%d.raw" % key)
            if path.exists():
                cached = path.read_bytes()
                if hashlib.sha256(cached[32:]).digest() == cached[:32]:
                    with self._lock:
                        self.disk_hits += 1
                    return self._decode_chunk(cached[32:])
        raw = self._read_bytes(self._chunk_rel_path(*key))
        arr = self._decode_chunk(raw)
        with self._lock:
            self.source_reads += 1
            self.bytes_read += len(raw) if raw else 0
            if path is not None and raw is not None and self._disk_used + len(raw) + 32 <= self.max_disk_cache_bytes:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    f.write(hashlib.sha256(raw).digest())
                    f.write(raw)
                os.replace(f.name, path)
                self._disk_used += len(raw) + 32
        return arr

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
            self.max_cache_chunks = min(self.max_cache_chunks, max(1, int(max_chunks)))
        while len(self._cache) > self.max_cache_chunks:
            self._cache.popitem(last=False)

    def prefetch_chunks(self, chunk_keys: Sequence[Tuple[int, int, int]]) -> None:
        keys = list(dict.fromkeys(chunk_keys))
        batch = min(self.max_cache_chunks, self.max_workers)
        with ThreadPoolExecutor(max_workers=batch) as pool:
            for start in range(0, len(keys), batch):
                group = keys[start:start + batch]
                missing = []
                for key in group:
                    if key in self._cache:
                        self._cache.move_to_end(key)
                    else:
                        missing.append(key)
                for key, arr in zip(missing, pool.map(self._load_chunk_uncached, missing)):
                    self.chunks_fetched += 1
                    self._cache[key] = arr
                    self.trim_cache()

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
        x, y, z = np.broadcast_arrays(x, y, z)
        orig_shape = x.shape
        if x.size > 262144:
            result = np.empty(x.size, dtype=np.float32)
            for start in range(0, x.size, 262144):
                section = slice(start, start + 262144)
                result[section] = self.sample_trilinear(*(v.flat[section] for v in (x, y, z)))
            return result.reshape(orig_shape)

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
            & (xf <= sx - 1)
            & (yf >= 0.0)
            & (yf <= sy - 1)
            & (zf >= 0.0)
            & (zf <= sz - 1)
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

        # Sort all corners together. Gather a bounded group before evicting
        # any of its chunks. Neither the query nor prefetch can enlarge the LRU.
        sizes = np.asarray(self.chunks)[:, None]
        grid = tuple((n + c - 1) // c for n, c in zip(self.shape, self.chunks))
        points = np.stack((z0, y0, x0))
        corners = np.asarray(list(np.ndindex(2, 2, 2))).T
        codes = np.empty((8, idx.size), dtype=np.int64)
        limit = np.asarray(self.shape)[:, None] - 1
        for i in range(8):
            loc = np.minimum(points + corners[:, i, None], limit)
            codes[i] = np.ravel_multi_index(tuple(loc // sizes), grid)
        order = np.argsort(codes.ravel(), kind="stable")
        ordered = codes.ravel()[order]
        edges = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1, len(order)]
        keys = list(zip(*np.unravel_index(ordered[edges[:-1]], grid)))
        values = np.empty(order.size, dtype=np.float32)
        batch = min(self.max_workers, self.max_cache_chunks)
        for start in range(0, len(keys), batch):
            group = keys[start:start + batch]
            self.prefetch_chunks(group)
            for i, key in enumerate(group, start):
                grp = order[edges[i]:edges[i+1]]
                corner, point = np.divmod(grp, idx.size)
                loc = np.minimum(points[:, point] + corners[:, corner], limit)
                values[grp] = self.get_chunk(*key)[tuple(loc % sizes)]
        c000, c001, c010, c011, c100, c101, c110, c111 = values.reshape(8, -1)
        c00 = c000 * (1.0 - dx) + c001 * dx
        c01 = c010 * (1.0 - dx) + c011 * dx
        c10 = c100 * (1.0 - dx) + c101 * dx
        c11 = c110 * (1.0 - dx) + c111 * dx
        c0 = c00 * (1.0 - dy) + c01 * dy
        c1 = c10 * (1.0 - dy) + c11 * dy
        out[idx] = c0 * (1.0 - dz) + c1 * dz
        return out.reshape(orig_shape)
