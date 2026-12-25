# SheetSnap (`vesuvius-sheetsnap`) — v0.2.0

**CPU-only, cloud-native CT-guided & Hybrid Neural (`surface_m7_nnunet` / `surface_recto`) global non-crossing surface snapping, tiled whole-scroll processing, sheet-switch correction, and biharmonic hole/stripe inpainting for Vesuvius Challenge `tifxyz` meshes and OME-Zarr volumes.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/Ranashubham19/vesuvius-sheetsnap/actions/workflows/ci.yml/badge.svg)](https://github.com/Ranashubham19/vesuvius-sheetsnap/actions/workflows/ci.yml)

---

## Why SheetSnap?

Directly targeting two high-leverage bottlenecks from [Vesuvius Challenge 2026 Open Problems](https://scrollprize.org/2026_open_problems) — **Meshes / Classical Geometry** (holes, mergers, sheet switches) and **Label / Surface Snapping** — as well as real published defects in `ScrollPrize/villa` (`#2923`, `#2938`, `#3060`, `#3076`):

1. **Why local per-vertex CT snapping fails:** Independent per-vertex peak snapping ($\arg\max_d I(\mathbf{p}+d\mathbf{n})$) jumps onto brighter neighboring wraps and mineral specks whenever wraps compress or drift, shattering surfaces into discontinuous contour rings (**43%–55% jump edges** on real scrolls below).
2. **Why pure geometric inpainting fails on curved wraps:** VC3D's `InpaintSurface.cpp` (`harmonicFill` + `DistLoss`/`StraightLoss`) is purely geometric with zero CT or neural surface guidance. Across real published holes and multi-column gaps, harmonic fill sags off curved papyrus into dark air voids (**0.0% on `surface_m7`** on a real 60×60 vx hole in `PHerc. 0139`; **7.73 vx 3D RMSE** across an 80-vx curved stripe).
3. **Why resolution-naive regularization breaks at 2.4 µm:** Regularizers tuned in voxel units over-anchor 2.4 µm ESRF scans by ~11–16× relative to 8–9 µm scans.

**SheetSnap v0.2.0 solves all of these on a standard laptop CPU (Intel Core i3, 8 GB RAM, zero GPU required), streaming only intersecting OME-Zarr chunks from AWS Open Data (`s3://vesuvius-challenge-open-data`) with automatic HTTP timeout retries, processing whole multi-million-cell scrolls in seamless overlapping tiles (`0.010 vx` seam consistency), optionally fusing `surface_m7_nnunet` / `surface_recto` neural predictions, and outputting native VC3D `tifxyz`, `.obj`, and VC3D point-collection JSON markers.**

---

## Method Overview

1. **Cloud-Native OME-Zarr + Native `tifxyz` & VC3D Integration (`omezarr.py`, `tifxyz_io.py`)**
   * Reads/writes VC3D `QuadSurface.cpp`-compatible `tifxyz` directories (`x.tif`, `y.tif`, `z.tif` float32, `-1.0f` invalid sentinel, optional `mask.tif`, exact recomputed `bbox` and `area_vx2` in `meta.json`), plus `.obj` export, integer UV sub-grid densification, and **VC3D point-collection JSON** marker export (`--vc3d-points`).
   * Streams only the 128³/192³ OME-Zarr v2/v3 chunks (uncompressed, gzip, zlib, or blosc-zstd) touched by query coordinates with LRU caching and **3-attempt exponential-backoff retry** on transient HTTP/SSL timeouts (never silently returning zero-filled chunks on network errors, addressing `ScrollPrize/villa#2938`).
2. **Scale-Matched CT Sheet-Ridge Profile + Air-Valley Crossing Barrier (`ct_profile.py`)**
   * Computes smoothly regularized unit surface normals $\mathbf{n}(u,v)$ and samples CT normal profiles $I(u,v,d)$.
   * Computes a multi-scale 1D Difference-of-Gaussians sheet-ridge response matched to physical papyrus thickness ($\sim 55\,\mu\text{m}$), laterally smoothed across UV neighbors to suppress 1-voxel mineral grains.
   * **Valley-Crossing Barrier:** Penalizes candidate offsets $d$ that cross a dark inter-wrap air trough relative to $\min(I(0), I(d))$, allowing free alignment within the target sheet while strongly blocking jumps onto brighter neighboring wraps (grounded in `SCROLL_ANATOMY.md`).
3. **Global 2D Min-Sum MRF + Hybrid Neural Fusion + Adjacent-Winding Barrier (`solver.py`)**
   * Solves a global 2D grid MRF via damped Min-Sum Belief Propagation with banded quadratic + steep jump penalties, coupled with an optional **KD-tree non-crossing barrier** against adjacent `wNNN-1` / `wNNN+1` meshes.
   * **Hybrid CT + Neural Surface-Prediction Fusion (`--surface-pred`):** Optionally streams aligned neural surface probability volumes (such as Vesuvius's 1st-place Kaggle **`surface_m7_nnunet`** or `surface_recto`) alongside raw CT, fusing both inside the same non-crossing MRF to lock directly onto the **recto** face even through compressed/foggy zones.
   * **Physical-Resolution Invariance:** Automatically normalizes anchor, MRF smoothness, max step, and Huber delta to physical micrometers (reference $8.0\,\mu\text{m}$), working across **2.4 µm** and **8.6–9.4 µm** scans without manual retuning.
   * Refines the discrete lock to sub-voxel precision via parabolic peak interpolation + sparse thin-plate (**biharmonic + membrane**) Huber IRLS weighted by per-vertex SNR confidence.
4. **Seamless Tiled Whole-Scroll Processing & CT-Guided Biharmonic Inpainting (`tiled.py`, `repair.py`)**
   * **Tiled Whole-Scroll Execution (`--tile-size`, `--overlap`):** Splits full-scroll `tifxyz` grids into overlapping UV tiles with raised-cosine (Hann) overlap feathering (`0.010 vx` RMSE vs. single-tile solve) and per-tile cache eviction for flat RAM usage on 8 GB machines.
   * **Hole/Stripe Inpainting & Sheet-Switch Un-Jumping:** Detects enclosed holes and multi-column invalid `-1` stripes, builds a $C^1$ biharmonic 3D bridge (`bridge_membrane_weight=0.02`), and locks bridged vertices onto the physical CT / Hybrid neural surface.

---

## Real-Scroll Multi-Resolution Verification & Side-by-Side Results

All 6 real-scroll experiments below were executed directly on live AWS Open Data OME-Zarr volumes and published `tifxyz` segments (`scripts/run_real_scroll_benchmarks.py` & `scripts/run_v02_benchmarks.py`, full raw JSON in [`docs/benchmark_results.json`](docs/benchmark_results.json)) on an **Intel Core i3-1125G4 (no GPU, 8 GB RAM)**.

### Experiment 1 — PHerc. 0139 (`9.362 µm`, `w025` with `w026` Non-Crossing Barrier)

*47×47 UV patch (2× densified, ~10 vx spacing, ~470×470 CT voxels ≈ 4.4×4.4 mm). Runtime: **1.14 s**, 24 OME-Zarr chunks streamed.*

| Method | Rendered Mean CT ↑ | Rendered P10 CT ↑ | Fiber Grad RMS | Mean Normal Step (vx) ↓ | Jump Edges (>3 vx) ↓ | Min Dist to `w026` (vx) ↑ | Collisions (<4 vx) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original (published)** | 85.18 | 35.32 | 11.98 | 0.31 | **0.0%** | 5.63 | **0.0%** |
| **Local Peak Snap** | 112.70* | 47.16* | 20.49* | 4.22 | **43.11%** | 1.89 | **0.59%** |
| **SheetSnap (CT-only)** | **99.74 (+17.1%)** | **42.04 (+19.0%)** | **12.48 (+4.2%)** | **0.33** | **0.0%** | **5.13** | **0.0%** |

*\*Local Peak Snap inflates CT/gradient stats artificially by jumping across layers into bright contour-ring staircases (43.1% jump edges, max step 20.8 vx, colliding with `w026`).*

**Controlled Drift + Wiggle Recovery on Real PHerc. 0139 CT** (2.22 vx synthetic drift + noise):
* **Perturbed Input:** `2.22 vx` RMSE (`20.5%` > 3 vx)
* **Local Peak Snap:** `5.70 vx` RMSE (`53.0%` > 3 vx — *degrades accuracy 2.6×*)
* **SheetSnap (Ours):** **`1.81 vx` RMSE** (`9.5%` > 3 vx — *3.1× lower RMSE than Local Peak Snap*)

![PHerc0139 Global Snapping Comparison](docs/figures/exp1_pherc0139_9um_w025_snap.png)

---

### Experiment 2 — PHerc. 1447 (`8.640 µm`, Issue `#3076` `w058` — Brighter Adjacent Wrap Stress Test)

*In this compressed region, the neighboring wrap ~15 vx away is brighter than the target sheet. Runtime: **1.40 s**.*

| Method | Rendered Mean CT ↑ | Rendered P10 CT ↑ | Fiber Grad RMS | Mean Normal Step (vx) ↓ | Max Normal Step (vx) ↓ | Jump Edges (>3 vx) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original (published)** | 100.98 | 48.21 | 12.95 | 0.26 | 2.48 | **0.0%** |
| **Local Peak Snap** | 121.35* | 60.76* | 19.79* | 6.21 | 24.75 | **55.04%** |
| **SheetSnap (Ours)** | **106.15 (+5.1%)** | **52.74 (+9.4%)** | **12.99** | **0.27** | **2.69** | **0.0%** |

![PHerc1447 Sheet-Switch Resistance Comparison](docs/figures/exp2_pherc1447_8um_w058_snap.png)

---

### Experiment 3 — PHerc. 1667 (`2.399 µm`, Scroll 4 `w012_flatboi` — High-Resolution 2.4 µm Sub-Grid Snapping)

*4× densified `-t2` control grid (29×29, ~15.7 vx spacing). Resolution-invariant physics pulls the floating coarse `-t2` mesh 5–11 voxels directly onto the real 2.4 µm papyrus wrap without triggering local peak loops around the sharp fold. Runtime: **0.82 s**.*

| Method | Rendered Mean CT ↑ | Rendered P10 CT ↑ | Fiber Grad RMS ↑ | Fiber Coherence ↑ | Mean Normal Step (vx) ↓ | Jump Edges (>5 vx) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original (`-t2`)** | 70.45 | 28.90 | 8.20 | 0.489 | 1.70 | 5.73% |
| **Local Peak Snap** | 113.32* | 39.93* | 12.62* | 0.565* | 7.36 | **46.06%** |
| **SheetSnap (Ours)** | **91.86 (+30.4%)** | **32.42 (+12.2%)** | **8.95 (+9.2%)** | **0.522 (+6.8%)** | **1.73** | **6.40%** |

![PHerc1667 2.4um Sub-Grid Snapping Comparison](docs/figures/exp3_pherc1667_2um_w012_snap.png)

---

### Experiment 4 — Real Curved 8-Column Stripe Inpainting (~80 vx gap on PHerc. 0139, Issue `#2923` Pattern)

*Masking an 8-column invalid `-1` stripe (376 control cells, ~79.9 CT voxels wide) across a curved real papyrus wrap on `PHerc. 0139`, comparing pure geometric VC3D-style harmonic fill (`InpaintSurface.cpp`), geometric biharmonic fill, and SheetSnap CT-guided inpainting.*

| Inpainting Method | Stripe 3D RMSE (vx) ↓ | Off-Sheet Normal RMSE (vx) ↓ | Max Normal Error (vx) ↓ | Repaired Stripe Mean CT ↑ |
| :--- | ---: | ---: | ---: | ---: |
| **Harmonic (VC3D `InpaintSurface.cpp` style)** | 7.73 | 3.92 | 9.89 | 72.87 *(falls into air gap)* |
| **Biharmonic (Geometric only)** | 3.33 | 2.14 | 5.59 | 79.24 |
| **SheetSnap (CT-Guided, Ours)** | **1.33 (5.82× better)** | **1.28 (3.08× better)** | **4.09** | **94.42 (locked on sheet)** |

![PHerc0139 8-Column Stripe Inpainting Comparison](docs/figures/exp4_pherc0139_9um_stripe_inpaint.png)

---

### Experiment 5 — Hybrid Raw-CT + `surface_m7_nnunet` Neural Fusion & 9-Tile Seamless Verification (`PHerc. 0139`)

*Streaming BOTH raw synchrotron CT and Vesuvius's 1st-place Kaggle `surface_m7_nnunet` Zarr (`20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr`, blosc-zstd) directly from S3. Runtime: **1.63 s**.*

| Method | Mean `surface_m7` Recto Prob ↑ | Vertices on `m7 > 0.5` ↑ | Rendered Mean CT ↑ | Mean Normal Step (vx) ↓ | Jump Edges ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Original (published)** | 0.588 | 59.5% | 85.18 | 0.310 | **0.0%** |
| **SheetSnap (CT-only — sheet center)** | 0.599 | 60.1% | **99.74** | 0.332 | **0.0%** |
| **SheetSnap Hybrid (`CT + m7` — recto)** | **0.907 (+54.2%)** | **91.9%** | **92.18** | **0.301** *(smoother than original!)* | **0.0%** |

* **9-Tile Seamless Consistency (`tile_size=28, overlap=10`, 9 overlapping tiles vs. single-tile global solve):** **`0.010 vx` RMSE**, **`0.061 vx` max difference** — confirming raised-cosine blending introduces virtually zero tile-boundary seams.

![PHerc0139 Hybrid CT + surface_m7 Fusion](docs/figures/exp5_pherc0139_hybrid_m7_fusion.png)

---

### Experiment 6 — REAL Published Defect Repairs (Zero Synthetic Masks!)

#### 6A. Real Published 60×60 CT-Voxel Enclosed Hole on `PHerc. 0139 w025` (4-Tile Hybrid CT + `surface_m7`)
*Repairing the actual published interior `-1` hole at `r=[134..136], c=[72..74]` (~60×60 CT voxels) on `PHerc. 0139 w025` with `w026` non-crossing barrier and VC3D point-collection JSON marker export:*

| Method | Repaired Hole Mean CT ↑ | Repaired Hole `surface_m7` Prob ↑ | Repaired Vertices on `m7 > 0.5` ↑ | Full-ROI Jump Edges ↓ |
| :--- | ---: | ---: | ---: | ---: |
| **Harmonic (VC3D-style)** | 50.70 *(sags into dark air void)* | 0.046 | **0.0%** | 0.54% |
| **SheetSnap Hybrid Tiled (Ours)** | **91.54 (+80.6%)** | **0.911** | **100.0%** | **0.36%** *(lower than Original 0.56%)* |

![PHerc0139 Real 60x60vx Hole Hybrid Repair](docs/figures/exp6_pherc0139_real_hole_hybrid_repair.png)

#### 6B. Full-Scroll Issue `#2923` Stripe Detection & $C^1$ Biharmonic Bridging (`PHercParis4`, `729 × 2847` = 2.075M cells)
*Executed across the entire published defective `20260623143441-on-20230205180739-7.91um.tifxyz` mesh:*
* **Detected & bridged:** **68,603 real invalid stripe/hole cells** (`88.82% → 92.12%` valid coverage; **+39.6M vx²** recovered surface area: `717.4M → 757.1M vx²`) in **3.71 seconds** on CPU.

---

## Installation & Quickstart

```bash
git clone https://github.com/Ranashubham19/vesuvius-sheetsnap.git
cd vesuvius-sheetsnap
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### CLI Usage

**1. Tiled whole-scroll Hybrid CT + Neural (`surface_m7`) snapping with neighbor barrier & VC3D marker export:**
```bash
sheetsnap snap \
  --mesh path/to/w025.tifxyz \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
  --surface-pred https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr \
  --neighbor path/to/w026.tifxyz \
  --tile-size 96 --overlap 16 \
  --out output/w025_snapped.tifxyz \
  --export-obj output/w025_snapped.obj \
  --vc3d-points output/w025_shifts.vc3d.json \
  --compare-fig output/w025_comparison.png
```

**2. Whole-scroll tiled repair of invalid `-1` holes and multi-column stripes (`#2923`):**
```bash
sheetsnap inpaint \
  --mesh path/to/striped.tifxyz \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
  --surface-pred https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr \
  --max-hole-radius 12 --tile-size 96 --overlap 16 --snap-whole \
  --out output/repaired.tifxyz \
  --vc3d-points output/repaired_holes.vc3d.json \
  --compare-fig output/inpaint_comparison.png
```

**3. Detect and automatically un-jump localized sheet-switch discontinuities / winding collisions:**
```bash
sheetsnap fix-switches \
  --mesh path/to/trace.tifxyz \
  --volume path/to/scroll.zarr \
  --neighbor path/to/adjacent_winding.tifxyz \
  --jump-threshold 4.0 \
  --out output/fixed.tifxyz \
  --vc3d-points output/fixed_switches.vc3d.json
```

### Python API

```python
from sheetsnap import (
    OmeZarrVolume,
    SheetProfileConfig,
    SnapConfig,
    TileConfig,
    read_tifxyz,
    snap_surface_tiled,
    write_tifxyz,
)

mesh = read_tifxyz("w025.tifxyz")
neighbor = read_tifxyz("w026.tifxyz")
vol = OmeZarrVolume(
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
    disk_cache_dir="chunk_cache",
)
pred = OmeZarrVolume(
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0139/representations/predictions/surfaces/"
    "20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr",
    disk_cache_dir="chunk_cache_m7",
)

res = snap_surface_tiled(
    mesh,
    vol,
    config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0), surface_pred_weight=0.55),
    tile_config=TileConfig(tile_size=96, overlap=16),
    neighbor_meshes=[neighbor],
    surface_pred_volume=pred,
)
write_tifxyz(res.mesh, "w025_snapped.tifxyz")
print(res.stats)
```

---

## Reproducing All Tests & Real-Scroll Benchmarks

```bash
# Run full unit & synthetic 3D scroll physics verification suite (8 tests, ~6s on CPU)
pytest -v

# Reproduce Experiments 1-4 (multi-scroll snapping + 80-vx curved stripe inpainting)
python scripts/run_real_scroll_benchmarks.py

# Reproduce Experiments 5-6 (Hybrid CT + surface_m7 fusion + real published hole & Issue #2923 repairs)
python scripts/run_v02_benchmarks.py
```

---

## Limitations & Planned Extensions

* **True missing-papyrus voids:** When a scroll has a physical crack or missing cavity (as seen in the dark bands of `PHerc. 1667`), CT SNR confidence drops automatically so the solver bridges smoothly without hallucinating false jumps.
* **C++ / VC3D plugin port:** The exact banded 2D Min-Sum MRF + biharmonic solver has zero deep-learning dependencies and can be ported directly into `volume-cartographer/core/src/InpaintSurface.cpp` as a CT/prediction-guided upgrade to `harmonicFill`.

---

## Author, Data Attribution & License

* **Author:** Shubham Rana ([`@Ranashubham19`](https://github.com/Ranashubham19))
* **Repository:** https://github.com/Ranashubham19/vesuvius-sheetsnap
* **Code License:** Released under the **MIT License** ([`LICENSE`](LICENSE)).
* **Data Attribution:** Real scroll verification data and `surface_m7_nnunet` predictions streamed from [Vesuvius Challenge Open Data](https://scrollprize.org) (`s3://vesuvius-challenge-open-data`, licensed under CC BY-NC 4.0).
