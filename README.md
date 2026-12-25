# SheetSnap (`vesuvius-sheetsnap`)

**CPU-only, cloud-native CT-guided global non-crossing surface snapping, sheet-switch correction, and biharmonic hole/stripe inpainting for Vesuvius Challenge `tifxyz` meshes and OME-Zarr volumes.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Why SheetSnap?

Directly targeting two high-leverage bottlenecks from [Vesuvius Challenge 2026 Open Problems](https://scrollprize.org/2026_open_problems) — **Meshes / Classical Geometry** (holes, mergers, sheet switches) and **Label / Surface Snapping** — as well as real published defects in `ScrollPrize/villa` (`#2923`, `#3060`, `#3076`):

1. **Why local per-vertex CT snapping fails:** Independent per-vertex peak snapping (e.g., $\arg\max_d I(\mathbf{p}+d\mathbf{n})$) jumps onto brighter neighboring wraps and mineral specks whenever wraps compress or drift, shattering the surface into discontinuous contour rings (**43%–55% jump edges** on real scrolls below).
2. **Why pure geometric inpainting fails on curved wraps:** VC3D's `InpaintSurface.cpp` (`harmonicFill` + `DistLoss`/`StraightLoss`) is purely geometric with zero CT guidance. Across multi-column gaps (such as 8-column invalid `-1` stripes like Issue `#2923`), harmonic interpolation cuts straight chords off the curved papyrus into dark air gaps (**7.73 vx 3D RMSE** / **3.92 vx normal RMSE** on real `PHerc. 0139`).
3. **Why resolution-naive regularization breaks at 2.4 µm:** Regularizers tuned in voxel units over-anchor high-resolution 2.4 µm ESRF scans by ~11–16× relative to 8–9 µm scans.

**SheetSnap solves all three in ~0.8–1.4 seconds per patch on a standard laptop CPU (Intel Core i3, 8 GB RAM, zero GPU required), streaming only the exact intersecting OME-Zarr chunks from AWS Open Data (`s3://vesuvius-challenge-open-data`) and outputting native VC3D / `vesuvius.tifxyz` surfaces.**

---

## Method Overview

1. **Cloud-Native OME-Zarr + Native `tifxyz` Streaming (`omezarr.py`, `tifxyz_io.py`)**
   * Reads/writes VC3D `QuadSurface.cpp`-compatible `tifxyz` directories (`x.tif`, `y.tif`, `z.tif` float32, `-1.0f` invalid sentinel, optional `mask.tif`, exact recomputed `bbox` and `area_vx2` in `meta.json`, plus `.obj` export and integer UV sub-grid densification).
   * Streams only the 128³ chunks touched by query coordinates directly from local or HTTPS AWS S3 OME-Zarr v2/v3 volumes with an LRU cache and trilinear sampling.
2. **Scale-Matched CT Sheet-Ridge Profile + Air-Valley Crossing Barrier (`ct_profile.py`)**
   * Computes smoothly regularized unit surface normals $\mathbf{n}(u,v)$ and samples CT normal profiles $I(u,v,d)$.
   * Computes a multi-scale 1D Difference-of-Gaussians sheet-ridge response matched to physical papyrus thickness ($\sim 55\,\mu\text{m}$), laterally smoothed across UV neighbors to suppress 1-voxel mineral debris.
   * **Valley-Crossing Barrier:** Penalizes candidate offsets $d$ that cross a dark inter-wrap air trough relative to $\min(I(0), I(d))$, allowing free alignment within the target sheet while strongly blocking jumps onto brighter neighboring wraps (grounded in `SCROLL_ANATOMY.md`).
3. **Global 2D Min-Sum MRF + Adjacent-Winding Barrier + Sub-Voxel Biharmonic IRLS (`solver.py`)**
   * Solves a global 2D grid MRF via damped Min-Sum Belief Propagation with banded quadratic + steep jump penalties, coupled with an optional **KD-tree non-crossing barrier** against neighboring `wNNN-1` / `wNNN+1` meshes.
   * **Physical-Resolution Invariance:** Automatically normalizes anchor, MRF smoothness, max step, and Huber delta to physical micrometers (reference $8.0\,\mu\text{m}$), working seamlessly across both **~2.4 µm** and **~8.6–9.4 µm** scans.
   * Refines the globally locked sheet to sub-voxel precision via parabolic peak interpolation + sparse thin-plate (**biharmonic + membrane**) Huber IRLS weighted by per-vertex CT SNR confidence.
4. **CT-Guided Biharmonic Hole/Stripe Inpainting & Sheet-Switch Un-Jumping (`repair.py`)**
   * Detects both enclosed interior holes and cross-mesh invalid stripes (e.g., Issue `#2923` 8-column `-1` stripes) without hallucinating outside the scroll silhouette.
   * Solves a $C^1$-continuous 3D biharmonic bridge (`bridge_membrane_weight=0.02`, preserving tangential arc spacing across curved wraps) and locks bridged vertices onto the physical CT sheet via the global MRF solver while keeping boundary vertices anchored.
   * Detects localized sheet-switch discontinuities (out-of-plane normal-step jumps or adjacent-winding collisions) and automatically excises, re-bridges, and re-snaps them.

---

## Real-Scroll Multi-Resolution Verification & Side-by-Side Results

All benchmarks below were executed directly on real AWS Open Data OME-Zarr volumes and published `tifxyz` segments (`scripts/run_real_scroll_benchmarks.py`, full raw output in [`docs/benchmark_results.json`](docs/benchmark_results.json)) on an **Intel Core i3-1125G4 (no GPU, 8 GB RAM)**.

### Experiment 1 — PHerc. 0139 (`9.362 µm`, `w025` with `w026` Non-Crossing Barrier)

*47×47 UV patch (2× densified, ~10 vx spacing, ~470×470 CT voxels ≈ 4.4×4.4 mm). Runtime: **1.14 s**, 24 OME-Zarr chunks streamed.*

| Method | Rendered Mean CT ↑ | Rendered P10 CT ↑ | Fiber Grad RMS | Mean Normal Step (vx) ↓ | Jump Edges (>3 vx) ↓ | Min Dist to `w026` (vx) ↑ | Collisions (<4 vx) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original (published)** | 85.18 | 35.32 | 11.98 | 0.31 | **0.0%** | 5.63 | **0.0%** |
| **Local Peak Snap** | 112.70* | 47.16* | 20.49* | 4.22 | **43.11%** | 1.89 | **0.59%** |
| **SheetSnap (Ours)** | **99.74 (+17.1%)** | **42.04 (+19.0%)** | **12.48 (+4.2%)** | **0.33** | **0.0%** | **5.13** | **0.0%** |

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

**1. Globally snap a `tifxyz` surface directly against a local or AWS S3 OME-Zarr volume (with optional neighbor non-crossing barrier and VC3D/OBJ output):**
```bash
sheetsnap snap \
  --mesh path/to/w025.tifxyz \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
  --neighbor path/to/w026.tifxyz \
  --out output/w025_snapped.tifxyz \
  --export-obj output/w025_snapped.obj \
  --compare-fig output/w025_comparison.png
```

**2. Repair invalid `-1` holes and multi-column stripes (e.g., Issue `#2923`) using CT-guided biharmonic inpainting:**
```bash
sheetsnap inpaint \
  --mesh path/to/striped.tifxyz \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
  --max-hole-radius 12 \
  --out output/repaired.tifxyz \
  --compare-fig output/inpaint_comparison.png
```

**3. Detect and automatically un-jump localized sheet-switch discontinuities / winding collisions:**
```bash
sheetsnap fix-switches \
  --mesh path/to/trace.tifxyz \
  --volume path/to/scroll.zarr \
  --neighbor path/to/adjacent_winding.tifxyz \
  --jump-threshold 4.0 \
  --out output/fixed.tifxyz
```

### Python API

```python
from sheetsnap import (
    OmeZarrVolume,
    SheetProfileConfig,
    SnapConfig,
    read_tifxyz,
    snap_surface_global,
    write_tifxyz,
)

mesh = read_tifxyz("w025.tifxyz")
neighbor = read_tifxyz("w026.tifxyz")
vol = OmeZarrVolume(
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
    disk_cache_dir="chunk_cache",
)

res = snap_surface_global(
    mesh,
    vol,
    config=SnapConfig(profile=SheetProfileConfig(search_radius_vx=10.0, mode="center")),
    neighbor_meshes=[neighbor],
)
write_tifxyz(res.mesh, "w025_snapped.tifxyz")
print(res.stats)
```

---

## Reproducing All Tests & Real-Scroll Benchmarks

```bash
# Run unit & synthetic 3D scroll physics verification suite (5 tests, ~4s on CPU)
pytest -v

# Reproduce all 4 real AWS Open Data multi-scroll benchmarks + figures (~90s on CPU)
python scripts/run_real_scroll_benchmarks.py
```

---

## Limitations & Planned Extensions

* **True missing-papyrus voids:** When a scroll has a physical crack or missing cavity (as seen in the dark bands of `PHerc. 1667`), CT SNR confidence drops automatically so the solver bridges smoothly without hallucinating false jumps.
* **Tiled whole-scroll processing:** Current CLI processes an input `tifxyz` or `--crop` window directly; overlapping tile stitching with seam blending for full-scroll 10,000×10,000 grids is straightforward on top of `fixed_mask` boundary anchoring.
* **Optional neural unary guidance:** Because the 2D MRF takes any unary score volume `response(u, v, d)`, plugging in `surface_recto_3dunet` or `surface_m7_nnunet` probability volumes alongside raw CT profiles is a drop-in extension.

---

## Author, Data Attribution & License

* **Author:** Shubham Rana ([`@Ranashubham19`](https://github.com/Ranashubham19))
* **Repository:** https://github.com/Ranashubham19/vesuvius-sheetsnap
* **Code License:** Released under the **MIT License** ([`LICENSE`](LICENSE)).
* **Data Attribution:** Real scroll verification data streamed from [Vesuvius Challenge Open Data](https://scrollprize.org) (`s3://vesuvius-challenge-open-data`, licensed under CC BY-NC 4.0).
