# Vesuvius Challenge — December 2026 Progress Prize Submission Guide

* **Submission Deadline:** **December 31, 2026, 11:59 PM Pacific**
* **Official Submission Form:** https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform
* **Best Submission of the Month:** $20,000 (guaranteed) | Additional Progress Prizes: $20k / $10k / $5k / $2.5k / $1k / $500 / $250

---

## Step 1: Publish `vesuvius-sheetsnap` to Your Public GitHub Repository

Open PowerShell in `C:\ywh-audit\vesuvius-sheetsnap` (our `.gitignore` already excludes `.venv/`, `data_cache/`, and `docs/outputs/`, while keeping `docs/figures/*.png` and `docs/benchmark_results.json` so GitHub renders every side-by-side comparison image right inside `README.md`!):

```powershell
cd C:\ywh-audit\vesuvius-sheetsnap
git init -b main
git add .
git commit -m "feat: initial release of SheetSnap CPU-only CT-guided tifxyz snapper and inpainter"
# Create a new public repo named 'vesuvius-sheetsnap' under https://github.com/Ranashubham19, then push:
git remote add origin https://github.com/Ranashubham19/vesuvius-sheetsnap.git
git push -u origin main
```

All repository URLs in `README.md`, `pyproject.toml`, and `LICENSE` are already updated for `Ranashubham19` (Shubham Rana).

---

## Step 2: Share Early in the Vesuvius Challenge Discord (`#segmentation` / `#progress-prizes`)

`scrollprize.org/prizes` explicitly notes that **releasing early and getting community / Annotation Team feedback increases your chances of winning**. Post the following in Discord along with `docs/figures/exp1_pherc0139_9um_w025_snap.png` and `docs/figures/exp4_pherc0139_9um_stripe_inpaint.png`:

> **SheetSnap — CPU-Only CT-Guided Global Non-Crossing Surface Snapping & Biharmonic Hole/Stripe Inpainting for `tifxyz` + OME-Zarr**
>
> Repo (MIT): `https://github.com/Ranashubham19/vesuvius-sheetsnap`
>
> Built a lightweight, CPU-only, cloud-native Python tool that streams only intersecting OME-Zarr chunks directly from `s3://vesuvius-challenge-open-data` and outputs native VC3D-compatible `tifxyz` (plus `.obj`):
> - **Global 2D Min-Sum MRF + Air-Valley Crossing Barrier + Neighbor-Winding KD-Tree Barrier + Sub-Voxel Biharmonic IRLS:** Eliminates the layer-jumping contour artifacts of local peak snapping while pulling drifting meshes onto the true papyrus sheet.
> - **Physical-Resolution Invariance:** Automatically scales regularization in micrometers so the same config works across both **2.4 µm** (`PHerc. 1667`) and **8.6–9.4 µm** (`PHerc. 0139`, `PHerc. 1447`).
> - **CT-Guided Biharmonic Hole/Stripe Inpainting:** Extends VC3D's purely geometric `InpaintSurface.cpp` (`harmonicFill`) by locking $C^1$ biharmonic bridges onto the real CT sheet — cutting 3D RMSE **5.82×** (`7.73 vx -> 1.33 vx`) and off-sheet normal RMSE **3.08×** (`3.92 vx -> 1.28 vx`) across an 80-voxel curved stripe on `PHerc. 0139`!
> - Runs in **~0.8–1.4 s per patch on an Intel Core i3 CPU (no GPU)**.
>
> Would love feedback from anyone cleaning `tifxyz` traces, `-t2` cross-resolution transfers, or `#2923`-style invalid stripes!

---

## Step 3: Submit via the Official Progress Prize Form

Use the form at:
https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform

**Suggested Title:**
`SheetSnap: CPU-Only CT-Guided Global Non-Crossing Surface Snapping & Biharmonic Hole/Stripe Inpainting for tifxyz Meshes`

**Suggested Summary / Description:**
> SheetSnap is an MIT-licensed, CPU-only, cloud-native tool targeting two explicit 2026 Open Problems (Meshes/Classical Geometry and Label/Surface Snapping). It streams minimal OME-Zarr chunks directly from AWS Open Data and outputs VC3D/vesuvius-native `tifxyz` meshes (`x.tif`, `y.tif`, `z.tif`, updated `meta.json` bbox & `area_vx2`).
>
> Core contributions:
> 1. **Global 2D Min-Sum MRF + Air-Valley-Crossing Barrier + Adjacent-Winding KD-Tree Non-Crossing Barrier + Sub-Voxel Biharmonic IRLS** with physical-micrometer resolution invariance across 2.4 µm and 8–9 µm scans.
> 2. **CT-Guided Biharmonic Hole & Stripe Inpainting + Automatic Sheet-Switch Un-Jumping**, upgrading purely geometric harmonic inpainting (`InpaintSurface.cpp`) to track curved papyrus wraps directly in CT.
>
> Verified quantitatively and visually (side-by-side 1-voxel/px rendered papyrus fibers + XY CT cross-sections in README) across 3 scrolls and both scan regimes on an Intel Core i3 CPU (~0.8–1.4 s/patch):
> - **PHerc. 0139 (9.362 µm, w025 + w026 barrier):** +17.1% rendered CT alignment (`85.18 -> 99.74`), +19.0% P10 CT (`35.32 -> 42.04`), **0.0% jump edges**, **0.0% w026 collisions** (vs. Local Peak Snap: 43.1% jump edges, w026 collisions, 3.1× worse perturbation recovery RMSE).
> - **PHerc. 1447 (8.640 µm, w058):** Stays locked on target sheet against a brighter neighboring wrap with **0.0% jump edges** (vs. Local Peak Snap: 55.0% jump edges, max step 24.8 vx).
> - **PHerc. 1667 (2.399 µm, w012_flatboi):** Resolution-invariant 4× sub-grid snapping pulls floating `-t2` mesh onto real 2.4 µm papyrus fibers (**+30.4% CT intensity**, **+9.2% fiber sharpness**, **+6.8% directional coherence**).
> - **PHerc. 0139 8-column (~80 vx) curved stripe inpainting:** **5.82× lower 3D RMSE** (`7.73 vx -> 1.33 vx`) and **3.08× lower normal RMSE** (`3.92 vx -> 1.28 vx`) than VC3D-style geometric harmonic fill, restoring continuous papyrus fibers across the gap.
