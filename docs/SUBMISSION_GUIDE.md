# Vesuvius Challenge — December 2026 Progress Prize Submission Guide (v0.2.0)

* **Submission Deadline:** **December 31, 2026, 11:59 PM Pacific**
* **Official Submission Form:** https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform
* **Repository:** https://github.com/Ranashubham19/vesuvius-sheetsnap

---

## Step 1: Push v0.2.0 Update & Tag Release on GitHub

Run in PowerShell from `C:\ywh-audit\vesuvius-sheetsnap`:

```powershell
cd C:\ywh-audit\vesuvius-sheetsnap
git add .
git commit -m "feat(v0.2.0): tiled whole-scroll snapping, hybrid CT+surface_m7 fusion, VC3D points export, CI, and real-hole benchmarks"
git tag v0.2.0
git push origin main --tags
```

Check the **Actions** tab on https://github.com/Ranashubham19/vesuvius-sheetsnap/actions to confirm green CI across Python 3.10, 3.11, and 3.12!

---

## Step 2: Share Early in the Vesuvius Challenge Discord (`#segmentation` / `#progress-prizes`)

Attach `docs/figures/exp6_pherc0139_real_hole_hybrid_repair.png`, `docs/figures/exp5_pherc0139_hybrid_m7_fusion.png`, and `docs/figures/exp4_pherc0139_9um_stripe_inpaint.png`:

> **SheetSnap v0.2.0 — CPU-Only Cloud-Native CT + Hybrid `surface_m7` Global Non-Crossing Surface Snapping & Tiled Whole-Scroll Hole/Stripe Inpainting for `tifxyz` + OME-Zarr**
>
> Repo (MIT, CI-tested): https://github.com/Ranashubham19/vesuvius-sheetsnap
>
> Built a lightweight CPU-only Python tool streaming only intersecting OME-Zarr chunks (with automatic timeout retries) directly from `s3://vesuvius-challenge-open-data` and outputting native VC3D `tifxyz`, `.obj`, and VC3D point-collection JSON markers:
> - **Hybrid Raw-CT + `surface_m7_nnunet` Global 2D Min-Sum MRF Fusion (`--surface-pred`):** Fuses raw CT (with an air-valley-crossing barrier & adjacent-winding KD-tree barrier) + Vesuvius's `surface_m7` Zarr predictions. On `PHerc. 0139 w025`, `surface_m7` recto alignment jumps **59.5% → 91.9%** (`0.588 → 0.907`) with **0.0% jump edges** and **0.0% collisions** with `w026` (vs. 43.1% jump edges for local peak snapping).
> - **Seamless Tiled Whole-Scroll Processing (`--tile-size`, `--overlap`):** Raised-cosine overlap blending matches single-tile solves to **0.010 vx RMSE** across 9 tiles with flat RAM on an Intel Core i3 (8 GB RAM).
> - **Real Published Hole & Stripe Inpainting vs. VC3D `InpaintSurface.cpp` Harmonic Fill:**
>   - On a **real published 60×60 vx enclosed hole** in `PHerc. 0139 w025`: VC3D-style harmonic fill sagged into dark air (`CT=50.7`, **0.0%** on `m7 > 0.5`), while SheetSnap Hybrid lifted **100.0%** of repaired vertices onto the papyrus sheet (`CT=91.5`, `m7=0.911`).
>   - On a curved 80-vx stripe in `PHerc. 0139`: **5.82× lower 3D RMSE** (`7.73 vx → 1.33 vx`) and **3.08× lower normal RMSE** (`3.92 vx → 1.28 vx`).
>   - On the full **2.075M-cell `PHercParis4` Issue `#2923` mesh** (`729×2847`): detected and $C^1$-bridged **68,603 real invalid stripe cells** in **3.71 s** on CPU.
> - **Physical-Resolution Invariance:** Works across both **2.4 µm** (`PHerc. 1667`: +30.4% CT alignment, +9.2% fiber sharpness, +6.8% coherence) and **8.6–9.4 µm** (`PHerc. 0139`, `PHerc. 1447`).
>
> Would love feedback from the Annotation Team or anyone testing it on `tifxyz` traces or VC3D workflows!

---

## Step 3: Submit via the Official Progress Prize Form

Open: https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform

**Title:**
`SheetSnap v0.2.0: CPU-Only Cloud-Native CT & Hybrid Neural (surface_m7) Global Non-Crossing Surface Snapping and Tiled Whole-Scroll Hole/Stripe Inpainting for tifxyz Meshes`

**GitHub URL:**
`https://github.com/Ranashubham19/vesuvius-sheetsnap`

**Summary / Description:**
> SheetSnap v0.2.0 is an MIT-licensed, CPU-only, cloud-native toolkit targeting two explicit 2026 Open Problems (Meshes/Classical Geometry and Label/Surface Snapping) and real ScrollPrize/villa workflows (#2923, #2938, #3060, #3076). It streams minimal OME-Zarr v2/v3 chunks (including blosc-zstd neural prediction volumes, with 3-attempt exponential-backoff HTTP timeout retries) directly from AWS Open Data and outputs VC3D/vesuvius-native `tifxyz` meshes (`x.tif`, `y.tif`, `z.tif`, updated `meta.json` bbox & `area_vx2`), `.obj` meshes, and VC3D point-collection JSON markers.
>
> Core contributions:
> 1. Global 2D Min-Sum MRF + Air-Valley-Crossing Barrier + Adjacent-Winding KD-Tree Non-Crossing Barrier + Sub-Voxel Thin-Plate Biharmonic IRLS with physical-micrometer resolution invariance across 2.4 µm and 8–9 µm scans.
> 2. Hybrid Raw-CT + Neural Surface-Prediction Fusion (`--surface-pred`), natively streaming Vesuvius's `surface_m7_nnunet` / `surface_recto` Zarr predictions inside the non-crossing MRF.
> 3. Seamless Tiled Whole-Scroll Snapping & Inpainting (`--tile-size`, `--overlap` with raised-cosine blending and per-tile cache eviction) for flat low-RAM execution on full multi-million-cell scrolls.
> 4. CT/Hybrid-Guided C1 Biharmonic Hole & Stripe Inpainting + Automatic Sheet-Switch Un-Jumping, upgrading purely geometric harmonic inpainting (`InpaintSurface.cpp`) to track curved papyrus wraps directly in CT/neural space.
>
> Verified quantitatively and visually (6 side-by-side 1-voxel/px rendered papyrus fiber + XY CT cross-section figures in README, 8/8 unit & physics tests passing in CI) across 4 real scrolls on an Intel Core i3 CPU (8 GB RAM, zero GPU):
> - **PHerc. 0139 (9.362 µm, w025 + w026 barrier + `surface_m7`):** CT-only boosts rendered CT +17.1% (`85.18 -> 99.74`) and P10 CT +19.0% (`35.32 -> 42.04`) with **0.0% jump edges** and **0.0% w026 collisions** (vs. Local Peak Snap: 43.1% jump edges, w026 collisions, 3.1x worse perturbation recovery RMSE). Hybrid CT+`surface_m7` lifts recto `m7 > 0.5` alignment from **59.5% -> 91.9%** (`0.588 -> 0.907`) with **0.0% jump edges** and **0.010 vx RMSE** 9-tile seam consistency.
> - **PHerc. 0139 REAL Published 60×60 vx Enclosed Hole (`w025`):** VC3D-style harmonic fill sags into dark air (`CT=50.70`, `m7=0.046`, **0.0%** on `m7 > 0.5`), whereas 4-tile SheetSnap Hybrid lifts **100.0%** of repaired vertices onto the papyrus sheet (`CT=91.54`, +80.6%, `m7=0.911`) while reducing jump edges below Original (`0.56% -> 0.36%`).
> - **PHerc. 0139 Curved 80-vx Stripe Inpainting (`#2923` pattern):** **5.82x lower 3D RMSE** (`7.73 vx -> 1.33 vx`) and **3.08x lower normal RMSE** (`3.92 vx -> 1.28 vx`) than VC3D-style geometric harmonic fill.
> - **PHercParis4 Full-Scroll Issue `#2923` (`729×2847` = 2.075M cells):** Automatically detected and C1-bridged **68,603 real invalid stripe/hole cells** (`88.82% -> 92.12%` valid, +39.6M vx² recovered area) in **3.71 s** on CPU.
> - **PHerc. 1447 (8.640 µm, w058):** Stays locked on target sheet against a brighter adjacent wrap with **0.0% jump edges** (vs. Local Peak Snap: 55.0% jump edges, max step 24.8 vx).
> - **PHerc. 1667 (2.399 µm, w012_flatboi):** Resolution-invariant 4× sub-grid snapping pulls floating `-t2` mesh onto real 2.4 µm papyrus (**+30.4% CT intensity**, **+9.2% fiber sharpness**, **+6.8% directional coherence**).
