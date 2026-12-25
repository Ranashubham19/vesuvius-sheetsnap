# Vesuvius Challenge — December 2026 Progress Prize Submission Guide (v0.3.0)

* **Submission Deadline:** **December 31, 2026, 11:59 PM Pacific**
* **Official Submission Form:** https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform
* **Repository:** https://github.com/Ranashubham19/vesuvius-sheetsnap

---

## Step 1: Push v0.3.0 Release & Tag on GitHub

Run in PowerShell from `C:\ywh-audit\vesuvius-sheetsnap`:

```powershell
cd C:\ywh-audit\vesuvius-sheetsnap
git add -A
git commit -m "feat(v0.3.0): zero-circularity benchmarks, steelman Dist+Straight baseline, and live 2.4um Issue #2923 CT repair"
git tag v0.3.0
git push origin main --tags
```

Open https://github.com/Ranashubham19/vesuvius-sheetsnap/actions and confirm all 3 CI matrix jobs (`3.10`, `3.11`, `3.12`) pass green with **9/9 tests** and zero Node 20 deprecation warnings.

---

## Step 2: Share Early in the Vesuvius Challenge Discord (`#segmentation` / `#progress-prizes`)

Attach `docs/figures/exp7_phercparis4_2um_issue2923_real_stripe.png`, `docs/figures/exp6_pherc0139_real_hole_hybrid_repair.png`, and `docs/figures/exp5_pherc0139_hybrid_m7_fusion.png`:

> **SheetSnap v0.3.0 — CPU-Only Cloud-Native CT & Hybrid `surface_m7` Global Non-Crossing Surface Snapping and Tiled Whole-Scroll Hole/Stripe Inpainting for `tifxyz` + OME-Zarr**
>
> Repo (MIT, CI-tested on Python 3.10–3.12): https://github.com/Ranashubham19/vesuvius-sheetsnap
>
> Built a lightweight CPU-only Python toolkit streaming only intersecting OME-Zarr chunks (with automatic timeout retries) directly from `s3://vesuvius-challenge-open-data` and outputting VC3D-compatible `tifxyz`, `.obj`, and VC3D point-collection JSON markers. All 7 benchmarks run with **zero circularity** on unmodified published meshes and steelman Python baselines (including a faithful Python port of VC3D `InpaintSurface.cpp`'s `DistLoss + StraightLoss` geometric objective and a conservative-radius smoothed local peak baseline):
>
> - **Live `2.400 µm` CT repair on the actual `ScrollPrize/villa#2923` `PHercParis4` mesh (`2376×9268`, 22M cells):** Automatically detected all **43 real interior 8-column invalid stripes**. On real stripe `cols [6406:6414]` (~162 CT voxels wide), purely geometric Harmonic (`Mean CT 69.4`, `P10 30.5`) and `Dist+Straight` (`Mean CT 72.8`, `P10 32.4`) both cut chords into the dark inter-wrap air cavity (visible in the attached `z=49744` XY cross-section), while SheetSnap bends along the `2.400 µm` papyrus sheet (`Mean CT 85.1` [+17% vs `Dist+Straight`], `Median CT 87.0` [+31%], `P10 CT 46.1` [+42%], `0.0%` jump edges, `0.27 s` warm CPU solve).
> - **Real published 60×60 vx enclosed hole on `PHerc. 0139 w025`:** Even `DistLoss + StraightLoss` sags into dark air (`CT 50.4`, `11.1%` on `m7 > 0.5`; Harmonic `0.0%`), whereas 4-tile SheetSnap Hybrid (`CT + surface_m7`) places **100.0%** of repaired vertices onto the papyrus sheet (`CT 91.5` [+81.7%], `m7=0.911`, ROI jump edges reduced to `0.36%`).
> - **Non-circular 8-column (~80 vx) curved stripe ablation on unmodified `PHerc. 0139 w025`:** `3D RMSE` drops monotonically: Harmonic `7.59 vx` → `Dist+Straight` `2.18 vx` → Biharmonic `1.45 vx` → SheetSnap CT-only `1.37 vx` → **SheetSnap Hybrid `1.16 vx`** (**6.54×** better than Harmonic, **1.88×** better than `Dist+Straight`, `71.8%` on `m7 > 0.5`).
> - **Hybrid Raw-CT + `surface_m7` Global MRF + 9-Tile Seamlessness (`PHerc. 0139`):** Lifts recto `m7 > 0.5` alignment from **59.5% → 91.9%** (`0.588 → 0.907`) with **0.0% jump edges**, **0.0% `w026` collisions**, and **0.010 vx RMSE** across 9 overlapping raised-cosine tiles.
> - **Physical-Resolution Invariance (`PHerc. 1667`, `2.399 µm` `w012_flatboi`):** Beats both raw and smoothed local peak baselines on every metric simultaneously (+30.4% CT over `-t2`, +9.2% fiber sharpness, +6.8% coherence, 15% smoother and 32% fewer jump edges than smoothed peak).
>
> Would love feedback from the Annotation Team or anyone testing it on `tifxyz` traces or VC3D workflows!

---

## Step 3: Submit via the Official December 2026 Progress Prize Form

Open: https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform

**Email:** `ranashubu8988@gmail.com` (check the record-email box)

**Your full name:** `Shubham Rana`

**Team description:** `Individual contributor — Shubham Rana (GitHub: @Ranashubham19)`

**Title:**
`SheetSnap v0.3.0: CPU-Only Cloud-Native CT & Hybrid Neural (surface_m7) Global Non-Crossing Surface Snapping and Tiled Whole-Scroll Hole/Stripe Inpainting for tifxyz Meshes`

**GitHub URL:**
`https://github.com/Ranashubham19/vesuvius-sheetsnap`

**Summary / Description:**
> SheetSnap v0.3.0 is an MIT-licensed, CPU-only, cloud-native Python toolkit targeting two explicit Vesuvius Challenge 2026 Open Problems (Meshes/Classical Geometry and Label/Surface Snapping) and real ScrollPrize/villa defects (#2923, #2938, #3060, #3076). It streams minimal OME-Zarr v2/v3 chunks (including blosc-zstd neural prediction volumes, with 3-attempt exponential-backoff HTTP timeout retries) directly from s3://vesuvius-challenge-open-data and outputs VC3D-compatible tifxyz meshes (x.tif, y.tif, z.tif, exact recomputed meta.json bbox & area_vx2), .obj meshes, and VC3D point-collection JSON markers.
>
> Core technical contributions:
> 1. Global 2D Min-Sum MRF + Air-Valley-Crossing Barrier + Adjacent-Winding KD-Tree Non-Crossing Barrier + Sub-Voxel Thin-Plate Biharmonic IRLS with physical-micrometer resolution invariance across 2.4 um and 8.6-9.4 um scans.
> 2. Hybrid Raw-CT + Neural Surface-Prediction Fusion (--surface-pred), streaming surface_m7_nnunet / surface_recto Zarr volumes inside the non-crossing MRF to lock directly onto the recto surface.
> 3. Seamless Tiled Whole-Scroll Snapping & Inpainting (--tile-size, --overlap with raised-cosine feathering and per-tile cache eviction) enabling flat RAM usage on 8 GB laptops (0.010 vx RMSE vs. single-tile solve across 9 tiles).
> 4. CT/Hybrid-Guided C1 Biharmonic Hole & Cross-Mesh Stripe Inpainting + Automatic Sheet-Switch Un-Jumping, addressing both enclosed holes and border-touching multi-column stripes that VC3D's purely geometric InpaintSurface.cpp skips.
>
> Verified with zero circularity (unmodified published meshes evaluated against unmodified meshes, raw CT, and independent surface_m7_nnunet) across 4 real scrolls (7 side-by-side papyrus-fiber + XY CT cross-section figures in README, 9/9 CI unit & physics tests passing on Python 3.10-3.12), compared against honest pure-Python steelman baselines including a faithful Python port of InpaintSurface.cpp's DistLoss+StraightLoss objective and conservative-radius smoothed local peak snapping (all run on Intel Core i3 CPU, 8 GB RAM, no GPU):
> - PHercParis4 ACTUAL Issue #2923 2.4 um Mesh (2376x9268, 22M cells) + Live 2.400 um CT: Detected all 43 real interior 8-column invalid stripes. On real stripe cols [6406:6414] (~162 CT voxels wide), pure-Python Geometric Harmonic (Mean CT 69.38, P10 30.53) and Geometric Dist+Straight (Mean CT 72.77, P10 32.42) both cut chords into dark inter-wrap air, whereas SheetSnap tracks the curved 2.4 um papyrus sheet (Mean CT 85.14 [+17.0% vs Dist+Straight], Median CT 87.02 [+31.0%], P10 CT 46.05 [+42.0%], 0.0% jump edges, 0.27s warm CPU solve).
> - PHerc. 0139 REAL Published 60x60 vx Enclosed Hole (w025, zero synthetic mask): Pure-Python Geometric Harmonic (CT 50.70, 0.0% on m7>0.5) and Geometric Dist+Straight (CT 50.39, 11.1% on m7>0.5) sag into dark air, while 4-tile SheetSnap Hybrid places 100.0% of repaired vertices on the sheet (CT 91.54 [+81.7%], m7=0.911, ROI jump edges 0.36%).
> - PHerc. 0139 Non-Circular 8-Col (~80 vx) Curved Stripe Ablation (on unmodified w025): 3D RMSE progresses monotonically: Harmonic 7.59 vx -> Dist+Straight 2.18 vx -> Biharmonic 1.45 vx -> SheetSnap CT-only 1.37 vx -> SheetSnap Hybrid 1.16 vx (6.54x vs Harmonic, 1.88x vs Dist+Straight; normal RMSE 1.10 vx; 71.8% on m7>0.5).
> - PHerc. 0139 (9.362 um, w025 + w026 barrier + surface_m7): Hybrid CT+m7 lifts m7>0.5 alignment from 59.5% -> 91.9% (0.588 -> 0.907) with 0.0% jump edges, 0.0% w026 collisions, and 1.68 vx non-circular perturbation recovery RMSE (vs. 6.01 vx raw peak and 2.48 vx smoothed peak).
> - PHerc. 1447 (8.640 um, w058) & PHerc. 1667 (2.399 um, w012_flatboi): 0.0% jump edges against a brighter adjacent wrap on PHerc. 1447 (1.74x smoother than smoothed peak over a wider +-12 vx window), and beats both raw and smoothed peak baselines on every metric at 2.4 um on PHerc. 1667 (+30.4% CT over -t2, +9.2% fiber grad, +6.8% coherence, 15% smoother and 32% fewer jump edges than smoothed peak).
>
> Honest limitations noted in README: baselines are pure-Python implementations (not compiled VC3D C++ binaries), head-to-head benchmarking against full neural tracers (ScrollFiesta/HerculeX) is left to future work, and the zero-DL solver is structured for direct C++ porting into VC3D InpaintSurface.cpp.
