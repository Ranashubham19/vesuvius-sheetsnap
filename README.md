# SheetSnap v0.4.0

CPU tools for inspecting and repairing existing Vesuvius Challenge `tifxyz` surfaces. SheetSnap can bridge gaps using geometry, refine a crop along its normals using CT, and export candidate changes for human review in Volume Cartographer.

**Use a geometry-only bridge as the first comparison for the PHercParis4 stripes.** Nearby holdouts favor it over CT refinement on recovery of published coordinates. CT refinement makes those patches brighter. Whether a brighter patch follows the intended winding requires independent inspection.

[Measurements](docs/benchmark_results.json) · [Inputs](docs/inputs.json) · [#2923 correction text](docs/issue-2923.md) · [Whole-grid geometry run](docs/whole_geometry.json) · [Source comparison](docs/source_comparison.json) · [License](LICENSE)

## Reproduce

Use a new checkout with Python 3.12 for the recorded environment. The package also supports Python 3.10 and 3.11. Use the constraints only on 3.12. The CI matrix tests the package with unpinned dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -c constraints-py312.txt -e ".[dev]"
pytest -v
python scripts/audit_e2e.py
```

The following commands access public S3. Allow several GiB of local space and network traffic. The seven experiments use crops. Only the stripe census reads the full PHercParis4 mesh in the benchmark script.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/audit_e2e.py --live-s3
python scripts/run_all_benchmarks.py
python scripts/compare_replay.py
python scripts/check_example.py
python scripts/check_whole.py data_cache/meshes/paris4 geometry-check.tifxyz
python scripts/check_source.py geometry-check.tifxyz
```

The replay replaces the figures and numeric snapshot in the checkout. Run it on a clean branch. The comparison uses the Git HEAD snapshot. Check the differences before running `python scripts/report.py --write` to update the tables, figure hashes and #2923 text. Individual run timings and the two small output surfaces with markers and the local geometry baseline are under `docs/outputs/`. Source paths are in `docs/inputs.json`. Set `SHEETSNAP_CACHE` to use another benchmark cache. For fresh source data use a new cache directory.

## Review a stripe

The [exact local command](docs/issue-2923.md) includes the crop, search radius and sheet thickness used in Experiment 7. The following example uses the full input after downloading the meshes. It reads no CT and writes only a new surface.

```bash
sheetsnap inpaint --mesh data_cache/meshes/paris4 --stripe-width 8 \
  --geometry-only --out stripes.tifxyz
```

A stripe is a horizontal run of exactly the requested width with valid vertices immediately to its left and right, at a start column present in at least 10% of rows. Without `--stripe-width`, the radius-based heuristic also accepts narrow vertical gaps and can fill exterior notches. Inspect the mask before adopting repairs. Add `--vc3d-points markers.vc3d.json` to export changed targets. Use a new output directory for each run.

For CT, select a crop in half-open UV coordinates. All positions, displacements and search distances use level-0 voxels. The volume must be isotropic and in the same frame as the mesh. Provide `--voxel-size-um` for data without reliable physical metadata or a size in the path. The fallback is 7.91 µm. The mesh CLI rejects other pyramid levels to prevent accidental rescaling. `--surface-pred` expects co-registered predictions. `--neighbor` accepts adjacent winding meshes.

```bash
sheetsnap snap --mesh data_cache/meshes/w025 --crop 171,195,151,175 \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
  --radius 10 --out snapped.tifxyz --compare-fig comparison.png
```

Inpainting fixes known points unless `--snap-whole` is requested. `fix-switches` detects geometric outliers and dilates candidate patches, so valid neighbors can also move. Review the original alongside every proposed correction. Whole-grid comparison figures, upsampling and switch detection have size guards. Use small crops for these operations.

## What the experiments measure

* XYZ errors use the published surface as a proxy. Experiments 2, 3, 4 and the controls in 7 erase native coordinates before fitting. Experiments 6 and 7 lack independent physical reference positions. Experiment 7 also compares repairs with an earlier stage of the same export. The local windows and settings are exploratory. No independent expert labels were used.
* CT and m7 scores quantify alignment to inputs. m7 is the stored thresholded prediction divided by 255. Its training overlap is unknown. Image gradients measure texture, which can include artifacts. A jump is an absolute projection of a four-neighbor edge on the normalized average endpoint normal above the stated threshold.
* Profile peak uses Gaussian smoothing along each normal. Smoothed peak also reduces the search radius and smooths displacements across the grid. The unary hybrid keeps the same profile filtering, m7 fusion, prior, valley penalty and neighbor checks as the full hybrid, with the pairwise and spatial displacement penalties disabled.
* Each table rounds values from [the snapshot](docs/benchmark_results.json). The seven figures share contrast within each top row. The bottom panels overlay corresponding surface intersections on one XY slice. Missing vertices are white in input renders. Crop coordinates are [row start, row end, column start, column end] with exclusive upper bounds.

<!-- begin generated results -->
### 1 · PHerc0139 w025

Native crop [171, 195, 151, 175], densified ×2 for snapping.

| Method | Vertex CT | P10 | Mean normal step (vx) | Jumps >3 vx (%) | m7 >0.5 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input | 85.170 | 35.680 | 0.310 | 0.000 | 59.484 |
| Profile peak | 147.421 | 120.490 | 4.217 | 43.108 | 30.964 |
| Smoothed peak | 107.679 | 50.497 | 0.493 | 0.000 | 59.846 |
| CT | 100.457 | 42.988 | 0.332 | 0.000 | 60.118 |
| CT+m7 unary | 100.371 | 38.638 | 0.511 | 1.018 | 98.053 |
| CT+m7 | 92.833 | 35.619 | 0.301 | 0.000 | 91.897 |

Perturbation recovery uses a sinusoidal displacement plus noise with seed 123. The reference is the densified published grid. CT alone increases this error.

| Method | XYZ RMSE (vx) |
| --- | ---: |
| Input | 2.219 |
| Profile peak | 6.009 |
| Smoothed peak | 2.476 |
| CT | 2.364 |
| CT+m7 unary | 2.129 |
| CT+m7 | 1.681 |

![Inspect the rendered surfaces and section](docs/figures/exp1_pherc0139_9um_w025_snap.png)

### 2 · PHerc1447 w058

Native crop [107, 131, 186, 210], densified ×2 for snapping.

| Method | Vertex CT | P10 | Mean normal step (vx) | Jumps >3 vx (%) |
| --- | ---: | ---: | ---: | ---: |
| Input | 100.428 | 47.454 | 0.265 | 0.000 |
| Profile peak | 158.502 | 133.667 | 6.214 | 55.042 |
| Smoothed peak | 109.781 | 55.451 | 0.472 | 0.000 |
| CT | 106.446 | 52.448 | 0.272 | 0.000 |

Separate native holdout of 96 vertices in columns [10, 14) gave XYZ RMSE of 1.5547 vx for the thin plate and 1.5556 vx for CT.

![Inspect the rendered surfaces and section](docs/figures/exp2_pherc1447_8um_w058_snap.png)

### 3 · PHerc1667 w012

Native crop [315, 323, 113, 121], densified ×4 for snapping.

| Method | Vertex CT | P10 | Mean normal step (vx) | Jumps >3 vx (%) |
| --- | ---: | ---: | ---: | ---: |
| Input | 72.565 | 29.225 | 1.702 | 19.335 |
| Profile peak | 140.652 | 49.177 | 7.364 | 62.069 |
| Smoothed peak | 89.740 | 33.832 | 2.047 | 24.200 |
| CT | 94.569 | 33.049 | 1.734 | 20.012 |

Separate native holdout of 16 vertices in columns [3, 5) gave XYZ RMSE of 21.2270 vx for the thin plate and 21.1537 vx for CT.

![Inspect the rendered surfaces and section](docs/figures/exp3_pherc1667_2um_w012_snap.png)

### 4 · Native stripe holdout

On w025 I erased columns [10, 14) of a 24 × 24 native crop before computing any features. All methods repaired the same 96 vertices. No interpolation preceded masking.

| Method | XYZ RMSE (vx) | Normal RMSE (vx) | Mean CT | Mean m7 |
| --- | ---: | ---: | ---: | ---: |
| Harmonic | 9.188 | 4.454 | 70.846 | 0.236 |
| Dist+Straight | 2.313 | 2.273 | 71.281 | 0.343 |
| Thin plate | 2.006 | 1.987 | 71.292 | 0.374 |
| CT | 1.977 | 1.957 | 71.867 | 0.385 |
| CT+m7 unary | 2.255 | 2.237 | 95.146 | 0.958 |
| CT+m7 | 1.862 | 1.841 | 72.455 | 0.441 |

![Inspect the stripe comparison](docs/figures/exp4_pherc0139_9um_stripe_inpaint.png)

### 5 · Hybrid tiling consistency

On the same w025 crop as Experiment 1, nine 23 × 23 tiles start at [0, 12, 24] on both axes. Against a single CT+m7 solve the XYZ RMSE was 0.01239 vx overall and 0.01287 vx on the 184 vertices along overlap midlines. Maximum difference was 0.06194 vx. This measures consistency on one crop.

![Inspect the fusion comparison](docs/figures/exp5_pherc0139_hybrid_m7_fusion.png)

### 6 · Enclosed hole in w025

All methods filled the same 9 missing vertices in crop [123, 147, 61, 85]. Every known coordinate was fixed. The two hybrid variants use m7 as input. The unary variant has the highest CT and m7 agreement here.

| Method | Mean CT | Mean m7 | m7 >0.5 (%) | ROI jumps >3 vx (%) |
| --- | ---: | ---: | ---: | ---: |
| Harmonic | 50.695 | 0.046 | 0.000 | 0.543 |
| Dist+Straight | 52.615 | 0.178 | 22.222 | 0.543 |
| Thin plate | 52.568 | 0.202 | 22.222 | 0.543 |
| CT | 52.597 | 0.203 | 22.222 | 0.543 |
| CT+m7 unary | 96.401 | 0.988 | 100.000 | 0.906 |
| CT+m7 | 53.703 | 0.227 | 22.222 | 0.543 |

![Inspect the enclosed hole](docs/figures/exp6_pherc0139_real_hole_hybrid_repair.png)

### 7 · PHercParis4 and Villa issue #2923

On the 2,376 × 9,268 PHercParis4 grid I found **43 recurring eight-column stripes** with 715,536 flanked cells. The broader radius-12 detector also selects 10,776 other cells.

**Geometry only.** Reading the mesh, running both detectors, bridging only the recurring stripes, writing and checking the result took 42.12 s on one Linux run with two CPU cores. Peak process RSS was 1.49 GiB. All 19,554,616 known XYZ triples remained bit-identical. This run did not load CT.

**Comparison with the June source mesh.** After fitting, I sampled the public flattened intermediate using the UV mapping described by [ate0339-rgb](https://github.com/ate0339-rgb/vesuvius-seamcheck/tree/133390980db2879479f259e8ca47b35d73d6302b/addendum). The map agrees with known vertices to 0.00249 voxels RMS. This measures consistency with the same export family. It cannot independently identify the physical sheet.

Across 715,536 missing vertices, XYZ RMSE to that source was **1.692 voxels for the bridge vs 2.940 for linear interpolation** between the same anchors. The bridge had lower RMSE at 43/43 stripe positions. Its 95th percentile error was 3.203 voxels and its worst error was 40.943 at row 1165, column 5333. No recurring eight-column gaps remained under the same detector. Of 89,378 runs with complete flanks, 114 had mean step length more than 10% from the local median.

**Local CT.** I evaluated the real gap at columns [6406, 6414) in rows [1176, 1200) and columns [6398, 6422). The 192 missing cells span about 162.0 voxels by eight nominal steps. Median flank-to-flank distance was 184.3 voxels. CT refinement moved the thin-plate estimate by 2.558 voxels on average and at most 7.039 voxels. On these 192 cells the cropped bridge had XYZ RMSE 2.682 voxels against the same source. **CT increased it to 5.532**. Cropping changes the boundary conditions. Physical sheet position inside the gap is unknown.

| Method | Mean CT | Median CT | P10 CT | ROI jumps >5 vx (%) |
| --- | ---: | ---: | ---: | ---: |
| Harmonic | 69.378 | 64.920 | 30.533 | 0.000 |
| Dist+Straight | 73.015 | 68.330 | 33.177 | 0.000 |
| Thin plate | 75.553 | 75.146 | 34.416 | 0.000 |
| CT | 85.145 | 87.023 | 46.051 | 0.000 |

**Nearby controls.** I hid eight native columns in each of 24 intact 24 × 24 patches before fitting. CT increased mean brightness in 24/24 patches and reduced XYZ RMSE in **5/24**. Pooled RMSE to the published coordinates went from 2.798 voxels for the geometric bridge to 3.512 for CT across 4,608 held-out vertices. Some windows share context. These are local, correlated controls. A brighter result can be farther from the published geometry.

![PHercParis4 stripe and XY section at z=49742](docs/figures/exp7_phercparis4_2um_issue2923_real_stripe.png)
<!-- end generated results -->

## Implementation boundaries

The [profile model](sheetsnap/ct_profile.py) combines local contrast, a difference of Gaussians, lateral filtering and an air-valley penalty. The [solver](sheetsnap/solver.py) runs damped loopy min-sum for a finite number of iterations. Its banded message update costs O(HWLK) per pass for L labels and band radius K. This gives an approximate grid solution. Subvoxel fitting and Huber reweighting then smooth offsets. Physical scaling applies to selected terms with clipping. The settings differ across scans.

[Inpainting](sheetsnap/repair.py) uses discrete first and second differences with a mixed curvature term. Large components use overlapping solves. Tangent matching is soft. [Neighbor checks](sheetsnap/intersections.py) reject transverse vertex trajectories through valid supplied triangles after local refinement and after blending. The test skips coplanar and degenerate triangles. It cannot exclude intersecting faces, self-intersections, an incorrect starting bridge or an unmodeled neighboring sheet.

[Volume I/O](sheetsnap/omezarr.py) supports numeric 3D ZYX Zarr v2 and regular v3 arrays with supported byte and compression codecs. Unsupported filters or codec pipelines fail explicitly. HTTP 404 uses the array fill value for missing chunks. Access denials and malformed chunks fail. Each source and array header gets a separate cache. The default disk write limit is 4 GiB per namespace per reader, with no automatic cleanup. Concurrent processes can exceed it. Use immutable sources or a fresh cache for changed content.

Whole-grid arrays still scale with cell count. A 96 × 96 UV tile can intersect hundreds of CT chunks. The decoded chunk limit excludes sampling buffers, worker results, sparse systems and whole-grid accumulators. The recorded geometry measurement does not establish a memory, download or runtime bound for a whole-scroll CT job. No full-scroll CT timing is claimed.

## Villa compatibility

Checks target [ScrollPrize/villa at 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). [The native harness](scripts/check_native.sh) builds selected upstream translation units. On Linux use a C++20 compiler with Ceres, Eigen, OpenCV core and imgproc, glog and nlohmann-json development headers. Run from the repository root after the benchmarks.

```bash
git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa.git ../villa
git -C ../villa sparse-checkout set volume-cartographer/core vc_reader vc_object_store
git -C ../villa checkout 54e1f07ad8097953035351f4b1db834ee1d59c99
bash scripts/check_native.sh ../villa --real
```

* The metadata parser and PointCollections v1 load/save checks cover the two sets of markers and their metadata. The harness does not run the complete VC3D application. `vc_reader` accepts finite nonnegative coordinates, including the origin. Some QuadSurface paths additionally require positive Z. Surface area counts individual triangles using the upper-left to lower-right diagonal and positive Z.
* The [mesh reader](sheetsnap/tifxyz_io.py) requires positive finite XY scales. LZW coordinates and masks use Pillow’s libtiff decoder. Page zero of a uint8 grayscale mask uses all-nonzero integer blocks. Full-grid saves retain hidden XYZ and mask pages. Crops retain the relevant first-page blocks and omit auxiliary render pages with unknown spatial mappings. Upsampling a masked mesh is rejected. Output metadata gets a new UUID.
* [Dist+Straight](sheetsnap/baselines.py) uses the Villa distance and straightness residuals, ROI upper-median spacing, a direct harmonic seed and a SciPy trust-region solver with an analytic Jacobian. Native Villa uses diffusion, harmonic relaxation and Ceres. On the enclosed nine-cell gap the largest difference was 0.0092 vx rounded up. Native Villa skips border components. The Python comparison explicitly fits those stripes. Solver termination details are included in the snapshot.

## Provenance

Shubham Rana · [MIT code license](LICENSE). CT data, meshes and predictions come from the [Vesuvius Challenge](https://scrollprize.org/) Open Data bucket. Source data and derivative examples follow [the applicable data terms](https://scrollprize.org/data#licenses), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless otherwise specified. AI coding tools assisted with implementation, testing and writing. A fresh local S3 replay reproduced the benchmark JSON and seven PNGs byte-for-byte. Other platforms may differ slightly. See [verification notes](docs/verification.md) for run conditions and outstanding checks.

**Scan citation.** Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge.
