**Correction and updated measurements · [SheetSnap v0.5.0](https://github.com/Ranashubham19/vesuvius-sheetsnap/releases/tag/v0.5.0)**

My earlier comment overstated the evidence. The geometric bridge penalizes curvature without imposing exact endpoint tangents. I also described a local solve with a whole-grid command. The command below reproduces the local settings. A single CT section or a low jump rate cannot establish winding identity.

[apoorvdarshan](https://github.com/ScrollPrize/villa/issues/2923#issuecomment-7584911042) reported the problem and a linear workaround. On the 2,376 × 9,268 PHercParis4 grid I reproduced [Tommy1er's count](https://github.com/ScrollPrize/villa/issues/2923#issuecomment-7593458983) of **43 recurring eight-column stripes** with 715,536 flanked cells. The broader radius-12 detector also selects 10,776 other cells.

**Geometry only.** Reading the mesh, running both detectors, bridging only the recurring stripes, writing and checking the result took 54.03 s on one Linux run with two CPU cores. Peak process RSS was 1.48 GiB. All 19,554,616 known XYZ triples remained bit-identical. This run did not load CT.

**Comparison with the June source mesh.** [ate0339-rgb demonstrated a source-based repair](https://github.com/ScrollPrize/villa/issues/2923#issuecomment-7706878231) preserving the June UV grid. Prefer a verified parent mapping when available. This benchmark tests a fallback using only the exported mesh. After fitting, I sampled the public flattened intermediate using the UV mapping described by [ate0339-rgb](https://github.com/ate0339-rgb/vesuvius-seamcheck/tree/133390980db2879479f259e8ca47b35d73d6302b/addendum). The map agrees with known vertices to 0.00249 voxels RMS. This measures consistency with the same export family. It cannot independently identify the physical sheet.

Across 715,536 missing vertices, XYZ RMSE to that source was **1.692 voxels for the bridge vs 2.940 for linear interpolation** between the same anchors. The bridge had lower RMSE at 43/43 stripe positions. Its 95th percentile error was 3.203 voxels and its worst error was 40.943 at row 1165, column 5333. No recurring eight-column gaps remained under the same detector. Of 89,378 runs with complete flanks, 114 had mean step length more than 10% from the local median.

**Direct comparison with [Villa PR #3120](https://github.com/ScrollPrize/villa/pull/3120).** I ran its default array repair at `beae556abb`. On the 714,016 recurring vertices both filled, XYZ RMSE to the same source was 1.653 voxels for SheetSnap and 1.970 for the PR. The PR left 1,520 vertices unfilled. SheetSnap's RMSE there was **7.987 voxels**. Review those runs first. The [review list and replay instructions](https://github.com/Ranashubham19/vesuvius-sheetsnap/blob/v0.5.0/docs/evaluation/README.md) include both outcomes.

**Ink prediction replay.** In 84 nearby masked windows with full support from both methods, mean absolute error against the published 0–255 scores was 1.224 for the bridge, 1.234 for the PR and 1.674 for a line. The PR reproduced more pixels exactly (92.91% vs 92.42%). This checks projection of existing predictions. It does not establish new readings or validate ink inside the real gaps.

**Local CT.** I evaluated the real gap at columns [6406, 6414) in rows [1176, 1200) and columns [6398, 6422). The 192 missing cells occupy eight columns per row. There are nine intervals between the two valid flanks. Their median 3D separation was 184.3 voxels. CT refinement moved the thin-plate estimate by 2.558 voxels on average and at most 7.039 voxels. On these 192 cells the cropped bridge had XYZ RMSE 2.682 voxels against the same source. **CT increased it to 5.532**. Cropping changes the boundary conditions. Physical sheet position inside the gap is unknown.

| Method | Mean CT | Median CT | P10 CT | ROI jumps >5 vx (%) |
| --- | ---: | ---: | ---: | ---: |
| Harmonic | 69.378 | 64.920 | 30.533 | 0.000 |
| Dist+Straight | 73.015 | 68.330 | 33.177 | 0.000 |
| Thin plate | 75.553 | 75.146 | 34.416 | 0.000 |
| CT | 85.145 | 87.023 | 46.051 | 0.000 |

**Nearby controls.** I hid eight native columns in each of 24 intact 24 × 24 patches before fitting. CT increased mean brightness in 24/24 patches and reduced XYZ RMSE in **5/24**. Pooled RMSE to the published coordinates went from 2.798 voxels for the geometric bridge to 3.512 for CT across 4,608 held-out vertices. Some windows share context. These are local, correlated controls. A brighter result can be farther from the published geometry.

In v0.5.0, `fix-switches` defaults to review with unchanged coordinates. Earlier versions could smooth a jump while leaving vertices on the wrong winding.

Dist+Straight uses SciPy and allows border stripes. I compiled Villa's upstream inpaint implementation separately and verified that it skips this border stripe.

![Shared contrast and XY section at z=49742](https://raw.githubusercontent.com/Ranashubham19/vesuvius-sheetsnap/v0.5.0/docs/figures/exp7_phercparis4_2um_issue2923_real_stripe.png)

```bash
pip install git+https://github.com/Ranashubham19/vesuvius-sheetsnap.git@v0.5.0
python - <<'PYTHON'
from sheetsnap import fetch_s3_tifxyz
fetch_s3_tifxyz("PHercParis4/segments/20260623143441-w038-045/mesh/20260623143441-on-20260411134726-2.4um.tifxyz", "paris4")
PYTHON
sheetsnap inpaint --mesh paris4 --crop 1176,1200,6398,6422 \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr \
  --stripe-width 8 --max-hole-radius 8 --radius 16 --sheet-thickness-um 60 \
  --out repaired.tifxyz --vc3d-points stripe.vc3d.json
```

[Methods and limitations](https://github.com/Ranashubham19/vesuvius-sheetsnap/blob/v0.5.0/README.md) · [Measurements and controls](https://github.com/Ranashubham19/vesuvius-sheetsnap/blob/v0.5.0/docs/benchmark_results.json) · [Geometry run](https://github.com/Ranashubham19/vesuvius-sheetsnap/blob/v0.5.0/docs/whole_geometry.json) · [Source comparison by stripe](https://github.com/Ranashubham19/vesuvius-sheetsnap/blob/v0.5.0/docs/source_comparison.json)

AI coding tools assisted with implementation and verification. Data come from Vesuvius Challenge Open Data.
