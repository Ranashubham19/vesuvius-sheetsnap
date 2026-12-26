# Validation record

The sub-grid spacing is in voxels of the selected level-0 scan. Published surface coordinates are proxy references. A measured error to those coordinates is distinct from error to the physical sheet.

## What is checked

* The package tests include degenerate distance and straightness residuals, directional derivatives, held-out coordinate independence, a sparse plane crossing, malformed masks, a two-page mask round trip and source-isolated chunk reads.
* The audit regenerates the README results region and the issue text in memory, compares them character-for-character with the files and verifies the seven PNG checksums. It checks the local issue text. It does not fetch or modify GitHub comments.
* The live audit runs three CLI workflows. Its switch fixture adds 9 voxels along the estimated normals of a 4 × 4 island. The test measures reconstruction error and changes outside the synthetic island. A missing diagonal anchor blocks the first proposal. A second injection one column to the left has valid support. Even there, the optional proposal changes 36 known vertices outside the injection. Default review preserves coordinates.
* The replay checker uses relative tolerance 1e-5 or absolute tolerance 1e-4 on floats. For the Dist+Straight rendered CT 10th percentile the absolute tolerance is 0.0005 intensity units. On Ubuntu, Experiment 4 yielded 35.701424 versus the recorded 35.700947. This allowance applies only to that rendered statistic. It checks the convergence flag but permits finite differences in iteration count, termination code and optimality. The snapshot identifies the source meshes by SHA-256. CT and m7 come from the versioned paths in [inputs.json](inputs.json).
* Native integration checks use Villa commit 54e1f07ad8097953035351f4b1db834ee1d59c99. They cover the metadata parser, point collections and inpaint routine. TIFF pixels are tested with Python fixtures. The full Villa application and interactive mask editor have not been tested.
* The Linux whole-grid run uses a 2-core quota and an 8 GiB memory limit. The process peak comes from getrusage. Reported wall time includes both detectors and output verification. Host speed and cache state affect timing.

## CPU settings for the seven-experiment replay

The Linux x86-64 replay in CI uses Python 3.12 and the constrained wheels. For an AVX-capable host with these wheels, run the following **before** starting the benchmark process to match the CI math kernels.

```bash
export OPENBLAS_CORETYPE=Sandybridge
export NPY_DISABLE_CPU_FEATURES=AVX512_SPR,AVX512_ICL,X86_V4
```

[An unpinned run](https://github.com/Ranashubham19/vesuvius-sheetsnap/actions/runs/51968908660) failed on the Experiment 7 Dist+Straight vertex CT P10. I reproduced 33.177429 versus the recorded 33.176937 on the same cached data by varying CPU dispatch. Both solves converged after 234 evaluations. The second of the two CT samples interpolated for P10 moved by one float32 step in Y (0.000977 voxels). In a separate kernel configuration even the median changed from 68.330 to 68.336. Use the full-precision comparison. The committed measurements and comparison tolerances are unchanged. The package test matrix uses default CPU dispatch.

## Additional evaluations

The [comparison instructions](evaluation/README.md) cover the pinned Villa PR, the score projection and the labeled SwitchBench diagnostic. The package tests check their saved totals. Reproducing the measurements requires the external code and data listed there.

## Checking the June export

The Vesuvius Challenge PHercParis4 flattened intermediate and original surface share a source. This is a post hoc check of geometry against the export, with a mapping from [ate0339-rgb’s analysis in Villa #2923](https://github.com/ate0339-rgb/vesuvius-seamcheck/tree/133390980db2879479f259e8ca47b35d73d6302b/addendum). The parent grid is downloaded only by the comparison script after fitting. File hashes, per-stripe distances and outliers are in [source_comparison.json](source_comparison.json).

For each native index i on an axis of parent length N, sample at N − 2 − clip((i + 0.5)/4 − 0.5, 0, N − 3). The script uses bilinear interpolation and multiplies XYZ by four. It checks all 19,554,616 known vertices first. For each missing run it compares the saved full-grid bridge and a straight line between the same flanking anchors. XYZ RMSE is the square root of the mean squared Euclidean distance across vertices. Each spacing ratio divides the mean of the nine steps across the gap by the median of four original steps on each side. Of 89,442 runs, 64 lack enough valid flank steps and are excluded only from the spacing statistic. The crop comparison uses its own saved bridge with local boundary conditions.

## Boundaries of the evidence

The nearby PHercParis4 crops were chosen around the reported gap. They overlap in context and do not constitute independent scrolls. There are no expert winding labels or independent labels for the two real gaps. The Experiments 1 and 5 results share a single crop. CT and m7 are inputs in some comparisons. Scoring against them measures alignment. The CT repair checks cover only the requested crops. The geometric run verifies every known coordinate across the full grid. No complete CT-guided traversal of the 22-million-cell mesh has been measured.
