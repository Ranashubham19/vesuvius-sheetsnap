# Reviewing the June PHercParis4 export

For the June 23 grid, prefer a verified mapping to the [flattened parent](https://github.com/ScrollPrize/villa/issues/2923#issuecomment-7706878231) when available. The reporter also describes a [later export](https://github.com/ScrollPrize/villa/issues/2923). Check UV compatibility before moving annotations. The fallback tested here uses the June export alone during fitting.

## Inspect the proposed coordinates

From a [v0.5.0 checkout](https://github.com/Ranashubham19/vesuvius-sheetsnap/tree/v0.5.0) with the package installed, run these commands in the repository root. Allow space for the source and output. The [release](https://github.com/Ranashubham19/vesuvius-sheetsnap/releases/tag/v0.5.0) also has review crops and markers for inspection without a full mesh.

```bash
python - <<'PY'
import json
from sheetsnap import fetch_s3_tifxyz
fetch_s3_tifxyz(json.load(open('docs/inputs.json'))['meshes']['paris4'], 'june-input')
PY
curl -fL https://github.com/Ranashubham19/vesuvius-sheetsnap/releases/download/v0.5.0/june-bridge.npz -o june-bridge.npz
python scripts/june_review.py june-input june-bridge.npz --out review.tifxyz
```

The loader checks hashes for the input and the compressed array of proposed XYZ triples in row-major target order. It writes a new surface. **Default review applies 714,016 proposals** and leaves 190 runs open where [Villa PR #3120](https://github.com/ScrollPrize/villa/pull/3120) declined to fill. Locate these in [deferred.csv](deferred.csv) using zero-based rows and half-open column ranges. The review ZIP has 1,520 markers at the proposed coordinates in level-0 scan voxels. Inspect continuity across adjacent CT slices. Agreement about where to fill does not imply agreement on the physical sheet.

To see the **full 715,536-vertex benchmark** run the same command with `--include-deferred` and a new output name. The general `sheetsnap inpaint --geometry-only` command has no PR-based filter. The review list applies only to this June mesh.

## Geometric comparison

Both the Python array function from PR #3120 and SheetSnap received the same unfilled mesh. The comparison uses the PR defaults, including its rejection rules. The PR filled 718,240 vertices overall, including gaps outside the 43 recurring positions. The table uses only the recurring gaps. All 89,442 runs had three valid samples per side. Two additional row-wise cubic Hermite baselines use two- or three-point endpoint derivatives, with nine intervals between anchors. We round proposals to float32 before measuring XYZ distances. The [earlier linear calculation](../source_comparison.json) retained float64. See [the reference mapping](../verification.md) and [all results by stripe](stripes.json).

| Evaluated positions | Count | XYZ RMSE to June parent, voxels |
|---|---:|---|
| All recurring gaps | 715,536 | Bridge 1.692, linear 2.940, two-point cubic 2.032, three-point cubic 2.032 |
| Filled by both | 714,016 | Bridge 1.653, PR 1.970, linear 2.839 |
| PR declined | 1,520 | Bridge 7.987, maximum 27.041 |

The bridge had lower RMSE on the shared positions in each of the 43 stripes. The larger errors on excluded runs are a reason to review those proposals individually. These are correlated positions from one mesh with a shared-source reference. The worst bridge error anywhere in the recurring gaps was 40.943 voxels, so the review list misses some large deviations.

## What changes in the ink projection?

![First, middle and last stripe before and after projection with matched control statistics](replay.png)

[Seamcheck's projection](https://github.com/ate0339-rgb/vesuvius-seamcheck/tree/133390980db2879479f259e8ca47b35d73d6302b/addendum) samples the existing L2 3D ink prediction. In shard 46, rows [5888, 6016), each real gap has a 40-pixel core. Across the 43 cores, the published image had 0 nonzero values and the full bridge projection had 220,160. Background scores can also be nonzero. **This measures coverage only.** No letters or additional readable text have been established.

For controls we displaced the native start by −20 and +20 columns from each gap. On intact 28 × 32 windows starting at row 1177, we erased columns [12, 20) across all rows before solving. We compared the projected cores with the published 2D scores, on a 0–255 scale. The intact control checks replay fidelity. Two PR windows at starts 7050 and 8122 lacked full support. [Input checksums and per-window measurements](ink.json) include both.

| Support | Pixels | Mean absolute error |
|---|---:|---|
| All 86 windows | 440,320 | Intact 0.0015, bridge 1.199, linear 1.692 |
| 84 shared windows | 430,080 | Bridge 1.224, PR 1.234, linear 1.674 |

The bridge had lower mean absolute error than the PR on only 39 of 84 shared windows. The PR matched more scores exactly (92.91% vs 92.42%) and had fewer errors above 16 units (7,399 vs 7,810). The two approaches give similar average results here. The scores come from a model and these windows cover only one row band.

## Switch detection on natural traces

The [SwitchBench-natural v1 kit](https://github.com/colinrobinson-labs/scroll-audits/tree/db465df24eaba9372f106f81aaba27579e13307c) scored 237 public patches with 1,804,696 valid vertices. Flags used patch geometry alone. We used the kit's 1 mm match radius, 0.5 mm false-alarm deduplication and cap of three confirmed events per patch for recall. See [scores, settings and intervals](switchbench.json). This is exploratory evaluation on public data. No blind test or leaderboard submission is implied.

| Review list | Markers | Events detected | Abrupt | Gradual | False alarms per 100 mm |
|---|---:|---:|---:|---:|---:|
| Raw | 283,754 | 183/213 | 87/89 | 94/122 | 83.331 |
| Priority | 2,198 | 38/213 | 31/89 | 6/122 | 1.164 |
| Random subset of raw | 2,198 | 27/213 | 20/89 | 6/122 | 1.998 |

Two events fall outside the two listed strata. The optional shortlist keeps steps of at least half the median grid spacing supported by adjacent scan lines, then suppresses nearby duplicates. The random comparison is one draw with seed 20261226, matching the number selected per patch. It was added after looking at the shortlist. **Both short lists miss most gradual switches.** Use the raw mask for broader inspection. Neither score measures how well editing would repair a switch.

## Reproduce the additional comparisons

First follow the [main replay](../../README.md#reproduce) through `check_source.py`. Use Python 3.12 and the same checkout. The commands below fetch external code. Review it before running. The scripts check the PR file hash, repository revisions and tracked changes to the relevant external modules. Save new results outside the tracked snapshots.

```bash
work=$(mktemp -d)
git init -q "$work/villa"
git -C "$work/villa" remote add origin https://github.com/ScrollPrize/villa.git
git -C "$work/villa" fetch --depth=1 --filter=blob:none origin beae556abbed2cfef86d4954eeef830610ce3239
git -C "$work/villa" show FETCH_HEAD:vesuvius/src/vesuvius/tifxyz/stripe_repair.py > "$work/pr.py"
python scripts/compare_stripes.py geometry-check.tifxyz "$work/pr.py" "$work/review" > "$work/stripes.json"
python scripts/june_review.py data_cache/meshes/paris4 "$work/bridge.npz" --build-from geometry-check.tifxyz
git clone https://github.com/ate0339-rgb/vesuvius-seamcheck.git "$work/seamcheck"
git -C "$work/seamcheck" checkout 133390980db2879479f259e8ca47b35d73d6302b
python -m pip install -c constraints-py312.txt -r "$work/seamcheck/requirements.txt" imagecodecs==2025.3.30 requests==2.34.2
PYTHONPATH="$work/seamcheck" python scripts/check_ink.py geometry-check.tifxyz "$work/pr.py" "$work/cache" "$work/ink.json" "$work/frames.npz"
python scripts/plot_review.py "$work/frames.npz" "$work/ink.json" "$work/replay.png"
git clone https://github.com/colinrobinson-labs/scroll-audits.git "$work/kit"
git -C "$work/kit" checkout db465df24eaba9372f106f81aaba27579e13307c
python -m pip install -c constraints-py312.txt huggingface_hub==2.8.0
(cd "$work/kit" && python -m tools.switchbench_kit fetch --corpus results/switchbench_natural_v1_events.json --out "$work/patches")
python scripts/check_switchbench.py "$work/kit" "$work/patches" "$work/sb"
```

Compare the three result files with this folder. The generated NPZ uses float32 coordinates and compression. Compare decoded arrays across platforms. Only the published file hash is accepted by the release loader. Input attribution and data terms appear in the [project README](../../README.md#provenance).
