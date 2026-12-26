"""Generate the numeric report and issue text, or verify the published copies."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"
START = "<!-- begin generated results -->"
END = "<!-- end generated results -->"
REPO = "https://github.com/Ranashubham19/vesuvius-sheetsnap"


def table(headings, rows):
    lines = ["| " + " | ".join(map(str, row)) + " |" for row in
             [headings, ["---"] + ["---:"]*(len(headings)-1), *rows]]
    return "\n".join(lines)


def metrics(info, columns):
    return table(["Method", *columns], [[name, *[f"{m[key]:.3f}" for key in columns.values()]]
                                      for name, m in info["methods"].items()])


def paris(info, whole, version):
    source = json.loads((DOC/"source_comparison.json").read_text(encoding='utf-8'))
    bridge, chord, spacing = source["bridge"], source["chord"], source["spacing"]
    per_stripe = source["per_stripe"]
    assert source["known"]["n"] == whole["known"]
    assert source["remaining_recurring"] == 0
    assert [r["start"] for r in per_stripe] == info["starts"]
    assert bridge["n"] == chord["n"] == info["stripe_cells"] == 8 * spacing["runs"]
    for method in ("bridge", "chord"):
        n = sum(r[method]["n"] for r in per_stripe)
        assert n == info["stripe_cells"]
        assert math.isclose(source[method]["rms"]**2,
                            sum(r[method]["n"] * r[method]["rms"]**2 for r in per_stripe)/n)
    wins = sum(r["bridge"]["rms"] < r["chord"]["rms"] for r in per_stripe)
    assert source["crop_bridge"]["n"] == source["crop_ct"]["n"] == info["filled"]
    comparison = json.loads((DOC/"evaluation/stripes.json").read_text(encoding='utf-8'))
    matched = comparison["matched"]
    both = matched["stats"]
    declined = matched["bridge_on_abstentions"]
    assert matched["common_vertices"] + declined["n"] == bridge["n"]
    ink = json.loads((DOC/"evaluation/ink.json").read_text(encoding='utf-8'))
    paired = ink["matched"]
    controls = info["controls"]
    assert len(controls) == 24 and all(row["n"] == 192 for row in controls)
    assert whole["shape"] == info["shape"] and info["stripe_cells"] == whole["filled"]
    assert whole["known_coordinates_bit_identical"] and not whole["ct_sampled"]
    assert all(row["converged"] for row in info["dist_straight"])
    b, c = [math.sqrt(sum(r[k+"_rmse"]**2 for r in controls)/len(controls)) for k in ["bridge", "ct"]]
    improved = sum(r["ct_rmse"] < r["bridge_rmse"] for r in controls)
    brighter = sum(r["ct_brightness"] > r["bridge_brightness"] for r in controls)
    scores = metrics(info, {"Mean CT": "ct_mean", "Median CT": "ct_median", "P10 CT": "ct_p10",
                            "ROI jumps >5 vx (%)": "jump_pct"})
    return f"""[apoorvdarshan](https://github.com/ScrollPrize/villa/issues/2923#issuecomment-7584911042) reported the problem and a linear workaround. On the {info['shape'][0]:,} × {info['shape'][1]:,} PHercParis4 grid I reproduced [Tommy1er's count](https://github.com/ScrollPrize/villa/issues/2923#issuecomment-7593458983) of **{len(info['starts'])} recurring eight-column stripes** with {info['stripe_cells']:,} flanked cells. The broader radius-12 detector also selects {whole['additional_general_targets']:,} other cells.

**Geometry only.** Reading the mesh, running both detectors, bridging only the recurring stripes, writing and checking the result took {whole['total_s']:.2f} s on one Linux run with two CPU cores. Peak process RSS was {whole['peak_rss_kib_linux']/2**20:.2f} GiB. All {whole['known']:,} known XYZ triples remained bit-identical. This run did not load CT.

**Comparison with the June source mesh.** [ate0339-rgb demonstrated a source-based repair](https://github.com/ScrollPrize/villa/issues/2923#issuecomment-7706878231) preserving the June UV grid. Prefer a verified parent mapping when available. This benchmark tests a fallback using only the exported mesh. After fitting, I sampled the public flattened intermediate using the UV mapping described by [ate0339-rgb](https://github.com/ate0339-rgb/vesuvius-seamcheck/tree/133390980db2879479f259e8ca47b35d73d6302b/addendum). The map agrees with known vertices to {source['known']['rms']:.5f} voxels RMS. This measures consistency with the same export family. It cannot independently identify the physical sheet.

Across {bridge['n']:,} missing vertices, XYZ RMSE to that source was **{bridge['rms']:.3f} voxels for the bridge vs {chord['rms']:.3f} for linear interpolation** between the same anchors. The bridge had lower RMSE at {wins}/{len(per_stripe)} stripe positions. Its 95th percentile error was {bridge['p95']:.3f} voxels and its worst error was {bridge['maximum']:.3f} at row {source['worst_bridge_rc'][0]}, column {source['worst_bridge_rc'][1]}. No recurring eight-column gaps remained under the same detector. Of {spacing['complete']:,} runs with complete flanks, {spacing['outside_10pct']:,} had mean step length more than 10% from the local median.

**Direct comparison with [Villa PR #3120](https://github.com/ScrollPrize/villa/pull/3120).** I ran its default array repair at `{matched['commit'][:10]}`. On the {matched['common_vertices']:,} recurring vertices both filled, XYZ RMSE to the same source was {both['SheetSnap']['rms']:.3f} voxels for SheetSnap and {both['villa_pr3120']['rms']:.3f} for the PR. The PR left {declined['n']:,} vertices unfilled. SheetSnap's RMSE there was **{declined['rms']:.3f} voxels**. Review those runs first. The [review list and replay instructions]({REPO}/blob/v{version}/docs/evaluation/README.md) include both outcomes.

**Ink prediction replay.** In {ink['matched_count']} nearby masked windows with full support from both methods, mean absolute error against the published 0–255 scores was {paired['bridge']['mae']:.3f} for the bridge, {paired['villa_pr3120']['mae']:.3f} for the PR and {paired['linear']['mae']:.3f} for a line. The PR reproduced more pixels exactly ({paired['villa_pr3120']['exact_fraction']:.2%} vs {paired['bridge']['exact_fraction']:.2%}). This checks projection of existing predictions. It does not establish new readings or validate ink inside the real gaps.

**Local CT.** I evaluated the real gap at columns [6406, 6414) in rows [1176, 1200) and columns [6398, 6422). The {info['filled']} missing cells occupy eight columns per row. There are nine intervals between the two valid flanks. Their median 3D separation was {info['flank_distance_vx']:.1f} voxels. CT refinement moved the thin-plate estimate by {info['ct_shift_mean_vx']:.3f} voxels on average and at most {info['ct_shift_max_vx']:.3f} voxels. On these {info['filled']} cells the cropped bridge had XYZ RMSE {source['crop_bridge']['rms']:.3f} voxels against the same source. **CT increased it to {source['crop_ct']['rms']:.3f}**. Cropping changes the boundary conditions. Physical sheet position inside the gap is unknown.

{scores}

**Nearby controls.** I hid eight native columns in each of {len(controls)} intact 24 × 24 patches before fitting. CT increased mean brightness in {brighter}/{len(controls)} patches and reduced XYZ RMSE in **{improved}/{len(controls)}**. Pooled RMSE to the published coordinates went from {b:.3f} voxels for the geometric bridge to {c:.3f} for CT across {sum(r['n'] for r in controls):,} held-out vertices. Some windows share context. These are local, correlated controls. A brighter result can be farther from the published geometry."""


def render(data):
    rows = data["experiments"]
    one, two, three, four, five, six, seven = rows
    whole = json.loads((DOC/"whole_geometry.json").read_text(encoding='utf-8'))
    sections = []
    for i, (name, info) in enumerate(zip(["PHerc0139 w025", "PHerc1447 w058", "PHerc1667 w012"],
                                         [one, two, three]), 1):
        sections.append(f"### {i} · {name}\n\nNative crop {info['roi']}, densified ×{info['densify']} for snapping.")
        cols = {"Vertex CT": "vertex_mean_ct", "P10": "vertex_p10_ct",
                "Mean normal step (vx)": "mean_normal_step_vx", "Jumps >3 vx (%)": "jump_edge_pct"}
        if i == 1:
            cols["m7 >0.5 (%)"] = "m7_over_half_pct"
        sections.append(metrics(info, cols))
        if i == 1:
            sections.append("Perturbation recovery uses a sinusoidal displacement plus noise with seed 123. "
                            "The reference is the densified published grid. CT alone increases this error.")
            sections.append(table(["Method", "XYZ RMSE (vx)"],
                                  [[k, f"{v:.3f}"] for k, v in info["perturbation_rmse_vx"].items()]))
        else:
            h = info["holdout"]
            sections.append(f"Separate native holdout of {h['n']} vertices in columns [{h['hidden_columns'][0]}, {h['hidden_columns'][1]}) "
                            f"gave XYZ RMSE of {h['bridge_rmse']:.4f} vx for the thin plate and {h['ct_rmse']:.4f} vx for CT.")
        sections.append(f"![Inspect the rendered surfaces and section]({info['figure']})")
    sections.append(f"### 4 · Native stripe holdout\n\nOn w025 I erased columns [10, 14) of a 24 × 24 native crop before computing any features. All methods repaired the same {four['filled']} vertices. No interpolation preceded masking.")
    sections.append(metrics(four, {"XYZ RMSE (vx)": "rmse_vx", "Normal RMSE (vx)": "normal_rmse_vx",
                                   "Mean CT": "ct_mean", "Mean m7": "m7_mean"}))
    sections.append(f"![Inspect the stripe comparison]({four['figure']})")
    sections.append(f"### 5 · Hybrid tiling consistency\n\nOn the same w025 crop as Experiment 1, nine 23 × 23 tiles start at {five['starts']} on both axes. Against a single CT+m7 solve the XYZ RMSE was {five['all_rmse_vx']:.5f} vx overall and {five['seam_rmse_vx']:.5f} vx on the {five['seam_n']} vertices along overlap midlines. Maximum difference was {five['max_vx']:.5f} vx. This measures consistency on one crop.\n\n![Inspect the fusion comparison]({five['figure']})")
    sections.append(f"### 6 · Enclosed hole in w025\n\nAll methods filled the same {six['filled']} missing vertices in crop {six['roi']}. Every known coordinate was fixed. The two hybrid variants use m7 as input. The unary variant has the highest CT and m7 agreement here.")
    sections.append(metrics(six, {"Mean CT": "ct_mean", "Mean m7": "m7_mean",
                                  "m7 >0.5 (%)": "m7_over_half_pct", "ROI jumps >3 vx (%)": "jump_pct"}))
    sections.append(f"![Inspect the enclosed hole]({six['figure']})")
    sections.append("### 7 · PHercParis4 and Villa issue #2923")
    summary = paris(seven, whole, data["version"])
    sections += [summary, f"![PHercParis4 stripe and XY section at z={seven['z_slice']}]({seven['figure']})"]
    tag = "v" + data["version"]
    url = REPO + "/blob/" + tag
    issue = f"""**Correction and updated measurements · [SheetSnap {tag}]({REPO}/releases/tag/{tag})**

My earlier comment overstated the evidence. The geometric bridge penalizes curvature without imposing exact endpoint tangents. I also described a local solve with a whole-grid command. The command below reproduces the local settings. A single CT section or a low jump rate cannot establish winding identity.

{summary}

In v0.5.0, `fix-switches` defaults to review with unchanged coordinates. Earlier versions could smooth a jump while leaving vertices on the wrong winding.

Dist+Straight uses SciPy and allows border stripes. I compiled Villa's upstream inpaint implementation separately and verified that it skips this border stripe.

![Shared contrast and XY section at z={seven['z_slice']}](https://raw.githubusercontent.com/Ranashubham19/vesuvius-sheetsnap/{tag}/{seven['figure']})

```bash
pip install git+{REPO}.git@{tag}
python - <<'PYTHON'
from sheetsnap import fetch_s3_tifxyz
fetch_s3_tifxyz("{json.loads((DOC/'inputs.json').read_text(encoding='utf-8'))['meshes']['paris4']}", "paris4")
PYTHON
sheetsnap inpaint --mesh paris4 --crop 1176,1200,6398,6422 \\
  --volume {json.loads((DOC/'inputs.json').read_text(encoding='utf-8'))['bucket']}/{json.loads((DOC/'inputs.json').read_text(encoding='utf-8'))['volumes']['paris4']} \\
  --stripe-width 8 --max-hole-radius 8 --radius 16 --sheet-thickness-um 60 \\
  --out repaired.tifxyz --vc3d-points stripe.vc3d.json
```

[Methods and limitations]({url}/README.md) · [Measurements and controls]({url}/docs/benchmark_results.json) · [Geometry run]({url}/docs/whole_geometry.json) · [Source comparison by stripe]({url}/docs/source_comparison.json)

AI coding tools assisted with implementation and verification. Data come from Vesuvius Challenge Open Data.
"""
    return "\n\n".join(sections), issue


def sync(write=False):
    data = json.loads((DOC/"benchmark_results.json").read_text(encoding='utf-8'))
    tables, issue = render(data)
    readme = ROOT/"README.md"
    before, existing = readme.read_text(encoding='utf-8').split(START)
    _, after = existing.split(END)
    pngs = {row["figure"] for row in data["experiments"]}
    assert len(pngs) == 7 and pngs == {p.relative_to(ROOT).as_posix() for p in (DOC/"figures").glob("*.png")}
    manifest = {}
    for rel in sorted(pngs):
        with Image.open(ROOT/rel) as img:
            assert img.format == "PNG" and min(img.size) >= 1000
            img.verify()
        manifest[rel] = hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
    for path, text in [(readme, before+START+"\n"+tables+"\n"+END+after),
                       (DOC/"issue-2923.md", issue),
                       (DOC/"figures.sha256.json", json.dumps(manifest, indent=2)+"\n")]:
        if write:
            path.write_text(text, encoding="utf-8")
        elif path.read_text(encoding='utf-8') != text:
            raise ValueError(f"Report drift in {path}. Inspect results before regenerating.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    sync(parser.parse_args().write)
