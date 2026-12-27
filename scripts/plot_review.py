"""Recreate the paired score images and error comparison from check_ink.py."""

import argparse
import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def draw(frames, scores, out):
    with np.load(frames, allow_pickle=False) as data:
        images, starts = data["images"], data["starts"]
    result = json.loads(scores.read_text(encoding='utf-8'))
    assert starts.tolist() == [s["start"] for s in result["real"]]
    assert images.shape == (43, 2, result["rows"], 180)
    for pair, entry in zip(images, result["real"]):
        for i, key in enumerate(("before_nonzero", "after_nonzero")):
            assert np.count_nonzero(pair[i, :, 70:110]) == entry[key]
    ink, sub, accent = "#102c40", "#415e70", "#007469"
    fig = plt.figure(figsize=(10.8, 8.55), facecolor="white")

    def label(x, y, s, size=11, color=sub, weight="normal", **kw):
        fig.text(x, y, s, fontsize=size, color=color, weight=weight, va="center", **kw)

    label(
        0.04,
        0.961,
        "PHercParis4   /   JUNE 23 MESH     •     PUBLISHED INK SCORES     •     ROWS 5888–6015",
        10,
        accent,
        "bold",
    )
    label(0.04, 0.905, "What appears after bridging the gaps?", 22, ink, "bold")
    label(
        0.04,
        0.86,
        "First, middle and last stripe. Gold marks the 40-pixel core. All panels use the same 0–255 scale.",
        11,
    )
    for col, idx in enumerate([0, 21, 42]):
        x = 0.183 + col * 0.261
        label(x + 0.125, 0.807, f"Column {starts[idx]:,}", 12, ink, "bold", ha="center")
        for row, y in enumerate([0.558, 0.322]):
            ax = fig.add_axes([x, y, 0.25, 0.225])
            ax.imshow(images[idx, row], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            for k in (69.5, 109.5):
                ax.plot([k, k], [-0.5, 127.5], color="#ffca62", lw=0.9)
            ax.set_axis_off()
    label(0.04, 0.674, "Published", 12, ink, "bold")
    label(0.04, 0.637, "2D scores", 10)
    label(0.04, 0.442, "Reprojected", 12, ink, "bold")
    label(0.04, 0.405, "3D scores on\nthe bridge", 10)
    label(
        0.04,
        0.274,
        "A nonzero score can be background. No ink labels are available inside the real gaps.",
        11,
        ink,
    )
    fig.add_artist(
        mpl.patches.Rectangle(
            (0.036, 0.045), 0.928, 0.183, transform=fig.transFigure, color="#eef5f5", zorder=-1
        )
    )
    label(
        0.058,
        0.195,
        f"Separate test on {result['matched_count']} intact windows with hidden columns",
        13,
        ink,
        "bold",
    )
    label(
        0.058,
        0.154,
        "Mean absolute difference from the published score on matched pixels. Lower is closer.",
        10,
    )
    for x, key, title in zip(
        [0.058, 0.368, 0.69],
        ["bridge", "villa_pr3120", "linear"],
        ["SheetSnap", "PR #3120", "Straight line"],
    ):
        metric = result["matched"][key]
        label(x, 0.112, f"{title}   {metric['mae']:.3f}", 12, accent, "bold")
        label(x, 0.077, f"{metric['exact_fraction']:.2%} identical pixels", 10)
    label(
        0.04,
        0.021,
        "Vesuvius Challenge Open Data   /   Projection by ate0339-rgb   /   SheetSnap v0.5.0   /   docs/evaluation/ink.json",
        9,
    )
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "scores", "out"):
        parser.add_argument(name, type=Path)
    draw(**vars(parser.parse_args()))
