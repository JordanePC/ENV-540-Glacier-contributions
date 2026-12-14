"""Confusion matrices of the main steps on the test set (report figure).

Test images of COL and Mapple after their first year, confusion matrices summed over
the three seeds and normalized per row (share of the pixels of each true class).
Reads runs/<prefix>_s<seed>/temporal.json (temporal_rock.py).

    .venv/bin/python src/plots/plot_confusion.py
Writes outputs/confusion/confusion_steps.png.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = ROOT / "outputs" / "confusion"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
STEPS = [  # (title, run prefix, method)
    ("SegFormer (random crops)", "abl_seg_base", "raw"),
    ("+ mixed crop sampling", "abl_seg_mixed", "raw"),
    ("+ first year in training", "abl_seg_firstyear_mixed", "raw"),
    ("+ first-year rock map", "abl_seg_firstyear_mixed", "fy_map"),
]


def confusion(prefix, method):
    cms = [np.array(json.load(open(RUNS / f"{prefix}_s{s}" / "temporal.json"))["test"][method]["all"]["confusion_matrix"])
           for s in range(3)]
    cm = np.sum(cms, 0).astype(float)
    return cm / cm.sum(1, keepdims=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 6.5})  # drawn at print size (one column of the report)
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.5), constrained_layout=True)
    axes = axes.ravel()
    fig.patch.set_facecolor(SURF)
    names = ["NA", "rock", "glacier", "ocean"]
    for ax, (title, prefix, method) in zip(axes, STEPS):
        m = confusion(prefix, method)
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                v = 100 * m[i, j]
                ax.text(j, i, f"{v:.0f}" if v >= 0.5 else "·", ha="center", va="center", fontsize=6.5,
                        color="white" if m[i, j] > 0.55 else INK,
                        fontweight="bold" if (i, j) in ((1, 2), (2, 1)) else None)
        # rock <-> glacier cells, the main error
        for (i, j) in ((1, 2), (2, 1)):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#e0242b", lw=1.0))
        ax.set_xticks(range(4), names, fontsize=6, rotation=0)
        ax.set_yticks(range(4), names if ax in (axes[0], axes[2]) else [""] * 4, fontsize=6)
        if ax in (axes[2], axes[3]):
            ax.set_xlabel("predicted", color=INK2)
        if ax in (axes[0], axes[2]):
            ax.set_ylabel("true", color=INK2)
        ax.set_title(title, fontsize=7, color=INK)
        ax.tick_params(length=0, colors=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(OUT / "confusion_steps.png", dpi=250, facecolor=SURF)
    for title, prefix, method in STEPS:
        m = confusion(prefix, method)
        print(f"{title:28s} rock->glacier {100 * m[1, 2]:4.1f}%  glacier->rock {100 * m[2, 1]:4.1f}%  "
              f"ocean->glacier {100 * m[3, 2]:4.1f}%  glacier->ocean {100 * m[2, 3]:4.1f}%")


if __name__ == "__main__":
    main()
