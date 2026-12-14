"""Validation curves of the architectures and pretraining options (report figure).

Validation glacier (Jorum), 15 epochs, random crops, same settings for every run.
Runs with several seeds show the mean (line) and the min-max range (shading); the
others are single runs. Pretraining: ImageNet (solid), none (dashed), Sentinel-1
SSL4EO-S12 (dotted, U-Net with a ResNet50 encoder).

    .venv/bin/python src/plots/plot_curves.py
Writes outputs/curves/validation_curves.png.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = ROOT / "outputs" / "curves"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
CURVES = [  # (label, run prefix, colour, line style)
    ("U-Net, ImageNet", "abl_unet_base", BLUE, "-"),
    ("U-Net, no pretraining", "abl_unet_scratch", BLUE, "--"),
    ("U-Net R50, SSL4EO-S1", "abl_unet_ssl4eo", BLUE, ":"),
    ("SegFormer, ImageNet", "abl_seg_base", ORANGE, "-"),
    ("SegFormer, no pretraining", "abl_seg_scratch", ORANGE, "--"),
]
PANELS = [("val_loss", "(a) Validation loss"), ("val_glacier_iou", "(b) Validation glacier IoU")]


def histories(prefix):
    return [json.load(open(p)) for s in range(10) if (p := RUNS / f"{prefix}_s{s}" / "history.json").exists()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 6.5})  # drawn at print size
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.9), sharex=True, constrained_layout=True)  # one column of the report
    fig.patch.set_facecolor(SURF)
    for label, prefix, color, ls in CURVES:
        hs = histories(prefix)
        if not hs:
            print("missing:", prefix)
            continue
        n = len(hs)
        for ax, (key, _) in zip(axes, PANELS):
            v = np.array([[e[key] for e in h] for h in hs])
            ep = np.arange(1, v.shape[1] + 1)
            ax.plot(ep, v.mean(0), color=color, ls=ls, lw=1.3,
                    label=label)
            if n > 1:
                ax.fill_between(ep, v.min(0), v.max(0), color=color, alpha=0.15, lw=0)
        last = np.mean([h[-1]["val_glacier_iou"] for h in hs])
        print(f"{label:32s} seeds={n} final val IoU {last:.3f}")
    for ax, (key, title) in zip(axes, PANELS):
        ax.set_title(title, loc="left", fontsize=7.5, color=INK)
        if ax is axes[-1]:
            ax.set_xlabel("epoch", color=INK2)
        ax.set_facecolor(SURF)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, length=2)
        ax.set_xticks([1, 5, 10, 15])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, frameon=False, fontsize=5.5, labelcolor=INK2, handlelength=2.4, columnspacing=1.0, handletextpad=0.5)
    fig.savefig(OUT / "validation_curves.png", dpi=250, facecolor=SURF)


if __name__ == "__main__":
    main()
