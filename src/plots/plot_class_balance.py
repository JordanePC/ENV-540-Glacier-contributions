"""Class proportions per glacier and in the training crops (report figure, Data).

Stacked bars of rock / glacier / ocean (share of annotated pixels, NA excluded) for
each training glacier, the training images pooled, the crops actually seen by the
network (random vs. mixed sampling, simulated without augmentation), the validation
glacier and the test glaciers (after their first year, as evaluated).

    .venv/bin/python src/plots/plot_class_balance.py [--epochs 3]
Writes outputs/data_balance/class_balance.png and class_balance.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: shared modules
from data import GlacierTrainDataset, build_metadata, split_train_val_test  # noqa: E402
from preprocessing import CLASS_NAMES, NUM_CLASSES, load_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "data_balance"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = {"rock": "#a8743f", "glacier": "#cfe8f7", "ocean": "#1d4e89"}  # as plot_predictions.py
TEXT_ON = {"rock": "white", "glacier": INK, "ocean": "white"}
SHOWN = ["rock", "glacier", "ocean"]


def label_counts(meta):
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for p in meta.label_path:
        counts += np.bincount(load_label(p).ravel(), minlength=NUM_CLASSES)
    return counts


def crop_counts(meta, strategy, epochs, seed=0):
    """Class counts over simulated epochs of the training sampler (main.py defaults)."""
    ds = GlacierTrainDataset(meta, crop_size=256, samples_per_image=4, augment=False,
                             crop_strategy=strategy)
    torch.manual_seed(seed)
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for _ in range(epochs):
        for idx in range(len(ds)):
            counts += np.bincount(ds[idx][1].numpy().ravel(), minlength=NUM_CLASSES)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3, help="simulated epochs per sampler")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = split_train_val_test(build_metadata())

    bars = []  # (label, group, counts)
    for g in ("Crane", "DBE", "JAC", "SI"):
        bars.append((g, "train", label_counts(train[train.glacier == g])))
    bars.append(("all", "train", sum(b[2] for b in bars)))
    random_crops = crop_counts(train, "random", args.epochs)  # reported in the caption
    print(f"random crops: rock {100 * random_crops[1] / random_crops[1:].sum():.1f}% of annotated")
    bars.append(("mixed\ncrops", "crops", crop_counts(train, "mixed", args.epochs)))
    bars.append(("Jorum", "val", label_counts(val)))
    for g in ("COL", "Mapple"):
        bars.append((g, "test", label_counts(test[test.glacier == g])))
    bars.append(("all", "test", bars[-1][2] + bars[-2][2]))

    idx = [CLASS_NAMES.index(c) for c in SHOWN]
    pct = np.stack([100 * b[2][idx] / b[2][idx].sum() for b in bars])
    with (OUT / "class_balance.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bar", "group", *[f"{c}_pct_valid" for c in SHOWN]])
        for b, row in zip(bars, pct):
            w.writerow([b[0].replace("\n", " "), b[1], *np.round(row, 2)])
            print(f"{b[1]:5} {b[0].replace(chr(10), ' '):13} " +
                  "  ".join(f"{c} {v:5.1f}%" for c, v in zip(SHOWN, row)))

    # x positions with a gap between groups
    xs, x, prev = [], 0.0, None
    for b in bars:
        if prev is not None and b[1] != prev:
            x += 1.0
        xs.append(x)
        x += 1
        prev = b[1]
    xs = np.array(xs)

    plt.rcParams.update({"font.size": 6.5})
    fig, ax = plt.subplots(figsize=(3.4, 2.2), constrained_layout=True)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    bottom = np.zeros(len(bars))
    for j, c in enumerate(SHOWN):
        ax.bar(xs, pct[:, j], bottom=bottom, width=0.74, color=COLORS[c], label=c,
               edgecolor=SURF, lw=0.6)
        for xi, h, b0 in zip(xs, pct[:, j], bottom):
            if c == "rock" or h >= 12:
                ax.text(xi, b0 + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=5.5,
                        color=TEXT_ON[c], fontweight="bold" if c == "rock" else None)
        bottom += pct[:, j]
    ax.set_xticks(xs, [b[0] for b in bars], fontsize=5, color=INK, linespacing=0.9)
    ax.set_ylim(0, 100)
    ax.set_xlim(xs.min() - 0.6, xs.max() + 0.6)
    ax.set_ylabel("share of annotated pixels (%)", color=INK2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    # level 2: split, with a bracket
    for name, group in (("TRAINING", ("train",)), ("CORRECTED\nTRAINING", ("crops",)),
                        ("VAL.", ("val",)), ("TEST", ("test",))):
        sel = xs[[b[1] in group for b in bars]]
        lo, hi = sel.min() - 0.4, sel.max() + 0.4
        y = -0.13
        ax.plot([lo, lo, hi, hi], [y + 0.02, y, y, y + 0.02], color=INK2, lw=0.6,
                transform=ax.get_xaxis_transform(), clip_on=False)
        ax.text((lo + hi) / 2, y - 0.02, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=5.5, color=INK, fontweight="bold",
                linespacing=0.9)
    # separators between the groups: they are not pooled together
    groups = [b[1] for b in bars]
    for k in range(1, len(bars)):
        if groups[k] != groups[k - 1]:
            ax.axvline((xs[k] + xs[k - 1]) / 2, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, frameon=False,
              fontsize=6, handlelength=1.2, columnspacing=1.2, borderaxespad=0.2)
    fig.savefig(OUT / "class_balance.png", dpi=300, facecolor=SURF)
    print(f"Wrote {OUT / 'class_balance.png'}")


if __name__ == "__main__":
    main()
