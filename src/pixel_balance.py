"""Count label pixels per class, glacier and split.

Run: python src/pixel_balance.py [--show] [--data-dir /path/to/data]
Counts cover full segmentation masks, including repeated acquisitions.
Test area_masks are not applied: this describes the source labels, not the
restricted area used for evaluation. NA is reported separately.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from preprocessing import CLASS_NAMES, LABEL_VALUES


REPO_DIR = Path(__file__).resolve().parents[1]


def count_pixels(data_dir):
    """Validate image/mask pairs and accumulate exact integer pixel counts.

    One mask is loaded at a time. Class values come from preprocessing.py:
    0 = NA, 64 = rock, 127 = glacier, 254 = ocean.
    """
    counts, image_counts = {}, {}
    for split in ("train", "test"):
        image_dir = data_dir / "sar_images" / split
        mask_dir = data_dir / "zones" / split
        for folder in (image_dir, mask_dir):
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing directory: {folder}")
        images = {p.stem: p for p in image_dir.glob("*.png")}
        masks = {p.stem.removesuffix("_zones"): p for p in mask_dir.glob("*_zones.png")}
        if images.keys() != masks.keys():
            raise ValueError(
                f"{split}: missing masks for {sorted(images.keys() - masks.keys())}; "
                f"missing SAR images for {sorted(masks.keys() - images.keys())}"
            )
        for stem, path in sorted(masks.items()):
            key = (split, stem.split("_", 1)[0])
            with Image.open(path) as image:
                label = np.asarray(image)
            if label.ndim != 2:
                raise ValueError(f"Expected a single-channel mask: {path}")
            with Image.open(images[stem]) as image:
                if image.size != (label.shape[1], label.shape[0]):
                    raise ValueError(f"SAR image and mask dimensions differ: {stem}")
            values, frequencies = np.unique(label, return_counts=True)
            unexpected = set(values.tolist()) - set(LABEL_VALUES)
            if unexpected:
                raise ValueError(f"Unexpected label values {unexpected} in {path}")
            histogram = dict(zip(values.tolist(), frequencies.tolist()))
            counts.setdefault(key, np.zeros(len(CLASS_NAMES), dtype=np.int64))
            counts[key] += [histogram.get(value, 0) for value in LABEL_VALUES]
            image_counts[key] = image_counts.get(key, 0) + 1
    if not counts:
        raise ValueError(f"No paired images and masks found in {data_dir}")
    return counts, image_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = REPO_DIR / "data"
    if not (default_data / "sar_images").is_dir():
        default_data = REPO_DIR.parent / "data"
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--output-dir", type=Path, default=REPO_DIR / "outputs" / "data_balance")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    try:
        counts, image_counts = count_pixels(args.data_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted(counts, key=lambda key: (key[0] != "train", key[1]))
    matrix = np.stack([counts[key] for key in keys])
    totals = matrix.sum(axis=1)
    na_index = CLASS_NAMES.index("NA")
    valid_indices = [i for i in range(len(CLASS_NAMES)) if i != na_index]
    valid_totals = matrix[:, valid_indices].sum(axis=1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "pixels_per_class_per_glacier.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "glacier", "images", "class", "label_value",
                         "pixels", "percent_all_pixels", "percent_valid_pixels"])
        for row, key in enumerate(keys):
            for i, name in enumerate(CLASS_NAMES):
                valid_percent = (100 * matrix[row, i] / valid_totals[row]
                                 if i != na_index and valid_totals[row] else "")
                writer.writerow([*key, image_counts[key], name, LABEL_VALUES[i],
                                 int(matrix[row, i]), 100 * matrix[row, i] / totals[row],
                                 valid_percent])

    # ---- figure: glaciers grouped by their role in our split, plus pooled train / test
    colors = {"NA": "#3b3b3b", "rock": "#a8743f", "glacier": "#cfe8f7", "ocean": "#1d4e89"}  # as plot_predictions.py
    text_on = {"NA": "white", "rock": "white", "glacier": "#0b0b0b", "ocean": "white"}
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e4e3df"
    by_glacier = {glacier: (matrix[row], image_counts[key]) for row, (key, glacier) in
                  enumerate((k, k[1]) for k in keys)}
    groups = [("training", [g for g in ("Crane", "DBE", "JAC", "SI") if g in by_glacier]),
              ("validation", [g for g in ("Jorum",) if g in by_glacier]),
              ("test", [g for g in ("COL", "Mapple") if g in by_glacier])]
    bars, xs, x = [], [], 0.0
    for name, glaciers in groups:
        for g in glaciers:
            bars.append((g, *by_glacier[g], False))
            xs.append(x)
            x += 1
        if name in ("training", "test") and len(glaciers) > 1:  # pooled bar of the group
            bars.append((f"{name}\n(pooled)", sum(by_glacier[g][0] for g in glaciers),
                         sum(by_glacier[g][1] for g in glaciers), True))
            xs.append(x)
            x += 1
        x += 0.6  # gap between groups
    xs = np.array(xs)
    mat = np.stack([b[1] for b in bars])
    valid = mat[:, valid_indices].sum(axis=1)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8.6), layout="constrained",
                             gridspec_kw=dict(height_ratios=[0.8, 1.2]))
    single = np.array([not b[3] for b in bars])  # pooled bars only in (b): they would dwarf (a)
    bottom = np.zeros(len(bars))
    for i, name in enumerate(CLASS_NAMES):
        h = np.where(single, mat[:, i] / 1e6, 0)
        axes[0].bar(xs, h, bottom=bottom, width=0.75, color=colors[name], label=name,
                    edgecolor="white", lw=0.6)
        bottom += h
    for xi, total, (_, _, n_img, pooled) in zip(xs, bottom, bars):
        if pooled:
            continue
        axes[0].annotate(f"{n_img} img.", (xi, total), xytext=(0, 3), textcoords="offset points",
                         ha="center", fontsize=8.5, color=ink2)
    axes[0].set_ylabel("labelled pixels (millions)", color=ink2)
    axes[0].set_title("(a) Number of labelled pixels per glacier (all images)", loc="left", fontsize=11, color=ink)

    bottom = np.zeros(len(bars))
    for i in valid_indices:
        name = CLASS_NAMES[i]
        pct = 100.0 * mat[:, i] / np.maximum(valid, 1)
        axes[1].bar(xs, pct, bottom=bottom, width=0.75, color=colors[name], edgecolor="white", lw=0.6)
        for xi, h, b, bar in zip(xs, pct, bottom, bars):
            if h >= 5:
                axes[1].text(xi, b + h / 2, f"{h:.0f}%", ha="center", va="center", fontsize=9,
                             color=text_on[name], fontweight="bold" if name == "rock" else None)
        bottom += pct
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("share of valid pixels (%, NA excluded)", color=ink2)
    rock = CLASS_NAMES.index("rock")
    pooled_rock = {b[0].split("\n")[0]: 100 * b[1][rock] / b[1][valid_indices].sum() for b in bars if b[3]}
    axes[1].set_title(f"(b) Class proportions: rock is {pooled_rock['test'] / pooled_rock['training']:.0f}× "
                      f"more frequent at the test glaciers ({pooled_rock['test']:.0f}% vs "
                      f"{pooled_rock['training']:.0f}% of valid pixels)",
                      loc="left", fontsize=11, color=ink)

    for ax in axes:
        ax.set_xticks(xs, [("" if (b[3] and ax is axes[0]) else b[0]) for b in bars], fontsize=9.5, color=ink)
        for tick, bar in zip(ax.get_xticklabels(), bars):
            if bar[3]:
                tick.set_fontweight("bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, colors=ink2)
        ymax = ax.get_ylim()[1]
        for name, glaciers in groups:  # group labels under the axis
            members = [xi for xi, b in zip(xs, bars) if b[0] in glaciers or b[0].startswith(name)]
            if members and ax is axes[1]:
                ax.annotate(name, ((min(members) + max(members)) / 2, 0), xytext=(0, -38),
                            textcoords="offset points", ha="center", fontsize=10.5, color=ink2,
                            fontstyle="italic", annotation_clip=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4,
               frameon=False, fontsize=10)
    png_path = args.output_dir / "pixels_per_class_per_glacier.png"
    fig.savefig(png_path, dpi=200)
    print("Pixel counts (full masks, repeated acquisitions included):")
    for key, row in zip(keys, matrix):
        print(f"{key[0]:5} {key[1]:8} " + " | ".join(
            f"{name}: {int(count):,}" for name, count in zip(CLASS_NAMES, row)))
    print(f"Plot: {png_path}\nCounts: {csv_path}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
