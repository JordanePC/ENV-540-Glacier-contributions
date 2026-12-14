"""Count SAR images per glacier and plot the train/test distribution.

Run from the repository: python3 src/data_balance.py
Optionally pass --data-dir /path/to/data and --show to open the figure.
Only sar_images are counted; segmentation masks are excluded.
"""

import argparse
from collections import Counter
import csv
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parents[1]


def count_images(data_dir):
    """Return image counts keyed by (glacier, split), without loading pixels."""
    counts = Counter()
    for split in ("train", "test"):
        folder = data_dir / "sar_images" / split
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing SAR image directory: {folder}")
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() == ".png":
                glacier, separator, _ = path.stem.partition("_")
                if not separator:
                    raise ValueError(f"Expected Glacier_Date_... filename: {path.name}")
                counts[glacier, split] += 1
    if not counts:
        raise ValueError(f"No PNG images found in {data_dir / 'sar_images'}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = REPO_DIR / "data"
    if not (default_data / "sar_images").is_dir():
        default_data = REPO_DIR.parent / "data"
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--output-dir", type=Path, default=REPO_DIR / "outputs" / "data_balance")
    parser.add_argument("--show", action="store_true", help="Open the plot after saving it")
    args = parser.parse_args()
    try:
        counts = count_images(args.data_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    glaciers = sorted({glacier for glacier, _ in counts},
                      key=lambda glacier: (-sum(counts[glacier, s] for s in ("train", "test")), glacier))
    train = [counts[g, "train"] for g in glaciers]
    test = [counts[g, "test"] for g in glaciers]
    totals = [a + b for a, b in zip(train, test)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "images_per_glacier.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["glacier", "train", "test", "total"])
        writer.writerows(zip(glaciers, train, test, totals))

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.bar(glaciers, train, label=f"Train (n={sum(train)})", color="#2878B5")
    ax.bar(glaciers, test, bottom=train, label=f"Test (n={sum(test)})", color="#F29E4C")
    for glacier, total in zip(glaciers, totals):
        ax.annotate(str(total), (glacier, total), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontweight="bold")
    ax.set(title=f"SAR images per glacier — {sum(totals)} images",
           xlabel="Glacier", ylabel="Number of images", ylim=(0, max(totals) * 1.18))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    png_path = args.output_dir / "images_per_glacier.png"
    fig.savefig(png_path, dpi=200)
    print(f"{'Glacier':<12} {'Train':>7} {'Test':>7} {'Total':>7}")
    for row in zip(glaciers, train, test, totals):
        print(f"{row[0]:<12} {row[1]:>7} {row[2]:>7} {row[3]:>7}")
    nonzero_train = [n for n in train if n]
    if nonzero_train:
        print(f"Train max/min image count ratio: {max(nonzero_train) / min(nonzero_train):.2f}")
    print(f"Plot: {png_path}\nCounts: {csv_path}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
