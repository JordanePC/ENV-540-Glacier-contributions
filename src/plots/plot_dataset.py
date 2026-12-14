"""Acquisition timeline of the CaFFe scenes per glacier and sensor (report figure, Data).

One row per glacier, one dot per scene, coloured by sensor (TDX merged with TSX).
The first year of each test glacier (used for training and for the rock map) is shaded.

    .venv/bin/python src/plots/plot_dataset.py
Writes outputs/dataset/dataset_timeline.png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: shared modules
from data import build_metadata  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "dataset"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SENSORS = ["ERS", "ENVISAT", "RSAT", "PALSAR", "TSX", "S1"]  # chronological order
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#eda100"]  # fixed order
ROWS = [  # (glacier, label), top to bottom
    ("COL", "Columbia (test)"), ("Mapple", "Mapple (test)"),
    ("Jorum", "Jorum (val.)"), ("Crane", "Crane"), ("DBE", "DBE"), ("SI", "SI"), ("JAC", "JAC"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = build_metadata()
    meta["date"] = pd.to_datetime(meta.date)
    fig, ax = plt.subplots(figsize=(3.4, 2.3), constrained_layout=True)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    for y, (g, _) in enumerate(ROWS):
        d = meta[meta.glacier == g]
        if g in ("COL", "Mapple"):
            t0 = d.date.min()
            ax.axvspan(t0, t0 + pd.Timedelta(days=365), ymin=1 - (y + 1) / len(ROWS),
                       ymax=1 - y / len(ROWS), color="#d6d5d1", lw=0)
        for s, c in zip(SENSORS, COLORS):
            ds = d[d.sensor == s]
            ax.scatter(ds.date, [y] * len(ds), s=28, marker="|", color=c, lw=0.9, zorder=3)
    ax.axhline(1.5, color=INK2, lw=0.6, ls="--")
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.set_yticks(range(len(ROWS)), [lab for _, lab in ROWS], fontsize=6.5, color=INK)
    ax.tick_params(axis="x", labelsize=6.5, colors=INK2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    handles = [plt.Line2D([], [], ls="", marker="s", ms=4, color=c, label=s) for s, c in zip(SENSORS, COLORS)]
    fig.legend(handles=handles, loc="outside upper center", ncol=6, frameon=False, fontsize=6,
               labelcolor=INK2, handletextpad=0.1, columnspacing=0.8)
    fig.savefig(OUT / "dataset_timeline.png", dpi=250, facecolor=SURF)
    print(meta.groupby(["glacier", "sensor"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
