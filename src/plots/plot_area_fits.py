"""Glacier-area time series with fitted trends (report figure and table, task 4).

For each test glacier, the polynomial degree of the trend is chosen on the ground
truth with the BIC (degree 1 to 3), then the same degree is fitted to the reference
areas and to the predicted areas (mean of the three seeds). COL is linear, so its
trend is the slope (km2/yr). Mapple retreats then partly re-advances, so it is
summarised by the change of the fitted area over two phases (2008 -> 2012, 2012 ->
end). 95% intervals: bootstrap over the images (2000 resamples).

Reads runs/<prefix>_s<seed>/temporal_per_image.csv (temporal_rock.py).

    .venv/bin/python src/plots/plot_area_fits.py
Writes outputs/area_evolution/area_fits.png and area_fits.csv.
"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = ROOT / "outputs" / "area_evolution"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SOURCES = [  # (label, run prefix, method, colour, plotted)
    ("SegFormer + mixed crops", "abl_seg_mixed", "raw", "#2a78d6", True),
    ("+ first year in training", "abl_seg_firstyear_mixed", "raw", "#eb6834", True),
    ("+ temporal rock mean", "abl_seg_firstyear_mixed", "temporal", "#8a8a8a", False),
    ("+ first-year rock map", "abl_seg_firstyear_mixed", "fy_map", "#1baf7a", True),
]
BREAK = pd.Timestamp("2012-01-01")  # end of Mapple's retreat phase (see the reference series)
N_BOOT = 2000


def load(prefix, method):
    # Table 3 reports three seeds. A partial run would change the estimates.
    dfs = []
    for seed in range(3):
        path = RUNS / f"{prefix}_s{seed}" / "temporal_per_image.csv"
        frame = pd.read_csv(path).query("not first_year").set_index("stem")
        if not frame.index.is_unique:
            raise ValueError(f"Duplicate scenes in {path}")
        if dfs and not frame.index.sort_values().equals(dfs[0].index.sort_values()):
            raise ValueError(f"Test scenes differ between seeds in {path}")
        dfs.append(frame)
    d = dfs[0][["glacier", "date", "sensor", "area_true_km2"]].copy()
    d["date"] = pd.to_datetime(d.date)
    d["pred"] = np.mean([x.loc[d.index, f"area_pred_{method}"].values for x in dfs], 0)
    d = d.reset_index()
    return d


def years(dates, t0):
    return (dates - t0).dt.days.values / 365.25


def bic_degree(t, a, max_deg=3):
    n, best = len(a), None
    for k in range(1, max_deg + 1):
        rss = ((a - np.polyval(np.polyfit(t, a, k), t)) ** 2).sum()
        bic = n * np.log(rss / n) + (k + 1) * np.log(n)
        if best is None or bic < best[1]:
            best = (k, bic)
    return best[0]


def summary(t, a, deg, t_break, t_end, rng):
    """Slope (degree 1) or fitted changes before / after t_break (degree > 1), with bootstrap CI."""
    def stat(tt, aa):
        c = np.polyfit(tt, aa, deg)
        if deg == 1:
            return np.array([c[0]])
        return np.array([np.polyval(c, t_break) - np.polyval(c, 0), np.polyval(c, t_end) - np.polyval(c, t_break)])
    est = stat(t, a)
    idx = rng.integers(0, len(t), size=(N_BOOT, len(t)))
    boot = np.array([stat(t[i], a[i]) for i in idx])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return est, lo, hi


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {s[0]: load(s[1], s[2]) for s in SOURCES}
    ref = data[SOURCES[0][0]]
    plt.rcParams.update({"font.size": 6.5})  # drawn at print size (one column of the report)
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 4.3), constrained_layout=True)
    fig.patch.set_facecolor(SURF)
    rng = np.random.default_rng(0)
    rows = []
    for ax, g in zip(axes, ["COL", "Mapple"]):
        r = ref[ref.glacier == g].sort_values("date")
        t0 = r.date.min()
        t, t_end, t_break = years(r.date, t0), years(r.date, t0).max(), (BREAK - t0).days / 365.25
        deg = bic_degree(t, r.area_true_km2.values)
        grid = np.linspace(0, t_end, 300)
        grid_dates = t0 + pd.to_timedelta(grid * 365.25, unit="D")
        series = [("reference", r.area_true_km2.values, INK, True)] + \
                 [(lab, data[lab].set_index("stem").loc[r.stem, "pred"].values, col, plot)
                  for lab, _, _, col, plot in SOURCES]
        for lab, a, col, plot in series:
            est, lo, hi = summary(t, a, deg, t_break, t_end, rng)
            row = dict(glacier=g, degree=deg, source=lab)
            if deg == 1:
                row.update(slope_km2_yr=est[0], slope_lo=lo[0], slope_hi=hi[0])
            else:
                row.update(change_to_2012=est[0], change_to_2012_lo=lo[0], change_to_2012_hi=hi[0],
                           change_after_2012=est[1], change_after_2012_lo=lo[1], change_after_2012_hi=hi[1])
            rows.append(row)
            if not plot:
                continue
            ref_like = lab == "reference"
            ax.scatter(r.date, a, s=9 if ref_like else 6, color=col, alpha=0.9 if ref_like else 0.35,
                       edgecolor="none", zorder=4 if ref_like else 2)
            ax.plot(grid_dates, np.polyval(np.polyfit(t, a, deg), grid), color=col, lw=2.0 if ref_like else 1.5,
                    zorder=5 if ref_like else 3, label=lab)
        ax.set_title(f"{g}: {'linear' if deg == 1 else f'cubic'} fit", loc="left", fontsize=7, color=INK)
        ax.set_ylabel("glacier area (km²)", color=INK2)
        ax.set_facecolor(SURF)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, length=2)
        span = (r.date.max() - r.date.min()).days
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, frameon=False, labelcolor=INK2, fontsize=6)
    fig.savefig(OUT / "area_fits.png", dpi=250, facecolor=SURF)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "area_fits.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
