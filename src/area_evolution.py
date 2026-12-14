"""Glacier surface area over time on the test glaciers (COL, Mapple).

Uses runs/<config>_s<seed>/test_per_image.csv (written by main.py): per test
image, the glacier area inside the valid-area mask, from the ground truth and
from the prediction. For each configuration the predicted area is averaged
over the available seeds.

Outputs in outputs/area_evolution/:
    area_timeseries.png   true vs predicted area over time, per glacier
    error_by_sensor.png   relative area error per glacier and sensor
    trends.csv            linear trend (km2/yr) with 95% bootstrap CI, true vs predicted
    errors.csv            relative area error (bias, MAE) per config, glacier, sensor

    .venv/bin/python src/area_evolution.py                     # default configs
    .venv/bin/python src/area_evolution.py abl_seg_mixed abl_seg_firstyear

A source can also be "<config>:<method>" for a post-hoc correction computed by
temporal_rock.py (temporal, fy_map, ...);
--tag=NAME writes the outputs with a _NAME suffix:

    .venv/bin/python src/area_evolution.py abl_seg_firstyear_mixed \\
        abl_seg_firstyear_mixed:temporal abl_seg_firstyear_mixed:fy_map --tag=rock
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "outputs" / "area_evolution"

LABELS = {
    "abl_unet_base": "UNet baseline",
    "abl_seg_base": "SegFormer baseline",
    "abl_seg_mixed": "SegFormer + mixed crops",
    "abl_seg_rock2": "SegFormer + rock ×2",
    "abl_seg_firstyear": "SegFormer + first year",
    "abl_seg_firstyear_mixed": "SegFormer + first year + mixed",
}
METHOD_FILES = {m: "temporal_per_image.csv" for m in ("temporal", "fy_map", "fy_rock_only", "fy_rock_temporal")}
METHOD_LABELS = {
    "temporal": "temporal rock mean",
    "fy_map": "first-year rock map",
    "fy_rock_only": "first-year rock (one-sided)",
    "fy_rock_temporal": "first-year rock + temporal mean",
    "ratio": "first-year area ratio",
    "rock_fy": "first-year rock offset",
    "em": "EM prior correction",
}
DEFAULT = ["abl_seg_base", "abl_seg_mixed", "abl_seg_firstyear", "abl_seg_firstyear_mixed"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#eda100"]  # fixed order
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SENSOR_MARKERS = {"ENVISAT": "s", "PALSAR": "D", "S1": "o", "TSX": "^", "ERS": "v", "RSAT": "P"}
N_BOOT = 2000


def label(source):
    prefix, _, method = source.partition(":")
    name = LABELS.get(prefix, prefix)
    return f"{name} + {METHOD_LABELS.get(method, method)}" if method else name


def load_config(source):
    """Per-image table with true area, predicted area averaged over seeds (and its
    min/max over seeds). None if no finished run.

    `source` is a run prefix (raw prediction, test_per_image.csv) or
    "prefix:method" for a post-hoc correction (temporal_rock.py)."""
    prefix, _, method = source.partition(":")
    fname, col = (METHOD_FILES[method], f"area_pred_{method}") if method else ("test_per_image.csv", "area_pred_km2")
    dfs = [pd.read_csv(p) for s in range(10) if (p := RUNS / f"{prefix}_s{s}" / fname).exists()]
    if not dfs:
        return None
    dfs = [d[~d.first_year.astype(bool)] if "first_year" in d else d for d in dfs]  # test images only
    base = dfs[0][["stem", "glacier", "date", "sensor", "area_true_km2"]].copy()
    preds = np.stack([d.set_index("stem").loc[base.stem, col].values for d in dfs])
    base["area_pred_km2"] = preds.mean(0)
    base["area_pred_min"], base["area_pred_max"] = preds.min(0), preds.max(0)
    base["n_seeds"] = len(dfs)
    base["date"] = pd.to_datetime(base.date)
    base["rel_err_pct"] = 100 * (base.area_pred_km2 - base.area_true_km2) / base.area_true_km2
    return base.sort_values("date").reset_index(drop=True)


def trend(dates, area, rng):
    """Least-squares slope (km2/yr) with a 95% bootstrap CI over images."""
    t = (dates - dates.min()).dt.days.values / 365.25
    a = np.asarray(area)
    slope = np.polyfit(t, a, 1)[0]
    idx = rng.integers(0, len(t), size=(N_BOOT, len(t)))
    boot = np.array([np.polyfit(t[i], a[i], 1)[0] for i in idx])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return slope, lo, hi


def style(ax):
    ax.set_facecolor(SURF)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(INK2)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main(configs, tag=None):
    sfx = f"_{tag}" if tag else ""
    OUT.mkdir(parents=True, exist_ok=True)
    data = {c: d for c in configs if (d := load_config(c)) is not None}
    missing = [c for c in configs if c not in data]
    if missing:
        print("no finished runs for:", ", ".join(missing))
    configs = list(data)
    glaciers = sorted(next(iter(data.values())).glacier.unique())
    rng = np.random.default_rng(0)

    # ------------------------------------------------------------ trends
    rows = []
    for g in glaciers:
        ref = data[configs[0]].query("glacier == @g")
        s, lo, hi = trend(ref.date, ref.area_true_km2, rng)
        rows.append(dict(glacier=g, source="ground truth", n_seeds=np.nan,
                         slope_km2_per_yr=s, ci_low=lo, ci_high=hi))
        for c in configs:
            d = data[c].query("glacier == @g")
            s, lo, hi = trend(d.date, d.area_pred_km2, rng)
            rows.append(dict(glacier=g, source=label(c), n_seeds=d.n_seeds.iloc[0],
                             slope_km2_per_yr=s, ci_low=lo, ci_high=hi))
    trends = pd.DataFrame(rows)
    trends.to_csv(OUT / f"trends{sfx}.csv", index=False, float_format="%.3f")

    # ------------------------------------------------------------ errors
    rows = []
    for c in configs:
        d = data[c]
        for (g, sensor), grp in list(d.groupby(["glacier", "sensor"])) + \
                [((g, "all"), grp) for g, grp in d.groupby("glacier")]:
            rows.append(dict(config=label(c), glacier=g, sensor=sensor, n_images=len(grp),
                             bias_pct=grp.rel_err_pct.mean(),
                             mae_pct=grp.rel_err_pct.abs().mean(),
                             mae_km2=(grp.area_pred_km2 - grp.area_true_km2).abs().mean()))
    errors = pd.DataFrame(rows)
    errors.to_csv(OUT / f"errors{sfx}.csv", index=False, float_format="%.2f")

    # ------------------------------------------------------------ time series
    plt.rcParams.update({"font.size": 7})  # drawn at print size (full text width of the report)
    fig, axes = plt.subplots(len(glaciers), 1, figsize=(7.2, 2.15 * len(glaciers)))  # own time axis per glacier
    fig.patch.set_facecolor(SURF)
    for ax, g in zip(np.atleast_1d(axes), glaciers):
        ref = data[configs[0]].query("glacier == @g")
        ax.plot(ref.date, ref.area_true_km2, color=INK, lw=1.1, zorder=4, label="ground truth")
        for sensor, grp in ref.groupby("sensor"):
            ax.scatter(grp.date, grp.area_true_km2, s=16, facecolor=SURF, edgecolor=INK, lw=0.8,
                       marker=SENSOR_MARKERS.get(sensor, "o"), zorder=6)  # hollow: shape stays readable
        for c, col in zip(configs, COLORS):
            d = data[c].query("glacier == @g")
            ax.plot(d.date, d.area_pred_km2, color=col, lw=1.1, zorder=3,
                    label=label(c) + (" (1 seed)" if d.n_seeds.iloc[0] == 1 else ""))
            if d.n_seeds.iloc[0] > 1:
                ax.fill_between(d.date, d.area_pred_min, d.area_pred_max, color=col, alpha=0.18, lw=0)
        ax.set_title(g, loc="left", fontsize=8, color=INK)
        ax.set_ylabel("glacier area (km²)", color=INK2)
        style(ax)
    ax = np.atleast_1d(axes)[0]
    from matplotlib.lines import Line2D
    sensors = sorted(pd.concat(data.values()).sensor.unique())
    sensor_handles = [Line2D([], [], ls="", marker=SENSOR_MARKERS.get(s, "o"), mfc=SURF, mec=INK, mew=0.8,
                             ms=4.5, label=f"{s} (reference)")
                      for s in sensors]
    lines, names = ax.get_legend_handles_labels()
    fig.legend(lines + sensor_handles, names + [h.get_label() for h in sensor_handles], frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, labelcolor=INK2, columnspacing=1.2)
    for a in np.atleast_1d(axes):
        a.xaxis.set_major_locator(mdates.YearLocator(1 if a.get_xlim()[1] - a.get_xlim()[0] < 3650 else 2))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(OUT / f"area_timeseries{sfx}.png", dpi=200, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------ error per sensor
    fig, axes = plt.subplots(1, len(glaciers), figsize=(7.2, 2.3), sharey=True)
    fig.patch.set_facecolor(SURF)
    width = 0.8 / len(configs)
    for ax, g in zip(np.atleast_1d(axes), glaciers):
        e = errors.query("glacier == @g")
        sens = [s for s in sensors if s in set(e.sensor)] + ["all"]
        x = np.arange(len(sens))
        for k, (c, col) in enumerate(zip(configs, COLORS)):
            ec = e[e.config == label(c)].set_index("sensor").reindex(sens)
            ax.bar(x + (k - (len(configs) - 1) / 2) * width, ec.bias_pct, width=width,
                   color=col, edgecolor=SURF, lw=0.8, label=label(c))
        n = e.drop_duplicates("sensor").set_index("sensor").reindex(sens).n_images
        ax.set_xticks(x, [f"{s}\n(n={int(v)})" for s, v in zip(sens, n)], fontsize=6.5, color=INK)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(g, loc="left", fontsize=8, color=INK)
        style(ax)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("mean relative area error (%)\n(predicted − true) / true", color=INK2)
    fig.legend(*np.atleast_1d(axes)[-1].get_legend_handles_labels(), frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 1.0), ncol=3, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(OUT / f"error_by_sensor{sfx}.png", dpi=200, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(trends.round(2).to_string(index=False))
    print()
    print(errors[errors.sensor == "all"].round(1).to_string(index=False))
    print()
    print(errors[errors.sensor != "all"].pivot_table(index=["glacier", "sensor"], columns="config",
                                                     values="bias_pct").round(1).to_string())


if __name__ == "__main__":
    args = sys.argv[1:]
    tag = next((a.split("=", 1)[1] for a in args if a.startswith("--tag=")), None)
    main([a for a in args if not a.startswith("--")] or DEFAULT, tag)
