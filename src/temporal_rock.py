"""Temporal rock consistency on the test glaciers (no retraining).

Rock outcrops do not move over the years: of the pixels ever labelled rock, 98%
(COL, Mapple) are rock in at least 90% of their valid labels (95-100% on the
training glaciers, except DBE: 86%), and all images of one glacier share the
same grid. We exploit this at inference time. All methods only change P(rock | not NA):
P(NA) (radar shadow, which depends on each acquisition) is kept, and glacier and
ocean share the rest in their original ratio.

  raw       plain prediction
  temporal  P(rock | not NA) of each pixel is replaced by its mean over all dates
            of the glacier (unlabelled, first year + test images), weighted by
            P(not NA) of each date
  fy_map    rock map from the labelled first year: pixels labelled rock in more
            than half of their valid first-year labels are set to rock, pixels
            labelled glacier/ocean are forbidden from being rock (pixels never
            labelled in the first year fall back to `temporal`)
  fy_rock_only      one-sided version: first-year rock is imposed, but rock is not
                    forbidden elsewhere (a retreating glacier uncovers new rock)
  fy_rock_temporal  same, with the temporal mean of P(rock) outside first-year rock

    .venv/bin/python src/temporal_rock.py run abl_seg_mixed_s0 ...
    .venv/bin/python src/temporal_rock.py summary abl_seg_mixed abl_seg_firstyear_mixed ...

"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import (DATA_DIR, PIXEL_AREA_KM2, GlacierEvalDataset, build_metadata,
                  load_area_mask, split_train_val_test)
from inference import get_device, predict_proba
from metrics import class_metrics, confusion_matrix, iou_from_confusion, summarize
from models import build_model
from preprocessing import CLASS_NAMES, GLACIER_CLASS, NUM_CLASSES

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "outputs" / "temporal_rock"
ROCK = CLASS_NAMES.index("rock")
NA = CLASS_NAMES.index("NA")
METHODS = ["raw", "temporal", "fy_map", "fy_rock_only", "fy_rock_temporal"]
VERSION = 2  # 2: rock is set among non-NA pixels only, NA-weighted temporal mean
MIN_FY_OBS = 3  # minimum number of valid first-year labels to trust the fy rock map
N_BOOT = 2000  # bootstrap resamples of the images for the trend intervals


def rock_given_valid(p):
    """P(rock | not NA) per pixel."""
    return np.clip(p[ROCK] / np.maximum(1 - p[NA], 1e-6), 0, 1)


def set_rock(p, rock):
    """Set P(rock | not NA) to `rock` ([H, W]).

    P(NA) is left unchanged: NA (radar shadow/layover) depends on the acquisition
    geometry of each image, not on the static landscape. Glacier and ocean share
    the remaining non-NA probability in their original ratio (equally if both
    are ~0, which happens where the model is certain of rock)."""
    p = p.astype(np.float64)
    valid = 1 - p[NA]
    others = [c for c in range(NUM_CLASSES) if c not in (NA, ROCK)]
    s = p[others].sum(0)
    out = p.copy()
    for c in others:
        share = np.where(s > 1e-12, p[c] / np.maximum(s, 1e-12), 1 / len(others))
        out[c] = (1 - rock) * valid * share
    out[ROCK] = rock * valid
    return out


def ols_trend(t, a, rng):
    """Linear trend of a(t) (slope) with its 95% bootstrap interval over the images."""
    slope = np.polyfit(t, a, 1)[0]
    idx = rng.integers(0, len(t), size=(N_BOOT, len(t)))
    boot = [np.polyfit(t[i], a[i], 1)[0] for i in idx]
    return slope, *np.percentile(boot, [2.5, 97.5])


def glacier_rock_priors(probs, fy_labels):
    """Rock targets of one glacier, from the probabilities of all its dates and the
    labels of its first year.

    Returns (rock_mean, rock_fy, rock_fy_bin), each [H, W]:
      rock_mean    mean of P(rock | not NA) over dates, weighted by P(not NA)
      rock_fy      first-year rock map: 1 where the pixel is labelled rock in more than
                   half of its valid first-year labels, 0 elsewhere; rock_mean where
                   it has fewer than MIN_FY_OBS valid first-year labels
      rock_fy_bin  1 on first-year rock, 0 elsewhere (unknown pixels included)"""
    rock_sum = valid_sum = 0
    for p in probs:
        rock_sum, valid_sum = rock_sum + p[ROCK], valid_sum + (1 - p[NA])
    rock_mean = np.clip(rock_sum / np.maximum(valid_sum, 1e-6), 0, 1)
    fy_rock = fy_valid = 0
    for y in fy_labels:
        fy_rock, fy_valid = fy_rock + (y == ROCK), fy_valid + (y > 0)
    frac = fy_rock / np.maximum(fy_valid, 1)
    known = fy_valid >= MIN_FY_OBS
    rock_fy_bin = (known & (frac > 0.5)).astype(np.float32)
    rock_fy = np.where(known, (frac > 0.5).astype(np.float32), rock_mean)
    return rock_mean, rock_fy, rock_fy_bin


def load_run(run, dev):
    """Best checkpoint of a run (eval mode), its training arguments and the
    sliding-window parameters used at inference."""
    a = json.load(open(RUNS / run / "results.json"))["args"]
    model = build_model(a["model"], a.get("encoder"), weights=None, sensor_head=a.get("sensor", False)).to(dev)
    model.load_state_dict(torch.load(RUNS / run / "best.pt", map_location=dev))
    model.eval()
    return model, a, dict(window=a["crop_size"], stride=a["crop_size"] // 2)


def eval_set(a):
    """First-year and test images of the test glaciers (dataset whose meta has a
    first_year column) and the area mask of each glacier."""
    # the data_dir saved with a run is an absolute path of the machine that trained it
    data_dir = Path(a.get("data_dir") or DATA_DIR)
    data_dir = data_dir if data_dir.is_dir() else DATA_DIR
    train, _, test = split_train_val_test(build_metadata(data_dir), a["val_glaciers"],
                                          include_first_year=True)
    fy = train[train.glacier.isin(test.glacier.unique())].assign(first_year=True)
    ds = GlacierEvalDataset(pd.concat([fy, test.assign(first_year=False)], ignore_index=True))
    return ds, {g: load_area_mask(g, data_dir) for g in ds.meta.glacier.unique()}


def evaluate_methods(ds, masks, proba):
    """Evaluate every method of METHODS on the images of `ds`.

    proba(x) returns the class probabilities [C, H, W] (numpy) of an image tensor.
    Each image is predicted once; the probabilities are kept in memory for pass 2.
    Returns the per-image table and, per method, the per-image confusion matrices."""
    # ---- pass 1: predictions; temporal mean of P(rock) per glacier; first-year rock map from labels
    probs, labels = [], []
    for i in range(len(ds)):
        x, y, _ = ds[i]
        probs.append(proba(x))
        labels.append(y.numpy())
    rock_mean, rock_fy, rock_fy_bin = {}, {}, {}
    for g in ds.meta.glacier.unique():
        idx = np.where(ds.meta.glacier.values == g)[0]
        rock_mean[g], rock_fy[g], rock_fy_bin[g] = glacier_rock_priors(
            [probs[i] for i in idx], [labels[i] for i in idx if ds.meta.first_year.iat[i]])

    # ---- pass 2: evaluate each method
    rows, cms = [], {k: [] for k in METHODS}
    for i in range(len(ds)):
        r = ds.meta.iloc[i]
        p, y = probs[i], labels[i]
        m = masks[r.glacier]
        row = dict(stem=r.stem, glacier=r.glacier, date=r.date, sensor=r.sensor,
                   first_year=bool(r.first_year),
                   area_true_km2=float(((y == GLACIER_CLASS) & m).sum() * PIXEL_AREA_KM2))
        g = r.glacier
        for k, pk in [("raw", p), ("temporal", set_rock(p, rock_mean[g])),
                      ("fy_map", set_rock(p, rock_fy[g])),
                      ("fy_rock_only", set_rock(p, np.maximum(rock_given_valid(p), rock_fy_bin[g]))),
                      ("fy_rock_temporal", set_rock(p, np.maximum(rock_mean[g], rock_fy_bin[g])))]:
            pred = pk.argmax(0)
            cm = confusion_matrix(pred, y)
            cms[k].append(cm)
            row[f"area_pred_{k}"] = float(((pred == GLACIER_CLASS) & m).sum() * PIXEL_AREA_KM2)
            row[f"glacier_iou_{k}"] = float(iou_from_confusion(cm)[GLACIER_CLASS])
        rows.append(row)
    return pd.DataFrame(rows), cms


def results_dict(df, cms, **info):
    """Content of temporal.json: metrics of each method on the test images (after
    the first year), all glaciers pooled and per glacier."""
    after = ~df.first_year.values
    res = {**info, "version": VERSION, "test": {}}
    for k in METHODS:
        res["test"][k] = {"all": summarize([c for c, s in zip(cms[k], after) if s])}
        for g in sorted(df.glacier.unique()):
            res["test"][k][g] = summarize([c for c, gg, s in zip(cms[k], df.glacier, after) if s and gg == g])
    return res


def analyse_run(run, dev):
    model, a, win = load_run(run, dev)
    ds, masks = eval_set(a)
    df, cms = evaluate_methods(ds, masks, lambda x: predict_proba(model, x, device=dev, **win).numpy())
    df.to_csv(RUNS / run / "temporal_per_image.csv", index=False)
    res = results_dict(df, cms, fy_in_train=bool(a.get("inc_first_year", False)))
    json.dump(res, open(RUNS / run / "temporal.json", "w"), indent=2, default=float)
    print(run, {k: round(res["test"][k]["all"]["glacier_iou"], 3) for k in METHODS}, flush=True)


def seed_runs(prefix):
    """Run directories of the seeds of a configuration that have a temporal.json."""
    return [RUNS / f"{prefix}_s{s}" for s in range(10) if (RUNS / f"{prefix}_s{s}" / "temporal.json").exists()]


def config_rows(name, runs, rng):
    """One summary row per method for a list of runs (e.g. the seeds of one
    configuration). Metrics are the mean (and std) over the runs; the glacier
    areas are averaged over the runs before computing the area bias and trend."""
    res = [json.load(open(r / "temporal.json")) for r in runs]
    dfs = [pd.read_csv(r / "temporal_per_image.csv").query("not first_year") for r in runs]
    # CSV row order may differ between runs. Match each scene by its stem.
    dfs = [d.set_index("stem") for d in dfs]
    if any(not d.index.is_unique for d in dfs):
        raise ValueError(f"Duplicate scenes for {name}")
    if any(not d.index.sort_values().equals(dfs[0].index.sort_values()) for d in dfs[1:]):
        raise ValueError(f"Test scenes differ between runs for {name}")
    base = dfs[0].reset_index()
    base["date"] = pd.to_datetime(base.date)
    for k in METHODS:
        base[k] = np.mean([d.loc[base.stem, f"area_pred_{k}"].values for d in dfs], 0)
    rows = []
    for k in METHODS:
        def agg(key, g="all"):
            v = [key(np.array(r["test"][k][g]["confusion_matrix"]), r["test"][k][g]) for r in res]
            return np.mean(v), (np.std(v, ddof=1) if len(v) > 1 else np.nan)
        row = dict(config=name, n_seeds=len(runs), method=k)
        row["glacier_iou"], row["glacier_iou_std"] = agg(lambda cm, s: s["glacier_iou"])
        row["glacier_iou_img"], row["glacier_iou_img_std"] = agg(lambda cm, s: s["glacier_iou_mean_img"])
        for m in ("precision", "recall", "f1"):
            row[f"glacier_{m}"], _ = agg(lambda cm, s: class_metrics(cm)[m][GLACIER_CLASS])
        row["miou"], _ = agg(lambda cm, s: s["miou"])
        row["oa"], _ = agg(lambda cm, s: class_metrics(cm)["overall_accuracy"])
        row["aa"], _ = agg(lambda cm, s: class_metrics(cm)["average_accuracy"])
        row["kappa"], row["kappa_std"] = agg(lambda cm, s: class_metrics(cm)["kappa"])
        row["rock_iou"], _ = agg(lambda cm, s: s["iou_per_class"][ROCK])
        row["rock_to_glacier"], _ = agg(lambda cm, s: cm[ROCK, GLACIER_CLASS] / cm[ROCK].sum())
        row["glacier_to_rock"], _ = agg(lambda cm, s: cm[GLACIER_CLASS, ROCK] / cm[GLACIER_CLASS].sum())
        for g in ["COL", "Mapple"]:
            row[f"{g}_iou"], _ = agg(lambda cm, s: s["glacier_iou"], g)
            sel = (base.glacier == g).values
            t = (base.date[sel] - base.date[sel].min()).dt.days.values / 365.25
            true, pred = base.area_true_km2.values[sel], base[k].values[sel]
            row[f"{g}_bias_pct"] = np.mean(100 * (pred - true) / true)
            s_, lo, hi = ols_trend(t, pred, rng)
            row[f"{g}_trend"], row[f"{g}_trend_lo"], row[f"{g}_trend_hi"] = s_, lo, hi
            if k == "raw":
                row[f"{g}_trend_true"] = ols_trend(t, true, rng)[0]
        rows.append(row)
    return rows


def summary(configs):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for c in configs:
        runs = seed_runs(c)
        if not runs:
            print("no runs for", c)
            continue
        rows += config_rows(c, runs, rng)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    cmd, names = sys.argv[1], sys.argv[2:]
    if cmd == "run":
        dev = get_device()
        for n_ in names:
            done = RUNS / n_ / "temporal.json"
            if done.exists() and json.load(open(done)).get("version") == VERSION:
                print("skip", n_)
                continue
            analyse_run(n_, dev)
    elif cmd == "summary":
        summary(names)
    else:
        raise SystemExit(__doc__)
