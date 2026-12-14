"""Qualitative figure: predictions on one test image of each test glacier.

Columns: SAR image, ground truth, baseline (no data of the test glaciers in
training), first year of the test glaciers in training, and the same model with
the first-year rock map imposed (temporal_rock.py, method fy_map). For each glacier
the image shown is the test image (after the first year) with the median gain of
the final pipeline over the baseline, so it is a typical case, not the best one.
Pixels whose predicted class differs from the ground truth are shown in red.
Panel titles give the glacier IoU over all test images of that glacier (pixels
pooled, the metric of the results tables, for the run shown).

    .venv/bin/python src/plots/plot_predictions.py [baseline_run final_run]
    (default abl_seg_mixed_s0 abl_seg_firstyear_mixed_s0)
Writes outputs/predictions/predictions.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: shared modules
from inference import get_device, predict_proba  # noqa: E402
from metrics import confusion_matrix, iou_from_confusion  # noqa: E402
from preprocessing import CLASS_NAMES, GLACIER_CLASS  # noqa: E402
from temporal_rock import ROOT, RUNS, eval_set, glacier_rock_priors, load_run, set_rock  # noqa: E402

OUT = ROOT / "outputs" / "predictions"
CLASS_COLORS = ["#3b3b3b", "#a8743f", "#cfe8f7", "#1d4e89"]  # NA, rock, glacier, ocean
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
ERROR = "#e0242b"  # pixels whose predicted class differs from the ground truth


def glacier_iou(pred, lab):
    return iou_from_confusion(confusion_matrix(pred, lab))[GLACIER_CLASS]


def test_iou(run, method, glacier):
    """Glacier IoU of a run over all test images (after the first year) of one
    glacier, pixels pooled (temporal.json, temporal_rock.py)."""
    return json.load(open(RUNS / run / "temporal.json"))["test"][method][glacier]["glacier_iou"]


def pick_images(base_run, final_run):
    """Per glacier: test image with the median IoU gain of final (fy_map) over baseline (raw)."""
    b = pd.read_csv(RUNS / base_run / "temporal_per_image.csv").set_index("stem")
    f = pd.read_csv(RUNS / final_run / "temporal_per_image.csv").set_index("stem")
    d = f[~f.first_year].assign(gain=f.glacier_iou_fy_map - b.glacier_iou_raw)
    return {g: s.sort_values("gain").index[len(s) // 2] for g, s in d.groupby("glacier")}


def main(base_run, final_run):
    OUT.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    stems = pick_images(base_run, final_run)
    (base, _, win), (final, a, _) = load_run(base_run, dev), load_run(final_run, dev)
    ds, _ = eval_set(a)
    meta = ds.meta
    cmap = ListedColormap(CLASS_COLORS)

    glaciers = ["COL", "Mapple"]
    shapes = {g: ds[int(np.where(meta.glacier.values == g)[0][0])][1].shape for g in glaciers}
    fig, grid = plt.subplots(len(glaciers), 5, figsize=(7.2, 2.75), gridspec_kw=dict(
        height_ratios=[h / w for h, w in shapes.values()], hspace=0.45, wspace=0.04))
    fig.patch.set_facecolor(SURF)
    for axes, g in zip(grid, glaciers):
        idx = np.where(meta.glacier.values == g)[0]
        # rock targets of the final model: probabilities of all dates + first-year labels
        probs = [predict_proba(final, ds[i][0], device=dev, **win).numpy() for i in idx]
        fy_labels = [ds[i][1].numpy() for i in idx if meta.first_year.iat[i]]
        _, rock_fy, _ = glacier_rock_priors(probs, fy_labels)

        k = int(np.where(meta.stem.values[idx] == stems[g])[0][0])
        x, y, _ = ds[idx[k]]
        img, lab = x[0].numpy(), y.numpy()
        p_final = probs[k]
        pred_base = predict_proba(base, x, device=dev, **win).numpy().argmax(0)
        pred_fy = p_final.argmax(0)
        pred_map = set_rock(p_final, rock_fy).argmax(0)

        r = meta.iloc[idx[k]]

        def iou_title(name, run, method, pred):
            return f"{name}\nglacier IoU {test_iou(run, method, g):.2f}"
        lo, hi = np.percentile(img, [2, 98])
        panels = [(img, dict(cmap="gray", vmin=lo, vmax=hi), f"SAR ({r.sensor}, {r.date:%Y-%m-%d})"),
                  (lab, dict(cmap=cmap, vmin=0, vmax=3), "ground truth"),
                  (pred_base, dict(cmap=cmap, vmin=0, vmax=3),
                   iou_title("baseline", base_run, "raw", pred_base)),
                  (pred_fy, dict(cmap=cmap, vmin=0, vmax=3),
                   iou_title("+ first year in training", final_run, "raw", pred_fy)),
                  (pred_map, dict(cmap=cmap, vmin=0, vmax=3),
                   iou_title("+ first-year rock map", final_run, "fy_map", pred_map))]
        for j, (ax, (im, kw, title)) in enumerate(zip(axes, panels)):
            ax.imshow(im, interpolation="nearest", **kw)
            if j >= 2:  # prediction panels: wrong pixels in red
                err = np.zeros(im.shape + (4,))
                err[im != lab] = matplotlib.colors.to_rgba(ERROR)
                ax.imshow(err, interpolation="nearest")
            ax.set_title(title, fontsize=6, color=INK)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(INK2)
                s.set_linewidth(0.4)
        axes[0].set_ylabel(g, fontsize=7.5, color=INK)
        print(g, stems[g], [t.split("\n")[1] for _, _, t in panels[2:]])

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=INK2, lw=0.5) for c in CLASS_COLORS + [ERROR]]
    labels = ["NA (radar shadow / no data)" if n == "NA" else n for n in CLASS_NAMES] + ["wrong class (≠ ground truth)"]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=6,
               labelcolor=INK2, bbox_to_anchor=(0.5, -0.06))
    fig.savefig(OUT / "predictions.png", dpi=200, facecolor=SURF, bbox_inches="tight")
    print("saved", OUT / "predictions.png")


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 2 else ("abl_seg_mixed_s0", "abl_seg_firstyear_mixed_s0")))
