"""Evaluation tables for the report: metrics on the train / validation / test
splits and computational cost of each training configuration.

Reads runs/<prefix>_s<seed>/{results,history}.json and, when it exists, the clean
timings of outputs/metrics/benchmark.csv (benchmark.py). Writes
outputs/metrics/{metrics.csv, complexity.csv, metrics.md}.

All metrics come from the saved confusion matrices, pixels pooled over the images
of a split (metrics.class_metrics): glacier IoU, precision (user's accuracy),
recall (producer's accuracy) and F1; mIoU, overall accuracy (OA), average
accuracy (AA) and Cohen's kappa over the 4 classes (NA included); R→G, the share
of the rock pixels predicted as glacier.

  train  training crops of the epoch of the best checkpoint, accumulated during
         that epoch (augmented crops, model in training mode): approximate
  val    Jorum, full images, best checkpoint
  test   COL + Mapple after their first year, full images, best checkpoint

    .venv/bin/python src/metrics_table.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import class_metrics, iou_from_confusion
from preprocessing import GLACIER_CLASS

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "outputs" / "metrics"

CONFIGS = [  # (run prefix, label)
    ("abl_unet_base", "UNet (ResNet34)"),
    ("abl_unet_scratch", "UNet, no pretraining"),
    ("abl_unet_ssl4eo", "UNet (ResNet50), SSL4EO-S12"),
    ("abl_seg_base", "SegFormer (mit_b1)"),
    ("abl_seg_scratch", "SegFormer, no pretraining"),
    ("abl_seg_mixed", "SegFormer + mixed crops"),
    ("abl_seg_rock2", "SegFormer + rock ×2"),
    ("abl_seg_mixed_rock2", "SegFormer + mixed crops + rock ×2"),
    ("abl_seg_sensor", "SegFormer + sensor head"),
    ("abl_seg_firstyear", "SegFormer + first year"),
    ("abl_seg_firstyear_mixed", "SegFormer + first year + mixed crops"),
]
METRICS = ["glacier_iou", "glacier_precision", "glacier_recall", "glacier_f1", "miou", "oa", "aa", "kappa",
           "rock_to_glacier"]
ROCK = 1  # preprocessing.CLASS_NAMES.index("rock")


def metrics(cm):
    cm = np.asarray(cm)
    cl, iou = class_metrics(cm), iou_from_confusion(cm)
    return dict(glacier_iou=iou[GLACIER_CLASS], glacier_precision=cl["precision"][GLACIER_CLASS],
                glacier_recall=cl["recall"][GLACIER_CLASS], glacier_f1=cl["f1"][GLACIER_CLASS],
                miou=np.nanmean(iou), oa=cl["overall_accuracy"], aa=cl["average_accuracy"], kappa=cl["kappa"],
                rock_to_glacier=cm[ROCK, GLACIER_CLASS] / cm[ROCK].sum())


def load(prefix):
    """Metric rows (one per seed and split) and cost rows (one per seed)."""
    rows, cost = [], []
    for s in range(10):
        d = RUNS / f"{prefix}_s{s}"
        if not (d / "results.json").exists():
            continue
        r, h = json.load(open(d / "results.json")), json.load(open(d / "history.json"))
        val = [np.nan if e.get("val_glacier_iou") is None else e["val_glacier_iou"] for e in h]
        best = int(np.nanargmax(val))  # first epoch with the best val IoU = saved checkpoint
        for split, cm in [("train", h[best]["train_confusion_matrix"]),
                          ("val", r["val"]["confusion_matrix"]), ("test", r["test"]["confusion_matrix"])]:
            rows.append(dict(config=prefix, model=f"s{s}", split=split, **metrics(cm)))
        cost.append(dict(config=prefix, model=f"s{s}", params_M=r["n_params"] / 1e6, epochs=len(h),
                         best_epoch=h[best]["epoch"], train_time_min=r["train_time_s"] / 60,
                         inference_s_per_image=r["inference_time_per_image_s"], device=r["device"]))
    return rows, cost


def fmt(v, digits=3):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return "–"
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else f"{v.mean():.{digits}f}"


def md_table(header, lines):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(map(str, l)) + " |" for l in lines])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, cost = [], []
    for p, _ in CONFIGS:
        r, c = load(p)
        rows += r
        cost += c
    df, cost = pd.DataFrame(rows), pd.DataFrame(cost)
    df.to_csv(OUT / "metrics.csv", index=False, float_format="%.4f")
    cost.to_csv(OUT / "complexity.csv", index=False, float_format="%.4f")
    labels = dict(CONFIGS)

    def get(p, split, metric):
        return df[(df.config == p) & (df.split == split)][metric].values

    n = {p: len(df[(df.config == p) & (df.split == "test")]) for p, _ in CONFIGS}
    t1 = [[labels[p], n[p]] + [fmt(get(p, s, m)) for m in ("glacier_iou", "kappa") for s in ("train", "val", "test")]
          for p, _ in CONFIGS if n[p]]
    t2 = [[labels[p], n[p]] + [fmt(get(p, "test", m)) for m in METRICS] for p, _ in CONFIGS if n[p]]
    # cost: clean benchmark (benchmark.py, one job at a time) when available; the
    # timings recorded during training depend on the other jobs running at the time
    bench = pd.read_csv(OUT / "benchmark.csv") if (OUT / "benchmark.csv").exists() else None
    t3 = []
    for p, _ in CONFIGS:
        if bench is not None:
            b = bench[bench.run.str.rsplit("_s", n=1).str[0] == p]
            if len(b):
                b = b.iloc[0]
                t3.append([labels[p], f"{b.params_M:.1f}", f"{b.gflops_per_crop:.1f}", f"{b.train_epoch_s:.0f}",
                           f"{b.val_pass_s:.0f}", f"{b.train_15_epochs_min:.0f}",
                           f"{b.inference_s_per_image:.2f}"])
        else:
            c = cost[cost.config == p]
            if len(c):
                t3.append([labels[p], f"{c.params_M.mean():.1f}", "–", "–", "–", fmt(c.train_time_min, 0),
                           fmt(c.inference_s_per_image, 2)])

    md = f"""# Evaluation metrics and computational cost

Pixels pooled over the images of each split. Mean ± std over seeds. Glacier IoU,
precision (user's accuracy), recall (producer's accuracy) and F1 are for the glacier
class; mIoU, OA (overall accuracy), AA (average accuracy = mean recall) and κ
(Cohen's kappa) are over the 4 classes, NA included.
**Train**: training crops of the epoch of the best checkpoint, accumulated during that
epoch (augmented, model in training mode), so only indicative. **Val**: Jorum.
**Test**: COL + Mapple after their first year. Best checkpoint = best val glacier IoU.

## Train / validation / test

{md_table(["Configuration", "Seeds", "IoU train", "IoU val", "IoU test", "κ train", "κ val", "κ test"], t1)}

## Test metrics

{md_table(["Configuration", "Seeds", "Glacier IoU", "Precision (UA)", "Recall (PA)", "F1", "mIoU", "OA", "AA", "κ", "R→G"], t2)}

## Computational cost

Apple M2 Pro laptop (MPS GPU), each configuration measured alone (`src/benchmark.py`):
one real training epoch (batch 16, 256 × 256 crops, crop sampling and augmentation
included), one validation pass on Jorum (done after every epoch), and sliding-window
inference (window 256, stride 128) on the 95 test images (382-1492 px). The training
time is 15 × (epoch + validation). GFLOPs: forward pass of one 256 × 256 crop.
Timings recorded during the training runs are in `complexity.csv`, but are not
comparable: several runs shared the GPU.

{md_table(["Configuration", "Params (M)", "GFLOPs / crop", "Train epoch (s)", "Val pass (s)", "Training, 15 epochs (min)", "Inference (s / image)"], t3)}

*Reproduce:* `.venv/bin/python src/metrics_table.py`
"""
    (OUT / "metrics.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
