import json
import time

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

from data import (DATA_DIR, PIXEL_AREA_KM2, class_frequencies, sensor_frequencies, load_area_mask)
from inference import predict_proba, unpack
from metrics import confusion_matrix, iou_from_confusion, plot_confusion_matrix, summarize
from preprocessing import CLASS_NAMES, GLACIER_CLASS, NUM_CLASSES, SENSORS

def _fmt_metric(val):
    """Format validation metrics to handle if no validation set is used (val=None) or if a metric is NaN (e.g. glacier IoU when no glacier pixels are present)."""
    return "nan" if val is None or (isinstance(val, float) and np.isnan(val)) else f"{val:.3f}"


def train_model(
    model,
    base_model,
    loader,
    val_ds,
    criterion,
    opt,
    sched,
    args,
    device,
    out,
    win,
    sensor_loss = None,
):
    """
    training module takes a jit compiled model and its non-compiled version (for saving weights) 
    and trains over a fixed amount of epochs..
    
    """
    history, best = [], -1.0
    t_train = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = torch.zeros((), device=device)
        t0 = time.perf_counter()
        train_cm = torch.zeros(
            NUM_CLASSES, NUM_CLASSES,
            dtype=torch.long,
            device=device,
        )

        for x, y, s in loader:
            x, y, s = x.to(device), y.to(device), s.to(device)

            logits, aux = unpack(model(x))
            loss = criterion(logits, y)
            if aux is not None:
                s_loss = sensor_loss(aux, s)
                loss = loss + s_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

            epoch_loss += loss.detach()

            # Training confusion matrix on augmented crops
            oh_true = torch.nn.functional.one_hot(
                y.flatten(), NUM_CLASSES
            ).float()
            oh_pred = torch.nn.functional.one_hot(
                logits.detach().argmax(1).flatten(), NUM_CLASSES
            ).float()

            train_cm += (oh_true.T @ oh_pred).long()

        train_loss = (epoch_loss / len(loader)).item()

        rec = dict(
            epoch=epoch,
            epoch_time_s=time.perf_counter() - t0,
            train_loss=train_loss,
        )
        train_cm_np = train_cm.cpu().numpy()
        rec.update(log_metrics("train", [train_cm_np]))
        rec.update(class_proportions(train_cm_np.sum(1)))

        if (epoch % args.val_every == 0 or epoch == args.epochs) and len(val_ds) > 0:
            # evaluate with the non-compiled model (same weights): the sliding window
            # feeds batches of varying size, which makes torch.compile recompile
            cms, _, _, val_loss = evaluate(
                base_model, val_ds, device,
                criterion=criterion,
                **win,
            )
            rec["val_loss"] = val_loss
            rec.update(log_metrics("val", cms))

            if rec["val_glacier_iou"] > best:
                best = rec["val_glacier_iou"]
                torch.save(base_model.state_dict(), out / "best.pt")

        history.append(rec)

        print(
            " | ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in rec.items()
                if not isinstance(v, (list, dict))
            ),
            flush=True,
        )

        with open(out / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    if len(val_ds) == 0: # If we train on the full set, save after last epoch
        torch.save(base_model.state_dict(), out / "best.pt")
    train_time = time.perf_counter() - t_train

    return history, best, train_time


def evaluate_model(
    model,
    base_model,
    val_ds,
    test_ds,
    device,
    out,
    win,
    args,
    n_params,
    train_time,
    cv_mode=False,
):
    """Evaluate the best checkpoint (best validation glacier IoU, or last epoch when
    there is no validation glacier) and write results.json.

    The non-compiled model is used: the sliding window feeds batches of varying size,
    which makes torch.compile recompile. In cross-validation mode (cv_mode), only the
    validation glacier is evaluated (validation_per_image.csv, read by visualise_loocv.py).
    """
    base_model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    base_model.eval()
    results = dict(args=vars(args), device=str(device), n_params=n_params, train_time_s=train_time)

    # Validation glacier, if any
    if len(val_ds) > 0:
        val_cms, val_df, _, _ = evaluate(base_model, val_ds, device, **win)
        val_df.to_csv(out / "validation_per_image.csv", index=False)
        results["val"] = summarize(val_cms)
    else:
        results["val"] = {"glacier_iou": float("nan"), "miou": float("nan"), "confusion_matrix": None}

    if not cv_mode:
        # Independent test evaluation (test glaciers after their first year)
        test_cms, test_df, inf_time, _ = evaluate(base_model, test_ds, device, data_dir=args.data_dir, **win)
        test_df.to_csv(out / "test_per_image.csv", index=False)
        results["inference_time_per_image_s"] = inf_time
        results["test"] = summarize(test_cms)
        for g in sorted(test_df.glacier.unique()):
            sel = (test_df.glacier == g).values
            results[f"test_{g}"] = summarize([c for c, s in zip(test_cms, sel) if s])

    with open(out / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Confusion matrices, when present
    for k in ["val", "test"]:
        res = results.get(k)
        if res and res.get("confusion_matrix") is not None and np.size(res["confusion_matrix"]) > 0:
            plot_confusion_matrix(res["confusion_matrix"], out / f"cm_{k}.png",
                                  title=f"{args.name or args.model} - {k}")

    if not cv_mode:
        print(f"\ntrain time {train_time / 60:.1f} min | inference {inf_time:.2f} s/image")
    for k in ["val", "test", "test_COL", "test_Mapple"]:
        if k in results:
            res = results[k]
            print(f"{k:24s} glacier IoU {_fmt_metric(res.get('glacier_iou', float('nan')))} | "
                  f"mIoU {_fmt_metric(res.get('miou', float('nan')))}")
    return results


def evaluate(model, dataset, device, window=256, stride=128, criterion=None, data_dir=DATA_DIR):
    """Sliding-window prediction on every full image of an eval dataset.

    Returns per-image confusion matrices, a per-image DataFrame, the mean
    inference time per image (seconds) and the mean loss per image (NaN if no
    criterion is given). The loss is computed on the stitched probabilities:
    log(p) is passed as logits since softmax(log p) = p.
    """
    cms, rows, times, losses = [], [], [], []
    masks = {}
    for i in range(len(dataset)):
        x, y, _ = dataset[i]
        r = dataset.meta.iloc[i]
        sync(device); t = time.perf_counter()
        proba = predict_proba(model, x, window=window, stride=stride, device=device)
        sync(device); times.append(time.perf_counter() - t)
        pred = proba.argmax(0).numpy().astype(np.uint8)
        if criterion is not None:
            with torch.no_grad():
                logp = torch.log(proba.clamp_min(1e-8))[None].to(device)
                losses.append(criterion(logp, y[None].to(device)).item())
        y = y.numpy()
        cm = confusion_matrix(pred, y)
        cms.append(cm)
        row = dict(stem=r.stem, glacier=r.glacier, date=r.date, sensor=r.sensor,
                   glacier_iou=float(iou_from_confusion(cm)[GLACIER_CLASS]))
        if r.split == "test":  # glacier area inside the valid-area mask
            if r.glacier not in masks:
                masks[r.glacier] = load_area_mask(r.glacier, data_dir)
            m = masks[r.glacier]
            row["area_true_km2"] = float(((y == GLACIER_CLASS) & m).sum() * PIXEL_AREA_KM2)
            row["area_pred_km2"] = float(((pred == GLACIER_CLASS) & m).sum() * PIXEL_AREA_KM2)
            row["first_year"] = bool(r.first_year)
        rows.append(row)
    return cms, pd.DataFrame(rows), float(np.mean(times)), float(np.mean(losses)) if losses else float("nan")


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def class_proportions(pixel_counts):
    """Class proportions of the label pixels actually shown to the model during
    an epoch (rows of the training confusion matrix), to compare crop strategies.
    *_percent_all includes NA, *_percent_valid excludes it."""
    counts = np.asarray(pixel_counts, dtype=np.int64)
    valid = counts[1:].sum()
    rec = {"train_pixel_counts": {name: int(counts[i]) for i, name in enumerate(CLASS_NAMES)}}
    for i, name in enumerate(CLASS_NAMES):
        rec[f"train_{name}_percent_all"] = float(100 * counts[i] / counts.sum())
        if i != 0:
            rec[f"train_{name}_percent_valid"] = float(100 * counts[i] / valid) if valid else 0.0
    return rec


def log_metrics(prefix, cms):
    """summarize() with prefixed keys, for history.json (per-class IoU dropped)."""
    return {f"{prefix}_{k}": v for k, v in summarize(cms).items() if k != "iou_per_class"}


def rescaled_combined_loss_factory(
        train_dataset,
        scale_factor=1.0,
        device="cuda",
    ):
        freqs = class_frequencies(train_dataset)
        w = 1 / np.sqrt(freqs)

        # Scale rock class (class 1)
        w[1] *= scale_factor
        w = w / w.sum() * NUM_CLASSES
        w = torch.tensor(w, dtype=torch.float32, device=device)
        ce = torch.nn.CrossEntropyLoss(weight=w)
        dice = smp.losses.DiceLoss("multiclass")

        def criterion(logits, y):
            ce_loss = ce(logits, y)
            dice_loss = dice(logits, y)
            return ce_loss + 0.7 * dice_loss

        return criterion


def sensor_loss_factory(train_dataset, device="cuda"):
    """
    Factory to create sensor loss. 
    Note that classes not occuring in train_dataset have zero weight! (=If Jorum is in Val)
    """
    freqs = sensor_frequencies(train_dataset)

    w = np.zeros_like(freqs, dtype=np.float32)
    present = freqs > 0

    w[present] = 1 / np.sqrt(freqs[present])

    # Normalise weights over present classes only
    w = w / w.sum() * len(SENSORS)

    w = torch.tensor(w, dtype=torch.float32, device=device)
    loss = torch.nn.CrossEntropyLoss(weight=w)

    def sensor_loss(logits, y):
        return 0.5 * loss(logits, y)

    return sensor_loss