"""Computational cost of a training configuration, measured with nothing else running.

The timings saved by main.py (results.json, history.json) depend on what else ran
on the machine: several trainings shared the GPU, and the first runs evaluated
with torch.compile, which recompiles on the variable sliding-window batches. For
the configuration of each given run, this script measures (one run at a time):

  - parameters, and forward GFLOPs for one crop (torch FlopCounterMode)
  - one full training epoch with the real pipeline of main.py: crop sampling and
    augmentation in the main process (num_workers as in the run), loss, AdamW step
  - one validation pass (Jorum, full images), as done after every epoch
  - sliding-window inference on every test image (best checkpoint), s / image

    .venv/bin/python src/benchmark.py abl_unet_base_s0 abl_seg_base_s0
Writes outputs/metrics/benchmark.csv.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from data import DATA_DIR, GlacierEvalDataset, GlacierTrainDataset, build_metadata, split_train_val_test
from inference import get_device, predict_proba, unpack
from models import build_model, count_parameters
from preprocessing import NUM_CLASSES
from train import rescaled_combined_loss_factory, sensor_loss_factory, sync

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "outputs" / "metrics"


def inference_time(model, ds, dev, win):
    times = []
    for i in range(len(ds)):
        x, _, _ = ds[i]
        sync(dev)
        t = time.perf_counter()
        predict_proba(model, x, device=dev, **win)
        sync(dev)
        times.append(time.perf_counter() - t)
    return float(np.sum(times)), float(np.mean(times))


def benchmark(run, dev):
    a = json.load(open(RUNS / run / "results.json"))["args"]
    meta = build_metadata(Path(a.get("data_dir") or DATA_DIR))
    train_meta, val_meta, test_meta = split_train_val_test(meta, a["val_glaciers"],
                                                           include_first_year=a.get("inc_first_year", False))
    train_ds = GlacierTrainDataset(train_meta, crop_size=a["crop_size"], samples_per_image=a["samples_per_image"],
                                   crop_strategy=a["crop_strategy"], min_valid_fraction=a["min_valid_fraction"],
                                   crop_attempts=a["crop_attempts"])
    loader = DataLoader(train_ds, batch_size=a["batch_size"], shuffle=True, num_workers=a.get("num_workers", 0),
                        drop_last=True, pin_memory=True)
    model = build_model(a["model"], a.get("encoder"), weights=None, sensor_head=a.get("sensor", False)).to(dev)
    criterion = rescaled_combined_loss_factory(train_dataset=train_ds, scale_factor=a["rock_weight"], device=dev)
    sensor_loss = sensor_loss_factory(train_dataset=train_ds, device=dev) if a.get("sensor") else None
    opt = torch.optim.AdamW(model.parameters(), lr=a["lr"], weight_decay=1e-4)
    win = dict(window=a["crop_size"], stride=a["crop_size"] // 2)

    x0 = next(iter(loader))[0][:1].to(dev)
    model.eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x0)
    flops = fc.get_total_flops()

    def step(x, y, s):
        x, y, s = x.to(dev), y.to(dev), s.to(dev)
        logits, aux = unpack(model(x))
        loss = criterion(logits, y)
        if aux is not None:
            loss = loss + sensor_loss(aux, s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        oh_true = torch.nn.functional.one_hot(y.flatten(), NUM_CLASSES).float()  # training cm, as in train.py
        oh_pred = torch.nn.functional.one_hot(logits.detach().argmax(1).flatten(), NUM_CLASSES).float()
        return oh_true.T @ oh_pred

    model.train()
    for i, batch in enumerate(loader):  # warm-up (kernel compilation), not timed
        step(*batch)
        if i == 2:
            break
    sync(dev)
    t0 = time.perf_counter()
    for batch in loader:
        step(*batch)
    sync(dev)
    epoch_s = time.perf_counter() - t0

    model.load_state_dict(torch.load(RUNS / run / "best.pt", map_location=dev))
    model.eval()
    val_total, _ = inference_time(model, GlacierEvalDataset(val_meta), dev, win)
    _, test_per_image = inference_time(model, GlacierEvalDataset(test_meta), dev, win)
    row = dict(run=run, model=a["model"], encoder=a.get("encoder"), params_M=count_parameters(model) / 1e6,
               gflops_per_crop=flops / 1e9, crop=a["crop_size"], batches_per_epoch=len(loader),
               train_epoch_s=epoch_s, val_pass_s=val_total,
               train_15_epochs_min=a["epochs"] * (epoch_s + val_total) / 60,
               inference_s_per_image=test_per_image, n_test_images=len(test_meta), device=dev)
    print(row, flush=True)
    return row


if __name__ == "__main__":
    dev = get_device()
    rows = [benchmark(r, dev) for r in sys.argv[1:]]
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benchmark.csv", index=False, float_format="%.4f")
    print(df.round(3).to_string(index=False))
