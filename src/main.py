"""
Train a segmentation model and evaluate it on validation (Jorum) and test.

Examples:
    python src/main.py --model unet --epochs 15 --name unet_r34
    python src/main.py --model segformer --crop-strategy mixed --name segformer_mixed
    python src/main.py --model segformer --rock-weight 2 --sensor --name segformer_rock2_sensor

Training options (all off by default = baseline):
    --crop-strategy mixed  50% random, 25% rock-centred, 25% glacier-boundary crops
                           (data.py; use --samples-per-image as a multiple of 4)
    --rock-weight W        multiply the rock class weight of the cross-entropy by W
    --sensor               auxiliary sensor classification head + loss
    --inc_first_year       add the first year (365 d) of the test glaciers to training
    --cv_mode              leave-one-glacier-out cross-validation run: evaluate only the
                           validation glacier (see optimisation.py, visualise_loocv.py)

Outputs in runs/<name>/:
    best.pt            weights with the best validation glacier IoU
    history.json       per epoch: train loss/metrics/confusion matrix (on the
                       augmented training crops), class proportions of the
                       training crops, and validation loss/metrics/confusion
                       matrix (on full images, sliding window)
    results.json       final metrics (val, test, per test glacier), timings
    test_per_image.csv per-image metrics and glacier areas on the test set
    cm_val.png, cm_test.png  final confusion matrices (best checkpoint)
"""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (DATA_DIR, GlacierEvalDataset, GlacierTrainDataset,
                  build_metadata, split_train_val_test)
from inference import get_device
from models import ARCHITECTURES, build_model, count_parameters
from train import train_model, evaluate_model, rescaled_combined_loss_factory, sensor_loss_factory

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="unet", choices=list(ARCHITECTURES))
    ap.add_argument("--encoder", default=None, help="smp encoder name (default depends on model)")
    ap.add_argument("--weights", default="default", choices=["default", "imagenet", "ssl4eo_s1", "none"],
                    help="encoder pretraining (default depends on model; ssl4eo_s1 = Sentinel-1 "
                         "SSL4EO-S12, resnet50 only)")
    ap.add_argument("--name", default=None, help="run name (default: model name)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--samples-per-image", type=int, default=4)
    ap.add_argument("--crop-strategy", choices=["random", "mixed"], default="random",
                    help="random: baseline; mixed: 50%% random, 25%% rock, 25%% glacier boundaries")
    ap.add_argument("--min-valid-fraction", type=float, default=0.8,
                    help="minimum non-NA fraction sought for mixed crops (best effort)")
    ap.add_argument("--crop-attempts", type=int, default=20)
    ap.add_argument("--rock-weight", type=float, default=1.0,
                    help="scale factor on the rock class weight in the cross-entropy")
    ap.add_argument("--data-dir", type=Path,
                    default=DATA_DIR if DATA_DIR.is_dir() else ROOT.parent / "data")
    ap.add_argument("--val-glaciers", nargs="+", default=["Jorum"])
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--sensor", action="store_true", help="auxiliary sensor classification head + loss")
    ap.add_argument("--inc_first_year", action="store_true",
                    help="add the first year (365 d) of the test glaciers to the training set")
    ap.add_argument("--cv_mode", action="store_true",
                    help="cross-validation run: evaluate only the validation glacier (no test set)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    out = ROOT / "runs" / (args.name or args.model)
    out.mkdir(parents=True, exist_ok=True)
    print(f"device={device}  output={out}")

    # ---------------------------------------------------------------- data
    meta = build_metadata(args.data_dir)
    train_meta, val_meta, test_meta = split_train_val_test(meta, args.val_glaciers, include_first_year=args.inc_first_year)
    train_ds = GlacierTrainDataset(train_meta, crop_size=args.crop_size, samples_per_image=args.samples_per_image,
                                   crop_strategy=args.crop_strategy,
                                   min_valid_fraction=args.min_valid_fraction,
                                   crop_attempts=args.crop_attempts)
    val_ds = GlacierEvalDataset(val_meta)
    test_ds = GlacierEvalDataset(test_meta)
    loader = DataLoader(
        train_ds, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers, 
        drop_last=True,
        pin_memory=True,
    )
    print(f"train {len(train_meta)} images ({len(train_ds)} crops/epoch, strategy={args.crop_strategy}), "
          f"val {len(val_ds)} images, test {len(test_ds)}")

    # ---------------------------------------------------------------- model / loss
    weights = None if args.weights == "none" else args.weights

    # Build model, with optional sensor classification head and jit compile it
    base_model = build_model(args.model, args.encoder, weights=weights, sensor_head=args.sensor).to(device)
    # torch.compile only on CUDA: on MPS/CPU it gives no training speed-up (same epoch
    # time measured on MPS) and only adds compilation overhead
    model = torch.compile(base_model) if device == "cuda" else base_model

    # inference window = training crop size, 50% overlap
    win = dict(window=args.crop_size, stride=args.crop_size // 2)
    n_params = count_parameters(base_model)
    print(f"{args.model}: {n_params / 1e6:.1f}M parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(loader),
                                                pct_start=0.1)
    loss_wrapper = partial(
        rescaled_combined_loss_factory,
        train_dataset=train_ds,
        device=device,
    )  

    if args.sensor: # If sensor loss should be included
        print("sensor loss included")
        sensor_loss_fct = sensor_loss_factory(train_dataset=train_ds,device=device)
    else:
        sensor_loss_fct = None
    criterion = loss_wrapper(scale_factor=args.rock_weight)

    # ---------------------------------------------------------------- training
    
    _, _, train_time = train_model(
        model=model,
        base_model=base_model,
        loader=loader,
        val_ds=val_ds,
        criterion=criterion,
        opt=opt,
        sched=sched,
        args=args,
        device=device,
        out=out,
        win=win,
        sensor_loss=sensor_loss_fct,
    )

    # ---------------------------------------------------------------- final evaluation
    
    _ = evaluate_model(
        model=model,
        base_model=base_model,
        val_ds=val_ds,
        test_ds=test_ds,
        device=device,
        out=out,
        win=win,
        args=args,
        n_params=n_params,
        train_time=train_time,
        cv_mode=args.cv_mode,
    )


if __name__ == "__main__":
    main()
