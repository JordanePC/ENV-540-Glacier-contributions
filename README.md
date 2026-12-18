# Glacier surface monitoring from SAR imagery (ENV-540, IPEO)

Léan Bruttin, Lionel Safar, Jordane Provin. ENV-540 Image Processing for Earth
Observation, EPFL, Fall 2026.

Semantic segmentation of SAR images of marine-terminating glaciers (CaFFe dataset,
4 classes: NA, rock, glacier, ocean) and monitoring of the glacier area of the two
test glaciers, Columbia (COL) and Mapple, over the years.

| | Glacier IoU (test, after the first year) |
|---|---|
| UNet (ResNet34) | 0.630 ± 0.005 |
| SegFormer (MiT-B1) + mixed crops | 0.654 ± 0.002 |
| + first year of the test glaciers in training | 0.720 ± 0.011 |
| + first-year rock map imposed on later dates | **0.952 ± 0.003** |

Mean ± std over 3 seeds, pixels pooled over the 95 test images.

### Reading the report results

The table above pools intersections and unions before division. Giving each
scene equal weight instead yields mean glacier IoUs of 0.734, 0.769 and 0.944
for the last three rows (see `glacier_iou_img` in the temporal summary).
For baseline SegFormer, glacier IoU and four-class Cohen’s κ are 0.894/0.896
on augmented training crops and 0.838/0.829 on full validation scenes.
The training scores are indicative because the model updates during the epoch.

For each scene we average predicted areas across seeds before computing
100 × (prediction − reference) / reference. With the rock map, mean signed
bias is +1.05% for Columbia and −0.90% for Mapple. Mean absolute percentage
error is 1.86% and 1.15%, respectively, or about 1.5% across all 95 scenes.

The corrections are retrospective. The temporal mean uses predictions from
all dates. The rock map falls back to it where fewer than three valid
first-year labels are available. Neither correction uses later labels.
Sentinel-1 starts in December 2015 at Columbia and July 2016 at Mapple,
so date and sensor effects are difficult to separate.

Use the main branch for the figure scripts. The v1.0 release provides the
seed 0 checkpoint and results and predates the class balance plot.

## Quick start: evaluate the final model without training

The weights of the final model (SegFormer + mixed crops + first year, seed 0) are
attached to the [v1.0 release](https://github.com/lbruttin/ENV-540---Glacier-evolution/releases/tag/v1.0).
After the setup and data steps below:

```bash
mkdir -p runs/final_s0
gh release download v1.0 -R lbruttin/ENV-540---Glacier-evolution -D runs/final_s0   # or download best.pt and results.json by hand
python src/temporal_rock.py run final_s0
```

This predicts every test image (a few minutes on an M2 Pro) and prints the test glacier
IoU without correction (0.730) and with the first-year rock map (`fy_map`, 0.956).
Per-image results are written to `runs/final_s0/temporal_per_image.csv`.

## Repository structure

```
src/
  main.py               train + evaluate one configuration (entry point)
  preprocessing.py      image/label loading, label encoding, per-image normalization
  data.py               metadata, train/val/test split, training crops, eval datasets
  augmentation.py       geometric, speckle and intensity augmentations
  models.py             U-Net (ImageNet or SSL4EO-S12 Sentinel-1 encoder), SegFormer, sensor head
  train.py              training loop, losses, checkpoint selection, final evaluation
  inference.py          sliding-window inference
  metrics.py            IoU, precision/recall/F1, OA, AA, Cohen's kappa
  optimisation.py       leave-one-glacier-out cross-validation runs
  data_balance.py       images per glacier and split
  pixel_balance.py      label pixels per class, glacier and split
  temporal_rock.py      first-year rock map and temporal rock mean (post-hoc, no retraining)
  area_evolution.py     glacier area over time, errors per sensor
  metrics_table.py      train/val/test metrics and computational cost tables
  benchmark.py          training and inference timings, one job at a time
  plots/                report figures (shared modules imported from src/)
    plot_dataset.py       Fig. 1: acquisition timeline per glacier and sensor
    plot_class_balance.py Fig. 2: class proportions (training, mixed crops, validation, test)
    plot_curves.py        Fig. 3: validation curves of the model comparison
    plot_confusion.py     Fig. 4: test confusion matrices of the main steps
    plot_predictions.py   Fig. 5: predictions on one test image per glacier
    plot_area_fits.py     Fig. 6, Table 3: glacier-area trends (degree by BIC, bootstrap CI)
    visualise_loocv.py    Table 2: cross-validation results
tests/                  unit tests (split, crops, metrics, rock-map correction)
notebooks/              data exploration
```

`data/`, `runs/` (checkpoints, logs) and `outputs/` (figures, tables) are not versioned.

## Setup

Python 3.13, tested on macOS (Apple M2 Pro, MPS). CUDA and CPU also work.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pretrained encoders (ImageNet, and SSL4EO-S12 Sentinel-1 for `unet_s1`) are downloaded
on first use.

## Data

Preprocessed CaFFe dataset (Gourmelon et al., 2022) provided by the course (download
link in the ENV-540 project statement), placed in `data/` (or pass `--data-dir`):

```
data/sar_images/{train,test}/<stem>.png          SAR images (20 m pixels)
data/zones/{train,test}/<stem>_zones.png         labels (0 NA, 64 rock, 127 glacier, 254 ocean)
data/area_masks/test/<glacier>_area_mask.png     area where the glacier surface is measured
```

File stems are `Glacier_Date_Sensor_Resolution_Quality_Orbit`
(e.g. `COL_2011-06-18_TDX_20_1_024`). TDX is merged into TSX.

**Split** (`data.split_train_val_test`):
- train: Crane, DBE, JAC, SI (+ Jorum when it is not the validation glacier)
- validation: one held-out training glacier, `--val-glaciers` (default Jorum)
- test: COL and Mapple, **only images acquired at least 365 days after the first
  acquisition of each glacier**. The first year (15 COL + 10 Mapple images) is never
  in the test set; `--inc_first_year` adds it to the training set (task 2a).

Note: Jorum is the only training glacier with Sentinel-1 images, so with the default
validation glacier the model sees no S1 image during training.

## Training (tasks 1, 2a, 2b)

```bash
python src/main.py --model segformer --crop-strategy mixed --name my_run
```

Main options: `--model {unet,unet_s1,segformer}`, `--weights none` (no pretraining),
`--crop-strategy {random,mixed}`,
`--rock-weight W`, `--sensor` (auxiliary sensor head, task 2b), `--inc_first_year`
(task 2a), `--val-glaciers`, `--epochs` (15), `--lr` (3e-4), `--seed`.
Fixed settings: 256 × 256 crops, 4 crops per image and epoch, batch 16, AdamW +
OneCycle, loss = class-weighted cross-entropy (1/√frequency) + 0.7 Dice, checkpoint
with the best validation glacier IoU, sliding-window inference (window 256, stride 128).

Outputs in `runs/<name>/`: `best.pt`, `history.json` (per-epoch train/val metrics),
`results.json` (val/test metrics, timings), `test_per_image.csv` (per-image IoU and
glacier areas), confusion matrices.

**Configurations of the report** (3 seeds each, ~18 min per SegFormer run on an M2 Pro):

```bash
for s in 0 1 2; do
  python src/main.py --model unet                                          --seed $s --name abl_unet_base_s$s
  python src/main.py --model segformer                                     --seed $s --name abl_seg_base_s$s
  python src/main.py --model segformer --crop-strategy mixed               --seed $s --name abl_seg_mixed_s$s
  python src/main.py --model segformer --rock-weight 2                     --seed $s --name abl_seg_rock2_s$s
  python src/main.py --model segformer --inc_first_year                    --seed $s --name abl_seg_firstyear_s$s
  python src/main.py --model segformer --crop-strategy mixed --inc_first_year --seed $s --name abl_seg_firstyear_mixed_s$s
done
python src/main.py --model segformer --sensor                              --seed 0 --name abl_seg_sensor_s0
python src/main.py --model segformer --crop-strategy mixed --rock-weight 2 --seed 0 --name abl_seg_mixed_rock2_s0
# pretraining controls (one seed)
python src/main.py --model unet --weights none                             --seed 0 --name abl_unet_scratch_s0
python src/main.py --model segformer --weights none                        --seed 0 --name abl_seg_scratch_s0
python src/main.py --model unet_s1                                         --seed 0 --name abl_unet_ssl4eo_s0
```

**Leave-one-glacier-out cross-validation** (5 folds x 4 loss variants: sensor loss on/off,
rock weight 1/2; SegFormer, random crops, seed 0) and its figure:

```bash
python src/optimisation.py        # writes runs/logo_cv/fold_<glacier>/sensor<0|1>_rock<1|2>/
python src/plots/visualise_loocv.py
```

## Analyses (tasks 3 and 4)

Run after training, in this order. All write to `outputs/<analysis>/`.

```bash
# data: images and label pixels per glacier and class
python src/data_balance.py
python src/pixel_balance.py

# first-year rock map and temporal rock mean (no retraining)
for c in abl_unet_base abl_seg_base abl_seg_mixed abl_seg_rock2 abl_seg_firstyear abl_seg_firstyear_mixed; do
  python src/temporal_rock.py run ${c}_s0 ${c}_s1 ${c}_s2
done
python src/temporal_rock.py summary abl_unet_base abl_seg_base abl_seg_mixed abl_seg_rock2 \
    abl_seg_firstyear abl_seg_firstyear_mixed

# glacier area over time and error per sensor (task 4)
python src/area_evolution.py abl_seg_mixed abl_seg_firstyear_mixed \
    abl_seg_firstyear_mixed:fy_map --tag=report

# metrics tables (train/val/test, precision/recall/F1/OA/AA/kappa, R→G) and computational cost
python src/benchmark.py abl_unet_base_s0 abl_seg_base_s0
python src/metrics_table.py

# report figures
python src/plots/plot_dataset.py
python src/plots/plot_class_balance.py
python src/plots/plot_curves.py
python src/plots/plot_confusion.py
python src/plots/plot_predictions.py
python src/plots/plot_area_fits.py
```

| Report item | Script | Output |
|---|---|---|
| Data: scene and pixel counts | `data_balance.py`, `pixel_balance.py` | `outputs/data_balance/` |
| Fig. 1: acquisition timeline | `plots/plot_dataset.py` | `outputs/dataset/dataset_timeline.png` |
| Fig. 2: class balance | `plots/plot_class_balance.py` | `outputs/data_balance/class_balance.{png,csv}` |
| Fig. 3: validation curves | `plots/plot_curves.py` | `outputs/curves/validation_curves.png` |
| Table 1: val/test IoU, κ, R→G; Sec. 4.5: cost | `metrics_table.py`, `benchmark.py` | `outputs/metrics/metrics.md` |
| Table 1 (rock-map row), Sec. 3.3 | `temporal_rock.py` | `outputs/temporal_rock/summary.csv` |
| Fig. 4: confusion matrices | `plots/plot_confusion.py` | `outputs/confusion/confusion_steps.png` |
| Fig. 5: example predictions | `plots/plot_predictions.py` | `outputs/predictions/predictions.png` |
| Table 2: cross-validation | `optimisation.py`, `plots/visualise_loocv.py` | `runs/logo_cv/` |
| Fig. 6, Table 3: area trends | `plots/plot_area_fits.py` | `outputs/area_evolution/area_fits.{png,csv}` |
| Sec. 5.2: area error per sensor | `area_evolution.py` | `outputs/area_evolution/errors_report.csv` |

## Tests

```bash
python -m unittest discover -s tests
```

## Notes

Timings stored in `results.json` depend on the other jobs running at the time; use
`benchmark.py` for the computational cost.
