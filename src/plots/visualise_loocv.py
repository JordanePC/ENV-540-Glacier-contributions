
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
CV_DIR = ROOT / "runs" / "logo_cv"

GLACIERS = ["Crane", "DBE", "JAC", "Jorum", "SI"]

# sensor 0/1 -> sensor loss disabled/enabled -- rock1/2 -> rock class scale factor 1.0/2.0
CONFIGS = [
    "sensor0_rock1",
    "sensor1_rock1",
    "sensor0_rock2",
    "sensor1_rock2",
]

records = []
all_images = []
# Iterate over all combinations of train/val sets (folds) and every config run for each fold
for glacier in GLACIERS:
    for config in CONFIGS:
        csv_path = (
            CV_DIR
            / f"fold_{glacier}"
            / config
            / "validation_per_image.csv"
        )

        if not csv_path.exists():
            raise RuntimeError(f"Missing validation_per_image.csv for fold {glacier}, config {config}: {csv_path}")

        # load the per-image validation results for this fold/config
        df = pd.read_csv(csv_path)
        if "glacier_iou" not in df.columns:
            raise RuntimeError(f"Missing glacier_iou column in {csv_path}")
   
        iou = df["glacier_iou"].dropna()

        # append the fold-level summary for this fold/config to the records list - mean and std over images
        records.append({
            "fold": glacier,
            "config": config,
            "n_images": len(iou),
            "mean_iou": iou.mean(),
            "std_iou": iou.std(),
        })

        df["fold"] = glacier
        df["config"] = config
        all_images.append(df)

results = pd.DataFrame(records)

if results.empty:
    raise RuntimeError("No validation results were found.")

# Save fold-level results
results.to_csv(CV_DIR / "cv_fold_results.csv", index=False)

# Save all individual image results in one file
if all_images:
    pd.concat(all_images, ignore_index=True).to_csv(
        CV_DIR / "cv_all_images.csv",
        index=False,
    )

print("\nMean image-level glacier IoU by fold")
print("-------------------------------------")

print(
    results.pivot(
        index="fold",
        columns="config",
        values="mean_iou",
    ).round(4).to_string()
)

# Create a heatmap of the mean image-level glacier IoU for each fold/config combination
column_names = [
    "$\\lambda_{\\text{sensor}} = 0$\n$\\alpha_{\\text{rock}} = 1$",
    "$\\lambda_{\\text{sensor}} = \\frac{1}{2}$\n$\\alpha_{\\text{rock}} = 1$",
    "$\\lambda_{\\text{sensor}} = 0$\n$\\alpha_{\\text{rock}} = 2$",
    "$\\lambda_{\\text{sensor}} = \\frac{1}{2}$\n$\\alpha_{\\text{rock}} = 2$",
]
table = results.pivot(
    index="fold",
    columns="config",
    values="mean_iou",
).reindex(index=GLACIERS, columns=CONFIGS)

fig, ax = plt.subplots(figsize=(10, 5))

im = ax.imshow(
    table.values,
    cmap="inferno",
    aspect="auto",
    vmin=0.7,
    vmax=1,
)

ax.set_xticks(range(len(CONFIGS)))
ax.set_xticklabels(column_names)

ax.set_yticks(range(len(GLACIERS)))
ax.set_yticklabels(GLACIERS)

ax.set_xlabel("Loss configuration")
ax.set_ylabel("Validation glacier")
for i in range(len(GLACIERS)):
    for j in range(len(CONFIGS)):
        value = table.iloc[i, j]

        if pd.notna(value):
            ax.text(
                j, i, f"{value:.3f}",
                ha="center",
                va="center",
                color="white",
            )

fig.colorbar(im, ax=ax, label="Mean image-level glacier IoU")
fig.tight_layout()
fig.savefig(CV_DIR / "cv_heatmap.png", dpi=300)
plt.close(fig)
