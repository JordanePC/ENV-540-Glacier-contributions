import itertools
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "src" / "main.py"
OUTPUT_DIR = ROOT / "runs" / "logo_cv"

CV_GLACIERS = ["Crane", "DBE", "JAC", "Jorum", "SI"]
TEST_GLACIERS = ["COL", "Mapple"]

LOSS_CONFIGS = [
    {"sensor": False, "rock_scale": 1.0},
    {"sensor": True,  "rock_scale": 1.0},
    {"sensor": False, "rock_scale": 2.0},
    {"sensor": True,  "rock_scale": 2.0},
]

# Keep the model/training settings identical across all experiments.
BASE_ARGS = [
    "--model", "segformer",
    "--epochs", "15",
    "--batch-size", "16",
    "--lr", "3e-4",
    "--seed", "0",
]

def run_experiment(val_glacier, config):
    
    sensor = config["sensor"]
    rock_scale = config["rock_scale"]
    run_name = (
        f"sensor{int(sensor)}_"
        f"rock{rock_scale:g}"
    )
    output_path = OUTPUT_DIR / f"fold_{val_glacier}" / run_name
    output_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        *BASE_ARGS,
        "--name", str(output_path.relative_to(ROOT / "runs")),
        "--val-glaciers", val_glacier,
        "--rock-weight", str(rock_scale),
        "--cv_mode",
    ]
    if sensor:
        cmd.append("--sensor")

    print("\n" + "=" * 70)
    print(f"Validation glacier: {val_glacier}")
    print(f"Sensor loss: {sensor}")
    print(f"Rock scale factor: {rock_scale}")
    print(f"Run: {run_name}")
    print("=" * 70)

    print(f"\nExecuting: {' '.join(cmd)}", flush=True)
    print(f"Training script exists: {TRAIN_SCRIPT.exists()}", flush=True)

    result = subprocess.run(
        cmd,
        cwd=ROOT,
        check=True,
    )

    print(f"Training process exited with code: {result.returncode}", flush=True)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    experiment_definition = {
        "cv_glaciers": CV_GLACIERS,
        "test_glaciers": TEST_GLACIERS,
        "loss_configs": LOSS_CONFIGS,
        "base_args": BASE_ARGS,
        "n_runs": len(CV_GLACIERS) * len(LOSS_CONFIGS),
    }

    with open(OUTPUT_DIR / "experiment_config.json", "w") as f:
        json.dump(experiment_definition, f, indent=2)

    for val_glacier, config in itertools.product(
        CV_GLACIERS, LOSS_CONFIGS
    ):
        run_experiment(val_glacier, config)

    print("\nAll CV experiments completed.")


if __name__ == "__main__":
    main()
