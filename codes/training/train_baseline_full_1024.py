"""
UAM-TrafficNet: YOLO11s full baseline training at 1024 x 1024.

Hardware target: NVIDIA GTX 1650, 4 GB VRAM.
Existing smoke-test scripts are not modified.

New run output:
experiments/baseline/YOLO11s_1024_full/

If training is interrupted and last.pt exists:
1. Change RESUME below to True.
2. Run this script again.
"""

import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO


# ------------------------- PATHS -------------------------

ROOT = Path(r"D:\PhD_Urban_Traffic_Monitoring")
DATA_YAML = ROOT / "datasets" / "VisDrone_YOLO" / "visdrone.yaml"

EXPERIMENTS_DIR = ROOT / "experiments" / "baseline"
RUN_NAME = "YOLO11s_1024_full"
RUN_DIR = EXPERIMENTS_DIR / RUN_NAME

REPORTS_DIR = ROOT / "results" / "baseline"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------- CONFIGURATION ---------------------

MODEL_WEIGHTS = "yolo11s.pt"

EPOCHS = 200
IMAGE_SIZE = 1024
BATCH_SIZE = 1
DEVICE = 0
WORKERS = 0
SEED = 42

OPTIMIZER = "AdamW"
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0005

# Match the existing 1024 smoke test initially.
# AMP can be benchmarked separately after this baseline.
AMP = False

PATIENCE = 30
SAVE_PERIOD = 10

# False = start a new run.
# True = resume the existing run from weights/last.pt.
RESUME = False

# Keep augmentation settings consistent with the 1024 smoke test.
MOSAIC = 0.5
MIXUP = 0.0
FLIPLR = 0.5
FLIPUD = 0.0
DEGREES = 0.0
TRANSLATE = 0.1
SCALE = 0.5
CLOSE_MOSAIC = 10


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def main() -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("UAM-TRAFFICNET | YOLO11s FULL BASELINE | 1024 x 1024")
    print("=" * 70)

    # Dataset checks
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

    for split in ("train", "val"):
        image_dir = ROOT / "datasets" / "VisDrone_YOLO" / "images" / split
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} image directory: {image_dir}")

    # GPU checks
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Training stopped.")

    if DEVICE >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {DEVICE} is not available.")

    gpu = torch.cuda.get_device_name(DEVICE)
    props = torch.cuda.get_device_properties(DEVICE)
    vram_gb = props.total_memory / (1024 ** 3)

    print("\nENVIRONMENT")
    print("Python:", sys.version.replace("\n", " "))
    print("Platform:", platform.platform())
    print("PyTorch:", torch.__version__)
    print("Ultralytics:", ultralytics.__version__)
    print("GPU:", gpu)
    print("VRAM:", round(vram_gb, 2), "GB")
    print("Dataset:", DATA_YAML)

    if not RESUME and RUN_DIR.exists():
        raise FileExistsError(
            f"Run directory already exists:\n{RUN_DIR}\n"
            "The script will not overwrite previous results. "
            "Rename RUN_NAME for a fresh experiment, or set RESUME=True "
            "if this is an interrupted run with last.pt."
        )

    if RESUME:
        checkpoint = RUN_DIR / "weights" / "last.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Cannot resume; checkpoint not found: {checkpoint}")
        model_source = str(checkpoint)
        train_args = {"resume": True}
        print("\nRESUMING FROM:", checkpoint)
    else:
        model_source = MODEL_WEIGHTS
        train_args = {
            "data": str(DATA_YAML),
            "epochs": EPOCHS,
            "imgsz": IMAGE_SIZE,
            "batch": BATCH_SIZE,
            "device": DEVICE,
            "workers": WORKERS,
            "optimizer": OPTIMIZER,
            "lr0": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "seed": SEED,
            "deterministic": True,
            "patience": PATIENCE,
            "amp": AMP,
            "pretrained": True,
            "cache": False,
            "rect": False,
            "cos_lr": True,
            "close_mosaic": CLOSE_MOSAIC,
            "mosaic": MOSAIC,
            "mixup": MIXUP,
            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            "fliplr": FLIPLR,
            "flipud": FLIPUD,
            "degrees": DEGREES,
            "translate": TRANSLATE,
            "scale": SCALE,
            "project": str(EXPERIMENTS_DIR),
            "name": RUN_NAME,
            "exist_ok": False,
            "save": True,
            "save_period": SAVE_PERIOD,
            "plots": True,
            "verbose": True,
            "val": True,
            "split": "val",
        }

    configuration = {
        "experiment": "YOLO11s full baseline at 1024 resolution",
        "model": model_source,
        "dataset_yaml": str(DATA_YAML),
        "target_epochs": EPOCHS,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "device": DEVICE,
        "workers": WORKERS,
        "seed": SEED,
        "optimizer": OPTIMIZER,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "amp": AMP,
        "patience": PATIENCE,
        "save_period": SAVE_PERIOD,
        "resume": RESUME,
        "gpu": gpu,
        "vram_gb": round(vram_gb, 3),
        "pytorch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "start_time": datetime.now().isoformat(),
    }

    config_path = REPORTS_DIR / "YOLO11s_1024_full_configuration.json"
    save_json(config_path, configuration)

    print("\nTRAINING PLAN")
    print(f"Epoch target: {EPOCHS}")
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"AMP: {AMP}")
    print(f"Early-stopping patience: {PATIENCE}")
    print(f"Checkpoint interval: every {SAVE_PERIOD} epochs")
    print("Output directory:", RUN_DIR)
    print("\nLoading model:", model_source)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)

    model = YOLO(model_source)
    start = time.time()
    status = "FAILED"
    error_message = None

    try:
        model.train(**train_args)
        status = "COMPLETED"
        print("\nTraining process completed.")
    except KeyboardInterrupt:
        status = "INTERRUPTED"
        error_message = "Interrupted by user. Check whether last.pt was saved."
        print("\nTraining interrupted. Do not delete the run directory.")
        raise
    except RuntimeError as exc:
        error_message = str(exc)
        print("\nTRAINING ERROR:", error_message)
        if "out of memory" in error_message.lower():
            print(
                "CUDA out of memory. Do not repeatedly retry unchanged. "
                "Review the traceback and GPU memory before changing settings."
            )
        raise
    finally:
        elapsed = time.time() - start
        if torch.cuda.is_available():
            torch.cuda.synchronize(DEVICE)
            peak_allocated = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3)
            peak_reserved = torch.cuda.max_memory_reserved(DEVICE) / (1024 ** 3)
        else:
            peak_allocated = None
            peak_reserved = None

        report = {
            "experiment": "YOLO11s full baseline at 1024 resolution",
            "status": status,
            "error": error_message,
            "target_epochs": EPOCHS,
            "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "amp": AMP,
            "gpu": gpu,
            "vram_gb": round(vram_gb, 3),
            "elapsed_minutes_this_session": round(elapsed / 60, 3),
            "peak_gpu_allocated_gb": (
                round(peak_allocated, 3) if peak_allocated is not None else None
            ),
            "peak_gpu_reserved_gb": (
                round(peak_reserved, 3) if peak_reserved is not None else None
            ),
            "run_directory": str(RUN_DIR),
            "best_weights": str(RUN_DIR / "weights" / "best.pt"),
            "last_weights": str(RUN_DIR / "weights" / "last.pt"),
            "results_csv": str(RUN_DIR / "results.csv"),
            "timestamp": datetime.now().isoformat(),
        }
        save_json(REPORTS_DIR / "YOLO11s_1024_full_report.json", report)

        print("\nSESSION SUMMARY")
        print("Status:", status)
        print("Elapsed time (minutes):", round(elapsed / 60, 2))
        print("Peak allocated VRAM (GB):", report["peak_gpu_allocated_gb"])
        print("Peak reserved VRAM (GB):", report["peak_gpu_reserved_gb"])
        print("Report:", REPORTS_DIR / "YOLO11s_1024_full_report.json")

    print("\nTraining script finished.")


if __name__ == "__main__":
    main()
