
import os
import sys
import csv
import json
import time
import torch
import platform
import ultralytics

from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# ============================================================
# UAM-TRAFFICNET
# EXPERIMENT 01: YOLO11s BASELINE TRAINING
# ============================================================

PROJECT_DIR = Path(r"D:\PhD_Urban_Traffic_Monitoring")

DATASET_YAML = (
    PROJECT_DIR
    / "datasets"
    / "VisDrone_YOLO"
    / "visdrone.yaml"
)

EXPERIMENT_DIR = (
    PROJECT_DIR
    / "experiments"
    / "baseline"
)

RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "baseline"
)

# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

MODEL_NAME = "yolo11s.pt"

IMAGE_SIZE = 640

EPOCHS = 1

BATCH_SIZE = 1

DEVICE = 0

WORKERS = 0

SEED = 42

OPTIMIZER = "AdamW"

LEARNING_RATE = 0.001

WEIGHT_DECAY = 0.0005

PATIENCE = 20

AMP = True

PROJECT_NAME = "UAM_TrafficNet"

RUN_NAME = "YOLO11s_smoke_test"

# ============================================================
# DIRECTORY SETUP
# ============================================================

EXPERIMENT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# ENVIRONMENT VERIFICATION
# ============================================================

print("=" * 65)
print("UAM-TRAFFICNET: YOLO11s BASELINE")
print("=" * 65)

print("\nENVIRONMENT INFORMATION")

print("Python:", sys.version)

print("Platform:", platform.platform())

print("PyTorch:", torch.__version__)

print("Ultralytics:", ultralytics.__version__)

print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA GPU is unavailable. Training stopped."
    )

print("GPU:", torch.cuda.get_device_name(DEVICE))

gpu_properties = torch.cuda.get_device_properties(DEVICE)

print(
    "GPU memory:",
    round(
        gpu_properties.total_memory / (1024 ** 3),
        2
    ),
    "GB"
)

# ============================================================
# DATASET VERIFICATION
# ============================================================

print("\nDATASET VERIFICATION")

if not DATASET_YAML.exists():

    raise FileNotFoundError(
        f"Dataset YAML not found:\n{DATASET_YAML}"
    )

print("Dataset YAML:", DATASET_YAML)

print("Dataset exists: PASS")

# ============================================================
# TRAINING CONFIGURATION
# ============================================================

configuration = {

    "experiment": "YOLO11s Baseline",

    "model": MODEL_NAME,

    "dataset": str(DATASET_YAML),

    "image_size": IMAGE_SIZE,

    "epochs": EPOCHS,

    "batch_size": BATCH_SIZE,

    "device": DEVICE,

    "workers": WORKERS,

    "seed": SEED,

    "optimizer": OPTIMIZER,

    "learning_rate": LEARNING_RATE,

    "weight_decay": WEIGHT_DECAY,

    "amp": AMP,

    "gpu": torch.cuda.get_device_name(DEVICE),

    "pytorch": torch.__version__,

    "ultralytics": ultralytics.__version__,

    "start_time": datetime.now().isoformat()

}

config_path = EXPERIMENT_DIR / "training_configuration.json"

with open(config_path, "w") as file:

    json.dump(
        configuration,
        file,
        indent=4
    )

print("\nTRAINING CONFIGURATION")

for key, value in configuration.items():

    print(f"{key}: {value}")

# ============================================================
# GPU MEMORY MONITORING
# ============================================================

torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(DEVICE)

print("\nINITIAL GPU MEMORY")

print(
    "Allocated:",
    round(
        torch.cuda.memory_allocated(DEVICE) / (1024 ** 2),
        2
    ),
    "MB"
)

print(
    "Reserved:",
    round(
        torch.cuda.memory_reserved(DEVICE) / (1024 ** 2),
        2
    ),
    "MB"
)

# ============================================================
# LOAD PRETRAINED YOLO11s
# ============================================================

print("\nLOADING PRETRAINED YOLO11s MODEL")

model = YOLO(MODEL_NAME)

print("Model loaded successfully.")

# ============================================================
# START TRAINING
# ============================================================

print("\n" + "=" * 65)

print("STARTING ONE-EPOCH GPU SMOKE TEST")

print("=" * 65)

start_time = time.time()

try:

    results = model.train(

        data=str(DATASET_YAML),

        epochs=EPOCHS,

        imgsz=IMAGE_SIZE,

        batch=BATCH_SIZE,

        device=DEVICE,

        workers=WORKERS,

        optimizer=OPTIMIZER,

        lr0=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY,

        seed=SEED,

        patience=PATIENCE,

        amp=AMP,

        pretrained=True,

        cache=False,

        rect=False,

        cos_lr=False,

        close_mosaic=0,

        mosaic=0.5,

        mixup=0.0,

        hsv_h=0.015,

        hsv_s=0.7,

        hsv_v=0.4,

        fliplr=0.5,

        flipud=0.0,

        degrees=0.0,

        translate=0.1,

        scale=0.5,

        shear=0.0,

        perspective=0.0,

        project=str(EXPERIMENT_DIR),

        name=RUN_NAME,

        exist_ok=False,

        save=True,

        save_period=1,

        plots=True,

        verbose=True,

        val=True,

        split="val"

    )

except RuntimeError as error:

    print("\nTRAINING ERROR")

    print(error)

    print(
        "\nCheck GPU memory and training configuration."
    )

    raise

# ============================================================
# TRAINING COMPLETION
# ============================================================

end_time = time.time()

elapsed_time = end_time - start_time

print("\n" + "=" * 65)

print("TRAINING COMPLETED")

print("=" * 65)

print(
    "Training time:",
    round(elapsed_time / 60, 2),
    "minutes"
)

# ============================================================
# GPU MEMORY SUMMARY
# ============================================================

peak_allocated = (
    torch.cuda.max_memory_allocated(DEVICE)
    / (1024 ** 3)
)

peak_reserved = (
    torch.cuda.max_memory_reserved(DEVICE)
    / (1024 ** 3)
)

print("\nGPU MEMORY SUMMARY")

print(
    "Peak allocated memory:",
    round(peak_allocated, 3),
    "GB"
)

print(
    "Peak reserved memory:",
    round(peak_reserved, 3),
    "GB"
)

# ============================================================
# TRAINING OUTPUTS
# ============================================================

run_directory = Path(model.trainer.save_dir)

print("\nEXPERIMENT OUTPUT DIRECTORY")

print(run_directory)

print("\nIMPORTANT FILES")

print("Best model:", run_directory / "weights" / "best.pt")

print("Last model:", run_directory / "weights" / "last.pt")

print("Training results:", run_directory / "results.csv")

print("Training plots:", run_directory)

# ============================================================
# FINAL EXPERIMENT REPORT
# ============================================================

report = {

    "experiment": "YOLO11s Baseline Smoke Test",

    "status": "COMPLETED",

    "image_size": IMAGE_SIZE,

    "epochs": EPOCHS,

    "batch_size": BATCH_SIZE,

    "gpu": torch.cuda.get_device_name(DEVICE),

    "training_time_minutes": round(
        elapsed_time / 60,
        3
    ),

    "peak_gpu_allocated_GB": round(
        peak_allocated,
        3
    ),

    "peak_gpu_reserved_GB": round(
        peak_reserved,
        3
    ),

    "output_directory": str(run_directory),

    "best_weights": str(
        run_directory / "weights" / "best.pt"
    ),

    "last_weights": str(
        run_directory / "weights" / "last.pt"
    )

}

report_path = RESULTS_DIR / "baseline_smoke_test.json"

with open(report_path, "w") as file:

    json.dump(
        report,
        file,
        indent=4
    )

print("\nEXPERIMENT REPORT SAVED")

print(report_path)

print("\n" + "=" * 65)

print("UAM-TRAFFICNET BASELINE SMOKE TEST FINISHED")

print("=" * 65)
