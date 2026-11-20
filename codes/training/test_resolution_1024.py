
import json
import time
import torch

from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# ============================================================
# UAM-TRAFFICNET
# EXPERIMENT 02: 1024 RESOLUTION FEASIBILITY TEST
# ============================================================

ROOT = Path(r"D:\PhD_Urban_Traffic_Monitoring")

DATA = ROOT / "datasets" / "VisDrone_YOLO" / "visdrone.yaml"

PROJECT = ROOT / "experiments" / "baseline"

RESULTS = ROOT / "results" / "baseline"

# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "yolo11s.pt"

IMGSZ = 1024

EPOCHS = 1

BATCH = 1

DEVICE = 0

WORKERS = 0

SEED = 42

AMP = False

OPTIMIZER = "AdamW"

LR0 = 0.001

WEIGHT_DECAY = 0.0005

RUN_NAME = "YOLO11s_1024_smoke_test"

# ============================================================
# DIRECTORY SETUP
# ============================================================

PROJECT.mkdir(parents=True, exist_ok=True)

RESULTS.mkdir(parents=True, exist_ok=True)

# ============================================================
# ENVIRONMENT CHECK
# ============================================================

print("=" * 65)
print("UAM-TRAFFICNET: 1024 RESOLUTION FEASIBILITY TEST")
print("=" * 65)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU not detected.")

if not DATA.exists():
    raise FileNotFoundError(f"Dataset YAML missing: {DATA}")

print("GPU:", torch.cuda.get_device_name(DEVICE))

print(
    "Total VRAM:",
    round(
        torch.cuda.get_device_properties(DEVICE).total_memory
        / (1024 ** 3), 2
    ),
    "GB"
)

print("PyTorch:", torch.__version__)

# ============================================================
# GPU INITIALIZATION
# ============================================================

torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(DEVICE)

print("\nINITIAL GPU MEMORY")

print(
    "Allocated:",
    round(torch.cuda.memory_allocated(DEVICE) / 1024**2, 2),
    "MB"
)

# ============================================================
# LOAD ORIGINAL PRETRAINED MODEL
# ============================================================

print("\nLoading original pretrained YOLO11s...")

model = YOLO(MODEL)

print("Model loaded successfully.")

# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

config = {
    "experiment": "YOLO11s 1024 Resolution Feasibility",
    "model": MODEL,
    "resolution": IMGSZ,
    "epochs": EPOCHS,
    "batch_size": BATCH,
    "optimizer": OPTIMIZER,
    "learning_rate": LR0,
    "amp": AMP,
    "gpu": torch.cuda.get_device_name(DEVICE),
    "seed": SEED,
    "start_time": datetime.now().isoformat()
}

config_path = RESULTS / "resolution_1024_configuration.json"

with open(config_path, "w") as f:
    json.dump(config, f, indent=4)

# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 65)
print("STARTING 1024 x 1024 SMOKE TEST")
print("=" * 65)

start = time.time()

try:

    model.train(

        data=str(DATA),

        epochs=EPOCHS,

        imgsz=IMGSZ,

        batch=BATCH,

        device=DEVICE,

        workers=WORKERS,

        optimizer=OPTIMIZER,

        lr0=LR0,

        weight_decay=WEIGHT_DECAY,

        seed=SEED,

        amp=AMP,

        pretrained=True,

        cache=False,

        rect=False,

        mosaic=0.5,

        mixup=0.0,

        fliplr=0.5,

        flipud=0.0,

        degrees=0.0,

        translate=0.1,

        scale=0.5,

        max_det=500,

        project=str(PROJECT),

        name=RUN_NAME,

        exist_ok=False,

        save=True,

        save_period=1,

        plots=True,

        verbose=True,

        val=True

    )

    status = "SUCCESS"

except RuntimeError as error:

    status = "FAILED"

    print("\nTRAINING ERROR:")
    print(error)

    if "out of memory" in str(error).lower():

        print("\nGPU OUT OF MEMORY.")

        print("1024 resolution could not be completed.")

    else:

        print("\nPlease inspect the error before retrying.")

    torch.cuda.empty_cache()

    raise

finally:

    torch.cuda.synchronize()

    elapsed = time.time() - start

    allocated = (
        torch.cuda.max_memory_allocated(DEVICE) / 1024**3
    )

    reserved = (
        torch.cuda.max_memory_reserved(DEVICE) / 1024**3
    )

# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 65)

print("1024 RESOLUTION TEST SUMMARY")

print("=" * 65)

print("Status:", status)

print("Resolution:", IMGSZ)

print("Batch size:", BATCH)

print("Epochs:", EPOCHS)

print("Training time:", round(elapsed / 60, 2), "minutes")

print("Peak allocated GPU memory:", round(allocated, 3), "GB")

print("Peak reserved GPU memory:", round(reserved, 3), "GB")

report = {

    "status": status,

    "resolution": IMGSZ,

    "batch_size": BATCH,

    "epochs": EPOCHS,

    "training_time_minutes": round(elapsed / 60, 3),

    "peak_allocated_GB": round(allocated, 3),

    "peak_reserved_GB": round(reserved, 3),

    "gpu": torch.cuda.get_device_name(DEVICE),

    "timestamp": datetime.now().isoformat()

}

report_path = RESULTS / "resolution_1024_report.json"

with open(report_path, "w") as f:
    json.dump(report, f, indent=4)

print("\nReport saved:", report_path)

print("\n1024 RESOLUTION TEST FINISHED.")
