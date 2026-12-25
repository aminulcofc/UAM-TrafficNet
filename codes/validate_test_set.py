
from pathlib import Path
import os

# Limit OpenMP and MKL threads
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import csv
import torch
from ultralytics import YOLO

# ============================================================
# UAM-TRAFFICNET: INDEPENDENT TEST SET EVALUATION
# ============================================================

ROOT = Path(r"D:\PhD_Urban_Traffic_Monitoring")

MODEL_PATH = (
    ROOT / "experiments" / "baseline" /
    "YOLO11s_1024_full" / "weights" / "best.pt"
)

DATA_PATH = (
    ROOT / "datasets" / "VisDrone_YOLO" /
    "visdrone.yaml"
)

OUTPUT = ROOT / "results" / "final_test"

OUTPUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# CONFIGURATION: MATCH PREVIOUS VALIDATION
# ------------------------------------------------------------

IMAGE_SIZE = 1024
BATCH_SIZE = 1
DEVICE = 0
CONFIDENCE = 0.001
IOU_THRESHOLD = 0.7
MAX_DETECTIONS = 1000

# ------------------------------------------------------------
# CHECK FILES AND ENVIRONMENT
# ------------------------------------------------------------

print("=" * 70)
print("UAM-TRAFFICNET: INDEPENDENT TEST SET EVALUATION")
print("=" * 70)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset YAML not found: {DATA_PATH}")

print("\nENVIRONMENT")
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

print("GPU:", torch.cuda.get_device_name(0))

print("\nEVALUATION CONFIGURATION")
print("Model:", MODEL_PATH)
print("Dataset:", DATA_PATH)
print("Split: TEST")
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Confidence:", CONFIDENCE)
print("IoU threshold:", IOU_THRESHOLD)
print("Maximum detections:", MAX_DETECTIONS)

# ------------------------------------------------------------
# LOAD EXISTING TRAINED MODEL
# ------------------------------------------------------------

print("\nLoading existing YOLO11s best.pt...")

model = YOLO(str(MODEL_PATH))

# ------------------------------------------------------------
# INDEPENDENT TEST EVALUATION
# ------------------------------------------------------------

print("\nStarting evaluation on 1,610 test images...")

metrics = model.val(
    data=str(DATA_PATH),
    split="test",
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device=DEVICE,
    conf=CONFIDENCE,
    iou=IOU_THRESHOLD,
    max_det=MAX_DETECTIONS,
    workers=0,
    plots=False,
    save_json=False,
    project=str(OUTPUT),
    name="YOLO11s_test",
    exist_ok=True
)

# ------------------------------------------------------------
# EXTRACT OVERALL METRICS
# ------------------------------------------------------------

results = {
    "model": "YOLO11s",
    "dataset": "VisDrone2019-DET",
    "split": "test",
    "image_size": IMAGE_SIZE,
    "images": 1610,
    "mAP50": float(metrics.box.map50),
    "mAP50_95": float(metrics.box.map),
    "precision": float(metrics.box.mp),
    "recall": float(metrics.box.mr),
    "classes": {}
}

# ------------------------------------------------------------
# CLASS-WISE PERFORMANCE
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CLASS-WISE TEST RESULTS")
print("=" * 70)

for class_id, class_name in model.names.items():

    class_result = {
        "AP50": float(metrics.box.ap50[class_id]),
        "AP50_95": float(metrics.box.ap[class_id].mean())
    }

    results["classes"][class_name] = class_result

    print(
        f"{class_name:20s} "
        f"AP50: {class_result['AP50']:.4f} "
        f"AP50-95: {class_result['AP50_95']:.4f}"
    )

# ------------------------------------------------------------
# SAVE JSON REPORT
# ------------------------------------------------------------

json_path = OUTPUT / "test_evaluation_summary.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

# ------------------------------------------------------------
# SAVE CLASS-WISE CSV
# ------------------------------------------------------------

csv_path = OUTPUT / "test_classwise_results.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Class",
        "AP50",
        "AP50-95"
    ])

    for class_name, values in results["classes"].items():

        writer.writerow([
            class_name,
            values["AP50"],
            values["AP50_95"]
        ])

# ------------------------------------------------------------
# FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL INDEPENDENT TEST RESULTS")
print("=" * 70)

print(f"mAP50:       {results['mAP50']:.4f}")
print(f"mAP50-95:    {results['mAP50_95']:.4f}")
print(f"Precision:   {results['precision']:.4f}")
print(f"Recall:      {results['recall']:.4f}")

print("\nOUTPUT FILES")
print("JSON:", json_path)
print("CSV:", csv_path)
print("Plots:", OUTPUT / "YOLO11s_test")

print("\nTEST EVALUATION COMPLETED")
print("No training performed.")
print("Original model weights unchanged.")
