
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(r"D:\PhD_Urban_Traffic_Monitoring")

MODEL = (
    ROOT / "experiments" / "baseline" /
    "YOLO11s_1024_full" / "weights" / "best.pt"
)

DATA = (
    ROOT / "datasets" / "VisDrone_YOLO" /
    "visdrone.yaml"
)

OUTPUT = ROOT / "results" / "baseline" / "verified_validation"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("UAM-TRAFFICNET: STANDARD YOLO11s VALIDATION")
print("=" * 65)

model = YOLO(str(MODEL))

metrics = model.val(
    data=str(DATA),
    split="val",
    imgsz=1024,
    batch=1,
    device=0,
    conf=0.001,
    iou=0.7,
    max_det=1000,
    workers=0,
    plots=True,
    save_json=True,
    project=str(OUTPUT),
    name="YOLO11s_verified",
    exist_ok=True
)

print("\nFINAL VALIDATION RESULTS")

print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)

print("\nCLASS-WISE RESULTS")

for i, name in model.names.items():
    print(
        name,
        "AP50:",
        metrics.box.ap50[i]
    )

print("\nValidation completed.")
print("Results saved in:", OUTPUT)
