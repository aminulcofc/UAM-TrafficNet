
from pathlib import Path
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

# ============================================================
# UAM-TRAFFICNET: YOLO11s OBJECT-SIZE DIAGNOSTIC ANALYSIS
# ============================================================

ROOT = Path(r"D:\PhD_Urban_Traffic_Monitoring")

DATASET = ROOT / "datasets" / "VisDrone" / "VisDrone2019-DET-val"
MODEL_PATH = (
    ROOT / "experiments" / "baseline" /
    "YOLO11s_1024_full" / "weights" / "best.pt"
)

OUTPUT = ROOT / "results" / "baseline" / "object_size_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 1024
CONF = 0.001
IOU_MATCH = 0.50
DEVICE = 0

# Original VisDrone category ID -> model class ID
CLASS_MAP = {
    3: 0,   # bicycle
    4: 1,   # car
    5: 2,   # van
    6: 3,   # truck
    7: 4,   # tricycle
    8: 5,   # awning-tricycle
    9: 6,   # bus
    10: 7   # motor
}

CLASS_NAMES = [
    "bicycle", "car", "van", "truck",
    "tricycle", "awning-tricycle", "bus", "motor"
]

# COCO-style area thresholds, applied to original image boxes
SIZE_RANGES = {
    "Small": (0, 1024),
    "Medium": (1024, 9216),
    "Large": (9216, float("inf"))
}


def box_iou(box, boxes):
    if len(boxes) == 0:
        return np.array([])

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter = np.maximum(0, x2-x1) * np.maximum(0, y2-y1)

    area1 = max(0, box[2]-box[0]) * max(0, box[3]-box[1])
    area2 = (
        np.maximum(0, boxes[:, 2]-boxes[:, 0]) *
        np.maximum(0, boxes[:, 3]-boxes[:, 1])
    )

    return inter / np.maximum(area1 + area2 - inter, 1e-9)


def read_annotations(annotation_file):
    valid = []
    ignored = []

    with open(annotation_file, "r") as f:
        for line in f:
            values = [int(v.strip()) for v in line.split(",")]

            if len(values) != 8:
                continue

            x, y, w, h, score, category, truncation, occlusion = values

            if w <= 0 or h <= 0:
                continue

            box = [x, y, x+w, y+h]
            area = w * h

            if score == 1 and category in CLASS_MAP:
                valid.append({
                    "box": box,
                    "class": CLASS_MAP[category],
                    "area": area,
                    "truncation": truncation,
                    "occlusion": occlusion
                })
            else:
                # Non-target and ignored annotations are retained
                # for the purpose of suppressing invalid FP penalties.
                ignored.append(box)

    return valid, ignored


def calculate_ap(records, n_gt):
    if n_gt == 0:
        return np.nan, np.nan

    if len(records) == 0:
        return 0.0, 0.0

    records.sort(key=lambda x: x[0], reverse=True)

    tp = np.array([r[1] for r in records])
    fp = np.array([r[2] for r in records])

    tp = np.cumsum(tp)
    fp = np.cumsum(fp)

    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)

    # 101-point interpolated AP
    recall_levels = np.linspace(0, 1, 101)
    interpolated = []

    for r in recall_levels:
        values = precision[recall >= r]
        interpolated.append(values.max() if len(values) else 0)

    ap = np.mean(interpolated)

    final_recall = recall[-1]

    return float(ap), float(final_recall)


def main():

    print("=" * 65)
    print("UAM-TRAFFICNET: OBJECT SIZE ANALYSIS")
    print("=" * 65)

    assert MODEL_PATH.exists(), f"Missing model: {MODEL_PATH}"

    image_dir = DATASET / "images"
    annotation_dir = DATASET / "annotations"

    images = sorted(image_dir.glob("*.jpg"))

    print("Validation images:", len(images))
    print("Loading YOLO11s best.pt...")

    model = YOLO(str(MODEL_PATH))

    all_gt = []
    all_predictions = []
    all_ignored = []
    object_records = []

    for index, image_path in enumerate(images, 1):

        annotation_path = annotation_dir / (image_path.stem + ".txt")

        if not annotation_path.exists():
            raise FileNotFoundError(annotation_path)

        gt, ignored = read_annotations(annotation_path)

        with Image.open(image_path) as im:
            width, height = im.size

        prediction = model.predict(
            source=str(image_path),
            imgsz=IMG_SIZE,
            conf=CONF,
            iou=0.7,
            device=DEVICE,
            max_det=1000,
            verbose=False
        )[0]

        pred_list = []

        if prediction.boxes is not None:
            boxes = prediction.boxes.xyxy.cpu().numpy()
            classes = prediction.boxes.cls.cpu().numpy().astype(int)
            scores = prediction.boxes.conf.cpu().numpy()

            for box, cls, conf in zip(boxes, classes, scores):
                pred_list.append({
                    "box": box,
                    "class": int(cls),
                    "score": float(conf)
                })

        all_gt.append(gt)
        all_predictions.append(pred_list)
        all_ignored.append(ignored)

        for obj in gt:
            area = obj["area"]
            size = next(
                name for name, (low, high) in SIZE_RANGES.items()
                if low <= area < high
            )

            object_records.append({
                "image": image_path.name,
                "class": CLASS_NAMES[obj["class"]],
                "width": obj["box"][2] - obj["box"][0],
                "height": obj["box"][3] - obj["box"][1],
                "area": area,
                "size": size,
                "truncation": obj["truncation"],
                "occlusion": obj["occlusion"]
            })

        if index % 25 == 0 or index == len(images):
            print(f"Processed {index}/{len(images)} images")

    # --------------------------------------------------------
    # OBJECT DISTRIBUTION
    # --------------------------------------------------------

    df = pd.DataFrame(object_records)

    df.to_csv(
        OUTPUT / "ground_truth_object_distribution.csv",
        index=False
    )

    distribution = (
        df.groupby(["size", "class"])
        .size()
        .reset_index(name="objects")
    )

    # --------------------------------------------------------
    # SIZE-WISE AP50
    # --------------------------------------------------------

    results = []

    for size_name, (low, high) in SIZE_RANGES.items():

        for cls in range(len(CLASS_NAMES)):

            records = []
            n_gt = 0

            for image_index, gt_objects in enumerate(all_gt):

                class_gt = [
                    obj for obj in gt_objects
                    if obj["class"] == cls
                    and low <= obj["area"] < high
                ]

                other_gt = [
                    obj for obj in gt_objects
                    if obj["class"] == cls
                    and not (low <= obj["area"] < high)
                ]

                n_gt += len(class_gt)

                matched = np.zeros(len(class_gt), dtype=bool)

                predictions = [
                    p for p in all_predictions[image_index]
                    if p["class"] == cls
                ]

                predictions.sort(
                    key=lambda p: p["score"],
                    reverse=True
                )

                for pred in predictions:

                    overlaps = box_iou(
                        pred["box"],
                        np.array([o["box"] for o in class_gt])
                        if class_gt else np.empty((0, 4))
                    )

                    best = np.argmax(overlaps) if len(overlaps) else -1

                    if best >= 0 and overlaps[best] >= IOU_MATCH:
                        if not matched[best]:
                            matched[best] = True
                            records.append(
                                (pred["score"], 1, 0)
                            )
                        else:
                            records.append(
                                (pred["score"], 0, 1)
                            )
                        continue

                    # Ignore predictions overlapping ground truth
                    # outside the current size group.
                    other_boxes = np.array(
                        [o["box"] for o in other_gt]
                    ) if other_gt else np.empty((0, 4))

                    other_overlap = box_iou(
                        pred["box"], other_boxes
                    )

                    if len(other_overlap) and other_overlap.max() >= IOU_MATCH:
                        continue

                    # Ignore detections overlapping ignored annotations.
                    ignored_boxes = np.array(
                        all_ignored[image_index]
                    ) if all_ignored[image_index] else np.empty((0, 4))

                    ignored_overlap = box_iou(
                        pred["box"], ignored_boxes
                    )

                    if len(ignored_overlap) and ignored_overlap.max() >= IOU_MATCH:
                        continue

                    records.append((pred["score"], 0, 1))

            ap, recall = calculate_ap(records, n_gt)

            results.append({
                "size": size_name,
                "class": CLASS_NAMES[cls],
                "ground_truth": n_gt,
                "AP50": ap,
                "Recall": recall
            })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT / "size_wise_AP50.csv",
        index=False
    )

    # --------------------------------------------------------
    # SIZE SUMMARY
    # --------------------------------------------------------

    summary = (
        result_df.groupby("size")
        .apply(
            lambda x: pd.Series({
                "Ground_truth": x["ground_truth"].sum(),
                "Macro_AP50": x["AP50"].mean(),
                "Macro_Recall": x["Recall"].mean()
            }),
            include_groups=False
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT / "size_wise_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # GRAPHS
    # --------------------------------------------------------

    size_order = ["Small", "Medium", "Large"]

    counts = df["size"].value_counts().reindex(
        size_order, fill_value=0
    )

    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar")
    plt.ylabel("Number of ground-truth objects")
    plt.xlabel("Object size")
    plt.title("VisDrone Validation: Object Size Distribution")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(
        OUTPUT / "object_size_distribution.png",
        dpi=300
    )
    plt.close()

    pivot = result_df.pivot(
        index="class",
        columns="size",
        values="AP50"
    ).reindex(columns=size_order)

    plt.figure(figsize=(12, 6))
    pivot.plot(kind="bar", figsize=(12, 6))
    plt.ylabel("AP@50")
    plt.xlabel("Vehicle class")
    plt.title("YOLO11s: Class-wise AP by Object Size")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(
        OUTPUT / "classwise_size_AP50.png",
        dpi=300
    )
    plt.close("all")

    # --------------------------------------------------------
    # EXCEL REPORT
    # --------------------------------------------------------

    with pd.ExcelWriter(
        OUTPUT / "UAM_TrafficNet_Object_Size_Analysis.xlsx"
    ) as writer:

        df.to_excel(
            writer, sheet_name="Ground Truth", index=False
        )

        distribution.to_excel(
            writer, sheet_name="Class Distribution", index=False
        )

        result_df.to_excel(
            writer, sheet_name="Class Size AP50", index=False
        )

        summary.to_excel(
            writer, sheet_name="Size Summary", index=False
        )

    print("\n" + "=" * 65)
    print("OBJECT SIZE ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nSIZE SUMMARY")
    print(summary.to_string(index=False))

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT)


if __name__ == "__main__":
    main()
