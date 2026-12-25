
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

warnings.filterwarnings("ignore")

# ============================================================
# UAM-TRAFFICNET
# CORRECTED OCCLUSION AND TRUNCATION EVALUATION
# No model training
# ============================================================

ROOT = Path(r"D:\PhD_Urban_Traffic_Monitoring")

IMAGE_DIR = (
    ROOT / "datasets" / "VisDrone" /
    "VisDrone2019-DET-val" / "images"
)

ANNOTATION_DIR = (
    ROOT / "datasets" / "VisDrone" /
    "VisDrone2019-DET-val" / "annotations"
)

MODEL_PATH = (
    ROOT / "experiments" / "baseline" /
    "YOLO11s_1024_full" / "weights" / "best.pt"
)

OUTPUT = (
    ROOT / "results" / "baseline" /
    "visibility_corrected"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

# ---------------- CONFIGURATION ----------------

IMG_SIZE = 1024
DEVICE = 0
INFERENCE_CONF = 0.001
OPERATING_CONF = 0.25
NMS_IOU = 0.70
MATCH_IOU = 0.50
MAX_DET = 1000

CLASS_MAP = {
    3: 0,
    4: 1,
    5: 2,
    6: 3,
    7: 4,
    8: 5,
    9: 6,
    10: 7
}

CLASS_NAMES = [
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor"
]

OCCLUSION_NAMES = {
    0: "No occlusion",
    1: "Partial occlusion",
    2: "Heavy occlusion"
}

TRUNCATION_NAMES = {
    0: "Non-truncated",
    1: "Truncated"
}


# ============================================================
# 1. IOU
# ============================================================

def calculate_iou(box, boxes):

    boxes = np.asarray(boxes, dtype=float)

    if boxes.size == 0:
        return np.empty(0, dtype=float)

    boxes = boxes.reshape(-1, 4)
    box = np.asarray(box, dtype=float).reshape(4)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])

    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = (
        np.maximum(0, x2 - x1) *
        np.maximum(0, y2 - y1)
    )

    area_box = (
        max(0, box[2] - box[0]) *
        max(0, box[3] - box[1])
    )

    area_boxes = (
        np.maximum(0, boxes[:, 2] - boxes[:, 0]) *
        np.maximum(0, boxes[:, 3] - boxes[:, 1])
    )

    union = area_box + area_boxes - intersection

    return intersection / np.maximum(union, 1e-12)


# ============================================================
# 2. READ VISDRONE ANNOTATIONS
# ============================================================

def read_annotations(path):

    valid = []
    ignored = []

    with open(path, "r") as file:

        for line in file:

            values = [
                int(v.strip())
                for v in line.strip().split(",")
            ]

            if len(values) != 8:
                continue

            x, y, w, h, score, category, truncation, occlusion = values

            if w <= 0 or h <= 0:
                continue

            box = np.array(
                [x, y, x + w, y + h],
                dtype=float
            )

            if score == 1 and category in CLASS_MAP:

                valid.append({
                    "box": box,
                    "class": CLASS_MAP[category],
                    "truncation": truncation,
                    "occlusion": occlusion
                })

            else:
                ignored.append(box)

    return valid, ignored


# ============================================================
# 3. LOAD EXISTING MODEL AND PREDICT
# ============================================================

def run_inference():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

    if not image_paths:
        raise FileNotFoundError(IMAGE_DIR)

    model = YOLO(str(MODEL_PATH))

    dataset = []

    print("Validation images:", len(image_paths))
    print("Loading existing best.pt...")

    for index, image_path in enumerate(image_paths, 1):

        annotation_path = (
            ANNOTATION_DIR / f"{image_path.stem}.txt"
        )

        if not annotation_path.exists():
            raise FileNotFoundError(annotation_path)

        gt, ignored = read_annotations(annotation_path)

        result = model.predict(
            source=str(image_path),
            imgsz=IMG_SIZE,
            conf=INFERENCE_CONF,
            iou=NMS_IOU,
            max_det=MAX_DET,
            device=DEVICE,
            verbose=False
        )[0]

        predictions = []

        if result.boxes is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            scores = result.boxes.conf.cpu().numpy()

            for box, cls, score in zip(boxes, classes, scores):

                if 0 <= cls < len(CLASS_NAMES):

                    predictions.append({
                        "box": np.asarray(box, dtype=float),
                        "class": int(cls),
                        "confidence": float(score)
                    })

        dataset.append({
            "image": image_path.name,
            "gt": gt,
            "ignored": ignored,
            "pred": predictions
        })

        if index % 25 == 0 or index == len(image_paths):
            print(f"Processed {index}/{len(image_paths)}")

    return dataset


# ============================================================
# 4. CONFIDENCE-RANKED AP AND FIXED-THRESHOLD METRICS
# ============================================================

def calculate_ap(records, number_gt):

    if number_gt == 0:
        return np.nan

    if not records:
        return 0.0

    records = sorted(
        records,
        key=lambda r: r["confidence"],
        reverse=True
    )

    tp = np.array([r["tp"] for r in records], dtype=float)
    fp = np.array([r["fp"] for r in records], dtype=float)

    tp = np.cumsum(tp)
    fp = np.cumsum(fp)

    recall = tp / number_gt
    precision = tp / np.maximum(tp + fp, 1e-12)

    recall_levels = np.linspace(0, 1, 101)

    interpolated = []

    for level in recall_levels:

        values = precision[recall >= level]

        interpolated.append(
            values.max() if len(values) else 0.0
        )

    return float(np.mean(interpolated))


def calculate_operating_metrics(records, number_gt):

    if number_gt == 0:
        return np.nan, np.nan, np.nan

    if not records:
        return 0.0, 0.0, 0.0

    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)

    precision = tp / max(tp + fp, 1e-12)
    recall = tp / number_gt

    f1 = (
        2 * precision * recall /
        max(precision + recall, 1e-12)
    )

    return precision, recall, f1


# ============================================================
# 5. EVALUATE ONE CLASS AND ONE VISIBILITY GROUP
# ============================================================


def evaluate_group(dataset, attribute, level, class_id):

    records = []
    total_gt = 0

    for image in dataset:

        gt = image["gt"]
        predictions = image["pred"]
        ignored = image["ignored"]

        selected = [
            obj for obj in gt
            if obj["class"] == class_id
            and obj[attribute] == level
        ]

        other_groups = [
            obj for obj in gt
            if obj["class"] == class_id
            and obj[attribute] != level
        ]

        total_gt += len(selected)

        selected_boxes = (
            np.asarray([obj["box"] for obj in selected])
            .reshape(-1, 4)
            if selected else np.empty((0, 4))
        )

        other_boxes = (
            np.asarray(other_groups_boxes)
            .reshape(-1, 4)
            if False else np.asarray(
                [obj["box"] for obj in other_groups],
                dtype=float
            ).reshape(-1, 4)
        )

        ignored_boxes = (
            np.asarray(ignored, dtype=float).reshape(-1, 4)
            if len(ignored) else np.empty((0, 4))
        )

        class_predictions = sorted(
            [
                p for p in predictions
                if p["class"] == class_id
            ],
            key=lambda p: p["confidence"],
            reverse=True
        )

        matched = np.zeros(len(selected), dtype=bool)

        for prediction in class_predictions:

            box = np.asarray(
                prediction["box"], dtype=float
            )

            confidence = prediction["confidence"]

            overlaps = calculate_iou(
                box, selected_boxes
            )

            # Find the best eligible UNMATCHED GT.
            unmatched_indices = np.where(~matched)[0]

            eligible_indices = unmatched_indices[
                overlaps[unmatched_indices] >= MATCH_IOU
            ]

            if len(eligible_indices):

                best_index = eligible_indices[
                    np.argmax(overlaps[eligible_indices])
                ]

                matched[best_index] = True

                records.append({
                    "confidence": confidence,
                    "tp": 1,
                    "fp": 0
                })

                continue

            # A prediction matching an already matched
            # selected object is a duplicate false positive.
            if (
                len(overlaps)
                and np.max(overlaps) >= MATCH_IOU
            ):

                records.append({
                    "confidence": confidence,
                    "tp": 0,
                    "fp": 1
                })

                continue

            # Ignore detections belonging to another
            # valid visibility group.
            other_overlap = calculate_iou(
                box, other_boxes
            )

            if (
                len(other_overlap)
                and np.max(other_overlap) >= MATCH_IOU
            ):
                continue

            # Ignore predictions overlapping ignored regions.
            ignore_overlap = calculate_iou(
                box, ignored_boxes
            )

            if (
                len(ignore_overlap)
                and np.max(ignore_overlap) >= MATCH_IOU
            ):
                continue

            # Remaining unmatched predictions are false positives.
            records.append({
                "confidence": confidence,
                "tp": 0,
                "fp": 1
            })

    ap = calculate_ap(records, total_gt)

    operating_records = [
        r for r in records
        if r["confidence"] >= OPERATING_CONF
    ]

    precision, recall, f1 = calculate_operating_metrics(
        operating_records,
        total_gt
    )

    return {
        "Ground_truth": total_gt,
        "Evaluated_detections": len(records),
        "AP50": ap,
        "Precision_at_0.25": precision,
        "Recall_at_0.25": recall,
        "F1_at_0.25": f1
    }

# ============================================================
# 6. GROUND-TRUTH DISTRIBUTION
# ============================================================

def create_ground_truth_table(dataset):

    rows = []

    for image in dataset:

        for obj in image["gt"]:

            rows.append({
                "Image": image["image"],
                "Class": CLASS_NAMES[obj["class"]],
                "Occlusion": obj["occlusion"],
                "Truncation": obj["truncation"]
            })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT / "ground_truth_visibility.csv",
        index=False
    )

    return df


# ============================================================
# 7. RUN GROUP EVALUATIONS
# ============================================================

def run_evaluation(dataset, annotations):

    all_rows = []

    configurations = [
        ("occlusion", OCCLUSION_NAMES),
        ("truncation", TRUNCATION_NAMES)
    ]

    for attribute, names in configurations:

        for level, condition in names.items():

            print(f"\n{attribute.upper()}: {condition}")

            class_rows = []

            for class_id, class_name in enumerate(CLASS_NAMES):

                result = evaluate_group(
                    dataset,
                    attribute,
                    level,
                    class_id
                )

                row = {
                    "Attribute": attribute,
                    "Level": level,
                    "Condition": condition,
                    "Class": class_name,
                    **result
                }

                all_rows.append(row)

                if result["Ground_truth"] > 0:
                    class_rows.append(row)

                print(
                    f"  {class_name}: "
                    f"GT={result['Ground_truth']}, "
                    f"AP50={result['AP50']:.4f}"
                )

            # Macro average over classes containing GT
            if class_rows:

                macro = {
                    "Attribute": attribute,
                    "Level": level,
                    "Condition": condition,
                    "Class": "Macro average",
                    "Ground_truth": sum(
                        r["Ground_truth"] for r in class_rows
                    ),
                    "Evaluated_detections": sum(
                        r["Evaluated_detections"] for r in class_rows
                    )
                }

                for metric in [
                    "AP50",
                    "Precision_at_0.25",
                    "Recall_at_0.25",
                    "F1_at_0.25"
                ]:

                    macro[metric] = float(np.mean([
                        r[metric] for r in class_rows
                    ]))

                all_rows.append(macro)

    results = pd.DataFrame(all_rows)

    results.to_csv(
        OUTPUT / "corrected_visibility_metrics.csv",
        index=False
    )

    return results


# ============================================================
# 8. GENERATE GRAPHS
# ============================================================

def generate_graphs(results, annotations):

    # Distribution plots
    for attribute, labels in [
        ("occlusion", OCCLUSION_NAMES),
        ("truncation", TRUNCATION_NAMES)
    ]:

        column = (
            "Occlusion" if attribute == "occlusion"
            else "Truncation"
        )

        counts = annotations[column].value_counts().sort_index()

        plt.figure(figsize=(8, 5))

        plt.bar(
            [labels.get(int(i), str(i)) for i in counts.index],
            counts.values
        )

        plt.ylabel("Ground-truth objects")
        plt.xlabel("Visibility condition")
        plt.title(f"{attribute.title()} distribution")
        plt.xticks(rotation=15)
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"{attribute}_distribution.png",
            dpi=300
        )

        plt.close()

        # Macro performance
        subset = results[
            (results["Attribute"] == attribute)
            & (results["Class"] == "Macro average")
        ]

        if subset.empty:
            continue

        metrics = [
            "AP50",
            "Precision_at_0.25",
            "Recall_at_0.25",
            "F1_at_0.25"
        ]

        plot_data = subset.set_index("Condition")[metrics]

        plot_data.columns = [
            "AP50",
            "Precision",
            "Recall",
            "F1"
        ]

        ax = plot_data.plot(
            kind="bar",
            figsize=(10, 6),
            width=0.8
        )

        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.set_title(
            f"YOLO11s performance by {attribute}"
        )
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)

        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"overall_{attribute}_performance.png",
            dpi=300
        )

        plt.close()

        # Class-wise AP50
        class_data = results[
            (results["Attribute"] == attribute)
            & (results["Class"] != "Macro average")
        ]

        pivot = class_data.pivot(
            index="Class",
            columns="Condition",
            values="AP50"
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(12, 6)
        )

        ax.set_ylabel("AP@50")
        ax.set_ylim(0, 1)
        ax.set_title(
            f"Class-wise AP@50 by {attribute}"
        )

        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)

        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"classwise_{attribute}_AP50.png",
            dpi=300
        )

        plt.close()


# ============================================================
# 9. EXCEL EXPORT
# ============================================================

def export_excel(results, annotations):

    path = (
        OUTPUT /
        "UAM_TrafficNet_Corrected_Visibility_Analysis.xlsx"
    )

    with pd.ExcelWriter(path, engine="openpyxl") as writer:

        results.to_excel(
            writer,
            sheet_name="All Metrics",
            index=False
        )

        annotations.to_excel(
            writer,
            sheet_name="Ground Truth",
            index=False
        )

        for attribute in ["occlusion", "truncation"]:

            subset = results[
                results["Attribute"] == attribute
            ]

            subset.to_excel(
                writer,
                sheet_name=attribute.title(),
                index=False
            )

    return path


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("UAM-TRAFFICNET")
    print("CORRECTED VISIBILITY EVALUATION")
    print("=" * 70)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    if not ANNOTATION_DIR.exists():
        raise FileNotFoundError(ANNOTATION_DIR)

    print("\nInference confidence:", INFERENCE_CONF)
    print("Operating confidence:", OPERATING_CONF)
    print("Matching IoU:", MATCH_IOU)

    dataset = run_inference()

    print("\nCreating ground-truth table...")

    annotations = create_ground_truth_table(dataset)

    print("\nRunning visibility evaluation...")

    results = run_evaluation(
        dataset,
        annotations
    )

    print("\nGenerating graphs...")

    generate_graphs(
        results,
        annotations
    )

    print("\nCreating Excel workbook...")

    excel_path = export_excel(
        results,
        annotations
    )

    print("\n" + "=" * 70)
    print("CORRECTED VISIBILITY ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nMACRO RESULTS")

    macro = results[
        results["Class"] == "Macro average"
    ]

    print(
        macro.to_string(index=False)
    )

    print("\nExcel:", excel_path)
    print("Output:", OUTPUT)

    print("\nNo training was performed.")
    print("Original best.pt was not modified.")


if __name__ == "__main__":
    main()
