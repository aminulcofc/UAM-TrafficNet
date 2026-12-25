
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

warnings.filterwarnings("ignore")

# ============================================================
# UAM-TRAFFICNET
# YOLO11s OCCLUSION AND TRUNCATION ANALYSIS
# Corrected evaluation version
# ============================================================

ROOT = Path(r"D:\PhD_Urban_Traffic_Monitoring")

DATASET = ROOT / "datasets" / "VisDrone" / "VisDrone2019-DET-val"

MODEL_PATH = (
    ROOT / "experiments" / "baseline" /
    "YOLO11s_1024_full" / "weights" / "best.pt"
)

OUTPUT = (
    ROOT / "results" / "baseline" /
    "occlusion_truncation_analysis"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

IMG_SIZE = 1024
CONF_THRESHOLD = 0.001
NMS_IOU = 0.70
MATCH_IOU = 0.50
DEVICE = 0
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

# VisDrone visibility attributes
OCCLUSION_LABELS = {
    0: "No occlusion",
    1: "Partial occlusion",
    2: "Heavy occlusion"
}

TRUNCATION_LABELS = {
    0: "No truncation",
    1: "Partial truncation",
    2: "Heavy truncation"
}


# ============================================================
# 1. READ ORIGINAL VISDRONE ANNOTATIONS
# ============================================================

def read_annotations(annotation_path):

    valid_objects = []
    ignored_boxes = []

    with open(annotation_path, "r") as file:

        for line in file:

            values = [
                int(value.strip())
                for value in line.strip().split(",")
            ]

            if len(values) != 8:
                continue

            x, y, w, h, score, category, truncation, occlusion = values

            if w <= 0 or h <= 0:
                continue

            box = np.array(
                [x, y, x + w, y + h],
                dtype=np.float64
            )

            if score == 1 and category in CLASS_MAP:

                valid_objects.append({
                    "box": box,
                    "class": CLASS_MAP[category],
                    "truncation": truncation,
                    "occlusion": occlusion
                })

            else:
                # Preserve ignored and non-target annotations
                ignored_boxes.append(box)

    return valid_objects, ignored_boxes


# ============================================================
# 2. ROBUST IOU CALCULATION
# ============================================================

def calculate_iou(box, boxes):

    boxes = np.asarray(boxes, dtype=np.float64)

    if boxes.size == 0:
        return np.array([], dtype=np.float64)

    boxes = boxes.reshape(-1, 4)
    box = np.asarray(box, dtype=np.float64).reshape(4)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])

    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = (
        np.maximum(0, x2 - x1) *
        np.maximum(0, y2 - y1)
    )

    area1 = (
        max(0, box[2] - box[0]) *
        max(0, box[3] - box[1])
    )

    area2 = (
        np.maximum(0, boxes[:, 2] - boxes[:, 0]) *
        np.maximum(0, boxes[:, 3] - boxes[:, 1])
    )

    union = area1 + area2 - intersection

    return intersection / np.maximum(union, 1e-12)


# ============================================================
# 3. INTERPOLATED AP@50
# ============================================================

def calculate_metrics(records, number_gt):

    if number_gt == 0:
        return {
            "Ground_truth": 0,
            "Detections": len(records),
            "AP50": np.nan,
            "Precision": np.nan,
            "Recall": np.nan,
            "F1": np.nan
        }

    if len(records) == 0:
        return {
            "Ground_truth": number_gt,
            "Detections": 0,
            "AP50": 0.0,
            "Precision": 0.0,
            "Recall": 0.0,
            "F1": 0.0
        }

    records = sorted(
        records,
        key=lambda item: item["confidence"],
        reverse=True
    )

    tp = np.array(
        [item["tp"] for item in records],
        dtype=np.float64
    )

    fp = np.array(
        [item["fp"] for item in records],
        dtype=np.float64
    )

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)

    recall_curve = cumulative_tp / number_gt

    precision_curve = (
        cumulative_tp /
        np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    )

    # 101-point interpolated AP
    recall_levels = np.linspace(0, 1, 101)

    interpolated_precision = []

    for level in recall_levels:

        valid = precision_curve[recall_curve >= level]

        interpolated_precision.append(
            valid.max() if len(valid) else 0.0
        )

    ap = float(np.mean(interpolated_precision))

    # Final point of the confidence-ranked prediction list
    precision = float(precision_curve[-1])
    recall = float(recall_curve[-1])

    f1 = (
        2 * precision * recall /
        max(precision + recall, 1e-12)
    )

    return {
        "Ground_truth": number_gt,
        "Detections": len(records),
        "AP50": ap,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


# ============================================================
# 4. EVALUATE A SINGLE CLASS AND ATTRIBUTE GROUP
# ============================================================

def evaluate_class_group(
    images_data,
    attribute,
    level,
    class_id
):

    records = []
    total_gt = 0

    for data in images_data:

        gt_objects = data["gt"]
        predictions = data["pred"]
        ignored_boxes = data["ignored"]

        # Ground-truth objects in the selected group
        selected_gt = [
            obj for obj in gt_objects
            if obj["class"] == class_id
            and obj[attribute] == level
        ]

        # Other visibility groups of the same class.
        # These should not be counted as false positives.
        other_gt = [
            obj for obj in gt_objects
            if obj["class"] == class_id
            and obj[attribute] != level
        ]

        total_gt += len(selected_gt)

        matched = np.zeros(len(selected_gt), dtype=bool)

        # Predictions of the selected class
        class_predictions = [
            prediction for prediction in predictions
            if prediction["class"] == class_id
        ]

        class_predictions.sort(
            key=lambda prediction: prediction["confidence"],
            reverse=True
        )

        selected_boxes = (
            np.array([obj["box"] for obj in selected_gt])
            if selected_gt else np.empty((0, 4))
        )

        other_boxes = (
            np.array([obj["box"] for obj in other_gt])
            if other_gt else np.empty((0, 4))
        )

        ignored_boxes = np.asarray(
            ignored_boxes, dtype=np.float64
        ).reshape(-1, 4)

        for prediction in class_predictions:

            pred_box = prediction["box"]

            overlaps = calculate_iou(
                pred_box, selected_boxes
            )

            best_index = (
                int(np.argmax(overlaps))
                if len(overlaps) else -1
            )

            # Match to selected visibility group
            if best_index >= 0 and overlaps[best_index] >= MATCH_IOU:

                if not matched[best_index]:

                    matched[best_index] = True

                    records.append({
                        "confidence": prediction["confidence"],
                        "tp": 1,
                        "fp": 0
                    })

                else:

                    records.append({
                        "confidence": prediction["confidence"],
                        "tp": 0,
                        "fp": 1
                    })

                continue

            # A detection belonging to another visibility group
            # should not be penalized in this subgroup.
            other_overlap = calculate_iou(
                pred_box, other_boxes
            )

            if (
                len(other_overlap)
                and other_overlap.max() >= MATCH_IOU
            ):
                continue

            # Ignore regions should not generate false positives.
            ignore_overlap = calculate_iou(
                pred_box, ignored_boxes
            )

            if (
                len(ignore_overlap)
                and ignore_overlap.max() >= MATCH_IOU
            ):
                continue

            # Unmatched detection
            records.append({
                "confidence": prediction["confidence"],
                "tp": 0,
                "fp": 1
            })

    return calculate_metrics(records, total_gt)


# ============================================================
# 5. INFERENCE ON VALIDATION DATASET
# ============================================================

def run_inference():

    image_dir = DATASET / "images"
    annotation_dir = DATASET / "annotations"

    image_paths = sorted(image_dir.glob("*.jpg"))

    if not image_paths:
        raise FileNotFoundError(
            f"No validation images found: {image_dir}"
        )

    print("Validation images:", len(image_paths))

    model = YOLO(str(MODEL_PATH))

    images_data = []

    for index, image_path in enumerate(image_paths, 1):

        annotation_path = (
            annotation_dir / (image_path.stem + ".txt")
        )

        if not annotation_path.exists():
            raise FileNotFoundError(annotation_path)

        gt, ignored = read_annotations(annotation_path)

        result = model.predict(
            source=str(image_path),
            imgsz=IMG_SIZE,
            conf=CONF_THRESHOLD,
            iou=NMS_IOU,
            device=DEVICE,
            max_det=MAX_DET,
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

        images_data.append({
            "image": image_path.name,
            "gt": gt,
            "pred": predictions,
            "ignored": ignored
        })

        if index % 25 == 0 or index == len(image_paths):

            print(
                f"Processed {index}/{len(image_paths)} images"
            )

    return images_data


# ============================================================
# 6. GROUND-TRUTH ATTRIBUTE REPORT
# ============================================================

def create_annotation_report(images_data):

    rows = []

    for data in images_data:

        for obj in data["gt"]:

            rows.append({
                "Image": data["image"],
                "Class": CLASS_NAMES[obj["class"]],
                "Occlusion": obj["occlusion"],
                "Truncation": obj["truncation"],
                "Box_width": obj["box"][2] - obj["box"][0],
                "Box_height": obj["box"][3] - obj["box"][1]
            })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT / "ground_truth_visibility_annotations.csv",
        index=False
    )

    return df


# ============================================================
# 7. RUN OCCLUSION AND TRUNCATION EVALUATION
# ============================================================

def run_attribute_analysis(images_data, annotation_df):

    all_results = []

    attributes = {
        "occlusion": OCCLUSION_LABELS,
        "truncation": TRUNCATION_LABELS
    }

    for attribute, labels in attributes.items():

        observed_levels = sorted(
            annotation_df[
                "Occlusion" if attribute == "occlusion"
                else "Truncation"
            ].unique()
        )

        print(f"\nEvaluating {attribute.upper()}")

        for level in observed_levels:

            level = int(level)

            condition = labels.get(
                level, f"Level {level}"
            )

            print(f"  Evaluating: {condition}")

            class_results = []

            for class_id, class_name in enumerate(CLASS_NAMES):

                metrics = evaluate_class_group(
                    images_data,
                    attribute,
                    level,
                    class_id
                )

                row = {
                    "Attribute": attribute,
                    "Level": level,
                    "Condition": condition,
                    "Class": class_name,
                    **metrics
                }

                all_results.append(row)
                class_results.append(row)

            # Macro averages over classes with ground truth
            valid_classes = [
                row for row in class_results
                if row["Ground_truth"] > 0
            ]

            macro = {
                "Attribute": attribute,
                "Level": level,
                "Condition": condition,
                "Class": "Macro average",
                "Ground_truth": sum(
                    row["Ground_truth"]
                    for row in valid_classes
                ),
                "Detections": sum(
                    row["Detections"]
                    for row in valid_classes
                ),
                "AP50": np.mean([
                    row["AP50"] for row in valid_classes
                ]) if valid_classes else np.nan,
                "Precision": np.mean([
                    row["Precision"] for row in valid_classes
                ]) if valid_classes else np.nan,
                "Recall": np.mean([
                    row["Recall"] for row in valid_classes
                ]) if valid_classes else np.nan,
                "F1": np.mean([
                    row["F1"] for row in valid_classes
                ]) if valid_classes else np.nan
            }

            all_results.append(macro)

            print(
                f"    Ground truth: {macro['Ground_truth']}"
            )

            print(
                f"    Macro AP50: {macro['AP50']:.4f}"
            )

            print(
                f"    Macro Recall: {macro['Recall']:.4f}"
            )

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT / "occlusion_truncation_metrics.csv",
        index=False
    )

    return results_df


# ============================================================
# 8. GENERATE DISTRIBUTION GRAPHS
# ============================================================

def generate_distribution_graphs(annotation_df):

    # Occlusion distribution
    occlusion_counts = (
        annotation_df["Occlusion"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        [OCCLUSION_LABELS.get(i, str(i))
         for i in occlusion_counts.index],
        occlusion_counts.values
    )

    plt.xlabel("Occlusion level")
    plt.ylabel("Number of vehicles")
    plt.title("VisDrone Validation: Occlusion Distribution")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "occlusion_distribution.png",
        dpi=300
    )

    plt.close()

    # Truncation distribution
    truncation_counts = (
        annotation_df["Truncation"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        [TRUNCATION_LABELS.get(i, str(i))
         for i in truncation_counts.index],
        truncation_counts.values
    )

    plt.xlabel("Truncation level")
    plt.ylabel("Number of vehicles")
    plt.title("VisDrone Validation: Truncation Distribution")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "truncation_distribution.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 9. GENERATE CLASS-WISE PERFORMANCE GRAPHS
# ============================================================

def generate_classwise_graphs(results_df):

    for attribute in ["occlusion", "truncation"]:

        subset = results_df[
            (results_df["Attribute"] == attribute) &
            (results_df["Class"] != "Macro average")
        ].copy()

        if subset.empty:
            continue

        pivot = subset.pivot(
            index="Class",
            columns="Condition",
            values="AP50"
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(12, 6),
            width=0.8
        )

        ax.set_xlabel("Vehicle class")
        ax.set_ylabel("AP@50")
        ax.set_ylim(0, 1)

        ax.set_title(
            f"YOLO11s: Class-wise AP@50 by {attribute.title()}"
        )

        ax.tick_params(
            axis="x",
            rotation=30
        )

        ax.grid(axis="y", alpha=0.25)

        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"classwise_{attribute}_AP50.png",
            dpi=300
        )

        plt.close()


# ============================================================
# 10. GENERATE OVERALL PERFORMANCE GRAPHS
# ============================================================

def generate_overall_graphs(results_df):

    for attribute in ["occlusion", "truncation"]:

        subset = results_df[
            (results_df["Attribute"] == attribute) &
            (results_df["Class"] == "Macro average")
        ].copy()

        if subset.empty:
            continue

        x = np.arange(len(subset))
        width = 0.35

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.bar(
            x - width / 2,
            subset["AP50"],
            width,
            label="Macro AP@50"
        )

        ax.bar(
            x + width / 2,
            subset["Recall"],
            width,
            label="Macro Recall"
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            subset["Condition"],
            rotation=20,
            ha="right"
        )

        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)

        ax.set_title(
            f"YOLO11s: Performance by {attribute.title()}"
        )

        ax.legend()
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            OUTPUT / f"overall_{attribute}_performance.png",
            dpi=300
        )

        plt.close(fig)


# ============================================================
# 11. EXPORT EXCEL WORKBOOK
# ============================================================

def export_excel(annotation_df, results_df):

    excel_path = (
        OUTPUT /
        "UAM_TrafficNet_Occlusion_Truncation_Analysis.xlsx"
    )

    with pd.ExcelWriter(excel_path) as writer:

        annotation_df.to_excel(
            writer,
            sheet_name="Ground Truth",
            index=False
        )

        results_df.to_excel(
            writer,
            sheet_name="Performance",
            index=False
        )

        for attribute, column in [
            ("Occlusion", "Occlusion"),
            ("Truncation", "Truncation")
        ]:

            distribution = (
                annotation_df.groupby(
                    [column, "Class"]
                )
                .size()
                .reset_index(name="Objects")
            )

            distribution.to_excel(
                writer,
                sheet_name=f"{attribute} Distribution",
                index=False
            )

    return excel_path


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("UAM-TRAFFICNET")
    print("OCCLUSION AND TRUNCATION ANALYSIS")
    print("=" * 70)

    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    print("\nLoading existing YOLO11s model...")

    images_data = run_inference()

    print("\nCreating original annotation report...")

    annotation_df = create_annotation_report(images_data)

    print("\nObserved occlusion levels:")
    print(sorted(annotation_df["Occlusion"].unique()))

    print("\nObserved truncation levels:")
    print(sorted(annotation_df["Truncation"].unique()))

    print("\nRunning visibility evaluation...")

    results_df = run_attribute_analysis(
        images_data,
        annotation_df
    )

    print("\nGenerating distribution graphs...")

    generate_distribution_graphs(annotation_df)

    print("\nGenerating class-wise graphs...")

    generate_classwise_graphs(results_df)

    print("\nGenerating overall graphs...")

    generate_overall_graphs(results_df)

    print("\nExporting Excel workbook...")

    excel_path = export_excel(
        annotation_df,
        results_df
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("\nMACRO PERFORMANCE SUMMARY")

    summary = results_df[
        results_df["Class"] == "Macro average"
    ]

    print(
        summary[
            [
                "Attribute",
                "Condition",
                "Ground_truth",
                "AP50",
                "Precision",
                "Recall",
                "F1"
            ]
        ].to_string(index=False)
    )

    print("\nEXCEL REPORT:")
    print(excel_path)

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT)

    print("\nOriginal model weights were not modified.")
    print("No model training was performed.")


if __name__ == "__main__":
    main()
