
import os
import shutil
from pathlib import Path
from collections import Counter
from PIL import Image
import csv

# ============================================================
# UAM-TRAFFICNET
# VISDRONE TO YOLO DATASET CONVERSION
# Corrected version: 10-decimal coordinate precision
# ============================================================

PROJECT_DIR = Path(r"D:\PhD_Urban_Traffic_Monitoring")

SOURCE_DIR = PROJECT_DIR / "datasets" / "VisDrone"

OUTPUT_DIR = PROJECT_DIR / "datasets" / "VisDrone_YOLO"

# Dataset splits
SPLITS = {
    "VisDrone2019-DET-train": "train",
    "VisDrone2019-DET-val": "val",
    "VisDrone2019-DET-test-dev": "test"
}

# ============================================================
# CLASS MAPPING
# ============================================================

# Original VisDrone category -> YOLO category

CLASS_MAPPING = {
    3: 0,    # Bicycle
    4: 1,    # Car
    5: 2,    # Van
    6: 3,    # Truck
    7: 4,    # Tricycle
    8: 5,    # Awning-tricycle
    9: 6,    # Bus
    10: 7    # Motor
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

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]

# ============================================================
# SAFETY SETTINGS
# ============================================================

# Do not overwrite an existing converted dataset.
if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"\nOutput directory already exists:\n{OUTPUT_DIR}\n\n"
        "Rename or back up the existing VisDrone_YOLO folder "
        "before running this conversion."
    )

if not SOURCE_DIR.exists():
    raise FileNotFoundError(
        f"Original VisDrone dataset not found: {SOURCE_DIR}"
    )

# ============================================================
# ANNOTATION CONVERSION
# ============================================================

def convert_annotation(annotation_path, image_width, image_height):

    yolo_labels = []

    category_counts = Counter()

    statistics = Counter()

    with open(annotation_path, "r") as file:

        for line_number, line in enumerate(file, 1):

            line = line.strip()

            if not line:
                continue

            values = [
                value.strip()
                for value in line.split(",")
                if value.strip()
            ]

            # VisDrone annotation must contain 8 fields.
            if len(values) != 8:
                statistics["malformed_rows"] += 1
                continue

            try:
                x, y, w, h = map(float, values[:4])

                score = int(float(values[4]))

                original_class = int(float(values[5]))

            except ValueError:

                statistics["malformed_rows"] += 1
                continue

            # Retain only valid, non-ignored annotations.
            if score != 1:

                statistics["excluded_scores"] += 1
                continue

            if original_class not in CLASS_MAPPING:

                statistics["excluded_categories"] += 1
                continue

            # Reject non-positive original dimensions.
            if w <= 0 or h <= 0:

                statistics["invalid_boxes"] += 1
                continue

            # Original box coordinates.
            original_x1 = x
            original_y1 = y
            original_x2 = x + w
            original_y2 = y + h

            # Clip to image boundaries.
            x1 = max(0.0, original_x1)
            y1 = max(0.0, original_y1)

            x2 = min(float(image_width), original_x2)
            y2 = min(float(image_height), original_y2)

            clipped_w = x2 - x1
            clipped_h = y2 - y1

            # Reject boxes with no visible image area.
            if clipped_w <= 0 or clipped_h <= 0:

                statistics["invalid_boxes"] += 1
                continue

            # Record boxes modified by clipping.
            if (
                x1 != original_x1
                or y1 != original_y1
                or x2 != original_x2
                or y2 != original_y2
            ):

                statistics["clipped_boxes"] += 1

            # Convert to normalized YOLO coordinates.
            x_center = (x1 + x2) / 2.0 / image_width

            y_center = (y1 + y2) / 2.0 / image_height

            normalized_w = clipped_w / image_width

            normalized_h = clipped_h / image_height

            # Map original class to YOLO class.
            yolo_class = CLASS_MAPPING[original_class]

            # Keep sufficient precision.
            # Do not round coordinates to 6 decimal places.
            label = (
                f"{yolo_class} "
                f"{x_center:.10f} "
                f"{y_center:.10f} "
                f"{normalized_w:.10f} "
                f"{normalized_h:.10f}"
            )

            yolo_labels.append(label)

            category_counts[yolo_class] += 1

            statistics["retained_objects"] += 1

    return yolo_labels, category_counts, statistics


# ============================================================
# IMAGE SEARCH
# ============================================================

def find_image(image_directory, image_stem):

    for extension in IMAGE_EXTENSIONS:

        image_path = image_directory / (image_stem + extension)

        if image_path.exists():

            return image_path

    return None


# ============================================================
# PROCESS EACH DATASET SPLIT
# ============================================================

def process_split(original_split, yolo_split):

    print("\n" + "=" * 65)

    print(f"PROCESSING: {yolo_split.upper()}")

    print("=" * 65)

    source_images = SOURCE_DIR / original_split / "images"

    source_annotations = SOURCE_DIR / original_split / "annotations"

    output_images = OUTPUT_DIR / "images" / yolo_split

    output_labels = OUTPUT_DIR / "labels" / yolo_split

    if not source_images.is_dir() or not source_annotations.is_dir():

        raise FileNotFoundError(
            f"Missing images or annotations for {original_split}"
        )

    output_images.mkdir(parents=True, exist_ok=True)

    output_labels.mkdir(parents=True, exist_ok=True)

    annotation_files = sorted(source_annotations.glob("*.txt"))

    image_stems = {
        p.stem
        for p in source_images.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }

    annotation_stems = {p.stem for p in annotation_files}

    if image_stems != annotation_stems:

        missing_annotations = image_stems - annotation_stems

        missing_images = annotation_stems - image_stems

        raise RuntimeError(
            f"Image/annotation mismatch in {yolo_split}: "
            f"{len(missing_annotations)} missing annotations, "
            f"{len(missing_images)} missing images."
        )

    total_images = 0

    category_counts = Counter()

    statistics = Counter()

    conversion_log = []

    for annotation_path in annotation_files:

        image_stem = annotation_path.stem

        image_path = find_image(source_images, image_stem)

        if image_path is None:

            raise FileNotFoundError(
                f"Image not found for annotation: {annotation_path}"
            )

        with Image.open(image_path) as image:

            image_width, image_height = image.size

        labels, counts, stats = convert_annotation(
            annotation_path,
            image_width,
            image_height
        )

        output_image = output_images / image_path.name

        output_label = output_labels / (image_stem + ".txt")

        # Copy original image without changing its contents.
        shutil.copy2(image_path, output_image)

        # Write YOLO labels.
        with open(output_label, "w") as file:

            if labels:

                file.write("\n".join(labels) + "\n")

        total_images += 1

        category_counts.update(counts)

        statistics.update(stats)

        conversion_log.append({
            "image": image_path.name,
            "width": image_width,
            "height": image_height,
            "retained_objects": stats["retained_objects"],
            "clipped_boxes": stats["clipped_boxes"],
            "invalid_boxes": stats["invalid_boxes"]
        })

    # ========================================================
    # SPLIT REPORT
    # ========================================================

    print(f"Images converted       : {total_images}")

    print(
        f"Vehicle objects        : "
        f"{statistics['retained_objects']}"
    )

    print(
        f"Clipped bounding boxes : "
        f"{statistics['clipped_boxes']}"
    )

    print(
        f"Invalid bounding boxes : "
        f"{statistics['invalid_boxes']}"
    )

    print(
        f"Excluded categories    : "
        f"{statistics['excluded_categories']}"
    )

    print(
        f"Excluded scores        : "
        f"{statistics['excluded_scores']}"
    )

    print(
        f"Malformed rows         : "
        f"{statistics['malformed_rows']}"
    )

    print("\nVehicle distribution:")

    for class_id, class_name in enumerate(CLASS_NAMES):

        print(
            f"{class_id} - {class_name:18s}: "
            f"{category_counts[class_id]}"
        )

    # Save per-image conversion report.
    report_path = OUTPUT_DIR / f"{yolo_split}_conversion_report.csv"

    with open(report_path, "w", newline="") as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "image",
                "width",
                "height",
                "retained_objects",
                "clipped_boxes",
                "invalid_boxes"
            ]
        )

        writer.writeheader()

        writer.writerows(conversion_log)

    return {
        "images": total_images,
        "objects": statistics["retained_objects"],
        "clipped_boxes": statistics["clipped_boxes"],
        "invalid_boxes": statistics["invalid_boxes"],
        "excluded_categories": statistics["excluded_categories"],
        "excluded_scores": statistics["excluded_scores"],
        "malformed_rows": statistics["malformed_rows"],
        "class_counts": category_counts
    }


# ============================================================
# CREATE DATASET YAML
# ============================================================

def create_dataset_yaml():

    yaml_path = OUTPUT_DIR / "visdrone.yaml"

    yaml_content = f"""
path: {OUTPUT_DIR.as_posix()}

train: images/train
val: images/val
test: images/test

nc: 8

names:
  0: bicycle
  1: car
  2: van
  3: truck
  4: tricycle
  5: awning-tricycle
  6: bus
  7: motor
"""

    with open(yaml_path, "w") as file:

        file.write(yaml_content.strip() + "\n")

    print(f"\nDataset YAML created: {yaml_path}")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)

    print("UAM-TRAFFICNET VISDRONE CONVERSION")

    print("Corrected coordinate precision: 10 decimal places")

    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    all_results = {}

    for original_split, yolo_split in SPLITS.items():

        result = process_split(original_split, yolo_split)

        all_results[yolo_split] = result

    create_dataset_yaml()

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)

    print("FINAL CONVERSION SUMMARY")

    print("=" * 65)

    total_images = 0

    total_objects = 0

    total_clipped = 0

    total_invalid = 0

    for split, result in all_results.items():

        total_images += result["images"]

        total_objects += result["objects"]

        total_clipped += result["clipped_boxes"]

        total_invalid += result["invalid_boxes"]

        print(
            f"{split:8s} | "
            f"Images: {result['images']:5d} | "
            f"Objects: {result['objects']:7d} | "
            f"Clipped: {result['clipped_boxes']:5d}"
        )

    print("-" * 65)

    print("TOTAL IMAGES:", total_images)

    print("TOTAL VEHICLE OBJECTS:", total_objects)

    print("TOTAL CLIPPED BOXES:", total_clipped)

    print("TOTAL INVALID BOXES:", total_invalid)

    print("\nOUTPUT DIRECTORY:")

    print(OUTPUT_DIR)

    print("\nCONVERSION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()
