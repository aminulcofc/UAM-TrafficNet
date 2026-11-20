
import math
import csv
from pathlib import Path
from collections import Counter

from PIL import Image

# ============================================================
# UAM-TRAFFICNET
# VISDRONE YOLO DATASET VERIFICATION
# Final verification version
# ============================================================

PROJECT_DIR = Path(r"D:\PhD_Urban_Traffic_Monitoring")

DATASET_DIR = PROJECT_DIR / "datasets" / "VisDrone_YOLO"

IMAGE_DIR = DATASET_DIR / "images"
LABEL_DIR = DATASET_DIR / "labels"

# Floating-point numerical tolerance
TOL = 1e-9

# Expected image counts
EXPECTED_IMAGES = {
    "train": 6471,
    "val": 548,
    "test": 1610
}

# Expected vehicle object counts from conversion
EXPECTED_OBJECTS = {
    "train": 236808,
    "val": 24790,
    "test": 47720
}

# Eight vehicle categories
CLASS_NAMES = {
    0: "bicycle",
    1: "car",
    2: "van",
    3: "truck",
    4: "tricycle",
    5: "awning-tricycle",
    6: "bus",
    7: "motor"
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}

# ============================================================
# INITIALIZATION
# ============================================================

print("=" * 65)
print("UAM-TRAFFICNET YOLO DATASET VERIFICATION")
print("=" * 65)

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset directory not found:\n{DATASET_DIR}"
    )

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Image directory not found:\n{IMAGE_DIR}"
    )

if not LABEL_DIR.exists():
    raise FileNotFoundError(
        f"Label directory not found:\n{LABEL_DIR}"
    )

total_images = 0
total_labels = 0
total_objects = 0

global_class_counts = Counter()

all_splits_passed = True

verification_results = []

# ============================================================
# DATASET SPLIT VERIFICATION
# ============================================================

for split in ["train", "val", "test"]:

    print("\n" + "=" * 65)
    print(f"VERIFYING {split.upper()}")
    print("=" * 65)

    image_dir = IMAGE_DIR / split
    label_dir = LABEL_DIR / split

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Missing image directory: {image_dir}"
        )

    if not label_dir.is_dir():
        raise FileNotFoundError(
            f"Missing label directory: {label_dir}"
        )

    # --------------------------------------------------------
    # Collect images and labels
    # --------------------------------------------------------

    images = sorted([
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ])

    labels = sorted(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    # --------------------------------------------------------
    # Initialize counters
    # --------------------------------------------------------

    object_count = 0

    invalid_rows = 0
    invalid_classes = 0
    invalid_coordinates = 0
    nonfinite_values = 0

    empty_labels = 0
    invalid_image_files = 0

    class_counts = Counter()

    invalid_examples = []

    # --------------------------------------------------------
    # Verify image files
    # --------------------------------------------------------

    for image_path in images:

        try:
            with Image.open(image_path) as image:
                image.verify()

        except Exception:

            invalid_image_files += 1

    # --------------------------------------------------------
    # Verify YOLO annotation files
    # --------------------------------------------------------

    for label_file in labels:

        try:

            with open(
                label_file,
                "r",
                encoding="utf-8"
            ) as file:

                lines = [
                    line.strip()
                    for line in file
                    if line.strip()
                ]

        except Exception:

            invalid_rows += 1
            continue

        if not lines:

            empty_labels += 1
            continue

        for line_number, line in enumerate(lines, 1):

            values = line.split()

            # Expected YOLO format:
            # class_id x_center y_center width height

            if len(values) != 5:

                invalid_rows += 1

                continue

            try:

                cls = int(values[0])

                x, y, w, h = map(
                    float,
                    values[1:]
                )

            except ValueError:

                invalid_rows += 1

                continue

            # ------------------------------------------------
            # Check non-finite values
            # ------------------------------------------------

            if not all(
                math.isfinite(v)
                for v in [x, y, w, h]
            ):

                nonfinite_values += 1

                continue

            # ------------------------------------------------
            # Check class IDs
            # ------------------------------------------------

            if cls not in CLASS_NAMES:

                invalid_classes += 1

                continue

            # ------------------------------------------------
            # Check bounding-box dimensions
            # ------------------------------------------------

            if (
                w <= 0
                or h <= 0
                or w > 1.0 + TOL
                or h > 1.0 + TOL
            ):

                invalid_coordinates += 1

                if len(invalid_examples) < 10:

                    invalid_examples.append(
                        (
                            label_file.name,
                            line_number,
                            line,
                            "Invalid width or height"
                        )
                    )

                continue

            # ------------------------------------------------
            # Check normalized center coordinates
            # ------------------------------------------------

            if (
                x < -TOL
                or x > 1.0 + TOL
                or y < -TOL
                or y > 1.0 + TOL
            ):

                invalid_coordinates += 1

                if len(invalid_examples) < 10:

                    invalid_examples.append(
                        (
                            label_file.name,
                            line_number,
                            line,
                            "Invalid center coordinates"
                        )
                    )

                continue

            # ------------------------------------------------
            # Calculate bounding-box boundaries
            # ------------------------------------------------

            x_min = x - w / 2.0
            x_max = x + w / 2.0

            y_min = y - h / 2.0
            y_max = y + h / 2.0

            # ------------------------------------------------
            # Check image boundaries
            # ------------------------------------------------

            if (
                x_min < -TOL
                or x_max > 1.0 + TOL
                or y_min < -TOL
                or y_max > 1.0 + TOL
            ):

                invalid_coordinates += 1

                if len(invalid_examples) < 10:

                    invalid_examples.append(
                        (
                            label_file.name,
                            line_number,
                            line,
                            "Bounding box outside image"
                        )
                    )

                continue

            # ------------------------------------------------
            # Valid annotation
            # ------------------------------------------------

            object_count += 1

            class_counts[cls] += 1

    # ========================================================
    # EXPECTED COUNT COMPARISON
    # ========================================================

    image_count_correct = (
        len(images) == EXPECTED_IMAGES[split]
    )

    object_count_correct = (
        object_count == EXPECTED_OBJECTS[split]
    )

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\nIMAGE AND LABEL STATISTICS")

    print("Images:", len(images))

    print("Expected images:", EXPECTED_IMAGES[split])

    print("Labels:", len(labels))

    print("Missing labels:", len(missing_labels))

    print("Orphan labels:", len(orphan_labels))

    print("Invalid image files:", invalid_image_files)

    print("\nANNOTATION STATISTICS")

    print("Vehicle objects:", object_count)

    print("Expected objects:", EXPECTED_OBJECTS[split])

    print("Empty label files:", empty_labels)

    print("Invalid rows:", invalid_rows)

    print("Invalid classes:", invalid_classes)

    print("Invalid coordinates:", invalid_coordinates)

    print("Non-finite values:", nonfinite_values)

    print("\nCLASS DISTRIBUTION")

    for class_id, class_name in CLASS_NAMES.items():

        print(
            f"{class_id} - {class_name:18s}: "
            f"{class_counts[class_id]}"
        )

    # --------------------------------------------------------
    # Display invalid examples
    # --------------------------------------------------------

    if invalid_examples:

        print("\nINVALID ANNOTATION EXAMPLES")

        for example in invalid_examples:

            print(example)

    # ========================================================
    # DETERMINE SPLIT STATUS
    # ========================================================

    split_passed = (
        len(images) > 0
        and len(labels) > 0
        and image_count_correct
        and object_count_correct
        and len(missing_labels) == 0
        and len(orphan_labels) == 0
        and invalid_image_files == 0
        and invalid_rows == 0
        and invalid_classes == 0
        and invalid_coordinates == 0
        and nonfinite_values == 0
    )

    if split_passed:

        print("\nSTATUS: PASS")

    else:

        print("\nSTATUS: CHECK REQUIRED")

        all_splits_passed = False

    # ========================================================
    # UPDATE GLOBAL STATISTICS
    # ========================================================

    total_images += len(images)

    total_labels += len(labels)

    total_objects += object_count

    global_class_counts.update(class_counts)

    verification_results.append({

        "split": split,

        "images": len(images),

        "labels": len(labels),

        "objects": object_count,

        "empty_labels": empty_labels,

        "missing_labels": len(missing_labels),

        "orphan_labels": len(orphan_labels),

        "invalid_images": invalid_image_files,

        "invalid_rows": invalid_rows,

        "invalid_classes": invalid_classes,

        "invalid_coordinates": invalid_coordinates,

        "nonfinite_values": nonfinite_values,

        "status": "PASS" if split_passed else "FAIL"

    })

# ============================================================
# VERIFY DATASET YAML
# ============================================================

print("\n" + "=" * 65)
print("DATASET YAML VERIFICATION")
print("=" * 65)

yaml_path = DATASET_DIR / "visdrone.yaml"

yaml_exists = yaml_path.is_file()

yaml_valid = False

if yaml_exists:

    yaml_text = yaml_path.read_text(
        encoding="utf-8"
    )

    required_entries = [

        "train: images/train",
        "val: images/val",
        "test: images/test",
        "nc: 8",

        "0: bicycle",
        "1: car",
        "2: van",
        "3: truck",
        "4: tricycle",
        "5: awning-tricycle",
        "6: bus",
        "7: motor"

    ]

    yaml_valid = all(
        entry in yaml_text
        for entry in required_entries
    )

print("YAML exists:", yaml_exists)

print("YAML configuration valid:", yaml_valid)

# ============================================================
# FINAL DATASET SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FINAL DATASET VERIFICATION SUMMARY")
print("=" * 65)

print("Total images:", total_images)

print("Total labels:", total_labels)

print("Total vehicle objects:", total_objects)

print("\nGLOBAL CLASS DISTRIBUTION")

for class_id, class_name in CLASS_NAMES.items():

    print(
        f"{class_id} - {class_name:18s}: "
        f"{global_class_counts[class_id]}"
    )

# ============================================================
# GLOBAL COUNT CHECKS
# ============================================================

expected_total_images = sum(
    EXPECTED_IMAGES.values()
)

expected_total_objects = sum(
    EXPECTED_OBJECTS.values()
)

image_check = (
    total_images == expected_total_images
)

label_check = (
    total_labels == expected_total_images
)

object_check = (
    total_objects == expected_total_objects
)

print("\nGLOBAL CHECKS")

print("Image count:", image_check)

print("Label count:", label_check)

print("Object count:", object_check)

# ============================================================
# SAVE VERIFICATION REPORT
# ============================================================

report_path = DATASET_DIR / "verification_report.csv"

with open(
    report_path,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=verification_results[0].keys()
    )

    writer.writeheader()

    writer.writerows(verification_results)

print("\nVerification report saved:")

print(report_path)

# ============================================================
# FINAL STATUS
# ============================================================

if (
    all_splits_passed
    and yaml_valid
    and image_check
    and label_check
    and object_check
):

    print("\n" + "=" * 65)
    print("FINAL STATUS: ALL DATASET CHECKS PASSED")
    print("=" * 65)

else:

    print("\n" + "=" * 65)
    print("FINAL STATUS: CHECKS FAILED")
    print("Investigate the reported issues before training.")
    print("=" * 65)
