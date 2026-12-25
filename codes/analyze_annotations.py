
from pathlib import Path
from collections import Counter

ROOT = Path(
    r"D:\PhD_Urban_Traffic_Monitoring\datasets\VisDrone"
)

splits = {
    "Training": "VisDrone2019-DET-train",
    "Validation": "VisDrone2019-DET-val",
    "Test-dev": "VisDrone2019-DET-test-dev"
}

# Official VisDrone category identifiers
categories = {
    0: "Ignored regions",
    1: "Pedestrian",
    2: "People",
    3: "Bicycle",
    4: "Car",
    5: "Van",
    6: "Truck",
    7: "Tricycle",
    8: "Awning-tricycle",
    9: "Bus",
    10: "Motor"
}

for split_name, folder in splits.items():

    annotation_dir = ROOT / folder / "annotations"

    class_counts = Counter()
    invalid_rows = 0
    total_objects = 0

    for file in annotation_dir.glob("*.txt"):

        with open(file, "r") as f:

            for line in f:

                values = line.strip().split(",")

                if len(values) != 8:
                    invalid_rows += 1
                    continue

                try:
                    x, y, w, h = map(float, values[:4])
                    category_id = int(values[5])

                except ValueError:
                    invalid_rows += 1
                    continue

                if category_id not in categories:
                    invalid_rows += 1
                    continue

                if w <= 0 or h <= 0 or x < 0 or y < 0:
                    invalid_rows += 1
                    continue

                class_counts[category_id] += 1
                total_objects += 1

    print("\n" + "=" * 50)
    print(split_name)
    print("=" * 50)

    print("Total annotated objects:", total_objects)
    print("Invalid annotation rows:", invalid_rows)

    for class_id, class_name in categories.items():

        print(
            f"{class_name:20s}: "
            f"{class_counts[class_id]}"
        )
