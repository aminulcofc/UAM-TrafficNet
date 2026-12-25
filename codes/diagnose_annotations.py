
from pathlib import Path
from collections import Counter

ROOT = Path(
    r"D:\PhD_Urban_Traffic_Monitoring\datasets\VisDrone"
)

splits = [
    "VisDrone2019-DET-train",
    "VisDrone2019-DET-val",
    "VisDrone2019-DET-test-dev"
]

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
    10: "Motor",
    11: "Others"
}

for split in splits:

    annotation_dir = ROOT / split / "annotations"

    category_counts = Counter()
    score_counts = Counter()
    issues = Counter()

    trailing_commas = 0
    total_rows = 0
    zero_area_examples = []

    for file in annotation_dir.glob("*.txt"):

        with open(file, "r") as f:

            for line_number, line in enumerate(f, 1):

                line = line.strip()

                if not line:
                    continue

                total_rows += 1

                if line.endswith(","):
                    trailing_commas += 1
                    line = line.rstrip(",")

                values = line.split(",")

                if len(values) != 8:
                    issues["Wrong field count"] += 1
                    continue

                try:
                    x, y, w, h = map(float, values[:4])
                    score = int(values[4])
                    category = int(values[5])
                    truncation = int(values[6])
                    occlusion = int(values[7])

                except ValueError:
                    issues["Non-numeric values"] += 1
                    continue

                if category not in categories:
                    issues["Unknown category"] += 1
                    continue

                category_counts[category] += 1
                score_counts[score] += 1

                if w <= 0 or h <= 0:
                    issues["Non-positive dimensions"] += 1

                    if len(zero_area_examples) < 5:
                        zero_area_examples.append(
                            (file.name, line_number, values)
                        )

                if x < 0 or y < 0:
                    issues["Negative coordinates"] += 1

    print("\n" + "=" * 60)
    print(split)
    print("=" * 60)

    print("Total annotation rows:", total_rows)
    print("Rows with trailing commas:", trailing_commas)

    print("\nCategory distribution:")

    for category_id, name in categories.items():
        print(
            f"{category_id:2d} - {name:20s}: "
            f"{category_counts[category_id]}"
        )

    print("\nScore distribution:")
    for score, count in sorted(score_counts.items()):
        print(f"Score {score}: {count}")

    print("\nRemaining issues:")
    if issues:
        for issue, count in issues.items():
            print(issue, ":", count)
    else:
        print("No formatting or coordinate issues detected.")

    if zero_area_examples:
        print("\nZero-area examples:")
        for example in zero_area_examples:
            print(example)
