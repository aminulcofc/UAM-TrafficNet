from pathlib import Path
from collections import Counter

ROOT = Path(
    r"D:\PhD_Urban_Traffic_Monitoring\datasets\VisDrone_YOLO"
)

SPLITS = ["train", "val", "test"]

total_invalid = 0

for split in SPLITS:

    label_dir = ROOT / "labels" / split

    reasons = Counter()
    examples = []

    for label_file in sorted(label_dir.glob("*.txt")):

        with open(label_file, "r") as f:

            for line_number, line in enumerate(f, 1):

                values = line.strip().split()

                if len(values) != 5:
                    continue

                try:
                    cls = int(values[0])
                    x, y, w, h = map(float, values[1:])

                except ValueError:
                    continue

                problems = []

                if not (0 <= x <= 1):
                    problems.append("x_center_outside")

                if not (0 <= y <= 1):
                    problems.append("y_center_outside")

                if not (0 <= w <= 1):
                    problems.append("width_outside")

                if not (0 <= h <= 1):
                    problems.append("height_outside")

                if w <= 0 or h <= 0:
                    problems.append("nonpositive_dimension")

                if x - w / 2 < 0:
                    problems.append("left_boundary")

                if y - h / 2 < 0:
                    problems.append("top_boundary")

                if x + w / 2 > 1:
                    problems.append("right_boundary")

                if y + h / 2 > 1:
                    problems.append("bottom_boundary")

                if problems:

                    total_invalid += 1

                    for problem in problems:
                        reasons[problem] += 1

                    if len(examples) < 15:
                        examples.append(
                            (
                                label_file.name,
                                line_number,
                                values,
                                problems
                            )
                        )

    print("\n" + "=" * 60)
    print(f"DIAGNOSTIC: {split.upper()}")
    print("=" * 60)

    print("Problem counts:")

    for reason, count in reasons.items():
        print(f"{reason:25s}: {count}")

    print("\nExample problematic annotations:")

    for example in examples:
        print(example)

print("\nTotal flagged annotation rows:", total_invalid)