from pathlib import Path
from collections import Counter

ROOT = Path(
    r"D:\PhD_Urban_Traffic_Monitoring\datasets\VisDrone_YOLO"
)

SPLITS = ["train", "val", "test"]

for split in SPLITS:

    label_dir = ROOT / "labels" / split

    deviations = []
    boundary_counts = Counter()

    for label_file in label_dir.glob("*.txt"):

        with open(label_file, "r") as f:

            for line in f:

                values = line.strip().split()

                if len(values) != 5:
                    continue

                try:
                    cls = int(values[0])
                    x, y, w, h = map(float, values[1:])

                except ValueError:
                    continue

                left = x - w / 2
                right = x + w / 2
                top = y - h / 2
                bottom = y + h / 2

                errors = {
                    "left": max(0.0, -left),
                    "right": max(0.0, right - 1.0),
                    "top": max(0.0, -top),
                    "bottom": max(0.0, bottom - 1.0)
                }

                maximum_error = max(errors.values())

                if maximum_error > 0:

                    deviations.append(maximum_error)

                    for side, error in errors.items():
                        if error > 0:
                            boundary_counts[side] += 1

    print("\n" + "=" * 55)
    print(split.upper())
    print("=" * 55)

    print("Flagged objects:", len(deviations))

    if deviations:

        print("Maximum deviation:", max(deviations))
        print("Mean deviation:", sum(deviations) / len(deviations))

        for threshold in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:

            count = sum(
                value <= threshold
                for value in deviations
            )

            print(
                f"Deviation <= {threshold:.0e}: "
                f"{count}"
            )

        print("Boundary counts:", dict(boundary_counts))