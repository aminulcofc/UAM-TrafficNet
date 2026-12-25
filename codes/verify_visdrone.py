
from pathlib import Path

# Main dataset directory
ROOT = Path(
    r"D:\PhD_Urban_Traffic_Monitoring\datasets\VisDrone"
)

# Official dataset splits
splits = {
    "Training": "VisDrone2019-DET-train",
    "Validation": "VisDrone2019-DET-val",
    "Test-dev": "VisDrone2019-DET-test-dev"
}

expected_images = {
    "Training": 6471,
    "Validation": 548,
    "Test-dev": 1610
}

total_images = 0
total_annotations = 0

print("=" * 55)
print("VISDRONE DATASET VERIFICATION")
print("=" * 55)

for name, folder in splits.items():

    split_path = ROOT / folder
    image_dir = split_path / "images"
    annotation_dir = split_path / "annotations"

    print(f"\n{name}")
    print("-" * 40)

    if not image_dir.exists():
        print("ERROR: Images folder not found:", image_dir)
        continue

    if not annotation_dir.exists():
        print("ERROR: Annotations folder not found:", annotation_dir)
        continue

    # Count images
    image_files = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    # Count annotation files
    annotation_files = list(annotation_dir.glob("*.txt"))

    image_count = len(image_files)
    annotation_count = len(annotation_files)

    total_images += image_count
    total_annotations += annotation_count

    print("Images:", image_count)
    print("Annotations:", annotation_count)
    print("Expected images:", expected_images[name])

    if image_count == expected_images[name]:
        print("Image count: PASS")
    else:
        print("Image count: CHECK")

    # Check matching annotation filenames
    image_stems = {p.stem for p in image_files}
    annotation_stems = {p.stem for p in annotation_files}

    missing_annotations = image_stems - annotation_stems
    missing_images = annotation_stems - image_stems

    print("Images without annotations:", len(missing_annotations))
    print("Annotations without images:", len(missing_images))

print("\n" + "=" * 55)
print("TOTAL IMAGES:", total_images)
print("TOTAL ANNOTATION FILES:", total_annotations)
print("=" * 55)
