
from pathlib import Path
from sklearn.model_selection import train_test_split
import json

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "asl_alphabet_train"
    / "asl_alphabet_train"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "splits"

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42

def prepare_dataset():
    print("=" * 55)
    print("ASL DATASET PREPARATION")
    print("=" * 55)

    if not DATASET_DIR.exists():
        print(f"ERROR: Dataset folder not found: {DATASET_DIR}")
        return

    image_paths = []
    labels = []

    class_folders = sorted(
        folder for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    )

    for class_folder in class_folders:
        for image_path in sorted(class_folder.glob("*")):
            if image_path.is_file() and image_path.suffix.lower() in (
                ".jpg", ".jpeg"
            ):
                image_paths.append(
                    image_path.relative_to(PROJECT_ROOT).as_posix()
                )
                labels.append(class_folder.name)

    if not image_paths:
        print("ERROR: No images found.")
        return

    # Stratified split keeps class proportions balanced.
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths,
        labels,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_data = [
        {"image": path, "label": label}
        for path, label in zip(train_paths, train_labels)
    ]

    val_data = [
        {"image": path, "label": label}
        for path, label in zip(val_paths, val_labels)
    ]

    with open(OUTPUT_DIR / "train.json", "w", encoding="utf-8") as file:
        json.dump(train_data, file, indent=2)

    with open(OUTPUT_DIR / "validation.json", "w", encoding="utf-8") as file:
        json.dump(val_data, file, indent=2)

    print(f"\nClasses: {len(class_folders)}")
    print(f"Total images: {len(image_paths)}")
    print(f"Training images: {len(train_paths)}")
    print(f"Validation images: {len(val_paths)}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nDataset preparation completed successfully!")

if __name__ == "__main__":
    prepare_dataset()
