
from pathlib import Path
from PIL import Image, UnidentifiedImageError

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "data" / "asl_alphabet_train" / "asl_alphabet_train"

EXPECTED_CLASSES = 29
EXPECTED_IMAGES_PER_CLASS = 3000
EXPECTED_SIZE = (200, 200)

def validate_dataset():
    print("=" * 55)
    print("ASL ALPHABET DATASET VALIDATION")
    print("=" * 55)

    if not DATASET_DIR.exists():
        print(f"ERROR: Dataset folder not found: {DATASET_DIR}")
        return

    class_folders = sorted(
        folder for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    )

    total_images = 0
    corrupted_images = []
    invalid_dimensions = []
    invalid_modes = []
    class_errors = []

    print(f"\nClasses found: {len(class_folders)}")

    if len(class_folders) != EXPECTED_CLASSES:
        print(f"WARNING: Expected {EXPECTED_CLASSES} classes.")

    for class_folder in class_folders:
        image_files = list(class_folder.glob("*"))
        image_files = [
            file for file in image_files
            if file.is_file() and file.suffix.lower() in (".jpg", ".jpeg")
        ]

        class_count = 0

        for image_path in image_files:
            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    if img.size != EXPECTED_SIZE:
                        invalid_dimensions.append(str(image_path))

                    if img.mode != "RGB":
                        invalid_modes.append(str(image_path))

                class_count += 1

            except (OSError, UnidentifiedImageError, ValueError):
                corrupted_images.append(str(image_path))

        total_images += class_count

        if class_count != EXPECTED_IMAGES_PER_CLASS:
            class_errors.append(
                (class_folder.name, class_count)
            )

        print(f"{class_folder.name:10} : {class_count} images")

    print("\n" + "=" * 55)
    print("VALIDATION SUMMARY")
    print("=" * 55)
    print(f"Total valid images: {total_images}")
    print(f"Corrupted images: {len(corrupted_images)}")
    print(f"Invalid dimensions: {len(invalid_dimensions)}")
    print(f"Invalid color modes: {len(invalid_modes)}")
    print(f"Classes with unexpected counts: {len(class_errors)}")

    if corrupted_images:
        print("\nCorrupted image examples:")
        for path in corrupted_images[:5]:
            print(path)

    if invalid_dimensions:
        print("\nInvalid dimension examples:")
        for path in invalid_dimensions[:5]:
            print(path)

    if invalid_modes:
        print("\nInvalid color mode examples:")
        for path in invalid_modes[:5]:
            print(path)

    print("\nValidation completed.")

if __name__ == "__main__":
    validate_dataset()
