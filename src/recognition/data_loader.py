
import json
from pathlib import Path

import tensorflow as tf

from src.recognition.class_names import CLASS_NAMES
from src.recognition.preprocessing import preprocess_image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

BATCH_SIZE = 16
SHUFFLE_BUFFER = 10000
PARALLEL_CALLS = 2


def load_split(split_name, batch_size=BATCH_SIZE, shuffle=False):
    """Load a training or validation split as a TensorFlow dataset."""

    if split_name not in ("train", "validation"):
        raise ValueError("split_name must be 'train' or 'validation'")

    json_path = SPLITS_DIR / f"{split_name}.json"

    if not json_path.exists():
        raise FileNotFoundError(f"Split file not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not records:
        raise ValueError(f"No records found in {split_name}.json")

    class_to_index = {
        name: index for index, name in enumerate(CLASS_NAMES)
    }

    image_paths = []
    labels = []

    for record in records:
        image_path = PROJECT_ROOT / record["image"]
        label = record["label"]

        if label not in class_to_index:
            raise ValueError(f"Unknown class label: {label}")

        image_paths.append(str(image_path))
        labels.append(class_to_index[label])

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=SHUFFLE_BUFFER,
            reshuffle_each_iteration=True
        )

    def process_record(image_path, label):
        image = preprocess_image(image_path)
        return image, label

    dataset = dataset.map(
        process_record,
        num_parallel_calls=PARALLEL_CALLS
    )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(1)

    return dataset


if __name__ == "__main__":
    print("Loading a small training batch...")

    train_dataset = load_split("train", shuffle=True)

    for images, labels in train_dataset.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Image data type:", images.dtype)
        print("Number of classes:", len(CLASS_NAMES))
        print("Minimum pixel:", float(tf.reduce_min(images).numpy()))
        print("Maximum pixel:", float(tf.reduce_max(images).numpy()))

    print("Data loader test completed successfully!")

