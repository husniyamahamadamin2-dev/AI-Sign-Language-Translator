from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.recognition.class_names import CLASS_NAMES
from src.recognition.data_loader import load_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "best_sign_language_model.keras"
BATCH_SIZE = 16


def main():
    print("Loading trained model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Model loaded successfully!")

    print("\nLoading validation dataset...")

    validation_dataset = load_split(
        "validation",
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    true_labels = []
    predicted_labels = []

    print("\nEvaluating model...")

    for images, labels in validation_dataset:
        predictions = model.predict(images, verbose=0)

        true_labels.extend(labels.numpy().tolist())
        predicted_labels.extend(
            np.argmax(predictions, axis=1).tolist()
        )

    accuracy = accuracy_score(
        true_labels,
        predicted_labels
    )

    print("\nEvaluation completed!")
    print(f"Validation Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(true_labels, predicted_labels))


if __name__ == "__main__":
    main()
