import tensorflow as tf

from src.recognition.data_loader import load_split
from src.recognition.model import build_model


def main():
    print("Building CNN model...")

    model = build_model()

    print("\nLoading one training batch...")

    train_dataset = load_split(
        "train",
        batch_size=16,
        shuffle=True
    )

    print("\nStarting one-batch training test...")

    model.fit(
        train_dataset.take(1),
        epochs=1,
        verbose=1
    )

    print("\nOne-batch training test completed successfully!")


if __name__ == "__main__":
    main()