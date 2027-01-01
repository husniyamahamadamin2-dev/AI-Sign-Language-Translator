from pathlib import Path

import tensorflow as tf

from src.recognition.data_loader import load_split
from src.recognition.model import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

BATCH_SIZE = 16
EPOCHS = 1

STEPS_PER_EPOCH = 10
VALIDATION_STEPS = 5


def main():
    print("Preparing short training test...")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model = build_model()

    train_dataset = load_split(
        "train",
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_dataset = load_split(
        "validation",
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    checkpoint_path = (
        MODELS_DIR / "best_sign_language_model.keras"
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
            verbose=1
        )
    ]

    print("\nStarting limited training test...")
    print("Epochs:", EPOCHS)
    print("Training batches:", STEPS_PER_EPOCH)
    print("Validation batches:", VALIDATION_STEPS)

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        steps_per_epoch=STEPS_PER_EPOCH,
        validation_steps=VALIDATION_STEPS,
        callbacks=callbacks
    )

    print("\nShort training test completed!")

    print(
        "Training accuracy:",
        history.history["accuracy"][-1]
    )

    print(
        "Validation accuracy:",
        history.history["val_accuracy"][-1]
    )

    print("Model checkpoint:", checkpoint_path)


if __name__ == "__main__":
    main()