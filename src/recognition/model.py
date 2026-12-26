import tensorflow as tf

from src.recognition.class_names import NUM_CLASSES


IMAGE_SIZE = (64, 64, 3)


def build_model():
    """Build a lightweight CNN for ASL alphabet recognition."""

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=IMAGE_SIZE),

        tf.keras.layers.Conv2D(
            32, (3, 3), activation="relu", padding="same"
        ),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(
            64, (3, 3), activation="relu", padding="same"
        ),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(
            128, (3, 3), activation="relu", padding="same"
        ),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.GlobalAveragePooling2D(),

        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(
            NUM_CLASSES,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_model()

    model.summary()

    print("\nCNN model created successfully!")
    print("Number of output classes:", NUM_CLASSES)