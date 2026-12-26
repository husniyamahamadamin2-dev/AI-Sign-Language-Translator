import tensorflow as tf

IMAGE_SIZE = (64, 64)
NUM_CHANNELS = 3


def preprocess_image(image_path):
    """Load and preprocess a single image."""

    image = tf.io.read_file(image_path)

    image = tf.image.decode_jpeg(
        image,
        channels=NUM_CHANNELS
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(image, tf.float32) / 255.0

    return image


if __name__ == "__main__":
    print("Image size:", IMAGE_SIZE)
    print("Channels:", NUM_CHANNELS)
    print("Normalization: 0 to 1")
    print("Preprocessing configuration is ready.")