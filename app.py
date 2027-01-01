import base64
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, jsonify
from src.recognition.class_names import CLASS_NAMES


app = Flask(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_sign_language_model.keras"

print("Loading AI model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("AI model loaded successfully!")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        image_data = data["image"].split(",")[1]

        image_bytes = base64.b64decode(image_data)

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frame = cv2.resize(
            frame,
            (64, 64)
        )

        frame = frame.astype("float32") / 255.0

        frame = np.expand_dims(
            frame,
            axis=0
        )

        predictions = model.predict(
            frame,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))

        predicted_label = CLASS_NAMES[predicted_index]

        confidence = float(predictions[predicted_index])

        return jsonify({
            "prediction": predicted_label,
            "confidence": round(confidence * 100, 2)
        })

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        debug=False,
        host="127.0.0.1",
        port=5000
    )
