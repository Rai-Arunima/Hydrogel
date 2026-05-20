from flask import Flask, request, jsonify
import cv2
import numpy as np
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return "pH Detection API Running!"

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"})

    file = request.files["image"]

    # Read image
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"error": "Invalid image"})

    # Resize
    img = cv2.resize(img, (200, 200))

    # 🔥 Remove white background
    mask = np.mean(img, axis=2) < 180
    colored_pixels = img[mask]

    if len(colored_pixels) == 0:
        return jsonify({"error": "No color detected"})

    # Average RGB
    avg_color = np.median(colored_pixels, axis=0)
    B,G,R = avg_color

    # Convert to ratios
    total = R + G + B + 1e-6
    r_ratio = R / total
    g_ratio = G / total
    b_ratio = B / total

    # Predict pH
    input_data = pd.DataFrame([[r_ratio, g_ratio, b_ratio]], columns=["r", "g", "b"])
    predicted_ph = model.predict(input_data)[0]

    # Classify
    if predicted_ph < 6:
        label = "Acidic"
    elif predicted_ph <= 8:
        label = "Neutral"
    else:
        label = "Basic"

    return jsonify({
        "pH": round(float(predicted_ph), 2),
        "type": label
    })

if __name__ == "__main__":
    app.run(debug=True)