import cv2
import numpy as np
import pickle
import pandas as pd

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

image_path = "soil.jpeg"

img = cv2.imread(image_path)

if img is None:
    print("Error: Image not found!")
    exit()

# Resize
img = cv2.resize(img, (200, 200))

# 🔥 Remove near-white background
mask = np.mean(img, axis=2) < 180
colored_pixels = img[mask]

if len(colored_pixels) == 0:
    print("No colored region detected!")
    exit()

# Average color
avg_color = np.median(colored_pixels, axis=0)
# ✅ FIXED ORDER
B, G, R = avg_color

# Normalize
total = R + G + B + 1e-6
r_ratio = R / total
g_ratio = G / total
b_ratio = B / total

print("FEATURES:", r_ratio, g_ratio, b_ratio)

# Predict
input_data = pd.DataFrame([[r_ratio, g_ratio, b_ratio]], columns=["r", "g", "b"])
predicted_ph = model.predict(input_data)

print("Predicted pH value:", round(predicted_ph[0], 2))