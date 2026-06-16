import cv2
import numpy as np
import pandas as pd
import pickle

with open("gradient_boosting_full.pkl", "rb") as f:
    model = pickle.load(f)

image_path = "fullimages/test4.png"

img = cv2.imread(image_path)

if img is None:
    print("Image not found!")
    exit()
# Circular Mask

h, w = img.shape[:2]
center_x = w // 2
center_y = h // 2
radius = int(min(h, w) * 0.42)
mask = np.zeros((h, w), dtype=np.uint8)
cv2.circle(
    mask,
    (center_x, center_y),
    radius,
    255,
    -1
)
# Extract Pixels
pixels_bgr = img[mask == 255]


# RGB Features
median_bgr = np.median(
    pixels_bgr,
    axis=0
)

mean_bgr = np.mean(
    pixels_bgr,
    axis=0
)

std_bgr = np.std(
    pixels_bgr,
    axis=0
)

B_med, G_med, R_med = median_bgr
B_mean, G_mean, R_mean = mean_bgr
B_std, G_std, R_std = std_bgr

# RGB Ratios

total = R_mean + G_mean + B_mean
R_ratio = R_mean / total
G_ratio = G_mean / total
B_ratio = B_mean / total


# HSV Features

hsv_img = cv2.cvtColor(
    img,
    cv2.COLOR_BGR2HSV
)
pixels_hsv = hsv_img[mask == 255]
median_hsv = np.median(
    pixels_hsv,
    axis=0
)
H_med, S_med, V_med = median_hsv


input_data = pd.DataFrame(
    [[
        R_med,
        G_med,
        B_med,

        R_mean,
        G_mean,
        B_mean,

        R_std,
        G_std,
        B_std,
        
        R_ratio,
        G_ratio,
        B_ratio,

        H_med,
        S_med,
        V_med
    ]],
    columns=[
        "R_med",
        "G_med",
        "B_med",

        "R_mean",
        "G_mean",
        "B_mean",

        "R_std",
        "G_std",
        "B_std",


        "R_ratio",
        "G_ratio",
        "B_ratio",

        "H_med",
        "S_med",
        "V_med"
    ]
)


print("\nExtracted Features:")
print(input_data.round(3))
predicted_ph = model.predict(input_data)
print("\nPredicted pH:", round(predicted_ph[0], 2))