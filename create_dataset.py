import cv2
import numpy as np
import pandas as pd
import os
import re

IMAGE_FOLDER = "hydrogel"
data = []
files = os.listdir(IMAGE_FOLDER)
print(f"Found {len(files)} files")

for filename in files:

    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    print("Processing:", filename)

    try:

        # Extract pH from filename
        match = re.search(
            r'ph_([0-9]+(?:\.[0-9]+)?)',
            filename.lower()
        )

        if not match:
            print("Could not extract pH from:", filename)
            continue

        ph_value = float(match.group(1))

        # Read image
        img_path = os.path.join(IMAGE_FOLDER, filename)

        img = cv2.imread(img_path)

        if img is None:
            print("Failed to read:", filename)
            continue

        # -----------------------------
        # Fixed center circular mask
        # -----------------------------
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

        pixels_bgr = img[mask == 255]

        # -----------------------------
        # RGB Statistics
        # -----------------------------
        mean_bgr = np.mean(pixels_bgr, axis=0)
        median_bgr = np.median(pixels_bgr, axis=0)
        std_bgr = np.std(pixels_bgr, axis=0)

        B_mean, G_mean, R_mean = mean_bgr
        B_med, G_med, R_med = median_bgr
        B_std, G_std, R_std = std_bgr

       
        # RGB Ratios
        
        total = R_mean + G_mean + B_mean

        R_ratio = R_mean / total
        G_ratio = G_mean / total
        B_ratio = B_mean / total

        # HSV Statistics
        
        hsv_img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2HSV
        )

        pixels_hsv = hsv_img[mask == 255]

        H_med, S_med, V_med = np.median(
            pixels_hsv,
            axis=0
        )

        data.append([
            filename,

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
            V_med,

            ph_value
        ])

    except Exception as e:
        print("Error:", filename)
        print(e)

df = pd.DataFrame(
    data,
    columns=[
        "Image",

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
        "V_med",

        "pH"
    ]
)

df.to_csv("dataset.csv", index=False)

print("\nDataset Created Successfully")
print("Total Samples:", len(df))
print(df.head())