import cv2
import numpy as np
import pandas as pd
import os
import re

image_folder = "hydrogel"
data = []

files = os.listdir(image_folder)
print("Files found:", files)

for filename in files:

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        print("Processing:", filename)
        try:
            match = re.search(
                r'ph_([0-9]+(?:\.[0-9]+)?)',
                filename.lower()
            )

            if match:
                ph_value = float(match.group(1))
            else:
                print("Could not extract pH from:", filename)
                continue
            img_path = os.path.join(image_folder, filename)
            img = cv2.imread(img_path)
            if img is None:
                print("Failed to read:", filename)
                continue
            img = cv2.resize(img, (300, 300))
            avg_color = np.mean(img, axis=(0, 1))
            B, G, R = avg_color
            data.append([R, G, B, ph_value])
        except Exception as e:
            print("Error with file:", filename, e)
    
    df = pd.DataFrame(data, columns=["R", "G", "B", "pH"])

    df.to_csv("dataset.csv", index=False)

    print("\nDataset created successfully!")
    print("Total samples:", len(df))