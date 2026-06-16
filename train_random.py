import pandas as pd
import pickle

from sklearn.ensemble import RandomForestRegressor
df = pd.read_csv("dataset.csv")
X = df[
[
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
]
y = df["pH"]

model = RandomForestRegressor(
    n_estimators=500,
    random_state=42
)

model.fit(X, y)

with open("rf_full.pkl", "wb") as f:
    pickle.dump(model, f)
print("Random Forest trained on all 102 images")
print("Model saved as rf_full.pkl")