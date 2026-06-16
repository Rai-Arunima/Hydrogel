import pandas as pd
import pickle

from xgboost import XGBRegressor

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

model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model.fit(X, y)
with open("xgboost_full.pkl", "wb") as f:
    pickle.dump(model, f)

print("XGBoost trained on all 102 images")
print("Model saved as xgboost_full.pkl")