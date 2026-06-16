import pandas as pd
import pickle

from sklearn.linear_model import LinearRegression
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
model = LinearRegression()
model.fit(X, y)
with open("linear_full.pkl", "wb") as f:
    pickle.dump(model, f)
print("Linear Regression trained on all 102 images")
print("Model saved as linear_full.pkl")