import pandas as pd
import pickle
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor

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

base_tree = DecisionTreeRegressor(
    max_depth=4,
    random_state=42
)

model = AdaBoostRegressor(
    estimator=base_tree,
    n_estimators=300,
    learning_rate=0.05,
    random_state=42
)

model.fit(X, y)
with open("adaboost_full.pkl", "wb") as f:
    pickle.dump(model, f)
print("AdaBoost trained on all 102 images")
print("Model saved as adaboost_full.pkl")