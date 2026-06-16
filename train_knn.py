import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
df = pd.read_csv("dataset.csv")
X = df[
[
    "R_med","G_med","B_med",
    "R_mean","G_mean","B_mean",
    "R_std","G_std","B_std",
    "R_ratio","G_ratio","B_ratio",
    "H_med","S_med","V_med"
]
]

y = df["pH"]

model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsRegressor(
        n_neighbors=3,
        weights="distance"
    ))
])

model.fit(X, y)

with open("knn_full.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained on all 102 images")