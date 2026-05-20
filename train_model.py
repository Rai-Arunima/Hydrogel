import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
import pickle

# Load dataset
data = pd.read_csv("dataset.csv")

print("Dataset preview:")
print(data.head())

X = data[["r", "g", "b"]]
y = data["pH"]

# 🔥 Best for small dataset
model = KNeighborsRegressor(n_neighbors=2)

model.fit(X, y)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved successfully!")