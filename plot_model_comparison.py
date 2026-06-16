import matplotlib.pyplot as plt
models = [
    "Linear\nRegression",
    "KNN",
    "Random\nForest",
    "SVR",
    "AdaBoost",
    "Gradient\nBoosting",
    "XGBoost",
    "ResNet18",
    "EfficientNet",
    "DenseNet121",
    "Custom\nCNN"
]
mae = [
    1.61,
    1.33,
    1.65,
    1.49,
    1.14,
    1.07,
    0.24,
    0.95,
    1.19,
    1.55,
    1.41
]
plt.figure(figsize=(12,6))
bars = plt.bar(models, mae)
plt.ylabel("MAE")
plt.xlabel("Models")
plt.title("Comparison of Different Models for Hydrogel pH Prediction")
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f"{height:.2f}",
        ha='center',
        va='bottom'
    )

plt.grid(axis='y')
plt.tight_layout()
plt.savefig(
    "model_comparison_mae.png",
    dpi=300
)
plt.show()