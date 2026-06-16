import matplotlib.pyplot as plt
# Actual pH values
actual = [
    4.60,
    2.41,
    7.01,
    10.30,
    8.85,
    13.59,
    3.67,
    5.30,
    12.60,
    1.04
]
# Predicted pH values 
predicted = [
    4.25,
    2.24,
    7.01,
    10.10,
    8.20,
    13.25,
    3.48,
    5.29,
    12.60,
    1.48
]

samples = range(1, 11)
plt.figure(figsize=(8,5))
plt.plot(
    samples,
    actual,
    marker='o',
    linewidth=2,
    label='Actual pH'
)
plt.plot(
    samples,
    predicted,
    marker='s',
    linewidth=2,
    label='Predicted pH'
)
plt.xlabel("Test Sample")
plt.ylabel("pH Value")
plt.title("Actual vs Predicted pH (External Validation)")
plt.xticks(samples)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(
    "actual_vs_predicted.png",
    dpi=300
)
plt.show()