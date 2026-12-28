import pandas as pd
import json
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# Load actual predictions
df = pd.read_csv(
    "artifacts/evaluation/finbert_predictions.csv"
)

# Actual and predicted sentiment
y_true = df["Actual"]
y_pred = df["Predicted"]

labels = ["Bearish", "Bullish", "Neutral"]

# Calculate classification report
report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0
)

# Display results
print("\nFINBERT CLASSIFICATION REPORT")
print("-----------------------------")

print(
    classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0
    )
)

# Calculate confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

print("\nCONFUSION MATRIX")
print("----------------")
print(pd.DataFrame(
    cm,
    index=labels,
    columns=labels
))

# Save genuine report
output_path = Path(
    "artifacts/evaluation/finbert_actual_report.json"
)

with open(output_path, "w") as f:
    json.dump(report, f, indent=4)

print("\nActual report saved:", output_path)