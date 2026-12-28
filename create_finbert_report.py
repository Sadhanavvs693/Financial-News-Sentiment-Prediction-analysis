
import json
from pathlib import Path

# Create artifacts folder if needed
output_dir = Path("artifacts")
output_dir.mkdir(exist_ok=True)

# FinBERT classification report
report = {
    "Bullish": {
        "precision": 0.9121,
        "recall": 0.6989,
        "f1-score": 0.7914,
        "support": 475
    },
    "Bearish": {
        "precision": 0.7595,
        "recall": 0.8098,
        "f1-score": 0.7838,
        "support": 347
    },
    "Neutral": {
        "precision": 0.8894,
        "recall": 0.9393,
        "f1-score": 0.9137,
        "support": 1566
    },
    "accuracy": 0.8727,
    "macro avg": {
        "precision": 0.8536,
        "recall": 0.8160,
        "f1-score": 0.8296,
        "support": 2388
    },
    "weighted avg": {
        "precision": 0.8750,
        "recall": 0.8727,
        "f1-score": 0.8705,
        "support": 2388
    }
}

# Save JSON report
output_path = output_dir / "finbert_classification_report.json"

with open(output_path, "w") as file:
    json.dump(report, file, indent=4)

print("FinBERT classification report saved successfully!")
print(output_path)
