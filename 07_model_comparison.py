import os
import pandas as pd
import matplotlib.pyplot as plt

# Create artifacts directory
os.makedirs("artifacts", exist_ok=True)

# Model performance results
results = {
    "Model": ["Simple RNN", "LSTM", "GRU", "FinBERT"],
    "Accuracy": [0.7119, 0.7705, 0.7525, 0.8727],
    "Macro F1-Score": [0.5615, 0.6561, 0.6447, 0.8296]
}

comparison_df = pd.DataFrame(results)

print("\nModel Performance Comparison:")
print(comparison_df.to_string(index=False))

# Identify best model using Macro F1-Score
best_model = comparison_df.loc[
    comparison_df["Macro F1-Score"].idxmax()
]

print("\nBest Model:")
print(best_model)

# Save comparison results
comparison_df.to_csv(
    "artifacts/model_comparison_results.csv",
    index=False
)

# Accuracy comparison
plt.figure(figsize=(9, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["Accuracy"]
)

plt.title("Accuracy Comparison of RNN, LSTM, GRU and FinBERT")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig("artifacts/model_accuracy_comparison.png", dpi=300)
plt.close()

# Macro F1-score comparison
plt.figure(figsize=(9, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["Macro F1-Score"]
)

plt.title("Macro F1-Score Comparison of RNN, LSTM, GRU and FinBERT")
plt.xlabel("Models")
plt.ylabel("Macro F1-Score")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig("artifacts/model_f1_comparison.png", dpi=300)
plt.close()

print("\nModel comparison charts saved successfully!")
print("Comparison CSV saved successfully!")