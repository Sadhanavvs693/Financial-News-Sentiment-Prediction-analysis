
import re
import pandas as pd
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter

# Configuration
MODEL_PATH = "models/finbert_best_model"
VALID_PATH = "data/sent_valid.csv"

OUTPUT_DIR = Path("artifacts/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "finbert_predictions.csv"

MAX_LENGTH = 48
BATCH_SIZE = 16
DEVICE = torch.device("cpu")

# FinBERT class mapping
FINBERT_LABELS = {
    0: "Bullish",
    1: "Bearish",
    2: "Neutral"
}

DATASET_LABELS = {
    0: "Bearish",
    1: "Bullish",
    2: "Neutral"
}

# Same text cleaning as original preprocessing
def clean_text(text):

    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# Load validation data
valid_df = pd.read_csv(VALID_PATH)

valid_df["text"] = valid_df["text"].apply(clean_text)

valid_df = valid_df[
    valid_df["text"] != ""
].copy().reset_index(drop=True)

texts = valid_df["text"].tolist()

actual_labels = [
    DATASET_LABELS[int(label)]
    for label in valid_df["label"].tolist()
]

print("Validation samples:", len(texts))

# Load trained model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(DEVICE)
model.eval()

print("FinBERT checkpoint loaded successfully!")

# Tokenize using original preprocessing settings
encodings = tokenizer(
    texts,
    truncation=True,
    padding="max_length",
    max_length=MAX_LENGTH,
    return_tensors="pt"
)

dataset = TensorDataset(
    encodings["input_ids"],
    encodings["attention_mask"]
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Generate predictions
all_predictions = []

print("\nGenerating FinBERT predictions...")

with torch.no_grad():

    for batch in loader:

        input_ids = batch[0].to(DEVICE)
        attention_mask = batch[1].to(DEVICE)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

print("\nRaw prediction class counts:")
print(Counter(all_predictions))

# Convert predictions into sentiment labels
predicted_labels = [
    FINBERT_LABELS[p]
    for p in all_predictions
]

# Create results
results_df = pd.DataFrame({
    "Actual": actual_labels,
    "Predicted": predicted_labels,
    "News": texts
})

results_df["Correct"] = (
    results_df["Actual"] == results_df["Predicted"]
)

# Save CSV
results_df.to_csv(OUTPUT_PATH, index=False)

# Display evaluation
correct = results_df["Correct"].sum()
accuracy = correct / len(results_df)

print("\nFinBERT Prediction Summary")
print("Total samples:", len(results_df))
print("Correct predictions:", correct)
print("Incorrect predictions:", len(results_df) - correct)
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nPrediction counts:")
print(results_df["Predicted"].value_counts())

print("\nPrediction CSV saved successfully!")
print(OUTPUT_PATH)
