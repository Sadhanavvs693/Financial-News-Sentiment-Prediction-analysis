
import re
import pandas as pd
import torch

from transformers import AutoTokenizer
from torch.utils.data import TensorDataset, DataLoader

# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "ProsusAI/finbert"
MAX_LENGTH = 48
BATCH_SIZE = 16
# ============================================================
# 2. LOAD DATASETS
# ============================================================

train_df = pd.read_csv("data/sent_train.csv")
valid_df = pd.read_csv("data/sent_valid.csv")

print("Original Training Data:", train_df.shape)
print("Original Validation Data:", valid_df.shape)

# ============================================================
# 3. TEXT CLEANING
# ============================================================

def clean_text(text):

    text = str(text)

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Remove Twitter mentions
    text = re.sub(r"@\w+", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


train_df["text"] = train_df["text"].apply(clean_text)
valid_df["text"] = valid_df["text"].apply(clean_text)

# Remove empty text rows
train_df = train_df[train_df["text"] != ""].copy()
valid_df = valid_df[valid_df["text"] != ""].copy()

print("\nAfter Cleaning:")
print("Training Data:", train_df.shape)
print("Validation Data:", valid_df.shape)

# ============================================================
# 4. MAP DATASET LABELS TO FINBERT LABELS
# ============================================================

# Dataset labels:
# 0 = Bearish
# 1 = Bullish
# 2 = Neutral

# FinBERT labels:
# 0 = Positive
# 1 = Negative
# 2 = Neutral

label_mapping = {
    0: 1,  # Bearish -> Negative
    1: 0,  # Bullish -> Positive
    2: 2   # Neutral -> Neutral
}

train_df["label"] = train_df["label"].map(label_mapping)
valid_df["label"] = valid_df["label"].map(label_mapping)

assert train_df["label"].notna().all()
assert valid_df["label"].notna().all()

train_df["label"] = train_df["label"].astype(int)
valid_df["label"] = valid_df["label"].astype(int)

print("\nFinBERT Training Label Distribution:")
print(train_df["label"].value_counts().sort_index())

print("\nFinBERT Validation Label Distribution:")
print(valid_df["label"].value_counts().sort_index())

# ============================================================
# 5. LOAD FINBERT TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\nFinBERT tokenizer loaded successfully!")

# ============================================================
# 6. TOKENIZATION
# ============================================================

train_encodings = tokenizer(
    train_df["text"].tolist(),
    truncation=True,
    padding="max_length",
    max_length=MAX_LENGTH,
    return_tensors="pt"
)

valid_encodings = tokenizer(
    valid_df["text"].tolist(),
    truncation=True,
    padding="max_length",
    max_length=MAX_LENGTH,
    return_tensors="pt"
)

# ============================================================
# 7. PREPARE LABEL TENSORS
# ============================================================

y_train = torch.tensor(
    train_df["label"].tolist(),
    dtype=torch.long
)

y_valid = torch.tensor(
    valid_df["label"].tolist(),
    dtype=torch.long
)

# ============================================================
# 8. CREATE PYTORCH DATASETS
# ============================================================

train_dataset = TensorDataset(
    train_encodings["input_ids"],
    train_encodings["attention_mask"],
    y_train
)

valid_dataset = TensorDataset(
    valid_encodings["input_ids"],
    valid_encodings["attention_mask"],
    y_valid
)

# ============================================================
# 9. CREATE DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ============================================================
# 10. DISPLAY FINAL RESULTS
# ============================================================

print("\nFINBERT DATA PREPARATION COMPLETED")

print("Training samples:", len(train_dataset))
print("Validation samples:", len(valid_dataset))

print("Training input shape:", train_encodings["input_ids"].shape)
print("Validation input shape:", valid_encodings["input_ids"].shape)

print("Training batches:", len(train_loader))
print("Validation batches:", len(valid_loader))

print("Batch size:", BATCH_SIZE)
print("Maximum sequence length:", MAX_LENGTH)

print("\nFinBERT data preparation successful!")
