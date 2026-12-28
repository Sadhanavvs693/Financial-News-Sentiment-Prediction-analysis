
import os
import torch
import torch.nn as nn
from tqdm import tqdm


from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from finbert_preprocessing import (
    train_loader,
    valid_loader,
    MODEL_NAME
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

EPOCHS = 1
LEARNING_RATE = 2e-5

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "finbert_best_model"
)

print("Device:", DEVICE)
print("Epochs:", EPOCHS)
print("Learning Rate:", LEARNING_RATE)

# ============================================================
# 2. LOAD PRETRAINED FINBERT
# ============================================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3
)

model.to(DEVICE)

print("\nFinBERT model loaded successfully!")
print("Number of labels:", model.config.num_labels)


# ============================================================
# 3. OPTIMIZER
# ============================================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# ============================================================
# 4. TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, train_loader):

    model.train()

    total_loss = 0

    for batch in tqdm(train_loader, desc="Training Batches"):

        input_ids = batch[0].to(DEVICE)
        attention_mask = batch[1].to(DEVICE)
        labels = batch[2].to(DEVICE)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    return average_loss


# ============================================================
# 5. VALIDATION FUNCTION
# ============================================================

def evaluate_model(model, valid_loader):

    model.eval()

    total_loss = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for batch in valid_loader:

            input_ids = batch[0].to(DEVICE)
            attention_mask = batch[1].to(DEVICE)
            labels = batch[2].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            total_loss += outputs.loss.item()

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    average_loss = total_loss / len(valid_loader)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro"
    )

    return average_loss, accuracy, macro_f1


# ============================================================
# 6. MODEL TRAINING
# ============================================================

best_valid_loss = float("inf")

print("\nStarting FinBERT Fine-Tuning...")

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    train_loss = train_one_epoch(
        model,
        train_loader
    )

    valid_loss, valid_accuracy, valid_macro_f1 = evaluate_model(
        model,
        valid_loader
    )

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {valid_loss:.4f}")
    print(f"Validation Accuracy: {valid_accuracy:.4f}")
    print(f"Validation Macro F1: {valid_macro_f1:.4f}")

    # Save best model based on validation loss
    if valid_loss < best_valid_loss:

        best_valid_loss = valid_loss

        model.save_pretrained(BEST_MODEL_PATH)

        print("Best FinBERT model saved!")

print("\nFinBERT Fine-Tuning Completed!")
print("Best Validation Loss:", round(best_valid_loss, 4))


# ============================================================
# 7. LOAD BEST FINBERT CHECKPOINT
# ============================================================

from transformers import AutoTokenizer

best_model = AutoModelForSequenceClassification.from_pretrained(
    BEST_MODEL_PATH
)

best_model.to(DEVICE)

best_model.eval()

print("\nBest FinBERT checkpoint loaded successfully!")

# ============================================================
# 8. FINAL VALIDATION PREDICTIONS
# ============================================================

all_predictions = []
all_labels = []

with torch.no_grad():

    for batch in valid_loader:

        input_ids = batch[0].to(DEVICE)
        attention_mask = batch[1].to(DEVICE)
        labels = batch[2].to(DEVICE)

        outputs = best_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# ============================================================
# 9. CLASSIFICATION REPORT
# ============================================================

target_names = [
    "Bullish",
    "Bearish",
    "Neutral"
]

print("\nFinBERT Classification Report:\n")

report = classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1, 2],
    target_names=target_names,
    digits=4
)

print("\nFinBERT Classification Report:")
print(report)

os.makedirs("artifacts", exist_ok=True)

with open("artifacts/finbert_classification_report.txt", "w") as file:
    file.write(report)

# ============================================================
# 10. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1, 2]
)

print("\nFinBERT Confusion Matrix:")
print(cm)

# ============================================================
# 11. SAVE EVALUATION RESULTS
# ============================================================

import numpy as np

os.makedirs("artifacts", exist_ok=True)

np.save(
    "artifacts/finbert_confusion_matrix.npy",
    cm
)
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names
)

plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.title("FinBERT Confusion Matrix")

plt.tight_layout()
plt.savefig("artifacts/finbert_confusion_matrix.png", dpi=300)
plt.close()

print("FinBERT confusion matrix image saved!")

print("\nFinBERT evaluation completed!")
