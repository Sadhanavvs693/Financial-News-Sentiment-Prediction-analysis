
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = ARTIFACT_DIR / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

EMBEDDING_DIM = 64
HIDDEN_DIM = 128
NUM_CLASSES = 3
BATCH_SIZE = 64

CLASS_NAMES = ["Bearish", "Bullish", "Neutral"]

# --------------------------------------------------
# 2. LOAD PREPROCESSED VALIDATION DATA
# --------------------------------------------------

data = np.load(ARTIFACT_DIR / "preprocessed_data.npz")

X_valid = torch.tensor(
    data["X_valid"],
    dtype=torch.long
)

y_valid = torch.tensor(
    data["y_valid"],
    dtype=torch.long
)

with open(ARTIFACT_DIR / "vocabulary.json", "r") as file:
    vocab = json.load(file)

VOCAB_SIZE = len(vocab)

print("=" * 55)
print("FINANCIAL NEWS SENTIMENT - MODEL EVALUATION")
print("=" * 55)

print("Validation samples:", len(X_valid))
print("Vocabulary size:", VOCAB_SIZE)
print("Validation labels:", y_valid.shape)

# --------------------------------------------------
# 3. DEFINE ORIGINAL MODEL ARCHITECTURES
# --------------------------------------------------

class SimpleRNN(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super(SimpleRNN, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.rnn = nn.RNN(
            embedding_dim,
            hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):

        embedded = self.embedding(x)

        output, hidden = self.rnn(embedded)

        lengths = (x != 0).sum(dim=1)

        last_output = output[
            torch.arange(x.size(0), device=x.device),
            lengths - 1
        ]

        return self.fc(last_output)


class LSTMModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super(LSTMModel, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):

        embedded = self.embedding(x)

        output, (hidden, cell) = self.lstm(embedded)

        lengths = (x != 0).sum(dim=1)

        last_output = output[
            torch.arange(x.size(0), device=x.device),
            lengths - 1
        ]

        return self.fc(last_output)


class GRUModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super(GRUModel, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):

        embedded = self.embedding(x)

        output, hidden = self.gru(embedded)

        lengths = (x != 0).sum(dim=1)

        last_output = output[
            torch.arange(x.size(0), device=x.device),
            lengths - 1
        ]

        return self.fc(last_output)


# --------------------------------------------------
# 4. INITIALIZE MODELS
# --------------------------------------------------

models = {
    "RNN": SimpleRNN(
        VOCAB_SIZE,
        EMBEDDING_DIM,
        HIDDEN_DIM,
        NUM_CLASSES
    ),

    "LSTM": LSTMModel(
        VOCAB_SIZE,
        EMBEDDING_DIM,
        HIDDEN_DIM,
        NUM_CLASSES
    ),

    "GRU": GRUModel(
        VOCAB_SIZE,
        EMBEDDING_DIM,
        HIDDEN_DIM,
        NUM_CLASSES
    )
}

checkpoint_paths = {
    "RNN": MODEL_DIR / "rnn_model.pth",
    "LSTM": MODEL_DIR / "lstm_model.pth",
    "GRU": MODEL_DIR / "gru_model.pth"
}

# --------------------------------------------------
# 5. EVALUATE EACH SAVED MODEL
# --------------------------------------------------

summary_results = []

for model_name, model in models.items():

    print("\n" + "=" * 55)
    print(f"Evaluating saved {model_name} model")
    print("=" * 55)

    checkpoint_path = checkpoint_paths[model_name]

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    # Load the exact saved weights
    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for start in range(0, len(X_valid), BATCH_SIZE):

            batch_X = X_valid[start:start + BATCH_SIZE].to(DEVICE)
            batch_y = y_valid[start:start + BATCH_SIZE].to(DEVICE)

            outputs = model(batch_X)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                batch_y.cpu().numpy()
            )

    # Convert to NumPy arrays
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)

    # Overall metrics
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    # Print metrics
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {f1:.4f}")

    print("\nClassification Report:")

    report = classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1, 2]
    )

    print("Confusion Matrix:")
    print(cm)

    # Save confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    cm_df.to_csv(
        OUTPUT_DIR / f"{model_name.lower()}_confusion_matrix.csv"
    )

    # Save detailed classification report
    with open(
        OUTPUT_DIR / f"{model_name.lower()}_classification_report.json",
        "w"
    ) as file:

        json.dump(report, file, indent=4)

    # Save individual predictions for error analysis
    predictions_df = pd.DataFrame({
        "Actual": [CLASS_NAMES[i] for i in all_labels],
        "Predicted": [CLASS_NAMES[i] for i in all_predictions],
        "Correct": all_labels == all_predictions
    })

    predictions_df.to_csv(
        OUTPUT_DIR / f"{model_name.lower()}_predictions.csv",
        index=False
    )

    # Store summary
    summary_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro F1": f1
    })


# --------------------------------------------------
# 6. SAVE FINAL MODEL COMPARISON
# --------------------------------------------------

summary_df = pd.DataFrame(summary_results)

summary_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 55)
print("FINAL SAVED MODEL COMPARISON")
print("=" * 55)

print(summary_df.to_string(index=False))

print("\nEvaluation completed successfully!")

print("Results saved in:", OUTPUT_DIR)
