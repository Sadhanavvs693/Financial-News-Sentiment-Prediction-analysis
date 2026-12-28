
import pandas as pd
import re
import numpy as np
import os
import json
from collections import Counter

# ============================================================
# 1. LOAD DATASETS
# ============================================================

train_df = pd.read_csv("data/sent_train.csv")
valid_df = pd.read_csv("data/sent_valid.csv")

print("Original Training Dataset:", train_df.shape)
print("Original Validation Dataset:", valid_df.shape)

print("\nOriginal Training Tweets:")
print(train_df["text"].head())

print("\nOriginal Validation Tweets:")
print(valid_df["text"].head())


# ============================================================
# 2. REMOVE URLs
# ============================================================

def remove_urls(text):
    return re.sub(r"https?://\S+|www\.\S+", "", text)

train_df["cleaned_text"] = train_df["text"].apply(remove_urls)
valid_df["cleaned_text"] = valid_df["text"].apply(remove_urls)

print("\nOriginal Tweet:")
print(train_df["text"].iloc[0])

print("\nAfter URL Removal:")
print(train_df["cleaned_text"].iloc[0])


# ============================================================
# 3. REMOVE EXTRA SPACES
# ============================================================

def remove_extra_spaces(text):
    return re.sub(r"\s+", " ", text).strip()

train_df["cleaned_text"] = train_df["cleaned_text"].apply(remove_extra_spaces)
valid_df["cleaned_text"] = valid_df["cleaned_text"].apply(remove_extra_spaces)


# ============================================================
# 4. REMOVE TWITTER MENTIONS
# ============================================================

def remove_mentions(text):
    return re.sub(r"(?<![A-Za-z0-9_])@[A-Za-z0-9_]+", "", text)

train_df["cleaned_text"] = train_df["cleaned_text"].apply(remove_mentions)
valid_df["cleaned_text"] = valid_df["cleaned_text"].apply(remove_mentions)

train_df["cleaned_text"] = train_df["cleaned_text"].apply(remove_extra_spaces)
valid_df["cleaned_text"] = valid_df["cleaned_text"].apply(remove_extra_spaces)

print("\nAfter Mention Removal:")
print(train_df["cleaned_text"].iloc[0])


# ============================================================
# 5. CONVERT TEXT TO LOWERCASE
# ============================================================

def convert_lowercase(text):
    return text.lower()

train_df["cleaned_text"] = train_df["cleaned_text"].apply(convert_lowercase)
valid_df["cleaned_text"] = valid_df["cleaned_text"].apply(convert_lowercase)

print("\nAfter Lowercase Conversion:")
print(train_df["cleaned_text"].iloc[0])


# ============================================================
# 6. CHECK CLEANED TEXT
# ============================================================

print("\nMissing Values in Cleaned Text:")
print("Training:", train_df["cleaned_text"].isnull().sum())
print("Validation:", valid_df["cleaned_text"].isnull().sum())

print("\nSample Original and Cleaned Tweets:")

for i in range(5):
    print("\nOriginal:", train_df["text"].iloc[i])
    print("Cleaned:", train_df["cleaned_text"].iloc[i])

print("\nEmpty Cleaned Tweets:")

print(
    "Training:",
    (train_df["cleaned_text"].str.strip() == "").sum()
)

print(
    "Validation:",
    (valid_df["cleaned_text"].str.strip() == "").sum()
)

empty_tweets = train_df[
    train_df["cleaned_text"].str.strip() == ""
]

print("\nOriginal Tweets That Became Empty:")
print(
    empty_tweets[["text", "label", "cleaned_text"]].to_string(index=False)
)


# ============================================================
# 7. REMOVE EMPTY CLEANED TWEETS
# ============================================================

train_df = train_df[
    train_df["cleaned_text"].str.strip() != ""
].copy()

valid_df = valid_df[
    valid_df["cleaned_text"].str.strip() != ""
].copy()

print("\nDataset Shapes After Removing Empty Tweets:")
print("Training:", train_df.shape)
print("Validation:", valid_df.shape)


# ============================================================
# 8. TOKENIZATION
# ============================================================

def tokenize_text(text):
    tokens = re.findall(
        r":\)|:\(|\$?[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?",
        text.lower()
    )
    return tokens

train_df["tokens"] = train_df["cleaned_text"].apply(tokenize_text)
valid_df["tokens"] = valid_df["cleaned_text"].apply(tokenize_text)

print("\nTokenization Results:")

for i in range(5):
    print("\nCleaned Text:", train_df["cleaned_text"].iloc[i])
    print("Tokens:", train_df["tokens"].iloc[i])


# ============================================================
# 9. CHECK AND REMOVE ZERO-TOKEN TWEETS
# ============================================================

print("\nZero-Token Tweets Before Removal:")

print(
    "Training:",
    (train_df["tokens"].apply(len) == 0).sum()
)
# Inspect training rows that contain zero tokens
zero_token_tweets = train_df[
    train_df["tokens"].apply(len) == 0
]

print("\nOriginal Training Tweets With Zero Tokens:")
print(
    zero_token_tweets[
        ["text", "cleaned_text", "label"]
    ].to_string(index=False)
)
print(
    "Validation:",
    (valid_df["tokens"].apply(len) == 0).sum()
)

train_df = train_df[
    train_df["tokens"].apply(len) > 0
].copy()

valid_df = valid_df[
    valid_df["tokens"].apply(len) > 0
].copy()

print("\nDataset Shapes After Removing Zero-Token Tweets:")
print("Training:", train_df.shape)
print("Validation:", valid_df.shape)


# ============================================================
# 10. BUILD VOCABULARY USING TRAINING DATA ONLY
# ============================================================

word_counts = Counter(
    word
    for tokens in train_df["tokens"]
    for word in tokens
)

vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word in word_counts:
    vocab[word] = len(vocab)

print("\nVocabulary Size:", len(vocab))

print("\nFirst 20 Vocabulary Entries:")

for word, index in list(vocab.items())[:20]:
    print(word, ":", index)


# ============================================================
# 11. CONVERT TOKENS INTO NUMERICAL SEQUENCES
# ============================================================

def convert_to_sequences(tokens):
    return [
        vocab.get(word, vocab["<UNK>"])
        for word in tokens
    ]

train_df["sequences"] = train_df["tokens"].apply(convert_to_sequences)
valid_df["sequences"] = valid_df["tokens"].apply(convert_to_sequences)

print("\nNumerical Sequence Results:")

for i in range(5):
    print("\nTokens:", train_df["tokens"].iloc[i])
    print("Sequence:", train_df["sequences"].iloc[i])


# ============================================================
# 12. SEQUENCE LENGTH ANALYSIS
# ============================================================

train_df["sequence_length"] = train_df["sequences"].apply(len)

print("\nSequence Length Statistics:")
print(train_df["sequence_length"].describe())

print("\nMaximum Sequence Length:")
print(train_df["sequence_length"].max())

print("\n95th Percentile Sequence Length:")
print(train_df["sequence_length"].quantile(0.95))


# ============================================================
# 13. CHECK SEQUENCE TRUNCATION
# ============================================================

MAX_LEN = 20

train_truncated = (
    train_df["sequence_length"] > MAX_LEN
).sum()

valid_truncated = (
    valid_df["sequences"].apply(len) > MAX_LEN
).sum()

print("\n--- SEQUENCE TRUNCATION CHECK ---")

print("Training sequences truncated:", train_truncated)
print("Validation sequences truncated:", valid_truncated)

print(
    "Training truncation percentage:",
    round(train_truncated / len(train_df) * 100, 2), "%"
)

print(
    "Validation truncation percentage:",
    round(valid_truncated / len(valid_df) * 100, 2), "%"
)


# ============================================================
# 14. PADDING SEQUENCES
# ============================================================

def pad_sequences_manual(sequences, max_len):
    padded = np.zeros(
        (len(sequences), max_len),
        dtype=np.int32
    )

    for i, sequence in enumerate(sequences):
        sequence = sequence[:max_len]
        padded[i, :len(sequence)] = sequence

    return padded

X_train = pad_sequences_manual(
    train_df["sequences"].tolist(),
    MAX_LEN
)

X_valid = pad_sequences_manual(
    valid_df["sequences"].tolist(),
    MAX_LEN
)

print("\nPadded Sequence Shapes:")
print("Training:", X_train.shape)
print("Validation:", X_valid.shape)

print("\nFirst Padded Sequence:")
print(X_train[0])

print("\nSecond Padded Sequence:")
print(X_train[1])


# ============================================================
# 15. PREPARE SENTIMENT LABELS
# ============================================================

y_train = train_df["label"].to_numpy(dtype=np.int64)
y_valid = valid_df["label"].to_numpy(dtype=np.int64)

print("\nLabel Shapes:")
print("Training:", y_train.shape)
print("Validation:", y_valid.shape)

print("\nUnique Training Labels:")
print(np.unique(y_train))

print("\nUnique Validation Labels:")
print(np.unique(y_valid))

print("\nFirst 10 Training Labels:")
print(y_train[:10])


# ============================================================
# 16. FINAL SENTIMENT DISTRIBUTION
# ============================================================

print("\nFinal Training Sentiment Distribution:")
print(train_df["label"].value_counts().sort_index())

print("\nFinal Validation Sentiment Distribution:")
print(valid_df["label"].value_counts().sort_index())


# ============================================================
# 17. SAVE PREPROCESSED DATA, VOCABULARY AND CONFIGURATION
# ============================================================

os.makedirs("artifacts", exist_ok=True)

# Save training and validation data
np.savez_compressed(
    "artifacts/preprocessed_data.npz",
    X_train=X_train,
    X_valid=X_valid,
    y_train=y_train,
    y_valid=y_valid
)

# Save vocabulary
with open("artifacts/vocabulary.json", "w") as file:
    json.dump(vocab, file)

# Save preprocessing configuration
with open("artifacts/preprocessing_config.json", "w") as file:
    json.dump({"MAX_LEN": MAX_LEN}, file, indent=4)

print("\nPreprocessed Data Saved Successfully!")
print("Vocabulary Saved Successfully!")
print("Preprocessing Configuration Saved Successfully!")