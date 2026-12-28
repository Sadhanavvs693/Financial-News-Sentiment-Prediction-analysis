
import streamlit as st
import torch
import torch.nn as nn
import json
import re
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --------------------------------------------------
# 1. LOAD VOCABULARY
# --------------------------------------------------

with open("artifacts/vocabulary.json", "r") as file:
    vocab = json.load(file)

vocab_size = len(vocab)

# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

label_names = {
    0: "Bearish",
    1: "Bullish",
    2: "Neutral"
}

finbert_labels = {
    0: "Bullish",
    1: "Bearish",
    2: "Neutral"
}

MAX_LEN = 20
EMBEDDING_DIM = 64
HIDDEN_DIM = 128
NUM_CLASSES = 3

device = torch.device("cpu")

# --------------------------------------------------
# 3. STREAMLIT PAGE
# --------------------------------------------------

st.set_page_config(
    page_title="Financial News Sentiment Prediction",
    page_icon="📈",
    layout="centered"
)

st.title("Financial News Sentiment Prediction")

st.write(
    "Enter financial news text to predict its sentiment "
    "using Deep Learning models."
)

st.success("Vocabulary loaded successfully!")
st.write("Vocabulary size:", vocab_size)

# --------------------------------------------------
# 4. SIMPLE RNN ARCHITECTURE
# --------------------------------------------------

class SimpleRNN(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super(SimpleRNN, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )

        self.rnn = nn.RNN(
            embedding_dim, hidden_dim, batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):

        embedded = self.embedding(x)
        output, hidden = self.rnn(embedded)

        lengths = (x != 0).sum(dim=1)

        last_output = output[
            torch.arange(x.size(0)),
            lengths - 1
        ]

        return self.fc(last_output)


# --------------------------------------------------
# 5. LSTM ARCHITECTURE
# --------------------------------------------------

class LSTMModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super(LSTMModel, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )

        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):

        embedded = self.embedding(x)
        output, (hidden, cell) = self.lstm(embedded)

        lengths = (x != 0).sum(dim=1)

        last_output = output[
            torch.arange(x.size(0)),
            lengths - 1
        ]

        return self.fc(last_output)


# --------------------------------------------------
# 6. GRU ARCHITECTURE
# --------------------------------------------------

class GRUModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super(GRUModel, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )

        self.gru = nn.GRU(
            embedding_dim, hidden_dim, batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):

        embedded = self.embedding(x)
        output, hidden = self.gru(embedded)

        lengths = (x != 0).sum(dim=1)

        last_output = output[
            torch.arange(x.size(0)),
            lengths - 1
        ]

        return self.fc(last_output)


# --------------------------------------------------
# 7. LOAD RNN, LSTM AND GRU MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    rnn_model = SimpleRNN(
        vocab_size, EMBEDDING_DIM, HIDDEN_DIM, NUM_CLASSES
    )

    rnn_model.load_state_dict(
        torch.load(
            "models/rnn_model.pth",
            map_location=device,
            weights_only=True
        )
    )
    rnn_model.eval()

    lstm_model = LSTMModel(
        vocab_size, EMBEDDING_DIM, HIDDEN_DIM, NUM_CLASSES
    )

    lstm_model.load_state_dict(
        torch.load(
            "models/lstm_model.pth",
            map_location=device,
            weights_only=True
        )
    )
    lstm_model.eval()

    gru_model = GRUModel(
        vocab_size, EMBEDDING_DIM, HIDDEN_DIM, NUM_CLASSES
    )

    gru_model.load_state_dict(
        torch.load(
            "models/gru_model.pth",
            map_location=device,
            weights_only=True
        )
    )
    gru_model.eval()

    return rnn_model, lstm_model, gru_model


rnn_model, lstm_model, gru_model = load_models()

st.success("RNN, LSTM and GRU models loaded successfully!")


# --------------------------------------------------
# 8. LOAD FINBERT MODEL
# --------------------------------------------------

@st.cache_resource
def load_finbert():

    model_path = "models/finbert_best_model"

    tokenizer = AutoTokenizer.from_pretrained(
        "ProsusAI/finbert"
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path
    )

    model.to(device)
    model.eval()

    return tokenizer, model


finbert_tokenizer, finbert_model = load_finbert()

st.success("FinBERT model loaded successfully!")


# --------------------------------------------------
# 9. VALIDATION DATASET DISTRIBUTION
# --------------------------------------------------

st.subheader("Validation Dataset Sentiment Distribution")

validation_distribution = {
    "Bearish": 347,
    "Bullish": 475,
    "Neutral": 1566
}

st.bar_chart(
    validation_distribution,
    horizontal=True
)

st.caption(
    "Sentiment distribution of the validation dataset."
)


# --------------------------------------------------
# 10. RNN TEXT PREPROCESSING
# --------------------------------------------------

def clean_text(text):

    text = re.sub(
        r"https?://\S+|www\.\S+",
        "",
        text
    )

    text = re.sub(
        r"(?<![A-Za-z0-9_])@[A-Za-z0-9_]+",
        "",
        text
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text.lower()


def tokenize_text(text):

    tokens = re.findall(
        r":\)|:\(|\$?[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?",
        text.lower()
    )

    return tokens


def convert_to_sequence(tokens):

    return [
        vocab.get(word, vocab["<UNK>"])
        for word in tokens
    ]


def pad_sequence(sequence):

    padded = np.zeros(
        (1, MAX_LEN),
        dtype=np.int64
    )

    sequence = sequence[:MAX_LEN]

    padded[0, :len(sequence)] = sequence

    return torch.tensor(
        padded,
        dtype=torch.long
    )


# --------------------------------------------------
# 11. RNN MODEL PREDICTION
# --------------------------------------------------

def predict_sentiment(model, text):

    cleaned_text = clean_text(text)
    tokens = tokenize_text(cleaned_text)

    if len(tokens) == 0:
        return None, None, None

    sequence = convert_to_sequence(tokens)
    input_tensor = pad_sequence(sequence).to(device)

    model.eval()

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )

        predicted_class = torch.argmax(
            probabilities, dim=1
        ).item()

        confidence = probabilities[
            0, predicted_class
        ].item()

    predicted_sentiment = label_names[predicted_class]

    probability_scores = {
        label_names[i]: float(probabilities[0][i])
        for i in range(NUM_CLASSES)
    }

    return (
        predicted_sentiment,
        confidence,
        probability_scores
    )


# --------------------------------------------------
# 12. FINBERT MODEL PREDICTION
# --------------------------------------------------

def predict_finbert(text):

    cleaned_text = re.sub(
        r"http\S+|www\.\S+",
        " ",
        text
    )

    cleaned_text = re.sub(
        r"@\w+",
        " ",
        cleaned_text
    )

    cleaned_text = re.sub(
        r"\s+",
        " ",
        cleaned_text
    ).strip()

    if not cleaned_text:
        return None, None, None

    inputs = finbert_tokenizer(
        cleaned_text,
        truncation=True,
        padding="max_length",
        max_length=48,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = finbert_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits, dim=1
        )

    probabilities = probabilities.cpu().numpy()[0]

    predicted_class = int(np.argmax(probabilities))

    sentiment = finbert_labels[predicted_class]

    confidence = float(probabilities[predicted_class])

    probability_scores = {
        finbert_labels[i]: float(probabilities[i])
        for i in range(3)
    }

    return sentiment, confidence, probability_scores


# --------------------------------------------------
# 13. MODEL SELECTION
# --------------------------------------------------

st.subheader("Choose a Deep Learning Model")

model_choice = st.selectbox(
    "Select Model",
    ["GRU", "LSTM", "Simple RNN", "FinBERT"]
)


# --------------------------------------------------
# 14. FINANCIAL NEWS INPUT
# --------------------------------------------------

st.subheader("Enter Financial News")

user_input = st.text_area(
    "News Text",
    placeholder=(
        "Example: The company reported strong quarterly "
        "earnings and revenue growth."
    )
)


# --------------------------------------------------
# 15. GENERATE PREDICTION
# --------------------------------------------------

if st.button("Predict Sentiment"):

    if not user_input.strip():

        st.warning(
            "Please enter some financial news text."
        )

    else:

        if model_choice == "FinBERT":

            sentiment, confidence, probability_scores = (
                predict_finbert(user_input)
            )

        else:

            if model_choice == "GRU":
                selected_model = gru_model

            elif model_choice == "LSTM":
                selected_model = lstm_model

            else:
                selected_model = rnn_model

            sentiment, confidence, probability_scores = (
                predict_sentiment(
                    selected_model,
                    user_input
                )
            )

        if sentiment is None:

            st.warning(
                "Please enter meaningful financial news text."
            )

        else:

            # Prediction result
            st.subheader("Prediction Result")

            if sentiment == "Bullish":

                st.success(
                    f"Sentiment: {sentiment}"
                )

            elif sentiment == "Bearish":

                st.error(
                    f"Sentiment: {sentiment}"
                )

            else:

                st.info(
                    f"Sentiment: {sentiment}"
                )

            # Confidence score
            st.metric(
                "Prediction Confidence",
                f"{confidence * 100:.2f}%"
            )

            # Probability chart
            st.subheader(
                "Sentiment Probability Distribution"
            )

            probability_percentages = {
                label: round(score * 100, 2)
                for label, score in probability_scores.items()
            }

            st.bar_chart(
                probability_percentages,
                horizontal=True
            )

            st.caption(
                f"Predictions generated using {model_choice}. "
                "Probabilities represent the model's confidence "
                "for each sentiment class."
            )
