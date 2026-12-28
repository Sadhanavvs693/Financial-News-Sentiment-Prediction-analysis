
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

MODEL_PATH = "models/finbert_best_model"

# FinBERT output order:
# 0 = Positive
# 1 = Negative
# 2 = Neutral

LABEL_MAPPING = {
    0: "Bullish",
    1: "Bearish",
    2: "Neutral"
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

def load_model():

    print("Loading fine-tuned FinBERT model...")

    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.to(DEVICE)
    model.eval()

    print(f"Model loaded successfully on {DEVICE}.\n")

    return tokenizer, model


# --------------------------------------------------
# 3. PREDICT SENTIMENT
# --------------------------------------------------

def predict_sentiment(text, tokenizer, model):

    if not text.strip():
        print("Please enter valid financial news text.")
        return

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=48
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    predicted_sentiment = LABEL_MAPPING[predicted_class]

    confidence = probabilities[0][predicted_class].item() * 100

    # --------------------------------------------------
    # 4. DISPLAY RESULTS
    # --------------------------------------------------

    print("\nFinancial News Sentiment Prediction")
    print("-----------------------------------")

    print(f"Input Text: {text}")

    print(f"\nPredicted Sentiment: {predicted_sentiment}")

    print(f"Prediction Confidence: {confidence:.2f}%")

    print("\nClass Probabilities:")

    for class_id, sentiment in LABEL_MAPPING.items():

        probability = probabilities[0][class_id].item() * 100

        print(f"{sentiment}: {probability:.2f}%")


# --------------------------------------------------
# 5. MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    tokenizer, model = load_model()

    print("Financial News Sentiment Prediction")
    print("Enter 'exit' to close the program.\n")

    while True:

        user_text = input("Enter financial news paragraph: ")

        if user_text.strip().lower() == "exit":
            print("Exiting prediction program.")
            break

        predict_sentiment(
            user_text,
            tokenizer,
            model
        )

        print("\n" + "=" * 50 + "\n")
