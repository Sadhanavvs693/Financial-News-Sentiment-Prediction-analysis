
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Model Evaluation & Comparison",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Model Evaluation & Comparison")

st.write(
    "Compare Simple RNN, LSTM, GRU and FinBERT "
    "for financial sentiment classification."
)

st.divider()

# --------------------------------------------------
# 2. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

EVAL_DIR = BASE_DIR / "artifacts" / "evaluation"
ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_FILES = {
    "Simple RNN": "rnn",
    "LSTM": "lstm",
    "GRU": "gru"
}

CLASS_NAMES = ["Bearish", "Bullish", "Neutral"]

FINBERT_CLASS_NAMES = ["Bearish", "Bullish", "Neutral"]


# --------------------------------------------------
# 3. LOAD MODEL RESULTS
# --------------------------------------------------

@st.cache_data
def load_comparison():

    path = EVAL_DIR / "model_comparison.csv"

    if not path.exists():
        raise FileNotFoundError(
            "RNN, LSTM and GRU comparison CSV not found."
        )

    results = pd.read_csv(path)

    # Load actual FinBERT evaluation report
    finbert_path = EVAL_DIR / "finbert_actual_report.json"

    if not finbert_path.exists():
        raise FileNotFoundError(
            "FinBERT actual classification report not found."
        )

    with open(finbert_path, "r") as file:
        report = json.load(file)

    finbert_results = {
        "Model": "FinBERT",
        "Accuracy": report["accuracy"],
        "Precision": report["macro avg"]["precision"],
        "Recall": report["macro avg"]["recall"],
        "Macro F1": report["macro avg"]["f1-score"]
    }

    results = pd.concat(
        [results, pd.DataFrame([finbert_results])],
        ignore_index=True
    )

    results["Model"] = results["Model"].replace({
        "RNN": "Simple RNN"
    })

    return results


try:
    results = load_comparison()

except (FileNotFoundError, KeyError) as error:
    st.error(str(error))
    st.stop()


# --------------------------------------------------
# 4. PERFORMANCE HIGHLIGHTS
# --------------------------------------------------

st.subheader("Performance Highlights")

best_accuracy = results.loc[
    results["Accuracy"].idxmax()
]

best_f1 = results.loc[
    results["Macro F1"].idxmax()
]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Best Accuracy",
        f"{best_accuracy['Accuracy'] * 100:.2f}%",
        best_accuracy["Model"]
    )

with col2:
    st.metric(
        "Best Macro F1",
        f"{best_f1['Macro F1']:.4f}",
        best_f1["Model"]
    )

with col3:
    st.metric(
        "Validation Samples",
        "2,388"
    )

st.success(
    f"{best_f1['Model']} achieved the highest Macro F1 "
    f"({best_f1['Macro F1']:.4f})."
)

st.caption(
    "FinBERT was fine-tuned for one epoch. "
    "All metrics represent validation performance."
)

st.divider()

# --------------------------------------------------
# 5. MODEL PERFORMANCE CHARTS
# --------------------------------------------------

st.subheader("Model Performance Comparison")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Accuracy Comparison**")

    st.bar_chart(
        results.set_index("Model")[["Accuracy"]],
        horizontal=True
    )

with col2:
    st.markdown("**Macro F1 Comparison**")

    st.bar_chart(
        results.set_index("Model")[["Macro F1"]],
        horizontal=True
    )

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Macro Precision Comparison**")

    st.bar_chart(
        results.set_index("Model")[["Precision"]],
        horizontal=True
    )

with col2:
    st.markdown("**Macro Recall Comparison**")

    st.bar_chart(
        results.set_index("Model")[["Recall"]],
        horizontal=True
    )

# --------------------------------------------------
# 6. COMPLETE PERFORMANCE TABLE
# --------------------------------------------------

st.subheader("Model Performance Summary")

display_results = results.copy()

display_results["Accuracy"] = (
    display_results["Accuracy"] * 100
).round(2).astype(str) + "%"

for column in ["Precision", "Recall", "Macro F1"]:
    display_results[column] = (
        display_results[column].round(4)
    )

st.dataframe(
    display_results,
    use_container_width=True,
    hide_index=True
)

st.divider()

# --------------------------------------------------
# 7. CLASS-WISE PERFORMANCE
# --------------------------------------------------

st.subheader("Class-wise Performance")

selected_model = st.selectbox(
    "Select model for class-wise evaluation",
    ["Simple RNN", "LSTM", "GRU", "FinBERT"]
)

if selected_model == "FinBERT":

    report_path = (
    EVAL_DIR / "finbert_actual_report.json"
)

    class_order = FINBERT_CLASS_NAMES

else:

    file_prefix = MODEL_FILES[selected_model]

    report_path = (
        EVAL_DIR /
        f"{file_prefix}_classification_report.json"
    )

    class_order = CLASS_NAMES


if report_path.exists():

    with open(report_path, "r") as file:
        report = json.load(file)

    class_metrics = pd.DataFrame([
        {
            "Sentiment": sentiment,
            "Precision": report[sentiment]["precision"],
            "Recall": report[sentiment]["recall"],
            "F1-Score": report[sentiment]["f1-score"],
            "Support": int(report[sentiment]["support"])
        }
        for sentiment in class_order
    ])

    st.dataframe(
        class_metrics.round(4),
        use_container_width=True,
        hide_index=True
    )

else:

    st.warning(
        f"Classification report not found: {report_path.name}"
    )

st.divider()

# --------------------------------------------------
# 8. CONFUSION MATRIX
# --------------------------------------------------

st.subheader("Confusion Matrix")

if selected_model == "FinBERT":

    matrix_path = (
        ARTIFACT_DIR / "finbert_confusion_matrix.npy"
    )

    class_order = FINBERT_CLASS_NAMES

else:

    file_prefix = MODEL_FILES[selected_model]

    matrix_path = (
        EVAL_DIR /
        f"{file_prefix}_confusion_matrix.csv"
    )

    class_order = CLASS_NAMES


if matrix_path.exists():

    if selected_model == "FinBERT":
        matrix = np.load(matrix_path)

    else:
        matrix_df = pd.read_csv(
            matrix_path,
            index_col=0
        )
        matrix = matrix_df.values

    fig, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))

    ax.set_xticklabels(class_order)
    ax.set_yticklabels(class_order)

    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("Actual Sentiment")

    ax.set_title(
        f"{selected_model} Confusion Matrix"
    )

    for i in range(3):
        for j in range(3):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(image, ax=ax)

    st.pyplot(fig)
    plt.close(fig)

else:

    st.warning(
        f"Confusion matrix not found: {matrix_path.name}"
    )

st.caption(
    "Rows represent actual sentiment; "
    "columns represent predicted sentiment."
)

st.divider()

# --------------------------------------------------
# 9. MODEL COMPARISON INSIGHTS
# --------------------------------------------------

st.subheader("Model Comparison Insights")

st.markdown("""
- **Simple RNN:** Baseline recurrent neural network.
- **LSTM:** Captures long-term sequential dependencies.
- **GRU:** Uses a simplified gated recurrent architecture.
- **FinBERT:** Finance-domain pretrained transformer fine-tuned
  for sentiment classification.
- **Class imbalance:** Neutral sentiment has substantially
  more validation samples than Bearish and Bullish.
- **Classification challenge:** Bearish and Bullish sentiment
  remain more difficult to distinguish.
""")

st.info(
    "FinBERT achieved the highest validation accuracy and "
    "macro F1-score among the four evaluated models. "
    "It was fine-tuned for one epoch."
)

# --------------------------------------------------
# 10. ERROR ANALYSIS
# --------------------------------------------------

st.divider()

st.header("Error Analysis")

st.write(
    "Explore incorrectly classified financial news "
    "using the saved model predictions."
)

VALID_PATH = BASE_DIR / "data" / "sent_valid.csv"

if not VALID_PATH.exists():

    st.error("Validation dataset not found.")

else:

    valid_df = pd.read_csv(VALID_PATH)

    text_candidates = [
        "sentence", "text", "news", "headline"
    ]

    label_candidates = ["sentiment", "label"]

    text_col = next(
        (
            c for c in valid_df.columns
            if c.lower() in text_candidates
        ),
        None
    )

    label_col = next(
        (
            c for c in valid_df.columns
            if c.lower() in label_candidates
        ),
        None
    )

    if text_col is None or label_col is None:

        st.error(
            "Could not identify text and sentiment columns."
        )

    else:

        
        if selected_model == "FinBERT":

            prediction_path = (
                EVAL_DIR / "finbert_predictions.csv"
            )

        else:

            file_prefix = MODEL_FILES[selected_model]

            prediction_path = (
                EVAL_DIR /
                f"{file_prefix}_predictions.csv"
            )

        if prediction_path.exists():

            predictions_df = pd.read_csv(prediction_path)

            label_mapping = {
                0: "bearish",
                1: "bullish",
                2: "neutral"
            }

            original_labels = (
                pd.to_numeric(
                    valid_df[label_col],
                    errors="coerce"
                ).map(label_mapping)
            )

            predicted_actual = (
                predictions_df["Actual"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            if len(valid_df) != len(predictions_df):

                st.error(
                    "Dataset and prediction row counts "
                    "do not match."
                )

            elif original_labels.isna().any():

                st.error(
                    "Some validation labels could not "
                    "be mapped."
                )

            elif not original_labels.reset_index(
                drop=True
            ).equals(
                predicted_actual.reset_index(drop=True)
            ):

                st.error(
                    "Validation labels do not match "
                    "prediction order."
                )

            else:

                st.success(
                    "Validation labels and prediction "
                    "order verified."
                )

                predictions_df["News"] = (
                    valid_df[text_col].astype(str).values
                )

                errors_df = predictions_df[
                    predictions_df["Actual"].str.lower()
                    != predictions_df["Predicted"].str.lower()
                ].copy()

                correct_count = (
                    len(predictions_df) - len(errors_df)
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Predictions",
                    len(predictions_df)
                )

                col2.metric(
                    "Correct Predictions",
                    correct_count
                )

                col3.metric(
                    "Misclassified News",
                    len(errors_df)
                )

                if not errors_df.empty:

                    st.subheader(
                        "Misclassification Distribution"
                    )

                    st.bar_chart(
                        errors_df["Actual"].value_counts()
                    )

                    selected_sentiment = st.selectbox(
                        "Filter by actual sentiment",
                        [
                            "All",
                            "Bearish",
                            "Bullish",
                            "Neutral"
                        ],
                        key="error_sentiment_filter"
                    )

                    filtered_errors = errors_df.copy()

                    if selected_sentiment != "All":

                        filtered_errors = filtered_errors[
                            filtered_errors["Actual"].str.lower()
                            == selected_sentiment.lower()
                        ]

                    st.subheader(
                        "Misclassified News Headlines"
                    )

                    st.dataframe(
                        filtered_errors[
                            ["News", "Actual", "Predicted"]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_data = filtered_errors[
                        ["News", "Actual", "Predicted"]
                    ].to_csv(index=False)

                    st.download_button(
                        "Download Error Analysis CSV",
                        data=csv_data,
                        file_name=(
                            f"{selected_model.lower()}_error_analysis.csv"
                        ),
                        mime="text/csv"
                    )

                else:

                    st.success(
                        "No misclassified samples found."
                    )

        else:

            st.warning(
                f"Prediction file not found: {prediction_path.name}"
            )


# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Financial News Sentiment Prediction using "
    "Deep Learning and FinBERT"
)
