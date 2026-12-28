
import streamlit as st
import pandas as pd
import re
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Dataset & NLP Explorer",
    page_icon="📂",
    layout="wide"
)

st.title("📂 Dataset & NLP Explorer")

st.write(
    "Explore the financial news dataset, sentiment distribution "
    "and text preprocessing."
)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "sent_train.csv"
VALID_PATH = BASE_DIR / "data" / "sent_valid.csv"

@st.cache_data
def load_data(path):

    return pd.read_csv(path)


try:

    train_df = load_data(TRAIN_PATH)
    valid_df = load_data(VALID_PATH)

except FileNotFoundError:

    st.error(
        "Dataset files not found. Please check the data folder."
    )

    st.stop()


# --------------------------------------------------
# 3. IDENTIFY DATASET COLUMNS
# --------------------------------------------------

text_candidates = [
    "sentence", "text", "news", "headline"
]

label_candidates = [
    "sentiment", "label"
]

text_col = next(
    (
        col for col in train_df.columns
        if col.lower() in text_candidates
    ),
    None
)

label_col = next(
    (
        col for col in train_df.columns
        if col.lower() in label_candidates
    ),
    None
)

valid_text_col = next(
    (
        col for col in valid_df.columns
        if col.lower() in text_candidates
    ),
    None
)

valid_label_col = next(
    (
        col for col in valid_df.columns
        if col.lower() in label_candidates
    ),
    None
)

if text_col is None or label_col is None:

    st.error(
        "Could not identify the training text or sentiment column."
    )

    st.stop()

if valid_text_col is None or valid_label_col is None:

    st.error(
        "Could not identify the validation text or sentiment column."
    )

    st.stop()


# --------------------------------------------------
# 4. SENTIMENT LABEL MAPPING
# --------------------------------------------------

label_mapping = {
    0: "Bearish",
    1: "Bullish",
    2: "Neutral"
}

train_df["Sentiment_Name"] = (
    pd.to_numeric(train_df[label_col], errors="coerce")
    .map(label_mapping)
)

valid_df["Sentiment_Name"] = (
    pd.to_numeric(valid_df[valid_label_col], errors="coerce")
    .map(label_mapping)
)


# --------------------------------------------------
# 5. DATASET OVERVIEW
# --------------------------------------------------

st.header("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Training Samples",
        f"{len(train_df):,}"
    )

with col2:

    st.metric(
        "Validation Samples",
        f"{len(valid_df):,}"
    )

with col3:

    st.metric(
        "Total Samples",
        f"{len(train_df) + len(valid_df):,}"
    )

st.subheader("Training Dataset Preview")

st.dataframe(
    train_df.head(10),
    use_container_width=True
)

st.subheader("Validation Dataset Preview")

st.dataframe(
    valid_df.head(10),
    use_container_width=True
)


# --------------------------------------------------
# 6. SENTIMENT DISTRIBUTION
# --------------------------------------------------

st.header("2. Sentiment Distribution")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Training Sentiment")

    train_counts = (
        train_df["Sentiment_Name"]
        .value_counts()
        .reindex(
            ["Bearish", "Bullish", "Neutral"],
            fill_value=0
        )
    )

    st.bar_chart(
        train_counts,
        horizontal=True
    )

with col2:

    st.subheader("Validation Sentiment")

    valid_counts = (
        valid_df["Sentiment_Name"]
        .value_counts()
        .reindex(
            ["Bearish", "Bullish", "Neutral"],
            fill_value=0
        )
    )

    st.bar_chart(
        valid_counts,
        horizontal=True
    )


# --------------------------------------------------
# 7. FINANCIAL NEWS TEXT EXPLORER
# --------------------------------------------------

st.header("3. Financial News Text Explorer")

selected_index = st.selectbox(
    "Select a training sample",
    range(len(train_df))
)

selected_row = train_df.iloc[selected_index]

st.write("**Original News Text**")

st.info(str(selected_row[text_col]))

st.write(
    "**Sentiment:**",
    selected_row["Sentiment_Name"]
)


# --------------------------------------------------
# 8. NLP TEXT PREPROCESSING DEMO
# --------------------------------------------------

st.header("4. NLP Text Preprocessing")

user_text = st.text_area(
    "Enter financial news text",
    placeholder=(
        "Example: Company shares rise after strong quarterly results..."
    )
)

if st.button("Clean Text"):

    if user_text.strip():

        cleaned_text = re.sub(
            r"https?://\S+|www\.\S+",
            "",
            user_text
        )

        cleaned_text = re.sub(
            r"(?<![A-Za-z0-9_])@[A-Za-z0-9_]+",
            "",
            cleaned_text
        )

        cleaned_text = re.sub(
            r"\s+",
            " ",
            cleaned_text
        ).strip()

        cleaned_text = cleaned_text.lower()

        st.subheader("Cleaned Text")

        st.success(cleaned_text)

        st.write(
            "**Original character count:**",
            len(user_text)
        )

        st.write(
            "**Cleaned character count:**",
            len(cleaned_text)
        )

        st.write(
            "**Token count:**",
            len(
                re.findall(
                    r":\)|:\(|\$?[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?",
                    cleaned_text
                )
            )
        )

    else:

        st.warning(
            "Please enter some text first."
        )


# --------------------------------------------------
# 9. DATASET INFORMATION
# --------------------------------------------------

st.header("5. Dataset Information")

col1, col2 = st.columns(2)

with col1:

    st.write(
        "**Training Dataset Shape:**",
        train_df.shape
    )

    st.write(
        "**Training Duplicate Rows:**",
        int(train_df.duplicated().sum())
    )

    st.write(
        "**Training Unique Sentiments:**",
        train_df["Sentiment_Name"].nunique()
    )

with col2:

    st.write(
        "**Validation Dataset Shape:**",
        valid_df.shape
    )

    st.write(
        "**Validation Duplicate Rows:**",
        int(valid_df.duplicated().sum())
    )

    st.write(
        "**Validation Unique Sentiments:**",
        valid_df["Sentiment_Name"].nunique()
    )


# --------------------------------------------------
# 10. TEXT LENGTH ANALYSIS
# --------------------------------------------------

st.header("6. Text Length Analysis")

train_df["Text_Length"] = (
    train_df[text_col].astype(str).str.len()
)

valid_df["Text_Length"] = (
    valid_df[valid_text_col].astype(str).str.len()
)

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Average Training Text Length",
        f"{train_df['Text_Length'].mean():.2f} characters"
    )

with col2:

    st.metric(
        "Average Validation Text Length",
        f"{valid_df['Text_Length'].mean():.2f} characters"
    )


# --------------------------------------------------
# 11. MISSING VALUE ANALYSIS
# --------------------------------------------------

st.header("7. Missing Value Analysis")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Training Missing Values")

    st.dataframe(
        train_df.drop(
            columns=["Sentiment_Name", "Text_Length"],
            errors="ignore"
        ).isnull().sum().rename("Missing Values"),
        use_container_width=True
    )

with col2:

    st.subheader("Validation Missing Values")

    st.dataframe(
        valid_df.drop(
            columns=["Sentiment_Name", "Text_Length"],
            errors="ignore"
        ).isnull().sum().rename("Missing Values"),
        use_container_width=True
    )


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Financial News Sentiment Prediction | "
    "Dataset Exploration and NLP Preprocessing"
)
