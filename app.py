
import streamlit as st
import pandas as pd

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Financial Sentiment Analytics",
    page_icon="📈",
    layout="wide"
)

# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.title("📈 Financial News Sentiment Analytics")

st.write(
    "A Deep Learning and Transformer-based application for "
    "classifying financial news into Bearish, Bullish and Neutral sentiments."
)

st.divider()

# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Training Samples", "9,537")

with col2:
    st.metric("Validation Samples", "2,388")

with col3:
    st.metric("Sentiment Classes", "3")

st.caption(
    "Training samples after removing six records containing "
    "only URLs or Twitter mentions."
)

st.divider()

# --------------------------------------------------
# SENTIMENT DISTRIBUTION
# --------------------------------------------------

st.subheader("Validation Dataset Sentiment Distribution")

sentiment_data = pd.DataFrame({
    "Sentiment": ["Bearish", "Bullish", "Neutral"],
    "Count": [347, 475, 1566]
})

st.bar_chart(
    sentiment_data.set_index("Sentiment"),
    horizontal=True
)

st.divider()

# --------------------------------------------------
# AVAILABLE DEEP LEARNING MODELS
# --------------------------------------------------

st.subheader("Deep Learning Models")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("### Simple RNN")
    st.write("Processes sequential financial text data.")

with col2:
    st.markdown("### LSTM")
    st.write("Uses memory gates to capture long-term dependencies.")

with col3:
    st.markdown("### GRU")
    st.write("Uses a simplified gated recurrent architecture.")

with col4:
    st.markdown("### FinBERT")
    st.write(
        "A finance-domain pretrained transformer fine-tuned "
        "for sentiment classification."
    )

st.divider()

# --------------------------------------------------
# MODEL PERFORMANCE OVERVIEW
# --------------------------------------------------

st.subheader("Model Performance Overview")

performance_data = pd.DataFrame({
    "Model": ["Simple RNN", "LSTM", "GRU", "FinBERT"],
    "Accuracy": [70.64, 77.14, 78.22, 87.27],
    "Macro F1-Score": [58.32, 67.94, 69.12, 82.96]
})

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Model Accuracy (%)**")
    st.bar_chart(
        performance_data.set_index("Model")["Accuracy"]
    )

with col2:
    st.markdown("**Macro F1-Score (%)**")
    st.bar_chart(
        performance_data.set_index("Model")["Macro F1-Score"]
    )

st.dataframe(
    performance_data,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "FinBERT was fine-tuned for one epoch. "
    "All metrics represent validation performance."
)

st.divider()

# --------------------------------------------------
# PROJECT OBJECTIVES
# --------------------------------------------------

st.subheader("Project Objectives")

st.markdown("""
- Classify financial news into Bearish, Bullish and Neutral.
- Apply text preprocessing and tokenization.
- Build Simple RNN, LSTM and GRU models.
- Fine-tune FinBERT for financial sentiment classification.
- Compare models using accuracy, precision, recall and macro F1-score.
- Provide an interactive sentiment prediction interface.
""")

st.divider()

# --------------------------------------------------
# BUSINESS APPLICATIONS
# --------------------------------------------------

st.subheader("Business Applications")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Investor Sentiment Monitoring**")
    st.write("Understand market sentiment from financial news.")

    st.markdown("**Portfolio Risk Monitoring**")
    st.write("Explore negative sentiment signals for risk analysis.")

with col2:
    st.markdown("**Research Content Triage**")
    st.write("Organize financial news by sentiment.")

    st.markdown("**News-Driven Trading Research**")
    st.write(
        "Use sentiment classification as a research input, "
        "not a standalone trading recommendation."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Financial News Sentiment Prediction using Deep Learning"
)
