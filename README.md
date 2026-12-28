# Financial News Sentiment Prediction Using Deep Learning and FinBERT

## 1. Project Overview

This project uses Deep Learning and Natural Language Processing (NLP) to classify financial news text into three sentiment categories:

- **Bearish (0):** Negative financial sentiment.
- **Bullish (1):** Positive financial sentiment.
- **Neutral (2):** Neither clearly positive nor negative.

The project implements three recurrent neural network architectures — Simple RNN, LSTM and GRU — and compares their performance with a fine-tuned FinBERT transformer model.

A multi-page Streamlit application provides an interactive interface for financial news sentiment prediction and model performance exploration.

The project also includes a standalone Python prediction script that accepts raw financial news text through the terminal and returns the predicted sentiment with class probabilities.

## 2. Dataset

The project uses the Twitter Financial News Sentiment dataset.

### Original dataset

| Dataset | Records |
|---|---:|
| Training | 9,543 |
| Validation | 2,388 |
| Total | 11,931 |

Original training sentiment distribution:

| Sentiment | Label | Records |
|---|---:|---:|
| Bearish | 0 | 1,442 |
| Bullish | 1 | 1,923 |
| Neutral | 2 | 6,178 |

The dataset has an imbalanced class distribution, with Neutral as the majority class.

### After preprocessing

Six training records containing only URLs or Twitter mentions became empty after cleaning and were removed.

| Dataset | Original | After preprocessing |
|---|---:|---:|
| Training | 9,543 | 9,537 |
| Validation | 2,388 | 2,388 |

Final training sentiment distribution:

| Sentiment | Records |
|---|---:|
| Bearish | 1,442 |
| Bullish | 1,923 |
| Neutral | 6,172 |
| **Total** | **9,537** |

The validation dataset retained all 2,388 records.

## 3. Data Preprocessing

The following preprocessing steps were implemented for the recurrent neural network models:

1. Loaded the training and validation datasets.
2. Removed URLs.
3. Removed Twitter user mentions.
4. Removed extra spaces.
5. Converted text to lowercase.
6. Removed records that became empty after cleaning.
7. Tokenized the cleaned financial news text.
8. Built a vocabulary using training data only.
9. Converted tokens into numerical sequences.
10. Applied padding and truncation to a maximum sequence length of 20.
11. Converted sentiment labels into numerical format.

Financial terms and stock tickers were preserved during preprocessing.

### Sequence processing

| Parameter | Value |
|---|---:|
| Maximum sequence length | 20 |
| Vocabulary size | 16,458 |
| Training sequences | 9,537 |
| Validation sequences | 2,388 |
| Training sequences truncated | 407 (4.27%) |
| Validation sequences truncated | 111 (4.65%) |

FinBERT uses its own pretrained tokenizer and separate preprocessing pipeline.

## 4. Deep Learning Models

Three recurrent neural network architectures were implemented using PyTorch.

### Simple RNN

Processes sequential financial text using recurrent connections.

### LSTM

Uses memory cells and gates to capture longer-term dependencies in sequential data.

### GRU

Uses update and reset gates to process sequential information with a simplified gated architecture.

### FinBERT

FinBERT is a finance-domain pretrained BERT model. The `ProsusAI/finbert` model was fine-tuned for financial sentiment classification using the project's three sentiment categories.

The fine-tuned model was trained for one epoch.

### RNN model configuration

| Parameter | Value |
|---|---:|
| Embedding dimension | 64 |
| Hidden dimension | 128 |
| Number of classes | 3 |
| Maximum sequence length | 20 |
| Batch size | 64 |
| Epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |

## 5. Model Evaluation and Comparison

The models were evaluated using validation data.

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion matrix

### Overall model comparison

| Model | Accuracy | Macro F1-score |
|---|---:|---:|
| Simple RNN | 70.64% | 58.32% |
| LSTM | 77.14% | 67.94% |
| GRU | 78.22% | 69.12% |
| FinBERT | 87.27% | 82.96% |

### Key findings

- Simple RNN achieved an accuracy of 70.64%.
- LSTM improved accuracy to 77.14%.
- GRU achieved the highest accuracy among the three recurrent models at 78.22%.
- FinBERT achieved the highest overall validation accuracy of 87.27% and macro F1-score of 82.96%.

FinBERT improved macro F1-score by approximately 13.84 percentage points compared with GRU.

Macro F1-score is particularly useful for evaluating this dataset because its sentiment classes are imbalanced.

**Evaluation note:** These metrics represent the recorded validation evaluation results. They should not be confused with confidence scores from individual prediction examples.

## 6. Streamlit Application

A multi-page Streamlit application was developed to demonstrate the project.

### Main Dashboard

Provides:
- Dataset overview.
- Validation sentiment distribution.
- Available model descriptions.
- Model accuracy and macro F1 comparison.
- Project objectives and business applications.

### Sentiment Prediction

Allows users to:
- Select Simple RNN, LSTM, GRU or FinBERT.
- Enter financial news text.
- Generate sentiment predictions.
- View the predicted sentiment.
- View prediction confidence.
- Explore Bearish, Bullish and Neutral class probabilities.

### Model Comparison

Provides:
- Model performance comparison.
- Accuracy and macro F1 visualizations.
- Class-wise evaluation reports.
- Confusion matrices.
- Model comparison insights.

### Dataset and NLP Explorer

Provides:
- Training and validation dataset previews.
- Sentiment distribution.
- Financial news text exploration.
- Text preprocessing demonstration.
- Dataset information.
- Text length analysis.
- Missing-value analysis.

## 7. Standalone Financial News Prediction Script

The project includes `predict_sentiment.py`, a standalone Python script for predicting sentiment directly from financial news text.

Unlike the Streamlit application, this script runs through the terminal and does not require a browser interface.

### Features

- Accepts raw financial news paragraphs as input.
- Loads the fine-tuned FinBERT model.
- Predicts Bullish, Bearish or Neutral sentiment.
- Displays prediction confidence.
- Displays probabilities for all three sentiment classes.
- Supports multiple predictions in one session.
- Accepts `exit` to close the program.

### How to run the standalone script

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Run:

```powershell
python predict_sentiment.py
```

Enter a financial news paragraph when prompted.

To close the program, enter:

```text
exit
```

### Example prediction

**Input:**

```text
Company shares plunge after disappointing earnings, falling revenue and a major profit warning.
```

**Output:**

```text
Predicted Sentiment: Bearish
Prediction Confidence: 97.39%

Class Probabilities:
Bullish: 0.74%
Bearish: 97.39%
Neutral: 1.88%
```

The standalone script uses the original `ProsusAI/finbert` tokenizer and the locally saved fine-tuned model weights.

## 8. Prediction Interface Testing

The prediction interfaces were manually tested using three illustrative financial news inputs.

| Test input | Expected sentiment | FinBERT prediction | Confidence |
|---|---|---|---:|
| Company shares rise after strong quarterly results and increased revenue. | Bullish | Bullish | 97.65% |
| Company shares plunge after disappointing earnings, falling revenue and a major profit warning. | Bearish | Bearish | 97.39% |
| The company announced its quarterly board meeting scheduled for next Monday. | Neutral | Neutral | 98.15% |

### Manual testing observations

- LSTM correctly classified all three examples.
- GRU correctly classified all three examples.
- FinBERT correctly classified all three examples.
- Simple RNN correctly classified the positive and neutral examples but misclassified the negative example.
- The standalone FinBERT script and Streamlit FinBERT interface produced matching predictions and confidence scores for all three test examples.

These tests verify basic application functionality. They do not represent overall model accuracy or replace validation-set evaluation.

## 9. Project Structure

```text
Financial_News_Sentiment_Prediction/
│
├── artifacts/
│   ├── evaluation/
│   │   ├── finbert_actual_report.json
│   │   ├── finbert_predictions.csv
│   │   ├── model_comparison.csv
│   │   ├── rnn_classification_report.json
│   │   ├── lstm_classification_report.json
│   │   └── gru_classification_report.json
│   │
│   ├── preprocessed_data.npz
│   ├── vocabulary.json
│   ├── preprocessing_config.json
│   └── finbert_confusion_matrix.npy
│
├── data/
│   ├── sent_train.csv
│   └── sent_valid.csv
│
├── models/
│   ├── rnn_model.pth
│   ├── lstm_model.pth
│   ├── gru_model.pth
│   └── finbert_best_model/
│
├── pages/
│   ├── 1_Sentiment_Prediction.py
│   ├── 2_Model_Comparison.py
│   └── 3_Dataset_Explorer.py
│
├── 01_dataset_loading.py
├── 02_eda.py
├── 03_text_preprocessing.py
├── 04_rnn_model.py
├── 05_lstm_model.py
├── 06_gru_model.py
├── 07_model_comparison.py
├── finbert_preprocessing.py
├── finbert_training.py
├── generate_finbert_predictions.py
├── evaluate_finbert_metrics.py
├── evaluate_saved_models.py
├── predict_sentiment.py
├── app.py
└── README.md
```

## 10. Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- FinBERT
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit

## 11. How to Run the Streamlit Application

### Step 1: Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Start the Streamlit application

```bash
python -m streamlit run app.py
```

### Step 4: Open the application

Open the local URL displayed in the terminal.

## 12. Business Applications

- **Investor Sentiment Monitoring:** Understand market sentiment from financial news.
- **Portfolio Risk Monitoring:** Explore negative sentiment signals for risk analysis.
- **Research Content Triage:** Organize financial news according to sentiment.
- **News-Driven Trading Research:** Use sentiment classification as an additional research input.

The predictions are intended for sentiment analysis and research, not as standalone financial or trading recommendations.

## 13. Conclusion

This project demonstrates the application of recurrent neural networks and transformer-based models to financial news sentiment classification.

Simple RNN, LSTM and GRU were implemented as baseline deep learning models. Their performance was compared with a fine-tuned FinBERT model.

FinBERT achieved the strongest validation performance, with 87.27% accuracy and a macro F1-score of 82.96%.

The project also includes a multi-page Streamlit application and a standalone Python prediction script. These interfaces allow users to explore the dataset, compare model performance and generate sentiment predictions from financial news text.

Overall, the project demonstrates an end-to-end workflow covering data preprocessing, deep learning model development, transformer fine-tuning, evaluation, interactive visualization and automated sentiment prediction.