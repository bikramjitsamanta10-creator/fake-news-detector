# Fake News Detector

An end-to-end machine learning text classification project that identifies whether news headlines and articles are **Fake (`0`)** or **Real (`1`)** using TF-IDF vectorization and Logistic Regression, complete with model explainability via top predictive trigger words.

## Dataset Overview

- **Total Articles:** 44,898 (0 missing title/text rows after cleaning)
- **Class Distribution:**
  - **Fake News (`0`):** 23,481 articles (52.3%)
  - **Real News (`1`):** 21,417 articles (47.7%)
- **Input Features:** Combined `title` and `text` fields into a single `content` feature.

## Methodology

1. **Text Cleaning & Leak Reduction:**
   - Combined `title` and `text` for full-context classification.
   - Stripped standard wire-service dateline prefixes (`CITY (Reuters) - `) using regex so the model learns broader linguistic patterns rather than relying solely on source headers.
   - Shuffled the dataset (`random_state=42`) before splitting.
2. **Train / Test Split:**
   - Stratified **80% / 20%** split (`35,918` training samples, `8,980` unseen test samples).
3. **Feature Extraction (`TfidfVectorizer`):**
   - Fitted strictly on `X_train` to prevent data leakage.
   - Configured with `stop_words="english"`, `max_features=15000`, and `ngram_range=(1, 2)` (capturing both unigrams and bigrams).
4. **Model Training (`LogisticRegression`):**
   - Trained with `max_iter=1000` to output both binary predictions and class probabilities.
5. **Model Export:**
   - Saved trained artifacts (`fake_news_model.pkl` and `tfidf_vectorizer.pkl`) using `joblib` for inference and UI deployment.

## Evaluation Results

Evaluated on **8,980 unseen test articles**:

| Metric | Fake (`0`) | Real (`1`) | Overall |
| :--- | :---: | :---: | :---: |
| **Precision** | 0.99 | 0.99 | 0.99 |
| **Recall** | 0.99 | 0.99 | 0.99 |
| **F1-Score** | 0.99 | 0.99 | 0.99 |
| **Test Accuracy** | — | — | **99.01%** |

### Confusion Matrix

| | Predicted Fake (`0`) | Predicted Real (`1`) |
| :--- | :---: | :---: |
| **Actual Fake (`0`)** | **4,637** (True Negative) | 59 (False Positive) |
| **Actual Real (`1`)** | 30 (False Negative) | **4,254** (True Positive) |

## Model Explainability (Top Trigger Words)

Inspecting Logistic Regression feature weights (`coef_`) reveals which words and bigrams push predictions toward each class:

- **Top Fake (`0`) Indicators:** `video` (-9.242), `just` (-6.709), `hillary` (-5.716), `president trump` (-5.528), `gop` (-5.408), `featured image` (-4.926), `watch` (-4.552)
- **Top Real (`1`) Indicators:** `reuters` (+22.174), `said` (+16.215), `washington reuters` (+9.239), `president donald` (+5.336), `washington` (+4.896), `wednesday` (+4.886)

## Limitations & Future Improvements

- **Wire-Service & Domain Bias:** Even after stripping leading `CITY (Reuters) - ` prefixes, residual Reuters references and stylistic differences between the underlying news sources remain strong signals. Real-world generalization on unseen news outlets or very short social media claims may be lower than the 99.01% benchmark.
- **Next Steps:** Add deeper source-agnostic text normalization, compare against linear SVM / transformer baselines, and deploy an interactive web demo (`app.py`).

## Repository Structure

```text
├── fake_news_detector.ipynb   # Data loading, cleaning, TF-IDF + Logistic Regression training & evaluation
├── README.md                  # Project documentation, metrics, and explainability findings
└── app.py                     # Interactive prediction & word-explanation UI (upcoming)
