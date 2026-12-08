# Amazon Product Review Sentiment Analysis

A Machine Learning project that classifies Amazon product reviews into **Positive** or **Negative** sentiment using Natural Language Processing (NLP) and Scikit-learn.

## Project Objective
Build an end-to-end binary text classification pipeline to preprocess customer reviews, convert text into numerical features, train a supervised classification model, evaluate performance using Accuracy and F1-Score, and predict sentiment on unseen reviews.

## Tech Stack
- **Language:** Python
- **Environment:** Google Colab
- **Libraries:** Pandas, NumPy, Scikit-learn, KaggleHub, Regex (`re`)

## Dataset
- **Source:** [Amazon Fine Food Reviews (Kaggle)](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
- **Sample Used:** First 30,000 rows loaded directly via `kagglehub`
- **Labeling Strategy:**
  - `4` and `5` star ratings → **Positive (`1`)**
  - `1` and `2` star ratings → **Negative (`0`)**
  - `3` star ratings (neutral) → Removed
- **Final Filtered Dataset:** 27,507 reviews (`23,068` Positive, `4,439` Negative)

## Workflow
1. **Data Cleaning & Preprocessing:** Converted text to lowercase and removed HTML tags, URLs, punctuation, numbers, and extra whitespace.
2. **Train-Test Split:** Stratified 80% training / 20% testing split (`5,502` test reviews).
3. **Feature Engineering:** Extracted numerical features using `TfidfVectorizer` (`max_features=10000`, `ngram_range=(1, 2)` to capture negation phrases like *"not good"*).
4. **Model Training:** Trained a `LogisticRegression` classifier with `class_weight='balanced'` to handle class imbalance.
5. **Evaluation & Inference:** Evaluated with Accuracy, F1-Score, Classification Report, and Confusion Matrix, followed by testing on custom unseen reviews.

## Model Evaluation Results

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **90.97%** |
| **F1-Score (Positive)** | **0.9445** |
| **Macro Avg F1-Score** | **0.85** |
| **Weighted Avg F1-Score** | **0.91** |

### Classification Breakdown (Test Set: 5,502 Reviews)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Negative** | 0.67 | 0.87 | 0.76 | 888 |
| **Positive** | 0.97 | 0.92 | 0.94 | 4,614 |

## Sample Predictions

| Review | Predicted Sentiment |
| :--- | :--- |
| *"This product is amazing! Totally worth the money and fast delivery."* | Positive (72.70% confidence) |
| *"Worst quality ever. Broke within two days, complete waste of money."* | Negative (97.02% confidence) |
| *"Not good at all, packaging was damaged and it does not work properly."* | Negative (95.86% confidence) |
| *"Good quality and works exactly as described in the listing."* | Positive (93.51% confidence) |

## How to Run
1. Open the `Amazon_Review_Sentiment_Analysis.ipynb` notebook in **Google Colab**.
2. Run the code cell — the dataset downloads automatically via `kagglehub` with no manual file upload required.
