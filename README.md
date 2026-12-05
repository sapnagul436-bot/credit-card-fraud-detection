
# Credit Card Fraud Detection

A machine learning project that identifies potentially fraudulent credit card transactions using Logistic Regression and Random Forest.

## Project Overview

This project uses a highly imbalanced credit card transaction dataset. It applies exploratory data analysis, preprocessing, SMOTE oversampling, model training, and evaluation.

## Dataset

- Source: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Original records: 284,807
- Features: 30
- Target: Class (0 = Legitimate, 1 = Fraud)
- Duplicate records removed: 1,081

The original dataset is not included in this repository because of its large file size. Download `creditcard.csv` and place it in `data/raw/`.

## Models

Two classification models were trained and evaluated:

- Logistic Regression
- Random Forest

Random Forest was selected based on its stronger overall F1-score and PR-AUC.

## Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 97.37% | 99.91% |
| Precision | 5.30% | 71.57% |
| Recall | 87.37% | 76.84% |
| F1-score | 10.00% | 74.11% |
| ROC-AUC | 96.19% | 97.89% |
| PR-AUC | 67.69% | 79.54% |

Random Forest detected 73 of the 95 fraudulent transactions in the test set.

## Project Structure

```text
Task_04_Credit_Card_Fraud_Detection/
│
├── app/
│   ├── streamlit_app.py
│   └── demo_transactions.csv
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_model.joblib
│   ├── random_forest.joblib
│   ├── logistic_regression.joblib
│   └── scaler.joblib
│
├── reports/
│   ├── class_distribution.png
│   ├── amount_distribution.png
│   ├── fraud_vs_legitimate.png
│   ├── logistic_regression_confusion_matrix.png
│   ├── random_forest_confusion_matrix.png
│   └── model_results.json
│
├── src/
│   ├── eda.py
│   ├── visualize.py
│   ├── preprocessing.py
│   ├── train.py
│   └── create_demo.py
│
├── tests/
├── docs/
├── .gitignore
└── README.md
 | Set-Content README.md -Encoding utf8