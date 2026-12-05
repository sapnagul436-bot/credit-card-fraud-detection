import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    ConfusionMatrixDisplay
)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("Loading processed datasets...")

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

results = {}
best_f1 = -1
best_model_name = None

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities))
    }

    results[name] = metrics

    print(f"\n{name} Results:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    safe_name = name.lower().replace(" ", "_")
    joblib.dump(model, f"models/{safe_name}.joblib")

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["Legitimate", "Fraud"],
        cmap="Blues"
    )
    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"reports/{safe_name}_confusion_matrix.png")
    plt.close()

    if metrics["f1_score"] > best_f1:
        best_f1 = metrics["f1_score"]
        best_model_name = name

joblib.dump(models[best_model_name], "models/best_model.joblib")

with open("reports/model_results.json", "w") as file:
    json.dump(results, file, indent=4)

print("\n========== MODEL COMPARISON ==========")
print(pd.DataFrame(results).T)

print("\nBest model:", best_model_name)
print("Best F1-score:", round(best_f1, 4))
print("\nModel training and evaluation completed!")
