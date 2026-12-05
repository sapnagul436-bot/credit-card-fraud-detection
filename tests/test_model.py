import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def test_model_predictions():
    model = joblib.load(BASE_DIR / "models" / "best_model.joblib")
    data = pd.read_csv(BASE_DIR / "app" / "demo_transactions.csv")

    sample = data.head(5)
    predictions = model.predict(sample)

    assert len(predictions) == 5
    assert set(predictions).issubset({0, 1})


def test_model_probabilities():
    model = joblib.load(BASE_DIR / "models" / "best_model.joblib")
    data = pd.read_csv(BASE_DIR / "app" / "demo_transactions.csv")

    sample = data.head(5)
    probabilities = model.predict_proba(sample)[:, 1]

    assert len(probabilities) == 5
    assert all(0 <= probability <= 1 for probability in probabilities)