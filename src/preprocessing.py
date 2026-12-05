from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

# Resolve paths from the project root, so the app works from any working directory.
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
SCALER_PATH = ROOT / "models" / "scaler.joblib"
DEMO_PATH = ROOT / "app" / "demo_transactions.csv"

SCALED_COLUMNS = ["Time", "Amount"]


@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)


@st.cache_data
def load_demo():
    # Demo rows are expected to be preprocessed already (Time and Amount scaled).
    return pd.read_csv(DEMO_PATH).drop(columns="Class", errors="ignore")


def prepare_upload(raw, features, scaler):
    """Validate an uploaded CSV and return it ready for the model."""
    if raw.empty:
        raise ValueError("The file has no transactions.")

    missing = [c for c in features if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    # Selecting by name fixes column order and ignores extras such as Class.
    data = raw[features].apply(pd.to_numeric, errors="coerce").astype(float)

    bad_rows = ~np.isfinite(data).all(axis=1)
    if bad_rows.any():
        rows = ", ".join(str(i + 1) for i in np.flatnonzero(bad_rows)[:10])
        raise ValueError(
            f"{bad_rows.sum()} row(s) contain blank, non-numeric or infinite values "
            f"(first affected data rows: {rows})."
        )

    data[SCALED_COLUMNS] = scaler.transform(data[SCALED_COLUMNS])
    return data


def predict(model, data, threshold):
    fraud_index = list(model.classes_).index(1)
    probability = model.predict_proba(data)[:, fraud_index]
    return probability, probability >= threshold


st.title("💳 Credit Card Fraud Detection")
st.write("An ML-powered system that identifies potentially fraudulent credit card transactions.")

missing_files = [p for p in (MODEL_PATH, SCALER_PATH, DEMO_PATH) if not p.exists()]
if missing_files:
    st.error("Required files are missing:\n\n" + "\n".join(f"- `{p}`" for p in missing_files))
    st.stop()

try:
    model, scaler = load_artifacts()
    demo_data = load_demo()
except Exception as error:
    st.error(f"Could not load the model or data: {error}")
    st.stop()

# Prefer the column order the model was trained with.
features = list(getattr(model, "feature_names_in_", demo_data.columns))

st.sidebar.header("Transaction Input")
input_method = st.sidebar.radio("Choose input method", ["Demo Transactions", "Upload CSV"])
threshold = st.sidebar.slider(
    "Fraud decision threshold",
    min_value=0.01,
    max_value=0.99,
    value=0.50,
    step=0.01,
    help="Lower values catch more fraud but raise more false alarms.",
)

if input_method == "Demo Transactions":
    index = st.sidebar.selectbox(
        "Select demo transaction",
        range(len(demo_data)),
        format_func=lambda i: f"Transaction {i + 1}",
    )
    try:
        model_input = demo_data.iloc[[index]][features]
    except KeyError as error:
        st.error(f"Demo data does not match the model's features: {error}")
        st.stop()
    display_data = model_input.copy()
    row_numbers = [index + 1]
    st.info("Using a prepared demo transaction. Its Time and Amount values are already scaled.")
else:
    st.sidebar.download_button(
        "Download CSV template",
        pd.DataFrame(columns=features).to_csv(index=False),
        file_name="transaction_template.csv",
        mime="text/csv",
    )
    uploaded_file = st.file_uploader("Upload a CSV containing transaction features", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV with V1–V28 and the original (unscaled) Time and Amount columns.")
        st.stop()
    try:
        raw = pd.read_csv(uploaded_file)
        model_input = prepare_upload(raw, features, scaler)
    except Exception as error:
        st.error(f"Could not process the file: {error}")
        st.stop()
    display_data = raw[features].copy()  # show the values the user actually uploaded
    row_numbers = list(range(1, len(raw) + 1))

st.subheader("Transaction Details")
st.dataframe(display_data, hide_index=True)

try:
    probability, is_fraud = predict(model, model_input, threshold)
except Exception as error:
    st.error(f"Prediction failed: {error}")
    st.stop()

st.subheader("Prediction Results")

if len(model_input) == 1:
    col1, col2 = st.columns(2)
    with col1:
        if is_fraud[0]:
            st.error("⚠️ Potential fraud detected")
        else:
            st.success("✅ No fraud detected")
    with col2:
        st.metric("Fraud probability", f"{probability[0]:.2%}")
    st.progress(float(probability[0]))
else:
    col1, col2, col3 = st.columns(3)
    col1.metric("Transactions", f"{len(model_input):,}")
    col2.metric("Flagged as fraud", f"{int(is_fraud.sum()):,}")
    col3.metric("Flag rate", f"{is_fraud.mean():.2%}")

results = pd.DataFrame(
    {
        "Transaction": row_numbers,
        "Fraud probability (%)": (probability * 100).round(2),
        "Result": np.where(is_fraud, "Potential fraud", "Not flagged"),
    }
).sort_values("Fraud probability (%)", ascending=False)

if len(results) > 1:
    flagged_only = st.checkbox("Show flagged transactions only")
    shown = results[results["Result"] == "Potential fraud"] if flagged_only else results
    st.dataframe(shown, hide_index=True)

st.download_button(
    "Download results",
    results.to_csv(index=False),
    file_name="fraud_predictions.csv",
    mime="text/csv",
)

st.divider()
st.caption(
    "Educational ML demonstration. Predictions are not a guarantee of fraud or legitimacy. "
    "Uploaded data must contain PCA features V1–V28 and the original Time and Amount columns."
)