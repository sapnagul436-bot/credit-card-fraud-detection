import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="??",
    layout="wide"
)

st.title("?? Credit Card Fraud Detection")
st.write(
    "An ML-powered system that identifies potentially fraudulent "
    "credit card transactions."
)

MODEL_PATH = "models/best_model.joblib"
SCALER_PATH = "models/scaler.joblib"
DEMO_PATH = "app/demo_transactions.csv"

if not all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, DEMO_PATH]):
    st.error("Required model, scaler, or demo dataset is missing.")
    st.stop()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
demo_data = pd.read_csv(DEMO_PATH)

feature_names = list(demo_data.columns)

st.sidebar.header("Transaction Input")
input_method = st.sidebar.radio(
    "Choose input method",
    ["Demo Transactions", "Upload CSV"]
)

if input_method == "Demo Transactions":
    sample_number = st.sidebar.selectbox(
        "Select demo transaction",
        range(len(demo_data)),
        format_func=lambda x: f"Transaction {x + 1}"
    )
    transaction = demo_data.iloc[[sample_number]].copy()
    st.info("Using a prepared demo transaction.")

else:
    uploaded_file = st.file_uploader(
        "Upload a CSV containing transaction features",
        type=["csv"]
    )

    if uploaded_file is None:
        st.info("Upload a CSV file to make predictions.")
        st.stop()

    transaction = pd.read_csv(uploaded_file)

    if list(transaction.columns) != feature_names:
        st.error(
            "CSV columns must match the 30 training feature columns "
            "in the correct order."
        )
        st.stop()

    transaction = transaction.copy()

    try:
        transaction.loc[:, ["Time", "Amount"]] = scaler.transform(
            transaction[["Time", "Amount"]]
        )
    except Exception as error:
        st.error(f"Could not preprocess uploaded data: {error}")
        st.stop()

st.subheader("Transaction Details")
st.dataframe(transaction, use_container_width=True)

if st.button("Detect Fraud", type="primary"):
    predictions = model.predict(transaction)
    probabilities = model.predict_proba(transaction)[:, 1]

    st.subheader("Prediction Results")

    for i, (prediction, probability) in enumerate(
        zip(predictions, probabilities)
    ):
        st.markdown(f"### Transaction {i + 1}")

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1:
                st.error("?? Potential Fraud Detected")
            else:
                st.success("? Legitimate Transaction")

        with col2:
            st.metric("Fraud Probability", f"{probability * 100:.2f}%")

        st.progress(float(probability))

st.divider()
st.caption(
    "Educational ML demonstration. Predictions are not a guarantee "
    "of fraud or legitimacy. Uploaded data must contain PCA features "
    "V1–V28 and the original Time and Amount columns."
)
