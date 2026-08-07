"""
app.py
Streamlit app for the Loan Eligibility Prediction model.

Run locally with:
    streamlit run app.py
"""

import streamlit as st

from src.model import load_model
from src.preprocess import build_input_row
from src.utils import get_logger

logger = get_logger(__name__)

MODEL_PATH = "models/loan_model.pkl"

st.set_page_config(page_title="Loan Eligibility Predictor", page_icon="💰")
st.title("💰 Loan Eligibility Predictor")
st.write(
    "Fill in the applicant's details below to predict whether their loan "
    "application would be approved."
)


@st.cache_resource
def get_model():
    try:
        return load_model(MODEL_PATH)
    except FileNotFoundError:
        return None


payload = get_model()

if payload is None:
    st.error(
        "No trained model found. Please run `python train.py` first "
        "to train and save the model before launching the app."
    )
    st.stop()

model = payload["model"]
scaler = payload["scaler"]
feature_columns = payload["feature_columns"]

st.subheader("Applicant Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["No", "Yes"])
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

with col2:
    applicant_income = st.number_input("Applicant income ($/month)", min_value=0, value=5000)
    coapplicant_income = st.number_input("Co-applicant income ($/month)", min_value=0, value=0)
    loan_amount = st.number_input("Loan amount (in thousands)", min_value=0, value=150)
    loan_amount_term = st.selectbox(
        "Loan term (days)", [360, 180, 480, 300, 240, 120, 84, 60, 36, 12], index=0
    )
    credit_history = st.selectbox("Has credit history?", ["Yes", "No"])

if st.button("Predict Eligibility", type="primary"):
    try:
        raw_input = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_amount_term,
            "Credit_History": 1.0 if credit_history == "Yes" else 0.0,
            "Property_Area": property_area,
        }

        scaled_row = build_input_row(raw_input, feature_columns, scaler)
        prediction = model.predict(scaled_row)[0]
        proba = model.predict_proba(scaled_row)[0][1]

        if prediction == 1:
            st.success(f"### ✅ Loan Approved (confidence: {proba:.1%})")
        else:
            st.error(f"### ❌ Loan Denied (confidence: {1 - proba:.1%})")

        logger.info(f"Prediction served: {'Approved' if prediction == 1 else 'Denied'} ({proba:.1%})")

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        st.error(f"Something went wrong while predicting: {e}")

st.divider()
st.caption("CST2216 Individual Term Project — Loan Eligibility Prediction")
