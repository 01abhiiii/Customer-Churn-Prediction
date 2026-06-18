import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Customer Churn Predictor")

st.title("📊 Customer Churn Prediction System")

st.write("Enter customer details and predict whether the customer is likely to churn.")

# Customer Inputs

gender = st.selectbox("Gender", ["Female", "Male"])
senior = st.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.selectbox("Partner", ["No", "Yes"])
dependents = st.selectbox("Dependents", ["No", "Yes"])

tenure = st.slider("Tenure (Months)", 0, 72, 12)

phone = st.selectbox("Phone Service", ["No", "Yes"])
multiple = st.selectbox("Multiple Lines", ["No", "Yes"])

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

security = st.selectbox("Online Security", ["No", "Yes"])
backup = st.selectbox("Online Backup", ["No", "Yes"])
protection = st.selectbox("Device Protection", ["No", "Yes"])
support = st.selectbox("Tech Support", ["No", "Yes"])

tv = st.selectbox("Streaming TV", ["No", "Yes"])
movies = st.selectbox("Streaming Movies", ["No", "Yes"])

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.selectbox("Paperless Billing", ["No", "Yes"])

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.0
)

total = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=1000.0
)

# Encoding

gender = 1 if gender == "Male" else 0
senior = 1 if senior == "Yes" else 0
partner = 1 if partner == "Yes" else 0
dependents = 1 if dependents == "Yes" else 0

phone = 1 if phone == "Yes" else 0
multiple = 1 if multiple == "Yes" else 0

internet_map = {
    "DSL": 0,
    "Fiber optic": 1,
    "No": 2
}
internet = internet_map[internet]

security = 1 if security == "Yes" else 0
backup = 1 if backup == "Yes" else 0
protection = 1 if protection == "Yes" else 0
support = 1 if support == "Yes" else 0

tv = 1 if tv == "Yes" else 0
movies = 1 if movies == "Yes" else 0

contract_map = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}
contract = contract_map[contract]

paperless = 1 if paperless == "Yes" else 0

payment_map = {
    "Electronic check": 0,
    "Mailed check": 1,
    "Bank transfer (automatic)": 2,
    "Credit card (automatic)": 3
}
payment = payment_map[payment]

# Prediction Button

if st.button("Predict Churn"):

    customer_data = np.array([[
        gender,
        senior,
        partner,
        dependents,
        tenure,
        phone,
        multiple,
        internet,
        security,
        backup,
        protection,
        support,
        tv,
        movies,
        contract,
        paperless,
        payment,
        monthly,
        total
    ]])

    customer_data_scaled = scaler.transform(customer_data)

    prediction = model.predict(customer_data_scaled)

    if prediction[0] == 1:
        st.error("⚠ Customer is likely to churn.")
    else:
        st.success("✅ Customer is likely to stay.")
