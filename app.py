import streamlit as st
import numpy as np
import joblib

model = joblib.load("model/predictiq_model.pkl")
scaler = joblib.load("model/scaler.pkl")

st.title("PredictIQ – Smart Business Outcome Predictor")

st.write("Enter customer details")

# --- Inputs (encoded values) ---
gender = st.selectbox("Gender (0=Female, 1=Male)", [0, 1])
senior = st.selectbox("Senior Citizen (0=No, 1=Yes)", [0, 1])
partner = st.selectbox("Partner (0=No, 1=Yes)", [0, 1])
dependents = st.selectbox("Dependents (0=No, 1=Yes)", [0, 1])

tenure = st.number_input("Tenure (months)", min_value=0)
phone = st.selectbox("Phone Service (0=No, 1=Yes)", [0, 1])
multiple = st.selectbox("Multiple Lines (0=No, 1=Yes)", [0, 1])
internet = st.selectbox("Internet Service (0=DSL, 1=Fiber, 2=No)", [0, 1, 2])

online_security = st.selectbox("Online Security", [0, 1])
online_backup = st.selectbox("Online Backup", [0, 1])
device_protection = st.selectbox("Device Protection", [0, 1])
tech_support = st.selectbox("Tech Support", [0, 1])
stream_tv = st.selectbox("Streaming TV", [0, 1])
stream_movies = st.selectbox("Streaming Movies", [0, 1])

contract = st.selectbox("Contract (0=Month,1=OneYear,2=TwoYear)", [0, 1, 2])
paperless = st.selectbox("Paperless Billing (0=No, 1=Yes)", [0, 1])
payment = st.selectbox("Payment Method (0–3)", [0, 1, 2, 3])

monthly = st.number_input("Monthly Charges")
total = st.number_input("Total Charges")

if st.button("Predict"):
    input_data = np.array([[gender, senior, partner, dependents, tenure,
                            phone, multiple, internet, online_security,
                            online_backup, device_protection, tech_support,
                            stream_tv, stream_movies, contract,
                            paperless, payment, monthly, total]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer is likely to STAY")
