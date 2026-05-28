import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.title("Customer Churn prediction")
st.write("Enter customer details to predict if they will churn")

model=joblib.load('churn_model.pkl')
scaler=joblib.load('scaler_model.pkl')

# tenure = st.slider("Tenure (months)", 0, 72, 12)
# monthly_charges = st.number_input("Monthly Charges", 18.0, 120.0)
# total_charges = st.number_input("Total Charges", 0.0, 9000.0)

# Basic info
gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])

# Numbers
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", 18.0, 120.0)
total_charges = st.number_input("Total Charges", 0.0, 9000.0)

# Services
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

if st.button("Predict"):
    input_data = {
        'gender': 1 if gender == "Male" else 0,
        'SeniorCitizen': 1 if senior == "Yes" else 0,
        'Partner': 1 if partner == "Yes" else 0,
        'Dependents': 1 if dependents == "Yes" else 0,
        'tenure': tenure,
        'PhoneService': 1,
        'PaperlessBilling': 1,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'MultipleLines_No': 1, 'MultipleLines_No phone service': 0, 'MultipleLines_Yes': 0,
        'InternetService_DSL': 1 if internet == "DSL" else 0,
        'InternetService_Fiber optic': 1 if internet == "Fiber optic" else 0,
        'InternetService_No': 1 if internet == "No" else 0,
        'OnlineSecurity_No': 1, 'OnlineSecurity_No internet service': 0, 'OnlineSecurity_Yes': 0,
        'OnlineBackup_No': 1, 'OnlineBackup_No internet service': 0, 'OnlineBackup_Yes': 0,
        'DeviceProtection_No': 1, 'DeviceProtection_No internet service': 0, 'DeviceProtection_Yes': 0,
        'TechSupport_No': 1, 'TechSupport_No internet service': 0, 'TechSupport_Yes': 0,
        'StreamingTV_No': 1, 'StreamingTV_No internet service': 0, 'StreamingTV_Yes': 0,
        'StreamingMovies_No': 1, 'StreamingMovies_No internet service': 0, 'StreamingMovies_Yes': 0,
        'Contract_Month-to-month': 1 if contract == "Month-to-month" else 0,
        'Contract_One year': 1 if contract == "One year" else 0,
        'Contract_Two year': 1 if contract == "Two year" else 0,
        'PaymentMethod_Bank transfer (automatic)': 1 if payment == "Bank transfer (automatic)" else 0,
        'PaymentMethod_Credit card (automatic)': 1 if payment == "Credit card (automatic)" else 0,
        'PaymentMethod_Electronic check': 1 if payment == "Electronic check" else 0,
        'PaymentMethod_Mailed check': 1 if payment == "Mailed check" else 0,
    }

    input_df = pd.DataFrame([input_data])
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ This customer is likely to churn!")
    else:
        st.success("✅ This customer is likely to stay!")