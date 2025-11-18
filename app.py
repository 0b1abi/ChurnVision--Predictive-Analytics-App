#0 male
import streamlit as st
import joblib
import numpy as np

# Load models
scaler = joblib.load("scaler.pkl")
dec_model = joblib.load("dec_model.pkl")

# App title
st.title("Customer Churn Prediction App")
st.divider()
st.write("Enter customer details to predict if they will churn or not.")
st.divider()

# Input fields
age = st.number_input("Enter Age", min_value=10, max_value=100, value=30)
tenure = st.number_input("Enter Tenure", min_value=0, max_value=130, value=10)
monthly_charges = st.number_input("Enter Monthly Charges", min_value=30, max_value=150)
gender = st.selectbox("Select Gender", options=["Male","Female"])
contract_type = st.selectbox("Select Contract Type", options=["Month-to-month","One year","Two year"])
st.divider()

# Prediction button
if st.button("Predict"):
    gender_selected = 1 if gender == "Female" else 0
    X = np.array([[age, tenure, monthly_charges, gender_selected]])
    X_scaled = scaler.transform(X)
    prediction = dec_model.predict(X_scaled)[0]
    predicted = "Yes" if prediction == 1 else "No"

    # Store result in session_state
    st.session_state["prediction_result"] = predicted

    st.balloons()

# Display result (even after rerun)
if "prediction_result" in st.session_state:
    st.success(f"The customer is likely to churn: **{st.session_state['prediction_result']}**")
else:
    st.info("Click on 'Predict' button to get the result.")
