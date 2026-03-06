import streamlit as st
import joblib
import pandas as pd
import zipfile

# Extract the model
with zipfile.ZipFile("loan_model.zip", "r") as zip_ref:
    zip_ref.extractall()

# Load the model safely
model = joblib.load("loan_model.pkl", mmap_mode=None)

# Streamlit UI
st.title("AI Loan Approval System")

age = st.number_input("Age", 18, 100)
income = st.number_input("Annual Income")
credit_score = st.number_input("Credit Score", 300, 850)
loan_amount = st.number_input("Loan Amount")

if st.button("Check Loan Eligibility"):
    data = pd.DataFrame({
        "person_age": [age],
        "person_income": [income],
        "credit_score": [credit_score],
        "loan_amnt": [loan_amount]
    })

    # Make prediction
    pd_score = model.predict_proba(data)[0][1]

    st.subheader("Model Result")
    st.write("Probability of Default:", round(pd_score*100, 2), "%")

    # Decision logic
    if pd_score < 0.1:
        st.success("Loan Approved")
    elif pd_score < 0.25:
        st.warning("Manual Review Required")
    else:
        st.error("Loan Rejected")
