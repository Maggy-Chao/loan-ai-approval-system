import streamlit as st
import joblib
import pandas as pd
import gdown
import joblib

url = "https://drive.google.com/file/d/1m4u9FtfxvJECUUGvP8RFssa1gLTb4sXT/view?usp=drive_link"
output = "loan_model.pkl"

gdown.download(url, output, quiet=False)

model = joblib.load(output)

model = joblib.load("loan_model.pkl")

st.title("AI Loan Approval System")

age = st.number_input("Age", 18, 100)
income = st.number_input("Annual Income")
credit_score = st.number_input("Credit Score", 300, 850)
loan_amount = st.number_input("Loan Amount")

if st.button("Check Loan Eligibility"):

    data = pd.DataFrame({
        "person_age":[age],
        "person_income":[income],
        "credit_score":[credit_score],
        "loan_amnt":[loan_amount]
    })

    pd_score = model.predict_proba(data)[0][1]

    st.subheader("Model Result")

    st.write("Probability of Default:", round(pd_score,3))

    if pd_score < 0.1:
        st.success("Loan Approved")
    elif pd_score < 0.25:
        st.warning("Manual Review Required")
    else:
        st.error("Loan Rejected")
