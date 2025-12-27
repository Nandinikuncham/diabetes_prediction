import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Diabetes Prediction App")
st.write("Enter patient details to check risk of diabetes.")

# Input fields
preg = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.number_input("Glucose Level", min_value=0.0, max_value=300.0, value=120.0)
bp = st.number_input("Blood Pressure", min_value=0.0, max_value=200.0, value=70.0)
skin = st.number_input("Skin Thickness", min_value=0.0, max_value=100.0, value=20.0)
insulin = st.number_input("Insulin Level", min_value=0.0, max_value=900.0, value=80.0)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
age = st.number_input("Age", min_value=1, max_value=120, value=33)

# Arrange input
input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])

# Scale
input_scaled = scaler.transform(input_data)

# Predict
if st.button("Predict"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"High Risk of Diabetes\nProbability: {probability:.2f}")
    else:
        st.success(f"Low Risk of Diabetes\nProbability: {probability:.2f}")
