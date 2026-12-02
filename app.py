
import streamlit as st
import numpy as np
import pandas as pd
import joblib

from sklearn.utils.validation import check_is_fitted


# Must be defined before loading the saved pipeline
def replace_zeros(X):
    X = X.copy()
    X = X.to_numpy()

    # Invalid zero values in medical measurements
    for column in [1, 2, 3, 4, 5]:
        X[:, column] = np.where(
            X[:, column] == 0,
            np.nan,
            X[:, column]
        )

    return X


# Load the trained model
model = joblib.load("diabetes_model.pkl")


# Page configuration
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetes Risk Prediction")
st.write(
    "Enter the health measurements below to estimate "
    "the model's diabetes prediction."
)

st.info(
    "Educational project only. This tool does not diagnose "
    "diabetes or replace medical advice."
)


# Input form
with st.form("prediction_form"):

    pregnancies = st.number_input(
        "Number of pregnancies",
        min_value=0,
        max_value=20,
        value=0
    )

    glucose = st.number_input(
        "Glucose level (mg/dL)",
        min_value=0.0,
        max_value=300.0,
        value=120.0
    )

    blood_pressure = st.number_input(
        "Blood pressure (mmHg)",
        min_value=0.0,
        max_value=200.0,
        value=70.0
    )

    skin_thickness = st.number_input(
        "Skin thickness (mm)",
        min_value=0.0,
        max_value=100.0,
        value=20.0
    )

    insulin = st.number_input(
        "Insulin level",
        min_value=0.0,
        max_value=1000.0,
        value=80.0
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        max_value=80.0,
        value=25.0
    )

    pedigree = st.number_input(
        "Diabetes pedigree function",
        min_value=0.0,
        max_value=3.0,
        value=0.5
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=30
    )

    submitted = st.form_submit_button("Predict")


# Make prediction
if submitted:

    input_data = pd.DataFrame(
        [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            pedigree,
            age
        ]],
        columns=[
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age"
        ]
    )

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction result")

    st.write(
        f"Model-estimated probability: {probability:.1%}"
    )

    if prediction == 1:
        st.warning(
            "The model classified this input as "
            "diabetes-positive."
        )
    else:
        st.success(
            "The model classified this input as "
            "diabetes-negative."
        )

    st.caption(
        "This is a machine learning prediction based on "
        "the training dataset, not a medical diagnosis."
    )
