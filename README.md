
# Diabetes Risk Prediction System
https://diabetespredictionsystem-6f3fyqyad9oqqrmmatnasq.streamlit.app/
## Project Overview

The Diabetes Risk Prediction System is a machine learning project developed to predict whether a person is likely to have diabetes based on selected medical measurements.

The project uses classification algorithms to analyze health-related data and predict a diabetes outcome.

A web application was developed using Streamlit to allow users to enter medical measurements and receive a prediction from the trained model.

**This project is for educational purposes only and is not intended to diagnose or treat any medical condition.**

## Objectives

- Develop a machine learning model for diabetes prediction.
- Explore and preprocess a medical dataset.
- Train and evaluate classification algorithms.
- Compare the performance of different machine learning models.
- Build an interactive web application.
- Deploy the application online for public access.

## Dataset

The project uses the Pima Indians Diabetes dataset.

The dataset contains 768 records and 8 input features, together with a target variable called `Outcome`.

### Features

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skin fold thickness |
| Insulin | Serum insulin level |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age of the individual |

### Target Variable

- `0` – No diabetes recorded
- `1` – Diabetes recorded

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- GitHub
- Streamlit Community Cloud

## Machine Learning Workflow

### 1. Data Collection

The dataset was loaded into Python using Pandas.

### 2. Exploratory Data Analysis

The dataset was examined to understand its structure, feature distributions, and relationships between variables.

Visualizations such as count plots and correlation heatmaps were used.

### 3. Data Preprocessing

The following preprocessing steps were performed:

- Identified invalid zero measurements in selected medical features.
- Replaced invalid values with missing values.
- Handled missing values using median imputation.
- Standardized numerical features for Logistic Regression.
- Split the dataset into training and testing sets.

### 4. Model Training

Two classification algorithms were explored:

- Logistic Regression
- Random Forest Classifier

Logistic Regression was selected as the final model pipeline for the application.

### 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

The initial model
