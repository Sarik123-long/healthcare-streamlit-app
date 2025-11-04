# ============================================================
# Diabetes Prediction Streamlit App with SHAP Explainability
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# App Title
# -----------------------------
st.set_page_config(page_title="Diabetes Prediction App", layout="centered")
st.title("🩺 Diabetes Prediction App")
st.write("This app predicts the likelihood of diabetes based on medical inputs using a Logistic Regression model.")

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv")
    return df

data = load_data()

st.sidebar.header("User Input Parameters")

# -----------------------------
# User Input from Sidebar
# -----------------------------
def user_input_features():
    pregnancies = st.sidebar.slider('Pregnancies', 0, 17, 3)
    glucose = st.sidebar.slider('Glucose', 0, 200, 120)
    blood_pressure = st.sidebar.slider('Blood Pressure', 0, 122, 70)
    skin_thickness = st.sidebar.slider('Skin Thickness', 0, 99, 20)
    insulin = st.sidebar.slider('Insulin', 0.0, 846.0, 79.0)
    bmi = st.sidebar.slider('BMI', 0.0, 67.1, 20.0)
    diabetes_pedigree_function = st.sidebar.slider('Diabetes Pedigree Function', 0.078, 2.42, 0.47)
    age = st.sidebar.slider('Age', 21, 81, 33)

    data = {
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': diabetes_pedigree_function,
        'Age': age
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# -----------------------------
# Model Training
# -----------------------------
X = data.drop(columns=['Outcome'])
y = data['Outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# -----------------------------
# Prediction
# -----------------------------
input_scaled = scaler.transform(input_df)
prediction = model.predict(input_scaled)
prediction_proba = model.predict_proba(input_scaled)

st.subheader("🧩 User Input Parameters")
st.write(input_df)

st.subheader("🔍 Prediction Result")
st.write("**Diabetes Prediction:** ", "Positive ✅" if prediction[0] == 1 else "Negative ❌")
st.write("**Prediction Probability:**", round(prediction_proba[0][1]*100, 2), "%")

# -----------------------------
# Model Accuracy
# -----------------------------
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
st.write("**Model Accuracy:**", round(accuracy*100, 2), "%")

# -----------------------------
# SHAP Explainability
# -----------------------------
st.subheader("📊 Feature Importance (SHAP Explainability)")

explainer = shap.Explainer(model, X_train_scaled)
shap_values = explainer(X_train_scaled)

# Handle SHAP version compatibility
if isinstance(shap_values, list):
    shap_to_plot = shap_values[1]
else:
    shap_to_plot = shap_values.values

# Plot SHAP summary
fig, ax = plt.subplots()
shap.summary_plot(shap_to_plot, X_train, show=False)
st.pyplot(fig)

st.markdown("---")
st.markdown("💡 *Developed with Streamlit, Scikit-learn, and SHAP for Explainable AI.*")
