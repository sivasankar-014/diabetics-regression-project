
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load Model
model = joblib.load("model.pkl")

st.set_page_config(
    page_title="Diabetes ML Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Diabetes Progression Prediction Dashboard")
st.caption("Machine Learning Regression Project")

st.divider()

# Sidebar
st.sidebar.header("Project Information")
st.sidebar.write("Algorithm: Random Forest Regressor")
st.sidebar.write("Dataset: Diabetes Dataset")
st.sidebar.write("Features: 10")

# Model Metrics
st.subheader("Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("R2 Score", "0.460")
c2.metric("RMSE", "53.483")
c3.metric("MAE", "43.274")

st.divider()

# Input Section
st.subheader("Enter Feature Values")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", value=0.038)
    sex = st.number_input("Sex", value=0.050)
    bmi = st.number_input("BMI", value=0.062)
    bp = st.number_input("BP", value=0.022)
    s1 = st.number_input("S1", value=-0.044)

with col2:
    s2 = st.number_input("S2", value=-0.034)
    s3 = st.number_input("S3", value=-0.043)
    s4 = st.number_input("S4", value=-0.003)
    s5 = st.number_input("S5", value=0.020)
    s6 = st.number_input("S6", value=-0.018)

if st.button("Predict", type="primary"):

    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "bp": bp,
        "s1": s1,
        "s2": s2,
        "s3": s3,
        "s4": s4,
        "s5": s5,
        "s6": s6
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed!")

    st.metric(
        "Predicted Progression Value",
        f"{prediction:.2f}"
    )

    # Download Report
    report = input_data.copy()
    report["Prediction"] = prediction

    csv = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Prediction Report",
        csv,
        "diabetes_prediction.csv",
        "text/csv"
    )

st.divider()

# Feature Importance
st.subheader("Feature Importance")

rf_model = model.named_steps["reg"]

importance_df = pd.DataFrame({
    "Feature": model.feature_names_in_,
    "Importance": rf_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=True
)

fig, ax = plt.subplots(figsize=(9, 5))

ax.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

ax.set_xlabel("Importance")
ax.set_title("Random Forest Feature Importance")

st.pyplot(fig)

st.info(
    "Educational regression demonstration only. "
    "This application does not diagnose diabetes."
)
