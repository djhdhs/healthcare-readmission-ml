import streamlit as st
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── PAGE CONFIG
st.set_page_config(
    page_title="Patient Readmission Predictor",
    page_icon="🏥",
    layout="wide"
)

# ── LOAD MODEL & ARTIFACTS
@st.cache_resource
def load_artifacts():
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_columns.json', 'r') as f:
        feature_cols = json.load(f)
    return model, scaler, feature_cols

model, scaler, feature_cols = load_artifacts()

# ── HEADER
st.markdown("""
    <h1 style='text-align:center; color:#1A3C6E;'>🏥 Healthcare Patient Readmission Predictor</h1>
    <p style='text-align:center; color:#555; font-size:16px;'>
        Predicts whether a patient will be readmitted within 30 days of discharge
    </p>
    <hr style='border:1px solid #1A3C6E;'>
""", unsafe_allow_html=True)

# ── SIDEBAR — ABOUT
with st.sidebar:
    st.markdown("## 📋 About This App")
    st.info("""
    **Built by:** Pranita Lokhande

    **Model:** Logistic Regression
    **AUC Score:** 0.6176
    **Dataset:** 500 patient records

    **Tools Used:**
    Python · Scikit-learn · SMOTE ·
    Pandas · Streamlit
    """)
    st.markdown("---")
    st.markdown("### 🎯 Model Performance")
    col1, col2 = st.columns(2)
    col1.metric("AUC", "0.62")
    col2.metric("Specificity", "0.92")
    col1.metric("Accuracy", "70%")
    col2.metric("Sensitivity", "0.20")

# ── INPUT FORM
st.markdown("## 🧾 Enter Patient Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 👤 Demographics")
    age = st.slider("Age", 18, 85, 45)
    gender = st.selectbox("Gender", ["Male", "Female"])
    blood_type = st.selectbox("Blood Type", ["A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"])

with col2:
    st.markdown("### 🩺 Clinical Readings")
    bmi = st.slider("BMI", 14.0, 50.0, 25.0, step=0.1)
    systolic_bp = st.slider("Systolic BP (mmHg)", 90, 200, 120)
    diastolic_bp = st.slider("Diastolic BP (mmHg)", 50, 130, 80)
    glucose = st.slider("Glucose Level (mg/dL)", 60, 300, 95)
    cholesterol = st.slider("Cholesterol (mg/dL)", 100, 350, 200)

with col3:
    st.markdown("### 🏨 Admission Details")
    diagnosis = st.selectbox("Diagnosis", [
        "Diabetes", "Hypertension", "Heart Disease",
        "Asthma", "Obesity", "Anemia", "Arthritis", "Depression"
    ])
    admission_type = st.selectbox("Admission Type", ["Elective", "Urgent", "Emergency"])
    insurance = st.selectbox("Insurance Type", ["Private", "Government", "None"])
    length_of_stay = st.slider("Length of Stay (days)", 1, 30, 5)
    billing_amount = st.number_input("Billing Amount (₹)", 5000, 300000, 35000, step=1000)

# ── FEATURE ENGINEERING (same as notebook)
def bp_category(systolic, diastolic):
    if systolic >= 140 or diastolic >= 90:
        return "Very High"
    elif systolic >= 120 or diastolic >= 80:
        return "High"
    else:
        return "Normal"

def age_group(age):
    if age <= 35:
        return "Child"
    elif age <= 70:
        return "Adult"
    else:
        return "Senior"

def bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"

# ── BUILD INPUT DATAFRAME
def build_input():
    # Base features
    data = {
        'Age': age,
        'Gender': 1 if gender == "Female" else 0,
        'BMI': bmi,
        'Systolic_BP': systolic_bp,
        'Diastolic_BP': diastolic_bp,
        'Glucose_Level': min(glucose, 142.0),  # clipped same as notebook
        'Cholesterol': cholesterol,
        'Admission_Type': {"Elective": 1, "Urgent": 2, "Emergency": 3}[admission_type],
        'Length_of_Stay': length_of_stay,
        'Billing_Amount': min(billing_amount, 79314.8),  # clipped same as notebook
    }

    df = pd.DataFrame([data])

    # Blood Type one-hot (drop_first=True drops A+)
    for bt in ["A-", "AB+", "AB-", "B+", "B-", "O+", "O-"]:
        df[f"Blood_Type_{bt}"] = 1 if blood_type == bt else 0

    # Diagnosis one-hot (drop_first=True drops Anemia)
    for diag in ["Arthritis", "Asthma", "Depression", "Diabetes",
                 "Heart Disease", "Hypertension", "Obesity"]:
        df[f"Diagnosis_{diag}"] = 1 if diagnosis == diag else 0

    # Insurance one-hot (drop_first=True drops Government)
    df["Insurance_Type_None"] = 1 if insurance == "None" else 0
    df["Insurance_Type_Private"] = 1 if insurance == "Private" else 0

    # Age Group one-hot (drop_first=True drops Adult/Child — depends on your notebook)
    ag = age_group(age)
    df["Age_Group_Senior"] = 1 if ag == "Senior" else 0
    df["Age_Group_Adult"] = 1 if ag == "Adult" else 0

    # BMI Category one-hot
    bmi_cat = bmi_category(bmi)
    df["BMI_Category_Normal"] = 1 if bmi_cat == "Normal" else 0
    df["BMI_Category_Obese"] = 1 if bmi_cat == "Obese" else 0
    df["BMI_Category_Overweight"] = 1 if bmi_cat == "Overweight" else 0

    # BP Category one-hot
    bp_cat = bp_category(systolic_bp, diastolic_bp)
    df["BP_Category_Normal"] = 1 if bp_cat == "Normal" else 0
    df["BP_Category_Very High"] = 1 if bp_cat == "Very High" else 0

    # Align to training columns
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_cols]

    return df

# ── PREDICT BUTTON
st.markdown("---")
predict_btn = st.button("🔍 Predict Readmission Risk", type="primary", use_container_width=True)

if predict_btn:
    input_df = build_input()
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")
    st.markdown("## 📊 Prediction Result")

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        if probability >= 0.6:
            st.error(f"""
            ### 🔴 HIGH RISK — Likely to be Readmitted
            **Readmission Probability: {probability:.1%}**

            ⚠️ This patient has a high likelihood of readmission within 30 days.
            Consider closer monitoring and follow-up care.
            """)
        elif probability >= 0.4:
            st.warning(f"""
            ### 🟡 MODERATE RISK — Manual Review Recommended
            **Readmission Probability: {probability:.1%}**

            📋 This patient may need additional care planning.
            Review clinical history before discharge.
            """)
        else:
            st.success(f"""
            ### 🟢 LOW RISK — Unlikely to be Readmitted
            **Readmission Probability: {probability:.1%}**

            ✅ This patient has a low likelihood of readmission.
            Standard discharge protocol can be followed.
            """)

    # ── RISK GAUGE
    st.markdown("### 🎯 Risk Score")
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        fig, ax = plt.subplots(figsize=(8, 1.5))
        ax.barh(["Risk"], [probability], color=(
            "#e74c3c" if probability >= 0.6 else
            "#f39c12" if probability >= 0.4 else "#2ecc71"
        ), height=0.5)
        ax.barh(["Risk"], [1 - probability], left=[probability],
                color="#EEEEEE", height=0.5)
        ax.set_xlim(0, 1)
        ax.axvline(0.5, color="gray", linestyle="--", alpha=0.5)
        ax.set_xlabel("Readmission Probability")
        ax.text(probability / 2, 0, f"{probability:.1%}",
                ha='center', va='center', fontweight='bold', color='white', fontsize=12)
        plt.tight_layout()
        st.pyplot(fig)

    # ── PATIENT SUMMARY
    st.markdown("### 📋 Patient Summary")
    summary_col1, summary_col2 = st.columns(2)
    with summary_col1:
        st.markdown(f"""
        | Feature | Value |
        |---|---|
        | Age | {age} years ({age_group(age)}) |
        | Gender | {gender} |
        | Diagnosis | {diagnosis} |
        | Admission Type | {admission_type} |
        | Length of Stay | {length_of_stay} days |
        """)
    with summary_col2:
        st.markdown(f"""
        | Clinical Reading | Value |
        |---|---|
        | BMI | {bmi} ({bmi_category(bmi)}) |
        | Blood Pressure | {systolic_bp}/{diastolic_bp} ({bp_category(systolic_bp, diastolic_bp)}) |
        | Glucose Level | {glucose} mg/dL |
        | Cholesterol | {cholesterol} mg/dL |
        | Insurance | {insurance} |
        """)

# ── FOOTER
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#999; font-size:13px;'>
Built by <b>Pranita Lokhande</b> · Healthcare ML Project ·
Logistic Regression · AUC 0.62 · 500 patient records<br>
⚠️ For educational purposes only — not a substitute for medical advice
</p>
""", unsafe_allow_html=True)