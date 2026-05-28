import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
import pandas as pd
import pickle

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Churn Predictor",
    page_icon="🚀",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
    scroll-behavior: smooth;
}

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #111827,
        #1e293b
    );
    color: white;
}

/* Main Container */
.main-container {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(14px);
    padding: 2rem;
    border-radius: 25px;
    border: 1px solid rgba(255,255,255,0.15);
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
}

/* Title */
.main-title {
    text-align: center;
    font-size: 3rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 10px;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    margin-bottom: 40px;
    font-size: 1.1rem;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stSelectbox div,
.stSlider {
    border-radius: 15px !important;
}

/* Button */
.stButton>button {
    width: 100%;
    border-radius: 15px;
    height: 3.5em;
    border: none;
    background: linear-gradient(
        90deg,
        #06b6d4,
        #3b82f6
    );
    color: white;
    font-size: 18px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.02);
    box-shadow: 0 0 20px #38bdf8;
}

/* Prediction Box */
.result-box {
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    margin-top: 30px;
}

.success {
    background: rgba(34,197,94,0.2);
    border: 1px solid #22c55e;
}

.danger {
    background: rgba(239,68,68,0.2);
    border: 1px solid #ef4444;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model("churn_model.h5")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("label_encoders.pkl", "rb") as f:
    label_encoder_gender = pickle.load(f)

with open("onehot_encoder.pkl", "rb") as f:
    label_encoder_geo = pickle.load(f)

# ---------------- HEADER ----------------
st.markdown("""
<div class="main-container">
    <div class="main-title">🚀 AI Customer Churn Predictor</div>
    <div class="subtitle">
        Futuristic Deep Learning Powered Customer Retention Intelligence System
    </div>
</div>
""", unsafe_allow_html=True)

st.write("")

# ---------------- INPUT LAYOUT ----------------
col1, col2 = st.columns(2)

with col1:
    geography = st.selectbox(
        "🌍 Geography",
        label_encoder_geo.categories_[0]
    )

    gender = st.selectbox(
        "🧑 Gender",
        label_encoder_gender.classes_
    )

    age = st.number_input(
        "🎂 Age",
        min_value=0,
        step=1
    )

    credit_score = st.number_input(
        "💳 Credit Score",
        min_value=0,
        step=1
    )

    balance = st.number_input(
        "🏦 Balance",
        min_value=0.0,
        step=0.01
    )

with col2:
    estimated_salary = st.number_input(
        "💰 Estimated Salary",
        min_value=0.0,
        step=0.01
    )

    tenure = st.number_input(
        "📅 Tenure",
        min_value=0,
        step=1
    )

    num_of_products = st.slider(
        "📦 Number of Products",
        min_value=0,
        max_value=4,
        step=1
    )

    has_cr_card = st.selectbox(
        "💳 Has Credit Card",
        ["Yes", "No"]
    )

    is_active_member = st.selectbox(
        "⚡ Active Member",
        ["Yes", "No"]
    )

st.write("")

# ---------------- PREDICT BUTTON ----------------
if st.button("🔮 Predict Churn Probability"):

    # Prepare Input Data
    input_data = pd.DataFrame({
        'CreditScore':[credit_score],
        'Gender':[label_encoder_gender.transform([gender])[0]],
        'Age':[age],
        'Tenure':[tenure],
        'Balance':[balance],
        'NumOfProducts':[num_of_products],
        'HasCrCard':[1 if has_cr_card == "Yes" else 0],
        'IsActiveMember':[1 if is_active_member == "Yes" else 0],
        'EstimatedSalary':[estimated_salary],
    })

    # Encode Geography
    geo_encoded = label_encoder_geo.transform([[geography]]).toarray()

    geo_encoded_df = pd.DataFrame(
        geo_encoded,
        columns=label_encoder_geo.get_feature_names_out(["Geography"])
    )

    # Combine
    input_data = pd.concat(
        [input_data.reset_index(drop=True), geo_encoded_df],
        axis=1
    )

    # Scale
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)
    prediction_probab = prediction[0][0]

    st.write("")

    # Display Result
    if prediction_probab > 0.5:
        st.markdown(f"""
        <div class="result-box danger">
            ⚠️ Customer is likely to churn<br><br>
            Probability: {prediction_probab:.2%}
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown(f"""
        <div class="result-box success">
            ✅ Customer is unlikely to churn<br><br>
            Probability: {prediction_probab:.2%}
        </div>
        """, unsafe_allow_html=True)