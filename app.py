import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

# ─────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered"
)

# ─────────────────────────────────────────────
#  Load YOUR model
# ─────────────────────────────────────────────
MODEL_PATH = "model.pkl"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("❌ model.pkl not found! Place your model.pkl in the same folder as app.py")
        st.stop()
    return joblib.load(MODEL_PATH)

model = load_model()

# ─────────────────────────────────────────────
#  Styling
# ─────────────────────────────────────────────
st.markdown("""
    <style>
        .stButton>button {
            width: 100%;
            background: linear-gradient(135deg, #e84393, #c2185b);
            color: white;
            font-size: 18px;
            font-weight: bold;
            border: none;
            border-radius: 10px;
            padding: 14px;
        }
        .result-box {
            padding: 24px;
            border-radius: 14px;
            text-align: center;
            font-size: 20px;
            font-weight: bold;
            margin-top: 20px;
        }
    </style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────
st.markdown("<h1 style='text-align:center;'>❤️ Heart Disease Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray;'>Practice ML Model — Enter patient details below</p>", unsafe_allow_html=True)
st.divider()

# ─────────────────────────────────────────────
#  Input fields
#  ✅ Exact feature order from your model:
#  ['age','sex','cp','trestbps','chol','fbs',
#   'restecg','thalch','exang','oldpeak',
#   'slope','ca','thal']
# ─────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    age      = st.number_input("🎂 Age",                          min_value=1,   max_value=120, value=50,  step=1)
    sex      = st.selectbox("👤 Sex",                             options=["Male", "Female"])
    cp       = st.selectbox("💢 Chest Pain Type (cp)",            options=["typical angina", "atypical angina", "non-anginal", "asymptomatic"])
    trestbps = st.number_input("🩺 Resting Blood Pressure",       min_value=80,  max_value=220, value=120, step=1)
    chol     = st.number_input("🧪 Cholesterol (mg/dl)",          min_value=100, max_value=600, value=200, step=1)
    fbs      = st.selectbox("🍬 Fasting Blood Sugar > 120",       options=["TRUE", "FALSE"])
    restecg  = st.selectbox("📈 Resting ECG",                     options=["normal", "st-t abnormality", "lv hypertrophy"])

with col2:
    thalch   = st.number_input("💓 Max Heart Rate (thalch)",      min_value=60,  max_value=250, value=150, step=1)
    exang    = st.selectbox("🏃 Exercise Induced Angina",         options=["FALSE", "TRUE"])
    oldpeak  = st.number_input("📉 Oldpeak (ST Depression)",      min_value=0.0, max_value=10.0,value=1.0, step=0.1)
    slope    = st.selectbox("🔻 ST Slope",                        options=["upsloping", "flat", "downsloping"])
    ca       = st.number_input("🫀 Major Vessels (ca)",           min_value=0.0, max_value=3.0, value=0.0, step=1.0)
    thal     = st.selectbox("🔬 Thalassemia",                     options=["normal", "fixed defect", "reversible defect"])

st.divider()

# ─────────────────────────────────────────────
#  Predict
# ─────────────────────────────────────────────
if st.button("🔍 Predict Heart Disease"):

    # ✅ Exact same column names & order as your trained model
    FEATURE_COLS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
                    'restecg', 'thalch', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

    values = [age, sex, cp, trestbps, chol, fbs,
              restecg, thalch, exang, oldpeak, slope, ca, thal]

    input_data = pd.DataFrame([values], columns=FEATURE_COLS)

    # ✅ Match dtypes to your dataset
    input_data['age']      = input_data['age'].astype(int)
    input_data['trestbps'] = input_data['trestbps'].astype(float)
    input_data['chol']     = input_data['chol'].astype(float)
    input_data['thalch']   = input_data['thalch'].astype(float)
    input_data['oldpeak']  = input_data['oldpeak'].astype(float)
    input_data['ca']       = input_data['ca'].astype(float)

    try:
        prediction = model.predict(input_data)[0]

        # Show probability if model supports it
        if hasattr(model, "predict_proba"):
            proba    = model.predict_proba(input_data)[0]
            risk_pct = proba[1] * 100
            st.markdown(f"""
                <div style='text-align:center; margin-top:10px;'>
                    <p style='color:gray; font-size:14px;'>Estimated Probability</p>
                    <h2 style='color:{"#ff4757" if prediction >= 1 else "#2ed573"};'>{risk_pct:.1f}%</h2>
                </div>
            """, unsafe_allow_html=True)
            st.progress(int(risk_pct))

        # num: 0 = no disease, 1–4 = disease
        if prediction >= 1:
            st.markdown("""
                <div class='result-box' style='background:#fff0f0; color:#c0392b; border:2px solid #ff4757;'>
                    ⚠️ High Chance of Heart Disease<br>
                    <span style='font-size:14px; font-weight:normal;'>Please consult a doctor.</span>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div class='result-box' style='background:#f0fff5; color:#27ae60; border:2px solid #2ed573;'>
                    ✅ Low Chance of Heart Disease<br>
                    <span style='font-size:14px; font-weight:normal;'>Keep maintaining a healthy lifestyle!</span>
                </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
        st.info("💡 Tip: Share your notebook's preprocessing code so we can fix any remaining mismatch.")

# Footer
st.markdown("<br><p style='text-align:center; color:gray; font-size:12px;'>⚠️ Practice ML model. Not for clinical use.</p>", unsafe_allow_html=True)