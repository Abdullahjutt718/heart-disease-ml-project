"""
app.py
------
Streamlit interface for the Heart Disease Risk Prediction project.

Two tabs:
1. Predict     — enter patient details, get a risk prediction + probability
2. Model Info  — dataset overview, model comparison, evaluation plots

Run: streamlit run app.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = "model"
RESULTS_DIR = "results"
DATA_PATH = os.path.join("data", "heart.csv")

st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.joblib"))
    best_name = joblib.load(os.path.join(MODEL_DIR, "best_model_name.joblib"))
    return model, scaler, feature_names, best_name


def artifacts_missing():
    required = ["best_model.joblib", "scaler.joblib", "feature_names.joblib", "best_model_name.joblib"]
    return not all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in required)


st.title("❤️ Heart Disease Risk Predictor")
st.warning(
    "**Educational demo only.** This tool is not a medical device and must "
    "not be used for real diagnosis, treatment, or clinical decisions. "
    "Always consult a qualified healthcare professional."
)

if artifacts_missing():
    st.error("No trained model found. Run `python train_model.py` first, then reload this app.")
    st.stop()

model, scaler, feature_names, best_name = load_artifacts()

tab_predict, tab_model = st.tabs(["🩺 Predict", "📊 Model Info"])

# ----------------------------- PREDICT TAB -----------------------------
with tab_predict:
    st.subheader("Enter patient details")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 20, 90, 54)
        sex = st.selectbox("Sex", ["Male", "Female"])
        cp = st.selectbox(
            "Chest pain type", ["Typical angina", "Atypical angina",
                                 "Non-anginal pain", "Asymptomatic"]
        )
        trestbps = st.slider("Resting blood pressure (mm Hg)", 90, 200, 130)
        chol = st.slider("Cholesterol (mg/dl)", 120, 450, 240)

    with col2:
        fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", ["No", "Yes"])
        restecg = st.selectbox(
            "Resting ECG results", ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"]
        )
        thalach = st.slider("Max heart rate achieved", 70, 210, 150)
        exang = st.selectbox("Exercise-induced angina", ["No", "Yes"])
        oldpeak = st.slider("ST depression (oldpeak)", 0.0, 6.2, 1.0, 0.1)

    with col3:
        slope = st.selectbox("Slope of peak exercise ST segment", ["Upsloping", "Flat", "Downsloping"])
        ca = st.selectbox("Major vessels colored by fluoroscopy", [0, 1, 2, 3])
        thal = st.selectbox("Thalassemia", ["Normal", "Fixed defect", "Reversible defect"])

    input_dict = {
        "age": age,
        "sex": 1 if sex == "Male" else 0,
        "cp": ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"].index(cp),
        "trestbps": trestbps,
        "chol": chol,
        "fbs": 1 if fbs == "Yes" else 0,
        "restecg": ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"].index(restecg),
        "thalach": thalach,
        "exang": 1 if exang == "Yes" else 0,
        "oldpeak": oldpeak,
        "slope": ["Upsloping", "Flat", "Downsloping"].index(slope),
        "ca": ca,
        "thal": ["Normal", "Fixed defect", "Reversible defect"].index(thal),
    }

    if st.button("Predict risk", type="primary"):
        X = pd.DataFrame([input_dict])[feature_names]
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]
        prob = model.predict_proba(X_scaled)[0][1]

        st.divider()
        c1, c2 = st.columns([1, 2])
        with c1:
            if pred == 1:
                st.error(f"### ⚠️ Higher risk\nEstimated probability: **{prob:.1%}**")
            else:
                st.success(f"### ✅ Lower risk\nEstimated probability: **{prob:.1%}**")
        with c2:
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption(
                f"Prediction made using **{best_name}**. This is a probability "
                "estimate from a model trained on limited data, not a medical assessment."
            )

# ----------------------------- MODEL INFO TAB -----------------------------
with tab_model:
    st.subheader("Dataset & model comparison")

    if os.path.exists(os.path.join(RESULTS_DIR, "DATA_SOURCE.txt")):
        with open(os.path.join(RESULTS_DIR, "DATA_SOURCE.txt")) as f:
            st.info(f.read())

    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        m1, m2, m3 = st.columns(3)
        m1.metric("Rows", len(df))
        m2.metric("Features", df.shape[1] - 1)
        m3.metric("Positive rate", f"{df['target'].mean():.1%}")

    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
        results_df = pd.DataFrame(metrics["results"]).T
        st.markdown(f"**Best model (test ROC-AUC): `{metrics['best_model']}`**")
        st.dataframe(
            results_df.style.highlight_max(
                subset=["test_accuracy", "test_f1", "test_roc_auc"], color="lightgreen"
            ),
            use_container_width=True,
        )

    st.markdown("#### Evaluation plots")
    plot_files = [
        ("model_comparison.png", "Model comparison"),
        ("roc_curve.png", "ROC curves"),
        ("confusion_matrix.png", "Confusion matrix (best model)"),
        ("feature_importance.png", "Feature importance"),
        ("correlation_heatmap.png", "Feature correlation heatmap"),
    ]
    cols = st.columns(2)
    for i, (fname, caption) in enumerate(plot_files):
        path = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(path):
            with cols[i % 2]:
                st.image(path, caption=caption, use_container_width=True)
