"""
prepare_data.py
----------------
Loads the heart-disease dataset used by this project.

Priority order:
1. If data/heart.csv already exists (e.g. you downloaded the real UCI
   Heart Disease dataset), it is used as-is.
2. Otherwise, a synthetic-but-realistic dataset is generated so the
   pipeline still runs end-to-end for demo purposes. This is clearly
   flagged in the console output and in results/DATA_SOURCE.txt.

To use the REAL dataset (recommended for anything beyond a demo):
- Download "Heart Disease UCI" from Kaggle or the UCI ML Repository
- Save it as data/heart.csv with these 14 columns:
  age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang,
  oldpeak, slope, ca, thal, target
- Re-run train_model.py
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DATA_PATH = os.path.join(DATA_DIR, "heart.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]


def _generate_synthetic(n=1000, seed=42):
    """
    Generates a synthetic dataset that mimics the structure and
    approximate feature correlations of the real UCI Heart Disease
    dataset (e.g. higher age / cholesterol / exercise-induced angina
    push risk up; higher max heart rate pushes risk down).
    This is NOT real patient data.
    """
    rng = np.random.default_rng(seed)

    age = rng.integers(29, 78, n)
    sex = rng.integers(0, 2, n)  # 1 = male, 0 = female
    cp = rng.integers(0, 4, n)  # chest pain type
    trestbps = rng.normal(131, 17, n).clip(90, 200).round().astype(int)
    chol = rng.normal(246, 52, n).clip(120, 450).round().astype(int)
    fbs = (rng.random(n) < 0.15).astype(int)  # fasting blood sugar > 120
    restecg = rng.integers(0, 3, n)
    thalach = rng.normal(150, 23, n).clip(70, 205).round().astype(int)
    exang = (rng.random(n) < 0.33).astype(int)
    oldpeak = rng.exponential(1.0, n).clip(0, 6.2).round(1)
    slope = rng.integers(0, 3, n)
    ca = rng.integers(0, 4, n)
    thal = rng.integers(0, 3, n)

    # Build a risk score from known real-world risk directions, then
    # convert to a probability so the labels are learnable but not trivial.
    risk = (
        0.035 * (age - 54)
        + 0.6 * sex
        + 0.4 * cp
        + 0.015 * (trestbps - 131)
        + 0.006 * (chol - 246)
        + 0.5 * fbs
        - 0.02 * (thalach - 150)
        + 0.9 * exang
        + 0.35 * oldpeak
        + 0.3 * (2 - slope)
        + 0.35 * ca
        + 0.3 * (thal == 2).astype(int)
    )
    prob = 1 / (1 + np.exp(-0.9 * (risk - risk.mean()) / risk.std()))
    target = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
        "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
        "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca,
        "thal": thal, "target": target,
    })
    return df


def load_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        missing = set(COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"data/heart.csv is missing columns: {missing}")
        source_note = f"Loaded real dataset from {DATA_PATH} ({len(df)} rows)."
    else:
        df = _generate_synthetic()
        df.to_csv(DATA_PATH, index=False)
        source_note = (
            "WARNING: data/heart.csv was not found, so a SYNTHETIC "
            f"dataset ({len(df)} rows) with realistic clinical correlations "
            "was generated and saved to data/heart.csv for demo purposes. "
            "For a real portfolio project, replace this file with the "
            "actual UCI Heart Disease dataset (see prepare_data.py docstring)."
        )

    print(source_note)
    with open(os.path.join(RESULTS_DIR, "DATA_SOURCE.txt"), "w") as f:
        f.write(source_note + "\n")

    return df


if __name__ == "__main__":
    d = load_dataset()
    print(d.head())
    print(d["target"].value_counts(normalize=True))
