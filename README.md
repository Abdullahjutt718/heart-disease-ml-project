# ❤️ Heart Disease Risk Prediction — ML Project

A machine-learning project that predicts a **heart-disease risk category** from
patient clinical details, built with an emphasis on doing the full pipeline
properly: exploratory data analysis, multi-model comparison, honest evaluation,
and a deployable interface — not just a single `model.fit()` call.

> **Important:** This is an educational project. It is **not** a medical device
> and must **not** be used for real diagnosis, treatment, or clinical decisions.

---

## Why I built this

I wanted a project that went beyond following a tutorial: one where I had to
make and justify real modeling decisions — which algorithms to compare, which
metric to optimize for on imbalanced medical data (why accuracy alone is
misleading for a health screening tool, and why recall/ROC-AUC matter more),
and how to communicate results clearly to a non-technical user through the
Streamlit interface. It reflects my interest in applying data science to
healthcare problems responsibly.

## What makes this "advanced" rather than a basic tutorial project

- **Five models compared**, not one: Logistic Regression, Random Forest,
  Gradient Boosting, SVM, and KNN — each evaluated with 5-fold cross-validation
  *and* a held-out test set, to check the result isn't a lucky split.
- **Multiple evaluation metrics** (accuracy, precision, recall, F1, ROC-AUC),
  because for a health-risk screener, false negatives and false positives
  matter differently than in a generic classification task.
- **Explainability**: feature importance / coefficient plots so predictions
  aren't a black box — you can see *which* clinical factors drove the model.
- **Full EDA**: correlation heatmap and class-balance check before any
  modeling decisions were made.
- **Reproducible pipeline**: one command (`train_model.py`) regenerates every
  metric, plot, and saved model artifact from scratch.
- **Deployable UI**: a two-tab Streamlit app — one tab for live predictions,
  one that doubles as a model-performance dashboard.

## Dataset

This project is built around the standard 14-column UCI Heart Disease dataset
schema (`age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak,
slope, ca, thal, target`).

- If `data/heart.csv` is present, the pipeline uses it as-is.
- If it is **not** present, `train_model.py` automatically generates a
  synthetic dataset with realistic clinical correlations (documented in
  `src/prepare_data.py`) so the project still runs end-to-end as a demo.

**For a genuine portfolio project, replace `data/heart.csv` with the real UCI
Heart Disease dataset** (available on Kaggle / the UCI ML Repository) and
re-run `train_model.py` — the whole pipeline, plots, and app will regenerate
using real data with no code changes needed. Being upfront about which one
you used is part of doing this honestly.

## Results

Results below are from the current `results/metrics.md` (regenerate any time
with `python train_model.py`):

| Model | CV Accuracy | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression ⭐ | 0.649 ± 0.029 | 0.680 | 0.692 | 0.650 | 0.670 | 0.754 |
| Random Forest | 0.660 ± 0.025 | 0.615 | 0.616 | 0.610 | 0.613 | 0.692 |
| Gradient Boosting | 0.649 ± 0.023 | 0.625 | 0.634 | 0.590 | 0.611 | 0.693 |
| SVM (RBF) | 0.652 ± 0.034 | 0.650 | 0.667 | 0.600 | 0.632 | 0.719 |
| K-Nearest Neighbors | 0.611 ± 0.020 | 0.635 | 0.648 | 0.590 | 0.618 | 0.692 |

The best model is selected automatically by **test ROC-AUC**, since it best
reflects how well the model ranks risk across an imbalanced-ish target —
important for a screening use case where missed positives are costly.

*(Note: these numbers come from the synthetic fallback dataset generated on
this run. Swap in the real UCI dataset for numbers you can genuinely cite.)*

## Project structure

```text
heart-disease-ml-project/
├── app.py                  # Streamlit app: Predict + Model Info tabs
├── train_model.py          # Full training/evaluation pipeline
├── requirements.txt        # Dependencies
├── data/
│   └── heart.csv           # Dataset (real or auto-generated synthetic)
├── src/
│   └── prepare_data.py     # Data loading / synthetic fallback logic
├── model/                  # Created after training: best_model, scaler, etc.
└── results/                # Created after training: metrics + plots
    ├── metrics.json / metrics.md
    ├── model_comparison.png
    ├── roc_curve.png
    ├── confusion_matrix.png
    ├── feature_importance.png
    └── correlation_heatmap.png
```

## How to run

1. Open a terminal in this project folder.
2. Install the libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Train the models (generates everything in `model/` and `results/`):
   ```bash
   python train_model.py
   ```
4. Launch the app:
   ```bash
   streamlit run app.py
   ```

## Tech stack

Python, scikit-learn, pandas, NumPy, matplotlib, seaborn, Streamlit, joblib.

## Limitations & honest caveats

- This is a demo pipeline, not a validated clinical tool — it has not been
  reviewed by medical professionals or tested on diverse real-world populations.
- Performance numbers are only meaningful once run on the real UCI dataset,
  not the synthetic fallback.
- No hyperparameter tuning (e.g. `GridSearchCV`) is included yet — see below.

## Possible next steps

- Hyperparameter tuning with `GridSearchCV` / `Optuna`
- SHAP values for per-prediction explainability
- Deploy the app publicly on Streamlit Community Cloud and link it here
- Add unit tests for `src/prepare_data.py` and the training pipeline

---

*Author: [your name] — add a line here about your background/interest in
healthcare AI, and a link to your GitHub/LinkedIn once this is pushed.*
