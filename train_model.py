"""
train_model.py
---------------
End-to-end training pipeline for the Heart Disease Risk Prediction project.

What it does:
1. Loads the dataset (real data/heart.csv if present, else a labeled
   synthetic fallback — see src/prepare_data.py).
2. Runs a short EDA and saves a correlation heatmap.
3. Splits + scales the data.
4. Trains and 5-fold cross-validates FIVE models:
   Logistic Regression, Random Forest, Gradient Boosting, SVM, KNN.
5. Evaluates every model on a held-out test set with accuracy,
   precision, recall, F1, and ROC-AUC.
6. Picks the best model by test ROC-AUC, saves:
   - model/best_model.joblib, model/scaler.joblib, model/feature_names.joblib
   - results/metrics.json, results/metrics.md
   - results/model_comparison.png
   - results/confusion_matrix.png
   - results/roc_curve.png
   - results/feature_importance.png

Run:  python train_model.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

from src.prepare_data import load_dataset

MODEL_DIR = "model"
RESULTS_DIR = "results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_STATE = 42


def run_eda(df):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=9),
    }


def main():
    print("=" * 60)
    print("Heart Disease Risk Prediction — Training Pipeline")
    print("=" * 60)

    df = load_dataset()
    run_eda(df)

    X = df.drop(columns=["target"])
    y = df["target"]
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = get_models()

    results = {}
    fitted = {}

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy")
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]

        results[name] = {
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "test_precision": round(float(precision_score(y_test, preds)), 4),
            "test_recall": round(float(recall_score(y_test, preds)), 4),
            "test_f1": round(float(f1_score(y_test, preds)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        }
        fitted[name] = model
        print(f"\n{name}")
        for k, v in results[name].items():
            print(f"  {k}: {v}")

    best_name = max(results, key=lambda n: results[n]["test_roc_auc"])
    best_model = fitted[best_name]
    print(f"\nBest model by test ROC-AUC: {best_name} ({results[best_name]['test_roc_auc']})")

    # --- Save comparison bar chart ---
    comp_df = pd.DataFrame(results).T[["test_accuracy", "test_f1", "test_roc_auc"]]
    comp_df.plot(kind="bar", figsize=(9, 5))
    plt.title("Model Comparison on Held-Out Test Set")
    plt.ylabel("Score")
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=150)
    plt.close()

    # --- Confusion matrix for best model ---
    best_preds = best_model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"])
    plt.title(f"Confusion Matrix — {best_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # --- ROC curves for all models ---
    plt.figure(figsize=(6, 5))
    for name, model in fitted.items():
        probs = model.predict_proba(X_test_scaled)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['test_roc_auc']:.2f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"), dpi=150)
    plt.close()

    # --- Feature importance / coefficients for best model ---
    plt.figure(figsize=(8, 5))
    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=feature_names)
        importances.sort_values().plot(kind="barh")
        plt.title(f"Feature Importance — {best_name}")
    elif hasattr(best_model, "coef_"):
        importances = pd.Series(best_model.coef_[0], index=feature_names)
        importances.sort_values().plot(kind="barh")
        plt.title(f"Feature Coefficients — {best_name}")
    else:
        importances = None
        plt.text(0.5, 0.5, f"{best_name} has no direct feature importance",
                  ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=150)
    plt.close()

    # --- Save artifacts ---
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.joblib"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.joblib"))
    joblib.dump(best_name, os.path.join(MODEL_DIR, "best_model_name.joblib"))

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    with open(os.path.join(RESULTS_DIR, "metrics.md"), "w") as f:
        f.write("# Model Comparison Results\n\n")
        f.write(f"**Best model (by test ROC-AUC): {best_name}**\n\n")
        f.write("| Model | CV Accuracy | Test Accuracy | Precision | Recall | F1 | ROC-AUC |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for name, r in results.items():
            marker = " ⭐" if name == best_name else ""
            f.write(
                f"| {name}{marker} | {r['cv_accuracy_mean']:.3f} ± {r['cv_accuracy_std']:.3f} "
                f"| {r['test_accuracy']:.3f} | {r['test_precision']:.3f} "
                f"| {r['test_recall']:.3f} | {r['test_f1']:.3f} | {r['test_roc_auc']:.3f} |\n"
            )

    print("\nSaved model artifacts to model/ and metrics/plots to results/")


if __name__ == "__main__":
    main()
