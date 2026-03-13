"""
Train XGBoost model on Credit Risk Dataset.

Usage:
    python src/train.py

Dataset:
    Download from https://www.kaggle.com/datasets/laotse/credit-risk-dataset
    Place credit_risk_dataset.csv in the data/ folder.
"""

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score
)
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import optuna
import shap
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
DATA_PATH  = ROOT / "data" / "credit_risk_dataset.csv"
MODEL_PATH = ROOT / "src" / "model.pkl"
METRICS_PATH = ROOT / "src" / "metrics.json"

# ── Feature engineering ────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df.copy().dropna()

    # Target
    target_col = "loan_status"  # 1 = default, 0 = no default
    y = df[target_col].astype(int)

    # Encode categoricals
    le = LabelEncoder()
    for col in ["home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    # Rename to match app feature names
    rename = {
        "person_age": "age",
        "person_income": "annual_income",
        "loan_amnt": "loan_amount",
        "loan_int_rate": "loan_int_rate",
        "loan_percent_income": "debt_to_income",
        "cb_person_cred_hist_length": "employment_years",
        "person_emp_length": "employment_years",
        "home_ownership": "home_ownership",
        "loan_intent": "loan_purpose",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # Derived features
    df["loan_to_income"]     = df["loan_amount"] / df["annual_income"].clip(lower=1)
    df["monthly_payment"]    = df["loan_amount"] / df["loan_term"].clip(lower=1)
    df["payment_to_income"]  = df["monthly_payment"] / (df["annual_income"] / 12).clip(lower=1)

    # Add credit_score proxy if not present
    if "credit_score" not in df.columns and "loan_grade" in df.columns:
        grade_map = {0: 780, 1: 720, 2: 660, 3: 600, 4: 540, 5: 480, 6: 420}
        df["credit_score"] = df["loan_grade"].map(grade_map).fillna(600)

    features = [
        "age", "annual_income", "loan_amount", "loan_term", "credit_score",
        "employment_years", "debt_to_income", "num_credit_lines",
        "home_ownership", "loan_purpose",
        "loan_to_income", "monthly_payment", "payment_to_income",
    ]
    available = [f for f in features if f in df.columns]
    return df[available], y


# ── Optuna objective ───────────────────────────────────────────────────────────
def objective(trial, X_tr, X_val, y_tr, y_val):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 200, 800),
        "max_depth":         trial.suggest_int("max_depth", 3, 8),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
        "gamma":             trial.suggest_float("gamma", 0, 5),
        "reg_alpha":         trial.suggest_float("reg_alpha", 0, 2),
        "reg_lambda":        trial.suggest_float("reg_lambda", 0, 2),
        "scale_pos_weight":  trial.suggest_float("scale_pos_weight", 1, 5),
        "eval_metric": "auc",
        "use_label_encoder": False,
        "random_state": 42,
    }
    model = xgb.XGBClassifier(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False,
              early_stopping_rounds=30)
    preds = model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, preds)


# ── Main training ──────────────────────────────────────────────────────────────
def train():
    print("Loading data...")
    if not DATA_PATH.exists():
        print(f"❌ Dataset not found at {DATA_PATH}")
        print("   Download from: https://www.kaggle.com/datasets/laotse/credit-risk-dataset")
        return

    df = pd.read_csv(DATA_PATH)
    print(f"   {len(df):,} rows loaded.")

    X, y = preprocess(df)
    print(f"   Features: {list(X.columns)}")
    print(f"   Class balance — Default: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=42
    )

    print("\nRunning Optuna hyperparameter search (50 trials)...")
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(lambda t: objective(t, X_tr, X_val, y_tr, y_val),
                   n_trials=50, show_progress_bar=True)

    best = study.best_params
    print(f"\nBest AUC: {study.best_value:.4f}")
    print(f"Best params: {best}")

    # Final model on full train set
    print("\nTraining final model...")
    final_model = xgb.XGBClassifier(
        **best, eval_metric="auc", use_label_encoder=False, random_state=42
    )
    final_model.fit(X_train, y_train)

    # Evaluate
    y_pred_proba = final_model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    metrics = {
        "auc_roc":   round(roc_auc_score(y_test, y_pred_proba), 4),
        "f1":        round(f1_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall":    round(recall_score(y_test, y_pred), 4),
    }
    print("\n=== Test Set Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(classification_report(y_test, y_pred))

    # Save model and metrics
    joblib.dump(final_model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n✅ Model saved to {MODEL_PATH}")
    print(f"✅ Metrics saved to {METRICS_PATH}")

    # SHAP summary
    print("\nComputing SHAP values (sample of 500)...")
    explainer = shap.TreeExplainer(final_model)
    shap_values = explainer.shap_values(X_test.iloc[:500])
    print("✅ SHAP explainer ready.")
    print("\nDone! Run: streamlit run app/main.py")


if __name__ == "__main__":
    train()
