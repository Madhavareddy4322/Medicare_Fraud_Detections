# --- universal path setup (works in VS Code & Colab) ---
import os, sys

def resolve_base_dir():
    # 1) If running as a script (VS Code), __file__ exists.
    if '__file__' in globals():
        here = os.path.abspath(os.path.dirname(__file__))
        # if we're inside scripts/, go one level up
        cand = os.path.abspath(os.path.join(here, ".."))
        if os.path.isdir(os.path.join(cand, "data")) and os.path.isdir(os.path.join(cand, "scripts")):
            return cand
        return os.path.abspath(here)

    # 2) If in a notebook (Colab), __file__ is missing. Try common roots.
    candidates = [
        "/content/Medicare_Fraud_Detection",
        os.getcwd()
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, "data")) and os.path.isdir(os.path.join(c, "scripts")):
            return c

    # 3) Fallback
    return os.getcwd()

BASE_DIR = resolve_base_dir()
DATA_DIR = os.path.join(BASE_DIR, "data")
PROC_DIR = os.path.join(DATA_DIR, "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print(f"📂 BASE_DIR = {BASE_DIR}")
print(f"📂 DATA_DIR = {DATA_DIR}")
print(f"📂 PROC_DIR = {PROC_DIR}")
print(f"📂 MODEL_DIR = {MODEL_DIR}")
# -------------------------------------------------------

# ... (paste the universal path header first)

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, accuracy_score

TEST_PATH  = os.path.join(PROC_DIR, "test_preprocessed.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model.pkl")
TARGET_COL = "PotentialFraud"

print("📥 Loading test data and model...")
test = pd.read_csv(TEST_PATH)
model = joblib.load(MODEL_PATH)

X_test = test.drop(columns=[TARGET_COL]) if TARGET_COL in test.columns else test.copy()
y_test = test[TARGET_COL].astype(int) if TARGET_COL in test.columns else None

X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

y_pred = model.predict(X_test)
proba  = getattr(model, "predict_proba", None)
y_proba = proba(X_test)[:, 1] if proba else None

out_path = os.path.join(PROC_DIR, "test_predictions.csv")
out_df = pd.DataFrame({"prediction": y_pred})
if y_proba is not None:
    out_df["fraud_score"] = y_proba
out_df.to_csv(out_path, index=False)

if y_test is None:
    print("Predictions completed. No target column in test set to evaluate metrics.")
else:
    print("✅ Evaluation Metrics:")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print(classification_report(y_test, y_pred))

print(f"💾 Predictions saved to {out_path}")
