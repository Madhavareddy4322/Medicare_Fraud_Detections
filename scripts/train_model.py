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
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import numpy as np

DATA_PATH = os.path.join(PROC_DIR, "train_preprocessed.csv")
TARGET_COL = "PotentialFraud"

print("📥 Loading preprocessed training data...")
data = pd.read_csv(DATA_PATH)
print("✅ Data loaded. Shape:", data.shape)

X = data.drop(columns=[TARGET_COL])
y = data[TARGET_COL].astype(int)

# just in case: fill any NaNs that slipped through
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set: {X_train.shape}, Validation set: {X_val.shape}")

model = RandomForestClassifier(
    n_estimators=300, max_depth=None, n_jobs=-1, random_state=42
)
print("Training RandomForest model...")
model.fit(X_train, y_train)

y_pred = model.predict(X_val)
print("✅ Validation Accuracy:", round(accuracy_score(y_val, y_pred), 4))
print(classification_report(y_val, y_pred))

MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model.pkl")
joblib.dump(model, MODEL_PATH)
print(f"💾 Model saved to {MODEL_PATH}")

