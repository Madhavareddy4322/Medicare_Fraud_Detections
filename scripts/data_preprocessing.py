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

# ... (paste the universal path header first)
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

TRAIN_RAW = os.path.join(DATA_DIR, "train.csv")
TEST_RAW  = os.path.join(DATA_DIR, "test.csv")

print("📥 Loading CSVs...")
train_df = pd.read_csv(TRAIN_RAW)
test_df  = pd.read_csv(TEST_RAW)
print(f"✅ Loaded. Shapes: {train_df.shape} (train), {test_df.shape} (test)")

# ensure target is present / normalized to 0/1
TARGET_COL = "PotentialFraud"
if TARGET_COL not in train_df.columns:
    print(f"⚠️ '{TARGET_COL}' not in train.csv. Creating demo labels (Yes/No)...")
    np.random.seed(42)
    train_df[TARGET_COL] = np.random.choice(["Yes","No"], size=len(train_df))

if TARGET_COL not in test_df.columns:
    print(f"⚠️ '{TARGET_COL}' not in test.csv. Creating demo labels (Yes/No)...")
    np.random.seed(43)
    test_df[TARGET_COL] = np.random.choice(["Yes","No"], size=len(test_df))

# split columns
categorical_cols = train_df.select_dtypes(include=["object"]).columns.tolist()
numeric_cols     = train_df.select_dtypes(include=[np.number]).columns.tolist()
if TARGET_COL in categorical_cols: categorical_cols.remove(TARGET_COL)
if TARGET_COL in numeric_cols:     numeric_cols.remove(TARGET_COL)

# drop fully-missing numeric column example if needed
for col in list(numeric_cols):
    if train_df[col].isna().all() and test_df[col].isna().all():
        print(f"⚠️ Dropping '{col}' (all values missing).")
        train_df.drop(columns=[col], inplace=True)
        test_df.drop(columns=[col], inplace=True)
        numeric_cols.remove(col)

# impute
num_imp = SimpleImputer(strategy="median")
cat_imp = SimpleImputer(strategy="most_frequent")
train_df[numeric_cols] = num_imp.fit_transform(train_df[numeric_cols])
test_df[numeric_cols]  = num_imp.transform(test_df[numeric_cols])
train_df[categorical_cols] = cat_imp.fit_transform(train_df[categorical_cols])
test_df[categorical_cols]  = cat_imp.transform(test_df[categorical_cols])

# encode categoricals consistently
encoders = {}
for col in categorical_cols + [TARGET_COL]:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col].astype(str))
    mapping = {cls: idx for idx, cls in enumerate(le.classes_)}
    test_df[col]  = test_df[col].astype(str).map(lambda x: mapping.get(x, -1))
    encoders[col] = mapping

# scale numeric
scaler = StandardScaler()
train_df[numeric_cols] = scaler.fit_transform(train_df[numeric_cols])
test_df[numeric_cols]  = scaler.transform(test_df[numeric_cols])

# save
TRAIN_PREP = os.path.join(PROC_DIR, "train_preprocessed.csv")
TEST_PREP  = os.path.join(PROC_DIR, "test_preprocessed.csv")
train_df.to_csv(TRAIN_PREP, index=False)
test_df.to_csv(TEST_PREP,  index=False)

print("✅ Preprocessing complete!")
print(f"💾 {TRAIN_PREP}")
print(f"💾 {TEST_PREP}")
