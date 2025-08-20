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

import subprocess, sys

def run_py(script):
    print(f"\n🔄 Running {script} ...")
    cmd = [sys.executable, os.path.join(BASE_DIR, "scripts", script)]
    subprocess.run(cmd, check=True)

# 1) preprocess → 2) train → 3) evaluate
run_py("data_preprocessing.py")
run_py("train_model.py")
run_py("evaluate_model.py")
