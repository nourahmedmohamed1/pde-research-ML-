"""
Step 5 — Train & Export Final XGBoost Model
=============================================
Trains on full training set with best config.
Saves surrogate_model.joblib (full pipeline: LogTransform → Scaler → XGBoost).
Must run BEFORE step4 (Sobol) which loads the trained model.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *

# ── Load ───────────────────────────────────────────────────────────────
train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
with open(os.path.join(RESULTS_DIR, "best_xgb_config.json")) as f:
    best_cfg = json.load(f)

X_train = train_df[FEATURE_COLS].values
y_train = train_df[TARGET_RAW].values
y_transformed = np.log1p(y_train)

# ── Train final pipeline on full 80% ──────────────────────────────────
pipe = make_xgb_pipeline(
    max_depth=best_cfg["max_depth"],
    n_estimators=best_cfg["n_estimators"],
    learning_rate=best_cfg["learning_rate"],
    seed=SEED,
)

print(f"Training final model on {len(X_train)} samples...")
print(f"Config: depth={best_cfg['max_depth']}, n_est={best_cfg['n_estimators']}, "
      f"lr={best_cfg['learning_rate']}")

pipe.fit(X_train, y_transformed)

# ── Save ───────────────────────────────────────────────────────────────
os.makedirs(MODELS_DIR, exist_ok=True)
model_path = os.path.join(MODELS_DIR, "surrogate_model.joblib")
joblib.dump(pipe, model_path)
print(f"Saved {model_path}")

# ── Sanity check on training data ─────────────────────────────────────
y_pred_trans = pipe.predict(X_train)
y_pred = np.maximum(0, np.expm1(y_pred_trans))
train_mae = np.mean(np.abs(y_pred - y_train))
ss_res = np.sum((y_pred - y_train)**2)
ss_tot = np.sum((y_train - np.mean(y_train))**2)
r2 = 1 - ss_res / ss_tot
print(f"Train MAE (sanity check): {train_mae:.4f} days")
print(f"Train R²: {r2:.4f}")
