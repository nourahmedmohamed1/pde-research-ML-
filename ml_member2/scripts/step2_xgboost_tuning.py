"""
Step 2 — XGBoost Hyperparameter Tuning
========================================
30 seeded random configs, 5-fold CV from cv_folds.json.
Transforms applied inside pipeline (no data leakage).
All errors reported in days (original scale).
Outputs: xgboost_tuning_results.csv, best_xgb_config.json, bar chart.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *

# ── Load data ──────────────────────────────────────────────────────────
train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
with open(os.path.join(DATA_DIR, "cv_folds.json")) as f:
    cv_folds = json.load(f)

X_train = train_df[FEATURE_COLS].values
y_train = train_df[TARGET_RAW].values

# Target transform: y = ln(1+T); inverse: T = max(0, exp(ŷ)-1)
def target_transform(T):
    return np.log1p(T)

def target_inverse(y_hat):
    return np.maximum(0, np.expm1(y_hat))

y_transformed = target_transform(y_train)

# ── CV fold indices from cv_folds.json ─────────────────────────────────
cv_splits = []
for fold_key in sorted(cv_folds.keys()):
    tr_idx = cv_folds[fold_key]["train_idx"]
    va_idx = cv_folds[fold_key]["val_idx"]
    cv_splits.append((tr_idx, va_idx))

# ── Random hyperparameter search (30 configs) ─────────────────────────
rng = np.random.RandomState(SEED)
N_CONFIGS = 30

configs = []
for i in range(N_CONFIGS):
    configs.append({
        "config_id": i,
        "max_depth":     int(rng.randint(2, 5)),          # 2, 3, or 4
        "n_estimators":  int(rng.randint(100, 501)),       # 100-500
        "learning_rate": float(np.round(rng.uniform(0.03, 0.10), 4)),
    })

print(f"Evaluating {N_CONFIGS} XGBoost configurations on {N_FOLDS}-fold CV...\n")
print(f"{'ID':>3s}  {'depth':>5s}  {'n_est':>5s}  {'lr':>6s}  {'MAE±std (days)':>18s}")
print("-" * 50)

results = []
for cfg in configs:
    fold_maes = []
    for fold_i, (tr_idx, va_idx) in enumerate(cv_splits):
        # Build pipeline per fold (StandardScaler fitted inside fold = no leakage)
        pipe = make_xgb_pipeline(
            max_depth=cfg["max_depth"],
            n_estimators=cfg["n_estimators"],
            learning_rate=cfg["learning_rate"],
            seed=SEED,
        )

        X_tr, y_tr = X_train[tr_idx], y_transformed[tr_idx]
        X_va, y_va_trans = X_train[va_idx], y_transformed[va_idx]
        y_va_orig = y_train[va_idx]

        pipe.fit(X_tr, y_tr)
        y_pred_trans = pipe.predict(X_va)
        y_pred = target_inverse(y_pred_trans)

        mae = np.mean(np.abs(y_pred - y_va_orig))
        fold_maes.append(mae)

    mean_mae = np.mean(fold_maes)
    std_mae  = np.std(fold_maes)

    results.append({
        "config_id":     cfg["config_id"],
        "max_depth":     cfg["max_depth"],
        "n_estimators":  cfg["n_estimators"],
        "learning_rate": cfg["learning_rate"],
        "mean_MAE_days": round(mean_mae, 4),
        "std_MAE_days":  round(std_mae, 4),
        "fold_0_MAE": round(fold_maes[0], 4),
        "fold_1_MAE": round(fold_maes[1], 4),
        "fold_2_MAE": round(fold_maes[2], 4),
        "fold_3_MAE": round(fold_maes[3], 4),
        "fold_4_MAE": round(fold_maes[4], 4),
    })
    print(f"{cfg['config_id']:3d}  {cfg['max_depth']:5d}  {cfg['n_estimators']:5d}  "
          f"{cfg['learning_rate']:.4f}  {mean_mae:.4f} ± {std_mae:.4f}")

# ── Save results ───────────────────────────────────────────────────────
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("mean_MAE_days").reset_index(drop=True)
results_df.to_csv(os.path.join(RESULTS_DIR, "xgboost_tuning_results.csv"), index=False)

# ── Report best ────────────────────────────────────────────────────────
best = results_df.iloc[0]
print(f"\n{'='*60}")
print(f"BEST CONFIG (config_id={int(best['config_id'])})")
print(f"  max_depth     = {int(best['max_depth'])}")
print(f"  n_estimators  = {int(best['n_estimators'])}")
print(f"  learning_rate = {best['learning_rate']}")
print(f"  CV MAE        = {best['mean_MAE_days']:.4f} ± {best['std_MAE_days']:.4f} days")
print(f"{'='*60}")

# ── Top-10 table ───────────────────────────────────────────────────────
print("\nTop 10 configurations:")
print(results_df.head(10)[["config_id","max_depth","n_estimators",
                            "learning_rate","mean_MAE_days","std_MAE_days"]].to_string(index=False))

# ── MAE bar chart ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
x = range(len(results_df))
ax.bar(x, results_df["mean_MAE_days"], yerr=results_df["std_MAE_days"],
       capsize=2, alpha=0.7, color="steelblue")
ax.set_xlabel("Configuration (sorted by MAE)")
ax.set_ylabel("CV MAE (days)")
ax.set_title("XGBoost Hyperparameter Search: 30 Configurations")
ax.axhline(y=float(best["mean_MAE_days"]), color="red", ls="--",
           label=f"Best: {best['mean_MAE_days']:.3f} d")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "xgboost_tuning_mae.png"), dpi=150)
plt.close()
print(f"\nSaved xgboost_tuning_mae.png")

# ── Save best config ──────────────────────────────────────────────────
best_config = {
    "config_id":     int(best["config_id"]),
    "max_depth":     int(best["max_depth"]),
    "n_estimators":  int(best["n_estimators"]),
    "learning_rate": float(best["learning_rate"]),
    "mean_MAE_days": float(best["mean_MAE_days"]),
    "std_MAE_days":  float(best["std_MAE_days"]),
}
with open(os.path.join(RESULTS_DIR, "best_xgb_config.json"), "w") as f:
    json.dump(best_config, f, indent=2)
print("Saved best_xgb_config.json")
