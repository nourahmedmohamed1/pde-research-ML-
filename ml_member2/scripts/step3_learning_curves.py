"""
Step 3 — Learning Curves
==========================
Training sizes from 10% to 100% (development set only), CV MAE vs size.
Uses best XGBoost config from step 2.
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

# ── Load data & best config ───────────────────────────────────────────
train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
with open(os.path.join(DATA_DIR, "cv_folds.json")) as f:
    cv_folds = json.load(f)
with open(os.path.join(RESULTS_DIR, "best_xgb_config.json")) as f:
    best_cfg = json.load(f)

X_train = train_df[FEATURE_COLS].values
y_train = train_df[TARGET_RAW].values

def target_transform(T):
    return np.log1p(T)
def target_inverse(y_hat):
    return np.maximum(0, np.expm1(y_hat))

y_transformed = target_transform(y_train)

cv_splits = []
for fold_key in sorted(cv_folds.keys()):
    cv_splits.append((cv_folds[fold_key]["train_idx"], cv_folds[fold_key]["val_idx"]))

# ── Learning curve sizes: 10% to 100% ─────────────────────────────────
fractions = np.arange(0.1, 1.05, 0.1)

results = []
print(f"Computing learning curves (best XGBoost: depth={best_cfg['max_depth']}, "
      f"n_est={best_cfg['n_estimators']}, lr={best_cfg['learning_rate']})...\n")

for frac in fractions:
    fold_maes = []
    n_samples_used = 0
    for fold_i, (tr_idx, va_idx) in enumerate(cv_splits):
        rng_fold = np.random.RandomState(SEED + fold_i)
        n_use = max(10, int(len(tr_idx) * frac))
        sub_idx = rng_fold.choice(tr_idx, size=n_use, replace=False)
        n_samples_used = n_use

        pipe = make_xgb_pipeline(
            max_depth=best_cfg["max_depth"],
            n_estimators=best_cfg["n_estimators"],
            learning_rate=best_cfg["learning_rate"],
            seed=SEED,
        )

        pipe.fit(X_train[sub_idx], y_transformed[sub_idx])
        y_pred = target_inverse(pipe.predict(X_train[va_idx]))
        mae = np.mean(np.abs(y_pred - y_train[va_idx]))
        fold_maes.append(mae)

    mean_mae = np.mean(fold_maes)
    std_mae  = np.std(fold_maes)

    results.append({
        "fraction": round(float(frac), 2),
        "n_train_samples": n_samples_used,
        "mean_MAE_days": round(mean_mae, 4),
        "std_MAE_days": round(std_mae, 4),
    })
    print(f"  {frac*100:5.0f}% ({n_samples_used:4d} samples): "
          f"MAE = {mean_mae:.4f} ± {std_mae:.4f} days")

# ── Save results ───────────────────────────────────────────────────────
lc_df = pd.DataFrame(results)
lc_df.to_csv(os.path.join(RESULTS_DIR, "learning_curves.csv"), index=False)

# ── Plot ───────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.errorbar(lc_df["n_train_samples"], lc_df["mean_MAE_days"],
            yerr=lc_df["std_MAE_days"], marker="o", capsize=4,
            color="steelblue", linewidth=2, markersize=6)
ax.set_xlabel("Number of Training Samples")
ax.set_ylabel("CV MAE (days)")
ax.set_title("Learning Curve — Best XGBoost")
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "learning_curves.png"), dpi=150)
plt.close()

# ── Convergence analysis ──────────────────────────────────────────────
last_3_mae = lc_df["mean_MAE_days"].values[-3:]
relative_change = abs(last_3_mae[-1] - last_3_mae[0]) / last_3_mae[0] * 100

convergence_info = {
    "last_3_fractions": [0.8, 0.9, 1.0],
    "last_3_mae": last_3_mae.tolist(),
    "relative_change_pct": round(relative_change, 2),
    "converged": bool(relative_change < 5.0),
    "conclusion": ""
}

if relative_change < 5.0:
    convergence_info["conclusion"] = (
        f"The learning curve has converged: the relative change in MAE over "
        f"the last 30% of data is only {relative_change:.1f}%. "
        f"The current dataset size is sufficient for the XGBoost surrogate."
    )
else:
    convergence_info["conclusion"] = (
        f"The learning curve has NOT fully converged: relative change over "
        f"the last 30% is {relative_change:.1f}%. More training data may "
        f"improve performance."
    )

with open(os.path.join(RESULTS_DIR, "convergence_analysis.json"), "w") as f:
    json.dump(convergence_info, f, indent=2)

print(f"\nConvergence: {convergence_info['conclusion']}")
print("Saved learning_curves.csv, learning_curves.png, convergence_analysis.json")
