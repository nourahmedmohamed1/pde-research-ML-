"""
Step 7 — Joint Evaluation Function
====================================
Compare CV MAE of Ridge, GPR (from Member 1) and XGBoost (this member).
Pick the lowest; retrain on full 80%; evaluate ONCE on locked test set.
Targets: MAE ≤ 1 d, 95th-percentile abs error ≤ 3 d.
If Member 1's file is missing, marks it "Pending" and doesn't fail.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *


def target_transform(T):
    return np.log1p(T)
def target_inverse(y_hat):
    return np.maximum(0, np.expm1(y_hat))


# ── Load data ──────────────────────────────────────────────────────────
train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test_df  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

X_train_all = train_df[FEATURE_COLS].values
y_train_all = train_df[TARGET_RAW].values

X_test = test_df[FEATURE_COLS].values
y_test = test_df[TARGET_RAW].values

# ── Collect CV results from all members ────────────────────────────────
cv_comparison = []

# XGBoost (this member)
xgb_results = pd.read_csv(os.path.join(RESULTS_DIR, "xgboost_tuning_results.csv"))
best_xgb = xgb_results.sort_values("mean_MAE_days").iloc[0]
cv_comparison.append({
    "model": "XGBoost",
    "member": "Member 2",
    "cv_MAE_days": float(best_xgb["mean_MAE_days"]),
    "cv_MAE_std":  float(best_xgb["std_MAE_days"]),
    "status": "Available",
})

# Member 1 results (Ridge, GPR) — expected CSV: model, fold, MAE_days
member1_path = os.path.join(DATA_DIR, "member1_cv_results.csv")
if os.path.exists(member1_path):
    m1_df = pd.read_csv(member1_path)
    for model_name in m1_df["model"].unique():
        model_rows = m1_df[m1_df["model"] == model_name]
        cv_comparison.append({
            "model": model_name,
            "member": "Member 1",
            "cv_MAE_days": float(model_rows["MAE_days"].mean()),
            "cv_MAE_std":  float(model_rows["MAE_days"].std()),
            "status": "Available",
        })
    print("Loaded Member 1 results from member1_cv_results.csv")
else:
    for model_name in ["Ridge", "GPR"]:
        cv_comparison.append({
            "model": model_name,
            "member": "Member 1",
            "cv_MAE_days": None,
            "cv_MAE_std":  None,
            "status": "Pending",
        })
    print("WARNING: member1_cv_results.csv not found — Member 1 results marked Pending")

# ── Compare ────────────────────────────────────────────────────────────
comp_df = pd.DataFrame(cv_comparison)
comp_df.to_csv(os.path.join(RESULTS_DIR, "cv_comparison.csv"), index=False)
print("\nCV Comparison:")
print(comp_df.to_string(index=False))

# Pick best available model
available = comp_df[comp_df["status"] == "Available"].copy()
best_model_row = available.loc[available["cv_MAE_days"].idxmin()]
best_model_name = best_model_row["model"]
print(f"\nBest model: {best_model_name} "
      f"(CV MAE = {best_model_row['cv_MAE_days']:.4f} days)")

# ── Retrain best on full 80% ──────────────────────────────────────────
y_train_trans = target_transform(y_train_all)

if best_model_name == "XGBoost":
    with open(os.path.join(RESULTS_DIR, "best_xgb_config.json")) as f:
        best_cfg = json.load(f)
    final_pipe = make_xgb_pipeline(
        max_depth=best_cfg["max_depth"],
        n_estimators=best_cfg["n_estimators"],
        learning_rate=best_cfg["learning_rate"],
        seed=SEED,
    )
else:
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from sklearn.linear_model import RidgeCV
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel

    other_indices = [i for i in range(len(FEATURE_COLS)) if i not in log_indices]
    preprocessor = ColumnTransformer([
        ("log", FunctionTransformer(np.log, validate=False), log_indices),
        ("pass", "passthrough", other_indices),
    ])
    if best_model_name == "Ridge":
        est = RidgeCV(alphas=np.logspace(-3, 3, 25))
    elif best_model_name == "GPR":
        kernel = C(1.0) * RBF(length_scale=np.ones(len(FEATURE_COLS))) + WhiteKernel(1e-3)
        est = GaussianProcessRegressor(kernel=kernel, random_state=SEED, normalize_y=True)
    else:
        raise ValueError(f"Unsupported winning model: {best_model_name}")
    final_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("scaler", StandardScaler()),
        ("model", est),
    ])

print(f"\nRetraining {best_model_name} on full training set "
      f"({len(X_train_all)} samples)...")
final_pipe.fit(X_train_all, y_train_trans)

# ── SINGLE TEST EVALUATION ─────────────────────────────────────────────
print(f"\n{'='*60}")
print("TEST SET EVALUATION (ONE-TIME, LOCKED)")
print(f"{'='*60}")

y_pred_trans = final_pipe.predict(X_test)
y_pred = target_inverse(y_pred_trans)

abs_errors = np.abs(y_pred - y_test)
mae  = float(np.mean(abs_errors))
rmse = float(np.sqrt(np.mean((y_pred - y_test)**2)))
ss_res = np.sum((y_pred - y_test)**2)
ss_tot = np.sum((y_test - np.mean(y_test))**2)
r2   = float(1 - ss_res / ss_tot)
p95  = float(np.percentile(abs_errors, 95))

test_results = {
    "model": best_model_name,
    "n_test": len(y_test),
    "MAE_days": round(mae, 4),
    "MAE_target": 1.0,
    "MAE_pass": bool(mae <= 1.0),
    "p95_abs_error_days": round(p95, 4),
    "p95_target": 3.0,
    "p95_pass": bool(p95 <= 3.0),
    "RMSE_days": round(rmse, 4),
    "R2": round(r2, 4),
    "mean_error_days": round(float(np.mean(y_pred - y_test)), 4),
    "max_abs_error_days": round(float(np.max(abs_errors)), 4),
    "member1_status": "Available" if os.path.exists(member1_path) else "Pending",
}

print(f"  MAE:          {mae:.4f} days  "
      f"{'PASS ✓' if mae <= 1.0 else 'FAIL ✗'} (target ≤ 1 d)")
print(f"  95th %ile:    {p95:.4f} days  "
      f"{'PASS ✓' if p95 <= 3.0 else 'FAIL ✗'} (target ≤ 3 d)")
print(f"  RMSE:         {rmse:.4f} days")
print(f"  R²:           {r2:.4f}")
print(f"  Max |error|:  {np.max(abs_errors):.4f} days")

with open(os.path.join(RESULTS_DIR, "test_evaluation.json"), "w") as f:
    json.dump(test_results, f, indent=2)

# ── Residual plots vs each of the 6 inputs ────────────────────────────
residuals = y_pred - y_test
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes_flat = axes.flatten()

for i, name in enumerate(FEATURE_COLS):
    ax = axes_flat[i]
    ax.scatter(X_test[:, i], residuals, alpha=0.5, s=20, color="steelblue")
    ax.axhline(y=0, color="red", ls="--", linewidth=1)
    ax.set_xlabel(name)
    ax.set_ylabel("Residual (days)")
    ax.set_title(f"Residuals vs {name}")
    ax.grid(True, alpha=0.3)

plt.suptitle(f"Test Set Residuals — {best_model_name}", fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "residuals_vs_inputs.png"), dpi=150)
plt.close()

# ── Predicted vs Actual scatter ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(y_test, y_pred, alpha=0.5, s=20, color="steelblue")
lims = [min(y_test.min(), y_pred.min()) * 0.9, max(y_test.max(), y_pred.max()) * 1.1]
ax.plot(lims, lims, "r--", linewidth=1, label="Perfect prediction")
ax.set_xlabel("Actual T (days)")
ax.set_ylabel("Predicted T (days)")
ax.set_title(f"Test Set: Predicted vs Actual — {best_model_name}")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "predicted_vs_actual.png"), dpi=150)
plt.close()

# ── Error histogram ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(abs_errors, bins=30, color="steelblue", alpha=0.7, edgecolor="black")
ax.axvline(x=mae, color="red", ls="--", label=f"MAE = {mae:.2f} d")
ax.axvline(x=p95, color="orange", ls="--", label=f"95th %ile = {p95:.2f} d")
ax.set_xlabel("Absolute Error (days)")
ax.set_ylabel("Count")
ax.set_title("Test Set Error Distribution")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "error_histogram.png"), dpi=150)
plt.close()

print("\nSaved: residuals_vs_inputs.png, predicted_vs_actual.png, error_histogram.png")
print("Saved: test_evaluation.json, cv_comparison.csv")
