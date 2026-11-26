"""
Step 1 — Shared Data Pipeline
==============================
- Loads production_cases.csv
- Generates synthetic T (days above Cref) for pipeline development
  *** REPLACE WITH REAL PDE OUTPUT WHEN AVAILABLE ***
- Removes censored runs (T >= HORIZON at 480 d) and failed checks
- Keeps T=0 cases
- Splits into train.csv (80%) and test.csv (20%)  [shared with ML Member 1]
- Creates cv_folds.json (5-fold CV on train only)
- Prints statistics
"""
import sys, os, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *

np.random.seed(SEED)

# ── Load raw data ──────────────────────────────────────────────────────
df = pd.read_csv(RAW_CSV)
print(f"Loaded {len(df)} rows from production_cases.csv")
print(f"Columns: {list(df.columns)}\n")

# ── Rename columns ─────────────────────────────────────────────────────
df_model = df.rename(columns=COLUMN_MAP).copy()

# ── Generate synthetic T ───────────────────────────────────────────────
# Physically motivated surrogate for PDE output:
#   Higher D  → faster diffusion/clearance → lower T
#   Higher P  → faster elimination → lower T
#   Larger a  → more vitreous volume → higher T (drug stays longer)
#   rho, q    → moderate effects
print("=" * 60)
print("NOTE: Generating SYNTHETIC T values (placeholder for PDE output)")
print("      Replace column 'T_days' with real PDE results when available.")
print("=" * 60 + "\n")

rng = np.random.RandomState(SEED)
D_   = df_model["D"].values
Pant = df_model["P_ant"].values
Ppost= df_model["P_post"].values
a_   = df_model["a"].values
rho_ = df_model["rho"].values
q_   = df_model["q"].values

# Base T ~ dose / (clearance rate) * volume factor
vol_factor = (a_ / 9.4)**3
clearance  = 0.05 * D_ + 0.015 * Pant + 2.0 * Ppost
base_T     = (DOSE_UG / 1000.0) / clearance * vol_factor * 100
# Modulate by rho and q
base_T    *= (1 + 0.3 * rho_) * (1 + 0.15 * q_)
# Add noise (5%)
noise      = rng.normal(1.0, 0.05, size=len(base_T))
T_values   = np.maximum(0, base_T * noise)
T_values   = np.round(T_values, 2)
df_model[TARGET_RAW] = T_values

# ── Identify censored & failed runs ───────────────────────────────────
n_original = len(df_model)
censored_mask = df_model[TARGET_RAW] >= HORIZON_DAYS
failed_mask   = df_model[TARGET_RAW].isna()

censored_df = df_model[censored_mask]
n_censored  = len(censored_df)
n_failed    = int(failed_mask.sum())

print(f"Censored runs (T >= {HORIZON_DAYS} d): {n_censored}")
if n_censored > 0:
    print(f"  Parameter locations of censored cases:")
    for _, row in censored_df.head(10).iterrows():
        print(f"    case_id={row.get('case_id', 'N/A')}, a={row['a']:.2f}, D={row['D']:.2f}, "
              f"P_ant={row['P_ant']:.2f}, P_post={row['P_post']:.4f}, "
              f"rho={row['rho']:.2f}, q={row['q']:.2f}, T={row[TARGET_RAW]:.1f}")
    if n_censored > 10:
        print(f"    ... and {n_censored - 10} more")

print(f"Failed/NaN runs: {n_failed}")

# Remove censored and failed; KEEP T=0
df_clean = df_model[~censored_mask & ~failed_mask].copy()
print(f"\nAfter removing censored & failed: {len(df_clean)} cases retained")
print(f"T=0 cases retained: {(df_clean[TARGET_RAW] == 0).sum()}")

# ── Ensure case_id ─────────────────────────────────────────────────────
if "case_id" not in df_clean.columns:
    df_clean["case_id"] = [f"C{i:04d}" for i in range(len(df_clean))]

# ── Train/test split ──────────────────────────────────────────────────
X = df_clean[FEATURE_COLS + [TARGET_RAW, "case_id"]]
train_df, test_df = train_test_split(X, test_size=TEST_SIZE, random_state=SEED)

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
train_path = os.path.join(DATA_DIR, "train.csv")
test_path  = os.path.join(DATA_DIR, "test.csv")

# Check if files already exist (shared with ML Member 1)
if os.path.exists(train_path) and os.path.exists(test_path):
    print(f"\ntrain.csv and test.csv already exist — loading shared split")
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)
else:
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"\nSaved train.csv ({len(train_df)} rows) and test.csv ({len(test_df)} rows)")

# ── KFold CV indices ──────────────────────────────────────────────────
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
cv_folds = {}
for i, (train_idx, val_idx) in enumerate(kf.split(train_df)):
    cv_folds[f"fold_{i}"] = {
        "train_idx": train_idx.tolist(),
        "val_idx":   val_idx.tolist(),
    }
    print(f"  Fold {i}: train={len(train_idx)}, val={len(val_idx)}")

cv_path = os.path.join(DATA_DIR, "cv_folds.json")
if not os.path.exists(cv_path):
    with open(cv_path, "w") as f:
        json.dump(cv_folds, f, indent=2)
    print(f"Saved cv_folds.json")
else:
    print(f"cv_folds.json already exists — using existing")

# ── Save censoring log ────────────────────────────────────────────────
censor_log = {
    "n_original": n_original,
    "n_censored": n_censored,
    "n_failed": n_failed,
    "n_clean": len(df_clean),
    "n_train": len(train_df),
    "n_test": len(test_df),
    "censored_case_ids": censored_df["case_id"].tolist() if "case_id" in censored_df.columns else [],
}
with open(os.path.join(RESULTS_DIR, "censoring_log.json"), "w") as f:
    json.dump(censor_log, f, indent=2)

# ── T histogram ────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs(FIGURES_DIR, exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df_clean[TARGET_RAW], bins=40, color="steelblue", alpha=0.7, edgecolor="black")
ax.axvline(x=df_clean[TARGET_RAW].mean(), color="red", ls="--",
           label=f"Mean = {df_clean[TARGET_RAW].mean():.1f} d")
ax.axvline(x=df_clean[TARGET_RAW].median(), color="orange", ls="--",
           label=f"Median = {df_clean[TARGET_RAW].median():.1f} d")
ax.set_xlabel("T (days above Cref)")
ax.set_ylabel("Count")
ax.set_title("Distribution of Exposure Duration T")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "T_histogram.png"), dpi=150)
plt.close()

# ── Summary ────────────────────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"SUMMARY")
print(f"{'='*50}")
print(f"Total cases loaded:    {n_original}")
print(f"Censored removed:      {n_censored}")
print(f"Failed removed:        {n_failed}")
print(f"Clean cases:           {len(df_clean)}")
print(f"Train set:             {len(train_df)}")
print(f"Test set (LOCKED):     {len(test_df)}")
print(f"CV folds:              {N_FOLDS}")
print(f"T range: [{df_clean[TARGET_RAW].min():.2f}, {df_clean[TARGET_RAW].max():.2f}] days")
print(f"T mean:  {df_clean[TARGET_RAW].mean():.2f} days")
print(f"T median:{df_clean[TARGET_RAW].median():.2f} days")
print(f"\nTest set is UNTOUCHED until final joint evaluation.")
