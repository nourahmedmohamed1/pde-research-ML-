"""
Step 4 — Sobol Sensitivity Analysis (SALib)
=============================================
Model-agnostic: loads any fitted pipeline (default best XGBoost).
Samples log-uniform inputs uniformly in ln-space.
N=1024, calc_second_order=False → (6+2)*1024 = 8,192 evaluations.
Convergence check at N=512, 1024, 2048.
Exports sobol_indices.json and bar charts.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from SALib.sample import saltelli
from SALib.analyze import sobol as sobol_analyze

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *

# ── Load fitted model ─────────────────────────────────────────────────
model_path = os.path.join(MODELS_DIR, "surrogate_model.joblib")
if not os.path.exists(model_path):
    print("ERROR: surrogate_model.joblib not found. Run step5_train_final_model.py first.")
    sys.exit(1)

pipeline = joblib.load(model_path)
print(f"Loaded pipeline from {model_path}")

# ── Define SALib problem ──────────────────────────────────────────────
# For log-uniform inputs: sample uniformly in ln-space, then exponentiate
problem = {
    "num_vars": 6,
    "names": FEATURE_COLS,
    "bounds": [],
}

for name in FEATURE_COLS:
    lo, hi, dist = PARAM_RANGES[name]
    if dist == "log-uniform":
        problem["bounds"].append([np.log(lo), np.log(hi)])
    else:
        problem["bounds"].append([lo, hi])

print(f"\nSALib problem definition:")
for i, name in enumerate(FEATURE_COLS):
    lo, hi, dist = PARAM_RANGES[name]
    blo, bhi = problem["bounds"][i]
    space = "ln-space" if dist == "log-uniform" else "original"
    print(f"  {name:6s}: [{blo:.4f}, {bhi:.4f}] ({space}, {dist})")


def predict_from_sample(X_sample):
    """
    Convert SALib sample (log-uniform params in ln-space) back to
    original space, then predict T using the pipeline.
    """
    X_orig = X_sample.copy()
    for i, name in enumerate(FEATURE_COLS):
        _, _, dist = PARAM_RANGES[name]
        if dist == "log-uniform":
            X_orig[:, i] = np.exp(X_orig[:, i])  # back to original space

    # Pipeline handles internal ln-transform and scaling
    y_pred_trans = pipeline.predict(X_orig)
    T_pred = np.maximum(0, np.expm1(y_pred_trans))
    return T_pred


# ── Convergence check at multiple N values ─────────────────────────────
convergence_results = []
N_values = [512, 1024, 2048]

for N in N_values:
    print(f"\n{'='*50}")
    print(f"Sobol analysis: N={N} → {N*(6+2):,} total evaluations")
    print(f"{'='*50}")

    X_sample = saltelli.sample(problem, N, calc_second_order=False)
    print(f"  Sample shape: {X_sample.shape}")

    Y = predict_from_sample(X_sample)
    print(f"  Y range: [{Y.min():.2f}, {Y.max():.2f}] days")

    Si = sobol_analyze.analyze(problem, Y, calc_second_order=False,
                                print_to_console=False)

    conv_entry = {"N": N, "n_evals": int(X_sample.shape[0])}
    for idx, name in enumerate(FEATURE_COLS):
        conv_entry[f"S1_{name}"] = round(float(Si["S1"][idx]), 4)
        conv_entry[f"ST_{name}"] = round(float(Si["ST"][idx]), 4)
        conv_entry[f"S1_conf_{name}"] = round(float(Si["S1_conf"][idx]), 4)
        conv_entry[f"ST_conf_{name}"] = round(float(Si["ST_conf"][idx]), 4)
        print(f"  {name:6s}: S1={Si['S1'][idx]:.4f} ± {Si['S1_conf'][idx]:.4f}, "
              f"ST={Si['ST'][idx]:.4f} ± {Si['ST_conf'][idx]:.4f}")

    convergence_results.append(conv_entry)

# Save convergence table
conv_df = pd.DataFrame(convergence_results)
conv_df.to_csv(os.path.join(RESULTS_DIR, "sobol_convergence.csv"), index=False)

# ── Main analysis at N=1024 ───────────────────────────────────────────
N_main = 1024
X_sample = saltelli.sample(problem, N_main, calc_second_order=False)
Y = predict_from_sample(X_sample)
Si = sobol_analyze.analyze(problem, Y, calc_second_order=False,
                            print_to_console=False)

# ── Export sobol_indices.json ──────────────────────────────────────────
sobol_output = {
    "N": N_main,
    "n_evaluations": int(X_sample.shape[0]),
    "calc_second_order": False,
    "names": FEATURE_COLS,
    "S1": [round(float(x), 6) for x in Si["S1"]],
    "S1_conf": [round(float(x), 6) for x in Si["S1_conf"]],
    "ST": [round(float(x), 6) for x in Si["ST"]],
    "ST_conf": [round(float(x), 6) for x in Si["ST_conf"]],
}

with open(os.path.join(RESULTS_DIR, "sobol_indices.json"), "w") as f:
    json.dump(sobol_output, f, indent=2)
print(f"\nSaved sobol_indices.json")

# ── S1/ST bar charts ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].barh(FEATURE_COLS, Si["S1"], xerr=Si["S1_conf"],
             color="steelblue", alpha=0.8, capsize=3)
axes[0].set_xlabel("First-order Sobol Index (S1)")
axes[0].set_title("First-order Sensitivity Indices")
axes[0].set_xlim(left=0)
axes[0].grid(axis="x", alpha=0.3)

axes[1].barh(FEATURE_COLS, Si["ST"], xerr=Si["ST_conf"],
             color="darkorange", alpha=0.8, capsize=3)
axes[1].set_xlabel("Total-order Sobol Index (ST)")
axes[1].set_title("Total-order Sensitivity Indices")
axes[1].set_xlim(left=0)
axes[1].grid(axis="x", alpha=0.3)

plt.suptitle("Sobol Sensitivity Analysis (N=1024)", fontsize=13)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "sobol_indices.png"), dpi=150)
plt.close()

# ── Convergence plot ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name in FEATURE_COLS:
    s1_vals = [r[f"S1_{name}"] for r in convergence_results]
    st_vals = [r[f"ST_{name}"] for r in convergence_results]
    axes[0].plot(N_values, s1_vals, "o-", label=name, linewidth=1.5)
    axes[1].plot(N_values, st_vals, "o-", label=name, linewidth=1.5)

axes[0].set_xlabel("N (Sobol sample size)")
axes[0].set_ylabel("S1")
axes[0].set_title("S1 Convergence")
axes[0].legend(fontsize=8)
axes[0].grid(True, alpha=0.3)
axes[0].set_xscale("log", base=2)

axes[1].set_xlabel("N (Sobol sample size)")
axes[1].set_ylabel("ST")
axes[1].set_title("ST Convergence")
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3)
axes[1].set_xscale("log", base=2)

plt.suptitle("Sobol Index Convergence", fontsize=13)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "sobol_convergence.png"), dpi=150)
plt.close()

print("Saved sobol_indices.png, sobol_convergence.png")
