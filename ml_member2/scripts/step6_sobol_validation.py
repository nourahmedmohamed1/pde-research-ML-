"""
Step 6 — Sobol Validation Script
==================================
Validates surrogate predictions against 50 extra PDE runs.
Expects a CSV file with columns: a, D, P_ant, P_post, rho, q, T_days_pde
(file to be supplied later; include boundary cases)

Usage: python step6_sobol_validation.py [path_to_validation.csv]
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *


def validate_sobol(validation_csv_path: str, model_path: str = None):
    """
    Compare surrogate predictions to PDE results for extra validation cases.
    Reports MAE, max error, boundary-case accuracy.
    """
    if model_path is None:
        model_path = os.path.join(MODELS_DIR, "surrogate_model.joblib")

    if not os.path.exists(validation_csv_path):
        print(f"Validation file not found: {validation_csv_path}")
        print("STATUS: PENDING — supply the validation CSV later.")
        result = {"status": "pending", "message": "Validation CSV not yet provided"}
        with open(os.path.join(RESULTS_DIR, "sobol_validation_results.json"), "w") as f:
            json.dump(result, f, indent=2)
        return result

    pipe = joblib.load(model_path)
    val_df = pd.read_csv(validation_csv_path)

    required_cols = FEATURE_COLS + ["T_days_pde"]
    for col in required_cols:
        if col not in val_df.columns:
            raise ValueError(f"Missing required column: {col}")

    X_val = val_df[FEATURE_COLS].values
    T_pde = val_df["T_days_pde"].values

    y_pred_trans = pipe.predict(X_val)
    T_pred = np.maximum(0, np.expm1(y_pred_trans))

    errors = np.abs(T_pred - T_pde)

    results = {
        "status": "completed",
        "n_cases": len(val_df),
        "MAE_days": round(float(np.mean(errors)), 4),
        "max_error_days": round(float(np.max(errors)), 4),
        "RMSE_days": round(float(np.sqrt(np.mean(errors**2))), 4),
        "median_error_days": round(float(np.median(errors)), 4),
        "p95_error_days": round(float(np.percentile(errors, 95)), 4),
    }

    # Check boundary cases
    boundary_cases = []
    for i, row in val_df.iterrows():
        is_boundary = False
        for name in FEATURE_COLS:
            lo, hi = PARAM_RANGES[name][:2]
            if abs(row[name] - lo) / (hi - lo) < 0.01 or abs(row[name] - hi) / (hi - lo) < 0.01:
                is_boundary = True
                break
        if is_boundary:
            boundary_cases.append({
                "index": int(i),
                "inputs": {name: float(row[name]) for name in FEATURE_COLS},
                "T_pde": float(T_pde[i]),
                "T_pred": round(float(T_pred[i]), 2),
                "error": round(float(errors[i]), 4),
            })

    results["n_boundary_cases"] = len(boundary_cases)
    results["boundary_cases"] = boundary_cases

    out_path = os.path.join(RESULTS_DIR, "sobol_validation_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Validation results ({len(val_df)} cases):")
    print(f"  MAE:        {results['MAE_days']:.4f} days")
    print(f"  Max error:  {results['max_error_days']:.4f} days")
    print(f"  RMSE:       {results['RMSE_days']:.4f} days")
    print(f"  95th %ile:  {results['p95_error_days']:.4f} days")
    print(f"  Boundary cases: {len(boundary_cases)}")

    return results


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA_DIR, "sobol_validation_50.csv")
    validate_sobol(csv_path)
