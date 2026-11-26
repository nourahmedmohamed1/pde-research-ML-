# ML Member 2 — Surrogate Model Pipeline

## Project

Surrogate predicting **T** (days above Cref = 0.12 µg/mL after one 500 µg ranibizumab injection; horizon 480 d) from 6 biophysical inputs using XGBoost.

## Quick Start

```bash
# One command for the full pipeline:
python scripts/run_all.py
```

This runs all steps in order: data pipeline → XGBoost tuning → learning curves → model export → Sobol analysis → validation → joint evaluation → unit tests → PDF report.

## Column Mapping

| Raw CSV Column   | Model Name | Description                | Distribution |
|------------------|------------|----------------------------|--------------|
| `a_mm`           | `a`        | Eye axial half-length [mm] | Uniform      |
| `D_mm2_day`      | `D`        | Diffusion coeff [mm²/day]  | Log-uniform  |
| `P_ant_mm_day`   | `P_ant`    | Anterior perm [mm/day]     | Log-uniform  |
| `P_post_mm_day`  | `P_post`   | Posterior perm [mm/day]    | Log-uniform  |
| `rho`            | `rho`      | Fraction parameter [-]     | Uniform      |
| `q`              | `q`        | Geometry shift [-]         | Uniform      |

## Folder Structure

```
ml_member2/
├── scripts/
│   ├── config.py                  # Central configuration & column mapping
│   ├── step1_data_pipeline.py     # Data loading, censoring, split, CV
│   ├── step2_xgboost_tuning.py    # 30-config random search, 5-fold CV
│   ├── step3_learning_curves.py   # 10%-100% learning curves
│   ├── step4_sobol.py             # Sobol SA (N=1024, convergence check)
│   ├── step5_train_final_model.py # Train on full 80%, export joblib
│   ├── step6_sobol_validation.py  # Validate vs 50 PDE runs (pending)
│   ├── step7_joint_evaluation.py  # Compare Ridge/GPR/XGB, test eval
│   ├── step8_generate_report.py   # Generate PDF report
│   ├── test_predict_exposure.py   # Unit tests for prediction function
│   └── run_all.py                 # Master pipeline script
├── data/
│   ├── train.csv                  # 80% training data
│   ├── test.csv                   # 20% test data (locked)
│   └── cv_folds.json              # 5-fold CV indices
├── results/
│   ├── xgboost_tuning_results.csv
│   ├── best_xgb_config.json
│   ├── learning_curves.csv
│   ├── convergence_analysis.json
│   ├── sobol_indices.json
│   ├── sobol_convergence.csv
│   ├── cv_comparison.csv
│   ├── test_evaluation.json
│   └── censoring_log.json
├── figures/                       # All generated plots (.png)
├── models/
│   └── surrogate_model.joblib     # Full sklearn pipeline
├── predict_exposure.py            # Web handoff prediction function
├── ML_Member2_Report.pdf          # Generated report
└── README.md                      # This file
```

## Web Handoff

```python
from predict_exposure import predict_exposure

T = predict_exposure(a=9.4, D=8.0, P_ant=20.0, P_post=0.15, rho=0.25, q=0.0)
print(f"T = {T} days")
```

The function validates input types and ranges, applies ln-transforms internally, and clips output to ≥ 0.

**Note:** 3D heatmaps come from PDE spatial outputs, not this surrogate.

## Member 1 Integration

Place `member1_cv_results.csv` (columns: `model`, `fold`, `MAE_days`) in `data/` and re-run step 7:
```bash
python scripts/step7_joint_evaluation.py
```

## Sobol Validation

When the 50-case PDE validation CSV is available:
```bash
python scripts/step6_sobol_validation.py path/to/validation.csv
```

## Requirements

- Python 3.9+
- scikit-learn, xgboost, SALib, reportlab, matplotlib, numpy, pandas, joblib

## Seed

`random_state=42` / `np.random.seed(42)` used in every stochastic operation.
