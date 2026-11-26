"""
ML Member 2 — Central Configuration
====================================
Column mapping, parameter ranges, transforms, and shared constants.
Seed=42 everywhere.
"""
import os

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")
RAW_CSV     = os.path.join(os.path.dirname(BASE_DIR), "production_cases.csv")

# ── Seed ───────────────────────────────────────────────────────────────
SEED = 42

# ── Column mapping  (raw CSV name -> short model name) ─────────────────
# The raw dataset uses descriptive column names with units.
# We map them to concise names used throughout the ML pipeline.
COLUMN_MAP = {
    "a_mm":          "a",        # Eye axial half-length [mm]
    "D_mm2_day":     "D",        # Diffusion coefficient [mm²/day]
    "P_ant_mm_day":  "P_ant",    # Anterior permeability [mm/day]
    "P_post_mm_day": "P_post",   # Posterior permeability [mm/day]
    "rho":           "rho",      # Fraction parameter [-]
    "q":             "q",        # Geometry shift [-]
}
# Reverse
COLUMN_MAP_INV = {v: k for k, v in COLUMN_MAP.items()}

FEATURE_COLS_RAW = list(COLUMN_MAP.keys())   # names in CSV
FEATURE_COLS     = list(COLUMN_MAP.values())  # short names used in model
TARGET_RAW       = "T_days"                   # name in processed data
TARGET_TRANSFORM = "ln_1_plus_T"              # transformed target col

# ── Input parameter ranges ─────────────────────────────────────────────
# (lo, hi, distribution)
PARAM_RANGES = {
    "a":     (8.16,     10.70,     "uniform"),
    "D":     (4.6224,   13.8672,   "log-uniform"),
    "P_ant": (10.7136,  33.8688,   "log-uniform"),
    "P_post":(0.108,    0.210816,  "log-uniform"),
    "rho":   (0.10,     0.45,      "uniform"),
    "q":     (-0.40,    0.40,      "uniform"),
}

# Log-transformed feature columns (for data pipeline)
LOG_FEATURES = ["D", "P_ant", "P_post"]

# ── Reference concentration & horizon ──────────────────────────────────
C_REF        = 0.12    # µg/mL
HORIZON_DAYS = 480
DOSE_UG      = 500

# ── Split / CV ─────────────────────────────────────────────────────────
TEST_SIZE    = 0.2
N_FOLDS      = 5


def make_xgb_pipeline(max_depth: int, n_estimators: int, learning_rate: float,
                      seed: int = SEED):
    """Build a self-contained sklearn Pipeline (ColumnTransformer + StandardScaler + XGBRegressor).
    Uses only built-in sklearn/numpy primitives so joblib artifacts load anywhere.
    """
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from xgboost import XGBRegressor

    log_indices = [FEATURE_COLS.index(f) for f in LOG_FEATURES]
    other_indices = [i for i in range(len(FEATURE_COLS)) if i not in log_indices]

    preprocessor = ColumnTransformer(
        transformers=[
            ("log", FunctionTransformer(np.log, validate=False), log_indices),
            ("pass", "passthrough", other_indices),
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("scaler", StandardScaler()),
        ("xgb", XGBRegressor(
            max_depth=int(max_depth),
            n_estimators=int(n_estimators),
            learning_rate=float(learning_rate),
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )),
    ])

