"""
predict_exposure.py — Web Handoff: Surrogate Prediction Function
=================================================================
Loads surrogate_model.joblib and provides predict_exposure().
Input validation, range checking, ln-transform handled internally.
Scalar inputs only; returns T in days.

NOTE: 3D heatmaps come from PDE spatial outputs, NOT from this surrogate.
      This surrogate predicts T (scalar days above Cref) only.
"""
import os, json
import numpy as np
import joblib

# ── Load model ─────────────────────────────────────────────────────────
_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_MODEL_PATH = os.path.join(_MODEL_DIR, "surrogate_model.joblib")

_pipeline = None


def _load_pipeline():
    global _pipeline
    if _pipeline is None:
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found: {_MODEL_PATH}\n"
                "Run the training pipeline first (python scripts/run_all.py)."
            )
        _pipeline = joblib.load(_MODEL_PATH)
    return _pipeline


# ── Parameter ranges for validation ───────────────────────────────────
PARAM_RANGES = {
    "a":      (8.16,    10.70),
    "D":      (4.6224,  13.8672),
    "P_ant":  (10.7136, 33.8688),
    "P_post": (0.108,   0.210816),
    "rho":    (0.10,    0.45),
    "q":      (-0.40,   0.40),
}

FEATURE_ORDER = ["a", "D", "P_ant", "P_post", "rho", "q"]


def predict_exposure(a: float, D: float, P_ant: float, P_post: float,
                     rho: float, q: float) -> float:
    """
    Predict T (days above Cref=0.12 µg/mL) after one 500 µg ranibizumab
    injection over a 480-day horizon.

    Parameters
    ----------
    a      : float — Eye axial half-length in mm (8.16–10.70, uniform)
    D      : float — Diffusion coefficient in mm²/day (4.6224–13.8672, log-uniform)
    P_ant  : float — Anterior permeability in mm/day (10.7136–33.8688, log-uniform)
    P_post : float — Posterior permeability in mm/day (0.108–0.210816, log-uniform)
    rho    : float — Fraction parameter (0.10–0.45, uniform)
    q      : float — Geometry shift (−0.40–0.40, uniform)

    Returns
    -------
    T : float — Predicted exposure duration in days (≥ 0), rounded to 2 d.p.

    Raises
    ------
    ValueError : If any input is outside the valid training range.
    TypeError  : If any input is not a scalar number.

    Notes
    -----
    - Log-transform of D, P_ant, P_post is applied internally by the pipeline.
    - Target inverse: T = max(0, exp(ŷ) − 1) where ŷ is the pipeline output.
    - 3D spatial heatmaps require PDE spatial outputs (not from this surrogate).
    """
    # ── Validate types ─────────────────────────────────────────────────
    inputs = {"a": a, "D": D, "P_ant": P_ant, "P_post": P_post,
              "rho": rho, "q": q}
    for name, val in inputs.items():
        if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
            raise TypeError(
                f"Input '{name}' must be a scalar number, got {type(val).__name__}"
            )
        val = float(val)
        inputs[name] = val
        if np.isnan(val) or np.isinf(val):
            raise ValueError(f"Input '{name}' must be finite, got {val}")

    # ── Validate ranges ───────────────────────────────────────────────
    for name, val in inputs.items():
        lo, hi = PARAM_RANGES[name]
        if val < lo or val > hi:
            raise ValueError(
                f"Input '{name}'={val} is outside training range [{lo}, {hi}]"
            )

    # ── Predict ────────────────────────────────────────────────────────
    pipe = _load_pipeline()
    X = np.array([[a, D, P_ant, P_post, rho, q]])
    y_hat = pipe.predict(X)
    T = max(0.0, float(np.expm1(y_hat[0])))
    return round(T, 2)


def predict_exposure_json(params: dict) -> dict:
    """
    JSON-friendly wrapper for web integration.

    Parameters
    ----------
    params : dict with keys {a, D, P_ant, P_post, rho, q}

    Returns
    -------
    dict with T_days, inputs, metadata.

    Example
    -------
    >>> predict_exposure_json({"a": 9.4, "D": 8.0, "P_ant": 20.0,
    ...                        "P_post": 0.15, "rho": 0.25, "q": 0.0})
    {"T_days": 142.35, "inputs": {...}, "unit": "days", ...}
    """
    T = predict_exposure(**params)
    return {
        "T_days": T,
        "inputs": params,
        "unit": "days",
        "C_ref_ug_ml": 0.12,
        "dose_ug": 500,
        "horizon_days": 480,
        "note": "3D heatmaps require PDE spatial outputs (not available from surrogate)"
    }


# ── Example & self-test ───────────────────────────────────────────────
if __name__ == "__main__":
    example = {
        "a": 9.4, "D": 8.0, "P_ant": 20.0,
        "P_post": 0.15, "rho": 0.25, "q": 0.0
    }
    print("predict_exposure.py — Surrogate Prediction Function")
    print("=" * 50)
    print(f"Inputs: {example}")
    result = predict_exposure_json(example)
    print(f"T = {result['T_days']} days")
    print(f"\nFull JSON response:")
    print(json.dumps(result, indent=2))
