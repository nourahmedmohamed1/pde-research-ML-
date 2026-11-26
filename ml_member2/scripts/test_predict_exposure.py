"""
Unit tests for predict_exposure.py
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from predict_exposure import predict_exposure, predict_exposure_json, PARAM_RANGES


def test_valid_prediction():
    """Test with valid mid-range inputs."""
    T = predict_exposure(a=9.4, D=8.0, P_ant=20.0, P_post=0.15, rho=0.25, q=0.0)
    assert isinstance(T, float), f"Expected float, got {type(T)}"
    assert T >= 0, f"T must be non-negative, got {T}"
    print(f"  PASS: valid prediction -> T = {T} days")


def test_non_negative():
    """T should always be >= 0 for any valid input."""
    rng = np.random.RandomState(42)
    for _ in range(20):
        a = rng.uniform(*PARAM_RANGES["a"])
        D = rng.uniform(*PARAM_RANGES["D"])
        P_ant = rng.uniform(*PARAM_RANGES["P_ant"])
        P_post = rng.uniform(*PARAM_RANGES["P_post"])
        rho = rng.uniform(*PARAM_RANGES["rho"])
        q = rng.uniform(*PARAM_RANGES["q"])
        T = predict_exposure(a, D, P_ant, P_post, rho, q)
        assert T >= 0, f"Got negative T={T}"
    print("  PASS: non-negative outputs for 20 random valid inputs")


def test_out_of_range():
    """Should raise ValueError for out-of-range inputs."""
    try:
        predict_exposure(a=5.0, D=8.0, P_ant=20.0, P_post=0.15, rho=0.25, q=0.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        print("  PASS: ValueError for out-of-range a")


def test_invalid_type():
    """Should raise TypeError for non-scalar inputs."""
    try:
        predict_exposure(a="hello", D=8.0, P_ant=20.0, P_post=0.15, rho=0.25, q=0.0)
        assert False, "Should have raised TypeError"
    except TypeError:
        print("  PASS: TypeError for non-scalar input")


def test_nan_input():
    """Should raise ValueError for NaN inputs."""
    try:
        predict_exposure(a=float("nan"), D=8.0, P_ant=20.0, P_post=0.15, rho=0.25, q=0.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        print("  PASS: ValueError for NaN input")


def test_inf_input():
    """Should raise ValueError for Inf inputs."""
    try:
        predict_exposure(a=float("inf"), D=8.0, P_ant=20.0, P_post=0.15, rho=0.25, q=0.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        print("  PASS: ValueError for Inf input")


def test_json_wrapper():
    """Test JSON-friendly wrapper."""
    result = predict_exposure_json({
        "a": 9.4, "D": 8.0, "P_ant": 20.0,
        "P_post": 0.15, "rho": 0.25, "q": 0.0
    })
    assert "T_days" in result
    assert result["C_ref_ug_ml"] == 0.12
    assert result["dose_ug"] == 500
    assert result["horizon_days"] == 480
    print(f"  PASS: JSON wrapper -> T = {result['T_days']} days")


def test_boundary_values():
    """Test at parameter boundaries (corners of the input space)."""
    # Lower bounds
    T_lo = predict_exposure(
        a=8.16, D=4.6224, P_ant=10.7136, P_post=0.108, rho=0.10, q=-0.40
    )
    # Upper bounds
    T_hi = predict_exposure(
        a=10.70, D=13.8672, P_ant=33.8688, P_post=0.210816, rho=0.45, q=0.40
    )
    assert T_lo >= 0 and T_hi >= 0
    print(f"  PASS: boundary predictions -> T_lo={T_lo} d, T_hi={T_hi} d")


def test_deterministic():
    """Same input should always give same output."""
    T1 = predict_exposure(a=9.4, D=8.0, P_ant=20.0, P_post=0.15, rho=0.25, q=0.0)
    T2 = predict_exposure(a=9.4, D=8.0, P_ant=20.0, P_post=0.15, rho=0.25, q=0.0)
    assert T1 == T2, f"Non-deterministic: {T1} != {T2}"
    print("  PASS: deterministic predictions")


if __name__ == "__main__":
    print("Running predict_exposure unit tests...\n")
    test_valid_prediction()
    test_non_negative()
    test_out_of_range()
    test_invalid_type()
    test_nan_input()
    test_inf_input()
    test_json_wrapper()
    test_boundary_values()
    test_deterministic()
    print("\nAll tests passed! ✓")
