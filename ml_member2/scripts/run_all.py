"""
run_all.py — Master Pipeline Script
=====================================
Runs all steps in correct order. Single command for the full pipeline.

Usage: python scripts/run_all.py
"""
import subprocess, sys, os, time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR    = os.path.dirname(SCRIPTS_DIR)

steps = [
    ("Step 1: Data Pipeline",           "step1_data_pipeline.py"),
    ("Step 2: XGBoost Tuning",          "step2_xgboost_tuning.py"),
    ("Step 3: Learning Curves",         "step3_learning_curves.py"),
    ("Step 5: Train Final Model",       "step5_train_final_model.py"),
    ("Step 4: Sobol Analysis",          "step4_sobol.py"),
    ("Step 6: Sobol Validation",        "step6_sobol_validation.py"),
    ("Step 7: Joint Evaluation",        "step7_joint_evaluation.py"),
    ("Unit Tests: predict_exposure",    "test_predict_exposure.py"),
    ("Step 8: Generate PDF Report",     "step8_generate_report.py"),
]

print("=" * 60)
print("ML MEMBER 2 — FULL PIPELINE")
print("=" * 60)
print(f"Working directory: {BASE_DIR}")
print(f"Python: {sys.executable}\n")

t0 = time.time()
failed = []

for name, script in steps:
    print(f"\n{'─'*60}")
    print(f"▶ {name}")
    print(f"  Running: {script}")
    print(f"{'─'*60}")
    
    script_path = os.path.join(SCRIPTS_DIR, script)
    result = subprocess.run(
        [sys.executable, script_path],
        cwd=SCRIPTS_DIR,
        capture_output=False,
    )
    
    if result.returncode != 0:
        print(f"  ⚠ {name} exited with code {result.returncode}")
        failed.append(name)
    else:
        print(f"  ✓ {name} completed successfully")

elapsed = time.time() - t0
print(f"\n{'='*60}")
print(f"PIPELINE COMPLETE — {elapsed:.1f}s total")
if failed:
    print(f"  ⚠ Steps with warnings/errors: {failed}")
else:
    print(f"  ✓ All steps passed")
print(f"{'='*60}")
