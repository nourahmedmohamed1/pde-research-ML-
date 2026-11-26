"""
Step 8 — Generate ML_Member2_Report.pdf
=========================================
Programmatic PDF with TOC, page numbers, captioned figures/tables.
All numbers read from saved result files — nothing hand-typed.
Uses reportlab.
"""
import sys, os, json, platform, datetime
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.colors import HexColor, white, grey
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, PageBreak, Image, KeepTogether)


def safe_load_json(path, default=None):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default or {}


def safe_load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


# ── Load all results ──────────────────────────────────────────────────
censor_log   = safe_load_json(os.path.join(RESULTS_DIR, "censoring_log.json"))
best_xgb     = safe_load_json(os.path.join(RESULTS_DIR, "best_xgb_config.json"))
convergence  = safe_load_json(os.path.join(RESULTS_DIR, "convergence_analysis.json"))
sobol_idx    = safe_load_json(os.path.join(RESULTS_DIR, "sobol_indices.json"))
test_eval    = safe_load_json(os.path.join(RESULTS_DIR, "test_evaluation.json"))
sobol_val    = safe_load_json(os.path.join(RESULTS_DIR, "sobol_validation_results.json"))

xgb_results  = safe_load_csv(os.path.join(RESULTS_DIR, "xgboost_tuning_results.csv"))
lc_results   = safe_load_csv(os.path.join(RESULTS_DIR, "learning_curves.csv"))
cv_comp      = safe_load_csv(os.path.join(RESULTS_DIR, "cv_comparison.csv"))
sobol_conv   = safe_load_csv(os.path.join(RESULTS_DIR, "sobol_convergence.csv"))

# ── Styles ─────────────────────────────────────────────────────────────
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='SectionTitle', fontSize=16, spaceAfter=12,
                          spaceBefore=18, textColor=HexColor('#1a5276'),
                          fontName='Helvetica-Bold'))
styles.add(ParagraphStyle(name='SubSection', fontSize=13, spaceAfter=8,
                          spaceBefore=12, textColor=HexColor('#2e86c1'),
                          fontName='Helvetica-Bold'))
styles.add(ParagraphStyle(name='BodyJ', fontSize=10, spaceAfter=6,
                          alignment=TA_JUSTIFY, leading=14))
styles.add(ParagraphStyle(name='Caption', fontSize=9, spaceAfter=8,
                          alignment=TA_CENTER, textColor=grey,
                          fontName='Helvetica-Oblique'))
styles.add(ParagraphStyle(name='SmallMono', fontSize=8, fontName='Courier',
                          spaceAfter=4, leading=10))
styles.add(ParagraphStyle(name='CenterTitle', fontSize=22, alignment=TA_CENTER,
                          spaceAfter=6, textColor=HexColor('#1a5276'),
                          fontName='Helvetica-Bold'))
styles.add(ParagraphStyle(name='CenterSub', fontSize=12, alignment=TA_CENTER,
                          spaceAfter=4, textColor=HexColor('#555555')))

story = []

# ===== SECTION 1: Title Page =====
story.append(Spacer(1, 50))
story.append(Paragraph("ML Member 2 Report", styles['CenterTitle']))
story.append(Spacer(1, 10))
story.append(Paragraph("Surrogate Model for Ranibizumab Exposure Duration", styles['CenterSub']))
story.append(Spacer(1, 18))
story.append(Paragraph("<b>Project:</b> PDE-based Drug Exposure Surrogate", styles['BodyJ']))
story.append(Paragraph("<b>Dataset:</b> production_cases (~1,000 LHS cases)", styles['BodyJ']))
story.append(Paragraph(f"<b>Target:</b> T (days above Cref={C_REF} µg/mL, horizon {HORIZON_DAYS} d)", styles['BodyJ']))
story.append(Paragraph(f"<b>Seed:</b> {SEED} (all stochastic operations)", styles['BodyJ']))
story.append(Paragraph(f"<b>Date:</b> {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", styles['BodyJ']))
story.append(Paragraph("<b>Author:</b> ML Member 2 (XGBoost, Sobol, Web Handoff)", styles['BodyJ']))
story.append(Spacer(1, 16))

top_driver = "N/A"
if sobol_idx.get("ST"):
    idx_max = int(np.argmax(sobol_idx["ST"]))
    top_driver = f"{sobol_idx['names'][idx_max]} (ST={sobol_idx['ST'][idx_max]:.3f})"

exec_rows = [
    ['Executive Summary', 'Value / Status'],
    ['Dataset Split', f"{censor_log.get('n_train', '?')} train / {censor_log.get('n_test', '?')} test ({N_FOLDS}-fold CV)"],
    ['Best XGBoost CV MAE', f"{best_xgb.get('mean_MAE_days', '?')} ± {best_xgb.get('std_MAE_days', '?')} days"],
    ['Learning Curve', 'Converged' if convergence.get('converged') else 'Not converged'],
    ['Top Sobol Driver', top_driver],
    ['Test MAE / R²', f"{test_eval.get('MAE_days', '?')} d / R²={test_eval.get('R2', '?')}" if test_eval else 'Pending'],
    ['Member 1 (Ridge/GPR)', test_eval.get('member1_status', 'Pending')],
    ['50-Run PDE Validation', sobol_val.get('status', 'pending').capitalize() if sobol_val else 'Pending'],
    ['Target Data Source', 'Synthetic T placeholder (swap with PDE output when ready)'],
]
exec_table = Table(exec_rows, colWidths=[150, 280])
exec_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a5276')),
    ('TEXTCOLOR', (0, 0), (-1, 0), white),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#eaf2f8'), white]),
    ('TOPPADDING', (0, 0), (-1, -1), 4),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
]))
story.append(exec_table)
story.append(PageBreak())

# ===== TABLE OF CONTENTS =====
story.append(Paragraph("Table of Contents", styles['SectionTitle']))
story.append(Spacer(1, 12))
toc_items = [
    "1. Title & Project Information",
    "2. Overview & Work Split",
    "3. Dataset Summary",
    "4. Data Pipeline",
    "5. XGBoost Hyperparameter Tuning",
    "6. Learning Curves",
    "7. Sobol Sensitivity Analysis",
    "8. Joint Model Selection & Test Results",
    "9. Web Handoff",
    "10. Reproducibility",
    "11. Limitations & Next Steps",
]
for item in toc_items:
    story.append(Paragraph(item, styles['BodyJ']))
story.append(PageBreak())

# ===== SECTION 2: Overview =====
story.append(Paragraph("2. Overview & Work Split", styles['SectionTitle']))
story.append(Paragraph(
    "This report documents ML Member 2's contributions to the surrogate modeling project. "
    "The goal is to build a fast surrogate that predicts T (days the macular concentration "
    f"stays above Cref = {C_REF} µg/mL) from 6 biophysical input parameters, replacing "
    "expensive PDE simulations for rapid web-based predictions.",
    styles['BodyJ']
))
story.append(Spacer(1, 8))

work_data = [
    ['Task', 'Member 1', 'Member 2'],
    ['Ridge Regression', '✓', ''],
    ['Gaussian Process Regression', '✓', ''],
    ['XGBoost (tuning, learning curves)', '', '✓'],
    ['Sobol Sensitivity Analysis', '', '✓'],
    ['Web handoff (joblib, predict fn)', '', '✓'],
    ['Joint evaluation & model selection', '', '✓'],
    ['PDF report', '', '✓'],
    ['Shared data pipeline (train/test/CV)', '✓ (shared)', '✓ (shared)'],
]
work_table = Table(work_data, colWidths=[180, 90, 90])
work_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a5276')),
    ('TEXTCOLOR', (0, 0), (-1, 0), white),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, grey),
    ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#eaf2f8'), white]),
    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ('TOPPADDING', (0, 0), (-1, -1), 4),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
]))
story.append(work_table)
story.append(Paragraph("Table 1: Work-split between ML Member 1 and Member 2.", styles['Caption']))

# ===== SECTION 3: Dataset Summary =====
story.append(Paragraph("3. Dataset Summary", styles['SectionTitle']))
story.append(Paragraph(
    f"The dataset contains {censor_log.get('n_original', '~1000')} cases generated by "
    "Latin Hypercube Sampling (LHS) over 6 biophysical parameters. Each case represents "
    "a PDE simulation of ranibizumab exposure after a single 500 µg intravitreal injection.",
    styles['BodyJ']
))

param_data = [['Parameter', 'Symbol', 'Range', 'Distribution']]
param_info = [
    ('Eye axial half-length', 'a', '8.16–10.70 mm', 'Uniform'),
    ('Diffusion coefficient', 'D', '4.6224–13.8672 mm²/d', 'Log-uniform'),
    ('Anterior permeability', 'P_ant', '10.7136–33.8688 mm/d', 'Log-uniform'),
    ('Posterior permeability', 'P_post', '0.108–0.2108 mm/d', 'Log-uniform'),
    ('Fraction parameter', 'ρ', '0.10–0.45', 'Uniform'),
    ('Geometry shift', 'q', '−0.40–0.40', 'Uniform'),
]
for row in param_info:
    param_data.append(list(row))
param_table = Table(param_data, colWidths=[140, 50, 140, 80])
param_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a5276')),
    ('TEXTCOLOR', (0, 0), (-1, 0), white),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#eaf2f8'), white]),
    ('TOPPADDING', (0, 0), (-1, -1), 3),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
]))
story.append(param_table)
story.append(Paragraph("Table 2: Input parameter definitions and ranges.", styles['Caption']))

hist_path = os.path.join(FIGURES_DIR, "T_histogram.png")
if os.path.exists(hist_path):
    story.append(KeepTogether([
        Image(hist_path, width=400, height=250),
        Paragraph("Figure 1: Distribution of exposure duration T (days).", styles['Caption']),
    ]))

# ===== SECTION 4: Data Pipeline =====
story.append(Paragraph("4. Data Pipeline", styles['SectionTitle']))

story.append(Paragraph("4.1 Censoring & Filtering", styles['SubSection']))
story.append(Paragraph(
    f"Censored runs (T ≥ {HORIZON_DAYS} d, still above Cref at horizon): "
    f"<b>{censor_log.get('n_censored', 'N/A')}</b> removed. "
    f"Failed/NaN runs: <b>{censor_log.get('n_failed', 0)}</b> removed. "
    f"T=0 cases are <b>retained</b>. "
    f"Clean dataset: <b>{censor_log.get('n_clean', 'N/A')}</b> cases.",
    styles['BodyJ']
))

story.append(Paragraph("4.2 Train/Test Split", styles['SubSection']))
story.append(Paragraph(
    f"train_test_split(test_size={TEST_SIZE}, random_state={SEED}): "
    f"train = <b>{censor_log.get('n_train', 'N/A')}</b>, "
    f"test = <b>{censor_log.get('n_test', 'N/A')}</b> (locked, untouched until final evaluation).",
    styles['BodyJ']
))

story.append(Paragraph("4.3 Cross-Validation Scheme", styles['SubSection']))
story.append(Paragraph(
    f"KFold({N_FOLDS}, shuffle=True, random_state={SEED}) applied to training set only. "
    "Fold indices saved to cv_folds.json for reproducibility across both ML members.",
    styles['BodyJ']
))

story.append(Paragraph("4.4 Transforms", styles['SubSection']))
story.append(Paragraph(
    "Feature transforms: ln(D), ln(P_ant), ln(P_post). "
    "Target transform: y = ln(1+T). "
    "Inverse: T = max(0, exp(ŷ)−1). "
    "StandardScaler fitted inside each CV fold via sklearn Pipeline (no data leakage). "
    "<b>The test set is untouched until the single final evaluation.</b>",
    styles['BodyJ']
))

# ===== SECTION 5: XGBoost Tuning =====
story.append(PageBreak())
story.append(Paragraph("5. XGBoost Hyperparameter Tuning", styles['SectionTitle']))

story.append(Paragraph(
    f"30 seeded random configurations evaluated on {N_FOLDS}-fold CV. "
    "Ranges: max_depth ∈ [2, 4], n_estimators ∈ [100, 500], "
    "learning_rate ∈ [0.03, 0.10]. All errors in days (original scale).",
    styles['BodyJ']
))

if xgb_results is not None:
    top10 = xgb_results.head(10)
    t10_data = [['Rank', 'Config', 'Depth', 'Trees', 'LR', 'MAE ± std (d)']]
    for rank, (_, row) in enumerate(top10.iterrows(), 1):
        t10_data.append([
            str(rank),
            str(int(row['config_id'])),
            str(int(row['max_depth'])),
            str(int(row['n_estimators'])),
            f"{row['learning_rate']:.4f}",
            f"{row['mean_MAE_days']:.4f} ± {row['std_MAE_days']:.4f}",
        ])
    t10_table = Table(t10_data, colWidths=[35, 45, 40, 45, 50, 120])
    t10_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a5276')),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, grey),
        ('BACKGROUND', (0, 1), (-1, 1), HexColor('#d4efdf')),
        ('ROWBACKGROUNDS', (0, 2), (-1, -1), [HexColor('#eaf2f8'), white]),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t10_table)
    story.append(Paragraph("Table 3: Top-10 XGBoost configurations by CV MAE.", styles['Caption']))

story.append(Paragraph(
    f"<b>Best configuration:</b> max_depth={best_xgb.get('max_depth', '?')}, "
    f"n_estimators={best_xgb.get('n_estimators', '?')}, "
    f"learning_rate={best_xgb.get('learning_rate', '?')}. "
    f"CV MAE = {best_xgb.get('mean_MAE_days', '?')} ± {best_xgb.get('std_MAE_days', '?')} days.",
    styles['BodyJ']
))

mae_plot = os.path.join(FIGURES_DIR, "xgboost_tuning_mae.png")
if os.path.exists(mae_plot):
    story.append(KeepTogether([
        Image(mae_plot, width=440, height=190),
        Paragraph("Figure 2: XGBoost CV MAE across 30 configurations (sorted).", styles['Caption']),
    ]))

# ===== SECTION 6: Learning Curves =====
story.append(Paragraph("6. Learning Curves", styles['SectionTitle']))

lc_plot = os.path.join(FIGURES_DIR, "learning_curves.png")
if os.path.exists(lc_plot):
    story.append(KeepTogether([
        Image(lc_plot, width=380, height=240),
        Paragraph("Figure 3: Learning curve — CV MAE vs training set size.", styles['Caption']),
    ]))

if lc_results is not None:
    lc_data = [['Train %', 'Samples', 'CV MAE ± std (days)']]
    for _, row in lc_results.iterrows():
        lc_data.append([
            f"{int(round(row['fraction'] * 100))}%",
            str(int(row['n_train_samples'])),
            f"{row['mean_MAE_days']:.4f} ± {row['std_MAE_days']:.4f}",
        ])
    lc_table = Table(lc_data, colWidths=[70, 70, 140])
    lc_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a5276')),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, grey),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#eaf2f8'), white]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(lc_table)
    story.append(Paragraph("Table 4: Learning curve CV MAE by training set fraction.", styles['Caption']))

if convergence:
    story.append(Paragraph(
        f"<b>Convergence conclusion:</b> {convergence.get('conclusion', 'N/A')}",
        styles['BodyJ']
    ))

# ===== SECTION 7: Sobol =====
story.append(PageBreak())
story.append(Paragraph("7. Sobol Sensitivity Analysis", styles['SectionTitle']))

story.append(Paragraph(
    f"Model-agnostic Sobol analysis using SALib. N={sobol_idx.get('N', 1024)}, "
    f"calc_second_order=False → {sobol_idx.get('n_evaluations', '8,192')} evaluations. "
    "Log-uniform inputs sampled uniformly in ln-space.",
    styles['BodyJ']
))

sobol_plot = os.path.join(FIGURES_DIR, "sobol_indices.png")
if os.path.exists(sobol_plot):
    story.append(KeepTogether([
        Image(sobol_plot, width=460, height=180),
        Paragraph("Figure 4: First-order (S1) and total-order (ST) Sobol indices.", styles['Caption']),
    ]))

if sobol_idx and "names" in sobol_idx:
    s_data = [['Parameter', 'S1', 'S1 conf', 'ST', 'ST conf']]
    for i, name in enumerate(sobol_idx["names"]):
        s_data.append([
            name,
            f"{sobol_idx['S1'][i]:.4f}",
            f"±{sobol_idx['S1_conf'][i]:.4f}",
            f"{sobol_idx['ST'][i]:.4f}",
            f"±{sobol_idx['ST_conf'][i]:.4f}",
        ])
    s_table = Table(s_data, colWidths=[70, 60, 60, 60, 60])
    s_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a5276')),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 0.5, grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#eaf2f8'), white]),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(s_table)
    story.append(Paragraph("Table 5: Sobol sensitivity indices (N=1024).", styles['Caption']))

story.append(Paragraph("7.1 Convergence Check", styles['SubSection']))
conv_plot = os.path.join(FIGURES_DIR, "sobol_convergence.png")
if os.path.exists(conv_plot):
    story.append(KeepTogether([
        Image(conv_plot, width=460, height=180),
        Paragraph("Figure 5: Sobol index convergence across N=512, 1024, 2048.", styles['Caption']),
    ]))

if sobol_conv is not None and not sobol_conv.empty:
    sc_cols = ["N", "n_evals"] + [f"ST_{n}" for n in FEATURE_COLS]
    sc_data = [["N", "Evals"] + [f"ST({n})" for n in FEATURE_COLS]]
    for _, row in sobol_conv.iterrows():
        sc_data.append([
            str(int(row["N"])),
            str(int(row["n_evals"])),
        ] + [f"{row[f'ST_{n}']:.4f}" for n in FEATURE_COLS])
    sc_table = Table(sc_data, colWidths=[45, 50] + [55]*len(FEATURE_COLS))
    sc_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a5276')),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, grey),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#eaf2f8'), white]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(sc_table)
    story.append(Paragraph("Table 6: Total-order Sobol index (ST) convergence across N.", styles['Caption']))

story.append(Paragraph("7.2 PDE Validation", styles['SubSection']))
val_status = sobol_val.get("status", "pending") if sobol_val else "pending"
if val_status == "completed":
    story.append(Paragraph(
        f"Validation against {sobol_val['n_cases']} PDE runs: "
        f"MAE = {sobol_val['MAE_days']:.4f} d, "
        f"RMSE = {sobol_val['RMSE_days']:.4f} d, "
        f"Max error = {sobol_val['max_error_days']:.4f} d. "
        f"Boundary cases: {sobol_val['n_boundary_cases']}.",
        styles['BodyJ']
    ))
else:
    story.append(Paragraph(
        "<b>STATUS: PENDING</b> — Validation CSV of 50 extra PDE runs "
        "(with boundary cases) not yet provided. Run step6_sobol_validation.py "
        "when the file is available.",
        styles['BodyJ']
    ))

story.append(Paragraph("7.3 Interpretation", styles['SubSection']))
if sobol_idx and "S1" in sobol_idx:
    s1_arr = np.array(sobol_idx["S1"])
    st_arr = np.array(sobol_idx["ST"])
    names = sobol_idx["names"]
    top_s1 = names[int(np.argmax(s1_arr))]
    top_st = names[int(np.argmax(st_arr))]
    story.append(Paragraph(
        f"The parameter with the highest first-order sensitivity is <b>{top_s1}</b> "
        f"(S1={s1_arr.max():.3f}), meaning it individually explains the most variance in T. "
        f"The highest total-order index belongs to <b>{top_st}</b> "
        f"(ST={st_arr.max():.3f}), accounting for both direct and interaction effects. "
        "Parameters with ST ≫ S1 have significant interactions with other inputs.",
        styles['BodyJ']
    ))

# ===== SECTION 8: Joint Selection & Test =====
story.append(PageBreak())
story.append(Paragraph("8. Joint Model Selection & Test Results", styles['SectionTitle']))

if cv_comp is not None:
    cv_data = [['Model', 'Member', 'CV MAE (d)', 'Status']]
    for _, row in cv_comp.iterrows():
        mae_str = f"{row['cv_MAE_days']:.4f}" if pd.notna(row.get('cv_MAE_days')) else "—"
        cv_data.append([row['model'], row['member'], mae_str, row['status']])
    cv_table = Table(cv_data, colWidths=[80, 70, 90, 70])
    cv_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a5276')),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 0.5, grey),
        ('ALIGN', (2, 0), (-1, -1), 'CENTER'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#eaf2f8'), white]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(cv_table)
    story.append(Paragraph("Table 7: CV MAE comparison across all models.", styles['Caption']))

if test_eval:
    story.append(Paragraph("8.1 Test Set Evaluation (One-Time)", styles['SubSection']))
    test_data = [
        ['Metric', 'Value', 'Target', 'Pass/Fail'],
        ['MAE', f"{test_eval['MAE_days']:.4f} d", '≤ 1.0 d',
         'PASS ✓' if test_eval.get('MAE_pass') else 'FAIL ✗'],
        ['95th %ile |error|', f"{test_eval['p95_abs_error_days']:.4f} d", '≤ 3.0 d',
         'PASS ✓' if test_eval.get('p95_pass') else 'FAIL ✗'],
        ['RMSE', f"{test_eval['RMSE_days']:.4f} d", '—', '—'],
        ['R²', f"{test_eval['R2']:.4f}", '—', '—'],
    ]
    test_table = Table(test_data, colWidths=[100, 90, 70, 70])
    test_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a5276')),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 0.5, grey),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#eaf2f8'), white]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(test_table)
    story.append(Paragraph(
        f"Table 8: Test results for {test_eval.get('model', 'XGBoost')} "
        f"(n={test_eval.get('n_test', '?')}).", styles['Caption']
    ))

res_plot = os.path.join(FIGURES_DIR, "residuals_vs_inputs.png")
if os.path.exists(res_plot):
    story.append(KeepTogether([
        Image(res_plot, width=460, height=270),
        Paragraph("Figure 6: Residuals vs each of the 6 input parameters.", styles['Caption']),
    ]))

pva_plot = os.path.join(FIGURES_DIR, "predicted_vs_actual.png")
if os.path.exists(pva_plot):
    story.append(KeepTogether([
        Image(pva_plot, width=280, height=280),
        Paragraph("Figure 7: Predicted vs actual T on test set.", styles['Caption']),
    ]))

err_plot = os.path.join(FIGURES_DIR, "error_histogram.png")
if os.path.exists(err_plot):
    story.append(KeepTogether([
        Image(err_plot, width=380, height=230),
        Paragraph("Figure 8: Distribution of absolute errors on test set.", styles['Caption']),
    ]))

# ===== SECTION 9: Web Handoff =====
story.append(PageBreak())
story.append(Paragraph("9. Web Handoff", styles['SectionTitle']))

story.append(Paragraph("9.1 Exported Model", styles['SubSection']))
story.append(Paragraph(
    "<b>File:</b> models/surrogate_model.joblib<br/>"
    "<b>Contents:</b> Full sklearn Pipeline (ColumnTransformer [ln(D, P_ant, P_post)] → StandardScaler → XGBRegressor)<br/>"
    "<b>Target space:</b> ln(1+T); invert with T = max(0, exp(ŷ)−1)",
    styles['BodyJ']
))

story.append(Paragraph("9.2 Prediction Function", styles['SubSection']))
story.append(Paragraph(
    "<b>File:</b> predict_exposure.py<br/>"
    "<b>Signature:</b> predict_exposure(a, D, P_ant, P_post, rho, q) → T (float, days)<br/>"
    "<b>Validation:</b> Checks types (scalar numeric only, rejects bool), ranges, NaN/Inf. Raises ValueError/TypeError.<br/>"
    "<b>JSON wrapper:</b> predict_exposure_json(params_dict) → dict with T_days + metadata",
    styles['BodyJ']
))

story.append(Paragraph("9.3 Example", styles['SubSection']))
story.append(Paragraph(
    'predict_exposure(a=9.4, D=8.0, P_ant=20.0, P_post=0.15, rho=0.25, q=0.0)',
    styles['SmallMono']
))
story.append(Paragraph(
    "Returns T in days. The function handles ln-transforms internally.",
    styles['BodyJ']
))

story.append(Paragraph("9.4 3D Heatmap Linking", styles['SubSection']))
story.append(Paragraph(
    "The 3D spatial heatmaps of drug concentration come from PDE spatial outputs "
    "(full field solution), <b>not</b> from this surrogate model. This surrogate "
    "predicts only the scalar T (exposure duration). The web interface should fetch "
    "PDE heatmap data separately and display them alongside the surrogate prediction.",
    styles['BodyJ']
))

# ===== SECTION 10: Reproducibility =====
story.append(Paragraph("10. Reproducibility", styles['SectionTitle']))

story.append(Paragraph("10.1 Software Versions", styles['SubSection']))
try:
    import sklearn, xgboost, SALib, reportlab, matplotlib
    versions = [
        ['Package', 'Version'],
        ['Python', platform.python_version()],
        ['scikit-learn', sklearn.__version__],
        ['xgboost', xgboost.__version__],
        ['SALib', SALib.__version__],
        ['reportlab', reportlab.Version],
        ['matplotlib', matplotlib.__version__],
        ['numpy', np.__version__],
        ['pandas', pd.__version__],
    ]
except Exception:
    versions = [['Package', 'Version'], ['(error reading versions)', '']]

v_table = Table(versions, colWidths=[100, 100])
v_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a5276')),
    ('TEXTCOLOR', (0, 0), (-1, 0), white),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#eaf2f8'), white]),
    ('TOPPADDING', (0, 0), (-1, -1), 3),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
]))
story.append(v_table)

story.append(Paragraph("10.2 Runtime Environment", styles['SubSection']))
story.append(Paragraph(
    "Standard 64-bit Python CPU environment (no GPU required). "
    f"All stochastic steps use fixed seed={SEED} for full reproducibility.",
    styles['BodyJ']
))

story.append(Paragraph("10.3 Run Order", styles['SubSection']))
story.append(Paragraph(
    "1. step1_data_pipeline.py (data loading, cleaning, splitting)<br/>"
    "2. step2_xgboost_tuning.py (30-config random search)<br/>"
    "3. step3_learning_curves.py (10%–100% training sizes)<br/>"
    "4. step5_train_final_model.py (retrain on full 80%, export joblib)<br/>"
    "5. step4_sobol.py (Sobol SA with convergence check)<br/>"
    "6. step6_sobol_validation.py (when PDE validation CSV is available)<br/>"
    "7. step7_joint_evaluation.py (model comparison + single test eval)<br/>"
    "8. step8_generate_report.py (this PDF)<br/><br/>"
    "Or run all with: <b>python scripts/run_all.py</b>",
    styles['BodyJ']
))

story.append(Paragraph("10.4 Folder Structure", styles['SubSection']))
tree = """ml_member2/
├── scripts/
│   ├── config.py
│   ├── step1_data_pipeline.py
│   ├── step2_xgboost_tuning.py
│   ├── step3_learning_curves.py
│   ├── step4_sobol.py
│   ├── step5_train_final_model.py
│   ├── step6_sobol_validation.py
│   ├── step7_joint_evaluation.py
│   ├── step8_generate_report.py
│   ├── test_predict_exposure.py
│   └── run_all.py
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── cv_folds.json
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
├── figures/ (all .png)
├── models/
│   └── surrogate_model.joblib
├── predict_exposure.py
├── ML_Member2_Report.pdf
└── README.md"""
for line in tree.split("\n"):
    story.append(Paragraph(line, styles['SmallMono']))

# ===== SECTION 11: Limitations & Next Steps =====
story.append(PageBreak())
story.append(Paragraph("11. Limitations & Next Steps", styles['SectionTitle']))

limitations = [
    "The current results use <b>synthetic T values</b> as placeholders. "
    "Replace with real PDE output for production use.",
    "The surrogate predicts only the scalar T (exposure duration), not spatial "
    "concentration fields. 3D heatmaps require PDE spatial outputs.",
    "Second-order Sobol indices were not computed (calc_second_order=False) to "
    "reduce computational cost. Consider enabling for detailed interaction analysis.",
    "The XGBoost search used 30 random configurations. Bayesian optimization "
    "(e.g., Optuna) could find better hyperparameters more efficiently.",
    "Member 1's Ridge and GPR results are pending — joint comparison is incomplete. "
    "Re-run step7 when member1_cv_results.csv is available.",
    "Extrapolation beyond the training parameter ranges is not validated. "
    "The predict_exposure function rejects out-of-range inputs.",
]

for lim in limitations:
    story.append(Paragraph(f"• {lim}", styles['BodyJ']))

story.append(Spacer(1, 12))
story.append(Paragraph("<b>Next steps:</b>", styles['BodyJ']))
next_steps = [
    "Integrate real PDE T values and re-run the full pipeline.",
    "Obtain Member 1's CV results and complete joint model selection.",
    "Run Sobol validation with 50 extra PDE cases (including boundary conditions).",
    "Deploy the surrogate on the web interface with predict_exposure.py.",
    "Consider ensemble methods combining Ridge/GPR/XGBoost for robustness.",
    "Add Bayesian optimization for hyperparameter tuning.",
]
for ns in next_steps:
    story.append(Paragraph(f"• {ns}", styles['BodyJ']))


# ── Build PDF ──────────────────────────────────────────────────────────
pdf_path = os.path.join(BASE_DIR, "ML_Member2_Report.pdf")


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(grey)
    canvas.drawRightString(A4[0] - 30, 20,
                           f"ML Member 2 Report — Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(
    pdf_path,
    pagesize=A4,
    topMargin=25*mm,
    bottomMargin=20*mm,
    leftMargin=20*mm,
    rightMargin=20*mm,
)

doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
print(f"\nGenerated: {pdf_path}")
print(f"Pages: ~{doc.page}")
