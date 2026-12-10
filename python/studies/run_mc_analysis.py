"""Monte Carlo & PDE cross-validation analysis and figure generation."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PYTHON_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_DIR.parent
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from analysis.behaviorspace import (
    aggregate_mc_profiles_and_metrics,
    mean_and_ci,
    parse_netlogo_list,
    read_behaviorspace_table,
)
from analysis.metrics import estimate_front_speed, front_position, relative_errors
from solvers.pde_model import (
    ModelParams,
    initial_conditions_planar,
    make_grid,
    solve_mol,
)

OUTPUT_DIR = REPO_ROOT / "netlogo" / "output"
DATA_DIR = REPO_ROOT / "results" / "data"
FIG_DIR = REPO_ROOT / "results" / "figures"
REPORT_FIG_DIR = REPO_ROOT / "report" / "figures"
FIG_INDEX_PATH = REPO_ROOT / "results" / "FIGURE_INDEX.md"


def _assign_unique_run_ids(df: pd.DataFrame, key_cols: list[str]) -> pd.DataFrame:
    """Assign collision-free [run number] ids before concatenating BehaviorSpace CSVs."""
    out = df.copy()
    out["[run number]"] = out.groupby(key_cols, sort=False).ngroup() + 1
    return out


def _compute_pde_window_metrics(
    x: np.ndarray,
    times: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    params: ModelParams,
    label: str,
) -> dict:
    """Apply the identical eta=0.5 front estimator and Windows A/B to a 1D planar PDE run."""
    x_n2 = np.array([front_position(x, n2[k] / params.K2, 0.5, "falling") for k in range(len(times))])
    x_n1 = np.array([front_position(x, n1[k] / params.K1, 0.5, "rising") for k in range(len(times))])
    gaps = x_n1 - x_n2

    fit_a = estimate_front_speed(times, x_n2, t_start=5.0e6, t_end=2.0e7)
    fit_b = estimate_front_speed(times, x_n2, t_start=1.2e7, t_end=2.0e7)
    fit_n1_a = estimate_front_speed(times, x_n1, t_start=5.0e6, t_end=2.0e7)
    fit_n1_b = estimate_front_speed(times, x_n1, t_start=1.2e7, t_end=2.0e7)

    mask_a = (times >= 5.0e6 - 1e-9) & (times <= 2.0e7 + 1e-9)
    mask_b = (times >= 1.2e7 - 1e-9) & (times <= 2.0e7 + 1e-9)

    return {
        "model": label,
        "times": times,
        "x_n2": x_n2,
        "x_n1": x_n1,
        "gaps": gaps,
        "total_runs": 1,
        "speed_winA_mm_day_mean": fit_a["speed_mm_day"],
        "speed_winA_mm_day_ci95": np.nan,
        "speed_winA_valid_n": 1 if np.isfinite(fit_a["speed_mm_day"]) else 0,
        "r2_winA_mean": fit_a["r2"],
        "speed_winB_mm_day_mean": fit_b["speed_mm_day"],
        "speed_winB_mm_day_ci95": np.nan,
        "speed_winB_valid_n": 1 if np.isfinite(fit_b["speed_mm_day"]) else 0,
        "r2_winB_mean": fit_b["r2"],
        "n1_speed_winA_mm_day": fit_n1_a["speed_mm_day"],
        "n1_speed_winB_mm_day": fit_n1_b["speed_mm_day"],
        "x_n2_final_cm_mean": float(x_n2[-1]),
        "x_n2_final_cm_ci95": np.nan,
        "x_n2_final_cm_valid_n": 1 if np.isfinite(x_n2[-1]) else 0,
        "x_n1_final_cm_mean": float(x_n1[-1]),
        "x_n1_final_cm_ci95": np.nan,
        "x_n1_final_cm_valid_n": 1 if np.isfinite(x_n1[-1]) else 0,
        "gap_final_cm_mean": float(gaps[-1]),
        "gap_final_cm_ci95": np.nan,
        "gap_final_cm_valid_n": 1 if np.isfinite(gaps[-1]) else 0,
        "gap_winA_mean_cm_mean": float(np.nanmean(gaps[mask_a])),
        "gap_winA_mean_cm_ci95": np.nan,
        "gap_winA_mean_cm_valid_n": 1,
        "gap_winB_mean_cm_mean": float(np.nanmean(gaps[mask_b])),
        "gap_winB_mean_cm_ci95": np.nan,
        "gap_winB_mean_cm_valid_n": 1,
        "n1_undef_tick_frac": 0.0 if np.all(np.isfinite(x_n1)) else float(np.mean(~np.isfinite(x_n1))),
        "n2_undef_tick_frac": 0.0,
        "gap_undef_tick_frac": 0.0 if np.all(np.isfinite(gaps)) else float(np.mean(~np.isfinite(gaps))),
    }


def _extract_mc_row(summary_row: pd.Series, label: str) -> dict:
    """Format a NetLogo summary row into the unified four-way comparison schema."""
    return {
        "model": label,
        "total_runs": int(summary_row["total_runs"]),
        "speed_winA_mm_day_mean": summary_row["speed_winA_mm_day_mean"],
        "speed_winA_mm_day_ci95": summary_row["speed_winA_mm_day_ci95"],
        "speed_winA_valid_n": int(summary_row["speed_winA_mm_day_valid_n"]),
        "r2_winA_mean": summary_row["r2_winA_mean"],
        "speed_winB_mm_day_mean": summary_row["speed_winB_mm_day_mean"],
        "speed_winB_mm_day_ci95": summary_row["speed_winB_mm_day_ci95"],
        "speed_winB_valid_n": int(summary_row["speed_winB_mm_day_valid_n"]),
        "r2_winB_mean": summary_row["r2_winB_mean"],
        "n1_speed_winA_mm_day": np.nan,
        "n1_speed_winB_mm_day": np.nan,
        "x_n2_final_cm_mean": summary_row["x_n2_final_cm_mean"],
        "x_n2_final_cm_ci95": summary_row["x_n2_final_cm_ci95"],
        "x_n2_final_cm_valid_n": int(summary_row["x_n2_final_cm_valid_n"]),
        "x_n1_final_cm_mean": summary_row["x_n1_final_cm_mean"],
        "x_n1_final_cm_ci95": summary_row["x_n1_final_cm_ci95"],
        "x_n1_final_cm_valid_n": int(summary_row["x_n1_final_cm_valid_n"]),
        "gap_final_cm_mean": summary_row["gap_final_cm_mean"],
        "gap_final_cm_ci95": summary_row["gap_final_cm_ci95"],
        "gap_final_cm_valid_n": int(summary_row["gap_final_cm_valid_n"]),
        "gap_winA_mean_cm_mean": summary_row["gap_winA_mean_cm_mean"],
        "gap_winA_mean_cm_ci95": summary_row["gap_winA_mean_cm_ci95"],
        "gap_winA_mean_cm_valid_n": int(summary_row["gap_winA_mean_cm_valid_n"]),
        "gap_winB_mean_cm_mean": summary_row["gap_winB_mean_cm_mean"],
        "gap_winB_mean_cm_ci95": summary_row["gap_winB_mean_cm_ci95"],
        "gap_winB_mean_cm_valid_n": int(summary_row["gap_winB_mean_cm_valid_n"]),
        "n1_undef_tick_frac": summary_row["n1_undef_tick_frac"],
        "n2_undef_tick_frac": summary_row["n2_undef_tick_frac"],
        "gap_undef_tick_frac": summary_row["gap_undef_tick_frac"],
    }


def analyze_logistic_diagnostics(params: ModelParams) -> pd.DataFrame:
    """Analyze patch-capacity vs dt-s logistic ODE shortfall diagnostics."""
    df_cap = read_behaviorspace_table(OUTPUT_DIR / "logistic_diag_cap.csv")
    df_dt = read_behaviorspace_table(OUTPUT_DIR / "logistic_diag_dt.csv")

    rows = []
    for cap, grp in df_cap.groupby("patch-capacity", sort=True):
        tfin = float(grp["[step]"].max()) * float(grp["dt-s"].iloc[0])
        eta0 = float(grp[grp["[step]"] == 0]["total-normal-frac"].mean())
        eta_exact = eta0 / (eta0 + (1.0 - eta0) * np.exp(-params.r1 * tfin))
        end_vals = grp[grp["[step]"] == grp["[step]"].max()]["total-normal-frac"].to_numpy()
        stats = mean_and_ci(end_vals)
        rows.append(
            {
                "experiment": "logistic_diag_cap",
                "patch_capacity": int(cap),
                "dt_s": float(grp["dt-s"].iloc[0]),
                "steps": int(grp["[step]"].max()),
                "t_final_s": tfin,
                "eta0": eta0,
                "analytic_eta": eta_exact,
                "mean_eta": stats["mean"],
                "ci95_eta": stats["ci95"],
                "sd_eta": stats["sd"],
                "valid_n": stats["valid_n"],
                "abs_diff": stats["mean"] - eta_exact,
                "rel_shortfall_pct": (stats["mean"] - eta_exact) / eta_exact * 100.0,
            }
        )

    for dt_s, grp in df_dt.groupby("dt-s", sort=True):
        tfin = float(grp["[step]"].max()) * float(dt_s)
        eta0 = float(grp[grp["[step]"] == 0]["total-normal-frac"].mean())
        eta_exact = eta0 / (eta0 + (1.0 - eta0) * np.exp(-params.r1 * tfin))
        end_vals = grp[grp["[step]"] == grp["[step]"].max()]["total-normal-frac"].to_numpy()
        stats = mean_and_ci(end_vals)
        rows.append(
            {
                "experiment": "logistic_diag_dt",
                "patch_capacity": int(grp["patch-capacity"].iloc[0]),
                "dt_s": float(dt_s),
                "steps": int(grp["[step]"].max()),
                "t_final_s": tfin,
                "eta0": eta0,
                "analytic_eta": eta_exact,
                "mean_eta": stats["mean"],
                "ci95_eta": stats["ci95"],
                "sd_eta": stats["sd"],
                "valid_n": stats["valid_n"],
                "abs_diff": stats["mean"] - eta_exact,
                "rel_shortfall_pct": (stats["mean"] - eta_exact) / eta_exact * 100.0,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(DATA_DIR / "logistic_diagnostic.csv", index=False)
    return out


def analyze_ca_ablation(params: ModelParams, pde_npz: dict) -> dict:
    """Analyze ca-normal-recolonize? in {false, true} and compare far-field eta1 vs PDE/theory."""
    df_ca = read_behaviorspace_table(OUTPUT_DIR / "ca_ablation.csv")
    summary_ca, profs_ca = aggregate_mc_profiles_and_metrics(
        df_ca, group_cols=("ca-normal-recolonize?",)
    )
    summary_ca.to_csv(DATA_DIR / "ca_ablation_summary.csv", index=False)

    times_pde = pde_npz["times"]
    x_coarse = pde_npz["x_coarse"]
    x_fine = pde_npz["x_fine"]
    n1_c = pde_npz["N1_coarse"] / params.K1
    l_c = pde_npz["L_coarse"]
    n1_f = pde_npz["N1_fine"] / params.K1
    l_f = pde_npz["L_fine"]

    # Far-field indices: x >= 1.2 cm
    mask_x_c = x_coarse >= 1.2 - 1e-9
    mask_x_f = x_fine >= 1.2 - 1e-9
    # Integrate acid exposure at x=1.59 cm (col 79) and x>=1.2 cm over PDE coarse trajectory
    lam_c_x16 = l_c[:, -1] / params.L0
    lam_c_ff = np.mean(l_c[:, mask_x_c], axis=1) / params.L0
    int_d1_l_x16 = float(np.trapezoid(params.d1 * l_c[:, -1], times_pde))
    int_d1_l_ff = float(np.trapezoid(params.d1 * np.mean(l_c[:, mask_x_c], axis=1), times_pde))

    # Instantaneous PDE quasi-steady equilibrium formula max(0, 1 - delta1*Lambda) at t=2e7
    lam_f_x16_end = float(l_f[-1, -1] / params.L0)
    lam_f_ff_end = float(np.mean(l_f[-1, mask_x_f]) / params.L0)
    pde_qs_x16 = max(0.0, 1.0 - params.delta1 * lam_f_x16_end)
    pde_qs_ff = max(0.0, 1.0 - params.delta1 * lam_f_ff_end)

    ff_rows = [
        {
            "variant": "PDE_fine_dx0.0025",
            "t_s": 2.0e7,
            "eta1_farfield_ge12_mean": float(np.mean(n1_f[-1, mask_x_f])),
            "eta1_right_edge_cm": float(n1_f[-1, -1]),
            "x_right_cm": float(x_fine[-1]),
            "acid_lambda_farfield": lam_f_ff_end,
            "acid_lambda_right": lam_f_x16_end,
            "analytic_ref_x16": pde_qs_x16,
            "analytic_ref_note": "max(0, 1 - delta1*Lambda(x_right, 2e7))",
        },
        {
            "variant": "PDE_coarse_dx0.02",
            "t_s": 2.0e7,
            "eta1_farfield_ge12_mean": float(np.mean(n1_c[-1, mask_x_c])),
            "eta1_right_edge_cm": float(n1_c[-1, -1]),
            "x_right_cm": float(x_coarse[-1]),
            "acid_lambda_farfield": float(lam_c_ff[-1]),
            "acid_lambda_right": float(lam_c_x16[-1]),
            "analytic_ref_x16": max(0.0, 1.0 - params.delta1 * float(lam_c_x16[-1])),
            "analytic_ref_note": "max(0, 1 - delta1*Lambda(1.59, 2e7))",
        },
    ]

    for flag, g_runs in df_ca.groupby("ca-normal-recolonize?", sort=True):
        g2000 = g_runs[g_runs["[step]"] == 2000]
        etas_ff = []
        etas_edge = []
        for v in g2000["col-eta1"]:
            arr = parse_netlogo_list(v)
            etas_ff.append(float(np.mean(arr[mask_x_c])))
            etas_edge.append(float(arr[-1]))
        st_ff = mean_and_ci(np.array(etas_ff))
        st_edge = mean_and_ci(np.array(etas_edge))
        ca_dt_s = float(g_runs["dt-s"].iloc[0]) if "dt-s" in g_runs.columns else 1.0e4
        ca_steps = np.sort(g_runs["[step]"].unique())
        ca_times = ca_steps.astype(float) * ca_dt_s
        ca_mean_acid_x16 = np.array(
            [np.mean([parse_netlogo_list(v)[-1] for v in g_runs[g_runs["[step]"] == st]["col-acid"]]) for st in ca_steps]
        )
        ca_internal_surv_x16 = float(np.exp(-np.trapezoid(params.d1 * ca_mean_acid_x16, ca_times)))
        note = (
            f"PDE-acid exp(-int d1*L_PDE dt) = {np.exp(-int_d1_l_x16):.4f} (x=1.59), "
            f"{np.exp(-int_d1_l_ff):.4f} (x>=1.2); CA-own-acid = {ca_internal_surv_x16:.4f} (x=1.59)"
            if not flag
            else "8-neighbor heuristic empty-patch recolonization enabled"
        )
        ff_rows.append(
            {
                "variant": f"CA_recolonize_{str(flag).lower()}",
                "t_s": 2.0e7,
                "eta1_farfield_ge12_mean": st_ff["mean"],
                "eta1_farfield_ge12_ci95": st_ff["ci95"],
                "eta1_right_edge_cm": st_edge["mean"],
                "eta1_right_edge_ci95": st_edge["ci95"],
                "x_right_cm": 1.59,
                "acid_lambda_farfield": np.nan,
                "acid_lambda_right": np.nan,
                "analytic_ref_x16": float(np.exp(-int_d1_l_x16)) if not flag else np.nan,
                "ca_acid_internal_survival_x16": ca_internal_surv_x16 if not flag else np.nan,
                "analytic_ref_note": note,
            }
        )

    df_ff = pd.DataFrame(ff_rows)
    df_ff.to_csv(DATA_DIR / "ca_ablation_farfield.csv", index=False)
    return {
        "df_ca": df_ca,
        "summary_ca": summary_ca,
        "profs_ca": profs_ca,
        "df_farfield": df_ff,
        "no_regrowth_exp_x16": float(np.exp(-int_d1_l_x16)),
        "no_regrowth_exp_ff": float(np.exp(-int_d1_l_ff)),
    }


def analyze_baseline_and_profiles(params: ModelParams, pde_npz: dict, ca_res: dict) -> dict:
    """Build four-way baseline comparison (Windows A & B) and profile relative L2 errors."""
    df_base = read_behaviorspace_table(OUTPUT_DIR / "mc_baseline.csv")
    sum_base, profs_base = aggregate_mc_profiles_and_metrics(df_base, group_cols=("framework",))

    # Construct 20-seed CA baseline dataset (ca-normal-recolonize? = true: seeds 1..10 + 11..20)
    df_ca_true_1_10 = ca_res["df_ca"][ca_res["df_ca"]["ca-normal-recolonize?"] == True].copy()
    df_ca_true_1_10["r3"] = params.r3
    df_ca_true_11_20 = read_behaviorspace_table(OUTPUT_DIR / "ca_true_baseline_seeds11_20.csv")
    df_ca_true_20 = _assign_unique_run_ids(
        pd.concat([df_ca_true_1_10, df_ca_true_11_20], ignore_index=True, sort=False),
        ["framework", "r3", "seed"],
    )
    sum_ca_true_20, profs_ca_true_20 = aggregate_mc_profiles_and_metrics(
        df_ca_true_20, group_cols=("framework",)
    )

    times = pde_npz["times"]
    x_c = pde_npz["x_coarse"]
    x_f = pde_npz["x_fine"]

    row_fine = _compute_pde_window_metrics(
        x_f, times, pde_npz["N1_fine"], pde_npz["N2_fine"], params, "PDE_fine_dx0.0025"
    )
    row_coarse = _compute_pde_window_metrics(
        x_c, times, pde_npz["N1_coarse"], pde_npz["N2_coarse"], params, "PDE_coarse_dx0.02"
    )
    row_ca_true = _extract_mc_row(
        sum_ca_true_20.iloc[0], "CA_baseline_recolonize_true_20seeds"
    )
    row_abm = _extract_mc_row(
        sum_base[sum_base["framework"] == "ABM"].iloc[0], "ABM_Mcap10_20seeds"
    )
    row_ca_false = _extract_mc_row(
        sum_base[sum_base["framework"] == "CA"].iloc[0], "CA_ablation_recolonize_false_20seeds"
    )

    df_four = pd.DataFrame([row_fine, row_coarse, row_ca_true, row_abm, row_ca_false])
    v_fine_a = row_fine["speed_winA_mm_day_mean"]
    v_coarse_a = row_coarse["speed_winA_mm_day_mean"]
    v_fine_b = row_fine["speed_winB_mm_day_mean"]
    v_coarse_b = row_coarse["speed_winB_mm_day_mean"]

    df_four["ratio_to_pde_fine_winA"] = df_four["speed_winA_mm_day_mean"] / v_fine_a
    df_four["ratio_to_pde_coarse_winA"] = df_four["speed_winA_mm_day_mean"] / v_coarse_a
    df_four["ratio_to_pde_fine_winB"] = df_four["speed_winB_mm_day_mean"] / v_fine_b
    df_four["ratio_to_pde_coarse_winB"] = df_four["speed_winB_mm_day_mean"] / v_coarse_b
    v_inf_mm_day = 2.0 * np.sqrt(params.r2 * params.D2) * 864000.0
    df_four["fisher_v_inf_ref_mm_day"] = v_inf_mm_day
    df_four.drop(columns=["times", "x_n2", "x_n1", "gaps"], errors="ignore").to_csv(
        DATA_DIR / "fourway_baseline_comparison.csv", index=False
    )

    # Profile comparison at t = 1e7 s (step 1000, idx 100) and t = 2e7 s (step 2000, idx 200)
    l2_rows = []
    for t_target, step_target, idx_pde in [(1.0e7, 1000, 100), (2.0e7, 2000, 200)]:
        c_eta1 = pde_npz["N1_coarse"][idx_pde] / params.K1
        c_eta2 = pde_npz["N2_coarse"][idx_pde] / params.K2
        c_acid = pde_npz["L_coarse"][idx_pde] / params.L0
        f_eta1 = (pde_npz["N1_fine"][idx_pde] / params.K1).reshape(80, 8).mean(axis=1)
        f_eta2 = (pde_npz["N2_fine"][idx_pde] / params.K2).reshape(80, 8).mean(axis=1)
        f_acid = (pde_npz["L_fine"][idx_pde] / params.L0).reshape(80, 8).mean(axis=1)

        candidates = [("PDE_coarse_dx0.02", c_eta1, c_eta2, c_acid)]
        sub_ct = profs_ca_true_20[profs_ca_true_20["step"] == step_target].sort_values("x_cm")
        candidates.append(
            (
                "CA_baseline_recolonize_true_20seeds",
                sub_ct["eta1_mean"].to_numpy(),
                sub_ct["eta2_mean"].to_numpy(),
                sub_ct["acid_mean"].to_numpy() / params.L0,
            )
        )
        for fw, lbl in [("ABM", "ABM_Mcap10_20seeds"), ("CA", "CA_ablation_recolonize_false_20seeds")]:
            sub = profs_base[(profs_base["framework"] == fw) & (profs_base["step"] == step_target)].sort_values("x_cm")
            candidates.append(
                (
                    lbl,
                    sub["eta1_mean"].to_numpy(),
                    sub["eta2_mean"].to_numpy(),
                    sub["acid_mean"].to_numpy() / params.L0,
                )
            )

        for lbl, e1, e2, ac in candidates:
            for ref_name, r1, r2, ra in [
                ("PDE_coarse_dx0.02", c_eta1, c_eta2, c_acid),
                ("PDE_fine_binned", f_eta1, f_eta2, f_acid),
            ]:
                if lbl == "PDE_coarse_dx0.02" and ref_name == "PDE_coarse_dx0.02":
                    continue
                m1 = relative_errors(e1, r1)
                m2 = relative_errors(e2, r2)
                ma = relative_errors(ac, ra)
                l2_rows.append(
                    {
                        "t_s": t_target,
                        "model": lbl,
                        "reference": ref_name,
                        "eta1_rel_l2": m1["rel_l2"],
                        "eta1_rel_linf": m1["rel_linf"],
                        "eta2_rel_l2": m2["rel_l2"],
                        "eta2_rel_linf": m2["rel_linf"],
                        "acid_rel_l2": ma["rel_l2"],
                        "acid_rel_linf": ma["rel_linf"],
                    }
                )

    df_l2 = pd.DataFrame(l2_rows)
    df_l2.to_csv(DATA_DIR / "profile_l2_errors.csv", index=False)

    return {
        "df_base": df_base,
        "df_ca_true_20": df_ca_true_20,
        "sum_base": sum_base,
        "sum_ca_true_20": sum_ca_true_20,
        "profs_base": profs_base,
        "profs_ca_true_20": profs_ca_true_20,
        "df_four": df_four,
        "df_l2": df_l2,
        "row_fine": row_fine,
        "row_coarse": row_coarse,
        "v_inf_mm_day": v_inf_mm_day,
    }


def analyze_r3_sensitivity(params: ModelParams, ca_res: dict, base_res: dict) -> pd.DataFrame:
    """Combine uniform n=10 (seeds 1..10) r3 sweeps for ABM, CA(true) baseline, CA(false) ablation, and PDE."""
    df_sens = read_behaviorspace_table(OUTPUT_DIR / "mc_sensitivity_r3_10seeds.csv")
    df_base = base_res["df_base"]
    df_base_10 = df_base[df_base["seed"] <= 10].copy()

    # ABM & CA(false) 10-seed slices (seeds 1..10)
    df_old_10 = _assign_unique_run_ids(
        pd.concat([df_sens, df_base_10], ignore_index=True, sort=False),
        ["framework", "r3", "seed"],
    )
    sum_old_10, _ = aggregate_mc_profiles_and_metrics(df_old_10, group_cols=("framework", "r3"))
    sum_old_10["framework"] = sum_old_10["framework"].replace({"CA": "CA_ablation_false"})
    sum_old_10["seed_set"] = "1..10 (n=10)"

    # CA(true) baseline 10-seed slice across all 5 delta1 values
    df_ca_true_nonbase = read_behaviorspace_table(OUTPUT_DIR / "ca_true_r3_nonbaseline_10seeds.csv")
    df_ca_true_1_10 = ca_res["df_ca"][ca_res["df_ca"]["ca-normal-recolonize?"] == True].copy()
    df_ca_true_1_10["r3"] = params.r3
    df_ca_true_10 = _assign_unique_run_ids(
        pd.concat([df_ca_true_nonbase, df_ca_true_1_10], ignore_index=True, sort=False),
        ["framework", "r3", "seed"],
    )
    sum_ca_true_10, _ = aggregate_mc_profiles_and_metrics(df_ca_true_10, group_cols=("framework", "r3"))
    sum_ca_true_10["framework"] = "CA_baseline_true"
    sum_ca_true_10["seed_set"] = "1..10 (n=10)"

    # Headline n=20 baseline rows at r3 = 2.2e-17 for reference
    sum_old_20, _ = aggregate_mc_profiles_and_metrics(df_base, group_cols=("framework", "r3"))
    sum_old_20["framework"] = sum_old_20["framework"].replace({"CA": "CA_ablation_false"})
    sum_old_20["seed_set"] = "1..20 baseline (n=20)"

    df_ca_true_20 = base_res["df_ca_true_20"].copy()
    df_ca_true_20["r3"] = params.r3
    sum_ca_true_20, _ = aggregate_mc_profiles_and_metrics(df_ca_true_20, group_cols=("framework", "r3"))
    sum_ca_true_20["framework"] = "CA_baseline_true"
    sum_ca_true_20["seed_set"] = "1..20 baseline (n=20)"

    # Solve planar PDE coarse & fine at the exact 5 r3 values for both Windows A and B
    t_eval = np.linspace(0.0, 2.0e7, 201)
    r3_vals = [1.1e-18, 2.2e-18, 1.1e-17, 2.2e-17, 4.4e-17]
    pde_rows = []
    for r3_v in r3_vals:
        p = ModelParams(
            r1=params.r1, d1=params.d1, r2=params.r2, K1=params.K1, K2=params.K2,
            D2=params.D2, r3=r3_v, d3=params.d3, D3=params.D3,
        )
        for lbl, npts in [("PDE_coarse_dx0.02", 80), ("PDE_fine_dx0.0025", 640)]:
            x, dx = make_grid("planar", npts, 1.60)
            ic = initial_conditions_planar(x, p)
            sol = solve_mol("planar", x, dx, ic, t_eval, p, method="BDF", rtol=1e-9, atol=1e-11)
            met = _compute_pde_window_metrics(x, t_eval, sol["N1"], sol["N2"], p, lbl)
            pde_rows.append(
                {
                    "framework": lbl,
                    "r3": r3_v,
                    "delta1": p.delta1,
                    "seed_set": "deterministic",
                    "total_runs": 1,
                    "speed_winA_mm_day_mean": met["speed_winA_mm_day_mean"],
                    "speed_winA_mm_day_ci95": np.nan,
                    "speed_winA_mm_day_valid_n": 1,
                    "speed_winA_mm_day_undef_frac": 0.0,
                    "speed_winB_mm_day_mean": met["speed_winB_mm_day_mean"],
                    "speed_winB_mm_day_ci95": np.nan,
                    "speed_winB_mm_day_valid_n": 1,
                    "x_n2_final_cm_mean": met["x_n2_final_cm_mean"],
                    "x_n1_final_cm_mean": met["x_n1_final_cm_mean"],
                    "x_n1_final_cm_valid_n": 1,
                    "gap_final_cm_mean": met["gap_final_cm_mean"],
                    "gap_final_cm_ci95": np.nan,
                    "gap_final_cm_valid_n": 1,
                    "gap_final_cm_undef_frac": 0.0,
                    "gap_winA_mean_cm_mean": met["gap_winA_mean_cm_mean"],
                    "gap_winB_mean_cm_mean": met["gap_winB_mean_cm_mean"],
                    "n1_undef_tick_frac": 0.0,
                    "gap_undef_tick_frac": 0.0,
                }
            )

    df_mc = pd.concat([sum_old_10, sum_ca_true_10, sum_old_20, sum_ca_true_20], ignore_index=True, sort=False)
    df_mc["delta1"] = (params.d1 / params.d3) * (df_mc["r3"] / params.r1) * params.K2
    df_all = pd.concat([pd.DataFrame(pde_rows), df_mc], ignore_index=True, sort=False)
    df_all = df_all.sort_values(["framework", "delta1", "seed_set"]).reset_index(drop=True)
    df_all.to_csv(DATA_DIR / "r3_sweep_summary.csv", index=False)
    return df_all


def analyze_capacity_sweep(base_res: dict) -> pd.DataFrame:
    """Combine non-baseline 10-seed capacity runs with ABM M_cap=10 baseline (n=10 & n=20)."""
    df_cap = read_behaviorspace_table(OUTPUT_DIR / "mc_capacity_10seeds.csv")
    df_base_abm = base_res["df_base"][base_res["df_base"]["framework"] == "ABM"].copy()
    df_base_abm["patch-capacity"] = 10

    df_10 = _assign_unique_run_ids(
        pd.concat(
            [df_cap, df_base_abm[df_base_abm["seed"] <= 10]],
            ignore_index=True,
            sort=False,
        ),
        ["patch-capacity", "seed"],
    )
    sum_10, _ = aggregate_mc_profiles_and_metrics(df_10, group_cols=("patch-capacity",))
    sum_10["seed_set"] = "1..10 (n=10)"

    sum_20, _ = aggregate_mc_profiles_and_metrics(df_base_abm, group_cols=("patch-capacity",))
    sum_20["seed_set"] = "1..20 baseline (n=20)"

    df_out = pd.concat([sum_10, sum_20], ignore_index=True, sort=False)
    v_fine_a = base_res["row_fine"]["speed_winA_mm_day_mean"]
    v_coarse_a = base_res["row_coarse"]["speed_winA_mm_day_mean"]
    v_fine_b = base_res["row_fine"]["speed_winB_mm_day_mean"]
    v_coarse_b = base_res["row_coarse"]["speed_winB_mm_day_mean"]

    df_out["ratio_to_pde_fine_winA"] = df_out["speed_winA_mm_day_mean"] / v_fine_a
    df_out["ratio_to_pde_coarse_winA"] = df_out["speed_winA_mm_day_mean"] / v_coarse_a
    df_out["ratio_to_pde_fine_winB"] = df_out["speed_winB_mm_day_mean"] / v_fine_b
    df_out["ratio_to_pde_coarse_winB"] = df_out["speed_winB_mm_day_mean"] / v_coarse_b
    df_out = df_out.sort_values(["patch-capacity", "seed_set"]).reset_index(drop=True)
    df_out.to_csv(DATA_DIR / "capacity_sweep_summary.csv", index=False)
    return df_out


def make_mc_figures(
    params: ModelParams,
    pde_npz: dict,
    log_df: pd.DataFrame,
    ca_res: dict,
    base_res: dict,
    r3_df: pd.DataFrame,
    cap_df: pd.DataFrame,
) -> list[dict]:
    """Generate IEEE-sized standalone Monte Carlo comparison figures (.png and .pdf) with seed counts in every legend."""
    plt.rcParams.update(
        {
            "font.size": 7.3,
            "axes.titlesize": 7.9,
            "axes.labelsize": 7.3,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "figure.dpi": 250,
            "pdf.fonttype": 42,
        }
    )
    entries = []
    legend_log: dict[str, list[str]] = {}

    def _save_both(fig: plt.Figure, stem: str) -> Path:
        p_png = FIG_DIR / f"{stem}.png"
        p_pdf = FIG_DIR / f"{stem}.pdf"
        fig.savefig(p_png, dpi=300)
        fig.savefig(p_pdf)
        return p_png

    # 1. CA Ablation (t=2e7 s eta1 profiles) + Logistic Finite-Size Diagnostic
    # Sized for single IEEE column (3.5 in wide, stacked 2x1 so fonts remain >= 7 pt)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.45), constrained_layout=True)
    x_c = pde_npz["x_coarse"]
    x_f = pde_npz["x_fine"]
    ax1.plot(x_f, pde_npz["N1_fine"][-1] / params.K1, color="black", lw=1.5, label="PDE fine (dx=0.0025 cm)")
    ax1.plot(x_c, pde_npz["N1_coarse"][-1] / params.K1, color="#555555", ls="--", lw=1.2, label="PDE coarse (dx=0.02 cm)")

    profs_ca = ca_res["profs_ca"]
    for flag, lbl, col, ls in [
        (True, "CA baseline (recol=true, n=10)", "#2ca02c", "-"),
        (False, "CA ablation (recol=false, n=10)", "#d62728", "--"),
    ]:
        sub = profs_ca[(profs_ca["ca-normal-recolonize?"] == flag) & (profs_ca["step"] == 2000)].sort_values("x_cm")
        m = sub["eta1_mean"].to_numpy()
        ci = sub["eta1_ci95"].to_numpy()
        ax1.plot(sub["x_cm"], m, color=col, ls=ls, lw=1.5, label=lbl)
        ax1.fill_between(sub["x_cm"], m - ci, m + ci, color=col, alpha=0.18)

    ax1.axhline(0.5, color="#888888", ls=":", lw=0.9)
    ax1.text(0.04, 0.44, r"Threshold $\eta_1 = 0.5$", fontsize=7.0, color="#555555")
    ax1.axvline(1.2, color="#aaaaaa", ls="-.", lw=0.8)
    ax1.text(1.58, 0.22, "Far-field\n" + r"($x \geq 1.2$ cm)", fontsize=7.0, color="#555555", ha="right", va="bottom")
    ax1.set_xlim(0.0, 1.60)
    ax1.set_ylim(-0.02, 1.06)
    ax1.set_xlabel("Position x (cm)")
    ax1.set_ylabel(r"Normalized $\eta_1 = N_1/K_1$")
    ax1.set_title(r"CA Ablation ($t = 2\times 10^7$ s): Normal Survival")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", framealpha=0.92, handlelength=1.5, borderpad=0.28, labelspacing=0.25)

    cap_sub = log_df[log_df["experiment"] == "logistic_diag_cap"].sort_values("patch_capacity")
    dt_sub = log_df[log_df["experiment"] == "logistic_diag_dt"].iloc[0]
    inv_m = 1.0 / cap_sub["patch_capacity"].to_numpy(dtype=float)
    ax2.errorbar(
        inv_m,
        cap_sub["mean_eta"],
        yerr=cap_sub["ci95_eta"],
        fmt="o-",
        color="#1f77b4",
        ms=4.0,
        capsize=3,
        lw=1.4,
        label=r"ABM ($\Delta t = 10^4$ s, n=10)",
    )
    ax2.errorbar(
        [1.0 / float(dt_sub["patch_capacity"])],
        [dt_sub["mean_eta"]],
        yerr=[dt_sub["ci95_eta"]],
        fmt="s",
        color="#ff7f0e",
        ms=5.2,
        capsize=3,
        label=r"ABM ($M_{\mathrm{cap}}=10$, halved $\Delta t$, n=10)",
    )
    ax2.axhline(
        cap_sub["analytic_eta"].iloc[0],
        color="black",
        ls="--",
        lw=1.2,
        label=f"Analytic ({cap_sub['analytic_eta'].iloc[0]:.5f})",
    )
    annot_cfg = {
        40: ((4, 7), "left", "bottom"),
        20: ((6, -12), "left", "top"),
        10: ((8, -6), "left", "top"),
        5: ((10, 16), "right", "bottom"),
    }
    for _, r in cap_sub.iterrows():
        mval = int(r["patch_capacity"])
        xyoff, ha, va = annot_cfg.get(mval, ((6, 4), "left", "bottom"))
        ax2.annotate(
            f"M={mval} ({r['rel_shortfall_pct']:+.2f}%)",
            (1.0 / r["patch_capacity"], r["mean_eta"]),
            textcoords="offset points",
            xytext=xyoff,
            ha=ha,
            va=va,
            fontsize=7.0,
        )
    ax2.set_xlim(0.0, 0.23)
    ax2.set_ylim(0.374, 0.409)
    ax2.set_xlabel(r"Inverse patch capacity $1 / M_{\mathrm{cap}}$")
    ax2.set_ylabel(r"Mean $\eta_1$ at $t = 10^6$ s")
    ax2.set_title(r"Logistic Diagnostic ($M_{\mathrm{cap}}$ vs. $\Delta t$)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", framealpha=0.92, handlelength=1.5, borderpad=0.28, labelspacing=0.25)

    p1 = _save_both(fig, "ca_ablation_and_logistic")
    legend_log["ca_ablation_and_logistic.top"] = ax1.get_legend_handles_labels()[1]
    legend_log["ca_ablation_and_logistic.bot"] = ax2.get_legend_handles_labels()[1]
    plt.close(fig)
    entries.append(
        {
            "file": p1.name,
            "title": "CA Normal-Recolonization Ablation and Logistic Finite-Size Diagnostic",
            "caption": (
                "Top: normal cell fraction eta1(x) at t = 2e7 s (CA recolonize=false loses normal "
                "front across all 10/10 runs, x>=1.2 mean 0.068 and x=1.59 mean 0.135; CA recolonize=true "
                "maintains gap 0.418 cm and x>=1.2 mean 0.513 [0.625 at x=1.59] vs. PDE fine 0.817 [0.891 at x=1.60 cm]). "
                "Bottom: well-mixed ABM logistic growth at t = 1e6 s (n=10 seeds) increases toward analytic 0.40461 "
                "as M_cap increases (5->40), whereas halving dt to 5000 s shows no improvement (-3.53% vs -3.11%)."
            ),
        }
    )

    # 2. Baseline 4-Way Profiles at t=1e7 & 2e7 s + Front Trajectories & Gap (CA baseline=true, ABM, PDE)
    # Sized for full IEEE two-column width (7.16 in, compact ~3.8 in height)
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.80), constrained_layout=True)
    profs_b = base_res["profs_base"]
    profs_ct = base_res["profs_ca_true_20"]
    times_pde = pde_npz["times"]

    for col_idx, (t_s, step_s, idx_pde, panel_title) in enumerate(
        [(1.0e7, 1000, 100, r"Spatial Profiles at $t = 1.0 \times 10^7$ s"),
         (2.0e7, 2000, 200, r"Spatial Profiles at $t = 2.0 \times 10^7$ s")]
    ):
        ax = axes[0, col_idx]
        ax.plot(x_f, pde_npz["N1_fine"][idx_pde] / params.K1, color="black", lw=1.4, label=r"PDE fine ($\eta_1, \eta_2$)")
        ax.plot(x_f, pde_npz["N2_fine"][idx_pde] / params.K2, color="black", lw=1.4)
        ax.plot(x_f, pde_npz["L_fine"][idx_pde] / params.L0, color="black", lw=1.1, ls=":", label=r"PDE fine ($L/L_0$)")

        ax.plot(x_c, pde_npz["N1_coarse"][idx_pde] / params.K1, color="#666666", lw=1.0, ls="--")
        ax.plot(x_c, pde_npz["N2_coarse"][idx_pde] / params.K2, color="#666666", lw=1.0, ls="--", label="PDE coarse (dx=0.02)")

        abm_sub = profs_b[(profs_b["framework"] == "ABM") & (profs_b["step"] == step_s)].sort_values("x_cm")
        ca_sub = profs_ct[profs_ct["step"] == step_s].sort_values("x_cm")
        for sub, lbl, col in [
            (abm_sub, "ABM (M=10, n=20)", "#1f77b4"),
            (ca_sub, "CA (recol=true, n=20)", "#2ca02c"),
        ]:
            xv = sub["x_cm"].to_numpy()
            for field, ls in [("eta1", "-"), ("eta2", "-"), ("acid", ":")]:
                m = sub[f"{field}_mean"].to_numpy()
                ci = sub[f"{field}_ci95"].to_numpy()
                if field == "acid":
                    m = m / params.L0
                    ci = ci / params.L0
                lab = lbl if field == "eta2" else None
                ax.plot(xv, m, color=col, lw=1.3 if field != "acid" else 1.0, ls=ls, label=lab)
                ax.fill_between(xv, m - ci, m + ci, color=col, alpha=0.14)

        ax.axhline(0.5, color="#999999", lw=0.8, ls="-.")
        ax.text(1.57, 0.525, r"$\eta=0.5$", fontsize=7.0, ha="right", color="#555555")
        ax.set_xlim(0.0, 1.60)
        ax.set_ylim(-0.03, 1.06)
        ax.set_xlabel("Position x (cm)")
        ax.set_ylabel(r"Normalized $\eta_1, \eta_2, L/L_0$")
        ax.set_title(panel_title)
        ax.grid(True, alpha=0.25)
        if col_idx == 0:
            ax.legend(
                loc="lower left",
                framealpha=0.92,
                handlelength=1.3,
                borderpad=0.18,
                labelspacing=0.15,
            )

    # Bottom-left: Front trajectories x_n2(t) and x_n1(t)
    axf = axes[1, 0]
    rf = base_res["row_fine"]
    rc = base_res["row_coarse"]
    axf.axvspan(5.0e6, 2.0e7, color="#e8f4fa", alpha=0.7, label="Win A [5e6, 2e7] s")
    axf.axvspan(1.2e7, 2.0e7, color="#d0e8f5", alpha=0.65, label="Win B [1.2e7, 2e7] s")
    axf.plot(times_pde, rf["x_n2"], color="black", lw=1.5, label=r"PDE fine ($x_{N2}, x_{N1}$)")
    axf.plot(times_pde, rf["x_n1"], color="black", lw=1.5, ls="-")
    axf.plot(times_pde, rc["x_n2"], color="#666666", lw=1.0, ls="--", label="PDE coarse (dx=0.02)")
    axf.plot(times_pde, rc["x_n1"], color="#666666", lw=1.0, ls="--")

    df_b = base_res["df_base"]
    df_ct = base_res["df_ca_true_20"]
    dx = 0.02
    x_grid = (np.arange(80) + 0.5) * dx
    model_traj_srcs = [
        (df_b[df_b["framework"] == "ABM"], "#1f77b4", "ABM (M=10, n=20)"),
        (df_ct, "#2ca02c", "CA (recol=true, n=20)"),
    ]
    for sub_fw, col, lbl in model_traj_srcs:
        steps = sorted(sub_fw["[step]"].unique())
        t_arr = np.array(steps, dtype=float) * 1.0e4
        m2, c2, m1, c1 = [], [], [], []
        for st in steps:
            g = sub_fw[sub_fw["[step]"] == st]
            x2_s = [front_position(x_grid, parse_netlogo_list(v), 0.5, "falling") for v in g["col-eta2"]]
            x1_s = [front_position(x_grid, parse_netlogo_list(v), 0.5, "rising") for v in g["col-eta1"]]
            s2 = mean_and_ci(x2_s)
            s1 = mean_and_ci(x1_s)
            m2.append(s2["mean"]); c2.append(s2["ci95"])
            m1.append(s1["mean"] if s1["valid_n"] >= max(2, s1["total_n"] // 2) else np.nan)
            c1.append(s1["ci95"] if s1["valid_n"] >= max(2, s1["total_n"] // 2) else np.nan)
        m2, c2, m1, c1 = map(np.array, (m2, c2, m1, c1))
        axf.plot(t_arr, m2, color=col, lw=1.4, label=lbl)
        axf.fill_between(t_arr, m2 - c2, m2 + c2, color=col, alpha=0.18)
        axf.plot(t_arr, m1, color=col, lw=1.2, ls="-.")
        axf.fill_between(t_arr, m1 - c1, m1 + c1, color=col, alpha=0.12)

    axf.set_xlim(0.0, 2.0e7)
    axf.set_ylim(0.15, 1.65)
    axf.set_xlabel("Time t (s)")
    axf.set_ylabel(r"Front position ($\eta=0.5$, cm)")
    axf.set_title(r"Invasion Front Trajectories ($x_{N2}$ lower, $x_{N1}$ upper)")
    axf.grid(True, alpha=0.25)
    axf.legend(
        loc="upper left",
        ncol=2,
        columnspacing=0.65,
        framealpha=0.92,
        handlelength=1.3,
        borderpad=0.18,
        labelspacing=0.15,
    )

    # Bottom-right: Interstitial gap vs time
    axg = axes[1, 1]
    axg.plot(times_pde, rf["gaps"], color="black", lw=1.5, label="PDE fine (dx=0.0025)")
    axg.plot(times_pde, rc["gaps"], color="#666666", lw=1.1, ls="--", label="PDE coarse (dx=0.02)")
    for sub_fw, col, lbl in model_traj_srcs:
        steps = sorted(sub_fw["[step]"].unique())
        t_arr = np.array(steps, dtype=float) * 1.0e4
        mg, cg = [], []
        for st in steps:
            g = sub_fw[sub_fw["[step]"] == st]
            x2_s = np.array([front_position(x_grid, parse_netlogo_list(v), 0.5, "falling") for v in g["col-eta2"]])
            x1_s = np.array([front_position(x_grid, parse_netlogo_list(v), 0.5, "rising") for v in g["col-eta1"]])
            sg = mean_and_ci(x1_s - x2_s)
            mg.append(sg["mean"] if sg["valid_n"] >= max(2, sg["total_n"] // 2) else np.nan)
            cg.append(sg["ci95"] if sg["valid_n"] >= max(2, sg["total_n"] // 2) else np.nan)
        mg, cg = np.array(mg), np.array(cg)
        axg.plot(t_arr, mg, color=col, lw=1.4, label=lbl)
        axg.fill_between(t_arr, mg - cg, mg + cg, color=col, alpha=0.18)

    axg.set_xlim(0.0, 2.02e7)
    axg.set_ylim(0.0, 0.53)
    axg.set_xlabel("Time t (s)")
    axg.set_ylabel(r"Interstitial gap $x_{N1} - x_{N2}$ (cm)")
    axg.set_title("Unsteady Interstitial Gap Evolution (0% Censored)")
    axg.grid(True, alpha=0.25)
    axg.legend(loc="lower right", framealpha=0.92, handlelength=1.4, borderpad=0.18, labelspacing=0.15)

    p2 = _save_both(fig, "baseline_profiles_and_fronts")
    legend_log["baseline_profiles_and_fronts.tl"] = axes[0, 0].get_legend_handles_labels()[1]
    legend_log["baseline_profiles_and_fronts.bl"] = axf.get_legend_handles_labels()[1]
    legend_log["baseline_profiles_and_fronts.br"] = axg.get_legend_handles_labels()[1]
    plt.close(fig)
    entries.append(
        {
            "file": p2.name,
            "title": "Baseline Planar Profiles, Invasion Fronts, and Interstitial Gap (4-Way Comparison)",
            "caption": (
                "Top: y-averaged eta1, eta2, and L/L0 profiles at t = 1e7 s and t = 2e7 s comparing PDE fine "
                "(dx=0.0025), PDE coarse (dx=0.02), ABM (M=10, n=20 seeds), and CA baseline recolonize=true (n=20 seeds). "
                "Bottom left: front positions x_N2 and x_N1 over [0, 2e7] s with fit Windows A and B shaded. "
                "Bottom right: interstitial gap evolution (CA gap near 0.42 cm reflects cancellation of two ~+0.2 cm front offsets)."
            ),
        }
    )

    # 3. r3/delta1 Sensitivity Sweep & ABM Patch-Capacity Sweep
    # Sized for full IEEE two-column width (7.16 in, compact ~3.8 in height)
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.80), constrained_layout=True)

    # Left column: delta1 sensitivity (n=10 uniform seed slice for MC, CA true solid + CA false dashed ablation)
    r3_plot = r3_df[r3_df["seed_set"].isin(["deterministic", "1..10 (n=10)"])]
    style_map = {
        "PDE_fine_dx0.0025": ("PDE fine (dx=0.0025)", "black", "-", None),
        "PDE_coarse_dx0.02": ("PDE coarse (dx=0.02)", "#555555", "--", None),
        "ABM": ("ABM (M=10, n=10)", "#1f77b4", "-o", 3.8),
        "CA_baseline_true": ("CA (recol=true, n=10)", "#2ca02c", "-s", 3.8),
        "CA_ablation_false": ("CA (recol=false, n=10)", "#d62728", "--x", 4.0),
    }
    for fw, (lbl, col, fmt, ms) in style_map.items():
        sub = r3_plot[r3_plot["framework"] == fw].sort_values("delta1")
        d1 = sub["delta1"].to_numpy()
        if fmt in ("-", "--"):
            axes[0, 0].plot(d1, sub["speed_winA_mm_day_mean"], color=col, ls=fmt, lw=1.4, marker="^", ms=3.5, label=lbl)
            axes[1, 0].plot(d1, sub["gap_final_cm_mean"], color=col, ls=fmt, lw=1.4, marker="^", ms=3.5, label=lbl)
        else:
            alpha_line = 0.85 if fw == "CA_ablation_false" else 1.0
            lw_line = 1.1 if fw == "CA_ablation_false" else 1.4
            axes[0, 0].errorbar(
                d1, sub["speed_winA_mm_day_mean"], yerr=sub["speed_winA_mm_day_ci95"],
                fmt=fmt, color=col, ms=ms, capsize=2.2, lw=lw_line, alpha=alpha_line, label=lbl,
            )
            valid_g = sub["gap_final_cm_mean"].notna()
            if fw == "CA_baseline_true":
                gap_lbl = "CA (recol=true, n=10/10/10/10/5)"
            elif fw == "CA_ablation_false":
                gap_lbl = "CA (recol=false, n=10/10/7/0/0)"
            else:
                gap_lbl = lbl
            axes[1, 0].errorbar(
                d1[valid_g],
                sub.loc[valid_g, "gap_final_cm_mean"],
                yerr=sub.loc[valid_g, "gap_final_cm_ci95"],
                fmt=fmt,
                color=col,
                ms=ms,
                capsize=2.2,
                lw=lw_line,
                alpha=alpha_line,
                label=gap_lbl,
            )

    axes[0, 0].axhline(base_res["v_inf_mm_day"], color="#444444", ls=":", lw=1.0, label=r"Fisher limit $v_\infty$ (ref)")
    axes[0, 0].axvline(1.0, color="#888888", ls="-.", lw=0.9)
    axes[0, 0].text(
        1.08, 0.036, r"$\delta_1 = 1$", fontsize=7.0, color="#555555",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.8),
    )
    axes[1, 0].axvline(1.0, color="#888888", ls="-.", lw=0.9)
    axes[1, 0].text(
        1.08, 0.63, r"$\delta_1 = 1$", fontsize=7.0, color="#555555",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.8),
    )
    axes[1, 0].axhline(0.0, color="#666666", ls=":", lw=1.0, label="Zero gap (0 cm)")
    for ax in (axes[0, 0], axes[1, 0]):
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1.0, 5.0, 10.0, 20.0])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel(r"Acid aggression $\delta_1 = d_1 r_3 K_2 / (d_3 r_1)$ ($r_3$ sweep)")
        ax.grid(True, alpha=0.25)
    axes[0, 0].set_ylim(-0.005, 0.0395)
    axes[0, 0].set_ylabel("Tumor speed, Win A (mm/day)")
    axes[0, 0].set_title(r"Sensitivity to $\delta_1$ ($r_3$): Tumor Speed (Window A)")
    axes[0, 0].legend(
        loc="lower right",
        ncol=1,
        framealpha=0.92,
        handlelength=1.3,
        borderpad=0.18,
        labelspacing=0.14,
    )
    axes[1, 0].set_ylim(-0.36, 0.74)
    axes[1, 0].set_ylabel("Final gap at t = 2e7 s (cm)")
    axes[1, 0].set_title(r"Sensitivity to $\delta_1$: Interstitial Gap ($\delta_1=1$ Transition)")
    axes[1, 0].legend(
        loc="lower right",
        ncol=1,
        framealpha=0.92,
        handlelength=1.3,
        borderpad=0.18,
        labelspacing=0.14,
    )

    # Right column: ABM Capacity sweep (Window A matched strictly to Window-A PDE lines)
    cap_10 = cap_df[cap_df["seed_set"] == "1..10 (n=10)"].sort_values("patch-capacity")
    cap_20 = cap_df[cap_df["seed_set"] == "1..20 baseline (n=20)"].iloc[0]
    mcaps = cap_10["patch-capacity"].to_numpy()

    axes[0, 1].errorbar(mcaps, cap_10["speed_winA_mm_day_mean"], yerr=cap_10["speed_winA_mm_day_ci95"], fmt="o-", color="#1f77b4", ms=4.2, capsize=3, lw=1.5, label="ABM Win A (n=10)")
    axes[0, 1].errorbar([10], [cap_20["speed_winA_mm_day_mean"]], yerr=[cap_20["speed_winA_mm_day_ci95"]], fmt="D", color="#084594", ms=5.0, capsize=3, label="ABM Win A (n=20)")
    axes[0, 1].axhline(base_res["row_coarse"]["speed_winA_mm_day_mean"], color="#555555", ls="--", lw=1.2, label="PDE coarse Win A (dx=0.02)")
    axes[0, 1].axhline(base_res["row_fine"]["speed_winA_mm_day_mean"], color="black", ls="-", lw=1.4, label="PDE fine Win A (dx=0.0025)")

    axes[1, 1].errorbar(mcaps, cap_10["gap_final_cm_mean"], yerr=cap_10["gap_final_cm_ci95"], fmt="o-", color="#1f77b4", ms=4.2, capsize=3, lw=1.5, label="ABM final gap (n=10)")
    axes[1, 1].errorbar([10], [cap_20["gap_final_cm_mean"]], yerr=[cap_20["gap_final_cm_ci95"]], fmt="D", color="#084594", ms=5.0, capsize=3, label="ABM final gap (n=20)")
    axes[1, 1].axhline(base_res["row_coarse"]["gap_final_cm_mean"], color="#555555", ls="--", lw=1.2, label="PDE coarse gap (2e7 s)")
    axes[1, 1].axhline(base_res["row_fine"]["gap_final_cm_mean"], color="black", ls="-", lw=1.4, label="PDE fine gap (2e7 s)")

    for ax in (axes[0, 1], axes[1, 1]):
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 40])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(r"ABM patch capacity $M_{\mathrm{cap}}$ (cells/patch)")
        ax.grid(True, alpha=0.25)
    axes[0, 1].set_ylabel("Tumor speed, Win A (mm/day)")
    axes[0, 1].set_title(r"ABM Capacity Sweep: Window-A Speed")
    axes[0, 1].legend(loc="lower right", framealpha=0.92, handlelength=1.4, borderpad=0.18, labelspacing=0.15)
    axes[1, 1].set_ylabel("Final gap at t = 2e7 s (cm)")
    axes[1, 1].set_title(r"ABM Capacity Sweep: Interstitial Gap")
    axes[1, 1].legend(loc="upper right", framealpha=0.92, handlelength=1.4, borderpad=0.18, labelspacing=0.15)

    p3 = _save_both(fig, "r3_sensitivity_and_capacity_sweeps")
    legend_log["r3_sensitivity_and_capacity_sweeps.tl"] = axes[0, 0].get_legend_handles_labels()[1]
    legend_log["r3_sensitivity_and_capacity_sweeps.bl"] = axes[1, 0].get_legend_handles_labels()[1]
    legend_log["r3_sensitivity_and_capacity_sweeps.tr"] = axes[0, 1].get_legend_handles_labels()[1]
    legend_log["r3_sensitivity_and_capacity_sweeps.br"] = axes[1, 1].get_legend_handles_labels()[1]
    plt.close(fig)
    print("FIG_LEGENDS_BEGIN")
    for k, labs in legend_log.items():
        print(f"  {k}: {labs}")
    print("FIG_LEGENDS_END")
    entries.append(
        {
            "file": p3.name,
            "title": "Acid Production (delta1) Sensitivity and ABM Patch-Capacity Sweeps",
            "caption": (
                "Left: response across delta1 in {0.5, 1, 5, 10, 20} (n=10 seeds) for PDE fine/coarse, ABM, and CA "
                "(recolonize=true baseline solid green; recolonize=false ablation dashed red where defined). "
                "Right: Window-A ABM tumor speed and final gap across M_cap in {5, 10, 20, 40} (n=10; diamond n=20 at M=10) "
                "compared directly to Window-A PDE coarse and PDE fine references."
            ),
        }
    )

    return entries


def update_figure_index(new_entries: list[dict]) -> None:
    """Append or replace Monte Carlo figure rows inside results/FIGURE_INDEX.md without duplicates."""
    existing = FIG_INDEX_PATH.read_text(encoding="utf-8") if FIG_INDEX_PATH.exists() else "# Figure Index\n"
    marker = "## Monte Carlo & Cross-Validation Figures"
    if marker in existing:
        existing = existing[: existing.index(marker)].rstrip() + "\n"
    rows = []
    param_map = {
        "ca_ablation_and_logistic.png": ("CA recolonize in {true (baseline), false (ablation)}; ABM M_cap in {5,10,20,40}, dt in {5000,10000}", "Seeds 1..10"),
        "baseline_profiles_and_fronts.png": ("Planar baseline delta1=10, M_cap=10 (ABM), CA recolonize=true", "Seeds 1..20"),
        "r3_sensitivity_and_capacity_sweeps.png": ("delta1 in {0.5,1,5,10,20} (r3 sweep); ABM M_cap in {5,10,20,40}", "Seeds 1..10 (+ 1..20 baseline)"),
    }
    for e in new_entries:
        pstr, sstr = param_map.get(e["file"], ("MC + PDE cross-validation", "MC ensemble"))
        rows.append(
            f"| `results/figures/{e['file']}` | `python/studies/run_mc_analysis.py` | {pstr} | {sstr} | {e['caption']} |"
        )
    # Keep PDE/baseline table intact and append Monte Carlo section cleanly
    lines = [existing.rstrip(), "", marker, "", "| Figure File | Generating Script | Parameters | Seed | Caption Draft |", "| :--- | :--- | :--- | :--- | :--- |"]
    lines.extend(rows)
    FIG_INDEX_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    params = ModelParams()
    pde_npz = dict(np.load(DATA_DIR / "planar_pde_baseline.npz"))

    # Copy/format radial verification summary for unified results/data traceability
    df_rad = pd.read_csv(DATA_DIR / "radial_mol_cn_verification.csv")
    df_rad.to_csv(DATA_DIR / "radial_verification_summary.csv", index=False)

    log_df = analyze_logistic_diagnostics(params)
    ca_res = analyze_ca_ablation(params, pde_npz)
    base_res = analyze_baseline_and_profiles(params, pde_npz, ca_res)
    r3_df = analyze_r3_sensitivity(params, ca_res, base_res)
    cap_df = analyze_capacity_sweep(base_res)

    entries = make_mc_figures(params, pde_npz, log_df, ca_res, base_res, r3_df, cap_df)
    update_figure_index(entries)

    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        src = FIG_DIR / f"pde_convergence_and_cfl.{ext}"
        if src.exists():
            shutil.copy2(src, REPORT_FIG_DIR / src.name)
    for e in entries:
        stem = Path(e["file"]).stem
        if stem == "ca_ablation_and_logistic":
            continue
        for ext in ("png", "pdf"):
            src = FIG_DIR / f"{stem}.{ext}"
            if src.exists():
                shutil.copy2(src, REPORT_FIG_DIR / src.name)
    for stem in ("ca_ablation_and_logistic",):
        for ext in ("png", "pdf"):
            stale = REPORT_FIG_DIR / f"{stem}.{ext}"
            if stale.exists():
                stale.unlink()

    print("Saved Monte Carlo analysis tables & figures:")
    for e in entries:
        print(" -", e["file"])


if __name__ == "__main__":
    main()
