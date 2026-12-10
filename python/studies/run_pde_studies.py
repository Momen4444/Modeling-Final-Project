"""Numerical PDE/ODE studies: ODE/PDE convergence, CFL stability, MoL cross-check, and planar r3 sweep."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from analysis.metrics import (
    estimate_front_speed,
    front_position,
    gap_width,
    method_of_images_gaussian,
    relative_errors,
)
from solvers.pde_model import (
    ModelParams,
    initial_conditions_planar,
    initial_conditions_radial,
    make_grid,
    solve_cn_clean,
    solve_explicit,
    solve_mol,
    solve_well_mixed_ode,
)

DATA_DIR = REPO_ROOT / "results" / "data"
FIG_DIR = REPO_ROOT / "results" / "figures"
XLSX_PATH = DATA_DIR / "Crank-Nicholson Error Calculation.xlsx"


def load_excel_mol_and_cn_openpyxl() -> tuple[dict, dict]:
    """Load tabulated MoL (cols A..E) and CN (cols H..L) from repo Excel using openpyxl."""
    wb = openpyxl.load_workbook(XLSX_PATH, data_only=True, read_only=True)
    ws = wb["Sheet1"]
    rows = []
    for r_idx, row in enumerate(ws.iter_rows(min_row=3, max_row=608, min_col=1, max_col=12, values_only=True), start=3):
        rows.append(row)
    wb.close()
    assert len(rows) == 606
    nr, n_snaps = 101, 6
    mol = {k: np.zeros((nr, n_snaps)) for k in ("t", "r", "Nn", "Nt", "Ch")}
    cn = {k: np.zeros((nr, n_snaps)) for k in ("t", "r", "Nn", "Nt", "Ch")}
    for b in range(n_snaps):
        blk = rows[b * nr : (b + 1) * nr]
        mol["t"][:, b] = [float(x[0]) for x in blk]
        mol["r"][:, b] = [float(x[1]) for x in blk]
        mol["Nn"][:, b] = [float(x[2]) for x in blk]
        mol["Nt"][:, b] = [float(x[3]) for x in blk]
        mol["Ch"][:, b] = [float(x[4]) for x in blk]
        cn["r"][:, b] = [float(x[7]) for x in blk]
        cn["t"][:, b] = [float(x[8]) for x in blk]
        cn["Nn"][:, b] = [float(x[9]) for x in blk]
        cn["Nt"][:, b] = [float(x[10]) for x in blk]
        cn["Ch"][:, b] = [float(x[11]) for x in blk]
    return mol, cn


def study_1_well_mixed_ode_convergence(params: ModelParams) -> pd.DataFrame:
    """Order-1 (Euler) and Order-2 (RK2) verification on the well-mixed 0D ODE (D=0)."""
    ic = (params.K1, 0.1 * params.K2, 0.0)
    t_final = 1.0e6
    _, ref = solve_well_mixed_ode("radau", ic, 0.0, t_final, params)
    scale = np.array([params.K1, params.K2, params.L0])

    dts = [4000.0, 2000.0, 1000.0, 500.0, 250.0, 100.0]
    records = []
    for dt in dts:
        _, ye = solve_well_mixed_ode("euler", ic, dt, t_final, params)
        _, yr = solve_well_mixed_ode("rk2", ic, dt, t_final, params)
        rel_e = np.linalg.norm((ye - ref) / scale) / np.linalg.norm(ref / scale)
        rel_r = np.linalg.norm((yr - ref) / scale) / np.linalg.norm(ref / scale)
        records.append(
            {
                "dt_s": dt,
                "steps": int(round(t_final / dt)),
                "euler_rel_l2": rel_e,
                "rk2_rel_l2": rel_r,
                "euler_n1_rel": abs(ye[0] - ref[0]) / ref[0],
                "rk2_n1_rel": abs(yr[0] - ref[0]) / ref[0],
                "euler_l_rel": abs(ye[2] - ref[2]) / ref[2],
                "rk2_l_rel": abs(yr[2] - ref[2]) / ref[2],
            }
        )
    df = pd.DataFrame(records)
    df.to_csv(DATA_DIR / "ode_convergence.csv", index=False)
    return df


def study_2_radial_verification(params: ModelParams) -> dict:
    """Radial repo IC verification: fresh solve_ivp MoL vs Excel MoL, clean CN vs baseline CN, CFL scan."""
    r, dr = make_grid("radial", 101, 0.5)
    ic = initial_conditions_radial(r)
    t_snaps = np.array([0, 100, 200, 300, 400, 499, 500], dtype=float) * 1.0e4

    mol_bdf = solve_mol("radial", r, dr, ic, t_snaps, params, method="BDF", rtol=1e-10, atol=1e-12)
    mol_rad = solve_mol("radial", r, dr, ic, t_snaps, params, method="Radau", rtol=1e-10, atol=1e-12)
    cn_clean = solve_cn_clean("radial", r, dr, ic, 1.0e4, 5.0e6, params, save_times=t_snaps)

    excel_mol, excel_cn = load_excel_mol_and_cn_openpyxl()
    # Excel MoL snapshots correspond to indices [0, 1, 2, 3, 4, 6] of t_snaps (t=0..5e6 s)
    mol_idx_map = [0, 1, 2, 3, 4, 6]
    cn_idx_map = [0, 1, 2, 3, 4, 5]  # Excel CN stopped at n=499 (idx 5)

    cross_rows = []
    for b, mi in enumerate(mol_idx_map):
        ci = cn_idx_map[b]
        t_days_mol = t_snaps[mi] / 86400.0
        for field, ex_key in [("N1", "Nn"), ("N2", "Nt"), ("L", "Ch")]:
            pos_tol = 1e-20 if field == "L" else 0.0
            e_mol_vs_excel = relative_errors(mol_bdf[field][mi], excel_mol[ex_key][:, b], pos_tol=pos_tol)
            e_cn_vs_mol = relative_errors(cn_clean[field][mi], mol_bdf[field][mi], pos_tol=pos_tol)
            e_repo_cn_vs_mol = relative_errors(excel_cn[ex_key][:, b], mol_bdf[field][ci], pos_tol=pos_tol)
            cross_rows.append(
                {
                    "snap_idx": b,
                    "t_days_mol": t_days_mol,
                    "field": field,
                    "bdf_vs_excel_mol_l2": e_mol_vs_excel["rel_l2"],
                    "bdf_vs_excel_mol_linf": e_mol_vs_excel["rel_linf"],
                    "clean_cn_vs_bdf_l2": e_cn_vs_mol["rel_l2"],
                    "repo_cn_vs_bdf_l2": e_repo_cn_vs_mol["rel_l2"],
                }
            )
    df_cross = pd.DataFrame(cross_rows)
    df_cross.to_csv(DATA_DIR / "radial_mol_cn_verification.csv", index=False)

    # Radial Euler & RK2 CFL stability scan (measured limit between 1.5 s stable and 2.5 s unstable; dr^2/(2*D3) = 2.5 s)
    t_cfl = 100.0
    radial_dts = [0.25, 0.5, 0.75, 0.85, 1.0, 1.5, 2.5, 5.0]
    exact_times_rad = sorted({0.0} | {round(t_cfl / d) * d for d in radial_dts})
    mol_cfl_ref = solve_mol("radial", r, dr, ic, np.array(exact_times_rad), params, method="Radau", rtol=1e-10, atol=1e-12)
    cfl_rows = []
    for dt in radial_dts:
        t_achieved = round(t_cfl / dt) * dt
        ref_idx = int(np.argmin(np.abs(mol_cfl_ref["times"] - t_achieved)))
        for method in ("euler", "rk2"):
            res = solve_explicit(method, "radial", r, dr, ic, dt, t_achieved, params)
            l_err = relative_errors(res["L_final"], mol_cfl_ref["L"][ref_idx])["rel_l2"] if res["stable"] else float("nan")
            n1_err = relative_errors(res["N1_final"], mol_cfl_ref["N1"][ref_idx])["rel_l2"] if res["stable"] else float("nan")
            cfl_rows.append(
                {
                    "geometry": "radial",
                    "method": method,
                    "dt_s": dt,
                    "t_window_s": t_achieved,
                    "stable": res["stable"],
                    "completed_steps": res["completed_steps"],
                    "steps_for_5e6_s": int(round(5.0e6 / dt)),
                    "L_rel_l2_at_100s": l_err,
                    "N1_rel_l2_at_100s": n1_err,
                }
            )
    df_cfl = pd.DataFrame(cfl_rows)
    df_cfl.to_csv(DATA_DIR / "radial_cfl_scan.csv", index=False)

    # BDF vs Radau agreement summary
    bdf_rad_max = max(
        relative_errors(mol_bdf[f][-1], mol_rad[f][-1])["rel_l2"] for f in ("N1", "N2", "L")
    )
    return {
        "r": r,
        "mol_bdf": mol_bdf,
        "cn_clean": cn_clean,
        "excel_mol": excel_mol,
        "excel_cn": excel_cn,
        "bdf_vs_radau_max_l2": bdf_rad_max,
        "df_cross": df_cross,
        "df_cfl": df_cfl,
    }


def study_3_planar_cfl_and_convergence(params: ModelParams) -> dict:
    """Planar 1D Cartesian CFL scan (5-80 s) and sub-CFL spatial PDE convergence."""
    x, dx = make_grid("planar", 80, 1.60)
    ic = initial_conditions_planar(x, params)
    t_win = 8000.0
    planar_dts = [5.0, 10.0, 20.0, 35.0, 40.0, 42.0, 50.0, 80.0]
    exact_times_pl = sorted({0.0} | {round(t_win / d) * d for d in planar_dts})
    mol_ref = solve_mol("planar", x, dx, ic, np.array(exact_times_pl), params, method="Radau", rtol=1e-10, atol=1e-12)

    rows = []
    for dt in planar_dts:
        t_achieved = round(t_win / dt) * dt
        ref_idx = int(np.argmin(np.abs(mol_ref["times"] - t_achieved)))
        for method in ("euler", "rk2"):
            res = solve_explicit(method, "planar", x, dx, ic, dt, t_achieved, params)
            l_err = relative_errors(res["L_final"], mol_ref["L"][ref_idx])["rel_l2"] if res["stable"] else float("nan")
            n1_err = relative_errors(res["N1_final"], mol_ref["N1"][ref_idx])["rel_l2"] if res["stable"] else float("nan")
            n2_err = relative_errors(res["N2_final"], mol_ref["N2"][ref_idx])["rel_l2"] if res["stable"] else float("nan")
            rows.append(
                {
                    "geometry": "planar",
                    "method": method,
                    "dt_s": dt,
                    "t_window_s": t_achieved,
                    "stable": res["stable"],
                    "completed_steps": res["completed_steps"],
                    "steps_for_2e7_s": int(round(2.0e7 / dt)),
                    "L_rel_l2": l_err,
                    "N1_rel_l2": n1_err,
                    "N2_rel_l2": n2_err,
                }
            )
    df_cfl = pd.DataFrame(rows)
    df_cfl.to_csv(DATA_DIR / "planar_cfl_scan.csv", index=False)

    # Sub-CFL planar PDE temporal convergence (t = 2.0e5 s, dt in {20, 10, 5} s) + CN (dt=1e4 s)
    t_conv = 2.0e5
    mol_conv = solve_mol("planar", x, dx, ic, np.array([0.0, t_conv]), params, method="Radau", rtol=1e-11, atol=1e-13)
    conv_rows = []
    for dt in [20.0, 10.0, 5.0]:
        for method in ("euler", "rk2"):
            res = solve_explicit(method, "planar", x, dx, ic, dt, t_conv, params)
            conv_rows.append(
                {
                    "method": method,
                    "dt_s": dt,
                    "steps": int(round(t_conv / dt)),
                    "L_rel_l2": relative_errors(res["L_final"], mol_conv["L_final"])["rel_l2"],
                    "N1_rel_l2": relative_errors(res["N1_final"], mol_conv["N1_final"])["rel_l2"],
                    "N2_rel_l2": relative_errors(res["N2_final"], mol_conv["N2_final"])["rel_l2"],
                }
            )
    cn_conv = solve_cn_clean("planar", x, dx, ic, 1.0e4, t_conv, params, save_times=np.array([0.0, t_conv]))
    conv_rows.append(
        {
            "method": "cn_clean",
            "dt_s": 1.0e4,
            "steps": int(round(t_conv / 1.0e4)),
            "L_rel_l2": relative_errors(cn_conv["L_final"], mol_conv["L_final"])["rel_l2"],
            "N1_rel_l2": relative_errors(cn_conv["N1_final"], mol_conv["N1_final"])["rel_l2"],
            "N2_rel_l2": relative_errors(cn_conv["N2_final"], mol_conv["N2_final"])["rel_l2"],
        }
    )
    df_conv = pd.DataFrame(conv_rows)
    df_conv.to_csv(DATA_DIR / "planar_pde_temporal_convergence.csv", index=False)
    return {"df_cfl": df_cfl, "df_conv": df_conv}


def analyze_planar_run(x: np.ndarray, res: dict, params: ModelParams) -> dict:
    """Extract front trajectory, OLS speed on [5e6, 2e7] s, and gap width."""
    times = res["times"]
    n1_hist = res["N1"]
    n2_hist = res["N2"]
    x_n2 = np.array([front_position(x, n2_hist[k] / params.K2, 0.5, "falling") for k in range(len(times))])
    x_n1 = np.array([front_position(x, n1_hist[k] / params.K1, 0.5, "rising") for k in range(len(times))])
    gaps = x_n1 - x_n2
    fit = estimate_front_speed(times, x_n2, t_start=5.0e6, t_end=2.0e7)
    mask_w = (times >= 5.0e6 - 1e-9) & (times <= 2.0e7 + 1e-9)
    return {
        "times": times,
        "x_n2": x_n2,
        "x_n1": x_n1,
        "gaps": gaps,
        "speed_cm_s": fit["speed_cm_s"],
        "speed_mm_day": fit["speed_mm_day"],
        "r2": fit["r2"],
        "gap_final_cm": float(gaps[-1]),
        "gap_window_mean_cm": float(np.nanmean(gaps[mask_w])),
    }


def study_4_planar_dual_grid_and_r3_sweep(params: ModelParams) -> dict:
    """Solve 1D planar PDE at dx=0.02 (Nx=80) and dx=0.0025 (Nx=640) across r3 sweep."""
    t_eval = np.linspace(0.0, 2.0e7, 201)  # every 1e5 s (10 ticks)
    r3_values = [0.11e-17, 0.22e-17, 1.1e-17, 2.2e-17, 2.75e-17, 4.4e-17]

    sweep_rows = []
    baseline_coarse = None
    baseline_fine = None
    baseline_cn_coarse = None

    for r3_val in r3_values:
        p = ModelParams(
            r1=params.r1, d1=params.d1, r2=params.r2, K1=params.K1, K2=params.K2,
            D2=params.D2, r3=r3_val, d3=params.d3, D3=params.D3,
        )
        for label, n_pts in [("coarse_dx0.02", 80), ("fine_dx0.0025", 640)]:
            x, dx = make_grid("planar", n_pts, 1.60)
            ic = initial_conditions_planar(x, p)
            mol_res = solve_mol("planar", x, dx, ic, t_eval, p, method="BDF", rtol=1e-9, atol=1e-11)
            met = analyze_planar_run(x, mol_res, p)
            sweep_rows.append(
                {
                    "grid": label,
                    "nx": n_pts,
                    "dx_cm": dx,
                    "r3": r3_val,
                    "delta1": p.delta1,
                    "speed_cm_s": met["speed_cm_s"],
                    "speed_mm_day": met["speed_mm_day"],
                    "r2": met["r2"],
                    "x_n2_final_cm": float(met["x_n2"][-1]),
                    "x_n1_final_cm": float(met["x_n1"][-1]),
                    "gap_final_cm": met["gap_final_cm"],
                    "gap_window_mean_cm": met["gap_window_mean_cm"],
                    "gap_in_coarse_patches": met["gap_final_cm"] / 0.02,
                }
            )
            if abs(r3_val - 2.2e-17) < 1e-25:
                if label == "coarse_dx0.02":
                    baseline_coarse = (x, mol_res, met)
                    cn_c = solve_cn_clean("planar", x, dx, ic, 1.0e4, 2.0e7, p, save_times=t_eval)
                    baseline_cn_coarse = (x, cn_c, analyze_planar_run(x, cn_c, p))
                else:
                    baseline_fine = (x, mol_res, met)

    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(DATA_DIR / "planar_pde_r3_sweep.csv", index=False)

    # Save canonical planar PDE profile arrays & front trajectories for Monte Carlo comparison reuse
    x_c, mol_c, met_c = baseline_coarse
    x_f, mol_f, met_f = baseline_fine
    np.savez(
        DATA_DIR / "planar_pde_baseline.npz",
        times=t_eval,
        x_coarse=x_c,
        N1_coarse=mol_c["N1"],
        N2_coarse=mol_c["N2"],
        L_coarse=mol_c["L"],
        x_n2_coarse=met_c["x_n2"],
        x_n1_coarse=met_c["x_n1"],
        x_fine=x_f,
        N1_fine=mol_f["N1"],
        N2_fine=mol_f["N2"],
        L_fine=mol_f["L"],
        x_n2_fine=met_f["x_n2"],
        x_n1_fine=met_f["x_n1"],
    )
    return {
        "df_sweep": df_sweep,
        "baseline_coarse": baseline_coarse,
        "baseline_fine": baseline_fine,
        "baseline_cn_coarse": baseline_cn_coarse,
    }


def study_5_strang_splitting_measurement(params: ModelParams) -> dict:
    """Measure Strang splitting error of the exact discrete diffuse+decay operator vs Method-of-Images."""
    nx = 80
    lx = 1.60
    dx = lx / nx
    x = (np.arange(nx) + 0.5) * dx
    x0 = x[40]  # pxcor=40 -> 0.81 cm

    # Exact 8-neighbor diffuse 1D column stencil: 3/8 to i-1, 3/8 to i+1, reflecting walls
    def diffuse_step(u: np.ndarray, f: float) -> np.ndarray:
        out = u.copy()
        w = 3.0 * f / 8.0
        # Interior fluxes across faces 0..nx-2
        flux = w * (u[:-1] - u[1:])
        out[:-1] -= flux
        out[1:] += flux
        return out

    dt = 1.0e4
    m_outer = max(1, int(np.ceil(round(params.d3 * dt / 0.1, 12))))
    dt_block = dt / m_outer
    k_diff = max(1, int(np.ceil(round(8.0 * params.D3 * dt_block / (3.0 * 0.5 * dx * dx), 12))))
    f_val = 8.0 * params.D3 * dt_block / (3.0 * k_diff * dx * dx)

    u = np.zeros(nx)
    u[40] = 1.0

    # Decay OFF
    u_off = u.copy()
    for _ in range(m_outer * k_diff):
        u_off = diffuse_step(u_off, f_val)
    ref_off = method_of_images_gaussian(x, dt, x0, 1.0 * dx, lx, params.D3, d3=0.0)
    err_off = relative_errors(u_off, ref_off)

    # Decay ON (Strang splitting: half-reaction, diffuse, full-reaction...)
    u_on = u.copy()
    half_dec = np.exp(-params.d3 * (0.5 * dt_block))
    full_dec = np.exp(-params.d3 * dt_block)
    u_on *= half_dec
    for blk in range(m_outer):
        for _ in range(k_diff):
            u_on = diffuse_step(u_on, f_val)
        if blk < m_outer - 1:
            u_on *= full_dec
        else:
            u_on *= half_dec
    ref_on = method_of_images_gaussian(x, dt, x0, 1.0 * dx, lx, params.D3, d3=params.d3)
    err_on = relative_errors(u_on, ref_on)

    # Spatially varying source Strang error vs fine RK4/ODE reference (strip source on x<0.20 cm)
    src = np.where(x < 0.20, params.r3 * params.K2, 0.0)
    def run_strang_with_source(m_out: int, n_ticks: int) -> np.ndarray:
        dtb = dt / m_out
        kd = max(1, int(np.ceil(round(8.0 * params.D3 * dtb / (3.0 * 0.5 * dx * dx), 12))))
        fv = 8.0 * params.D3 * dtb / (3.0 * kd * dx * dx)
        d_half = np.exp(-params.d3 * 0.5 * dtb)
        d_full = np.exp(-params.d3 * dtb)
        s_term_h = (src / params.d3) * (1.0 - d_half)
        s_term_f = (src / params.d3) * (1.0 - d_full)
        field = np.zeros(nx)
        for _ in range(n_ticks):
            field = field * d_half + s_term_h
            for b in range(m_out):
                for _ in range(kd):
                    field = diffuse_step(field, fv)
                if b < m_out - 1:
                    field = field * d_full + s_term_f
                else:
                    field = field * d_half + s_term_h
        return field

    u_strang_11 = run_strang_with_source(m_outer, 20)  # t = 2e5 s (steady gradient)
    u_strang_ref = run_strang_with_source(400, 20)     # ultra-fine time splitting reference
    err_strang_src = relative_errors(u_strang_11, u_strang_ref)

    summary = {
        "m_outer": m_outer,
        "k_diff": k_diff,
        "f_val": f_val,
        "gaussian_decay_off_rel_l2": err_off["rel_l2"],
        "gaussian_decay_on_rel_l2": err_on["rel_l2"],
        "strang_source_vs_fine_rel_l2": err_strang_src["rel_l2"],
        "strang_source_vs_fine_rel_linf": err_strang_src["rel_linf"],
    }
    (DATA_DIR / "strang_splitting_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def save_pde_convergence_and_cfl(
    df_ode: pd.DataFrame, df_rad_cfl: pd.DataFrame, df_pl_cfl: pd.DataFrame
) -> dict:
    """Save single-column IEEE (3.5 in) ODE convergence + CFL limit figure (.png and .pdf)."""
    plt.rcParams.update(
        {
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.1,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.45), constrained_layout=True)
    ax = axes[0]
    ax.loglog(df_ode["dt_s"], df_ode["euler_rel_l2"], "o-", ms=4.0, lw=1.4, label="Forward Euler (0D ODE)")
    ax.loglog(df_ode["dt_s"], df_ode["rk2_rel_l2"], "s-", ms=4.0, lw=1.4, label="RK2 Heun (0D ODE)")
    dt_ref = np.array(df_ode["dt_s"])
    ax.loglog(dt_ref, df_ode["euler_rel_l2"].iloc[0] * (dt_ref / dt_ref[0]), "k--", lw=1.0, alpha=0.55, label=r"$O(\Delta t)$ slope")
    ax.loglog(dt_ref, df_ode["rk2_rel_l2"].iloc[0] * (dt_ref / dt_ref[0]) ** 2, "k:", lw=1.1, alpha=0.65, label=r"$O(\Delta t^2)$ slope")
    ax.set_ylim(1.5e-9, 1.8e-2)
    ax.set_xlabel(r"Time step $\Delta t$ (s)")
    ax.set_ylabel(r"Relative $L_2$ error vs. Radau")
    ax.set_title("Well-Mixed 0D ODE Temporal Convergence ($D=0$)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.7, framealpha=0.92, handlelength=1.4, borderpad=0.25)

    # Panel 2: CFL stability curves (radial vs planar)
    ax2 = axes[1]
    for label, sub, col, mk in [
        ("Rad Euler (100 s; CFL 1.5–2.5)", df_rad_cfl[df_rad_cfl["method"] == "euler"], "tab:red", "o-"),
        ("Rad RK2 (100 s)", df_rad_cfl[df_rad_cfl["method"] == "rk2"], "tab:orange", "s--"),
        ("Planar Euler (8000 s; CFL=40)", df_pl_cfl[df_pl_cfl["method"] == "euler"], "tab:blue", "^-"),
        ("Planar RK2 (8000 s)", df_pl_cfl[df_pl_cfl["method"] == "rk2"], "tab:cyan", "d--"),
    ]:
        err_col = "L_rel_l2_at_100s" if "L_rel_l2_at_100s" in sub.columns else "L_rel_l2"
        stable_sub = sub[sub["stable"]].copy()
        ax2.loglog(stable_sub["dt_s"], stable_sub[err_col], mk, ms=4.0, lw=1.3, color=col, label=label)
        unstable_sub = sub[~sub["stable"]]
        if len(unstable_sub) > 0:
            ax2.axvline(unstable_sub["dt_s"].min(), color=col, linestyle=":", lw=1.0, alpha=0.45)
    ax2.set_ylim(1.5e-10, 1.5e-2)
    ax2.text(2.65, 3.2e-3, "Radial CFL\n(2.5 s)", fontsize=7.0, color="tab:red", va="top")
    ax2.text(36.0, 1.8e-5, "Planar CFL\n(40 s)", fontsize=7.0, color="tab:blue", ha="right", va="bottom")
    ax2.set_xlabel(r"Time step $\Delta t$ (s)")
    ax2.set_ylabel(r"Acid $L$ relative $L_2$ error (stable)")
    ax2.set_title("Explicit Diffusion CFL Limits (Radial vs. Planar)")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="lower left", framealpha=0.92, handlelength=1.4, borderpad=0.22, labelspacing=0.18)
    p1 = FIG_DIR / "pde_convergence_and_cfl.png"
    p1_pdf = FIG_DIR / "pde_convergence_and_cfl.pdf"
    fig.savefig(p1, dpi=300)
    fig.savefig(p1_pdf)
    rep_fig_dir = REPO_ROOT / "report" / "figures"
    rep_fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(rep_fig_dir / "pde_convergence_and_cfl.png", dpi=300)
    fig.savefig(rep_fig_dir / "pde_convergence_and_cfl.pdf")
    plt.close(fig)
    return {
        "file": "results/figures/pde_convergence_and_cfl.png",
        "script": "python/studies/run_pde_studies.py",
        "params": "Canonical Table 2; 0D ODE dt=100..4000 s; Radial CFL dt=0.25..5 s (t=100 s); Planar CFL dt=5..80 s (t=8000 s)",
        "seed": "Deterministic",
        "caption": "Temporal convergence orders (Euler O(dt), RK2 O(dt^2)) on the well-mixed ODE and explicit diffusion CFL boundaries on radial (t=100 s window; stable at 1.5 s, unstable at 2.5 s; dr^2/(2*D3)=2.5 s) and planar (t=8000 s window; CFL=40 s) PDE grids.",
    }


def make_pde_figures(params: ModelParams, df_ode: pd.DataFrame, rad: dict, cfl_planar: dict, dual: dict) -> list[dict]:
    """Generate standalone PDE study figures and return FIGURE_INDEX entries."""
    entries = []
    entries.append(save_pde_convergence_and_cfl(df_ode, rad["df_cfl"], cfl_planar["df_cfl"]))

    # Fig 2: Radial Solver Verification (Repo CN vs Clean CN vs Fresh solve_ivp MoL vs Excel MoL)
    r = rad["r"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fields = [("N1", "Nn", r"$N_1$ Normal Cells ($\mathrm{cells/cm^3}$)"),
              ("N2", "Nt", r"$N_2$ Tumor Cells ($\mathrm{cells/cm^3}$)"),
              ("L", "Ch", r"$L$ Excess $H^+$ ($\mathrm{M}$)")]
    for ax, (fk, ek, ylabel) in zip(axes, fields):
        ax.plot(r, rad["mol_bdf"][fk][-1], "k-", lw=2.2, label="Fresh MoL (BDF, t=5e6 s)")
        ax.plot(r, rad["cn_clean"][fk][-1], "b--", lw=1.6, label="Clean CN (dt=1e4 s, t=5e6 s)")
        ax.plot(r, rad["excel_mol"][ek][:, -1], "ro", ms=3.5, alpha=0.7, label="Excel MoL (repo, t=5e6 s)")
        ax.plot(r, rad["excel_cn"][ek][:, -1], "g^", ms=3.0, alpha=0.6, label="Repo CN (n=499, t=4.99e6 s)")
        ax.set_xlabel("r (cm)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.suptitle("Radial Repo Verification (t = 57.87 days): Fresh MoL vs. Clean CN vs. Repo Excel", fontsize=11)
    plt.tight_layout()
    p2 = FIG_DIR / "radial_solver_verification.png"
    plt.savefig(p2, dpi=180)
    plt.close()
    entries.append(
        {
            "file": "results/figures/radial_solver_verification.png",
            "script": "python/studies/run_pde_studies.py",
            "params": "Radial R=0.5 cm, Nr=101, repo tanh IC, t_final=5e6 s",
            "seed": "Deterministic",
            "caption": "Radial PDE verification comparing fresh solve_ivp MoL (BDF), clean conservative Crank-Nicolson, repo Excel MoL, and verbatim repo Crank-Nicolson at t = 57.87 days.",
        }
    )

    # Fig 3: Planar 1D PDE Dual-Grid Reference & r3 Sensitivity Sweep
    x_c, mol_c, met_c = dual["baseline_coarse"]
    x_f, mol_f, met_f = dual["baseline_fine"]
    df_sw = dual["df_sweep"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    # Panel 1: Late-time wave profile (t=2e7 s) coarse vs fine
    ax = axes[0]
    ax.plot(x_f, mol_f["N1"][-1] / params.K1, "b-", lw=2.0, label=r"$N_1/K_1$ fine (dx=0.0025)")
    ax.plot(x_c, mol_c["N1"][-1] / params.K1, "b--", lw=1.5, label=r"$N_1/K_1$ coarse (dx=0.02)")
    ax.plot(x_f, mol_f["N2"][-1] / params.K2, "r-", lw=2.0, label=r"$N_2/K_2$ fine (dx=0.0025)")
    ax.plot(x_c, mol_c["N2"][-1] / params.K2, "r--", lw=1.5, label=r"$N_2/K_2$ coarse (dx=0.02)")
    ax.plot(x_f, mol_f["L"][-1] / params.L0, "g-", lw=1.8, label=r"$L/L_0$ fine")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("Normalized field")
    ax.set_title(r"Planar Wave Profile ($t = 2\times 10^7\mathrm{\ s}$, $\delta_1=10$)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 2: Front position trajectory
    ax = axes[1]
    t_days = met_f["times"] / 86400.0
    ax.plot(t_days, met_f["x_n2"], "r-", lw=2.0, label=f"Tumor front fine ({met_f['speed_mm_day']:.4f} mm/d)")
    ax.plot(t_days, met_c["x_n2"], "r--", lw=1.6, label=f"Tumor front dx=0.02 ({met_c['speed_mm_day']:.4f} mm/d)")
    ax.plot(t_days, met_f["x_n1"], "b-", lw=2.0, label="Normal edge fine")
    ax.plot(t_days, met_c["x_n1"], "b--", lw=1.6, label="Normal edge dx=0.02")
    ax.axvspan(5.0e6 / 86400.0, 2.0e7 / 86400.0, color="gray", alpha=0.12, label="Fit window")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Front position x (cm)")
    ax.set_title("Planar Front Trajectories & Hypocellular Gap")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 3: r3 sensitivity (speed and gap vs delta1)
    ax = axes[2]
    for grid_lbl, ls, mk in [("fine_dx0.0025", "-", "o"), ("coarse_dx0.02", "--", "s")]:
        sub = df_sw[df_sw["grid"] == grid_lbl]
        ax.plot(sub["delta1"], sub["speed_mm_day"], linestyle=ls, marker=mk, color="tab:red", label=f"Speed ({grid_lbl})")
    ax_r = ax.twinx()
    for grid_lbl, ls, mk in [("fine_dx0.0025", "-", "^"), ("coarse_dx0.02", "--", "d")]:
        sub = df_sw[df_sw["grid"] == grid_lbl]
        ax_r.plot(sub["delta1"], sub["gap_final_cm"] * 10.0, linestyle=ls, marker=mk, color="tab:blue", label=f"Gap mm ({grid_lbl})")
    ax.axvline(1.0, color="k", linestyle=":", alpha=0.6, label=r"$\delta_1=1$ crossover")
    ax.set_xlabel(r"Acid-aggression $\delta_1$ (via $r_3$ sweep)")
    ax.set_ylabel("Front speed (mm/day)", color="tab:red")
    ax_r.set_ylabel("Final gap width (mm)", color="tab:blue")
    ax.set_title(r"$r_3$ Sensitivity: Speed & Gap vs. $\delta_1$")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="center right")

    plt.tight_layout()
    p3 = FIG_DIR / "planar_pde_dual_grid_and_sweep.png"
    plt.savefig(p3, dpi=180)
    plt.close()
    entries.append(
        {
            "file": "results/figures/planar_pde_dual_grid_and_sweep.png",
            "script": "python/studies/run_pde_studies.py",
            "params": "Planar Lx=1.60 cm, dx=0.02 vs 0.0025 cm, t=0..2e7 s, r3 sweep (delta1=0.5..20)",
            "seed": "Deterministic",
            "caption": "1D planar continuum PDE reference showing wave profile, front trajectory/hypocellular gap, and sensitivity to acid production r3 across lattice-matched (dx=0.02 cm) and fine (dx=0.0025 cm) grids.",
        }
    )

    return entries


def update_figure_index(new_entries: list[dict]) -> None:
    """Write updated results/FIGURE_INDEX.md keeping baseline entry plus PDE study entries."""
    lines = [
        "# Figure Index",
        "",
        "| Figure File | Generating Script | Parameters | Seed | Caption Draft |",
        "| :--- | :--- | :--- | :--- | :--- |",
        "| `results/figures/baseline_crank_nicolson.png` | `python/solvers/crank_nicolson_baseline.py` | Repo baseline (`R = 0.5 cm`, `Nr = 101`, `dt = 1e4 s`, `Nt = 500`, `r_n2 = 1.0`, `delta_1 = 10.0`) | Deterministic | Baseline Crank-Nicolson radial profiles ($N_n$, $N_t$, $C_h$, and pH) reproduced unmodified from `Crank_Nicholson_solution.ipynb` up to $t = 57.8\\text{ days}$ ($n = 499$). |",
    ]
    for e in new_entries:
        lines.append(f"| `{e['file']}` | `{e['script']}` | {e['params']} | {e['seed']} | {e['caption']} |")
    (REPO_ROOT / "results" / "FIGURE_INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if "--cfl-fig-only" in sys.argv:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        df_ode = pd.read_csv(DATA_DIR / "ode_convergence.csv")
        df_rad_cfl = pd.read_csv(DATA_DIR / "radial_cfl_scan.csv")
        df_pl_cfl = pd.read_csv(DATA_DIR / "planar_cfl_scan.csv")
        save_pde_convergence_and_cfl(df_ode, df_rad_cfl, df_pl_cfl)
        print("Regenerated pde_convergence_and_cfl (.png and .pdf) from cached CSVs.")
        return

    t0 = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    params = ModelParams()
    print("=== Study 1: Well-mixed 0D ODE convergence ===")
    df_ode = study_1_well_mixed_ode_convergence(params)
    p_e = np.polyfit(np.log(df_ode["dt_s"]), np.log(df_ode["euler_rel_l2"]), 1)[0]
    p_r = np.polyfit(np.log(df_ode["dt_s"]), np.log(df_ode["rk2_rel_l2"]), 1)[0]
    print(f"ODE fitted orders: Euler={p_e:.4f}, RK2={p_r:.4f}")

    print("=== Study 2: Radial verification ===")
    rad = study_2_radial_verification(params)
    print(f"BDF vs Radau max rel L2 on radial: {rad['bdf_vs_radau_max_l2']:.3e}")
    print(rad["df_cross"].to_string(index=False))
    print(rad["df_cfl"].to_string(index=False))

    print("=== Study 3: Planar CFL scan & sub-CFL convergence ===")
    cfl_planar = study_3_planar_cfl_and_convergence(params)
    print(cfl_planar["df_cfl"].to_string(index=False))
    print(cfl_planar["df_conv"].to_string(index=False))

    print("=== Study 4: Planar dual-grid PDE & r3 sweep ===")
    dual = study_4_planar_dual_grid_and_r3_sweep(params)
    print(dual["df_sweep"].to_string(index=False))
    _, _, met_cn = dual["baseline_cn_coarse"]
    _, _, met_c = dual["baseline_coarse"]
    _, _, met_f = dual["baseline_fine"]
    print(f"Baseline speed (coarse MoL): {met_c['speed_mm_day']:.5f} mm/d, gap={met_c['gap_final_cm']:.4f} cm")
    print(f"Baseline speed (coarse CN):  {met_cn['speed_mm_day']:.5f} mm/d, gap={met_cn['gap_final_cm']:.4f} cm")
    print(f"Baseline speed (fine MoL):   {met_f['speed_mm_day']:.5f} mm/d, gap={met_f['gap_final_cm']:.4f} cm")

    print("=== Study 5: Strang splitting measurement ===")
    strang = study_5_strang_splitting_measurement(params)
    print(json.dumps(strang, indent=2))

    entries = make_pde_figures(params, df_ode, rad, cfl_planar, dual)
    update_figure_index(entries)
    print(f"Done PDE studies in {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
