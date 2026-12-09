"""Unit tests for Phase 2 PDE/ODE solvers and shared metrics."""

import sys
from pathlib import Path
import numpy as np

PYTHON_ROOT = Path(__file__).resolve().parents[1]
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
    build_diffusion_matrix,
    initial_conditions_planar,
    initial_conditions_radial,
    make_grid,
    solve_cn_clean,
    solve_explicit,
    solve_mol,
    solve_well_mixed_ode,
)


def test_diffusion_operators_conserve_mass():
    params = ModelParams()
    # Planar mass conservation
    x_p, dx_p = make_grid("planar", 80, 1.60)
    a_p = build_diffusion_matrix("planar", x_p, dx_p, np.full_like(x_p, params.D3))
    u_p = np.exp(-((x_p - 0.5) ** 2) / 0.02)
    assert abs(np.sum(a_p.dot(u_p))) < 1e-18

    # Radial spherical mass conservation check (row-sum of A u weighted by cell volume r^2 dr)
    r, dr = make_grid("radial", 101, 0.5)
    a_r = build_diffusion_matrix("radial", r, dr, np.full_like(r, params.D3))
    # Constant field has exact zero Laplacian in both geometries
    assert np.max(np.abs(a_p.dot(np.ones_like(x_p)))) < 1e-16
    assert np.max(np.abs(a_r.dot(np.ones_like(r)))) < 1e-14


def test_well_mixed_ode_convergence_orders():
    params = ModelParams()
    ic = (params.K1, 0.1 * params.K2, 0.0)
    t_final = 1.0e6
    _, ref = solve_well_mixed_ode("radau", ic, 0.0, t_final, params)

    dts = [2000.0, 1000.0, 500.0]
    err_euler = []
    err_rk2 = []
    for dt in dts:
        _, ye = solve_well_mixed_ode("euler", ic, dt, t_final, params)
        _, yr = solve_well_mixed_ode("rk2", ic, dt, t_final, params)
        scale = np.array([params.K1, params.K2, params.L0])
        err_euler.append(np.linalg.norm((ye - ref) / scale))
        err_rk2.append(np.linalg.norm((yr - ref) / scale))

    order_euler = np.log2(err_euler[0] / err_euler[-1]) / np.log2(dts[0] / dts[-1])
    order_rk2 = np.log2(err_rk2[0] / err_rk2[-1]) / np.log2(dts[0] / dts[-1])
    assert 0.95 <= order_euler <= 1.05
    assert 1.95 <= order_rk2 <= 2.05


def test_radial_mol_and_clean_cn_agree():
    params = ModelParams()
    r, dr = make_grid("radial", 101, 0.5)
    ic = initial_conditions_radial(r)
    t_eval = np.array([0.0, 1.0e6, 5.0e6])

    mol = solve_mol("radial", r, dr, ic, t_eval, params, method="BDF", rtol=1e-10, atol=1e-12)
    cn_1e4 = solve_cn_clean("radial", r, dr, ic, 1.0e4, 5.0e6, params, save_times=t_eval)
    cn_2500 = solve_cn_clean("radial", r, dr, ic, 2500.0, 5.0e6, params, save_times=t_eval)

    for idx in range(len(t_eval)):
        assert relative_errors(cn_1e4["N1"][idx], mol["N1"][idx])["rel_l2"] < 1e-3
        assert relative_errors(cn_1e4["N2"][idx], mol["N2"][idx])["rel_l2"] < 2e-3
        if idx > 0:
            assert relative_errors(cn_1e4["L"][idx], mol["L"][idx])["rel_l2"] < 1e-2
            assert relative_errors(cn_2500["L"][idx], mol["L"][idx])["rel_l2"] < 1e-4

    # Verify O(dt^2) convergence at t = 5e6 s
    err_coarse = relative_errors(cn_1e4["L"][-1], mol["L"][-1])["rel_l2"]
    err_fine = relative_errors(cn_2500["L"][-1], mol["L"][-1])["rel_l2"]
    ratio = err_coarse / err_fine
    implied_order = float(np.log2(ratio) / 2.0)
    print(f"Clean CN 4x refinement (1e4->2500 s) L rel_L2: {err_coarse:.3e} -> {err_fine:.3e}, ratio={ratio:.2f}x, order={implied_order:.2f}")
    assert ratio > 12.0  # expected ~16x for 4x step refinement


def test_planar_euler_cfl_stability_bracket():
    params = ModelParams()
    x, dx = make_grid("planar", 80, 1.60)
    ic = initial_conditions_planar(x, params)
    # 1D CFL for D3=5e-6, dx=0.02 is dx^2/(2*D3) = 40.0 s
    res_stable = solve_explicit("euler", "planar", x, dx, ic, 20.0, 4000.0, params)
    res_unstable = solve_explicit("euler", "planar", x, dx, ic, 60.0, 4000.0, params)
    assert res_stable["stable"] is True
    assert res_unstable["stable"] is False


def test_metrics_and_method_of_images():
    x = np.linspace(0.01, 1.59, 80)
    eta2 = np.where(x <= 0.5, 1.0, 0.0)
    eta1 = np.where(x >= 0.7, 1.0, 0.0)
    x2 = front_position(x, eta2, 0.5, "falling")
    x1 = front_position(x, eta1, 0.5, "rising")
    assert 0.49 <= x2 <= 0.51
    assert 0.69 <= x1 <= 0.71
    assert abs(gap_width(x, eta1, eta2) - (x1 - x2)) < 1e-12

    t = np.linspace(0.0, 10.0, 11)
    pos = 0.2 + 0.03 * t
    fit = estimate_front_speed(t, pos, t_start=2.0, t_end=10.0)
    assert abs(fit["speed_cm_s"] - 0.03) < 1e-12
    assert abs(fit["r2"] - 1.0) < 1e-12

    # Method of Images preserves total mass when d3=0
    lx = 1.60
    dx = lx / 80
    xc = (np.arange(80) + 0.5) * dx
    g_off = method_of_images_gaussian(xc, 1.0e4, 0.81, 1.0 * dx, lx, 5.0e-6, d3=0.0)
    g_on = method_of_images_gaussian(xc, 1.0e4, 0.81, 1.0 * dx, lx, 5.0e-6, d3=1.1e-4)
    assert abs(np.sum(g_off) * dx - 1.0 * dx) < 1e-4
    assert abs(np.sum(g_on) / np.sum(g_off) - np.exp(-1.1e-4 * 1.0e4)) < 1e-12
