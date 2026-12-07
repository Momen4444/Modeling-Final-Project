"""Shared PDE/ODE parameter definitions, conservative spatial operators, and solvers.

Implements the main-text simplified Gatenby & Gawlinski (1996) acid-mediated
cancer invasion system in dimensional CGS/molar units:
  - 1D spherical radial coordinate r in [0, R] (repo verification setup)
  - 1D Cartesian planar coordinate x in [0, Lx] (main cross-validation setup)
  - 0D well-mixed ODE (D2 = D3 = 0) for clean temporal convergence tests
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, diags, eye
from scipy.sparse.linalg import factorized, spsolve


Geometry = Literal["radial", "planar"]


@dataclass(frozen=True)
class ModelParams:
    """Canonical parameters traced to Gatenby & Gawlinski (1996) Table 2 and repo Cell 2."""

    r1: float = 1.0e-6       # Normal cell growth rate [1/s] (repo: r_n1)
    d1: float = 1.0          # Acid-induced normal death rate [1/(M*s)] (repo: r_n2)
    r2: float = 1.0e-6       # Tumor growth rate [1/s] (repo: r_t1)
    K1: float = 5.0e7        # Normal carrying capacity [cells/cm^3] (repo: K_n)
    K2: float = 5.0e7        # Tumor carrying capacity [cells/cm^3] (repo: K_t)
    D2: float = 2.0e-10      # Tumor free-space diffusivity [cm^2/s] (repo: D_t)
    r3: float = 2.2e-17      # Excess H+ production rate [M*cm^3/(cell*s)] (repo: r_h1)
    d3: float = 1.1e-4       # Excess H+ clearance/washout rate [1/s] (repo: r_h2)
    D3: float = 5.0e-6       # Excess H+ diffusivity [cm^2/s] (repo: D_h)
    alpha12: float = 0.0     # Optional Lotka-Volterra N2->N1 competition (canonical 0.0)
    alpha21: float = 0.0     # Optional Lotka-Volterra N1->N2 competition (canonical 0.0)
    h_baseline_M: float = 4.0e-8  # Baseline healthy H+ concentration (~pH 7.4, repo Cell 8)

    @property
    def L0(self) -> float:
        """Characteristic acid concentration r3*K2/d3 [M]."""
        return self.r3 * self.K2 / self.d3

    @property
    def delta1(self) -> float:
        """Dimensionless acid-aggression group (d1/d3)*(r3/r1)*K2."""
        return (self.d1 / self.d3) * (self.r3 / self.r1) * self.K2

    @property
    def delta3(self) -> float:
        """Dimensionless acid washout ratio d3/r1."""
        return self.d3 / self.r1

    @property
    def rho2(self) -> float:
        """Dimensionless tumor/normal growth ratio r2/r1."""
        return self.r2 / self.r1

    @property
    def Delta2(self) -> float:
        """Dimensionless tumor/acid diffusivity ratio D2/D3."""
        return self.D2 / self.D3


def make_grid(geometry: Geometry, n_pts: int, length: float) -> tuple[np.ndarray, float]:
    """Create 1D radial (node-centered [0, R]) or planar (cell-centered [0, Lx]) grid."""
    if geometry == "radial":
        x = np.linspace(0.0, length, n_pts)
        dx = x[1] - x[0]
        return x, dx
    if geometry == "planar":
        dx = length / n_pts
        x = (np.arange(n_pts) + 0.5) * dx
        return x, dx
    raise ValueError(f"Unknown geometry: {geometry}")


def initial_conditions_radial(r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact repo tanh initial conditions from Crank_Nicholson_solution.ipynb Cell 6."""
    rs = 50.0
    t_n = np.tanh(rs * (r - 0.1))
    t_h = np.tanh(rs * (r - 0.05))
    n1 = 5.0e7 * (1.0 - t_n) / 2.0 + 1.0e8 * (1.0 + t_n) / 2.0
    n2 = 1.0e5 * (1.0 - t_n) / 2.0 + 1.0e3 * (1.0 + t_n) / 2.0
    acid = 1.0e-9 * (1.0 - t_h) / 2.0
    return n1, n2, acid


def initial_conditions_planar(
    x: np.ndarray,
    params: ModelParams,
    strip_end: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Planar-front step initial condition matching NetLogo initial tumor strip."""
    n1 = np.where(x >= strip_end, params.K1, 0.0)
    n2 = np.where(x < strip_end, params.K2, 0.0)
    acid = np.zeros_like(x)
    return n1, n2, acid


def tumor_diffusivity(n1: np.ndarray, params: ModelParams) -> np.ndarray:
    """Density-dependent tumor diffusivity D2 * max(0, 1 - N1/K1)."""
    return params.D2 * np.maximum(0.0, 1.0 - n1 / params.K1)


def build_diffusion_matrix(
    geometry: Geometry,
    x: np.ndarray,
    dx: float,
    diff_coeff: np.ndarray,
):
    """Build conservative tridiagonal diffusion matrix with face-averaged D and Neumann BCs.

    For `radial`:
      - r=0 uses symmetric ghost cell + L'Hopital: 6 * D[0] / dx^2 * (u_1 - u_0).
      - Interior i=1..N-2 uses face-averaged D_{i+/-1/2} and area ratio (r +/- dx/2)^2 / r_i^2.
      - r=R uses half-cell zero-flux Neumann boundary: 2 * D_{N-3/2} * r_{N-3/2}^2 / (R^2 * dx^2) * (u_{N-2} - u_{N-1}).
    For `planar`:
      - Cell-centered finite volume with face-averaged D_{i+1/2} and exact zero-flux walls.
    """
    n = len(x)
    d_face = 0.5 * (diff_coeff[:-1] + diff_coeff[1:])
    main = np.zeros(n, dtype=float)
    lower = np.zeros(n - 1, dtype=float)
    upper = np.zeros(n - 1, dtype=float)

    if geometry == "planar":
        inv_dx2 = 1.0 / (dx * dx)
        flux = d_face * inv_dx2
        lower[:] = flux
        upper[:] = flux
        main[:-1] -= flux
        main[1:] -= flux
    elif geometry == "radial":
        inv_dx2 = 1.0 / (dx * dx)
        # Origin r = 0 (i = 0)
        main[0] = -6.0 * diff_coeff[0] * inv_dx2
        upper[0] = 6.0 * diff_coeff[0] * inv_dx2
        # Interior i = 1 .. n - 2
        ri = x[1:-1]
        r_minus = ri - 0.5 * dx
        r_plus = ri + 0.5 * dx
        beta = d_face[:-1] * (r_minus * r_minus) / (ri * ri) * inv_dx2
        alpha = d_face[1:] * (r_plus * r_plus) / (ri * ri) * inv_dx2
        lower[:-1] = beta
        upper[1:] = alpha
        main[1:-1] = -(alpha + beta)
        # Outer wall r = R (i = n - 1), conservative half-cell zero flux
        r_outer_face = x[-1] - 0.5 * dx
        beta_end = 2.0 * d_face[-1] * (r_outer_face * r_outer_face) / (x[-1] * x[-1]) * inv_dx2
        lower[-1] = beta_end
        main[-1] = -beta_end
    else:
        raise ValueError(f"Unknown geometry: {geometry}")

    return diags([lower, main, upper], [-1, 0, 1], format="csc")


def reaction_terms(
    n1: np.ndarray,
    n2: np.ndarray,
    acid: np.ndarray,
    params: ModelParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate local reaction rates (R_N1, R_N2, R_L)."""
    eta1 = n1 / params.K1
    eta2 = n2 / params.K2
    rn1 = params.r1 * n1 * (1.0 - eta1 - params.alpha12 * eta2) - params.d1 * acid * n1
    rn2 = params.r2 * n2 * (1.0 - eta2 - params.alpha21 * eta1)
    rl = params.r3 * n2 - params.d3 * acid
    return rn1, rn2, rl


def pde_rhs(
    geometry: Geometry,
    x: np.ndarray,
    dx: float,
    n1: np.ndarray,
    n2: np.ndarray,
    acid: np.ndarray,
    params: ModelParams,
    acid_mat=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full semi-discrete spatial RHS (dN1/dt, dN2/dt, dL/dt)."""
    rn1, rn2, rl = reaction_terms(n1, n2, acid, params)
    a_tumor = build_diffusion_matrix(geometry, x, dx, tumor_diffusivity(n1, params))
    if acid_mat is None:
        acid_mat = build_diffusion_matrix(geometry, x, dx, np.full_like(x, params.D3))
    dn1 = rn1
    dn2 = rn2 + a_tumor.dot(n2)
    dl = rl + acid_mat.dot(acid)
    return dn1, dn2, dl


def solve_explicit(
    method: Literal["euler", "rk2"],
    geometry: Geometry,
    x: np.ndarray,
    dx: float,
    ic: tuple[np.ndarray, np.ndarray, np.ndarray],
    dt: float,
    t_final: float,
    params: ModelParams,
    save_times: np.ndarray | None = None,
    blowup_limit: float = 1.0e12,
) -> dict:
    """Integrate the semi-discrete PDE using Forward Euler or Heun RK2.

    Stops cleanly if solution exceeds `blowup_limit` (relative to carrying capacity)
    or becomes non-finite, returning status metadata for CFL stability studies.
    """
    n1, n2, acid = (arr.astype(float, copy=True) for arr in ic)
    acid_mat = build_diffusion_matrix(geometry, x, dx, np.full_like(x, params.D3))

    n_steps = int(round(t_final / dt))
    if save_times is None:
        save_steps = {0, n_steps}
    else:
        save_steps = {int(round(ts / dt)) for ts in save_times}
        save_steps.add(0)

    snapshots_t = []
    hist_n1, hist_n2, hist_l = [], [], []
    if 0 in save_steps:
        snapshots_t.append(0.0)
        hist_n1.append(n1.copy())
        hist_n2.append(n2.copy())
        hist_l.append(acid.copy())

    stable = True
    completed_steps = 0
    for step in range(1, n_steps + 1):
        k1_n1, k1_n2, k1_l = pde_rhs(geometry, x, dx, n1, n2, acid, params, acid_mat)
        if method == "euler":
            n1 = n1 + dt * k1_n1
            n2 = n2 + dt * k1_n2
            acid = acid + dt * k1_l
        elif method == "rk2":
            p_n1 = n1 + dt * k1_n1
            p_n2 = n2 + dt * k1_n2
            p_l = acid + dt * k1_l
            k2_n1, k2_n2, k2_l = pde_rhs(geometry, x, dx, p_n1, p_n2, p_l, params, acid_mat)
            n1 = n1 + 0.5 * dt * (k1_n1 + k2_n1)
            n2 = n2 + 0.5 * dt * (k1_n2 + k2_n2)
            acid = acid + 0.5 * dt * (k1_l + k2_l)
        else:
            raise ValueError(f"Unknown explicit method: {method}")

        completed_steps = step
        if (
            not np.all(np.isfinite(n1))
            or not np.all(np.isfinite(n2))
            or not np.all(np.isfinite(acid))
            or np.max(np.abs(n1)) > blowup_limit * params.K1
            or np.max(np.abs(n2)) > blowup_limit * params.K2
            or np.max(np.abs(acid)) > blowup_limit * max(params.L0, 1.0e-5)
            or np.min(acid) < -1.0e-3
            or np.min(n1) < -0.5 * params.K1
        ):
            stable = False
            break

        if step in save_steps:
            snapshots_t.append(step * dt)
            hist_n1.append(n1.copy())
            hist_n2.append(n2.copy())
            hist_l.append(acid.copy())

    return {
        "method": method,
        "stable": stable,
        "completed_steps": completed_steps,
        "total_steps": n_steps,
        "dt": dt,
        "x": x,
        "times": np.array(snapshots_t),
        "N1": np.array(hist_n1),
        "N2": np.array(hist_n2),
        "L": np.array(hist_l),
        "N1_final": n1,
        "N2_final": n2,
        "L_final": acid,
    }


def solve_cn_clean(
    geometry: Geometry,
    x: np.ndarray,
    dx: float,
    ic: tuple[np.ndarray, np.ndarray, np.ndarray],
    dt: float,
    t_final: float,
    params: ModelParams,
    save_times: np.ndarray | None = None,
) -> dict:
    """Clean 2nd-order IMEX Crank-Nicolson solver on the shared conservative spatial operator."""
    n = len(x)
    n1, n2, acid = (arr.astype(float, copy=True) for arr in ic)
    ident = eye(n, format="csc")
    a_acid = build_diffusion_matrix(geometry, x, dx, np.full_like(x, params.D3))
    l_acid_op = a_acid - params.d3 * ident
    lhs_acid_solve = factorized(ident - 0.5 * dt * l_acid_op)
    rhs_acid_op = ident + 0.5 * dt * l_acid_op

    n_steps = int(round(t_final / dt))
    if save_times is None:
        save_steps = {0, n_steps}
    else:
        save_steps = {int(round(ts / dt)) for ts in save_times}
        save_steps.add(0)

    snapshots_t = []
    hist_n1, hist_n2, hist_l = [], [], []
    if 0 in save_steps:
        snapshots_t.append(0.0)
        hist_n1.append(n1.copy())
        hist_n2.append(n2.copy())
        hist_l.append(acid.copy())

    for step in range(1, n_steps + 1):
        rn1_0, rn2_0, _ = reaction_terms(n1, n2, acid, params)
        d0 = tumor_diffusivity(n1, params)
        a_tum_0 = build_diffusion_matrix(geometry, x, dx, d0)

        # Stage 1 predictor (trapezoidal / CN estimate at t_{n+1})
        n1_p = n1 + dt * rn1_0
        lhs_tum_0 = ident - 0.5 * dt * a_tum_0
        n2_p = spsolve(lhs_tum_0, n2 + 0.5 * dt * (2.0 * rn2_0 + a_tum_0.dot(n2)))
        acid_p = lhs_acid_solve(rhs_acid_op.dot(acid) + 0.5 * dt * params.r3 * (n2 + n2_p))

        # Stage 2 corrector (midpoint diffusivity + trapezoidal reaction, implicit decay)
        rn1_1, rn2_1, _ = reaction_terms(n1_p, n2_p, acid_p, params)
        d_mid = 0.5 * (d0 + tumor_diffusivity(n1_p, params))
        a_tum_mid = build_diffusion_matrix(geometry, x, dx, d_mid)

        n1_new = n1 + 0.5 * dt * (rn1_0 + rn1_1)
        n2_new = spsolve(
            ident - 0.5 * dt * a_tum_mid,
            n2 + 0.5 * dt * (rn2_0 + rn2_1 + a_tum_mid.dot(n2)),
        )
        acid_new = lhs_acid_solve(rhs_acid_op.dot(acid) + 0.5 * dt * params.r3 * (n2 + n2_new))

        n1, n2, acid = n1_new, n2_new, acid_new

        if step in save_steps:
            snapshots_t.append(step * dt)
            hist_n1.append(n1.copy())
            hist_n2.append(n2.copy())
            hist_l.append(acid.copy())

    return {
        "method": "cn_clean",
        "stable": True,
        "completed_steps": n_steps,
        "total_steps": n_steps,
        "dt": dt,
        "x": x,
        "times": np.array(snapshots_t),
        "N1": np.array(hist_n1),
        "N2": np.array(hist_n2),
        "L": np.array(hist_l),
        "N1_final": n1,
        "N2_final": n2,
        "L_final": acid,
    }


def solve_mol(
    geometry: Geometry,
    x: np.ndarray,
    dx: float,
    ic: tuple[np.ndarray, np.ndarray, np.ndarray],
    t_eval: np.ndarray,
    params: ModelParams,
    method: Literal["BDF", "Radau"] = "BDF",
    rtol: float = 1.0e-10,
    atol: float = 1.0e-12,
) -> dict:
    """High-accuracy Method of Lines reference using solve_ivp with sparse Jacobian structure.

    Integrates scaled fields (N1/K1, N2/K2, L/L0_scale) for well-conditioned error control,
    then rescales back to physical dimensional units.
    """
    n = len(x)
    n1_0, n2_0, l_0 = ic
    l_scale = params.L0 if params.L0 > 0 else 1.0e-5
    y0 = np.concatenate([n1_0 / params.K1, n2_0 / params.K2, l_0 / l_scale])

    a_acid = build_diffusion_matrix(geometry, x, dx, np.full_like(x, params.D3))

    # Block sparsity: N1 depends on (N1, N2, L); N2 depends on (N1, N2) with tridiag; L depends on (N2, L) with tridiag
    diag_eye = eye(n, format="csc")
    tridiag = diags([np.ones(n - 1), np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csc")
    jac_sparsity = bmat(
        [
            [diag_eye, diag_eye, diag_eye],
            [tridiag, tridiag, None],
            [None, diag_eye, tridiag],
        ],
        format="csc",
    )

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        eta1 = y[:n]
        eta2 = y[n : 2 * n]
        lam = y[2 * n :]
        n1 = eta1 * params.K1
        n2 = eta2 * params.K2
        acid = lam * l_scale
        dn1, dn2, dl = pde_rhs(geometry, x, dx, n1, n2, acid, params, acid_mat=a_acid)
        return np.concatenate([dn1 / params.K1, dn2 / params.K2, dl / l_scale])

    sol = solve_ivp(
        rhs,
        (float(t_eval[0]), float(t_eval[-1])),
        y0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        jac_sparsity=jac_sparsity,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp ({method}) failed: {sol.message}")

    n1_hist = (sol.y[:n, :] * params.K1).T
    n2_hist = (sol.y[n : 2 * n, :] * params.K2).T
    l_hist = (sol.y[2 * n :, :] * l_scale).T

    return {
        "method": f"mol_{method.lower()}",
        "stable": True,
        "nfev": sol.nfev,
        "njev": sol.njev,
        "x": x,
        "times": sol.t,
        "N1": n1_hist,
        "N2": n2_hist,
        "L": l_hist,
        "N1_final": n1_hist[-1],
        "N2_final": n2_hist[-1],
        "L_final": l_hist[-1],
    }


def solve_well_mixed_ode(
    method: Literal["euler", "rk2", "radau"],
    ic: tuple[float, float, float],
    dt: float,
    t_final: float,
    params: ModelParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the 0D well-mixed ODE (D2 = D3 = 0) for clean temporal order studies."""
    n1_0, n2_0, l_0 = ic
    l_scale = params.L0 if params.L0 > 0 else 1.0e-5

    def rhs_vec(state: np.ndarray) -> np.ndarray:
        n1, n2, acid = state
        eta1 = n1 / params.K1
        eta2 = n2 / params.K2
        return np.array(
            [
                params.r1 * n1 * (1.0 - eta1 - params.alpha12 * eta2) - params.d1 * acid * n1,
                params.r2 * n2 * (1.0 - eta2 - params.alpha21 * eta1),
                params.r3 * n2 - params.d3 * acid,
            ],
            dtype=float,
        )

    if method == "radau":
        y0_scaled = np.array([n1_0 / params.K1, n2_0 / params.K2, l_0 / l_scale])
        sol = solve_ivp(
            lambda _t, ys: rhs_vec(np.array([ys[0] * params.K1, ys[1] * params.K2, ys[2] * l_scale]))
            / np.array([params.K1, params.K2, l_scale]),
            (0.0, t_final),
            y0_scaled,
            method="Radau",
            rtol=1.0e-12,
            atol=1.0e-14,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        y_end = sol.y[:, -1] * np.array([params.K1, params.K2, l_scale])
        return np.array([t_final]), y_end

    n_steps = int(round(t_final / dt))
    y = np.array([n1_0, n2_0, l_0], dtype=float)
    for _ in range(n_steps):
        k1 = rhs_vec(y)
        if method == "euler":
            y = y + dt * k1
        elif method == "rk2":
            k2 = rhs_vec(y + dt * k1)
            y = y + 0.5 * dt * (k1 + k2)
        else:
            raise ValueError(f"Unknown method: {method}")
    return np.array([n_steps * dt]), y
