"""Shared quantitative metrics for PDE, CA, and ABM profiles and Gaussian tests."""

from __future__ import annotations

import numpy as np


def front_position(
    x: np.ndarray,
    eta: np.ndarray,
    threshold: float = 0.5,
    mode: str = "falling",
) -> float:
    """Estimate interpolated threshold-crossing position x_front at level `threshold`.

    - mode="falling": rightmost location where `eta >= threshold` transitions to `< threshold`
      (used for rightward-invading tumor profile eta2).
    - mode="rising": leftmost location where `eta < threshold` transitions to `>= threshold`
      (used for retreating normal-tissue profile eta1).
    Returns np.nan if no crossing exists.
    """
    if mode == "falling":
        above = np.where(eta >= threshold)[0]
        if len(above) == 0:
            return float("nan")
        idx = int(above[-1])
        if idx >= len(x) - 1:
            return float("nan")
        y0, y1 = float(eta[idx]), float(eta[idx + 1])
        if abs(y1 - y0) < 1.0e-15:
            return float(x[idx])
        frac = (threshold - y0) / (y1 - y0)
        frac = float(np.clip(frac, 0.0, 1.0))
        return float(x[idx] + frac * (x[idx + 1] - x[idx]))

    if mode == "rising":
        above = np.where(eta >= threshold)[0]
        if len(above) == 0:
            return float("nan")
        idx = int(above[0])
        if idx == 0:
            return float("nan")
        y0, y1 = float(eta[idx - 1]), float(eta[idx])
        if abs(y1 - y0) < 1.0e-15:
            return float(x[idx])
        frac = (threshold - y0) / (y1 - y0)
        frac = float(np.clip(frac, 0.0, 1.0))
        return float(x[idx - 1] + frac * (x[idx] - x[idx - 1]))

    raise ValueError(f"Unknown mode: {mode}")


def estimate_front_speed(
    times: np.ndarray,
    positions: np.ndarray,
    t_start: float = 5.0e6,
    t_end: float = 2.0e7,
) -> dict:
    """OLS linear regression of front position vs time on [t_start, t_end].

    Returns speed in cm/s, mm/day, intercept, and R^2.
    """
    mask = (times >= t_start - 1.0e-9) & (times <= t_end + 1.0e-9) & np.isfinite(positions)
    t_fit = times[mask]
    x_fit = positions[mask]
    if len(t_fit) < 2:
        return {"speed_cm_s": float("nan"), "speed_mm_day": float("nan"), "r2": float("nan"), "n_pts": int(len(t_fit))}

    t_mean = float(np.mean(t_fit))
    x_mean = float(np.mean(x_fit))
    dt = t_fit - t_mean
    dx = x_fit - x_mean
    denom = float(np.sum(dt * dt))
    if denom <= 0.0:
        return {"speed_cm_s": float("nan"), "speed_mm_day": float("nan"), "r2": float("nan"), "n_pts": int(len(t_fit))}

    slope = float(np.sum(dt * dx) / denom)
    intercept = x_mean - slope * t_mean
    x_pred = intercept + slope * t_fit
    ss_res = float(np.sum((x_fit - x_pred) ** 2))
    ss_tot = float(np.sum(dx * dx))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-30 else (1.0 if ss_res < 1.0e-30 else 0.0)
    speed_mm_day = slope * 10.0 * 86400.0
    return {
        "speed_cm_s": slope,
        "speed_mm_day": speed_mm_day,
        "intercept_cm": intercept,
        "r2": r2,
        "n_pts": int(len(t_fit)),
    }


def gap_width(
    x: np.ndarray,
    eta1: np.ndarray,
    eta2: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """Compute hypocellular gap width Delta_gap = x_N1 - x_N2."""
    x1 = front_position(x, eta1, threshold=threshold, mode="rising")
    x2 = front_position(x, eta2, threshold=threshold, mode="falling")
    if not (np.isfinite(x1) and np.isfinite(x2)):
        return float("nan")
    return float(x1 - x2)


def relative_errors(u_num: np.ndarray, u_ref: np.ndarray, pos_tol: float = 0.0) -> dict:
    """Compute true pointwise mean relative error (where |ref|>pos_tol), L2, and Linf relative errors."""
    diff = u_num - u_ref
    norm_ref_l2 = float(np.linalg.norm(u_ref))
    norm_ref_linf = float(np.max(np.abs(u_ref)))
    rel_l2 = float(np.linalg.norm(diff) / norm_ref_l2) if norm_ref_l2 > 0 else float("nan")
    rel_linf = float(np.max(np.abs(diff)) / norm_ref_linf) if norm_ref_linf > 0 else float("nan")

    mask = np.abs(u_ref) > pos_tol
    if np.any(mask):
        pt_rel = np.abs(diff[mask]) / np.abs(u_ref[mask])
        mean_pt_rel = float(np.mean(pt_rel))
    else:
        mean_pt_rel = float("nan")

    return {"rel_l2": rel_l2, "rel_linf": rel_linf, "mean_pt_rel": mean_pt_rel}


def method_of_images_gaussian(
    x: np.ndarray,
    t: float,
    x0: float,
    line_mass: float,
    lx: float,
    diffusivity: float,
    d3: float = 0.0,
    n_images: int = 10,
) -> np.ndarray:
    """Exact 1D zero-flux Neumann Green's function via Method of Images, with optional exp(-d3*t) decay."""
    if t <= 0.0:
        raise ValueError("t must be positive for Gaussian Green's function")
    denom = 4.0 * diffusivity * t
    prefactor = line_mass * np.exp(-d3 * t) / np.sqrt(np.pi * denom)
    acc = np.zeros_like(x, dtype=float)
    for m in range(-n_images, n_images + 1):
        acc += np.exp(-((x - x0 - 2.0 * m * lx) ** 2) / denom)
        acc += np.exp(-((x + x0 - 2.0 * m * lx) ** 2) / denom)
    return prefactor * acc
