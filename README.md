# SBE4140 Acid-Mediated Cancer Invasion Modeling Package

Multi-paradigm modeling and cross-validation package for the Gatenby--Gawlinski acid-mediated tumor invasion system (*Cancer Res.* 1996;56(24):5745--5753), pairing verified Python continuum PDE/ODE solvers with a dual-framework NetLogo 7.0.4 simulation (`"CA"` Cellular Automaton and `"ABM"` Agent-Based Model). See [docs/MODEL.md](docs/MODEL.md) for full equations, parameter provenance, and assumptions (`A1--A7`, `N1--N8`).

## Environment & Requirements

- **Python:** `3.12.6` with pinned packages in [requirements.txt](requirements.txt) (`numpy==2.1.3`, `scipy==1.14.1`, `pandas==2.3.1`, `matplotlib==3.9.2`, `pillow==11.0.0`, `pytest==9.2.0`, `openpyxl==3.1.5`)
- **NetLogo:** `7.0.4` (`NetLogo_Console.exe --headless`)

Setup on Windows PowerShell (from workspace root):
```powershell
python -m venv venv
& ".\venv\Scripts\pip.exe" install -r sbe4140_model\requirements.txt
```

## Directory Layout 

- `docs/` — [MODEL.md](docs/MODEL.md) (continuum equations, assumptions table, CA/ABM rules, Strang-split acid solver)
- `python/`
  - `solvers/` — [pde_model.py](python/solvers/pde_model.py) (shared parameters, conservative radial/planar operators, Euler/RK2, clean CN, `solve_ivp` BDF/Radau), [crank_nicolson_baseline.py](python/solvers/crank_nicolson_baseline.py)
  - `studies/` — [run_pde_studies.py](python/studies/run_pde_studies.py) (0D ODE convergence, CFL scans, radial MoL/CN check, dual-grid planar PDE sweep), [run_mc_analysis.py](python/studies/run_mc_analysis.py) (BehaviorSpace Monte Carlo aggregation and report figures)
  - `analysis/` — [metrics.py](python/analysis/metrics.py) (linear-interpolated fronts, speeds, $L_2$/$L_\infty$ errors, Method-of-Images Gaussian)
  - `tests/` — [test_pde_solvers.py](python/tests/test_pde_solvers.py), [test_baseline_regression.py](python/tests/test_baseline_regression.py), [test_behaviorspace_analysis.py](python/tests/test_behaviorspace_analysis.py)
- `netlogo/`
  - [model.nlogox](netlogo/model.nlogox) — unified NetLogo 7.0.4 model (`framework` chooser `"CA"` / `"ABM"`) with embedded BehaviorSpace experiments
  - `output/` — tracked Monte Carlo BehaviorSpace CSVs (`23.85 MiB` / `25.01 MB` across 9 datasets)
- `results/`
  - `data/` — tracked continuum CSVs (`ode_convergence.csv`, `radial_cfl_scan.csv`, `planar_cfl_scan.csv`, `radial_mol_cn_verification.csv`, `planar_pde_r3_sweep.csv`, `planar_pde_temporal_convergence.csv`, and [Crank-Nicholson Error Calculation.xlsx](results/data/Crank-Nicholson%20Error%20Calculation.xlsx))
  - `figures/` — tracked PNG figures (`baseline_crank_nicolson.png`, `radial_solver_verification.png`, `pde_convergence_and_cfl.png`, `planar_pde_dual_grid_and_sweep.png`, `baseline_profiles_and_fronts.png`, `r3_sensitivity_and_capacity_sweeps.png`)
- `report/figures/` — tracked PNG copies of the manuscript figures (`pde_convergence_and_cfl.png`, `baseline_profiles_and_fronts.png`, `r3_sensitivity_and_capacity_sweeps.png`)

## Exact Commands & Measured Runtimes

Run all commands from inside `sbe4140_model/`:

### 1. Python Unit & Regression Suite
```powershell
& "..\venv\Scripts\pytest.exe" -v
```
Runs [test_pde_solvers.py](python/tests/test_pde_solvers.py), [test_baseline_regression.py](python/tests/test_baseline_regression.py), and [test_behaviorspace_analysis.py](python/tests/test_behaviorspace_analysis.py).

### 2. Continuum PDE/ODE Studies & Archived Crank-Nicolson Script
- Verbatim repository Crank-Nicolson baseline (`~1 s`):
  ```powershell
  & "..\venv\Scripts\python.exe" python\solvers\crank_nicolson_baseline.py
  ```
- Full PDE/ODE convergence, CFL, radial MoL/CN, and dual-grid $r_3$ sweep (`109.39 s` measured):
  ```powershell
  & "..\venv\Scripts\python.exe" python\studies\run_pde_studies.py
  ```

### 3. Monte Carlo NetLogo Sweeps & Cross-Validation Analysis
Monte Carlo BehaviorSpace CSVs (`25,005,490 B` / `23.85 MiB`) are tracked in `netlogo/output/`. To re-run an experiment embedded in `netlogo/model.nlogox` directly with NetLogo 7.0.4:
```powershell
NetLogo_Console.exe --headless --model netlogo\model.nlogox --experiment mc_baseline --table netlogo\output\mc_baseline.csv --threads 12
```
Measured runtimes for the 9 tracked datasets: `logistic_diag_cap` (`28.60 s`), `logistic_diag_dt` (`14.76 s`), `ca_ablation` (`275.29 s`), `mc_baseline` (`621.13 s`), `mc_sensitivity_r3_10seeds` (`1,183.76 s`), `ca_true_r3_nonbaseline_10seeds` (`723.31 s`), `ca_true_baseline_seeds11_20` (`206.67 s`), `mc_capacity_10seeds` (`1,508.42 s`), `abm_mcap40_low_delta1` (`3,721.83 s`).

Aggregate all BehaviorSpace CSVs and regenerate figures (`~26 s`):
```powershell
& "..\venv\Scripts\python.exe" python\studies\run_mc_analysis.py
```

## Relation to the Earlier Crank-Nicholson Repository

- **Reused verbatim:** Canonical Table 2 constants (`r_n1=1e-6`, `r_n2=1.0`, `r_t1=1e-6`, `K_n=K_t=5e7`, `D_t=2e-10`, `r_h1=2.2e-17`, `r_h2=1.1e-4`, `D_h=5e-6`), radial smoothed-`tanh` initial condition, the Crank-Nicolson baseline converted without algorithmic changes to [python/solvers/crank_nicolson_baseline.py](python/solvers/crank_nicolson_baseline.py) for regression, and [Crank-Nicholson Error Calculation.xlsx](results/data/Crank-Nicholson%20Error%20Calculation.xlsx) as the historical Excel MoL reference.
- **New in this package:** Clean conservative CN and `solve_ivp` BDF/Radau continuum references plus explicit Euler/RK2 CFL studies ([python/solvers/pde_model.py](python/solvers/pde_model.py)); dual-grid ($\Delta x = 0.02$ vs.\ $0.0025\text{ cm}$) 1D planar PDE benchmarks ([python/studies/run_pde_studies.py](python/studies/run_pde_studies.py)); the unified NetLogo 7.0.4 CA/ABM model with Strang-split acid transport ([netlogo/model.nlogox](netlogo/model.nlogox)); Monte Carlo aggregation ([python/studies/run_mc_analysis.py](python/studies/run_mc_analysis.py)); and automated Python tests.

## Figure & Result Sources

- `report/figures/pde_convergence_and_cfl.png` $\leftarrow$ `python/studies/run_pde_studies.py` (`ode_convergence.csv`, `radial_cfl_scan.csv`, `planar_cfl_scan.csv`)
- `report/figures/baseline_profiles_and_fronts.png` $\leftarrow$ `python/studies/run_mc_analysis.py` (`netlogo/output/mc_baseline.csv`, `netlogo/output/ca_ablation.csv`, `netlogo/output/ca_true_baseline_seeds11_20.csv`)
- `report/figures/r3_sensitivity_and_capacity_sweeps.png` $\leftarrow$ `python/studies/run_mc_analysis.py` (`netlogo/output/mc_sensitivity_r3_10seeds.csv`, `netlogo/output/ca_true_r3_nonbaseline_10seeds.csv`, `netlogo/output/mc_capacity_10seeds.csv`)
