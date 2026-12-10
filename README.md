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
  - `solvers/` — [pde_model.py](python/solvers/pde_model.py) (shared parameters, conservative radial/planar operators, Euler/RK2, clean CN, `solve_ivp` BDF/Radau), [crank_nicolson_baseline.py](python/solvers/crank_nicolson_baseline.py), [Crank_Nicholson_solution.ipynb](python/solvers/Crank_Nicholson_solution.ipynb)
  - `studies/` — [run_pde_studies.py](python/studies/run_pde_studies.py) (0D ODE convergence, CFL scans, radial MoL/CN check, dual-grid planar PDE sweep), [run_mc_analysis.py](python/studies/run_mc_analysis.py) (BehaviorSpace Monte Carlo aggregation and report figures)
  - `analysis/` — [behaviorspace.py](python/analysis/behaviorspace.py) (header detection, explicit `undefined` censoring, seed CI aggregation), [metrics.py](python/analysis/metrics.py) (linear-interpolated fronts, speeds, $L_2$/$L_\infty$ errors, Method-of-Images Gaussian)
  - `tests/` — standalone Python unit/regression suite (`pytest.ini` sets `testpaths = python/tests`, using [data/synthetic_behaviorspace_sample.csv](python/tests/data/synthetic_behaviorspace_sample.csv) so plain `pytest` does not invoke NetLogo)
- `netlogo/`
  - [model.nlogox](netlogo/model.nlogox) — unified NetLogo 7.0.4 model (`framework` chooser `"CA"` / `"ABM"`)
  - `experiments/` — [EXPERIMENTS.md](netlogo/experiments/EXPERIMENTS.md)
  - `tests/` — [run_headless.py](netlogo/tests/run_headless.py) and [run_headless.sh](netlogo/tests/run_headless.sh) (headless BehaviorSpace CLI wrappers)
  - `output/` — BehaviorSpace CSVs (Monte Carlo datasets totaling `23.85 MiB` / `25.01 MB` are kept tracked; temporary test/benchmark CSVs are git-ignored)
- `results/` — generated CSV/NPZ/JSON datasets (`data/`), figures (`figures/`), and [FIGURE_INDEX.md](results/FIGURE_INDEX.md)
- `report/` — IEEE conference manuscript [main.tex](report/main.tex), [refs.bib](report/refs.bib), static consistency checker [check_static.py](report/check_static.py), and PDF/PNG figures (`figures/`)
- [CONTRIBUTIONS.md](CONTRIBUTIONS.md) — team contribution placeholder table

## Exact Commands & Measured Runtimes

Run all commands from inside `sbe4140_model/`:

### 1. Python Unit & Regression Suite (no NetLogo required, ~`2 s`)
```powershell
& "..\venv\Scripts\pytest.exe" -v
```
Runs [test_pde_solvers.py](python/tests/test_pde_solvers.py), [test_baseline_regression.py](python/tests/test_baseline_regression.py), and [test_behaviorspace_analysis.py](python/tests/test_behaviorspace_analysis.py).

### 2. NetLogo Headless CLI Wrapper & Smoke Check
Inspect NetLogo CLI flags or run a single experiment directly (see [netlogo/experiments/EXPERIMENTS.md](netlogo/experiments/EXPERIMENTS.md) for all verification and Monte Carlo experiments):
```powershell
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py --help-netlogo
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py smoke netlogo\output\smoke.csv --threads 1
```

### 3. Continuum PDE/ODE Studies & Archived Crank-Nicolson Script
- Verbatim repository Crank-Nicolson baseline (`~1 s`):
  ```powershell
  & "..\venv\Scripts\python.exe" python\solvers\crank_nicolson_baseline.py
  ```
- Full PDE/ODE convergence, CFL, radial MoL/CN, and dual-grid $r_3$ sweep (`109.39 s` measured):
  ```powershell
  & "..\venv\Scripts\python.exe" python\studies\run_pde_studies.py
  ```

### 4. Monte Carlo NetLogo Sweeps & Cross-Validation Analysis
Monte Carlo BehaviorSpace CSVs (`25,005,490 B` / `23.85 MiB`) are preserved in `netlogo/output/` and can be regenerated with:
```powershell
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py logistic_diag_cap netlogo\output\logistic_diag_cap.csv --threads 14         # 28.60 s
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py logistic_diag_dt netlogo\output\logistic_diag_dt.csv --threads 14           # 14.76 s
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py ca_ablation netlogo\output\ca_ablation.csv --threads 14                     # 275.29 s
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py mc_baseline netlogo\output\mc_baseline.csv --threads 12                     # 621.13 s
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py mc_sensitivity_r3_10seeds netlogo\output\mc_sensitivity_r3_10seeds.csv --threads 12  # 1,183.76 s
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py ca_true_r3_nonbaseline_10seeds netlogo\output\ca_true_r3_nonbaseline_10seeds.csv --threads 12 # 723.31 s
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py ca_true_baseline_seeds11_20 netlogo\output\ca_true_baseline_seeds11_20.csv --threads 12       # 206.67 s
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py mc_capacity_10seeds netlogo\output\mc_capacity_10seeds.csv --threads 8      # 1,508.42 s
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py abm_mcap40_low_delta1 netlogo\output\abm_mcap40_low_delta1.csv --threads 8  # 3,721.83 s
```

Aggregate all BehaviorSpace CSVs, produce summary tables (`results/data/*.csv`), and regenerate all report figures (`~26 s`):
```powershell
& "..\venv\Scripts\python.exe" python\studies\run_mc_analysis.py
```

### 5. LaTeX Static Verification (compile in Overleaf)
```powershell
& "..\venv\Scripts\python.exe" report\check_static.py
```

## Relation to the Earlier Crank-Nicholson Repository

- **Reused verbatim:** Canonical Table 2 constants (`r_n1=1e-6`, `r_n2=1.0`, `r_t1=1e-6`, `K_n=K_t=5e7`, `D_t=2e-10`, `r_h1=2.2e-17`, `r_h2=1.1e-4`, `D_h=5e-6`), radial smoothed-`tanh` initial condition, `Crank_Nicholson_solution.ipynb` converted without algorithmic changes to [python/solvers/crank_nicolson_baseline.py](python/solvers/crank_nicolson_baseline.py) for regression, and [Crank-Nicholson Error Calculation.xlsx](results/data/Crank-Nicholson%20Error%20Calculation.xlsx) as the historical Excel MoL reference.
- **New in this package:** Clean conservative CN and `solve_ivp` BDF/Radau continuum references plus explicit Euler/RK2 CFL studies ([python/solvers/pde_model.py](python/solvers/pde_model.py)); dual-grid ($\Delta x = 0.02$ vs.\ $0.0025\text{ cm}$) 1D planar PDE benchmarks ([python/studies/run_pde_studies.py](python/studies/run_pde_studies.py)); the unified NetLogo 7.0.4 CA/ABM model with Strang-split acid transport ([netlogo/model.nlogox](netlogo/model.nlogox)); censoring-aware Monte Carlo aggregation ([python/analysis/behaviorspace.py](python/analysis/behaviorspace.py), [python/studies/run_mc_analysis.py](python/studies/run_mc_analysis.py)); automated Python/NetLogo test suites; and the IEEE conference manuscript ([report/main.tex](report/main.tex)).

## Figure & Result Sources

See [results/FIGURE_INDEX.md](results/FIGURE_INDEX.md) for parameters, seeds, and captions. Key report artifacts:
- `report/figures/pde_convergence_and_cfl.pdf` $\leftarrow$ `python/studies/run_pde_studies.py` (`ode_convergence.csv`, `radial_cfl_scan.csv`, `planar_cfl_scan.csv`)
- `report/figures/baseline_profiles_and_fronts.pdf` $\leftarrow$ `python/studies/run_mc_analysis.py` (`fourway_baseline_comparison.csv`, `profile_l2_errors.csv`)
- `report/figures/r3_sensitivity_and_capacity_sweeps.pdf` $\leftarrow$ `python/studies/run_mc_analysis.py` (`r3_sweep_summary.csv`, `capacity_sweep_summary.csv`)
- Low-$\delta_1$ finite-size follow-up (`abm_mcap40_low_delta1_summary.csv`) $\leftarrow$ `netlogo/output/abm_mcap40_low_delta1.csv`
