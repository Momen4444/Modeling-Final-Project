# SBE4140 Acid-Mediated Cancer Invasion Modeling Package

Modeling deliverables for **SBE4140 Biomedical Modeling and Simulation**, built around Gatenby & Gawlinski (*Cancer Res.* 1996;56(24):5745–5753) and the baseline PDE work in `../Crank-Nicholson/`.

## Environment Versions Verified
- **Python (`venv`):** `3.12.6` with pinned packages in `python/requirements.txt` (`numpy==2.1.3`, `scipy==1.14.1`, `pandas==2.3.1`, `matplotlib==3.9.2`, `pillow==11.0.0`, `pytest==9.2.0`, `openpyxl==3.1.5`)
- **NetLogo:** `7.0.4` (`C:\Program Files\NetLogo 7.0.4\NetLogo_Console.exe --headless`)

## Directory Structure
- `docs/`: `GOVERNANCE.md` (gate tracker & decisions), `REPO_INVENTORY.md`, `MODEL_SPEC.md`, `OPEN_QUESTIONS.md`
- `python/`: `solvers/`, `studies/`, `analysis/`, `tests/`, `requirements.txt`
- `netlogo/`: `model.nlogox`, `experiments/`, `tests/`, `output/`
- `results/`: `data/`, `figures/`, `FIGURE_INDEX.md`
- `report/`: `main.tex`, `refs.bib`, `figures/` (Phase 5)

## Exact Commands (Phases 0–3)

### Phase 0–2 (Python Baselines, PDE Studies, and Unit Tests)
Run all Python & NetLogo verification tests inside `venv`:
```powershell
& "..\venv\Scripts\pytest.exe" -v python\tests\test_baseline_regression.py python\tests\test_pde_solvers.py python\tests\test_netlogo_headless.py python\tests\test_behaviorspace_analysis.py
```

Run the copied Crank-Nicolson baseline script verbatim:
```powershell
& "..\venv\Scripts\python.exe" python\solvers\crank_nicolson_baseline.py
```

Run all Phase 2 ODE/PDE convergence, CFL stability, dual-grid, and sensitivity studies:
```powershell
& "..\venv\Scripts\python.exe" python\studies\run_phase2_studies.py
```

### Phase 3 (NetLogo 7.0.4 Headless Runner & Benchmarks)
Verify NetLogo CLI flags (`--help`) and run an experiment headlessly:
```powershell
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py --help-netlogo
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py smoke --threads 1
```

### Phase 4 (Monte Carlo Cross-Validation, Ablation & Sweeps)
Run the Phase 4 BehaviorSpace suite headlessly (outputs stored in `netlogo\output\`):
```powershell
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py logistic_diag_cap netlogo\output\logistic_diag_cap.csv --threads 14
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py logistic_diag_dt netlogo\output\logistic_diag_dt.csv --threads 14
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py ca_ablation netlogo\output\ca_ablation.csv --threads 14
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py mc_baseline netlogo\output\mc_baseline.csv --threads 12
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py mc_sensitivity_r3_10seeds netlogo\output\mc_sensitivity_r3_10seeds.csv --threads 12
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py ca_true_r3_nonbaseline_10seeds netlogo\output\ca_true_r3_nonbaseline_10seeds.csv --threads 12
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py ca_true_baseline_seeds11_20 netlogo\output\ca_true_baseline_seeds11_20.csv --threads 12
& "..\venv\Scripts\python.exe" netlogo\tests\run_headless.py mc_capacity_10seeds netlogo\output\mc_capacity_10seeds.csv --threads 8
```

Generate all Phase 4 comparison tables (`results\data\phase4_*.csv`), standalone figures (`results\figures\phase4_*.png`), and `results\FIGURE_INDEX.md`:
```powershell
& "..\venv\Scripts\python.exe" python\studies\run_phase4_analysis.py
```

See [docs/PHASE4_MEMO.md](docs/PHASE4_MEMO.md) for the Gate G2/Phase 4 empirical summary.
