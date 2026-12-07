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
