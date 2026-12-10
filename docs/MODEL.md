# Model Reference — Acid-Mediated Cancer Invasion (`SBE4140`)

**Primary Reference:** R. A. Gatenby and E. T. Gawlinski, *"A Reaction-Diffusion Model of Cancer Invasion,"* *Cancer Research*, **56**(24):5745–5753, Dec. 15, 1996.  
**Repository Baseline:** `Crank-Nicholson/Crank_Nicholson_solution.ipynb` (copied to `python/solvers/crank_nicolson_baseline.py`).

### Architectural Choice
- **Comment (a) — Which model: CA or ABM?**  
  **Both, unified in a single NetLogo 7.0.4 model (`netlogo/model.nlogox`) controlled by a `framework` chooser (`"CA"` vs. `"ABM"`), leaning toward ABM as the primary mechanistic representation.**
  - **Level 1 (`"CA"`):** Synchronous, double-buffered patch state machine (`EMPTY`, `NORMAL`, `TUMOR`) on a 2D lattice with continuous acid concentration.
  - **Level 2 (`"ABM"`):** Multi-agent individual-based representation (`normal-cells` and `tumor-cells` breeds with per-patch capacity, explicit proliferation, density-gated Fickian motility, acid-induced death, and continuous acid secretion/diffusion/clearance).
  - Both levels share the same lattice geometry, physical parameters, and continuum acid equation, enabling direct cross-level comparison against the 1D continuum PDE reference.
- **Comment (b) — What assumptions justify the model?**  
  Section 2 separates **inherited assumptions** (from Gatenby & Gawlinski 1996 and the baseline repository, kept unchanged) from **added assumptions** (introduced strictly where spatial/temporal/population discretization forces them), with explicit justification and violation consequences for every entry.

---

## 1. Continuum PDE System, Symbols, Units, and Nondimensionalization

### 1.1 Model Version Determination (Paper Main Text vs. Appendix)
In Gatenby & Gawlinski (1996, p. 5746):
- **General Eqs. (A)–(B)** initially introduce Lotka-Volterra competition terms ($\alpha_{12}, \alpha_{21}$) and a normal-cell diffusivity $D_{N_1}[N_2]$.
- **Eq. (C) and Section II simplifying assumptions** set:
  $$D_{N_1}[N_2] = 0, \qquad D_{N_2}[N_1] = D_2 \left(1 - \frac{N_1}{K_1}\right), \qquad \alpha_{12} = \alpha_{21} = 0$$
  producing the dimensionless main-text system **Eqs. (F)–(H)**.
- **Appendix Eq. (A1)** (p. 5752) transforms Eqs. (F)–(H) into the traveling-wave coordinate $\zeta = \xi - c\tau$ (already with $D_{N_1} = 0$).

**Canonical Baseline:** The repository (`Crank_Nicholson_solution.ipynb`, Cells 12–13) solves the **main-text simplified form** ($D_{N_1}[N_2] = 0$, $D_{N_2}[N_1] = \max(0, D_2(1 - N_1/K_1))$, $\alpha_{12} = \alpha_{21} = 0$). We **keep $\alpha_{12} = \alpha_{21} = 0$ as the canonical baseline** across all PDE, CA, and ABM verification and Monte Carlo runs. The NetLogo model also exposes `alpha-12` and `alpha-21` sliders **defaulting to `0.0`** to explore competitive interaction (Eqs. A–B) and the $\delta_1 = 1 - \alpha_{12}$ crossover shift (Paper p. 5747, fn. 4); any nonzero-$\alpha$ run is exploratory.

### 1.2 Governing Equations (Dimensional Form)
Let $N_1(\mathbf{x}, t)$ [`N_n`] denote normal tissue cell density ($\text{cells/cm}^3$), $N_2(\mathbf{x}, t)$ [`N_t`] denote neoplastic (tumor) cell density ($\text{cells/cm}^3$), and $L(\mathbf{x}, t)$ [`C_h`] denote excess $H^+$ ion concentration ($\text{M} = \text{mol/L}$). Including the optional Lotka–Volterra terms $\alpha_{12}, \alpha_{21}$ (canonical baseline $= 0$):

$$\frac{\partial N_1}{\partial t} = r_1 N_1 \left(1 - \frac{N_1}{K_1} - \alpha_{12}\frac{N_2}{K_2}\right) - d_1 L N_1 \tag{1}$$

$$\frac{\partial N_2}{\partial t} = r_2 N_2 \left(1 - \frac{N_2}{K_2} - \alpha_{21}\frac{N_1}{K_1}\right) + \nabla \cdot \left[ D_2 \max\!\left(0,\, 1 - \frac{N_1}{K_1}\right) \nabla N_2 \right] \tag{2}$$

$$\frac{\partial L}{\partial t} = r_3 N_2 - d_3 L + D_3 \nabla^2 L \tag{3}$$

When $\alpha_{12} = \alpha_{21} = 0$ (canonical baseline), Eqs. (1)–(3) reduce identically to the repository PDEs and Paper Eqs. (F)–(H).

Diagnostic tissue pH (from `Crank_Nicholson_solution.ipynb`, Cells 8 & 12, matching Gatenby & Gawlinski p. 5748 healthy baseline $\text{pH} \approx 7.4$ since $10^{-7.4} \approx 3.98 \times 10^{-8}\text{ M}$):
$$\text{pH}(\mathbf{x}, t) = -\log_{10}\!\left(4.0 \times 10^{-8} + L(\mathbf{x}, t)\right) \tag{4}$$

### 1.3 Two Coordinate Geometries Used in This Project
1. **1D Spherical Radial Domain (Repo Solver Verification Only, continuum):**  
   $r \in [0, R]$ with $R = 0.5\text{ cm}$, $\nabla \cdot (D \nabla u) = \frac{1}{r^2}\frac{\partial}{\partial r}\left(r^2 D \frac{\partial u}{\partial r}\right)$, symmetry BC at $r=0$ ($\partial_r u = 0$, $6 D_0 (u_1 - u_0)/\Delta r^2$ in conservative solvers), zero-flux Neumann BC at $r=R$, and the repository's $\tanh$ initial conditions (`Crank_Nicholson_solution.ipynb`, Cell 6; $t_{\text{final}} = 5.0 \times 10^6\text{ s}$). Used strictly for solver verification (clean CN, Euler/RK2 CFL stability, fresh `solve_ivp` MoL vs. Excel MoL cross-check; one table/figure in the report), while `crank_nicolson_baseline.py` stays verbatim for regression only.
2. **1D Cartesian Planar-Front Domain (Main Setup & CA/ABM Reference, Phases 2–4):**  
   $x \in [0, L_x]$ with $L_x = 1.60\text{ cm}$, $\nabla \cdot (D \nabla u) = \frac{\partial}{\partial x}\left(D \frac{\partial u}{\partial x}\right)$, zero-flux Neumann BCs at $x=0$ and $x=L_x$, representing the $y$-average of the $y$-periodic 2D NetLogo slab. Solved at **two resolutions**: lattice-matched $\Delta x = 0.02\text{ cm}$ ($N_x = 80$) and fine-grid $\Delta x_{\text{fine}} = 0.0025\text{ cm}$ ($N_x = 640$, $8\times$ finer) to separate lattice discretization bias from discrete CA/ABM rule and noise effects.
3. **Well-Mixed 0D ODE Level ($D_2 = D_3 = 0$, continuum):**  
   Spatial diffusion disabled to isolate the stiff-free reaction dynamics $(N_1, N_2, L)$ for clean order-$1$ (Euler) and order-$2$ (RK2) temporal convergence verification against `solve_ivp` without diffusion CFL constraints.

### 1.4 Parameters, Units, Values, and Sources

| Paper Symbol               | Repo Symbol            | Meaning                                                                                  | Value                                       | Units                                                 | Source Location                                                                                                                                 |
| :------------------------- | :--------------------- | :--------------------------------------------------------------------------------------- | :------------------------------------------ | :---------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------- |
| $N_1$                      | `N_n`                  | Normal tissue cell density                                                               | field                                       | $\text{cells/cm}^3$                                   | Paper Sec. II (p. 5746); Repo Cell 6.                                                                                                           |
| $N_2$                      | `N_t`                  | Neoplastic (tumor) cell density                                                          | field                                       | $\text{cells/cm}^3$                                   | Paper Sec. II (p. 5746); Repo Cell 6.                                                                                                           |
| $L$                        | `C_h`                  | Excess extracellular $H^+$ ion (acid) concentration above baseline                       | field                                       | $\text{M}$ ($\text{mol/L}$)                           | Paper Sec. II (p. 5746); Repo Cell 6.                                                                                                           |
| $r_1$                      | `r_n1`                 | Normal cell intrinsic logistic growth rate                                               | `1.0e-6`                                    | $\text{s}^{-1}$                                       | Paper Table 2 (Ref. 46, Tracqui et al. 1995); Repo Cell 2.                                                                                      |
| $d_1$                      | `r_n2`                 | Acid-induced normal cell death rate coefficient                                          | `1.0`                                       | $\text{M}^{-1}\text{s}^{-1}$                          | Repo Cell 2; within Paper Table 2 range $0 \Rightarrow 10\text{ /(M}\cdot\text{s)}$ (Sec. V uses $0.05$ and $1.25$).                            |
| $r_2$                      | `r_t1`                 | Tumor cell intrinsic logistic growth rate                                                | `1.0e-6`                                    | $\text{s}^{-1}$                                       | Paper Table 2 (Ref. 46); Repo Cell 2.                                                                                                           |
| $K_1$                      | `K_n`                  | Normal tissue carrying capacity                                                          | `5.0e7`                                     | $\text{cells/cm}^3$                                   | Paper Table 2 (Ref. 46); Repo Cell 2.                                                                                                           |
| $K_2$                      | `K_t`                  | Tumor tissue carrying capacity                                                           | `5.0e7`                                     | $\text{cells/cm}^3$                                   | Paper Table 2 (Ref. 46); Repo Cell 2.                                                                                                           |
| $D_2$                      | `D_t`                  | Maximum tumor cell diffusivity (in empty space, $N_1 = 0$)                               | `2.0e-10`                                   | $\text{cm}^2/\text{s}$                                | Paper Table 2 (Ref. 47, Dale et al. 1994); Repo Cell 2.                                                                                         |
| $r_3$                      | `r_h1`                 | Tumor $H^+$ (acid) production rate per cell                                              | `2.2e-17`                                   | $\text{M}\cdot\text{cm}^3/(\text{cell}\cdot\text{s})$ | Paper Table 1 & Table 2 (Martin & Jain 1994/1995 fit); Repo Cell 2.                                                                             |
| $d_3$                      | `r_h2`                 | Acid ($H^+$) clearance / buffering decay rate                                            | `1.1e-4`                                    | $\text{s}^{-1}$                                       | Paper Table 2 (Table 1 geom. mean $1.09 \times 10^{-4}\text{ s}^{-1}$); Repo Cell 2.                                                            |
| $D_3$                      | `D_h`                  | Extracellular $H^+$ ion diffusivity                                                      | `5.0e-6`                                    | $\text{cm}^2/\text{s}$                                | Paper Table 2 (Ref. 48, Lide 1994); Repo Cell 2.                                                                                                |
| $\alpha_{12}, \alpha_{21}$ | `alpha-12`, `alpha-21` | Lotka–Volterra interspecific competition coefficients (tumor on normal; normal on tumor) | `0.0` (canonical baseline; sliders $\ge 0$) | dimensionless                                         | Paper Sec. II (p. 5746) & fn. 4 (p. 5747) set $\alpha_{12}=\alpha_{21}=0$; Repo omits terms. Nonzero exploratory slider values are exploratory. |

### 1.5 Nondimensionalization (Paper Eqs. E–I, pp. 5746–5747)
Define characteristic scales:
$$L_0 = \frac{r_3 K_2}{d_3} = \frac{2.2\times 10^{-17} \times 5.0\times 10^7}{1.1\times 10^{-4}} = 1.0 \times 10^{-5}\text{ M}, \qquad T_{\text{char}} = \frac{1}{r_1} = 10^6\text{ s} \approx 11.574\text{ days}, \qquad \ell_{\text{char}} = \sqrt{\frac{D_3}{r_1}} = \sqrt{5.0}\text{ cm} \approx 2.2361\text{ cm}$$
and dimensionless variables:
$$\eta_1 = \frac{N_1}{K_1}, \qquad \eta_2 = \frac{N_2}{K_2}, \qquad \Lambda = \frac{L}{L_0}, \qquad \tau = r_1 t, \qquad \xi = \sqrt{\frac{r_1}{D_3}}\,x.$$
This yields Paper Eqs. (F)–(H):
$$\frac{\partial \eta_1}{\partial \tau} = \eta_1 (1 - \eta_1) - \delta_1 \Lambda \eta_1 \tag{5}$$
$$\frac{\partial \eta_2}{\partial \tau} = \rho_2 \eta_2 (1 - \eta_2) + \nabla_\xi \cdot \left[\Delta_2 (1 - \eta_1)\nabla_\xi \eta_2\right] \tag{6}$$
$$\frac{\partial \Lambda}{\partial \tau} = \delta_3 (\eta_2 - \Lambda) + \nabla_\xi^2 \Lambda \tag{7}$$
with four dimensionless parameter groups evaluated at the **baseline repo parameters**:
- $\delta_1 = \frac{d_1}{d_3}\frac{r_3}{r_1}K_2 = \frac{d_1 L_0}{r_1} = 10.0$ (malignant invasive regime $\delta_1 > 1$, FP 4 stable, predicting a hypocellular gap since $\delta_1 > 4$).
- $\rho_2 = \frac{r_2}{r_1} = 1.0$.
- $\Delta_2 = \frac{D_2}{D_3} = 4.0 \times 10^{-5}$.
- $\delta_3 = \frac{d_3}{r_1} = 110.0$ (note: Paper Sec. V uses $\delta_3 = 70.0$ in Figs. 2–3, whereas Table 2 dimensional parameters evaluate to $\delta_3 = 110.0$; we keep Table 2 dimensional values unchanged and do not claim to reproduce Paper Fig. 2 or Table 3 numbers, noting also that Table 2 gives $\ell_{\text{char}} = \sqrt{D_3/r_1} = 22.36\text{ mm}$ and speed factor $1.932\text{ mm/day}$ vs. Table 3's $23.8\text{ mm}$ and $2.03\text{ mm/day}$).

Derived physical length and velocity scales at baseline:
- **Acid gradient length scale:** $\ell_{\text{acid}} = \sqrt{D_3 / d_3} = 0.2132\text{ cm}$ ($2.132\text{ mm}$).
- **Fisher-limit traveling-wave speed** ($\delta_1 \gg 4$, decoupled front, Paper Eq. P):
  $$c_\infty = 2\sqrt{\rho_2 \Delta_2} = 0.01265\text{ (dimensionless)}, \qquad v_\infty = 2\sqrt{r_2 D_2} = 2.828 \times 10^{-8}\text{ cm/s} \approx 0.0244\text{ mm/day}.$$

---

## 2. Assumptions Table (Inherited vs. Discretization-Forced)

| ID     | Statement                                                                                                                                                                                                                                                                                                                                                                                                                                 | Origin                                                      | Justification                                                                                                                                                                                                                                                                 | Effect if Violated                                                                                                                                                                                                     |
| :----- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **A1** | Healthy tissue is spatially non-diffusive ($D_{N_1}[N_2] = 0$).                                                                                                                                                                                                                                                                                                                                                                           | Paper (Eq. C, p. 5746) & Repo                               | Normal differentiated cells are anchorage-dependent and remain regulated in place.                                                                                                                                                                                            | Healthy cells would actively migrate back into the acidified gap, narrowing $\Delta_{\text{gap}}$ and altering front coupling.                                                                                         |
| **A2** | Tumor diffusivity scales linearly as $D_{N_2}[N_1] = \max(0, D_2(1 - N_1/K_1))$, vanishing when $N_1 \ge K_1$.                                                                                                                                                                                                                                                                                                                            | Paper (Eq. C, p. 5746) & Repo                               | Intact healthy stroma at carrying capacity physically and immunologically confines tumor cells.                                                                                                                                                                               | Tumor cells could infiltrate intact healthy tissue even without acid-mediated destruction ($\delta_1 < 1$).                                                                                                            |
| **A3** | Direct Lotka-Volterra interspecific competition is zero in the canonical baseline ($\alpha_{12} = \alpha_{21} = 0$), with optional NetLogo UI sliders (`alpha-12`, `alpha-21`, default `0.0`).                                                                                                                                                                                                                                            | Paper (Sec. II, p. 5746) & Repo; `design choice`            | In invasive regimes ($\delta_1 > 1$), acid kills healthy cells ahead of the front so the populations decouple; keeping `0` preserves exact repo/paper parity, while sliders permit exploring overlap competition (exploratory if $>0$).                                       | For $\delta_1 < 1$ (benign coexistence) or nonzero $\alpha_{12}$, steady coexistence density $\eta_1^*$ and malignant crossover shift to $\delta_1 = 1 - \alpha_{12}$ (Paper fn. 4).                                   |
| **A4** | Tumor cells suffer zero acid-induced death rate in the physiological–pathological pH range modeled.                                                                                                                                                                                                                                                                                                                                       | Paper (Sec. II & fn. 3, p. 5746) & Repo                     | MCF-7 proliferation did not decline significantly between pH 7.5 and 6.9, unlike normal fibroblasts.                                                                                                                                                                          | Severe acidosis (e.g., necrotic core at pH $< 6.4$) would slow or halt tumor growth behind the front.                                                                                                                  |
| **A5** | Excess $H^+$ is secreted proportionally to $N_2$ ($r_3 N_2$), cleared via linear vascular/buffer washout ($-d_3 L$), and diffuses Fickianly ($D_3 \nabla^2 L$).                                                                                                                                                                                                                                                                           | Paper (Eq. D, p. 5746) & Repo                               | Captures constitutive Warburg glycolysis and linear vascular clearance; validated against Martin & Jain (1994) pH profiles (Paper Fig. 1).                                                                                                                                    | Nonlinear Michaelis-Menten buffering or heterogeneous vessel collapse would steepen or distort the peritumoral acid tail.                                                                                              |
| **A6** | Baseline physiological pH of healthy tissue ($L=0$) is $\approx 7.4$ ($[H^+]_0 = 4.0\times 10^{-8}\text{ M}$).                                                                                                                                                                                                                                                                                                                            | Paper (p. 5748) & Repo (Cell 8)                             | Matches standard mammalian extracellular pH 7.4 ($10^{-7.4} = 3.98\times 10^{-8}\text{ M}$).                                                                                                                                                                                  | Shifts absolute pH readout linearly in $-\log_{10}$, though excess-acid dynamics ($L$) are unaffected.                                                                                                                 |
| **A7** | Zero-flux (Neumann / symmetry) boundaries hold on the outer domain walls.                                                                                                                                                                                                                                                                                                                                                                 | Repo (Cell 12)                                              | Models an isolated tissue domain with no external flux until the wave approaches the far boundary.                                                                                                                                                                            | Once the acid tail reaches $x = L_x$, boundary reflection accelerates healthy cell loss near the right wall.                                                                                                           |
| **N1** | **Planar 2D tissue slab reduction:** The 3D volume density ($K_1 = K_2 = 5\times 10^7\text{ cells/cm}^3$) is mapped onto a 2D patch grid of spacing $\Delta x = 0.02\text{ cm}$ and effective slab thickness $h_z = 0.005\text{ cm}$ ($V_{\text{patch}} = \Delta x^2 h_z = 2.0\times 10^{-6}\text{ cm}^3$), matching $y$-invariant planar fronts to the 1D Cartesian PDE.                                                                 | New (discretization)                                        | NetLogo operates on a 2D patch grid; thin planar slabs approximate flat invasion fronts (cf. rabbit ear chamber, Paper p. 5748) and remove $1/r$ curvature effects when averaged along $y$.                                                                                   | Spherical/radial curvature ($2/r$ divergence in 3D) slows small-radius spherical spheroids relative to a planar front.                                                                                                 |
| **N2** | **Coarse-grained discrete capacity (super-individual scaling):** One NetLogo ABM agent represents $m_{\text{rep}} = 10$ biological cells, giving integer patch capacity $M_{\text{cap}} = \frac{K V_{\text{patch}}}{m_{\text{rep}}} = 10$ agents/patch per cell breed; in CA, each patch holds a coarse binary occupancy $\{0, 1\} \equiv \{0, K\}$.                                                                                      | New (discretization)                                        | Representing $100$ individual cells per patch across $1{,}600$ patches ($160{,}000$ agents) would prohibit Monte Carlo sweeps in NetLogo, whereas $M_{\text{cap}}=1$ collapses ABM into single-occupancy noise.                                                               | Smaller $M_{\text{cap}}$ increases demographic variance ($\propto 1/\sqrt{M_{\text{cap}}}$) and discrete lattice pinning of the tumor edge.                                                                            |
| **N3** | **Independent per-breed patch caps in ABM ($\alpha_{12}=\alpha_{21}=0$ baseline):** A patch holds up to $M_{\text{cap},1}$ normal agents and $M_{\text{cap},2}$ tumor agents independently, with optional Lotka–Volterra division suppression $\max(0, 1 - \eta_1 - \alpha_{12}\eta_2)$ and $\max(0, 1 - \eta_2 - \alpha_{21}\eta_1)$ (default `0.0`), while normal occupancy suppresses tumor motility via $(1 - n_1/M_{\text{cap},1})$. | New (discretization) & `design choice`                      | Preserves A3 ($\alpha_{12}=\alpha_{21}=0$, permitting Paper Fig. 2b coexistence $\eta_1 + \eta_2 > 1$ when $\delta_1 < 1$) and A2 confinement, while cleanly exposing `alpha-12`/`alpha-21` sliders.                                                                          | Sharing a single combined cap $n_1 + n_2 \le M_{\text{cap}}$ would hard-code $\alpha_{12}=\alpha_{21}=1$ even when sliders are set to `0`.                                                                             |
| **N4** | **Discrete time step & Bernoulli/Poisson rate mapping:** Cellular ticks use $\Delta t = 10^4\text{ s}$ with reaction/motility probabilities derived from $r \Delta t$, $1 - e^{-d_1 L \Delta t}$, and $8 D \Delta t / (3 \Delta x^2)$, requiring all per-tick step probabilities $\ll 1$.                                                                                                                                                 | New (discretization)                                        | Matches the repository's $\Delta t = 10^4\text{ s}$ while keeping per-tick probabilities $\le 0.10$ at baseline; allows $2{,}000$ ticks ($\tau = 20$) in tractable NetLogo runtime.                                                                                           | If $r\Delta t$, $d_1 L \Delta t$, or $p_{\text{move}}$ approaches $1$, sequential events collide and discrete-time splitting bias grows.                                                                               |
| **N5** | **Acid timescale sub-stepping via Strang splitting:** Within each cellular tick $\Delta t$, the acid PDE is integrated over $M_{\text{outer}}$ Strang reaction-diffusion blocks of duration $\delta t_{\text{block}} = \Delta t / M_{\text{outer}}$ with $K_{\text{diff}}$ sub-calls to `diffuse` per block so $f \le 0.5$ and $d_3 \delta t_{\text{block}} \le 0.1$.                                                                     | New (discretization)                                        | Explicit 2D acid diffusion requires $\delta t \le 30\text{ s}$ ($\ll \Delta t = 10^4\text{ s}$); Strang sub-stepping keeps explicit `diffuse` stable and accurate without shrinking the cellular tick.                                                                        | Omitting sub-stepping violates CFL stability ($f > 1$); using a single reaction step per tick introduces $O(d_3 \Delta t) \sim O(1)$ splitting error.                                                                  |
| **N6** | **Synchronous double-buffered CA vs. shuffled sequential ABM:** Level 1 CA uses explicit two-pass double buffering (`next-state` then `state`) for true synchronous transition; Level 2 ABM uses randomized `ask` agent order within each tick with immediate capacity checks.                                                                                                                                                            | New (discretization)                                        | NetLogo `ask patches` iterates sequentially in shuffled order; double buffering eliminates traversal-order bias in CA, while ABM reflects asynchronous individual cell actions within $\Delta t$.                                                                             | Without double buffering, CA patch transitions within a single tick would propagate artificially along shuffled execution order.                                                                                       |
| **N7** | **CA normal re-colonization of `EMPTY` patches (`ca-normal-recolonize? = ON` baseline; `OFF` = ablation):** Adjacent `NORMAL` patches colonize `EMPTY` patches at rate $r_1 (k_{\text{N}}/8)\max(0, 1 - \alpha_{12} k_{\text{T}}/8)$.                                                                                                                                                                                                     | New (forced by binary patch states; User baseline decision) | Binary CA states ($\eta_1 \in \{0,1\}$) forbid sub-capacity local regrowth $r_1 \eta_1(1-\eta_1)$, causing irreversible normal-tissue extinction under far-field acid when `OFF`; neighbor recolonization acts as a binary-state surrogate for PDE regrowth (**relaxes A1**). | Imparts effective normal-cell spreading $D_{N_1}^{\text{eff}} \approx \frac{3 r_1 \Delta x^2}{8} = 1.5\times 10^{-10}\text{ cm}^2/\text{s}$, comparable to $D_2 = 2.0\times 10^{-10}\text{ cm}^2/\text{s}$ (un-tuned). |
| **N8** | **Heuristic CA proliferative colonization term ($r_2 \frac{k_T}{8}$):** In `EMPTY -> TUMOR`, adjacent tumor patches contribute a proliferative spillover rate $r_2 \max(0, 1 - \alpha_{21}\frac{k_N}{8})\frac{k_T}{8}$ alongside discrete diffusion $\frac{D_2 k_T}{3 \Delta x^2}$. *(New, heuristic, not derived from a continuum limit, and not tuned.)*                                                                                | New (heuristic discretization)                              | Binary single-occupancy CA patches have $\eta_2 \in \{0, 1\}$, so local logistic growth $r_2 \eta_2(1 - \eta_2)$ vanishes everywhere; without a neighbor birth hazard, pure diffusion cannot sustain invasion without cell multiplication.                                    | Because this rule is heuristic rather than continuum-derived, CA front speed deviates structurally from $2\sqrt{r_2 D_2}$ (reported without tuning).                                                                   |

---

## 3. Causal-Loop Diagram (CLD) of Acid-Mediated Invasion

Following **Lin, Palopoli, and Dadwal (2020, doi:`10.1007/978-3-030-47994-7_6`)**, the qualitative feedback structure of the Causal-Loop Diagram (CLD) maps directly onto the stock-and-flow rate terms of Eqs. (1)–(3):
- **R1 (Acid-Mediated Invasion — Reinforcing):** Tumor cells ($N_2$) secrete excess $H^+$ ($+ r_3 N_2$), elevating $L$, which kills adjacent normal cells ($- d_1 L N_1$), lowering $N_1$, thereby relieving stromal confinement ($D_2(1 - N_1/K_1)$ increases, negative link from $N_1$ to $D(N_1)$), accelerating tumor diffusive invasion and increasing local $N_2$ in the peritumoral zone (two negative links $\implies$ positive net loop polarity).
- **B1 (Acid Clearance — Balancing):** Elevated $L$ increases buffering and vascular washout ($+ d_3 L$), which depletes $L$.
- **B2 (Normal Tissue Homeostasis — Balancing):** Increasing $N_1$ reduces logistic growth headroom $(1 - N_1/K_1)$, limiting normal-cell regrowth at $K_1$.
- **R2 / B3 (Tumor Logistic Growth — Reinforcing then Balancing):** $N_2$ drives proliferation ($+ r_2 N_2$) while approaching $K_2$ reduces growth headroom $(1 - N_2/K_2)$, saturating density at $K_2$.
- *(Optional Lotka–Volterra cross-links when `alpha-12` or `alpha-21` sliders $> 0$; canonical $= 0$):* $N_2 \xrightarrow{-} N_1\text{ headroom}$ and $N_1 \xrightarrow{-} N_2\text{ headroom}$, adding direct inter-species balancing inhibition during spatial overlap.

### Diagaram
```mermaid
flowchart LR
    N2["Tumor Cell Density N2"] -->|"+"| SEC["Acid Secretion r3*N2"]
    SEC -->|"+"| L["Excess H+ Concentration L"]
    L -->|"+"| CLR["Acid Washout d3*L"]
    CLR -->|"- (B1)"| L
    L -->|"+"| DIFFL["Acid Diffusion D3*grad2 L"]
    DIFFL -->|"+"| L_PERI["Peritumoral Acid L"]
    L_PERI -->|"+"| DEATH["Normal Acid Death d1*L*N1"]
    DEATH -->|"- (R1)"| N1["Normal Cell Density N1"]
    N1 -->|"- (R1)"| DN["Tumor Diffusivity D2*(1 - N1/K1)"]
    DN -->|"+"| INV["Tumor Spatial Invasion"]
    INV -->|"+"| N2

    N1 -->|"- (B2)"| N1_HEAD["Normal Headroom (1 - N1/K1)"]
    N1_HEAD -->|"+"| N1_GROW["Normal Logistic Growth"]
    N1_GROW -->|"+"| N1

    N2 -->|"+"| T_GROW["Tumor Proliferation r2*N2"]
    T_GROW -->|"+ (R2)"| N2
    N2 -->|"- (B3)"| T_HEAD["Tumor Headroom (1 - N2/K2)"]
    T_HEAD -->|"+"| T_GROW
```

<!-- ### TikZ-Ready Specification
- **Nodes:** `N2` at `(0, 0)`, `L` at `(3.5, 1.8)`, `CLR` at `(3.5, 3.6)`, `N1` at `(7.0, 0)`, `DN` at `(3.5, -1.6)`.
- **Edges (source -> target, polarity, loop tag):**
  - `N2 -> L` (`+`, secretion $r_3 N_2$ & diffusion $D_3 \nabla^2 L$)
  - `L -> CLR` (`+`) and `CLR -> L` (`-`, **B1**)
  - `L -> N1` (`-`, acid-induced death $-d_1 L N_1$, **R1**)
  - `N1 -> DN` (`-`, confinement $D_2(1 - N_1/K_1)$, **R1**)
  - `DN -> N2` (`+`, diffusive invasion into freed space, **R1**)
  - Self-loops: `N1 -> N1` (`-`, logistic saturation $r_1 N_1(1 - N_1/K_1)$, **B2**); `N2 -> N2` (`+` growth / `-` saturation at $K_2$, **R2/B3**). -->

---

## 4. Lattice Mapping (`dx`, `dt`, Patch/Agent Meaning, Capacity)

| Quantity                        | Symbol                               | Value                                | Derivation / Meaning                                                                                                                                                                                      |
| :------------------------------ | :----------------------------------- | :----------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Patch side length               | $\Delta x$                           | `0.02 cm` ($200\;\mu\text{m}$)       | Resolves $\ell_{\text{acid}} = 0.213\text{ cm} \approx 10.7\text{ patches}$ while keeping $p_{\text{move,max}} = 0.01333 \ll 1$; gap width is measured from PDE/CA/ABM runs rather than assumed a priori. |
| World dimensions                | $N_x \times N_y$                     | $80 \times 20$ patches               | Physical size $L_x = 1.60\text{ cm}$ (`pxcor` $0..79$), $L_y = 0.40\text{ cm}$ (`pycor` $0..19$), $1{,}600$ patches total.                                                                                |
| Slab thickness                  | $h_z$                                | `0.005 cm` ($50\;\mu\text{m}$)       | Effective 2D tissue monolayer/chamber depth; patch volume $V_{\text{patch}} = \Delta x^2 h_z = 2.0 \times 10^{-6}\text{ cm}^3$.                                                                           |
| Tick duration                   | $\Delta t$                           | `1.0e4 s` ($\approx 2.778\text{ h}$) | Matches repo $\Delta t = 10^4\text{ s}$; total run $2{,}000$ ticks $= 2.0 \times 10^7\text{ s} \approx 231.48\text{ days}$ ($\tau = 20$).                                                                 |
| Biological cells / patch at $K$ | $K V_{\text{patch}}$                 | $100$ cells                          | $5.0 \times 10^7\text{ cells/cm}^3 \times 2.0 \times 10^{-6}\text{ cm}^3 = 100$ biological cells at carrying capacity.                                                                                    |
| Super-individual factor (ABM)   | $m_{\text{rep}}$                     | `10` cells/agent                     | One ABM turtle (`normal-cell` or `tumor-cell`) represents a cluster of $10$ biological cells.                                                                                                             |
| Per-patch agent capacity (ABM)  | $M_{\text{cap},1}, M_{\text{cap},2}$ | `10` agents/patch                    | $M_{\text{cap},k} = \text{round}(K_k V_{\text{patch}} / m_{\text{rep}}) = 10$ (since $K_1 = K_2 = 5\times 10^7$).                                                                                         |
| CA patch representation         | `state`                              | $\in \{0, 1, 2\}$                    | `0 = EMPTY`, `1 = NORMAL` ($N_1 = K_1, N_2 = 0$), `2 = TUMOR` ($N_1 = 0, N_2 = K_2$).                                                                                                                     |

---

## 5. Level 1: Cellular Automaton (CA) Rules

Each patch $p$ holds `state` $\in \{\text{EMPTY}, \text{NORMAL}, \text{TUMOR}\}$, scratch buffer `next-state`, and continuous excess $H^+$ concentration `acid` ($L_p \ge 0$). Neighborhood $\mathcal{N}(p)$ is the **8-cell Moore neighborhood** (`neighbors`, respecting $y$-wrapping and non-wrapping $x$-boundaries). To preserve exact zero-flux boundary conditions at the $x$-walls (where missing out-of-domain neighbors contribute zero flux), **all CA neighbor fractions use the fixed denominator `8`** (never `count neighbors`).

### True Synchronous Update (Double Buffering)
Because NetLogo `ask patches` executes sequentially, CA transitions MUST use two separate patch passes per tick:
1. **Pass 1 (`compute-ca-next-state`):** Read `state`, `acid`, and `[state] of neighbors` only; write solely to `next-state`.
2. **Pass 2 (`commit-ca-state`):** `ask patches [ set state next-state ]` (simultaneous commit).
3. **Pass 3 (`update-acid`):** Sub-stepped diffusion + secretion + decay using the committed `state` (Sec. 7).

### Transition Probabilities (Derived from PDE Parameters)
Let $k_{\text{N}}(p) = \text{count neighbors with [state = NORMAL]}$ and $k_{\text{T}}(p) = \text{count neighbors with [state = TUMOR]}$, always normalized by fixed denominator $8$:

- **If `state = NORMAL`:**
  - Only acid-induced death applies (healthy tissue is already at $K_1$ and non-motile, $D_{N_1}=0$):
    $$P(\text{NORMAL} \to \text{EMPTY}) = 1 - \exp(-d_1 L_p \Delta t) \tag{8}$$
    At baseline $L_0 = 10^{-5}\text{ M}$, $d_1 L_0 \Delta t = 0.10 \implies P \approx 0.09516$.
  - Cannot directly become `TUMOR` (Assumption A2: $D_2(1 - 1) = 0$).

- **If `state = EMPTY`:**
  - **Normal re-colonization (Assumption N7, baseline ON):** Because binary CA patches ($\eta_1 \in \{0, 1\}$) cannot execute local regrowth inside intact cells, baseline CA (`ca-normal-recolonize? = true`) sets $\lambda_{\text{N}}(p) = r_1 \frac{k_{\text{N}}(p)}{8} \max\!\left(0,\, 1 - \alpha_{12}\frac{k_{\text{T}}(p)}{8}\right)$ as a discrete regrowth surrogate. This new binary-state assumption explicitly relaxes **A1** ($D_{N_1} = 0$) and induces effective normal spreading $D_{N_1}^{\text{eff}} \approx \frac{3 r_1 \Delta x^2}{8} = 1.5 \times 10^{-10}\text{ cm}^2/\text{s}$ (un-tuned, comparable to $D_2$). Toggling `ca-normal-recolonize? = false` sets $\lambda_{\text{N}}(p) = 0$ as the strict-$D_{N_1}=0$ ablation branch.
  - **Tumor colonization hazard:** Because NetLogo `diffuse` sends $f/8 = \frac{D_2 \Delta t}{3 \Delta x^2}$ to each of 8 neighbors (Sec. 7.1), the per-neighbor diffusive transfer rate from an adjacent `TUMOR` patch into `EMPTY` is $\frac{D_2}{3 \Delta x^2}$, so $k_{\text{T}}(p)$ tumor neighbors contribute diffusive rate $\frac{D_2 k_{\text{T}}(p)}{3 \Delta x^2} = \left(\frac{8 D_2}{3 \Delta x^2}\right)\frac{k_{\text{T}}(p)}{8}$. Combining this with the heuristic proliferative spillover rate (**Assumption N8**, not derived from a continuum limit and not tuned) gives:
    $$\lambda_{\text{T}}(p) = r_2 \max\!\left(0,\, 1 - \alpha_{21}\frac{k_{\text{N}}(p)}{8}\right)\frac{k_{\text{T}}(p)}{8} + \frac{D_2\, k_{\text{T}}(p)}{3 \Delta x^2}$$
    At canonical baseline ($\alpha_{12}=\alpha_{21}=0$, $\Delta x = 0.02\text{ cm}$, $\Delta t = 10^4\text{ s}$):
    - Proliferative part: $r_2 \Delta t \frac{k_{\text{T}}}{8} = 0.01 \cdot \frac{k_{\text{T}}}{8}$.
    - Diffusive part: $\frac{D_2 \Delta t}{3 \Delta x^2} k_{\text{T}} = \left(\frac{8 D_2 \Delta t}{3 \Delta x^2}\right)\frac{k_{\text{T}}}{8} = 0.01333 \cdot \frac{k_{\text{T}}}{8}$ (matching ABM $p_{\text{move,max}} = 0.01333$ at $k_{\text{T}} = 8$).
    - Total hazard $\lambda_{\text{T}}\Delta t = 0.02333 \cdot \frac{k_{\text{T}}(p)}{8} \le 0.02333 \ll 1$.
  - Competing exponential hazards (order-independent competing risks):
    $$P_{\text{total}} = 1 - \exp\!\left(-(\lambda_{\text{N}}(p) + \lambda_{\text{T}}(p))\Delta t\right)$$
    With probability $P_{\text{total}}$, `next-state` becomes `NORMAL` with conditional weight $\frac{\lambda_{\text{N}}}{\lambda_{\text{N}}+\lambda_{\text{T}}}$, or `TUMOR` with weight $\frac{\lambda_{\text{T}}}{\lambda_{\text{N}}+\lambda_{\text{T}}}$; otherwise stays `EMPTY`.

- **If `state = TUMOR`:**
  - Remains `TUMOR` (Assumption A4: zero acid death; tumor at carrying capacity).

---

## 6. Level 2: Agent-Based Model (ABM) Rules

### Agent Breeds and Per-Patch Capacity
- **Two turtle breeds:** `normal-cells` and `tumor-cells`.
- On each patch $p$, let $n_1(p)$ and $n_2(p)$ denote the counts of `normal-cells` and `tumor-cells` currently on $p$, with local normalized densities $\eta_{1,p} = n_1(p) / M_{\text{cap},1}$ and $\eta_{2,p} = n_2(p) / M_{\text{cap},2}$ (where $M_{\text{cap},1} = M_{\text{cap},2} = 10$ at baseline).

### Per-Tick Order of Events
1. **Normal-cell acid death and division (`ask normal-cells`):**
   - **Acid-induced death:** Each normal agent reads $L_p = [\text{acid}]_{\text{here}}$ and dies (`die`) with probability:
     $$P_{\text{die}}(L_p) = 1 - \exp(-d_1 L_p \Delta t) \tag{9}$$
   - **Logistic division (generalized with optional `alpha-12` slider, canonical `0.0`):** Surviving normal agents check current $n_1(p) = \text{count normal-cells-here}$ and $n_2(p) = \text{count tumor-cells-here}$; if $n_1(p) < M_{\text{cap},1}$, the agent divides (`hatch 1`) with probability:
     $$P_{\text{div},1}(p) = r_1 \Delta t \max\!\left(0,\; 1 - \frac{n_1(p)}{M_{\text{cap},1}} - \alpha_{12}\frac{n_2(p)}{M_{\text{cap},2}}\right) \tag{10}$$
     Capacity check is performed immediately inside `ask` before `hatch 1` so $n_1(p) \le M_{\text{cap},1}$ is strictly invariant.
2. **Tumor-cell division (`ask tumor-cells`):**
   - Each tumor agent checks current $n_2(p) = \text{count tumor-cells-here}$ and $n_1(p) = \text{count normal-cells-here}$; if $n_2(p) < M_{\text{cap},2}$, divides (`hatch 1`) with probability (canonical `alpha-21 = 0.0`):
     $$P_{\text{div},2}(p) = r_2 \Delta t \max\!\left(0,\; 1 - \frac{n_2(p)}{M_{\text{cap},2}} - \alpha_{21}\frac{n_1(p)}{M_{\text{cap},1}}\right) \tag{11}$$
3. **Tumor-cell density-dependent motility (`ask tumor-cells`):**
   - Each tumor agent uniformly selects one of the **8 Moore direction offsets** $\{(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)\}$ with probability $1/8$ each (`patch-at dx-off dy-off`). If the target patch does not exist (`nobody` at the non-wrapping $x$-walls), **no move occurs** (do not renormalize to 5 valid neighbors, ensuring exact zero-flux boundary symmetry).
   - Define local free-space motility factor on a patch $s$ as $\phi(s) = \max\!\left(0,\, 1 - \frac{n_1(s)}{M_{\text{cap},1}}\right)$, so patch diffusivity is $D(s) = D_2 \phi(s)$.
   - Compute the **symmetric harmonic-mean interface diffusivity** between $p$ and $q$:
     $$D_{pq} = \begin{cases} \dfrac{2 D(p) D(q)}{D(p) + D(q)} & \text{if } D(p) + D(q) > 0 \\ 0 & \text{otherwise} \end{cases} \tag{12}$$
     **Why harmonic mean:** Symmetry ($D_{pq} = D_{qp}$) guarantees the continuum limit is exact Fickian $\nabla\cdot(D(N_1)\nabla N_2)$ without spurious Itô drift into healthy tissue, while $D(q) = 0 \implies D_{pq} = 0$ strictly enforces Assumption A2 (zero migration into intact healthy tissue at carrying capacity).
   - The agent moves to $q$ with probability:
     $$P_{\text{move}}(p \to q) = \frac{8 D_{pq} \Delta t}{3 \Delta x^2} \cdot \mathbb{I}\big[n_2(q) < M_{\text{cap},2}\big] \tag{13}$$
     Because each of the 8 directions is sampled with probability $1/8$, the net per-neighbor jump probability is $\frac{D_{pq}\Delta t}{3\Delta x^2}$, giving $\mathbb{E}[\Delta x^2] = 6 \cdot \frac{D_{pq}\Delta t}{3\Delta x^2}\Delta x^2 = 2 D_{pq}\Delta t$, consistent with Fickian diffusivity $D_{pq}$.
4. **Acid update (`update-acid`):** Same sub-stepped Strang scheme as CA (Sec. 7), using source $S_p = r_3 K_2 \frac{n_2(p)}{M_{\text{cap},2}}$.

### Validity Conditions and Safeguards
1. **Small-probability regime:** Require $r_1 \Delta t \ll 1$, $r_2 \Delta t \ll 1$, $d_1 L_{\max} \Delta t \ll 1$, and $p_{\text{move},\max} = \frac{8 D_2 \Delta t}{3 \Delta x^2} \ll 1$.
   - At baseline ($\Delta t = 10^4\text{ s}$, $\Delta x = 0.02\text{ cm}$): $r_1\Delta t = r_2\Delta t = 0.01$, $d_1 L_0 \Delta t = 0.10$, and $p_{\text{move},\max} = 0.01333$ — all $\le 0.10$.
2. **If a parameter sweep violates any probability bound:**
   - **Acid death / CA competition:** Exponential hazard mapping $1 - e^{-\lambda \Delta t}$ keeps probabilities strictly inside $[0, 1)$.
   - **Motility or division ($p_{\text{move},\max} > 0.5$ or $r \Delta t > 0.2$):** Either reduce $\Delta t$ automatically (halving $\Delta t$ until $\max(r_1 \Delta t, r_2 \Delta t, p_{\text{move},\max}) \le 0.2$) or log a runtime validity-warning flag and clamp/sub-step motility; we enforce a pre-run check in `setup` and report any clamp/sub-stepping explicitly.

---

## 7. Acid Field: Derivation of NetLogo `diffuse` + Decay Mapping

### 7.1 Mapping NetLogo `diffuse` to Continuum Diffusivity $D_3$
In NetLogo, the observer command `diffuse acid f` ($0 \le f \le 1$) simultaneously instructs every patch $(i, j)$ to distribute a total fraction $f$ of its `acid` equally ($f/8$ each) to its $8$ Moore neighbors $(i \pm 1, j), (i, j \pm 1), (i \pm 1, j \pm 1)$ while retaining $(1 - f)$ (and keeping any missing shares at non-wrapping $x$-boundaries, which conserves total mass and yields exact zero-flux Neumann BCs).

Over one diffusion substep $\delta t$, the update at an interior patch is:
$$L^{k+1}_{i,j} - L^k_{i,j} = \frac{f}{8} \sum_{(a,b) \in \mathcal{N}_{\text{Moore}}} \left(L^k_{i+a, j+b} - L^k_{i,j}\right).$$
Expanding $L(x + a\Delta x, y + b\Delta x)$ in a 2D Taylor series through $O(\Delta x^4)$:
- The $4$ cardinal neighbors $(\pm 1, 0), (0, \pm 1)$ sum to $\Delta x^2 (L_{xx} + L_{yy}) + O(\Delta x^4)$.
- The $4$ diagonal neighbors $(\pm 1, \pm 1)$ sum to $2 \Delta x^2 (L_{xx} + L_{yy}) + O(\Delta x^4)$ (cross-terms $\pm 2\Delta x^2 L_{xy}$ cancel by symmetry).
- Combined sum over all $8$ neighbors $= 3 \Delta x^2 \nabla^2 L + O(\Delta x^4)$.

Therefore:
$$\frac{L^{k+1}_{i,j} - L^k_{i,j}}{\delta t} = \left(\frac{3 f \Delta x^2}{8\,\delta t}\right) \nabla^2 L + O(\Delta x^2). \tag{14}$$
Equating the coefficient to $D_3$ gives the exact NetLogo diffusion parameter:
$$D_3 = \frac{3 f \Delta x^2}{8\,\delta t} \qquad \Longleftrightarrow \qquad f = \frac{8 D_3 \delta t}{3 \Delta x^2}. \tag{15}$$
*(Equivalently, from random-walk second moments: $3$ of $8$ neighbor directions step by $+\Delta x$ and $3$ step by $-\Delta x$, so $\mathbb{E}[\Delta x^2] = \frac{6}{8} f \Delta x^2 = \frac{3}{4} f \Delta x^2 = 2 D_3 \delta t \implies f = \frac{8 D_3 \delta t}{3 \Delta x^2}$.)*

### 7.2 Sub-Stepping and Decay Integration (`Strang Splitting`)
Because $D_3 = 5\times 10^{-6}\text{ cm}^2/\text{s}$ and $\Delta x = 0.02\text{ cm}$ impose an explicit diffusion limit $\delta t_{\max}(f \le 0.5) = \frac{3 \times 0.5 \times (0.02)^2}{8 \times 5\times 10^{-6}} = 15\text{ s} \ll \Delta t = 10^4\text{ s}$, we split each tick $\Delta t$ into $M_{\text{outer}}$ Strang reaction-diffusion blocks of duration $\delta t_{\text{block}} = \Delta t / M_{\text{outer}}$ (rounding arguments to `12` decimal places before `ceiling` to avoid IEEE-754 `+1` jumps on exact integer ratios):
1. $M_{\text{outer}} = \max\!\left(1,\, \lceil \text{round}_{12}(d_3 \Delta t / 0.1) \rceil\right)$ ($= 11$ at baseline, so $d_3 \delta t_{\text{block}} \le 0.1$).
2. $K_{\text{diff}} = \max\!\left(1,\, \left\lceil \text{round}_{12}\!\left(\dfrac{8 D_3 \delta t_{\text{block}}}{3 f_{\max} \Delta x^2}\right) \right\rceil\right)$ with $f_{\max} = 0.5$ ($= 61$ at baseline, giving $f = 0.49677 \le 0.5$, strictly non-oscillatory and positivity-preserving; tests must not hard-code substep counts).
3. **Exact affine reaction step** over duration $\tau_r$ ($= \delta t_{\text{block}}/2$ for half-steps, or $\delta t_{\text{block}}$ for interior combined steps) holding local secretion $S_p = r_3 K_2 \eta_{2,p}$ fixed:
   $$L_p \leftarrow L_p e^{-d_3 \tau_r} + \frac{S_p}{d_3}\left(1 - e^{-d_3 \tau_r}\right) \qquad (\text{or } L_p + S_p \tau_r \text{ if } d_3 \tau_r < 10^{-12}). \tag{16}$$
   Executed as: `half-reaction` $\to$ ($K_{\text{diff}} \times$ `diffuse acid f`) $\to$ `[(full-reaction -> K_diff x diffuse)] x (M_outer - 1)` $\to$ `half-reaction`. This ensures positivity ($L_p \ge 0$), exact uniform equilibrium $L^* = r_3 N_2 / d_3$, and exact zero-source decay $e^{-d_3 \Delta t}$. Direct continuum measurement against a fine-step ($M_{\text{outer}}=400$) reference with a sharp strip source yields relative $L_2$ splitting error $= 1.57\%$ ($L_\infty = 3.07\%$) at $t = 2\times 10^5\text{ s}$, while Gaussian pure-diffusion/decay tests match Method-of-Images to $4.78\times 10^{-5}$ ($0.0048\%$).

### 7.3 Unit Test Against Analytic Gaussian (Method of Images, Decay OFF and ON)
With tumor and normal cells absent ($N_1 = N_2 = 0$, $S_p = 0$), initialize a uniform line source along column `pxcor = 40` ($x_0 = 40.5\,\Delta x = 0.81\text{ cm}$, $L_{\text{init}} = 1.0\text{ M}$ at every $y$ in that column) and run $N_{\text{ticks}} = 1$ tick ($t = \Delta t = 1.0 \times 10^4\text{ s}$). At $t = 1.0 \times 10^4\text{ s}$, $\sigma = \sqrt{2 D_3 t} = \sqrt{0.1} \approx 0.3162\text{ cm}$, so the reflecting boundaries at $x = 0$ and $x = 1.60\text{ cm}$ lie $\approx 2.53\,\sigma$ from $x_0$ ($\sim 0.6\%$ mass per wall). Therefore, the analytic reference on $[0, L_x]$ **must use the Method of Images** for zero-flux Neumann boundaries:
$$L_{\text{images}}(x, t) = \frac{L_{\text{init}}\,\Delta x}{\sqrt{4 \pi D_3 t}} \sum_{m=-10}^{10} \left[ \exp\!\left(-\frac{(x - x_0 - 2 m L_x)^2}{4 D_3 t}\right) + \exp\!\left(-\frac{(x + x_0 - 2 m L_x)^2}{4 D_3 t}\right) \right]$$
Evaluate both:
1. **Decay OFF ($d_3 = 0$):** compare $y$-averaged acid profile against $L_{\text{images}}(x, t)$.
2. **Decay ON ($d_3 = 1.1\times 10^{-4}\text{ s}^{-1}$):** compare $y$-averaged acid profile against $e^{-d_3 t}\,L_{\text{images}}(x, t)$.
**Acceptance criterion:** Relative $L_2$ error $< 1\%$ in both cases, plus exact mass conservation for $d_3 = 0$ and exact $\exp(-d_3 t)$ total mass decay for $d_3 > 0$.

---

## 8. Planar-Front Setup & 1D PDE Comparison

- **Geometry & Boundaries:** $80 \times 20$ patches ($L_x = 1.60\text{ cm}$, $L_y = 0.40\text{ cm}$); `world-wraps-x = false` (zero-flux Neumann walls at $x = 0$ and $x = L_x$), `world-wraps-y = true` (periodic along $y$ to eliminate top/bottom wall artifacts).
- **Initial Tumor Strip:**
  - Strip $0 \le x < x_{\text{init}} = 0.20\text{ cm}$ (`pxcor` $0..9$, $10$ columns):
    - **CA:** `state = TUMOR` ($\eta_2 = 1, \eta_1 = 0$).
    - **ABM:** $M_{\text{cap},2} = 10$ `tumor-cells` per patch, $0$ `normal-cells`.
  - Healthy tissue $x \ge 0.20\text{ cm}$ (`pxcor` $10..79$, $70$ columns):
    - **CA:** `state = NORMAL` ($\eta_1 = 1, \eta_2 = 0$).
    - **ABM:** $M_{\text{cap},1} = 10$ `normal-cells` per patch, $0$ `tumor-cells`.
  - Initial excess acid everywhere: `acid = 0` ($L(x, y, 0) = 0$).
- **Matching 1D Cartesian PDE Reference (Dual Grid):**
  - **Lattice-matched grid:** $N_x = 80$ cell-centered points $x_i = (i + 0.5)\Delta x$ ($i = 0..79$, $\Delta x = 0.02\text{ cm}$), zero-flux Neumann BCs, identical step IC ($N_2 = K_2, N_1 = 0$ for $x < 0.20\text{ cm}$; $N_1 = K_1, N_2 = 0$ for $x \ge 0.20\text{ cm}$; $L = 0$ everywhere), integrated with `solve_ivp` MoL (`BDF`/`Radau`, sparse Jacobian, `rtol <= 1e-9`) and clean Crank-Nicolson to $t = 2.0 \times 10^7\text{ s}$.
  - **Fine-grid continuum reference:** $\Delta x_{\text{fine}} = 0.0025\text{ cm}$ ($N_x = 640$, $8\times$ finer, where $r_2 \Delta x_{\text{fine}}^2 / D_2 = 0.03125 \ll 1$), isolating spatial lattice bias from discrete CA/ABM rule and stochastic effects.
- **$y$-Averaging Reduction:**
  At each logged tick $t_k$, NetLogo exports column averages across $j = 0..N_y-1$:
  $$\bar{\eta}_1(x_i, t_k) = \frac{1}{N_y}\sum_{j=0}^{N_y-1} \eta_{1}(i,j,t_k), \qquad \bar{\eta}_2(x_i, t_k) = \frac{1}{N_y}\sum_{j=0}^{N_y-1} \eta_{2}(i,j,t_k), \qquad \bar{L}(x_i, t_k) = \frac{1}{N_y}\sum_{j=0}^{N_y-1} L(i,j,t_k).$$

---

## 9. Metrics

1. **Front Position ($x_{N_2}(t)$ and $x_{N_1}(t)$) and Censoring:**
   - **Tumor front $x_{N_2}(t)$:** Rightmost location where $\bar{\eta}_2(x, t) = \theta_{\text{front}} = 0.5$, computed by linear interpolation between the last column with $\bar{\eta}_2 \ge 0.5$ and the adjacent column $< 0.5$. If no column crosses $0.5$ (e.g., all columns $\ge 0.5$ or $< 0.5$), reported explicitly as `"undefined"` (`NaN` in Python) and treated as censored rather than clamped to a boundary sentinel.
   - **Normal tissue front $x_{N_1}(t)$:** Leftmost location where $\bar{\eta}_1(x, t) = \theta_{\text{front}} = 0.5$, computed by linear interpolation between adjacent columns straddling $0.5$. If no column has $\bar{\eta}_1 \ge 0.5$, reported explicitly as `"undefined"` (`NaN` in Python) and treated as censored (never clamped to $L_x$); all summary tables report `valid-n` and undefined fraction.
2. **Front Speed Estimator ($c_{\text{est}}$) & Fit Window:**
   - Ordinary least-squares slope of $x_{N_2}(t)$ vs. $t$ over the post-transient window $t \in [5.0 \times 10^6\text{ s},\; 2.0 \times 10^7\text{ s}]$ ($\tau \in [5, 20]$, ticks $500$–$2{,}000$; cf. Gatenby & Gawlinski Fig. 2 caption noting transient decay by $\tau \approx 5$), truncated earlier only if $x_{N_2}$ comes within $3\ell_{\text{acid}}$ of $L_x$. Report $c_{\text{est}}$ in $\text{cm/s}$ and $\text{mm/day}$ alongside regression $R^2$.
   - *(Short smoke/CI test window in NetLogo: $[50, 200]$ ticks purely to confirm positive finite speed in headless verification.)*
3. **Tumor-Normal Hypocellular Gap Width ($\Delta_{\text{gap}}$):**
   $$\Delta_{\text{gap}}(t) = x_{N_1}(t) - x_{N_2}(t)$$
   Reported at $t = 2.0 \times 10^7\text{ s}$ and as the time-average over the fit window ($\Delta_{\text{gap}} > 0$: hypocellular gap; $\Delta_{\text{gap}} < 0$: infiltrative overlap).
4. **True Relative Error:**
   - **Pointwise relative error** (matching repo `Crank-Nicholson Error Calculation.xlsx`): $e_i = |u_{\text{ref}, i} - u_{\text{num}, i}| / |u_{\text{ref}, i}|$ (where $|u_{\text{ref}, i}| > 0$).
   - **Global $L_2$ and $L_\infty$ relative errors** (for PDE convergence and profile comparisons with zero tails):
     $$\text{RelErr}_{L_2} = \frac{\|u_{\text{num}} - u_{\text{ref}}\|_2}{\|u_{\text{ref}}\|_2}, \qquad \text{RelErr}_{L_\infty} = \frac{\|u_{\text{num}} - u_{\text{ref}}\|_\infty}{\|u_{\text{ref}}\|_\infty}.$$

---

## 10. Run Plan

1. **Python ODE & PDE Studies (continuum):**
   - **Well-mixed 0D ODE convergence ($D_2 = D_3 = 0$):** Integrate $(N_1, N_2, L)$ across $\Delta t \in \{100, 250, 500, 1000, 2000, 4000\}\text{ s}$ with Forward Euler and RK2 against a fine `solve_ivp` (`Radau`, `rtol=1e-12`) reference to verify temporal orders $p=1$ (Euler) and $p=2$ (RK2).
   - **Radial PDE solver verification (repo IC, $R = 0.5\text{ cm}$, $N_r = 101$):**
     - Cross-check fresh `solve_ivp` MoL (`BDF`/`Radau`, sparse Jacobian, `rtol <= 1e-9`) against the tabulated Excel MoL (`Crank-Nicholson Error Calculation.xlsx` cols `A:E`) and clean conservative CN (face-averaged $D$, symmetric ghost-cell BCs, $6D_0/\Delta r^2$ at $r=0$) vs. verbatim `crank_nicolson_baseline.py`.
     - **Euler/RK2 CFL stability scan around radial CFL ($\Delta r^2/(2 D_3) = 2.5\text{ s}$; measured stability transition between $1.5\text{ s}$ stable and $2.5\text{ s}$ unstable):** scan $\Delta t \in \{0.25, 0.5, 0.75, 0.85, 1.0, 1.5, 2.5, 5.0\}\text{ s}$ ($t = 100\text{ s}$ window, plus step-count comparison vs. CN's $500$ steps at $\Delta t = 10^4\text{ s}$).
   - **Planar 1D Cartesian PDE studies ($L_x = 1.60\text{ cm}$, $t_{\text{final}} = 2.0 \times 10^7\text{ s}$):**
     - **Euler/RK2 CFL stability scan around 1D planar CFL ($\Delta x^2/(2 D_3) = 40.0\text{ s}$ at $\Delta x = 0.02\text{ cm}$):** scan $\Delta t \in \{5, 10, 20, 35, 40, 42, 50, 80\}\text{ s}$ and report step counts vs. CN ($2{,}000$ steps at $\Delta t = 10^4\text{ s}$).
     - **Dual-grid continuum reference & $r_3$ sensitivity sweep:** Solve with `solve_ivp` MoL (`BDF`/`Radau`, sparse Jacobian, `rtol <= 1e-9`) and clean CN at both $\Delta x = 0.02\text{ cm}$ ($N_x = 80$) and $\Delta x_{\text{fine}} = 0.0025\text{ cm}$ ($N_x = 640$) across $r_3 \in \{0.11, 0.22, 1.1, 2.2, 2.75, 4.4\}\times 10^{-17}\text{ M}\cdot\text{cm}^3/(\text{cell}\cdot\text{s})$ ($\delta_1 \in \{0.5, 1.0, 5.0, 10.0, 12.5, 20.0\}$).
<!-- 2. **NetLogo Headless Verification Suite & Benchmark (NetLogo):**
   - Benchmark one $2{,}000$-tick run for both `CA` and `ABM` early to establish total BehaviorSpace runtime (using `--threads`).
   - Required headless tests: `smoke` (10 ticks, both `CA` and `ABM`), `determinism_a`/`determinism_b`, `invariants`, `diffusion_vs_gaussian` (Method of Images, decay OFF and decay ON), `growth_vs_logistic`, `planar_front_short` (200 ticks). -->
3. **Monte Carlo Cross-Validation & Sensitivity (Monte Carlo):**
   - **Baseline CA vs. ABM vs. 1D PDE:** `framework` $\in \{\text{CA}, \text{ABM}\}$ (using CA baseline `ca-normal-recolonize? = true`), baseline $r_3 = 2.2\times 10^{-17}$ ($\delta_1 = 10.0$), `ticks = 2000`, **$N_{\text{rep}} = 20$ seeds** (`random-seed` enumerated `1..20`), reporting $\text{mean} \pm 95\%\text{ CI}$ ($t_{0.975, 19} = 2.093$); plus strict-$D_{N_1}=0$ CA ablation (`ca-normal-recolonize? = false`, 10–20 seeds).
   - **Acid-production sensitivity sweep:** $r_3 \in \{0.11, 0.22, 1.1, 2.2, 4.4\}\times 10^{-17}\text{ M}\cdot\text{cm}^3/(\text{cell}\cdot\text{s})$ ($\delta_1 \in \{0.5, 1.0, 5.0, 10.0, 20.0\}$), `framework` $\in \{\text{CA (true)}, \text{CA (false ablation)}, \text{ABM}\}$, **$N_{\text{rep}} = 10$ seeds** (`1..10` for every sweep row), comparing front speed and gap width vs. both PDE grids.
   - **Population-granularity check (ABM):** `patch-capacity` $M_{\text{cap}} \in \{5, 10, 20, 40\}$ (**$N_{\text{rep}} = 10$ seeds**, `1..10`).

---
