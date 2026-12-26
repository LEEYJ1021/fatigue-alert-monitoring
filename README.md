# Response Fatigue in Alert-Based AI Monitoring: Causal Estimators and Threshold Governance

Replication code, results and figures for a simulation study of what happens to causal estimators and alert thresholds when a human reviewer's response probability falls with alert exposure.

The study has two components:

- **Part A, causal panel model.** A seeded Monte Carlo study of difference-in-differences (DiD), mediation and instrumental-variable (IV) estimators under response fatigue, shared reviewer workload and standard identification violations.
- **Part B, threshold model.** A cost-minimising alert threshold in which response probability depends on alert volume.

The two parts use separate fatigue parameters (κ in Part A, λ in Part B) and are analysed independently. All data are simulated.

![Model structure](figures/revision/Fig1_model_structure.png)

---

## Contents

1. [Headline results](#1-headline-results)
2. [Repository layout](#2-repository-layout)
3. [Quick start](#3-quick-start)
4. [Where each manuscript item comes from](#4-where-each-manuscript-item-comes-from)
5. [Methods as implemented](#5-methods-as-implemented)
6. [Results and figures](#6-results-and-figures)
7. [File and column reference](#7-file-and-column-reference)
8. [Reproducibility](#8-reproducibility)
9. [Implementation notes and legacy outputs](#9-implementation-notes-and-legacy-outputs)
10. [Scope](#10-scope)
11. [licence](#11-licence)

---

## 1. Headline results

| Question | Result |
|---|---|
| Valid design (S0) | All estimators recover their targets; 95% CI coverage 93.0–97.3% |
| Entity-level fatigue (κ = 0.15 / 0.30) | DiD displaced by −69% / −116% from the constant-response benchmark; effective response 0.50 / 0.36 against a nominal 0.70 |
| Fatigue-adjusted targets | Coverage 93.0–96.3% |
| Fully shared, randomly assigned reviewer workload | DiD displacement attenuates to −7% / −13% |
| Fully shared, specialised queues | DiD displacement −28% / −51% |
| Threshold, base calibration | τ* rises from 0.19 (full remediation) to 0.32–0.60 under fatigue; simulated saving falls from 72.8% to 19.5–51.9% |
| Threshold, 900 configurations | Fatigue optimum is never below the full-remediation optimum; no monitoring is optimal in 235 (26%) |

**Global ordering result.** Write the cost under response function p(V) as the full-remediation cost plus g(τ) = C_FN·N_pos·[1 − p(V(τ))]·TPR(τ). If g is strictly decreasing, every cost-minimising threshold under p(V) is at least as large as every minimiser under full remediation. No differentiability, uniqueness or monotone likelihood ratio is needed. The result does not order two arbitrary response functions, such as exponential fatigue and a constant p.

---

## 2. Repository layout

```text
fatigue-alert-monitoring/
├── README.md
├── LICENSE
├── requirements.txt
├── run_all.sh                        # original pipeline (base results and original figures)
├── run_revision.sh                   # full revised pipeline
├── .gitignore
│
├── src/
│   ├── mc_experiment.py              # core: DGP, estimators, Monte Carlo, threshold model
│   ├── extra_analyses.py             # sensitivity, reference panels, gamma, bootstrap, shared workload
│   ├── manuscript_supplement.py      # Table A1, A2, A6, IV ratio, first-stage F, grid summary
│   ├── figures_revised.py            # revised black-and-white figures (PNG + PDF)
│   ├── fig1_causal_loop.py           # legacy figure script
│   ├── fig2_coverage.py              # legacy figure script
│   └── fig3_threshold.py             # legacy figure script
│
├── results/
│   ├── mc_estimator_performance.csv  # base Monte Carlo output
│   ├── mc_scenario_diagnostics.csv
│   ├── threshold_*.csv / .json       # base threshold model output
│   └── revision/                     # revised analyses
│       ├── fig2_data.csv
│       ├── scenario_supplement.csv
│       ├── reference_panels.csv
│       ├── table3_revised.csv
│       ├── kappa_p0_N.csv
│       ├── panel_length.csv
│       ├── shared_workload.csv
│       ├── gamma_uncertainty.csv
│       ├── gamma_misspecification.csv
│       ├── bootstrap.csv
│       ├── iv_population_ratio.csv
│       ├── threshold_oneway.csv
│       ├── threshold_factorial.csv
│       ├── threshold_summary.csv
│       └── foc_check_full.csv
│
└── figures/
    ├── fig1_causal_loop.png          # legacy figures
    ├── fig2_coverage_heatmap.png
    ├── fig3_threshold_fatigue.png
    └── revision/                     # revised figures, 600 dpi PNG and vector PDF
        ├── Fig1_model_structure.{png,pdf}
        ├── Fig2_coverage.{png,pdf}
        ├── Fig3_threshold.{png,pdf}
        ├── Fig4_fatigue_boundaries.{png,pdf}
        ├── Fig5_threshold_sensitivity.{png,pdf}
        ├── Fig6_no_monitoring_region.{png,pdf}
        ├── FigA1_gamma_uncertainty.{png,pdf}
        └── captions.md
```

`results/mc_raw.csv` (one row per replication, scenario and estimator) is written by the core script and ignored by git.

---

## 3. Quick start

```bash
git clone <repository-url>
cd fatigue-alert-monitoring
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
bash run_revision.sh
```

Step by step, in this order:

```bash
python src/mc_experiment.py                 # base Monte Carlo and threshold model
python src/extra_analyses.py kappa          # fatigue intensity, baseline response, sample size
python src/extra_analyses.py ref            # 20 reference panels per kappa; fatigue-adjusted coverage
python src/extra_analyses.py threshold      # one-way and 900-cell factorial sensitivity
python src/extra_analyses.py gamma          # uncertainty and misspecification of gamma
python src/extra_analyses.py boot           # cluster bootstrap (needs "ref" first)
python src/extra_analyses.py shared         # shared reviewer workload
python src/manuscript_supplement.py         # remaining manuscript quantities (needs "threshold")
python src/figures_revised.py               # all revised figures (needs all of the above)
```

The full pipeline takes roughly 8–9 minutes on a single CPU environment. The bootstrap step is the longest (about 4 minutes).

To rebuild selected figures only:

```bash
python src/figures_revised.py fig2 fig4     # any of: fig1 ... fig6, figA1
```

```mermaid
flowchart LR
    A[mc_experiment.py] --> B[results/]
    A -. imported by .-> C[extra_analyses.py]
    C --> D[results/revision/]
    C -. imported by .-> E[manuscript_supplement.py]
    E --> D
    B --> F[figures_revised.py]
    D --> F
    F --> G[figures/revision/]
```

---

## 4. Where each manuscript item comes from

| Manuscript item | Content | File (under `results/` unless stated) |
|---|---|---|
| Table 1 | Target recovery and most consequential departure | `revision/fig2_data.csv`, `mc_estimator_performance.csv` |
| Table 2 | Constant-response and fatigue-adjusted coverage | `revision/fig2_data.csv` (constant), `revision/table3_revised.csv` (adjusted) |
| Table 3 | Shared reviewer workload | `revision/shared_workload.csv` |
| Table 4 | Threshold governance | `threshold_fatigue_table.csv`, `threshold_regret_table.csv` |
| Table A1 | Recovery of response probability | `revision/scenario_supplement.csv` |
| Table A2 | First-order-condition check | `revision/foc_check_full.csv` |
| Table A3 | Reference targets and Monte Carlo SE | `revision/reference_panels.csv` (mean and SE by κ) |
| Table A4 | Cluster bootstrap | `revision/bootstrap.csv` |
| Table A5 | Effective response by κ and p₀ | `revision/kappa_p0_N.csv` (N = 2,500) |
| Table A6 | Balanced panel length | `revision/panel_length.csv` |
| §3.3, §5.1 | IV population ratio and first-stage F | `revision/iv_population_ratio.csv`, `revision/scenario_supplement.csv` |
| §5.5 | Uncertainty in the recovered probability | `revision/scenario_supplement.csv`, `revision/gamma_uncertainty.csv` |
| §5.6 | Factorial grid summary | `revision/threshold_summary.csv` |
| Figs. 1–6, A1 | All figures | `figures/revision/` |

**File-name note:** `table3_revised.csv` feeds **Table 2** of the revised manuscript; table numbering changed after the file was named.

---

## 5. Methods as implemented

### 5.1 Data-generating process (`gen_panel`)

| Element | Specification |
|---|---|
| Entities and periods | N = 2,500; T_i ∈ {4,5,6,7} with probabilities (0.4, 0.3, 0.2, 0.1) |
| Complexity | m_i ~ N(1.2, 0.6²); log x_it = m_i + 0.3 e_it |
| Latent propensity | u_i ~ N(0,1) |
| Alerts, t ≥ 2 | Bernoulli with logit b₀ − b₁(log x_{i,t−2} − 1.2) + u_i; b₀ = −0.36, b₁ = 0.5 |
| Initialisation | At t = 2, x_{i,0} ≡ x_{i,1}; no alert at t = 1 |
| Remediation | Probability p₀·exp(−κ·max(C_it − 1, 0)), where C_it includes the current alert |
| Unresolved drift | D_it = cumulative alerts not remediated |
| Outcome | Y = 0.85 − 0.01(log x − 1.2) + η_i + φ_u u_i + κ_m(m_i − 1.2) − γD + δ(t−1)·Treated + ε |
| Noise | η_i, ε_it ~ N(0, 0.02²); γ = 0.02 |
| Treated | C_i3 = 2 (alerts in both periods 2 and 3) |

### 5.2 Scenarios

| Scenario | Departure | Argument |
|---|---|---|
| S0 | Valid design, p₀ = 0.70 | defaults |
| S1, S2 | p₀ = 0.50, 0.90 | `p0` |
| S3, S4 | Treated-group pre-trend | `delta = -0.002, -0.005` |
| S5, S6 | Response fatigue | `kappa = 0.15, 0.30` |
| S7 | Unobserved confounder | `phi_u = -0.03` |
| S8 | Invalid instrument | `kappa_m = -0.02` |

Each scenario uses 400 replications with seed `2026 + scenario index`.

### 5.3 Estimators and analytical targets

All standard errors are clustered by entity.

| Estimator | Specification | Target under constant p |
|---|---|---|
| DiD | Y on Treated, Post (t ≥ 4), Treated×Post, log x | −γ(1−p)·ΔC_adj |
| Path a | D on C, log x | 1 − p |
| Indirect a×b (pooled and FE) | Product of paths, Sobel SE | −γ(1−p) |
| Direct c′ | Y on D, C, log x | 0 |
| IV 2SLS | Y on I = C/t, instrumented by lag-2 log x | −γ(1−p)·Cov(z̃,C)/Cov(z̃,I) |
| Naive OLS | Same equation, not instrumented | −γ(1−p)·Cov(Ĩ,C)/Var(Ĩ) |

- **ΔC_adj** is the Treated×Post coefficient from regressing C on the DiD regressors (Frisch–Waugh–Lovell).
- **z̃, Ĩ** are residualised on a constant and current log-complexity. The population IV ratio is about 4.03, while the mean period index is about 4.17.
- **Effective response** is p_eff = 1 − ΔD_adj/ΔC_adj. It is interpretable as a share when ΔC_adj > 0 and 0 ≤ ΔD_adj ≤ ΔC_adj.
- **Recovered response** is p̂ = 1 + β̂₃/(γ·ΔC_adj). Its interpretation requires parallel trends and a correct γ.

### 5.4 Shared reviewer workload

Entities are assigned to reviewers (100 per reviewer). Fatigue exposure is (1−w)·C_it + w·L_jt, where L_jt is the average cumulative alert load per observed entity of reviewer j, with w ∈ {0, 0.5, 1}. Assignment is random or specialised (grouped by latent alert propensity). Setting w = 0 reproduces the core data-generating process, and the script asserts this before running.

### 5.5 Threshold model

| Element | Specification |
|---|---|
| Score model | Binormal; negative N(−0.863, 0.683²), positive N(0.585, 0.285²); AUC 0.975 |
| Calibration points | (FPR, TPR) = (0.078, 0.954) at 0.105 and (0.011, 0.343) at 0.70 (illustrative design values) |
| Classes and costs | N_pos = 7,841; N_neg = 121,104; C_FN : C_FP = 5 : 1 |
| Response | p(V) = exp(−λV/V_ref), V_ref = V(0.105) |
| Base grid | τ ∈ [0, 1], step 0.0005 |
| Sensitivity grid | τ ∈ [−4, 2]; optima above 1.9 are recorded as "no monitoring" |

The threshold is defined on the score scale and need not be a probability.

Factorial levels: response at V_ref {0.5, 0.7, 0.9}; cost ratio {1, 2, 5, 10, 20}; prevalence {0.01, 0.03, 0.061, 0.15, 0.30}; detector separation {0.6, 0.8, 1.0, 1.2}; review cost per alert {0, 0.1, 0.5}. V_ref is held fixed as reviewer capacity.

---

## 6. Results and figures

### 6.1 Coverage and displacement

![Coverage](figures/revision/Fig2_coverage.png)

Large figures are 95% CI coverage of the analytical target; small figures are signed relative bias. In S5 and S6, Δ marks displacement from the constant-response benchmark, which reflects movement of the estimand.

### 6.2 Threshold under fatigue

![Threshold](figures/revision/Fig3_threshold.png)

### 6.3 Fatigue intensity and workload allocation

![Boundary conditions](figures/revision/Fig4_fatigue_boundaries.png)

### 6.4 Threshold sensitivity

![One-way sensitivity](figures/revision/Fig5_threshold_sensitivity.png)

![No-monitoring region](figures/revision/Fig6_no_monitoring_region.png)

Among the 626 configurations in which the fatigue, constant-response and full-remediation models all have finite optima, the fatigue threshold exceeds the full-remediation threshold in all cases, and exceeds the constant-response threshold in 87%.

### 6.5 Uncertainty in the drift penalty

![Gamma uncertainty](figures/revision/FigA1_gamma_uncertainty.png)

With a 20% coefficient of variation in γ, intervals that treat γ as known can lose substantial coverage (down to 54% under κ = 0.30). Propagating the uncertainty restores coverage to about 93–95%.

---

## 7. File and column reference

All files below are in `results/revision/`.

| File | Key columns |
|---|---|
| `fig2_data.csv` | `scenario`, `estimator`, `coverage` (0–1), `rel_bias_pct` |
| `scenario_supplement.csv` | `beta`, `target`, `dC_adj`, `p_hat`, `p_hat_q025`, `p_hat_q975`, `p_eff`, `mean_response`, `direct_c_pooled`, `iv_ratio`, `F_median`, `F_min` |
| `reference_panels.csv` | `kappa`, `seed`, `DiD`, `path_a`, `ind_pooled`, `ind_fe`, `iv`, `p_eff` |
| `table3_revised.csv` | `kappa`, `estimator`, `target`, `target_mcse`, `mean_est`, `rel_bias_pct`, `coverage` |
| `kappa_p0_N.csv` | `N`, `p0`, `kappa`, `mean_response`, `p_eff`, `p_hat`, `displacement_pct`, `coverage_bench` |
| `panel_length.csv` | `T`, `kappa`, `p_eff`, `p_hat`, `displacement_pct`, `coverage_bench` |
| `shared_workload.csv` | `assign`, `w`, `kappa`, `mean_response`, `p_eff`, `p_hat`, `displacement_pct`, `cov_bench`, `cov_adj_entity`, `cov_adj_reviewer` |
| `gamma_uncertainty.csv` | `N`, `p0`, `kappa`, `gamma_cv`, `p_hat_mean`, `p_hat_sd`, `coverage_naive`, `coverage_prop`, `width`, `outside_01` |
| `gamma_misspecification.csv` | `gamma_ratio` = γ̂/γ, and the implied limit of p̂ for several true p |
| `bootstrap.csv` | `scenario`, `quantity`, `mean_est`, `mc_sd`, `analytic_se`, `boot_se`, `cov_analytic`, `cov_boot` |
| `iv_population_ratio.csv` | `seed`, `iv_ratio`, `t_bar` |
| `threshold_oneway.csv` | `factor`, `value`, `tau_fat`, `tau_p1`, `tau_const`, `alerts`, `saving_pct`, `saving_p1_pct`, `regret_pct`, flags |
| `threshold_factorial.csv` | `lam_p`, `ratio`, `prev`, `sep`, `cr`, then the same outputs as above |
| `threshold_summary.csv` | `quantity`, `value` |
| `foc_check_full.csv` | `model`, `tau_opt`, `LR_at_opt`, `LR_formula`, `rel_diff_pct` |

In the threshold files, `inf` means that no monitoring is optimal. `lr_nonmono` marks optima beyond the monotone likelihood-ratio region; `edge` marks optima on the search boundary.

---

## 8. Reproducibility

- All random number generators are explicitly seeded. No external data are used.
- The revised pipeline was run on a fresh clone of this repository. The base results were unchanged, and the revision CSV values and PNG figures matched those used for the manuscript.
- Tested with Python 3.12.3, NumPy 2.5.4, pandas 3.0.6, SciPy 1.18.1 and Matplotlib 3.11.2. `requirements.txt` does not pin versions, so small floating-point differences are possible elsewhere.
- Monte Carlo error of a 95% coverage estimate with 400 replications is about 1.1 percentage points.

---

## 9. Implementation notes and legacy outputs

- **Base versus revised targets.** `mc_experiment.py` retains the original target definitions (raw four-cell ΔC for DiD; mean period index for IV and OLS). The revised manuscript uses the covariate-adjusted and covariance-ratio targets in `results/revision/`. Point estimates and standard errors are the same; bias and coverage relative to the targets can differ.
- **Scenario S9.** The core script still produces an exploratory S9 row (`decay = 0.1`). It weights each newly unresolved alert by exp(−decay·t) according to calendar period and then keeps that weight. This is not decay of accumulated drift over time, and S9 is not part of the revised manuscript.
- **Two response-rate measures.** `effective_p` in `mc_scenario_diagnostics.csv` and `mean_response` in `kappa_p0_N.csv` pool all seven generated periods. `mean_response` in `scenario_supplement.csv` and `shared_workload.csv` uses observed periods only; the manuscript reports the observed-period values.
- **Cost-ratio scope.** `foc_check()` in the core script uses the base 5:1 ratio.
- **Legacy figures.** The `fig1_`–`fig3_` scripts and the images directly under `figures/` are kept for version history. Use `figures/revision/` for the revised manuscript.

---

## 10. Scope

Results are established in a controlled, calibrated simulation, which allows estimators to be checked against known targets. Magnitudes are specific to this design. Natural extensions include fitting response models to operational alert logs, linking κ and λ, and modelling closed-loop dynamics.

---

## 11. licence

**Licence:** MIT (see `LICENSE`).
