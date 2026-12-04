# Patient-level validation on MIMIC-IV

Cohort: 25060 patients in the loader output; eligible 9517 (excluded: {'index_not_confirmed_in_window': 3807, 'too_few_early': 5864, 'no_future': 4157, 'egfr0_out_of_domain': 1715}). Split: temporal (test = anchor_year_group 2017 - 2019, 2020 - 2022); 8662 training and 855 test patients. eGFR thinned to one median value per 90 days; observed window = first 2 years after the confirmed index.

## Cohort selection

Exclusions in order of application: {'index_not_confirmed_in_window': 3807, 'too_few_early': 5864, 'no_future': 4157, 'egfr0_out_of_domain': 1715}. Covariates come from the observed window only; values missing there or imputed by the loader were replaced by training-patient medians ({'a1c': 6.8, 'uacr0': 16.7, 'sbp': 131.0}; values imputed: {'a1c': 4606, 'uacr0': 7731, 'sbp': 4275}).

| Group | Patients | Mean age at index | Female | Median first eGFR | Median follow-up (y) | Recorded death |
|---|---|---|---|---|---|---|
| Included | 9517 | 64.7 | 51 % | 76.4 | 7.1 | 31 % |
| Excluded: index not confirmable in the window | 3807 | 62.9 | 44 % | 83.0 | 6.0 | 25 % |
| Excluded: too few visits in the window | 5864 | 64.8 | 46 % | 79.5 | 2.1 | 28 % |
| Excluded: first eGFR outside 20-110 | 1715 | 50.5 | 47 % | 110.5 | 4.0 | 30 % |
| Excluded: no held-out visit in a horizon | 4157 | 68.1 | 44 % | 75.0 | 1.4 | 33 % |

Measurement-noise model learned from the training patients (28203 short-interval pairs): Student-t, scale 3.10 mL/min/1.73 m², 2.5 degrees of freedom (SD 6.93). The degrees of freedom sit at the lower limit of the fit (2.5): the short-interval differences are at least as heavy-tailed as the heaviest Student-t allowed, as expected when 90-day medians pool different numbers of draws.

Between-visit deviation learned from the training patients' held-out visits (20631 visits): variance 39.3 + 20.8 × (years since the last observation) (mL/min/1.73 m²)², i.e. SD 7.8 at 1 year and 10.1 at 3 years; log-likelihood gain 0.21 per visit over measurement noise alone.

## Horizon 1y after the last observed visit (n = 808 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 17.50 | 12.72 | +2.86 | — | — |
| Last observed value | 13.73 | 9.70 | +2.09 | 87 % | 7.26 |
| Per-patient OLS slope | 20.40 | 13.87 | -2.36 | 71 % | 10.44 |
| Per-patient Theil-Sen slope | 20.81 | 14.12 | -2.04 | — | — |
| Mixed-model slope (empirical Bayes) | 15.74 | 11.21 | -1.28 | 74 % | 8.53 |
| Least squares, rate only | 14.43 | 10.56 | -3.06 | — | — |
| MLP ensemble (current app) | 15.15 | 11.22 | +1.47 | 64 % | 8.66 |
| NPE, uniform prior | 14.73 | 10.35 | -1.98 | 70 % | 7.88 |
| NPE, reweighted to the learned prior | 14.36 | 10.13 | -1.04 | 71 % | 7.76 |
| NPE, retrained on the learned prior | 14.20 | 10.08 | -0.85 | 71 % | 7.72 |
| **NPE, learned prior + between-visit deviation** | 14.20 | 10.08 | -0.85 | 85 % | 7.47 |
| **Hybrid: NPE + learned residual correction** | 12.78 | 9.36 | +1.37 | 87 % | 6.80 |
| Gradient boosting (trained on MIMIC) | 12.74 | 9.41 | +1.35 | 86 % | 6.83 |

## Horizon 3y after the last observed visit (n = 408 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 19.69 | 14.93 | +1.75 | — | — |
| Last observed value | 19.63 | 13.72 | +6.30 | 87 % | 9.91 |
| Per-patient OLS slope | 37.23 | 26.28 | -3.47 | 64 % | 20.44 |
| Per-patient Theil-Sen slope | 37.65 | 26.62 | -2.76 | — | — |
| Mixed-model slope (empirical Bayes) | 27.17 | 19.61 | -2.22 | 71 % | 15.04 |
| Least squares, rate only | 21.64 | 16.04 | -6.57 | — | — |
| MLP ensemble (current app) | 18.78 | 13.95 | +0.56 | 60 % | 10.99 |
| NPE, uniform prior | 21.55 | 15.41 | -3.95 | 69 % | 11.74 |
| NPE, reweighted to the learned prior | 20.95 | 14.85 | -1.99 | 66 % | 11.63 |
| NPE, retrained on the learned prior | 20.67 | 14.64 | -1.77 | 68 % | 11.49 |
| **NPE, learned prior + between-visit deviation** | 20.67 | 14.64 | -1.77 | 83 % | 10.98 |
| **Hybrid: NPE + learned residual correction** | 17.28 | 12.42 | +2.55 | 85 % | 9.17 |
| Gradient boosting (trained on MIMIC) | 17.27 | 12.49 | +2.54 | 84 % | 9.19 |

## Horizon 5y after the last observed visit (n = 38 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 20.00 | 16.37 | -3.00 | — | — |
| Last observed value | 18.73 | 12.58 | +9.97 | 87 % | 8.60 |
| Per-patient OLS slope | 47.69 | 30.87 | +5.62 | 71 % | 25.57 |
| Per-patient Theil-Sen slope | 52.64 | 32.41 | +7.99 | — | — |
| Mixed-model slope (empirical Bayes) | 26.65 | 19.57 | +3.34 | 74 % | 14.57 |
| Least squares, rate only | 23.91 | 17.68 | -7.98 | — | — |
| MLP ensemble (current app) | 21.50 | 15.99 | -1.59 | 58 % | 12.55 |
| NPE, uniform prior | 17.67 | 12.44 | -1.13 | 76 % | 9.83 |
| NPE, reweighted to the learned prior | 17.61 | 11.92 | +1.20 | 76 % | 9.91 |
| NPE, retrained on the learned prior | 17.74 | 12.55 | +1.33 | 79 % | 10.05 |
| **NPE, learned prior + between-visit deviation** | 17.74 | 12.55 | +1.33 | 89 % | 9.69 |
| **Hybrid: NPE + learned residual correction** | 15.98 | 12.57 | +2.11 | 87 % | 8.80 |
| Gradient boosting (trained on MIMIC) | 16.16 | 12.66 | +1.44 | 84 % | 8.96 |

## All horizons pooled (n = 1254 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 18.32 | 13.55 | +2.32 | — | — |
| Last observed value | 16.05 | 11.10 | +3.70 | 87 % | 8.16 |
| Per-patient OLS slope | 28.07 | 18.42 | -2.48 | 69 % | 14.15 |
| Per-patient Theil-Sen slope | 28.71 | 18.74 | -1.97 | — | — |
| Mixed-model slope (empirical Bayes) | 20.53 | 14.20 | -1.45 | 73 % | 10.83 |
| Least squares, rate only | 17.43 | 12.56 | -4.35 | — | — |
| MLP ensemble (current app) | 16.63 | 12.25 | +1.08 | 62 % | 9.54 |
| NPE, uniform prior | 17.33 | 12.06 | -2.60 | 70 % | 9.20 |
| NPE, reweighted to the learned prior | 16.89 | 11.72 | -1.28 | 70 % | 9.08 |
| NPE, retrained on the learned prior | 16.69 | 11.64 | -1.09 | 70 % | 9.01 |
| **NPE, learned prior + between-visit deviation** | 16.69 | 11.64 | -1.09 | 84 % | 8.68 |
| **Hybrid: NPE + learned residual correction** | 14.50 | 10.46 | +1.78 | 86 % | 7.63 |
| Gradient boosting (trained on MIMIC) | 14.48 | 10.51 | +1.74 | 85 % | 7.66 |

## Differences versus NPE, learned prior + between-visit deviation (patient bootstrap, 95 % CI)

Method minus reference. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points (nominal 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +0.36 to +2.88 | +1.11 to +2.74 | — | — | — |
| Last observed value | -1.47 to +0.20 | -1.12 to +0.03 | -0.90 to -0.16 | +0 to +4 | -0.024 to +0.046 |
| Per-patient OLS slope | +8.95 to +13.89 | +5.76 to +7.91 | +4.61 to +6.42 | -18 to -12 | -0.107 to -0.018 |
| Per-patient Theil-Sen slope | +9.53 to +14.73 | +5.96 to +8.33 | — | — | — |
| Mixed-model slope (empirical Bayes) | +2.75 to +5.02 | +1.97 to +3.17 | +1.66 to +2.66 | -13 to -9 | -0.039 to +0.024 |
| Least squares, rate only | -0.22 to +1.71 | +0.30 to +1.52 | — | — | — |
| MLP ensemble (current app) | -1.08 to +0.95 | -0.10 to +1.33 | +0.27 to +1.42 | -25 to -19 | -0.009 to +0.072 |
| NPE, uniform prior | +0.38 to +0.92 | +0.26 to +0.59 | +0.36 to +0.68 | -17 to -12 | -0.022 to +0.004 |
| NPE, reweighted to the learned prior | +0.01 to +0.39 | -0.05 to +0.22 | +0.28 to +0.54 | -17 to -12 | -0.028 to -0.005 |
| NPE, retrained on the learned prior | +0.00 to +0.00 | +0.00 to +0.00 | +0.26 to +0.42 | -16 to -12 | -0.020 to -0.001 |
| Hybrid: NPE + learned residual correction | -3.03 to -1.44 | -1.71 to -0.69 | -1.43 to -0.68 | +0 to +4 | +0.006 to +0.063 |
| Gradient boosting (trained on MIMIC) | -3.04 to -1.43 | -1.67 to -0.60 | -1.42 to -0.62 | -1 to +3 | -0.002 to +0.062 |

## Differences versus Gradient boosting (trained on MIMIC) (patient bootstrap, 95 % CI)

Method minus reference. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points (nominal 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +2.94 to +4.84 | +2.46 to +3.62 | — | — | — |
| Last observed value | +1.09 to +2.02 | +0.20 to +0.99 | +0.25 to +0.75 | -0 to +3 | -0.036 to +0.003 |
| Per-patient OLS slope | +10.81 to +16.28 | +6.66 to +9.18 | +5.44 to +7.60 | -20 to -13 | -0.144 to -0.039 |
| Per-patient Theil-Sen slope | +11.49 to +16.97 | +6.89 to +9.56 | — | — | — |
| Mixed-model slope (empirical Bayes) | +4.77 to +7.33 | +2.95 to +4.43 | +2.56 to +3.80 | -15 to -9 | -0.070 to -0.004 |
| Least squares, rate only | +1.97 to +3.92 | +1.40 to +2.66 | — | — | — |
| MLP ensemble (current app) | +1.48 to +2.91 | +1.25 to +2.22 | +1.49 to +2.30 | -26 to -20 | -0.028 to +0.036 |
| NPE, uniform prior | +1.90 to +3.83 | +0.95 to +2.17 | +1.05 to +2.03 | -18 to -13 | -0.077 to -0.002 |
| NPE, reweighted to the learned prior | +1.53 to +3.34 | +0.65 to +1.79 | +0.97 to +1.88 | -18 to -13 | -0.085 to -0.007 |
| NPE, retrained on the learned prior | +1.43 to +3.04 | +0.60 to +1.67 | +0.93 to +1.79 | -17 to -13 | -0.075 to -0.002 |
| NPE, learned prior + between-visit deviation | +1.43 to +3.04 | +0.60 to +1.67 | +0.62 to +1.42 | -3 to +1 | -0.062 to +0.002 |
| Hybrid: NPE + learned residual correction | -0.19 to +0.23 | -0.24 to +0.12 | -0.15 to +0.09 | -0 to +2 | -0.013 to +0.022 |

## Event: eGFR < 30 at a held-out visit (patients ≥ 30 at the end of the window)

| Method | Visits | Events | AUC | Brier |
|---|---|---|---|---|
| Last observed value | 1148 | 56 | 0.867 | 0.041 |
| Per-patient OLS slope | 1148 | 56 | 0.793 | 0.090 |
| Mixed-model slope (empirical Bayes) | 1148 | 56 | 0.847 | 0.063 |
| MLP ensemble (current app) | 1148 | 56 | 0.886 | 0.040 |
| NPE, uniform prior | 1148 | 56 | 0.844 | 0.067 |
| NPE, reweighted to the learned prior | 1148 | 56 | 0.837 | 0.062 |
| NPE, retrained on the learned prior | 1148 | 56 | 0.843 | 0.061 |
| NPE, learned prior + between-visit deviation | 1148 | 56 | 0.853 | 0.059 |
| Hybrid: NPE + learned residual correction | 1148 | 56 | 0.888 | 0.038 |
| Gradient boosting (trained on MIMIC) | 1148 | 56 | 0.884 | 0.038 |

## Identifiability of the patient parameters (test patients)

Posterior contraction = 1 − posterior variance / prior variance (median over patients; 0 = the data add nothing, 1 = fully determined). Stage 1 is relative to the uniform box, stage 2 to the learned population prior.

| Posterior | Contraction of q | Contraction of log rate | Median SD q | Median SD log rate | Median corr(q, log rate) | Patients with abs corr > 0.5 |
|---|---|---|---|---|---|---|
| Uniform prior (stage 1) | 0.07 | 0.40 | 0.75 | 1.27 | -0.12 | 7 % |
| Learned prior (stage 2) | 0.25 | 0.57 | 0.31 | 1.07 | -0.11 | 1 % |

## Population prior learned from the training patients (empirical Bayes)

K = 3 component(s), chosen by held-out marginal likelihood ({1: 0.028, 2: 0.063, 3: 0.069}). Prior box: q 0.8–3.5, injury rate 0.02–6× the population rate. Importance-sampling efficiency of the reweighted stage-1 draws on the test patients: 14 % (the retrained stage-2 network needs no weights).

Components are ordered by injury rate. Brackets: 95 % interval over 30 patient-bootstrap refits.

| Component | Weight | Mean q | SD q | Median injury rate | SD log rate |
|---|---|---|---|---|---|
| 1 | 0.65 [0.59–0.71] | 1.97 [1.84–2.02] | 0.33 | 0.08× [0.08–0.08] | 0.19 |
| 2 | 0.25 [0.20–0.30] | 1.92 [1.89–1.97] | 0.15 | 1.46× [0.72–2.24] | 1.13 |
| 3 | 0.10 [0.04–0.13] | 1.94 [1.80–2.41] | 0.72 | 4.84× [4.60–5.45] | 0.07 |

Warning: a component lies within two SDs of an edge of the injury-rate box; the box may be truncating that part of the population.

## Provenance

NephroQ 0.19.0, commit aa69d3b79ff1; model configuration hash 98aceecd9d48; cohort content hash 0xc64be1d8b70f2310; seed 0; network weights {'stage1': '15e99f57d4e1', 'stage2': '68bb9c288e95'}; Python 3.12.7, numpy 2.5.3, scikit-learn 1.9.1, torch 2.15.0+cpu.
