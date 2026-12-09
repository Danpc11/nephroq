# External validation on a Thai outpatient CKD cohort

Cohort: 923 patients in the loader output; eligible 537 (excluded: {'index_not_confirmed_in_window': 77, 'too_few_early': 28, 'no_future': 188, 'egfr0_out_of_domain': 93}). Split: external: all components learned on the 8662 MIMIC-IV training patients (temporal (test = anchor_year_group 2017 - 2019, 2020 - 2022)) and frozen; scored on Thai outpatient CKD cohort (Thammasat University Hospital, 2018-2022; Anumas et al. 2025, doi 10.1080/0886022X.2025.2593732), patients with diabetes, UACR missing; 8662 training and 537 test patients. eGFR thinned to one median value per 90 days; observed window = first 2 years after the confirmed index.

## Cohort selection

Exclusions in order of application: {'index_not_confirmed_in_window': 77, 'too_few_early': 28, 'no_future': 188, 'egfr0_out_of_domain': 93}. Covariates come from the observed window only; values missing there or imputed by the loader were replaced by training-patient medians ({'a1c': 6.8, 'uacr0': 16.7, 'sbp': 131.0}; values imputed, training + test: {'a1c': 4742, 'uacr0': 7546, 'sbp': 4102}; in the external cohort: {'a1c': 537, 'uacr0': 537, 'sbp': 0}).

| Group | Patients | Mean age at index | Female | Median first eGFR | Median follow-up (y) |
|---|---|---|---|---|---|
| Included | 537 | 65.6 | 49 % | 65.5 | 4.4 |
| Excluded: index not confirmable in the window | 77 | 64.0 | 60 % | 40.7 | 3.5 |
| Excluded: too few visits in the window | 28 | 62.5 | 61 % | 71.1 | 2.4 |
| Excluded: first eGFR outside 20-110 | 93 | 47.1 | 65 % | 114.3 | 2.5 |
| Excluded: no held-out visit in a horizon | 188 | 64.1 | 48 % | 80.0 | 1.9 |

Measurement-noise model learned from the training patients (28203 short-interval pairs): Student-t, scale 3.10 mL/min/1.73 m², 2.5 degrees of freedom (SD 6.93). The degrees of freedom sit at the lower limit of the fit (2.5): the short-interval differences are at least as heavy-tailed as the heaviest Student-t allowed, as expected when 90-day medians pool different numbers of draws.

Between-visit deviation learned from the training patients' held-out visits (20631 visits): variance 39.3 + 20.8 × (years since the last observation) (mL/min/1.73 m²)², i.e. SD 7.8 at 1 year and 10.1 at 3 years; log-likelihood gain 0.21 per visit over measurement noise alone.

q-pooled network: trained under the learned prior with q collapsed onto its population mean (1.96); its own between-visit deviation, fitted the same way: variance 40.3 + 20.6 × years.

Level-dependent drift of the deviation (q-pooled network, training patients): mean = years since the last visit × (+0.44 -0.75 × (last eGFR − 60)/30 -0.04 × max(last eGFR − 90, 0)/10) mL/min/1.73 m² per year, i.e. 30: +1.19, 45: +0.82, 60: +0.44, 75: +0.07, 90: -0.30, 105: -0.74 per year at those last eGFR values; variance 38.0 + 22.6 × years; log-likelihood gain 0.23 per visit over measurement noise alone.

q fixed at the trial-calibrated value (1.52; added in v0.20.4 because the empirical-Bayes mean of q depends on the network seed): network trained under the learned prior with q collapsed onto that value; deviation variance 39.6 + 19.7 × years; with drift, mean = years × (+0.30 -0.55 × (last eGFR − 60)/30 -0.11 × max(last eGFR − 90, 0)/10), variance 38.9 + 20.6 × years.

Covariate mixed model (training patients, covariates centred): intercept +74.161, age -0.758, female -0.171, a1c +0.066, log2_uacr -2.696, sbp -0.004, time -2.327, age × time -0.005, female × time +0.241, a1c × time -0.362, log2_uacr × time -0.438, sbp × time -0.028; random-effect covariance [[354.93, -6.82], [-6.82, 32.5]]; residual variance 64.82.

## Horizon 1y after the last observed visit (n = 530 patient-visits)

Errors in mL/min/1.73 m². Bias = mean of predicted − observed eGFR (negative: the forecast falls faster than the observations).

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 14.24 | 10.57 | +1.39 | — | — |
| Last observed value | 9.12 | 6.49 | +3.04 | 97 % | 4.76 |
| Per-patient OLS slope | 12.07 | 8.78 | +0.36 | 71 % | 6.48 |
| Per-patient Theil-Sen slope | 12.71 | 8.98 | +0.36 | — | — |
| Mixed-model slope (empirical Bayes) | 10.07 | 7.21 | +0.44 | 86 % | 5.33 |
| Covariate mixed model (Gregorich 2023 style) | 8.88 | 6.32 | +0.12 | 95 % | 4.88 |
| Least squares, rate only | 10.61 | 7.96 | -2.87 | — | — |
| MLP ensemble (current app) | 12.05 | 9.17 | +1.04 | 69 % | 6.88 |
| NPE, uniform prior | 9.38 | 6.50 | -0.92 | 82 % | 4.82 |
| NPE, reweighted to the learned prior | 9.24 | 6.47 | -0.28 | 81 % | 4.84 |
| NPE, retrained on the learned prior | 9.17 | 6.42 | -0.25 | 81 % | 4.81 |
| NPE, learned prior + between-visit deviation | 9.17 | 6.42 | -0.25 | 94 % | 4.88 |
| NPE + deviation, q fixed at the prior mean (ablation) | 9.21 | 6.48 | +0.03 | 93 % | 4.93 |
| NPE, q pooled at the population mean + deviation | 9.02 | 6.42 | -0.01 | 94 % | 4.83 |
| **NPE, q pooled + deviation with level-dependent drift** | 9.05 | 6.52 | +0.40 | 94 % | 4.85 |
| NPE, q fixed at the trial value + deviation | 9.09 | 6.47 | +0.65 | 94 % | 4.88 |
| NPE, q fixed at the trial value + deviation with drift | 9.15 | 6.58 | +0.91 | 94 % | 4.91 |
| **Hybrid: NPE + learned residual correction** | 8.92 | 6.53 | +0.88 | 95 % | 4.80 |
| Gradient boosting (trained on MIMIC) | 8.85 | 6.55 | +0.84 | 94 % | 4.77 |

## Horizon 3y after the last observed visit (n = 321 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 15.71 | 12.18 | -1.05 | — | — |
| Last observed value | 14.13 | 10.54 | +6.99 | 94 % | 6.84 |
| Per-patient OLS slope | 23.19 | 17.55 | +4.14 | 63 % | 13.17 |
| Per-patient Theil-Sen slope | 23.46 | 17.70 | +4.15 | — | — |
| Mixed-model slope (empirical Bayes) | 18.55 | 13.85 | +2.90 | 81 % | 10.20 |
| Covariate mixed model (Gregorich 2023 style) | 14.95 | 11.04 | +0.57 | 92 % | 8.21 |
| Least squares, rate only | 15.63 | 11.35 | -4.27 | — | — |
| MLP ensemble (current app) | 14.34 | 10.98 | -0.77 | 66 % | 8.34 |
| NPE, uniform prior | 14.09 | 9.68 | -0.95 | 77 % | 7.25 |
| NPE, reweighted to the learned prior | 13.96 | 9.66 | +0.32 | 73 % | 7.42 |
| NPE, retrained on the learned prior | 13.68 | 9.56 | +0.39 | 75 % | 7.30 |
| NPE, learned prior + between-visit deviation | 13.68 | 9.56 | +0.39 | 91 % | 7.10 |
| NPE + deviation, q fixed at the prior mean (ablation) | 13.24 | 9.45 | +0.41 | 90 % | 7.04 |
| NPE, q pooled at the population mean + deviation | 13.28 | 9.55 | +0.51 | 90 % | 7.05 |
| **NPE, q pooled + deviation with level-dependent drift** | 13.43 | 9.78 | +1.69 | 91 % | 7.22 |
| NPE, q fixed at the trial value + deviation | 12.81 | 9.18 | +1.25 | 90 % | 6.87 |
| NPE, q fixed at the trial value + deviation with drift | 12.96 | 9.44 | +2.01 | 89 % | 6.97 |
| **Hybrid: NPE + learned residual correction** | 12.64 | 9.15 | +1.47 | 91 % | 6.73 |
| Gradient boosting (trained on MIMIC) | 12.81 | 9.41 | +1.53 | 90 % | 6.89 |

## All horizons pooled (n = 851 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 14.81 | 11.17 | +0.47 | — | — |
| Last observed value | 11.27 | 8.02 | +4.53 | 96 % | 5.54 |
| Per-patient OLS slope | 17.14 | 12.09 | +1.79 | 68 % | 9.00 |
| Per-patient Theil-Sen slope | 17.56 | 12.27 | +1.79 | — | — |
| Mixed-model slope (empirical Bayes) | 13.89 | 9.72 | +1.37 | 84 % | 7.17 |
| Covariate mixed model (Gregorich 2023 style) | 11.55 | 8.10 | +0.29 | 94 % | 6.13 |
| Least squares, rate only | 12.74 | 9.24 | -3.40 | — | — |
| MLP ensemble (current app) | 12.96 | 9.85 | +0.36 | 68 % | 7.43 |
| NPE, uniform prior | 11.39 | 7.70 | -0.93 | 80 % | 5.74 |
| NPE, reweighted to the learned prior | 11.26 | 7.68 | -0.05 | 78 % | 5.82 |
| NPE, retrained on the learned prior | 11.09 | 7.61 | -0.01 | 79 % | 5.75 |
| NPE, learned prior + between-visit deviation | 11.09 | 7.61 | -0.01 | 93 % | 5.72 |
| NPE + deviation, q fixed at the prior mean (ablation) | 10.91 | 7.60 | +0.17 | 92 % | 5.73 |
| NPE, q pooled at the population mean + deviation | 10.82 | 7.60 | +0.19 | 93 % | 5.67 |
| **NPE, q pooled + deviation with level-dependent drift** | 10.91 | 7.75 | +0.89 | 93 % | 5.75 |
| NPE, q fixed at the trial value + deviation | 10.65 | 7.49 | +0.88 | 92 % | 5.63 |
| NPE, q fixed at the trial value + deviation with drift | 10.75 | 7.66 | +1.33 | 92 % | 5.68 |
| **Hybrid: NPE + learned residual correction** | 10.48 | 7.52 | +1.11 | 93 % | 5.53 |
| Gradient boosting (trained on MIMIC) | 10.52 | 7.63 | +1.10 | 92 % | 5.57 |

## Metrics as reported by Gregorich et al. 2023

R² = 1 − SSE/SST of the point forecast over the held-out visits of the horizon; calibration slope = slope of observed on predicted (1 = ideal); C = concordance of predicted and observed eGFR, (Kendall τ + 1)/2. Their external validation (DIACORE, type 2 diabetes, one baseline eGFR): R² 0.70 → 0.58 and C 0.83 → 0.79 from year 2 to year 5, calibration slope 1.09–1.13.

| Method | R² 1y | R² 3y | Slope 1y | Slope 3y | C 1y | C 3y |
|---|---|---|---|---|---|---|
| Population parameters | 0.74 | 0.69 | 0.95 | 0.97 | 0.85 | 0.83 |
| Last observed value | 0.89 | 0.75 | 0.96 | 0.92 | 0.91 | 0.87 |
| Per-patient OLS slope | 0.82 | 0.33 | 0.84 | 0.60 | 0.88 | 0.81 |
| Per-patient Theil-Sen slope | 0.80 | 0.32 | 0.82 | 0.59 | 0.88 | 0.81 |
| Mixed-model slope (empirical Bayes) | 0.87 | 0.57 | 0.90 | 0.70 | 0.90 | 0.83 |
| Covariate mixed model (Gregorich 2023 style) | 0.90 | 0.72 | 0.93 | 0.78 | 0.91 | 0.86 |
| Least squares, rate only | 0.86 | 0.70 | 1.00 | 0.92 | 0.89 | 0.83 |
| MLP ensemble (current app) | 0.82 | 0.74 | 1.00 | 1.00 | 0.87 | 0.84 |
| NPE, uniform prior | 0.89 | 0.75 | 0.96 | 0.90 | 0.90 | 0.86 |
| NPE, reweighted to the learned prior | 0.89 | 0.76 | 0.96 | 0.89 | 0.90 | 0.86 |
| NPE, retrained on the learned prior | 0.89 | 0.77 | 0.96 | 0.90 | 0.90 | 0.86 |
| NPE, learned prior + between-visit deviation | 0.89 | 0.77 | 0.96 | 0.90 | 0.90 | 0.86 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.89 | 0.78 | 0.96 | 0.91 | 0.90 | 0.86 |
| NPE, q pooled at the population mean + deviation | 0.90 | 0.78 | 0.97 | 0.92 | 0.90 | 0.86 |
| NPE, q pooled + deviation with level-dependent drift | 0.90 | 0.78 | 1.00 | 0.98 | 0.90 | 0.86 |
| NPE, q fixed at the trial value + deviation | 0.90 | 0.80 | 0.99 | 0.94 | 0.90 | 0.86 |
| NPE, q fixed at the trial value + deviation with drift | 0.89 | 0.79 | 1.01 | 1.00 | 0.90 | 0.86 |
| Hybrid: NPE + learned residual correction | 0.90 | 0.80 | 1.02 | 1.02 | 0.91 | 0.87 |
| Gradient boosting (trained on MIMIC) | 0.90 | 0.80 | 1.03 | 1.04 | 0.91 | 0.86 |

## Differences versus NPE, q pooled + deviation with level-dependent drift, all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +2.85 to +5.16 | +2.67 to +4.24 | — | — | — |
| Last observed value | -0.25 to +0.97 | -0.19 to +0.72 | -0.46 to +0.04 | +1 to +4 | +0.004 to +0.036 |
| Per-patient OLS slope | +5.04 to +7.46 | +3.61 to +5.17 | +2.69 to +3.88 | -29 to -22 | -0.090 to -0.032 |
| Per-patient Theil-Sen slope | +5.39 to +7.86 | +3.71 to +5.31 | — | — | — |
| Mixed-model slope (empirical Bayes) | +2.08 to +3.89 | +1.41 to +2.57 | +0.99 to +1.85 | -11 to -6 | -0.029 to +0.006 |
| Covariate mixed model (Gregorich 2023 style) | +0.04 to +1.20 | -0.08 to +0.81 | +0.11 to +0.67 | -1 to +2 | -0.009 to +0.017 |
| Least squares, rate only | +1.04 to +2.62 | +0.97 to +2.01 | — | — | — |
| MLP ensemble (current app) | +1.22 to +2.98 | +1.53 to +2.76 | +1.23 to +2.20 | -29 to -22 | -0.054 to +0.009 |
| NPE, uniform prior | -0.08 to +1.18 | -0.30 to +0.24 | -0.20 to +0.22 | -16 to -11 | -0.024 to +0.003 |
| NPE, reweighted to the learned prior | -0.08 to +0.91 | -0.28 to +0.16 | -0.11 to +0.26 | -18 to -13 | -0.023 to +0.002 |
| NPE, retrained on the learned prior | -0.18 to +0.63 | -0.34 to +0.06 | -0.15 to +0.16 | -16 to -12 | -0.018 to +0.003 |
| NPE, learned prior + between-visit deviation | -0.18 to +0.63 | -0.34 to +0.06 | -0.15 to +0.11 | -1 to +1 | -0.011 to +0.008 |
| NPE + deviation, q fixed at the prior mean (ablation) | -0.24 to +0.28 | -0.32 to +0.05 | -0.13 to +0.11 | -2 to -0 | -0.020 to +0.003 |
| NPE, q pooled at the population mean + deviation | -0.20 to +0.02 | -0.26 to -0.04 | -0.14 to -0.02 | -1 to +0 | -0.003 to +0.006 |
| NPE, q fixed at the trial value + deviation | -0.50 to -0.01 | -0.41 to -0.09 | -0.21 to -0.02 | -2 to +0 | -0.005 to +0.013 |
| NPE, q fixed at the trial value + deviation with drift | -0.41 to +0.09 | -0.23 to +0.05 | -0.15 to +0.03 | -1 to +0 | -0.008 to +0.008 |
| Hybrid: NPE + learned residual correction | -0.98 to +0.16 | -0.59 to +0.12 | -0.44 to -0.00 | -1 to +2 | -0.009 to +0.023 |
| Gradient boosting (trained on MIMIC) | -0.94 to +0.21 | -0.49 to +0.28 | -0.42 to +0.08 | -2 to +1 | -0.008 to +0.026 |

## Differences versus Gradient boosting (trained on MIMIC), all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +3.31 to +5.30 | +2.91 to +4.21 | — | — | — |
| Last observed value | +0.24 to +1.20 | -0.04 to +0.77 | -0.25 to +0.18 | +2 to +5 | +0.002 to +0.020 |
| Per-patient OLS slope | +5.28 to +8.06 | +3.63 to +5.35 | +2.78 to +4.12 | -29 to -21 | -0.107 to -0.033 |
| Per-patient Theil-Sen slope | +5.57 to +8.47 | +3.77 to +5.53 | — | — | — |
| Mixed-model slope (empirical Bayes) | +2.29 to +4.51 | +1.45 to +2.80 | +1.10 to +2.15 | -11 to -6 | -0.044 to +0.003 |
| Covariate mixed model (Gregorich 2023 style) | +0.23 to +1.79 | -0.03 to +0.98 | +0.23 to +0.91 | -0 to +3 | -0.020 to +0.010 |
| Least squares, rate only | +1.29 to +3.02 | +1.02 to +2.17 | — | — | — |
| MLP ensemble (current app) | +1.74 to +3.15 | +1.69 to +2.73 | +1.45 to +2.29 | -28 to -21 | -0.056 to -0.008 |
| NPE, uniform prior | -0.03 to +1.87 | -0.41 to +0.55 | -0.17 to +0.52 | -15 to -10 | -0.041 to +0.002 |
| NPE, reweighted to the learned prior | -0.05 to +1.65 | -0.40 to +0.49 | -0.08 to +0.58 | -17 to -12 | -0.042 to +0.001 |
| NPE, retrained on the learned prior | -0.20 to +1.35 | -0.47 to +0.41 | -0.15 to +0.50 | -16 to -11 | -0.038 to +0.003 |
| NPE, learned prior + between-visit deviation | -0.20 to +1.35 | -0.47 to +0.41 | -0.13 to +0.44 | -1 to +2 | -0.029 to +0.006 |
| NPE + deviation, q fixed at the prior mean (ablation) | -0.26 to +1.01 | -0.44 to +0.37 | -0.11 to +0.42 | -3 to +1 | -0.038 to +0.004 |
| NPE, q pooled at the population mean + deviation | -0.34 to +0.87 | -0.43 to +0.35 | -0.17 to +0.36 | -2 to +2 | -0.024 to +0.008 |
| NPE, q pooled + deviation with level-dependent drift | -0.21 to +0.94 | -0.28 to +0.49 | -0.08 to +0.42 | -1 to +2 | -0.026 to +0.008 |
| NPE, q fixed at the trial value + deviation | -0.36 to +0.54 | -0.48 to +0.18 | -0.16 to +0.26 | -2 to +2 | -0.018 to +0.007 |
| NPE, q fixed at the trial value + deviation with drift | -0.23 to +0.62 | -0.31 to +0.35 | -0.11 to +0.31 | -2 to +1 | -0.023 to +0.005 |
| Hybrid: NPE + learned residual correction | -0.26 to +0.16 | -0.29 to +0.05 | -0.15 to +0.06 | -0 to +2 | -0.014 to +0.009 |

## Event: eGFR < 30 at a held-out visit (patients ≥ 30 at the end of the window)

| Method | Visits | Events | AUC | Brier |
|---|---|---|---|---|
| Last observed value | 717 | 54 | 0.950 | 0.046 |
| Per-patient OLS slope | 717 | 54 | 0.871 | 0.076 |
| Mixed-model slope (empirical Bayes) | 717 | 54 | 0.919 | 0.060 |
| Covariate mixed model (Gregorich 2023 style) | 717 | 54 | 0.934 | 0.054 |
| MLP ensemble (current app) | 717 | 54 | 0.910 | 0.057 |
| NPE, uniform prior | 717 | 54 | 0.920 | 0.053 |
| NPE, reweighted to the learned prior | 717 | 54 | 0.919 | 0.051 |
| NPE, retrained on the learned prior | 717 | 54 | 0.922 | 0.052 |
| NPE, learned prior + between-visit deviation | 717 | 54 | 0.928 | 0.053 |
| NPE + deviation, q fixed at the prior mean (ablation) | 717 | 54 | 0.924 | 0.053 |
| NPE, q pooled at the population mean + deviation | 717 | 54 | 0.931 | 0.050 |
| NPE, q pooled + deviation with level-dependent drift | 717 | 54 | 0.930 | 0.050 |
| NPE, q fixed at the trial value + deviation | 717 | 54 | 0.934 | 0.049 |
| NPE, q fixed at the trial value + deviation with drift | 717 | 54 | 0.931 | 0.049 |
| Hybrid: NPE + learned residual correction | 717 | 54 | 0.937 | 0.046 |
| Gradient boosting (trained on MIMIC) | 717 | 54 | 0.939 | 0.047 |

## Composite event: eGFR fallen ≥ 40 % from the last observed value, or < 15, at a held-out visit

The published comparator is the original 4-variable Kidney Failure Risk Equation (age, sex, eGFR, UACR; hazard ratios of Tangri et al. 2011, validated by Tangri et al. 2016), evaluated at the end of the observed window and used as a ranking only (AUC), because its outcome is kidney failure, not this composite, and its baseline survival is not applied. UACR is treated as missing and imputed with the MIMIC-IV training median for every patient, so the last column (UACR measured) is empty.

| Method | All AUC | All Brier | Last eGFR < 60 AUC | Last eGFR < 60 Brier | Last eGFR < 60, UACR measured AUC | Last eGFR < 60, UACR measured Brier |
|---|---|---|---|---|---|---|
| Visits (events) | 851 (95) | — | 418 (85) | — | 0 (0) | — |
| KFRE, 4-variable (linear predictor) | 0.887 | — | 0.879 | — | — | — |
| Last observed value | 0.907 | 0.055 | 0.910 | 0.089 | — | — |
| Per-patient OLS slope | 0.886 | 0.078 | 0.895 | 0.114 | — | — |
| Mixed-model slope (empirical Bayes) | 0.894 | 0.064 | 0.905 | 0.097 | — | — |
| Covariate mixed model (Gregorich 2023 style) | 0.906 | 0.061 | 0.916 | 0.098 | — | — |
| MLP ensemble (current app) | 0.810 | 0.088 | 0.714 | 0.152 | — | — |
| NPE, uniform prior | 0.889 | 0.060 | 0.898 | 0.086 | — | — |
| NPE, reweighted to the learned prior | 0.879 | 0.060 | 0.888 | 0.087 | — | — |
| NPE, retrained on the learned prior | 0.888 | 0.059 | 0.895 | 0.088 | — | — |
| NPE, learned prior + between-visit deviation | 0.895 | 0.060 | 0.896 | 0.091 | — | — |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.890 | 0.059 | 0.887 | 0.092 | — | — |
| NPE, q pooled at the population mean + deviation | 0.895 | 0.058 | 0.899 | 0.089 | — | — |
| NPE, q pooled + deviation with level-dependent drift | 0.889 | 0.060 | 0.890 | 0.092 | — | — |
| NPE, q fixed at the trial value + deviation | 0.899 | 0.057 | 0.897 | 0.091 | — | — |
| NPE, q fixed at the trial value + deviation with drift | 0.894 | 0.059 | 0.895 | 0.095 | — | — |
| Hybrid: NPE + learned residual correction | 0.902 | 0.061 | 0.908 | 0.101 | — | — |
| Gradient boosting (trained on MIMIC) | 0.885 | 0.068 | 0.876 | 0.114 | — | — |

**Per horizon, last eGFR < 60 (primary comparison).** The KFRE gives a patient one score at every horizon while each method gives one per horizon, so pooling horizons (the table above) favours the methods; the comparison is therefore made within each horizon. AUC, and AUC(method) − AUC(KFRE) with its patient-bootstrap 95 % CI. Horizons with fewer than 10 events are left out: none.

| Method | 1y: AUC | 1y: ΔAUC vs KFRE | 3y: AUC | 3y: ΔAUC vs KFRE |
|---|---|---|---|---|
| Visits (events) | 256 (42) | — | 162 (43) | — |
| KFRE, 4-variable (linear predictor) | 0.952 | — | 0.816 | — |
| Last observed value | 0.959 | +0.007 (-0.001 to +0.016) | 0.797 | -0.018 (-0.052 to +0.007) |
| Per-patient OLS slope | 0.949 | -0.003 (-0.021 to +0.016) | 0.804 | -0.012 (-0.088 to +0.065) |
| Mixed-model slope (empirical Bayes) | 0.953 | +0.001 (-0.013 to +0.014) | 0.812 | -0.004 (-0.064 to +0.061) |
| Covariate mixed model (Gregorich 2023 style) | 0.954 | +0.002 (-0.010 to +0.014) | 0.829 | +0.013 (-0.033 to +0.059) |
| MLP ensemble (current app) | 0.776 | -0.176 (-0.247 to -0.107) | 0.608 | -0.207 (-0.304 to -0.119) |
| NPE, uniform prior | 0.950 | -0.002 (-0.017 to +0.013) | 0.812 | -0.004 (-0.076 to +0.073) |
| NPE, reweighted to the learned prior | 0.951 | -0.001 (-0.016 to +0.013) | 0.795 | -0.020 (-0.095 to +0.057) |
| NPE, retrained on the learned prior | 0.946 | -0.006 (-0.023 to +0.008) | 0.809 | -0.006 (-0.075 to +0.067) |
| NPE, learned prior + between-visit deviation | 0.949 | -0.002 (-0.018 to +0.011) | 0.804 | -0.012 (-0.080 to +0.056) |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.932 | -0.020 (-0.069 to +0.013) | 0.802 | -0.014 (-0.082 to +0.058) |
| NPE, q pooled at the population mean + deviation | 0.951 | -0.001 (-0.013 to +0.013) | 0.807 | -0.008 (-0.075 to +0.061) |
| NPE, q pooled + deviation with level-dependent drift | 0.955 | +0.003 (-0.009 to +0.017) | 0.788 | -0.027 (-0.103 to +0.053) |
| NPE, q fixed at the trial value + deviation | 0.956 | +0.005 (-0.007 to +0.018) | 0.793 | -0.023 (-0.089 to +0.040) |
| NPE, q fixed at the trial value + deviation with drift | 0.955 | +0.003 (-0.008 to +0.015) | 0.793 | -0.022 (-0.094 to +0.047) |
| Hybrid: NPE + learned residual correction | 0.952 | +0.001 (-0.019 to +0.022) | 0.811 | -0.005 (-0.063 to +0.052) |
| Gradient boosting (trained on MIMIC) | 0.944 | -0.007 (-0.029 to +0.016) | 0.729 | -0.087 (-0.151 to -0.026) |

Pooled over horizons (pre-specified in the external-validation plan; biased in favour of the methods, see above): AUC(method) − AUC(KFRE), last eGFR < 60, patient bootstrap 95 % CI: Last observed value +0.015 to +0.051; Per-patient OLS slope -0.019 to +0.054; Mixed-model slope (empirical Bayes) -0.006 to +0.063; Covariate mixed model (Gregorich 2023 style) +0.009 to +0.070; MLP ensemble (current app) -0.237 to -0.100; NPE, uniform prior -0.014 to +0.058; NPE, reweighted to the learned prior -0.023 to +0.046; NPE, retrained on the learned prior -0.017 to +0.051; NPE, learned prior + between-visit deviation -0.013 to +0.050; NPE + deviation, q fixed at the prior mean (ablation) -0.034 to +0.046; NPE, q pooled at the population mean + deviation -0.008 to +0.052; NPE, q pooled + deviation with level-dependent drift -0.021 to +0.047; NPE, q fixed at the trial value + deviation -0.008 to +0.049; NPE, q fixed at the trial value + deviation with drift -0.013 to +0.048; Hybrid: NPE + learned residual correction +0.001 to +0.062; Gradient boosting (trained on MIMIC) -0.031 to +0.027.

## Identifiability of the patient parameters (test patients)

Posterior contraction = 1 − posterior variance / prior variance (median over patients; 0 = the data add nothing, 1 = fully determined). Stage 1 is relative to the uniform box, stage 2 to the learned population prior.

| Posterior | Contraction of q | Contraction of log rate | Median SD q | Median SD log rate | Median corr(q, log rate) | Patients with abs corr > 0.5 |
|---|---|---|---|---|---|---|
| Uniform prior (stage 1) | 0.08 | 0.47 | 0.75 | 1.20 | -0.21 | 11 % |
| Learned prior (stage 2) | 0.24 | 0.71 | 0.31 | 0.88 | -0.11 | 1 % |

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

NephroQ 0.20.4, commit ddb5e892ad2d (uncommitted changes); model configuration hash 98aceecd9d48; cohort content hash 0x7058ccdb179f02f8; seed 0; network weights {'stage1': '15e99f57d4e1', 'stage2': '68bb9c288e95', 'qpool': '10e5eb8e119e', 'qtrial': 'd60571162b15'}; Python 3.12.7, numpy 2.5.3, scikit-learn 1.9.1, torch 2.15.0+cpu.
