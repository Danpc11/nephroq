# External validation on a Thai outpatient CKD cohort

Cohort: 2157 patients in the loader output; eligible 1218 (excluded: {'index_not_confirmed_in_window': 182, 'too_few_early': 85, 'no_future': 341, 'egfr0_out_of_domain': 331}). Split: external: all components learned on the 8662 MIMIC-IV training patients (temporal (test = anchor_year_group 2017 - 2019, 2020 - 2022)) and frozen; scored on Thai outpatient CKD cohort (Thammasat University Hospital, 2018-2022; Anumas et al. 2025, doi 10.1080/0886022X.2025.2593732), all patients, UACR category; 8662 training and 1218 test patients. eGFR thinned to one median value per 90 days; observed window = first 2 years after the confirmed index.

## Cohort selection

Exclusions in order of application: {'index_not_confirmed_in_window': 182, 'too_few_early': 85, 'no_future': 341, 'egfr0_out_of_domain': 331}. Covariates come from the observed window only; values missing there or imputed by the loader were replaced by training-patient medians ({'a1c': 6.8, 'uacr0': 16.7, 'sbp': 131.0}; values imputed, training + test: {'a1c': 5423, 'uacr0': 7009, 'sbp': 4102}; in the external cohort: {'a1c': 1218, 'uacr0': 0, 'sbp': 0}).

| Group | Patients | Mean age at index | Female | Median first eGFR | Median follow-up (y) |
|---|---|---|---|---|---|
| Included | 1218 | 63.4 | 53 % | 68.5 | 4.4 |
| Excluded: index not confirmable in the window | 182 | 59.8 | 58 % | 47.2 | 3.4 |
| Excluded: too few visits in the window | 85 | 56.5 | 65 % | 87.4 | 2.9 |
| Excluded: first eGFR outside 20-110 | 331 | 39.8 | 76 % | 117.3 | 3.3 |
| Excluded: no held-out visit in a horizon | 341 | 62.9 | 46 % | 79.0 | 1.9 |

Measurement-noise model learned from the training patients (28203 short-interval pairs): Student-t, scale 3.10 mL/min/1.73 m², 2.5 degrees of freedom (SD 6.93). The degrees of freedom sit at the lower limit of the fit (2.5): the short-interval differences are at least as heavy-tailed as the heaviest Student-t allowed, as expected when 90-day medians pool different numbers of draws.

Between-visit deviation learned from the training patients' held-out visits (20631 visits): variance 39.3 + 20.8 × (years since the last observation) (mL/min/1.73 m²)², i.e. SD 7.8 at 1 year and 10.1 at 3 years; log-likelihood gain 0.21 per visit over measurement noise alone.

q-pooled network: trained under the learned prior with q collapsed onto its population mean (1.96); its own between-visit deviation, fitted the same way: variance 40.3 + 20.6 × years.

Level-dependent drift of the deviation (q-pooled network, training patients): mean = years since the last visit × (+0.44 -0.75 × (last eGFR − 60)/30 -0.04 × max(last eGFR − 90, 0)/10) mL/min/1.73 m² per year, i.e. 30: +1.19, 45: +0.82, 60: +0.44, 75: +0.07, 90: -0.30, 105: -0.74 per year at those last eGFR values; variance 38.0 + 22.6 × years; log-likelihood gain 0.23 per visit over measurement noise alone.

q fixed at the trial-calibrated value (1.52; added in v0.20.4 because the empirical-Bayes mean of q depends on the network seed): network trained under the learned prior with q collapsed onto that value; deviation variance 39.6 + 19.7 × years; with drift, mean = years × (+0.30 -0.55 × (last eGFR − 60)/30 -0.11 × max(last eGFR − 90, 0)/10), variance 38.9 + 20.6 × years.

Covariate mixed model (training patients, covariates centred): intercept +74.161, age -0.758, female -0.171, a1c +0.066, log2_uacr -2.696, sbp -0.004, time -2.327, age × time -0.005, female × time +0.241, a1c × time -0.362, log2_uacr × time -0.438, sbp × time -0.028; random-effect covariance [[354.93, -6.82], [-6.82, 32.5]]; residual variance 64.82.

## Horizon 1y after the last observed visit (n = 1205 patient-visits)

Errors in mL/min/1.73 m². Bias = mean of predicted − observed eGFR (negative: the forecast falls faster than the observations).

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 13.63 | 10.11 | -0.60 | — | — |
| Last observed value | 9.13 | 6.53 | +2.54 | 97 % | 4.81 |
| Per-patient OLS slope | 12.32 | 8.79 | +1.11 | 71 % | 6.56 |
| Per-patient Theil-Sen slope | 12.88 | 9.06 | +1.31 | — | — |
| Mixed-model slope (empirical Bayes) | 10.20 | 7.19 | +0.72 | 87 % | 5.34 |
| Covariate mixed model (Gregorich 2023 style) | 8.81 | 6.23 | +0.18 | 96 % | 4.81 |
| Least squares, rate only | 10.75 | 7.99 | -3.38 | — | — |
| MLP ensemble (current app) | 11.87 | 8.88 | -0.64 | 72 % | 6.69 |
| NPE, uniform prior | 9.21 | 6.47 | -1.22 | 81 % | 4.78 |
| NPE, reweighted to the learned prior | 9.09 | 6.43 | -0.57 | 81 % | 4.77 |
| NPE, retrained on the learned prior | 8.96 | 6.39 | -0.57 | 80 % | 4.76 |
| NPE, learned prior + between-visit deviation | 8.96 | 6.39 | -0.57 | 94 % | 4.79 |
| NPE + deviation, q fixed at the prior mean (ablation) | 8.81 | 6.34 | -0.44 | 94 % | 4.77 |
| NPE, q pooled at the population mean + deviation | 8.79 | 6.33 | -0.40 | 94 % | 4.76 |
| **NPE, q pooled + deviation with level-dependent drift** | 8.82 | 6.43 | -0.08 | 93 % | 4.78 |
| NPE, q fixed at the trial value + deviation | 8.73 | 6.29 | +0.12 | 94 % | 4.71 |
| NPE, q fixed at the trial value + deviation with drift | 8.79 | 6.39 | +0.31 | 94 % | 4.76 |
| **Hybrid: NPE + learned residual correction** | 8.61 | 6.37 | +0.88 | 95 % | 4.68 |
| Gradient boosting (trained on MIMIC) | 8.70 | 6.47 | +0.64 | 93 % | 4.70 |

## Horizon 3y after the last observed visit (n = 771 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 15.27 | 11.62 | -1.79 | — | — |
| Last observed value | 13.58 | 10.22 | +6.84 | 95 % | 6.59 |
| Per-patient OLS slope | 24.01 | 17.61 | +6.85 | 64 % | 13.34 |
| Per-patient Theil-Sen slope | 24.79 | 17.97 | +7.09 | — | — |
| Mixed-model slope (empirical Bayes) | 19.04 | 13.82 | +4.91 | 82 % | 10.30 |
| Covariate mixed model (Gregorich 2023 style) | 14.97 | 10.86 | +2.49 | 92 % | 8.15 |
| Least squares, rate only | 14.56 | 10.62 | -3.49 | — | — |
| MLP ensemble (current app) | 13.80 | 10.38 | -1.15 | 67 % | 7.93 |
| NPE, uniform prior | 13.36 | 8.96 | -0.37 | 77 % | 6.77 |
| NPE, reweighted to the learned prior | 13.20 | 8.97 | +0.86 | 73 % | 6.89 |
| NPE, retrained on the learned prior | 12.91 | 8.90 | +0.86 | 75 % | 6.81 |
| NPE, learned prior + between-visit deviation | 12.91 | 8.90 | +0.86 | 91 % | 6.66 |
| NPE + deviation, q fixed at the prior mean (ablation) | 12.35 | 8.72 | +0.89 | 91 % | 6.57 |
| NPE, q pooled at the population mean + deviation | 12.45 | 8.81 | +0.99 | 91 % | 6.62 |
| **NPE, q pooled + deviation with level-dependent drift** | 12.58 | 9.06 | +1.88 | 91 % | 6.74 |
| NPE, q fixed at the trial value + deviation | 11.93 | 8.52 | +1.66 | 91 % | 6.41 |
| NPE, q fixed at the trial value + deviation with drift | 12.06 | 8.75 | +2.19 | 91 % | 6.51 |
| **Hybrid: NPE + learned residual correction** | 11.77 | 8.63 | +2.30 | 91 % | 6.37 |
| Gradient boosting (trained on MIMIC) | 12.02 | 8.96 | +2.10 | 90 % | 6.52 |

## All horizons pooled (n = 1976 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 14.29 | 10.70 | -1.06 | — | — |
| Last observed value | 11.08 | 7.97 | +4.21 | 96 % | 5.50 |
| Per-patient OLS slope | 17.82 | 12.23 | +3.35 | 68 % | 9.21 |
| Per-patient Theil-Sen slope | 18.47 | 12.54 | +3.56 | — | — |
| Mixed-model slope (empirical Bayes) | 14.32 | 9.78 | +2.35 | 85 % | 7.28 |
| Covariate mixed model (Gregorich 2023 style) | 11.61 | 8.04 | +1.08 | 94 % | 6.11 |
| Least squares, rate only | 12.38 | 9.02 | -3.42 | — | — |
| MLP ensemble (current app) | 12.66 | 9.46 | -0.84 | 70 % | 7.17 |
| NPE, uniform prior | 11.02 | 7.44 | -0.89 | 79 % | 5.56 |
| NPE, reweighted to the learned prior | 10.88 | 7.42 | -0.01 | 78 % | 5.60 |
| NPE, retrained on the learned prior | 10.67 | 7.37 | -0.01 | 78 % | 5.56 |
| NPE, learned prior + between-visit deviation | 10.67 | 7.37 | -0.01 | 93 % | 5.52 |
| NPE + deviation, q fixed at the prior mean (ablation) | 10.34 | 7.27 | +0.08 | 93 % | 5.47 |
| NPE, q pooled at the population mean + deviation | 10.37 | 7.30 | +0.14 | 93 % | 5.48 |
| **NPE, q pooled + deviation with level-dependent drift** | 10.45 | 7.45 | +0.69 | 92 % | 5.55 |
| NPE, q fixed at the trial value + deviation | 10.10 | 7.16 | +0.72 | 93 % | 5.38 |
| NPE, q fixed at the trial value + deviation with drift | 10.19 | 7.31 | +1.04 | 93 % | 5.44 |
| **Hybrid: NPE + learned residual correction** | 9.96 | 7.25 | +1.44 | 93 % | 5.34 |
| Gradient boosting (trained on MIMIC) | 10.13 | 7.44 | +1.21 | 92 % | 5.41 |

## Metrics as reported by Gregorich et al. 2023

R² = 1 − SSE/SST of the point forecast over the held-out visits of the horizon; calibration slope = slope of observed on predicted (1 = ideal); C = concordance of predicted and observed eGFR, (Kendall τ + 1)/2. Their external validation (DIACORE, type 2 diabetes, one baseline eGFR): R² 0.70 → 0.58 and C 0.83 → 0.79 from year 2 to year 5, calibration slope 1.09–1.13.

| Method | R² 1y | R² 3y | Slope 1y | Slope 3y | C 1y | C 3y |
|---|---|---|---|---|---|---|
| Population parameters | 0.78 | 0.72 | 0.99 | 0.98 | 0.85 | 0.83 |
| Last observed value | 0.90 | 0.77 | 0.97 | 0.93 | 0.91 | 0.88 |
| Per-patient OLS slope | 0.82 | 0.30 | 0.84 | 0.60 | 0.88 | 0.82 |
| Per-patient Theil-Sen slope | 0.80 | 0.25 | 0.83 | 0.58 | 0.88 | 0.82 |
| Mixed-model slope (empirical Bayes) | 0.87 | 0.56 | 0.90 | 0.70 | 0.90 | 0.84 |
| Covariate mixed model (Gregorich 2023 style) | 0.91 | 0.73 | 0.94 | 0.78 | 0.91 | 0.87 |
| Least squares, rate only | 0.86 | 0.74 | 1.00 | 0.92 | 0.89 | 0.85 |
| MLP ensemble (current app) | 0.83 | 0.77 | 1.02 | 1.00 | 0.87 | 0.85 |
| NPE, uniform prior | 0.90 | 0.78 | 0.97 | 0.90 | 0.91 | 0.87 |
| NPE, reweighted to the learned prior | 0.90 | 0.79 | 0.97 | 0.90 | 0.91 | 0.87 |
| NPE, retrained on the learned prior | 0.90 | 0.80 | 0.97 | 0.91 | 0.91 | 0.87 |
| NPE, learned prior + between-visit deviation | 0.90 | 0.80 | 0.97 | 0.91 | 0.91 | 0.87 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.91 | 0.81 | 0.98 | 0.92 | 0.91 | 0.87 |
| NPE, q pooled at the population mean + deviation | 0.91 | 0.81 | 0.99 | 0.93 | 0.91 | 0.87 |
| NPE, q pooled + deviation with level-dependent drift | 0.91 | 0.81 | 1.01 | 0.99 | 0.91 | 0.87 |
| NPE, q fixed at the trial value + deviation | 0.91 | 0.83 | 1.00 | 0.95 | 0.91 | 0.88 |
| NPE, q fixed at the trial value + deviation with drift | 0.91 | 0.82 | 1.02 | 1.01 | 0.91 | 0.88 |
| Hybrid: NPE + learned residual correction | 0.91 | 0.83 | 1.05 | 1.04 | 0.91 | 0.88 |
| Gradient boosting (trained on MIMIC) | 0.91 | 0.82 | 1.07 | 1.06 | 0.91 | 0.88 |

## Differences versus NPE, q pooled + deviation with level-dependent drift, all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +3.09 to +4.57 | +2.75 to +3.72 | — | — | — |
| Last observed value | +0.19 to +1.07 | +0.21 to +0.80 | -0.21 to +0.14 | +2 to +5 | -0.003 to +0.027 |
| Per-patient OLS slope | +6.38 to +8.38 | +4.25 to +5.33 | +3.24 to +4.09 | -27 to -22 | -0.076 to -0.023 |
| Per-patient Theil-Sen slope | +6.92 to +9.14 | +4.46 to +5.69 | — | — | — |
| Mixed-model slope (empirical Bayes) | +3.11 to +4.62 | +1.93 to +2.75 | +1.41 to +2.05 | -9 to -6 | -0.016 to +0.006 |
| Covariate mixed model (Gregorich 2023 style) | +0.64 to +1.71 | +0.28 to +0.88 | +0.37 to +0.77 | +1 to +3 | -0.001 to +0.018 |
| Least squares, rate only | +1.44 to +2.44 | +1.27 to +1.89 | — | — | — |
| MLP ensemble (current app) | +1.64 to +2.78 | +1.59 to +2.41 | +1.30 to +1.95 | -25 to -20 | -0.043 to -0.001 |
| NPE, uniform prior | +0.12 to +1.06 | -0.20 to +0.18 | -0.13 to +0.17 | -15 to -12 | -0.010 to +0.007 |
| NPE, reweighted to the learned prior | +0.07 to +0.83 | -0.18 to +0.13 | -0.07 to +0.19 | -16 to -13 | -0.012 to -0.000 |
| NPE, retrained on the learned prior | -0.05 to +0.52 | -0.21 to +0.05 | -0.10 to +0.12 | -16 to -13 | -0.011 to -0.001 |
| NPE, learned prior + between-visit deviation | -0.05 to +0.52 | -0.21 to +0.05 | -0.11 to +0.06 | -0 to +1 | -0.003 to +0.009 |
| NPE + deviation, q fixed at the prior mean (ablation) | -0.24 to +0.01 | -0.29 to -0.08 | -0.13 to -0.02 | -0 to +1 | -0.000 to +0.006 |
| NPE, q pooled at the population mean + deviation | -0.15 to -0.01 | -0.22 to -0.08 | -0.10 to -0.02 | -0 to +1 | +0.000 to +0.013 |
| NPE, q fixed at the trial value + deviation | -0.51 to -0.19 | -0.39 to -0.20 | -0.23 to -0.10 | -0 to +1 | +0.002 to +0.015 |
| NPE, q fixed at the trial value + deviation with drift | -0.41 to -0.11 | -0.23 to -0.06 | -0.16 to -0.05 | -0 to +1 | +0.002 to +0.014 |
| Hybrid: NPE + learned residual correction | -0.85 to -0.12 | -0.43 to +0.02 | -0.35 to -0.06 | -0 to +2 | -0.003 to +0.018 |
| Gradient boosting (trained on MIMIC) | -0.69 to +0.05 | -0.26 to +0.23 | -0.30 to +0.05 | -2 to +1 | -0.007 to +0.025 |

## Differences versus Gradient boosting (trained on MIMIC), all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +3.52 to +4.75 | +2.83 to +3.64 | — | — | — |
| Last observed value | +0.56 to +1.32 | +0.25 to +0.80 | -0.07 to +0.25 | +3 to +5 | -0.007 to +0.013 |
| Per-patient OLS slope | +6.57 to +8.77 | +4.18 to +5.37 | +3.32 to +4.28 | -27 to -22 | -0.087 to -0.028 |
| Per-patient Theil-Sen slope | +7.10 to +9.55 | +4.43 to +5.79 | — | — | — |
| Mixed-model slope (empirical Bayes) | +3.32 to +5.03 | +1.85 to +2.82 | +1.49 to +2.24 | -9 to -5 | -0.031 to +0.003 |
| Covariate mixed model (Gregorich 2023 style) | +0.88 to +2.07 | +0.23 to +0.94 | +0.46 to +0.94 | +1 to +4 | -0.013 to +0.012 |
| Least squares, rate only | +1.67 to +2.84 | +1.21 to +1.95 | — | — | — |
| MLP ensemble (current app) | +2.01 to +3.03 | +1.66 to +2.36 | +1.46 to +2.05 | -24 to -20 | -0.046 to -0.016 |
| NPE, uniform prior | +0.25 to +1.55 | -0.33 to +0.31 | -0.10 to +0.39 | -15 to -11 | -0.024 to +0.003 |
| NPE, reweighted to the learned prior | +0.20 to +1.34 | -0.33 to +0.27 | -0.04 to +0.41 | -16 to -12 | -0.032 to +0.001 |
| NPE, retrained on the learned prior | +0.04 to +1.04 | -0.37 to +0.19 | -0.06 to +0.35 | -16 to -12 | -0.032 to +0.002 |
| NPE, learned prior + between-visit deviation | +0.04 to +1.04 | -0.37 to +0.19 | -0.08 to +0.29 | -1 to +2 | -0.019 to +0.007 |
| NPE + deviation, q fixed at the prior mean (ablation) | -0.19 to +0.58 | -0.43 to +0.08 | -0.11 to +0.23 | -1 to +2 | -0.022 to +0.010 |
| NPE, q pooled at the population mean + deviation | -0.15 to +0.62 | -0.41 to +0.11 | -0.11 to +0.24 | -1 to +2 | -0.015 to +0.009 |
| NPE, q pooled + deviation with level-dependent drift | -0.05 to +0.69 | -0.23 to +0.26 | -0.05 to +0.30 | -1 to +2 | -0.025 to +0.007 |
| NPE, q fixed at the trial value + deviation | -0.34 to +0.27 | -0.52 to -0.05 | -0.18 to +0.11 | -1 to +2 | -0.012 to +0.010 |
| NPE, q fixed at the trial value + deviation with drift | -0.24 to +0.35 | -0.36 to +0.09 | -0.12 to +0.18 | -1 to +2 | -0.013 to +0.011 |
| Hybrid: NPE + learned residual correction | -0.31 to -0.02 | -0.30 to -0.07 | -0.14 to -0.00 | +0 to +2 | -0.013 to +0.010 |

## Event: eGFR < 30 at a held-out visit (patients ≥ 30 at the end of the window)

| Method | Visits | Events | AUC | Brier |
|---|---|---|---|---|
| Last observed value | 1713 | 107 | 0.943 | 0.040 |
| Per-patient OLS slope | 1713 | 107 | 0.883 | 0.059 |
| Mixed-model slope (empirical Bayes) | 1713 | 107 | 0.926 | 0.047 |
| Covariate mixed model (Gregorich 2023 style) | 1713 | 107 | 0.940 | 0.043 |
| MLP ensemble (current app) | 1713 | 107 | 0.909 | 0.050 |
| NPE, uniform prior | 1713 | 107 | 0.929 | 0.044 |
| NPE, reweighted to the learned prior | 1713 | 107 | 0.925 | 0.043 |
| NPE, retrained on the learned prior | 1713 | 107 | 0.925 | 0.043 |
| NPE, learned prior + between-visit deviation | 1713 | 107 | 0.933 | 0.043 |
| NPE + deviation, q fixed at the prior mean (ablation) | 1713 | 107 | 0.934 | 0.042 |
| NPE, q pooled at the population mean + deviation | 1713 | 107 | 0.936 | 0.042 |
| NPE, q pooled + deviation with level-dependent drift | 1713 | 107 | 0.931 | 0.042 |
| NPE, q fixed at the trial value + deviation | 1713 | 107 | 0.939 | 0.040 |
| NPE, q fixed at the trial value + deviation with drift | 1713 | 107 | 0.939 | 0.040 |
| Hybrid: NPE + learned residual correction | 1713 | 107 | 0.938 | 0.040 |
| Gradient boosting (trained on MIMIC) | 1713 | 107 | 0.939 | 0.041 |

## Composite event: eGFR fallen ≥ 40 % from the last observed value, or < 15, at a held-out visit

The published comparator is the original 4-variable Kidney Failure Risk Equation (age, sex, eGFR, UACR; hazard ratios of Tangri et al. 2011, validated by Tangri et al. 2016), evaluated at the end of the observed window and used as a ranking only (AUC), because its outcome is kidney failure, not this composite, and its baseline survival is not applied. UACR is not measured in this cohort: each patient's albuminuria category is mapped to a representative value (A1 10, A2 95, A3 600 mg/g), so the last column (UACR not imputed) equals the middle one.

| Method | All AUC | All Brier | Last eGFR < 60 AUC | Last eGFR < 60 Brier | Last eGFR < 60, UACR measured AUC | Last eGFR < 60, UACR measured Brier |
|---|---|---|---|---|---|---|
| Visits (events) | 1976 (179) | — | 890 (159) | — | 890 (159) | — |
| KFRE, 4-variable (linear predictor) | 0.879 | — | 0.858 | — | 0.858 | — |
| Last observed value | 0.898 | 0.050 | 0.888 | 0.089 | 0.888 | 0.089 |
| Per-patient OLS slope | 0.874 | 0.065 | 0.870 | 0.103 | 0.870 | 0.103 |
| Mixed-model slope (empirical Bayes) | 0.893 | 0.055 | 0.898 | 0.090 | 0.898 | 0.090 |
| Covariate mixed model (Gregorich 2023 style) | 0.902 | 0.053 | 0.908 | 0.092 | 0.908 | 0.092 |
| MLP ensemble (current app) | 0.787 | 0.079 | 0.671 | 0.147 | 0.671 | 0.147 |
| NPE, uniform prior | 0.894 | 0.053 | 0.888 | 0.085 | 0.888 | 0.085 |
| NPE, reweighted to the learned prior | 0.894 | 0.051 | 0.889 | 0.083 | 0.889 | 0.083 |
| NPE, retrained on the learned prior | 0.892 | 0.051 | 0.884 | 0.085 | 0.884 | 0.085 |
| NPE, learned prior + between-visit deviation | 0.898 | 0.052 | 0.891 | 0.087 | 0.891 | 0.087 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.900 | 0.051 | 0.885 | 0.087 | 0.885 | 0.087 |
| NPE, q pooled at the population mean + deviation | 0.899 | 0.050 | 0.889 | 0.085 | 0.889 | 0.085 |
| NPE, q pooled + deviation with level-dependent drift | 0.894 | 0.051 | 0.882 | 0.087 | 0.882 | 0.087 |
| NPE, q fixed at the trial value + deviation | 0.902 | 0.050 | 0.894 | 0.086 | 0.894 | 0.086 |
| NPE, q fixed at the trial value + deviation with drift | 0.900 | 0.051 | 0.886 | 0.090 | 0.886 | 0.090 |
| Hybrid: NPE + learned residual correction | 0.901 | 0.057 | 0.886 | 0.104 | 0.886 | 0.104 |
| Gradient boosting (trained on MIMIC) | 0.881 | 0.062 | 0.859 | 0.116 | 0.859 | 0.116 |

**Per horizon, last eGFR < 60 (primary comparison).** The KFRE gives a patient one score at every horizon while each method gives one per horizon, so pooling horizons (the table above) favours the methods; the comparison is therefore made within each horizon. AUC, and AUC(method) − AUC(KFRE) with its patient-bootstrap 95 % CI. Horizons with fewer than 10 events are left out: none.

| Method | 1y: AUC | 1y: ΔAUC vs KFRE | 3y: AUC | 3y: ΔAUC vs KFRE |
|---|---|---|---|---|
| Visits (events) | 540 (73) | — | 350 (86) | — |
| KFRE, 4-variable (linear predictor) | 0.928 | — | 0.818 | — |
| Last observed value | 0.934 | +0.006 (-0.012 to +0.020) | 0.802 | -0.016 (-0.034 to +0.001) |
| Per-patient OLS slope | 0.896 | -0.033 (-0.067 to -0.004) | 0.822 | +0.004 (-0.060 to +0.064) |
| Mixed-model slope (empirical Bayes) | 0.925 | -0.003 (-0.021 to +0.012) | 0.845 | +0.027 (-0.022 to +0.076) |
| Covariate mixed model (Gregorich 2023 style) | 0.932 | +0.004 (-0.016 to +0.021) | 0.856 | +0.038 (-0.001 to +0.078) |
| MLP ensemble (current app) | 0.698 | -0.230 (-0.303 to -0.159) | 0.607 | -0.211 (-0.276 to -0.148) |
| NPE, uniform prior | 0.919 | -0.009 (-0.033 to +0.009) | 0.838 | +0.020 (-0.031 to +0.074) |
| NPE, reweighted to the learned prior | 0.923 | -0.006 (-0.029 to +0.012) | 0.842 | +0.024 (-0.028 to +0.080) |
| NPE, retrained on the learned prior | 0.920 | -0.009 (-0.031 to +0.009) | 0.833 | +0.015 (-0.038 to +0.072) |
| NPE, learned prior + between-visit deviation | 0.922 | -0.006 (-0.032 to +0.015) | 0.838 | +0.020 (-0.030 to +0.072) |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.919 | -0.009 (-0.040 to +0.015) | 0.830 | +0.013 (-0.038 to +0.062) |
| NPE, q pooled at the population mean + deviation | 0.929 | +0.001 (-0.024 to +0.022) | 0.824 | +0.006 (-0.044 to +0.056) |
| NPE, q pooled + deviation with level-dependent drift | 0.927 | -0.001 (-0.023 to +0.019) | 0.817 | -0.000 (-0.054 to +0.055) |
| NPE, q fixed at the trial value + deviation | 0.930 | +0.002 (-0.022 to +0.023) | 0.832 | +0.014 (-0.036 to +0.060) |
| NPE, q fixed at the trial value + deviation with drift | 0.926 | -0.002 (-0.024 to +0.017) | 0.823 | +0.005 (-0.046 to +0.053) |
| Hybrid: NPE + learned residual correction | 0.918 | -0.010 (-0.038 to +0.013) | 0.817 | -0.001 (-0.048 to +0.043) |
| Gradient boosting (trained on MIMIC) | 0.914 | -0.014 (-0.038 to +0.009) | 0.749 | -0.069 (-0.117 to -0.017) |

Pooled over horizons (pre-specified in the external-validation plan; biased in favour of the methods, see above): AUC(method) − AUC(KFRE), last eGFR < 60, patient bootstrap 95 % CI: Last observed value +0.013 to +0.048; Per-patient OLS slope -0.023 to +0.047; Mixed-model slope (empirical Bayes) +0.012 to +0.071; Covariate mixed model (Gregorich 2023 style) +0.025 to +0.079; MLP ensemble (current app) -0.240 to -0.131; NPE, uniform prior +0.003 to +0.060; NPE, reweighted to the learned prior +0.004 to +0.062; NPE, retrained on the learned prior -0.002 to +0.057; NPE, learned prior + between-visit deviation +0.006 to +0.063; NPE + deviation, q fixed at the prior mean (ablation) +0.000 to +0.057; NPE, q pooled at the population mean + deviation +0.005 to +0.061; NPE, q pooled + deviation with level-dependent drift -0.003 to +0.054; NPE, q fixed at the trial value + deviation +0.010 to +0.066; NPE, q fixed at the trial value + deviation with drift +0.003 to +0.059; Hybrid: NPE + learned residual correction +0.001 to +0.056; Gradient boosting (trained on MIMIC) -0.026 to +0.029.

## Identifiability of the patient parameters (test patients)

Posterior contraction = 1 − posterior variance / prior variance (median over patients; 0 = the data add nothing, 1 = fully determined). Stage 1 is relative to the uniform box, stage 2 to the learned population prior.

| Posterior | Contraction of q | Contraction of log rate | Median SD q | Median SD log rate | Median corr(q, log rate) | Patients with abs corr > 0.5 |
|---|---|---|---|---|---|---|
| Uniform prior (stage 1) | 0.07 | 0.47 | 0.75 | 1.20 | -0.20 | 9 % |
| Learned prior (stage 2) | 0.25 | 0.73 | 0.31 | 0.85 | -0.10 | 1 % |

## Population prior learned from the training patients (empirical Bayes)

K = 3 component(s), chosen by held-out marginal likelihood ({1: 0.028, 2: 0.063, 3: 0.069}). Prior box: q 0.8–3.5, injury rate 0.02–6× the population rate. Importance-sampling efficiency of the reweighted stage-1 draws on the test patients: 13 % (the retrained stage-2 network needs no weights).

Components are ordered by injury rate. Brackets: 95 % interval over 30 patient-bootstrap refits.

| Component | Weight | Mean q | SD q | Median injury rate | SD log rate |
|---|---|---|---|---|---|
| 1 | 0.65 [0.59–0.71] | 1.97 [1.84–2.02] | 0.33 | 0.08× [0.08–0.08] | 0.19 |
| 2 | 0.25 [0.20–0.30] | 1.92 [1.89–1.97] | 0.15 | 1.46× [0.72–2.24] | 1.13 |
| 3 | 0.10 [0.04–0.13] | 1.94 [1.80–2.41] | 0.72 | 4.84× [4.60–5.45] | 0.07 |

Warning: a component lies within two SDs of an edge of the injury-rate box; the box may be truncating that part of the population.

## Provenance

NephroQ 0.20.4, commit ddb5e892ad2d (uncommitted changes); model configuration hash 98aceecd9d48; cohort content hash 0xd4a251fd2d573de2; seed 0; network weights {'stage1': '15e99f57d4e1', 'stage2': '68bb9c288e95', 'qpool': '10e5eb8e119e', 'qtrial': 'd60571162b15'}; Python 3.12.7, numpy 2.5.3, scikit-learn 1.9.1, torch 2.15.0+cpu.
