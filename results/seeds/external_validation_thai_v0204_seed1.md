# External validation on a Thai outpatient CKD cohort

Cohort: 923 patients in the loader output; eligible 537 (excluded: {'index_not_confirmed_in_window': 77, 'too_few_early': 28, 'no_future': 188, 'egfr0_out_of_domain': 93}). Split: external: all components learned on the 8662 MIMIC-IV training patients (temporal (test = anchor_year_group 2017 - 2019, 2020 - 2022)) and frozen; scored on Thai outpatient CKD cohort (Thammasat University Hospital, 2018-2022; Anumas et al. 2025, doi 10.1080/0886022X.2025.2593732), patients with diabetes, UACR category; 8662 training and 537 test patients. eGFR thinned to one median value per 90 days; observed window = first 2 years after the confirmed index.

## Cohort selection

Exclusions in order of application: {'index_not_confirmed_in_window': 77, 'too_few_early': 28, 'no_future': 188, 'egfr0_out_of_domain': 93}. Covariates come from the observed window only; values missing there or imputed by the loader were replaced by training-patient medians ({'a1c': 6.8, 'uacr0': 16.7, 'sbp': 131.0}; values imputed, training + test: {'a1c': 4742, 'uacr0': 7009, 'sbp': 4102}; in the external cohort: {'a1c': 537, 'uacr0': 0, 'sbp': 0}).

| Group | Patients | Mean age at index | Female | Median first eGFR | Median follow-up (y) |
|---|---|---|---|---|---|
| Included | 537 | 65.6 | 49 % | 65.5 | 4.4 |
| Excluded: index not confirmable in the window | 77 | 64.0 | 60 % | 40.7 | 3.5 |
| Excluded: too few visits in the window | 28 | 62.5 | 61 % | 71.1 | 2.4 |
| Excluded: first eGFR outside 20-110 | 93 | 47.1 | 65 % | 114.3 | 2.5 |
| Excluded: no held-out visit in a horizon | 188 | 64.1 | 48 % | 80.0 | 1.9 |

Measurement-noise model learned from the training patients (28203 short-interval pairs): Student-t, scale 3.10 mL/min/1.73 m², 2.5 degrees of freedom (SD 6.93). The degrees of freedom sit at the lower limit of the fit (2.5): the short-interval differences are at least as heavy-tailed as the heaviest Student-t allowed, as expected when 90-day medians pool different numbers of draws.

Between-visit deviation learned from the training patients' held-out visits (20631 visits): variance 35.7 + 32.8 × (years since the last observation) (mL/min/1.73 m²)², i.e. SD 8.3 at 1 year and 11.6 at 3 years; log-likelihood gain 0.30 per visit over measurement noise alone.

q-pooled network: trained under the learned prior with q collapsed onto its population mean (2.89); its own between-visit deviation, fitted the same way: variance 37.8 + 40.1 × years.

Level-dependent drift of the deviation (q-pooled network, training patients): mean = years since the last visit × (-0.10 -0.82 × (last eGFR − 60)/30 +0.08 × max(last eGFR − 90, 0)/10) mL/min/1.73 m² per year, i.e. 30: +0.72, 45: +0.31, 60: -0.10, 75: -0.50, 90: -0.91, 105: -1.20 per year at those last eGFR values; variance 41.1 + 37.3 × years; log-likelihood gain 0.48 per visit over measurement noise alone.

q fixed at the trial-calibrated value (1.52; added in v0.20.4 because the empirical-Bayes mean of q depends on the network seed): network trained under the learned prior with q collapsed onto that value; deviation variance 39.5 + 29.1 × years; with drift, mean = years × (+0.36 -0.89 × (last eGFR − 60)/30 -0.09 × max(last eGFR − 90, 0)/10), variance 41.1 + 27.6 × years.

Covariate mixed model (training patients, covariates centred): intercept +74.161, age -0.758, female -0.171, a1c +0.066, log2_uacr -2.696, sbp -0.004, time -2.327, age × time -0.005, female × time +0.241, a1c × time -0.362, log2_uacr × time -0.438, sbp × time -0.028; random-effect covariance [[354.93, -6.82], [-6.82, 32.5]]; residual variance 64.82.

## Horizon 1y after the last observed visit (n = 530 patient-visits)

Errors in mL/min/1.73 m². Bias = mean of predicted − observed eGFR (negative: the forecast falls faster than the observations).

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 13.90 | 10.34 | +1.34 | — | — |
| Last observed value | 9.12 | 6.49 | +3.04 | 97 % | 4.76 |
| Per-patient OLS slope | 12.07 | 8.78 | +0.36 | 71 % | 6.48 |
| Per-patient Theil-Sen slope | 12.71 | 8.98 | +0.36 | — | — |
| Mixed-model slope (empirical Bayes) | 10.07 | 7.21 | +0.44 | 86 % | 5.33 |
| Covariate mixed model (Gregorich 2023 style) | 8.88 | 6.31 | +0.21 | 96 % | 4.88 |
| Least squares, rate only | 10.56 | 8.01 | -2.97 | — | — |
| MLP ensemble (current app) | 11.78 | 8.98 | +0.97 | 70 % | 6.73 |
| NPE, uniform prior | 9.14 | 6.42 | -0.77 | 81 % | 4.77 |
| NPE, reweighted to the learned prior | 9.10 | 6.41 | +0.00 | 81 % | 4.81 |
| NPE, retrained on the learned prior | 9.13 | 6.42 | -0.57 | 82 % | 4.78 |
| NPE, learned prior + between-visit deviation | 9.13 | 6.42 | -0.57 | 95 % | 4.89 |
| NPE + deviation, q fixed at the prior mean (ablation) | 14.50 | 10.15 | -6.12 | 93 % | 7.48 |
| NPE, q pooled at the population mean + deviation | 10.26 | 7.20 | -0.54 | 95 % | 5.40 |
| **NPE, q pooled + deviation with level-dependent drift** | 10.31 | 7.29 | -0.65 | 95 % | 5.43 |
| NPE, q fixed at the trial value + deviation | 8.93 | 6.38 | +0.62 | 94 % | 4.86 |
| NPE, q fixed at the trial value + deviation with drift | 9.01 | 6.53 | +0.93 | 94 % | 4.90 |
| **Hybrid: NPE + learned residual correction** | 9.10 | 6.72 | +2.25 | 94 % | 4.95 |
| Gradient boosting (trained on MIMIC) | 9.22 | 6.81 | +2.15 | 94 % | 5.00 |

## Horizon 3y after the last observed visit (n = 321 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 15.70 | 12.13 | -0.61 | — | — |
| Last observed value | 14.13 | 10.54 | +6.99 | 94 % | 6.84 |
| Per-patient OLS slope | 23.19 | 17.55 | +4.14 | 63 % | 13.17 |
| Per-patient Theil-Sen slope | 23.46 | 17.70 | +4.15 | — | — |
| Mixed-model slope (empirical Bayes) | 18.55 | 13.85 | +2.90 | 81 % | 10.20 |
| Covariate mixed model (Gregorich 2023 style) | 14.98 | 11.09 | +0.94 | 92 % | 8.23 |
| Least squares, rate only | 15.45 | 11.23 | -4.06 | — | — |
| MLP ensemble (current app) | 14.35 | 10.98 | -0.39 | 65 % | 8.35 |
| NPE, uniform prior | 13.46 | 9.48 | -0.77 | 77 % | 7.07 |
| NPE, reweighted to the learned prior | 13.36 | 9.44 | +0.57 | 74 % | 7.26 |
| NPE, retrained on the learned prior | 13.58 | 9.60 | -0.10 | 77 % | 7.26 |
| NPE, learned prior + between-visit deviation | 13.58 | 9.60 | -0.10 | 92 % | 7.12 |
| NPE + deviation, q fixed at the prior mean (ablation) | 18.09 | 12.25 | -4.59 | 92 % | 9.23 |
| NPE, q pooled at the population mean + deviation | 16.47 | 11.27 | +0.00 | 89 % | 8.43 |
| **NPE, q pooled + deviation with level-dependent drift** | 16.62 | 11.41 | -0.24 | 89 % | 8.53 |
| NPE, q fixed at the trial value + deviation | 12.81 | 9.12 | +1.51 | 91 % | 6.91 |
| NPE, q fixed at the trial value + deviation with drift | 13.04 | 9.47 | +2.44 | 90 % | 7.05 |
| **Hybrid: NPE + learned residual correction** | 12.99 | 9.44 | +3.26 | 88 % | 7.03 |
| Gradient boosting (trained on MIMIC) | 13.20 | 9.67 | +3.24 | 88 % | 7.14 |

## All horizons pooled (n = 851 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 14.60 | 11.02 | +0.60 | — | — |
| Last observed value | 11.27 | 8.02 | +4.53 | 96 % | 5.54 |
| Per-patient OLS slope | 17.14 | 12.09 | +1.79 | 68 % | 9.00 |
| Per-patient Theil-Sen slope | 17.56 | 12.27 | +1.79 | — | — |
| Mixed-model slope (empirical Bayes) | 13.89 | 9.72 | +1.37 | 84 % | 7.17 |
| Covariate mixed model (Gregorich 2023 style) | 11.57 | 8.11 | +0.49 | 94 % | 6.14 |
| Least squares, rate only | 12.63 | 9.22 | -3.38 | — | — |
| MLP ensemble (current app) | 12.81 | 9.74 | +0.45 | 68 % | 7.34 |
| NPE, uniform prior | 10.97 | 7.57 | -0.77 | 80 % | 5.64 |
| NPE, reweighted to the learned prior | 10.91 | 7.55 | +0.22 | 78 % | 5.73 |
| NPE, retrained on the learned prior | 11.02 | 7.62 | -0.40 | 80 % | 5.71 |
| NPE, learned prior + between-visit deviation | 11.02 | 7.62 | -0.40 | 94 % | 5.73 |
| NPE + deviation, q fixed at the prior mean (ablation) | 15.95 | 10.94 | -5.54 | 93 % | 8.14 |
| NPE, q pooled at the population mean + deviation | 12.96 | 8.73 | -0.34 | 93 % | 6.55 |
| **NPE, q pooled + deviation with level-dependent drift** | 13.05 | 8.84 | -0.49 | 93 % | 6.60 |
| NPE, q fixed at the trial value + deviation | 10.56 | 7.41 | +0.96 | 93 % | 5.63 |
| NPE, q fixed at the trial value + deviation with drift | 10.71 | 7.64 | +1.50 | 93 % | 5.71 |
| **Hybrid: NPE + learned residual correction** | 10.73 | 7.75 | +2.63 | 91 % | 5.73 |
| Gradient boosting (trained on MIMIC) | 10.89 | 7.89 | +2.56 | 92 % | 5.81 |

## Metrics as reported by Gregorich et al. 2023

R² = 1 − SSE/SST of the point forecast over the held-out visits of the horizon; calibration slope = slope of observed on predicted (1 = ideal); C = concordance of predicted and observed eGFR, (Kendall τ + 1)/2. Their external validation (DIACORE, type 2 diabetes, one baseline eGFR): R² 0.70 → 0.58 and C 0.83 → 0.79 from year 2 to year 5, calibration slope 1.09–1.13.

| Method | R² 1y | R² 3y | Slope 1y | Slope 3y | C 1y | C 3y |
|---|---|---|---|---|---|---|
| Population parameters | 0.75 | 0.69 | 0.96 | 0.96 | 0.85 | 0.83 |
| Last observed value | 0.89 | 0.75 | 0.96 | 0.92 | 0.91 | 0.87 |
| Per-patient OLS slope | 0.82 | 0.33 | 0.84 | 0.60 | 0.88 | 0.81 |
| Per-patient Theil-Sen slope | 0.80 | 0.32 | 0.82 | 0.59 | 0.88 | 0.81 |
| Mixed-model slope (empirical Bayes) | 0.87 | 0.57 | 0.90 | 0.70 | 0.90 | 0.83 |
| Covariate mixed model (Gregorich 2023 style) | 0.90 | 0.72 | 0.93 | 0.78 | 0.91 | 0.86 |
| Least squares, rate only | 0.86 | 0.70 | 1.00 | 0.92 | 0.89 | 0.83 |
| MLP ensemble (current app) | 0.82 | 0.74 | 1.00 | 1.00 | 0.87 | 0.84 |
| NPE, uniform prior | 0.89 | 0.77 | 0.96 | 0.91 | 0.90 | 0.86 |
| NPE, reweighted to the learned prior | 0.89 | 0.78 | 0.96 | 0.90 | 0.90 | 0.86 |
| NPE, retrained on the learned prior | 0.89 | 0.77 | 0.96 | 0.90 | 0.90 | 0.86 |
| NPE, learned prior + between-visit deviation | 0.89 | 0.77 | 0.96 | 0.90 | 0.90 | 0.86 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.73 | 0.59 | 0.82 | 0.77 | 0.87 | 0.82 |
| NPE, q pooled at the population mean + deviation | 0.87 | 0.66 | 0.95 | 0.84 | 0.89 | 0.83 |
| NPE, q pooled + deviation with level-dependent drift | 0.87 | 0.66 | 0.97 | 0.89 | 0.89 | 0.82 |
| NPE, q fixed at the trial value + deviation | 0.90 | 0.80 | 0.98 | 0.93 | 0.91 | 0.86 |
| NPE, q fixed at the trial value + deviation with drift | 0.90 | 0.79 | 1.01 | 1.02 | 0.90 | 0.86 |
| Hybrid: NPE + learned residual correction | 0.89 | 0.79 | 1.04 | 1.04 | 0.91 | 0.87 |
| Gradient boosting (trained on MIMIC) | 0.89 | 0.78 | 1.04 | 1.06 | 0.91 | 0.86 |

## Differences versus NPE, q pooled + deviation with level-dependent drift, all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +0.14 to +2.92 | +1.28 to +3.00 | — | — | — |
| Last observed value | -2.82 to -0.73 | -1.47 to -0.23 | -1.46 to -0.67 | +1 to +5 | +0.036 to +0.085 |
| Per-patient OLS slope | +2.92 to +5.25 | +2.42 to +4.00 | +1.75 to +2.97 | -29 to -21 | -0.056 to +0.013 |
| Per-patient Theil-Sen slope | +3.24 to +5.76 | +2.58 to +4.26 | — | — | — |
| Mixed-model slope (empirical Bayes) | -0.15 to +1.82 | +0.15 to +1.49 | +0.06 to +1.00 | -11 to -6 | +0.004 to +0.055 |
| Covariate mixed model (Gregorich 2023 style) | -2.39 to -0.52 | -1.32 to -0.17 | -0.84 to -0.08 | -0 to +3 | +0.021 to +0.069 |
| Least squares, rate only | -1.47 to +0.63 | -0.20 to +0.92 | — | — | — |
| MLP ensemble (current app) | -1.51 to +0.99 | +0.13 to +1.60 | +0.18 to +1.29 | -28 to -21 | -0.016 to +0.056 |
| NPE, uniform prior | -2.73 to -1.51 | -1.61 to -0.96 | -1.22 to -0.71 | -16 to -11 | +0.014 to +0.054 |
| NPE, reweighted to the learned prior | -2.82 to -1.50 | -1.66 to -0.95 | -1.13 to -0.60 | -18 to -12 | +0.015 to +0.055 |
| NPE, retrained on the learned prior | -2.69 to -1.41 | -1.57 to -0.91 | -1.15 to -0.63 | -15 to -10 | +0.014 to +0.054 |
| NPE, learned prior + between-visit deviation | -2.69 to -1.41 | -1.57 to -0.91 | -1.10 to -0.63 | -0 to +2 | +0.020 to +0.059 |
| NPE + deviation, q fixed at the prior mean (ablation) | +2.01 to +3.81 | +1.51 to +2.75 | +1.12 to +2.00 | -2 to +1 | -0.063 to -0.007 |
| NPE, q pooled at the population mean + deviation | -0.20 to -0.00 | -0.21 to -0.02 | -0.10 to -0.00 | -0 to +1 | -0.000 to +0.008 |
| NPE, q fixed at the trial value + deviation | -3.33 to -1.60 | -1.87 to -0.98 | -1.27 to -0.66 | -1 to +2 | +0.024 to +0.069 |
| NPE, q fixed at the trial value + deviation with drift | -3.20 to -1.47 | -1.64 to -0.77 | -1.21 to -0.59 | -1 to +1 | +0.019 to +0.066 |
| Hybrid: NPE + learned residual correction | -3.39 to -1.21 | -1.70 to -0.54 | -1.28 to -0.48 | -3 to +0 | +0.019 to +0.070 |
| Gradient boosting (trained on MIMIC) | -3.27 to -1.05 | -1.57 to -0.38 | -1.23 to -0.40 | -3 to +1 | +0.018 to +0.069 |

## Differences versus Gradient boosting (trained on MIMIC), all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +2.82 to +4.67 | +2.49 to +3.74 | — | — | — |
| Last observed value | -0.11 to +0.88 | -0.29 to +0.50 | -0.50 to -0.02 | +2 to +5 | +0.007 to +0.027 |
| Per-patient OLS slope | +4.89 to +7.65 | +3.31 to +5.07 | +2.51 to +3.88 | -29 to -21 | -0.102 to -0.027 |
| Per-patient Theil-Sen slope | +5.21 to +8.18 | +3.48 to +5.28 | — | — | — |
| Mixed-model slope (empirical Bayes) | +1.91 to +4.10 | +1.10 to +2.50 | +0.81 to +1.89 | -11 to -5 | -0.041 to +0.010 |
| Covariate mixed model (Gregorich 2023 style) | -0.13 to +1.45 | -0.32 to +0.71 | -0.02 to +0.67 | +0 to +4 | -0.017 to +0.019 |
| Least squares, rate only | +0.82 to +2.71 | +0.74 to +1.95 | — | — | — |
| MLP ensemble (current app) | +1.20 to +2.68 | +1.32 to +2.35 | +1.12 to +1.97 | -27 to -20 | -0.047 to +0.002 |
| NPE, uniform prior | -0.67 to +0.90 | -0.78 to +0.16 | -0.50 to +0.19 | -15 to -10 | -0.031 to +0.013 |
| NPE, reweighted to the learned prior | -0.66 to +0.74 | -0.78 to +0.13 | -0.38 to +0.27 | -17 to -12 | -0.029 to +0.015 |
| NPE, retrained on the learned prior | -0.61 to +0.95 | -0.71 to +0.23 | -0.43 to +0.27 | -15 to -10 | -0.030 to +0.014 |
| NPE, learned prior + between-visit deviation | -0.61 to +0.95 | -0.71 to +0.23 | -0.37 to +0.26 | +0 to +4 | -0.020 to +0.016 |
| NPE + deviation, q fixed at the prior mean (ablation) | +3.68 to +6.65 | +2.17 to +4.03 | +1.71 to +3.09 | -2 to +3 | -0.111 to -0.041 |
| NPE, q pooled at the population mean + deviation | +0.99 to +3.17 | +0.29 to +1.45 | +0.36 to +1.18 | -1 to +3 | -0.063 to -0.015 |
| NPE, q pooled + deviation with level-dependent drift | +1.05 to +3.27 | +0.38 to +1.57 | +0.40 to +1.23 | -1 to +3 | -0.069 to -0.018 |
| NPE, q fixed at the trial value + deviation | -0.82 to +0.16 | -0.85 to -0.08 | -0.42 to +0.08 | -1 to +3 | -0.011 to +0.020 |
| NPE, q fixed at the trial value + deviation with drift | -0.62 to +0.29 | -0.60 to +0.13 | -0.33 to +0.14 | -1 to +2 | -0.016 to +0.017 |
| Hybrid: NPE + learned residual correction | -0.37 to +0.05 | -0.33 to +0.04 | -0.19 to +0.05 | -2 to +0 | -0.008 to +0.014 |

## Event: eGFR < 30 at a held-out visit (patients ≥ 30 at the end of the window)

| Method | Visits | Events | AUC | Brier |
|---|---|---|---|---|
| Last observed value | 717 | 54 | 0.950 | 0.046 |
| Per-patient OLS slope | 717 | 54 | 0.871 | 0.076 |
| Mixed-model slope (empirical Bayes) | 717 | 54 | 0.919 | 0.060 |
| Covariate mixed model (Gregorich 2023 style) | 717 | 54 | 0.934 | 0.054 |
| MLP ensemble (current app) | 717 | 54 | 0.912 | 0.057 |
| NPE, uniform prior | 717 | 54 | 0.923 | 0.052 |
| NPE, reweighted to the learned prior | 717 | 54 | 0.925 | 0.049 |
| NPE, retrained on the learned prior | 717 | 54 | 0.923 | 0.050 |
| NPE, learned prior + between-visit deviation | 717 | 54 | 0.929 | 0.053 |
| NPE + deviation, q fixed at the prior mean (ablation) | 717 | 54 | 0.855 | 0.110 |
| NPE, q pooled at the population mean + deviation | 717 | 54 | 0.893 | 0.067 |
| NPE, q pooled + deviation with level-dependent drift | 717 | 54 | 0.890 | 0.067 |
| NPE, q fixed at the trial value + deviation | 717 | 54 | 0.936 | 0.049 |
| NPE, q fixed at the trial value + deviation with drift | 717 | 54 | 0.932 | 0.049 |
| Hybrid: NPE + learned residual correction | 717 | 54 | 0.936 | 0.049 |
| Gradient boosting (trained on MIMIC) | 717 | 54 | 0.933 | 0.049 |

## Composite event: eGFR fallen ≥ 40 % from the last observed value, or < 15, at a held-out visit

The published comparator is the original 4-variable Kidney Failure Risk Equation (age, sex, eGFR, UACR; hazard ratios of Tangri et al. 2011, validated by Tangri et al. 2016), evaluated at the end of the observed window and used as a ranking only (AUC), because its outcome is kidney failure, not this composite, and its baseline survival is not applied. UACR is not measured in this cohort: each patient's albuminuria category is mapped to a representative value (A1 10, A2 95, A3 600 mg/g), so the last column (UACR not imputed) equals the middle one.

| Method | All AUC | All Brier | Last eGFR < 60 AUC | Last eGFR < 60 Brier | Last eGFR < 60, UACR measured AUC | Last eGFR < 60, UACR measured Brier |
|---|---|---|---|---|---|---|
| Visits (events) | 851 (95) | — | 418 (85) | — | 418 (85) | — |
| KFRE, 4-variable (linear predictor) | 0.883 | — | 0.871 | — | 0.871 | — |
| Last observed value | 0.907 | 0.055 | 0.910 | 0.089 | 0.910 | 0.089 |
| Per-patient OLS slope | 0.886 | 0.078 | 0.895 | 0.114 | 0.895 | 0.114 |
| Mixed-model slope (empirical Bayes) | 0.894 | 0.064 | 0.905 | 0.097 | 0.905 | 0.097 |
| Covariate mixed model (Gregorich 2023 style) | 0.906 | 0.061 | 0.916 | 0.098 | 0.916 | 0.098 |
| MLP ensemble (current app) | 0.810 | 0.088 | 0.713 | 0.153 | 0.713 | 0.153 |
| NPE, uniform prior | 0.893 | 0.057 | 0.901 | 0.083 | 0.901 | 0.083 |
| NPE, reweighted to the learned prior | 0.886 | 0.056 | 0.892 | 0.083 | 0.892 | 0.083 |
| NPE, retrained on the learned prior | 0.884 | 0.057 | 0.898 | 0.084 | 0.898 | 0.084 |
| NPE, learned prior + between-visit deviation | 0.893 | 0.062 | 0.899 | 0.092 | 0.899 | 0.092 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.848 | 0.125 | 0.837 | 0.175 | 0.837 | 0.175 |
| NPE, q pooled at the population mean + deviation | 0.857 | 0.077 | 0.855 | 0.107 | 0.855 | 0.107 |
| NPE, q pooled + deviation with level-dependent drift | 0.851 | 0.079 | 0.844 | 0.110 | 0.844 | 0.110 |
| NPE, q fixed at the trial value + deviation | 0.899 | 0.058 | 0.896 | 0.093 | 0.896 | 0.093 |
| NPE, q fixed at the trial value + deviation with drift | 0.892 | 0.061 | 0.891 | 0.098 | 0.891 | 0.098 |
| Hybrid: NPE + learned residual correction | 0.889 | 0.068 | 0.892 | 0.114 | 0.892 | 0.114 |
| Gradient boosting (trained on MIMIC) | 0.884 | 0.072 | 0.878 | 0.123 | 0.878 | 0.123 |

**Per horizon, last eGFR < 60 (primary comparison).** The KFRE gives a patient one score at every horizon while each method gives one per horizon, so pooling horizons (the table above) favours the methods; the comparison is therefore made within each horizon. AUC, and AUC(method) − AUC(KFRE) with its patient-bootstrap 95 % CI. Horizons with fewer than 10 events are left out: none.

| Method | 1y: AUC | 1y: ΔAUC vs KFRE | 3y: AUC | 3y: ΔAUC vs KFRE |
|---|---|---|---|---|
| Visits (events) | 256 (42) | — | 162 (43) | — |
| KFRE, 4-variable (linear predictor) | 0.946 | — | 0.816 | — |
| Last observed value | 0.959 | +0.012 (-0.014 to +0.035) | 0.797 | -0.018 (-0.049 to +0.008) |
| Per-patient OLS slope | 0.949 | +0.003 (-0.018 to +0.024) | 0.804 | -0.012 (-0.086 to +0.064) |
| Mixed-model slope (empirical Bayes) | 0.953 | +0.006 (-0.012 to +0.026) | 0.812 | -0.004 (-0.066 to +0.060) |
| Covariate mixed model (Gregorich 2023 style) | 0.955 | +0.009 (-0.009 to +0.027) | 0.829 | +0.013 (-0.032 to +0.057) |
| MLP ensemble (current app) | 0.775 | -0.172 (-0.246 to -0.101) | 0.606 | -0.210 (-0.308 to -0.127) |
| NPE, uniform prior | 0.952 | +0.006 (-0.016 to +0.029) | 0.816 | +0.000 (-0.073 to +0.076) |
| NPE, reweighted to the learned prior | 0.950 | +0.004 (-0.021 to +0.027) | 0.802 | -0.014 (-0.085 to +0.061) |
| NPE, retrained on the learned prior | 0.946 | -0.001 (-0.022 to +0.020) | 0.813 | -0.003 (-0.068 to +0.064) |
| NPE, learned prior + between-visit deviation | 0.948 | +0.002 (-0.022 to +0.024) | 0.803 | -0.013 (-0.071 to +0.047) |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.906 | -0.040 (-0.074 to -0.005) | 0.778 | -0.038 (-0.123 to +0.044) |
| NPE, q pooled at the population mean + deviation | 0.924 | -0.022 (-0.056 to +0.009) | 0.739 | -0.077 (-0.135 to -0.009) |
| NPE, q pooled + deviation with level-dependent drift | 0.928 | -0.019 (-0.049 to +0.012) | 0.712 | -0.104 (-0.169 to -0.033) |
| NPE, q fixed at the trial value + deviation | 0.949 | +0.003 (-0.026 to +0.029) | 0.799 | -0.017 (-0.076 to +0.042) |
| NPE, q fixed at the trial value + deviation with drift | 0.951 | +0.005 (-0.020 to +0.029) | 0.788 | -0.028 (-0.096 to +0.041) |
| Hybrid: NPE + learned residual correction | 0.948 | +0.002 (-0.015 to +0.019) | 0.759 | -0.057 (-0.110 to -0.006) |
| Gradient boosting (trained on MIMIC) | 0.955 | +0.009 (-0.011 to +0.032) | 0.733 | -0.083 (-0.137 to -0.036) |

Pooled over horizons (pre-specified in the external-validation plan; biased in favour of the methods, see above): AUC(method) − AUC(KFRE), last eGFR < 60, patient bootstrap 95 % CI: Last observed value +0.016 to +0.062; Per-patient OLS slope -0.011 to +0.064; Mixed-model slope (empirical Bayes) +0.002 to +0.072; Covariate mixed model (Gregorich 2023 style) +0.016 to +0.081; MLP ensemble (current app) -0.229 to -0.092; NPE, uniform prior -0.005 to +0.069; NPE, reweighted to the learned prior -0.013 to +0.060; NPE, retrained on the learned prior -0.005 to +0.063; NPE, learned prior + between-visit deviation -0.003 to +0.061; NPE + deviation, q fixed at the prior mean (ablation) -0.078 to +0.010; NPE, q pooled at the population mean + deviation -0.050 to +0.022; NPE, q pooled + deviation with level-dependent drift -0.063 to +0.012; NPE, q fixed at the trial value + deviation -0.004 to +0.060; NPE, q fixed at the trial value + deviation with drift -0.010 to +0.056; Hybrid: NPE + learned residual correction -0.008 to +0.051; Gradient boosting (trained on MIMIC) -0.015 to +0.032.

## Identifiability of the patient parameters (test patients)

Posterior contraction = 1 − posterior variance / prior variance (median over patients; 0 = the data add nothing, 1 = fully determined). Stage 1 is relative to the uniform box, stage 2 to the learned population prior.

| Posterior | Contraction of q | Contraction of log rate | Median SD q | Median SD log rate | Median corr(q, log rate) | Patients with abs corr > 0.5 |
|---|---|---|---|---|---|---|
| Uniform prior (stage 1) | 0.07 | 0.45 | 0.75 | 1.21 | -0.22 | 11 % |
| Learned prior (stage 2) | 0.67 | 0.76 | 0.44 | 0.98 | -0.92 | 91 % |

## Population prior learned from the training patients (empirical Bayes)

K = 3 component(s), chosen by held-out marginal likelihood ({1: 0.026, 2: 0.043, 3: 0.083}). Prior box: q 0.8–3.5, injury rate 0.02–6× the population rate. Importance-sampling efficiency of the reweighted stage-1 draws on the test patients: 6 % (the retrained stage-2 network needs no weights).

| Component | Weight | Mean q | SD q | Median injury rate | SD log rate |
|---|---|---|---|---|---|
| 1 | 0.71 | 3.35 | 0.08 | 0.04× | 0.30 |
| 2 | 0.23 | 1.59 | 0.13 | 2.91× | 0.37 |
| 3 | 0.05 | 2.39 | 0.55 | 4.71× | 0.12 |

Warning: a component lies within two SDs of an edge of the injury-rate box; the box may be truncating that part of the population.

## Provenance

NephroQ 0.20.4, commit ddb5e892ad2d (uncommitted changes); model configuration hash 98aceecd9d48; cohort content hash 0xaf2399dac6d2d70c; seed 1; network weights {'stage1': '309a29832909', 'stage2': '01ac82ae74aa', 'qpool': '10501752726e', 'qtrial': '990d67b7c810'}; Python 3.12.7, numpy 2.5.3, scikit-learn 1.9.1, torch 2.15.0+cpu.
