# Patient-level validation on MIMIC-IV

Cohort: 25060 patients in the loader output; eligible 9517 (excluded: {'index_not_confirmed_in_window': 3807, 'too_few_early': 5864, 'no_future': 4157, 'egfr0_out_of_domain': 1715}). Split: temporal (test = anchor_year_group 2017 - 2019, 2020 - 2022); 8662 training and 855 test patients. eGFR thinned to one median value per 90 days; observed window = first 2 years after the confirmed index.

## Cohort selection

Exclusions in order of application: {'index_not_confirmed_in_window': 3807, 'too_few_early': 5864, 'no_future': 4157, 'egfr0_out_of_domain': 1715}. Covariates come from the observed window only; values missing there or imputed by the loader were replaced by training-patient medians ({'a1c': 6.8, 'uacr0': 16.7, 'sbp': 131.0}; values imputed, training + test: {'a1c': 4606, 'uacr0': 7731, 'sbp': 4275}).

| Group | Patients | Mean age at index | Female | Median first eGFR | Median follow-up (y) | Recorded death |
|---|---|---|---|---|---|---|
| Included | 9517 | 64.7 | 51 % | 76.4 | 7.1 | 31 % |
| Excluded: index not confirmable in the window | 3807 | 62.9 | 44 % | 83.0 | 6.0 | 25 % |
| Excluded: too few visits in the window | 5864 | 64.8 | 46 % | 79.5 | 2.1 | 28 % |
| Excluded: first eGFR outside 20-110 | 1715 | 50.5 | 47 % | 110.5 | 4.0 | 30 % |
| Excluded: no held-out visit in a horizon | 4157 | 68.1 | 44 % | 75.0 | 1.4 | 33 % |

Measurement-noise model learned from the training patients (28203 short-interval pairs): Student-t, scale 3.10 mL/min/1.73 m², 2.5 degrees of freedom (SD 6.93). The degrees of freedom sit at the lower limit of the fit (2.5): the short-interval differences are at least as heavy-tailed as the heaviest Student-t allowed, as expected when 90-day medians pool different numbers of draws.

Between-visit deviation learned from the training patients' held-out visits (20631 visits): variance 35.7 + 32.8 × (years since the last observation) (mL/min/1.73 m²)², i.e. SD 8.3 at 1 year and 11.6 at 3 years; log-likelihood gain 0.30 per visit over measurement noise alone.

q-pooled network: trained under the learned prior with q collapsed onto its population mean (2.89); its own between-visit deviation, fitted the same way: variance 37.8 + 40.1 × years.

Level-dependent drift of the deviation (q-pooled network, training patients): mean = years since the last visit × (-0.10 -0.82 × (last eGFR − 60)/30 +0.08 × max(last eGFR − 90, 0)/10) mL/min/1.73 m² per year, i.e. 30: +0.72, 45: +0.31, 60: -0.10, 75: -0.50, 90: -0.91, 105: -1.20 per year at those last eGFR values; variance 41.1 + 37.3 × years; log-likelihood gain 0.48 per visit over measurement noise alone.

q fixed at the trial-calibrated value (1.52; added in v0.20.4 because the empirical-Bayes mean of q depends on the network seed): network trained under the learned prior with q collapsed onto that value; deviation variance 39.5 + 29.1 × years; with drift, mean = years × (+0.36 -0.89 × (last eGFR − 60)/30 -0.09 × max(last eGFR − 90, 0)/10), variance 41.1 + 27.6 × years.

Covariate mixed model (training patients, covariates centred): intercept +74.161, age -0.758, female -0.171, a1c +0.066, log2_uacr -2.696, sbp -0.004, time -2.327, age × time -0.005, female × time +0.241, a1c × time -0.362, log2_uacr × time -0.438, sbp × time -0.028; random-effect covariance [[354.93, -6.82], [-6.82, 32.5]]; residual variance 64.82.

## Horizon 1y after the last observed visit (n = 808 patient-visits)

Errors in mL/min/1.73 m². Bias = mean of predicted − observed eGFR (negative: the forecast falls faster than the observations).

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 17.50 | 12.72 | +2.86 | — | — |
| Last observed value | 13.73 | 9.70 | +2.09 | 87 % | 7.26 |
| Per-patient OLS slope | 20.40 | 13.87 | -2.36 | 71 % | 10.44 |
| Per-patient Theil-Sen slope | 20.81 | 14.12 | -2.04 | — | — |
| Mixed-model slope (empirical Bayes) | 15.74 | 11.21 | -1.28 | 74 % | 8.53 |
| Covariate mixed model (Gregorich 2023 style) | 13.51 | 9.65 | -0.56 | 87 % | 7.20 |
| Least squares, rate only | 14.43 | 10.56 | -3.06 | — | — |
| MLP ensemble (current app) | 15.15 | 11.22 | +1.47 | 64 % | 8.66 |
| NPE, uniform prior | 14.36 | 10.16 | -1.72 | 72 % | 7.72 |
| NPE, reweighted to the learned prior | 14.01 | 9.98 | -0.54 | 70 % | 7.64 |
| NPE, retrained on the learned prior | 14.29 | 10.18 | -1.13 | 71 % | 7.72 |
| NPE, learned prior + between-visit deviation | 14.29 | 10.18 | -1.13 | 87 % | 7.47 |
| NPE + deviation, q fixed at the prior mean (ablation) | 19.59 | 14.20 | -7.66 | 85 % | 10.59 |
| NPE, q pooled at the population mean + deviation | 15.95 | 11.20 | -2.00 | 86 % | 8.38 |
| **NPE, q pooled + deviation with level-dependent drift** | 15.90 | 11.20 | -2.30 | 86 % | 8.35 |
| NPE, q fixed at the trial value + deviation | 13.13 | 9.44 | +1.03 | 87 % | 7.00 |
| NPE, q fixed at the trial value + deviation with drift | 13.11 | 9.45 | +1.13 | 87 % | 6.98 |
| **Hybrid: NPE + learned residual correction** | 12.70 | 9.30 | +1.15 | 89 % | 6.76 |
| Gradient boosting (trained on MIMIC) | 12.75 | 9.30 | +1.34 | 90 % | 6.77 |

## Horizon 3y after the last observed visit (n = 408 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 19.69 | 14.93 | +1.75 | — | — |
| Last observed value | 19.63 | 13.72 | +6.30 | 87 % | 9.91 |
| Per-patient OLS slope | 37.23 | 26.28 | -3.47 | 64 % | 20.44 |
| Per-patient Theil-Sen slope | 37.65 | 26.62 | -2.76 | — | — |
| Mixed-model slope (empirical Bayes) | 27.17 | 19.61 | -2.22 | 71 % | 15.04 |
| Covariate mixed model (Gregorich 2023 style) | 21.30 | 15.37 | -1.19 | 83 % | 11.46 |
| Least squares, rate only | 21.64 | 16.04 | -6.57 | — | — |
| MLP ensemble (current app) | 18.78 | 13.95 | +0.56 | 60 % | 10.99 |
| NPE, uniform prior | 21.17 | 15.09 | -3.76 | 70 % | 11.51 |
| NPE, reweighted to the learned prior | 20.39 | 14.47 | -1.41 | 66 % | 11.41 |
| NPE, retrained on the learned prior | 20.94 | 15.01 | -2.06 | 67 % | 11.68 |
| NPE, learned prior + between-visit deviation | 20.94 | 15.01 | -2.06 | 83 % | 11.09 |
| NPE + deviation, q fixed at the prior mean (ablation) | 28.18 | 20.52 | -9.62 | 82 % | 15.55 |
| NPE, q pooled at the population mean + deviation | 25.21 | 17.89 | -4.40 | 83 % | 13.55 |
| **NPE, q pooled + deviation with level-dependent drift** | 25.14 | 17.92 | -5.46 | 82 % | 13.41 |
| NPE, q fixed at the trial value + deviation | 18.79 | 13.47 | +0.66 | 84 % | 10.14 |
| NPE, q fixed at the trial value + deviation with drift | 18.37 | 13.38 | +0.65 | 85 % | 9.96 |
| **Hybrid: NPE + learned residual correction** | 17.03 | 12.35 | +2.74 | 88 % | 9.09 |
| Gradient boosting (trained on MIMIC) | 17.36 | 12.47 | +2.80 | 88 % | 9.19 |

## Horizon 5y after the last observed visit (n = 38 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 20.00 | 16.37 | -3.00 | — | — |
| Last observed value | 18.73 | 12.58 | +9.97 | 87 % | 8.60 |
| Per-patient OLS slope | 47.69 | 30.87 | +5.62 | 71 % | 25.57 |
| Per-patient Theil-Sen slope | 52.64 | 32.41 | +7.99 | — | — |
| Mixed-model slope (empirical Bayes) | 26.65 | 19.57 | +3.34 | 74 % | 14.57 |
| Covariate mixed model (Gregorich 2023 style) | 19.59 | 14.89 | +1.88 | 95 % | 11.09 |
| Least squares, rate only | 23.91 | 17.68 | -7.98 | — | — |
| MLP ensemble (current app) | 21.50 | 15.99 | -1.59 | 58 % | 12.55 |
| NPE, uniform prior | 17.43 | 12.70 | -0.94 | 76 % | 9.80 |
| NPE, reweighted to the learned prior | 18.02 | 12.98 | +1.77 | 76 % | 10.21 |
| NPE, retrained on the learned prior | 17.44 | 12.43 | +1.61 | 79 % | 9.86 |
| NPE, learned prior + between-visit deviation | 17.44 | 12.43 | +1.61 | 89 % | 9.54 |
| NPE + deviation, q fixed at the prior mean (ablation) | 19.21 | 14.22 | -2.11 | 92 % | 10.66 |
| NPE, q pooled at the population mean + deviation | 18.54 | 12.83 | +1.09 | 89 % | 10.08 |
| **NPE, q pooled + deviation with level-dependent drift** | 18.11 | 13.10 | -1.82 | 89 % | 9.75 |
| NPE, q fixed at the trial value + deviation | 16.88 | 12.15 | +3.02 | 89 % | 9.26 |
| NPE, q fixed at the trial value + deviation with drift | 15.94 | 11.74 | +1.59 | 92 % | 8.88 |
| **Hybrid: NPE + learned residual correction** | 16.01 | 12.20 | +2.12 | 82 % | 8.97 |
| Gradient boosting (trained on MIMIC) | 15.82 | 12.38 | +0.85 | 87 % | 8.83 |

## All horizons pooled (n = 1254 patient-visits)

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|---|
| Population parameters | 18.32 | 13.55 | +2.32 | — | — |
| Last observed value | 16.05 | 11.10 | +3.70 | 87 % | 8.16 |
| Per-patient OLS slope | 28.07 | 18.42 | -2.48 | 69 % | 14.15 |
| Per-patient Theil-Sen slope | 28.71 | 18.74 | -1.97 | — | — |
| Mixed-model slope (empirical Bayes) | 20.53 | 14.20 | -1.45 | 73 % | 10.83 |
| Covariate mixed model (Gregorich 2023 style) | 16.64 | 11.67 | -0.69 | 86 % | 8.71 |
| Least squares, rate only | 17.43 | 12.56 | -4.35 | — | — |
| MLP ensemble (current app) | 16.63 | 12.25 | +1.08 | 62 % | 9.54 |
| NPE, uniform prior | 16.96 | 11.84 | -2.36 | 71 % | 9.02 |
| NPE, reweighted to the learned prior | 16.48 | 11.53 | -0.76 | 69 % | 8.94 |
| NPE, retrained on the learned prior | 16.84 | 11.81 | -1.35 | 70 % | 9.07 |
| NPE, learned prior + between-visit deviation | 16.84 | 11.81 | -1.35 | 86 % | 8.71 |
| NPE + deviation, q fixed at the prior mean (ablation) | 22.73 | 16.26 | -8.13 | 84 % | 12.21 |
| NPE, q pooled at the population mean + deviation | 19.52 | 13.43 | -2.69 | 85 % | 10.11 |
| **NPE, q pooled + deviation with level-dependent drift** | 19.45 | 13.45 | -3.31 | 85 % | 10.04 |
| NPE, q fixed at the trial value + deviation | 15.32 | 10.83 | +0.97 | 86 % | 8.09 |
| NPE, q fixed at the trial value + deviation with drift | 15.11 | 10.80 | +0.99 | 87 % | 8.01 |
| **Hybrid: NPE + learned residual correction** | 14.36 | 10.38 | +1.70 | 88 % | 7.59 |
| Gradient boosting (trained on MIMIC) | 14.50 | 10.43 | +1.80 | 89 % | 7.62 |

## Metrics as reported by Gregorich et al. 2023

R² = 1 − SSE/SST of the point forecast over the held-out visits of the horizon; calibration slope = slope of observed on predicted (1 = ideal); C = concordance of predicted and observed eGFR, (Kendall τ + 1)/2. Their external validation (DIACORE, type 2 diabetes, one baseline eGFR): R² 0.70 → 0.58 and C 0.83 → 0.79 from year 2 to year 5, calibration slope 1.09–1.13.

| Method | R² 1y | R² 3y | R² 5y | Slope 1y | Slope 3y | Slope 5y | C 1y | C 3y | C 5y |
|---|---|---|---|---|---|---|---|---|---|
| Population parameters | 0.58 | 0.47 | 0.27 | 0.92 | 0.86 | 0.75 | 0.79 | 0.74 | 0.68 |
| Last observed value | 0.74 | 0.47 | 0.36 | 0.91 | 0.81 | 0.85 | 0.84 | 0.78 | 0.75 |
| Per-patient OLS slope | 0.43 | -0.91 | -3.16 | 0.65 | 0.33 | 0.21 | 0.81 | 0.70 | 0.67 |
| Per-patient Theil-Sen slope | 0.40 | -0.95 | -4.06 | 0.64 | 0.32 | 0.18 | 0.81 | 0.69 | 0.67 |
| Mixed-model slope (empirical Bayes) | 0.66 | -0.02 | -0.30 | 0.79 | 0.50 | 0.43 | 0.83 | 0.73 | 0.71 |
| Covariate mixed model (Gregorich 2023 style) | 0.75 | 0.38 | 0.30 | 0.88 | 0.65 | 0.62 | 0.85 | 0.77 | 0.72 |
| Least squares, rate only | 0.71 | 0.36 | -0.04 | 0.93 | 0.71 | 0.52 | 0.83 | 0.76 | 0.72 |
| MLP ensemble (current app) | 0.68 | 0.51 | 0.16 | 0.98 | 0.86 | 0.61 | 0.82 | 0.77 | 0.69 |
| NPE, uniform prior | 0.72 | 0.38 | 0.44 | 0.86 | 0.69 | 0.70 | 0.84 | 0.76 | 0.73 |
| NPE, reweighted to the learned prior | 0.73 | 0.43 | 0.41 | 0.87 | 0.71 | 0.69 | 0.84 | 0.77 | 0.73 |
| NPE, retrained on the learned prior | 0.72 | 0.40 | 0.44 | 0.87 | 0.69 | 0.70 | 0.84 | 0.76 | 0.73 |
| NPE, learned prior + between-visit deviation | 0.72 | 0.40 | 0.44 | 0.87 | 0.69 | 0.70 | 0.84 | 0.76 | 0.73 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.47 | -0.09 | 0.33 | 0.71 | 0.51 | 0.62 | 0.82 | 0.72 | 0.73 |
| NPE, q pooled at the population mean + deviation | 0.65 | 0.13 | 0.37 | 0.82 | 0.56 | 0.65 | 0.83 | 0.73 | 0.74 |
| NPE, q pooled + deviation with level-dependent drift | 0.65 | 0.13 | 0.40 | 0.83 | 0.58 | 0.70 | 0.83 | 0.73 | 0.75 |
| NPE, q fixed at the trial value + deviation | 0.76 | 0.51 | 0.48 | 0.94 | 0.78 | 0.75 | 0.85 | 0.77 | 0.73 |
| NPE, q fixed at the trial value + deviation with drift | 0.76 | 0.54 | 0.54 | 0.97 | 0.84 | 0.85 | 0.85 | 0.77 | 0.73 |
| Hybrid: NPE + learned residual correction | 0.78 | 0.60 | 0.53 | 0.99 | 0.93 | 0.92 | 0.85 | 0.79 | 0.74 |
| Gradient boosting (trained on MIMIC) | 0.78 | 0.59 | 0.54 | 1.00 | 0.93 | 0.96 | 0.85 | 0.79 | 0.73 |

## Differences versus NPE, learned prior + between-visit deviation, all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +0.26 to +2.66 | +0.96 to +2.53 | — | — | — |
| Last observed value | -1.66 to +0.04 | -1.30 to -0.12 | -0.94 to -0.18 | -1 to +3 | -0.023 to +0.042 |
| Per-patient OLS slope | +8.79 to +13.76 | +5.55 to +7.79 | +4.57 to +6.38 | -20 to -14 | -0.109 to -0.021 |
| Per-patient Theil-Sen slope | +9.31 to +14.53 | +5.79 to +8.13 | — | — | — |
| Mixed-model slope (empirical Bayes) | +2.53 to +4.77 | +1.76 to +3.00 | +1.58 to +2.63 | -15 to -11 | -0.036 to +0.018 |
| Covariate mixed model (Gregorich 2023 style) | -0.90 to +0.53 | -0.59 to +0.34 | -0.35 to +0.34 | -2 to +2 | -0.006 to +0.044 |
| Least squares, rate only | -0.30 to +1.58 | +0.15 to +1.34 | — | — | — |
| MLP ensemble (current app) | -1.18 to +0.72 | -0.27 to +1.13 | +0.30 to +1.38 | -27 to -21 | -0.009 to +0.070 |
| NPE, uniform prior | -0.10 to +0.37 | -0.12 to +0.18 | +0.17 to +0.44 | -17 to -12 | -0.021 to +0.009 |
| NPE, reweighted to the learned prior | -0.59 to -0.10 | -0.45 to -0.12 | +0.08 to +0.39 | -19 to -15 | -0.023 to +0.004 |
| NPE, retrained on the learned prior | +0.00 to +0.00 | +0.00 to +0.00 | +0.28 to +0.46 | -18 to -14 | -0.031 to -0.002 |
| NPE + deviation, q fixed at the prior mean (ablation) | +5.14 to +6.69 | +3.86 to +5.10 | +3.04 to +4.01 | -4 to -0 | -0.095 to -0.042 |
| NPE, q pooled at the population mean + deviation | +2.16 to +3.23 | +1.26 to +1.99 | +1.13 to +1.70 | -3 to +0 | -0.053 to -0.013 |
| NPE, q pooled + deviation with level-dependent drift | +2.06 to +3.22 | +1.25 to +2.04 | +1.04 to +1.64 | -3 to +0 | -0.058 to -0.018 |
| NPE, q fixed at the trial value + deviation | -2.09 to -0.93 | -1.36 to -0.62 | -0.90 to -0.37 | -1 to +1 | +0.002 to +0.048 |
| NPE, q fixed at the trial value + deviation with drift | -2.30 to -1.14 | -1.42 to -0.63 | -0.97 to -0.44 | -1 to +2 | -0.000 to +0.043 |
| Hybrid: NPE + learned residual correction | -3.24 to -1.76 | -1.94 to -0.94 | -1.50 to -0.77 | +1 to +4 | -0.002 to +0.050 |
| Gradient boosting (trained on MIMIC) | -3.10 to -1.61 | -1.90 to -0.87 | -1.48 to -0.72 | +2 to +5 | +0.002 to +0.051 |

## Differences versus Gradient boosting (trained on MIMIC), all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +2.83 to +4.79 | +2.43 to +3.79 | — | — | — |
| Last observed value | +1.12 to +2.03 | +0.29 to +1.03 | +0.29 to +0.81 | -4 to -1 | -0.040 to +0.004 |
| Per-patient OLS slope | +10.90 to +16.27 | +6.82 to +9.30 | +5.57 to +7.58 | -23 to -17 | -0.137 to -0.043 |
| Per-patient Theil-Sen slope | +11.45 to +16.96 | +7.05 to +9.70 | — | — | — |
| Mixed-model slope (empirical Bayes) | +4.79 to +7.27 | +3.05 to +4.50 | +2.61 to +3.80 | -19 to -13 | -0.065 to -0.008 |
| Covariate mixed model (Gregorich 2023 style) | +1.49 to +2.76 | +0.77 to +1.69 | +0.75 to +1.41 | -5 to -2 | -0.026 to +0.010 |
| Least squares, rate only | +2.02 to +3.91 | +1.53 to +2.76 | — | — | — |
| MLP ensemble (current app) | +1.44 to +2.81 | +1.28 to +2.35 | +1.50 to +2.35 | -30 to -24 | -0.025 to +0.033 |
| NPE, uniform prior | +1.61 to +3.36 | +0.83 to +1.95 | +0.93 to +1.84 | -20 to -15 | -0.063 to -0.007 |
| NPE, reweighted to the learned prior | +1.23 to +2.72 | +0.59 to +1.61 | +0.90 to +1.75 | -23 to -18 | -0.064 to -0.009 |
| NPE, retrained on the learned prior | +1.61 to +3.10 | +0.87 to +1.90 | +1.03 to +1.87 | -21 to -16 | -0.070 to -0.015 |
| NPE, learned prior + between-visit deviation | +1.61 to +3.10 | +0.87 to +1.90 | +0.72 to +1.48 | -5 to -2 | -0.051 to -0.002 |
| NPE + deviation, q fixed at the prior mean (ablation) | +7.00 to +9.50 | +4.92 to +6.78 | +3.90 to +5.32 | -7 to -3 | -0.136 to -0.059 |
| NPE, q pooled at the population mean + deviation | +3.95 to +6.10 | +2.29 to +3.75 | +1.96 to +3.07 | -6 to -2 | -0.094 to -0.028 |
| NPE, q pooled + deviation with level-dependent drift | +3.83 to +6.05 | +2.27 to +3.77 | +1.87 to +2.99 | -7 to -2 | -0.099 to -0.032 |
| NPE, q fixed at the trial value + deviation | +0.37 to +1.27 | +0.04 to +0.76 | +0.21 to +0.72 | -4 to -1 | -0.020 to +0.017 |
| NPE, q fixed at the trial value + deviation with drift | +0.16 to +1.06 | +0.03 to +0.72 | +0.13 to +0.63 | -4 to -1 | -0.024 to +0.015 |
| Hybrid: NPE + learned residual correction | -0.34 to +0.04 | -0.23 to +0.13 | -0.14 to +0.08 | -2 to +0 | -0.020 to +0.013 |

## Event: eGFR < 30 at a held-out visit (patients ≥ 30 at the end of the window)

| Method | Visits | Events | AUC | Brier |
|---|---|---|---|---|
| Last observed value | 1148 | 56 | 0.867 | 0.041 |
| Per-patient OLS slope | 1148 | 56 | 0.793 | 0.090 |
| Mixed-model slope (empirical Bayes) | 1148 | 56 | 0.847 | 0.063 |
| Covariate mixed model (Gregorich 2023 style) | 1148 | 56 | 0.876 | 0.049 |
| MLP ensemble (current app) | 1148 | 56 | 0.886 | 0.040 |
| NPE, uniform prior | 1148 | 56 | 0.848 | 0.065 |
| NPE, reweighted to the learned prior | 1148 | 56 | 0.846 | 0.057 |
| NPE, retrained on the learned prior | 1148 | 56 | 0.840 | 0.059 |
| NPE, learned prior + between-visit deviation | 1148 | 56 | 0.855 | 0.057 |
| NPE + deviation, q fixed at the prior mean (ablation) | 1148 | 56 | 0.786 | 0.134 |
| NPE, q pooled at the population mean + deviation | 1148 | 56 | 0.822 | 0.085 |
| NPE, q pooled + deviation with level-dependent drift | 1148 | 56 | 0.817 | 0.085 |
| NPE, q fixed at the trial value + deviation | 1148 | 56 | 0.881 | 0.043 |
| NPE, q fixed at the trial value + deviation with drift | 1148 | 56 | 0.877 | 0.042 |
| Hybrid: NPE + learned residual correction | 1148 | 56 | 0.880 | 0.038 |
| Gradient boosting (trained on MIMIC) | 1148 | 56 | 0.883 | 0.038 |

## Composite event: eGFR fallen ≥ 40 % from the last observed value, or < 15, at a held-out visit

The published comparator is the original 4-variable Kidney Failure Risk Equation (age, sex, eGFR, UACR; hazard ratios of Tangri et al. 2011, validated by Tangri et al. 2016), evaluated at the end of the observed window and used as a ranking only (AUC), because its outcome is kidney failure, not this composite, and its baseline survival is not applied. Most UACR values are imputed with the training median; the last column keeps only measured ones.

| Method | All AUC | All Brier | Last eGFR < 60 AUC | Last eGFR < 60 Brier | Last eGFR < 60, UACR measured AUC | Last eGFR < 60, UACR measured Brier |
|---|---|---|---|---|---|---|
| Visits (events) | 1254 (114) | — | 451 (71) | — | 91 (12) | — |
| KFRE, 4-variable (linear predictor) | 0.691 | — | 0.741 | — | 0.735 | — |
| Last observed value | 0.735 | 0.067 | 0.777 | 0.097 | 0.727 | 0.091 |
| Per-patient OLS slope | 0.686 | 0.130 | 0.766 | 0.203 | 0.794 | 0.157 |
| Mixed-model slope (empirical Bayes) | 0.719 | 0.101 | 0.770 | 0.156 | 0.743 | 0.122 |
| Covariate mixed model (Gregorich 2023 style) | 0.754 | 0.080 | 0.812 | 0.121 | 0.769 | 0.119 |
| MLP ensemble (current app) | 0.731 | 0.081 | 0.745 | 0.127 | 0.802 | 0.098 |
| NPE, uniform prior | 0.708 | 0.095 | 0.763 | 0.151 | 0.792 | 0.108 |
| NPE, reweighted to the learned prior | 0.710 | 0.087 | 0.767 | 0.136 | 0.789 | 0.108 |
| NPE, retrained on the learned prior | 0.707 | 0.089 | 0.772 | 0.136 | 0.753 | 0.109 |
| NPE, learned prior + between-visit deviation | 0.718 | 0.088 | 0.768 | 0.134 | 0.733 | 0.117 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.662 | 0.180 | 0.667 | 0.286 | 0.616 | 0.273 |
| NPE, q pooled at the population mean + deviation | 0.682 | 0.122 | 0.699 | 0.183 | 0.700 | 0.124 |
| NPE, q pooled + deviation with level-dependent drift | 0.685 | 0.122 | 0.693 | 0.182 | 0.713 | 0.121 |
| NPE, q fixed at the trial value + deviation | 0.743 | 0.072 | 0.799 | 0.103 | 0.668 | 0.112 |
| NPE, q fixed at the trial value + deviation with drift | 0.747 | 0.072 | 0.805 | 0.103 | 0.680 | 0.104 |
| Hybrid: NPE + learned residual correction | 0.763 | 0.068 | 0.831 | 0.099 | 0.770 | 0.103 |
| Gradient boosting (trained on MIMIC) | 0.771 | 0.068 | 0.815 | 0.101 | 0.790 | 0.086 |

**Per horizon, last eGFR < 60 (primary comparison).** The KFRE gives a patient one score at every horizon while each method gives one per horizon, so pooling horizons (the table above) favours the methods; the comparison is therefore made within each horizon. AUC, and AUC(method) − AUC(KFRE) with its patient-bootstrap 95 % CI. Horizons with fewer than 10 events are left out: 5y (9 visits, 2 events).

| Method | 1y: AUC | 1y: ΔAUC vs KFRE | 3y: AUC | 3y: ΔAUC vs KFRE |
|---|---|---|---|---|
| Visits (events) | 306 (42) | — | 136 (27) | — |
| KFRE, 4-variable (linear predictor) | 0.783 | — | 0.726 | — |
| Last observed value | 0.788 | +0.005 (-0.030 to +0.036) | 0.723 | -0.003 (-0.048 to +0.036) |
| Per-patient OLS slope | 0.800 | +0.017 (-0.052 to +0.082) | 0.689 | -0.037 (-0.145 to +0.084) |
| Mixed-model slope (empirical Bayes) | 0.811 | +0.028 (-0.026 to +0.090) | 0.688 | -0.038 (-0.144 to +0.088) |
| Covariate mixed model (Gregorich 2023 style) | 0.841 | +0.058 (+0.006 to +0.116) | 0.777 | +0.051 (-0.031 to +0.148) |
| MLP ensemble (current app) | 0.758 | -0.025 (-0.111 to +0.064) | 0.682 | -0.044 (-0.171 to +0.092) |
| NPE, uniform prior | 0.795 | +0.012 (-0.045 to +0.072) | 0.683 | -0.043 (-0.144 to +0.066) |
| NPE, reweighted to the learned prior | 0.788 | +0.005 (-0.049 to +0.064) | 0.705 | -0.021 (-0.122 to +0.089) |
| NPE, retrained on the learned prior | 0.804 | +0.021 (-0.034 to +0.078) | 0.702 | -0.024 (-0.116 to +0.084) |
| NPE, learned prior + between-visit deviation | 0.805 | +0.022 (-0.034 to +0.080) | 0.683 | -0.043 (-0.130 to +0.063) |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.709 | -0.074 (-0.159 to +0.013) | 0.591 | -0.135 (-0.254 to -0.007) |
| NPE, q pooled at the population mean + deviation | 0.760 | -0.023 (-0.101 to +0.058) | 0.557 | -0.169 (-0.284 to -0.042) |
| NPE, q pooled + deviation with level-dependent drift | 0.755 | -0.028 (-0.106 to +0.054) | 0.545 | -0.181 (-0.301 to -0.045) |
| NPE, q fixed at the trial value + deviation | 0.824 | +0.041 (-0.027 to +0.113) | 0.740 | +0.014 (-0.077 to +0.107) |
| NPE, q fixed at the trial value + deviation with drift | 0.831 | +0.048 (-0.022 to +0.123) | 0.738 | +0.012 (-0.082 to +0.117) |
| Hybrid: NPE + learned residual correction | 0.847 | +0.064 (+0.003 to +0.136) | 0.809 | +0.083 (+0.016 to +0.161) |
| Gradient boosting (trained on MIMIC) | 0.812 | +0.029 (-0.033 to +0.099) | 0.793 | +0.067 (-0.007 to +0.148) |

Pooled over horizons (pre-specified in the external-validation plan; biased in favour of the methods, see above): AUC(method) − AUC(KFRE), last eGFR < 60, patient bootstrap 95 % CI: Last observed value -0.013 to +0.084; Per-patient OLS slope -0.043 to +0.095; Mixed-model slope (empirical Bayes) -0.037 to +0.091; Covariate mixed model (Gregorich 2023 style) +0.012 to +0.132; MLP ensemble (current app) -0.079 to +0.088; NPE, uniform prior -0.040 to +0.088; NPE, reweighted to the learned prior -0.034 to +0.088; NPE, retrained on the learned prior -0.028 to +0.093; NPE, learned prior + between-visit deviation -0.036 to +0.089; NPE + deviation, q fixed at the prior mean (ablation) -0.154 to +0.005; NPE, q pooled at the population mean + deviation -0.119 to +0.036; NPE, q pooled + deviation with level-dependent drift -0.126 to +0.032; NPE, q fixed at the trial value + deviation -0.007 to +0.127; NPE, q fixed at the trial value + deviation with drift -0.000 to +0.133; Hybrid: NPE + learned residual correction +0.030 to +0.152; Gradient boosting (trained on MIMIC) +0.012 to +0.135.

## Identifiability of the patient parameters (test patients)

Posterior contraction = 1 − posterior variance / prior variance (median over patients; 0 = the data add nothing, 1 = fully determined). Stage 1 is relative to the uniform box, stage 2 to the learned population prior.

| Posterior | Contraction of q | Contraction of log rate | Median SD q | Median SD log rate | Median corr(q, log rate) | Patients with abs corr > 0.5 |
|---|---|---|---|---|---|---|
| Uniform prior (stage 1) | 0.06 | 0.39 | 0.76 | 1.28 | -0.15 | 6 % |
| Learned prior (stage 2) | 0.52 | 0.64 | 0.53 | 1.21 | -0.93 | 87 % |

## Population prior learned from the training patients (empirical Bayes)

K = 3 component(s), chosen by held-out marginal likelihood ({1: 0.026, 2: 0.043, 3: 0.083}). Prior box: q 0.8–3.5, injury rate 0.02–6× the population rate. Importance-sampling efficiency of the reweighted stage-1 draws on the test patients: 7 % (the retrained stage-2 network needs no weights).

| Component | Weight | Mean q | SD q | Median injury rate | SD log rate |
|---|---|---|---|---|---|
| 1 | 0.71 | 3.35 | 0.08 | 0.04× | 0.30 |
| 2 | 0.23 | 1.59 | 0.13 | 2.91× | 0.37 |
| 3 | 0.05 | 2.39 | 0.55 | 4.71× | 0.12 |

Warning: a component lies within two SDs of an edge of the injury-rate box; the box may be truncating that part of the population.

## Provenance

NephroQ 0.20.4, commit ddb5e892ad2d (uncommitted changes); model configuration hash 98aceecd9d48; cohort content hash 0xc64be1d8b70f2310; seed 1; network weights {'stage1': '309a29832909', 'stage2': '01ac82ae74aa', 'qpool': '10501752726e', 'qtrial': '990d67b7c810'}; Python 3.12.7, numpy 2.5.3, scikit-learn 1.9.1, torch 2.15.0+cpu.
