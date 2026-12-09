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

Between-visit deviation learned from the training patients' held-out visits (20631 visits): variance 39.3 + 20.8 × (years since the last observation) (mL/min/1.73 m²)², i.e. SD 7.8 at 1 year and 10.1 at 3 years; log-likelihood gain 0.21 per visit over measurement noise alone.

q-pooled network: trained under the learned prior with q collapsed onto its population mean (1.96); its own between-visit deviation, fitted the same way: variance 40.3 + 20.6 × years.

Level-dependent drift of the deviation (q-pooled network, training patients): mean = years since the last visit × (+0.44 -0.75 × (last eGFR − 60)/30 -0.04 × max(last eGFR − 90, 0)/10) mL/min/1.73 m² per year, i.e. 30: +1.19, 45: +0.82, 60: +0.44, 75: +0.07, 90: -0.30, 105: -0.74 per year at those last eGFR values; variance 38.0 + 22.6 × years; log-likelihood gain 0.23 per visit over measurement noise alone.

q fixed at the trial-calibrated value (1.52; added in v0.20.4 because the empirical-Bayes mean of q depends on the network seed): network trained under the learned prior with q collapsed onto that value; deviation variance 39.6 + 19.7 × years; with drift, mean = years × (+0.30 -0.55 × (last eGFR − 60)/30 -0.11 × max(last eGFR − 90, 0)/10), variance 38.9 + 20.6 × years.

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
| NPE, uniform prior | 14.73 | 10.35 | -1.98 | 70 % | 7.88 |
| NPE, reweighted to the learned prior | 14.36 | 10.13 | -1.04 | 71 % | 7.76 |
| NPE, retrained on the learned prior | 14.20 | 10.08 | -0.85 | 71 % | 7.72 |
| NPE, learned prior + between-visit deviation | 14.20 | 10.08 | -0.85 | 85 % | 7.47 |
| NPE + deviation, q fixed at the prior mean (ablation) | 13.45 | 9.64 | +0.15 | 86 % | 7.16 |
| NPE, q pooled at the population mean + deviation | 13.33 | 9.56 | -0.30 | 85 % | 7.09 |
| **NPE, q pooled + deviation with level-dependent drift** | 13.26 | 9.53 | -0.07 | 86 % | 7.06 |
| NPE, q fixed at the trial value + deviation | 13.10 | 9.39 | +0.73 | 85 % | 6.99 |
| NPE, q fixed at the trial value + deviation with drift | 13.09 | 9.40 | +0.86 | 85 % | 6.97 |
| **Hybrid: NPE + learned residual correction** | 12.78 | 9.36 | +1.37 | 89 % | 6.78 |
| Gradient boosting (trained on MIMIC) | 12.74 | 9.41 | +1.35 | 88 % | 6.81 |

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
| NPE, uniform prior | 21.55 | 15.41 | -3.95 | 69 % | 11.74 |
| NPE, reweighted to the learned prior | 20.95 | 14.85 | -1.99 | 66 % | 11.63 |
| NPE, retrained on the learned prior | 20.67 | 14.64 | -1.77 | 68 % | 11.49 |
| NPE, learned prior + between-visit deviation | 20.67 | 14.64 | -1.77 | 83 % | 10.98 |
| NPE + deviation, q fixed at the prior mean (ablation) | 19.66 | 13.99 | -1.10 | 82 % | 10.62 |
| NPE, q pooled at the population mean + deviation | 19.96 | 14.39 | -1.60 | 82 % | 10.82 |
| **NPE, q pooled + deviation with level-dependent drift** | 19.54 | 14.23 | -1.20 | 82 % | 10.58 |
| NPE, q fixed at the trial value + deviation | 18.63 | 13.35 | +0.24 | 83 % | 10.07 |
| NPE, q fixed at the trial value + deviation with drift | 18.35 | 13.28 | +0.41 | 84 % | 9.95 |
| **Hybrid: NPE + learned residual correction** | 17.28 | 12.42 | +2.55 | 86 % | 9.17 |
| Gradient boosting (trained on MIMIC) | 17.27 | 12.49 | +2.54 | 87 % | 9.18 |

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
| NPE, uniform prior | 17.67 | 12.44 | -1.13 | 76 % | 9.83 |
| NPE, reweighted to the learned prior | 17.61 | 11.92 | +1.20 | 76 % | 9.91 |
| NPE, retrained on the learned prior | 17.74 | 12.55 | +1.33 | 79 % | 10.05 |
| NPE, learned prior + between-visit deviation | 17.74 | 12.55 | +1.33 | 89 % | 9.69 |
| NPE + deviation, q fixed at the prior mean (ablation) | 17.47 | 12.49 | +1.34 | 87 % | 9.62 |
| NPE, q pooled at the population mean + deviation | 17.58 | 12.44 | +0.88 | 89 % | 9.63 |
| **NPE, q pooled + deviation with level-dependent drift** | 16.89 | 12.26 | +0.36 | 89 % | 9.31 |
| NPE, q fixed at the trial value + deviation | 16.79 | 12.12 | +2.08 | 89 % | 9.22 |
| NPE, q fixed at the trial value + deviation with drift | 16.20 | 12.00 | +1.44 | 89 % | 9.01 |
| **Hybrid: NPE + learned residual correction** | 15.98 | 12.57 | +2.11 | 87 % | 8.92 |
| Gradient boosting (trained on MIMIC) | 16.16 | 12.66 | +1.44 | 87 % | 8.99 |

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
| NPE, uniform prior | 17.33 | 12.06 | -2.60 | 70 % | 9.20 |
| NPE, reweighted to the learned prior | 16.89 | 11.72 | -1.28 | 70 % | 9.08 |
| NPE, retrained on the learned prior | 16.69 | 11.64 | -1.09 | 70 % | 9.01 |
| NPE, learned prior + between-visit deviation | 16.69 | 11.64 | -1.09 | 84 % | 8.68 |
| NPE + deviation, q fixed at the prior mean (ablation) | 15.86 | 11.14 | -0.22 | 85 % | 8.36 |
| NPE, q pooled at the population mean + deviation | 15.92 | 11.22 | -0.69 | 84 % | 8.38 |
| **NPE, q pooled + deviation with level-dependent drift** | 15.69 | 11.14 | -0.42 | 85 % | 8.27 |
| NPE, q fixed at the trial value + deviation | 15.23 | 10.76 | +0.61 | 85 % | 8.06 |
| NPE, q fixed at the trial value + deviation with drift | 15.10 | 10.74 | +0.73 | 85 % | 8.00 |
| **Hybrid: NPE + learned residual correction** | 14.50 | 10.46 | +1.78 | 88 % | 7.63 |
| Gradient boosting (trained on MIMIC) | 14.48 | 10.51 | +1.74 | 87 % | 7.65 |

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
| NPE, uniform prior | 0.70 | 0.36 | 0.43 | 0.85 | 0.68 | 0.69 | 0.84 | 0.76 | 0.74 |
| NPE, reweighted to the learned prior | 0.72 | 0.40 | 0.43 | 0.86 | 0.69 | 0.69 | 0.84 | 0.76 | 0.75 |
| NPE, retrained on the learned prior | 0.72 | 0.41 | 0.43 | 0.87 | 0.70 | 0.69 | 0.84 | 0.76 | 0.73 |
| NPE, learned prior + between-visit deviation | 0.72 | 0.41 | 0.43 | 0.87 | 0.70 | 0.69 | 0.84 | 0.76 | 0.73 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.75 | 0.47 | 0.44 | 0.91 | 0.74 | 0.70 | 0.85 | 0.77 | 0.73 |
| NPE, q pooled at the population mean + deviation | 0.76 | 0.45 | 0.43 | 0.91 | 0.73 | 0.70 | 0.85 | 0.77 | 0.74 |
| NPE, q pooled + deviation with level-dependent drift | 0.76 | 0.47 | 0.48 | 0.93 | 0.77 | 0.76 | 0.85 | 0.76 | 0.74 |
| NPE, q fixed at the trial value + deviation | 0.76 | 0.52 | 0.49 | 0.94 | 0.79 | 0.75 | 0.85 | 0.78 | 0.73 |
| NPE, q fixed at the trial value + deviation with drift | 0.76 | 0.54 | 0.52 | 0.96 | 0.83 | 0.82 | 0.85 | 0.78 | 0.73 |
| Hybrid: NPE + learned residual correction | 0.77 | 0.59 | 0.53 | 1.00 | 0.93 | 0.96 | 0.85 | 0.79 | 0.73 |
| Gradient boosting (trained on MIMIC) | 0.78 | 0.59 | 0.52 | 1.01 | 0.94 | 0.95 | 0.85 | 0.79 | 0.74 |

## Differences versus NPE, learned prior + between-visit deviation, all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +0.36 to +2.88 | +1.11 to +2.74 | — | — | — |
| Last observed value | -1.47 to +0.20 | -1.12 to +0.03 | -0.90 to -0.16 | +0 to +4 | -0.024 to +0.046 |
| Per-patient OLS slope | +8.95 to +13.89 | +5.76 to +7.91 | +4.61 to +6.42 | -18 to -12 | -0.107 to -0.018 |
| Per-patient Theil-Sen slope | +9.53 to +14.73 | +5.96 to +8.33 | — | — | — |
| Mixed-model slope (empirical Bayes) | +2.75 to +5.02 | +1.97 to +3.17 | +1.66 to +2.66 | -13 to -9 | -0.039 to +0.024 |
| Covariate mixed model (Gregorich 2023 style) | -0.76 to +0.65 | -0.43 to +0.49 | -0.33 to +0.36 | -0 to +3 | -0.006 to +0.047 |
| Least squares, rate only | -0.22 to +1.71 | +0.30 to +1.52 | — | — | — |
| MLP ensemble (current app) | -1.08 to +0.95 | -0.10 to +1.33 | +0.27 to +1.42 | -25 to -19 | -0.009 to +0.072 |
| NPE, uniform prior | +0.38 to +0.92 | +0.26 to +0.59 | +0.36 to +0.68 | -17 to -12 | -0.022 to +0.004 |
| NPE, reweighted to the learned prior | +0.01 to +0.39 | -0.05 to +0.22 | +0.28 to +0.54 | -17 to -12 | -0.028 to -0.005 |
| NPE, retrained on the learned prior | +0.00 to +0.00 | +0.00 to +0.00 | +0.26 to +0.42 | -16 to -12 | -0.020 to -0.001 |
| NPE + deviation, q fixed at the prior mean (ablation) | -1.32 to -0.36 | -0.80 to -0.22 | -0.55 to -0.11 | -0 to +2 | +0.001 to +0.030 |
| NPE, q pooled at the population mean + deviation | -1.21 to -0.40 | -0.69 to -0.18 | -0.49 to -0.13 | -1 to +1 | +0.003 to +0.023 |
| NPE, q pooled + deviation with level-dependent drift | -1.47 to -0.61 | -0.76 to -0.24 | -0.60 to -0.22 | -0 to +2 | -0.004 to +0.023 |
| NPE, q fixed at the trial value + deviation | -2.07 to -0.91 | -1.24 to -0.54 | -0.90 to -0.38 | -1 to +2 | +0.008 to +0.048 |
| NPE, q fixed at the trial value + deviation with drift | -2.22 to -1.04 | -1.27 to -0.53 | -0.96 to -0.43 | -0 to +2 | +0.005 to +0.043 |
| Hybrid: NPE + learned residual correction | -3.03 to -1.44 | -1.71 to -0.69 | -1.44 to -0.69 | +2 to +6 | -0.003 to +0.057 |
| Gradient boosting (trained on MIMIC) | -3.04 to -1.43 | -1.67 to -0.60 | -1.44 to -0.64 | +1 to +5 | -0.000 to +0.055 |

## Differences versus Gradient boosting (trained on MIMIC), all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +2.94 to +4.84 | +2.46 to +3.62 | — | — | — |
| Last observed value | +1.09 to +2.02 | +0.20 to +0.99 | +0.26 to +0.77 | -2 to +1 | -0.040 to +0.008 |
| Per-patient OLS slope | +10.81 to +16.28 | +6.66 to +9.18 | +5.45 to +7.62 | -22 to -15 | -0.140 to -0.040 |
| Per-patient Theil-Sen slope | +11.49 to +16.97 | +6.89 to +9.56 | — | — | — |
| Mixed-model slope (empirical Bayes) | +4.77 to +7.33 | +2.95 to +4.43 | +2.57 to +3.82 | -17 to -12 | -0.068 to -0.003 |
| Covariate mixed model (Gregorich 2023 style) | +1.53 to +2.79 | +0.70 to +1.62 | +0.73 to +1.38 | -4 to +0 | -0.029 to +0.016 |
| Least squares, rate only | +1.97 to +3.92 | +1.40 to +2.66 | — | — | — |
| MLP ensemble (current app) | +1.48 to +2.91 | +1.25 to +2.22 | +1.51 to +2.31 | -28 to -23 | -0.023 to +0.034 |
| NPE, uniform prior | +1.90 to +3.83 | +0.95 to +2.17 | +1.07 to +2.04 | -20 to -15 | -0.070 to -0.003 |
| NPE, reweighted to the learned prior | +1.53 to +3.34 | +0.65 to +1.79 | +0.99 to +1.89 | -20 to -15 | -0.078 to -0.010 |
| NPE, retrained on the learned prior | +1.43 to +3.04 | +0.60 to +1.67 | +0.95 to +1.81 | -20 to -15 | -0.069 to -0.005 |
| NPE, learned prior + between-visit deviation | +1.43 to +3.04 | +0.60 to +1.67 | +0.64 to +1.44 | -5 to -1 | -0.055 to +0.000 |
| NPE + deviation, q fixed at the prior mean (ablation) | +0.80 to +1.99 | +0.19 to +1.07 | +0.39 to +1.03 | -4 to -1 | -0.039 to +0.013 |
| NPE, q pooled at the population mean + deviation | +0.85 to +2.04 | +0.24 to +1.16 | +0.40 to +1.07 | -5 to -1 | -0.039 to +0.010 |
| NPE, q pooled + deviation with level-dependent drift | +0.62 to +1.82 | +0.19 to +1.08 | +0.31 to +0.96 | -4 to -0 | -0.048 to +0.009 |
| NPE, q fixed at the trial value + deviation | +0.29 to +1.22 | -0.10 to +0.62 | +0.15 to +0.68 | -4 to -1 | -0.022 to +0.021 |
| NPE, q fixed at the trial value + deviation with drift | +0.16 to +1.10 | -0.13 to +0.60 | +0.10 to +0.63 | -4 to -1 | -0.024 to +0.017 |
| Hybrid: NPE + learned residual correction | -0.19 to +0.23 | -0.24 to +0.12 | -0.14 to +0.11 | -0 to +2 | -0.018 to +0.016 |

## Event: eGFR < 30 at a held-out visit (patients ≥ 30 at the end of the window)

| Method | Visits | Events | AUC | Brier |
|---|---|---|---|---|
| Last observed value | 1148 | 56 | 0.867 | 0.041 |
| Per-patient OLS slope | 1148 | 56 | 0.793 | 0.090 |
| Mixed-model slope (empirical Bayes) | 1148 | 56 | 0.847 | 0.063 |
| Covariate mixed model (Gregorich 2023 style) | 1148 | 56 | 0.876 | 0.049 |
| MLP ensemble (current app) | 1148 | 56 | 0.886 | 0.040 |
| NPE, uniform prior | 1148 | 56 | 0.844 | 0.067 |
| NPE, reweighted to the learned prior | 1148 | 56 | 0.837 | 0.062 |
| NPE, retrained on the learned prior | 1148 | 56 | 0.843 | 0.061 |
| NPE, learned prior + between-visit deviation | 1148 | 56 | 0.853 | 0.059 |
| NPE + deviation, q fixed at the prior mean (ablation) | 1148 | 56 | 0.869 | 0.051 |
| NPE, q pooled at the population mean + deviation | 1148 | 56 | 0.866 | 0.052 |
| NPE, q pooled + deviation with level-dependent drift | 1148 | 56 | 0.863 | 0.050 |
| NPE, q fixed at the trial value + deviation | 1148 | 56 | 0.881 | 0.044 |
| NPE, q fixed at the trial value + deviation with drift | 1148 | 56 | 0.878 | 0.043 |
| Hybrid: NPE + learned residual correction | 1148 | 56 | 0.881 | 0.038 |
| Gradient boosting (trained on MIMIC) | 1148 | 56 | 0.881 | 0.037 |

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
| NPE, uniform prior | 0.709 | 0.098 | 0.761 | 0.158 | 0.798 | 0.106 |
| NPE, reweighted to the learned prior | 0.710 | 0.092 | 0.764 | 0.147 | 0.777 | 0.104 |
| NPE, retrained on the learned prior | 0.712 | 0.092 | 0.762 | 0.144 | 0.771 | 0.108 |
| NPE, learned prior + between-visit deviation | 0.717 | 0.089 | 0.759 | 0.139 | 0.736 | 0.112 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.727 | 0.080 | 0.779 | 0.118 | 0.677 | 0.119 |
| NPE, q pooled at the population mean + deviation | 0.725 | 0.081 | 0.786 | 0.119 | 0.700 | 0.110 |
| NPE, q pooled + deviation with level-dependent drift | 0.733 | 0.079 | 0.785 | 0.115 | 0.706 | 0.104 |
| NPE, q fixed at the trial value + deviation | 0.740 | 0.072 | 0.808 | 0.102 | 0.693 | 0.103 |
| NPE, q fixed at the trial value + deviation with drift | 0.744 | 0.072 | 0.813 | 0.102 | 0.704 | 0.098 |
| Hybrid: NPE + learned residual correction | 0.760 | 0.068 | 0.828 | 0.100 | 0.795 | 0.094 |
| Gradient boosting (trained on MIMIC) | 0.754 | 0.069 | 0.813 | 0.103 | 0.848 | 0.081 |

**Per horizon, last eGFR < 60 (primary comparison).** The KFRE gives a patient one score at every horizon while each method gives one per horizon, so pooling horizons (the table above) favours the methods; the comparison is therefore made within each horizon. AUC, and AUC(method) − AUC(KFRE) with its patient-bootstrap 95 % CI. Horizons with fewer than 10 events are left out: 5y (9 visits, 2 events).

| Method | 1y: AUC | 1y: ΔAUC vs KFRE | 3y: AUC | 3y: ΔAUC vs KFRE |
|---|---|---|---|---|
| Visits (events) | 306 (42) | — | 136 (27) | — |
| KFRE, 4-variable (linear predictor) | 0.783 | — | 0.726 | — |
| Last observed value | 0.788 | +0.005 (-0.038 to +0.036) | 0.723 | -0.003 (-0.049 to +0.042) |
| Per-patient OLS slope | 0.800 | +0.017 (-0.048 to +0.082) | 0.689 | -0.037 (-0.139 to +0.079) |
| Mixed-model slope (empirical Bayes) | 0.811 | +0.028 (-0.026 to +0.084) | 0.688 | -0.038 (-0.148 to +0.082) |
| Covariate mixed model (Gregorich 2023 style) | 0.841 | +0.058 (+0.010 to +0.113) | 0.777 | +0.051 (-0.025 to +0.144) |
| MLP ensemble (current app) | 0.758 | -0.025 (-0.113 to +0.065) | 0.682 | -0.044 (-0.168 to +0.099) |
| NPE, uniform prior | 0.797 | +0.014 (-0.044 to +0.075) | 0.673 | -0.054 (-0.151 to +0.053) |
| NPE, reweighted to the learned prior | 0.796 | +0.013 (-0.047 to +0.074) | 0.678 | -0.048 (-0.142 to +0.058) |
| NPE, retrained on the learned prior | 0.798 | +0.015 (-0.039 to +0.070) | 0.672 | -0.054 (-0.154 to +0.054) |
| NPE, learned prior + between-visit deviation | 0.797 | +0.014 (-0.043 to +0.071) | 0.666 | -0.060 (-0.159 to +0.049) |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.816 | +0.033 (-0.044 to +0.106) | 0.685 | -0.041 (-0.139 to +0.067) |
| NPE, q pooled at the population mean + deviation | 0.839 | +0.056 (-0.005 to +0.117) | 0.660 | -0.067 (-0.166 to +0.042) |
| NPE, q pooled + deviation with level-dependent drift | 0.841 | +0.058 (-0.006 to +0.121) | 0.647 | -0.079 (-0.188 to +0.039) |
| NPE, q fixed at the trial value + deviation | 0.841 | +0.058 (-0.000 to +0.121) | 0.725 | -0.001 (-0.090 to +0.102) |
| NPE, q fixed at the trial value + deviation with drift | 0.846 | +0.063 (+0.002 to +0.128) | 0.727 | +0.001 (-0.096 to +0.110) |
| Hybrid: NPE + learned residual correction | 0.837 | +0.054 (-0.005 to +0.119) | 0.800 | +0.074 (+0.007 to +0.153) |
| Gradient boosting (trained on MIMIC) | 0.810 | +0.027 (-0.041 to +0.109) | 0.790 | +0.063 (-0.008 to +0.143) |

Pooled over horizons (pre-specified in the external-validation plan; biased in favour of the methods, see above): AUC(method) − AUC(KFRE), last eGFR < 60, patient bootstrap 95 % CI: Last observed value -0.014 to +0.087; Per-patient OLS slope -0.046 to +0.097; Mixed-model slope (empirical Bayes) -0.033 to +0.097; Covariate mixed model (Gregorich 2023 style) +0.014 to +0.131; MLP ensemble (current app) -0.082 to +0.094; NPE, uniform prior -0.040 to +0.086; NPE, reweighted to the learned prior -0.037 to +0.088; NPE, retrained on the learned prior -0.040 to +0.086; NPE, learned prior + between-visit deviation -0.046 to +0.085; NPE + deviation, q fixed at the prior mean (ablation) -0.032 to +0.111; NPE, q pooled at the population mean + deviation -0.019 to +0.116; NPE, q pooled + deviation with level-dependent drift -0.022 to +0.115; NPE, q fixed at the trial value + deviation +0.006 to +0.134; NPE, q fixed at the trial value + deviation with drift +0.011 to +0.142; Hybrid: NPE + learned residual correction +0.028 to +0.148; Gradient boosting (trained on MIMIC) +0.010 to +0.139.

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

NephroQ 0.20.4, commit ddb5e892ad2d (uncommitted changes); model configuration hash 98aceecd9d48; cohort content hash 0xc64be1d8b70f2310; seed 0; network weights {'stage1': '15e99f57d4e1', 'stage2': '68bb9c288e95', 'qpool': '10e5eb8e119e', 'qtrial': 'd60571162b15'}; Python 3.12.7, numpy 2.5.3, scikit-learn 1.9.1, torch 2.15.0+cpu.
