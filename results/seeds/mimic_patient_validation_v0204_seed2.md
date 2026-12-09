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

Between-visit deviation learned from the training patients' held-out visits (20631 visits): variance 30.6 + 23.5 × (years since the last observation) (mL/min/1.73 m²)², i.e. SD 7.4 at 1 year and 10.1 at 3 years; log-likelihood gain 0.20 per visit over measurement noise alone.

q-pooled network: trained under the learned prior with q collapsed onto its population mean (1.94); its own between-visit deviation, fitted the same way: variance 31.9 + 23.4 × years.

Level-dependent drift of the deviation (q-pooled network, training patients): mean = years since the last visit × (+0.58 -0.89 × (last eGFR − 60)/30 +0.03 × max(last eGFR − 90, 0)/10) mL/min/1.73 m² per year, i.e. 30: +1.47, 45: +1.02, 60: +0.58, 75: +0.13, 90: -0.31, 105: -0.71 per year at those last eGFR values; variance 29.7 + 25.2 × years; log-likelihood gain 0.21 per visit over measurement noise alone.

q fixed at the trial-calibrated value (1.52; added in v0.20.4 because the empirical-Bayes mean of q depends on the network seed): network trained under the learned prior with q collapsed onto that value; deviation variance 35.7 + 20.7 × years; with drift, mean = years × (+0.42 -0.63 × (last eGFR − 60)/30 -0.12 × max(last eGFR − 90, 0)/10), variance 35.6 + 21.1 × years.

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
| NPE, uniform prior | 14.85 | 10.50 | -2.40 | 70 % | 7.92 |
| NPE, reweighted to the learned prior | 15.03 | 10.51 | -1.84 | 70 % | 7.99 |
| NPE, retrained on the learned prior | 14.21 | 10.08 | -1.11 | 72 % | 7.63 |
| NPE, learned prior + between-visit deviation | 14.21 | 10.08 | -1.11 | 86 % | 7.40 |
| NPE + deviation, q fixed at the prior mean (ablation) | 13.33 | 9.50 | +0.57 | 85 % | 7.07 |
| NPE, q pooled at the population mean + deviation | 13.41 | 9.61 | +0.02 | 85 % | 7.11 |
| **NPE, q pooled + deviation with level-dependent drift** | 13.37 | 9.58 | +0.37 | 85 % | 7.10 |
| NPE, q fixed at the trial value + deviation | 13.40 | 9.45 | +1.18 | 86 % | 7.06 |
| NPE, q fixed at the trial value + deviation with drift | 13.42 | 9.48 | +1.40 | 86 % | 7.06 |
| **Hybrid: NPE + learned residual correction** | 12.67 | 9.37 | +1.03 | 89 % | 6.76 |
| Gradient boosting (trained on MIMIC) | 12.83 | 9.41 | +1.13 | 88 % | 6.83 |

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
| NPE, uniform prior | 22.11 | 15.59 | -4.52 | 67 % | 11.96 |
| NPE, reweighted to the learned prior | 21.92 | 15.36 | -3.09 | 68 % | 12.05 |
| NPE, retrained on the learned prior | 20.72 | 14.68 | -1.96 | 68 % | 11.44 |
| NPE, learned prior + between-visit deviation | 20.72 | 14.68 | -1.96 | 83 % | 10.93 |
| NPE + deviation, q fixed at the prior mean (ablation) | 19.16 | 13.62 | -0.50 | 82 % | 10.32 |
| NPE, q pooled at the population mean + deviation | 19.44 | 14.00 | -1.14 | 84 % | 10.53 |
| **NPE, q pooled + deviation with level-dependent drift** | 19.01 | 13.84 | -0.46 | 84 % | 10.28 |
| NPE, q fixed at the trial value + deviation | 18.40 | 13.09 | +0.81 | 82 % | 9.89 |
| NPE, q fixed at the trial value + deviation with drift | 18.09 | 13.02 | +1.21 | 83 % | 9.76 |
| **Hybrid: NPE + learned residual correction** | 17.18 | 12.52 | +2.32 | 86 % | 9.19 |
| Gradient boosting (trained on MIMIC) | 17.10 | 12.40 | +2.58 | 88 % | 9.12 |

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
| NPE, uniform prior | 19.03 | 13.22 | -2.59 | 76 % | 10.42 |
| NPE, reweighted to the learned prior | 19.19 | 12.91 | -0.73 | 76 % | 10.63 |
| NPE, retrained on the learned prior | 17.92 | 12.59 | +1.11 | 76 % | 10.12 |
| NPE, learned prior + between-visit deviation | 17.92 | 12.59 | +1.11 | 89 % | 9.78 |
| NPE + deviation, q fixed at the prior mean (ablation) | 17.35 | 12.36 | +1.56 | 89 % | 9.58 |
| NPE, q pooled at the population mean + deviation | 17.68 | 12.49 | +0.72 | 89 % | 9.64 |
| **NPE, q pooled + deviation with level-dependent drift** | 17.07 | 12.29 | +0.45 | 87 % | 9.35 |
| NPE, q fixed at the trial value + deviation | 16.64 | 11.94 | +2.94 | 89 % | 9.08 |
| NPE, q fixed at the trial value + deviation with drift | 16.02 | 11.66 | +2.54 | 87 % | 8.84 |
| **Hybrid: NPE + learned residual correction** | 15.62 | 12.12 | +2.41 | 87 % | 8.68 |
| Gradient boosting (trained on MIMIC) | 15.68 | 12.16 | +1.26 | 87 % | 8.69 |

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
| NPE, uniform prior | 17.67 | 12.24 | -3.10 | 70 % | 9.31 |
| NPE, reweighted to the learned prior | 17.69 | 12.16 | -2.22 | 69 % | 9.39 |
| NPE, retrained on the learned prior | 16.72 | 11.65 | -1.32 | 71 % | 8.94 |
| NPE, learned prior + between-visit deviation | 16.72 | 11.65 | -1.32 | 85 % | 8.62 |
| NPE + deviation, q fixed at the prior mean (ablation) | 15.59 | 10.93 | +0.25 | 84 % | 8.20 |
| NPE, q pooled at the population mean + deviation | 15.76 | 11.13 | -0.33 | 85 % | 8.30 |
| **NPE, q pooled + deviation with level-dependent drift** | 15.54 | 11.05 | +0.10 | 85 % | 8.20 |
| NPE, q fixed at the trial value + deviation | 15.30 | 10.71 | +1.11 | 85 % | 8.04 |
| NPE, q fixed at the trial value + deviation with drift | 15.18 | 10.70 | +1.37 | 85 % | 7.99 |
| **Hybrid: NPE + learned residual correction** | 14.38 | 10.48 | +1.49 | 88 % | 7.61 |
| Gradient boosting (trained on MIMIC) | 14.45 | 10.47 | +1.61 | 88 % | 7.63 |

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
| NPE, uniform prior | 0.70 | 0.33 | 0.34 | 0.85 | 0.66 | 0.65 | 0.84 | 0.76 | 0.73 |
| NPE, reweighted to the learned prior | 0.69 | 0.34 | 0.33 | 0.84 | 0.66 | 0.63 | 0.84 | 0.75 | 0.73 |
| NPE, retrained on the learned prior | 0.72 | 0.41 | 0.41 | 0.87 | 0.70 | 0.68 | 0.84 | 0.76 | 0.73 |
| NPE, learned prior + between-visit deviation | 0.72 | 0.41 | 0.41 | 0.87 | 0.70 | 0.68 | 0.84 | 0.76 | 0.73 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.76 | 0.49 | 0.45 | 0.93 | 0.76 | 0.72 | 0.85 | 0.77 | 0.74 |
| NPE, q pooled at the population mean + deviation | 0.75 | 0.48 | 0.43 | 0.92 | 0.75 | 0.70 | 0.85 | 0.77 | 0.73 |
| NPE, q pooled + deviation with level-dependent drift | 0.75 | 0.50 | 0.47 | 0.94 | 0.80 | 0.78 | 0.84 | 0.77 | 0.73 |
| NPE, q fixed at the trial value + deviation | 0.75 | 0.53 | 0.49 | 0.94 | 0.80 | 0.77 | 0.85 | 0.78 | 0.74 |
| NPE, q fixed at the trial value + deviation with drift | 0.75 | 0.55 | 0.53 | 0.96 | 0.85 | 0.85 | 0.85 | 0.78 | 0.74 |
| Hybrid: NPE + learned residual correction | 0.78 | 0.59 | 0.55 | 1.01 | 0.93 | 0.95 | 0.85 | 0.79 | 0.75 |
| Gradient boosting (trained on MIMIC) | 0.77 | 0.60 | 0.55 | 1.01 | 0.95 | 0.97 | 0.85 | 0.79 | 0.75 |

## Differences versus NPE, learned prior + between-visit deviation, all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +0.40 to +2.75 | +1.10 to +2.68 | — | — | — |
| Last observed value | -1.58 to +0.18 | -1.16 to -0.04 | -0.82 to -0.12 | -0 to +4 | -0.021 to +0.044 |
| Per-patient OLS slope | +9.05 to +14.03 | +5.71 to +7.90 | +4.68 to +6.50 | -19 to -13 | -0.104 to -0.017 |
| Per-patient Theil-Sen slope | +9.52 to +14.74 | +6.02 to +8.26 | — | — | — |
| Mixed-model slope (empirical Bayes) | +2.73 to +5.02 | +1.96 to +3.16 | +1.73 to +2.74 | -14 to -10 | -0.035 to +0.020 |
| Covariate mixed model (Gregorich 2023 style) | -0.79 to +0.61 | -0.45 to +0.41 | -0.22 to +0.38 | -1 to +2 | -0.003 to +0.046 |
| Least squares, rate only | -0.14 to +1.62 | +0.34 to +1.44 | — | — | — |
| MLP ensemble (current app) | -1.08 to +0.79 | -0.08 to +1.26 | +0.39 to +1.44 | -26 to -20 | -0.006 to +0.074 |
| NPE, uniform prior | +0.62 to +1.29 | +0.37 to +0.80 | +0.50 to +0.89 | -18 to -13 | -0.030 to -0.007 |
| NPE, reweighted to the learned prior | +0.62 to +1.37 | +0.30 to +0.73 | +0.59 to +1.00 | -18 to -14 | -0.034 to -0.008 |
| NPE, retrained on the learned prior | +0.00 to +0.00 | +0.00 to +0.00 | +0.25 to +0.40 | -16 to -12 | -0.029 to -0.005 |
| NPE + deviation, q fixed at the prior mean (ablation) | -1.63 to -0.64 | -1.04 to -0.43 | -0.63 to -0.21 | -2 to -0 | +0.009 to +0.040 |
| NPE, q pooled at the population mean + deviation | -1.48 to -0.44 | -0.84 to -0.22 | -0.53 to -0.12 | -1 to +1 | -0.000 to +0.031 |
| NPE, q pooled + deviation with level-dependent drift | -1.72 to -0.66 | -0.94 to -0.28 | -0.64 to -0.21 | -1 to +1 | -0.007 to +0.025 |
| NPE, q fixed at the trial value + deviation | -2.11 to -0.70 | -1.36 to -0.54 | -0.86 to -0.30 | -2 to +1 | +0.003 to +0.050 |
| NPE, q fixed at the trial value + deviation with drift | -2.23 to -0.81 | -1.39 to -0.53 | -0.92 to -0.34 | -1 to +1 | +0.002 to +0.045 |
| Hybrid: NPE + learned residual correction | -3.15 to -1.63 | -1.73 to -0.72 | -1.37 to -0.70 | +1 to +5 | -0.002 to +0.053 |
| Gradient boosting (trained on MIMIC) | -3.05 to -1.57 | -1.76 to -0.70 | -1.38 to -0.67 | +1 to +4 | +0.005 to +0.057 |

## Differences versus Gradient boosting (trained on MIMIC), all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +2.98 to +4.80 | +2.48 to +3.68 | — | — | — |
| Last observed value | +1.15 to +2.07 | +0.26 to +1.01 | +0.29 to +0.79 | -3 to +1 | -0.037 to +0.003 |
| Per-patient OLS slope | +11.07 to +16.41 | +6.73 to +9.30 | +5.57 to +7.59 | -22 to -16 | -0.139 to -0.045 |
| Per-patient Theil-Sen slope | +11.63 to +17.10 | +7.02 to +9.69 | — | — | — |
| Mixed-model slope (empirical Bayes) | +4.88 to +7.43 | +2.99 to +4.52 | +2.58 to +3.86 | -17 to -12 | -0.069 to -0.006 |
| Covariate mixed model (Gregorich 2023 style) | +1.58 to +2.86 | +0.73 to +1.68 | +0.76 to +1.43 | -4 to -0 | -0.029 to +0.013 |
| Least squares, rate only | +2.10 to +4.02 | +1.50 to +2.78 | — | — | — |
| MLP ensemble (current app) | +1.51 to +2.86 | +1.30 to +2.28 | +1.50 to +2.33 | -28 to -23 | -0.026 to +0.038 |
| NPE, uniform prior | +2.28 to +4.25 | +1.18 to +2.45 | +1.23 to +2.19 | -21 to -16 | -0.080 to -0.017 |
| NPE, reweighted to the learned prior | +2.30 to +4.29 | +1.09 to +2.36 | +1.31 to +2.29 | -21 to -16 | -0.084 to -0.017 |
| NPE, retrained on the learned prior | +1.57 to +3.05 | +0.70 to +1.76 | +0.96 to +1.74 | -19 to -14 | -0.076 to -0.018 |
| NPE, learned prior + between-visit deviation | +1.57 to +3.05 | +0.70 to +1.76 | +0.67 to +1.38 | -4 to -1 | -0.057 to -0.005 |
| NPE + deviation, q fixed at the prior mean (ablation) | +0.66 to +1.72 | +0.08 to +0.89 | +0.30 to +0.91 | -6 to -2 | -0.028 to +0.019 |
| NPE, q pooled at the population mean + deviation | +0.79 to +1.89 | +0.25 to +1.12 | +0.37 to +1.02 | -5 to -1 | -0.037 to +0.010 |
| NPE, q pooled + deviation with level-dependent drift | +0.59 to +1.68 | +0.19 to +1.04 | +0.28 to +0.90 | -5 to -1 | -0.048 to +0.007 |
| NPE, q fixed at the trial value + deviation | +0.38 to +1.42 | -0.12 to +0.64 | +0.16 to +0.71 | -5 to -2 | -0.026 to +0.023 |
| NPE, q fixed at the trial value + deviation with drift | +0.25 to +1.29 | -0.11 to +0.59 | +0.12 to +0.64 | -4 to -1 | -0.028 to +0.018 |
| Hybrid: NPE + learned residual correction | -0.24 to +0.12 | -0.16 to +0.19 | -0.13 to +0.10 | -1 to +1 | -0.021 to +0.011 |

## Event: eGFR < 30 at a held-out visit (patients ≥ 30 at the end of the window)

| Method | Visits | Events | AUC | Brier |
|---|---|---|---|---|
| Last observed value | 1148 | 56 | 0.867 | 0.041 |
| Per-patient OLS slope | 1148 | 56 | 0.793 | 0.090 |
| Mixed-model slope (empirical Bayes) | 1148 | 56 | 0.847 | 0.063 |
| Covariate mixed model (Gregorich 2023 style) | 1148 | 56 | 0.876 | 0.049 |
| MLP ensemble (current app) | 1148 | 56 | 0.886 | 0.040 |
| NPE, uniform prior | 1148 | 56 | 0.835 | 0.070 |
| NPE, reweighted to the learned prior | 1148 | 56 | 0.833 | 0.068 |
| NPE, retrained on the learned prior | 1148 | 56 | 0.837 | 0.059 |
| NPE, learned prior + between-visit deviation | 1148 | 56 | 0.853 | 0.057 |
| NPE + deviation, q fixed at the prior mean (ablation) | 1148 | 56 | 0.877 | 0.046 |
| NPE, q pooled at the population mean + deviation | 1148 | 56 | 0.869 | 0.049 |
| NPE, q pooled + deviation with level-dependent drift | 1148 | 56 | 0.863 | 0.047 |
| NPE, q fixed at the trial value + deviation | 1148 | 56 | 0.880 | 0.042 |
| NPE, q fixed at the trial value + deviation with drift | 1148 | 56 | 0.877 | 0.041 |
| Hybrid: NPE + learned residual correction | 1148 | 56 | 0.879 | 0.038 |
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
| NPE, uniform prior | 0.702 | 0.101 | 0.753 | 0.162 | 0.785 | 0.110 |
| NPE, reweighted to the learned prior | 0.699 | 0.099 | 0.759 | 0.157 | 0.777 | 0.112 |
| NPE, retrained on the learned prior | 0.710 | 0.089 | 0.773 | 0.137 | 0.779 | 0.112 |
| NPE, learned prior + between-visit deviation | 0.713 | 0.088 | 0.767 | 0.133 | 0.746 | 0.115 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.731 | 0.075 | 0.786 | 0.108 | 0.699 | 0.108 |
| NPE, q pooled at the population mean + deviation | 0.738 | 0.078 | 0.801 | 0.112 | 0.714 | 0.113 |
| NPE, q pooled + deviation with level-dependent drift | 0.746 | 0.076 | 0.798 | 0.108 | 0.729 | 0.103 |
| NPE, q fixed at the trial value + deviation | 0.747 | 0.070 | 0.801 | 0.101 | 0.687 | 0.104 |
| NPE, q fixed at the trial value + deviation with drift | 0.751 | 0.070 | 0.807 | 0.101 | 0.703 | 0.098 |
| Hybrid: NPE + learned residual correction | 0.767 | 0.067 | 0.838 | 0.097 | 0.845 | 0.087 |
| Gradient boosting (trained on MIMIC) | 0.760 | 0.068 | 0.817 | 0.101 | 0.874 | 0.081 |

**Per horizon, last eGFR < 60 (primary comparison).** The KFRE gives a patient one score at every horizon while each method gives one per horizon, so pooling horizons (the table above) favours the methods; the comparison is therefore made within each horizon. AUC, and AUC(method) − AUC(KFRE) with its patient-bootstrap 95 % CI. Horizons with fewer than 10 events are left out: 5y (9 visits, 2 events).

| Method | 1y: AUC | 1y: ΔAUC vs KFRE | 3y: AUC | 3y: ΔAUC vs KFRE |
|---|---|---|---|---|
| Visits (events) | 306 (42) | — | 136 (27) | — |
| KFRE, 4-variable (linear predictor) | 0.783 | — | 0.726 | — |
| Last observed value | 0.788 | +0.005 (-0.035 to +0.039) | 0.723 | -0.003 (-0.050 to +0.038) |
| Per-patient OLS slope | 0.800 | +0.017 (-0.051 to +0.090) | 0.689 | -0.037 (-0.143 to +0.073) |
| Mixed-model slope (empirical Bayes) | 0.811 | +0.028 (-0.026 to +0.089) | 0.688 | -0.038 (-0.143 to +0.077) |
| Covariate mixed model (Gregorich 2023 style) | 0.841 | +0.058 (+0.008 to +0.116) | 0.777 | +0.051 (-0.026 to +0.141) |
| MLP ensemble (current app) | 0.758 | -0.025 (-0.109 to +0.069) | 0.682 | -0.044 (-0.184 to +0.098) |
| NPE, uniform prior | 0.790 | +0.007 (-0.056 to +0.072) | 0.665 | -0.061 (-0.162 to +0.044) |
| NPE, reweighted to the learned prior | 0.789 | +0.006 (-0.054 to +0.067) | 0.680 | -0.047 (-0.147 to +0.059) |
| NPE, retrained on the learned prior | 0.806 | +0.023 (-0.033 to +0.082) | 0.682 | -0.044 (-0.145 to +0.061) |
| NPE, learned prior + between-visit deviation | 0.803 | +0.020 (-0.039 to +0.081) | 0.675 | -0.051 (-0.141 to +0.050) |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.816 | +0.033 (-0.059 to +0.118) | 0.701 | -0.025 (-0.116 to +0.072) |
| NPE, q pooled at the population mean + deviation | 0.843 | +0.060 (+0.003 to +0.125) | 0.711 | -0.015 (-0.099 to +0.077) |
| NPE, q pooled + deviation with level-dependent drift | 0.841 | +0.058 (+0.002 to +0.124) | 0.695 | -0.031 (-0.123 to +0.072) |
| NPE, q fixed at the trial value + deviation | 0.824 | +0.041 (-0.030 to +0.114) | 0.744 | +0.018 (-0.066 to +0.105) |
| NPE, q fixed at the trial value + deviation with drift | 0.827 | +0.044 (-0.031 to +0.116) | 0.754 | +0.028 (-0.052 to +0.117) |
| Hybrid: NPE + learned residual correction | 0.845 | +0.062 (+0.003 to +0.124) | 0.816 | +0.090 (+0.023 to +0.173) |
| Gradient boosting (trained on MIMIC) | 0.807 | +0.024 (-0.040 to +0.088) | 0.815 | +0.089 (+0.005 to +0.183) |

Pooled over horizons (pre-specified in the external-validation plan; biased in favour of the methods, see above): AUC(method) − AUC(KFRE), last eGFR < 60, patient bootstrap 95 % CI: Last observed value -0.012 to +0.085; Per-patient OLS slope -0.045 to +0.096; Mixed-model slope (empirical Bayes) -0.033 to +0.095; Covariate mixed model (Gregorich 2023 style) +0.016 to +0.131; MLP ensemble (current app) -0.084 to +0.089; NPE, uniform prior -0.053 to +0.078; NPE, reweighted to the learned prior -0.046 to +0.080; NPE, retrained on the learned prior -0.027 to +0.094; NPE, learned prior + between-visit deviation -0.035 to +0.091; NPE + deviation, q fixed at the prior mean (ablation) -0.023 to +0.115; NPE, q pooled at the population mean + deviation +0.002 to +0.123; NPE, q pooled + deviation with level-dependent drift -0.001 to +0.121; NPE, q fixed at the trial value + deviation -0.005 to +0.129; NPE, q fixed at the trial value + deviation with drift +0.000 to +0.135; Hybrid: NPE + learned residual correction +0.038 to +0.159; Gradient boosting (trained on MIMIC) +0.007 to +0.140.

## Identifiability of the patient parameters (test patients)

Posterior contraction = 1 − posterior variance / prior variance (median over patients; 0 = the data add nothing, 1 = fully determined). Stage 1 is relative to the uniform box, stage 2 to the learned population prior.

| Posterior | Contraction of q | Contraction of log rate | Median SD q | Median SD log rate | Median corr(q, log rate) | Patients with abs corr > 0.5 |
|---|---|---|---|---|---|---|
| Uniform prior (stage 1) | 0.08 | 0.39 | 0.75 | 1.29 | -0.12 | 6 % |
| Learned prior (stage 2) | 0.52 | 0.61 | 0.23 | 0.98 | +0.09 | 2 % |

## Population prior learned from the training patients (empirical Bayes)

K = 3 component(s), chosen by held-out marginal likelihood ({1: 0.044, 2: 0.072, 3: 0.1}). Prior box: q 0.8–3.5, injury rate 0.02–6× the population rate. Importance-sampling efficiency of the reweighted stage-1 draws on the test patients: 14 % (the retrained stage-2 network needs no weights).

| Component | Weight | Mean q | SD q | Median injury rate | SD log rate |
|---|---|---|---|---|---|
| 1 | 0.71 | 1.88 | 0.24 | 0.10× | 0.37 |
| 2 | 0.26 | 1.96 | 0.13 | 2.67× | 0.48 |
| 3 | 0.03 | 3.41 | 0.06 | 4.01× | 0.17 |

Warning: a component lies within two SDs of an edge of the injury-rate box; the box may be truncating that part of the population.

## Provenance

NephroQ 0.20.4, commit ddb5e892ad2d (uncommitted changes); model configuration hash 98aceecd9d48; cohort content hash 0xc64be1d8b70f2310; seed 2; network weights {'stage1': 'ed8fc8bda2bb', 'stage2': '625809114faf', 'qpool': '99632f189f84', 'qtrial': '7509640d90a2'}; Python 3.12.7, numpy 2.5.3, scikit-learn 1.9.1, torch 2.15.0+cpu.
