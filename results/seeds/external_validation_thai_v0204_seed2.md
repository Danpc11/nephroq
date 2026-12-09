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

Between-visit deviation learned from the training patients' held-out visits (20631 visits): variance 30.6 + 23.5 × (years since the last observation) (mL/min/1.73 m²)², i.e. SD 7.4 at 1 year and 10.1 at 3 years; log-likelihood gain 0.20 per visit over measurement noise alone.

q-pooled network: trained under the learned prior with q collapsed onto its population mean (1.94); its own between-visit deviation, fitted the same way: variance 31.9 + 23.4 × years.

Level-dependent drift of the deviation (q-pooled network, training patients): mean = years since the last visit × (+0.58 -0.89 × (last eGFR − 60)/30 +0.03 × max(last eGFR − 90, 0)/10) mL/min/1.73 m² per year, i.e. 30: +1.47, 45: +1.02, 60: +0.58, 75: +0.13, 90: -0.31, 105: -0.71 per year at those last eGFR values; variance 29.7 + 25.2 × years; log-likelihood gain 0.21 per visit over measurement noise alone.

q fixed at the trial-calibrated value (1.52; added in v0.20.4 because the empirical-Bayes mean of q depends on the network seed): network trained under the learned prior with q collapsed onto that value; deviation variance 35.7 + 20.7 × years; with drift, mean = years × (+0.42 -0.63 × (last eGFR − 60)/30 -0.12 × max(last eGFR − 90, 0)/10), variance 35.6 + 21.1 × years.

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
| NPE, uniform prior | 9.37 | 6.53 | -1.13 | 81 % | 4.83 |
| NPE, reweighted to the learned prior | 9.54 | 6.65 | -0.69 | 82 % | 4.96 |
| NPE, retrained on the learned prior | 9.05 | 6.44 | -0.33 | 82 % | 4.79 |
| NPE, learned prior + between-visit deviation | 9.05 | 6.44 | -0.33 | 94 % | 4.84 |
| NPE + deviation, q fixed at the prior mean (ablation) | 8.97 | 6.38 | +0.41 | 93 % | 4.80 |
| NPE, q pooled at the population mean + deviation | 9.03 | 6.38 | +0.02 | 94 % | 4.83 |
| **NPE, q pooled + deviation with level-dependent drift** | 9.07 | 6.50 | +0.56 | 93 % | 4.85 |
| NPE, q fixed at the trial value + deviation | 8.93 | 6.35 | +0.59 | 93 % | 4.80 |
| NPE, q fixed at the trial value + deviation with drift | 9.01 | 6.49 | +0.96 | 94 % | 4.83 |
| **Hybrid: NPE + learned residual correction** | 9.16 | 6.71 | +2.16 | 93 % | 4.95 |
| Gradient boosting (trained on MIMIC) | 9.15 | 6.74 | +2.10 | 93 % | 4.93 |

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
| NPE, uniform prior | 14.19 | 9.79 | -1.23 | 78 % | 7.31 |
| NPE, reweighted to the learned prior | 14.25 | 9.82 | -0.08 | 76 % | 7.54 |
| NPE, retrained on the learned prior | 13.63 | 9.51 | +0.40 | 77 % | 7.27 |
| NPE, learned prior + between-visit deviation | 13.63 | 9.51 | +0.40 | 90 % | 7.05 |
| NPE + deviation, q fixed at the prior mean (ablation) | 12.90 | 9.16 | +0.95 | 89 % | 6.89 |
| NPE, q pooled at the population mean + deviation | 12.99 | 9.33 | +0.57 | 90 % | 6.92 |
| **NPE, q pooled + deviation with level-dependent drift** | 13.22 | 9.62 | +2.16 | 90 % | 7.13 |
| NPE, q fixed at the trial value + deviation | 12.65 | 8.97 | +1.26 | 90 % | 6.74 |
| NPE, q fixed at the trial value + deviation with drift | 12.86 | 9.32 | +2.34 | 89 % | 6.89 |
| **Hybrid: NPE + learned residual correction** | 12.74 | 9.25 | +2.96 | 90 % | 6.92 |
| Gradient boosting (trained on MIMIC) | 13.04 | 9.63 | +3.21 | 87 % | 7.07 |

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
| NPE, uniform prior | 11.43 | 7.76 | -1.17 | 80 % | 5.77 |
| NPE, reweighted to the learned prior | 11.55 | 7.85 | -0.46 | 80 % | 5.93 |
| NPE, retrained on the learned prior | 11.01 | 7.60 | -0.06 | 80 % | 5.73 |
| NPE, learned prior + between-visit deviation | 11.01 | 7.60 | -0.06 | 92 % | 5.68 |
| NPE + deviation, q fixed at the prior mean (ablation) | 10.62 | 7.43 | +0.62 | 92 % | 5.59 |
| NPE, q pooled at the population mean + deviation | 10.70 | 7.49 | +0.23 | 92 % | 5.62 |
| **NPE, q pooled + deviation with level-dependent drift** | 10.82 | 7.68 | +1.17 | 92 % | 5.71 |
| NPE, q fixed at the trial value + deviation | 10.49 | 7.34 | +0.84 | 92 % | 5.53 |
| NPE, q fixed at the trial value + deviation with drift | 10.63 | 7.56 | +1.48 | 92 % | 5.61 |
| **Hybrid: NPE + learned residual correction** | 10.65 | 7.67 | +2.46 | 92 % | 5.69 |
| Gradient boosting (trained on MIMIC) | 10.79 | 7.83 | +2.52 | 90 % | 5.74 |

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
| NPE, uniform prior | 0.89 | 0.75 | 0.96 | 0.89 | 0.90 | 0.85 |
| NPE, reweighted to the learned prior | 0.88 | 0.75 | 0.95 | 0.89 | 0.90 | 0.85 |
| NPE, retrained on the learned prior | 0.90 | 0.77 | 0.96 | 0.91 | 0.90 | 0.86 |
| NPE, learned prior + between-visit deviation | 0.90 | 0.77 | 0.96 | 0.91 | 0.90 | 0.86 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.90 | 0.79 | 0.98 | 0.93 | 0.91 | 0.86 |
| NPE, q pooled at the population mean + deviation | 0.90 | 0.79 | 0.97 | 0.92 | 0.90 | 0.86 |
| NPE, q pooled + deviation with level-dependent drift | 0.90 | 0.78 | 1.00 | 1.00 | 0.90 | 0.86 |
| NPE, q fixed at the trial value + deviation | 0.90 | 0.80 | 0.99 | 0.95 | 0.91 | 0.87 |
| NPE, q fixed at the trial value + deviation with drift | 0.90 | 0.79 | 1.01 | 1.01 | 0.91 | 0.86 |
| Hybrid: NPE + learned residual correction | 0.89 | 0.80 | 1.03 | 1.04 | 0.91 | 0.87 |
| Gradient boosting (trained on MIMIC) | 0.89 | 0.79 | 1.05 | 1.07 | 0.91 | 0.86 |

## Differences versus NPE, q pooled + deviation with level-dependent drift, all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +2.68 to +4.88 | +2.59 to +4.11 | — | — | — |
| Last observed value | -0.12 to +1.00 | -0.06 to +0.76 | -0.42 to +0.07 | +2 to +6 | -0.001 to +0.033 |
| Per-patient OLS slope | +5.13 to +7.48 | +3.62 to +5.15 | +2.69 to +3.90 | -28 to -21 | -0.092 to -0.035 |
| Per-patient Theil-Sen slope | +5.46 to +8.00 | +3.78 to +5.41 | — | — | — |
| Mixed-model slope (empirical Bayes) | +2.16 to +3.95 | +1.45 to +2.60 | +1.01 to +1.89 | -10 to -5 | -0.031 to +0.002 |
| Covariate mixed model (Gregorich 2023 style) | +0.12 to +1.33 | -0.01 to +0.87 | +0.14 to +0.69 | +1 to +4 | -0.012 to +0.014 |
| Least squares, rate only | +1.00 to +2.56 | +1.02 to +2.02 | — | — | — |
| MLP ensemble (current app) | +1.19 to +2.85 | +1.45 to +2.67 | +1.18 to +2.11 | -27 to -20 | -0.053 to +0.008 |
| NPE, uniform prior | -0.01 to +1.28 | -0.21 to +0.39 | -0.16 to +0.29 | -14 to -10 | -0.027 to -0.003 |
| NPE, reweighted to the learned prior | +0.10 to +1.47 | -0.12 to +0.47 | -0.02 to +0.49 | -15 to -10 | -0.036 to -0.008 |
| NPE, retrained on the learned prior | -0.22 to +0.66 | -0.30 to +0.14 | -0.15 to +0.19 | -14 to -10 | -0.019 to +0.001 |
| NPE, learned prior + between-visit deviation | -0.22 to +0.66 | -0.30 to +0.14 | -0.17 to +0.11 | -1 to +1 | -0.015 to +0.004 |
| NPE + deviation, q fixed at the prior mean (ablation) | -0.39 to +0.01 | -0.40 to -0.10 | -0.22 to -0.03 | -1 to +1 | -0.006 to +0.010 |
| NPE, q pooled at the population mean + deviation | -0.26 to -0.00 | -0.30 to -0.06 | -0.16 to -0.03 | -0 to +1 | -0.002 to +0.007 |
| NPE, q fixed at the trial value + deviation | -0.55 to -0.10 | -0.49 to -0.18 | -0.28 to -0.09 | -1 to +1 | -0.007 to +0.012 |
| NPE, q fixed at the trial value + deviation with drift | -0.42 to +0.05 | -0.26 to +0.02 | -0.20 to -0.02 | -1 to +1 | -0.010 to +0.008 |
| Hybrid: NPE + learned residual correction | -0.66 to +0.28 | -0.36 to +0.36 | -0.25 to +0.22 | -2 to +1 | -0.010 to +0.020 |
| Gradient boosting (trained on MIMIC) | -0.57 to +0.50 | -0.26 to +0.57 | -0.24 to +0.29 | -3 to +1 | -0.015 to +0.017 |

## Differences versus Gradient boosting (trained on MIMIC), all horizons pooled (patient bootstrap, 95 % CI)

Method minus reference, over the held-out visits of all horizons together. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points, where neither sign is better in itself (the target is 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +2.82 to +4.86 | +2.55 to +3.85 | — | — | — |
| Last observed value | -0.00 to +0.97 | -0.21 to +0.58 | -0.43 to +0.04 | +3 to +7 | +0.003 to +0.028 |
| Per-patient OLS slope | +5.00 to +7.70 | +3.37 to +5.10 | +2.57 to +3.91 | -27 to -19 | -0.101 to -0.029 |
| Per-patient Theil-Sen slope | +5.34 to +8.19 | +3.54 to +5.34 | — | — | — |
| Mixed-model slope (empirical Bayes) | +2.02 to +4.18 | +1.20 to +2.56 | +0.91 to +1.93 | -9 to -3 | -0.039 to +0.006 |
| Covariate mixed model (Gregorich 2023 style) | +0.03 to +1.55 | -0.22 to +0.83 | +0.05 to +0.73 | +2 to +6 | -0.017 to +0.016 |
| Least squares, rate only | +0.93 to +2.77 | +0.76 to +2.05 | — | — | — |
| MLP ensemble (current app) | +1.31 to +2.76 | +1.42 to +2.44 | +1.20 to +2.04 | -26 to -19 | -0.050 to +0.001 |
| NPE, uniform prior | -0.30 to +1.55 | -0.57 to +0.45 | -0.34 to +0.39 | -13 to -8 | -0.036 to +0.005 |
| NPE, reweighted to the learned prior | -0.20 to +1.70 | -0.48 to +0.52 | -0.18 to +0.56 | -13 to -8 | -0.045 to -0.001 |
| NPE, retrained on the learned prior | -0.54 to +0.97 | -0.69 to +0.21 | -0.34 to +0.32 | -13 to -8 | -0.029 to +0.011 |
| NPE, learned prior + between-visit deviation | -0.54 to +0.97 | -0.69 to +0.21 | -0.36 to +0.24 | -0 to +4 | -0.023 to +0.011 |
| NPE + deviation, q fixed at the prior mean (ablation) | -0.71 to +0.38 | -0.82 to -0.00 | -0.42 to +0.12 | -1 to +4 | -0.014 to +0.016 |
| NPE, q pooled at the population mean + deviation | -0.68 to +0.49 | -0.76 to +0.09 | -0.41 to +0.15 | +0 to +4 | -0.014 to +0.016 |
| NPE, q pooled + deviation with level-dependent drift | -0.50 to +0.57 | -0.57 to +0.26 | -0.29 to +0.24 | -1 to +3 | -0.017 to +0.015 |
| NPE, q fixed at the trial value + deviation | -0.79 to +0.17 | -0.86 to -0.12 | -0.46 to +0.04 | -0 to +4 | -0.012 to +0.016 |
| NPE, q fixed at the trial value + deviation with drift | -0.63 to +0.29 | -0.63 to +0.07 | -0.38 to +0.10 | -1 to +4 | -0.016 to +0.012 |
| Hybrid: NPE + learned residual correction | -0.37 to +0.11 | -0.35 to +0.04 | -0.16 to +0.08 | -0 to +3 | -0.006 to +0.015 |

## Event: eGFR < 30 at a held-out visit (patients ≥ 30 at the end of the window)

| Method | Visits | Events | AUC | Brier |
|---|---|---|---|---|
| Last observed value | 717 | 54 | 0.950 | 0.046 |
| Per-patient OLS slope | 717 | 54 | 0.871 | 0.076 |
| Mixed-model slope (empirical Bayes) | 717 | 54 | 0.919 | 0.060 |
| Covariate mixed model (Gregorich 2023 style) | 717 | 54 | 0.934 | 0.054 |
| MLP ensemble (current app) | 717 | 54 | 0.912 | 0.057 |
| NPE, uniform prior | 717 | 54 | 0.919 | 0.055 |
| NPE, reweighted to the learned prior | 717 | 54 | 0.912 | 0.057 |
| NPE, retrained on the learned prior | 717 | 54 | 0.925 | 0.051 |
| NPE, learned prior + between-visit deviation | 717 | 54 | 0.929 | 0.052 |
| NPE + deviation, q fixed at the prior mean (ablation) | 717 | 54 | 0.936 | 0.049 |
| NPE, q pooled at the population mean + deviation | 717 | 54 | 0.936 | 0.049 |
| NPE, q pooled + deviation with level-dependent drift | 717 | 54 | 0.934 | 0.049 |
| NPE, q fixed at the trial value + deviation | 717 | 54 | 0.937 | 0.048 |
| NPE, q fixed at the trial value + deviation with drift | 717 | 54 | 0.934 | 0.048 |
| Hybrid: NPE + learned residual correction | 717 | 54 | 0.939 | 0.048 |
| Gradient boosting (trained on MIMIC) | 717 | 54 | 0.935 | 0.050 |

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
| NPE, uniform prior | 0.887 | 0.062 | 0.894 | 0.088 | 0.894 | 0.088 |
| NPE, reweighted to the learned prior | 0.877 | 0.063 | 0.885 | 0.091 | 0.885 | 0.091 |
| NPE, retrained on the learned prior | 0.890 | 0.058 | 0.898 | 0.087 | 0.898 | 0.087 |
| NPE, learned prior + between-visit deviation | 0.894 | 0.060 | 0.899 | 0.090 | 0.899 | 0.090 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.893 | 0.057 | 0.892 | 0.090 | 0.892 | 0.090 |
| NPE, q pooled at the population mean + deviation | 0.898 | 0.057 | 0.903 | 0.088 | 0.903 | 0.088 |
| NPE, q pooled + deviation with level-dependent drift | 0.891 | 0.059 | 0.892 | 0.092 | 0.892 | 0.092 |
| NPE, q fixed at the trial value + deviation | 0.899 | 0.057 | 0.896 | 0.092 | 0.896 | 0.092 |
| NPE, q fixed at the trial value + deviation with drift | 0.893 | 0.060 | 0.893 | 0.097 | 0.893 | 0.097 |
| Hybrid: NPE + learned residual correction | 0.906 | 0.067 | 0.914 | 0.112 | 0.914 | 0.112 |
| Gradient boosting (trained on MIMIC) | 0.889 | 0.074 | 0.887 | 0.126 | 0.887 | 0.126 |

**Per horizon, last eGFR < 60 (primary comparison).** The KFRE gives a patient one score at every horizon while each method gives one per horizon, so pooling horizons (the table above) favours the methods; the comparison is therefore made within each horizon. AUC, and AUC(method) − AUC(KFRE) with its patient-bootstrap 95 % CI. Horizons with fewer than 10 events are left out: none.

| Method | 1y: AUC | 1y: ΔAUC vs KFRE | 3y: AUC | 3y: ΔAUC vs KFRE |
|---|---|---|---|---|
| Visits (events) | 256 (42) | — | 162 (43) | — |
| KFRE, 4-variable (linear predictor) | 0.946 | — | 0.816 | — |
| Last observed value | 0.959 | +0.012 (-0.015 to +0.036) | 0.797 | -0.018 (-0.050 to +0.008) |
| Per-patient OLS slope | 0.949 | +0.003 (-0.018 to +0.024) | 0.804 | -0.012 (-0.095 to +0.061) |
| Mixed-model slope (empirical Bayes) | 0.953 | +0.006 (-0.012 to +0.023) | 0.812 | -0.004 (-0.074 to +0.059) |
| Covariate mixed model (Gregorich 2023 style) | 0.955 | +0.009 (-0.010 to +0.028) | 0.829 | +0.013 (-0.038 to +0.057) |
| MLP ensemble (current app) | 0.775 | -0.172 (-0.254 to -0.101) | 0.606 | -0.210 (-0.302 to -0.122) |
| NPE, uniform prior | 0.947 | +0.001 (-0.026 to +0.023) | 0.804 | -0.011 (-0.092 to +0.058) |
| NPE, reweighted to the learned prior | 0.945 | -0.001 (-0.030 to +0.022) | 0.790 | -0.026 (-0.110 to +0.047) |
| NPE, retrained on the learned prior | 0.950 | +0.004 (-0.017 to +0.025) | 0.809 | -0.007 (-0.085 to +0.062) |
| NPE, learned prior + between-visit deviation | 0.951 | +0.005 (-0.020 to +0.026) | 0.809 | -0.006 (-0.083 to +0.062) |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.933 | -0.014 (-0.071 to +0.027) | 0.806 | -0.010 (-0.078 to +0.055) |
| NPE, q pooled at the population mean + deviation | 0.953 | +0.007 (-0.019 to +0.030) | 0.814 | -0.001 (-0.071 to +0.065) |
| NPE, q pooled + deviation with level-dependent drift | 0.954 | +0.008 (-0.017 to +0.029) | 0.791 | -0.025 (-0.101 to +0.044) |
| NPE, q fixed at the trial value + deviation | 0.949 | +0.003 (-0.026 to +0.030) | 0.803 | -0.013 (-0.080 to +0.049) |
| NPE, q fixed at the trial value + deviation with drift | 0.950 | +0.003 (-0.025 to +0.030) | 0.799 | -0.017 (-0.087 to +0.050) |
| Hybrid: NPE + learned residual correction | 0.957 | +0.011 (-0.006 to +0.030) | 0.813 | -0.003 (-0.077 to +0.064) |
| Gradient boosting (trained on MIMIC) | 0.952 | +0.006 (-0.021 to +0.033) | 0.760 | -0.056 (-0.115 to -0.005) |

Pooled over horizons (pre-specified in the external-validation plan; biased in favour of the methods, see above): AUC(method) − AUC(KFRE), last eGFR < 60, patient bootstrap 95 % CI: Last observed value +0.017 to +0.062; Per-patient OLS slope -0.014 to +0.066; Mixed-model slope (empirical Bayes) +0.000 to +0.072; Covariate mixed model (Gregorich 2023 style) +0.014 to +0.079; MLP ensemble (current app) -0.223 to -0.096; NPE, uniform prior -0.013 to +0.062; NPE, reweighted to the learned prior -0.024 to +0.054; NPE, retrained on the learned prior -0.007 to +0.066; NPE, learned prior + between-visit deviation -0.007 to +0.065; NPE + deviation, q fixed at the prior mean (ablation) -0.022 to +0.063; NPE, q pooled at the population mean + deviation -0.004 to +0.068; NPE, q pooled + deviation with level-dependent drift -0.016 to +0.057; NPE, q fixed at the trial value + deviation -0.009 to +0.064; NPE, q fixed at the trial value + deviation with drift -0.012 to +0.061; Hybrid: NPE + learned residual correction +0.011 to +0.081; Gradient boosting (trained on MIMIC) -0.016 to +0.051.

## Identifiability of the patient parameters (test patients)

Posterior contraction = 1 − posterior variance / prior variance (median over patients; 0 = the data add nothing, 1 = fully determined). Stage 1 is relative to the uniform box, stage 2 to the learned population prior.

| Posterior | Contraction of q | Contraction of log rate | Median SD q | Median SD log rate | Median corr(q, log rate) | Patients with abs corr > 0.5 |
|---|---|---|---|---|---|---|
| Uniform prior (stage 1) | 0.09 | 0.45 | 0.74 | 1.22 | -0.20 | 11 % |
| Learned prior (stage 2) | 0.52 | 0.73 | 0.23 | 0.81 | +0.06 | 0 % |

## Population prior learned from the training patients (empirical Bayes)

K = 3 component(s), chosen by held-out marginal likelihood ({1: 0.044, 2: 0.072, 3: 0.1}). Prior box: q 0.8–3.5, injury rate 0.02–6× the population rate. Importance-sampling efficiency of the reweighted stage-1 draws on the test patients: 14 % (the retrained stage-2 network needs no weights).

| Component | Weight | Mean q | SD q | Median injury rate | SD log rate |
|---|---|---|---|---|---|
| 1 | 0.71 | 1.88 | 0.24 | 0.10× | 0.37 |
| 2 | 0.26 | 1.96 | 0.13 | 2.67× | 0.48 |
| 3 | 0.03 | 3.41 | 0.06 | 4.01× | 0.17 |

Warning: a component lies within two SDs of an edge of the injury-rate box; the box may be truncating that part of the population.

## Provenance

NephroQ 0.20.4, commit ddb5e892ad2d (uncommitted changes); model configuration hash 98aceecd9d48; cohort content hash 0xaf2399dac6d2d70c; seed 2; network weights {'stage1': 'ed8fc8bda2bb', 'stage2': '625809114faf', 'qpool': '99632f189f84', 'qtrial': '7509640d90a2'}; Python 3.12.7, numpy 2.5.3, scikit-learn 1.9.1, torch 2.15.0+cpu.
