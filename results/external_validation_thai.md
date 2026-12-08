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

Between-visit deviation learned from the training patients' held-out visits (20631 visits): variance 39.3 + 20.8 × (years since the last observation) (mL/min/1.73 m²)², i.e. SD 7.8 at 1 year and 10.1 at 3 years; log-likelihood gain 0.21 per visit over measurement noise alone.

q-pooled network: trained under the learned prior with q collapsed onto its population mean (1.96); its own between-visit deviation, fitted the same way: variance 40.3 + 20.6 × years.

Level-dependent drift of the deviation (q-pooled network, training patients): mean = years since the last visit × (+0.44 -0.75 × (last eGFR − 60)/30 -0.04 × max(last eGFR − 90, 0)/10) mL/min/1.73 m² per year, i.e. 30: +1.19, 45: +0.82, 60: +0.44, 75: +0.07, 90: -0.30, 105: -0.74 per year at those last eGFR values; variance 38.0 + 22.6 × years; log-likelihood gain 0.23 per visit over measurement noise alone.

Covariate mixed model (training patients, covariates centred): intercept +74.161, age -0.758, female -0.171, a1c +0.066, log2_uacr -2.696, sbp -0.004, time -2.327, age × time -0.005, female × time +0.241, a1c × time -0.362, log2_uacr × time -0.438, sbp × time -0.028; random-effect covariance [[354.93, -6.82], [-6.82, 32.5]]; residual variance 64.82.

## Horizon 1y after the last observed visit (n = 530 patient-visits)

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
| NPE, uniform prior | 9.32 | 6.46 | -0.89 | 82 % | 4.79 |
| NPE, reweighted to the learned prior | 9.21 | 6.45 | -0.23 | 80 % | 4.82 |
| NPE, retrained on the learned prior | 9.11 | 6.40 | -0.19 | 81 % | 4.79 |
| NPE, learned prior + between-visit deviation | 9.11 | 6.40 | -0.19 | 95 % | 4.86 |
| NPE + deviation, q fixed at the prior mean (ablation) | 9.12 | 6.48 | -0.03 | 93 % | 4.91 |
| NPE, q pooled at the population mean + deviation | 9.06 | 6.45 | -0.01 | 94 % | 4.85 |
| **NPE, q pooled + deviation with level-dependent drift** | 9.08 | 6.55 | +0.39 | 94 % | 4.87 |
| **Hybrid: NPE + learned residual correction** | 9.00 | 6.62 | +1.61 | 93 % | 4.83 |
| Gradient boosting (trained on MIMIC) | 8.97 | 6.74 | +1.49 | 91 % | 4.84 |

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
| NPE, uniform prior | 14.08 | 9.68 | -0.90 | 77 % | 7.25 |
| NPE, reweighted to the learned prior | 13.91 | 9.62 | +0.39 | 72 % | 7.39 |
| NPE, retrained on the learned prior | 13.64 | 9.54 | +0.43 | 75 % | 7.28 |
| NPE, learned prior + between-visit deviation | 13.64 | 9.54 | +0.43 | 90 % | 7.08 |
| NPE + deviation, q fixed at the prior mean (ablation) | 13.14 | 9.38 | +0.50 | 91 % | 6.99 |
| NPE, q pooled at the population mean + deviation | 13.17 | 9.50 | +0.59 | 90 % | 7.01 |
| **NPE, q pooled + deviation with level-dependent drift** | 13.32 | 9.73 | +1.78 | 91 % | 7.18 |
| **Hybrid: NPE + learned residual correction** | 12.82 | 9.31 | +2.39 | 88 % | 6.85 |
| Gradient boosting (trained on MIMIC) | 13.12 | 9.71 | +2.43 | 84 % | 7.09 |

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
| NPE, uniform prior | 11.36 | 7.67 | -0.89 | 80 % | 5.72 |
| NPE, reweighted to the learned prior | 11.22 | 7.65 | +0.00 | 77 % | 5.79 |
| NPE, retrained on the learned prior | 11.04 | 7.58 | +0.04 | 79 % | 5.73 |
| NPE, learned prior + between-visit deviation | 11.04 | 7.58 | +0.04 | 93 % | 5.70 |
| NPE + deviation, q fixed at the prior mean (ablation) | 10.81 | 7.57 | +0.17 | 92 % | 5.69 |
| NPE, q pooled at the population mean + deviation | 10.79 | 7.60 | +0.21 | 93 % | 5.67 |
| **NPE, q pooled + deviation with level-dependent drift** | 10.88 | 7.75 | +0.91 | 93 % | 5.74 |
| **Hybrid: NPE + learned residual correction** | 10.60 | 7.64 | +1.90 | 91 % | 5.59 |
| Gradient boosting (trained on MIMIC) | 10.72 | 7.86 | +1.85 | 89 % | 5.69 |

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
| NPE, uniform prior | 0.89 | 0.75 | 0.96 | 0.89 | 0.90 | 0.86 |
| NPE, reweighted to the learned prior | 0.89 | 0.76 | 0.96 | 0.89 | 0.90 | 0.86 |
| NPE, retrained on the learned prior | 0.89 | 0.77 | 0.96 | 0.90 | 0.90 | 0.86 |
| NPE, learned prior + between-visit deviation | 0.89 | 0.77 | 0.96 | 0.90 | 0.90 | 0.86 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.89 | 0.79 | 0.96 | 0.91 | 0.90 | 0.86 |
| NPE, q pooled at the population mean + deviation | 0.90 | 0.78 | 0.97 | 0.92 | 0.90 | 0.86 |
| NPE, q pooled + deviation with level-dependent drift | 0.90 | 0.78 | 0.99 | 0.99 | 0.90 | 0.86 |
| Hybrid: NPE + learned residual correction | 0.90 | 0.80 | 1.03 | 1.03 | 0.91 | 0.87 |
| Gradient boosting (trained on MIMIC) | 0.90 | 0.79 | 1.05 | 1.05 | 0.91 | 0.86 |

## Differences versus NPE, q pooled + deviation with level-dependent drift (patient bootstrap, 95 % CI)

Method minus reference. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points (nominal 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +2.68 to +4.94 | +2.55 to +4.07 | — | — | — |
| Last observed value | -0.21 to +0.99 | -0.18 to +0.71 | -0.44 to +0.05 | +1 to +4 | -0.001 to +0.033 |
| Per-patient OLS slope | +5.05 to +7.51 | +3.60 to +5.17 | +2.69 to +3.90 | -29 to -22 | -0.092 to -0.035 |
| Per-patient Theil-Sen slope | +5.42 to +7.89 | +3.69 to +5.31 | — | — | — |
| Mixed-model slope (empirical Bayes) | +2.12 to +3.91 | +1.42 to +2.57 | +1.00 to +1.86 | -11 to -6 | -0.031 to +0.002 |
| Covariate mixed model (Gregorich 2023 style) | +0.09 to +1.24 | -0.06 to +0.82 | +0.12 to +0.68 | -0 to +3 | -0.012 to +0.014 |
| Least squares, rate only | +0.95 to +2.51 | +0.98 to +1.98 | — | — | — |
| MLP ensemble (current app) | +1.12 to +2.82 | +1.44 to +2.63 | +1.17 to +2.12 | -28 to -21 | -0.055 to +0.008 |
| NPE, uniform prior | -0.10 to +1.18 | -0.34 to +0.23 | -0.21 to +0.21 | -15 to -11 | -0.026 to -0.001 |
| NPE, reweighted to the learned prior | -0.12 to +0.91 | -0.33 to +0.14 | -0.13 to +0.24 | -19 to -14 | -0.024 to -0.003 |
| NPE, retrained on the learned prior | -0.21 to +0.62 | -0.36 to +0.04 | -0.17 to +0.14 | -17 to -12 | -0.019 to -0.002 |
| NPE, learned prior + between-visit deviation | -0.21 to +0.62 | -0.36 to +0.04 | -0.16 to +0.09 | -1 to +1 | -0.013 to +0.003 |
| NPE + deviation, q fixed at the prior mean (ablation) | -0.27 to +0.16 | -0.34 to +0.01 | -0.15 to +0.06 | -2 to +0 | -0.006 to +0.004 |
| NPE, q pooled at the population mean + deviation | -0.20 to +0.02 | -0.26 to -0.05 | -0.14 to -0.02 | -1 to +0 | -0.002 to +0.006 |
| Hybrid: NPE + learned residual correction | -0.82 to +0.30 | -0.47 to +0.23 | -0.39 to +0.06 | -4 to -0 | -0.014 to +0.020 |
| Gradient boosting (trained on MIMIC) | -0.71 to +0.43 | -0.26 to +0.51 | -0.30 to +0.21 | -6 to -2 | -0.016 to +0.019 |

## Differences versus Gradient boosting (trained on MIMIC) (patient bootstrap, 95 % CI)

Method minus reference. Positive RMSE, MAE or CRPS = worse than the reference; coverage in percentage points (nominal 90 %); positive AUC = better.

| Method | ΔRMSE | ΔMAE | ΔCRPS | Δcoverage 90 % (pp) | ΔAUC, eGFR < 30 |
|---|---|---|---|---|---|
| Population parameters | +2.92 to +4.84 | +2.53 to +3.82 | — | — | — |
| Last observed value | +0.05 to +1.01 | -0.26 to +0.54 | -0.39 to +0.08 | +5 to +9 | +0.004 to +0.027 |
| Per-patient OLS slope | +5.05 to +7.90 | +3.41 to +5.15 | +2.69 to +4.02 | -25 to -17 | -0.102 to -0.028 |
| Per-patient Theil-Sen slope | +5.32 to +8.31 | +3.56 to +5.29 | — | — | — |
| Mixed-model slope (empirical Bayes) | +2.04 to +4.29 | +1.20 to +2.57 | +0.96 to +2.02 | -8 to -1 | -0.040 to +0.008 |
| Covariate mixed model (Gregorich 2023 style) | +0.05 to +1.65 | -0.26 to +0.79 | +0.09 to +0.81 | +4 to +8 | -0.017 to +0.016 |
| Least squares, rate only | +1.00 to +2.73 | +0.77 to +1.94 | — | — | — |
| MLP ensemble (current app) | +1.39 to +2.79 | +1.36 to +2.41 | +1.24 to +2.10 | -24 to -17 | -0.047 to -0.002 |
| NPE, uniform prior | -0.28 to +1.68 | -0.69 to +0.32 | -0.32 to +0.41 | -11 to -6 | -0.037 to +0.006 |
| NPE, reweighted to the learned prior | -0.33 to +1.45 | -0.68 to +0.24 | -0.24 to +0.45 | -14 to -9 | -0.037 to +0.006 |
| NPE, retrained on the learned prior | -0.47 to +1.12 | -0.74 to +0.15 | -0.29 to +0.37 | -12 to -7 | -0.031 to +0.009 |
| NPE, learned prior + between-visit deviation | -0.47 to +1.12 | -0.74 to +0.15 | -0.29 to +0.32 | +2 to +7 | -0.023 to +0.011 |
| NPE + deviation, q fixed at the prior mean (ablation) | -0.55 to +0.68 | -0.72 to +0.10 | -0.28 to +0.28 | +2 to +6 | -0.020 to +0.015 |
| NPE, q pooled at the population mean + deviation | -0.58 to +0.66 | -0.67 to +0.12 | -0.30 to +0.25 | +2 to +6 | -0.016 to +0.017 |
| NPE, q pooled + deviation with level-dependent drift | -0.43 to +0.71 | -0.51 to +0.26 | -0.21 to +0.30 | +2 to +6 | -0.019 to +0.016 |
| Hybrid: NPE + learned residual correction | -0.36 to +0.10 | -0.40 to -0.05 | -0.22 to +0.02 | +1 to +4 | -0.009 to +0.015 |

## Event: eGFR < 30 at a held-out visit (patients ≥ 30 at the end of the window)

| Method | Visits | Events | AUC | Brier |
|---|---|---|---|---|
| Last observed value | 717 | 54 | 0.950 | 0.046 |
| Per-patient OLS slope | 717 | 54 | 0.871 | 0.076 |
| Mixed-model slope (empirical Bayes) | 717 | 54 | 0.919 | 0.060 |
| Covariate mixed model (Gregorich 2023 style) | 717 | 54 | 0.934 | 0.054 |
| MLP ensemble (current app) | 717 | 54 | 0.912 | 0.057 |
| NPE, uniform prior | 717 | 54 | 0.920 | 0.053 |
| NPE, reweighted to the learned prior | 717 | 54 | 0.920 | 0.051 |
| NPE, retrained on the learned prior | 717 | 54 | 0.923 | 0.052 |
| NPE, learned prior + between-visit deviation | 717 | 54 | 0.929 | 0.053 |
| NPE + deviation, q fixed at the prior mean (ablation) | 717 | 54 | 0.932 | 0.052 |
| NPE, q pooled at the population mean + deviation | 717 | 54 | 0.934 | 0.050 |
| NPE, q pooled + deviation with level-dependent drift | 717 | 54 | 0.933 | 0.050 |
| Hybrid: NPE + learned residual correction | 717 | 54 | 0.937 | 0.047 |
| Gradient boosting (trained on MIMIC) | 717 | 54 | 0.935 | 0.049 |

## Composite event: eGFR fallen ≥ 40 % from the last observed value, or < 15, at a held-out visit

The published comparator is the original 4-variable Kidney Failure Risk Equation (age, sex, eGFR, UACR; hazard ratios of Tangri et al. 2016), evaluated at the end of the observed window and used as a ranking only (AUC), because its outcome is kidney failure, not this composite, and its baseline survival is not applied. UACR is not measured in this cohort: each patient's albuminuria category is mapped to a representative value (A1 10, A2 95, A3 600 mg/g), so the last column (UACR not imputed) equals the middle one.

| Method | All AUC | All Brier | Last eGFR < 60 AUC | Last eGFR < 60 Brier | Last eGFR < 60, UACR measured AUC | Last eGFR < 60, UACR measured Brier |
|---|---|---|---|---|---|---|
| Visits (events) | 851 (95) | — | 418 (85) | — | 418 (85) | — |
| KFRE, 4-variable (linear predictor) | 0.883 | — | 0.871 | — | 0.871 | — |
| Last observed value | 0.907 | 0.055 | 0.910 | 0.089 | 0.910 | 0.089 |
| Per-patient OLS slope | 0.886 | 0.078 | 0.895 | 0.114 | 0.895 | 0.114 |
| Mixed-model slope (empirical Bayes) | 0.894 | 0.064 | 0.905 | 0.097 | 0.905 | 0.097 |
| Covariate mixed model (Gregorich 2023 style) | 0.906 | 0.061 | 0.916 | 0.098 | 0.916 | 0.098 |
| MLP ensemble (current app) | 0.810 | 0.088 | 0.713 | 0.153 | 0.713 | 0.153 |
| NPE, uniform prior | 0.890 | 0.060 | 0.899 | 0.085 | 0.899 | 0.085 |
| NPE, reweighted to the learned prior | 0.877 | 0.059 | 0.889 | 0.087 | 0.889 | 0.087 |
| NPE, retrained on the learned prior | 0.888 | 0.058 | 0.896 | 0.087 | 0.896 | 0.087 |
| NPE, learned prior + between-visit deviation | 0.896 | 0.060 | 0.898 | 0.090 | 0.898 | 0.090 |
| NPE + deviation, q fixed at the prior mean (ablation) | 0.891 | 0.059 | 0.887 | 0.093 | 0.887 | 0.093 |
| NPE, q pooled at the population mean + deviation | 0.896 | 0.058 | 0.899 | 0.089 | 0.899 | 0.089 |
| NPE, q pooled + deviation with level-dependent drift | 0.890 | 0.059 | 0.889 | 0.092 | 0.889 | 0.092 |
| Hybrid: NPE + learned residual correction | 0.898 | 0.064 | 0.903 | 0.107 | 0.903 | 0.107 |
| Gradient boosting (trained on MIMIC) | 0.886 | 0.074 | 0.875 | 0.126 | 0.875 | 0.126 |

AUC(method) − AUC(KFRE), last eGFR < 60, patient bootstrap 95 % CI: Last observed value +0.016 to +0.065; Per-patient OLS slope -0.012 to +0.066; Mixed-model slope (empirical Bayes) -0.001 to +0.075; Covariate mixed model (Gregorich 2023 style) +0.016 to +0.080; MLP ensemble (current app) -0.233 to -0.091; NPE, uniform prior -0.006 to +0.068; NPE, reweighted to the learned prior -0.019 to +0.060; NPE, retrained on the learned prior -0.011 to +0.064; NPE, learned prior + between-visit deviation -0.007 to +0.064; NPE + deviation, q fixed at the prior mean (ablation) -0.023 to +0.059; NPE, q pooled at the population mean + deviation -0.006 to +0.064; NPE, q pooled + deviation with level-dependent drift -0.017 to +0.058; Hybrid: NPE + learned residual correction +0.001 to +0.068; Gradient boosting (trained on MIMIC) -0.027 to +0.035.

## Identifiability of the patient parameters (test patients)

Posterior contraction = 1 − posterior variance / prior variance (median over patients; 0 = the data add nothing, 1 = fully determined). Stage 1 is relative to the uniform box, stage 2 to the learned population prior.

| Posterior | Contraction of q | Contraction of log rate | Median SD q | Median SD log rate | Median corr(q, log rate) | Patients with abs corr > 0.5 |
|---|---|---|---|---|---|---|
| Uniform prior (stage 1) | 0.08 | 0.47 | 0.75 | 1.20 | -0.21 | 12 % |
| Learned prior (stage 2) | 0.25 | 0.70 | 0.31 | 0.89 | -0.11 | 1 % |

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

This report was re-rendered after the run to drop an empty 5-year horizon (no patient had a held-out visit 5 years after the observed window) and to correct two sentences on imputation; no number changed.


NephroQ 0.20.2, commit d6955bc866f5 (uncommitted changes); model configuration hash 98aceecd9d48; cohort content hash 0xaf2399dac6d2d70c; seed 0; network weights {'stage1': '15e99f57d4e1', 'stage2': '68bb9c288e95', 'qpool': '10e5eb8e119e'}; Python 3.12.7, numpy 2.5.3, scikit-learn 1.9.1, torch 2.15.0+cpu.
