# MIMIC-IV ablations and sensitivity runs (aggregates)

All horizons pooled (1 254 held-out visits of 855 test patients; temporal split). The noise runs used the v0.19.1 code, which had only the q-fixed ablation, not the q-pooled network or the covariate mixed model. Brackets: patient-bootstrap 95 % CI of the difference in RMSE versus the v0.19.1 mechanistic reference (NPE, learned prior + between-visit deviation) of the same run.

## Default (K chosen by held-out likelihood: 3), learned Student-t noise

| Method | RMSE [ΔRMSE vs v0.19.1 reference] | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|
| Last observed value | 16.05 [-1.47 to +0.20] | +3.70 | 87 % | 8.16 |
| Covariate mixed model (Gregorich 2023 style) | 16.64 [-0.76 to +0.65] | -0.69 | 86 % | 8.71 |
| NPE, learned prior + between-visit deviation | 16.69 | -1.09 | 84 % | 8.68 |
| NPE + deviation, q fixed at the prior mean (ablation) | 15.86 [-1.32 to -0.36] | -0.22 | 85 % | 8.36 |
| NPE, q pooled at the population mean + deviation | 15.92 [-1.21 to -0.40] | -0.69 | 84 % | 8.38 |
| NPE, q pooled + deviation with level-dependent drift | 15.69 [-1.47 to -0.61] | -0.42 | 85 % | 8.27 |
| Hybrid: NPE + learned residual correction | 14.50 [-3.03 to -1.44] | +1.78 | 86 % | 7.62 |
| Gradient boosting (trained on MIMIC) | 14.48 [-3.04 to -1.43] | +1.74 | 85 % | 7.67 |

## K = 1 forced

| Method | RMSE [ΔRMSE vs v0.19.1 reference] | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|
| Last observed value | 16.05 [-0.96 to +0.65] | +3.70 | 87 % | 8.16 |
| Covariate mixed model (Gregorich 2023 style) | 16.64 [-0.17 to +1.03] | -0.69 | 86 % | 8.71 |
| NPE, learned prior + between-visit deviation | 16.21 | -1.36 | 85 % | 8.44 |
| NPE + deviation, q fixed at the prior mean (ablation) | 15.42 [-1.11 to -0.51] | -0.38 | 85 % | 8.07 |
| NPE, q pooled at the population mean + deviation | 15.67 [-0.83 to -0.28] | -0.76 | 85 % | 8.21 |
| NPE, q pooled + deviation with level-dependent drift | 15.43 [-1.09 to -0.47] | +0.04 | 85 % | 8.11 |
| Hybrid: NPE + learned residual correction | 14.37 [-2.54 to -1.15] | +1.66 | 87 % | 7.58 |
| Gradient boosting (trained on MIMIC) | 14.48 [-2.50 to -1.04] | +1.74 | 85 % | 7.67 |

## Noise fixed at the v0.17 Student-t scale 2.77, df 2.5 (v0.19.1 code)

| Method | RMSE [ΔRMSE vs v0.19.1 reference] | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|
| Last observed value | 16.05 [-2.02 to -0.19] | +3.70 | 87 % | 8.16 |
| NPE, learned prior + between-visit deviation | 17.15 | -1.47 | 85 % | 8.86 |
| NPE + deviation, q fixed at the prior mean (ablation) | 15.52 [-2.32 to -1.00] | +0.48 | 85 % | 8.19 |
| Hybrid: NPE + learned residual correction | 14.48 [-3.60 to -1.81] | +1.62 | 85 % | 7.63 |
| Gradient boosting (trained on MIMIC) | 14.48 [-3.67 to -1.79] | +1.74 | 85 % | 7.67 |

## Gaussian noise, SD 6.93 (v0.19.1 code)

| Method | RMSE [ΔRMSE vs v0.19.1 reference] | Bias | 90 % coverage | CRPS |
|---|---|---|---|---|
| Last observed value | 16.05 [-2.12 to -0.17] | +3.70 | 87 % | 8.16 |
| NPE, learned prior + between-visit deviation | 17.19 | -1.07 | 87 % | 8.80 |
| NPE + deviation, q fixed at the prior mean (ablation) | 15.15 [-2.75 to -1.29] | +1.97 | 88 % | 7.97 |
| Hybrid: NPE + learned residual correction | 14.55 [-3.54 to -1.73] | +1.53 | 86 % | 7.65 |
| Gradient boosting (trained on MIMIC) | 14.48 [-3.67 to -1.75] | +1.74 | 85 % | 7.67 |
