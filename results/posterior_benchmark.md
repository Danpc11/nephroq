# Per-patient inference benchmark

300 held-out virtual patients drawn from the NPE prior (q ~ U(0.8, 3.5); injury rate ~ log-U(0.02, 6); true baseline eGFR ~ U(20, 110)); 2-9 visits over 0.5-8 years; measurement noise SD 6 mL/min/1.73 m2. Target: latent eGFR 5 years after the last visit.

## Forecast

| Method | RMSE | 90% interval coverage | 90% interval width | CRPS | ms / patient |
|---|---|---|---|---|---|
| Population parameters | 27.33 | — | — | — | — |
| MLP ensemble (current app) | 12.44 | 30% | 7.60 | 7.55 | 2.56 |
| Least squares, rate only | 11.67 | — | — | — | 4.99 |
| Least squares, rate + eGFR0 | 10.98 | — | — | — | 185.82 |
| **NPE (posterior predictive)** | 9.44 | 90% | 22.97 | 4.02 | 53.13 |
| NPE with q fixed (ablation) | 10.50 | 83% | 23.84 | 5.00 | — |
| Exact posterior (grid reference) | 9.69 | 90% | 23.49 | 4.11 | 959.14 |

## Parameters (posterior of the NPE vs the exact grid posterior)

| Parameter | Prior SD | NPE: RMSE of posterior mean | Exact: RMSE | NPE: contraction | Exact: contraction | NPE 90% coverage | SBC p (NPE) | SBC p (exact) |
|---|---|---|---|---|---|---|---|---|
| q | 0.779 | 0.716 | 0.711 | 0.12 | 0.04 | 90% | 0.55 | 0.62 |
| log_scale | 1.647 | 0.911 | 0.916 | 0.68 | 0.66 | 90% | 0.09 | 0.01 |
| egfr0 | 25.981 | 4.152 | 4.145 | 0.98 | 0.98 | 86% | 0.18 | 0.94 |

Contraction = 1 − (mean posterior variance / prior variance): 0 means the data teach nothing about the parameter, 1 means it is pinned down. SBC p is a chi-square test of uniform simulation-based-calibration ranks (10 bins); p > 0.05 is consistent with a calibrated posterior.
