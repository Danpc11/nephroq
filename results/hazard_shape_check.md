# Hazard-shape check

MIMIC-IV: 2000 randomly chosen TRAINING patients of the temporal split (grid posterior, empirical-Bayes log-normal prior on the injury rate, held-out visits at ~1, ~3 and ~5 years). Trials: progression scale refitted on CREDENCE's placebo arm for each shape, placebo slopes predicted (mL/min/1.73 m² per year; published CREDENCE -4.59, DAPA-CKD (T2D subgroup) -3.84, EMPA-KIDNEY -2.75).

| Shape | Window log-lik / patient | RMSE | Bias | Bias 3–5 y by last eGFR (<45, 45-60, 60-75, 75-90, >90) | CREDENCE placebo | DAPA-CKD (T2D subgroup) placebo | EMPA-KIDNEY placebo |
|---|---|---|---|---|---|---|---|
| trial calibration (q 1.52, S_SAT 3.5) | -17.401 | 15.87 | -2.46 | -4.6 / -6.3 / -6.3 / -4.1 / +2.4 | -4.59 | -3.65 | -2.77 |
| q 0.8 | -17.475 | 15.03 | -1.20 | -0.7 / -3.4 / -4.6 / -3.2 / +2.3 | -4.59 | -3.44 | -2.42 |
| q 1 | -17.457 | 15.17 | -1.52 | -1.7 / -4.1 / -5.0 / -3.5 / +2.3 | -4.59 | -3.48 | -2.49 |
| q 2 | -17.350 | 16.92 | -3.24 | -6.7 / -8.5 / -7.4 / -4.6 / +2.6 | -4.59 | -3.90 | -3.16 |
| s_sat 1.5 | -17.471 | 15.06 | -1.27 | -0.8 / -3.6 / -4.8 / -3.3 / +2.3 | -4.59 | -3.44 | -2.42 |
| s_sat 2 | -17.445 | 15.27 | -1.70 | -2.0 / -4.5 / -5.3 / -3.6 / +2.3 | -4.59 | -3.49 | -2.51 |
| s_sat 5 | -17.382 | 16.33 | -2.84 | -6.0 / -7.4 / -6.7 / -4.2 / +2.5 | -4.59 | -3.77 | -2.96 |
| beta 0 | -17.405 | 15.65 | -2.21 | -4.0 / -5.9 / -5.9 / -3.8 / +2.5 | -4.59 | -3.65 | -2.77 |
| q 1, s_sat 2 | -17.481 | 15.00 | -1.11 | -0.5 / -3.2 / -4.5 / -3.2 / +2.3 | -4.59 | -3.43 | -2.40 |
| k0 0.006 | -17.410 | 15.83 | -2.70 | -4.6 / -6.4 / -6.5 / -4.5 / +1.7 | -4.59 | -3.64 | -2.78 |
