# Subgroup and failure analysis: Thai cohort, patients with diabetes

Source rows: `external_validation_thai_v0204_rows.csv`; 537 patients, 851 held-out visits, all horizons pooled. Cells: RMSE / bias (predicted − observed) / 90 % coverage, in mL/min/1.73 m². Subgroups come from the observed window only. ΔRMSE: mechanistic reference (NPE, q fixed at the trial value + deviation with drift) minus gradient boosting, patient bootstrap (1000 resamples); negative favours the mechanistic model. Subgroups with fewer than 30 patients are not compared, and those with fewer than 10 are suppressed; categories of race, insurance or treatment below 10 are pooled as "Other or unknown" so that no suppressed count can be recovered from the others. The CIs are not adjusted for the number of subgroups: with about 25 comparisons, one or two may exclude zero by chance alone, so a single subgroup difference is a hypothesis, not a finding.

## Subgroups

| Subgroup | Patients | Visits | Mechanistic | Hybrid | Gradient boosting | Covariate LMM | Last value | ΔRMSE mechanistic − GB (95 % CI) |
|---|---|---|---|---|---|---|---|---|
| **Sex** | | | | | | | | |
| Female | 261 | 414 | 10.94 / +1.72 / 92 % | 10.78 / +2.03 / 91 % | 11.14 / +2.09 / 89 % | 12.07 / +0.53 / 93 % | 11.60 / +4.69 / 95 % | -0.20 (-0.88 to +0.39) |
| Male | 276 | 437 | 10.51 / +1.03 / 93 % | 10.43 / +1.78 / 94 % | 10.31 / +1.62 / 92 % | 11.06 / +0.45 / 95 % | 10.95 / +4.37 / 96 % | +0.20 (-0.43 to +0.79) |
| **Age at index** | | | | | | | | |
| < 65 | 252 | 394 | 11.25 / +0.55 / 92 % | 10.92 / +1.31 / 92 % | 11.11 / +1.02 / 92 % | 12.07 / +0.22 / 94 % | 11.21 / +4.24 / 96 % | +0.13 (-0.58 to +0.77) |
| ≥ 65 | 285 | 457 | 10.25 / +2.06 / 92 % | 10.32 / +2.41 / 92 % | 10.38 / +2.56 / 89 % | 11.11 / +0.71 / 95 % | 11.33 / +4.78 / 96 % | -0.13 (-0.76 to +0.49) |
| **Last observed eGFR** | | | | | | | | |
| ≥ 60 | 278 | 433 | 11.61 / +0.63 / 90 % | 11.39 / +1.13 / 92 % | 11.20 / +0.63 / 93 % | 12.45 / +3.02 / 93 % | 12.45 / +6.00 / 95 % | +0.40 (-0.22 to +1.02) |
| 45–60 | 74 | 115 | 12.64 / +1.09 / 87 % | 12.78 / +2.49 / 89 % | 12.95 / +3.15 / 87 % | 12.15 / -0.44 / 92 % | 12.56 / +3.39 / 91 % | -0.31 (-1.53 to +1.05) |
| 30–45 | 100 | 169 | 9.35 / +1.98 / 95 % | 8.75 / +1.89 / 92 % | 9.00 / +1.65 / 88 % | 10.60 / -1.53 / 98 % | 9.73 / +2.72 / 98 % | +0.35 (-0.45 to +1.33) |
| < 30 | 85 | 134 | 6.90 / +3.20 / 99 % | 7.64 / +3.88 / 96 % | 8.87 / +4.92 / 90 % | 8.94 / -4.35 / 98 % | 7.16 / +3.02 / 100 % | -1.98 (-3.15 to -0.83) |
| **Observed slope in the window** | | | | | | | | |
| Falling > 3 /y | 210 | 298 | 11.78 / +0.43 / 92 % | 11.85 / +3.39 / 92 % | 12.26 / +4.09 / 89 % | 13.21 / -4.32 / 92 % | 11.82 / +2.95 / 94 % | -0.48 (-1.50 to +0.58) |
| −3 to +3 /y | 211 | 354 | 9.35 / +3.51 / 94 % | 8.98 / +2.43 / 93 % | 9.04 / +1.94 / 91 % | 8.69 / +1.24 / 98 % | 10.33 / +5.03 / 98 % | +0.31 (-0.06 to +0.64) |
| Rising > 3 /y | 116 | 199 | 11.34 / -1.07 / 90 % | 11.27 / -1.27 / 91 % | 11.01 / -1.67 / 92 % | 13.28 / +6.35 / 92 % | 12.01 / +6.01 / 94 % | +0.32 (-0.23 to +0.85) |
| **Variability in the window (residual SD)** | | | | | | | | |
| Low (< 3.0) | 179 | 281 | 8.33 / +2.44 / 96 % | 8.41 / +2.22 / 94 % | 8.60 / +2.32 / 93 % | 8.47 / -0.85 / 99 % | 8.42 / +3.88 / 98 % | -0.27 (-1.05 to +0.51) |
| Middle | 179 | 283 | 10.13 / +2.01 / 92 % | 10.53 / +2.76 / 91 % | 10.77 / +2.78 / 88 % | 10.84 / +2.13 / 95 % | 11.25 / +4.81 / 97 % | -0.64 (-1.32 to -0.05) |
| High (≥ 5.4) | 179 | 287 | 13.11 / -0.33 / 89 % | 12.44 / +0.73 / 92 % | 12.42 / +0.47 / 90 % | 14.50 / +0.18 / 90 % | 13.51 / +4.89 / 92 % | +0.69 (-0.14 to +1.50) |
| **Visits in the window** | | | | | | | | |
| 3–4 | 38 | 55 | 11.56 / +0.18 / 95 % | 12.03 / +1.22 / 93 % | 11.56 / +1.27 / 93 % | 10.57 / +0.87 / 98 % | 11.68 / +4.67 / 95 % | -0.00 (-2.05 to +2.25) |
| 5–7 | 271 | 409 | 10.64 / +0.99 / 92 % | 10.47 / +1.57 / 93 % | 10.52 / +1.25 / 91 % | 11.81 / +1.30 / 95 % | 11.68 / +4.78 / 96 % | +0.12 (-0.56 to +0.72) |
| ≥ 8 | 228 | 387 | 10.68 / +1.92 / 92 % | 10.53 / +2.35 / 91 % | 10.81 / +2.56 / 89 % | 11.44 / -0.43 / 93 % | 10.77 / +4.25 / 95 % | -0.13 (-0.79 to +0.51) |
| **Albuminuria category (recorded)** | | | | | | | | |
| A1 | 484 | 797 | 10.68 / +1.34 / 92 % | 10.65 / +1.73 / 92 % | 10.84 / +1.75 / 90 % | 11.65 / +0.56 / 94 % | 11.41 / +4.58 / 96 % | -0.16 (-0.60 to +0.27) |
| A2 | 33 | 34 | 10.52 / -0.89 / 91 % | 8.39 / +2.36 / 97 % | 7.60 / +2.22 / 97 % | 10.47 / -2.43 / 91 % | 7.84 / +2.55 / 100 % | +2.92 (+0.92 to +5.02) |
| A3 | 20 | 20 | 12.54 / +5.91 / 85 % | 12.01 / +7.84 / 95 % | 10.57 / +5.06 / 95 % | 9.98 / +2.69 / 95 % | 10.88 / +5.87 / 90 % | — (< 30 patients) |
| **SGLT2 inhibitor at baseline** | | | | | | | | |
| No | 399 | 627 | 10.68 / +1.46 / 92 % | 10.64 / +1.98 / 92 % | 10.86 / +2.02 / 89 % | 11.23 / -0.00 / 95 % | 11.00 / +4.27 / 96 % | -0.18 (-0.67 to +0.31) |
| Yes | 138 | 224 | 10.84 / +1.08 / 94 % | 10.51 / +1.67 / 94 % | 10.34 / +1.37 / 93 % | 12.46 / +1.86 / 93 % | 12.00 / +5.26 / 94 % | +0.50 (-0.50 to +1.54) |
| **RAAS inhibitor at baseline** | | | | | | | | |
| Yes | 408 | 661 | 11.09 / +1.99 / 92 % | 11.11 / +2.49 / 91 % | 11.20 / +2.44 / 90 % | 11.85 / +1.21 / 94 % | 11.79 / +5.29 / 95 % | -0.11 (-0.65 to +0.39) |
| No | 129 | 190 | 9.33 / -0.82 / 94 % | 8.61 / -0.16 / 96 % | 8.87 / -0.23 / 92 % | 10.52 / -2.04 / 95 % | 9.23 / +1.87 / 97 % | +0.46 (-0.47 to +1.40) |

## Failure analysis

Failures: the 10 % of held-out visits with the largest absolute error of the mechanistic reference within each horizon (86 of 851 visits; error ≥ 14.4 mL/min/1.73 m²).

- Direction: the forecast was **too high** (observed eGFR fell more than predicted) in 60 % of failures and too low in 40 %.
- Observed change from the last observed eGFR at failure visits: median -24 %; a fall ≥ 40 % in 22 % and a rise ≥ 40 % in 8 % (all visits: 7 % and 2 %).
- Inside the 90 % interval despite the large error: 28 % of failures.

| Feature (median) | Failures | Other visits |
|---|---|---|
| Last observed eGFR | 73.7 | 58.6 |
| Slope in the window (/y) | -2.35 | -1.09 |
| Residual SD in the window | 6.0 | 3.9 |
| Visits in the window | 7 | 7 |
| Age at index | 63.1 | 66.4 |
| Female (share) | 52 % | 48 % |

Shared failures: of the reference's failure visits, the share that are also in the top 10 % of each other method (by chance: 10 %):

| Method | Shared | Method's own RMSE on the reference's failures |
|---|---|---|
| Hybrid: NPE + learned residual correction | 76 % | 24.2 |
| Gradient boosting (trained on MIMIC) | 70 % | 23.6 |
| Covariate mixed model (Gregorich 2023 style) | 65 % | 24.5 |
| Last observed value | 63 % | 23.5 |
