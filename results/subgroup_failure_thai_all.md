# Subgroup and failure analysis: Thai cohort, all patients

Source rows: `external_validation_thai_v0204_all_rows.csv`; 1218 patients, 1976 held-out visits, all horizons pooled. Cells: RMSE / bias (predicted − observed) / 90 % coverage, in mL/min/1.73 m². Subgroups come from the observed window only. ΔRMSE: mechanistic reference (NPE, q fixed at the trial value + deviation with drift) minus gradient boosting, patient bootstrap (1000 resamples); negative favours the mechanistic model. Subgroups with fewer than 30 patients are not compared, and those with fewer than 10 are suppressed; categories of race, insurance or treatment below 10 are pooled as "Other or unknown" so that no suppressed count can be recovered from the others. The CIs are not adjusted for the number of subgroups: with about 25 comparisons, one or two may exclude zero by chance alone, so a single subgroup difference is a hypothesis, not a finding.

## Subgroups

| Subgroup | Patients | Visits | Mechanistic | Hybrid | Gradient boosting | Covariate LMM | Last value | ΔRMSE mechanistic − GB (95 % CI) |
|---|---|---|---|---|---|---|---|---|
| **Sex** | | | | | | | | |
| Female | 650 | 1056 | 10.76 / +1.44 / 92 % | 10.48 / +1.49 / 91 % | 10.80 / +1.18 / 90 % | 12.57 / +1.78 / 92 % | 11.81 / +4.53 / 95 % | -0.04 (-0.46 to +0.39) |
| Male | 568 | 920 | 9.50 / +0.59 / 94 % | 9.34 / +1.38 / 95 % | 9.29 / +1.24 / 94 % | 10.40 / +0.28 / 97 % | 10.18 / +3.86 / 97 % | +0.20 (-0.26 to +0.66) |
| **Age at index** | | | | | | | | |
| < 65 | 631 | 1019 | 10.68 / +0.48 / 92 % | 10.41 / +0.88 / 93 % | 10.70 / +0.48 / 92 % | 12.68 / +1.56 / 93 % | 11.56 / +4.26 / 95 % | -0.02 (-0.44 to +0.39) |
| ≥ 65 | 587 | 957 | 9.64 / +1.64 / 93 % | 9.46 / +2.03 / 93 % | 9.48 / +1.98 / 92 % | 10.35 / +0.58 / 96 % | 10.54 / +4.17 / 97 % | +0.16 (-0.29 to +0.62) |
| **Last observed eGFR** | | | | | | | | |
| ≥ 60 | 673 | 1086 | 11.04 / +0.30 / 91 % | 10.57 / +0.43 / 93 % | 10.64 / -0.11 / 94 % | 12.96 / +3.34 / 93 % | 12.26 / +5.15 / 94 % | +0.40 (-0.02 to +0.82) |
| 45–60 | 195 | 316 | 10.60 / +0.21 / 91 % | 10.59 / +1.81 / 92 % | 10.57 / +2.17 / 91 % | 11.08 / -0.42 / 93 % | 11.08 / +3.08 / 95 % | +0.03 (-0.76 to +0.85) |
| 30–45 | 185 | 311 | 8.83 / +2.21 / 95 % | 8.48 / +2.08 / 92 % | 8.73 / +1.76 / 88 % | 9.44 / -1.22 / 98 % | 9.34 / +2.95 / 99 % | +0.10 (-0.44 to +0.68) |
| < 30 | 165 | 263 | 7.06 / +3.75 / 98 % | 8.04 / +4.39 / 96 % | 8.85 / +4.87 / 92 % | 8.15 / -3.69 / 98 % | 7.12 / +3.22 / 100 % | -1.80 (-2.69 to -0.98) |
| **Observed slope in the window** | | | | | | | | |
| Falling > 3 /y | 399 | 582 | 11.46 / +0.39 / 92 % | 11.48 / +3.23 / 92 % | 11.82 / +3.62 / 91 % | 12.67 / -4.38 / 92 % | 11.58 / +2.54 / 94 % | -0.36 (-1.12 to +0.46) |
| −3 to +3 /y | 521 | 869 | 8.94 / +2.79 / 94 % | 8.59 / +1.76 / 94 % | 8.61 / +1.24 / 93 % | 8.66 / +1.03 / 98 % | 10.02 / +4.32 / 97 % | +0.33 (+0.07 to +0.56) |
| Rising > 3 /y | 298 | 525 | 10.63 / -1.11 / 91 % | 10.27 / -1.08 / 93 % | 10.41 / -1.51 / 93 % | 14.32 / +7.24 / 92 % | 12.12 / +5.90 / 95 % | +0.22 (-0.10 to +0.55) |
| **Variability in the window (residual SD)** | | | | | | | | |
| Low (< 2.9) | 406 | 649 | 8.33 / +2.66 / 96 % | 8.38 / +2.40 / 94 % | 8.47 / +2.16 / 93 % | 8.45 / +0.07 / 98 % | 8.75 / +4.13 / 98 % | -0.14 (-0.70 to +0.41) |
| Middle | 406 | 662 | 9.87 / +0.81 / 93 % | 9.73 / +1.23 / 93 % | 9.97 / +1.10 / 91 % | 10.87 / +1.47 / 95 % | 10.59 / +3.96 / 97 % | -0.10 (-0.58 to +0.41) |
| High (≥ 5.2) | 406 | 665 | 11.99 / -0.30 / 90 % | 11.50 / +0.69 / 93 % | 11.64 / +0.38 / 92 % | 14.60 / +1.69 / 90 % | 13.35 / +4.55 / 92 % | +0.35 (-0.21 to +0.82) |
| **Visits in the window** | | | | | | | | |
| 3–4 | 99 | 151 | 10.44 / +0.16 / 95 % | 10.66 / +0.71 / 95 % | 10.75 / +0.29 / 93 % | 11.74 / +0.80 / 95 % | 12.01 / +4.02 / 95 % | -0.30 (-1.77 to +1.10) |
| 5–7 | 615 | 963 | 9.97 / +0.45 / 93 % | 9.74 / +0.87 / 94 % | 9.79 / +0.55 / 93 % | 11.97 / +1.84 / 94 % | 11.30 / +4.23 / 96 % | +0.18 (-0.21 to +0.55) |
| ≥ 8 | 504 | 862 | 10.39 / +1.86 / 92 % | 10.08 / +2.19 / 92 % | 10.38 / +2.11 / 91 % | 11.17 / +0.29 / 95 % | 10.66 / +4.23 / 96 % | +0.01 (-0.47 to +0.52) |
| **Albuminuria category (recorded)** | | | | | | | | |
| A1 | 1135 | 1891 | 10.18 / +1.05 / 93 % | 9.99 / +1.35 / 93 % | 10.20 / +1.17 / 92 % | 11.69 / +1.19 / 94 % | 11.17 / +4.27 / 96 % | -0.02 (-0.33 to +0.27) |
| A2 | 52 | 54 | 9.59 / -0.70 / 94 % | 7.89 / +2.21 / 98 % | 7.16 / +1.79 / 98 % | 9.38 / -2.68 / 94 % | 7.50 / +2.07 / 100 % | +2.43 (+0.84 to +4.16) |
| A3 | 31 | 31 | 11.84 / +4.03 / 84 % | 11.31 / +5.51 / 94 % | 10.11 / +2.88 / 97 % | 10.25 / +1.12 / 94 % | 10.49 / +4.77 / 97 % | +1.73 (-0.57 to +4.04) |
| **SGLT2 inhibitor at baseline** | | | | | | | | |
| No | 1042 | 1690 | 9.91 / +1.04 / 93 % | 9.68 / +1.37 / 94 % | 9.90 / +1.15 / 92 % | 11.24 / +0.91 / 95 % | 10.78 / +4.03 / 96 % | +0.01 (-0.31 to +0.28) |
| Yes | 176 | 286 | 11.73 / +1.06 / 92 % | 11.50 / +1.83 / 91 % | 11.36 / +1.58 / 93 % | 13.58 / +2.09 / 92 % | 12.72 / +5.30 / 93 % | +0.37 (-0.49 to +1.33) |
| **RAAS inhibitor at baseline** | | | | | | | | |
| Yes | 815 | 1333 | 10.83 / +1.54 / 92 % | 10.58 / +2.00 / 92 % | 10.75 / +1.85 / 91 % | 12.19 / +1.55 / 94 % | 11.75 / +4.93 / 95 % | +0.08 (-0.29 to +0.46) |
| No | 403 | 643 | 8.73 / +0.01 / 95 % | 8.54 / +0.26 / 96 % | 8.69 / -0.11 / 94 % | 10.31 / +0.12 / 96 % | 9.53 / +2.72 / 97 % | +0.03 (-0.49 to +0.53) |
| **Diabetes** | | | | | | | | |
| No | 681 | 1125 | 9.77 / +0.80 / 94 % | 9.45 / +1.07 / 94 % | 9.65 / +0.73 / 93 % | 11.64 / +1.54 / 94 % | 10.93 / +3.98 / 96 % | +0.12 (-0.30 to +0.53) |
| Yes | 537 | 851 | 10.73 / +1.37 / 92 % | 10.61 / +1.92 / 92 % | 10.72 / +1.85 / 91 % | 11.57 / +0.49 / 94 % | 11.27 / +4.53 / 96 % | +0.00 (-0.46 to +0.40) |

## Failure analysis

Failures: the 10 % of held-out visits with the largest absolute error of the mechanistic reference within each horizon (199 of 1976 visits; error ≥ 14.2 mL/min/1.73 m²).

- Direction: the forecast was **too high** (observed eGFR fell more than predicted) in 55 % of failures and too low in 45 %.
- Observed change from the last observed eGFR at failure visits: median -19 %; a fall ≥ 40 % in 21 % and a rise ≥ 40 % in 5 % (all visits: 6 % and 1 %).
- Inside the 90 % interval despite the large error: 31 % of failures.

| Feature (median) | Failures | Other visits |
|---|---|---|
| Last observed eGFR | 73.7 | 63.5 |
| Slope in the window (/y) | -0.98 | -0.37 |
| Residual SD in the window | 5.3 | 3.8 |
| Visits in the window | 7 | 7 |
| Age at index | 61.1 | 64.5 |
| Female (share) | 64 % | 52 % |

Shared failures: of the reference's failure visits, the share that are also in the top 10 % of each other method (by chance: 10 %):

| Method | Shared | Method's own RMSE on the reference's failures |
|---|---|---|
| Hybrid: NPE + learned residual correction | 74 % | 22.2 |
| Gradient boosting (trained on MIMIC) | 69 % | 22.1 |
| Covariate mixed model (Gregorich 2023 style) | 60 % | 24.0 |
| Last observed value | 58 % | 22.7 |
