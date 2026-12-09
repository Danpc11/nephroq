# Subgroup and failure analysis: MIMIC-IV temporal test set

Source rows: `mimic_patient_validation_v0204_rows.csv`; 855 patients, 1254 held-out visits, all horizons pooled. Cells: RMSE / bias (predicted − observed) / 90 % coverage, in mL/min/1.73 m². Subgroups come from the observed window only. ΔRMSE: mechanistic reference (NPE, q fixed at the trial value + deviation with drift) minus gradient boosting, patient bootstrap (1000 resamples); negative favours the mechanistic model. Subgroups with fewer than 30 patients are not compared, and those with fewer than 10 are suppressed; categories of race, insurance or treatment below 10 are pooled as "Other or unknown" so that no suppressed count can be recovered from the others. The CIs are not adjusted for the number of subgroups: with about 25 comparisons, one or two may exclude zero by chance alone, so a single subgroup difference is a hypothesis, not a finding.

## Subgroups

| Subgroup | Patients | Visits | Mechanistic | Hybrid | Gradient boosting | Covariate LMM | Last value | ΔRMSE mechanistic − GB (95 % CI) |
|---|---|---|---|---|---|---|---|---|
| **Sex** | | | | | | | | |
| Female | 390 | 577 | 15.60 / +1.26 / 84 % | 14.99 / +2.26 / 87 % | 14.64 / +2.07 / 86 % | 16.83 / -0.26 / 84 % | 16.50 / +4.20 / 86 % | +0.96 (+0.23 to +1.72) |
| Male | 465 | 677 | 14.66 / +0.27 / 86 % | 14.07 / +1.37 / 89 % | 14.34 / +1.46 / 88 % | 16.46 / -1.06 / 87 % | 15.66 / +3.28 / 87 % | +0.32 (-0.34 to +0.92) |
| **Age at index** | | | | | | | | |
| < 65 | 356 | 539 | 16.91 / +1.07 / 81 % | 16.60 / +2.09 / 85 % | 16.65 / +2.06 / 85 % | 19.19 / +0.17 / 81 % | 18.37 / +4.87 / 83 % | +0.27 (-0.41 to +0.98) |
| ≥ 65 | 499 | 715 | 13.57 / +0.47 / 88 % | 12.68 / +1.54 / 90 % | 12.60 / +1.49 / 89 % | 14.41 / -1.34 / 89 % | 14.05 / +2.82 / 90 % | +0.97 (+0.29 to +1.62) |
| **Last observed eGFR** | | | | | | | | |
| ≥ 60 | 532 | 803 | 15.69 / +1.13 / 83 % | 15.05 / +1.97 / 88 % | 15.04 / +1.90 / 87 % | 16.81 / +1.81 / 85 % | 16.81 / +5.42 / 86 % | +0.64 (+0.03 to +1.23) |
| 45–60 | 137 | 198 | 15.55 / -0.65 / 84 % | 15.03 / +2.48 / 85 % | 15.24 / +2.61 / 86 % | 18.35 / -4.12 / 82 % | 16.57 / +1.43 / 83 % | +0.31 (-1.17 to +1.69) |
| 30–45 | 103 | 147 | 14.57 / -0.53 / 90 % | 13.48 / +0.08 / 91 % | 13.03 / +0.09 / 88 % | 15.51 / -5.61 / 90 % | 14.12 / -0.67 / 90 % | +1.55 (+0.08 to +3.28) |
| < 30 | 83 | 106 | 9.29 / +2.04 / 95 % | 9.85 / +1.32 / 91 % | 9.80 / +1.18 / 90 % | 13.09 / -6.40 / 91 % | 10.84 / +0.94 / 94 % | -0.51 (-2.16 to +0.91) |
| **Albuminuria (UACR, mg/g)** | | | | | | | | |
| A1 < 30 | 52 | 78 | 12.89 / -0.77 / 90 % | 11.35 / +1.27 / 91 % | 10.69 / +0.86 / 92 % | 15.78 / -1.46 / 87 % | 13.85 / +3.56 / 90 % | +2.19 (+0.95 to +3.50) |
| A2 30–300 | 55 | 86 | 12.82 / -0.29 / 90 % | 11.12 / +0.73 / 95 % | 11.70 / +0.07 / 92 % | 14.95 / +0.11 / 92 % | 12.59 / +4.70 / 93 % | +1.13 (-0.76 to +3.53) |
| A3 > 300 | 26 | 37 | 16.07 / +3.95 / 73 % | 14.59 / +1.26 / 81 % | 13.41 / +2.52 / 92 % | 15.97 / -1.27 / 76 % | 16.13 / +6.38 / 84 % | — (< 30 patients) |
| Not measured | 722 | 1053 | 15.38 / +0.81 / 85 % | 14.94 / +1.92 / 87 % | 14.96 / +1.91 / 86 % | 16.85 / -0.68 / 85 % | 16.44 / +3.53 / 86 % | +0.43 (-0.10 to +0.95) |
| **HbA1c (%)** | | | | | | | | |
| < 7 | 234 | 349 | 14.16 / -0.12 / 88 % | 13.73 / +1.64 / 91 % | 13.84 / +1.62 / 88 % | 15.31 / -1.33 / 89 % | 14.40 / +2.88 / 91 % | +0.32 (-0.49 to +1.12) |
| 7–9 | 137 | 218 | 14.12 / -0.75 / 88 % | 13.59 / +0.10 / 89 % | 13.61 / +0.54 / 88 % | 15.97 / -0.70 / 91 % | 15.25 / +3.88 / 89 % | +0.51 (-1.03 to +1.91) |
| ≥ 9 | 83 | 113 | 18.90 / +3.13 / 78 % | 17.75 / +3.69 / 81 % | 17.34 / +3.13 / 84 % | 20.53 / +2.26 / 79 % | 20.85 / +6.72 / 80 % | +1.56 (-0.54 to +3.68) |
| Not measured | 401 | 574 | 15.16 / +1.34 / 84 % | 14.57 / +2.12 / 87 % | 14.56 / +1.99 / 87 % | 16.80 / -0.88 / 83 % | 16.21 / +3.53 / 85 % | +0.61 (-0.00 to +1.26) |
| **Observed slope in the window** | | | | | | | | |
| Falling > 3 /y | 431 | 623 | 15.46 / -1.23 / 85 % | 14.47 / +2.02 / 89 % | 14.29 / +2.22 / 89 % | 16.75 / -5.94 / 83 % | 15.14 / +0.98 / 85 % | +1.17 (+0.31 to +2.01) |
| −3 to +3 /y | 283 | 430 | 13.98 / +2.14 / 87 % | 13.61 / +0.45 / 88 % | 13.75 / +0.13 / 87 % | 14.26 / +1.26 / 91 % | 15.14 / +4.17 / 90 % | +0.23 (-0.15 to +0.62) |
| Rising > 3 /y | 141 | 201 | 16.21 / +3.78 / 79 % | 16.31 / +3.85 / 85 % | 16.43 / +3.68 / 83 % | 20.53 / +11.41 / 82 % | 20.16 / +11.12 / 84 % | -0.23 (-1.06 to +0.57) |
| **Variability in the window (residual SD)** | | | | | | | | |
| Low (< 3.5) | 285 | 423 | 14.59 / +0.99 / 87 % | 13.59 / +1.13 / 89 % | 13.74 / +1.23 / 88 % | 15.96 / -0.08 / 90 % | 15.48 / +4.01 / 91 % | +0.85 (+0.14 to +1.57) |
| Middle | 285 | 420 | 13.93 / +0.67 / 86 % | 13.65 / +2.46 / 87 % | 13.52 / +2.49 / 88 % | 14.67 / -0.01 / 89 % | 14.85 / +4.36 / 89 % | +0.41 (-0.54 to +1.29) |
| High (≥ 6.8) | 285 | 411 | 16.68 / +0.52 / 81 % | 16.14 / +1.74 / 88 % | 16.08 / +1.50 / 86 % | 19.03 / -2.02 / 78 % | 17.72 / +2.70 / 80 % | +0.60 (-0.28 to +1.59) |
| **Visits in the window** | | | | | | | | |
| 3–4 | 337 | 482 | 14.78 / +0.53 / 86 % | 14.34 / +2.19 / 88 % | 14.26 / +2.31 / 88 % | 16.89 / -0.79 / 88 % | 16.80 / +4.04 / 85 % | +0.52 (-0.29 to +1.33) |
| 5–7 | 395 | 600 | 15.06 / +0.57 / 85 % | 14.04 / +1.16 / 88 % | 14.05 / +1.16 / 87 % | 16.17 / -0.69 / 85 % | 15.10 / +3.17 / 87 % | +1.02 (+0.35 to +1.63) |
| ≥ 8 | 123 | 172 | 16.07 / +1.85 / 83 % | 16.39 / +2.78 / 88 % | 16.43 / +2.16 / 88 % | 17.48 / -0.42 / 83 % | 17.09 / +4.60 / 88 % | -0.36 (-1.62 to +0.83) |
| **Race (most frequent recorded)** | | | | | | | | |
| White | 487 | 708 | 15.53 / +0.72 / 84 % | 14.75 / +1.71 / 88 % | 14.92 / +1.84 / 86 % | 17.72 / -0.44 / 85 % | 16.73 / +3.58 / 87 % | +0.61 (+0.03 to +1.20) |
| Black | 155 | 228 | 16.18 / -0.18 / 83 % | 15.83 / +1.52 / 85 % | 15.48 / +1.00 / 86 % | 17.01 / -1.85 / 84 % | 16.74 / +2.61 / 81 % | +0.69 (-0.71 to +2.13) |
| Hispanic/Latino | 81 | 117 | 13.54 / +2.31 / 86 % | 13.51 / +3.35 / 88 % | 13.19 / +2.78 / 85 % | 13.58 / +1.65 / 87 % | 15.52 / +6.61 / 89 % | +0.35 (-0.79 to +1.38) |
| Asian | 68 | 104 | 12.87 / +0.41 / 87 % | 12.27 / +0.89 / 91 % | 12.04 / +1.20 / 93 % | 13.55 / -0.40 / 90 % | 12.94 / +4.30 / 91 % | +0.83 (-1.09 to +2.47) |
| Other or unknown | 64 | 97 | 13.13 / +1.40 / 92 % | 12.57 / +1.92 / 93 % | 12.48 / +2.04 / 94 % | 13.64 / -2.89 / 89 % | 12.56 / +2.98 / 91 % | +0.65 (-1.49 to +2.87) |
| **Insurance (most frequent)** | | | | | | | | |
| Medicare | 468 | 688 | 14.21 / +1.76 / 86 % | 13.79 / +2.66 / 89 % | 13.83 / +2.48 / 88 % | 15.38 / +0.19 / 87 % | 15.67 / +4.25 / 87 % | +0.38 (-0.24 to +0.96) |
| Medicaid | 196 | 290 | 17.25 / -0.39 / 83 % | 16.65 / +1.23 / 86 % | 16.31 / +1.13 / 84 % | 18.47 / -1.35 / 84 % | 17.11 / +3.16 / 86 % | +0.95 (-0.20 to +2.16) |
| Private | 179 | 262 | 14.89 / -0.26 / 85 % | 13.85 / +0.57 / 89 % | 14.08 / +1.00 / 90 % | 17.64 / -1.76 / 83 % | 15.84 / +3.54 / 87 % | +0.81 (-0.31 to +1.94) |
| Other or unknown | 12 | 14 | 13.35 / -8.22 / 86 % | 12.24 / -7.93 / 86 % | 12.65 / -8.35 / 86 % | 16.58 / -10.44 / 86 % | 15.79 / -9.43 / 79 % | — (< 30 patients) |

## Failure analysis

Failures: the 10 % of held-out visits with the largest absolute error of the mechanistic reference within each horizon (126 of 1254 visits; error ≥ 21.4 mL/min/1.73 m²).

- Direction: the forecast was **too high** (observed eGFR fell more than predicted) in 59 % of failures and too low in 41 %.
- Observed change from the last observed eGFR at failure visits: median -29 %; a fall ≥ 40 % in 36 % and a rise ≥ 40 % in 13 % (all visits: 7 % and 4 %).
- Inside the 90 % interval despite the large error: 6 % of failures.

| Feature (median) | Failures | Other visits |
|---|---|---|
| Last observed eGFR | 71.1 | 71.7 |
| Slope in the window (/y) | -5.71 | -2.90 |
| Residual SD in the window | 5.9 | 4.8 |
| Visits in the window | 5 | 5 |
| Age at index | 62.0 | 67.0 |
| Female (share) | 52 % | 45 % |

Shared failures: of the reference's failure visits, the share that are also in the top 10 % of each other method (by chance: 10 %):

| Method | Shared | Method's own RMSE on the reference's failures |
|---|---|---|
| Hybrid: NPE + learned residual correction | 71 % | 32.8 |
| Gradient boosting (trained on MIMIC) | 71 % | 32.4 |
| Covariate mixed model (Gregorich 2023 style) | 68 % | 37.1 |
| Last observed value | 64 % | 35.2 |
