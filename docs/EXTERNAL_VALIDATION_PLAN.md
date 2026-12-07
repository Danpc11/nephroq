# External validation on a Thai outpatient CKD cohort: analysis plan

Written and committed **before** any NephroQ forecast was computed on this cohort. Only the
cohort's structure (columns, coding, number of patients and creatinine values, follow-up
length) was inspected beforehand. Any deviation from this plan will be reported as such.

## Data

- Source: Anumas S, Rattanapanop P, Pattharanitima P. *Predictors of rapid eGFR decline in early
  to moderate chronic kidney disease (stages G1–G4): insights from a real-world Thai cohort
  incorporating KDIGO 2024 guidelines.* Renal Failure 2025;47:2593732,
  https://doi.org/10.1080/0886022X.2025.2593732. Thammasat University Hospital, CKD stages G1–G4,
  January 2018 – December 2022, 2 157 patients.
- Files: https://github.com/CKDprogression/Predictors-of-Rapid-eGFR-Decline-in-CKD, commit
  `2983841d002cbae9f55b18b51f7b2ac5da851ecd`; `baseline and lab data.csv` (sha256 `35093b89…`)
  and `longitudinal_creatinine.csv` (sha256 `596224db…`; 43 916 serum creatinine values with
  day since inclusion). The repository has no licence file: the data are used for research,
  cited, and not redistributed; only aggregate results enter this repository.
- Coding (from the paper): `gender` 1 = male, 2 = female; `albuminuria` 0/1/2 = KDIGO A1/A2/A3;
  creatinine enzymatic, IDMS-traceable; `dm` = diabetes mellitus.

## Population

- **Primary:** patients with `dm == 1` (923). **Sensitivity:** all 2 157 patients.
- Same eligibility rules as on MIMIC-IV (`build_patients`): index confirmed within the observed
  window, ≥ 3 visits (90-day medians) spanning ≥ 0.75 years in the first 2 years, first eGFR
  20–110, ≥ 1 held-out visit in a scoring horizon. Follow-up ends before 5 years, so the 5-year
  horizon is expected to be empty; results are reported for 1 and 3 years and pooled.

## Variables

- eGFR: CKD-EPI 2021 (race-free) from creatinine, age at inclusion + time, and sex, the same
  equation as the MIMIC-IV loader.
- Age, sex, systolic pressure: baseline values.
- UACR (primary): category mapped to a representative value, A1 → 10, A2 → 95, A3 → 600 mg/g.
  **Sensitivity:** UACR treated as missing and imputed with the MIMIC-IV training median.
- HbA1c: not recorded; imputed with the MIMIC-IV training median (as for MIMIC patients without
  it).
- Treatments (RAASi, SGLT2i, GLP-1RA, statins) are not used by any method, as on MIMIC-IV.

## Models

Every component is learned on the 8 662 MIMIC-IV training patients of the v0.20.2 temporal split
and **frozen**: noise model, population prior, the three posterior networks, between-visit
deviation and level-dependent drift, gradient boosting, hybrid, MLP, both mixed models. Nothing is
refitted, recalibrated or tuned on the Thai cohort.

## Outcomes and comparisons

- Per method and horizon: RMSE, MAE, bias, 90 % interval coverage, CRPS, AUC for eGFR < 30,
  Gregorich metrics (R², calibration slope, C), and the composite event (≥ 40 % fall from the last
  observed eGFR, or < 15) with AUC, Brier score and the 4-variable KFRE as comparator.
- Patient-bootstrap 95 % CIs (1 000 resamples) of differences against two references: the
  mechanistic reference (`npe_qpool_drift`, q pooled + deviation with drift) and gradient
  boosting.

## Pre-specified questions

1. **Calibration transports:** 90 % coverage of the mechanistic reference is ≥ 80 % pooled.
2. **Transportability gap:** on MIMIC-IV the mechanistic reference trailed gradient boosting by
   ΔRMSE +0.62 to +1.82. We report the same difference here; the hypothesis is that the gap
   shrinks (point estimate below +0.62) because the mechanistic model carries less
   site-specific structure. This is exploratory, not a confirmatory test.
3. **Against the published equation:** ΔAUC of the mechanistic reference vs KFRE for the
   composite event among visits with last eGFR < 60.

All three are reported whatever their outcome.

## Eligibility (computed before any forecast)

Patients with diabetes: 923 → 537 eligible (excluded: index not confirmed 77, too few early
visits 28, no held-out visit 188, first eGFR outside 20–110 93); 530 held-out visits at 1 year
and 321 at 3 years. All patients: 2 157 → 1 218 eligible.
