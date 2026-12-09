# NephroQ: complete results report (basis for the manuscript)

Version 0.20.4, 2026-12-09. Target journal: *npj Digital Medicine*. This report gathers every
number the manuscript needs, states what each one does and does not support, and lists the
errors found and corrected along the way. The numbers come from the runs in
`results/` (aggregates only; per-patient rows never leave the analysis machine). Wherever a
number appears here and in a figure, the figure's value is the one in
`results/figures/figure_numbers.json`, computed from the same rows.

Units: eGFR in mL/min/1.73 m². **"Mechanistic model" (the mechanistic reference) means
`npe_qtrial_drift`**: the mechanistic model personalised by the neural posterior under the
learned population prior, with the hazard shape q fixed at its trial-calibrated value (1.52)
and the between-visit deviation with level-dependent drift. This reference replaces the
pre-specified `npe_qpool_drift` (q pooled at the empirical-Bayes population mean) after the
seed analysis showed that the empirical-Bayes mean of q is not reproducible (section 9;
Amendment 3 in `docs/EXTERNAL_VALIDATION_PLAN.md`). The pre-specified reference is reported
next to it throughout and its pre-specified answers are kept as registered (section 6).
CI = patient-bootstrap 95 % interval, 1 000 resamples, paired (both methods resampled on the
same patients). Δ = reference minus comparator unless stated otherwise; negative favours the
mechanistic model.

---

## 1. Summary of findings (read this first)

1. **The mechanistic twin reproduces the trials it was not fitted on.** Calibrated on CREDENCE
   (and EMPA-KIDNEY for the saturation ceiling), it predicts DAPA-CKD's acute dip, chronic
   slope difference, total slope difference (1.18 vs published 1.18, 0.79 to 1.56) and UACR
   reduction out of sample. EMPA-KIDNEY's chronic slope difference is over-predicted (1.66 vs
   1.37, 1.16 to 1.59).
2. **On real trajectories it matches gradient boosting externally, trails it internally, and
   beats carrying the last value forward on the development site.**
   - *MIMIC-IV temporal test* (855 patients, 1 254 held-out visits): RMSE 15.10 against
     gradient boosting (GB) 14.48 (Δ +0.62, +0.16 to +1.10) and the hybrid 14.50. It is more
     accurate than the last value (Δ −0.95, −1.62 to −0.34) and the covariate mixed model
     (Δ −1.54, −2.19 to −0.91).
   - *Thai external cohort* (537 patients with diabetes, 851 visits; every component frozen
     from MIMIC-IV): RMSE 10.72 against GB 10.72 (Δ −0.00, −0.46 to +0.41), hybrid 10.60, last
     value 11.27 (Δ −0.55, −1.07 to +0.00), covariate mixed model 11.57 (Δ −0.84, −1.43 to
     −0.19).
3. **It is reproducible across training seeds; the pre-specified variant was not.** Over
   network seeds 0–2 the reference's RMSE ranges 15.10–15.18 (MIMIC-IV) and 10.63–10.72
   (Thai); the pre-specified empirical-Bayes variant ranges 15.54–19.45 and 10.82–13.05,
   because the population mean of q it pools on (1.96, 2.89, 1.94) is set by network noise:
   q is not identifiable from 2 years of routine eGFR (section 9).
4. **Its uncertainty transports.** 90 % interval coverage is 85 % on MIMIC-IV and 92 % on the
   Thai cohort, against 62 % / 68 % for the neural network (MLP) that the app used before and
   79 % on the Thai cohort for the posterior without the learned between-visit deviation. Its
   bias is small (+0.73 and +1.36), whereas the last value overestimates by +3.70 and +4.53
   (eGFR falls on average, and the last value cannot).
5. **The gap to gradient boosting is site-specific.** It is +0.62 on the cohort GB was trained
   on and −0.00 on an external one.
6. **Against the Kidney Failure Risk Equation the composite-event discrimination is equal, not
   better.** Within each horizon ΔAUC versus the 4-variable KFRE for the composite (≥ 40 %
   fall or < 15), last eGFR < 60: Thai +0.005 (−0.020 to +0.025) at 1 year and −0.027 (−0.097
   to +0.044) at 3 years; MIMIC-IV +0.063 (+0.002 to +0.128) and +0.001 (−0.096 to +0.110).
7. **Where it helps and where it fails.** On the Thai cohort it is more accurate than GB in
   patients whose last eGFR is < 30 (Δ −1.98, −3.15 to −0.83); on MIMIC-IV the same subgroup
   points the same way without reaching significance (−0.51, −2.16 to +0.91), and the model
   trails GB in most other MIMIC-IV subgroups. The largest errors (top 10 %) are mostly visits
   where eGFR fell or rose by ≥ 40 %, and 58–76 % of them are also among the largest errors of
   every other method: they are unpredictable changes in the data, not a defect specific to
   the mechanistic model. Coverage falls to 78–83 % in MIMIC-IV patients with HbA1c ≥ 9 %,
   Black patients and Medicaid patients (all methods under-cover there).
8. **Clinical utility: useful, and as useful as the alternatives.** In decision-curve
   analysis of the composite event its net benefit exceeds treating everyone or no one from
   10 % to 30 % threshold risk at 1 year in both cohorts (Thai, 10 %: +5.4 per 100 visits,
   +4.2 to +6.3), and does not differ from gradient boosting, the hybrid or a KFRE
   recalibrated in the scored cohort itself. Its event probabilities are the best calibrated
   in the large (observed/expected 0.87–1.29; Thai 1 year 0.99), whereas gradient boosting
   and the hybrid under-predict events (1.28–2.09) (section 7.1).

**What the manuscript can claim.** A trial-calibrated mechanistic digital twin, personalised
per patient by amortised Bayesian inference, forecasts individual eGFR on real, irregular
outpatient trajectories with accuracy equal to gradient boosting in an external country and
better than carrying the last value forward, keeps calibrated and nearly unbiased intervals
when moved to another country without retraining, is reproducible across training seeds once
the unidentifiable hazard shape is taken from the trials, and adds what the data-driven
baselines cannot: forecasts under a treatment the patient is not taking, whose effect sizes
reproduce an unseen trial. **What it cannot claim:** that it forecasts more accurately than
gradient boosting, that it discriminates the composite event better than the KFRE, or that the
reference was pre-specified (it was chosen after the pre-specified variant's seed instability
was seen, but before any of its own results; section 6).

---

## 2. Cohorts and flow

### 2.1 MIMIC-IV (development and temporal test)

MIMIC-IV v3.1 hospital module ([Johnson et al., dataset](https://doi.org/10.13026/hxp0-hg59)),
adults with type 2 diabetes, outpatient and inpatient creatinine converted with CKD-EPI 2021
(race-free), thinned to one median value per 90 days. Observed window: the first 2 years
after a confirmed index; forecasts are scored at held-out visits after the window.

| Step | Patients |
|---|---|
| Eligible after all exclusions | 9 517 |
| Excluded: index not confirmable in the window | 3 807 |
| Excluded: too few visits in the window (< 3 spanning ≥ 0.75 y) | 5 864 |
| Excluded: first eGFR outside 20–110 | 1 715 |
| Excluded: no held-out visit in a horizon | 4 157 |
| Training (anchor years before 2017) | 8 662 |
| Temporal test (anchor year groups 2017–2019, 2020–2022) | 855 |

Included patients: mean age 64.7, 51 % female, median first eGFR 76.4, median follow-up 7.1
years, recorded death 31 %. Held-out visits in the test set: 808 at 1 year (0.5–2 y after the
last observed visit), 408 at 3 years (2–4 y), 38 at 5 years (4–6.5 y); 1 254 pooled.
Missing covariates (training + test patients) replaced by training medians: HbA1c 4 606,
UACR 7 731, systolic pressure 4 275.

### 2.2 Thai outpatient CKD cohort (external)

Thammasat University Hospital, CKD G1–G4, 2018–2022
([Anumas et al. 2025](https://doi.org/10.1080/0886022X.2025.2593732)); public files from the
authors' repository (no licence: used for research, cited, not redistributed). Analysis plan
committed before any forecast (`docs/EXTERNAL_VALIDATION_PLAN.md`, commit d6955bc).

| Step | Diabetes (primary) | All patients (sensitivity) |
|---|---|---|
| In the files | 923 | 2 157 |
| Excluded: index not confirmable | 77 | 182 |
| Excluded: too few visits in the window | 28 | 85 |
| Excluded: first eGFR outside 20–110 | 93 | 331 |
| Excluded: no held-out visit in a horizon | 188 | 341 |
| **Eligible and scored** | **537** | **1 218** |
| Held-out visits, 1 y / 3 y | 530 / 321 | 1 205 / 771 |

Included (diabetes): mean age 65.6, 49 % female, median first eGFR 65.5, median follow-up
4.4 years. Follow-up ends before 5 years, so the 5-year horizon is empty, as the plan
anticipated. HbA1c is not recorded (imputed for all 537 with the MIMIC-IV training median);
UACR is a KDIGO category mapped to 10 / 95 / 600 mg/g (sensitivity: treated as missing).

---

## 3. Methods in brief (for the Methods section)

- **Mechanistic model.** Functional nephron mass N, dN/dt = −N·h(N) with a hazard that depends
  on glycaemia, albuminuria, blood pressure and treatment; measured eGFR = 120·N^0.8 with the
  SGLT2-inhibitor haemodynamic dip. Population parameters and treatment effects calibrated on
  CREDENCE and EMPA-KIDNEY; DAPA-CKD predicted out of sample. The calibration sets the hazard
  shape q = 1.52.
- **Per-patient personalisation.** Two patient parameters (q, the shape of the hazard; the
  injury rate). Neural posterior estimation (NPE, normalising flow) trained on simulations;
  a 3-component population prior fitted by empirical Bayes on the 8 662 MIMIC-IV training
  patients (held-out marginal likelihood chose K = 3). q is not identifiable per patient
  (posterior contraction 0.07 under the uniform prior, 0.25 under the learned prior) and its
  population mean is not reproducible across network seeds (section 9), so the reference
  fixes q at the trial value (1.52) and personalises the injury rate only; a network is
  trained under the learned prior with q collapsed onto 1.52. Measurement noise Student-t
  (scale 3.10, 2.5 df) and a between-visit deviation with level-dependent drift, all learned
  on the training patients' own held-out visits.
- **Comparators** (all trained on the same MIMIC-IV training patients, the same window
  features): last observed value; per-patient OLS and Theil–Sen slopes; empirical-Bayes
  linear mixed model; covariate mixed model in the style of
  [Gregorich et al. 2023](https://doi.org/10.1001/jamanetworkopen.2023.1870); gradient boosting
  (mean and 5 % / 95 % quantile models, intervals recalibrated with out-of-fold standardised
  residuals, folds by patient); hybrid (gradient boosting on the mechanistic model's
  residuals); the app's previous MLP ensemble; the 4-variable KFRE
  ([Tangri et al. 2011](https://doi.org/10.1001/jama.2011.451), validated in
  [Tangri et al. 2016](https://doi.org/10.1001/jama.2015.18202)) as a ranking for the composite
  event only. 19 methods in all, including the ablations of the NPE pipeline.
- **Metrics.** RMSE, MAE, bias (predicted − observed), 90 % interval coverage, CRPS, AUC for
  eGFR < 30 (patients ≥ 30 at the end of the window), Gregorich's R², calibration slope and
  concordance C, composite event (≥ 40 % fall from the last observed value or < 15) with AUC
  and Brier score.
- **Uncertainty.** Patient bootstrap, 1 000 resamples, paired. No adjustment for multiplicity;
  subgroup CIs are descriptive. Robustness to training randomness: networks retrained with
  seeds 0, 1 and 2.
- **Reporting.** TRIPOD+AI ([Collins et al. 2024](https://doi.org/10.1136/bmj-2023-078378));
  mapping in section 13.

---

## 4. Trial-level validation (from `results/insilico_trial_report.md`)

| Predicted endpoint | Model | Published (95 % CI) | |
|---|---|---|---|
| DAPA-CKD (T2D), acute change to week 2 | −2.44 | −2.61 (−3.06 to −2.16) | inside |
| DAPA-CKD (T2D), chronic slope difference | 2.23 | 2.26 (1.88 to 2.64) | inside |
| DAPA-CKD (T2D), total slope difference | 1.18 | 1.18 (0.79 to 1.56) | inside |
| DAPA-CKD (T2D), UACR reduction | 31.0 % | 35.1 % (30.6 to 39.4) | inside |
| CREDENCE, total slope difference (not fitted) | 1.56 | 1.52 (1.11 to 1.93) | inside |
| EMPA-KIDNEY, acute change to month 2 | −2.05 | −2.12 (−2.41 to −1.83) | inside |
| EMPA-KIDNEY, chronic slope difference | 1.66 | 1.37 (1.16 to 1.59) | outside |

DAPA-CKD is the only fully out-of-sample trial. EMPA-KIDNEY is 46 % diabetic and less
albuminuric; the model, calibrated on albuminuric type 2 diabetes, over-predicts its benefit.

---

## 5. Patient-level accuracy and calibration

### 5.1 MIMIC-IV temporal test (855 patients)

| Method | RMSE 1 y (808) | RMSE 3 y (408) | RMSE 5 y (38) | RMSE pooled | Bias | Coverage 90 % | CRPS |
|---|---|---|---|---|---|---|---|
| **Mechanistic model (reference)** | 13.09 | 18.35 | 16.20 | 15.10 | +0.73 | 85 % | 8.00 |
| Mechanistic, pre-specified (q pooled, EB) | 13.26 | 19.54 | 16.89 | 15.69 | −0.42 | 85 % | 8.27 |
| Hybrid | 12.78 | 17.28 | 15.98 | 14.50 | +1.78 | 88 % | 7.63 |
| Gradient boosting | 12.74 | 17.27 | 16.16 | 14.48 | +1.74 | 87 % | 7.65 |
| Covariate mixed model | 13.51 | 21.30 | 19.59 | 16.64 | −0.69 | 86 % | 8.71 |
| Last observed value | 13.73 | 19.63 | 18.73 | 16.05 | +3.70 | 87 % | 8.16 |
| MLP ensemble (previous app) | 15.15 | 18.78 | 21.50 | 16.63 | +1.08 | 62 % | 9.54 |

Paired ΔRMSE, reference minus comparator (pooled differences against GB are the values of
Figure 2e; the others come from the same rows with the same bootstrap):

| Comparator | Pooled | 1 y | 3 y |
|---|---|---|---|
| Gradient boosting | +0.62 (+0.16 to +1.10) | +0.35 (−0.10 to +0.78) | +1.08 (+0.14 to +1.95) |
| Hybrid | +0.60 (+0.17 to +1.01) | +0.31 (−0.07 to +0.71) | +1.07 (+0.30 to +1.84) |
| Covariate mixed model | −1.54 (−2.19 to −0.91) | −0.41 (−0.97 to +0.18) | −2.95 (−4.25 to −1.78) |
| Last observed value | −0.95 (−1.62 to −0.34) | −0.64 (−1.30 to −0.05) | −1.29 (−2.55 to −0.10) |
| Pre-specified mechanistic (EB) | −0.59 (−0.87 to −0.32) | −0.17 (−0.43 to +0.06) | −1.19 (−1.67 to −0.75) |
| Same, without drift (ablation) | −0.13 (−0.20 to −0.07) | −0.01 (−0.04 to +0.03) | −0.28 (−0.41 to −0.16) |

Gregorich metrics (R² / calibration slope / C): reference 0.76 / 0.96 / 0.85 at 1 y and
0.54 / 0.83 / 0.78 at 3 y; GB 0.78 / 1.01 / 0.85 and 0.59 / 0.94 / 0.79. eGFR < 30 at a held-out
visit (1 148 visits, 56 events): AUC reference 0.878, GB 0.881, hybrid 0.881, last value 0.867.

### 5.2 Thai cohort, patients with diabetes (537 patients, external)

| Method | RMSE 1 y (530) | RMSE 3 y (321) | RMSE pooled | Bias | Coverage 90 % | CRPS |
|---|---|---|---|---|---|---|
| **Mechanistic model (reference)** | 9.15 | 12.91 | 10.72 | +1.36 | 92 % | 5.67 |
| Mechanistic, pre-specified (q pooled, EB) | 9.08 | 13.32 | 10.88 | +0.91 | 93 % | 5.74 |
| Hybrid | 9.00 | 12.82 | 10.60 | +1.90 | 92 % | 5.62 |
| Gradient boosting | 8.97 | 13.12 | 10.72 | +1.85 | 90 % | 5.70 |
| Covariate mixed model | 8.88 | 14.98 | 11.57 | +0.49 | 94 % | 6.14 |
| Last observed value | 9.12 | 14.13 | 11.27 | +4.53 | 96 % | 5.54 |
| MLP ensemble (previous app) | 11.78 | 14.35 | 12.81 | +0.45 | 68 % | 7.34 |

| Comparator | Pooled | 1 y | 3 y |
|---|---|---|---|
| Gradient boosting | −0.00 (−0.46 to +0.41) | +0.18 (−0.37 to +0.69) | −0.21 (−1.00 to +0.52) |
| Hybrid | +0.12 (−0.32 to +0.56) | +0.15 (−0.36 to +0.62) | +0.08 (−0.61 to +0.73) |
| Covariate mixed model | −0.84 (−1.43 to −0.19) | +0.27 (−0.21 to +0.77) | −2.08 (−3.42 to −0.92) |
| Last observed value | −0.55 (−1.07 to +0.00) | +0.03 (−0.54 to +0.62) | −1.22 (−2.24 to −0.31) |
| Pre-specified mechanistic (EB) | −0.16 (−0.40 to +0.08) | +0.07 (−0.14 to +0.30) | −0.42 (−0.92 to +0.10) |
| Same, without drift (ablation) | +0.10 (+0.03 to +0.18) | +0.06 (+0.02 to +0.10) | +0.16 (+0.01 to +0.31) |

Gregorich metrics: reference R² 0.89 / 0.79, calibration slope 1.00 / 1.00, C 0.90 / 0.86 at
1 / 3 years (Gregorich et al. report R² 0.70 → 0.58 and C 0.83 → 0.79 from year 2 to year 5 in
their external DIACORE validation, from one baseline eGFR, so the numbers are not directly
comparable). eGFR < 30 (717 visits, 54 events): AUC reference 0.934, GB 0.933, hybrid 0.937,
last value 0.950.

### 5.3 What the accuracy results mean

- **The last value is a strong baseline, and the reference beats it mostly at 3 years.**
  Over 1 year eGFR moves little relative to its visit-to-visit noise (SD ≈ 7 for a single
  90-day median), so carrying the last value forward is hard to beat (Thai 1 y Δ +0.03).
  Its weakness is systematic: it cannot fall, so it overestimates (+3.7 MIMIC, +4.5 Thai)
  and the gap widens with the horizon (3 y: −1.29 MIMIC, −1.22 Thai, both CIs excluding
  zero). The manuscript must present the last value as a co-primary baseline.
- **Gradient boosting's advantage is internal.** On MIMIC-IV it is ahead by 0.62 RMSE units,
  mostly at 3 years; on the Thai cohort the difference is zero.
- **The level-dependent drift was learned on MIMIC-IV and does not transport.** It improves
  MIMIC-IV (−0.13) but worsens the Thai cohort slightly (+0.10, +0.03 to +0.18), where it
  moves the bias from +0.91 to +1.36. The same pattern held for the pre-specified variant.
  The drift was part of the pre-specified reference and is kept; the manuscript reports this.
- **The learned between-visit deviation is what makes the intervals honest.** Without it the
  same posterior covers 70 % (MIMIC) and 79 % (Thai); with it, 84–85 % and 92–93 %, with the
  point forecast unchanged.
- **Fixing q at the trial value improves accuracy as well as reproducibility** (Δ vs the
  pre-specified variant −0.59 MIMIC, −0.16 Thai), and the gain is at 3 years, where the
  hazard shape matters. This is consistent with q being set by noise in the empirical-Bayes
  variant, not by data.

---

## 6. Pre-specified questions (external validation plan) and amendments

The three questions were pre-specified for `npe_qpool_drift`; their registered answers are
below, followed by the same questions for the amended reference.

| Question (plan, committed before scoring) | Pre-specified reference (EB) | Amended reference (q from trials) | Verdict |
|---|---|---|---|
| 1. Coverage of the mechanistic reference ≥ 80 % pooled | 93 % (diabetes), 92 % (all) | 92 %, 93 % | Met |
| 2. Gap to GB shrinks below +0.62 (exploratory) | +0.15 (−0.43 to +0.71) vs +1.21 on MIMIC-IV | −0.00 (−0.46 to +0.41) vs +0.62 | Met (point estimate); CI overlaps |
| 3. ΔAUC vs KFRE, composite, last eGFR < 60 | 1 y +0.008 (−0.018 to +0.029), 3 y −0.028 (−0.105 to +0.053) | 1 y +0.005 (−0.020 to +0.025), 3 y −0.027 (−0.097 to +0.044) | No difference |

Amendments (all in `docs/EXTERNAL_VALIDATION_PLAN.md`):

1. GB and hybrid interval recalibration: folds by patient instead of by row (leak). Point
   forecasts unchanged; coverage, CRPS and event probabilities of these two methods change.
2. Question 3 is answered within each horizon. The pooled version, as pre-specified, favours
   every method because the KFRE gives one score per patient for all horizons; it is reported,
   marked as biased, and not interpreted.
3. Horizons with fewer than 10 composite events are left out of the per-horizon comparison
   (MIMIC-IV 5 y: 9 visits, 2 events).
4. **Amendment 3 (2026-12-08): q fixed at the trial value becomes the manuscript reference.**
   Decided after the pre-specified reference's seed-1 result (Thai RMSE 13.05) and a
   multi-start EM experiment had shown that its population mean of q is set by the network
   seed, and before any result of the new variant existed. Its timing must be disclosed: it
   was not blind to the pre-specified variant's results, and the new variant happens to be
   more accurate. The motive (reproducibility) is documented in the plan before the runs.
5. Post hoc: seeds 1 and 2; subgroup and failure analyses; pooling of small categories.

---

## 7. Composite event and the KFRE

The KFRE predicts kidney failure, not this composite, and its baseline survival is not
applied: it is used only as a ranking, scored at the end of the observed window. In the Thai
cohort UACR is a category mapped to a representative value, which degrades the KFRE's own
input; in MIMIC-IV only 91 of 451 eligible visits have a measured UACR.

| Cohort, horizon | Visits (events) | KFRE AUC | Mechanistic | Hybrid | GB | Last value | Covariate LMM |
|---|---|---|---|---|---|---|---|
| Thai 1 y | 256 (42) | 0.946 | 0.951 | 0.958 | 0.945 | 0.959 | 0.955 |
| Thai 3 y | 162 (43) | 0.816 | 0.789 | 0.805 | 0.712 | 0.797 | 0.829 |
| MIMIC-IV 1 y | 306 (42) | 0.783 | 0.846 | 0.837 | 0.810 | 0.788 | 0.841 |
| MIMIC-IV 3 y | 136 (27) | 0.726 | 0.727 | 0.800 | 0.790 | 0.723 | 0.777 |

ΔAUC vs KFRE (95 % CI, Figure 4): Thai 1 y mechanistic +0.005 (−0.020 to +0.025), 3 y −0.027
(−0.097 to +0.044); GB 3 y −0.104 (−0.175 to −0.037); MIMIC-IV 1 y mechanistic +0.063 (+0.002
to +0.128), covariate LMM +0.058 (+0.010 to +0.113); 3 y mechanistic +0.001 (−0.096 to
+0.110), hybrid +0.074 (+0.007 to +0.153). With 27–43 events per cell and ~16 comparisons,
none of these is a finding in its own right; the honest summary is "comparable to the KFRE".

The mechanistic model's 3-year composite AUC is lower than the hybrid's in both cohorts
(0.789 vs 0.805; 0.727 vs 0.800). A plausible reason is that its event probability at 3 years
depends on the drift and the deviation variance, both fitted for eGFR level, not for ≥ 40 %
falls. GB and hybrid event probabilities carry Monte Carlo noise of about ±0.01 AUC (audit
F12).

### 7.1 Decision-curve analysis and calibration of event probabilities

Source: `results/decision_curve_{mimic,thai}.md`, Figure 5 (`src/decision_curve.py`). Net
benefit = TP/n − FP/n × pt/(1 − pt) ([Vickers & Elkin 2006](https://doi.org/10.1177/0272989X06295361)),
per 100 visits; "default" = the better of treating everyone and treating no one. Same
populations as section 7 for the composite (last eGFR < 60); the KFRE is turned into a
probability by a logistic regression of the event on its linear predictor **fitted in the
scored cohort**, which favours the KFRE. Not pre-specified.

Net benefit × 100 of the mechanistic reference, and its difference from the default and
from gradient boosting (95 % CI), composite event:

| Cohort, horizon (prevalence) | pt | Mechanistic | Δ vs default | Δ vs GB | Δ vs KFRE (in-sample) |
|---|---|---|---|---|---|
| MIMIC-IV 1 y (13.7 %) | 10 % | 7.84 | +3.70 (+1.38 to +5.63) | −0.47 (−1.96 to +1.16) | +1.02 (−0.62 to +2.47) |
| | 20 % | 5.56 | +5.56 (+2.37 to +8.74) | −0.49 (−2.12 to +1.47) | −0.00 (−1.88 to +1.80) |
| MIMIC-IV 3 y (19.9 %) | 10 % | 10.05 | −0.90 (−4.74 to +2.21) | −2.37 (−5.31 to +0.90) | +0.00 (−2.29 to +2.29) |
| | 20 % | 6.62 | +6.62 (−0.19 to +9.56) | −2.57 (−7.35 to +2.21) | −0.92 (−5.34 to +3.49) |
| Thai 1 y (16.4 %) | 10 % | 12.50 | +5.38 (+4.17 to +6.34) | −1.09 (−2.82 to +0.70) | −0.82 (−2.08 to +0.69) |
| | 20 % | 11.82 | +11.82 (+7.52 to +15.62) | +0.00 (−1.27 to +1.66) | +0.10 (−1.56 to +1.86) |
| Thai 3 y (26.5 %) | 10 % | 19.00 | +0.62 (−2.13 to +2.68) | +4.53 (+0.89 to +8.71) | −0.34 (−3.02 to +2.13) |
| | 20 % | 13.73 | +5.56 (−0.31 to +10.49) | +3.55 (−0.31 to +7.72) | −1.39 (−5.25 to +2.16) |

Calibration of the composite-event probabilities, observed/expected events (calibration
slope):

| | Mechanistic | Hybrid | GB | Covariate LMM | Last value |
|---|---|---|---|---|---|
| MIMIC-IV 1 y | 1.09 (1.09) | 1.28 (1.32) | 1.39 (1.13) | 0.68 (0.81) | 0.87 (1.19) |
| MIMIC-IV 3 y | 0.87 (0.84) | 1.29 (1.33) | 1.43 (1.47) | 0.50 (0.69) | 0.96 (1.37) |
| Thai 1 y | 0.99 (2.10) | 1.31 (2.11) | 1.61 (2.16) | 0.68 (2.15) | 0.80 (2.47) |
| Thai 3 y | 1.29 (1.09) | 1.68 (1.62) | 2.09 (1.13) | 0.68 (1.09) | 1.03 (1.55) |

- **Every forecasting method is clinically useful over a wide range of thresholds** at
  1 year; at 3 years, where events are common (20–27 %), treating everyone is a strong
  default below a 10 % threshold and no method beats it there.
- **No method is more useful than another**, except gradient boosting's lower net benefit on
  the Thai cohort at 3 years (its probabilities under-predict events by half: O/E 2.09).
- **The mechanistic model's event probabilities transport best in the large**: O/E within
  0.87–1.29 in both cohorts, while the data-driven models trained on MIMIC-IV under-predict
  the composite in the Thai cohort (GB 1.61 and 2.09). This is a property a decision tool
  needs and the main argument for the mechanistic probabilities.
- Calibration slopes of ≈ 2.1 for every method on the Thai cohort at 1 year mean the
  probabilities are too narrow there (risk is more spread out than predicted); the
  ordering of patients, not just their average risk, is where every model loses.
- eGFR < 30 (secondary; `results/decision_curve_*.md`): the mechanistic model's net benefit
  is above the default at 5–20 % thresholds in both cohorts and does not differ from GB except
  a small deficit on the Thai cohort at 10 % (−0.35, −0.60 to −0.12). On MIMIC-IV at 3 years
  its probabilities are too extreme (slope 0.43), with negative net benefit at 30 %.
- The last value's event probabilities come from the training patients' empirical changes
  (last value + a resampled observed change), so its curve is not that of a naive rule.

---

## 8. Sensitivity analyses (Thai cohort, seed 0)

| Analysis | Mechanistic RMSE | GB RMSE | Hybrid RMSE | Δ mech − GB (95 % CI) | Coverage mech | ΔAUC vs KFRE 1 y / 3 y (mech) |
|---|---|---|---|---|---|---|
| Diabetes (primary) | 10.72 | 10.72 | 10.60 | −0.00 (−0.46 to +0.41) | 92 % | +0.005 / −0.027 |
| UACR treated as missing | 10.75 | 10.52 | 10.48 | CI −0.23 to +0.62 | 92 % | +0.003 / −0.022 |
| All 1 218 patients | 10.19 | 10.13 | 9.96 | CI −0.24 to +0.35 | 93 % | −0.002 / +0.005 |

- Treating the Thai UACR category as missing **improves GB and the hybrid** (GB bias +1.85 →
  +1.10) and leaves the mechanistic model unchanged: the category-to-value mapping is a poor
  input for models that learned on measured UACR. Category 0 holds 89 % of the cohort, as in
  the source paper ("normal to mildly increased", 1 920 of 2 157); some of it is probably
  unmeasured rather than normal.
- In all 1 218 patients (681 without diabetes) the picture is the same; the hybrid is ahead
  of GB (CI −0.31 to −0.02 for hybrid − GB). Within this run, Δ mech − GB is +0.00 (−0.47 to
  +0.44) in patients with diabetes and +0.12 (−0.30 to +0.54) without.

---

## 9. Robustness to training randomness (seeds)

The networks (stage-1 NPE, stage-2 NPE, q-pooled and q-trial networks) and every derived
quantity (population prior, deviation, drift) were retrained with seeds 0, 1 and 2; the data
split, the MLP ensemble and the comparators that use no network are fixed. Pooled RMSE
(coverage):

| Method | MIMIC-IV seed 0 | seed 1 | seed 2 | Thai seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|---|
| **Mechanistic reference (q from trials, drift)** | 15.10 (85 %) | 15.11 (87 %) | 15.18 (85 %) | 10.72 (92 %) | 10.71 (93 %) | 10.63 (92 %) |
| Same, without drift | 15.23 | 15.32 | 15.30 | 10.62 | 10.56 | 10.49 |
| Pre-specified (q pooled, EB, drift) | 15.69 (85 %) | **19.45** (85 %) | 15.54 (85 %) | 10.88 (93 %) | **13.05** (93 %) | 10.82 (92 %) |
| EB population mean of q | 1.96 | 2.89 | 1.94 | (same networks) | | |
| Hybrid | 14.50 | 14.36 | 14.38 | 10.60 | 10.73 | 10.65 |
| Gradient boosting | 14.48 | 14.50 | 14.45 | 10.72 | 10.89 | 10.79 |
| Last observed value | 16.05 | 16.05 | 16.05 | 11.27 | 11.27 | 11.27 |
| Covariate mixed model | 16.64 | 16.64 | 16.64 | 11.57 | 11.57 | 11.57 |

(GB and hybrid change across seeds because the seed also draws their cross-validation folds
and, for the hybrid, the mechanistic residuals it learns.)

**Diagnosis.** The empirical-Bayes prior is fitted by EM over stage-1 posterior draws. With
seed 1 it converges to a population mean of q = 2.89 instead of ≈ 1.95. A multi-start EM
experiment on the 8 662 training patients showed this is not a local optimum: for a given
stage-1 network every start converges to the same answer, and pooled stage-1 draws of q
average ≈ 2.1, near the middle of the prior box. The held-out likelihood gain from fitting q
at all is ≈ 0.08 nats per patient. q is therefore not identifiable from routine eGFR, and the
EB mean of q reflects network noise. Fixing q at the value the trials determine removes that
dependence: the reference's range across seeds is 0.08 RMSE units (MIMIC-IV) and 0.09 (Thai),
smaller than any comparison claimed in this report.

The README's earlier statement that q ≈ 2.9 on progressing CKD in MIMIC-IV (a population-level
fit) is compatible with this: the data can hint at a different population shape, but not
reproducibly from these networks, and the trial value gives better forecasts in both cohorts.

---

## 10. Subgroups and fairness

Source: `results/subgroup_failure_{mimic,thai,thai_all}.md`. Δ = RMSE mechanistic reference −
RMSE GB; subgroups from the observed window only; cells with < 10 patients suppressed,
categories of race, insurance or treatment below 10 pooled; CIs unadjusted for ~25
comparisons per cohort.

### 10.1 Thai cohort (diabetes)

| Subgroup | Patients | Mechanistic RMSE / coverage | GB RMSE / coverage | Δ (95 % CI) |
|---|---|---|---|---|
| Female / male | 261 / 276 | 10.94 / 92 % ; 10.51 / 93 % | 11.14 / 89 % ; 10.31 / 92 % | −0.20 (−0.88 to +0.39) ; +0.20 (−0.43 to +0.79) |
| Age < 65 / ≥ 65 | 252 / 285 | 11.25 / 92 % ; 10.25 / 92 % | 11.11 / 92 % ; 10.38 / 89 % | +0.13 (−0.58 to +0.77) ; −0.13 (−0.76 to +0.49) |
| Last eGFR ≥ 60 | 278 | 11.61 / 90 % | 11.20 / 93 % | +0.40 (−0.22 to +1.02) |
| Last eGFR 45–60 | 74 | 12.64 / 87 % | 12.95 / 87 % | −0.31 (−1.53 to +1.05) |
| Last eGFR 30–45 | 100 | 9.35 / 95 % | 9.00 / 88 % | +0.35 (−0.45 to +1.33) |
| **Last eGFR < 30** | 85 | 6.90 / 99 % | 8.87 / 90 % | **−1.98 (−3.15 to −0.83)** |
| Middle variability third | 179 | 10.13 / 92 % | 10.77 / 88 % | −0.64 (−1.32 to −0.05) |
| High variability third | 179 | 13.11 / 89 % | 12.42 / 90 % | +0.69 (−0.14 to +1.50) |
| Albuminuria A2 (recorded) | 33 | 10.52 / 91 % | 7.60 / 97 % | +2.92 (+0.92 to +5.02) |
| SGLT2 inhibitor at baseline | 138 | 10.84 / 94 % | 10.34 / 93 % | +0.50 (−0.50 to +1.54) |

The < 30 advantage is the one subgroup result consistent with the model's design (the
hazard's dependence on remaining nephron mass is what a mechanistic model adds near kidney
failure), and it points the same way on MIMIC-IV (−0.51, −2.16 to +0.91): suggestive, not
established. The A2 (33 patients, 34 visits) and middle-variability results are most likely
chance given multiplicity. Coverage at last eGFR < 30 (99 %) shows the intervals are too wide
there.

### 10.2 MIMIC-IV temporal test

The reference trails GB in most subgroups (Δ between +0.2 and +2.2), consistent with the
overall +0.62, with CIs excluding zero in women, age ≥ 65, last eGFR ≥ 60 and 30–45, falling
slope, low variability, 5–7 visits, White patients and UACR A1 (52 patients, +2.19). It does
not trail at last eGFR < 30 (−0.51), with a rising slope (−0.23) or with ≥ 8 visits (−0.36).

Fairness-relevant groups (RMSE / bias / coverage):

| Group | Patients | Mechanistic | GB | Last value |
|---|---|---|---|---|
| White | 487 | 15.53 / +0.72 / 84 % | 14.92 / +1.84 / 86 % | 16.73 / +3.58 / 87 % |
| Black | 155 | 16.18 / −0.18 / 83 % | 15.48 / +1.00 / 86 % | 16.74 / +2.61 / 81 % |
| Hispanic/Latino | 81 | 13.54 / +2.31 / 86 % | 13.19 / +2.78 / 85 % | 15.52 / +6.61 / 89 % |
| Asian | 68 | 12.87 / +0.41 / 87 % | 12.04 / +1.20 / 93 % | 12.94 / +4.30 / 91 % |
| Other or unknown | 64 | 13.13 / +1.40 / 92 % | 12.48 / +2.04 / 94 % | 12.56 / +2.98 / 91 % |
| Medicare | 468 | 14.21 / +1.76 / 86 % | 13.83 / +2.48 / 88 % | 15.67 / +4.25 / 87 % |
| Medicaid | 196 | 17.25 / −0.39 / 83 % | 16.31 / +1.13 / 84 % | 17.11 / +3.16 / 86 % |
| Private | 179 | 14.89 / −0.26 / 85 % | 14.08 / +1.00 / 90 % | 15.84 / +3.54 / 87 % |
| HbA1c ≥ 9 % | 83 | 18.90 / +3.13 / 78 % | 17.34 / +3.13 / 84 % | 20.85 / +6.72 / 80 % |
| Female / male | 390 / 465 | 15.60 / 84 % ; 14.66 / 86 % | 14.64 / 86 % ; 14.34 / 88 % | 16.50 / 86 % ; 15.66 / 87 % |

The ΔRMSE against GB does not differ by race (CIs overlap: White +0.61, Black +0.69,
Hispanic +0.35, Asian +0.83). Every method under-covers in Black, Medicaid and HbA1c ≥ 9 %
patients (GB 86 %, 84 %, 84 %; last value 81 %, 86 %, 80 %), which points to more variable
trajectories; the mechanistic model under-covers somewhat more (83 %, 83 %, 78 %), because
its between-visit deviation is one population-wide term. This is a limitation to report and
a reason for group- or variability-specific deviation terms in future work. eGFR is computed
with the race-free CKD-EPI 2021 equation in both cohorts.

---

## 11. Failure analysis

Failures = the 10 % of held-out visits with the largest absolute error of the mechanistic
reference, within each horizon.

| | Thai (86 of 851 visits; error ≥ 14.4) | MIMIC-IV (126 of 1 254; error ≥ 21.4) |
|---|---|---|
| Forecast too high (eGFR fell more than predicted) | 60 % | 59 % |
| Observed change at failure visits, median | −24 % | −29 % |
| Fall ≥ 40 % / rise ≥ 40 % at failure visits (all visits) | 22 % / 8 % (7 % / 2 %) | 36 % / 13 % (7 % / 4 %) |
| Inside the 90 % interval despite the error | 28 % | 6 % |
| Also among the top 10 % errors of GB / hybrid / LMM / last value | 70 / 76 / 65 / 63 % | 71 / 71 / 68 / 64 % |
| Median slope in the window, failures vs others | −2.35 vs −1.09 /y | −5.71 vs −2.90 /y |
| Median residual SD in the window, failures vs others | 6.0 vs 3.9 | 5.9 vs 4.8 |
| Median last eGFR, failures vs others | 73.7 vs 58.6 | 71.1 vs 71.7 |

Failures are visits with abrupt changes (often acute kidney injury or recovery in hospital
data) in patients whose window was already falling and noisy. Every method misses most of the
same visits (by chance the overlap would be 10 %), so these errors bound what any forecast
from routine eGFR can do; the remedy is detection (a widening interval when the window is
unstable), not a better point forecast. In all 1 218 Thai patients the pattern is the same
(199 failures; 58–74 % shared).

---

## 12. Limitations (to state in the manuscript)

1. **Development data are hospital records.** MIMIC-IV creatinine values include inpatient
   measurements; 90-day medians reduce but do not remove acute kidney injury. One centre.
2. **One external cohort, one centre**, follow-up < 5 years, no HbA1c, UACR only as a category
   (89 % in category A1, probably including unmeasured), no information on whether creatinine
   was measured in hospital or clinic. A second cohort (CANVAS through YODA) has not been
   obtained.
3. **5-year horizon**: 38 held-out visits on MIMIC-IV and none in the Thai cohort; no 5-year
   claim is possible.
4. **Treatments are not used by any personalised forecast.** The trial-level treatment effects
   are validated against trials, not against individual treated patients.
5. **The reference was amended after the pre-specified variant's seed results** (section 6).
   The pre-specified answers are reported as registered and lead to the same conclusions.
6. **Personalisation is one-dimensional in practice.** With q fixed, only the injury rate is
   personalised (posterior contraction 0.57 MIMIC-IV, 0.70 Thai); the hazard's shape comes
   from the trials and may differ in other populations.
7. **KFRE comparison**: proxy outcome (composite, not kidney failure), linear predictor only,
   UACR at the index (category in the Thai cohort, measured in only 91 of 451 MIMIC-IV visits).
8. **Subgroup CIs are unadjusted**; with ~25 comparisons per cohort one or two will exclude
   zero by chance.
9. **Interval construction differs between methods**: OLS and the empirical-Bayes mixed model
   use normal intervals with few degrees of freedom; GB uses recalibrated quantiles; the
   mechanistic model uses posterior draws plus the learned deviation. Coverage comparisons
   reflect both the model and its interval method.
10. **The concordance C** uses Kendall's τ-b, (τ + 1)/2; values are not identical to Harrell's C.
11. **The composite threshold** includes eGFR ≤ 15 at a visit, not sustained, not dialysis.
12. **Seeds** change network training (and GB folds) only; the MLP ensemble is not retrained
    and the data split is fixed.
13. **The level-dependent drift** was learned on MIMIC-IV and slightly worsens the external
    cohort (+0.10).
14. **Decision-curve analysis was not pre-specified**, uses 27–43 events per cell, and gives
    the KFRE an in-sample recalibration; it shows usefulness, not a ranking.
15. **Monte Carlo noise in event probabilities** of GB and hybrid (shared random stream;
    audit F12): ±0.01 AUC, inside every CI reported.

---

## 13. TRIPOD+AI and *npj Digital Medicine* checklist (where each item is answered)

| Item | Where |
|---|---|
| Title/abstract: development + external validation, prediction of individual eGFR | §1 |
| Data source, dates, setting, eligibility | §2; `docs/EXTERNAL_VALIDATION_PLAN.md` |
| Outcome definition and timing (horizons, composite) | §3, §7 |
| Predictors and their handling, missing data (median imputation, counts) | §2, §3 |
| Sample size (patients, visits, events per analysis) | §2, §5, §7 |
| Model specification, training, hyperparameters, code | §3; `src/`; README |
| Performance: calibration (coverage, calibration slope), discrimination, overall (RMSE, CRPS) | §5, §7 |
| Comparison with existing models (KFRE, Gregorich-style LMM, GB, last value) | §5, §7 |
| Uncertainty of performance (paired bootstrap CIs) | §5–§8 |
| Fairness: performance by sex, age, race, insurance | §10 |
| Failure modes | §11 |
| Pre-registration / analysis plan and deviations | §6 |
| Robustness to training randomness | §9 |
| Limitations | §12 |
| Data and code availability (MIMIC credentialed access; Thai public files without licence; code MIT on GitHub, Zenodo DOI) | README, `CITATION.cff` |
| Clinical utility (decision curve, calibration of event probabilities) | §7.1, Figure 5 |
| Intended use and human oversight (research tool, not a medical device) | README "Honest limits", `src/clinical_safety.py` |

*npj Digital Medicine* editorial criteria ([Kakarmath et al. 2020](https://doi.org/10.1038/s41746-020-00336-w)):
external validation (yes, frozen model, other country), comparison with clinically used
baselines (KFRE, last value), calibration (yes), subgroup performance (yes), code availability
(yes), reproducibility across seeds (yes), decision-curve analysis (yes). Missing:
prospective or clinician-facing evaluation.

---

## 14. Figures and captions

Files in `results/figures/` (PNG, 400 dpi, 175–182 mm wide); every plotted number in
`figure_numbers.json`.

**Figure 1 | Study design.** The mechanistic model (nephron mass with a hazard calibrated on
CREDENCE and EMPA-KIDNEY; DAPA-CKD predicted out of sample) is personalised by a neural
posterior trained on simulations, under a population prior learned on 8 662 MIMIC-IV training
patients, with the hazard shape q fixed at its trial value (1.52). All components, and every
comparator (19 methods), are fitted on the MIMIC-IV training patients and then scored
unchanged on the MIMIC-IV temporal test set (855 patients, anchor years 2017–2022) and on an
external Thai outpatient cohort (537 patients with diabetes).

**Figure 2 | Forecast accuracy and calibration in the temporal and external test sets.**
**a, b**, RMSE of the forecast eGFR (mL/min/1.73 m²) at held-out visits 1, 3 and 5 years after
the last observed visit; MIMIC-IV (808, 408, 38 visits) and Thai cohort (530, 321 visits; no
5-year follow-up). **c, d**, empirical coverage of central predictive intervals against their
nominal level, all horizons pooled (diagonal: perfect calibration). **e**, RMSE difference
from gradient boosting with paired patient-bootstrap 95 % CIs (1 000 resamples); filled
markers MIMIC-IV, open markers Thai cohort; left of zero = more accurate than gradient
boosting. Mechanistic = NPE with q fixed at the trial value and the learned between-visit
deviation with level-dependent drift; hybrid = gradient boosting on the mechanistic
residuals; covariate mixed model = Gregorich-style mixed model.

**Figure 3 | Subgroup accuracy, mechanistic model versus gradient boosting.** RMSE
difference (mechanistic minus gradient boosting) with patient-bootstrap 95 % CIs, by
subgroups defined in the observed window; n = patients. Green: CI entirely below zero
(mechanistic more accurate); orange: entirely above zero (gradient boosting more accurate);
grey: CI includes zero. Subgroups with fewer than 30 patients are not shown. CIs are not
adjusted for multiple comparisons.

**Figure 4 | Discrimination of the composite kidney event against the KFRE.** AUC difference
from the 4-variable Kidney Failure Risk Equation (linear predictor, used as a ranking) for the
composite of a ≥ 40 % eGFR fall from the last observed value or eGFR ≤ 15 at a held-out visit,
among visits whose last observed eGFR was < 60, within each horizon (filled: 1 year, open:
3 years); patient-bootstrap 95 % CIs. Visits (events): MIMIC-IV 306 (42) and 136 (27); Thai
256 (42) and 162 (43). Right of zero = better than the KFRE.

**Figure 5 | Clinical utility of forecasts of the composite kidney event.** Net benefit
(true positives per 100 visits, net of false positives weighted by the threshold odds) against
the threshold probability at which a clinician would act, for a ≥ 40 % eGFR fall from the last
observed value or eGFR ≤ 15 at a held-out visit, among visits whose last observed eGFR was
< 60; **a, b** MIMIC-IV temporal test at 1 and 3 years, **c, d** Thai cohort. Grey: treat
all; black line at zero: treat none; dashed: 4-variable KFRE turned into a probability by
logistic regression in the same cohort (optimistic for the KFRE). Visits (events) in the
panel titles.

Supplementary candidates: the per-run figures `results/mimic_patient_validation.png` and
`results/external_validation_thai*.png` (all 19 methods), the seed table (§9) and the
subgroup tables.

---

## 15. Audit of this round (errors found and corrected)

| # | Finding | Effect | Fix |
|---|---|---|---|
| F1 | ΔAUC vs KFRE pooled horizons; KFRE has one score per patient | Inflated the methods' advantage (old claim "better than KFRE" withdrawn) | Per-horizon comparison is primary; pooled marked biased |
| F2 | GB/hybrid recalibration folds by row (same patient in train and validation) | GB/hybrid intervals too narrow | Folds by patient; all runs repeated; regression test |
| F3 | Bias sign and Δcoverage direction ambiguous in reports | Misreading risk | Stated once per report; "neither sign is better" |
| F4 | KFRE cited as 2016 derivation | Wrong citation | Tangri 2011 (derivation), 2016 (validation) |
| F5 | Thai albuminuria 89 % category 0 | Possible unmeasured UACR | Matches source paper; disclosed; UACR-missing sensitivity |
| F6 | NPE weight cache keyed without seed | Seed runs would reuse seed-0 networks | Retrain without caching when seed ≠ 0 |
| F7 | MIMIC-IV 5-year composite (2 events) printed AUCs 0.14–1.00 | Meaningless numbers | Horizons with < 10 events omitted |
| F8 | Suppressed MIMIC-IV race/insurance cells recoverable as total minus the rest | Data-use agreement risk | Small categories pooled as "Other or unknown"; regression test |
| F9 | Figure layout (clipping, overlaps, width, "N^0.8" literal, method count) | Presentation | Rebuilt at ≤ 183 mm, mathtext, count from code |
| F10 | Last value not discussed as co-primary baseline | Overclaim risk | §5.3; manuscript must report it |
| F11 | **Pre-specified reference not reproducible across seeds** (Thai RMSE 10.88 → 13.05, MIMIC-IV 15.69 → 19.45 with seed 1) | Results of the pre-specified variant depend on network noise | Diagnosed as non-identifiability of q (multi-start EM); q fixed at the trial value (Amendment 3); 8 reruns; seed table §9 |
| F12 | All methods in `predict_patient` share one random stream, so adding a method shifts the Monte Carlo draws of the methods after it | GB/hybrid event AUCs move by ≤ 0.012 between v0.20.3 and v0.20.4; RMSE unaffected | Disclosed (§7, §12); per-method streams planned for the next version, not changed now so that the reported numbers stay reproducible from the committed code |
| F13 | Figure 1 still described q as "pooled at its mean" after the reference change | Figure contradicted the methods | Box text follows the reference |

---

## 16. References (DOIs checked against Crossref; none retracted)

- Anumas S, Rattanapanop P, Pattharanitima P. Renal Failure 2025. [doi:10.1080/0886022X.2025.2593732](https://doi.org/10.1080/0886022X.2025.2593732)
- Tangri N, et al. A predictive model for progression of CKD to kidney failure. JAMA 2011. [doi:10.1001/jama.2011.451](https://doi.org/10.1001/jama.2011.451)
- Tangri N, et al. Multinational assessment of accuracy of equations for predicting risk of kidney failure. JAMA 2016. [doi:10.1001/jama.2015.18202](https://doi.org/10.1001/jama.2015.18202)
- Gregorich M, et al. Individual-specific prediction of future eGFR in people with type 2 diabetes. JAMA Netw Open 2023. [doi:10.1001/jamanetworkopen.2023.1870](https://doi.org/10.1001/jamanetworkopen.2023.1870)
- Collins GS, et al. TRIPOD+AI statement. BMJ 2024. [doi:10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378)
- Kakarmath S, et al. Best practices for authors of healthcare-related AI manuscripts. npj Digit Med 2020. [doi:10.1038/s41746-020-00336-w](https://doi.org/10.1038/s41746-020-00336-w)
- Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med Decis Making 2006. [doi:10.1177/0272989X06295361](https://doi.org/10.1177/0272989X06295361)
- Johnson A, et al. MIMIC-IV (version 3.1). PhysioNet. [doi:10.13026/hxp0-hg59](https://doi.org/10.13026/hxp0-hg59)
- Trial sources for CREDENCE, DAPA-CKD and EMPA-KIDNEY: as cited in `README.md` ("Where the
  parameters come from").

---

## 17. Before submission (not done here)

- Write the manuscript (this report is its basis). Suggested framing: *"A trial-calibrated
  mechanistic digital twin for individual kidney-function forecasting in type 2 diabetes:
  development, temporal and external validation"*; primary message = transportable,
  calibrated, reproducible forecasting with treatment counterfactuals at accuracy equal to
  machine learning externally and better than the last value; not superiority over machine
  learning. State Amendment 3 and its timing in the Methods.
- A second external cohort (CANVAS through YODA: the request must be made by the authors).
- Group-specific deviation terms if the under-coverage in Black, Medicaid and HbA1c ≥ 9 %
  patients is to be addressed rather than disclosed.
- Per-method random streams (F12) in the next code version.
