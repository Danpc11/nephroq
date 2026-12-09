# Decision-curve analysis and calibration of event probabilities: MIMIC-IV

Source rows: `mimic_patient_validation_v0204_rows.csv` (per-visit rows stay on the analysis machine). Mechanistic reference: `npe_qtrial_drift`. Net benefit = TP/n − FP/n × pt/(1 − pt), in true positives per visit; a model is useful at threshold pt only where its net benefit exceeds both treating everyone and treating no one (net benefit 0). One held-out visit per patient and horizon; horizons with fewer than 10 events or non-events are skipped. The KFRE (4-variable linear predictor, Tangri 2011) predicts kidney failure, not these events, so for the composite it is turned into a probability by a logistic regression fitted **in this cohort**: an optimistic, best-case KFRE. Δ = reference minus comparator; 'default' = the better of treat-all and treat-none. Patient-bootstrap 95 % CIs (1 000 resamples), not adjusted for the number of thresholds and comparators.

## ≥ 40 % fall or eGFR ≤ 15, last eGFR < 60

### 1y: 306 visits, 42 events (prevalence 13.7 %)

Calibration of the predicted probabilities (O/E = observed / expected events; intercept with logit p as offset, 0 is ideal; slope, 1 is ideal):

| Method | O/E | Intercept | Slope |
|---|---|---|---|
| Mechanistic (NPE) | 1.09 | +0.13 | 1.09 |
| Hybrid | 1.28 | +0.35 | 1.32 |
| Gradient boosting | 1.39 | +0.47 | 1.13 |
| Covariate mixed model | 0.68 | -0.70 | 0.81 |
| Last observed value | 0.87 | -0.22 | 1.19 |

Net benefit (× 100, true positives per 100 visits) at threshold probability:

| Strategy | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Mechanistic (NPE) | +10.10 | +7.84 | +5.56 | +4.01 |
| Hybrid | +10.11 | +7.26 | +6.37 | +5.23 |
| Gradient boosting | +9.31 | +8.32 | +6.05 | +4.62 |
| Covariate mixed model | +9.91 | +8.17 | +5.72 | +3.22 |
| Last observed value | +9.43 | +6.54 | +5.96 | +5.23 |
| KFRE, recalibrated in-sample | +8.91 | +6.83 | +5.56 | +4.67 |
| Treat all | +9.18 | +4.14 | -7.84 | -23.25 |
| Treat none | +0.00 | +0.00 | +0.00 | +0.00 |

Δ net benefit × 100, reference minus comparator (95 % CI):

| Comparator | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Hybrid | -0.02 (-0.95 to +1.03) | +0.58 (-0.87 to +2.25) | -0.82 (-2.29 to +0.82) | -1.21 (-3.17 to +0.79) |
| Gradient boosting | +0.79 (-0.91 to +2.79) | -0.47 (-1.96 to +1.16) | -0.49 (-2.12 to +1.47) | -0.61 (-2.66 to +1.45) |
| Covariate mixed model | +0.19 (-0.91 to +0.95) | -0.33 (-2.11 to +1.23) | -0.16 (-2.13 to +1.88) | +0.79 (-1.63 to +3.13) |
| Last observed value | +0.67 (-0.91 to +2.01) | +1.31 (-0.18 to +2.87) | -0.41 (-2.04 to +1.23) | -1.21 (-2.89 to +0.56) |
| KFRE, recalibrated in-sample | +1.19 (-0.29 to +2.84) | +1.02 (-0.62 to +2.47) | -0.00 (-1.88 to +1.80) | -0.65 (-2.80 to +1.31) |
| Default (treat all or none) | +0.91 (-0.53 to +2.05) | +3.70 (+1.38 to +5.63) | +5.56 (+2.37 to +8.74) | +4.01 (+1.21 to +7.00) |

### 3y: 136 visits, 27 events (prevalence 19.9 %)

Calibration of the predicted probabilities (O/E = observed / expected events; intercept with logit p as offset, 0 is ideal; slope, 1 is ideal):

| Method | O/E | Intercept | Slope |
|---|---|---|---|
| Mechanistic (NPE) | 0.87 | -0.23 | 0.84 |
| Hybrid | 1.29 | +0.36 | 1.33 |
| Gradient boosting | 1.43 | +0.49 | 1.47 |
| Covariate mixed model | 0.50 | -1.34 | 0.69 |
| Last observed value | 0.96 | -0.06 | 1.37 |

Net benefit (× 100, true positives per 100 visits) at threshold probability:

| Strategy | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Mechanistic (NPE) | +16.14 | +10.05 | +6.62 | +3.78 |
| Hybrid | +16.18 | +11.85 | +10.66 | +5.67 |
| Gradient boosting | +14.82 | +12.42 | +9.19 | +5.36 |
| Covariate mixed model | +14.94 | +10.46 | +3.86 | -0.63 |
| Last observed value | +15.63 | +10.78 | +6.62 | +5.57 |
| KFRE, recalibrated in-sample | +15.71 | +10.05 | +7.54 | +6.62 |
| Treat all | +15.63 | +10.95 | -0.18 | -14.50 |
| Treat none | +0.00 | +0.00 | +0.00 | +0.00 |

Δ net benefit × 100, reference minus comparator (95 % CI):

| Comparator | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Hybrid | -0.04 (-0.35 to +0.27) | -1.80 (-3.92 to +0.57) | -4.04 (-7.72 to +0.00) | -1.89 (-6.51 to +3.36) |
| Gradient boosting | +1.32 (-0.27 to +3.64) | -2.37 (-5.31 to +0.90) | -2.57 (-7.35 to +2.21) | -1.58 (-6.62 to +3.89) |
| Covariate mixed model | +1.20 (+0.31 to +2.83) | -0.41 (-3.76 to +2.29) | +2.76 (-2.02 to +6.99) | +4.41 (-1.37 to +10.29) |
| Last observed value | +0.50 (+0.27 to +0.77) | -0.74 (-4.17 to +2.04) | +0.00 (-4.04 to +4.04) | -1.79 (-6.41 to +3.05) |
| KFRE, recalibrated in-sample | +0.43 (+0.15 to +0.74) | +0.00 (-2.29 to +2.29) | -0.92 (-5.34 to +3.49) | -2.84 (-7.56 to +2.21) |
| Default (treat all or none) | +0.50 (+0.27 to +0.77) | -0.90 (-4.74 to +2.21) | +6.62 (-0.19 to +9.56) | +3.78 (-2.31 to +10.40) |

### 5y: 9 visits, 2 events — skipped

## eGFR < 30, patients ≥ 30 at the end of the window

### 1y: 729 visits, 26 events (prevalence 3.6 %)

Calibration of the predicted probabilities (O/E = observed / expected events; intercept with logit p as offset, 0 is ideal; slope, 1 is ideal):

| Method | O/E | Intercept | Slope |
|---|---|---|---|
| Mechanistic (NPE) | 0.88 | -0.18 | 0.91 |
| Hybrid | 0.95 | -0.07 | 1.12 |
| Gradient boosting | 1.07 | +0.09 | 1.07 |
| Covariate mixed model | 0.64 | -0.67 | 0.80 |
| Last observed value | 0.75 | -0.37 | 1.00 |

Net benefit (× 100, true positives per 100 visits) at threshold probability:

| Strategy | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Mechanistic (NPE) | +2.53 | +1.69 | +0.75 | -0.04 |
| Hybrid | +2.69 | +1.36 | +0.72 | +0.67 |
| Gradient boosting | +2.39 | +1.20 | +0.82 | +0.47 |
| Covariate mixed model | +2.50 | +1.89 | +0.93 | -0.27 |
| Last observed value | +2.29 | +1.36 | +0.21 | -0.35 |
| Treat all | -1.51 | -7.15 | -20.54 | -37.76 |
| Treat none | +0.00 | +0.00 | +0.00 | +0.00 |

Δ net benefit × 100, reference minus comparator (95 % CI):

| Comparator | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Hybrid | -0.16 (-0.46 to +0.04) | +0.34 (-0.29 to +1.07) | +0.03 (-0.62 to +0.75) | -0.71 (-1.27 to -0.18) |
| Gradient boosting | +0.14 (-0.18 to +0.55) | +0.49 (-0.14 to +1.19) | -0.07 (-0.82 to +0.69) | -0.51 (-1.25 to +0.16) |
| Covariate mixed model | +0.03 (-0.28 to +0.23) | -0.20 (-0.79 to +0.30) | -0.17 (-1.03 to +0.51) | +0.24 (-0.49 to +0.88) |
| Last observed value | +0.24 (-0.15 to +0.64) | +0.34 (-0.11 to +0.76) | +0.55 (-0.21 to +1.23) | +0.31 (-0.37 to +1.02) |
| Default (treat all or none) | +2.53 (+1.28 to +3.75) | +1.69 (+0.55 to +2.90) | +0.75 (-0.31 to +1.89) | -0.04 (-1.02 to +0.94) |

### 3y: 381 visits, 28 events (prevalence 7.3 %)

Calibration of the predicted probabilities (O/E = observed / expected events; intercept with logit p as offset, 0 is ideal; slope, 1 is ideal):

| Method | O/E | Intercept | Slope |
|---|---|---|---|
| Mechanistic (NPE) | 0.88 | -0.20 | 0.43 |
| Hybrid | 1.32 | +0.39 | 0.64 |
| Gradient boosting | 1.40 | +0.48 | 0.69 |
| Covariate mixed model | 0.58 | -0.98 | 0.32 |
| Last observed value | 1.09 | +0.12 | 0.60 |

Net benefit (× 100, true positives per 100 visits) at threshold probability:

| Strategy | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Mechanistic (NPE) | +3.61 | +2.22 | +1.05 | -1.27 |
| Hybrid | +3.90 | +2.80 | +2.43 | +1.61 |
| Gradient boosting | +3.87 | +2.51 | +1.44 | +1.20 |
| Covariate mixed model | +4.03 | +2.42 | +0.00 | -1.69 |
| Last observed value | +4.21 | +2.16 | +1.31 | +0.52 |
| Treat all | +2.47 | -2.95 | -15.81 | -32.36 |
| Treat none | +0.00 | +0.00 | +0.00 | +0.00 |

Δ net benefit × 100, reference minus comparator (95 % CI):

| Comparator | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Hybrid | -0.29 (-1.49 to +1.04) | -0.58 (-1.28 to +0.44) | -1.38 (-2.49 to -0.26) | -2.89 (-4.43 to -1.35) |
| Gradient boosting | -0.26 (-1.52 to +1.05) | -0.29 (-1.22 to +0.85) | -0.39 (-1.64 to +1.12) | -2.47 (-4.13 to -0.67) |
| Covariate mixed model | -0.43 (-1.46 to +0.36) | -0.20 (-1.20 to +0.61) | +1.05 (-0.13 to +2.23) | +0.41 (-1.42 to +2.25) |
| Last observed value | -0.61 (-1.64 to +0.35) | +0.06 (-0.67 to +1.02) | -0.26 (-1.51 to +1.25) | -1.80 (-3.41 to -0.30) |
| Default (treat all or none) | +1.13 (-0.61 to +2.57) | +2.22 (+0.20 to +4.38) | +1.05 (-0.85 to +3.22) | -1.27 (-3.04 to +0.68) |

### 5y: 38 visits, 2 events — skipped

