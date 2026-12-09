# Decision-curve analysis and calibration of event probabilities: Thai cohort

Source rows: `external_validation_thai_v0204_rows.csv` (per-visit rows stay on the analysis machine). Mechanistic reference: `npe_qtrial_drift`. Net benefit = TP/n − FP/n × pt/(1 − pt), in true positives per visit; a model is useful at threshold pt only where its net benefit exceeds both treating everyone and treating no one (net benefit 0). One held-out visit per patient and horizon; horizons with fewer than 10 events or non-events are skipped. The KFRE (4-variable linear predictor, Tangri 2011) predicts kidney failure, not these events, so for the composite it is turned into a probability by a logistic regression fitted **in this cohort**: an optimistic, best-case KFRE. Δ = reference minus comparator; 'default' = the better of treat-all and treat-none. Patient-bootstrap 95 % CIs (1 000 resamples), not adjusted for the number of thresholds and comparators.

## ≥ 40 % fall or eGFR ≤ 15, last eGFR < 60

### 1y: 256 visits, 42 events (prevalence 16.4 %)

Calibration of the predicted probabilities (O/E = observed / expected events; intercept with logit p as offset, 0 is ideal; slope, 1 is ideal):

| Method | O/E | Intercept | Slope |
|---|---|---|---|
| Mechanistic (NPE) | 0.99 | -0.02 | 2.10 |
| Hybrid | 1.31 | +0.44 | 2.11 |
| Gradient boosting | 1.61 | +0.69 | 2.16 |
| Covariate mixed model | 0.68 | -0.73 | 2.15 |
| Last observed value | 0.80 | -0.39 | 2.47 |

Net benefit (× 100, true positives per 100 visits) at threshold probability:

| Strategy | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Mechanistic (NPE) | +13.30 | +12.50 | +11.82 | +11.83 |
| Hybrid | +14.33 | +13.24 | +12.50 | +11.05 |
| Gradient boosting | +13.98 | +13.59 | +11.82 | +8.43 |
| Covariate mixed model | +13.01 | +10.72 | +9.57 | +9.60 |
| Last observed value | +12.46 | +11.37 | +12.11 | +12.61 |
| KFRE, recalibrated in-sample | +14.02 | +13.32 | +11.72 | +10.10 |
| Treat all | +12.01 | +7.12 | -4.49 | -19.42 |
| Treat none | +0.00 | +0.00 | +0.00 | +0.00 |

Δ net benefit × 100, reference minus comparator (95 % CI):

| Comparator | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Hybrid | -1.03 (-1.93 to -0.43) | -0.74 (-1.95 to +0.87) | -0.68 (-1.76 to +0.69) | +0.78 (-1.28 to +3.07) |
| Gradient boosting | -0.68 (-2.01 to +0.66) | -1.09 (-2.82 to +0.70) | +0.00 (-1.27 to +1.66) | +3.40 (+0.50 to +6.64) |
| Covariate mixed model | +0.29 (-0.60 to +0.86) | +1.78 (+1.26 to +2.30) | +2.25 (+0.20 to +4.10) | +2.23 (+0.45 to +4.02) |
| Last observed value | +0.84 (-0.14 to +1.48) | +1.13 (+0.56 to +1.74) | -0.29 (-2.05 to +1.17) | -0.78 (-2.57 to +1.01) |
| KFRE, recalibrated in-sample | -0.72 (-1.64 to +0.49) | -0.82 (-2.08 to +0.69) | +0.10 (-1.56 to +1.86) | +1.73 (-0.33 to +3.85) |
| Default (treat all or none) | +1.30 (+0.33 to +1.95) | +5.38 (+4.17 to +6.34) | +11.82 (+7.52 to +15.62) | +11.83 (+7.59 to +16.41) |

### 3y: 162 visits, 43 events (prevalence 26.5 %)

Calibration of the predicted probabilities (O/E = observed / expected events; intercept with logit p as offset, 0 is ideal; slope, 1 is ideal):

| Method | O/E | Intercept | Slope |
|---|---|---|---|
| Mechanistic (NPE) | 1.29 | +0.42 | 1.09 |
| Hybrid | 1.68 | +0.76 | 1.62 |
| Gradient boosting | 2.09 | +1.03 | 1.13 |
| Covariate mixed model | 0.68 | -0.75 | 1.09 |
| Last observed value | 1.03 | +0.04 | 1.55 |

Net benefit (× 100, true positives per 100 visits) at threshold probability:

| Strategy | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Mechanistic (NPE) | +21.93 | +19.00 | +13.73 | +9.52 |
| Hybrid | +22.90 | +17.83 | +13.58 | +9.52 |
| Gradient boosting | +21.54 | +14.47 | +10.19 | +5.64 |
| Covariate mixed model | +22.77 | +19.14 | +12.81 | +9.17 |
| Last observed value | +22.68 | +18.93 | +15.43 | +12.87 |
| KFRE, recalibrated in-sample | +22.22 | +19.34 | +15.12 | +10.41 |
| Treat all | +22.68 | +18.38 | +8.18 | -4.94 |
| Treat none | +0.00 | +0.00 | +0.00 | +0.00 |

Δ net benefit × 100, reference minus comparator (95 % CI):

| Comparator | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Hybrid | -0.97 (-2.92 to +0.36) | +1.17 (-1.10 to +4.05) | +0.15 (-2.62 to +3.24) | +0.00 (-3.35 to +3.44) |
| Gradient boosting | +0.39 (-1.75 to +2.76) | +4.53 (+0.89 to +8.71) | +3.55 (-0.31 to +7.72) | +3.88 (-0.97 to +9.08) |
| Covariate mixed model | -0.84 (-2.76 to +0.49) | -0.14 (-2.81 to +1.99) | +0.93 (-4.48 to +5.87) | +0.35 (-5.91 to +6.26) |
| Last observed value | -0.75 (-2.70 to +0.55) | +0.07 (-2.68 to +2.19) | -1.70 (-5.71 to +2.01) | -3.35 (-8.29 to +1.23) |
| KFRE, recalibrated in-sample | -0.29 (-2.11 to +1.56) | -0.34 (-3.02 to +2.13) | -1.39 (-5.25 to +2.16) | -0.88 (-6.26 to +4.06) |
| Default (treat all or none) | -0.75 (-2.70 to +0.55) | +0.62 (-2.13 to +2.68) | +5.56 (-0.31 to +10.49) | +9.52 (+3.61 to +14.29) |

## eGFR < 30, patients ≥ 30 at the end of the window

### 1y: 445 visits, 24 events (prevalence 5.4 %)

Calibration of the predicted probabilities (O/E = observed / expected events; intercept with logit p as offset, 0 is ideal; slope, 1 is ideal):

| Method | O/E | Intercept | Slope |
|---|---|---|---|
| Mechanistic (NPE) | 0.82 | -0.28 | 1.28 |
| Hybrid | 0.95 | -0.06 | 1.40 |
| Gradient boosting | 1.04 | +0.05 | 1.46 |
| Covariate mixed model | 0.64 | -0.66 | 1.44 |
| Last observed value | 0.74 | -0.41 | 2.23 |

Net benefit (× 100, true positives per 100 visits) at threshold probability:

| Strategy | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Mechanistic (NPE) | +4.36 | +3.12 | +2.08 | +1.80 |
| Hybrid | +4.40 | +3.15 | +2.30 | +1.96 |
| Gradient boosting | +4.32 | +3.47 | +2.58 | +1.86 |
| Covariate mixed model | +4.22 | +3.40 | +2.13 | +0.29 |
| Last observed value | +4.21 | +3.45 | +2.13 | +2.22 |
| Treat all | +0.41 | -5.12 | -18.26 | -35.15 |
| Treat none | +0.00 | +0.00 | +0.00 | +0.00 |

Δ net benefit × 100, reference minus comparator (95 % CI):

| Comparator | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Hybrid | -0.04 (-0.11 to +0.04) | -0.02 (-0.40 to +0.52) | -0.22 (-0.84 to +0.56) | -0.16 (-1.19 to +1.03) |
| Gradient boosting | +0.05 (-0.27 to +0.59) | -0.35 (-0.60 to -0.12) | -0.51 (-1.46 to +0.51) | -0.06 (-1.16 to +1.09) |
| Covariate mixed model | +0.14 (+0.06 to +0.22) | -0.27 (-1.15 to +0.40) | -0.06 (-0.96 to +0.67) | +1.51 (+0.51 to +2.60) |
| Last observed value | +0.15 (+0.04 to +0.27) | -0.32 (-1.20 to +0.35) | -0.06 (-0.84 to +0.62) | -0.42 (-1.54 to +0.61) |
| Default (treat all or none) | +3.95 (+2.45 to +4.10) | +3.12 (+1.30 to +5.34) | +2.08 (+0.28 to +4.33) | +1.80 (-0.03 to +4.01) |

### 3y: 272 visits, 30 events (prevalence 11.0 %)

Calibration of the predicted probabilities (O/E = observed / expected events; intercept with logit p as offset, 0 is ideal; slope, 1 is ideal):

| Method | O/E | Intercept | Slope |
|---|---|---|---|
| Mechanistic (NPE) | 1.04 | +0.06 | 1.02 |
| Hybrid | 1.15 | +0.20 | 1.34 |
| Gradient boosting | 1.22 | +0.29 | 1.10 |
| Covariate mixed model | 0.66 | -0.74 | 0.92 |
| Last observed value | 0.90 | -0.15 | 1.61 |

Net benefit (× 100, true positives per 100 visits) at threshold probability:

| Strategy | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Mechanistic (NPE) | +8.77 | +7.97 | +4.32 | +3.47 |
| Hybrid | +9.25 | +7.39 | +5.15 | +4.25 |
| Gradient boosting | +8.67 | +7.03 | +4.78 | +3.94 |
| Covariate mixed model | +9.13 | +7.76 | +3.95 | +2.36 |
| Last observed value | +9.35 | +7.92 | +4.87 | +3.47 |
| Treat all | +6.35 | +1.14 | -11.21 | -27.10 |
| Treat none | +0.00 | +0.00 | +0.00 | +0.00 |

Δ net benefit × 100, reference minus comparator (95 % CI):

| Comparator | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| Hybrid | -0.48 (-1.35 to +0.00) | +0.57 (-0.25 to +1.76) | -0.83 (-1.93 to +0.46) | -0.79 (-2.10 to +0.58) |
| Gradient boosting | +0.10 (-0.41 to +1.06) | +0.94 (-0.29 to +2.49) | -0.46 (-1.38 to +0.64) | -0.47 (-2.47 to +1.52) |
| Covariate mixed model | -0.37 (-1.53 to +0.45) | +0.20 (-0.98 to +1.14) | +0.37 (-2.11 to +2.48) | +1.10 (-1.58 to +3.63) |
| Last observed value | -0.58 (-1.72 to +0.25) | +0.04 (-0.94 to +0.69) | -0.55 (-2.30 to +1.01) | -0.00 (-1.89 to +1.68) |
| Default (treat all or none) | +2.42 (+1.18 to +3.29) | +6.82 (+4.53 to +7.68) | +4.32 (+1.19 to +8.00) | +3.47 (+0.42 to +7.04) |

