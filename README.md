<h1>
  <img src="assets/nephroq_logo.png" alt="NephroQ logo" width="40">
  NephroQ
</h1>

## A mechanistic digital twin for Type 2 Diabetes → Chronic Kidney Disease

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-supported-blue)
![SciPy](https://img.shields.io/badge/SciPy-supported-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
[![Web app](https://img.shields.io/badge/web%20app-runs%20in%20your%20browser-0b69a3)](https://danpc11.github.io/nephroq/)
![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Danpc11/nephroq/blob/main/risk_notebook.ipynb)

A calibratable, nonlinear mechanistic model of renal function (eGFR) progression
in type 2 diabetes. It projects the trajectory of eGFR **and of albuminuria**, and
the time to a **modeled eGFR < 15 mL/min/1.73 m² threshold** — a kidney-function
threshold, **not** a prediction of when dialysis would actually start (real KRT
initiation depends on symptoms, labs and clinical judgment).

**Why "NephroQ":** `q` is the hyperfiltration feedback exponent — how strongly
the structural hazard rises with the load on the remaining functional capacity
before it saturates. It does not by itself make decline accelerate (with the
trial calibration it never does; see *How the model works*). It is a
**population-level structural parameter**: the repository's own experiments show
`q` is close to unidentifiable from routine clinical data (see
[Per-patient personalization](#per-patient-personalization-ai)). Individual
heterogeneity is therefore captured not through `q` but through a **personal
injury-rate multiplier**, which *is* recoverable. That is a more useful — and
more honest — claim than "we estimate each patient's `q`".

---

## Table of contents

- [**Workflow**](#Workflow)
- [Quick start (2 minutes)](#quick-start-2-minutes)
- [How the model works](#how-the-model-works)
- [**Per-patient personalization (AI)**](#per-patient-personalization-ai)
- [**The digital-twin system**](#the-digital-twin-system)
- [Where the parameters come from](#where-the-parameters-come-from)
- [**Using your own data**](#using-your-own-data) ← start here to calibrate
- [Optional: calibrating with MIMIC-IV](#optional-calibrating-with-mimic-iv)
- [Validation: check the model yourself](#validation-check-the-model-yourself)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)

---
## Workflow

![lung-nematic repository workflow](assets/nefroq_workflow.png)
---

## Quick start (2 minutes)

**You do not need any data to run NephroQ.** It ships with parameters anchored to
published clinical trials, so it works out of the box.

```bash
git clone https://github.com/Danpc11/nephroq.git
cd nephroq
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # or requirements-lock.txt to reproduce exactly

streamlit run app_web.py          # interactive app (English / Spanish)
# or, with nothing to install: https://danpc11.github.io/nephroq/
```

Click one of the **four example patients** in the sidebar to see the model's
behavior without typing anything. For a guided 7-minute walkthrough aimed at
clinicians, see [`docs/CLINICIAN_DEMO.md`](docs/CLINICIAN_DEMO.md).

**No installation at all:** open
[`risk_notebook.ipynb` in Colab](https://colab.research.google.com/github/Danpc11/nephroq/blob/main/risk_notebook.ipynb)
and run all cells. The code is hidden; you just get the controls.

### Using the model from Python

```python
import sys; sys.path.insert(0, "src")
import model_core as core

t, egfr, uacr, t_threshold = core.simulate_trajectory_v2(
    egfr0=47.7,      # baseline eGFR (mL/min/1.73m2)
    a1c=8.1,         # HbA1c (%)
    uacr0=145.0,     # baseline UACR (mg/g)
    sbp=142.0,       # systolic blood pressure (mmHg)
    u=0.0,           # 0 = untreated, 1 = renoprotective therapy (SGLT2i / ACEi-ARB)
    years=15,
)
print(f"eGFR<15 reached at {t_threshold:.1f} years")
print(f"UACR goes {uacr[0]:.0f} -> {uacr[-1]:.0f} mg/g")
```

Set `u=1.0` for the treated counterfactual of the same patient. Note that
**albuminuria is an output**, not an input held constant: it rises as nephrons are
lost, and falls under treatment.

---

## How the model works

A low-dimensional ODE for the surviving fraction of functional nephrons `N`:

```
dN/dt = -N * h(N)

h(N) = k0
     + k_hf * structural(N)          hyperfiltration (dominant at low UACR)
     + k_alb * log(1 + UACR(t)/30)   albuminuric (dominant at high UACR)
     + metabolic(HbA1c, SBP)
```

Four ideas do the work:

1. **Hyperfiltration feedback.** As functional capacity is lost, the remaining
   units are loaded more and the hazard rises — with exponent `q` — until it
   **saturates** (a surviving nephron raises its single-nephron GFR ~3x, not
   without limit; saturation begins near eGFR 44). Whether this makes eGFR
   decline *accelerate* is a quantitative question: it does only where the
   hazard's elasticity to eGFR is below −1, which needs `q` above ~2 and happens
   only above eGFR ≈ 36–40 (`src/dynamics_regimes.py`; derivation in
   `docs/MODEL_DOCUMENTATION.md` §2.6).
2. **Two coexisting insults.** A structural (hyperfiltration) term and a separate
   albuminuric term, each with its own coefficient. The patient's own UACR decides
   which dominates: low UACR → structural, high UACR → albuminuric. This is what
   lets one parameter set describe both a near-normoalbuminuric primary-care
   population and the macroalbuminuric populations of the SGLT2i trials.
3. **No terminal collapse.** Every hazard term is bounded, so the model has no
   finite-time collapse or bifurcation; below the saturation point the decline
   decelerates for every parameter value.
4. **Endogenous albuminuria.** UACR is a *consequence* of glomerular
   hypertension, not an external driver. The model predicts its trajectory — and
   predicts that renoprotective therapy lowers it ~29% immediately (SGLT2i trials
   published **31–35%**).

**The feedback exponent `q` is population-dependent at the population level**
(`q ≈ 2.9` on progressing CKD in MIMIC-IV, k-fold CV 3%, vs 1.52 in the trials),
but it is weakly identified per patient, and its numerical value depends on how
the load is defined (`1/N` here; the per-unit filtration `N^(α−1)` gives an
exactly equivalent model with `q` five times larger). Read it as a shape
parameter of the hazard, not as a biological constant — see
`docs/MODEL_DOCUMENTATION.md` §2.2 and §2.6.

Full mathematical specification: [`docs/MODEL_DOCUMENTATION.md`](docs/MODEL_DOCUMENTATION.md).

---

## Per-patient personalization (AI)

The app is used one patient at a time — but a population model gives every
patient with the same eGFR the same future. **If you supply a few past
creatinine values, NephroQ infers that patient's own parameters.**

Two patients with an identical eGFR of 55 today:

The headline output is the **injury rate**, not `q`:

| History | Inferred injury rate | Modeled time to eGFR<15 |
|---|---|---|
| Falling fast (85 → 55 over 3 years) | **2.01×** population | **5.4 years** |
| Nearly flat (58 → 55 over 3 years) | **0.44×** population | **> 20 years** |
| *(no history — population model)* | *1.00×* | *13.9 years for **both*** |

### How it works

A neural network solves the **inverse problem**: given a handful of noisy eGFR
measurements, it infers the patient's personal injury rate (and, as a diagnostic
only, an estimate of `q`). The **forward projection is still the mechanistic
ODE**, run with the **population `q`** and the patient's inferred injury rate — the
network never predicts the trajectory itself. This is a hybrid model, not a black
box: its output is a physically meaningful number.

The estimator is trained **entirely on simulations from the mechanistic model**
(*amortized / simulation-based inference*), so **no patient data is required to
train it**.

The estimator is **not** committed to the repo. It is derived entirely from
simulations of the mechanistic model, so on first use (or whenever it is missing,
or unloadable because your scikit-learn pickles differently) it is **trained on
demand** (~13 s) and cached to `calibration/personalizer.pkl` for instant starts
thereafter. So the first request pays a one-time ~13 s cost; every later one is
instant. Nothing to fetch, nothing to break — and no stale binary pickle to keep
in sync with your scikit-learn version.

```bash
cd src
python personalize.py --train      # retrain + validate explicitly
python personalize.py              # validate the shipped estimator
```

### Does it earn its place?

Validated on 400 held-out virtual patients, forecasting eGFR **5 years past the
last visit**, with the personalizer **exactly as the app runs it** (population
`q`, inferred injury rate). Each virtual patient carries its own true `q`, so
fixing `q` at the population value is itself under test.

| Method | Forecast RMSE (mL/min/1.73 m²) | Speed per patient |
|---|---|---|
| Population parameters (no personalization) | 16.01 | — |
| **Amortized network (deployed)** | **10.33** (−35 %) | 0.9 ms |
| Least squares, injury rate only (fair classical rival) | 11.27 (−30 %) | 4.4 ms |

Personalization earns its place: about a third less forecast error than the
population model. Against the fair classical rival — one-parameter least
squares solving the same problem — the network is modestly more accurate and
about 5× faster. Two diagnostic rows printed by `python personalize.py` show why
the structural exponent is left at its population value in this path: a
two-parameter least-squares fit that also chases `q` does worse (12.24), because
`q` is not identifiable and fitting it spends the noise budget on the wrong
parameter.

What this deployed estimator does **not** give is honest uncertainty: its
ensemble spread is far too narrow (see the next section). The full Bayesian
personalizer below fixes that.

### Full Bayesian personalization (research module)

`src/npe_posterior.py` infers the patient's **full posterior** over the feedback
exponent `q`, the log injury rate and the true (noise-free) baseline eGFR, by
**amortized neural posterior estimation**: a GRU reads the visit sequence
directly (any number of visits, any spacing), and a conditional neural spline
flow returns the posterior. It is trained once on 200 000 virtual patients
(~9 min on 2 CPU cores) and then answers in milliseconds. The forecast is the
**posterior predictive**: every posterior draw, including the uncertain `q`, is
projected with the mechanistic ODE. Nothing is fixed that the data cannot pin
down; the unidentifiable exponent is integrated over instead.

The benchmark (`python benchmark_posterior.py`) scores every method on 300
held-out virtual patients (2–9 visits over 0.5–8 years, noise SD 6; injury-rate
box 0.02–6×, model v2.1) against an **exact Bayesian posterior** computed by
brute force on a 3-D grid under the same prior and likelihood:

| Method | Forecast RMSE | 90 % interval coverage | CRPS | ms / patient |
|---|---|---|---|---|
| Population parameters | 27.33 | — | — | — |
| MLP ensemble (current app) | 12.44 | **30 %** | 7.55 | 2.6 |
| Least squares, rate only | 11.67 | — | — | 5.0 |
| Least squares, rate + baseline eGFR | 10.98 | — | — | 186 |
| **NPE (posterior predictive)** | **9.44** | **90 %** | **4.02** | 53 |
| NPE with `q` fixed at population (ablation) | 10.50 | 83 % | 5.00 | — |
| Exact posterior (grid reference) | 9.69 | 90 % | 4.11 | 959 |

![Posterior benchmark](results/posterior_benchmark.png)

Three results:

1. **The neural posterior matches the exact one** in accuracy and calibration
   (RMSE 9.44 vs 9.69; 90 % intervals cover 90 % in both) at ~1/18 of the cost.
   Its simulation-based calibration ranks (panels a–c) are consistent with
   uniform (SBC p 0.55, 0.09 and 0.18 for `q`, log rate and baseline eGFR).
2. **The current MLP ensemble is badly overconfident**: its nominal 90 %
   intervals contain the truth 30 % of the time (panel d). Ensemble spread is not
   a posterior.
3. **Integrating over `q` beats fixing it.** Replacing the posterior draws of `q`
   by the population value raises the error from 9.44 to 10.50 and drops the
   90 % coverage to 83 %. `q` is weakly identified per patient (the data shrink
   its prior variance by only 4–12 %), but the forecast still needs its
   uncertainty.

Honest limits of this module: it is trained on simulations of *this* model, so
it inherits every assumption of the model; the network contracts `q` more than
the exact posterior (12 % vs 4 %); on the wider box the grid reference's SBC
test for the log injury rate fails (p = 0.01), so at this grid resolution it is
a reference for the forecast rather than for that marginal; the baseline-eGFR
intervals cover 86 %; and the app still uses the MLP ensemble until the module is
wired in. The fit to real patients is tested by the MIMIC-IV validation below. Install with `pip install -r requirements-npe.txt`.

### Patient-level validation on real trajectories (MIMIC-IV)

`src/validate_mimic_patients.py` runs the patient-level protocol on the MIMIC-IV
cohort built by `mimic_loader.py`: each eGFR series is thinned to one median
value per 90 days, every method personalizes on the **first 2 years** after the
confirmed index and nothing later, and held-out visits are scored at ~1, ~3 and
~5 years after the last observed visit (one visit per patient per horizon). The
split is **temporal** (the most recent `anchor_year_group`s are the test set)
when `patients.csv.gz` is given.

**Temporal integrity.** Each trajectory is cut at the forecast origin *before*
anything is computed; the index is confirmed and every covariate is taken from
the observed window only, and missing covariates are imputed with training
medians. A test rewrites all data after the origin and checks that nothing
before it changes. The report includes a cohort-selection table (included vs
excluded) and a provenance block (commit, model-configuration hash, cohort hash,
network-weight hashes, package versions).

Only the training patients are used to learn four things, in order: a
**Student-t measurement-noise model** (fitted to short-interval eGFR differences
by matching simulated differences of two Student-t errors; it absorbs acute
spikes), a **stage-1 neural posterior** under the uniform prior
box, a **population prior** over (`q`, log injury rate) by empirical Bayes over
the stage-1 draws (`population_prior.py`), and a **stage-2 neural posterior
retrained on simulations from that prior**. The mechanistic network is never
fitted to MIMIC trajectories; only the noise model and the population prior are
estimated from them. On top, a **hybrid** adds a gradient-boosting correction
learned on the residuals of the stage-2 forecast.

Sixteen methods are compared on the same visits: population model, last
observed value (persistence, with the training patients' change by horizon as
its predictive distribution), per-patient OLS and Theil–Sen slopes, an
empirical-Bayes random-slope model, a **covariate mixed model in the style of
[Gregorich et al. 2023](https://doi.org/10.1001/jamanetworkopen.2023.1870)**
(age, sex, HbA1c, log2 UACR and systolic pressure, each with its interaction
with time; random intercept and slope updated from the whole window), one-parameter least squares (searching the
same injury-rate range as the NPE prior), the MLP ensemble, NPE under the
uniform prior, NPE reweighted to the learned prior, NPE retrained on it (with
measurement noise only, and with a **between-visit deviation**), an ablation
with `q` fixed at the prior mean, a **q-pooled network** (retrained under the
learned prior with `q` collapsed onto its population mean) with its own
deviation, the same with a **level-dependent drift** of the deviation (the
mechanistic reference since v0.19.2), the hybrid and gradient boosting. The deviation term is the observation model's account of
what short-interval pairs cannot see: over years the observed eGFR wanders
(intercurrent illness, acute injury and recovery, muscle mass, treatment) in
ways the monotone mechanistic state cannot follow, so a held-out visit is
modelled as latent eGFR + measurement noise + a Gaussian deviation whose
variance grows linearly with the time since the last observation; its two
parameters are fitted by maximum likelihood on the training patients' held-out
visits, which the networks never read. The drift gives that deviation a mean
Δt·(c0 + c1·(e − 60)/30 + c2·max(e − 90, 0)/10), with e the last observed
eGFR, fitted jointly with the variance: three interpretable coefficients that
absorb the level-dependent bias of the mechanistic forecast. The intervals of gradient boosting and
the hybrid are recalibrated with cross-fitted standardized residuals (folds by patient).

Scores: RMSE, MAE, bias, interval coverage and CRPS by horizon, AUC and Brier
for eGFR < 30, and patient-bootstrap CIs of the differences in RMSE, MAE, CRPS,
90 % coverage and AUC against the v0.19.1 mechanistic reference (NPE with
deviation) and against gradient boosting, and the metrics Gregorich et al.
report (R², calibration slope and concordance C by horizon) for comparability. Diagnostics: posterior contraction and
`q`–rate correlation on the test patients (identifiability), bootstrap stability
of the learned mixture (K chosen among 1–3), and the selection flow by
exclusion reason with the fraction of recorded deaths. Sensitivity runs fix the
noise model (`--noise-scale`, `--noise-df`) and write tagged outputs (`--tag`).

Run it where MIMIC lives (credentialed access required; see
`docs/MIMIC_COMPLIANCE.md`). Both networks are trained and cached on first use:

```bash
cd src
python mimic_loader.py --mimic-dir <mimic>/hosp --out ../data/_mimic_cohort.tsv
python validate_mimic_patients.py --cohort ../data/_mimic_cohort.tsv \
    --patients <mimic>/hosp/patients.csv.gz
```

It writes per-patient rows to a `.csv` in the output directory (they must stay
on that machine) and the **aggregate** report `mimic_patient_validation.md` and
`.png`, which are the only outputs that may be shared. On a compute node, set
`NEPHROQ_OUT_DIR` (see *Running analyses on a compute node*).

**Result** (v0.19.2–0.19.3; injury-rate box 0.02–6×, cross-fitted intervals, cohort
built with blood-only lab items; MIMIC-IV 3.1; 8 662 training and 855
temporally held-out test patients; 1 254 held-out visits, all horizons pooled;
full report in [`results/mimic_patient_validation.md`](results/mimic_patient_validation.md),
ablations and noise-sensitivity runs in [`results/mimic_ablations.md`](results/mimic_ablations.md)):

| Method | RMSE | MAE | Bias | 90 % coverage | CRPS | AUC, eGFR < 30 |
|---|---|---|---|---|---|---|
| Population parameters | 18.32 | 13.55 | +2.32 | — | — | — |
| Last observed value | 16.05 | 11.10 | +3.70 | 87 % | 8.16 | 0.867 |
| MLP ensemble (current app) | 16.63 | 12.25 | +1.08 | 62 % | 9.54 | 0.886 |
| Mixed-model slope (empirical Bayes) | 20.53 | 14.20 | −1.45 | 73 % | 10.83 | 0.847 |
| Covariate mixed model (Gregorich 2023 style) | 16.64 | 11.67 | −0.69 | 86 % | 8.71 | 0.876 |
| NPE, learned prior + deviation (v0.19.1 reference) | 16.69 | 11.64 | −1.09 | 84 % | 8.68 | 0.853 |
| NPE, `q` pooled + deviation | 15.92 | 11.22 | −0.69 | 84 % | 8.38 | 0.866 |
| NPE, `q` pooled + deviation with level-dependent drift (pre-specified) | 15.69 | 11.14 | −0.42 | 85 % | 8.27 | 0.863 |
| NPE, `q` fixed at the trial value + deviation | 15.23 | 10.76 | +0.61 | 85 % | 8.06 | — |
| **NPE, `q` fixed at the trial value + deviation with drift (reference, v0.20.4)** | 15.10 | 10.74 | +0.73 | 85 % | 8.00 | 0.878 |
| **Hybrid (NPE + residual correction)** | 14.50 | **10.46** | +1.78 | **88 %** | **7.63** | **0.881** |
| Gradient boosting (trained on MIMIC) | **14.48** | 10.51 | +1.74 | 87 % | 7.65 | **0.881** |

**v0.20.4: `q` is taken from the trials.** Retraining the networks with seeds 1 and 2
showed that the empirical-Bayes population mean of `q`, on which the pre-specified
reference pools, depends on the network seed (1.96, 2.89, 1.94); with seed 1 that
reference's RMSE rose to 19.45 on MIMIC-IV and 13.05 on the Thai cohort. A multi-start
EM experiment showed it is not a local optimum: `q` is not identifiable from routine
eGFR, so its fitted mean is network noise. The reference is now the posterior with `q`
fixed at the trial-calibrated 1.52 (Amendment 3 of the plan, decided before any of its
results; the pre-specified variant is still reported). Over seeds 0–2 its RMSE is
15.10–15.18 on MIMIC-IV and 10.63–10.72 on the Thai cohort. It trails gradient boosting
on MIMIC-IV (ΔRMSE +0.62, +0.16 to +1.10) and beats the last observed value (−0.95,
−1.62 to −0.34). Seed reports: `results/seeds/`; table in `docs/RESULTS_REPORT.md` §9.
The bullets below describe the v0.19–0.20.3 analyses that led there.

![MIMIC-IV patient-level validation](results/mimic_patient_validation.png)

- **Inferring `q` per patient hurts.** Replacing each patient's `q` by the
  population mean lowers RMSE against the v0.19.1 reference (bootstrap ΔRMSE
  −1.32 to −0.36, ΔCRPS −0.55 to −0.11), and does so in every run: with K = 1,
  with the v0.17 noise scale and with Gaussian noise
  ([`results/mimic_ablations.md`](results/mimic_ablations.md)). A 2-year window
  barely constrains `q` (contraction 0.25 under the learned prior), so its
  posterior adds variance, not information. The principled version, a network
  retrained under the learned prior with `q` collapsed onto its mean (1.96), does
  as well (ΔRMSE −1.21 to −0.40).
- **The mechanistic forecast over-predicts decline at low eGFR and
  under-predicts it at high eGFR.** At 3 years the bias of the `q`-fixed
  forecast is −4 to −10 between 30 and 60 and +10 above 90; gradient boosting
  shows no such pattern. The drift learned on the training patients is
  +1.2 mL/min/1.73 m² per year at a last eGFR of 30, +0.4 at 60 and −0.7 at 105.
  With it the **mechanistic reference** (`q` pooled + drift) beats the v0.19.1
  reference (ΔRMSE −1.47 to −0.61, ΔCRPS −0.60 to −0.22), with bias −0.42 and
  85 % coverage, and it remains behind gradient boosting (ΔRMSE +0.62 to +1.82).
  It is **not distinguishable from carrying the last value forward** (ΔRMSE −0.36,
  −1.08 to +0.28), which has lower CRPS (8.16 vs 8.27) but over-predicts by +3.7.
  The drift says the hazard is too steep at moderate eGFR and too flat above
  90 (where part of the high values reflect low muscle mass or hyperfiltration).
- **Re-shaping the hazard is rejected on evidence**
  ([`results/hazard_shape_check.md`](results/hazard_shape_check.md); 2 000
  training patients, each shape refitted on CREDENCE's placebo arm). Flatter
  shapes forecast MIMIC better (q 1 with S_SAT 2: RMSE 15.00 vs 15.87, bias
  −1.11 vs −2.46) but under-predict the placebo slopes of DAPA-CKD (−3.43 vs
  published −3.84) and EMPA-KIDNEY (−2.40 vs −2.75), which the trial shape
  reproduces (−3.65, −2.77); steeper shapes do the opposite. The window
  likelihood itself prefers steeper shapes, and the bias by eGFR band persists
  under every shape. The level-dependent bias is therefore read as an effect of
  observation and care (regression to the mean, hospital sampling), which the
  drift of the observation model absorbs, and the trial-calibrated hazard is
  kept.
- **Against the published comparator.** The covariate mixed model ties with the
  v0.19.1 reference (ΔRMSE −0.76 to +0.65). In Gregorich's metrics the
  mechanistic reference reaches R² 0.76 / 0.47 / 0.48 at 1 / 3 / 5 years
  (covariate mixed model 0.75 / 0.38 / 0.30, gradient boosting 0.78 / 0.59 /
  0.52), calibration slopes 0.93 / 0.77 / 0.76 and C 0.85 / 0.76 / 0.74.
  Gregorich et al. report R² 0.70 → 0.58 and C 0.83 → 0.79 from year 2 to 5 in
  their external validation, from one baseline eGFR in a research cohort; MIMIC
  is noisier hospital data, so the numbers are not directly comparable.
- **Composite event and the published risk equation.** At 114 of the 1 254
  held-out visits eGFR had fallen ≥ 40 % from the last observed value or below
  15. Against the 4-variable Kidney Failure Risk Equation (hazard ratios of
  Tangri et al. 2011, validated in 2016; used as a ranking only, since its
  outcome is kidney failure), among visits whose last eGFR was below 60, compared
  **within each horizon** (the KFRE gives one score per patient for every horizon,
  so pooling horizons favours the methods): at 1 year (306 visits, 42 events) KFRE
  AUC 0.783, mechanistic reference 0.841 (ΔAUC −0.006 to +0.121), covariate mixed
  model +0.010 to +0.113; at 3 years (136 visits, 27 events) KFRE 0.726,
  mechanistic reference 0.647 (−0.188 to +0.039), gradient boosting 0.797
  (+0.005 to +0.149). The 5-year horizon has 2 events and is not compared. With
  27–42 events per cell no method is clearly better than the KFRE. Most UACR
  values are imputed (measured in 91 of 451 visits).
- Forcing K = 1 changes little (`q` pooled + drift: RMSE 15.43, CRPS 8.11 vs
  15.69 and 8.27 with the K = 3 chosen by held-out likelihood).
- **The over-predicted decline of v0.17 is mostly gone.** With the box widened
  to 0.02× the bias is −0.85 at 1 year, −1.77 at 3 years and +1.33 at 5 years
  (v0.17: −1.5 and −3.3).
- **The between-visit deviation fixes most of the under-coverage**: variance
  39.3 + 20.8·Δt (SD 7.8 at 1 year, 10.1 at 3 years), fitted on training
  patients' held-out visits, raises 90 % coverage from 70 % to 84 % (85 % at
  1 year, 83 % at 3) and lowers CRPS from 9.01 to 8.68 without changing the
  point forecast. Coverage is still a few points below nominal. The
  measurement-noise fit (Student-t, scale 3.10, df at the 2.5 limit) is heavier
  tailed than any allowed Student-t.
- The **hybrid** is statistically indistinguishable from gradient boosting on
  every metric (ΔRMSE −0.19 to +0.23; ΔCRPS −0.16 to +0.09; ΔAUC −0.012 to
  +0.020). On this cohort the mechanistic stage adds no measurable accuracy to a
  well-tuned data-driven model; its value is that every forecast is produced
  through an interpretable, simulable model. No superiority is claimed.
- **Population prior**: three components are chosen by held-out marginal
  likelihood (0.028, 0.063, 0.069 per patient for K = 1, 2, 3). 65 %
  [59–71 %, 30 bootstrap refits] are slow (median injury rate 0.08×, well
  inside the new floor), 25 % [20–30 %] intermediate (1.46×, wide: SD of log
  rate 1.13, bootstrap 0.72–2.24×) and 10 % [4–13 %] fast (4.84×). Mean `q`
  is 1.9–2.0 in all three: the components differ in injury rate, not in `q`.
  The wide intermediate component reaches within two SDs of the 6× ceiling, so
  the report flags possible truncation at the top. A better-fitting mixture is
  evidence of heterogeneity, not of discrete phenotypes; its sensitivity to the
  noise model is still to be tested.
- **Identifiability** on the test patients: the data contract the prior
  variance of `q` by 7 % (uniform prior) and 25 % (learned prior), and of the
  log injury rate by 40 % and 57 %; the median posterior correlation between
  them is −0.11. How fast decline divides between injury rate and `q` remains
  weakly identified.
- The 5-year horizon has only 38 held-out visits; its numbers are indicative.

### External validation on a Thai outpatient CKD cohort

Every component learned on the 8 662 MIMIC-IV training patients (noise model,
population prior, the three posterior networks, between-visit deviation and drift,
gradient boosting, hybrid, both mixed models) was **frozen** and applied, with no
refitting or recalibration, to a public outpatient cohort from Thammasat University
Hospital, Thailand, 2018–2022
([Anumas et al. 2025, *Renal Failure*](https://doi.org/10.1080/0886022X.2025.2593732)).
The plan, including three questions, was committed before any forecast
(`docs/EXTERNAL_VALIDATION_PLAN.md`). The data have no licence for redistribution:
download them from the authors' repository; only aggregate reports are kept here
(`results/external_validation_thai*.md`).

```bash
cd src
python validate_external.py --cohort ../data/_mimic_cohort.tsv \
    --patients /path/to/mimic-iv/hosp/patients.csv.gz --thai-dir /path/to/thai_repo
# sensitivity analyses: --uacr missing --tag _uacr_missing ; --all-patients --tag _all
```

Primary population: patients with diabetes, 923 → 537 eligible under the MIMIC rules,
530 held-out visits at 1 year and 321 at 3 (no patient reaches the 5-year horizon).
eGFR is CKD-EPI 2021; UACR is available only as the albuminuria category (A1/A2/A3 →
10/95/600 mg/g) and HbA1c is not recorded (MIMIC training median).

Pre-specified reference (`q` pooled, empirical Bayes), answers as registered:

| Pre-specified question | Diabetes, UACR category | UACR missing | All 1 218 patients |
|---|---|---|---|
| 1. Pooled 90 % coverage of the mechanistic reference ≥ 80 % | 93 % | 93 % | 92 % |
| 2. ΔRMSE vs gradient boosting (MIMIC: +1.21, +0.62 to +1.82) | +0.15 (−0.43 to +0.71) | +0.39 (−0.21 to +0.94) | +0.32 (−0.05 to +0.69) |
| 3. ΔAUC vs KFRE, composite event, last eGFR < 60, at 1 year | +0.008 (−0.018 to +0.029) | +0.003 (−0.009 to +0.017) | −0.001 (−0.023 to +0.019) |
| 3. … at 3 years | −0.028 (−0.105 to +0.053) | −0.027 (−0.103 to +0.053) | −0.000 (−0.054 to +0.055) |

Amended reference (`q` fixed at the trial value, v0.20.4; Amendment 3):

| Question | Diabetes, UACR category | UACR missing | All 1 218 patients |
|---|---|---|---|
| 1. Coverage | 92 % | 92 % | 93 % |
| 2. ΔRMSE vs gradient boosting (MIMIC: +0.62, +0.16 to +1.10) | −0.00 (−0.46 to +0.41) | CI −0.23 to +0.62 | CI −0.24 to +0.35 |
| 3. ΔAUC vs KFRE at 1 year / 3 years | +0.005 (−0.020 to +0.025) / −0.027 (−0.097 to +0.044) | +0.003 / −0.022 | −0.002 / +0.005 |

Question 3 is answered within each horizon: the KFRE gives a patient one score for every
horizon, so pooling horizons (as first planned, and reported in v0.20.3) favoured every
method. That correction, and folds by patient for the interval recalibration of gradient
boosting and the hybrid, are recorded as amendments in the plan (v0.20.4).

- **Calibration transports.** Coverage stays at 92–93 % (90 % nominal) and the
  calibration slope is 0.99 at 1 and 3 years.
- **The gap to gradient boosting shrinks** from +1.21 on MIMIC to an interval that
  includes zero in all three analyses (exploratory, as pre-specified). Pooled RMSE:
  mechanistic reference 10.72 (pre-specified variant 10.88), gradient boosting 10.72,
  hybrid 10.60.
- **Against the KFRE: comparable, not better**, within each horizon and in every
  analysis.
- **The last observed value** is close at 1 year and falls behind at 3 (pooled 11.27 vs
  10.72; Δ −0.55, −1.07 to +0.00; 3 years −1.22, −2.24 to −0.31): it over-predicts by
  4.5 mL/min/1.73 m² because it cannot fall.
- **Subgroups** (`results/subgroup_failure_thai.md`): more accurate than gradient
  boosting at last eGFR < 30 (Δ −1.98, −3.15 to −0.83; same direction on MIMIC-IV,
  −0.51, −2.16 to +0.91); CIs unadjusted for ~25 comparisons. Two thirds of the
  largest errors are shared by every method: abrupt changes no forecast anticipates.
- **Clinical utility** (decision curves, not pre-specified; `results/decision_curve_*.md`):
  for the composite event every forecasting method has positive net benefit over treating
  everyone or no one at 1 year (Thai, 10 % threshold: +5.4 per 100 visits, +4.2 to +6.3),
  and none beats another or a KFRE recalibrated in-sample. The mechanistic event
  probabilities are the best calibrated in the large (observed/expected 0.87–1.29), while
  gradient boosting under-predicts the Thai composite events (1.61 and 2.09).
- Limits: one hospital, 2 years of observed window then ≤ 3 years of follow-up;
  UACR and HbA1c are coarse or absent; treatments are not modelled.

All results, with the manuscript figures (`results/figures/`), the seed runs, the
subgroup and failure analyses on both cohorts, the limitations and the TRIPOD+AI mapping,
are gathered in **[`docs/RESULTS_REPORT.md`](docs/RESULTS_REPORT.md)**:

```bash
cd src
python subgroup_failure.py --rows RUN_rows.csv --thai-dir /path/to/thai_repo --tag thai
python decision_curve.py --rows "MIMIC-IV=M_rows.csv" "Thai cohort=T_rows.csv"
python manuscript_figures.py --mimic-rows M_rows.csv --mimic-cohort ../data/_mimic_cohort.tsv \
    --thai-rows T_rows.csv --thai-dir /path/to/thai_repo --out ../results/figures
```

### Honest limits

- **`q` is essentially unidentifiable from routine data** (R² ≈ 0.0) — and no
  assay fixes that, cystatin C included. Almost all of the benefit comes from
  inferring the patient's **injury rate**, which *is* recovered well. Treat a
  reported `q` as indicative only. On MIMIC-IV, pooling `q` at the population
  mean forecasts better than inferring it per patient (v0.19.2), and the fitted
  population mean itself depends on the network seed, so the reference takes `q`
  from the trials (v0.20.4).

### What to measure (you do not need cystatin C)

Simulation experiments on parameter recovery of the patient's injury rate:

| Measurement strategy | Rate recovery (R²) |
|---|---|
| Creatinine only, short history | 0.48 |
| + cystatin C | 0.67 |
| **+ duplicate creatinine per visit, long history** | **0.71** |
| + cystatin C *and* long history | 0.75 |

**The single most valuable thing is the TIME SPAN of the history, not the number
of measurements.** The same 4–6 creatinine values spread over 4–8 years recover
the rate three times better (R² 0.59) than the same number crammed into 1–2 years
(0.18) — and better than 10–14 values inside a short window (0.34).

Practical consequence: **pull the patient's old creatinine results from the
chart.** They already exist, they cost nothing, and they beat buying a new assay.

Serial **UACR does not help** (R² 0.47 vs 0.48). In this model albuminuria is a
deterministic function of the same latent state, so it adds no independent
information — and it carries large biological noise.
- It needs **≥ 3 measurements spanning ≥ 9 months**. With less, the app says so
  and falls back to population parameters rather than inventing a
  personalization.
- It is trained on simulations from *this* model, so it inherits every assumption
  the model makes. It infers "the parameters that best explain these points
  **under this model**", not ground truth.

---

## The digital-twin system

Beyond a single projection, NephroQ carries a set of layers that turn the
mechanistic model into a longitudinal, clinically-framed digital twin. Each layer
is data-and-orchestration only — the biology stays in `model_core.py`.

**Longitudinal patient state** (`patient_state.py`). A `PatientState` holds a
patient's history as an ordered list of `Visit`s, each lab a `Measured` value that
records its unit, source, and whether it was observed or imputed. This is the
object a twin is built around, and it is fed by a clinical data layer
(`clinical_data.py`) that loads CSV/TSV, reconciles column-name synonyms, reports
per-field **missingness**, and **flags out-of-range values instead of silently
trusting or dropping them**. FHIR/OMOP adapters are declared but not faked.

**Continuous update** (`digital_twin.py`). A twin is not projected once and frozen.
Each new visit runs `forecast → observe → score the previous forecast →
re-personalize → new forecast`, and it keeps the prediction-vs-observation trace —
the raw material for earning (or losing) trust over time.

**Treatment scenarios** (`treatment_engine.py`). Named drugs (SGLT2 inhibitor,
RAAS inhibitor, finerenone, GLP-1 RA), each with its own mechanism, evidence base,
and uncertainty range, combining multiplicatively so a regimen never exceeds full
blockade. This is **scenario evaluation, not treatment recommendation** — every
scenario is shown with the population its effect was estimated in.

**Acute events** (`acute_events.py`). AKI episodes are modelled as transient
deflections *on top of* the chronic trajectory (`eGFR_observed = eGFR_chronic −
D(t)`), so `N(t)` stays monotonic; an episode can raise the patient's
susceptibility afterward, and a recovering low value can be flagged so it is not
mistaken for a chronic baseline. The **acute haemodynamic dip** of drug initiation
is part of the core model (below), because it persists for as long as the drug is
taken.

**Full predictive uncertainty** (`uncertainty.py`). The band decomposes into five
sources — population, personalization, measurement, future covariates, and
structural model error — kept separate so the interface can say *why* a projection
is uncertain, and therefore what would reduce it.

**Clinical outputs** (`clinical_outputs.py`). KDIGO-framed quantities a clinician
reasons with: P(≥40% eGFR decline), P(G4), P(G5) by horizon, time to G3b/G4/G5,
probability of rapid progression, expected category change, and a referral flag.
It reports P(eGFR<15), **never a "dialysis start date"**.

**Clinical safety** (`clinical_safety.py`). The twin knows when not to trust
itself: verdicts of `prediction_available`, `prediction_with_caution`,
`insufficient_data`, `out_of_validated_domain`, or `do_not_use_for_scenarios`,
each with specific reasons, always shown with the model's provenance and a
`research use — not prospectively validated` label.

---

## Where the parameters come from

NephroQ resolves parameters across **three tiers**, highest priority first. The
app always displays which one is active.

| Tier | Source | When it is used |
|---|---|---|
| 1. Private | `.streamlit/secrets.toml` | If you have your own clinical-cohort calibration |
| 2. MIMIC-IV | `calibration/mimic_calibration.json` | Only if **you** generated it locally (see below) |
| 3. **Default (ships with the repo)** | **Published clinical trials** | **Automatically — no data required** |

**The default tier is trial-anchored.** Progression is fixed by the placebo arms
of **CREDENCE** and **EMPA-KIDNEY**; treatment effects and the acute dip by
**CREDENCE**. Then **DAPA-CKD is predicted out-of-sample**: its acute eGFR change,
chronic and total eGFR slopes and UACR reduction all land inside the published
95% CIs. No patient-level data is needed,
because the anchors are published aggregate results.

---

## Using your own data

**This is the recommended way to calibrate NephroQ for your population.** You do
**not** need MIMIC-IV. Any longitudinal cohort with repeated creatinine works.

### 1. Format your data as a TAB-separated file (`.tsv`)

One row per visit, per patient:

```
patient_id	time_years	egfr	hba1c	uacr	sbp
P001	0.0	58.2	8.4	180	145
P001	0.6	55.1	8.1	210	142
P001	1.4	51.7	8.6	260	148
P002	0.0	72.4	7.2	45	132
```

Tabs, not commas: clinical exports routinely contain commas inside fields
(free-text sites, `"Apellido, Nombre"`), which silently corrupt a CSV. A
comma-separated file still works — the delimiter is sniffed from the header —
but tabs are what this expects.

| Column | Meaning | Required |
|---|---|---|
| `patient_id` | any stable identifier | yes |
| `time_years` | years since that patient's index visit (first = 0) | yes |
| `egfr` | mL/min/1.73 m2 (CKD-EPI 2021; see `src/egfr_measurement.py`) | yes |
| `hba1c` | % | recommended |
| `uacr` | mg/g | recommended |
| `sbp` | mmHg | recommended |

Missing covariates are allowed (leave the cell empty). A missing **baseline**
covariate is filled with the **cohort's baseline median** — never with that
patient's own later visits, which would leak the future into a baseline forecast —
and the fraction imputed is **reported**, not hidden. But `uacr` carries a large share of the
hazard, so a cohort with poor UACR coverage will not identify its weight well.

**Minimum per patient:** at least 4 eGFR measurements spanning at least 180 days.
Shorter trajectories cannot constrain the curvature.

### 2. Calibrate and validate

```bash
cd src
CKD_DATA=../data/my_cohort.tsv python mvp_calibration.py
```

This fits the model, compares it against a linear-slope baseline, tests whether it
discriminates progressors, and writes a one-page report to
`results/validation_report.md` you can hand to clinical collaborators.

### 3. Read the diagnostics before trusting anything

The calibration prints an explicit quality verdict. If it reports
`quality_status = warning`, **the app refuses to use those parameters** and falls
back to the trial-anchored defaults unless you explicitly opt in. That is
deliberate: a warning printed above a plot does not undo the plot.

It will tell you, loudly, about: an optimizer that never moved off its initial
guess, a chi2/n far from 1, a cohort where most "patients" do not actually
decline, and how much of your covariate data was imputed.

---

## Optional: calibrating with MIMIC-IV

MIMIC-IV is **one option among several, not a requirement.** NephroQ ships and runs
without it. It is a useful large public testbed — but it is an ICU/hospital
database, which brings real problems (see [Limitations](#limitations)).

### You must request access yourself — we cannot give you the data

MIMIC-IV is a **credentialed** dataset. This repository contains **no patient
data**, and no MIMIC-derived file is ever committed (see `.gitignore`). To use it:

1. Create a [PhysioNet](https://physionet.org/) account.
2. Complete the required **CITI "Data or Specimens Only Research"** training.
3. Sign the MIMIC-IV **Data Use Agreement** and become credentialed.
4. Download MIMIC-IV v3.1 yourself.

See [`docs/MIMIC_COMPLIANCE.md`](docs/MIMIC_COMPLIANCE.md) for the handling rules
this project follows. **Please do not ask the authors for the data, and do not
redistribute it.**

### Running the calibration

The data never leaves your machine.

```bash
cd src
python calibrate_mimic.py --mimic-dir /path/to/mimiciv/3.1/hosp --chronic-only
```

It writes `calibration/mimic_calibration.json`, which the app then picks up
automatically (tier 2). That file is **git-ignored** — it is yours to keep, or to
share "upon reasonable request" in a publication.

Useful flags:

```bash
--chronic-only        # keep only net-declining, lower-volatility trajectories
--cv-folds 5          # K-fold CV: is each parameter even IDENTIFIABLE from this cohort?
--n-jobs -1           # use every core (see below) -- results are IDENTICAL to serial
--n-bootstrap 200     # 15 = smoke test ONLY; 100-200 preliminary; 500-1000 for a manuscript
--keep-cohort        # KEEP the cohort file (TSV) -- otherwise it is deleted after the fit
--from-cohort path   # reuse it, skipping the slow re-read of labevents.csv.gz
```

**Speed.** The fit integrates one ODE per patient per residual evaluation, so a full
run on thousands of patients is expensive. Two things make it tractable:

- the predictor integrates **straight onto the visit times** rather than onto a dense
  grid it then interpolates — ~**7× faster**, and numerically identical (<10⁻⁶ mL/min);
- `--n-jobs` splits the patients across cores. They are independent, and the residual
  vector is reassembled in the **original patient order**, so the optimizer sees exactly
  what it would have seen serially. A regression test asserts the two agree to 10⁻⁹.

Do a cheap diagnostic run before committing to a long one:

```bash
python calibrate_mimic.py --from-cohort ../data/_mimic_cohort.tsv \
    --chronic-only --n-jobs -1 --n-bootstrap 0 --max-patients 800
```

Then audit whatever it produces **before** trusting it:

```bash
python audit_calibration.py
```

---

## Validation: check the model yourself

The model is validated against **published randomized trials**, and the test is
built so it **can fail**.

```bash
cd src
python insilico_trial.py       # in-silico replication of 3 trials
```

Four parameters are fitted on **CREDENCE** only (progression scale on the placebo
arm, treatment effect on the chronic slope, anti-albuminuric effect on the UACR
reduction, and the **fractional acute dip** on the week-3 eGFR change), with
**EMPA-KIDNEY** anchoring the saturation ceiling, then **frozen**. Everything else is
predicted from the trials' published baseline characteristics alone. The measured
eGFR on treatment is `G_MAX·N^α·(1 − dip·u·(1 − e^(−t/τ)))`: the dip lowers what is
measured, persists while the drug is taken, and leaves the filtering capacity and
the hazard untouched (the injury-side effect of the same haemodynamic change is
`eff_hf`). A fractional dip predicts an absolute dip proportional to baseline eGFR,
which trials enrolled at different eGFR can falsify.

| Predicted endpoint | Model | Published (95 % CI) | |
|---|---|---|---|
| DAPA-CKD (T2D), acute change to week 2 | −2.44 | −2.61 (−3.06 to −2.16) | PASS |
| DAPA-CKD (T2D), chronic slope difference | 2.23 | 2.26 (1.88 to 2.64) | PASS |
| DAPA-CKD (T2D), **total slope difference** | **1.18** | 1.18 (0.79 to 1.56) | PASS |
| DAPA-CKD (T2D), UACR reduction | 31.0 % | 35.1 % (30.6 to 39.4) | PASS |
| CREDENCE, total slope difference (not fitted) | 1.56 | 1.52 (1.11 to 1.93) | PASS |
| EMPA-KIDNEY, acute change to month 2 | −2.05 | −2.12 (−2.41 to −1.83) | PASS |
| EMPA-KIDNEY, chronic slope difference | 1.66 | 1.37 (1.16 to 1.59) | FAIL |

The fitted dip (5.8 %) matches the 6 % (5–6 %) fractional dip EMPA-KIDNEY reported.
The one miss is informative: EMPA-KIDNEY is only ~46 % diabetic and less
albuminuric, and its absolute benefit was smaller in exactly those patients; a model
calibrated on albuminuric type 2 diabetes over-predicts it. Because the dip is paid
up front, the total-slope benefit over 2–3 years is about half the chronic one,
as in the trials.

The run writes `results/insilico_trial_report.md`.

```bash
python -m pytest tests -q      # 221 tests
```

---

## Running analyses on a compute node

Every analysis script writes its reports and figures to `results/` by default.
On a machine that only *runs* analyses (a cluster node), point them outside the
clone so the clone stays identical to the remote and `git pull` never collides
with generated files:

```bash
export NEPHROQ_OUT_DIR=/path/outside/the/repo/nephroq_runs   # e.g. in ~/.bashrc
```

Precedence is `--out-dir` (on `benchmark_posterior.py`, `validate_mimic_patients.py`
and `insilico_trial.py`) > `NEPHROQ_OUT_DIR` > `results/`. The files committed under
`results/` are updated deliberately from the aggregate reports, never as a side
effect of a run. Per-patient outputs from MIMIC-IV must stay on the node.

---

To cap the cores an analysis may use (shared node), set `NEPHROQ_THREADS`, or
pass `--threads` to `validate_mimic_patients.py` or `benchmark_posterior.py`.
The cap applies to network training and inference (torch), to the BLAS
libraries and to scikit-learn's gradient boosting (OpenMP), and is exported to
child processes:

```bash
export NEPHROQ_THREADS=40 OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 OPENBLAS_NUM_THREADS=40
```


## Repository structure

```
nephroq/
├── app_web.py                  # interactive app (English / Spanish)
├── risk_notebook.ipynb         # Colab notebook (Nature-style figures)
├── requirements.txt
├── src/
│   │  # -- core model --
│   ├── model_core.py           # THE model — single source of truth (two-term hazard)
│   ├── egfr_measurement.py     # CKD-EPI 2021/2012 (creatinine / cystatin / combined)
│   ├── i18n.py                 # UI strings (EN/ES) + example patients
│   │  # -- calibration & validation --
│   ├── insilico_trial.py       # falsifiable validation against 3 published trials
│   ├── mvp_calibration.py      # calibrate + validate on YOUR data
│   ├── calibrate_mimic.py      # optional: calibrate on MIMIC-IV
│   ├── mimic_loader.py         # optional: MIMIC-IV cohort builder
│   ├── measurement_strategy.py # what is worth measuring (simulation experiments)
│   ├── audit_calibration.py    # gate: reproduce published placebo arms or don't ship
│   ├── external_validation.py  # external cohorts (CRIC): population + patient-level
│   │  # -- personalization & the digital twin --
│   ├── personalize.py          # per-patient AI (amortized inference; personalizes s_i)
│   ├── npe_posterior.py        # full Bayesian personalization (neural posterior, optional)
│   ├── benchmark_posterior.py  # NPE vs exact posterior vs classical baselines
│   ├── fast_sim.py             # vectorized copy of the hazard, for simulation-based inference
│   ├── outputs.py              # where scripts write (--out-dir > $NEPHROQ_OUT_DIR > results/)
│   ├── dynamics_regimes.py     # when eGFR decline accelerates (derivation + regime map)
│   ├── make_synthetic_cohort.py # public synthetic cohort in the MIMIC loader format (CI)
│   ├── population_prior.py     # empirical-Bayes population prior over the NPE draws
│   ├── validate_mimic_patients.py # patient-level validation on MIMIC-IV (19 methods, composite event vs KFRE)
│   ├── validate_external.py    # frozen MIMIC-IV components scored on the Thai outpatient cohort
│   ├── subgroup_failure.py     # subgroup (bias) and failure analysis of a finished validation
│   ├── manuscript_figures.py   # manuscript figures 1–4 and figure_numbers.json
│   ├── decision_curve.py       # decision-curve analysis and event-probability calibration (Figure 5)
│   ├── hazard_shape_check.py   # alternative hazard shapes: MIMIC forecasts vs trial placebo slopes
│   ├── patient_state.py        # longitudinal PatientState / Visit (with provenance)
│   ├── clinical_data.py        # load CSV/TSV → PatientState; missingness, quality flags
│   ├── digital_twin.py         # continuous update: forecast → observe → re-personalize
│   ├── treatment_engine.py     # per-drug scenario engine (SGLT2i/RAASi/finerenone/GLP1)
│   ├── acute_events.py         # AKI episodes + SGLT2i hemodynamic dip
│   ├── uncertainty.py          # five-source predictive-uncertainty decomposition
│   ├── clinical_outputs.py     # KDIGO risk probabilities, category times, referral flag
│   └── clinical_safety.py      # when NOT to trust the twin (safety verdicts)
├── tests/                      # 221 tests
├── docs/
│   ├── MODEL_DOCUMENTATION.md  # mathematical specification
│   ├── TRIAL_DATA_PROVENANCE.md# every trial value, its source, verification status
│   ├── CLINICIAN_DEMO.md       # clinician demo script
│   ├── MIMIC_COMPLIANCE.md     # data-handling rules
│   ├── WEB_DEPLOYMENT.md       # free deployment
│   └── CHANGELOG.md
├── calibration/                # cached estimators (trained on demand); your MIMIC JSON (git-ignored)
└── docker/Dockerfile
```

There is **one model**, in `model_core.py` — it is the only place with hazard
mathematics, with one documented exception: `fast_sim.py` re-expresses the same
hazard in vectorized form so that simulation-based inference can integrate
hundreds of thousands of patients at once. A test pins it to `model_core`
(maximum disagreement < 0.01 mL/min/1.73 m² across the prior). The app, the calibration scripts, the validation, and every
digital-twin module call that same simulator; the twin layers orchestrate and hold
data, they never re-implement the biology. That separation is what keeps each
component testable and the whole system auditable.

---

## Limitations

Read before citing. These are not boilerplate.

- **Not validated on a prospective clinical cohort.** Trial anchoring is
  aggregate-level. The one patient-level external validation is retrospective, on
  537 Thai outpatients with diabetes from a single hospital (see *External
  validation on a Thai outpatient CKD cohort*). External validation against CRIC is
  scaffolded (`external_validation.py`), pending the individual-level trajectories. The
  population-level check compares against CRIC's **published** diabetic-subgroup
  slope (−2.7 mL/min/1.73 m²/yr, AJKD 2020); it locates CRIC relative to the
  calibrated regime and is not a pass/fail validation of the twin.
- **MIMIC-IV index dates.** The default is now a KDIGO-style *confirmed* index
  (`--index-strategy confirmed`): a baseline eGFR must still hold at ≥90 days, which
  excludes most acute presentations. This mitigates — but does not eliminate — the
  single biggest threat to any hospital-database calibration.
- **The metabolic weights (HbA1c, SBP) are not identifiable** from a
  near-normoalbuminuric cohort and are anchored to the trials rather than reported
  as MIMIC estimates.
- **The KFRE comparison is exploratory**, using a proxy outcome (a ≥ 40 % fall
  or eGFR ≤ 15 at a visit) rather than treated kidney failure, and few events per
  horizon.
- **Trial values were transcribed from the literature.** They have now been
  **verified against the primary PDFs** (see `docs/TRIAL_DATA_PROVENANCE.md`); two
  minor transcription errors were found and corrected. Figure read-offs still carry
  the usual reading uncertainty.

**Resolved since earlier versions** (noted so stale copies of this list are not
trusted): the acute haemodynamic dip of treatment initiation is part of the core
model and is tested against three trials (`model_core.acute_factor`,
`insilico_trial.py`);
the uncertainty band now decomposes five sources into a genuine predictive interval
(`uncertainty.py`), not just parameter spread.

### Maturity (TRL)

NephroQ is at **TRL 4** — components validated in a controlled setting: the
integrated system runs, is calibrated on MIMIC-IV, passes a falsifiable in-silico
trial replication, and is covered by 221 tests. It is **not** TRL 5: that requires
validation on real data from the target population, which is exactly what the
pending CRIC individual-level data (and, later, an IMSS-like cohort) would provide.
Every calibration ships with a `research use — not prospectively validated` label.

---

## Citation

See [`CITATION.cff`](CITATION.cff).

## Web app

The same Streamlit app runs at **https://danpc11.github.io/nephroq/** with nothing to
install. It is served by GitHub Pages and runs through
[stlite](https://github.com/whitphx/stlite) (Streamlit on Pyodide/WebAssembly), so
Python executes in the visitor's browser: **nothing typed into the app is sent to a
server.** The first visit downloads Python and its libraries (about 30–60 s), and the
first personalization from a measurement history trains a small estimator in the
browser (up to 1–2 min). `web/index.html` lists the files the page mounts;
`tests/test_web_app.py` fails if the app starts importing a local module the page
does not mount. The workflow `.github/workflows/pages.yml` publishes it on every push
to `main` that touches the app (one-time setup: *Settings → Pages → Source: GitHub
Actions*).

## License

NephroQ is free for **academic research, teaching and other noncommercial use**
under the [PolyForm Noncommercial License 1.0.0](LICENSE), which also covers use by
educational institutions, public research and health organizations and government
institutions. **Commercial use needs a separate license** from the authors: see
[`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md). Releases up to v0.19.3 were
distributed under the MIT License, and copies obtained under them keep those terms.
Anything derived from MIMIC-IV remains bound by the PhysioNet Credentialed Health
Data License (research use only), whatever the software license.
