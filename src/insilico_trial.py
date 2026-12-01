"""
================================================================================
IN-SILICO TRIAL REPLICATION  ·  NephroQ
================================================================================
A falsifiable test of the SHIPPED model (model_core, v2) against published
randomized trials.

DESIGN -- it is built so the model CAN fail:

  1. FIT 4 parameters on CREDENCE (S_SAT anchored by EMPA-KIDNEY) only:
       - a progression scale, anchored on the PLACEBO arm;
       - a treatment-effect scale, anchored on the chronic-slope benefit;
       - a direct anti-albuminuric effect, anchored on the 31% UACR drop;
       - the fractional acute dip, anchored on the week-3 eGFR change.
  2. FREEZE them.
  3. PREDICT DAPA-CKD (type-2-diabetes subgroup) out-of-sample, from its
     published baseline characteristics alone. No parameter is left to turn.

Agreement on the trials used for fitting is guaranteed by construction and is
NOT evidence. All the evidential weight is on DAPA-CKD.

ACUTE, CHRONIC AND TOTAL SLOPE:
SGLT2 inhibitors cause an acute haemodynamic eGFR dip followed by slower
long-term decline; the published "total slope" (baseline to end of treatment)
mixes both. The model carries the dip as a fractional fall of the measured eGFR
on initiation (model_core.acute_factor), separate from the structural injury
terms. Each trial is scored on its own windows: the acute change (baseline to
week 2, week 3 or month 2, as published), the chronic slope (from the end of the
acute window to the end of treatment) and the total slope (baseline to end of
treatment). The dip is fitted on CREDENCE's acute change only, so DAPA-CKD's
acute change and total slope and EMPA-KIDNEY's acute change are predictions:
a FRACTIONAL dip implies an absolute dip proportional to baseline eGFR, which
the three trials, enrolled at different eGFR, can falsify.

The trial characteristics and outcomes below are transcribed from the literature
and were NOT independently verified. Re-check them against the primary papers
before publication. Sources are given per trial.

Usage:
    python insilico_trial.py            # full replication
    python insilico_trial.py --n 2000   # larger virtual cohorts
================================================================================
"""
import os
import argparse
import numpy as np

import model_core as core
from model_core import N_of_egfr
import fast_sim
import outputs

HERE = os.path.dirname(os.path.abspath(__file__))

# Public research calibration (same parameters the app ships with).
# Base (unscaled) hazard parameters; the progression `scale` below is what the
# trial placebo arms actually pin down.
K_HF_BASE = 0.0141
W_BASE = np.array([0.0144, 0.0180, 0.0108])   # [HbA1c, UACR, SBP]

# ------------------------------------------------------------------------------
# TRIAL SPECIFICATIONS
# ------------------------------------------------------------------------------
# Baseline characteristics are used to generate a VIRTUAL COHORT matching the
# trial's enrolment criteria. `chronic_slope_diff` is the published between-group
# difference in the CHRONIC eGFR slope (treatment minus placebo, positive =
# treatment declines more slowly), in mL/min/1.73m2 per year.
TRIALS = {
    "CREDENCE": dict(
        drug="canagliflozin (SGLT2i)",
        population="type 2 diabetes + albuminuric CKD",
        n_randomized=4401,
        duration_years=2.5,
        # enrolment: eGFR 30-<90, UACR 300-5000 mg/g, HbA1c 6.5-12%
        egfr_mean=56.2, egfr_sd=18.2, egfr_range=(30.0, 90.0),
        uacr_median=927.0, uacr_log_sd=1.0, uacr_range=(300.0, 5000.0),
        hba1c_mean=8.3, hba1c_sd=1.3,
        sbp_mean=140.0, sbp_sd=15.6,
        age_mean=63.0, age_sd=9.2, frac_male=0.66,
        chronic_slope_diff=2.74, chronic_slope_ci=None,
        total_slope_diff=1.52, total_slope_ci=(1.11, 1.93),
        # acute change baseline -> week 3: canagliflozin -3.72, placebo -0.55
        # (CREDENCE slope analysis; tabulated in PMC7846621, Table 1)
        acute_window_years=3.0 / 52.0, acute_diff=-3.17, acute_ci=None,
        placebo_slope=-4.59,   # placebo arm has NO acute dip, so total ~ chronic
        # Placebo-subtracted geometric-mean UACR reduction at week 26.
        # Canagliflozin lowered UACR by 31% (95% CI 27-36). Source: post hoc
        # analysis of CREDENCE (PMC7790219).
        uacr_reduction_pct=31.0, uacr_reduction_ci=(26.0, 35.0),
        source="Perkovic et al., NEJM 2019 (NCT02065791); slope analyses per "
               "CREDENCE secondary/post-hoc reports. Total-slope diff 1.52 "
               "(95% CI 1.11-1.93).",
        role="CALIBRATION",
    ),
    "DAPA-CKD (T2D subgroup)": dict(
        drug="dapagliflozin (SGLT2i)",
        population="CKD with type 2 diabetes",
        n_randomized=2906,          # T2D subgroup of 4304
        duration_years=2.4,
        # enrolment: eGFR 25-75, UACR 200-5000 mg/g
        egfr_mean=43.1, egfr_sd=12.4, egfr_range=(25.0, 75.0),
        uacr_median=949.0, uacr_log_sd=1.0, uacr_range=(200.0, 5000.0),
        hba1c_mean=7.8, hba1c_sd=1.5,
        sbp_mean=137.0, sbp_sd=17.0,
        age_mean=62.0, age_sd=12.1, frac_male=0.67,
        # PRE-REGISTERED TARGET for the out-of-sample test:
        chronic_slope_diff=2.26, chronic_slope_ci=(1.88, 2.64),
        total_slope_diff=1.18, total_slope_ci=(0.79, 1.56),
        # acute change baseline -> week 2, T2D: -2.61 (95% CI -3.06 to -2.16)
        acute_window_years=2.0 / 52.0, acute_diff=-2.61, acute_ci=(-3.06, -2.16),
        # DAPA-CKD, T2D subgroup: dapagliflozin reduced UACR by 35.1%
        # (95% CI 30.6-39.4) vs placebo. Source: DAPA-CKD prespecified
        # albuminuria analysis (Heerspink et al.).
        uacr_reduction_pct=35.1, uacr_reduction_ci=(30.6, 39.4),
        placebo_slope=-3.84,   # DAPA-CKD placebo CHRONIC slope, T2D subgroup
                               # (Heerspink 2021, Fig 2A + p.747). The placebo arm
                               # receives no SGLT2i and thus has no acute dip, so
                               # this chronic slope is the correct comparator for
                               # the model's (dip-free) chronic slope.
        source="Heerspink et al., Lancet Diabetes Endocrinol 2021 (DAPA-CKD "
               "prespecified slope analysis, NCT03036150). T2D subgroup: chronic "
               "slope diff 2.26 (95% CI 1.88-2.64); total slope diff 1.18 "
               "(95% CI 0.79-1.56).",
        role="OUT-OF-SAMPLE TEST",
    ),
    "EMPA-KIDNEY": dict(
        drug="empagliflozin (SGLT2i)",
        population="broad CKD (~46% with type 2 diabetes)",
        n_randomized=6609,
        duration_years=2.0,
        # Enrolment: eGFR 20-<45 (any UACR), or eGFR 45-<90 with UACR >=200.
        # The trial's defining feature for us: MUCH lower baseline eGFR *and*
        # MUCH lower UACR than CREDENCE/DAPA-CKD -- orthogonal variation, which
        # is exactly what identifies the saturation ceiling separately from the
        # hazard scale.
        egfr_mean=37.3, egfr_sd=14.5, egfr_range=(20.0, 90.0),
        uacr_median=329.0, uacr_log_sd=1.6, uacr_range=(5.0, 5000.0),
        hba1c_mean=6.5, hba1c_sd=1.4,     # mixed diabetic/non-diabetic cohort
        sbp_mean=136.0, sbp_sd=18.0,
        age_mean=63.9, age_sd=13.9, frac_male=0.67,
        # chronic slope -1.37 vs -2.75; difference 1.37 (95% CI 1.16-1.59)
        # (EMPA-KIDNEY primary-kidney-disease analysis, Lancet Diabetes
        # Endocrinol 2024). Scored, with the population mismatch noted below.
        chronic_slope_diff=1.37, chronic_slope_ci=(1.16, 1.59),
        # acute change randomisation -> 2 months: -2.12 (95% CI -2.41 to -1.83),
        # a 6 % (5-6 %) dip (Lancet Diabetes Endocrinol 2024;12:39-50)
        acute_window_years=2.0 / 12.0, acute_diff=-2.12, acute_ci=(-2.41, -1.83),
        total_slope_diff=None, total_slope_ci=None,
        placebo_slope=-2.75,
        uacr_reduction_pct=None, uacr_reduction_ci=None,
        source="EMPA-KIDNEY prespecified secondary analysis (Lancet Diabetes "
               "Endocrinol 2023, PMID 38061371; NCT03594110): empagliflozin halved "
               "the chronic slope from -2.75 to -1.37 mL/min/1.73m2/yr (relative "
               "difference 50%, 95% CI 42-58).",
        role="CALIBRATION (second anchor: low eGFR, low UACR)",
        caveat="POPULATION MISMATCH: only ~46% of EMPA-KIDNEY had type 2 diabetes, "
               "while NephroQ is a T2D model. Its HbA1c mean is therefore an "
               "ASSUMED value for a mixed cohort. Use it as a progression anchor "
               "at low eGFR/UACR, not as a T2D efficacy target.",
    ),
}


def sample_cohort(spec, n, rng):
    """Generate a virtual cohort matching the trial's published baseline
    characteristics and enrolment bounds (truncated to the eligibility range)."""
    def trunc_normal(mean, sd, lo, hi):
        x = rng.normal(mean, sd, n)
        # resample out-of-range values rather than clipping (clipping piles mass
        # on the bounds and distorts the mean)
        for _ in range(50):
            bad = (x < lo) | (x > hi)
            if not bad.any():
                break
            x[bad] = rng.normal(mean, sd, int(bad.sum()))
        return np.clip(x, lo, hi)

    egfr = trunc_normal(spec["egfr_mean"], spec["egfr_sd"], *spec["egfr_range"])
    log_u = rng.normal(np.log(spec["uacr_median"]), spec["uacr_log_sd"], n)
    uacr = np.clip(np.exp(log_u), *spec["uacr_range"])
    hba1c = np.clip(rng.normal(spec["hba1c_mean"], spec["hba1c_sd"], n), 5.0, 14.0)
    sbp = np.clip(rng.normal(spec["sbp_mean"], spec["sbp_sd"], n), 95.0, 200.0)
    return dict(egfr=egfr, uacr=uacr, hba1c=hba1c, sbp=sbp)


def _params(scale, eff_met=0.0, eff_hf=0.0, eff_alb=0.0, base=None, acute_dip=0.0):
    """
    Model parameters = a base calibration with the fitted scales applied.

    `base` defaults to model_core's trial-anchored v2 parameters. Passing a
    different base (e.g. a MIMIC calibration) lets the auditor ask whether THOSE
    parameters can reproduce the published trials.
    """
    p = dict(base or core.TRIAL_CALIBRATION_V2)
    # k_alb is the key the hazard reads (model_core._k_alb_of); w_uacr is kept in
    # step for code that still reads it. Scaling only w_uacr would leave the
    # albuminuric term out of the progression scale.
    p.update(k_hf=K_HF_BASE * scale,
             w_a1c=W_BASE[0] * scale, k_alb=W_BASE[1] * scale, w_uacr=W_BASE[1] * scale,
             w_sbp=W_BASE[2] * scale,
             eff_met=eff_met, eff_hf=eff_hf, eff_alb=eff_alb, acute_dip=acute_dip)
    return p


def trial_arms(spec, scale, eff_met, eff_hf, eff_alb, n=400, seed=11, skip_years=0.15,
               base=None, acute_dip=0.0):
    """
    Run both arms of a virtual trial through the v2.1 model (vectorized over the
    cohort with fast_sim, which agrees with the LSODA reference to < 1e-3 mL/min).

    Returns, per arm, the mean acute eGFR change (baseline to the end of the
    trial's acute window), the chronic slope (end of the acute window to the end
    of treatment) and the total slope (baseline to the end of treatment), their
    between-arm differences, and the placebo-subtracted geometric-mean UACR
    reduction at week 26. The acute window is the trial's own
    (`acute_window_years`), or `skip_years` when the trial gives none. The UACR
    ratio is taken against the PRE-treatment baseline: the drug's direct effect
    is applied at t = 0, so dividing by the post-drug value would cancel it.
    """
    rng = np.random.default_rng(seed)
    c = sample_cohort(spec, n, rng)
    T = spec["duration_years"]
    ta = float(spec.get("acute_window_years") or skip_years)
    times = np.array([0.0, ta, 0.5, T])
    out = {}
    for u, arm in ((0.0, "placebo"), (1.0, "treated")):
        p = _params(scale, eff_met, eff_hf, eff_alb, base=base, acute_dip=acute_dip)
        obs = fast_sim.simulate_egfr(p["q"], 1.0, c["egfr"], c["hba1c"], c["uacr"], c["sbp"],
                                     times, dt=0.01, params=p, u=u)
        latent = obs / core.acute_factor(times, u, p)[None, :]
        N = core.N_of_egfr(latent)
        N0 = core.N_of_egfr(c["egfr"])
        uacr26 = c["uacr"] * (N0 / N[:, 2]) ** p.get("beta", core.BETA) * (1.0 - p["eff_alb"] * u)
        out[arm] = dict(acute=float(np.mean(obs[:, 1] - obs[:, 0])),
                        slope=float(np.mean((obs[:, 3] - obs[:, 1]) / (T - ta))),
                        total=float(np.mean((obs[:, 3] - obs[:, 0]) / T)),
                        uacr_ratio=float(np.exp(np.mean(np.log(uacr26 / c["uacr"])))))
    out["slope_diff"] = out["treated"]["slope"] - out["placebo"]["slope"]
    out["total_diff"] = out["treated"]["total"] - out["placebo"]["total"]
    out["acute_diff"] = out["treated"]["acute"] - out["placebo"]["acute"]
    out["uacr_reduction_pct"] = 100.0 * (1.0 - out["treated"]["uacr_ratio"]
                                         / out["placebo"]["uacr_ratio"])
    return out


def _solve(fn, target, lo, hi, iters=30):
    """Bisection on a monotone-decreasing function."""
    for _ in range(iters):
        m = 0.5 * (lo + hi)
        if fn(m) < target:
            hi = m
        else:
            lo = m
    return 0.5 * (lo + hi)


def fit(n=400, seed=11):
    """
    Fit 3 parameters on the CALIBRATION trials only.

    The saturation ceiling S_SAT is NOT fitted here: it is identified separately
    by anchoring the hazard on CREDENCE (mean eGFR 56) and scoring it on
    EMPA-KIDNEY (mean eGFR 37), which gives a clear optimum around 3-4 --
    consistent with the physiological ceiling on single-nephron hyperfiltration.
    It lives in model_core as S_SAT.
    """
    C = TRIALS["CREDENCE"]

    scale = _solve(lambda x: trial_arms(C, x, 0, 0, 0, n=n, seed=seed)["placebo"]["slope"],
                   C["placebo_slope"], 0.05, 6.0)

    def diff(sc):
        em, eh = min(0.45 * sc, 0.95), min(0.35 * sc, 0.95)
        return -trial_arms(C, scale, em, eh, 0.0, n=n, seed=seed)["slope_diff"]
    sc = _solve(diff, -C["chronic_slope_diff"], 0.0, 2.7)
    eff_met, eff_hf = min(0.45 * sc, 0.95), min(0.35 * sc, 0.95)

    eff_alb = _solve(
        lambda ea: -trial_arms(C, scale, eff_met, eff_hf, ea, n=n,
                               seed=seed)["uacr_reduction_pct"],
        -C["uacr_reduction_pct"], 0.0, 0.9)

    # the acute dip changes only the observed eGFR, so it is fitted last and
    # leaves the three structural parameters untouched
    acute_dip = _solve(
        lambda d: trial_arms(C, scale, eff_met, eff_hf, eff_alb, n=n, seed=seed,
                             acute_dip=d)["acute_diff"],
        C["acute_diff"], 0.0, 0.3)

    return dict(scale=scale, eff_met=eff_met, eff_hf=eff_hf, eff_alb=eff_alb,
                acute_dip=acute_dip)


ENDPOINTS = (  # (result key, spec value, spec CI, label, units)
    ("acute_diff", "acute_diff", "acute_ci", "acute eGFR change", "mL/min/1.73 m²"),
    ("slope_diff", "chronic_slope_diff", "chronic_slope_ci", "chronic slope diff", "mL/min/1.73 m²/y"),
    ("total_diff", "total_slope_diff", "total_slope_ci", "total slope diff", "mL/min/1.73 m²/y"),
    ("uacr_reduction_pct", "uacr_reduction_pct", "uacr_reduction_ci", "UACR reduction", "%"),
)


def _fitted_endpoints(name):
    """Endpoints a trial's parameters were fitted on (agreement there is not evidence)."""
    if name == "CREDENCE":
        return {"acute_diff", "slope_diff", "uacr_reduction_pct"}
    return set()


def run(n=400, seed=11, out_dir=None):
    f = fit(n=n, seed=seed)
    print("=" * 76)
    print("IN-SILICO TRIAL REPLICATION -- NephroQ (model_core v2.1)")
    print("=" * 76)
    print(f"\nFitted on CREDENCE (+ EMPA-KIDNEY anchors S_SAT={core.S_SAT}):")
    print(f"  progression scale={f['scale']:.3f}  eff_met={f['eff_met']:.3f}  "
          f"eff_hf={f['eff_hf']:.3f}  eff_alb={f['eff_alb']:.3f}  "
          f"acute_dip={f['acute_dip']:.3f}")

    results, n_pass, n_test = {}, 0, 0
    for name, spec in TRIALS.items():
        r = trial_arms(spec, f["scale"], f["eff_met"], f["eff_hf"], f["eff_alb"],
                       n=n, seed=seed + 12, acute_dip=f["acute_dip"])
        print(f"\n--- {name} [{spec['role']}] ---")
        pb = spec["placebo_slope"]
        print(f"  placebo chronic slope {r['placebo']['slope']:6.2f}   published {pb:6.2f}")
        for key, val, ci_key, label, _ in ENDPOINTS:
            target = spec.get(val)
            if target is None:
                continue
            ci = spec.get(ci_key)
            fitted = key in _fitted_endpoints(name)
            verdict = ""
            if ci and not fitted:
                ok = ci[0] <= r[key] <= ci[1]
                n_test += 1; n_pass += ok
                verdict = f"  [{ci[0]} to {ci[1]}]  {'PASS' if ok else 'FAIL'}"
            elif fitted:
                verdict = "  (fitted)"
            print(f"  {label:<22s} {r[key]:7.2f}   published {target:7.2f}{verdict}")
        results[name] = r

    print(f"\n>>> {n_pass}/{n_test} CI-testable predicted endpoints PASS")
    write_report(f, results, n, out_dir=out_dir)
    return f, results


def write_report(f, results, n, out_dir=None):
    path = outputs.results_path("insilico_trial_report.md", out_dir)
    lines = [
        "# In-silico trial replication — NephroQ",
        "",
        "Four parameters are fitted on **CREDENCE** only (progression scale on the placebo",
        "arm; treatment effect on the chronic-slope benefit; anti-albuminuric effect on the",
        "week-26 UACR reduction; fractional acute dip on the week-3 eGFR change), with the",
        "saturation ceiling anchored by **EMPA-KIDNEY**, then frozen. Every other entry is a",
        "**prediction** from the published baseline characteristics alone. A fractional dip",
        "implies an absolute dip proportional to baseline eGFR, so the acute changes of",
        "DAPA-CKD (mean eGFR 43) and EMPA-KIDNEY (37) test it against CREDENCE (56).",
        "",
        f"Fitted: progression scale={f['scale']:.3f}, eff_met={f['eff_met']:.3f}, "
        f"eff_hf={f['eff_hf']:.3f}, eff_alb={f['eff_alb']:.3f}, "
        f"acute_dip={f['acute_dip']:.3f}. Virtual cohorts: n={n} per arm.",
        "",
        "| Trial | Endpoint | Model | Published | Status |",
        "|---|---|---|---|---|",
    ]
    for name, r in results.items():
        spec = TRIALS[name]
        lines.append(f"| {name} | placebo chronic slope | {r['placebo']['slope']:.2f} | "
                     f"{spec['placebo_slope']:.2f} | {'fitted' if name == 'CREDENCE' else 'anchor' if 'CALIBRATION' in spec['role'] else 'predicted'} |")
        for key, val, ci_key, label, unit in ENDPOINTS:
            target = spec.get(val)
            if target is None:
                continue
            ci = spec.get(ci_key)
            fitted = key in _fitted_endpoints(name)
            if fitted:
                status = "fitted"
            elif ci:
                status = "**PASS**" if ci[0] <= r[key] <= ci[1] else "**FAIL**"
            else:
                status = "predicted (no CI)"
            ci_s = f" (95% CI {ci[0]} to {ci[1]})" if ci else ""
            fmt = "{:.1f}%" if unit == "%" else "{:.2f}"
            lines.append(f"| | {label} | {fmt.format(r[key])} | {fmt.format(target)}{ci_s} | {status} |")
    lines += [
        "",
        "Windows: acute change from baseline to week 3 (CREDENCE), week 2 (DAPA-CKD) and",
        "month 2 (EMPA-KIDNEY); chronic slope from the end of that window; total slope from",
        "baseline to the end of treatment. Signs: slope differences are treatment minus",
        "placebo (positive = slower decline); acute changes are treatment minus placebo.",
        "",
        "## Caveats",
        "",
        "- Trial values are transcribed from the literature and were **not independently",
        "  verified**. Re-check against the primary papers before publication.",
        "- The model's total slope is the mean change from baseline to the end of treatment",
        "  divided by its duration; the trials estimate it with mixed models over all visits,",
        "  including informative dropout. The two coincide only approximately.",
        "- Virtual cohorts sample covariates independently; real populations have correlated",
        "  covariates. This mainly affects spread, not the mean effect.",
        "- All three trials test SGLT2 inhibitors: this shows the model transports across",
        "  *populations*, not across *drug classes*.",
        "- EMPA-KIDNEY is only ~46% diabetic, while NephroQ is a type-2-diabetes model; it is",
        "  used as a low-eGFR progression anchor and as a test of the fractional dip. The",
        "  model over-predicts its chronic benefit: in EMPA-KIDNEY the absolute benefit was",
        "  smaller without diabetes and with low albuminuria, and a model calibrated on",
        "  albuminuric type 2 diabetes carries the SGLT2i efficacy of that population.",
        "- The dip is modelled for treatment initiated at t = 0 and does not reverse (the",
        "  treatment is never stopped in these scenarios).",
        "",
        "*Generated by `src/insilico_trial.py`.*",
        "",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"\nReport written: {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="In-silico trial replication (model_core v2)")
    ap.add_argument("--n", type=int, default=400, help="virtual patients per arm")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: $NEPHROQ_OUT_DIR, else results/)")
    a = ap.parse_args()
    run(n=a.n, seed=a.seed, out_dir=a.out_dir)
