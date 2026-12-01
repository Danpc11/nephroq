"""
================================================================================
MODEL CORE  ·  Single source of truth for the mechanistic renal model
================================================================================
Every script that simulates the renal trajectory for PRODUCTION use (the web
app, the MIMIC-IV calibration) MUST import from here instead of reimplementing
the equations.

This module exists because two independent implementations previously
diverged silently:
  - calibrate_mimic.py used an explicit fixed-step RK4 integrator.
  - model_core.py (used by the app) used scipy's adaptive solve_ivp.
Both encoded "the same" hazard equation, but produced trajectories differing
by up to ~11 mL/min/1.73m² at low eGFR -- exactly where
time-to-eGFR<15 decisions are made. See the README (Limitations) for the
before/after numeric comparison that caught this.

    dN/dt = -N * h(N)

    h(N) = k0
         + k_hf  * s^q / (1 + (s/S_SAT)^q)       <- SATURATING hyperfiltration (structural)
         + k_alb * log1p(UACR(t)/30)             <- ALBUMINURIC (Round 16: own term)
         + w_a1c*(A1c-6.5) + w_sbp*(SBP-130)/10  <- metabolic residual (no UACR)

    with s = N_ref/N, and  UACR(t) = UACR_0 * (s(t)/s_0)^BETA * (1 - eff_alb*u).
    The structural term is pinned on MIMIC (normoalbuminuric); the albuminuric
    term k_alb on the trials (macroalbuminuric). ONE parameter set, the patient's
    UACR decides which regime dominates.

    THIS is the production model (v2) -- the equation that produced every figure,
    every calibration and every validation in the repository. The unbounded power
    law k_hf*(N_ref/N)^q was v1: it diverged as nephrons were lost, over-predicted
    decline in advanced CKD, and FAILED the in-silico trial replication. It is
    retained below only because a few historical helpers still reference it; it is
    NOT used by the app, the calibration or the tests.
    eGFR  = G_max * N^alpha
================================================================================
"""
import numpy as np
from scipy.integrate import solve_ivp

G_MAX = 120.0
ALPHA = 0.80
N_FLOOR = 1e-4
K0_DEFAULT = 0.0030
DIALYSIS_eGFR = 15.0


def egfr_of_N(N):
    return G_MAX * np.power(np.clip(N, 1e-9, None), ALPHA)


def N_of_egfr(egfr):
    """Maps eGFR -> N, clipped to (0,1] as documented (N(t) in (0,1])."""
    N = np.power(np.clip(egfr, 1e-6, None) / G_MAX, 1.0 / ALPHA)
    return np.clip(N, N_FLOOR, 1.0)


N_DIALYSIS = N_of_egfr(DIALYSIS_eGFR)


def metabolic_hazard(a1c, sbp, w_a1c, w_sbp):
    """
    Metabolic-insult hazard from the NON-albuminuric covariates only (already-
    scaled calibrated weights, e.g. from calibrate_mimic.py). I >= 0.

    Round 16: UACR was REMOVED from this term and given its own coexisting
    coefficient (see albuminuria_hazard). It used to sit here as
    w_uacr*log1p(UACR/30), mixed in with A1c and SBP, which meant it was
    calibrated as one block on MIMIC -- a near-normoalbuminuric cohort with no
    albuminuria signal to learn. Separating it lets the albuminuric coefficient
    be calibrated where albuminuria is actually observable (the trials) while the
    structural terms are calibrated on MIMIC.
    """
    return (w_a1c * max(a1c - 6.5, 0.0)
            + w_sbp * max(sbp - 130.0, 0.0) / 10.0)


def albuminuria_hazard(uacr, k_alb):
    """
    Albuminuric hazard: a proteinuria-driven pathway distinct from hemodynamic
    (hyperfiltration) injury. Logarithmic in UACR -- the same log1p(UACR/30) form
    that was validated in-silico against all three trials; a linear form
    over-weights very high UACR and a threshold form contradicts the fact that
    microalbuminuria already predicts progression.

    This COEXISTS with the structural hyperfiltration term rather than replacing
    it. For a near-normoalbuminuric patient (UACR ~20) it is small and the
    structural term dominates; for a macroalbuminuric patient (UACR ~900) it
    switches on and carries the early progression the trials are driven by. That
    asymmetry -- large leverage at high UACR, almost none at low UACR -- is what
    lets ONE parameter set fit both the MIMIC (structural) and trial (albuminuric)
    populations.
    """
    return k_alb * np.log1p(uacr / 30.0)


def _k_alb_of(p):
    """
    Albuminuric coefficient for a parameter dict, with backward compatibility.

    Round 16 migrates w_uacr -> k_alb. A dict written before Round 16 carries
    w_uacr but no k_alb; it is read as k_alb here so every pre-existing parameter
    set (and every calibrate_mimic fit, which still fits a coefficient it calls
    w_uacr) keeps driving the hazard exactly as before -- no silent disconnect
    between a fitted coefficient and the term it is supposed to control.
    """
    if "k_alb" in p:
        return p["k_alb"]
    return p.get("w_uacr", 0.0)


def gfr_category(egfr):
    """
    KDIGO GFR category: G1>=90, G2 60-89, G3a 45-59, G3b 30-44, G4 15-29, G5<15.
    Single source of truth -- the app and tests both import this instead of
    each reimplementing the boundaries (a duplicate copy could silently drift
    from the real one and still pass its own tests).

    Note: a single eGFR value gives a GFR CATEGORY, not a CKD diagnosis --
    KDIGO defines CKD by abnormalities persisting >=3 months plus cause and
    albuminuria staging.
    """
    if egfr >= 90: return "G1"
    if egfr >= 60: return "G2"
    if egfr >= 45: return "G3a"
    if egfr >= 30: return "G3b"
    if egfr >= 15: return "G4"
    return "G5"


# ==============================================================================
# MODEL v2 -- saturating hyperfiltration + endogenous albuminuria
# ==============================================================================
# Two structural corrections, each forced by a concrete failure of v1 in the
# in-silico trial replication (see docs/TRIAL_DATA_AND_MODEL_IMPROVEMENT.md and
# src/insilico_trial.py).
#
# 1) HYPERFILTRATION SATURATES.
#    v1: h_hf = k_hf * s^q          (s = N_ref/N)  -> diverges as N -> 0.
#    A surviving nephron raises its single-nephron GFR by a bounded factor
#    (~3x), not without limit. The unbounded power law is why v1 over-predicted
#    decline hardest in advanced CKD.
#        v2: h_hf = k_hf * s^q / (1 + (s/S_SAT)^q)
#    S_SAT is IDENTIFIED from trial data (not fitted freely): anchoring the
#    hazard on CREDENCE's placebo arm (mean eGFR 56) and scoring on
#    EMPA-KIDNEY's (mean eGFR 37) gives a clear optimum at S_SAT ~ 3-4,
#    consistent with the physiological ceiling. The unbounded law (S_SAT -> inf)
#    is 15x worse on that held-out placebo arm.
#
# 2) ALBUMINURIA IS ENDOGENOUS.
#    v1 fed UACR in as a CONSTANT exogenous insult. That is mechanistically
#    backwards -- albuminuria is largely a CONSEQUENCE of glomerular
#    hypertension -- it double-counts the same process, and it made a published
#    fact structurally inexpressible (SGLT2i lower UACR by ~31-35%).
#        v2: UACR(t) = UACR_0 * (s(t)/s_0)^BETA * (1 - eff_alb * u)
#    Albuminuria becomes a dynamic readout of the hyperfiltration state plus a
#    direct drug effect, and the hazard uses the CURRENT UACR. It still enters
#    the hazard in its own right (proteinuria is tubulotoxic -- a pathway
#    distinct from hemodynamic injury), so this is a coupling, not a removal.
#
# WHAT IS ACTUALLY USED: v2 (below) is THE production model. The app, the
# calibration (calibrate_mimic.py), the own-data path (mvp_calibration.py), the
# personalizer and the in-silico validation all route through
# simulate_trajectory_v2 / predict_egfr_at_v2. The v1 helpers above are legacy and
# are NOT on any live path -- do not read the v1 equation as the one behind the
# results.
# ==============================================================================

S_SAT = 3.5      # ceiling on compensatory single-nephron hyperfiltration
BETA = 1.0       # albuminuria scales ~linearly with the hyperfiltration ratio
HAZARD_CAP = 50.0   # 1/yr; numerical guard only (see renal_hazard_v2), never biology

# Parameters anchored to PUBLISHED TRIAL DATA rather than to MIMIC.
# ------------------------------------------------------------------------------
# ACUTE HAEMODYNAMIC DIP (v2.1)
# ------------------------------------------------------------------------------
# SGLT2 inhibitors, RAS blockers and finerenone lower the filtration rate within
# days of initiation by restoring afferent tone (tubuloglomerular feedback); the
# fall reverses when the drug is stopped. It is a change in MEASURED GFR, not a
# loss of filtering capacity, so it multiplies the observed eGFR and leaves the
# capacity state N and the hazard untouched:
#
#     eGFR_obs(t) = G_MAX * N(t)^ALPHA * (1 - acute_dip * u * (1 - exp(-t / ACUTE_TAU))),
#
# with acute_dip the fractional fall at full effect, u the treatment indicator
# (initiated at t = 0) and ACUTE_TAU the onset time constant. The injury-side
# consequence of the same haemodynamic change -- less hyperfiltration injury --
# is the separate coefficient eff_hf. A fractional dip predicts an absolute dip
# proportional to the eGFR at initiation, which the trials test (insilico_trial).
ACUTE_TAU_YEARS = 3.0 / 365.25
ACUTE_DIP_TRIAL = 0.058        # fitted on CREDENCE week 3 (insilico_trial.fit, n = 2000)


def acute_factor(t, u=0.0, p=None):
    """Multiplier of the observed eGFR at times `t` after initiation (1 = no dip)."""
    p = TRIAL_CALIBRATION_V2 if p is None else p
    t = np.asarray(t, dtype=float)
    d = float(p.get("acute_dip", 0.0)) * float(u)
    if d == 0.0:
        return np.ones_like(t)
    return 1.0 - d * (1.0 - np.exp(-np.maximum(t, 0.0) / ACUTE_TAU_YEARS))


# Progression (hazard scale) is fixed by the placebo arms of CREDENCE and
# EMPA-KIDNEY; the treatment effects by CREDENCE's chronic-slope difference,
# its 31% UACR reduction and its week-3 acute dip. DAPA-CKD is then predicted
# OUT-OF-SAMPLE (acute change, chronic and total slopes, UACR) and passes
# (see results/insilico_trial_report.md).
TRIAL_CALIBRATION_V2 = dict(
    q=1.52,
    k_hf=0.0141 * 0.739,                    # hazard scale 0.739
    k0=0.0030,
    w_a1c=0.0144 * 0.739,
    # ALBUMINURIC coefficient (Round 16). Same numeric value as the old w_uacr,
    # so the trial path is unchanged; it is now a NAMED, independently
    # calibratable term (the trials are where albuminuria is observable, so this
    # is the domain that pins it -- not MIMIC). w_uacr is kept below only for
    # backward compatibility with code that still reads that key; the hazard uses
    # k_alb (see _k_alb_of).
    k_alb=0.0180 * 0.739,
    w_uacr=0.0180 * 0.739,
    w_sbp=0.0108 * 0.739,
    eff_met=0.669,
    eff_hf=0.521,
    eff_alb=0.286,
    acute_dip=ACUTE_DIP_TRIAL,              # fitted on CREDENCE's week-3 fall
    s_sat=S_SAT,
    beta=BETA,
    source="in-silico replication: fitted on CREDENCE + EMPA-KIDNEY placebo arms; "
           "DAPA-CKD predicted out-of-sample (chronic slope and UACR reduction both "
           "inside the published 95% CI).",
)


def hazard_decomposition(N, N0, a1c, uacr0, sbp, u, p):
    """
    Break the total hazard into its named mechanistic terms, for explainability.

    This is the model's answer to 'why is THIS patient at risk?', and it needs no
    SHAP or post-hoc attribution: the terms are literally what the ODE integrates.
    `renal_hazard_v2` sums exactly these; here they are returned separately, each
    with its share of the total, so a clinician sees the modelled drivers directly.

    Returns a dict:
        {'baseline', 'hyperfiltration', 'albuminuria', 'hba1c', 'sbp'}  -> hazard/yr
        plus 'total' and a parallel 'fractions' dict of the same keys summing to 1.

    The split is computed at the CURRENT state N, so it is the instantaneous
    contribution, not integrated over the trajectory.
    """
    uacr_t = uacr_of_state(N, N0, uacr0, u, p["eff_alb"], p.get("beta", BETA))

    hf = hyperfiltration_hazard_v2(N, p["k_hf"], p["q"], p.get("s_sat", S_SAT))
    hf *= (1.0 - p["eff_hf"] * u)

    met_mult = (1.0 - p["eff_met"] * u)
    h_a1c = p["w_a1c"] * max(a1c - 6.5, 0.0) * met_mult
    h_sbp = p["w_sbp"] * max(sbp - 130.0, 0.0) / 10.0 * met_mult
    h_alb = albuminuria_hazard(uacr_t, _k_alb_of(p)) * met_mult

    terms = {
        "baseline": float(p["k0"]),
        "hyperfiltration": float(hf),
        "albuminuria": float(h_alb),
        "hba1c": float(h_a1c),
        "sbp": float(h_sbp),
    }
    total = sum(terms.values())
    # total here is the UNCAPPED sum; the cap is a numerical guard that should not
    # bind for a plausible patient, and applying it would distort the fractions.
    fractions = ({k: v / total for k, v in terms.items()} if total > 0
                 else {k: 0.0 for k in terms})
    return {**terms, "total": float(total), "fractions": fractions}


def hyperfiltration_hazard_v2(N, k_hf, q, s_sat=S_SAT, n_ref=1.0):
    """Saturating hyperfiltration term. Bounded by k_hf * s_sat**q."""
    N = max(float(N), 1e-3)
    s = n_ref / N
    return k_hf * (s ** q) / (1.0 + (s / s_sat) ** q)


def uacr_of_state(N, N0, uacr0, u=0.0, eff_alb=0.0, beta=BETA):
    """Albuminuria as a readout of the hyperfiltration state + direct drug effect."""
    s = 1.0 / max(float(N), 1e-3)
    s0 = 1.0 / max(float(N0), 1e-3)
    return uacr0 * (s / s0) ** beta * (1.0 - eff_alb * u)


def renal_hazard_v2(N, N0, a1c, uacr0, sbp, u, p):
    """Total per-nephron hazard under v2. `p` is a TRIAL_CALIBRATION_V2-like dict."""
    uacr_t = uacr_of_state(N, N0, uacr0, u, p["eff_alb"], p.get("beta", BETA))
    hf = hyperfiltration_hazard_v2(N, p["k_hf"], p["q"], p.get("s_sat", S_SAT))
    hf *= (1.0 - p["eff_hf"] * u)
    # Metabolic (A1c + SBP) and albuminuric (UACR) insults now COEXIST as
    # separate terms. Both keep the same (1 - eff_met u) drug multiplier the old
    # combined block had, so with k_alb == the old w_uacr the total is unchanged
    # (the SGLT2i UACR-lowering effect additionally flows through uacr_t's eff_alb).
    insult = metabolic_hazard(a1c, sbp, p["w_a1c"], p["w_sbp"])
    insult += albuminuria_hazard(uacr_t, _k_alb_of(p))
    insult *= (1.0 - p["eff_met"] * u)
    # HAZARD CAP. 50/yr is a numerical guard, not biology: at that rate a nephron
    # population halves roughly every 5 days, which no patient survives. It exists
    # so the integrator cannot blow up while an optimizer explores an absurd corner
    # of parameter space. It should never bind for a plausible patient -- if it
    # does, the parameters are wrong, not the patient.
    return min(p["k0"] + hf + insult, HAZARD_CAP)


def simulate_trajectory_v2(egfr0, a1c, uacr0, sbp, u=0.0, p=None, years=15, n=400):
    """
    Canonical v2 simulation. Returns (t, egfr, uacr, t_threshold).

    Unlike v1 this also returns the PREDICTED ALBUMINURIA TRAJECTORY, which is a
    genuine model output now, not an input held constant.
    """
    p = TRIAL_CALIBRATION_V2 if p is None else p
    N0 = N_of_egfr(egfr0)

    def rhs(t, y):
        N = max(y[0], 1e-3)
        return [-N * renal_hazard_v2(N, N0, a1c, uacr0, sbp, u, p)]

    t_eval = np.linspace(0, years, n)
    sol = solve_ivp(rhs, (0, years), [N0], t_eval=t_eval, method="LSODA",
                    rtol=1e-6, atol=1e-9)
    N = np.maximum(sol.y[0], 1e-3)
    egfr = np.array([egfr_of_N(x) for x in N]) * acute_factor(sol.t, u, p)
    uacr = np.array([uacr_of_state(x, N0, uacr0, u, p["eff_alb"], p.get("beta", BETA))
                     for x in N])

    t_thr = np.inf
    below = np.where(egfr < DIALYSIS_eGFR)[0]
    if len(below):
        i = below[0]
        if i == 0:
            t_thr = 0.0
        else:  # linear interpolation onto the threshold crossing
            e0, e1 = egfr[i - 1], egfr[i]
            f = (e0 - DIALYSIS_eGFR) / (e0 - e1) if e0 != e1 else 0.0
            t_thr = sol.t[i - 1] + f * (sol.t[i] - sol.t[i - 1])
    return sol.t, egfr, uacr, t_thr


def predict_egfr_at_v2(egfr0, a1c, uacr0, sbp, u, p, t_query, years=None):
    """
    v2 predictor for CALIBRATION: eGFR at arbitrary query times.

    Note it takes only BASELINE covariates. In v2 albuminuria is endogenous, so
    a patient's UACR trajectory is GENERATED by the model rather than fed in.
    That also removes the dependence on imputed per-visit UACR values, which
    were the least reliable input in any hospital dataset.

    PERFORMANCE: this integrates straight onto the requested times (`t_eval`)
    instead of building a dense grid and interpolating onto it. It is ~7x faster
    and numerically identical (agreement to <1e-6 mL/min), which matters because
    a calibration run evaluates this millions of times.
    """
    t_query = np.atleast_1d(np.asarray(t_query, dtype=float))
    t_end = float(max(t_query.max(), 1e-3)) if years is None else float(years)

    N0 = N_of_egfr(egfr0)
    t_clipped = np.clip(t_query, 0.0, t_end)

    # solve_ivp requires t_eval to be STRICTLY increasing. Real visit series are
    # not: hospital data routinely has several creatinines on the same day (ties),
    # and a caller may pass times in any order. Integrate on the unique sorted
    # times and scatter the results back -- otherwise this raises
    # "Values in `t_eval` are not properly sorted" on perfectly valid data.
    t_unique, inverse = np.unique(t_clipped, return_inverse=True)

    def rhs(t, y):
        N = max(y[0], 1e-3)
        return [-N * renal_hazard_v2(N, N0, a1c, uacr0, sbp, u, p)]

    sol = solve_ivp(rhs, (0.0, t_end), [N0], t_eval=t_unique, method="LSODA",
                    rtol=1e-6, atol=1e-9)
    # sol.y is normally an array, but a failed/degenerate solve can leave it as an
    # empty list with no .shape -- guard on both so a bad draw falls back cleanly
    # instead of raising AttributeError deep inside a Monte-Carlo loop.
    y = np.asarray(sol.y)
    if not sol.success or y.ndim != 2 or y.shape[1] != len(t_unique):
        # fall back to the canonical simulator rather than returning garbage
        t, egfr, _, _ = simulate_trajectory_v2(egfr0, a1c, uacr0, sbp, u=u, p=p,
                                               years=t_end, n=200)
        return np.interp(t_query, t, egfr)
    egfr_unique = np.array([egfr_of_N(max(x, 1e-3)) for x in sol.y[0]])
    egfr_unique = egfr_unique * acute_factor(t_unique, u, p)
    return egfr_unique[inverse]


def predict_egfr_at_v2_batched(egfr0, a1c, uacr0, sbp, u, param_sets, t_query):
    """
    eGFR at `t_query` for MANY parameter sets at once (e.g. every bootstrap
    replicate), in a SINGLE ODE solve.

    Each replicate is an independent trajectory, so they can be stacked into one
    state vector of dimension B and integrated together. This replaces B calls to
    solve_ivp -- whose per-call overhead dominates for a 1-D problem -- with one
    call on a B-dimensional system: ~19x faster, and identical to 1e-4 mL/min.

    Note what is NOT the bottleneck: turning the resulting projections into a
    probability (`(egfr < 15).mean(axis=...)`) is nanoseconds. The cost is the
    ODE solves, which is what this vectorizes.

    Returns an array of shape (B, len(t_query)).
    """
    t_query = np.atleast_1d(np.asarray(t_query, dtype=float))
    B = len(param_sets)
    if B == 0:
        return np.empty((0, len(t_query)))

    N0 = N_of_egfr(egfr0)
    s0 = 1.0 / max(N0, 1e-3)

    q = np.array([p["q"] for p in param_sets], dtype=float)
    k_hf = np.array([p["k_hf"] for p in param_sets], dtype=float)
    w_a1c = np.array([p["w_a1c"] for p in param_sets], dtype=float)
    k_alb = np.array([_k_alb_of(p) for p in param_sets], dtype=float)
    w_sbp = np.array([p["w_sbp"] for p in param_sets], dtype=float)
    k0 = np.array([p.get("k0", 0.0030) for p in param_sets], dtype=float)
    s_sat = np.array([p.get("s_sat", S_SAT) for p in param_sets], dtype=float)
    beta = np.array([p.get("beta", BETA) for p in param_sets], dtype=float)
    eff_met = np.array([p.get("eff_met", 0.0) for p in param_sets], dtype=float)
    eff_hf = np.array([p.get("eff_hf", 0.0) for p in param_sets], dtype=float)
    eff_alb = np.array([p.get("eff_alb", 0.0) for p in param_sets], dtype=float)

    a1c_x = max(float(a1c) - 6.5, 0.0)
    sbp_x = max(float(sbp) - 130.0, 0.0) / 10.0

    def rhs(t, y):
        N = np.clip(y, 1e-3, None)
        s = 1.0 / N
        hf = k_hf * (s ** q) / (1.0 + (s / s_sat) ** q) * (1.0 - eff_hf * u)
        uacr_t = uacr0 * (s / s0) ** beta * (1.0 - eff_alb * u)
        insult = (w_a1c * a1c_x + k_alb * np.log1p(uacr_t / 30.0)
                  + w_sbp * sbp_x) * (1.0 - eff_met * u)
        return -N * np.minimum(k0 + hf + insult, HAZARD_CAP)

    t_end = float(max(t_query.max(), 1e-3))
    t_unique, inverse = np.unique(np.clip(t_query, 0.0, t_end), return_inverse=True)
    sol = solve_ivp(rhs, (0.0, t_end), np.full(B, N0), t_eval=t_unique,
                    method="LSODA", rtol=1e-6, atol=1e-9)
    if not sol.success or sol.y.shape[1] != len(t_unique):
        # fall back to the per-replicate path rather than returning garbage
        return np.stack([predict_egfr_at_v2(egfr0, a1c, uacr0, sbp, u, p, t_query)
                         for p in param_sets])
    egfr = np.vectorize(lambda x: egfr_of_N(max(x, 1e-3)))(sol.y)   # (B, n_unique)
    egfr = egfr * np.stack([acute_factor(t_unique, u, p) for p in param_sets])
    return egfr[:, inverse]


# ==============================================================================
# Configuration identity (audit P0.5) and eGFR domain (audit P0.2)
# ==============================================================================
EQUATIONS_VERSION = "v2.1-two-term-saturating-hazard-acute-dip"
_SIM_KEYS = ("q", "k_hf", "k0", "w_a1c", "k_alb", "w_sbp",
             "eff_met", "eff_hf", "eff_alb", "acute_dip", "s_sat", "beta")


def sim_config(p=None):
    """
    The exact numbers a simulator needs, as a flat dict of floats: the hazard
    parameters (with the albuminuric coefficient read the way the hazard reads
    it), the structural constants, and the equations version. Two simulators
    built from the same config integrate the same model.
    """
    p = TRIAL_CALIBRATION_V2 if p is None else p
    cfg = {k: float(p.get(k, 0.0)) for k in _SIM_KEYS}
    cfg["k_alb"] = float(_k_alb_of(p))
    cfg["k0"] = float(p.get("k0", K0_DEFAULT))
    cfg["s_sat"] = float(p.get("s_sat", S_SAT))
    cfg["beta"] = float(p.get("beta", BETA))
    cfg.update(G_MAX=G_MAX, ALPHA=ALPHA, HAZARD_CAP=HAZARD_CAP, N_FLOOR=N_FLOOR,
               ACUTE_TAU_YEARS=ACUTE_TAU_YEARS)
    cfg["equations"] = EQUATIONS_VERSION
    return cfg


def config_hash(p=None):
    """12-character hash of sim_config(p); stored with every trained artifact so
    an artifact trained on a different model or calibration is refused."""
    import hashlib
    import json
    cfg = sim_config(p)
    blob = json.dumps({k: (round(v, 12) if isinstance(v, float) else v)
                       for k, v in sorted(cfg.items())}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


EGFR_DOMAIN = (float(egfr_of_N(N_FLOOR)), G_MAX)


def egfr_domain_flags(egfr):
    """
    eGFR values the state map cannot represent. N = (eGFR/G_MAX)^(1/ALPHA) is a
    functional-capacity index on (0, 1]; an eGFR above G_MAX (supranormal or
    hyperfiltering kidneys) is mapped to N = 1, i.e. TRUNCATED. This reports such
    values instead of truncating them silently. Returns counts and extremes.
    """
    e = np.atleast_1d(np.asarray(egfr, dtype=float))
    return dict(n_above=int(np.sum(e > EGFR_DOMAIN[1])),
                n_below=int(np.sum(e < EGFR_DOMAIN[0])),
                max=float(np.nanmax(e)) if e.size else np.nan,
                min=float(np.nanmin(e)) if e.size else np.nan,
                in_domain=bool(np.all((e >= EGFR_DOMAIN[0]) & (e <= EGFR_DOMAIN[1]))))


# ==============================================================================
# Dynamics (audit P0.3): when does eGFR decline accelerate?
# ==============================================================================
def hazard_elasticity(egfr, egfr0, a1c, uacr0, sbp, u=0.0, p=None):
    """
    Total hazard h and its elasticity with respect to eGFR, eps = d ln h / d ln G,
    for fixed covariates (analytic, cap ignored).

    With G = G_MAX N^ALPHA and dN/dt = -N h:
        G'  = -ALPHA G h
        G'' =  ALPHA^2 G h (h + G dh/dG) = ALPHA^2 G h^2 (1 + eps)
    so the decline ACCELERATES (|G'| grows) exactly when eps < -1, and
    decelerates when eps > -1. With s = 1/N, d ln s / d ln G = -1/ALPHA, and the
    hazard terms contribute
        hyperfiltration   d hf / d ln s  = hf * q / (1 + (s/S_SAT)^q)
        albuminuric       d alb / d ln s = k_alb * beta * (U/30) / (1 + U/30)
        k0, metabolic     0
    so eps = -(1/ALPHA) * [hf q / (1 + (s/S_SAT)^q) + k_alb beta (U/30)/(1 + U/30)] / h.
    Because every term is bounded (saturation and the logarithm), h is bounded and
    there is no finite-time singularity: q sets how strongly the hazard rises with
    per-unit load before saturation, not a collapse.
    Returns (h, eps); vectorized over `egfr`.
    """
    p = TRIAL_CALIBRATION_V2 if p is None else p
    G = np.asarray(egfr, dtype=float)
    N = np.clip((G / G_MAX) ** (1.0 / ALPHA), 1e-3, 1.0)
    N0 = float(np.clip((egfr0 / G_MAX) ** (1.0 / ALPHA), 1e-3, 1.0))
    s, s0 = 1.0 / N, 1.0 / N0
    q, ssat = p["q"], p.get("s_sat", S_SAT)
    beta = p.get("beta", BETA)
    hf = p["k_hf"] * s ** q / (1.0 + (s / ssat) ** q) * (1.0 - p["eff_hf"] * u)
    U = uacr0 * (s / s0) ** beta * (1.0 - p["eff_alb"] * u)
    k_alb = _k_alb_of(p)
    met = (p["w_a1c"] * max(a1c - 6.5, 0.0) + p["w_sbp"] * max(sbp - 130.0, 0.0) / 10.0)
    insult_mult = (1.0 - p["eff_met"] * u)
    alb = k_alb * np.log1p(U / 30.0)
    h = p.get("k0", K0_DEFAULT) + hf + (alb + met) * insult_mult
    d_ln_s = hf * q / (1.0 + (s / ssat) ** q) + insult_mult * k_alb * beta * (U / 30.0) / (1.0 + U / 30.0)
    eps = -(1.0 / ALPHA) * d_ln_s / h
    return h, eps
