"""The acute haemodynamic dip (model v2.1): a fractional fall of the MEASURED eGFR
on treatment initiation that leaves the filtering capacity and the hazard alone,
fitted on CREDENCE and predictive for DAPA-CKD and EMPA-KIDNEY."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import fast_sim
import insilico_trial as it
import model_core as core
import treatment_engine as te

P = core.TRIAL_CALIBRATION_V2
COV = (8.3, 927.0, 140.0)


def test_no_dip_without_treatment_and_full_dip_within_two_weeks():
    t = np.array([0.0, 1 / 52, 2 / 52, 1.0])
    assert np.all(core.acute_factor(t, 0.0, P) == 1.0)
    f = core.acute_factor(t, 1.0, P)
    assert f[0] == 1.0
    assert f[2] == pytest.approx(1 - P["acute_dip"], abs=1e-3)


def test_dip_changes_measured_egfr_but_not_capacity():
    t = np.array([0.0, 0.1, 1.0, 3.0])
    no_dip = dict(P, acute_dip=0.0)
    with_dip = core.predict_egfr_at_v2(56.0, *COV, 1.0, P, t)
    latent = core.predict_egfr_at_v2(56.0, *COV, 1.0, no_dip, t)
    assert np.allclose(with_dip / core.acute_factor(t, 1.0, P), latent, rtol=1e-6)


def test_absolute_dip_is_proportional_to_baseline_egfr():
    t = np.array([0.0, 3 / 52])
    d = [core.predict_egfr_at_v2(e0, *COV, 1.0, P, t) - core.predict_egfr_at_v2(e0, *COV, 0.0, P, t)
         for e0 in (30.0, 60.0)]
    assert d[1][1] / d[0][1] == pytest.approx(2.0, rel=0.08)


def test_after_onset_the_dip_only_rescales_the_measured_slope():
    """Capacity declines exactly as without the dip; the measured slope is that
    decline seen through the (1 - dip) haemodynamic factor."""
    t = np.array([0.25, 2.5])
    a = core.predict_egfr_at_v2(50.0, *COV, 1.0, P, t)
    b = core.predict_egfr_at_v2(50.0, *COV, 1.0, dict(P, acute_dip=0.0), t)
    slope_a, slope_b = np.diff(a)[0] / 2.25, np.diff(b)[0] / 2.25
    assert slope_a == pytest.approx((1 - P["acute_dip"]) * slope_b, rel=1e-4)


def test_fast_simulator_carries_the_same_dip_as_the_reference():
    t = np.array([0.0, 2 / 52, 1.0, 2.5])
    ref = core.predict_egfr_at_v2(45.0, *COV, 1.0, P, t)
    fast = fast_sim.simulate_egfr(P["q"], 1.0, 45.0, *COV, t, dt=0.01, u=1.0)[0]
    assert np.allclose(fast, ref, atol=2e-3)


def test_the_dip_is_part_of_the_model_identity():
    assert core.config_hash(P) != core.config_hash(dict(P, acute_dip=0.0))


def test_trials_acute_and_total_slopes_are_predicted_from_the_credence_fit():
    """The dip is fitted on CREDENCE's week-3 change only; DAPA-CKD's acute change
    and total slope and EMPA-KIDNEY's acute change are predictions."""
    f = it.fit(n=300, seed=3)
    assert 0.04 < f["acute_dip"] < 0.08
    D = it.TRIALS["DAPA-CKD (T2D subgroup)"]
    E = it.TRIALS["EMPA-KIDNEY"]
    rd = it.trial_arms(D, f["scale"], f["eff_met"], f["eff_hf"], f["eff_alb"], n=300, seed=7,
                       acute_dip=f["acute_dip"])
    re = it.trial_arms(E, f["scale"], f["eff_met"], f["eff_hf"], f["eff_alb"], n=300, seed=7,
                       acute_dip=f["acute_dip"])
    assert D["acute_ci"][0] <= rd["acute_diff"] <= D["acute_ci"][1]
    assert D["total_slope_ci"][0] <= rd["total_diff"] <= D["total_slope_ci"][1]
    assert E["acute_ci"][0] <= re["acute_diff"] <= E["acute_ci"][1]
    # total < chronic benefit: the dip is paid up front
    assert rd["total_diff"] < rd["slope_diff"]


def test_progression_scale_reaches_the_albuminuric_term():
    """insilico_trial._params must scale k_alb (the key the hazard reads)."""
    p = it._params(2.0)
    assert core._k_alb_of(p) == pytest.approx(it.W_BASE[1] * 2.0)


def test_each_drug_brings_its_own_dip():
    none = te.params_for_regimen(P, te.Regimen(()))
    raas = te.params_for_regimen(P, te.Regimen(("raasi",)))
    both = te.params_for_regimen(P, te.Regimen(("sglt2i", "raasi")))
    assert none["acute_dip"] == 0.0
    assert raas["acute_dip"] == pytest.approx(te.DRUGS["raasi"].dip)
    d1, d2 = te.DRUGS["sglt2i"].dip, te.DRUGS["raasi"].dip
    assert both["acute_dip"] == pytest.approx(1 - (1 - d1) * (1 - d2))
