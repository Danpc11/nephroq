"""Smoke test of the hazard-shape check on a tiny synthetic set (no real data)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import fast_sim
import hazard_shape_check as hs


def _patients(n=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        t = np.sort(rng.uniform(0, 2, 6)); t[0] = 0.0
        tf = np.array([3.0, 5.0])
        e = fast_sim.simulate_egfr(1.52, 1.0, 55.0, 7.5, 100.0, 140.0, np.concatenate([t, tf]))[0]
        e = e + rng.normal(0, 3, len(e))
        out.append(dict(t=t, e=e[:6], a1c=7.5, uacr0=100.0, sbp=140.0,
                        future={"3y": (3.0, e[6]), "5y": (5.0, e[7])}))
    return out


def test_shape_check_scores_and_reports_aggregates_only():
    pts = _patients()
    m = hs.mimic_score(pts, {})
    assert np.isfinite(m["rmse"]) and m["rmse"] < 15 and set(m["bias_late"]) == set(hs.BIN_LABELS)
    t = hs.trial_score({}, n=200)
    assert abs(t["CREDENCE"] - (-4.59)) < 0.05          # refitted on CREDENCE's placebo arm
    text = hs.report([({}, m, t)], len(pts))
    assert "trial calibration" in text and "EMPA-KIDNEY" in text
