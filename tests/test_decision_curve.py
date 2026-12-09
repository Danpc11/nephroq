import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import decision_curve as dc  # noqa: E402


def test_net_benefit_hand_computed():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.3, 0.6, 0.1, 0.05])
    # threshold 0.5: treat visits 0 and 2 -> TP 1, FP 1; NB = 1/5 - 1/5 * 1 = 0
    assert np.isclose(dc.net_benefit(y, p, 0.5)[0], 0.0)
    # threshold 0.2: treat 0, 1, 2 -> TP 2, FP 1; NB = 2/5 - 1/5 * 0.25 = 0.35
    assert np.isclose(dc.net_benefit(y, p, 0.2)[0], 0.35)
    # treat all at 0.2: prevalence 0.4 - 0.6 * 0.25 = 0.25
    assert np.isclose(dc.net_benefit_all(y, 0.2)[0], 0.25)
    # bootstrap weights of 2 on every visit change nothing
    assert np.isclose(dc.net_benefit(y, p, 0.2, w=np.full(5, 2.0))[0], 0.35)


def test_calibration_of_perfect_probabilities():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.6, 20000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    c = dc.calibration(y, p)
    assert abs(c["oe"] - 1) < 0.05 and abs(c["intercept"]) < 0.08 and abs(c["slope"] - 1) < 0.08
    # probabilities halved: more events observed than expected
    assert dc.calibration(y, p / 2)["oe"] > 1.8


def test_analyse_skips_sparse_horizons_and_recalibrates_kfre():
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(300):
        lp = rng.normal()
        for h in ("1y", "5y"):
            ev = rng.uniform() < 1 / (1 + np.exp(-(lp - 1.5)))
            if h == "5y":
                ev = pid < 3  # 3 events: skipped
            for m in ("npe_qtrial_drift", "gbm"):
                p = float(np.clip(1 / (1 + np.exp(-(lp - 1.5))) + rng.normal(0, 0.05), 0, 1))
                rows.append(dict(pid=pid, horizon=h, method=m, e_ref=50.0, at_risk=True,
                                 event40=ev, p_event40=p, event=ev, p_event=p, kfre_lp=lp))
    res = dc.analyse(pd.DataFrame(rows), "npe_qtrial_drift", ["gbm"], n_boot=50)
    assert res["composite"]["5y"]["skipped"]
    r = res["composite"]["1y"]
    assert "kfre" in r["methods"] and len(r["delta_ci"]["gbm"]) == len(dc.THRESHOLDS)
    for lo, hi in r["delta_ci"]["kfre"]:
        assert lo <= hi
