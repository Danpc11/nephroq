"""Regression tests for the round-39 audit fixes: gradient-boosting folds by patient,
the per-horizon KFRE comparison, and the subgroup analysis (small-cell suppression).
Synthetic data only."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
pytest.importorskip("sklearn")
import validate_mimic_patients as vm  # noqa: E402
import subgroup_failure as sf  # noqa: E402


def test_boosting_folds_by_patient_do_not_leak():
    """Each patient contributes three rows with the same features and target: folds
    by row put copies of a validation row in training, so the out-of-fold residuals
    shrink; folds by patient do not."""
    rng = np.random.default_rng(0)
    n = 150
    Xp, yp = rng.normal(size=(n, 3)), rng.normal(0, 10, n)   # target unrelated to X
    X, y = np.repeat(Xp, 3, axis=0), np.repeat(yp, 3)
    g = np.repeat(np.arange(n), 3)
    by_row = vm._fit_boosting(X, y, seed=0)
    by_pat = vm._fit_boosting(X, y, seed=0, groups=g)
    assert len(by_pat["z"]) == len(y)
    q = lambda z: np.subtract(*np.percentile(np.abs(z), [90, 10]))
    assert q(by_pat["z"]) > 1.5 * q(by_row["z"])


def _composite_rows(n_pat=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pat):
        risk = rng.normal()
        kfre = risk + rng.normal(0, 1)
        for h, rate in (("1y", 0.25), ("3y", 0.03)):
            ev = int(rng.random() < rate * (1 + (risk > 0)))
            for m in ("last", "gbm"):
                rows.append(dict(pid=f"p{i}", horizon=h, method=m, event40=ev,
                                 p_event40=float(1 / (1 + np.exp(-(risk + rng.normal(0, 0.5))))),
                                 kfre_lp=kfre, e_ref=50.0, uacr_observed=True))
    return pd.DataFrame(rows)


def test_composite_is_compared_within_each_horizon():
    df = _composite_rows()
    out = vm.summarize_composite(df, n_boot=50)
    bh = out["by_horizon"]
    assert set(bh) == {"1y", "3y"}
    for h in bh:
        d = df[(df.horizon == h) & (df.method == "last")]
        assert bh[h]["n"] == len(d) and bh[h]["events"] == int(d.event40.sum())
        assert 0 <= bh[h]["kfre_auc"] <= 1
    assert bh["1y"]["events"] >= 10 and set(bh["1y"]["delta"]) == {"last", "gbm"}
    lo, hi = bh["1y"]["delta"]["gbm"]
    assert lo <= hi
    if bh["3y"]["events"] < 10:
        assert bh["3y"]["delta"] == {}


def _subgroup_inputs(n=60, seed=0):
    rng = np.random.default_rng(seed)
    feat = pd.DataFrame(dict(pid=[f"p{i}" for i in range(n)], age=rng.uniform(40, 85, n),
                             female=rng.integers(0, 2, n).astype(float), a1c=rng.uniform(6, 10, n),
                             uacr0=rng.uniform(5, 500, n), uacr_obs=True, a1c_obs=True,
                             n_visits=rng.integers(3, 12, n), slope=rng.normal(0, 3, n),
                             resid_sd=rng.uniform(1, 8, n), e_last=rng.uniform(20, 100, n)))
    feat["site"] = ["rare"] * 4 + ["scarce"] * 7 + ["common"] * (n - 11)
    feat["tiny"] = ["few"] * 3 + ["many"] * (n - 3)
    rows = []
    for p in feat.pid:
        y = rng.normal(60, 15)
        for m in sf.FOCUS:
            mu = y + rng.normal(0, 8)
            rows.append(dict(pid=p, method=m, y=y, mu=mu, crps=abs(mu - y) / 2,
                             **{"hit_0.9": bool(rng.random() < 0.9)}))
    return pd.DataFrame(rows), feat


def test_subgroup_table_pools_and_suppresses_small_cells():
    """Categories below the cell limit are pooled (a lone suppressed cell could be
    recovered as the total minus the rest); a variable whose pool is still below it
    is left out."""
    df, feat = _subgroup_inputs()
    extra = {"Site": "site", "Tiny": "tiny"}
    groups = sf.subgroups(feat, extra=extra)
    assert "Site" in groups and "Sex" in groups and "Tiny" not in groups
    assert {lab for lab, _ in groups["Site"]} == {"common", "Other or unknown"}
    table = sf.subgroup_table(df, feat, extra=extra, n_boot=50).splitlines()
    assert not any(l.startswith(("| rare ", "| scarce ", "| few ")) for l in table)
    pooled = [l for l in table if l.startswith("| Other or unknown | 11 |")]
    assert pooled and "suppressed" not in pooled[0]
    assert not any(l.startswith("| **Tiny**") for l in table)
    common = [l for l in table if l.startswith("| common ")][0]
    assert "(" in common and "to" in common          # compared, with a CI


def test_subgroup_delta_ci_brackets_point():
    df, feat = _subgroup_inputs()
    pt, lo, hi = sf.delta_ci(df, set(feat.pid), n_boot=200)
    assert lo <= pt <= hi
