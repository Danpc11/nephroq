"""
================================================================================
HAZARD-SHAPE CHECK  ·  does a different hazard shape remove MIMIC's level bias?
================================================================================
On MIMIC-IV the mechanistic forecast over-predicts decline at moderate eGFR and
under-predicts it above 90 (v0.19.2 absorbs this with a drift in the
observation model). This script asks whether the HAZARD SHAPE is the cause.
For each candidate shape (q, S_SAT, BETA, k0):

  1. MIMIC (training patients only): per-patient grid posterior over the injury
     rate and the baseline eGFR (Student-t likelihood on the 2-year window, a
     log-normal population prior fitted by empirical Bayes on the same grid),
     posterior-mean forecast of the held-out visits; RMSE, bias and bias by the
     last observed eGFR.
  2. Trials: the progression scale refitted on CREDENCE's placebo arm (mean
     eGFR 56), then the placebo slopes of DAPA-CKD (43) and EMPA-KIDNEY (37)
     predicted -- the level dependence the trials pin down.

Only aggregates are printed and written (results/hazard_shape_check.md); no
test patient is touched. Run where MIMIC lives:
    python hazard_shape_check.py --cohort ../data/_mimic_cohort.tsv \\
        --patients <mimic>/hosp/patients.csv.gz
================================================================================
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

import outputs

SHAPES = [dict(), dict(q=0.8), dict(q=1.0), dict(q=2.0), dict(s_sat=1.5), dict(s_sat=2.0),
          dict(s_sat=5.0), dict(beta=0.0), dict(q=1.0, s_sat=2.0), dict(k0=0.006)]
LS = np.linspace(np.log(0.02), np.log(6.0), 49)          # log injury-rate grid
OFF = np.arange(-12, 13, 3.0)                            # baseline-eGFR offsets
BINS = [0, 45, 60, 75, 90, 200]
BIN_LABELS = ["<45", "45-60", "60-75", "75-90", ">90"]


def _t_logpdf(r, scale=3.1, df=2.5):
    return stats.t.logpdf(r / scale, df) - np.log(scale)


def mimic_score(patients, shape):
    import fast_sim
    import model_core as core
    base = dict(core.TRIAL_CALIBRATION_V2)
    base.update({k: v for k, v in shape.items() if k != "q"})
    q = shape.get("q", base["q"])
    ls, off = (x.ravel() for x in np.meshgrid(LS, OFF, indexing="ij"))
    LL, PR, META = [], [], []
    for p in patients:
        keys = sorted(p["future"])
        tf = np.array([p["future"][k][0] for k in keys])
        e0s = np.clip(np.median(p["e"][:2]) + off, 5, 140)
        sim = fast_sim.simulate_egfr(q, np.exp(ls), e0s, p["a1c"], p["uacr0"], p["sbp"],
                                     np.concatenate([p["t"], tf]), params=base)
        nw = len(p["t"])
        ll = _t_logpdf(sim[:, :nw] - p["e"][None]).sum(1).reshape(len(LS), len(OFF))
        LL.append(special.logsumexp(ll, axis=1))
        w = np.exp(ll - special.logsumexp(ll, axis=1, keepdims=True))
        PR.append((sim[:, nw:].reshape(len(LS), len(OFF), -1) * w[..., None]).sum(1))
        META += [dict(h=h, y=p["future"][h][1], el=p["e"][-1]) for h in keys]
    LL = np.array(LL)

    def logprior(x):
        lp = stats.norm.logpdf(LS, x[0], np.exp(x[1]))
        return lp - special.logsumexp(lp)

    nll = lambda x: -special.logsumexp(LL + logprior(x)[None], axis=1).sum()
    x = optimize.minimize(nll, [0.0, 0.0], method="L-BFGS-B",
                          bounds=[(LS[0], LS[-1]), (np.log(0.1), np.log(3.0))]).x
    lp = logprior(x)
    mu = []
    for i in range(len(patients)):
        w = np.exp(LL[i] + lp - special.logsumexp(LL[i] + lp))
        mu += list(w @ PR[i])
    d = pd.DataFrame(META)
    d["err"] = np.array(mu) - d.y
    d["bin"] = pd.cut(d.el, BINS, labels=BIN_LABELS)
    late = d[d.h != "1y"].groupby("bin", observed=True).err.mean()
    return dict(window_loglik=float(-nll(x) / len(patients)),
                rmse=float(np.sqrt(np.mean(d.err ** 2))), bias=float(d.err.mean()),
                bias_late={b: float(late.get(b, np.nan)) for b in BIN_LABELS})


def trial_score(shape, n=2000):
    import insilico_trial as it
    import model_core as core
    base = dict(core.TRIAL_CALIBRATION_V2, **shape)
    C = it.TRIALS["CREDENCE"]
    sc = it._solve(lambda x: it.trial_arms(C, x, 0, 0, 0, n=n, base=base)["placebo"]["slope"],
                   C["placebo_slope"], 0.02, 20.0)
    return {k: float(it.trial_arms(v, sc, 0, 0, 0, n=n, base=base)["placebo"]["slope"])
            for k, v in it.TRIALS.items()}


def report(rows, n_patients):
    import insilico_trial as it
    pub = {k: v["placebo_slope"] for k, v in it.TRIALS.items()}
    tnames = list(pub)
    L = ["# Hazard-shape check\n",
         f"MIMIC-IV: {n_patients} randomly chosen TRAINING patients of the temporal split "
         "(grid posterior, empirical-Bayes log-normal prior on the injury rate, held-out visits "
         "at ~1, ~3 and ~5 years). Trials: progression scale refitted on CREDENCE's placebo "
         "arm for each shape, placebo slopes predicted (mL/min/1.73 m² per year; published "
         + ", ".join(f"{k} {v:+.2f}" for k, v in pub.items()) + ").\n",
         "| Shape | Window log-lik / patient | RMSE | Bias | Bias 3–5 y by last eGFR ("
         + ", ".join(BIN_LABELS) + ") | " + " | ".join(f"{k} placebo" for k in tnames) + " |",
         "|---|---|---|---|---|" + "---|" * len(tnames)]
    for sh, m, t in rows:
        name = ", ".join(f"{k} {v:g}" for k, v in sh.items()) or "trial calibration (q 1.52, S_SAT 3.5)"
        L.append(f"| {name} | {m['window_loglik']:.3f} | {m['rmse']:.2f} | {m['bias']:+.2f} | "
                 + " / ".join(f"{m['bias_late'][b]:+.1f}" for b in BIN_LABELS) + " | "
                 + " | ".join(f"{t[k]:+.2f}" for k in tnames) + " |")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    ap.add_argument("--cohort", default=os.path.join(os.path.dirname(__file__), "..", "data",
                                                     "_mimic_cohort.tsv"))
    ap.add_argument("--patients", default=None, help="hosp/patients.csv.gz (temporal split)")
    ap.add_argument("--n", type=int, default=2000, help="training patients to score")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    outputs.limit_threads(a.threads)
    import validate_mimic_patients as vm
    cohort = pd.read_csv(a.cohort, sep=None, engine="python", dtype={"patient_id": str})
    pts, _ = vm.build_patients(cohort)
    is_test, _ = vm.split_patients(pts, a.patients)
    train = [p for p, z in zip(pts, is_test) if not z]
    vm.impute_covariates(train, [p for p, z in zip(pts, is_test) if z])
    rng = np.random.default_rng(0)
    sub = [train[i] for i in rng.choice(len(train), min(a.n, len(train)), replace=False)]
    rows = []
    for sh in SHAPES:
        rows.append((sh, mimic_score(sub, sh), trial_score(sh)))
        print(sh, {k: v for k, v in rows[-1][1].items()}, rows[-1][2], flush=True)
    text = report(rows, len(sub))
    path = os.path.join(outputs.results_dir(a.out_dir), "hazard_shape_check.md")
    open(path, "w").write(text)
    print(text)
    print(f"Wrote {path}")
