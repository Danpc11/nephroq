"""Decision-curve analysis and calibration of the event probabilities.

Reads the per-visit rows written by validate_mimic_patients.py or
validate_external.py (they stay on the analysis machine) and writes an
aggregate report and figure. Two events, each within one horizon (one held-out
visit per patient and horizon, so visits are patients):

- composite: eGFR <= max(60 % of the last observed value, 15) at the held-out
  visit, among visits whose last observed eGFR was < 60 (the KFRE's
  population; primary);
- eGFR < 30 at the held-out visit, among patients >= 30 at the end of the
  window (secondary).

Net benefit at threshold probability pt: TP/n - FP/n * pt / (1 - pt)
(Vickers & Elkin 2006). Compared with treating everyone, treating no one and,
for the composite, the 4-variable KFRE. The KFRE gives a ranking for kidney
failure, not a probability of this composite, so it is recalibrated by a
logistic regression of the event on its linear predictor *in the scored cohort
itself*: this is optimistic for the KFRE, which the report states. Calibration
of each method's probabilities: observed/expected events, calibration
intercept (offset logistic) and slope. Patient-bootstrap 95 % CIs for net
benefit differences at pre-stated thresholds.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HORIZONS = ["1y", "3y", "5y"]
MIN_EVENTS = 10
THRESHOLDS = (0.05, 0.10, 0.20, 0.30)
GRID = np.round(np.arange(0.01, 0.501, 0.01), 2)
LABEL = {"npe_qtrial_drift": "Mechanistic (NPE)", "npe_qpool_drift": "Mechanistic (NPE)",
         "hybrid": "Hybrid", "gbm": "Gradient boosting", "lmm_cov": "Covariate mixed model",
         "last": "Last observed value", "kfre": "KFRE, recalibrated in-sample",
         "all": "Treat all", "none": "Treat none"}
COLOR = {"ref": "#1b7837", "hybrid": "#6a3d9a", "gbm": "#e08214", "lmm_cov": "#4393c3",
         "last": "#8c8c8c", "kfre": "#000000", "all": "#bdbdbd"}
EVENTS = {"composite": dict(col="event40", p="p_event40",
                            title="≥ 40 % fall or eGFR ≤ 15, last eGFR < 60"),
          "egfr30": dict(col="event", p="p_event",
                         title="eGFR < 30, patients ≥ 30 at the end of the window")}


def net_benefit(y, p, pt, w=None):
    """Net benefit of 'treat if p >= pt' (vectorised over pt)."""
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    n = w.sum()
    pt = np.atleast_1d(pt)
    treat = np.asarray(p)[None, :] >= pt[:, None]
    tp = (treat * (y * w)[None, :]).sum(1) / n
    fp = (treat * ((1 - y) * w)[None, :]).sum(1) / n
    return tp - fp * pt / (1 - pt)


def net_benefit_all(y, pt, w=None):
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    prev = (y * w).sum() / w.sum()
    pt = np.atleast_1d(pt)
    return prev - (1 - prev) * pt / (1 - pt)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _logistic_fit(x, y, offset=None, slope=True, iters=50):
    """Newton-Raphson logistic regression of y on (1, x) or on 1 with offset x."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    off = np.zeros_like(x) if offset is None else np.asarray(offset, float)
    X = np.column_stack([np.ones_like(x), x]) if slope else np.ones((len(x), 1))
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ b + off
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-9
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def calibration(y, p):
    """Observed/expected, calibration intercept (logit p as offset) and slope."""
    y = np.asarray(y, float); p = np.asarray(p, float)
    lp = _logit(p)
    a = _logistic_fit(np.zeros_like(lp), y, offset=lp, slope=False)[0]
    s = _logistic_fit(lp, y)[1]
    return dict(oe=float(y.sum() / max(p.sum(), 1e-9)), intercept=float(a), slope=float(s))


def kfre_recalibrated(y, lp):
    b = _logistic_fit(lp, y)
    return 1 / (1 + np.exp(-(b[0] + b[1] * np.asarray(lp, float))))


def analyse(df, ref, comps, n_boot=1000, seed=0):
    """Per event and horizon: curves, calibration, bootstrap of NB differences."""
    out = {}
    for ev, spec in EVENTS.items():
        out[ev] = {}
        for h in HORIZONS:
            d = df[df.horizon == h]
            d = d[d.e_ref < 60] if ev == "composite" else d[d.at_risk]
            methods = [m for m in [ref] + comps if m in set(d.method)
                       and d.loc[d.method == m, spec["p"]].notna().all()]
            if not methods:
                continue
            base = d[d.method == methods[0]].sort_values("pid")
            y = base[spec["col"]].to_numpy(float)
            n, ev_n = len(y), int(y.sum())
            if ev_n < MIN_EVENTS or n - ev_n < MIN_EVENTS:
                out[ev][h] = dict(n=n, events=ev_n, skipped=True)
                continue
            P = {}
            for m in methods:
                dm = d[d.method == m].sort_values("pid")
                assert (dm.pid.to_numpy() == base.pid.to_numpy()).all()
                P[m] = dm[spec["p"]].to_numpy(float)
            if ev == "composite":
                P["kfre"] = kfre_recalibrated(y, base.kfre_lp.to_numpy(float))
            curves = {m: net_benefit(y, p, GRID).tolist() for m, p in P.items()}
            curves["all"] = net_benefit_all(y, GRID).tolist()
            cal = {m: calibration(y, p) for m, p in P.items() if m != "kfre"}
            # bootstrap: NB(ref) - NB(other) and NB(ref) - max(treat all, treat none)
            rng = np.random.default_rng(seed)
            th = np.array(THRESHOLDS)
            others = [m for m in P if m != ref]
            boot = {m: [] for m in others + ["default"]}
            for _ in range(n_boot):
                w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
                nb_ref = net_benefit(y, P[ref], th, w)
                for m in others:
                    boot[m].append(nb_ref - net_benefit(y, P[m], th, w))
                boot["default"].append(nb_ref - np.maximum(net_benefit_all(y, th, w), 0.0))
            nb_ref = net_benefit(y, P[ref], th)
            point = {m: (nb_ref - net_benefit(y, P[m], th)).tolist() for m in others}
            point["default"] = (nb_ref - np.maximum(net_benefit_all(y, th), 0.0)).tolist()
            ci = {m: np.percentile(np.array(v), [2.5, 97.5], axis=0).T.tolist()
                  for m, v in boot.items()}
            out[ev][h] = dict(n=n, events=ev_n, prevalence=ev_n / n, methods=list(P),
                              curves=curves, calibration=cal,
                              nb_at={m: net_benefit(y, p, th).tolist() for m, p in P.items()}
                              | {"all": net_benefit_all(y, th).tolist()},
                              delta=point, delta_ci=ci)
    return out


def _f(x, k=3):
    return f"{x:+.{k}f}"


def report(res, cohort, ref, rows_name):
    L = [f"# Decision-curve analysis and calibration of event probabilities: {cohort}\n",
         f"Source rows: `{rows_name}` (per-visit rows stay on the analysis machine). Mechanistic "
         f"reference: `{ref}`. Net benefit = TP/n − FP/n × pt/(1 − pt), in true positives per "
         "visit; a model is useful at threshold pt only where its net benefit exceeds both "
         "treating everyone and treating no one (net benefit 0). One held-out visit per patient "
         f"and horizon; horizons with fewer than {MIN_EVENTS} events or non-events are skipped. "
         "The KFRE (4-variable linear predictor, Tangri 2011) predicts kidney failure, not these "
         "events, so for the composite it is turned into a probability by a logistic regression "
         "fitted **in this cohort**: an optimistic, best-case KFRE. Δ = reference minus "
         "comparator; 'default' = the better of treat-all and treat-none. Patient-bootstrap 95 % "
         "CIs (1 000 resamples), not adjusted for the number of thresholds and comparators.\n"]
    for ev, by_h in res.items():
        L.append(f"## {EVENTS[ev]['title']}\n")
        for h, r in by_h.items():
            if r.get("skipped"):
                L.append(f"### {h}: {r['n']} visits, {r['events']} events — skipped\n")
                continue
            L.append(f"### {h}: {r['n']} visits, {r['events']} events (prevalence "
                     f"{100 * r['prevalence']:.1f} %)\n")
            L.append("Calibration of the predicted probabilities (O/E = observed / expected "
                     "events; intercept with logit p as offset, 0 is ideal; slope, 1 is ideal):\n")
            L.append("| Method | O/E | Intercept | Slope |")
            L.append("|---|---|---|---|")
            for m, c in r["calibration"].items():
                L.append(f"| {LABEL.get(m, m)} | {c['oe']:.2f} | {c['intercept']:+.2f} | {c['slope']:.2f} |")
            L.append("")
            L.append("Net benefit (× 100, true positives per 100 visits) at threshold probability:\n")
            L.append("| Strategy | " + " | ".join(f"{int(t * 100)} %" for t in THRESHOLDS) + " |")
            L.append("|---|" + "---|" * len(THRESHOLDS))
            for m, v in r["nb_at"].items():
                L.append(f"| {LABEL.get(m, m)} | " + " | ".join(f"{100 * x:+.2f}" for x in v) + " |")
            L.append("| Treat none | " + " | ".join("+0.00" for _ in THRESHOLDS) + " |\n")
            L.append("Δ net benefit × 100, reference minus comparator (95 % CI):\n")
            L.append("| Comparator | " + " | ".join(f"{int(t * 100)} %" for t in THRESHOLDS) + " |")
            L.append("|---|" + "---|" * len(THRESHOLDS))
            for m, v in r["delta"].items():
                cis = r["delta_ci"][m]
                L.append(f"| {LABEL.get(m, 'Default (treat all or none)') if m != 'default' else 'Default (treat all or none)'} | "
                         + " | ".join(f"{100 * x:+.2f} ({100 * c[0]:+.2f} to {100 * c[1]:+.2f})"
                                      for x, c in zip(v, cis)) + " |")
            L.append("")
    return "\n".join(L) + "\n"


def figure(results, ref, path, event="composite"):
    """One row per cohort, one column per horizon with enough events."""
    cohorts = [(c, r[event]) for c, r in results.items()]
    hs = [h for h in HORIZONS if any(h in r and not r[h].get("skipped") for _, r in cohorts)]
    fig, axes = plt.subplots(len(cohorts), len(hs), figsize=(7.0, 2.6 * len(cohorts)),
                             squeeze=False, constrained_layout=True)
    order = [ref, "hybrid", "gbm", "lmm_cov", "last", "kfre"]
    letter = iter("abcdefgh")
    for i, (cname, r) in enumerate(cohorts):
        for j, h in enumerate(hs):
            ax = axes[i][j]
            ax.text(-0.16, 1.04, next(letter), transform=ax.transAxes, fontsize=10,
                    fontweight="bold", va="bottom")
            if h not in r or r[h].get("skipped"):
                ax.axis("off"); continue
            rr = r[h]
            x = GRID * 100
            ax.plot(x, np.array(rr["curves"]["all"]) * 100, color=COLOR["all"], lw=1.2,
                    label=LABEL["all"])
            ax.axhline(0, color="#000000", lw=0.7, label=LABEL["none"])
            for m in order:
                if m not in rr["curves"]:
                    continue
                key = "ref" if m == ref else m
                ax.plot(x, np.array(rr["curves"][m]) * 100, color=COLOR[key],
                        lw=2.0 if m == ref else (1.4 if m == "last" else 1.1),
                        ls={"kfre": "--", "last": ":"}.get(m, "-"),
                        label=LABEL.get(m, m), zorder=3 if m == ref else 2)
            prev = rr["prevalence"] * 100
            ax.set_ylim(-0.15 * prev, prev * 1.08)
            ax.set_xlim(0, 50)
            ax.set_title(f"{cname}, {h.replace('y', ' year' if h == '1y' else ' years')} "
                         f"({rr['n']} visits, {rr['events']} events)", fontsize=8, loc="left")
            ax.tick_params(labelsize=7)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == len(cohorts) - 1:
                ax.set_xlabel("threshold probability (%)", fontsize=8)
            if j == 0:
                ax.set_ylabel("net benefit\n(per 100 visits)", fontsize=8)
    h0, l0 = axes[0][0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="outside lower center", ncol=4, fontsize=7, frameon=False)
    fig.savefig(path, dpi=400)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", nargs="+", required=True, help="cohort=path pairs")
    ap.add_argument("--ref", default="npe_qtrial_drift")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", default="../results")
    ap.add_argument("--fig", default="../results/figures/fig5_decision_curves.png")
    a = ap.parse_args()
    comps = ["hybrid", "gbm", "lmm_cov", "last"]
    results = {}
    for spec in a.rows:
        cname, path = spec.split("=", 1)
        df = pd.read_csv(path)
        res = analyse(df, a.ref, comps, n_boot=a.n_boot)
        results[cname] = res
        tag = cname.lower().replace("-", "").replace(" ", "_")
        with open(os.path.join(a.out_dir, f"decision_curve_{tag}.md"), "w") as f:
            f.write(report(res, cname, a.ref, os.path.basename(path)))
        print(f"{cname}: written")
    nums = {c: {ev: {h: {k: v for k, v in r.items() if k in ("n", "events", "nb_at", "delta",
                                                               "delta_ci", "calibration")}
                     for h, r in by.items()} for ev, by in res.items()}
            for c, res in results.items()}
    with open(os.path.splitext(a.fig)[0] + ".json", "w") as f:
        json.dump(nums, f, indent=1)
    figure(results, a.ref, a.fig)
    print("figure written")


if __name__ == "__main__":
    main()
