"""
Subgroup (bias) and failure analysis of a finished patient-level validation.

Reads the per-visit rows that `validate_mimic_patients.py` or `validate_external.py`
wrote (never shared), rebuilds each scored patient's observed window from the same
cohort with the same rules, and reports, as aggregates only:

* accuracy, bias, 90 % coverage and CRPS per subgroup (sex, age, last observed eGFR,
  albuminuria, HbA1c, observed slope and variability in the window, and, where the
  data hold them, race, insurance or treatment), with patient-bootstrap 95 % CIs of
  the RMSE difference between the mechanistic reference and gradient boosting;
* the largest errors: who they happen to, in which direction, whether every method
  misses the same visits (an unpredictable change in the data) or only one does.

    python subgroup_failure.py --rows RUN_rows.csv --cohort ../data/_mimic_cohort.tsv \
        --admissions /path/hosp/admissions.csv.gz --tag mimic
    python subgroup_failure.py --rows external_validation_thai_rows.csv \
        --thai-dir /path/thai --tag thai
"""
import argparse
import os

import numpy as np
import pandas as pd

import outputs
import validate_mimic_patients as vm

REF, COMP = "npe_qtrial_drift", "gbm"   # mechanistic reference (amendment 3); --ref to change
FOCUS = [REF, "hybrid", "gbm", "lmm_cov", "last"]
MIN_PATIENTS = 30            # smaller subgroups are listed but not compared
MIN_CELL = 10                # smaller subgroups are suppressed (data-use agreements)


def window_features(patients):
    """One row per scored patient, from the observed window only."""
    rows = []
    for p in patients:
        t, e = np.asarray(p["t"], float), np.asarray(p["e"], float)
        slope = float(np.polyfit(t, e, 1)[0]) if len(t) >= 2 and np.ptp(t) > 0 else np.nan
        resid = e - np.polyval(np.polyfit(t, e, 1), t) if len(t) >= 3 else np.array([np.nan])
        rows.append(dict(pid=p["pid"], age=p.get("age", np.nan), female=p.get("female", np.nan),
                         a1c=p.get("a1c", np.nan), uacr0=p.get("uacr0", np.nan),
                         uacr_obs=bool(p.get("uacr0_observed", np.isfinite(p.get("uacr0", np.nan)))),
                         a1c_obs=bool(np.isfinite(p.get("a1c", np.nan))),
                         n_visits=len(t), slope=slope,
                         resid_sd=float(np.std(resid, ddof=1)) if len(resid) >= 3 else np.nan,
                         e_last=float(e[-1])))
    return pd.DataFrame(rows)


def subgroups(feat, extra=None, drop=()):
    """name -> (label, boolean Series over feat rows). Groups in `drop`, and groups
    that do not split the patients (one part holds them all), are left out."""
    f = feat
    g = {}
    g["Sex"] = [("Female", f.female == 1), ("Male", f.female == 0)]
    g["Age at index"] = [("< 65", f.age < 65), ("≥ 65", f.age >= 65)]
    g["Last observed eGFR"] = [("≥ 60", f.e_last >= 60), ("45–60", (f.e_last >= 45) & (f.e_last < 60)),
                               ("30–45", (f.e_last >= 30) & (f.e_last < 45)), ("< 30", f.e_last < 30)]
    ua = f.uacr0.where(f.uacr_obs)
    g["Albuminuria (UACR, mg/g)"] = [("A1 < 30", ua < 30), ("A2 30–300", (ua >= 30) & (ua <= 300)),
                                     ("A3 > 300", ua > 300), ("Not measured", ~f.uacr_obs)]
    a1 = f.a1c.where(f.a1c_obs)
    g["HbA1c (%)"] = [("< 7", a1 < 7), ("7–9", (a1 >= 7) & (a1 < 9)), ("≥ 9", a1 >= 9),
                      ("Not measured", ~f.a1c_obs)]
    g["Observed slope in the window"] = [("Falling > 3 /y", f.slope < -3),
                                         ("−3 to +3 /y", (f.slope >= -3) & (f.slope <= 3)),
                                         ("Rising > 3 /y", f.slope > 3)]
    sdq = f.resid_sd.quantile([1 / 3, 2 / 3]).to_numpy()
    g["Variability in the window (residual SD)"] = [
        (f"Low (< {sdq[0]:.1f})", f.resid_sd < sdq[0]),
        (f"Middle", (f.resid_sd >= sdq[0]) & (f.resid_sd < sdq[1])),
        (f"High (≥ {sdq[1]:.1f})", f.resid_sd >= sdq[1])]
    g["Visits in the window"] = [("3–4", f.n_visits <= 4), ("5–7", (f.n_visits >= 5) & (f.n_visits <= 7)),
                                 ("≥ 8", f.n_visits >= 8)]
    for name, col in (extra or {}).items():
        vals = f[col].map(lambda v: v if pd.notna(v) else "Unknown").astype(str)
        # categories below the cell limit, and "Other"/"Unknown", are pooled: a
        # suppressed cell could otherwise be recovered as the total minus the rest
        cnt = vals.value_counts()
        small = set(cnt[cnt < MIN_CELL].index)
        if small:
            pool = small | ({"Other", "Unknown"} & set(cnt.index))
            vals = vals.where(~vals.isin(pool), "Other or unknown")
            if (vals == "Other or unknown").sum() < MIN_CELL:
                continue          # still recoverable from the other rows: leave the variable out
        g[name] = [(str(v), vals == v) for v in vals.value_counts().index]
    out = {}
    for k, v in g.items():
        parts = [(lab, m.fillna(False).to_numpy(bool)) for lab, m in v]
        parts = [(lab, m) for lab, m in parts if m.any()]
        if k in drop or len(parts) < 2:
            continue
        out[k] = parts
    return out


def _block(d):
    err = d.mu - d.y
    cov = d["hit_0.9"].astype(float).mean() if d["hit_0.9"].notna().all() else np.nan
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))), bias=float(err.mean()),
                cov=float(cov), crps=float(d.crps.mean()) if d.crps.notna().all() else np.nan)


def delta_ci(df, pids, n_boot=1000, seed=0):
    """Patient-bootstrap 95 % CI of RMSE(REF) − RMSE(COMP) within a set of patients."""
    d = df[df.pid.isin(pids) & df.method.isin([REF, COMP])]
    se = {m: d[d.method == m].assign(se=lambda x: (x.mu - x.y) ** 2).groupby("pid").se.agg(["sum", "count"])
          for m in (REF, COMP)}
    ids = np.array(sorted(set(se[REF].index) & set(se[COMP].index)))
    a = se[REF].loc[ids].to_numpy(float)
    b = se[COMP].loc[ids].to_numpy(float)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, len(ids), len(ids))
        out.append(np.sqrt(a[i, 0].sum() / a[i, 1].sum()) - np.sqrt(b[i, 0].sum() / b[i, 1].sum()))
    point = np.sqrt(a[:, 0].sum() / a[:, 1].sum()) - np.sqrt(b[:, 0].sum() / b[:, 1].sum())
    return float(point), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


SHORT = {"npe_qtrial_drift": "Mechanistic", "npe_qpool_drift": "Mechanistic", "hybrid": "Hybrid", "gbm": "Gradient boosting",
         "lmm_cov": "Covariate LMM", "last": "Last value"}


def subgroup_table(df, feat, extra=None, n_boot=1000, drop=()):
    L = []
    methods = [m for m in FOCUS if m in set(df.method)]
    L.append("| Subgroup | Patients | Visits | " +
             " | ".join(f"{SHORT[m]}" for m in methods) +
             f" | ΔRMSE mechanistic − GB (95 % CI) |")
    L.append("|---|---|---|" + "---|" * (len(methods) + 1))
    for gname, parts in subgroups(feat, extra, drop).items():
        L.append(f"| **{gname}** |" + " |" * (len(methods) + 3))
        for lab, mask in parts:
            pids = set(feat.pid[mask])
            d = df[df.pid.isin(pids)]
            nv = int((d.method == REF).sum())
            if len(pids) == 0 or nv == 0:
                continue
            if len(pids) < MIN_CELL:
                L.append(f"| {lab} | < {MIN_CELL} | — |" + " — |" * len(methods) + " suppressed |")
                continue
            cells = []
            for m in methods:
                b = _block(d[d.method == m])
                cv = "—" if not np.isfinite(b["cov"]) else f"{100 * b['cov']:.0f} %"
                cells.append(f"{b['rmse']:.2f} / {b['bias']:+.2f} / {cv}")
            if len(pids) >= MIN_PATIENTS:
                pt, lo, hi = delta_ci(df, pids, n_boot=n_boot)
                dc = f"{pt:+.2f} ({lo:+.2f} to {hi:+.2f})"
            else:
                dc = f"— (< {MIN_PATIENTS} patients)"
            L.append(f"| {lab} | {len(pids)} | {nv} | " + " | ".join(cells) + f" | {dc} |")
    return "\n".join(L)


def failure_section(df, feat, q=0.9):
    """Largest errors of the mechanistic reference (top 10 % absolute error per horizon)."""
    L = []
    ref = df[df.method == REF].copy()
    ref["ae"] = (ref.mu - ref.y).abs()
    ref["fail"] = ref.groupby("horizon").ae.transform(lambda x: x >= x.quantile(q))
    ref = ref.merge(feat, on="pid", how="left")
    f, nf = ref[ref.fail], ref[~ref.fail]
    L.append(f"Failures: the {100 * (1 - q):.0f} % of held-out visits with the largest absolute "
             f"error of the mechanistic reference within each horizon ({len(f)} of {len(ref)} "
             f"visits; error ≥ {f.ae.min():.1f} mL/min/1.73 m²).\n")
    over = (f.mu > f.y).mean()
    L.append(f"- Direction: the forecast was **too high** (observed eGFR fell more than "
             f"predicted) in {100 * over:.0f} % of failures and too low in {100 * (1 - over):.0f} %.")
    drop = ((f.y - f.e_ref) / f.e_ref)
    L.append(f"- Observed change from the last observed eGFR at failure visits: median "
             f"{100 * drop.median():+.0f} %; a fall ≥ 40 % in {100 * (drop <= -0.4).mean():.0f} % "
             f"and a rise ≥ 40 % in {100 * (drop >= 0.4).mean():.0f} % (all visits: "
             f"{100 * (((df[df.method == REF].y - df[df.method == REF].e_ref) / df[df.method == REF].e_ref) <= -0.4).mean():.0f} % "
             f"and {100 * (((df[df.method == REF].y - df[df.method == REF].e_ref) / df[df.method == REF].e_ref) >= 0.4).mean():.0f} %).")
    L.append(f"- Inside the 90 % interval despite the large error: "
             f"{100 * f['hit_0.9'].astype(float).mean():.0f} % of failures.")
    L.append("\n| Feature (median) | Failures | Other visits |")
    L.append("|---|---|---|")
    for col, lab, fmt in (("e_ref", "Last observed eGFR", ".1f"), ("slope", "Slope in the window (/y)", "+.2f"),
                          ("resid_sd", "Residual SD in the window", ".1f"), ("n_visits", "Visits in the window", ".0f"),
                          ("age", "Age at index", ".1f")):
        L.append(f"| {lab} | {f[col].median():{fmt}} | {nf[col].median():{fmt}} |")
    for col, lab in (("female", "Female"),):
        L.append(f"| {lab} (share) | {100 * f[col].mean():.0f} % | {100 * nf[col].mean():.0f} % |")
    # do the other methods miss the same visits?
    L.append("\nShared failures: of the reference's failure visits, the share that are also "
             "in the top 10 % of each other method (by chance: 10 %):\n")
    L.append("| Method | Shared | Method's own RMSE on the reference's failures |")
    L.append("|---|---|---|")
    key = set(zip(f.pid, f.horizon))
    for m in [x for x in FOCUS if x != REF and x in set(df.method)]:
        d = df[df.method == m].copy()
        d["ae"] = (d.mu - d.y).abs()
        d["fail"] = d.groupby("horizon").ae.transform(lambda x: x >= x.quantile(q))
        mk = set(zip(d.pid[d.fail], d.horizon[d.fail]))
        on = d[[k in key for k in zip(d.pid, d.horizon)]]
        L.append(f"| {vm.LABELS[m]} | {100 * len(key & mk) / len(key):.0f} % | "
                 f"{np.sqrt(np.mean((on.mu - on.y) ** 2)):.1f} |")
    return "\n".join(L)


def mimic_extra(feat, admissions):
    adm = pd.read_csv(admissions, usecols=["subject_id", "race", "insurance"],
                      dtype={"subject_id": str})
    adm = adm[adm.subject_id.isin(set(feat.pid))]

    def race_group(r):
        r = str(r).upper()
        if r.startswith("WHITE"):
            return "White"
        if r.startswith("BLACK"):
            return "Black"
        if r.startswith("HISPANIC") or "LATINO" in r:
            return "Hispanic/Latino"
        if r.startswith("ASIAN"):
            return "Asian"
        if r in ("UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER", "NAN"):
            return "Unknown"
        return "Other"
    adm["race_g"] = adm.race.map(race_group)
    known = adm[adm.race_g != "Unknown"]
    race = known.groupby("subject_id").race_g.agg(lambda s: s.value_counts().index[0])
    ins = adm.dropna(subset=["insurance"]).groupby("subject_id").insurance.agg(
        lambda s: s.value_counts().index[0])
    feat = feat.copy()
    feat["race"] = feat.pid.map(race).fillna("Unknown")
    feat["insurance"] = feat.pid.map(ins).fillna("Unknown")
    return feat, {"Race (most frequent recorded)": "race", "Insurance (most frequent)": "insurance"}


def thai_extra(feat, thai_dir):
    b = pd.read_csv(os.path.join(thai_dir, "baseline and lab data.csv"))
    b["pid"] = b["id"].astype(str)
    lab = {"albuminuria": {0: "A1", 1: "A2", 2: "A3"}}
    b["alb_cat"] = b.albuminuria.map(lab["albuminuria"])
    b["sglt2"] = b.sglt2i.map({1: "Yes", 0: "No"})
    b["raas"] = b.raasi.map({1: "Yes", 0: "No"})
    b["dm_s"] = b.dm.map({1: "Yes", 0: "No"})
    feat = feat.merge(b[["pid", "alb_cat", "sglt2", "raas", "dm_s"]], on="pid", how="left")
    extra = {"Albuminuria category (recorded)": "alb_cat", "SGLT2 inhibitor at baseline": "sglt2",
             "RAAS inhibitor at baseline": "raas"}
    if feat.dm_s.nunique() > 1:
        extra["Diabetes"] = "dm_s"
    return feat, extra, ("Albuminuria (UACR, mg/g)",)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True)
    ap.add_argument("--cohort", default=None, help="MIMIC-IV loader output")
    ap.add_argument("--admissions", default=None, help="MIMIC hosp/admissions.csv.gz")
    ap.add_argument("--thai-dir", default=None)
    ap.add_argument("--all-patients", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--ref", default=None,
                    help="mechanistic reference (default npe_qtrial_drift, else npe_qpool_drift)")
    a = ap.parse_args()
    out = outputs.results_dir(a.out_dir)
    df = pd.read_csv(a.rows, dtype={"pid": str})
    global REF
    REF = a.ref or ("npe_qtrial_drift" if (df.method == "npe_qtrial_drift").any() else "npe_qpool_drift")
    FOCUS[0] = REF
    for c in [c for c in df if c.startswith("hit_")]:
        df[c] = df[c].map({True: True, False: False, "True": True, "False": False})
    if a.thai_dir:
        import validate_external as ve
        cohort = ve.load_thai(a.thai_dir, dm_only=not a.all_patients)
    else:
        cohort = pd.read_csv(a.cohort, sep=None, engine="python", dtype={"patient_id": str})
    scored = set(df.pid)
    cohort = cohort[cohort.patient_id.astype(str).isin(scored)]
    patients, _ = vm.build_patients(cohort)
    assert {p["pid"] for p in patients} == scored, "scored patients could not be rebuilt"
    for p in patients:   # observed flags as the validation set them (imputation not needed here)
        for k in vm.COV_RANGES:
            p.setdefault(f"{k}_observed", bool(np.isfinite(p[k])))
    feat = window_features(patients)
    extra, drop = {}, ()
    if a.admissions:
        feat, extra = mimic_extra(feat, a.admissions)
    if a.thai_dir:
        feat, extra, drop = thai_extra(feat, a.thai_dir)
    title = a.title or f"Subgroup and failure analysis ({a.tag})"
    L = [f"# {title}\n",
         f"Source rows: `{os.path.basename(a.rows)}`; {len(feat)} patients, "
         f"{int((df.method == REF).sum())} held-out visits, all horizons pooled. Cells: RMSE / "
         f"bias (predicted − observed) / 90 % coverage, in mL/min/1.73 m². Subgroups come from "
         f"the observed window only. ΔRMSE: mechanistic reference ({vm.LABELS[REF]}) minus "
         f"gradient boosting, patient bootstrap ({a.n_boot} resamples); negative favours the "
         f"mechanistic model. Subgroups with fewer than {MIN_PATIENTS} patients are not compared, and those with fewer than {MIN_CELL} are suppressed; categories of race, insurance or treatment below {MIN_CELL} are pooled as \"Other or unknown\" so that no suppressed count can be recovered from the others. "
         f"The CIs are not adjusted for the number of subgroups: with about 25 comparisons, "
         f"one or two may exclude zero by chance alone, so a single subgroup difference is a "
         f"hypothesis, not a finding.\n",
         "## Subgroups\n", subgroup_table(df, feat, extra, n_boot=a.n_boot, drop=drop),
         "\n## Failure analysis\n", failure_section(df, feat)]
    path = os.path.join(out, f"subgroup_failure_{a.tag}.md")
    with open(path, "w", encoding="utf8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
