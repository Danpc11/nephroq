"""
EXTERNAL VALIDATION  ·  frozen MIMIC-IV components scored on an independent cohort

Every component (noise model, population prior, posterior networks, between-visit
deviation and drift, gradient boosting, hybrid, mixed models) is learned on the
MIMIC-IV training patients of the temporal split, exactly as in
validate_mimic_patients.run, and then applied unchanged to the patients of an
external cohort. The analysis plan is docs/EXTERNAL_VALIDATION_PLAN.md.

Supported external cohort: the Thai outpatient CKD cohort of Anumas et al. 2025
(Renal Failure, doi 10.1080/0886022X.2025.2593732), files from
github.com/CKDprogression/Predictors-of-Rapid-eGFR-Decline-in-CKD.

    python src/validate_external.py --thai-dir <dir with the two csv files> \
        --patients <mimic>/hosp/patients.csv.gz --threads 24

Per-patient rows stay in the output directory; only the aggregate report and
figure are meant to be shared.
"""
import argparse
import os

import numpy as np
import pandas as pd

import egfr_measurement as em
import outputs
import validate_mimic_patients as vm

HERE = os.path.dirname(os.path.abspath(__file__))
UACR_BY_CATEGORY = {0: 10.0, 1: 95.0, 2: 600.0}      # KDIGO A1/A2/A3 -> mg/g (pre-specified)
THAI_SOURCE = ("Thai outpatient CKD cohort (Thammasat University Hospital, 2018-2022; "
               "Anumas et al. 2025, doi 10.1080/0886022X.2025.2593732)")


UACR_NOTE = {
    "category": ("UACR is not measured in this cohort: each patient's albuminuria category is "
                 "mapped to a representative value (A1 10, A2 95, A3 600 mg/g), so the last "
                 "column (UACR not imputed) equals the middle one."),
    "missing": ("UACR is treated as missing and imputed with the MIMIC-IV training median for "
                "every patient, so the last column (UACR measured) is empty."),
}


def load_thai(folder, dm_only=True, uacr_mode="category"):
    """The two published csv files -> a cohort table in the MIMIC loader's format.
    uacr_mode "category" maps A1/A2/A3 to representative values; "missing" leaves
    UACR missing so it is imputed with the MIMIC training median."""
    base = pd.read_csv(os.path.join(folder, "baseline and lab data.csv"))
    cr = pd.read_csv(os.path.join(folder, "longitudinal_creatinine.csv"))
    if dm_only:
        base = base[base.dm == 1]
    base = base.set_index("id")
    cr = cr[cr.id.isin(base.index) & np.isfinite(cr.cr) & (cr.cr > 0)].copy()
    b = base.loc[cr.id]
    female = (b.gender.to_numpy() == 2)
    t = cr.day.to_numpy(float) / 365.25
    age = b.age.to_numpy(float) + t
    cr["egfr"] = em.egfr_cr(cr.cr.to_numpy(float), age, female)
    uacr = (b.albuminuria.map(UACR_BY_CATEGORY).to_numpy(float) if uacr_mode == "category"
            else np.full(len(b), np.nan))
    out = pd.DataFrame(dict(
        patient_id=cr.id.astype(str).to_numpy(), time_years=t, egfr=cr.egfr.to_numpy(),
        age_at_index=b.age.to_numpy(float), sex=np.where(female, "F", "M"),
        hba1c=np.nan, uacr=uacr, sbp=b.sbp.to_numpy(float),
        hba1c_baseline_strict=np.nan, uacr_baseline_strict=uacr,
        sbp_baseline_strict=b.sbp.to_numpy(float),
        hba1c_imputed=False, uacr_imputed=False, sbp_imputed=False))
    return out.sort_values(["patient_id", "time_years"]).reset_index(drop=True)


def run_external(mimic_cohort, ext_cohort, patients_csv=None, seed=0, n_boot=1000,
                 verbose=True, title="External validation", source="", uacr_note=None,
                 **fit_kw):
    patients, _ = vm.build_patients(mimic_cohort)
    is_test, split = vm.split_patients(patients, patients_csv, seed=seed)
    train = [p for p, z in zip(patients, is_test) if not z]
    reasons = {}
    ext, excl = vm.build_patients(ext_cohort, reasons=reasons)
    if len(ext) < 20:
        raise ValueError(f"only {len(ext)} eligible external patients")
    n_imputed_ext = {k: int(sum(not np.isfinite(p[k]) for p in ext)) for k in vm.COV_RANGES}
    cov_medians, n_imputed = vm.impute_covariates(train, ext)
    if verbose:
        print(f"MIMIC-IV training patients: {len(train)} ({split}); external eligible: "
              f"{len(ext)} of {ext_cohort.patient_id.nunique()} (excluded {excl}); "
              f"imputed {n_imputed}")
    c = vm.fit_components(train, seed=seed, verbose=verbose, **fit_kw)
    df, diag = vm.score_rows(ext, c["nets"], c["mlp"], c["lmm"], c["gbm"], c["hybrid"],
                             c["prior"], c["noise"], c["dev"], c["persist"], c["prior_sd"],
                             verbose=verbose, lmm_cov=c["lmm_cov"], dev_qpool=c["dev_qpool"],
                             dev_drift=c["dev_drift"], dev_qtrial=c["dev_qtrial"])
    tables, ev, ci = vm.summarize(df, n_boot=n_boot, seed=seed)
    composite = vm.summarize_composite(df, n_boot=n_boot, seed=seed)
    scale, df_ = c["noise"]
    lc = c["lmm_cov"]
    meta = dict(
        title=title, n_cohort=int(ext_cohort.patient_id.nunique()), n_eligible=len(ext),
        excl=excl, split=(f"external: all components learned on the {len(train)} MIMIC-IV "
                          f"training patients ({split}) and frozen; scored on {source}"),
        n_train=len(train), n_test=len(ext), cov_medians=cov_medians, n_imputed=n_imputed,
        n_imputed_ext=n_imputed_ext,
        noise=dict(scale=scale, df=df_, sd=vm._noise_sd_equivalent(scale, df_),
                   n_pairs=c["n_pairs"], fixed=False),
        composite=composite, deviation=c["dev"], deviation_qpool=c["dev_qpool"],
        deviation_drift=c["dev_drift"], q_pooled=c["qprior"].extra["q_pooled"],
        dev_qtrial=c["dev_qtrial"],
        lmm_cov=(None if lc is None else
                 dict(beta=[round(float(b), 3) for b in lc["beta"]], D=np.round(lc["D"], 2).tolist(),
                      sigma2=round(lc["sigma2"], 2), covariates=list(lc["centre"]))),
        identifiability=vm.identifiability_summary(diag),
        prior=dict(K=c["prior"].extra["K"], components=c["prior"].summary(),
                   heldout={k: round(v, 3) for k, v in
                            c["prior"].extra["heldout_loglik_per_patient"].items()},
                   stability=c["prior"].extra.get("stability"),
                   n_boot=c["prior"].extra.get("n_boot")),
        ess=float(df.loc[df.method == "npe_eb", "ess"].mean()),
        selection=vm.selection_table(ext_cohort, reasons, None),
        provenance=vm.provenance(ext_cohort, c["nets"], seed))
    if uacr_note:
        meta["uacr_note"] = uacr_note
    return df, tables, ev, ci, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="External validation of frozen MIMIC-IV components")
    ap.add_argument("--cohort", default=os.path.join(HERE, "..", "data", "_mimic_cohort.tsv"),
                    help="MIMIC-IV loader output (training data)")
    ap.add_argument("--patients", default=None, help="MIMIC hosp/patients.csv.gz (temporal split)")
    ap.add_argument("--thai-dir", required=True)
    ap.add_argument("--all-patients", action="store_true",
                    help="include patients without diabetes (sensitivity)")
    ap.add_argument("--uacr", choices=["category", "missing"], default="category")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--prior-boot", type=int, default=30)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--quick", action="store_true", help="small networks (smoke runs)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0,
                    help="non-zero: networks retrained with this seed (robustness runs)")
    a = ap.parse_args()
    print(f"Using at most {outputs.limit_threads(a.threads)} cores")
    RESULTS = outputs.results_dir(a.out_dir)
    vm.REFERENCES = ["npe_qpool_drift", "gbm"]        # pre-specified (plan, section Outcomes)
    mimic = pd.read_csv(a.cohort, sep=None, engine="python", dtype={"patient_id": str})
    thai = load_thai(a.thai_dir, dm_only=not a.all_patients, uacr_mode=a.uacr)
    who = "all patients" if a.all_patients else "patients with diabetes"
    src = f"{THAI_SOURCE}, {who}, UACR {a.uacr}"
    kw = (dict(npe_kwargs=dict(n_train=6000, epochs=2, save=False), n_boot=100, prior_boot=3)
          if a.quick else dict(n_boot=a.n_boot, prior_boot=a.prior_boot))
    df, tables, ev, ci, meta = run_external(
        mimic, thai, a.patients, title="External validation on a Thai outpatient CKD cohort",
        source=src, uacr_note=UACR_NOTE[a.uacr], seed=a.seed, **kw)
    base = f"external_validation_thai{a.tag}"
    df.to_csv(os.path.join(RESULTS, base + "_rows.csv"), index=False)
    text = vm.report(tables, ev, ci, meta)
    with open(os.path.join(RESULTS, base + ".md"), "w", encoding="utf8") as f:
        f.write(text)
    vm.plot(df, tables, os.path.join(RESULTS, base + ".png"))
    print(text)
