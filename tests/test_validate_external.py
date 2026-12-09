"""External validation: the Thai loader produces the MIMIC cohort format and
frozen components score the external patients."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import validate_external as ve  # noqa: E402
import validate_mimic_patients as vm  # noqa: E402


def _thai_files(tmp_path, n=30, seed=0):
    rng = np.random.default_rng(seed)
    base = pd.DataFrame(dict(id=np.arange(1, n + 1), age=rng.uniform(40, 80, n),
                             gender=rng.integers(1, 3, n), dm=(np.arange(n) % 3 != 0).astype(int),
                             sbp=rng.uniform(110, 160, n), albuminuria=rng.integers(0, 3, n)))
    rows = []
    for i in base.id:
        cr0 = rng.uniform(0.8, 2.0)
        for d in np.arange(0, 4 * 365, 60):
            rows.append((i, cr0 * (1 + 0.05 * d / 365) * rng.lognormal(0, 0.05), d))
    base.to_csv(tmp_path / "baseline and lab data.csv", index=False)
    pd.DataFrame(rows, columns=["id", "cr", "day"]).to_csv(tmp_path / "longitudinal_creatinine.csv",
                                                           index=False)
    return tmp_path


def test_thai_loader_matches_the_mimic_cohort_format(tmp_path):
    c = ve.load_thai(_thai_files(tmp_path))
    assert c.patient_id.nunique() == 20                       # diabetes only
    assert set(c.sex) <= {"F", "M"} and c.hba1c.isna().all()
    assert set(c.uacr.dropna()) <= set(ve.UACR_BY_CATEGORY.values())
    assert (c.egfr > 0).all() and c.groupby("patient_id").time_years.min().eq(0).all()
    patients, _ = vm.build_patients(c)
    assert len(patients) > 0 and all("1y" in p["future"] or "3y" in p["future"] for p in patients)
    m = ve.load_thai(tmp_path, dm_only=False, uacr_mode="missing")
    assert m.patient_id.nunique() == 30 and m.uacr.isna().all()


def test_external_pipeline_reports_with_an_empty_horizon(tmp_path):
    """Frozen components score the external cohort; a horizon without visits (the Thai
    follow-up ends before 5 years) must not break the report or the figure."""
    import personalize as pz
    from test_validate_mimic import _synthetic_cohort
    mimic, groups = _synthetic_cohort()
    pfile = tmp_path / "patients.csv.gz"
    groups.to_csv(pfile, index=False)
    thai = ve.load_thai(_thai_files(tmp_path, n=60))
    df, tables, ev, ci, meta = ve.run_external(
        mimic, thai, str(pfile), n_boot=30, verbose=False, mlp=pz.train(n_train=600, save=False),
        prior_boot=2, train_draws=50, npe_kwargs=dict(n_train=3000, epochs=1, save=False))
    assert meta["n_test"] == len(set(df.pid)) and "5y" not in set(df.horizon)
    assert np.isfinite(tables["all"]["npe_qpool_drift"]["rmse"])
    assert np.isfinite(tables["all"]["npe_qtrial_drift"]["rmse"])
    text = vm.report(tables, ev, ci, meta)
    assert text.startswith("# External validation") and "Horizon 5y" not in text and "| nan |" not in text
    vm.plot(df, tables, str(tmp_path / "ext.png"))
