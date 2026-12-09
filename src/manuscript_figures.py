"""
Manuscript figures (aggregate only) from finished validation runs.

    python manuscript_figures.py --mimic-rows RUN_rows.csv --mimic-cohort ../data/_mimic_cohort.tsv \
        --thai-rows external_validation_thai_rows.csv --thai-dir /path/thai --out ../results/figures

Figure 1  workflow: the model, how it is personalised, how it was validated.
Figure 2  accuracy and calibration on MIMIC-IV (temporal test) and the Thai cohort.
Figure 3  subgroups: RMSE difference, mechanistic reference minus gradient boosting.
Figure 4  composite event (≥ 40 % fall or < 15) against the 4-variable KFRE.

The per-visit rows are restricted data and are read locally; only the figures and
`figure_numbers.json` (the plotted aggregates) are written.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import validate_mimic_patients as vm
import subgroup_failure as sf

REF = "npe_qtrial_drift"      # mechanistic reference (amendment 3); --ref to change
OTHERS = ["hybrid", "gbm", "lmm_cov", "last"]
NAME = {"hybrid": "Hybrid", "gbm": "Gradient boosting", "lmm_cov": "Covariate mixed model",
        "last": "Last observed value"}
COLOR = {"hybrid": "#5e3c99", "gbm": "#e08214", "lmm_cov": "#4393c3", "last": "#8c8c8c"}
MARK = {"hybrid": "D", "gbm": "s", "lmm_cov": "^", "last": "v"}


def set_reference(ref):
    """Make `ref` the mechanistic reference drawn in every figure."""
    global REF, KEY
    REF = ref
    KEY = [ref] + OTHERS
    NAME[ref], COLOR[ref], MARK[ref] = "Mechanistic (NPE)", "#1b7837", "o"


set_reference(REF)
COHORT = {"mimic": "MIMIC-IV, temporal test (855 patients)",
          "thai": "Thai cohort, external (537 patients)"}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def load_rows(path):
    df = pd.read_csv(path, dtype={"pid": str})
    for c in [c for c in df if c.startswith("hit_")]:
        df[c] = df[c].map({True: True, False: False, "True": True, "False": False})
    return df


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


# ------------------------------------------------------------------ Figure 1
def figure1(plt, nums):
    """Workflow schematic: the same words as the data figures."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-1.5, 101.5)
    ax.set_ylim(-1, 57)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc=fc, ec="#4d4d4d", lw=0.7))
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=8,
                fontweight="bold")
        ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=7,
                linespacing=1.3)

    def arrow(x0, y0, x1, y1, rad=0.0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#4d4d4d", shrinkA=0,
                                    shrinkB=0, connectionstyle=f"arc3,rad={rad}"))

    g, hi = "#f0f0f0", "#d9f0d3"
    ax.text(0, 56, "Model and personalisation", fontsize=9, va="top")
    top, hgt, w = 31, 20, 22.5
    xs = [0, 25.8, 51.6, 77.4]
    box(xs[0], top, w, hgt, "Mechanistic model",
        "dN/dt = −N·h(N),\neGFR = 120·N$^{0.8}$;\nhazard calibrated on\nCREDENCE and\n"
        "EMPA-KIDNEY", g)
    box(xs[1], top, w, hgt, "Neural posterior",
        "trained on virtual patients\nsimulated by the model;\nreads an eGFR history,\n"
        "returns injury rate\nand shape q", g)
    box(xs[2], top, w, hgt, "Population prior",
        "3-component mixture\nlearned from MIMIC-IV\ntraining patients\n"
        "(empirical Bayes);\n"
        + ("q fixed at the trial\nvalue (1.52)" if "qtrial" in REF else "q pooled at its mean"), g)
    box(xs[3], top, w, hgt, "Forecast",
        "eGFR at 1, 3 and 5 years\nwith a 90 % interval;\nP(eGFR < 30);\n"
        "P(fall ≥ 40 % or < 15)", hi)
    for x in xs[:3]:
        arrow(x + w + 0.2, top + hgt / 2, x + 25.8 - 0.2, top + hgt / 2)

    ax.text(0, 26, "Validation", fontsize=9, va="top")
    bot, bh = 0, 21
    box(0, bot, 31, bh, "MIMIC-IV training",
        f"type 2 diabetes; {nums['mimic_train']:,} patients,\nanchor years to 2016;\n"
        "2-year observed window;\nfits prior, noise, deviation\nand all comparators", g)
    box(35.5, bot, 31, bh, "Temporal test",
        f"MIMIC-IV, anchor years\n2017–2022; {nums['mimic_test']} patients,\n"
        f"{nums['mimic_visits']:,} held-out visits;\n{len(vm.METHODS)} methods, patient-\nbootstrap 95 % CIs", hi)
    box(71, bot, 30.4, bh, "External test",
        f"Thai outpatient CKD cohort,\n2018–2022; {nums['thai_test']} patients\n"
        f"with diabetes, {nums['thai_visits']} visits;\nall parts frozen; plan\n"
        "committed before scoring", hi)
    arrow(15.5, bot + bh + 0.2, xs[2] + w / 2 - 4, top - 0.2, rad=-0.15)
    ax.text(31.5, 27.3, "fitted on", fontsize=7, color="#4d4d4d", ha="left", va="center")
    arrow(xs[3] + w / 2 - 3, top - 0.2, 51, bot + bh + 0.2, rad=0.1)
    arrow(xs[3] + w / 2 + 3, top - 0.2, 86, bot + bh + 0.2, rad=-0.05)
    ax.text(91, 26.5, "scored,\nunchanged", fontsize=7, color="#4d4d4d", ha="left", va="center")
    return fig


# ------------------------------------------------------------------ Figure 2
def figure2(plt, runs, nums):
    fig = plt.figure(figsize=(7.2, 5.6), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1, 1.05], hspace=0.04)
    axa = top.subplots(1, 2, gridspec_kw=dict(width_ratios=[3, 2]), sharey=True)
    axb = bot.subplots(1, 3, gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    out = {}
    short = {"mimic": "MIMIC-IV, temporal test", "thai": "Thai cohort, external"}
    # a, b: RMSE by horizon
    for j, (ck, r) in enumerate(runs.items()):
        ax = axa[j]
        hs = [h for h in ("1y", "3y", "5y") if r["tables"].get(h, {}).get(REF, {}).get("n", 0)]
        x = np.arange(len(hs))
        off = np.linspace(-0.28, 0.28, len(KEY))
        for k, m in enumerate(KEY):
            y = [r["tables"][h][m]["rmse"] for h in hs]
            ax.plot(x + off[k], y, MARK[m], color=COLOR[m], ms=5.5 if m == KEY[0] else 4.5,
                    label=NAME[m], zorder=3 if m == KEY[0] else 2)
            out[f"rmse_{ck}_{m}"] = dict(zip(hs, [round(v, 2) for v in y]))
        ax.set_xticks(x, [f"{h[:-1]} year" + ("s" if h != "1y" else "") +
                          f"\n({r['tables'][h]['npe_qpool_drift']['n']} visits)" for h in hs])
        ax.set_xlim(-0.55, len(hs) - 0.45)
        ax.set_title(short[ck])
        letter(ax, "ab"[j], dx=-0.16 if j == 0 else -0.08)
    axa[0].set_ylabel("RMSE (mL/min/1.73 m²)")
    axa[0].set_ylim(0, None)
    lo_ = min(min(v.values()) for k, v in out.items() if k.startswith("rmse"))
    axa[0].set_ylim(max(0, np.floor(lo_ - 2)), None)
    axa[1].legend(loc="upper left", fontsize=7, ncol=1, handletextpad=0.3, borderaxespad=0.1)
    # c, d: calibration of the predictive intervals
    for j, (ck, r) in enumerate(runs.items()):
        ax = axb[j]
        ax.plot([0, 1], [0, 1], ls="--", lw=0.6, color="#4d4d4d")
        df = r["df"]
        for m in KEY:
            d = df[df.method == m]
            cov = [d[f"hit_{lv:g}"].astype(float).mean() for lv in vm.LEVELS]
            ax.plot(vm.LEVELS, cov, "-", marker=MARK[m], ms=2.5, lw=1.4 if m == KEY[0] else 0.8,
                    color=COLOR[m], zorder=3 if m == KEY[0] else 2)
            out[f"coverage90_{ck}_{m}"] = round(float(d["hit_0.9"].astype(float).mean()), 3)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("nominal coverage")
        if j == 0:
            ax.set_ylabel("observed coverage")
        ax.set_title(("MIMIC-IV" if ck == "mimic" else "Thai cohort") + ": intervals")
        letter(ax, "cd"[j], dx=-0.28 if j == 0 else -0.14)
    # e: ΔRMSE vs gradient boosting, both cohorts, with CIs
    ax = axb[2]
    ms = [m for m in KEY if m != "gbm"]
    for j, (ck, r) in enumerate(runs.items()):
        for k, m in enumerate(ms):
            pt = r["tables"]["all"][m]["rmse"] - r["tables"]["all"]["gbm"]["rmse"]
            lo, hi = r["ci"]["gbm"][m]["rmse"]
            y = k + (-0.17 if j == 0 else 0.17)
            ax.plot([lo, hi], [y, y], lw=1.0, color=COLOR[m])
            ax.plot(pt, y, "o", ms=4, color=COLOR[m], mfc=COLOR[m] if j == 0 else "white",
                    mew=1.0, label=(["MIMIC-IV", "Thai"][j] if k == 0 else None))
            out[f"delta_rmse_vs_gbm_{ck}_{m}"] = [round(pt, 2), round(lo, 2), round(hi, 2)]
    ax.axvline(0, lw=0.6, color="#4d4d4d")
    ax.set_yticks(range(len(ms)), ["Mechanistic", "Hybrid", "Covariate\nmixed model",
                                   "Last value"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(ms) - 0.5, -0.9)
    ax.set_xlabel("ΔRMSE vs gradient boosting\n← better        worse →")
    ax.set_title("All horizons")
    leg = ax.legend(loc="upper right", fontsize=7, handletextpad=0.2, borderaxespad=0.0,
                    ncol=2, columnspacing=0.6)
    for h in leg.legend_handles:
        h.set_color("#4d4d4d")
    letter(ax, "e", dx=-0.5)
    return fig, out


# ------------------------------------------------------------------ Figure 3
GROUPS = ["Sex", "Age at index", "Last observed eGFR", "Observed slope in the window",
          "Variability in the window (residual SD)", "Visits in the window"]
GLABEL = {"Observed slope in the window": "Slope in the window (mL/min/1.73 m²/y)",
          "Variability in the window (residual SD)": "Variability in the window",
          "Last observed eGFR": "Last observed eGFR (mL/min/1.73 m²)"}


def figure3(plt, runs, n_boot):
    import matplotlib.transforms as mtrans
    rows, out = [], {}
    for ck, r in runs.items():
        sub = sf.subgroups(r["feat"])
        for g in GROUPS:
            for lab, mask in sub[g]:
                pids = set(r["feat"].pid[mask])
                if len(pids) < sf.MIN_PATIENTS:
                    est = (np.nan, np.nan, np.nan)
                else:
                    est = sf.delta_ci(r["df"], pids, n_boot=n_boot)
                lab_n = lab if not lab.startswith(("Low", "High")) else lab.split(" (")[0]
                rows.append(dict(cohort=ck, group=g, label=lab_n, n=len(pids), est=est))
                out[f"{ck}|{g}|{lab_n}"] = [len(pids)] + [round(v, 2) for v in est]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 5.2), sharey=True, layout="constrained")
    labels = []
    for g in GROUPS:
        labels.append(("head", GLABEL.get(g, g)))
        for lab in dict.fromkeys(rw["label"] for rw in rows if rw["group"] == g):
            labels.append((g, lab))
    ypos = {lab: k for k, lab in enumerate(labels)}
    for j, ck in enumerate(runs):
        ax = axs[j]
        for rw in (x for x in rows if x["cohort"] == ck):
            y = ypos[(rw["group"], rw["label"])]
            pt, lo, hi = rw["est"]
            if np.isfinite(pt):
                c = COLOR[REF] if hi < 0 else COLOR["gbm"] if lo > 0 else "#4d4d4d"
                ax.plot([lo, hi], [y, y], lw=1.0, color=c)
                ax.plot(pt, y, "o", ms=4, color=c)
            ax.text(1.02, y, f"{rw['n']}", transform=mtrans.blended_transform_factory(ax.transAxes, ax.transData),
                    fontsize=7, va="center", ha="left", color="#4d4d4d", clip_on=False)
        ax.axvline(0, lw=0.6, color="#4d4d4d")
        ax.set_title("MIMIC-IV, temporal test" if ck == "mimic" else "Thai cohort, external")
        ax.set_xlabel("ΔRMSE vs gradient boosting\n← mechanistic better")
        ax.text(1.02, -0.6, "n", transform=mtrans.blended_transform_factory(
            ax.transAxes, ax.transData), fontsize=7, ha="left", va="center", color="#4d4d4d")
        letter(ax, "ab"[j], dx=-0.08 if j else -0.75, dy=1.05)
    axs[0].set_yticks(range(len(labels)),
                      [lab if g != "head" else lab for g, lab in labels])
    for t, (g, _) in zip(axs[0].get_yticklabels(), labels):
        if g == "head":
            t.set_fontweight("bold")
    axs[0].set_ylim(len(labels) - 0.4, -0.9)
    axs[0].tick_params(axis="y", length=0)
    lims = [min(a.get_xlim()[0] for a in axs), max(a.get_xlim()[1] for a in axs)]
    for a in axs:
        a.set_xlim(lims)
    return fig, out


# ------------------------------------------------------------------ Figure 4
def figure4(plt, runs):
    """ΔAUC vs the KFRE within each horizon (the KFRE has one score per patient, so
    pooling horizons would favour the methods), last observed eGFR < 60."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, layout="constrained")
    out = {}
    ms = KEY
    for j, (ck, r) in enumerate(runs.items()):
        ax = axs[j]
        bh = r["composite"]["by_horizon"]
        hs = [h for h in ("1y", "3y", "5y") if h in bh and bh[h].get("delta")]
        offs = dict(zip(hs, np.linspace(-0.17, 0.17, len(hs)) if len(hs) > 1 else [0.0]))
        for k, m in enumerate(ms):
            for h in hs:
                pt = bh[h][m]["auc"] - bh[h]["kfre_auc"]
                lo, hi = bh[h]["delta"][m]
                y = k + offs[h]
                ax.plot([lo, hi], [y, y], lw=1.0, color=COLOR[m])
                ax.plot(pt, y, MARK[m], ms=4.5, color=COLOR[m],
                        mfc=COLOR[m] if h == hs[0] else "white", mew=1.0)
                out[f"delta_auc_vs_kfre_{ck}_{h}_{m}"] = [round(pt, 3), round(lo, 3), round(hi, 3)]
        for h in hs:
            out[f"kfre_auc_{ck}_{h}"] = round(bh[h]["kfre_auc"], 3)
            out[f"composite_n_{ck}_{h}"] = [bh[h]["n"], bh[h]["events"]]
        ax.axvline(0, lw=0.6, color="#4d4d4d")
        ax.set_title("MIMIC-IV, temporal test" if ck == "mimic" else "Thai cohort, external")
        ax.set_xlabel("ΔAUC vs KFRE (4-variable)\nbetter than KFRE →")
        letter(ax, "ab"[j], dx=-0.08 if j else -0.62, dy=1.07)
    axs[0].set_yticks(range(len(ms)), [NAME[m] for m in ms])
    axs[0].invert_yaxis()
    axs[0].tick_params(axis="y", length=0)
    lims = [min(a.get_xlim()[0] for a in axs), max(a.get_xlim()[1] for a in axs)]
    for a in axs:
        a.set_xlim(lims)
    from matplotlib.lines import Line2D
    axs[1].legend([Line2D([], [], marker="o", ls="", color="#4d4d4d"),
                   Line2D([], [], marker="o", ls="", color="#4d4d4d", mfc="white")],
                  ["1 year", "3 years"], loc="lower right", fontsize=7, handletextpad=0.2,
                  borderaxespad=0.1)
    return fig, out


def build(a):
    plt = style()
    vm.REFERENCES = [REF, "gbm"]
    import validate_external as ve
    runs = {}
    for ck, rows_path in (("mimic", a.mimic_rows), ("thai", a.thai_rows)):
        df = load_rows(rows_path)
        tables, ev, ci = vm.summarize(df, n_boot=a.n_boot, seed=0)
        composite = vm.summarize_composite(df, n_boot=a.n_boot, seed=0)
        if ck == "mimic":
            cohort = pd.read_csv(a.mimic_cohort, sep=None, engine="python", dtype={"patient_id": str})
        else:
            cohort = ve.load_thai(a.thai_dir)
        cohort = cohort[cohort.patient_id.astype(str).isin(set(df.pid))]
        patients, _ = vm.build_patients(cohort)
        feat = sf.window_features(patients)
        runs[ck] = dict(df=df, tables=tables, ci=ci, composite=composite, feat=feat)
    nums = dict(mimic_eligible=a.mimic_eligible, mimic_train=a.mimic_train,
                mimic_test=runs["mimic"]["df"].pid.nunique(),
                mimic_visits=int((runs["mimic"]["df"].method == REF).sum()),
                thai_test=runs["thai"]["df"].pid.nunique(),
                thai_visits=int((runs["thai"]["df"].method == REF).sum()))
    figs, numbers = {}, dict(cohorts=nums)
    figs["fig1_workflow"] = figure1(plt, nums)
    figs["fig2_accuracy_calibration"], numbers["fig2"] = figure2(plt, runs, nums)
    figs["fig3_subgroups"], numbers["fig3"] = figure3(plt, runs, a.n_boot)
    figs["fig4_composite_vs_kfre"], numbers["fig4"] = figure4(plt, runs)
    return plt, figs, numbers


def main():
    ap = argparse.ArgumentParser(description="Manuscript figures (aggregate only)")
    ap.add_argument("--mimic-rows", required=True)
    ap.add_argument("--mimic-cohort", required=True)
    ap.add_argument("--thai-rows", required=True)
    ap.add_argument("--thai-dir", required=True)
    ap.add_argument("--mimic-eligible", type=int, default=9517)
    ap.add_argument("--mimic-train", type=int, default=8662)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="npe_qtrial_drift", help="mechanistic reference")
    a = ap.parse_args()
    set_reference(a.ref)
    os.makedirs(a.out, exist_ok=True)
    plt, figs, numbers = build(a)
    for name, fig in figs.items():
        fig.savefig(os.path.join(a.out, name + ".png"))
        plt.close(fig)
    with open(os.path.join(a.out, "figure_numbers.json"), "w") as fh:
        json.dump(numbers, fh, indent=1, ensure_ascii=False)
    print(json.dumps(numbers, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
