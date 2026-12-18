#!/usr/bin/env python3
"""
SCE 520 - Activity 1: train PCA / DPCA on normal data, validate on independent
test runs of every fault, and report detection rate, false alarm rate and delay.

Usage:  python src/evaluate.py [--data data] [--lags 2] [--cpv 0.90] [--alpha 0.99]
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from detectors import PCADetector
from metrics import detection_rate, false_alarm_rate, detection_delay

FAULT_NAMES = {1: "A/C feed ratio, B comp. const. (step)", 2: "B composition, A/C ratio const. (step)",
    3: "D feed temperature (step)", 4: "Reactor CW inlet temp. (step)", 5: "Condenser CW inlet temp. (step)",
    6: "A feed loss (step)", 7: "C header pressure loss (step)", 8: "A, B, C feed composition (random)",
    9: "D feed temperature (random)", 10: "C feed temperature (random)", 11: "Reactor CW inlet temp. (random)",
    12: "Condenser CW inlet temp. (random)", 13: "Reaction kinetics (slow drift)", 14: "Reactor CW valve (sticking)",
    15: "Condenser CW valve (sticking)", 16: "Unknown", 17: "Unknown", 18: "Unknown", 19: "Unknown", 20: "Unknown"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--figs", default="figures"); ap.add_argument("--lags", type=int, default=2)
    ap.add_argument("--cpv", type=float, default=0.90); ap.add_argument("--alpha", type=float, default=0.99)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.figs, exist_ok=True)
    meta = json.load(open(os.path.join(a.data, "metadata.json")))
    onset = meta["_info"]["fault_onset_sample"]
    L = lambda n: np.load(os.path.join(a.data, n + ".npy"))
    Xtr, Xval, Xte = L("normal_train"), L("normal_val"), L("normal_test")

    models = {"PCA": PCADetector(0, a.cpv, a.alpha).fit(Xtr).calibrate(Xval),
              "DPCA": PCADetector(a.lags, a.cpv, a.alpha).fit(Xtr).calibrate(Xval)}
    info = {k: dict(lags=m.lags, components=m.a, variables=int(m.P.shape[0]),
                    T2_limit=float(m.T2_lim), SPE_limit=float(m.SPE_lim),
                    T2_limit_theory=float(m.T2_theory), SPE_limit_theory=float(m.SPE_theory))
            for k, m in models.items()}

    rows, far_rows = [], []
    for k, m in models.items():
        al, *_ = m.alarms(Xte)
        for s, v in al.items():
            far_rows.append(dict(model=k, statistic=s, FAR_normal_test=false_alarm_rate(v[m.lags:])))
        # also theoretical limits, to show why limits were calibrated
        T2, SPE = m.statistics(Xte)
        far_rows.append(dict(model=k, statistic="T2 (theoretical limit)",
                             FAR_normal_test=100*np.mean(T2[m.lags:] > m.T2_theory)))
        far_rows.append(dict(model=k, statistic="SPE (theoretical limit)",
                             FAR_normal_test=100*np.mean(SPE[m.lags:] > m.SPE_theory)))

    files = sorted(glob.glob(os.path.join(a.data, "fault_*_test.npy")))
    stats_store = {}
    for f in files:
        fid = int(os.path.basename(f).split("_")[1]); X = np.load(f)
        for k, m in models.items():
            al, T2, SPE = m.alarms(X)
            stats_store[(fid, k)] = (T2, SPE)
            for s, v in al.items():
                rows.append(dict(fault=fid, description=FAULT_NAMES[fid], model=k, statistic=s,
                                 detection_rate=detection_rate(v, onset),
                                 FAR_before_onset=false_alarm_rate(v[m.lags:onset]),
                                 delay_min=detection_delay(v, onset),
                                 shutdown=meta[os.path.basename(f)[:-4]]["shutdown"]))
    df = pd.DataFrame(rows); far = pd.DataFrame(far_rows)
    df.to_csv(os.path.join(a.out, "per_fault_results.csv"), index=False)
    far.to_csv(os.path.join(a.out, "false_alarm_rates.csv"), index=False)
    json.dump(info, open(os.path.join(a.out, "model_info.json"), "w"), indent=2)

    # wide summary tables
    piv = df.pivot_table(index="fault", columns=["model", "statistic"], values="detection_rate").round(1)
    dly = df.pivot_table(index="fault", columns=["model", "statistic"], values="delay_min", dropna=False)
    piv.to_csv(os.path.join(a.out, "summary_detection_rate.csv"))
    dly.to_csv(os.path.join(a.out, "summary_delay_min.csv"))
    print(json.dumps(info, indent=1)); print(far.round(2).to_string(index=False))
    print(piv.to_string()); print(dly.to_string())

    # ---------- figures ----------
    t = np.arange(Xte.shape[0]) * 3 / 60
    for fid in sorted({r["fault"] for r in rows}):
        fig, ax = plt.subplots(2, 2, figsize=(10, 5.5), sharex=True)
        for j, k in enumerate(models):
            for i, (lab, lim) in enumerate([("T$^2$", models[k].T2_lim), ("SPE", models[k].SPE_lim)]):
                y = stats_store[(fid, k)][i]; tt = np.arange(len(y)) * 3 / 60
                ax[i, j].semilogy(tt, y, lw=.7, color="tab:blue")
                ax[i, j].axhline(lim, color="r", ls="--", lw=1, label="99% limit")
                ax[i, j].axvline(onset * 3 / 60, color="k", ls=":", lw=1, label="fault onset")
                ax[i, j].set_ylabel(f"{k} {lab}")
        ax[0, 0].legend(fontsize=8); ax[1, 0].set_xlabel("time (h)"); ax[1, 1].set_xlabel("time (h)")
        fig.suptitle(f"IDV({fid}) – {FAULT_NAMES[fid]}"); fig.tight_layout()
        fig.savefig(os.path.join(a.figs, f"fault_{fid:02d}_charts.png"), dpi=110); plt.close(fig)

    # normal test chart
    fig, ax = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True)
    m = models["DPCA"]; T2, SPE = m.statistics(Xte)
    for i, (y, lim, lab) in enumerate([(T2, m.T2_lim, "DPCA T$^2$"), (SPE, m.SPE_lim, "DPCA SPE")]):
        ax[i].semilogy(t, y, lw=.7); ax[i].axhline(lim, color="r", ls="--"); ax[i].set_ylabel(lab)
    ax[1].set_xlabel("time (h)"); fig.suptitle("Independent normal test run (no fault)")
    fig.tight_layout(); fig.savefig(os.path.join(a.figs, "normal_test_charts.png"), dpi=110); plt.close(fig)

    # bar chart of detection rates
    comb = df[df.statistic == "Combined"].pivot(index="fault", columns="model", values="detection_rate")
    ax = comb[["PCA", "DPCA"]].plot.bar(figsize=(11, 4), width=.8)
    ax.axhline(100 * (1 - a.alpha), color="gray", ls=":", lw=1)
    ax.set_ylabel("detection rate (%)"); ax.set_xlabel("fault IDV")
    ax.set_title("Detection rate per fault (T$^2$ OR SPE, 99% limits)"); plt.tight_layout()
    plt.savefig(os.path.join(a.figs, "detection_rate_bar.png"), dpi=110); plt.close()

if __name__ == "__main__":
    main()
