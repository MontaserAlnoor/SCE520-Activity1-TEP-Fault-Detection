#!/usr/bin/env python3
"""
SCE 520 - Activity 1: quick look at the generated data.
For every fault, how far does each variable move after onset, in units of its
normal standard deviation? Gives a heat map and a table of the top-3 variables.

Usage:  python src/analyze_data.py [--data data]
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = [f"XMEAS({i})" for i in range(1, 42)] + [f"XMV({i})" for i in range(1, 12)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results"); ap.add_argument("--figs", default="figures")
    a = ap.parse_args()
    onset = json.load(open(os.path.join(a.data, "metadata.json")))["_info"]["fault_onset_sample"]
    Xtr = np.load(os.path.join(a.data, "normal_train.npy"))
    mu, sd = Xtr.mean(0), Xtr.std(0, ddof=1); sd[sd < 1e-8] = 1
    rows, H = [], []
    for f in sorted(glob.glob(os.path.join(a.data, "fault_*_test.npy"))):
        fid = int(os.path.basename(f).split("_")[1]); X = np.load(f)[onset:]
        z = np.sqrt(np.mean(((X - mu) / sd) ** 2, axis=0))      # RMS deviation in sigmas
        H.append(z); top = np.argsort(z)[::-1][:3]
        rows.append(dict(fault=fid, max_rms_sigma=round(float(z.max()), 1),
                         top_variables=", ".join(f"{NAMES[i]} ({z[i]:.1f})" for i in top)))
    H = np.array(H); df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "data_analysis_top_variables.csv"), index=False)
    print(df.to_string(index=False))
    fig, ax = plt.subplots(figsize=(13, 5))
    im = ax.imshow(np.log10(H), aspect="auto", cmap="viridis", vmin=0, vmax=2)
    ax.set_yticks(range(len(df))); ax.set_yticklabels([f"IDV({f})" for f in df.fault])
    ax.set_xticks(range(52)); ax.set_xticklabels([n.replace("XMEAS", "M").replace("XMV", "V") for n in NAMES],
                                                  rotation=90, fontsize=7)
    cb = fig.colorbar(im); cb.set_label("log10 (RMS deviation / normal σ)")
    ax.set_title("How much each variable moves after the fault (1 = normal noise level)")
    fig.tight_layout(); fig.savefig(os.path.join(a.figs, "data_analysis_heatmap.png"), dpi=110)

if __name__ == "__main__":
    main()
