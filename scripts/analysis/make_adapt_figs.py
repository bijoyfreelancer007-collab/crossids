"""Figure + tables for the shift-correction baselines (crossids.adapt). Usage: python make_adapt_figs.py <dir with adapt_*> <out root>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); FIG, TAB = OUT / "figures", OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b0b0b0", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6",
                     "axes.axisbelow": True, "xtick.color": "#555", "ytick.color": "#555", "savefig.dpi": 200})
MODELS = [("lightgbm", "LightGBM", "#2780e3"), ("random_forest", "Random Forest", "#f27535"), ("xgboost", "XGBoost", "#00b894")]
DIRS = [("adapt_cic2017_to_cse2018", "CIC-IDS2017 → CSE-CIC-IDS2018"), ("adapt_cse2018_to_cic2017", "CSE-CIC-IDS2018 → CIC-IDS2017")]
C = ["source", "ks_0.2", "ks_0.1", "zscore", "iw", "bbse", "prior_oracle"]
L = ["Source\n(baseline)", "KS select\n0.2", "KS select\n0.1", "Per-dataset\nz-score", "Importance\nweighting", "BBSE prior\ncorrection", "Oracle prior\ncorrection"]
fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), sharey=True)
rows = []
for ax, (d, title) in zip(axes, DIRS):
    s = pd.read_csv(D / d / "summary.csv"); x = np.arange(len(C)); w = 0.26
    for i, (m, mn, col) in enumerate(MODELS):
        r = [s[(s.condition == c) & (s.model == m)].iloc[0] for c in C]
        v = np.array([q.mcc_mean for q in r]); err = np.array([[q.mcc_mean - q.mcc_ci_lo, q.mcc_ci_hi - q.mcc_mean] for q in r]).T
        ax.bar(x + (i - 1) * w, v, w, color=col, label=mn, yerr=err, capsize=2, error_kw={"elinewidth": .8, "ecolor": "#333"})
        ax.plot(x + (i - 1) * w, [q.roc_auc_mean for q in r], "D", color="#222", ms=4, label="ROC-AUC" if i == 0 else None)
        for c, q in zip(C, r):
            rows.append({"direction": title, "method": c, "model": mn, "mcc": q.mcc_mean, "mcc_ci_lo": q.mcc_ci_lo, "mcc_ci_hi": q.mcc_ci_hi,
                         "roc_auc": q.roc_auc_mean, "pr_auc": q.pr_auc_mean, "recall": q.recall_mean, "fpr": q.fpr_mean})
    b = s[(s.condition == "source") & (s.model == "lightgbm")].mcc_mean.iloc[0]
    ax.axhline(b, color="#2780e3", ls="--", lw=.8)
    ax.set_xticks(x); ax.set_xticklabels(L, fontsize=8.5); ax.set_ylim(-0.05, 1.05); ax.set_ylabel("MCC (95% CI, 5 seeds)")
    ax.set_title(title, fontsize=11, loc="left")
axes[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "fig15_shift_corrections.png"); plt.close(fig)
pd.DataFrame(rows).round(4).to_csv(TAB / "table_shift_corrections.csv", index=False)
pt = []
for d, title in DIRS:
    t = pd.read_csv(D / d / "paired_tests.csv"); t.insert(0, "direction", title); pt.append(t)
    for f in ("iw_diagnostics.csv", "bbse_estimates.csv"):
        x = pd.read_csv(D / d / f); x.insert(0, "direction", title)
        x.round(5).to_csv(TAB / f"table_{f.replace('.csv','')}_{d.split('_',1)[1]}.csv", index=False)
pd.concat(pt).round(5).to_csv(TAB / "table_shift_corrections_paired_tests.csv", index=False)
print("ok")
