"""Figures + tables for the robustness run (crossids.robust): thresholds/AUC, label budgets, time split, CIs.
Usage: python make_robust_figs.py <dir with robust_* folders> <output root>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1]); OUT = Path(sys.argv[2])
FIG, TAB = OUT / "figures", OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#b0b0b0", "axes.grid": True,
                     "axes.grid.axis": "y", "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "xtick.color": "#555", "ytick.color": "#555", "savefig.dpi": 200})
MODELS = [("lightgbm", "LightGBM", "#2780e3"), ("random_forest", "Random Forest", "#f27535"),
          ("xgboost", "XGBoost", "#00b894")]
DIRS = [("robust_cic2017_to_cse2018", "CIC-IDS2017 → CSE-CIC-IDS2018"),
        ("robust_cse2018_to_cic2017", "CSE-CIC-IDS2018 → CIC-IDS2017")]
S = {d: pd.read_csv(D / d / "summary.csv") for d, _ in DIRS}
T = {d: pd.read_csv(D / d / "paired_tests.csv") for d, _ in DIRS}


def row(d, cond, days, model):
    s = S[d]; return s[(s.condition == cond) & (s.eval_days == days) & (s.model == model)].iloc[0]


def bars(ax, d, conds, days, metric, labels, ylim):
    x = np.arange(len(conds)); w = 0.26
    for i, (m, mn, c) in enumerate(MODELS):
        r = [row(d, k, days, m) for k in conds]
        v = np.array([q[f"{metric}_mean"] for q in r])
        if metric == "mcc":
            err = np.array([[q["mcc_mean"] - q["mcc_ci_lo"], q["mcc_ci_hi"] - q["mcc_mean"]] for q in r]).T
        else:
            err = np.array([[q["roc_auc_mean"] - q["roc_auc_ci_lo"], q["roc_auc_ci_hi"] - q["roc_auc_mean"]] for q in r]).T
        ax.bar(x + (i - 1) * w, v, w, color=c, label=mn, yerr=np.nan_to_num(err), capsize=2,
               error_kw={"elinewidth": 0.8, "ecolor": "#333"})
        if m == "lightgbm":
            for xi, vi in zip(x, v):
                ax.text(xi + (i - 1) * w, vi + 0.02, f"{vi:.2f}", ha="center", va="bottom", fontsize=7, color="#1a4f8a")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5); ax.set_ylim(*ylim)


# ---------- Fig 12: threshold vs representation (MCC and ROC-AUC) ----------
C12 = ["source", "source_thr_1000", "fewshot_1000", "target_1000"]
L12 = ["Source only\n(threshold 0.5)", "Source only,\nthreshold re-tuned\non 1k labels",
       "Source + 1k\ntarget labels", "1k target labels\nonly (no source)"]
fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
for j, (d, title) in enumerate(DIRS):
    bars(axes[0, j], d, C12, "all", "mcc", L12, (0, 1.12)); axes[0, j].set_title(title, fontsize=11, loc="left")
    bars(axes[1, j], d, C12, "all", "roc_auc", L12, (0.4, 1.06))
    axes[1, j].axhline(0.5, color="#999", lw=0.8, ls=":")
axes[0, 0].set_ylabel("MCC (95% CI over 10 seeds)"); axes[1, 0].set_ylabel("ROC-AUC")
axes[0, 0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "fig12_threshold_vs_auc.png"); plt.close(fig)

# ---------- Fig 13: learning curve ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
B = [100, 250, 500, 1000]
KIND = [("fewshot", "Source + target labels", "#2780e3", "-o"), ("target", "Target labels only", "#c0392b", "-s"),
        ("source_thr", "Source model, re-tuned threshold", "#7f8c8d", "--^")]
for ax, (d, title) in zip(axes, DIRS):
    for k, lab, c, st in KIND:
        r = [row(d, f"{k}_{b}", "all", "lightgbm") for b in B]
        v = np.array([q["mcc_mean"] for q in r]); lo = np.array([q["mcc_ci_lo"] for q in r]); hi = np.array([q["mcc_ci_hi"] for q in r])
        ax.plot(B, v, st, color=c, label=lab, ms=5); ax.fill_between(B, lo, hi, color=c, alpha=0.15, lw=0)
    s0 = row(d, "source", "all", "lightgbm")["mcc_mean"]
    ax.axhline(s0, color="#555", lw=0.8, ls=":"); ax.text(105, s0 - 0.045, f"source only, threshold 0.5 ({s0:.2f})", fontsize=7.5, color="#555")
    ax.set_xscale("log"); ax.set_xticks(B); ax.set_xticklabels([str(b) for b in B]); ax.minorticks_off()
    ax.set_xlabel("Labelled target flows"); ax.set_title(title, fontsize=11, loc="left"); ax.set_ylim(0, 1.03)
axes[0].set_ylabel("MCC, LightGBM (95% CI)"); axes[1].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig13_learning_curve.png"); plt.close(fig)

# ---------- Fig 14: random vs early-day labels (scored on the later days) ----------
C14 = ["source", "source_thr_t1000", "fewshot_1000", "fewshot_t1000", "target_1000", "target_t1000"]
L14 = ["Source only\n(0.5)", "Source,\nthreshold from\nearly days", "Source + 1k\nrandom labels",
       "Source + 1k\nearly-day labels", "1k random\nlabels only", "1k early-day\nlabels only"]
fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), sharey=True)
for ax, (d, title) in zip(axes, DIRS):
    bars(ax, d, C14, "late", "mcc", L14, (-0.05, 1.12)); ax.set_title(title + "  (scored on the later half of the target days)", fontsize=10.5, loc="left")
    ax.set_ylabel("MCC (95% CI)")
    for xs in (1.5, 3.5):
        ax.axvline(xs, color="#ddd", lw=0.8)
axes[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "fig14_temporal_labels.png"); plt.close(fig)

# ---------- tables ----------
allsum = []
for d, title in DIRS:
    s = S[d].copy(); s.insert(0, "direction", title); allsum.append(s)
pd.concat(allsum).round(4).to_csv(TAB / "table_robust_summary.csv", index=False)
pt = []
for d, title in DIRS:
    t = T[d].copy(); t.insert(0, "direction", title); pt.append(t)
pt = pd.concat(pt); pt.round(5).to_csv(TAB / "table_robust_paired_tests.csv", index=False)

# per-class: source+labels vs labels only (LightGBM, 10 seeds)
pc = []
for d, title in DIRS:
    p = pd.read_csv(D / d / "per_label_by_seed.csv"); p = p[p.model == "lightgbm"]
    g = p.groupby(["Label", "condition"])["rate"].mean().unstack()
    n = p.groupby("Label")["flows"].first()
    g = g[["source", "source_thr_1000", "fewshot_1000", "target_1000", "no_cwr_ece"]].assign(flows=n)
    g.insert(0, "direction", title); pc.append(g.reset_index())
pc = pd.concat(pc); pc.round(4).to_csv(TAB / "table_robust_per_class_lgbm.csv", index=False)
print(pc[pc.Label.str.contains("Web|Infil|Heart|Slowloris|XSS|SQL|Bot")].round(3).to_string(index=False))
print("figures + tables written to", OUT)
