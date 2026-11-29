"""Figures + tables for the mitigation and CIC-UNSW-NB15 experiments (CrossIDS, Nov 28 2026)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

D = Path(sys.argv[1])        # extracted data root (m/, u/)
OUT = Path(sys.argv[2])      # output root
FIG, TAB = OUT / "figures", OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#b0b0b0", "axes.grid": True,
                     "axes.grid.axis": "y", "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "xtick.color": "#555", "ytick.color": "#555", "savefig.dpi": 200})
MODELS = [("lightgbm", "LightGBM", "#2780e3"), ("random_forest", "Random Forest", "#f27535"),
          ("xgboost", "XGBoost", "#00b894")]
VARIANTS = ["all", "no_cwr_ece", "no_stack", "no_timing", "ks_select", "quantile", "combined",
            "fewshot_1000", "fewshot_10000"]
VNAME = {"all": "All features\n(baseline)", "no_cwr_ece": "Drop\nCWR/ECE", "no_stack": "Drop CWR/ECE\n+ stack feats",
         "no_timing": "Drop\ntiming", "ks_select": "KS feature\nselection*", "quantile": "Quantile\nnorm.*",
         "combined": "Combined*", "fewshot_1000": "+1,000 target\nlabels†", "fewshot_10000": "+10,000 target\nlabels†"}
VSHORT = {"all": "Baseline", "no_cwr_ece": "−CWR/ECE", "no_stack": "−Stack", "no_timing": "−Timing",
          "ks_select": "KS select*", "quantile": "Quantile*", "combined": "Combined*",
          "fewshot_1000": "+1k labels†", "fewshot_10000": "+10k labels†"}
DIRS = [("mitigate_cic2017_to_cse2018", "Train CIC-IDS2017 → test CSE-CIC-IDS2018"),
        ("mitigate_cse2018_to_cic2017", "Train CSE-CIC-IDS2018 → test CIC-IDS2017")]


def summary(path):
    df = pd.read_csv(path, header=[0, 1], index_col=[0, 1])
    df.columns = [f"{a}_{b}" for a, b in df.columns]
    return df


# ---------------- mitigation: overall table + figure ----------------
rows = []
for d, title in DIRS:
    s = summary(D / "m" / d / "overall_summary.csv")
    g = pd.read_csv(D / "m" / d / "gain_vs_all.csv").set_index(["variant", "model"])
    for v in VARIANTS:
        for m, mn, _ in MODELS:
            r = s.loc[(v, m)]
            rows.append({"direction": title.replace("Train ", "").replace(" → test ", " → "), "variant": v,
                         "uses_target": "labels" if v.startswith("fewshot") else
                         ("unlabelled flows" if v in ("ks_select", "quantile", "combined") else "no"),
                         "model": mn, "mcc_mean": r["mcc_mean"], "mcc_std": r["mcc_std"],
                         "delta_mcc_vs_baseline": g.loc[(v, m), "mean"],
                         "delta_min": g.loc[(v, m), "min"], "delta_max": g.loc[(v, m), "max"],
                         "recall": r["recall_mean"], "precision": r["precision_mean"], "fpr": r["fpr_mean"]})
mit = pd.DataFrame(rows)
mit.round(4).to_csv(TAB / "table_mitigation_overall.csv", index=False)

fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), sharey=True)
x = np.arange(len(VARIANTS)); w = 0.26
for ax, (d, title) in zip(axes, DIRS):
    s = summary(D / "m" / d / "overall_summary.csv")
    ax.axvspan(6.5, 8.5, color="#f4f4f4", zorder=0)
    for i, (m, mn, c) in enumerate(MODELS):
        mu = [s.loc[(v, m), "mcc_mean"] for v in VARIANTS]
        sd = [s.loc[(v, m), "mcc_std"] for v in VARIANTS]
        ax.bar(x + (i - 1) * w, mu, w * 0.92, yerr=sd, color=c, label=mn, capsize=2,
               error_kw={"elinewidth": 0.8, "ecolor": "#222"})
    base = s.loc[("all", "lightgbm"), "mcc_mean"]
    ax.axhline(base, color="#2780e3", ls="--", lw=0.8)
    ax.axhline(0, color="#999", lw=0.6)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("MCC (mean ± s.d., 3 seeds)")
    ax.set_xticks(x); ax.set_xticklabels([VNAME[v] for v in VARIANTS], fontsize=8.3)
    ax.set_ylim(-0.12, 1.05)
axes[0].legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.22))
fig.text(0.01, 0.005, "* uses unlabelled target flows from a disjoint adaptation pool (transductive).  "
         "† adds labelled target flows (supervised reference, shaded).  Dashed line: LightGBM baseline.",
         fontsize=8, color="#555")
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(FIG / "fig8_mitigation_mcc.png"); plt.close(fig)

# ---------------- mitigation: per-label heat map (LightGBM) ----------------
cmap = LinearSegmentedColormap.from_list("det", ["#fbfbfb", "#9ecae1", "#2780e3", "#08306b"])
fig, axes = plt.subplots(1, 2, figsize=(13, 7.4), gridspec_kw={"wspace": 0.75})
for ax, (d, title) in zip(axes, DIRS):
    p = pd.read_csv(D / "m" / d / "per_label_by_seed.csv")
    p = p[p.model == "lightgbm"]
    t = p.groupby(["Label", "variant"]).rate.mean().unstack()[VARIANTS]
    n = p.groupby("Label").flows.first()
    keep = n[(n >= 100) & (~n.index.str.contains("Attempted"))].sort_values(ascending=False).index
    t = t.loc[keep]
    t.round(4).assign(flows=n.loc[keep]).to_csv(TAB / f"table_{d}_per_label_lgbm.csv")
    im = ax.imshow(t.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(VARIANTS))); ax.set_xticklabels([VSHORT[v] for v in VARIANTS], rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(t))); ax.set_yticklabels([f"{l} ({n[l]:,})" for l in t.index], fontsize=8.5)
    ax.grid(False)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.55 else "#222")
    ax.set_title(title.replace("Train ", "").replace(" → test ", " → "), fontsize=10, fontweight="bold")
    note = "BENIGN row = false-positive rate" if "BENIGN" in t.index else ""
    ax.set_xlabel(note, fontsize=8, color="#555")
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02); cb.set_label("Share of flows flagged as attack (LightGBM, mean of 3 seeds)")
fig.savefig(FIG / "fig9_mitigation_per_label.png", bbox_inches="tight"); plt.close(fig)

# ---------------- three-dataset matrix ----------------
t1 = pd.read_csv(sys.argv[3])  # existing table1
def t1get(setting, m):
    r = t1[(t1.setting == setting) & (t1.key == m)].iloc[0]; return r.mcc_mean, r.mcc_std
u = {k: summary(D / "u" / k / "overall_summary.csv") for k in ["cross_cic2017_to_unsw", "cross_cse2018_to_unsw", "cross_unsw_to_cic"]}
DS = ["CIC-IDS2017", "CSE-CIC-IDS2018", "CIC-UNSW-NB15"]
mat = {}
for m, mn, _ in MODELS:
    M = np.full((3, 3, 2), np.nan)
    M[0, 0] = t1get("Within CIC-IDS2017 (capped sample)", m)
    M[1, 1] = t1get("Within CSE-CIC-IDS2018 (capped sample)", m)
    M[0, 1] = t1get("CIC-IDS2017 → CSE-CIC-IDS2018", m)
    M[1, 0] = t1get("CSE-CIC-IDS2018 → CIC-IDS2017", m)
    for (i, j, k, idx) in [(0, 2, "cross_cic2017_to_unsw", "unsw"), (1, 2, "cross_cse2018_to_unsw", "unsw"),
                           (2, 0, "cross_unsw_to_cic", "cic2017"), (2, 1, "cross_unsw_to_cic", "cse2018"),
                           (2, 2, "cross_unsw_to_cic", "unsw (within)")]:
        r = u[k].loc[(idx, m)]; M[i, j] = (r["mcc_mean"], r["mcc_std"])
    mat[m] = M
rows = []
for m, mn, _ in MODELS:
    for i in range(3):
        for j in range(3):
            rows.append({"train": DS[i], "test": DS[j], "model": mn, "mcc_mean": mat[m][i, j, 0], "mcc_std": mat[m][i, j, 1]})
pd.DataFrame(rows).round(4).to_csv(TAB / "table_three_dataset_mcc.csv", index=False)
# detailed UNSW overall table
urows = []
for k, lab in [("cross_cic2017_to_unsw", "CIC-IDS2017 → CIC-UNSW-NB15"), ("cross_cse2018_to_unsw", "CSE-CIC-IDS2018 → CIC-UNSW-NB15")]:
    for m, mn, _ in MODELS:
        r = u[k].loc[("unsw", m)]
        urows.append({"setting": lab, "model": mn, **{c: r[c] for c in r.index}})
for idx, lab in [("unsw (within)", "Within CIC-UNSW-NB15 (70/30)"), ("cic2017", "CIC-UNSW-NB15 → CIC-IDS2017"), ("cse2018", "CIC-UNSW-NB15 → CSE-CIC-IDS2018")]:
    for m, mn, _ in MODELS:
        r = u["cross_unsw_to_cic"].loc[(idx, m)]
        urows.append({"setting": lab, "model": mn, **{c: r[c] for c in r.index}})
pd.DataFrame(urows).round(4).to_csv(TAB / "table_unsw_overall.csv", index=False)

div = LinearSegmentedColormap.from_list("mcc", ["#c0392b", "#f7f7f7", "#2780e3", "#08306b"])
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
for ax, (m, mn, _) in zip(axes, MODELS):
    M = mat[m]
    im = ax.imshow(M[:, :, 0], cmap=div, vmin=-0.4, vmax=1.0)
    ax.grid(False)
    for i in range(3):
        for j in range(3):
            v, s = M[i, j]
            ax.text(j, i, f"{v:.2f}\n±{s:.2f}", ha="center", va="center", fontsize=9.5,
                    color="white" if v > 0.6 else "#222", fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(3)); ax.set_xticklabels([s.replace("-", "-\n", 1) if s.startswith("CSE") else s for s in DS], fontsize=8.3)
    ax.set_yticks(range(3)); ax.set_yticklabels(DS if ax is axes[0] else [], fontsize=8.3)
    ax.set_xlabel("Test dataset"); ax.set_title(mn, fontweight="bold")
axes[0].set_ylabel("Training dataset")
cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02); cb.set_label("MCC (mean ± s.d., 3 seeds)")
fig.savefig(FIG / "fig10_three_dataset_mcc.png", bbox_inches="tight"); plt.close(fig)

# ---------------- UNSW per-class recall ----------------
pw = pd.read_csv(D / "u" / "cross_unsw_to_cic" / "per_label_unsw_within.csv").set_index("Label")
p17 = pd.read_csv(D / "u" / "cross_cic2017_to_unsw" / "per_label_unsw.csv").set_index("Label")
p18 = pd.read_csv(D / "u" / "cross_cse2018_to_unsw" / "per_label_unsw.csv").set_index("Label")
order = p17.sort_values("flows", ascending=False).index.tolist()
tb = pd.DataFrame({"flows": p17.flows, "within_unsw_lgbm": pw.lightgbm,
                   "from_cic2017_lgbm": p17.lightgbm, "from_cic2017_rf": p17.random_forest,
                   "from_cse2018_lgbm": p18.lightgbm, "from_cse2018_rf": p18.random_forest}).loc[order]
tb.round(4).to_csv(TAB / "table_unsw_per_class.csv")
fig, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(len(order)); w = 0.27
series = [("within_unsw_lgbm", "Within CIC-UNSW-NB15", "#6c757d"), ("from_cic2017_lgbm", "Trained on CIC-IDS2017", "#2780e3"),
          ("from_cse2018_lgbm", "Trained on CSE-CIC-IDS2018", "#f27535")]
for i, (c, lab, col) in enumerate(series):
    ax.bar(x + (i - 1) * w, tb[c], w * 0.92, color=col, label=lab)
ax.set_xticks(x); ax.set_xticklabels([f"{l}\n({tb.flows[l]:,})" for l in order], fontsize=8.3)
ax.set_ylabel("Share flagged as attack (LightGBM)\nBENIGN = false-positive rate")
ax.set_ylim(0, 1.05); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.tight_layout(); fig.savefig(FIG / "fig11_unsw_per_class.png"); plt.close(fig)
print("done")
