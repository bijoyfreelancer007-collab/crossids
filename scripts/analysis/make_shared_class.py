"""Weakness 8: MCC restricted to attack classes that exist in both datasets (novel classes removed).
Recomputed exactly from per-label flagged counts of the robustness run (10 seeds).
Usage: python make_shared_class.py <dir with robust_* folders> <output root>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

D = Path(sys.argv[1]); OUT = Path(sys.argv[2]) / "tables"; OUT.mkdir(parents=True, exist_ok=True)
# Attack classes of the TARGET set that have no counterpart among the SOURCE training labels
# (Attempted flows are excluded from training and scoring throughout).
NOVEL = {"robust_cic2017_to_cse2018": ("CIC-IDS2017 → CSE-CIC-IDS2018", ["DDoS-HOIC", "DDoS-LOIC-UDP"]),
         # 2018 has no non-Attempted FTP brute force or SlowHTTPTest flows, and no Heartbleed
         "robust_cse2018_to_cic2017": ("CSE-CIC-IDS2018 → CIC-IDS2017", ["Heartbleed", "DoS Slowhttptest", "FTP-Patator"])}
CONDS = ["source", "no_cwr_ece", "source_thr_1000", "fewshot_1000", "target_1000"]
MODELS = {"lightgbm": "LightGBM", "random_forest": "Random Forest", "xgboost": "XGBoost"}
rng = np.random.default_rng(0)


def mcc(tp, fp, fn, tn):
    tp, fp, fn, tn = map(float, (tp, fp, fn, tn)); d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d else 0.0


def ci(x):
    b = rng.choice(x, (5000, len(x))).mean(1); return np.percentile(b, [2.5, 97.5])


rows, seeds = [], []
for d, (title, novel) in NOVEL.items():
    p = pd.read_csv(D / d / "per_label_by_seed.csv"); p = p[~p.Label.str.contains("Attempted")]
    for cond in CONDS:
        for m, mn in MODELS.items():
            for s, g in p[(p.condition == cond) & (p.model == m)].groupby("seed"):
                b = g[g.Label == "BENIGN"].iloc[0]; fp, tn = b.flagged, b.flows - b.flagged
                a = g[g.Label != "BENIGN"]; sh = a[~a.Label.isin(novel)]
                seeds.append(dict(direction=title, condition=cond, model=mn, seed=s,
                                  mcc_all=mcc(a.flagged.sum(), fp, (a.flows - a.flagged).sum(), tn),
                                  mcc_shared=mcc(sh.flagged.sum(), fp, (sh.flows - sh.flagged).sum(), tn),
                                  recall_all=a.flagged.sum() / a.flows.sum(), recall_shared=sh.flagged.sum() / sh.flows.sum(),
                                  attack_flows=int(a.flows.sum()), shared_flows=int(sh.flows.sum()),
                                  novel_classes="; ".join(novel)))
S = pd.DataFrame(seeds)
for (d, c, m), g in S.groupby(["direction", "condition", "model"], sort=False):
    lo, hi = ci(g.mcc_shared.values); dl, dh = ci((g.mcc_shared - g.mcc_all).values)
    rows.append(dict(direction=d, condition=c, model=m, seeds=len(g), mcc_all=g.mcc_all.mean(), mcc_shared=g.mcc_shared.mean(),
                     mcc_shared_ci_lo=lo, mcc_shared_ci_hi=hi, delta=(g.mcc_shared - g.mcc_all).mean(), delta_ci_lo=dl, delta_ci_hi=dh,
                     recall_all=g.recall_all.mean(), recall_shared=g.recall_shared.mean(),
                     share_of_attacks_shared=g.shared_flows.iloc[0] / g.attack_flows.iloc[0]))
R = pd.DataFrame(rows)
S.round(5).to_csv(OUT / "table_shared_class_by_seed.csv", index=False)
R.round(4).to_csv(OUT / "table_shared_class_mcc.csv", index=False)
print(R[R.condition.isin(["source", "source_thr_1000", "fewshot_1000"])].round(3).to_string(index=False))
