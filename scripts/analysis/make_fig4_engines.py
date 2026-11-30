"""Update engine detections (final reviewed signature map) in report_data.json and redraw fig4.
Usage: python make_fig4_engines.py <sigmap_review dir> <report_data.json in> <json out> <fig out>"""
import json, sys, math
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
S, J, JO, FO = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
d = json.load(open(J))
ENG = ["Suricata T1on", "Suricata T1", "Suricata T2", "Snort T1on", "Snort T1", "Snort T2"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
cd = {day.title(): pd.read_csv(S / f"engines_{day}" / "connections_detected.csv").set_index("Label") for day in DAYS}
changed = 0
for r in d["engines"]:
    c = cd[r["day"]].loc[r["label"]]
    assert int(c.connections) == r["connections"], r
    for k in ENG:
        if r[k] != int(c[k]): changed += 1
        r[k] = int(c[k])
dl = {day.title(): pd.read_csv(S / f"engines_{day}" / "first_alert_delay.csv").set_index("Label") for day in DAYS
      if (S / f"engines_{day}" / "first_alert_delay.csv").exists()}
for r in d["delay"]:
    if r["day"] in dl and r["label"] in dl[r["day"]].index:
        for k, v in dl[r["day"]].loc[r["label"]].items():
            r[k] = None if pd.isna(v) else float(v)
json.dump(d, open(JO, "w"))
print("engine cells changed:", changed)
# ---- figure (same layout as the original fig4)
COLS = ENG + ["ML LightGBM", "ML Random Forest", "ML XGBoost"]
rows = d["engines"]
M = np.array([[100 * r[k] / r["connections"] for k in COLS] for r in rows])
lab = [f'{r["day"][:3]} · {r["label"]} (n={r["connections"]:,})' for r in rows]
cmap = LinearSegmentedColormap.from_list("b", ["#f2f6fc", "#8fbcf2", "#2780e3", "#0b3a7a"])
fig, ax = plt.subplots(figsize=(13, 0.37 * len(rows) + 1.6))
ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=100)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]; ax.text(j, i, "100" if v >= 99.95 else f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                             color="white" if v > 60 else "#222")
for x in (2.5, 5.5): ax.axvline(x, color="white", lw=4)
ax.set_xticks(range(len(COLS))); ax.set_xticklabels([c.replace(" ", "\n", 1) for c in COLS], fontsize=10, color="#555")
ax.xaxis.tick_top(); ax.set_yticks(range(len(rows))); ax.set_yticklabels(lab, fontsize=10, color="#555")
ax.tick_params(length=0); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("Share of connections detected (%), CIC-IDS2017 PCAPs. ML = trained on CSE-CIC-IDS2018 (mean of 3 seeds)", fontsize=11, loc="right")
fig.tight_layout(); fig.savefig(FO, dpi=200); plt.close(fig)
