"""Diagnose the LightGBM seed-1 collapse seen in the CIC-IDS2017 baseline.

Uses exactly the same data preparation and split as baseline.py for one seed, then
trains several LightGBM variants while recording the log-loss on the test split at
every boosting round. A training run that diverges shows up as a log-loss that jumps
upwards at some round instead of decreasing.

Usage:
    python -m crossids.diag_lightgbm --flows /data/crossids/flows/cic2017_improved --seed 1
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import train_test_split

from crossids.baseline import BENIGN, LABEL_COL, load_flows

BASE = dict(n_estimators=300, num_leaves=63, learning_rate=0.1, verbose=-1)
VARIANTS = {
    "A baseline settings":           {},
    "B baseline settings, repeated": {},
    "C deterministic":               {"deterministic": True, "force_row_wise": True},
    "D learning_rate 0.05":          {"learning_rate": 0.05},
    "E max_delta_step 1":            {"max_delta_step": 1.0},
    "F min_child_weight 1":          {"min_child_weight": 1.0},
}
ROUNDS = [1, 5, 10, 20, 50, 100, 150, 200, 250, 300]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--flows", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()

    df = load_flows(args.flows, "drop", args.sample, args.seed)
    feats = [c for c in df.columns if c != LABEL_COL]
    X = df[feats].to_numpy(dtype="float32")
    classes = df[LABEL_COL].to_numpy()
    y = (classes != BENIGN).astype("int8")
    del df
    counts = pd.Series(classes).value_counts()
    strata = np.where(pd.Series(classes).map(counts).to_numpy() < 2, "_rare_", classes)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=args.seed, stratify=strata)

    big = np.abs(Xtr).max(axis=0)
    order = np.argsort(big)[::-1][:5]
    print("Largest absolute feature values in the training split:")
    for i in order:
        print(f"  {feats[i]:32s} {big[i]:.3e}")
    print(f"LightGBM {lgb.__version__}; train {len(ytr):,}, test {len(yte):,}, seed {args.seed}\n")

    header = f"{'variant':32s} {'MCC':>7s} {'worst-round':>11s} " + " ".join(f"r{r:<6d}" for r in ROUNDS)
    print("Test log-loss by boosting round (should fall steadily):")
    print(header)
    for name, extra in VARIANTS.items():
        params = {**BASE, **extra, "n_jobs": args.jobs, "random_state": args.seed}
        model = lgb.LGBMClassifier(**params)
        t0 = time.time()
        model.fit(Xtr, ytr, eval_set=[(Xte, yte)], eval_metric="binary_logloss")
        curve = np.asarray(model.evals_result_["valid_0"]["binary_logloss"])
        mcc = matthews_corrcoef(yte, np.asarray(model.predict(Xte)).astype("int8"))
        jumps = np.diff(curve)
        worst = int(np.argmax(jumps)) + 2 if len(jumps) and jumps.max() > 0 else 0
        cells = " ".join(f"{curve[min(r, len(curve)) - 1]:<7.4f}" for r in ROUNDS)
        print(f"{name:32s} {mcc:7.4f} {worst:11d} {cells}  ({time.time() - t0:.0f}s)", flush=True)
    print("\nworst-round = boosting round with the largest increase in log-loss (0 = never increased)")
    print("DONE")


if __name__ == "__main__":
    main()
