"""Within-dataset baseline: binary attack detection with tree-based models.

Trains Random Forest, XGBoost and LightGBM to separate benign from attack flows on one
dataset, over several random seeds, and reports overall metrics plus the detection
rate for every original attack class. These numbers are the reference point for the
cross-dataset and signature-engine experiments.

Design choices (see docs/design.md):
  * Identifier columns (IPs, ports, flow id, timestamp) are dropped so that models
    cannot learn the testbed's addressing instead of traffic behaviour.
  * "Attempted" flows are dropped by default (--attempted benign relabels them).
  * Exact duplicate feature rows are removed before splitting, to avoid leakage.
  * Split is stratified by original class label.

Usage:
    python -m crossids.baseline --flows /data/crossids/flows/cic2017_improved \
        --out /data/crossids/results/baseline_cic2017 --name cic2017_improved
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, matthews_corrcoef
from sklearn.model_selection import train_test_split

ID_COLS = ["id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp"]
LABEL_COL = "Label"
ATTEMPT_COL = "Attempted Category"
BENIGN = "BENIGN"


def load_flows(flows_dir: Path, attempted: str, sample: int | None, seed: int) -> pd.DataFrame:
    files = sorted(flows_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(f"No parquet files in {flows_dir}")
    parts = []
    for f in files:
        df = pd.read_parquet(f)
        df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
        num = [c for c in df.columns if c not in (LABEL_COL, ATTEMPT_COL)]
        df[num] = df[num].astype("float32")
        df[LABEL_COL] = df[LABEL_COL].astype(str)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    n_raw = len(df)

    is_attempt = df[LABEL_COL].str.contains("Attempted", case=False)
    n_attempt = int(is_attempt.sum())
    if attempted == "drop":
        df = df[~is_attempt]
    else:  # relabel as benign
        df.loc[is_attempt, LABEL_COL] = BENIGN
    df = df.drop(columns=[ATTEMPT_COL], errors="ignore")

    feats = [c for c in df.columns if c != LABEL_COL]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).fillna(-1.0)
    n_before = len(df)
    df = df.drop_duplicates(subset=feats + [LABEL_COL]).reset_index(drop=True)
    print(f"Loaded {n_raw:,} flows; attempted {n_attempt:,} ({attempted}); "
          f"duplicates removed {n_before - len(df):,}; remaining {len(df):,}; "
          f"features {len(feats)}")
    if sample and sample < len(df):
        rng = np.random.default_rng(seed)
        keep = [rng.choice(idx.to_numpy(), replace=False,
                           size=min(len(idx), max(10, int(sample * len(idx) / len(df)))))
                for idx in df.groupby(LABEL_COL).groups.values()]
        df = df.loc[np.concatenate(keep)].reset_index(drop=True)
        print(f"Sampled down to {len(df):,} flows")
    return df


def make_models(seed: int, n_jobs: int) -> dict:
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=100, n_jobs=n_jobs, random_state=seed),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
            n_jobs=n_jobs, random_state=seed),
        # min_child_weight=1.0 (XGBoost's default) is required here: with LightGBM's
        # default of 1e-3 training diverges on this near-separable data after about 50
        # rounds (see results/tables/baseline_cic2017/diag_lightgbm_seed1.txt).
        "lightgbm": LGBMClassifier(
            n_estimators=300, num_leaves=63, learning_rate=0.1, min_child_weight=1.0,
            n_jobs=n_jobs, random_state=seed, verbose=-1),
    }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> tuple[dict, list]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    overall = {
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    p, r = overall["precision"], overall["recall"]
    overall["f1"] = 2 * p * r / (p + r) if p + r else float("nan")
    per_class = []
    for cls in sorted(set(classes)):
        mask = classes == cls
        flagged = int(y_pred[mask].sum())
        per_class.append({"class": cls, "n_test": int(mask.sum()), "flagged_as_attack": flagged,
                          "rate": flagged / int(mask.sum())})
    return overall, per_class


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--flows", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--attempted", choices=["drop", "benign"], default="drop")
    ap.add_argument("--sample", type=int, default=None, help="use about N flows (quick test)")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_flows(args.flows, args.attempted, args.sample, args.seeds[0])
    feats = [c for c in df.columns if c != LABEL_COL]
    X = df[feats].to_numpy(dtype="float32")
    classes = df[LABEL_COL].to_numpy()
    y = (classes != BENIGN).astype("int8")
    del df
    # classes with fewer than 2 flows cannot be stratified; fold them into one stratum
    counts = pd.Series(classes).value_counts()
    strata = np.where(pd.Series(classes).map(counts).to_numpy() < 2, "_rare_", classes)

    overall_rows, class_rows = [], []
    for seed in args.seeds:
        Xtr, Xte, ytr, yte, _, cte = train_test_split(
            X, y, classes, test_size=args.test_size, random_state=seed, stratify=strata)
        for name, model in make_models(seed, args.jobs).items():
            t0 = time.time()
            model.fit(Xtr, ytr)
            fit_s = time.time() - t0
            pred = np.asarray(model.predict(Xte)).astype("int8")
            overall, per_class = evaluate(yte, pred, cte)
            overall_rows.append({"dataset": args.name, "model": name, "seed": seed,
                                 "n_train": len(ytr), "n_test": len(yte),
                                 "fit_seconds": round(fit_s, 1), **overall})
            for row in per_class:
                class_rows.append({"dataset": args.name, "model": name, "seed": seed, **row})
            print(f"seed {seed} {name:14s} MCC {overall['mcc']:.4f}  recall {overall['recall']:.4f}  "
                  f"FPR {overall['fpr']:.5f}  ({fit_s:.0f}s)", flush=True)

    overall_df = pd.DataFrame(overall_rows)
    class_df = pd.DataFrame(class_rows)
    overall_df.to_csv(args.out / f"{args.name}_overall_by_seed.csv", index=False)
    class_df.to_csv(args.out / f"{args.name}_per_class_by_seed.csv", index=False)

    summary = (overall_df.groupby("model")[["mcc", "recall", "precision", "f1", "fpr"]]
               .agg(["mean", "std"]).round(5))
    summary.to_csv(args.out / f"{args.name}_overall_summary.csv")
    per_class = (class_df.groupby(["class", "model"])
                 .agg(n_test=("n_test", "mean"), flagged=("flagged_as_attack", "mean"),
                      rate_mean=("rate", "mean"), rate_min=("rate", "min"))
                 .round(4).reset_index())
    wide = per_class.pivot(index="class", columns="model", values="rate_mean")
    wide.insert(0, "n_test", per_class.groupby("class")["n_test"].first().round(0).astype(int))
    wide.to_csv(args.out / f"{args.name}_per_class_summary.csv")

    config = {"dataset": args.name, "flows": str(args.flows), "seeds": args.seeds,
              "test_size": args.test_size, "attempted": args.attempted, "sample": args.sample,
              "n_features": len(feats), "features": feats, "dropped_columns": ID_COLS,
              "python": platform.python_version(), "sklearn": sklearn.__version__,
              "pandas": pd.__version__, "numpy": np.__version__}
    (args.out / f"{args.name}_config.json").write_text(json.dumps(config, indent=1))

    print("\n=== Overall (mean and std over seeds) ===")
    print(summary.to_string())
    print("\n=== Share of each class flagged as attack (mean over seeds) ===")
    print("    For BENIGN this is the false-positive rate; for attacks, the detection rate.")
    print(wide.round(4).to_string())
    print("\nDONE")


if __name__ == "__main__":
    main()
