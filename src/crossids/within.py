"""Within-dataset scores on the same footing as the cross-dataset ones (reviewer control).

The original within-dataset baseline (baseline.py) used a random flow-level 70/30 split of the
de-duplicated data and trained on all of the 70%. The cross-dataset runs instead train on a capped
sample (1M benign, 100k per attack class) and are scored on the target at its natural class mix.
This module removes both differences and the possible connection leakage:

  split "conn"   test = a hash of the connection key (both directions of a connection land on
                 the same side), so no connection is shared between training and test flows.
  split "flow"   test = a random draw of flows (the usual protocol), for comparison.

For each split the training flows (everything outside the test share) are sampled with the same
caps as the cross-dataset runs; the test flows are NOT de-duplicated and keep the natural class
mix. With --cross, a model trained on another dataset (all of it, same caps) is scored on exactly
the same test flows, so within- and cross-dataset MCC are measured on identical flows.

Every run stores score histograms (as robust.py: 2,000 logit bins per model, day and label), so
MCC, ROC-AUC, PR-AUC and TPR at a fixed FPR can be computed afterwards.

Resumable: cache/ holds the test splits, runs/ one file per (condition, seed).

Usage:
    python -m crossids.within --data cic2017=/data/crossids/flows/cic2017_improved \
        --cross cse2018=/data/crossids/flows/cse2018_improved \
        --out /data/crossids/results/within_cic2017
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import wilcoxon

from crossids.baseline import BENIGN, LABEL_COL
from crossids.crossds import BATCH, common_features, feature_names, parquet_files, parse, sample_train, to_matrix
from crossids.mitigate import KEY_COLS, atomic_csv, atomic_parquet, hash_unit, log, sync_config
from crossids.robust import B05, boot_ci, fit_models, hists, metrics, score_test

SPLITS = ("conn", "flow")


def tpr_at_fpr(hb: np.ndarray, ha: np.ndarray, target: float) -> float:
    """Largest TPR whose FPR does not exceed target (thresholds at bin edges)."""
    nb, na = hb.sum(), ha.sum()
    if not nb or not na:
        return float("nan")
    fpr = np.cumsum(hb[::-1]) / nb
    tpr = np.cumsum(ha[::-1]) / na
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def unit(tbl: pa.Table, split: str, rng) -> np.ndarray:
    return hash_unit(tbl) if split == "conn" else rng.random(tbl.num_rows)


def prepare_test(d: Path, feats: list[str], cache: Path, split: str, test_frac: float, score_frac: float) -> None:
    """Write the test flows of one split (u >= 1 - test_frac), thinned to score_frac for scoring."""
    out = cache / split
    out.mkdir(parents=True, exist_ok=True)
    cols = KEY_COLS + [c for c in feats if c not in KEY_COLS] + [LABEL_COL]
    for k, f in enumerate(parquet_files(d)):
        rng = np.random.default_rng([777, k])  # flow split and thinning: fixed per file, independent of model seed
        path = out / f"test_{f.stem}.parquet"
        if path.exists():
            log(f"{split} test {f.stem}: cached"); continue
        t0, tmp, writer, n = time.time(), path.with_suffix(".tmp"), None, 0
        for batch in pq.ParquetFile(f).iter_batches(batch_size=BATCH, columns=cols):
            tbl = pa.Table.from_batches([batch])
            u = unit(tbl, split, rng)
            keep = (u >= 1.0 - test_frac) & (rng.random(len(u)) < score_frac)
            sub = tbl.filter(pa.array(keep)).select(feats + [LABEL_COL])
            if writer is None:
                writer = pq.ParquetWriter(tmp, sub.schema)
            writer.write_table(sub); n += sub.num_rows
        writer.close(); tmp.replace(path)
        log(f"{split} test {f.stem}: {n:,} flows ({time.time() - t0:.0f}s)")


def sample_train_split(d: Path, feats: list[str], split: str, test_frac: float, benign_cap: int, attack_cap: int,
                       seed: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """As crossds.sample_train, but only from flows outside the test share of the given split."""
    counts = pd.read_csv(d / "label_counts.csv").groupby("Label")["flows"].sum()
    avail = counts * (1.0 - test_frac)
    frac = {lab: 0.0 if "attempted" in str(lab).lower()
            else min(1.0, (benign_cap if lab == BENIGN else attack_cap) / max(float(n), 1.0))
            for lab, n in avail.items()}
    rng = np.random.default_rng(seed)
    cols = KEY_COLS + [c for c in feats if c not in KEY_COLS] + [LABEL_COL]
    xs, labs = [], []
    for k, f in enumerate(parquet_files(d)):
        urng = np.random.default_rng([777, k])  # must reproduce prepare_test's flow split exactly
        for batch in pq.ParquetFile(f).iter_batches(batch_size=BATCH, columns=cols):
            tbl = pa.Table.from_batches([batch])
            u = unit(tbl, split, urng)
            if split == "flow":
                urng.random(len(u))           # the thinning draw of prepare_test, kept in step
            lab = pd.Series(tbl.column(LABEL_COL).to_numpy(zero_copy_only=False)).astype(str)
            keep = (u < 1.0 - test_frac) & (rng.random(len(lab)) < lab.map(frac).fillna(0.0).to_numpy())
            if keep.any():
                xs.append(to_matrix(tbl.filter(pa.array(keep)), feats))
                labs.append(lab[keep].to_numpy())
    X, lab = np.vstack(xs), np.concatenate(labs)
    dup = pd.DataFrame(X).assign(_l=lab).duplicated().to_numpy()
    X, lab = X[~dup], lab[~dup]
    info = (pd.DataFrame({"available": counts})
            .join(pd.Series(lab).value_counts().rename("sampled"), how="left").fillna(0).astype("int64"))
    return X, lab, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="name=dir of the dataset split into train and test")
    ap.add_argument("--cross", default=None, help="name=dir of another dataset whose model is scored on the same test flows")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", nargs="+", default=["random_forest", "xgboost", "lightgbm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--score-frac", type=float, default=1.0, help="share of the test flows actually scored")
    ap.add_argument("--benign-cap", type=int, default=1_000_000)
    ap.add_argument("--attack-cap", type=int, default=100_000)
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    if args.fresh and args.out.exists():
        log(f"--fresh: deleting {args.out}"); shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    cache, runs = args.out / "cache", args.out / "runs"
    runs.mkdir(exist_ok=True)
    dn, ddir = parse(args.data)
    cn, cdir = parse(args.cross) if args.cross else (None, None)
    feats = feature_names(ddir)
    if cdir:
        feats = common_features(feats, [cdir])
    cache_cfg = {"data": args.data, "test_frac": args.test_frac, "score_frac": args.score_frac, "features": feats}
    run_cfg = {**cache_cfg, "cross": args.cross, "models": args.models,
               "benign_cap": args.benign_cap, "attack_cap": args.attack_cap}
    sync_config(args.out / "cache_config.json", cache_cfg, cache)
    sync_config(args.out / "run_config.json", run_cfg, runs)
    log(f"Within {dn} ({len(feats)} features), splits {args.splits}, cross model: {cn}; seeds {args.seeds}")
    for sp in args.splits:
        prepare_test(ddir, feats, cache, sp, args.test_frac, args.score_frac)

    conds = [f"within_{sp}" for sp in args.splits] + ([f"cross_{cn}"] if cn else [])
    todo = [(s, c) for s in args.seeds for c in conds if not (runs / f"{c}_seed{s}.parquet").exists()]
    log(f"{len(args.seeds) * len(conds) - len(todo)} runs already done, {len(todo)} to do")
    if args.summary_only:
        todo = []
    done, total = len(args.seeds) * len(conds) - len(todo), len(args.seeds) * len(conds)
    idx = list(range(len(feats)))
    for seed, c in todo:
        t0 = time.time()
        if c.startswith("within_"):
            sp = c.removeprefix("within_")
            X, lab, info = sample_train_split(ddir, feats, sp, args.test_frac, args.benign_cap, args.attack_cap, seed)
            test_files = sorted((cache / sp).glob("test_*.parquet"))
        else:
            X, lab, info = sample_train(cdir, feats, args.benign_cap, args.attack_cap, seed)
            test_files = sorted((cache / "conn").glob("test_*.parquet")) or \
                sorted((cache / args.splits[0]).glob("test_*.parquet"))
        atomic_csv(info, runs / f"train_sample_{c}_seed{seed}.csv")
        y = (lab != BENIGN).astype("int8")
        models = fit_models(X, y, seed, args.jobs, args.models)
        del X
        hist = score_test(models, test_files, feats, idx)
        hist["test_split"] = test_files[0].parent.name
        atomic_parquet(pa.Table.from_pandas(hist, preserve_index=False), runs / f"{c}_seed{seed}.parquet")
        done += 1
        days = sorted(hist["day"].unique())
        quick = {m: round(metrics(*hists(hist[hist.model == m], days))["mcc"], 4) for m in args.models}
        log(f"[{done}/{total}] seed {seed} {c}: {len(y):,} training flows, MCC@0.5 {quick} ({time.time() - t0:.0f}s)")
        del models
    summarise(args, runs, dn)


def summarise(args, runs: Path, dn: str) -> None:
    rng = np.random.default_rng(0)
    rows, pl_rows = [], []
    for f in sorted(runs.glob("*_seed*.parquet")):
        cond, seed = f.stem.rsplit("_seed", 1)
        if int(seed) not in args.seeds:
            continue
        h = pd.read_parquet(f); h["Label"] = h["Label"].astype(str)
        days = sorted(h["day"].unique())
        for m, hm in h.groupby("model"):
            hb, ha = hists(hm, days)
            r = metrics(hb, ha, B05)
            lo, hi = boot_ci(hb, ha, B05, args.boot, rng)
            rows.append({"data": dn, "condition": cond, "test_split": hm["test_split"].iloc[0], "model": m,
                         "seed": int(seed), **r, "mcc_boot_lo": lo, "mcc_boot_hi": hi,
                         "attack_share": ha.sum() / max(1, ha.sum() + hb.sum()),
                         "tpr_at_fpr_0.001": tpr_at_fpr(hb, ha, 1e-3), "tpr_at_fpr_0.01": tpr_at_fpr(hb, ha, 1e-2)})
            g = hm.assign(flag=hm["bin"] >= B05).groupby("Label")
            pl = pd.DataFrame({"flows": g["n"].sum(),
                               "flagged": g.apply(lambda d: d.loc[d.flag, "n"].sum(), include_groups=False)})
            pl_rows.append(pl.reset_index().assign(condition=cond, model=m, seed=int(seed)))
    if not rows:
        log("no finished runs yet"); return
    ov = pd.DataFrame(rows)
    atomic_csv(ov, args.out / "overall_by_seed.csv", index=False)
    pl = pd.concat(pl_rows); pl["rate"] = (pl["flagged"] / pl["flows"]).round(6)
    atomic_csv(pl, args.out / "per_label_by_seed.csv", index=False)
    keys = ["mcc", "roc_auc", "pr_auc", "recall", "precision", "fpr", "tpr_at_fpr_0.001", "tpr_at_fpr_0.01"]
    summ = ov.groupby(["condition", "test_split", "model"])[keys].agg(["mean", "std"]).round(5)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index().assign(seeds=ov.groupby(["condition", "test_split", "model"]).size().to_numpy())
    atomic_csv(summ, args.out / "summary.csv", index=False)

    pairs = [("within_flow", "within_conn", "flow-level split vs connection-disjoint split")]
    pairs += [("within_conn", c, "within vs cross on identical test flows")
              for c in ov.condition.unique() if c.startswith("cross_")]
    trows = []
    for a, b, what in pairs:
        for metric in ("mcc", "roc_auc"):
            A = ov[ov.condition == a].set_index(["model", "seed"])[metric]
            B = ov[ov.condition == b].set_index(["model", "seed"])[metric]
            d = (A - B).dropna()
            for m, dm in list(d.groupby(level=0)) + ([("pooled", d)] if len(d) else []):
                v = dm.to_numpy()
                p = float(wilcoxon(v).pvalue) if len(v) >= 5 and np.any(v != 0) else float("nan")
                trows.append({"comparison": f"{a} - {b}", "meaning": what, "metric": metric, "model": m,
                              "n_pairs": len(v), "mean_diff": v.mean(), "wilcoxon_p": p, "a_better_in": int((v > 0).sum())})
    tests = pd.DataFrame(trows).round(5)
    atomic_csv(tests, args.out / "paired_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n=== within {dn}: mean over seeds ===")
    print(summ[["condition", "test_split", "model", "seeds", "mcc_mean", "mcc_std", "roc_auc_mean", "pr_auc_mean",
                "fpr_mean", "tpr_at_fpr_0.001_mean"]].to_string(index=False))
    if not tests.empty:
        print("\n=== Paired comparisons (pooled) ===")
        print(tests[tests.model == "pooled"].to_string(index=False))
    print("\nWITHIN_DONE")


if __name__ == "__main__":
    main()
