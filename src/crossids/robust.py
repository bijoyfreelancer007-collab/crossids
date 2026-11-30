"""Reviewer controls for the cross-dataset results: scores, thresholds, label budgets, time, seeds.

Train on S, test on T (same target split as mitigate.py: a 5% "adaptation pool" of target
connections, chosen by hash, and a disjoint test set). Every run keeps the full score
distribution of every test flow as a histogram (2,000 bins on the logit scale, per test day and
label), so that any metric at any threshold, ROC-AUC, PR-AUC and bootstrap confidence intervals
can be computed afterwards without storing per-flow scores.

Training conditions (one model fit each, per seed):
  source            source training sample only (as crossds.py / mitigate.py "all").
  no_cwr_ece        source without the CWR and ECE flag counts (10-seed check of that result).
  fewshot_N         source + N labelled target flows drawn at random from the pool.
  target_N          ONLY those same N labelled target flows (does the source help at all?).
  fewshot_t1000     source + 1,000 labelled flows drawn only from the EARLIER target days.
  target_t1000      only those 1,000 earlier-day flows.
Derived in the summary, no extra fit:
  source_thr_N      the source model, with its decision threshold re-tuned (max MCC) on the same
                    N labelled target flows that fewshot_N gets. Separates "labels re-calibrate the
                    threshold" from "labels teach the model something new".
  source_thr_t1000  the same with the earlier-day labels.

Time-based split: target days are ordered by their first timestamp; the first half of the days
("early") may supply labels, the rest ("late") are scored. The *_t1000 conditions are evaluated
on late days only; every other condition is reported on all test days and on late days only,
so that random-draw and time-ordered labels can be compared on the same flows.

Statistics: per run, a flow-level bootstrap CI (multinomial resampling of the score
histograms); across seeds, a bootstrap CI of the mean; paired comparisons with the Wilcoxon
signed-rank test (per model over seeds, and pooled over models and seeds).

Resumable as mitigate.py: cache/ holds the target split, runs/ one file per (condition, seed).

Usage:
    python -m crossids.robust --train cse2018=/data/crossids/flows/cse2018_improved \
        --test cic2017=/data/crossids/flows/cic2017_improved \
        --out /data/crossids/results/robust_cse2018_to_cic2017
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import wilcoxon

from crossids.baseline import BENIGN, LABEL_COL, make_models
from crossids.crossds import BATCH, common_features, feature_names, parquet_files, parse, sample_train, to_matrix
from crossids.mitigate import CWR_ECE, atomic_csv, atomic_parquet, log, prepare_target, read_cached, sync_config

TIME_COL = "Timestamp"
ZMAX, NBINS = 15.0, 2000                       # logit range and bins; edge 0 (= score 0.5) is a bin edge
EDGES = np.linspace(-ZMAX, ZMAX, NBINS + 1)    # bin b holds EDGES[b-1] < z <= EDGES[b]; 0 = below, NBINS+1 = above
NB = NBINS + 2
B05 = int(np.searchsorted(EDGES, 0.0)) + 1     # first bin whose scores are > 0.5 (predict() == 1)


# ----------------------------------------------------------------------------- scores and bins
def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return np.log(p) - np.log1p(-p)


def to_bins(scores: np.ndarray) -> np.ndarray:
    return np.searchsorted(EDGES, logit(scores), side="left").astype(np.int32)


class Constant:
    """Stand-in when a target-only training set has a single class."""

    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def fit_models(X: np.ndarray, y: np.ndarray, seed: int, jobs: int, names: list[str]) -> dict:
    if y.min() == y.max():
        return {m: Constant(float(y[0])) for m in names}
    models = {m: mdl for m, mdl in make_models(seed, jobs).items() if m in names}
    for mdl in models.values():
        mdl.fit(X, y)
    return models


def score(mdl, X: np.ndarray) -> np.ndarray:
    return np.asarray(mdl.predict_proba(X))[:, 1]


# ----------------------------------------------------------------------------- metrics from histograms
def counts_at(hb: np.ndarray, ha: np.ndarray, b: int) -> tuple[int, int, int, int]:
    """Confusion counts when every bin >= b is called attack. hb/ha: benign/attack histograms."""
    fp = int(hb[b:].sum()); tn = int(hb.sum()) - fp
    tp = int(ha[b:].sum()); fn = int(ha.sum()) - tp
    return tp, fp, fn, tn


def mcc_of(tp, fp, fn, tn) -> float:
    den = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den else 0.0


def metrics(hb: np.ndarray, ha: np.ndarray, b: int = B05) -> dict:
    tp, fp, fn, tn = counts_at(hb, ha, b)
    nb, na = hb.sum(), ha.sum()
    # ROC / PR with all bins as thresholds, highest scores first; ties inside a bin get half credit
    cb, ca = np.cumsum(hb[::-1]), np.cumsum(ha[::-1])
    fpr = np.r_[0, cb] / max(nb, 1); tpr = np.r_[0, ca] / max(na, 1)
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2)) if nb and na else float("nan")
    prec = ca / np.maximum(ca + cb, 1)
    ap = float(np.sum(np.diff(np.r_[0, ca]) / max(na, 1) * prec)) if na else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "mcc": mcc_of(tp, fp, fn, tn), "roc_auc": auc, "pr_auc": ap}


def thr_score(b: int) -> float:
    """Score above which a flow is called attack when bins >= b are flagged."""
    if b <= 0:
        return 0.0
    if b > NBINS:
        return 1.0
    return float(1 / (1 + np.exp(-EDGES[b - 1])))


def best_bin(lb: np.ndarray, y: np.ndarray) -> int:
    """Threshold bin that maximises MCC on labelled flows (bins lb, labels y); 0.5 if undecidable."""
    if y.min() == y.max():
        return B05
    hb = np.bincount(lb[y == 0], minlength=NB); ha = np.bincount(lb[y == 1], minlength=NB)
    cands = np.unique(np.r_[lb, lb + 1, B05])
    cands = cands[(cands >= 0) & (cands <= NB)]
    scores = [mcc_of(*counts_at(hb, ha, int(b))) for b in cands]
    best = max(scores)
    tied = cands[np.isclose(scores, best)]
    return int(tied[np.argmin(np.abs(tied - B05))])      # among ties, the one closest to 0.5


def boot_ci(hb: np.ndarray, ha: np.ndarray, b: int, reps: int, rng) -> tuple[float, float]:
    nb, na = int(hb.sum()), int(ha.sum())
    if not nb or not na:
        return float("nan"), float("nan")
    xb = rng.multinomial(nb, hb / nb, size=reps); xa = rng.multinomial(na, ha / na, size=reps)
    v = [mcc_of(*counts_at(xb[i], xa[i], b)) for i in range(reps)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ----------------------------------------------------------------------------- target days
def day_order(tdir: Path) -> list[str]:
    """Day files ordered by their first timestamp (file name as tie-break / fallback)."""
    keyed = []
    for f in parquet_files(tdir):
        t = None
        if TIME_COL in pq.ParquetFile(f).schema_arrow.names:
            t = pc.min(pq.read_table(f, columns=[TIME_COL]).column(TIME_COL)).as_py()
        keyed.append((t is None, t if t is not None else 0, f.stem))
    return [s for *_, s in sorted(keyed, key=lambda k: (k[0], str(k[1]), k[2]))]


# ----------------------------------------------------------------------------- one run
def score_test(models: dict, test_files: list[Path], feats: list[str], idx: list[int]) -> pd.DataFrame:
    """Histogram of score bins per model, day and label (only non-zero cells)."""
    parts = []
    for p in test_files:
        day = p.stem.removeprefix("test_")
        for batch in pq.ParquetFile(p).iter_batches(batch_size=BATCH, columns=feats + [LABEL_COL]):
            lab = pd.Series(batch.column(LABEL_COL).to_numpy(zero_copy_only=False)).astype(str).to_numpy()
            Xt = to_matrix(pa.Table.from_batches([batch]), feats)[:, idx]
            for m, mdl in models.items():
                parts.append(pd.DataFrame({"model": m, "day": day, "Label": lab, "bin": to_bins(score(mdl, Xt))})
                             .value_counts().rename("n").reset_index())
    return (pd.concat(parts).groupby(["model", "day", "Label", "bin"], as_index=False)["n"].sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", nargs="+", default=["random_forest", "xgboost", "lightgbm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--curve", type=int, nargs="+", default=[100, 250, 500, 1000],
                    help="label budgets for fewshot_N / target_N / source_thr_N")
    ap.add_argument("--curve-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                    help="seeds for the budgets other than the largest one (which uses all seeds)")
    ap.add_argument("--temporal-n", type=int, default=1000)
    ap.add_argument("--benign-cap", type=int, default=1_000_000)
    ap.add_argument("--attack-cap", type=int, default=100_000)
    ap.add_argument("--pool-frac", type=float, default=0.05)
    ap.add_argument("--pool-cap", type=int, default=300_000)
    ap.add_argument("--test-frac", type=float, default=1.0)
    ap.add_argument("--boot", type=int, default=200, help="flow-level bootstrap replicates per run")
    ap.add_argument("--common-features", action="store_true")
    ap.add_argument("--features-like", type=Path, nargs="+", default=[],
                    help="also keep only features that these dataset folders have (e.g. the 77 shared with CIC-UNSW-NB15)")
    ap.add_argument("--conditions", nargs="+", default=None,
                    help="run only these trained conditions (e.g. source fewshot_1000); default: all")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    nmax, tn_ = max(args.curve), args.temporal_n

    if args.fresh and args.out.exists():
        log(f"--fresh: deleting {args.out}")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    cache, runs = args.out / "cache", args.out / "runs"
    (sn, sdir), (tname, tdir) = parse(args.train), parse(args.test)
    feats = feature_names(sdir)
    if args.common_features:
        feats = common_features(feats, [tdir])
    if args.features_like:
        feats = common_features(feats, list(args.features_like))
    cache_cfg = {"train": args.train, "test": args.test, "pool_frac": args.pool_frac, "pool_cap": args.pool_cap,
                 "test_frac": args.test_frac, "features": feats}
    run_cfg = {**cache_cfg, "models": args.models, "benign_cap": args.benign_cap, "attack_cap": args.attack_cap,
               "curve": args.curve, "temporal_n": tn_, "bins": [ZMAX, NBINS]}
    sync_config(args.out / "cache_config.json", cache_cfg, cache)
    sync_config(args.out / "run_config.json", run_cfg, runs)

    days = day_order(tdir)
    early = days[: math.ceil(len(days) / 2)]
    late = [d for d in days if d not in early]
    (args.out / "days.json").write_text(json.dumps({"order": days, "early_label_days": early, "late_test_days": late}, indent=1))
    log(f"Train {sn} -> test {tname}; {len(feats)} features; seeds {args.seeds}; curve {args.curve} "
        f"(seeds {args.curve_seeds}); early days {early}; late days {late}")

    prepare_target(tdir, feats, cache, args.pool_frac, args.test_frac, args.pool_cap, seed=12345)
    test_files = sorted(cache.glob("test_*.parquet"))
    pool_parts = [(p.stem.removeprefix("pool_"), pq.read_table(p)) for p in sorted(cache.glob("pool_*.parquet"))]
    pool_day = np.concatenate([np.full(t.num_rows, d, dtype=object) for d, t in pool_parts])
    pool = pa.concat_tables([t for _, t in pool_parts])
    pool_X = to_matrix(pool, feats)
    pool_lab = pd.Series(pool.column(LABEL_COL).to_numpy(zero_copy_only=False)).astype(str).to_numpy()
    ok = ~pd.Series(pool_lab).str.contains("Attempted", case=False).to_numpy()
    labelled = np.flatnonzero(ok)
    labelled_early = np.flatnonzero(ok & np.isin(pool_day, early))
    log(f"pool: {len(pool_lab):,} flows, {len(labelled):,} usable labels, {len(labelled_early):,} on early days")
    all_idx = list(range(len(feats)))
    no_cwr = [i for i, f in enumerate(feats) if f not in CWR_ECE]

    def plan(seed: int) -> list[str]:
        out = ["source", "no_cwr_ece", f"fewshot_{nmax}", f"target_{nmax}", f"fewshot_t{tn_}", f"target_t{tn_}"]
        if seed in args.curve_seeds:
            out += [f"{k}_{n}" for n in sorted(args.curve) if n != nmax for k in ("fewshot", "target")]
        if args.conditions:
            out = [c for c in out if c in args.conditions]
        return out

    todo = [(s, c) for s in args.seeds for c in plan(s) if not (runs / f"{c}_seed{s}.parquet").exists()]
    total = sum(len(plan(s)) for s in args.seeds)
    done = total - len(todo)
    log(f"{done} runs already done, {len(todo)} to do")
    if args.summary_only:
        todo = []
    for seed in args.seeds:
        mine = [c for s, c in todo if s == seed]
        if not mine:
            continue
        rng = np.random.default_rng(seed)
        perm = rng.permutation(labelled)                    # fewshot_N / target_N use perm[:N] (nested)
        perm_t = rng.permutation(labelled_early)[:tn_]
        t0 = time.time()
        X, lab, info = sample_train(sdir, feats, args.benign_cap, args.attack_cap, seed)
        atomic_csv(info, runs / f"train_sample_seed{seed}.csv")
        y = (lab != BENIGN).astype("int8")
        log(f"seed {seed}: training sample {len(y):,} flows drawn in {time.time() - t0:.0f}s")
        for c in mine:
            t1 = time.time()
            kind, n = (c, "") if c in ("source", "no_cwr_ece") else c.split("_", 1)
            idx = no_cwr if c == "no_cwr_ece" else all_idx
            pick = perm_t if n.startswith("t") else (perm[: int(n)] if n else None)
            if not n:
                Xtr, ytr = X[:, idx], y
            else:
                Xp, yp = pool_X[pick][:, idx], (pool_lab[pick] != BENIGN).astype("int8")
                Xtr, ytr = (np.vstack([X[:, idx], Xp]), np.r_[y, yp]) if kind == "fewshot" else (Xp, yp)
            models = fit_models(Xtr, ytr, seed, args.jobs, args.models)
            del Xtr
            hist = score_test(models, test_files, feats, idx)
            atomic_parquet(pa.Table.from_pandas(hist, preserve_index=False), runs / f"{c}_seed{seed}.parquet")
            if c == "source":       # source scores of the labelled draws, for threshold re-tuning
                rows = []
                for which, ix in (("random", perm[:nmax]), ("early", perm_t)):
                    yy = (pool_lab[ix] != BENIGN).astype("int8")
                    for m, mdl in models.items():
                        rows.append(pd.DataFrame({"draw": which, "rank": np.arange(len(ix)), "model": m,
                                                  "y": yy, "bin": to_bins(score(mdl, pool_X[ix]))}))
                atomic_csv(pd.concat(rows), runs / f"labelscores_seed{seed}.csv", index=False)
            done += 1
            quick = {m: round(metrics(*hists(hist[hist.model == m], days))["mcc"], 3) for m in args.models}
            log(f"[{done}/{total}] seed {seed} {c}: MCC@0.5 {quick} ({time.time() - t1:.0f}s)")
            del models
        del X, lab, y
    summarise(args, runs, days, late, sn, tname)


def hists(h: pd.DataFrame, days: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Benign and (non-attempted) attack histograms over the given days."""
    h = h[h["day"].isin(days) & ~h["Label"].str.contains("Attempted", case=False)]
    hb = np.bincount(h.loc[h.Label == BENIGN, "bin"], weights=h.loc[h.Label == BENIGN, "n"], minlength=NB)
    ha = np.bincount(h.loc[h.Label != BENIGN, "bin"], weights=h.loc[h.Label != BENIGN, "n"], minlength=NB)
    return hb.astype(np.int64), ha.astype(np.int64)


def summarise(args, runs: Path, days: list[str], late: list[str], sn: str, tname: str) -> None:
    rng = np.random.default_rng(0)
    nmax, tn_ = max(args.curve), args.temporal_n
    rows, pl_rows = [], []
    files = sorted(p for p in runs.glob("*_seed*.parquet"))
    for f in files:
        cond, seed = f.stem.rsplit("_seed", 1)
        seed = int(seed)
        if seed not in args.seeds:
            continue
        h = pd.read_parquet(f)
        h["Label"] = h["Label"].astype(str)
        derived = [(cond, None)]
        if cond == "source":
            ls = runs / f"labelscores_seed{seed}.csv"
            if ls.exists():
                lsd = pd.read_csv(ls)
                derived += [(f"source_thr_{n}", ("random", n)) for n in args.curve]
                derived += [(f"source_thr_t{tn_}", ("early", tn_))]
        for name, thr in derived:
            temporal = name.endswith(f"_t{tn_}")
            for m, hm in h.groupby("model"):
                b = B05
                if thr:
                    s = lsd[(lsd.draw == thr[0]) & (lsd.model == m) & (lsd["rank"] < thr[1])]
                    b = best_bin(s["bin"].to_numpy(), s["y"].to_numpy())
                for ev, dset in ([("late", late)] if temporal else [("all", days), ("late", late)]):
                    hb, ha = hists(hm, dset)
                    r = metrics(hb, ha, b)
                    lo, hi = boot_ci(hb, ha, b, args.boot, rng)
                    rows.append({"train": sn, "test": tname, "condition": name, "eval_days": ev, "model": m,
                                 "seed": seed, "threshold_score": thr_score(b),
                                 **r, "mcc_boot_lo": lo, "mcc_boot_hi": hi})
                if name in ("source", "no_cwr_ece", f"fewshot_{nmax}", f"target_{nmax}", f"source_thr_{nmax}"):
                    hh = hm[hm["day"].isin(days)]
                    g = hh.assign(flag=hh["bin"] >= b).groupby("Label")
                    pl = pd.DataFrame({"flows": g["n"].sum(), "flagged": g.apply(lambda d: d.loc[d.flag, "n"].sum(), include_groups=False)})
                    pl_rows.append(pl.reset_index().assign(condition=name, model=m, seed=seed))
    if not rows:
        log("no finished runs yet"); return
    ov = pd.DataFrame(rows)
    atomic_csv(ov, args.out / "overall_by_seed.csv", index=False)
    if pl_rows:
        pl = pd.concat(pl_rows); pl["rate"] = (pl["flagged"] / pl["flows"]).round(6)
        atomic_csv(pl, args.out / "per_label_by_seed.csv", index=False)

    def seed_ci(v: np.ndarray) -> tuple[float, float]:
        if len(v) < 2:
            return float("nan"), float("nan")
        bs = rng.choice(v, size=(2000, len(v)), replace=True).mean(axis=1)
        return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    srows = []
    for (c, ev, m), g in ov.groupby(["condition", "eval_days", "model"]):
        r = {"condition": c, "eval_days": ev, "model": m, "seeds": len(g)}
        for k in ("mcc", "roc_auc", "pr_auc", "recall", "precision", "fpr"):
            r[f"{k}_mean"], r[f"{k}_std"] = g[k].mean(), g[k].std()
        r["mcc_ci_lo"], r["mcc_ci_hi"] = seed_ci(g["mcc"].to_numpy())
        r["roc_auc_ci_lo"], r["roc_auc_ci_hi"] = seed_ci(g["roc_auc"].to_numpy())
        srows.append(r)
    summ = pd.DataFrame(srows).round(4)
    atomic_csv(summ, args.out / "summary.csv", index=False)

    pairs = [("source_thr_%d" % nmax, "source", "re-tuning the threshold on target labels"),
             ("fewshot_%d" % nmax, "source_thr_%d" % nmax, "retraining with labels vs threshold only"),
             ("fewshot_%d" % nmax, "target_%d" % nmax, "source data on top of target labels"),
             ("fewshot_%d" % nmax, "source", "few-shot gain"),
             ("no_cwr_ece", "source", "dropping CWR/ECE"),
             ("fewshot_t%d" % tn_, "fewshot_%d" % nmax, "early-day labels vs random labels (late days)"),
             ("target_t%d" % tn_, "target_%d" % nmax, "early-day vs random labels, target only (late days)"),
             ("fewshot_t%d" % tn_, "source", "early-day labels vs none (late days)")]
    trows = []
    for a, b, what in pairs:
        ev = "late" if ("_t%d" % tn_) in a + b else "all"
        for metric in ("mcc", "roc_auc"):
            A = ov[(ov.condition == a) & (ov.eval_days == ev)].set_index(["model", "seed"])[metric]
            B = ov[(ov.condition == b) & (ov.eval_days == ev)].set_index(["model", "seed"])[metric]
            d = (A - B).dropna()
            if d.empty:
                continue
            for m, dm in list(d.groupby(level=0)) + [("pooled", d)]:
                v = dm.to_numpy()
                p = float(wilcoxon(v).pvalue) if len(v) >= 5 and np.any(v != 0) else float("nan")
                lo, hi = seed_ci(v)
                trows.append({"comparison": f"{a} - {b}", "meaning": what, "eval_days": ev, "metric": metric,
                              "model": m, "n_pairs": len(v), "mean_diff": v.mean(), "ci_lo": lo, "ci_hi": hi,
                              "wilcoxon_p": p, "a_better_in": int((v > 0).sum())})
    tests = pd.DataFrame(trows).round(5)
    atomic_csv(tests, args.out / "paired_tests.csv", index=False)

    curve = summ[summ.condition.str.match(r"^(fewshot|target|source_thr)_\d+$") & (summ.eval_days == "all")].copy()
    curve["budget"] = curve.condition.str.rsplit("_", n=1).str[-1].astype(int)
    curve["kind"] = curve.condition.str.rsplit("_", n=1).str[0]
    atomic_csv(curve.sort_values(["kind", "model", "budget"]), args.out / "learning_curve.csv", index=False)

    pd.set_option("display.width", 250)
    show = summ[["condition", "eval_days", "model", "seeds", "mcc_mean", "mcc_ci_lo", "mcc_ci_hi", "roc_auc_mean", "pr_auc_mean", "fpr_mean"]]
    print(f"\n=== {sn} -> {tname}: per condition (mean over seeds, 95% bootstrap CI of the mean) ===")
    print(show.to_string(index=False))
    print("\n=== Paired comparisons (pooled over models and seeds) ===")
    if not tests.empty:
        print(tests[tests.model == "pooled"].to_string(index=False))
    print("\nROBUST_DONE")


if __name__ == "__main__":
    main()
