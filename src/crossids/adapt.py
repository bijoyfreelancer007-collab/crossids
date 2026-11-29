"""Stronger label-free domain-adaptation baselines for the cross-dataset runs.

Same target split as robust.py (5% adaptation pool of target connections, chosen by hash, and a
disjoint test set). Only UNLABELLED pool flows are used by every method below; pool labels are
read only to report the true target attack share next to the BBSE estimate.

Conditions (one model fit each, per seed):
  source       the source training sample, as in robust.py (reference).
  ks_0.1/0.2   drop every feature whose KS statistic between a natural source sample and the
               unlabelled pool exceeds 0.1 / 0.2 (the mitigation study used 0.3); at least
               --ks-min-keep least-shifted features are kept.
  zscore       per-dataset standardisation: sign(x) log1p|x|, then each dataset's own mean and
               s.d. (source: natural sample; target: unlabelled pool). A milder alignment than
               the quantile normalisation of mitigate.py.
  iw           importance weighting for covariate shift: a LightGBM domain classifier (source
               training rows vs unlabelled pool, 2-fold cross-fitted) gives w = p/(1-p); weights
               are clipped at their 1st/99th percentile and rescaled to mean 1 within each class,
               so that only the covariate weighting, not the class balance, changes.
  src80        the source model fitted on 80% of the training sample (the other 20% is held out).
Derived without another fit:
  bbse         Black-Box Shift Estimation (Lipton et al. 2018) on src80: the confusion matrix on
               the held-out 20% and the predicted-class rates on the unlabelled pool give the
               target attack share; posteriors are corrected by the prior ratio, i.e. the logit
               threshold moves by -log(w1/w0).
  prior_oracle the same correction with the TRUE pool attack share (upper bound for any
               label-shift method).

Every run stores score histograms (robust.py format), so MCC, ROC-AUC and PR-AUC are available.
Statistics as in robust.py: seed-level bootstrap CIs and paired Wilcoxon tests against the source.

Usage:
    python -m crossids.adapt --train cse2018=/data/crossids/flows/cse2018_improved \
        --test cic2017=/data/crossids/flows/cic2017_improved \
        --out /data/crossids/results/adapt_cse2018_to_cic2017 \
        --cache /data/crossids/results/robust_cse2018_to_cic2017/cache
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import wilcoxon

from crossids.baseline import BENIGN, LABEL_COL, make_models
from crossids.crossds import common_features, feature_names, parse, sample_train, to_matrix
from crossids.mitigate import atomic_csv, atomic_parquet, ks_table, log, prepare_target, sample_natural, sync_config
from crossids.robust import B05, EDGES, NB, Constant, boot_ci, hists, metrics, score, score_test, to_bins

FITTED = ["source", "ks_0.1", "ks_0.2", "zscore", "iw", "src80"]
DERIVED = {"bbse": "src80", "prior_oracle": "src80"}


def slog(X: np.ndarray) -> np.ndarray:
    return (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)


class ZScore:
    def __init__(self, X: np.ndarray):
        Z = slog(X); self.mu = Z.mean(axis=0); self.sd = Z.std(axis=0); self.sd[self.sd == 0] = 1.0

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return ((slog(X) - self.mu) / self.sd).astype(np.float32)


class Wrapped:
    """A fitted model plus the input transform for test flows."""

    def __init__(self, mdl, tf):
        self.mdl, self.tf = mdl, tf

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.mdl.predict_proba(self.tf(X))


def fit(X: np.ndarray, y: np.ndarray, seed: int, jobs: int, names: list[str], w: np.ndarray | None = None) -> dict:
    if y.min() == y.max():
        return {m: Constant(float(y[0])) for m in names}
    models = {m: mdl for m, mdl in make_models(seed, jobs).items() if m in names}
    for mdl in models.values():
        mdl.fit(X, y, sample_weight=w)
    return models


def domain_weights(Xs: np.ndarray, Xt: np.ndarray, ys: np.ndarray, seed: int, jobs: int,
                   cap: int = 400_000) -> tuple[np.ndarray, dict]:
    """Importance weights p_t(x)/p_s(x) for source rows from a cross-fitted domain classifier."""
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    ts = Xt if len(Xt) <= cap else Xt[rng.choice(len(Xt), cap, replace=False)]
    fold = rng.integers(0, 2, len(Xs)); tfold = rng.integers(0, 2, len(ts))
    ps = np.empty(len(Xs)); pt = np.empty(len(ts))
    for k in (0, 1):
        sub_s = np.flatnonzero(fold != k); sub_s = sub_s if len(sub_s) <= cap else rng.choice(sub_s, cap, replace=False)
        Xd = np.vstack([Xs[sub_s], ts[tfold != k]]); yd = np.r_[np.zeros(len(sub_s)), np.ones(int((tfold != k).sum()))]
        wd = np.where(yd == 1, len(sub_s) / max(1, (tfold != k).sum()), 1.0)    # balance the two domains
        clf = LGBMClassifier(n_estimators=200, num_leaves=63, learning_rate=0.1, min_child_weight=1.0,
                             n_jobs=jobs, random_state=seed, verbose=-1).fit(Xd, yd, sample_weight=wd)
        ps[fold == k] = clf.predict_proba(Xs[fold == k])[:, 1]
        pt[tfold == k] = clf.predict_proba(ts[tfold == k])[:, 1]
    auc = float(roc_auc_score(np.r_[np.zeros(len(ps)), np.ones(len(pt))], np.r_[ps, pt]))
    p = np.clip(ps, 1e-6, 1 - 1e-6); w = p / (1 - p)
    lo, hi = np.percentile(w, [1, 99]); w = np.clip(w, lo, hi)
    for c in np.unique(ys):                      # mean 1 within each class: covariate weighting only
        w[ys == c] /= w[ys == c].mean()
    ess = float(w.sum() ** 2 / (w ** 2).sum() / len(w))
    return w, {"domain_auc": auc, "ess_frac": ess, "w_p1": float(lo), "w_p99": float(hi)}


def bbse_shift(val_bins: np.ndarray, val_y: np.ndarray, pool_bins: np.ndarray, q_true: float) -> dict:
    """Binary BBSE: target attack share from C w = mu, and the logit shift log(w1/w0)."""
    yh = (val_bins >= B05).astype(int)
    C = np.array([[np.mean((yh == i) & (val_y == j)) for j in (0, 1)] for i in (0, 1)])
    mu = np.array([np.mean(pool_bins < B05), np.mean(pool_bins >= B05)])
    qs = np.array([np.mean(val_y == 0), np.mean(val_y == 1)])
    try:
        w = np.linalg.solve(C, mu)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(C, mu, rcond=None)[0]
    w = np.clip(w, 1e-4, None)
    q_hat = float(np.clip(w[1] * qs[1], 1e-4, 1 - 1e-4))
    w_hat = np.array([(1 - q_hat) / qs[0], q_hat / qs[1]])
    w_or = np.array([(1 - q_true) / qs[0], q_true / qs[1]])
    return {"q_source": float(qs[1]), "q_hat": q_hat, "q_true": q_true,
            "shift_bbse": float(np.log(w_hat[1] / w_hat[0])), "shift_oracle": float(np.log(w_or[1] / w_or[0]))}


def bin_for_shift(shift: float) -> int:
    """Threshold bin for: attack if logit(p) + shift > 0, i.e. logit(p) > -shift."""
    return int(np.searchsorted(EDGES, -shift)) + 1 if np.isfinite(shift) else B05


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cache", type=Path, default=None, help="reuse a target split (e.g. robust_*/cache)")
    ap.add_argument("--models", nargs="+", default=["random_forest", "xgboost", "lightgbm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--benign-cap", type=int, default=1_000_000)
    ap.add_argument("--attack-cap", type=int, default=100_000)
    ap.add_argument("--pool-frac", type=float, default=0.05)
    ap.add_argument("--pool-cap", type=int, default=300_000)
    ap.add_argument("--test-frac", type=float, default=1.0)
    ap.add_argument("--natural-cap", type=int, default=300_000)
    ap.add_argument("--ks-min-keep", type=int, default=10)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--common-features", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    if args.fresh and args.out.exists():
        log(f"--fresh: deleting {args.out}"); shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    runs = args.out / "runs"
    (sn, sdir), (tname, tdir) = parse(args.train), parse(args.test)
    feats = feature_names(sdir)
    if args.common_features:
        feats = common_features(feats, [tdir])
    cache_cfg = {"train": args.train, "test": args.test, "pool_frac": args.pool_frac, "pool_cap": args.pool_cap,
                 "test_frac": args.test_frac, "features": feats}
    cache = args.cache or args.out / "cache"
    if args.cache:       # a shared cache must have been made with the same split settings
        cc = args.cache.parent / "cache_config.json"
        if cc.exists() and json.loads(cc.read_text()) != cache_cfg:
            raise SystemExit(f"{args.cache} was made with other split settings ({cc}); drop --cache or match them")
        cache.mkdir(parents=True, exist_ok=True)
    else:
        sync_config(args.out / "cache_config.json", cache_cfg, cache)
    run_cfg = {**cache_cfg, "models": args.models, "benign_cap": args.benign_cap, "attack_cap": args.attack_cap,
               "natural_cap": args.natural_cap, "ks_min_keep": args.ks_min_keep}
    sync_config(args.out / "run_config.json", run_cfg, runs)
    log(f"Train {sn} -> test {tname}; {len(feats)} features; seeds {args.seeds}; cache {cache}")

    prepare_target(tdir, feats, cache, args.pool_frac, args.test_frac, args.pool_cap, seed=12345)
    nat_path = cache / "source_natural.parquet"
    if not nat_path.exists():
        t0 = time.time()
        atomic_parquet(sample_natural(sdir, feats, args.natural_cap, seed=12345), nat_path)
        log(f"source natural sample drawn ({time.time() - t0:.0f}s)")
    test_files = sorted(cache.glob("test_*.parquet"))
    days = [p.stem.removeprefix("test_") for p in test_files]
    pool = pa.concat_tables([pq.read_table(p) for p in sorted(cache.glob("pool_*.parquet"))])
    pool_X = to_matrix(pool, feats)
    pool_lab = pd.Series(pool.column(LABEL_COL).to_numpy(zero_copy_only=False)).astype(str).to_numpy()
    ok = ~pd.Series(pool_lab).str.contains("Attempted", case=False).to_numpy()
    q_true = float(np.mean(pool_lab[ok] != BENIGN))     # reported / oracle only; no method sees it
    src_nat = to_matrix(pq.read_table(nat_path), feats)
    ks = ks_table(src_nat, pool_X, feats)               # unlabelled
    atomic_csv(ks, args.out / "ks_unlabelled.csv", index=False)
    ks_sorted = ks.sort_values("ks")
    keep = {}
    for t in (0.1, 0.2):
        k = set(ks_sorted["feature"].head(args.ks_min_keep)) | set(ks_sorted.loc[ks_sorted["ks"] <= t, "feature"])
        keep[f"ks_{t}"] = [i for i, f in enumerate(feats) if f in k]
    zs_src, zs_tgt = ZScore(src_nat), ZScore(pool_X)
    meta = {"q_true_pool": q_true, "pool_flows": int(len(pool_lab)),
            **{c: {"n_features": len(ix), "dropped": [f for i, f in enumerate(feats) if i not in ix]} for c, ix in keep.items()}}
    (args.out / "conditions.json").write_text(json.dumps(meta, indent=1))
    for c, ix in keep.items():
        log(f"{c}: keeps {len(ix)} of {len(feats)} features")
    all_idx = list(range(len(feats)))

    todo = [(s, c) for s in args.seeds for c in FITTED if not (runs / f"{c}_seed{s}.parquet").exists()]
    total = len(args.seeds) * len(FITTED); done = total - len(todo)
    log(f"{done} runs already done, {len(todo)} to do")
    if args.summary_only:
        todo = []
    for seed in args.seeds:
        mine = [c for s, c in todo if s == seed]
        if not mine:
            continue
        t0 = time.time()
        X, lab, info = sample_train(sdir, feats, args.benign_cap, args.attack_cap, seed)
        y = (lab != BENIGN).astype("int8")
        log(f"seed {seed}: training sample {len(y):,} flows drawn in {time.time() - t0:.0f}s")
        for c in mine:
            t1 = time.time(); extra = {}
            if c == "source":
                models = fit(X, y, seed, args.jobs, args.models)
            elif c.startswith("ks_"):
                ix = keep[c]
                models = {m: Wrapped(mdl, lambda Z, ix=ix: Z[:, ix])
                          for m, mdl in fit(X[:, ix], y, seed, args.jobs, args.models).items()}
            elif c == "zscore":
                models = {m: Wrapped(mdl, zs_tgt) for m, mdl in fit(zs_src(X), y, seed, args.jobs, args.models).items()}
            elif c == "iw":
                w, extra = domain_weights(X, pool_X, y, seed, args.jobs)
                log(f"seed {seed} iw: domain AUC {extra['domain_auc']:.4f}, effective sample {extra['ess_frac']:.3f}")
                models = fit(X, y, seed, args.jobs, args.models, w)
            elif c == "src80":
                rng = np.random.default_rng(seed + 1000)
                val = rng.random(len(y)) < 0.2
                models = fit(X[~val], y[~val], seed, args.jobs, args.models)
                pb = {m: to_bins(score(mdl, pool_X)) for m, mdl in models.items()}
                rows = []
                for m, mdl in models.items():
                    r = bbse_shift(to_bins(score(mdl, X[val])), y[val], pb[m], q_true)
                    rows.append({"model": m, "seed": seed, **r})
                atomic_csv(pd.DataFrame(rows), runs / f"bbse_seed{seed}.csv", index=False)
            hist = score_test(models, test_files, feats, all_idx)
            atomic_parquet(pa.Table.from_pandas(hist, preserve_index=False), runs / f"{c}_seed{seed}.parquet")
            if extra:
                (runs / f"{c}_seed{seed}.json").write_text(json.dumps(extra))
            done += 1
            quick = {m: round(metrics(*hists(hist[hist.model == m], days))["mcc"], 3) for m in args.models}
            log(f"[{done}/{total}] seed {seed} {c}: MCC@0.5 {quick} ({time.time() - t1:.0f}s)")
            del models
        del X, lab, y
    summarise(args, runs, days, sn, tname)


def summarise(args, runs: Path, days: list[str], sn: str, tname: str) -> None:
    rng = np.random.default_rng(0)
    rows, extra = [], []
    for f in sorted(runs.glob("*_seed*.parquet")):
        cond, seed = f.stem.rsplit("_seed", 1); seed = int(seed)
        if seed not in args.seeds:
            continue
        h = pd.read_parquet(f); h["Label"] = h["Label"].astype(str)
        derived = [(cond, None)]
        if cond == "src80" and (runs / f"bbse_seed{seed}.csv").exists():
            bb = pd.read_csv(runs / f"bbse_seed{seed}.csv").set_index("model")
            derived += [("bbse", "shift_bbse"), ("prior_oracle", "shift_oracle")]
        for name, col in derived:
            for m, hm in h.groupby("model"):
                b = bin_for_shift(bb.loc[m, col]) if col else B05
                hb, ha = hists(hm, days)
                r = metrics(hb, ha, b)
                lo, hi = boot_ci(hb, ha, b, args.boot, rng)
                rows.append({"train": sn, "test": tname, "condition": name, "model": m, "seed": seed,
                             **r, "mcc_boot_lo": lo, "mcc_boot_hi": hi})
        js = runs / f"{cond}_seed{seed}.json"
        if js.exists():
            extra.append({"condition": cond, "seed": seed, **json.loads(js.read_text())})
    if not rows:
        log("no finished runs yet"); return
    ov = pd.DataFrame(rows)
    atomic_csv(ov, args.out / "overall_by_seed.csv", index=False)
    if extra:
        atomic_csv(pd.DataFrame(extra), args.out / "iw_diagnostics.csv", index=False)
    bfiles = sorted(runs.glob("bbse_seed*.csv"))
    if bfiles:
        atomic_csv(pd.concat([pd.read_csv(p) for p in bfiles]), args.out / "bbse_estimates.csv", index=False)

    def seed_ci(v: np.ndarray) -> tuple[float, float]:
        if len(v) < 2:
            return float("nan"), float("nan")
        bs = rng.choice(v, size=(2000, len(v)), replace=True).mean(axis=1)
        return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    srows = []
    for (c, m), g in ov.groupby(["condition", "model"]):
        r = {"condition": c, "model": m, "seeds": len(g)}
        for k in ("mcc", "roc_auc", "pr_auc", "recall", "precision", "fpr"):
            r[f"{k}_mean"], r[f"{k}_std"] = g[k].mean(), g[k].std()
        r["mcc_ci_lo"], r["mcc_ci_hi"] = seed_ci(g["mcc"].to_numpy())
        srows.append(r)
    summ = pd.DataFrame(srows).round(4)
    atomic_csv(summ, args.out / "summary.csv", index=False)

    trows = []
    for a, b in [(c, "source") for c in ("ks_0.1", "ks_0.2", "zscore", "iw", "src80")] + \
                [("bbse", "src80"), ("prior_oracle", "src80")]:
        for metric in ("mcc", "roc_auc"):
            A = ov[ov.condition == a].set_index(["model", "seed"])[metric]
            B = ov[ov.condition == b].set_index(["model", "seed"])[metric]
            d = (A - B).dropna()
            if d.empty:
                continue
            for m, dm in list(d.groupby(level=0)) + [("pooled", d)]:
                v = dm.to_numpy()
                p = float(wilcoxon(v).pvalue) if len(v) >= 5 and np.any(v != 0) else float("nan")
                lo, hi = seed_ci(v)
                trows.append({"comparison": f"{a} - {b}", "metric": metric, "model": m, "n_pairs": len(v),
                              "mean_diff": v.mean(), "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p,
                              "a_better_in": int((v > 0).sum())})
    tests = pd.DataFrame(trows).round(5)
    atomic_csv(tests, args.out / "paired_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n=== {sn} -> {tname} (mean over seeds, 95% bootstrap CI) ===")
    print(summ[["condition", "model", "seeds", "mcc_mean", "mcc_ci_lo", "mcc_ci_hi", "roc_auc_mean", "fpr_mean"]].to_string(index=False))
    if not tests.empty:
        print("\n=== Paired comparisons (pooled) ===")
        print(tests[tests.model == "pooled"].to_string(index=False))
    if bfiles:
        print("\n=== BBSE estimate of the target attack share ===")
        print(pd.concat([pd.read_csv(p) for p in bfiles]).groupby("model")[["q_source", "q_hat", "q_true"]].mean().round(4).to_string())
    print("\nADAPT_DONE")


if __name__ == "__main__":
    main()
