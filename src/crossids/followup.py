"""Follow-up reviewer controls: several temporal cuts, class-matched labels, and self-training.

Same train/target protocol as robust.py (identical target pool/test split, training caps and score
histograms). Target days are ordered by time; for each cut k the first k days ("early") may supply
labels and the remaining days ("late") are scored.

Trained conditions, per seed:
  source          source training sample only (scored once, evaluated on every cut's late days).
  fewshot_rand    source + N labelled target flows drawn at random from the whole pool (all days).
  fewshot_c<k>    source + N labelled flows drawn only from the first k days.
  target_c<k>     only those N early-day flows.
  fewshot_cm<k>   source + N labelled flows drawn from ALL days but with exactly the class mix of
                  the fewshot_c<k> draw ("class-matched"). fewshot_c<k> vs fewshot_cm<k> isolates
                  the effect of time (same classes, same counts); fewshot_cm<k> vs fewshot_rand the
                  effect of which classes the labels cover.
  selftrain       label-free baseline: the source model labels the (unlabelled) target pool, flows
                  scored >= --st-hi become attack and <= --st-lo benign, and the model is refitted on
                  source + these pseudo-labels (one round, per model with its own pseudo-labels).
Derived, no extra fit:
  source_thr_c<k>, source_thr_rand   source model with its threshold re-tuned on the same labels.

Resumable: cache/ holds the target split, runs/ one histogram file per (condition, seed).

Usage:
    python -m crossids.followup --train cse2018=/data/crossids/flows/cse2018_improved \
        --test cic2017=/data/crossids/flows/cic2017_improved \
        --out /data/crossids/results/followup_cse2018_to_cic2017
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
import pyarrow.parquet as pq
from scipy.stats import wilcoxon

from crossids.baseline import BENIGN, LABEL_COL
from crossids.crossds import common_features, feature_names, parse, sample_train, to_matrix
from crossids.mitigate import atomic_csv, atomic_parquet, log, prepare_target, sync_config
from crossids.robust import (B05, best_bin, boot_ci, day_order, fit_models, hists, metrics, score, score_test,
                             thr_score, to_bins)
from crossids.within import tpr_at_fpr


def cut_points(n_days: int, fracs: list[float]) -> list[int]:
    return sorted({min(n_days - 1, max(1, int(math.floor(q * n_days + 0.5)))) for q in fracs})


def class_matched(pool_lab: np.ndarray, candidates: np.ndarray, like: np.ndarray, rng) -> np.ndarray:
    """Random flows from candidates with exactly the label counts of the draw `like`."""
    out = []
    for lab, n in pd.Series(pool_lab[like]).value_counts().items():
        c = candidates[pool_lab[candidates] == lab]
        out.append(rng.choice(c, size=min(n, len(c)), replace=False))
    return rng.permutation(np.concatenate(out)) if out else like[:0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", nargs="+", default=["random_forest", "xgboost", "lightgbm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n", type=int, default=1000, help="label budget")
    ap.add_argument("--cuts", type=float, nargs="+", default=[0.25, 0.5, 0.75], help="cut points as share of target days")
    ap.add_argument("--st-hi", type=float, default=0.9)
    ap.add_argument("--st-lo", type=float, default=0.1)
    ap.add_argument("--benign-cap", type=int, default=1_000_000)
    ap.add_argument("--attack-cap", type=int, default=100_000)
    ap.add_argument("--pool-frac", type=float, default=0.05)
    ap.add_argument("--pool-cap", type=int, default=300_000)
    ap.add_argument("--test-frac", type=float, default=1.0)
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--features-like", type=Path, nargs="+", default=[])
    ap.add_argument("--conditions", nargs="+", default=None, help="run only these trained conditions")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    N = args.n

    if args.fresh and args.out.exists():
        log(f"--fresh: deleting {args.out}"); shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    cache, runs = args.out / "cache", args.out / "runs"
    (sn, sdir), (tname, tdir) = parse(args.train), parse(args.test)
    feats = feature_names(sdir)
    if args.features_like:
        feats = common_features(feats, list(args.features_like))
    cache_cfg = {"train": args.train, "test": args.test, "pool_frac": args.pool_frac, "pool_cap": args.pool_cap,
                 "test_frac": args.test_frac, "features": feats}
    run_cfg = {**cache_cfg, "models": args.models, "benign_cap": args.benign_cap, "attack_cap": args.attack_cap,
               "n": N, "cuts": args.cuts, "st": [args.st_lo, args.st_hi]}
    sync_config(args.out / "cache_config.json", cache_cfg, cache)
    sync_config(args.out / "run_config.json", run_cfg, runs)

    days = day_order(tdir)
    cuts = cut_points(len(days), args.cuts)
    cutdays = {k: {"early": days[:k], "late": days[k:]} for k in cuts}
    (args.out / "days.json").write_text(json.dumps({"order": days, "cuts": cutdays}, indent=1))
    log(f"Train {sn} -> test {tname}; {len(feats)} features; seeds {args.seeds}; N {N}; days {days}; cuts {cuts}")

    prepare_target(tdir, feats, cache, args.pool_frac, args.test_frac, args.pool_cap, seed=12345)
    test_files = sorted(cache.glob("test_*.parquet"))
    pool_parts = [(p.stem.removeprefix("pool_"), pq.read_table(p)) for p in sorted(cache.glob("pool_*.parquet"))]
    pool_day = np.concatenate([np.full(t.num_rows, d, dtype=object) for d, t in pool_parts])
    pool = pa.concat_tables([t for _, t in pool_parts])
    pool_X = to_matrix(pool, feats)
    pool_lab = pd.Series(pool.column(LABEL_COL).to_numpy(zero_copy_only=False)).astype(str).to_numpy()
    ok = ~pd.Series(pool_lab).str.contains("Attempted", case=False).to_numpy()
    labelled = np.flatnonzero(ok)
    log(f"pool: {len(pool_lab):,} flows, {len(labelled):,} usable labels")
    idx = list(range(len(feats)))

    def draws(seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        out = {"rand": rng.permutation(labelled)[:N]}         # = robust.py's fewshot_N draw for this seed
        for k in cuts:
            r = np.random.default_rng([seed, k])
            early = np.flatnonzero(ok & np.isin(pool_day, cutdays[k]["early"]))
            out[f"c{k}"] = r.permutation(early)[:N]
            out[f"cm{k}"] = class_matched(pool_lab, labelled, out[f"c{k}"], r)
        return out

    plan = ["source", "selftrain", "fewshot_rand"] + [f"{p}_c{k}" for k in cuts for p in ("fewshot", "target")] \
        + [f"fewshot_cm{k}" for k in cuts]
    if args.conditions:
        plan = [c for c in plan if c in args.conditions]
    todo = [(s, c) for s in args.seeds for c in plan if not (runs / f"{c}_seed{s}.parquet").exists()]
    total = len(args.seeds) * len(plan)
    done = total - len(todo)
    log(f"{done} runs already done, {len(todo)} to do")
    if args.summary_only:
        todo = []
    comp_rows = []
    for seed in args.seeds:
        mine = [c for s, c in todo if s == seed]
        if not mine:
            continue
        dr = draws(seed)
        comp_rows += [{"seed": seed, "draw": k, "Label": lab, "n": int(n)}
                      for k, ix in dr.items() for lab, n in pd.Series(pool_lab[ix]).value_counts().items()]
        t0 = time.time()
        X, lab, info = sample_train(sdir, feats, args.benign_cap, args.attack_cap, seed)
        atomic_csv(info, runs / f"train_sample_seed{seed}.csv")
        y = (lab != BENIGN).astype("int8")
        log(f"seed {seed}: training sample {len(y):,} flows drawn in {time.time() - t0:.0f}s")
        src = None
        if "source" in mine or "selftrain" in mine:
            t1 = time.time()
            src = fit_models(X, y, seed, args.jobs, args.models)
            if "source" in mine:
                hist = score_test(src, test_files, feats, idx)
                atomic_parquet(pa.Table.from_pandas(hist, preserve_index=False), runs / f"source_seed{seed}.parquet")
                rows = []
                for which, ix in dr.items():
                    yy = (pool_lab[ix] != BENIGN).astype("int8")
                    for m, mdl in src.items():
                        rows.append(pd.DataFrame({"draw": which, "model": m, "y": yy, "bin": to_bins(score(mdl, pool_X[ix]))}))
                atomic_csv(pd.concat(rows), runs / f"labelscores_seed{seed}.csv", index=False)
                done += 1
                log(f"[{done}/{total}] seed {seed} source ({time.time() - t1:.0f}s)")
        for c in mine:
            if c == "source":
                continue
            t1 = time.time()
            if c == "selftrain":
                models, st_rows = {}, []
                for m, mdl in src.items():
                    s = score(mdl, pool_X)
                    pos, neg = s >= args.st_hi, s <= args.st_lo
                    sel = pos | neg
                    truth = pool_lab != BENIGN
                    st_rows.append({"seed": seed, "model": m, "pool": len(s), "pseudo_attack": int(pos.sum()),
                                    "pseudo_benign": int(neg.sum()), "unused": int((~sel).sum()),
                                    "pseudo_attack_precision": float(truth[pos].mean()) if pos.any() else float("nan"),
                                    "pseudo_benign_precision": float((~truth[neg]).mean()) if neg.any() else float("nan"),
                                    "true_attacks_in_pool": int(truth.sum())})
                    Xtr = np.vstack([X, pool_X[sel]]); ytr = np.r_[y, pos[sel].astype("int8")]
                    models.update(fit_models(Xtr, ytr, seed, args.jobs, [m]))
                    del Xtr
                atomic_csv(pd.DataFrame(st_rows), runs / f"selftrain_pseudo_seed{seed}.csv", index=False)
            else:
                kind, key = c.split("_", 1)
                pick = dr[key]
                Xp, yp = pool_X[pick], (pool_lab[pick] != BENIGN).astype("int8")
                Xtr, ytr = (np.vstack([X, Xp]), np.r_[y, yp]) if kind == "fewshot" else (Xp, yp)
                models = fit_models(Xtr, ytr, seed, args.jobs, args.models)
                del Xtr
            hist = score_test(models, test_files, feats, idx)
            atomic_parquet(pa.Table.from_pandas(hist, preserve_index=False), runs / f"{c}_seed{seed}.parquet")
            done += 1
            quick = {m: round(metrics(*hists(hist[hist.model == m], days))["mcc"], 3) for m in args.models}
            log(f"[{done}/{total}] seed {seed} {c}: MCC@0.5 all days {quick} ({time.time() - t1:.0f}s)")
            del models
        del X, lab, y, src
    if comp_rows:
        comp = pd.DataFrame(comp_rows)
        old = args.out / "draw_composition.csv"
        if old.exists():
            comp = pd.concat([pd.read_csv(old), comp]).drop_duplicates(["seed", "draw", "Label"], keep="last")
        atomic_csv(comp, old, index=False)
    summarise(args, runs, days, cutdays, sn, tname)


def summarise(args, runs: Path, days: list[str], cutdays: dict, sn: str, tname: str) -> None:
    rng = np.random.default_rng(0)
    rows = []
    for f in sorted(runs.glob("*_seed*.parquet")):
        cond, seed = f.stem.rsplit("_seed", 1)
        seed = int(seed)
        if seed not in args.seeds:
            continue
        h = pd.read_parquet(f); h["Label"] = h["Label"].astype(str)
        derived = [(cond, None)]
        if cond == "source" and (runs / f"labelscores_seed{seed}.csv").exists():
            lsd = pd.read_csv(runs / f"labelscores_seed{seed}.csv")
            derived += [(f"source_thr_{d}", d) for d in lsd["draw"].unique()]
        for name, draw in derived:
            # where to evaluate: "all" days for label-free and random-draw conditions, plus each cut's late days
            evs = [("all", days)] if name in ("source", "selftrain", "fewshot_rand", "source_thr_rand") else []
            for k, cd in cutdays.items():
                if name.endswith((f"_c{k}", f"_cm{k}")) or name in ("source", "selftrain", "fewshot_rand", "source_thr_rand"):
                    evs.append((f"late_c{k}", cd["late"]))
            for m, hm in h.groupby("model"):
                b = B05
                if draw is not None:
                    s = lsd[(lsd.draw == draw) & (lsd.model == m)]
                    b = best_bin(s["bin"].to_numpy(), s["y"].to_numpy())
                for ev, dset in evs:
                    hb, ha = hists(hm, dset)
                    r = metrics(hb, ha, b)
                    lo, hi = boot_ci(hb, ha, b, args.boot, rng)
                    rows.append({"train": sn, "test": tname, "condition": name, "eval_days": ev, "model": m, "seed": seed,
                                 "threshold_score": thr_score(b), **r, "mcc_boot_lo": lo, "mcc_boot_hi": hi,
                                 "tpr_at_fpr_0.001": tpr_at_fpr(hb, ha, 1e-3), "tpr_at_fpr_0.01": tpr_at_fpr(hb, ha, 1e-2)})
    if not rows:
        log("no finished runs yet"); return
    ov = pd.DataFrame(rows)
    atomic_csv(ov, args.out / "overall_by_seed.csv", index=False)
    keys = ["mcc", "roc_auc", "pr_auc", "recall", "precision", "fpr", "tpr_at_fpr_0.001"]
    summ = ov.groupby(["condition", "eval_days", "model"])[keys].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index().assign(seeds=ov.groupby(["condition", "eval_days", "model"]).size().to_numpy())
    atomic_csv(summ, args.out / "summary.csv", index=False)

    pairs = [("selftrain", "source", "all", "self-training vs source only")]
    for k in cutdays:
        ev = f"late_c{k}"
        pairs += [(f"fewshot_c{k}", f"fewshot_cm{k}", ev, "time: early-day labels vs same class mix from all days"),
                  (f"fewshot_cm{k}", "fewshot_rand", ev, "class coverage: early-day class mix vs random labels"),
                  (f"fewshot_c{k}", "fewshot_rand", ev, "early-day labels vs random labels"),
                  (f"fewshot_c{k}", "source", ev, "early-day labels vs none"),
                  (f"fewshot_c{k}", f"source_thr_c{k}", ev, "retraining vs threshold re-tuning (early labels)"),
                  (f"fewshot_c{k}", f"target_c{k}", ev, "source data on top of early-day labels"),
                  ("selftrain", "source", ev, "self-training vs source only")]
    trows = []
    for a, b, ev, what in pairs:
        for metric in ("mcc", "roc_auc"):
            A = ov[(ov.condition == a) & (ov.eval_days == ev)].set_index(["model", "seed"])[metric]
            B = ov[(ov.condition == b) & (ov.eval_days == ev)].set_index(["model", "seed"])[metric]
            d = (A - B).dropna()
            if d.empty:
                continue
            for m, dm in list(d.groupby(level=0)) + [("pooled", d)]:
                v = dm.to_numpy()
                p = float(wilcoxon(v).pvalue) if len(v) >= 5 and np.any(v != 0) else float("nan")
                trows.append({"comparison": f"{a} - {b}", "meaning": what, "eval_days": ev, "metric": metric, "model": m,
                              "n_pairs": len(v), "mean_diff": v.mean(), "wilcoxon_p": p, "a_better_in": int((v > 0).sum())})
    tests = pd.DataFrame(trows).round(5)
    atomic_csv(tests, args.out / "paired_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n=== {sn} -> {tname}: mean over seeds ===")
    print(summ[["condition", "eval_days", "model", "seeds", "mcc_mean", "roc_auc_mean", "pr_auc_mean", "fpr_mean"]]
          .to_string(index=False))
    if not tests.empty:
        print("\n=== Paired comparisons (pooled over models and seeds) ===")
        print(tests[(tests.model == "pooled") & (tests.metric == "mcc")].to_string(index=False))
    print("\nFOLLOWUP_DONE")


if __name__ == "__main__":
    main()
