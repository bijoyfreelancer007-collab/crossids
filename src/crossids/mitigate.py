"""Can simple fixes recover cross-dataset detection? Train on S, test on T, under variants.

Variants (choose with --variants; default: all of them):

  all         all features, raw values. Reference; equals crossds.py on the same test flows.
  no_cwr_ece  drop CWR and ECE flag counts (KS = 1.0 between CIC-IDS2017 and CSE-CIC-IDS2018
              on BENIGN as well as on attacks, i.e. an extractor / TCP-stack artefact).
  no_stack    also drop values set by the host TCP/IP stack rather than by the attack:
              initial window sizes and the minimum forward segment size.
  no_timing   drop timing and rate features (durations, IATs, packets/s, bytes/s, active/idle),
              which depend on the testbed's link speed and load.
  ks_select   drop every feature whose KS statistic between UNLABELLED flows of S and of T
              exceeds --ks-max (at least --ks-min-keep least-shifted features are kept).
  quantile    per-dataset quantile normalisation: each dataset's features are mapped to [0, 1]
              by that dataset's own unlabelled distribution (mid-rank ECDF).
  combined    no_stack + ks_select, then quantile.
  fewshot_N   all features, raw, plus N LABELLED flows of T: a supervised-adaptation reference
              (how many target labels buy back the loss). N from --fewshot.

Only the fewshot variants use target labels. The others use, at most, unlabelled target flows,
taken from an "adaptation pool" that is disjoint from the test flows. The split is made by a
hash of the connection key (both directions of a connection fall on the same side), so it is
the same in every run. Test flows = connections outside the pool, optionally subsampled with
--test-frac (also by hash). Every variant is scored on exactly the same test flows.

Resumable: target split and samples are cached under OUT/cache, each finished (variant, seed)
run is written to OUT/runs. A rerun with the same settings skips finished work; a rerun with
different settings deletes the stale part first; --fresh deletes everything. Summary files
are always rewritten.

Usage:
    python -m crossids.mitigate --train cse2018=/data/crossids/flows/cse2018_improved \
        --test cic2017=/data/crossids/flows/cic2017_improved \
        --out /data/crossids/results/mitigate_cse2018_to_cic2017
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import ks_2samp

from crossids.baseline import BENIGN, LABEL_COL, make_models
from crossids.crossds import (BATCH, common_features, conn_key, feature_names, overall, parquet_files, parse,
                              per_label, sample_train, to_matrix)

CWR_ECE = ["CWR Flag Count", "ECE Flag Count"]
STACK = CWR_ECE + ["FWD Init Win Bytes", "Bwd Init Win Bytes", "Fwd Seg Size Min"]
TIMING_KEYS = ("Duration", "IAT", "/s", "Active", "Idle", "Bulk Rate", "Flow Time")
BASE_VARIANTS = ["all", "no_cwr_ece", "no_stack", "no_timing", "ks_select", "quantile", "combined"]
KEY_COLS = ["Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol"]


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def hash_unit(tbl: pa.Table) -> np.ndarray:
    """Deterministic number in [0, 1) per flow, equal for both directions of a connection."""
    meta = tbl.select(KEY_COLS).to_pandas()
    h = pd.util.hash_pandas_object(conn_key(meta), index=False).to_numpy()
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def total_flows(d: Path) -> int:
    return int(pd.read_csv(d / "label_counts.csv")["flows"].sum())


def atomic_parquet(tbl: pa.Table, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    pq.write_table(tbl, tmp)
    os.replace(tmp, path)


def atomic_csv(df: pd.DataFrame, path: Path, **kw) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, **kw)
    os.replace(tmp, path)


def prepare_target(tdir: Path, feats: list[str], cache: Path, pool_frac: float, test_frac: float,
                   pool_cap: int, seed: int) -> None:
    """Split the target into adaptation pool (sampled to about pool_cap) and test flows."""
    keep_p = min(1.0, pool_cap / max(1.0, total_flows(tdir) * pool_frac))
    rng = np.random.default_rng(seed)
    for f in parquet_files(tdir):
        test_path, pool_path = cache / f"test_{f.stem}.parquet", cache / f"pool_{f.stem}.parquet"
        if test_path.exists() and pool_path.exists():
            log(f"target {f.stem}: cached")
            continue
        t0 = time.time()
        tmp = test_path.with_suffix(".tmp")
        writer, pools, n_test = None, [], 0
        cols = KEY_COLS + [c for c in feats if c not in KEY_COLS] + [LABEL_COL]
        for batch in pq.ParquetFile(f).iter_batches(batch_size=BATCH, columns=cols):
            tbl = pa.Table.from_batches([batch])
            u = hash_unit(tbl)
            in_pool = u < pool_frac
            in_test = (~in_pool) & ((u - pool_frac) / (1.0 - pool_frac) < test_frac)
            sub = tbl.filter(pa.array(in_test)).select(feats + [LABEL_COL])
            if writer is None:
                writer = pq.ParquetWriter(tmp, sub.schema)
            writer.write_table(sub)
            n_test += sub.num_rows
            take = in_pool & (rng.random(len(u)) < keep_p)
            if take.any():
                pools.append(tbl.filter(pa.array(take)).select(feats + [LABEL_COL]))
        writer.close()
        os.replace(tmp, test_path)
        pool = pa.concat_tables(pools) if pools else sub.slice(0, 0)
        atomic_parquet(pool, pool_path)
        log(f"target {f.stem}: {n_test:,} test flows, {pool.num_rows:,} pool flows ({time.time() - t0:.0f}s)")


def sample_natural(d: Path, feats: list[str], cap: int, seed: int) -> pa.Table:
    """Uniform sample of about cap flows (natural class mix; labels kept but not used)."""
    p = min(1.0, cap / max(1, total_flows(d)))
    rng = np.random.default_rng(seed)
    parts = []
    for f in parquet_files(d):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=BATCH, columns=feats + [LABEL_COL]):
            keep = rng.random(batch.num_rows) < p
            if keep.any():
                parts.append(pa.Table.from_batches([batch]).filter(pa.array(keep)))
    return pa.concat_tables(parts)


def read_cached(paths: list[Path]) -> pa.Table:
    return pa.concat_tables([pq.read_table(p) for p in paths])


class Quantile:
    """Per-feature mid-rank ECDF of a reference sample; handles ties and discrete features."""

    def __init__(self, X: np.ndarray):
        self.s = np.sort(X, axis=0)

    def __call__(self, X: np.ndarray, idx: list[int]) -> np.ndarray:
        """Transform X, whose columns are the reference's columns idx."""
        n = self.s.shape[0]
        out = np.empty(X.shape, dtype=np.float32)
        for j, k in enumerate(idx):
            lo = np.searchsorted(self.s[:, k], X[:, j], side="left")
            hi = np.searchsorted(self.s[:, k], X[:, j], side="right")
            out[:, j] = (lo + hi) / (2.0 * n)
        return out


def ks_table(A: np.ndarray, B: np.ndarray, feats: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"feature": feats,
                         "ks": [float(ks_2samp(A[:, j], B[:, j]).statistic) for j in range(len(feats))]}) \
        .sort_values("ks", ascending=False).reset_index(drop=True)


def variant_spec(name: str, feats: list[str], ks: pd.DataFrame, ks_max: float, ks_min_keep: int) -> dict:
    """Which features a variant keeps, whether it normalises, how many target labels it adds."""
    def drop(names) -> list[str]:
        s = set(names)
        return [f for f in feats if f not in s]

    ks_sorted = ks.sort_values("ks")                     # least shifted first
    keep_ks = set(ks_sorted["feature"].head(ks_min_keep)) | set(ks_sorted.loc[ks_sorted["ks"] <= ks_max, "feature"])
    if name == "all":
        return {"feats": feats, "quantile": False, "fewshot": 0}
    if name == "no_cwr_ece":
        return {"feats": drop(CWR_ECE), "quantile": False, "fewshot": 0}
    if name == "no_stack":
        return {"feats": drop(STACK), "quantile": False, "fewshot": 0}
    if name == "no_timing":
        return {"feats": [f for f in feats if not any(k in f for k in TIMING_KEYS)], "quantile": False, "fewshot": 0}
    if name == "ks_select":
        return {"feats": [f for f in feats if f in keep_ks], "quantile": False, "fewshot": 0}
    if name == "quantile":
        return {"feats": feats, "quantile": True, "fewshot": 0}
    if name == "combined":
        return {"feats": [f for f in drop(STACK) if f in keep_ks] or drop(STACK), "quantile": True, "fewshot": 0}
    if name.startswith("fewshot_"):
        return {"feats": feats, "quantile": False, "fewshot": int(name.split("_", 1)[1])}
    raise SystemExit(f"Unknown variant {name}")


def sync_config(path: Path, cfg: dict, what: Path) -> None:
    """Delete `what` if it was produced with other settings; then record the current ones."""
    if path.exists() and json.loads(path.read_text()) != cfg:
        log(f"settings changed: deleting stale {what}")
        shutil.rmtree(what, ignore_errors=True)
    what.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--fewshot", type=int, nargs="*", default=[1000, 10000])
    ap.add_argument("--models", nargs="+", default=["random_forest", "xgboost", "lightgbm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--benign-cap", type=int, default=1_000_000)
    ap.add_argument("--attack-cap", type=int, default=100_000)
    ap.add_argument("--pool-frac", type=float, default=0.05, help="share of target connections held out as adaptation pool")
    ap.add_argument("--pool-cap", type=int, default=300_000, help="pool flows kept (uniform sample)")
    ap.add_argument("--natural-cap", type=int, default=300_000, help="unlabelled source flows for KS / quantiles")
    ap.add_argument("--test-frac", type=float, default=1.0, help="share of remaining target connections scored")
    ap.add_argument("--ks-max", type=float, default=0.3)
    ap.add_argument("--ks-min-keep", type=int, default=20)
    ap.add_argument("--common-features", action="store_true",
                    help="use only the features present in both datasets")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    variants = args.variants or BASE_VARIANTS + [f"fewshot_{n}" for n in args.fewshot]

    if args.fresh and args.out.exists():
        log(f"--fresh: deleting {args.out}")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    cache, runs = args.out / "cache", args.out / "runs"
    (sn, sdir), (tn, tdir) = parse(args.train), parse(args.test)
    feats = feature_names(sdir)
    if args.common_features:
        feats = common_features(feats, [tdir])
    missing = [c for c in feats if c not in pq.ParquetFile(parquet_files(tdir)[0]).schema_arrow.names]
    if missing:
        raise SystemExit(f"Test set {tn} lacks features: {missing}")
    cache_cfg = {"train": args.train, "test": args.test, "pool_frac": args.pool_frac, "pool_cap": args.pool_cap,
                 "natural_cap": args.natural_cap, "test_frac": args.test_frac, "features": feats}
    run_cfg = {**cache_cfg, "models": args.models, "benign_cap": args.benign_cap, "attack_cap": args.attack_cap,
               "ks_max": args.ks_max, "ks_min_keep": args.ks_min_keep}
    sync_config(args.out / "cache_config.json", cache_cfg, cache)
    sync_config(args.out / "run_config.json", run_cfg, runs)
    log(f"Train {sn} -> test {tn}; {len(feats)} features; variants {variants}; models {args.models}; seeds {args.seeds}")

    # 1. target split, unlabelled samples, KS (cached)
    prepare_target(tdir, feats, cache, args.pool_frac, args.test_frac, args.pool_cap, seed=12345)
    nat_path = cache / "source_natural.parquet"
    if not nat_path.exists():
        t0 = time.time()
        atomic_parquet(sample_natural(sdir, feats, args.natural_cap, seed=12345), nat_path)
        log(f"source natural sample drawn ({time.time() - t0:.0f}s)")
    test_files = sorted(cache.glob("test_*.parquet"))
    pool = read_cached(sorted(cache.glob("pool_*.parquet")))
    pool_X = to_matrix(pool, feats)
    pool_lab = pd.Series(pool.column(LABEL_COL).to_numpy(zero_copy_only=False)).astype(str).to_numpy()
    src_X = to_matrix(pq.read_table(nat_path), feats)
    ks = ks_table(src_X, pool_X, feats)            # unlabelled: no label is looked at here
    atomic_csv(ks, args.out / "ks_unlabelled.csv", index=False)
    q_src, q_tgt = Quantile(src_X), Quantile(pool_X)
    specs = {v: variant_spec(v, feats, ks, args.ks_max, args.ks_min_keep) for v in variants}
    (args.out / "variants.json").write_text(json.dumps(
        {v: {**s, "dropped": [f for f in feats if f not in s["feats"]]} for v, s in specs.items()}, indent=1))
    for v, s in specs.items():
        log(f"variant {v}: {len(s['feats'])} features, quantile={s['quantile']}, target labels={s['fewshot']}")
    n_test = sum(pq.ParquetFile(p).metadata.num_rows for p in test_files)
    log(f"test flows: {n_test:,}; pool flows: {len(pool_lab):,} (labelled pool used only by fewshot)")
    labelled = np.flatnonzero(~pd.Series(pool_lab).str.contains("Attempted", case=False).to_numpy())

    # 2. one run per (seed, variant)
    todo = [(s, v) for s in args.seeds for v in variants if not (runs / f"{v}_seed{s}.csv").exists()]
    log(f"{len(args.seeds) * len(variants) - len(todo)} runs already done, {len(todo)} to do")
    done = len(args.seeds) * len(variants) - len(todo)
    for seed in args.seeds:
        mine = [v for s, v in todo if s == seed]
        if not mine:
            continue
        t0 = time.time()
        X, lab, info = sample_train(sdir, feats, args.benign_cap, args.attack_cap, seed)
        atomic_csv(info, runs / f"train_sample_seed{seed}.csv")
        log(f"seed {seed}: training sample {len(lab):,} flows drawn in {time.time() - t0:.0f}s")
        for v in mine:
            t1 = time.time()
            s = specs[v]
            idx = [feats.index(f) for f in s["feats"]]
            Xtr, ltr = X[:, idx], lab
            if s["fewshot"]:
                rng = np.random.default_rng(seed)
                pick = rng.choice(labelled, size=min(s["fewshot"], len(labelled)), replace=False)
                Xtr = np.vstack([Xtr, pool_X[pick][:, idx]])
                ltr = np.concatenate([lab, pool_lab[pick]])
            if s["quantile"]:
                Xtr = q_src(Xtr, idx)
            ytr = (ltr != BENIGN).astype("int8")
            models = {m: mdl for m, mdl in make_models(seed, args.jobs).items() if m in args.models}
            for mdl in models.values():
                mdl.fit(Xtr, ytr)
            del Xtr
            acc = {m: [] for m in models}
            for p in test_files:
                for batch in pq.ParquetFile(p).iter_batches(batch_size=BATCH, columns=feats + [LABEL_COL]):
                    tbl = pa.Table.from_batches([batch])
                    labels = pd.Series(tbl.column(LABEL_COL).to_numpy(zero_copy_only=False)).astype(str).to_numpy()
                    Xt = to_matrix(tbl, feats)[:, idx]
                    if s["quantile"]:
                        Xt = q_tgt(Xt, idx)
                    for m, mdl in models.items():
                        acc[m].append(per_label(labels, np.asarray(mdl.predict(Xt)).astype("int8")))
            out = pd.concat([pd.concat(a).groupby("Label")[["flows", "flagged"]].sum().reset_index()
                             .assign(model=m) for m, a in acc.items()])
            out.insert(0, "seed", seed)
            out.insert(0, "variant", v)
            atomic_csv(out, runs / f"{v}_seed{seed}.csv", index=False)
            done += 1
            mcc = {m: round(overall(g)["mcc"], 3) for m, g in out.groupby("model")}
            log(f"[{done}/{len(args.seeds) * len(variants)}] seed {seed} {v}: MCC {mcc} ({time.time() - t1:.0f}s)")
        del X, lab

    # 3. summary (always rewritten from all finished runs)
    res = pd.concat([pd.read_csv(p) for p in sorted(runs.glob("*_seed*.csv")) if not p.name.startswith("train_")])
    res = res[res["variant"].isin(variants) & res["seed"].isin(args.seeds)]
    res["rate"] = (res["flagged"] / res["flows"]).round(6)
    atomic_csv(res, args.out / "per_label_by_seed.csv", index=False)
    ov = pd.DataFrame([{"train": sn, "test": tn, "variant": v, "model": m, "seed": s, **overall(g)}
                       for (v, m, s), g in res.groupby(["variant", "model", "seed"])])
    atomic_csv(ov, args.out / "overall_by_seed.csv", index=False)
    order = {v: i for i, v in enumerate(variants)}
    summ = (ov.groupby(["variant", "model"])[["mcc", "recall", "precision", "fpr"]].agg(["mean", "std"]).round(4)
            .sort_index(level=0, key=lambda s: s.map(order)))
    atomic_csv(summ, args.out / "overall_summary.csv")
    base = ov[ov["variant"] == "all"].set_index(["model", "seed"])["mcc"]
    ov["delta_mcc"] = ov["mcc"] - ov.set_index(["model", "seed"]).index.map(base.to_dict()).to_numpy(dtype=float)
    gain = (ov.groupby(["variant", "model"])["delta_mcc"].agg(["mean", "std", "min", "max"]).round(4)
            .sort_index(level=0, key=lambda s: s.map(order)))
    atomic_csv(gain, args.out / "gain_vs_all.csv")
    pl = res.groupby(["Label", "variant"])["rate"].mean().unstack("variant")
    pl = pl[[v for v in variants if v in pl.columns]].round(4)
    pl.insert(0, "flows", res.groupby("Label")["flows"].first())
    atomic_csv(pl.sort_values("flows", ascending=False), args.out / "per_label_rates.csv")
    pd.set_option("display.width", 250)
    print(f"\n=== {sn} -> {tn}: overall MCC etc. per variant (mean and std over seeds) ===")
    print(summ.to_string())
    print(f"\n=== MCC gain over 'all' (paired by model and seed) ===")
    print(gain.to_string())
    print(f"\n=== Share of test flows flagged as attack, mean over models and seeds (BENIGN = FPR) ===")
    print(pl.sort_values("flows", ascending=False).to_string())
    print(f"\n=== Most shifted features between unlabelled {sn} and {tn} (KS) ===")
    print(ks.head(15).to_string(index=False))
    print("\nMITIGATE_DONE")


if __name__ == "__main__":
    main()
