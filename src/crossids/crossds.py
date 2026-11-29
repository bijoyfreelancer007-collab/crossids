"""Cross-dataset evaluation of ML detectors: train on one dataset, test on others.

Training data are sampled so that large datasets fit in memory: benign flows up to
--benign-cap and each attack class up to --attack-cap (Bernoulli sampling with the
label counts written by prepare_cic2017.py). "Attempted" flows are left out of training
and exact duplicates are removed from the training sample. Identifier columns
(addresses, ports, flow id, time) are never features. The sample is drawn anew for
every seed, so the spread over seeds includes sampling variation.

Test data are read in batches and are neither sampled nor deduplicated: every flow is
scored and every label (including "Attempted") reported. Overall metrics count only
BENIGN and non-attempted attack flows. With --save-flows NAME the per-flow predictions
for test set NAME are kept and detection per connection is computed as for the
signature engines (any flow of the connection flagged).

With --within, a 70/30 split of the training sample gives a within-dataset reference
under the same sampling.

Usage:
    python -m crossids.crossds --train cse2018=/data/crossids/flows/cse2018_improved \
        --test cic2017=/data/crossids/flows/cic2017_improved --save-flows cic2017 \
        --within --out /data/crossids/results/cross_cse2018_to_cic2017
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from crossids.baseline import ATTEMPT_COL, BENIGN, ID_COLS, LABEL_COL, make_models

META = ["id", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", LABEL_COL]
BATCH = 200_000


def parse(spec: str) -> tuple[str, Path]:
    name, path = spec.split("=", 1)
    return name, Path(path)


def parquet_files(d: Path) -> list[Path]:
    files = sorted(d.glob("*.parquet"))
    if not files:
        raise SystemExit(f"No parquet files in {d}")
    return files


def feature_names(d: Path) -> list[str]:
    names = pq.ParquetFile(parquet_files(d)[0]).schema_arrow.names
    return [c for c in names if c not in ID_COLS + [LABEL_COL, ATTEMPT_COL]]


def common_features(feats: list[str], dirs: list[Path]) -> list[str]:
    """Features of the training set that every other dataset also has (order kept)."""
    keep = [f for f in feats if all(f in feature_names(d) for d in dirs)]
    print(f"Common features: {len(keep)} of {len(feats)}; left out: {[f for f in feats if f not in keep]}")
    return keep


def to_matrix(tbl: pa.Table, feats: list[str]) -> np.ndarray:
    X = np.column_stack([tbl.column(c).to_numpy(zero_copy_only=False).astype(np.float32)
                         for c in feats])
    X[~np.isfinite(X)] = -1.0          # same treatment as baseline.py (inf/NaN -> -1)
    return X


def is_attempted(labels: pd.Series) -> np.ndarray:
    return labels.str.contains("Attempted", case=False, regex=False).to_numpy()


def sample_train(d: Path, feats: list[str], benign_cap: int, attack_cap: int,
                 seed: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    counts = pd.read_csv(d / "label_counts.csv").groupby("Label")["flows"].sum()
    frac = {}
    for lab, n in counts.items():
        if "attempted" in str(lab).lower():
            frac[lab] = 0.0
        else:
            frac[lab] = min(1.0, (benign_cap if lab == BENIGN else attack_cap) / max(int(n), 1))
    rng = np.random.default_rng(seed)
    xs, labs = [], []
    for f in parquet_files(d):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=BATCH, columns=feats + [LABEL_COL]):
            lab = pd.Series(batch.column(LABEL_COL).to_numpy(zero_copy_only=False)).astype(str)
            keep = rng.random(len(lab)) < lab.map(frac).fillna(0.0).to_numpy()
            if keep.any():
                tbl = pa.Table.from_batches([batch]).filter(pa.array(keep))
                xs.append(to_matrix(tbl, feats))
                labs.append(lab[keep].to_numpy())
    X = np.vstack(xs)
    lab = np.concatenate(labs)
    dup = pd.DataFrame(X).assign(_l=lab).duplicated().to_numpy()
    X, lab = X[~dup], lab[~dup]
    info = (pd.DataFrame({"available": counts})
            .join(pd.Series(lab).value_counts().rename("sampled"), how="left").fillna(0)
            .astype("int64"))
    info["sampling_fraction"] = pd.Series(frac).round(5)
    return X, lab, info


def per_label(labels: np.ndarray, flagged: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"Label": labels, "flagged": flagged.astype("int64")})
    return df.groupby("Label").agg(flows=("flagged", "size"), flagged=("flagged", "sum")).reset_index()


def overall(lab_counts: pd.DataFrame) -> dict:
    """Binary metrics from per-label counts; attempted flows are left out."""
    lc = lab_counts[~lab_counts["Label"].str.contains("Attempted", case=False)]
    ben = lc[lc["Label"] == BENIGN]
    atk = lc[lc["Label"] != BENIGN]
    fp = int(ben["flagged"].sum()); tn = int(ben["flows"].sum()) - fp
    tp = int(atk["flagged"].sum()); fn = int(atk["flows"].sum()) - tp
    num = tp * tn - fp * fn
    den = float(np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "mcc": num / den if den else 0.0}


def conn_key(meta: pd.DataFrame) -> pd.Series:
    a = meta["Src IP"].astype(str) + ":" + meta["Src Port"].astype(str)
    b = meta["Dst IP"].astype(str) + ":" + meta["Dst Port"].astype(str)
    lo = np.where(a <= b, a, b)
    hi = np.where(a <= b, b, a)
    return pd.Series(lo, index=meta.index) + "|" + hi + "|" + meta["Protocol"].astype(str)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", action="append", default=[])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--benign-cap", type=int, default=1_000_000)
    ap.add_argument("--attack-cap", type=int, default=100_000)
    ap.add_argument("--within", action="store_true")
    ap.add_argument("--save-flows", action="append", default=[])
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--common-features", action="store_true",
                    help="use only the features present in the training set and every test set")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train_name, train_dir = parse(args.train)
    tests = [parse(t) for t in args.test]
    feats = feature_names(train_dir)
    if args.common_features:
        feats = common_features(feats, [d for _, d in tests])
    for name, d in tests:
        missing = [c for c in feats if c not in pq.ParquetFile(parquet_files(d)[0]).schema_arrow.names]
        if missing:
            raise SystemExit(f"Test set {name} lacks features: {missing}")
    print(f"Train {train_name}: {train_dir}; tests: {[n for n, _ in tests]}; {len(feats)} features; "
          f"seeds {args.seeds}; caps benign {args.benign_cap:,}, attack {args.attack_cap:,}", flush=True)

    rows, conn_rows = [], []
    for seed in args.seeds:
        t0 = time.time()
        X, lab, info = sample_train(train_dir, feats, args.benign_cap, args.attack_cap, seed)
        info.to_csv(args.out / f"train_sample_seed{seed}.csv")
        y = (lab != BENIGN).astype("int8")
        print(f"\nseed {seed}: training sample {len(y):,} flows ({int(y.sum()):,} attack) "
              f"drawn in {time.time() - t0:.0f}s", flush=True)

        if args.within:
            counts = pd.Series(lab).value_counts()
            strata = np.where(pd.Series(lab).map(counts).to_numpy() < 2, "_rare_", lab)
            Xa, Xb, ya, yb, _, lb = train_test_split(X, y, lab, test_size=0.3, random_state=seed,
                                                     stratify=strata)
            for mname, model in make_models(seed, args.jobs).items():
                model.fit(Xa, ya)
                pred = np.asarray(model.predict(Xb)).astype("int8")
                for r in per_label(lb, pred).itertuples(index=False):
                    rows.append({"train": train_name, "test": f"{train_name} (within)", "model": mname,
                                 "seed": seed, **r._asdict()})

        models = {}
        for mname, model in make_models(seed, args.jobs).items():
            t1 = time.time()
            model.fit(X, y)
            models[mname] = model
            print(f"  fitted {mname} in {time.time() - t1:.0f}s", flush=True)
        del X, y

        for tname, tdir in tests:
            t1 = time.time()
            acc = {m: [] for m in models}
            keep_meta, keep_pred = [], {m: [] for m in models}
            save = tname in args.save_flows
            for f in parquet_files(tdir):
                cols = [c for c in META if c in pq.ParquetFile(f).schema_arrow.names] + feats
                for batch in pq.ParquetFile(f).iter_batches(batch_size=BATCH, columns=cols):
                    tbl = pa.Table.from_batches([batch])
                    labels = pd.Series(tbl.column(LABEL_COL).to_numpy(zero_copy_only=False)).astype(str)
                    Xt = to_matrix(tbl, feats)
                    if save:
                        meta = tbl.select([c for c in META if c in cols]).to_pandas()
                        meta[LABEL_COL] = meta[LABEL_COL].astype(str)
                        meta.insert(0, "day", f.stem)
                        keep_meta.append(meta)
                    for mname, model in models.items():
                        p = np.asarray(model.predict(Xt)).astype("int8")
                        acc[mname].append(per_label(labels.to_numpy(), p))
                        if save:
                            keep_pred[mname].append(p)
            for mname in models:
                lc = (pd.concat(acc[mname]).groupby("Label")[["flows", "flagged"]].sum().reset_index())
                for r in lc.itertuples(index=False):
                    rows.append({"train": train_name, "test": tname, "model": mname, "seed": seed,
                                 **r._asdict()})
            print(f"  scored {tname} in {time.time() - t1:.0f}s", flush=True)
            if save:
                meta = pd.concat(keep_meta, ignore_index=True)
                for mname in models:
                    meta[f"pred_{mname}"] = np.concatenate(keep_pred[mname])
                meta.to_parquet(args.out / f"flows_{tname}_seed{seed}.parquet", index=False)
                meta["conn"] = conn_key(meta)
                for mname in models:
                    c = (meta.groupby(["day", LABEL_COL, "conn"])[f"pred_{mname}"].max()
                         .groupby(level=[0, 1]).agg(["size", "sum"]).reset_index())
                    c.columns = ["day", "Label", "connections", "detected"]
                    for r in c.itertuples(index=False):
                        conn_rows.append({"train": train_name, "test": tname, "model": mname,
                                          "seed": seed, **r._asdict()})
        del models

    res = pd.DataFrame(rows)
    res["rate"] = (res["flagged"] / res["flows"]).round(6)
    res.to_csv(args.out / "per_label_by_seed.csv", index=False)
    ov = []
    for (tr, te, m, s), g in res.groupby(["train", "test", "model", "seed"]):
        ov.append({"train": tr, "test": te, "model": m, "seed": s, **overall(g)})
    ov = pd.DataFrame(ov)
    ov.to_csv(args.out / "overall_by_seed.csv", index=False)
    summ = (ov.groupby(["test", "model"])[["mcc", "recall", "precision", "fpr"]]
            .agg(["mean", "std"]).round(4))
    summ.to_csv(args.out / "overall_summary.csv")
    pd.set_option("display.width", 250)
    print("\n=== Overall (BENIGN vs non-attempted attacks; mean and std over seeds) ===")
    print(summ.to_string())
    for te, g in res.groupby("test"):
        tab = (g.groupby(["Label", "model"])["rate"].mean().unstack("model").round(4))
        tab.insert(0, "flows", g.groupby("Label")["flows"].first())
        tab = tab.sort_values("flows", ascending=False)
        tab.to_csv(args.out / f"per_label_{te.replace(' ', '_').replace('(', '').replace(')', '')}.csv")
        print(f"\n=== Share of flows flagged as attack, test = {te} (BENIGN row = false-positive rate) ===")
        print(tab.to_string())
    if conn_rows:
        cr = pd.DataFrame(conn_rows)
        cr.to_csv(args.out / "connections_by_seed.csv", index=False)
        tot = (cr.groupby(["test", "day", "Label", "model"])
               .agg(connections=("connections", "first"), detected=("detected", "mean")).reset_index())
        tot["rate"] = (tot["detected"] / tot["connections"]).round(4)
        tot.to_csv(args.out / "connections_summary.csv", index=False)
        for (te, day), g in tot.groupby(["test", "day"]):
            t = g.pivot(index="Label", columns="model", values="rate")
            t.insert(0, "connections", g.groupby("Label")["connections"].first())
            print(f"\n=== Connections with >= 1 flagged flow, test = {te}, day = {day} (mean over seeds) ===")
            print(t.sort_values("connections", ascending=False).to_string())
    (args.out / "config.json").write_text(json.dumps(
        {"train": args.train, "tests": args.test, "seeds": args.seeds, "benign_cap": args.benign_cap,
         "attack_cap": args.attack_cap, "within": args.within,
         "common_features": args.common_features, "features": feats}, indent=1))
    print("\nCROSS_DONE")


if __name__ == "__main__":
    main()
