"""Why do detectors fail across datasets? Compare the same attack in two datasets.

For each pair of corresponding labels (e.g. "DoS Hulk" in CIC-IDS2017 and in
CSE-CIC-IDS2018) a sample of up to --cap flows is drawn from each dataset and compared:

* per feature: two-sample Kolmogorov-Smirnov statistic, medians, and the share of
  dataset-B flows that fall inside dataset A's 1st-99th percentile range;
* as a whole: a "domain classifier" (random forest) that tries to tell the two
  datasets' flows of that label apart. AUC near 0.5 = indistinguishable; near 1.0 = the
  same attack looks completely different in the two datasets. Its most important
  features say where the difference lies.

Usage:
    python -m crossids.shift --a cic2017=/data/crossids/flows/cic2017_improved \
        --b cse2018=/data/crossids/flows/cse2018_improved --out /data/crossids/results/shift
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from crossids.baseline import LABEL_COL
from crossids.crossds import BATCH, feature_names, parquet_files, parse, to_matrix

DEFAULT_PAIRS = [
    ("BENIGN", "BENIGN"), ("DoS Hulk", "DoS Hulk"), ("DoS GoldenEye", "DoS GoldenEye"),
    ("DoS Slowloris", "DoS Slowloris"), ("DDoS", "DDoS-LOIC-HTTP"),
    ("SSH-Patator", "SSH-BruteForce"), ("Botnet", "Botnet Ares"),
    ("Portscan", "Infiltration - NMAP Portscan"),
    ("Web Attack - Brute Force", "Web Attack - Brute Force"), ("Web Attack - XSS", "Web Attack - XSS"),
]


def sample_labels(d: Path, feats: list[str], labels: set[str], cap: int,
                  seed: int) -> dict[str, np.ndarray]:
    counts = pd.read_csv(d / "label_counts.csv").groupby("Label")["flows"].sum()
    frac = {l: min(1.0, cap / int(counts[l])) for l in labels if l in counts.index}
    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {l: [] for l in frac}
    for f in parquet_files(d):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=BATCH, columns=feats + [LABEL_COL]):
            lab = pd.Series(batch.column(LABEL_COL).to_numpy(zero_copy_only=False)).astype(str)
            p = lab.map(frac).fillna(0.0).to_numpy()
            keep = rng.random(len(lab)) < p
            if not keep.any():
                continue
            tbl = pa.Table.from_batches([batch]).filter(pa.array(keep))
            X = to_matrix(tbl, feats)
            kl = lab[keep].to_numpy()
            for l in np.unique(kl):
                parts[l].append(X[kl == l])
    return {l: np.vstack(v)[:cap] for l, v in parts.items() if v}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cap", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--pair", action="append", default=[], help="'labelA|labelB'; default: built-in list")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (na, da), (nb, db) = parse(args.a), parse(args.b)
    pairs = [tuple(p.split("|", 1)) for p in args.pair] or DEFAULT_PAIRS
    feats = feature_names(da)
    sa = sample_labels(da, feats, {p[0] for p in pairs}, args.cap, args.seed)
    sb = sample_labels(db, feats, {p[1] for p in pairs}, args.cap, args.seed)

    feat_rows, dom_rows = [], []
    for la, lb in pairs:
        if la not in sa or lb not in sb:
            print(f"skipped {la} | {lb}: label missing in one dataset")
            continue
        A, B = sa[la], sb[lb]
        lo, hi = np.percentile(A, 1, axis=0), np.percentile(A, 99, axis=0)
        for j, f in enumerate(feats):
            ks = ks_2samp(A[:, j], B[:, j]).statistic
            inside = float(np.mean((B[:, j] >= lo[j]) & (B[:, j] <= hi[j])))
            feat_rows.append({"label_a": la, "label_b": lb, "feature": f, "ks": round(float(ks), 4),
                              f"median_{na}": float(np.median(A[:, j])),
                              f"median_{nb}": float(np.median(B[:, j])),
                              f"share_{nb}_inside_{na}_p1_p99": round(inside, 4)})
        n = min(len(A), len(B))
        X = np.vstack([A[:n], B[:n]])
        y = np.r_[np.zeros(n), np.ones(n)]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=args.seed, stratify=y)
        rf = RandomForestClassifier(n_estimators=100, n_jobs=args.jobs, random_state=args.seed,
                                    min_samples_leaf=2).fit(Xtr, ytr)
        auc = roc_auc_score(yte, rf.predict_proba(Xte)[:, 1])
        top = np.argsort(rf.feature_importances_)[::-1][:5]
        dom_rows.append({"label_a": la, "label_b": lb, f"n_{na}": len(A), f"n_{nb}": len(B),
                         "domain_auc": round(float(auc), 4),
                         "top_features": "; ".join(f"{feats[i]} ({rf.feature_importances_[i]:.2f})" for i in top)})

    fr = pd.DataFrame(feat_rows)
    fr.to_csv(args.out / "feature_shift.csv", index=False)
    dm = pd.DataFrame(dom_rows)
    dm.to_csv(args.out / "domain_classifier.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 140)
    print(f"\n=== Can a classifier tell {na} from {nb} flows of the same label? (AUC 0.5 = no, 1.0 = always) ===")
    print(dm.to_string(index=False))
    print("\n=== Five most shifted features per pair (KS statistic) ===")
    for (la, lb), g in fr.groupby(["label_a", "label_b"], sort=False):
        print(f"\n{la}  |  {lb}")
        print(g.sort_values("ks", ascending=False).head(5).drop(columns=["label_a", "label_b"])
              .to_string(index=False))
    print("\nSHIFT_DONE")


if __name__ == "__main__":
    main()
