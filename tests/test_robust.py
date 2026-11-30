"""Test for robust.py on small synthetic datasets. Run: PYTHONPATH=src python tests/test_robust.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from test_crossds import make  # noqa: E402
from test_mitigate import add_artefact  # noqa: E402

from crossids import robust  # noqa: E402


def test_histogram_metrics():
    rng = np.random.default_rng(0)
    y = rng.random(20000) < 0.1
    s = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    b = robust.to_bins(s)
    hb = np.bincount(b[~y], minlength=robust.NB); ha = np.bincount(b[y], minlength=robust.NB)
    m = robust.metrics(hb, ha)
    assert abs(m["mcc"] - matthews_corrcoef(y, s > 0.5)) < 1e-9, m
    assert abs(m["roc_auc"] - roc_auc_score(y, s)) < 2e-3, (m["roc_auc"], roc_auc_score(y, s))
    assert abs(m["pr_auc"] - average_precision_score(y, s)) < 5e-3, (m["pr_auc"], average_precision_score(y, s))
    # the tuned threshold is at least as good as 0.5 on the same flows
    bb = robust.best_bin(b, y.astype(int))
    assert robust.metrics(hb, ha, bb)["mcc"] >= m["mcc"] - 1e-12
    # a scale shift (scores all pushed down) hurts MCC at 0.5 but not AUC; re-tuning recovers it
    s2 = s * 0.4
    b2 = robust.to_bins(s2)
    hb2 = np.bincount(b2[~y], minlength=robust.NB); ha2 = np.bincount(b2[y], minlength=robust.NB)
    m2 = robust.metrics(hb2, ha2)
    assert m2["mcc"] < 0.1 and abs(m2["roc_auc"] - m["roc_auc"]) < 2e-3, m2
    bb2 = robust.best_bin(b2[:1000], y[:1000].astype(int))
    assert robust.metrics(hb2, ha2, bb2)["mcc"] > m["mcc"] - 0.1
    lo, hi = robust.boot_ci(hb, ha, robust.B05, 100, rng)
    assert lo <= m["mcc"] <= hi and hi - lo < 0.05, (lo, hi, m["mcc"])


def run(tmp: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "crossids.robust",
                           "--train", f"a={tmp / 'a'}", "--test", f"b={tmp / 'b'}", "--out", str(tmp / "out"),
                           "--seeds", "1", "2", "3", "4", "5", "--curve", "60", "300", "--curve-seeds", "1",
                           "--temporal-n", "300", "--benign-cap", "3000", "--attack-cap", "800", "--jobs", "2",
                           "--models", "xgboost", "lightgbm", "--pool-frac", "0.3", "--boot", "50", *extra],
                          capture_output=True, text=True)


def test_robust():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make(tmp / "a", 4000, 0.0, 1)
        days = ("zeta", "alpha", "mid", "omega")                  # names NOT in time order
        make(tmp / "b", 1500, -4.0, 2, days=days)                 # DoS signal much weaker in b
        for k, d in enumerate(days):                              # time order: zeta, alpha, mid, omega
            f = tmp / "b" / f"{d}.parquet"
            df = pd.read_parquet(f)
            df["Timestamp"] = pd.Timestamp("2018-02-14") + pd.Timedelta(days=k)
            df.to_parquet(f, index=False)
        add_artefact(tmp / "a", 0.0)                              # CWR flags every attack in a ...
        add_artefact(tmp / "b", 1.0)                              # ... and is 1 for every flow in b
        r = run(tmp)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        out = tmp / "out"
        dj = json.loads((out / "days.json").read_text())
        assert dj["order"] == list(days) and dj["early_label_days"] == ["zeta", "alpha"], dj
        ov = pd.read_csv(out / "overall_by_seed.csv")
        conds = set(ov["condition"])
        want = {"source", "no_cwr_ece", "fewshot_300", "target_300", "fewshot_t300", "target_t300",
                "fewshot_60", "target_60", "source_thr_60", "source_thr_300", "source_thr_t300"}
        assert conds == want, conds ^ want
        # 6 per seed x 5 seeds + 2 curve runs for seed 1
        assert len(list((out / "runs").glob("*_seed*.parquet"))) == 32
        # temporal conditions are only evaluated on the late days; the others on both
        assert set(ov[ov.condition == "fewshot_t300"]["eval_days"]) == {"late"}
        assert set(ov[ov.condition == "source"]["eval_days"]) == {"all", "late"}
        # every condition is scored on the same flows
        n = ov.assign(n=ov[["tp", "fp", "fn", "tn"]].sum(axis=1)).groupby("eval_days")["n"].nunique()
        assert (n == 1).all(), n
        s = pd.read_csv(out / "summary.csv")
        g = s[s.eval_days == "all"].groupby("condition")["mcc_mean"].mean()
        assert g["fewshot_300"] > g["source"] + 0.2, g
        assert g["no_cwr_ece"] > g["source"] + 0.2, g
        assert g["source_thr_300"] >= g["source"] - 0.05, g
        s5 = s[s.seeds == 5]
        assert len(s5) and (s5["mcc_ci_lo"] <= s5["mcc_mean"] + 1e-4).all() and (s5["mcc_mean"] <= s5["mcc_ci_hi"] + 1e-4).all()
        assert s[s.seeds == 1]["mcc_ci_lo"].isna().all()
        t = pd.read_csv(out / "paired_tests.csv")
        row = t[(t.comparison == "fewshot_300 - source") & (t.metric == "mcc") & (t.model == "pooled")].iloc[0]
        assert row.n_pairs == 10 and row.mean_diff > 0.2 and row.wilcoxon_p < 0.01, row
        lc = pd.read_csv(out / "learning_curve.csv")
        assert set(lc["budget"]) == {60, 300} and set(lc["kind"]) == {"fewshot", "target", "source_thr"}
        pl = pd.read_csv(out / "per_label_by_seed.csv")
        assert "DoS Hulk" in set(pl["Label"]) and pl["rate"].between(0, 1).all()
        # resume: nothing recomputed
        r2 = run(tmp)
        assert r2.returncode == 0 and "32 runs already done, 0 to do" in r2.stdout, r2.stdout[-1500:]
        (out / "runs" / "target_60_seed1.parquet").unlink()
        r3 = run(tmp)
        assert "31 runs already done, 1 to do" in r3.stdout, r3.stdout[-1500:]


def test_features_like_and_conditions():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make(tmp / "a", 3000, 0.0, 1)
        make(tmp / "b", 1200, -1.0, 2)
        make(tmp / "c", 300, 0.0, 3)
        drop = robust.feature_names(tmp / "a")[-1]                # a third dataset without one feature
        for f in (tmp / "c").glob("*.parquet"):
            pd.read_parquet(f).drop(columns=[drop]).to_parquet(f, index=False)
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "crossids.robust",
                            "--train", f"a={tmp / 'a'}", "--test", f"b={tmp / 'b'}", "--out", str(tmp / "out"),
                            "--seeds", "1", "2", "--curve", "200", "--temporal-n", "100", "--benign-cap", "2000",
                            "--attack-cap", "500", "--jobs", "2", "--models", "lightgbm", "--pool-frac", "0.3",
                            "--boot", "20", "--features-like", str(tmp / "c"), "--conditions", "source", "fewshot_200"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        out = tmp / "out"
        cfg = json.loads((out / "cache_config.json").read_text())
        assert drop not in cfg["features"] and len(cfg["features"]) == len(robust.feature_names(tmp / "a")) - 1
        runs = sorted(p.name for p in (out / "runs").glob("*_seed*.parquet"))
        assert runs == ["fewshot_200_seed1.parquet", "fewshot_200_seed2.parquet",
                        "source_seed1.parquet", "source_seed2.parquet"], runs
        conds = set(pd.read_csv(out / "overall_by_seed.csv")["condition"])
        assert conds == {"source", "fewshot_200", "source_thr_200", "source_thr_t100"}, conds


if __name__ == "__main__":
    test_histogram_metrics()
    test_robust()
    test_features_like_and_conditions()
    print("test_robust passed")
