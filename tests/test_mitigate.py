"""Test for mitigate.py on two small synthetic datasets. Run: PYTHONPATH=src python tests/test_mitigate.py"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from test_crossds import make  # noqa: E402


def add_artefact(d: Path, value: float) -> None:
    """Add a 'CWR Flag Count' column that is constant per dataset and leaks the label in a only."""
    for f in sorted(d.glob("*.parquet")):
        df = pd.read_parquet(f)
        atk = (df["Label"] != "BENIGN").to_numpy()
        df["CWR Flag Count"] = np.where(atk, 1.0, 0.0) if value == 0 else value
        df.to_parquet(f, index=False)


def run(tmp: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "crossids.mitigate",
                           "--train", f"a={tmp / 'a'}", "--test", f"b={tmp / 'b'}", "--out", str(tmp / "out"),
                           "--seeds", "1", "2", "--benign-cap", "3000", "--attack-cap", "800", "--jobs", "2",
                           "--models", "xgboost", "lightgbm", "--fewshot", "300", "--pool-frac", "0.2",
                           "--ks-max", "0.5", "--ks-min-keep", "1", "--natural-cap", "3000", *extra],
                          capture_output=True, text=True)


def test_mitigate():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make(tmp / "a", 4000, 0.0, 1)
        make(tmp / "b", 3000, -4.0, 2)           # DoS signal much weaker in b
        add_artefact(tmp / "a", 0.0)             # in a, CWR flags every attack ...
        add_artefact(tmp / "b", 1.0)             # ... in b it is 1 for every flow (KS = 1)
        r = run(tmp)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
        out = tmp / "out"
        ov = pd.read_csv(out / "overall_by_seed.csv")
        variants = {"all", "no_cwr_ece", "no_stack", "no_timing", "ks_select", "quantile", "combined", "fewshot_300"}
        assert set(ov["variant"]) == variants, set(ov["variant"])
        # all variants scored on the same test flows; test and pool disjoint and together = all flows
        tot = ov.assign(n=ov[["tp", "fp", "fn", "tn"]].sum(axis=1)).groupby("variant")["n"].nunique()
        assert (tot == 1).all(), tot
        pl = pd.read_csv(out / "per_label_by_seed.csv")
        n_test = int(pl[(pl["variant"] == "all") & (pl["model"] == "xgboost") & (pl["seed"] == 1)]["flows"].sum())
        n_pool_conn = sum(pd.read_parquet(p).shape[0] for p in (out / "cache").glob("pool_*.parquet"))
        assert n_test + n_pool_conn == 6000, (n_test, n_pool_conn)       # pool-cap not binding here
        assert 0.1 * 6000 < n_pool_conn < 0.3 * 6000, n_pool_conn
        # the artefact is found without labels and its removal helps
        ks = pd.read_csv(out / "ks_unlabelled.csv")
        assert ks.iloc[0]["feature"] == "CWR Flag Count" and ks.iloc[0]["ks"] > 0.6, ks
        spec = __import__("json").loads((out / "variants.json").read_text())
        assert "CWR Flag Count" in spec["ks_select"]["dropped"]
        assert "CWR Flag Count" in spec["no_cwr_ece"]["dropped"] and len(spec["all"]["dropped"]) == 0
        assert "Flow Duration" in spec["no_timing"]["dropped"] and "Flow Bytes/s" in spec["no_timing"]["dropped"]
        m = ov.groupby("variant")["mcc"].mean()
        assert m["no_cwr_ece"] > m["all"] + 0.2, m
        assert m["fewshot_300"] > m["all"] + 0.2, m
        gain = pd.read_csv(out / "gain_vs_all.csv")
        assert abs(gain[gain["variant"] == "all"]["mean"]).max() < 1e-9
        # rerun: everything is resumed, nothing recomputed
        r2 = run(tmp)
        assert r2.returncode == 0, r2.stderr[-1500:]
        assert "16 runs already done, 0 to do" in r2.stdout and "cached" in r2.stdout, r2.stdout[-1500:]
        # a removed run is redone; changed settings wipe the runs but keep the cache
        (out / "runs" / "quantile_seed2.csv").unlink()
        r3 = run(tmp, "--variants", "all", "quantile")
        assert "3 runs already done, 1 to do" in r3.stdout, r3.stdout[-1500:]
        assert set(pd.read_csv(out / "overall_by_seed.csv")["variant"]) == {"all", "quantile"}
        r4 = run(tmp, "--ks-max", "0.4")
        assert "deleting stale" in r4.stdout and "0 runs already done" in r4.stdout, r4.stdout[-1500:]
        assert "target monday: cached" in r4.stdout


if __name__ == "__main__":
    test_mitigate()
    print("test_mitigate passed")
