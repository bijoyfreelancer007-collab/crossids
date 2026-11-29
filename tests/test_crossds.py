"""Test for crossds.py on two small synthetic datasets. Run: PYTHONPATH=src python tests/test_crossds.py"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

FEATS = ["Flow Duration", "Total Fwd Packet", "Flow Bytes/s"]


def make(d: Path, n: int, shift: float, seed: int, days=("monday", "wednesday")):
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    counts = []
    for k, day in enumerate(days):
        lab = rng.choice(["BENIGN", "DoS Hulk", "Portscan", "DoS Hulk - Attempted"], size=n,
                         p=[0.7, 0.2, 0.08, 0.02])
        lab[1::2] = lab[0::2][: len(lab[1::2])]   # both flows of a connection carry one label
        X = rng.normal(size=(n, 3))
        X[lab == "DoS Hulk", 0] += 5 + shift
        X[lab == "Portscan", 1] += 5           # same signal in both datasets
        X[::97, 2] = np.inf
        df = pd.DataFrame(X, columns=FEATS)
        df["id"] = np.arange(n) + k * n
        # flows i and i+1 of a pair share one connection (reversed direction for the second)
        pair = np.arange(n) // 2
        df["Src IP"] = np.where(np.arange(n) % 2 == 0, "172.16.0.1", "192.168.10.50")
        df["Dst IP"] = np.where(np.arange(n) % 2 == 0, "192.168.10.50", "172.16.0.1")
        df["Src Port"] = np.where(np.arange(n) % 2 == 0, 10000 + pair, 80)
        df["Dst Port"] = np.where(np.arange(n) % 2 == 0, 80, 10000 + pair)
        df["Protocol"] = 6
        df["Timestamp"] = pd.Timestamp("2017-07-05")
        df["Flow ID"] = "x"
        df["Label"] = pd.array(lab, dtype="string")
        df["Attempted Category"] = -1
        df.to_parquet(d / f"{day}.parquet", index=False)
        counts.append(df.groupby(["Label", "Attempted Category"]).size().rename("flows").reset_index())
    pd.concat(counts).groupby(["Label", "Attempted Category"], as_index=False)["flows"].sum() \
        .to_csv(d / "label_counts.csv", index=False)


def test_crossds():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make(tmp / "a", 4000, 0.0, 1)
        make(tmp / "b", 3000, -4.0, 2)      # DoS signal much weaker in b -> cross-dataset drop
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "crossids.crossds",
                            "--train", f"a={tmp / 'a'}", "--test", f"b={tmp / 'b'}", "--save-flows", "b",
                            "--within", "--out", str(tmp / "out"), "--seeds", "1", "2",
                            "--benign-cap", "3000", "--attack-cap", "800", "--jobs", "2"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        res = pd.read_csv(tmp / "out" / "per_label_by_seed.csv")
        w = res[res["test"] == "a (within)"].groupby("Label")["rate"].mean()
        x = res[res["test"] == "b"].groupby("Label")["rate"].mean()
        assert w["DoS Hulk"] > 0.95 and w["BENIGN"] < 0.05, w
        assert x["Portscan"] > 0.95, x
        assert x["DoS Hulk"] < w["DoS Hulk"] - 0.3, (x, w)    # the shifted class drops
        assert "DoS Hulk - Attempted" in set(res[res["test"] == "b"]["Label"])
        assert "DoS Hulk - Attempted" not in set(res[res["test"] == "a (within)"]["Label"])
        # every test flow scored, none dropped
        assert int(res[(res["test"] == "b") & (res["model"] == "xgboost") & (res["seed"] == 1)]["flows"].sum()) == 6000
        sample = pd.read_csv(tmp / "out" / "train_sample_seed1.csv", index_col=0)
        assert int(sample.loc["DoS Hulk - Attempted", "sampled"]) == 0
        assert 2000 < int(sample.loc["BENIGN", "sampled"]) <= 3300
        # connections: 3,000 per day (pairs of flows), labels per connection
        con = pd.read_csv(tmp / "out" / "connections_by_seed.csv")
        one = con[(con["model"] == "xgboost") & (con["seed"] == 1)]
        assert int(one["connections"].sum()) == 3000
        flows = pd.read_parquet(tmp / "out" / "flows_b_seed1.parquet")
        assert len(flows) == 6000 and {"pred_xgboost", "pred_lightgbm", "pred_random_forest"} <= set(flows)
        ov = pd.read_csv(tmp / "out" / "overall_by_seed.csv")
        assert set(ov["test"]) == {"a (within)", "b"}


if __name__ == "__main__":
    test_crossds()
    print("test_crossds passed")
