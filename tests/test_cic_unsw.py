"""Test for prepare_cic_unsw.py and --common-features. Run: PYTHONPATH=src python tests/test_cic_unsw.py"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from test_crossds import make  # noqa: E402


def make_unsw_csv(path: Path, n: int, seed: int) -> None:
    """A small CICFlowMeter_out.csv: original column layout, two capture days, quirks."""
    rng = np.random.default_rng(seed)
    lab = rng.choice(["Benign", "Exploits", "Fuzzers"], size=n, p=[0.8, 0.1, 0.1])
    lab[1::2] = lab[0::2][: len(lab[1::2])]
    X = rng.normal(size=(n, 2))
    X[lab != "Benign", 1] += 5                      # attacks differ on Total Fwd Packet
    pair = np.arange(n) // 2
    first = np.arange(n) % 2 == 0
    df = pd.DataFrame({
        "Flow ID": "x",
        "Src IP": np.where(first, "175.45.176.1", "149.171.126.16"),
        "Src Port": np.where(first, 20000 + pair, 80),
        "Dst IP": np.where(first, "149.171.126.16", "175.45.176.1"),
        "Dst Port": np.where(first, 80, 20000 + pair),
        "Protocol": 6,
        "Timestamp": np.where(np.arange(n) < n // 2, "22/01/2015 07:50:15 AM", "17/02/2015 01:05:09 PM"),
        "Flow Duration": X[:, 0], "Total Fwd Packet": X[:, 1], "Flow Bytes/s": X[:, 0].astype(object),
        "Label": lab,
    })
    df.loc[3, "Flow Bytes/s"] = "Infinity"
    head = ",".join(df.columns)
    with open(path, "w") as fh:
        fh.write(head + "\n")
        half = n // 3
        df.iloc[:half].to_csv(fh, header=False, index=False)
        fh.write(head + "\n")                       # repeated header inside the file
        df.iloc[half:].to_csv(fh, header=False, index=False)


def test_cic_unsw():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_unsw_csv(tmp / "CICFlowMeter_out.csv", 3000, 3)
        out = tmp / "unsw"
        out.mkdir()
        (out / "stale.parquet").write_text("old")   # must be removed, not appended to
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "crossids.prepare_cic_unsw",
                            "--csv", str(tmp / "CICFlowMeter_out.csv"), "--out", str(out)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert sorted(p.name for p in out.glob("*.parquet")) == ["2015-01-22.parquet", "2015-02-17.parquet"]
        assert "unparsed timestamps: 0" in r.stdout, r.stdout[-800:]
        df = pd.concat(pd.read_parquet(p) for p in sorted(out.glob("*.parquet")))
        assert len(df) == 3000 and df["id"].is_unique
        assert set(df["Label"]) == {"BENIGN", "Exploits", "Fuzzers"}
        assert (df["Attempted Category"] == -1).all() and df["Src Port"].dtype == "int64"
        assert np.isinf(df["Flow Bytes/s"]).sum() == 1
        lc = pd.read_csv(out / "label_counts.csv")
        assert int(lc["flows"].sum()) == 3000 and set(lc.columns) == {"Label", "Attempted Category", "flows"}

        # cross-dataset: CIC-style set a has a feature ('Flow Bytes/s' kept; we add 'ICMP Type') unsw lacks
        make(tmp / "a", 4000, 0.0, 1)
        for f in (tmp / "a").glob("*.parquet"):
            d = pd.read_parquet(f)
            d["ICMP Type"] = 0.0
            d.to_parquet(f, index=False)
        base = [sys.executable, "-W", "ignore", "-m", "crossids.crossds", "--train", f"a={tmp / 'a'}",
                "--test", f"unsw={out}", "--out", str(tmp / "x"), "--seeds", "1", "--benign-cap", "2000",
                "--attack-cap", "500", "--jobs", "2"]
        r = subprocess.run(base, capture_output=True, text=True)
        assert r.returncode != 0 and "lacks features" in (r.stdout + r.stderr)
        r = subprocess.run(base + ["--common-features"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "left out: ['ICMP Type']" in r.stdout, r.stdout[:800]
        ov = pd.read_csv(tmp / "x" / "overall_by_seed.csv")
        assert set(ov["test"]) == {"unsw"}
        pl = pd.read_csv(tmp / "x" / "per_label_by_seed.csv")
        assert int(pl[pl["model"] == "xgboost"]["flows"].sum()) == 3000


if __name__ == "__main__":
    test_cic_unsw()
    print("test_cic_unsw passed")
