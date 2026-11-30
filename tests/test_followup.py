"""Tests for within.py and followup.py on small synthetic datasets.
Run: PYTHONPATH=src python tests/test_followup.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from test_crossds import make  # noqa: E402

from crossids import followup, within  # noqa: E402


def test_helpers():
    assert followup.cut_points(5, [0.25, 0.5, 0.75]) == [1, 3, 4]
    assert followup.cut_points(10, [0.25, 0.5, 0.75]) == [3, 5, 8]
    assert followup.cut_points(2, [0.25, 0.75]) == [1]
    lab = np.array(["BENIGN"] * 50 + ["DoS"] * 30 + ["Scan"] * 20)
    rng = np.random.default_rng(0)
    like = np.r_[np.arange(10), np.arange(50, 55)]                 # 10 benign + 5 DoS
    cm = followup.class_matched(lab, np.arange(100), like, rng)
    assert sorted(pd.Series(lab[cm]).value_counts().items()) == [("BENIGN", 10), ("DoS", 5)]
    hb = np.zeros(10, int); ha = np.zeros(10, int)
    hb[:9] = 100; hb[9] = 1; ha[9] = 50; ha[5] = 50                 # bins high = more attack-like
    assert within.tpr_at_fpr(hb, ha, 0.0012) == 0.5                  # 1/901 FPR -> half the attacks
    assert within.tpr_at_fpr(hb, ha, 0.0) == 0.0


def times(d: Path, start: str):
    for k, f in enumerate(sorted(d.glob("*.parquet"))):
        df = pd.read_parquet(f)
        df["Timestamp"] = pd.Timestamp(start) + pd.Timedelta(days=k)
        df.to_parquet(f, index=False)


def test_within():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make(tmp / "a", 4000, 0.0, 1)
        make(tmp / "b", 3000, -4.0, 2)
        args = [sys.executable, "-W", "ignore", "-m", "crossids.within", "--data", f"a={tmp / 'a'}",
                "--cross", f"b={tmp / 'b'}", "--out", str(tmp / "w"), "--seeds", "1", "2", "3", "4", "5",
                "--benign-cap", "3000", "--attack-cap", "800", "--jobs", "2", "--models", "xgboost", "lightgbm",
                "--boot", "20"]
        r = subprocess.run(args, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        out = tmp / "w"
        # connection-disjoint test: no connection on both sides; the two test splits differ
        from crossids.mitigate import hash_unit
        import pyarrow.parquet as pq
        for f in (tmp / "a").glob("*.parquet"):
            u = hash_unit(pq.read_table(f))
            n_test = pq.read_table(out / "cache" / "conn" / f"test_{f.stem}.parquet").num_rows
            assert n_test == int((u >= 0.7).sum()) and n_test % 2 == 0
            n_flow = pq.read_table(out / "cache" / "flow" / f"test_{f.stem}.parquet").num_rows
            assert 0.2 * 4000 < n_flow < 0.4 * 4000
        ov = pd.read_csv(out / "overall_by_seed.csv")
        assert set(ov.condition) == {"within_conn", "within_flow", "cross_b"}
        w = ov[ov.condition == "within_conn"]["mcc"].mean()
        x = ov[ov.condition == "cross_b"]["mcc"].mean()
        assert w > 0.9 and x < w - 0.1, (w, x)
        # within and cross scored on the same flows
        n = ov.assign(nf=ov.tp + ov.fp + ov.fn + ov.tn).groupby("condition")["nf"].first()
        assert n["within_conn"] == n["cross_b"], n
        t = pd.read_csv(out / "paired_tests.csv")
        assert {"within_flow - within_conn", "within_conn - cross_b"} <= set(t.comparison)
        r2 = subprocess.run(args, capture_output=True, text=True)
        assert "15 runs already done, 0 to do" in r2.stdout, r2.stdout[-1500:]


def test_followup():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make(tmp / "a", 4000, 0.0, 1)
        days = ("d1", "d2", "d3", "d4")
        make(tmp / "b", 1500, -4.0, 2, days=days)
        times(tmp / "b", "2018-02-14")
        args = [sys.executable, "-W", "ignore", "-m", "crossids.followup", "--train", f"a={tmp / 'a'}",
                "--test", f"b={tmp / 'b'}", "--out", str(tmp / "f"), "--seeds", "1", "2", "3", "4", "5",
                "--n", "300", "--cuts", "0.25", "0.5", "--benign-cap", "3000", "--attack-cap", "800",
                "--jobs", "2", "--models", "xgboost", "lightgbm", "--pool-frac", "0.3", "--boot", "20"]
        r = subprocess.run(args, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        out = tmp / "f"
        dj = json.loads((out / "days.json").read_text())
        assert list(dj["cuts"]) == ["1", "2"] and dj["cuts"]["1"]["late"] == ["d2", "d3", "d4"]
        ov = pd.read_csv(out / "overall_by_seed.csv")
        conds = set(ov.condition)
        assert {"source", "selftrain", "fewshot_rand", "fewshot_c1", "target_c1", "fewshot_cm1",
                "source_thr_c2", "source_thr_rand"} <= conds, conds
        assert set(ov[ov.condition == "fewshot_c1"].eval_days) == {"late_c1"}
        assert set(ov[ov.condition == "source"].eval_days) == {"all", "late_c1", "late_c2"}
        # class-matched draw has the same class counts as the early-day draw
        comp = pd.read_csv(out / "draw_composition.csv")
        a = comp[(comp.seed == 1) & (comp.draw == "c1")].set_index("Label")["n"].sort_index()
        b = comp[(comp.seed == 1) & (comp.draw == "cm1")].set_index("Label")["n"].sort_index()
        assert a.equals(b) and a.sum() == 300, (a, b)
        st = pd.read_csv(out / "runs" / "selftrain_pseudo_seed1.csv")
        assert (st.pseudo_attack + st.pseudo_benign + st.unused == st.pool).all()
        s = ov[(ov.eval_days == "late_c1")].groupby("condition")["mcc"].mean()
        assert s.between(-1, 1).all() and s["source"] > 0.2, s
        t = pd.read_csv(out / "paired_tests.csv")
        assert "fewshot_c1 - fewshot_cm1" in set(t.comparison)
        r2 = subprocess.run(args, capture_output=True, text=True)
        assert "45 runs already done, 0 to do" in r2.stdout, r2.stdout[-1500:]
        (out / "runs" / "selftrain_seed2.parquet").unlink()
        r3 = subprocess.run(args, capture_output=True, text=True)
        assert r3.returncode == 0 and "44 runs already done, 1 to do" in r3.stdout, r3.stdout[-1500:]


if __name__ == "__main__":
    test_helpers()
    test_within()
    test_followup()
    print("test_followup passed")
