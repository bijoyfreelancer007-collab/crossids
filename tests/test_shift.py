"""Test for shift.py. Run: PYTHONPATH=src python tests/test_shift.py"""
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from test_crossds import make  # noqa: E402


def test_shift():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make(tmp / "a", 4000, 0.0, 1)
        make(tmp / "b", 4000, -4.0, 2)      # 'DoS Hulk' shifted on 'Flow Duration'; BENIGN not
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "crossids.shift", "--a", f"x={tmp / 'a'}",
                            "--b", f"y={tmp / 'b'}", "--out", str(tmp / "o"), "--cap", "2000", "--jobs", "2",
                            "--pair", "BENIGN|BENIGN", "--pair", "DoS Hulk|DoS Hulk", "--pair", "Nope|Nope"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        dm = pd.read_csv(tmp / "o" / "domain_classifier.csv").set_index("label_a")
        assert dm.loc["DoS Hulk", "domain_auc"] > 0.95, dm
        assert dm.loc["BENIGN", "domain_auc"] < 0.65, dm
        assert dm.loc["DoS Hulk", "top_features"].startswith("Flow Duration")
        fs = pd.read_csv(tmp / "o" / "feature_shift.csv")
        top = fs[fs["label_a"] == "DoS Hulk"].sort_values("ks", ascending=False).iloc[0]
        assert top["feature"] == "Flow Duration" and top["ks"] > 0.8
        assert "skipped Nope" in r.stdout


if __name__ == "__main__":
    test_shift()
    print("test_shift passed")
