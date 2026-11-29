"""Test for adapt.py on small synthetic datasets. Run: PYTHONPATH=src python tests/test_adapt.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from test_crossds import make  # noqa: E402
from test_mitigate import add_artefact  # noqa: E402

from crossids import adapt, robust  # noqa: E402


def test_bbse():
    rng = np.random.default_rng(0)
    def draw(n, q):                       # same class-conditional score distributions, different prior
        y = (rng.random(n) < q).astype(int)
        s = 1 / (1 + np.exp(-rng.normal(np.where(y == 1, 2.0, -2.0), 1.5)))
        return robust.to_bins(s), y
    vb, vy = draw(50000, 0.4)
    pb, py = draw(50000, 0.05)
    r = adapt.bbse_shift(vb, vy, pb, float(py.mean()))
    assert abs(r["q_hat"] - py.mean()) < 0.01, r
    assert r["shift_bbse"] < 0 and abs(r["shift_bbse"] - r["shift_oracle"]) < 0.3, r
    # the shifted threshold beats 0.5 on the low-prior target
    hb = np.bincount(pb[py == 0], minlength=robust.NB); ha = np.bincount(pb[py == 1], minlength=robust.NB)
    assert robust.metrics(hb, ha, adapt.bin_for_shift(r["shift_bbse"]))["mcc"] > robust.metrics(hb, ha)["mcc"]
    assert adapt.bin_for_shift(0.0) == robust.B05


def test_weights():
    rng = np.random.default_rng(1)
    Xs = rng.normal(size=(6000, 3)); Xt = rng.normal(size=(3000, 3)); Xt[:, 0] += 1.0
    ys = (rng.random(6000) < 0.3).astype(int)
    w, d = adapt.domain_weights(Xs, Xt, ys, 1, 2)
    assert 0.6 < d["domain_auc"] < 0.9 and 0 < d["ess_frac"] < 1, d
    assert abs(w[ys == 1].mean() - 1) < 1e-9 and abs(w[ys == 0].mean() - 1) < 1e-9
    assert np.corrcoef(Xs[:, 0], np.log(w))[0, 1] > 0.5        # rows that look like the target weigh more


def run(tmp: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "crossids.adapt",
                           "--train", f"a={tmp / 'a'}", "--test", f"b={tmp / 'b'}", "--out", str(tmp / "out"),
                           "--seeds", "1", "2", "3", "--benign-cap", "3000", "--attack-cap", "800", "--jobs", "2",
                           "--models", "xgboost", "lightgbm", "--pool-frac", "0.3", "--boot", "50",
                           "--natural-cap", "3000", "--ks-min-keep", "1", *extra], capture_output=True, text=True)


def test_adapt():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make(tmp / "a", 4000, 0.0, 1)
        make(tmp / "b", 1500, -4.0, 2)
        add_artefact(tmp / "a", 0.0); add_artefact(tmp / "b", 1.0)
        r = run(tmp)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        out = tmp / "out"
        ov = pd.read_csv(out / "overall_by_seed.csv")
        want = {"source", "ks_0.1", "ks_0.2", "zscore", "iw", "src80", "bbse", "prior_oracle"}
        assert set(ov.condition) == want, set(ov.condition) ^ want
        assert len(ov) == len(want) * 3 * 2
        n = ov.assign(n=ov[["tp", "fp", "fn", "tn"]].sum(axis=1))["n"].nunique()
        assert n == 1                                         # same test flows for every condition
        cj = json.loads((out / "conditions.json").read_text())
        assert "CWR Flag Count" in cj["ks_0.1"]["dropped"], cj   # the artefact is maximally shifted
        g = pd.read_csv(out / "summary.csv").groupby("condition")["mcc_mean"].mean()
        assert g["ks_0.1"] > g["source"] + 0.2, g             # dropping it fixes the synthetic case
        d = pd.read_csv(out / "iw_diagnostics.csv")
        assert (d.domain_auc > 0.9).all(), d                  # the artefact separates the domains
        b = pd.read_csv(out / "bbse_estimates.csv")
        assert b.q_hat.between(0, 1).all() and (b.q_true == b.q_true.iloc[0]).all()
        t = pd.read_csv(out / "paired_tests.csv")
        assert {"ks_0.1 - source", "bbse - src80", "prior_oracle - src80"} <= set(t.comparison)
        r2 = run(tmp)
        assert r2.returncode == 0 and "18 runs already done, 0 to do" in r2.stdout, r2.stdout[-1500:]
        # a shared cache with different split settings is refused
        r3 = run(tmp, "--out", str(tmp / "out2"), "--cache", str(out / "cache"), "--test-frac", "0.5")
        assert r3.returncode != 0 and "other split settings" in r3.stdout + r3.stderr, r3.stderr[-800:]
        r4 = run(tmp, "--out", str(tmp / "out2"), "--cache", str(out / "cache"), "--seeds", "1")
        assert r4.returncode == 0 and "target a: cached" not in r4.stdout and "cached" in r4.stdout, r4.stdout[-1500:]


if __name__ == "__main__":
    test_bbse()
    test_weights()
    test_adapt()
    print("test_adapt passed")
