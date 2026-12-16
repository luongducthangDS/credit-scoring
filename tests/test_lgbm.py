import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lgbm import fit_lgbm, shap_top  # noqa: E402


def _df(n, seed):
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    cat = r.choice(["a", "b", "c"], n)
    y = (x + r.normal(size=n) * 0.5 > 0.8).astype(int)
    return pd.DataFrame({"x": x, "noise": r.normal(size=n), "cat": cat, "TARGET": y})


def test_fit_and_shap():
    tr, va = _df(2000, 1), _df(800, 2)
    va.loc[0, "cat"] = "unseen"  # category lạ ở valid không được làm vỡ
    cfgs = [{"num_leaves": 7, "min_child_samples": 20}, {"num_leaves": 15, "min_child_samples": 20}]
    m, best, runs, Xv = fit_lgbm(tr, va, ["x", "noise", "cat"], cfgs, rounds=100, patience=10)
    assert len(runs) == 2 and best["valid"]["auc"] > 0.9
    top = shap_top(m, Xv, k=2)
    assert top["feature"].iloc[0] == "x" and len(top) == 2
