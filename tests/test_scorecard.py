import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("scorecard", ROOT / "scripts" / "scorecard.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)


def synth(n=6000, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    cat = r.choice(["a", "b", "c"], n)
    noise = r.normal(size=n)
    p = 1 / (1 + np.exp(-(-2.5 + 0.5 * x + 0.8 * (cat == "a"))))
    X = pd.DataFrame({"x": x, "x_dup": x * 2 + r.normal(scale=0.01, size=n), "cat": cat, "noise": noise})
    X.loc[r.random(n) < 0.1, "x"] = np.nan
    return X, pd.Series((r.random(n) < p).astype(int))


def test_woe_sign_and_iv():
    X, y = synth()
    kind, s = sc.make_bins(X["x"], y)
    t, iv = sc.woe_table(sc.assign(X["x"], kind, s), y)
    assert iv > 0.1
    assert t.loc[t.index != sc.MISSING, "woe"].iloc[0] > t.loc[t.index != sc.MISSING, "woe"].iloc[-1]  # x lớn -> nhiều bad -> WoE thấp


def test_scorecard_filters_and_scores():
    X, y = synth()
    m = sc.fit_scorecard(X, y, list(X.columns))
    assert "noise" not in m["sel"] and not {"x", "x_dup"} <= set(m["sel"])  # IV thấp & tương quan bị loại
    Xv, yv = synth(seed=1)
    s = sc.score(m, Xv)
    assert sc.metrics(yv, s)["auc"] > 0.65
    # tổng điểm theo bảng điểm == score()
    pt = sc.points_table(m)
    assert set(pt["feature"]) == set(m["sel"])
    # điểm của một dòng == tổng điểm các bin của nó trong bảng điểm
    row = Xv.iloc[[0]]
    tot = 0.0
    for c in m["sel"]:
        kind, sp = m["spec"][c]
        b = sc.assign(row[c], kind, sp).iloc[0]
        label = b
        if kind == "num" and b != sc.MISSING:
            i = int(b)
            label = f"({'-inf' if i == 0 else round(float(sp[i-1]), 4)}, {'+inf' if i == len(sp) else round(float(sp[i]), 4)}]"
        tot += pt[(pt.feature == c) & (pt.bin.astype(str) == str(label))]["points"].iloc[0]
    assert abs(tot - s[0]) < 0.1 * len(m["sel"])  # làm tròn 2 chữ số mỗi bin


def test_ks_perfect():
    assert sc.ks_stat(pd.Series([0, 0, 1, 1]), pd.Series([4, 3, 2, 1])) == 1.0
