import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cutoff import approval_curve, plot, table  # noqa: E402


def _data():
    r = np.random.default_rng(0)
    s = r.normal(size=10000)
    y = (r.random(10000) < 1 / (1 + np.exp(2 * s + 2))).astype(int)
    return y, s


def test_table_exact_on_small_case():
    y = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1])
    s = np.arange(10, dtype=float)  # điểm cao = tốt
    t = table(y, s, targets=(0.5,))[0]
    assert t["approval_rate"] == 0.5 and t["cutoff_score"] == 5.0
    assert t["bad_rate_approved"] == 0.8 and t["bad_rate_rejected"] == 0.0 and t["bad_captured_in_reject"] == 0.0


def test_bad_rate_rises_with_approval_and_ties_ok():
    y, s = _data()
    t = table(y, s)
    br = [r["bad_rate_approved"] for r in t]
    assert br == sorted(br) and abs(t[0]["approval_rate"] - 0.5) < 1e-3
    tied = table(y, np.round(s), targets=(0.5,))[0]  # điểm trùng: tỷ lệ duyệt thực tế >= mục tiêu
    assert tied["approval_rate"] >= 0.5


def test_curve_and_plot(tmp_path):
    y, s = _data()
    c = approval_curve(y, s)
    assert len(c) == 100 and abs(c[-1][1] - 1) < 1e-9 and abs(c[-1][2] - y.mean()) < 1e-9
    plot({"m": c}, tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 0
