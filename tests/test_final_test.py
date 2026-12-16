import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from final_test import decile_bad_rate, evaluate, psi  # noqa: E402


def test_psi():
    r = np.random.default_rng(0)
    a = r.normal(size=20000)
    assert psi(a, a) < 1e-9
    assert psi(a, r.normal(size=20000)) < 0.02
    assert psi(a, r.normal(loc=1, size=20000)) > 0.25


def test_decile_and_evaluate():
    r = np.random.default_rng(1)
    s = r.normal(size=5000)
    y = (r.random(5000) < 1 / (1 + np.exp(2 * s + 2))).astype(int)  # điểm cao -> ít bad
    d = decile_bad_rate(y, s)
    assert len(d) == 10 and sum(x["n"] for x in d) == 5000
    assert d[0]["bad_rate"] > d[-1]["bad_rate"]
    e = evaluate(y, s, s)
    assert e["gini"] > 0.3 and e["psi_train_vs_test"] < 1e-9


def test_out_path_per_tag():
    from final_test import out_path
    assert out_path("v1").name == "test_final.json"
    assert out_path("v2").name == "test_final_v2.json"
