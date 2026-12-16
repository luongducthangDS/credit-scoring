import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cs import run_all as ra  # noqa: E402
import get_data  # noqa: E402  (ra đã thêm scripts/ vào sys.path)


def _fixture(d, n=600, seed=0):
    r = np.random.default_rng(seed)
    ids = np.arange(1, n + 1)
    x = r.normal(size=n)
    y = (x + r.normal(size=n) > 1.4).astype(int)
    pd.DataFrame({"SK_ID_CURR": ids, "TARGET": y, "EXT": x, "NOISE": r.normal(size=n),
                  "CAT": r.choice(["a", "b", "c"], n)}).to_csv(d / "application_train.csv", index=False)

    def many(k, **cols):  # k dòng/người, SK_ID_CURR lặp
        m = n * k
        df = pd.DataFrame({"SK_ID_CURR": np.repeat(ids, k), **{c: f(m) for c, f in cols.items()}})
        return df

    prev = lambda m: np.arange(m) + 1000  # noqa: E731
    many(3, SK_ID_PREV=prev, NUM_INSTALMENT_NUMBER=lambda m: np.tile([1, 2, 3], m // 3),
         DAYS_INSTALMENT=lambda m: np.tile([-90, -60, -30], m // 3),
         DAYS_ENTRY_PAYMENT=lambda m: np.tile([-90, -55, -30], m // 3) + r.integers(0, 3, m),
         AMT_INSTALMENT=lambda m: np.full(m, 100.0), AMT_PAYMENT=lambda m: r.choice([100.0, 80.0], m)
         ).to_csv(d / "installments_payments.csv", index=False)
    many(2, SK_ID_PREV=prev, MONTHS_BALANCE=lambda m: np.tile([-1, -2], m // 2),
         SK_DPD=lambda m: r.integers(0, 5, m)).to_csv(d / "POS_CASH_balance.csv", index=False)
    many(2, SK_ID_PREV=prev, MONTHS_BALANCE=lambda m: np.tile([-1, -2], m // 2), AMT_BALANCE=lambda m: r.random(m) * 100,
         AMT_CREDIT_LIMIT_ACTUAL=lambda m: np.full(m, 100.0), SK_DPD=lambda m: r.integers(0, 3, m)
         ).to_csv(d / "credit_card_balance.csv", index=False)
    many(2, SK_ID_PREV=prev, NAME_CONTRACT_STATUS=lambda m: r.choice(["Approved", "Refused"], m),
         AMT_APPLICATION=lambda m: np.full(m, 100.0), AMT_CREDIT=lambda m: r.choice([0.0, 90.0, 100.0], m),
         DAYS_DECISION=lambda m: np.tile([-200, -100], m // 2), DAYS_FIRST_DRAWING=lambda m: np.full(m, -150),
         DAYS_TERMINATION=lambda m: np.full(m, -50)).to_csv(d / "previous_application.csv", index=False)
    b = many(2, SK_ID_BUREAU=lambda m: np.arange(m) + 5000, CREDIT_ACTIVE=lambda m: r.choice(["Active", "Closed"], m),
             DAYS_CREDIT=lambda m: np.tile([-400, -100], m // 2), AMT_CREDIT_SUM=lambda m: np.full(m, 1000.0),
             AMT_CREDIT_SUM_DEBT=lambda m: r.random(m) * 1000, CREDIT_DAY_OVERDUE=lambda m: r.integers(0, 2, m),
             AMT_CREDIT_SUM_OVERDUE=lambda m: r.integers(0, 2, m) * 10.0)
    b.to_csv(d / "bureau.csv", index=False)
    pd.DataFrame({"SK_ID_BUREAU": np.repeat(b["SK_ID_BUREAU"], 2), "MONTHS_BALANCE": np.tile([-1, -2], len(b)),
                  "STATUS": r.choice(["0", "1", "C", "X"], len(b) * 2)}).to_csv(d / "bureau_balance.csv", index=False)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ra")
    d = tmp / "cache" / "home-credit"
    d.mkdir(parents=True)
    _fixture(d)
    root = tmp / "repo"
    ra.run_all(d, root, log=lambda *a: None)
    return root


def test_run_all_smoke(run):
    r = run / "reports"
    for f in ["data_profile.json", "scorecard_valid.json", "scorecard_v2_valid.json", "lgbm_valid.json", "lgbm_v2_valid.json",
              "cutoff.json", "cutoff.png", "v1_vs_v2_valid.json"]:
        assert (r / f).stat().st_size > 0, f
    assert not list(r.glob("test_final*"))  # không chạy test khoá
    assert (run / "data" / "splits" / "test.csv").exists()
    assert json.loads((r / "scorecard_valid.json").read_text(encoding="utf-8"))["valid"]["gini"] is not None


def test_committed_splits_are_reused(tmp_path, monkeypatch):
    sp = tmp_path / "data" / "splits"
    sp.mkdir(parents=True)
    (sp / "train.csv").write_text("SK_ID_CURR\n1\n")
    monkeypatch.setattr(ra.split, "main", lambda *a: pytest.fail("không được chia lại"))
    monkeypatch.setattr(ra.get_data, "missing", lambda d: [])
    monkeypatch.setattr(ra.get_data, "profile", lambda d: {})
    monkeypatch.setattr(ra.build_features, "build", lambda *a: None)
    for m in (ra.scorecard, ra.lgbm, ra.cutoff):
        monkeypatch.setattr(m, "main", lambda *a, **k: None)
    monkeypatch.setattr(ra.compare_v2, "compare", lambda *a: {})
    monkeypatch.setattr(ra, "ROOT", ROOT)
    ra.run_all(tmp_path / "x" / "h", tmp_path, log=lambda *a: None)


def test_data_dir_walks_up(tmp_path, monkeypatch):
    monkeypatch.delenv("HC_DATA", raising=False)
    want = tmp_path / "_night" / "cache" / "credit-scoring" / "home-credit"
    want.mkdir(parents=True)
    deep = tmp_path / "_night" / "wt" / "credit-scoring"
    deep.mkdir(parents=True)
    assert get_data.data_dir(deep) == want.resolve()
    monkeypatch.setenv("HC_DATA", str(tmp_path))
    assert get_data.data_dir(deep) == tmp_path.resolve()


def _row(md, label):
    line = next(l for l in md.splitlines() if l.startswith(f"| {label} |"))
    return [c.strip() for c in line.strip("|").split("|")]


def test_readme_numbers_match_reports():
    """Mọi số trong bảng README = số trong reports/*.json (làm tròn như README)."""
    md = (ROOT / "README.md").read_text(encoding="utf-8")
    J = lambda f: json.loads((ROOT / "reports" / f).read_text(encoding="utf-8"))  # noqa: E731
    cmp, t1, t2 = J("v1_vs_v2_valid.json"), J("test_final.json"), J("test_final_v2.json")
    sc1, sc2, lg1, lg2 = (J(f) for f in ["scorecard_valid.json", "scorecard_v2_valid.json", "lgbm_valid.json", "lgbm_v2_valid.json"])

    def want(vals, nd):
        return [f"{v:.{nd}f}" for v in vals]
    assert _row(md, "Gini valid")[1:5] == want([cmp["scorecard"]["v1"]["gini"], cmp["scorecard"]["v2"]["gini"],
                                                cmp["lgbm"]["v1"]["gini"], cmp["lgbm"]["v2"]["gini"]], 3)
    for label, key, nd in [("Gini test", "gini", 3), ("KS test", "ks", 3), ("AUC test", "auc", 3),
                           ("PSI điểm train vs test", "psi_train_vs_test", 4)]:
        got = _row(md, label)[1:5]
        assert got == want([t1["scorecard"][key], t2["scorecard"][key], t1["lightgbm"][key], t2["lightgbm"][key]], nd), label
    assert _row(md, "Số biến")[1:5] == [str(sc1["n_selected"]), str(sc2["n_selected"]), str(lg1["n_features"]), str(lg2["n_features"])]
    cut = J("cutoff.json")
    for r_sc, r_lg in zip(cut["scorecard"], cut["lightgbm"]):
        row = _row(md, f"{round(r_sc['target_approval'] * 100)}%")
        assert row[1:3] == want([r_sc["bad_rate_approved"], r_lg["bad_rate_approved"]], 4)
