import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_features", ROOT / "scripts" / "build_features.py")
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)

# người 1: lịch sử đầy đủ; 2: không có lịch sử; 3: như 2; 4: đúng một bản ghi mỗi bảng
INST = """SK_ID_PREV,SK_ID_CURR,NUM_INSTALMENT_VERSION,NUM_INSTALMENT_NUMBER,DAYS_INSTALMENT,DAYS_ENTRY_PAYMENT,AMT_INSTALMENT,AMT_PAYMENT
10,1,1,1,-10,-10,100,100
10,1,1,2,-30,-20,100,100
10,1,1,3,-100,-100,100,100
10,1,1,4,-200,-190,100,100
10,1,1,5,-300,-290,100,100
10,1,1,6,-400,-395,100,100
10,1,1,7,-500,-500,100,100
10,1,1,8,-50,,100,
10,1,1,9,5,,100,
11,4,1,1,-20,-15,100,100
"""
PREV = """SK_ID_PREV,SK_ID_CURR,NAME_CONTRACT_STATUS,AMT_APPLICATION,AMT_CREDIT,DAYS_DECISION
1,1,Approved,100,80,-300
2,1,Refused,200,0,-100
3,1,Approved,100,150,-500
4,1,Refused,50,0,50
5,4,Approved,100,100,-10
"""
CC = """SK_ID_PREV,SK_ID_CURR,MONTHS_BALANCE,AMT_BALANCE,AMT_CREDIT_LIMIT_ACTUAL,SK_DPD
900,1,0,50,100,0
900,1,-1,100,100,5
901,1,-1,0,100,0
900,1,-2,80,100,0
900,1,-3,20,100,0
900,1,1,999,100,99
902,4,-1,10,100,0
"""
BUREAU = """SK_ID_CURR,SK_ID_BUREAU,DAYS_CREDIT,AMT_CREDIT_SUM,AMT_CREDIT_SUM_DEBT,CREDIT_DAY_OVERDUE,AMT_CREDIT_SUM_OVERDUE
1,500,-1000,1000,500,0,0
1,501,-600,2000,1000,10,50
1,502,-100,1000,500,0,0
1,503,10,9999,9999,99,99
4,504,-50,100,10,0,0
"""


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("v2")
    d = tmp / "raw"
    d.mkdir()
    (d / "application_train.csv").write_text("SK_ID_CURR,TARGET\n1,0\n2,1\n3,0\n4,1\n")
    for name, txt in [("installments_payments", INST), ("previous_application", PREV), ("credit_card_balance", CC), ("bureau", BUREAU)]:
        (d / f"{name}.csv").write_text(txt)
    for t in ("bureau_balance", "POS_CASH_balance"):
        (d / f"{t}.csv").write_text("SK_ID_CURR,V\n1,1\n")
    return bf.build(d, tmp / "f.parquet", "features_v2.sql").set_index("SK_ID_CURR")


def test_shape_and_requirements():
    sql = (ROOT / "sql" / "features_v2.sql").read_text(encoding="utf-8")
    assert len(re.findall(r"\bOVER\s*\(", sql)) >= 3


def test_one_row_per_applicant_and_count(feats):
    assert list(feats.index) == [1, 2, 3, 4]
    assert feats.shape[1] >= 25


def test_installments(feats):
    r = feats.loc[1]
    assert r.inst2_n == 8  # kỳ DAYS_INSTALMENT > 0 bị loại
    assert r.inst2_late_last5 == 2  # 5 kỳ gần nhất: -10,-30,-50,-100,-200 → trễ ở -30 và -200
    assert r.inst2_late_rate_3m == pytest.approx(1 / 3)
    assert r.inst2_late_rate_12m == pytest.approx(3 / 6)
    assert r.inst2_late_trend == pytest.approx(1 / 3 - 1 / 2)
    assert r.inst2_max_days_late == 10


def test_installments_edge(feats):
    r = feats.loc[4]  # một kỳ duy nhất
    assert (r.inst2_n, r.inst2_late_last5, r.inst2_late_rate_3m, r.inst2_late_trend, r.inst2_max_days_late) == (1, 1, 1, 0, 5)
    r = feats.loc[2]  # không lịch sử
    assert r.inst2_n == 0 and r[["inst2_late_rate_3m", "inst2_late_trend", "inst2_max_days_late"]].isna().all()


def test_previous_application(feats):
    r = feats.loc[1]  # kỳ có DAYS_DECISION > 0 bị loại
    assert (r.prev_n, r.prev_approved_n) == (3, 2)
    assert r.prev_refused_ratio == pytest.approx(1 / 3)
    assert r.prev_amt_gap_mean == pytest.approx(-15)  # (20 + -50) / 2
    assert r.prev_credit_ratio_mean == pytest.approx(1.15)
    assert (r.prev_last_refused, r.prev_days_since_last) == (1, 100)
    r = feats.loc[4]
    assert (r.prev_n, r.prev_refused_ratio, r.prev_last_refused, r.prev_days_since_last) == (1, 0, 0, 10)
    r = feats.loc[3]
    assert r.prev_n == 0 and r[["prev_refused_ratio", "prev_last_refused", "prev_amt_gap_mean"]].isna().all()


def test_credit_card(feats):
    r = feats.loc[1]  # tháng +1 bị loại; tháng -1 gộp hai thẻ → 100/200
    assert r.cc_n_months == 4
    assert r.cc_util_mean == pytest.approx(0.5) and r.cc_util_max == pytest.approx(0.8)
    assert r.cc_util_last == pytest.approx(0.5)
    assert r.cc_util_trend == pytest.approx(0.1)  # (0.5+0.5+0.8)/3 - 0.5
    assert (r.cc_max_dpd, r.cc_months_late) == (5, 1)
    r = feats.loc[4]
    assert r.cc_n_months == 1 and r.cc_util_last == pytest.approx(0.1) and r.cc_util_trend == pytest.approx(0)
    assert feats.loc[2, "cc_n_months"] == 0 and feats.loc[2, ["cc_max_dpd", "cc_util_last"]].isna().all()


def test_bureau(feats):
    r = feats.loc[1]  # khoản DAYS_CREDIT > 0 bị loại
    assert r.bur_n == 3 and r.bur_debt_sum == 2000 and r.bur_debt_ratio == pytest.approx(0.5)
    assert (r.bur_overdue_n, r.bur_overdue_amt) == (1, 50)
    assert (r.bur_gap_mean, r.bur_gap_min) == (450, 400)
    r = feats.loc[4]  # một khoản: không có khoảng cách
    assert r.bur_n == 1 and r[["bur_gap_mean", "bur_gap_min"]].isna().all()
    assert feats.loc[2, "bur_n"] == 0 and feats.loc[2, "bur_overdue_n"] == 0
