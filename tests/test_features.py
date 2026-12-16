import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_features", ROOT / "scripts" / "build_features.py")
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)

INST = """SK_ID_PREV,SK_ID_CURR,NUM_INSTALMENT_VERSION,NUM_INSTALMENT_NUMBER,DAYS_INSTALMENT,DAYS_ENTRY_PAYMENT,AMT_INSTALMENT,AMT_PAYMENT
10,1,1,1,-30,-25,100,100
10,1,1,2,-100,-90,100,50
10,1,1,3,-200,-200,100,100
10,1,1,4,-300,-290,100,100
10,1,1,5,-400,-390,100,100
10,1,1,6,-10,,100,
11,2,1,1,-20,-20,100,100
"""
BUREAU = """SK_ID_CURR,SK_ID_BUREAU,CREDIT_ACTIVE
1,500,Active
1,501,Closed
1,502,Active
2,503,Closed
"""
BB = """SK_ID_BUREAU,MONTHS_BALANCE,STATUS
500,0,C
500,-1,3
501,0,2
502,0,X
503,0,0
"""
POS = """SK_ID_PREV,SK_ID_CURR,MONTHS_BALANCE,SK_DPD
10,1,-1,0
10,1,-2,7
10,1,-3,12
"""


@pytest.fixture
def feats(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    (d / "application_train.csv").write_text("SK_ID_CURR,TARGET\n1,0\n2,1\n3,0\n")
    (d / "installments_payments.csv").write_text(INST)
    (d / "bureau.csv").write_text(BUREAU)
    (d / "bureau_balance.csv").write_text(BB)
    (d / "POS_CASH_balance.csv").write_text(POS)
    for t in ("previous_application", "credit_card_balance"):
        (d / f"{t}.csv").write_text("SK_ID_CURR,V\n1,1\n")
    return bf.build(d, tmp_path / "f.parquet").set_index("SK_ID_CURR")


def test_installment_features(feats):
    r = feats.loc[1]
    # trễ: kỳ -30 (5 ngày, trong 3m), kỳ -100 (10 ngày, trong 6m), kỳ -300 (trong 12m); kỳ -400 ngoài 12m; kỳ -10 chưa trả: không tính
    assert (r.inst_late_3m, r.inst_late_6m, r.inst_late_12m) == (1, 2, 3)
    assert r.inst_underpaid_ratio == pytest.approx((50 + 100) / 600)  # thiếu 50 ở kỳ 2, kỳ chưa trả thiếu 100
    assert feats.loc[2, "inst_late_12m"] == 0 and feats.loc[2, "inst_underpaid_ratio"] == 0


def test_bureau_and_pos_features(feats):
    assert feats.loc[1, "bureau_open_loans"] == 2 and feats.loc[2, "bureau_open_loans"] == 0
    assert feats.loc[1, "bureau_max_dpd_status"] == 3 and feats.loc[2, "bureau_max_dpd_status"] == 0
    assert feats.loc[1, "pos_max_dpd"] == 12 and feats.loc[1, "pos_months_late"] == 2


def test_one_row_per_applicant_and_empty_history(feats):
    assert list(feats.index) == [1, 2, 3]
    r = feats.loc[3]
    assert r.inst_late_3m == 0 and r.bureau_open_loans == 0 and r.pos_months_late == 0
    assert r[["inst_underpaid_ratio", "bureau_max_dpd_status", "pos_max_dpd"]].isna().all()
