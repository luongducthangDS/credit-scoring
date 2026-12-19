"""Test API bằng TestClient; chỉ dùng reports/*.csv|json và data/sample_applicants.csv đã commit (không cần dữ liệu thật)."""
import csv
import io

from fastapi.testclient import TestClient

from app.main import app, SAMPLES
from app.scoring import load_card, score_row, pd_from_score

c = TestClient(app)


def test_healthz_and_page():
    assert c.get("/healthz").json() == {"ok": True}
    r = c.get("/")
    assert r.status_code == 200 and "Chấm điểm" in r.text


def test_meta_and_score_is_monotone_in_ext_source():
    m = c.get("/api/meta").json()
    assert len(m["features"]) == 43 and "0.7" in m["cutoffs"] and len(m["samples"]) == 3
    lo = c.post("/api/score", json={"EXT_SOURCE_2": 0.05}).json()
    hi = c.post("/api/score", json={"EXT_SOURCE_2": 0.9}).json()
    assert hi["score"] > lo["score"] and hi["pd"] < lo["pd"]
    assert {"score", "pd", "decision", "cutoff", "reasons"} <= set(lo)


def test_decision_follows_cutoff_and_approval_param():
    r = c.post("/api/score?approval=0.5", json=SAMPLES[0]).json()
    assert r["decision"] == ("DUYET" if r["score"] >= r["cutoff"] else "TU_CHOI")
    assert c.post("/api/score?approval=0.33", json={}).status_code == 422


def test_bad_number_and_unknown_category():
    assert c.post("/api/score", json={"AMT_CREDIT": "abc"}).status_code == 422
    ok = c.post("/api/score", json={"CODE_GENDER": "zzz", "AMT_CREDIT": ""})  # lạ/trống -> không lỗi
    assert ok.status_code == 200


def test_empty_row_missing_everything_does_not_crash():
    assert c.post("/api/score", json={}).status_code == 200


def test_batch_sample_roundtrip():
    text = c.get("/api/sample.csv").text
    r = c.post("/api/batch?approval=0.7", content=text, headers={"Content-Type": "text/csv"})
    j = r.json()
    assert j["summary"]["n"] == 30 and j["summary"]["errors"] == 0
    # khớp từng dòng với score_row trực tiếp
    card = load_card()
    first = next(csv.DictReader(io.StringIO(text)))
    assert j["rows"][0]["score"] == score_row(card, first)["score"]


def test_batch_errors():
    h = {"Content-Type": "text/csv"}
    assert c.post("/api/batch", content="", headers=h).status_code == 422
    assert c.post("/api/batch", content="foo,bar\n1,2\n", headers=h).status_code == 422
    big = "AMT_CREDIT\n" + "1\n" * 2001
    assert c.post("/api/batch", content=big, headers=h).status_code == 413
    bad = c.post("/api/batch", content="AMT_CREDIT\nabc\n500000\n", headers=h).json()
    assert [o["decision"] for o in bad["rows"]][0] == "LOI" and bad["summary"]["errors"] == 1


def test_pd_formula_anchor():
    assert abs(pd_from_score(600) - 1 / 51) < 1e-12  # odds 50:1 tại 600
    assert abs(pd_from_score(620) - 1 / 101) < 1e-12  # +20 điểm = odds gấp đôi


def test_every_card_feature_has_vietnamese_label():
    from app.main import LABELS
    missing = [f for f in load_card() if f not in LABELS]
    assert not missing, missing


def test_fairness_group_table_and_report():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from fairness import group_table
    g = ["a"] * 4 + ["b"] * 4 + ["c"]
    s = [1, 1, 1, 0, 1, 0, 0, 0, 1]
    r = {x["group"]: x for x in group_table(g, [0, 0, 1, 1, 0, 1, 1, 1, 0], s, 0.5, min_n=4)}
    assert set(r) == {"a", "b"}  # c có n=1 < min_n
    assert r["a"]["approval_rate"] == 0.75 and r["b"]["approval_rate"] == 0.25
    assert r["a"]["adverse_impact_ratio"] == 1.0 and abs(r["b"]["adverse_impact_ratio"] - 1 / 3) < 1e-4
    assert r["a"]["bad_rate_approved"] == round(1 / 3, 5)
    m = c.get("/api/meta").json()["model"]["fairness"]
    assert {"CODE_GENDER", "AGE_BAND"} <= set(m["groups"]) and all(x["n"] >= m["min_group_n"] for t in m["groups"].values() for x in t)


def test_dockerfile_copies_every_file_app_reads():
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    src = (root / "app" / "main.py").read_text(encoding="utf-8")
    docker = (root / "Dockerfile").read_text(encoding="utf-8")
    for name in set(re.findall(r'/ "([\w.]+\.(?:json|csv))"', src)):
        assert name in docker, f"Dockerfile thiếu {name}"
