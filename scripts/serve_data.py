"""S0: sinh dữ liệu cho app. (1) reports/cutoff_v2.json: ngưỡng điểm scorecard v2 trên VALID (không đụng test) và kiểm
chấm-từ-bảng == score() gốc. (2) data/sample_applicants.csv: hồ sơ TỔNG HỢP (lấy mẫu từng cột độc lập theo tần suất bin của train), không phải hồ sơ thật.
Chạy: HC_DATA=<dir> python scripts/serve_data.py"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.scoring import MISSING, load_card, score_row  # noqa: E402
from cutoff import TARGETS, table  # noqa: E402
from scorecard import feature_paths, fit_scorecard, load, metrics, score  # noqa: E402


def synth(card, n, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        r = {}
        for f, c in card.items():
            w = np.array([k for _, k, _ in c["rows"]], float)
            b = c["rows"][rng.choice(len(w), p=w / w.sum())][0]
            if b == MISSING:
                r[f] = ""
            elif c["kind"] == "cat":
                r[f] = b
            else:
                lo, hi = next((l, h) for l, h, _, lab in c["bins"] if lab == b)
                if lo == -np.inf:
                    r[f] = round(float(hi), 4)  # biên trên thuộc bin; tránh sinh số âm cho cột đếm
                elif hi == np.inf:
                    r[f] = round(float(lo + abs(lo) * 0.1 + 0.01), 4)
                else:
                    r[f] = round(float(rng.uniform(lo, hi)), 4)
        rows.append(r)
    return rows


def main(data):
    feats = feature_paths(data, "v2")
    d = load(data, feats, ROOT / "data" / "splits")
    tr, va = d["train"], d["valid"]
    cols = [c for c in tr.columns if c not in ("SK_ID_CURR", "TARGET")]
    sc = fit_scorecard(tr, tr["TARGET"], cols)
    s_ref = score(sc, va)
    card = load_card()
    recs = va[list(card)].astype(object).where(va[list(card)].notna(), None).to_dict("records")
    s_tab = np.array([score_row(card, r)["score"] for r in recs])
    diff = np.abs(s_tab - s_ref)
    res = {"set": "valid", "model": "scorecard v2", "n": len(va), "bad_rate": round(float(va["TARGET"].mean()), 5),
           "scorecard": table(va["TARGET"], s_ref),
           "table_vs_model": {"max_abs_diff": round(float(diff.max()), 3), "mean_abs_diff": round(float(diff.mean()), 4),
                              "valid_from_table": metrics(va["TARGET"], s_tab)},
           "note": "Chấm bằng bảng điểm làm tròn 4 chữ số ở biên bin và 2 chữ số điểm nên lệch nhẹ so với score() gốc."}
    (ROOT / "reports" / "cutoff_v2.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = synth(card, 30)
    with open(ROOT / "data" / "sample_applicants.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(card)); w.writeheader(); w.writerows(rows)
    print(json.dumps(res["table_vs_model"]), [r["cutoff_score"] for r in res["scorecard"]], TARGETS)


if __name__ == "__main__":
    data = os.environ.get("HC_DATA")
    if not data:
        sys.exit("Đặt HC_DATA tới thư mục chứa application_train.csv")
    main(data)
