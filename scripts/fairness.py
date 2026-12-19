"""S0: đo chênh lệch theo nhóm của scorecard v2 (đúng bảng điểm app dùng) trên VALID, không đụng test.
Mỗi nhóm: n, tỷ lệ duyệt tại ngưỡng 70% duyệt (reports/cutoff_v2.json), bad rate thực, bad rate nhóm được duyệt.
adverse_impact_ratio = tỷ lệ duyệt của nhóm / nhóm cao nhất (quy tắc 4/5: <0.8 là dấu hiệu cần xem). Nhóm n < MIN_N bị bỏ.
Đây là chênh lệch KẾT QUẢ, không chứng minh phân biệt đối xử hay không. Chạy: HC_DATA=<dir> python scripts/fairness.py"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
MIN_N = 200
APPROVAL = 0.7


def age_band(days_birth):
    return pd.cut(-days_birth / 365.25, [0, 30, 40, 50, 60, 200], right=False,
                  labels=["<30", "30-39", "40-49", "50-59", "60+"]).astype(object)


def group_table(group, y, s, cutoff, min_n=MIN_N):
    df = pd.DataFrame({"g": np.asarray(group, dtype=object), "y": np.asarray(y), "ok": np.asarray(s, float) >= cutoff})
    rows = []
    for g, d in df.dropna(subset=["g"]).groupby("g"):
        if len(d) < min_n:
            continue
        a = d[d.ok]
        rows.append({"group": str(g), "n": int(len(d)), "approval_rate": round(float(d.ok.mean()), 5),
                     "bad_rate": round(float(d.y.mean()), 5),
                     "bad_rate_approved": round(float(a.y.mean()), 5) if len(a) else None})
    top = max((r["approval_rate"] for r in rows), default=0)
    for r in rows:
        r["adverse_impact_ratio"] = round(r["approval_rate"] / top, 4) if top else None
    return rows


def main(data):
    from app.scoring import load_card, score_row
    from scorecard import feature_paths, load
    card = load_card()
    va = load(data, feature_paths(data, "v2"), ROOT / "data" / "splits")["valid"]
    sub = va[list(card)]
    recs = sub.astype(object).where(sub.notna(), None).to_dict("records")
    s = np.array([score_row(card, r)["score"] for r in recs])
    cut = next(r["cutoff_score"] for r in json.loads((ROOT / "reports" / "cutoff_v2.json").read_text(encoding="utf-8"))["scorecard"]
               if r["target_approval"] == APPROVAL)
    groups = {"CODE_GENDER": va["CODE_GENDER"], "AGE_BAND": age_band(va["DAYS_BIRTH"]),
              "NAME_EDUCATION_TYPE": va["NAME_EDUCATION_TYPE"], "NAME_INCOME_TYPE": va["NAME_INCOME_TYPE"]}
    res = {"set": "valid", "model": "scorecard v2 (bảng điểm của app)", "n": len(va), "target_approval": APPROVAL,
           "cutoff_score": cut, "min_group_n": MIN_N, "overall_approval_rate": round(float((s >= cut).mean()), 5),
           "groups": {k: group_table(v, va["TARGET"], s, cut) for k, v in groups.items()},
           "note": "Chênh lệch kết quả theo nhóm, không phải bằng chứng phân biệt đối xử hay ngược lại; AIR<0.8 là dấu hiệu cần xem."}
    (ROOT / "reports" / "fairness_v2.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, t in res["groups"].items():
        print(k, [(r["group"], r["approval_rate"], r["adverse_impact_ratio"]) for r in t])


if __name__ == "__main__":
    d = os.environ.get("HC_DATA")
    if not d:
        sys.exit("Đặt HC_DATA tới thư mục chứa application_train.csv")
    main(d)
