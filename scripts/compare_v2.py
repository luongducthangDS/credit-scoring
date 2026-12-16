"""C10: bảng v1 vs v2 trên VALID từ các file reports/*valid.json -> reports/v1_vs_v2_valid.json. Không đọc test."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "reports"
MIN_GAIN = 0.005  # dưới ngưỡng này: không đáng kể (theo TASKS C10)


def _valid(name, key, R):
    d = json.loads((R / name).read_text(encoding="utf-8"))
    return d["valid"] if key == "valid" else d[key]["valid"]


def compare(reports=None):
    reports = reports or R  # tra R lúc gọi để test monkeypatch được
    out = {}
    for model, f1, f2, key in [("scorecard", "scorecard_valid.json", "scorecard_v2_valid.json", "valid"),
                               ("lgbm", "lgbm_valid.json", "lgbm_v2_valid.json", "best")]:
        v1, v2 = _valid(f1, key, reports), _valid(f2, key, reports)
        gain = round(v2["gini"] - v1["gini"], 5)
        out[model] = {"v1": v1, "v2": v2, "gini_gain": gain, "material": gain >= MIN_GAIN,
                      "source": [f1, f2]}
    return out


if __name__ == "__main__":
    res = compare()
    (R / "v1_vs_v2_valid.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: (v["v1"]["gini"], v["v2"]["gini"], v["gini_gain"], v["material"]) for k, v in res.items()}))
