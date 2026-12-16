"""C12: python -m cs.run_all -> get_data, features v1+v2, split (đọc id đã commit), scorecard, lgbm, cutoff cho v1 và v2-train.
KHÔNG chạy final_test (test khoá chỉ chạy tay một lần theo tag). cutoff vẫn là v1 (như README)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_features, compare_v2, cutoff, get_data, lgbm, scorecard, split  # noqa: E402


def run_all(data, root=ROOT, log=print):
    """root: nơi có data/splits và reports (mặc định repo; test dùng thư mục tạm)."""
    data, root = Path(data), Path(root)
    for m in (cutoff, get_data, lgbm, scorecard, split):
        m.ROOT = root  # các script đọc/ghi ROOT/reports, ROOT/data/splits (build_features giữ ROOT để đọc sql/)
    (root / "reports").mkdir(parents=True, exist_ok=True)
    log("1/6 dữ liệu")
    if get_data.missing(data):
        raise SystemExit(f"thiếu CSV trong {data}; chạy scripts/get_data.py")
    p = get_data.profile(data)
    (root / "reports" / "data_profile.json").write_text(json.dumps(p, indent=2), encoding="utf-8")
    log("2/6 features")
    for tag in ("v1", "v2"):
        name = "features.parquet" if tag == "v1" else "features_v2.parquet"
        build_features.build(data, data.parent / name, "features.sql" if tag == "v1" else "features_v2.sql")
    log("3/6 split")
    sp = root / "data" / "splits"
    if not (sp / "train.csv").exists():  # có id đã commit thì dùng nguyên, không chia lại
        split.main(data, sp)
    for tag in ("v1", "v2"):
        fp = scorecard.feature_paths(data, tag)
        log(f"4/6 scorecard {tag}")
        scorecard.main(data, fp, tag)
        log(f"5/6 lgbm {tag}")
        lgbm.main(data, fp, tag)
    log("6/6 cutoff (v1) + so v1 vs v2")
    cutoff.main(data, str(data.parent / "features.parquet"))
    res = compare_v2.compare(root / "reports")
    (root / "reports" / "v1_vs_v2_valid.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    run_all(get_data.data_dir())
