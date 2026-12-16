"""C6: đánh giá test khoá, chạy MỘT lần. Refit cả hai mô hình trên train (valid chỉ để early stopping, cấu hình tốt nhất lấy từ
reports/lgbm_valid.json), không sửa gì sau khi thấy test. Ghi reports/test_final[_<tag>].json; từ chối chạy lại nếu file của tag đó đã có."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lgbm import fit_lgbm, prep  # noqa: E402
from scorecard import feature_paths, fit_scorecard, metrics, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def out_path(tag):
    """v1 giữ tên cũ test_final.json; tag khác -> test_final_<tag>.json."""
    return ROOT / "reports" / ("test_final.json" if tag == "v1" else f"test_final_{tag}.json")


def psi(expected, actual, bins=10):
    """PSI với biên bin = phân vị của `expected` (train); %=0 thay bằng 1e-4."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    pe = np.bincount(np.searchsorted(edges, expected, side="right"), minlength=len(edges) + 1) / len(expected)
    pa = np.bincount(np.searchsorted(edges, actual, side="right"), minlength=len(edges) + 1) / len(actual)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(((pa - pe) * np.log(pa / pe)).sum())


def decile_bad_rate(y, s, n=10):
    """Decile 1 = nhóm điểm thấp nhất (rủi ro cao nhất). Chia theo thứ hạng nên đều nhau."""
    d = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(s)})
    d["decile"] = pd.qcut(d["s"].rank(method="first"), n, labels=range(1, n + 1))
    g = d.groupby("decile", observed=True)["y"].agg(n="count", bad="sum")
    g["bad_rate"] = (g["bad"] / g["n"]).round(5)
    return [{"decile": int(i), "n": int(r["n"]), "bad": int(r["bad"]), "bad_rate": float(r["bad_rate"])} for i, r in g.iterrows()]


def evaluate(y_test, s_train, s_test):
    return {**metrics(y_test, s_test), "psi_train_vs_test": round(psi(s_train, s_test), 5),
            "decile_bad_rate": decile_bad_rate(y_test, s_test)}


def main(data, feat_path, tag="v1"):
    OUT = out_path(tag)
    if OUT.exists():
        sys.exit(f"{OUT} đã tồn tại: test khoá chỉ chạy một lần cho mỗi tag.")
    app = pd.read_csv(Path(data) / "application_train.csv")
    for f in ([feat_path] if isinstance(feat_path, (str, Path)) else feat_path):
        app = app.merge(pd.read_parquet(f), on="SK_ID_CURR", how="left")
    sp = {k: app[app["SK_ID_CURR"].isin(pd.read_csv(ROOT / "data" / "splits" / f"{k}.csv")["SK_ID_CURR"])].reset_index(drop=True)
          for k in ("train", "valid", "test")}
    tr, va, te = sp["train"], sp["valid"], sp["test"]
    cols = [c for c in tr.columns if c not in ("SK_ID_CURR", "TARGET")]
    res = {"n_test": len(te), "bad_rate_test": round(float(te["TARGET"].mean()), 5)}

    sc = fit_scorecard(tr, tr["TARGET"], cols)
    res["scorecard"] = evaluate(te["TARGET"], score(sc, tr), score(sc, te))

    best = json.loads((ROOT / "reports" / ("lgbm_valid.json" if tag == "v1" else f"lgbm_{tag}_valid.json")).read_text(encoding="utf-8"))["best"]["params"]
    model, run, _, _ = fit_lgbm(tr, va, cols, configs=[best])
    Xt, Xe = prep(tr, te, cols)
    s_tr = -model.predict(Xt, num_iteration=model.best_iteration)  # đảo dấu: điểm cao = ít rủi ro, như scorecard
    s_te = -model.predict(Xe, num_iteration=model.best_iteration)
    res["lightgbm"] = {**evaluate(te["TARGET"], s_tr, s_te), "best_iteration": run["best_iteration"],
                       "valid_auc_refit": run["valid"]["auc"]}
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {m: v[m] for m in ("auc", "gini", "ks", "psi_train_vs_test")} for k, v in res.items() if isinstance(v, dict)}))


if __name__ == "__main__":
    data = os.environ.get("HC_DATA")
    if not data:
        sys.exit("Đặt HC_DATA tới thư mục chứa application_train.csv")
    args = sys.argv[1:]
    tag = args[args.index("--tag") + 1] if "--tag" in args else "v1"  # python scripts/final_test.py [--tag v2]
    main(data, os.environ.get("HC_FEATURES") or feature_paths(data, tag), tag)
