"""C5: LightGBM challenger. Train trên train, early stopping + chọn cấu hình trên valid; KHÔNG đụng test.
Tối đa 10 cấu hình (CONFIGS), ghi lại hết vào reports/lgbm_valid.json."""
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scorecard import feature_paths, load, metrics  # noqa: E402  (dùng lại loader + metric cho cùng quy ước điểm)

ROOT = Path(__file__).resolve().parents[1]
BASE = {"objective": "binary", "learning_rate": 0.05, "feature_fraction": 0.7, "bagging_fraction": 0.8,
        "bagging_freq": 1, "verbosity": -1, "seed": 42, "n_jobs": 4}
CONFIGS = [  # ponytail: lưới tay 6 cấu hình, không search tự động
    {"num_leaves": 15, "min_child_samples": 100},
    {"num_leaves": 31, "min_child_samples": 100},
    {"num_leaves": 31, "min_child_samples": 300},
    {"num_leaves": 63, "min_child_samples": 300},
    {"num_leaves": 15, "min_child_samples": 300, "lambda_l2": 10},
    {"num_leaves": 31, "min_child_samples": 100, "lambda_l2": 10, "learning_rate": 0.03},
]
SHAP_N = 5000


def prep(train, other, cols):
    """object -> category theo tập category của train, để train/valid/test cùng mã."""
    X, Z = train[cols].copy(), other[cols].copy()
    for c in cols:
        if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]):
            cats = pd.Categorical(X[c].astype(object)).categories
            X[c], Z[c] = pd.Categorical(X[c].astype(object), categories=cats), pd.Categorical(Z[c].astype(object), categories=cats)
    return X, Z


def fit_lgbm(train, valid, cols, configs=CONFIGS, rounds=2000, patience=100):
    Xt, Xv = prep(train, valid, cols)
    yt, yv = train["TARGET"], valid["TARGET"]
    runs, best = [], None
    for cfg in configs:
        p = {**BASE, **cfg}
        m = lgb.train(p, lgb.Dataset(Xt, yt), rounds, valid_sets=[lgb.Dataset(Xv, yv)],
                      callbacks=[lgb.early_stopping(patience, verbose=False)])
        pv = m.predict(Xv, num_iteration=m.best_iteration)
        run = {"params": cfg, "best_iteration": int(m.best_iteration), "valid": metrics(yv, -pv)}
        runs.append(run)
        if best is None or run["valid"]["auc"] > best[1]["valid"]["auc"]:
            best = (m, run)
    return best[0], best[1], runs, Xv


def shap_top(model, Xv, k=20, n=SHAP_N):
    s = Xv.sample(min(n, len(Xv)), random_state=42)
    v = shap.TreeExplainer(model).shap_values(s)
    v = v[1] if isinstance(v, list) else v
    imp = pd.Series(np.abs(v).mean(axis=0), index=s.columns).sort_values(ascending=False).head(k)
    return imp.rename("mean_abs_shap").rename_axis("feature").reset_index()


def main(data, feat_path, tag="v1"):
    sfx = "" if tag == "v1" else "_" + tag
    d = load(data, feat_path, ROOT / "data" / "splits")
    cols = [c for c in d["train"].columns if c not in ("SK_ID_CURR", "TARGET")]
    model, best, runs, Xv = fit_lgbm(d["train"], d["valid"], cols)
    out = ROOT / "reports"
    shap_top(model, Xv).to_csv(out / f"shap_top20{sfx}.csv", index=False)
    res = {"model": "LightGBM", "n_features": len(cols), "selection": "valid AUC cao nhất; early stopping 100 vòng trên valid",
           "best": best, "configs": runs}
    (out / f"lgbm{sfx}_valid.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"best": best, "n_configs": len(runs)}))


if __name__ == "__main__":
    data = os.environ.get("HC_DATA")
    if not data:
        sys.exit("Đặt HC_DATA tới thư mục chứa application_train.csv")
    tag = "v2" if "v2" in sys.argv[1:] else "v1"  # python scripts/lgbm.py [v2]
    main(data, os.environ.get("HC_FEATURES") or feature_paths(data, tag), tag)
