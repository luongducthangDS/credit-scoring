"""C4: scorecard WoE + lọc IV + logistic regression -> điểm (PDO 20, 600 điểm tại odds 50:1).
Tự viết WoE vì optbinning không cài được trong venv. Chỉ dùng train để fit; valid để báo cáo; KHÔNG đụng test."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50
IV_MIN, IV_MAX = 0.02, 0.5   # <0.02: gần như không phân biệt; >0.5: nghi rò rỉ (quy ước ngành)
CORR_MAX = 0.8               # bỏ biến WoE trùng thông tin với biến IV cao hơn
N_BINS, MIN_BIN, RARE = 10, 0.05, 0.01
MISSING = "MISSING"


def make_bins(x, y):
    """Trả về (kind, edges|categories). Numeric: quantile, mỗi bin >= MIN_BIN. Categorical: nhóm hiếm -> OTHER."""
    if not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
        freq = x.astype(object).fillna(MISSING).value_counts(normalize=True)
        return "cat", [c for c, f in freq.items() if f >= RARE]
    v = x.dropna()
    edges = np.unique(np.quantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    while len(edges) > 0:  # gộp bin quá nhỏ bằng cách giảm số bin
        b = np.searchsorted(edges, v.to_numpy(), side="left")
        if np.bincount(b, minlength=len(edges) + 1).min() / len(v) >= MIN_BIN:
            break
        edges = np.unique(np.quantile(v, np.linspace(0, 1, len(edges) + 1)[1:-1]))
    return "num", edges


def assign(x, kind, spec):
    """Gán nhãn bin cho từng dòng (chuỗi ổn định, dùng được trên valid/test)."""
    if kind == "cat":
        s = x.astype(object).fillna(MISSING)
        return s.where(s.isin(spec), "OTHER").astype(str)
    out = pd.Series(np.searchsorted(spec, x.to_numpy(dtype=float), side="left"), index=x.index).astype(str)
    return out.where(x.notna(), MISSING)


def woe_table(bins, y):
    """WoE = ln(%good/%bad), làm mượt 0.5 để tránh chia 0. Trả về (bảng, IV)."""
    t = pd.DataFrame({"bin": bins.values, "bad": y.values}).groupby("bin")["bad"].agg(bad="sum", n="count")
    t["good"] = t["n"] - t["bad"]
    g, b = (t["good"] + 0.5) / (t["good"].sum() + 0.5), (t["bad"] + 0.5) / (t["bad"].sum() + 0.5)
    t["woe"] = np.log(g / b)
    return t, float(((g - b) * t["woe"]).sum())


def fit_scorecard(X, y, cols):
    spec, tabs, iv = {}, {}, {}
    for c in cols:
        kind, s = make_bins(X[c], y)
        t, iv[c] = woe_table(assign(X[c], kind, s), y)
        spec[c], tabs[c] = (kind, s), t
    keep = sorted([c for c in cols if IV_MIN <= iv[c] <= IV_MAX], key=lambda c: -iv[c])
    W = woe_matrix(X, spec, tabs, keep)
    sel = []
    for c in keep:  # greedy: giữ biến IV cao hơn, bỏ biến tương quan cao với biến đã giữ
        if all(abs(np.corrcoef(W[c], W[k])[0, 1]) < CORR_MAX for k in sel):
            sel.append(c)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(W[sel], y)  # y=1 là bad -> hệ số thường âm theo WoE
    return {"spec": spec, "tabs": tabs, "iv": iv, "sel": sel, "coef": lr.coef_[0], "b0": float(lr.intercept_[0])}


def woe_matrix(X, spec, tabs, cols):
    out = {}
    for c in cols:
        kind, s = spec[c]
        out[c] = assign(X[c], kind, s).map(tabs[c]["woe"]).fillna(0.0).to_numpy()  # bin lạ -> WoE 0
    return pd.DataFrame(out, index=X.index)


def score(m, X):
    W = woe_matrix(X, m["spec"], m["tabs"], m["sel"])
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    logit_bad = m["b0"] + W.to_numpy() @ m["coef"]
    return offset - factor * logit_bad  # điểm cao = ít rủi ro


def points_table(m):
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    n = len(m["sel"])
    rows = []
    for c, coef in zip(m["sel"], m["coef"]):
        kind, s = m["spec"][c]
        for b, r in m["tabs"][c].iterrows():
            label = b
            if kind == "num" and b != MISSING:
                i = int(b)
                label = f"({'-inf' if i == 0 else round(float(s[i-1]), 4)}, {'+inf' if i == len(s) else round(float(s[i]), 4)}]"
            pts = offset / n - factor * (coef * r["woe"] + m["b0"] / n)
            rows.append({"feature": c, "bin": label, "n": int(r["n"]), "bad": int(r["bad"]),
                         "woe": round(r["woe"], 4), "iv_feature": round(m["iv"][c], 4), "points": round(float(pts), 2)})
    return pd.DataFrame(rows)


def ks_stat(y, s):
    d = pd.DataFrame({"y": y, "s": s}).sort_values("s")
    cb = (d["y"] == 1).cumsum() / (d["y"] == 1).sum()
    cg = (d["y"] == 0).cumsum() / (d["y"] == 0).sum()
    return float((cb - cg).abs().max())


def metrics(y, s):
    auc = roc_auc_score(y, -np.asarray(s))  # điểm cao = tốt -> đảo dấu để đo khả năng xếp bad
    return {"auc": round(auc, 5), "gini": round(2 * auc - 1, 5), "ks": round(ks_stat(y, s), 5)}


def feature_paths(data, tag="v1"):
    """v1: features.parquet; v2: v1 + features_v2.parquet (v2 là tập mở rộng, nên giữ cả 8 cột v1)."""
    p = Path(data).parent
    return [p / "features.parquet"] + ([p / "features_v2.parquet"] if tag == "v2" else [])


def load(data, feat_path, splits):
    """feat_path: một đường dẫn hoặc danh sách parquet, join theo SK_ID_CURR."""
    df = pd.read_csv(Path(data) / "application_train.csv")
    for f in ([feat_path] if isinstance(feat_path, (str, Path)) else feat_path):
        df = df.merge(pd.read_parquet(f), on="SK_ID_CURR", how="left")
    return {k: df[df["SK_ID_CURR"].isin(pd.read_csv(splits / f"{k}.csv")["SK_ID_CURR"])].reset_index(drop=True)
            for k in ("train", "valid")}  # cố ý không nạp test


def main(data, feat_path, tag="v1"):
    sfx = "" if tag == "v1" else "_" + tag
    d = load(data, feat_path, ROOT / "data" / "splits")
    cols = [c for c in d["train"].columns if c not in ("SK_ID_CURR", "TARGET")]
    m = fit_scorecard(d["train"], d["train"]["TARGET"], cols)
    out = ROOT / "reports"
    points_table(m).to_csv(out / f"scorecard_table{sfx}.csv", index=False)
    res = {"model": "scorecard WoE + logistic regression", "pdo": PDO, "base_score": BASE_SCORE, "base_odds": BASE_ODDS,
           "iv_min": IV_MIN, "iv_max": IV_MAX, "corr_max": CORR_MAX, "n_candidate": len(cols),
           "n_selected": len(m["sel"]), "selected": m["sel"],
           "valid": metrics(d["valid"]["TARGET"], score(m, d["valid"])),
           "train": metrics(d["train"]["TARGET"], score(m, d["train"]))}
    (out / f"scorecard{sfx}_valid.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n_candidate", "n_selected", "valid", "train")}))


if __name__ == "__main__":
    data = os.environ.get("HC_DATA")
    if not data:
        sys.exit("Đặt HC_DATA tới thư mục chứa application_train.csv")
    tag = "v2" if "v2" in sys.argv[1:] else "v1"  # python scripts/scorecard.py [v2]
    main(data, os.environ.get("HC_FEATURES") or feature_paths(data, tag), tag)
