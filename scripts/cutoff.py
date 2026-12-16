"""C7: đường tỷ lệ duyệt vs bad rate trên VALID cho scorecard và LightGBM; bảng tại 50/60/70/80% duyệt.
Duyệt = điểm >= ngưỡng (điểm cao = ít rủi ro). Không đụng test. Ghi reports/cutoff.json + reports/cutoff.png."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lgbm import fit_lgbm, prep  # noqa: E402
from scorecard import fit_scorecard, load, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (0.5, 0.6, 0.7, 0.8)


def approval_curve(y, s, grid=100):
    """Trả về (ngưỡng điểm, tỷ lệ duyệt thực, bad rate trong nhóm duyệt) tại `grid` mức duyệt 1/grid..1.
    Tỷ lệ duyệt thực tính theo s >= ngưỡng nên điểm trùng nhau không làm lệch."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    desc = np.sort(s)[::-1]
    rows = []
    for k in range(1, grid + 1):
        cut = desc[max(int(np.ceil(len(s) * k / grid)) - 1, 0)]
        ok = s >= cut
        rows.append((float(cut), float(ok.mean()), float(y[ok].mean())))
    return rows


def table(y, s, targets=TARGETS):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    base = float(y.mean())
    out = []
    for t in targets:
        cut = np.sort(s)[::-1][int(np.ceil(len(s) * t)) - 1]
        ok = s >= cut
        bad_ok = float(y[ok].mean())
        out.append({"target_approval": t, "cutoff_score": round(float(cut), 5), "approval_rate": round(float(ok.mean()), 5),
                    "bad_rate_approved": round(bad_ok, 5), "bad_rate_rejected": round(float(y[~ok].mean()), 5) if (~ok).any() else None,
                    "bad_captured_in_reject": round(1 - float(y[ok].sum() / y.sum()), 5), "lift_vs_no_model": round(base / bad_ok, 3)})
    return out


def plot(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, c in curves.items():
        ax.plot([r[1] * 100 for r in c], [r[2] * 100 for r in c], label=name)
    for t in TARGETS:
        ax.axvline(t * 100, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("Tỷ lệ duyệt (%)"); ax.set_ylabel("Bad rate nhóm được duyệt (%)"); ax.set_title("Duyệt vs nợ xấu (valid)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main(data, feat_path):
    d = load(data, feat_path, ROOT / "data" / "splits")
    tr, va = d["train"], d["valid"]
    cols = [c for c in tr.columns if c not in ("SK_ID_CURR", "TARGET")]
    y = va["TARGET"]
    sc = fit_scorecard(tr, tr["TARGET"], cols)
    s_sc = score(sc, va)
    best = json.loads((ROOT / "reports" / "lgbm_valid.json").read_text(encoding="utf-8"))["best"]["params"]
    model, _, _, _ = fit_lgbm(tr, va, cols, configs=[best])
    _, Xv = prep(tr, va, cols)
    s_lg = -model.predict(Xv, num_iteration=model.best_iteration)
    res = {"set": "valid", "n": len(va), "bad_rate": round(float(y.mean()), 5),
           "note": "LightGBM dùng valid cho early stopping nên số trên valid hơi lạc quan; scorecard không dùng valid để fit.",
           "scorecard": table(y, s_sc), "lightgbm": table(y, s_lg)}
    (ROOT / "reports" / "cutoff.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    plot({"Scorecard": approval_curve(y, s_sc), "LightGBM": approval_curve(y, s_lg)}, ROOT / "reports" / "cutoff.png")
    print(json.dumps({k: [(r["target_approval"], r["bad_rate_approved"]) for r in res[k]] for k in ("scorecard", "lightgbm")}))


if __name__ == "__main__":
    data = os.environ.get("HC_DATA")
    if not data:
        sys.exit("Đặt HC_DATA tới thư mục chứa application_train.csv")
    main(data, os.environ.get("HC_FEATURES", str(Path(data).parent / "features.parquet")))
