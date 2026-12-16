"""C1: kiểm tra/tải 7 CSV Home Credit vào HC_DATA, rồi sinh reports/data_profile.json.

Nguồn mirror (không cần đăng nhập): HuggingFace Rohanerk/home-credit-default-risk (MIT). Xem docs/DATA.md.
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "../../_night/cache/credit-scoring/home-credit"
TABLES = ["application_train", "bureau", "bureau_balance", "previous_application",
          "installments_payments", "POS_CASH_balance", "credit_card_balance"]
MIRROR = "https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/resolve/main/{}.csv"
KAGGLE_HELP = ("Tải tay: kaggle competitions download -c home-credit-default-risk "
               "(cần chấp nhận luật cuộc thi), giải nén 7 CSV vào {}")


def data_dir(start=ROOT):
    """HC_DATA nếu có; không thì tìm lên các thư mục cha một thư mục `_night/cache/credit-scoring/home-credit` hoặc
    `cache/credit-scoring/home-credit` (chạy được cả ở worktree `_night/wt/...`); không thấy thì dùng DEFAULT_DIR."""
    if os.environ.get("HC_DATA"):
        return Path(os.environ["HC_DATA"]).resolve()
    for p in [Path(start).resolve(), *Path(start).resolve().parents]:
        for rel in ("_night/cache/credit-scoring/home-credit", "cache/credit-scoring/home-credit"):
            if (p / rel).is_dir():
                return p / rel
    return DEFAULT_DIR.resolve()


def missing(d):
    return [t for t in TABLES if not (Path(d) / f"{t}.csv").exists()]


def download(d, names):
    Path(d).mkdir(parents=True, exist_ok=True)
    for t in names:
        tmp = Path(d) / f"{t}.csv.part"
        print(f"tải {t} ...", flush=True)
        urllib.request.urlretrieve(MIRROR.format(t), tmp)
        tmp.rename(Path(d) / f"{t}.csv")  # đổi tên sau cùng: file dở không bị coi là đủ


def profile(d, n_top=20):
    """Số dòng mỗi bảng, tỷ lệ TARGET=1, top cột thiếu nhiều nhất (toàn bộ bảng, mọi cột)."""
    con = duckdb.connect()
    out = {"rows": {}, "target_rate": None, "top_missing": []}
    miss = []
    for t in TABLES:
        src = f"read_csv_auto('{(Path(d) / (t + '.csv')).as_posix()}', sample_size=-1)"
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
        sel = ", ".join(f'count(*) - count("{c}")' for c in cols)
        n, *nulls = con.execute(f"SELECT count(*), {sel} FROM {src}").fetchone()
        out["rows"][t] = n
        miss += [{"table": t, "column": c, "missing_rate": k / n} for c, k in zip(cols, nulls) if n]
        if t == "application_train":
            out["target_rate"] = con.execute(f"SELECT avg(TARGET) FROM {src}").fetchone()[0]
    out["top_missing"] = sorted(miss, key=lambda m: -m["missing_rate"])[:n_top]
    return out


def main():
    d = data_dir()
    lack = missing(d)
    if lack:
        print("thiếu:", lack)
        try:
            download(d, lack)
        except Exception as e:  # mạng/mirror hỏng
            print("mirror lỗi:", e, file=sys.stderr)
        lack = missing(d)
        if lack:
            print(KAGGLE_HELP.format(d), file=sys.stderr)
            return 1
    p = profile(d)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "data_profile.json").write_text(json.dumps(p, indent=2), encoding="utf-8")
    print("ok: reports/data_profile.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
