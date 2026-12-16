"""C2: chạy sql/features.sql bằng DuckDB đọc thẳng CSV trong HC_DATA, ghi features.parquet vào thư mục cache (không commit)."""
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from get_data import TABLES, data_dir, missing  # noqa: E402


def build(d, out, sql_file="features.sql"):
    con = duckdb.connect()
    for t in TABLES:  # view, không nạp vào pandas
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_csv_auto('{(Path(d) / (t + '.csv')).as_posix()}', sample_size=-1)")
    sql = (ROOT / "sql" / sql_file).read_text(encoding="utf-8")
    con.execute(f"COPY ({sql}) TO '{Path(out).as_posix()}' (FORMAT parquet)")
    return con.execute(f"SELECT * FROM read_parquet('{Path(out).as_posix()}')").df()


def main():
    d = data_dir()
    if missing(d):
        print("thiếu CSV, chạy scripts/get_data.py trước", file=sys.stderr)
        return 1
    v2 = "v2" in sys.argv[1:]  # python scripts/build_features.py v2
    out = d.parent / ("features_v2.parquet" if v2 else "features.parquet")
    df = build(d, out, "features_v2.sql" if v2 else "features.sql")
    print(f"{out}: {len(df)} dòng, {df.shape[1] - 1} feature")
    return 0


if __name__ == "__main__":
    sys.exit(main())
