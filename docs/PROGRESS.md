# PROGRESS

- 2026-12-16: khởi tạo repo, PRD + TASKS.
- 2026-12-16 C1 xong: `scripts/get_data.py` (kiểm/tải mirror HF Rohanerk, profile bằng DuckDB), `docs/DATA.md`, `reports/data_profile.json`
  sinh từ dữ liệu thật (tải về `_night/cache/credit-scoring/home-credit`). Test fixture: `tests/test_get_data.py`.
  Gotcha: mặc định `HC_DATA` trong AGENTS.md (`../../_night/cache/...`) tính từ worktree `_night/wt/credit-scoring` sẽ ra `_night/_night/...`;
  khi chạy ở worktree đặt `HC_DATA` tường minh. Hiện chưa có `docs/RULES.md`. Next: C2.
- 2026-12-16 C2 xong: `sql/features.sql` + `scripts/build_features.py` (DuckDB view trên CSV, COPY ra parquet). 8 feature:
  inst_late_3m/6m/12m, inst_underpaid_ratio, bureau_max_dpd_status, pos_max_dpd, pos_months_late, bureau_open_loans.
  Chạy thật: 307511 dòng → `<HC_DATA>/../features.parquet` (không commit). Test fixture: `tests/test_features.py`.
  Quy ước: tháng = 30 ngày tính từ DAYS_INSTALMENT; kỳ chưa có ngày trả không tính là trễ nhưng tính vào "trả thiếu".
  Chạy ~2 phút trên máy này. Next: C3.
