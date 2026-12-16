# PROGRESS

- 2026-12-16: khởi tạo repo, PRD + TASKS.
- 2026-12-16 C1 xong: `scripts/get_data.py` (kiểm/tải mirror HF Rohanerk, profile bằng DuckDB), `docs/DATA.md`, `reports/data_profile.json`
  sinh từ dữ liệu thật (tải về `_night/cache/credit-scoring/home-credit`). Test fixture: `tests/test_get_data.py`.
  Gotcha: mặc định `HC_DATA` trong AGENTS.md (`../../_night/cache/...`) tính từ worktree `_night/wt/credit-scoring` sẽ ra `_night/_night/...`;
  khi chạy ở worktree đặt `HC_DATA` tường minh. Hiện chưa có `docs/RULES.md`. Next: C2.
