# credit-scoring — luật cho agent

- Đọc `docs/PRD.md` rồi `docs/TASKS.md`. Làm việc mở trên cùng trước.
- Dữ liệu thô KHÔNG nằm trong repo. Đường dẫn lấy từ biến môi trường `HC_DATA`;
  không có thì `scripts/get_data.py:data_dir()` tìm lên các thư mục cha một thư mục `_night/cache/credit-scoring/home-credit` (hoặc `cache/credit-scoring/home-credit`),
  chạy được cả ở worktree `_night/wt/...`. Các script riêng lẻ (scorecard, lgbm, cutoff, final_test, split) vẫn đòi `HC_DATA` tường minh; `python -m cs.run_all` thì không.
- Test không được cần dữ liệu thật: dùng fixture CSV nhỏ tự sinh trong `tests/`. `pytest -q` phải chạy < 60 giây.
- Tập test khoá: chia một lần (seed cố định), lưu id vào `data/splits/` (commit), không dùng test để chọn feature, binning hay tham số.
  Chỉ chạy trên test ở việc C6, một lần.
- Không ghi số nào chưa tự chạy ra. Mọi số trong README phải trỏ tới file `reports/*.json` sinh ra nó.
- Giữ đơn giản: script Python + SQL (DuckDB), không API, không Docker, không MLflow, không notebook bắt buộc.
- Commit nhỏ, mỗi việc một commit, message tiếng Việt hoặc Anh đều được.

## Nhật ký 19/12 (S0)
- App dùng thử: `app/` (FastAPI) + `Dockerfile` + `requirements-app.txt`; chạy thử `uvicorn app.main:app`. Chi tiết `docs/PROGRESS.md`, việc còn lại trong `docs/TASKS.md` (S0).
- Docker: đã build + đo RAM 512 MB (đỉnh 43,6 MB); chưa deploy. Dockerfile phải COPY mọi file `app/main.py` đọc lúc import (đã từng thiếu `fairness_v2.json`).
- 19/12: fairness đã đo (`reports/fairness_v2.json`); còn deploy (user).
