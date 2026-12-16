# credit-scoring — luật cho agent

- Đọc `docs/PRD.md` rồi `docs/TASKS.md`. Làm việc mở trên cùng trước.
- Dữ liệu thô KHÔNG nằm trong repo. Đường dẫn lấy từ biến môi trường `HC_DATA`,
  mặc định `../../_night/cache/credit-scoring/home-credit` (tính từ gốc repo; worktree đêm thì dùng thư mục cache được giao trong prompt).
- Test không được cần dữ liệu thật: dùng fixture CSV nhỏ tự sinh trong `tests/`. `pytest -q` phải chạy < 60 giây.
- Tập test khoá: chia một lần (seed cố định), lưu id vào `data/splits/` (commit), không dùng test để chọn feature, binning hay tham số.
  Chỉ chạy trên test ở việc C6, một lần.
- Không ghi số nào chưa tự chạy ra. Mọi số trong README phải trỏ tới file `reports/*.json` sinh ra nó.
- Giữ đơn giản: script Python + SQL (DuckDB), không API, không Docker, không MLflow, không notebook bắt buộc.
- Commit nhỏ, mỗi việc một commit, message tiếng Việt hoặc Anh đều được.
