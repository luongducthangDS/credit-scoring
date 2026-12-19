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
- 2026-12-16 C3 xong: `scripts/split.py` (train_test_split 2 lần, seed 42, stratify TARGET) → `data/splits/{train,valid,test}.csv`
  (chỉ SK_ID_CURR, commit). Chạy thật: 184506/61502/61503, bad rate 0.08073 mỗi tập. Test: `tests/test_split.py`.
  Test khoá từ đây: chỉ dùng ở C6. Next: C4.
- 2026-12-16 C4 xong: `scripts/scorecard.py` (tự viết WoE vì optbinning không cài được; numeric 10 bin quantile, mỗi bin ≥5%, NaN thành bin riêng;
  categorical nhóm hiếm <1% → OTHER; làm mượt 0.5). Lọc IV trong [0.02, 0.5] (<0.02 không phân biệt, >0.5 nghi rò rỉ) rồi bỏ biến
  tương quan WoE ≥0.8. Chạy thật: 128 ứng viên (cột application_train + 8 feature SQL) → 28 biến; valid Gini 0.49606, KS 0.37501, AUC 0.74803
  (`reports/scorecard_valid.json`, bảng điểm `reports/scorecard_table.csv`). Chỉ nạp train+valid, không đụng test. Test: `tests/test_scorecard.py`.
  Chạy: `HC_DATA=<dir> python scripts/scorecard.py` (features.parquet mặc định ở `<HC_DATA>/../`, hoặc `HC_FEATURES`). Hàm `fit_scorecard/score` dùng lại ở C6.
  Next: C5.
- 2026-12-16 C5 xong: `scripts/lgbm.py` (6 cấu hình tay, early stopping 100 vòng trên valid, chọn theo valid AUC; cột categorical -> category theo train).
  Chạy thật: 128 cột đầu vào như scorecard (không lọc IV); cấu hình tốt nhất num_leaves 31, min_child 100, l2 10, lr 0.03, 630 vòng →
  valid Gini 0.53362, KS 0.4035, AUC 0.76681 (`reports/lgbm_valid.json`, đủ 6 cấu hình). `reports/shap_top20.csv`: mean|SHAP| trên mẫu 5000 dòng valid
  (seed 42); top: EXT_SOURCE_3/2/1. Chỉ nạp train+valid. Test: `tests/test_lgbm.py`. Hàm `fit_lgbm/prep` dùng lại ở C6. Next: C6.
- 2026-12-16 C6 xong: `scripts/final_test.py` chạy MỘT lần (từ chối chạy lại nếu `reports/test_final.json` đã có). Refit scorecard trên train; LightGBM
  refit cấu hình tốt nhất từ `lgbm_valid.json`. Test (61503 dòng): scorecard Gini 0.50735, KS 0.37862, PSI 0.00016; LightGBM Gini 0.53999, KS 0.40398,
  PSI 0.00026; kèm bad rate theo decile (`reports/test_final.json`). PSI = điểm train vs test, biên 10 bin theo phân vị train (LGBM: xác suất bad đảo dấu,
  train là điểm in-sample). Không sửa mô hình sau bước này. Test: `tests/test_final_test.py`. Next: C7.
- 2026-12-16 C7 xong: `scripts/cutoff.py` trên VALID (không đụng test): scorecard refit trên train, LightGBM refit cấu hình tốt nhất. Duyệt = điểm >= ngưỡng.
  Bad rate nhóm được duyệt tại 50/60/70/80% duyệt: scorecard 0.03011/0.03493/0.04132/0.05038; LightGBM 0.02667/0.03198/0.03884/0.04788
  (nền 0.08073) → `reports/cutoff.json`, `reports/cutoff.png`. Gotcha: LightGBM early stopping dùng valid nên số hơi lạc quan (ghi trong json).
  Test: `tests/test_cutoff.py`. Next: C8.
- 2026-12-16 C8 xong: `README.md` (sơ đồ, bảng kết quả trỏ tới `reports/*`, Quyết định: scorecard cho production, LightGBM hơn 0.033 Gini test; Hạn chế; 5 câu hỏi).
  Mọi số lấy từ reports/*.json. Chưa có `cs.run_all` như PRD nhắc (ghi trong Hạn chế). Hết việc trong TASKS.
- 2026-12-17 C9 xong: `sql/features_v2.sql` (27 feature mới: installments 6, previous_application 7, credit_card 7, bureau 7; 4 chỗ dùng window `OVER`:
  row_number x3, lag x1). `scripts/build_features.py v2` → `<cache>/features_v2.parquet` (chạy thật 307511 dòng, ~1,5 phút). v1 giữ nguyên.
  Test: `tests/test_features_v2.py` (ca biên: không lịch sử, một bản ghi, bản ghi sau mốc). Chưa train gì, chưa đụng test khoá. Next: C10.
- 2026-12-17 C10 xong: `python scripts/scorecard.py v2` / `scripts/lgbm.py v2` (v2 = 8 cột v1 + 27 cột v2, 155 ứng viên) rồi `scripts/compare_v2.py`.
  Valid: scorecard Gini 0.49606 -> 0.51602 (+0.01996, chọn 43 biến), LightGBM 0.53362 -> 0.55718 (+0.02356, 888 vòng, 6 cấu hình, cùng cấu hình tốt nhất).
  Cả hai vượt ngưỡng 0.005. Nguồn: `reports/scorecard_v2_valid.json`, `reports/lgbm_v2_valid.json`, `reports/v1_vs_v2_valid.json` (+ `scorecard_table_v2.csv`, `shap_top20_v2.csv`).
  Không đọc test. LightGBM early stopping dùng valid nên số valid hơi lạc quan (như v1). Test: `tests/test_compare_v2.py`. Next: C11.
- 2026-12-17 C11 xong: `scripts/final_test.py --tag <tag>` (mặc định v1; guard một lần theo tag, file `test_final_<tag>.json`). Chạy `--tag v2` đúng một lần:
  test Gini scorecard 0.52756, LightGBM 0.56315 (v1: 0.50735 / 0.53999), KS 0.39799 / 0.42844, PSI 0.00026 / 0.00046 (`reports/test_final_v2.json`). `test_final.json` v1 không đổi.
  README: bảng v1/v2 cạnh nhau, ghi chú test từng được xem với v1; quyết định vẫn là scorecard (LightGBM hơn 0.036 Gini). Cutoff vẫn v1. Next: C12.
- 2026-12-17 C12 xong: `cs/run_all.py` (`python -m cs.run_all`): get_data → features v1+v2 → split (giữ id đã commit, chỉ chia nếu chưa có) → scorecard/lgbm v1 và v2 → cutoff (v1) → `v1_vs_v2_valid.json`; KHÔNG chạy final_test.
  Cho smoke test, `run_all(data, root)` gán lại `ROOT` của các script sang thư mục tạm. `get_data.data_dir()` ưu tiên `HC_DATA`, không có thì tìm lên thư mục cha (sửa gotcha `_night/_night`); AGENTS.md đã cập nhật.
  Test: `tests/test_run_all.py` (smoke trên fixture tự sinh, tái dùng split, data_dir, và README khớp reports/*.json). Chưa chạy `run_all` trên dữ liệu thật (mất vài phút + sẽ ghi đè reports/ bằng kết quả tái tạo). Hết việc trong TASKS.
- 2026-12-19 S0 (một phần): `app/` (FastAPI, `/api/score`, `/api/batch`, `/api/meta`, `/healthz`, UI `app/static/index.html`), chấm bằng bảng điểm v2 đã commit
  (lệch nhẹ so với score() gốc: trung bình 0.1 điểm, tối đa 9.1 điểm, Gini valid từ bảng 0.51594 vs 0.51602; xem `reports/cutoff_v2.json`). `scripts/serve_data.py` sinh
  `reports/cutoff_v2.json` (trên valid) + `data/sample_applicants.csv` (tổng hợp). Test: `tests/test_app.py`. Ảnh `docs/img/`. Chưa đo RAM bằng docker, chưa deploy.
- 2026-12-19 S0 nhãn: thêm nhãn tiếng Việt cho 22 biến còn lại trong `app/main.py:LABELS`; test mọi biến của bảng điểm đều có nhãn. Còn: RAM docker (daemon tắt), fairness, deploy.
- 2026-12-19 S0 fairness: `scripts/fairness.py` đo trên valid (bảng điểm của app, ngưỡng 70% duyệt) theo giới tính, nhóm tuổi, học vấn, loại thu nhập → `reports/fairness_v2.json`.
  Kết quả: AIR (tỷ lệ duyệt / nhóm cao nhất) <0.8 ở nhiều nhóm, vd nam 0.787 so với nữ, <30 tuổi 0.532, Working 0.726; đây là chênh lệch kết quả, chưa kết luận phân biệt. Hiện trên trang Mô hình (ảnh `docs/img/about_fairness_390.png`). Test trong `tests/test_app.py`. Còn: RAM docker, deploy.
- 2026-12-19 S0 docker: build image OK; sửa Dockerfile thiếu `reports/fairness_v2.json` (container chết lúc import). Chạy `--memory=512m`: không OOM, /healthz, /, /api/meta, /api/batch x8 đều 200; docker stats 36,5 MiB, memory.peak 43,6 MB. Còn: link demo + deploy (việc user).
