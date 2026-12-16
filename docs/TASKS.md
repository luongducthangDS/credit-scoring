# TASKS — làm từ trên xuống, mỗi lượt đúng một việc

- [x] **C1 Dữ liệu**: `scripts/get_data.py` kiểm tra đủ 7 CSV trong `HC_DATA`; thiếu thì thử bản mirror công khai không cần đăng nhập
  (HuggingFace...), vẫn không có thì in hướng dẫn tải Kaggle và thoát mã ≠ 0. Viết `docs/DATA.md` (nguồn, license, kích thước).
  Sinh `reports/data_profile.json`: số dòng mỗi bảng, tỷ lệ TARGET=1, top 20 cột thiếu nhiều nhất.
- [x] **C2 SQL features**: thư mục `sql/` chạy bằng DuckDB đọc thẳng CSV (không nạp hết vào pandas). Tổng hợp các bảng phụ về
  `SK_ID_CURR`; có ít nhất: số kỳ trả trễ trong 3/6/12 tháng gần nhất, tỷ lệ trả thiếu, DPD tối đa từ bureau_balance/POS,
  số khoản vay đang mở. Ghi `features.parquet` vào thư mục cache (không commit). Test trên fixture nhỏ tự sinh kiểm từng feature đếm đúng.
- [x] **C3 Chia tập**: train/valid/test 60/20/20 stratified theo TARGET, seed 42, lưu id vào `data/splits/*.csv` (commit). Test khoá từ đây.
- [x] **C4 Scorecard**: binning (ưu tiên thư viện chuẩn như optbinning nếu cài được, không thì tự viết WoE gọn) trên train,
  lọc IV (ghi ngưỡng và lý do), logistic regression, quy ra điểm. Xuất `reports/scorecard_table.csv`, `reports/scorecard_valid.json` (AUC, Gini, KS).
- [x] **C5 LightGBM**: train trên train, early stopping trên valid. Xuất `reports/lgbm_valid.json` cùng metric, `reports/shap_top20.csv`.
  Không tuning lớn: tối đa 10 cấu hình, ghi lại hết.
- [x] **C6 Test khoá (một lần)**: cả hai mô hình trên test. `reports/test_final.json`: AUC, Gini, KS, PSI (điểm train vs test, 10 bin),
  bad rate theo decile. Không sửa mô hình sau bước này.
- [x] **C7 Ngưỡng cắt**: đường tỷ lệ duyệt vs bad rate cho cả hai mô hình trên valid; bảng tại 50/60/70/80% duyệt → `reports/cutoff.json` + ảnh PNG.
- [x] **C8 README**: kiến trúc 1 sơ đồ text, bảng kết quả (mọi số trỏ tới file report), đoạn "Quyết định" (chọn mô hình nào cho production,
  đổi lại mất bao nhiêu Gini, vì sao), "Hạn chế" (không OOT, dữ liệu không phải Việt Nam, không reject inference), 5 câu hỏi phỏng vấn có trả lời ngắn.
