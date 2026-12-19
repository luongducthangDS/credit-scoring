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

## Vòng 2 (17/12): nâng cấp feature, giữ test trung thực
Bối cảnh: v1 chỉ có 8 feature SQL, dùng 5/7 bảng (chưa dùng `previous_application`, `credit_card_balance`) và SQL chưa có window function
dù PRD yêu cầu. Test khoá đã được xem MỘT lần với v1. Mọi việc dưới đây chỉ được chọn feature/bin/tham số bằng train + valid.

- [x] **C9 Feature v2 (SQL)**: tạo `sql/features_v2.sql` (giữ nguyên v1). Dùng thêm `previous_application` (tỷ lệ bị từ chối, chênh lệch tiền đề nghị/được duyệt),
  `credit_card_balance` (mức sử dụng hạn mức, DPD tối đa), và thêm từ `bureau` (tổng dư nợ, số khoản quá hạn). BẮT BUỘC ≥ 3 chỗ dùng window function
  (`OVER`): ví dụ xu hướng trễ hạn 3 tháng so với 12 tháng, N kỳ trả gần nhất bằng `row_number`, `rank`/`lag` trên chuỗi khoản vay.
  Tổng ≥ 25 feature. Chỉ dùng thông tin trước ngày nộp hồ sơ (`DAYS_* <= 0`), ghi rõ cách kiểm rò rỉ trong `docs/DATA.md`.
  Test fixture nhỏ tự sinh cho từng nhóm feature, kể cả ca biên (không có lịch sử, một kỳ duy nhất).
- [x] **C10 Train lại v2 (chỉ train/valid)**: scorecard v2 và LightGBM v2 trên features v2, xuất `reports/scorecard_v2_valid.json`, `reports/lgbm_v2_valid.json`
  và bảng so với v1 trên valid. KHÔNG đọc test. Mức tăng Gini valid dưới 0.005 thì nói thẳng là không đáng kể, đừng tô vẽ. Tối đa 10 cấu hình LightGBM.
- [x] **C11 Test v2 và README**: thêm `--tag` cho `scripts/final_test.py` (mặc định `v1`, giữ guard "chạy một lần" theo từng tag), chạy `--tag v2` đúng một lần →
  `reports/test_final_v2.json`; `test_final.json` của v1 KHÔNG đổi. README: bảng v1 và v2 cạnh nhau, ghi rõ test từng được xem với v1 trước khi làm v2
  nên số test v2 có thể hơi lạc quan; cập nhật đoạn "Quyết định" bằng số mới (nếu quyết định đổi thì nói vì sao).
- [x] **C12 Một lệnh chạy lại + kiểm số**: `python -m cs.run_all` chạy get_data → features → split(đọc id đã commit) → scorecard → lgbm → cutoff (KHÔNG chạy final_test).
  Test smoke trên fixture. Thêm test đọc `reports/*.json` và so với các con số trong README. Sửa mặc định `HC_DATA` trong AGENTS.md
  (đang sai khi chạy trong worktree `_night`: ra `_night/_night/...`): ưu tiên biến môi trường, nếu không có thì tìm lên các thư mục cha.

- [~] **S0 Sản phẩm dùng thử (user yêu cầu 19/12, ưu tiên trên mọi việc khác)** Công cụ chấm điểm hồ sơ vay: form nhập hồ sơ (có hồ sơ mẫu), trả điểm scorecard, PD, quyết định theo cutoff, các lý do giảm điểm chính; tải CSV nhiều hồ sơ để chấm hàng loạt và tải kết quả về; trang mô tả model và giới hạn (fairness, dữ liệu). Yêu cầu chung: FastAPI + HTML/JS thuần (không Streamlit cho demo public), giao diện tiếng Việt, dùng được ở 390 px, chạy được không cần khoá API trả tiền (thiếu khoá thì chế độ demo dùng model/dữ liệu mở hoặc kết quả đã chạy, ghi rõ trên giao diện), có dữ liệu mẫu bấm là chạy, không lưu dữ liệu người dùng. Test API bằng TestClient; mở bằng Playwright, xem console, chụp ảnh vào `docs/img/`. Đích deploy: Render free (512 MB RAM, 0,1 CPU, ngủ sau 15 phút, khởi động lại ~1 phút): app phải chạy dưới 512 MB, đo RAM bằng `docker run --memory=512m` rồi ghi số vào README. Dockerfile đọc biến `$PORT` để cùng image chạy được trên Render, Cloud Run, Koyeb, Railway; có `/healthz`. README: mục "Dùng thử" đặt link demo cloud ở đầu (để `TODO: link` tới khi deploy) và ảnh chụp; không hướng dẫn người dùng cuối chạy local. Khoá API (nếu có) chỉ đọc từ biến môi trường của nền tảng. Deploy thật, tạo tài khoản, push là việc user (hoặc phiên ban ngày được user cho phép) làm, không phải bộ chạy đêm.

  - S0 làm 19/12 (đêm): xong app FastAPI + UI + test + ảnh + Dockerfile. CÒN: đo RAM bằng `docker run --memory=512m` (daemon tắt), điền link demo, deploy (việc user).
    Fairness: xong 19/12 (`scripts/fairness.py` → `reports/fairness_v2.json`, hiện trên trang Mô hình). Nhãn tiếng Việt: xong 19/12 (test `test_every_card_feature_has_vietnamese_label`).
