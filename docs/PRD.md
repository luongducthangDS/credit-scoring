# PRD — Credit Scoring cho vay tiêu dùng

## Vì sao làm
Portfolio hiện tại gần như toàn LLM/agent. Vị trí Data Scientist ở công ty tài chính tiêu dùng (vd F88) và SQL Developer
cần bằng chứng: SQL feature engineering trên nhiều bảng, mô hình rủi ro giải thích được, và đánh giá bằng ngôn ngữ của
team rủi ro (Gini, KS, PSI, chọn ngưỡng theo tỷ lệ duyệt / nợ xấu).

## Người đọc
Trưởng nhóm rủi ro / data scientist phỏng vấn. Họ hỏi: "vì sao chọn mô hình này cho production", "ngưỡng cắt đặt thế nào",
"mô hình có ổn định không".

## Dữ liệu
Home Credit Default Risk (Kaggle, 2018): `application_train.csv` (~307k hồ sơ, TARGET 1 = trễ hạn) + bureau, bureau_balance,
previous_application, installments_payments, POS_CASH_balance, credit_card_balance. Khách hàng ít lịch sử tín dụng, gần bối cảnh
cho vay tiêu dùng ở Việt Nam. Hạn chế: không có ngày nộp hồ sơ → không validate out-of-time; phải ghi rõ trong README.
Giấy phép: luật cuộc thi Kaggle (dùng cho học tập/không thương mại) — ghi trong `docs/DATA.md`.

## Phạm vi
1. Tầng feature bằng SQL (DuckDB) với window function trên lịch sử trả góp, một dòng mỗi `SK_ID_CURR`.
2. Scorecard: WoE binning + lọc IV + logistic regression → bảng điểm (PDO 20, 600 điểm tại odds 50:1).
3. Challenger: LightGBM + SHAP.
4. Đánh giá: AUC, Gini, KS trên valid; trên test khoá chạy một lần; PSI phân phối điểm train vs test; bad rate theo decile.
5. Chọn ngưỡng: đường tỷ lệ duyệt vs tỷ lệ nợ xấu; bảng tại tỷ lệ duyệt 50/60/70/80%.
6. README: quyết định chọn mô hình nào cho production và vì sao, với số liệu.

## Ngoài phạm vi
API, Docker, MLflow, dashboard, Kafka/Feast, AutoML, tuning lớn. Reject inference chỉ nhắc trong phần hạn chế.

## Tiêu chí xong
- `pytest -q` xanh không cần dữ liệu thật.
- `python -m cs.run_all` (hoặc tương đương) tái tạo mọi file trong `reports/` từ dữ liệu thô.
- README có bảng so sánh scorecard vs LightGBM (Gini, KS, PSI) trỏ tới `reports/*.json`, và đoạn "Quyết định" ≤ 8 dòng.
