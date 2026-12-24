# Credit Scoring — scorecard vs LightGBM trên Home Credit

Chấm điểm tín dụng tiêu dùng trên Home Credit Default Risk (Kaggle, ~307k hồ sơ, 7 bảng). Mục tiêu: SQL feature engineering,
scorecard giải thích được, challenger LightGBM, đánh giá bằng Gini/KS/PSI và chọn ngưỡng theo tỷ lệ duyệt. Nguồn dữ liệu, license: `docs/DATA.md`.

## Dùng thử

Demo cloud: https://credit-scoring-demo.onrender.com (Render free, ngủ sau 15 phút không dùng; lần mở đầu chờ khoảng 1 phút).

Công cụ chấm điểm hồ sơ vay bằng scorecard v2: nhập 1 hồ sơ (có 3 hồ sơ mẫu) hoặc tải CSV chấm hàng loạt, nhận điểm, PD, quyết định theo ngưỡng
duyệt 50/60/70/80% và các lý do mất điểm chính. Chế độ demo: bảng điểm đã huấn luyện sẵn (`reports/scorecard_table_v2.csv`, ngưỡng `reports/cutoff_v2.json`),
không cần khoá API, không lưu dữ liệu người dùng. Hồ sơ mẫu là dữ liệu tổng hợp (`data/sample_applicants.csv`, sinh bởi `scripts/serve_data.py`), không phải hồ sơ thật.

| Một hồ sơ (390 px) | Hàng loạt (390 px) |
|---|---|
| ![](docs/img/one_390.png) | ![](docs/img/batch_390.png) |

RAM: đo 19/12 bằng `docker run --memory=512m --memory-swap=512m` (image `python:3.12-slim`, không OOM): sau khi gọi `/`, `/api/meta` và 8 lần `/api/batch` (30 hồ sơ mẫu), `docker stats` 36,5 MiB, đỉnh cgroup (`memory.peak`) 43,6 MB. Số đo tay, không có file report; đo lại nếu đổi app.

## Kiến trúc

```
`python -m cs.run_all` = get_data → features v1+v2 → split (dùng id đã commit) → scorecard/lgbm v1,v2 → cutoff (không final_test)
CSV thô (HC_DATA, ngoài repo)
  └─ scripts/get_data.py ──► reports/data_profile.json
  └─ sql/features.sql (DuckDB) ◄─ scripts/build_features.py ─► features.parquet (cache, 8 feature, 1 dòng/SK_ID_CURR)
  └─ scripts/split.py ──► data/splits/{train,valid,test}.csv (60/20/20, seed 42)
        ├─ scripts/scorecard.py ─► reports/scorecard_table.csv, scorecard_valid.json
        ├─ scripts/lgbm.py ──────► reports/lgbm_valid.json, shap_top20.csv
        ├─ scripts/cutoff.py (valid) ─► reports/cutoff.json, cutoff.png
        └─ scripts/final_test.py (test, chạy 1 lần) ─► reports/test_final.json
```

## Kết quả

| | Scorecard v1 | Scorecard v2 | LightGBM v1 | LightGBM v2 | Nguồn |
|---|---|---|---|---|---|
| Gini valid | 0.496 | 0.516 | 0.534 | 0.557 | `reports/v1_vs_v2_valid.json` |
| Gini test | 0.507 | 0.528 | 0.540 | 0.563 | `reports/test_final.json`, `reports/test_final_v2.json` |
| KS test | 0.379 | 0.398 | 0.404 | 0.428 | như trên |
| AUC test | 0.754 | 0.764 | 0.770 | 0.782 | như trên |
| PSI điểm train vs test | 0.0002 | 0.0003 | 0.0003 | 0.0005 | như trên |
| Số biến | 28 | 43 | 128 | 155 | `reports/scorecard_valid.json`, `reports/scorecard_v2_valid.json`, `reports/lgbm_valid.json`, `reports/lgbm_v2_valid.json` |

v2 = 8 feature v1 + 27 feature mới (`sql/features_v2.sql`, có window function). **Lưu ý trung thực:** test đã được xem một lần với v1 trước khi làm v2,
nên số test v2 có thể hơi lạc quan (feature v2 chọn bằng train/valid, nhưng người làm đã biết mức test của v1). Test v2 chạy đúng một lần (`scripts/final_test.py --tag v2`);
`test_final.json` của v1 không đổi. Bảng cutoff bên dưới vẫn là v1.

Bad rate nhóm được duyệt trên valid (nền 0.0807), `reports/cutoff.json`, ảnh `reports/cutoff.png`:

| Tỷ lệ duyệt | Scorecard | LightGBM |
|---|---|---|
| 50% | 0.0301 | 0.0267 |
| 60% | 0.0349 | 0.0320 |
| 70% | 0.0413 | 0.0388 |
| 80% | 0.0504 | 0.0479 |

Bad rate theo decile điểm trên test: `reports/test_final.json` (v1, decile thấp nhất: scorecard 0.261, LightGBM 0.281; cao nhất: 0.013 và 0.010; v2: 0.271, 0.295; 0.012, 0.010, theo `test_final_v2.json`).
LightGBM dùng valid để early stopping nên số valid của nó hơi lạc quan; số test là số công bằng.

## Quyết định

Chọn **scorecard (v2)** cho production, giữ LightGBM v2 làm challenger; quyết định không đổi so với v1. Feature v2 nâng cả hai mô hình
(Gini test scorecard 0.507 → 0.528, LightGBM 0.540 → 0.563). LightGBM v2 vẫn hơn 0.036 Gini trên test (0.563 vs 0.528; v1: 0.033) và KS hơn 0.030.
Scorecard đổi lại: 43 biến (v2), mỗi bin có điểm cộng trừ đọc được, dễ giải trình cho team rủi ro/audit và dễ giám sát; PSI cả hai đều rất thấp
nên ổn định không phải điểm phân biệt. Tại duyệt 70% (bảng cutoff, v1), LightGBM chỉ giảm bad rate từ 0.0413 xuống 0.0388. Nếu team chấp nhận
mô hình hộp đen kèm SHAP (`reports/shap_top20.csv`) và có quy trình kiểm soát, LightGBM là lựa chọn hợp lý. Đây là nhận định từ dữ liệu này, không phải khuyến nghị đã kiểm trên danh mục thật.

## Hạn chế

- Không có ngày nộp hồ sơ → không validate out-of-time; PSI ở đây là train vs test cùng thời kỳ nên gần 0 là điều dễ hiểu, không chứng minh ổn định theo thời gian.
- Dữ liệu Home Credit (nhiều nước), không phải khách hàng Việt Nam.
- Không reject inference: chỉ có nhãn của hồ sơ đã được duyệt, bad rate "nhóm bị từ chối" chỉ là phép tính trên mẫu đã có nhãn.
- Tuning LightGBM nhỏ (6 cấu hình); cutoff chưa tính lại cho v2; `python -m cs.run_all` chạy lại mọi bước trừ `final_test` (test khoá chạy tay một lần theo tag).

## 5 câu hỏi phỏng vấn

1. **Vì sao scorecard cho production?** Gini kém 0.036 (v2) nhưng giải thích từng biến/bin, dễ audit; xem bảng "Quyết định".
2. **Ngưỡng cắt đặt thế nào?** Chọn theo tỷ lệ duyệt mục tiêu rồi đọc bad rate nhóm được duyệt (bảng trên); quyết định cuối cân lợi nhuận/khẩu vị rủi ro, ngoài phạm vi dữ liệu này.
3. **Mô hình có ổn định không?** PSI train vs test ~0.0002–0.0003, nhưng chỉ cùng thời kỳ; chưa kiểm out-of-time nên chưa kết luận về drift.
4. **Làm sao tránh rò rỉ/chọn theo test?** Chia một lần, seed 42, id commit sẵn; chọn biến, bin, tham số chỉ trên train/valid; test chạy một lần (`final_test.py` từ chối chạy lại). Biến IV > 0.5 bị loại vì nghi rò rỉ.
5. **Vì sao WoE/IV?** WoE cho quan hệ đơn điệu, xử lý thiếu thành bin riêng, logistic trên WoE ra bảng điểm (PDO 20, 600 điểm tại odds 50:1); IV lọc biến yếu (<0.02).
