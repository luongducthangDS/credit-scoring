# Credit Scoring — scorecard vs LightGBM trên Home Credit

Chấm điểm tín dụng tiêu dùng trên Home Credit Default Risk (Kaggle, ~307k hồ sơ, 7 bảng). Mục tiêu: SQL feature engineering,
scorecard giải thích được, challenger LightGBM, đánh giá bằng Gini/KS/PSI và chọn ngưỡng theo tỷ lệ duyệt. Nguồn dữ liệu, license: `docs/DATA.md`.

## Kiến trúc

```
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

| | Scorecard | LightGBM | Nguồn |
|---|---|---|---|
| Gini valid | 0.496 | 0.534 | `reports/scorecard_valid.json`, `reports/lgbm_valid.json` |
| Gini test | 0.507 | 0.540 | `reports/test_final.json` |
| KS test | 0.379 | 0.404 | `reports/test_final.json` |
| AUC test | 0.754 | 0.770 | `reports/test_final.json` |
| PSI điểm train vs test | 0.0002 | 0.0003 | `reports/test_final.json` |
| Số biến | 28 | 128 | `reports/scorecard_valid.json`, `reports/lgbm_valid.json` |

Bad rate nhóm được duyệt trên valid (nền 0.0807), `reports/cutoff.json`, ảnh `reports/cutoff.png`:

| Tỷ lệ duyệt | Scorecard | LightGBM |
|---|---|---|
| 50% | 0.0301 | 0.0267 |
| 60% | 0.0349 | 0.0320 |
| 70% | 0.0413 | 0.0388 |
| 80% | 0.0504 | 0.0479 |

Bad rate theo decile điểm trên test: `reports/test_final.json` (decile thấp nhất: scorecard 0.261, LightGBM 0.281; cao nhất: 0.013 và 0.010).
LightGBM dùng valid để early stopping nên số valid của nó hơi lạc quan; số test là số công bằng.

## Quyết định

Chọn **scorecard** cho production, giữ LightGBM làm challenger. LightGBM hơn 0.033 Gini trên test (0.540 vs 0.507) và KS hơn 0.026.
Scorecard đổi lại: 28 biến, mỗi bin có điểm cộng trừ đọc được, dễ giải trình cho team rủi ro/audit và dễ giám sát; PSI cả hai đều rất thấp
nên ổn định không phải điểm phân biệt. Tại duyệt 70%, LightGBM chỉ giảm bad rate từ 0.0413 xuống 0.0388. Nếu team chấp nhận
mô hình hộp đen kèm SHAP (`reports/shap_top20.csv`) và có quy trình kiểm soát, LightGBM là lựa chọn hợp lý. Đây là nhận định từ dữ liệu này, không phải khuyến nghị đã kiểm trên danh mục thật.

## Hạn chế

- Không có ngày nộp hồ sơ → không validate out-of-time; PSI ở đây là train vs test cùng thời kỳ nên gần 0 là điều dễ hiểu, không chứng minh ổn định theo thời gian.
- Dữ liệu Home Credit (nhiều nước), không phải khách hàng Việt Nam.
- Không reject inference: chỉ có nhãn của hồ sơ đã được duyệt, bad rate "nhóm bị từ chối" chỉ là phép tính trên mẫu đã có nhãn.
- Chỉ 8 feature SQL; tuning LightGBM nhỏ (6 cấu hình); không có `run_all`, mỗi bước chạy bằng script riêng.

## 5 câu hỏi phỏng vấn

1. **Vì sao scorecard cho production?** Gini kém 0.033 nhưng giải thích từng biến/bin, dễ audit; xem bảng "Quyết định".
2. **Ngưỡng cắt đặt thế nào?** Chọn theo tỷ lệ duyệt mục tiêu rồi đọc bad rate nhóm được duyệt (bảng trên); quyết định cuối cân lợi nhuận/khẩu vị rủi ro, ngoài phạm vi dữ liệu này.
3. **Mô hình có ổn định không?** PSI train vs test ~0.0002–0.0003, nhưng chỉ cùng thời kỳ; chưa kiểm out-of-time nên chưa kết luận về drift.
4. **Làm sao tránh rò rỉ/chọn theo test?** Chia một lần, seed 42, id commit sẵn; chọn biến, bin, tham số chỉ trên train/valid; test chạy một lần (`final_test.py` từ chối chạy lại). Biến IV > 0.5 bị loại vì nghi rò rỉ.
5. **Vì sao WoE/IV?** WoE cho quan hệ đơn điệu, xử lý thiếu thành bin riêng, logistic trên WoE ra bảng điểm (PDO 20, 600 điểm tại odds 50:1); IV lọc biến yếu (<0.02).
