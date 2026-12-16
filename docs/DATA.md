# DATA

- Nguồn gốc: Kaggle "Home Credit Default Risk" (2018). Giấy phép theo luật cuộc thi Kaggle: chỉ dùng học tập/không thương mại.
- Mirror dùng để tải tự động (không cần đăng nhập): HuggingFace `Rohanerk/home-credit-default-risk` (card ghi MIT; đây là bản
  sao lại dữ liệu Kaggle nên điều kiện cuộc thi vẫn áp dụng) — `scripts/get_data.py`.
- Nơi lưu: `HC_DATA` (ngoài repo, không commit). Tải bằng `python scripts/get_data.py`; thiếu file mà mirror hỏng thì script in hướng dẫn Kaggle, exit 1.
- 7 bảng dùng: application_train, bureau, bureau_balance, previous_application, installments_payments, POS_CASH_balance, credit_card_balance.
- Kích thước CSV (theo mirror, byte): application_train 166.133.370; bureau 170.016.717; bureau_balance 375.592.889;
  previous_application 404.973.293; installments_payments 723.118.349; POS_CASH_balance 392.703.158; credit_card_balance 424.582.605 (~2,7 GB).
- Số dòng, tỷ lệ TARGET=1, cột thiếu nhiều: xem `reports/data_profile.json`.

## Feature v2 và kiểm rò rỉ (C9)
`sql/features_v2.sql` (27 feature mới, ghép với 8 feature v1 qua SK_ID_CURR → 35). Chỉ dùng thông tin trước ngày nộp hồ sơ:
- `installments_payments`: `DAYS_INSTALMENT <= 0` và (`DAYS_ENTRY_PAYMENT` rỗng hoặc `<= 0`);
- `previous_application`: `DAYS_DECISION <= 0`; không dùng `DAYS_FIRST_DRAWING/DAYS_TERMINATION/DAYS_LAST_DUE*` (chứa 365243 và ngày tương lai);
- `credit_card_balance`: `MONTHS_BALANCE <= 0`; `bureau`: `DAYS_CREDIT <= 0`.
Cách kiểm: `tests/test_features_v2.py` có bản ghi cố ý đặt sau mốc (ngày > 0) ở mỗi bảng và khẳng định chúng không vào feature.
