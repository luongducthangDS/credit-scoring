# DATA

- Nguồn gốc: Kaggle "Home Credit Default Risk" (2018). Giấy phép theo luật cuộc thi Kaggle: chỉ dùng học tập/không thương mại.
- Mirror dùng để tải tự động (không cần đăng nhập): HuggingFace `Rohanerk/home-credit-default-risk` (card ghi MIT; đây là bản
  sao lại dữ liệu Kaggle nên điều kiện cuộc thi vẫn áp dụng) — `scripts/get_data.py`.
- Nơi lưu: `HC_DATA` (ngoài repo, không commit). Tải bằng `python scripts/get_data.py`; thiếu file mà mirror hỏng thì script in hướng dẫn Kaggle, exit 1.
- 7 bảng dùng: application_train, bureau, bureau_balance, previous_application, installments_payments, POS_CASH_balance, credit_card_balance.
- Kích thước CSV (theo mirror, byte): application_train 166.133.370; bureau 170.016.717; bureau_balance 375.592.889;
  previous_application 404.973.293; installments_payments 723.118.349; POS_CASH_balance 392.703.158; credit_card_balance 424.582.605 (~2,7 GB).
- Số dòng, tỷ lệ TARGET=1, cột thiếu nhiều: xem `reports/data_profile.json`.
