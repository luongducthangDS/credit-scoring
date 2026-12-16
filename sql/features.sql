-- C2: một dòng mỗi SK_ID_CURR của application_train. Các bảng được Python dựng thành view cùng tên file CSV.
-- "tháng" = 30 ngày; DAYS_* âm, tính từ ngày nộp hồ sơ. Trả trễ = DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT
-- (kỳ chưa có ngày trả không tính là trễ).
WITH inst AS (
    SELECT SK_ID_CURR,
           count(*) FILTER (WHERE DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT AND DAYS_INSTALMENT >= -90)  AS inst_late_3m,
           count(*) FILTER (WHERE DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT AND DAYS_INSTALMENT >= -180) AS inst_late_6m,
           count(*) FILTER (WHERE DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT AND DAYS_INSTALMENT >= -360) AS inst_late_12m,
           sum(greatest(AMT_INSTALMENT - coalesce(AMT_PAYMENT, 0), 0)) / nullif(sum(AMT_INSTALMENT), 0) AS inst_underpaid_ratio
    FROM installments_payments GROUP BY SK_ID_CURR
),
bb AS (
    SELECT b.SK_ID_CURR,
           max(CASE WHEN CAST(bb.STATUS AS VARCHAR) IN ('1','2','3','4','5')
                    THEN CAST(bb.STATUS AS INTEGER) ELSE 0 END) AS bureau_max_dpd_status  -- 1..5 = bậc DPD (1: <30 ngày ... 5: >120 ngày)
    FROM bureau_balance bb JOIN bureau b USING (SK_ID_BUREAU)
    GROUP BY b.SK_ID_CURR
),
bur AS (
    SELECT SK_ID_CURR, count(*) FILTER (WHERE CREDIT_ACTIVE = 'Active') AS bureau_open_loans
    FROM bureau GROUP BY SK_ID_CURR
),
pos AS (
    SELECT SK_ID_CURR, max(SK_DPD) AS pos_max_dpd,
           count(*) FILTER (WHERE SK_DPD > 0) AS pos_months_late  -- số tháng có DPD>0 trong toàn lịch sử POS
    FROM POS_CASH_balance GROUP BY SK_ID_CURR
)
SELECT a.SK_ID_CURR,
       coalesce(inst_late_3m, 0)  AS inst_late_3m,
       coalesce(inst_late_6m, 0)  AS inst_late_6m,
       coalesce(inst_late_12m, 0) AS inst_late_12m,
       inst_underpaid_ratio,
       bureau_max_dpd_status,
       pos_max_dpd,
       coalesce(pos_months_late, 0)   AS pos_months_late,
       coalesce(bureau_open_loans, 0) AS bureau_open_loans
FROM application_train a
LEFT JOIN inst USING (SK_ID_CURR)
LEFT JOIN bb   USING (SK_ID_CURR)
LEFT JOIN bur  USING (SK_ID_CURR)
LEFT JOIN pos  USING (SK_ID_CURR)
ORDER BY a.SK_ID_CURR
